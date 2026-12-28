#!/usr/bin/env python3
"""Fail a walkthrough chapter whose verification pin no longer covers its sources.

Every chapter in `docs/inference_e2e_walkthrough/` states the revision its line numbers were
verified against ("Lines verified at `<rev>`"). That sentence is the *only* date on a page whose
citations are otherwise bare prose — and nothing checked it, which is how the whole series drifted
between #524 and #896 while every gate stayed green:

- a chapter pinned at `e7fa0da` was edited at `15fa45c` without re-pointing its 50 `LNNN` locators;
- chapter 04 was re-pointed at `15fa45c`, then the tokenizer grew ~1,250 lines and the file+line
  map was wrong again;
- chapter 09/13 pinned `2204738`, then #799 moved the cache to the caller and the chain's
  `models::forward` was deleted.

The other three locator gates each answer a different question: `check_doc_line_anchors.py` asks
"does `path:NNN` hold the symbol", `check_anchor_drift.py` asks "did *this PR* shift an anchor",
`check_doc_hashes.py` asks "does this hash resolve". None asks **"is the page's own verification
date still newer than the code it describes?"** That is this checker.

What it checks, per chapter (`docs/inference_e2e_walkthrough/NN-*.md`):

``A`` **a pin exists.** The page's first 40 lines must carry one
``Lines verified at `<rev>` `` / ``verified against commit `<rev>` `` sentence. A chapter with none
fails: without a date, "verified" cannot be re-checked by anyone.

``B`` **the pin resolves.** `<rev>` must name a commit in this repository. A shallow clone cannot
tell "not fetched" from "never existed", so it exits 2 instead of passing (the
``check_doc_hashes.py`` rule).

``C`` **no source that the chapter cites changed after the pin.** Every repository path the page
cites — from a `path:NNN` anchor *and* from a bare backticked path in its body, because the
chapter headers name files without line numbers — is asked for commits in `<rev>..HEAD`. One is
enough to fail, and the message names the file and the first commits. `docs/**.md` targets are
excluded: their own drift is `check_anchor_drift.py`'s job, and a doc citing a doc is not a claim
about the code.

The fix for a failure is one of two honest ones: re-verify the chapter against the current tree
and move its pin (the S1–S8 pattern), or revert the source change. Editing the pin without reading
the chapter is precisely what this gate cannot detect — it can only prove the date is old enough
to have missed something.

Boundary. It proves a cited file moved, never that the page's sentence about it is now wrong: a
one-line comment change in a cited file fails it, and a new file the page never cited cannot. That
is the point of a date check — it is cheap, it is mechanical, and it fails on the side of asking a
human to look.

Usage:

    python3 scripts/check_doc_pins.py [--root DIR] [--list] [--report]
    python3 scripts/check_doc_pins.py --selftest

Exit codes: 0 clean, 1 a finding, 2 usage / I/O / "cannot decide" (no git, a shallow clone).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_doc_line_anchors as anchors  # noqa: E402

CHAPTER_DIR = "docs/inference_e2e_walkthrough"
CHAPTER_GLOB = "[0-9][0-9]-*.md"
HEADER_LINES = 40

#: One separator between pin tokens: any whitespace run, optionally crossing the blockquote
#: marker of a wrapped line (`verified` / `> at`). The 09 chapter wraps this sentence across two
#: blockquote lines; `pin_match` matches the raw header so a caller can rewrite the hash in
#: place, and `repoint_unreachable_pins.py` reuses this grammar (#1140, #1163).
_PIN_SEP = r"\s+>?\s*"

#: `Lines verified at `<rev>``, `lines verified against commit <rev>`, `verified at `<rev>``.
PIN = re.compile(
    r"(?:lines?\s+verified(?:" + _PIN_SEP + r"(?:at|against))?(?:" + _PIN_SEP + r"commit)?"
    r"|verified" + _PIN_SEP + r"(?:at|against)(?:" + _PIN_SEP + r"commit)?)"
    + _PIN_SEP + r"`?([0-9a-f]{7,40})`?",
    re.IGNORECASE,
)

#: A bare backticked repository path, with or without a `:NNN` anchor. The header's `Code:` line
#: names files this way, and those are exactly the files a stale pin hides.
BARE_PATH = re.compile(r"`((?:src|crates)/[\w./-]+\.(?:rs|cu|cuh|metal|toml))`")
ROOT_PATH = re.compile(r"`(build\.rs|Cargo\.toml)`")

#: Extensions that are *code*: a `.md` target is another document, not a claim about this tree.
CODE_EXTENSIONS = (".rs", ".cu", ".cuh", ".metal", ".toml")


class PinError(Exception):
    """The tree could not be judged — never a finding."""


@dataclass(frozen=True)
class Finding:
    kind: str  # "no-pin" | "unresolvable" | "stale"
    doc: str
    detail: str


def git(root: Path, *args: str) -> str:
    """Run one git command, or raise ``PinError`` with its stderr."""
    proc = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise PinError(proc.stderr.strip() or f"git {' '.join(args)} failed")
    return proc.stdout.strip()


def assert_judgeable(root: Path) -> None:
    """A tree without history cannot answer the question; that is exit 2, not a pass."""
    try:
        inside = git(root, "rev-parse", "--is-inside-work-tree")
    except PinError as exc:
        raise PinError(f"not a git work tree: {exc}") from exc
    if inside != "true":
        raise PinError("not a git work tree")
    if git(root, "rev-parse", "--is-shallow-repository") == "true":
        raise PinError(
            "shallow clone: an absent commit may simply not have been fetched; "
            "fetch the full history (actions/checkout fetch-depth: 0) and re-run"
        )


def pin_match(text: str) -> re.Match[str] | None:
    """The chapter's verification pin in the raw header text, if any.

    The header is the first [`HEADER_LINES`] lines. Matching the raw text (the sentence may wrap
    across two blockquote lines, as 09 does) keeps the offsets usable in place: group 1 is the
    revision, and its span is an offset into ``text``, so `repoint_unreachable_pins.py` can
    rewrite the hash without re-rendering the sentence's capitalization or wrapping.
    """
    header = "".join(text.splitlines(keepends=True)[:HEADER_LINES])
    return PIN.search(header)


def pinned_rev(text: str) -> str | None:
    """The revision the page says its lines were verified against, if any."""
    match = pin_match(text)
    return match.group(1) if match else None


def cited_code_paths(root: Path, text: str) -> list[str]:
    """Every code path the page cites, resolved to repository-relative paths.

    Two sources, because the series uses both: a `path:NNN` anchor, and a bare backticked path
    (the header's `Code:` line). Unresolvable paths are skipped — `check_doc_line_anchors.py`
    already judges a written path that names nothing.
    """
    checker = anchors.Checker(root)
    found: set[str] = set()

    def consider(path: str) -> None:
        for rel in anchors.resolve(path, root, checker.paths, checker.by_basename):
            if rel.endswith(CODE_EXTENSIONS) and not rel.startswith("docs/"):
                found.add(rel)

    for match in anchors.ANCHOR.finditer(text):
        consider(match.group("path"))
    for match in BARE_PATH.finditer(text):
        consider(match.group(1))
    for match in ROOT_PATH.finditer(text):
        consider(match.group(1))
    return sorted(found)


def check(root: Path) -> list[Finding]:
    """The findings for every chapter in ``root``."""
    assert_judgeable(root)
    chapter_dir = root / CHAPTER_DIR
    if not chapter_dir.is_dir():
        raise PinError(f"no {CHAPTER_DIR}/ under {root}")
    findings: list[Finding] = []
    for doc in sorted(chapter_dir.glob(CHAPTER_GLOB)):
        rel = doc.relative_to(root).as_posix()
        text = doc.read_text(encoding="utf-8", errors="replace")
        rev = pinned_rev(text)
        if rev is None:
            findings.append(
                Finding("no-pin", rel, "no 'Lines verified at <rev>' sentence in the header")
            )
            continue
        try:
            resolved = git(root, "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}")
        except PinError:
            resolved = ""
        if not resolved:
            findings.append(Finding("unresolvable", rel, f"pin {rev!r} is not a commit here"))
            continue
        for path in cited_code_paths(root, text):
            commits = git(
                root, "rev-list", "--max-count=4", f"{rev}..HEAD", "--", path
            ).splitlines()
            if commits:
                more = "" if len(commits) < 4 else ", …"
                findings.append(
                    Finding(
                        "stale",
                        rel,
                        f"pinned at {rev}, but {path} moved after it: "
                        + ", ".join(c[:8] for c in commits)
                        + more,
                    )
                )
    return findings


def selftest() -> int:
    """The checker's own pass/fail cases, in a throwaway repository."""
    cases: list[tuple[str, bool]] = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        env = {
            **os.environ,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_AUTHOR_NAME": "selftest",
            "GIT_AUTHOR_EMAIL": "selftest@example.com",
            "GIT_COMMITTER_NAME": "selftest",
            "GIT_COMMITTER_EMAIL": "selftest@example.com",
        }

        def sh(*args: str) -> str:
            proc = subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True,
                text=True,
                env=env,
            )
            if proc.returncode != 0:
                raise AssertionError(proc.stderr)
            return proc.stdout.strip()

        sh("init", "-q", "-b", "main")
        (root / "docs" / "inference_e2e_walkthrough").mkdir(parents=True)
        (root / "src").mkdir()
        (root / "src" / "a.rs").write_text("// a\n", encoding="utf-8")
        chapter = root / "docs" / "inference_e2e_walkthrough" / "01-x.md"
        chapter.write_text(
            "# 01\n\n> Lines verified at `PLACEHOLDER`.\n\nSee `src/a.rs:1`.\n",
            encoding="utf-8",
        )
        sh("add", "-A")
        sh("commit", "-q", "-m", "c1")
        first = sh("rev-parse", "HEAD")

        # The chapter pins the tree as it stands: clean.
        chapter.write_text(
            chapter.read_text().replace("PLACEHOLDER", first), encoding="utf-8"
        )
        sh("add", "-A")
        sh("commit", "-q", "-m", "pin at c1")
        findings = check(root)
        cases.append(("a pin at the current tree is clean", findings == []))

        # The source moves after the pin: stale.
        (root / "src" / "a.rs").write_text("// a changed\n", encoding="utf-8")
        sh("add", "-A")
        sh("commit", "-q", "-m", "c2 changes src/a.rs")
        second = sh("rev-parse", "HEAD")
        findings = check(root)
        cases.append(
            (
                "a source change after the pin is stale",
                len(findings) == 1
                and findings[0].kind == "stale"
                and "src/a.rs" in findings[0].detail,
            )
        )

        # Re-pinning to the new tree (a docs-only commit) clears it.
        chapter.write_text(
            chapter.read_text().replace(first, second), encoding="utf-8"
        )
        sh("add", "-A")
        sh("commit", "-q", "-m", "re-pin")
        findings = check(root)
        cases.append(("re-pinning past the change is clean", findings == []))

        # A chapter with no pin fails.
        no_pin = root / "docs" / "inference_e2e_walkthrough" / "02-y.md"
        no_pin.write_text("# 02\n\n> No date here.\n", encoding="utf-8")
        findings = check(root)
        cases.append(
            (
                "a chapter with no pin fails",
                [f.kind for f in findings] == ["no-pin"],
            )
        )
        no_pin.unlink()

        # An unresolvable pin fails.
        chapter.write_text(
            chapter.read_text().replace(second, "deadbeef"), encoding="utf-8"
        )
        findings = check(root)
        cases.append(
            (
                "an unresolvable pin fails",
                [f.kind for f in findings] == ["unresolvable"],
            )
        )

        # A doc-only citation is not a code claim: no stale finding for it.
        chapter.write_text(
            chapter.read_text().replace("deadbeef", second).replace(
                "See `src/a.rs:1`.", "See `05-other.md:3`."
            ),
            encoding="utf-8",
        )
        sh("add", "-A")
        sh("commit", "-q", "-m", "doc-only citation")
        findings = check(root)
        cases.append(("a doc-only citation is not a code claim", findings == []))

    failures = [name for name, ok in cases if not ok]
    for name, ok in cases:
        print(f"  {'ok  ' if ok else 'FAIL'}  {name}")
    if failures:
        print(f"check_doc_pins --selftest: {len(failures)} case(s) failed", file=sys.stderr)
        return 1
    print(f"check_doc_pins --selftest: every case passes ({len(cases)} cases)")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=None, help="repository root (default: this tree)")
    parser.add_argument("--report", action="store_true", help="print the census and exit 0")
    parser.add_argument("--list", action="store_true", help="print every chapter's pin")
    parser.add_argument("--selftest", action="store_true", help="run the checker's own cases")
    args = parser.parse_args(argv[1:])

    if args.selftest:
        return selftest()

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parent.parent
    try:
        findings = check(root)
    except PinError as exc:
        print(f"check_doc_pins: {exc}", file=sys.stderr)
        return 2

    chapter_dir = root / CHAPTER_DIR
    chapters = sorted(chapter_dir.glob(CHAPTER_GLOB))
    pinned = sum(
        1
        for doc in chapters
        if pinned_rev(doc.read_text(encoding="utf-8", errors="replace")) is not None
    )
    if args.list:
        for doc in chapters:
            text = doc.read_text(encoding="utf-8", errors="replace")
            rev = pinned_rev(text) or "(none)"
            print(f"{doc.relative_to(root).as_posix()}\t{rev}")
    for finding in findings:
        print(f"{finding.kind.upper():<12} {finding.doc}: {finding.detail}")
    print(
        f"check_doc_pins: {len(chapters)} chapter(s), {pinned} pinned, "
        f"{len(findings)} finding(s)"
    )
    if args.report:
        return 0
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
