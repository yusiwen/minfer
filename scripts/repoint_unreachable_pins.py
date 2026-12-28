#!/usr/bin/env python3
"""Rewrite "Lines verified at `<hash>`" pins whose commit a rebase-merge made unreachable.

The walkthrough pins say which commit the chapter's `path:NNN` references were verified
against. `check_doc_hashes.py` requires that hash to be reachable from `HEAD`, so a PR whose
pin names a **branch head** fails the moment the PR is squash/rebase-merged: the branch commit
is rewritten into a different hash and the pinned one is only reachable in the object database
of the machine that made it.

That has cost a one-line follow-up PR on every merge that moves a pinned source file (#963,
observed four times in #955). This script performs the mechanical part of that follow-up: for
each pin whose hash is unreachable, it finds the **reachable commit with the same tree** — the
merged twin of the branch commit, which carries identical content — and rewrites the pin to it.

The pin grammar is `check_doc_pins.py`'s, imported rather than copied: the phrase is
case-insensitive (`lines verified at` is a pin, #1140), and a sentence wrapped across two
blockquote lines (`Lines verified` then `> at` then the hash, chapter 09) is one pin (#1163). Only the
walkthrough chapter headers are scanned, because that is the set `check_doc_pins.py` judges; the
hash is rewritten in place, so the sentence's capitalization and wrapping are preserved.

A pin with no reachable tree-twin is *not* guessed at: the script reports it and exits 1, so the
human decision stays with a human.

Usage:
    python3 scripts/repoint_unreachable_pins.py            # dry run (default)
    python3 scripts/repoint_unreachable_pins.py --apply    # rewrite the files
    python3 scripts/repoint_unreachable_pins.py --selftest

Exit codes: 0 nothing to do (or applied), 1 stale pins that could not be resolved, 2 usage/I/O.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_doc_pins as pins  # noqa: E402  # the pin grammar lives in one place

#: (path, line, byte offset of the hash, old hash, new hash)
Rewrite = tuple[Path, int, int, str, str]
#: (path, line, old hash) — an unreachable pin with no reachable tree-twin.
Unresolved = tuple[Path, int, str]


def git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=check
    )


def is_reachable(root: Path, rev: str) -> bool:
    return git(root, "merge-base", "--is-ancestor", rev, "HEAD", check=False).returncode == 0


def tree_of(root: Path, rev: str) -> str:
    return git(root, "rev-parse", f"{rev}^{{tree}}").stdout.strip()


def tree_index(root: Path) -> dict[str, str]:
    """reachable tree -> newest reachable commit carrying it."""
    out: dict[str, str] = {}
    log = git(root, "log", "--format=%T\t%H", "HEAD").stdout
    for line in log.splitlines():
        tree, _, commit = line.partition("\t")
        if tree and tree not in out:
            out[tree] = commit
    return out


def scan(root: Path) -> list[tuple[Path, int, int, str]]:
    """Every chapter pin in `root` as `(path, line, byte offset, hash)`."""
    found: list[tuple[Path, int, int, str]] = []
    chapter_dir = root / pins.CHAPTER_DIR
    if not chapter_dir.is_dir():
        return found
    for path in sorted(chapter_dir.glob(pins.CHAPTER_GLOB)):
        text = path.read_text(encoding="utf-8", errors="replace")
        match = pins.pin_match(text)
        if match is None or match.group(1) is None:
            continue
        offset = match.start(1)
        found.append((path, text.count("\n", 0, offset) + 1, offset, match.group(1)))
    return found


def plan(root: Path) -> tuple[list[Rewrite], list[Unresolved]]:
    """Return (rewrites, unresolved): (path, line, offset, old, new) and (path, line, hash)."""
    trees = tree_index(root)
    rewrites: list[Rewrite] = []
    unresolved: list[Unresolved] = []
    for path, lineno, offset, h in scan(root):
        if is_reachable(root, h):
            continue
        try:
            tree = tree_of(root, h)
        except subprocess.CalledProcessError:
            unresolved.append((path, lineno, h))  # the object is gone entirely
            continue
        twin = trees.get(tree)
        if twin:
            rewrites.append((path, lineno, offset, h, twin))
        else:
            unresolved.append((path, lineno, h))
    return rewrites, unresolved


def apply(root: Path, rewrites: list[Rewrite]) -> int:
    """Rewrite each hash at its byte offset, descending so earlier offsets stay valid."""
    by_file: dict[Path, list[tuple[int, str, str]]] = {}
    for path, _lineno, offset, old, new in rewrites:
        by_file.setdefault(path, []).append((offset, old, new))
    for path, items in by_file.items():
        text = path.read_text(encoding="utf-8")
        for offset, old, new in sorted(items, key=lambda item: item[0], reverse=True):
            if text[offset:offset + len(old)] != old:
                raise SystemExit(
                    f"repoint_unreachable_pins: {path}: pin {old} at byte {offset} "
                    "moved before the rewrite"
                )
            text = text[:offset] + new + text[offset + len(old):]
        path.write_text(text, encoding="utf-8")
    return sum(len(v) for v in by_file.values())


def selftest() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        git(root, "init", "-q")
        git(root, "config", "user.email", "t@t")
        git(root, "config", "user.name", "t")
        chapter_dir = root / pins.CHAPTER_DIR
        chapter_dir.mkdir(parents=True)
        (chapter_dir / "01-canonical.md").write_text("Lines verified at `deadbeef`\n")
        git(root, "add", ".")
        git(root, "commit", "-q", "-m", "one")
        branch_hash = git(root, "rev-parse", "--short", "HEAD").stdout.strip()
        branch_commit = git(root, "rev-parse", "HEAD").stdout.strip()
        tree = git(root, "rev-parse", "HEAD^{tree}").stdout.strip()
        # A second commit with the SAME tree is the merged twin of the rewritten branch commit.
        # Its message differs so the two commits can never coincide (a same-second commit-tree
        # with the same message, tree and author/committer would hash identically and leave the
        # "branch" commit reachable, silently emptying this selftest — CI hit that race).
        merged = git(root, "commit-tree", tree, "-m", "merged twin").stdout.strip()
        assert merged != branch_commit, "the tree-twin must be a distinct commit"
        git(root, "reset", "-q", "--hard", merged)
        # Every pin form check_doc_pins accepts, carrying the unreachable branch hash.
        forms = {
            "01-canonical.md": f"Lines verified at `{branch_hash}` (2026-01-01).\n",
            # #1140: the lowercase phrase check_doc_pins accepts and the old regex skipped.
            "02-lowercase.md": f"> lines verified at `{branch_hash}` (2026-01-01).\n",
            # #1163: the chapter-09 form, wrapped across two blockquote lines.
            "03-wrapped.md": (
                f"> presentation. Lines verified\n> at `{branch_hash}` (2026-01-01).\n"
            ),
            "04-against.md": (
                f"> lines verified against commit `{branch_hash}` (2026-01-01).\n"
            ),
        }
        for name, body in forms.items():
            (chapter_dir / name).write_text(body)
        (chapter_dir / "05-untwin.md").write_text(
            "Lines verified at `0123456789abcdef` (2026-01-01).\n"
        )
        git(root, "add", ".")
        git(root, "commit", "-q", "-m", "pins")
        for name in forms:
            assert pins.pinned_rev((chapter_dir / name).read_text()) == branch_hash, name
        rewrites, unresolved = plan(root)
        assert len(rewrites) == 4, rewrites
        assert len(unresolved) == 1 and unresolved[0][0].name == "05-untwin.md", unresolved
        apply(root, rewrites)
        for name in forms:
            text = (chapter_dir / name).read_text()
            assert f"`{merged}`" in text, (name, text)
            assert f"`{branch_hash}`" not in text, (name, text)
            assert pins.pinned_rev(text) == merged, (name, text)
        # The sentence's own form survives: capitalization, wrapping and phrase stay as written.
        assert (chapter_dir / "02-lowercase.md").read_text().startswith("> lines verified at `")
        assert "Lines verified\n> at `" in (chapter_dir / "03-wrapped.md").read_text()
        assert "lines verified against commit `" in (chapter_dir / "04-against.md").read_text()
        # The untwinnable pin is left alone, and the next pass reports no rewrites.
        assert "0123456789abcdef" in (chapter_dir / "05-untwin.md").read_text()
        rewrites2, unresolved2 = plan(root)
        assert not rewrites2 and len(unresolved2) == 1, (rewrites2, unresolved2)
    print("repoint_unreachable_pins: selftest passed")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    root = args.root.resolve()
    rewrites, unresolved = plan(root)
    for path, lineno, _offset, old, new in rewrites:
        print(f"REPOINT {path.relative_to(root)}:{lineno} {old} -> {new}")
    for path, lineno, h in unresolved:
        print(f"UNRESOLVED {path.relative_to(root)}:{lineno} {h} has no reachable tree-twin")
    if args.apply and rewrites:
        n = apply(root, rewrites)
        print(f"repoint_unreachable_pins: rewrote {n} pin(s)")
    return 1 if unresolved else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
