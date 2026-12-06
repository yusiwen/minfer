#!/usr/bin/env python3
"""Check the prose locators the anchor gate cannot see — `LNNN`, `line NNN`, and the spaced path form.

`scripts/check_doc_line_anchors.py` owns one grammar: a repository path immediately followed by
`:NNN`. The walkthrough also cites code three other ways, and none of them was ever resolved,
range-checked or symbol-checked:

- `` `src/graph/scheduler.rs` L124–125 `` — the path, a space, then an `L` line (49 in the series);
- `` `load_gguf_model` (line 1998) `` — a prose line number after a symbol (22);
- `` `crates/minfer-cli/src/main.rs` :1553–1791 `` — the path, a space, then a colon (now rare).

All three drifted silently for months: chapter 08's 40 `LNNN` locators were moved by #896's own
edits and nothing failed. This checker closes that class, on the terms the other locator gates use.

**Ownership is disjoint.** This checker never reports a token `check_doc_line_anchors.py` would
own: a `path:NNN` is ignored here, and the selftest asserts it. The two share one resolver and one
symbol rule — `Checker`, `code_spans`, `symbol_of` are imported, not copied — so a rule cannot
drift between them. The split is: the anchor grammar owns adjacency; this checker owns the prose
forms. A future form belongs here.

**Attachment is a ladder, not a guess.** A locator with no path on its own line attaches to the
nearest path in the same paragraph; failing that, the same section (the text after the nearest
`##`–`####` heading); failing that it is **unattached**. An unattached locator is a finding, not a
silent pass: a number with no file is not a citation a reader can follow. A document that is
mid-migration may defer its whole population in `scripts/doc-citations.toml` with an exact count
and a reason; the count must equal what the checker counts, so the entry must be removed when the
migration lands (the ledger may not rot).

**What is checked, once a path is attached**

``A`` **the range exists** — `start >= 1`, `start <= end`, both ends inside the file.

``B`` **the symbol is in the range** — when a backticked symbol sits immediately before the
locator (the prose form of rule C, gap at most ``GAP`` characters of punctuation/whitespace), the
identifier must occur inside the cited lines. A symbol that moved to another line is
``symbol-out-of-range``; one that is nowhere in the file is ``symbol-moved`` — the two classes the
anchor gate already distinguishes.

Boundary. A locator is only as good as its attachment: the same number can be right for one file
and wrong for another, and this checker can only judge the file the prose names. A path in the
previous paragraph is deliberately *not* followed — that is how a sentence about one file starts
citing another's numbers, and a gate that guessed would be worse than one that asks.

Usage:

    python3 scripts/check_doc_citations.py [--root DIR] [--list] [--report]
    python3 scripts/check_doc_citations.py --selftest

Exit codes: 0 clean, 1 a finding, 2 usage / I/O / malformed ledger.
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_doc_line_anchors as anchors  # noqa: E402

LEDGER = "scripts/doc-citations.toml"

#: The documents this checker reads: the walkthrough series. The ledger's `[[defer]]` entries name
#: a file of this set; a future migration elsewhere widens this glob.
DOC_GLOB = "docs/inference_e2e_walkthrough/[0-9][0-9]-*.md"

CODE_EXTENSIONS = (".rs", ".cu", ".cuh", ".metal")

#: A backticked path-shaped token, with or without a line suffix (`src/x.rs`, `src/x.rs:12`,
#: `block.rs`). Whether it belongs to this tree is decided by resolution, not by the spelling:
#: `ggml-common.h` and `metal.metal` are llama.cpp files the walkthrough cites by basename.
BACKTICK_PATH = re.compile(
    r"`([A-Za-z0-9_./-]+\.(?:rs|cu|cuh|metal|h|c))(?::\d+(?:-\d+)?)?`"
)
#: An unbackticked repository path inside a fenced comment (`// src/graph/scheduler.rs L176-189`).
BARE_PATH = re.compile(r"((?:src|crates)/[A-Za-z0-9_./-]+\.(?:rs|cu|cuh|metal|h|c))")

#: `LNNN`, `LNNN–MMM`, `LNNN-MMM`. Three digits minimum: `L1`/`L2` are audit-risk labels, not lines.
L_LOCATOR = re.compile(r"\bL(?P<start>\d{3,4})(?:\s*[–—-]\s*L?(?P<end>\d{1,4}))?\b")
#: `line NNN` / `(line NNN)`. Two digits minimum; a one-digit "line 3" is prose about a sample.
LINE_LOCATOR = re.compile(r"\blines?\s+(?P<start>\d{2,4})(?:\s*[–—-]\s*(?P<end>\d{1,4}))?\b")
#: The spaced path form: a backticked path, whitespace, then `:NNN` (the anchor grammar needs them
#: adjacent, so this is not its token).
SPACED_LOCATOR = re.compile(
    r"`(?P<path>(?:src|crates)/[A-Za-z0-9_./-]+\.(?:rs|cu|cuh|metal))`\s*:"
    r"(?P<start>\d{1,5})(?:\s*[–—-]\s*(?P<end>\d{1,5}))?"
)

#: How many characters may sit between a symbol and the locator. The prose shape
#: `symbol` (`path` `LNNN`) needs room for the path span; a table cell's next column does not.
GAP = 60
GAP_FILLER = re.compile(r"^[\s`()\[\]*,;:.–—-]*$")

HEADING = re.compile(r"^\s*(#{2,4})\s")
FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")


class CitationError(Exception):
    """The ledger or the tree could not be read — usage/I/O, never a verdict."""


@dataclass(frozen=True)
class Locator:
    doc: str
    line: int  # 1-based
    start: int
    end: int | None
    path: str | None
    symbol: str | None
    attached_by: str  # "line" | "paragraph" | "section" | "external" | "none"


@dataclass(frozen=True)
class Finding:
    kind: str  # unattached | ambiguous | range | symbol-out-of-range | symbol-moved | defer
    doc: str
    line: int
    detail: str


def load_defer(root: Path) -> dict[str, tuple[int, str]]:
    """`path -> (count, reason)` from the ledger, or `{}` when it does not exist."""
    path = root / LEDGER
    if not path.exists():
        return {}
    try:
        import tomllib

        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001 - any parse failure is usage, not a verdict
        raise CitationError(f"{LEDGER}: {error}") from error
    entries: dict[str, tuple[int, str]] = {}
    for position, entry in enumerate(data.get("defer", []), start=1):
        doc = str(entry.get("path", "")).strip()
        reason = str(entry.get("reason", "")).strip()
        count = entry.get("count")
        if not doc or not reason or not isinstance(count, int) or count < 0:
            raise CitationError(
                f"{LEDGER}: defer entry #{position} needs a `path`, a `count` >= 0 and a `reason`"
            )
        entries[doc] = (count, reason)
    return entries


def files_of(root: Path) -> list[str]:
    """Repository-relative paths, pruned like the other checkers."""
    out: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if rel.parts and rel.parts[0] in (".git", ".worktrees", "target", "book"):
            continue
        out.append(rel.as_posix())
    return out


def resolve_one(path: str, root: Path, checker: anchors.Checker) -> str | None:
    """The single repository file `path` names, or `None` when it is absent/ambiguous."""
    hits = [
        rel
        for rel in anchors.resolve(path, root, checker.paths, checker.by_basename)
        if rel.endswith(CODE_EXTENSIONS)
    ]
    return hits[0] if len(hits) == 1 else None


def paths_in(text: str) -> list[tuple[int, str]]:
    """`(offset, written path)` for every repository path on a line, in written order."""
    found: list[tuple[int, str]] = []
    for match in BACKTICK_PATH.finditer(text):
        found.append((match.start(), match.group(1)))
    for match in BARE_PATH.finditer(text):
        found.append((match.start(), match.group(1)))
    return sorted(found)


def last_path_before(text: str, position: int) -> str | None:
    candidates = [p for offset, p in paths_in(text) if offset < position]
    return candidates[-1] if candidates else None


def classify_path(
    path: str, root: Path, checker: anchors.Checker
) -> tuple[str, str | None]:
    """`("repo", rel)` for a file of this tree, `("external", None)` otherwise.

    An external citation (`ggml-common.h`, `metal.metal`, `gguf.cpp`) is another tree's line
    number: there is nothing here to range-check, and treating it as unattached would blame the
    document for citing upstream.
    """
    rel = resolve_one(path, root, checker)
    return ("repo", rel) if rel else ("external", None)


def symbol_before(line: str, position: int) -> str | None:
    """The backticked symbol before `position`, the prose form of rule C.

    The shape is `` `symbol` (`path` LNNN) ``, so the scan skips intervening path spans (a path is
    not a symbol) and accepts only filler plus backticked paths between the symbol and the number.
    A prose word in between stops the scan: that is a different clause's noun, not this locator's.
    """
    before = line[:position]
    for _start, end, token in reversed(anchors.code_spans(before)):
        gap = before[end:]
        if len(gap) > GAP:
            return None
        stripped = re.sub(r"`[^`]*`", "", gap)
        if not GAP_FILLER.match(stripped):
            return None
        token = token.strip()
        if anchors.looks_like_symbol(token):
            return token
        if token.endswith(CODE_EXTENSIONS) or "/" in token:
            continue
        return None
    return None


def locator_matches(text: str) -> list[tuple[int, str, int, int | None, str | None]]:
    """Every prose locator on a line as `(offset, form, start, end, explicit_path)`.

    `explicit_path` is set by the spaced form, whose path is *inside* the match (so it is not
    found by the usual "path before the locator" scan). `path:NNN` is never returned: this checker
    must not own a token the anchor grammar owns.
    """
    out: list[tuple[int, str, int, int | None, str | None]] = []
    for match in SPACED_LOCATOR.finditer(text):
        end = int(match.group("end")) if match.group("end") else None
        out.append((match.start(), "spaced", int(match.group("start")), end, match.group("path")))
    for match in L_LOCATOR.finditer(text):
        end = int(match.group("end")) if match.group("end") else None
        out.append((match.start(), "L", int(match.group("start")), end, None))
    for match in LINE_LOCATOR.finditer(text):
        end = int(match.group("end")) if match.group("end") else None
        out.append((match.start(), "line", int(match.group("start")), end, None))
    return sorted(out)


def scan_doc(root: Path, rel: str, checker: anchors.Checker) -> list[Locator]:
    """Every locator in one document, attached to a path by the ladder."""
    lines = (root / rel).read_text(encoding="utf-8", errors="replace").splitlines()
    paragraph: list[int] = []
    section: list[int] = []
    pid = sid = 0
    in_fence = False
    for text in lines:
        if FENCE.match(text):
            in_fence = not in_fence
        if not text.strip():
            pid += 1
        if not in_fence and HEADING.match(text):
            sid += 1
        paragraph.append(pid)
        section.append(sid)

    out: list[Locator] = []
    for index, text in enumerate(lines):
        if FENCE.match(text):
            continue  # a fence delimiter is not prose
        for offset, _form, start, end, explicit in locator_matches(text):
            written = explicit or last_path_before(text, offset)
            attached_by = "line"
            if written is None:
                same_para = [
                    j for j in range(index - 1, -1, -1) if paragraph[j] == paragraph[index]
                ]
                for j in same_para:
                    written = last_path_before(lines[j], len(lines[j]))
                    if written:
                        attached_by = "paragraph"
                        break
            if written is None:
                same_section = [
                    j for j in range(index - 1, -1, -1) if section[j] == section[index]
                ]
                for j in same_section:
                    written = last_path_before(lines[j], len(lines[j]))
                    if written:
                        attached_by = "section"
                        break
            path: str | None = None
            if written is not None:
                kind, target = classify_path(written, root, checker)
                if kind == "repo":
                    path = written
                else:
                    attached_by = "external"
            if written is None:
                attached_by = "none"
            out.append(
                Locator(
                    doc=rel,
                    line=index + 1,
                    start=start,
                    end=end,
                    path=path,
                    symbol=symbol_before(text, offset),
                    attached_by=attached_by,
                )
            )
    return out


def check_locator(
    root: Path, loc: Locator, checker: anchors.Checker, findings: list[Finding]
) -> None:
    if loc.attached_by == "external":
        return
    if loc.path is None:
        findings.append(
            Finding("unattached", loc.doc, loc.line, f"{loc.start} names no repository path")
        )
        return
    rel = resolve_one(loc.path, root, checker)
    if rel is None:
        findings.append(
            Finding(
                "ambiguous",
                loc.doc,
                loc.line,
                f"{loc.path} does not resolve to exactly one file of this tree",
            )
        )
        return
    lines = (root / rel).read_text(encoding="utf-8", errors="replace").splitlines()
    end = loc.end if loc.end is not None else loc.start
    if loc.start < 1 or end < loc.start or end > len(lines):
        findings.append(
            Finding(
                "range",
                loc.doc,
                loc.line,
                f"{rel} has {len(lines)} lines; {loc.start}-{end} is not a range",
            )
        )
        return
    if loc.symbol is None:
        return
    base = loc.symbol.split("::")[-1]
    window = "\n".join(lines[loc.start - 1 : end])
    if re.search(rf"(?<![\w]){re.escape(base)}(?![\w])", window):
        return
    anywhere = re.search(
        rf"(?<![\w]){re.escape(base)}(?![\w])", "\n".join(lines)
    )
    kind = "symbol-out-of-range" if anywhere else "symbol-moved"
    findings.append(
        Finding(
            kind,
            loc.doc,
            loc.line,
            f"{loc.symbol} is {'outside' if anywhere else 'not in'} {rel}:{loc.start}-{end}",
        )
    )


def check(root: Path, defer: dict[str, tuple[int, str]]) -> tuple[list[Finding], list[Locator]]:
    checker = anchors.Checker(root)
    findings: list[Finding] = []
    all_locators: list[Locator] = []
    docs = sorted(root.glob(DOC_GLOB))
    if not docs:
        raise CitationError(f"no {DOC_GLOB} under {root}")
    seen_defer: set[str] = set()
    for doc in docs:
        rel = doc.relative_to(root).as_posix()
        locators = scan_doc(root, rel, checker)
        all_locators.extend(locators)
        if rel in defer:
            seen_defer.add(rel)
            recorded, _reason = defer[rel]
            if len(locators) != recorded:
                findings.append(
                    Finding(
                        "defer",
                        rel,
                        locators[0].line if locators else 0,
                        f"ledger records {recorded} deferred locator(s); the document has "
                        f"{len(locators)}",
                    )
                )
            continue
        for loc in locators:
            check_locator(root, loc, checker, findings)
    for rel in sorted(set(defer) - seen_defer):
        findings.append(Finding("defer", rel, 0, "ledger entry matches no document"))
    return findings, all_locators


def selftest() -> int:
    """The checker's own pass/fail cases, in a throwaway tree."""
    cases: list[tuple[str, bool]] = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "docs" / "inference_e2e_walkthrough").mkdir(parents=True)
        (root / "src").mkdir()
        (root / "scripts").mkdir()
        body = ["// filler"] * 120
        body[0] = "fn alpha_fn() {"
        body[109] = "fn beta_fn() {"
        (root / "src" / "a.rs").write_text("\n".join(body) + "\n", encoding="utf-8")
        doc = root / "docs" / "inference_e2e_walkthrough" / "01-x.md"
        ledger = root / "scripts" / "doc-citations.toml"

        def run(text: str, defer: str | None = None) -> list[Finding]:
            doc.write_text(text, encoding="utf-8")
            if defer is None:
                ledger.unlink(missing_ok=True)
            else:
                ledger.write_text(defer, encoding="utf-8")
            findings, _ = check(root, load_defer(root))
            return findings

        cases.append(
            (
                "a spaced `path` `:NNN` is checked and can pass",
                run("See `src/a.rs` :110.\n") == [],
            )
        )
        cases.append(
            (
                "an L locator attaches on its own line and can pass",
                run("See `src/a.rs` L110.\n") == [],
            )
        )
        cases.append(
            (
                "an out-of-range L locator fails",
                [f.kind for f in run("See `src/a.rs` L999.\n")] == ["range"],
            )
        )
        cases.append(
            (
                "a symbol outside the cited range fails",
                [f.kind for f in run("`alpha_fn` (`src/a.rs` L110).\n")] == ["symbol-out-of-range"],
            )
        )
        cases.append(
            (
                "a locator with no path anywhere in its section fails",
                [f.kind for f in run("## 1. Background\n\nSee L999 here.\n")] == ["unattached"],
            )
        )
        cases.append(
            (
                "a paragraph attaches to the path named above it",
                run("The file `src/a.rs` is below.\n\nSee L110 here.\n") == [],
            )
        )
        cases.append(
            (
                "a deferred document with its exact count passes",
                run(
                    "See `src/a.rs` L999.\n",
                    '[[defer]]\npath = "docs/inference_e2e_walkthrough/01-x.md"\n'
                    'count = 1\nreason = "migration in progress"\n',
                )
                == []
                and run(
                    "See `src/a.rs` L110.\n",
                    '[[defer]]\npath = "docs/inference_e2e_walkthrough/01-x.md"\n'
                    'count = 1\nreason = "migration in progress"\n',
                )
                == []
            )
        )
        cases.append(
            (
                "a deferred count that disagrees fails",
                [
                    f.kind
                    for f in run(
                        "See `src/a.rs` L110.\n",
                        '[[defer]]\npath = "docs/inference_e2e_walkthrough/01-x.md"\n'
                        'count = 2\nreason = "migration in progress"\n',
                    )
                ]
                == ["defer"],
            )
        )
        cases.append(
            (
                "a token the anchor grammar owns is ignored here",
                run("See `src/a.rs:2`.\n") == [],
            )
        )

    failures = [name for name, ok in cases if not ok]
    for name, ok in cases:
        print(f"  {'ok  ' if ok else 'FAIL'}  {name}")
    if failures:
        print(f"check_doc_citations --selftest: {len(failures)} case(s) failed", file=sys.stderr)
        return 1
    print(f"check_doc_citations --selftest: every case passes ({len(cases)} cases)")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=None, help="repository root (default: this tree)")
    parser.add_argument("--report", action="store_true", help="print the census and exit 0")
    parser.add_argument("--list", action="store_true", help="print every locator and its attachment")
    parser.add_argument("--selftest", action="store_true", help="run the checker's own cases")
    args = parser.parse_args(argv[1:])

    if args.selftest:
        return selftest()

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parent.parent
    try:
        defer = load_defer(root)
        findings, locators = check(root, defer)
    except (CitationError, OSError) as error:
        print(f"check_doc_citations: {error}", file=sys.stderr)
        return 2

    if args.list:
        for loc in locators:
            span = f"{loc.start}-{loc.end}" if loc.end else str(loc.start)
            print(
                f"{loc.doc}:{loc.line}\t{loc.path or '(none)'}:{span}\t"
                f"{loc.attached_by}\t{loc.symbol or ''}"
            )
    by_kind: dict[str, int] = {}
    for finding in findings:
        by_kind[finding.kind] = by_kind.get(finding.kind, 0) + 1
        where = f"{finding.doc}:{finding.line}" if finding.line else finding.doc
        print(f"{finding.kind.upper():<18} {where}: {finding.detail}")
    attached = sum(1 for loc in locators if loc.path is not None)
    deferred = sum(recorded for recorded, _ in defer.values())
    print(
        f"check_doc_citations: {len(locators)} locator(s), {attached} attached, "
        f"{len(locators) - attached} unattached, {deferred} deferred, "
        f"{len(findings)} finding(s)"
        + (f" ({', '.join(f'{k}={v}' for k, v in sorted(by_kind.items()))})" if by_kind else "")
    )
    if args.report:
        return 0
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
