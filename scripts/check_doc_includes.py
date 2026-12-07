#!/usr/bin/env python3
"""Fail on an `{{#include}}` mdBook would silently render as nothing.

mdBook 0.4.37 expands an include before rendering, and two failures are quiet:

- a **missing file** is reported as `[ERROR]` and left in the page — `scripts/build_book.sh` catches
  that line, so it is already loud;
- a **missing anchor** (`{{#include src/x.rs:name}}` with no `// ANCHOR: name` / `ANCHOR_END: name`
  pair) and an **out-of-range line span** render *nothing at all* and the build stays green. A page
  can lose a listing in a refactor and no gate notices.

This checker reads every unescaped `{{#include}}` and validates the target:

- the path must exist, relative to the page (an **SVG**/image include is a figure: existence only,
  `scripts/check_figures.py` owns the wrapper and caption rules);
- `:name` must be an `// ANCHOR: name` .. `// ANCHOR_END: name` pair in the target;
- `:start:end` must satisfy `1 <= start <= end <= lines`; `:start` must be in range.

`\\{{#include ...}}` is mdBook's escape and is documentation, not a directive.

Usage:

    python3 scripts/check_doc_includes.py [--root .]
    python3 scripts/check_doc_includes.py --selftest

Exit codes: 0 clean, 1 a finding, 2 usage/I/O. Stdlib only.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import docset

#: `{{#include target}}`, captured without the wrapping braces.
INCLUDE = re.compile(r"\{\{#include\s+([^}]+?)\s*\}\}")

#: Extensions the figure checker owns; this checker only asserts they exist.
IMAGE = {".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".avif"}

#: `// ANCHOR: name` / `// ANCHOR_END: name` (the mdBook convention used in this tree).
ANCHOR = re.compile(r"//\s*ANCHOR(?P<end>_END)?\s*:\s*(?P<name>[A-Za-z0-9_.-]+)")


@dataclass
class Report:
    findings: list[tuple[str, int, str]] = field(default_factory=list)

    def add(self, page: Path, line: int, detail: str) -> None:
        self.findings.append((page.as_posix(), line, detail))


def parse(spec: str) -> tuple[str, str | None]:
    """`path`, `path:name` or `path:start[:end]` -> (path, modifier)."""
    path, sep, rest = spec.partition(":")
    return path or spec, rest if sep else None


def check_page(page: Path, rep: Report) -> None:
    lines = page.read_text(encoding="utf-8", errors="replace").splitlines()
    for number, line in enumerate(lines, 1):
        match = INCLUDE.search(line)
        if match is None:
            continue
        if match.start() > 0 and line[match.start() - 1] == "\\":
            continue
        target, modifier = parse(match.group(1).strip())
        resolved = (page.parent / target).resolve()
        if not resolved.is_file():
            rep.add(page, number, f"{target}: the file does not exist")
            continue
        if resolved.suffix.lower() in IMAGE:
            continue
        body = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
        if modifier is None:
            continue
        if re.fullmatch(r"\d+(?::\d+)?", modifier):
            start, _, end = modifier.partition(":")
            first, last = int(start), int(end or start)
            if not (1 <= first <= last <= len(body)):
                rep.add(
                    page,
                    number,
                    f"{target}:{modifier}: the span is outside 1..={len(body)}",
                )
            continue
        starts: set[str] = set()
        ends: set[str] = set()
        for source_line in body:
            anchor = ANCHOR.search(source_line)
            if anchor is None:
                continue
            (ends if anchor.group("end") else starts).add(anchor.group("name"))
        if modifier not in starts or modifier not in ends:
            rep.add(
                page,
                number,
                f"{target}:{modifier}: no complete `// ANCHOR: {modifier}` / `ANCHOR_END` pair",
            )


def check(root: Path) -> int:
    try:
        pages = docset.scanned(root)
    except docset.ScopeError as error:  # pragma: no cover - scope errors are fatal by design
        print(f"check_doc_includes: {error}", file=sys.stderr)
        return 1
    rep = Report()
    for page in pages:
        check_page(page, rep)
    for page, line, detail in rep.findings:
        print(f"INCLUDE  {page}:{line}: {detail}")
    print(
        f"check_doc_includes: {len(pages)} page(s), "
        f"{len(rep.findings)} finding(s) — a missing anchor renders nothing, silently"
    )
    return 1 if rep.findings else 0


def selftest() -> int:
    cases: list[tuple[str, bool]] = []
    SRC = (
        "fn one() {\n"
        "    let a = 1;\n"
        "}\n"
        "// ANCHOR: two\n"
        "fn two() {\n"
        "    let b = 2;\n"
        "}\n"
        "// ANCHOR_END: two\n"
    )

    def run(page: str) -> int:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs").mkdir()
            (root / "src").mkdir()
            (root / "src/x.rs").write_text(SRC, encoding="utf-8")
            (root / "docs/figure.svg").write_text("<svg/>", encoding="utf-8")
            (root / "docs/a.md").write_text(page, encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                return check(root)

    cases.append(("an existing anchor passes", run(r"{{#include ../src/x.rs:two}}" + "\n") == 0))
    cases.append(
        (
            "a missing anchor fails",
            run(r"{{#include ../src/x.rs:nope}}" + "\n") == 1,
        )
    )
    cases.append(
        (
            "a line span inside the file passes",
            run(r"{{#include ../src/x.rs:1:3}}" + "\n") == 0,
        )
    )
    cases.append(
        (
            "a span past the end fails",
            run(r"{{#include ../src/x.rs:1:99}}" + "\n") == 1,
        )
    )
    cases.append(
        (
            "a missing file fails",
            run(r"{{#include ../src/nope.rs:x}}" + "\n") == 1,
        )
    )
    cases.append(
        (
            "the escaped directive is documentation",
            run("\\{{#include ../src/nope.rs:x}}\n") == 0,
        )
    )
    cases.append(
        (
            "an image include is the figure checker's",
            run(r"{{#include ../docs/figure.svg}}" + "\n") == 0,
        )
    )
    failures = [name for name, ok in cases if not ok]
    for name in failures:
        print(f"SELFTEST FAIL  {name}", file=sys.stderr)
    if failures:
        print(f"check_doc_includes --selftest: {len(failures)} case(s) failed", file=sys.stderr)
        return 1
    print("check_doc_includes --selftest: every case passes (the checker bites)")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=None, help="repository root (default: this tree)")
    parser.add_argument("--selftest", action="store_true", help="run the checker's own cases")
    args = parser.parse_args(argv[1:])
    if args.selftest:
        return selftest()
    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parent.parent
    if not (root / "docs").is_dir():
        print(f"check_doc_includes: no docs/ under {root}", file=sys.stderr)
        return 2
    return check(root)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
