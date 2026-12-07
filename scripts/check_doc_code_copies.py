#!/usr/bin/env python3
"""Fail on a hand-copied source listing that no longer matches the source.

A fenced block that opens with a comment naming a repository source file is a **transcription
claim**: the page says "this is `src/…`, as it was when I copied it". #219 and #645 both found the
same rot — a copy that had stopped being true — and the doc gates cannot read a code block the way
they read a `path:NNN` anchor.

Every claim is therefore compared with the file it names, whether it cites a bare path (`src/x.rs`)
or a range (`src/x.rs:1127-1185`). The block and the source are reduced to tokens — identifiers,
numbers, string literals and punctuation, with `//` and `/* */` comments removed — and the block's
tokens must occur **in order** in the source. That tolerates what a teaching excerpt legitimately
does (re-wrap a line, re-indent, reword a comment) and fails on what it must not (a renamed
identifier, a changed literal, an operator that moved). A `...` or `/* … */` line splits the block
into independently-checked pieces, so an abridged listing still proves the lines it kept.

A block that is deliberately a diagram or a paraphrase opts out by writing `(illustrative)` (or
`(paraphrased)`) on its claim line; the opt-out is explicit and greppable.

The fix for a claim that *is* a copy is to stop copying: `{{#include path:anchor}}` (with
`// ANCHOR: name` markers) or `{{#include path:start:end}}` renders the source itself — see
`docs/GATE-CONTRACT.md`. `scripts/check_doc_includes.py` proves those directives resolve.

There is deliberately **no migration ledger** any more. #647 introduced one to count the copies as
they were converted; #906 made every claim content-checked, and #911 retired the ledger: a listing
that is verified on every CI run needs no bookkeeping to be safe, and the curated excerpts that
remain (teaching annotations, composites) are better kept verified than forced into includes.

Usage:

    python3 scripts/check_doc_code_copies.py [--root .] [--list] [--report]
    python3 scripts/check_doc_code_copies.py --selftest

Exit codes: 0 clean, 1 a violation, 2 usage or I/O error. Pure and offline: stdlib only.
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import check_doc_line_anchors as anchors
import docset

#: A fenced block's delimiter.
FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")

#: The provenance claim: the first non-blank line, optionally behind a comment marker, naming a
#: repository source path (`// src/models/qwen2/loader.rs:318 (\`load\`)`). A path that does not
#: resolve in this tree is another tree's citation and is ignored.
CLAIM = re.compile(
    r"^\s*(?://+[!/]?\s*|#\s*|--\s*)?`?"
    r"(?P<path>[\w./-]+\.(?:rs|cu|cuh|metal|py|sh|toml|yml|yaml))"
    r"(?::\d+(?:-\d+)?)?"
)


@dataclass
class Claim:
    doc: str
    line: int
    path: str
    #: The claim line itself (the provenance comment), used for the content-check opt-outs.
    header: str = ""
    #: The block's non-blank body lines after the claim, kept for the content comparison.
    body: list[str] = field(default_factory=list)
    #: The repository file the claim resolves to, if it is of this tree.
    source: str | None = None

    def where(self) -> str:
        return f"{self.doc}:{self.line}"

    def checked_for_content(self) -> bool:
        """Whether this block is compared with the file it names.

        Every claim is: a bare `// src/x.rs` says "this is from x.rs" and a
        `// src/x.rs:1127-1185` adds "there". Both promise the code is still the source's, so both
        are compared token by token. `(illustrative)` / `(paraphrased)` on the claim line opts a
        diagram or a deliberate paraphrase out explicitly.
        """
        lowered = self.header.lower()
        return "illustrative" not in lowered and "paraphrased" not in lowered


@dataclass
class Report:
    claims: list[Claim] = field(default_factory=list)
    #: `(doc, line, detail)` — a block whose body is not an in-order token subsequence of the
    #: file it claims (a stale excerpt).
    content: list[tuple[str, int, str]] = field(default_factory=list)

    def problems(self) -> int:
        return len(self.content)


def repo_paths(root: Path) -> list[str]:
    """Repository-relative file paths, pruned like the other checkers."""
    paths: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if rel.startswith((".git/", "target/", "book/", "reports/")):
            continue
        paths.append(rel)
    return paths


def resolves(token: str, paths: list[str]) -> bool:
    """Whether `token` names a file of this tree (exact, by suffix, or by unique basename)."""
    if token in paths:
        return True
    if "/" in token:
        return any(path.endswith("/" + token) for path in paths)
    return sum(1 for path in paths if path.rsplit("/", 1)[-1] == token) == 1


def resolve_file(token: str, paths: list[str]) -> str | None:
    """The unique repository path `token` names, or None (ambiguous/absent)."""
    if token in paths:
        return token
    if "/" in token:
        hits = [path for path in paths if path.endswith("/" + token)]
    else:
        hits = [path for path in paths if path.rsplit("/", 1)[-1] == token]
    return hits[0] if len(hits) == 1 else None


#: A block splits at `...` / `…` (a whole line, or an inline `/* … */`): each piece is compared
#: independently, so a deliberately abridged listing still proves its surviving lines.
ELIDE_INLINE = re.compile(r"/\*\s*(?:\.\.\.|…)\s*\*/")
ELIDE_LINE = re.compile(r"^(?://+|#|--)?\s*(?:\.\.\.|…)\s*$")

#: Rust-ish tokens: identifiers, numbers, string/char literals, and every other non-space
#: character. Comparing tokens rather than lines tolerates re-wrapping, indentation and a
#: reworded `//` comment — the three ways a teaching excerpt legitimately differs — while still
#: failing when an identifier, literal or operator changed.
TOKEN = re.compile(
    r'"[^"\n]*"|\'(?:\\.|[^\'\\\n])*\''
    r"|[A-Za-z_][A-Za-z0-9_]*"
    r"|[0-9]+(?:\.[0-9]+)?"
    r"|[^\sA-Za-z0-9_]"
)


def strip_comments(text: str) -> str:
    """Remove `//` and `/* */` comments, keeping string literals intact."""
    out: list[str] = []
    index = 0
    size = len(text)
    while index < size:
        if text.startswith("//", index):
            newline = text.find("\n", index)
            index = size if newline < 0 else newline
        elif text.startswith("/*", index):
            close = text.find("*/", index + 2)
            index = size if close < 0 else close + 2
        elif text[index] == '"':
            end = index + 1
            while end < size and text[end] != '"':
                end += 2 if text[end] == "\\" else 1
            out.append(text[index : end + 1])
            index = end + 1
        else:
            out.append(text[index])
            index += 1
    return "".join(out)


def content_segments(body: list[str]) -> list[str]:
    """The block's abridgement-free pieces, comments removed."""
    pieces: list[str] = []
    current: list[str] = []

    def flush() -> None:
        nonlocal current
        if current:
            pieces.append(" ".join(current))
        current = []

    for line in body:
        stripped = line.strip()
        if not stripped:
            continue
        if ELIDE_LINE.match(stripped):
            flush()
            continue
        parts = ELIDE_INLINE.split(line)
        for position, part in enumerate(parts):
            code = strip_comments(part)
            if code.strip():
                current.append(code)
            if position < len(parts) - 1:
                flush()
    flush()
    return pieces


def first_missing_token(pieces: list[str], source_tokens: list[str]) -> str | None:
    """The first doc token that is not an in-order member of the source token stream."""
    position = 0
    for piece in pieces:
        for token in TOKEN.findall(piece):
            while position < len(source_tokens) and source_tokens[position] != token:
                position += 1
            if position == len(source_tokens):
                return token
            position += 1
    return None


def scan(root: Path, files: list[Path], known: list[str]) -> list[Claim]:
    claims: list[Claim] = []
    for path in files:
        rel = path.relative_to(root).as_posix()
        if any(fnmatch.fnmatch(rel, pattern) for pattern in anchors.FROZEN):
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        fence: str | None = None
        opening = 0
        body: list[str] = []
        for index, text in enumerate(lines + ["```"]):
            match = FENCE.match(text)
            if fence is None and match is not None:
                fence = match.group(1)
                opening = index + 2
                body = []
                continue
            if fence is not None and match is not None and match.group(1)[0] == fence[0]:
                fence = None
                content = [line for line in body if line.strip()]
                if content and "{{#" not in content[0]:
                    header = content[0].strip()
                    claim = CLAIM.match(header)
                    if claim is not None and resolves(claim.group("path"), known):
                        claims.append(
                            Claim(
                                doc=rel,
                                line=opening,
                                path=claim.group("path"),
                                header=header,
                                body=content[1:],
                                source=resolve_file(claim.group("path"), known),
                            )
                        )
                continue
            if fence is not None:
                body.append(text)
    return claims


def check(root: Path, report_out: Report | None = None) -> int:
    try:
        files = docset.scanned(root)
    except docset.ScopeError as error:
        print(f"check_doc_code_copies: {error}", file=sys.stderr)
        return 1
    claims = scan(root, files, repo_paths(root))
    report = Report(claims=claims)
    for claim in claims:
        if not claim.checked_for_content() or claim.source is None:
            continue
        source_text = (root / claim.source).read_text(encoding="utf-8", errors="replace")
        tokens = TOKEN.findall(strip_comments(source_text))
        missing = first_missing_token(content_segments(claim.body), tokens)
        if missing is not None:
            report.content.append(
                (
                    claim.doc,
                    claim.line,
                    f"{claim.source}: {missing!r} is not an in-order token of the file "
                    f"(the block is stale, or mark it `(illustrative)`)",
                )
            )
    if report_out is not None:
        report_out.claims = report.claims
        report_out.content = report.content
    return 1 if report.problems() else 0


def print_report(report: Report) -> None:
    for doc, line, detail in report.content:
        print(f"STALE COPY {doc}:{line}: {detail}")
    print(
        f"check_doc_code_copies: {len(report.claims)} claim(s) in "
        f"{len({claim.doc for claim in report.claims})} document(s), "
        f"{len(report.content)} stale copy/copies"
    )


def selftest() -> int:
    """The checker's own pass/fail cases, in a temp tree."""
    cases: list[tuple[str, bool]] = []

    def run(docs: dict[str, str], src: str = "fn x() {}\n") -> int:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, body in {**{"src/x.rs": src}, **docs}.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(body, encoding="utf-8")
            return check(root)

    cases.append(("a matching copy passes", run({"docs/a.md": "```rust\n// src/x.rs\nfn x() {}\n```\n"}) == 0))
    cases.append(("a stale copy fails", run({"docs/a.md": "```rust\n// src/x.rs\nfn y() {}\n```\n"}) == 1))
    cases.append(
        (
            "a line-numbered copy that matches passes",
            run({"docs/a.md": "```rust\n// src/x.rs:1\nfn x() {}\n```\n"}) == 0,
        )
    )
    cases.append(
        (
            "a line-numbered copy that went stale fails",
            run({"docs/a.md": "```rust\n// src/x.rs:1\nfn y() {}\n```\n"}) == 1,
        )
    )
    cases.append(
        (
            "an elision marker splits the comparison",
            run(
                {"docs/a.md": "```rust\n// src/x.rs:1\nfn x() {\n...\n}\n```\n"},
                src="fn x() {\n    let a = 1;\n}\n",
            )
            == 0,
        )
    )
    cases.append(
        (
            "an illustrative block opts out",
            run({"docs/a.md": "```rust\n// src/x.rs:1 (illustrative)\nfn y() {}\n```\n"}) == 0,
        )
    )
    cases.append(
        (
            "an include is not a claim",
            run({"docs/a.md": "```rust\n{{#include ../src/x.rs:x}}\n```\n"}) == 0,
        )
    )
    cases.append(
        (
            "another tree's path is not a claim",
            run({"docs/a.md": "```cuda\n// ggml-cuda.cu\n__global__ void k();\n```\n"}) == 0,
        )
    )
    cases.append(
        (
            "a block with no provenance line is not a claim",
            run({"docs/a.md": "```rust\nfn y() {}\n```\n"}) == 0,
        )
    )
    failures = [name for name, ok in cases if not ok]
    for name in failures:
        print(f"SELFTEST FAIL  {name}", file=sys.stderr)
    if failures:
        print(f"check_doc_code_copies --selftest: {len(failures)} case(s) failed", file=sys.stderr)
        return 1
    print("check_doc_code_copies --selftest: every case passes (the checker bites)")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=None, help="repository root (default: this tree)")
    parser.add_argument("--list", action="store_true", help="print every claim")
    parser.add_argument(
        "--report",
        action="store_true",
        help="print the census (including stale copies) and exit 0",
    )
    parser.add_argument("--selftest", action="store_true", help="run the checker's own cases")
    args = parser.parse_args(argv[1:])

    if args.selftest:
        return selftest()

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parent.parent
    if not (root / "docs").is_dir():
        print(f"check_doc_code_copies: no docs/ under {root}", file=sys.stderr)
        return 2
    report = Report()
    code = check(root, report)
    if args.list:
        for claim in report.claims:
            print(f"{claim.where()} ← {claim.path}")
    print_report(report)
    if code == 1:
        print(
            "check_doc_code_copies: bind the listing with {{#include}} (an ANCHOR block in "
            "the source), or mark an intentionally abridged/paraphrased block `(illustrative)`",
            file=sys.stderr,
        )
    return 0 if args.report else code


if __name__ == "__main__":
    sys.exit(main(sys.argv))
