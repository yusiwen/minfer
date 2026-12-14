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
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PIN = re.compile(r"(Lines verified at `)([0-9a-f]{7,40})(`)")
SCOPE = ("docs",)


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


def scan(root: Path) -> list[tuple[Path, int, str]]:
    pins: list[tuple[Path, int, str]] = []
    for base in SCOPE:
        for path in sorted((root / base).rglob("*.md")):
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                for m in PIN.finditer(line):
                    pins.append((path, lineno, m.group(2)))
    return pins


def plan(root: Path) -> tuple[list[tuple[Path, int, str, str]], list[tuple[Path, int, str]]]:
    """Return (rewrites, unresolved): (path, line, old, new) and (path, line, hash)."""
    trees = tree_index(root)
    rewrites: list[tuple[Path, int, str, str]] = []
    unresolved: list[tuple[Path, int, str]] = []
    for path, lineno, h in scan(root):
        if is_reachable(root, h):
            continue
        try:
            tree = tree_of(root, h)
        except subprocess.CalledProcessError:
            unresolved.append((path, lineno, h))  # the object is gone entirely
            continue
        twin = trees.get(tree)
        if twin:
            rewrites.append((path, lineno, h, twin))
        else:
            unresolved.append((path, lineno, h))
    return rewrites, unresolved


def apply(root: Path, rewrites: list[tuple[Path, int, str, str]]) -> int:
    by_file: dict[Path, list[tuple[int, str, str]]] = {}
    for path, lineno, old, new in rewrites:
        by_file.setdefault(path, []).append((lineno, old, new))
    for path, items in by_file.items():
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        for lineno, old, new in items:
            text = lines[lineno - 1]
            lines[lineno - 1] = text.replace(f"`{old}`", f"`{new}`", 1)
        path.write_text("".join(lines), encoding="utf-8")
    return sum(len(v) for v in by_file.values())


def selftest() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        git(root, "init", "-q")
        git(root, "config", "user.email", "t@t")
        git(root, "config", "user.name", "t")
        (root / "docs").mkdir()
        (root / "docs" / "page.md").write_text("Lines verified at `deadbeef`\n")
        git(root, "add", ".")
        git(root, "commit", "-q", "-m", "one")
        branch_hash = git(root, "rev-parse", "--short", "HEAD").stdout.strip()
        tree = git(root, "rev-parse", "HEAD^{tree}").stdout.strip()
        # a second commit with the SAME tree, i.e. the merged twin of a rewritten commit
        merged = git(root, "commit-tree", tree, "-m", "one").stdout.strip()
        git(root, "reset", "-q", "--hard", merged)
        (root / "docs" / "page.md").write_text(f"Lines verified at `{branch_hash}` (2026-01-01).\n")
        rewrites, unresolved = plan(root)
        assert not unresolved, unresolved
        assert len(rewrites) == 1 and rewrites[0][3].startswith(merged[:7]), (rewrites, merged)
        apply(root, rewrites)
        assert f"`{merged[:7]}" in (root / "docs" / "page.md").read_text() or f"`{merged}`" in (root / "docs" / "page.md").read_text()
        rewrites2, unresolved2 = plan(root)
        assert not rewrites2 and not unresolved2, (rewrites2, unresolved2)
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
    for path, lineno, old, new in rewrites:
        print(f"REPOINT {path.relative_to(root)}:{lineno} {old} -> {new}")
    for path, lineno, h in unresolved:
        print(f"UNRESOLVED {path.relative_to(root)}:{lineno} {h} has no reachable tree-twin")
    if args.apply and rewrites:
        n = apply(root, rewrites)
        print(f"repoint_unreachable_pins: rewrote {n} pin(s)")
    return 1 if unresolved else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
