# 230 · #1155 — the hash gate reads bench-fixture comments: two pre-merge labels repointed, one ledgered

<!-- doc-hashes: history -->

> **Result**: `scripts/check_doc_hashes.py` scanned markdown only, so commit hashes cited in
> `scripts/bench_cells/*.toml` comments were never resolved or repointed. The gate now reads every
> bench fixture's `#` comments as a second scope: a **bare** 7-40 hex token (the fixtures do not
> backtick every hash), except a segment of a `GPU-<uuid>` device id and a digest immediately
> followed by an ellipsis (`…` / `...`) on a `sha256` / `binary` line (a truncated artifact
> checksum, not a commit). TOML strings are not comments; a fixture comment has no history marker,
> so an unresolvable locator there is repaired to its **merged tree-twin** or pinned in the shared
> `scripts/doc-hashes.toml` ledger, and a citation only a fixture makes keeps its ledger entry from
> going stale. **The extended gate ran red first**: four unexcused tokens in three fixtures —
> `1795926` (`1110-gb10.toml:63`), `cbb219f` (`851-gb10.toml:45`) and `45cf462` twice
> (`1074-05b-attrib-nuc11.toml:21`, `1074-regression-nuc11.toml:11`). The first two are the
> pre-merge labels #1155 names and were repointed to their merged tree-twins (`77819d4`,
> `02642f4`; both trees verified identical); the third is the nuc11 #1068 artifact directory
> `minfer-1068-45cf462` in the #1074 commands, whose branch commit is the merged `f4bfc5d`
> (`pre-rewrite`, tree-identical) — kept as an artifact name and pinned in the ledger. The gate now
> reads **88 fixture citations in 35 of the 44 fixtures** (29 distinct tokens); with the docs it
> reports **1,573 hash tokens seen (1,485 markdown + 88 fixture), 1,253 resolve, 320 unresolvable
> (all excused), 0 unexcused, 0 stale ledger entries, 0 stale markers**; the selftest gained
> **nine** fixture cases and passes.
> **Commit**: PR [#1177](https://github.com/yusiwen/minfer/pull/1177) merged as `fdafd1c7` (rebase):
> `scripts/check_doc_hashes.py`, the two fixture comments, `scripts/doc-hashes.toml`,
> `docs/GATE-CONTRACT.md`, record 230, SUMMARY/index.
> **ADR**: none — a checker's scope and its token classification; no runtime, file-format, op,
> default or gate-contract change beyond the citation rule's own wording (as in #1165).
> **Date**: 2026-12-29. **Box**: `dgxspark` (aarch64, GB10 sm_121; CPU-only check, no device used).
> **Issue**: [#1155](https://github.com/yusiwen/minfer/issues/1155) (filed from the #851 docs-hash
> repoint, record [221](./221-hd64-elem-4cell-attention.md); the other half of the same class is
> record [219](./219-q5k-decode-shape-table.md)'s #1148 window).

## 1. Background — markdown was the whole scope, and fixtures were not markdown

The doc-hash gate (`#684`, record [219]'s repoint) reads every tracked `*.md` and treats a
**backticked** 7-40 hex token as a commit locator. Two bench fixtures on `master` cited pre-merge
branch commits in their `#` headers, which a rebase merge had rewritten:

<!-- doc-hashes: history -->

- `scripts/bench_cells/1110-gb10.toml:63` — "the original pre-registration is commit `1795926`"
  (the #1148 branch label; merged twin `77819d4`, record 219's window);
- `scripts/bench_cells/851-gb10.toml:45` — "the first pre-registration commit `cbb219f` expected
  134" (the #851 branch label; merged twin `02642f4`, record 221's window).

These tokens are **bare** words in `#` comments, neither backticked nor in a markdown file, so the
markdown scope never saw them. The #1155 ticket offered three routes: extend the gate to fixture
comments, teach the classifier that a comment-only fixture edit is docs and repoint, or state the
boundary in `docs/GATE-CONTRACT.md`. This record takes the first, which is also the only one that
keeps a future stale fixture from landing silently. The pre-registered decision on the issue was to
keep the gate's existing ledger/marker grammar wherever it applies and to keep the rule mechanical.

A survey of the 44 tracked fixtures found 43 distinct hex-like tokens in full-line comments before
writing any code (142 occurrences). Under the token rules, the gate reads 29 distinct tokens in 88
citations: reachable-commit citation styles (backticked and bare),
truncated `sha256`/`binary` prefixes (`ff81f03f…`, `98f1fe50…`, …), `GPU-<uuid>` device ids in
`--gpu` commands, the foreign llama.cpp build `ca3d5a3e1` (already ledgered as `foreign`), and the
#1068 artifact label `minfer-1068-45cf462`. A naive bare-token scan would have raised eight
digest occurrences and forty-six UUID-segment occurrences (six distinct segments), which is why
the token rules below exist rather than "any hex word".

## 2. What changed

<!-- doc-hashes: history -->

- **`scripts/check_doc_hashes.py`**
  - `fixture_files(root)` — `scripts/bench_cells/*.toml`, scanned in `main` and in `check()` when
    the markdown scope is auto-discovered (a caller passing explicit `files` opts in via
    `fixtures=`).
  - `toml_comment(line)` — the `#` comment part of a TOML line, respecting double-quoted strings
    and backslash escapes; a `#` inside a value is not a comment.
  - `fixture_citations(rel, text)` — bare 7-40 hex tokens in `#` comments after stripping
    `GPU-<uuid>` identifiers; a token immediately followed by `…` or `...` on a line that says
    `sha256` or `binary` is a truncated artifact checksum and is skipped. Every other token is a
    `Citation` and goes through the same `resolve()` batch as the markdown tokens.
  - **Shared accounting**: fixture citations count in `report.seen`, `report.resolved`,
    `report.unresolved`, `--list`, and in the ledger's "is this entry cited?" ratchet. A fixture
    failure's message says "repoint it to the merged tree-twin, or pin it in
    `scripts/doc-hashes.toml` (a fixture comment has no history marker)".
  - The module docstring, `--help` text and the fixture-scope line announce the second scope
    (`fixture scope: 44 bench fixture(s) under scripts/bench_cells — their '#' comments are scanned
    for bare commit hashes`).
  - **Selftest**: nine new in-process cases — a stale fixture token fails; a reachable one passes;
    a truncated sha256 digest is not a commit; a GPU UUID is not a commit; a ledger entry covers a
    fixture citation (and keeps the entry non-stale); a config-only fixture passes; a hash inside a
    TOML string is not a comment; a trailing comment is scanned; an untruncated digest-looking
    token is still a locator.
- **`scripts/bench_cells/1110-gb10.toml`** — `1795926` → `77819d4` (same tree; merged twin).
- **`scripts/bench_cells/851-gb10.toml`** — `cbb219f` → `02642f4` (same tree; merged twin).
- **`scripts/doc-hashes.toml`** — header states the fixture scope and the two rules; one new
  `[[exempt]]` entry for `45cf462` (`kind = "pre-rewrite"`, source
  `minfer (pre-rewrite #1068 label)`, reason names the `minfer-1068-45cf462` artifact directory in
  the two #1074 commands and its tree-twin `f4bfc5d`).
- **`docs/GATE-CONTRACT.md` §Citations**: one paragraph states the fixture scope, the two
  non-locator rules, the lack of a fixture marker, and which non-markdown ledgers keep their own
  gates (`status.toml` / `test-baselines.toml`); SUMMARY/index gain record 230.
- No runtime, engine, kernel, fixture value, suite count, benchmark or default changed. The
  fixtures' *commands* are byte-identical apart from the two labels.

## 3. Before and after — the gate bites on the real tree

Extended checker run on `master` (`abdc650f`) before any repair:

```
scripts/bench_cells/1074-05b-attrib-nuc11.toml:21 `45cf462`  unresolvable (...) and unexcused
scripts/bench_cells/1074-regression-nuc11.toml:11 `45cf462`  unresolvable (...) and unexcused
scripts/bench_cells/1110-gb10.toml:63 `1795926`  unresolvable (...) and unexcused
scripts/bench_cells/851-gb10.toml:45 `cbb219f`  unresolvable (...) and unexcused
check_doc_hashes: 1510 hash token(s) seen, 1229 resolve, 281 unresolvable, 4 unexcused, 0 stale ledger entry/entries, 0 stale marker(s)
```

Tree-twin check (`git rev-parse <old>^{tree} == <new>^{tree}`):

<!-- doc-hashes: history -->

| cited label | fixture | tree-twin | same tree? | outcome |
|---|---|---|---|---|
| `1795926` | `1110-gb10.toml:63` | `77819d4` | yes | repointed |
| `cbb219f` | `851-gb10.toml:45` | `02642f4` | yes | repointed |
| `45cf462` | `1074-05b-attrib-nuc11.toml:21`, `1074-regression-nuc11.toml:11` | `f4bfc5d` | yes | pinned `pre-rewrite` (artifact directory name kept) |

After the repairs, the ledger entry and record 230 itself:

```
markdown scope: 412 scanned + 4 excluded = 416 file(s), which is exactly git's 416 tracked `*.md`
fixture scope: 44 bench fixture(s) under scripts/bench_cells — their `#` comments are scanned for bare commit hashes
check_doc_hashes: 1573 hash token(s) seen, 1253 resolve, 320 unresolvable, 0 unexcused, 0 stale ledger entry/entries, 0 stale marker(s)
```

Against `master`'s markdown scope (1,422 tokens, 1,184 resolve, 238 unresolvable), the fixture scope
adds 88 citations: 47 resolve (reachable commits) and 41 unresolvable (39 occurrences of the foreign
`ca3d5a3e1`, already ledgered, and 2 of the pinned `45cf462`). The docs' own tokens rose to 1,485
with record 230, the GATE-CONTRACT paragraph and the SUMMARY/index rows. The foreign llama.cpp build is exempt through the **existing** ledger entry,
which is why the two scopes share one file. The `45cf462` entry is cited only by fixtures and
counts as live, so the "an entry nothing cites is stale" ratchet stays quiet.

## 4. Mutation evidence

<!-- doc-hashes: history -->

- **M1 — ledger without `45cf462`** (`--ledger` a copy of the ledger with that entry removed):
  `2` fixture failures on the two #1074 lines (`scripts/bench_cells/1074-05b-attrib-nuc11.toml:21`,
  `scripts/bench_cells/1074-regression-nuc11.toml:11`) and `8 unexcused` in all (the 2 fixture
  tokens plus record 230's six `45cf462` citations); with the entry present, `0 unexcused`. The pin
  is doing the work, not a stale entry.
- **M2 — one repointed label restored** (`77819d4` → `1795926` in `1110-gb10.toml`): the checker
  fails on `1110-gb10.toml:63 1795926 unresolvable … and unexcused`, `1 unexcused`; restored →
  clean. Same for `cbb219f` in `851-gb10.toml`.
- **M3 — the truncated-digest rule removed** (skip the ellipsis guard): the eight truncated
  `sha256`/`binary` prefixes (`ff81f03f`, `98f1fe50`, `925946ab`, `2aaf0c7b`, `ea1288cb`,
  `bde89c34`, `17a3e3ee`, `43401a8e`) fail as unresolvable tokens; restored → clean. This is the
  false-positive class the rule exists for.
- **M4 — the GPU-UUID strip removed**: `46` fixture failures: every UUID segment on the 23
  `--gpu` comment lines (`2645914f`, `589aa581df2c`, `486e000f`, `d4543516f352`, `5e8c7119`,
  `2c8f1ce0a66f`; six distinct tokens); restored → clean.
- The selftest's own cases cover each rule in both directions (a stale fixture token still fails,
  each excluded shape passes, a ledgered fixture token passes and keeps its entry live).

## 5. Verification

- **`python3 scripts/check_doc_hashes.py`** — clean: `1,573 tokens, 1,253 resolve, 320
  unresolvable, 0 unexcused, 0 stale ledger entry/entries, 0 stale marker(s)`; scope lines as above
  (416 tracked markdown, 44 fixtures; 35 fixtures carry at least one hash citation).
- **`python3 scripts/check_doc_hashes.py --selftest`** — every case passes (30 case sites before,
  nine fixture cases added).
- **Doc gates** — `check_docs_links`, `check_doc_line_anchors`, `check_doc_counts`,
  `check_doc_hashes`, `check_doc_code_copies`, `check_doc_includes`, `check_doc_pins`,
  `check_doc_citations`, `check_anchor_drift origin/master`, `check_status --check`,
  `check_baselines --check`, `check_book_coverage`, `check_figures --strict`, `check_adr`,
  `check_env_vars`, `check_support_matrix`, `check_dead_code_annotations`, `check_source_layout`,
  `classify_changes --selftest`, `git diff --check` — all green on the branch; `check-docs` in CI
  runs the same set (plus `build_book.sh` and `check_book_links`).
- **Counts untouched**: no test added/removed, so TEST-BASELINES and `scripts/test-baselines.toml`
  are unchanged (the CPU/CUDA suites were not re-run for a docs/tooling change; CI's code jobs
  still run because `scripts/` and `scripts/bench_cells/*.toml` classify as `rust`).
- **No benchmark window, no README/SVG, no ADR, no launch-site fixture** — the fixtures' values and
  commands are unchanged apart from the two repointed labels.

## 6. Scope, boundary and lessons

- **Scope**: one checker (`scripts/check_doc_hashes.py`) extended with a fixture-comment scope, its
  nine selftest cases, two fixture comment repoints, one ledger entry, one GATE-CONTRACT paragraph,
  record 230 and SUMMARY/index. The other non-markdown ledgers keep their own gates
  (`scripts/status.toml` → `check_status.py`, `scripts/test-baselines.toml` →
  `check_baselines.py`); bench-fixture comments are the one non-markdown class the hash gate owns.
- **Lessons**:
  1. **A hash gate's scope is part of its claim.** "No document cites a stale commit" was true of
     the markdown only; the fixtures carried two stale pre-merge labels for weeks because they are
     run recipes, not documents. The ticketed fix (`#1155`) was found by *noticing* the boundary
     during a repoint, not by a failing gate.
  2. **Scope extension needs token rules, not just a new glob.** Fixture comments are full of
     non-history hex (device UUIDs, truncated binary digests); the first design that named those
     two shapes explicitly avoided 14 false positives, and mutations M3/M4 prove both rules are
     load-bearing.
  3. **`#1068`'s artifact label is history, not a typo.** `45cf462` is a real pre-merge commit
     (same tree as `f4bfc5d`) that names an archived binary directory; repointing it to the merged
     twin would make the recorded command disagree with the artifact on disk, so it belongs in the
     ledger with its reason, which is the distinction the ledger exists for.
  4. **One ledger, two scopes.** Sharing `scripts/doc-hashes.toml` between markdown and fixtures
     keeps the foreign `ca3d5a3e1` exemption in one place and makes the "nothing cites it" ratchet
     honest for both scopes; a second ledger would have needed its own stale check.

← [229 · #1117: Q8_0 prefill-plane device gate](./229-q80-prefill-plane-device-gate.md) ·
[Index](./index.md) · [#1155](https://github.com/yusiwen/minfer/issues/1155)
