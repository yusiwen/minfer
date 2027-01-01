# 225 · #1140 + #1163 — one pin grammar for the checker and the Repoint-pins bot

> **Result**: `scripts/repoint_unreachable_pins.py` now uses `scripts/check_doc_pins.py`'s pin grammar
> instead of its own narrower one. A chapter pin is accepted **case-insensitively** (`lines verified
> at`, #1140) and **across a blockquote-wrapped line** (`Lines verified` then `> at` then the hash, chapter
> 09, #1163), exactly as the checker judges it; the bot rewrites the hash **in place** (capitalization,
> phrase and wrapping preserved), scans only the chapter headers the checker scans, and its selftest
> now runs in `check-docs`. Both escapes that had left master red until a manual follow-up are closed:
> the lowercase ch05 pin after #1109 (PR #1139) and the wrapped ch09 pin after #1162 (PR #1164).
> **Commit**: tooling `74d120f`; selftest follow-up `1e3e31b`. **Date**: 2026-12-28. **Box**: no device
> run — Linux aarch64 host / CI; both scripts are stdlib-only and offline.

## 1. Background — two scripts, two pin grammars

A walkthrough chapter dates itself with a `Lines verified at <rev>` sentence in its header. The
pin is the chapter's claim about the tree its `path:NNN` references describe. `check_doc_pins.py`
accepts the sentence in several forms: the phrase is case-insensitive, and chapter 09 wraps it
across two blockquote lines:

```
> ... Lines verified
> at `a16454a913c3d0b42399035f6731dbef348d051c` (2026-12-28).
```

`repoint_unreachable_pins.py` is the Repoint-pins bot that repairs pins a rebase-merge left on an
unreachable branch commit. It matched only a single-line, capitalised `Lines verified at` followed
by a backticked 7–40 hex hash. A pin the checker accepted could therefore be invisible to the bot,
and `check_doc_hashes` then flagged it on master:

- **#1140** — after #1109's merge, the bot moved six capitalised pins but skipped chapter 05's
  lowercase `lines verified at ...`; master went red with **9 unexcused hashes** and two stale
  `check_doc_pins` findings until the manual follow-up PR #1139 (which also normalised the sentence).
- **#1163** — after the D7 merge (#1162), the bot moved the pins in chapters 01/12/15 but skipped
  chapter 09's wrapped pin; `check_doc_hashes` reported **3 unexcused** tokens (record 224's two
  branch hashes plus the ch09 pin), fixed by hand in PR #1164.

Both times, the checker and the bot disagreed about what a pin is. CI also did not run the bot's own
`--selftest`, so the narrow grammar was never exercised against the forms the checker accepts.

## 2. What changed

- `scripts/check_doc_pins.py`:
  - `_PIN_SEP` is the single separator between pin tokens: whitespace, optionally crossing the
    blockquote marker of a wrapped line. `PIN` spells the phrase
    (`lines? verified [at|against] [commit]` / `verified at|against [commit]`, case-insensitive) once
    with it;
  - new `pin_match(text)` returns the match on the **raw** chapter header (first `HEADER_LINES`
    lines), so `match.start(1)` is a byte offset into the file and `group(1)` is the revision;
  - `pinned_rev(text)` delegates to `pin_match` — the normalized-header join is gone, so there is
    one matching path for the checker and the bot.
- `scripts/repoint_unreachable_pins.py`:
  - imports `check_doc_pins` and scans the same chapter glob (`docs/inference_e2e_walkthrough/`),
    matching through `pin_match`, so there is no second `PIN` regex and no second notion of scope;
  - `plan`/`apply` carry the hash's byte offset; the rewrite replaces exactly those bytes and
    asserts the bytes still hold the old hash, so the lowercase/wrapped/against-commit sentence
    keeps its form;
  - `--selftest` now builds a scratch repo with **five** pins on an unreachable branch hash:
    canonical `Lines verified at`, lowercase `lines verified at` (#1140), the chapter-09 wrapped form
    (#1163), `lines verified against commit`, and an untwinnable hash (a commit object that does not
exist). It
    cross-checks `check_doc_pins.pinned_rev` before and after, asserts the sentence form survives,
    and asserts the untwinnable pin stays untouched and unresolved.
- `.github/workflows/ci.yml`: a new `check-docs` step, *the pin-repoint bot's own pass/fail cases*,
  right after `check_doc_pins.py --selftest`. The tree-twin rewrite now runs in CI without a merge.
- `docs/GATE-CONTRACT.md`: the Citations section names the shared grammar and the CI selftest.

## 3. Verification

- `python3 scripts/check_doc_pins.py --selftest` — every case passes (6 cases).
- `python3 scripts/repoint_unreachable_pins.py --selftest` — selftest passed (canonical, lowercase,
  wrapped, against-commit, untwinnable; `pinned_rev` before/after; a second pass reports no rewrites).
- `python3 scripts/check_doc_pins.py` on the branch — 16 chapter(s), 16 pinned, 0 finding(s);
  `python3 scripts/repoint_unreachable_pins.py` (dry run) — no rewrites, exit 0.
- `scripts/lint_workflows.sh` — exit 0 (the new CI step lints clean).
- `python3 -W error -m py_compile scripts/check_doc_pins.py scripts/repoint_unreachable_pins.py` —
  clean (no escape warnings).
- **The selftest's tree-twin is a distinct commit** (`1e3e31b`): the first CI run of the new step
  failed. The twin was created with `git commit-tree <tree> -m one` in the same second as the branch
  commit, with the same tree, message and author/committer. Git hashed them identically, so the
  "unreachable branch" was the reachable HEAD and the selftest found nothing to rewrite. The twin now
  carries a different message and the selftest asserts `merged != branch_commit`; the rerun passed.
- Doc gates on the final tree: links 2592 in 406 files, line anchors, pins 16/16, anchor drift 0 stale, hashes 1352 tokens / 1130 resolve / 0 unexcused, includes, counts 81, code copies, citations, baselines, support matrix, env vars 107, build_book, book links/coverage 385 chapters / 15 ledgered, figures 52 / 0 warnings, doc_impact, `git diff --check`.
- **No device work**: neither script touches the engine; the CUDA suite and baselines are unchanged,
  and this record changes no test count.

## 4. Lessons

1. **A checker and its repair bot must share one grammar.** Two regexes for the same sentence
   diverged on case and on line wrapping; each divergence cost a red master and a manual PR. Import
   the authority instead of restating it.
2. **Test the rewrite where it is cheap.** The bot's tree-twin rewrite only ran on a merge push;
   a five-pin scratch-repo selftest in `check-docs` exercises every accepted pin form on ordinary PRs.
3. **Rewrite the token, not the sentence.** Replacing the hash by offset preserves the chapter's own
   capitalization and wrapping. The bot has no business normalizing prose it did not author.
4. **A synthetic commit pair must be provably distinct.** Same-second `commit-tree` with the same
   tree, message and identity reproduces the branch hash; make the twin differ in content and assert
   it, or the "unreachable" fixture silently becomes reachable (CI caught this in the new selftest).

← [224 · #1133: optional-plane skip visibility](./224-optional-plane-skip-visibility.md) · [Index](./index.md)
