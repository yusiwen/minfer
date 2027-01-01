# 243 · #1197 — Repoint-pins fetches the PR head refs, and an unresolved pin names its case

> **Result**: the `Repoint pins` workflow ran on `master` after #1195 merged and failed: the ten
> walkthrough pins named the **branch** commit `dd0f2ef3…`, a rebase-merge rewrote it to `7472c526…`
> on `master` with an identical tree, and `gh pr merge --rebase --delete-branch` had removed the
> branch server-side — so the workflow's checkout (`+refs/heads/*`) did not carry the pre-merge
> object, `git rev-parse dd0f2ef3^{tree}` failed, and the bot reported every pin as "has no reachable
> tree-twin" (the same message it prints when the object exists without a twin). Decision: **fetch
> the PR head refs in the workflow** (`git fetch --no-tags origin '+refs/pull/*/head:refs/remotes/pull/*'`;
> GitHub keeps `refs/pull/<n>/head` after the merge and the branch deletion), and **name the two
> unresolved cases separately** in `scripts/repoint_unreachable_pins.py` — `object not in clone
> (fetch the pre-merge ref, e.g. refs/pull/*/head; #1197)` vs `has no reachable tree-twin` — so a
> missing fetch is self-diagnosing. The `--selftest` now covers the object-absent case and a
> present-but-no-twin commit alongside the four rewrite forms. Reproduced end-to-end in a fresh
> clone: pre-fetch `rc=1` with the absent message, fetch of `refs/pull/*/head` brings the object,
> the same run rewrites the pin to its tree-twin, second run exits 0. `docs/GATE-CONTRACT.md` and
> the `check-docs` selftest comment say the same. No engine, kernel, test-count or baseline change;
> record 243.
> **Commit**: PR [#1216](https://github.com/yusiwen/minfer/pull/1216) merged as `90f2cc36` (rebase): code + tests `eb2e9125`, docs `90f2cc36`. **ADR**: none — a CI workflow fetch
> and a diagnostic message; no format, op, default, gate rule or engine change. **Date**: 2026-12-30.
> **Issues**: [#1197](https://github.com/yusiwen/minfer/issues/1197),
> [#963](https://github.com/yusiwen/minfer/issues/963),
> [#1140](https://github.com/yusiwen/minfer/issues/1140),
> [#1163](https://github.com/yusiwen/minfer/issues/1163),
> [#1195](https://github.com/yusiwen/minfer/issues/1195).

## 1. Background — the object was never in the checkout

The `Repoint pins` workflow (#963) runs `scripts/repoint_unreachable_pins.py --apply` on every push
to `master`. For a pin whose commit is unreachable from `HEAD`, it reads the commit's **tree**, looks
for the newest reachable commit with the same tree (the merged tree-twin), rewrites the pin, then
commits and pushes as the Actions bot. #1140/#1163 made its pin grammar `check_doc_pins.py`'s so a
pin the checker accepts cannot escape the bot; both rules are described in `docs/GATE-CONTRACT.md`
§"Citations" and [record 225](./225-repoint-pin-grammar.md).

On 2026-12-30, after #1195 merged (`ef1a2cdd`), the `Repoint pins` run on `master` failed with:

```
UNRESOLVED docs/inference_e2e_walkthrough/03-model-dispatch-weights.md:13 dd0f2ef3… has no reachable tree-twin
… (all ten chapters)
```

`dd0f2ef3…` was the `perf/1190-fusedqkv-mmq` code commit; the rebase-merge rewrote it to
`7472c526…` on `master` with the same tree (`d862e06a…`), and `gh pr merge --rebase
--delete-branch` had deleted the branch server-side. `actions/checkout@v5` (`fetch-depth: 0`)
fetches `+refs/heads/*` and tags, so `dd0f2ef3…` was absent from the clone; `git rev-parse
dd0f2ef3^{tree}` failed and `plan()` mapped the exception to the same `Unresolved` tuple as
"object present, no twin". The manual docs repoint PR #1196 rewrote the pins (`dd0f2ef3…` →
`7472c526`), and the next run succeeded with "no pin moved". The bug is ordering-dependent: it
bites whenever a pin names a commit whose only ref was the deleted branch. #1197 asked to fetch
the PR refs (or the missing commits) and/or name the two cases.

## 2. Decision and change

**Both halves: make the object present, and make a missing fetch self-diagnosing.**

- **`.github/workflows/repoint-pins.yml`**: after the full-history checkout, a new step fetches
  the PR head refs:
  ```yaml
  - name: Fetch the PR head refs so a merged-away branch commit is present (#1197)
    run: git fetch --no-tags origin '+refs/pull/*/head:refs/remotes/pull/*'
  ```
  GitHub keeps `refs/pull/<n>/head` for every PR after the merge and after `--delete-branch`.
  Measured on this repository: **749** PR head refs, and the wildcard fetch took **7.7 s**. The
  fetched commits become remote-tracking refs only. `tree_index()` still scans `HEAD`'s history, so
  a pin can only be rewritten to a commit reachable from `master`; fetching never makes a branch
  commit an acceptable target.
- **`scripts/repoint_unreachable_pins.py`**: `Unresolved` now carries a reason: `"absent"` when
  `tree_of()` raises (the object is not in the clone), and `"no-twin"` when the object exists but
  no commit reachable from HEAD carries its tree. `main()` prints
  `UNRESOLVED <path>:<n> <hash> object not in clone (fetch the pre-merge ref, e.g. refs/pull/*/head; #1197)`
  for the first and `… has no reachable tree-twin` for the second; both still exit 1.
- **`--selftest`**: in addition to the four rewrite forms (canonical, lowercase, wrapped,
  against-commit) and the pre-existing untwinnable pin (a 16-hex placeholder, now asserted as the
  `absent` case), the selftest creates a commit whose object exists in the clone but whose tree
  is in no commit reachable from HEAD, and asserts it is reported as `no-twin`. It also asserts
  that the four rewrite forms' branch commit is still an object in the clone while no longer
  reachable from HEAD (the post-fetch state), so the rewrite path is the fetched-object path.
- **`docs/GATE-CONTRACT.md`**: the pin paragraph now states the `refs/pull/*/head` fetch and the
  two unresolved messages; the `check-docs` selftest comment in `.github/workflows/ci.yml` names
  the new selftest cases.
- **No change** to the pin grammar (`check_doc_pins.py`), the rewrite target rule, the workflow's
  push behaviour, any doc pin (the current ten pins are current), any engine source or baseline.

## 3. Verification

- **`scripts/repoint_unreachable_pins.py --selftest`**: passed (all cases above).
- **Real PR refs from the incident**: `git ls-remote origin 'refs/pull/1195/head'` →
  `f29f95d6…`; `git ls-remote origin 'refs/pull/*/head'` → **749** refs; the workflow's exact
  refspec fetched all 749 in **7.7 s**. (The 749 temporary `refs/remotes/pull/*` refs were
  removed after the measurement.)
- **End-to-end reproduction** (`~/.cache/minfer/1197-repro.log`): a temp repo with base `C0`, a
  branch commit `B` (code), a docs commit `W` pinning `B`, a simulated rebase-merge (`B'`/`W'`
  with the same trees over `C0`), the branch deleted and `refs/pull/1/head` left in the source.
  A fresh `--no-local` clone of `master` has **no `B` object**. Pre-fetch, the script prints
  `UNRESOLVED … object not in clone (fetch the pre-merge ref, e.g. refs/pull/*/head; #1197)` and
  exits 1. After the workflow fetch (`+refs/pull/*/head`), `B` is present, a dry run prints
  `REPOINT … B -> B'`, `--apply` rewrites the pin, and a second run exits 0.
- **Current tree**: `python3 scripts/repoint_unreachable_pins.py` on the branch → no rewrites,
  `rc=0`; the ten pins are current.
- **Doc gates**: all 54 pass on the branch; `check_anchor_drift` 0 stale; `lint-workflows` passes
  (`scripts/lint_workflows.sh`: actionlint + shellcheck on the edited workflow).
- **Live path**: no pin moves in this PR, so the merged workflow's new fetch step is checked
  post-merge by a `workflow_dispatch` run on `master` (result in the landing comment); the next
  rebase-merge whose pin names a merged-away branch commit is the real customer.

## 4. Honest scope and lessons

- **Scope**: two workflow files (the Repoint-pins fetch step + the `check-docs` comment), one
  script (`scripts/repoint_unreachable_pins.py`: reason field, message, selftest), one GATE-CONTRACT
  paragraph and record 243. No engine, kernel, bench fixture, test-count or baseline change; no
  pin moved.
- **The workflow change is exercised against GitHub refs, not against a real pin-moving merge in
  this PR**: origin keeps 749 `refs/pull/*/head` refs, the refspec fetches them in 7.7 s, and the
  absent→fetch→rewrite path is reproduced end-to-end in a fresh clone. The `workflow_dispatch`
  run on `master` after the merge checks the YAML and the fetch step in a real Actions checkout.
- **A fetch-only fix would still fail opaquely for a genuinely lost commit**: hence the second
  half, the message split. The selftest keeps both classes pinned.
- **Lessons**:
  1. **"has no reachable tree-twin" was two failures in one message**: an absent object (a
     fetch fix) and a present object with no reachable twin (a human decision). A diagnostic that
     names the case is the difference between a 10-second fix and a one-PR manual repoint.
  2. **A rebase-merge with `--delete-branch` removes the branch ref, not GitHub's PR ref.**
     `refs/pull/*/head` still has the pre-merge commit (749 refs here); fetching them is cheap and
     keeps the existing tree-twin logic working as designed.
  3. **Fetching PR refs must not widen the acceptance rule.** The rewrite target is still the
     newest commit reachable from `HEAD` with the same tree (`tree_index` logs `HEAD`); the
     fetched objects only let `tree_of()` read the old commit's tree.
  4. **Test the failure mode where the object is actually absent.** The dev checkout still had
     `dd0f2ef3…` in its object database, so a dry run there would have passed; reproductions need
     a fresh `--no-local` clone that carries only `master`.

← [242 · #1157: the packed-KV tolerance gate compares pre-divergence logits](./242-c4-packed-kv-pre-divergence-window.md) · [Index](./index.md) · [CUDA optimization ledger](../CUDA_OPTIMIZATION.md)
