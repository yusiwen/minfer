#!/usr/bin/env bash
# Nested-worktree helper for agent/parallel sessions.
#
# Why nested: an agent session's file policy may be `workspace-write` — the session workspace root
# plus /tmp — so a worktree *beside* the root cannot be written to (and with approval prompts
# disabled there is no way to widen it). `.worktrees/<scope>` lives inside the root instead, which
# works under either policy. See AGENTS.md ("Parallel work in a nested worktree").
#
#   scripts/agent_worktree.sh new <scope> <branch>   create <main>/.worktrees/<scope> on <branch>
#   scripts/agent_worktree.sh rm  <scope>            remove it (with its target/), then prune
#   scripts/agent_worktree.sh list                   this repository's worktrees
#   scripts/agent_worktree.sh selftest               prove the fresh-clone ignore guard (#1050)
#
# `$BASE` overrides the start point (default: origin's HEAD, else origin/master).
# `FORCE=1` skips the `.gitignore` check — the first adoption does that while landing the ignore
# line in the same PR.
set -euo pipefail

self_path=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")

# #1050: the ignore guard below probes the directory-shaped `.worktrees/`, not the bare
# `.worktrees` path. With a directory-only `.gitignore` pattern (`/.worktrees/`) and no
# `.worktrees/` directory yet, `git check-ignore .worktrees` answers "not ignored" even though
# the first nested worktree will be. `selftest` exercises the three acceptance cases in throwaway
# repositories, so this does not regress silently.
selftest() {
  local tmp repo out rc failures=0
  tmp=$(mktemp -d "${TMPDIR:-/tmp}/agent_worktree_selftest.XXXXXX")

  make_repo() {
    local dir=$1 ignore=$2
    mkdir -p "$dir"
    git -C "$dir" init -q -b main
    git -C "$dir" config user.email "selftest@example.invalid"
    git -C "$dir" config user.name "agent_worktree selftest"
    if [ "$ignore" = yes ]; then
      printf '/.worktrees/\n' > "$dir/.gitignore"
    fi
    printf 'agent_worktree selftest\n' > "$dir/README.md"
    git -C "$dir" add -A
    git -C "$dir" commit -q -m init
  }
  pass() { echo "PASS $1"; }
  fail() {
    echo "FAIL $1${2:+: $2}" >&2
    failures=$((failures + 1))
  }

  # 1. Fresh repo, `/.worktrees/` ignored, no `.worktrees/` directory: `new` must succeed.
  repo="$tmp/fresh"
  make_repo "$repo" yes
  rc=0
  out=$(cd "$repo" && BASE=HEAD "$self_path" new fresh-scope fresh-branch 2>&1) || rc=$?
  if [ "$rc" -eq 0 ] && [ -d "$repo/.worktrees/fresh-scope" ]; then
    pass "fresh clone with .worktrees/ ignored creates the worktree without FORCE"
  else
    fail "fresh clone with .worktrees/ ignored" "rc=$rc output=$out"
  fi

  # 2. Same repo without the ignore pattern: `new` must refuse with the guidance.
  repo="$tmp/missing"
  make_repo "$repo" no
  rc=0
  out=$(cd "$repo" && BASE=HEAD "$self_path" new missing-scope missing-branch 2>&1) || rc=$?
  case "$out" in
    *"is not ignored"*) ;;
    *) fail "missing ignore pattern refusal" "guidance absent; rc=$rc output=$out" ;;
  esac
  if [ "$rc" -eq 1 ] && [ ! -e "$repo/.worktrees/missing-scope" ]; then
    pass "missing ignore pattern is refused with the guidance"
  else
    fail "missing ignore pattern refusal" "rc=$rc output=$out"
  fi

  # 3. FORCE=1 still overrides the missing pattern.
  rc=0
  out=$(cd "$repo" && FORCE=1 BASE=HEAD "$self_path" new forced-scope forced-branch 2>&1) || rc=$?
  if [ "$rc" -eq 0 ] && [ -d "$repo/.worktrees/forced-scope" ]; then
    pass "FORCE=1 still overrides the missing ignore pattern"
  else
    fail "FORCE=1 override" "rc=$rc output=$out"
  fi

  rm -rf "$tmp"
  echo "agent_worktree selftest: $((3 - failures))/3 cases pass"
  [ "$failures" -eq 0 ]
}

if [ "${1:-}" = "selftest" ]; then
  [ $# -eq 1 ] || {
    echo "usage: $(basename "$0") selftest" >&2
    exit 2
  }
  selftest
  exit 0
fi

main_root=$(git worktree list --porcelain | awk '/^worktree /{print $2; exit}')
[ -n "${main_root:-}" ] || {
  echo "agent_worktree: not inside a git repository" >&2
  exit 1
}

usage() {
  cat >&2 <<EOF
usage: $(basename "$0") new <scope> <branch> | rm <scope> | list | selftest

  new       create $main_root/.worktrees/<scope> on <branch> (from \$BASE, default origin/HEAD)
  rm        remove it including its target/, then prune; the branch is kept for the merge flow
  list      print \`git worktree list\`
  selftest  prove the fresh-clone ignore guard, missing-pattern refusal and FORCE override
EOF
  exit 2
}

case "${1:-}" in
  new)
    [ $# -eq 3 ] || usage
    scope=$2
    branch=$3
    dir="$main_root/.worktrees/$scope"
    if [ -e "$dir" ]; then
      echo "agent_worktree: $dir already exists" >&2
      exit 1
    fi
    # #1050: directory-shaped probe — `/.worktrees/` in .gitignore is a directory-only
    # pattern, so checking bare `.worktrees` (which does not exist yet in a fresh clone)
    # reports "not ignored" even though the first worktree will be ignored.
    if ! git -C "$main_root" check-ignore -q .worktrees/ && [ "${FORCE:-0}" != 1 ]; then
      cat >&2 <<EOF
agent_worktree: \`.worktrees/\` is not ignored in $main_root, and an unignored nested worktree is a
hazard: the outer tree's \`git status\` shows it as \`?? .worktrees/\` and \`git add -A\` there warns
"adding embedded git repository" and stages it as a gitlink. The line belongs on the default
branch, so every worktree inherits it:

    echo '.worktrees/' >> .gitignore

Commit that, then re-run — or set FORCE=1 to proceed anyway.
EOF
      exit 1
    fi
    base=${BASE:-$(git -C "$main_root" symbolic-ref -q --short refs/remotes/origin/HEAD ||
      echo origin/master)}
    git -C "$main_root" worktree add ".worktrees/$scope" -b "$branch" "$base"
    echo "agent_worktree: created $dir on '$branch' (from $base)"
    echo "agent_worktree: run every later command inside it, with absolute paths — and never point"
    echo "                CARGO_TARGET_DIR at $main_root (it would overwrite its build artifacts)."
    ;;
  rm)
    [ $# -eq 2 ] || usage
    git -C "$main_root" worktree remove --force ".worktrees/$2"
    git -C "$main_root" worktree prune
    echo "agent_worktree: removed $main_root/.worktrees/$2 (branch kept: delete it after the merge)"
    ;;
  list)
    git -C "$main_root" worktree list
    ;;
  *)
    usage
    ;;
esac
