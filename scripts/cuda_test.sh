#!/usr/bin/env bash
# Run the CUDA suite the way the device expects to be used.
#
# The CUDA device state is a process-wide singleton (`CudaState`): its MMQ memo,
# captured graph execs and stream/pool state are shared by every test in the
# process. The test harness runs test functions in parallel threads by default, so
# one test can clear or populate those caches while another is measuring a forward
# — which shows up as a *within-test* determinism failure (issue #64).
#
# Serial execution removes that interleaving. It is also what the real-model CPU
# tests in docs/KNOWN-CPU-ISSUES-2026-08-29.md already do, for the same reason.
#
# The suite targets are selected explicitly (--lib --bins --tests): a bare
# `cargo test` also *builds* every `[[example]]`, and an example whose link line
# is broken then fails the run without executing a single test (#787). The CUDA
# example keeps its own gate — `cargo build --release --features cuda --examples`
# in the `build-linux-cuda` CI job — so this wrapper stays about the tests.
#
# Usage:
#   scripts/cuda_test.sh [--no-fail-fast] [--cargo-arg ARG]... [extra test-harness args...]
#
# Cargo-level flags go before the test-harness arguments: --no-fail-fast is
# accepted directly and --cargo-arg ARG forwards any other cargo test flag
# (repeatable). Remaining arguments stay after `--` and reach the test harness.
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/cuda_toolkit.sh
cuda_toolkit_init
if [ "$cuda_toolkit_found" -ne 1 ]; then
    echo "cuda_test.sh: no usable CUDA toolkit (set CUDA_HOME or put nvcc on PATH)" >&2
    exit 1
fi

cargo_args=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --no-fail-fast)
            cargo_args+=("$1")
            shift
            ;;
        --cargo-arg)
            if [ "$#" -lt 2 ]; then
                echo "cuda_test.sh: --cargo-arg needs a value" >&2
                exit 2
            fi
            cargo_args+=("$2")
            shift 2
            ;;
        --cargo-arg=*)
            cargo_args+=("${1#--cargo-arg=}")
            shift
            ;;
        *)
            break
            ;;
    esac
done

if [ "${#cargo_args[@]}" -gt 0 ]; then
    cargo test --release --features cuda --lib --bins --tests "${cargo_args[@]}" -- --test-threads=1 "$@"
else
    cargo test --release --features cuda --lib --bins --tests -- --test-threads=1 "$@"
fi
