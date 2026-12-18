#!/usr/bin/env bash
# Shared CUDA toolkit resolution for the device wrappers.
#
# Source this file and call `cuda_toolkit_init`. Resolution order:
#   1. an explicit CUDA_HOME;
#   2. nvcc already on PATH (the toolkit root is derived from its real location);
#   3. the historical /usr/local/cuda-13.0 default.
#
# The chosen root is exported as CUDA_HOME, and only an existing <root>/bin is
# prepended to PATH. The wrapper prints CUDA_HOME and the full `nvcc --version`
# output so a log names the toolkit it used. `cuda_toolkit_found` is 1 only when an
# executable nvcc answered `--version`; callers decide whether a missing toolkit is
# fatal (cuda_test.sh and FEATURES=cuda gates) or harmless (CPU-only real-model runs on a
# host without CUDA).
#
# This file is sourced, not executed. It keeps the resolution in one place because
# both wrappers must start from the same toolkit and print the same evidence.

cuda_toolkit_found=0

cuda_toolkit_init() {
    local root="" nvcc="" nvcc_path="" resolved="" origin=""

    cuda_toolkit_found=0
    if [ -n "${CUDA_HOME:-}" ]; then
        root="$CUDA_HOME"
        origin="explicit CUDA_HOME"
        nvcc="$root/bin/nvcc"
        if [ ! -x "$nvcc" ]; then
            nvcc=""
        fi
    else
        nvcc_path="$(command -v nvcc 2>/dev/null || true)"
        if [ -n "$nvcc_path" ]; then
            resolved="$nvcc_path"
            if command -v readlink >/dev/null 2>&1; then
                resolved="$(readlink -f "$nvcc_path" 2>/dev/null || true)"
            fi
            if [ -z "$resolved" ]; then
                resolved="$nvcc_path"
            fi
            nvcc="$resolved"
            root="$(cd "$(dirname "$resolved")/.." 2>/dev/null && pwd -P || true)"
            if [ -z "$root" ]; then
                root="$(dirname "$(dirname "$resolved")")"
            fi
            origin="nvcc on PATH"
        elif [ -d /usr/local/cuda-13.0 ]; then
            root="/usr/local/cuda-13.0"
            origin="default /usr/local/cuda-13.0"
            nvcc="$root/bin/nvcc"
            if [ ! -x "$nvcc" ]; then
                nvcc=""
            fi
        fi
    fi

    if [ -n "$root" ]; then
        export CUDA_HOME="$root"
        if [ -d "$root/bin" ]; then
            export PATH="$root/bin:${PATH:-}"
        fi
        echo "cuda_toolkit: CUDA_HOME=$CUDA_HOME ($origin)"
    else
        echo "cuda_toolkit: CUDA_HOME=<not found> (checked CUDA_HOME, nvcc on PATH, /usr/local/cuda-13.0)"
    fi

    if [ -n "$nvcc" ] && [ -x "$nvcc" ]; then
        echo "cuda_toolkit: nvcc=$nvcc"
        if version="$("$nvcc" --version 2>/dev/null)"; then
            printf '%s\n' "$version" | sed 's/^/cuda_toolkit: /'
            cuda_toolkit_found=1
        else
            echo "cuda_toolkit: $nvcc --version failed" >&2
        fi
    else
        echo "cuda_toolkit: nvcc=<not found>"
    fi
}
