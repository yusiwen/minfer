# Build

Requirements: **Rust** (edition 2021, no machine learning (ML) framework
dependencies — runtime deps are minimal). A **Nix flake devShell** (`nix develop`)
is available for a batteries-included dev environment.

## The devShell: what it provides, and how to reach it

The flake's `devShells.default` ([`flake.nix`](../flake.nix)) is not only a Rust
toolchain. It is also the **only** source of the docs toolchain: a session that
cannot enter it cannot build the book, and the natural conclusion — "mdBook is
not installed here" — is then wrong.

It contains, all at the pinned versions the CI jobs use:

| Tool | Why it matters |
|---|---|
| `rust` (the `rust-toolchain.toml` pin) | `cargo build/test`, and the `rustfmt` the commit hook runs |
| **`mdbook` 0.4.37** | `scripts/build_book.sh`; the CI jobs pin the same version, so a local build renders what the site ships |
| `uv` | the Python fixture generators (`scripts/gen_*.py`) |
| `pkg-config`, `curl`, `libiconv` | native build deps |
| `git-hooks.nix` pre-commit | the `rustfmt --check` hook (see "Git hooks" below) |

```bash
# plain shell
nix develop

# one command inside it (the form to use in scripts and agent sessions)
nix develop -c scripts/build_book.sh
nix develop -c mdbook --version          # mdbook v0.4.37

# sandboxed agent shell: nix-command/flakes are not enabled by default, and the
# client's scratch dirs are outside the workspace — redirect them
export XDG_CONFIG_HOME=/tmp/dsh-nix-xdg/config XDG_DATA_HOME=/tmp/dsh-nix-xdg/data \
       XDG_STATE_HOME=/tmp/dsh-nix-xdg/state XDG_CACHE_HOME=/tmp/dsh-nix-xdg/cache
nix --extra-experimental-features 'nix-command flakes' \
    develop /path/to/minfer -c scripts/build_book.sh
```

The flake path goes **before** `-c`: everything after `-c` is the command and its
arguments, so `develop -c scripts/build_book.sh /path/to/minfer` hands the path to
`build_book.sh` (`mdbook` then exits 2 with its usage line, because it was given a
directory as a subcommand).

**On macOS the devShell links the binary through the Xcode SDK.** `nix develop`
puts nixpkgs' clang first on `PATH`, and its framework search path covers
nixpkgs' `apple-sdk` packages — not `Metal.framework`, which ships with Xcode.
`crates/minfer-cli/build.rs` therefore adds the real SDK's framework directory
with `-F`, resolved through `/usr/bin/xcrun` with `DEVELOPER_DIR`/`SDKROOT`
stripped: the same route the Metal shader precompile uses
([#809](https://github.com/yusiwen/minfer/issues/809)). Without it the link of
the binary — and of this package's integration tests — dies with
`ld: framework not found Metal`. The flag is printed by every package that
links, because `cargo:rustc-link-arg` never reaches a dependent's final link.

`.envrc` is `use flake`, so when `direnv` is on `PATH` and allowed, the shell sets
itself up on entry. **When it does not:** if `nix` is not on `PATH`, `direnv`
fails with `nix: command not found` and the devShell's tools simply vanish from
the shell — every later `mdbook`/`rustfmt`/`uv` call then looks like a missing
tool. Before drawing that conclusion, look for the binary itself: the Nix
profile (`/nix/var/nix/profiles/default/bin/nix`), the store
(`ls /nix/store/*-mdbook-*/bin`), or `nix develop -c` with the absolute path.
A bare name that is not on `PATH` is not evidence the machine lacks the tool.

**Version drift to watch:** the workflows pin `mdbook@0.4.37`, while the flake
takes `pkgs.mdbook` from nixpkgs — a channel bump can move the devShell ahead of
the CI pin, and the two would then render slightly different HTML. When bumping
nixpkgs, compare `nix develop -c mdbook --version` with the `tool:
mdbook@0.4.37` lines in `.github/workflows/ci.yml` and `docs.yml`.

### The toolchain pin is bypassed by `RUSTUP_TOOLCHAIN`

The toolchain is pinned three times, to the same **1.97.1**:
`flake.nix` (`pkgs.rust-bin.stable."1.97.1".default`, whose rustfmt is 1.9.0),
`rust-toolchain.toml` (`channel = "1.97.1"`), and the CI jobs
(`dtolnay/rust-toolchain@1.97.1`, five sites). `rust-toolchain.toml` is what
makes a plain `cargo` outside the flake reproducible — but **rustup's environment
variable wins over the file**, and the agent shells on this project's boxes
export `RUSTUP_TOOLCHAIN=stable`:

```console
$ rustc --version                                  # cwd = the checkout
rustc 1.99.1
$ rustup show active-toolchain
stable-x86_64-unknown-linux-gnu (overridden by environment variable RUSTUP_TOOLCHAIN)
$ env -u RUSTUP_TOOLCHAIN rustc --version
rustc 1.97.1
```

So in exactly the environment an agent is told to use, the pin is inert. Three
verified ways to reach it:

```bash
env -u RUSTUP_TOOLCHAIN cargo fmt --all --check   # lets rust-toolchain.toml apply
rustup run 1.97.1 cargo test --release            # name the pinned toolchain
nix develop -c cargo fmt --all --check            # the devShell's own rust
```

The rule this implies: **a format verdict, a suite count or a benchmark produced
by a bare `cargo` in such a shell is not the pinned verdict.** The counts in
`scripts/test-baselines.toml` and every CI job are 1.97.1 numbers. The measured
witness (2026-10-29, `nuc11`): a file formatted by the shell's rustfmt 1.10.0
(1.99.1) failed the pinned rustfmt 1.9.0's `cargo fmt --all --check` with one
comment-indent diff, while `master`'s copy of the same file is clean under both
versions.

The pre-commit hook is not a substitute: its `rustfmt --check` gate is installed
by the devShell's `shellHook` (see "Git hooks" below), so a commit made outside
`nix develop` runs no hook at all.

## Build commands

```bash
# CPU + Metal (macOS) — plain build, never touches nvcc
cargo build --release
./target/release/minfer <model.gguf> "hello"

# engine only — no Metal backend, no Apple toolchain (`-p` is required: a bare
# `--no-default-features` at the workspace root applies to every member)
cargo build --release --no-default-features -p minfer
# the binary without Metal: it refuses `--backend metal` by name
cargo build --release -p minfer-cli --no-default-features

# CUDA (NVIDIA GPU) — opt-in feature, requires the CUDA toolkit (nvcc)
cargo build --release --features cuda
# statically-linked cudart (no libcudart.so runtime dep)
cargo build --release --features cuda,cuda_static

# + per-node debug dumps (MINFER_DUMP_DIR)
cargo build --release --features debug_dump
```

## GGUF tooling (F6) — no extra dependencies

`minfer convert` / `quantize` / `split` need no Python, no PyTorch and no
`gguf-py`. Safetensors is parsed as a length-prefixed JSON header plus raw
bytes, and `tokenizer.json`/`config.json` are plain JSON — both through the
already-present `serde_json`. They are host-side file work — no GPU backend is
initialized — and they build in every configuration (CPU, Metal, CUDA). The
writer/encoders and their verification references are documented in
[`GGUF-TOOLING.md`](./GGUF-TOOLING.md).

## Tests

```bash
cargo test --release                         # unit + integration, no model files needed
cargo test --release --no-default-features --lib  # the engine-only configuration's unit tests
cargo fmt --all --check                      # formatting, with the pinned toolchain's rustfmt
scripts/real_model_gates.sh                  # the #[ignore]d real-model gate set (parallel on CPU)
PARALLEL=0 scripts/real_model_gates.sh       # CPU-only serial form
FEATURES=cuda scripts/real_model_gates.sh    # device gate set (serial, one GPU)
scripts/cuda_test.sh                         # the whole CUDA suite on a real GPU, serial
```

Both device wrappers resolve the toolkit from `CUDA_HOME` first, then `nvcc` on `PATH`,
then the historical `/usr/local/cuda-13.0` default, and print the resolved `CUDA_HOME`
and `nvcc --version` before running. A CUDA-required run fails early when no usable
toolkit is found; CPU-only runs tolerate its absence. Cargo-level flags can be passed as
`--no-fail-fast` or repeatable `--cargo-arg ARG`; remaining arguments reach the test
harness after `--`.

The `--no-default-features --lib` line is the configuration a **consumer** gets
(`default-features = false`): it compiles the core without `cli`/`server`/Metal and runs its unit
tests, so a test that reaches into an application module fails there instead of in a consumer's
build ([#791](https://github.com/yusiwen/minfer/issues/791) is exactly that failure). The
`feature-matrix` CI job `cargo check`s the same configuration — and each application feature alone —
but does not run its tests, so this command is the local gate for it; `cargo test --release` uses the
default features and cannot see the difference.

The `#[ignore]`d set needs the cached real models (the 0.5B for the default
configuration, `MINFER_BATCH_TEST_MODEL=…/Qwen3-0.6B-Q8_0.gguf` for the f16 KV
(Key-Value) cache one) and writes temporary session files.
`scripts/real_model_gates.sh` is the documented entry point: it runs **serially**
when `FEATURES` includes `cuda`, which a device build requires (the CUDA state is
a process-wide singleton, issue [#64](https://github.com/yusiwen/minfer/issues/64)),
and **in parallel** otherwise — on a CPU-only build that reason does not exist, and
the parallel harness is where the [server batching
gate](https://github.com/yusiwen/minfer/issues/154) checks its own robustness.
`PARALLEL=1`/`0` overrides.

Each platform's CI job compiles the **test target** as well as the
crate: `cargo test --release --no-run` on the Linux CPU job (implicitly), `cargo test --release
--features cuda --no-run` on the CUDA job and `cargo test --release --no-run` on `build-macos`
([#303](https://github.com/yusiwen/minfer/issues/303)). `cargo build` does not compile
`#[cfg(test)]`, and a macOS-only test module was invisible for eleven days because of it.

The macOS job cannot run them: GitHub's hosted runner has no Metal device
([#674](https://github.com/yusiwen/minfer/issues/674), measured — 13 device tests fail with no
`MPS:` line in the log), so the device gate is `scripts/mac_gate.sh` on a Mac, and a Metal-path PR
must paste its record into the PR body ([#678](https://github.com/yusiwen/minfer/issues/678)).
A self-hosted runner would replace that manual record:
[`scripts/install_mac_runner.sh`](../scripts/install_mac_runner.sh) installs one on an Apple Silicon
Mac, and [#674](https://github.com/yusiwen/minfer/issues/674) tracks the job, the frozen baseline
and the branch-protection step. None of it is enabled yet.

Those three jobs are skipped when the change classifier finds no code change (ADR-0025): a
docs-only change runs the doc gates instead, and the suite still runs whenever the suite ledger
moves. Since the KV storage format became **per engine**
([#99](https://github.com/yusiwen/minfer/issues/99)), the parallel harness no
longer makes one gate size another gate's KV regions. The current counts live in
[`TEST-BASELINES.md`](./TEST-BASELINES.md) and its ledger `scripts/test-baselines.toml`, each
record dated, box-labelled and command-labelled.

Four fixes now make the parallel form trustworthy:

- the [server batching
  gate](https://github.com/yusiwen/minfer/issues/154) (interleaved matched pairs, a **sign-test**
  verdict since [#195](https://github.com/yusiwen/minfer/issues/195) — nine pairs, refusing only at
  seven)
- [#158](https://github.com/yusiwen/minfer/issues/158) (a work bound instead of absolute wall-clock
  deadlines)
- [#160](https://github.com/yusiwen/minfer/issues/160) (every `while engine.busy()` stepper in the
  server gates routed through one shared per-step `WorkBound` — progress plus a step budget, both
  counted, never a clock)
- [#196](https://github.com/yusiwen/minfer/issues/196) (the production `serve_loop` itself carries
  the counted no-progress bound `STALL_STEP_LIMIT` = 64 consecutive steps, so the two gates that
  drive it are wedge-proof too, and a wedged server answers every live and queued request once and
  publishes `minfer_worker_stalled_total` instead of spinning)

A wedge injected with `MINFER_TEST_TICK=wedge` now fails each of those gates in **seconds** instead of
hanging the suite. The fifth fix, the per-run progress bound
([#198](https://github.com/yusiwen/minfer/issues/198)), catches `=spin`: a run the worker steps
around without progress for `RUN_STALL_STEP_LIMIT` = 64 work units is answered
`500 the run made no progress` and its slot freed, so the two `serve_loop` gates now fail fast
there too — the `spin` mutation run no longer needs `--skip`.

The wall-clock bounds that remain are **named backstops, not verdicts**: the two `run_cli`
child-process ceilings (1800s for the real-model sessions, 60s for the no-model registry cases;
`MINFER_CLI_WATCHDOG_SECS` overrides both) and the `serve_loop` feeder's `FEEDER_POLL_BACKSTOP`, now
the last resort for a worker whose published metrics never settle rather than the only way out of a
wedge.

The rules behind all of this are [`GATE-CONTRACT.md`](./GATE-CONTRACT.md) §3/§4. The full records
are [`ARCHITECTURE-EXECUTION-PLAN.md`](./ARCHITECTURE-EXECUTION-PLAN.md) §test-infrastructure.

## Git hooks (git-hooks.nix)

The formatting gate is provided by [git-hooks.nix](https://github.com/cachix/git-hooks.nix)
(flake input) instead of a Cargo dev-dependency. It is pinned in `flake.lock`, and
the `rustfmt --check` hook runs with the project's pinned toolchain (1.97.1).

- The hook is **installed when entering the devShell** (`nix develop` installs
  `.git/hooks/pre-commit` + the `.pre-commit-config.yaml` symlink into the nix
  store). Committing **outside** the shell has no hook — those contributors
  should run `cargo fmt --all -- --check` manually first.
- Format drift is rejected, not auto-fixed: run `cargo fmt --all`, re-stage the
  changed files, then commit again.
- The same check runs sandboxed as a derivation: `nix flake check`
  (`checks.pre-commit-check`), or `nix develop -c pre-commit run --all-files`.
- **CI enforces it too** ([#211](https://github.com/yusiwen/minfer/issues/211)):
  the `test-linux-cpu` job runs `cargo fmt --all --check` before the suite, with
  the toolchain step installing the `rustfmt` component *for the pinned 1.97.1*
  (`dtolnay/rust-toolchain@1.97.1` + `components: rustfmt` — 1.97.1 ships no
  rustfmt by default). The pinned toolchain's rustfmt is used deliberately, never
  `stable`'s: a formatter that disagrees with the toolchain is exactly how a
  "green CI, red hook" split appears.
- **In a nested worktree** (`.worktrees/<scope>`, the documented parallel-work
  shape) only tracked files exist, so the ignored `.pre-commit-config.yaml` is
  absent and `pre-commit run` cannot work. The substitute is the CI command
  itself, after installing the component once:
  `rustup component add rustfmt --toolchain 1.97.1 && cargo fmt --all --check`.
  `cargo fmt` reads `rust-toolchain.toml`, so it uses the pinned rustfmt rather
  than whichever one `stable` happens to carry.

## macOS / Metal notes

On macOS the Metal backend is the `metal` cargo feature, on by default
(`default = ["cli", "metal"]`): `build.rs` compiles `src/metal/kernels/` → a
precompiled `.metallib` via `/usr/bin/xcrun` at build time (no per-run shader
compile). A build whose shaders do not compile **fails**, naming the remedy
(`xcodebuild -downloadComponent MetalToolchain`) and the opt-in below — a silent
fallback to runtime shader compilation is exactly the state that made the suite
fail on a machine that looked fixed
([#788](https://github.com/yusiwen/minfer/issues/788), [ADR-0009](adr/0009-a-failure-is-an-error-never-a-silent-fallback.md)).

- `MINFER_METAL_FORCE_SHADER_SOURCE=1` compiles the shaders from source at first
  run instead of building the metallib — the deliberate fallback (`#788`).
- `MINFER_METAL_XCRUN` overrides the compiler the build script asks for (default
  `/usr/bin/xcrun`); it is a diagnostic knob, and how the failure path is
  exercised on a box that already has the component.
- A **cross-check** of the macOS target from another host
  (`cargo check --target aarch64-apple-darwin`) has no Apple toolchain by
  definition: pass `MINFER_METAL_FORCE_SHADER_SOURCE=1`.

With `--no-default-features` the feature is off and the build touches no Apple
toolchain at all: no metallib, no `-F <SDK>` framework search path, no `xcrun`
(the build script prints one warning as the marker), and none of the `objc2`
dependencies is resolved. `--no-default-features --features cli` gives the
binary without the backend; `--backend metal` then refuses by name — "the Metal
backend is compiled only with --features metal" — rather than falling back to
the CPU ([ADR-0080](adr/0080-the-metal-backend-is-a-cargo-feature-and-a-metal-less-build-refuses-the-name.md)).

## CUDA build details

- nvcc is located via `PATH`, `CUDA_HOME`/`CUDA_PATH` (e.g. `/usr/local/cuda`);
  with `--features cuda` a missing toolkit is a **hard error** (with a clear
  message), and plain builds never touch nvcc at all.
- The host compiler is auto-detected: nvcc's default works when compatible;
  otherwise the first accepted GCC is pinned via `-ccbin` (e.g. a nix devShell
  putting GCC 15 first while CUDA 13 accepts ≤ GCC 13). Force one with
  `MINFER_CUDA_CCBIN=/path/to/g++`.
- GPU architectures are auto-detected from what the toolkit accepts (SASS for
  `sm_70`…`sm_121` as available, plus PTX for the highest and a backward-JIT
  `compute_70`/`compute_72` PTX) — one binary covers older and newer GPUs.
  The candidate list includes **sm_87/sm_88 (Jetson Orin)** explicitly: the
  device-tier gate routes sm_87 to the int8 BT path, which is compiled out of
  any PTX below sm_80 — native SASS per target is mandatory because PTX JITs
  forward only (docs 105–106, plan §14 R9). The minimum is **sm_70 (Volta)**: the
  kernels in `src/cuda/kernels/*.cu` use warp matrix multiply-accumulate (WMMA)
  tensor cores (`nvcuda::wmma`), which require sm_70+, so Pascal (sm_61) is not a
  target. The Volta V100/Titan-V (sm_70/72) PTX is only emitted when nvcc
  supports it: CUDA 12.x does, **CUDA 13 removed Volta**, so keep Volta coverage
  by building with CUDA 12.8 (the only version supporting Volta + the Blackwell
  RTX 50 sm_120/121, which needs ≥ 12.8).
- **cudart linking** (mirrors llama.cpp's `GGML_STATIC`): by default `-lcudart`
  is a shared link, so the binary NEEDEDs `libcudart.so.N` and requires the CUDA
  toolkit runtime on the machine (an rpath to `<cuda_home>/lib64` is baked
  in). Adding `cuda_static` links `libcudart_static.a` instead: the binary has
  **no** `libcudart.so` NEEDED dependency and only needs the NVIDIA driver
  (`libcuda.so.1`, dlopen'd lazily at runtime) + libstdc++ — deployable without
  a CUDA toolkit. The driver is never a link-time dependency in either mode.
- In CUDA builds the int8 tensor-core matrix-matrix quantized (MMQ) prefill path is **default-on**
  (runtime gates `MINFER_MMQ*`, see the README's
  [Performance](https://github.com/yusiwen/minfer/blob/master/README.md#performance) section /
  [CUDA_OPTIMIZATION.md](CUDA_OPTIMIZATION.md)).
