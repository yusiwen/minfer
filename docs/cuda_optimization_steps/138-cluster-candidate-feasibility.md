# 138 · #894 candidate 1 — cluster-shared B panel: **not taken, and the reason is the build's arch list**

> **Result**: the cheapest structural candidate (two blocks in a thread-block cluster sharing one B tile
> through distributed shared memory) was costed before being built, and **rejected**: the CUDA build
> targets **twelve architectures** (`sm_75 … sm_121`), and `__cluster_dims__` is rejected for every one below
> Hopper, so clusters would need a **build-system change** (guarded bodies + `cudaLaunchKernelEx`, or a
> per-TU arch split) *before* any kernel work — for a ceiling of **≤1.3×** on a **4.22×** gap.
> **Date**: 2026-12-08. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0).

## 1. The candidate, and the price it was going to pay

Record 137: llama.cpp moves **4.22×** fewer sectors, so the gap is bytes per output tile. Two blocks that
share a `by` (same weight rows) read the same B panel. A cluster could let each stage half and map the
other half through distributed shared memory (DSMEM), halving B sectors at unchanged occupancy. Ceiling:
the **B share of our sectors** (≈30% for the long-K classes), which is a **≤1.3×** answer to a **4.22×**
gap.

## 2. What the feasibility probe found

A minimal probe (a `__cluster_dims__(2,1,1)` kernel whose blocks exchange a sentinel through
`cooperative_groups::cluster_group::map_shared_rank`) does not compile in this build:

```
src/cuda/kernels/cluster_probe.cu(19): error: __cluster_dims__ is not supported for this GPU architecture
src/cuda/kernels/cluster_probe.cu(21): error: namespace "cooperative_groups" has no member "cluster_group"
```

The build's own warning names the cause:

```
CUDA: host compiler nvcc default; cudart shared (default);
targets sm_75, sm_80, sm_86, sm_87, sm_88, sm_89, sm_90, sm_100, sm_103, sm_110, sm_120, sm_121;
PTX compute_121
```

`build.rs` compiles **every** translation unit for **all twelve** targets; six of them predate Hopper, and
the cluster attribute (and the cluster parts of `cooperative_groups`) do not exist there. The device is
sm_121-class, but the *binary* must still compile for the others.

## 3. The two ways out, and what each costs

| path | what it changes | cost |
|---|---|---|
| **Guarded bodies + runtime cluster launch** | `#if __CUDA_ARCH__ >= 900` around the body, inline PTX (`mapa.shared::cluster`, `barrier.cluster`) instead of `cooperative_groups`, and `cudaLaunchKernelEx` with `cudaLaunchAttributeClusterDimension` | a new launch path in an executor that already manages capture/replay; the kernel must fail gracefully on pre-Hopper devices where the attribute is rejected |
| **Per-TU arch split** | a sm_90+-only translation unit, with `build.rs` overriding the arch list for that one file | changes the build's invariants (one arch list for all TUs) and the pre-warm/opt-in plumbing that assumes it |

Neither is a "small first step": both are build-and-executor work, and only then does the DSMEM staging
design begin. The ceiling is **1/14th of the gap**.

## 4. Decision

**Candidate 1 is not taken.** The trade is a build-system change plus a new launch mechanism plus a DSMEM
staging rewrite, to remove at most ~30% of our sectors on long-K classes. The measured deficit is 4.22×,
and llama.cpp's advantage comes from its **panel-wide** staging (record 137) — candidate 2, which needs no
new launch mechanism.

If a cluster ever becomes attractive for another reason (e.g. a future kernel that *must* share a tile),
the two paths above are recorded here, and the build's arch list is the first thing to settle.

<- [137 · #894 task 1: llama.cpp re-measured on our protocol](./137-llama-vs-minfer-sectors.md) · [Index](./index.md)
