# 120 · #865: the FA launch under counters — where the 56% is, and a 2.7% win from the barrier it named (LANDED)

> **Result**: `ncu` reached the kernel (as root; see §1) and attributed the latency the ablations could
> not: `fa_prefill_kv<1,0,1,128>` at `pp2048` runs at **2.02 active warps per scheduler** (one 8-warp
> block resident per SM), **72.5%** of cycles with no eligible warp, **26% of stall cycles on the L1TEX
> scoreboard** (the tile staging) and **11% on `__syncthreads()`** — with the tensor pipe only **38.7%**
> active. Acting on the two named stalls: **three tile buffers plus prefetch-after-compute** (one
> barrier per tile instead of two, two copies in flight) takes the hd-128 launch **382.9 → 372.6 µs
> (−2.7%, nsys median)** and, under ncu's locked clocks, **539.2 → 491.1 µs (−8.9%)**; barrier stalls
> fall **0.78 → 0.64** per issued instruction and the L1TEX scoreboard **1.90 → 1.66**. hd 64 keeps its
> record-119 scheme (flat, +0.5%). **Bit-identical**: 119 of 119 graph-dump files.
> **Bar**: #865's own acceptance (per-launch `nsys` median on the f16 arm, both head dims, bit
> identity). **MET at hd 128; hd 64 unchanged by design.**
> **Commit**: `<this PR>`. **Date**: 2026-11-29. **Box**: `dgxspark` (aarch64, GB10 sm_121,
> driver 580.178.04, CUDA 13.0, ncu 2025.3.1).

## 1. Getting counters at all

Two environment facts, both needed:

1. **Launching through the system loader.** The binary is nix-built (its ELF interpreter is the nix
   glibc), so `ncu`'s injection could not resolve the driver: with `LD_LIBRARY_PATH` pointing at the
   toolkit it reports "failed to connect to the CUDA driver (stub libcuda.so on path?)", and without
   it the binary cannot find `libcudart`. The working form is to launch the *system* loader
   explicitly: `ncu … /lib/ld-linux-aarch64.so.1 --library-path /usr/lib/aarch64-linux-gnu:/usr/local/cuda-13.0/lib64 ./target/release/minfer …`.
2. **Root.** As the login user `ncu` connects but every collection fails with **ERR_NVGPUCTRPERM**
   ("the user does not have permission to access NVIDIA GPU Performance Counters"); the driver
   restricts counters to admin users. `sudo -n` is available here, and the profile below was taken
   through it. (`sudo ncu` leaves a root-owned `/tmp/nvidia`; remove it, or `nsys` later fails with
   "Failed to create directory".)

Also worth knowing for reproducing: a 13-token prompt never reaches FA (the `1 < nt <= 16` band takes
the batched split kernel), so the profile uses `bench -p 512`/`-p 2048`. `ncu` options must come
*before* the loader argument.

## 2. What the counters say (hd 128, `pp2048`, one launch)

| | |
|---|---|
| grid / block | (16, 16) = 256 blocks × 256 threads, 8 warps per block |
| registers / dynamic smem | 128 / 69.63 KB (budget 102.4 KB/SM) |
| duration | 539.17 µs at locked clocks |
| compute (SM) throughput | **32.2%** |
| memory throughput | 23.7% |
| **tensor pipe active** | **38.7%** |
| active warps per scheduler | **2.02** (of 12) |
| no-eligible-warp cycles | **72.5%** |
| L1TEX sector hit rate | 5.5% (streaming), **L2 88.1%** (the plane is L2-resident) |
| stall cycles per issued instruction (7.34 total) | long_scoreboard **1.90 (26%)**, wait 1.64 (22%), math_pipe_throttle 1.16 (16%), **barrier 0.78 (11%)**, short_scoreboard 0.29, not_selected 0.28, lg_throttle 0.20, mio 0.07 |

At `pp512` (64 blocks, the same shape) the mix is even more extreme: long_scoreboard 3.46 (36%),
barrier 1.22 (13%), wait 1.59, math_pipe 1.02; duration 112.86 µs, `SM Active Cycles` 93,963 of
241,437 elapsed.

The arithmetic that explains "one resident block": 256 threads at 128 registers is 32.8 K of the
65,536 register file (2 blocks would need 65.5 K), and 69.6 KB of the 102.4 KB shared budget (2 blocks
would need 139 KB). So **8 warps/SM is the ceiling** at the 128-row tile, and with `PREF` tiles in
flight the staging's L2 latency cannot be hidden by other blocks.

## 3. The change — act on the two named stalls, not on the guess

- **Three K/V tile buffers at hd 128** (`FA_NBUF_F16_HD128 = 3`): two tiles staged before the loop,
  `wait_group 1` at the top of each iteration (retire this tile, keep the next copy in flight).
- **Prefetch after the compute**, into the buffer the *previous* iteration read. Every warp left that
  read before the barrier at the top of this iteration, so the **trailing `__syncthreads()` goes
  away**: one barrier per 32-key tile instead of two.
- hd 64 keeps its record-119 scheme (`FA_NBUF_F16_HD64 = 2`, prefetch at the top plus its trailing
  barrier): the deeper rotation measured flat-to-worse there (+0.5%), and the per-head-dim split is
  the evidence, not a preference.
- The single-buffer packed arm keeps its trailing barrier (it stages into the same tiles).
- One authority for the buffer count (`FA_NBUF_F16_HD128`/`_HD64`), because the kernel's `NBUF`, the
  launcher's shared-memory size and the hd-128 opt-in must agree. They did not, for one build: the
  opt-in still asked for the 2-buffer 69,632 B while the launcher requested 87,040 B, so every launch
  was refused and the route-counter gates in the FA parity tests caught it — the numbers were fine
  (`max err 5.8e-5`, the *fallback* kernel is more accurate than FA on that shape) and only the
  "did the launch happen" assertion failed. That is the gate doing its job.

## 4. Verification

- `scripts/cuda_test.sh`: **868 passed / 0 failed / 62 ignored** (unchanged count).
- **Bit identity**: 119 of 119 graph-dump files (prefill and decode logits, layer-0 K/V) compare
  byte-for-byte against the previous binary — the change moves *when* copies land and how often a
  barrier runs, so the output must not move.
- Parity: `cuda_fa_prefill_attention_parity` and its packed twin keep their CPU-reference deltas
  (3.44e-4 / 2.78e-4 f16, 6.72e-4 / 4.80e-4 packed at hd 64/128) and the packed gate's
  `MINFER_NO_KV_STAGE=1` arm still requires 0 differing elements.
- nsys per-launch medians, f16 cache, `pp2048`, previous binary vs this one: hd 128 **382.9 → 372.6
  µs (−2.7%)**, hd 64 **167.1 → 168.0 µs** (flat). ncu locked-clock duration **539.2 → 491.1 µs**.
- Stall deltas under the same counters: barrier **0.78 → 0.64**, long_scoreboard **1.90 → 1.66**,
  tensor pipe **38.7% → 41.2%**, no-eligible **72.5% → 71.3%**.

## 5. What the counters do *not* leave room for

With 2.02 warps per scheduler and no-eligible at 71%, the remaining levers are occupancy and
per-warp parallelism, and both are priced in registers/shared memory at the 128-row tile:

- 2 resident blocks would need ≤ 128 registers (met) and a smaller block than this tile's 52,224 B
  minimum (`Qs` 34,816 + one K/V pair 17,408). **Corrected by [121](./121-c4-fa-shape-study.md)**: the
  2-block boundary is *not* 51.2 KB — 47,872 B gives two blocks and 52,224 B gives one — and a
  2-block shape was measured there: **429.0 µs against this record's 372.6 µs**, i.e. occupancy is
  reachable and still loses to the pipeline. The `hd + 4` stride idea is dead on its own merits too:
  `ldmatrix` needs 16-byte alignment, so a stride of 132 halves is not a legal shape (the first
  attempt produced a wrong answer, not a slow one).
- Two query-row fragments per warp would add ILP (the 22% `wait` stall) but doubles the accumulator
  fragments: 16 × 8 floats = 128 registers for `acc` alone → spills at this tile.
- The math-pipe-throttle 16% says the mma issue rate is already near what 8 warps can sustain, so
  more warps (not more mma per warp) is the direction that can pay.

<- [119 · #865: a 128-row FA tile](./119-c4-fa-tile-128.md) · [Index](./index.md)
