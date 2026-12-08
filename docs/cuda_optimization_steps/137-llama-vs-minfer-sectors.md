# 137 · #894 task 1 — llama.cpp's sector counts re-taken on our protocol: **4.22× fewer sectors, and we are the more instruction-efficient side**

> **Result**: both engines captured with the **same** `ncu` invocation on the same box, model and cell.
> llama.cpp's `mul_mat_q` reads **4 849 664** sectors on its largest class and **2 424 832** on the middle
> ones, against our **20 447 232** and **10 223 616** — a clean **4.22×** on sectors. Its instruction count
> is **20.6 M** against our **44.3 M** (**2.15×**), so its instructions-per-sector is **4.25** against our
> **2.17**: we are the *more* instruction-efficient side, and the gap is entirely **sectors**.
> **Date**: 2026-12-08. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0), idle.

## 1. Protocol (this is #894's first task: measured, not inherited)

- **minfer**: `ncu --kernel-name regex:mmq_nt_kernel --launch-skip 0 --launch-count 7 --metrics
  gpu__time_duration.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,smsp__inst_executed.sum`, one
  `pp2048` pass (record 136's capture).
- **llama.cpp**: the same flags with `--kernel-name regex:mul_mat_q` and
  `llama-bench -m <0.6B Q8_0> -p 2048 -n 0 -r 1 -ub 2048 -fa on -ctk f16 -ctv f16`.
  Built from the **campaign anchor `ca3d5a3e1`** in a throwaway worktree (Release, `GGML_CUDA=ON`,
  `GGML_CUDA_FA=ON`, `GGML_NATIVE=ON`), because the local checkout had moved on. Both were checked: the
  anchor build reads **17 131 t/s** and the current checkout **16 667 t/s** on `pp2048`, and their sector
  counts for the same launches agree within 1%, so the anchor is faithful and the revision is not the
  variable.

## 2. The numbers

| | llama.cpp `mul_mat_q` | minfer `mmq_nt_kernel` | ratio |
|---|---:|---:|---:|
| sectors, largest class | 4 849 664 | 20 447 232 | **4.22×** |
| sectors, middle class | 2 424 832 | 10 223 616 | **4.22×** |
| sectors, the small launch in the window | 131 072 | — | — |
| instructions, largest class | 20 615 168 | 44 302 336 | 2.15× |
| **instructions per sector** | **4.25** | **2.17** | **we are 2× tighter** |
| µs per launch (ncu-locked) | 247.8 / 118.0 / 115.1 / 228.8 | 807.3 / 444.0 / 423.5 / 787.2 | ~3.4× |

**Identification caveat**: llama.cpp's window mixes a tiny launch (grid 48×4, 131 k sectors) between the
large ones, so its classes cannot be matched to ours by name from this capture; they are matched by size
order. That is enough for the sector ratio (both classes land on exactly 4.22×) but not for a per-class
table on llama's side.

**µs are not compared**: `ncu`'s lock inflates both engines (record 123's erratum; 247.8 µs here against
that record's 60.7 µs for the same class is the same ~4× the erratum reported).

## 3. What it means for #894

1. **The instruction deficit is not a deficit.** We issue **2.17** instructions per sector, llama **4.25** —
   it simply moves four times fewer sectors. That closes the question record 136 opened from the other
   direction: there is no instruction-count work to do, only a sector-count problem.
2. **The sector gap is ~4.2×, not ~3×.** The 3.03× in record 126 was against a different llama capture
   (pre-plane, different protocol). On this protocol the honest figure is **4.22×**, i.e. the chunk-major
   planes did not narrow the *ratio* as much as they narrowed our own absolute counts — llama's tile reads
   fewer sectors per output, full stop.
3. **The candidates must be judged by sector reduction.** The cluster-shared B panel removes the B share
   (≈30% of our sectors for long-K classes at best) — that is a **≤1.3×** improvement on a **4.2×** gap.
   Only a panel-wide staging rewrite (llama's `mmq-load-tiles` shape, which is where its 4× comes from) can
   address the bulk of it. That is the honest ordering, and #894's acceptance already says a loser is
   recorded rather than kept open.

## 4. Reproduce

The anchor worktree was built in `/tmp` (throwaway) so the reference checkout was not disturbed; the exact
configure/build commands and both `ncu` invocations are the ones quoted above. The only environment
requirement is the root + system-loader launch (`/lib/ld-linux-aarch64.so.1 --library-path
/usr/lib/aarch64-linux-gnu:/usr/local/cuda-13.0/lib64:<llama build>/bin`).

<- [136 · #871/#894: the counter baseline](./136-prefill-gemm-counter-baseline.md) · [Index](./index.md)
