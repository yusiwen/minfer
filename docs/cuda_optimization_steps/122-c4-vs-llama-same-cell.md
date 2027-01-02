# 122 · the same cell against llama.cpp — attention is at parity, the Q8_0 GEMM is the gap (MEAS-ONLY)

> **Result**: measured for the first time at *our* cell (`pp2048`, Qwen3-0.6B Q8_0, hd 128, `-ub
> 2048`) with llama.cpp's own build `ca3d5a3e1` (10665 — the campaign's anchor, verified from the
> binary): llama-bench reads **19 571.6 tok/s** (f16 KV) / **15 337.7** (q8_0 KV) against minfer's
> **8 123.4 / 7 817.4**, i.e. **2.41× / 1.96×** end-to-end. At the kernel level the surprise is the other
> way: `fa_prefill_kv<1,0,1,128>` is **499.9 µs** per layer against llama's `flash_attn_ext_f16`
> **537.6 µs** (f16 KV), and **533.0 µs** (494.4 + the 38.6 µs staging pass) against **601.8 µs** with a
> q8_0 KV — **attention is at parity or ahead**. The wall gap is the Q8_0 prefill GEMM: **921.1 vs
> 162.0 µs** per launch (5.7×), 193 launches per pass.
> **Date**: 2026-11-30. **Box**: `dgxspark` (aarch64, GB10 sm_121, driver 580.178.04, CUDA 13.0,
> llama.cpp `ca3d5a3e1` CUDA build sm_121a).

## 1. Protocol

- **llama**: `llama-bench -p 2048 -n 0 -r 3 -ngl 99 -t 20 -ub 2048 -fa on -ctk/-ctv {f16,q8_0}`. `-ub
  2048` matches minfer's single-forward prefill (llama's default ubatch is 512, which splits the same
  prompt into four calls — its ub-512 numbers are quoted for reference).
- **minfer**: `bench -p 2048 -n 8 -r 3 --n-ctx 4096`, the `pp2048` row.
- Interleaved per round (minfer, then llama at each cell) with two rounds of three reps; medians.
- Kernel level: back-to-back `nsys` runs in one session, same flags; medians of the launch instances.
  **Cross-session absolute numbers move a lot** (the same `fa_prefill_kv` shape read 372.6 µs in the
  record-120 session and 499.9 µs here — clock/co-tenant state), so only same-session pairs are quoted
  as ratios.

## 2. End-to-end, `pp2048` (tok/s, medians of two interleaved rounds)

| model | KV | llama (fa on) | llama (fa off) | minfer | gap |
|---|---|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 | f16 | **19 012.2** | 6 059.9 | 8 128.8 | **2.34×** |
| Qwen3-0.6B Q8_0 | q8_0 | **16 586.5** | — (illegal: V-quant needs FA) | 7 971.8 | **2.08×** |
| Qwen2.5-0.5B q4_0 | f16 | **27 439.3** | 8 186.0 | 11 048.0 | **2.48×** |
| Qwen2.5-0.5B q4_0 | q8_0 | **25 851.1** | — | 11 006.0 | **2.35×** |
| Qwen3-0.6B Q8_0 | f16, llama `-ub 512` | 20 217.6 | — | — | reference |

The Result line's Qwen3-0.6B numbers (19 571.6 / 15 337.7 vs 8 123.4 / 7 817.4 → 2.41× / 1.96×)
are the record's first reading — its f16 pair is the §3 wall row (104.6 vs 252 ms) converted to
tok/s — while this table's 19 012.2 / 16 586.5 vs 8 128.8 / 7 971.8 (2.34× / 2.08×) are the medians
of the two interleaved rounds. The 0.5B rows agree in both, and the 2.0-2.5× band holds either way.

The `-fa off` column is **not** "attention's share": llama's non-FA attention kernel is 3.1-3.4× slower
than its FA path, so the delta measures what FA saves llama, not what attention costs. Also note that
the campaign's headline "vs-llama **1.080×**" (record 50 §140) is a *7B q4_k_m @2K* cell. On these
small models at `pp2048` the same comparison reads **2.0-2.5×**, consistent with record 104's
"prefill gap 0.21-0.24× for these types" (different ubatch, different shape).

## 3. The same session, kernel by kernel (f16 KV, one pass)

| slice | llama | minfer | ratio |
|---|---:|---:|---:|
| attention per layer | **537.6 µs** (`flash_attn_ext_f16<128,128,32,2>`) | **499.9 µs** (`fa_prefill_kv<1,0,1,128>`) | minfer **1.08× faster** |
| attention per prompt (28 layers) | 15.1 ms (14.4% of wall) | 14.0 ms (5.6% of wall) | — |
| Q8_0 prefill GEMM per launch | **162.0 µs** (`mul_mat_q<8,128>`) | **921.1 µs** (`mmq_nt_kernel<0,1,false>`) | llama **5.69× faster** |
| GEMM per prompt (193 launches) | 31.3 ms | 177.8 ms | llama 5.7× |
| quantize prepass | 10.2 ms (`quantize_mmq_q8_1`) | 9.8 ms (`quantize_q8_0_pad40`) | ~parity |
| swiglu | 8.8 ms (`unary_gated_op_kernel`) | 9.6 ms (`swiglu_quant_f32_t`) | ~parity |
| norms + rope | 7.5 ms | ~4 ms | minfer ahead |
| wall | 104.6 ms | 252 ms | llama 2.41× |

With a q8_0 KV, minfer attention is **533.0 µs/layer** (494.4 FA + 38.6 staging) against llama's
**601.8 µs** (`flash_attn_ext_f16` on quantized K/V), i.e. **1.13× ahead**. The packing pass that
records 116-120 spent four increments shrinking does not put us behind llama even including its cost.

## 4. What this changes

1. **The FA line is not where the remaining gap is.** After r48 and the C4 work, the kernel beats
   llama's at the same shape; the record-120/121 investment shows here as the *one* slice at parity.
   Any further attention work has to be justified by something other than the vs-llama gap.
2. **The Q8_0 prefill GEMM is the gap** — 162 vs 921 µs per launch, 146 ms of the 147 ms wall
   difference. That is the open front record 104 named (0.21-0.24×), and the campaign never closed it
   for Q8_0 *weights* (its q4_K/q6_K lines reached 1.06-1.13×).
3. **No doc had this cell.** The 8l sheet (record 79) is decode-only; the campaign's `1.080×` is 7B.
   This record is the small-model, same-flags, kernel-level comparison.

## 5. Caveats

- One box, one session per table, `-r 3`, medians; cross-session absolutes drift by up to ~30%.
- llama's FA numbers are its `-ub 2048` path (one call per layer for the whole prompt); its `-ub 512`
  serving path calls FA four times with 512 rows each.
- `-fa off` with a quantized V cache is refused by llama.cpp, so the packed-KV sub-table has no fa-off
  column.
- The GEMM medians are medians over 193 different shapes (q/k/v/o/gate/up/down per layer), not one
  shape; the 5.7× is an aggregate of the launch family, which is the slice that matters for the wall.

<- [121 · #865: the tile-shape study](./121-c4-fa-shape-study.md) · [Index](./index.md)
