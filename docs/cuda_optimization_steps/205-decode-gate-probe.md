# 205 · #1107 — decode gate probe: lowering the nt==1 MMVQ shape gates (MEAS-ONLY, not landed)

> **Landed / superseded by [record 209](./209-decode-mmvq-shape-gates.md):** the `nt == 1` shape gates
> were re-measured per type and landed (`90cf4005`): Q8_0 `id >= 256`, Q5_K/Q6_K `od*id >= 100k`, Q4_K
> device-tier aware (GB10 256; A2000/others 2048 — A2000 measured −8.2 % at the lowered floor). The
> probe numbers below remain direction-only evidence for the 2026-12-22 window.

> **Result**: a scratch worktree off `31766d2` with **only** the nt==1 MMVQ shape gates lowered measured
> Qwen3-0.6B Q4_K_M **273.35 → 309.89 tok/s (+13.4 %, 0.764× → 0.866× llama)**, Qwen3-0.6B Q8_0
> **253.67 → 279.88 (+10.3 %, 0.891× → 0.983×)**, Qwen2.5-0.5B Q4_K_M **338.92 → 355.59 (+4.9 %,
> 0.882× → 0.925×)** and Qwen2.5-7B Q5_K_M **35.20 → 39.33 (+11.7 %, 0.867× → 0.969×)**; controls moved
> +0.8 % (7B Q4_K_M, which also had attn_v moved by the Q6_K gate) and +0.4 % (14B Q4_K_M, pure window
> drift). With `MINFER_MMVQ_V1=1` the 7B Q5_K_M reached **42.64 tok/s = 1.051× llama**; Qwen3 Q4_K_M was
> flat (308.67). **This is direction-only evidence**: 3 reps × 1 run, no correctness/tolerance/argmax/
> greedy gates, scratch binary not committed and not landed. The reading and the open fronts are in
> [`CUDA-DECODE-CAMPAIGN.md`](../CUDA-DECODE-CAMPAIGN.md); the tickets are #1107–#1111 and the umbrella
> is #1105.
> **Date**: 2026-12-22. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0, driver 580.196.07).
> **Base**: `31766d2` (includes #1100 and #1103's README table). **Artifacts**: `/tmp/probe-gates/`,
> `/tmp/nsys-q3-{q4km,q80}.nsys-rep` (scratch box). **Issues**:
> [#1107](https://github.com/yusiwen/minfer/issues/1107), [#1108](https://github.com/yusiwen/minfer/issues/1108),
> [#1109](https://github.com/yusiwen/minfer/issues/1109), [#1110](https://github.com/yusiwen/minfer/issues/1110),
> [#1111](https://github.com/yusiwen/minfer/issues/1111), [#1105](https://github.com/yusiwen/minfer/issues/1105),
> docs [#1113](https://github.com/yusiwen/minfer/issues/1113).

## 1. Setup

Baseline is README [record 204](./204-qwen3-readme-performance.md): GB10, default CUDA path,
f16 key-value (KV), `n_ctx=4096`, `pp2048` + `tg128`, 3 reps × 5 strict alternating rounds,
llama.cpp `ca3d5a3e1`, binary `610b0bbc…`. The probe changed only these four lines in
`src/cuda/methods/dispatch.rs`:

| gate | record 204 | probe | excluded tensors newly routed to MMVQ |
|---|---:|---:|---|
| Q4_K nt==1 | `id >= 2048` | `id >= 256` | Qwen3-0.6B attn_q/k, ffn_gate/up (id 1024) |
| Q8_0 nt==1 (and nt 2–8) | `id >= 2048` | `id >= 256` | Qwen3-0.6B q/k/v/gate/up + tied lm_head (id 1024); 0.5B output/attn_v (id 896) |
| Q5_K nt==1 | `od*id >= 24_000_000` | `od*id >= 100_000` | 7B Q5_K_M attn_q/o (12.85 M), attn_k (1.84 M) |
| Q6_K nt==1 | `od*id >= 4_000_000` | `od*id >= 100_000` | Qwen3-0.6B attn_v (1.05 M), ffn_down (3.15 M); 7B attn_v (1.84 M); 0.5B attn_v (0.11 M) |

Prefill is untouched: the edits are in nt==1 branches, and the Q8_0 nt 2–8 branch was edited for
consistency but not exercised by `tg128`. The gate edits were made in a scratch worktree; the binary
was not kept and nothing was committed. Build: `RUSTUP_TOOLCHAIN=1.97.1 CUDA_HOME=/usr/local/cuda-13.0
cargo build --release --features cuda`. Command per model:

```bash
MINFER_CACHE_TYPE=f16 ./target/release/minfer bench -p 0 -n 128 --n-ctx 4096 -r 3 -o json <model>
```

Models: Qwen3-0.6B GGUF q4_k_m and Q8_0; Qwen2.5-0.5B q4_k_m; Qwen2.5-7B q5_k_m; controls Qwen2.5-7B
q4_k_m and Qwen2.5-14B q4_k_m. Values below are `ts_mean` of 3 reps. The baseline is the
record-204 median (5 alternating rounds × 3 reps).

## 2. Measured

| model | baseline 204 | probe v2 | delta | vs llama before → after |
|---|---:|---:|---:|---:|
| Qwen3-0.6B Q4_K_M | 273.35 | **309.89** | +13.4 % | 0.764× → **0.866×** |
| Qwen3-0.6B Q8_0 | 253.67 | **279.88** | +10.3 % | 0.891× → **0.983×** |
| Qwen2.5-0.5B Q4_K_M | 338.92 | **355.59** | +4.9 % | 0.882× → **0.925×** |
| Qwen2.5-7B Q5_K_M | 35.20 | **39.33** | +11.7 % | 0.867× → **0.969×** |
| control: Qwen2.5-7B Q4_K_M | 52.97 | 53.38 | +0.8 % | 1.137× → 1.146× |
| control: Qwen2.5-14B Q4_K_M | 25.32 | 25.42 | +0.4 % | 1.066× → 1.070× |

3-rep samples: Qwen3 Q4_K_M 310.73/309.77/309.16; Qwen3 Q8_0 280.08/279.74/279.82; 0.5B
355.82/355.92/355.03; 7B Q5_K_M 39.35/39.33/39.31; 7B Q4_K_M 53.38/53.40/53.36; 14B 25.41/25.43/25.41.

Same probe binary, additional single-run checks (3 reps):

| variant | Qwen3 Q4_K_M | Qwen3 Q8_0 | 7B Q5_K_M | 7B Q4_K_M |
|---|---:|---:|---:|---:|
| probe v2 (all four gates) | 309.89 | 279.88 | 39.33 | 53.38 |
| `MINFER_MMVQ_V1=1` (v1 kernels) | 308.67 | — | **42.64** | 50.20 |
| `MINFER_NO_Q80_P32=1` | — | 277.41 | — | — |

**Attribution**: Qwen3 Q8_0 and 0.5B changed only the Q8_0 gate (their tensor mixes have no Q5_K and no
newly admitted Q4_K/Q6_K). Qwen3 Q4_K_M changed the Q4_K id gate plus the Q6_K small-shape gate; 7B
Q5_K_M changed the Q5_K gate plus Q6_K attn_v. The 7B Q4_K_M control's +0.8 % includes the Q6_K attn_v
gate; 14B Q4_K_M had no gate newly admitted and is the pure window-drift control (+0.4 %). V1 vs v2 at
id 3584 is type-dependent: q5_K gains +8.4 % (39.33 → 42.64; 1.051× llama) while q4_K loses 6.0 %
(53.38 → 50.20); Qwen3 Q4_K_M at id 1024 is flat. `no-p32` vs p32 on Qwen3 Q8_0 is 277.41 vs 279.88
(+0.9 % for p32, at ~+1.2 GB of planes).

## 3. Why: tensor mixes and active lanes

Qwen3-0.6B Q4_K_M is q4_K on attn_q/k/output and ffn_gate/up, and q6_K on attn_v, ffn_down and
the tied `token_embd`/lm_head. The two types are mixed across QKV, so `concat_rows_feasible`
(same-ttype rule) cannot build a concat `attn_qkv`, and Qwen3 falls to the unfused QK-norm +
rotary position embedding (RoPE) + store chain. Qwen3 Q8_0 is homogeneous q8_0 and has no such
split. Qwen2.5-0.5B's `q4_k_m` file is Q5_0/Q8_0/Q6_K (hidden 896 is not a multiple of 256),
and Q5_0 has no MMVQ at all.

The nt==1 MMVQ kernels map one output row per 256-thread block; active lanes are a function of `id`:

| kernel | unit mapping | active lanes per block |
|---|---|---:|
| q4_K/q5_K v2 | `id/64` | id 896 → 14 (v1: 28), id 1024 → 16, id 2048 → 32, id 3584 → 56, id 18944 → 296 |
| q6_K v2/DPL/pf | `id/32` | id 1024 → 32, id 3072 → 96, id 3584 → 112, id 18944 → 592 |
| q8_0 / q8_0 p32 | `id/32` | id 896 → 28, id 1024 → 32, id 2048 → 64, id 3584 → 112 |

The counts are the active units per row (`npair` = `id/64` or `id/32`); while a count is at or below 256, one
unit owns one lane, so the active-lane count equals it. At `id = 18944` the 296 (q4_K/q5_K) and 592 (q6_K)
units exceed the 256-thread block: all 256 lanes are active and the `u += 256` loop gives some lanes a second
or third unit.

This is why the historical gates (record [06](./06-decode-mmvq-8e.md): od 512 → 4.5× slower, 896 →
3.0×, 2048×4864 → 1.66× vs the 8e-era MMVQ) existed, and why lowering them is only the first step.
After gates, Qwen3 Q4_K_M still runs 16–32 active lanes/block on hidden-1024 shapes, and its tied
lm_head at 32/256; 0.5B likewise. A row-per-warp / rows-per-block shape table is #1108.

`nsys profile -t cuda` on the probe binary (Qwen3-0.6B, the 16-token bench, kernel-time sum; includes
warmup) gives the composition:

| slice | Q4_K_M | Q8_0 |
|---|---:|---:|
| weight MMVQ (q4_K/q6_K or q8_0) | 78.3 % (43.3 + 35.0) | 81.4 % |
| attention (partial + combine + hybrid) | 4.4 % | 3.9 % |
| other (norms, quantize, add, rope/store, epilogue, embed) | 17.3 % | 14.7 % |
| extra kernels seen only on Q4_K_M | `rope_f32` 56, `store_kv_f16` 56 | none |

The `rope_f32`/`store_kv_f16` presence is consistent with the unfused mixed-quant QKV chain; its
launch-count and kernel-time cost is what #1109 must quantify before implementing a class-2 epilogue.
The probe's graph dump (pre-fusion) for Qwen3 is 571 nodes for both quants (197 matmul, 57 rms_norm, 56
qk_norm, 56 rope, 28 kvcache_store, 28 kvcache_load, 28 attn, 56 add, 28 silu + 28 swiglu, 3 get_rows, 6
input), showing how much fusion a decode graph has to buy back.

## 4. What this does not prove

- **Not a landing and not a bar.** The probe is a single 3-rep run against a 5-round median. Controls
  bound drift at ~0.4–0.8 %, not the probe's exact values. A per-gate 5-round same-window fixture is
  required (#1107).
- **No correctness evidence.** Moving a tensor from the f32 fallback to MMVQ changes activations from
  f32 to q8 (the D3a tolerance class: ~0.38/0.39 max|Δlogit| for accumulation-order changes). The
  existing small-shape Q8_0 tests pin exact f32 numerics and must be updated deliberately. No
  tolerance, argmax, greedy-divergence or full-suite run was made here.
- **Combined gate effects are not isolated per gate.** Q4_K and Q6_K were changed together for Qwen3
  Q4_K_M; Q5_K and Q6_K together for 7B Q5_K_M. #1107 asks for one gate at a time.
- **nsys instances include warmup** and the two profiles are separate runs. Use the shares as
  composition, not absolute per-step time.
- **Effective GB/s** in the capstone is `raw offload bytes × tok/s`. It includes embedding rows that
  decode does not stream (Qwen3's tied embedding excepted) and ignores KV/activation traffic.

## 5. Handoff

- Capstone: [`CUDA-DECODE-CAMPAIGN.md`](../CUDA-DECODE-CAMPAIGN.md) (the model, landed/falsified
  levers, what is left, tickets/records, methodology).
- Tickets: [#1107](https://github.com/yusiwen/minfer/issues/1107) shape gates (this record's evidence);
  [#1108](https://github.com/yusiwen/minfer/issues/1108) small/medium-id geometry;
  [#1109](https://github.com/yusiwen/minfer/issues/1109) Qwen3 mixed-quant epilogue;
  [#1110](https://github.com/yusiwen/minfer/issues/1110) Q5_K; [#1111](https://github.com/yusiwen/minfer/issues/1111)
  Q5_0; [#851](https://github.com/yusiwen/minfer/issues/851) f16 hd64 attention;
  [#848](https://github.com/yusiwen/minfer/issues/848)/[#849](https://github.com/yusiwen/minfer/issues/849)
  packed hd128/KV policy; umbrella [#1105](https://github.com/yusiwen/minfer/issues/1105).
- Raw probe notes: `/tmp/probe-gates/results.md`; nsys reports `/tmp/nsys-q3-q4km.nsys-rep` and
  `/tmp/nsys-q3-q80.nsys-rep`; graph dumps `/tmp/graph-q3-{q4km,q80}.json` (scratch box, not repo).
- The probe worktree and local branch were removed; `master` stayed at `31766d2`. No code or default
  changed.

[Index](./index.md) · [record 204](./204-qwen3-readme-performance.md) · [decode campaign](../CUDA-DECODE-CAMPAIGN.md) ·
[#1105](https://github.com/yusiwen/minfer/issues/1105) · [#1107](https://github.com/yusiwen/minfer/issues/1107) ·
[#1113](https://github.com/yusiwen/minfer/issues/1113)
