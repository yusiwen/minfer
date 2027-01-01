# 188 · #1040/#1035 — stream-ordered H2D fills: mixed-offload long prefill on A2000 + regression

> **Result**: both blockers are fixed by making oversized host→device fills stream-ordered.
> `CudaState::write_input_async` queued ≤2 MiB fills as `cudaMemcpyAsync` on the backend's
> `cudaStreamNonBlocking` stream, but a larger fill fell back to a blocking `cudaMemcpy` on the
> legacy default stream — which is not ordered with the backend stream. A Qwen2.5 mixed
> CPU/GPU prefill stages `nt * hidden * 4` bytes: 7B (`hidden 3584`) crosses 2 MiB at **147**
> tokens, 0.5B (`hidden 896`) at **586**; the first GPU split could read the hidden state before
> its DMA landed. The fix chunks every fill through the existing 8 × 2 MiB pinned ring with
> `cudaMemcpyAsync` on the bound stream (and keeps the ring-wrap sync as the only host block);
> if pinned allocation failed entirely it still issues a stream-ordered `cudaMemcpyAsync`.
> **#1035** (the A2000 14B split-decode parity failure at `nkv=4095`) shares the mechanism: its
> `write_host` zero-fills of the 17.2 MiB `kreg`/`vreg` regions took the same legacy-stream
> fallback. With this fix the parity test passes 3/3 (it failed 3/3 before), and the A2000 suite
> drops from 3 failures to 2.
>
> - **A2000 (`sm_86`, 12 GB)**: the 160-token 7B Q4_K_M mixed-offload regression (24 and 27 GPU
>   layers) now matches the full-GPU greedy reference token for token; the CLI repro is coherent
>   on every mixed plan and flag combination tested (`g1`, `g24`, `g27`, planes on/off, 147/155
>   tokens) and the 0.5B 586-token mixed cells match full GPU. Prefill timings are unchanged
>   (0.35 vs 0.36 s at 7B g27/alloff 147; 0.97 vs 0.97 s at g24/default 147; 1.32 vs 1.35 s at
>   0.5B g12 586).
> - **Suites** (engine lib passed / failed / ignored; all targets in parentheses): A2000
>   **685 / 2 / 23** (899 / 2 / 64; only #1033/#1034), 2080 Ti **685 / 2 / 23** (899 / 2 / 64;
>   only #1033/#1034), GB10 **686 / 0 / 22** (900 / 0 / 63). A2000's extra pass over the previous
>   684/2/23 expectation is **#1035**, fixed by this change.
> - **#1010 remains open** for #1033, #1034 and #1039 at this record's measurement (see the
>   2026-12-19 update below). No kernel, default, gate or format changed; this moves the H2D
>   fill's synchronization only.
> **Date**: 2026-12-18. **Boxes**: `nuc11btmi7` (x86_64, 16 cores, 62 GiB RAM; A2000 12 GB + 2080 Ti
> 22 GB; driver 595.112.07; CUDA 12.8.93) and `dgxspark` (aarch64, GB10 sm_121; driver 580.196.07;
> CUDA 13.0.88). **Code**: pre-fix production tree `78cce67`; fix tree `4eabdf0`
> (pre-rebase branch tree with the same tree; binary `minfer-1040-4eabdf0`, sha256
> `ceabcc75…`). **Issues**: #1040, #1035; regression in
> `src/graph/cuda_backend/tests/offload_long_prefill.rs`.
>
> **Update 2026-12-19 (records 189–191)**: #1033 is fixed (the x86_64 AVX2 Q8_0 quantizer now uses
> `1/d` like scalar/CUDA), #1034 by record [190](190-fused-rope-contraction-parity.md), and #1039
> by record [191](191-legacy-raw-centered-nibbles.md); **all #1010 blockers are closed**. Current
> rows: A2000 **688 / 0 / 23**, 2080 Ti **688 / 0 / 23**, GB10 **686 / 0 / 22**.

## 1. Root cause and first-divergence evidence

### 1.1 The 2 MiB threshold

The corruption is a byte threshold on the CPU→GPU staging copy, not a token heuristic:

| model (hidden) | GPU layers | prompt tokens | result | hidden bytes (`nt * hidden * 4`) |
|---|---:|---:|---|---:|
| Qwen2.5-7B Q4_K_M (3584) | 27 | 146 | coherent `**Alpha (Dog Barks Twice):** The dog's` | 2,093,056 ≤ 2,097,152 |
| Qwen2.5-7B Q4_K_M (3584) | 27 | 147 | corrupt garbage | 2,107,392 > 2,097,152 |
| Qwen2.5-7B Q4_K_M (3584) | 24 | 146 | coherent | 2,093,056 ≤ 2,097,152 |
| Qwen2.5-7B Q4_K_M (3584) | 24 | 147 | corrupt garbage | 2,107,392 > 2,097,152 |
| Qwen2.5-0.5B Q4_0 (896) | 12 | 585 | coherent `This is a sequence of statements that appear` | 2,096,640 ≤ 2,097,152 |
| Qwen2.5-0.5B Q4_0 (896) | 12 | 586 | corrupt `. 莫斯科 . ito.` | 2,100,224 > 2,097,152 |

The cutoff is exactly `STAGING_SLOT_BYTES = 2 * 1024 * 1024` in
`src/cuda/methods/copy.rs::write_input_async`. At ≤2 MiB the fill uses the 8-slot pinned ring and
`cudaMemcpyAsync` on the bound stream. Above it the old code called `copy_to_device`, i.e. a
blocking `cudaMemcpy` on the legacy default stream. The backend's stream is created with
`cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)`, which does not implicitly synchronize with
the legacy default stream. For pageable H2D memory the synchronous API returns once the host
buffer is staged, before the DMA has necessarily landed, so a kernel queued on the non-blocking
stream can read a partially written destination.

An `LD_PRELOAD` interposer over `cudaMemcpy`/`cudaMemcpyAsync` shows the switch exactly at the
threshold. The 146-token g27 run uses `cudaMemcpyAsync count=2093056 kind=1`, while the 147-token
run uses two `cudaMemcpy count=2107392 kind=1` fills (both into the same staging destination; the
mixed graph has several CUDA splits inside layer 0 because `cells`/`seq_ids`/`attn_span` input
nodes are created mid-block), and the 586-token 0.5B run uses `cudaMemcpy count=2100224 kind=1`.
The D2H copy is already `cudaMemcpyAsync ... kind=2`. Backtrace of the sync fill:
`CudaState::write_input_async <- write_host_window <- write_host <- GraphAllocator::copy_across_blocking
<- cpu_backend::copy_cross <- GraphAllocator::copy_across <- BackendScheduler::execute`.

Timing evidence: sleeping 20 ms **after** the first sync fill (in the interposer) makes the
alloff 147-token g27 run coherent 3/3. Sleeping only after the second fill leaves it corrupt 3/3.
Sleeping after both is coherent 3/3; no sleep is corrupt 3/3. The first GPU split is the reader
that races the first fill. Graph dumps agree: at 146 tokens g27 and g28 have bitwise-identical KV
for layers 0–26; at 147 every GPU layer diverges from the first layer.

Error-class evidence: the race is timing-lucky in some configurations. With optional planes
enabled (all defaults), g27 is coherent at 147/155, g24 is corrupt, and g1 is coherent. Disabling
any one of `MINFER_MMQ_Q4K_DSC`, `MINFER_Q6K_DPL`, `MINFER_MMQ_Q6K_NB` or `MINFER_MMQ_Q6K_EXP`
makes g27 corrupt. Qwen3-0.6B partial offload at 609/1009 tokens stayed coherent even though the
trace shows the same sync fallback being used. The fix removes the fallback for every configuration.

### 1.2 #1035: the same mechanism in the 14B split-decode test

`cuda_attn_split_decode_parity` zero-fills `kreg`/`vreg` for the 14B geometry
(`8*128*4200*4 = 17,203,200` B each) through `CudaBackend::write_host`, so both fills took the
same legacy-default-stream fallback above 2 MiB. On the unfixed tree the targeted test fails 3/3
with the exact issue signature (`attn_split(f16kv=false, nkv=4095): max diff 0.0025945874 at 1672
(got 0, want -0.0025945874)`). With the fix it passes 3/3 and the full A2000 suite no longer
reports #1035. No kernel change was needed: the zero fill could overwrite the current KV row after
the store wrote it on the other stream, leaving an all-zero V and the 0 output. The fix orders the
fill before the store. A pre-fix run with the sleep interposer after every >2 MiB fill also passes,
isolating the ordering.

## 2. What changed

- `src/cuda/methods/copy.rs::write_input_async`: removes the oversized → `copy_to_device` branch.
  The fill is copied into pinned ring slots in `slot_bytes` chunks, and each chunk is queued with
  `cudaMemcpyAsync` on the bound stream at the destination offset. A full ring still syncs before
  reuse (the only host block). If `cudaHostAlloc` failed and no slot exists, it issues a
  stream-ordered pageable `cudaMemcpyAsync`. `copy_to_device` remains for explicit/test blocking
  copies, not the hot fill path. The warning for a shrunken ring now says a full ring syncs,
  rather than claiming a sync fallback.
- **Regression** (`src/graph/cuda_backend/tests/offload_long_prefill.rs`, CUDA-only module):
  `mixed_offload_long_prefill_matches_full_gpu_greedy` loads cached Qwen2.5-7B Q4_K_M, tokenizes a
  160-token prompt (2,293,760 B hidden fill), and asserts the 24- and 27-layer mixed plans produce
  the same 8 greedy tokens as the full-28-layer GPU reference. It skips with a message when the
  7B model is not cached. The pre-fix test commit (`e27493c` on `78cce67`) fails: 27/28 diverges
  (`got [9370, 576, 26940, …]`, `want [576, 3974, 13876, …]`); 24/28 happened to pass in that
  run. After the fix both plans match on A2000 and GB10.
- No production kernel, default, gate, format, id or API change. The CUDA backend's stream and
  `copy_to_device`'s explicit-copy callers are untouched.

## 3. Verification

### 3.1 CLI A/B on A2000 (old `minfer-1038-f02159e` vs fixed `minfer-1040-4eabdf0`, sha256 `ceabcc75…`)

Identity prompt `tests/fixtures/bench/identity-134.txt` (Qwen2.5: 155 tokens), greedy seed 42,
`-n 12`, `--n-ctx 4096`, f16 KV; `alloff` = the four optional-plane flags from the #1040 report.
Every old mixed cell that was corrupt is coherent after the fix; full GPU and Qwen3 controls are
unchanged:

| case | old | fixed | prefill old → new |
|---|---|---|---|
| 7B 147, g27, alloff | corrupt `\n...` | `**Alpha (Dog barks twice):** The dog's` | 0.36 → 0.35 s |
| 7B 147, g24, default | corrupt ; 西侧:: ll … | `**Alpha (Dog barks twice):** The dog's` | 0.97 → 0.97 s |
| 7B 155, g27, alloff | corrupt `() 方法() …` | `**Alpha (Dog barks twice):** The dog initi` | 0.36 → 0.37 s |
| 7B 155, g24, alloff | corrupt `“1 “ “...` | `**Alpha (Dog Barks Twice):** The dog's` | 1.16 → 1.14 s |
| 7B 155, g24, default | corrupt `$分析…` | `**Alpha (Dog Barks Twice):** The dog's` | 1.01 → 1.02 s |
| 7B 155, g27, default | coherent `barks twice … initi` | same | 0.21 → 0.21 s |
| 7B 155, g1, alloff | corrupt `... Computer . ...` | `**Alpha (Dog Barks Twice):** The dog's` | 7.87 → 7.75 s |
| 7B 155, g28, alloff | coherent | same | 0.30 → 0.30 s |
| 0.5B 586, g12, default | corrupt `concon..disdc…` | `This is a sequence of words that repeats in a specific p` | 1.35 → 1.32 s |
| 0.5B 586, g23, default | corrupt `sowewowo…` | `This is a sequence of words that repeats in a specific ` | 0.12 → 0.11 s |
| Qwen3 609, g16, default | coherent | coherent | 1.55 → 1.59 s |

The 0.5B g12 586-token output matches the full-GPU g24 reference; the 7B 147-token g27/g24/full
outputs match (`barks twice`) for the 12-token window. The 7B 155-token mixed plans can differ
from full GPU in case/near-tie tokens (g27 `barks twice … initi` vs g28 `Barks Twice …`). The
regression asserts the full-token equivalence on the 160-token 147-family prompt.

### 3.2 Suites (final tree)

| device | engine lib | all targets | failing tests |
|---|---:|---:|---|
| A2000 `sm_86` | **685 / 2 / 23** | **899 / 2 / 64** | #1033, #1034 |
| 2080 Ti `sm_75` | **685 / 2 / 23** | **899 / 2 / 64** | #1033, #1034 |
| GB10 `sm_121` | **686 / 0 / 22** | **900 / 0 / 63** | — |

`--no-fail-fast --lib --bins --tests -- --test-threads=1`. A2000 moved from 683/3/23 (pre-fix,
record 187) to 685/2/23: +1 is the new 7B regression, and +1 is #1035 now passing. 2080 Ti moved
684/2/23 → 685/2/23 (+1 regression); GB10 moved 685/0/22 → 686/0/22 (+1 regression). Only
#1033/#1034 remain on both nuc11 cards; #1039 is still open and not exercised here. Full log
paths are in §5.

### 3.3 #1035 targeted A/B

Pre-fix (`78cce67` production code) targeted `cuda_attn_split_decode_parity`: **0 passed / 1
failed** ×3, identical `max diff 0.0025945874 at 1672`. Fix tree: **1 passed** ×3. The full A2000
suite above likewise passes it.

## 4. Mutation evidence

- The pre-fix test commit (`e27493c`, production tree `78cce67`) is the mutation: the new 7B
  regression fails at 27/28 with a non-greedy token sequence. The fix commit makes 24/28 and 27/28
  match the reference. The regression's skip path is taken only when the 7B cache is absent.
- #1035: targeted pre-fix 3/3 fail vs post-fix 3/3 pass (same command, same GPU).
- The interposer sleep test isolates the ordering: sleep-after-first-fill 3/3 coherent vs
  sleep-after-second 3/3 corrupt vs no sleep 3/3 corrupt. The CLI A/B table shows old-vs-new on
  the same prompt/GPU.
- Capable-path coverage is unchanged: the new test is CUDA-only (`#[cfg(feature = "cuda")]`), and
  all previously passing device tests stay green on A2000, 2080 Ti and GB10; A2000/GB10 keep their
  existing coverage. The only baseline change is +1 passed (the new regression) and the sanitizer
  row's derived +1.

## 5. Honest scope and follow-ups

- **Not fixed at this record**: #1033 (q8_0 KV bytes vs CPU quantizer; fixed after this record
  by [189](189-avx2-q8-quant-parity.md)), #1034 (fused QKV epilogue bitwise) and #1039 (Q4_0
  raw-NB greedy divergence). #1034 still fails identically on both nuc11 cards; #1039 is not run
  by this change. #1010 remains open for #1034/#1039.
- Qwen3-0.6B partial offload at 609/1009 tokens was already coherent on the pre-fix binary, though
  the trace shows it also issued the sync fallback. The race is timing-sensitive. The fix covers
  that path too, but no Qwen3 corruption was reproduced to begin with.
- No macOS/Metal run: no Metal or shared graph code changed. The edit is `src/cuda/methods/copy.rs`
  plus a CUDA-only test (`classify_changes.py` reports `metal=false`; `build-macos` compiles the
  unchanged tree).
- 7B mixed vs full-GPU greedy can differ in near-tie case tokens on the 155-token identity prompt
  (`barks twice` vs `Barks Twice`). The regression pins equality on its 160-token prompt, and the
  issue acceptance is coherent/reference-matching output, not bitwise cross-backend logits.
- New test runtime is ~14 s on A2000 (three 7B loads: full reference + 24 + 27 layers) and it
  skips when the cached 7B model is absent. `scripts/test-baselines.toml` and
  `docs/TEST-BASELINES.md` carry the +1 cuda-unit pass and the derived sanitizer +1.
- Artifacts: `/home/yusiwen/nuc11-1010/results/1040-repro/` (traces, dumps, scripts),
  `/home/yusiwen/nuc11-1010/results/1040-fix/` (CLI old/new logs), `/home/yusiwen/nuc11-1010/logs/
  1040-{a2000,2080ti}-suite.log`, `1040-test-{prefix,fix}.log`, `/tmp/a845/gb10-1040-*`.

[Back to the campaign](./../CUDA-PREFILL-GEMM-CAMPAIGN.md) · [Index of step records](./index.md)
