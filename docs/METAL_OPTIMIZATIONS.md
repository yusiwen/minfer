# Metal Backend Optimizations

> **Goal**: match llama.cpp (Apple M4 Pro) performance.
> **Current gap (2026-10-07 same-model, same-parameter A/B against llama.cpp
> `c479922ac`)**: decode is **~0.88-0.99× llama** (7B Q4_K_M ≈ parity — 48.33 vs
> 48.59 t/s; 0.5B Q4_K_M 0.88×; Qwen3-0.6B Q8_0 0.89×) and long prefill is
> **~0.86-0.93×** (0.5B Q4_K_M 0.86×; 7B Q4_K_M 0.93×; Qwen3-0.6B Q8_0 0.86×).
> The full protocol and every raw number are in
> [§0.2](#02-refreshed-llamacpp-ab-2026-10-07); measured at minfer `97cc0d7` on
> `macbook (macOS 27.0.1, Apple M4 Pro)`.
> **The 2026-08-17 record (llama.cpp `88b47a755`) is superseded** and kept as
> history in [§1.1](#11-historical-same-model-same-parameter-ab-2026-08-14-record-llamacpp-88b47a755).
> The re-measured *minfer-only* rows (throughput on the cached models +
> Metal-vs-CPU parity) live in
> [§0.1](#01-graph-path-metalbackend-integration-status-2026-08-21), taken
> 2026-10-06 at `6b95763`. See [§1 Current state](#1-current-state).
>
> ⚠️ **The §0 progress table is the single source of truth for tracking**; §1-§6
> are the detailed explanations behind it. Update §0 first before changing code.
>
> ⚠️ **A hash in this file is not automatically a locator.** The four `Commit (pre-rewrite)` columns,
> and part of the change history in prose, predate a repository history rewrite: measured on
> 2026-10-10, when this caveat was written, **44 of the 47** hash-like tokens then in the file failed
> `git cat-file -t`, and the three that passed were not this repository's commits anyway (llama.cpp's
> own `c479922ac` and `88b47a755`, and an AppleClang version). Those labels are kept as *history*, not
> as citations. Subject-matched equivalents from the current history — each verified with
> `git cat-file -t` — are listed in [`METAL-BACKEND-DESIGN.md`](METAL-BACKEND-DESIGN.md) §5.2; cite the
> equivalent **and** that section together.
>
> The two classes are interleaved: records added since the rewrite also quote current-history commits,
> which do resolve, while a newer record that points back at an older change cites its pre-rewrite
> label. **Decide per hash with `git cat-file -t`** — a hash that resolves is a locator; one that does
> not is a pre-rewrite label, kept as history rather than as a dead link to repair.
>
> 📌 **Compute-graph era note (2026-08-21+, Phase 6)**: inference now runs through
> the declarative compute graph (`src/graph/`, `MetalBackend`), which dispatches
> these kernels **per op** instead of the old whole-layer `layer_gpu`. **Every
> kernel/optimization below remains valid** — the gap is in *wiring*, not kernels:
> see [§0.1 Graph-path (MetalBackend) integration status](#01-graph-path-metalbackend-integration-status-2026-08-21).
> The old-path measurements in §1 are pre-graph references; graph-path numbers
> live in §0.1.
>
> 📖 **Backend design of record**: [`METAL-BACKEND-DESIGN.md`](METAL-BACKEND-DESIGN.md)
> (`MetalBackend` lifecycle, dispatch, command buffers, model wiring, safety). This
> document stays the optimization ledger; the pre-rewrite hashes below are kept as
> history rather than as citations (see the hash caveat above), and the design doc's
> §5.2 carries subject-matched equivalents.

`scripts/check_doc_hashes.py` (#684, ADR-0064, ADR-0065) reads a machine-readable form of that
caveat: a marker line above each block it describes. The four `Commit (pre-rewrite)` tables below
carry their own marker, so the caveat applies to the table it belongs to and not to the prose around
it. A pre-rewrite label inside a prose record is pinned in `scripts/doc-hashes.toml` instead, because
a marker in the middle of a list would split it. A hash that resolves is a locator and stays one, so
no marker is a blanket "every hash here is history".

---

## §0 Progress Overview (single tracking source)

> Legend: `[x]` done (with commit) · `[ ]` to-do · `[—]` decided not to change.
> Commits are from `git log`; a few early items are marked "TODO-trace" (long
> history, to be filled in later).

### §0.1 Graph-path (MetalBackend) integration status (2026-08-21)

The graph's `MetalBackend` (`src/graph/metal_backend.rs`) dispatches one op per
call into a split-scoped `MpsCommandBuffer`. The table shows which optimizations
below already transfer.

| Graph op | Kernel used by MetalBackend | Status |
|---|---|---|
| `MatMul` | `quant_matmul_f32_on_gpu_buf` → per-type GEMM / `_multi` / ported q4_K kernel | ✅ **full transfer** (#11/#12/#27/#29/#30/#40 apply) |
| `GetRows` (embed) | `embed_tokens_gpu` → `get_rows` kernels | ✅ full transfer (#33/#38 apply) |
| `GetRows` (tail `n_out`) | `get_rows_f32` kernel (dispatch_2d gather, G3) | ✅ **G3** — last layer runs on the tail `n_out` rows (#32/#34 semantics, plan §5.5) |
| `KvcacheStore` | `store_kv` | ✅ |
| `RoPE` / `Silu` / `Add` / `Mul` / `SwiGLU` | `rope_f32` / `silu_f32` / `add_f32` / `mul_f32` / `swiglu_f32` | ✅ |
| `RmsNorm` | `rms_norm_256` (G2) | ✅ **G2** — `rms_norm_256_enabled()` (#16, ~2× faster decode dispatch cost) |
| `Attn` (prefill + decode) | flash / split / parallel / classic, gated like the old path (G1) | ✅ **G1** — nt==1 → `flash_attn_enabled(hd)` → `gqa_attn_flash` (chunked) else `gqa_attn_split_f32` else classic; nt>1 → hd 64/128 + `prefill_flash_enabled(hd)` → `attn_flash_prefill` else `matmul_attn_enabled()` → `attn_parallel_prefill` else classic (#9/#10/#13/#17/#22/#24/#25/#26) |
| `FusedQKV` (decode QKV, G4) | concat matmul (`blk.{i}.attn_qkv`) + `attn_bias_rope_store` | ✅ **G4** — nt==1 builds one fused node replacing 3 matmul + 3 bias + 2 rope + 2 store (10 dispatches → 2); q at concat offset 0 feeds attention; `MINFER_NO_FUSE_QKV=1` reverts |
| `FusedFFN` (decode gate+up, G5) | concat matmul (`blk.{i}.ffn_gu`) + in-place `swiglu_f32_off` | ✅ **G5** — nt==1 builds one fused node replacing 2 matmul + silu + mul (4 → 2 dispatches); down reads rows 0..nf; gated `nf ≤ 16384` (7B Q4_K concat matmul slower); `MINFER_NO_FUSE_FFN=1` reverts |
| Fused decode QKV / bias+rope+store (`attn_bias_rope_store`) | — (the deleted `layer_gpu` fused kernels) | ⬜ **superseded**: the graph's `Op::FusedQKV` covers the unmixed case (row above) and the mixed-quant epilogue is CUDA-only by decision ([#52](https://github.com/yusiwen/minfer/issues/52)); this row described the pre-graph command path and is kept only as history |
| `FusedQkvNorm` (Qwen3 decode, per-head Q/K RMSNorm) | concat matmul (`blk.{i}.attn_qkv`) + `rms_norm_256` (q/k in place) + `attn_rope_store` | ✅ **Qwen3 `Op::FusedQkvNorm`** (2026-08-27) — decode fuses 3 matmul + 2 qk_norm + 2 rope + 2 store → 1 concat matmul + 2 per-head norm + 1 no-bias rope+store; Qwen2's `attn_bias_rope_store` path untouched |
| `n_out` tail-row optimization (#32/#34) | tail `GetRows` + reduced last layer (G3) | ✅ **G3** — full-nt FFN/lm_head work dropped (prefill ↑~1.5× on 0.5B) |

**Graph-path measured numbers.** M4 Pro, `--temp 0` greedy; the old-path figures
come from §1/§1.6 for the same models. The graph-path column was **re-measured
2026-10-06** at `6b95763` on `macbook (macOS 27.0.1, Apple M4 Pro)`, with
`minfer bench -p <P> -n 128
-r 3 <model>` with the Metal default except the CPU row (`MINFER_DISABLE_MPS=1 -p 0`).
It replaces pre-round figures taken before the Metal round; the `Δ` column
compares against the old path, not against that pre-round figure.

| Scenario | Old path (layer_gpu) | Graph path (2026-10-06) | Δ |
|---|---|---|---|
| 0.5B Q4_0 decode, KV ~200+ | ~279 t/s (§1.1, 128 tok) | **306.19 ± 1.00 t/s** (tg128, pp440, n_ctx 584) | ≈ parity→+~10 % over old |
| 0.5B Q4_0 prefill pp390–440 | ~2530–2620 t/s (§1.1 pp430) | **6249.60 ± 10.52 t/s** (pp440, n_ctx 584) | **+~140 % over old** |
| 7B Q4_K_M decode, KV ~200+ | ~48 t/s steady | **48.52 ± 0.18 t/s** (tg128, pp206, n_ctx 350) | ≈ parity |
| 7B Q4_K_M prefill pp206 | ~240 t/s (§1.6 pp252) | **406.51 ± 0.83 t/s** (pp206, n_ctx 350) | **+~70 % over old** |
| 0.5B CPU decode | ~5.9 t/s | **149.69 ± 1.79 t/s** (tg128, pp0, n_ctx 144) | the old ~5.9 t/s is **not reproduced** — see the note below |
| Qwen3-4B Q4_K_M decode | — | **74.11 ± 0.19 t/s** (tg128, pp241, n_ctx 385) | llama-Metal 79.7 → ≈ parity |
| Qwen3-4B Q4_K_M prefill steady-state | — | **729.83 ± 0.20 t/s** (pp241) | llama ~900 → ≈ 0.81× |
| Qwen3-4B first-request prefill (241 tok) | — | **~330 ms** (241 / 729.83) | was 552 ms |

> **Parity (re-measured 2026-10-06).** `graph_metal_matches_llama_reference`
> (Qwen3-0.6B) reproduces the pinned llama-Metal greedy prefix
> `[12095, 13, 576, 6722, 315, 9625, 374, 1083, 279]` — the one *model-level*
> oracle that compares Metal against an **external** reference. The per-op
> Metal-vs-CPU gates (`metal_*_matches_cpu` in `src/graph/metal_backend/tests.rs`)
> and the four kernel isolation suites are green in the full macOS run
> (**532 / 0 / 43** unit, **21 / 0 / 6** integration; the +1 is #329's dispatch-refusal gate). **The Metal-vs-CPU
> *logits* row cannot be taken from `graph_metal_matches_cpu_logits`**: in the
> graph era both `ModelDef::forward` and `forward_graph` route through
> `Qwen2Graph::forward`, so its
> `max |Δ| = 0` compares the Metal graph with itself — the test's "CPU reference"
> comment was stale. (Both wrappers were deleted with [#799](https://github.com/yusiwen/minfer/issues/799), which left `forward_graph_cached` as the only forward entry; the measurement above stands as the dated record it is.) Filed as [#324](https://github.com/yusiwen/minfer/issues/324); no
> parity regression is implied. The
> f16/bf16 device-gate max |Δlogit| numbers are in `docs/SUPPORT-MATRIX.md`
> (their model files are not cached for a fresh run here).
>
> **The old `~5.9 t/s` CPU row is not reproduced** at `6b95763`: the same 0.5B
> Q4_0 file decodes at **149.69 ± 1.79 t/s** on the CPU with `-p 0`. A 25× gap is
> not measurement noise, so the old figure describes a different configuration
> (it is quoted from the pre-graph §1 table and may predate the CPU kernel work);
> it is left visible in the `Old path` column but must not be read as the current
> CPU number.

**Reading.** G1 (attention dispatch: flash, split, parallel) closed the decode
Key-Value (KV) cache growth regression (−44 %/−32 % → parity; 0.5B 2.1×, 7B
~1.5×). G3 (n_out tail-row reduction) cut the full-nt last-layer feed-forward
network (FFN) + lm_head work, so 0.5B prefill now **exceeds the old path** and
7B prefill is well **ahead of the old path** too. The residual gap to llama
(attention is not the bottleneck there; general matrix-multiply (GEMM) dominates
and transfers fully) is the 2026-08-17 figure above and was not re-measured.
Greedy outputs are byte-identical to the pre-G1 graph path; the flash, split,
parallel and tail-reduced paths were all verified.

**Windowed prefill ([#315](https://github.com/yusiwen/minfer/issues/315) /
[#359](https://github.com/yusiwen/minfer/issues/359) /
[#369](https://github.com/yusiwen/minfer/issues/369)).** The explicit prefill is the batched
multi-sequence path. It first ran the correctness kernel families
`kernel_gqa_attn_window_f32/_f16` (one-range `attn_span`) and
`kernel_gqa_attn_map_f32/_f16` (set-valued `kv_map`); a single-sequence prefill keeps the tuned
`attn_flash_prefill` (`src/metal/kernels/attn_window.metal`). Measured on this Mac (2026-10-07,
`macbook (macOS 27.0.1, Apple M4 Pro)`, 512 tokens, with a 0.8x bar named before the run), the
one-range path reached only **0.539x** the causal prefill's tokens/s for a two-sequence batch on
the 0.5B Q4_0 (f32, `hd` 64) and **0.159x** on Qwen3-0.6B Q8_0 (f16, `hd` 128). At the same shape
it reached **0.376x** (`~2.7x` slower) and **0.096x** (`~10.4x` slower). The map path (a shared
prefix read in place) reached **0.229x** / **0.046x**.

[#359] added the fast one-range family `kernel_flash_attn_window_blk_*`
(`src/metal/kernels/fa_window.metal`, a copy of the causal `attn_flash_prefill` tile with an
explicit `[lo, hi)` mask, selected for `nt > 1` at `hd ∈ {64,128}`) and re-measured
**0.968x / 0.918x** primary and **0.996x / 0.995x** shape-matched. [#369] added the fast **map**
family `kernel_flash_attn_window_map_*` (the same tile with a run-membership mask, `fwin_map_has`)
and measured the map arm at **0.943x / 0.914x**. All are above the 0.8x bar, and
`MINFER_NO_WINDOW_FLASH=1` restores the before numbers on **both** layouts as the A/B control. A
map whose runs are far apart pays the gap between them (the kernel tiles the global union); the
first-fit shared prefix the server emits is adjacent and does not. Protocol, node/kernel counts and
the bar are in [`METAL-BACKEND-DESIGN.md`](./METAL-BACKEND-DESIGN.md) §4.4.1.

**Graph-path TODO (wire into `MetalBackend`)**: ① ✅ G1 attention dispatch;
② ✅ G2 `rms_norm_256`; ③ ✅ G3 n_out tail-row `GetRows`; ④ ✅ G4 fused decode
QKV + bias+rope+store; ⑤ ✅ fused decode FFN gate+up (`Op::FusedFFN`);
⑥ ✅ G6 Qwen3 fused decode QKV with per-head Q/K RMSNorm (`Op::FusedQkvNorm`,
2026-08-27): decode becomes 1 concat matmul + 2 per-head norm + 1 no-bias
rope+store, replacing 3 matmul + 2 qk_norm + 2 rope + 2 store.

G1–G6 are wiring; the kernels were already tested in isolation. G3 also fixed
two allocator liveness bugs: liveness used topo_order while the scheduler
executes in build order, and input buffers were freed and reused before host
fills finished. The FFN fusion is **gated on nf ≤ 16384**: the Q4_K concat
matmul (od ≈ 37888) is slower than two separate matmuls on the 7B decode scalar
kernel, so only the 0.5B class fuses FFN.

### §0.2 Refreshed llama.cpp A/B (2026-10-07)

The §1.1 (2026-08-14/08-17) A/B against llama.cpp `88b47a755` was re-measured on
the Mac against a **HEAD** llama.cpp build, **`c479922ac`** (build 11458,
AppleClang 21.0.0.21000334, CMake Release `-O3 -DNDEBUG`; `CMAKE_C_FLAGS_RELEASE`
additionally `-ffp-contract=fast`). The minfer side is **`97cc0d7`**. The build
command was:
`cmake --build ~/git/reading/llama.cpp/build-fpc --target llama-bench llama-cli -j`.
This is outcome 1 of [#331](https://github.com/yusiwen/minfer/issues/331): the pair
was refreshed, not merely re-worded.

**Protocol (gate-contract rules 3 and 5).** Both engines use the same GGUF file from
`/Volumes/WD_BLACK/models/hf/Qwen/`, and both run the same model with the same prompt
length and context. minfer:

```
./target/release/minfer bench -p P -n 128 -r 3 <model>                       # Metal default
MINFER_CACHE_TYPE=f16 ./target/release/minfer bench -p 430 -n 128 -r 3 <Q8_0 model>
```

For llama.cpp, the 2026-08-17 pair used `minfer --greedy` against `llama-bench -b 512 -t 8`;
that comparison is kept here. `minfer bench` is the current harness: `pp` times the
prefill alone, and `tg` runs `P` prefill tokens and then times **only** the `n_gen`
decode steps. The prefill happens before the timer in
`crates/minfer-cli/src/bench.rs`'s `decode_once`, so `tg` matches `llama-bench`'s `tg`
caliber: it is the direct analogue of the old `Generated:` pure-decode number, not a
prefill-inclusive average. Both harnesses do a warmup pass before the measured reps
and report a mean over `-r 3`:

```
~/git/reading/llama.cpp/build-fpc/bin/llama-bench -m <model> -p P -n 128 -r 3 -b 512 -t 8
```

**Ambient state.** `macbook (macOS 27.0.1, Apple M4 Pro)`, hostname
`macbookpro-ysw`, AC power (battery 80 %, not charging), no recorded thermal or
performance warning; the box was otherwise loaded (Microsoft Edge + opencode/agent
active, 15-min load average ≈ 7). Both engines ran back-to-back in one session, so
the *ratio* is the robust quantity; each engine's absolute t/s carries the shared
ambient load. Each cell is the harness mean ± stddev over the 3 measured reps.

**Qwen2.5-0.5B-Instruct Q4_K_M** (`qwen2.5-0.5b-instruct-q4_k_m.gguf`):

| Test | llama.cpp `c479922ac` (t/s) | minfer `97cc0d7` (t/s) | minfer / llama |
|---|---|---|---|
| pp430 (long) | 6781.16 ± 280.14 | 5827.26 ± 51.13 | **0.86×** |
| tg128 after pp430 | 298.52 ± 13.44 | 262.68 ± 3.20 | **0.88×** |
| pp30 (short) | 2844.87 ± 100.80 | 2053.06 ± 8.42 | 0.72× |
| tg128 after pp30 | 286.04 ± 7.41 | 277.09 ± 1.67 | 0.97× |

**Qwen2.5-7B-Instruct Q4_K_M** (split GGUF, entry part `…-00001-of-00002.gguf`):

| Test | llama.cpp `c479922ac` (t/s) | minfer `97cc0d7` (t/s) | minfer / llama |
|---|---|---|---|
| pp495 (long) | 469.79 ± 1.89 | 438.61 ± 1.58 | **0.93×** |
| tg128 after pp495 | 48.59 ± 1.60 | 48.33 ± 0.31 | **0.99×** |
| pp30 (short) | 337.77 ± 0.30 | 285.93 ± 0.80 | 0.85× |
| tg128 after pp30 | 48.76 ± 0.26 | 47.95 ± 0.77 | 0.98× |

**Qwen3-0.6B Q8_0** (f16 KV cache both sides; minfer `MINFER_CACHE_TYPE=f16`,
llama-bench default `-ctk f16 -ctv f16`):

| Test | llama.cpp `c479922ac` (t/s) | minfer `97cc0d7` (t/s) | minfer / llama |
|---|---|---|---|
| pp430 (long) | 5645.83 ± 160.28 | 4881.25 ± 10.44 | 0.86× |
| tg128 after pp430 | 235.97 ± 5.40 | 210.67 ± 0.83 | 0.89× |

For the Q4_K_M rows, minfer's auto KV rule keeps the 0.5B class on f32 and the 7B
class on f16, while llama-bench uses f16 for both. This asymmetry is stated, not
corrected; the 2026-08-17 record had the same one.

**Reading.** The 2026-08-17 "long prefill ~2.6-2.7×" no longer holds: long prefill
is now **0.86-0.93×** (1.07-1.16× slower) and decode is **0.88-0.99×** (7B at
parity). Short-prompt `pp30` stays dispatch/overhead-bound on both engines and is
not a clean attention lever (0.72-0.85×).

### §0.3 Small-batch prefill re-measurement (#40, 2026-10-09)

[#40](https://github.com/yusiwen/minfer/issues/40) closed with "the nt∈[2,8]
small-od gap vs llama's ext kernel (0.5B pp4 141 vs 583) remains open — low value
(2-8 token prompts), deferred". That was a **0.24×** A/B taken 2026-08-21 against a
then-HEAD llama.cpp. The figure is stale, and a reader of §0 could not tell the
deferral from an oversight. The figure was re-measured 2026-10-09 at minfer `270b6b3`
on `macbook (macOS 27.0.1, Apple M4 Pro)`, hostname `macbookpro-ysw`, AC power
(~79 %), the box otherwise loaded (Edge + agent; 15-min load ≈ 7-8), against the
§0.2 llama.cpp reference **`c479922ac`** (build 11458, AppleClang 21.0.0.21000334,
`-O3 -DNDEBUG -ffp-contract=fast`).

**Protocol.** Both engines use the same GGUF, from
`/Volumes/WD_BLACK/models/hf/Qwen/Qwen2.5-0.5B-Instruct-GGUF/`:
`qwen2.5-0.5b-instruct-q4_k_m.gguf` (the §0.2 model) and `…q4_0.gguf`. §0 #40
recorded the `pp` point ("pp4") but not the `tg`, so the §0.2 harness is used whole.
Each engine ran **its own contiguous sweep** (minfer first, then llama) from a
settled box with `-r 5`:

```
./target/release/minfer bench -p P -n 128 -r 5 <model>                      # Metal default
~/git/reading/llama.cpp/build-fpc/bin/llama-bench -m <model> -p P -n 128 -r 5 -b 512 -t 8
```

| `pp` | minfer k_m | llama k_m | ratio | minfer q4_0 | llama q4_0 | ratio |
|---|---|---|---|---|---|---|
| 2 | 230.5 | 352.5 | 0.65 | 279.1 | 501.1 | 0.56 |
| 4 | 306.1 | 917.7 | 0.33 | 533.2 | 821.7 | 0.65 |
| 8 | 446.8 | 1658.1 | 0.27 | 884.3 | 1679.0 | 0.53 |
| 30 | 2258.2 | 2136.7 | 1.06 | 2432.8 | 2703.3 | 0.90 |

**Reading.** The recorded `0.24×` is stale: minfer's `pp4` roughly doubled since
#40, and the ratio at `pp2-8` is now **~0.3-0.65×**. Repeats spread that band, because
tiny-`pp` timing is a few ms of per-call setup and the session's ambient dominates.
llama's own `pp30` moved 2845 → 2137 between §0.2 and this run, and each engine's
`pp4` ratio across four sessions fell in 0.33-0.52 for k_m and 0.52-0.65 for q4_0. At
`pp30` the engines are within ~±15 %.

The gap is real and lives where #40 left it. The `nt∈[2,8]` small-od matmuls still
take the serialized `_multi` kernel, while llama runs `kernel_mul_mv_ext` (the
batched matvec). The GEMM gate was then `nt >= 2 && (od >= 2048 || nt >= 9)`, the same
expression copied into all seven quant arms and now one function in
`src/metal/policy.rs` (§0.4). So a 0.5B's `attn_qkv` (od 1152) stays on the multi path
through `nt` 8; the GEMM did kick in at `nt >= 9`, which is why the ratio improves
through `pp12-16`.

**Decision — kept deferred (2026-10-09).** The fix is a `mul_mv_ext`-style
batched-matvec kernel family, with a surface comparable to the q4_K decode port of
[#27](https://github.com/yusiwen/minfer/issues/27). It speeds up **only 2-8 token
prompts**, a window real chat/system prompts never occupy: the engines are already at
**0.86-0.93×** at `pp30-495` (§0.2). The cost buys a few milliseconds of one-time
prompt processing for single-word-style inputs and does not justify the kernel
surface. **Revisit trigger:** a workload that actually runs 2-8 token prompts at
volume (single-token completions, an embedding/similarity path, or speculative-draft
prefill), or a batched-matvec kernel landing anyway for a larger reason. The work is
filed as [#431](https://github.com/yusiwen/minfer/issues/431), so the finding is
schedulable and searchable; the trigger above still decides when it is worth starting.
Until then, this is a decision, not an oversight.

**Superseded 2026-10-22 — see [§0.4](#04-small-batch-band-rebuilt-on-measurement-2026-10-22-431--651).**
The trigger fired: the speculative decoder verifies `nt = d + 1` rows. The band was
re-measured on both axes, and the GEMM gate is no longer
`nt >= 2 && (od >= 2048 || nt >= 9)`. It is now `od >= 2048` plus `nt >= 4` on the
`_multi` arm and `nt >= 6` on the Q4_K/Q6_K single-grid arm (§0.7), decided in one
place (`policy::gemm_preferred(nt, od, arm)`). The numbers below stay as the
2026-10-09 record.

### §0.4 Small-batch band rebuilt on measurement (2026-10-22, #431 + #651)

**Protocol.** `macbook (macOS 27.0.1, Apple M4 Pro, 48 GiB)`, models under
`/Volumes/WD_BLACK/models/hf/Qwen/`, minfer `fdd92dd` + the change below, AC power.
The box was **loaded** throughout (15-min load average 4.5-29 — Edge, an agent, and
the build/test runs of this session), so every figure here is a single `-r 5`
median, not the campaign's interleaved same-window A/B: treat the bands
(±2-10 %) as wider than the digits suggest. Cost protocol: `minfer specverify -p
512 -r 20`; prefill protocol: `minfer bench -p P -n 128 -r 5`; identity:
`scripts/identity_battery.sh` (4 prompts × 200 greedy tokens, byte comparison).

**Trigger.** §0.3 deferred the window with the argument that "a window real chat
prompts never occupy", and named "speculative-draft prefill" as the revisit trigger.
[#651](https://github.com/yusiwen/minfer/issues/651) fired that trigger: a speculative
round verifies `nt = d + 1` rows (`d <= 7`), which is exactly this band. The table
below was measured before any change; these are the numbers the fix had to move:

| target | `C_T(1)` | `C_T(3)` | `C_T(5)` | amortization `nt=3` | e2e spec `d=2` |
|---|---|---|---|---|---|
| Qwen2.5-7B q4_K_M | 20.61 ms | 100.84 ms | 103.07 ms | 0.61× | 19.6 tok/s = **0.43×** |
| Qwen2.5-14B q4_K_M | 41.78 ms | 180.54 ms | 189.34 ms | 0.69× | 11.9 tok/s = **0.59×** |

`C_T(5) ≈ C_T(3)` is the tell: the cost was **flat in `nt`** because the GEMM's 32-row
M tile spends 29 of its 32 rows on padding. The same probe produced two further
findings, both filed and fixed here. `MINFER_GEMM=0` on a 14B **hung the GPU**
(10 s submit timeout in `src/metal/backend`, `gpu_abort` path), because the Q4_K/Q6_K
`_multi` kernels read past the weight tensor for a partial tile. And `specverify`
labelled every Metal run `(cpu)`.

**What changed (one PR).**

1. **One dispatch authority.** `policy::gemm_preferred(nt, od)` +
   `policy::gemm_enabled()` replace the same `nt >= 2 && (od >= 2048 || nt >= 9)`
   expression that had been copied into all seven quant arms. That duplication is
   what [#431](https://github.com/yusiwen/minfer/issues/431) was filed about, and it
   is why the comments around it still claimed `nt >= 16`
   ([#652](https://github.com/yusiwen/minfer/issues/652)).
2. **The boundary is two-variable, both axes measured.** `nt >= 4 && od >= 2048`
   (the row floor became arm-dependent on 2026-10-23; see §0.7).
   On rows: at `nt = 3` the GEMM costs 100.8 ms against 58.3 ms for the matvec
   family, and at `nt = 5` it is 103.1 against 114.4. On width: at `nt = 4..8` the
   0.5B's narrow rows (`od` 896-1152) lose through the GEMM by **1.56×** (341 vs
   533 t/s), because the 64-wide N tile is then the half that under-fills. The old
   rule's `od >= 2048` half was right; its `nt >= 9` half was wrong.
3. **Q4_K / Q6_K `_multi` rewritten** (`src/metal/kernels/mul_f32act_kquant.metal`):
   the block's weights decode once, the token loop sits *inside* the block loop, and
   each token keeps its own accumulators. `MAXT = 4` is load-bearing: at 8 the
   accumulator set spilled and `nt = 3` cost 89 ms instead of 58 ms. Q6_K's block dot
   became one `inline` function shared by the decode kernel and the `_multi` kernel.
   A verbatim copy of the same expression disagreed with it by ~1 ULP in 72 % of the
   outputs (Metal contracts or reassociates float code per kernel), which is enough
   to break the verify band's bitwise contract.
4. **Gates.** `policy::gate_tests` pins the boundary (device-free, no environment
   mutation), and `small_batch_matvec_is_per_row_exact_for_every_quant` asserts that
   `nt = 2/3/5/8` rows are **bitwise** the `nt = 1` value for all seven quant arms at
   `od` 512 and 4096. Before this, the band had no kernel-level test at all: the only
   matmul test started at `nt = 430`, i.e. the GEMM.

**Small-batch prefill, before → after** (0.5B, `bench -n 128 -r 5`; the "before"
column is the §0.3 record of 2026-10-09):

| | before | after | ratio |
|---|---|---|---|
| q4_K_M `pp2` | 230.5 | **350.4** | **1.52×** |
| q4_K_M `pp4` | 306.1 | **491.8** | **1.61×** |
| q4_K_M `pp8` | 446.8 | **772.1** | **1.73×** |
| q4_K_M `pp30` | 2258.2 | 2276.3 | 1.01× |
| q4_0 `pp2` | 279.1 | **427.5** | **1.53×** |
| q4_0 `pp4` | 533.2 | 551.6 | 1.03× |
| q4_0 `pp8` | 884.3 | 936.6 | 1.06× |
| q4_0 `pp30` | 2432.8 | 2455.6 | 1.01× |
| 7B q4_K_M `tg128` | 48.33 | 49.13 | 1.02× (no regression) |
| 7B q4_K_M `pp30` | 285.93 | 288.12 | 1.01× (no regression) |

The q4_K_M gains come from the rewritten `_multi` kernels; that quant is the one the
0.5B uses for its narrow rows. q4_0's `pp2` gain comes from the policy alone, since
its `_multi` already streamed per token; the rest of its rows are inside the noise
band.

**Speculative decoding on Metal: our verify round is 2.5-3x more expensive than
llama.cpp's, and that — not the chip — is why we lose.** The table below is after the
change, on this box:

| target | `C_T(1)` | `C_T(3)` | `C_T(5)` | amortization `nt=3` | e2e spec `d=2` |
|---|---|---|---|---|---|
| 7B q4_K_M | 20.65 ms | **58.31 ms** | 99.47 ms | 1.06× | 31.6 tok/s = **0.70×** |
| 14B q4_K_M | 39.83 ms | **110.26 ms** | 175.00 ms | 1.08× | 18.3 tok/s = **0.85×** |

Acceptance is unchanged: 61.1 % of drafted tokens at 2.22 tokens/round on the 7B, and
70.4 % / 2.37 on the 14B. The identity battery stays **4/4 identical**. The verify
forward is 1.7× cheaper than before, but `C_T(3)/C_T(1) = 2.8×` against 2.22 tokens
per round, so *our* round costs more than it saves.

**The control that invalidates the obvious reading of that number** (added the same day;
the first version of this section concluded "no configuration can win on this chip" and
that conclusion was **wrong**):

| 14B q4_K_M + 0.5B q4_K_M draft, `-n 64`, greedy | base | `d=2` | `d=4` | `d=8` | `ngram` (no draft) |
|---|---|---|---|---|---|
| minfer | 21.4 tok/s | 18.5 (**0.86×**) | 13.4 (**0.63×**) | — | — |
| llama.cpp `c479922ac` (b11458) | 25.3 tok/s | 30.0 (**1.19×**) | 32.6 (**1.29×**) | 21.8 (0.86×) | 24.6 (0.97×) |

Both engines ran on the same machine, with the same two GGUFs, the same prompt and the
same session (load average 11.7; a second session agreed: llama 23.3 → 30.25 at `d=2`).
**llama.cpp wins 1.19-1.29× here with the same draft**, so neither the hardware nor the
draft is the constraint. The `ngram` row also shows that the win needs a draft, not
batching in general.

The table decomposes each engine's `d=4` round (tokens/round ≈ 2.5, llama decode step
39.5 ms, ours 46.7 ms, draft step 7.8 ms ours / ~4 ms llama):

| | per token | round | minus 4 draft steps | verify `nt=5` | vs one decode step |
|---|---|---|---|---|---|
| minfer | 74.6 ms | ≈187 ms | 31 ms | ≈156 ms (specverify: 175) | **3.9-4.4×** |
| llama.cpp | 30.7 ms | ≈77 ms | 16 ms | ≈61 ms | **1.1-1.6×** |

**Same `nt`, same weights: llama's verify is 2.5-3× cheaper.** The cause is visible in
the kernel-level profile above: our `_multi` matvec pays roughly **one full weight pass
per extra row**. A 7.23 MB Q4_K matmul costs 0.076 ms at `nt=2`, 0.107 at `nt=3` and
0.354 at `nt=8`, against ≈32 µs for one pass. So the "weights read once" rewrite
separates the accumulators without amortizing on the hardware, because it is
activation/instruction-bound. llama's `kernel_mul_mv_ext` (its `mul_mv.metal`) keeps
one row-block's weights live while a fully unrolled `n`-token inner loop accumulates,
which is what makes its verify round nearly free.

**Corrected conclusion.** `d = 2` is 0.70×/0.85× *for minfer's kernels today*; it is
**not** a property of this chip. Both kernel increments this pointed at were then
built and measured out: an 8-row GEMM tile and a port of llama's `mul_mv_ext` shape.
The increment is therefore no longer a kernel design; see
[§0.5](#05-two-no-go-kernels-and-where-the-verify-cost-lives-2026-10-22) for their
numbers and for where the remaining gap actually is.

The measured policy has this identity boundary. `nt <= 3` is bitwise with decode on
every shape. `nt >= 4` takes the GEMM for wide targets and is tolerance-class, except
on Q4_K/Q6_K from §0.7: there the bitwise single-grid arm now reaches `nt = 6` and the
GEMM starts at 7, so `d = 3..5` verifies are bitwise and `d >= 6` is not. This is
stated rather than assumed, per
[ADR-0010](adr/0010-the-identity-gate-bitwise-by-default.md) and
[ADR-0017](adr/0017-speculative-decoding-refuses-what-it-cannot-carry.md).

### §0.5 Two no-go kernels, and where the verify cost lives (2026-10-22)

§0.4's control showed llama.cpp winning 1.19× (`d=2`) and 1.29× (`d=4`) with the *same*
draft on this box while minfer loses. Two kernel experiments followed, and both were
measured out. They are recorded because a negative result that is written down is
cheaper than one that is rebuilt. The protocol was per-dispatch timing in one warm
command buffer: each kernel was dispatched `n` times, warmed, then timed (the
`matmul_bandwidth_profile` method), with a single-token dispatch at the same shape as
the "one weight pass" unit.

**Experiment 1 — an 8-row token tile (`NR1 = 8`) for the Q4_K GEMM.** One threadgroup
covers `64 od × 8 tokens`; the four simdgroups split the od axis instead of splitting
it by (token half, od half). The gate was bitwise equality with the 32-row tile over
3 shapes × `nt` 2/3/5/8 (12 cases), plus a deliberate store-offset mutation that
turned it red.

| Q4_K attn_q, ms per dispatch (warm) | 8-row tile | per-row matvec | 32-row GEMM |
|---|---|---|---|
| 7B `nt=2` (7.2 MB) | 0.123 | **0.076** | 0.225 |
| 7B `nt=3` | 0.125 | **0.107** | 0.224 |
| 7B `nt=8` | 0.136 | 0.354 | **0.227** |
| 14B `nt=3` (14.7 MB) | 0.191 | — | **0.323** |

It halves the 32-row tile and is flat in `nt`, but it **loses to the per-row matvec
exactly in the band it was built for** and wins only where the GEMM already runs. There
is no wiring case.

**Experiment 2 — llama's `mul_mv_ext` shape for Q4_K**: `float4` dequant, `dot(float4,
float4)` accumulation, partial-lane `simd_shuffle_down`, one pipeline per token count
(`r1ptg = nt`), 8 output rows per threadgroup. The gate checked max relative error
**1.37e-5** against the decode kernel (asserted at 2e-5), a ratchet that is **bitwise 0**
against the 32-row GEMM on exactly-representable data, and a K-chunk mutation that
turned both red.

| ms per dispatch (warm) | `ext` | 32-row GEMM | per-row matvec |
|---|---|---|---|
| 7B `nt=4` | **0.162** | 0.220 | 0.140 |
| 7B `nt=5` | 0.209 | 0.222 | 0.201 |
| 7B `nt=8` | 0.292 | **0.220** | 0.349 |
| 14B `nt=4` | 0.323 | **0.316** | 0.262 |
| 14B `nt=8` | 0.592 | **0.317** | 0.720 |

Per-row marginal, in units of one weight pass: **`ext` 1.23 (7B) / 1.44 (14B)**, the
existing matvec **1.97 / 2.46**, and the GEMM **0.0** by construction (its 32-row tile
is paid once). So the port improved on the matvec and still lands an order of magnitude
above the ~0.2 a weight-bound verify needs. Beating the GEMM at `nt=4` (1.36×) and
losing at `nt=8` (0.75× / 0.54×) is not a wiring case.

**Attention is not the cost.** 7B `C_T(3)/C_T(5)` under the attention switches: default
58.0 / 99.3 ms; `MINFER_NO_PREFILL_FLASH=1` 62.4 / 104.1; `MINFER_NO_MATMUL_ATTN=1` 58.1 /
99.1; both 77.9 / 127.8. The shipped flash prefill is the fastest of the four, so the verify
round's cost is in the matmuls.

**What matching llama would take.** 14B, with a decode step of 46.7 ms ours and 39.5 ms
llama, and 9 GB of weights (one pass = 39.5 ms):

| | needs | has | factor |
|---|---|---|---|
| `d=2` (30.0 tok/s) | ≈70 ms verify | 110 ms | **1.57×** |
| `d=4` (32.6 tok/s) | ≈70 ms verify | 178 ms | **2.54×** |

`≈70 ms` is not a miracle number: it is one weight pass plus five rows of row work, so
the target is the floor, and llama is at it. llama's two figures are nearly equal: its
32-row `mul_mm` (which is what it uses at `ne11 = 3`, since its K-quant `mul_mv_ext` tier
starts at 4) and its `mul_mv_ext` at `ne11 = 5` are both ≈one-pass class, while our two
kernels are both ≈4.5 passes.

**Where the remaining gap is — hypothesis, not yet measured.** Our 32-row GEMM does its
MACs at ≈2.5 TMAC/s (≈30 % of the half-precision peak); llama's, by the same reverse
arithmetic, ≈6.7 TMAC/s (≈78 %). The tile shape and `simdgroup_half8x8` are the same, so
the prime suspect is the Q4_K **dequant staging** (`dequant_q4_k_16` → `sa`) rather than
the mma. This is also consistent with the earlier profile, which showed this GEMM
streaming weights at 32-46 GB/s while the `nt == 1` matvec reaches 214 GB/s. The next
step is a diagnostic that times the staging loop and the mma loop separately (two
variants of the same kernel, test-only), not another kernel design.

**The staging hypothesis, tested and refuted (same day).** §0.5's guess was that the
Q4_K **dequant staging** kept the GEMM at ≈30 % of peak. Two test-only variants of the
same kernel were measured at `nt = 32`, interleaved, min-of-3 after pre-warming every
variant. One was staging only (no mma loop); the other was mma only (constant fill
instead of dequant, both keeping the barriers and the store):

| shape | `T_full` | `T_stage` | `T_mma` | mma marginal | dequant marginal (≤) | shared bucket |
|---|---|---|---|---|---|---|
| 7B attn 3584×3584 | 0.227 ms | 0.099 | 0.185 | 56.4 % | 18.5 % | 25.1 % |
| 7B ffn 18944×3584 | 0.791 ms | 0.375 | 0.659 | 52.6 % | 16.7 % | 30.7 % |
| 14B ffn 5120×13824 | 0.895 ms | 0.465 | 0.690 | 48.0 % | 22.9 % | 29.1 % |

`T_stage + T_mma` is 1.24-1.31× `T_full` on every shape. That is expected, because the
split variants duplicate both per-k-step barriers, and the full kernel overlaps the next
k-step's dequant with the current mma. The dequant specifically is **at most 17-23 %** of
the time, and its marginal cost implies 172-289 GB/s on the weight bytes, i.e. already at
DRAM roofline. The full kernel's low weight-stream rate (31.8-44.5 GB/s against
staging-alone's 72.9-101.8) is a *consequence* of the mma being the critical path, not
evidence against the dequant.

So the guess was wrong, and the record keeps it that way: **the mma loop is the cost.**
The mma-only variant runs at **3.30 TMAC/s** on both ffn shapes (≈40 % of the
half-precision peak), while the full kernel is at 2.75/2.53. Even a free staging would
leave the GEMM near 40 %. The loop's visible candidates are its geometry (4 simdgroups ×
8 accumulators per threadgroup) and **three `simdgroup_barrier(mem_none)` per 8×8×8 step
— twelve per 32-element K chunk for 32 mma ops**. A 2× mma improvement would take the
14B verify at `nt = 3` from 110 ms to ≈85 and at `nt = 5` from 178 to ≈110: parity at
`d = 2` becomes plausible, while `d = 4` stays out of reach. That work is a **prefill**
lever (it moves `pp30+`, which sits at 0.86-0.93× of llama), and it should be accepted
against that bar rather than against speculative decoding.

**The 7B is out of reach and the record says why.** At `d=2` it would need a verify of
≤25 ms (from 99) to reach 1.2×. Its draft alone is 7.8 ms/step, or 71 % of the
21.9 ms/token, so even a free verify leaves it at 0.84×. The 14B is the only target worth
kernel work.

### §0.6 The `_multi` scheduling change: one threadgroup per (row tile, token) (2026-10-23, #651 + #431)

§0.5 changed the kernel, and both attempts were measured out. This increment changes only
the **scheduling**. The shipped single-token Q4_K/Q6_K kernel already takes its token from
`tgpig.y` (`const int t = (int)tgpig.y; if (t >= p[2]) return;`) and addresses both operands
by it. Dispatching it with `grid.y = nt` therefore gives one threadgroup per (output-row
tile, **token**), and the concurrent waves share the weight stream through L2. Production
now does that for `nt <= 8`. For `nt > 8` it keeps `_multi` with `grid.y = 1`: that is the
band `MINFER_GEMM=0` sends long prefills to, and it must not be charged `nt` threadgroups.
`nt == 1` is unchanged. No kernel body, policy tier or pipeline changed.

Measured on `macbook (macOS 27.0.1, Apple M4 Pro)`, 2026-10-23, AC power, load average
13.5/11.7/8.4, with `n = 50` dispatches in one command buffer, every variant pre-warmed, min of
3 interleaved runs. The model is Q4_K; "passes/row" is the per-extra-row weight-stream
marginal in units of one weight pass, from the same run:

| od×id | nt | `_multi` | single `grid.y=nt` | ratio | `_multi` passes/row | single passes/row |
|---|---|---|---|---|---|---|
| 3584×3584 | 3 | 0.1041 ms | **0.0737** | 1.41× | 1.37 | 0.84 |
| 18944×3584 | 3 | 0.4823 | **0.3662** | 1.32× | 1.02 | 0.65 |
| 5120×13824 | 3 | 0.7426 | **0.3954** | **1.88×** | 1.67 | 0.66 |
| 3584×3584 | 5 | 0.2017 | **0.1248** | 1.62× | 1.59 | 0.89 |
| 18944×3584 | 5 | 1.0802 | **0.6265** | 1.72× | 1.45 | 0.74 |
| 5120×13824 | 5 | 1.3831 | **0.6754** | 2.05× | 1.77 | 0.74 |

**Identity.** `f32::to_bits`-identical to `_multi` at 16/16 gate cases (Q4_K and Q6_K ×
(3584, 3584) and (5120, 13824) × `nt = 2, 3, 5, 8`). The **production** entry is gated
bitwise against the forced `_multi` path at `nt = 2, 3` on both shapes, plus `nt = 2, 3, 5, 8`
on a narrow shape that keeps production on the matvec branch. A `grid.y → 1` mutation leaves
tokens `1..nt` untouched and turns the production gate red (exit 101, first mismatch at
`t=1`); the restored tree is byte-identical and green again.

**Verify cost, `specverify -p 512 -r 20` on the 14B q4_K_M, same box:**

| | `C_T(1)` | `C_T(3)` | `C_T(5)` | `nt=3` amortization |
|---|---|---|---|---|
| before (#654, 2026-10-22) | 39.83 ms | 110.26 ms | 175.00 ms | 1.08× |
| after (this change) | 41.38 ms | **86.53 ms** | 176.17 ms | 1.43× |

The per-extra-row verify cost, the quantity this change targets, moved from
`(110.26 − 39.83) / 2 = 34.2 ms/row` to `(86.53 − 41.38) / 2 = 22.6 ms/row`: **1.51×
better**, i.e. 0.55 decode-step-equivalents per row against llama's ≈0.43 and our previous
≈0.82. `C_T(5)` is unchanged **by policy**, not by measurement: at `nt = 5` on these wide
`od`s the default policy still takes the 32-row GEMM, which this change does not touch.
`C_T(3)` landed at **86.5 ms against the 80 ms bar**, a miss of 6.5 ms. The residual is the
part the dispatch cannot move: attention, norms, logits readback, plus the prefill half of
the phase.

**End-to-end, 14B q4_K_M + 0.5B q4_K_M draft, `-n 64`, greedy, two interleaved rounds,
same prompt for all three arms.** This is the recorded baseline's prompt (`Explain the difference
between TCP and UDP, and give one concrete example where each is the right choice.`). The
prompt matters because acceptance is a property of prompt × model pair. An earlier run of
this section used the battery's prose prompt, accepted 48.5 % at 1.94 tokens/round and read
0.90×, which was a prompt confound, not a result of this change, and not the bar measurement.

| | round 1 | round 2 | mean |
|---|---|---|---|
| sequential | 19.4 tok/s | 19.6 | 19.5 |
| `--spec-draft-n 2` | **23.0** | **22.8** | **22.9 = 1.17×** |
| `--spec-draft-adaptive` | 22.4 | 22.7 | 22.6 = 1.16× |

The `d = 2` round accepted **70.4 %** of 54 drafted tokens at **2.37 tokens/round** —
exactly the §0.4 baseline's yield, so the ratio compares the same work. It lands at
**1.17×**, clearing the ≥1.1× bar.

**The acceptance-independent number: round cost.** A speculative round is one verify at
`nt = 3` plus two single-token draft steps (7.8 ms each, §0.4): before `110.26 + 2 × 7.8 =
125.9 ms`, after `86.53 + 2 × 7.8 = 102.1 ms` — **1.23× cheaper per round** at an unchanged
yield of 2.37 tokens/round (the yield is the model pair × prompt, not this kernel). That is
53.1 → 43.1 ms/token, or 18.8 → 23.2 tok/s, which matches the measured 23.0/22.8. The
sequential rate this session was 19.4-19.6 tok/s against the 2026-10-22 record's 21.4
(ambient load 13 vs 11.7). That is why the measured ratio sits above the recorded-sequential
projection: the ratio is in-session, while the round cost does not depend on the draw.

**Controls.** The 4-prompt `scripts/identity_battery.sh` (7B q4_K_M target, 0.5B q4_K_M
draft, adaptive) stays **4/4 identical**. On the 7B q4_K_M, `bench -p 4 -n 128 -r 3` / `-p 8`
gives `pp4` 41.97 ± 0.25 t/s, `pp8` 74.14 ± 0.86, `tg128` 47.48 ± 0.23 / 47.20 ± 0.44. Those
rows are untouched by construction: `nt = 4/8` on a 3584-wide `od` still takes the GEMM, and
`nt = 1` never entered this branch. They are therefore a control, not a measured improvement.

**Superseded 2026-10-23 — see [§0.7](#07-the-single-grid-arm-keeps-the-matvec-band-two-rows-longer-2026-10-23-651).**
`nt = 4` no longer "still takes the GEMM": the two single-grid families keep the matvec arm
through `nt = 6`, so `pp4` on a wide target is now an arm change, not a control. Both
increments this paragraph prices ("priced and still open") are settled: one landed, and one
narrowed to a per-arm measurement.

### §0.7 The single-grid arm keeps the matvec band two rows longer (2026-10-23, #651)

**What changed.** `GEMM_MIN_NT` was one row floor for all seven quant arms. It is now the
floor of the `_multi` arm only. Q4_K and Q6_K, the two families that also have the shipped
single-token kernel, get `GEMM_MIN_NT_SINGLE_GRID = 6`, because that arm's per-extra-row
cost is roughly half `_multi`'s (§0.6: 0.71-0.82 weight passes per row against 1.3-1.8).
The GEMM's fixed 32-row tile therefore needs two more rows to pay off. The other six arms
keep 4. The capability is explicit in the policy rather than implied by the type match:
`BandArm::{MultiOnly, SingleGrid}` + `gemm_min_nt(arm)`, so an arm cannot inherit a floor it
was not measured at.

**The measurement.** §0.6 priced this from a `_multi`-vs-single comparison and left `nt =
4/6/7` unmeasured. The band where the *decision* lives is GEMM-vs-single, so the profile now
dispatches all four arms **explicitly** (production, GEMM, `_multi`, single grid; trusting
`shipped` would have measured the matvec against itself the moment the gate moved).
The method is that of §0.6: `n = 50` dispatches in one command buffer, every variant
pre-warmed at every `nt`, min of 3 interleaved rounds, cell order rotated. Q4_K, M4 Pro,
2026-10-23, second run (the first produced the same numbers within ±1 %):

| od×id (target) | nt=4 | nt=5 | nt=6 | nt=7 | nt=8 |
|---|---|---|---|---|---|
| 3584×3584 (7B attn_q) | **0.45** | **0.55** | 0.67 | 0.79 | 0.89 |
| 18944×3584 (7B ffn) | **0.65** | **0.81** | 0.99 | 1.16 | 1.34 |
| 5120×13824 (14B ffn) | **0.61** | **0.77** | 0.93 | 1.09 | 1.26 |

`single grid / GEMM`, below 1.00 meaning the matvec wins. `nt = 4` and `5` win on every
working-set shape by 1.2-2.2×, which is what the floor of 6 buys. `nt = 6` was a tie on the
two wide shapes (0.99, 0.93) and a 1.5× win only on the narrowest. The crossover also moves
**right** with `od`, so the widest row in every model, `output.weight`, was left on the GEMM
unmeasured rather than bet on. `nt = 7, 8` are the GEMM's by measurement (1.09-1.34), which
is why the band stops at 6 rather than at 8.

**The row that was left unmeasured, measured (2026-10-23, same method, second session).** The
profile now carries `output.weight` as its own case, on both K-quant types. Its first finding
corrects the paragraph above: a `q4_K_M` file stores that row as **Q6_K padded to `od`
152064**, not 151936. K-quants block by 256, and 152064 = 594 × 256, while the vocabulary's
151936 is not a multiple (32-aligned types such as Q8_0 keep 151936). The second finding is
that the row decides the `nt = 6` question **against** raising the floor, and by more than
the working-set shapes did:

| od×id, type | nt=4 | nt=5 | nt=6 | nt=7 | nt=8 |
|---|---|---|---|---|---|
| 152064×3584, Q6_K (`output.weight`) | 0.94 | 1.18 | **1.41** | 1.65 | 1.89 |
| 152064×3584, Q4_K | 0.73 | 0.93 | **1.13** | 1.33 | 1.54 |

A repeat at the shipped per-shape count (`n = 10`, see below) reproduced the three decisive
cells within 1 %: Q6_K 0.95 / 1.18 / 1.42 at `nt = 4, 5, 6`, Q4_K 0.74 / 0.93 / 1.13. The
wide cases now run `n = 10` dispatches per timed buffer instead of 50. One dispatch there is
2-11 ms, so ten already bury the command-buffer floor; fifty made the profile a 70-second
tax (25 s now) on every macOS `cargo test` run.

At `nt = 6` the GEMM is 41 % ahead on the Q6_K form, so a floor of 7 would have been a
straight regression on the very row it was supposed to help; the "tie" at 6 was a
narrow-shape artifact. The floor stays 6, now for a measured reason instead of a deferred
one. The table also prices the *lower* direction: on that row the matvec is 6-18 % slower at
`nt = 4, 5` for Q6_K (while still faster for Q4_K), but the row is 1 of ~170 matmuls, i.e.
~0.3-0.7 % of the verify. That is not worth a third policy axis, and not worth trading the
bitwise logits the matvec arm gives `d = 3, 4`. No policy change came out of this
measurement; the profile case and this paragraph are the whole deliverable.

**Model level** (14B q4_K_M, `specverify -p 512 -r 20`, same box, greedy, both passes):

| | `C_T(1)` | `C_T(3)` | `C_T(4)` | `C_T(5)` | `C_T(6)` | `C_T(7)` |
|---|---|---|---|---|---|---|
| before (`4f8fec4`) | 39.51 ms | 83.84 | 171.38 | 172.85 | 174.12 | 175.84 |
| after | 39.83 | 84.20 | **110.23** | **138.00** | 174.25 | 175.78 |
| ratio | — | 1.00× | **1.55×** | **1.25×** | 1.00× | 1.00× |

`C_T(3)` is unchanged by construction, because the `d = 2` verify was already in the matvec
band. `C_T(6)`/`C_T(7)` are unchanged by policy, and their agreement is the control that the
run did not drift between the two measurements. Round cost (verify + `d` draft steps at
7.8 ms, §0.4): `d = 3` 194.8 → **133.6 ms (1.46×)**, `d = 4` 204.1 → **169.2 ms (1.21×)**, at
unchanged acceptance. This is the same computation §0.6 used for `d = 2`, not a measured e2e
rate.

**Identity and gates.** `single_grid_y_q4k_is_bitwise_with_the_shipped_path` gets *stronger*
from this change. At `nt = 5` production now takes the matvec arm, so the case that used to
be compared only against the GEMM (tolerance-class by design) is now required to be bitwise
against the shipped path: 16/16 **BITWISE**. The `nt = 8` rows still print the GEMM as the
tolerance-class reference. `production_small_batch_is_bitwise_with_the_forced_multi` stays
green over its whole band, and three device-free policy tests now pin both floors and both
arms (`the_gemm_boundary_is_the_measured_crossover`,
`the_single_grid_arm_keeps_the_band_two_rows_longer`, `the_boundary_is_monotone_in_nt`).

**Side effect on small-batch prefill.** `bench -p 4 -n 128 -r 3` on the 7B q4_K_M:
`pp4` 41.97 → **70.45 ± 0.15 t/s (1.68×)**, `pp8` 74.14 → 83.35 ± 0.09, `tg128` 47.48 →
49.62 ± 0.12 (decode never enters the branch). `pp4` moves *because* it is in the band: a
4-token prompt over wide `od`s is exactly the arm that changed, and the per-shape table above
predicts 1.5-2.2× on the matmul itself. `pp8` keeps the GEMM (floor 6), so its 12 % is
ambient; this run was on a quiet box, §0.6's record on a loaded one. The 0.5B q4_K_M is split
by shape: its `ffn` `od` 4864 is affected, while `attn_qkv`/`o` at 896-1152 are below
`GEMM_MIN_OD`. It lands `pp4` 491.8 → 494.53 ± 4.28, `pp8` 772.1 → 799.30 ± 5.56. The wide
`ffn` row is one of a dozen in a 0.5B layer, so no regression is the expected and measured
outcome.

**Identity.** The 4-prompt `scripts/identity_battery.sh` (7B q4_K_M target, 0.5B q4_K_M
draft, adaptive, so the verify reaches `nt = 4..7`) is **4/4 identical, 0 diverged**. A note
for whoever re-runs it on macOS: the script calls `timeout`, which macOS does not ship, and a
missing `timeout` makes every run produce empty output that the battery then reports as
"EMPTY OUTPUT". A `timeout` shim on `PATH` is required, not optional.

**What remains.** The same dispatch for the six `_multi` arms is still open, and each needs
its own A/B: `_multi` is a different cost curve, and the `nt = 4` column of the table above is
within 1.02-1.24× of the GEMM there rather than 1.5-2.2×, so it cannot be assumed. Unchanged:
`C_T(3)` still sits ≈4 ms above its 80 ms bar in this run (`84.20`; §0.6's landed run
measured 86.53), and acceptance (llama 76.9 % vs our 70.4 %) is not a kernel property.

### §0.8 The 64-element K staging for the K-quant GEMM was measured out (2026-10-23, #658)

**The proposal.** [#658](https://github.com/yusiwen/minfer/issues/658) priced a re-schedule of
the Q4_K prefill GEMM (`kernel_q4_k_mm_f32`, `src/metal/kernels/mul_mm_kq.metal`). It would
stage **two** K chunks per compute phase (`sa` 64×64 halfs = 8 KiB, `sb` 32×64 halfs = 4 KiB,
12 KiB total), run `ik` as 8 steps of `NK/8`, leave the per-`ik` barrier layout alone, and
raise `gemm_dispatch`'s threadgroup-memory request from 8 KiB to 12 KiB. The issue's own table
measured that variant at **0.922-0.944×** (5-8 % faster) on the three ffn-sized shapes, bitwise
identical to the shipped kernel.

**What was built, and what it measured.** The change was implemented exactly as priced, in
place. The two K-quant kernels ask for 12 KiB through a new
`gemm_dispatch(…, tg_mem: u64)` parameter, while the other seven GEMM types keep 8 KiB (their
occupancy is not this change's to spend). Two staging forms were tried: the literal "stage two
chunks" (two live `float4x4` dequant temporaries) and a single-register sequential form. Q4_K,
`macbookpro (macOS 27.0.1, Apple M4
Pro)`, 2026-10-23, load average 1.4-5, `n = 50` dispatches per timed command buffer, every variant
pre-warmed, min of 3 interleaved rounds:

| shape | nt | `NK = 64` | `NK = 32` (shipped) | ratio |
|---|---|---|---|---|
| 3584×3584 | 32 | 0.2225 ms | 0.2252 | 0.988 |
| 3584×3584 | 5 | 0.2204 | 0.2236 | 0.986 |
| 3584×3584 | 495 | 2.1080 | 2.1169 | 0.996 |
| 18944×3584 | 32 | 0.7770 | 0.7791 | 0.997 |
| 18944×3584 | 5 | 0.7666 | 0.7717 | 0.993 |
| 18944×3584 | 495 | 10.9241 | 10.9891 | 0.994 |
| 5120×13824 | 32 | 0.8690 | 0.8847 | 0.982 |
| 5120×13824 | 5 | 0.8595 | 0.8769 | 0.980 |
| 5120×13824 | 495 | 11.7997 | 11.6835 | **1.010** |

**-1.4 % to +1.0 %, with one shape slower.** Both clauses of the issue's acceptance ("≥ 3 %
better", "no shape worse") fail, so there is nothing to land and the change was dropped whole.
A model-level ≥ 3 % cannot exist when the per-matmul effect is ≈ 1 %: `pp30`/`pp495` are 76-88 %
GEMM by §0.5's decomposition, so 1 % on the matmul is ≈ 0.8 % on prefill at best.

**Why the issue's 5-8 % was never available.** The kernel pays, per **32** elements of K, two
`threadgroup_barrier`s plus 4 `ik` steps × 3 `simdgroup_barrier`s = **14 barriers**. `NK = 64`
removes only the two *staging* barriers per 64 K (4 → 2), so the count per 32 K goes 14 → **13 —
a 7 % cut in *barrier count*, and that class is the 12 `ik` barriers this change explicitly does
not touch**. The `ik`-barrier change was already banked: rows **29-30** of the `✅ Done` table
(2026-08-19, commits `f3a499d` and `0e756f3`) landed `#pragma unroll` plus the `mem_none` ik
barrier for **~5.8 % + ~1.2 %** of 0.5B prefill, which is the "~7-9 % on top" the §1.1 note
records and the same 5-8 % band #658's headline quotes. So the issue double-counted a lever
that has been in the tree for two months. What a 64-element stage can still find is the sliver
above that, and the sliver is ≈ 1 % with a sign that flips by shape.

**Two findings worth keeping, for whoever revisits this.**

1. **The literal form is a register-pressure trap, not an occupancy one.** Staging two chunks the
   obvious way keeps two `float4x4` dequant temporaries live (32 registers) on top of `mc[8]`'s 64,
   and measures **1.28-1.34× slower** than the shipped kernel. Sequential single-register staging
   (`dequant → barrier → write → dequant the next chunk into the same registers → write`) brings it
   back to 0.98-1.01. Any future attempt must start from the single-temp form.
2. **12 KiB of threadgroup memory is free on this chip.** The occupancy control — the shipped
   `NK = 32` body dispatched with a 12288 B request — measures 0.989-1.008× at `nt = 32, 5, 495`.
   The blanket-raise risk is real in principle and nil here, but the per-kernel parameter is still
   the right shape and costs nothing.

**Correctness.** Both forms are **bitwise identical** to the pre-change kernel (3 shapes × `nt =
32, 5`, `f32::to_bits`, every element, 6/6), checked against the old body kept temporarily under
a second name, which was scaffolding and is gone with the branch. The two properties that make a
re-schedule safe are worth re-deriving in any future attempt: rows must not depend on the M-tile
padding (the `nt = 32` direct store and the `nt = 5` `temp_str` path must agree bitwise), and the
GEMM must stay within its established tolerance of the matvec arm.

**Model level: not measurable on this box.** It is the user's active desktop (four browser
renderers, an agent, a firewall, Spotlight earlier), and 7B `pp495` swung 242 → 398 t/s within
one session at ±25 t/s. No whole-model claim is therefore possible, and the per-matmul table
above is the result. The one clean order-balanced run (load 1.4, ±0.5 t/s) compared 397.6 t/s
shipped against 320.2 for the two-temporary variant, a consistency check on the 1.30×
per-matmul penalty, not a result for the final form.

**Consequence: no code change.** The K-quant GEMM keeps `NK = 32` and its 8 KiB scratch, so
`docs/METAL-BACKEND-DESIGN.md`'s "MatMul tiers" and the walkthrough's identical 8 KiB sentence
need no edit. The K-quant pair still stages 6 KiB (4 KiB `sa` + 2 KiB `sb`) inside an 8 KiB
block that `bc_out` reuses. Q6_K was not attempted: identical structure, identical ceiling, and
the premise is already refuted on its twin. The question §0.5 left open, the `mma` loop at
**3.30 TMAC/s ≈ 40 %** of the half-precision peak, is untouched by this and is a geometry
question, not a staging one. This record removes staging from that lever's list for good.

### §0.9 The phase ledger against llama.cpp, and what the verify is made of (2026-10-23, #667)

The speculative campaign optimised one path for two days without a phase-level comparison, so
"1.17× against llama's 1.19×" hid which *step* carried the residual. This section is that
comparison, plus the per-op attribution that the four kernel attempts in
[#667](https://github.com/yusiwen/minfer/issues/667) needed and did not have.

**The ledger** (`macbookpro`, macOS 27.0.1, Apple M4 Pro, 48 GiB; 14B q4_K_M target + 0.5B q4_K_M
draft; same prompt, greedy, seed 1; llama.cpp `c479922ac` from `~/git/reading/llama.cpp`):

| step | minfer | llama.cpp | ratio |
|---|---|---|---|
| decode `tg128`, 14B | 25.52 t/s = 39.2 ms | 25.68 t/s = 38.9 ms | **0.99 — parity** |
| draft step `tg128`, 0.5B | 274.4 t/s = 3.64 ms | 300.0 t/s = 3.33 ms | 0.91 |
| verify `nt = 3` (`n_out = 3`) | 92.9 ms | ≈71.6 ms | 0.77 |
| prefill `pp30` | 132.0 t/s | 186.5 t/s | 0.71 |
| prefill `pp495` | 157.2 t/s | 228.2 t/s | 0.69 |
| spec round, `d = 2` | 103.2 ms | 78.3 ms | 0.76 |
| e2e spec `d = 2` | 23.0 t/s | 32.4 t/s | 0.71 |
| acceptance | 70.4 % | 76.9 % | — |

The verify's own split (`MINFER_SPEC_DEBUG=1`, 27 rounds): **verify 92.91 ms (90 %)**, draft
7.99, full-accept KV repair 1.95, accept + sampling **0.38**. The sampler is not a factor, and
`draft` is already at 0.91; the round *is* the verify.

**What the verify is made of.** `bench -p 3 -n 0` is not a verify proxy (it runs at KV depth 3), so
the attribution came from a per-node device-side profile: `MINFER_METAL_SYNC_OPS=1` submits each node
on its own, which turns `MINFER_OP_PROFILE`'s host-encode rows into device time. A trivial op,
such as RMSNorm, Add, RoPE (rotary position embedding) or SwiGLU, costs **0.14 ms** per call in
that mode, i.e. the submit+wait floor; the per-call averages below have it subtracted:

| op | nt = 1 | nt = 3 | growth |
|---|---|---|---|
| `MatMul` (÷ ~290 calls/forward) | **0.12 ms/call** | **0.24 ms/call** | **2.0×** |
| `Attn` (÷ ~48) | 0.035 | 0.21 | 6× |
| everything else | ≤ 0.005 | ≤ 0.005 | flat |

So the verify is **≈78 % matmul, ≈11 % attention** at depth 3 (attention's share grows with
depth), and the matmul's per-call cost *doubles* from one row to three. That is the band's
per-row weight re-streaming, and it is the item every attempt below targeted.

**Five attempts, all measured out** (each with its own record in #667):

1. **Grid axis order** — tokens on the fast axis, so threadgroups sharing a row tile's weights run
   adjacent: **within noise** (≤ 0.6 % at `nt = 2..8`), bitwise under the latch.
2. **Wider row tile** (`NR0 2 → 4`, 8 rows per threadgroup): decode **−9 %**, band no better.
3. **`_multi` with half the accumulators** (`MAXT 4 → 2`): its marginal improves 1.68 → 1.29 passes
   per row and remains **2× behind** the shipped arm.
4. **llama's `mul_mv_ext` shape**, ported faithfully (r1 tokens per threadgroup, `float4x4` chunks,
   min term folded into the dequant): **16-30 % slower** everywhere, 23.0 → 19.4 t/s end to end.
5. **Classic attention at small `nt`**: 10 % worse on `C_T(3)` at depth 512 and ~20 % end to end.
   The shallow-depth numbers that suggested it were a `bench -p N` artifact.

Two by-products are worth keeping. llama's `ne11 = 3` path is **plain `mul_mv`** (its ext covers
`4..8`), i.e. the same algorithm we run, so this is not a tier we failed to find. The band's
arithmetic also does **not** change a sampled token: with the band on the GEMM (a perturbation
~100× larger than a re-ordered accumulation), the identity battery stayed **4/4** and the
recorded spec run kept its exact 70.4 % / 2.37 tokens/round.

**The attribution, stated as such.** The verify trails llama by ~1.26-1.30×. It is 78 % matmul,
and the matmul is at 1.33× per call at `nt = 3`. Four structural alternatives to that matmul
were built and measured; none won, and the one that matches llama's own kernel lost by more.

That lands in the residual class §3.6 already established for the **prefill** GEMM, and it is the
same class, not a neighbouring one. §3.6 measured the `mma` geometry itself (a grid-shape probe
spanning 3.5-5.4 TF) alongside concurrency, fusion, small kernels, dequant type, the ik-loop
barrier and sb-staging vectorization. **None of them explained the 1.33×**, which §3.6
attributed to compiler-level scheduling below static visibility. So the geometry is *not* an
untried lever; it is a tested one. The only hardware path past this ceiling is the tensor API,
which llama itself disables on this part (§3.6, `PARAMETER_AUDIT` A). Both rows of this ledger
therefore end in the same place: **measured, and not addressable by any structure or knob either
engine exposes today**.

**Methodology, now mandatory for this document.** The box is an active desktop: the same `C_T(3)`
read 84.2 ms in the morning and 90-96 ms in the evening, and a stray background benchmark moves
it 10 %. Every A/B below this line must be **interleaved** (back-to-back pairs, compare ratios,
never absolute ms across runs) and must record the **load average** it ran at.

### §0.10 The drafter's rule was inverted, and a perfect drafter still loses a third (2026-11-02, #651)

§0.9 closed with "measured, and not addressable by any structure or knob either engine exposes
today". That verdict was about the *kernel*. This increment is about the *round's rule*, and it
found a defect that the four kernel attempts were all circling without touching: minfer's
drafter and its verifier were not applying the same function.

**The two instruments reconciled first.** The ledger in §0.9 puts `decode tg128` (25.52 t/s) and
the spec run's sequential baseline (19.5 t/s) in one table; the first audit read that as a 24 %
baseline defect. Re-measured on one sitting (load average recorded per arm, 3.2-5.2 for the CLI
arms), it is not one:

| probe (14B q4_K_M, `macbookpro`) | value |
|---|---|
| `bench tg128` (p512, n_ctx 656) | 20.89 t/s = 47.9 ms |
| `bench tg64` (p50, n_ctx 130), 4 runs | 21.68 / 21.25 / 21.40 / 20.93 t/s = 47.2 ms |
| CLI `-n 192` (n_ctx 4096) | 19.3 / 19.1 t/s = 51.2 / 51.9 ms forward |
| CLI `-n 256` | 18.9 t/s = 52.5 ms |
| CLI `-n 64`, 5 runs | 15.7 / 16.7 / 16.8 / 18.6 / 19.2 t/s (51.5-63.0 ms forward) |
| CLI `-n 64 --n-ctx 128` | 17.7 t/s = 56.2 ms |
| `MINFER_TIMING` split | sample **0.4-0.5 ms/tok (0.8 %)**, forward 99.2 % |

So `n_ctx` is not a confound (128 and 4096 trade places), there is no hidden host cost (the
sampler is 0.8 % of the token), and the CLI sits **8 %** under `bench` once the run is long
enough, not 24 %. A 64-token CLI run is simply noisier (its own spread is ±8 %); its steady rate
is 19.2 t/s. The record's two rows came from different sessions on a box whose *llama* baseline
also read 13 % lower today (22.0 t/s against the record's 25.3), i.e. ambient drift, not an
engine defect.

**The control that found the defect: one model as both draft and target.** The proposals then
come from the same weights on the same row, so *every* proposal should survive; any rejection
is the harness losing a row it cannot blame on the drafter. 64 tokens, raw 21-token prompt,
greedy:

| acceptance, one model on both sides | `d = 1` | `d = 2` | `d = 3` |
|---|---|---|---|
| `--repeat-penalty 1.0` (the filter is a no-op) | 85.3 % | **93.2 %** | 71.7 % |
| `--repeat-penalty 1.1` (default), **raw argmax** (the shipped rule) | — | **51.6 %** | — |
| `--repeat-penalty 1.1` (default), **filtered argmax** (this change) | 70.3 % | **58.6 %** | 50.7 % |

Two findings, and only the second is large.

1. **The rule was inverted.** The drafter took a raw argmax, while the target's greedy pick is
   the argmax of the *filtered* row (`logit bias → penalties → DRY`, `repeat_penalty` 1.1 by
   default over 64 tokens). The code comment argued the opposite ("a penalized proposal would
   only fail to match"). It is fixed by `spec::draft_proposal` +
   `sampler::apply_deterministic_filters` (one prefix, two callers, the lazy window extended per
   proposal), worth **+7 points** at `d = 2`.
2. **A perfect drafter still loses 7-29 %** (the `1.0` row is not 100 %). With identical weights
   on both sides, the proposals disagree with the verify rows because the verify's per-row logits
   are *not bitwise equal* to decode's. They are the tolerance class ADR-0010 already names
   (~0.01-0.05 logits, the batched prefill attention against the decode one). `repeat_penalty`
   then **amplifies** it: dividing a positive logit by 1.1 is a 10 % relative demotion, which
   reorders a top-k whose neighbours sit tenths apart, turning a 0.05-logit difference into
   30-49 points.

**What the fix buys on the real pair, stated as measured** (14B q4_K_M + 0.5B q4_K_M, same prompt):

| arm | before | after |
|---|---|---|
| templated `n = 64` | 76.0 % / 2.56 tok/round / 21.0 t/s | 76.0 % / 2.56 / 21.1 |
| templated `n = 192` | 58.5 % / 2.18 / 18.4 | 58.5 % / 2.18 / 17.8 |
| raw prompt `n = 64` | 48.4 % / 2.00 / 16.9 | 48.4 % / 2.00 / 16.9 |
| raw prompt `n = 192` | 39.3 % / 1.79 / 15.2 | **41.8 %** / 1.85 / 12.2 |

i.e. **nothing at 64 tokens** (a production pair's proposals rarely cross the penalty boundary
the way the self-control's do), and +2.5 points on the long raw arm. The fix's value here is
that the rule is now right, not that the number moved. Identity: `scripts/identity_battery.sh`
(7B q4_K_M + 0.5B, adaptive, `n = 200`) stays **4/4 identical**.

**The yield arithmetic, which is now the whole ticket.** A `d = 2` round costs **118-122 ms**
(phase split: verify 105.5-108.0 = 89-90 %, draft 9.0-10.3, full-accept repair 2.1-3.2, accept
1.0-1.35) and emits 2.18-2.56 tokens, against a **51.6 ms** sequential step. Break-even is
therefore `118.1 / 51.6 = ` **2.29 tokens per round**, which minfer clears only while acceptance
holds above ~70 % (2.56 at 64 tokens, 2.18 over 192). llama.cpp on the same box and models:
28.05 / 28.55 t/s against a 22.0 t/s sequential rate, at 76.9 % → 73.9 % acceptance and
2.54 → 2.48 tokens/round. Its break-even is `≈87 / 45.3 = ` **1.92**, and it clears it while
staying flat.

**What is left, priced.** Not the kernel (four structures and ten attempts are measured out,
§0.5-§0.9), and not the proposal rule (this increment). Two items remain, in order:

1. **Make the verify's per-row logits bitwise-equal to decode's** — the `85-93 %` ceiling above.
   It is the batched prefill attention against the decode one, so it is a kernel increment with a
   **name and a number** this time, and it is the only thing that raises the ceiling under a
   penalty.
2. **Decide what `repeat_penalty`'s default is worth.** At 1.1 it costs 25-35 points of spec
   acceptance on a perfect drafter (93.2 % → 58.6 %); at 1.0 spec acceptance is near its ceiling but
   the generated text repeats more (measured earlier: the 1.0 arm's *pair* acceptance fell, 76.0 % →
   62.5 %, because the text degenerates). That is a product trade-off, not a round bug, and it
   should be decided on text quality, not on this number.

**Methodology notes.** Box `macbookpro` (macOS 27.0.1, Apple M4 Pro, 48 GiB), an active desktop:
load averages 2.7-11.7 across these arms (a CleanMyMac scan pushed one window to 19, and those
readings were discarded), `WindowServer` at 47-74 %. Every arm was run in one sitting,
interleaved, and compared as a ratio. The absolute ms are **not** comparable to §0.6-§0.9
(llama's own sequential rate reads 13 % lower today).

### ✅ Done

<!-- doc-hashes: history -->

| # | Item | Measured effect | Commit (pre-rewrite) |
|---|---|---|---|
| 1 | Metal backend foundation + 4 correctness fixes (RoPE freq_scale / output_b / softmax max / stack array) | Qwen2-0.5B 130→334 t/s | `2473981` / `26f0e4d` (early; TODO-trace) |
| 2 | Q5_K formula (unsigned) + qh index fix | Q5_K_M CPU/GPU output correct | pre-`3f23560` (TODO-trace) |
| 3 | Q5_1 / Q5_K Metal matmul kernels | Q5_K_M fully GPU | `26f0e4d` / later (TODO-trace) |
| 4 | Q4_0 → f32 activations (aligned with llama Metal, removed Q8_0 quantize) | decode +5-10 % | `ba51f68` |
| 5 | GQA attention `simd_max` divergence fix (partial tiles) | long prefill output correct | `28d4ba2` |
| 6 | GPU-hang safety hardening (bounded wait + dispatch trace + barrier guards) | deadlock → error-exit | `bff73db` |
| 7 | Metal cb/encoder autorelease retain fix | bg-thread cb no longer asserts | `b1256d5` |
| 8 | Fused QKV + FFN gate/up matmuls (decode, nt==1) | decode ~5 % (24 % was a GPU-state artifact, corrected in `26b145b`) | `6f0c847` |
| 9 | KV-parallel split attention (decode, 2-pass) | 200-token 1.56→1.06 s (~32 %) | `b3d4c7a` |
| 10 | Attention float4 acc + adaptive chunks + KV geometric growth | extra ~15 % + long-context fix | `66f4290` |
| 11 | simdgroup GEMM: non-Q4_0 quants (Q8_0/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K) | K_M prefill 300→650 t/s | `c9f865c` / `2c03bd1` |
| 12 | Q4_1 simdgroup GEMM | every quant has a GEMM | `5b914f0` |
| 13 | f16 split attention (`MINFER_CACHE_TYPE=f16`) | f16 decode 1.60→0.95 s | `387d612` |
| 14 | float4 elementwise + parallel RoPE (P6/P7) | 200-token ~0.88→~0.80 s | `ddd3eb0` |
| 15 | CPU sampler speedup (top_k O(n) / top_p sorts only survivors) | sampling ~12.6-14.8→~5.5-6.5 ms/token (2×) | `192378d` |
| 16 | 256-thread RMSNorm + per-kernel profile + KV-growth fixes (chunk cap 32→16, drop sync_kv_to_cpu) | ~3 % decode + long-context ~0.25 ms/token | `a7f21e4` |
| 17 | Parallel prefill attention (3-pass, barrier-free) | pp430 212→144 ms (~32 %); 7B 944→832 ms | `b2c97fd` |
| 18 | `Generated:` pure-decode caliber + dual-caliber bench.sh | measurement credibility fix | `dc66d0d` |
| 19 | Q4_K AVX2 test-reference fix (implementation was already correct) | 29 bin tests green | `266ffb7` |
| 20 | Split-GGUF (7B multi-part) support | 7B loads and runs | `cbba68c` / `34eaf10` |
| 21 | Same-model, same-parameter A/B benchmark doc | gap baseline established | `09d27ae` |
| 22 | **Flash attention port** (llama `kernel_flash_attn_ext_vec`, NSG=1 fixed DK=DV=64) | decode GPU 0.25-1.0 ms/token faster; wall ~10 % (0.5B, byte-identical) | `2e0c8b3` |
| 23 | **Prefill gap root-cause** (2026-08-14): GEMM is NOT the prefill lever | see to-do #4 status | — |
| 24 | **Prefill flash attention port** (llama `kernel_flash_attn_ext_blk`, legacy simdgroup-matrix, NSG=4 fixed DK=DV=64) | prefill GPU ~110→~93 ms (~16 %); f32+f16 byte-identical to classic | `5974eb1` |
| 25 | **hd=128 (7B) prefill flash port** (2026-08-15, §3.4 done) | 7B pp310 prefill GPU 1042→**~949 ms (~9 %)**, f32/f16 byte-identical, fixes 7B f16-cache garbage | §3.4 |
| 26 | **hd=128 (7B) decode flash port** (2026-08-17, §3.3 extend) | 7B decode steady GPU ~51.1 ms vs split ~51.6 ms (pp205), f32+f16+split byte-identical | §3.3 |
| 27 | **q4_K decode matmul layout port (7B)** (2026-08-17, to-do #7, §3.3) | 7B q4_K dims 70→265 GB/s (attn_q), 18→146 (attn_k), 74→243 GB/s (ffn_g/u); **7B decode steady GPU ~51 → ~19.3 ms/token (~2.6×, now ≈ llama's 50.5 t/s)**; 7B/0.5B byte-identical | to-do #7 |
| 28 | **GEMM partial-tile race + missing Metal `memoryBarrier`** (2026-08-19, §3.6): (a) all 8 simdgroup mm kernels lacked the `threadgroup_barrier` BEFORE the partial-tile `temp_str` stores — `temp_str` overlaps sa/sb, so a fast simdgroup overwrites sa/sb while a slow one still reads them → intermittently corrupted last-2-token logits (partial x-tile only); (b) the single prefill encoder had NO `memoryBarrier` between dispatches → RMSNorm write raced QKV read of the reused `bn` buffer (last-2 token slots, huge stale values) | 1.5B/7B first-token nondeterminism (~10-30 % wrong tokens, dump-localized) → **24/24 deterministic, output matches CPU byte-for-byte** | `7253a3b` |
| 29 | **mm-kernel hot-loop `#pragma unroll`** (2026-08-19, §3.4): llama `FOR_UNROLL`s the staging/ik/load/mac loops; minfer's 8 mm kernels had none → added the 6 unroll points (llama-parity set) | 7B pp495 **1438.8 → 1355.6 ms (~5.8 %)**, 0.5B ~6.9 %, 1.5B ~2.4 %; byte-identical + 24/24 determinism | `f3a499d` |
| 30 | **ik-loop `threadgroup_barrier` → `simdgroup_barrier(mem_none)`** (2026-08-19, §3.4 follow-up): .air diff showed the pre-unroll corruption was a rolled-loop compiler artifact, not a memory need; with the unroll in place llama's exact barrier form is now safe | 7B pp495 min **1387.4 → 1370.6 ms (~1.2 %)**; byte-identical (1.5B×24 / 7B×8 / 0.5B×3); removes the last structural mm-kernel difference vs llama | `0e756f3` |
| 31 | **Phase-0 7B prefill decomposition (2026-08-20, §3.6)**: exact 7B MUL_MAT graph mapped (197 GEMMs, 7.000 TFLOP, wk/down/output = q6_K on the q4_k_m; CORRECTS the earlier "all q4_K except ffn_down=q6_K" assumption); llama GPU-busy measured by host timestamps (CB1 83 ms + CB0 964 ms ≈ 1043 ms @ pp495 = 6.71 TF clean window); every remaining factor refuted via an exact-shape replay harness (kernels A/B in-batch 6.21 vs 6.26 TF, grid/smem/buffer-mode/pooling/barriers free, interleave + 2-CB split hurt, weight data no effect, concurrent dispatch no benefit with the per-dispatch barrier) | exact-shape replay (minfer kernel, real 7B shapes, one CB) = **~1126 ms = 6.20 TF**, converging with llama under comparable system load; engine GEMM-only ~1240 ms (residual ~90-115 ms engine-vs-replay, unattributable); gap vs llama stays ~1.25× (consistent with §3.4) | `bd89eab` |
| 32 | **lm_head / final-norm output-rows-only (2026-08-21, §3.7)**: llama computes the final norm + last-layer FFN + lm_head on **n_outputs rows only** (`ggml_get_rows(cur, inp_out_ids)` at qwen2.cpp:106-108; graph dump shows output GEMM `out=[152064 1]` and last-layer gate/down `[.. 1]`); minfer computed `[152064×495]`. **§3.6's "7.000 TFLOP" was WRONG** (assumed output N=495; correct llama total ≈ 6.26 TFLOP — the kernel-level "gap" was mostly this over-count). Fix: `forward()`/`output_norm_gpu`/CUDA all take `n_out`; final rms_norm + lm_head run on the tail n_out rows (n_out=1), logits buffer/download shrink 301 MB → 608 KB | 7B pp495 GPU **~1354 → ~1255 ms** (stable; pre-change noisy 1354-2754), **download ~150 ms → ~0.1 ms** (wall −~150 ms); 0.5B GPU output byte-identical pre/post; 1.5B/7B greedy generation correct | `43989da` |
| 33 | **GPU Q4_K embedding (get_rows) (2026-08-21)**: minfer's `kernel_get_rows_q4_0` was Q4_0-only, so the 7B/1.5B (Q4_K `token_embd.weight`) fell back to CPU scalar dequant + 7 MB `upload_hidden` per prefill (O(nt) wall: ~5-15 ms @ 495 tok, ~100-200 ms @ 8K). Added `kernel_get_rows_q4_k` (reuses the validated `dequant_q4_k_16`, llama `kernel_get_rows_q`-equivalent) + pipeline + type routing in `embed_tokens_gpu` | 7B/1.5B embedding now on GPU; greedy output **byte-identical** pre/post (same seed); `get_rows_q4_k_isolation` test bit-exact vs CPU; no prefill GPU regression | uncommitted |
| 34 | **Last-layer FFN output-rows-only (2026-08-21, §3.7 follow-up)**: llama reduces `cur` + `inpSA` to **n_out rows BEFORE the last layer's FFN** (`ggml_get_rows(cur, inp_out_ids)` + `get_rows(inpSA, inp_out_ids)` at qwen2.cpp:106-108) — the last layer's ffn_norm, gate/up/down, swiglu and BOTH residuals run on 1 row. minfer ran layer-27's entire FFN on all nt. Fix: `layer_gpu` now takes `n_out`/`is_last`; the wo matmul stays on all nt (llama `build_attn` precedes the reduction), then the wo-residual, ffn_norm (byte-offset read of the hidden tail), gate/up/down (dispatched with nt=n_out via the new `x_off` matmul param), swiglu and the final residual all run on the tail n_out rows (`add_f32_off`); CPU path mirrors. minfer's total graph work drops 6.46 → ≈6.26 TFLOP — **now exactly llama's total** | 7B pp499 GPU **~1278 → ~1234 ms (~44 ms, ~3.4 %)** — the doc's ~40 ms estimate confirmed; byte-identical (7B/0.5B GPU greedy + 0.5B CPU fallback, same seeds); decode unchanged (nt==1 path untouched); 33/34 bin tests green (1 pre-existing env-dependent failure: `attn_parallel_realdata_correctness` needs `/tmp/dp3` dumps) | `b6ecbd3` |
| 35 | **Precompiled metallib (2026-08-21, §4.2 to-do #1)**: build.rs compiles `src/metal/kernels/` → embedded `.metallib` (`xcrun metal -O3` + `metallib`, llama's exact flags; clang module cache redirected via `-fmodules-cache-path` since the default cache dir is unwritable under the build sandbox) → loaded with `newLibraryWithData`; empty-marker fallback to `newLibraryWithSource` when the toolchain is absent. Numerics verified **byte-identical** to the runtime source compile (7B @615/499 + 0.5B greedy, all 4 isolation suites, 33/34 bin tests) — a first apparent divergence was an A/B reference prompt-mixup, not a compiler difference; `-O0` metallib lacks `kernel_q4_1_f32_matmul` (falls back to CPU), so `-O3` only. Runtime hook `MINFER_METALLIB_FILE=<path>` loads an external metallib without rebuilds | 0.5B process wall **~1.32 → ~1.09 s** (warm driver cache; the first-ever run benefits most — no per-process compile), prefill/decode perf unchanged (equal within noise); shader errors now caught at build time | `d09b8db` |
| 36 | **GGUF mmap + zero-copy weights (2026-08-21, §4.2 to-do #2)**: `std::fs::read` (4.4 GB) + per-tensor `extend_from_slice` copy + GPU `new_buffer`+memcpy were THREE full-weight copies (~8.8 GB RAM + 4.4 GB GPU). Now: each part is `mmap`'d (MAP_PRIVATE, zero-dep raw `mmap`/`munmap` FFI; leaked for the process in this record — [#745](https://github.com/yusiwen/minfer/issues/745) made the part own the mapping, see [ADR-0076](adr/0076-a-tensor-s-bytes-are-a-mapping-handle-plus-a-range.md), and the model registration releases with the model, buffers before mappings — [ADR-0077](adr/0077-a-metal-registration-is-released-with-its-model.md)) and `Tensor.data` is a `TensorData::Mapped` range of it (zero per-tensor copy; the `output = tok_embd.clone()` weight-tying fallback is now a shallow clone too); the Metal backend wraps each part with ONE page-aligned `newBufferWithBytesNoCopy` (`register_part`) and registers weights as **(buffer, byte offset)** into it — llama's exact design (`ggml_metal_buffer_map` page-aligns; `newBufferWithBytesNoCopy` requires a page-aligned base — per-weight NoCopy at 32-aligned bases was tried first and reads SHIFTED data on the GPU, hence the offset design). `MINFER_WEIGHT_COPY=1` forces the old copy path for A/B | 7B load+prefill wall **~4.3 → ~2.7 s** (warm; first-run 7.2 → 3.3 s); peak RSS **20.9 → 4.7 GB (~4.4×)** — the weights are file-backed pages shared with CPU/GPU; 7B/0.5B greedy byte-identical + CPU fallback identical; prefill/decode perf unchanged (equal within noise); 34/35 bin tests green (1 pre-existing env-dependent) | `d51e8b8` |
| 37 | **f16 KV auto-default (2026-08-21)**: `set_kv_cache_type(n_layers, n_kv_embd)` at model load auto-selects the GPU KV element type — **f16 for the 7B class** (n_layers×n_kv_embd ≥ 8192: KV bandwidth-bound decode), f32 for small models; `MINFER_CACHE_TYPE=f16/f32` overrides. llama always defaults F16 (`llama-context.cpp:3539`); minfer had kept f32 default because 0.5B f16 measured ~3% slower (§0 decided-not #8) — the auto rule applies f16 exactly where it wins and keeps the 0.5B class on f32 | 7B @2K ctx steady decode **f16 ≈ 20.15 ms vs f32 21.13 ms/token (~1 ms, ~5 %)**; 7B greedy byte-identical across auto/f32/f16 (16 tokens); 0.5B untouched (auto→f32); 34/35 bin tests green | this commit  `9099f79` |
| 38 | **GPU get_rows for the remaining embedding types (2026-08-21)**: llama's `kernel_get_rows_q` covers every quant; minfer had Q4_0+Q4_K only (#33), so the 0.5B Q5_0/Q5_1/Q8_0/Q6_K-embedding models (q4_k_m embd=Q5_0, q5_k_m embd=Q5_1, q5_0/q8_0/q6_k models) fell back to CPU scalar dequant + `upload_hidden` per prefill. Added MSL templates `kernel_get_rows_q32` (Q4_1/Q5_0/Q5_1/Q8_0, one thread per 32-elem block, reuses the validated `dequant_*_16` helpers) + `kernel_get_rows_q256` (Q6_K/Q5_K, one thread per 16-elem group, same structure as the Q4_K kernel) + pipeline routing/guards (ne%32 / ne%256) in `embed_tokens_gpu` | `tests/gemm_isolation.rs::get_rows_multi_type_isolation` — all 6 new kernels **bit-exact vs CPU** (rel 0); end-to-end q5_0/q5_k_m/q8_0 GPU == CPU greedy (same seed); 0.5B q4_k_m (embd Q5_0) now embeds on GPU (was CPU fallback); 1.5B Q4_K / 7B Q4_K unchanged; 34/35 bin tests green. **Note**: the 0.5B q6_k model shows a PRE-EXISTING GPU-vs-CPU greedy divergence (reproduced on the pre-#38 binary — not from this change; its 896-dim Q6_K embd is ne%256≠0 → CPU fallback) — flagged for later investigation | this commit |
| 39 | **GPU warm-up read + merged embed (2026-08-21)**: (a) the mmap loader (#36) REGRESSED cold-start prefill — the FIRST GPU access to file-backed (mmap) pages costs ~44 ms of one-time page/TLB setup per process (0.5B pp1 wall 20 → 56 ms vs the copy path; a CPU-side madvise/touch does NOT fix it — the cost is the GPU's own access). Fix: `register_part` now dispatches a dummy `kernel_warmup_read` over the whole part buffer at model load (outside the CLI's Total timing; llama-bench numbers are equally warm). (b) the embed is now dispatched into the MAIN command buffer (llama builds `ggml_get_rows` into the main graph — one submit instead of two). | 0.5B pp1 wall **56 → 14 ms**, pp31 prefill **~430 → ~950 t/s** (llama 2686, gap 6× → 2.4×); 7B pp31 **~190 → ~247 t/s** (llama 328, gap 1.7× → 1.3×), pp499 GPU 1215 → **1142 ms (~6 %)**, first-decode −~50 ms; cost: +~0.2 s 7B load (the read is amortized into load), 0.5B/7B outputs byte-identical, 34/35 bin tests green | this commit |
| 40 | **Small-batch prefill matmul threshold (2026-08-21)**: minfer dispatched the simdgroup GEMMs only for nt ≥ 16 (chosen on the 0.5B in P0); nt∈[9,15] fell to the `_multi` kernels which serialize t INSIDE the threadgroup — measured **7B pp12: 16.6 t/s vs llama 130 (~7.8×)**, 0.5B pp12 ~3.9×. Fix: adaptive rule `nt ≥ 2 && (od ≥ 2048 || nt ≥ 9)` — GEMM for all nt ≥ 9 (llama `ne11_mm_min=8` → MM for ne11>8) AND for nt∈[2,8] with large od (7B class: od≥3584 — GEMM ≈ llama's `kernel_mul_mv_ext` there, measured pp4 7B 34 vs llama 61); small-od 0.5B matmuls keep the multi at [2,8] (measured better). The nt∈[2,8] small-od gap vs llama's ext kernel was re-measured 2026-10-09 and **kept deferred by decision** — the 2026-08-21 "0.5B pp4 141 vs 583" (0.24×) is stale; fresh numbers and rationale in [§0.3](#03-small-batch-prefill-re-measurement-40-2026-10-09); filed as [#431](https://github.com/yusiwen/minfer/issues/431) | **7B pp12 16.6 → ~124 t/s (≈llama 130, parity)**, pp4 15 → 34 t/s; 0.5B pp12 278 → ~500 t/s, pp31 unchanged (~950); byte-identical (7B/0.5B greedy), pp499 parity, 34/35 bin tests green | this commit |

**Completed optimizations in detail** (every done / decided-not item):
[§3.1 Correctness fixes](#31-correctness-fixes-metal-backend-foundation) ·
[§3.2 CPU sampler](#32-cpu-sampler-2026-08-06) ·
[§3.3 Decode optimizations](#33-decode-optimizations-gpu) ·
[§3.4 Prefill optimizations](#34-prefill-optimizations) ·
[§3.5 KV / long context](#35-kv--long-context) ·
[§3.6 Prefill GEMM gap investigation (resolved)](#36-prefill-gemm-gap-investigation--resolved-2026-08-14--08-20-decided-not-to-change)

### 🔜 To-do (required path to match llama.cpp)

> Principle (2026-08-12): we do NOT accept the current state — whatever
> llama.cpp can achieve, minfer must too. The former "accept the architecture
> floor" verdict is revoked; §4 is the only action path.

| # | Item | Goal | Status |
|---|---|---|---|
| 1 | **GPU trace (minfer + llama): Performance Limiters + per-kernel** | per-phase bottleneck + per-op durations for both sides | **DONE 2026-08-13** (§3.3): per-kernel + limiter comparison. Early "1.6-3.9×" numbers were trace-semantics artifacts (fused-vs-separate, mixed od); the clean isolation A/B (llama test-backend-ops perf) shows q5_0/q8_0 at parity and **q6_K ffn_down 3× slower** — fixed (this row) |
| 2 | **decode matmul per-call execution** | **q6_K 72→209 GB/s (llama 217); decode 4.27→3.72 ms/tok (~13%)** | **q6_K DONE 2026-08-13** (§3.3): ported llama's stride-2/float4 kernel layout; byte-identical + tests green. q5_0/q8_0 already at parity. q4_K next if a K_M model uses it |
| 3 | **flash attention port** | decode **attention** 42.8→~4-6 µs/layer (~7-10×) | **DONE 2026-08-14** (§3.3): ported `kernel_flash_attn_ext_vec` (NSG=1, DK=DV=64/NE=2/C=32) as `kernel_flash_attn_ext_f32/_f16`; KV-layout check PASSED (minfer `[nkv][nk*hd]` == llama physical layout — no cache rework). Isolation-verified (`tests/flash_attn_isolation.rs`: cos vs CPU >0.999 for nkv 1..4097 incl. partial/empty chunks; flash-vs-split cos=1.0 through the shared combine), A/B byte-identical (0.5B Q4_K_M f32 + Q4_0 f16 + 7B Q4_K_M), decode GPU 0.25-1.0 ms/token faster (interleaved MINFER_TIMING), wall ~10 %; no long-context regression. Gate: `MINFER_NO_FLASH=1` reverts to split |
| 4 | **prefill flash attention port** (llama `kernel_flash_attn_ext_blk`, legacy `simdgroup_matrix`) + prefill GEMM/small efficiency | prefill 2.3-2.8× → ~1.5× (135 → ~90 ms); GEMM/small 89→~44 ms secondary | **GEMMs RULED OUT 2026-08-14 (§3.6)**. Grid-shape probe (3.5-5.4 variance) + barrier/store experiments rule out the GEMM kernels (mem_none ≈ mem_threadgroup ~2-3 % and RACES in minfer). Real pp325 decomposition (0.5B Q4_K_M, MINFER_SKIP_ATTN): **attention 46 ms (34 %)**, everything-else 89 ms. llama pp320 = 47.7 ms total with attention only ~3 ms (6803 vs 6373 t/s `-fa on/off`). llama's prefill attention is `kernel_flash_attn_ext_blk` = **legacy simdgroup-matrix (has_simdgroup_mm, NOT the M5 tensor API)** — single fused kernel vs minfer's 3-pass. **PORT DONE 2026-08-14 (§3.4)**: `kernel_flash_attn_blk_f32/_f16` (fixed-shape NSG=4, Q=8, C=64, DK=DV=64, 7168 B shmem, inline causal mask, `kernel_kv_tail_pad` for the partial last block) + host `attn_flash_prefill`. Isolation-verified (`tests/flash_attn_blk_isolation.rs`: cos vs CPU >0.999 across 16 nt/nkv configs incl. partial blocks + GQA, f32+f16, deterministic), A/B **byte-identical to the classic `gqa_attn_f32`** at every layer (f32 AND f16 cache — maxabs 0.0), interleaved MINFER_TIMING prefill GPU **~110→~93 ms (~16 %)**, all 34 bin + 9 isolation tests pass. **Bonus: FIXES the f16-cache prefill 3-pass bug** (the 3-pass `kernel_attn_scores`/`kernel_attn_output` read the f16 KV cache as `float*` → garbage "!!!!!!"; the f16 blk kernel reads half K/V correctly). Default for hd==64 (0.5B/1.5B) and — since the 2026-08-15 hd=128 port — for hd==128 (7B) too. Gate: `MINFER_NO_PREFILL_FLASH=1` reverts to 3-pass. Non-attention 89 vs ~44 ms remains a secondary structural gap — **7B direct per-kernel GEMM A/B 2026-08-18 (§3.6): minfer GEMMs at 87-94 % of llama (parity). Phase 0 prefill decomposition 2026-08-18 (§3.6): GEMMs are 76 % (0.5B) / 88 % (7B) of prefill; small kernels only 10 % / 4 % → #1 fusion ceiling low. **Phase X 2026-08-18 (§3.6): §4.3.4's parity was a test-backend-ops measurement artifact — llama real prefill GEMMs ≈ 6.9 TFLOPS (467 t/s pp466) vs minfer ≈ 5.2 (≈1.33×). Concurrency, fusion, small kernels, dequant type, ik-loop barrier, sb-staging vectorization, and geometry ALL measured/verified — none explains the 1.33×; the gap is not addressable from minfer source (compiler-level only).** **FINAL 2026-08-20 (§3.6)**: exact 7B MUL_MAT graph mapped (197 GEMMs, 7.000 TFLOP; wk/down/output = q6_K — CORRECTS the earlier assumption), llama GPU-busy by host timestamps ≈ 1043 ms @ pp495 (6.71 TF, clean window), exact-shape replay (real 7B shapes, minfer kernels, one CB) ≈ **1126 ms = 6.20 TF**. Isolated AND in-batch kernel A/B equal (6.21 vs 6.26 TF); grid/smem/buffer-mode/pooling/weight-data/barriers all free; GEMM interleave + 2-CB split hurt; concurrent dispatch no benefit with the engine's required per-dispatch barrier. Residual engine-vs-replay ~90-115 ms unattributable (GPU-side scheduling, below static visibility). Under comparable system load (avg 3-4) llama-bench pp495 degrades to 1250-1760 ms and **converges with the replay**. **CLOSED: attention port DONE, GEMM/small gap confirmed NOT source-addressable at every tested level — only the tensor-API GEMM (`mpp::tensor_ops`, llama disables on M4) remains as a beat-llama research direction, not a parity fix.** **2026-08-21 CORRECTION (§3.7 / #32)**: the '7.000 TFLOP / 6.71 TF' figures were WRONG — the output GEMM is N=1 (not N=495), so llama ≈ 6.26 TFLOP ≈ 6.0 TF ≈ the replay. The measured 'gap' was mostly minfer's full-nt lm_head over-count (≈539 GFLOP + 301 MB download), now FIXED (output-rows-only): 7B pp495 GPU ~1354 → ~1255 ms + download −~150 ms. Residual ≈1.2× remains not source-addressable (kernel/graph level).** |
| 5 | **7B same-model A/B + per-step regression check** (0.5B is the research model; 7B is the user-facing one) | 7B decode/prefill gap vs llama quantified; no 7B regression from each step | **BASELINE 2026-08-14** (§1.6): 7B Q4_K_M pp252: prefill **~240 t/s (52 % of llama 461)**, decode **~18.8 t/s (37 % of llama 50.5)**, steady GPU 50.1-51.3 ms/token. 0.5B sanity: pp252 2010 t/s (33 %), tg32 243 t/s (83 %) — no regression. **CURRENT 2026-08-21**: decode at parity (≈50 t/s, #27); prefill **pp495 ~1255 ms vs llama ~1043-1064 ms (~82 %, §3.6/§3.7)** after the lm_head output-rows-only fix (#32: GPU −~100 ms + download −~150 ms). Regression checks run per step; all green |
| 6 | ~~decode small-elementwise efficiency~~ | — | **CLOSED 2026-08-13**: trace shows small-op parity (1.2-2.0 vs 1.3-1.9 µs) — the old 4× claim was subtractive noise (§3.3) |
| 7 | **q4_K decode matmul layout port (7B)** — the next decode lever | 7B decode 37 % → closer to llama (steady GPU ~50 → target ~30 ms/token) | **DONE 2026-08-17** (§3.3): 7B K_M decode matmuls are **Q4_K-dominated** (attn_q/k/output + ffn_gate/up all Q4_K; Q6_K only output/ffn_down/attn_v). Ported llama's `kernel_mul_mv_q4_K_f32_impl` stride-4/float4 layout into `kernel_q4_k_f32_matmul` (TG(32, nsg=2) dispatch, `sc16`/kmask nibble unpack — the scale/min high/low nibble interleave reproduces llama's `get_scale_min_k4` exactly, verified against llama's dequantizer). Steps: ① isolation probe at 7B dims — old kernel 70/18/74 GB/s (attn_q 3584/3584, attn_k 3584/512, ffn_g/u 18944/3584) → new **265/146/243 GB/s** ② kernel port ③ 7B steady-decode A/B: **~49.7 → ~19.3 ms/token GPU (~2.6×), 17-19 → 45-49 t/s (≈ llama's 50.5)**, git-stash A/B byte-identical ④ 0.5B (no q4_K weights — trivially identical) + 1.5B (q4_K decode + multi path) regression green; all 34 bin tests pass |

> Note: §3.3's per-kernel table is superseded by the clean isolation A/B
> (§3.3): the trace mixed fused-vs-separate and different od per kernel name.
> The reliable decode gap = q6_K ffn_down kernel saturation (now fixed).

### ❌ Decided not to change (has measured or llama-source evidence)

| # | Item | Evidence |
|---|---|---|
| 1 | 2D `simdgroup_matrix` (mpp tensor) GEMM port | llama disables tensor GEMM on M4 Pro (PARAMETER_AUDIT A) — not llama's advantage |
| 2 | bf16 / f16 intermediate activations | Core convention #1: llama Metal reads f32 activations (only KV → f16) |
| 3 | non-blocking multi-cb | minfer encode already hidden (0.13 ms); `MINFER_SPLIT_CB` measured linear regression |
| 4 | parallel command buffers (A1) | measured regression (1.67/1.08/1.43 s vs serial 0.93 s), reverted |
| 5 | dispatch fusion (store_kv_both / residual_rms_norm) | measured no gain (1.79 vs 1.74 s), reverted |
| 6 | nt==1 matmul rewrite (full-block matvec) | measured at ~200 GB/s bandwidth floor, no gain |
| 7 | Q6_K / Q4_K dequant vectorization | Q5_0 full vectorization only +2.6 % — same low-value class |
| 8 | f16 KV cache as default | 0.5B measured ~3 % slower (dispatch-latency-bound) → **REPLACED by auto-select (#37)**: f16 for the 7B class (KV bandwidth-bound), f32 for small models — the 0.5B-side of this decision still stands |
| 9 | **MTLDispatchTypeConcurrent encoder** (2026-08-20, §3.6) | helps only WITHOUT the per-dispatch barrier (replay 1126 vs 1143 ms); with the engine's required `memoryBarrier` it is noise (FULL 1331-1370 vs serial 1336) — reverted |
| 10 | **GEMM-interleave / 2-CB split** (2026-08-20, §3.6) | dummy attn/norm dispatches between GEMMs: 845 vs 840 ms (hurts); llama-style split CB1+CB0: 1195-1210 vs 1126 ms (hurts) |
| 11 | **Prefill GEMM kernel experiments** (2026-08-14, §3.6) | grid-shape probe (3.5-5.4 TF variance) not the lever; `mem_none` ik-loop barrier + vectorized sb-store both **RACY in minfer** (deterministic corruption) — the `mem_threadgroup` barrier is a genuine correctness requirement |
| 12 | **64-element K staging for the K-quant GEMM** (2026-10-23, §0.8, [#658](https://github.com/yusiwen/minfer/issues/658)) | built in place and measured -1.4 % to +1.0 % per matmul, one shape slower; the 5-8 % it was priced at is the 2026-08-19 unroll + ik-barrier change (`✅ Done` rows 29-30), already in the tree — and the literal two-chunk form spills (1.28-1.34× slower) |

---

## 1. Current state

### 1.1 Historical same-model, same-parameter A/B (2026-08-14 record, llama.cpp `88b47a755`)

> **Historical record — superseded.** These numbers are the *2026-08-14/08-17* A/B
> against llama.cpp `88b47a755`; they were **re-measured 2026-10-07 against
> `c479922ac`** in [§0.2](#02-refreshed-llamacpp-ab-2026-10-07). Kept as history.

The minfer side is `--greedy` (pure decode, llama's "Generation" caliber); the
llama.cpp side is `llama-bench -b 512 -t 8` (pure eval). The model is
Qwen2.5-0.5B-Instruct. Prefill numbers were updated after the prefill flash port
(`5974eb1`): minfer pp430-435 uses the `kernel_flash_attn_blk_f32` path (hd==64).

**Q4_K_M** (`qwen2.5-0.5b-instruct-q4_k_m.gguf`):

| Test | llama.cpp | minfer | Gap |
|---|---|---|---|
| prefill 30 tok | 2720 t/s | ~580 t/s (pp35, flash; short-prompt fixed overhead dominates) | — |
| prefill 430 tok | 6909 t/s | ~2530-2620 t/s (pp435, flash) | **2.6-2.7×** |
| decode 128 tok (pure GPU) | 293-299 t/s | ~218 t/s (4.47 ms/tok steady) | **1.3-1.4×** |
| decode, default sampling | 247 t/s | ~197 t/s | **1.25×** |

**Q4_0** (`qwen2.5-0.5b-instruct-q4_0.gguf`):

| Test | llama.cpp | minfer | Gap |
|---|---|---|---|
| prefill 30 tok | 2610 t/s | ~950 t/s (pp31, #39; was ~430) | ~2.4× |
| prefill 430 tok | 7449 t/s | ~2770 t/s (pp435, flash) | **2.7×** |
| decode 128 tok | 314-339 t/s | ~279 t/s (3.90 ms/tok steady) | **1.1-1.2×** |

**Reading**:
- **Decode is now 72-88 % of llama** (pure GPU 1.1-1.4×, default sampling 1.25×).
  This is driven by rms_norm_256, the chunk-cap/sync fixes, and the per-kernel
  non-matmul profile (was 1.47× before 2026-08-10).
- **Prefill (long) improved from 2.8-3.6× to ~2.6-2.7×** after the prefill flash
  port (§3.4): GPU ~164 → ~144 ms at pp435 (~12 %; pp294 ~16 %). The residual
  gap is the non-attention 89 → ~44 ms structural difference (GEMMs + small
  kernels under-occupied, §3.6), NOT attention (now ~3-4 ms, llama-like).
- **Short prefill (pp30)** is dominated by per-dispatch fixed overhead (~950 t/s
  at pp31 after #39; the mmap first-access TLB cost is now absorbed at load, and
  it was ~430 t/s). pp30 is therefore no longer a meaningful attention lever.
  llama's pp30 is similarly launch-bound (0.5B 2686, 7B 328 t/s; minfer now
  2.4×/1.3×).

> **Post-#28-32 (2026-08-21)**: the §1.1 0.5B numbers remain the reference —
> the GEMM-partial-tile barrier fix (#28) was a correctness fix (no regression),
> the unroll/barrier changes (#29/#30) improved 0.5B prefill ~7-9 % on top, and
> the lm_head output-rows-only fix (#32, §3.7) is a prefill/lm_head change that
> does not alter the 0.5B decode reference here. No re-measurement has
> invalidated any §1.1 figure. The user-facing **7B** state is the current
> focus — see §1.6.

### 1.2 Per-token GPU decomposition (decode, nt==1, Q4_K_M 0.5B)

| Category | minfer GPU | llama GPU | Evidence |
|---|---|---|---|
| matmul (QKV/O/GU/down/output, ~97 kernels) | **~3.0 ms** (~130 GB/s) | ~3.0 ms (source+params identical) | minfer measured / llama inferred |
| attention (split 2 kernels) | **0.54 ms** | ~0.15-0.2 ms (flash vec 1 kernel) | minfer measured (skip-ATTN) / llama inferred |
| small elementwise (norm/bias/rope/store/add/swiglu, ~300) | **~0.5 ms** | ~0.1-0.3 ms | minfer measured / llama inferred |
| base infra (encode+submit+download) | encode 0.13 + download 0.02-0.03 | ~0.3-0.5 (incl. multi-cb encode) | minfer measured / llama inferred |
| **Total** | **~4.35-4.55 ms/token GPU** | **~3.1-3.3 ms GPU / 3.51 wall** | interleaved A/B |

> **SUPERSEDED 2026-08-13 by the per-kernel trace (§3.3)**: the llama-side
> numbers here were *inferred* (no per-op timing existed). The trace shows the
> real picture differs: matmuls are NOT "zero gap" (minfer 1.6-3.9× slower per
> call), and small elementwise is NOT "4× slower" (parity). The Total is right;
> the category split was not.

### 1.3 Whole-pipeline comparison (decode token, nt==1)

| Stage | minfer | llama.cpp | CPU/GPU |
|---|---|---|---|
| Sampling | `sampler.rs` top_k/top_p/temp/repeat-penalty (O(n) + candidate list) | `llama-sampler.cpp` candidate chain (partial_sort) | **CPU** |
| Dispatch encode | `MpsCommandBuffer` set_buffer/set_params ×N, single-threaded | same; multi-cb threads hide encode | **CPU** |
| GPU execution | single cb serial ~483 dispatches (Q4_K_M) | single/multi cb, ~490-530 dispatches | **GPU** |
| Embedding | Q4_0: `kernel_get_rows_q4_0`; others: CPU embed + upload | `ggml_get_rows` → Metal | GPU (or CPU upload) |
| KV store | `kernel_store_kv_f32`/`_f16` (2 dispatches) | `kernel_cpy_f32_f16` ×2 (K,V) | GPU |
| Attention | **2 kernels/layer** (partial + combine) | **1 kernel/layer** (flash vec) | GPU |
| Logits readback | `copy_from_gpu` 607 KB | Metal buffer read | GPU→CPU |

### 1.4 Per-layer kernel sequence (Q4_K_M 0.5B, nt==1)

**minfer — 20/layer** (fused QKV OFF: Q5_0/Q5_0/Q8_0 mixed types, cannot concat):

`RMSNorm → Wq/Wk/Wv 3×matmul → 3×add_bias → 2×RoPE → 2×KV store →
attention split(partial+combine) → Wo matmul → residual → RMSNorm →
fused gate+up matmul → SwiGLU → Ffn_down matmul → residual`

×24 = 480 + output_norm 3 = **483**. Q4_0 model (all Q4_0): fused QKV + BSR active →
**12/layer** ×24 + output 3 + GPU embed 1 = **292**.

**llama.cpp — 17/layer** (flash_attn on):

`RMSNorm → Wq/Wk/Wv 3×matmul → 2×RoPE → 2×KV store(f32→f16) →
flash attention(1 dispatch) → Wo → residual → RMSNorm → gate+up 2×matmul →
SwiGLU → Ffn_down → residual`

×24 = 408 + output 3 + embed 1 ≈ 412 base; graph 822 nodes → **~490-530
dispatches** (f16 cast/cont/reshape are non-no-op nodes).

### 1.5 Early performance milestones (Qwen2-0.5B, historical)

| Phase | Optimization | Decode (short) | Cumulative |
|---|---|---|---|
| Baseline | GPU + 4 correctness fixes | 130 tok/s | 1.0× |
| +2 | Flash Attention + float4 | 151 tok/s | 1.2× |
| +3 | SIMD-parallel attention | 196 tok/s | 1.5× |
| +4 | SIMD-parallel RMSNorm | 334 tok/s | 2.6× |
| +5 | SwiGLU fusion | 312-334 tok/s | 2.5× |

(Early numbers used the blended caliber; since 2026-08-06 `Generated:` is pure decode.)

### 1.6 7B state (2026-08-21 record, user-facing model, Q4_K_M)

> **Historical record.** The llama-comparison gaps below are the 2026-08-21
> standing; the refreshed 2026-10-07 A/B is in
> [§0.2](#02-refreshed-llamacpp-ab-2026-10-07).

The 7B (`qwen2.5-7b-instruct-q4_k_m`, split GGUF) is the user-facing model. This
is its standing after the decode q4_K port (#27), the correctness/unroll/barrier
work (#28-30), the Phase-0 prefill decomposition (#31, §3.6), the lm_head
output-rows-only fix (#32, §3.7), and the GPU Q4_K embedding port (#33).

| Metric | minfer | llama.cpp | Gap |
|---|---|---|---|
| **decode** (steady GPU) | ~19.3 ms/token (45-49 t/s) | ~50.5 t/s (19.8 ms/tok) | **≈95 % (parity)** |
| **prefill pp495 GPU** | **~1234 ms @ pp499** (was ~1278 pre-#34; ≈5.07 TF @ ≈6.26 TFLOP) | ~1043-1064 ms (≈6.0 TF @ 6.26 TFLOP) | **~86 % (~1.16-1.18×)** |
| **prefill pp495 logits download** | **~0.1 ms** (608 KB, was ~150 ms/301 MB) | blit, 608 KB | parity |
| exact-shape replay (pure GEMM, one CB) | ~1126 ms (6.20 TF) | — | converges with llama under comparable load |

- **Decode is at parity**, essentially closed by #27's q4_K decode matmul port.
- **Prefill**: the big lm_head over-count is FIXED (#32): minfer computed
  `[152064×495]` logits, while llama computes `[152064×1]` after
  `get_rows(inp_out_ids)`. GPU went ~1354 → ~1255 ms and download ~150 → ~0.1 ms.
  The corrected FLOP accounting (llama ≈ 6.26 TFLOP, NOT 7.0) shows llama ≈ 6.0 TF
  ≈ the replay's 6.2 TF.
- The residual ~1.2× prefill gap is kernel/graph-level, below static visibility
  (GPU backend machine-code scheduling / execution environment), and **accepted**
  (§3.6). The only remaining research direction is the tensor-API GEMM
  (`mpp::tensor_ops`). llama disables it on M4 by default, so it is a beat-llama
  option, not a parity fix. The ~40 ms follow-up (last-layer FFN on output rows
  only, §3.7) is now **DONE (#34)**: minfer's total graph work (≈6.26 TFLOP)
  exactly matches llama's, and the pp495 gap closed 1.2× → ~1.16-1.18×.

---

## 2. Gap analysis: verified vs inferred

> **Core finding (2026-08-06 #5, verbatim)**: "Structural" is an **inference, not a
> proven architectural inferiority**. §2.1 is what is strictly VERIFIED; §2.2 is
> the inference after elimination. The decisive per-kernel measurement was
> **completed 2026-08-13** (§3.3) — see its per-kernel table, which refuted
> several of the §2.2-§2.4 inferences.

### 2.1 Strictly verified

1. matmul kernel **source** is line-for-line identical (nt==1
   `mul_vec_q_n_f32_impl` / `block_q*_dot_y` translations).
2. dispatch **count** is comparable (~436 vs ~490-530).
3. dispatch **params** match (llama `ggml-metal-impl.h` N_R0/N_SG vs minfer,
   2026-08-06 #6).
4. dispatch count is nearly identical (~484 vs ~490-530); the gap is per-dispatch
   GPU execution time (10.3 µs vs 6.2 µs).
5. prefill GEMM ceiling **~5.4 TFLOPs/s** (`prefill_gemm_throughput_profile`,
   2026-08-11 A1); llama ~7 TFLOPs/s effective.

### 2.2 Closed hypotheses (2026-08-06 #6)

1. **Dispatch params** — DISPROVEN (see 2.1.3).
2. **Attention is the main decode lever** — DISPROVEN: llama `-fa on/off` = 3.64 vs
   3.88 ms (only ~0.25 ms); even flash OFF llama beats minfer.
3. **Multi-cb is a lever** — DISPROVEN: minfer encode is only 0.13 ms;
   `MINFER_SPLIT_CB=N` regresses linearly (0.67 → 0.93/1.23/1.62 s).
4. **CPU side (encode/sampler)** — DISPROVEN: encode 0.13 ms; sampler fixed (2×).
5. **Q5_0 scalar dequant is the matmul bottleneck** — DISPROVEN: full vectorization
   only +2.6 %; ~130 GB/s is nt==1 small-grid structural latency.
6. **Matmul is the prefill bottleneck (before the attention fix)** — 2026-08-11
   proved that classic attention was the bottleneck at ~100 ms (48 %); matmuls
   became the main remainder after the fix.

### 2.3 Per-kernel non-matmul profile (2026-08-10, P0)

`src/metal/::tests::non_matmul_bandwidth_profile` (batched-cb, median of 3): a
single dispatch is dominated by the ~165 µs cb launch+sync floor, so batch dozens
and take the median:

| Kernel | µs/dispatch | Notes |
|---|---|---|
| rms_norm 32t (1 simdgroup) | **13.8** | 7× elementwise — latency-bound |
| rms_norm 256t (8 simdgroups, P1) | **3.7** | ~3.7× faster, bit-identical |
| add_f32 / add_bias / swiglu / rope / store_kv | ~1.6-2.3 | 256-thread elementwise baseline |
| attn_bias_rope_store (BSR) | 3.1 | |
| **attention split pair** (partial+combine, nkv=430) | **44.3** | dominant non-matmul kernel |
| attention classic (single-pass, nkv=430) | **352** | 8× worse than split — confirms the split design |

**Findings**: ① the attention split pair is the dominant non-matmul kernel
(44 µs/layer); only a faithful flash port can cut it. ② the small elementwise tail
(~300 kernels × 2-3 µs) is structurally cheap, because it is per-dispatch
latency-bound; rms_norm was the one exception and is now fixed.

### 2.4 Final gap report (2026-08-06, precise decomposition) — SUPERSEDED

| Component | minfer GPU | llama GPU | gap |
|---|---|---|---|
| matmuls | ~3.0 ms (bandwidth-bound, source+params identical) | ~3.0 ms | **~0** |
| **non-matmul** (attention + small + serialization) | **~1.2 ms** | **~0.3 ms** (inferred) | **~0.9 ms** |

**The structural gap is 100 % in non-matmul**: minfer's ~340 small kernels run at
~4× llama's efficiency. (Honest uncertainty: minfer's 1.2 ms is reliable; the
attention-vs-small split has ±0.2 ms noise; llama's 0.3 ms is inferred.)

> **SUPERSEDED 2026-08-13 by §3.3's per-kernel trace.** The "~0 gap matmuls"
> and "small ~4×" were subtraction artifacts. Real per-kernel data: matmuls
> ARE the gap (1.6-3.9× per call) and small-op is at parity. This section is
> kept as the historical pinpoint that motivated the trace.

### 2.5 KV-growth component (partially fixed 2026-08-10)

minfer's average decode grows with context (5.05 → 6.7 ms at -n 64→512), while
llama's stays flat. Two addressable causes were fixed: the attention chunk cap
32→16 (to avoid over-parallelization), and removal of `sync_kv_to_cpu` on the
pure-GPU paths (an O(nkv)/token copy). Interleaved A/B: 4.65-4.76 → 4.50-4.55
ms/token (~0.2-0.25 ms). The remainder is sub-linear attention KV-read, which
llama amortizes natively via its f16 cache and flash.

---

## 3. Completed optimizations in detail

### 3.1 Correctness fixes (Metal backend foundation)

Four early bugs, all affecting output correctness (Qwen2-0.5B):
1. **RoPE freq_scale not applied** (`src/metal/` `rope_f32` got the param +
   `forward.rs` passes `hp.rope_freq_scale`).
2. **output_b not applied** (`output_norm_gpu` adds the bias).
3. **softmax max initialization** (`-INFINITY` instead of 0, prevents NaN).
4. **attention stack array hardcoded** (hd dimension made dynamic).

**Q5_K formula + qh index fix** (2026-07-31, affects CPU + Metal):
- Formula: the Q5_0-style signed `dl*(u-16)-ml` was wrong; llama's **unsigned**
  `dl*u-ml` is correct.
- qh high-bit index: `qh[sub*4+pos/8] bit pos%8` was wrong; **`qh[pos] bit sub`**
  is correct.
- Fixed in `quants.rs` / `kernel.rs` / `forward.rs` (embed).

**Grouped-query attention (GQA) `simd_max` divergence fix** (2026-08-01,
`28d4ba2`): in a partial KV tile (`nkv % 32 != 0`), out-of-range lanes exited the
loop early. `simd_max(dot)` then ran across divergent lanes with stale registers,
which corrupted the online-softmax running max and led to repetition loops. The
fix uses a uniform iteration count and a `valid` mask (invalid lanes get
`dot=-INF` and `e=0`). Result: prefill logits cos 0.83→0.999. Regression test:
`tests/gqa_attn_isolation.rs`.

**GPU-hang safety hardening** (2026-08-03, `bff73db`):
1. `submit()` has a bounded 10 s wait, a `MTLCommandBufferStatus` check, and a
   `MINFER_TRACE` dispatch trace, so a GPU fault errors out instead of freezing
   the machine.
2. Attention kernels never return early before the barrier, which prevents a
   `nh % nk != 0` deadlock.
3. `layer_gpu`/`output_norm_gpu` runtime guards check `nh % nk == 0`, `hd ≤ 256`
   and `id % 32 == 0`; a violation error-exits (`gpu_abort`).

### 3.2 CPU sampler (2026-08-06)

**Root cause**: `sampler.rs` ran a full-vocab O(n·log n) sort per token, a 607 KB
copy (top_k), and a full sort of 151,936 `(usize,f32)` tuples (top_p). llama.cpp
uses a candidate-list chain (`std::partial_sort` O(n·log k), so later samplers
operate only on the ≤k survivors).

**Fix**:
- top_k → `select_nth_unstable_by` (O(n), on a copy to preserve the index→token
  mapping).
- top_p → softmax + sort only the ≤k survivors (falls back to the full-array path
  when >1024 survive).
- temp → skip exp() for masked (-INF) logits.
- `main.rs` moves the logits Vec instead of `logits_all[..].to_vec()` (607 KB/token).

**Measured**: -n 128, 256 and 512 all **~2.0×**; default sampling ~12.6-14.8 →
~5.5-6.5 ms/token; fixed-seed output **byte-identical** (7 sampler tests pass).

### 3.3 Decode optimizations (GPU)

<!-- doc-hashes: history -->

| Item | Effect | Commit (pre-rewrite) |
|---|---|---|
| Fused QKV + FFN gate/up (nt==1 single matmul/group) | ~5 % decode | `6f0c847` |
| KV-parallel split attention (2-pass online-softmax) | ~32 % decode | `b3d4c7a` |
| float4 acc + adaptive chunks + KV geometric growth | extra ~15 % + long context | `66f4290` |
| f16 split attention (partial `_f16`) | f16 1.60→0.95 s | `387d612` |
| float4 elementwise + parallel RoPE (P6/P7) | ~2-3 % | `ddd3eb0` |
| 256-thread RMSNorm (llama `kernel_rms_norm_fuse_impl` port) | ~3-4 % | `a7f21e4` |
| Fused bias+RoPE+KV-store (BSR, 7→1 kernel, nt==1) | ~5 % | `5c106dd` |

**Split-attention design** (`b3d4c7a`):
- Pass 1 `kernel_gqa_attn_partial_f32`/`_f16`: grid (nt, nk, n_chunks). Each TG
  computes an online-softmax partial (mx, S, acc) for its KV chunk, with the same
  tile/barrier/valid-head structure as the classic kernel.
- Pass 2 `kernel_gqa_attn_combine_f32`: grid (nt, nh) merges the partials. It is
  pure elementwise work, with no shared memory or barriers.
- `n_chunks = clamp((max_pos+1+31)/32, 1, 16)` (lowered from /16..32 on 2026-08-10;
  `MINFER_ATTN_CHUNKS` overrides). Correctness is invariant to the chunk count.

**Fused QKV essentials** (`6f0c847`; the "24 %" figure was a GPU-state artifact,
corrected to ~5 % in `26b145b`): Wq/Wk/Wv and ffn_gate/up are row-major-concatenated
at load (`concat_rows` → `blk.{i}.attn_qkv` / `ffn_gu`) when the types and input
dimension match. nt==1 runs ONE matmul per group; rope, store and swiglu read
sections via `set_buffer` byte offsets. `MINFER_NO_FUSE_QKV=1` gives a
byte-identical A/B; `gemm_isolation.rs::qkv_row_concat_layout` locks the layout.

**Measurement-trap notes** (avoid repeating):
- Single-dispatch isolation timing is **unreliable** (~165 µs cb launch+sync
  floor). Batch dozens and take the median.
- Each kernel's first timed run has a cold-start/GPU-clock-ramp artifact (~4×).
  Warm first, measure twice.
- Sustained benchmarking thermally throttles the M4 Pro (extreme: all configs
  ~1.3 s). Interleave configs and take min/median.

**q6_K decode matmul layout port (2026-08-13, §3.3)** — the decode gap was
matmul-dominated, not attention/small-op (per-kernel trace §3.3). The clean
isolation A/B (minfer `matmul_bandwidth_profile` vs llama `test-backend-ops
perf -b MTL0 -o MUL_MAT`, same od/id/nt) showed **q6_K ffn_down (896/4864) 72 →
217 GB/s (3.0× gap)**: minfer's stride-64 super-block loop left only 19/64 TG
threads busy (~30 % util), with scalar inner loops. The fix ports llama's
`kernel_mul_mv_q6_K_f32_impl` stride-2 + float4 layout (TG(32, nsg=2) dispatch):
- q6_K isolation 72 → **209 GB/s** (llama 217); decode steady GPU **4.27 → 3.72
  ms/token (~13 %)**; wall ~203 → ~220 t/s (Generated: pure-decode).
- byte-identical (git-stash A/B), all tests green. q5_0/q8_0 already at parity.

**q4_K decode matmul layout port (2026-08-17, to-do #7, §3.3)** — 7B K_M
decode is Q4_K-dominated (attn_q/k/output + ffn_gate/up all q4_K; Q6_K only
output/ffn_down/attn_v), and it carried the same gap q6_K had. The rewrite makes
`kernel_q4_k_f32_matmul` a faithful `kernel_mul_mv_q4_K_f32_impl`
transcription: stride-4 super-block loop, float4 acc over the kmask nibble
unpack, `sc16` scale unpack (verified byte-exact vs llama's `get_scale_min_k4`,
ggml-quants.c `dequantize_row_q4_K`), TG(32, nsg=2), grid od/4:
- 7B isolation at decode dims: attn_q (3584/3584) 70 → **265 GB/s**, attn_k
  (3584/512) 18 → **146 GB/s**, ffn_gate/up (18944/3584) 74 → **243 GB/s**.
- **7B steady decode GPU ~49.7 → ~19.3 ms/token (~2.6×)**; wall 17-19 → 45-49
  t/s (llama 50.5). 0.5B/1.5B regression green, all 34 bin tests pass.

**flash decode attention port (2026-08-14 hd=64 + 2026-08-17 hd=128, §3.3)** —
isolation confirmed attention at **42.8 µs/layer (partial+combine) vs llama's
~4-6 µs (flash vec) = ~7-10×**, about 0.9 ms of the 3.72 ms decode step (~24 %).
The root cause: llama's flash uses `dot(float4,float4)` + `simd_shuffle_down`
reductions with **no threadgroup barrier within a KV tile**; minfer's split had
2 `threadgroup_barrier` per 32-row tile. The port brings llama's
`kernel_flash_attn_ext_vec` over as `kernel_flash_attn_ext_f32/_f16` (NSG=1,
DK=DV=64, NE=2, C=32, NL=16, fixed-shape for Qwen2, writing the same {M,S,O}
partials so the shared combine merges unchanged). The KV-layout check PASSED
(minfer `[nkv][nk*hd]` == llama's physical layout, so no cache rework). GPU-safety
deviations: an inline per-lane partial-chunk mask (llama's cross-lane `sm[]`
write is a race), break-only control flow so all 32 lanes reach both barriers,
and clamped reads with `-MINF` masking instead of a pad buffer. Verified:
`tests/flash_attn_isolation.rs` (cos vs CPU >0.999 for nkv 1..4097, cos=1.0 vs
split through the shared combine), A/B byte-identical (0.5B Q4_K_M f32 + Q4_0
f16 + 7B Q4_K_M), and decode GPU ~0.3-1.0 ms/token faster with wall ~10 %.
**hd=128 decode flash (7B, 2026-08-17)**: a separate
`kernel_flash_attn_ext_hd128_f32/_f16` (NE=1, DK4=DV4=32, full `simd_sum(mqk)`
per cc-iteration). 7B pp205 steady decode GPU flash ~51.1 vs split ~51.6
ms/token; it is weight-read-bound, so attention was NOT the 7B decode bottleneck
— the q4_K port below was.

### 3.4 Prefill optimizations

**simdgroup GEMM (P0/P1, 2026-08-01)**: a faithful port of llama's legacy
`kernel_mul_mm` (64×32 tile, 4 simdgroups × 32 threads, Q4_0 dequant staged into
`sa`, f32 activations into `sb`). P0's initial version had 3 bugs (B-staging
unclamped rows, store transpose direction, and a barrier that must be
`mem_threadgroup`); after the P1 fixes it gained +11 % at 30 tok and +34 % at
70 tok. It is dispatched for nt ≥ 16; `MINFER_GEMM=0` falls back to f32 multi.
Isolation test: `gemm_isolation.rs` (nt=12/30/32/33).

**Non-Q4_0 GEMMs (2026-08-03, `c9f865c`/`2c03bd1`/`5b914f0`)**: one simdgroup GEMM
per quant: Q8_0/Q5_0/Q5_1 (32-elem blocks) and Q4_K/Q5_K/Q6_K (256-elem
super-blocks). K_M prefill went 300→650 t/s, and 1.5B Q4_K_M 48→442 t/s (~9×).
An 8 KB threadgroup-memory guard applies. `non_q4_0_gemm_isolation` verifies it.

**Parallel prefill attention (2026-08-11, `b2c97fd`)**: classic
`kernel_gqa_attn_f32` is latency-bound at prefill (grid (nt,nk), sequential KV
loop, ~24K barriers, ~100 ms = 48 % of prefill, ~25× llama's attention). It was
replaced by a 3-pass barrier-free design:
1. `kernel_attn_scores`: one 256-thread TG per (t,h) row; each thread computes one
   score.
2. `kernel_softmax_attn`: masked softmax over the kv axis.
3. `kernel_attn_output`: softmax·V sum.

GQA uses a per-head `hk = h/gqa` mapping. The broadcast-GEMM idea was tried and
abandoned, because a 2D GEMM cannot produce the per-head 3D scores tensor. ⚠️
Threadgroup-memory bug: the softmax's `shmem[tiisg]` writes 32 floats but only 8
were allocated (the out-of-bounds write corrupted adjacent memory and produced
NaN rows). It was fixed to 32×4=128 B; rms_norm_256 had the same latent bug.

**Measured**: pp430 classic 212 → **144 ms** (attention 100→30 ms); pp30 44→40 ms;
7B pp230 944→832 ms (attention 169→57 ms); 7B decode unchanged. 34 bin and 6
isolation tests pass, with end-to-end byte-identical output.

**Prefill flash attention port (2026-08-14, §3.4, `5974eb1`)** — llama's
prefill attention is a SINGLE fused `kernel_flash_attn_ext_blk`
(`simdgroup_matrix`, NSG=4, Q=8, C=64), against minfer's 3-pass design (scores +
softmax + output). Measured minfer attention was 46 ms of the 135 ms pp325
(34 %) against llama's ~3 ms. The port brings over
`kernel_flash_attn_blk_f32/_f16` (fixed-shape NSG=4, DK=DV=64, 7168 B shmem,
inline causal mask, and `kernel_kv_tail_pad` for the partial last KV block). It
is isolation-verified (`tests/flash_attn_blk_isolation.rs`: cos vs CPU >0.999
across 16 nt/nkv configs incl. partial blocks + GQA, f32+f16, deterministic),
A/B **byte-identical to the classic `gqa_attn_f32`** at every
layer (f32 AND f16 cache, maxabs 0.0), with interleaved MINFER_TIMING prefill GPU
**~110 → ~93 ms (~16 %)**. **Bonus: it fixes the f16-cache prefill 3-pass bug**
(the 3-pass kernels read the f16 KV cache as `float*` and produced garbage
"!!!!!!"; the f16 blk kernel reads half K/V correctly). Default for hd==64
(0.5B/1.5B). Gate: `MINFER_NO_PREFILL_FLASH=1`.

**hd=128 (7B) prefill flash port (2026-08-15, §3.4, `89ac39a`)** — 7B pp310
prefill GPU went 1042 → **~949 ms (~9 %)**, f32/f16 are byte-identical, and it
fixes the 7B f16-cache garbage. It is the default for hd==128 (7B) too.

**GEMM partial-tile race + missing Metal `memoryBarrier` fix (2026-08-19,
§3.4, `7253a3b`)** — (a) all 8 simdgroup mm kernels lacked the
`threadgroup_barrier` BEFORE the partial-tile `temp_str` stores. `temp_str`
overlaps sa/sb, so a fast simdgroup overwrites them while a slow one still reads
them, which intermittently corrupted last-2-token logits (partial x-tile only).
(b) The single prefill encoder had NO `memoryBarrier` between dispatches, so the
RMSNorm write raced the QKV read of the reused `bn` buffer (last-2 token slots,
huge stale values). Result: 1.5B/7B first-token nondeterminism (~10-30 % wrong
tokens) became **24/24 deterministic, with output matching CPU byte-for-byte**.

**mm-kernel hot-loop `#pragma unroll` (2026-08-19, §3.4, `f3a499d`)** —
llama `FOR_UNROLL`s the staging/ik/load/mac loops, while minfer's 8 mm kernels
had none. Adding the 6 unroll points (llama-parity set) gave 7B pp495
**1438.8 → 1355.6 ms (~5.8 %)**, 0.5B ~6.9 %, 1.5B ~2.4 %, with byte-identical
output and 24/24 determinism.

**ik-loop `threadgroup_barrier` → `simdgroup_barrier(mem_none)` (2026-08-19,
§3.4 follow-up, `0e756f3`)** — the pre-unroll corruption was a rolled-loop
compiler artifact, not a memory-visibility need. The .air diff shows that the
barrier swap changes ONLY the barrier instruction, with zero IR scheduling
difference. With the unroll in place, llama's exact barrier form is now safe:
7B pp495 min **1387.4 → 1370.6 ms (~1.2 %)**, byte-identical (1.5B×24 / 7B×8 /
0.5B×3). That removes the last structural mm-kernel difference against llama.

### 3.5 KV / long context

- **KV geometric growth** (`66f4290`): `kv_ensure_layer` grows ×2 instead of
  reallocating and copying the whole old KV every token (0.5 ms@KV140 → 4.2
  ms@KV2510 → 0.13 ms). ⚠️ An `old_v` clone typo polluted the V cache (Q4_K_M
  garbage); the A/B did not catch it, because both paths shared the corrupted KV.
  It was found against a known-good reference.
- **f16 KV auto-default** (`387d612` + `bff73db` + #37): `MINFER_CACHE_TYPE=f16/f32`
  overrides the choice. When unset, `set_kv_cache_type` at load picks f16 for the
  7B class (n_layers×n_kv_embd ≥ 8192) and f32 for small models (0.5B measured
  ~3 % slower on f16 because it is dispatch-latency-bound). `kernel_store_kv_f16`
  and the `_f16` flash / partial kernels serve the f16 path.
- **Split-GGUF** (`cbba68c`/`34eaf10`): multi-part models (7B `-0000X-of-0000Y`)
  with a merged tensor index; 7B verified.

### 3.6 Prefill GEMM gap investigation — RESOLVED (2026-08-14 → 08-20, decided not to change)

The prefill GEMM throughput gap was investigated exhaustively and is now
**closed as "not source-addressable"**: the mm kernels are proven identical to
llama's. Below is the record of the investigation (was §4.3.1-§4.3.10).

| Step | Finding | Verdict |
|---|---|---|
| §4.3.1 (08-14): grid-shape probe + kernel experiments | GEMM efficiency varies 3.5→5.4 TF purely by grid shape; `mem_none` barrier + vectorized sb-store either no-gain or **RACY in minfer** (deterministic corruption) | GEMM kernels ruled out as the prefill lever |
| §4.3.4 (08-18): 7B direct per-kernel GEMM A/B | minfer GEMMs at **87-94 % of llama** (test-backend-ops) | GEMMs at parity (isolation) |
| §4.3.5 (08-18): Phase 0 subtractive decomposition | GEMMs = 76 % (0.5B) / 88 % (7B) of prefill; small kernels only 10 % / 4 % | #1 fusion ceiling low |
| §4.3.6 (08-18): real-chain mechanism | §4.3.4's parity was a test-backend-ops artifact — llama real prefill GEMMs ≈ 6.9 TF vs minfer ≈ 5.2 (≈1.33×); concurrency/fusion/small-kernels/dequant/barrier/vectorization/geometry all measured — none explains 1.33× | gap not addressable from minfer source |
| §4.3.7 (08-19): partial-tile race + missing `memoryBarrier` | FIXED (→ §3.4) | correctness |
| §4.3.8 (08-19): re-baseline + last cheap levers | MSL `-O3` no benefit; concurrent dispatch ~0.5 % (noise); dependency-aware barrier ≈ barrier-always | gap accepted |
| §4.3.9 (08-19): `#pragma unroll` + ik-loop barrier | ~5.8 % + ~1.2 % recoveries (→ §3.4); structural-equivalence audit: source/IR/.air/smem/dispatch/runtime-compile ALL identical | last structural mm-kernel difference gone |
| §4.3.10 (08-20): Phase-0 7B decomposition + exact-shape replay | 7B MUL_MAT graph = 197 GEMMs / 7.000 TFLOP (wk/down/output q6_K — CORRECTS earlier assumption); llama GPU-busy ≈ 1043 ms @ pp495 (6.71 TF, host timestamps); exact-shape replay (real shapes, one CB) ≈ **1126 ms = 6.20 TF**; isolated + in-batch kernel A/B EQUAL (6.21 vs 6.26 TF); grid/smem/buffer-mode/pooling/weight-data/barriers free; GEMM-interleave + 2-CB split HURT; concurrent dispatch no benefit with the per-dispatch barrier; engine-vs-replay residual ~90-115 ms unattributable (GPU-side scheduling, below static visibility) | **CLOSED**: gap confirmed not source-addressable at every tested level |

**Residual status (pre-#32, 2026-08-20)**: 7B pp495 minfer FULL ~1324-1336 ms
against llama ~1043-1064 ms (~73 %, ≈1.25-1.3×), converging under comparable
system load (llama-bench degrades to 1250-1760 ms at load avg 3-4). **Updated
2026-08-21 by #32 (§3.7)**: after the lm_head output-rows-only fix, minfer is
~1255 ms GPU (≈82 %, ≈1.2×) with download ~0.1 ms; see §1.6 / §3.7. The only
remaining research direction is the **tensor-API GEMM** (`mpp::tensor_ops`).
llama disables it on M4 by default, so it is a beat-llama option, not a parity
fix (decided-not, §0).

> **⚠️ 2026-08-21 CORRECTION — the §3.6 FLOP accounting was WRONG.** The
> "7.000 TFLOP" total assumed the output (lm_head) GEMM runs on all N=495
> tokens. The graph dump actually shows `out=[152064 1 1 1]` for the output and
> the last layer's gate/up/down on N=1 — llama's `ggml_get_rows(cur,
> inp_out_ids)` (qwen2.cpp:106-108) reduces to **n_outputs rows after the last
> attention**, so the last layer's FFN + final norm + lm_head all run on N=1.
> Correct llama total ≈ **6.26 TFLOP** → llama efficiency ≈ 6.0 TF (NOT 6.71),
> essentially equal to the replay's 6.2 TF. **minfer was computing the full-nt
> output GEMM `[152064×495]` (≈539 GFLOP waste) + final norm on all rows + a
> 301 MB logits download — a large fraction of the measured "gap" was this
> over-count, not the kernels.** Fixed 2026-08-21 (§3.7 / changelog #32).

### 3.7 lm_head / final-norm output-rows-only (2026-08-21, changelog #32)

**Discovery** (from the `LLAMA_METAL_E2E.md` reference): llama's graph reduces
the hidden state to `n_outputs` rows right after the last layer's attention
(`ggml_get_rows(cur, inp_out_ids)` + `get_rows(inpSA, inp_out_ids)`,
`src/models/qwen2.cpp:106-108`). The last layer's FFN, the final norm and the
lm_head therefore all run on **1 row** for a single-sequence prefill (graph dump:
output GEMM `out=[152064 1 1 1]`, last-layer gate/down `[.. 1 ..]`). minfer
instead computed the output projection over **all nt tokens** (`[nv×nt]`) and
downloaded all of it.

**Fix**: `forward()` / `output_norm_gpu` (Metal + CUDA) now take `n_out`, the
number of output rows, which are the LAST n_out tokens of the single-sequence
row-major `[nt][ne]` hidden state. The final `rms_norm`, output GEMM, bias,
logits buffer and download all operate on `n_out` rows (n_out=1 for the minfer
CLI). Host side: `src/models/qwen2/forward.rs` (GPU `output_norm_gpu(…, n_out, …)`,
CUDA path, CPU fallback slices `hidden[(nt-n_out)*ne..]`), `src/metal/runtime.rs`
plus the `rms_norm(.., off)` byte offset, and `crates/minfer-cli/src/main.rs`
passing `n_out=1`.

**Measured** (7B Q4_K_M pp495, interleaved A/B same window):
- GPU submit-wait: pre ~1354 (noisy 1354-2754) → post **1253-1271 ms** (stable)
- logits download: ~150 ms (301 MB) → **~0.1 ms** (608 KB)
- 0.5B GPU generation **byte-identical** pre/post (same seed, same text); 1.5B /
  7B greedy generation correct.
- Corrected efficiency: llama ≈ 6.0 TF @ 6.26 TFLOP; minfer post-#32 ≈
  6.46 TFLOP @ ~1.255 s ≈ 5.15 TF. The remaining ~1.2× was the §3.6
  kernel/graph residual plus the **last layer's FFN still on all nt** (llama
  reduces before it), i.e. ≈ ~40 ms of follow-up potential.

**Follow-up — DONE 2026-08-21 (#34)**: the last layer's FFN now runs on the
output rows only, exactly matching llama's `get_rows(inp_out_ids)` reduction
(qwen2.cpp:106-108 reduces `cur` + `inpSA` BEFORE the last layer's FFN). The fix
is in `layer_gpu` (`src/metal/`): the wo matmul stays on all nt (llama's
`build_attn` precedes the reduction). Then the wo-residual, ffn_norm (a
byte-offset read of the hidden tail), gate/up/down (dispatched with nt=n_out via
the new `x_off` matmul param) and the final residual all run on the tail n_out
rows (`add_f32_off`). The CPU path in `forward.rs` mirrors it (gate/up/down on
n_out rows, residuals on the hidden tail slice).
- **Measured** (7B Q4_K_M pp499, interleaved A/B same window): GPU submit-wait
  **~1278 → ~1234 ms (~44 ms, ~3.4 %)**, confirming the ~40 ms estimate.
- minfer's total graph work drops **6.46 → ≈6.26 TFLOP**, now exactly llama's
  total; efficiency is ≈ 5.07 TF @ 6.26 TFLOP (llama ≈ 6.0 TF), so the gap is
  ~1.16-1.18×.
- Correctness: 7B/0.5B GPU greedy **byte-identical** pre/post (same seeds), plus
  0.5B CPU fallback identical; decode is untouched (nt==1 ⇒ ffn_nt==nt, so the
  reduced path never triggers); 33/34 bin tests green
  (`attn_parallel_realdata_correctness` fails on missing `/tmp/dp3` dumps, a
  pre-existing environment dependency).


---

## 4. Roadmap status — all items resolved (2026-08-20)

> The 2026-08-12 principle — "we do not accept the current state; whatever
> llama.cpp can achieve, minfer must too" — drove the work below. Every roadmap
> item is now **resolved** (done, or decided-not-to-change with measured /
> source evidence). The detailed records live in §3 ("Completed optimizations
> in detail", incl. the §3.6 investigation record) — see the §3 links in §0's
> Progress Overview; decided-not items are in §0's "Decided not to change"
> table. This chapter holds the remaining research + operational reference,
> plus the **cold-start to-dos added 2026-08-21 (§4.2)** (a separate axis from
> the steady-state gap — not part of the §0 "match llama.cpp" table).

### 4.1 Remaining research (not a parity fix)

The only direction left to beat llama on prefill is the **tensor-API GEMM**
(`mpp::tensor_ops`, `kernel_mul_mm_id`). llama disables it on M4 Pro by default
(PARAMETER_AUDIT A), so it is a research exploration, not a parity requirement.
No other prefill path remains open (§3.6 / §0 decided #1).

**2026-08-21 (#32, §3.7)**: the last-layer FFN output-rows-only follow-up
is now **DONE (#34)**. llama's `get_rows(inp_out_ids)` shrinks the graph before
layer-27's FFN, closing the minfer-vs-llama prefill work difference of 6.46 vs
6.26 TFLOP. No prefill work difference remains; minfer's total equals llama's.

**2026-08-21 (#41, DEFERRED)**: **quantized KV cache** (llama #27390/#27438 —
Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 KV, where prefill dequantizes to f16 scratch via
`kernel_flash_attn_ext_kv_f16` when `ne01≥32` and decode reads quantized blocks
directly in the flash vec kernel). This was analyzed against llama source
(ops.cpp:2805-2831, ggml-src/metal/kernels//7864-7885) and **deferred**. The
shipped models cap at `max_seq=32768`, and f16 KV (#37) needs only 1.9 GB at 32K
(within the 8.7 GB mmap-era RSS), so Q8_0 KV (0.96 GB) has no validation target
on the current models. Revisit when a >32K-context model is the user-facing one.

### 4.2 Cold-start optimization to-dos (2026-08-21)

**Observed**: running the 7B twice in a row makes the second run ≈ 2× faster
(Total 1.46 s → 0.77 s). Note that the CLI's `Total` timing starts AFTER model
load (`engine/generate.rs:103 infer_start`), so the 2× is in the **inference
phases** (prefill + decode), not the load. Root causes:

| Factor | Effect | Evidence |
|---|---|---|
| **GPU weight-buffer cold state (run 1)** | the 5.2 GB weights are freshly CPU-memcpy'd into Shared buffers at load; the GPU's first read hits cold MMU/TLB + page residency → slower prefill + decode on run 1 | decode 32.6 t/s (~84 GB/s) run 1 vs 46.4 t/s (~119 GB/s) run 2 |
| **GPU clock ramp** | first GPU burst after idle starts below max clock | secondary |
| **Model-load wall (not in `Total`, but real wall time)** | 4.4 GB model load (mmap, `gguf.rs:`) + Metal shader source compile (`newLibraryWithSource`, src/metal/ops.rs) — run 2 mitigated by the OS page cache + the Metal driver's on-disk shader cache | run 1 load visibly slow, run 2 ~free |

Warm steady state is run 2's numbers (pp30 ~0.17 s, decode ~46 t/s). This is
not a bug.

| # | Item | Current | Approach (llama parity) | Expected | Blocker / Risk |
|---|---|---|---|---|---|
| 1 | **Precompiled metallib** | ~~every process compiles `src/metal/kernels/` from source via `newLibraryWithSource`~~ → **DONE 2026-08-21 (#35)** | build-time `metal` compiler → embed a `.metallib` → load with `newLibraryWithData` | remove the per-invocation shader compile — 0.5B process wall 1.32 → **1.09 s** (warm; the first-ever run benefits most) | the standalone Metal toolchain (`xcrun metal`) IS installed; build.rs falls back to source compile when absent — no numerics risk (byte-identical, verified) |
| 2 | **GGUF mmap + zero-copy weight buffers** | ~~`std::fs::read` the whole file into a Vec, then copy each weight into a Shared GPU buffer (2 passes)~~ → **DONE 2026-08-21 (#36)** | mmap the GGUF; `newBufferWithBytesNoCopy` over the mapped data (llama `ggml-metal-device.m:1668`) | remove the 4.4 GB copy pass + the 4.4 GB intermediate Vec; the GPU reads the mapped file pages directly — 7B load wall 4.3→**2.7 s**, peak RSS 20.9→**4.7 GB** | `newBufferWithBytesNoCopy` requires a page-aligned base → ONE buffer per mmap'd part + per-weight (buffer, offset), exactly llama's design. **Cold-start regression (fixed #39)**: the first GPU access to file-backed pages cost ~44 ms per process (short prompts) — absorbed at load by a dummy GPU warm-up read (`kernel_warmup_read`) |
| 3 | **Persistent / server mode** (note) | one-shot CLI: every invocation re-loads the model | keep the process alive and reuse the loaded model (llama-server pattern) | removes reload for repeated calls — the definitive fix for the observed run-1/run-2 gap | out of the current CLI scope |

> Item 1 removes a genuinely avoidable per-invocation cost; item 2 is mostly a
> memory + one-copy-pass win (the 4.4 GB disk read is unavoidable either way).
> Item 3 is the only way to make *every* invocation fast, at the cost of a
> daemon. Together they target the cold-start axis only — steady-state
> inference is unaffected (already at the §1.6 numbers).

### 4.3 Graph-path (MetalBackend) integration to-dos (2026-08-21+, compute-graph era)

The compute graph is now the inference path (Phase 6). Kernel-level parity work
is complete (§0); the remaining gap is **wiring already-tested kernels into
`MetalBackend`**. See §0.1 for the status table and measured numbers.

<!-- doc-hashes: history -->

| # | Item | Status | Approach / Result | Commit (pre-rewrite) |
|---|---|---|---|---|
| G1 | **Attention: wire the fast kernels** | ✅ **done** | per-op `Attn` dispatch: nt==1 → `flash_attn_enabled(hd)` → `gqa_attn_flash` (chunked `MINFER_ATTN_CHUNKS`) else `gqa_attn_split_f32` else classic; nt>1 → hd 64/128 + `prefill_flash_enabled(hd)` → `attn_flash_prefill` else `matmul_attn_enabled()` → `attn_parallel_prefill` else classic. Gated like the old path (`MINFER_NO_FLASH`/`MINFER_NO_SPLIT_ATTN`/`MINFER_NO_PREFILL_FLASH`/`MINFER_NO_MATMUL_ATTN`). Decode KV-growth closed: 0.5B KV206 ~122 → **~256 t/s (2.1×)**, 7B ~32.5 → **~49 t/s**; greedy byte-identical | `32b0d03` |
| G2 | **RMSNorm: 256-thread kernel** | ✅ **done** | `RmsNorm` dispatches `rms_norm_256` when `rms_norm_256_enabled()` (#16), falls back to the 32-thread kernel | `32b0d03` |
| G3 | **n_out tail-row optimization** | ✅ **done** | `GetRows(wo/residual, tail_ids)` after the last layer's `wo`; the last FFN + output_norm + lm_head run on `n_out` rows (llama `inp_out_ids`, plan §5.5). `GraphParams.n_out` joins the reuse identity; decode (nt==1) builds no reduction. 0.5B prefill pp440 **~3900–4000 t/s (+~55 % over the old path)**; full-nt vs reduced graphs bit-identical through the whole tail block. **Also fixed two allocator liveness bugs surfaced by the reduced graph**: (a) liveness used `topo_order()` while the scheduler executes in build order — a later consumer's buffer reuse could clobber a still-alive input (attn reused the residual h before `get_rows(h)` read it); (b) input buffers were freed and reused before the host-side fills finished (two inputs sharing a buffer clobbered each other). | `8febf4c` |
| G4 | **Fused decode QKV / bias+rope+store** | ✅ **done** | decode (nt==1) builds one `Op::FusedQKV` node: a single concat matmul (`blk.{i}.attn_qkv`, loader-registered `wq|wk|wv`) into a q\|k\|v concat buffer + one `attn_bias_rope_store` pass (3 bias + q/k rope + K/V store); attention reads q from concat offset 0. 10 dispatches → 2 per layer. `CParams.fuse_qkv` is part of the reuse identity; `MINFER_NO_FUSE_QKV=1` reverts (A/B). 0.5B decode **~269 → ~299 t/s (+~11 %)**, KV550 265 → 295; 7B unchanged (Q4_K GEMM-bound); fused-vs-unfused decode logits **max diff 0.0** (0.5B + 7B) | `a2c83bc` |
| G5 | **Fused decode FFN gate+up** | ✅ **done** | decode (nt==1) builds one `Op::FusedFFN` node: a single concat matmul (`blk.{i}.ffn_gu`, loader-registered `ffn_gate|ffn_up`) into a gate\|up concat buffer + one in-place `swiglu_f32_off` pass (silu(gate rows 0..nf) × up rows nf..2·nf, llama `ggml_swiglu_split`); the down matmul reads rows 0..nf. 4 dispatches → 2 per layer. **Gated `nf ≤ 16384`** (7B Q4_K concat matmul od≈37888 measured slower than separate matmuls on the decode scalar kernel; 0.5B gains). `MINFER_NO_FUSE_FFN=1` reverts. 0.5B decode **~303 → ~312-331 t/s (+~3 %)**; fused-vs-unfused decode logits **max diff 0.0** (0.5B fused, 7B gated-off) | `d7206f0` |

### 4.4 Reference: GPU profiling tooling (done, operational)

- `xctrace`: `/usr/bin/xctrace` is a broken stub ("tool not found"); the real
  binary is `/Applications/Xcode.app/Contents/Developer/usr/bin/xctrace`.
- Record in Instruments: Metal System Trace, **Counter Set → Performance
  Limiters**, Enable Shader Timeline on, Deferred.
- `scripts/export_trace.sh <trace> [run]`: exports per-kernel durations
  (`metal-shader-profiler-intervals`), the limiter profile
  (`gpu-counter-value`), and per-forward intervals (`metal-gpu-intervals`);
  `TRACE_PROC=<proc>` filters per-forward intervals.
- Interpretation: percentage counters (Limiter/Utilization/Occupancy) are
  ratios, while bandwidth counters (L1/LLC Read Bandwidth) are cumulative; ignore
  their magnitude.

### 4.5 Process (was §4.5 backfill)

After each item completes, update the §0 progress table (check it off, fill in
the commit, update the measured effect), then record the implementation and
verification in the relevant §3 section, then update the §1 gap numbers.

---

## 5. Historical appendix (reference only)

> ⚠️ **This appendix is a historical record, for reference only — NOT the basis for
> future plans.** Its architecture conclusions, metric calibers, and kernel
> structures may have been superseded by §1-§4. Future plans follow §0 + §4 only.

### 5.1 Early phase summary (Qwen2-0.5B, 130→334 t/s, 2026-07-27~08-01)

| Phase | Content | Key points |
|---|---|---|
| 1 | 4 correctness bug fixes | RoPE freq_scale, output_b, softmax max, stack array (see §3.1) |
| 2 | Flash Attention (online softmax) + float4 vectorization | KV-parallel chunks + running max/sum fix |
| 3 | SIMD-parallel attention (vec kernel) | 32-lane simd_dot, threadgroup barrier sync |
| 4 | SIMD-parallel RMSNorm | multi-simdgroup reduction + threadgroup buffer |
| 5 | SwiGLU fusion | silu+mul single kernel, saves 1 dispatch/layer |

### 5.2 Early gap-analysis records

- **KV-growth 2.2×** (2026-08-01): f32 KV full re-read against llama's f16 (fix
  in §2.5).
- **Per-dispatch encode ~24µs vs llama ~7µs** (2026-08-01 conclusion), **REVOKED
  2026-08-03**: encode measured at only ~1 ms/step; decode is
  GPU-execution-bound.
- **Q4_0 dual dispatch (quantize+matmul)** (2026-08-01), fixed with the f32
  activations path (§3.1 #4).

### 5.3 Tested-and-rejected ideas (with commits)

<!-- doc-hashes: history -->

| Idea | Result | Commit (pre-rewrite) |
|---|---|---|
| Parallel command buffers (A1) | regressed (encode already hidden), reverted | `b1256d5` |
| nt==1 matmul full-block matvec rewrite | at bandwidth floor, not integrated | — |
| store_kv_both / residual_rms_norm fusion | no gain, reverted | — |
| naive 1-kernel attention (classic single-pass) | 4.80 vs split 4.15 ms | — |
| f16 KV as default | ~3 % slower (0.5B) | `387d612` (kept opt-in) |
| Q5_0 full vectorization | only +2.6 % matmul | — |
| broadcast-GEMM for prefill attention | 2D GEMM can't produce per-head 3D scores | — |

### 5.4 Stale data tables (do not cite)

The following come from 2026-08-01/03 early measurements with different calibers
(blended t/s vs pure decode; old llama baseline), **for historical cross-check
only**:
- "Q4_K_M/Q5_K_M prefill 7.3×" (35-token table): before the non-Q4_0 GEMMs
  existed; now filled in.
- "decode short ~187 / long ~86 t/s" (KV-growth table): before split attention.
- "pure decode 2.0× / 3.2×" early gap: now 1.1-1.4× (§1.1).

### 5.5 flash attention: llama.cpp vs minfer — detailed kernel comparison (reference for §3.3)

> Line-by-line structural comparison behind the §3.3 ~7-10× attention gap
> (minfer split attention 42.8 µs/layer vs llama flash ~4-6 µs/layer at
> nkv=430). Source: llama `kernel_flash_attn_ext_vec` (ggml-src/metal/kernels/),
> llama dispatch (ggml-metal-ops.cpp:2959), minfer `kernel_gqa_attn_partial_f32`
> (src/metal/kernels/kv.metal), `_f16` (:3127), `kernel_gqa_attn_combine_f32` (:3243).

#### A. Overall design

| | llama `kernel_flash_attn_ext_vec` | minfer `partial + combine` |
|---|---|---|
| kernels/layer | **1** (nwg cross-TG reduce built in) | **2** (partial + combine) |
| per-TG scope | 1 query × 1 head, whole KV loop inside the kernel | 1 query × 1 KV-head × 1 chunk |
| KV parallelism | **32 workgroups each sweep a KV slice** (stride `NWG*NSG*C`), online-softmax partials → temp buffer + a 2nd reduce kernel | `n_chunks` chunks, partials → combine kernel |
| threads/layer (0.5B decode) | grid (1, 14, 32), 32 threads/TG → **14×32 = 448** | grid (1, 2, n_chunks), 32×gqa=224 threads/TG → 448×n_chunks |
| KV read | `half4`/`float4` direct from global (f16 cache), no explicit shmem staging | explicit KV-tile stage into threadgroup shmem per 32-row tile |

> Key: the **cross-TG reduction idea is identical** on both sides (online
> softmax partials + a combine pass). All the difference is **inside a single
> threadgroup**.

#### B. Inside one threadgroup — the core gap

**llama** (dk64 template: `NE=2, NL=16, C=32`, 32 threads = 2 rows × 16 cols):

```
QK^T:  for cc in 0..C/NE:                 // 16 cache columns per simdgroup
         for ii in 0..DK4/NL:             // 16 float4 dots
           mqk[cc] += dot(pk4[..], pq4[..])
         reduce = simd_shuffle_down ×5 + simd_shuffle   // ← NO threadgroup barrier
```

- QK^T accumulates in registers `mqk[]`; the reduction is `simd_shuffle_down`,
  where 16 lanes of ONE simdgroup merge via pairwise shuffles. **No threadgroup
  barrier is needed.**
- Softmax update: `M = simd_max`, `S = S*ms + simd_sum(vs)` (the same simd
  reduces).
- PV: `lo[ii] += float4(pv4)*float4(sst)` register accumulate +
  `simd_shuffle_down` reduce.
- **Only 2 `simdgroup_barrier` per tile** (QK→softmax, softmax→PV), and they are
  simdgroup-level, much cheaper than threadgroup-level.
- KV is read straight as `half4` from global; this relies on HW cache and
  barrier-free pipelining.

**minfer** (partial kernel, 224 threads/TG = 7 simdgroups × 32):

```
per 32-row tile:
  1. all threads stage the KV tile into threadgroup shmem (k_tile4/v_tile4)
  2. threadgroup_barrier                          // ① make data visible
  3. each lane does one row's QK^T:
       dot = 0; for d4: qv = qhead4[d4]*kj4[d4]; dot += qv.x+qv.y+qv.z+qv.w
       batch_mx = simd_max(dot); online-softmax (corr, acc4 *= corr)
  4. threadgroup_barrier                          // ② before reusing shmem
```

Gap sources:
- **After every QK^T reduce and before every PV accumulate, llama only needs
  simd-level shuffles; minfer must use `threadgroup_barrier`.** Its 32 rows are
  processed serially by the same simdgroup's lanes (`for j0` loop, tile_sz=32),
  while different lanes of the 224-thread TG handle different heads (gqa=7).
  Result: **2 global barriers per tile, 28/layer at nkv=430**, and each barrier
  stalls the whole TG to the slowest lane.
- llama's 16-column reduce stays inside one simdgroup (32 threads), with **zero
  cross-simdgroup sync**.
- minfer's `acc4` is register-accumulated but serialized by the barrier
  sequence; llama's `mqk/lo` register accumulation pipelines through the shuffle
  chain.

#### C. Why the gap is ~7-10× and not smaller

Of minfer's 42.8 µs/layer (nkv=430), the **28 threadgroup barriers + per-tile
shmem stage-in/out** dominate. A barrier makes all 224 threads wait, while each
32×64 tile does only ~2048 MACs, so sync overhead swamps the work. llama's simd
reductions drop sync to near zero, and `half4` reads with no shmem staging keep
the memory pipeline unbroken.

#### D. Port (option C) — actual change surface

For Qwen2.5-0.5B (hd=64, nh=14, nk=2, gqa=7, nt==1 decode):

1. **KV-layout check (prerequisite) — DONE 2026-08-14, PASS**: llama's K/V
   physical layout IS `[nkv][nk*hd]` (all KV heads packed in dim0 of the cache
   tensor, token stride `nk*hd`), and the flash kernel reads it with
   `nb11 = nk*hd*elem` (token), `nb12 = hd*elem` (head), `ns10 = nk*hd` — the
   same indexing minfer already uses (`k + ki*stride_kv + hk*hd`,
   `stride_kv = nk*hd`). **No cache rework needed**; the host passes the
   stride args mirroring minfer's layout (`nb10 = elem, nb11 = nk*hd*elem,
   nb12 = hd*elem, ns10 = nk*hd`). Evidence chain in §3.3.
 2. **Single-kernel rewrite — DONE 2026-08-14**: fixed `DK=DV=64, NE=2, C=32,
    NSG=1` (0.5B/7B decode dims), dropping llama's function-constant system
    (hardcoded constants; `n_chunks` is the host-tunable grid depth instead of
    llama's fixed NWG). Shmem uses `sq4 + ss + so4`, with no `sm[]` because the
    mask is inlined. QK^T/PV use float4, `simd_shuffle_down(8,4,2,1)` and a
    `simd_shuffle(·, NL*ty)` broadcast (the reduce routes the full-head sum to
    lanes 0/16).
 3. **Cross-TG reduce — DONE**: reuse minfer's existing combine kernel. The
    flash kernel writes the same `{M, S, O[hd]}` partials (strided C=32-block
    chunking, interchangeable with the split's contiguous chunking).
 4. **isolation tests — DONE**: `tests/flash_attn_isolation.rs` (scalar CPU
    reference, multi-nkv including partial/empty chunks, nt 1-2, f32+f16;
    flash-vs-split A/B through the shared combine) plus an end-to-end
    byte-identical A/B (`MINFER_NO_FLASH=1`).
 5. **prefill untouched**: nt>1 keeps the current 3-pass parallel attention.

**Risk points**:
- A KV layout mismatch was the most likely failure; it is **CLEARED**
  (2026-08-14, see D-1 above) and the layout is compatible as-is.
- Moving from function constants to hardcoded constants is NOT a line-by-line
  translation, so shmem offsets must be re-derived (`sgitg*SH` terms are all 0
  for NSG=1, which simplifies).
- `simd_shuffle_down` lane participation needs careful index alignment: NE=2
  uses only the `NE>1`/`NE>2` branches, and `simd_shuffle_down(mqk[cc], 16)`
  folds 16 cols onto lane 0.

### 5.6 Glossary — variables and functions used in this document

> This table covers only this document's variable/function symbols.
> Concept-level terms (quant formats, kernel techniques, methodology) are
> classified corpus-wide in [GLOSSARY.md](./GLOSSARY.md); the ggml layout
> symbols below are also collected there (L2).

> Common (both kernels, GGUF/model dims):

| Symbol | Meaning |
|---|---|
| `n_embd` / `ne` | model hidden size (embedding dim), e.g. 896 (0.5B), 3584 (7B) |
| `n_head` / `nh` | number of query heads, e.g. 14 (0.5B), 28 (7B) |
| `n_kv_embd` | KV cache head dim (`hd_kv`), e.g. 128 (0.5B); may differ from `n_embd` |
| `hd` / `hd_kv` | attention head dim: `n_embd/n_head` (64 for 0.5B) and KV head dim |
| `gqa` | group size = `nh/nk` (e.g. 7 for 0.5B) — GQA heads share a KV head |
| `nk` | number of KV heads (`n_head_kv`), e.g. 2 (0.5B) |
| `nkv` | number of KV cache positions (context length so far) |
| `nkt` | total KV cache capacity (max positions) |
| `nt` | number of tokens in the batch (prefill nt>1, decode nt==1) |
| `nqt` | number of query tokens (prefill) |
| `od` | output dim of a matmul (rows of the weight) |
| `id` | input dim of a matmul (cols of the weight) |
| `nf` | FFN intermediate dim (gate/up/down) |
| `positions` | per-token KV position array; `nkv = positions[t] + 1` |
| `max_pos` | largest position used so far |
| `n_chunks` | split-attention chunk count (`MINFER_ATTN_CHUNKS`, adaptive) |
| `Bc` | KV tile size in rows (32) used by the minfer attention kernels |
| `n_layers` / `n_layer` | transformer layer count (24 for 0.5B, 28 for 7B) |
| `Q4_0`/`Q4_K`/`Q5_0`/`Q5_K`/`Q6_K`/`Q8_0` | GGUF weight quant types (see §Quantization in AGENTS.md) |

> llama `ggml` tensor/strided-layout args (used in flash/matmul kernels):

| Symbol | Meaning |
|---|---|
| `ne00..ne33` | tensor dimensions: `ne0x`=dim0(dims of x-th src), `ne1x`=dim1, `ne2x`=dim2, `ne3x`=dim3 |
| `nb10..nb33` | byte stride of each dim for src1 (`nb10`=elem stride in bytes, `nb11`=row/token stride, etc.) |
| `ns10` / `ns20` | `nb11/nb10` and `nb21/nb20` — element count per head/row/token (used as the flash KV inner-loop stride) |
| `ne11` | KV cache length dim (`nkv`) in flash-attn args |
| `ne12`/`ne13` | KV head dim2/dim3 (GQA heads, batch) |
| `nwg` | number of workgroups (32 for flash vec, each sweeps a KV slice) |
| `nsg` | simdgroups per threadgroup (flash vec: 1; blk: 4-8) |
| `NWG`/`NSG` | function-constant copies of `nwg`/`nsg` inside the kernel |
| `NE` | columns per simdgroup in a flash tile (dk64: 2) |
| `NL` | lanes per column = `NW/NE` (dk64: 16), `NW` = 32 (simd width) |
| `C` | flash tile columns (32), `SH = 4*C` shared memory per simdgroup |
| `DK`/`DV` | flash key/value head dims (dk64/dv64 templates; Qwen2.5-0.5B: 64/64) |
| `DK4`/`DV4` | `DK/4`, `DV/4` (float4 element count) |
| `PK`/`PV` | `PAD2(DK,128)`/`PAD2(DV,128)` — padded head dim for shmem |
| `NL`/`NE` | see above (flash vec tile geometry) |

> Metal thread variables:

| Symbol | Meaning |
|---|---|
| `tgpig` | threadgroup position in grid (`.x/.y/.z` = the 3 grid dims) |
| `tiisg` | thread index in simdgroup (0..31) |
| `sgitg` | simdgroup index in threadgroup (0..nsg-1) |
| `simd_max`/`simd_sum` | SIMD (warp) reduction builtins |
| `simd_shuffle_down` | SIMD shuffle reduce (lanes exchange values pairwise) |
| `threadgroup_barrier` | TG-wide memory + execution barrier (all simdgroups) |
| `simdgroup_barrier` | simdgroup-wide barrier (cheaper, single warp) |
| `float4`/`half4` | 4-wide vector types (128-bit / 64-bit) used for SIMD loads |

> minfer kernels (src/metal/kernels/ unless noted):

| Function | Meaning |
|---|---|
| `kernel_gqa_attn_f32/f16` | classic single-pass attention (grid (nt,nk), sequential KV loop) — prefill-past, superseded |
| `kernel_gqa_attn_partial_f32/_f16` | split attention pass 1: online-softmax partials (grid (nt, nk, n_chunks)) |
| `kernel_gqa_attn_combine_f32` | split attention pass 2: merge partials (grid (nt, nh)) |
| `kernel_attn_scores` / `kernel_softmax_attn` / `kernel_attn_output` | 3-pass parallel prefill attention (nt>1, barrier-free) |
| `kernel_store_kv_f32/f16` | KV cache store (f32 or f16 cache) |
| `kernel_q4_0_mm_f32` | Q4_0 prefill GEMM (simdgroup, nt≥16) |
| `kernel_q6_k_f32_matmul` | q6_K matmul (stride-2/float4 layout, decode; was the 3× gap, fixed §3.3) |
| `kernel_mul_mv_q6_K_f32_impl` | llama's q6_K kernel whose layout was ported |
| `kernel_rms_norm_fuse_impl` | llama's fused rms_norm kernel pattern (256-thread port `kernel_rms_norm_f32_256`) |
| `kernel_flash_attn_ext_vec` / `_blk` | llama flash kernels: vec = decode (nb<20, simd-shuffle), blk = prefill (simdgroup_matrix) |
| `kernel_cpy_f32_f16` | copy f32→f16 (used for f16 KV cache) |
| `kernel_get_rows_q4_0` | Q4_0 embedding gather |

> minfer env vars:

| Var | Meaning |
|---|---|
| `MINFER_ATTN_CHUNKS` | override split-attention chunk count |
| `MINFER_CACHE_TYPE` | `f16`/`f32` KV cache override; unset → auto (7B class f16, small f32, #37). `q8_0` (C4, packed) is read on Metal since [#310](https://github.com/yusiwen/minfer/issues/310) via mechanisms A/B; the classic `kernel_gqa_attn_q8_0` family remains the fallback |
| `MINFER_GEMM` | `0` = disable the Q4_0/non-Q4_0 prefill simdgroup GEMMs |
| `MINFER_NO_FUSE_QKV` | `1` = disable fused QKV/FFN-gu decode matmuls |
| `MINFER_SPLIT_CB` | `N` = split the decode into N command buffers |
| `MINFER_TIMING` | `1` = per-category decode GPU timing split |
| `MINFER_TRACE` | `1` = record per-dispatch labels (GPU hang debug) |