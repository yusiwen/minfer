# 238 · #1202 — the #862 window bound reaches the Attn node as one scalar (window-bucketed packed-prefill staging plane)

> **Result**: #862 sized the packed causal prefill's f16 staging plane from the host's
> `max(position) + 1` announcement, but recorded it in a per-buffer map keyed by the **positions
> input's node id** and read it back by the `BufRef::id` the CUDA Attn node holds for its positions
> input. A positions input is `DType::I32`, so `assign_backends` puts it on the CPU backend and the
> scheduler stages it into CUDA as a **cross-backend buffer** whose pool id is not the node id
> (observed on Qwen3-0.6B decode: node 1, staged 64). The lookup missed in every rebuilt model
> graph, so the staging plane stayed **arena-sized** instead of window-bucketed. #1202 reads the
> scalar `positions_rows` that `GraphAllocator::fill_input_i32` already announces through
> `note_plane_rows` — the same scalar #1200's replay regime reads — and drops the per-buffer map,
> the `plane_rows_hint` accessor and the id parameter. Causal prefill (`!windowed`) is sized from
> the scalar; an explicit `attn_span`/`kv_map` window is not announced and keeps the arena, exactly
> as the pre-#1202 corpus had it. No kernel, launch site, format, op, default, builder or Metal
> change (`metal=false`); launch sites stay 203. The new allocator-driven gate
> `cuda_prefill_plane_rows_reaches_the_attn_node_through_the_allocator` builds a Q8_0-KV causal
> prefill (`nt 200 > FA_TQ 128`, I32 positions + identity `cells` staged from the CPU), drives it
> through the real `GraphAllocator` + `BackendScheduler`, and asserts the plane is
> `2 * (plane_rows(n_ctx, nt) * nkt * 2)` = **131,072 B** (one 256-row bucket) rather than the
> 1024-row arena's 524,288 B, with the output bitwise equal to the graphs-disabled reference;
> forcing the hint to 0 (the old miss) fails it with `left: 524288, right: 131072`. All 12 attention
> gates (including the direct #862 assertions) pass; the five non-regression controls and the
> 1,912-token q8_0-KV greedy identity pass — two controls missed the ≥0.995 bar in the main window
> by 0.05 / 0.002 points on non-separated rounds and passed fresh clean-window rechecks at
> **0.9965×** and **1.0003×**. Suites GB10 **749 / 0 / 23** (**963 / 0 / 64** all targets), A2000
> **751 / 0 / 24** (**965 / 0 / 65**); real-model gates 35/0 on both configs on both boxes,
> issue162 5/0 (203/203), compute-sanitizer 2/0 with 0 errors. **Commit**: PR [#1205](https://github.com/yusiwen/minfer/pull/1205) merged as `ae3be56e` (rebase): code + tests `590787c3`, fixture `6c4c5efa`, docs `e9e49563` + anchor fix `ae3be56e`.
> **ADR**: none — the staging plane is sized from a host
> scalar the allocator already announces; no format, op, default or capability change. **Date**:
> 2026-12-30. **Box**: `dgxspark` (aarch64, GB10 sm_121, CUDA 13.0) for the A/B, controls and suites;
> `nuc11btmi7` (x86_64, RTX A2000 12 GB sm_86, CUDA 12.8.93) for the A2000 suite. **llama.cpp**:
> `ca3d5a3e1`. **Issue**: [#1202](https://github.com/yusiwen/minfer/issues/1202); follow-ups to
> [#862](https://github.com/yusiwen/minfer/issues/862) and
> [#1200](https://github.com/yusiwen/minfer/issues/1200) (record [237](./237-attn-split-live-sibling.md)).
>
> [← 237 · host nkv regime](./237-attn-split-live-sibling.md) · [Index](./index.md)

## 1. Background — the window-bounded plane whose bound never arrived

Record [117](./117-c4-packed-q8-kv-window-plane.md) (#862) made record 116's once-per-layer packed
prefill staging pass allocate a **window-sized** plane instead of an arena-sized one. The scratch
was `arena_rows × nkt × 2 B` per K/V (16 MiB at `n_ctx` 4096 and hd 128, 128 MiB at 32 768), while
the kernel only ever stages rows `0..max(position)`. The host holds `max(position) + 1` at
`GraphAllocator::fill_input_i32` — the one place positions become graph data. #862 therefore
recorded it through `CudaBackend::note_plane_rows(id, rows)`, and the `Op::Attn` prefill arm read
it back with `plane_rows_hint(bound_buf.id)`.

`id` and `bound_buf.id` are different numbers in a model graph. `positions` is `DType::I32`, and
`cuda_backend::supports_op` accepts F32 only, so `assign_backends` puts the input on the CPU
backend and the scheduler stages it to the CUDA Attn node as a cross-backend buffer
(`cross_input_ready` → `alloc_fresh`). The CUDA node's `in_bufs[2]` is that staged copy's pool
buffer id (observed on Qwen3-0.6B decode: positions node id 1, staged `bound_buf.id` 64), not the
input node id #862 had keyed. The lookup therefore returned 0 on every rebuilt model graph, and
`plane_rows(region_rows, 0)` fell back to the arena, the pre-#862 sizing. The #862 tests passed
because they call `note_plane_rows` with the very buffer id they then pass as the Attn input.

#1200 had already hit the same mismatch while implementing the host nkv regime (record
[237](./237-attn-split-live-sibling.md) §1): the regime reads the **scalar** `positions_rows` that
`note_plane_rows` also sets, refreshed by every positions fill and read by the replay path. #1202
was filed then (#1202) and fixes the #862 consumer the same way.

## 2. Design and implementation

- **`src/graph/cuda_backend.rs`** — `CudaBackend::note_plane_rows(&mut self, rows: usize)` sets
  `positions_rows` only; the per-buffer `plane_rows: HashMap<usize, usize>` field and the
  `plane_rows_hint(buf_id)` accessor are removed (the map had no other consumer). The `Op::Attn`
  prefill arm computes `let hint = if windowed { 0 } else { self.positions_rows };` and
  `plane_rows(region_rows, hint)`: causal prefill gets the announced window, an explicit
  `attn_span`/`kv_map` window keeps the arena. `positions_rows` carries one doc block naming both
  consumers (#862's plane and #1200's replay regime). `decode_attn_regime` is unchanged.
- **`src/graph/alloc.rs`** — `fill_input_i32` drops the node-id lookup and calls
  `cb.note_plane_rows(rows)` directly; the comment now says why the announcement is a scalar.
- **`src/graph/cuda_backend/tests/attention.rs`** — the four direct call sites that announce a bound
  call the new signature (`note_plane_rows(nt)`, `(hint)`, `(pos + 1)`, `(0)`); new allocator-driven
  gate below.
- **No kernel or launch change**: every launch site, launch count, KV layout, format, op vocabulary,
  default and builder is untouched; `metal=false`; the launch-sites fixture stays at 203 sites.

The staging instruction itself (`dequant_kv_q8_0_f16`, `src/cuda/kernels/attention_prefill.cu`)
still trims the grid to the device-side `bound[nt - 1] + 1`; the host bound only sizes the plane.
`plane_rows(region_rows, hint)` still buckets the hint to 256 rows and caps it at the region.

## 3. Tests and mutations

- **`cuda_prefill_plane_rows_reaches_the_attn_node_through_the_allocator`** (new, device): a Q8_0-KV
  causal prefill graph (hd 64, `nh 4`, `nk_h 2`, `nt 200` > `FA_TQ 128`, `n_ctx 1024`, an I32
  `positions` 0..199 and the model graph's `cells` input filled with the identity map) built through
  `GraphBuilder`, assigned by `BackendScheduler`, allocated by `GraphAllocator` (global graphs on and
  off) and driven through `fill_input` / `fill_input_i32` + `sched.execute`. Every F32 input is
  forced to the CPU as well, so the whole compute body is one CUDA split and all five inputs arrive
  through the scheduler's cross-backend staging — the path that gives `positions` a staged buffer
  id different from its node id. Asserts: output bitwise equal to the graphs-disabled reference;
  output not all zero; `kv_stage_bytes_for_test() == 2 * (plane_rows(n_ctx, nt) * nkt * 2)` =
  131,072 B (256-row bucket) and strictly below the 1024-row arena's 524,288 B.
- **Canary / mutation**: replacing `self.positions_rows` with `0` in the consumer (the old
  per-buffer miss) fails the new gate with `left: 524288, right: 131072` (log
  `~/.cache/minfer/1202/logs/mutation-hint0.log`); restored source is green. Both pre-existing #862
  direct assertions (`cuda_q8_0_fa_prefill_attention_parity`: window-bounded plane, budget refusal
  fallback, staged vs per-tile bitwise) still pass, as do all 12 tests in the attention module.
- The test count moves by +1 (`test`-only; no production symbol): 749 engine-lib tests on GB10 and
  751 on A2000.

## 4. Clean-window controls and identity

No gain is claimed: the change sizes one cached scratch allocation and adds no kernel or work to the
critical path. The pre-registered bars (issue #1202, 2026-12-30) were **non-regression ≥ 0.995** on
five GB10 control cells. The GB10 clean window (`~/.cache/minfer/1202/bench-gb10-final/`, 12:31:42–12:36:12,
page cache dropped, GPU idle, 5 strict alternating rounds × 3 reps, `n_ctx 4096`, zero
optional-plane skips; baseline = master `c2abc93d` tree binary
`175a2710e7356808b843eb1108f443a970181c305cb5dc8fb6ec22d0a3f7de6e`, candidate = this branch's
`ce253b7fff76478eb1987b358f0eb3fcc25647b8da04ef0c30a3118a3f9363f1`):

| cell | baseline | candidate | ratio | llama.cpp | cand/llama |
|---|---:|---:|---:|---:|---:|
| `gb10-1202-06b-q80-pp512` (f16 KV; staging unused) | 29,140.88 | 29,617.65 | 1.0164× | 24,269.47 | 1.2204× |
| `gb10-1202-06b-q80-pp512-q8kv` (q8_0 KV; staging used) | 27,267.40 | 27,117.42 | 0.9945× | 24,502.70 | 1.1067× |
| `gb10-1202-06b-q80-pp2048-q8kv` (q8_0 KV, depth) | 26,623.42 | 26,489.67 | 0.9950× | 22,774.99 | 1.1631× |
| `gb10-1202-06b-q4km-pp512` (f16 KV) | 32,730.13 | 32,816.74 | 1.0026× | 23,986.04 | 1.3682× |
| `gb10-1202-06b-q80-tg128-q8kv` (q8_0 KV decode) | 294.60 | 293.85 | 0.9975× | 290.50 | 1.0115× |

Bar verdicts: three cells passed in the main window. The two q8_0-KV prefill cells **missed the
≥ 0.995 floor**: `pp512-q8kv` at 0.9945× (−0.55 %, by 0.05 points) and `pp2048-q8kv` at 0.9950×
(−0.50 %, by 0.002 points), both **non-separated** and both with the per-round ratios crossing 1
(0.9856/1.0077/1.0020/0.9900/0.9962 and 0.9878/0.9862/1.0065/1.0060/1.0008; the baseline arm ran
fast in rounds 1–2 and the candidate arm in rounds 3–5). The f16 prefill control, whose path does
not touch the changed code, read **1.0164×** in the same window, so the window's drift is larger
than either miss. Fresh clean-window rechecks of the two missed cells (each with its own page-cache
eviction; logs `~/.cache/minfer/1202/recheck-*/summary.json`):

| recheck cell | baseline | candidate | ratio | llama.cpp | cand/llama |
|---|---:|---:|---:|---:|---:|
| `gb10-1202-06b-q80-pp512-q8kv` | 27,343.50 | 27,248.22 | **0.9965×** | 24,536.76 | 1.1105× |
| `gb10-1202-06b-q80-pp2048-q8kv` | 26,358.56 | 26,365.98 | **1.0003×** | 22,692.25 | 1.1619× |

Both rechecks pass with `bar_misses: 0` and zero plane skips; like record 233's 7B Q8_0 recheck, the
main-window miss is recorded, not rounded away.

**Greedy identity** (`.../identity/`): `gb10-1202-06b-q80-1912x20-identity-1202` — Qwen3-0.6B
Q8_0, `MINFER_CACHE_TYPE=q8_0`, prompt `tests/fixtures/bench/identity-1900.txt` (sha256
`8033bb7d…`, 1,912 tokens → the prefill takes the staging path at depth), 20 greedy tokens — is
**identical** across baseline, candidate and candidate `MINFER_NO_CUDA_GRAPH=1`: output sha256
`1d2c3fddba39fe7f09e72ce529d0cf47fff1a386f889051639bd8dd06479192d`, 1,912 prompt tokens, exit 0.

**What the allocator path now allocates** (one scratch per stream, `2 × kv_rows × nkt × 2` bytes,
`kv_rows = min(ceil(nt / 256) × 256, n_ctx)`, `nkt = n_head_kv × hd`):

| model | nkt | arena at `n_ctx` 4096 | `pp512` | `pp2048` | arena at `n_ctx` 32768 |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B / Qwen3-4B / Qwen2.5-14B | 1024 | 16 MiB | **2 MiB** | 8 MiB | 128 MiB → **2 MiB** |
| Qwen2.5-7B | 512 | 8 MiB | **1 MiB** | 4 MiB | 64 MiB → **1 MiB** |
| Qwen2.5-0.5B | 128 | 2 MiB | **0.25 MiB** | 1 MiB | 16 MiB → **0.25 MiB** |

Before this change the allocator path allocated the arena column for every rebuilt graph; the
direct-kernel tests that called `note_plane_rows` with the right id were the only place it did not.
The claim is an allocation claim: it is made by the gate above, not by a throughput number.

## 5. Verification — suites, sanitizer, A2000

- **GB10**: `scripts/cuda_test.sh --no-fail-fast` — 15 targets, engine lib **749 / 0 / 23**, all
  targets **963 / 0 / 64** (CLI bin 168 / 0 / 35, integration 46 / 0 / 6); `MINFER_TEST_ISSUE162=1`
  **5 / 0**, launch-return audit **203 / 203** sites; `compute-sanitizer --tool memcheck` on the new
  gate (1 / 0) and on `cuda_q8_0_fa_prefill_attention_parity` (1 / 0) — **2/0, 0 errors** on both;
  real-model gates **35 / 0** on 0.5B and Qwen3-0.6B Q8_0; non-CUDA `cargo check` (default-features
  tests, `--no-default-features`, `minfer-cli`) green; `rustfmt` 1.97.1 and `git diff --check` clean;
  dead-code oracle cpu/cuda PASS with 0 additions.
- **A2000** (nuc11, CUDA 12.8.93, A2000 UUID pinned; logs `~/.cache/minfer/1202/a2000-logs/`):
  release build rc 0, binary sha256 `bb18a7ec29d1335462157de0ae39ae50727d3c62e6b0f973fd1024384987d9b8`; CUDA suite 15 targets, engine lib
  **751 / 0 / 24**, all targets **965 / 0 / 65**; the new gate 1 / 0; issue162 5 / 0 and 203 / 203;
  real-model gates 35 / 0 on both configs. nuc11's main worktree was left untouched.
- **Docs**: all doc gates green (links, hashes, line anchors 0 missing, counts, includes, copies,
  citations, pins, anchor drift 0 stale, status, baselines, book build/links/coverage, figures
  `--strict`, ADR, env vars, support matrix, dead code oracle, source layout, `git diff --check`);
  69 shifted anchors repointed; the ten walkthrough verification pins moved to the code commit.

## 6. Docs, ledger and scope

Record 238; `cuda_optimization_steps/index.md` and `SUMMARY.md`; README window list (thirteen GB10
windows; record 238 contributes prefill controls only). `CUDA_OPTIMIZATION.md` §0 row `C4 #862 L1`
gained the D3-4 L1b wording (the regime reads the same scalar) and a note on the record-117 row;
walkthrough 15 now says the scalar is the #862 channel in the #1200 paragraph and has the repaired
`execute_node` include ranges; walkthrough 07's `fill_input_i32` note says the positions fill
announces the bound as a scalar; `TEST-BASELINES.md` + `scripts/test-baselines.toml` moved to GB10
749/963, A2000 751/965. No decode row, no README performance row and no claim changed: the
promoted numbers are the same-window controls above.

## 7. Follow-ups and lessons

- **#1202 closed** by this record; **#862**'s window-sizing claim now holds on the allocator path,
  not only in direct kernel drivers. No new issue was needed.
- **One announcement channel.** A host bound that both a capture-identity check and an allocation
  size depend on should be one scalar refreshed before every forward (here `positions_rows`), not a
  map keyed by an id the consumer never sees. A per-buffer key is only correct when producer and
  consumer are in the same backend's buffer-id space; a CPU-assigned input is not.
- **Windowed attention still keeps the arena.** `attn_span`/`kv_map` windows are not announced by
  `fill_input_i32` (their bound is the span data), so they take the pre-#862 behaviour. Bounding
  them would need its own announcement; nothing measured here asks for it.
- **Direct drivers must announce.** A kernel-level test that runs the packed causal prefill without
  `fill_input_i32`/`note_plane_rows` would keep the arena (hint 0) — safe, just not narrowed; a
  stale *smaller* scalar is only possible outside the scheduler path, where every forward fills
  positions first.
- **A memory fix has no throughput bar.** The pre-registered bars were non-regression controls; the
  real gate is the allocation assertion plus its mutation canary. The main window's two 0.05 /
  0.002-point misses on an untouched code path are a reminder that a 5-round prefill control's
  noise floor is ~1 %; both were rechecked clean and recorded as such.

<- [237 · host nkv regime](./237-attn-split-live-sibling.md) · [Index](./index.md) · [CUDA optimization ledger](../CUDA_OPTIMIZATION.md)
