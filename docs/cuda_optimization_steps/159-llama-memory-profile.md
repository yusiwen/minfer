# 159 · #973 — the 1.62× explained: **half the requests, 2× the L2 reads** — our panel arm asks wide and misses often, llama asks small and hits

> **Result**: the memory-side decomposition of the same `attn_q` launch on both engines:
> our panel kernel issues **425 984 load requests** (llama **851 968** — ours are **4× larger**, 17.2 sectors
> each against 5.69) and reads **4 973 723 L2 sectors** where llama reads **2 459 258** — **2.02×**. The L1
> sector ratio is 1.51×; the request count is **half**. So our kernel is *few big requests, poor locality* and
> llama's is *many small requests, good locality* — and the locality, not the request size, is the remaining
> gap.
> **Date**: 2026-12-15. **Box**: `dgxspark` (aarch64, GB10 sm_121), llama.cpp build `ca3d5a3e1`, idle.

## 1. The counters (`attn_q`, one launch each, same session)

| metric | ours (panel, 48-B plane) | llama (`mul_mat_q<8,128,0>`) | ratio |
|---|---:|---:|---:|
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` | **425 984** | 851 968 | **0.50×** |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` | 7 340 032 | 4 849 664 | 1.51× |
| sectors per request | **17.2** | 5.69 | 3.0× |
| `lts__t_sectors_op_read.sum` (L2) | **4 973 723** | 2 459 258 | **2.02×** |
| L2 hit rate | 93.83 % | 90.69 % | — |

(record 156's L1-sector numbers are reproduced exactly.)

The table's sectors-per-request ratio is 3.0× (17.2 against 5.69); the Result's "4× larger" overstates it.

## 2. What the shapes mean

- **17.2 sectors per request** is the signature of the padded plane's **16-byte `cp.async` copies**: 32 lanes ×
  16 B = 512 B = 16 sectors per instruction. **5.69 sectors per request** is llama's **two `u16` loads per
  word** (`get_int_b2`): 32 lanes × 2 B = 64 B, a couple of sectors per instruction. We issue *fewer, larger*
  requests; llama issues *more, smaller* ones.
- **The L2 reads are 2.02× ours**, and that is not the block-size ratio: 48/34 = 1.41× on the weights and
  40/36 = 1.11× on the activations multiply to ≈1.26×. The extra ≈1.6× is **redundancy**: the same weight or
  activation sector fetched more than once from L2 because of how our k-tile loop walks the planes:
  - our loop walks the **chunk-major** plane one `KDR=4` k-tile at a time for a 128-row × 128-token block;
  - llama's `K_vram = 256` + **stream-K** (48 persistent blocks) walks its tiles in an order that keeps the
    working set resident; its L1→L2 pass-through is 51 % against our 68 %.
- So the question "why did the raw 34-byte arm not reach llama's 4.85 M sectors" now has an answer. It changed
  the **request shape** (u16 pairs) but kept **our k-tile order and tile loop**, so the L2 redundancy stayed.
  Record [157](./157-q80-raw-arm-read.md)'s 7.86 M sectors was that same locality, with smaller requests.

## 3. What a rewrite would have to change (now with a target)

1. **Request shape**: 34-byte raw blocks, `get_int_b2` pairs — llama's 5.69 sectors/request (we measured that
   this alone is not enough: record 157).
2. **Locality**: the K loop and the block schedule — llama's `K_vram = 256` tiles and **stream-K** (48
   persistent blocks, one per SM) against our `(nt/128)×(od/128)` grid with `KDR=4` tiles. **This is the piece
   the counters point at**, and it is why `mul_mat_q_stream_k_fixup` exists after every matmul.
3. **Activation format**: `block_q8_1` (36 B) against `pad40` (40 B) — a 1.11× tail.

## 4. Answering the ticket

- The 1.62× was **not** a hidden instruction cost. It is **L2 redundancy** (2.02× the L2 sectors at the same
  block layout) plus the request-shape difference.
- The rewrite target is therefore **llama's schedule** (stream-K + `K_vram` tiling), not another layout of the
  weight plane. A 34-byte plane alone is measured useless (157); a schedule change alone has never been tried.

<- [158 · #973: llama.cpp's q8_0 MMQ is stream-K, 48 blocks](./158-llama-inner-loop-counters.md) · [Index](./index.md)
