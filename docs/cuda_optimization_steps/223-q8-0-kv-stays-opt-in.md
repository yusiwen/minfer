# 223 · #849 — the q8_0 KV selection policy: the packed cache stays opt-in (DECIDED)

> **Decision**: `MINFER_CACHE_TYPE=q8_0` stays an **explicit opt-in**. The device auto policy
> (`graph::kvformat::auto_device_format`: f16 for the 7B class, f32 for small models, f32 on the
> CPU) **never selects q8_0**; no q8_0 arm is added to it. The decision is written in
> `auto_device_format`'s doc comment, in [`docs/KV-CACHE-DESIGN.md`](../KV-CACHE-DESIGN.md) §3 and in
> [`docs/SUPPORT-MATRIX.md`](../SUPPORT-MATRIX.md) / [`docs/USAGE.md`](../USAGE.md), and pinned by the
> extended pure test `the_auto_policy_is_a_pure_function_of_the_dims` (3 devices × 5 shapes, never
> `KvFormat::Q8_0`). Issue [#849](https://github.com/yusiwen/minfer/issues/849) closes on this record.
> **Date**: 2026-12-28. **Boxes**: the numbers below are GB10 (`dgxspark`) and A2000 (`nuc11`) runs
> recorded in [221](./221-hd64-elem-4cell-attention.md), [222](./222-hd128-packed-hybrid.md) and
> [113](./113-c4-packed-decode-metal-fused-epilogue.md); no new measurement was run for this decision.
> **Commit**: code `1e42e0e` (comment + test only; this record and the docs follow in the next commit).

## 1. The question

The KV storage format is a per-engine gate (C4, [ADR-0006](../adr/0006-kv-format-is-a-per-engine-gate.md)),
and the selection policy on top of it is `auto_device_format`. That policy picks **f16** when a
device's `n_layers × n_kv_embd >= 8192` (the 7B class: KV-bandwidth-bound decode), **f32** otherwise
(small models: the 0.5B measured f16 ~3 % slower, dispatch-latency-bound), and f32 on the CPU. It had
no q8_0 arm and could not reach one: a packed cell is selected only by an explicit
`MINFER_CACHE_TYPE=q8_0`. Issue #849 asked whether that exclusion is still right now that the packed
path has been tuned, and gave three branches: write the decision down (opt-in stands), add a q8_0
arm to the auto policy (an ADR), or close as wontfix. It also required a pure-function test either way
and a note in the docs that a reader who sets nothing will see.

## 2. The evidence, one row per axis

| axis | q8_0 vs f16 | source |
|---|---|---|
| region size | **1.88× smaller** (3.76× vs f32) | C4 / record 107 |
| hd 128 decode, KV depth 2048 (Qwen3-0.6B Q8_0) | **q8_0 6.7 % faster**: throughput 1.0666×, latency 0.9376× (baseline 0.9758× / 1.0248×) | #848 formal window, record 222 §5.2 |
| hd 64 decode, KV depth 2048 (Qwen2.5-0.5B Q4_K_M) | **q8_0 1.8 % slower**: latency 1.0181×, throughput 0.9822× (the ratio moved 0.964× → 1.018×) | #851 formal window, record 112 dated note / record 221 |
| empty-KV decode (Qwen3-0.6B Q8_0, tg128) | q8_0 1.8 % slower at baseline, 2.5 % slower after (throughput 0.9823× / 0.9750×) | record 222 §5.2 |
| prefill, hd 64 at 2k / 8k | **1.0102× / 1.0380× latency** (packed FA staging) | record 115 |
| prefill, hd 128 at pp2048 | **1.0460× latency** (throughput 0.9561×) | record 222 §5.2; record 116 |
| Metal decode (hd 64 -p8/-p2048; hd 128 -p8/-p2048) | packed slower: residual 1.041× / 1.068× and 1.066× / 1.002× after the #844 fused epilogue (pre-fusion 1.20× / 1.10×) | record 113 (#844) |
| CPU | packed-vs-f16 **unrecorded** (f16 resolves to f32; a 3-round `--backend cpu` gate would be needed first) | #849 notes |

The pattern is not a universal win: q8_0 is ahead only on **long-depth CUDA decode at hd 128**, behind
on hd-64 depth, behind on both prefill routes, behind on both Metal classes, and unmeasured on the CPU.
What q8_0 buys unconditionally is **capacity** (1.88× smaller regions), which is a reason to let a
caller choose it, not a reason to change the default for every reader who sets nothing.

## 3. Decision

**Option 1 of the ticket: keep q8_0 opt-in, and say so as a decision.** Concretely:

- `auto_device_format`'s doc comment states the policy and points here; its formula is unchanged
  (f16/f32 only), as is `resolve`'s env matrix.
- `the_auto_policy_is_a_pure_function_of_the_dims` gains the never-`Q8_0` assertion over
  `{Cpu, Cuda, Metal} × {(1, 32), (24, 128), (28, 1024), (80, 1024), (80, 2560)}`, with no new test
  and no count change.
- `docs/KV-CACHE-DESIGN.md` §3 carries the policy paragraph. `docs/SUPPORT-MATRIX.md` and
  `docs/USAGE.md` state that the auto policy never picks q8_0 and that `MINFER_CACHE_TYPE=q8_0` is the
  opt-in. Walkthrough chapters 03 and 14 (which cite `kvformat.rs`) are updated in the same PR.
- No code path, default, env var, plane or launch site changes.

**Why not option 2 (a q8_0 arm in the auto policy)?** A default is a promise made to every reader on
every device and class. The measurements above do not support one: it would slow prefill on all three
devices, slow hd-64 depth decode and Metal decode, and make an unmeasured CPU choice, to gain 6.7 % on
one depth-decode cell. A device- and class-keyed arm (e.g. "cuDNN-style: q8_0 on CUDA at depth, f16 on
Metal") is conceivable, but it changes every reader's output class (q8_0 is a tolerance class, not
bitwise). It would need an ADR and a pre-registered policy A/B, not a silent default. **Why not
option 3 (wontfix)?** Because the exclusion was an unwritten implication, not a bug. The ticket's
first branch (write it down with a test) is the honest close and stops the question reopening every
time the packed path gets a lever.

**Revisit when** one of these holds: a device/class-keyed policy is pre-registered and measured (with
the CPU gate in place); the packed prefill staging stops costing 1–5 %; the Metal read-path residual
(#1153) changes its decode ratios; or q8_0 leads across the classes measured here.

## 4. Verification

- `the_auto_policy_is_a_pure_function_of_the_dims` (extended): the new never-`Q8_0` loop over 3
  devices × 5 shapes; the existing f16/f32 expectations stay. `cargo test --release --lib
  the_auto_policy_is_a_pure_function_of_the_dims` on the GB10 CPU: **1 passed / 0 failed** (583
  filtered out; the full CPU unit row is unchanged, same test, no count move).
- "No silent behaviour change": `auto_device_format`'s formula and `resolve`'s match arms are
  unchanged (diff shows only doc comments + the test), so every existing model class resolves to the
  same format it did before this PR.
- Doc gates green (links, anchors, pins, drift, hashes, includes, counts, baseline ledger,
  build_book, book coverage); `rustfmt --check` (CI's 1.97.1 toolchain) on the two edited Rust
  files.
- #842's four-ratio sentence and records 114/115/116 are the sources of the numbers; #849 closes on
  this record.

## 5. Lessons

1. **A default is a cross-class promise.** A format that wins 6.7 % on one depth-decode cell and loses
   1–5 % on prefill, 1.8 % on another decode class and up to 7 % on Metal is a per-call-site choice, not an
   auto policy. Write the losses in the same table as the wins before deciding.
2. **Unmeasured is not neutral.** The CPU packed-vs-f16 ratio is absent, so a universal default would
   be an untested promise there; the opt-in keeps the missing measurement out of the default path.
3. **Write the exclusion down, with a test.** The old policy was implicit in "there is no q8_0 arm";
   a one-line assertion over the device/shape grid makes the exclusion a stated contract.

← [222 · #848: hd-128 packed Q8_0 decode takes the 4-warp hybrid body](./222-hd128-packed-hybrid.md) · [Index](./index.md)
