# 166 · #977 — the 1.15× gap is **+4.2 M non-rescale instructions**: integer ALU and a per-chunk f16→f32 scale convert

> **Result**: per-instruction dynamic attribution of the same `attn_q` launch on both engines. The **rescale
> math is identical** (I2FP + FMUL + FFMA = **12 589 056** vs llama's 12 582 912, exactly 192 instructions per
> chunk per warp = one I2FP+FMUL+FFMA per output element per 32-k chunk). The +4.21 M difference sits entirely
> in the **non-rescale** part (ours 12 240 896, llama 8 032 256), and there it is **integer address/loop ALU and
> a per-chunk f16→f32 conversion of the A scale**: IMAD +1.39 M, LOP3 +1.22 M, HADD2 +1.06 M, IADD3 +0.86 M,
> ISETP +0.80 M, partly offset by fewer shared/global loads and address adds (LDS −0.72 M, LEA −0.51 M,
> LDG −0.44 M, IADD −0.42 M).
> **Date**: 2026-12-15. **Box**: `dgxspark`, llama.cpp build `ca3d5a3e1`, default configuration.

## 1. Method

Run `ncu --section SourceCounters -o report`, then
`ncu -i report --page source --csv --print-source sass` to get every SASS instruction's **`Instructions Executed`**
(warp-level) for one launch. Sums match `smsp__inst_executed.sum` (24 829 952 / 20 615 168), so the attribution
is complete.

## 2. The whole table (opcode: executed / delta)

| group | ours | llama | delta |
|---|---:|---:|---:|
| **rescale** (I2FP + FMUL + FFMA) | 12 589 056 | 12 582 912 | **+6 144** |
| IMMA (the mma.sync) | 1 048 576 | 1 048 576 | 0 |
| **total** | **24 829 952** | **20 615 168** | **+4 214 784** |
| — non-rescale — | 12 240 896 | 8 032 256 | **+4 208 640** |
| IMAD | 1 970 176 | 578 560 | **+1 391 616** |
| LOP3 | 1 269 760 | 47 360 | **+1 222 400** |
| HADD2 (A-scale f16→f32) | 1 095 680 | 32 768 | **+1 062 912** |
| IADD3 | 1 116 160 | 258 560 | +857 600 |
| ISETP | 860 160 | 61 440 | +798 720 |
| LDSM | 589 824 | 131 072 | +458 752 |
| MOV | 655 360 | 361 344 | +294 016 |
| SHF / CS2R / BRA / S2UR / USHF / ULEA / UMOV / S2R / LDC | | | +~0.95 M |
| LDS | 786 432 | 1 509 376 | **−722 944** |
| LEA | 200 704 | 705 920 | −505 216 |
| LDG | 407 552 | 851 968 | −444 416 |
| IADD | 202 752 | 621 184 | −418 432 |
| STS | 440 320 | 590 208 | −149 888 |
| BSSY / BSYNC / LDCU / NOP | | | −~0.27 M |
| STG | 131 072 | 147 456 | −16 384 |

Per **chunk per warp** (65 536 chunk-iterations): ours **379** instructions, llama **315**; the rescale is 192 in
both, the mma 16 in both → our "other" is **171** against llama's **107**.

## 3. Where the extra instructions are

1. **The A-scale conversion inside the inner chunk loop** — `da_q[j] = h2f(...)` from the packed
   `sda_q` (`d f16 | ssum i16`) per g (8 groups × 2 tokens = **16 HADD2 per chunk per warp** = 1.05 M total).
   llama converts its y-scale far less often (32 768 HADD2 total, 16 per warp once). Pre-converting the scale
   plane to f32 in the staging, using a small shared-memory (smem) array, would remove ~1.06 M instructions
   (−4.3 % of the kernel).
2. **Per-chunk swizzle / loop-control arithmetic** — the hottest block is thirteen instructions
   (5 × IMAD, 4 × LOP3, IADD3, 2 × ISETP, BRA) executed **every chunk** (65 536 times each). That block
   recomputes the smem swizzle address and loop bounds for each k-chunk. Hoisting the chunk-invariant parts into
   the k-tile prologue is the second reduction target.
3. **Our savings** are real but smaller: fewer LDS (llama reads its smem fragments through LDS), fewer LEA/IADD
   addressing ops, and fewer global loads. We use `ldmatrix` (LDSM) more often, while llama uses more scalar LDS.

## 4. Consequence for the plan

The gap is **instruction count**, not memory traffic — record [165](./165-q80-split-plane.md) already showed a
30 % L2 cut with zero wall change. Both engines spend the same 12.6 M instructions on the numeric rescale; the
1.15× gap is the **bookkeeping** the panel kernel wraps around it. The two reduction targets above are concrete
and bit-identical (a float pre-conversion, a hoisted address computation), unlike the memory-plane experiments
of records 157/164/165.

<- [165 · #977 P2: the split weight plane — L2 −30 %, wall flat](./165-q80-split-plane.md) · [Index](./index.md)
