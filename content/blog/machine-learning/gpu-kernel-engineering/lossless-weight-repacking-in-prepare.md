---
title: "Lossless Weight Repacking in prepare(): Same Bits, Better Seats"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How to spend the Open Kernel Challenge's untimed 300-second prepare() call: Marlin tiles, gate and up interleaving, scale placement, bit-exact compression, and the round-trip test the judge will not run for you."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "nvfp4", "weight-repacking", "marlin", "bf16", "h200", "quantization", "muse-spark-open"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 13
---

A checkpoint is written for the person who saves it. Rows in order, columns in order, scales in their own tensor. A kernel wants something else: the exact bytes one thread needs, next to each other, in the order it will consume them, with as little decoding as possible. Someone has to do the rearranging. The only question is whether it happens on every call or once.

The [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded), whose serving track closed on November 19, 2026, answered that question generously. Four of its five kernel problems called your `prepare(weights)` once, untimed, for up to 300 seconds, before any scored call. Whatever it returned came back as `state` on every call to `kernel_fn`.

![Codes and scales sit in two separate buffers in checkpoint order, then prepare moves them once into one contiguous record that every timed call reads](/imgs/blogs/lossless-weight-repacking-in-prepare-1.webp)

The diagram above is the mental model. Think of a restaurant kitchen: the delivery arrives in the supplier's boxes, and before service someone sorts it into the trays each station reaches for. Nobody is allowed to swap the ingredients. They are allowed to decide where everything sits.

This post is about how far that sorting can go, where the format itself stops you, and how to prove you changed nothing.

## 1. What "lossless" means here

The rule in the task sheets is short: repack the weights, compress them losslessly if you like, "but don't store them at a different precision: NVFP4 weights stay NVFP4 and BF16 weights stay BF16, or smaller, losslessly." The site's general rules add that you may not change their values. Dequantizing inside the kernel is fine. The router is the one exception: its FP32 weights may run as a BF16 high plus low pair, for reasons covered in [the router is the precision trap](/blog/machine-learning/gpu-kernel-engineering/the-router-is-the-precision-trap).

It helps to split the word into three levels:

| Level | Test | Example | Allowed? |
| --- | --- | --- | --- |
| Bit-exact | unpacking returns the original bytes | tiling, interleaving, BF12 | yes |
| Value-exact | every weight decodes to the same real number | storing a scale in another 8-bit encoding | yes, in our reading |
| Close enough | output passes the tolerance | rounding scales to fewer bits | no |

The third row is where people fool themselves. The judge has a tolerance: 1.5% relative L2 error on `muse_moe_w4a16`, for example. Passing it is necessary, and it is not permission. The organizers said they would read top submissions by hand and remove any that "compute at lower precision than the rules allow".

A useful surprise: stock SGLang is not bit-exact either. Its Marlin preparation casts each expert's FP32 global scale to BF16. With the weight generator's formula, the global scale is about ${3.8546 \times 10^{-5}}$, and the nearest BF16 value is 0.20% away. I simulated one full-size synthetic expert (32 tokens, FP32 math, NumPy) and that rounding moved the output by 0.058%. Almost all of it came from the gate/up matrix. The error on the down matrix nearly vanished ($4.6 \times 10^{-7}$), because the RMSNorm after each expert divides out any constant factor.

So the baseline spends a little of the error budget. I would not copy that choice. An FP32 global scale costs 4 bytes per matrix. Keep the budget for things you cannot avoid, such as BF16 activations (see [accumulation error and tolerance budgets](/blog/machine-learning/gpu-kernel-engineering/accumulation-error-and-tolerance-budgets)).

## 2. What Marlin's repack actually does

The baseline for the expert problem uses Marlin, a kernel family built around repacked 4-bit weights. Its repacker is worth reading closely because it shows what a layout is *for*.

Marlin cuts the weight matrix into tiles of 16 elements along K (the input dimension) by 64 along N (the output dimension). At 4 bits each that is 512 bytes. Inside a tile, each 32-bit word holds eight codes. You might expect eight neighbours. You get this instead:

![A 16 by 16 corner of a Marlin tile with eight scattered cells highlighted, and the same eight cells packed into one 32-bit word](/imgs/blogs/lossless-weight-repacking-in-prepare-2.webp)

Word 0 holds K positions 0, 1, 8 and 9 for N position 0, and the same four for N position 8. That looks arbitrary until you remember who reads it. Marlin multiplies with `mma.sync`, where each lane of a warp must hold specific elements of the operand in its registers. Those four K positions are exactly one lane's fragment. The two N positions feed two separate multiply instructions.

A second shuffle, inside the word, spares the 4-bit to 16-bit conversion some register moves.

Here is that mapping, written from the logic in [SGLang's repack kernel at `a55ab7d5`, the originally announced base](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/jit/csrc/gemm/marlin/gptq_marlin_repack.cuh) as a small host-side model:

```python
import numpy as np

def marlin_slot(k, n):                    # k in 0..15, n in 0..63 -> (word, nibble)
    warp, col, half = n // 16, n % 8, (n % 16) // 8
    row, off = (k % 8) // 2, 2 * (k // 8) + k % 2
    val = 4 * half + off                  # 0..7: position in the thread's list
    lane = 4 * col + row
    return 4 * lane + warp, [0, 2, 4, 6, 1, 3, 5, 7].index(val)

def pack_tile(codes):                     # uint8[16, 64] of 4-bit codes -> uint32[128]
    out = np.zeros(128, np.uint32)
    for k in range(16):
        for n in range(64):
            w, nib = marlin_slot(k, n)
            out[w] |= np.uint32(int(codes[k, n]) << (4 * nib))
    return out

def unpack_tile(words):
    return np.array([[(int(words[w]) >> (4 * b)) & 15 for w, b in
                      (marlin_slot(k, n) for n in range(64))] for k in range(16)], np.uint8)

codes = np.random.default_rng(0).integers(0, 16, (16, 64), dtype=np.uint8)
slots = {marlin_slot(k, n) for k in range(16) for n in range(64)}
print("slots used:", len(slots), "of", 128 * 8)
print("bit-exact round trip:", np.array_equal(unpack_tile(pack_tile(codes)), codes))
print("bytes before/after:", codes.size // 2, pack_tile(codes).nbytes)
```

```
slots used: 1024 of 1024
bit-exact round trip: True
bytes before/after: 512 512
```

All 1,024 slots are used once. That is the whole definition of a legal reorder: a one-to-one map from positions to positions. Nothing got smaller. What it removed is the shuffling a thread would otherwise do between loading and multiplying.

The scales get their own treatment. SGLang re-encodes each FP8 E4M3 scale into a different 8-bit pattern (a 5-bit exponent and 3 mantissa bits, no sign), which turns into a half-precision number with one shift. I checked the arithmetic on all 127 non-negative finite E4M3 codes and every value survives. That is value-exact.

The catch with Marlin on this GPU is that its layout serves the older instruction. [Hopper's `wgmma`](/blog/machine-learning/gpu-kernel-engineering/hopper-sm90-for-kernel-writers-wgmma-tma-clusters) can take its A operand from registers, but fragments and tile sizes differ. So the first rule of `prepare()` is: **design the kernel's register fragment first, then write the layout that fills it.** Porting someone else's layout ports their instruction choice as well.

## 3. Which moves the format allows

Not every reorder is free. The freedom differs per axis, and NVFP4 makes one axis stiff.

**Rows are free.** Each row of the weight matrix owns its codes and its scales, and produces one output. Move the row and the output moves with it. The best use of that freedom is the expert's gate/up matrix.

In the checkpoint, `w13` has 8,192 rows: 4,096 gate rows, then 4,096 up rows. SwiGLU needs `silu(gate) * up` for the same feature. A kernel that walks tiles in checkpoint order computes the gate for feature 5 in one tile and the up value 4,096 rows later in another. The two meet through memory. In the baseline that is literal: the first GEMM writes a buffer, then a separate `silu_and_mul` launch reads it back.

![In checkpoint order gate row 5 and up row 5 are 4,096 rows apart, while after interleaving in groups of eight they share one 16-row group](/imgs/blogs/lossless-weight-repacking-in-prepare-3.webp)

Interleave 8 gate rows with their 8 up rows and both values land in the same tile, in the same thread's registers. The activation becomes a few instructions in the epilogue. The [serving-track winner's build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) did exactly this. The repack did not remove weight bytes. It removed an activation round trip and a kernel launch.

**Columns move in blocks of 16.** Along K, sixteen consecutive codes share one scale. Move a whole block along with its scale and the numbers are intact. Move a single code into another block and it silently picks up a different scale.

![Swapping two whole blocks with their scales is legal, while moving one code of value 3 from a block with scale 128 to one with scale 96 changes its product from 384 to 288](/imgs/blogs/lossless-weight-repacking-in-prepare-4.webp)

There is also a run-time bill. If you permute K, the input `x` must be permuted to match on every timed call. For `w13` that input arrives fresh each time, so K permutations are rarely worth it. For the down matrix `w2` the input is the intermediate you just produced, so you control its order. You can write the intermediate in whatever block order `w2` prefers, at no extra cost, as long as features stay in groups of 16.

**Matrices can be fused.** The codes and scales of one tile are usually needed at the same instant, yet they ship as two tensors. Placing them back to back turns two loads with two address calculations into one bulk copy. The winning build used records of one 256×256 weight block: 32,768 bytes of codes followed by 3,072 bytes of scales. One record is one asynchronous load, and one slot in the [producer's ring buffer](/blog/machine-learning/gpu-kernel-engineering/warp-specialization-producer-consumer-pipelines).

| Move | Legal when | What it buys |
| --- | --- | --- |
| Permute rows | outputs are un-permuted or consumed in the new order | gate and up in one tile |
| Permute K blocks | scales travel along, and `x` matches | intermediate order for `w2` |
| Shuffle inside a block | the fragment expects that order | no register shuffles |
| Put scales beside codes | always | one bulk load per tile |
| Pre-arrange bits in a word | the map is invertible | cheaper decode |

On the last row: bits inside a word are also just positions. The winning build stores FP4 codes under an invertible XOR transform, so that a shift and a mask drop each code directly into BF16 bit positions. How that decode works belongs with [NVFP4 on a GPU with no FP4 tensor cores](/blog/machine-learning/gpu-kernel-engineering/nvfp4-on-a-gpu-with-no-fp4-tensor-cores). `prepare()` can afford to spend seconds solving for an encoding that saves nanoseconds.

## 4. Making the bytes fewer

Reordering helps a kernel reach the memory floor. Compression moves the floor itself. At decode sizes these kernels are [limited by bytes, not math](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops), so any byte you delete losslessly is time you can win. The rules allowed it in so many words: "or smaller, losslessly".

![Stacked bars of bits per weight: NVFP4 falls from 4.5 to 4.375 with 6-bit scales, and BF16 falls from 16 to 12.5 with BF12 packing](/imgs/blogs/lossless-weight-repacking-in-prepare-5.webp)

**NVFP4 has almost no slack.** One expert is $3 \times 4096 \times 4096 = 50{,}331{,}648$ weights. At 4.5 bits (4 for the code, 8/16 for the scale) that is 28.31 MB, or 5.90 µs at H200's [4.8 TB/s](https://www.nvidia.com/en-us/data-center/h200/).

The winning build trims the scale to 6 bits. A valid scale between 2 and 448 has an E4M3 byte between `0x40` and `0x7E`, so subtracting `0x40` leaves a number from 0 to 62. The result is 4.375 bits, 27.53 MB, 5.73 µs. That is a 2.8% saving, only 0.16 µs per expert loaded. The same 6 bits also decode more cheaply, which may matter more than the bytes.

Can you go further? In the challenge's generator the codes are uniform over all 16 patterns, so they carry a full 4 bits and cannot be compressed bit-exactly at all. Merging negative zero into zero is value-exact, but its best case is 3.875 bits per code, and only with variable-length codes that a GPU thread cannot index into. The scales carry about 3.7 bits of information each by my estimate from the generator's distribution, against 6 stored. That is another 0.14 bits per weight at most.

**BF16 has a lot of slack.** The dense projections (`muse_bf16_proj`) are 16 bits per weight, and weights in a neighbourhood tend to share their exponent range. The build's BF12 format exploits that. It keeps the low byte verbatim. It replaces the high byte with a sign and a 3-bit "steps below the block's maximum", stores that maximum once per 64 weights, and writes rare outliers in full on a side list. The total is 8 + 4 + 0.5 = 12.5 bits.

On a sample drawn like the challenge's weights (normal, standard deviation $1/\sqrt{8192}$), I measured 10.5 bits of entropy per BF16 value, and about 6 weights in 100,000 needing the side list. So 12.5 bits is within reach of the limit while keeping fixed-size, addressable records.

For `qkv_gate`, 2304 × 8192 weights, the arithmetic is:

$$\frac{37.75\ \text{MB}}{4.8\ \text{TB/s}} = 7.86\ \mu\text{s} \quad\longrightarrow\quad \frac{29.49\ \text{MB}}{4.8\ \text{TB/s}} = 6.14\ \mu\text{s}$$

The first figure is the 7.9 µs floor the task sheet prints for that shape. The second is below it. The printed floor assumes uncompressed weights, so it is not a true speed of light. Lossless compression is one of the few honest ways under it.

These are bounds, not results. The published numbers for BF12 come from its use on the model's two BF16 expert layers: 11 to 21% less time at decode, verify and extend shapes, and 16% *more* time on 16K-token prefill chunks, where decoding competes with the multiply. Compression pays when bandwidth is the limit and costs when compute is. The right design holds both paths and picks by shape, which the rules permit because shapes are not input values.

One temptation runs the other way. A code times its block scale fits BF16 exactly (I checked every pair for scales from 2 to 448), so you could store expanded weights and skip the decode. But the rules say same size or smaller, and at 16 bits one expert takes 20.97 µs to read instead of 5.90. Folding the *global* scale in as well is worse: the product no longer fits, and rounds by up to 0.33% per weight.

## 5. Proving nothing changed

Here is the uncomfortable part. The judge checks your output, not your layout. I broke the layout of that same synthetic expert in several ways and measured the output error.

![Log-scale dot plot of output error for legal and illegal repacks, with one misplaced row landing under the 1.5 percent limit](/imgs/blogs/lossless-weight-repacking-in-prepare-6.webp)

Legal block permutations stay at float noise, around $7 \times 10^{-7}$. Shifting all scales by one block gives 55% error. Dropping a single mantissa bit from every scale gives 11%, so that shortcut is caught as well as forbidden.

Look at the amber row. Give the wrong scales to **one** row out of 8,192 and the error is only 0.6 to 0.75% in three tries. It passes 1.5%. The worst token was off by 3.6%, under the 7.5% per-row limit too. And this was one expert alone. In the real problem a token's output sums several experts, and a rare expert may receive few tokens in any test at all.

An edge-tile bug, the most common kind, looks exactly like this. The dense projection problem had a sharper net, probe rows that read a single weight column back out with a 0.1% limit. The expert problem had no such check in its reference file.

So the round trip belongs in `prepare()` itself. It is free. The following is an illustrative skeleton, not a submission:

```python
import torch

SCALE_LO, SCALE_HI = 0x40, 0x7E          # E4M3 bytes for 2.0 and 448.0

def interleave_rows(t):                   # [E, 2I, ...] gate rows then up rows
    e, n = t.shape[:2]
    halves = t.view(e, 2, n // 16, 8, -1)          # half, group, row in group
    return halves.transpose(1, 2).reshape(e, n, -1)

def deinterleave_rows(t):
    e, n = t.shape[:2]
    groups = t.view(e, n // 16, 2, 8, -1)
    return groups.transpose(1, 2).reshape(e, n, -1)

def prepare(weights):
    lo, hi = 0, 32                        # this GPU's experts under EP8
    codes = weights["w13"][lo:hi].contiguous()
    scales = weights["w13_sf"][lo:hi].contiguous().view(torch.uint8)

    packed, packed_sf = interleave_rows(codes), interleave_rows(scales)
    if not torch.equal(deinterleave_rows(packed), codes):
        raise RuntimeError("w13 codes: repack is not lossless")
    if not torch.equal(deinterleave_rows(packed_sf), scales):
        raise RuntimeError("w13 scales: repack is not lossless")

    small = bool(((packed_sf >= SCALE_LO) & (packed_sf <= SCALE_HI)).all())
    if small:
        packed_sf = packed_sf - SCALE_LO  # now 0..62; bit-pack to 6 bits next
    return {"w13": packed, "w13_sf": packed_sf, "six_bit": small,
            "w13_gs": weights["w13_gs"][lo:hi].float()}
```

Four habits are hiding in it:

1. **Compare bytes, not outputs.** `torch.equal` on the unpacked tensor finds the single bad row that a 1.5% tolerance forgives.
2. **Write the inverse independently.** If pack and unpack share one wrong helper, the round trip still passes. Better still, unpack with the kernel's own decode code.
3. **Test the assumption, then branch.** The 6-bit scale only works in a range. The harness clamps its scales to 8 through 448, so it always holds there. A real checkpoint may contain a zero or tiny scale. Keep the 8-bit path as a fallback.
4. **Synchronous calls are fine here.** `bool(tensor)` would break CUDA-graph capture inside `kernel_fn`. In `prepare()` nothing is captured.

Round-trip tests use the weights you were given, so they also expose the subtle dishonest version: a format tuned to the synthetic generator, like one hard-coded for the narrow scale spread of random weights. It would be lossless on the test and useless on the model. The organizers' stated goal was speedups that can be upstreamed.

## 6. The costs that are not on the clock

**Time.** 300 seconds sounds tight and is not. This GPU's 32 experts are $32 \times 28.31 = 906$ MB, which H200 memory can stream in a fraction of a millisecond. What eats the budget is Python loops over tiles and kernel compilation, and a whole run had 15 minutes with compilation included. Vectorize the repack.

**Memory.** In a kernel problem you can keep two layouts, say one for small batches and one for large, and never notice. In serving you cannot. With 60 NVFP4 expert layers, one copy is $60 \times 906\ \text{MB} = 54.4$ GB of the GPU's 141 GB. A second would take the space the KV cache lives in. Repack in place, one expert at a time, and let one layout serve every shape. The 6-bit scales help slightly: $60 \times 25.2$ MB is 1.5 GB back per GPU.

**Integration.** The serving track forbade changes to weight loading, required patches to be lossless, and capped extra memory at 2 GB per GPU. Repack after loading. After repacking, check the assumptions on every rank so that all GPUs choose the same path.

## When to repack, and when not to

Repack when the kernel shuffles registers, chases two pointers per tile, or spills an intermediate because its partner is in another tile. Repack for size when the kernel is bandwidth-bound and the format has real slack, as BF16 does.

Leave it alone when the kernel is not yet close to the memory floor for ordinary reasons. Check [a profile](/blog/machine-learning/gpu-kernel-engineering/reading-an-nsight-compute-profile) first. If the time goes to stalls on loads, layout and size are your levers. If it goes to launches and barriers, they are not.

## On the board

**Problems:** `muse_moe_w4a16`, `muse_decode_layer` and `muse_prefill_layer` (NVFP4 experts), and `muse_bf16_proj` (dense BF16). `muse_attention_decode` has no weights and no `prepare()`.

**Lever:** gate/up interleaving removes an activation round trip. Scales beside codes remove a load. 6-bit scales cut expert bytes by 2.8%, and BF12-style packing cuts BF16 bytes by 21.9%, which lowers the bandwidth floor itself.

**Rule fence:** same values, same precision or losslessly smaller, with the router's BF16 high plus low pair as the only exception. Nothing derived from `data` may be cached, because every call brings fresh inputs. Passing the tolerance does not make a lossy format legal.
