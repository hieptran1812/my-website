---
title: "The FP8 E4M3 KV Cache: Scales and In-Kernel Dequant"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "What E4M3 can and cannot hold, why a per-tensor scale of 1 was the right choice for Muse Spark's cache, how to widen FP8 keys inside a Hopper kernel, and which FP8 mistakes the Open Kernel Challenge judge would and would not catch."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "fp8", "e4m3", "kv-cache", "quantization", "attention", "flashattention-3", "h200", "sglang"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 14
---

The attention problem in the Open Kernel Challenge stored its KV cache in FP8 E4M3, with one scale for all keys and one for all values. In every scored shape both scales were 1. In two of the sixteen tests they were 1/64. That small difference was a trap: a kernel that hard-coded "no scale" would time beautifully and never reach the timing stage.

E4M3 has other surprises. Its scales behave differently than INT8 scales. A careless cast yields NaN instead of a large number. And on Hopper, the conversion instruction you would reach for first does not exist.

![E4M3's range on a log axis, with unit-RMS cache data placed at scale 1 and at scale 1/64](/imgs/blogs/fp8-e4m3-kv-cache-scales-and-in-kernel-dequant-1.webp)

The diagram above is the mental model. E4M3 is a ruler with the same eight marks in every power of two, from $2^{-6}$ up to 448. A power-of-two scale slides your data along that ruler. It does not make the marks finer. All a scale can do is keep data away from the two ends.

The challenge closed on 2026-11-19, so this is written looking back. Format basics live in [FP8 and FP4 inference](/blog/machine-learning/inference-engineering/fp8-and-fp4-inference-what-the-hardware-actually-gives-you) and [KV cache quantization](/blog/machine-learning/inference-engineering/kv-cache-quantization-fp8-int8-and-the-accuracy-cliff). Here we apply them to one kernel.

A note on the numbers. Timings below are derived bounds, not measurements. Error figures come from running the challenge's published `reference.py` on a CPU with PyTorch 2.7.1. CPU and CUDA random generators differ, so these are inputs from the same distribution as the scored cases, not the judge's own. I made one edit, indexing the FP8 cache through a byte view, because PyTorch's CPU backend cannot index that dtype.

## What a byte buys

Under TP8, each GPU holds 2 key/value heads of 64 dimensions. One cached token is therefore 128 bytes of keys plus 128 bytes of values, 256 bytes in all. In BF16 it would be 512.

A full-attention layer over 80,000 tokens reads $80{,}000 \times 256 = 20.48$ MB per request. A sliding layer reads $2{,}048 \times 256 = 0.52$ MB. One decode step runs 16 full layers and 46 sliding ones, so per GPU:

$$
16 \times 20.48 + 46 \times 0.524 = 351.8\ \text{MB per request per step}.
$$

At 32 requests that is 11.26 GB, or 2.35 ms at 4.8 TB/s. The same cache in BF16 would need 4.69 ms.

![Time to read the cache in FP8 and BF16, next to the time for the tensor-core math, for one full layer at batch 32](/imgs/blogs/fp8-e4m3-kv-cache-scales-and-in-kernel-dequant-2.webp)

The second pair of bars matters as much as the first. The attention math is $4 \cdot T \cdot L \cdot 1024$ FLOPs for $T$ total cached tokens and $L$ query tokens. [NVIDIA lists](https://www.nvidia.com/en-us/data-center/h200/) 1,979 BF16 and 3,958 FP8 TFLOPS with sparsity, so half of each when dense.

| Full layer, batch 32, 80K context | Read FP8 cache | BF16 math | FP8 math |
| --- | --- | --- | --- |
| Decode, 1 token | 136.5 µs | 10.6 µs | 5.3 µs |
| Verify, 8 tokens | 136.5 µs | 84.8 µs | 42.4 µs |

At one token the math precision is irrelevant to the floor. At eight tokens, BF16 math takes 62% of the memory time. That fits only if loads and math overlap nearly perfectly. FP8 math needs 31%, which is a far easier target. The bytes argument is in [the roofline post](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops).

## The format, briefly

E4M3 has 1 sign bit, 4 exponent bits with bias 7, and 3 mantissa bits.

| Property | E4M3 | Consequence for the cache |
| --- | --- | --- |
| Largest finite value | 448 | Overflow is reachable if you pick a bad scale |
| Smallest normal | $2^{-6} = 0.0156$ | Below this, precision fades |
| Smallest subnormal | $2^{-9} = 0.00195$ | Below half of this, zero |
| Infinity | none | No soft landing |
| NaN | 2 codes of 256 | What an overflowing cast can become |

Three mantissa bits mean eight values per power of two. On 4 million standard-normal samples the rounding costs 2.65% relative L2. BF16 costs 0.17% on the same data. E5M2, the other FP8, costs 5.28%, double, because it gives up one mantissa bit.

Two facts about the cache content make E4M3 comfortable here. Keys are RMS-normalized per head before they are stored, so a 64-dimensional key has a fixed length of 8 and no single entry can exceed 8 in magnitude. RoPE rotates pairs and keeps that length. Values are raw projection outputs, with a typical magnitude around 1 in the judge's generator.

## The scale is a range knob, not a precision knob

If you come from INT8, you expect the scale to matter a great deal. INT8 has evenly spaced steps, so the scale sets the step size,. A floating-point format carries its own exponent. Multiply the data by $2^k$ and every value moves $k$ binades, landing on the same three mantissa bits as before.

![Relative rounding error against log2 of the scale: flat from 1/64 to 8, rising past 32, NaN below 1/128](/imgs/blogs/fp8-e4m3-kv-cache-scales-and-in-kernel-dequant-3.webp)

The curve is flat from $2^{-6}$ to $2^{3}$: 2.65% or 2.66% everywhere. It only moves at the ends.

- **Scale too large.** Stored values become tiny and sink into subnormals, where mantissa bits vanish one by one. At scale 64 the error is 3.85%, at 256 it is 14.4%, and at 1,024 two thirds of the entries become zero.
- **Scale too small.** Stored values become huge and cross 448. At scale 1/128, 0.029% of samples turned into NaN. At 1/256 it was 7%.

So scale 1 is a good setting, not a lazy default: the key ceiling of 8 leaves 5.8 binades of headroom below 448. SGLang leaves the scales unset for this model.

Scale 1/64 is a well-chosen test. The rounding error is the same, yet everything breaks if you ignore it. It also sits right at the edge. A stored key is $64k$, so the overflow point is $464/64 = 7.25$, while the theoretical key ceiling is 8. Ordinary Gaussian keys never get close: the largest entry in a million random unit-RMS heads was about 5. A key with nearly all its energy in one dimension would overflow.

## The write path: cast like you mean it

The kernel is responsible for writing the step's new keys and values before attending to them. The order in SGLang's baseline is: normalize and rotate, divide by the scale, cast to E4M3, store at `cache_loc`, then attend. A fused kernel has to preserve that dependency, because each new token attends to itself and to earlier tokens in its block.

Three details bite here.

**Overflow behavior depends on who does the cast.** PyTorch's `.to(torch.float8_e4m3fn)` rounds 464 down to 448 and turns anything larger into NaN. The hardware is different: the [PTX manual](https://docs.nvidia.com/cuda/parallel-thread-execution/) makes `.satfinite` mandatory when converting FP16 or FP32 to `e4m3x2`, so out-of-range inputs clamp to 448. A PyTorch prototype and its CUDA port therefore disagree only on outliers. For a KV cache, clamping is what you want. One NaN key poisons the softmax of every later query that sees it.

**Rounding mode is not checked as tightly as you think.** The judge allows 8% relative L2 between your new cache entries and its own. I compared truncation with round-to-nearest on normal samples and got 6.3%, which would pass. But truncation nearly doubles the true error, from 2.65% to 5.12%, and it always shrinks toward zero. The output check would not catch it either, because it compares you against the reference attending to *your* new entries.

**Match the cast to the read.** Divide by `k_scale` on the way in and multiply on the way out. Get only one side right and new tokens are off by 64x relative to old ones.

## Where the scales go on the read path

You never need to multiply every key and value by its scale. Attention is linear in the keys before the softmax, and linear in the values after it:

$$
P = \text{softmax}\!\left(\underbrace{\tfrac{5.473}{8}\, s_k}_{\text{one constant}} \; q \hat K^\top\right), \qquad a = \underbrace{s_v}_{\text{one constant}} \; P \hat V.
$$

Here $q$ is the normalized query, $\hat K$ and $\hat V$ are the raw E4M3 numbers, and $s_k$, $s_v$ are the scales. The constant 5.473 is the model's query multiplier, and SGLang folds it into the softmax scale as well.

![Dataflow of the FP8 read path with k_scale folded into the softmax multiplier and v_scale folded into the final row scale](/imgs/blogs/fp8-e4m3-kv-cache-scales-and-in-kernel-dequant-4.webp)

With $s_k = 1$ the multiplier is $5.473/8 = 0.684$. With $s_k = 1/64$ it is $0.0107$. FlashAttention-3 does exactly this in the [fork SGLang maintains](https://github.com/sgl-project/sgl-attn): the kernel multiplies its `softmax_scale_log2` by `k_descale` before the main loop, and passes `v_descale` to the step that divides by the row sum. The cost is two multiplies per row, not per element.

How bad is it to forget one? I took the two kinds of scaled test and attended with the wrong constant:

| Scaled case (1/64) | Allowed error | Drop `k_scale` | Drop `v_scale` |
| --- | --- | --- | --- |
| Sliding, ctx 4,000, 8 tokens | 15.0% | 51.4% | 0.04% |
| Full, ctx 9,000, 1 token | 15.0% | 51.0% | 0.03% |

Dropping `k_scale` multiplies the logits by 64. The softmax collapses onto the single best key.

Dropping `v_scale` on the read does almost nothing, which surprised me until I looked at the last line of the task: `out = rmsnorm(a) * sigmoid(gate)`. The output norm divides by the RMS of $a$, so any constant factor cancels. What remains is the epsilon of $10^{-5}$ inside the square root. I would still apply the scale. It is one multiply per row, and the cancellation disappears the day someone reuses the kernel on a model without that norm. On the write path `v_scale` is not optional at all.

## Two ways to run the math

### Option A: stay in FP8

This is what FA3 does. Hopper's `wgmma` multiplies E4M3 by E4M3 and accumulates in FP32. Keys go from HBM to shared memory to tensor core without changing format.

The price is that both operands must be FP8, so the query is rounded too. The reference shows how it is meant to be done: round the *normalized* query, before multiplying by 5.473. A unit-RMS query sits in the same comfortable range as the keys.

There is a quieter consequence. In $P \hat V$ the values are FP8, so the attention weights $P$ must be FP8 as well. Softmax weights are a terrible fit for E4M3. They span many orders of magnitude, all at or below 1, and anything under about $2^{-10}$ rounds to zero. Over 80,000 keys, that throws away most of the tail.

FA3's fix is a neat use of range. It subtracts 8 from the exponent offset, so the top weight becomes $2^8 = 256$ instead of 1, and divides the factor out afterwards. Now the flush threshold is $2^{-18}$ of the maximum, and 256 is still safely below 448. Stock already rounds $P$ this way, so I read the rules as allowing it.

### Option B: widen in registers

The alternative keeps the cache FP8 but converts keys and values to a 16-bit format after loading. Queries and weights stay 16-bit, so both extra roundings disappear. The conversion is lossless, since three mantissa bits fit easily in seven.

Now the Hopper catch. The PTX manual lists `cvt` from `e4m3x2` to `f16x2` for sm_89 and up, which includes Hopper's sm_90. The version that targets `bf16x2` directly is listed only for the sm_100f family, meaning Blackwell. On an H200 you have two good choices:

1. Convert to **FP16** with one instruction per two elements, and run an FP16 `wgmma`. FP16 represents every finite E4M3 value exactly, and its 10 mantissa bits hold the query more precisely than BF16 does.
2. Build **BF16** with integer operations: shift left by 4 to widen the mantissa, then add `0x3C00` to change the exponent bias from 7 to 127.

![Bit layout of the shift-and-rebias trick on a normal code and on a subnormal code, where it goes wrong](/imgs/blogs/fp8-e4m3-kv-cache-scales-and-in-kernel-dequant-5.webp)

The second recipe has a hole. Subnormal codes have no implicit leading 1, so treating them as normal gives the wrong value. Even zero comes out as 0.0078. This CPU script checks all 256 codes; it is illustrative, not kernel code:

```python
import torch

codes = torch.arange(256, dtype=torch.int32)
truth = codes.to(torch.uint8).view(torch.float8_e4m3fn).float()
finite = torch.isfinite(truth)

def as_bf16(bits):
    return bits.to(torch.uint16).view(torch.bfloat16).float()

sign, mag = codes & 0x80, codes & 0x7F
plain = as_bf16((sign << 8) | ((mag << 4) + 0x3C00))      # shift 3 -> 7 mantissa bits, rebias 7 -> 127
tiny = as_bf16((mag << 4) + 0x3C80) - 2.0 ** -6           # subnormals: borrow an implicit 1, subtract it
fixed = torch.where(mag < 8, torch.where(sign > 0, -tiny, tiny), plain)

print("finite codes      ", int(finite.sum()))
print("shift + rebias ok ", int((plain == truth)[finite].sum()))
print("with subnormal fix", int((fixed == truth)[finite].sum()))
print("FP16 holds all    ", bool((truth.half().float() == truth)[finite].all()))
for x in (464.0, 465.0, -512.0):
    print("cast", x, "->", torch.tensor(x).to(torch.float8_e4m3fn).item())
```

```console
finite codes       254
shift + rebias ok  238
with subnormal fix 254
FP16 holds all     True
cast 464.0 -> 448.0
cast 465.0 -> nan
cast -512.0 -> nan
```

The unfixed version is wrong on 16 codes: the zeros and the 14 nonzero subnormals. At scale 1, about 1.25% of normally distributed entries fall there, each off by less than 0.008. Your tests would likely pass and your kernel would be subtly wrong. Use the hardware `cvt` where you can.

Option B's cost is not the conversion alone. Shared memory operands double in size if you store the widened tile, or you spend registers if you keep it in the register-operand slot. [NVFP4 dequant on Hopper](/blog/machine-learning/gpu-kernel-engineering/nvfp4-on-a-gpu-with-no-fp4-tensor-cores) makes the same trade.

| | A: FP8 throughout | B: widen to 16-bit |
| --- | --- | --- |
| HBM bytes | 256 per token | 256 per token |
| Math at verify, batch 32 | 42.4 µs | 84.8 µs |
| Extra rounding | Q and P | none beyond 16-bit |
| Extra work | exponent offset on P | `cvt` per two elements of K and V |
| Natural fit | verify blocks | single-token decode |

My rule of thumb: at $L = 1$ the tensor cores idle anyway, so choose whichever loads fastest and is easiest to get right. At $L = 8$, start from FP8. The [winning serving build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) also kept its attention kernels on FP8 E4M3.

## What the judge can see

The rules allowed one activation to drop below BF16: "queries may be rounded to FP8 E4M3, as FA3 does, and no coarser." The judge backs that with a moving tolerance. It runs its own reference with FP8 queries, measures the error $e$, and allows $2.5e + 1.5\%$, clamped between 3% and 15%. The reasoning behind that bound is in [the tolerance budget post](/blog/machine-learning/gpu-kernel-engineering/accumulation-error-and-tolerance-budgets).

Why does query rounding cost anything visible? Take a relative error of 2.65% on a query with unit RMS, and dot it with a unit-RMS key over 64 dimensions. The logit noise has standard deviation $0.684 \times 0.0265 \times \sqrt{64} \approx 0.145$. Each attention weight is off by roughly 15%, and averaging over many keys brings the output error down.

Measured on the reference, over 10 seeds of each scored batch-1 decode shape, the output error from FP8 queries averaged 6.2% on sliding layers (5.3% to 7.3%) and 4.1% on full layers (2.8% to 6.8%). The keys' own rounding is not in that number. The reference reads the same FP8 cache you do, so that loss is already part of the ground truth.

![Output error of several precision choices on a full-attention decode case, against the judge's 11.4 percent bound](/imgs/blogs/fp8-e4m3-kv-cache-scales-and-in-kernel-dequant-6.webp)

The chart takes one full-attention case, where $e = 3.96\%$ and the bound is $2.5 \times 3.96 + 1.5 = 11.4\%$. To produce the $P$ bars I rounded the softmax weights to E4M3 in the reference, scaled by the row maximum. FA3 uses a running maximum per tile, so treat this as an approximation of its behavior.

Two bars deserve attention.

**FP8 weights without the exponent offset reach 16.7% and fail.** With the offset, the total is 4.1%, barely above FP8 queries alone. On the sliding case the same mistake costs almost nothing (6.4% against 6.3%), because 2,048 keys do not have a long enough tail.

**E5M2 queries reach 8.4% and pass.** They are coarser than E4M3, so they are banned, but this case would not have caught them. On the sliding case they hit 16.9% against a 15% cap, so the full test suite probably would. A tolerance is a screen, not permission, and the organizers said they would read the top submissions by hand. The router has [its own version of this problem](/blog/machine-learning/gpu-kernel-engineering/the-router-is-the-precision-trap).

## Why nothing coarser

A 4-bit cache would save another 1.2 ms per step at 32 requests. The rules closed that door for a good reason.

The cache is shared state. A rounding error in an activation affects one step. A rounding error in a stored key affects every later step that attends to it, across 80,000 tokens of context. Changing the cache format changes the model being served. The weights had a lossless escape hatch, described in [weight repacking](/blog/machine-learning/gpu-kernel-engineering/lossless-weight-repacking-in-prepare).

For your own service the question is open again, and the evidence you need is task accuracy at long context, not relative L2.

## Practical checklist

- Read the scales from the inputs, and branch only on `config["kv_scale"]`, never on tensor values.
- Fold $s_k$ into the softmax multiplier and $s_v$ into the row scale. Never multiply per element.
- Cast with saturation. Test one key with all its energy in a single dimension at scale 1/64.
- If $P$ is FP8, scale it to use the range up to 256.
- On Hopper, widen to FP16 with `cvt`. If you widen by hand, test all 256 codes.

## On the board

> **Moves:** `muse_attention_decode` on the kernels track, plus the attention part of `muse_decode_layer`, `muse_prefill_layer` and the serving track.
>
> **Lever:** half the HBM bytes of a BF16 cache are already banked by the format. What you control is the math on top: FP8 tensor cores at up to 1,979 dense TFLOPS for 8-token verify blocks, scales folded into two multiplies per row, and no wasted conversion work.
>
> **Rule fence:** the KV cache stays FP8. Queries may be rounded to E4M3 and no coarser. Other activations stay BF16 wherever SGLang keeps them in BF16. Every key in the window or context is attended, with no skipping by weight. Scales of 1/64 appear in the tests, so a kernel that assumes 1 is rejected before it is timed.
