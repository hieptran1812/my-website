---
title: "Accumulation Error and Tolerance Budgets: Spending 1% Without Failing the Judge"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "Learn to treat a kernel's error bound as a budget: which BF16 roundings are cheap, why the accumulator must stay FP32, what split-K really costs, and how to keep margin under the Open Kernel Challenge's checks."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "numerical-precision", "bf16", "split-k", "rounding-error", "gemm", "attention", "h200", "sglang"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 13
---

Here is a tempting optimization. The `pooler` projection in Muse Spark Open has a 4096 × 8192 BF16 weight. You split its K dimension across eight thread blocks, and each block writes a partial result for the reduce step to add up. Store those partials as BF16 instead of FP32 and the reduce buffer halves. At 32 tokens, that is 32 × 4096 × 8 × 2 bytes = 2.1 MB less to write and 2.1 MB less to read back. At 4.8 TB/s the 4.2 MB is worth 0.87 µs, on a shape whose floor is 14.1 µs. Six percent, for changing one dtype.

Will it pass? The judge in the Open Kernel Challenge allowed 1% error on that problem. You could submit and look. A better answer comes from a small ledger you can fill in before writing the kernel.

![Three squares drawn to one scale: BF16 activations have side 0.42 percent, the routed-experts bound 1.5 percent, FP8 activations 5.5 percent](/imgs/blogs/accumulation-error-and-tolerance-budgets-1.webp)

The diagram above is the mental model. Independent rounding errors combine like the sides of a right triangle, so they add as **areas**. The blue square is the bound on the routed experts. The green square is what SGLang's own three BF16 intermediates cost in a toy version of that kernel: about 8% of the area. The red one is the same pipeline with FP8 activations. It does not fit, and no amount of care elsewhere will make it fit.

The challenge closed on November 19, so this is a look back at its rules rather than a race guide. The method outlives it. How the harness applies its checks is covered in [inside the judge](/blog/machine-learning/gpu-kernel-engineering/inside-the-judge-cuda-graph-timing-tolerances-and-reward-hacking). Here we ask how to live inside them.

## The unit of cost is one BF16 rounding

**Rule of thumb: one independent round to BF16 costs 0.17%, and costs add in squares.**

BF16 keeps 8 significant bits, so neighboring values are between 0.4% and 0.8% apart. Rounding to the nearest one is off by at most half a gap. Averaged over normally distributed values, the relative L2 error of `x.to(torch.bfloat16)` is 0.166% (I measured it on 4 million samples). Call that one unit, $\varepsilon$.

If a kernel makes $n$ independent roundings, each on a quantity as large as the final output, the total is

$$\text{err} \approx \varepsilon \sqrt{n}, \qquad \varepsilon = 0.166\%$$

Turn that around and a bound becomes a count. The 1% bound on the projections buys $(1 / 0.166)^2 \approx 36$ units. The 1.5% bound on the routed experts buys about 81. The router's 0.01% buys none at all: a single BF16 rounding is 16 times too expensive, which is why [the router has a post of its own](/blog/machine-learning/gpu-kernel-engineering/the-router-is-the-precision-trap).

Two conditions hide in that formula. The roundings must be **independent**, and each must act on something **about the size of the output**. The rest of this post is mostly about kernels that break one of the two.

One more detail about the ledger's bottom line. The reference rounds its answer to BF16 too. A kernel that matches the FP64 result closely lands on the same grid point and scores nearly zero, not 0.17%. But once your value is slightly off before that final step, the two roundings stop agreeing, and they cost you up to two units.

### A ledger for the routed experts

SGLang's baseline for `muse_moe_w4a16` allocates three BF16 buffers: the output of the first GEMM, the output of `silu_and_mul`, and the output of the second GEMM. That gives us real lines to fill in. The measured column comes from a toy expert I ran on CPU: 32 tokens, 4096 wide, random normal weights (not NVFP4), rounding switched on one stage at a time.

| Stage kept in BF16 | Units | Predicted, with final rounding | Measured |
| --- | --- | --- | --- |
| Gate and up activations | 2 | 0.33% | 0.34% |
| `silu(gate) * up` | 1 | 0.29% | 0.25% |
| Second GEMM's output | 1 | 0.29% | 0.28% |
| All three | 4 | 0.41% | 0.42% |
| All three as FP8 E4M3 | 4, each 16× longer | 5.3% | 5.5% |

"Predicted" is $\varepsilon\sqrt{n + 2}$, where the 2 is the pair of final roundings. SGLang's design sits 3.6 times under the bound. FP8 activations sit 3.6 times over it. The rules banned them anyway.

What is missing from the table is weight error. NVFP4 weights are given, so decoding them [exactly inside the kernel](/blog/machine-learning/gpu-kernel-engineering/nvfp4-on-a-gpu-with-no-fp4-tensor-cores) costs zero units. The same goes for anything you do through [lossless repacking](/blog/machine-learning/gpu-kernel-engineering/lossless-weight-repacking-in-prepare).

## The accumulator is not a storage format

**Rule of thumb: BF16 is fine for a value at rest and wrong for a value that is still growing.**

The formula above counts roundings of finished quantities. A running sum gets rounded at every step, and the steps get worse as the sum grows, because the grid spacing grows with it. Picture filling a bathtub with a cup, where the only gauge is marked in buckets. Early cups register. Later ones do not move the needle, and if you only keep the reading, that water is gone.

Softmax is the clean example. Suppose a query spreads its attention evenly over 80,000 keys, the context length of the scored shapes. Each weight is 1/80,000 = 0.0000125. Add them up in BF16:

![A BF16 running sum of 80,000 equal softmax weights freezes at 0.0039 after 273 keys while the FP32 sum keeps climbing](/imgs/blogs/accumulation-error-and-tolerance-budgets-2.webp)

The sum freezes after 273 keys at 0.0039. Past that point the grid spacing is 0.0000305, half of it is 0.0000153, and every new weight is smaller than half a step. The remaining 79,727 keys round away. The answer should be 1.0. Numerical analysts call this [stagnation](https://nhigham.com/2020/07/07/what-is-stochastic-rounding/).

Notice that the error is not random. All the terms are positive and all the losses point the same way, so nothing cancels and the square-root rule does not apply. FP32 has the same illness in a mild form: adding those 80,000 weights one by one gives 1.000449, a 0.045% error. That is harmless here.

This is why Hopper's tensor cores matter for accuracy as well as speed. They take BF16 inputs and accumulate in FP32. SGLang's router spells it out: `torch.mm(x, w, out_dtype=torch.float32)`, BF16 operands, FP32 result. **BF16 inputs with an FP32 accumulator is not a compromise. It is the default that makes every other line of the ledger small.**

## Split-K: the slices are free, the partials are not

![A row of 8192 inputs and the matching weight columns cut into eight colored slices, one per thread block, meeting as eight FP32 partials in one output cell](/imgs/blogs/accumulation-error-and-tolerance-budgets-4.webp)

Decode GEMMs are skinny. With one to 32 rows, there is not enough M to keep 132 SMs busy, so kernels cut the K dimension and give each thread block a slice of the same dot product ([the skinny-matrix post](/blog/machine-learning/inference-engineering/gemm-for-decode-the-skinny-matrix-problem) explains why). Follow one color in the figure: a thread block sees 1,024 of the 8,192 inputs and yields one partial per output. The partials have to meet somewhere, and two dtype choices appear: what the partials are stored in, and what the running sum is held in.

This script runs all the combinations against an FP64 reference rounded to BF16, as the judge does:

```python
import torch
torch.manual_seed(0)
M, N, K = 64, 256, 8192
b = lambda t: t.to(torch.bfloat16).float()          # round to BF16, keep in FP32
x = b(torch.randn(M, K)); W = b(torch.randn(N, K) / K**0.5)
exact = x.double() @ W.double().T
ref = b(exact.float())                              # the judge returns BF16
rel = lambda out: float((out.double() - ref.double()).norm() / ref.double().norm())

def split_k(S, partial=lambda t: t, running=lambda t: t):
    out = torch.zeros(M, N)
    for xs, ws in zip(x.chunk(S, 1), W.chunk(S, 1)):   # one CTA per K slice
        out = running(out + partial(xs @ ws.T))        # FP32 dot, then the reduce
    return b(out)

def per_step(step):                                  # BF16 accumulator, rounded every `step` terms
    return split_k(K // step, running=b)

print("FP32 partials, FP32 reduce")
for S in (1, 4, 8, 32): print(f"  S={S:<4d} {rel(split_k(S)):.2e}")
print("BF16 partials, FP32 reduce")
for S in (4, 8, 32): print(f"  S={S:<4d} {rel(split_k(S, partial=b)):.2e}")
print("BF16 partials, BF16 running sum")
for S in (4, 8, 32, 128): print(f"  S={S:<4d} {rel(split_k(S, partial=b, running=b)):.2e}")
print("BF16 accumulator, rounded after every term")
print(f"  S={K:<4d} {rel(per_step(1)):.2e}")
```

Run with `python3 -I` on PyTorch 2.7.1, CPU:

```console
FP32 partials, FP32 reduce
  S=1    7.61e-05
  S=4    5.45e-07
  S=8    3.14e-05
  S=32   0.00e+00
BF16 partials, FP32 reduce
  S=4    2.67e-03
  S=8    2.60e-03
  S=32   2.63e-03
BF16 partials, BF16 running sum
  S=4    3.53e-03
  S=8    4.32e-03
  S=32   7.33e-03
  S=128  1.37e-02
BF16 accumulator, rounded after every term
  S=8192 9.88e-02
```

![Error versus number of K slices on a log axis: BF16 partials with an FP32 sum stay flat at 2.6e-3, BF16 partials with a BF16 sum climb past the 1 percent bound](/imgs/blogs/accumulation-error-and-tolerance-budgets-3.webp)

Three results are worth keeping.

**FP32 partials cost nothing.** Every split lands under 1e-4. The nonzero entries are a stray output or two that sat next to a rounding boundary. Slice K as finely as your SM count wants.

**BF16 partials with an FP32 sum cost one unit, for any number of slices.** Eight slices means eight roundings, but each partial is $\sqrt{8}$ times smaller than the total, so each rounding is too. The two effects cancel: 0.26% at 4 slices and 0.26% at 32. This is the 6% optimization from the introduction, and on random inputs it passes with almost four times to spare.

**A BF16 running sum climbs with S.** It fails 1% at 128 slices, and rounding after every term gives 9.9%. If your error grows with thread blocks, look for a narrow accumulator.

So the tempting optimization passes. Should you ship it?

## Cancellation: why the random test lies

**Rule of thumb: rounding error follows the size of what you round, and the bound follows the size of what is left.**

Our formula assumed partials about as large as the output. In real activations, a few channels can be huge, and a slice that contains one can produce a large partial that another slice cancels.

![Eight signed partials to scale: plus 96 and minus 94 dominate, six tiny ones follow, and the total is only 4](/imgs/blogs/accumulation-error-and-tolerance-budgets-5.webp)

In this made-up row the total is 4, but the first partial lives near 96, where BF16 values are 0.5 apart. Its rounding can be off by 0.25. That is 0.26% of the partial and 6% of the answer.

The ratio that matters is the length of the partials over the length of the total:

$$\kappa = \frac{\sqrt{\sum_s \lVert P_s \rVert^2}}{\lVert \sum_s P_s \rVert}$$

Here $P_s$ is the partial output from slice $s$. With random data $\kappa = 1$. The cost of BF16 partials is roughly $\kappa \varepsilon$, plus the final rounding. The second script plants a signal in slice 0 and its opposite in slice 1, then dials it up. It also covers reduce order (part A) and the softmax sum from earlier (part C):

```python
import torch
torch.manual_seed(0)
b = lambda t: t.to(torch.bfloat16).float()
rel = lambda a, r: float((a.double() - r.double()).norm() / r.double().norm())

# A) same eight FP32 partials, two reduce orders
M, N, K, S = 256, 2048, 8192, 8
x, W = b(torch.randn(M, K)), b(torch.randn(N, K) / K**0.5)
parts = [p @ w.T for p, w in zip(x.chunk(S, 1), W.chunk(S, 1))]
fwd = rev = torch.zeros(M, N)
for i in range(S): fwd, rev = fwd + parts[i], rev + parts[S - 1 - i]
print(f"FP32 sums that differ    {float((fwd != rev).float().mean()):.0%}, rel L2 {rel(fwd, rev):.1e}")
print(f"BF16 outputs that differ {int((b(fwd) != b(rev)).sum())} of {M * N}")

# B) two slices carry a large signal that cancels in the total
v = W[:, :1024]
for amp in (0, 3, 10, 30):
    u = b(amp * torch.randn(M, 1024))
    p = [q.clone() for q in parts]
    p[0], p[1] = p[0] + u @ v.T, p[1] - u @ v.T
    total = sum(p)
    kappa = (sum(float(q.pow(2).sum()) for q in p) ** 0.5) / float(total.norm())
    print(f"kappa {kappa:5.1f}  BF16 partials {rel(b(sum(b(q) for q in p)), b(total)):.1e}")

# C) a softmax denominator over 80,000 equally attended keys
w, s16 = 1 / 80_000, torch.tensor(0.0, dtype=torch.bfloat16)
s32 = torch.tensor(0.0)
for _ in range(80_000): s16, s32 = s16 + torch.tensor(w).bfloat16(), s32 + w
print(f"sum of weights: BF16 {float(s16):.4f}, FP32 {float(s32):.6f}")
```

```console
FP32 sums that differ    61%, rel L2 7.8e-08
BF16 outputs that differ 27 of 524288
kappa   1.0  BF16 partials 2.6e-03
kappa   1.8  BF16 partials 3.7e-03
kappa   5.1  BF16 partials 8.8e-03
kappa  15.0  BF16 partials 2.5e-02
sum of weights: BF16 0.0039, FP32 1.000449
```

At $\kappa = 5$ the error is 0.88%, just inside the bound. At $\kappa = 15$ it is 2.5%, a clear failure. FP32 partials survive all of it, because their unit is 65,536 times smaller.

The challenge's tests did probe this area. The projection generator has an `outliers` mode that scales 1% of the channels by 30. Those outliers multiply random weights, though, so they enlarge partials and total together and leave $\kappa$ near 1. Passing the outlier test does not prove your partials are safe on a trained model.

My answer to the introduction: keep the partials in FP32 and remove the memory trip instead. The [winning serving build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) did that for its small-M projections, pushing partials into a neighboring thread block's shared memory through a cluster. That saves all of the reduce traffic rather than half, and spends no units.

## Reduce order: same math, different bits

Floating-point addition is commutative but not associative. If your thread blocks add their partials with atomics, whoever arrives first is added first, and two runs of the same kernel can disagree.

![Two sums a hair apart on either side of a BF16 midpoint round to different neighbors; only 27 of 524,288 outputs change](/imgs/blogs/accumulation-error-and-tolerance-budgets-6.webp)

Part A of the script measures how much. Reversing the order of eight slices changes 61% of the FP32 sums, but only by 8e-8 in relative L2. After rounding to BF16, 27 of 524,288 outputs differ. To flip a BF16 value, the two sums must land on opposite sides of a midpoint, and at that distance they almost never do.

For the kernel checks this is noise. It matters in two other places:

- **Decisions.** One flipped bit in a logit can break a tie differently. The serving track first asked for outputs that agree with stock SGLang "nearly as well as it agrees with itself", so the bar was the baseline's own run-to-run noise. The final rules also required patches to be lossless.
- **Debugging.** If two runs differ, you cannot tell a race from rounding. A fixed reduce tree costs little and turns "sometimes wrong" into "always wrong", which you can bisect.

SGLang's baseline makes both safe choices for the routed experts. It calls the Marlin kernel with `use_atomic_add=False` and `use_fp32_reduce=True`.

## Attention's budget depends on the case

Attention could not get a fixed bound, because the rules allowed one coarse step: queries may be rounded to FP8 E4M3, as FA3 does [when the cache is FP8](/blog/machine-learning/gpu-kernel-engineering/fp8-e4m3-kv-cache-scales-and-in-kernel-dequant). How much that hurts depends on the input. So the judge measures $e$, the reference's own error with E4M3 queries, and grants

$$tol = \min(15\%, \max(3\%, 2.5e + 1.5\%))$$

The full-layer problems drop the 1.5% slack but keep the rest. Suppose $e = 2\%$, so the attention bound is 6.5%. You use E4M3 queries and spend 2%. What is left for the rest of the kernel?

![A right triangle with hypotenuse 6.5 percent and a 2 percent leg for FP8 queries leaves a 6.2 percent leg for everything else](/imgs/blogs/accumulation-error-and-tolerance-budgets-7.webp)

Not 4.5%. Independent errors combine as a triangle, so the answer is $\sqrt{6.5^2 - 2^2} = 6.2\%$. The permitted shortcut uses 9% of the area.

| Reference's FP8-query error $e$ | Attention bound | Left after FP8 queries | Layer bound | Left after FP8 queries |
| --- | --- | --- | --- | --- |
| 0.5% | 3.0% | 3.0% | 3.0% | 3.0% |
| 1% | 4.0% | 3.9% | 3.0% | 2.8% |
| 2% | 6.5% | 6.2% | 5.0% | 4.6% |
| 4% | 11.5% | 10.8% | 10.0% | 9.2% |
| 8% | 15.0% | 12.7% | 15.0% | 12.7% |

That looks like a fortune next to the 1% on projections. Two things make it misleading.

First, the largest errors in attention are not random. A stalled denominator, a dropped window edge or a skipped page is a bias, and biases add in a straight line across the kernel. Second, a layer kernel feeds its attention output into the projection, the residual, the router and the experts. The routing check in the middle looks at individual experts and does not care about your average.

The residual stream is a quieter trap of the same family. The layer problems keep it in FP32, and the judge subtracts the carried-through part before comparing, so only what the layer **added** is graded. Round that stream to BF16 and you add an error sized by the whole stream to a check sized by the update. That is $\kappa$ again, wearing a different hat.

## Staying inside with margin

Every challenge check had two parts: relative L2 over the whole output, and each row within 5 times that bound. They catch different bugs. One row at exactly 5 times the bound adds $5 / \sqrt{M}$ bounds to the total, so beyond 25 rows the whole-tensor number can look healthy while a single token is broken. Always log the worst row beside the average.

The routine I would use before touching the kernel:

1. **List every rounding** between the inputs and the output. For each, write its dtype and what quantity it acts on.
2. **Mark the growing ones.** Any accumulator narrower than FP32 comes off the list by being fixed, not budgeted.
3. **Estimate $\kappa$** for every partial result, on real activations if you have them.
4. **Sum the squares** and compare with the bound squared.
5. **Keep half.** I aim for a measured error of at most half the bound, which spends a quarter of the area. This is a working habit, not a challenge rule. It leaves room for a new input distribution.
6. **Compare measured with predicted.** If the ledger says 0.4% and you measure 0.9%, you pass a 1% check with a bug inside.

Step 6 is the real reason to keep a ledger. A tolerance meant for rounding will absorb an off-by-one in a tail loop just as politely.

## Case studies from the challenge

**1. Four-way split-K in the winning MoE kernel.** In the second GEMM, the last few tiles would leave most SMs idle, so the build splits them along K. Its partial buffer has shape `[4, pmax, 4096]` in FP32. Slices were free, partials were not: the pattern in our simulation.

**2. An all-reduce that promised identical bits.** The same build fused the all-reduce with the norms around it, using the same rank order for the FP32 sums and the same BF16 rounding points as the separate kernels. Any difference was then a bug, so testing became an equality check.

## When to spend precision, and when not to

| Change | Units | Verdict |
| --- | --- | --- |
| Finished intermediate to BF16 | 1 | Spend it where SGLang does |
| More K slices, FP32 partials | 0 | Free |
| BF16 partials, FP32 sum | about $\kappa^2$ | Only with $\kappa$ measured on real data |
| BF16 running sum | grows with slices | Never |
| Fusing two kernels and dropping a BF16 round trip | negative | Take it, unless you need identical bits |

Reach for a ledger when a kernel has more than two roundings, or when a dtype change looks like free speed. Skip it when the path is BF16 in, FP32 accumulate, one rounding out: there is nothing to budget.

For the bit-level layout of these formats, see [numerical formats and mixed precision](/blog/machine-learning/high-performance-computing/numerical-formats-and-mixed-precision-fp32-tf32-bf16-fp16-fp8).

## On the board

> **On the board.** *Moved:* `muse_bf16_proj` (1% bound, 0.01% for the router), `muse_moe_w4a16` (1.5%), and the attention stage in `muse_attention_decode` and both layer problems (3% to 15%, by case). *Lever:* split K as far as the SMs need with FP32 partials, and keep the reduce off HBM instead of narrowing it. *Rule fence:* tolerance was never permission to change precision. Weights stay at their given precision (the router's hi + lo pair aside), activations stay BF16 where SGLang keeps them BF16, and only attention's queries may drop to FP8 E4M3. Skipping keys or values was banned even when the error fit the bound.
