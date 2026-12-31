---
title: "The Router Is the Precision Trap: 0.01% Tolerance and Top-8 Flips"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "Why the Open Kernel Challenge held the MoE router to 0.01% error when every other projection got 1%, how the BF16 hi + lo split meets that bound for free, and how to break top-8 ties so every GPU agrees."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "moe", "numerics", "bf16", "router", "top-k", "h200", "sglang", "expert-parallelism"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: false
readTime: 14
---

Four of the five dense projections in the Open Kernel Challenge's `muse_bf16_proj` problem had to match the reference within 1%. The fifth, the router, had to match within 0.01%. It is the smallest weight in the set, 256 × 8,192, and the rules held it to a bound one hundred times tighter.

The reason is what happens to the output next. A projection's output is a value that the following layer mixes, normalizes and mostly forgives. The router's output is a **decision**. It becomes 256 scores, the top 8 pick the experts, and the other 248 experts never run. An error in a value stays the size it was. An error in a decision becomes a different computation.

![One token's 12 best biased scores as bars, with the cut line falling between the 8th at 0.88335 and the 9th at 0.88315](/imgs/blogs/the-router-is-the-precision-trap-1.webp)

The diagram above is the mental model: one simulated token's best experts, ranked. Experts 244 and 62 differ by 0.0002, and the cut falls exactly between them. Think of a photo finish. Rounding times to the nearest second is fine for the results page and useless for awarding the last medal.

The kernel track is closed now, so this post looks back at the router as a numerics lesson. The [judge post](/blog/machine-learning/gpu-kernel-engineering/inside-the-judge-cuda-graph-timing-tolerances-and-reward-hacking) covers the full correctness harness.

## 1. From logits to a decision

**Rule of thumb: find the first comparison downstream of your kernel. Precision requirements jump there.**

The routing step in the challenge's `reference.py` is short:

1. Logits are `h @ router.T`, one token of 8,192 values against 256 FP32 rows.
2. Scores are $\sigma(0.17678 \cdot z)$, where $z$ is the logit and $\sigma$ the sigmoid.
3. Selection takes the top 8 of `score + router_bias`.
4. The mixing weights are the *unbiased* scores of those 8, renormalized to sum to 1.

Steps 1, 2 and 4 are smooth. The sigmoid even helps: its slope never exceeds 1/4, so a logit error $\delta$ moves the score by at most $0.25 \times 0.17678 \times \delta = 0.044\,\delta$. Step 3 is not smooth at all.

![Two rows of eight expert tiles differing only in the last tile, above two bars to scale: a 1.5% bound and a change of about 50%](/imgs/blogs/the-router-is-the-precision-trap-4.webp)

Work out what one swap does. Every expert's output passes through an RMSNorm before it is weighted, so all 8 contributions have the same length. Call that length $L$ and take the weights as roughly equal, $1/8$ each. If the expert outputs are uncorrelated, the sum of 8 has norm $\sqrt{8}\,L/8$. Swapping one expert removes one term and adds another, a change of norm $\sqrt{2}\,L/8$. The relative change is

$$\frac{\sqrt{2}\,L/8}{\sqrt{8}\,L/8} = \sqrt{\frac{2}{8}} = 50\%.$$

The routed-experts problem, `muse_moe_w4a16`, allowed 1.5% error on that same output. One swapped expert is about 33 times over it, and the trigger was a score difference in the fourth decimal.

That is why the judge never compared raw outputs after a swap. In the layer problems it took *your* expert ids, checked that they were defensible, and then recomputed the reference using them.

## 2. How often do scores nearly tie?

**Rule of thumb: the flip rate is the density of near ties times the size of your noise. You control only the noise.**

The whole argument rests on near ties being common, so it deserves a number. The challenge's reference file generates the residual stream and router with fixed distributions, which makes this simple to simulate on a CPU. The script in section 4 draws 4,096 tokens from them and measures the gap between the 8th and 9th best biased score.

![Histogram of the gap between 8th and 9th best scores over 4,096 tokens, heaviest near zero, with the median at 0.0053 and one BF16 score step of 0.0039 marked](/imgs/blogs/the-router-is-the-precision-trap-2.webp)

The distribution piles up at zero. The median gap is 0.0053, and 12.1% of tokens have a gap below 0.001. That shape is not specific to this router. Pack 256 candidates into a score range of about one and neighbours in the ranking sit close together.

Two limits on this simulation: the weights are the challenge's synthetic ones, not Muse Spark Open's trained router, and I left out the attention branch that feeds the residual stream. Read the rates as a property of the harness, not of the production model.

A density of 12.1% per 0.001 gives a quick estimate. Suppose each score carries noise with a standard deviation of 0.00025. The difference of two scores then has a standard deviation of 0.00035, and a swap needs that difference to exceed the gap in the wrong direction. For Gaussian noise that works out to $121 \times 0.00035 \times 0.4 \approx 1.7\%$ of tokens. The simulation in section 4 gives 1.0% for noise of that size. The estimate runs high because the best scores sit near 0.9, on the flat part of the sigmoid, where errors shrink.

## 3. The hi + lo split

**Rule of thumb: you can get FP32 weight accuracy out of BF16 tensor cores by paying twice the math, and in this shape math is the cheap resource.**

Hopper's tensor cores have no FP32 mode. An FP32 matmul runs on the ordinary vector units at 67 TFLOPS, against 1,979 / 2 ≈ 989 dense BF16 TFLOPS ([NVIDIA H200 specs](https://www.nvidia.com/en-us/data-center/h200/); the 1,979 figure assumes sparsity). The obvious shortcut is to round the router to BF16, and the bound existed to stop exactly that.

BF16 keeps 8 significant bits, so rounding a weight costs up to $2^{-8} \approx 0.39\%$ of its value and typically about 0.15%. Summing 8,192 independent products does not shrink that in relative terms, because the signal grows as a random walk just like the error does. The output ends up about 0.16% wrong, sixteen times over a 0.01% bound.

The way out is to keep what rounding threw away:

$$W_{hi} = \mathrm{bf16}(W), \qquad W_{lo} = \mathrm{bf16}(W - W_{hi}), \qquad xW^T \approx xW_{hi}^T + xW_{lo}^T.$$

![The weight 0.1 as 24 bit cells: hi keeps 8 bits rounded up, the negative remainder starts at bit 11, lo keeps 8 bits of it, and 13 units of the last bit are left over](/imgs/blogs/the-router-is-the-precision-trap-3.webp)

The remainder $W - W_{hi}$ is exactly representable in FP32, and storing it in BF16 keeps *its* top 8 bits. Those 8 bits start at the remainder's first 1, because the exponent absorbs any leading zeros. For the weight 0.1, `hi` rounds up to 0.10009765625, so the remainder is negative. Its size has zeros at bits 9 and 10, and `lo`, about −0.0000978, covers bits 11 to 18. Their sum misses the FP32 value by one part in a million.

The split is only as good as the accumulator, and this is the half people forget. Here is the check run through the challenge's own `check_implementation`, on the router test with outlier channels that every submission had to pass:

```python
# Illustrative, CPU only. reference.py and checks.py are the files `okc init muse_bf16_proj` writes.
import sys, torch
sys.path.insert(0, sys.argv[1])
import reference as R

BF = torch.bfloat16
W = R.generate_weights(R.WEIGHTS_SEED, "cpu")
data = R.generate_input(m=9, layer="router", seed=1, dist="outliers", device="cpu")
x, w = data["x"].float(), W["router"]
hi = w.to(BF).float()                 # the BF16 tensor-core operand
lo = (w - hi).to(BF).float()          # what hi missed, rounded to BF16 again

def split_k(parts, acc=torch.float32):
    """Sum 8 slices of K; each slice's partial result is stored in `acc`."""
    out = 0
    for p in parts:
        for xs, ps in zip(x.chunk(8, 1), p.chunk(8, 1)):
            out = out + (xs @ ps.T).to(acc).float()
    return out

for name, out in {
    "fp32 weights": x @ w.T,
    "hi only": x @ hi.T,
    "hi+lo, fp32 partials": split_k([hi, lo]),
    "hi+lo, bf16 partials": split_k([hi, lo], BF),
    "hi+lo, bf16 output": (x @ hi.T + x @ lo.T).to(BF).float(),
}.items():
    ok, msg = R.check_implementation(data, out, W)
    print(f"{name:21s} {'PASS' if ok else 'FAIL'}  {msg}")
```

Run on PyTorch 2.7.1 with `python3 -I proj.py <dir>`:

```console
fp32 weights          PASS  relative L2 error 1.530e-06 (worst row 1.765e-06); 2 probe rows exact to 0.0e+00
hi only               FAIL  relative L2 error 1.681e-03 > 0.0001
hi+lo, fp32 partials  PASS  relative L2 error 2.542e-06 (worst row 2.759e-06); 2 probe rows exact to 2.5e-06
hi+lo, bf16 partials  FAIL  relative L2 error 1.612e-03 > 0.0001
hi+lo, bf16 output    FAIL  relative L2 error 1.588e-03 > 0.0001
```

The last two rows are the interesting ones. The weights are right in both, and both fail at the same 0.16% as `hi only`. In one, the split-K partial sums pass through BF16 on their way between blocks. In the other, only the final result does. Either way the eight extra bits are carried through the whole GEMM and dropped at the last step.

The tensor core itself makes this easy to get right, because BF16 `wgmma` accumulates into FP32 registers. The danger lives in the plumbing around it: partial sums parked in a BF16 scratch buffer, a shared epilogue template that casts on store, or a wrapper whose output dtype defaults to the input dtype. SGLang's baseline passes `out_dtype=torch.float32` explicitly on both GEMMs. The sibling post on [accumulation error](/blog/machine-learning/gpu-kernel-engineering/accumulation-error-and-tolerance-budgets) covers reduction order in general.

### What it costs

In bytes, nothing. One FP32 weight is 4 bytes, and so is one `hi` plus one `lo`: $256 \times 8{,}192 \times 4 = 8.39$ MB either way. The math doubles, to $4 \cdot m \cdot 256 \cdot 8{,}192$ FLOPs for $m$ tokens. The table derives a floor for each path at peak rate, using the judge's byte formula (weights, BF16 input, FP32 output) at 4.8 TB/s.

| Tokens m | Moving bytes | FP32 math at 67 TFLOPS | hi + lo math at 989 TFLOPS | FP32 path limited by |
| --- | --- | --- | --- | --- |
| 1 | 1.75 µs | 0.06 µs | 0.01 µs | memory |
| 8 | 1.78 µs | 0.50 µs | 0.07 µs | memory |
| 32 | 1.86 µs | 2.00 µs | 0.27 µs | math, barely |
| 128 | 2.21 µs | 8.01 µs | 1.09 µs | math |
| 256 | 2.68 µs | 16.03 µs | 2.17 µs | math |

Setting the two FP32 columns equal, $1.748 + 0.0036\,m = 0.0626\,m$ in µs, puts the crossover at about 30 tokens. SGLang switches from `F.linear` in FP32 to the split above 8 tokens, a sensible place given that no real kernel reaches peak vector throughput. These are floors, not measurements, but hi + lo stays memory bound at every scored shape, so doubling the math never sets the limit.

The rules allowed the split at any batch size, not just above SGLang's threshold. That made a single hi + lo kernel legal for all six router shapes, including m = 1 and m = 8 where the baseline ran FP32. One team's build, covered in [the winning serving build post](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build), interleaved `hi` and `lo` rows in groups of 8 experts so both accumulators sit in the same thread's registers and the final add needs no extra memory traffic.

## 4. Which rounding actually flips experts?

**Rule of thumb: weight precision, input precision and score precision are three separate budgets. Tightening one below the largest buys nothing.**

The projection problem tests the router alone, with exact BF16 inputs. The layer problems test the whole chain, and there the picture gets less tidy. This script applies each rounding step to the same 4,096 tokens, counts how many top-8 sets change, and then asks the judge's own `check_routing` for a verdict.

```python
# Illustrative, CPU only. reference.py is the file `okc init muse_decode_layer` writes.
import math, sys, torch
sys.path.insert(0, sys.argv[1])
import reference as R

T, BF = 4096, torch.bfloat16
gen = torch.Generator().manual_seed(1)
pre = (0.1 * torch.randn(8192, generator=gen)).to(BF)
w = R._router(gen, "cpu", pre)
W, bias = w["router"], w["router_bias"]

# The reference's residual stream (attention branch left out), then the pre-FFN norm.
mean, shared = R._stream_basis("cpu")
coef = torch.randn((T, R.STREAM_RANK), generator=gen)
s = (R.STREAM_MEAN * mean + math.sqrt(R.STREAM_SHARED / R.STREAM_RANK) * coef @ shared
     + math.sqrt(1 - R.STREAM_SHARED) * torch.randn((T, 8192), generator=gen))
h = R._rms(s) * (1 + pre.float())

biased = R.route(h, w)[1]                                  # FP64 logits, FP32 scores
top = biased.topk(9, -1)
ref, gap = top.indices[:, :8], top.values[:, 7] - top.values[:, 8]
start = 32 * int(torch.bincount((ref // 32).flatten(), minlength=8).argmax())
print(f"median gap 8th to 9th {gap.median():.1e}; under 1e-3: {(gap < 1e-3).double().mean():.1%}")

hi = W.to(BF).float(); lo = (W - hi).to(BF).float()
hb = h.to(BF).float()
noisy = h + 0.03 * torch.randn(h.shape, generator=gen) * h.pow(2).mean(-1, keepdim=True).sqrt()

def report(name, logits, cast=torch.float32):
    score = (torch.sigmoid(logits * R.ROUTER_MULTIPLIER) + bias).to(cast).float()
    ids = score.topk(8, -1).indices
    changed = (~(ids[:, :, None] == ref[:, None, :]).any(-1)).any(-1)
    depth = (top.values[:, 7:8] - biased.gather(1, ids)).max()
    verdict = R.check_routing(ids, biased, start) or "ok"
    v = score.topk(9, -1).values
    tied = int((v[:, 7] == v[:, 8]).sum())
    print(f"{name:20s} changed {int(changed.sum()):3d}  tied {tied:3d}  deepest pick {depth:.1e}  {verdict}")

report("hi+lo W, fp32 h", h @ hi.T + h @ lo.T)
report("fp32 W, bf16 h", hb @ W.T)
report("hi+lo W, bf16 h", hb @ hi.T + hb @ lo.T)
report("hi only, bf16 h", hb @ hi.T)
report("hi+lo W, bf16 scores", hb @ hi.T + hb @ lo.T, BF)
report("fp32 W, h off by 3%", noisy @ W.T)
```

```console
median gap 8th to 9th 5.3e-03; under 1e-3: 12.1%
hi+lo W, fp32 h      changed   0  tied   0  deepest pick 0.0e+00  ok
fp32 W, bf16 h       changed  41  tied   0  deepest pick 3.2e-04  ok
hi+lo W, bf16 h      changed  41  tied   0  deepest pick 3.2e-04  ok
hi only, bf16 h      changed  71  tied   0  deepest pick 6.1e-04  ok
hi+lo W, bf16 scores changed 459  tied 850  deepest pick 4.0e-03  ok
fp32 W, h off by 3%  changed 742  tied   0  deepest pick 1.3e-02  ok
```

![Bars of how many of 4,096 top-8 sets change: 0 for hi + lo weights, 41 with BF16 inputs, 71 for hi only, 459 for BF16 scores, 742 when the input is off by 3%](/imgs/blogs/the-router-is-the-precision-trap-5.webp)

Four readings, in order of usefulness:

- **The split is lossless in practice.** With an FP32 input, hi + lo changes zero sets out of 4,096. With a BF16 input it changes 41, exactly as many as true FP32 weights do.
- **BF16 inputs already cost 1.0%.** That is SGLang's own path above 8 tokens: the FFN input reaches the split GEMMs in BF16. So "FP32 router" describes the weights, not the whole computation.
- **BF16 weights on top raise it to 1.7%.** That is not a catastrophe. It does add 73% more changed sets, for a saving the challenge explicitly forbade.
- **BF16 scores are the real disaster.** Rounding after the sigmoid changes 459 sets, 11.2%, eleven times the damage of BF16 inputs.

The last one has a clean explanation. Between 0.5 and 1, BF16 values are $2^{-8} = 0.0039$ apart, and the median gap is only 0.0053. In this simulation about one token in five lands in an exact tie at the cut, and the choice falls to whatever order the kernel happened to scan in.

### The tolerant check on the other side

Every row above came back `ok`, even with the input off by 3% and 18% of the sets changed. That is by design. The layer problems accepted a pick if its score was within 0.05 of the reference's 8th best, and required you to keep any local expert that beat the 9th by more than 0.03 (0.04 above 256 tokens).

The band is wide because the router's input arrives already perturbed. The layer's hidden-state bound was 3 to 15% depending on the shape, since attention could round its queries to [FP8 E4M3](/blog/machine-learning/gpu-kernel-engineering/fp8-e4m3-kv-cache-scales-and-in-kernel-dequant). A strict top-8 comparison would have rejected legal attention kernels for something the router did not cause.

So the two problems enforced different things. The projection bound of 0.01% isolated the router's *arithmetic* and pinned it. The layer check of 0.05 judged the *decision* and forgave whatever was inherited from upstream. BF16 weights would slip through the second check, which is exactly why the first check and the written rule both exist. A test that passes you is not permission.

## 5. Ties, and the GPU that never got the memo

**Rule of thumb: a top-k across replicas needs a total order. "Highest score wins" is not one.**

Precision reduces ties without eliminating them, and PyTorch promises little when they happen: its `torch.topk` docstring says the indices of tied elements are not guaranteed to be stable. On one GPU that is a reproducibility nuisance. Under expert parallelism it can be a correctness bug.

The router is replicated. Under 8-way expert parallelism each GPU computes all 256 scores, picks the top 8, and runs only the picks that land in its own 32 experts. With no exchange of the decision, that is correct only if all eight GPUs reach the same decision independently.

![Three outcomes when GPU 1 holds expert 62 and GPU 7 holds expert 244: agreement gives 8 routes, disagreement gives 7 with one lost or 9 with one doubled](/imgs/blogs/the-router-is-the-precision-trap-6.webp)

Take the token from the first figure and round its scores to BF16. Experts 244 and 62 now tie exactly. Expert 244 lives on GPU 7 and expert 62 on GPU 1. If the two GPUs break the tie differently, either both run their expert and the all-reduce sums 9 contributions, or neither does and it sums 7. Nothing crashes, and no value is NaN.

This needs the replicas to disagree about something: a different scan order, a non-deterministic reduction upstream, or a kernel variant picked per rank. With bit-identical inputs and one deterministic kernel they agree. The point of a total order is to remove one of those conditions for free.

```python
# Illustrative: a top-8 with a total order, so every partition gives the same answer.
import torch

def order_key(score, expert_id):
    """int64 key: higher score first, then lower expert id."""
    bits = score.contiguous().view(torch.int32).to(torch.int64)
    bits = torch.where(bits < 0, -(bits & 0x7FFFFFFF), bits)   # IEEE bits -> monotone integer
    return bits * 256 + (255 - expert_id)

def top8(score, ids):
    pick = order_key(score, ids).topk(8, dim=-1).indices
    return score.gather(1, pick), ids.gather(1, pick)

torch.manual_seed(0)
T, E = 4096, 256
score = torch.rand(T, E).to(torch.bfloat16).float()            # coarse on purpose: many exact ties
ids = torch.arange(E).expand(T, E)

whole = top8(score, ids)[1]
perm = torch.randperm(E)                                       # another scan order
shuffled = top8(score[:, perm], ids[:, perm])[1]
parts = [top8(s, i) for s, i in zip(score.chunk(8, 1), ids.chunk(8, 1))]   # 8 warps, then a merge
merged = top8(torch.cat([p[0] for p in parts], 1), torch.cat([p[1] for p in parts], 1))[1]

v = score.topk(9, -1).values
print("tokens with a tie at the cut:", int((v[:, 7] == v[:, 8]).sum()), "of", T)
print("shuffled scan agrees:", torch.equal(whole, shuffled), "| split and merge agrees:", torch.equal(whole, merged))
naive = perm[score[:, perm].topk(8, -1).indices].sort(-1).values
print("plain topk, two scan orders, different sets:", int((naive != score.topk(8, -1).indices.sort(-1).values).any(-1).sum()))
```

```console
tokens with a tie at the cut: 1529 of 4096
shuffled scan agrees: True | split and merge agrees: True
plain topk, two scan orders, different sets: 966
```

The key packs the score's bits above the expert id, so comparing two integers compares scores first and ids second. Any scan order, any split across warps and any merge tree give the same set. Plain `topk` over the same tied scores changed its answer for 966 of 4,096 tokens when the scan order changed. The scores are coarse on purpose, so that is a demonstration, not a rate.

Two caveats. A total order fixes *ties*, not *near ties*: if two ranks hold scores that differ in the last bit, both obey the same rule and still disagree. For that you need bit-identical inputs, which means the same kernel, the same K-split and the same reduction order on every rank. And in the challenge itself, a single GPU stood in for the eight and the all-reduce was the identity, so this failure could not show up there. It belongs to the serving track and to production.

## 6. Three ways into the trap

These are constructed failure patterns that follow from the numbers above, not incident reports.

**1. The epilogue cast.** A team writes one BF16 GEMM and reuses it for all five projections. The router's `hi` and `lo` operands are correct, but the shared epilogue stores BF16 and a wrapper casts back to FP32 for the dtype check. Error: 0.16%, identical to never splitting at all. The tell is that adding `lo` changes nothing. If your hi + lo error equals your hi-only error, look at the accumulator before the weights.

**2. The bias that leaked.** `router_bias` belongs in the comparison and nowhere else. A fused kernel that sorts biased scores and then normalizes the values it just sorted picks the right experts with the wrong weights. The routing check passes, so only the hidden-state check can catch it. Carry the expert id through the sort, then gather the unbiased score.

**3. The flip hunt.** Someone compares ids against stock SGLang, finds 1% of sets differ, and spends a week on it. Compare in the right place: check logits by relative error against FP64, and check ids by *score depth*, how far below the reference's 8th best each pick sits. A deepest pick of 0.0003 is rounding. A deepest pick of 0.05 is a bug.

## When to spend precision, and when not to

Spend it when:

- The next operation is a comparison: top-k routing, sampling, an acceptance test in speculative decoding, a threshold.
- Replicas must reach the same decision without talking to each other.
- The kernel is memory bound, so a second multiply over the same bytes costs little.

Save it when:

- The output goes into a norm or a residual add. The 1% projections and the 1.5% experts live there; see [NVFP4 on Hopper](/blog/machine-learning/gpu-kernel-engineering/nvfp4-on-a-gpu-with-no-fp4-tensor-cores) for how coarse weights can go when nothing branches on the result.
- The input already carries more error than the step you are refining. FP64 logits from a BF16 hidden state are still BF16-grade decisions.
- You would be guarding a tie. More bits make ties rarer; only a rule resolves them.

## On the board

> **On the board.** *Moves:* the six router shapes in `muse_bf16_proj` (m = 1, 8, 16, 32, 128, 256, each weighted 62), and the routing step inside `muse_decode_layer` and `muse_prefill_layer`. *Lever:* one hi + lo BF16 kernel at every batch size, FP32 all the way from the accumulators to the comparison, with `hi` and `lo` prepared once in the untimed `prepare()` ([repacking post](/blog/machine-learning/gpu-kernel-engineering/lossless-weight-repacking-in-prepare)). *Rule fence:* hi + lo with FP32 accumulation was the only lowering allowed for the router. BF16 weights alone were out, the probe rows had to match a weight column within 0.1%, picks had to stay inside the 0.05 band, and a GPU could not quietly route itself less work: it had to keep at least the reference's routes minus 8% and 4.
