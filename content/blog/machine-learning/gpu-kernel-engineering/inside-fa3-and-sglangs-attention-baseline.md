---
title: "Inside FA3: What SGLang's Attention Baseline Really Does"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "A source-level walk through the FlashAttention-3 call that every Open Kernel Challenge attention kernel was timed against: the 13-number schedule, the FP8 path, the loader that waits, and where the lost time sits."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "flashattention-3", "attention", "sglang", "fp8", "paged-kv-cache", "h200", "wgmma", "performance-analysis"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 13
---

FlashAttention-3 is one of the best attention kernels anyone has written. On the Open Kernel Challenge's attention problem it was also beaten by 1,379 of the 1,380 entries on the public board. The best of them ran 3.34 times faster.

Both things can be true. FA3 is a general library, built to serve many models, tile shapes and cache layouts. The challenge asked about one model, one cache layout and a handful of batch sizes. The gap between the two is the price of being general, and it is worth finding out exactly where that price is paid.

![A number line of microseconds per decode step: the judge's floor at 560, the best entry at 1,128, the median entry at 1,977 and SGLang's baseline at 3,766](/imgs/blogs/inside-fa3-and-sglangs-attention-baseline-1.webp)

The diagram above is the scoreboard we are trying to explain. SGLang's attention averaged 3,766.3 µs per decode step. The judge's floor, the time just to move the bytes at H200's [4.8 TB/s](https://www.nvidia.com/en-us/data-center/h200/), averages 560 µs by the same rule. The best entry on the [public board](https://openkernelchallenge.dev/api/v1/leaderboard/muse_attention_decode) (read 2026-12-31) reached 1,128 µs, and the median entry 1,977 µs. So most of the gap could be recovered, and a factor of two never was.

This post closes the attention track of the series. The kernel track ended in November, so it is a look back. I read the source at the pinned versions. I did not profile it, and I will say so wherever a number is an inference.

## 1. What one call launches

FA3 is not one kernel. For the scored shapes it is two or three, sitting in the middle of six more that SGLang runs around it. [The fusion post](/blog/machine-learning/gpu-kernel-engineering/fusing-qk-norm-rope-and-the-sigmoid-gate-into-attention) walks through those six. Here is the whole call.

| # | Kernel | Decode, full layer | Decode, sliding layer | Verify, both layers |
| --- | --- | --- | --- | --- |
| 1 to 5 | norm q and k, cast k, cast v, store cache, cast q | yes | yes | yes |
| 6 | FA3 **prepare**: choose splits per request | **handed in** | yes | yes |
| 7 | FA3 **scan**: attend over slices of the keys | yes | yes | yes |
| 8 | FA3 **combine**: merge the slices | yes | yes | yes |
| 9 | output norm and sigmoid gate | yes | yes | yes |
| | Launches | 8 | 9 | 9 |

A decode step runs 46 sliding layers and 16 full ones, so attention costs 46 × 9 + 16 × 8 = **542 launches**. A verify step costs 62 × 9 = **558**. The combine is always there because every scored shape gets a split bound above 1 from FA3's heuristic.

FA3 does soften this. It chains its own kernels with [programmatic dependent launch](/blog/machine-learning/gpu-kernel-engineering/hopper-sm90-for-kernel-writers-wgmma-tma-clusters): prepare signals the scan at once, and each scan block signals the combine when it finishes its last tile. The six kernels around FA3 are separate programs that know nothing about each other.

## 2. The schedule is 13 numbers and a live counter

One input to the problem looks mysterious: `scheduler_metadata`, described as "FA3's tile schedule for the step". It sounds like a big plan. It is tiny.

![Thirteen cells holding split counts, query tiles, request order and a counter for four requests, unfolding into four key strips cut into 16, 15, 15 and 16 slices](/imgs/blogs/inside-fa3-and-sglangs-attention-baseline-2.webp)

For a full-attention decode step, the tensor holds three integers per request plus one. The per-request part is rounded up to a multiple of 4. One request needs 13 integers. Sixteen need 49, and 32 need 97, or 388 bytes. The [host code](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/flash_api.cpp) lays them out like this:

- **Split count.** How many slices each request's keys are cut into, per KV head.
- **Query tiles.** How many 64-row query tiles the request has. It is 1 in every scored case, since 8 heads × 8 tokens is at most 64 rows.
- **Order.** Which request goes first. The [prepare kernel](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/flash_prepare_scheduler.cu) sorts by slice length, longest first, so the last tiles to be handed out are the short ones.
- **A counter.** This is the live part.

The figure shows four requests of 76,000 to 84,500 tokens. The average works out to 42 blocks of 128 keys per SM, including FA3's 10% margin. Each request is cut into enough slices to stay under that, which gives 62 slices. With two KV heads, that is 124 tiles for 132 SMs.

The [scan](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/tile_scheduler.hpp) always launches one block per SM, 132 of them. Block 7 starts on tile 7. When it is done, it adds 1 to the shared counter and takes the tile it gets back. That is dynamic load balancing with one atomic operation, and it is a good design.

### Three things the schedule tells you

**The metadata is not read-only.** The counter moves during the scan, and the last combine block sets it back to zero. That is how 16 full layers can share one schedule. If you replaced FA3's combine but kept its scan, the reset became your job. Forget it, and the second layer starts with the counter already used up. With 132 tiles or fewer you would never notice.

**The schedule forgets the window.** The split count comes from each request's whole length, about 80,000 tokens, even on a sliding layer that reads 2,048. [The split-KV post](/blog/machine-learning/gpu-kernel-engineering/flash-decoding-split-kv-for-80k-contexts) shows the result: at one request, half the tiles have nothing to do.

**The same answer is computed again and again.** Sliding layers and verify blocks get no schedule, so FA3 runs prepare inside every call. That is 46 runs per decode step and 62 per verify step, on lengths that do not change within the step. SGLang's own code left it that way, and the challenge copied it. A submission could not carry the result over, since the rules banned caching anything derived from the inputs. It could make the step unnecessary: compute the split from shapes, or fold the arithmetic into the scan. In the serving track, where a patch owns the whole step, the [winning build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) computed attention metadata once per step.

## 3. The FP8 path: good math, one awkward turn

Hopper's `wgmma` instruction can multiply FP8 by FP8 and add up in FP32. FA3 takes that path when the cache is FP8. It saves a conversion of every key, but it has two consequences you only see in the source.

### Attention weights are rounded to FP8 too

If the values are FP8, the matrix they are multiplied by must be FP8 as well. That matrix is the softmax weights. E4M3, the 8-bit format here, has a smallest nonzero value of $2^{-9}$, so anything under $2^{-10}$ rounds to zero. With 80,000 keys, almost every weight is that small.

FA3's [fix](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/softmax.h) is one constant. It scales the weights so the largest is 256 instead of 1, then divides it back out. The [FP8 cache post](/blog/machine-learning/gpu-kernel-engineering/fp8-e4m3-kv-cache-scales-and-in-kernel-dequant) covers the format. The open question is how much that constant buys on this problem, and a CPU can answer it.

```python
# Illustrative CPU model of FA3's FP8 attention weights. One query head, 80,001 keys.
import numpy as np

def e4m3(x):                                   # round to nearest FP8 E4M3
    a = np.abs(x)
    e = np.maximum(np.floor(np.log2(np.maximum(a, 1e-30))), -6)
    step = 2.0 ** (e - 3)
    return np.sign(x) * np.minimum(np.round(a / step) * step, 448)

def scan(s, V, offset, tile=128, fp8=True):    # online softmax, newest tile first
    top, total, out = -np.inf, 0.0, np.zeros(64)
    zero = lost = 0.0
    for hi in range(len(s), 0, -tile):
        t = slice(max(0, hi - tile), hi)
        new = max(top, s[t].max())
        shrink = 2.0 ** (top - new)
        p = 2.0 ** (s[t] - new + offset)       # peak weight is 2**offset
        w = e4m3(p) if fp8 else p
        out = out * shrink + w @ V[t]
        total, lost = total * shrink + p.sum(), lost * shrink + p[w == 0].sum()
        zero += (w == 0).sum()
        top = new
    return out / total, zero / len(s), lost / total

rng = np.random.default_rng(0)
unit = lambda x: x / np.sqrt((x ** 2).mean(-1, keepdims=True))
rows = []
for trial in range(8):
    n, c2 = 80_001, 0.56                       # c2: share of each key along one direction
    K = e4m3(np.sqrt(c2) * unit(rng.normal(size=64)) + np.sqrt(1 - c2) * rng.normal(size=(n, 64)))
    q = e4m3(unit(rng.normal(size=64)))
    s = K @ q * 5.4730064863875 / 8 * np.log2(np.e)
    V = rng.normal(size=(n, 64))
    V[np.argsort(s)[:-2048]] += unit(rng.normal(size=64))   # low-attention values share a direction
    V = e4m3(V)
    ref = scan(s, V, 0, fp8=False)[0]
    for offset in (0, 8):
        o, z, l = scan(s, V, offset)
        rows.append((offset, z, l, np.linalg.norm(o - ref) / np.linalg.norm(ref)))
for offset in (0, 8):
    z, l, e = np.mean([r[1:] for r in rows if r[0] == offset], axis=0)
    print(f"peak = 2^{offset}: {z:6.1%} of weights round to 0, {l:6.2%} of the mass lost, output error {e:6.2%}")
```

I ran this on a CPU with NumPy. It mimics the judge's full-attention inputs, for one head:

```
peak = 2^0:  97.7% of weights round to 0,  8.05% of the mass lost, output error 28.97%
peak = 2^8:  72.2% of weights round to 0,  0.22% of the mass lost, output error  1.58%
```

![Two curves over attention weight on a log axis: most keys sit far left near two to the minus 24, most softmax mass sits right of two to the minus 14, with cut lines at two to the minus 10 and two to the minus 18](/imgs/blogs/inside-fa3-and-sglangs-attention-baseline-6.webp)

The figure shows why. The typical key and the typical unit of attention live in different places. Most keys have a weight about $2^{-23}$ of the largest. Most of the *mass* sits above $2^{-14}$. FA3's cut at $2^{-18}$ lands in the gap between them. The naive cut at $2^{-10}$ slices into the mass itself. (Adding up the plot left of that line gives 13%. The run lost 8% because FA3 scales by the largest weight seen *so far*, so early tiles are cut less.)

The missing 8% hurts more than it sounds, because of how the challenge built its test. In the "coherent" inputs, the values of low-attention keys share a direction. Dropping them does not average out. It shifts the output. The judge's bound tops out at 15%, so a hand-written FP8 kernel that skipped this constant would be at real risk of failing, for a reason that is very hard to spot in a code review.

### The values have to be turned on their side

For 8-bit inputs, `wgmma` wants the numbers it sums over to be neighbors in shared memory. In the second product, the sum runs over keys. But the cache stores each key's 64 values together. They are neighbors along the wrong axis.

![Two grids of the same values: rows of one color per key as the cache stores them, and the same data transposed so that the values of all keys for one feature are neighbors](/imgs/blogs/inside-fa3-and-sglangs-attention-baseline-5.webp)

So FA3's [loader](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp) copies the values into one buffer, reads them back into registers, shuffles the bytes, and writes them to a second buffer. That happens for every 8 KB value tile. It costs no memory bandwidth. It costs the loading warps time, and a second set of buffers.

With 16-bit values there is no such turn: FA3's code picks the other layout for BF16. That is one argument for converting FP8 to BF16 in registers, at the price of more compute. It mattered less than it sounds here, because decode has compute to spare and [memory is the limit](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops).

## 4. The loader waits

Now the part I expected least. Follow what one scan block does per tile of 128 keys, in the paged path all the scored shapes take:

1. Read the page table entries for the tile. With page size 1, that is 128 lookups. The addresses of the keys depend on them, so the loader has to wait for the answer.
2. Send the requests for the values, then the keys: 16 KB in 16-byte pieces.
3. Wait for the *previous* tile's values to arrive, and transpose them.
4. Go to 1.

![Two timelines: in the top one each tile starts with a table read that must finish before data is requested, giving one tile per round trip; in the bottom one table entries are read ahead and five tiles are in flight together](/imgs/blogs/inside-fa3-and-sglangs-attention-baseline-4.webp)

Step 1 is a round trip to memory with nothing new requested while it lasts. Step 3 is another possible wait. FA3 keeps two tiles of buffer, so on paper 32 KB can be in flight. In practice the loop finishes about **one tile per round trip**.

Is that a problem? Take the batch-32 full layer, where 128 SMs share the memory:

$$
\frac{4.8\ \text{TB/s}}{128} = 37.5\ \text{bytes/ns}, \qquad \frac{16{,}384\ \text{bytes}}{37.5} = 437\ \text{ns per tile}.
$$

In those 437 ns the loader must complete a table lookup, issue 1,024 requests, and transpose 8 KB. If a loaded round trip takes 600 ns (an assumption, not a measurement), the scan cannot pass 73% of peak bandwidth before counting anything else.

The room to do better was already there.

![Shared memory of one thread block drawn to scale: 52 KB used by one query buffer and two tiles each of keys, raw values and transposed values, and 175 KB empty](/imgs/blogs/inside-fa3-and-sglangs-attention-baseline-3.webp)

By my count from the layouts, the block uses 4 KB for queries, 16 KB for keys, 16 KB for values as loaded and 16 KB for values transposed. That is 52 KB out of the 227 KB a Hopper block may have. The number of buffered tiles is a compile-time constant, 2, for every Hopper configuration.

Two is a sensible default. In training, with long queries, the math per tile is large and loading hides behind it. With 8 query rows the math is close to nothing, and the loader becomes the whole show.

The repair has two halves, and they only work together. **Read the table ahead of time**, several tiles before you need them, so no data request waits on a lookup. **Then deepen the buffer**, so those requests have somewhere to land. Deeper buffers alone do not help a loader that stops to look up addresses. [The head-packing post](/blog/machine-learning/gpu-kernel-engineering/gqa-head-packing-and-a-paged-fp8-cache-with-page-size-one) adds a third step: serve both KV heads from one lookup.

## 5. Is it the launches or the scan?

There are two suspects, then: 542 launches of fixed overhead, or a scan that runs below full bandwidth. The challenge only published one averaged number. That turns out to be enough to say something.

The 3,766.3 µs is a geometric mean over six loads: decode and verify, each at 1, 16 and 32 requests. Suppose the two one-request loads take $x$ µs. Then the average of the four big loads is fixed:

$$
T_{\text{big}} = \sqrt{\frac{3766.3^3}{x}}.
$$

The four big loads have floors of 1,085, 2,174, 1,102 and 2,199 µs, with a geometric mean of 1,546 µs.

![A falling curve of implied big-load time over its floor against assumed one-request time: 6.7 times at 500 microseconds, 4.7 at 1,000, 3.3 at 2,000 and 2.4 at the right edge](/imgs/blogs/inside-fa3-and-sglangs-attention-baseline-7.webp)

One safe assumption finishes the job: a step with one request is not slower than a step with 16 or 32. Then $x$ is at most 3,766, and the big loads average **at least 2.4 times their floor**. If one-request steps took 1,000 µs, the figure is 4.7 times.

That rules out the simple story. Take the kindest case, 2.4×. The big loads then spend about 3,766 − 1,546 = 2,220 µs above their floor, or 36 µs for each of the 62 layers. To blame that on nine launches, each would have to cost 4 µs. That is a lot for back-to-back kernels in a CUDA graph.

Part of it is honest. The floor counts the shortest possible contexts, about 8% below the average, and ignores the page table. Correct for that and the big loads still used at most about 45% of the memory bandwidth.

So the answer is **both, at different batch sizes**. At one request, the floor is 73 µs for the whole step, and nearly everything is launches, waiting and merging. At 16 and 32 requests, launches are the smaller part, and the attention itself has to be running well below what the memory can deliver. A kernel that fixed only one of them could not have placed well, because every load counted equally.

I can't tell from here how the 36 µs divides between the loader, uneven tiles and the merge. That takes [a profile](/blog/machine-learning/gpu-kernel-engineering/reading-an-nsight-compute-profile), and the first thing I would look at is memory throughput *while the scan is running*.

## 6. What to keep, what to change

| Part of FA3 | Verdict for this problem | Why |
| --- | --- | --- |
| One persistent block per SM with an atomic counter | Keep for full layers | Cheap balancing, no wasted launches |
| Peak weight of 256 for FP8 | Keep, if you stay in FP8 | 1.6% error instead of 29% |
| Overlapping this tile's `QK` with the last tile's `PV` | Keep | The two multiplies are issued back to back |
| Masks applied only on edge tiles | Keep | Middle tiles skip the check entirely |
| Splits from total length | Change for sliding layers | Half the tiles are empty at one request |
| Lookup, then load, tile by tile | Change | One round trip per tile |
| Two-tile buffer | Change | 175 KB of shared memory sits empty |
| A separate combine | Change | One more launch, and a [serial merge](/blog/machine-learning/gpu-kernel-engineering/flash-decoding-split-kv-for-80k-contexts) at one request |
| Six separate kernels around it | Change | [Fuse them](/blog/machine-learning/gpu-kernel-engineering/fusing-qk-norm-rope-and-the-sigmoid-gate-into-attention) |

Read the "keep" rows before writing your own. They are the parts a first attempt gets wrong, and the FP8 constant is the best example: nothing crashes, and the error looks like a masking bug.

### When stock FA3 is the right choice

If your queries are long, as in training or prefill, the loader's waits hide behind real math and this whole post mostly stops applying. If you serve many models, one general kernel that is 3× off on one shape is cheaper than five fast ones you have to maintain. [The attention backends post](/blog/machine-learning/inference-frameworks/attention-backends-deep-dive-flashattention-flashinfer) covers that choice.

Write your own when three things hold: the queries are short, the cache layout is fixed, and attention is a large enough share of the step. Check the last one first. In SGLang's layer time, attention was [about 17%](/blog/machine-learning/gpu-kernel-engineering/one-layer-on-one-h200-where-the-microseconds-go). A 3.34× kernel removes 70% of that, which is a 12% cut in layer time. Good, but the routed experts were 59%, and that is where the series goes next, starting with [the Marlin kernel](/blog/machine-learning/gpu-kernel-engineering/marlin-w4a16-anatomy).

## On the board

> **Moves:** `muse_attention_decode`, where this is the kernel you were timed against, and the attention part of `muse_decode_layer`.
>
> **Lever:** at 16 and 32 requests, page-table read-ahead plus a deeper buffer, so the scan runs closer to 4.8 TB/s. At one request, fewer launches and a split plan that knows about the window.
>
> **Rule fence:** you could ignore `scheduler_metadata`, but not cache anything derived from the inputs between calls. Queries could be rounded to FP8 as FA3 does, and no coarser. Every key had to be attended: rounding a tiny weight in the arithmetic is what stock does, while *skipping* a value because its weight is small was forbidden.
