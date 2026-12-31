---
title: "The prefill layer: chunked attention, one big GEMM, and the traffic between them"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How to assemble a whole decoder layer at prefill shapes on H200: what attention really costs per chunk, why FP8 queries can beat the published floor, and why the residual stream deserves as much attention as attention."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "prefill", "chunked-prefill", "flashattention", "h200", "hopper", "moe", "fp8", "roofline"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 14
---

Picture yourself with a fast attention kernel and a fast expert GEMM. The prefill layer needs both, so you call one after the other and start tuning. Which one gets your next week? I expected this post to be about dividing time between those two. Then I added up the layer block by block. On the scored loads, attention comes to a tenth of the ideal time or less. Moving the residual stream in and out of memory, which nobody writes a kernel paper about, costs just as much.

`muse_prefill_layer` was one of five problems in the [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded), which closed on 2026-11-19. It runs one full Muse Spark Open decoder layer on one H200, and each call adds hundreds or thousands of new tokens to a conversation.

![Three layer strips on one time axis for a 16K chunk: the attention block is a sliver on a sliding layer, small on the first full chunk, and over a quarter of the strip on the last one](/imgs/blogs/prefill-layer-chunked-attention-plus-the-big-gemm-1.webp)

The diagram above is the mental model. Think of a restaurant where every dish passes the same stations in the same order. Three stations take the same time for every order. One, attention, depends on how long the customer has been talking: it rereads the whole conversation so far. The strips show the same 16,384 new tokens at three moments. Only the attention block really changes.

The expert GEMM has [its own post](/blog/machine-learning/gpu-kernel-engineering/the-prefill-grouped-nvfp4-gemm-is-compute-bound), so I use its results here and concentrate on everything around it.

## 1. What the layer adds up to

Muse Spark Open mixes two kinds of layer. A **sliding** layer lets each token see the last 2,048 tokens. A **full** layer lets it see everything. The judge times both and weights them: 46 sliding and 16 full for a 753-token turn.

Attention math has a short formula. Each query token, for each visible key, does a dot product and then a weighted sum of values. With 16 query heads of 64 dimensions that is

$$\text{FLOPs} = 4 \times 1024 \times (\text{number of query-key pairs}).$$

The rest of the layer grows only with the number of new tokens. At the judge's rate for the [H200](https://www.nvidia.com/en-us/data-center/h200/), 989 dense BF16 TFLOP/s, here is every scored shape:

| Shape | Dense projections + router | Experts | Attention (BF16 rate) |
|---|---|---|---|
| 753 tokens, sliding | 147 µs | 138 µs | 6 µs |
| 753 tokens, full, 80K cached | 147 µs | 134 µs | 251 µs |
| 4 × 753, sliding | 588 µs | 564 µs | 26 µs |
| 4 × 753, full, 80K cached | 588 µs | 543 µs | 1,003 µs |
| 16K chunk, sliding | 3,196 µs | 3,104 µs | 139 µs |
| 16K chunk, full, 0 cached | 3,196 µs | 3,096 µs | 556 µs |
| 16K chunk, full, 32K cached | 3,196 µs | 3,054 µs | 2,779 µs |
| 16K chunk, full, 64K cached | 3,196 µs | 2,939 µs | 5,003 µs |

The expert column is recovered from the judge's published floors, as [the GEMM post](/blog/machine-learning/gpu-kernel-engineering/the-prefill-grouped-nvfp4-gemm-is-compute-bound) explains. The attention column is mine, and it differs from the floor on purpose. The floor counts only keys already in the cache, so it charges nothing for the first chunk. But 16,384 tokens attending to each other make 134 million pairs, and those take 556 µs.

Two things stand out. Sliding attention is close to free. And full attention can be the largest block in the layer, so a kernel tuned only on the experts would look slow exactly there.

## 2. Chunking moves attention around, it does not add any

SGLang split long prompts into chunks. The serving track's launch arguments set `--chunked-prefill-size` to 16,384. Does cutting a prompt up cost extra attention?

![A triangle of query-key pairs cut into five horizontal strips, with attention times growing from 278 to 2,501 microseconds and a thin diagonal band for sliding layers](/imgs/blogs/prefill-layer-chunked-attention-plus-the-big-gemm-2.webp)

The picture answers it. All the pairs in a prompt form a triangle, because a token sees only what came before. A chunk is a horizontal slice: a rectangle of cached keys plus a small triangle of its own. Slice the triangle however you like and its area stays the same. For 81,920 tokens in five chunks, the full-layer times at the BF16 rate are 556, 1,668, 2,779, 3,891 and 5,003 µs. They sum to 13,897 µs, the same as one giant pass.

This probably explains the odd shapes in the third load. The judge ran full layers at 0, 32,768 and 65,536 cached tokens, 16 times each. Those are chunks 1, 3 and 5 of an 80K prompt, and their average equals the average of all five. The sliding shape ran 138 times, which is ${3 \times 46}$, because its cost never changes. That reading is my inference. The task file doesn't say it.

So what should set the chunk size? Not attention math. The experts should. A 16K chunk gives each local expert about 950 tokens, enough to fill wide tiles. Cut to 2,048 tokens and an expert gets about 119. Even with 256-token tiles, that means 8 passes over the weights per 16K tokens instead of 4. **Attention does not care how you slice, and the GEMM does.** (A server also cuts smaller so long chunks don't block other users' decode steps.)

## 3. The floor is not a floor for attention

The published floor prices all math at 989 TFLOP/s, the BF16 rate. Hopper's tensor cores also multiply FP8, twice as fast: NVIDIA lists 3,958 FP8 TFLOPS with sparsity, so about 1,979 dense.

The rules allowed that speed for attention. The cache is already FP8, and queries "may be rounded to FP8 E4M3, as FA3 does, and no coarser". SGLang's baseline did exactly this: it cast the queries to FP8 before calling FlashAttention-3 (FA3). The values step runs in FP8 too, with [a careful scale on the softmax weights](/blog/machine-learning/gpu-kernel-engineering/inside-fa3-and-sglangs-attention-baseline).

Reprice the largest shape. Its floor is 9,847.7 µs, of which 4,447 µs is attention to cached keys. At the FP8 rate that part halves, and the bound becomes about 7,624 µs, **23% lower**. A kernel that reached "100% of the floor" on this shape would still have room.

FP8 has a price in accuracy, and the judge built its bound around it. The error allowed on the residual update is 2.5 times the error that FP8 queries alone would cause. If errors simply added up, rounding the queries would spend 40% of the budget before you made any approximation of your own. [Every rounding draws on the same budget](/blog/machine-learning/gpu-kernel-engineering/accumulation-error-and-tolerance-budgets).

The experts get no such discount: their activations had to stay BF16.

## 4. Is stock attention badly scheduled? I checked, and no

At decode, FA3 had [real trouble filling the chip](/blog/machine-learning/gpu-kernel-engineering/flash-decoding-split-kv-for-80k-contexts), because one query is so little work. I assumed prefill had a milder version of the same problem. The [heuristics](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/heuristics.h) and the [scheduler](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/tile_scheduler.hpp) are public, so the assumption can be tested on a laptop.

For FP8 with 64-dimensional heads, FA3 cuts work into tiles of 192 query rows by 160 keys. Eight query heads share one KV head and are [packed as rows](/blog/machine-learning/gpu-kernel-engineering/gqa-head-packing-and-a-paged-fp8-cache-with-page-size-one), so 192 rows are 24 tokens. Each of the 132 SMs takes a tile, scans its keys, then takes the next one.

```python
# SGLang's FA3 on the scored prefill shapes: how many work tiles, and how evenly they fill 132 SMs.
# A model of the scheduler (FP8, head_dim 64), not a benchmark. Cost of a tile = key blocks it scans.
import heapq
from math import ceil

SMS, HEADS = 132, 2                       # HEADS: KV heads on this GPU
M, N, ROWS = 192, 160, 8                  # tile = 192 query rows x 160 keys; 8 packed rows per token

def num_splits(batch, L, S, window):      # num_splits_heuristic, then prepare's 10% margin
    m, total = ceil(L * ROWS / M), ceil(batch * L * ROWS / M) * HEADS
    if total >= 0.8 * SMS:
        return 1
    n = ceil((min(S, window + M) if window else S) / N)
    eff = [total * s / SMS / ceil(total * s / SMS) for s in range(1, min(128, n) + 1)]
    bound = next(s for s, e in enumerate(eff, 1) if e >= 0.85 * max(eff))
    per_sm = ceil(batch * m * ceil(S / N) * 1.1 * HEADS / SMS)
    return max(min(ceil(ceil(S / N) / per_sm), bound), 1)

def tiles(batch, ctx, L, window):         # key blocks per tile, last query tile first
    k = num_splits(batch, L, ctx + L, window)
    for _ in range(batch * HEADS):
        for part in range(k):
            for m in reversed(range(ceil(L * ROWS / M))):
                first, last = ctx + m * M // ROWS, min(ctx + (m + 1) * M // ROWS, ctx + L)
                n = ceil((last - (max(first - window + 1, 0) if window else 0)) / N)
                cut = ceil(n / k)
                yield max(min(n, (part + 1) * cut) - part * cut, 0)

for name, *shape in [("753 x 1 sliding", 1, 80000, 753, 2048), ("753 x 1 full", 1, 80000, 753, 0),
                     ("753 x 4 sliding", 4, 80000, 753, 2048), ("753 x 4 full", 4, 80000, 753, 0),
                     ("16K sliding", 1, 32768, 16384, 2048), ("16K full, ctx 0", 1, 0, 16384, 0),
                     ("16K full, ctx 64K", 1, 65536, 16384, 0)]:
    work, free = list(tiles(*shape)), [0] * SMS
    for t in work:                        # an SM takes the next tile when it finishes one
        heapq.heappush(free, heapq.heappop(free) + t)
    print(f"{name:18s} tiles={len(work):5d}  per SM={len(work) / SMS:5.2f}  "
          f"SM time used={sum(work) / (SMS * max(free)):4.0%}")
```

Its output:

```
753 x 1 sliding    tiles=  128  per SM= 0.97  SM time used= 90%
753 x 1 full       tiles=  128  per SM= 0.97  SM time used= 96%
753 x 4 sliding    tiles=  256  per SM= 1.94  SM time used= 97%
753 x 4 full       tiles=  256  per SM= 1.94  SM time used= 97%
16K sliding        tiles= 1366  per SM=10.35  SM time used= 94%
16K full, ctx 0    tiles= 1366  per SM=10.35  SM time used= 99%
16K full, ctx 64K  tiles= 1366  per SM=10.35  SM time used= 94%
```

![Cells for 132 SMs: 128 of 132 filled for one turn, two rounds of 132 and 124 for four turns, and ten full rounds plus a 46-tile eleventh for a 16K chunk](/imgs/blogs/prefill-layer-chunked-attention-plus-the-big-gemm-3.webp)

My assumption was wrong. The schedule keeps at least 90% of SM time busy on every scored shape. For one 753-token turn FA3 notices there are only 64 query tiles, splits each one's keys in two, and lands on 128 tiles for 132 SMs. For long chunks it hands out the longest tiles first, so the short ones fill the gaps at the end.

The 16K rows lose about 6% to a last round with 46 tiles in it. The [winning serving build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) went after this kind of loss with stream-K scheduling, which cuts a tile in the middle so every SM finishes together. But look at the prize: 6% of a block that is itself a tenth of the load.

This model counts SMs that have a tile. How well each SM runs its tile is a question for a profiler.

## 5. The keys must be read once, not 1,366 times

Here is the attention cost that the roofline hides. Every tile scans *all* the keys it can see. On the last 16K chunk, 1,366 tiles each walk through most of an 81,920-token prompt.

![Two panels over the same key strip: eight tiles reading in step share one 21 MB read, while eight scattered tiles cause 12.9 GB of reads](/imgs/blogs/prefill-layer-chunked-attention-plus-the-big-gemm-4.webp)

If each tile fetches its keys from HBM, the chunk reads 12.9 GB. That takes 2,684 µs at 4.8 TB/s, longer than the 2,501 µs of FP8 math. If all tiles share one read, it is ${81{,}920 \times 256 = 21}$ MB, or 4.4 µs.

You can see the same thing on one tile. A key and its value are 128 bytes for one KV head. Against 192 query rows they produce ${4 \times 64 \times 192 = 49{,}152}$ FLOPs, or 384 per byte. In FP8 the H200's balance point is ${1979 / 4.8 \approx 412}$. **A single 192-row tile is slightly bandwidth-bound by itself.** It is compute-bound only because the L2 cache serves the neighbors.

For one request that works out, since 21 MB fits in the [50 MB L2](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/). Four requests of 80K hold 83 MB, which does not fit. What saves the stock schedule is its order: it finishes one request's tiles before starting the next. One request has 64 tiles, so 132 SMs work on about two requests at a time, or 41 MB. That is close to the edge. An "improved" scheduler that interleaved all four requests for fairness would go over it.

### Pack the cache first

The cache has a second problem. Its page size is 1, so neighboring tokens live in random places. Hopper's bulk loader, TMA, wants contiguous blocks. FA3 uses it on a paged cache only when the page size divides evenly by its 160-key block, so here it falls back to gathering keys row by row, in every tile.

At decode, copying the keys into order first is wasteful, because each key is read once. At prefill each key is read by up to 683 tiles per KV head. Reading 21 MB and writing it back in order costs about 8.7 µs at full bandwidth, next to 2,501 µs of math. The winning build did exactly this: a separate launch packs the paged cache before the main scan. Then every tile can use bulk loads.

## 6. The traffic between the blocks

Now the block I had left out. After attention, and again after the experts, a boundary kernel normalizes the new output, adds it to the residual stream, and normalizes again for the next block. The stream is FP32. Each boundary reads 4 bytes of stream and 2 of new output per element, then writes 4 of stream and 2 of the next input:

$$16384 \times 8192 \times 12 = 1.6\ \text{GB} \;\Rightarrow\; 336\ \mu s \text{ per boundary}, \quad 671\ \mu s \text{ per layer}.$$

That is nearly five times the sliding attention math in the same layer at the BF16 rate, and ten times at the FP8 rate. The published floor doesn't show it, for two reasons. It counts half these bytes, since it only has to be a lower bound. And it takes the larger of math time and memory time, which assumes the traffic is hidden under some multiply. In SGLang's baseline each boundary is its own kernel. It has no multiply to hide under.

![Two timelines of a sliding 16K layer: with separate boundary kernels the tensor cores idle twice for 336 microseconds; with the traffic streamed under the GEMMs the layer ends 671 microseconds earlier](/imgs/blogs/prefill-layer-chunked-attention-plus-the-big-gemm-6.webp)

You can't remove most of these bytes. You can overlap them. The dense GEMMs are perfect hosts: their weights are 189 MB, 39 µs of reading, against roughly 3,100 µs of math. Their HBM lane is nearly empty. So let the O projection's epilogue start the first boundary, and let the unpooler's epilogue do the second. The catch is that a norm needs a whole 8,192-wide row before it can scale any element, and a GEMM tile only produces part of a row. [The glue post](/blog/machine-learning/gpu-kernel-engineering/glue-kernels-norms-residuals-and-why-they-add-up) covers ways around that.

At decode the same boundaries are a problem of [launch overhead](/blog/machine-learning/gpu-kernel-engineering/launch-overhead-pdl-and-cuda-graphs). At prefill, launches are cheap relative to the work, and bytes are what hurts. Fusion is the cure for both, but for different reasons. [The megakernel idea](/blog/machine-learning/gpu-kernel-engineering/toward-a-decode-megakernel) has much less to offer here.

## 7. Balancing the week, not the kernels

Attention and the experts can't run at the same time, because the experts need attention's output. So "balancing" them is not a scheduling question. It is a question about your calendar. The score was a geometric mean over three loads, so what matters is each block's *share* of each load.

![Three stacked bars, one per load: dense projections and experts take about 40 percent each, attention 6 to 10 percent, residual stream traffic about 9 percent](/imgs/blogs/prefill-layer-chunked-attention-plus-the-big-gemm-5.webp)

These shares use ideal times: math at peak, FP8 for attention, and stream traffic running alone. Averaged over the three loads:

| Block | Share | Cutting it by 10% cuts load time by |
|---|---|---|
| Dense projections + router | 42% | 4.2% |
| Experts | 40% | 4.0% |
| Residual stream traffic | 9% | 0.9% |
| Attention, full layers | 8% | 0.8% |
| Attention, sliding layers | 0.7% | 0.07% |

Shares of an ideal are not shares of your profile. The task file says most of SGLang's time goes to the experts, so they sit furthest from ideal and are the right place to start. The table tells you where you'll be once they are fixed. My order would be:

1. **Experts:** wide token tiles and an asynchronous multiply. The biggest gap and one of the two biggest shares.
2. **Dense projections:** plain large BF16 GEMMs at prefill. SGLang calls cuBLAS here, which should already do well at this size, so profile before replacing it.
3. **Boundaries:** fold them into their neighbors.
4. **Attention:** keep FA3's schedule, pack the cache, fuse the [QK-norm, position encoding, cache write and output gate](/blog/machine-learning/gpu-kernel-engineering/fusing-qk-norm-rope-and-the-sigmoid-gate-into-attention).

On the 80K full layer alone, FP8 attention is about 29% of the ideal time, and in a model with only full layers it would move up the list.

One pairing in the layer *can* overlap. The baseline runs the router on a side stream while the pooler multiplies on the main one. At prefill both are multiplies competing for the same tensor cores, so I would expect little from it.

## 8. Three ways the assembled layer breaks

### 1. The test you aren't timed on

All eight scored shapes used page size 1. One of the five correctness tests used 64-token pages, with three requests and 1% of the stream's channels ten times larger. A kernel with page size 1 baked into its gather passes four tests and fails the fifth. Packing the cache first limits the damage, because only the pack step needs to read `config["page_size"]`.

### 2. A chunk shorter than the window

This one comes from serving. The winning build's notes describe a prompt chunk shorter than the sliding window corrupting the state that later chunks read. Nothing crashed. The output was just worse. Their fix was a minimum chunk length: the window, rounded up to a page. With sliding layers, chunk size has a floor set by correctness.

### 3. A merge order that depends on timing

Cutting a tile's keys in two means merging two partial answers. Floating-point addition gives slightly different results in different orders. If the order depends on which SM finished first, the same input can give two different outputs. The winning build merged its pieces in a fixed tree, so results repeat.

For scale, the best entry on the public board, read on 2026-12-31, stood at 2.147×: 180,434 µs per load against SGLang's 387,403.9 µs. The geometric mean of the floors is 121,862 µs, and with FP8 attention the true bound is a little lower still.

## 9. When this plan applies, and when it doesn't

- **Use it** when one call brings hundreds of tokens or more and the model mixes window and full layers. Then dense math dominates and attention is mostly a loading problem.
- **Rethink it** when every layer attends to the whole context. Attention grows with the conversation, nothing else does, and past some length it wins. For a 16K chunk here, FP8 attention passes the experts at a little over 80,000 cached tokens.
- **Don't use it** for decode or 8-token verify steps. There the weights and the cache are read for a handful of tokens, [bytes set the limit](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops), and almost every ranking in this post flips.

> **On the board**
>
> **Moves:** `muse_prefill_layer`, which had its own board and did not count toward the overall kernel ranking. The same layer ran at every prefill of the serving track.
>
> **Lever:** experts first, then boundary traffic hidden under the dense GEMMs, then attention with FP8 queries, a packed cache and tiles that sweep the keys together.
>
> **Rule fence:** every key in the window or context must be attended, with no top-k, sparse or block-skipping attention. Queries may drop to FP8 E4M3 and no lower, the cache stays FP8, and expert and dense activations stay BF16. New cache entries must land within 8% of the reference. Everything must replay as a CUDA graph, with no branching on input values.
