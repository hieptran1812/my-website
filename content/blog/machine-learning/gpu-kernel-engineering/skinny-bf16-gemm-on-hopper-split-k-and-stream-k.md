---
title: "Skinny BF16 GEMM on Hopper: Split-K, Stream-K and the Tile You Pick per m"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "Learn how to cut a dense projection across 132 Hopper SMs when only 1 to 256 tokens arrive: when to swap operands, when split-K pays, why stream-K was worth under 1% here, and how to pick a tile for each m."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "gemm", "split-k", "stream-k", "bf16", "hopper", "h200", "wgmma", "sglang"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 14
---

Take the `qkv_gate` projection of Muse Spark Open: a BF16 weight of 2,304 rows by 8,192 columns, 37.7 MB. One token arrives. The job is to read all of the weight once, multiply, and write 2,304 numbers. On an H200 the memory bus can deliver those bytes in 7.9 µs.

Now cut that job with a textbook tile: 64 token rows by 256 outputs. You get nine tiles. The H200 has 132 SMs, so 123 of them do nothing, and each of the nine must pull 533 GB/s to keep the bus full. Worse, each spends its time multiplying 63 rows of padding.

![Three grids of 132 SMs: 9 lit with the textbook tile, 36 lit after swapping operands, 108 lit after swapping and splitting K by three](/imgs/blogs/skinny-bf16-gemm-on-hopper-split-k-and-stream-k-1.webp)

The picture above is the mental model for this post. The bytes and the math never change. What changes is how many SMs the cut wakes up, and how much each one has to carry. `muse_bf16_proj`, the first problem of the [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded), was a contest in cutting. The challenge closed in November, so we can look back with SGLang's source, the public board and the winning serving build all open.

The basics of why one-token GEMMs starve a GPU are in [the skinny-matrix post](/blog/machine-learning/inference-engineering/gemm-for-decode-the-skinny-matrix-problem). Here we only apply them. I ran nothing on an H200: every number is from the challenge files, a cited source, or arithmetic you can redo.

## 1. Five layers, six values of m, one score

The problem times `out = x @ W.T` for five weights at six token counts. Decode steps bring m = 1, 16 or 32 tokens. Speculative verify blocks bring m = 8, 128 or 256. Each load runs all five layers 62 times, and the score is the geometric mean of the speedup over the six loads.

| Layer | Weight [n, k] | Size | m where math passes bytes |
|---|---|---|---|
| `qkv_gate` | [2304, 8192] BF16 | 37.7 MB | about 233 |
| `o` | [8192, 1024] BF16 | 16.8 MB | about 266 |
| `pooler` | [4096, 8192] BF16 | 67.1 MB | about 223 |
| `unpooler`, up to 8 tokens | [1024, 4096] BF16 | 8.4 MB | never reached |
| `unpooler`, above 8 | [8192, 4096] BF16 | 67.1 MB | about 223 |
| `router` | [256, 8192] FP32 | 8.4 MB | about 2,845 |

The last column comes from the judge's own floor formula: set $2mnk / 989\,\text{TFLOP/s}$ equal to $(\text{weights} + \text{tokens} + \text{outputs}) / 4.8\,\text{TB/s}$ and solve for m. The [roofline post](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops) derives it, using NVIDIA's [H200 figures](https://www.nvidia.com/en-us/data-center/h200/).

So the problem is really two problems. For m from 1 to 128, every shape is a **streaming job**: the kernel is as good as the bandwidth it sustains. At m = 256, three of the five layers tip over into **math jobs**, where the kernel is as good as the fraction of tensor cores it keeps busy.

![Three lanes on one microsecond axis showing the judge's floor for each of the five layers at 1, 32 and 256 tokens: pooler and unpooler dominate from 16 tokens up](/imgs/blogs/skinny-bf16-gemm-on-hopper-split-k-and-stream-k-6.webp)

The lanes show where the time sits. At one token the pooler is 48% of the floor. At 16 and 32 tokens, pooler and unpooler together are 68%. A trick that halves the router and slows the two wide layers by 5% loses at every m above 8. Tune the wide layers first.

## 2. First cut: put the weights in the M slot

Hopper's `wgmma` instruction multiplies a fixed M of 64 rows by an N you choose from 8 to 256 in steps of 8. If tokens sit in the M slot, one token pays for 64. Swap the operands so weight rows sit in M and tokens in N, and one token pays for 8.

Let us price one block for `qkv_gate`. One SM's share of peak is $989/132 = 7.49$ TFLOP/s.

- **Tokens in M, 256 outputs wide:** $2 \times 64 \times 256 \times 8192 = 268$ MFLOP, or 35.8 µs. The byte floor is 7.9 µs, so padding alone has made this a math job.
- **Weights in M, 8 token slots:** $2 \times 64 \times 8 \times 8192 = 8.4$ MFLOP, or 1.12 µs. Math is out of the way again.

The swap also makes the tiles narrower along n, so `qkv_gate` now has $2304/64 = 36$ of them instead of nine. The [CuTe DSL walkthrough](/blog/machine-learning/gpu-kernel-engineering/cute-dsl-a-hopper-gemm-in-python) builds this version step by step.

The benefit shrinks as m grows. At m = 256 both orientations give 36 tiles of 64 × 256, and padding is zero either way. The swap is a small-m tool, but it costs nothing at large m, so one orientation can cover the whole range.

**What the swap does not fix** is the count. Thirty-six blocks is still 27% of the chip. To reach 4.8 TB/s each lit SM must pull 133 GB/s. With 108 lit, each needs 44 GB/s. NVIDIA does not publish a per-SM ceiling for this path, so treat 133 as a warning rather than an impossibility, but it is the first thing to check when a profile shows the bus half idle.

## 3. Split-K: more pieces, same bytes

The remaining dimension is K. **Split-K** gives each block a slice of the weight's columns. Every slice produces a partial sum for the same outputs, and someone adds the partials at the end.

The nice property is that no weight is read twice. The cost is entirely in the partials, and it has a clean formula. Each of the s slices writes $m \times n$ values in FP32, 4 bytes each, and a reducer reads them back. Compared with the weight's $2nk$ bytes:

$$\text{extra traffic} = \frac{2 \times 4\,s\,m\,n}{2\,n\,k} = \frac{4\,s\,m}{k}$$

The output width n cancels. Only the split factor, the token count and K matter.

![Two heatmaps of partial-sum traffic as a share of weight bytes, for k of 8192 and 1024: near zero at one token, up to eight times the weight for the o layer at 256 tokens](/imgs/blogs/skinny-bf16-gemm-on-hopper-split-k-and-stream-k-4.webp)

Read the two grids against each other. For `qkv_gate` at one token, splitting by four adds 0.2% of traffic. For the `o` layer, K is only 1,024, and the same split at 32 tokens adds 50%. At 256 tokens it adds four times the weight itself.

That is the worst case, where partials go to HBM and come back. Some of them will stay in the 50 MB L2. But you do not want a kernel whose speed depends on that, and there is a better way out.

### Reduce inside the cluster

A **thread block cluster** is a group of blocks guaranteed to run at the same time on nearby SMs, able to write into each other's shared memory. The [Hopper overview](/blog/machine-learning/gpu-kernel-engineering/hopper-sm90-for-kernel-writers-wgmma-tma-clusters) covers the mechanics.

Make the cluster size equal the split factor. Each block computes its slice of K. It then pushes its partial sums straight into the shared memory of whichever block owns those outputs. The owner adds and stores. HBM sees the weights, the tokens and the final outputs, and nothing else. There is also no second kernel to launch, which matters when the whole call lasts a few microseconds.

Two rules keep this correct:

1. **Partials stay in FP32.** Rounding them to BF16 on the way is what breaks tolerances, and the router's 0.01% bound breaks first. The [accumulation post](/blog/machine-learning/gpu-kernel-engineering/accumulation-error-and-tolerance-budgets) has the numbers.
2. **Splitting is safe for the probe rows.** About one row in eight of the judge's input has a single nonzero entry. Only one slice contributes to it, so the sum is exact in any order.

## 4. How many slices? The wave problem

More slices are not always better. When blocks fill the SM's shared memory, one SM holds one block. Launch 144 blocks on 132 SMs and 12 of them wait for a second round, called a **wave**. The call then takes two rounds, and most of the chip sits idle in the second.

This matters most at m = 256, where math is the limit. Here is the planner I used, pure arithmetic with no GPU:

```python
# Illustrative planner: how evenly does one projection cut across 132 SMs?
from math import ceil

SMS, FLOPS = 132, 989e12          # H200: SM count, dense BF16 peak

def plan(n, k, m, tb, split):
    """64 weight rows per tile, tb token slots, K cut into `split` pieces."""
    pieces = n // 64 * ceil(m / tb) * split
    us = 2 * 64 * tb * (k / split) / (FLOPS / SMS) * 1e6   # one piece, padded
    waves = ceil(pieces / SMS)                             # one piece per SM
    return pieces, waves, waves * us

def stream_k(tiles, steps):
    """Cut tiles*steps into 132 equal runs; return each SM's (tile, k0, k1)."""
    total, runs = tiles * steps, []
    for sm in range(SMS):
        a, b = total * sm // SMS, total * (sm + 1) // SMS
        while a < b:                       # a run may cross a tile boundary
            t, k0 = divmod(a, steps)
            k1 = min(steps, k0 + b - a)
            runs.append((sm, t, k0, k1))
            a += k1 - k0
    return runs

n, k, m = 2304, 8192, 256                  # qkv_gate, verify 32
for s in (1, 2, 3, 4, 11):
    p, w, us = plan(n, k, m, 256, s)
    print(f"split {s:2d}: {p:3d} pieces, {w} wave(s), {us:5.2f} us")

runs = stream_k(n // 64, k // 16)          # wgmma consumes K 16 at a time
assert sum(k1 - k0 for *_, k0, k1 in runs) == n // 64 * (k // 16)
load = [sum(r[3] - r[2] for r in runs if r[0] == sm) for sm in range(SMS)]
print(f"stream-K: {len(runs)} runs, {max(load)} of {k // 16} steps on the busiest SM, "
      f"{max(load) / (k // 16) * plan(n, k, m, 256, 1)[2]:.2f} us")
print(f"tail pieces to merge: {len(runs) - n // 64}, "
      f"{(len(runs) - n // 64) * 64 * 256 * 4 / 1e6:.1f} MB of FP32")
```

Real output from `python3 -I`:

```console
split  1:  36 pieces, 1 wave(s), 35.83 us
split  2:  72 pieces, 1 wave(s), 17.91 us
split  3: 108 pieces, 1 wave(s), 11.94 us
split  4: 144 pieces, 2 wave(s), 17.91 us
split 11: 396 pieces, 3 wave(s),  9.77 us
stream-K: 156 runs, 140 of 512 steps on the busiest SM, 9.80 us
tail pieces to merge: 120, 7.9 MB of FP32
```

![Bars of padded math time for qkv_gate at 256 tokens against split factors 1 to 12, a sawtooth whose first good stop is 3, with the even split line at 9.77 microseconds](/imgs/blogs/skinny-bf16-gemm-on-hopper-split-k-and-stream-k-3.webp)

The curve is a sawtooth. Going from three slices to four makes the call 50% slower, because 144 just misses 132. Eleven slices land exactly on three full waves, but a cluster of eleven is not available: CUDA's portable maximum is eight blocks, and the cluster is what made the reduction cheap.

**Rule of thumb: pick the split that brings the block count just under 132, not over it.** For `qkv_gate` that is 3, giving 108. For the pooler it is 2, giving 128. The `o` layer and the full unpooler already have 128 tiles from n alone, so they need no split at all.

## 5. Stream-K: cut time, not tiles

Split-K cuts tiles into equal pieces and hopes the count divides well. **Stream-K** turns that around. Line up every K-step of every tile into one long queue, cut the queue into 132 equal runs, and give one to each SM. The [paper](https://arxiv.org/abs/2301.03598) by Osama and colleagues calls this "work-centric", and reports peak speedups of up to 14× and 6.7× over math libraries such as CUTLASS and cuBLAS across 32,824 problem shapes.

![Three schedules for 3 tiles of 8 steps on 4 SMs: tile-only and split-by-two finish at step 8 with idle SMs, stream-K gives each SM six steps and finishes at step 6](/imgs/blogs/skinny-bf16-gemm-on-hopper-split-k-and-stream-k-2.webp)

Notice what the toy pays for its even finish. Runs now start and end in the middle of tiles. Every tile that was cut leaves a tail piece that must find its owner and be added. The cuts fall in awkward places, so the owner is not always a cluster neighbour, and tails usually travel through global memory.

Now put it on `qkv_gate` at m = 256. Stream-K brings the math from 11.94 µs to 9.80 µs. In exchange it has 120 tail pieces of 64 × 256 FP32 values, 7.9 MB. Written and read back over HBM, that is 15.7 MB, or 3.3 µs at full bandwidth. The saving is 2.1 µs. Unless L2 absorbs the tails, **stream-K loses to a plain three-way split on the shape that suits it best.**

And consider the prize. That shape is one of five layers in one of six loads. Dropping 2.17 µs from a 53.8 µs load is 4.2% on that load, and $1.042^{1/6}$ is 1.007 on the score. The judge's confidence interval is at least ±1.5%. A perfect stream-K for `qkv_gate` would have been invisible.

For m at or below 128 the case is weaker still. Those calls wait on bytes, and an even split of the math does not make bytes arrive sooner.

So why know it? Because the conclusion depends on the shape. Stream-K earns its place when tiles are few, large and uneven: a grouped GEMM where experts receive different token counts, or attention where requests have different lengths. These projections were balanced enough.

## 6. The tile decides what fits in flight

For the streaming shapes, one more choice matters: how to spend each block's 227 KB of shared memory. A producer thread keeps a **ring** of stages full with TMA copies, as in [the producer and consumer pipeline](/blog/machine-learning/gpu-kernel-engineering/warp-specialization-producer-consumer-pipelines). Each stage holds a chunk of weights and the matching chunk of tokens.

![Four strips of 227 KB of shared memory drawn to scale at 1, 32, 128 and 256 tokens: weight bytes in the ring shrink from 192 KB to 32 KB as token chunks grow](/imgs/blogs/skinny-bf16-gemm-on-hopper-split-k-and-stream-k-5.webp)

With 64 weight rows and a K-chunk of 128, the weight part of a stage is always 16 KB. The token part is $m \times 128 \times 2$ bytes: 2 KB with 8 slots, 32 KB with 128. Tokens crowd out weights as m rises.

Does that hurt? Use Little's law: bytes in flight equal bandwidth times latency. Assume 1 µs of loaded latency, which NVIDIA does not publish, and the chip needs about 4.8 MB outstanding.

| m | Stages | Weights per block | Across 108 blocks | Against 4.8 MB |
|---|---|---|---|---|
| 1 | 12 | 192 KB | 21.2 MB | 4.4× |
| 32 | 9 | 144 KB | 15.9 MB | 3.3× |
| 128 | 4 | 64 KB | 7.1 MB | 1.5× |
| 256 | 4 | 32 KB | 3.5 MB | 0.7× |

At one token there is slack everywhere. At 128 the margin is thin while the shape is still waiting on bytes. At 256 it falls below one, which is tolerable only because math has become the limit. The setting for m = 256 halves the K-chunk to 64 so that four stages fit at all.

This is why one tile cannot serve every m. A 256-slot tile at one token pads 256 times and leaves room for a fraction of the ring. An 8-slot tile at 256 tokens reads each weight 32 times, once per token tile. **Match the token slots to m, then give everything left to weights.** The rules allowed this: branching on shapes and `config` was fine, branching on input values was not.

## Case studies from the board

### 1. The kernel SGLang already had

SGLang at `a55ab7d5`, the originally announced base, contains a Hopper one-token kernel, [`hopper_bf16_gemv.py`](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/ops/gemm/hopper_bf16_gemv.py). It uses no tensor cores: one warp computes one or two output rows and streams weights with evict-first loads. For `qkv_gate` its settings give $2304 / 8 = 288$ blocks, and no split at all. Its comments say cuBLAS ran at 3.2 to 3.9 TB/s on H200 for mid-sized weights, against a copy ceiling of 4.3 TB/s.

It only loads when you pass `--bf16-gemm-backend gemv`. The challenge baseline did not, and says so: its projections are cuBLAS on H200. The lesson is that at m = 1 you can skip `wgmma` altogether. The harder part is m = 8 to 128, where that kernel does not apply.

### 2. The winning serving build's table

The [serving track's winner](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) published its small-m kernel under Apache 2.0. It is a TileLang kernel with weights in M and split-K across a cluster, plus a lookup table keyed on shape. Expanding its table with its own `_config` formula gives:

| Layer | Split at m = 1 | Split at m = 32 | Split at m = 128 | Blocks |
|---|---|---|---|---|
| `qkv_gate` | 3 | 3 | 3 | 108 |
| `pooler` | 2 | 2 | 2 | 128 |
| `o` | 2 | 1 | 1 | 256, then 128 |
| `unpooler` slice | 4 | not used | not used | 64 |
| `unpooler` whole | not used | 1 | 1 | 128 |
| `router`, hi + lo | 6 | 6 | 6 | 48 |

The splits for `qkv_gate` and `pooler` are the ones our arithmetic picked. The `o` layer is split only up to 16 tokens, which fits the heatmap: K of 1,024 makes partials costly early. Its 256 blocks use rings of about 72 KB, so two can share an SM. The whole unpooler has no entry above 240 tokens, so the stock path takes that shape. There is no stream-K in this kernel. The same build does use stream-K in its prefill attention, where work is uneven.

### 3. The ceiling was closer than it looked

SGLang's time on the problem was 4,830.8 µs per decode step against a floor of about 2,390 µs, a ceiling of 2.02×. Rerun the floor formula at the 4.3 TB/s copy ceiling and it drops to 1.84×.

On the [public board](https://openkernelchallenge.dev/problems/muse_bf16_proj), read on 2026-12-31, the best entry shows 1.728×, tenth place 1.670× and the median 1.246× over 1,741 entries. The challenge says positions stay provisional until its reruns are done. The top entry is therefore at 85% of the floor and 94% of what the copy ceiling allows. Tenth place is 3.4% behind first.

## When to split, and when not to

| Situation | Reach for | Why |
|---|---|---|
| m at or below 32 | Weights in M, narrow token tile | Padding is the first thing to remove |
| Fewer than about 100 tiles | Split-K inside a cluster | Wakes idle SMs, partials never touch HBM |
| 128 tiles from n alone | No split | One wave already, and partials cost something |
| Small K, large m | No split | $4sm/k$ grows fast |
| Few, uneven tiles and math-bound | Stream-K | Even finish is worth the tails |
| m = 1 only | A plain load-based GEMV | No tensor cores needed |

Skip all of this if the profile shows bus utilization already near 90%. At that point a new cut cannot help. What remains is launching fewer kernels, the subject of [fusing the projections into one launch](/blog/machine-learning/gpu-kernel-engineering/fusing-the-projections-into-one-launch), or moving fewer bytes, as in [lossless repacking](/blog/machine-learning/gpu-kernel-engineering/lossless-weight-repacking-in-prepare).

## On the board

> **On the board.** *Moved:* `muse_bf16_proj` directly, all 30 shapes, and the dense projections inside `muse_decode_layer` and `muse_prefill_layer`. *Lever:* weights in M, a token tile matched to m, and a cluster split that lands just under 132 blocks, starting with the pooler and unpooler. *Rule fence:* weights stay BF16 (the router may run as a BF16 hi + lo pair with FP32 accumulation), output within 1% and 0.01% for the router, branching on shape allowed but not on values, no host syncs under the CUDA graph, and nothing cached from `data` between calls.
