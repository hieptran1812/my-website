---
title: "Flash-Decoding: Splitting the KV Cache for 80K Contexts"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How to spread one query over 132 SMs: the log-sum-exp merge, the split count SGLang's FA3 picks for each scored shape, and why full and sliding attention layers need opposite plans."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "flash-decoding", "flashattention", "attention", "kv-cache", "h200", "llm-inference", "long-context", "sglang"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 14
---

At batch 1, SGLang's attention kernel sees two layers of Muse Spark Open that look almost the same in code and behave like opposites on the chip. A full-attention layer scans 80,001 keys. A sliding layer scans 2,048. Work through the split schedule SGLang's FlashAttention-3 fork would pick for each, and the full layer lights up 114 of the H200's 132 streaming multiprocessors (SMs). The sliding layer lights up 16.

![Two grids of 132 SMs: 114 lit for the full-attention layer and 16 lit for the sliding layer at batch 1](/imgs/blogs/flash-decoding-split-kv-for-80k-contexts-1.webp)

The diagram above is the mental model for this post. Decode attention has one short query and one very long strip of keys, so the only way to fill a big GPU is to cut the strip and hand the pieces out. That is Flash-Decoding. The cutting is easy. Knowing how many pieces to cut, and what it costs to glue the answers back, is where `muse_attention_decode` was decided in the [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded). The challenge ended on 2026-11-19, so this is a look back.

The basic Triton version of a split kernel is in [the paged attention post](/blog/machine-learning/inference-engineering/paged-attention-kernel-by-hand). Here we apply it to one harness, one model and one pinned baseline.

## 1. Why one query cannot fill the chip

Each H200 in the challenge holds 16 query heads and 2 key/value heads. Eight query heads share each KV head, so an attention kernel packs those 8 rows together and reads the keys once (the [head-packing post](/blog/machine-learning/gpu-kernel-engineering/gqa-head-packing-and-a-paged-fp8-cache-with-page-size-one) covers that trick). After packing, a one-token decode step at batch 1 is just **two** independent jobs: one per KV head.

Two jobs on 132 SMs is 1.5% of the machine. Each job must stream 80,001 tokens × 64 dims × 2 (key and value) × 1 byte = 10.24 MB. An even share of H200's [4.8 TB/s](https://www.nvidia.com/en-us/data-center/h200/) is about 36.4 bytes per nanosecond per SM. At that rate one SM needs 281 µs for its strip. The judge's floor for the whole shape is 4.3 µs.

[Flash-Decoding](https://princeton-nlp.github.io/flash-decoding/) (October 2023) named the fix in three steps: split the keys and values into chunks, attend to each chunk in parallel, then reduce over the chunks. Its own A100 microbenchmark takes batch 1 at 131,072 tokens from 4,592.2 µs to 106.6 µs.

| Question | Tempting answer | What this problem says |
| --- | --- | --- |
| How many splits? | As many as fit | Occupancy is a sawtooth, not a ramp |
| Does the merge cost bandwidth? | It writes extra data to memory | 0.24 MB against 20.5 MB read |
| So the merge is free? | Yes | No: it adds a launch and a serial loop |
| One plan for both layer types? | Same kernel, so yes | One is bound by bytes, the other by latency |

## 2. The merge: every slice reports its answer and its weight

**Rule of thumb: a slice must return two things, its normalized output and the log of the mass it saw.**

Think of four pollsters covering four districts. Each reports an average. You cannot average the averages, because the districts have different populations. Each pollster must also report a head count. For softmax, the head count is the sum of the exponentials, kept in log form so it cannot overflow. For slice $i$ with scores $s_j$:

$$
\text{lse}_i = \log \sum_{j \in i} e^{s_j}, \qquad
o = \sum_i \frac{e^{\text{lse}_i}}{\sum_k e^{\text{lse}_k}} \, o_i .
$$

![A key strip in four slices with log-sum-exp values 2, 1, 3 and 0, and two stacked bars comparing weighted merge shares with a plain average](/imgs/blogs/flash-decoding-split-kv-for-80k-contexts-2.webp)

With log-masses 2.0, 1.0, 3.0 and 0.0, the correct shares are 23.7%, 8.7%, 64.4% and 3.2%. A plain average gives each slice 25% and is simply a different function. This script checks it on the challenge's shape: 80,001 random keys, head dimension 64, and the model's 5.473 query scale.

```python
import numpy as np
rng = np.random.default_rng(0)
n, d = 80001, 64
q = rng.standard_normal(d); q *= 5.473 / np.sqrt((q**2).mean())   # QK-norm scale
K, V = rng.standard_normal((n, d)), rng.standard_normal((n, d))

def attend(lo, hi):                       # one slice: normalized output and its log-mass
    s = K[lo:hi] @ q / 8
    m = s.max(); w = np.exp(s - m)
    return w @ V[lo:hi] / w.sum(), m + np.log(w.sum())

def merge(o, lse):                        # weight each slice by the mass it saw
    w = np.exp(lse - lse.max())
    return (w / w.sum()) @ o

ref, _ = attend(0, n)
err = lambda x: np.linalg.norm(x - ref) / np.linalg.norm(ref)
print("splits   lse merge   fp16 lse   plain mean")
for S in (2, 4, 57, 132):
    cut = np.linspace(0, n, S + 1).astype(int)
    o, lse = map(np.array, zip(*(attend(a, b) for a, b in zip(cut, cut[1:]))))
    print(f"{S:6}   {err(merge(o, lse)):9.1e}   {err(merge(o, np.float16(lse))):8.1e}   {err(o.mean(0)):10.2f}")
```

Output (NumPy, FP64):

```console
splits   lse merge   fp16 lse   plain mean
     2     9.2e-15    3.9e-03         0.29
     4     8.2e-15    1.1e-03         0.37
    57     7.6e-15    5.1e-03         0.94
   132     7.6e-15    3.9e-03         1.00
```

The merge is exact to rounding at any split count. The plain mean is a 94% error at 57 splits. The middle column is a practical warning. Storing the log-mass in FP16 costs up to about half a percent of relative error by itself, because an error in the exponent becomes a relative error in the weight. The judge's output bound lands between 3% and 15%, so that would pass, but it spends budget you want for [FP8 queries and the rest](/blog/machine-learning/gpu-kernel-engineering/accumulation-error-and-tolerance-budgets). Keep the log-mass in FP32. It is one float per row per slice. FA3 [keeps both the partial outputs and the log-masses in FP32](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/flash_api.cpp).

## 3. How many splits? Read the baseline first

**Rule of thumb: count tiles against 132 before you count anything else.**

SGLang at `a55ab7d5`, the originally announced base, builds FA3 from a pinned fork, `sgl-attn` at `f89bc23`. The split count comes from two places. A host-side [heuristic](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/heuristics.h) computes an upper bound: for each candidate split count it computes how well the tiles fill whole waves of 132 SMs, finds the best efficiency, and takes the smallest count within 85% of it. Then a small [prepare kernel](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/flash_prepare_scheduler.cu) sets each request's actual count from its length, aiming at 1.1 × the average blocks per SM.

The efficiency curve is a sawtooth, because the last wave is only useful when it is full.

![Bar charts of SM slot use against split count for batch 16 and batch 32, rising to 97 percent, then dropping when tiles spill into a second wave](/imgs/blogs/flash-decoding-split-kv-for-80k-contexts-3.webp)

At batch 16, each extra split adds 16 × 2 = 32 tiles. Four splits make 128 tiles, 97% of the chip. Five make 160, which needs two waves and wastes 39% of the slots. At batch 32 the sweet spot is 2.

I transcribed the relevant logic into a model you can run without a GPU. It covers the shapes the challenge scored. It counts work in the 128-key blocks FA3 uses for this head size with a short query.

```python
# Illustrative model of the FA3 split choice SGLang pins (sgl-attn f89bc23).
# It counts 128-key blocks of work. It does not measure microseconds.
import heapq, math, random
SMS, HKV, BM, BN = 132, 2, 64, 128      # 8 query heads per KV head, packed as rows

def split_cap(B, L, loaded):            # heuristics.h: num_splits_heuristic
    mblocks = math.ceil(B * L * 8 / BM) * HKV
    waves = [mblocks * s / SMS for s in range(1, min(128, math.ceil(loaded / BN)) + 1)]
    eff = [w / math.ceil(w) for w in waves]
    return next(i + 1 for i, e in enumerate(eff) if e >= 0.85 * max(eff))

def dynamic_splits(lens, cap):          # flash_prepare_scheduler.cu
    nb = [math.ceil(n / BN) for n in lens]
    per_sm = math.ceil(sum(nb) * 1.1 * HKV / SMS)
    return [max(min(math.ceil(n / per_sm), cap), 1) for n in nb]

def cut(blocks, s):                     # block.h: get_n_block_min_max
    step = math.ceil(blocks / s)
    return [min(step, blocks - i) for i in range(0, blocks, step)]

def finish(tiles):                      # a free SM grabs the next tile
    sm = [0] * SMS
    for t in sorted(tiles, reverse=True):
        heapq.heappush(sm, heapq.heappop(sm) + t)
    return max(sm)

for layer in ("full", "sliding"):
    for B, L in ((1, 1), (16, 1), (32, 1), (1, 8), (16, 8), (32, 8)):
        n = 80000 + L
        keys = n if layer == "full" else 2047 + L
        s = dynamic_splits([n] * B, split_cap(B, L, n if layer == "full" else 2048 + BM))[0]
        tiles = cut(math.ceil(keys / BN), s) * HKV * B
        print(f"{layer:7} B={B:2} L={L}  splits={s:2}  working tiles={len(tiles):3}  biggest={max(tiles)} blocks")

rng = random.Random(0)
for B in (16, 32):                      # "agentic" lengths: 80,000 +/- 7.5%
    ratio, spill = [], 0
    for _ in range(2000):
        lens = [int(80000 * (1 + 0.075 * rng.uniform(-1, 1))) + 1 for _ in range(B)]
        blocks = [math.ceil(n / BN) for n in lens]
        splits = dynamic_splits(lens, split_cap(B, 1, max(lens)))
        tiles = [t for n, s in zip(blocks, splits) for t in cut(n, s) * HKV]
        spill += len(tiles) > SMS
        ratio.append(finish(tiles) / (sum(blocks) * HKV / SMS))
    ratio.sort()
    print(f"B={B}: finish / even cut  median {ratio[1000]:.2f}  p95 {ratio[1900]:.2f}  second wave in {spill / 20:.1f}% of draws")
```

Output:

```console
full    B= 1 L=1  splits=57  working tiles=114  biggest=11 blocks
full    B=16 L=1  splits= 4  working tiles=128  biggest=157 blocks
full    B=32 L=1  splits= 2  working tiles=128  biggest=313 blocks
full    B= 1 L=8  splits=57  working tiles=114  biggest=11 blocks
full    B=16 L=8  splits= 4  working tiles=128  biggest=157 blocks
full    B=32 L=8  splits= 2  working tiles=128  biggest=313 blocks
sliding B= 1 L=1  splits=15  working tiles= 16  biggest=2 blocks
sliding B=16 L=1  splits= 4  working tiles=128  biggest=4 blocks
sliding B=32 L=1  splits= 2  working tiles=128  biggest=8 blocks
sliding B= 1 L=8  splits=15  working tiles= 18  biggest=2 blocks
sliding B=16 L=8  splits= 4  working tiles=128  biggest=5 blocks
sliding B=32 L=8  splits= 2  working tiles=128  biggest=9 blocks
B=16: finish / even cut  median 1.10  p95 1.11  second wave in 2.1% of draws
B=32: finish / even cut  median 1.10  p95 1.47  second wave in 15.6% of draws
```

**The full layers are nearly solved.** 114 to 128 working tiles out of 132 is a respectable schedule.

**The sliding layer at batch 1 is an accident.** The heuristic caps it at 15 splits, and the prepare kernel sizes the split from the request's *whole* 80,001-token length, not its 2,048-token window. So it asks for 15 splits of a window that is only 16 blocks long. The block range rounds up to 2 blocks per split, the first 8 splits take everything, and the other 7 find nothing to do. Two KV heads times 8 gives 16 working tiles.

**The verify block barely changes the plan.** Eight query tokens times 8 heads is 64 packed rows, exactly one tile. The scan covers the same keys with the same splits. What changes is the math per byte, which is [the verify post's](/blog/machine-learning/gpu-kernel-engineering/speculative-verify-blocks-8-token-causal-decode-attention) subject.

## 4. The cliff at batch 32

The scored batches use "agentic" lengths, uniform in 80,000 ± 7.5%. A split count is an integer, so a request just over a threshold gets a whole extra split.

![Schedules for batch 32: 128 tiles finish in one wave at 334 blocks, while 134 tiles spill a thin second wave that finishes at 449](/imgs/blogs/flash-decoding-split-kv-for-80k-contexts-4.webp)

At batch 32 the average target works out to about 334 blocks per SM. A request longer than 668 blocks (85,504 tokens) gets 3 splits instead of 2, or 2 extra tiles over its two KV heads. At 128 tiles the chip has 4 spare SMs. Two long requests fit. Three make 134 tiles, and the last two tiles wait for someone to finish (the figure shows representative SMs).

In 2,000 random draws of 32 lengths, 15.6% spilled into a second wave, and the finish line at the 95th percentile moved to 1.47× an even cut. At batch 16 it happened in 2.1% of draws. Even without a spill, the median is 10% over perfect, because 4 SMs sit idle and the other tiles differ in length.

Be careful with that 1.47. It is a work count that assumes each SM streams at a fixed rate. On a shape where HBM is the limit, the SMs still running inherit bandwidth from the idle ones, so the real penalty is smaller.

### The fix: cut the work, not the requests

The cleaner design is to stop choosing a split count per request. Lay all ${2B}$ strips end to end, and give SM number $i$ the blocks from $i \cdot N/132$ to $(i+1) \cdot N/132$. This is stream-K, the same idea the [skinny GEMM post](/blog/machine-learning/gpu-kernel-engineering/skinny-bf16-gemm-on-hopper-split-k-and-stream-k) uses for projections.

At batch 32 with equal lengths, $N$ is 626 × 64 = 40,064 blocks, or 303.5 per SM. Every SM gets 303 or 304. An SM's range may cross from one strip into the next, so it can emit two partials or more. The count is bounded: at most 131 interior cuts on top of 64 strips, so at most 195 partials against 128 for FA3's plan. You trade a few more partials for no cliff and no 10% rounding.

The [winning serving build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) went this way for its global layers: a persistent grid of one thread block per SM, all requests' keys split into partial slots, then a combine kernel. For prefill it also fixes the order in which cut pieces merge, so results repeat from run to run.

## 5. The merge costs launches, not bytes

**Rule of thumb: the second kernel is cheap in megabytes and expensive in microseconds.**

![A large square for 20.5 MB of cache read next to a tiny one for 0.24 MB of partials, with the merge's launch and serial costs listed](/imgs/blogs/flash-decoding-split-kv-for-80k-contexts-5.webp)

At batch 1 on a full layer, the partials are 57 splits × 16 heads × 64 floats × 4 bytes = 233 KB, plus 3.6 KB of log-masses. The scan reads 20.5 MB, about 86 times more. Bandwidth is not the problem. The shape of the combine kernel is. FA3's [combine](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/flash_fwd_combine_kernel.h) works on tiles of 16 rows by 64 columns. At batch 1 with one query token there are exactly 16 rows, so the grid is **one thread block**. That block reads the partials split by split through a four-stage buffer, with three loads in flight. Merging 57 splits therefore takes about 57 / 3 = 19 memory round trips, one after another.

Put rough numbers on it, with an assumed (not measured) 300 ns per trip. For $S$ splits per KV head, with at most 66 useful:

$$
T(S) \approx \underbrace{\frac{281\ \mu s}{S}}_{\text{scan}} + \underbrace{0.1\ \mu s \times S}_{\text{merge}}
$$

At $S = 57$ that is 4.9 + 5.7 = 10.6 µs. The minimum sits at $S = \sqrt{281 / 0.1} \approx 53$, also about 10.6 µs. In this model FA3's split count is already close to the best one **for that merge**, and more than half the time is gluing. Tuning `num_splits` cannot fix it. Changing the merge can:

- **Widen it.** Give each thread block fewer rows, or have several blocks each merge a group of splits, then merge the groups. Because log-masses add associatively, a tree is legal.
- **Deepen it.** The 233 KB of partials is just over one block's 227 KB of shared memory on Hopper, but two blocks hold it easily. Post every load at once and wait once.
- **Remove it.** Let the scanning blocks exchange partials directly through distributed shared memory in a [thread-block cluster](/blog/machine-learning/gpu-kernel-engineering/hopper-sm90-for-kernel-writers-wgmma-tma-clusters), with no global round trip. A cluster has a portable limit of 8 blocks, so this suits short strips, not 57 slices.
- **Hide it.** The gated output norm has to run after the merge anyway. Doing it inside the merge kernel deletes a launch, which is the subject of [the fusion post](/blog/machine-learning/gpu-kernel-engineering/fusing-qk-norm-rope-and-the-sigmoid-gate-into-attention).

## 6. Sliding layers have the opposite problem

**Rule of thumb: if the bytes would fit in the memory pipe at once, stop splitting for bandwidth.**

To run memory at full speed, a GPU must keep bandwidth × latency bytes in flight. With 4.8 TB/s and an assumed loaded latency of 600 ns, that is 2.88 MB.

![A memory pipe holding 2.88 MB: the 0.52 MB sliding window fills 18 percent of it, while the full layer fills 7.1 of them](/imgs/blogs/flash-decoding-split-kv-for-80k-contexts-6.webp)

A full layer moves 20.5 MB, about 7.1 pipe-loads, so there is a steady state and the goal is to stay in it. A sliding layer at batch 1 moves 2,048 × 256 bytes = 0.52 MB. That is 18% of one pipe-load. There is no steady state. If you post all the loads at once, the scan costs about one memory latency, and the rest of the kernel's time is launch, query preparation, merge and output.

That is why the judge's 0.1 µs floor on this shape is unreachable, as [the roofline post](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops) argued. It also turns the lesson of the opening figure around. Going from 16 busy SMs to 132 on a sliding layer would not make it eight times faster. Cutting each head's 2,048 keys into 66 slices would leave 31 keys apiece and a far bigger merge.

| | Full layer, batch 1 | Sliding layer, batch 1 |
| --- | --- | --- |
| Keys per KV head | 80,001 | 2,048 |
| Bytes scanned | 20.5 MB | 0.52 MB |
| Judge's floor | 4.3 µs | 0.1 µs |
| Bound by | bandwidth | latency and launches |
| Weight in the step | 16 | 46 |
| Good plan | one block per SM, even cuts | one small cluster per request |
| Good merge | wide or deep combine | in shared memory, same launch |

The winning build's sliding kernel shows the second column in practice. Up to batch 15 it gives each request a cluster of **8** thread blocks. Each holds five 64-key tiles, so the cluster holds 2,560 keys, enough for the 2,048-token window plus the new block. Every block posts its whole share of loads before waiting on the previous kernel, so the loads overlap that kernel's tail. At batch 1 that is at most 8 busy SMs, fewer than FA3's 16, because occupancy was never the limit there.

The weights make this matter. One decode step runs the sliding shape 46 times and the full shape 16 times. At batch 1, every microsecond of fixed cost saved on a sliding layer counts 46 times. At batch 32 the balance flips: the floors are 46 × 3.3 = 152 µs for sliding layers and 16 × 126.4 = 2,022 µs for full ones. The score is a geometric mean over loads, so a kernel needs both.

## 7. Reading the baseline as launches

The cached `baseline.py` makes the fixed cost visible. For one attention call, SGLang runs a fused QK-norm kernel, casts and a cache store, a query cast to FP8, FA3 itself, and a separate norm-and-gate kernel. With splits on, FA3 is a scan plus a combine. On sliding layers and verify blocks no prebuilt schedule is passed in (`scheduler_metadata` is `None`), so FA3 also runs its prepare step inside the timed call. On full decode layers the schedule arrives with the inputs.

This is most likely where a good share of the gap between SGLang's 3,766.3 µs per step and the roughly 560 µs floor lives, at least at small batch. I have not profiled it, and the challenge sources don't break the time down by launch. [An Nsight profile](/blog/machine-learning/gpu-kernel-engineering/reading-an-nsight-compute-profile) would settle it in one run: if the scan's HBM throughput is high while it runs and the timeline between scans is long, stop touching the scan.

### A design order that follows

1. **Branch on the layer type.** `config["window"]` is static, so two kernels are allowed under CUDA graphs.
2. **Sliding:** one launch, small clusters, loads posted early, merge in shared memory.
3. **Full:** one persistent block per SM, even cuts across all requests, then a wide merge fused with the output norm and gate.
4. **Clamp to the window before choosing splits.** The 7 empty splits above are what happens when you don't.
5. **Test the edges.** The correctness suite includes a 10-token context, a 2,047-token one, a 1,048,576-token one, and keys planted right at the window's edge. An off-by-one at a slice boundary double-counts or drops one key.

## When to split, and when not to

**Split** when independent jobs are far fewer than SMs and each job is many times larger than the pipe. Long-context decode at small batch is the textbook case.

**Split evenly, not per request,** when the tile count lands near a multiple of your SM count. That is where small length differences cause a second wave.

**Do not split further** when the scan is already about one memory latency, or when the number of requests alone fills the chip. With 66 or more requests here, two KV heads each would already cover 132 SMs.

**Never split finer than you can merge.** A serial merge grows with $S$ while the scan shrinks. Look at both terms before turning the knob.

## On the board

> **Moves:** `muse_attention_decode`, most of all the full-attention shapes at batch 16 and 32 (floors of 63.2 and 126.4 µs, weight 16) and the batch 1 loads, where launches dominate. The same code sits inside `muse_decode_layer`.
>
> **Lever:** even cuts across all requests for full layers, a small shared-memory cluster per request for sliding ones, and a merge that is wide instead of serial.
>
> **Rule fence:** every key in the window or context had to be attended. A slice whose log-mass comes out tiny could not be skipped, and neither could its values: no top-k, sparse or block-skipping attention. The cache stayed FP8 and queries could go to FP8 E4M3, no coarser. The split plan had to be computed on the device or from shapes, since a CUDA graph replay allows no host sync and no host branching on the lengths.
