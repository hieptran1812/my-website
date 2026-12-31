---
title: "Fusing QK-Norm, RoPE and the Sigmoid Gate into the Attention Kernel"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "Which of the small ops around Muse Spark's attention belong before the softmax loop, which belong after the last key, which never needed to exist, and how each wrong placement shows up in the output error."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "attention", "qk-norm", "rope", "gated-attention", "kernel-fusion", "flashattention-3", "h200", "sglang"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 14
---

SGLang's attention step for Muse Spark Open ran at least seven kernels to compute one attention output. Only one of them was attention. The other six prepared or cleaned up small rows of numbers.

At one request, the six small ones are the expensive part. The Open Kernel Challenge put the floor for a sliding-window layer at 0.1 µs, since it reads only 0.52 MB of cache. No kernel launch is that cheap. So the obvious advice is to fuse everything into the attention kernel. The interesting question is *where*. An attention kernel has a loop in the middle, often split across many thread blocks, and most of these ops are legal on only one side of it.

![The input row for one token drawn to scale: q, k and v are needed before the softmax loop, the gate only after it](/imgs/blogs/fusing-qk-norm-rope-and-the-sigmoid-gate-into-attention-1.webp)

The diagram above is the mental model. Think of a restaurant kitchen. Some ingredients must be prepped before the stove is lit, and the garnish goes on after the dish is plated.

The challenge closed on 2026-11-19, so this is a look back. Timings here are derived or explicitly assumed. The error figures come from running the published `reference.py` on a CPU, with small variants of it that I wrote, over five random inputs per case. Kernel basics for the two ops are in [writing RMSNorm and RoPE kernels](/blog/machine-learning/inference-engineering/writing-your-first-inference-cuda-kernel-rmsnorm-and-rope).

## The computation

Here is the task's own pseudocode, for one token at position `p`:

```python
q, k, v, gate = split(qkv[t])   # the fused projection output
q = rmsnorm(q) * 5.473;  k = rmsnorm(k)
q, k = rope(q, p), rope(k, p)   # sliding layers
cache[cache_loc[t]] = fp8(k), fp8(v)
a = softmax(q @ K.T / 8) @ V    # up to p: window or all
out = rmsnorm(a) * sigmoid(gate)
```

[Query-key normalization](https://arxiv.org/abs/2010.04245) dates from 2020 and keeps attention logits from blowing up in training. Output gating was studied closely in [Gated Attention for Large Language Models](/blog/paper-reading/large-language-model/gated-attention-for-large-language-models-non-linearity-sparsity-and-attention-sink-free).

What matters to a kernel writer is the shape of the data. Each GPU holds 16 query heads and 2 key/value heads of 64 dimensions. One token's row is therefore 1,024 numbers of q, 128 of k, 128 of v and 1,024 of gate. In BF16 that is 2,304 × 2 = 4,608 bytes. All norms are per head, over 64 numbers.

## What the baseline launches

Reading `baseline.py` for a scored case (cache scales of 1), the launches are:

| # | Launch | Reads | Writes, per token |
| --- | --- | --- | --- |
| 1 | `FusedQKNorm`: norm q and k, RoPE if sliding | qkv | q 2,048 B, k 256 B |
| 2 | cast k to FP8 | k | 128 B |
| 3 | cast v to FP8 | qkv | 128 B |
| 4 | `store_cache` | FP8 k and v | cache row, 256 B |
| 5 | cast q to FP8 | q | 1,024 B |
| 6 | FlashAttention-3 | FP8 q, cache | 2,048 B |
| 7 | `rms_norm_gate` | attention output, gate | result, 2,048 B |

That is a minimum: FlashAttention-3 can add launches when it splits long contexts.

![Seven separate launches bouncing intermediates through GPU memory, against one fused kernel with none](/imgs/blogs/fusing-qk-norm-rope-and-the-sigmoid-gate-into-attention-2.webp)

The zigzag looks like a bandwidth problem. It is not. Add up the intermediates: 2,048 + 256 + 128 + 128 + 1,024 + 2,048 = 5,632 bytes written, and the same read back. For the largest scored step, 32 requests of 8 tokens, that is 256 × 11,264 = 2.88 MB. At 4.8 TB/s, that is 0.6 µs.

**The cost is the launches themselves.** Each one has to start, wait for its predecessor's data, miss the cold cache once, and drain.

How much is it worth? The challenge does not publish a per-launch cost, so take 1 µs as an assumption, purely to size the prize. A step runs 46 sliding and 16 full layers. One launch per layer is then 62 µs per step.

- SGLang's average was 3,766.3 µs per step. Removing six launches would save 372 µs, about 10%, for a 1.11× speedup.
- The published floors for the "decode 1" load sum to 46 × 0.1 + 16 × 4.3 = 73.4 µs per step. A single leftover launch would cost nearly as much as the entire floor.

Every load counted equally in the geometric mean, and two of the six loads had one request. That is where fusion pays. At 32 requests with 80,000-token contexts, the loop over the keys dominates and you should be reading [the split-KV post](/blog/machine-learning/gpu-kernel-engineering/flash-decoding-split-kv-for-80k-contexts) first.

## A cheap first rung, with a trapdoor

You do not need to write CUDA to start. At `a55ab7d5`, the originally announced base, SGLang's own [`FusedQKNorm`](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/ops/muse_spark_v12/fused_qk_norm.py) takes an optional `kv_store` argument. Pass it the FP8 cache and it also casts k and v, writes them at `cache_loc`, and returns q already in FP8. Launches 1 to 5 become one. Seven become three. The challenge's baseline file simply does not pass that argument.

There are two catches in the source. First, it requires cache scales of exactly 1. Two of the sixteen tests used 1/64.

Second, it skips cache row 0. The comment reads "Slot zero is reserved for CUDA-graph padding", which is true in SGLang's server. In the challenge, row 0 was a live row, and the baseline says so while passing `reserved_skip_index=-1` to the store op. A token assigned to row 0 would silently never be cached.

Would the judge notice? In a scored verify step, 8 new rows per request are drawn from a pool of about 80,000 per request. That hits row 0 in roughly one call in 10,000. In the tests with 64-token pages, row 0 is the first row of a page, so it is written only when a position is a multiple of 64. A bug that rare can pass every run you submit. Read what a borrowed op assumes about its surroundings.

## Before the loop: the prologue

The prologue turns a raw token row into something the loop can use. The order is fixed: normalize, rotate, round to FP8, store.

**The norm on q is one number per head.** RMS norm multiplies all 64 entries by the same scalar. Rotation preserves length, so the scalar passes through RoPE unchanged and can move into the softmax multiplier, together with 5.473/8. SGLang already folds the 5.473 there. Folding the norm too, and rounding the raw q to FP8, gave 6.5% output error against 6.3% on a sliding layer, which is noise. I would still normalize first when q goes to FP8. A normalized head has length 8, so no entry can exceed 8, while a raw projection output has no guaranteed ceiling below E4M3's 448. If you keep q in BF16, fold it.

**The norm on k is not optional.** The key is stored and read by every later step, so it must be normalized, rotated and rounded before it lands in the cache. Format details are in [the FP8 cache post](/blog/machine-learning/gpu-kernel-engineering/fp8-e4m3-kv-cache-scales-and-in-kernel-dequant).

**RoPE needs 32 sines and 32 cosines per token, shared by all heads.** The baseline looks them up in a table of $2^{21}$ positions × 64 FP32 numbers, which is 512 MiB. A token uses 256 bytes of it. The lookup is also a dependent load: fetch the position, wait, then fetch the table row. With a cold L2 those are two full memory latencies in series. Computing 32 sine-cosine pairs in the kernel removes the second one, and a thread block has 256 threads to share the work.

Precision is safe if you stay in FP32. At positions from 74,000 to 86,000, the FP32 angle differs from the FP64 one by at most 0.0055 radians, and the rotation error is 0.08% overall. The reference uses the same FP32 formula. Never let the position itself pass through BF16. At 80,000, neighboring BF16 values are 512 apart. The rotation error becomes 90%: effectively random positions.

**Do not chase bit equality with the baseline.** Its kernel rounds to BF16 after the norm, again after the rotation, and then to FP8. A fused prologue goes straight from FP32 to FP8. On 200,000 random keys, 4.4% of the resulting bytes differ, yet the error against the exact key is 2.65% direct and 2.67% through the chain. The judge allows 8% on new cache entries.

### The race inside your own launch

This is the bug I would look for first in any fused attention kernel. The token attends to itself, so its own k and v are part of the loop. In the baseline, launch 4 finishes writing before launch 6 reads. Merge them, and one thread block may be reading the cache row that another is still writing.

The fix is to never read it. Limit the cache loop to old rows, and place the new keys into the last tile directly from registers.

![Tiles of 64 keys: at decode the last key of tile 32 comes from registers, at verify the last eight do, spilling into tile 33](/imgs/blogs/fusing-qk-norm-rope-and-the-sigmoid-gate-into-attention-5.webp)

A decode step on a sliding layer covers 2,047 old keys and 1 new one: exactly 32 tiles of 64. A verify block of 8 tokens spans 2,047 + 8 = 2,055 keys, which is 32 tiles plus 7 keys. You need a 33rd tile that is mostly masked. The [verify post](/blog/machine-learning/gpu-kernel-engineering/speculative-verify-blocks-8-token-causal-decode-attention) covers the causal mask inside those eight.

I simulated losing the race by letting the loop see whatever bytes were in the slot before the write. In the reference's inputs, that is an unrelated key and value:

| Case, one request | Mean output error | Range over 5 inputs |
| --- | --- | --- |
| Sliding, 1 token | 16.6% | 3.0% to 37.1% |
| Full, 1 token | 9.6% | 0.01% to 33.5% |
| Sliding, 8 tokens | 50.1% | 42.9% to 53.3% |
| Full, 8 tokens | 21.1% | 16.9% to 28.3% |

Look at the second row. On some inputs the stale key gets almost no attention and the error is 0.01%. Test with 8 tokens, where the race cannot hide.

## Overlap: hide the prologue under the first loads

![One thread block over time: with loads issued first, the prologue runs while the first tiles are in flight](/imgs/blogs/fusing-qk-norm-rope-and-the-sigmoid-gate-into-attention-6.webp)

The old keys and values do not depend on the new token at all. They depend on the page table and the lengths. So issue those loads first, then do the prologue while they are in flight.

The same reasoning extends past the kernel boundary. With programmatic dependent launch, a kernel can start before its predecessor finishes, and only the part that reads the predecessor's output has to wait. In the full decoder layer, only the q, k, v and gate row comes from the previous kernel. In the [winning serving build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build), each thread block issued its whole share of key/value loads before waiting on the previous launch.

If you split one request across many thread blocks, each block needs q. Recomputing it everywhere is fine. For a full layer split over all 132 SMs with 8 tokens, reading 2,048 bytes of q per token per block adds up to 2.16 MB, a tenth of the 20.48 MB of keys and values, and it comes mostly from L2. The cache write belongs to one block only, the one that owns the newest keys.

## After the loop: the epilogue

### The norm must wait for every key

Softmax attention is a weighted sum, so it can be split. Each block handles some keys and keeps a partial sum, and the partials are combined later. It is tempting to apply the norm and gate to each partial too.

![Two partial sums as vectors: adding then normalizing keeps the direction, normalizing first swings it by 23 degrees](/imgs/blogs/fusing-qk-norm-rope-and-the-sigmoid-gate-into-attention-3.webp)

A partial's length says how much attention its keys received. RMS norm sets every length to the same value, so a block of ignored keys gets the same vote as the block with the answer. Splitting a sliding window into eight parts and normalizing each gives 81.3% error. On a full layer it is 42.6%. Normalizing again after the merge does not bring the information back.

The gate has a subtler constraint. It multiplies each of the 64 dimensions by a different number, which is linear, so it can move through the sum over keys. It cannot move through the norm, because it changes the length being measured. Gate first and the error is 84.1%. The safe order is fixed: merge, norm, gate.

This decides the structure of a split kernel. The epilogue belongs to whoever does the merge: a cluster of blocks exchanging partials over shared memory, or a small second launch that combines them. Either way, the norm and gate cost no launch of their own.

### The row sum you can delete

Softmax ends with a division by the row sum $Z = \sum_t e^{\ell_t - m}$, where $\ell_t$ is a logit and $m$ the row maximum. Write $\hat a$ for the sum before that division, so $a = \hat a / Z$. Put it into the output norm:

$$
\text{rmsnorm}(a) = \frac{\hat a / Z}{\sqrt{\text{mean}(\hat a^2)/Z^2 + \epsilon}} = \frac{\hat a}{\sqrt{\text{mean}(\hat a^2) + \epsilon Z^2}}
$$

The norm cancels $Z$, except next to $\epsilon = 10^{-5}$. So the kernel never needs to divide by the row sum. If you ignore the $\epsilon Z^2$ term completely, the error is 0.008% on the sliding case.

A split kernel still needs each block's maximum, because $\hat a$ is measured relative to it. This script shows the merge, and the wrong version next to it. It runs on a CPU and is only an illustration:

```python
import torch

torch.manual_seed(0)
S, D, SPLITS, EPS = 2048, 64, 8, 1e-5
q = torch.randn(D)
K, V = torch.randn(S, D), torch.randn(S, D)
rms = lambda q: q * torch.rsqrt(q.pow(2).mean() + EPS)
logits = K @ rms(q) * 5.473 / 8

# What each thread block keeps after its share of the keys: a max and an
# unnormalized weighted sum. There is no row sum and no division.
state = []
for idx in torch.arange(S).chunk(SPLITS):
    m = logits[idx].max()
    state.append((m, (logits[idx] - m).exp() @ V[idx]))

top = max(m for m, _ in state)
merged = sum((m - top).exp() * o for m, o in state)

exact = rms(logits.softmax(0) @ V)
early = rms(sum(rms(o) for _, o in state))      # each block normalizes its own part
err = lambda x: ((x - exact).norm() / exact.norm()).item()
print(f"merge, then norm, no row sum : {err(rms(merged)):.1e}")
print(f"norm per block, then merge   : {err(early):.1e}")
```

```console
merge, then norm, no row sum : 5.1e-06
norm per block, then merge   : 9.2e-01
```

Is that cheating? No. Every key is still attended with its exact weight. It works only because the output norm sits directly on the attention result. The same cancellation covers any constant that multiplies a whole row, such as the value scale or the exponent offset FA3 puts on its FP8 weights.

### The norm itself is two shuffles

After the loop, one 64-number output row does not sit in one thread. [FlashAttention-3's softmax code](https://github.com/Dao-AILab/flash-attention/blob/main/hopper/softmax.h) sums each row with a "quad" reduction, meaning that four lanes of a warp hold a row between them. The RMS needs the same pattern: each lane squares its 16 numbers, and two shuffles combine the subtotals. It takes the place of the row-sum reduction you just deleted.

The gate arrives as BF16 in the row's last 2,048 bytes. Nothing in the loop needs it, so issue that load during the loop. For the sigmoid, borrow a detail from SGLang's `norm_gate.cuh`: a plain `1.0f / y` compiles to a correctly rounded division with a slow path per element, so the kernel uses an approximate reciprocal and stays within about one BF16 step.

One mapping needs care. The loop processes 8 query heads per key head together, as described in [the head-packing post](/blog/machine-learning/gpu-kernel-engineering/gqa-head-packing-and-a-paged-fp8-cache-with-page-size-one). A verify block then has 8 heads × 8 tokens = 64 rows, exactly one 64-row Hopper tile. But the row order in that tile is not the order of the gate in memory. Apply a gate to the wrong head and the output still looks plausible: right shape, right scale, 50.5% error.

## The whole kernel on one screen

Illustrative structure only, with helper names invented for this post:

```cpp
template <bool kSliding, int kTokens>
__global__ void gated_attention(const Args args) {
  Share share = my_keys(args);            // from lengths and page table, old keys only
  start_kv_loads(share);                  // depends on nothing new

  wait_for_previous_kernel();             // only qkv needs this
  QueryTile q = load_q(args.qkv);
  q = rope_if<kSliding>(rms_norm(q), args.positions);
  Tile8 q8 = to_e4m3_sat(q);

  if (share.owns_newest) {
    NewKV n = make_new_kv<kSliding>(args.qkv);   // norm k, rope k, saturating cast of k and v
    store_cache(args.cache_loc, n);              // for later steps
    append_to_last_tile(share, n);               // for this step: no read-back
  }

  RowState s = init();                    // max and unnormalized sum, no row sum
  for (Tile t : share) attend(q8, t, s);  // hot loop, nothing else in here

  s = merge_across_blocks(s);             // before any norm
  if (owns_output_rows()) {
    Row o = rms_norm(s.sum);              // cancels the row sum
    store(args.out, o * sigmoid(load_gate(args.qkv)));
  }
}
```

Check two things in your own version. The hot loop contains no small ops at all. And `kSliding` is a template parameter, so full layers compile without any RoPE code.

## Which mistakes the judge would see

![Dot plot of output error on a log scale for seven fusion choices against the 15 percent cap](/imgs/blogs/fusing-qk-norm-rope-and-the-sigmoid-gate-into-attention-4.webp)

These are the sliding-layer experiments, one request and one token. The judge allowed $2.5e + 1.5\%$, where $e$ is the reference's own error with FP8 queries, and capped it at 15%. Here $e$ averaged 6.3%, so the cap applies. [The tolerance budget post](/blog/machine-learning/gpu-kernel-engineering/accumulation-error-and-tolerance-budgets) explains that bound.

The placements separate into two groups. The legitimate rewrites sit at or below the FP8 query error that SGLang already pays. The illegitimate ones miss by a factor of three to six. So a fused kernel at 50% or 80% error has an ordering or mapping bug, not a precision problem.

The race straddles the line. A green test run does not rule it out.

## When fusion is the wrong move

- **When the loop dominates.** At 32 requests on a full layer, the floor is 126.4 µs per call. Saving a few launches is a few percent.
- **When registers run out.** Prologue and epilogue code shares the register budget with the loop. If fusing makes the compiler spill inside the hot loop, you have traded a fixed cost for a per-key one. Check the profile, as in [reading an Nsight Compute profile](/blog/machine-learning/gpu-kernel-engineering/reading-an-nsight-compute-profile).
- **When the neighbor is a better host.** In `muse_decode_layer` you also control the projection that produces q, k, v and gate. It has the finished row in registers, so it could normalize k and write the cache itself. [Fusing the projections](/blog/machine-learning/gpu-kernel-engineering/fusing-the-projections-into-one-launch) looks at that side.

My order of work: use the store fusion that already exists, then fuse the epilogue at the merge point, then write the full kernel and reorder the loads.

## On the board

> **Moves:** `muse_attention_decode`, most of all its two one-request loads, plus the attention part of `muse_decode_layer` and the serving track's verify step.
>
> **Lever:** at least seven launches per layer become one. The prologue hides under the first cache loads, the norm and gate ride on the merge, and the row-sum division disappears into the output norm.
>
> **Rule fence:** attend to every key in the window or context, with no skipping by weight. Queries may be rounded to FP8 E4M3 and no coarser, and other activations stay BF16 wherever SGLang keeps BF16. The new keys and values must really be written to the FP8 cache, since the judge checks them within 8%. Nothing derived from `data` may be cached between calls. A sine table over positions does not come from `data`, and the baseline keeps one.
