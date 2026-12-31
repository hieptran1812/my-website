---
title: "Speculative Verify Blocks: 8-Token Causal Decode Attention"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "With speculative decoding on, each decode step scores 8 draft tokens per request. The cache bytes stay put, the math grows 8x, and the kernel you need changes: full 64-row tiles, masks only at two edges, and a strict write-before-read rule."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "speculative-decoding", "attention", "flash-attention", "kv-cache", "hopper", "h200", "causal-mask", "sglang"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: false
readTime: 14
---

A decode attention kernel spends its life hauling keys and values out of memory so that one lonely query can glance at them. On a full-attention layer of Muse Spark Open, one request at 80,000 tokens of context means reading 20.5 MB of cache per GPU to answer 16 query heads.

Speculative decoding changes who is waiting at the other end. SGLang's default recipe for this model has a drafter propose tokens, and the big model checks **8 of them per request in one step**. The same 20.5 MB still comes in. Now 128 query rows use it instead of 16.

![Eight query rows over one shared key strip: a small dead triangle of expired keys on the left and a small dead triangle of future tokens on the right](/imgs/blogs/speculative-verify-blocks-8-token-causal-decode-attention-1.webp)

The diagram above is the mental model. Eight draft tokens want almost exactly the same keys. They disagree only in two small corners: the oldest few keys, which slide out of the window as the block advances, and the newest few, where a token must not see the drafts after it. Think of a delivery van that already drives the whole route for one customer. Adding seven neighbours costs almost no fuel. It does make unloading the slow part.

In the Open Kernel Challenge's `muse_attention_decode` problem, half of the loads were verify blocks. The serving track is closed now, so this is a look back at what `L = 8` changes, and what it breaks.

## 1. Same bytes, eight times the math

**Rule of thumb: count the queries that use each key you load. That number is your arithmetic intensity.**

Take one cached token. It holds a 64-byte key and a 64-byte value for each of 2 KV heads, so 256 bytes in FP8. Each of the 16 query heads does a dot product with the key and a weighted add of the value. At 2 operations per element that is $4 \times 64 = 256$ FLOP per head, or 4,096 FLOP per query token. So:

$$\text{intensity} = \frac{4096 \, L}{256} = 16\,L \ \text{FLOP per byte.}$$

A decode step ($L=1$) sits at 16. A verify block ($L=8$) sits at 128. [NVIDIA's H200 page](https://www.nvidia.com/en-us/data-center/h200/) lists 4.8 TB/s of bandwidth and 1,979 BF16 TFLOPS with sparsity, which is about 989 dense. Dividing gives a balance point of 206 FLOP per byte.

![H200 roofline with decode at 16 and verify at 128 operations per byte, both on the bandwidth slope, verify at 62% of the BF16 roof](/imgs/blogs/speculative-verify-blocks-8-token-causal-decode-attention-2.webp)

Verify is still left of the knee. On paper it remains a memory problem, and the challenge's published floors say so: 126.4 µs for `decode 32` on a full layer, 126.8 µs for `verify 32`. The extra 0.4 µs is the larger input and output.

![Bars for a batch-32 full-attention layer: bytes take 126.4 and 126.8 microseconds, math takes 9.8 and 78.5 microseconds](/imgs/blogs/speculative-verify-blocks-8-token-causal-decode-attention-4.webp)

The bars show why the floor is a little misleading here. Moving data needs 126.8 µs and the math needs 78.5 µs at full BF16 rate. That is 62% of the machine's peak, sustained, just to keep up with memory. A decode kernel can waste nine tenths of its FLOPs and nobody notices. A verify kernel cannot:

| Fraction of BF16 peak your inner loop reaches | Math time, verify 32, full layer | What limits you |
| --- | --- | --- |
| 100% | 78.5 µs | memory (126.8 µs) |
| 75% | 104.6 µs | memory |
| 62% | 126.5 µs | both at once |
| 40% | 196.1 µs | **math** |

For scale, the [FlashAttention-3 paper](https://arxiv.org/abs/2407.08608) reports 740 TFLOP/s in FP16 on H100, which it calls 75% utilization. A small, choppy tile loop on 8-token blocks can do worse, and then you are compute-bound on a shape whose floor says otherwise.

There are two ways out. The first is to run the products on FP8 tensor cores, which NVIDIA lists at twice the BF16 rate. The bar you must clear drops to 31%. The rules allowed FP8 queries because SGLang's own kernel already used them; the [FP8 cache post](/blog/machine-learning/gpu-kernel-engineering/fp8-e4m3-kv-cache-scales-and-in-kernel-dequant) covers what that costs in accuracy. The second is to stop wasting rows.

## 2. The block finally fills the tile

**Rule of thumb: on Hopper, a query block that is not a multiple of 64 rows is paying for empty rows.**

Hopper's asynchronous tensor-core instruction, `wgmma`, multiplies with a fixed 64 rows per warp group ([background here](/blog/machine-learning/gpu-kernel-engineering/hopper-sm90-for-kernel-writers-wgmma-tma-clusters)). Whatever you put in those rows, you pay for 64.

Muse shares one KV head among 8 query heads. If you stack those heads as rows against the same keys, a trick the [head-packing post](/blog/machine-learning/gpu-kernel-engineering/gqa-head-packing-and-a-paged-fp8-cache-with-page-size-one) takes apart, a decode step supplies 8 rows. A verify block supplies $8 \times 8 = 64$.

![Two 64-row stacks fed by the same key tile: decode fills 8 rows, verify fills all 64](/imgs/blogs/speculative-verify-blocks-8-token-causal-decode-attention-3.webp)

That is a lucky fit. Decode uses 12.5% of each multiply. Verify uses all of it, and the key tile feeding both is the same size. The 8× extra math costs no extra tensor-core instructions at all.

This gives a cleaner reading of the section above. Do not think "decode kernel, run 8 times". Think of a verify kernel, of which decode is the special case with 56 blank rows.

Unpacked, each head has 8 rows of its own: 8 separate multiplies, each 12.5% full, for the same answer. With 8× the instructions, the math bar in the figure above goes from 78.5 µs to 628 µs at peak rate. Head packing is a nicety for decode. For verify it decides which side of the roofline you live on.

The fit has an edge: a block of 9 tokens needs 72 rows, so a second multiply that is one eighth full. If you own the serving stack, treat 8 as a hardware number and not only an acceptance-rate choice.

## 3. Mask two tiles, not thirty-three

**Rule of thumb: a causal mask is a property of the edge of the block. Do not pay for it in the middle.**

Token $j$ of the block sits at position $s + j$, where $s$ is the cached length. On a sliding layer it sees the 2,048 positions ending at itself. So the eight windows together cover $2048 + 7 = 2055$ keys, and any two of them differ only at the ends:

- **The new end.** Token $j$ may see new keys $0$ to $j$. That leaves $7 + 6 + \dots + 0 = 28$ forbidden cells.
- **The old end.** Token $j$ has moved $j$ steps on, so the $j$ oldest keys have expired. Another 28 cells.

That is 56 dead cells out of $2055 \times 8 = 16440$, or 0.34%. Computing them and throwing them away is free. What costs is *asking* about them: a comparison per cell, in every tile, in the hottest loop.

So split the loop. Cut the keys in tiles of 64 and only the first and last need a mask. Because rows are packed, the mask depends on the row through `row // 8`. This script builds the packed, split version and checks it against the plain definition:

```python
# Runs on a CPU with NumPy. Checks a packed, split, edge-masked verify block
# against the plain per-token definition, and counts where masks are needed.
import numpy as np

L, GROUP, D, WINDOW, TILE = 8, 8, 64, 2048, 64
rng = np.random.default_rng(0)
seq = 80_000                                   # cached tokens before the block
first = seq - WINDOW + 1                       # token 0's oldest visible position
n_keys = WINDOW + L - 1                        # union of the 8 windows
K = rng.standard_normal((n_keys, D))           # one KV head: past keys, then the 8 new ones
V = rng.standard_normal((n_keys, D))
Q = rng.standard_normal((L, GROUP, D)) * 0.5   # 8 tokens x 8 query heads

def direct(j, h):                              # the definition, one token and head at a time
    a = K[j:j + WINDOW] @ Q[j, h] / 8          # token j sees union keys j .. j+2047
    p = np.exp(a - a.max())
    return p @ V[j:j + WINDOW] / p.sum()

M = Q.reshape(L * GROUP, D)                    # packed: 64 rows share every key tile
row_token = np.repeat(np.arange(L), GROUP)     # row r belongs to block token r // 8

def partial(tiles):                            # one CTA: max, sum and unnormalized output
    m = np.full(64, -np.inf); s = np.zeros(64); o = np.zeros((64, D)); masked = 0
    for t in tiles:
        idx = np.arange(t * TILE, min((t + 1) * TILE, n_keys))
        a = M @ K[idx].T / 8
        if idx[0] < L - 1 or idx[-1] >= WINDOW:        # only an edge tile needs a mask
            masked += 1
            off = idx[None] - row_token[:, None]
            a[(off < 0) | (off >= WINDOW)] = -np.inf
        new = np.maximum(m, a.max(1))
        keep, p = np.exp(m - new), np.exp(a - new[:, None])
        s, o, m = s * keep + p.sum(1), o * keep[:, None] + p @ V[idx], new
    return m, s, o, masked

n_tiles = -(-n_keys // TILE)
parts = [partial(t) for t in np.array_split(np.arange(n_tiles), 8)]    # 8 CTAs
m = np.max([p[0] for p in parts], 0)
w = [np.exp(p[0] - m) for p in parts]
out = sum(wi[:, None] * p[2] for wi, p in zip(w, parts)) / sum(wi * p[1] for wi, p in zip(w, parts))[:, None]
ref = np.stack([direct(j, h) for j in range(L) for h in range(GROUP)])

print("keys in the union of windows:", n_keys, "| tiles:", n_tiles)
print("tiles that need a mask:", sum(p[3] for p in parts))
print("dead cells: %.2f%%" % (100 * (1 - WINDOW / n_keys)))
print("max |packed - direct|: %.1e" % np.abs(out - ref).max())
```

Its output with `python3 -I`:

```console
keys in the union of windows: 2055 | tiles: 33
tiles that need a mask: 2
dead cells: 0.34%
max |packed - direct|: 3.3e-16
```

31 of 33 tiles run with no mask, and the result matches to rounding. On a GPU that becomes two code paths: a clean middle loop, and an edge variant that adds $-\infty$ before the softmax.

Full layers are simpler. There is no old end, so only the last tile of each request has a mask. With 80,000 cached keys, that is 1 tile in 1,251.

One extension is worth knowing. The [winning serving build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) stored the new-key mask as one byte per row: `0x01, 0x03, 0x07` and so on for a causal chain. Swap in other bytes and the same kernel verifies a *tree* of drafts, where each token sees only its ancestors. The position for RoPE must then come from the token's depth, not its row number.

## 4. A short window is still too much for one SM

**Rule of thumb: split the keys when the queries cannot fill the machine. Verify raises the number of pieces you need.**

The sliding window looks tiny: $2048 \times 256$ bytes is 0.52 MB per request. For decode you could hand each request to one SM and move on. Check the math for a verify block:

$$2048 \text{ keys} \times 8 \text{ tokens} \times 4096 \text{ FLOP} = 67.1 \text{ MFLOP}.$$

One of the H200's 132 SMs does about $989 / 132 = 7.5$ TFLOP/s in BF16, so this takes **9.0 µs** at perfect speed. The published floor for all 32 requests together is 3.7 µs. One SM per request would miss it by more than 2× before any real-world loss, while 100 SMs sit idle. For decode the same sum gives 1.1 µs, under its 3.3 µs floor.

So the window is cut along the keys, and each piece returns a partial softmax: the running max, the sum, and the unnormalized output. The [split-KV post](/blog/machine-learning/gpu-kernel-engineering/flash-decoding-split-kv-for-80k-contexts) derives the merge. For short windows, a thread-block cluster lets SMs merge directly in each other's shared memory.

![A 2,048-key window cut into eight slices on eight SMs, and below into three longer slices on three SMs, with the new keys in the last slice](/imgs/blogs/speculative-verify-blocks-8-token-causal-decode-attention-5.webp)

The winning build picked the cluster size by batch. Up to 15 requests got 8 CTAs each (a CTA is one thread block, here filling one SM). At 32 requests it was 3 CTAs, with 11 tiles of 64 keys each. My arithmetic on why that works:

| Batch | CTAs per request | SMs used | BF16 math per CTA at peak | Published floor |
| --- | --- | --- | --- | --- |
| 1 | 8 | 8 of 132 | 1.1 µs | 0.1 µs |
| 16 | 6 | 96 of 132 | 1.5 µs | 1.9 µs |
| 32 | 3 | 96 of 132 | 3.0 µs | 3.7 µs |

At 16 and 32 the math fits under the memory floor, though not by much. At batch 1 it does not fit. That floor assumes all 132 SMs share a job too small to share: launch and synchronization dominate long before 0.1 µs.

**The merge grows too.** Each partial result holds 128 rows (16 heads × 8 tokens) of 64 outputs plus a max and a sum. In FP32 that is $128 \times 66 \times 4 = 33.8$ KB per piece, eight times the decode figure. Split one request's full-attention context over 132 SMs and the partials total 4.5 MB, against 20.5 MB of cache read. In decode they were 0.56 MB and easy to ignore. Most of that traffic should stay in L2, but it still has to be written, synchronized and read. More pieces is not automatically better at $L=8$.

## 5. Write the new keys before you read them

**Rule of thumb: the block attends to itself, so your kernel's output is also its input.**

Every token sees its own key and those of the drafts before it. Those keys do not exist in the cache when the call starts. They arrive in the fused projection, and the kernel must normalize them, rotate them (sliding layers), round them to FP8 and store them.

![Three frames of the cache tail: stale slots before the call, a wrong read of those slots, and the correct order with the new rows written first](/imgs/blogs/speculative-verify-blocks-8-token-causal-decode-attention-6.webp)

SGLang ran these as separate kernels, so the order came for free. Fuse them, as the [fusion post](/blog/machine-learning/gpu-kernel-engineering/fusing-qk-norm-rope-and-the-sigmoid-gate-into-attention) recommends, and you own the hazard. The slots are not empty either. In production they can hold rows from drafts rejected on the previous step: finite, plausible and wrong.

The safe pattern has three parts:

1. The CTA that owns the tail slice computes the new FP8 rows itself.
2. It writes them to the paged cache for later steps.
3. It copies the *same FP8 bytes* straight into its shared-memory tile, and never reads those slots back.

Using the same bytes matters. The judge recomputed its reference against *your* cache entries, so attending to an unrounded copy adds an error for no gain. Decode has this hazard with one row. Verify has it with 8, and row 7 depends on all of them.

## 6. Which mistakes would the judge catch?

**Rule of thumb: a tolerance wide enough for FP8 queries is wide enough to hide an off-by-one window.**

The attention bound was generous: 2.5 times the reference's own error with FP8 queries, plus 1.5%, kept between 3% and 15%. I wondered which verify bugs fit under that. So I took the challenge's public `reference.py`, patched only its FP8 indexing so it runs on a CPU, and broke an FP32 implementation in five ways. The four cases copy the shapes and data types of listed tests, with my own seeds.

| Bug (relative L2 error) | sliding, soft, L=8 | sliding, mixed lengths, L=8 | full, edges, L=8 | full, coherent, 128 heads, L=8 |
| --- | --- | --- | --- | --- |
| *Bound for the case* | *0.150* | *0.150* | *0.150* | *0.111* |
| None (correct) | 0.004 | 0.005 | 0.006 | 0.003 |
| No causal mask in the block | **0.410** | 0.061 | 0.018 | **0.232** |
| Old end never expires | 0.020 | 0.008 | n/a | n/a |
| Old end cut for token 7, used by all | 0.060 | 0.056 | n/a | n/a |
| Read slots before writing | **0.553** | 0.062 | 0.063 | **0.233** |
| Token 0's RoPE position for all | **0.857** | **0.944** | n/a | n/a |

Bold means over the bound. Three things stand out.

**The causal mask and write order are caught, but only by some data.** In two of the four cases, a kernel with no causal mask passes.

**The window bugs pass everywhere in this table.** Letting all 8 tokens see all 2,055 keys gives an error of 2.0% at worst. That is 7 keys among 2,048, so the average barely moves. The second version is worse in kind, because it drops keys the rules said you must attend to, and it still scores 6.0%.

**A small error here is not a small bug.** Speculative decoding promises that the output matches what the big model would have produced alone. That holds only if verify computes the *same function* as decode. A token that sees one draft too many was scored by a different model.

So do not lean on the tolerance. The strict test is self-consistency: run the 8 tokens as one block, then as 8 single steps with the same cache, and compare. Agreement should be near rounding error, far tighter than 3%.

## 7. Paying per accepted token

**Rule of thumb: divide the step by the tokens it commits, not by the tokens it checks.**

A verify step scores 8 tokens and keeps only the accepted prefix plus one from the target model. The [draft-and-verify post](/blog/machine-learning/speculative-decoding/speculative-decoding-core-idea-draft-and-verify) covers why that is exact. The winning build reported 3.48 tokens per step at 48 users. Applied to the full-layer floor at batch 32:

| Mode | Floor per step | Tokens kept | Floor per token |
| --- | --- | --- | --- |
| Decode | 126.4 µs | 1 | 126.4 µs |
| Verify, all drafts rejected | 126.8 µs | 1 | 126.8 µs |
| Verify, at 3.48 tokens | 126.8 µs | 3.48 | 36.4 µs |
| Same, math at 40% of BF16 peak | 196.1 µs | 3.48 | 56.4 µs |

At the floor, a completely failed draft costs attention 0.3%. That is why speculation is such a good trade for this block. The last row is the warning. A kernel that slides to the compute-bound side pays 55% more per token, and does so silently, because it still beats plain decode.

This bargain belongs to attention. In the routed experts, 8× the tokens reach far more experts, so the bytes grow as well. The [layer breakdown](/blog/machine-learning/gpu-kernel-engineering/one-layer-on-one-h200-where-the-microseconds-go) shows experts taking 66% of a sliding layer's floor at `verify 32`.

## When to build a verify kernel, and when not to

**Build one when** speculation is on by default, contexts are long, and several query heads share each KV head. All three held here.

**Do not bother when** prompts are short enough that launch overhead dominates. A general split-KV kernel with head packing gets most of the way.

**If you can only do one thing,** pack the heads. It takes the math from hopeless to comfortable. Edge-only masks come second. Clusters for the sliding window come third: the 16 full layers carry 92% of the attention floor at `verify 32` ($16 \times 126.8 = 2029$ of 2,200 µs), but at `verify 1` real launch costs matter and the score weighed each load equally.

## On the board

> **On the board.** *Moves:* the three verify loads (1, 16 and 32 requests, `q_len` 8) of `muse_attention_decode`, half of that problem's geometric mean, and the attention block inside every verify step on the serving track. *Lever:* 64 packed rows per key tile, masks in the edge tiles only, window splits sized by batch, and new FP8 rows forwarded straight to the attention loop. *Rule fence:* every key in the window or context had to be attended, so no sparse, top-k or block-skipping tricks. The cache stayed FP8 and queries could go to FP8 E4M3 but no coarser. The drafter's weights were fixed. Branching on `q_len` was fine; branching on input values was not.

## Further reading

- [Dao et al., FlashAttention-3](https://arxiv.org/abs/2407.08608), for Hopper's asynchronous attention loop.
- [DFlash: block-diffusion drafting](/blog/machine-learning/large-language-model/dflash-block-diffusion-speculative-decoding), for where the 8 drafts come from.
- [Paged attention by hand](/blog/machine-learning/inference-engineering/paged-attention-kernel-by-hand), for the page-table basics assumed here.
