---
title: "GQA Head Packing and a Paged FP8 Cache with Page Size One"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "Muse Spark has 8 query heads per key/value head and stores every cached token in its own page. How to read each key once, pack heads into tile rows, and gather scattered 128-byte rows without wasting H200 bandwidth."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "grouped-query-attention", "paged-kv-cache", "fp8", "attention", "flashattention-3", "h200", "wgmma", "sglang"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 13
---

Two facts about the attention problem in the Open Kernel Challenge pull in opposite directions. The first is a gift: 8 query heads share each key/value head, so one read of the cache feeds eight rows of work. The second looks like a curse: the cache has **page size 1**. Every token's keys sit at an arbitrary address, and the next token's keys are somewhere else entirely.

The gift is easy to waste, and the curse is milder than it looks. Both come down to the same small object: one row of the cache.

![One token's 128-byte key row and 128-byte value row, each split between two KV heads, with eight query heads attached to each half](/imgs/blogs/gqa-head-packing-and-a-paged-fp8-cache-with-page-size-one-1.webp)

The diagram above is the mental model. On each GPU, one cached token is a 128-byte key row plus a 128-byte value row. Each row holds two KV heads side by side, 64 FP8 bytes each. Read those 256 bytes once and you have served all 16 query heads. Read them any other way and you pay for it.

The challenge closed on 2026-11-19, so this is a look back. Paged attention from scratch is covered in [the paged kernel by hand](/blog/machine-learning/inference-engineering/paged-attention-kernel-by-hand), and the number format in [the FP8 cache post](/blog/machine-learning/gpu-kernel-engineering/fp8-e4m3-kv-cache-scales-and-in-kernel-dequant). Timings here are derived bounds, not measurements. The two scripts ran on a CPU with PyTorch 2.7.1.

## Load the cache once

Grouped-query attention (GQA) gives several query heads the same keys and values. Under TP8 each GPU holds 16 query heads and 2 KV heads, so the group size is 8. The query heads ask different questions of the same book.

A kernel written head by head ignores this. It treats the problem as 16 separate attentions, and each one fetches its own copy of the keys. For the largest scored shape, a full-attention layer with 32 requests of about 80,000 tokens:

$$
\underbrace{32 \times 80{,}000 \times 256}_{\text{shared}} = 655\ \text{MB}, \qquad 8 \times 655 = 5{,}243\ \text{MB without sharing}.
$$

At the [H200's 4.8 TB/s](https://www.nvidia.com/en-us/data-center/h200/) that is 136.5 µs against 1,092 µs.

![Time to read the cache for one full-attention layer at batch 32: 1,092 microseconds when each query head reads its own copy, 136.5 when eight share one read](/imgs/blogs/gqa-head-packing-and-a-paged-fp8-cache-with-page-size-one-2.webp)

The long bar is a worst case. If the eight copies are read at about the same moment, the L2 cache may absorb some of the repeats. But 655 MB is far larger than the roughly 50 MB of L2 that FlashAttention-3's own heuristics assume, so you would be relying on luck and timing. Better to make the sharing structural.

(The judge's printed floor for this shape is 126.4 µs, not 136.5. Request lengths vary by 7.5% around 80,000, and the judge uses the shortest possible length to stay a true lower bound.)

## Packing: turn heads into rows

Tensor cores multiply tiles, not heads. Hopper's `wgmma` instruction always works on 64 rows of the left operand. If the left operand is the queries of one head, a decode step has exactly one row to offer. The other 63 are padding.

The fix is called **head packing**, and it is only a relabeling. Within one KV head, all queries see the same keys. So a query row does not need to be "token $j$". It can be "token $j$, head $h$":

$$
m = 8j + h, \qquad j = \lfloor m/8 \rfloor, \quad h = m \bmod 8.
$$

Here $m$ is the row in the packed tile, $j$ is the token inside the block, and $h$ is the head inside the group. Head varies fastest, which matches how [the FlashAttention-3 fork pinned by SGLang at `a55ab7d5`, the originally announced base,](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/pack_gqa.h) orders it.

![Three 64-row query tiles: one row used without packing, eight rows used with packing for one token, and all 64 used for an eight-token verify block](/imgs/blogs/gqa-head-packing-and-a-paged-fp8-cache-with-page-size-one-3.webp)

Look at the last tile. An 8-token verify block times 8 heads is exactly 64 rows, a perfect fit. The scored verify shapes line up with the hardware to the row. In that regime packing gives you both prizes: one read of the keys, and no wasted math.

The mask is the one thing that must change. Causality belongs to the token, not to the packed row. All 8 rows of token $j$ see the same keys, so the mask compares a key's position with $\lfloor m/8 \rfloor$. If you compare with $m$, almost every row of a verify block sees keys from its future. Decode-only tests would never show it. The [verify-block post](/blog/machine-learning/gpu-kernel-engineering/speculative-verify-blocks-8-token-causal-decode-attention) goes deeper into that mask.

### Check it on a CPU first

This script compares a naive per-head version with a packed one, over a cache whose rows are scattered. It also feeds the packed version its keys in random order.

```python
import torch
torch.manual_seed(0)
Hq, Hkv, D, G, L, T = 16, 2, 64, 8, 8, 2000              # tp8 heads, a small context
row_of = torch.randperm(3 * T)[:T]                       # page size 1: position -> physical row
K = torch.randn(3 * T, Hkv, D, dtype=torch.float64)      # [rows, Hkv, 64]: both heads adjacent
V = torch.randn(3 * T, Hkv, D, dtype=torch.float64)
Q = torch.randn(L, Hq, D, dtype=torch.float64)

def naive():                                             # each query head gathers its own keys
    out, rows = torch.empty(L, Hq, D, dtype=torch.float64), 0
    for h in range(Hq):
        k, v = K[row_of, h // G], V[row_of, h // G]; rows += 2 * T
        for j in range(L):
            last = T - L + j + 1                         # causal inside the block
            out[j, h] = (Q[j, h] @ k[:last].T / 8).softmax(-1) @ v[:last]
    return out, rows

def packed(order):                                       # one gather serves 2 KV heads, 64 query rows each
    pos, r = order, row_of[order]
    k, v = K[r], V[r]
    q = Q.view(L, Hkv, G, D).permute(1, 0, 2, 3).reshape(Hkv, L * G, D)     # row m = 8*j + h
    s = torch.einsum("cmd,tcd->cmt", q, k) / 8
    j = torch.arange(L * G) // G                         # token index of each packed row
    s = s.masked_fill(pos[None, None] > (T - L + j)[None, :, None], float("-inf"))
    o = torch.einsum("cmt,tcd->cmd", s.softmax(-1), v)
    return o.view(Hkv, L, G, D).permute(1, 0, 2, 3).reshape(L, Hq, D), 2 * Hkv * T

a, ra = naive()
b, rb = packed(torch.arange(T))
c, _ = packed(torch.randperm(T))
print("64-byte rows read: naive", ra, " packed", rb, " ratio", ra / rb)
print("max |naive - packed|          ", f"{(a - b).abs().max():.1e}")
print("max |naive - packed, shuffled|", f"{(a - c).abs().max():.1e}")
```

```console
64-byte rows read: naive 64000  packed 8000  ratio 8.0
max |naive - packed|           3.9e-16
max |naive - packed, shuffled| 5.3e-16
```

Same answer, one eighth of the reads. Remember the last line. Attention does not care what order the keys arrive in, as long as the mask uses each key's real position. We will need that below.

## Turn the product around

What about plain decode, with one token? Even packed, only 8 of 64 rows are real, so 87.5% of the tensor-core work is padding.

Does that matter? Work it out. Padded to 64 rows, a decode step costs as much math as a full verify block. For the batch-32 full layer that is 84.8 µs in BF16, or 42.4 µs in FP8, against 136.5 µs to read the cache. Memory is still the longer bar. The padding stays hidden, provided loads and math overlap well. The [roofline post](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops) explains why bytes win at decode.

Still, there is a neat way to remove it. The hardware fixes the row count at 64 but lets the column count be any multiple of 8. So put the 8 queries on the column side and the keys on the row side:

$$
S^\top = K\,Q^\top, \qquad 64 \text{ keys} \times 8 \text{ queries}.
$$

![Tiles drawn to scale: a 64 by 128 query-times-key product with 12.5 percent used, against two fully used 64 by 8 key-times-query products](/imgs/blogs/gqa-head-packing-and-a-paged-fp8-cache-with-page-size-one-4.webp)

The areas are to scale. For 128 keys, the usual orientation computes 8,192 dot products and keeps 1,024. The swapped one computes only the 1,024.

The value step can be swapped in the same way: $O^\top = V^\top P^\top$, with 64 head dimensions as rows and 8 queries as columns. There is a cost. In `wgmma`, only the left operand may live in registers. In the usual orientation the attention weights $P$ are that left operand, so they go straight from softmax into the next multiply. Swapped, $P$ moves to the right side and has to be written to shared memory first.

This is my own derivation from the instruction's shapes, not something stock SGLang does, and I have no measurement for it. I would try it when the compute stage is what limits a small decode shape, and skip it when the loads are.

| | Rows used at 1 token | Rows used at 8 tokens | Cache reads |
| --- | --- | --- | --- |
| No packing | 1 of 64 | 8 of 64 | up to 8× |
| Packed, queries as rows | 8 of 64 | 64 of 64 | 1× |
| Packed, swapped | all | all | 1×, plus a store of $P$ |

## Page size one

Now the other half. A paged cache splits each request's tokens into pages and keeps a table that maps logical pages to physical ones. With 64-token pages, a kernel finds a page and then enjoys 64 consecutive rows. In the scored shapes the page holds a single token. The baseline file notes that this is how SGLang serves Muse on H200.

![Two memory strips holding the same sixteen tokens: solid runs of four with larger pages, and single scattered cells with page size one](/imgs/blogs/gqa-head-packing-and-a-paged-fp8-cache-with-page-size-one-5.webp)

Compare what changed with what did not. The neighbors are gone, but every row is still whole. This matters because of how a GPU fetches memory. [NVIDIA's guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) says a warp's accesses coalesce into as many 32-byte transactions as it takes to cover them. A 128-byte key row is four full transactions. A 64-byte half row is two. Nothing is fetched and thrown away.

So page size 1 wastes **zero bytes** on this model. Had the scattered unit been 8 bytes, every fetch would drag in 24 useless ones. Here, scattering costs other things:

- **An address per row.** Each token needs a table lookup and a 64-bit pointer calculation.
- **No TMA for the cache.** Hopper's bulk copy engine moves regular boxes with fixed strides. Randomly placed rows are not a box. Loads fall back to `cp.async`, where every thread asks for 16 bytes.
- **No help from locality.** Consecutive keys rarely share a DRAM page or an address-translation entry. I cannot put a number on this without a profile.

### The table itself is not free

The page table holds one 4-byte integer per token, so for the batch-32 full layer it is $2.56\text{M} \times 4 = 10.24$ MB. That adds 1.6% to the bytes, or 2.1 µs. The judge's floor counts only keys, values and the small projection input, so an honest kernel cannot quite reach it.

### What stock does

It is worth reading [FA3's paged loader](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/paged_kv.h), because it shows which costs its authors worried about. Four threads cooperate on each 64-byte row. They split the pointer arithmetic among themselves and pass results around with a warp shuffle, since 64-bit address math is slow. The same lookup is reused for the value row.

Two details surprised me.

First, stock would not use TMA here even with large pages. Its rule asks for a page size divisible by the key tile, *and* more packed query rows than one tile holds. For this model the tile is 64 by 128, and $8 \times 8 = 64$ is not more than 64. Sliding-window layers are excluded outright. So on every scored shape and every page-64 test, stock takes the same `cp.async` route. Page size 1 did not push the baseline onto a slow path. It was already there.

Second, stock works on one KV head at a time. A block that handles head 0 reads the left half of each row, and a different block reads the right half. No bytes are fetched twice, but the table lookups are.

## Coalescing tricks that work, and some that don't

### Give both KV heads to the same block

This is the first thing I would change. The two halves of a row are neighbors, so let one thread block take a range of tokens and handle both heads.

| Per 128 tokens | One KV head per block | Both KV heads per block |
| --- | --- | --- |
| Rows a warp covers per instruction | 8 half rows | 4 full rows |
| Table lookups for both heads | 256 | 128 |
| Shared memory for one tile of keys and values | 16 KB | 32 KB |
| Independent jobs at batch 1 | 2 | 1 |

You halve the pointer work, and each request becomes one job instead of two. The last row is no real loss of parallelism, because at 80,000 tokens you split the keys across SMs anyway, as in [split-KV decoding](/blog/machine-learning/gpu-kernel-engineering/flash-decoding-split-kv-for-80k-contexts).

Inside the block, run two independent multiplies: 8 query rows against head 0's keys, and 8 different rows against head 1's. Their softmax states never mix.

Here is the gather. It is an illustrative sketch, not a tested kernel, and it omits the shared-memory swizzle that `wgmma` wants:

```cuda
// Page size 1, both KV heads. One warp covers 4 tokens per step:
// 8 lanes per token, 16 bytes per lane, 128 bytes per key row.
int lane = tid & 31, warp = tid >> 5;
int slot = lane >> 3;                 // which of the 4 tokens
int col  = lane & 7;                  // which 16 bytes of the 128-byte row
int head = col >> 2;                  // lanes 0-3: KV head 0, lanes 4-7: KV head 1
int in_head = (col & 3) * 16;         // byte offset inside that head's 64 bytes

for (int t = 0; t < TILE_KEYS; t += 4 * LOAD_WARPS) {
    int i = t + 4 * warp + slot;      // token index inside the tile
    int pos = shard_start + i;
    if (pos < shard_end) {
        int64_t row = page_table[pos];                 // no divide: page size is 1
        int64_t off = row * 128 + col * 16;            // both heads are adjacent
        uint8_t* ks = smem_k[head] + i * 64 + in_head;
        uint8_t* vs = smem_v[head] + i * 64 + in_head;
        cp_async_16(ks, k_cache + off);
        cp_async_16(vs, v_cache + off);                // same lookup, second tensor
    }
}
cp_async_fence();                     // commit the tile, then start the next one
```

Two smaller savings are visible. One table lookup serves both keys and values. And with page size 1 there is no divide or remainder, because the position *is* the table index. Build that as a separate version selected by `config["page_size"]`. Branching on the config is allowed, and most of the tests use page size 64, so the general path must work too.

### Merging adjacent rows

An obvious idea is to detect runs of tokens that happen to be physically consecutive and load them together. In a live server this might pay, since allocators can hand out neighboring slots. In the judge it cannot. Its cache rows come from a random permutation. I simulated that allocation over 20 seeds:

- One request with 80,000 tokens: 1.15 adjacent pairs on average, out of 79,999.
- One request inside a 32-request pool: zero pairs in every seed.

### Reading in physical order

The CPU test showed that key order is free. So why not sort each shard by physical row and sweep memory in one direction? At batch 32 the pool has 2.75 million rows and a request owns 80,000 of them, so its sorted keys are still about 34 rows, or 4.4 KB, apart. The gain in locality is thin, and you would pay for a sort inside the timed call. Caching the sorted order between calls is banned, since it is derived from the inputs.

There is a tempting special case. At batch 1 the generator sizes the pool to the request exactly, so the request owns *every* row. You could ignore the table and stream the whole pool in a straight line, even with TMA. The answer would be correct on that shape. It would also be useless in a real server, where the pool holds other people's tokens. The rules ask for speedups that can be upstreamed, and the organizers said they would rerun top entries on nearby shapes. This is exactly the shortcut that review exists to find.

### Packing into a contiguous buffer first

You could run a small kernel that copies scattered rows into a dense array, then use TMA on that. Count the traffic for a full layer: read 655 MB, write 655 MB, read it again. That is three times the bytes for a problem limited by bytes.

The sum changes when the packed copy is read many times, or fits on the chip. Prefill has many query tiles sweeping the same keys, and there the [winning serving build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) did pack the paged cache contiguously as its own launch. For verify it gathered straight from the pages.

## Keep enough in flight

With scattered loads the real enemy is waiting. Each SM's fair share of memory bandwidth is $4.8\ \text{TB/s} / 132 = 36.4$ bytes per nanosecond. If a load takes $\lambda$ nanoseconds to return, then Little's law says how many bytes must be outstanding at all times:

$$
\text{bytes in flight} = 36.4 \times \lambda.
$$

![Bytes in flight needed per SM against load latency, crossing one single-head tile at 450 nanoseconds and one double-head tile at 901](/imgs/blogs/gqa-head-packing-and-a-paged-fp8-cache-with-page-size-one-6.webp)

The latency is an unknown here, so read the chart as a question to take to your profiler. A 128-key tile for one KV head is 16 KB. If the kernel has only one such tile in flight, it keeps memory busy only while latency stays under 450 ns. Latency under full load can easily be higher than that, so you want several tiles outstanding.

You have the room. Hopper allows a block up to 227 KB of shared memory, enough for six or seven tiles that hold both heads. A two-buffer pipeline suits compute-bound attention. Here loading is the slow side.

On sliding layers you can go further. The window is 2,048 tokens, or 512 KB per request. Spread over 8 blocks, that is 64 KB each, so a block can request its *entire* share before it waits for anything. The winning build's verify kernel worked this way: each block issued loads for its whole KV share before waiting on the previous kernel to finish.

Unlike a TMA copy, `cp.async` needs a warp to issue every 16-byte piece. Give loading its own warps, so address work never blocks the math. That pattern is described in [warp specialization](/blog/machine-learning/gpu-kernel-engineering/warp-specialization-producer-consumer-pipelines).

## What I would build, in order

1. **Pack heads.** Rows are `8 * token + head`, and the mask uses `row / 8`.
2. **One block owns both KV heads** for a range of tokens. One lookup, 256 bytes.
3. **A page-size-1 path** with no divides, beside a general path for the tests.
4. **Deep prefetch**, tuned in graph replays on a cold L2, since that is how the judge timed it.
5. **Swap the operands** only if a profile shows the tensor cores, not the loads, holding up single-token decode.

If you serve a different model, redo the first calculation before copying this list. What makes page size 1 tolerable is the row width: KV heads per GPU × head dimension × bytes per number. Here that is $2 \times 64 \times 1 = 128$ bytes. At 128 bytes scattering costs you pointers. Well below 32 bytes it would cost you bandwidth, and larger pages would be the first fix, not the last.

## On the board

> **Moves:** `muse_attention_decode` on the kernels track, most of all its batch-16 and batch-32 full-attention shapes, plus the attention inside `muse_decode_layer` and the serving track.
>
> **Lever:** one 256-byte read per token for all 16 query heads, which is what the judge's floor assumes. The table adds 1.6%. The rest is keeping tens of kilobytes in flight per SM despite scattered addresses.
>
> **Rule fence:** every key in the window or context must be attended, with no top-k or block skipping. The cache stays FP8 and keeps its layout. Nothing derived from the inputs, such as a sorted page order, may be cached between calls. Page size must come from the config, because the tests use 64 as well as 1.
