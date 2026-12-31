---
title: "Fusing SwiGLU, the Post-Expert Norm and the Weighted Sum"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How few passes can a routed expert take? Where SwiGLU, the per-expert RMSNorm and the routing weight can ride inside the two big multiplies, which wait cannot be removed, and why the prize is waiting time rather than bytes."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "mixture-of-experts", "swiglu", "rmsnorm", "kernel-fusion", "epilogue-fusion", "nvfp4", "h200", "sglang"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 12
---

Below 32 tokens per step, SGLang's "fused" finalize kernel for Muse Spark Open was not used. The function has that word in its name, but its first branch checks the token count and falls back to ordinary PyTorch operations. By my count there are 14 of them, on every expert layer, for three of the six scored loads.

That is the kind of thing you find when you stop looking at the two big matrix multiplies in `muse_moe_w4a16` and look at what sits between them. A routed expert does two multiplies and three small jobs: a gated activation (SwiGLU), a norm on each expert's output, and a weighted sum. This post is about where the small jobs can hide.

![One routed token drawn as strips to scale, with three red cuts where the baseline writes a row to memory and reads it back](/imgs/blogs/fusing-swiglu-post-expert-norm-and-weighted-sum-1.webp)

The diagram above is the mental model. Picture a workshop with three stations. The baseline puts the piece back on the warehouse shelf after every station. Fusion means handing it straight to the next worker. One handover turns out to need a real wait, and finding out which one is most of the design.

The Open Kernel Challenge closed on 2026-11-19, so this is a look back. Byte counts are derived, the error figures come from CPU runs of the published `reference.py` pieces, and any assumed timing is labeled.

## The computation, and the baseline's passes

For each token `t` and each of its local experts `e` with routing weight `g`:

```python
h = x[t] @ dequant(w13[e]).T             # 8,192 numbers: gate, then up
gate, up = split(h)
y = (silu(gate) * up) @ dequant(w2[e]).T # 4,096 numbers
out[t] += g * rmsnorm(y * (1 + post_norm_w))
```

[SwiGLU](https://arxiv.org/abs/2002.05202) is the middle line: one half of the first multiply decides how much of the other half gets through. RMSNorm divides a row by the root of its mean square, so every expert's output ends up with the same length before weighting.

The [baseline](https://github.com/sgl-project/sglang/tree/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f), read at `a55ab7d5`, the originally announced base, runs these steps in order:

| Pass | Reads | Writes |
|---|---|---|
| `moe_align_block_size` | routing ids | per-expert token lists |
| `moe_wna16_marlin_gemm` on `w13` | `x`, weights | gate and up rows, BF16 |
| `silu_and_mul` | gate and up rows | SwiGLU rows, BF16 |
| `moe_wna16_marlin_gemm` on `w2` | SwiGLU rows, weights | expert outputs, BF16 |
| `fused_post_expert_norm_weighted_sum` | expert outputs | `out`, BF16 |

The list building is covered in [MoE routing kernels](/blog/machine-learning/gpu-kernel-engineering/moe-routing-kernels-sigmoid-topk-sort-and-align) and the multiplies in [Marlin W4A16 anatomy](/blog/machine-learning/gpu-kernel-engineering/marlin-w4a16-anatomy).

### The fallback hiding in the last row

The last pass is a Triton kernel guarded by `_MIN_TOKENS_FOR_FUSED = 32`. Under that, the function uses plain tensor ops.

![Fourteen numbered cells for the separate GPU operations used below 32 tokens, against a single cell for the one Triton kernel used from 32 up](/imgs/blogs/fusing-swiglu-post-expert-norm-and-weighted-sum-2.webp)

I traced that branch on a CPU with PyTorch's dispatch hook and dropped the views and empty allocations. What is left is compare, zeros, where, two casts to FP32, multiply by the gain, square, mean, add epsilon, reciprocal square root, two more multiplies, sum, and the cast back.

A CUDA graph removes the Python cost of those ops. It does not merge them. Each still starts, reads memory, writes memory and ends before the next one can use its result. The fallback also handles all 8 routing slots per token, though at one token only about 2.5 are local on the busiest GPU.

Put a price on it. If each extra op cost 1 µs, which is an assumption for scale and not a measurement, 13 extra ops over 60 expert layers would be 780 µs per step. The judge's floor for a whole one-token call is 11.4 µs. Thirteen microseconds of tidying up would already exceed it.

So the first improvement needs no Hopper knowledge: delete the branch, or write a small kernel that is good at few tokens. The threshold presumably won in somebody's eager benchmark. The task's own notes warn that "configurations that win eagerly can lose under graphs".

## It is not about bytes

The usual argument for fusion is that intermediates cost memory bandwidth. Let us check it here.

One local route writes 16,384 bytes of gate and up, 8,192 of SwiGLU output and 8,192 of expert output. Written once and read once, that is 65,536 bytes. One touched expert costs $3 \times 4096 \times 4096 \times 0.5625 = 28.3$ MB of NVFP4 weights.

![Paired bars per step size: weight megabytes from 72 to 698, with intermediate traffic between 0.2 and 3.6 percent of it](/imgs/blogs/fusing-swiglu-post-expert-norm-and-weighted-sum-3.webp)

I averaged 300 random routings from the public generator. At one token, intermediates are 0.2% of the weight bytes. At 256 tokens they are 3.6%. Many of those accesses will hit the L2 cache anyway, because the rows were just written.

So the bandwidth story is wrong for this problem. The weights are the traffic, as [the roofline post](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops) showed. Fusion buys something else: **fewer moments when most of the chip waits for the slowest block.** Every pass boundary is one of those moments.

## Seam one: gate/up into SwiGLU

This is the easy seam. SwiGLU is elementwise, so output number `i` needs only gate `i` and up `i`. If one thread holds both when the multiply finishes, the activation is a few instructions in registers. Work done at the end of a multiply, before anything is stored, is called an *epilogue*.

The obstacle is the weight layout. The checkpoint stores gate as rows 0 to 4,095 of `w13` and up as rows 4,096 to 8,191. A thread block computes a tile of neighboring rows, so gate `i` and up `i` land in different blocks, probably on different SMs.

![Weight rows as shipped, with all gate rows before all up rows, next to a repacked order that puts matching gate and up rows in one tile](/imgs/blogs/fusing-swiglu-post-expert-norm-and-weighted-sum-4.webp)

The fix is to reorder rows in `prepare()`, which is untimed. Interleave gate and up in small groups so that each tile holds matching pairs. It is a permutation: no weight changes value or precision, so it is as legal as Marlin's own repacking. [Lossless weight repacking](/blog/machine-learning/gpu-kernel-engineering/lossless-weight-repacking-in-prepare) covers the rules.

The group size should follow the multiply. The winning team's build used [8 gate rows followed by 8 up rows](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) inside each 16-row group, so that both values end in the same thread. If your groups are larger than one thread's share of the output, you need a shuffle between threads. That is still far cheaper than a trip through memory.

Remember to permute the block scales with the rows. The columns of `w2` do not move, as long as the epilogue writes feature `i` to position `i`.

### A free multiply

Each expert has one FP32 scale $s$ on all of `w13`. Rather than scaling gate and up separately, take the unscaled outputs $g$ and $u$ and fold $s$ in:

$$\text{silu}(gs)\,(us) = \frac{g\,u\,s^2}{1 + e^{-gs}}$$

Compute $s^2$ once per expert. Per number, that saves a multiply. More usefully, the scale stays in FP32 instead of being rounded.

## Seam two: SwiGLU into the down multiply

The second multiply is different. Each of its outputs is a sum over all 4,096 SwiGLU values. A block holding 64 of them cannot finish any output.

There are two ways to cross.

**Wait per expert.** Write the SwiGLU rows to a small buffer. Give each expert a counter of finished gate/up tiles. A block may start expert `e`'s down multiply as soon as that counter is full. The rows still go through memory, but nobody waits for *other* experts.

**Split the sum.** Multiply each slice of SwiGLU values by the matching slice of `w2` columns, and add up partial outputs later. This is [split-K](/blog/machine-learning/gpu-kernel-engineering/skinny-bf16-gemm-on-hopper-split-k-and-stream-k). It adds partial rows in FP32 and one more reduction, so it is a tool for when SMs would sit idle, not a default.

How much is the wait worth? Here is a toy model. Cut every expert into tiles of 128 rows: 64 for `w13`, 32 for `w2`. Give each of the H200's 132 SMs one tile per round, all of equal length.

![Two lane charts over rounds for five experts: separate kernels leave 76 and 104 SMs idle and take five rounds, one launch takes four](/imgs/blogs/fusing-swiglu-post-expert-norm-and-weighted-sum-6.webp)

With 5 experts, separate kernels take 5 rounds and a single launch takes 4. The wall forces 76 SMs to idle while the last gate/up tiles finish.

I ran the same model for 1 to 32 experts. Removing the wall saves exactly one round in 16 cases and nothing in the other 16. It never saves more. That is worth remembering: **removing one global wait buys at most one tile's time.**

One tile is 128 × 4,096 × 0.5625 = 294,912 bytes. At a 1/132 share of [4.8 TB/s](https://www.nvidia.com/en-us/data-center/h200/), that is 8.1 µs. Over 60 layers it is 487 µs, or 3.6% of the baseline's 13,448.5 µs average step. Smaller tiles shrink the prize, so tile size and fusion are partly substitutes.

Real tiles are not equal, though. Popular experts have more tokens, and the last tile standing may be a slow one. [Grouped GEMM under skewed routing](/blog/machine-learning/gpu-kernel-engineering/grouped-gemm-under-skewed-routing) is about that case, and it makes walls more expensive than my toy suggests.

## Seam three: the norm that needs everyone

Now the interesting one. In a plain MoE, an expert's output can be scaled by $g$ and added straight into the token's row, tile by tile. Muse Spark normalizes each expert's output first, so nothing can be added until the whole row's RMS is known.

Could one block simply own the whole row? At one token, that block would have to stream all of `w2` for the expert: 9.4 MB at a 1/132 share, or about 260 µs. No. The row must be spread over many blocks, 32 in our tiling, and they must combine something.

What they combine is one number each. A sum of squares splits perfectly.

![Four tiles contribute squares of 16, 8, 4 and 4 to a total of 32, giving an RMS of 2 and a normalized row; a red row shows the wrong per-tile version](/imgs/blogs/fusing-swiglu-post-expert-norm-and-weighted-sum-5.webp)

Written out, with $z = y\,(1+w)$ and $S_{r,i}$ the squares of route $r$ inside tile $i$:

$$\text{out} = \sum_r \frac{g_r}{\sqrt{\frac{1}{4096}\sum_i S_{r,i} + \epsilon}}\; z_r$$

The routing weight and the norm collapse into one scalar per route. The gain $(1+w)$ is applied inside each tile, since it is elementwise. A short script checks both identities:

```python
# Illustrative CPU check of the epilogue math. Shapes from the challenge's reference.py.
import torch
torch.manual_seed(0)
H, TILE, EPS = 4096, 128, 1e-8

# 1. SwiGLU with the expert's global scale s folded in (g, u are the unscaled outputs)
s = 3e-3
g, u = 300 * torch.randn(H), 300 * torch.randn(H)
plain  = torch.nn.functional.silu(g * s) * (u * s)
folded = g * u * (s * s) / (1 + torch.exp(-s * g))
print("swiglu, max difference:", f"{(plain - folded).abs().max():.1e}")

# 2. Post-expert norm from per-tile sums of squares
y, w = torch.randn(3, H), 0.1 * torch.randn(H)      # 3 local routes of one token
route_w = torch.tensor([0.13, 0.12, 0.11])
z = y * (1 + w)                                      # gain first, inside each tile
S = z.view(3, H // TILE, TILE).square().sum(-1)      # 32 partial sums per route
scale = route_w * torch.rsqrt(S.sum(-1) / H + EPS)   # only now is the row complete
out = (z * scale[:, None]).sum(0)

ref = (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + EPS) * route_w[:, None]).sum(0)
print("tiles per row:", S.shape[1], "| relative error:", f"{(out - ref).norm() / ref.norm():.1e}")
```

```console
swiglu, max difference: 4.8e-07
tiles per row: 32 | relative error: 6.0e-08
```

### Where does the row wait?

While the squares are being collected, the 4,096 values of $z$ have to live somewhere. There are three choices.

| Design | Where `z` waits | Good when | Risk |
|---|---|---|---|
| One block per token finishes the row | memory, likely L2 | many tokens | few blocks busy at 1 token |
| Tiles store squares too, any block finishes a slice | memory, likely L2 | few tokens | one more array to clear |
| Tiles hold `z` and wait for the total | shared memory | all of a row's tiles run at once | deadlock if they do not |

Earlier in this series I wrote that [summing squares in the epilogue saves a round trip](/blog/machine-learning/gpu-kernel-engineering/muse-spark-open-for-kernel-engineers) of the expert outputs. That is only true for the third design. In the first two, `z` still goes to memory and back. A block that owns the full row can also compute the squares from the values it just loaded: 4,096 numbers over 256 threads is 16 registers each, which is how SGLang's Triton kernel works.

I would take the first design. We saw that these bytes are small, and finishing one token means reading about 2.5 rows of 8 KB, roughly 20 KB. At a 1/132 bandwidth share that is 0.56 µs, even if every read misses L2. The third design saves almost no time and adds a way to hang the GPU.

What matters is *when* a token may finish: as soon as its own tiles are done, not when every expert is.

## One launch, two kinds of waiting

Put together, the kernel looks like this. It is an uncompiled sketch of the structure:

```cpp
// Illustrative only. One persistent launch, one block per SM.
void moe_block(Args a) {
  while (Tile t = claim(a.next_up)) {              // phase 1: w13 tiles, interleaved rows
    Acc h = dequant_mma(t, a.x);                   // gate and up of a feature in one thread
    store_bf16(a.inter, swiglu_folded(h, scale2(t.expert)));
    fence();                                       // rows visible before the count
    add(a.up_done[t.expert], 1);
  }
  while (Tile t = claim(a.next_down)) {            // phase 2: w2 tiles
    wait_until(a.up_done[t.expert] == kUpTiles);   // this expert only
    Acc y = dequant_mma(t, a.inter);
    store_bf16(a.z, y * gain(t.rows));             // (1 + w) before any square
    fence();
    for (int tok : t.tokens) add(a.down_done[tok], 1);
  }
  while (int tok = claim_token(a.next_tok)) {      // phase 3: finish tokens
    int routes = a.local_routes[tok];
    if (routes == 0) { store_zeros(a.out, tok); continue; }
    wait_until(a.down_done[tok] == routes * kDownTiles);
    float acc[16] = {};                            // per thread: 16 of 4,096 columns
    for (int r = 0; r < routes; ++r) {
      float z[16]; load(z, a.z, tok, r);
      float k = a.weight[tok][r] * rsqrtf(block_sum_sq(z) / 4096.f + 1e-8f);
      for (int i = 0; i < 16; ++i) acc[i] += k * z[i];
    }
    store_bf16(a.out, tok, acc);
  }
}
```

Two waits remain, one per expert and one per token. Both come from the math, and both are local. Everything else runs back to back. The whole-chip waits are gone.

The bugs in this kind of kernel are rarely in the math. Four to plan for:

1. **Counters that are not reset.** The judge replays a captured graph. On the second replay a stale counter is already full, so blocks read half-written rows. Clear the counters inside the graph, or count toward a new target each time.
2. **Tokens with no local expert.** At 256 tokens, about 41 of them have no route on this GPU, 16% of the batch. No tile ever arrives to finish them, and their rows must be zero. The baseline gets this for free by starting from an empty sum.
3. **A missing fence.** Without one, the count can become visible before the data.
4. **Waiting on work nobody has claimed.** The phases are ordered so that by the time a block waits, every tile it depends on is already running somewhere. Reorder them carelessly and the kernel hangs.

## What the judge would catch, and what it would not

The bound was a relative error of 1.5% on the output and five times that for any single row. I rebuilt the block on a CPU from the published helpers and tried several placements, on three random routings of 16 tokens.

![Error on a log axis for eight variants against the 1.5 percent limit, with legitimate fusions near 0.3 percent and one wrong variant passing at 0.6](/imgs/blogs/fusing-swiglu-post-expert-norm-and-weighted-sum-7.webp)

The good news is at the top. Keeping gate, up and the expert output in FP32 registers gives 0.26%, against 0.42% when each is rounded to BF16 as in SGLang. The 0.26% that remains comes from the two roundings left, the BF16 SwiGLU rows and the final cast. Fusion made the answer *more* accurate, and the folded scale changed nothing.

The failures are clear too. An RMS taken over each 512-column slice gives 3.0%, twice the limit. That is also flattering, because the synthetic weights make all slices alike. Normalizing each split-K part gives 100%. Normalizing after the experts are summed gives 507%.

Now the amber dot. Applying the gain *after* the RMS, as many models do, gives 0.62% and passes. It is still the wrong model. The challenge's gains were random with a spread of only 0.1, so the order barely changes the row's length. A trained model's gains could differ far more between columns. SGLang's own function has a `weight_first` flag for exactly this reason. Do not let a green test choose the order for you: read the reference.

## When to stop fusing

- **Prefill is another problem.** With thousands of tokens per call, intermediates grow with the tokens while weight reads stop growing. [The prefill grouped GEMM is limited by math](/blog/machine-learning/gpu-kernel-engineering/the-prefill-grouped-nvfp4-gemm-is-compute-bound), so waiting time is a smaller share of the total.
- **When registers run short.** The epilogue shares its register budget with the weight decoder. If it causes spills inside the multiply loop, you pay per weight byte to save a fixed cost.
- **When the multiply is still slow.** The baseline averaged 224 µs per layer call. If your weight streaming is far from the floor, work there first.

My order of work would be: replace the 14-op fallback, interleave the rows and drop `silu_and_mul`, and only then attempt the single launch. The first two are a day's work with little risk. The third needs the counters, the fences and a good debugger, and it pays best once everything else is close to the floor.

## On the board

> **Moves:** `muse_moe_w4a16`, most of all the loads of 1, 8 and 16 tokens where the fallback ran, plus the expert block inside `muse_decode_layer` and the serving track.
>
> **Lever:** SwiGLU disappears into the first multiply after a row permutation. The norm and routing weight become one scalar per route. Whole-chip waits become one wait per expert and one per token.
>
> **Rule fence:** repack in `prepare()` as you like, but NVFP4 weights keep their values and precision. Activations stay BF16 wherever SGLang keeps BF16, and holding them in FP32 registers is more precise, not less. The norm on every expert output must really be computed. No host syncs, no branching on input values from Python, and nothing derived from `data` may survive to the next call, counters included.
