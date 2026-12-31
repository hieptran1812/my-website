---
title: "Marlin W4A16 Anatomy: The Kernel to Beat, Taken Apart"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "A guided read of the Marlin kernel behind SGLang's NVFP4 experts: how 4-bit weights become BF16 only in registers, how tiles are dealt to thread blocks, why eight tokens are its sweet spot, and why a 64-token block spends most of its math on padding."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "marlin", "nvfp4", "w4a16", "moe", "gemm", "quantization", "h200", "sglang", "muse-spark-open"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 13
---

You cannot beat a kernel you have only read about in a benchmark table. The biggest block of the Open Kernel Challenge, the routed experts, was timed against Marlin. Marlin is good. It was built by people who asked a hard question: how long can a 4-bit multiply stay limited by memory once several requests share a batch?

Their [paper](https://arxiv.org/abs/2408.11743) (August 2024) answers that batches up to 16 to 32 get close to the maximum 4× speedup from 4-bit weights, fading gradually to 64 and 128. Those numbers come from one dense layer. The challenge ran the same kernel on a mixture of experts, on a newer GPU, with a few tokens per expert.

![A small 4-bit brick of 576 bytes moves from HBM through a shared-memory ring, expands to 2,048 bytes in registers, meets eight tokens, and is never written back](/imgs/blogs/marlin-w4a16-anatomy-1.webp)

The diagram above is the mental model. Think of a camp kitchen that carries dried food up the mountain and adds water in the bowl. The heavy version exists for one bite and is never carried anywhere. Marlin's weights stay at 4 bits through memory, L2 and shared memory. They become BF16 in registers, for one multiply, and are then overwritten.

This post walks that path using the [source SGLang shipped](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/jit/csrc/gemm/marlin_moe/marlin_template.h) at `a55ab7d5`, the originally announced base. The serving track closed on November 19, 2026, so nothing here is a live tip. I have not profiled this kernel. What follows is source reading and arithmetic, and I say so where only a profile could settle it.

## 1. Where Marlin sits in the baseline

The baseline for `muse_moe_w4a16` is not one kernel. It is a chain of launches:

1. `moe_align_block_size` sorts the token-to-expert routes and cuts them into blocks.
2. Marlin computes gate and up: 4096 inputs, 8192 outputs per route.
3. `silu_and_mul` turns those into 4096 activations.
4. Marlin computes the down projection: 4096 inputs, 4096 outputs.
5. A Triton kernel applies the post-expert norm and sums each token's routes.

Steps 1 and 5 have their own posts: [the routing kernels](/blog/machine-learning/gpu-kernel-engineering/moe-routing-kernels-sigmoid-topk-sort-and-align) and [fusing SwiGLU, norm and sum](/blog/machine-learning/gpu-kernel-engineering/fusing-swiglu-post-expert-norm-and-weighted-sum). Here we care about steps 2 and 4.

The unit of work inside them is the **MoE block**: up to `moe_block_size` tokens that all go to the same expert. The kernel receives a list of blocks and, for each, an expert id. The block size is fixed for the whole launch, because it is a C++ template parameter. Keep that in mind. It is where the trouble starts.

## 2. One warp step: from 576 bytes to a product

A warp is 32 threads that execute together. In one step, a Marlin warp handles a brick of weights 16 long in K (inputs) and 64 wide in N (outputs). That is 1,024 weights: 512 bytes of codes plus 64 bytes of block scales.

The layout is arranged so each thread's 16 bytes of codes are exactly the ones its part of the matrix instruction wants. I worked through that mapping, with a round-trip script, in [the post on repacking](/blog/machine-learning/gpu-kernel-engineering/lossless-weight-repacking-in-prepare). The payoff appears here: one plain load per thread, and no shuffling between lanes.

Then a loop runs four times. Each pass takes one 32-bit word, which holds eight codes, and does three things:

- **Unpack.** Shifts and masks drop the codes into BF16 bit positions. Nothing is numerically converted.
- **Scale.** Paired BF16 multiplies apply the block scale. The expert's global scale waits until the result is written.
- **Multiply.** `mma.sync` runs on the tokens already in registers and adds into FP32 accumulators.

The token loop is the innermost one. A source comment says why: "to encourage overlapping dequantization and matmul operations". While the tensor cores chew on one word, the integer units can prepare the next.

### The transposed trick for eight tokens

`mma.sync.m16n8k16` produces a tile of 16 rows by 8 columns. The usual convention puts tokens on the 16 side. With only 8 tokens, half of that tile is empty.

![Two 16 by 8 output tiles: tokens on the 16-row side leave half the cells as padding, weights on that side fill all 128](/imgs/blogs/marlin-w4a16-anatomy-2.webp)

When `moe_block_size` is 8, Marlin swaps the operands. The weights take the 16-wide side and the 8 tokens take the 8-wide side. One instruction now does what took two, and every cell is useful. The function is called `mma_trans`, and it only relabels which registers go to which operand. The contest's winning build used the same idea on the newer `wgmma`, as its [teardown](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) describes.

## 3. The async pipeline

Loads from HBM are slow to arrive, so Marlin asks early. Each thread block (a group of 128 or 256 threads on one SM) owns a ring of four slots in shared memory. Each slot holds one tile of weights, its scales, and the matching piece of the tokens. Loads are issued with `cp.async`, which returns immediately.

<figure class="blog-anim">
<svg viewBox="0 0 720 300" role="img" aria-label="Four shared-memory slots over eight ticks: three tiles load, tiles are multiplied one per tick while later tiles load, then the ring empties before the next column" style="width:100%;height:auto;max-width:760px">
<style>
.mw-slot{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db);stroke-width:1.5}
.mw-l{fill:none;stroke:var(--accent,#6366f1);stroke-width:2;stroke-dasharray:6 5}
.mw-r{fill:var(--accent,#6366f1);opacity:.28}
.mw-m{fill:var(--accent,#6366f1)}
.mw-t{font:600 16px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937);text-anchor:middle}
.mw-w{font:600 16px ui-sans-serif,system-ui;fill:#fff;text-anchor:middle}
.mw-s{font:500 14px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280);text-anchor:middle}
@keyframes mw-k{0%{opacity:1}12.5%{opacity:0}100%{opacity:0}}
.mw-f{opacity:0;animation:mw-k 12s step-end infinite}
.mw-f0{animation-delay:0.0s}
.mw-f1{animation-delay:1.5s}
.mw-f2{animation-delay:3.0s}
.mw-f3{animation-delay:4.5s}
.mw-f4{animation-delay:6.0s}
.mw-f5{animation-delay:7.5s}
.mw-f6{animation-delay:9.0s}
.mw-f7{animation-delay:10.5s}
@media (prefers-reduced-motion:reduce){.mw-f{animation:none;opacity:0}.mw-f2{opacity:1}}
</style>
<text class="mw-s" x="105" y="28">slot 0</text>
<rect class="mw-slot" x="30" y="40" width="150" height="100" rx="8"/>
<text class="mw-s" x="275" y="28">slot 1</text>
<rect class="mw-slot" x="200" y="40" width="150" height="100" rx="8"/>
<text class="mw-s" x="445" y="28">slot 2</text>
<rect class="mw-slot" x="370" y="40" width="150" height="100" rx="8"/>
<text class="mw-s" x="615" y="28">slot 3</text>
<rect class="mw-slot" x="540" y="40" width="150" height="100" rx="8"/>
<text class="mw-s" x="360" y="184">tensor cores, tick by tick</text>
<rect class="mw-slot" x="30" y="196" width="77" height="34" rx="5"/>
<rect class="mw-slot" x="113" y="196" width="77" height="34" rx="5"/>
<rect class="mw-slot" x="196" y="196" width="77" height="34" rx="5"/>
<rect class="mw-slot" x="279" y="196" width="77" height="34" rx="5"/>
<rect class="mw-slot" x="362" y="196" width="77" height="34" rx="5"/>
<rect class="mw-slot" x="445" y="196" width="77" height="34" rx="5"/>
<rect class="mw-slot" x="528" y="196" width="77" height="34" rx="5"/>
<rect class="mw-slot" x="611" y="196" width="77" height="34" rx="5"/>
<g class="mw-f mw-f0">
<rect class="mw-l" x="38" y="48" width="134" height="84" rx="6"/>
<text class="mw-t" x="105" y="86">tile 0</text><text class="mw-t" x="105" y="110">loading</text>
<rect class="mw-l" x="208" y="48" width="134" height="84" rx="6"/>
<text class="mw-t" x="275" y="86">tile 1</text><text class="mw-t" x="275" y="110">loading</text>
<rect class="mw-l" x="378" y="48" width="134" height="84" rx="6"/>
<text class="mw-t" x="445" y="86">tile 2</text><text class="mw-t" x="445" y="110">loading</text>
<rect class="mw-l" x="30" y="196" width="77" height="34" rx="5"/>
<text class="mw-t" x="360" y="268">fill: nothing to multiply</text>
</g>
<g class="mw-f mw-f1">
<rect class="mw-m" x="38" y="48" width="134" height="84" rx="6"/>
<text class="mw-w" x="105" y="86">tile 0</text><text class="mw-w" x="105" y="110">multiply</text>
<rect class="mw-r" x="208" y="48" width="134" height="84" rx="6"/>
<text class="mw-t" x="275" y="86">tile 1</text><text class="mw-t" x="275" y="110">ready</text>
<rect class="mw-l" x="378" y="48" width="134" height="84" rx="6"/>
<text class="mw-t" x="445" y="86">tile 2</text><text class="mw-t" x="445" y="110">loading</text>
<rect class="mw-l" x="548" y="48" width="134" height="84" rx="6"/>
<text class="mw-t" x="615" y="86">tile 3</text><text class="mw-t" x="615" y="110">loading</text>
<rect class="mw-m" x="113" y="196" width="77" height="34" rx="5"/>
<text class="mw-t" x="360" y="268">multiply tile 0</text>
</g>
<g class="mw-f mw-f2">
<rect class="mw-l" x="38" y="48" width="134" height="84" rx="6"/>
<text class="mw-t" x="105" y="86">tile 4</text><text class="mw-t" x="105" y="110">loading</text>
<rect class="mw-m" x="208" y="48" width="134" height="84" rx="6"/>
<text class="mw-w" x="275" y="86">tile 1</text><text class="mw-w" x="275" y="110">multiply</text>
<rect class="mw-r" x="378" y="48" width="134" height="84" rx="6"/>
<text class="mw-t" x="445" y="86">tile 2</text><text class="mw-t" x="445" y="110">ready</text>
<rect class="mw-l" x="548" y="48" width="134" height="84" rx="6"/>
<text class="mw-t" x="615" y="86">tile 3</text><text class="mw-t" x="615" y="110">loading</text>
<rect class="mw-m" x="196" y="196" width="77" height="34" rx="5"/>
<text class="mw-t" x="360" y="268">multiply tile 1</text>
</g>
<g class="mw-f mw-f3">
<rect class="mw-l" x="38" y="48" width="134" height="84" rx="6"/>
<text class="mw-t" x="105" y="86">tile 4</text><text class="mw-t" x="105" y="110">loading</text>
<rect class="mw-l" x="208" y="48" width="134" height="84" rx="6"/>
<text class="mw-t" x="275" y="86">tile 5</text><text class="mw-t" x="275" y="110">loading</text>
<rect class="mw-m" x="378" y="48" width="134" height="84" rx="6"/>
<text class="mw-w" x="445" y="86">tile 2</text><text class="mw-w" x="445" y="110">multiply</text>
<rect class="mw-r" x="548" y="48" width="134" height="84" rx="6"/>
<text class="mw-t" x="615" y="86">tile 3</text><text class="mw-t" x="615" y="110">ready</text>
<rect class="mw-m" x="279" y="196" width="77" height="34" rx="5"/>
<text class="mw-t" x="360" y="268">multiply tile 2</text>
</g>
<g class="mw-f mw-f4">
<rect class="mw-r" x="38" y="48" width="134" height="84" rx="6"/>
<text class="mw-t" x="105" y="86">tile 4</text><text class="mw-t" x="105" y="110">ready</text>
<rect class="mw-l" x="208" y="48" width="134" height="84" rx="6"/>
<text class="mw-t" x="275" y="86">tile 5</text><text class="mw-t" x="275" y="110">loading</text>
<rect class="mw-m" x="548" y="48" width="134" height="84" rx="6"/>
<text class="mw-w" x="615" y="86">tile 3</text><text class="mw-w" x="615" y="110">multiply</text>
<rect class="mw-m" x="362" y="196" width="77" height="34" rx="5"/>
<text class="mw-t" x="360" y="268">multiply tile 3</text>
</g>
<g class="mw-f mw-f5">
<rect class="mw-m" x="38" y="48" width="134" height="84" rx="6"/>
<text class="mw-w" x="105" y="86">tile 4</text><text class="mw-w" x="105" y="110">multiply</text>
<rect class="mw-r" x="208" y="48" width="134" height="84" rx="6"/>
<text class="mw-t" x="275" y="86">tile 5</text><text class="mw-t" x="275" y="110">ready</text>
<rect class="mw-m" x="445" y="196" width="77" height="34" rx="5"/>
<text class="mw-t" x="360" y="268">multiply tile 4</text>
</g>
<g class="mw-f mw-f6">
<rect class="mw-m" x="208" y="48" width="134" height="84" rx="6"/>
<text class="mw-w" x="275" y="86">tile 5</text><text class="mw-w" x="275" y="110">multiply</text>
<rect class="mw-m" x="528" y="196" width="77" height="34" rx="5"/>
<text class="mw-t" x="360" y="268">multiply tile 5</text>
</g>
<g class="mw-f mw-f7">
<rect class="mw-l" x="611" y="196" width="77" height="34" rx="5"/>
<text class="mw-t" x="360" y="268">drain: reduce and write</text>
</g>
</svg>
<figcaption>A six-tile column through the four-slot ring. The tensor cores idle in the first tick, while the ring fills, and in the last, while the sums are reduced and written. Then the next column starts empty again.</figcaption>
</figure>

The rule for overlap is a single line: wait until at most `stages - 2` loads are outstanding. So one tile is being multiplied, one is ready, and two are on their way.

Is that deep enough? Take the smaller tile in the source, 64 in K by 128 in N. It holds 4,096 bytes of codes and 512 of scales. If four thread blocks share an SM, each with two tiles in flight, that is ${4 \times 2 \times 4{,}608 = 36{,}864}$ bytes requested ahead. An SM's fair share of H200's [4.8 TB/s](https://www.nvidia.com/en-us/data-center/h200/) is 19.9 bytes per clock, with 132 SMs at the 1.83 GHz that 989 TFLOPS implies. The requests cover about 1,850 clocks, or 1 µs of latency.

So mid-column depth is not the obvious weakness. The ends are. At the bottom of every column the code waits for all copies, reduces, writes, and calls `start_pipes()` again with an empty ring. A pipeline that is refilled every few dozen tiles pays its latency again and again. Neighbouring thread blocks on the same SM can hide some of that. They cannot hide it when they drain together.

## 4. How the work is dealt out

Suppose three experts are active. The gate/up matrix of each is 4096 by 8192. With tiles of 64 by 128, each expert gives 64 tiles down and 64 columns across, so there are ${3 \times 64 \times 64 = 12{,}288}$ tiles in the launch.

Marlin deals them in equal runs. With four thread blocks per SM there are 528, and $\lceil 12{,}288 / 528 \rceil = 24$ tiles each. Thread block 0 takes tiles 0 to 23, thread block 1 takes the next 24, and so on. They run down a column and continue at the top of the next. The figure shows the first four columns; the last thread block in it carries on into the fifth.

![Four columns of 64 tiles cut into runs of 24, so some thread blocks straddle two columns and each column needs three or four partial sums merged](/imgs/blogs/marlin-w4a16-anatomy-3.webp)

This is elegant. Every thread block gets the same count, whatever the shape, except for a few at the tail. The deal is computed from the thread block's index alone, with no scheduler and no host. A CUDA graph can replay it with different routings, because the kernel reads the number of blocks from device memory.

The price is in the seams. A column is one set of outputs, and its sum over K is now split across three or four thread blocks. Someone has to add the pieces.

![Four lanes share one column: three finish multiplying together and the fourth, with fewer tiles, finishes early; they then add their partial sums one after another in a staircase of waiting](/imgs/blogs/marlin-w4a16-anatomy-4.webp)

Marlin adds them in order. Each column has a lock, which is just an integer in global memory. A thread block spins until the integer equals its position, loads the FP32 partial sums, adds its own, stores them, and increments the integer. Only the last one converts to BF16 and writes. The baseline picks this ordered path (`use_atomic_add=False`) with FP32 partials (`use_fp32_reduce=True`), which is the accurate choice. For a block of 8 tokens and 128 outputs each hand-off moves 4 KB, which is small. The waiting is the cost, and it grows with the length of the chain.

### Who decides how many thread blocks fit?

A host-side function tries two tile shapes and keeps the one that lets the most thread blocks fit on an SM, up to 4 for small blocks and 2 for large ones. For 64 by 128 tiles and 8 tokens, shared memory needs 28,736 bytes plus a 1,536-byte reserve, so four fit easily in 227 KB. Registers are the tighter limit. Four blocks of 128 threads leave at most 127 registers per thread. Whether the compiled kernel stays under that is not visible in the source, so read "four per SM" as the best case.

The function optimizes *occupancy*, not time. The authors of that commit knew it. A special case for a DeepSeek shape overrides it, with a comment saying that shape wants "fewer persistent blocks than the occupancy-only heuristic". There is no such entry for Muse Spark's 4096 by 8192. If you ever tune the stock path instead of replacing it, start here.

## 5. Why it wins at small m

Put the pieces on one scale: clocks per warp step, per SM. One step consumes 576 bytes.

- **Bytes.** ${576 / 19.9 = 28.9}$ clocks to arrive.
- **Decode.** The [NVFP4 post](/blog/machine-learning/gpu-kernel-engineering/nvfp4-on-a-gpu-with-no-fp4-tensor-cores) counts up to 28.5 instructions per word. A step is four words per thread, and an SM issues four warp instructions per clock, so that is up to 28.5 clocks.
- **Math.** One `mma.sync` is 4,096 floating-point operations, one clock of an SM's dense BF16 peak. On Hopper `mma.sync` reaches [at most two thirds of that](https://tridao.me/blog/2024/flash3/), so 1.5 clocks. Eight tokens need 4 of them, 16 need 8, and every further 16 add 8 more.

![Bars of mma.sync clocks per warp step rising from 6 at 8 tokens to 48 at 64, crossing the 28.9-clock byte line near 39 tokens](/imgs/blogs/marlin-w4a16-anatomy-5.webp)

At 8 tokens the math is 6 clocks against 28.9 of bytes. Marlin decodes once and reuses the result for every token in the block, so extra tokens cost only their multiplies. That is the whole argument for fused dequantization, and it holds until the math bar reaches the line. A kernel that wrote BF16 weights back to memory would move 16 bits per weight instead of 4.5, and lose by about 3.6× before it started. (The general pattern is covered in [dequant-fused GEMM](/blog/machine-learning/inference-engineering/dequant-fused-gemm-int4-weights-on-the-fly).)

Notice the uncomfortable detail on the left. Decode is nearly as tall as the bytes. It is an upper bound, since the compiler can merge logical operations, but it means Marlin at one token has little slack. A stall anywhere shows up directly in the time.

The crossing is at ${28.9 / 0.75 \approx 39}$ tokens per expert. With `wgmma` at full rate it would be 58. Between those two numbers, the instruction choice alone decides whether you are limited by memory or by math.

## 6. Where it stops: the block is a template, the routing is not

Thirty-nine tokens per expert sounds far away. The largest scored shape has 256 tokens and 384 routes to this GPU, which is about 16 per active expert. Marlin should be comfortable there.

It is not, because the tensor cores never see 16. They see the block size. The baseline picks it from the *average*: the first candidate of 8, 16, 32, 48, 64 for which `tokens * 8 / 32 / candidate` falls below 0.9. At 256 tokens the formula gives 64 tokens per expert, no candidate passes the test, and the loop ends on the last one: 64.

Read that formula again. Under 8-way expert parallelism only a fraction of each token's 8 routes land on this GPU. The heuristic divides *all* the routes by the *local* expert count, so it overestimates by a factor of 8 on an average GPU, and by about 5 on the busiest one.

![Twenty-five experts sorted by token count, each drawn as a small solid column inside 64-token boxes that are mostly padding](/imgs/blogs/marlin-w4a16-anatomy-6.webp)

In this draw, 25 experts are active. Two of them hold 79 and 75 tokens, which spills into a second block. The median expert has 8. All 27 blocks compute 64 rows, because the multiply loop runs over a compile-time count and has no check for valid tokens. The kernel skips loading and writing the empty rows. It does not skip multiplying them.

This script reproduces the routing recipe from the judge's `reference.py` and the block choice from `baseline.py`, then averages 2,000 draws. It runs on a CPU:

```python
"""How SGLang's Marlin path cuts routed tokens into MoE blocks. CPU only."""
import torch

TOP_K, LOCAL, EXPERTS = 8, 32, 256
WEIGHTS = 3 * 4096 * 4096                        # one expert: gate, up, down
BYTES_US = WEIGHTS * 9 / 16 / 4.8e12 * 1e6       # NVFP4 bytes over HBM
MMA_US = 2 * WEIGHTS / (989e12 * 2 / 3) * 1e6    # one token row at mma.sync's cap

def tokens_per_expert(bs, seed):                 # same recipe as the judge's reference.py
    g = torch.Generator().manual_seed(seed)
    s = torch.rand((bs, EXPERTS), generator=g)
    z = torch.randn((EXPERTS,), generator=g)
    u = torch.rand((EXPERTS,), generator=g).clamp(min=1e-12)
    ids = (s + 0.03 * z / (-u.log()).sqrt()).topk(TOP_K, dim=-1).indices
    busiest = torch.bincount((ids // LOCAL).flatten(), minlength=8).argmax()
    ids = (ids - LOCAL * busiest) % EXPERTS
    return torch.bincount(ids[ids < LOCAL], minlength=LOCAL)

def block_size(bs):                              # baseline.py's candidate loop
    for b in (8, 16, 32, 48, 64):
        if bs * TOP_K / LOCAL / b < 0.9:
            break
    return b

print(" bs  block  routes  experts  blocks  fill | bytes_us  mma_us  mma_us(round to 8)")
for bs in (1, 8, 16, 32, 128, 256):
    b, total = block_size(bs), torch.zeros(4, dtype=torch.float64)
    for seed in range(2000):
        n = tokens_per_expert(bs, seed)
        total += torch.stack([n.sum(), (n > 0).sum(), ((n + b - 1) // b).sum(),
                              ((n + 7) // 8 * 8).sum()])
    routes, experts, blocks, tight = (total / 2000).tolist()
    print(f"{bs:3d} {b:6d} {routes:7.1f} {experts:8.1f} {blocks:7.1f} {routes / (blocks * b):5.0%} |"
          f" {blocks * BYTES_US:8.1f} {blocks * b * MMA_US:7.1f} {tight * MMA_US:10.1f}")
```

```console
 bs  block  routes  experts  blocks  fill | bytes_us  mma_us  mma_us(round to 8)
  1      8     2.6      2.6     2.6   12% |     15.2     3.2        3.2
  8      8    13.6      8.5     8.5   20% |     49.9    10.3       10.3
 16      8    25.8     11.8    12.2   26% |     71.9    14.9       14.9
 32     16    50.1     15.9    16.3   19% |     96.0    39.8       21.2
128     48   193.4     22.6    23.3   17% |    137.4   170.7       44.5
256     64   384.2     24.7    26.1   23% |    154.0   255.2       73.7
```

The two time columns are lower bounds, not timings. `bytes_us` reads the weights once per block at full bandwidth. `mma_us` is the padded math at the `mma.sync` cap. My draws use CPU random numbers, so they differ from the seeds the judge ran.

Three things come out of it.

**Decode is a bytes problem, as designed.** At 1 to 32 tokens the math stays well under the bytes even though the blocks are 12 to 26% full. Padding is free while memory is the limit.

**Verify is a padding problem.** At 256 tokens the padded math needs 255 µs against 154 µs of bytes. The kernel is compute-bound on zeros. Rounding each expert up to a multiple of 8 instead would need 74 µs at the same instruction rate, well under the bytes. No faster tensor core is required. The work was never there.

**Rereading is minor.** A hot expert split over two blocks has its weights read twice. That lifts blocks above experts by only about 6% at the largest shape. Shrinking the block to fix padding would make it worse: at 16 tokens per block, an expert with 79 tokens would stream its 28.3 MB five times. The real fix is to separate the two sizes. Read a weight tile once, then loop over however many tokens that expert has.

### The gap that remains

Take the larger of the two bounds for each load, and average the six loads geometrically, as the challenge does. That gives 78 µs per layer, or about 4,690 µs over the 60 expert layers. SGLang's published time was 13,448.5 µs, 2.9 times more. The judge's own floor is 3,055 µs.

So padding and rereads explain part of the distance and leave most of it open. The candidates are all visible above: decode near its issue limit, ring refills, ordered reductions, activations that travel through memory between launches, and the fixed cost of several launches. The source cannot rank them. A [profile](/blog/machine-learning/gpu-kernel-engineering/reading-an-nsight-compute-profile) can, and should be the first thing you take.

## 7. What to keep and what to replace

| Marlin's choice | Verdict for this problem | Why |
| --- | --- | --- |
| Dequantize in registers, never write back | Keep | Anything else moves 3.6× the bytes |
| Weights laid out for the instruction | Keep the idea, redo the layout | A `wgmma` fragment is different |
| Weights on the wide side at 8 tokens | Keep and extend | Same logic holds for 64-row `wgmma` |
| FP32 accumulation | Keep | Cheap accuracy margin |
| Block size as a template | Replace | Pads 16 real tokens to 64 |
| Equal runs of tiles | Rethink | Balanced in tiles, not in tokens |
| Ordered reduction over a lock | Shorten or avoid | Give a column to one SM when you can |
| Refill the ring per column | Replace with a persistent loop | Loads can run into the next column |
| Separate SwiGLU launch | Fuse | The gate and up values were just in registers |

The equal-runs row is subtler than it looks. If you fix padding, tiles stop costing the same: one with 79 tokens takes longer than one with 1. Balancing then needs a cost per expert, which is the subject of [grouped GEMM under skewed routing](/blog/machine-learning/gpu-kernel-engineering/grouped-gemm-under-skewed-routing).

### When Marlin is still the right answer

Reach for it when the layer is dense, the batch is steady and small, and you want one kernel that runs on every GPU since Ampere. Nothing in it needs Hopper. For a 4-bit dense layer serving a handful of requests, the paper's near-4× is hard to improve on by much.

Do not reach for it when tokens per expert vary widely, when m passes about 39 on Hopper, or when the math is the limit from the start. The 16K-token prefill chunk is that last case, and it has [its own design](/blog/machine-learning/gpu-kernel-engineering/the-prefill-grouped-nvfp4-gemm-is-compute-bound).

Attention tells a similar story from another direction: a strong general kernel whose assumptions do not quite match the workload. The companion read is [inside FA3 and SGLang's attention baseline](/blog/machine-learning/gpu-kernel-engineering/inside-fa3-and-sglangs-attention-baseline).

## On the board

> **Moves:** `muse_moe_w4a16` directly, where Marlin runs twice per call, and the expert half of `muse_decode_layer`.
>
> **Lever:** at decode, bytes and launches: decode cheaply, keep the ring full across columns, fuse the epilogues. At verify, padding: one weight read, then only the tokens that exist.
>
> **Rule fence:** the weights had to stay NVFP4, repacked or losslessly smaller in `prepare()`, and activations had to stay BF16 where SGLang kept BF16. Token counts per expert are input values, so any per-expert choice had to be made on the device. Host branching on them would break the CUDA graph, while branching on shapes and `config` was fine.
