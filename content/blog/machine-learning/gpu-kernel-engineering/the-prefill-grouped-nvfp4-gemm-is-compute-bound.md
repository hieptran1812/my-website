---
title: "The prefill grouped NVFP4 GEMM is compute-bound, except when it isn't"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "What the arithmetic says about 4-bit expert GEMMs at prefill on H200: which shapes the tensor cores really limit, and how token tile width decides whether your kernel ever reaches that limit."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "nvfp4", "grouped-gemm", "prefill", "h200", "hopper", "wgmma", "moe", "roofline"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 13
---

I planned this post with its title already written. The reasoning took one line: prefill pushes hundreds or thousands of tokens through the experts at once, so the weights are read once and reused many times, so the tensor cores must be the limit. Then I did the division for each scored shape. The title is right for two loads out of three. On the third, the weights take longer to read than to multiply.

The [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded), which closed on 2026-11-19, had one problem for this case. `muse_prefill_layer` runs a whole Muse Spark Open decoder layer on one H200, at the shapes of an agentic coding turn: 753 new tokens, four such turns together, and 16,384-token chunks of a first prompt. Its task file says most of the time goes to the routed experts, "as one large grouped NVFP4 GEMM".

![Log-log chart of expert time against routes: a flat 189 microsecond read line and a rising math line that cross near 1,850 routes, with the 753-token shape left of the crossing](/imgs/blogs/the-prefill-grouped-nvfp4-gemm-is-compute-bound-1.webp)

The diagram above is the mental model. Think of a kitchen. Fetching the ingredients for a dish takes the same time whether you cook one plate or a hundred. Cooking grows with the plates. A kitchen is "stove-bound" only once there are enough plates per trip. Here a trip is one pass over an expert's 4-bit weights, and a plate is one token. This post finds the number of plates per trip, shape by shape, and then shows how an ordinary kernel can throw that advantage away by making too many trips.

## 1. The two numbers that decide it

Each expert has gate, up and down matrices of 4096 × 4096 each, so 50.3 million weights. NVFP4 stores a weight in 0.5625 bytes: 4 bits of code, plus one FP8 scale per 16 weights. I use the judge's own constants for the [H200](https://www.nvidia.com/en-us/data-center/h200/), 4.8 TB/s and 989 dense BF16 TFLOP/s:

$$t_{\text{read}} = \frac{50.3\text{M} \times 0.5625}{4.8 \times 10^{12}} = 5.90\ \mu s, \qquad t_{\text{math}} = \frac{2 \times 50.3\text{M}}{989 \times 10^{12}} = 0.102\ \mu s\ \text{per token}.$$

Reading is paid once per expert. Math is paid once per *route*, meaning one token visiting one expert. They balance at $5.90 / 0.102 \approx 58$ tokens on an expert.

This GPU holds 32 of the 256 experts. If all 32 are touched, reading them takes $32 \times 5.90 = 188.7$ µs, and the math catches up at about 1,854 routes.

### How many routes does each shape have?

The task file does not print route counts, but we can recover them. The judge's floor for a compute-bound shape is a sum of FLOP terms, and its formula is in `reference.py`. Subtract the dense projections, the router and the attention, and what remains is the experts. The formula credits only 75% of the expected routes, so divide by 0.75. For the 753-token sliding layer:

- Dense projections and router: 146.9 µs. Attention over a 2,048-token window: 6.4 µs.
- The published floor is 257.0 µs, which leaves 103.7 µs, or 1,019 credited routes.
- Expected routes: $1019 / 0.75 \approx 1359$, about 1.8 per token.

Balanced routing would give 1 route per token (8 picks over 8 GPUs). The judge times the busiest GPU, hence 1.8. The other sliding shapes give nearly the same ratio:

| Shape (sliding layer) | Tokens | Routes here | Tokens per expert | Math | Reading 32 experts | Math ÷ read |
|---|---|---|---|---|---|---|
| turn 1 | 753 | 1,359 | 42 | 138 µs | 189 µs | **0.73** |
| turn 4 | 3,012 | 5,543 | 173 | 564 µs | 189 µs | 2.99 |
| first turn | 16,384 | 30,499 | 953 | 3,104 µs | 189 µs | 16.4 |

Now we can grade the title. At 3,012 and 16,384 tokens the expert GEMM is compute-bound, by 3× and 16×. At 753 tokens it is bandwidth-bound if every local expert is touched.

That "if" matters. The two sides balance at $138.3 / 5.90 \approx 23$ experts. The standalone experts problem gives a hint: its floor at 256 tokens [credits 18.3 experts](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops), also at 75%, so about 24 are expected there. Three times the tokens can only touch more. So turn 1 sits at the ridge or on the bandwidth side of it.

## 2. "Compute-bound" is true of the layer, not of each kernel in it

[The roofline post](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops) says every prefill shape is compute-bound. That is a statement about the whole layer, and it holds. At 753 tokens the sliding layer reads at most 245 µs of data, against 257 µs of credited math.

A layer-wide roofline adds all bytes together, adds all FLOPs together, and takes the larger. That silently assumes the experts' slow reads can hide behind the projections' math. But they are different kernels, in sequence, and each depends on the one before. The dense weights cross into compute-bound at [206 tokens](/blog/machine-learning/gpu-kernel-engineering/hopper-sm90-for-kernel-writers-wgmma-tma-clusters), so at 753 they have plenty of spare bandwidth. The expert kernel cannot borrow it.

![Four stacked bars of the judge's floor: experts are 40 percent on sliding layers and 20 percent on full layers, with dense projections or attention taking the rest](/imgs/blogs/the-prefill-grouped-nvfp4-gemm-is-compute-bound-2.webp)

The bars split the floors into their three parts, and they correct a second belief. At the floor, experts are *not* most of the layer. On sliding layers they are about 40%, behind the dense projections at 56 to 57%. On full-attention layers with a long cached context they drop to between 20 and 30%.

So "most of the time goes to the routed experts" describes SGLang's kernel, not the hardware's limits. When a block takes a larger share of the real time than of the ideal time, it is the block furthest from its ideal. The [layer-strip post](/blog/machine-learning/gpu-kernel-engineering/one-layer-on-one-h200-where-the-microseconds-go) saw the same gap on the 16K chunk.

One caution about these floors. They count attention only to tokens already in the cache. The first 16K chunk has none, so its floor charges nothing for attention, though 16,384 tokens attending to each other cost about 556 µs of math at peak.

## 3. Skew splits one call into two regimes

A grouped GEMM is 32 separate multiplications in one launch, and each has its own token count. Real routing is skewed: a few experts take most tokens.

![Columns of cells for 32 experts: eight hot ones rise far above the 58-token line, twenty-four cold ones sit far below it](/imgs/blogs/the-prefill-grouped-nvfp4-gemm-is-compute-bound-3.webp)

The figure uses made-up routing with nearly the turn-1 total. Eight hot experts get 127 tokens each and 24 cold ones get 14. That is 1,352 routes, and no expert is near the average of 42.

- **Hot experts:** $8 \times 127 \times 0.102 = 103$ µs of math. Compute-bound.
- **Cold experts:** $24 \times 5.90 = 142$ µs of reading. Bandwidth-bound, by 4×.
- **One group after the other:** $103 + 142 = 245$ µs.
- **Perfectly overlapped:** $\max(138, 189) = 189$ µs.

Same work, 23% less time, and the only change is what runs at the same moment. If the scheduler finishes the hot experts first and the cold ones last, tensor cores starve at the end while HBM sat idle at the start. Mix them, and one group's math covers the other's reads.

The winning serving build has evidence that this is worth doing. A comment in its [published patch](https://github.com/DongyunZou/muse-spark-h200-serving) describes a tile order that alternates heavy and light experts. How to build such a queue is the subject of [grouped GEMM under skewed routing](/blog/machine-learning/gpu-kernel-engineering/grouped-gemm-under-skewed-routing).

## 4. A narrow tile puts you back on the ridge

Now take the shape that is clearly compute-bound, 953 tokens per expert. Will any reasonable kernel run at the speed of the tensor cores? No, because no kernel multiplies 953 tokens at once. It cuts them into tiles, and with NVFP4 **every tile makes its own trip**: load the codes, unpack them, multiply, throw the BF16 away.

SGLang's baseline picks its tile from a list, `(8, 16, 32, 48, 64)`. At all prefill shapes it lands on 64, the largest entry. ([The Marlin anatomy post](/blog/machine-learning/gpu-kernel-engineering/marlin-w4a16-anatomy) covers the kernel.) So the intensity the hardware sees comes from 64 tokens, not 953. Sixty-four is barely above the 58-token ridge.

Unpacking is a second cost per trip. Counting operators in Marlin's source gave [about 28.5 issue slots per 32-bit word](/blog/machine-learning/gpu-kernel-engineering/nvfp4-on-a-gpu-with-no-fp4-tensor-cores) of eight codes, as an upper bound. This script puts the three costs side by side. It is a model, not a benchmark:

```python
BW, PEAK, SMS = 4.8e12, 989e12, 132
CLK = PEAK / (SMS * 4096)            # Hz implied by 4,096 BF16 FLOP per clock per SM
W = 3 * 4096 * 4096                  # weights in one expert: gate, up, down
BYTES, WORDS = W * 0.5625, W / 8     # codes + block scales; 32-bit words of codes
UNPACK = 28.5                        # issue slots per word, Marlin source count

def cost(routes_per_expert, width, experts=32):
    passes = experts * -(-routes_per_expert // width)      # ceil
    math = 2 * W * routes_per_expert * experts / PEAK
    hbm = passes * BYTES / BW                              # no L2 reuse between passes
    issue = passes * WORDS * UNPACK / (128 * SMS * CLK)
    return passes, *(1e6 * t for t in (math, hbm, issue))

for name, r in (("753 x 1", 42), ("753 x 4", 173), ("16,384", 953)):
    for width in (64, 128, 256):
        p, m, h, i = cost(r, width)
        print(f"{name:8s} tile={width:3d} passes={p:3d} math={m:6.0f} "
              f"hbm={h:5.0f} issue={i:5.0f} us  hbm/math={h/m:4.2f}")
```

Its output:

```
753 x 1  tile= 64 passes= 32 math=   137 hbm=  189 issue=  186 us  hbm/math=1.38
753 x 1  tile=128 passes= 32 math=   137 hbm=  189 issue=  186 us  hbm/math=1.38
753 x 1  tile=256 passes= 32 math=   137 hbm=  189 issue=  186 us  hbm/math=1.38
753 x 4  tile= 64 passes= 96 math=   563 hbm=  566 issue=  557 us  hbm/math=1.00
753 x 4  tile=128 passes= 64 math=   563 hbm=  377 issue=  371 us  hbm/math=0.67
753 x 4  tile=256 passes= 32 math=   563 hbm=  189 issue=  186 us  hbm/math=0.33
16,384   tile= 64 passes=480 math=  3104 hbm= 2831 issue= 2785 us  hbm/math=0.91
16,384   tile=128 passes=256 math=  3104 hbm= 1510 issue= 1485 us  hbm/math=0.49
16,384   tile=256 passes=128 math=  3104 hbm=  755 issue=  743 us  hbm/math=0.24
```

![Grouped bars for tiles of 64, 128 and 256 tokens: at 64, memory and issue slots are each about 90 percent as long as the math; at 256 both fall under a quarter](/imgs/blogs/the-prefill-grouped-nvfp4-gemm-is-compute-bound-4.webp)

Read the 16,384 rows, drawn above. With 64-token tiles, HBM needs 91% of the math time and unpacking needs 90%. On paper it is still compute-bound, but you are asking for near-perfect bandwidth, near-perfect instruction issue and near-perfect tensor core use, all at once. I would not plan on it. With 256-token tiles the other two resources fall below a quarter, and they can be sloppy without anyone noticing.

The turn-4 rows are the striking ones. This shape has a 3× margin as a workload and exactly none with 64-token tiles.

Two assumptions deserve daylight. Passes over the same expert may hit the [50 MB L2 cache](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) if they run close together, which would lower the HBM column. The issue column gets no such relief: every tile unpacks again, wherever the bytes came from. And the slot count may be too high, since the compiler merges operators.

**So compute-bound is something your kernel earns, not something the workload hands you.**

## 5. Hiding the unpack behind the multiply

Hopper's `wgmma` in BF16 multiplies 64 rows of A by $N$ columns of B, 16 deep. Put the weights in A, unpacked in registers, and the tokens in B. [The Hopper post](/blog/machine-learning/gpu-kernel-engineering/hopper-sm90-for-kernel-writers-wgmma-tma-clusters) covers the instruction. One SM does 2,048 BF16 multiply-adds per clock, so one instruction keeps the tensor cores busy for

$$\frac{64 \times N \times 16}{2048} = \frac{N}{2}\ \text{clocks}.$$

Its 1,024 weights are 128 code words, one per thread of a warp group. An SM issues up to 128 thread-instructions per clock, so 28.5 operators per word take 28.5 clocks.

![Two clock lanes: with 64-token tiles a 28.5-clock unpack nearly fills each 32-clock multiply; with 256-token tiles it leaves about 100 clocks free](/imgs/blogs/the-prefill-grouped-nvfp4-gemm-is-compute-bound-5.webp)

At $N = 64$ the multiply lasts 32 clocks and the unpack needs 28.5 of them. That leaves 3.5 clocks per step for loads, barriers, scale handling and loop control. At $N = 256$ the multiply lasts 128 clocks, and about 100 are free. The general rule is a budget of $N/2$ issue slots per code word.

`wgmma` makes the overlap possible, because it is asynchronous: a warp group starts the multiply, then its threads are free to do something else. The usual arrangement is two warp groups taking turns, where one unpacks slice $k+1$ while the other's multiply on slice $k$ occupies the tensor cores. The pattern is explained in [warp specialization](/blog/machine-learning/gpu-kernel-engineering/warp-specialization-producer-consumer-pipelines). One rule keeps it correct: registers feeding an in-flight `wgmma` must not be touched until it completes, so each group needs its own operand registers.

An `mma.sync` kernel gives up more than convenience here. Tri Dao's [FlashAttention-3 write-up](https://tridao.me/blog/2024/flash3/) puts its ceiling on Hopper near two thirds of peak. That would stretch 3,104 µs of expert math to about 4,660 µs, before a single byte is late.

It also changes how to spend your time. At decode, shaving operators off the unpack [is worth real microseconds](/blog/machine-learning/gpu-kernel-engineering/nvfp4-on-a-gpu-with-no-fp4-tensor-cores). At prefill, cutting 28.5 operators to 15 saves 13.5 slots per word, while going from 64 to 128 tokens adds 32 to the budget. **Widen first, then polish.**

## 6. Why not make the tile enormous?

If wide is good, why stop at 256 tokens? The first answer is the instruction: $N$ tops out at 256. The second holds for any tile shape.

While a tile runs through 4,096 steps of depth, its running sums must live somewhere. A tile of $R$ weight rows by $N$ tokens holds $R \times N$ FP32 values. An SM has [256 KB of registers](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) for everything. Spend half on sums and $R \times N$ is capped at 32,768. **The tile has a fixed area, so making it wider makes it shorter.**

![Three tiles of equal area, 512 by 64, 256 by 128 and 128 by 256, with strips showing weight traffic falling as token traffic rises](/imgs/blogs/the-prefill-grouped-nvfp4-gemm-is-compute-bound-6.webp)

Shorter costs you on the other operand. The token rows are BF16, 2 bytes each, and they are reloaded for every strip of weight rows. At full tensor core speed, one SM consumes:

| Tile (weight rows × tokens) | Weights, bytes per clock | Tokens, bytes per clock | Tokens, whole chip |
|---|---|---|---|
| 512 × 64 | 18.0 | 8 | 1.9 TB/s |
| 256 × 128 | 9.0 | 16 | 3.9 TB/s |
| 128 × 256 | 4.5 | 32 | 7.7 TB/s |

The weights column is $1152/N$ and the tokens column is $4096/R$. An even share of HBM is 19.9 bytes per clock per SM. Weights at 64 tokens use 90% of it, the same ridge as before.

The tokens column looks alarming, but those bytes need not come from HBM. A 256-token tile's inputs are $256 \times 4096 \times 2 = 2.1$ MB. If many SMs work on different weight strips of the *same* token tile at the same time, they all read the same 2.1 MB and L2 serves it. That fixes the loop order: finish all weight rows of one token tile before moving to the next.

I can't tell you from arithmetic whether 128 or 256 wins. It depends on what L2 sustains for this access pattern, and that needs a profiler. The winning build did not settle on one width either. Its patch has a separate large-batch kernel, used from 2,049 tokens up, compiled for token widths from 32 to 256 in steps of 32.

## 7. What happened when people tried

### 1. The board stopped at 2.15×

The best entry on the public prefill board, read on 2026-12-31, stood at 2.147×, or 180,434 µs per prefill load against SGLang's 387,403.9 µs. The geometric mean of the floors is 121,862 µs, so SGLang ran at 3.18× the floor and the leader at 1.48×. The median of the 896 listed entries was 1.60×, and 19 beat 2×.

These scores cover the whole layer, so they don't isolate the experts. The score is a geometric mean over three loads, so halving the 753-token load counts as much as halving the 16K load, whose floor is 58 times larger. A kernel tuned only for the compute-bound case leaves a third of the score to the shape that isn't.

### 2. Compression that helped decode hurt prefill

The winning build stored its two BF16 expert layers in a lossless 12.5-bit format. Its notes report 11 to 21% less time at decode, verify and extend shapes, and [16% *more* time on 16K-token chunks](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build), "at the 700 W cap: the decode competes with the MMA".

Fewer bytes help while bytes are the limit. Past the ridge, the unpacking spends issue slots and power the multiply wanted. Power is the resource my model leaves out: 989 TFLOP/s assumes a clock near 1.83 GHz, and a chip at its power limit may not hold it.

### 3. The passes between the multiplies

SGLang's baseline writes the gate/up output to memory, runs SwiGLU as its own kernel, writes again, multiplies again, then normalizes in another kernel. Each route writes 16 KB, 8 KB and 8 KB, and reads it all back, for 64 KB. On the 16K chunk that is $30499 \times 65536 = 2.0$ GB, or 416 µs at full bandwidth, next to 3,104 µs of math. The part inside the standalone kernels has no multiply to hide behind. [Fusing those passes](/blog/machine-learning/gpu-kernel-engineering/fusing-swiglu-post-expert-norm-and-weighted-sum) into the GEMM's epilogue is where it goes away.

## 8. When this applies, and when it doesn't

Count tokens per expert *per tile* first. Then:

| Tokens per expert | What limits you | Spend effort on |
|---|---|---|
| Under about 58 | Reading weights | Streaming, one pass per expert, short unpack |
| 58 to a few hundred | Whatever your tile width makes it | Wider tiles, mixing hot and cold experts |
| Many hundreds | Tensor cores, if tiles are wide | `wgmma` overlap, loop order for L2, fused epilogues |

Don't carry the 58 to other setups. It is the ratio of H200's math rate to its bandwidth, applied to 0.5625 bytes per weight. BF16 weights move it to 206. A GPU with native FP4 tensor cores changes both the math rate and the unpack cost.

> **On the board**
>
> **Moves:** `muse_prefill_layer`, which had its own board and did not count toward the overall kernel ranking. The same experts run in every prefill of the serving track.
>
> **Lever:** token tiles of 128 to 256 instead of 64, weights unpacked in registers behind an asynchronous `wgmma`, all weight strips of a token tile run together, and hot experts mixed with cold ones. On the 753-token load, treat it as a bandwidth problem.
>
> **Rule fence:** NVFP4 weights stay NVFP4 in storage, and dequantizing inside the kernel is fine. Pre-expanding them to BF16 in `prepare()` is not. Activations stay BF16, so FP8 tensor cores are off the table for the experts. Routes to this GPU may fall short of the reference by at most 8% plus 4, so you cannot thin out the work. Everything must replay as a CUDA graph.
