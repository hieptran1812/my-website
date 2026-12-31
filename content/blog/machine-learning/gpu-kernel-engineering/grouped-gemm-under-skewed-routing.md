---
title: "Grouped GEMM under Skewed Routing: Cut by Cost, Not by Expert"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "Two experts take about 40% of the busiest GPU's tokens, yet SGLang's Marlin kernel keeps every SM busy anyway. This post measures the skew the Open Kernel Challenge judge generates, shows how three natural schedules break under it, and builds the persistent, graph-safe tile scheduler that does not."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "grouped-gemm", "mixture-of-experts", "load-balancing", "marlin", "nvfp4", "h200", "cuda", "sglang", "cuda-graphs"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: false
readTime: 13
---

Picture a supermarket with 132 cashiers. Twenty-four shoppers arrive together. One has 97 items, two have a single item each. If you give every shopper the same number of cashiers, most cashiers go home early and the big cart holds up the shop. If you assign cashiers by item count, the single-item shoppers wait instead, because every shopper also has a long form to fill in, whatever is in the cart.

That is the routed-expert step of Muse Spark Open on one H200. Cashiers are streaming multiprocessors (SMs), shoppers are experts, items are tokens, and the form is the expert's weights: 28.3 MB to read whether one token needs it or a hundred do.

![Tokens per expert across eight GPUs for one 256-token step, with the busiest GPU's row at 401 routes against an average of 256](/imgs/blogs/grouped-gemm-under-skewed-routing-1.webp)

The figure above is the mental model. Skew hurts twice: once **across** GPUs, where the crowded row sets the pace for all eight, and once **inside** the crowded GPU, where a few hot experts can set the pace for all 132 SMs. `muse_moe_w4a16`, the biggest block of the [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded), fixed the first and left the second to you. The challenge closed in November, so we can now compare SGLang's baseline with the kernel that replaced it.

A **grouped GEMM** is one launch that runs many matrix multiplies of different sizes. The basics, and a full Triton version, are in [the grouped GEMM post](/blog/machine-learning/model-serving/grouped-gemm-moe-kernel). Here we care about one question: who does which piece?

## 1. The busiest-GPU rule

Under 8-way expert parallelism each GPU owns 32 of the 256 experts, and a step ends when the slowest GPU ends. The task file says so directly: "A step waits for the busiest GPU, so each routing makes this GPU the busiest."

The generator in `reference.py` implements that in three moves:

1. Every token draws uniform scores for all 256 experts, plus a shared per-expert popularity: 0.03 times a Student-t variable with 2 degrees of freedom. That distribution has heavy tails, so a few experts become popular with everyone.
2. Each token keeps its top 8.
3. Expert ids are rotated by a multiple of 32, so the GPU with the most (token, expert) pairs becomes ours.

You cannot balance across GPUs in this problem. In production you can, by keeping spare copies of experts on other ranks. The winning serving build did that, and [its teardown](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) covers it. The [load-imbalance post](/blog/machine-learning/inference-engineering/moe-inference-routing-expert-parallel-and-the-load-imbalance-problem) covers the general theory.

What does the crowded GPU see? We can answer exactly, because the recipe is public and needs no GPU. The script in section 3 replays it 2,000 times per load on a CPU:

| Load | Tokens | Local pairs | Experts touched | Hottest expert | Top-2 share |
| --- | --- | --- | --- | --- | --- |
| decode 1 | 1 | 2.6 | 2.6 | 1.0 | 83% |
| verify 1 | 8 | 13.6 | 8.4 | 4.0 | 46% |
| decode 16 | 16 | 25.8 | 11.9 | 7.5 | 43% |
| decode 32 | 32 | 49.9 | 15.9 | 15.0 | 42% |
| verify 16 | 128 | 193.3 | 22.6 | 58.0 | 41% |
| verify 32 | 256 | 387.7 | 24.7 | 118.1 | 41% |

These are means. The judge draws on CUDA with its own seeds, so its exact routings differ, but there is a cross-check. The published floor counts 0.75 of the mean experts touched, and [inverting the floors](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops) gives 1.9, 6.3, 8.9, 12.0, 17.1 and 18.3. Three quarters of the column above is 1.9, 6.3, 8.9, 11.9, 17.0 and 18.5.

So "two experts take most tokens" is only a mild exaggeration. From 16 tokens up, two experts out of 12 to 25 take about 40% of the tokens.

## 2. What one expert costs

Before sharing work we need its price. Each expert has two costs:

- **Reading.** ${3 \times 4096^2}$ weights at 0.5625 bytes each is 28.3 MB, or 5.90 µs at 4.8 TB/s. It does not depend on the token count.
- **Math.** ${2 \times 3 \times 4096^2}$ FLOPs per token at 989 TFLOP/s is 0.102 µs per token.

A good kernel overlaps them, so for $t$ tokens the price is

$$c(t) = \max(5.90,\; 0.102\,t)\ \text{µs of the whole chip},$$

and the two sides meet at 58 tokens.

![Tokens per touched expert on the busiest GPU, sorted: one bar of 24 rises above the 58-token line](/imgs/blogs/grouped-gemm-under-skewed-routing-2.webp)

The sorted bars are the crowded row from the first figure. Twenty-three of its 24 experts sit under the line. An expert with 52 tokens and an expert with 1 token cost **the same**. Token skew looks dramatic, but cost skew is small: the hottest expert costs ${0.102 \times 97 = 9.9}$ µs against 5.9, a factor of 1.7, not 97.

This is why the intuitive fix is the worst one. "Give hot experts more SMs" balances items in the cart, while nearly all the time goes on the form.

### Padding is free, until it is not

Compiled kernels want fixed shapes, so tokens are packed into tiles of a set height. SGLang's Marlin path picks one height per launch from 8, 16, 32, 48 or 64, and pads the rest with empty rows ([how the lists are built](/blog/machine-learning/gpu-kernel-engineering/moe-routing-kernels-sigmoid-topk-sort-and-align) is the previous step).

![Fifteen 8-row tiles from a 16-token step with 23 rows filled and 97 empty](/imgs/blogs/grouped-gemm-under-skewed-routing-3.webp)

This draw fills 23 of 120 rows, and it looks terrible. But an empty row costs only math, and math is not the limit here. An 8-row tile needs 0.8 µs of arithmetic behind a 5.9 µs read. Even a 48-row tile needs 4.9. Only at 64 rows does padded math, at 6.5 µs, outgrow the read, and SGLang uses that height for the 256-token load.

## 3. Four ways to share the chip

Take four experts with 118, 30, 9 and 1 tokens, and 12 SMs.

![Three schedules for four experts on 12 SMs, finishing at 48.0, 70.8 and 29.7 microseconds](/imgs/blogs/grouped-gemm-under-skewed-routing-5.webp)

**Equal SMs per expert.** Three each. The hot expert needs ${12.0 \times 12 / 3 = 48.0}$ µs, and nine SMs idle for half of that.

**SMs by token count.** Seven, three, one and one. The single-token expert now has one SM to read 28 MB: ${5.90 \times 12 / 1 = 70.8}$ µs.

**SMs by cost.** Add the prices, ${12.0 + 3 \times 5.90 = 29.7}$, and cut that line into 12 equal pieces. Some SMs finish one expert and start another. Everyone ends at 29.7 µs.

The same comparison at full size, over the judge's distribution, is a short script. It uses the pricing formula and nothing else, so it is a model, not a benchmark:

```python
import torch
from math import ceil

SMS, MATH = 132, 2 * 3 * 4096**2 / 989e12 * 1e6     # us per token per expert, whole chip
READ = 3 * 4096**2 * 0.5625 / 4.8e12 * 1e6          # us to stream one expert, whole chip

def local_loads(M, g, dist="normal"):
    """Tokens per local expert, sorted, on the busiest of 8 GPUs (judge's recipe)."""
    s = torch.rand((M, 256), generator=g)
    if dist == "normal":
        z = torch.randn(256, generator=g)
        u = torch.rand(256, generator=g).clamp(min=1e-12)
        s = s + 0.03 * z / (-u.log()).sqrt()        # Student-t, 2 degrees of freedom
    else:
        s = s + torch.rand(256, generator=g).pow(6) * 4
    c = torch.bincount(s.topk(8, -1).indices.flatten(), minlength=256).view(8, 32)
    return sorted((x for x in c[c.sum(1).argmax()].tolist() if x), reverse=True)

def block_size(M):                                  # SGLang's rule for 32 local experts
    return next((b for b in (8, 16, 32, 48, 64) if M * 8 / 32 / b < 0.9), 64)

def cost(t):                                        # one read, overlapped with the math
    return max(READ, MATH * t)

def schedules(L, b):
    n, tot = len(L), sum(L)
    group = max(cost(t) for t in L) * SMS / (SMS // n)       # equal SM group per expert
    sms = [1 + (SMS - n) * t // tot for t in L]              # one each, rest by token count
    share = max(cost(t) * SMS / k for t, k in zip(L, sms))
    steps = n * max(cost(t) for t in L)                      # equal steps, unequal widths
    tiles = sum(ceil(t / b) for t in L) * cost(b)            # equal steps, padded tiles
    return group, share, steps, tiles, sum(map(cost, L))     # last: cut by cost

g = torch.Generator().manual_seed(0)
print("load          pairs experts  top1  top2% blocks |  group  share  steps  tiles   cost")
for M, d in [(1, "normal"), (8, "normal"), (16, "normal"), (32, "normal"),
             (128, "normal"), (256, "normal"), (128, "skewed")]:
    b, rows = block_size(M), []
    for _ in range(2000):
        L = local_loads(M, g, d)
        rows.append([sum(L), len(L), L[0], 100 * sum(L[:2]) / sum(L),
                     sum(ceil(t / b) for t in L), *schedules(L, b)])
    m = torch.tensor(rows).mean(0).tolist()
    print(f"{M:3d} {d:6s} {b:2d} {m[0]:6.1f} {m[1]:6.1f} {m[2]:6.1f} {m[3]:5.0f} {m[4]:6.1f}  |"
          + "".join(f"{v:7.1f}" for v in m[5:]))
```

Real output from `python3 -I` (the number after each load is its tile height; columns after the bar are µs per call):

```console
load          pairs experts  top1  top2% blocks |  group  share  steps  tiles   cost
  1 normal  8    2.6    2.6    1.0    83    2.6  |   15.1   15.1   15.1   15.1   15.1
  8 normal  8   13.6    8.4    4.0    46    8.4  |   50.8   81.0   49.5   49.5   49.5
 16 normal  8   25.8   11.9    7.5    43   12.2  |   72.3  150.4   70.2   72.1   70.2
 32 normal 16   49.9   15.9   15.0    42   16.2  |  100.0  277.4   93.6   95.7   93.6
128 normal 48  193.3   22.6   58.0    41   23.3  |  177.6  770.9  163.7  137.5  134.9
256 normal 64  387.7   24.7  118.1    41   26.1  |  323.1  777.4  295.6  170.0  152.5
128 skewed 48  302.7    3.8  119.8    75    8.3  |   46.8  193.7   46.6   49.1   34.8
```

![Model time at verify 32 for five schedules: 323, 777, 296, 170 and 152.5 microseconds](/imgs/blogs/grouped-gemm-under-skewed-routing-7.webp)

One assumption matters. The model caps each SM at 1/132 of the memory bandwidth. A real SM can pull more when its neighbours go idle, so the losses on read-bound loads are upper estimates. The losses on math-bound tiles are not, since an idle SM cannot lend its tensor cores.

Read the last three columns closely, because the ranking is not the one I expected:

- **`tiles`**, padded tiles cut into equal steps, is Marlin's schedule. It sits within 3% of the ideal cut on five loads and 11% behind on verify 32.
- **`steps`** is the tempting upgrade: size each tile to its expert, remove the padding, keep the equal cut. At verify 32 it is **1.9 times worse than the ideal and 1.7 times worse than Marlin**. Steps stopped costing the same, and nobody told the scheduler.
- **`cost`** fixes that by weighing each step.

> Equal pieces are only fair when every piece costs the same. Padding was what made Marlin's pieces equal.

## 4. How Marlin already solves it

It is easy to assume the baseline ignores skew. It does not. In the [source at `a55ab7d5`](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/jit/csrc/gemm/marlin_moe/marlin_template.h), the originally announced base, every block of the launch computes one number:

$$\text{iters} = \left\lceil \frac{k_{\text{tiles}} \times n_{\text{tiles}} \times \text{valid tiles}}{\text{SMs}} \right\rceil$$

Then block $i$ takes steps $i \cdot \text{iters}$ up to $(i+1) \cdot \text{iters}$ along one long line that runs down K, across N, then on to the next expert tile. The source comment calls each piece a **stripe**.

![Three expert tiles laid end to end and cut every 388 steps, so SM 5 and SM 10 each cross from one expert into the next](/imgs/blogs/grouped-gemm-under-skewed-routing-4.webp)

For our draw, 24 experts become 25 tiles of 64 rows. The gate/up pass has 2,048 steps per tile, so each of the 132 SMs takes $\lceil 51200 / 132 \rceil = 388$. A tile spans 5.3 SMs, and hot or cold makes no difference. Rounding up costs little: at a single tile, 16 steps where 15.5 would do, about 3%.

Stripes have a price. When one ends in the middle of K, several SMs hold partial sums for the same output columns and must add them in turn, which Marlin does through a lock in global memory. The [Marlin anatomy post](/blog/machine-learning/gpu-kernel-engineering/marlin-w4a16-anatomy) follows that chain.

So where does skew still bite? In the 65th token.

![Whole-chip time per expert against its tokens: a staircase for padded 64-row tiles, a flat line then a slope for one exact read](/imgs/blogs/grouped-gemm-under-skewed-routing-6.webp)

An expert with 97 tokens needs two 64-row tiles. Each tile streams and unpacks the full weights, so the expert pays ${2 \times 6.51 = 13.0}$ µs instead of 9.9. The two tiles run on neighbouring SMs at about the same time, so the L2 cache may absorb part of the second read. I would not bank on it. Check the L2 hit rate in [an Nsight profile](/blog/machine-learning/gpu-kernel-engineering/reading-an-nsight-compute-profile). A tile tall enough for all 97 tokens makes the question disappear.

That second read is rarer than it feels. The mean is 26.1 tiles for 24.7 experts at verify 32, so 6% more reads.

## 5. A scheduler that knows prices

To use exact tile heights we need a cut by cost, and it must run on the GPU. The judge replays `kernel_fn` as a [CUDA graph](/blog/machine-learning/inference-engineering/cuda-graphs-and-torch-compile-for-the-decode-loop), which freezes the number of blocks at capture. Routing changes on every call. So the launch cannot be "one block per tile".

The answer is a **persistent kernel**: always launch 132 blocks, one per SM, and let each block work out its own share from counts already in GPU memory. Prices come out neatly in whole numbers. Measured in tokens, a step costs $\max(58, t)$.

```cpp
// Illustrative. Which steps of the gate/up pass belong to this SM?
constexpr int SMS = 132, STEPS = 2048;   // w13 tile-steps per expert: 32 N x 64 K

// Weight reads set the cost up to 58 tokens; tensor math sets it beyond.
__device__ inline int64_t unit(int tokens) { return tokens ? std::max(58, tokens) : 0; }

struct Run { int expert, first, count; };

// Every SM calls this with the same counts, so all agree with no message sent.
__device__ int my_runs(int sm, const int* tokens, int n, Run* out) {
  int64_t total = 0;
  for (int e = 0; e < n; e++) total += unit(tokens[e]) * STEPS;
  const int64_t lo = total * sm / SMS, hi = total * (sm + 1) / SMS;
  int64_t base = 0;
  int runs = 0;
  for (int e = 0; e < n; e++) {
    const int64_t u = unit(tokens[e]);
    if (u == 0) continue;                // untouched expert: never read
    // Own a step when its starting cost lies in [lo, hi).
    auto step = [&](int64_t c) {
      return (int)std::clamp<int64_t>((c - base + u - 1) / u, 0, STEPS);
    };
    const int a = lo <= base ? 0 : step(lo), b = hi <= base ? 0 : step(hi);
    if (b > a) out[runs++] = {e, a, b - a};
    base += u * STEPS;
  }
  return runs;
}
```

I compiled this function for the CPU with `clang++` and called it for all 132 SMs on the crowded row from the first figure. The test driver, not shown, prints:

```console
each step owned once: yes
runs: 154, at most 2 per SM
busiest SM over average, cut by cost:  1.001
busiest SM over average, equal steps: 1.630
```

Three details carry the design.

**Integers, not floats.** Every SM must compute the same boundaries. A rounding difference between two SMs would run a step twice or never. The totals pass ${2^{31}}$ once multiplied by the SM index, so use 64 bits.

**Whole steps only.** A step belongs to whoever owns its first unit of cost. The error is at most one step per SM, here 0.1%.

**At most 32 additions.** With 32 local experts, each SM can scan the whole list itself. No separate planning kernel is needed, which matters at one token, where a whole call's floor is 11.4 µs.

## 6. Cut ahead, or take a ticket?

There is a second family. Instead of computing its share up front, each SM takes the next piece from a shared counter when it is free, like a ticket machine at the deli.

| | Cut ahead by cost | Shared counter |
| --- | --- | --- |
| Needs a price model | Yes, and a wrong one costs you | No |
| Handles surprises (cache misses, slow SMs) | No | Yes |
| Extra traffic | None | One global atomic per piece |
| Tail | One step | Up to one piece |
| State between graph replays | None | A counter to reset |

The tail decides how fine the pieces must be. If SMs take pieces in any order, the last to finish is at most one piece behind the average. Take a piece of 128 weight rows by the full 4,096-wide K: ${128 \times 4096 \times 0.5625 = 295}$ KB, or 8.1 µs at one SM's share of the bandwidth, 36.4 GB/s. Against a 93.6 µs call that is up to 9%. Against decode 1's 15.1 µs it is more than half.

Two standard repairs shrink it: hand out **big pieces first**, so the tail is made of small ones, and **split the last few tiles finer**.

## Case studies from the board

### 1. The kernel that went upstream

SGLang now ships a dedicated kernel for this block, [`moe_w4a16.cuh`](https://github.com/sgl-project/sglang/blob/90d13ce5d801/python/sglang/kernels/jit/csrc/muse_spark/moe_w4a16.cuh), merged on 2026-12-03 and credited in its header to a competitor's Apache-licensed entry. It launches one block per SM and chose the ticket machine. Reading the source:

- Each piece is a band of 32 to 128 weight rows times one expert's token tile. A producer warp takes pieces with a global atomic add.
- Experts are ranked by token count, largest first, inside the kernel. In larger batches it alternates heavy and light, keeping the five lightest for the end.
- The final few tiles of the down pass are also split along K, so the tail breaks into smaller pieces.
- The counters live in two banks. Each launch uses one and zeroes the other, then the last block flips a parity bit. That solves the reset problem without another kernel.

All the ideas from section 6 are there. The counter also does a second job: it hands out the gate/up pass before the down pass inside one launch, which is what allows [the fused norm and weighted sum](/blog/machine-learning/gpu-kernel-engineering/fusing-swiglu-post-expert-norm-and-weighted-sum).

### 2. The gap that scheduling does not explain

SGLang's 13,448.5 µs per step is a geometric mean over loads of 60 calls, so 224.1 µs per call. The same mean over our `tiles` column is 70.3 µs, and over `cost` it is 68.2. Perfect scheduling is worth about **3%** on this problem.

That number is the useful one. The public board's best entry reached [2.84×](https://openkernelchallenge.dev/problems/muse_moe_w4a16) (as of 2026-12-31). Nearly all of it had to come from elsewhere: a faster unpack, fuller use of the memory bus, two GEMMs and an epilogue sharing one launch. Scheduling is the part you must not lose while chasing those. The naive `steps` cut averages 15% behind the ideal, and one SM group per expert 21%.

### 3. The skewed test nobody was timed on

One of the five correctness cases is `bs 128, dist skewed`. Its popularity term is far stronger. In our replay it leaves 3.8 local experts holding 302.7 pairs, with 75% in the top two and 119.8 tokens on the hottest.

Here 48-row tiles make each expert's weights stream 2.2 times on average, and Marlin's schedule falls 41% behind the cost cut (49.1 against 34.8 µs). None of that was scored. Yet it is the case most likely to break your code: tile counts per expert, buffers sized for "typical" loads and counter widths all get their hardest test here. The final review was also set to rerun top entries on nearby shapes.

## When to reach for a cost-aware scheduler, and when not to

Reach for it when:

- **Your tiles have different heights.** This is the trigger. The moment two pieces cost different amounts, an equal cut is wrong.
- **The hottest group is past the point where math beats reading**, 58 tokens here.
- **You run two dependent passes in one launch.** Then use the counter, because it also tracks what is ready.

Skip it when:

- **All tiles share one padded height.** Equal stripes are already within a few percent.
- **Every group is read-bound.** Cut the weight bytes evenly and ignore the tokens.
- **Every group is far past the crossover.** At [prefill sizes](/blog/machine-learning/gpu-kernel-engineering/the-prefill-grouped-nvfp4-gemm-is-compute-bound) cost is proportional to tokens, so the simple token cut that failed here becomes the right one.

> **On the board**
>
> **Problem / track:** `muse_moe_w4a16`, 60 calls per decode step, and the expert block inside `muse_decode_layer`.
>
> **Lever:** keep all 132 SMs level under a routing where two experts take about 40% of the tokens. In our model the lever is worth about 3% over Marlin's stripes on average and 11% at verify 32. Losing it costs up to 1.9 times at verify 32. Price a step at $\max(58, t)$ tokens, cut by price or claim from a counter, and read each expert once.
>
> **Rule fence:** the launch replays as a CUDA graph, so no host sync, no grid size that depends on routing, and no `.item()` on expert counts. Every call gets fresh routing, so nothing derived from it may be cached. Counters must be reset inside the timed graph. Every local route must be computed: dropping a cold expert's single token can break the per-row bound of 5 times 1.5%. Replicating experts across GPUs belonged to the serving track.
