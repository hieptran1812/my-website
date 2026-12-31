---
title: "Warp Specialization on Hopper: Producer and Consumer Pipelines for Kernel Writers"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How producer warps feed consumer warpgroups through mbarrier rings on H200, when ping-pong beats cooperative scheduling, and how much speedup overlap can actually buy on the Muse Spark shapes."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "warp-specialization", "cuda", "hopper", "h200", "wgmma", "tma", "llm-inference", "cutlass"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 13
---

A matrix multiply kernel written the obvious way does two things in turns. It fetches a tile from global memory into shared memory, then every warp runs the math on it, then everyone goes back to fetch the next tile. While bytes are in flight the tensor cores sit idle, and while the tensor cores run nothing new is being requested. On a GPU with 4.8 TB/s of HBM and about 989 dense BF16 TFLOP/s ([NVIDIA H200 specifications](https://www.nvidia.com/en-us/data-center/h200/)), either resource left idle is expensive.

Warp specialization is the fix that the fastest Hopper kernels share. Some warps only move data. Other warps only compute. A small ring of shared-memory buffers, guarded by hardware barriers, passes tiles from the first group to the second.

![Two timelines of four tiles: the serial loop alternates load and math and ends at 8 units, the specialized kernel overlaps them and ends at 5](/imgs/blogs/warp-specialization-producer-consumer-pipelines-1.webp)

The diagram above is the mental model: with a load and a math step of equal length, four tiles take 8 units when the two alternate and 5 when they overlap. Everything in this post is about getting from the top lane pair to the bottom one, and about knowing when the gap is too small to be worth it.

The [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded) used Muse Spark Open on H200 as its target, and its two tracks closed on 2026-11-04 (kernels) and 2026-11-19 (serving). The technique outlived the leaderboard, so this is written as a study of a finished competition. It builds on the [SM90 tour](/blog/machine-learning/gpu-kernel-engineering/hopper-sm90-for-kernel-writers-wgmma-tma-clusters), which covers asynchronous warpgroup MMA (`wgmma`) and the Tensor Memory Accelerator (TMA).

## 1. How much can overlap buy?

Start with the upper bound, because it decides whether the engineering is worth it. Let $L$ be the time to stream one tile's bytes and $C$ the time to do its math. A serial loop costs $L + C$ per tile. A perfectly overlapped one costs $\max(L, C)$. The ratio is

$$S = \frac{L + C}{\max(L, C)} = 1 + \min\left(r, \tfrac{1}{r}\right), \qquad r = \frac{L}{C}$$

So overlap is worth at most 2x from bandwidth and arithmetic alone, and it reaches 2x only when the two are balanced. A kernel that is ten times more load-bound than compute-bound gains about 10%.

For a GEMM with $M$ token rows against a large weight, the weights dominate the bytes. Each weight costs $b$ bytes and takes part in $2M$ floating point operations. H200 delivers $989/4.8 \approx 206$ flops per byte, so

$$r = \frac{206\,b}{2M}$$

BF16 weights have $b = 2$, so $r = 206/M$. NVFP4 weights are 4 bits plus one FP8 scale per 16 values, so $b = 0.5625$ and $r \approx 58/M$. This ignores activation bytes and the cost of dequantizing in registers, which raises $C$ and moves the balance point to smaller $M$.

![Ideal overlap speedup against tokens per tile for BF16 and NVFP4 weights, each peaking at 2x at a different token count](/imgs/blogs/warp-specialization-producer-consumer-pipelines-4.webp)

The curves peak where each format balances. Plug in the challenge's scored token counts:

| Tokens $M$ | BF16 ceiling | NVFP4 ceiling | Load in the challenge |
| --- | --- | --- | --- |
| 1 | 1.005 | 1.017 | decode, 1 request |
| 16 | 1.08 | 1.28 | decode, 16 requests |
| 32 | 1.16 | 1.55 | decode, 32 requests |
| 128 | 1.62 | 1.45 | verify, 16 requests |
| 256 | 1.80 | 1.23 | verify, 32 requests |

The routed experts need one correction. There, the $M$ that matters is **tokens per expert**, not tokens per step. The standalone MoE problem puts 32 of 256 experts on the GPU and draws routings that make this GPU the busiest, at about 2.6 local routes per token on average (the [layer breakdown](/blog/machine-learning/gpu-kernel-engineering/one-layer-on-one-h200-where-the-microseconds-go) derives it). At $M = 256$ that is $2.6 \times 256 / 32 \approx 21$ tokens per expert, so $r \approx 2.8$ and the ceiling is 1.36. At $M = 32$ it is 2.6 tokens per expert and a ceiling of 1.05. Skewed popularity gives the hot experts more, but the typical tile is still thin.

That table is the most useful thing in this post. At one request, a perfect pipeline cannot save even 2% on the dense projections. The lever there is moving fewer bytes, not overlapping them better, which is why the [decode roofline](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops) calls decode bandwidth-bound.

The formula has one blind spot: latency. A serial loop also waits for the first byte of every tile. A pipeline that keeps requests in flight hides that wait, so measured gains can exceed the ceiling on small tiles. We will put a number on it with a model in section 3.

## 2. Splitting the warps

A typical Hopper GEMM kernel runs 384 threads per block, which is 12 warps or three warpgroups of 128. In the plain "every warp does everything" design, all 12 warps issue loads, wait, and compute. In the specialized design, one warpgroup becomes the **producer** and the others become **consumers**.

The split pays twice. The first payment is overlap. The second is registers. An SM has 64K 32-bit registers ([CUDA compute capability 9.0](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)), so an even split gives each of 384 threads about 170. But a producer that only fires bulk copies needs a few dozen, while a consumer holding a large `wgmma` accumulator needs as many as it can get.

PTX has an instruction for moving that budget at run time. `setmaxnreg` raises or lowers a warp's per-thread register limit against a pool shared by the thread block, in steps of 8 from 24 to 256, and every warp of a warpgroup has to execute it together ([PTX ISA, setmaxnreg](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)). It exists only on `sm_90a` and later `a` targets, and the compiler must be told the kernel's thread count so it can budget.

![Register file of 65,536 split evenly across 384 threads versus 40 per producer thread and 232 per consumer thread](/imgs/blogs/warp-specialization-producer-consumer-pipelines-3.webp)

The numbers in the figure are not invented for illustration. CUTLASS's ping-pong GEMM kernel drops the load warpgroup to 40 registers per thread and lifts each of the two math warpgroups to 232 (or 24 and 240 when the accumulator is very large), checked against [the source](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp). The total is $128 \times 40 + 256 \times 232 = 64{,}512$, inside the 65,536 available.

DeepGEMM does the same thing with a leaner producer. In its [FP8 SM90 GEMM](https://github.com/deepseek-ai/DeepGEMM/blob/main/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh), the TMA warpgroup deallocates to 40 registers, a single elected thread issues every copy, and the math warps take 232 or 248. A producer does not need 128 busy threads. It needs one thread that never stops.

## 3. The ring and its two barriers

The producer and consumer share a ring of $k$ buffers, called stages. Each stage has two `mbarrier` objects in shared memory: a **full** barrier and an **empty** barrier.

An `mbarrier` counts two things. One is pending arrivals by threads. The other, added with Hopper, is a transaction count of bytes still in flight from asynchronous copies ([PTX ISA, mbarrier](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)). A phase completes when both reach zero, the counts reset automatically, and the barrier moves to the next phase. That gives us exactly the handshake we need:

- **Full barrier.** Initialized with an arrival count of 1. The producer issues the TMA copies for the stage, then calls `arrive_and_expect_tx(stage_bytes)`. The hardware retires bytes as they land, and the phase flips when the last one does.
- **Empty barrier.** Initialized with one arrival per consumer warp. Each consumer warp arrives once it has finished reading the stage, and the producer waits on this before overwriting it.

Waiting uses the phase **parity** bit. Because a stage is reused every $k$ tiles, the producer and consumer each keep a local phase counter and flip it when the ring wraps.

![Four frames of a three-stage ring: stages move from being filled to full to empty, and the phase bit flips when the ring wraps](/imgs/blogs/warp-specialization-producer-consumer-pipelines-2.webp)

Follow one stage through the frames: filling, then full, then read, then empty, and the producer comes back to it one lap later with the opposite phase.

Here is the skeleton in CUDA. It is **illustrative and not compiled**: the barrier calls mirror the CUTLASS `ClusterTransactionBarrier` interface that DeepGEMM uses, and `tma_copy` and `run_wgmma` stand in for your own.

```cpp
// Illustrative skeleton only. 3 warpgroups: warps 0-7 consume, warps 8-11 produce.
constexpr int kStages = 3, kConsumerWarps = 8;
using Barrier = cutlass::arch::ClusterTransactionBarrier;   // one full[] and empty[] per stage

if (warp_idx < kConsumerWarps) {                 // consumers
  cutlass::arch::warpgroup_reg_alloc<232>();
  uint32_t stage = 0, phase = 0;
  for (int k = 0; k < num_k_tiles; ++k) {
    full[stage]->wait(phase);                    // all bytes of this stage landed
    run_wgmma(smem_a[stage], smem_b[stage], acc);
    warpgroup_wait<0>();                         // MMA has finished reading smem
    if (lane_idx == 0) empty[stage]->arrive();   // one arrival per warp
    if (++stage == kStages) { stage = 0; phase ^= 1; }
  }
} else {                                         // producer warpgroup
  cutlass::arch::warpgroup_reg_dealloc<40>();
  if (warp_idx == kConsumerWarps && elect_one_sync()) {
    uint32_t stage = 0, phase = 0;
    for (int k = 0; k < num_k_tiles; ++k) {
      empty[stage]->wait(phase ^ 1);             // consumers released it last lap
      tma_copy(&desc_a, full[stage], smem_a[stage], k);
      tma_copy(&desc_b, full[stage], smem_b[stage], k);
      full[stage]->arrive_and_expect_tx(kStageBytes);
      if (++stage == kStages) { stage = 0; phase ^= 1; }
    }
  }
}
```

Two details are easy to get wrong. The initial `phase ^ 1` makes the producer's first wait on each empty barrier pass immediately, because no phase has completed yet. And the barriers must be initialized and fenced for the async proxy before any TMA can see them, which DeepGEMM does with `fence_barrier_init()` followed by a thread-block sync.

### How many stages?

Shared memory sets the limit. A thread block can opt into 227 KB. A BF16 tile of $128 \times 128$ for both A and B is $2 \times 128 \times 128 \times 2 = 64$ KB, so three stages take 192 KB and a fourth does not fit. The same tile in FP8 is 32 KB, which leaves room for seven.

The hardware needs enough stages to keep bytes in flight. One H200 SM's share of HBM is $4.8\,\text{TB/s} / 132 \approx 36$ GB/s, so a 64 KB stage takes about 1.8 µs to stream. If global latency were 1 µs (an assumed round number, not a measurement), about 36 KB must be outstanding just to keep the link busy.

To see how stage count interacts with latency, here is a toy model. It is not a GPU simulator. The producer issues one copy per tile, each lands `latency` after its transfer finishes, and a stage is reusable once the consumer is done. Times are in units of one math step.

```python
def simulate(tiles, stages, load, compute, latency):
    link_free = 0.0
    full_at = [0.0] * tiles      # when tile i's "full" barrier flips
    freed_at = [0.0] * tiles     # when its stage is released ("empty")
    math_free = 0.0
    for i in range(tiles):
        empty = freed_at[i - stages] if i >= stages else 0.0
        start = max(link_free, empty)
        link_free = start + load
        full_at[i] = link_free + latency
        math_free = max(math_free, full_at[i]) + compute
        freed_at[i] = math_free
    return math_free

def serial(tiles, load, compute, latency):
    return tiles * (latency + load + compute)

for name, load, compute, lat in [("balanced", 1.0, 1.0, 1.0),
                                 ("load-bound", 3.2, 1.0, 1.0)]:
    s = serial(64, load, compute, lat)
    print(f"{name}: serial {s:.0f}")
    for st in (1, 2, 3, 4):
        t = simulate(64, st, load, compute, lat)
        print(f"  {st} stage(s): {t:6.1f}  speedup {s / t:.2f}x")
```

Run with `python3 -I`, it prints:

```
balanced: serial 192
  1 stage(s):  192.0  speedup 1.00x
  2 stage(s):   97.0  speedup 1.98x
  3 stage(s):   66.0  speedup 2.91x
  4 stage(s):   66.0  speedup 2.91x
load-bound: serial 333
  1 stage(s):  332.8  speedup 1.00x
  2 stage(s):  206.8  speedup 1.61x
  3 stage(s):  206.8  speedup 1.61x
  4 stage(s):  206.8  speedup 1.61x
```

One stage is just the serial loop with extra steps. The balanced case needs three, because a stage is occupied for latency plus transfer plus math (3 units) while a new tile is wanted every unit. The load-bound case saturates at two. The rule that falls out is $k \geq \lceil (\text{latency} + L + C) / \max(L, C) \rceil$. Past that, extra stages only eat shared memory you could have spent on a larger tile.

Note also that the balanced speedup of 2.91x beats the 2x ceiling from section 1. The serial baseline paid latency on every tile and the pipeline did not.

## 4. Two consumer warpgroups: cooperative or ping-pong

With two consumer warpgroups on one SM, the tensor cores are shared. The question is what each warpgroup works on. CUTLASS ships both answers, described in its [efficient GEMM notes](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md).

- **Cooperative.** Both warpgroups work on the same output tile, each taking half of it along M. Register pressure per warpgroup halves, so the tile can be larger.
- **Ping-pong.** Each warpgroup owns a different output tile. An ordered sequence barrier serializes their math, so one warpgroup runs its epilogue while the other runs MMA.

The difference is what happens during the epilogue (bias, activation, norm, conversion, store). In the cooperative design both warpgroups enter the epilogue together and the tensor cores wait. In ping-pong, the epilogue hides under the partner's math.

![Cooperative scheduling leaves the math lane idle during each epilogue, ping-pong keeps it continuously busy](/imgs/blogs/warp-specialization-producer-consumer-pipelines-5.webp)

With math $C = 1$ and an epilogue $E = 0.6$ for one warpgroup, cooperative costs $C + E/2$ per tile and ping-pong settles at $\max(C, (C+E)/2)$. In a toy run of the same rule over 64 tiles:

```
epilogue 0.2: cooperative   70.4  ping-pong   64.2  ratio 1.10
epilogue 0.6: cooperative   83.2  ping-pong   64.6  ratio 1.29
epilogue 2.0: cooperative  128.0  ping-pong   97.0  ratio 1.32
```

The model assumes the epilogue splits perfectly between two warpgroups in the cooperative case, which is generous. A store-bound epilogue would not split at all.

| Situation | Pick | Why |
| --- | --- | --- |
| Heavy epilogue (norm, SwiGLU, quantize) | ping-pong | hides the epilogue under the partner's math |
| Trivial epilogue, large tiles wanted | cooperative | half the accumulator per warpgroup |
| Very few output tiles (small M) | cooperative or single consumer | ping-pong has nothing to alternate with |

The last row matters at decode. With one token there is one M tile, and a second warpgroup waiting for "its" tile has none. Kernels for thin outputs often swap the roles of the operands (weights in the MMA's M slot, tokens in N) so that tiles stay full. The [winning build's MoE kernel](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) did exactly this.

## 5. The pattern in shipped kernels

### FlashAttention-3

[FlashAttention-3](https://arxiv.org/abs/2407.08608) (Shah et al., July 2024) is the paper that made the pattern famous. It combines a producer warpgroup using TMA with consumer warpgroups on `wgmma`, and adds a second kind of overlap inside the consumer: two warpgroups ping-pong so that one runs softmax while the other runs its matmuls. On H100 the authors report 1.5 to 2.0x over FlashAttention-2, up to 740 TFLOP/s in FP16, from a starting point of 35% utilization.

Their ablation is the most honest number to carry around, because it separates the two ideas.

![FlashAttention-3 ablation bars: 570 and 582 TFLOPs with one idea each, 661 with both](/imgs/blogs/warp-specialization-producer-consumer-pipelines-6.webp)

At FP16 and sequence length 8448 (their Table 2), the full kernel reached 661 TFLOP/s. Removing GEMM-softmax pipelining while keeping warp specialization gave 582, and keeping the pipelining without specialization gave 570. The combination is worth 13 to 16% over either alone, which is a real gain and much smaller than the headline speedup over the previous generation.

### DeepGEMM

[DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) is the cleanest code to read for the ring itself. Its SM90 FP8 kernel has `kNumStages` full and empty barriers, one TMA thread that waits on `empty[stage]` with `phase ^ 1`, and math warpgroups that wait on `full[stage]`. The kernel is persistent: each thread block keeps asking a scheduler for the next output block instead of being launched once per block.

### Marlin, and Marlin moved to Hopper

[Marlin](https://arxiv.org/abs/2408.11743), the mixed-precision kernel SGLang used for the baseline's NVFP4 experts, was designed for Ampere. It overlaps with `cp.async` double buffering and computes with `mma.sync`, and the paper describes no producer and consumer roles. That is already a pipeline. What it lacks is the role split.

The winning serving build rewrote that path for Hopper. As described in [its teardown](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build), one persistent kernel with 384 threads gives warp 8 the producer role (`cp.async.bulk` into a 2 to 4 stage mbarrier ring), warps 0 to 7 the math at 216 registers each, and warps 9 to 11 an epilogue lane at 72 registers that applies SwiGLU. That is a third role. It exists because the epilogue was heavy enough to deserve its own warps.

## 6. When not to reach for it

Specialization has a price: barrier initialization, fencing, register reallocation, a persistent scheduler, and bugs that show up as hangs rather than wrong numbers. Skip it in these cases.

**Thin tiles dominated by weight bytes.** At $M = 1$, $r$ is 206 for BF16. No schedule beats the bytes. Spend the effort on fusion or lossless compression.

**Tiny kernels.** A kernel with only a handful of tiles spends its life filling and draining the ring. The steady state where stages overlap is what pays for the machinery, and a few tiles barely reach it.

**When a compiler can do it.** Triton and TileLang can pipeline many kernels for you, with different amounts of control over which warps play which role. The [three-way comparison](/blog/machine-learning/gpu-kernel-engineering/triton-tilelang-cuda-on-hopper-when-each-wins) covers what each exposes, and the [CuTe DSL GEMM](/blog/machine-learning/gpu-kernel-engineering/cute-dsl-a-hopper-gemm-in-python) shows the same pipeline objects from Python. The layout algebra that decides what each TMA copy puts where is in [CuTe layouts](/blog/machine-learning/gpu-kernel-engineering/cute-layouts-the-mental-model).

And whatever you build, confirm it in a profile. A ring that is correct but starved looks identical to a fast one in the source. The stall reasons and achieved HBM throughput in [an Nsight Compute profile](/blog/machine-learning/gpu-kernel-engineering/reading-an-nsight-compute-profile) tell you which side is waiting.

## On the board

**Problems it moved:** `muse_moe_w4a16` most directly, then the dense projections at verify shapes and the fused layer problems that contain them.

**Lever:** overlap, bounded by $1 + \min(r, 1/r)$ plus whatever latency you were paying serially. By the table above, the verify loads (M of 128 and 256) have the most room on the BF16 projections. For the experts, where tokens per expert set the ratio, only the largest verify block gets near 1.36. Decode at one request has almost none.

**Rule fence:** the challenge allowed any kernel structure that could be captured as a CUDA graph. Persistent kernels and TMA fit that. Host synchronization, value-dependent allocation and value-dependent host control flow did not, so the work list for a persistent scheduler had to be built on the device. Weight precision stayed fixed (NVFP4 stays NVFP4, BF16 stays BF16 or losslessly smaller), so a pipeline could never buy speed by streaming a lower-precision copy.
