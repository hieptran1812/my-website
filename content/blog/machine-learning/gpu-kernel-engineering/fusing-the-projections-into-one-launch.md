---
title: "Fusing the Projections into One Launch: What Actually Merges, and What It Buys"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "Muse Spark Open runs five dense projections per layer, but only one pair can truly share a GPU launch. Work out which, stack the pooler and FP32 router into one BF16 bank, balance it across 132 SMs, and price the win honestly."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "kernel-fusion", "gemm", "cuda", "muse-spark-open", "h200", "load-balancing", "llm-inference"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 14
---

"Put all the projections in one kernel" sounds like free speed. Muse Spark Open has five dense matrix multiplies per decoder layer: `qkv_gate`, `o`, `pooler`, `unpooler` and the router. The [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded) even scored them together, as one problem called `muse_bf16_proj`. Five launches look like four too many.

Then you try to write it, and the plan falls apart on the first line. `o` multiplies the output of attention, and attention needs the output of `qkv_gate`. The unpooler needs the experts, and the experts need the router. You can run errands in one trip only if no errand depends on the result of another. Collecting a parcel and buying milk share a trip. Posting a letter and answering the reply do not.

![Layer strip of floor times in microseconds: qkv_gate, attention, o, pooler, experts and unpooler run end to end, and only the router overlaps the pooler](/imgs/blogs/fusing-the-projections-into-one-launch-1.webp)

The diagram above is the mental model. Follow the lower lane: the router is the only projection that sits under another one. Exactly one pair in the layer reads the same input and waits for nothing from its partner. This post finds that pair, fuses it properly (including the router's FP32 requirement), and then does the part that fusion posts tend to skip: it prices the result.

## Three things people mean by "fuse"

The word covers three optimizations with three payoffs.

| Kind | What merges | What it saves | Where it applies here |
|---|---|---|---|
| Grouped launch | Independent jobs share one grid | A launch, idle SMs at the tail | pooler + router |
| Epilogue fusion | A job finishes its successor's work on data still in registers | A round trip through memory, a launch | router's hi + lo add, output rounding |
| Phase fusion | Dependent jobs share one grid, with a barrier inside | A launch, but not the wait | `o` + norm boundary + pooler |

None of them reduces the weight bytes, and that matters because of what dense projections are made of. At one token, `qkv_gate` reads 2,304 × 8,192 BF16 weights, or 37.7 MB, to produce a single output row. At the [H200's 4.8 TB/s](https://www.nvidia.com/en-us/data-center/h200/) that takes 7.9 µs, no matter how few launches surround it.

![Five weight matrices drawn to scale by bytes, with the 16 KB input row of one token as a thin sliver feeding the pooler and router](/imgs/blogs/fusing-the-projections-into-one-launch-2.webp)

You will hear that fusion lets you "read the weights once". Look at the rectangles: they are five different matrices. No weight is shared between two projections, so there is no second read to remove. "Once" is worth insisting on in only two places:

- **Across tokens.** All $m$ rows of a step must go through the kernel against a single streaming pass over $W$. Splitting a batch into chunks that each reload $W$ multiplies the largest cost in the problem.
- **Across the input.** The pooler and router both read the same $x$, and a fused kernel reads it once. One row is 8,192 BF16 values, 16 KB.

At $m = 256$ that saving is 4.2 MB, or 0.87 µs. At $m = 1$ it is 16 KB, which takes 3 nanoseconds.

## Which pairs survive the dependency check

Here is the layer as the challenge's task file wrote it, reduced to the projections:

```python
q, k, v, g = split(x @ qkv_gate.T)
a = (rmsnorm(attention(q)) * sigmoid(g)) @ o.T     # then an all-reduce
h = rmsnorm(residual(s, a)) * (1 + w)
experts = top8(sigmoid(0.177 * h @ router.T) + bias)
y = local_experts(rmsnorm(h @ pooler.T) * (1 + w)) # then an all-reduce
f = y @ unpooler.T                                 # all-gather after, for T <= 8
```

Walk the pairs. `qkv_gate` to `o` is separated by attention. `o` to `pooler` is separated by a norm that needs the whole row, and on the real 8-GPU system also by an all-reduce: no single GPU has the complete `a` until the other seven have contributed. `pooler` to `unpooler` is separated by the experts. That leaves `h @ router.T` and `h @ pooler.T`, which share an operand, have no edge between them, and have no communication anywhere near them.

The last property is easy to miss. The challenge's kernel problems replaced every collective with the identity, so a kernel that fused `o` straight into the norm looked fine on `muse_decode_layer`. In the serving track, that same fusion had to contain the all-reduce or be thrown away. The pooler and router pair works in both worlds, because both weights are replicated on every GPU.

SGLang's baseline already knew these two were independent. It ran the router and its top-8 selection on a side CUDA stream, overlapping the pooler on the main one. So the honest comparison is against two concurrent launches with a stream join, and not against two launches back to back.

### What this means on the projections board

`muse_bf16_proj` called `kernel_fn` with **one layer at a time**. Every shape named a single weight through `config["layer"]`, and was captured and replayed as its own CUDA graph. You could not put the pooler and router into one launch there, because they never appeared in the same call.

What you could fuse on that board was the inside of the router. Above 8 tokens the baseline ran it like this:

```python
acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
```

That is two GEMMs and an add: two passes over $x$, and a write, read and rewrite of the accumulator, for a shape whose floor at 16 tokens is 1.8 µs. Cross-projection fusion belonged to `muse_decode_layer` and serving.

## Stacking the pooler and the router into one bank

The two matrices look incompatible. The pooler is BF16 in and out. The router is FP32, and the judge allowed it only 0.01% error, because small logit errors change which experts get picked. [The router post](/blog/machine-learning/gpu-kernel-engineering/the-router-is-the-precision-trap) covers why BF16 weights alone fail, and why the rules permitted this split:

$$
W_{hi} = \text{bf16}(W), \qquad W_{lo} = \text{bf16}(W - W_{hi}), \qquad xW^T \approx xW_{hi}^T + xW_{lo}^T
$$

where both products accumulate in FP32. Here is the useful observation: after the split, **the router is a BF16 matrix with 512 rows**. Hopper's tensor cores already take BF16 inputs and accumulate in FP32. So the pooler's 4,096 rows and the router's 512 can be stacked into one matrix of 4,608 rows, multiplied by one loop.

![One BF16 weight bank of 4608 rows: pooler, router hi and router lo, with a single shared input and two different exits](/imgs/blogs/fusing-the-projections-into-one-launch-3.webp)

Only the exits differ. Pooler rows round their FP32 accumulator to BF16 once. Router rows add hi and lo and stay FP32. The bytes are unchanged, since one 4-byte weight became two 2-byte weights. This script checks both claims on random weights drawn the way the judge drew them. It emulates the tensor core's wide accumulator with FP32 math on a CPU:

```python
import torch
torch.manual_seed(5151)
K = 8192
bf = lambda t: t.to(torch.bfloat16)
pooler = bf(torch.randn(4096, K) / K**0.5)
router = torch.randn(256, K) / K**0.5              # FP32
hi = bf(router); lo = bf(router - hi.float())
stack = torch.cat([pooler, hi, lo])                 # one BF16 bank, [4608, 8192]
x = bf(torch.randn(16, K))

acc = x.float() @ stack.float().T                   # BF16 in, FP32 accumulators
pool_out = bf(acc[:, :4096])                        # epilogue A: round once
logits = acc[:, 4096:4352] + acc[:, 4352:]          # epilogue B: stay FP32

rel = lambda a, b: float((a.double() - b).norm() / b.norm())
xd = x.double()
print("bank MB       ", stack.numel() * 2 / 1e6)
print("separate MB   ", (pooler.numel() * 2 + router.numel() * 4) / 1e6)
print("pooler error  ", f"{rel(pool_out, xd @ pooler.double().T):.1e}  (limit 1e-2)")
print("router error  ", f"{rel(logits, xd @ router.double().T):.1e}  (limit 1e-4)")
print("hi only error ", f"{rel(acc[:, 4096:4352], xd @ router.double().T):.1e}")
```

```console
bank MB        75.497472
separate MB    75.497472
pooler error   1.7e-03  (limit 1e-2)
router error   2.6e-06  (limit 1e-4)
hi only error  1.7e-03
```

The router lands well inside its limit in the same matrix multiply that serves the pooler. Drop the lo rows and it misses by a factor of 17.

One layout detail saves a second reduction. If all hi rows come first and all lo rows after, the two halves of an expert end up in different blocks and must be brought together again. Interleave them instead, so each strip of 64 output columns holds 32 experts' hi rows and the same 32 experts' lo rows. The final add then stays in registers. [The winning serving build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) used the same trick in groups of 8.

### The FP32 path at 8 tokens and below

There is a catch, and it is in the baseline rather than in the hardware. Up to 8 tokens, SGLang's norm kernel wrote a separate **FP32 copy of the router's input**, and the router ran as a plain FP32 matmul. The rules said activations may be BF16 wherever SGLang's kernel keeps BF16. On small steps of the full layer, SGLang did not, so feeding the router a rounded $x$ there would have been a precision cut that the rules did not cover. (On `muse_bf16_proj` the question never came up: the input arrived as BF16.)

The fused kernel therefore needs a second inner loop for router strips at small $m$: load hi and lo, add them back in a register, and multiply by the FP32 $x$ on the ordinary vector units. At 8 tokens the router is

$$
2 \times 8 \times 256 \times 8192 = 33.6 \text{ MFLOP}, \qquad \frac{33.6 \times 10^6}{67 \times 10^{12}} = 0.50\ \mu s
$$

at the H200's 67 TFLOPS of FP32, against 1.75 µs just to load the router's 8.4 MB. The arithmetic hides behind the memory traffic. Branching on the token count is legal under a CUDA graph because $m$ is a shape and not an input value. One bank, two inner loops, chosen when the graph is captured.

## Dividing 132 SMs between two jobs

The obvious first version of a grouped launch gives each job half the chip.

![Two panels of 132 SMs over time: a fixed half split leaves the router's SMs idle after 3.6 microseconds, a shared queue keeps all SMs busy to 15.77](/imgs/blogs/fusing-the-projections-into-one-launch-4.webp)

The pooler has eight times the router's bytes, so a half split idles 66 SMs for most of the launch. The fix is a queue: cut the stacked bank into tiles, let every SM take the next one, and treat router tiles as ordinary work with a different epilogue.

How fine should the tiles be? The model below gives each SM a fair 1/132 of the bandwidth. This is pessimistic, since a lone straggler on a real chip can pull more than its share. It still ranks the options.

```python
from math import ceil
SMS, HBM = 132, 4.8e12
TILE = 64 * 128 * 2                            # 64 output columns x 128 inputs, BF16
t_tile = TILE / (HBM / SMS) * 1e6              # us for one SM at 1/132 of the bandwidth
P, R = 4096 * 8192 * 2 // TILE, 512 * 8192 * 2 // TILE   # pooler; router hi + lo

us = lambda tiles: f"{tiles * t_tile:6.2f}"
rounds = lambda tiles, sms, g: ceil(tiles / g / sms) * g  # g tiles per work item

print("tiles", P, R, " ideal us", us((P + R) / SMS))
print("static 66/66 ", us(max(rounds(P, 66, 1), rounds(R, 66, 1))))
print("static 116/16", us(max(rounds(P, 116, 1), rounds(R, 16, 1))))
print("grain  two launches  one launch")
for g in (1, 4, 8, 16, 32, 64):
    print(f"{g:5d}  {us(rounds(P, SMS, g) + rounds(R, SMS, g))}        {us(rounds(P + R, SMS, g))}")
```

```console
tiles 4096 512  ideal us  15.73
static 66/66   28.39
static 116/16  16.22
grain  two launches  one launch
    1   16.22         15.77
    4   16.22         16.22
    8   18.02         18.02
   16   21.63         21.63
   32   28.84         28.84
   64   57.67         28.84
```

![Grouped bars of model time against tiles per work item: one fused launch beats two launches only at 1 tile and at 64 tiles](/imgs/blogs/fusing-the-projections-into-one-launch-5.webp)

Balance is usually sold as the big prize. In the model, fusing beats two back-to-back launches by 0.45 µs at the finest grain, ties at every practical grain, and wins big only at 64 tiles per item, where each output strip is one indivisible block. Grain matters far more than fusion does. Going from 32 tiles per item to 4 saves 12.6 µs in either column.

Fine grain has its own bill. A tile that covers only 128 of the 8,192 inputs produces a partial sum, and 64 of those must be added to finish an output column. Keeping that reduction on chip is the subject of the companion post on [skinny BF16 GEMMs, split-K and stream-K](/blog/machine-learning/gpu-kernel-engineering/skinny-bf16-gemm-on-hopper-split-k-and-stream-k).

## Pricing the fused launch

Let us put the whole case for pooler plus router on one bill, using the judge's floor formula: the larger of bytes over 4.8 TB/s and FLOPs over 989 TFLOPS.

| tokens $m$ | pooler floor | router floor | back to back | stacked bank | saved |
|---|---|---|---|---|---|
| 1 | 13.99 µs | 1.75 µs | 15.74 µs | 15.73 µs | 0.00 µs |
| 16 | 14.06 µs | 1.81 µs | 15.87 µs | 15.81 µs | 0.05 µs |
| 32 | 14.14 µs | 1.86 µs | 16.01 µs | 15.90 µs | 0.11 µs |
| 128 | 14.64 µs | 2.21 µs | 16.85 µs | 16.41 µs | 0.44 µs |
| 256 | 17.37 µs | 2.68 µs | 20.05 µs | 19.54 µs | 0.51 µs |

Through 128 tokens the saving is just the shared input. At 256 the pooler becomes limited by math and the bank does too: 4,608 rows × 8,192 × 256 tokens × 2 is 19.3 GFLOP, or 19.54 µs.

So the floor barely moves. What remains is overhead that floors don't count: one fewer launch, and one fewer join between streams. Call the cost of a kernel boundary $g$. Removing one boundary per layer saves $62g$ per step. If $g$ were 1 µs, an assumption for scale rather than a measurement, that is 62 µs. Compare it with the two ends of the range:

- Against the average SGLang step of 22,620 µs on `muse_decode_layer`, it is 0.3%.
- Against the one-request floor of 2,547 µs per step, it is 2.4%.

So fusion is a finishing move. While the experts sit at several times their floor, a removed launch is noise, inside the judge's own ±1.5% interval. As every big kernel approaches its floor, the boundaries become the largest thing left. The challenge's notes reported the glue between the big kernels as a quarter of a decode step at one request in SGLang's profile, so the case is strongest exactly there, and for glue more than for GEMMs.

## Epilogues are where fusion earns more

One GEMM boundary removed is $g$. The larger opportunity is that the two exits of the bank feed four more small operations: scale and sigmoid, biased top-8 and renormalize after the router, and an RMS norm after the pooler. A fused launch can absorb them if it can answer one question: who knows that a row is finished?

Top-8 needs all 256 logits of a token. RMS norm needs all 4,096 pooler outputs. No block has either. The standard answer is **last block out**: every block publishes its part, increments a counter, and the block that brings the counter to its final value does the tail work.

```cpp
// Illustrative sketch, not a submission. One launch, two jobs, one tail.
#include <cuda/atomic>

template <int M>
__global__ void pool_and_route(const Bank* bank, const X* x, Out out,
                               int* router_done, int n_router_strips) {
  const int strip = blockIdx.x;                 // 64 output columns of the bank
  float acc[M];                                 // this thread's FP32 accumulators
  stream_strip<M>(bank, x, strip, acc);         // same loop for every strip

  if (!is_router(strip)) {
    write_bf16<M>(out.pool, strip, acc);        // exit A: round once
    return;
  }
  add_hi_lo<M>(acc);                            // exit B: same threads hold both halves
  write_fp32<M>(out.logits, strip, acc);
  __syncthreads();                              // every thread's store is issued

  if (threadIdx.x == 0) {
    cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_device);
    cuda::atomic_ref<int, cuda::thread_scope_device> done(*router_done);
    if (done.fetch_add(1, cuda::memory_order_acq_rel) == n_router_strips - 1) {
      done.store(0, cuda::memory_order_relaxed);  // re-arm for the next graph replay
      launch_tail<M>(out);                      // sigmoid, bias, top-8, renormalize
    }
  }
}
```

Two lines there are the ones that bite. The acquire and release ordering is what lets the last block see logits written by other blocks. Relaxed atomics give a correct count and stale data. The reset matters because a CUDA graph replays the same kernel with no host code in between. Forget it and the first replay is right, while every later replay skips its tail and returns the previous step's experts.

Router strips should also go to the **front** of the queue. The router's result gates the experts' token lists, so finishing it early gives the tail a head start while pooler tiles are still streaming.

### Phase fusion, and the hang it invites

Could we go further and pull `o` and its norm into the same launch, waiting inside the kernel until the row is complete? It is possible, with a condition.

![Filmstrip with two rows: eight blocks in eight slots pass an in-kernel barrier, while ten blocks in eight slots stall forever at eight of ten](/imgs/blogs/fusing-the-projections-into-one-launch-6.webp)

A block that waits on a counter keeps its SM slot while it waits. If the grid has more blocks than can be resident at once, the waiting blocks hold every slot, the blocks they are waiting for never start, and the GPU hangs. An in-kernel barrier is safe only when the entire grid is resident, which means sizing it from the measured occupancy and not from the tensor shape.

Even then you save a boundary, not a dependency. CUDA's [Programmatic Dependent Launch](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html) gets much of the same benefit by letting the second kernel start early and block on `cudaGridDependencySynchronize()`, with no residency trap. For dependent work, I would try that first.

## Case studies

**1. `qkv_gate` was already the best fusion in the layer.** Muse Spark's query, key, value and gate projections share an input and have no edges between them, the same situation as pooler and router. SGLang stores them as one matrix: 1,024 query rows, 128 key, 128 value and 1,024 gate, for 2,304. One launch instead of four, with no scheduling problem, because a fused weight is just a taller weight. [The post on the attention epilogue](/blog/machine-learning/gpu-kernel-engineering/fusing-qk-norm-rope-and-the-sigmoid-gate-into-attention) picks up what happens to those slices next.

**2. The side stream.** Overlapping the router and pooler on two streams captures the independence without writing a kernel. The CUDA documentation says a graph node [may be scheduled any time after its dependencies complete](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html), and that scheduling is left to the system. That is the limitation: you get permission to overlap, not control over which job takes the SMs.

**3. The all-reduce that did the norm.** The winning serving build did not fuse `o` with its norm by ignoring communication. It wrote an all-reduce kernel that reduces each row and feeds it directly into the norm arithmetic, replacing separate reduce and norm kernels, with bit-identical output. In a multi-GPU layer, the kernel to fuse into is often the collective.

## When to fuse, and when not to

| Situation | Do this |
|---|---|
| Same input, same precision, no edge | Stack the weights into one matrix |
| Same input, different output precision | Stack, then branch in the epilogue |
| Different inputs, no edge, both small | Grouped launch with a shared queue |
| Dependent, tail is cheap | Last block out |
| Dependent, both substantial | Two kernels with PDL |
| A collective sits between them | Fuse into the collective, or leave it |
| Either GEMM is at 2× its floor or worse | Fix the GEMM first |

Respect the final row. A fused kernel is harder to profile and to tune, because two workloads share one set of tile sizes and one set of counters. Get each half near its floor first.

## On the board

- **Problem:** `muse_decode_layer`, and the serving track, where the pooler and router pair had no collective in the way. On `muse_bf16_proj` (SGLang: 4,830.8 µs per decode step) each call was one projection, so the only fusion on offer was inside the router: hi, lo and the add in one launch.
- **Lever:** one 75.5 MB BF16 bank for pooler plus router, a shared tile queue with router strips first, and sigmoid and top-8 in the last router block. Expect a boundary or more per layer and at most about half a microsecond of floor, so spend it late.
- **Rule fence:** BF16 weights stayed BF16. The router's FP32 weights could become a hi plus lo pair with FP32 accumulation and nothing coarser, and its activations could be BF16 only where SGLang's were. Timed calls replayed as a CUDA graph, so there was no host sync and no branching on input values. Nothing derived from `data` could survive to the next call, which includes a counter you forgot to reset.

The challenge closed on November 19, 2026. The order of operations outlives it: draw the dependency edges, stack what is truly independent, and count the microseconds before writing the kernel.
