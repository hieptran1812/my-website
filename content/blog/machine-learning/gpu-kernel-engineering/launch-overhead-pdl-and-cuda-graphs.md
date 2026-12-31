---
title: "Launch Overhead, PDL and CUDA Graphs: What Is Left Between Two Kernels"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "A CUDA graph removes the CPU from the decode loop, yet about a microsecond per kernel stays behind. See what that microsecond is made of, how programmatic dependent launch hides it, and how the same feature silently returns wrong answers."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "cuda-graphs", "programmatic-dependent-launch", "pdl", "hopper", "h200", "sglang", "decode", "latency"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: false
readTime: 13
---

You captured the decode step in a CUDA graph. The CPU is out of the loop, the picket fence in the profiler has closed up, and the job looks done. Then you count: ten kernels in a layer, 62 layers in a step, and about one microsecond still lost at each kernel. That is over 600 µs per step that no matrix multiply ever used.

![Three lanes on one time axis: eager launches leave a wide idle gap, a CUDA graph leaves a narrow seam, and graph plus PDL starts kernel B before kernel A ends](/imgs/blogs/launch-overhead-pdl-and-cuda-graphs-1.webp)

The diagram above is the mental model for this post. Think of a relay race. In the top row, the second runner is still in the changing room when the first one finishes. A CUDA graph puts that runner on the track, standing still. **Programmatic dependent launch** (PDL) lets the runner start moving early and take the baton at speed.

The [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded) is a clean place to study this, because its judge already ran everything as a graph. Whatever launch cost remained was the kind a graph cannot fix. The contest closed in November 2026, and two entries published their lab notes, so this time we have numbers from an H200.

## 1. What the graph takes away, and what it leaves

An ordinary launch makes the CPU do setup work for every kernel. NVIDIA's [graph documentation](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) says a graph pays that setup once, at instantiation, and can then be launched repeatedly "with very little overhead". [CUDA graphs for the decode loop](/blog/machine-learning/inference-engineering/cuda-graphs-and-torch-compile-for-the-decode-loop) covers that half, so I won't repeat it.

The other half is on the GPU. By default, an edge in the graph means *wait for the whole previous kernel*. The next kernel may not start until every block of the last one has exited and its writes have been flushed. Then it has to be started, run its setup code, and wait for its first bytes from memory.

How much is that? Three measurements, none of them mine:

| Source | Setup | Cost per kernel |
|---|---|---|
| [Hazy Research](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles), May 2025 | Dummy kernel, H100, plain stream | about 2.1 µs |
| Same post | Dummy kernel, H100, CUDA graph | about 1.3 µs |
| [A published challenge entry](https://github.com/gauravjain14/muse-okc-submissions/blob/30a2bcfcee0f0f4b1a10043191a359c725c2f5e1/muse_decode_layer/README.md) | One more graph node, H200, on the judge | about 1.06 µs |

So the graph removed less than half of the cost in the Hazy test. The judge subtracted the fixed cost of a replay, about 4 µs, from both sides. It did not subtract the per-node cost.

### One seam, seen from the SMs

An H200 has 132 streaming multiprocessors (SMs), the units that run thread blocks. Watch ten of them as kernel A hands over to kernel B.

![Heatmap of ten SMs over time: kernel A ends raggedly, then a grey band made of tail, flush, launch, prologue and first bytes, then kernel B begins useful work](/imgs/blogs/launch-overhead-pdl-and-cuda-graphs-2.webp)

The lost time has five parts. The bracket in the figure covers the last four, from A's final working cell to B's first:

- **Tail.** Blocks never finish together. Every SM that finishes early waits for the slowest one.
- **Flush.** A's writes must be visible in global memory.
- **Launch.** The hardware starts B's blocks.
- **Prologue.** B reads its parameters, sets up barriers and descriptors, and computes addresses.
- **First bytes.** B asks memory for data and waits for the first answer.

This is the reason a "launch cost" is hard to pin down. A dummy kernel shows only the middle. A real matrix multiply also pays the ragged start and the ragged end. Fusing two kernels removes the whole band. PDL leaves the parts in place and slides them under the previous kernel.

## 2. The mechanism in two instructions

PDL arrived with Hopper, compute capability 9.0. It has three pieces, described in [NVIDIA's guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html):

1. The second kernel is launched with an **attribute** that says "you may start me early, I will handle the dependency".
2. The first kernel executes a **trigger**: "my successor may launch now".
3. The second kernel executes a **wait** before it touches anything the first one wrote.

```cpp
// Illustrative, not compiled here. Producer, then consumer, in the same stream.
__global__ void norm_kernel(NormParams p) {
  cudaGridDependencySynchronize();          // I am someone's consumer too
  Row r = load_row(p);
  cudaTriggerProgrammaticLaunchCompletion(); // successor may start launching
  store_row(p, normalize(r));               // still running, successor is warming up
}

__global__ void gemm_kernel(GemmParams p) {
  setup_barriers_and_tma(p);                // depends on nobody
  issue_weight_loads(p.weights);            // weights never change: safe before the wait
  cudaGridDependencySynchronize();          // norm_kernel done, its writes visible
  issue_activation_loads(p.x);              // only now touch the producer's output
  multiply_accumulate(p);
}

void launch_pair(cudaStream_t s, NormParams np, GemmParams gp) {
  cudaLaunchAttribute a{};
  a.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = 132; cfg.blockDim = 256; cfg.stream = s;
  cfg.attrs = &a;    cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, norm_kernel, np);  // the norm follows someone as well
  cudaLaunchKernelEx(&cfg, gemm_kernel, gp);
}
```

Three details decide whether this works.

**The trigger needs every block.** The guide says the next kernel can launch when *all* primary blocks have launched and executed the trigger. If your kernel has more blocks than fit on the chip at once, the last wave has not started yet, so an early trigger in the first wave changes nothing.

**A missing trigger is late, not wrong.** If a kernel never triggers, the trigger happens implicitly when all its blocks exit.

**The wait covers everything.** The [PTX reference](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) says it holds the thread until all prerequisite grids "have completed" and their memory operations are visible. So it is legal to trigger first and store later, as the norm above does. The price is that waiting takes until the *end* of the producer, not until your row is ready.

### Does it survive graph capture?

Yes. When a stream is captured, that launch attribute becomes a special edge between two kernel nodes, of type `cudaGraphDependencyTypeProgrammatic`. Edge data came with CUDA 12.3. A PyTorch or Triton kernel launched with PDL inside a captured region keeps its early start on every replay, and Python has nothing to do.

It holds only between two kernel nodes. A copy, a memset or a stream join in the middle puts an ordinary edge there. The documentation is also blunt that overlap is **opportunistic**: your code must be correct if the kernels never overlap at all.

## 3. Where the time goes when it works

Here is the case PDL was made for: a small norm followed by a big, memory-bound matrix multiply.

<figure class="blog-anim">
<svg viewBox="0 0 720 330" role="img" aria-label="Two timelines under one clock: without dependent launch the GEMM starts after the norm kernel and a seam, with dependent launch the GEMM loads weights while the norm runs and finishes earlier" style="width:100%;height:auto;max-width:820px">
<style>
.pdl-h{font:700 16px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937)}
.pdl-l{font:600 13px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.pdl-w{font:600 13px ui-sans-serif,system-ui;fill:#fff}
.pdl-track{fill:var(--surface,#f3f4f6);stroke:var(--border,#d1d5db)}
.pdl-a{fill:#64748b}
.pdl-b{fill:var(--accent,#6366f1)}
.pdl-p{fill:#d97706}
.pdl-line{stroke:var(--text-secondary,#6b7280);stroke-width:1.5;stroke-dasharray:4 4}
.pdl-cur{stroke:#dc2626;stroke-width:2}
@keyframes pdl-ka{0%{transform:scaleX(0)}16%,100%{transform:scaleX(1)}}
@keyframes pdl-kb{0%,22.4%{transform:scaleX(0)}70.4%,100%{transform:scaleX(1)}}
@keyframes pdl-kp{0%,4.8%{transform:scaleX(0)}16%,100%{transform:scaleX(1)}}
@keyframes pdl-kc{0%,16%{transform:scaleX(0)}52.8%,100%{transform:scaleX(1)}}
@keyframes pdl-kt{0%{transform:translateX(0)}80%,100%{transform:translateX(540px)}}
.pdl-g{transform-box:fill-box;transform-origin:left center;animation:12s linear infinite}
.pdl-ga{animation-name:pdl-ka}
.pdl-gb{animation-name:pdl-kb}
.pdl-gp{animation-name:pdl-kp}
.pdl-gc{animation-name:pdl-kc}
.pdl-gt{animation:pdl-kt 12s linear infinite}
@media (prefers-reduced-motion:reduce){.pdl-g,.pdl-gt{animation:none}.pdl-gt{opacity:0}}
</style>
<text class="pdl-h" x="20" y="28">Graph only</text>
<rect class="pdl-track" x="150" y="42" width="540" height="34"/>
<rect class="pdl-track" x="150" y="82" width="540" height="34"/>
<text class="pdl-l" x="20" y="64">norm kernel</text>
<text class="pdl-l" x="20" y="104">pooler GEMM</text>
<rect class="pdl-a pdl-g pdl-ga" x="150" y="42" width="108" height="34"/>
<rect class="pdl-b pdl-g pdl-gb" x="301" y="82" width="324" height="34"/>
<text class="pdl-l" x="258" y="136">seam</text>
<text class="pdl-l" x="632" y="104">done</text>
<text class="pdl-h" x="20" y="184">Graph + PDL</text>
<rect class="pdl-track" x="150" y="198" width="540" height="34"/>
<rect class="pdl-track" x="150" y="238" width="540" height="34"/>
<text class="pdl-l" x="20" y="220">norm kernel</text>
<text class="pdl-l" x="20" y="260">pooler GEMM</text>
<rect class="pdl-a pdl-g pdl-ga" x="150" y="198" width="108" height="34"/>
<rect class="pdl-p pdl-g pdl-gp" x="182" y="238" width="76" height="34"/>
<rect class="pdl-b pdl-g pdl-gc" x="258" y="238" width="248" height="34"/>
<text class="pdl-l" x="513" y="260">done</text>
<line class="pdl-line" x1="258" y1="192" x2="258" y2="292"/>
<text class="pdl-l" x="150" y="308">weights load early</text>
<text class="pdl-l" x="290" y="308">wait returns: activations are visible</text>
<line class="pdl-cur pdl-gt" x1="150" y1="36" x2="150" y2="278"/>
</svg>
<figcaption>One clock, two timelines, illustrative widths. With PDL the GEMM spends the norm kernel's lifetime loading weights (amber), which do not depend on the norm, and blocks only before touching activations.</figcaption>
</figure>

Look at what the norm is doing during its life. At one token, SGLang's baseline ran the norm and residual boundary with [one thread block per row](/blog/machine-learning/gpu-kernel-engineering/glue-kernels-norms-residuals-and-why-they-add-up) on H200. One block sits on one SM. The other 131 are empty, and memory is almost idle.

![Two floor plans of 132 SMs: without PDL one SM runs the norm and 131 are empty, with PDL the other 131 already hold the next GEMM loading weights](/imgs/blogs/launch-overhead-pdl-and-cuda-graphs-3.webp)

With PDL, the pooler multiply can move in at once. It needs two inputs: the weights, which are the same on every call, and the activations, which the norm is still producing. Only the second one has to wait.

How much could it load ahead? Each Hopper block can use up to 227 KB of shared memory. Fill that on 131 SMs:

$$
131 \times 227 \times 1024 = 30.5\ \text{MB}, \qquad \frac{30.5\ \text{MB}}{4.8\ \text{TB/s}} = 6.3\ \text{µs}.
$$

The pooler's weights are 67.1 MB, a 14 µs read at [4.8 TB/s](https://www.nvidia.com/en-us/data-center/h200/). So in principle up to 45% of that read could happen while an earlier kernel is still running. That is an upper bound. Real kernels need shared memory for other things, and their tile ring may hold only two or four tiles.

The bound still tells you something useful: a wait at the *top* of the multiply hides the launch, and a wait placed *after* the weight loads hides memory time too. The entry quoted above measured that boundary at 3.9 µs on this shape. A glue kernel of that length fits under the prefetch window.

NVIDIA ships this idea as [CUTLASS example 63](https://github.com/NVIDIA/cutlass/tree/main/examples/63_hopper_gemm_with_weight_prefetch). It has two knobs: how far through its tiles the kernel triggers, and what share of weights it prefetches into L2. The README warns that the defaults are "typically not good choices" and asks you to tune against a whole layer. That advice matters, since the gain never shows up when you time the kernel alone.

### When does an early trigger do nothing?

The same picture shows the limit. The second kernel needs free registers and shared memory on an SM. A tiny norm leaves plenty. A persistent multiply with one large block on every SM leaves none, so its successor becomes *eligible* early but cannot be *placed* until those blocks exit.

| Producer | Consumer | What PDL can hide |
|---|---|---|
| Small glue | Wide GEMM | Launch, setup and the first weight loads |
| Wide GEMM | Small glue | Launch and part of the ragged tail |
| GEMM filling every SM | GEMM filling every SM | Little beyond the tail, unless resources are free |
| Anything | Kernel that waits on line 1 | Launch only |

## 4. SGLang used PDL. Did it help?

I expected the baseline at commit `a55ab7d5`, the originally announced base, to have no PDL at all. It has plenty. I read the source of each kernel on the main stream of the decoder layer and marked which ones opt in. The figure groups the smallest PyTorch operations, so the real launch count is higher.

![Nineteen kernel tiles in layer order, six opting into PDL, none of them next to each other, with closed cuBLAS calls and plain kernels in between](/imgs/blogs/launch-overhead-pdl-and-cuda-graphs-4.webp)

Six kernels carry both a wait and a trigger: the QK-norm, the cache store, the output norm with its gate, the SwiGLU, and the two norm-residual boundaries. The router's top-8 does too, on the side stream. Attention is chained inside itself.

Now look at their neighbors. The QK-norm is followed by a PyTorch cast. The cache store is followed by another cast. The two boundaries sit against cuBLAS calls, which are closed source, so I marked those seams unknown. The SwiGLU sits between two [Marlin](/blog/machine-learning/gpu-kernel-engineering/marlin-w4a16-anatomy) kernels started with the old `<<<...>>>` syntax, which cannot carry the attribute.

So outside attention, I cannot find one pair where both sides visibly opt in. A trigger followed by a kernel without the attribute is ignored. An attribute behind a kernel that never triggers gives a start after the last block exits, which saves the flush and little else.

PDL is a property of a **pair**, not of a kernel. One small cast in the middle breaks two pairs. This changes the order of work: first remove the needless little kernels, then connect what remains.

## 5. How a fast layer becomes a wrong one

Early start has a failure mode that no profiler shows. The order is only guaranteed **one step back**.

![Two timelines of kernels A, B and C: when B waits, C reads finished data, and when B skips its wait, C starts while A is still writing](/imgs/blogs/launch-overhead-pdl-and-cuda-graphs-5.webp)

Take three kernels. C reads a buffer that A wrote. B sits in between and needs nothing from A. It is tempting to leave the wait out of B: why wait for data you do not use?

Because C's wait only asks about B. If B never waited for A, then B can complete while A is still writing. C's wait returns at once, and C reads half a buffer. Every kernel in a PDL chain has to pass the promise along, even if it does not need it. The norm in the code above waits for that reason as well as its own.

Residual networks are full of such skips. The residual stream written at the attention boundary is read again at the end of the layer, many kernels later.

The rules I would hold a review to:

- Every kernel launched with the attribute reaches a wait on some thread, on **every** path. Look for early returns above the wait.
- Each thread that reads the producer's output waits *itself*. The wait acts per thread, not per block.
- Before the wait, read only things that no kernel in flight can be writing. Weights qualify. Read-only step data qualifies.
- Before the wait, never write into a buffer the previous kernel may still be using. In a graph, allocators reuse memory between captured tensors, so a "new" output may share an address with an input that is still in use.

That last one follows from the overlap itself. Early start turns "the previous kernel has finished with it" from a fact into something you must check.

Timing bugs like these pass most of the time, so one correct run proves little. Test the *graph replay*, many times, with outputs filled with NaN before each one, as the first entry's own checker did. [Inside the judge](/blog/machine-learning/gpu-kernel-engineering/inside-the-judge-cuda-graph-timing-tolerances-and-reward-hacking) covers the tolerances those outputs must meet.

## 6. What was it worth?

Take the published entry's layer times and price its ten nodes at 1.06 µs each. This snippet is plain arithmetic, and I ran it:

```python
from math import prod
# (sliding, full) layer time in us, published entry, milestone 03
layer = {"decode 1": (67.9, 74.3), "decode 16": (133.2, 208.5), "decode 32": (153.8, 307.7),
         "verify 1": (114.2, 115.8), "verify 16": (242.7, 324.3), "verify 32": (313.3, 472.3)}
node_us, nodes = 1.06, 10
gains = []
for load, (sliding, full) in layer.items():
    step = 46 * sliding + 16 * full
    cost = 62 * nodes * node_us
    gains.append(step / (step - cost))
    print(f"{load:10s} step {step:8.0f} us   nodes {cost:4.0f} us = {100 * cost / step:4.1f}%")
print(f"geomean if every node were free: {prod(gains) ** (1 / 6):.3f}x")
```

```console
decode 1   step     4312 us   nodes  657 us = 15.2%
decode 16  step     9463 us   nodes  657 us =  6.9%
decode 32  step    11998 us   nodes  657 us =  5.5%
verify 1   step     7106 us   nodes  657 us =  9.2%
verify 16  step    16353 us   nodes  657 us =  4.0%
verify 32  step    21969 us   nodes  657 us =  3.0%
geomean if every node were free: 1.080x
```

A perfect layer with free nodes would gain about 8%. And that entry already used PDL, so part of the cost was already overlapped: its own notes put the *exposed* gaps between kernels at 1.65% of the score. The expert multiply was worth 15.31%.

The distribution matters more than the average. Against the physical floor of the layer, the same overhead looks like this:

![Bars of 620 microseconds of seams as a share of each load's floor: 24.3 percent at decode 1, falling to 5.7 percent at verify 32](/imgs/blogs/launch-overhead-pdl-and-cuda-graphs-6.webp)

A seam costs the same at one request and at 32, while the work around it grows. Each load counted equally in the score, so a microsecond saved at one request bought far more. The entry worked that out: 0.178% of score per µs on the one-token sliding layer, against 0.012% on the 256-token full layer.

## Case studies

**1. Four edges for 0.22%.** [A second entry](https://github.com/LDD19/muse-open-kernel-challenge/blob/3685ad4930aa1e5bc1723b40968649531d15b6c7/kernel/decode_layer/README.md), 64th of 1,296 on this problem, connected four of its own kernels with PDL at 128 tokens. It saved 3.4 and 2.9 µs per layer on the two shapes, and 0.22% of the score. That is close to a microsecond per edge, which agrees with the other measurements. It was well inside the judge's ±1.5% noise for a single run. You find such wins with paired local runs, not on the leaderboard.

**2. Wrong in 17% of calls.** The same notes list a dead end: a compressed-weight output projection at 32 tokens gave "wrong results in ~17% of calls under PDL". The cause is not given, so I will not guess at it. The number is the lesson. Test five times and there is a 39% chance (${0.83^5 = 0.39}$) that you see nothing wrong. Thirty replays bring that under 1%.

**3. Load before you wait.** One early improvement in that history reads "boundary kernel loads the residual before its PDL wait". The residual stream comes from an older kernel, so it can be fetched while the matrix multiply next door finishes. It is safe only if the kernels in between passed the promise along.

**4. Trigger on line one.** The [winning serving build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) made its all-reduce kernels trigger at their start. A collective spends its life waiting on other GPUs, so the next kernel can launch and prepare under the whole transfer. When the producer is mostly idle, trigger as early as you can.

One idea did *not* pay. The second entry tried prefetching weights into L2 on a side stream and found the matrix multiplies ran as fast from HBM as from L2. Even an empty fork and join cost 0.1%. Moving bytes closer is not the same as starting earlier.

## When to reach for PDL, and when not to

| Situation | Do this |
|---|---|
| Python or the CPU still shows in the timeline | Capture a graph first |
| A cast, pad or copy sits between two kernels | Delete it or fuse it; PDL cannot cross it well |
| Element-wise tail after a GEMM | [Fuse it](/blog/machine-learning/gpu-kernel-engineering/fusing-the-projections-into-one-launch) into the epilogue |
| Small row-wise kernel, then a wide GEMM | PDL, with weight loads before the wait |
| Two independent kernels | One launch or two streams, since there is no dependency to manage |
| Big kernels still at 3× their floor | Leave the seams for later |

Fusion beats PDL when the result can stay in registers. PDL beats fusion when everyone must wait for a whole row anyway, because an in-kernel barrier costs as much as a launch. [Toward a decode megakernel](/blog/machine-learning/gpu-kernel-engineering/toward-a-decode-megakernel) follows that trade to its end. At [prefill](/blog/machine-learning/gpu-kernel-engineering/prefill-layer-chunked-attention-plus-the-big-gemm) the kernels are so long that a microsecond per seam hardly registers.

## On the board

> **Moves:** `muse_decode_layer`, above all the one-request loads (decode 1 and verify 1), and any standalone problem solved with more than one kernel. SGLang's layer averaged 22,620.3 µs per step.
>
> **Lever:** fewer nodes first, at about 1.06 µs each. Then PDL on every remaining edge, with setup and weight loads above the wait. The ceiling was near 8% for a ten-node layer, and most of it went to the smallest loads.
>
> **Rule fence:** timed calls were replays of a captured graph, so there was no host sync, no allocation and no branching on input values. Every replay started with a cold L2, so weights could be prefetched inside the call but not left over from the last one. Nothing derived from `data` could be kept between calls. A race that passes most replays was still a wrong answer, and top submissions were rerun after the close.
