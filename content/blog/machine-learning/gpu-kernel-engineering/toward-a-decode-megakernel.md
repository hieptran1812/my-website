---
title: "Toward a Decode Megakernel: Why One Launch per Layer Rarely Wins"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "Fusing a whole Muse Spark Open layer into one persistent GPU kernel sounds like free speed. Price the seams with published H200 numbers, see why a hand-off inside a kernel costs as much as a launch, and learn which partial fusions actually shipped."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "megakernel", "persistent-kernels", "programmatic-dependent-launch", "h200", "cuda", "kernel-fusion", "moe", "muse-spark-open"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 14
---

Every kernel you launch starts slowly, and ends with most of the chip idle while the slowest part finishes. So here is a tempting idea: launch *one* kernel that runs the whole decoder layer and never stops in between. This is a **megakernel**.

The [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded) looked like the perfect place for one. Its `muse_decode_layer` problem timed a full layer of Muse Spark Open on one H200, and its description called it "the problem that rewards fusing across ops". The contest closed in November 2026, and I went through the published lab notes of two entries. Neither describes a megakernel as its final design. One built a persistent chain, measured it, and dropped it. This post explains why, with their numbers.

![Two layer strips on one microsecond axis: nine measured kernels adding to 74.1, and the same blocks at their byte floor adding to 43.0, with the glue blocks gone](/imgs/blogs/toward-a-decode-megakernel-1.webp)

The diagram above is the mental model. The top strip is one layer at one request, as measured by [a published entry](https://github.com/gauravjain14/muse-okc-submissions/blob/30a2bcfcee0f0f4b1a10043191a359c725c2f5e1/muse_decode_layer/README.md). The bottom strip is the same layer if every block only took the time to move its bytes. A megakernel attacks the ticks, the seams between kernels. How much of the difference between the strips lives there?

## What a megakernel is

Think of a kitchen where each dish has its own crew. The soup crew cooks, cleans up and leaves, and only then does the pasta crew walk in. A megakernel keeps one crew all night and hands every cook a list: chop, boil, wait for the sauce, plate.

On a GPU, the cooks are streaming multiprocessors, or **SMs**. An H200 has 132 of them. A normal kernel splits its work into blocks, the hardware assigns blocks to SMs, and everyone goes home when the last block ends. A **persistent** kernel launches exactly one block per SM, and each block loops over many pieces of work. Stretch that loop across every operation in the layer and you have a megakernel.

The best known one for language models came from Hazy Research in May 2025. Their [Llama-1B megakernel](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) has three parts worth knowing:

- **Instructions.** The layer is cut into seven kinds of work, such as "norm plus QKV plus RoPE" or "down projection plus residual".
- **A schedule.** A Python program decides ahead of time which SM runs which instructions, in what order.
- **Counters.** When an instruction finishes, it adds one to an integer in GPU memory. An instruction that needs that result waits until the integer reaches a target.

It worked. They reported 78% of an H100's memory bandwidth, where vLLM and SGLang reached at most 50% on that workload.

Here is that structure as a sketch:

```cpp
// Illustrative skeleton, not compiled and not a submission.
// One block per SM, launched once for the whole layer.
void layer_megakernel(const Program* prog, Counter* done, int epoch) {
  const Task* t = prog->first_task(block_id());
  while (t->op != END) {
    prefetch_weights(*t);                  // start HBM reads early
    while (load_acquire(done[t->needs]) < t->need_count * epoch)
      ;                                    // spin: my input is not ready yet
    switch (t->op) {
      case QKV:       run_gemv(*t);          break;
      case ATTENTION: run_attention(*t);     break;
      case ROW_NORM:  run_norm(*t);          break;
      case EXPERT:    run_expert_tiles(*t);  break;   // routing known only now
      case UNPOOL:    run_gemv(*t);          break;
    }
    memory_fence();                        // rows visible before the count
    atomic_add(done[t->gives], 1);
    ++t;
  }
}
```

The line to watch is the spin.

## What does it promise?

A launch boundary wastes time in two ways, and a megakernel promises to remove both.

**The start.** Hazy Research measured about 1.3 µs per launch for a dummy kernel inside a CUDA graph on an H100, and 2.1 µs on a plain stream. The challenge entry above measured the same thing on the judge: about 1.06 µs for each extra kernel in the graph. The judge subtracted the fixed cost of one graph replay, about 4 µs, but not these.

**The stragglers.** A boundary waits for the slowest SM.

![Lane chart of eight SMs: three separate launches leave grey idle gaps at each boundary and end at 36, one persistent launch runs them back to back and ends at 27](/imgs/blogs/toward-a-decode-megakernel-2.webp)

In this made-up schedule, separate launches keep the SMs busy 71% of the time and end at 36. The persistent version keeps them 95% busy and ends at 27. But read the condition in the lower panel: *independent chains*. Each SM moves straight on because it needs nothing from its neighbors.

SGLang's baseline had a lot to gain here. At one request I count more than thirty separate GPU operations per layer in its source at [`a55ab7d5`](https://github.com/sgl-project/sglang/tree/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f), the originally announced base, including [a 14-op fallback](/blog/machine-learning/gpu-kernel-engineering/fusing-swiglu-post-expert-norm-and-weighted-sum) after the experts. Its layer took 170.1 µs in one judged run. The published entry ran nine or ten kernels and took 69.9 µs. The megakernel has to beat *that*.

## How big is the prize?

Take the entry's own profile for one request on a sliding-window layer. In microseconds, measured time over byte floor:

| block | measured | floor | above floor |
|---|---|---|---|
| qkv projection | 8.4 | 7.9 | 0.5 |
| attention | 3.4 | 0.1 | 3.3 |
| output projection | 4.8 | 3.5 | 1.3 |
| norm and residual 1 | 3.9 | 0.0 | 3.9 |
| pooler + router | 17.8 | 15.7 | 2.1 |
| top-8 routing | 2.9 | 0.0 | 2.9 |
| routed experts | 22.8 | 14.0 | 8.8 |
| unpooler | 5.2 | 1.8 | 3.4 |
| norm and residual 2 | 4.9 | 0.0 | 4.9 |
| **sum** | **74.1** | **43.0** | **31.1** |

The blocks add up to 74.1 µs, but the layer took 67.9. The other 6.2 µs is overlap that already exists. On Hopper, **Programmatic Dependent Launch** (PDL) lets the next kernel start before the previous one ends. It can set up and even prefetch weights, then wait at one line for its input.

Now price the seams. Nine kernels have eight boundaries. At 1.06 µs each, that is

$$
8 \times 1.06 = 8.48\ \text{µs}, \qquad 8.48 / 67.9 = 12.5\%.
$$

That is the most you can save on launches alone, and only if passing data around inside your kernel is free. The entry's notes also list what each part is worth on the scoreboard, if it ran at its floor:

| what you fix | score gained |
|---|---|
| routed experts | 15.31% |
| attention | 5.06% |
| both norm boundaries | 4.57% |
| exposed gaps between kernels | 1.65% |

The gaps are the smallest line. The [norm and glue kernels](/blog/machine-learning/gpu-kernel-engineering/glue-kernels-norms-residuals-and-why-they-add-up) are worth more, but they are slow for the same reason a megakernel is slow. That reason is next.

## The catch: a hand-off is not free either

Say you do put the whole layer in one kernel. The output projection still has to finish before its norm can run. Now you enforce that by hand:

1. SM number 1 writes its part of the row to memory. It lands in L2, the cache all SMs share.
2. A fence makes sure the data is visible, then SM 1 bumps the counter, also in L2.
3. Some other SM, polling that counter, finally sees the target value.
4. It reads the row from L2 and starts.

Hazy Research estimated about 500 ns for each load or store of activations, and such hand-offs took about 250 µs of the 600 µs in their B200 breakdown. The launches were gone, but the waiting was not.

[A second published entry](https://github.com/LDD19/muse-open-kernel-challenge/blob/3685ad4930aa1e5bc1723b40968649531d15b6c7/kernel/decode_layer/README.md), which finished 64th of about 1,300 on this problem, measured the same thing on H200. A barrier in its persistent chain cost 1 to 1.8 µs. Passing work from block to block through L2 cost 1.3 to 2.4 µs.

![Range chart in microseconds: a launch costs 1.06 to 1.3, while a barrier inside a persistent chain costs 1.0 to 1.8 and an L2 hand-off 1.3 to 2.4](/imgs/blogs/toward-a-decode-megakernel-3.webp)

So you swapped a 1.06 µs cost for one that is the same size or larger. The entry's own summary: "a PDL launch boundary is cheaper than any in-kernel hand-off through L2".

How can starting a whole new kernel be cheaper than checking a number? Because with PDL it has already started. It can sit on the SMs with its weights prefetched, waiting for one release signal. PDL is a small megakernel that NVIDIA wrote for you. The details are in [the PDL and CUDA graphs post](/blog/machine-learning/gpu-kernel-engineering/launch-overhead-pdl-and-cuda-graphs).

## Which seams really disappear?

If a hand-off costs as much as a launch, fusion pays only where the hand-off itself vanishes. That depends on the shape of the dependency, and there are three shapes.

![Three panels: gate and up meet in one SM's registers, five experts each flow to their own down pass at staggered times, and 132 SMs funnel into one norm and fan out again](/imgs/blogs/toward-a-decode-megakernel-4.webp)

**The data stays in the same SM.** The gate and up halves of an expert can meet in one thread's registers, so SwiGLU happens right there. There is no store, no counter and no wait. The seam is truly gone.

**Many small independent chains.** Each expert's down projection needs only that expert's gate and up rows. With one counter per expert, a finished expert moves on while others are still working. Nobody waits for the whole chip. Hazy Research used the same idea when they split the MLP state into four chunks, each with its own counter.

**Everybody into one, one into everybody.** A row norm divides 8,192 numbers by a single value that depends on all of them. At one token, those numbers are produced by SMs all over the chip. Every SM must wait for the last one, whether a kernel ends there or not. This seam comes from the math.

Now walk through the Muse Spark layer and mark each seam:

| seam | shape | does fusion remove it? |
|---|---|---|
| gate/up → SwiGLU | same SM | yes |
| down projection → expert norm and sum | chains per token | mostly |
| qkv → QK-norm, RoPE | all into few | no, a wait remains |
| attention → output norm × gate | chains per head | mostly |
| output projection → norm, residual | all into one | no |
| norm → pooler and router | one into all | no |
| router → top-8 → experts | all into one, into all | no |
| pooler → norm → experts | all into one, into all | no |
| unpooler → norm, residual | all into one | no |

The helpful rows sit *inside* a big block. The seams *between* big blocks are the third shape. At one token, this layer is mostly wide multiplies separated by norms that need the entire row.

## Work out the break-even

Fuse eight boundaries. You save eight launches, and pay for each hand-off that did not vanish. This small script runs as shown:

```python
seams, launch = 8, 1.06            # us; launch = one extra graph node at the judge
full_span = 67.9                   # us; published one-request sliding layer
print("handoff  break-even  net if none vanish")
for handoff in (1.0, 1.4, 1.8, 2.4):
    need = next(e for e in range(seams + 1)
                if seams * launch - (seams - e) * handoff > 0)
    net = seams * launch - seams * handoff
    print(f"{handoff:.1f} us   {need} of {seams}      {net:+5.1f} us ({net / full_span:+.1%})")
```

```
handoff  break-even  net if none vanish
1.0 us   0 of 8       +0.5 us (+0.7%)
1.4 us   2 of 8       -2.7 us (-4.0%)
1.8 us   4 of 8       -5.9 us (-8.7%)
2.4 us   5 of 8      -10.7 us (-15.8%)
```

![Grid of microseconds saved by hand-off cost and number of hand-offs eliminated, red where the megakernel loses and green where it wins, split by a staircase line](/imgs/blogs/toward-a-decode-megakernel-6.webp)

In the left column nothing vanishes. At 1.4 µs, the middle of the measured barrier range, the megakernel loses 2.7 µs. To win, two of the eight hand-offs must disappear completely. At 1.8 µs it takes four.

The second entry gives us a check on this. It built a persistent chain with 8 barriers at one token and reported it "about 5% behind separate kernels". The model says between 0.7% ahead and 8.7% behind for that barrier cost. It is a crude model that mixes prices from two teams, but the size agrees.

The same chain *won* at 8 tokens, on that team's early code: 1.17× faster on the one-request verify shape. It lost where the work between barriers was thinnest.

## One launch, one set of resources

The second cost never shows up on a seam. A launch fixes its resources once: threads per block, registers per thread, shared memory, and whether blocks are grouped into clusters. One kernel has to live with one choice.

Registers are the tightest. An SM has 65,536 of them to share. The [expert kernel that ended up in SGLang](https://github.com/sgl-project/sglang/blob/b57aaa8a164e55cb1c982896d6b3d7ac356f7f20/python/sglang/kernels/jit/csrc/muse_spark/moe_w4a16.cuh) runs 384 threads per block, and its math threads want 216 registers each, [as we saw in the winning build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build).

![Register file drawn to scale: 384 threads at 216 registers overflow the 65,536 limit, while giving each warp role its own budget fits](/imgs/blogs/toward-a-decode-megakernel-5.webp)

Give everyone 216 and you need 82,944, which does not fit. The kernel gets away with it because Hopper lets warps give registers back and take them during the run. So 256 math threads hold 216 each, 96 finishing threads hold 72, and what is left covers one loader warp. A megakernel needs a budget like that for each phase, and a safe handover between them.

The other choices conflict too:

- **Clusters.** The winning build's verify attention grouped up to 8 blocks into a cluster so they could swap data directly. Its expert kernel used single blocks. Clusters of 8 can cover at most 128 of the 132 SMs.
- **Shared memory.** That expert kernel claims about 227 KB per SM. Attention wants the same space for keys and values, so you must page it, as Hazy Research did with 13 pages of 16 KiB.

The warning is old. A 2013 ray tracing paper from NVIDIA was titled ["Megakernels Considered Harmful"](https://research.nvidia.com/publication/2013-07_megakernels-considered-harmful-wavefront-path-tracing-gpus). It complained that high register use weakens a GPU's ability to hide memory latency, and that branching between unlike tasks is expensive.

## Why so few teams ship one

**The schedule is not known in advance.** Hazy Research planned every SM's list in Python and reused it for hundreds of passes. Muse Spark picks its experts with a router *inside* the layer, so the biggest block has a different shape on each call. You need [a scheduler that runs on the GPU](/blog/machine-learning/gpu-kernel-engineering/grouped-gemm-under-skewed-routing).

**You lose your profiler.** With nine kernels, a timeline tells you which one is slow. With one, it tells you that your kernel is slow. Hand-built timers can lie: in the second entry, a debug read added a fake 8.4 µs tail.

**Mistakes become hangs.** A missing count makes some SM spin forever.

**Real serving has other GPUs in it.** The challenge replaced every all-reduce with a no-op. In production, the layer stops at least twice to exchange data with seven other GPUs, so a true megakernel needs the network inside it.

## What shipped instead

What shipped was the partial megakernel: a few persistent islands, joined by PDL.

**1. The routed experts became one launch.** SGLang's new kernel runs the gate/up pass, SwiGLU, the down pass, the norm and the weighted sum with one block per SM. Every seam it swallows is of the first two shapes.

**2. Attention swallowed its small neighbors.** The winning serving build put QK-norm, RoPE, the cache write, the verify attention and the gated output norm into [one kernel per layer type](/blog/machine-learning/gpu-kernel-engineering/fusing-qk-norm-rope-and-the-sigmoid-gate-into-attention).

**3. The pooler and router shared a launch.** They read the same input. The first entry measured the union at 1.57 µs faster on a one-token sliding layer, with 71 of 72 paired runs positive. Its lesson: "one node less is worth more than its bytes".

**4. The norms stayed separate.** SGLang still ships the norm and residual boundary as its own kernel. The second entry tried folding this glue into the tail of the matrix multiplies and scored 2.181× against 2.191× without. A row norm needs everyone, so nothing was saved. What did help was making the norm itself a cluster of 8 blocks that add up their partial sums directly, for +2.0%.

There is a middle path as well. NVIDIA's [PDL guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html) notes that a waiting kernel may check each piece of data itself and use it as soon as it is written, before the previous kernel is finished. The second entry adopted a "data-ready handoff" at 9 to 16 tokens and gained about 1% on that load.

How far did this get people? The board's best entry finished at [2.61× over SGLang](https://openkernelchallenge.dev/api/v1/leaderboard/muse_decode_layer) (as of 2026-12-31), or 8,652 µs per step against 22,620. The [byte floor](/blog/machine-learning/gpu-kernel-engineering/one-layer-on-one-h200-where-the-microseconds-go) is about 5,844, so it stopped at roughly 1.5 times the floor. I have not seen its source, so I cannot say how it was built.

## When to fuse, and when to stop

| situation | what I would do |
|---|---|
| The next step can use the value while it is in a register | Fuse. The seam is gone |
| Many small chains, each waiting only on its own input | One persistent kernel, one counter per chain |
| Two jobs with the same input and no dependency | One launch with a shared queue |
| Wide multiply → row norm → wide multiply | Separate kernels with PDL and early weight loads |
| Next kernel can use partial results | PDL plus a readiness check per piece |
| Fixed schedule, one GPU, tiny model, batch of one | A full megakernel can pay off |

My order of work: remove needless operations, tune the largest block, add PDL, build the islands, and only then ask whether the remaining gaps justify one kernel.

[The prefill version of this layer](/blog/machine-learning/gpu-kernel-engineering/prefill-layer-chunked-attention-plus-the-big-gemm) never faces the question. Its kernels run so long that a microsecond at the seam disappears.

## On the board

> **Problem / track:** `muse_decode_layer` (SGLang: 22,620.3 µs per decode step), mostly its two one-request loads. The same partial fusions carried over to the serving track.
>
> **Lever:** remove seams where the data stays in place, and leave the rest to PDL. All eight launches of a nine-kernel layer cost about 8.5 µs at one request. A plain barrier inside a kernel cost 1 to 1.8 µs, so full fusion loses unless several hand-offs vanish. At one request on a sliding layer, each microsecond saved was worth about 0.18% of score.
>
> **Rule fence:** the kernel replayed as a CUDA graph on fresh inputs from a cold L2, so no host sync and no schedule derived from routing on the CPU. Counters had to reset inside the graph. Fusing could not lower precision: BF16 and NVFP4 weights kept their formats, the KV cache stayed FP8, and every key in the window was attended. `prepare()` had 300 seconds, and a run 15 minutes in all, compile time included.
