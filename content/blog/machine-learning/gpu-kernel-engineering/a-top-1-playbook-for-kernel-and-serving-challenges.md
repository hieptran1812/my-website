---
title: "A Top-1 Playbook for Kernel and Serving Challenges"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "An ordered checklist for GPU speed contests, distilled from 43 posts on the Open Kernel Challenge: what to do first, what to skip, how to choose between kernels and system work, and which lessons carry over to GPU MODE and your own server."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "playbook", "llm-serving", "gpu-mode", "performance-optimization", "benchmarking", "profiling", "h200", "sglang"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 13
---

One patch in the [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded) was 957 bytes long. It corrected one wrong argument, ran with a larger cache page, and scored 14% above stock on an 816-billion-parameter server. A quarter of all participants never got past 6%.

That patch did not win anything. The winner scored 4.42 times stock, and nearly every top patch filled the 400 KB limit. But it says something about *order*. The cheap things are worth finding first, because every later measurement is taken on top of them.

This last post of the series is that order: ten steps, each with the evidence behind it and the post that goes deeper.

![Six lanes across 21 days: rules and measurement first, small fixes next, then system changes and kernels side by side, then cleanup, above a row of coins numbered day 1 to day 21](/imgs/blogs/a-top-1-playbook-for-kernel-and-serving-challenges-1.webp)

The diagram above is the mental model. Notice that server work starts on day 4 and kernel work only on day 8, and that the coins at the bottom never stop.

A note on honesty. Contest results come from the organizers' reruns and [public dataset](https://huggingface.co/datasets/paradigmxyz/muse-spark-open-kernel-challenge), as reported in our [post-mortem](/blog/machine-learning/gpu-kernel-engineering/open-kernel-challenge-post-mortem). I did not run these builds. The steps are backed by evidence, but their order is my judgement. Nobody has tested one order against another. Most of these posts were also written after the results were known, so this is hindsight, tidied up.

## The checklist

| # | Step | Done when |
|---:|---|---|
| 1 | Find out what wins | You can say who decides, and on what |
| 2 | Copy the judge | Your ratio tracks theirs, and you know the noise |
| 3 | Fix defaults and small bugs | Every setting has a reason for this hardware |
| 4 | Profile the whole thing | Each millisecond has an owner |
| 5 | Pick targets by share and headroom | You can write down the best possible gain |
| 6 | Remove work before speeding it up | No step repeats or waits without a reason |
| 7 | Write the kernels | The profile shows the limit you chose |
| 8 | Hold the numerical line | Every error you add has a name |
| 9 | Ship it for real | It survives a cold boot and odd sizes |
| 10 | Make it mergeable | A stranger can follow the diff |

## Before you write any code

### 1. Find out what wins

The Open Kernel Challenge had two boards. The one with all the kernels paid nothing. The one that paid asked for a faster *server*, and then maintainers' opinions counted too. The fastest patch, 4.51 in the reruns, finished fourth.

So read the rules as a contract and answer four questions on paper:

- **Which board pays?** Spend your days there.
- **What does the score average?** With a geometric mean, a gain at one request counts as much as the same gain at 256. On the serving track, half the score of a strong patch came from the 32-user run, and about 1% from the single-user run. We show why in [reading the serving score](/blog/machine-learning/gpu-kernel-engineering/throughput-at-fixed-interactivity-reading-the-serving-score).
- **What is forbidden?** The fence decides which ideas exist. Here, weights kept their precision and every key had to be attended.
- **Who has the last word?** If people read the code, readability is part of the score.

### 2. Copy the judge, then measure your noise

Build a local loop that copies the judge's *conditions*: the same image, cold caches, fresh inputs, your version and the baseline in alternating order. [Setting up the lab](/blog/machine-learning/gpu-kernel-engineering/setting-up-the-lab-okc-sglang-image-and-nsight) covers the tools, including how to get far without the target GPU, and [inside the judge](/blog/machine-learning/gpu-kernel-engineering/inside-the-judge-cuda-graph-timing-tolerances-and-reward-hacking) explains what is timed.

Then run the *same* build several times before you test an idea. In the serving reruns, the typical build moved by about 0.8% from run to run. At that noise, one run of each build cannot show a gain below about 2.2%. A 1% gain needs 11 runs of each. The arithmetic is in [iterating with one scored run per day](/blog/machine-learning/gpu-kernel-engineering/iterating-with-one-scored-run-per-day).

Two habits follow. Submit something every day, because unused runs do not roll over. And never let the scoreboard decide between two close ideas.

## Look for the cheap wins

### 3. Fix defaults and small bugs

![Patch size on a log scale against score: a 957 byte fix at 1.14x and a 2 KB settings patch at 1.15x on the left, the ten prize winners between 3.31x and 4.51x near the 400 KB limit](/imgs/blogs/a-top-1-playbook-for-kernel-and-serving-challenges-3.webp)

Look at the two points on the left. The 957-byte fix, sent with one changed launch flag, scored 1.14. A 2,004-byte patch changed the cache split between long-context and short-context layers, plus the cache page size, and scored 1.15. The median participant's best was 1.42.

Defaults are tuned for someone else's machine. SGLang's cache split was chosen for a GPU with 288 GB, and an H200 has 141 GB. Of the top 30 public entries, 25 changed that one flag. So ask of every setting: which hardware was this picked for? The [cache post](/blog/machine-learning/gpu-kernel-engineering/radix-and-hierarchical-cache-for-multi-turn-agents) works through that example.

Then read the baseline for mistakes and closed doors. Several fused code paths were already in SGLang but switched off for Hopper. Our walks through [SGLang's request path](/blog/machine-learning/gpu-kernel-engineering/sglang-at-the-pinned-commit-from-scheduler-to-kernel), its [attention kernel](/blog/machine-learning/gpu-kernel-engineering/inside-fa3-and-sglangs-attention-baseline) and [Marlin](/blog/machine-learning/gpu-kernel-engineering/marlin-w4a16-anatomy) were meant for that kind of reading.

### 4. Profile the whole thing first

![Four nested frames zooming from the server to one step, one layer and one kernel, with a wedge linking each highlighted piece to the next frame](/imgs/blogs/a-top-1-playbook-for-kernel-and-serving-challenges-2.webp)

Zoom in one level at a time, and don't skip the first two. That is where this series went wrong. We drew the model as a strip of kernels on one GPU, planned 27 posts on kernels and 6 on serving, and never planned one on two of the four changes most top patches shared: splitting prefill across GPUs, and drafting while a prompt is being read.

The organizers' profile shows the cost of that view. The parts covered by the five kernel problems took about half of the server's time. Make them free and the server is twice as fast. The winner was at 4.42.

At the server level the question is *who is waiting for whom?* Prompts wait in line, GPUs wait at an all-reduce, and everything waits for a Python scheduler. Only below that does a [layer budget](/blog/machine-learning/gpu-kernel-engineering/one-layer-on-one-h200-where-the-microseconds-go) help, and below that an [Nsight Compute profile](/blog/machine-learning/gpu-kernel-engineering/reading-an-nsight-compute-profile).

## Choose, then cut

### 5. Pick targets by share and headroom

Two numbers decide whether a block deserves your week. *Share* is its part of the total time. *Headroom* is how far it sits above the hardware floor, which is the time to move its bytes or do its math, whichever is longer.

You need both. Attention had the most headroom in the decode layer, 6.73 times, and still could not matter much, because it was 16.7% of the time. Here is the triage as a scratch file. The second half checks whether the method carries over to a different contest.

```python
# Illustrative. Where should the next week go, and how far can it take you?
def whole(share, block_speedup):               # Amdahl: one block faster, rest unchanged
    return 1 / (1 - share + share / block_speedup)

# (share of SGLang's decode layer, SGLang time / hardware floor)
blocks = {"experts": (0.595, 4.40), "projections": (0.214, 2.02), "attention": (0.167, 6.73)}
print("halfway to the limit (square root) -> whole layer")
for name, (share, room) in blocks.items():
    reach = room ** 0.5
    print(f"  {name:12s}{reach:.2f}x -> {whole(share, reach):.2f}x")

# GPU MODE's NVFP4 GEMM: published floors (us) for M x N x K on a B200
print("bytes per published microsecond")
for m, n, k, floor_us in [(128, 7168, 16384, 8.994), (128, 4096, 7168, 2.354), (128, 7168, 2048, 1.333)]:
    nvfp4 = 0.5 + 1 / 16                       # 4-bit code, plus one scale byte per 16
    moved = (m * k + n * k) * nvfp4 + m * n * 2  # read A and B, write FP16 C
    print(f"  {m}x{n}x{k}: {moved / 1e6:5.2f} MB / {floor_us} us = {moved / floor_us / 1e6:.2f} TB/s")
```

`python3 -I` prints:

```console
halfway to the limit (square root) -> whole layer
  experts     2.10x -> 1.45x
  projections 1.42x -> 1.07x
  attention   2.59x -> 1.11x
bytes per published microsecond
  128x7168x16384: 69.07 MB / 8.994 us = 7.68 TB/s
  128x4096x7168: 18.08 MB / 2.354 us = 7.68 TB/s
  128x7168x2048: 10.24 MB / 1.333 us = 7.68 TB/s
```

The experts win by a wide margin, and that was the right call: the best expert kernel in the reruns was worth 1.62 times on the layer by itself. The square root is only a way to say "equally ambitious everywhere". Put in your own guess.

![Bytes moved against published floor time for three GPU MODE problem shapes, all sitting on one straight line of 7.68 TB/s from the origin](/imgs/blogs/a-top-1-playbook-for-kernel-and-serving-challenges-4.webp)

The second half is the pleasant surprise. GPU MODE published "speed of light" times for its [NVFP4 matrix multiply problem](https://github.com/gpu-mode/reference-kernels/blob/main/problems/nvidia/nvfp4_gemm/task.yml) on a Blackwell B200. Divide bytes by time and all three shapes give the same 7.68 TB/s. That is 96% of the 8 TB/s per GPU implied by [NVIDIA's DGX page](https://www.nvidia.com/en-us/data-center/dgx-b200/) (64 TB/s across eight). So these big-looking multiplies are limited by reading memory, just like [decode on H200](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops). A faster multiply loop would not help. Keeping the memory bus full would.

Not everything is like that. Our [prefill expert multiply](/blog/machine-learning/gpu-kernel-engineering/the-prefill-grouped-nvfp4-gemm-is-compute-bound) is limited by math. Compute the floor for every shape before you pick a technique.

### 6. Remove work before you speed it up

Much of what the top patches shared is work that stopped happening. Nobody has published what each piece was worth alone, so take this as an order for looking, not a ranking:

- **Repeated work.** Every GPU ran the same dense layers on the same prompt tokens. The top patches gave each GPU a slice. The groundwork is in [communication on one node](/blog/machine-learning/gpu-kernel-engineering/tp8-ep8-communication-on-one-h200-node).
- **Lost work.** Dropping a cached conversation meant recomputing about 78,000 tokens in place of 753.
- **Work done one item at a time.** Copying the cache to the CPU token by token cost real throughput. Joining the copies gave about 14% with 32 conversations, with no kernel involved.
- **Steps that commit too little.** Stock stopped speculating whenever a prompt shared the step. Keeping it on was one of the four shared changes. So was making the drafts better or cheaper: see [prompt lookup](/blog/machine-learning/gpu-kernel-engineering/prompt-lookup-and-ngram-drafting-for-agentic-coding) and [the drafter](/blog/machine-learning/gpu-kernel-engineering/dflash-in-sglang-making-the-drafter-faster-without-changing-it).
- **Launches.** Stock made about 1,600 kernel launches per forward pass. Top patches roughly halved that.

## Then write the kernels

### 7. Go from the big multiply outward

Kernels are still half of the job, and most of this series is about them. A sensible order inside one kernel:

1. **Lay out the weights.** [Repack once](/blog/machine-learning/gpu-kernel-engineering/lossless-weight-repacking-in-prepare), before timing starts, so the hot loop reads each byte once and in order.
2. **Pick a tool you can finish in.** [Triton, TileLang or CUDA](/blog/machine-learning/gpu-kernel-engineering/triton-tilelang-cuda-on-hopper-when-each-wins) depends on what limits you. For full control in Python, we build a multiply in [CuTe DSL](/blog/machine-learning/gpu-kernel-engineering/cute-dsl-a-hopper-gemm-in-python) on top of [CuTe layouts](/blog/machine-learning/gpu-kernel-engineering/cute-layouts-the-mental-model).
3. **Use the whole chip.** Small batches leave most of the GPU idle under stock tiling. The fix is to [cut along K](/blog/machine-learning/gpu-kernel-engineering/skinny-bf16-gemm-on-hopper-split-k-and-stream-k), and for attention to [cut the cache](/blog/machine-learning/gpu-kernel-engineering/flash-decoding-split-kv-for-80k-contexts).
4. **Balance by cost.** Two popular experts can hold 40% of the tokens. [Cut by price, not by expert](/blog/machine-learning/gpu-kernel-engineering/grouped-gemm-under-skewed-routing).
5. **Overlap loading and math.** That is the job of [Hopper's async features](/blog/machine-learning/gpu-kernel-engineering/hopper-sm90-for-kernel-writers-wgmma-tma-clusters) and [producer and consumer warps](/blog/machine-learning/gpu-kernel-engineering/warp-specialization-producer-consumer-pipelines).
6. **Fuse what follows.** Pull the [activation and norm](/blog/machine-learning/gpu-kernel-engineering/fusing-swiglu-post-expert-norm-and-weighted-sum) or [the attention prologue](/blog/machine-learning/gpu-kernel-engineering/fusing-qk-norm-rope-and-the-sigmoid-gate-into-attention) into the kernel that already holds the data.
7. **Hide the launches that remain,** with [PDL](/blog/machine-learning/gpu-kernel-engineering/launch-overhead-pdl-and-cuda-graphs).

Know when to stop fusing. [One giant kernel per layer](/blog/machine-learning/gpu-kernel-engineering/toward-a-decode-megakernel) usually lost on paper, because a barrier inside a kernel cost more than a launch. But don't skip the pieces between the big kernels. On paper, the best separate kernels add up to a layer 2.42 times faster than stock. The best real layer reached 2.56. The difference has to come from [the glue](/blog/machine-learning/gpu-kernel-engineering/glue-kernels-norms-residuals-and-why-they-add-up).

### 8. Hold the numerical line

Rounding differently is engineering. Skipping work because the judge will not notice is not. The kernel track blurred that line often enough that the serving track required lossless patches.

Write down each place your result can differ from the baseline, and why. Watch the parts where a tiny error flips a choice, like [the router](/blog/machine-learning/gpu-kernel-engineering/the-router-is-the-precision-trap). For everything else, see [tolerance budgets](/blog/machine-learning/gpu-kernel-engineering/accumulation-error-and-tolerance-budgets).

## Finish like a maintainer

### 9. Ship it for real

A kernel that wins in a test file still has to boot. It must compile from source on eight processes at once, warm up before the graphs are captured, fit in memory, and behave at sizes nobody listed. [Shipping JIT kernels](/blog/machine-learning/gpu-kernel-engineering/shipping-jit-kernels-into-sglang-without-rebuilding-sgl-kernel) covers the boot part.

Then test a second workload. When the organizers ran the top 30 builds on AgentX, a different set of agent sessions, seven of the 28 that finished were *slower than stock*. The winner's contest build ran out of memory before it could start. Being first and being robust are separate things, and only one of them shows up on the board.

### 10. Make it mergeable

![A drawn pull request page with callouts: the title names the work removed, the text says why it is lossless, the diff is short, the table shows odd sizes with noise, a switch turns the change off](/imgs/blogs/a-top-1-playbook-for-kernel-and-serving-challenges-5.webp)

This page is worth drafting *before* the final week. If you cannot fill in the first paragraph, you do not yet know why the change is faster. The switch does double duty: it lets a maintainer turn your change off, and it lets you find the bad idea in a bundle of eight with three tests.

Keep the maintainers' question in view the whole time: could this be merged? The winner had a large patch merged into SGLang five days before the results. The organizers have not said why any entry placed where it did, so I can't claim that decided it. It is still the best habit on this list, since the code outlives the contest. [Real speedups vs gaming the judge](/blog/machine-learning/gpu-kernel-engineering/real-speedups-vs-gaming-the-judge) has a self-audit to run first.

## Does this carry over?

![An open suitcase packed with a stopwatch, a ruler, scissors and a checklist, beside a pile left on the floor: a cache dial, tile sizes, a hardware tag and a calendar](/imgs/blogs/a-top-1-playbook-for-kernel-and-serving-challenges-6.webp)

Pack the method and leave the settings. A cache ratio of 0.09 was right for one model on one GPU with one kind of traffic.

[GPU MODE](https://github.com/gpu-mode/reference-kernels) runs the best-known open kernel contests, and the Open Kernel Challenge's judge started from its code. Here is how the steps map onto its past contests, going by the public problem files:

| Contest | What it asked | Steps that matter most |
|---|---|---|
| [Blackwell NVFP4](https://github.com/gpu-mode/reference-kernels/blob/main/problems/nvidia.yaml), to early 2026 | Four matrix kernels in a new 4-bit format | 5 and 7. The floors were published, so start there |
| [AMD Distributed](https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd_distributed.yaml), 2025 | Multiplies plus communication across 8 MI300s | 4 and 6. Waiting is part of the kernel |
| [AMD MI355X](https://github.com/gpu-mode/reference-kernels/blob/main/problems/amd_202602.yaml), 2026 | MXFP4 multiply, mixture of experts, latent attention | 5, 7, 8. New chip, so redo every floor |

Two differences to respect. A single-kernel contest has no scheduler or cache to fix, so steps 3 and 6 shrink and step 7 is most of your time. And on another vendor's chip, the Hopper posts turn into questions rather than answers. *What moves data without blocking the math? What is the cost of one launch?*

## Case studies: four ways to misread a board

### 1. Reading a kernel rank as a server rank

DongyunZou won the serving track after finishing 63rd on the kernel board. Across 137 people, whole-layer kernel speed and serving score had a rank correlation of 0.73. Good kernel work helps you get close. It does not finish the job.

### 2. Reading a component as the whole

The best attention kernel reached 3.18 times stock. On a full layer that is worth 1.13. If you had chosen your target by the most impressive speedup, you would have picked it over the experts, which reached "only" 2.80 and were worth 1.62.

### 3. Reading one workload as every workload

The entry ranked 22nd on contest speed was the *best* of all on AgentX, at 2.94 times stock. Over the builds that finished, the two scores had almost no correlation. If your own users look like neither test, trust neither ranking.

### 4. Reading this series as a forecast

Our October advice got the biggest target right, along with fusing across operations and putting the server ahead of the kernel board. It was wrong about how final places would be decided, and its plan leaned far too heavily on kernels. The [post-mortem](/blog/machine-learning/gpu-kernel-engineering/open-kernel-challenge-post-mortem) has the full scorecard. When you read advice about a contest, ours included, check whether it was written before or after the results.

## When to use this playbook, and when not to

**Use it when** you have a fixed baseline, a number to beat and a few weeks. It works as well for your own server as for a contest, and there you get to skip the submission limits.

**Shorten it when** time is tight. With two days, do steps 1 to 4 and stop. A correct profile and a few fixed defaults can beat a half-finished kernel.

**Don't use it when** nobody is waiting for the speed. If the server is mostly idle, or the answer quality is the real complaint, a faster kernel solves a problem you don't have.

If you are starting from the beginning, go back to [the challenge, decoded](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded) and then [the model](/blog/machine-learning/gpu-kernel-engineering/muse-spark-open-for-kernel-engineers). To see the ideas together in one codebase, read the [teardown of the winning build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build).

## On the board

> **Problem / track:** all of them, and the next contest too. Both tracks here are closed.
>
> **Lever:** order. Rules, noise, defaults, whole-system profile, share times headroom, removed work, kernels, then a patch someone else can merge.
>
> **Rule fence:** lossless changes, readable source, nothing special-cased to the scored shapes or loads, no work hidden outside the timed calls. Read the next contest's own list too, because this is the part that will differ.
