---
title: "SGLang at the Pinned Commit: From Scheduler to Kernel"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "Follow one agent turn through the exact SGLang commit the Open Kernel Challenge judged: the overlap scheduler, the DFlash step, the CUDA graph runner, the fused paths an H200 never takes, and the few places where a faster kernel can plug in."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "sglang", "h200", "cuda-graphs", "speculative-decoding", "overlap-scheduling", "mixture-of-experts", "muse-spark-open", "llm-serving"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 13
---

You have written a kernel that beats SGLang's by 2×. You drop it into the server, launch, and tokens per second do not move. Nothing crashed. The kernel is correct. It just never ran, or it ran in a place where nobody was waiting for it.

The [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded) ended with a serving track: change SGLang, serve Muse Spark Open on eight H200s, get scored on the whole server. To use a fast kernel there, you had to know the road from an HTTP request down to a launch on the GPU. Let's walk it once, file by file.

![One 220-token turn at four zoom levels: 55 steps, two graph replays per step, 62 layers per verify replay, and the blocks of one layer](/imgs/blogs/sglang-at-the-pinned-commit-from-scheduler-to-kernel-1.webp)

The diagram above is the mental model. Think of a set of gears. The outer gear turns once per request, the inner gear thousands of times. The published workload used 220-token turns. If each step keeps 4 tokens (my round number, not a measurement), a turn takes 55 steps, and each step runs 62 layers. One microsecond saved in the scheduler loop is worth 55 µs per turn. One microsecond saved in every layer is worth ${55 \times 62 = 3{,}410}$ µs.

## Which commit, exactly

The challenge changed its mind about this, so check before you copy a line number.

When the rules were first published in October 2026, the serving track was pinned to [`a55ab7d5`](https://github.com/sgl-project/sglang/commit/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f), the day-0 commit that added Muse Spark Open. The [final serving spec](https://openkernelchallenge.dev/api/v1/serving) (read 2026-12-31) pins [`297e54fd`](https://github.com/sgl-project/sglang/commit/297e54fd105e974cdf401e5b4d20253a22c16f90), the v0.5.23 release. The patch limit went from 720 KB to 400 KB at the same time.

I read both trees. The design is the same, but the Muse files moved. **Every path and line number below is from `297e54fd`**, relative to `python/sglang/`. This is source reading; I did not run the server.

The launch flags that shape everything:

| Flag | What it decides |
| --- | --- |
| `--tp-size 8 --ep-size 8` | One process per GPU. Each holds 1/8 of the attention heads and 32 of 256 experts |
| `--moe-runner-backend marlin` | Which expert kernels run |
| `--speculative-algorithm DFLASH`, 8 draft tokens | Every decode step is a draft plus an 8-row check |
| `--cuda-graph-max-bs-decode 32` | How many graph sizes get captured |
| `--chunked-prefill-size 16384` | Long prompts are cut into pieces this long |

## From HTTP to a batch

A tokenizer process turns text into ids and pushes them over a ZMQ socket. Eight scheduler processes, one per GPU, receive the same requests, because all eight must build the same batch in the same order. If two GPUs disagree about who is in the batch, the next all-reduce hangs.

Then `get_next_batch_to_run` ([`srt/managers/scheduler.py:3894`](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/managers/scheduler.py#L3894)) picks what to run. Its default policy fits in two lines:

1. If a waiting request can start, run a **prefill** batch.
2. Otherwise, run one **decode** step for everyone already running.

Prefill goes first. That keeps time to first token low, but every prefill makes all running users wait. There is a switch, `prefill_decode_interval`, that forces some decode steps between prefills, and it is off by default. How many of the prompt's tokens need prefill at all is up to the [radix and hierarchical cache](/blog/machine-learning/gpu-kernel-engineering/radix-and-hierarchical-cache-for-multi-turn-agents).

## The loop: one step ahead of itself

A simple server would plan a step, launch it, wait for the tokens, then plan the next. While the CPU plans, the GPU sits idle. SGLang avoids that with **overlap scheduling**, in `event_loop_overlap` (`scheduler.py:2061`).

It works like a kitchen that preps the next order before the current plate leaves. Without its special cases, the loop is:

```python
# Condensed from Scheduler.event_loop_overlap; special cases removed.
while True:
    self.ingest_requests()
    plan = self.get_next_batch_to_run(self.running_batch, self.last_batch)
    batch = plan.batch_to_run
    if batch:
        result = self.run_batch(batch)              # queue GPU work, do not wait
        self.result_queue.append((batch.copy(), result))
    if self.last_batch:
        old_batch, old_result = self.result_queue.popleft()
        self.process_batch_result(old_batch, old_result)   # wait for step N-1
    self.last_batch = batch
```

![Two lanes over time: the GPU runs steps back to back while the CPU plans and launches the next step, then waits and reads the previous result](/imgs/blogs/sglang-at-the-pinned-commit-from-scheduler-to-kernel-2.webp)

Look at the order. Step N is launched **before** the result of step N-1 is read. But step N needs the last token of step N-1 as its input. How can you launch with an input you do not have?

You leave a note saying where it will be. The new token never has to visit the CPU. The GPU writes it, along with each request's new length, into a small table called the `FutureMap` (`srt/managers/overlap_utils.py`). Step N, running on the same GPU stream, reads the table. By the time its first kernel starts, the values are there. A copy also travels to the CPU on a separate stream, for finishing requests and streaming text out.

Three consequences matter to a kernel author.

**The CPU has a deadline, and your kernel sets it.** All host work for one step must fit inside one GPU step, or the GPU goes idle. Here is a rough size for that window, from the challenge's own whole-layer floors: the fastest possible time given memory bandwidth and compute. The model has 46 sliding-window layers and 16 full-attention ones.

| Requests | Sliding layer | Full layer | 62 layers at the floor |
| --- | --- | --- | --- |
| 1 | 62.3 µs | 66.4 µs | 3.93 ms |
| 16 | 126.6 µs | 188.7 µs | 8.84 ms |
| 32 | 143.8 µs | 267.2 µs | 10.89 ms |

The last column is ${46 \times \text{sliding} + 16 \times \text{full}}$. It leaves out the drafter, the output head and communication, so a real step is longer. The lesson still holds: every kernel you speed up shrinks the window, and Python that used to be hidden starts to show.

**A late result costs an extra step.** The CPU learns that a request finished only after launching it again. The extra result is thrown away. This version tries to avoid that: `_reqs_finishing_inflight` drops a request if one more token would complete it. But a speculative step can keep up to 8 tokens, and the check counts just one. A request that is 5 tokens from its limit can still ride along once for nothing.

**One blocking call kills the overlap.** A stray `.item()` inside a layer makes the CPU wait for the GPU in the middle of the launch.

## What one step contains

With DFlash on, no step ever computes one token for one request. `DFlashWorkerV2.forward_batch_generation` ([`srt/speculative/dflash_worker_v2.py:2336`](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/speculative/dflash_worker_v2.py#L2336)) runs this sequence:

![Four frames of one eight-cell block: prepared with one real token, filled with seven guesses, checked by the target, and cut to four kept tokens](/imgs/blogs/sglang-at-the-pinned-commit-from-scheduler-to-kernel-3.webp)

1. **Prepare.** Build a block of 8 positions per request: the last real token, then 7 blanks.
2. **Draft.** Replay the drafter's CUDA graph. It fills all 7 blanks in one pass.
3. **Verify.** Replay the big model's graph on all 8 rows at once.
4. **Accept.** Find the longest prefix of guesses the big model agrees with, and add one token of its own.
5. **Publish.** Write the new lengths into the `FutureMap`. The code calls this hook in the middle of the step on purpose, so the next step can start preparing early.
6. **Append.** Feed the big model's hidden states into the drafter's KV cache.

In the picture, 3 guesses were right, so 4 tokens come out of one pass through the big model.

For kernel work the key number is the row count: **requests × 8**. The smallest batch your target kernel sees in decode is 8 rows, not 1. The kernel track scored one-row decode shapes too, but in the judged server that shape does not appear in the verify pass. [Eight-token verify attention](/blog/machine-learning/gpu-kernel-engineering/speculative-verify-blocks-8-token-causal-decode-attention) covers what the change means for attention. Separate posts cover [the drafter](/blog/machine-learning/gpu-kernel-engineering/dflash-in-sglang-making-the-drafter-faster-without-changing-it) and [drafting by copying from the prompt](/blog/machine-learning/gpu-kernel-engineering/prompt-lookup-and-ngram-drafting-for-agentic-coding).

## The graph runner: twenty frozen programs

Steps 2 and 3 are **replays**. At startup, `DecodeCudaGraphRunner` (`srt/model_executor/runner/decode_cuda_graph_runner.py`) runs the model's Python once per batch size and records every kernel launch. After that, serving a step means copying the inputs into fixed buffers and calling `replay()`. A CUDA graph is a player piano roll: punched once, played many times.

Which sizes get punched? For speculative decoding: 1 to 8, then every second number up to 32. This small script re-states that rule, together with one choice the expert code makes:

```python
# Illustrative. Re-states two choices SGLang makes once per captured graph.
MAX_BS, BLOCK = 32, 8                  # --cuda-graph-max-bs-decode, draft block
TOP_K, LOCAL_EXPERTS = 8, 32           # routes per token, experts per GPU (EP8)

sizes = [*range(1, 9), *range(10, 33, 2)]      # speculative decoding branch

def graph_for(requests):
    """Smallest captured size that fits; None means the eager path."""
    return next((s for s in sizes if s >= requests), None)

def marlin_block(rows):
    """The Python loop in _marlin_expert_outputs, run at capture time."""
    for block in (8, 16, 32, 48, 64):
        if rows * TOP_K / LOCAL_EXPERTS / block < 0.9:
            break
    return block

print(len(sizes), "graphs per model")
for requests in (1, 4, 9, 16, 31, 32, 33):
    size = graph_for(requests)
    if size is None:
        print(f"{requests:2d} requests -> eager")
        continue
    rows, wasted = size * BLOCK, (size - requests) * BLOCK
    print(f"{requests:2d} requests -> graph {size:2d}: {rows:3d} rows, "
          f"{wasted} wasted, Marlin block {marlin_block(rows)}")
```

```console
20 graphs per model
 1 requests -> graph  1:   8 rows, 0 wasted, Marlin block 8
 4 requests -> graph  4:  32 rows, 0 wasted, Marlin block 16
 9 requests -> graph 10:  80 rows, 8 wasted, Marlin block 32
16 requests -> graph 16: 128 rows, 0 wasted, Marlin block 48
31 requests -> graph 32: 256 rows, 8 wasted, Marlin block 64
32 requests -> graph 32: 256 rows, 0 wasted, Marlin block 64
33 requests -> eager
```

![Staircase of cells for 1 to 32 running requests, with an amber padded cell on every odd size above 8 and green dots on the judged loads](/imgs/blogs/sglang-at-the-pinned-commit-from-scheduler-to-kernel-4.webp)

The judged loads (1, 4, 16 and 32 users) all land on an exact graph. Odd sizes above 8 carry one padded request. At 9 requests that is 11% extra rows. Users come and go, so a 32-user load also spends time at 31 and 29.

The bigger point is what the roll freezes. The `if` statements in the layer code ran **at capture**, once per size. Ask for the batch size in Python and you get the graph's size, a constant. Ask about the *contents* of a tensor and you either stall or bake in the answer for the warm-up data. That is why the rules said a kernel had to be capturable.

Freezing also has an upside. Each of the 20 graphs can hold a different kernel, chosen by plain Python, at no cost when serving. A patch can carry one attention kernel for 8 rows and another for 256.

**Prefill is different.** Its default is a *breakable* graph: the recording is cut at every attention call, which then runs normally from Python. A 753-token turn is padded to the 768-token graph. So prefill attention pays launch overhead that verify attention does not, and may still branch on real lengths. [The prefill layer](/blog/machine-learning/gpu-kernel-engineering/prefill-layer-chunked-attention-plus-the-big-gemm) has kernels long enough to hide it.

## Inside the layer: the fast paths that never fire

Now we are inside one replay, in `MuseSpark1xDecoderLayer.forward` (`srt/models/muse_spark.py:1009`). The order is the one from [the layer strip](/blog/machine-learning/gpu-kernel-engineering/one-layer-on-one-h200-where-the-microseconds-go): attention, a norm, router and experts, another norm.

What surprised me is how much of the speed work here is switched off on an H200. The code ships many fused kernels, each behind a check, and most checks ask for the next generation of GPU.

![Grid of nine fused paths against two batch sizes on H200: five are skipped at both, two are taken at one size only, two are always taken](/imgs/blogs/sglang-at-the-pinned-commit-from-scheduler-to-kernel-5.webp)

The upper half is dark:

- **Experts' last step fused with the all-reduce.** The constructor tests `get_device_capability()[0] != 10`. On Hopper that is 9, so the server logs a warning and uses separate kernels.
- **All-gather fused with the norm.** Needs thread-block clusters in a form this code enables only from version 10 up.
- **Pooler fused with its all-gather.** The check asks for capability `(10, 3)` exactly.
- **QK norm fused with the KV cache write.** Only if the attention backend is TRT-LLM's. On Hopper the default is FlashAttention-3, so the write is a separate launch.
- **A hand-written Hopper GEMV.** It exists, but needs a launch flag and exactly one row. Verify never has one row.

Two paths depend on size. Up to 8 rows, the unpooler computes only this GPU's slice and gathers the rest. That is the one-user graph only. Above 8 rows, the [FP32 router](/blog/machine-learning/gpu-kernel-engineering/the-router-is-the-precision-trap) is split into two BF16 multiplies, and this one really is Hopper-only.

So "stock SGLang" on this board meant something specific: a model tuned for Blackwell, running its fallback path. That is why porting a fusion that already existed one generation up was a sensible first patch.

### The experts

`_forward_experts` (line 771) puts the router on a **side stream**, so routing overlaps the pooler. Then, because the flag says `marlin`, `MuseSpark1xFp4Experts.forward` returns early into `_forward_marlin`. Inside are five stages: sort the rows by expert, first GEMM, SwiGLU, second GEMM, then norm and weighted sum.

If you write a new expert kernel, this is the function to replace. One free gift: the router already packs each row's expert ids and weights into a compact tensor for the TRT-LLM path. The Marlin path receives it and never looks at it. The GEMM itself is taken apart in [Marlin W4A16 anatomy](/blog/machine-learning/gpu-kernel-engineering/marlin-w4a16-anatomy).

### The attention

`RadixAttention` calls the backend, and here the name of the mode matters. A verify batch is not "decode" to the backend. `AttentionBackend.forward` sends plain decode to `forward_decode` and everything else to `forward_extend`. Verify therefore takes the **prefill** entry point. If you patch `forward_decode` in [the FA3 backend](/blog/machine-learning/gpu-kernel-engineering/inside-fa3-and-sglangs-attention-baseline), the server never calls your code.

## Where a patch can plug in

The rules let a patch touch `python/sglang/` but not `model_loader/`, and only source files. Nothing prebuilt gets rebuilt. That splits the kernels into two groups.

![One verify layer drawn to scale in microseconds, 37.3 editable and 29.1 prebuilt, with experts in the editable color and dense projections and attention in the prebuilt color](/imgs/blogs/sglang-at-the-pinned-commit-from-scheduler-to-kernel-6.webp)

The Marlin expert kernel ships as a `.cuh` file inside the tree and is compiled when the server starts. You can edit it. FlashAttention-3 lives in the separate `sgl-kernel` binary, and the dense GEMMs go to cuBLAS. You cannot edit those, but you can stop calling them. The strip uses the challenge's floors for one request. The widest block is one you can open.

| What you want to change | Where it goes in |
| --- | --- |
| A kernel's body | `kernels/jit/csrc/*.cuh`, compiled at startup through `load_jit` |
| Which kernel runs for a shape | The Python `if` in the layer. Runs at capture, free afterwards |
| Weight format | `process_weights_after_loading` in `muse_spark_nvfp4_moe.py`. Not the loader |
| Scratch memory that must exist before capture | The `prepare_before_cuda_graph_capture` hook on the model |
| Defaults for this model only | `srt/arg_groups/muse_spark_hook.py` |
| Accept rule, draft plumbing | `dflash_worker_v2.py`, between the two replays |
| Batch policy | `get_next_batch_to_run`, on all eight ranks alike |

Weight repacking has a home because Marlin already does it: the stock code builds its own layout after loading, then deletes the originals. A [new lossless layout](/blog/machine-learning/gpu-kernel-engineering/lossless-weight-repacking-in-prepare) can do the same. Scratch buffers have to exist early because a captured graph stores raw addresses. Free the buffer and the graph still writes there.

Does this map match what people did? We can check against code that was merged. [PR #52182](https://github.com/sgl-project/sglang/pull/52182), the Hopper path that came out of the winning entry, landed on 2026-12-03 (UTC). It adds new `.cuh` files for the experts, the verify attention and the prefill attention, a Python wrapper for each, and edits in `muse_spark.py`, the weight-processing file and the model hook. It does not touch `scheduler.py`. What those kernels do is in [the teardown of the winning build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build).

## Four ways a good kernel changes nothing

These follow from the code above; they are not incidents I observed.

**1. The wrong door.** You patched decode attention, but the server only calls the extend path. Or your kernel is guarded by "one row", and the smallest verify has eight. Before measuring speed, prove the code runs: raise an exception in the new branch and start the server. If it boots and serves happily, you were never called.

**2. Frozen on the wrong branch.** You choose between two kernels by looking at real sequence lengths. During capture those lengths are filler values, so the graph records one branch for good. The fix is to choose on shapes, which are fixed per graph, and let the kernel itself read lengths on the GPU.

**3. Ranks that disagree.** Your fused kernel falls back when some local condition fails, say too little free memory on one GPU. Seven ranks enter the fused all-reduce and one enters the stock version. Nothing errors; the server just stops. Any choice that changes a collective must depend only on things all [eight GPUs](/blog/machine-learning/gpu-kernel-engineering/tp8-ep8-communication-on-one-h200-node) share. The code warns about exactly this: "All TP ranks must select the same reduction owner."

**4. Faster, but nobody waits for it.** The router runs on a side stream while the pooler runs on the main one. Speed up the router when the pooler is the longer of the two, and the layer finishes at the same moment. Only the longest path counts.

## When to work at which level

| If this is true | Work here |
| --- | --- |
| A kernel is far from its bandwidth floor | The kernel. It is paid thousands of times per turn |
| Many short kernels with gaps between them | [Fusion or dependent launch](/blog/machine-learning/gpu-kernel-engineering/launch-overhead-pdl-and-cuda-graphs) inside the graph |
| The GPU is idle between replays | The eager glue in the DFlash worker, then the scheduler's Python |
| Users stall when new turns arrive | Prefill speed first, then the prefill-first rule |
| Few guesses are accepted | Not a kernel problem. Look at drafting |

My order would be: trace one step, find the longest path, and only then open a `.cuh` file.

## On the board

> **Problem / track:** the serving track, 8×H200, scored on the whole server. All five kernel problems lead here: each one is a block inside the verify or prefill pass.
>
> **Lever:** put the kernel on the path that is really called. In the judged setup, decode meant 8 to 256 verify rows, 20 captured graphs, FA3's extend entry point and `_forward_marlin`. Several fused paths already in the tree were off on Hopper, so enabling an equivalent there was open ground.
>
> **Rule fence:** source files under `python/sglang/` only, nothing in `model_loader/`, at most 400 KB in the final rules, no rebuilt binaries. Lossless: no lower precision and no skipped work beyond stock. At most 2 GB more memory per GPU, and time to first token within 2× of stock at each load. Nothing special-cased to the judged loads, so a graph built only for 4, 16 and 32 users would have been out of bounds.
