---
title: "DFlash in SGLang: Making the Drafter Faster Without Changing It"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "The Open Kernel Challenge froze the drafter's weights but not its runtime. Weighing one DFlash step from the checkpoint shows two matrices that every GPU reads in full, what splitting them saves, and why one more accepted token is still worth far more."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "speculative-decoding", "dflash", "sglang", "h200", "tensor-parallelism", "llm-inference", "cuda-graphs", "muse-spark-open"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: false
readTime: 14
---

The serving track of the Open Kernel Challenge was announced with an unusual rule about the small model that guesses ahead of the big one: "The drafter is DFlash with its released weights. You can make it run faster, but not change, retrain or replace it."

The final rules said it more broadly: patches had to be lossless, and the drafter's path was a fixed flag. So training a better drafter was off the table. You could only make the same guesses arrive sooner.

That raises two questions. Where does the drafter spend its time? And how much is a faster drafter worth? A pencil can answer both, from the published checkpoint and SGLang's source at `a55ab7d5`, the originally announced base.

![Four frames of one DFlash step: a known token followed by seven blanks, all blanks filled in one pass, all rows graded in one pass, then five tokens committed](/imgs/blogs/dflash-in-sglang-making-the-drafter-faster-without-changing-it-1.webp)

The diagram above is the mental model. Picture a student who fills in a whole line of a form at once, and a teacher who marks the whole line at once. The student writes seven words. The teacher keeps everything up to the first mistake, writes the correct word there, and hands the form back.

The student is cheap, but not free. The teacher can't start until the student is done.

## 1. What one step runs

**Rule of thumb: read the loop before you optimize a kernel in it. Some of the drafter's work happens after the check, not before it.**

Most speculative decoders draft one token at a time, so seven drafts mean seven passes. DFlash fills all seven blanks in one pass. How it learns to do that is covered in [the DFlash post](/blog/machine-learning/large-language-model/dflash-block-diffusion-speculative-decoding) and [the DFlash v1 and v2 paper read](/blog/paper-reading/large-language-model/dflash-block-diffusion-drafter-v1-v2). Here we only care about what the GPU runs.

[The released drafter](https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2) has 5 layers, each 8,192 numbers wide. It looks back over 2,048 tokens. It has no output layer of its own and borrows the big model's.

[SGLang's DFlash worker](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/srt/speculative/dflash_worker_v2.py) runs one step in this order:

| Phase | What happens | Rows per request |
|---|---|---|
| Prepare | Put the known token first, fill 7 slots with a mask token | 8 |
| Draft | 5 layers: attention, MLP, and a small convolution around each | 8 |
| Pick | Score the vocabulary, keep 16 candidates per slot, walk one path through them | 7 |
| Verify | The 62-layer target model scores the block | 8 |
| Accept | Keep the matching prefix plus one token from the target | 8 |
| Feed back | Turn the target's hidden states into cache entries for the drafter | 8 |

The last row is easy to miss. The drafter does not remember the text by itself. Its memory is built from the target's thoughts: hidden states from target layers 1, 16, 30, 44 and 59 are glued together, giving 40,960 numbers per token, then squeezed back to 8,192 by one matrix called `fc`. Each drafter layer turns the result into a key and a value.

So "the drafter's time" has two parts: a pass before the check, and a feedback job after it. Both sit on the path to the next token.

## 2. Weigh the drafter

**Rule of thumb: at small batch sizes, a layer costs as many microseconds as its weights take to read. Add up the bytes per GPU, not per model.**

The checkpoint is 9.77 GB. Spread evenly over 8 GPUs, that would be 1.22 GB each. SGLang does not spread it evenly.

It splits the attention and MLP weights, because those use its parallel linear layers. But [the model file](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/srt/models/dflash.py) builds `fc` and the convolution's coefficient matrix as plain linear layers. Plain means every GPU holds the full matrix, reads the full matrix, and computes the same answer as its seven neighbours.

![Megabytes of weights each GPU reads per step in stock SGLang and after splitting: fc falls from 671 to 84 and the convolution coefficients from 336 to 42](/imgs/blogs/dflash-in-sglang-making-the-drafter-faster-without-changing-it-2.webp)

Look at the second pair of bars. `fc` is one matrix, outside the layers, with 7% of the drafter's parameters. Yet it is the largest single read any GPU makes in the whole drafting job: 671 MB, against 214 MB for one full layer of attention and MLP.

This script turns those bytes into the fastest time an [H200](https://www.nvidia.com/en-us/data-center/h200/) could manage, using 4.8 TB/s of memory and about 989 TFLOPS of dense BF16 math. The method is the one from [the decode roofline post](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops). I ran it, and the output is real, but it prints limits, not benchmarks:

```python
# Runs on a CPU. Floors for one DFlash step on ONE of 8 GPUs, from the
# checkpoint's tensor shapes. Real kernels are slower; no kernel is faster.
BW, FLOPS, GPUS = 4.8e12, 989e12, 8          # H200: bytes/s, dense BF16 FLOP/s
H, FFN, V = 8192, 28672, 202048

qkvo = 2 * H * H + 2 * 1024 * H              # q, o, k, v for one layer
mlp = 3 * H * FFN                            # gate, up, down
jobs = {                                     # name: (params in full, rows per request)
    "attention + MLP": (5 * (qkvo + mlp), 8),
    "conv coefficients": (10 * 2048 * H, 8),
    "target's LM head": (V * H, 7),          # slot 0 is known, so 7 rows
    "fc (feedback)": (5 * H * H, 8),
}

def floors(users, sharded):
    out = {}
    for name, (params, rows) in jobs.items():
        mine = params / GPUS if name in sharded else params
        load = 2 * mine / BW                          # BF16 = 2 bytes
        math = 2 * mine * rows * users / FLOPS        # multiply + add
        out[name] = max(load, math) * 1e6
    return out

stock = {"attention + MLP", "target's LM head"}
for name, (params, _) in jobs.items():
    share = params / GPUS if name in stock else params
    print(f"{name:18s} {params/1e6:7.1f}M params, {2*share/1e6:7.1f} MB per GPU")

for users in (1, 16, 32):
    a, b = floors(users, stock), floors(users, set(jobs))
    row = "  ".join(f"{k.split()[0]} {v:.0f}" for k, v in a.items())
    print(f"{users:2d} users | {row} | total {sum(a.values()):.0f} us"
          f" -> {sum(b.values()):.0f} us with all four split")
```

```console
attention + MLP     4278.2M params,  1069.5 MB per GPU
conv coefficients    167.8M params,   335.5 MB per GPU
target's LM head    1655.2M params,   413.8 MB per GPU
fc (feedback)        335.5M params,   671.1 MB per GPU
 1 users | attention 223  conv 70  target's 86  fc 140 | total 519 us -> 335 us with all four split
16 users | attention 223  conv 70  target's 86  fc 140 | total 519 us -> 335 us with all four split
32 users | attention 277  conv 87  target's 94  fc 174 | total 631 us -> 403 us with all four split
```

Two things stand out.

**The number barely depends on users.** Going from 1 to 16 users costs nothing on paper, because the weights are read once however many rows use them. At 32 users there are 256 rows, and math finally becomes the slower side.

**The feedback job is over a quarter of it.** `fc` alone is 140 of 519 µs. A profile that only looks at the draft pass would miss it.

One pass over the layers, the coefficients and the output head is 379 µs. A drafter of the same size that guessed one token at a time would need seven of those, or 2,653 µs. The block design had already removed the biggest cost.

The floor leaves out the drafter's cache reads, the all-reduces and the gaps between kernels. The cache is small because of the 2,048-token window: stored in BF16, it is $2048 \times 2 \times 128 \times 2 = 1.05$ MB per layer per request on each GPU.

## 3. Split the matrices everyone copies

**Rule of thumb: if eight GPUs compute the same thing, seven of them are wasted. Splitting is worth it when sending the pieces is cheaper than reading the whole.**

The fix is ordinary tensor parallelism. Give each GPU one-eighth of the output rows, multiply, then gather the pieces.

![Eight GPUs each reading a full 671 MB matrix, next to eight GPUs each reading one 84 MB band and joining the bands](/imgs/blogs/dflash-in-sglang-making-the-drafter-faster-without-changing-it-3.webp)

Follow one colour on the right. Each GPU produces its own 1,024 of the 8,192 outputs, and the gather lays the bands side by side. No output number is a sum across GPUs, so nothing is added in a new order. Compare that with splitting by input columns, where eight partial sums must be added up afterwards and rounding can change.

Is the gather cheap enough? Take the largest decode batch, 32 users with 8 rows each:

- The full output is $256 \times 8192 \times 2 = 4.19$ MB.
- Each GPU receives the 7/8 it does not have: 3.67 MB.
- An H200 has 900 GB/s of NVLink counted in both directions, so 450 GB/s inbound. That is 8.2 µs.
- The split saves $174 - 22 = 152$ µs of floor.

For one user the message is 32 times smaller and the saving is still 122 µs. The transfer itself almost vanishes, and what remains is the fixed cost of starting a collective, which is the subject of [the TP8 and EP8 communication post](/blog/machine-learning/gpu-kernel-engineering/tp8-ep8-communication-on-one-h200-node).

This is not only theory. [The winning build](https://github.com/DongyunZou/muse-spark-h200-serving/blob/main/patches/muse-spark-full.diff) splits both. Its patch replaces the plain `fc` call with a one-eighth multiply plus an all-gather, and does the same for the convolution coefficients.

Its `fc` code also changes shape with batch size. From 512 tokens up it splits by *token* instead: each GPU keeps the whole matrix but handles one-eighth of the rows. That case is prefill, where every new prompt token must also go through `fc`. A 16,384-token chunk needs ${2 \times 335.5\text{M} \times 16384 = 11.0}$ TFLOP, or 11 ms per GPU at peak if every GPU does all of it.

## 4. Choose the words cheaply

**Rule of thumb: never move a vocabulary when sixteen candidates will do.**

After the last layer, each slot must pick a word from 202,048. Picking slot by slot has a known flaw for a model that fills all slots at once: neighbouring choices may not fit together.

![Two slots of candidates with pair scores, where independent picks give New Francisco and scoring the pair gives New York](/imgs/blogs/dflash-in-sglang-making-the-drafter-faster-without-changing-it-4.webp)

In this made-up example, `Francisco` beats `York` on its own score, 1.6 against 1.5. But `New` is already chosen, and the pair score makes `York` win easily, 3.5 to -0.4. DFlash's second version does this at every join. It keeps 16 candidates per slot, scores all 16 × 16 pairs between neighbours with two small lookup tables, then walks one path from left to right.

The pair scoring is light. The heavy part is finding the 16 candidates. A comment in SGLang's source calls the top-k "the selector's largest single cost: it reads the whole logits tensor". A log message in the same file warns that falling back to PyTorch's own `topk` "roughly halves end-to-end throughput on a large vocabulary". One library call, in the *small* model, could halve the speed of an 816B-parameter server.

Stock already avoids the worst traffic. Each GPU owns one-eighth of the vocabulary, finds its local top 16, and shares only those. Any word in the global top 16 must be in its own shard's top 16, so nothing is lost. With a 4-byte score and an 8-byte id, all eight lists come to $8 \times 16 \times 12 = 1{,}536$ bytes per slot. Sending full BF16 scores would take 404 KB.

What was left was packaging. Stock gathers scores and ids in two separate collectives, then runs a general top-k and a lookup. The winning patch packs score and id into one row, so it needs one gather, then merges the lists in a single kernel.

## 5. Keep the chain in one graph

**Rule of thumb: a five-layer model has the launch habits of a big one. Count kernels, then remove the ones that only touch what the last kernel wrote.**

Stock captures the drafter as a CUDA graph and folds the word-picking step into the same capture. That matters more than any single kernel. If a batch size isn't covered by a captured graph, or the output head isn't a type the capture supports, that step runs eagerly from Python. So the first check on any patch is dull but valuable: does the server log still say the selector was "folded into the draft cuda graph"?

Inside the graph, the seams are next. DFlash wraps each attention and MLP block in a two-tap convolution, which mixes a token's row with the row before it. In stock, each block ends with three small jobs in a row: convolve, add the residual, normalize. The last two are already one kernel.

The winning patch makes all three one kernel. There are 10 blocks, so 10 launches disappear per step. At roughly 1.06 µs per graph node, a figure from [the launch overhead post](/blog/machine-learning/gpu-kernel-engineering/launch-overhead-pdl-and-cuda-graphs), that is about 11 µs, plus one saved round trip through memory for each. On the input side, it fuses the coefficient all-gather with the first convolution, so rows are used as they arrive.

There is a trap here. The convolution must not cross requests: slot 0 of one block sits right after slot 7 of the previous user's block in memory. The stock code zeroes the "previous row" at every block start. Drop that check in a fused kernel and single-user tests still pass, while batch 16 quietly drafts from a stranger's text. The output remains correct, because the target checks everything. Only the acceptance rate falls. **A broken drafter doesn't look broken. It looks slow.**

## 6. What is a faster drafter worth?

**Rule of thumb: the drafter's speed is a slice of the step. The acceptance rate multiplies the whole step.**

Now put the drafter next to the target. The challenge published a floor for every whole-layer verify shape. One step runs 46 sliding layers and 16 full layers, so for one user the target's floor is $46 \times 62.3 + 16 \times 66.4 = 3{,}928$ µs. For 32 users it is $46 \times 143.8 + 16 \times 267.2 = 10{,}890$ µs.

![Four step timelines drawn to scale at one and thirty-two users, with a thin drafter slice in front of a wide target check](/imgs/blogs/dflash-in-sglang-making-the-drafter-faster-without-changing-it-5.webp)

The blue slice is real but thin. Splitting both matrices takes the one-user step from 4,447 to 4,263 µs, a gain of 4.3%. At 32 users it is 2.0%. A drafter that ran in *zero* time would give 13% and 6%.

These are floors, so treat them as proportions. Real kernels run slower on both sides.

Now the other lever. Tokens per second for one user is

$$\text{speed} = \frac{L}{T_\text{draft} + T_\text{verify} + T_\text{feedback}}$$

where $L$ is the average number of tokens committed per step.

![Three nearly touching lines of tokens per millisecond against tokens per step, showing plus 4 percent from a faster drafter and plus 29 percent from one more accepted token](/imgs/blogs/dflash-in-sglang-making-the-drafter-faster-without-changing-it-6.webp)

The three lines nearly touch, and that is the lesson. Moving between lines is the drafter work. Moving along a line is acceptance. From 3.5 tokens per step, one more accepted token gives 29%. The whole matrix split equals about 0.15 extra tokens for one user, and 0.07 for 32.

What values of $L$ are normal? The [model card](https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2) reports 5.37 on GSM8K math problems and 3.25 on MindCube, with block verification on. The [winning build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) reported 3.48 on the organizers' agentic traffic at 48 users.

Why bother with the drafter, then? Two reasons:

- **It is a safe gain.** Same guesses, sooner. No acceptance risk.
- **It grows as the target shrinks.** Make the target twice as fast and the drafter's share nearly doubles.

And since the weights were frozen, acceptance had to come from around the drafter. Copying from the conversation was allowed, and [the prompt-lookup post](/blog/machine-learning/gpu-kernel-engineering/prompt-lookup-and-ngram-drafting-for-agentic-coding) covers it. Changing how sampled drafts are graded is another route, described in the [winning build teardown](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build). How a faster step turns into score is in [the interactivity post](/blog/machine-learning/gpu-kernel-engineering/throughput-at-fixed-interactivity-reading-the-serving-score).

## 7. Faster, but the same drafter

**Rule of thumb: judge a drafter patch on two numbers, step time and tokens per step. If only the first one is reported, be suspicious.**

"Without changing it" is stricter than it sounds. Here is what each change can disturb:

| Change | What could shift | How to check |
|---|---|---|
| Split `fc` or coefficients by output row | A different kernel for a different shape may round differently | Compare hidden states with stock on the same input |
| Fused normalization | Sum of squares added in another order | Offer an exact mode, compare drafts |
| New top-k merge | Order of equal scores | Feed ties on purpose |
| Fused word picking | Random draws must be fresh on each graph replay | Same prompt, many steps, count repeats |
| Any split across GPUs | All 8 GPUs must hold the same draft | Hash the draft block on each GPU |

Ties are more common than they look. BF16 keeps about 8 significant bits, so two of 202,048 words often land on the same score. The winning merge kernel copies the exact tie order of PyTorch's `topk`. For fused normalization, its comments describe an exact mode that keeps the stock adding order.

A tiny rounding change in the drafter can't make the server's answer wrong, provided the target verifies each token against the proposal that was really used. It can move acceptance, and it makes debugging harder. If drafts are bit-identical, any change in $L$ is a bug, and you find it in minutes.

The last row deserves respect. If GPU 3 thinks slot 4 is `len` and the others think it is `range`, the target runs one forward pass on two different inputs. Now the verified numbers themselves are wrong. This is the one mistake in the table that can corrupt output. SGLang does sync accepted lengths and bonus tokens across GPUs, but the draft tokens must agree *before* the check.

## When to work on the drafter, and when not to

| Situation | Do this |
|---|---|
| Drafter runs outside a captured graph | Fix that first |
| Matrix copied on every GPU, small batch | Split by output row, then gather |
| Same matrix, thousands of prompt tokens | Split by token |
| Full vocabulary moved between GPUs | Exchange each shard's top candidates |
| Target step still far above its floor | Work on [the target's verify kernels](/blog/machine-learning/gpu-kernel-engineering/speculative-verify-blocks-8-token-causal-decode-attention) |
| Acceptance below about 3 | Look for better drafts before faster ones |

The habit to keep is the audit in section 2. List every weight matrix, write down how many bytes *each* GPU reads, and look for the one that didn't shrink when you added GPUs. For where these pieces plug into the server, see [SGLang at the pinned commit](/blog/machine-learning/gpu-kernel-engineering/sglang-at-the-pinned-commit-from-scheduler-to-kernel).

## On the board

> **Moves:** the serving track, at every concurrency. The gain is largest with one user, where the target step is shortest. No kernel problem timed the drafter.
>
> **Lever:** split the feedback matrix and the convolution coefficients, saving 881 MB of reads per GPU per step. On paper that is 184 µs per step for one user, or 4.3%. Then one gather instead of two for candidates, and 10 fewer launches.
>
> **Rule fence:** the released DFlash weights had to stay: no retraining, no swap, no pruning. Patches had to be lossless, with no precision below stock, at most 2 GB more memory per GPU, and no changes to SGLang's model loader.

## Further reading

- [DFlash model code](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/srt/models/dflash.py) and [worker](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/srt/speculative/dflash_worker_v2.py) at `a55ab7d5`
- [Muse-Spark-Open-DFlash2 model card](https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2), the source of the tensor shapes and acceptance figures
- [DongyunZou/muse-spark-h200-serving](https://github.com/DongyunZou/muse-spark-h200-serving), the first-place serving build
- [Radix and hierarchical cache for multi-turn agents](/blog/machine-learning/gpu-kernel-engineering/radix-and-hierarchical-cache-for-multi-turn-agents), for the other half of a long agent conversation
