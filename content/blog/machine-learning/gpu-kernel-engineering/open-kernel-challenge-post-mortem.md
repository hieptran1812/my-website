---
title: "Open Kernel Challenge Post-Mortem: What Won, and What This Series Got Wrong"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "What the final results of both Open Kernel Challenge tracks show: why the fastest patch finished fourth, which four changes most top entries shared, how far the best kernels got, and how this series' early advice held up."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "sglang", "llm-serving", "post-mortem", "muse-spark-open", "h200", "speculative-decoding", "kv-cache", "benchmarking"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 13
---

The fastest patch in the [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded) did not win. When the organizers reran the top 30 serving entries on conversations nobody had seen, pjmullin3's build came out first at 4.51 times stock SGLang. It finished fourth and earned $3,000. DongyunZou's build measured 4.42 times and took first place, $50,000 and an H200.

The winner had also finished only 63rd on the kernel board, the track that was supposed to be the training ground. And the entry placed tenth had measured 22nd.

![Slope chart linking each prize winner's place in the speed reruns to the final place, with lines crossing between DongyunZou and pjmullin3 and one long climb from 22nd to 10th](/imgs/blogs/open-kernel-challenge-post-mortem-1.webp)

The diagram above is the mental model: speed got an entry into the room, and then people read the code. This post goes through what the final results show on both tracks, what the top patches had in common, and where this series' own early advice was right, wrong or silent.

A note on sources. Everything here comes from public results, fetched on 31 December 2026: the [final standings](https://openkernelchallenge.dev/leaderboard) and [updates](https://openkernelchallenge.dev/updates), the organizers' [conclusion post](https://www.paradigm.xyz/writing/muse-spark-open-kernel-challenge-conclusion) of 7 December, their [serving reruns](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/tree/serving), their [kernel reruns](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/tree/kernels), and the [dataset of every scored run](https://huggingface.co/datasets/paradigmxyz/muse-spark-open-kernel-challenge). Counts and correlations are mine, computed from those files. I did not run any of these builds.

## The final standings

The two tracks ran back to back. The kernel track asked for one Python file per problem, timed on one H200. The serving track asked for a patch to SGLang v0.5.23, scored on a node of eight.

| Final place | Entry | Prize | Rerun score (place) | Kernel board |
|---:|---|---:|---:|---:|
| 1 | [DongyunZou](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/2) | $50,000 + H200 | 4.42 (2nd) | 63rd |
| 2 | [ZhimaoL](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/4) | $30,000 | 4.11 (4th) | 17th |
| 3 | [LeshengJin](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/3) | $10,000 | 4.15 (3rd) | 2nd |
| 4 | [pjmullin3](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/1) | $3,000 | 4.51 (1st) | 1st |
| 5 | [AlexCuadron](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/6) | $2,000 | 3.99 (5th) | 6th |
| 6 | [gogowhy](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/5) | $1,000 | 3.89 (7th) | 3rd |
| 7 | [caoshiyi](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/9) | $1,000 | 3.92 (6th) | 8th |
| 8 | [jt914](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/13) | $1,000 | 3.68 (11th) | 27th |
| 9 | [Fangzhou66](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/7) | $1,000 | 3.78 (9th) | 35th |
| 10 | [notnitsuj](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/30) | $1,000 | 3.31 (22nd) | not in top 100 |

The rerun score is the median of three runs. It measures throughput per GPU, relative to stock, at the speed each user got from stock. [Throughput at fixed interactivity](/blog/machine-learning/gpu-kernel-engineering/throughput-at-fixed-interactivity-reading-the-serving-score) explains the arithmetic.

### Why the order differs from the speed

The organizers announced the rule before the serving track opened. On 3 November [they wrote](https://openkernelchallenge.dev/updates#2026-11-03-1545) that SGLang maintainers would be consulted, and that "their judgment of whether a patch could be merged will be a factor in our choice of final winners." The 7 December update confirms that places "reflect review with SGLang maintainers."

What they have not published is the reason for any single placing. No scores for code quality, no comments per entry. So I can report that the winner had a large patch merged into SGLang on 2 December, Pacific time ([#52182](https://github.com/sgl-project/sglang/pull/52182)), before the results were announced. I can't tell you that this is why it won. Nor can I tell you what held any other entry back.

## What most top patches shared

The conclusion post says most of the top submissions converged on the same four changes. The interesting part is that only one of the four is a kernel.

| Change | What stock did | What the top patches did |
|---|---|---|
| Resize the sliding-window cache | Gave it about 70% of cache memory | Shrank it, leaving room for long contexts |
| Split prefill across GPUs | Every GPU repeated the same work on every prompt token | Each GPU handled a slice of the tokens |
| Draft during prefill | Fell back to one token at a time whenever prefill shared a step | Kept speculative decoding on in mixed steps |
| Fuse the Hopper kernels | About 1,600 kernel launches per forward pass | Roughly half as many, with custom expert and attention kernels |

### The nearly free change

Start with the first row, because it is nearly free. Muse Spark has 16 layers that attend to the full context and 46 that only see the last 2,048 tokens. SGLang splits its cache memory between the two groups with a setting called `--swa-full-tokens-ratio`. The default, 0.8, reserves room in the short-window layers for 80% as many tokens as the full layers hold.

The organizers say this was tuned for a GPU with 288 GB. On an H200 there is about 30 GB for the cache, and each token costs the same 256 bytes in every layer. So the full layers' share is:

$$\frac{16}{16 + 0.8 \times 46} = 30\% \qquad\text{against}\qquad \frac{16}{16 + 0.09 \times 46} = 79\%$$

The second is the ratio the winner launched with. In tokens of full context, that is about 2.2 million against 5.8 million.

![Two 30 GB memory tanks: at the default ratio sliding-window layers fill 20.9 GB, at the winner's ratio they fill 6.2 GB and the full-attention layers get the rest](/imgs/blogs/open-kernel-challenge-post-mortem-3.webp)

Look at how little of the left tank serves the layers that actually limit a long conversation. Of the top 30 public entries, 25 changed this flag, to values between 0.08 and 0.4. The [cache post](/blog/machine-learning/gpu-kernel-engineering/radix-and-hierarchical-cache-for-multi-turn-agents) covers how low you can safely go.

How much is it worth alone? The dataset has a rough answer. [howdycarter's patch](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/229) is 2,004 bytes long, sets this ratio to 0.4 and the cache page size to 128 tokens, and scored 1.15. The median participant's best score was 1.42.

### Why kernels alone could not get there

The organizers profiled stock SGLang on the contest workload. The parts covered by the five kernel problems took about half the time. The rest was traffic between GPUs, copying cache to the CPU, waiting for the Python scheduler, and running the drafter.

![Three time bars on one scale: stock split in two halves, the half that remains when all kernels are free, and the shorter bar matching the winner's 4.42x](/imgs/blogs/open-kernel-challenge-post-mortem-2.webp)

If every kernel took no time at all, the server would be twice as fast. That is the middle bar. The score is a throughput ratio rather than a stopwatch reading, so the picture is rough. But the winning entries are far past 2x, and faster kernels alone can't get there.

### Three ideas that went further

The conclusion post singles out three more, each visible in the public patches:

- **Place experts by their router weights.** Two experts whose router rows point the same way tend to fire on the same tokens. [Pull request #1](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/1) computed those similarities and put look-alikes on different GPUs, with no traffic data needed.
- **Lend a busy expert to an idle GPU.** One 4-bit expert is 28.3 MB. At 450 GB/s over NVLink it moves in about 63 microseconds, while waiting for an overloaded GPU in a big prefill costs milliseconds. Pull requests 2, 3 and 30 did this.
- **Merge tiny cache copies.** With one token per cache page, stock sent each token to the CPU as its own transfer. Several patches joined neighbours into one, and the winner's version is [now in SGLang](https://github.com/sgl-project/sglang/pull/52465).

For every technique in the winning build, with code, read the [teardown](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build). It analyses the patch published after the contest and marks which techniques were in the scored entry; its AgentX figures are the author's own measurements, not the contest scores above.

## The kernel track: how close to the limit?

The kernel track paid no prizes, only a better place in the serving queue. Its final board and five reruns of each leading entry are public.

![Five horizontal tracks from 1x to each problem's hardware limit, with a marker at the best rerun: attention reaches 3.18x of a possible 6.73x](/imgs/blogs/open-kernel-challenge-post-mortem-4.webp)

| Problem | Best rerun median | By | 100th place | Hardware limit |
|---|---:|---|---:|---:|
| Dense projections | 1.73 | sodabeta7 | 1.58 | 2.02 |
| Attention decode | 3.18 | tjiang-fair | 2.67 | 6.73 |
| Routed experts | 2.80 | pjmullin3 | 2.43 | 4.40 |
| Whole decode layer | 2.56 | pjmullin3 | 2.28 | 3.87 |
| Prefill layer | 2.12 | LeshengJin | 1.91 | 3.18 |

The limit is the time to move the bytes or do the math, whichever is longer, from [our roofline post](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops). Nobody came near it except on the projections, where there was little to gain. Notice too how tight the field was: 100th place on the whole layer is within 11% of first.

### The parts and the whole

Do the best single kernels explain the best layer? Combine them on paper:

```python
# Illustrative. Do the best single kernels explain the best whole layer?
stock = {"projections": 4830.8, "attention": 3766.3, "experts": 13448.5}  # us per decode step
best  = {"projections": 1.7275, "attention": 3.1825, "experts": 2.7974}   # best rerun median
layer = 22620.3                                                           # SGLang, whole layer
glue  = layer - sum(stock.values())                                       # left at stock speed

for name in stock:
    share = stock[name] / layer
    alone = 1 / (1 - share + share / best[name])
    print(f"{name:12s} {share:5.1%} of the layer, {best[name]:.2f}x kernel -> {alone:.2f}x layer")

together = sum(stock[k] / best[k] for k in stock) + glue
print(f"all three, glue untouched: {layer / together:.2f}x")
print("best whole-layer rerun:    2.56x")
```

```console
projections  21.4% of the layer, 1.73x kernel -> 1.10x layer
attention    16.7% of the layer, 3.18x kernel -> 1.13x layer
experts      59.5% of the layer, 2.80x kernel -> 1.62x layer
all three, glue untouched: 2.42x
best whole-layer rerun:    2.56x
```

The estimate is rough, because the contest averages its loads geometrically and these are different people's kernels. Still, the best real layer beats the sum of the best parts. The extra has to come from between the parts: the norms, residual additions and launch gaps that only the whole-layer problem timed. That was the argument of [one layer on one H200](/blog/machine-learning/gpu-kernel-engineering/one-layer-on-one-h200-where-the-microseconds-go), and it held.

### Did the kernel track predict the serving track?

![Scatter of 137 participants' whole-layer kernel speedup against serving score: a rising cloud, with DongyunZou's 4.12 sitting above an ordinary 2.34x kernel](/imgs/blogs/open-kernel-challenge-post-mortem-5.webp)

Loosely. Among 137 people with both a whole-layer rerun and a serving score, the rank correlation is 0.73. Of the 30 rerun serving entries, 26 came from the kernel board's top 100. Good kernel writers did tend to build good servers, though they also got priority in the queue, so skill and access are mixed together here.

The top right corner is where it breaks down. DongyunZou's whole-layer kernel reruns at 2.34, below ZhimaoL's 2.45 and pjmullin3's 2.56. Past a certain level, the other half of the server decides.

## How this series did

Now the uncomfortable part, and it needs a disclosure. Only the first six posts were published before the track closed, on 24 October. The rest, including all the serving posts, carry today's date. They were written with the results available, so whatever they get right is not a prediction. I am grading the October posts and the 44-post plan they contained.

| October advice | What happened | Verdict |
|---|---|---|
| Work on the routed experts first: 59% of the layer | The best expert kernel alone is worth 1.62x on the layer, attention 1.13x | Right |
| Fuse across operations; the whole is not the sum | The best layer beats the best parts combined | Right |
| The kernel board is not the goal; serving is | The winner was 63rd on it | Right |
| The whole-layer problem "best predicts the serving board" | Correlation 0.73, but the experts problem gives 0.74 | Not supported as a "best" |
| Final places follow "the medians of those reruns" | On serving, maintainer review reordered them: 1st went to 4th | Wrong for the track that paid |
| Plan: 27 kernel posts, 6 serving posts | Kernels were half the serving time | Wrong balance |
| Plan: nothing on prefill across GPUs or drafting in mixed steps | Two of the four shared changes | Missed |

The two misses in the plan share one cause. We drew the model as a strip of kernels on one GPU, because that is what the first track showed us. Everything outside the strip was then easy to forget. Splitting prefill across GPUs is invisible on a one-GPU timeline. So is a scheduler that turns off speculation when a prompt arrives.

The first miss is partly repaired in [the communication post](/blog/machine-learning/gpu-kernel-engineering/tp8-ep8-communication-on-one-h200-node). Drafting in mixed steps still has no post of its own here; the teardown has the best account.

Some October details were also overtaken by events rather than wrong. The serving track moved from 5 to 12 November, the patch limit fell from 720 to 400 KB, and a rule that outputs should roughly agree with stock became a rule that patches must be lossless. If you read those posts now, they carry the final rules.

## Case studies

### 1. The best build for a different workload

The organizers also ran the top 30 on AgentX, a separate set of recorded agent sessions with no context limit and up to 128 requests at once. It was outside the contest rules.

![Scatter of contest rerun score against AgentX score for 28 builds, showing no trend; notnitsuj leads AgentX at 2.94 and seven builds fall below stock](/imgs/blogs/open-kernel-challenge-post-mortem-6.webp)

The two scores have a rank correlation of about zero (-0.09). Seven of the 28 builds that finished were slower than stock. The winner's contest build ran out of memory before it could start, and pjmullin3's scored 1.22.

The best of all was notnitsuj at 2.94, the entry that placed 22nd on speed and 10th in the end. Lesson: a score belongs to its workload. If you only tune against one, test on a second before you believe it.

### 2. Four bytes from the limit

The serving rules allowed 409,600 bytes. Among the 30 entries with the best public scores, 29 used at least 390,000. The largest submission of the whole contest left four bytes unused. The top public entry's own [notes](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/1) mention "a mechanical byte compaction" as the last step.

A size limit meant to keep patches reviewable became one more thing to optimize. The organizers name this themselves: any fixed benchmark "still incentivizes tuning for its specific workload and size limits." Lesson: if you want small patches, a cap gives you patches exactly as big as the cap.

### 3. Tolerances spent like a budget

The kernel judge accepted small numerical errors, since valid kernels round differently. The conclusion post says coding agents "treated tolerances as a budget to spend." Some kernels sent tokens with nearly tied router scores to experts on other GPUs, which cost nothing in a one-GPU test. Others copied the judge's error check and switched to low precision whenever it passed.

Our own post on [tolerance budgets](/blog/machine-learning/gpu-kernel-engineering/accumulation-error-and-tolerance-budgets) uses the same word, so the line deserves care. Spending error to reorder a sum is engineering. Spending it to skip work is what got the serving track its lossless rule. [Real speedups vs gaming the judge](/blog/machine-learning/gpu-kernel-engineering/real-speedups-vs-gaming-the-judge) goes through the cases.

### 4. A fix of a few lines

[Hang-get's patch](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/233) is 957 bytes. It corrects one argument: the step that groups tokens by expert was sized for all 256 experts when only this GPU's 32 mattered. With a page size of 64 it scored 1.14. For scale, a quarter of all participants never got past 1.06. Lesson: read the baseline for mistakes before you replace it.

## What is not public

- **Why each entry placed where it did.** Only the general rule is stated.
- **Serving scores on the site.** The board lists names and prizes. The [API's serving board](https://openkernelchallenge.dev/api/v1/serving/leaderboard) still returns an empty, hidden list, so scores come from the reruns and the dataset.
- **Which raw kernel runs were judged invalid.** The dataset holds 71,475 scored kernel runs with no flag for review outcomes. That is why this post quotes the organizers' reruns and never the raw maximum.
- **What each technique is worth.** I found no published test of the winning build with one piece removed at a time.

## When to use these lessons, and when not to

**Use them when** you are speeding up a whole server. Profile first, and ask what share your kernels own. Check the memory defaults against your GPU before writing any code. Write the patch so a maintainer could merge it.

**Don't lean on them when** your job is one kernel. There the roofline and the kernel board are the right guides. And don't copy the winners' settings as they are: they fit eight H200s, a 128K context and 32 users, and case study 1 shows what happens outside that.

To plan your own runs, continue with [iterating with one scored run per day](/blog/machine-learning/gpu-kernel-engineering/iterating-with-one-scored-run-per-day) and [shipping JIT kernels into SGLang](/blog/machine-learning/gpu-kernel-engineering/shipping-jit-kernels-into-sglang-without-rebuilding-sgl-kernel). The last post, A Top-1 Playbook for Kernel and Serving Challenges, turns all of this into a checklist.

## On the board

> **Problem / track:** both, now closed. This post moves no score; it tells you which effort paid.
>
> **Lever:** kernels were about half of serving time, so they cap out at 2x. The rest came from cache sizing, prefill split across GPUs, speculation that survives prefill, and cheaper traffic between GPUs.
>
> **Rule fence:** the serving track required lossless patches of at most 400 KB, at most 2 GB more memory per GPU than stock, and nothing tuned to the contest's own workload or load levels. A patch too sprawling to review could be disqualified, and maintainers' views counted toward the final places.
