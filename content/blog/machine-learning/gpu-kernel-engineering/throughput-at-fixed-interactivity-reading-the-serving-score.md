---
title: "Throughput at Fixed Interactivity: Reading the Serving Score"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How the Open Kernel Challenge turned four load tests into one serving score, which of your measured points it really read, and which speedups it paid for."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "sglang", "llm-serving", "benchmarking", "throughput", "latency", "time-to-first-token", "speculative-decoding", "h200"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 14
---

One patch in the serving track of the [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded) moved 2.60 times as many tokens per GPU as stock SGLang, averaged over the four test loads. Its official score was 3.30. The two numbers answer different questions, and the $100,000 in prizes followed the second.

The first question is "how much faster is the server under the same load?" The second is "how much more work can each GPU do **while every user still gets stock's speed**?" That second quantity is throughput at fixed interactivity. It is the fairer comparison, because any server can look good on throughput by packing in users until each one crawls.

![Log-log chart of tokens per second per user against tokens per second per GPU, with a stock curve, a patched curve and four vertical gaps marked](/imgs/blogs/throughput-at-fixed-interactivity-reading-the-serving-score-1.webp)

The diagram above is the mental model: two curves, and four vertical gaps between them. The score is the average of those gaps. This post works out where each gap is read, which of your measurements it depends on, and which speedups move it. The track closed on 19 November 2026, and the organizers have since [published every scored run](https://huggingface.co/datasets/paradigmxyz/muse-spark-open-kernel-challenge): 1,690 of them, from 356 participants. So we can check the reasoning against what happened.

A note on sources. The rules come from the challenge's [`llms.txt`](https://openkernelchallenge.dev/llms.txt) and [`/api/v1/serving`](https://openkernelchallenge.dev/api/v1/serving), read on 31 December 2026. Counts over runs are mine, computed from the public dataset. Figures for a single patch come from its author's notes. I did not run any of these servers.

## What one run measured

A scored run took a whole 8×H200 node for up to 90 minutes. The judge played a hidden set of multi-turn coding conversations against the patched server at four loads, and compared it with stock SGLang measured on the same node.

| Load (concurrent users) | Repetitions | Conversations per user slot |
|---|---:|---:|
| 1 | 3 | 2 |
| 4 | 3 | 2 |
| 16 | 3 | 2 |
| 32 | 1 | 1 |

Participants' notes quote the shape the judge reported. Each conversation had 13 turns. The first turn carried 74,160 prompt tokens, each later turn added 753 new ones, and a reply was 220 tokens. The expected cache hit rate was 0.92.

Each load produced two numbers. [One participant's notes](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/24) define them precisely:

- **Tokens per second per user** (interactivity): a request's output tokens divided by its end-to-end time, with the wait for the first token included.
- **Tokens per second per GPU** (throughput): every prompt token, cached ones included, plus the output tokens, over the load's wall time, divided by 8.

The second definition surprises people, so let's put it to scale.

![Thirteen strips, one per conversation turn, showing mostly cached prompt tokens with thin slices of new prompt and output tokens](/imgs/blogs/throughput-at-fixed-interactivity-reading-the-serving-score-2.webp)

Assume each turn's prompt is the previous prompt plus 753 tokens. Over 13 turns the prompts add up to 1,022,814 tokens. Only 74,160 + 12 × 753 = 83,196 of them are new, which gives a hit rate of 0.919 and matches the reported 0.92. The replies add 2,860. So about 92% of the "throughput" is cached prompt, 8% is new prompt and 0.3% is output.

This is why stock shows 6,440 tokens/s per GPU with a single user reading 140 tokens/s. The ratio is still fair, since both servers get the same credit for the same conversations. The absolute numbers just cannot be compared with a benchmark that counts output only.

### Four loads, one variable

The two axes look independent. In this test they were almost the same number.

The load generator was closed loop: each user sent the next turn only after the last reply arrived. If $N$ users each wait $T$ seconds per request, then per-user speed is $I = 220/T$. Each request carries about 78,898 tokens on average (78,678 of prompt and 220 of reply), so throughput per GPU is:

$$
X = \frac{N \cdot 78898}{8\,T} \approx 44.8 \cdot N \cdot I
$$

The data agrees. Across all 1,690 runs, the median of $X/(N \cdot I)$ for stock was 45.9, 44.1, 44.3 and 44.1 at 1, 4, 16 and 32 users.

So at a given load you could not trade one axis for the other. Request time was the only thing you controlled. Halve it, and the point moves up and to the right by the same factor on both axes. That trade happened only *between* loads, along the curve, and that is where the scoring rule reads.

## How the score is read off the curve

The official wording: "at each load, your throughput (tokens/s per GPU) at stock SGLang's per-user speed on the same node, divided by stock's throughput; the geometric mean of those ratios, so stock scores 1.00."

Take stock's per-user speed at 4 users, 56.2 tokens/s. Find that speed on *your* curve and read your throughput there. Between two measured loads, interpolate in log-log space. If stock's speed is lower than your slowest point, you get your slowest point's throughput and nothing extra.

Here is that rule as code, fed with the published points of the patch from the opening paragraph:

```python
# Illustrative re-implementation of the serving score. Inputs: one scored run's published points.
from math import exp, log

# users: (tokens/s per user, tokens/s per GPU)
stock = {1: (140.2, 6440), 4: (56.2, 10020), 16: (17.4, 12302), 32: (8.9, 12627)}
patch = {1: (304.6, 13797), 4: (137.0, 24441), 16: (49.4, 34828), 32: (28.3, 38777)}

def read(curve, speed):
    """Throughput at a per-user speed: log-log interpolation, flat past the slowest point."""
    pts = sorted((log(i), log(x)) for i, x in curve.values())
    s = min(max(log(speed), pts[0][0]), pts[-1][0])
    for (i0, x0), (i1, x1) in zip(pts, pts[1:]):
        if s <= i1:
            return exp(x0 + (x1 - x0) * (s - i0) / (i1 - i0))

def score(curve):
    ratios = [read(curve, i) / x for i, x in stock.values()]
    return exp(sum(map(log, ratios)) / 4), ratios

def faster(curve, factor, loads):
    return {n: (i * factor, x * factor) if n in loads else (i, x) for n, (i, x) in curve.items()}

base, ratios = score(patch)
print(f"score {base:.2f}  ratios", [round(r, 2) for r in ratios])
for loads in ([1], [4], [16], [32], [1, 4, 16, 32]):
    print(f"10% faster at {loads}: {100 * (score(faster(patch, 1.1, loads))[0] / base - 1):+.2f}%")
for f in (1.5, 2, 3, 4):
    print(f"stock made {f}x faster everywhere: score {score(faster(stock, f, stock))[0]:.2f}")
```

Running it with `python3 -I` prints:

```console
score 3.31  ratios [3.73, 3.32, 3.15, 3.07]
10% faster at [1]: +0.11%
10% faster at [4]: +3.65%
10% faster at [16]: +3.14%
10% faster at [32]: +4.88%
10% faster at [1, 4, 16, 32]: +12.07%
stock made 1.5x faster everywhere: score 1.61
stock made 2x faster everywhere: score 2.26
stock made 3x faster everywhere: score 3.57
stock made 4x faster everywhere: score 4.84
```

The judge reported 3.71, 3.32, 3.15 and 3.07, for a score of 3.30. My first ratio is 0.02 high because the judge interpolated each repetition separately, while I start from published means. That is close enough to trust the rest.

### Speed at low load is paid twice

![Bars comparing the same-load throughput ratio with the scored ratio at 1, 4, 16 and 32 users](/imgs/blogs/throughput-at-fixed-interactivity-reading-the-serving-score-4.webp)

At 32 users the two bars match, because the score is read straight off the patch's own 32-user point. At 1 user they split widely: 2.14 at the same load, 3.71 in the score. The reason is that the patch had speed to spare. It gave its single user 304.6 tokens/s when stock's speed was only 140.2. The scoring rule lets it spend the surplus on more users, down to stock's speed, and by then it is serving about four users at once.

The bonus depends on the slope of stock's own curve. Between 1 and 4 users stock gives up a lot of per-user speed for each extra unit of throughput, so sliding along your curve pays well. Between 16 and 32 users stock's curve is almost flat: twice the users add 2.6% of throughput.

That is why the score grows faster than the speedup. A server that was exactly twice as fast at every load scored 2.26, and one that was four times as fast scored 4.84.

## Which of your points paid

Before choosing what to optimize, look at which measured point each reading came from.

![Four by four grid of weights showing how much each stock load reads from each of the patch's own measured loads](/imgs/blogs/throughput-at-fixed-interactivity-reading-the-serving-score-3.webp)

Stock's 1-user speed, 140.2, lands almost exactly on this patch's *4-user* point at 137.0. So the 1-user reading is 97% the 4-user measurement. The 4-user reading is 87% the 16-user measurement. The last two readings both come from the 32-user point.

The patch's own 1-user run contributes about 1% of the score, and the 32-user run contributes half.

![Bar chart of how much the score rises when one load becomes 10% faster](/imgs/blogs/throughput-at-fixed-interactivity-reading-the-serving-score-6.webp)

A change that made the server 10% faster at one user only, and did nothing elsewhere, was worth 0.11% here. The same 10% at 32 users was worth 4.88%.

When does the 16-user reading become flat? When your 32-user speed passes stock's 16-user speed, which takes a 32-user speedup of 17.4 / 8.9 = 1.96. The dataset shows the switch clearly. Of the 1,690 runs, 569 had a 32-user ratio of 2.0 or more, and in **all 569** the 16-user and 32-user readings are the same number. Of the 1,087 runs below 1.9, only 20 did that.

From that moment, your 32-user run was half your score. It was also the one load measured with a single repetition and one conversation per slot, so its noise counted double too.

### A caution about the 1-user load

"Ignore 1 user" is the wrong lesson. Most improvements help several loads at once. The narrower lesson is about specialization: a kernel that only wins on an 8-row verify batch, which is one user's draft block, moved a point that almost nothing read. A kernel that wins at 128 and 256 rows moved the points that did the paying.

Position also changes with progress. For a patch barely faster than stock, the 1-user reading still sits close to its own 1-user point, so those builds *were* paid for single-user speed. As they improved, the reward slid toward higher load.

## The two guards

A pure curve score invites two cheats: starve new requests to feed running ones, or change what the model says. Each had a guard.

### Time to first token, at most twice stock's

![Lanes showing the 90th percentile wait for the first token on first and later turns, for stock, the limit and one patch](/imgs/blogs/throughput-at-fixed-interactivity-reading-the-serving-score-5.webp)

The rule was checked per load. The October rules added a consequence: a load over the limit "can't raise your score."

At 32 users the first turn is a stampede. All 32 conversations begin with a cold prompt of about 74,000 tokens, and somebody has to be last in the queue. One participant's notes give stock's 90th percentile wait there as 184.26 s on first turns and 2.808 s on later turns. Their scored patch took 61.433 s and 0.861 s, about a third of stock in both cases.

So for a good patch the first-turn guard was loose. Later turns were the tighter one. A later turn is only 753 new tokens, and if the scheduler placed it behind someone else's 16,384-token prefill chunk, it paid for that whole chunk. One author reported a later-turn reading of 1.79 times stock's at 16 users, close to the limit, and brought it down with scheduling. Our post on the [radix and hierarchical cache](/blog/machine-learning/gpu-kernel-engineering/radix-and-hierarchical-cache-for-multi-turn-agents) covers that queue.

Prefill mattered even far from the guard, because per-user speed *includes* the wait. Take the patch in our code at 32 users. Its requests averaged 220 / 28.3 = 7.8 s, so a 13-turn conversation took about 101 s. If the 32 first prompts finished at an even pace, with a 90th percentile of 63.5 s, the average first wait was about 36 s. That is roughly a third of the conversation, spent before the first reply began. It is only an estimate, but it explains why top builds put so much work into [prefill](/blog/machine-learning/gpu-kernel-engineering/prefill-layer-chunked-attention-plus-the-big-gemm).

### Outputs that agree with stock

The judge could not demand identical text. Two runs of stock differ from each other, because batching changes the order of floating-point sums. One changed token early in a reply sends the rest down another path.

![Token cells for two replies that match only at the start, above a row of cells where nearly every token agrees when rescored by stock](/imgs/blogs/throughput-at-fixed-interactivity-reading-the-serving-score-7.webp)

So the check had several parts. These are the limits quoted by participants from their run reports, with one scored run's readings beside them:

| Check | Limit | One passing run |
|---|---:|---:|
| Matching prefix with stock's reply | at least 0.05 | 0.15 |
| KL divergence from stock, prefill | at most 0.11 | 0.054 |
| KL divergence from stock, decode | at most 0.035 | 0.011 |
| Same top token as stock, prefill | at least 0.62 | 0.81 |
| Agreement when stock rescores the reply, first turns | at least 0.85 | 0.96 |
| Agreement when stock rescores the reply, later turns | at least 0.92 | 0.97 |

(KL divergence measures how far apart two probability distributions are; zero means identical.)

A matching prefix of 0.15 means the two replies agreed for about 33 of 220 tokens, then parted. The rescoring rows are the reassuring ones: hand stock the patch's own reply, ask it token by token what it would have said, and it agreed 97% of the time. This is why small rounding differences were survivable, and why skipping an expert or coarsening the cache was not. For single kernels, see [tolerance budgets](/blog/machine-learning/gpu-kernel-engineering/accumulation-error-and-tolerance-budgets).

The rules also became stricter. In October they asked for outputs that agree with stock "nearly as well as it agrees with itself." The 11 November update, a day before the track opened, moved the base to SGLang v0.5.23, required patches to be lossless, capped GPU memory at 2 GB over stock, and asked for code maintainers could merge. The scoring formula did not change.

## What moved the score and what did not

Judge every idea by what it does to a request at 16 to 32 users.

| Change | Effect on the score |
|---|---|
| Fewer verify steps per reply, from longer accepted drafts | Large. Cuts decode time at every load. See [prompt lookup and n-gram drafting](/blog/machine-learning/gpu-kernel-engineering/prompt-lookup-and-ngram-drafting-for-agentic-coding) |
| Cheaper verify steps at 128 to 256 rows | Large. Those are the points that were read |
| Faster [TP8/EP8 communication](/blog/machine-learning/gpu-kernel-engineering/tp8-ep8-communication-on-one-h200-node) | Good. Shortens every step at every load |
| Faster cold prefill | Good at 32 users, where first turns queue |
| A faster [drafter](/blog/machine-learning/gpu-kernel-engineering/dflash-in-sglang-making-the-drafter-faster-without-changing-it) | Moderate. Its share of a step, no more |
| Losing a cached conversation | Severe. About 78,000 tokens to redo in place of 753 |
| A win on single-user batches only | Almost nothing for an already fast patch |
| Admitting more than 32 requests at once | Not available. The judge fixed the user count |
| Letting each user slow down to stock's speed | Already done for you, by the interpolation |

The last two rows catch people with production experience, where the usual lever is [a bigger batch](/blog/machine-learning/model-serving/batching-fundamentals-latency-throughput-tradeoff). Here the load was fixed, and the scoring rule applied that trade on your behalf. What remained was fewer bytes, fewer steps and fewer stalls.

## Case studies from the public record

### 1. The top of the board

The best scored run reached 4.494, with ratios of 5.40, 4.66, 4.08 and 3.97 at 1, 4, 16 and 32 users. It is our worked example, only steeper. Its 16-user and 32-user readings are the same 50,661 tokens/s per GPU. What looks like a brilliant single-user result was really read from its curve at four users and above.

### 2. The reruns

The organizers reran the top 30 entries three times each on a held-out workload and [published the medians](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/blob/serving/reruns.csv). The leader held at 4.513, and the second entry rose from 4.123 to 4.416. Both rose on unseen conversations, a good sign that neither was fitted to the test. Medians alone did not decide the prizes. Final places also reflected a review with SGLang's maintainers, and first prize went to the second of those builds, which we take apart in [inside the winning build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build).

### 3. One load that sank a run

One run in the dataset reads 2.31, 2.12 and 1.95 at the first three loads, then 0.24 at 32 users. Its score was 1.24. The curve reading at that load was 1.90, so the judge counted far less than the curve offered. The dataset does not say why, and a guard is my best guess. The same author's next submission scored 2.21. A geometric mean is unforgiving in this way: counting 0.244 instead of 1.904 at one load multiplied the whole score by the fourth root of their ratio, which is 0.60.

### 4. The same builds on another workload

The organizers also ran the top entries on AgentX, a different set of agent traces with much longer contexts and up to 128 running requests. The board's leading run, which served four times stock's throughput in the challenge, fell to [0.61 times stock](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/blob/serving/agentx-points.csv) at 48 users, with a 90th percentile first-token wait of 126 s. Its author published a follow-up build that did far better. A score at fixed interactivity is only as general as its loads.

## When to use this metric, and when not to

**Use it** when you compare two servers for people who are waiting on the output. It forces you to state the user experience you are holding constant. Always publish the full curve beside it, because the score hides which point was read.

**Prefer something else** when no one is waiting, as in overnight batch jobs, where plain throughput is the right number. When users have a hard deadline, [goodput](/blog/machine-learning/inference-engineering/observability-for-inference-goodput-not-throughput) fits better, since it counts only the requests that met it.

**Watch out** when your slowest measured point is already faster than the baseline's. The curve then goes flat, and two different builds can tie at a reading that tells you nothing about how they would behave with more users. In this challenge that happened to every strong entry at 16 and 32 users. In a test of your own, add a heavier load.

## On the board

> **Moves:** the whole serving track, since this is how it was scored. For any strong patch, half the score was the 32-user run, and the 1-user run contributed about 1%.
>
> **Lever:** shorten requests at 16 and 32 users first: fewer verify steps, cheaper 128 to 256 row kernels, faster cold prefill and no lost cache. Speed there was read directly, and speed at 4 users came back as the 1-user ratio. For where a patch plugs in, see [SGLang from scheduler to kernel](/blog/machine-learning/gpu-kernel-engineering/sglang-at-the-pinned-commit-from-scheduler-to-kernel).
>
> **Rule fence:** first tokens within 2× stock's at each load, outputs that agree with stock, at most 2 GB more memory per GPU, and lossless changes only. The judge set the user count, context length and model flags. Work outside the timed calls, replayed outputs and code special-cased to the four loads were grounds for removal.
