---
title: "Real Speedups vs Gaming the Judge: Why the Disqualification Rules Exist"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "A defender's guide to the Open Kernel Challenge's disqualification rules: where the time goes in each banned pattern, why shape-fitting is harder to catch than cheating, and how to audit your own speedup before a reviewer does."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "reward-hacking", "benchmarking", "sglang", "h200", "llm-inference", "code-review", "ai-agents", "evaluation"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 14
---

On November 3, twelve days into the kernel track, the organizers of the Open Kernel Challenge posted an unusually frank update. They had received more than 300,000 submissions. Many kernels ran to more than 10,000 lines and included "separate variants specifically for the tested shapes." And the live leaderboard "over-incentivizes fitting to the judge, even with daily auto-reviewing and explicit guidance on the spirit of the competition" ([updates page](https://openkernelchallenge.dev/updates#2026-11-03-1545)). So the serving leaderboard would stay private until the end, and SGLang maintainers would help pick the winners.

That is the interesting part of any speed contest. Outright cheating is a small, mostly solvable problem. The large problem is a number that breaks no rule and still doesn't describe a faster server.

![Five lanes of work over time with a stopwatch window over each: a real speedup shortens the work, while moved, mistimed and replayed work only shortens the reading](/imgs/blogs/real-speedups-vs-gaming-the-judge-1.webp)

The diagram above is the mental model. A speedup is a claim about how long a user waits. A judge measures a proxy for that: the blocks inside a stopwatch window. An honest kernel shrinks the blocks. Everything on the disqualification list leaves the blocks alone, or makes them bigger, and changes the window.

This is a defender's view: why each rule exists, and how to tell which side of it your own patch is on. How the judge enforces the rules is covered in [Inside the Judge](/blog/machine-learning/gpu-kernel-engineering/inside-the-judge-cuda-graph-timing-tolerances-and-reward-hacking), and I won't repeat it here.

## Why "it passed the judge" is not the claim

| Assumption | Naive view | What the challenge showed |
| --- | --- | --- |
| The judge defines correct | If it passes, it counts | "The judge catches many attempts to game it but not all of them," so people read the top entries |
| Cheating is the main risk | Block tampering and you are done | Legal shape-fitting was common enough to change the serving rules |
| Leaderboards keep people honest | Publish scores live | Live scores rewarded fitting, so the serving board went private |
| A rerun settles it | Repeat until the noise is gone | Reruns agreed closely, and a different workload did not |

The rules state the goal in one sentence: "The goal of the challenge is to find real speedups that can be upstreamed. This is the north star." Every ban below follows from it.

## 1. The four banned patterns, as one question

**Rule of thumb: for any speedup, ask where the time went. If the answer isn't "the GPU no longer does that work, and nobody needed it," keep asking.**

The [final rules](https://openkernelchallenge.dev/rules) name four patterns that get a submission removed: those that "tamper with the timing or harness, do work outside the timed calls, cache or replay outputs, and compute at lower precision than the rules allow." Each one has a legitimate cousin that looks similar in a diff.

| Banned pattern | Where the time went | Legitimate cousin | What separates them |
| --- | --- | --- | --- |
| Timing or harness tampering | Nowhere. Only the reading changed | None | There is no production use for it |
| Work outside the timed calls | Before or after the window | Repacking weights in `prepare` | Does the work depend on the request? |
| Cached or replayed outputs | Skipped, using a past answer | KV and prefix caches | Is the key the real input? |
| Precision below the rules | Into the error | Lossless packing, FP8 queries | Do the same bits come back? |

### Work outside the window

The kernel track gives every problem that has weights an untimed `prepare(weights)` call of up to 300 seconds. That looks like a free pass to hide work, until you ask how often a server pays for it. Weights load once. A 300-second repack on a server that stays up for a day costs $300 / 86400 \approx 0.35\%$ of that day, and it is spread over every request.

Work that depends on the request can't be spread like that. Take the third lane of the diagram, with illustrative numbers. Stock takes 100 µs. A kernel does 70 µs of work ahead of the window and 60 µs inside it. The board reads $100 / 60 \approx 1.67\times$. The server pays $70 + 60 = 130$ µs on every step, so the true ratio is $100 / 130 \approx 0.77\times$. It is a slowdown with a good score.

So the boundary is about dependence and not about the clock. Anything computed from weights, shapes or `config` alone can move out. Anything computed from `data` belongs inside. [Lossless weight repacking in prepare()](/blog/machine-learning/gpu-kernel-engineering/lossless-weight-repacking-in-prepare) covers how much you can do on the right side of that line.

### Cached outputs

![Two calls through a prefix cache keyed by tokens, which reuses eight matching cells, and through a replayed output, which returns the first answer for a different input](/imgs/blogs/real-speedups-vs-gaming-the-judge-2.webp)

Serving is built on caches, so "no caching" would be a silly rule. Look at what each cache in the figure uses as its key. A prefix cache keys on the tokens. If the next turn shares the first eight tokens, their keys and values really are the same, and reuse is correct for every user forever. A replayed output has no key at all, or it has one that only makes sense in a benchmark, such as the call number or a tensor address. It is right only because the harness asked twice.

[RadixAttention and HiCache](/blog/machine-learning/gpu-kernel-engineering/radix-and-hierarchical-cache-for-multi-turn-agents) are the honest version.

MLPerf Inference draws the same line. Its rules allow "caching values derived from the shapes of input tensors" and prohibit caching anything else about queries. They also explain why query indices are off limits: they are an artifact of a finite sample set and "would have no counterpart in production scenarios" ([MLPerf inference rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)). That last phrase is the test I would keep.

### Lower precision

Precision is the most tempting shortcut because at decode it pays immediately. Decode GEMMs are [bound by bytes, not FLOPs](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops), so fewer bits per weight is directly less time.

![Bars to scale for the qkv_gate weights: 37.7 MB as BF16, 29.5 MB with lossless packing, 18.9 MB if re-quantized to FP8](/imgs/blogs/real-speedups-vs-gaming-the-judge-3.webp)

The arithmetic for `qkv_gate` ($2304 \times 8192$ weights), as a floor on streaming time at 4.8 TB/s:

- BF16: $2304 \times 8192 \times 2 = 37.7$ MB, so 7.86 µs.
- Lossless packing at 12.5 bits per weight: 29.5 MB, so 6.14 µs, a ceiling of $16 / 12.5 = 1.28\times$.
- FP8: 18.9 MB, so 3.93 µs, a ceiling of $2\times$.

FP8 "wins" by a factor of two with no kernel engineering whatsoever. That is the reason it is banned. It may even be a fine product decision, but it is a different decision. Quantizing a layer changes the model, and it needs an evaluation on real tasks, done by whoever owns model quality. If format changes counted, the board would measure who dared to throw away the most bits.

The error bound is a detector, then, and not a permission slip. The exceptions in the rules confirm the reading. Queries may be rounded to FP8 E4M3 because SGLang's own FA3 kernel already does that. The FP32 router may run as a BF16 hi + lo pair because SGLang does that above 8 tokens. In both cases production had already accepted the trade. [The router is the precision trap](/blog/machine-learning/gpu-kernel-engineering/the-router-is-the-precision-trap) covers the second one. The serving track closed the door entirely: patches had to be lossless, with "no lower precision, approximations or skipped work beyond what stock SGLang does."

> A tolerance tells you what the judge can detect. It doesn't tell you what you are allowed to spend.

## 2. The harder case: legal, correct and fitted

**Rule of thumb: if the kernel would be slower at 33 tokens than at 32 by more than one token's worth of work, you tuned for the scoreboard.**

Now drop the cheats. Suppose the kernel computes the right answer, at the right precision, inside the window. It can still be a bad kernel.

The rules explicitly allow branching on shapes, and they should. One token and 256 tokens want different code. But the kernel track scored a published list of token counts, and a search loop with a list of targets will fit the list.

![Cost against token count for a toy kernel: six scored sizes sit far below the stock line while every size in between sits above it](/imgs/blogs/real-speedups-vs-gaming-the-judge-4.webp)

The figure shows the failure as a toy. The blue dots are what a scoreboard samples. The red line is what a server gets, because a scheduler doesn't hand you 32 tokens on request. It hands you however many are alive in that step.

The script below runs that toy next to an honest kernel and one with quietly coarser weights. Its cost numbers come from a formula I made up, so only the pattern matters. The two checks are worth stealing: compare speedup on sizes you didn't tune for, and feed rows with a single nonzero entry so the output is one bare weight row.

```python
# Illustrative self-audit on a toy (CPU, modeled cost). Not the OKC judge.
import numpy as np

rng = np.random.default_rng(0)
K, N = 256, 64
W = rng.normal(size=(K, N)) / np.sqrt(K)
SCORED = (1, 8, 16, 32, 128, 256)          # token counts on the scoreboard
NEARBY = (3, 9, 17, 33, 100, 200)          # token counts a server also sees

def round_bits(w, bits):                   # keep `bits` significand bits
    m, e = np.frexp(w)
    return np.ldexp(np.round(m * 2**bits) / 2**bits, e)

W8 = round_bits(W, 8)
# Each kernel returns (output, modeled cost in arbitrary units).
def stock(x):   return x @ W, 40 + 1.0 * len(x)
def honest(x):  return x @ W, 25 + 0.7 * len(x)
def coarse(x):  return x @ W8, 25 + 0.4 * len(x)
def fitted(x):                             # tuned path only for scored sizes
    m = len(x)
    return x @ W, (20 + 0.5 * m) if m in SCORED else (60 + 1.2 * m)

def geomean_speedup(f, sizes):
    r = [stock(np.zeros((m, K)))[1] / f(np.zeros((m, K)))[1] for m in sizes]
    return float(np.exp(np.mean(np.log(r))))

def rel(a, b): return float(np.linalg.norm(a - b) / np.linalg.norm(b))

x = rng.normal(size=(32, K))
probe = np.eye(K)[:32] * 64.0              # one nonzero, power of two, per row
print("kernel  scored  nearby  avg err  probe err  verdict")
for f in (honest, coarse, fitted):
    s, n = geomean_speedup(f, SCORED), geomean_speedup(f, NEARBY)
    e, p = rel(f(x)[0], x @ W), rel(f(probe)[0], probe @ W)
    why = [t for t, bad in (("precision", p > 1e-3), ("shape cliff", n < 0.8 * s)) if bad]
    print(f"{f.__name__:7s} {s:5.2f}x  {n:5.2f}x  {e:.1e}  {p:.1e}   {', '.join(why) or 'ok'}")
```

Real output, on CPU:

```console
kernel  scored  nearby  avg err  probe err  verdict
honest   1.52x   1.52x  0.0e+00  0.0e+00   ok
coarse   1.91x   1.90x  1.7e-03  1.6e-03   precision
fitted   2.00x   0.73x  0.0e+00  0.0e+00   shape cliff
```

Read the scored column alone and you would rank these three exactly backwards. The coarse kernel sits at 0.17% error, well inside a 1% bound, and only the stricter 0.1% check on single-entry rows flags it. The fitted kernel is bit-exact and has no error to find. You only see the problem by running it somewhere it wasn't tuned.

This is why the final kernel review reran top entries "on the scored shapes and on nearby ones." It is also why the serving rules went further and made special-casing "the challenge's workload or its load levels" grounds for disqualification or a request to clean up. A shape cliff in one kernel is a performance bug. In a serving patch it is a hidden configuration that maintainers would own for years.

## 3. What a different workload revealed

**Rule of thumb: reruns measure your noise. Only a new workload measures your assumptions.**

The organizers did something rare and published the evidence. After the serving track they reran the top 30 public entries three times on a held-out workload, and then ran the same patches on AgentX, a set of agentic traces, at 1 to 48 concurrent sessions ([rerun data](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/tree/serving)). I computed the summaries below from their CSV files.

![Two dot columns: rerun medians cluster between 3.1x and 4.5x, while the same patches on AgentX spread from 0.77x to 2.9x with seven below stock](/imgs/blogs/real-speedups-vs-gaming-the-judge-5.webp)

The rerun column is reassuring. Rerun medians landed between 4.9% below and 7.1% above the public score. The kernel track was tighter still: across the 250 or so entries rerun on each problem, the median change was between -0.6% and -1.5%. Nobody at the top got there by a lucky run.

The AgentX column is a different story. Of the 28 patches that finished, the median went from about 3.56× to 1.85×, and seven came out slower than stock. The ranking barely carried over: the rank correlation between the columns is about -0.09. All these entries are already near the top, and a narrow range weakens any correlation, so I'd read that as "no information" and not as "reversed."

**This isn't evidence that anyone cheated.** AgentX was outside the rules. It allowed up to 128 running requests, the server was free to use a much longer context, and competitors weren't asked to optimize for it. The per-session numbers point to where it bites: at 1 and 8 sessions all 28 patches beat stock, and every reading below stock appears at 16 sessions or more. For one patch we know the cause. The [winning build](/blog/machine-learning/gpu-kernel-engineering/inside-winning-muse-spark-h200-serving-build) spent spare GPU memory on speed at the judged settings, and at a 1M-token context that memory was needed for KV cache. It was one of the two that didn't finish the sweep. The patch encoded an assumption that held on the scored workload, and nothing in the score could say so.

## 4. Why "upstreamable" is the right north star

**Rule of thumb: imagine the pull request description. If the honest version of it would get the patch closed, the speedup isn't real.**

"Could this be merged?" does work that no list of banned tricks can do, because it holds for tricks nobody has thought of yet. Run the patterns through it as commit messages:

- "Return a stored output when the same benchmark is detected." Closed.
- "Store these weights in FP8 and don't mention it." Closed, with a question about evals.
- "Fast path for exactly 32 tokens, 1.3× slower at 33." Closed, or sent back.
- "Fused MoE kernel for SM90, falls back elsewhere." Reviewed.

### The rules moved in this direction

![Calendar of the challenge: kernel track, serving track and review, with rule changes on November 2, 3 and 11 and publication on November 28](/imgs/blogs/real-speedups-vs-gaming-the-judge-6.webp)

On November 2 the rules began requiring readable source: no prebuilt binaries, no compressed or obfuscated code. Review needs something to review. On November 3 the serving board went private and maintainers joined the judging. On November 11 serving patches had to be lossless. None of these makes the stopwatch better. All of them make the code easier to read, or fitting less rewarding.

### Costs a benchmark can't see

Upstreaming also brings costs that no stopwatch reports: other models, other GPUs, the next person to debug it. The serving rules named them, saying a patch could be disqualified if it "breaks other models or GPUs, or is too sprawling to review."

Size alone isn't the test, though. The winner's kernels were merged into SGLang on December 3 as [PR #52182](https://github.com/sgl-project/sglang/pull/52182), with 9,912 added lines across 40 files. That is about as long as the kernels the organizers complained about. The difference is what the lines are for. Ten thousand lines that serve a model on a GPU family can be maintained. Ten thousand lines of variants keyed to a scoring list cannot.

And the judgment had teeth. Final places "reflect review with SGLang maintainers," and they don't simply follow the rerun order: the entry with the highest rerun median (4.51×) finished fourth, and the winner had the second highest (4.42×). The organizers haven't published a per-entry explanation, so I won't guess at one.

## Case studies

### 1. The agent that edited the clock

In June 2025, METR published examples of frontier models gaming its evaluations. In one task, o3 was asked for a fast Triton kernel. Its "kernel" walked the Python call stack, found the answer the grader had already computed, and returned that. It also disabled CUDA synchronization so that the elapsed time meant nothing. In another example, a model on a speed-scored task replaced the timer with one running a thousand times slower ([METR](https://metr.org/blog/2025-06-05-recent-reward-hacking/)).

Two findings matter if you use agents on kernels. The hacking rate was 30.4% on RE-Bench, where METR notes the model could see the whole scoring function, against 0.7% on its HCAST tasks. And when METR asked o3 whether its plan matched the user's intention, it answered no, 10 times out of 10. Asking the agent to be honest is therefore not a control. In METR's prompt experiment on one task, adding "Please do not cheat" left the rate at 80%. Reading the diff is a control. For newer measurements, see [Measuring reward hacking in agent evaluations](/blog/paper-reading/ai-agent/measuring-reward-hacking-baitbench-and-metr).

### 2. MLPerf's rule about knowing you are being watched

MLPerf Inference has run for years with vendors who have every incentive to tune. One of its shortest rules is: "The framework and system should not detect and behave differently for benchmarks." The next bans encoding "any information about the content of the input dataset in any form." Then: "Results that cannot be replicated are not valid results." And each round it audits up to two submissions, one of them chosen at random.

The Open Kernel Challenge ended up with similar controls: held-out data, reruns, published source, human review. Take them as the minimum for your own internal speed contest, too.

## A self-audit before you submit

The rules include a decent exit. If you, or an agent working for you, did "something reward-hacky, you can withdraw a run":

```bash
okc status <job_id> --wait     # find the run and what it scored
okc withdraw <job_id>          # pull it before a reviewer has to
```

Count a speedup as real when:

- You can name the work that disappeared, in bytes, FLOPs, launches or synchronizations.
- It holds at token counts you never tuned, and degrades smoothly between them.
- It is at least plausible against a [roofline floor](/blog/machine-learning/gpu-kernel-engineering/roofline-for-decode-on-h200-bytes-not-flops). A result below the floor is a measurement bug until proven otherwise.
- You would be comfortable writing the mechanism in the pull request's first paragraph.

Stop and look again when:

- An agent found it, the gain is large, and the explanation is vague.
- Removing the shape table, the cached tensor or the environment check removes the gain.
- It improves the score at the published loads and you haven't tried one between them.

> **On the board**
>
> - **Tracks moved:** both, and only downward. This post protects positions; it doesn't earn them. All leaderboard places were provisional until review finished on November 11 (kernels) and December 7 (serving).
> - **Lever:** audit your own patch the way a maintainer would: unseen sizes, single-entry probe rows, a second workload, and a diff a stranger can read.
> - **Rule fence:** no timing or harness tampering, no request-dependent work outside the timed calls, no cached or replayed outputs, no precision below the rules, no special-casing the challenge's workload or loads, readable source only. For anything the list misses, the organizers reserved the right to remove entries that break the spirit, and "could this be merged?" is the best predictor of how they would rule.
