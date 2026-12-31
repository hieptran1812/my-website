---
title: "Iterating With One Scored Run per Day"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How to run experiments when the real benchmark answers once a day: measuring noise, splitting local, check and scored runs, and what 1,690 public runs from the Open Kernel Challenge show."
tags: ["gpu-kernel-engineering", "open-kernel-challenge", "sglang", "llm-serving", "benchmarking", "experiment-design", "performance-engineering", "statistics", "h200"]
category: "machine-learning"
subcategory: "GPU Kernel Engineering"
author: "Hiep Tran"
featured: true
readTime: 13
---

One participant in the [Open Kernel Challenge](/blog/machine-learning/gpu-kernel-engineering/the-open-kernel-challenge-decoded) spent six days in a row submitting the same patch with different launch flags. The scores were 2.793, 2.761, 2.777, 2.789, 2.769 and 2.784. The first was the best, and the whole spread is 1.2%.

Did any of those flags help? Nobody can tell from these numbers. Run the *same* build three times and the scores typically spread that much too. Five daily runs bought almost no information.

The serving track allowed one scored run per day, on hardware most people cannot rent casually. When the real test is that scarce, the skill that matters is deciding what to ask it.

![Line chart of the median gain over a participant's own best score, falling from 4.8 percent at attempt 2 to 1.1 percent at attempt 9, crossing two dashed noise lines](/imgs/blogs/iterating-with-one-scored-run-per-day-1.webp)

The chart above is the mental model. The line is the typical gain of each new attempt over the participant's previous best. The dashed lines are the smallest gain that one run of each build can show. Early on, gains are large and one run is enough. Later the gains sink below the noise, and from there a single score is closer to a coin flip than a measurement.

A note on sources. The rules come from the challenge's [`llms.txt`](https://openkernelchallenge.dev/llms.txt) and [`/api/v1/serving`](https://openkernelchallenge.dev/api/v1/serving), read on 31 December 2026. Statistics over runs are mine, computed from the organizers' [public dataset](https://huggingface.co/datasets/paradigmxyz/muse-spark-open-kernel-challenge) of 1,690 scored serving runs by 356 participants. Results for a single patch come from its author's notes. I did not run any of these servers.

## The budget

| | Kernel track | Serving track |
|---|---|---|
| Hardware | One H200 | A whole 8×H200 node |
| Scored runs per day | 10 per problem | 1 |
| Check runs per day | 20 per problem | 3 |
| What a check measures | The same run, kept off the board | One load: 1, 4, 16 or 32 users (16 by default) |
| Time per run | Up to 15 minutes | About 25 minutes for a check, up to 90 for a scored run |

Limits reset at 00:00 UTC. The track opened on 12 November at 17:00 UTC and closed on 20 November at 08:00 UTC. That touches nine UTC dates.

![Nine day columns drawn to the width of their open hours, each holding one large coin and three small tokens, with a short first and last day](/imgs/blogs/iterating-with-one-scored-run-per-day-2.webp)

So each person had nine scored runs and 27 checks, and the last eight hours carried a full day's allowance. Unused runs did not roll over. Of the 356 participants, only 42 used all nine scored runs, and 65 submitted once.

Three details of the accounting were worth knowing:

- **A refused patch was free.** If the API rejected a patch or a flag (a 422), nothing ran and nothing was charged. A server that *crashed* did use up the run.
- **A bad score did no damage.** Your row was your best run. A worse one cost the day's slot and nothing else.
- **The queue was real.** 29% of all scored runs arrived in the hour after the reset, 325 of them in its first five minutes. Kernel-track leaders went first when nodes were busy.

Put these together and one policy follows: **submit something every day, starting on day one.**

## How noisy is one score?

You cannot plan experiments before you know how much a score moves on its own. The public record gives three estimates.

**The organizers' reruns.** After the track closed they ran each of the top 30 builds [three times](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/blob/serving/reruns.csv) on conversations nobody had seen.

![Rows of three dots for rerun places 6 to 13, with the ranges of neighbouring places overlapping](/imgs/blogs/iterating-with-one-scored-run-per-day-3.webp)

The spread is not the same for every build. The median build had a standard deviation of about 0.8%. Pool all 30 and it rises to 1.5%, because a few builds had one run far from the other two. The ninth-placed build scored 3.949 in one rerun, above every rerun of the sixth-placed build, and about 3.775 in the other two. Judged on that run alone, it would have placed sixth.

**Two builds that behave the same.** [One participant](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/39) reports scoring two versions that differed only in formatting and a guard that never fires on this model. They got 3.072 and 3.064, a gap of 0.3%.

**The baseline moves too.** A score is a ratio to stock SGLang. Across all 1,690 runs, only 15 different sets of stock numbers appear, and each one shows up on all nine dates. My reading is one stored baseline per node. Between those 15, stock's throughput varies by 3.0% at 1 user and 1.3% at 32 users. So never compare raw tokens per second from two check runs. Compare ratios, and remember that part of a ratio is luck about where the run landed.

### What that noise hides

Here is the standard calculation, small enough to keep in a scratch file:

```python
# Illustrative. How many runs of each build does it take to see a gain?
from math import ceil, sqrt

def smallest_visible(noise, runs):      # 95% confident the two averages differ
    return 1.96 * noise * sqrt(2 / runs)

def runs_needed(noise, gain):           # and an 80% chance of seeing it
    return ceil(2 * ((1.96 + 0.84) * noise / gain) ** 2)

for noise in (0.8, 1.5):
    print(f"noise {noise}% per run")
    print("  smallest visible gain:", {n: f"{smallest_visible(noise, n):.1f}%" for n in (1, 3, 5, 10)})
    print("  runs per build:", {f"{g}%": runs_needed(noise, g) for g in (1, 2, 5, 10)})
```

`python3 -I` prints:

```console
noise 0.8% per run
  smallest visible gain: {1: '2.2%', 3: '1.3%', 5: '1.0%', 10: '0.7%'}
  runs per build: {'1%': 11, '2%': 3, '5%': 1, '10%': 1}
noise 1.5% per run
  smallest visible gain: {1: '4.2%', 3: '2.4%', 5: '1.9%', 10: '1.3%'}
  runs per build: {'1%': 36, '2%': 9, '5%': 2, '10%': 1}
```

Read the last line first. A 10% gain shows up in one run. A 1% gain can need 36 runs of each build, which is longer than the whole track at one a day.

The formula assumes well-behaved noise. These runs have occasional outliers, so treat the results as a floor.

Now compare that with the gains people were chasing. At attempt 2, the median run beat the participant's previous best by 4.8%. By attempt 6 it was 2.2%, and by attempt 9 it was 1.1%. (The later points include only people who kept submitting, so this is a description of the field, not a law.) From attempt 6 onward, about half of all scored runs landed within 2% of the previous best, up or down.

This does not mean the late gains were fake. The leader's nine runs climbed from 3.584 to 4.494, with one small dip along the way. Small real gains add up. It means **the score could not tell you which ones were real**, so the evidence had to come from somewhere else.

## Three instruments

So stop treating the scored run as the measuring tool. There are three instruments, and each answers a different question.

| Instrument | Good for | Bad for |
|---|---|---|
| Your own machine, unlimited runs | "Is A faster than B?" Small gains, by repetition | "What will the judge say?" |
| Check run, 3 a day | "Does it pass the gates on the judge's node?" Big surprises | Any gain under about 4% |
| Scored run, 1 a day | Banking a result. Confirming that your local numbers still track the judge | Comparing two ideas |

### Your own machine

The full model needs a whole 8×H200 node, so for most people this meant renting one for part of the week. A replica earns its cost only if it copies the judge's conditions, not just its hardware. One careful participant [listed theirs](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/39):

- the judge's Docker image, with the real weights;
- a fresh server and an empty `~/.cache`, so run-time compilation costs what it costs the judge;
- loads in the judge's order (1, 4, 16, 32), three repetitions each;
- KV cache capacity capped to the value the judge had measured;
- scoring by the judge's rule, including the interpolation.

The result was 3.10 locally against 3.072 from the judge for the same code, about 1% high. Another participant's local ladder read [3.58 against 3.45](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/18), nearly 4% high. A constant offset like that is harmless if you only compare local with local. It becomes a problem when you compare a local number with yesterday's official one.

Without a node, split the problem. Correctness, graph capture and patch logic run on a shrunken model with random weights, as described in [setting up the lab](/blog/machine-learning/gpu-kernel-engineering/setting-up-the-lab-okc-sglang-image-and-nsight). Single kernels can be timed on one rented H200.

### Take turns

Repeating runs averages out random noise. It does nothing for drift: a node that warms up, a neighbour that starts using the host's memory bandwidth, a disk cache that fills. If you run all of A and then all of B, the drift is counted as B's fault.

![Two rows of eight blocks above a slowly falling line: A four times then B four times, and below it the order A B B A A B B A](/imgs/blogs/iterating-with-one-scored-run-per-day-6.webp)

Interleave them instead, in the order A, B, B, A. Any steady drift then lands equally on both. The kernel track's judge did exactly this. It replayed your kernel and SGLang's in alternating order on the same inputs and took the median of paired ratios. It reported a 95% interval of at least ±1.5% beside every speedup, with a warning that "gains inside the interval might be noise." On your own server you can copy the idea at a coarser grain: restart, run A, restart, run B, and take the ratio within each pair.

Restarts matter because some variation is fixed at launch. Memory placement and which kernels won the autotuning race can change from one boot to the next. Ten passes in one boot measure the boot very precisely and the build only once.

### Smaller questions need fewer runs

There is also a cheaper route than repetition: **measure closer to the change**. A new attention kernel that saves 0.4 ms of a 28 ms verify step should speed that step up by about 1.4%. Diluted across a full conversation it might add 1% to the score, which is close to invisible. In a per-step timing, averaged over thousands of steps, it is obvious.

So prove the mechanism at the level where it is loud, then use the full server run to check that nothing else got worse. The [layer time budget](/blog/machine-learning/gpu-kernel-engineering/one-layer-on-one-h200-where-the-microseconds-go) tells you what the end-to-end gain should be.

## Which check to buy

A check covered one load, and 16 users was the default. For a strong patch, that was usually not the best choice.

![Paired bars for one patch: checks read 2.35, 2.90 and 3.27 at 4, 16 and 32 users, while the scored run read 3.51, 3.37 and 3.27](/imgs/blogs/iterating-with-one-scored-run-per-day-4.webp)

These are one patch's [published numbers](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/18). The two readings at 32 users agree to 0.001. At 4 users they are far apart. Nothing went wrong there: they measure different things. The check's ratio compares the two servers at the same load. The score compares them at the same *per-user speed*, and [it reads that point from your heavier loads](/blog/machine-learning/gpu-kernel-engineering/throughput-at-fixed-interactivity-reading-the-serving-score).

At 32 users the two definitions meet. The check also used the same plan as the scored run there: one repetition, one conversation per slot. For a patch well ahead of stock, that single point fed half the score. A sensible day therefore looked like this:

1. **Check at 32 users.** The best preview of the score, and the hardest test of memory and first-token wait.
2. **Check at 16 users.** The load where a short later turn is most likely to get stuck behind someone else's long prompt, close to the time-to-first-token limit.
3. **Keep the third.** Use it to repeat whichever result surprised you, or to test the fix.

### Ship bundles, keep switches

With one slot a day you cannot submit each change separately. A bundle of eight improvements goes in together, and one of them is a mistake. How do you find it?

Give every change its own switch, off by default, so that turning one off needs no new patch. If a bundle comes back slow, halve it: turn off four, look, then two, then one. Eight suspects take three tests, which is one day's checks. This works only when the damage is big enough to see in one run and has one main cause. For a 1% loss, go back to your own machine.

## Aim for the big ones

![A logarithmic ruler from 0.1 to 100 percent with markers for identical builds, rerun spread, six flag settings, a cache write policy and cache plus memory flags](/imgs/blogs/iterating-with-one-scored-run-per-day-5.webp)

The most useful thing about knowing your noise is that it tells you where *not* to look. The five effects on this ruler all come from the public runs, and they differ by a factor of more than 100.

Launch flags show this well, since they can be tested without touching the code. In the dataset, 99 patches were submitted more than once by the same person, almost always with different flags. For about half of them, the best and worst scores were within 2% of each other. For 15, the gap was over 10%.

A practical order of search is wide first, then deep. Try each lever at an extreme value, once. If the extreme does nothing visible, a moderate value will not either, so move on. If it moves the score by 10%, you have found something worth several careful runs.

## Case studies

### 1. Five days of small settings, then a jump

One participant kept a single patch from the second day onward and changed one or two flags each day. For five days they tried draft length, mixed chunks, queue order and prefill spacing, and the score stayed between 1.248 and 1.285. On 18 November they switched the host cache to `write_back` and undid the previous day's change. The score became 1.408, almost 10% above their best.

None of those four settings touched the cache, which is where the time was going. A profile might have pointed to the [host cache](/blog/machine-learning/gpu-kernel-engineering/radix-and-hierarchical-cache-for-multi-turn-agents) first.

### 2. The same patch, 43% apart

A participant who finished among the top ten in the reruns scored 2.097 on 14 November. The next day they sent the identical patch without the hierarchical cache, and with two memory settings changed to make room on the GPU. It scored 3.000. Another person's patch went from 1.97 to 2.57 after dropping the same cache, along with a change to prefill spacing.

That result needed no statistics. It was also a fine use of a slot: a large possible gain, and no cost if it lost.

### 3. When local numbers and checks disagree

[One participant](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/14) found a new build faster than the previous one on their own nodes, while the judge's check runs read it lower. Their notes say they were submitting anyway because they trusted their own measurements. The scored runs came back at 3.609 and 3.537 for two flag settings, against 3.435 before: gains of 5.1% and 3.0%.

Trusting the local runs was the right call here. It is not always. A check can reveal a real difference in the judge's host, so repeat it once before you overrule it.

### 4. A new feature worth nothing, or something

The author of the patch in the bar chart built prompt-lookup drafting and tested it honestly. A full local ladder scored 3.5832 with it and 3.5840 without: no gain. Three interleaved rounds showed +0.93%, +1.10% and +0.09% at 4, 16 and 32 users. The judge's checks showed +0.4%, +2.5% and +1.2%.

Nearly all of these are too small for a single run to show, and only the interleaved test was designed for effects that small. They reported all of it, shipped the feature, and scored 3.453. For what the technique can do, see [prompt lookup for agentic coding](/blog/machine-learning/gpu-kernel-engineering/prompt-lookup-and-ngram-drafting-for-agentic-coding).

## Deciding what to submit

By late evening UTC you have a candidate. These are the rules I would write on the wall.

| Situation | Submit? |
|---|---|
| Passes the gates, clearly faster locally | Yes |
| Faster locally, a check failed on agreement or first-token wait | No. Fix it. Send yesterday's build with a bold flag change |
| No candidate today | Yes. Use the slot on a risky idea |
| Any gain you cannot explain | Not until you can. It may be [work the judge does not see](/blog/machine-learning/gpu-kernel-engineering/inside-the-judge-cuda-graph-timing-tolerances-and-reward-hacking) |

The last row is more than etiquette. The organizers reran top entries on held-out data and read the code with SGLang's maintainers. A lucky score or a hidden shortcut would not survive that. Picking the best of several equal runs also inflates your number: with 0.8% noise, the best of nine identical runs is expected to read about 1.2% above the truth.

## When to work this way, and when not to

**Use this split** whenever the true test is slow, shared or expensive: a production canary, a weekly training run, a customer's cluster. Know the noise first, compare cheaply and often, and use the expensive test to confirm.

**Skip the statistics** while your changes are worth 10% or more. Early on, speed of iteration beats precision, and one run settles the matter.

**Watch for the crossover.** When three changes in a row land within 2% of each other, you have passed it. Then either repeat runs in pairs, measure closer to the change, or go looking for a bigger lever.

## On the board

> **Moves:** the serving track most of all, with 1 scored run and 3 checks per day. The same reasoning applies to the kernel problems at 10 and 20, where the judge printed the interval for you.
>
> **Lever:** measure your noise before your ideas. Compare builds locally in A, B, B, A order, spend checks at 32 users first, and use every day's scored slot, on a risky idea if nothing better is ready.
>
> **Rule fence:** daily caps applied per person, and the rules asked for readable, lossless patches that are not special-cased to the four loads. Tuning flags was allowed except for the ones marked fixed. A run you no longer stand behind could be taken off the board with `okc withdraw`, though the day's slot was not given back.
