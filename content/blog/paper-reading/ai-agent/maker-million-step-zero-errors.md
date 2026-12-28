---
title: "MAKER: A Million LLM Steps With Zero Errors, and What It Costs"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "How one-step agents, ahead-by-k voting and response filtering solved 20-disk Towers of Hanoi without an error, with the cost math recomputed and the limits of a one-task demonstration."
tags: ["paper-reading", "agent", "ai-agent", "maker", "multi-agent", "task-decomposition", "majority-voting", "long-horizon", "reliability", "towers-of-hanoi"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Solving a Million-Step LLM Task with Zero Errors"
  authors: "Elliot Meyerson et al."
  venue: "arXiv 2511.09030v1, November 2025 (preprint, not peer reviewed)"
  url: "https://arxiv.org/abs/2511.09030"
---

A model that is right 99.78% of the time sounds excellent. Ask it for 1,048,575 dependent steps in a row and the chance of getting all of them is about $e^{-2309}$. It will typically fail within the first few hundred.

Meyerson and colleagues at Cognizant AI Lab and UT Austin report a system that did all 1,048,575 moves of 20-disk Towers of Hanoi with no error. The base model was `gpt-4.1-mini`, a small non-reasoning model. The paper is a preprint and has not been peer reviewed.

> [!tldr]
> - **Claim:** split a task into one-step subtasks, vote on each step until one answer leads by $k$, and discard suspicious responses. Full-task cost then grows only as $\Theta(s \ln s)$ for $s$ steps.
> - **Result:** 20-disk Hanoi solved perfectly with $k=3$. This is one task and one full run.
> - **Surprise:** recomputing the paper's own cost formulas, one step per agent is *not* the cheapest setting. Grouping steps can be cheaper.
> - **Where it stops:** the task is synthetic, the solving strategy is written into every prompt, and each step has a single exact right answer.

## Why long chains break

The problem is compounding. If each step succeeds independently with probability $p$, then $s$ steps all succeed with probability $p^s$. A benchmark that averages over independent questions never shows this, because one wrong answer does not poison the next one. An agent that acts on its own previous output does.

The paper starts from earlier work (Shojaee and others) in which reasoning models solved Towers of Hanoi up to five or six disks and then collapsed. A $D$-disk puzzle needs $2^D - 1$ moves, so difficulty here is almost pure length. That makes it a clean instrument for one question: can a chain be made arbitrarily long without the failure probability running to one?

The authors' answer has three parts, which they name MAKER: Maximal Agentic decomposition, first-to-ahead-by-$k$ Error correction, and Red-flagging. The general framework is called a massively decomposed agentic process (MDAP).

## Technique 1: one step per agent

**The problem.** A single model call that emits thousands of moves carries its whole history in context. Every earlier move is something it can be confused by.

**The intuition.** Think of a relay where each runner gets only a card with the current position, makes one move, writes a new card and leaves. Nobody remembers anything, so nobody accumulates confusion.

**The mechanism.** Split the $s$ steps into subtasks of $m$ steps each. Call $m = s$ the single agent and $m = 1$ *maximal* decomposition. In the maximal case, the loop is

$$
r_{i+1} \sim M(\phi(x_i)), \qquad a_{i+1} = \psi_a(r_{i+1}), \qquad x_{i+1} = \psi_x(r_{i+1})
$$

where $x_i$ is the input to step $i$, $\phi$ turns it into a prompt, $M$ is the model, $r_{i+1}$ is the raw response, $\psi_a$ parses out the action and $\psi_x$ parses out the input for the next step. For Hanoi, $x_i$ is the previous move plus the current peg configuration, the action is `[disk, from, to]`, and the next input includes the resulting state.

**Worked example.** The prompt hands every agent the same procedure, which works for an even number of disks: if the previous move did not move disk 1, move disk 1 one peg clockwise. Otherwise make the only legal move that leaves disk 1 alone. The figure runs one such step on four disks, from a legal state I picked for illustration, not a frame from the paper's 20-disk run.

![One microagent reads the previous move and three pegs, moves disk 1 clockwise, and writes the next state](/imgs/blogs/maker-million-step-zero-errors-1.webp)

The agent never sees the history. It sees one card and produces the next.

**When it fails.** Decomposition creates $s$ separate places to go wrong, so on its own it fixes nothing: the product $p^s$ is still there. What it buys is that each place is small, has a fixed format, and can be retried independently. It also adds a new burden, because each agent must output the full next state, not just the move.

## Technique 2: first-to-ahead-by-k voting

**The problem.** At any step the model is usually right and sometimes wrong. You want to push the per-step error far below $1/s$ without paying for a huge fixed committee on every easy step.

**The intuition.** Treat it like deuce in tennis, with a margin of $k$. Keep sampling until one answer is $k$ votes clear of every other. Easy steps finish in $k$ samples. Contested steps run longer. This adaptive stopping rule follows the logic of Wald's sequential probability ratio test.

**The mechanism.** Draw independent samples. Keep a tally for each distinct answer (exact match). Stop when the leader is ahead of the runner-up by $k$. The figure shows a quiet step and a contested one with $k = 3$.

![Two vote races with k equal to 3: a unanimous step ends after three samples, a contested step needs five](/imgs/blogs/maker-million-step-zero-errors-2.webp)

One dissent costs two extra samples, not one, because it has to be cancelled and then the margin rebuilt.

**The math.** The authors assume the worst case for a two-horse race: the correct answer arrives with probability $p$ and one single wrong answer with probability $1-p$. That is the gambler's ruin problem, and for $p > 0.5$ the probability the right answer wins one subtask is

$$
p_{\text{sub}} = \frac{p^k}{p^k + (1-p)^k} = \frac{1}{1 + \left(\frac{1-p}{p}\right)^k}
$$

With $s$ steps grouped $m$ per subtask there are $s/m$ races, so

$$
p_{\text{full}} = \left( 1 + \left(\frac{1-p}{p}\right)^k \right)^{-s/m}
$$

Solving $p_{\text{full}} \ge t$ for a target success probability $t$ gives the smallest margin that works:

$$
k_{\min} = \left\lceil \frac{\ln\left(t^{-m/s} - 1\right)}{\ln \frac{1-p}{p}} \right\rceil = \Theta(\ln s)
$$

**Worked numbers.** Take the calibrated $p = 0.9978$ for `gpt-4.1-mini`, $s = 1{,}048{,}575$, $m = 1$. The odds ratio is $(1-p)/p \approx 0.0022$. With $k=2$, the expected number of lost races across the run is about $1{,}048{,}575 \times 0.0022^2 \approx 5.1$, so $p_{\text{full}} \approx 0.6\%$. With $k=3$ it is about 0.011, so $p_{\text{full}} = 98.9\%$. I recompute $k_{\min} = 3$ at $t = 0.95$, as the paper does.

![Full-task success jumps from under one percent at k equal to 2 to 98.9 percent at k equal to 3](/imgs/blogs/maker-million-step-zero-errors-3.webp)

Margin is a cliff, not a slope. It is also fragile in $p$: with $k$ fixed at 3, a per-step $p$ of 0.995 gives only 88%, and 0.99 gives 34%.

**When it fails.** The formula needs $p > 0.5$ on *every* step and errors that are independent between samples. A single input on which the model prefers a wrong answer defeats any margin, and a larger $k$ then makes the wrong answer more certain. The exact-match rule also needs outputs that are literally comparable, which free text is not.

## Technique 3: red-flagging

**The problem.** Voting only helps against errors that are uncorrelated. Some bad responses share a cause.

**The intuition.** If a clerk hands back a form filled in the wrong boxes, you do not correct the form. You doubt everything on it and ask someone else.

**The mechanism.** Two signals mark a response as unreliable: it is too long (the run capped output at 750 tokens), or it is not in the required format. A flagged response is thrown away and resampled. The strict parser also checks that the returned state holds disks 1 to 20 exactly once. The paper contrasts it with a "repairing" parser that tries to rescue malformed output.

**The evidence.** Figure 9 has two panels. On the left, the error rate climbs steeply once responses pass about 700 tokens, to roughly 10% and more. On the right is the count of steps whose first two votes were both wrong.

![Figure 9 from Meyerson et al. 2025: error rate against response length, and collision counts against the token cutoff for the repairing and flagging parsers](/imgs/blogs/maker-million-step-zero-errors-fig3.webp)

Read from the plot, a 2048-token cap leaves about 28 collisions with flagging and 37 with repair. Near 750 it is about 2 against about 10. Both curves sit far above the dotted independent-errors line at high cutoffs. That is direct evidence of correlated failure in this task, the thing the theory assumes away.

**When it fails.** Red flags only catch errors that look odd. A short, well-formed, wrong answer passes. The expected cost with flagging is approximately

$$
\mathbb{E}[\text{cost}] \approx \frac{c\, s\, k_{\min}}{v\,(2p - 1)}
$$

where $c$ is the cost of one sample, $v$ is the probability a response is not flagged, and $p$ is now measured on unflagged responses. Flagging pays when the rise in $p$ is worth the drop in $v$.

## The cost math, checked

The expected number of samples to finish one race, from gambler's ruin, is $(2k\,p_{\text{sub}} - k)/(2p-1)$, which is about $k/(2p-1)$ when $p_{\text{sub}} \approx 1$. Each sample costs $cm$ for $m$ steps, and for $m > 1$ only a fraction $p^{m-1}$ of samples land on either of the two racing answers. Multiplying by $s/m$ subtasks:

$$
\mathbb{E}[\text{cost}] \approx \frac{c\, s\, k_{\min}}{p^{m-1}(2p-1)}
$$

For $m = 1$ with $p$ fixed, this is $\Theta(s \ln s)$: a thousand times more steps costs only a little more than a thousand times as much.

The paper's calibration table applies this to ten models.

![Figure 6 from Meyerson et al. 2025: single-step error rates by disk count and the projected cost of each model](/imgs/blogs/maker-million-step-zero-errors-fig1.webp)

| Model | Error $1-p$ | $k_{\min}$ | Projected cost (USD) |
|---|---|---|---|
| `gpt-4.1-nano` | 0.3571 | 29 | 41.9K |
| `gpt-4.1-mini` (temperature 0.1) | 0.0022 | 3 | 3.5K |
| `o3-mini` (low) | 0.0018 | 3 | 9.4K |
| `haiku-4.5` | 0.1839 | 12 | 71.2K |
| `gpt-oss-20B` | 0.0358 | 6 | 1.7K |

All the $k_{\min}$ values in the full table reproduce at $t = 0.95$. The dollar figures also hold up. For the four open models whose input prices are listed in the appendix (and that have a solution), the gap between my output-only cost and the paper's total implies about 580 to 600 input tokens per call in each case, which is a consistent and plausible prompt size.

Two points follow. First, the cheapest token is not the cheapest system: `nano` needs $k = 29$, about 101 samples per step. Second, `o3-mini` does not earn its price, because its error rate is barely lower than that of `gpt-4.1-mini`.

## The million-step run

The full run used `gpt-4.1-mini` with $k = 3$, a 750-token cap, the strict parser, temperature 0 for the first sample and 0.1 after. `gpt-oss-20B` projected cheaper, but the authors found the OpenAI API more reliable over millions of calls. The task came out with zero errors.

![Figure 8 from Meyerson et al. 2025: undecided steps after each sampling round and each voting round](/imgs/blogs/maker-million-step-zero-errors-fig2.webp)

"Sampling rounds" count every call. "Voting rounds" count only unflagged ones. The curves show exponential decay: after three samples 81,959 steps were still open, after six only 973. One step, number 10241, needed 18 votes. Two different wrong answers competed there, both moving disk 13 but returning different states, against the correct move of disk 2. A plain first-to-3 rule would also have solved the whole task.

The paper reports no actual bill, call count or wall-clock time for this run. The figure labels let you estimate the calls. Summing the undecided counts gives

$$
\text{calls} = 3s + \sum_{i=3}^{17} U_i = 3{,}145{,}725 + 105{,}647 = 3{,}251{,}372
$$

where $U_i$ is the number of steps undecided after $i$ samples. That is about 3.10 calls per step. At USD 1.6 per million output tokens and the calibrated mean of 538 tokens, output alone would be about USD 2.8K, consistent with the USD 3.5K projection once input is added. This is my derivation, not a reported number.

The same figure implies something the paper does not discuss. Only 710 steps still lacked a winner after three *valid* votes, meaning only about 0.07% of steps saw any disagreement. At the calibrated error of 0.22% per vote, independent votes would disagree on about 0.66% of steps, roughly 6,900. The run behaved about ten times better than calibration, at about 0.02% per vote. Candidate reasons are the strict parser, the 750-token cap and the different mix of temperature, but the paper reports no in-run $p$, so I cannot say. The dotted line in Figure 9 points the same way: the calibrated rate would predict about 5 first-two collisions, while the paper says no more than one or two.

## Is one step per agent really optimal?

The paper argues that cost grows exponentially with $m$, and calls large tasks infeasible without extreme decomposition. For large $m$ that is correct: at $p = 0.9978$, $m = 1000$ costs six times as much per step as $m = 1$.

For small and moderate $m$ it is not what the formula says. Fewer subtasks means fewer races to win, so $k_{\min}$ can drop from 3 to 2. Here is the paper's cost formula (Eq. 17, using the exact gambler's-ruin sample count) at $p = 0.9978$, $t = 0.95$, in units of one single-step call per task step:

![Cost per step against steps per agent: m equal to 100 is cheaper than m equal to 1, and cost rises sharply only at large m](/imgs/blogs/maker-million-step-zero-errors-4.webp)

At $m = 100$ the cost is 2.50 against 3.01 at $m = 1$, about 17% less, with $p_{\text{full}}$ still at 95.0%. At $p = 0.99$ the minimum is near $m = 22$. At $p = 0.999$ it is near $m = 21$. Part of this is integer rounding of $k$, which gives the curve a saw-tooth, and at these error rates the gains are modest.

This does not mean MAKER should have used 100 moves per call. The formula leaves out things that push in opposite directions. Longer calls share one prompt, which favors larger $m$. Longer outputs may degrade the model, make exact matches harder and weaken red-flagging, which favors $m = 1$. The paper also says its two-answer assumption flatters large $m$. So the honest reading is this: the case for maximal decomposition rests on how $p$ behaves as context grows, not on the scaling law alone.

## What the numbers do not support

**One synthetic task.** The demonstration is Towers of Hanoi. The authors choose it on purpose and say so. Every step is uniform, the correct answer is a deterministic function of a short state, and a few lines of code solve the puzzle. Real work has steps of different types and difficulty, often an unknown step count, and many acceptable answers.

**The thinking was done beforehand.** The solving strategy is written into each agent's prompt. The paper separates *insight* (finding a plan) from *execution* (following it) and studies only execution. It shows that a noisy executor can be made reliable, not that a model can plan a million-step project.

**One success, no error bar.** There is a single full run, with a predicted success probability of 98.9% under calibration. That is good evidence the recipe can work, and no measurement of how often it does.

**The independence check is weak.** Two independent runs on 10,000 sampled steps had no step wrong in both, offered as evidence of decorrelation. With an error rate of 0.22%, independence predicts 0.048 shared errors. Even if errors were ten times more likely to coincide, you would see zero about 62% of the time. Figure 9, with its many collisions at loose cutoffs, is the more informative test, and it shows correlation exists.

**Verification is only voting.** The method has no external check of correctness, only a format and integrity check. It works here because wrong answers rarely win the race. Where a model is consistently wrong, voting confirms the mistake. A related result on [self-verification limits](/blog/paper-reading/ai-agent/self-verification-limitations-of-llms-reasoning-planning) argues for a sound external verifier when one exists, and Hanoi has a trivial one.

**Small inconsistencies.** Figure 6a's legend gives mean error rates of 0.3583, 0.0045 and 0.0017, while its table gives 0.3571, 0.0040 and 0.0018. The run is described with a 750-token cap, yet the first two voting rounds were called at 2048 to allow the Figure 9 analysis. The Figure 11 caption names the hard step both 10241 and 102421. The text states the general cost as $\Theta(p^{-m} s \ln s)$, while its formula carries $p^{-(m-1)}$. The appendix derivation of $k_{\min}$ writes the first inequality backwards, though the final formula is right.

**The other experiment is preliminary.** An appendix applies a recursive version to 5x5 and 6x6 digit multiplication with `gpt-4.1-mini`, where voting reaches a perfect solve rate on the first and the 95% target on the second. It is promising and far from a million steps.

**What would change my mind** about generality: the same recipe on a long task with non-uniform steps and several valid answers per step, with many full runs, a reported in-run $p$ and the real bill. I would also want an ablation over $m$ with measured $p(m)$.

## What to take from it

The practical lesson is narrower than the headline and still useful. If a pipeline has many small, well-specified, checkable steps, estimate $p$ on a few thousand of them, compute $k_{\min}$ before spending anything, pick the model that minimizes cost per reliable step, and treat malformed output as a signal. If you cannot state what a correct step looks like, none of this applies yet.

For neighboring evidence, see [majority voting against multi-agent debate](/blog/paper-reading/ai-agent/debate-or-vote-multi-agent-debate-vs-majority-voting), [why multi-agent systems fail](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast), [a science of scaling agent systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems) and [the case for small models in agents](/blog/paper-reading/ai-agent/small-language-models-are-the-future-of-agentic-ai).

## References

- Meyerson, E., Paolo, G., Dailey, R., Shahrzad, H., Francon, O., Hayes, C. F., Qiu, X., Hodjat, B., Miikkulainen, R. (2025). *Solving a Million-Step LLM Task with Zero Errors*. [arXiv:2511.09030](https://arxiv.org/abs/2511.09030). Preprint, not peer reviewed. Figures 6, 8 and 9 are reproduced from it.
- Appendix F code: [cognizant-ai-lab/neuro-san-benchmarking](https://github.com/cognizant-ai-lab/neuro-san-benchmarking).
- Related posts: [Debate or Vote](/blog/paper-reading/ai-agent/debate-or-vote-multi-agent-debate-vs-majority-voting), [Self-verification limitations](/blog/paper-reading/ai-agent/self-verification-limitations-of-llms-reasoning-planning), [MAST](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast).
