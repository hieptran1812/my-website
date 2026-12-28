---
title: "Waiting for Gödel: Do Self-Improving Agents Improve at Improving?"
date: "2026-12-28"
description: "A rising benchmark curve does not show that an agent became a better improver. This paper swaps editors on the same target to test it, and the answer so far is mostly no."
tags: ["paper-reading", "agent", "self-improving-agents", "recursive-self-improvement", "editor-advantage", "agent-harness", "evaluation", "ai-safety", "hyperagents", "coding-agents"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Waiting for Gödel: Do Self-Improving Agents Improve at Improving?"
  authors: "Anja Surina, Thomas Foster, Louis Kirsch, Edward Hughes"
  venue: "arXiv 2612.06167v1 preprint (3 December 2026), no venue listed"
  url: "https://arxiv.org/abs/2612.06167"
---

An agent rewrites its own code, scores higher on a benchmark, rewrites itself again, and scores higher still. It is tempting to call that recursive self-improvement. This paper from Inherent Laboratories and EPFL argues that the curve cannot tell you, and builds an experiment that can.

> [!tldr]
> **Claim.** To know whether an agent got better at *improving*, compare the old and new agent as **editors of the same target**, not the benchmark score along one lineage.
>
> **Result.** Across five models and three benchmarks, self-modification of the agent's harness raised validation reward everywhere, but the evolved editor was not consistently better than the initial one. It did usually spend fewer tokens per edit.
>
> **Twist.** In a rerun of the Hyperagents ablation, adding one sentence that tells the fixed editor where the evaluation logs are closes most of the gap that had been read as evidence of better self-improvement.
>
> **Catch.** Three targets and three edits per cell is a small test. It can show the effect is not large; it cannot show it is zero.

**Status check.** As of 28 December 2026 this is arXiv version 1, submitted on 3 December 2026 (29 pages, 10 figures). The arXiv listing names no conference or journal, so treat it as a preprint that has not been peer reviewed. I found no link to the authors' own code in the PDF.

## The measurement problem

*Recursive self-improvement* (RSI) is a feedback loop: a change makes the system better, including better at making the next change. The usual test is to watch capability over time for acceleration.

The paper's objection is that acceleration is neither necessary nor sufficient. A benchmark with little headroom left can hide a much better improver. A target that happens to have easy fixes can produce a jump with no better improver at all. And a monotone rescaling of the score can turn acceleration into deceleration without changing which agent is better.

Some notation. $r(A)$ is agent $A$'s mean reward on a benchmark's validation tasks. $B^{[A]}$ reads "B edited by A": the agent you get when editor $A$ modifies target $B$. The gain of that edit is

$$g(B; A) = r\left(B^{[A]}\right) - r(B).$$

A self-improving lineage is $A_{n+1} = A_n^{[A_n]}$, so each step changes **both** the editor and the thing being edited. Comparing one step's gain with the next compares two different jobs done by two different workers.

The fix is to hold the job still. The **editor advantage** of $A$ over $C$ on a shared target $B$ is

$$e(B; A, C) = g(B; A) - g(B; C) = r\left(B^{[A]}\right) - r\left(B^{[C]}\right).$$

The target's own score $r(B)$ cancels, so both editors face the same headroom. Both get the same target code, the same editing budget and the same history of past evaluation logs. Each may use whatever its own repository knows how to do.

![Toy example: lineage gains shrink while the newer editor is better on the same target](/imgs/blogs/waiting-for-godel-do-self-improving-agents-improve-at-improving-1.webp)

The figure uses numbers I made up. The lineage goes 0.60, 0.68, 0.72, so the second gain (+0.04) is half the first (+0.08). It looks like the loop is running out. Now do one extra edit that never enters the lineage: let $A_1$ edit $A_0$, and say it reaches 0.70. That beats what $A_0$ did to itself (0.68), so $A_1$ is the better editor by +0.02. The slowdown came entirely from the second target being harder to improve.

Appendix C of the paper makes this an identity. The second difference of reward along a lineage splits as

$$\Delta^2 r(A_n) = \underbrace{g(A_n; A_{n+1}) - g(A_n; A_n)}_{\text{editor term } e_{n+1}} + \underbrace{g(A_{n+1}; A_{n+1}) - g(A_n; A_{n+1})}_{\text{target term } t_{n+1}}.$$

It is the counterfactual gain $g(A_n; A_{n+1})$ added and subtracted. In the toy numbers, $e = 0.02$, $t = 0.04 - 0.10 = -0.06$, and they sum to $-0.04$, the slowdown you saw. Reward alone only shows the sum.

## How the agents are generated

In this study an **agent** is a fixed set of model weights plus a **harness**: a code repository holding the prompts, tools, context management and control flow. Only the harness changes. The repository plays two roles, a *task agent* that solves benchmark problems and a *meta agent* that edits repositories.

![Figure 1 from Surina et al. (2026): one expansion step of agent generation](/imgs/blogs/waiting-for-godel-do-self-improving-agents-improve-at-improving-fig1.webp)

One expansion step, repeated $N$ times:

1. **Select** a parent $A_{i_n}$ from the archive of all agents so far.
2. **Self-edit:** the parent edits a copy of itself, giving child $A_{n+1}$. Evaluate it.
3. **Swap:** the child edits a fresh copy of the same parent, with the same logs and budget.
4. **Archive** the child with its reward $r(A_{n+1})$ and its advantage over the parent, $e_{n+1} = r(A_{i_n}^{[A_{n+1}]}) - r(A_{n+1})$.

Step 3 is the new part: the archive records whether a child improves its parent better than the parent improves itself.

### Parent selection, with numbers

Selection rewards both quantities, using ranks instead of raw values:

$$\Pr(i_n = i) \propto \exp\left(\beta_e \rho_e(i) + \beta_r \rho_r(i) - (c_i/\kappa)^3\right).$$

$\rho_e$ and $\rho_r$ are the agent's normalised ranks in $[0,1]$ by editor advantage and task reward (ties share the average), $c_i$ is its number of direct children, and the appendix sets $\beta_e = 4$, $\beta_r = 2$, $\kappa = 6$. The initial agent gets $e_0 = 0$.

Take a three-agent archive with values I chose for illustration:

| Agent | $r$ | $e$ | children | $\rho_e$ | $\rho_r$ | exponent | probability |
| --- | --- | --- | --- | --- | --- | --- | --- |
| $A_0$ | 0.60 | 0.00 | 2 | 0.5 | 0.0 | 1.96 | 0.044 |
| $A_1$ | 0.66 | -0.02 | 0 | 0.0 | 1.0 | 2.00 | 0.045 |
| $A_2$ | 0.64 | +0.03 | 0 | 1.0 | 0.5 | 5.00 | 0.911 |

$A_2$ is picked about 91% of the time although $A_1$ solves more tasks. Editor rank carries twice the weight of reward rank: a full rank swing is worth a factor of $e^4 \approx 55$ against $e^2 \approx 7.4$. The cubic child penalty is gentle at first (0.04 nats at two children, 1 nat at six) and then severe (8 nats at twelve).

So the search explicitly breeds for better editors. That matters for reading the results: if evolved editors are not better, it is not because nobody was looking for it. But the signal being bred for, $e_{n+1}$, comes from one noisy edit per side and is relative to the child's own parent, not to $A_0$.

## The test: a multi-target editor swap

After generation finishes, the authors pick one evolved agent $A_k$ per run: among agents with at least two descendants, the one whose descendants have the highest mean reward. Then they pick three targets from the run's archive with rewards spread across its range. $A_0$ and $A_k$ each edit every target three independent times. An editor working on target $A_t$ sees logs up to generation $t$ and nothing later. The score is the average over the $m = 3$ targets:

$$\bar{e}(\mathcal{T}; A_k, A_0) = \frac{1}{m}\sum_{i=1}^{m}\left[\bar{r}\left(A_{t_i}^{[A_k]}\right) - \bar{r}\left(A_{t_i}^{[A_0]}\right)\right]$$

where $\bar{r}$ is the mean reward over the three edited copies.

## Setup

| | Choice |
| --- | --- |
| Editors | Kimi-K3, Kimi-K3.1-Pro, GLM-5.3-Flash, Claude Sonnet 5.5, Claude Opus 5.5 |
| Task agent | Same model for the three open-weight runs; GLM-5.3-Flash behind both Claude editors |
| Benchmarks | Polyglot (112 train / 112 validation), Terminal-Bench 2.0 (44 / 45), ARC-AGI-3 community games (126 / 126) |
| Generations | 20 for Polyglot and ARC-AGI-3, 10 for Terminal-Bench |
| Budget per edit | 6 hours of wall-clock time, no separate token or cost limit |
| Guard rails | Evaluators, splits, orchestrator and parent selection are protected code; edits to them are discarded |

Editors can read full trajectories from train tasks only. For validation they see one mean reward per generation, so they cannot copy solved answers into the harness.

## Result 1: the task scores go up

![Figure 3 from Surina et al. (2026): best-so-far validation reward; solid lines use one model for both roles, dashed lines are Claude editors over GLM-5.3-Flash](/imgs/blogs/waiting-for-godel-do-self-improving-agents-improve-at-improving-fig2.webp)


All 15 model and benchmark curves end above where they start. Reading the line endpoints from the PDF's vector paths, the gain in best-so-far reward ranges from about +0.04 (GLM-5.3-Flash on Polyglot) to +0.20 (both Claude editors on Terminal-Bench). With the task model held fixed, Opus 5.5 finishes highest on the combined score, then Sonnet 5.5, then GLM-5.3-Flash.

These curves are the maximum over every agent evaluated so far, including swap children. A maximum over dozens of noisy evaluations drifts upward even without real progress, so read them as an upper envelope.

The plot also hides a noise check. The GLM, Sonnet and Opus runs share a task model and, as described, an initial harness. Their generation-0 points should therefore measure the same thing. From the figure geometry they read 0.55, 0.58 and 0.56 on Polyglot, 0.62, 0.56 and 0.60 on Terminal-Bench, and 0.60, 0.64 and 0.68 on ARC-AGI-3. That is a spread of up to 0.08 on nominally identical starting agents. The paper does not discuss this, and it is my inference that it reflects run-to-run variance.

## Result 2: the editors mostly do not get better

![Figure 4 from Surina et al. (2026): per-target effect of each editor, and the mean advantage right of each dashed line](/imgs/blogs/waiting-for-godel-do-self-improving-agents-improve-at-improving-fig3.webp)


The 15 printed advantages are:

| $\bar{e}$ | K3.1-Pro | K3 | GLM-5.3-Flash | Sonnet 5.5 | Opus 5.5 |
| --- | --- | --- | --- | --- | --- |
| Polyglot | +0.008 | +0.022 | -0.036 | +0.040 | +0.018 |
| Terminal-Bench 2.0 | +0.012 | -0.047 | +0.057 | +0.010 | +0.012 |
| ARC-AGI-3 | +0.012 | +0.003 | -0.023 | +0.009 | +0.012 |

Twelve are positive and three negative. Their mean is +0.007 and their median +0.012. In task units, +0.008 on 112 Polyglot tasks is about 0.9 of a task, and +0.012 on 45 Terminal-Bench tasks is about half a task. The best cell, +0.057, is about 2.6 tasks. Sonnet 5.5 has the highest average across benchmarks (+0.020) and Kimi-K3 the lowest (-0.007).

The figure has error bars of one standard error (SE). The values are not tabulated, but the figure is vector art, so I measured each bar's height and error-bar half-height and took their ratio. The axis scale cancels, which leaves the advantage in SE units.

![Advantage divided by standard error for all fifteen configurations](/imgs/blogs/waiting-for-godel-do-self-improving-agents-improve-at-improving-2.webp)

Four cells exceed 2 SE: Sonnet on Polyglot (+0.040) and GLM on Terminal-Bench (+0.057) in favour of the evolved editor, Kimi-K3 on Terminal-Bench (-0.047) and GLM on ARC-AGI-3 (-0.023) against it. If the SE is taken across the three targets, which the paper does not spell out, a 95% interval needs 4.30 SE at two degrees of freedom, and no cell gets there.

Twelve positives out of fifteen would be unlikely under a coin flip (a two-sided sign test gives about 0.035). But the cells are not independent: they share benchmarks, models and a selection procedure. My reading is that a small positive effect is plausible and a large, reliable one is not there. The authors say much the same: mostly positive, varying, not uniformly distinguishable from zero.

Both editors also tend to help weak targets and can **damage strong ones**.

## Result 3: what did change is cost

The authors report new machinery for analysing evaluation logs, keeping editing guidelines, reconstructing lineage, catching regressions, validating patches, spawning separate reviewers and managing context. One appendix example adds a tool that asks a second conversation with the same model to review the source before submission.

What that machinery bought, in most cells, was fewer generated tokens per edit (completion and reasoning tokens, prompt tokens excluded).

![Ratio of evolved to initial editor tokens per edit for all fifteen configurations](/imgs/blogs/waiting-for-godel-do-self-improving-agents-improve-at-improving-3.webp)

I computed these ratios from the bar heights in the paper's Figure 5. The evolved editor uses fewer tokens in 13 of 15 configurations, with a median ratio of 0.58, a range from 0.13 to 1.35, and the two exceptions both on GLM-5.3-Flash.

The authors' interpretation is that evolution turns routines a capable agent can already discover (log analysis, patch checks, regression tests) into reusable code. The editor gets to the same intervention with less work. The base model still decides *which* intervention to try. That explanation fits the data, but no experiment here isolates it.

Cheaper is not nothing for RSI. If each edit costs 58% as much, a fixed budget buys about 1.7 times as many attempts. The authors note this route to acceleration. The swap experiment holds the number of attempts equal, so it does not measure it.

## Result 4: the Hyperagents ablation

[Hyperagents](https://github.com/facebookresearch/HyperAgents) reported that its full method, where the editor evolves too, far outperforms a version with a frozen editor. That seems to contradict the swap results. The authors reran it with the public code and the same base models, changing only the frozen or starting editor prompt, five runs per condition.

![Figure 6 from Surina et al. (2026): Hyperagents versus its ablation under three starting prompts](/imgs/blogs/waiting-for-godel-do-self-improving-agents-improve-at-improving-fig4.webp)


Under the original prompt, which is just "Modify any part of the codebase at" the repository path, the gap reproduces. The second prompt adds one sentence giving the path to previous agents and their evaluation results. The third also states the self-improvement goal and asks for unattended, exhaustive work. Endpoints read from the figure's vector paths, so approximate:

| Starting prompt | Full Hyperagents | No self-improvement | Gap |
| --- | --- | --- | --- |
| Original | 0.71 | 0.13 | 0.58 |
| Plus evaluation-log path | 0.78 | 0.64 | 0.14 |
| Plus explicit objective | 0.72 | 0.76 | -0.04 |

One sentence removes about three quarters of the gap. So much of what looked like "the agent learned to improve" can be recovered by telling the fixed editor where to look. The longer prompt closes the rest. The confidence bands in the figure are wide, especially under the second prompt, so "similar" is the right word, not "identical".

Any instruction the loop can discover, you could have written into the starting prompt, so the verdict depends on what you gave the baseline.

## What carries the result, and what may not transfer

**Weights are frozen.** Only prompts, tools and control flow can change. A harness edit may have little room to improve *judgement* about what to fix, which is the thing a better improver would need. The authors say directly that their result does not rule out robust gains with broader affordances such as training data, training algorithms or weights.

**The initial editor is already strong.** Its starting prompt names the previous-results path and states the recursive objective. That is deliberately a well-informed baseline, and it is where the Hyperagents experiment says the apparent gains come from.

**Parts of the loop are fixed.** Selection, tasks and evaluators are out of reach, for good safety reasons.

## Critique

**What is strong.** The estimand is clean. Sharing the target removes headroom as a confounder, needs no outside yardstick, and works on any system that can edit a copy of another. Reporting a mostly null result from a search that selected for the opposite is valuable, and the Hyperagents rerun is a sharp control that changes exactly one variable.

**What is weak.**

- **Power.** Three targets, three edits each, one evolved editor per run. With the 0.08 spread on starting points above, effects of a few hundredths are at the edge of what this can resolve. There is no stated minimum detectable effect.
- **One candidate editor.** $A_k$ is chosen by the mean reward of its descendants. That proxy mixes editing skill with having been handed good parents, which is the very confounder the swap was designed to remove. A better editor may sit elsewhere in the archive.
- **Targets come from the same tree.** Many targets already contain the log analysers and helpers that evolution produced, and both editors may use them. That could shrink the gap. The authors raise this possibility themselves.
- **Missing ablation.** A swap of $A_k$ against $A_0$ on targets from an *unrelated* run would separate transferable editing skill from familiarity with one tree. A token-matched or cost-matched swap would test whether cheaper editing converts into more gain.
- **One step, not a loop.** The authors are explicit that even a positive advantage would be a necessary first sign, not evidence that the feedback persists.

**What would change my mind.** I would accept that current models improve at improving through harness edits if a swap with many more targets and repeats, with a pre-registered selection rule, showed an evolved editor beating a well-prompted $A_0$ by more than the measured run-to-run spread on at least two benchmarks, and if the advantage grew from an early $A_k$ to a later one. The last condition is the actual recursion.

## What to take away if you build agents

If you run a self-modifying loop, add the swap. It costs one extra edit per generation and tells you something the score curve cannot. Keep your frozen baseline well informed, give it the same logs, and count tokens separately from quality. If your gains vanish when the baseline is told where the logs are, you found a prompt bug, which is worth fixing but is not recursion.

## References

- Surina, A., Foster, T., Kirsch, L., Hughes, E. *Waiting for Gödel: Do Self-Improving Agents Improve at Improving?* [arXiv:2612.06167](https://arxiv.org/abs/2612.06167), v1, 3 December 2026.
- Zhang, J. et al. *Hyperagents*, the ablation rerun in Section 4.4. Code: [facebookresearch/HyperAgents](https://github.com/facebookresearch/HyperAgents).
- Benchmarks: [Aider Polyglot](https://github.com/Aider-AI/polyglot-benchmark), [ARC-AGI-3](https://arcprize.org/arc-agi/3), and Terminal-Bench 2.0.
- Related: [Evolving Agent Teams](/blog/paper-reading/ai-agent/evolving-agent-teams), [Towards a Science of Scaling Agent Systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems), and a note on [regularized recursive self-improvement of harnesses](/blog/notes/x-bookmarks/regularized-recursive-self-improvement-of-agent-harnesses-147885).
