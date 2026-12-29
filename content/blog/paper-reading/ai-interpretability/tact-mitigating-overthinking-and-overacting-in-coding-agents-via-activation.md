---
title: "TACT: Steering Coding Agents Away From Overthinking and Overacting"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How two activation directions read at the end-of-think token separate redundant reasoning from redundant tool calls, how nudging them changes coding-agent resolve rates, and which of the paper's claims its own figures do not support."
tags: ["paper-reading", "activation-steering", "coding-agents", "mechanistic-interpretability", "representation-engineering", "overthinking", "agent-drift", "tact", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 16
paper:
  title: "TACT: Mitigating Overthinking and Overacting in Coding Agents via Activation Steering"
  authors: "Yuan Sui, Yulin Chen, Yibo Li, Xue Jiang, Yufei He, Yihong Dong, Xiaoxin He, Tianyu Gao, Bryan Hooi"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2605.05980"
---

> [!tldr]
> - **The claim.** Coding agents drift in two ways: they re-reason about things they already know (overthinking), or they call tools for things they already have (overacting). Both show up as linear directions in the residual stream.
> - **The method.** TACT (Think-Act Calibration via activation sTeering) labels agent steps with an LLM judge, averages hidden states into two directions, and nudges the state at each end-of-think token while the agent runs.
> - **The headline.** Average resolve rate rises by 5.8 points on Qwen3.5-27B and 4.8 points on Gemma-4-26B-A4B-it across three benchmarks, with up to 26% fewer steps.
> - **The surprise.** Overacting is the harder signal to read (peak AUC 0.77, against 0.91 for overthinking), yet it is by far the more common label.
> - **The catch.** No error bars on the main table, and two sentences about layer-wise accuracy disagree with the figure they cite.

This reading is based on the arXiv version 2605.05980v3 (10 November 2026), which is marked as the NeurIPS 2026 paper. Numbers labelled "my calculation" are mine, not the authors'.

## The problem: agents that lose the thread

A coding agent fixing a bug in a large repository works in a loop. It thinks, it runs a command, it reads the output, and it thinks again. On SWE-bench Verified, the paper says, runs typically take 50 to 250 steps or more.

Somewhere along the way the loop can go wrong without crashing. The agent may spend five steps reconsidering a conclusion it reached at step 30. Or it may run `grep` for a function it already located, then re-read the file, then re-run an unchanged test.

The authors call this **agent drift**, and they name the two forms:

- **Overthinking:** the reasoning block re-derives something already known, or deliberates over a question that one tool call would settle.
- **Overacting:** the tool call returns an observation the agent already has, or fires before the last observation has been processed.
- **Calibrated:** the step adds something new, either a fresh hypothesis or fresh information.

The analogy is a detective. One kind of bad detective stares at the same clue board all afternoon. The other keeps re-interviewing the same witness without writing anything down. Both are busy, and neither is learning.

![Figure 1 from Sui et al. (2026): an overacting trace on the left, an overthinking trace on the right, and their hidden states projected onto two drift axes in the middle](/imgs/blogs/tact-mitigating-overthinking-and-overacting-in-coding-agents-via-activation-fig1.webp)

One detail of this figure deserves care. The caption says the two failure modes drift in opposite directions. The method section later makes the two steering axes perpendicular, not opposite, so read the picture as a sketch of the idea rather than a plot of data.

### Drift correlates with failure

The paper turns step labels into a per-run score. If $y_i$ is the label of step $i$, then after $t$ steps the two drift ratios are:

$$
\gamma_t^{OT} = \frac{1}{t}\sum_{i=1}^{t} \mathbf{1}[y_i = OT], \qquad
\gamma_t^{OA} = \frac{1}{t}\sum_{i=1}^{t} \mathbf{1}[y_i = OA]
$$

Here $\mathbf{1}[\cdot]$ is 1 when the condition holds and 0 otherwise. A 10-step run with 2 overthinking steps and 3 overacting steps has ratios 0.2 and 0.3.

![Figure 3 from Sui et al. (2026): resolve rate falls as the overthinking ratio and the overacting ratio rise, with Wilson 95% intervals](/imgs/blogs/tact-mitigating-overthinking-and-overacting-in-coding-agents-via-activation-fig2.webp)

On Qwen3.5-27B, runs with under 2% overthinking steps resolve nearly every task, and runs in the 20 to 30% bin resolve a bit over half. The overacting trend is weaker: after a high first bin of only 19 runs, the three remaining bins sit close together with overlapping intervals.

This is a correlation, and the obvious confounder is difficulty. A hard bug produces both more flailing and more failure. The steering experiments are what carry the causal argument. The bin counts in each panel also sum to 456 (my calculation), while SWE-bench Verified has 500 tasks, and the paper does not say what happened to the rest.

## Getting labels: a judge with a memory

To find a direction for "overthinking", you first need examples of it. The difficulty is that the label depends on history. Re-reading `compiler.py` at step 50 is redundant only if the agent already read it and learned what it needed.

A judge that sees one step cannot know that. A judge that sees all 49 earlier steps verbatim drowns in text. TACT uses a compressed memory that gets audited.

The trajectory is cut into chunks of $W = 10$ steps, and three LLM roles process each chunk:

1. **State maintainer.** Keeps a rolling summary with two parts: KnownFacts (files read, hypotheses, edits, test results) and Progress (stage, steps since KnownFacts last grew, re-read and repeat counts).
2. **State verifier.** Compares the summary with the raw steps and flags hallucinations, omissions and contradictions. The maintainer revises, for up to three rounds.
3. **Annotator.** Labels each step overthinking, overacting or calibrated, with a justification and a confidence level. Only high and medium confidence labels are kept.

The default judge is GPT-5.4. The authors report that labelling the axis-fitting corpus, about 2,000 trajectories, took about 23,000 judge calls, 209 million tokens and roughly 600 dollars, once.

### How good are the labels?

On 300 steps audited by humans, the judge reaches Cohen's kappa of 0.78. Kappa measures agreement after subtracting what chance would give, with 1 meaning perfect agreement.

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Overthinking | 0.87 | 0.84 | 0.85 |
| Overacting | 0.88 | 0.82 | 0.85 |
| Calibrated | 0.79 | 0.87 | 0.83 |

The calibrated class is the leakiest: about 21% of steps the judge calls calibrated are labelled as drift by humans. Cross-model kappa against Claude Opus 4.6, Kimi K2.6 and Grok-4.1-fast lands between 0.73 and 0.81. Relabelling with Claude Opus 4.6 and re-running the whole pipeline moves resolve rate by less than 1 point for all three steering variants.

## Turning labels into two directions

### Where to read the model

Reasoning models close their thinking block with a `</think>` token. It is the last moment before the action begins, so the authors treat it as the decision point. For each labelled step they take the hidden state at that token from every layer.

![One agent step drawn as a token strip, with the hidden state read and edited at the end-of-think token, after the reasoning and before the tool call](/imgs/blogs/tact-mitigating-overthinking-and-overacting-in-coding-agents-via-activation-3.webp)

The picture shows an asymmetry that I find useful, although the paper does not discuss it. Overthinking is a property of the reasoning that has already been written, so the state at `</think>` can look back on it. Overacting is a property of a tool call that has not been written yet. That may be one reason overacting is harder to read, but it is my hypothesis, not a tested result.

### Mean difference, balanced by problem

The direction is built with the oldest trick in representation engineering: subtract the average of one class from the average of the other. The twist is that the subtraction happens inside each problem first.

$$
v^{(\ell)}_{A\text{ vs }B} = \frac{1}{|J|}\sum_{j \in J}\left(\frac{1}{|S_A^j|}\sum_{t \in S_A^j} h_t^{(\ell)} \; - \; \frac{1}{|S_B^j|}\sum_{t \in S_B^j} h_t^{(\ell)}\right)
$$

The symbols are:

- $\ell$ is the layer, and $h_t^{(\ell)} \in \mathbb{R}^d$ is the hidden state of step $t$ at that layer.
- $J$ is the set of problems that contain both classes.
- $S_A^j$ and $S_B^j$ are the steps of problem $j$ labelled $A$ and $B$.

Why balance by problem? Suppose a hard Django task produces hundreds of overthinking steps, all with "Django" in their context. A pooled average would partly learn "this is Django". Differencing within a problem cancels what the two classes share.

A one-dimensional toy shows the effect. In problem one, drift steps average 4 and calibrated steps average 1, a difference of 3. In problem two the figures are 10 and 9, a difference of 1. The balanced axis is 2, whatever the step counts in each problem.

Each axis is scaled to unit length. Three are computed: overthinking versus calibrated, overacting versus calibrated, and overthinking versus overacting. Only the first two steer. The third points from one failure to the other, so pushing along it would swap one problem for another.

### Making the two knobs independent

The two raw axes are not perpendicular. Pushing on one would also move the reading on the other. TACT keeps the overthinking axis as it is and removes its shadow from the overacting axis, a Gram-Schmidt step:

$$
\hat v^{(\ell)}_{OA\perp} = \frac{\hat v_{OA} - (\hat v_{OA}\cdot \hat v_{OT})\,\hat v_{OT}}{\left\lVert \hat v_{OA} - (\hat v_{OA}\cdot \hat v_{OT})\,\hat v_{OT} \right\rVert_2}
$$

Here $\hat v_{OT}$ and $\hat v_{OA}$ are the unit overthinking and overacting axes at layer $\ell$ (I drop the layer superscript on the right). The dot product measures how much of one lies along the other.

![Gram-Schmidt in a plane: the part of the raw overacting direction that lies along the overthinking direction is removed, leaving a perpendicular axis](/imgs/blogs/tact-mitigating-overthinking-and-overacting-in-coding-agents-via-activation-1.webp)

In a toy plane with $\hat v_{OT} = (1, 0)$ and $\hat v_{OA} = (0.6, 0.8)$, the dot product is 0.6. Removing that shadow leaves $(0, 0.8)$, which normalises to $(0, 1)$.

The overthinking axis is chosen as primary because it separates classes better. The limitation is stated by the authors themselves: this makes the two edits geometrically independent, not causally independent. The model can still couple them in later layers.

## Steering while the agent runs

### A calibrated band

Steering needs a sense of "normal". On calibrated training steps only, TACT stores the centroid $\mu^{(\ell)}_{CAL}$ and, for each axis $a$, the standard deviation $\sigma^{(\ell)}_{CAL,a}$ of the projections. At run time it measures how far the current state sits from the centroid along each axis:

$$
p_{t,a} = \left(h_t^{(\ell)} - \mu^{(\ell)}_{CAL}\right)\cdot \hat v_a^{(\ell)}, \qquad \tau_{a,\ell} = k\,\sigma^{(\ell)}_{CAL,a}
$$

Here $p_{t,a}$ is a signed distance, $\tau_{a,\ell}$ is the half-width of the allowed band, and $k$ sets how many standard deviations count as normal.

The hook sits on the top $K = 10$ of Qwen's 64 layers, ranked on a validation split by how well the overthinking axis separates steps. It fires at the `</think>` position and leaves weights, prompts and sampling alone.

### Three ways to push

The paper tries three operators. The second equation below is the gated rule, where $\lambda$ sets correction strength and $\text{excess}(p, \tau)$ is how far $p$ sits outside the band, with its sign, and zero inside it:

$$
\text{Add: } h_t \leftarrow h_t + s\,(\hat v_{OT} + \hat v_{OA\perp}) \qquad
\text{Gate: } h_t \leftarrow h_t - \lambda\,\text{excess}(p_{t,a}, \tau_{a,\ell})\,\hat v_a
$$

- **Cap (TACT-CAP)** is the gate with $\lambda = 1$. It returns an out-of-band state to the nearest band edge.
- **Add (TACT-ADD)** shifts every time by a fixed amount $s$, negative meaning away from both failures. It needs no threshold.
- **Gate (TACT-GATE)** fires only outside the band, and corrects a fraction or a multiple $\lambda$ of the excess.

![The same drifted and in-band states under capping, gated and additive steering, on a toy number line with a band from minus two to plus two](/imgs/blogs/tact-mitigating-overthinking-and-overacting-in-coding-agents-via-activation-2.webp)

The toy line shows the personality of each. With a threshold of 2, a drifted state at 5 lands at 2 under capping, 3.5 under the gate with $\lambda = 0.5$, and 4.5 under additive steering with $s = -0.5$. A healthy state at 1 is untouched by the first two and moved to 0.5 by the third.

Two points about this design are my own observations. First, capping is two-sided, so a state far on the negative side gets pushed toward the failure direction, which the authors justify as conservative clipping of outliers. Second, $s$ is in raw activation units, while $\tau$ is in standard deviations. Activation scale changes across layers, so one additive $s$ means different relative pushes at different depths.

There is also a small wording clash. The additive method is described as a shift "at every forward pass", but the hook section says it fires only on the pass that produces `</think>`, and the limitations say TACT edits one state per step. I read the hook section as authoritative.

## Results

### The main table

The benchmarks are SWE-bench Verified (500 GitHub issues), Terminal-Bench 2.0 (89 terminal tasks) and CLAW-Eval (300 agent tasks, scored as pass@3). SWE-bench and Terminal-Bench use the mini-swe-agent scaffold, where every action is a bash call.

![Table 1 from Sui et al. (2026): resolve rate and steps for the base model, four prompt and reflection baselines, and three TACT variants](/imgs/blogs/tact-mitigating-overthinking-and-overacting-in-coding-agents-via-activation-fig4.webp)

| Average resolve rate (%) | Qwen3.5-27B | Gemma-4-26B-A4B-it |
| --- | --- | --- |
| Base model | 51.1 | 43.9 |
| Per-turn reminder | 50.5 | 44.2 |
| AgentDebug (needs a retry) | 53.8 | 45.7 |
| TACT-CAP | 53.2 | 45.6 |
| TACT-ADD | 56.7 | 48.4 |
| TACT-GATE | 56.9 | 48.7 |

Three readings stand out. A written reminder not to overthink or overact does essentially nothing. All three TACT variants beat the base model on every benchmark for both models. And capping, the gentlest operator, gives the smallest accuracy gain but the largest step savings: 55.7 steps against 75.2 on SWE-bench with Qwen, a 26% cut.

The baselines cover prompt reminders, plan re-injection (ReCAP), periodic reflection (AgentReflect) and a retry-based debugger (AgentDebug). The strongest, AgentDebug, adds 2.7 points on Qwen but needs at least two runs per task. Note that the steps column for AgentDebug reaches 116.4 on SWE-bench.

### What the ablations say

![Table 2 from Sui et al. (2026): removing one axis, orthogonalisation or layer selection, plus random and shuffled-label control directions](/imgs/blogs/tact-mitigating-overthinking-and-overacting-in-coding-agents-via-activation-fig5.webp)

On SWE-bench with Qwen, the full method reaches 73.3% against a 67.0% base:

- Dropping the overacting axis costs 2.1 points. Dropping the overthinking axis costs 3.7.
- Skipping orthogonalisation costs 2.8 points.
- Hooking all 64 layers instead of 10 costs 4.9 points.
- Random orthogonal directions give 66.4% and shuffled-label directions give 65.9%, both below base.

The last line is the most convincing control in the paper. Pushing on the hidden state by itself does not help, so the direction matters.

A further causal check steers in the positive direction on held-out tasks. Adding the overthinking axis raises the judged overthinking ratio from 8.6% to 22.3% while moving overacting by under 2 points, and the reverse holds for the overacting axis.

### The strength sweep, and a dip nobody explains

![Resolve rate against the strength setting for capping, additive and gated steering on SWE-bench Verified with Qwen3.5-27B](/imgs/blogs/tact-mitigating-overthinking-and-overacting-in-coding-agents-via-activation-4.webp)

The authors read these sweeps as ordinary sweet spots: too weak leaves drift, too strong disturbs good steps. That fits the additive panel, where $s = +0.5$ (pushing toward the failures) drops to 63.0% and $s = -2.0$ to 64.8%.

The gated panel does not fit. It goes 73.3 at $\lambda = 0.5$, then 69.1 at $\lambda = 1.0$, then 71.6 at $\lambda = 1.5$, then 69.0 at $\lambda = 2.0$. A smooth dose-response curve would not dip and recover like that. My reading is that differences of a few points here are within run-to-run noise or depend on chaotic rollouts, though no repeated seeds are reported to check it.

The paper also calls the gate the most stable operator. Across the settings tried, capping actually spans a narrower range (67.1 to 69.1) than the gate (69.0 to 73.3). The gate has the better floor, not the smaller spread.

## How good are the axes?

![Figure 5 from Sui et al. (2026): per-problem AUC across 64 layers for three contrasts, and a three-class LDA projection at layer 14](/imgs/blogs/tact-mitigating-overthinking-and-overacting-in-coding-agents-via-activation-fig3.webp)

AUC is the chance that a random drift step scores higher on the axis than a random calibrated step. The paper computes it per problem. As a toy, drift scores of 3 and 1 against calibrated scores of 0.5, 2 and -1 win 5 of 6 pairs, an AUC of 0.83.

The headline figures are 0.91 for overthinking versus calibrated at layer 3, 0.89 for overthinking versus overacting at layer 17, and 0.77 for overacting versus calibrated in late layers.

The legend of panel (b) also gives the label mix: 1,198 overthinking, 3,441 overacting and 7,887 calibrated steps. That is roughly 10%, 27% and 63% (my calculation). Overacting is almost three times as common as overthinking, yet it is the harder of the two to read.

Here the text and the figure part ways. The paper says overthinking AUC stays above 0.86 through about layer 20 and then "drops below 0.7 in the late layers", and it uses that to explain why hooking all 64 layers hurts. The appendix says overacting AUC "falls below 0.7" in early and middle layers. In panel (a), neither curve goes below 0.7: overthinking levels off around 0.85 to the last layer, and overacting climbs steadily from about 0.72 to 0.78.

So the layer-selection gain (73.3 against 68.4) is real as reported, but the stated reason for it is not what the plot shows. A different reason, such as ten edits being less disruptive than 64, would fit just as well. The ablation does not separate them.

The LDA scatter in panel (b) shows three clouds with visible overlap at the edges. Linear discriminant analysis picks its axes to separate the labels, so it flatters separability, and I would not read it as independent evidence.

### Are the axes just length detectors?

The authors regress out reasoning token count and step index from the projections. Overthinking AUC falls from 0.91 to 0.87 and overacting from 0.77 to 0.73. Manual review of 300 held-out steps finds that 86% of the highest overthinking projections and 83% of the highest overacting ones match their definitions, while 79% of near-centroid steps are productive.

This rules out the crudest confounds. It does not rule out others, such as "the recent observation was a repeat", which a linear probe could read off the context. The site has a related cautionary tale in [linear probes that detect task format rather than reasoning mode](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta).

## Transfer, harm and cost

Axes fitted on SWE-bench Verified, applied unchanged with the gate, move SWE-bench Multilingual from 66.3 to 70.5% and SWE-bench Pro from 47.8 to 51.4%. No relabelling or retuning was needed.

Steering can also break runs that would have succeeded. On 100 sampled tasks with four paired runs each, the harmful flip rate is about 3.2%. To produce a net gain of 6.3 points, rescued runs would need to be near 9.5% (my calculation, assuming the sample matches the full set).

On cost, the authors estimate that steered Qwen reaches 73.3% at about 0.097 dollars per task, against 75.6% at about 0.770 for Claude Opus 4.6, and above 72.8% for GPT-5.2-Codex and 69.6% for Gemini 3 Pro. These are estimates from third-party API pricing for self-hosted models, and they exclude the one-off labelling cost. The 73.3 against 72.8 gap is half a point, about 2.5 tasks on 500.

## What is load-bearing, and what might not transfer

The result leans on a few conditions of this setup:

- **An explicit think-action boundary.** Models without a `</think>` token need another hook point and a refit.
- **Residual access.** This works on open-weight models only.
- **Domain-specific definitions.** A browsing agent revisiting a page may be checking for updates rather than looping, as the authors note.
- **Greedy correction.** Hard bugs require exploring dead ends, and genuine uncertainty can look like overthinking.

## Critique

**What is strong.** The problem is well chosen, the controls (random and shuffled directions, positive steering, confound regression) are the right ones, and the cross-judge and cross-benchmark checks go further than most steering papers.

**What is weak.** The main table has no error bars or repeated seeds. My rough binomial estimate of the standard error is about 2.1 points on 500 tasks and about 5 points on 89, so the Terminal-Bench gain of 5.7 points amounts to about five tasks. The models and tasks are the same across rows, so paired comparisons would be tighter than this, but the paper reports none.

The evaluation split is also unclear. The paper describes three problem-disjoint splits (axis training, axis validation, evaluation) without giving their sizes. Some printed rates, such as 73.3, are not whole fractions of 500 tasks, which suggests averaged runs or a subset (my inference). Which of these it is changes how much to trust small gaps.

**Missing ablations.** I would want the same hook at other token positions, a comparison with the [assistant axis](/blog/paper-reading/ai-interpretability/the-assistant-axis-situating-and-stabilizing-the-default-persona-of-language-models) style capping the paper cites as closest precedent, and layer sets matched in size but chosen at random. For a related failure in single-response reasoning, see [manifold steering against overthinking](/blog/paper-reading/ai-interpretability/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering), where a plain direction degrades as strength grows.

**What would change my mind.** If five seeds per condition showed the gate beating the base by more than twice the seed spread, and if randomly chosen 10-layer sets fell clearly below the AUC-ranked set, I would treat the method as established. If the gains vanished under those tests, I would read the current numbers as rollout variance with a suggestive probe on top.

My verdict: the existence of a readable overthinking direction looks solid. The size of the steering gain is plausible and unverified.

## References

- Sui, Y. et al. (2026). *TACT: Mitigating Overthinking and Overacting in Coding Agents via Activation Steering.* NeurIPS 2026. [arXiv:2605.05980](https://arxiv.org/abs/2605.05980), [poster page](https://neurips.cc/virtual/2026/poster/150484).
- [The assistant axis: stabilizing a model's default persona](/blog/paper-reading/ai-interpretability/the-assistant-axis-situating-and-stabilizing-the-default-persona-of-language-models), the long-context steering precedent TACT cites.
- [Mitigating overthinking with manifold steering](/blog/paper-reading/ai-interpretability/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering), a single-response cousin of this problem.
- [Probes that read task format instead of reasoning mode](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta), a reason to test what a separable direction actually measures.
