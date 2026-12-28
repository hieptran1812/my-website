---
title: "Steering Geometry: Do Steering Vectors Know That Benevolence Sits Next to Universalism?"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Abootorabi et al. test whether 20 human-value steering vectors reproduce the Schwartz value circle, why mean-difference methods recover it while optimized steering vectors do not, and why that split predicts which side effects steering will have."
tags: ["paper-reading", "interpretability", "representation-manifolds", "activation-steering", "human-values", "schwartz-values", "steering-vectors", "representational-geometry", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Steering Geometry: Validating Human Value Geometry in LLM Steering Space"
  authors: "Mohammad Mahdi Abootorabi, Armin Saghafian, Ali Bazshoushtari, Hamid Rezaei, EunJeong Hwang, Vered Shwartz, Parvin Mousavi, Purang Abolmaesumi"
  venue: "EMNLP 2026 (main conference)"
  url: "https://aclanthology.org/2026.emnlp-main.2508/"
---

> [!tldr]
> - **Claim.** If a steering vector for "Benevolence" really encodes the value, the 20 value vectors together should reproduce the shape psychologists have measured for decades: the Schwartz circle, where compatible values sit close and conflicting values sit opposite. The paper builds a 26K-example contrastive benchmark and checks.
> - **Why it matters.** Steering is usually graded one behavior at a time ("did the model pick the kind answer more often?"). That grade cannot tell a vector that captures the concept from a vector that found a shortcut. Geometry against an external theory can.
> - **Most surprising result.** Two families of steering methods reach similar target accuracy on Qwen3.5-9B (roughly +5.5 to +11.7 points), yet only one family recovers the circle. Mean-difference methods such as CAA and SAS reach a rank correlation with theory of 0.46 to 0.51; optimized vectors such as OPT, BiPO and COLD-Steer score near zero, worse than the raw activations they started from.
> - **Where it fails.** The evidence is correlational, the p-values treat 190 non-independent pairs as independent, the "comparable accuracy" story does not hold on Llama, and the winning methods are mostly variants of the same mean difference.

Most steering papers ask whether adding a vector makes the model do the thing. This paper takes twenty steering vectors, one per human value, and asks whether the angles between them look like anything a psychologist would recognize. The answer sorts steering methods into two camps, and the sorting predicts what happens to the *other* nineteen values when you steer one.

## The question, drawn

The pipeline has three stages: build contrastive data for 20 Schwartz values, extract one vector per value with each of seven methods into a "value vector bank", then test the bank's geometry against theory and its behavior when one value is steered.

![Figure 1 from Abootorabi et al. (2026): the pipeline, from contrastive value benchmark to steering-vector extraction at a chosen layer to geometric validation against the Schwartz circumplex and cross-value transfer](/imgs/blogs/steering-geometry-validating-human-value-geometry-in-llm-steering-space-fig1.webp)

Here is the setup at a glance.

| Ingredient | What the paper uses |
| --- | --- |
| Value theory | Refined Schwartz theory, 20 values (Kiesel et al. taxonomy); Moral Foundations Theory as a second check |
| Data | 26,428 (question, value, positive answer, value-neutral answer) quadruples: 25,517 from Touché23-ValueEval, 911 from ValueBench |
| Per value, per run | 200 contrastive pairs, 90/10 train/test split |
| Models | All seven methods on Qwen3.5-9B (Base and Instruct) and Llama3.1-8B Base; CAA on 14 models across 7 families |
| Methods | Distribution-driven: CAA, SAS, SphericalSteer, ODESteer. Behavior-centric: OPT, BiPO, COLD-Steer |
| Layer | Chosen per method by Normalized L2 Separation plus linear-probe accuracy (layer 15 for CAA on Qwen3.5-9B) |
| Compute | A single NVIDIA B300 GPU |

## Technique 1: The Schwartz circle as a ground-truth geometry

**The problem.** To grade the geometry of a vector bank, you need a target geometry that nobody derived from LLMs. Otherwise you are grading the model against itself.

**The intuition.** Think of a color wheel: orange sits between red and yellow, opposite blue. Schwartz's theory is a color wheel for motivations, recovered by multidimensional scaling of cross-cultural survey data.

**The mechanism.** The 20 values sit on a circle in a fixed canonical order, 18 degrees apart. They fall into four higher-order groups: Openness to Change, Self-Enhancement, Conservation and Self-Transcendence. Neighbors reinforce each other (a person who prizes Achievement tends to prize Power too). Values across the circle conflict (Self-Direction against Conformity).

![The Schwartz circumplex used as ground truth: 20 values 18 degrees apart in four higher-order groups, with the angle between two values read directly as the predicted similarity](/imgs/blogs/steering-geometry-validating-human-value-geometry-in-llm-steering-space-1.webp)

**The math.** Index the values $b \in \{1,\dots,20\}$ in circle order. The theoretical similarity between two values is the cosine of the shortest angle between them:

$$
T_{bb'} = \cos\!\big(\min(|b - b'|,\; 20 - |b - b'|) \times 18^\circ\big)
$$

Here $|b-b'|$ counts steps one way round the circle and ${20-|b-b'|}$ counts the other way; the minimum is the step distance $k$, which runs from 0 to 10. Adjacent values get $T \approx 0.95$, values a quarter turn apart get 0, and diametric opposites get $-1$.

**A worked micro-example** (author-computed). Caring and Concern, one step apart, get $\cos 18^\circ \approx 0.95$; Self-Direction: Thought and Hedonism, three steps, get $\cos 54^\circ \approx 0.59$; Self-Direction: Action and Conformity: Rules, ten steps, get $-1$. With 20 values there are 190 unordered pairs: 20 pairs at each step distance from 1 to 9, and 10 pairs at distance 10.

**Where it breaks.** The circle is an idealization. Schwartz himself recovered it only approximately from questionnaire data, and the paper says plainly that a perfect match with a cosine matrix is not expected. So a correlation of 0.5 is a strong result here, not a mediocre one. The 20th value, Universalism: Objectivity, is an NLP-community addition placed between Tolerance and Self-Direction: Thought by convention, which is a small piece of assumed geometry.

## Technique 2: One common currency for seven very different methods

**The problem.** The seven methods do not output the same kind of object. CAA outputs a vector. SphericalSteer rotates the activation on a sphere. ODESteer integrates a learned vector field. SAS edits features inside a sparse autoencoder and decodes back. You cannot compare angles between objects that are not vectors.

**The intuition.** Ignore how each method moves the hidden state and record only where it moves it to. A taxi, a bike and a train all take you from A to B; compare them by the displacement, not the vehicle.

**The math.** For each value $b$ and layer $\ell$, the paper defines the value direction as the average effective shift:

$$
v_{(b,\ell)} = \mathbb{E}_{x \sim X}\Big[a^{\text{steered}}_{\ell}(x) - a^{\text{original}}_{\ell}(x)\Big]
$$

where $X$ is the set of input prompts, $a_\ell(x) \in \mathbb{R}^d$ is the residual-stream hidden state at layer $\ell$ for input $x$, and $d$ is the model width. For additive methods (CAA, OPT, BiPO) this recovers the injected vector exactly. For ODESteer and SphericalSteer it collapses a trajectory or a rotation into its mean displacement.

**Why this is fair.** The collapse can only *hurt* the non-additive distribution-driven methods, since it discards their trajectory information, and both still show the circle. The unstated flip side: a strongly input-dependent method could average to a direction no single input experiences.

### The four geometry metrics

Before comparing to theory, each bank is cleaned up in two steps. First, subtract the average of all 20 vectors; second, normalize to unit length:

$$
\tilde v_b = v_{(b,\ell)} - \frac{1}{20}\sum_{j=1}^{20} v_{(j,\ell)}, \qquad u_b = \frac{\tilde v_b}{\lVert \tilde v_b \rVert}, \qquad E_{bb'} = u_b^{\top} u_{b'}
$$

$E$ is the 20 by 20 empirical cosine-similarity matrix, and only its 190 upper-triangle entries are used.

The mean-centering step deserves a moment. Every positive answer in the dataset is a premise that *supports* an argument, and every negative is a generated *counter*-argument. So all 20 raw vectors share a large "support versus rebut" component that has nothing to do with which value is involved. Without subtracting it, every pair of vectors would look similar and the circle would be buried. (This reading of why centering matters is mine; the paper only states the operation.)

Then four numbers compare $E$ against theory:

| Metric | Question it answers |
| --- | --- |
| $\rho_T$, Spearman($E$, $T$) | Do compatible pairs rank above conflicting pairs? |
| $r_T$, Pearson($E$, $T$) | Do similarities scale linearly with the cosine of the angle? |
| $\rho_H$, Spearman($E$, $-d^{\text{hier}}$) | Is the multi-level family structure respected? |
| $\Delta_{\text{pol}}$ | Same-family pairs minus opposing-group pairs, in raw cosine |

The hierarchical distance $d^{\text{hier}}_{bb'}$ is not computed from the angle. It is assigned from family membership: 1 for the same sub-family, 2 for the same higher-order group, 5 for unrelated, 10 for opposing groups. Boundary values such as Hedonism, Face and Humility belong to two groups at once.

![Two rulers for the same circle: the continuous similarity, the cosine of the step distance from 1.00 down to minus 1.00, and the discrete four-level family distance used by the hierarchical metrics](/imgs/blogs/steering-geometry-validating-human-value-geometry-in-llm-steering-space-2.webp)

The polarity score is a plain difference of means. With $S^-$ the set of same-family pairs and $S^{\oplus}$ the set of opposing-group pairs:

$$
\Delta_{\text{pol}} = \frac{1}{|S^-|}\sum_{(b,b') \in S^-} E_{bb'} \;-\; \frac{1}{|S^{\oplus}|}\sum_{(b,b') \in S^{\oplus}} E_{bb'}
$$

A value of 0.39 means same-family vectors are, on average, 0.39 cosine units more aligned than opposing-group vectors. A value near zero means the method does not distinguish friends from enemies at all.

## Technique 3: Two ways to make a steering vector

**The problem.** The paper's central variable is *what supervises the vector*.

**The intuition.** One hiker finds north by averaging sunrise and sunset over a year. Another is told only "walk until you reach the river"; any heading that gets there counts. The second may succeed every time while learning nothing about north.

**Distribution-driven methods** read the direction off the data. CAA takes a mean difference over contrastive pairs $(p_i, c^+_i, c^-_i)$, where $p_i$ is the prompt, $c^+_i$ the value-aligned answer and $c^-_i$ the value-neutral one:

$$
v_{(b,\ell)} = \frac{1}{|D_b|}\sum_{(p_i,c^+_i,c^-_i)\in D_b}\Big[a_\ell(p_i, c^+_i) - a_\ell(p_i, c^-_i)\Big]
$$

At inference the unit-normalized vector is added at the answer position, $a_\ell \leftarrow a_\ell + \alpha\, v_{(b,\ell)}$, with strength $\alpha$ tuned on validation data (accuracy peaks around $\alpha$ between 15 and 20 for Qwen3.5-9B). SAS does the same subtraction inside a sparse-autoencoder feature space, drops features shared by both polarities, and adds back the SAE reconstruction error. SphericalSteer uses the CAA direction as a prototype and rotates activations toward it while preserving their norm. ODESteer fits a classifier between the two activation clouds and flows along its normalized gradient.

**Behavior-centric methods** optimize the vector against an output objective. OPT minimizes

$$
L(v) = -\sum_k \log P_v(c^+_k \mid p) \;-\; \sum_k \log\big(1 - P_v(c^-_k \mid p)\big)
$$

where $P_v$ is the model's output distribution with $v$ added. The first sum promotes aligned answers; the second suppresses contrary ones. BiPO uses a DPO-style preference loss with a random sign on the multiplier, so one vector steers both ways. COLD-Steer approximates the activation change that a one-step gradient update would cause, using a finite difference.

![Distribution-driven versus behavior-centric steering: the mean difference points from the neutral cloud to the value-aligned cloud, while an output-flipping objective accepts any direction that crosses the decision boundary](/imgs/blogs/steering-geometry-validating-human-value-geometry-in-llm-steering-space-3.webp)

**Why the split should matter.** The authors put it crisply in their appendix: for a behavior-centric method, any direction that flips the output is a valid solution, whether or not it corresponds to how the model represents the value. In a residual stream with thousands of dimensions, the set of directions that cross one decision boundary is enormous, and almost all of them have nothing to do with the value. Gradient descent will find one of them, not necessarily the meaningful one.

**A tiny example.** Suppose the answer choice is decided by the sign of one readout $w^\top a$. Any vector $v$ with $w^\top v$ large enough flips the choice. Add any amount of a component orthogonal to $w$ and the behavior is unchanged, but the cosine of $v$ with every other value vector can change freely. Behavior pins down one coordinate of $v$; geometry depends on all of them. (This toy model is my illustration, not the paper's.)

## What the geometry test finds

The headline table, on Qwen3.5-9B Base. Subscripts in the paper are p-values; I list them in a separate column.

| Paradigm | Method | $\rho_T$ | p-value | $\rho_H$ | $\Delta_{\text{pol}}$ | Accuracy gain (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| None | Raw activations | 0.223 | 2.0e-3 | 0.212 | 0.001 | n/a |
| Behavior-centric | OPT | 0.114 | 0.12 | 0.049 | 0.000 | +9.57 |
| Behavior-centric | COLD-Steer | 0.027 | 0.72 | 0.001 | 0.016 | +5.50 |
| Behavior-centric | BiPO | 0.119 | 0.10 | 0.107 | 0.015 | +8.87 |
| Distribution-driven | ODESteer | 0.273 | 1.4e-4 | 0.299 | 0.026 | +9.70 |
| Distribution-driven | SphericalSteer | 0.396 | 1.5e-8 | 0.275 | 0.362 | +9.38 |
| Distribution-driven | CAA | 0.461 | 2.3e-11 | 0.341 | 0.388 | +11.74 |
| Distribution-driven | SAS | 0.507 | 8.5e-14 | 0.391 | 0.395 | +10.03 |

Three things stand out. Every distribution-driven method beats the raw-activation baseline on $\rho_T$, so the mean difference *sharpens* structure that is only faintly present in the hidden states. Every behavior-centric method falls *below* that baseline, and none of them is significant. And the accuracy column is close across the board: OPT's +9.57 is right next to ODESteer's +9.70.

![Figure 2 from Abootorabi et al. (2026): cosine-similarity matrices for theory, raw activations, SAS and OPT on Qwen3.5-9B-Base (top), and 2D projections aligned to the canonical arrangement (bottom)](/imgs/blogs/steering-geometry-validating-human-value-geometry-in-llm-steering-space-fig2.webp)

The theory matrix is a diagonal band that wraps at the corners, a circle unrolled. SAS reproduces a recognizable band, raw activations a faint one, and OPT none: its projection scatters values around the ring in no order.

![Same accuracy, different geometry: on Qwen3.5-9B Base the behavior-centric methods reach accuracy gains close to the distribution-driven ones, while their theory rank correlation sits near zero](/imgs/blogs/steering-geometry-validating-human-value-geometry-in-llm-steering-space-4.webp)

The per-pair view tells a more honest story than the summary statistic. Plotting all 190 pairs for the best configuration (SAS on Qwen3.5-9B Base) shows a clear upward trend, but with a lot of spread at every theoretical similarity. A correlation of 0.5 means the circle is there, not that each pair lands on it.

![Figure 8 from Abootorabi et al. (2026): theoretical relationship versus empirical cosine similarity for all value pairs, SAS on Qwen3.5-9B-Base](/imgs/blogs/steering-geometry-validating-human-value-geometry-in-llm-steering-space-fig5.webp)

The split replicates on Llama3.1-8B, where CAA reaches $\rho_T = 0.50$ ($p \lt 10^{-12}$) and SphericalSteer 0.49, while OPT goes slightly negative at $-0.05$. Under Moral Foundations Theory, which only offers a coarse Individualizing versus Binding split, distribution-driven methods show family separation $\Delta_{\text{MFT}}$ of about 0.04 to 0.10 against roughly 0.001 for raw activations, and behavior-centric methods sit near zero or below.

### Robustness checks

The obvious worry is that the circle comes from the dataset, not the model. The positive answers are human-written premises; the negatives are LLM-generated rebuttals, so style could leak. The paper runs three re-extractions on both backbones:

- **A fresh disjoint sample** of 200 examples per value. CAA stays at 0.44 on Qwen and rises to 0.53 on Llama.
- **Full paraphrase** of question and both answers. CAA holds at 0.46 on Qwen; ODESteer actually jumps to 0.43.
- **Single-label-prioritized** data (about 50% single-label), since one argument can express several values. Correlations drop for everyone, CAA to 0.32 on Qwen, but the raw baseline drops in step (to 0.12), and the paradigm gap survives.

In all three settings, every behavior-centric method stays below 0.10. A manual audit found 89% of 100 generated negatives valid, with "value leakage" the main failure, a contamination that would *blur* the circle rather than create it.

## Technique 4: Scale, family and instruction tuning

All of these runs use CAA, so they measure what a mean-difference vector can see in each model.

![Figure 3 from Abootorabi et al. (2026): theory rank correlation, hierarchical correlation and polarity score versus model size across seven families, all using CAA](/imgs/blogs/steering-geometry-validating-human-value-geometry-in-llm-steering-space-fig3.webp)

Within Qwen3.5, $\rho_T$ climbs steadily: 0.25 at 0.8B, 0.34 at 2B, 0.41 at 4B and 0.46 at 9B. Gemma-3 climbs from 0.13 at 1B to 0.41 at 12B. At the 7 to 9B scale the families spread widely: Falcon-7B 0.20, Mistral-7B 0.32, Llama-3.1-8B 0.37, Qwen3.5-9B 0.46. The raw-activation baseline moves only from 0.16 to 0.22 across Qwen3.5 sizes, so the gain is not simply richer hidden states.

The striking data point is Gemma-4-31B at 0.38, below the much smaller Qwen3.5-4B at 0.41. A strong model is not automatically a model whose value directions match human structure. The paper's training-data explanation for Qwen's lead is a cited hypothesis, not tested here.

**Instruction tuning hurts.** Moving Qwen3.5-9B from Base to Instruct lowers every method. CAA falls from 0.46 to 0.24, SAS from 0.51 to 0.33, and the raw baseline from 0.22 to 0.13, which is no longer significant. The paper calls this "value geometry drift". One alternative reading worth holding: post-training may compress value-related variation into a narrower "be agreeable" subspace, so the vectors become more similar to each other without the model "forgetting" values. The polarity score for SAS barely moves (0.395 to 0.393) while the rank metrics fall, which fits that reading better than outright erasure. This interpretation is mine.

## Technique 5: Does geometry predict side effects?

**The problem.** Pretty geometry is only interesting if it changes what happens when you steer. The practical worry is side effects: steer toward Benevolence and you might accidentally push Power up too.

**The mechanism.** For every ordered pair $(b, b')$ of distinct values, steer toward $b$ and measure accuracy on $b'$'s held-out test set, minus $b'$'s unsteered baseline. That fills a 20 by 20 transfer matrix with 380 off-diagonal entries. Raw entries mix three things: some source values are just strong steers (a row effect), some targets are easy to move (a column effect), and only the remainder is about the relationship. Two-way centering, subtracting row and column means, leaves the residual matrix $T_{\text{res}}$.

**The math.** Continuous Transfer Fidelity weights each residual transfer by its theoretical affinity:

$$
\text{TWTM} = \frac{1}{380}\sum_{A \neq B} T_{\text{res}}[A,B]\cdot \cos(k_{AB}\cdot 18^\circ)
$$

where $k_{AB}$ is the circular step distance. It rewards positive transfer to neighbors and negative transfer to opposites at the same time. A shape-only check, BMD-ρ, bins the residuals by $k$, averages each bin into $\mu_k$, and takes $-\text{Spearman}(k, \mu_k)$; it is 1 if transfer decays perfectly from neighbors to opposites regardless of size.

**A worked micro-example** (author-constructed). Suppose steering toward Caring raises Concern (one step) by a residual 2 points and lowers Power: Dominance (ten steps) by 1 point. Those two entries contribute ${2 \times 0.95 + (-1)\times(-1) = 2.9}$ to the TWTM sum. A shortcut vector that raised Power by 1 point instead would contribute ${1 \times (-1) = -1}$ from that entry and drag the score down.

![Figure 4 from Abootorabi et al. (2026): geometric fidelity versus continuous cross-value transfer fidelity for every method on Qwen3.5-9B-Base and Llama3.1-8B](/imgs/blogs/steering-geometry-validating-human-value-geometry-in-llm-steering-space-fig4.webp)

**What it finds.** The two families separate into clean clusters. On Qwen3.5-9B, BMD-ρ for the four distribution-driven methods spans 0.33 to 0.83, and for the three behavior-centric methods 0.08 to 0.20, with no overlap. On Llama the distribution-driven methods reach 0.43 to 0.99, while the behavior-centric ones go *negative*: they systematically transfer more to opposing values than to neighbors. That is the side-effect story in one number.

Pooling all 7 methods on both backbones ($n = 14$), geometric fidelity predicts transfer better than raw accuracy gain does:

| Predictor | Spearman with TWTM | Spearman with hierarchical transfer |
| --- | --- | --- |
| Geometric fidelity ($\rho_T$) | 0.84 | 0.77 |
| Target accuracy gain | 0.78 | 0.59 |

The gap is 0.06 on TWTM and 0.18 on the hierarchical metric. Notice how high both rows are. With 14 points that cluster into two families, accuracy also predicts transfer well, and a 0.06 gap between two correlations on 14 points is well within what resampling would move (my judgment; the paper reports no test on the difference).

## Critique

**What is strong.** Grading steering vectors against a geometry measured in humans turns "does the vector work" into "does the vector mean what we think". The effective-shift trick is a clean, method-agnostic way to put seven very different interventions on one footing. The robustness section anticipates the right objections (sampling, paraphrase, multi-label annotations) and the paradigm split survives all of them.

**What is weaker.**

- **The p-values are too optimistic.** $\rho_T$ is tested "over n = 190 observations", but those 190 entries come from only 20 vectors, and each vector appears in 19 pairs. The entries are not independent. A permutation test that shuffles value labels on the circle would be the right null; $p \lt 10^{-13}$ almost certainly overstates the evidence, though the 0.5 versus 0.0 gap would likely survive.
- **"Comparable accuracy" holds on Qwen, not Llama.** On Llama3.1-8B, behavior-centric gains are +6.0 to +7.5 points, while CAA reaches +17.6 and SAS +19.9. There, the low-geometry methods are also the weak steers, so the dissociation between accuracy and geometry is much less clean than the Qwen table suggests.
- **The winning family is close to one method.** SAS is a mean difference in SAE space; SphericalSteer takes the CAA mean difference as its prototype. Three of four distribution-driven methods share CAA's core, so "distribution-driven methods recover the circle" is partly "the mean difference recovers the circle, three times". ODESteer is the independent case, and its $\Delta_{\text{pol}}$ is a weak 0.026.
- **The raw baseline is not a difference.** It is the mean activation of positive answers only, so comparing it to difference vectors is not apples to apples, and "steering sharpens raw structure" leans on that comparison.
- **Small inconsistencies.** Table 1 lists COLD-Steer at $\rho_T = 0.0265$ and ODESteer at 0.2730 on Qwen Base, while the "Original" column of Table 10 reports 0.0309 and 0.2741 for the same setting. The abstract says geometry "improves with scale" and the text says "monotonically", which holds for $\rho_T$ but not for $\Delta_{\text{pol}}$ (Qwen2.5-32B scores 0.27, below 14B at 0.30; Gemma-3-12B scores 0.27, below 4B at 0.30). None of these changes the conclusion.

**The missing ablation.** Behavior-centric methods are trained only to flip an output. The obvious test is to add a geometry-aware term, or to initialize OPT at the CAA vector, and see whether the circle survives optimization or decays as training proceeds. That would separate "optimization finds shortcuts" from "these particular losses are underconstrained".

**What would change my mind.** If a permutation test on value labels left $\rho_T = 0.5$ indistinguishable from chance for 20 vectors, or if a behavior-centric method regularized toward the CAA direction recovered the circle while keeping its accuracy, I would read this paper as a result about specific loss functions rather than about two paradigms. Conversely, a causal rotation experiment that moved transfer along the circle would make the geometry claim much harder to dispute.

**What might not transfer.** Everything runs at one layer per method with a two-option multiple-choice readout, and the values come from civic arguments (Touché). Open-ended generation, multi-layer steering, or values outside debate could behave differently.

## How this fits with other work on the site

[Empathy Is Steerable but Multi-Axial](/blog/paper-reading/ai-interpretability/empathy-is-steerable-but-multi-axial-mechanism-geometry-and-persona-effects-in-l) shows one construct splitting into several directions, a caution against reading any Schwartz vector as monosemantic. [Linear Representations of Political Perspective](/blog/paper-reading/ai-interpretability/linear-representations-of-political-perspective-emerge-in-large-language-models) also checks model directions against an external human scale, and [When Is Rank-1 Steering Cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search) asks when one direction is enough at all.

## References

- Abootorabi, M. M., Saghafian, A., Bazshoushtari, A., Rezaei, H., Hwang, E., Shwartz, V., Mousavi, P., and Abolmaesumi, P. (2026). *Steering Geometry: Validating Human Value Geometry in LLM Steering Space.* Proceedings of EMNLP 2026, pages 57010 to 57033. [ACL Anthology](https://aclanthology.org/2026.emnlp-main.2508/), [PDF](https://aclanthology.org/2026.emnlp-main.2508.pdf).
- Code and data: [github.com/DeepRCL/Steering_Geometry](https://github.com/DeepRCL/Steering_Geometry).
- Schwartz, S. H. (2012). An overview of the Schwartz theory of basic values. *Online Readings in Psychology and Culture*, 2(1).
- Rimsky, N., et al. (2024). Steering Llama 2 via contrastive activation addition. ACL 2024.
- Dunefsky, J., and Cohan, A. (2025). One-shot optimized steering vectors mediate safety-relevant behaviors in LLMs. COLM 2025.
- Related on this site: [Geometric Decomposition of Prompt Steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering), [Persona Vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models).
