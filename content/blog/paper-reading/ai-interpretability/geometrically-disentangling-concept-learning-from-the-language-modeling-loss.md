---
title: "Concept Energy: Watching the Language Modeling Loss Push on One Concept at a Time"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Wang, Mallinar, Belkin and Warstadt project the next-token loss's gradient geometry onto probe-defined concept subspaces across Pythia pretraining, and find that this Concept Energy usually peaks before the concept becomes most decodable, sometimes more than once."
tags: ["paper-reading", "concept-energy", "agop", "linear-probing", "developmental-interpretability", "training-dynamics", "pythia", "representation-geometry", "interpretability", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/geometrically-disentangling-concept-learning-from-the-language-modeling-loss-fig1.webp"
excerpt: "A probe tells you a concept can be read out. Concept Energy tells you whether the loss is currently pushing on the directions that encode it, and the two clocks do not tick together."
paper:
  title: "Geometrically Disentangling Concept Learning from the Language Modeling Loss"
  authors: "Yupei Wang, Neil Mallinar, Mikhail Belkin, Alex Warstadt"
  venue: "NeurIPS 2026 (poster); read from arXiv 2611.18933v1"
  url: "https://arxiv.org/abs/2611.18933"
---

> [!tldr]
> **What it claims.** One training loss, next-token prediction, teaches a language model hundreds of concepts. The paper measures, at each checkpoint, how much of that loss's gradient sensitivity falls inside the subspace a linear probe uses to read out one concept. After subtracting a control probe, this is **Concept Energy**.
>
> **Why it matters.** It joins two views of training that usually live apart: "can I decode the concept?" (probes) and "what is the optimizer doing?" (loss geometry). The result is a per-concept clock for when the loss is actively engaged with a concept.
>
> **Most surprising result.** In Pythia-410M and Pythia-1B, the first Concept Energy peak comes before the steepest rise in probe decodability for 11 and 9 of 12 concepts. And while decodability climbs once and stays flat, about 45% of layer trajectories show more than one energy peak.
>
> **Where it fails.** Concept Energy is a gradient-alignment measure, not a causal one. The precedence result depends heavily on which energy peak you call "the" event: switch to the global maximum or the half-area point and the 11/1/0 count for Pythia-410M drops to 8/2/2 and 4/5/3.

I read this from the arXiv version (2611.18933v1, 13 November 2026), which states it was accepted at NeurIPS 2026. Every number below is from that PDF unless I label it as author-computed.

![Figure 1 from Wang et al. (2026): min-max scaled decodability (probe selectivity) and Concept Energy across Pythia-1B pretraining at layer 3, for unigram log-probability, part-of-speech and noun supersense, with event markers](/imgs/blogs/geometrically-disentangling-concept-learning-from-the-language-modeling-loss-fig1.webp)

In each panel above, decodability rises and stays up, while Concept Energy peaks once and falls back (POS) or peaks, dips and climbs again (unigram log-probability). The paper asks what that second curve is and whether its timing means anything.

## 1. The question behind the metric

Developmental interpretability asks how a model's internals change across training. The paper sorts prior work into two camps.

- **Concept-centric** work picks a concept (say, part-of-speech), trains a probe at every checkpoint, and plots probe accuracy over time. You learn when the concept becomes readable. You do not learn whether the training objective was doing anything about it at that moment.
- **Optimization-centric** work starts from the loss: the local learning coefficient, gradient statistics, or crosscoders across checkpoints. You learn when the model as a whole goes through stages. You do not learn which named concept a stage is about.

The authors want both: a named concept, and what the loss is doing to it. Their hypothesis is **geometric precedence**. Earlier work found hidden progress before abrupt jumps (circuits forming before grokking), so a concept-specific signal in the loss geometry should show up before the concept's decodability takes off.

That gives two research questions. RQ1: does the Concept Energy event come before the biggest jump in decodability? RQ2: does it also come before a probe-free behavioral change?

## 2. Ingredient one: a concept as a subspace

The paper leans on the linear representation hypothesis: a concept lives in a low-rank linear subspace of the residual stream (the [linear representation hypothesis post](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis) covers the background). It makes that subspace concrete with a probe.

**Problem.** "Where does part-of-speech live in layer 7 at step 512?" needs an operational answer that can be recomputed at every layer and checkpoint.

**Analogy.** A probe is a set of reading glasses tuned to one concept. The directions the lenses are ground along are the subspace.

**Mechanism.** Take the residual activation $h_{\ell,t}(x,s) \in \mathbb{R}^d$ at layer $\ell$, checkpoint $t$, sequence $x$, token position $s$. Subtract the training-set mean $\bar h$. Fit a linear probe:

$$
p(y \mid h) = \mathrm{softmax}\big(W(h - \bar h) + b\big), \qquad W \in \mathbb{R}^{C \times d}
$$

Here $C$ is the number of classes, $W$ the weight matrix and $b$ a bias. For regression targets (the n-gram statistics below) the probe is $\hat y = w^\top (h - \bar h) + b_0$ with a single weight vector $w \in \mathbb{R}^d$.

To turn weights into a subspace, the authors subtract the row mean of $W$ (softmax only cares about differences between class scores, which leaves $C - 1$ meaningful directions) and keep the top $C - 1$ right singular vectors. That gives an orthonormal basis $U_{\ell,t} \in \mathbb{R}^{d \times k}$ with $k = C - 1$. For regression the subspace is just the normalized $w$, so $k = 1$.

**Worked example.** The universal POS tagset has 16 classes, so the POS subspace is 15-dimensional. In Pythia-410M, where $d = {1024}$, that is under 1.5% of the space.

**When it fails.** These subspaces are operational definitions: they can include label correlates and miss nonlinear structure.

## 3. Ingredient two: where the loss is sensitive (AGOP)

**Problem.** Which directions in the residual stream does the next-token loss care about right now?

**Analogy.** Picture standing on a hillside in fog and sampling which way is steepest from a thousand nearby spots. If most of those steepest directions line up, the hill has a dominant slope. The **average gradient outer product** (AGOP) records exactly that pattern of steepness.

**Mechanism.** Let $g_{\ell,t}(x,s) = \nabla_{h_{\ell,t}(x,s)} L_{\theta_t}(x,s)$ be the gradient of the next-token cross-entropy at position $s$ with respect to the layer-$\ell$ activation, at training step $t$. Average its outer product over a set of positions:

$$
G_{\ell,t} = \frac{1}{N} \sum_{x \in X} \sum_{s \in S_x} g_{\ell,t}(x,s)\, g_{\ell,t}(x,s)^\top, \qquad N = \sum_{x \in X} |S_x|
$$

$X$ is the evaluation set (1,000 WikiText-103 sequences truncated to 128 tokens), and $S_x$ is up to eight sampled positions per sequence. $G$ is a $d \times d$ positive-semidefinite matrix. Its top eigenvectors are the directions along which nudging the activation changes the loss most, averaged over data.

Note that this is a gradient with respect to activations, not parameters: it says which representation directions the loss is sensitive to, not that the weights are being updated along them.

![Vector sketch: a fan of gradient arrows spread mostly along one tilted axis, with a faint ellipse marking where the loss is sensitive; the real-probe concept direction runs along the long axis and captures long projections, while the control-probe direction runs across it and captures short ones](/imgs/blogs/geometrically-disentangling-concept-learning-from-the-language-modeling-loss-1.webp)

The gradient cloud has a shape. A concept direction along its long axis soaks up a large share of the gradient energy; a direction across it soaks up very little.

## 4. Putting them together: trace share and Optimization Engagement

**Mechanism.** Project every gradient onto the concept subspace and ask what fraction of the total squared gradient norm survives:

$$
\pi_{\ell,t} = \frac{\sum_{x}\sum_{s} \lVert U_{\ell,t}^\top g_{\ell,t}(x,s) \rVert_2^2}{\sum_{x}\sum_{s} \lVert g_{\ell,t}(x,s) \rVert_2^2} = \frac{\mathrm{tr}\big(U_{\ell,t}^\top G_{\ell,t} U_{\ell,t}\big)}{\mathrm{tr}(G_{\ell,t})}
$$

The trace form is the neat part: you never need the individual gradients again once you have $G$, and any subspace can be scored against it in one line.

A raw share is hard to interpret on its own, because a bigger subspace captures more by default. Appendix B.3 proves that a uniformly random $k$-dimensional subspace captures, in expectation, exactly $k/d$ of the trace of any fixed PSD matrix. The proof is a symmetry argument: the expected projector must be invariant under every rotation, so it is a multiple of the identity, and its trace is $k$. That gives the baseline, and the paper's **Optimization Engagement** is the log-fold enrichment over it:

$$
\mathrm{OE}_{\ell,t} = \log_2 \frac{\pi_{\ell,t}}{\mathrm{rank}(U_{\ell,t})/d}
$$

$\mathrm{OE} = 0$ means "no better than a random subspace of the same size". Each extra bit is a doubling of enrichment.

One subtlety the appendix flags honestly: because $\log_2$ is concave, a random subspace has expected OE slightly *below* zero by Jensen's inequality. The baseline is zero for the share, not for its log.

**Noise scale.** Appendix B.4 derives how much OE wobbles for a random subspace. It depends on the participation ratio $\mathrm{PR}(G) = (\mathrm{tr}\,G)^2 / \mathrm{tr}(G^2)$, the effective number of directions carrying gradient energy:

$$
\sigma_0(k, G) \approx \frac{\sqrt{\mathrm{Var}(g)/k}}{\ln 2}, \qquad \mathrm{Var}(g) = \frac{2d}{d+2}\left(\frac{1}{\mathrm{PR}(G)} - \frac{1}{d}\right)
$$

where $g(u) = d\, u^\top G u / \mathrm{tr}(G)$ is the normalized gain of one random unit direction. In Pythia-410M the median participation ratio is about 85, which gives $\sigma_0 \approx {0.05}$ bits for the 15-direction POS probe and about 0.21 bits for a single direction. That is why every rank-1 n-gram curve in the results looks jittery: its noise floor is roughly four times higher.

## 5. Concept Energy: subtracting what memorization explains

**Problem.** A probe can score well by memorizing a label for each word type, with no concept involved. Hewitt and Liang's fix for probe accuracy is a **control task**: give each word type a random label drawn from the real label distribution, train an identical probe on it, and report selectivity, the real score minus the control score. The same worry applies to OE. As the model gets better at representing word identity, a probe's directions may line up with the gradients for reasons unrelated to the concept.

![Worked grid: the sentence "The dog runs and the cat runs" with real POS labels in one row and random per-word-type control labels in the next, where both copies of "the" and both copies of "runs" share the same control colour, plus an unseen word whose control label cannot be guessed](/imgs/blogs/geometrically-disentangling-concept-learning-from-the-language-modeling-loss-4.webp)

Control labels are a pure function of word identity, so whatever OE the control probe earns is the part you would get from word identity alone.

**Mechanism.** Concept Energy is the difference:

$$
\mathrm{CE} = \mathrm{OE}_{\text{real}} - \mathrm{OE}_{\text{ctrl}}
$$

with each OE averaged over three probe seeds. Only $\mathrm{CE} > 0$ counts as concept-specific alignment.

**Worked example (author-computed, illustrative numbers).** Take Pythia-410M, $d = {1024}$, and a 15-dimensional subspace. The random baseline share is ${15}/{1024} \approx {1.46}\%$.

| | Trace share $\pi$ | Ratio to 1.46% | OE (bits) |
|---|---|---|---|
| Random subspace | 1.46% | 1.0 | 0 |
| Control probe | 2.0% | 1.37 | 0.45 |
| Real probe | 6.0% | 4.10 | 2.03 |

Concept Energy is ${2.03} - {0.45} = {1.58}$ bits. In words: the real POS directions capture about three times as much gradient energy as directions learned from memorizing words (since ${2}^{1.58} \approx {3}$).

![Bar chart worked example: trace shares of 1.46% for a random subspace, 2.0% for the control probe and 6.0% for the real probe, then OE bars of 0.45 and 2.03 bits with a bracket marking Concept Energy of 1.58 bits](/imgs/blogs/geometrically-disentangling-concept-learning-from-the-language-modeling-loss-2.webp)

**Why the subtraction earns its keep.** Appendix D.2 finds that for BigramLogProb, NER and both supersense tasks, the control OE is also positive, so real OE alone would overstate engagement.

The robustness check in Section 5.4 makes the case sharper. Train POS probes on 1/4, 1/16 and 1/64 of the data and peak OE inflates to 1.7 to 3.1 times its full-data value, while peak CE stays at 0.98 to 1.14 times. Worse-fit probes pick up more spurious alignment, but the control probe picks up the same amount, and the difference cancels it.

**When it fails.** CE assumes the control probe soaks up exactly the non-conceptual part. If a concept is mostly determined by word identity, the subtraction removes real signal along with the spurious part.

## 6. Turning curves into events

To test precedence you need two timestamps per concept. The paper runs everything on 19 roughly log-spaced Pythia checkpoints from step 1 to step 143,000, so the step count roughly doubles from one checkpoint to the next.

**Decodability event.** For a higher-is-better curve $M$ (here, probe selectivity), find the interval with the steepest rise per unit of log step, and take its geometric midpoint:

$$
i^\star(M) = \arg\max_{1 \le i \lt N} \frac{M(t_{i+1}) - M(t_i)}{\log t_{i+1} - \log t_i}, \qquad t_M = \sqrt{t_{i^\star}\, t_{i^\star + 1}}
$$

**Energy event.** The earliest qualifying interior local maximum of the CE curve. "Qualifying" is defined in Appendix E.4: after min-max normalizing the positive part of the curve, a peak must rise at least 0.05 above its higher neighbouring valley, and either 0.25 above it or 0.75 above the lower valley. Endpoints never count.

**Aggregating layers.** Each layer gets its own pair of events. The model-level event is a weighted geometric mean, with weights $w_\ell = \max_i [\mathrm{CE}_{\ell,t_i}]_+$, the layer's peak positive Concept Energy:

$$
t^D = \exp\!\left(\frac{\sum_{\ell \in V} w_\ell \log t^D_\ell}{\sum_{\ell \in V} w_\ell}\right), \qquad t^E = \exp\!\left(\frac{\sum_{\ell \in V} w_\ell \log t^E_\ell}{\sum_{\ell \in V} w_\ell}\right)
$$

**Coincidence band.** If $t^E / t^D$ is between $\sqrt{2}/2$ and $\sqrt{2}$, the events are less than half a checkpoint apart and are called coinciding. That band is the honest resolution limit of a 19-checkpoint grid.

![Line chart on a log step axis: a sigmoid decodability curve rising between steps 64 and 4k, and a Concept Energy curve with a first peak near 256, a dip, and a higher second peak near 32k; markers show the first qualifying peak, the global maximum, the half-area point near 7k, and the decodability event with its coincidence band](/imgs/blogs/geometrically-disentangling-concept-learning-from-the-language-modeling-loss-3.webp)

Keep the sketch above in mind for the critique. On a curve with two peaks, "the energy event" can mean the first qualifying peak, the global maximum, or the point where half the positive area has accumulated. The main text uses the first. The other two land much later.

## 7. What they ran

Two models, Pythia-410M (24 layers) and Pythia-1B (16 layers), with three probe seeds for every real and control task at every layer and checkpoint. Twelve probing tasks in three families:

| Family | Tasks | Labels from | Metric |
|---|---|---|---|
| Lexical statistics | UnigramLogProb, BigramLogProb, TrigramLogProb, BigramPMI, TrigramPMI | WikiText-103 under Pythia's BPE | held-out $R^2$ |
| Syntax | POS, DependencyLength, DependencyRelation, DependencyDepth | UD English EWT | accuracy |
| Semantics | NER, SupersenseNoun, SupersenseVerb | Universal NER, STREUSLE | accuracy |

The n-gram targets are a clever choice. Appendix B.2 shows that the next-token log-probability splits exactly into a unigram base plus a chain of conditional PMI terms, one per extra context token. So the five lexical tasks are literally the first pieces of what the loss is trying to model. The final-checkpoint best-layer $R^2$ falls in the expected order: 0.886 for unigram, 0.824 for bigram log-probability, 0.625 for bigram PMI, and only 0.179 for trigram PMI in Pythia-1B. The [symmetries in language statistics post](/blog/paper-reading/ai-interpretability/symmetries-in-language-statistics-shape-the-geometry-of-model-representations) is a good companion on how co-occurrence statistics shape representation geometry.

## 8. Results

### Concept Energy is mostly positive, after a quiet start

![Figure 2 from Wang et al. (2026): Concept Energy in bits over Pythia-1B pretraining for all 12 tasks, median and interquartile band across 16 layers; the five outlined regression tasks fluctuate more than the seven classification tasks](/imgs/blogs/geometrically-disentangling-concept-learning-from-the-language-modeling-loss-fig2.webp)

For the classification tasks, Concept Energy mostly peaks between steps 64 and 1k. POS, the dependency tasks, NER and the supersenses decline after the peak but stay positive. The n-gram tasks are noisier (the rank-1 noise floor from Section 4) and several drift upward late in training. TrigramPMI stays close to zero throughout.

Table 1 splits the grid at step 64, where the pooled positive share jumps most:

| Share of (layer, checkpoint) cells with CE > 0 | Pythia-1B, steps 1–32 | Pythia-1B, step 64+ | Pythia-410M, steps 1–32 | Pythia-410M, step 64+ |
|---|---|---|---|---|
| UnigramLogProb | 64% | 98% | 56% | 95% |
| POS | 24% | 100% | 80% | 100% |
| NER | 100% | 98% | 26% | 96% |
| TrigramPMI | 22% | 62% | 33% | 69% |
| All 12 tasks | 59% | 90% | 55% | 87% |

Eleven of twelve tasks have a higher positive share later in both models. Two rows are odd: NER in Pythia-1B is positive in every early cell, while the same task in Pythia-410M is positive in only a quarter. The text describes early CE as "near zero", which a 100% positive share does not contradict (tiny positive values still count), but the cross-model mismatch for NER goes unexplained.

### RQ1: energy usually comes first

![Figure 3 from Wang et al. (2026): log-log scatter of the aggregated energy-event step against the decodability-event step for each of 12 tasks in Pythia-410M and Pythia-1B; points below the diagonal have the energy event earlier, and a grey band marks events within half a checkpoint](/imgs/blogs/geometrically-disentangling-concept-learning-from-the-language-modeling-loss-fig3.webp)

Most points sit below the diagonal. The timing-order counts (earlier / same / later):

| Model | Energy earlier | Coincide | Energy later |
|---|---|---|---|
| Pythia-410M | 11 | 1 (POS) | 0 |
| Pythia-1B | 9 | 2 (DependencyRelation, DependencyDepth) | 1 (POS) |

At the layer level, pooling all tasks, the first-peak definition gives 201/59/28 of 288 layers in Pythia-410M and 130/19/40 of 189 in Pythia-1B, with a median signed lag of −1.04 in natural-log step units. A lag of −1.04 means the energy event comes at about $e^{-1.04} \approx {0.35}$ of the decodability step (author-computed), so roughly one and a half checkpoints earlier.

### RQ2: energy also precedes behavior

![Figure 4 from Wang et al. (2026): decodability, Concept Energy and behavior over pretraining. Left, subject-verb agreement in Pythia-410M against BLiMP agreement accuracy; right, unigram log-probability in Pythia-410M and Pythia-1B against the KL divergence from the WikiText unigram distribution](/imgs/blogs/geometrically-disentangling-concept-learning-from-the-language-modeling-loss-fig4.webp)

Two probe-free checks:

- **Subject-verb agreement.** A binary probe predicts the upcoming verb's number from the pre-verbal prefix (Linzen et al. data with 1 to 4 attractors). Behavior is macro accuracy over BLiMP's six agreement paradigms. The events land at $t^D = {297}$, $t^E = {357}$ (coinciding, ratio about 1.20), and $t^B = {1414}$. The behavioral jump comes about four times later (1414/357 ≈ 3.96), about two checkpoints.
- **N-gram divergence.** Following Chang and Bergen, the authors track $D_{\mathrm{KL}}(q_n \Vert p_\theta)$ between a WikiText n-gram distribution and the model's next-token distribution. Models first approach the n-gram distribution, then move away. The minimum for unigrams is at step 256 in Pythia-410M and step 128 in Pythia-1B. Across both models and all three n-gram orders, the energy event comes before the divergence minimum in all six cases.

Decodability and behavior also come apart here: after the minimum the outputs drift from the unigram distribution, yet unigram log-probability stays highly decodable.

### Robustness checks

| Variation | Result |
|---|---|
| Fit energy and selectivity on disjoint halves of the POS data | events still coincide both ways ($t^D$ 370 vs $t^E$ 421; 382 vs 438); median Spearman between halves 0.93 |
| Shrink POS subspace to $k$ = 1, 4, 8, 12 of 15 | for $k \ge 4$, median Spearman with the full curve at least 0.93 |
| Train probes on 1/4 to 1/64 of the data | peak CE 0.98 to 1.14 times full; peak OE 1.7 to 3.1 times |
| Drop mean-centering | per-task Spearman 0.81 to 0.99; timing counts unchanged |

Note that three of the four checks use POS on Pythia-410M only, the task where energy and decodability coincide rather than separate.

### Multiple peaks

Across all tasks, 44.8% of layer trajectories in Pythia-410M and 45.8% in Pythia-1B have two or more qualifying peaks. Multi-peak curves are more common in n-gram tasks (BigramLogProb: 79.2% of layers in 410M) than classification tasks, but it varies: every POS layer in both models has exactly one peak, while DependencyDepth is multi-peaked in 75.0% of 410M layers. The authors read this as the loss engaging some concepts in several phases, or needing continual reinforcement.

## 9. Critique

**What is strong.** AGOP is computed once per layer and checkpoint, and scoring any subspace is a trace. The baseline is derived, the noise analysis explains why rank-1 curves jitter, the control subtraction is justified empirically, and the appendix reports its own fragilities in full tables, which made most of this critique possible.

**The event definition carries much of the headline.** This is the main issue. The paper chooses the *earliest* qualifying peak as the energy event, and nearly half of all layer curves have more than one peak. Picking the earliest of several peaks pushes the energy event earlier by construction, which is the direction the hypothesis predicts.

![Figure 13 from Wang et al. (2026): task-level energy-event step against decodability-event step under three definitions of the energy event (earliest qualifying peak, global maximum, half of positive area) for Pythia-1B and Pythia-410M](/imgs/blogs/geometrically-disentangling-concept-learning-from-the-language-modeling-loss-fig5.webp)

The paper does show this. Under the global maximum the counts become 8/2/2 (410M) and 7/3/2 (1B). Under the half-area point they become 4/5/3 for both models. At the layer level, energy-later layers climb from 28 to 81 to 139 of 288 in Pythia-410M. Under the half-area definition, the pooled median lag turns positive (+0.31 and +0.27). The authors say in Appendix E.2 that precedence "depends on the definition of the energy event". That sentence belongs in the abstract.

**Aggregation hides layer disagreement.** POS in Pythia-410M is reported as "coinciding" at the task level, yet at the layer level it is 6 earlier, 7 coinciding and 11 later. In Pythia-1B, POS layers are 3 earlier and 13 later. The CE-weighted geometric mean is a reasonable summary, but it can call a split vote a tie.

**Negative selectivity tasks.** DependencyLength and DependencyDepth have negative selectivity at every checkpoint (Appendix G): the word-type control is easier to decode than the real label. A decodability event is still defined because Equation 5 only looks for the steepest interval. Both tasks count toward the energy-earlier tallies, and the authors themselves advise reading them conservatively. Dropping them would leave 9 of 10 tasks energy-earlier in 410M and 8 of 10 in 1B (author-computed from the reported per-task outcomes), still a majority but a smaller one.

**Resolution.** With checkpoints doubling, most reported separations are one or two checkpoints, for example step 256 versus 512.

**Gradient alignment is not use.** The limitations section says it directly: Concept Energy is not evidence that the model relies on a concept. The AGOP is a gradient with respect to activations. High alignment says nudging the activation along the concept directions would change the loss. It does not say the weights are reorganizing those directions, nor that ablating them would hurt. A causal comparison (for example, Elazar-style amnesic probing at the energy peak versus after it) would turn a correlation of timing into something stronger.

**Scope.** Two Pythia sizes, one data order, one AGOP corpus, twelve English linear-probe tasks; the paper names this itself.

**What would change my mind.** If the energy-earlier result held under the global-maximum definition with a fixed-ahead criterion on a third model family (different architecture and data order), and if ablating the concept subspace at the first energy peak slowed the later decodability rise more than ablating a matched random subspace, I would treat Concept Energy as a genuine early-warning signal for concept learning. If instead the multi-peak structure turned out to track learning-rate schedule phases or warmup rather than specific concepts, I would read the second peaks as optimizer artifacts.

**What to take away.** The metric answers a question probes cannot: is the loss pressing on this concept *now*? Decodability plateauing while energy keeps moving is a reminder that "the probe works" and "the model is done learning this" are different claims. For related readings on how linear structure forms in the first place, see the [origins of linear representations post](/blog/paper-reading/ai-interpretability/on-the-origins-of-linear-representations-in-large-language-models), and for a sober look at what probes can and cannot tell you, the [sparse probing case study](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing).

## References

- Yupei Wang, Neil Mallinar, Mikhail Belkin, Alex Warstadt. "Geometrically Disentangling Concept Learning from the Language Modeling Loss." NeurIPS 2026. arXiv: [https://arxiv.org/abs/2611.18933](https://arxiv.org/abs/2611.18933) (v1 used for this post). Venue page: [https://neurips.cc/virtual/2026/poster/150566](https://neurips.cc/virtual/2026/poster/150566)
- Code: [https://github.com/YpLarryWang/concept-energy](https://github.com/YpLarryWang/concept-energy)
- Related posts on this site: [the linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis), [on the origins of linear representations](/blog/paper-reading/ai-interpretability/on-the-origins-of-linear-representations-in-large-language-models), [symmetries in language statistics and representation geometry](/blog/paper-reading/ai-interpretability/symmetries-in-language-statistics-shape-the-geometry-of-model-representations), [are sparse autoencoders useful for probing](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing).
