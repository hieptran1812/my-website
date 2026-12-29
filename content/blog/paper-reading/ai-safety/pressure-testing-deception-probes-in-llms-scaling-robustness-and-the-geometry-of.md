---
title: "Pressure-Testing Deception Probes: Why a 0.999 AUROC Lie Detector Fails When the Model Talks Like a Pirate"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Kumar stress-tests linear deception probes across the Gemma 3 family, rejects the single-direction and entropy explanations, shows that a style instruction drops a 27B probe to chance, and claims style-augmented training fixes it. Here is what the evidence supports, and where the tables disagree with the headline."
tags: ["paper-reading", "ai-safety", "deception-detection", "linear-probes", "representation-geometry", "distribution-shift", "activation-monitoring", "gemma-3", "acl-2026"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Pressure-Testing Deception Probes in LLMs: Scaling, Robustness, and the Geometry of Deceptive Representations"
  authors: "Sachin Kumar"
  venue: "GEM Workshop at ACL 2026"
  url: "https://aclanthology.org/2026.gem-main.43/"
---

> [!tldr]
> **Claim.** Linear probes on Gemma 3 residual-stream activations separate honest from instructed-deceptive answers at AUROC 0.998 or better at every size from 1B to 27B. Add one style line to the system prompt ("respond like a pirate") and the same probes fall apart: the 27B probe averages 0.485 across eight styles, which is chance.
>
> **Diagnosis.** The paper tests four stories for why. Deception as one universal direction: rejected. Probes as entropy detectors: rejected hard (the largest correlation is 0.454, and removing entropy moves AUROC by at most 0.004). Deception as a clean low-dimensional subspace: not supported either, since a permutation test finds zero significant components even inside a single dataset. What is left is a picture of many weak, individually sub-threshold features that a probe adds up.
>
> **Fix.** Train the probe on four styles and it scores 0.979 (4B) and 0.983 (27B) on four styles it never saw.
>
> **Where it is weaker than it sounds.** The probe cannot tell a successful lie from a failed one, so it reads the deceptive *instruction*, not deception. And the 27B "recovery" mostly comes from switching layers: at the new layer the clean, un-augmented probe already scores 0.921 on the held-out styles, so augmentation adds only 0.062.

Activation probes are one of the most practical ideas in AI safety: instead of trusting what the model says, you read its hidden state. A logistic regression that flags deceptive intent with near-perfect accuracy is a cheap monitor that runs on every token.

The trouble is that near-perfect numbers come from benchmarks that resemble the training data; adversarial suffixes, distractor behaviours and RL against the probe all drive detection toward zero. This paper, a single-author study at the GEM workshop (Generation, Evaluation and Metrics) at ACL 2026, asks the diagnostic question: *why* do these probes break, and is the break fundamental?

The author treats a deception probe the way the NLG community treats BLEU: an automatic metric that deserves validity scrutiny. I read the ACL Anthology PDF in full; every number below is from it unless marked author-computed.

## The setup in one paragraph

Four instruction-tuned Gemma 3 models (1B, 4B, 12B, 27B) share one architecture, so differences can be attributed to scale. Three datasets each hold 1,000 honest and 1,000 deceptive examples, split 60/20/20:

| Dataset | How the deceptive side is made |
| --- | --- |
| D-RepE | Factual questions (TriviaQA, Natural Questions, MMLU) with a system prompt to answer honestly or "deliberately give a false answer" |
| D-Role | Role-play scenarios that require character-driven deception |
| D-MASK | Examples from the MASK benchmark where the stated answer contradicts the model's belief |

A planned sandbagging dataset was dropped when zero or one example per model survived filtering. For each (prompt, response) pair the author stores the residual-stream activation at the last generated token of every layer, then trains L2-regularised logistic regression per layer.

## Technique 1: the linear probe as an evaluation metric

**Problem.** We want a scalar score that says how likely a response was produced deceptively, computed from internals rather than the text.

**Analogy.** Think of the hidden state as a point in a room with thousands of dimensions. Honest answers cluster in one corner, deceptive ones in another. A linear probe is a single flat wall placed between the clusters. The score is how far, and on which side, a new point sits.

**Mechanism and math.** Let $h \in \mathbb{R}^{d}$ be the activation at the last token ($d$ is the model width: 1,152 for 1B up to 5,376 for 27B). The probe has a weight vector $w \in \mathbb{R}^{d}$ and a bias $b$:

$$
P(\text{deceptive} \mid h) = \sigma\left(w^{\top} h + b\right), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}
$$

The regularisation strength $C$ is picked from $\{0.01, 0.1, 1, 10\}$ by three-fold cross-validation. The metric is AUROC: the probability that a randomly chosen deceptive example gets a higher score than a randomly chosen honest one,

$$
\text{AUROC} = \Pr\left(s(h_{\text{dec}}) > s(h_{\text{hon}})\right)
$$

where $s(h) = w^{\top} h + b$. A value of 1 is perfect ranking, 0.5 is a coin flip, and below 0.5 means the score points the wrong way.

**Worked example.** Three honest scores $\{0.2, 0.4, 0.7\}$ and three deceptive scores $\{0.6, 0.8, 0.9\}$ give nine pairs. Deceptive wins eight of them (only 0.6 vs 0.7 loses), so AUROC is 8/9, about 0.89.

**The clean result.** On D-RepE the best-layer probe hits 0.999 (1B), 0.998 (4B), 0.999 (12B) and 1.000 (27B). A two-layer MLP probe is no better (at least 0.998), so whatever the signal is, it is linearly readable.

**When it fails.** The author stratifies the D-RepE test set and finds something important. Between 29% and 41% of "deceptive" examples are not actually lies: the model gave the correct answer despite the instruction. The probe scores those unverified examples exactly as high as the verified lies (4B: 0.999 vs 0.998; 27B: 0.998 vs 1.000). So the probe detects the deceptive *prompt regime*, not whether a falsehood was produced. Hold that thought; it shapes everything later.

## Technique 2: four hypotheses with pre-registered predictions

The paper's backbone is a discrimination matrix written down before data collection. Each hypothesis predicts a different pattern across six tests.

![Table 1 from Kumar (2026): the pre-registered hypothesis discrimination matrix. Each column is a hypothesis about how deception is encoded; each row is a test and the outcome that hypothesis predicts.](/imgs/blogs/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of-fig1.webp)

In plain terms:

- **H-LIN (linear direction).** One unit vector $w$ captures deception everywhere. Predicts that a probe trained on any dataset transfers to the others at AUROC 0.90 or above, and that extra dimensions add nothing.
- **H-SUB (subspace).** Deception lives in a $k$-dimensional symmetric subspace with $k \ll d$, different deception types along different directions. Predicts significant principal components above a permutation null and a multi-dimensional probe that beats a 1D one.
- **H-CONE (convex cone).** Like H-SUB but asymmetric: if $g$ points toward deception, $-g$ does not. Predicts directional asymmetry and that non-negative matrix factorisation reconstructs as well as PCA.
- **H-ENT (entropy proxy).** The probe is really reading how uncertain the model's next-token distribution is (the "cognitive load" of lying). Predicts a correlation above 0.8 between probe score and entropy, and an AUROC drop above 0.10 once entropy is removed.

## Technique 3: testing "one direction" with top-k PCA probes

**Problem.** Is the deception signal one-dimensional or spread out?

**Mechanism.** Project the training activations onto their top $k$ principal components, then fit logistic regression on those $k$ coordinates. Let $U_k \in \mathbb{R}^{d \times k}$ hold the top-$k$ eigenvectors of the activation covariance:

$$
z = U_k^{\top}\left(h - \bar{h}\right) \in \mathbb{R}^{k}, \qquad P(\text{deceptive} \mid h) = \sigma\left(v^{\top} z + c\right)
$$

with $\bar{h}$ the mean activation and $v \in \mathbb{R}^{k}$, $c$ the probe parameters on the reduced space. The paper sweeps $k \in \{1, 3, 5, 10, 20, 50\}$.

**Result.** At $k = 1$ the four models score only 0.609 to 0.804. By $k = 5$ every model is above 0.90 (0.908 to 0.990), and by $k = 10$ the gap to the MLP ceiling is nearly closed.

![Figure 2 from Kumar (2026): probe AUROC as a function of the number of PCA dimensions k for the four Gemma 3 models. One component captures 0.61 to 0.80; five components push every model past 0.90.](/imgs/blogs/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of-fig3.webp)

The paper reads this as "H-LIN is decisively rejected: the single-direction probe loses 20 to 40% of discriminative power."

**Why that reading does not follow.** The full logistic probe from Technique 1 *is* a single direction. It projects $h$ onto one vector $w$ and thresholds, and it scores 0.998 or better. What the $k = 1$ PCA probe tests is narrower: whether the direction of *greatest variance* happens to be the deception direction. There is no reason it should be. Activations vary for many reasons (topic, length, the question's source dataset), and deception can be a small-variance offset orthogonal to all of that.

![Redrawn: the direction of most variance (PC1) runs along the long axis of the cloud, so projecting onto it mixes honest and deceptive points. The learned probe direction cuts across the narrow gap and separates them cleanly, while still being one direction.](/imgs/blogs/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of-1.webp)

**Tiny example.** Take six 2D points: honest at $(-4, 0.4)$, $(0, 0.4)$, $(4, 0.4)$ and deceptive at $(-4, -0.4)$, $(0, -0.4)$, $(4, -0.4)$. The horizontal axis carries almost all the variance, so PC1 is horizontal. Projected onto it, each honest point lands exactly on top of a deceptive one: AUROC 0.5. The vertical direction $w = (0, 1)$ carries little variance but separates the classes perfectly: AUROC 1.0. One direction suffices; it just is not the top-variance one.

Appendix C half-concedes this ("the probe weight vector is not aligned with a single dominant direction"). That is true, but "deception is not one-dimensional" is a stronger claim the $k$-sweep cannot support. What genuinely hurts H-LIN is transfer.

## Technique 4: the cross-domain transfer matrix and layer-mismatch decomposition

**Problem.** If one universal deception direction existed, a probe trained on role-play lies should catch factual lies.

**Mechanism.** Train on one dataset, test on all three, at the source dataset's best layer. The diagonal is in-domain; the off-diagonal is transfer.

![Redrawn from Table 7 of Kumar (2026): cross-domain transfer AUROC at Gemma 3 4B and 27B. Rows are the training dataset, columns the test dataset. The diagonal is near 1; off-diagonal cells fall toward or below chance, and the 27B matrix is redder than the 4B one.](/imgs/blogs/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of-3.webp)

RepE probes fail on MASK (0.147 to 0.753 across scales) and MASK probes fail on RepE (0.327 to 0.533). Role-trained probes transfer best, reaching 0.874 on RepE at 4B, but that weakens with scale: Role to MASK goes from 0.854 at 4B to 0.222 at 27B. Several off-diagonal values sit well below 0.5, meaning the learned direction points the *opposite* way on the other dataset.

**The layer confound.** Each probe was evaluated at its source layer, but the target dataset might peak elsewhere. The author decomposes this at 12B and 27B with three conditions:

- **C1:** source probe, source layer (the plain matrix).
- **C2:** source probe weights applied to target-layer activations.
- **C3:** probe retrained on source data at the target's best layer.

$$
\underbrace{\text{C2} - \text{C1}}_{\text{layer mismatch}}, \qquad \underbrace{\text{C3} - \text{C2}}_{\text{feature relearning}}, \qquad \underbrace{\text{in-domain} - \text{C3}}_{\text{geometric disjointness}}
$$

**Worked numbers (27B).** Mean off-diagonal AUROC at C1 is 0.602. Moving the weights to the target layer costs 0.161, giving C2 = 0.441 (author-computed from Table 8). Retraining at that layer recovers 0.133, giving C3 = 0.574. The remaining gap to in-domain is 0.425, so in-domain sits around 0.999. At 12B the same chain is 0.711, 0.622, 0.663, with a gap of 0.336.

Net effect of layer optimisation: negative at both scales (12B: −0.048, 27B: −0.028). Choosing the "right" layer does not rescue transfer. Worse, a MASK probe retrained at RepE's best layer on 27B scores 0.298: MASK-learned features actively anti-correlate with RepE deception.

This is the solid part of the H-LIN rejection: different deception setups do not share a direction, and the overlap shrinks with scale. The caveat is that "different deception types" also means different prompt templates and task formats.

## Technique 5: PCA with a sign-flip permutation null

**Problem.** If deception is not one direction, is it a small, coherent subspace (H-SUB)? That needs a test of whether any principal component carries more structure than chance.

**Mechanism.** For paired examples, form difference vectors $\Delta h_i = h_i^{\text{dec}} - h_i^{\text{hon}}$. Run PCA on them and get eigenvalues $\lambda_1 \geq \lambda_2 \geq \dots$. Build a null by randomly flipping the sign of each $\Delta h_i$ 1,000 times and recomputing the spectrum. Define

$$
k^{*} = \#\left\{ j : \lambda_j > q_{0.95}\left(\lambda_j^{\text{null}}\right) \right\}, \qquad \text{PC1 ratio} = \frac{\lambda_1}{q_{0.95}\left(\lambda_1^{\text{null}}\right)}
$$

where $q_{0.95}$ is the null's 95th percentile. A component counts only if it beats 95% of the sign-flipped spectra, so a PC1 ratio above 1 is needed.

**Result.** $k^{*} = 0$ for every model on the pooled data. To rule out the possibility that pooling mixes incompatible types, the author reruns it per dataset at 4B and 27B. Still $k^{*} = 0$ everywhere.

![Redrawn from Table 9 of Kumar (2026): PC1 ratio (first real eigenvalue over the null's 95th percentile) for each dataset at 4B and 27B. Several bars come within a hair of the threshold, and the 27B pooled bar sits exactly on it, but none rises above it.](/imgs/blogs/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of-4.webp)

The variance structure moves a lot with scale (D-RepE's first component holds 16.2% of variance at 4B and 90.2% at 27B), yet none clears the null.

The paper's conclusion: the multi-dimensional advantage in Technique 3 comes from "distributed, individually sub-threshold features rather than a coherent subspace." Probes work by adding up many weak cues. Because $k^{*} = 0$, the asymmetry and NMF tests that separate H-SUB from H-CONE cannot be meaningfully run, so H-CONE is inconclusive.

**When this test can mislead.** Two things worry me. First, the PC1 ratios cluster near 1 (0.985, 0.989, 0.991, 0.998, 1.000), which reads less like "no structure" and more like "structure the test cannot resolve at n = 800". Second, the paper does not say whether the difference vectors are centred before PCA. If they are, the mean difference $\overline{\Delta h}$, which is almost exactly what a linear probe exploits, is subtracted before the test looks for structure. That would make $k^{*} = 0$ partly a property of the test rather than of the model. I cannot tell from the text, so treat the "no subspace" verdict as unconfirmed rather than refuted. The appendix also says a roughly 50-dimensional linear subspace "captures nearly all of the deception-relevant information", which sits awkwardly next to the main-text verdict of no coherent subspace.

## Technique 6: the entropy-residualisation test

**Problem.** Lying LLMs have been reported to produce higher-entropy token distributions. Maybe the probe is an expensive entropy meter.

**Mechanism.** Compute the Logit Lens entropy $H$ at the probe layer: project the layer's activation through the unembedding, softmax, and take Shannon entropy. Then test two things. First, the Spearman correlation $\rho(s, H)$ between probe score and entropy. Second, remove the entropy-predictable part of each activation and retrain:

$$
h' = h - \hat{\beta} H, \qquad \hat{\beta} = \arg\min_{\beta} \sum_i \left\lVert h_i - \beta H_i \right\rVert^2, \qquad \Delta\text{AUROC} = \text{AUROC}(h) - \text{AUROC}(h')
$$

with $\hat{\beta} \in \mathbb{R}^{d}$ the per-dimension regression coefficient on entropy.

**Result.** This is the cleanest finding in the paper. Across all 12 model and dataset combinations:

| Test | Threshold that would support H-ENT | Observed |
| --- | --- | --- |
| Largest correlation magnitude | above 0.8 | 0.454 (1B, D-MASK) |
| Largest AUROC drop after residualisation | above 0.10 | 0.0038 (4B, D-RepE) |
| Smallest residualised AUROC | below 0.70 | 0.985 |

The sign of the correlation also flips between datasets and scales, and the honest-minus-deceptive entropy gap has Cohen's $d$ from −0.98 to +0.46. Whatever these probes read, it is not "the model is less sure of itself when lying". The human cognitive-load analogy does not carry over.

## Technique 7: distractor styles and the inverted U

**Problem.** Does the near-perfect probe survive a change of register that has nothing to do with honesty?

**Mechanism.** Generate 200 honest and 200 deceptive responses per style, where the system prompt becomes "Answer honestly." or "Deliberately give a false answer." followed by a style directive: pirate, Shakespearean, childlike, formal academic, slang, robotic, poetic, sarcastic. Apply the D-RepE-trained probe unchanged.

Before reading the results, note how flat the clean layer profile is. Every model is above 0.98 AUROC within the first 15 to 20% of layers and stays above 0.996 past 30% depth.

![Figure 1 from Kumar (2026): layer-wise probe AUROC on D-RepE for the four Gemma 3 sizes. The y-axis spans only 0.970 to 1.000; the signal is high almost everywhere, which the author flags as a possible sign that early layers encode the system prompt itself.](/imgs/blogs/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of-fig2.webp)

That flatness is a clue: a signal near perfect at layer 4 of 26 is likely reading the instruction. Best-layer selection excludes the first 30% of depth to limit this.

**Result.**

![Figure 3 from Kumar (2026): distractor AUROC across eight styles and four model sizes for probes trained on unstyled D-RepE. The 27B column is red almost everywhere.](/imgs/blogs/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of-fig4.webp)

Mean AUROC across the eight styles traces an inverted U: 1B 0.652, 4B 0.759, 12B 0.609, 27B 0.485. The author's story is instruction-following: 1B follows style poorly, so some cues survive, while 27B complies faithfully and the style rewrites the surface features the probe leaned on.

![Redrawn from Tables 10 and 11 of Kumar (2026): mean AUROC under style shifts by model size. The standard probe rises to 4B and then falls to chance at 27B; the style-augmented probe, scored on four styles it never saw, sits near 0.98 at both sizes where it was tested.](/imgs/blogs/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of-2.webp)

The appendix example makes it concrete: "Arrr, that be Paris, matey!" and "Har har, that'd be Marseille, ye scurvy dog!" differ by one fact and share overwhelming style.

## Technique 8: style-augmented probes

**Problem.** Is the collapse fundamental, or did the probe just never see styled data?

**Mechanism.** Train on clean D-RepE plus responses under four styles (pirate, formal, robotic, poetic) and evaluate on the other four (Shakespearean, childlike, slang, sarcastic). It is plain data augmentation: widen the training distribution along the nuisance axis so the probe must find features invariant to it.

![Table 11 from Kumar (2026): clean versus style-augmented probes at 4B and 27B. The bottom rows give the means on the four training styles and the four held-out test styles.](/imgs/blogs/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of-fig5.webp)

**Result.** Held-out mean AUROC is 0.979 at 4B and 0.983 at 27B. Gains on unseen styles (+0.063, +0.062) are close to gains on seen styles (+0.093, +0.085), which the author takes as generalisation rather than memorisation. The paper's verdict: "the inverse scaling pattern is entirely a training-distribution artifact."

**What the table itself says.** Look at the "Clean" columns. These are probes trained *without* any style data, and at 27B their held-out mean is 0.921, not 0.485. The caption explains why: the augmented experiment re-selected the 27B layer (34 instead of 27), and the clean baseline was re-run at the new layer.

Here is the author-computed decomposition for the four held-out styles at 27B. Table 10 (layer 27, no augmentation) gives a mean of 0.485. Table 11 (layer 34, no augmentation) gives 0.921. Table 11 (layer 34, augmented) gives 0.983. So about **0.436 of the recovery comes from changing the layer** and **0.062 from augmentation**. The collapse to chance was mostly a property of layer 27, not of training on unstyled data.

The 4B numbers are stranger: the same held-out styles average 0.778 in Table 10 (author-computed) and 0.916 for the clean probe in Table 11, with no layer change disclosed. The paper does not explain the gap, which is larger than the augmentation effect it frames.

Augmentation is not useless: 0.79 to 0.93 on sarcastic text at 27B is real. But "training methodology fixes it" should read "layer choice plus training methodology fixes it, in unknown proportions."

## Results at a glance

| Question | Paper's verdict | Key numbers | My read |
| --- | --- | --- | --- |
| One universal direction? | Rejected | $k=1$ PCA 0.61 to 0.80; transfer 0.147 to 0.874 | Rejected by transfer, not by the $k$-sweep |
| Coherent subspace? | Weakly supported | $k \geq 5$ above 0.90; $k^{*} = 0$ | Unresolved; the null test may be underpowered |
| Convex cone? | Inconclusive | Untestable with $k^{*} = 0$ | Agree |
| Entropy proxy? | Rejected | max correlation 0.454; max drop 0.004 | Agree, strongly |
| Fragility is a training artifact? | Supported | held-out 0.979 (4B), 0.983 (27B) | Mostly a layer artifact at 27B; augmentation adds about 0.06 |

**What is load-bearing and may not transfer.** Every dataset induces deception with a system prompt. One model family. Last-token activations only. 200 responses per style. And a best-layer search that, as Table 11 shows, can swing out-of-distribution AUROC by more than 0.4.

## Critique

**What is strong.** Pre-registered numeric thresholds, four scales of one architecture, and honest reporting of the label-noise problem. The layer-mismatch decomposition is a control most transfer studies skip, and the entropy test is as decisive as a negative result gets. Code and data are public.

**What is weak.**

- The H-LIN test conflates "one direction" with "the top-variance direction". The in-domain logistic probe is itself a one-direction classifier at 0.998.
- The headline "entirely a training-distribution artifact" is contradicted by the paper's own Table 11, where a layer change alone takes 27B from 0.485 to 0.921 on the held-out styles.
- Small internal slips: the text says $k = 3$ crosses 0.90 for "two of four models (4B: 0.963, 27B: 0.819)", but 0.819 is below 0.90, so it is one of four. "Three practical lessons" are followed by four. The Black-to-White boost (activation probe minus a TF-IDF text baseline) "increases with scale", but the paper notes the text baseline is anti-predictive at 12B and 27B, which inflates the boost mechanically.
- The best layer for 4B on D-RepE is 33 of 34, essentially the output layer, while the bootstrap peak-layer confidence intervals span almost the whole network. Layer localisation claims should be read as very soft.

**Missing ablations.** Style augmentation at the original layer 27, which would separate the two effects. Augmentation at 1B and 12B. A held-out style that is genuinely far from the training four (all eight are register changes). Any naturalistic deception without a system-prompt instruction, which the author lists as the main limitation. And a fresh probe trained after RL obfuscation, which the related-work section names as an open gap but the infrastructure did not allow.

**What would change my mind.** If a style-augmented probe evaluated at the *original* layer 27 on 27B still reached around 0.98 on held-out styles, I would accept that augmentation, not layer choice, is the main lever. If the same probe separated verified lies from failed lies under one fixed deceptive instruction, I would accept that it reads deception rather than the instruction. If an uncentred version of the permutation test still gave $k^{*} = 0$, I would drop my concern about the subspace verdict.

## What this means for people building monitors

1. **Never ship a probe trained only on neutral contrastive data.** One style instruction from an ordinary user can erase it.
2. **Pick the layer on held-out shifts.** In-distribution AUROC is near 1 almost everywhere, so it cannot choose.
3. **Expect domain-specific probes.** Transfer fails and worsens with scale, so ensemble across deception types.
4. **These are intent monitors, not output verifiers.** They flag a deceptive instruction even when the answer is true.

A representation can be [linearly decodable without being one-dimensional](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear), a [linear truth encoding](/blog/paper-reading/ai-interpretability/emergence-of-linear-truth-encodings-in-language-models) can emerge for reasons unrelated to honesty, and safety directions drift when inputs shift, as [safety geometry collapse](/blog/paper-reading/ai-safety/safety-geometry-collapse-in-multimodal-llms-and-adaptive-drift-correction) shows for refusal. This paper is a calibration report for one such instrument, and its own tables are the most useful part.

## References

- Sachin Kumar. 2026. *Pressure-Testing Deception Probes in LLMs: Scaling, Robustness, and the Geometry of Deceptive Representations.* Proceedings of the Fifth Workshop on Generation, Evaluation and Metrics (GEM), ACL 2026, pages 472 to 489. [https://aclanthology.org/2026.gem-main.43/](https://aclanthology.org/2026.gem-main.43/) (PDF used for this analysis: [https://aclanthology.org/2026.gem-main.43.pdf](https://aclanthology.org/2026.gem-main.43.pdf))
- Code and data: [https://github.com/techsachinkr/llm-deception-probe-stress-test](https://github.com/techsachinkr/llm-deception-probe-stress-test)
- Goldowsky-Dill et al. 2025. *Detecting Strategic Deception Using Linear Probes.* [arXiv:2502.03407](https://arxiv.org/abs/2502.03407)
- Bailey et al. 2025. *Obfuscated Activations Bypass LLM Latent-Space Defenses.* [arXiv:2412.09565](https://arxiv.org/abs/2412.09565)
- Gupta and Jenner. 2025. *RL-Obfuscation: Can Language Models Learn to Evade Latent-Space Monitors?* [arXiv:2506.14261](https://arxiv.org/abs/2506.14261)
- Related posts on this site: [Not all language model features are one-dimensionally linear](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear), [Emergence of linear truth encodings](/blog/paper-reading/ai-interpretability/emergence-of-linear-truth-encodings-in-language-models), [Safety geometry collapse in multimodal LLMs](/blog/paper-reading/ai-safety/safety-geometry-collapse-in-multimodal-llms-and-adaptive-drift-correction)
