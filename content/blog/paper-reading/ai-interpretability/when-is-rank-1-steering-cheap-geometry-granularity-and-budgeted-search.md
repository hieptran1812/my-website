---
title: "When Is Rank-1 Steering Cheap? Geometry, Granularity, and Budgeted Search"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "Why one steering vector works beautifully for some concepts and poorly for others: Robertson et al. recast rank-1 steering as a budgeted search over layer and coefficient, use prompt-boundary alignment to decide where to search, and introduce concept granularity to predict which concepts stay expensive."
tags: ["paper-reading", "activation-steering", "steering-vectors", "concept-granularity", "representation-geometry", "bayesian-optimization", "interpretability", "grace", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search-fig1.webp"
excerpt: "A useful steering direction usually exists. The hard part is finding its layer and coefficient, and the geometry of the contrastive differences tells you in advance how hard that will be."
paper:
  title: "When Is Rank-1 Steering Cheap? Geometry, Granularity, and Budgeted Search"
  authors: "John T. Robertson, Jianing Zhu, Haris Vikalo, Zhangyang Wang"
  venue: "NeurIPS 2026 (poster); read from arXiv 2605.16362v2"
  url: "https://arxiv.org/abs/2605.16362"
---

> [!tldr]
> **Claim.** When a steering vector "fails" on some concept, the usual reading is that the concept is not captured by a single direction. This paper argues the more common problem is search cost: a good rank-1 intervention often exists, but its layer and coefficient are concept-specific and expensive to find.
>
> **Why it matters.** Two statistics computed from cached contrastive activations, before any steering is run, tell you where to search (prompt-boundary alignment) and how hard the search will be (concept granularity).
>
> **Most surprising result.** Restricting Bayesian search to the 15 best-aligned layers cuts the trials needed to reach 95% of the best utility by 39.8% on average across three models, while barely moving the final best utility.
>
> **Where it breaks.** The correlations are moderate (|ρ| around 0.4), the evaluation is an LLM judge over 20 hand-picked persona-style concepts, and a few numbers disagree between the main text and the appendix.

Activation steering is uneven. On one concept, adding a single vector to the residual stream makes a chat model talk like a sailor, flawlessly; on the next, the same recipe yields nothing or gibberish. Benchmarks like AxBench report this, and the field has mostly read it as a statement about representations: maybe some concepts are not one-dimensional.

Robertson, Zhu, Vikalo and Wang (UT Austin) propose a more mundane and more useful explanation. Most evaluations fix one layer and one coefficient, or a small hand-picked grid, across every concept. If the useful operating point for a concept sits somewhere else, the vector looks broken when it is merely mis-tuned. The paper therefore asks a different question: **not whether rank-1 steering can work, but how much search it costs to make it work.**

Source note: I read arXiv v2 (20 May 2026); if the NeurIPS camera-ready differs, numbers here follow v2.

![Figure 1 from Robertson et al. (2026): average best-so-far steerability across 20 concepts on Gemma 3 27B, searching all layers (blue) versus only the 15 layers with the highest prompt-boundary alignment (orange)](/imgs/blogs/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search-fig1.webp)

Both curves end in roughly the same place, so the restriction does not cost final quality; the orange one simply gets there in fewer trials. The rest of the paper explains why, and why some concepts stay stubborn anyway.

## 1. The object being steered

**The problem.** We want to push a model toward a behavior (sycophantic, humorous, obsessed with the Golden Gate Bridge) at inference time, without training. Rank-1 steering does this by adding one vector at one layer.

**The analogy.** A steady crosswind is a fine way to drift a plane if you want to drift the same way on every leg. If the desired drift depends on where you are, one fixed wind is a compromise.

**The mechanism.** The paper follows the [Persona Vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models) pipeline. A human writes a one-paragraph definition of the concept. GPT-5 turns it into $P$ contrastive system-prompt pairs (one that elicits the behavior, one that suppresses it), $Q$ extraction questions, and a disjoint set of held-out evaluation questions. For every prompt pair $p$ and question $q$, the model greedily decodes a positive completion $x^+_{p,q}$ and a negative one $x^-_{p,q}$. The difference of residual-stream activations is one sample of "the concept direction":

$$
v_\ell^{(p,q)} = h_\ell\left(x^+_{p,q}\right) - h_\ell\left(x^-_{p,q}\right)
$$

Here $h_\ell(\cdot) \in \mathbb{R}^D$ is the residual stream at layer $\ell$, and $D$ is the hidden width. With $P = 5$ and $Q = 100$, each concept gets $N = PQ = 500$ difference vectors per layer. The steering vector is their mean, the classic difference-of-means (DiffMeans) construction:

$$
v_\ell = \frac{1}{N}\sum_{p,q} v_\ell^{(p,q)}, \qquad h_\ell \leftarrow h_\ell + \alpha\, v_\ell
$$

The coefficient $\alpha > 0$ sets the push strength, and the addition is applied at every generated token.

One subtlety matters later: $h_\ell$ can be recorded in two places. The **prompt-boundary** variant reads the activation at the final prompt token, the state just before generation starts. The **response-averaged** variant averages over all generated tokens. The paper steers with the response-averaged mean (it steers better, following Persona Vectors) but diagnoses with the prompt-boundary differences (they give a cleaner geometric signal).

**When it fails.** The mean is only a good summary if the 500 samples point roughly the same way. Most of the paper is about measuring how badly that assumption breaks, and where.

## 2. Where to steer: prompt-boundary alignment

**The problem.** A 70B model has 80 layers, and every (layer, coefficient) point costs a full generate-and-judge cycle. You want to know which layers are worth trying before trying them.

**The mechanism.** Normalize each prompt-boundary difference vector to unit length and ask how much they agree, on average, at each layer. That is **prompt-boundary alignment**:

$$
\mathcal{A}_c(\ell) = \frac{2}{N(N-1)} \sum_{(p,q) \lt (p',q')} \hat{v}_\ell^{(p,q)\top}\, \hat{v}_\ell^{(p',q')}, \qquad \hat{v}_\ell^{(p,q)} = \frac{v_\ell^{(p,q)}}{\lVert v_\ell^{(p,q)} \rVert}
$$

It is just the mean pairwise cosine similarity over all $N(N-1)/2$ pairs for concept $c$ at layer $\ell$. A value near 1 says the contrastive pairs agree on one direction at that depth. A value near 0 says they scatter or split into several directions. Because it uses only cached activations, it costs nothing compared with a single steering evaluation.

**A worked micro-example.** Take four unit vectors in 2D, two per question. Question A gives directions at 0° and 10°, question B at 10° and 20°. The six pairwise cosines are 0.985, 0.985, 0.985, 0.940, 1.000 and 0.985, so alignment is about 0.98. Rotate question B to 60° and 70° and the cross-question cosines fall to 0.500, 0.342, 0.643 and 0.500, dragging alignment down to about 0.66 (author-computed toy numbers). Same local agreement within each question, very different global picture. Hold on to this example: it becomes granularity in section 4.

![Figure 2 from Robertson et al. (2026): left, layerwise concept score at three coefficients and prompt-boundary alignment for the humorous concept on Gemma 3 27B; right, concept score against alignment pooled over 20 concepts at coefficient 3.0](/imgs/blogs/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search-fig2.webp)

**What the paper finds.** On a coarse grid (every fifth layer, coefficients 1.0, 2.0, 3.0, scored by concept score alone), high-alignment layers are enriched for strong concept induction. The left panel shows the shape for one concept: the alignment curve and the concept-score curves rise and fall in the same layer band. The profile is highly concept-dependent, and Appendix C shows all 20 concepts on two models peaking at different depths.

So evaluating every concept at one fixed layer measures how lucky the layer choice was, not how steerable the concept is.

**When it fails.** Read the right panel's numbers before getting excited. The pooled relation on Gemma 3 27B prints Pearson r = 0.338 and Spearman ρ = 0.389. That is a useful prior, not a predictor. The paper is careful to say alignment narrows the search; it does not solve it, because the coefficient matters just as much as the layer.

## 3. Steering as a budgeted search problem

**The problem.** If the operating point is concept-specific, steering quality becomes a property of the search, not only of the vector.

**The objective.** For concept $c$, define a utility over layer and coefficient:

$$
U_c(\ell, \alpha) = \tfrac{1}{2}\left(\mathrm{ConceptScore}_c(\ell, \alpha) + \mathrm{Coherence}_c(\ell, \alpha)\right) \in [0, 100]
$$

Both scores come from an LLM judge (Gemma 3 12B at temperature 0) averaged over 100 held-out questions. Averaging them penalizes the classic failure where a high coefficient maximizes concept expression and destroys the text. A response with concept score 80 and coherence 90 scores 85. The target is

$$
(\ell_c^*, \alpha_c^*) = \arg\max_{\ell \in \mathcal{L},\ \alpha \in \mathcal{A}} U_c(\ell, \alpha)
$$

and the budget $B$ is the number of $(\ell, \alpha)$ pairs you are allowed to evaluate.

**The difficulty metric.** $T_{95}$ is the number of trials a run needs to first reach 95% of the best utility it ever finds. If a run's best is 90, then $T_{95}$ is the first trial scoring at least 85.5. Small $T_{95}$ means a forgiving landscape where strong settings are easy to stumble onto.

![Figure 3 from Robertson et al. (2026): steerability over layer (columns) and coefficient (rows) on Gemma 3 27B with unit-mean vectors; golden_gate_centric (top) has one narrow peak, professional (bottom) is high almost everywhere](/imgs/blogs/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search-fig3.webp)

This is the most persuasive figure in the paper. For `professional`, almost any cell above coefficient 2.0 scores in the low 90s, and the best is layer 29 at coefficient 2.0 with 92.8. For `golden_gate_centric`, the grid sits around 46 to 47 nearly everywhere and the best cell, layer 40 at coefficient 4.0, reaches 81.8. A fixed-layer benchmark that picked layer 25 would call the Golden Gate concept unsteerable; one cell refutes that.

**The optimizer.** Each trial costs 100 generations plus 100 judge calls, so the paper uses Tree-structured Parzen Estimation (TPE) via Optuna, which models good and bad settings with separate densities and samples where the good one dominates. The default budget is 50 trials over all layers and nine coefficients in [0.5, 4.5], repeated over three seeds. Appendix H reports that TPE beats the fixed-interval grid within about 15 trials on average.

### Geometry-guided search

The practical move is simple. Rank the layers by $\mathcal{A}_c(\ell)$, keep the top 15, and let TPE search only those, with the coefficient range unchanged. Same budget, smaller space.

Across Gemma 2 2B, Gemma 3 27B and Llama 3.3 70B, this reduces $T_{95}$ from 13.7 ± 10.7 to 8.2 ± 8.0, a 39.8% reduction. Final best utility changes by only 0.16 on average and improves in 58% of runs. On Llama 3.3 70B, the largest search space, $T_{95}$ drops 42.7% and the best utility improves by 0.8 points. The ratio of the two means is a 40.1% drop (author-computed); the reported 39.8% is presumably an average of per-run reductions.

The restriction is uneven across models: using Appendix F's layer counts, top-15 keeps about 56% of Gemma 2 2B's 27 positions but only 19% of Llama's 81 (author-computed). No surprise the biggest speedup lands on Llama.

## 4. Why some concepts stay expensive: granularity

Alignment says where to look, but not why two concepts with similar alignment end at different ceilings and budgets. The paper's answer: what matters is how the disagreement between difference vectors is organized.

### Splitting alignment into two kinds of pairs

**The mechanism.** Every pair of unit difference vectors is one of two kinds:

- **Within-question pairs** share a question but use different prompt pairs ($q = q'$, $p \neq p'$).
- **Cross-question pairs** come from different questions ($q \neq q'$, any prompts).

Let $\gamma_c(\ell)$ be the mean cosine over within-question pairs and $\lambda_c(\ell)$ the mean over cross-question pairs. Alignment then decomposes exactly as a weighted average:

$$
\mathcal{A}_c(\ell) = \frac{N_W}{N_T}\,\gamma_c(\ell) + \frac{N_C}{N_T}\,\lambda_c(\ell) = w_W\,\gamma_c(\ell) + w_C\,\lambda_c(\ell)
$$

where $N_W$, $N_C$ and $N_T$ count within, cross and total pairs.

![Worked grid: the 5 by 100 matrix of difference vectors, with a within-question pair inside one column and a cross-question pair spanning two columns, plus the pair counts that set the weights](/imgs/blogs/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search-2.webp)

**The arithmetic.** With 5 prompt pairs and 100 questions, each column of the grid has 10 within-question pairs, so there are 1,000 in total. All pairs number 500 × 499 / 2 = 124,750, leaving 123,750 cross-question pairs. That gives $w_W \approx$ 0.008 and $w_C \approx$ 0.992, which matches the paper. The aggregate is numerically almost all cross-question similarity, so $\mathcal{A}_c \approx \lambda_c$.

The two terms isolate different failure modes:

| Term low | What it means | Fixable? |
| --- | --- | --- |
| $\gamma$ (within-question) | For one fixed input, different prompt framings disagree about the concept | Yes: better prompts, filtering, smarter aggregation |
| $\lambda$ relative to $\gamma$ | Prompts agree within each input, but the agreed direction rotates across inputs | Not by any single global vector |

### Concept granularity

**The definition.** The paper folds this into one ratio:

$$
G_c(\ell) = \frac{\gamma_c(\ell)}{\mathcal{A}_c(\ell)}
$$

and reports a concept-level number by averaging over layers. Since $\mathcal{A}_c \approx \lambda_c$ here, granularity is close to $\gamma_c / \lambda_c$ (my approximation, not the paper's notation). $G$ near 1 means grouping by question buys no extra agreement: one global direction serves every input. $G$ well above 1 means local agreement is high but the direction turns from input to input.

![Two vector sketches: on the left, three question groups bundle along one direction and their mean is long; on the right, three tight groups fan out about 60 degrees apart and their mean is a short compromise between them](/imgs/blogs/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search-1.webp)

**Back to the micro-example.** In the 0°/10° versus 10°/20° case, $\gamma$ = 0.985 and alignment is 0.980, so $G \approx$ 1.005. In the 0°/10° versus 60°/70° case, $\gamma$ is still 0.985 but alignment is 0.659, so $G \approx$ 1.49. The mean of the four unit vectors tells the same story. In the first case it has length 0.99. In the second it has length 0.86 and points at 35°, so each input receives only cos 35° to cos 25° (0.82 to 0.91) of the intended push and the rest leaks sideways into directions that input did not ask for (author-computed). That leakage is what a high-granularity concept pays on every forward pass.

**Why a single vector cannot fix it.** Appendix F runs a two-way ANOVA on the 5 × 100 grid of unit vectors. Averaged over concepts, layers and the three models, the question effect explains $\eta^2$ = 0.42 of directional variance, the prompt-by-question interaction another 0.42, and the prompt effect only 0.16. The ranking is stable across models (Spearman ρ 0.62 to 0.87): `humorous` and `sycophantic` are consistently context-dependent, `hallucinating` and `moralizing` context-stable.

The authors try to engineer around it on 8 concepts. Reweighting prompts changes steerability by +0.1 (the vector stays above 0.99 cosine to the baseline). Dropping the worst prompt costs 0.7. Taking the top singular vector of the question means costs 18.8 points, because that direction (cosine 0.04 to 0.12 with the baseline) captures the axis along which questions differ, not the shared concept. The conclusion is the clean one: a single vector cannot represent a subspace.

### Granularity predicts the ceiling and the cost

![Figure 4 from Robertson et al. (2026): granularity against best steerability (left, Pearson r = -0.46) and against average trials to 95% of best (right, Pearson r = 0.44, Spearman ρ = 0.37), with points from Gemma 2 2B, Gemma 3 27B and Llama 3.3 70B](/imgs/blogs/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search-fig4.webp)

Higher granularity goes with a lower best-found utility (Spearman ρ = -0.46) and with more trials to approach it (Spearman ρ = 0.37, p = 0.003). The paper's summary quotes the Pearson value for the second relation (r = 0.44), which is higher than the Spearman one in the body; both are printed on the panel. Granularity also edges out the raw question effect as a predictor (ρ = -0.46 versus -0.40).

On Llama 3.3 70B the five highest-granularity concepts (about 1.19 to 1.23) reach best utilities of 59.9 to 81.7, while the four lowest (about 0.96 to 1.01) reach 78.1 to 93.5. Real but noisy, which is what a correlation of 0.46 looks like.

## 5. GRACE: separating removable noise from real rotation

Granularity is not something you can optimize away. But a concept's apparent difficulty also includes estimation noise sitting on top of that floor, and some of that noise is removable. GRACE (Granularity- and Representation-Aware Concept Engineering) is the paper's workflow for telling the two apart. It computes $\mathcal{A}_c$, $\gamma_c$, $\lambda_c$ and $G_c$ from cached activations, then checks three diagnostics, each paired with a fix.

**Magnitude outliers.** Plain DiffMeans weights each difference vector by its norm, so a few huge samples can drag the mean. The diagnostic is the coefficient of variation of the norms; the fix is **unit-mean** construction, which normalizes before averaging:

$$
v_\ell^{\text{unit}} = \frac{1}{N}\sum_{p,q} \hat{v}_\ell^{(p,q)}
$$

On Gemma 3 27B the norm CV correlates with the unit-mean gain at r = +0.65, and unit-mean helps 12 of 20 concepts with no loss beyond 1 point. The best case is `golden_gate_centric` at +6.54, where a handful of samples carried norms about ten times the rest. The diagnostic does not transfer to the other two models, whose norms vary less.

**Prompt-pair heterogeneity.** Sometimes one or two of the five prompt pairs estimate a different direction. The diagnostic is the 5 × 5 cosine matrix of per-prompt mean directions; persistent block structure across layers is the signal. The fix is **clustering**: keep the largest subset of pairs with mutual cosine above 0.7 and average only those.

![Figure 14 from Robertson et al. (2026): the hallucinating case. Left, per-prompt-pair similarity on Gemma 2 2B with pairs 3 and 4 misaligned; center, steerability against coefficient, where the plain vector's coherence collapses above about 2.5 while the cluster vector holds; right, the same diagnostic on Gemma 3 27B with different outlier pairs](/imgs/blogs/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search-fig5.webp)

On Gemma 2 2B, dropping pairs 3 and 4 for `hallucinating` gives +3.19 at the selected operating point and, at matched settings, +3.80 coherence. On Gemma 3 27B the same concept has block structure too, but with pairs 1 and 4, and clustering hurts by 1.34: the larger model shrugs off the outliers, so removing them removes useful diversity. Since the heatmap cannot predict the sign, GRACE adds a 10-run pilot, which accepts clustering on 6 of 60 (model, concept) pairs.

**Representational fragmentation.** The alignment prior is computed on prompt-boundary activations, but the steering vector comes from response-averaged ones. For some concepts the two layer profiles barely correlate, and the prior points to the wrong layers. The diagnostic is the Pearson correlation between the two alignment profiles across layers, with a threshold of 0.2. The fix is to search the union of both top-15 sets (typically 20 to 25 layers). `golden_gate_centric` on Gemma 2 2B has a correlation of -0.05: prompt-boundary alignment peaks early, the real optimum sits at layers 24 to 25, and the constrained search gives up 9.14 points until the union recovers them. Across the dataset the union cuts failure cases from 8 to 4 and raises best-layer capture from 75% to 83%.

![Bar chart of the best single-case gain for each GRACE remedy: unit-mean averaging 6.54 points, prompt-pair clustering 3.19 points, union of top-15 layers 9.14 points, with where each remedy fires](/imgs/blogs/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search-3.webp)

These are best single cases. Each diagnostic abstains on most concepts, so the aggregate gain is modest, and none of the fixes lifts the granularity ceiling. They remove estimation error; they cannot unrotate a concept.

## 6. Results at a glance

| Quantity | Value | Scope |
| --- | --- | --- |
| $T_{95}$, all layers vs top-15 aligned | 13.7 ± 10.7 vs 8.2 ± 8.0 (-39.8%) | 3 models × 20 concepts × 3 seeds, 50-trial TPE |
| $T_{95}$ reduction on Llama 3.3 70B | -42.7%, best utility +0.8 | 20 concepts |
| Change in best utility under restriction | +0.16 mean, better in 58% of runs | all runs |
| Granularity vs best utility | Spearman ρ = -0.46 | pooled, 60 model-concept pairs |
| Granularity vs $T_{95}$ | Spearman ρ = 0.37 (Pearson 0.44) | pooled |
| ANOVA variance shares | question 0.42, interaction 0.42, prompt 0.16 | 3 models, all layers |
| Best GRACE gains | unit-mean +6.54, cluster +3.19, union +9.14 | single (model, concept) cases |
| Compute | about 4,000 GPU-hours | H100s, A6000, GH200 |

The baseline for "geometry-guided" is the same TPE search over all layers, not a fixed-layer benchmark, which keeps the comparison fair.

**What is load-bearing and might not transfer.** First, the 20 concepts are persona and topic styles (maritime, humorous, sycophantic, evil), the regime where DiffMeans steering is known to work; refusal or reasoning style may have different geometry. Second, every number passes through one LLM judge. Appendix B.4 shows that three judges agree on the per-setting ranking (concept-score Pearson r from 0.82 to 0.94; the text says at least 0.83) but differ by 19 points in absolute calibration, and only agree on the best configuration for 9 of 20 concepts. Third, "best-found utility" is defined by the search itself, so $T_{95}$ is relative to a ceiling that a 50-trial run might not reach.

## 7. Critique

**What is strong.** The reframe is right, and it is overdue. Fixed-hyperparameter steering benchmarks conflate a weak vector with a mis-tuned one, and Figure 3 shows the gap is not subtle. The within/cross decomposition is exact and cheap, and the ANOVA experiment that tries and fails to build a better single vector from question structure is the kind of negative result that makes the positive claim believable. The paper also reports where its own prior hurts (8 of 60 pairs).

**What is weak or inconsistent.** Several things do not line up, and they are worth stating plainly:

- **The utility is defined two ways.** Equation 8 and Section 4 use the mean of concept score and coherence. The cross-judge analysis in Appendix B.4 says "utility is concept score times coherence divided by 100." These rank operating points differently near collapse.
- **The scope of the headline correlations shifts.** Section 5.2 attributes ρ = -0.46 to "the 20 concepts on Gemma 3 27B" and ρ = 0.37 to Llama 3.3 70B, yet Figure 4 plots all three models together and Appendix F gives ρ = -0.46 for n = 60 pooled pairs.
- **The worst fragmentation loss has two values.** Section 6 says the alignment restriction causes a 10.80-point drop in the worst case; Appendix J.3 describes the clearest case as giving up 9.14 points, and Table 10 lists 9.14 as the maximum recovery.
- **Granularity below 1 is never explained.** The text interprets $G \approx 1$ as stable and larger as rotating, but 10 of 20 concepts on Gemma 3 27B have $G$ below 1 (seven below 0.9, down to 0.725). Since $\mathcal{A} \approx \lambda$, that means within-question pairs agree less than cross-question pairs, which is a prompt-heterogeneity signature, not context stability. The scale needs a reading for that half of the axis.
- **"Strong prior" is a moderate correlation.** The pooled alignment-to-concept-score relation in Figure 2 is r = 0.338.

The missing ablation is the obvious next step the paper itself names: multi-vector or context-routed steering on the high-granularity concepts, to show that the predicted ceiling actually lifts when you stop forcing one direction. Without it, "granularity reflects irreducible rotation" rests on the failure of three rank-1 constructions rather than on the success of a rank-k one. This connects directly to the [MSRS multi-subspace steering work](/blog/paper-reading/ai-interpretability/msrs-adaptive-multi-subspace-representation-steering-for-attribute-alignment-in-large-language-models) and to the curved persona geometry in [PersonaManifold](/blog/paper-reading/ai-interpretability/personamanifold-revealing-and-exploiting-curved-geometry-in-llm-persona-represen).

**What would change my mind.** If a rank-2 or question-routed steering method, given the same 50-trial budget, closed most of the gap on high-granularity concepts like `evil` and `golden_gate_centric` but not on low-granularity ones, I would treat granularity as a genuine measure of directional rank. If instead the gains were uniform across the granularity axis, or if granularity's correlation with best utility vanished under a second judge's utility, I would read it as a proxy for concept specificity, which Appendix G already hints at, rather than as geometry.

The practical takeaway survives the caveats: before declaring a concept unsteerable, compute its alignment profile, search the top layers with a real optimizer, and check granularity. The [linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis) holds well enough to make steering cheap for some concepts; this paper tells you which ones in advance.

## References

- Robertson, J. T., Zhu, J., Vikalo, H., and Wang, Z. (2026). *When Is Rank-1 Steering Cheap? Geometry, Granularity, and Budgeted Search.* NeurIPS 2026 poster. arXiv: [2605.16362](https://arxiv.org/abs/2605.16362) (v2 read for this post). Venue page: [neurips.cc/virtual/2026/poster/148838](https://neurips.cc/virtual/2026/poster/148838).
- Code: [github.com/johntrob14/GRACE](https://github.com/johntrob14/GRACE). Project page: [johntrob14.github.io/SteeringVectorGranularity](https://johntrob14.github.io/SteeringVectorGranularity/index.html).
- Chen, R., Arditi, A., Sleight, H., Evans, O., and Lindsey, J. (2025). *Persona Vectors.* The extraction pipeline used here; see the [Persona Vectors post](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models).
- Related on this site: [MSRS: adaptive multi-subspace representation steering](/blog/paper-reading/ai-interpretability/msrs-adaptive-multi-subspace-representation-steering-for-attribute-alignment-in-large-language-models), [PersonaManifold](/blog/paper-reading/ai-interpretability/personamanifold-revealing-and-exploiting-curved-geometry-in-llm-persona-represen), and [the linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis).
