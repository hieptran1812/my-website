---
title: "Analyzing and Steering Reflection in Large Reasoning Models: Reflection Is a Region, and Easy Problems Own Part of It"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Teng et al. score every SAE feature for reflection without keyword lists, find that reflection occupies a continuous region of a reasoning model's hidden space with an easy-problem corner, and turn that corner into one static steering vector that adds accuracy while trimming tokens."
tags: ["paper-reading", "sparse-autoencoders", "activation-steering", "reflection", "large-reasoning-models", "representation-geometry", "difficulty-slope", "overthinking", "interpretability", "emnlp-2026-findings"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/analyzing-and-steering-reflection-in-large-reasoning-models-a-difficulty-aware-g-fig2.webp"
excerpt: "Reasoning models do not store 'wait, let me check' in one SAE feature. They spread it over a neighborhood of directions, and the part of that neighborhood that fires mostly on easy problems is the part you can switch off for free."
paper:
  title: "Analyzing and Steering Reflection in Large Reasoning Models: A Difficulty-Aware Geometric Approach"
  authors: "Ge Teng, Chen Shen, Ting Mao, Xiang Tian, Xuesong Liu, Rongxin Jiang, Yaowu Chen, Jieping Ye"
  venue: "Findings of EMNLP 2026; read from the ACL Anthology PDF"
  url: "https://aclanthology.org/2026.findings-emnlp.326/"
---

> [!tldr]
> **What it claims.** Reflection in large reasoning models (the "wait, let me double-check" behavior) is not one sparse-autoencoder feature. It is a continuous region of hidden-state space, and inside that region the model uses different sub-regions for easy and hard problems.
>
> **The mechanism in one line.** Score every SAE feature for reflection (Reflection Score), fit how that score changes with problem difficulty (Difficulty Slope), then subtract a single fixed vector built from the features that are reflective *and* easy-leaning.
>
> **Why it matters.** It replaces keyword lists with an LLM annotator, gives a quantitative test that "concepts live in regions" (neighborhood correlation of 0.487 to 0.630 against a shuffled null near zero), and the intervention is a one-line residual-stream add.
>
> **Most surprising result.** Suppressing easy-problem reflection raises accuracy on the *hard* benchmarks (AIME24 +3.75, GPQA +2.53 on the LLaMA3 distill), while amplifying hard-problem reflection does nothing useful.
>
> **Where it is thin.** The steering vector and the strength $\alpha$ are both fit on MATH500, the same set it reports gains on; every model is 8B or smaller; and the per-level story rests on five coarse difficulty bins.

![Figure 1 from Teng et al. (2026): the full pipeline, from LRM-annotated reflection steps through SAE statistics to a steering vector added in the residual stream](/imgs/blogs/analyzing-and-steering-reflection-in-large-reasoning-models-a-difficulty-aware-g-fig1.webp)

The diagram above is the whole method at a glance: classify steps, collect SAE activations, compute two statistics per feature, look at where those statistics live in space, then steer. The rest of this post unpacks each box and checks whether the numbers carry the story.

## The problem

Reasoning models such as the DeepSeek-R1 distills learned, mostly during reinforcement learning, to stop mid-solution and second-guess themselves. That reflection is why they solve hard math, and also why they burn thousands of tokens re-verifying trivial steps on a level-1 problem.

Interpretability work on this behavior has mostly taken a shortcut. Find the token "wait", find the SAE feature that fires hardest on it, and steer that one feature. The authors list two problems with this:

1. **Keywords are a biased sample of reflection.** Newer models like DeepSeek-R1-0528 and GPT-oss say "wait" less, and a step can reflect without any trigger word.
2. **One feature is a tiny slice of a big behavior.** SAEs give you thousands of monosemantic directions, but nobody had asked how the reflection-related ones are arranged relative to each other.

Our post on [manifold steering for overthinking](/blog/paper-reading/ai-interpretability/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering) attacks the same symptom from the dense side, cleaning a difference-in-means direction with PCA. This paper builds the direction up from sparse features instead.

## Contributions

1. **Keyword-free reflection labels** from an auxiliary reasoning model, checked against 400 hand-labeled steps.
2. **Two per-feature statistics**: a Reflection Score and a Difficulty Slope.
3. **A geometric test** that reflection lives in a region of decoder space, with a shuffle null.
4. **One static steering vector** that suppresses easy-leaning reflection and improves accuracy and token use on three models.

## Method

The SAE side is standard. For a residual-stream activation $x \in \mathbb{R}^{d_{model}}$, the encoder produces a sparse code $f = \mathrm{ReLU}(W_{enc}x + b_{enc})$ with $f \in \mathbb{R}^{d_{SAE}}$ and $d_{SAE} \gg d_{model}$. The decoder reconstructs $\hat{x} = W_{dec} f$, so column $W_{dec}^{i}$ is the direction of feature $i$, and $f_i(x)\lVert W_{dec}^{i}\rVert$ is how strongly that direction is present in $x$.

The three SAEs:

| Model | Hook point | SAE width $d_{SAE}$ | Source |
| --- | --- | --- | --- |
| DeepSeek-R1-Distill-LLaMA3-8B | layer 15, residual post | 32,768 | pretrained, open source |
| DeepSeek-R1-Distill-Qwen2.5-7B | layer 14, residual post | 57,344 | trained by the authors |
| Qwen3-4B-Thinking-2507 | layer 17, residual post | 40,960 | trained by the authors |

### Technique 1: labeling reflection without keywords

**The problem.** To score a feature for reflection you need a set of reflection tokens. A keyword rule either misses reflection that does not start with "wait" or flags every "but" in ordinary algebra.

**The mechanism.** Sample solutions to MATH500, split each trajectory on blank lines into steps, and ask DeepSeek-R1-Distill-Qwen-14B a two-way question per step: "Reflection Step" or "Common Reasoning Step". Out of 252,298 valid steps, 41,475 (16.4%) came back as reflection. The reflection token set $D_R$ is every token inside a reflection step plus a 3-token window on each side; everything else is $D_{\neg R}$.

**Does it beat keywords?** On 400 randomly sampled steps checked by hand:

| Detector | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| LLM classifier | 93.25 | 96.02 | 91.04 | 93.46 |
| Keyword, step starts with it | 82.00 | 83.41 | 82.63 | 83.02 |
| Keyword, step contains it | 81.75 | 77.38 | 92.42 | 84.23 |

The "contains" rule buys recall with false positives; "starts with" is precise-ish but misses about one reflection step in six. Two re-annotators from other model families (DeepSeek-V4-Pro and Qwen3.7-Plus) agree with the original labels on 86.8% and 88.2% of 2,000 steps, and both label reflection somewhat more liberally (21.2% and 17.8% versus 15.6%).

**When it fails.** Reflection has no formal definition. Borderline steps that mix checking with new computation are exactly where annotators disagree, and the whole downstream pipeline inherits that threshold. The labels are also text-level: the method asks "does this step read as reflection", not "is the model internally verifying".

### Technique 2: the Reflection Score

**The problem.** Given labeled tokens, which of 32,768 features belong to reflection? Raw mean activation favors features that fire everywhere. A variance-normalized statistic (a t-score, say) punishes sparse features that fire rarely but sharply, such as the comma after "wait".

**The analogy.** Treat each token set as a budget pie. Ask what share of total feature activation each feature takes on reflection tokens, and what share it takes on ordinary tokens. A reflection feature is one whose slice grows when you switch pies.

**The math.** Define the mean scaled activation of feature $i$ on each set:

$$
A_i^{R} = \mathbb{E}_{x \in D_R}\big[f_i(x)\,\lVert W_{dec}^{i}\rVert\big], \qquad
A_i^{\neg R} = \mathbb{E}_{x \in D_{\neg R}}\big[f_i(x)\,\lVert W_{dec}^{i}\rVert\big]
$$

and the Reflection Score as the difference of shares, rescaled by the dictionary size:

$$
S_i = d_{SAE}\left(\frac{A_i^{R}}{\sum_{j=1}^{d_{SAE}} A_j^{R}} \;-\; \frac{A_i^{\neg R}}{\sum_{j=1}^{d_{SAE}} A_j^{\neg R}}\right)
$$

Here $d_{SAE}$ is the number of features, $f_i(x)$ is feature $i$'s activation on token $x$, and $\lVert W_{dec}^{i}\rVert$ is its decoder column norm. Multiplying by $d_{SAE}$ makes a score of 1 mean "the share moved by one average feature's worth".

**Worked micro-example.** Take a toy SAE with four features. On reflection tokens the mean activations are $(6, 2, 1, 1)$, so the shares are $(0.6, 0.2, 0.1, 0.1)$. On ordinary tokens they are $(2, 4, 2, 2)$, shares $(0.2, 0.4, 0.2, 0.2)$. The scores are ${4} \times (0.4, -0.2, -0.1, -0.1) = (1.6, -0.8, -0.4, -0.4)$. Feature 1 is reflective, feature 2 is an ordinary-reasoning feature.

One property the paper does not state, which I derived: because both share vectors sum to one, the scores always sum to zero. The Reflection Score is a zero-sum reallocation, so every positive score is paid for by negative scores elsewhere.

**What it finds.** The top-ranked features for the LLaMA3 SAE are a mixed bag: a feature that fires on the blank line ending a step, the comma after "wait", the word "me" in "let me verify", and higher-level ones like "expressions about detecting mistakes and pursuing alternative solutions". The single highest-scoring feature (score 63.1) is described as a "common feature that activates on various texts", which tells you the score also catches generic features whose share happens to rise in reflection contexts.

**When it fails.** Averaging means a feature that fires on 1% of reflection tokens at huge intensity scores the same as one that fires gently on all of them. The authors call that a feature; I would call it a design choice with a cost.

### Technique 3: reflection is a region, tested by neighbors

**The problem.** "Concepts are represented by regions" is easy to claim from a pretty UMAP and hard to falsify. The authors need a number.

**The mechanism.** Treat each decoder column as a point on the unit sphere. For every feature, find its $k$ nearest neighbors by cosine similarity and compute the similarity-weighted mean of their Reflection Scores. If reflection were scattered across isolated directions, a feature's neighbors would tell you nothing about its own score.

$$
w_{ij} = \frac{W_{dec}^{i}\cdot W_{dec}^{j}}{\lVert W_{dec}^{i}\rVert\,\lVert W_{dec}^{j}\rVert}, \qquad
S_i^{nbr} = \frac{\sum_{j \in K_k} S_j\, w_{ij}}{\sum_{j \in K_k} w_{ij}}, \qquad k = \sqrt{d_{SAE}}
$$

$K_k$ is the set of the $k$ nearest feature IDs, and $w_{ij}$ is the cosine between feature $i$ and neighbor $j$. For the 32,768-wide LLaMA3 SAE, $k$ is about 181 (my arithmetic).

![Illustrative sketch of the paper's geometric claim: reflection features form one region, with an easy-problem corner and a hard-problem corner, and the weighted center drifts as difficulty rises](/imgs/blogs/analyzing-and-steering-reflection-in-large-reasoning-models-a-difficulty-aware-g-1.webp)

The sketch is the mental model; the evidence is the paper's Figure 2.

![Figure 2 from Teng et al. (2026): (a) UMAP of Reflection Scores, (b) a feature's score against its neighbors' score, (c) the weighted reflection centroid by difficulty level, (d) UMAP of Difficulty Slopes, (e) the slope's neighborhood correlation, all for the LLaMA3 distill](/imgs/blogs/analyzing-and-steering-reflection-in-large-reasoning-models-a-difficulty-aware-g-fig2.webp)

**The numbers.** The Pearson correlation between $S_i$ and $S_i^{nbr}$, with the shuffle control that permutes scores across features while keeping the decoder fixed:

| Model | Reflection Score r | Shuffled | Difficulty Slope r | Shuffled |
| --- | --- | --- | --- | --- |
| LLaMA3 distill | 0.487 | -0.001 ± 0.006 | 0.268 | 0.002 ± 0.007 |
| Qwen2.5 distill | 0.586 | 0.001 ± 0.003 | 0.429 | -0.002 ± 0.004 |
| Qwen3-4B-Thinking | 0.630 | 0.001 ± 0.006 | 0.459 | 0.002 ± 0.006 |

The shuffle rules out decoder geometry alone (clumps of near-duplicate features, say) as the source: the correlation comes from which directions got reflection semantics.

**When it fails.** Neighborhood correlation shows smoothness, not a single connected blob. Two or three separate clumps of reflection features would also pass this test. Feature splitting, which we covered in [the absorption paper](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders), also produces families of nearby features with related meanings, and that would read as a "region" here too.

### Technique 4: the Difficulty Slope

**The problem.** MATH500 tags each problem with a level from 1 to 5. Does the reflection region behave the same at every level?

**First look: the centroid.** Recompute the Reflection Scores separately on each level, then take the score-weighted, normalized mean of the positive-score feature directions:

$$
\tilde{C} = \sum_{i=1}^{d_{SAE}} \mathbb{1}(S_i > 0)\, S_i\, \frac{W_{dec}^{i}}{\lVert W_{dec}^{i}\rVert}, \qquad C = \frac{\tilde{C}}{\lVert \tilde{C}\rVert}
$$

Panel (c) of Figure 2 plots this centroid for levels 1 to 5 and shows it walking from lower-left to upper-right. Five points in a UMAP are thin evidence, so the authors move to a per-feature statistic.

**The mechanism.** For each feature $i$, compute $S_i^{(l)}$ at each level $l \in \{1,2,3,4,5\}$ and fit a line:

$$
S_i^{(l)} = k_i\, l + b_i
$$

The slope $k_i$ is the Difficulty Slope. A positive slope means the feature takes a bigger share of reflection as problems get harder; a negative slope means it is mostly used when reflecting on easy problems.

![Three illustrative features, each with five per-level Reflection Scores and a fitted line: a hard-leaning feature is kept, an easy-leaning one is suppressed, and a flat one is ignored](/imgs/blogs/analyzing-and-steering-reflection-in-large-reasoning-models-a-difficulty-aware-g-2.webp)

**Worked micro-example.** With levels 1 to 5 the least-squares slope is $k = \sum_l (l - 3)\,S^{(l)} / 10$. For the easy-leaning feature in the chart, scores $(4.0, 3.3, 2.9, 2.1, 1.5)$ give $(-8.0 - 3.3 + 0 + 2.1 + 3.0)/10 = -0.62$. The hard-leaning feature, $(1.0, 1.6, 2.4, 3.1, 3.9)$, gives $+0.73$. The flat one comes out at $-0.01$.

**Is it robust?** Three checks, all on the LLaMA3 distill:

- **Bootstrap.** Resampling the 500 problems 1,000 times gives refit slope vectors with cosine 0.941 to the original (95% interval 0.829 to 0.985).
- **No labels needed.** Replacing the human levels with five quantile bins of the model's own output length recovers the slopes at Pearson $r = 0.886$; an LRM difficulty rating gets 0.930. Mean output length rises from 1,878 tokens at level 1 to 6,344 at level 5.
- **Bin count.** Using 3, 5 or 10 length bins gives 0.891, 0.886 and 0.872.

Panel (d) of Figure 2 shows a visible sub-cluster of negative-slope features inside the positive-score region, and the slope itself has neighborhood correlation 0.268 to 0.459 with a near-zero shuffle. That is the paper's central geometric claim: the reflection region has an easy-problem corner.

**When it fails.** Individual slopes are noisy, and the authors say so. A line through five points cannot tell a feature that peaks at level 3 from a flat one. The answer the paper gives is that steering aggregates thousands of features, so individual noise averages out.

## Difficulty-informed steering

**The bet.** Hard problems need reflection; easy ones mostly do not. So the reflection features that fire *mainly* on easy problems are probably ritual checking, and removing them should cost little.

**The mechanism.** Keep features that are reflective and easy-leaning, weight them by how much of each they are, normalize, and sum their directions:

$$
w_i =
\begin{cases}
S_i \cdot k_i, & S_i > 0 \text{ and } k_i \lt 0 \\
0, & \text{otherwise}
\end{cases}
\qquad
\hat{w}_i = \alpha\,\frac{w_i}{\sum_j \lvert w_j\rvert}
\qquad
v_{steer} = \sum_i \hat{w}_i\, \frac{W_{dec}^{i}}{\lVert W_{dec}^{i}\rVert}
$$

Every kept $w_i$ is negative (positive score times negative slope), so adding $v_{steer}$ pushes the residual stream *away* from those directions. The vector is added at every token position at the SAE's hook layer. $\alpha$ sets the strength and is fixed at 5 for every experiment.

![Toy five-feature run of the weight construction: only the reflective, easy-leaning features survive the filter, and normalization makes the kept weights sum to minus alpha](/imgs/blogs/analyzing-and-steering-reflection-in-large-reasoning-models-a-difficulty-aware-g-3.webp)

**Worked micro-example.** In the grid above, feature C (score 3, slope +1) is a hard-problem feature and is dropped. Feature D has a negative score and is dropped. A, B and E survive with products $-2.0$, $-3.0$ and $-0.5$; their absolute sum is 5.5, so with $\alpha = 5$ the weights become $-1.82$, $-2.73$ and $-0.45$.

In code, the whole method after the statistics is a few lines (my sketch, not the authors' release):

```python
import torch

def build_steering_vector(W_dec: torch.Tensor, S: torch.Tensor, k: torch.Tensor, alpha: float = 5.0):
    """W_dec: [d_model, d_sae] decoder; S, k: [d_sae] Reflection Score and Difficulty Slope."""
    mask = (S > 0) & (k < 0)                      # reflective AND easy-leaning
    w = torch.where(mask, S * k, torch.zeros_like(S))
    w_hat = alpha * w / w.abs().sum()            # kept weights sum to -alpha
    dirs = W_dec / W_dec.norm(dim=0, keepdim=True)
    return dirs @ w_hat                          # [d_model]

def add_hook(module, inputs, output, v):
    hidden = output[0] if isinstance(output, tuple) else output
    hidden = hidden + v.to(hidden.dtype)         # every token position, every query
    return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

# v = build_steering_vector(sae.W_dec, S, k)
# hook the residual stream at the SAE's layer (check the release's layer-index convention)
# model.model.layers[15].register_forward_hook(lambda m, i, o: add_hook(m, i, o, v))
```

**How many features does it use?** The filter keeps 6,766 features (20.6% of the dictionary) for LLaMA3, 5,381 (9.4%) for Qwen2.5 and 5,826 (14.2%) for Qwen3. But the vector is dominated by its heaviest entries: rebuilding it from the top 1% of kept features gives cosine 0.985 to 0.998 with the full vector. So the sign-flip noise near $k_i = 0$ that worried us above barely moves it.

By the triangle inequality $\lVert v_{steer}\rVert \le \alpha$ (my observation). The keyword baseline is scaled to norm 2 "to approximately match" the vector, so the kept directions are far from parallel.

**Note what is static.** Difficulty enters only when the vector is built; at inference the same vector goes into every query.

## Experiments and results

Three models, each steered with its own vector built from its own MATH500 responses, evaluated on MATH500 (4 samples per problem), AIME24 (16 samples) and GPQA Diamond (8 samples), with a 32,768-token output cap. "Cutoff" is the share of generations that hit the cap. Baselines:

- **Keyword steering:** the single SAE feature most activated by "wait", scaled to norm 2.
- **Reflection Score only:** the same pipeline with $w_i = S_i$, no slope, $\alpha = 5$. This is the key ablation.
- **Probability-based:** Liu et al. (2025), which suppresses the "wait" token whenever its predicted probability is below 0.3.

![Table 2 from Teng et al. (2026): accuracy, average tokens and cutoff rate for three models, three benchmarks and five methods](/imgs/blogs/analyzing-and-steering-reflection-in-large-reasoning-models-a-difficulty-aware-g-fig3.webp)

For the difficulty-informed method, averaged over the nine model-benchmark cells, that is +2.25 accuracy points and 5.3% fewer tokens, matching the abstract. The paper calls this "2.25%", but it is percentage points.

![Average accuracy change against average token change for the four interventions, computed from the paper's Table 2](/imgs/blogs/analyzing-and-steering-reflection-in-large-reasoning-models-a-difficulty-aware-g-4.webp)

The trade-off chart averages each method's Table 2 changes over all three models (my arithmetic). Keyword steering saves the most tokens (about 16%) but loses about 4 accuracy points. Using the Reflection Score alone loses 1.4 points for a 5.8% token saving. The probability baseline gains 0.7 points. Adding the Difficulty Slope is what moves the method from a trade-off to a free lunch, and the slope-free ablation is the cleanest evidence in the paper that the slope matters.

**Significance.** Treating each sample index as one run, accuracy improves in all nine configurations, six significantly under a one-sided paired t-test; tokens fall in eight of nine, six significantly; Fisher's combined test gives $p \lt 10^{-6}$ for both. The weakest cell is LLaMA3 on AIME24, where tokens do not move at all ($p = 0.504$), and AIME24 runs have standard deviations of 5 to 7.6 points because the set has only 30 problems.

### Where the gain lands, by level

![Table 3 from Teng et al. (2026): per-level effect of steering for the LLaMA3 distill on MATH500](/imgs/blogs/analyzing-and-steering-reflection-in-large-reasoning-models-a-difficulty-aware-g-fig4.webp)

On easy levels the vector mostly saves tokens (level 1: -25.7%, level 2: -16.5%) at a small accuracy cost (-0.58 and -0.55). On level 5 it adds +2.98 accuracy and still saves 11.8% of tokens. The authors' explanation is compensation: with the easy-problem checking suppressed, the model leans on its hard-problem reflection features instead. That is a conjecture; no experiment in the paper measures the hard-feature activations after steering.

### The ablations that carry the argument

**Strength.** On LLaMA3 MATH500, $\alpha$ of 2.5, 5, 10 and 20 gives accuracy changes of +0.20, +0.70, +0.60 and -0.45, with token savings flat between 10.2% and 12.8%. The token effect saturates early; accuracy has a sweet spot.

**Direction.** This is the most interesting table in the paper:

| Variant (LLaMA3, $\alpha = 5$) | MATH500 | AIME24 | GPQA | Avg change |
| --- | --- | --- | --- | --- |
| Baseline | 87.35 / 5730 | 48.75 / 14440 | 47.79 / 9895 | |
| Suppress easy (ours) | 88.05 / 5143 | 52.50 / 14445 | 50.32 / 9516 | +2.33 / -4.7% |
| Amplify hard | 87.90 / 5763 | 47.92 / 15030 | 48.04 / 9848 | +0.0 / +1.4% |
| Both | 87.75 / 5482 | 49.17 / 14693 | 48.48 / 9921 | +0.50 / -0.8% |

Pushing hard-problem reflection harder does nothing, and adding it on top of suppression cancels most of the gain. The authors' reading is that these models already reflect plenty, so more reflection competes with reasoning for the token budget. Either way, the asymmetry means the vector is not a "difficulty dial".

**Transfer.** A vector built from LLaMA3's responses and applied to the Qwen models still beats baseline everywhere (Qwen2.5 AIME24 +2.29, GPQA +3.03), but less than in-domain vectors (+4.37 and +3.41). The paper does not spell out how statistics from LLaMA3 text reach each Qwen SAE; I read it as recomputing them on the target model's SAE over LLaMA3-generated responses.

**What the suppressed features mean.** The authors pull Neuronpedia explanations for the 100 highest and 100 lowest steering coefficients among positive-score features. The hard-leaning set looks *exploratory*: hesitation words like "wait" and "but", speculation, raw uncertainty. The easy-leaning set, the one being suppressed, looks *evaluative*: rechecking, affirming, confirming conclusions. So the method is not "suppress wait". It suppresses the verify-and-confirm loop and leaves the hesitation that precedes real exploration. In their case study the unsteered model wrongly calls $x^2 - 1$ irreducible and spends its reflection re-counting degrees; the steered one factors it and answers correctly.

## Critique

**What is strong.**

- **The shuffle null.** Many "concepts form regions" papers stop at a UMAP. Permuting scores while keeping the decoder fixed, and getting zero, is the right control.
- **The slope-free ablation.** Reflection-Score-only steering is the method minus its one new ingredient, and it underperforms on every average. That isolates the contribution.
- **Honest scoping.** Static intervention, noisy individual slopes, annotator dependence and correlational evidence are all named in the Limitations.

**What is weak.**

- **In-distribution tuning.** The vector is built from MATH500 responses, $\alpha = 5$ is picked from an ablation run on MATH500 (Table 4's $\alpha = 5$ row is the Table 2 MATH500 row), and MATH500 is one of the three reported benchmarks. AIME24 and GPQA are the clean transfer tests; MATH500 is not.
- **Small models only.** The Limitations section says "fewer than 8 billion parameters", while the main model is an 8B LLaMA3 distill. A small wording slip, but the scale question is real: nothing here says the easy corner exists at 70B.
- **"Consistently outperforms" overreaches.** Table 2's caption says the method beats the other approaches consistently. On accuracy it is best in eight of nine cells (Reflection-Score-only edges it on Qwen3 MATH500, 95.70 vs 95.65). On tokens, keyword steering saves more in eight of nine cells, and LLaMA3 AIME24 saves nothing.
- **Region versus clusters.** Neighborhood correlation cannot distinguish one region from several nearby families of split features. A connected-component or persistent-homology analysis would make the "continuous region" wording earned.
- **The compensation story is untested.** The per-level gain on hard problems is explained by the model "adopting more" hard-problem reflection features, but nobody measured those features' activations after steering. That measurement is cheap and would settle it.

**Missing baselines.** A random direction of matched norm restricted to positive-score features, and a dense difference-in-means vector (easy reflection minus hard reflection) at the same layer, would show whether the SAE decomposition is doing work beyond picking the right contrast.

**What would change my mind.** If a matched-norm vector built from *random* positive-score features gave most of the AIME24 and GPQA gain, I would stop believing the difficulty geometry is the active ingredient and read this as "a small push away from reflection helps these models". Conversely, if a held-out difficulty dataset (not MATH500) produced a near-identical slope vector and the same gains, I would take the easy-corner claim as a property of the model rather than of one benchmark.

## What I'd build with this

These are my extrapolations, not the paper's claims.

1. **Per-query steering.** The output-length proxy at $r = 0.886$ suggests a cheap online difficulty estimate: run a few hundred tokens, read the current activation's projection onto the hard and easy centroids, and scale $\alpha$ per query. The authors name this as future work.
2. **Apply the score-plus-slope recipe to other behaviors.** Any behavior with a natural ordinal axis (refusal by harm severity, tool use by task length) can be given a "slope" and split the same way. The [geometric decomposition of prompt steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering) post is a good companion for thinking about which sub-directions matter.
3. **Check the region claim with topology.** Run connected components on the $k$-NN graph restricted to positive-score features and report how many there are. One component would make the headline literal.

## References

- Teng, G., Shen, C., Mao, T., Tian, X., Liu, X., Jiang, R., Chen, Y., Ye, J. (2026). *Analyzing and Steering Reflection in Large Reasoning Models: A Difficulty-Aware Geometric Approach.* Findings of EMNLP 2026, pages 6891 to 6915. [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.326/), [PDF](https://aclanthology.org/2026.findings-emnlp.326.pdf). This post was written from the Anthology PDF.
- Liu et al. (2025), the probability-based "wait" suppression baseline used in Table 2.
- Neuronpedia SAE for the LLaMA3 distill (layer 15, 32k features), used for the feature explanations in the paper's Appendix L.
- On this site: [Mitigating Overthinking in Large Reasoning Models via Manifold Steering](/blog/paper-reading/ai-interpretability/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering), [A is for Absorption: feature splitting in SAEs](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders), [Geometric Decomposition of Prompt Steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering).
