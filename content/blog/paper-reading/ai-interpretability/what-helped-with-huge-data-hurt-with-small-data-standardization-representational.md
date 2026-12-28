---
title: "What Helped with Huge Data Hurt with Small Data: Why Embedding Standardization Flips Sign at BabyLM Scale"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "A close reading of a BabyLM 2026 paper showing that vector standardization, the standard fix for anisotropy and rogue dimensions, improves lexical similarity in models trained on hundreds of billions of tokens but hurts models trained on 10M to 100M words, and that neither anisotropy nor rogue dimensions statistically explains the reversal."
tags: ["paper-reading", "interpretability", "representation-manifolds", "representational-geometry", "anisotropy", "rogue-dimensions", "standardization", "babylm", "lexical-similarity", "mediation-analysis", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "What Helped with Huge Data Hurt with Small Data: Standardization, Representational Geometry, and Data Scale"
  authors: "Catherine Finegan-Dollak"
  venue: "BabyLM Workshop at EMNLP 2026 (2026.babylm-main.31)"
  url: "https://aclanthology.org/2026.babylm-main.31/"
---

> [!tldr]
> - **Claim.** Vector standardization (subtract the mean embedding, divide each dimension by its standard deviation) improves word-similarity scores for language models trained on hundreds of billions of tokens, but makes them worse for models trained on cognitively plausible data: 10M or 100M words, the BabyLM budgets.
> - **Evidence.** Across 18 fully trained models, standardization changes SimLex-999 Spearman correlation by a mean of -0.0158 for the 14 small-data models and +0.0369 for the 4 huge-data models. Inside single training runs (Pythia and Gemstone checkpoints), the sign flips from negative early to positive late in all four models.
> - **Most surprising.** Both suspected mechanisms, rogue dimensions and anisotropy, do grow with data scale and do correlate with the standardization benefit. Yet mediation analysis finds that neither carries the effect of data scale on that benefit, except in one model per mechanism.
> - **Where it stops.** One benchmark, English only, small models, and a "small-data" checkpoint group that reaches up to 10B tokens, which is 100 times the BabyLM strict budget. The headline is a well-documented reversal plus a well-documented null, not a mechanism.

## The problem: a fix that only works at one end of the scale

Most of what we know about representation geometry, such as embeddings crowding into a narrow cone or one huge dimension dominating every dot product, was learned from models trained on hundreds of billions of tokens.

Meanwhile, a growing community trains models on the amount of language a child hears. The BabyLM challenge fixes two budgets: **strict**, 100M space-separated words (roughly what a 12-year-old has heard), and **strict-small**, 10M words (roughly ages 2 to 5). The paper calls these cognitively plausible, or CP, data scales. Its question is blunt: do small-data models just have *less* of the big-model geometry, or do they have a *different* geometry?

The probe it uses is a well-known post-processing trick. Timkey and van Schijndel (2021) showed that a handful of "rogue dimensions" make cosine similarity in large transformers almost meaningless, and that **standardizing** the vectors fixes much of it. If small-data models differ only in degree, standardization should help them a little, or do nothing. Instead it hurts them.

![Figure 3 from Finegan-Dollak (2026): SimLex-999 Spearman correlation per model, without standardization (blue) and with it (orange), grouped into 10M-word, 100M-word, and huge-data models](/imgs/blogs/what-helped-with-huge-data-hurt-with-small-data-standardization-representational-fig3.webp)

In the 10M and 100M groups the orange (standardized) bar is usually shorter; in the huge group on the right, orange wins every time. That sign flip is the whole paper in one picture.

## Contributions

Three claims: (1) standardization helps huge-data models and hurts CP-data models, both across models and within single training runs; (2) rogue dimensionality and anisotropy grow with data scale; (3) mediation analysis does not support either as the path from data scale to the standardization effect, outside one model per mechanism. The author frames that null as a finding, since it rules out the two explanations the prior literature suggests most directly.

## Background: three geometric quantities

### Lexical similarity as a window into geometry

**The problem.** We want a cheap test of whether a model's vector space puts similar words near each other. **The analogy:** ask the model to rate word pairs the way a human would, then check whether its ratings agree with people's.

**The mechanism.** SimLex-999 contains 999 word pairs, each with a human similarity rating. For each word, the paper runs 10 Wikipedia sentences containing it through the model, mean-pools the subword vectors of the word in each sentence, and averages across the 10 contexts. That yields one vector per word per layer. The model's similarity for a pair is the cosine of the two vectors, and the score is Spearman's rank correlation $\rho$ between model similarities and human ratings, computed separately for every layer.

Context matters: contextual vectors beat isolated words (mean $\rho$ of 0.231 versus -0.005). Human inter-annotator agreement, about 0.67, sets the ceiling.

**When it fails.** Spearman only sees ranks. Shifting every cosine equally changes nothing; shifting some more than others, for reasons unrelated to meaning, scrambles the ranking. That is what rogue dimensions do.

### Anisotropy: how narrow is the cone?

**The problem.** In an isotropic space, word vectors point in all directions, so two random words have a cosine near zero. Ethayarajh (2019) found that contextual embeddings in BERT, ELMo, and GPT-2 instead sit in a narrow cone, so even unrelated words look similar.

**The math.** The paper follows Ethayarajh's measure. Sample random token pairs $(u, v)$ from the model's representations at a layer and average their cosine:

$$
\text{aniso}_\ell = \mathbb{E}_{(u,v) \sim \text{random pairs}} \left[ \frac{u^\top v}{\lVert u \rVert \, \lVert v \rVert} \right]
$$

Here $\ell$ is the layer, and $u, v \in \mathbb{R}^d$ are hidden states of two randomly chosen tokens from Wikipedia sentences. The paper samples 500k pairs per layer. A score near 1 means every vector points the same way; near 0 means isotropic.

**When it fails.** One number cannot tell "shifted off the origin" from "elongated along one axis", which call for different fixes.

![A geometric sketch: on the left, word vectors from a huge-data model crowd into a narrow cone offset along a rogue dimension; on the right, the same vectors after standardization are re-centered and spread in all directions](/imgs/blogs/what-helped-with-huge-data-hurt-with-small-data-standardization-representational-1.webp)

That is the mental model behind standardization: subtract the shared offset, rescale the dominant axis. A model whose vectors are already spread has little to remove, the first hint that the fix might not transfer.

### Rogue dimensions: who is doing the voting?

**The problem.** Timkey and van Schijndel noticed that anisotropy is often caused by just 1 to 5 dimensions. In their measurements, the top three dimensions contributed up to 98% of the cosine similarity between random word pairs. If a few coordinates carry almost the entire dot product, cosine similarity mostly measures how large those coordinates happen to be.

**The analogy.** Imagine a committee of 512 judges scoring how similar two words are, where three judges shout and the rest whisper. The final score is really the shouters' opinion.

**The math.** Cosine similarity decomposes into a sum of per-dimension contributions:

$$
\cos(u, v) = \sum_{i=1}^{d} C_i(u, v), \qquad C_i(u, v) = \frac{u_i \, v_i}{\lVert u \rVert \, \lVert v \rVert}
$$

$C_i$ is how much dimension $i$ contributes for that pair. Averaging $C_i$ over many random pairs ranks the dimensions by how much they drive similarity. Let $\cos_{-k}(u,v)$ be the cosine recomputed with the top $k$ dimensions removed. Rogue dimensionality is then the squared Pearson correlation between the full and the reduced cosines across pairs:

$$
R^2_k = \operatorname{corr}\big( \cos(u,v), \; \cos_{-k}(u,v) \big)^2
$$

If removing the top $k$ dimensions barely changes the similarity ranking, $R^2_k$ is close to 1, meaning those dimensions were not rogue. If removing them destroys the ranking, $R^2_k$ falls toward 0. **Lower $R^2_k$ means more rogue.** The paper reports $k \in \{1, 3, 5\}$.

![Worked example of rogue dimensions: per-dimension cosine contributions for one token pair, where dimension 3 carries 0.78 of a 0.90 cosine, and below it the paper's mean R-squared by data scale for k equal to 1, 3 and 5](/imgs/blogs/what-helped-with-huge-data-hurt-with-small-data-standardization-representational-2.webp)

The top row of that figure is a toy I made up: six dimensions, one pair, and dimension 3 contributing 0.78 of a 0.90 cosine. The bottom grid is real, from the paper's Table 6. At 10M words, mean $R^2$ is 0.999, 0.996 and 0.994 for $k$ of 1, 3 and 5: essentially no rogue dimensions at all. At 100M words it drops to 0.802, 0.738 and 0.717. In huge-data models it is 0.551, 0.390 and 0.374. So rogue dimensionality is a strong, monotone function of data scale.

![Figure 6 from Finegan-Dollak (2026): stacked histograms of R-squared across all layers of all fully trained models at k equal to 1, 3 and 5, colored by data scale (10M, 100M, huge)](/imgs/blogs/what-helped-with-huge-data-hurt-with-small-data-standardization-representational-fig6.webp)

Every layer of every 10M-word model piles up at $R^2 \approx 1$, while 100M and huge models spread widely. From this figure alone you would bet on rogue dimensions as the explanation.

## The intervention: standardization

**The problem it was built for.** If a few dimensions dominate cosine similarity with magnitudes unrelated to meaning, cosine similarity is noisy. We want every dimension to get a roughly equal vote.

**The math.** For an embedding $x \in \mathbb{R}^d$, with $\mu \in \mathbb{R}^d$ the mean embedding and $\sigma \in \mathbb{R}^d$ the per-dimension standard deviation over a sample of embeddings, standardization is the elementwise operation:

$$
z = \frac{x - \mu}{\sigma}, \qquad z_i = \frac{x_i - \mu_i}{\sigma_i}
$$

Subtracting $\mu$ removes the shared offset that makes every vector point the same way. Dividing by $\sigma_i$ shrinks high-variance dimensions and inflates low-variance ones until every coordinate has unit variance. Cosine similarity is then computed on $z$ instead of $x$.

The paper's outcome variable is the change in task score caused by this one step, computed per layer:

$$
\Delta\rho = \rho_{\text{standardized}} - \rho_{\text{plain}}
$$

A positive $\Delta\rho$ means standardization helped; negative means it hurt.

**A worked micro-example.** Here is a three-word toy I constructed to show the mechanism (author-computed, not from the paper). Each word has three coordinates, and coordinate 1 is a rogue dimension whose size tracks something like word frequency rather than meaning.

| Word | $x_1$ (rogue) | $x_2$ | $x_3$ |
| --- | --- | --- | --- |
| cat | 9 | 2 | 0 |
| dog | 3 | 2 | 0.3 |
| car | 9 | -1 | 1 |

On the raw vectors, cos(cat, dog) is 0.929 and cos(cat, car) is 0.941, so the model says a car is more like a cat than a dog is. That happens because cat and car share a big value on the rogue axis. The column means are (7, 1, 0.43) and the standard deviations are (2.83, 1.41, 0.42). After standardization, cos(cat, dog) becomes -0.07 and cos(cat, car) becomes -0.63. The ranking flips to the sensible order, which is exactly what Spearman rewards.

**When it fails.** On a space with no rogue axis there is no offset to remove, and dividing by $\sigma_i$ inflates low-variance dimensions. If those are mostly noise, standardization amplifies noise. That is my hypothesis, not the paper's.

## RQ1: does standardization behave differently at small scale?

The paper attacks the first research question twice, with two designs whose weaknesses are mirror images.

### Across models

The 14 CP-data models are a custom 35M-parameter BaselineLM (trained twice on 10M words, once on a Localized Narratives plus WIT mix and once on a Pile subset), plus BabyLM baselines: BabyLlama, OPT-125M and GPT-2 at both budgets, and three GPT-BERT variants (causal-focus, masked-focus, mixed) at both budgets. The 4 huge-data models are Pythia-14M, Pythia-70M, Gemstone-256x23 and Gemstone-512x11, fully trained on 300B to 350B tokens.

| Group | Models | Training data | Mean $\Delta\rho$ (over layers) | $p$ (two-tailed t-test vs 0) |
| --- | --- | --- | --- | --- |
| CP-data | 14 | 10M or 100M words | -0.0158 | below 0.001 |
| Huge-data | 4 | 300B to 350B tokens | +0.0369 | 0.015 |

The huge-data effect is twice the magnitude and survives a test with only four models. But these are different architectures, tokenizers and objectives, so the second design holds them fixed.

### Within models: watching the sign flip during training

Pythia and Gemstone release checkpoints throughout training, so one network can be measured at many data scales while architecture, tokenizer and objective stay fixed. The paper computes $\Delta\rho$ for every layer of every checkpoint, then groups checkpoints that have seen fewer than 10B tokens as "CP-data" and those beyond 100B as "huge-data", dropping the middle.

![A log-scale number line of training data from 10M words to 350B tokens, marking the BabyLM budgets, the first Gemstone checkpoint at 2B tokens, the 10B and 100B group cutoffs with an excluded gap between them, and the Pythia and Gemstone final checkpoints](/imgs/blogs/what-helped-with-huge-data-hurt-with-small-data-standardization-representational-3.webp)

Keep that number line in mind: the "CP" checkpoint group stretches up to 10B tokens, and Gemstone's first checkpoint is already at 2B, 20 times the BabyLM strict budget.

![Figure 4 from Finegan-Dollak (2026): average delta rho for Pythia-70M against tokens seen on a log scale, with a shaded band and a dashed zero line](/imgs/blogs/what-helped-with-huge-data-hurt-with-small-data-standardization-representational-fig4.webp)

For Pythia-70M, $\Delta\rho$ sits below zero early, wobbles above zero briefly, then crosses for good in the single-digit billions and climbs to about +0.05 (my reading of the plot). The other three models show the same shape.

![Figure 5 from Finegan-Dollak (2026): average delta Spearman correlation across checkpoints for Pythia-14M, Gemstone-256x23 and Gemstone-512x11](/imgs/blogs/what-helped-with-huge-data-hurt-with-small-data-standardization-representational-fig5.webp)

The grouped averages, from the paper's Table 2:

| Model | Mean $\Delta\rho$, under 10B tokens | Mean $\Delta\rho$, over 100B tokens |
| --- | --- | --- |
| Gemstone-256x23 | -0.0059 | +0.0232 |
| Gemstone-512x11 | -0.0002 | +0.0421 |
| Pythia-14M | -0.0112 | +0.0219 |
| Pythia-70M | -0.0148 | +0.0477 |

All four are negative early and positive late. A paired two-tailed t-test across the four models gives $t = 5.598$, $p = 0.011$. As a sanity check I recomputed it from the rounded table values: the paired differences have mean 0.0418 and the t statistic comes out at 5.61 (author-computed), matching the paper within rounding. A mixed linear model on all layers of all checkpoints, with model as a random effect, agrees (coefficient 0.042, $p \lt 0.001$).

Gemstone-512x11's early average is barely negative (-0.0002), so the harmful half of the within-model reversal is carried mostly by the Pythia runs, which start from far fewer tokens.

## RQ2 and RQ3: do rogue dimensions or anisotropy explain it?

The natural explanation: standardization fixes rogue dimensions and anisotropy, small-data models have little of either, so the harm is collateral damage. Testing it requires showing that data scale changes $\Delta\rho$ *by way of* the geometry, which is what mediation analysis does.

### Mediation analysis in one picture

**The problem.** We know data scale $X$ predicts the standardization benefit $Y$. We want to know whether a third variable $M$ (rogue dimensionality or anisotropy) sits on the causal path between them.

**The analogy.** Does exercise lower blood pressure *through* weight loss? Check how much of its effect disappears once you account for weight.

**The math.** Mediation (Baron and Kenny, 1986) fits two linear regressions:

$$
M = i_M + a X + \varepsilon_M, \qquad Y = i_Y + c' X + b M + \varepsilon_Y
$$

Here $X$ is the log of tokens seen, $M$ is the mediator (anisotropy or $R^2_k$), and $Y$ is $\Delta\rho$. Path $a$ is how strongly data scale moves the geometry. Path $b$ is how strongly geometry moves the benefit while holding data scale fixed. The direct effect $c'$ is what remains of data scale's effect after accounting for $M$. The indirect effect is $a \times b$, and the total effect is:

$$
c = c' + a \, b
$$

If the indirect effect is not significant, or is negative, the mediator does not explain the relationship. The paper uses the Pingouin implementation, which bootstraps a confidence interval for the indirect effect, and averages over layers.

![Mediation diagram for the across-model anisotropy analysis: log tokens seen points to anisotropy with a equal to 0.0596, anisotropy points to delta rho with marginal b of 0.1713, and the direct path carries 0.0098, with total 0.0132 and a non-significant indirect effect of 0.0034](/imgs/blogs/what-helped-with-huge-data-hurt-with-small-data-standardization-representational-4.webp)

### Rogue dimensions: correlated, but not a mediator

Across all models and layers, Spearman correlation between $R^2_k$ and $\Delta\rho$ is negative and highly significant: -0.293, -0.294 and -0.307 for $k$ of 1, 3 and 5. Lower $R^2$ (more rogue) goes with bigger standardization gains, exactly as the original standardization paper would predict. With a mixed model controlling for model identity, the effect holds at $k = 3$ and $k = 5$ but not at $k = 1$ ($p = 0.378$).

Then the decisive test fails. Across models, the indirect effect through rogue dimensionality has $p$ values of 0.812, 0.972 and 0.992 for the three values of $k$. Within models, the appendix runs 12 mediation analyses (4 models times 3 values of $k$). Most indirect effects are not significant. Of the significant ones, all but one are *negative*, meaning the path through rogue dimensions works against the total effect. The lone positive case is Pythia-14M at $k = 1$, where the indirect effect is 0.0034 of a 0.0114 total (29.7% mediated, $p = 0.04$). The paper calls it an outlier.

### Anisotropy: same story, one exception

Anisotropy also correlates positively with $\Delta\rho$ across models and layers (Spearman 0.296, $p \lt 0.0001$; mixed-model coefficient 0.084, $p \lt 0.001$). Across models, the mediation decomposes as follows:

| Path | Coefficient | $p$ |
| --- | --- | --- |
| log tokens to anisotropy ($a$) | 0.0596 | below 0.0001 |
| anisotropy to $\Delta\rho$ | 0.1713 | 0.0001 |
| Total ($c$) | 0.0132 | below 0.0001 |
| Direct ($c'$) | 0.0098 | 0.0107 |
| Indirect | 0.0034 | 0.3240 |

The indirect effect is a quarter of the total and not significant. Within models, the picture splits:

- **Pythia-70M:** indirect 0.0068 of a 0.0200 total, $p \lt 0.0001$. By my arithmetic that is 34% mediated (author-computed). This is the one positive result for anisotropy.
- **Pythia-14M:** indirect 0.0021, $p = 0.052$. Just misses.
- **Gemstone-256x23:** data scale does *not* significantly increase anisotropy ($a = -0.0133$, $p = 0.14$); indirect not significant.
- **Gemstone-512x11:** anisotropy *decreases* with training ($a = -0.0782$), and the indirect effect is slightly negative (-0.0012, $p = 0.016$).

The Gemstone rows quietly contradict the abstract's statement that anisotropy correlates with data scale. That correlation holds across the model zoo and inside Pythia, but inside Gemstone it is absent or reversed. The paper flags Gemstone-512 as "anomalous" in a footnote; I would put it more strongly. Within the family where architecture is held fixed, anisotropy is not a reliable function of scale.

### A suppressor, not a mediator

The discussion adds a third candidate: perhaps standardization helps whatever model is already good at the task. Baseline (unstandardized) $\rho$ rises with data ($a = 0.049$) and on its own correlates with $\Delta\rho$ (coefficient 0.073). But holding data scale fixed, the relationship reverses ($b = -0.089$), giving a significant *negative* indirect effect of -0.0044. Among models with similar data budgets, the better baseline model gains *less* from standardization. The author checked that this is not collinearity (correlation 0.67 between predictors, VIF 1.84).

This intriguing result gets one paragraph: data scale moves $\Delta\rho$ through something other than baseline quality, cone width, or rogue dimensions.

## Results at a glance

| Question | Across 18 models | Within 4 checkpoint runs |
| --- | --- | --- |
| Does standardization flip sign with scale? | Yes: -0.0158 (CP) vs +0.0369 (huge) | Yes, all 4 models; $t = 5.598$ |
| Does rogue dimensionality grow with scale? | Yes: mean $R^2_1$ from 0.999 to 0.551 | Not tabulated separately |
| Does anisotropy grow with scale? | Yes ($a = 0.0596$) | Pythia yes; Gemstone no or reversed |
| Rogue dims mediate? | No ($p \geq 0.81$) | 1 positive of 12 (Pythia-14M, $k=1$) |
| Anisotropy mediates? | No ($p = 0.32$) | 1 positive of 4 (Pythia-70M) |

**What is load-bearing and might not transfer.** Every model is small (14M to 163M parameters), evaluated on one English benchmark with averaged layers, and the huge side is just two families. Holding parameter count near BabyLM scale suits the question, but says nothing about a 7B model trained on 100M words.

## Critique

**What is strong.** The two designs have mirror-image confounds, and the reversal appears in both. The null mediation results are reported plainly, and mixed models handle the non-independence of layers.

**Issues I would flag.**

1. **The "CP" checkpoint group is not CP.** 10B tokens is roughly 100 times the BabyLM strict budget. The within-model result really shows "hurts early in training, helps late", which is not the same as "hurts at a child's data budget". Words and tokens are also mixed.
2. **A reporting inconsistency in Table 4.** The mediation figure caption says the indirect effect equals $a \times b$. Multiplying the reported $a$ (0.0596) by the reported anisotropy-to-$\Delta\rho$ coefficient (0.1713) gives about 0.0102 (author-computed), three times the reported indirect effect of 0.0034. The likely explanation is that Pingouin's table reports the *marginal* regression of $Y$ on $M$ in that row, while the indirect effect uses $b$ estimated with $X$ in the model. If so, the implied partial $b$ is about 0.057 (author-computed). The text should say which $b$ it is reporting, because readers will multiply.
3. **A null mediation is weak evidence of absence.** Across models there are 18 data points once layers are averaged, and log data scale takes essentially three values (10M words, 100M words, around 300B tokens). Bootstrapped indirect effects with that design have little power. "We could not detect mediation" is honest; "neither mechanism explains the reversal" is a stronger sentence than the data can carry.
4. **Layer averaging hides structure.** Every mediation is averaged over layers, yet rogue dimensions and anisotropy are known to vary sharply by depth. A mechanism that operates in the middle layers could wash out in the average.
5. **Underspecified statistics, one benchmark.** The paper defers to Timkey and van Schijndel for how $\mu$ and $\sigma$ are estimated, which matters if the harm comes from inflating low-variance dimensions. And SimLex-999 alone is a narrow window, as the limitations section admits.

**The missing ablation.** Split standardization into its two parts. Run mean-centering alone and per-dimension scaling alone. If centering is neutral for CP models and scaling is what hurts, the story points toward noise amplification in low-variance dimensions, a spectral property that neither anisotropy nor $R^2_k$ measures. That experiment is cheap and would shrink the hypothesis space far more than another mediation test.

**What would change my mind.** If the centering-only and scaling-only ablation showed both halves hurting CP models equally, or if a layer-resolved mediation found rogue dimensionality significantly and positively mediating in the layers where $\Delta\rho$ changes most, I would drop my noise-amplification hypothesis and accept that the paper's null was a power problem rather than a real absence.

## How this fits the geometry thread

This paper is a counterweight to reading geometric statistics as if they had one meaning. In [diagnosing generalization failures from representational geometry markers](/blog/paper-reading/ai-interpretability/diagnosing-generalization-failures-from-representational-geometry-markers), manifold measures predict transfer, but only for one kind of shift; the [global divergence, local convergence study](/blog/paper-reading/ai-interpretability/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor) finds global summaries disagreeing while local structure agrees. Here, two textbook statistics track data scale beautifully and still fail to explain a behavior that tracks data scale. Anyone running [linear-representation analyses](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis) or cosine probes on small models should test the preprocessing step itself, because its sign can flip.

## References

- Catherine Finegan-Dollak. 2026. *What Helped with Huge Data Hurt with Small Data: Standardization, Representational Geometry, and Data Scale.* BabyLM Workshop at EMNLP 2026. [ACL Anthology](https://aclanthology.org/2026.babylm-main.31/), [PDF](https://aclanthology.org/2026.babylm-main.31.pdf).
- Code and data: [github.com/finegan-dollak/data-scale-standardization](https://github.com/finegan-dollak/data-scale-standardization).
- William Timkey and Marten van Schijndel. 2021. *All Bark and No Bite: Rogue Dimensions in Transformer Language Models Obscure Representational Quality.* EMNLP 2021.
- Kawin Ethayarajh. 2019. *How Contextual are Contextualized Word Representations?* EMNLP-IJCNLP 2019.
- Felix Hill, Roi Reichart and Anna Korhonen. 2015. *SimLex-999: Evaluating Semantic Models With (Genuine) Similarity Estimation.* Computational Linguistics 41(4).
- Related on this site: [Diagnosing generalization failures from representational geometry markers](/blog/paper-reading/ai-interpretability/diagnosing-generalization-failures-from-representational-geometry-markers), [Global divergence, local convergence in SSMs and transformers](/blog/paper-reading/ai-interpretability/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor), [The linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis).
