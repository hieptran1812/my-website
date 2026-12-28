---
title: "The Geometry of Low-Resource Language Representations: Data Scarcity Leaves a Measurable Shape"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "How cosine similarity and IsoScore reveal that LLMs squeeze low-resource languages into narrow, low-dimensional corners of their final layer, and whether penalising that collapse during continued pretraining actually helps ten African languages."
tags: ["paper-reading", "representation-geometry", "anisotropy", "isoscore", "low-resource-languages", "multilingual", "continued-pretraining", "regularisation", "interpretability", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "The Geometry of Low-Resource Language Representations"
  authors: "Francois Meyer, Jan Buys"
  venue: "EMNLP 2026 (main)"
  url: "https://aclanthology.org/2026.emnlp-main.2097/"
---

> [!tldr]
> - **Claim.** Across 30 languages and 9 open LLMs (Llama 3, Qwen 3, Gemma 3, 1B to 12B), the less web text a language has, the more its token representations collapse. In the final layer this holds for every model and both metrics: higher pairwise cosine similarity and lower isotropy (IsoScore) go with less data.
> - **Why it matters.** It turns "models are worse at Yoruba" into a measurable internal property, and that property suggests an intervention: add a loss term during continued pretraining (CPT) that pushes final-layer representations apart.
> - **The surprise.** Both regularisers move the geometry exactly as designed, and almost independently of each other. Yet only the cosine one (CosReg) buys anything downstream, and only for models of 4B parameters and up. Pushing tokens apart locally helps more than spreading variance globally.
> - **Where it falls short.** The gains are tiny: CosReg beats vanilla CPT by 0.1 to 0.4 points on average for most larger models, with no seeds or error bars, and one 4B model goes the other way. The geometry finding is solid; the claim that fixing the geometry fixes the language is still mostly a hypothesis.

## The question: what does "under-resourced" look like inside the model?

LLMs do worse on Wolof than on English, and the usual explanation is less training data. That suggests only one fix, more data, which for many languages does not exist.

Francois Meyer and Jan Buys ask a sharper question. If a language is starved of data, does that starvation leave a fingerprint in the *shape* of the model's hidden representations? Their hypothesis is that low-resource language spaces are **geometrically degenerate**: the model does not use its full representational capacity for them.

The paper is built as **actionable interpretability**. First measure, then act on the measurement. Part one is a geometric survey of 30 languages. Part two takes the clearest finding and turns it into a training-time regulariser for CPT on 10 African languages.

Related reading: [Global Divergence, Local Convergence](/blog/paper-reading/ai-interpretability/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor) uses the same metrics to compare Mamba and transformers, and [On Linear Representations and Pretraining Data Frequency](/blog/paper-reading/ai-interpretability/on-linear-representations-and-pretraining-data-frequency-in-language-models) asks whether data volume shapes geometry for individual facts.

![Figure 1 from Meyer and Buys (2026): final-layer cosine similarity (top) and IsoScore (bottom) for Llama 3.1 8B, one dot per language, plotted against MADLAD corpus size. Lower-resource languages sit higher on cosine and lower on IsoScore.](/imgs/blogs/the-geometry-of-low-resource-language-representations-fig1.webp)

Figure 1 is the whole thesis in two panels. The x-axis is the number of characters each language has in MADLAD-400, a web corpus, spanning about six orders of magnitude. The top panel slopes down from Wolof, Lingala and Oromo near 0.45 cosine to English near 0.15. The bottom panel slopes up. Amharic is a visible outlier.

## The setup: 30 languages, 5 tiers, 9 models

The pretraining mixtures of Llama, Qwen and Gemma are not public, so the authors use MADLAD-400 corpus size as a proxy for how resourced a language is, and say so.

Languages fall into five tiers by MADLAD characters:

| Tier | MADLAD size | Languages |
| --- | --- | --- |
| Very high | over 200B chars | English, Spanish, French, Italian, Dutch |
| High | over 5B | Estonian, Turkish, Swedish, Finnish, Danish, Norwegian, Lithuanian, Latvian |
| Medium | 500M to 5B | Afrikaans, Kiswahili, Kinyarwanda, Hausa, Amharic |
| Low | 100M to 500M | isiXhosa, chiShona, isiZulu, Igbo, Yoruba, Sesotho |
| Very low | under 100M | Oromo, Luganda, Ewe, Twi, Lingala, Wolof |

For each language they feed FLORES sentences through each model and collect the hidden vector of every token at every layer. Then two metrics are computed per layer. The models are Llama 3.2 (1B, 3B), Llama 3.1 8B, Gemma 3 (1B, 4B, 12B) and Qwen 3 (1.7B, 4B, 8B), all base checkpoints.

## Technique 1: average pairwise cosine similarity

**The problem.** We want one number for whether a language's token vectors point in many directions or huddle in one. If every Twi token looks alike to the model, the next layer has little to work with.

**The analogy.** Flashlights mounted at one point: in a healthy language the beams fan out; in a degenerate one they all hit the same corner.

**The mechanism.** Sample random pairs of tokens from that language's FLORES sentences, take their hidden vectors at layer $l$, compute the cosine of the angle between each pair, and average.

$$\text{CosSim}(l) = \frac{1}{N} \sum_{(i,j)} \frac{h_i \cdot h_j}{\lVert h_i \rVert \, \lVert h_j \rVert}$$

Here $h_i \in \mathbb{R}^d$ is the hidden state of token $i$ at layer $l$, $d$ is the model width, the sum runs over $N$ randomly sampled token pairs, and $\lVert \cdot \rVert$ is the Euclidean norm. The paper uses $N = 1000$ pairs per layer. In LLMs the value usually lands between 0 and 1. Near 0 means directions are spread; near 1 means everything sits inside a narrow cone.

**A tiny example.** Take four 2D unit vectors at angles 10, 60, 110 and 160 degrees. The six pairwise cosines average to about 0.12. Now squeeze them into 35, 45, 55 and 65 degrees: the average jumps to about 0.95 (both author-computed). Same count, same dimension, same lengths. Only the angles changed.

![Spread vs collapsed: four unit vectors fanned across 150 degrees give a mean pairwise cosine of 0.12, while four vectors packed into a 30-degree cone give 0.95.](/imgs/blogs/the-geometry-of-low-resource-language-representations-1.webp)

**When it fails.** Cosine is measured from the origin, so it is sensitive to the mean of the cloud. Shift a perfectly round cloud far away from zero and every vector points roughly the same way, so cosine goes up even though nothing about the cloud's internal structure changed. This is the reason the paper does not rely on cosine alone.

## Technique 2: IsoScore, how many dimensions actually get used

**The problem.** A 4,096-dimensional model can still put almost all of a language's variance along a handful of axes: varied directions, but within a thin slab. We want a metric for this global under-use that ignores where the cloud is centred.

**The analogy.** A warehouse with 4,096 aisles: isotropy asks whether stock is spread over all aisles or piled into a few, not where the warehouse is.

**The mechanism.** IsoScore, from Rudman et al. (2022), works on the variance spectrum. Take a point cloud $X$ of token vectors, rotate it to its principal axes, and read off the variance along each axis. If every axis carries the same variance, the space is isotropic. The more lopsided the spectrum, the larger the **isotropy defect** $\delta(X) \in [0,1]$.

The paper defers the definition of $\delta$ to Rudman et al.; in their formulation, with $\hat{\sigma}$ the vector of principal-axis variances rescaled to have norm $\sqrt{d}$ and $\mathbf{1}$ the all-ones vector,

$$\delta(X) = \frac{\lVert \hat{\sigma} - \mathbf{1} \rVert}{\sqrt{2\,(d - \sqrt{d})}}$$

The paper's Equation 2 then maps the defect to a score:

$$\text{IsoScore}(l) = \frac{\left(d - \delta(X)^2\,(d - \sqrt{d})\right)^2 - d}{d\,(d-1)}$$

A perfectly even spectrum has $\delta = 0$ and scores 1. A spectrum with all variance on one axis has $\delta = 1$ and scores 0. The authors compute it on $N = 5000$ sampled token vectors per layer.

**A tiny example.** All numbers below are author-computed for an 8-dimensional cloud with different variance spectra.

| Variance per axis (d = 8) | Defect $\delta$ | IsoScore |
| --- | --- | --- |
| all eight equal to 1 | 0.00 | 1.00 |
| four axes at 1, four at 0 | 0.67 | 0.43 |
| halving each axis: 4, 2, 1, 0.5, ... | 0.78 | 0.28 |
| one axis at 50, seven at 1 | 0.96 | 0.04 |

The second row is worth remembering. When $k$ of $d$ axes share variance equally and the rest are empty, IsoScore equals $(k-1)/(d-1)$; here that is ${3/7 = 0.43}$. So IsoScore reads roughly as "fraction of dimensions in use".

That makes Figure 1's bottom panel striking. Llama 3.1 8B has width 4,096. Reading the plot, English sits near 0.02 and the lowest languages fall below 0.005. Plugging into $(k-1)/(d-1)$ gives about 80 equally used directions for English and about 20 or fewer for the most starved languages (author-computed, a rough reading of the plot, and only an analogy since real spectra are not step functions). For how effective dimension evolves with depth more generally, see [Emergence of a High-Dimensional Abstraction Phase](/blog/paper-reading/ai-interpretability/emergence-of-a-high-dimensional-abstraction-phase-in-language-transformers).

**When it fails.** IsoScore needs a covariance estimate, and a covariance from too few samples underestimates isotropy. That matters in part two, where it has to be computed on a training batch.

![Cosine and isotropy measure different things: a round cloud shifted far from the origin scores high cosine (0.98) yet near-perfect IsoScore (0.997), while a thin ellipse centred on the origin scores low cosine (0.05) yet IsoScore of only 0.02.](/imgs/blogs/the-geometry-of-low-resource-language-representations-2.webp)

This is why the paper uses both metrics: cosine is local, IsoScore is global, and they can disagree completely.

## Finding 1: the gap is a gradient, not a binary

With the metrics in hand, the analysis is straightforward. Compute both metrics at every layer for every language and model, then average within each resource tier.

![Figure 2 from Meyer and Buys (2026): average pairwise cosine similarity across layers for all nine models, one curve per resource tier. Lower-resource tiers sit above higher-resource tiers in most layers, and Gemma shows a distinctive sharp drop at the final layer.](/imgs/blogs/the-geometry-of-low-resource-language-representations-fig2.webp)

For Llama and Qwen the five tier curves are stacked in order for most of the depth, very low on top. So the effect is a smooth dose response, not "English versus everything else", which the authors quantify with a rank correlation.

**Spearman correlation per layer.** For each layer, rank the 30 languages by MADLAD size and by the metric, and compute Spearman's $\rho$:

$$\rho = 1 - \frac{6 \sum_{k=1}^{n} r_k^2}{n\,(n^2 - 1)}$$

where $n = 30$ languages and $r_k$ is the difference between language $k$'s rank on data size and its rank on the metric. A $\rho$ of ${-1}$ means the more data a language has, the lower its cosine, perfectly monotonically. For IsoScore the expected sign is positive.

![Table 1 from Meyer and Buys (2026): Spearman correlation between MADLAD size and each metric at five evenly spaced depths, from input embeddings (0%) to final layer (100%). The final-layer column is negative for cosine and positive for IsoScore in every model.](/imgs/blogs/the-geometry-of-low-resource-language-representations-fig3.webp)

Read Table 1 column by column:

- **Input embeddings (0%).** Moderately negative for cosine (around ${-0.5}$) and mixed for IsoScore. The token-embedding table already treats rare-language subwords differently.
- **Middle layers.** For Llama and Qwen, cosine correlations are very strong, ${-0.73}$ to ${-0.93}$. IsoScore is inconsistent, sometimes negative.
- **Final layer (100%).** The only column where both metrics have the expected sign in all nine models. Cosine runs from ${-0.25}$ (Gemma 3 12B) to ${-0.95}$ (Llama 3.1 8B); IsoScore from 0.25 to 0.88.

That last column is the headline: the layer that produces the next-token distribution is where low-resource languages are most consistently squeezed. Godey et al. (2024) showed small LMs' last layers collapse onto a low-dimensional subspace; here the same collapse appears, graded by language rather than model size.

One oddity the paper does not discuss: Gemma's 25% column for cosine is *positive* (0.58, 0.80, 0.38). In early Gemma layers, richer languages are more collapsed, not less. Combined with Gemma's dramatic last-layer drop in Figure 2, it suggests Gemma's geometry is shaped by something the resource story does not capture.

## Finding 2: model family and script both matter

**Family.** The gap shrinks as multilingual coverage grows. Correlations in the final layer are strongest in Llama, weaker in Qwen and weakest in Gemma, which matches prior reports that Gemma 3 is the most multilingual of the three. But even in Gemma, where the tier curves are hard to tell apart by eye, the final-layer correlation keeps its sign. Better data mixing narrows the gap without removing it.

The authors offer untested hypotheses for Gemma's distinct profile: pre- and post-sublayer normalisation, a larger vocabulary, distillation, multimodal pretraining.

**Script.** Amharic is the consistent outlier. It is written in Ge'ez script, every other language in the set uses Latin script, and Amharic shares no subword tokens with any of them. Its representations start from an isolated region of the embedding table and stay distinct through the network. The authors report that the main correlation survives when they restrict to Latin-script languages only, which controls for this.

[Layer by Layer](/blog/paper-reading/ai-interpretability/layer-by-layer-uncovering-hidden-representations-in-language-models) makes the general case that intermediate layers often carry richer structure than the last one, consistent with the squeeze biting hardest at the end.

## Technique 3: CosReg, penalising the cone during CPT

Now the actionable half. **Continued pretraining** takes a pretrained base model and keeps training it with the ordinary next-token loss on a corpus in one target language. It is the standard way to build decent models for low-resource languages when training from scratch is too expensive.

**The problem.** CPT updates every parameter, so it could undo inherited geometric damage, but the plain next-token loss does not target it.

**The mechanism.** At the final layer, take all $M$ token representations in the mini-batch and add their mean pairwise cosine to the loss:

$$\mathcal{L}_{\text{CosReg}} = \mathcal{L}_{\text{NLL}} + \lambda \cdot \frac{1}{M^2} \sum_{i=1}^{M} \sum_{j \neq i} \frac{h_i \cdot h_j}{\lVert h_i \rVert \, \lVert h_j \rVert}$$

$\mathcal{L}_{\text{NLL}}$ is the standard next-token negative log-likelihood, $h_1, \dots, h_M$ are final-layer token vectors in the batch, and $\lambda$ sets the strength. The method comes from Gao et al. (2019). The authors tuned $\lambda \in \{-10, -1, 0.1, 1, 10\}$ and picked $\lambda = 1$; negative values (encouraging collapse) did not help.

A small detail: the sum skips $j = i$ but divides by $M^2$ rather than $M(M-1)$. For a training batch of thousands of tokens the difference is negligible, it only rescales $\lambda$.

**A tiny example.** Take the four collapsed vectors from Technique 1. Their 12 off-diagonal cosines sum to 11.38, so the penalty is ${11.38 / 16 = 0.71}$. For the spread batch the sum is 1.43 and the penalty is ${1.43 / 16 = 0.09}$ (author-computed). Gradient descent on this term pushes the batch from the left grid toward the right one.

![The CosReg penalty on a batch of four tokens: in the collapsed batch every off-diagonal cosine is between 0.87 and 0.98 and the penalty is 0.71; in the spread batch cosines range from -0.87 to 0.64 and the penalty drops to 0.09.](/imgs/blogs/the-geometry-of-low-resource-language-representations-3.webp)

**When it fails.** The penalty is cheap to compute, but it treats all pairs as interchangeable. Two tokens that genuinely should be close (two forms of the same word) are pushed apart as hard as two unrelated ones. Applied to too many layers it adds no benefit: the authors tried the last 3, last 5 and all layers, and final-layer-only won.

## Technique 4: I-STAR, penalising anisotropy

**The problem.** CosReg attacks the local cone. The other failure is global: variance piled on a few axes. I-STAR, from Rudman and Eickhoff (2024), targets that, and the authors are the first to apply it to CPT of decoder LLMs.

**The mechanism.** Plain IsoScore is not differentiable, so I-STAR uses $\text{IsoScore}^{\star}$, a differentiable variant computed from a covariance matrix. One batch is too small to estimate a 4,096 by 4,096 covariance, so it uses **shrinkage**:

$$\Sigma = (1 - \zeta)\,C + \zeta\,C_0$$

$C$ is the empirical covariance from a random subset of $M' = 1000$ final-layer token vectors in the current batch, $C_0$ is a reference covariance computed periodically from $N$ tokens of the training corpus, and $\zeta \in [0,1]$ blends them. The loss is

$$\mathcal{L}_{\text{I-STAR}} = \mathcal{L}_{\text{NLL}} + \lambda \cdot \left(1 - \text{IsoScore}^{\star}(\Sigma)\right)$$

Tuned values: $\lambda = 1$, $\zeta = 0.2$, $N = 250{,}000$. Interestingly, Rudman and Eickhoff found that *encouraging* anisotropy ($\lambda \lt 0$) helped in masked-LM finetuning. The authors tried negative values here and found no benefit for CPT.

**When it fails.** It is expensive. Computing $\text{IsoScore}^{\star}$ at every layer every step was too slow at this scale, so it runs on the final layer only.

## Did the regularisers change the geometry?

First, does the intervention do what it says? CPT runs for one epoch on the WURA corpus (a filtered slice of mC4) for each of 10 African languages: Kinyarwanda, Hausa, Amharic, isiXhosa, chiShona, isiZulu, Igbo, Yoruba, Sesotho and Oromo. These range from 6M words (Oromo) to 152M words (Hausa).

![Table 2 from Meyer and Buys (2026): change in final-layer cosine similarity and IsoScore relative to the base model, after vanilla CPT, CPT with CosReg (+CR) and CPT with I-STAR (+IS), averaged over 10 languages.](/imgs/blogs/the-geometry-of-low-resource-language-representations-fig4.webp)

Three things stand out in Table 2:

1. **CosReg works on cosine.** It drops final-layer cosine by 0.18 to 0.69 depending on the model. Vanilla CPT moves it by at most about 0.1, and for Gemma 3 4B and 12B vanilla CPT actually *raises* it.
2. **I-STAR works on IsoScore.** It raises IsoScore by 0.001 to 0.029 in every model, while CosReg nudges IsoScore slightly *down*.
3. **The two are nearly orthogonal.** Intervening on one metric leaves the other close to unchanged. This is the empirical version of the scatter-plot figure earlier: local separability and global spread are different properties.

![Figure 6 from Meyer and Buys (2026): layer-wise cosine similarity after CPT, averaged over the 10 CPT languages, for Base, CPT, +CosReg and +I-STAR. The curves overlap everywhere except the final layer, where CosReg pulls cosine down.](/imgs/blogs/the-geometry-of-low-resource-language-representations-fig6.webp)

Figure 6 adds that the intervention is **localised**. The four curves sit on top of each other through the whole network and split only at the last layer. Regularising one layer did not reshape the others.

A small mismatch with the text: the paper says vanilla CPT "already reduces final-layer degeneration, but only marginally". That is true for cosine. For IsoScore, Table 2 reports a vanilla-CPT change of exactly .000 for all six Llama and Qwen models and ${-0.003}$ to ${-0.004}$ for Gemma, so vanilla CPT does not improve isotropy at all.

## Did it help on benchmarks?

Evaluation uses IrokoBench: natural language inference (AfriXNLI), multiple-choice knowledge QA (AfriMMLU) and grade-school maths (AfriMGSM), each in zero-shot and few-shot settings.

![Table 3 from Meyer and Buys (2026): average IrokoBench accuracy across the 10 CPT languages for each model's base checkpoint, vanilla CPT, CPT with CosReg and CPT with I-STAR, ordered by model size.](/imgs/blogs/the-geometry-of-low-resource-language-representations-fig5.webp)

The useful comparison is regularised CPT against vanilla CPT, not against base. Here are the average-column differences from Table 3 (author-computed subtractions of the paper's averages):

| Model | CPT gain over base | CosReg minus CPT | I-STAR minus CPT |
| --- | --- | --- | --- |
| Llama 3.2 1B | +0.3 | 0.0 | ${-0.1}$ |
| Gemma 3 1B | +0.5 | ${-0.2}$ | ${-0.1}$ |
| Qwen3 1.7B | ${-0.3}$ | +0.1 | +0.1 |
| Llama 3.2 3B | +0.2 | 0.0 | 0.0 |
| Qwen3 4B | ${-0.2}$ | ${-0.1}$ | +0.1 |
| Gemma 3 4B | +1.7 | **+0.4** | 0.0 |
| Llama 3.1 8B | +1.9 | +0.1 | ${-0.2}$ |
| Qwen3 8B | +0.2 | +0.1 | +0.1 |
| Gemma 3 12B | +3.3 | +0.1 | ${-0.1}$ |

**Small models.** At 3B and below, CPT itself barely helps (or hurts, for Qwen3 1.7B), and regularisation cannot rescue it.

**Larger models.** CosReg edges out vanilla CPT for four of the five 4B-and-up models. The biggest average gain is Gemma 3 4B (+0.4). Per-task wins are larger: AfriXNLI 5-shot for Llama 3.1 8B goes 35.3 to 36.1, and AfriMMLU 0-shot for Gemma 3 4B goes 31.9 to 32.7.

**Maths.** AfriMGSM is where CosReg looks most consistent. Gemma 3 12B 0-shot goes 15.6 to 16.5, Qwen3 8B 8-shot goes 9.0 to 9.6. At accuracies this low a 0.9-point gain is about 6% relative.

**CosReg beats I-STAR.** Both moved their target metric; only one moved accuracy. The authors' reading, the most interesting sentence in the paper, is that for low-resource adaptation **local separability between tokens matters more than global use of the space**.

**What may not transfer.** One epoch on small corpora (Oromo has 6M words), final layer only (middle layers, also strongly correlated, are never touched), and base models only: the authors report that regularised instruction tuning failed to reliably improve IrokoBench.

## Critique

**What is strong.** The survey is broad and careful: 30 languages, 9 models, two complementary metrics, rank correlations, and a script-controlled check. The CPT experiment verifies the geometry changed before measuring accuracy, and the limitations section is frank about the small gains.

**What is weak.**

- **The effect sizes are at noise level.** Average differences of 0.1 to 0.4 points, one training run per configuration, no seeds, no confidence intervals. With 10 languages and small eval sets, several of these wins could flip on a reseed.
- **Many scores sit near chance.** AfriXNLI is three-way classification, so chance is 33.3%, and most small-model AfriXNLI numbers are 32 to 35. AfriMMLU is four-way (chance 25%) and the 1B models score 24 to 27. Geometry changes cannot show up in accuracy that is already flat at chance.
- **A small text–table inconsistency.** Section 5.2 says CosReg improves average performance over vanilla CPT for models 4B and above. Table 3 shows Qwen3 4B as the exception: CPT averages 23.7, CosReg 23.6. The abstract's model list (Llama 3.1 8B, Qwen 3 8B, Gemma 3 4B and 12B) is the accurate version.
- **Geometry change does not track gain.** CosReg drops Qwen3 8B's final-layer cosine by 0.691, the largest shift in Table 2, for +0.1 average. It drops Gemma 3 4B's by only 0.204 for the largest gain, +0.4 (author observation from Tables 2 and 3). If the geometric deficit were the bottleneck, you would expect bigger fixes to buy more.
- **Correlation, not cause.** The survey shows data scarcity and degeneration co-occur. It does not show degeneration *causes* poor performance. A plausible confound, which is my hypothesis and not tested in the paper: low-resource languages are split into more, shorter, more repeated subword pieces, and a cloud of fragment tokens may be naturally more clustered regardless of how well the model understands the language.

**Missing ablations.** A random-direction control (push representations apart along random directions with matched magnitude) would tell us whether CosReg helps through geometry or just as generic regularisation. A per-token-type breakdown (word-initial pieces versus continuations) would test the tokenisation confound.

**What would change my mind.** If a multi-seed rerun showed CosReg's gain over vanilla CPT for the 4B-plus models with confidence intervals excluding zero, and the gain grew with how much the regulariser lowered cosine, I would accept that final-layer separability is a real lever for low-resource adaptation. If instead the gains vanished under reseeding, or a matched random-noise regulariser did as well, the practical half of the paper would reduce to "the geometry is measurably different, and it is not obviously the bottleneck".

## References

- Meyer, F. and Buys, J. (2026). *The Geometry of Low-Resource Language Representations.* EMNLP 2026 (main). [aclanthology.org/2026.emnlp-main.2097](https://aclanthology.org/2026.emnlp-main.2097/) (this post is based on the ACL Anthology PDF).
- Code: [github.com/francois-meyer/cpt-geometry](https://github.com/francois-meyer/cpt-geometry)
- Gao, J. et al. (2019). *Representation Degeneration Problem in Training Natural Language Generation Models.* ICLR 2019.
- Rudman, W. et al. (2022). *IsoScore: Measuring the Uniformity of Embedding Space Utilization.* Findings of ACL 2022.
- Rudman, W. and Eickhoff, C. (2024). *Stable Anisotropic Regularization.* ICLR 2024.
- Adelani, D. I. et al. (2025). *IrokoBench: A New Benchmark for African Languages in the Age of Large Language Models.* NAACL 2025.
- Related on this site: [Global Divergence, Local Convergence](/blog/paper-reading/ai-interpretability/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor), [On Linear Representations and Pretraining Data Frequency](/blog/paper-reading/ai-interpretability/on-linear-representations-and-pretraining-data-frequency-in-language-models), [Layer by Layer](/blog/paper-reading/ai-interpretability/layer-by-layer-uncovering-hidden-representations-in-language-models).
