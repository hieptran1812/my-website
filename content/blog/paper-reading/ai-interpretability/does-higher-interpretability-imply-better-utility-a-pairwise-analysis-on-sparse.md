---
title: "Does Higher Interpretability Imply Better Utility? What 90 Sparse Autoencoders Say About Steering"
publishDate: "2026-12-29"
date: "2026-12-29"
category: "paper-reading"
subcategory: "AI Interpretability"
tags:
  [
    "paper-reading",
    "sparse-autoencoders",
    "steering",
    "interpretability",
    "saebench",
    "axbench",
    "kendall-tau",
    "iclr-2026",
  ]
author: "Hiep Tran"
featured: true
readTime: 18
description: "A close reading of an ICLR 2026 study of 90 SAEs: how interpretability and steering utility are measured, what a rank correlation of 0.30 means, what token-confidence feature selection buys, and which claims survive the paper's own tables."
paper:
  title: "Does Higher Interpretability Imply Better Utility? A Pairwise Analysis on Sparse Autoencoders"
  authors: "Xu Wang, Yan Hu, Benyou Wang, Difan Zou"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2510.03659"
---

A sparse autoencoder (SAE) takes the dense internal state of a language model and rewrites it as a long, mostly empty list of "features", many of which you can name. One fires on optical communication, another on the word "energy". The natural next step is to turn a named feature up and watch the model talk about it. That move is called steering, and it rests on a quiet assumption: a feature that is easy to explain should also be easy to use.

[Wang, Hu, Wang and Zou](https://arxiv.org/abs/2510.03659) test that assumption at the level of whole SAEs. They train 90 of them, score each for interpretability and for steering, and ask whether the two rankings agree.

> [!tldr]
> - Across 90 SAEs on three models, interpretability and steering score agree only weakly: Kendall's $\tau_b = 0.298$, 95% interval 0.159 to 0.419.
> - A new selector, $\Delta$ Token Confidence, keeps features that sharpen or flatten the next-token prediction the most. Mean steering scores rise from 0.133, 0.171 and 0.142 to 0.328, 0.399 and 0.289.
> - After selection, the correlation drops to $\tau_b = 0.082$, with an interval that includes zero.
> - The headline "52.52% better than the best baseline" is a gap of 52.52 percentage points in lift, not a 52.52% higher score. From the paper's own table the ratio is closer to 30%.

A note on versions. I read the ICLR 2026 camera-ready PDF that the conference site serves, and I compared it with arXiv v1 (October 2025). The two differ in important places, mainly the post-selection analysis and the confidence intervals. Every number below is from the camera-ready unless I say otherwise.

![Overview of the study: an SAE decomposes hidden states into features; an LLM judge scores interpretability on one side and steering utility on the other](/imgs/blogs/does-higher-interpretability-imply-better-utility-a-pairwise-analysis-on-sparse-fig1.webp)

*Figure 1 from Wang et al.: the two things being compared. Left, an SAE is judged on whether its features match human-readable descriptions. Right, one feature is pushed into the model and the generated text is judged.*

## Why the assumption needs a test

An SAE is trained to do two things: rebuild the model's activation accurately, and use few features while doing it. Nothing in that objective asks a feature to be a good control knob.

The paper writes the standard version as follows:

$$
\mathcal{L} = \lVert x - \hat{x} \rVert_2^2 + \lambda \lVert h \rVert_1, \qquad h = \mathrm{ReLU}(W_E x + b_E), \qquad \hat{x} = W_D h + b_D .
$$

Here $x$ is the activation read from the model's residual stream (the running vector each layer adds to), $h$ is the much longer vector of feature activations, $\hat{x}$ is the reconstruction, $W_E, b_E$ are the encoder weights, $W_D, b_D$ the decoder weights, and $\lambda$ sets how hard sparsity is pushed. The columns of $W_D$ are normalised to unit length, so each feature owns one direction in activation space.

An analogy helps. Think of a library catalogue. A good catalogue lets you find and name every book, yet knowing a book's title tells you nothing about whether handing it to someone will change their mind.

The stakes are practical. Teams often pick an SAE from a sweep by its automated interpretability score because it is cheap compared with a steering evaluation. The authors report roughly 8 to 12 minutes per SAE for the interpretability eval against 15 to 23 hours for steering. If the cheap score ranks SAEs the same way, you can skip the expensive one.

## The experimental grid

The grid has three axes, and 3 models times 5 architectures times 6 sparsity levels gives the 90 SAEs.

| Axis | Values |
| --- | --- |
| Base model (layer read) | Gemma-2-2B (12), Qwen-2.5-3B (17), Gemma-2-9B (20) |
| SAE architecture | ReLU, Gated, TopK, BatchTopK, JumpReLU |
| Target active features per token ($L_0$) | about 50, 80, 160, 320, 520, 820 |

Every dictionary has 16,384 features. Each SAE is trained on about $5 \times 10^8$ tokens of the Common Pile.

The five architectures differ mostly in how they decide which features are allowed to be nonzero. ReLU uses a penalty on the sum of activations. TopK keeps exactly the largest $k$ per token. BatchTopK keeps the largest ones across a whole batch, so tokens can differ. Gated separates "is it on" from "how much". JumpReLU learns a threshold that a value must clear.

### Measuring interpretability

The interpretability score comes from SAEBench's automated interpretability test. For one feature, a judge model sees text windows where the feature fired and writes a one-line description. It then gets a fresh set of windows without highlights and predicts which ones activate the feature.

$$
\text{score}(\ell) = \frac{1}{M} \sum_{m=1}^{M} \mathbf{1}\left[\hat{y}_m = y_m\right].
$$

Here $\ell$ is one feature, $M = 14$ is the number of held-out windows, $y_m$ is 1 if the feature truly activates in window $m$, and $\hat{y}_m$ is the judge's guess. The SAE's score $\mu$ is the average over 100 features, sampled at random from 1,000 scored ones.

The paper's main text calls this "average precision", but the formula and the appendix describe plain accuracy.

One detail changes how you should read the scale. The 14 scoring windows are 2 top activations, 2 importance-weighted ones and 10 random ones. If random windows rarely activate a sparse feature (my assumption), a judge that always answers "none" scores 10 out of 14, about 0.71. This is my computation, not the paper's. The averages in the paper's appendix plots sit mostly between 0.7 and 0.9, so the useful range is narrow.

### Measuring steering

Steering adds the feature's decoder direction to the activation while the model generates:

$$
x_{\text{steer}} = x + (\alpha \, m_f) \, v_f .
$$

Here $v_f$ is column $f$ of the decoder, $m_f$ is a per-feature scale such as its maximum activation, and $\alpha$ is the steering strength. Six strengths are tried.

The output is judged in the AxBench style on three subscores from 0 to 2: does it express the concept ($C$), does it still answer the instruction ($I$), and is it fluent ($F$). The combined score is their harmonic mean, and it is 0 if any subscore is 0:

$$
\text{Steering} = \frac{3}{\frac{1}{C} + \frac{1}{I} + \frac{1}{F}} \in [0, 2].
$$

A small worked example shows how strict this is. Suppose $C = 0.5$, $I = 2$, $F = 2$. The arithmetic mean is 1.5, but the harmonic mean is $3 / (2 + 0.5 + 0.5) = 1.0$. The weakest subscore dominates.

For each feature there are 10 Alpaca-Eval instructions with up to 128 new tokens. Five choose the best $\alpha$, and the other five give the score. The SAE's utility $g$ is the average over its 100 concepts. The baseline averages are about 0.13 to 0.17 on a scale that goes to 2, so steering with arbitrary SAE features is weak to begin with.

## Comparing rankings instead of values

The two scores live on unrelated scales, so the paper compares only their order. For every pair of SAEs, it asks whether the one with higher $\mu$ also has higher $g$.

$$
v_{ij} = \mathrm{sign}\big(\mu_i - \mu_j\big) \cdot \mathrm{sign}\big(g_i - g_j\big) \in \{-1, 0, +1\}.
$$

Kendall's $\tau_b$ is the sum of these votes, normalised to lie between $-1$ and $1$, with a correction for ties. Here $\mu_i$ and $g_i$ are the two scores of SAE number $i$.

The toy example below uses four made-up SAEs. Six pairs are possible, five agree and one disagrees, so $\tau = (5-1)/6 \approx 0.67$.

![Four illustrative SAEs plotted by interpretability and steering score, with five concordant pairs and one discordant pair](/imgs/blogs/does-higher-interpretability-imply-better-utility-a-pairwise-analysis-on-sparse-1.webp)

*How a rank correlation is built, with invented numbers. Each line is one pair of SAEs, and it votes plus or minus one depending on whether both scores move the same way.*

A useful translation: with no ties, the share of agreeing pairs is $(1 + \tau)/2$. A value of 0.298 means about 65% of SAE pairs are ordered the same way by both scores (my arithmetic). A coin flip gives 50%. So picking the more interpretable SAE of two gets the better steerer roughly two times in three.

### Controlling for design choices

A pooled correlation can be produced by a hidden third factor. If Qwen SAEs happen to score higher on both measures, the pool looks correlated even with no link inside any model.

The paper therefore computes $\tau_b$ inside groups and averages them, giving $\psi$ for each of three axes: by architecture, by matched sparsity level and by base model. The average of the three is $\Psi$.

The text describes this as varying one factor while holding the others fixed. The group sizes show something looser. Each architecture group has 18 SAEs, which is all three models at all six sparsity levels. Each sparsity group has 15, which mixes models and architectures. Each axis conditions on one factor and leaves the other two free. That is still informative, but it is not a full control.

## Result one: a weak positive link

| Analysis | $\tau_b$ | p-value | 95% interval |
| --- | --- | --- | --- |
| All 90 SAEs | 0.298 | 0.0002 | 0.159 to 0.419 |
| Gemma-2-2B (30) | 0.218 | 0.098 | −0.064 to 0.476 |
| Qwen-2.5-3B (30) | 0.458 | 0.0008 | 0.209 to 0.658 |
| Gemma-2-9B (30) | 0.306 | 0.017 | 0.052 to 0.528 |
| Sparsest group, $L_0$ about 50 (15) | 0.543 | 0.0034 | 0.158 to 0.874 |
| $L_0$ about 520 (15) | −0.219 | 0.28 | −0.591 to 0.165 |

The sparsity pattern is the most interesting part. Agreement is highest for very sparse SAEs and fades, or flips sign without significance, as more features are active.

The averaged coefficient is $\Psi = 0.250$. The sparsity-controlled piece, $\psi_B = 0.165$, has an interval of −0.029 to 0.359 that includes zero. That suggests part of the pooled 0.30 comes from sparsity moving both scores together, though the paper does not test this directly.

The table holds 14 subgroup tests with no multiple-comparison correction. A Bonferroni threshold of 0.05/14, about 0.0036, leaves only Qwen and the sparsest group standing (my computation).

### Reconstruction tells a sharper story

The appendix adds correlations with two reconstruction metrics: CE loss score (how much of the model's next-token loss survives when the reconstruction replaces the activation) and explained variance.

| Pair | $\tau_b$ | 95% interval |
| --- | --- | --- |
| Interpretability vs CE loss score | −0.433 | −0.539 to −0.322 |
| Interpretability vs explained variance | −0.405 | −0.521 to −0.289 |
| CE loss score vs steering | −0.243 | −0.377 to −0.112 |
| Explained variance vs steering | −0.195 | −0.323 to −0.062 |

The authors read this as reconstruction being more predictive of interpretability than of steering. They discuss magnitudes and skip the signs. All four values are negative: SAEs that rebuild activations better tend to be less interpretable and to steer worse.

My reading is that $L_0$ is the likely common cause, since more active features improve reconstruction and, in the appendix plots, tend to soften interpretability. This is a guess that a correlation at fixed $L_0$ could check.

## Is the weakness really about the features?

An SAE-level average over 100 random features mixes a few strong knobs with many that do nothing. The authors, following [Arad et al.](https://arxiv.org/abs/2505.20063), suspect that this dilution hides the true relationship.

The appendix looks at individual features. High interpretability scores span the whole range of steering strength, and strong steering features span nearly the whole range of interpretability. The authors call the two "nearly orthogonal" at feature level but report no coefficient.

![Scatter plots of per-feature AutoInterp score against steering score for three models, with the top steering quartile highlighted](/imgs/blogs/does-higher-interpretability-imply-better-utility-a-pairwise-analysis-on-sparse-fig4.webp)

*Figure 11 from Wang et al.: each point is one feature. The vertical stripes come from the discrete interpretability score (multiples of 1/14). The bottom row highlights the top steering quartile in orange.*

Two examples from their appendix make it concrete. A Gemma-2-2B feature for the symbol "pi" has a perfect interpretability score of 1.00 and a steering score of 0.00. Another Gemma-2-2B feature described only as "words related to actions or processes" scores 0.57 and steers at 1.32.

## Δ Token Confidence: choosing features by what they do

If descriptions do not tell you which features steer, ask the model directly. The selector amplifies one feature on a fixed neutral prefix, "From my experience,", and measures how the next-token distribution changes.

The intuition: a knob that matters should visibly move the model's next guess. The measure used is the average surprise of the top $k$ tokens:

$$
C_k(p) = -\frac{1}{k} \sum_{j \in I_k(p)} \log p_j, \qquad \Delta C_k(f) = C_k\big(p^{\text{int}}_{f}\big) - C_k\big(p^{\text{base}}\big).
$$

Here $p$ is the next-token probability vector, $I_k(p)$ is the set of its $k$ most likely tokens, $p^{\text{base}}$ comes from the untouched run, and $p^{\text{int}}_f$ from the run with feature $f$ amplified. The paper uses $k = 1$ and amplification factor 10. A negative $\Delta C_k$ means the top prediction got sharper, and a positive one means it got flatter.

Here is a worked case with invented probabilities. The top token has probability 0.20 before and 0.55 after. With natural logs, $C_1$ goes from 1.61 to 0.60, so $\Delta C_1 \approx -1.01$.

![A feature direction added to a hidden state, and next-token probabilities before and after showing the top token sharpening](/imgs/blogs/does-higher-interpretability-imply-better-utility-a-pairwise-analysis-on-sparse-2.webp)

*The selector in miniature, with invented numbers: push one feature and watch how much the model's favourite next token changes.*

Features in the extreme tails are kept. The histograms show why this is a filter: most features barely move the distribution, so $\Delta C_1$ piles up near zero.

![Histograms of Δ Token Confidence for the three models, with the tails shaded as the selection region](/imgs/blogs/does-higher-interpretability-imply-better-utility-a-pairwise-analysis-on-sparse-fig2.webp)

*Figure 3 from Wang et al.: distribution of $\Delta C_k$ over features. Candidates come from the shaded tails.*

The procedure has two soft spots as written. The main text says other features are left unchanged during amplification, while the appendix says all other codes are kept at zero. These are different interventions.

The second spot concerns how many features to keep. The appendix tries top-1 to top-5 in each direction plus several quantile cuts, and the main text says to "keep the best per SAE". The comparison with output score is said to use the same subset size, but the paper does not say which prompts decide the "best". If it is the five evaluation prompts, the reported gain is optimistic.

When does the idea fail? A feature that changes the fifth word of an answer, or the tone over a paragraph, may leave the very next token after "From my experience," untouched. A one-step probe will miss it. The ablation over $k$ does not address this, since every variant still looks one token ahead.

## Result two: selection helps a lot, with exceptions

| Method | Gemma-2-2B | Qwen-2.5-3B | Gemma-2-9B |
| --- | --- | --- | --- |
| All SAE features | 0.133 | 0.171 | 0.142 |
| Output score selection | 0.233 | 0.292 | 0.255 |
| $\Delta$ Token Confidence | 0.328 | 0.399 | 0.289 |

The output score of Arad et al. is the baseline. It amplifies a feature and checks how much the rank and probability of the feature's own associated tokens rise.

Pooled over 90 SAEs, the appendix reports a mean gain of 0.190 over using all features (interval 0.145 to 0.234) and 0.079 over output score (0.026 to 0.131). Both are paired bootstrap tests and both exclude zero.

The paper says the new method wins across architectures. Its own bar chart shows three of 15 cells going the other way.

![Bar charts of steering score by SAE architecture and model for no selection, output score selection and token confidence selection](/imgs/blogs/does-higher-interpretability-imply-better-utility-a-pairwise-analysis-on-sparse-fig3.webp)

*Figure 4 from Wang et al.: most dark bars are tallest, but not all. Check TopK on Gemma-2-2B, and BatchTopK and Gated on Gemma-2-9B.*

| Cell where output score wins | Output score | $\Delta$ Token Confidence |
| --- | --- | --- |
| Gemma-2-2B, TopK | 0.310 | 0.301 |
| Gemma-2-9B, BatchTopK | 0.369 | 0.353 |
| Gemma-2-9B, Gated | 0.389 | 0.143 |

Two of these are near ties. The third is not: 0.389 against 0.143 is a large loss. The claim that BatchTopK is the most stable beneficiary should also be read with the second row in view.

### What the 52.52% number is

The abstract says the method improves steering by 52.52% over the best baseline. The figure annotations let you reconstruct it.

Output score lifts performance over the unfiltered SAE by 74.87%, 70.43% and 80.03% on the three models. Token confidence lifts it by 146.28%, 132.89% and 103.73%. The differences are 71.4, 62.5 and 23.7 points, and their average is exactly 52.52.

![Grouped bars of percentage lift for output score and token confidence selection on three models, with the point gaps and score ratios](/imgs/blogs/does-higher-interpretability-imply-better-utility-a-pairwise-analysis-on-sparse-4.webp)

*Where 52.52 comes from: the average difference between two lifts, both measured against the unfiltered baseline.*

So it is a gap in percentage points of lift. Divide the scores in Table 2 and the improvement over output score is about 41%, 37% and 13%, roughly 30% on average (my computation). The method still wins on every model average, but by less than the wording suggests, and the margin shrinks a lot on the largest model.

## Result three: after selection, the link goes away

Now repeat the rank comparison, replacing the all-features score $g_{\text{base}}$ with $g_{\text{high}}$, the best score reached after selection. Interpretability $\mu$ is unchanged.

| Group | Before selection | After selection |
| --- | --- | --- |
| All 90 SAEs | 0.298 | 0.082 (−0.056 to 0.224) |
| Gemma-2-2B | 0.218 | −0.054 (−0.313 to 0.213) |
| Qwen-2.5-3B | 0.458 | 0.185 (−0.087 to 0.441) |
| Gemma-2-9B | 0.306 | 0.030 (−0.255 to 0.323) |
| Axis average $\Psi$ | 0.250 | 0.072 |

![Forest plot of Kendall coefficients before and after feature selection for all SAEs and each base model, with 95 percent intervals](/imgs/blogs/does-higher-interpretability-imply-better-utility-a-pairwise-analysis-on-sparse-3.webp)

*The same 90 SAEs, ranked against two different steering scores. After selection every interval in these four rows covers zero.*

One subgroup stays significant: TopK SAEs, at 0.470 with a p-value of 0.0078. It does not survive the Bonferroni threshold above (my computation), so I would not build on it.

The paper's abstract says the correlation "can even become negative", and the introduction calls interpretability "potentially detrimental". The camera-ready table does not support that wording. The pooled value is slightly positive, the negative subgroup values are small or not significant, and nothing shows harm.

The likely origin is visible in arXiv v1. There, the third analysis correlated interpretability with the percentage gain from selection, and the pooled value was −0.069. The camera-ready switched to the post-selection score itself, which is the better quantity, but the older phrasing remains in places. Version 1 also printed intervals that did not contain their own estimates, such as 0.425 with "−0.333 to 0.333"; the camera-ready replaces them with bootstrap intervals.

### A separate test: select by interpretability

The appendix runs the most direct check. Keep only the 10% most interpretable features and steer with those.

| Selection | Gemma-2-2B | Qwen-2.5-3B | Gemma-2-9B |
| --- | --- | --- | --- |
| Top 10% by interpretability, lift over all features | −34.56% | +10.21% | −18.86% |

This is the most convincing single result in the paper for a practitioner. Filtering by description quality does not give you better knobs, and on two of three models it gives worse ones. The same figure lists the token confidence lift on Gemma-2-9B as 110.76%, while Figure 4 says 103.73%, a small unexplained mismatch.

## Critique

**What is strong.** The grid is large and factorial, with three models, five architectures and six sparsity levels trained on one corpus. The measures are the field's existing benchmarks, not metrics invented for the conclusion. The camera-ready adds permutation p-values, bootstrap intervals, paired tests and a direct selection-by-interpretability experiment.

**The two sides describe different features.** This is my main reservation about result three. $\mu$ is an average over 100 random features of an SAE. $g_{\text{high}}$ is computed on a small selected set. The score $\mu$ therefore does not describe the features being steered. The experiment shows that an SAE's average interpretability does not predict how good its best knobs are. It does not show that among strong knobs, the more explainable ones steer worse.

**Noise can flatten a correlation.** $g_{\text{base}}$ averages over 100 features. $g_{\text{high}}$ averages over a handful, scored on five prompts by a language-model judge. A noisier target pulls any rank correlation toward zero. The drop from 0.298 to 0.082 may be partly real and partly measurement noise, and the paper offers no way to separate them.

**The drop itself is not tested.** The two intervals overlap, from 0.159 to 0.224. A paired bootstrap on the difference between the two coefficients, over the same 90 SAEs, would settle it.

**Scope.** Everything is one layer per model, 16K dictionaries, models up to 9B, English instructions and one judge setup. The paper says interpretability here means the automated score, not interpretability in general. Also, the appendix lists a residual width of 2304 for the SAE shapes, which matches Gemma-2-2B but, from my knowledge of these models, not the other two.

**What would change my mind.** I would accept that interpretability and utility really diverge for strong features if two things held. First, score interpretability on the very features that get selected, with enough prompts that each feature's steering score is repeatable, and still find no correlation. Second, show that the gap between 0.298 and 0.082 has a paired interval that excludes zero at matched noise. I would reverse course if a finer interpretability score, without the narrow 0.71 to 1.0 range, produced a clearly higher correlation at fixed $L_0$.

## What to take away

For choosing an SAE to steer with, do not rank by interpretability score alone. A 0.30 rank correlation is better than a coin but far from a substitute for a steering eval.

For choosing features, probe their effect on the output. A one-step token confidence check costs two forward passes per feature, which is far cheaper than judging generations. Treat it as a shortlist, and compare it with output score on your own model, since it lost badly in one of the 15 cells.

For reading descriptions, keep using them. The authors say the same: explanations help with data filtering and with understanding what a model represents. They are simply a different property from control.

## Related reading on this site

- [SAEBench](/blog/paper-reading/ai-interpretability/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model), the benchmark that supplies the interpretability score used here, and its finding that proxy metrics often disagree.
- [Sparse autoencoders in a sparse probing case study](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing), another test of whether SAE features pay off downstream.
- [Sparse autoencoders do not find canonical units of analysis](/blog/paper-reading/ai-interpretability/sparse-autoencoders-do-not-find-canonical-units-of-analysis), on why dictionary size and sparsity change which features you get.

## References

- Xu Wang, Yan Hu, Benyou Wang, Difan Zou. *Does Higher Interpretability Imply Better Utility? A Pairwise Analysis on Sparse Autoencoders.* ICLR 2026. [arXiv:2510.03659](https://arxiv.org/abs/2510.03659), [conference page](https://iclr.cc/virtual/2026/poster/10009623), code at [github.com/Xu0615/SAE4Steer](https://github.com/Xu0615/SAE4Steer).
- Karvonen et al. *SAEBench.* ICML 2025.
- Wu et al. *AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders.* ICML 2025.
- Arad, Mueller, Belinkov. *SAEs Are Good for Steering, If You Select the Right Features.* [arXiv:2505.20063](https://arxiv.org/abs/2505.20063).
