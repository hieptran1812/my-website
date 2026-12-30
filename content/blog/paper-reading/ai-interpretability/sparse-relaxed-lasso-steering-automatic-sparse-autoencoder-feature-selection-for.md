---
title: "Sparse Relaxed-Lasso Steering: Letting a Lasso Choose the SAE Features That Edit an Image"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How SRLS picks sparse autoencoder features for text-to-image editing with a convex fit instead of a heuristic, why the reduction works, and what the paper's own tables say about where the gain really comes from."
tags: ["paper-reading", "interpretability", "sparse-autoencoders", "steering", "image-editing", "diffusion-models", "lasso", "bayesian-optimization", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Sparse Relaxed-Lasso Steering: Automatic Sparse Autoencoder Feature Selection for Precise Image Editing"
  authors: "Zongxin Liu, Xiaoyong Xue, Weidi Sun, Shengchao Qin, Lijun Zhang"
  venue: "ICML 2026 (PMLR 306:79292-79319)"
  url: "https://proceedings.mlr.press/v306/liu26fe.html"
---

> [!tldr]
> - **Problem.** You want to add "blue skin" to a generated police officer without changing the officer, the street or the camera. Sparse autoencoder (SAE) steering on the text encoder can do it, but someone has to choose which of thousands of features to push, and how hard.
> - **Idea.** Treat feature choice as sparse regression. Find a sparse latent vector whose decoded effect matches the average difference between prompts with and without the attribute (a Lasso), refit the chosen coefficients (ridge), then tune the single strength scalar with Bayesian optimization.
> - **Headline.** On FLUX.1-dev, the harmonic mean of LLM-judged alignment, consistency and quality is 3.97 for SRLS against 3.89 for SAEdit and 3.32 for using every feature, with about 307 features instead of about 7,859. With Bayesian strength search, 4.24 against 4.18.
> - **Caveat.** By the paper's own Table 2, strength search lifts the unfiltered baseline from 3.32 to 3.93. That is roughly as much as feature selection buys, and it suggests that part of the "bad features" story is really a "bad step size" story.

I read the version published in the ICML 2026 proceedings (PMLR volume 306). Numbers marked "author-computed" are my own arithmetic on the paper's figures, not claims the authors make.

## The editing problem and why it is a three-way trade

A text-to-image model takes a prompt and produces a picture. **Editing** means producing a second picture that differs from the first in one intended way and no other. The paper splits "good edit" into three scores that pull against each other:

| Objective | Question it asks | Typical failure |
| --- | --- | --- |
| Alignment | Did the target attribute actually appear? | Nothing changes, or the wrong thing changes |
| Consistency | Did everything else stay the same? | New pose, new face, new background |
| Quality | Is the image still clean? | Smears, warped geometry, texture artifacts |

Turning the edit up improves alignment and damages consistency. Rewriting the prompt usually regenerates the whole scene.

SRLS leaves the whole image model frozen and intervenes only on the text vectors, before the painter sees them.

![Editing results for adding blue skin with all features, SAEdit, and SRLS at two support sizes and three strengths](/imgs/blogs/sparse-relaxed-lasso-steering-automatic-sparse-autoencoder-feature-selection-for-fig1.webp)

*Figure 1 from Liu et al. (ICML 2026): adding "blue skin" to "A police officer patrolling the street". Rows are steering strengths, columns are feature budgets.*

Using all 65,536 features turns the officer into a different person facing the camera, while SRLS with 153 features starts to tint the skin and keeps the composition.

## Background: sparse autoencoders and steering

A **sparse autoencoder** is a dictionary learned from a model's internal vectors. The idea comes from superposition: a network packs many more concepts than it has dimensions, so each concept is roughly a direction and each activation is a mixture of a few of them. An SAE tries to unmix the mixture.

It has two halves. The **encoder** $E$ maps an activation $h \in \mathbb{R}^m$ to a long code $s \in \mathbb{R}^n$ with $n$ much larger than $m$, mostly zeros. The **decoder** $D$ maps the code back. In the common implementation the decoder is just a linear map plus an offset:

$$D(s) = W_d\, s + b_d$$

Here $W_d \in \mathbb{R}^{m \times n}$ is the dictionary (each column is one feature's direction, called an atom) and $b_d$ is a fixed bias. That "linear plus offset" shape is called **affine**, and everything in this paper rests on it.

The SAE here is a pretrained one on the final layer of the T5 text encoder used by FLUX.1-dev, the same setup as the SAEdit baseline.

To **steer**, you add a chosen vector $\Delta s$ to the code of some tokens, scale it by a strength $\gamma$, and decode:

$$S' = S + \gamma\, \Delta s\, a^{\top}, \qquad \hat h_i = D(s'_i)$$

$S$ is the matrix of codes, one column per token. The vector $a$ is a zero-one mask saying which tokens get edited, either all of them or only the subject words such as "tiger". The decoded vectors replace the original text conditioning.

SAE labels are not guarantees: see [Are Sparse Autoencoders Useful?](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing) and [A is for Absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders).

## Where the steering vector comes from today

The raw material is a set of **contrastive prompt pairs**: the same sentence with and without the attribute, such as "a man looking forward" and "a man wearing sunglasses". The paper generates 50 to 150 pairs per attribute with an LLM template that asks for minimal edits and hard negatives (for example "holding sunglasses" against "wearing sunglasses").

Encode both sentences, pool the token codes into one vector per sentence, subtract, and average. That gives a dense difference vector. The "All" baseline steers with it directly.

Dense vectors carry junk. Prompt pairs differ in wording as well as meaning, and every incidental difference rides along. So prior methods filter:

- **SAEdit** keeps the top-k most activated features and runs PCA to get a direction.
- **Concept Steerers** use top-k features for concept-level control such as removing unsafe content.

Both rest on a hand-picked $k$ and a hand-picked strength. The paper's argument is that both choices are what make or break the edit.

## Technique 1: matching the decoded effect instead of the latent difference

**Problem.** "Which features matter?" is a vague question. SRLS replaces it with a precise one: which small set of features, once decoded, reproduces the change in text embeddings that the prompt pairs exhibit?

**Analogy.** You are matching a paint shade from a shelf of 65,536 tubes. You care about the mixed color, not the factory recipe, and you want few tubes.

**Mechanism.** For each pair $i$, pool the token codes of each sentence into $\bar s_i^+$ (with the attribute) and $\bar s_i^-$ (without). Mean pooling works better than max pooling. Then ask that adding $\Delta s$ to the negative code, and decoding, lands on the decoded positive code:

$$\mathcal{L}_{\text{rec}}(\Delta s) = \frac{1}{N}\sum_{i=1}^{N} \left\lVert D(\bar s_i^- + \Delta s) - D(\bar s_i^+) \right\rVert_2^2$$

$N$ is the number of pairs and $\lVert\cdot\rVert_2^2$ is squared Euclidean length.

**The reduction.** Substitute the affine decoder. The bias $b_d$ appears on both sides and cancels, leaving $\lVert W_d \Delta s - d_i \rVert_2^2$ with $d_i = W_d(\bar s_i^+ - \bar s_i^-)$. Then split each term around the average target $\bar d = \frac{1}{N}\sum_i d_i$:

$$\sum_{i=1}^{N}\lVert W_d\Delta s - d_i\rVert_2^2 = N\lVert W_d\Delta s - \bar d\rVert_2^2 + \sum_{i=1}^{N}\lVert d_i - \bar d\rVert_2^2$$

The last sum does not depend on $\Delta s$. So adding a sparsity penalty gives a textbook **Lasso**:

$$\Delta s(\lambda) \in \arg\min_{\Delta s \in \mathbb{R}^n} \left\lVert W_d \Delta s - \bar d \right\rVert_2^2 + \lambda \lVert \Delta s \rVert_1$$

$\lambda \ge 0$ sets the price of using features, and $\lVert\Delta s\rVert_1$ is the sum of absolute coefficients, the penalty that drives most of them exactly to zero. The paper states this as Proposition 1. It is the ordinary mean-plus-variance split, but it has a useful consequence: the whole dataset collapses to one vector, $\bar d$, and the problem is convex.

The authors match in reconstruction space because raw embedding differences contain components no combination of decoder atoms can produce.

![Pipeline from contrastive prompts through SAE encoding, Lasso objective, support search and ridge refit to steered generation](/imgs/blogs/sparse-relaxed-lasso-steering-automatic-sparse-autoencoder-feature-selection-for-fig2.webp)

*Figure 3 from Liu et al. (ICML 2026): the SRLS pipeline. Everything left of the new prompt runs once per attribute.*

### What the reduction implies, and the paper does not say

Here is an observation of my own. The "All" baseline, with mean pooling, is the vector $\Delta s_{\text{All}} = \text{mean}(\bar s^+ - \bar s^-)$. Multiply by $W_d$ and you get exactly $\bar d$. So "All" is a perfect, zero-error solution of the fit at $\lambda = 0$.

And because the decoder is affine, the edit that reaches the image model is $\gamma W_d \Delta s$ added to each selected token's reconstruction. Only the product $W_d\Delta s$ matters. A well-fit sparse vector and the dense one therefore push the text embeddings in nearly the same direction.

![Schematic of a dense all-feature vector and a sparse fitted vector both adding up to the same mean decoded shift](/imgs/blogs/sparse-relaxed-lasso-steering-automatic-sparse-autoencoder-feature-selection-for-1.webp)

*Author's schematic of the geometry: many short atoms or a few long ones can reach almost the same decoded shift.*

So where can the difference in results come from? Two places. First, the Lasso error: whatever part of $\bar d$ the sparse fit drops, which might be exactly the incidental wording noise. Second, scale: the paper normalizes each latent vector $\Delta s$ to unit length before steering, and a unit-length dense vector and a unit-length sparse vector decode to shifts of very different sizes.

That means the same nominal $\gamma$ is a different dose for each method. The paper does not report the fit error $\lVert W_d\Delta s - \bar d\rVert$ or the decoded norms, so I cannot say which effect dominates.

## Technique 2: choosing how sparse, then undoing the shrinkage

**Problem.** The Lasso needs a value of $\lambda$, and nobody has an intuition for what $\lambda$ should be. People do have a sense of support size, meaning the number of nonzero coefficients.

**Mechanism.** Search over $\lambda$ and keep solutions whose support size falls in a band $[k_{\min}, k_{\max}]$, by default $[5, 500]$. Among those, pick the one with the smallest reconstruction error:

$$\lambda^\star \in \arg\min_{\lambda:\ \lVert\Delta s(\lambda)\rVert_0 \in [k_{\min}, k_{\max}]} \left\lVert W_d\Delta s(\lambda) - \bar d \right\rVert_2^2$$

$\lVert\cdot\rVert_0$ counts nonzeros. The search is a bisection-style heuristic, because with correlated atoms the support need not shrink monotonically as $\lambda$ grows.

Each Lasso is solved with **ISTA**, the iterative soft-thresholding algorithm, for 200 iterations. It takes a gradient step on the squared error, then shrinks every coefficient toward zero:

$$u = \Delta s - 2\eta\, W_d^{\top}(W_d\Delta s - \bar d), \qquad \Delta s \leftarrow \text{sign}(u)\cdot\max(|u| - \eta\lambda,\ 0)$$

$\eta$ is the step size, set to $1/(2\lVert W_d\rVert_2^2)$ so the iteration cannot overshoot.

**The refit.** The $\ell_1$ penalty does two jobs at once: it zeroes weak features, and it also shrinks the survivors. SRLS keeps the first effect and reverses the second. Take the support $J$, keep only those columns $W_{d,J}$, and solve a lightly regularized least squares:

$$\alpha^\star_J = \left(W_{d,J}^{\top}W_{d,J} + \rho I_{|J|}\right)^{-1} W_{d,J}^{\top}\bar d$$

$\rho = 10^{-4}$ is a tiny ridge term for numerical stability, and $I_{|J|}$ is the identity matrix. All other coefficients stay zero. This select-then-refit pattern is what statisticians call a **relaxed Lasso**, hence the name.

### A worked toy example

Suppose four decoder atoms are perpendicular unit vectors, and the target $\bar d$ has coefficients 3.0, 1.2, 0.3 and −0.2 along them. This is my example, not one from the paper.

With perpendicular atoms, the Lasso has a closed form: subtract $\lambda/2$ from each magnitude and clip at zero. With $\lambda = 1$ the threshold is 0.5, so the answer is 2.5, 0.7, 0, 0. The two weak coordinates are gone, which is what we wanted, but the second survivor lost over 40% of its size.

The refit restores 3.0 and 1.2 exactly. After unit normalization, the Lasso vector is (0.96, 0.27) and the refit is (0.93, 0.37). The **ratio** between features is what refitting fixes, since normalization erases overall size anyway.

![Grouped bars for four toy features showing target coefficients, Lasso shrinkage and ridge refit values](/imgs/blogs/sparse-relaxed-lasso-steering-automatic-sparse-autoencoder-feature-selection-for-2.webp)

*Author's toy example: the Lasso decides which features live, and the refit restores their relative sizes.*

**When it breaks.** Real SAE atoms are far from perpendicular. Among near-duplicates the Lasso can pick any one, and nothing checks that a chosen atom means what its label says.

## Technique 3: the strength schedule and its automatic tuning

**The schedule.** SRLS borrows SAEdit's trick of not applying one strength throughout denoising. With $q_t = t/(T-1)$ the fraction of denoising steps completed:

$$\Gamma_t(\gamma) = \text{sign}(\gamma)\,\min\left(\exp(q_t|\gamma|) - 1,\ \tau\right)$$

$\gamma$ is the base strength, $\tau$ a clipping ceiling taken from SAEdit. Early steps lay out the composition, so they get almost no push. Later steps refine detail, so they get a large one.

![Curves of the clipped exponential strength schedule over denoising progress for base strengths 1, 2 and 4](/imgs/blogs/sparse-relaxed-lasso-steering-automatic-sparse-autoencoder-feature-selection-for-3.webp)

*Author's plot of the schedule. The clip value 4 is illustrative: the paper reuses SAEdit's threshold without restating it.*

Note what clipping does. Once the curve hits $\tau$, raising $\gamma$ cannot push harder at late steps. It only makes the ceiling arrive earlier, so extra strength leaks into the layout-forming steps. The paper uses this to explain why consistency degrades at high $\gamma$, and why sparse vectors, which early steps still respond to, keep having an effect there.

**Tuning $\gamma$.** The score $r(\gamma)$ requires running the diffusion model and then asking a judge, so there is no gradient. SRLS treats it as a one-dimensional black box and uses **Bayesian optimization**: a Gaussian process with an RBF kernel models the curve from the points tried so far, and an expected-improvement rule picks the next $\gamma$ where the model sees the best chance of a gain.

The range is $[1, 11]$ and the budget is 21 evaluations, exactly matching a grid $\{1, 1.5, \dots, 11\}$. Only $\gamma$ is searched. The vector, token mask and schedule are fixed.

The reward is the harmonic mean of the three judge scores, which punishes a lopsided edit.

**Cost.** A steering vector takes 13.2 seconds per attribute on an A100, and strength search 2.3 minutes per instance. The latter matches 21 generations at 6.6 seconds each (author-computed), so judge calls appear not to be counted.

## Experimental setup

| Item | Choice |
| --- | --- |
| Models | FLUX.1-dev (main), Stable Diffusion 3.5 Large (appendix) |
| Attributes | 33: 14 pair sets from SAEdit, 19 more complex ones such as "made of stone" |
| Prompts | 17 unseen base prompts: animals, people, professions, fictional characters |
| Baselines | SAEdit, All, SEGA, Pix2Pix-Zero, Prompt Only |
| Judge | Qwen3-VL-30B-A3B-Thinking, 1 to 5 per criterion, three runs averaged |
| Objective metrics | TOPIQ-NR, MUSIQ, LPIPS, DISTS, CLIP, Dir-CLIP |

The authors check the judge against people. On 50 prompt and attribute pairs with five raters, Cohen's kappa between the judge's pairwise choices and the human majority was 0.85 for consistency, 0.71 for quality and 0.90 for alignment. Intraclass correlation across three judge runs was 0.93 for the harmonic mean.

One protocol detail matters a lot. In the main tables, each method gets, for every prompt, attribute and token combination, **the strength whose judge score is highest**. This is best-case performance over 21 tries, scored by the same judge that selected it.

## Results

![Heatmap of harmonic mean, pass rates and average scores for six editing methods](/imgs/blogs/sparse-relaxed-lasso-steering-automatic-sparse-autoencoder-feature-selection-for-fig3.webp)

*Figure 4 from Liu et al. (ICML 2026): all-token steering on FLUX.1-dev, without Bayesian optimization.*

Pass(all), the share of edits scoring at least 4 on all three criteria, counts images you would actually keep.

| Method | Harmonic mean | Pass(all) | Alignment | Consistency | Quality |
| --- | --- | --- | --- | --- | --- |
| SRLS | 3.97 | 43% | 3.88 | 3.87 | 4.65 |
| SAEdit | 3.89 | 39% | 3.81 | 3.81 | 4.66 |
| SEGA | 3.58 | 33% | 3.12 | 4.27 | 4.56 |
| Prompt Only | 3.54 | 32% | 3.55 | 3.35 | 4.57 |
| All | 3.32 | 22% | 3.21 | 3.23 | 4.62 |
| Pix2Pix-Zero | 3.16 | 22% | 3.10 | 3.07 | 4.64 |

SRLS leads on harmonic mean, alignment, Pass(all) and Pass(edit), the share scoring at least 4 on alignment. It is not first everywhere: SEGA preserves the original better (4.27) but edits weakly, and SAEdit is a hair ahead on quality.

The margin over SAEdit is modest, 0.08 points. The appendix reports 95% bootstrap intervals of ±0.07 for SRLS and ±0.08 for SAEdit, so the two intervals overlap substantially.

The sparsity gap is not modest. Across the run, SRLS averaged 307 features and SAEdit 7,859, against 65,536 for All. SRLS also leads in each subject category: animals 3.91 against 3.87, humans 3.80 against 3.73, professions 4.22 against 4.13, fictional 3.85 against 3.74.

### Objective metrics at fixed strength

![Six line plots of quality, perceptual distance and CLIP metrics against steering strength for All, SAEdit and SRLS](/imgs/blogs/sparse-relaxed-lasso-steering-automatic-sparse-autoencoder-feature-selection-for-fig4.webp)

*Figure 6 from Liu et al. (ICML 2026): automatic image metrics at each fixed strength. Arrows give the better direction.*

These need no LLM. SRLS is usually highest on the no-reference quality and alignment scores, and nearly tied with SAEdit on the distance metrics LPIPS and DISTS. For "All", distance rises early then flattens while CLIP alignment falls.

The paper also reports a fixed-strength sweep of the judge score (its Figure 5). Reading that plot by eye, every method slides from roughly 2.6 to 3.3 at $\gamma = 1$ down to about 2 at $\gamma = 10$, with SRLS slightly above SAEdit and both mostly above All. The best single fixed strength is therefore far below the per-sample best of about 3.9, so per-sample strength choice is doing heavy lifting.

### Strength search changes the picture

| Method | Grid search | Bayesian optimization | Gain |
| --- | --- | --- | --- |
| All | 3.32 | 3.93 | +0.61 |
| SAEdit | 3.89 | 4.18 | +0.29 |
| SRLS | 3.97 | 4.24 | +0.27 |

SRLS plus search is the best configuration, with a 57.8% Pass(all) rate against 53.5% for SAEdit plus search.

![Dot plot of harmonic mean under grid search and Bayesian optimization for All, SAEdit and SRLS with confidence intervals](/imgs/blogs/sparse-relaxed-lasso-steering-automatic-sparse-autoencoder-feature-selection-for-4.webp)

*Author's plot of the paper's grid and search numbers. The unfiltered vector gains the most from a better strength.*

All with search (3.93) beats SAEdit on the grid (3.89) and comes within 0.04 of SRLS on the grid. Under search, the gap between All and SRLS shrinks from 0.65 to 0.31 (author-computed). The gap between SRLS and SAEdit under search is 0.06, about the size of each one's interval.

This fits the dose argument from earlier: if the dense vector's decoded direction is close to the right one but its scale is off, a finer search over $\gamma$ recovers much of the loss. It is not proof.

The size of the gain surprises me. The grid already steps by 0.5 over the same range with the same number of tries, yet continuous search adds 1.05 points of consistency to All. The paper attributes this to better strength selection and does not dig further. A schedule that is exponential in $\gamma$ makes scores sensitive to small changes, which may be part of it.

## Ablations

Table 4 separates the pieces, on a smaller sweep ($\gamma \in \{1, \dots, 7\}$), so compare rows only within the table.

| Variant | Alignment | Consistency | Quality | Harmonic mean |
| --- | --- | --- | --- | --- |
| All | 2.9 | 3.1 | 4.6 | 3.08 |
| Lasso only | 3.6 | 3.7 | 4.6 | 3.71 |
| Lasso + ridge, max pooling | 3.5 | 3.6 | 4.5 | 3.65 |
| Lasso + ridge, mean pooling | 3.7 | 3.7 | 4.6 | 3.77 |

Support selection provides most of the gain (+0.63). The refit adds 0.06, and choosing mean over max pooling is worth 0.12, more than the refit. The "relaxed" refit is the smallest part.

With 25, 50 and 100 prompt pairs the harmonic mean is 3.70, 3.77 and 3.77, so 50 pairs suffice.

The support band is more revealing:

| Support range | Harmonic mean |
| --- | --- |
| 5 to 10 | 3.72 |
| 5 to 500 (default) | 3.77 |
| 2000 and up | 3.21 |
| Unlimited | 3.77 |

Ten features or fewer get within 0.05 of about 310. The "automatic" support size is therefore not very load-bearing for the score.

There is also a puzzle here. For exact Lasso solutions, the fit error can only fall or stay flat as $\lambda$ falls. So "smallest error inside the band" should push toward the smallest feasible $\lambda$ and the largest support. Yet the default and unlimited searches both average about 310 features, well under the 500 cap. My guess is that the $\lambda$ search range or the 200-iteration ISTA budget is what actually fixes the support, but the paper does not give $\lambda_{\min}$, so this is unresolved.

## Beyond one attribute on all tokens

**Transfer across subjects.** One vector per attribute is learned once and reused on new prompts.

![Adding sunglasses to a dog, tiger, woman, statue and doctor with one vector, comparing base, SRLS and SAEdit](/imgs/blogs/sparse-relaxed-lasso-steering-automatic-sparse-autoencoder-feature-selection-for-fig5.webp)

*Figure 8 from Liu et al. (ICML 2026): one sunglasses vector across subjects. Rows are base (B), SRLS (O) and SAEdit (S).*

The authors report that SRLS adds sunglasses across subject types while SAEdit fails on the animals. These are selected examples, not evidence by themselves.

**Other settings** from the appendix:

- **Removal** (negative strength): 4.61 against 4.18 for SAEdit, the largest lead.
- **Subject tokens only**: 4.08 against 4.04, overlapping intervals.
- **Stable Diffusion 3.5 Large**: 4.21 against 4.18, again effectively a tie.

**Interpretability.** For "cyberpunk", both methods rank the same "cyber" and "punk" features first. SRLS's next two are about dystopia and robots, while SAEdit's include one firing on "with". This is one attribute, inspected by hand.

## Critique

**What the paper does well.** Two hand-set knobs become two defined optimizations, and a 25-fold reduction in features (author-computed) at equal or slightly better scores makes edits far easier to inspect.

**Where I would push back.**

- **Selection on the evaluation metric.** The strength is chosen by the judge that then grades the result. All methods get the same treatment, so comparisons are fairer than the absolute numbers, but methods with noisier or peakier score curves benefit more from taking a maximum.
- **No held-out judge for the tuned settings.** Re-scoring the Bayesian-optimized images with a second judge, or with humans, would settle how much of the 3.32 to 3.93 jump is real.
- **Normalization is confounded with sparsity.** Unit latent norm gives different decoded doses. Normalizing $W_d\Delta s$ instead would isolate what feature selection contributes.
- **Is the SAE needed?** By the reduction, the target $\bar d$ already is a steering direction in embedding space. Steering with $\bar d$ directly, normalized and strength-searched, is the obvious baseline that is missing. SAEs buy sparsity and labels, but the scores should show they also buy edit quality.
- **Stated limits.** The authors note dependence on what the SAE captures, some lost background detail, and artifacts on unusual poses.

**What would change my mind.** If a run that matches decoded norms across All, raw $\bar d$, SAEdit and SRLS, with strength search for all four and grading by a different judge, still showed SRLS ahead of raw $\bar d$ by more than the interval width, I would accept that sparse selection improves edits and not only explains them.

Related reading: [Steering With a Feature and Its Neighbors](/blog/paper-reading/ai-interpretability/enhancing-sae-based-steering-via-neighbor-integrated-feature-selection) and [Does Higher Interpretability Imply Better Utility?](/blog/paper-reading/ai-interpretability/does-higher-interpretability-imply-better-utility-a-pairwise-analysis-on-sparse).

## Takeaways you can use

- With contrastive pairs and a linear decoder, pose feature selection as regression onto the mean decoded difference.
- Tune strength per prompt before blaming your feature set.
- Compare steering vectors at equal effect size downstream, and keep the mean difference as a baseline.

## References

- Liu, Z., Xue, X., Sun, W., Qin, S., and Zhang, L. "Sparse Relaxed-Lasso Steering: Automatic Sparse Autoencoder Feature Selection for Precise Image Editing." ICML 2026, PMLR 306:79292-79319. [Proceedings page](https://proceedings.mlr.press/v306/liu26fe.html). [Conference poster page](https://icml.cc/virtual/2026/poster/63749).
- Kamenetsky, R., Dorfman, S., Garibi, D., Paiss, R., Patashnik, O., and Cohen-Or, D. "SAEdit: Token-level control for continuous image editing via Sparse AutoEncoder." [arXiv:2510.05081](https://arxiv.org/abs/2510.05081). The main baseline, as cited by the paper.
