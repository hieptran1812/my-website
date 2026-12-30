---
title: "Local Mechanisms of Compositional Generalization: When a Diffusion Model Can Count Past Its Training Data"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "Why some conditional diffusion models draw seven objects after seeing three and others cannot: local conditional scores, a proof, a patch-model intervention, and a careful read of the numbers."
tags: ["paper-reading", "ai-interpretability", "diffusion-models", "compositional-generalization", "local-scores", "conditional-generation", "disentanglement", "sdxl", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Local Mechanisms of Compositional Generalization in Conditional Diffusion"
  authors: "Arwen Bradley"
  venue: "ICML 2026 (read from arXiv v3)"
  url: "https://arxiv.org/abs/2509.16447"
---

> **TL;DR**
> - A location-conditioned diffusion model trained on images with 1 to 3 objects can sometimes draw 7, and sometimes cannot draw 3 correctly. The paper asks what separates the two.
> - The answer offered is **local conditional scores** (LCS): at each pixel, the model's denoising direction depends only on a few other pixels and a few relevant conditions.
> - A lemma shows this is exactly equivalent to a specific compositional structure of the data distribution, at every noise level.
> - Forcing locality with a patch-based architecture rescues a failing model (maximum count 2 becomes 9 on the paper's lenient metric).
> - The evidence in SDXL is much weaker, and a few details in the tables deserve a second look.

This post reads arXiv version 3 of the paper ([2509.16447](https://arxiv.org/abs/2509.16447)), which I used because it carries the full appendix. The [ICML 2026 poster page](https://icml.cc/virtual/2026/poster/63347) lists a slightly differently worded abstract, so details of the camera-ready may differ.

## The question: can a model compose what it has never seen?

Ask a text-to-image model for "a cat eating sushi with chopsticks" and it often delivers. It is hard to say whether that is real composition, because nobody outside the lab knows the training set. Perhaps it saw many cats eating sushi.

The paper replaces that fuzzy question with a sharp one, called **length generalization**. Train a model on scenes with 1 to 3 objects. Then condition it on 6 or 9 object positions and check whether 6 or 9 objects appear where asked.

The playground is CLEVR, a synthetic dataset of simple 3D shapes on a grey floor, rendered at 128 by 128 pixels. Each object has a position, a shape, a size and a colour. Only one attribute (position or colour) is ever given to the model as a condition.

All the location models start from one architecture, a small EDM2 U-Net with about 124 million trainable weights, and the same images. The first three differ only in how the condition is written down.

| Experiment | Condition format | Which objects are labelled | Result when trained on 1 to 3 objects |
|---|---|---|---|
| 1 | 16 by 16 grid of object counts | all | generalizes, up to 7 |
| 2 | 16 by 16 grid | one random object | fails, up to 2 |
| 3 | list of (x, y) pairs, 10 slots | all | fails, up to 3 |
| 2L | grid, patch-based network | one random object | generalizes, up to 9 |

![Paper Figure 1: CLEVR samples for Experiments 1, 2, 3 and 2L conditioned on 1, 3, 6 and 9 locations](/imgs/blogs/local-mechanisms-of-compositional-generalization-fig1.webp)
*Figure 1 from the paper (Bradley, 2026). Red dots mark requested positions. Experiments 1 and 2L keep placing objects beyond the training range, while 2 and 3 break down.*

A dataset with 1 to 3 objects can be fitted in many ways, and only some extend to 9.

## Background in three ideas

**Score.** A diffusion model removes noise step by step. At each step it needs a direction that says "move the noisy image this way to make it more plausible". That direction is the **score**, the gradient of the log-density, written $\nabla \log p_t(x \mid c)$, where $x$ is the noisy image, $c$ the condition and $t$ the noise level. The [score-based models post](/blog/machine-learning/image-generation/score-based-models-and-the-sde-view) builds this from scratch.

**Local scores.** Earlier work on creativity (Kamb and Ganguli; Niedoba and co-authors) found that denoisers often behave as if each output pixel looked only at a neighbourhood around it. A model like that can stitch patches from different training images into new ones. That work covered unconditional and class-conditional models, not rich conditioning such as positions.

**Projective composition.** Bradley and co-authors earlier proposed a definition of what "correctly composing" several distributions means: each concept controls its own subset of the variables, and the subsets do not overlap. This paper applies that definition inside one conditional model.

The paper shows the last two ideas are one statement seen from two sides.

## Technique 1: conditional projective composition

**The problem.** "The model composes correctly" is too vague to prove anything about. We need a property of the data distribution that, if true, would make adding a fourth condition well defined.

**The analogy.** Think of a wall of separate light switches, each wired to its own lamp. Knowing what one switch does and what another does, you know what flipping both does, even if you never tried it.

**The mechanism.** Assign to each possible condition $j$ a fixed set of pixels $M_j$, with no overlaps between sets. Condition $j$ decides what goes into $M_j$ and nothing else. Pixels controlled by no active condition follow the background distribution, the one with no conditions at all.

![A toy image split into three non-overlapping regions, one per condition, with one pixel in region 2 reading the whole of region 2 and nothing outside it](/imgs/blogs/local-mechanisms-of-compositional-generalization-1.webp)
*Redrawn illustration (mine). In a compositional distribution each active condition owns its region, so a pixel inside region 2 may read all of region 2 (red outline) and condition 2, and nothing else.*

**The math.** A distribution is a conditional projective composition (CPC) if, for every set $J$ of active conditions,

$$
p(x \mid c_J) = p\big(x_{M_J^\complement} \mid \varnothing\big) \prod_{j \in J} p\big(x_{M_j} \mid c_j\big).
$$

Here $c_J$ is the collection of active conditions, $x_{M_j}$ is the image restricted to the pixels in $M_j$, $M_J^\complement$ is every pixel not claimed by an active condition, and $\varnothing$ means "no condition". The product says the regions are statistically independent.

**Why it gives length generalization.** The right-hand side is defined for any $J$, so 9 conditions never seen together still give a valid distribution.

**When it breaks.** The assumption is strong. CLEVR objects can occlude each other and cast shadows, so real CLEVR scenes only satisfy it approximately. The regions are also fixed per condition, independent of what else is present.

## Technique 2: local conditional scores

**The problem.** A network does not store a probability distribution. It outputs scores. So the compositional property needs a translation into something about the network's inputs and outputs.

**The analogy.** A tiler laying one mosaic square consults the neighbouring tiles and the instruction card for that corner, not the rest.

**The mechanism.** For each pixel $i$, pick a set $N_i$ of pixels it may read and a set $L_i(J)$ of active conditions it may read. A score is local conditional if it respects those limits:

$$
s_t[x \mid c_J](i) = \nabla \log p_t\big[x_{N_i} \mid c_{L_i(J)}\big](i), \quad \text{for every pixel } i.
$$

The subscript $t$ is the noise level, and the sets may change with $t$. Despite the name, nothing forces $N_i$ to be a small neighbourhood. "Local" here means sparse.

**The lemma.** A distribution is a CPC with regions $M_j$ if and only if its score is local conditional with these choices:

- if pixel $i$ lies in $M_j$ and condition $j$ is active, then $L_i(J) = \{j\}$ and $N_i = M_j$;
- if pixel $i$ lies in $M_j$ but condition $j$ is inactive, then $L_i(J)$ is empty and $N_i = M_j$;
- background pixels read only the background, with no conditions.

The forward direction is short. Gaussian noise is added independently in each pixel, so a product over disjoint regions stays a product after noising. Taking the log turns the product into a sum, and the gradient with respect to pixel $i$ only touches the one term that contains it.

The reverse direction uses second derivatives. If pixels $i$ and $k$ belong to different regions, the score at $i$ does not depend on $x_k$, so the mixed derivative of the log-density is zero:

$$
\frac{\partial^2 \log p}{\partial x_i \, \partial x_k} = 0 \quad \text{for } i \in M_j,\; k \in M_l,\; j \neq l.
$$

A function whose cross-derivatives vanish splits into a sum of one term per region. Exponentiating gives the product again.

### A worked micro-example

Take two pixels, each its own region. An active condition $j$ makes pixel $j$ cluster around the value 2 (an object). Without the condition it clusters around 0 (floor). Both have unit variance, and we ignore noise for a moment.

The score of a Gaussian points from the current value toward the mean: $-(x - \mu)$. With pixel 1 currently at 0.5 and condition 1 active, the score at pixel 1 is ${1.5}$, pushing toward the object.

Now switch condition 2 on as well. Pixel 1's score is still ${1.5}$, because its term in the sum did not change. That invariance is the whole trick: a score that is right with one condition stays right with two, or nine. With noise of standard deviation $\sigma$ the score shrinks to $-(x-\mu)/(1+\sigma^2)$ and the same argument holds.

## Technique 3: what if the data is only roughly compositional?

Real scenes leak: shadows cross region borders. The appendix defines an approximate CPC, where the conditional of each region given everything else is close to the ideal single-condition conditional, within a KL error $\varepsilon_j$. Inactive regions get their own error $\tilde\varepsilon_j$ and the background gets $\varepsilon_b$. Then

$$
D_{\mathrm{KL}}\big(p(\cdot \mid c_J) \,\|\, \hat p(\cdot \mid c_J)\big) \le \sum_{j \in J} \varepsilon_j + \sum_{j \notin J} \tilde\varepsilon_j + \varepsilon_b,
$$

where $\hat p$ is the exactly compositional distribution whose score is the local one. The proof splits the joint distribution with the chain rule and bounds each factor by its worst case.

A second result says the worst-case dependence between an image and a conditioning variable shrinks as noise is added. So approximately compositional data looks more compositional at high noise. That suggests a model could settle the large layout early in denoising with local conditional rules, then fill in fine detail later.

Two cautions from my reading. First, the bound is on the distance between distributions, not on the difference between scores. A small KL gap does not by itself guarantee small gradient errors, so "approximately the score" is stronger wording than what is proved. Second, the sum includes a term for every inactive region, so it can grow with the number of possible conditions.

## Technique 4: measuring locality in a trained model

**The problem.** The lemma is about distributions. To test a network, we need to see what each output pixel actually depends on.

**Pixel locality.** Take the model's predicted clean image and differentiate one output pixel with respect to every input pixel. The average absolute value forms a heatmap. A tight blob around the target means the pixel is local. The paper also reports the smallest centred square holding 90% of the squared gradient.

**Conditional locality.** Conditions are discrete, so there is no gradient. Instead, remove condition $k$, run the model again, and record how much the output pixel at position $(x, y)$ changes:

$$
I_k(x, y, t) = \big\lVert f_\theta(x_t, t, C)[x,y] - f_\theta(x_t, t, C_{-k})[x,y] \big\rVert_1,
$$

where $f_\theta$ is the denoiser, $C$ the full condition set and $C_{-k}$ the set without condition $k$. The headline metric then asks what share of all this influence lands at each condition's own position $(x_k, y_k)$:

$$
\text{locality} = \frac{\sum_k I_k(x_k, y_k, t)}{\sum_k \sum_{k'} I_k(x_{k'}, y_{k'}, t)}.
$$

With 4 conditions, a perfectly local model scores 1. A model whose conditions affect all four positions equally scores 1/4.

![Two 4 by 4 heatmaps of condition influence at each location, a local model scoring 0.91 and a non-local model scoring 0.25](/imgs/blogs/local-mechanisms-of-compositional-generalization-3.webp)
*Toy numbers (mine) for the conditional locality metric. A bright diagonal means each condition mainly moves the pixel it points at.*

Note what the metric does not see. It samples only at conditioned positions, so influence leaking into empty floor is invisible to it.

## What the CLEVR models show

The heatmaps match the theory. Experiment 1 keeps both pixel and conditional locality at high noise. Experiment 2 is local in pixels but not in conditions. Experiment 3 is local in neither. At low noise all of them drift to ordinary local denoising that barely uses the condition.

![Paper Figure 2: pixel and conditional locality heatmaps over timesteps, and a scatter of length generalization against conditioner locality](/imgs/blogs/local-mechanisms-of-compositional-generalization-fig2.webp)
*Figure 2 from the paper. Left: heatmaps are pixel dependence, cross brightness is condition dependence. Right: models that extrapolate further tend to be more conditionally local.*

The right panel plots many model variants, each at early, middle and late checkpoints. The x-axis is how far beyond training a model gets, for example +4 for "trained on up to 3, reaches 7". Points near zero generalization have locality mostly below 0.5, and points at +2 or more sit around 0.7 to 0.95.

This correlation spans models that differ in data and labelling, so it only motivates the next experiment.

## Technique 5: the causal intervention

**The idea.** If locality causes generalization, then forcing locality onto a failing model should fix it. This is the logic of any intervention: change the suspected cause and hold the rest.

**The mechanism of Experiment 2L.** Lay a 16 by 16 grid over the image, so each cell is 8 pixels wide. For each cell, cut a patch of $M = (2k+1) \times 8$ pixels around it. With neighbourhood radius $k = 2$, the patch is 40 pixels wide.

The patch network sees only the labels inside its 5 by 5 window, plus the patch's absolute position. It denoises the patch, and only the central 8 by 8 cell is copied back. Every denoising step therefore runs 256 patch problems.

![A 16 by 16 grid with a 5 by 5 patch highlighted, showing which object labels the patch can see and the centre cell that is kept](/imgs/blogs/local-mechanisms-of-compositional-generalization-2.webp)
*Redrawn from the description in Appendix E.3. Labels outside the window cannot influence the centre cell, by construction.*

Training samples one patch with at least one label and one patch with none from each image. Data and labelling are the same as Experiment 2.

**The result.** Trained on 1 to 3 objects, the maximum count rises from 2 to 9. Trained on images with a single object, the ordinary network always draws exactly one object, while the patch network reaches 5, with some objects merging.

The author also runs a useful control. Setting $k = 8$, which makes patches as large as the image, brings the Experiment 2 failure back. That isolates the window size from the rest of the patch pipeline. A matching local version of Experiment 3, called 3L, lifts its maximum from 3 to 9, though it places objects inaccurately even inside the training range.

### What happens inside a patch

Here is a detail worth working out, which the paper does not discuss. Under single-object labelling, a training patch contains at most one label. At test time, nearby requested positions can put several labels in one window.

The appendix lists 12 locations for the location experiments, all between 0.25 and 0.65 of the image width, a central square about 51 pixels across. I assumed the first $K$ of that list are used at test time (the paper does not say) and counted labels per window. This is author-computed.

| Requested objects | Windows containing a label | Windows containing 2 or more | Most labels in one window |
|---|---|---|---|
| 3 | 75 | 0 | 1 |
| 6 | 108 | 42 | 2 |
| 9 | 116 | 73 | 4 |

So the patch network still has to handle inputs it never trained on, such as four labels in one window. The architecture does not remove the need to compose. It shrinks the composition to a small window where simple rules like "draw at each marked cell" are more likely to carry over. That explanation is mine and is not tested.

## The numbers behind "up to 9"

The maximum count, $K_{\max}$, comes from a ResNet-18 counter (99.74% test accuracy) on 1024 samples. A count $K$ "succeeds" if the model generates $K$ objects at least 50% of the time and at least $K-2$ objects at least 90% of the time. $K_{\max}$ is the largest value such that every smaller count also succeeds. The paper calls this metric intentionally generous.

![Paper Table 2: classifier object counts for every experiment at its maximum length](/imgs/blogs/local-mechanisms-of-compositional-generalization-fig3.webp)
*Table 2 from the paper. Each row lists, out of 1024 samples at the listed $K_{\max}$, how many images had each object count.*

The full table is more informative than the headline. I turned the rows into two rates, exactly $K$ objects and at least $K$ objects (author-computed).

![Grouped bars of exactly K and at least K success rates for six rows of Table 2 with a 50 percent threshold line](/imgs/blogs/local-mechanisms-of-compositional-generalization-4.webp)
*Author-computed from Table 2. The strict and lenient readings differ a lot for some rows, and the 3L row sits below the 50% line either way.*

Three things stand out.

- **"At least" is the reading that fits.** Experiment 2 at $K=2$ gives exactly 2 objects in only 37.8% of samples, but at least 2 in 66.6%. Only the lenient reading passes the 50% bar.
- **Experiment 2L at 9 is loose.** Exactly 9 objects appear in 34.3% of samples (351 of 1024). Compare Experiment 1 at 7, with 78.9% exact.
- **Experiment 3L at 9 appears not to pass.** Its counts for 9 and 10 objects are 228 and 214, which is 43.2% combined. That is below the stated 50% threshold, yet the reported $K_{\max}$ is 9.

There is also a small inconsistency in the table itself. Its caption says the columns count objects at the conditioned locations, but rows with 9 requested positions have entries in the column for 10. Appendix E.2 says the classifier counts all objects, which explains it. The paper itself warns that Experiment 2's maximum may be overestimated for this reason.

The direction of the result stands, since the gap between Experiment 2 and 2L is large on any reading. The exact maxima are soft.

## Color conditioning

A second CLEVR variant conditions on which colours appear, not where. Colour has no fixed pixel region, so pixel-space composition is unlikely to hold. Trained on 1 to 5 objects, the model still reaches 7 colours.

The evidence is thinner here. Counts were made by hand over 64 samples, and the success bar was lowered to 25%. At 7 colours, exactly 16 of 64 samples succeed, right on the threshold. All 64 show at least 5 correct colours.

## Technique 6: feature-space composition and the SDXL probe

**The problem.** Style and content share every pixel. "A watercolor of a cat" cannot be split into a watercolor region and a cat region.

**The idea.** Maybe the regions exist after a change of coordinates. If an invertible map $A$ sends images to features $z = A(x)$, and the composition property holds for $z$, then the lemma applies there. The appendix is candid that sampling this way would need a noise-dependent map and its inverse, which is much more to learn.

**A testable symptom.** If each condition only moves its own block of features, then the shifts caused by different conditions cannot overlap. Define $d_i$ as the average change in the high-noise score when condition $c_i$ is added to pure noise. Then

$$
d_i^\top d_j = 0 \quad \text{for all } i \neq j.
$$

Disjoint supports give a zero dot product. The reverse is not true, so this is necessary but not sufficient.

**The probe.** The author takes hidden activations from the transformer blocks of SDXL for 24 prompts (8 animals, 7 art styles, 6 foods, 3 accessories) with 10 seeds each. The empty-prompt activations are subtracted and cosine similarities compared. Within a category they average 0.41 to 0.47, between categories 0.27 to 0.33, a ratio of 1.4 to 1.6.

![Paper Figure 5: within and between category cosine similarity, per-layer disentanglement ratio, and similarity heatmaps](/imgs/blogs/local-mechanisms-of-compositional-generalization-fig4.webp)
*Figure 5 (upper part) from the paper. Hidden activations show block structure by category, with the ratio peaking near the U-Net bottleneck.*

Here is where I part company with the reading of this as support for the theory. The lemma predicts zero cosine for every pair of different conditions, same category or not. The observed values are far from zero.

![Three arrow pairs showing the predicted 90 degree angle against the narrower angles measured between and within categories](/imgs/blogs/local-mechanisms-of-compositional-generalization-5.webp)
*My translation of cosines into angles, using midpoints of the reported ranges: the lemma needs right angles, and the measured shifts are roughly 64 to 73 degrees apart.*

A within-to-between ratio shows that activations group by meaning. Many representations do that without any disjoint-subspace structure. The lemma is also about scores, while the probe measures internal activations.

The comparison with output space is narrow too. The paper reports ratios of 1.42 for pixel space and 1.31 for latent space, against 1.4 to 1.6 for features. Reading the per-layer bar chart by eye, some early layers sit near 1.0 to 1.1, below both baselines.

For pixel space, the SDXL result is clearly negative. With the prompt "a horse in the middle, a dog on the left, and a cat on the right", pixel gradients are local, especially at low noise. But removing any one word has nearly the same effect at different image positions, and SDXL rarely places all three animals correctly.

A smaller check on a Matryoshka diffusion model with a searchable training set reports ratios of 1.49 to 1.68 and some plausible samples for unseen prompts.

## Critique

**What is solid.** The equivalence in the lemma is clean and useful. It turns "composes well" into a property you can probe in a network. The CLEVR intervention, with its large-patch control, is the strongest evidence in the paper.

**What is weaker than it looks.**

- The patch model changes more than locality: it adds absolute position and balances training between labelled and empty patches. The $k=8$ control covers much of this, but I found no table of numbers for it.
- I found no error bars or repeated training seeds for the maximum counts.
- The listed locations sit in a small central region, so results for other layouts are not shown.
- Experiment 3 is non-local in pixels too, so it does not cleanly separate the two kinds of locality.
- The theory assumes fixed, disjoint regions per condition. Text prompts, where "red" must bind to "cube", do not have that form.

**What would change my mind.** I would treat locality as close to necessary, not just sufficient, if a large sweep of models that generalize turned up none with clearly non-local conditional scores. I would accept the SDXL claim if off-diagonal cosines fell close to zero in some layer, and if that layer's values predicted which prompt pairs compose correctly. I would doubt the causal story if a global network with the same patch-balanced sampling also generalized.

**For interpretability work.** The ablation-influence metric is cheap and applies to any conditional generator. It asks a mechanistic question, what does this output depend on, rather than what can be decoded from it. Related work on this site looks at [circuits for spatial relations in diffusion transformers](/blog/paper-reading/computer-vision/circuit-mechanisms-for-spatial-relation-generation-in-diffusion-transformers). The [classifier-free guidance](/blog/machine-learning/image-generation/classifier-free-guidance) post uses the same conditional minus unconditional difference, though this paper samples its CLEVR models with no guidance at all.

## Practical takeaways

1. Condition format matters: a labelled spatial grid generalized, a list of coordinates did not.
2. A locality bias (patching, layout constraints) is worth trying for spatial conditions, on toy-setting evidence.
3. Read count distributions, not only maximum counts.

## References

- Arwen Bradley. *Local Mechanisms of Compositional Generalization in Conditional Diffusion.* arXiv:2509.16447v3, 2026. [https://arxiv.org/abs/2509.16447](https://arxiv.org/abs/2509.16447). ICML 2026 poster: [https://icml.cc/virtual/2026/poster/63347](https://icml.cc/virtual/2026/poster/63347).
- Bradley, Nakkiran, Berthelot, Thornton, Susskind. *Mechanisms of Projective Composition of Diffusion Models.* arXiv:2502.04549, 2025.
- Kamb and Ganguli. *An Analytic Theory of Creativity in Convolutional Diffusion Models.* arXiv:2412.20292, 2024.
- Niedoba, Zwartsenberg, Murphy, Wood. *Towards a Mechanistic Explanation of Diffusion Model Generalization.* arXiv:2411.19339, 2024.
