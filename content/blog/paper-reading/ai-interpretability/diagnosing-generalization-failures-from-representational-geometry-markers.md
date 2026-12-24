---
title: "Diagnosing Generalization Failures from Representational Geometry Markers: Reading OOD Risk off the Shape of Class Manifolds"
date: "2026-12-25"
publishDate: "2026-12-25"
description: "How two GLUE manifold measures, effective dimension and effective utility, computed only on in-distribution features, forecast which image classifiers will transfer badly to new classes, and why they beat ID accuracy at picking between pretrained weights."
tags: ["paper-reading", "interpretability", "representation-manifolds", "representational-geometry", "out-of-distribution", "transfer-learning", "manifold-capacity", "glue", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Diagnosing Generalization Failures from Representational Geometry Markers"
  authors: "Chi-Ning Chou, Artem Kirsanov, Yao-Yuan Yang, SueYeon Chung"
  venue: "ICLR 2026 (preprint arXiv 2603.01879v1)"
  url: "https://arxiv.org/abs/2603.01879"
---

> [!tldr]
> - **Claim.** Among image classifiers with nearly identical in-distribution (ID) accuracy, the ones whose penultimate-layer class manifolds are *overcompressed* transfer worse to datasets with entirely new classes. Two numbers carry the signal: effective dimension $D_{\text{eff}}$ and effective utility $\Psi_{\text{eff}}$.
> - **The tool.** GLUE, a manifold-capacity theory from statistical physics that asks how small a random projection can get before the classes stop being linearly separable, then factors that answer into dimension, radius and utility.
> - **The evidence.** Across a sweep of CNNs trained on CIFAR-10 and probed on CIFAR-100 or downsampled ImageNet, $D_{\text{eff}}$ and $\Psi_{\text{eff}}$ correlate with OOD probe accuracy far more consistently than ID accuracy, sparsity, Neural Collapse or numerical rank.
> - **Most surprising.** On 20 torchvision architectures with v1 and v2 weights, where v2 always has higher ImageNet accuracy, geometry predicted that the *older* v1 weights transfer better for 13 of the 14 architectures it gave a verdict on (the prose says 14 of 15; the table shows 13 of 14). Its pairwise calls were right 73.02% of the time, versus 37.22% for "pick the higher ID accuracy".
> - **Where it stops.** The signal is specific to class-level shift. On corrupted images (CIFAR-10C), plain ID test accuracy is the better predictor, and the whole study is correlational.

![Figure 1 from Chou et al. (2026): the three-step diagnostic paradigm of marker design, prognostic discovery and real-world application](/imgs/blogs/diagnosing-generalization-failures-from-representational-geometry-markers-fig1.webp)

The diagram above is the paper's whole research program on one page. The rest of this post unpacks the middle panel, where the geometry lives, and then checks how well the right panel holds up.

## The problem: same accuracy, different futures

Train the same ResNet on CIFAR-10 sixteen times with different learning rates and weight decays. Every run clears 99% training accuracy and lands between 88% and 95% on the test set. By the numbers you normally look at, these are interchangeable models.

Now freeze each one, bolt a fresh linear classifier onto its penultimate layer, and train that classifier on CIFAR-100, whose 100 classes share none of CIFAR-10's. The probe accuracies spread out widely. Some of those "interchangeable" models have learned features that carry over to new objects; others have learned features that only serve the ten classes they were trained on.

That is the failure the paper wants to see coming. It is the everyday version of a hard problem: you download a pretrained backbone, you plan to fine-tune it on your own classes, and the only number on the model card is ImageNet top-1. The paper asks whether something you can compute *from ID data alone* would have told you which backbone to pick.

Instead of reverse-engineering circuits, the authors borrow the logic of medical biomarkers: cholesterol predicted heart disease long before anyone mapped lipid pathways. A marker needs to be cheap and predictive, not explanatory.

## Contributions

1. **A diagnostic framework** in three steps: design candidate markers, discover which ones are prognostic in controlled medium-scale sweeps, then validate them on heterogeneous real-world models.
2. **A head-to-head of marker families** on penultimate-layer features: accuracy and logit scores, low-order statistics (sparsity, covariance, pairwise distance and angle), task-agnostic geometry (participation ratio, Neural Collapse NC1, numerical rank) and task-relevant GLUE geometry.
3. **A prognostic finding**: lower $D_{\text{eff}}$ and lower $\Psi_{\text{eff}}$ on ID class manifolds predict worse OOD linear-probe accuracy across five architecture families, three ResNet depths, two optimizers and two OOD datasets.
4. **A model-selection application** on 20 ImageNet-pretrained torchvision architectures, where geometry beats ID accuracy at predicting which weight release transfers better across nine downstream datasets.

## Method

Everything in the paper is computed from one object: the cloud of penultimate-layer feature vectors that a trained network produces for ID images. Group those vectors by class and each group becomes an *object manifold*, a point cloud in feature space. Every marker in the study is a scalar function of those clouds.

![Figure 2 from Chou et al. (2026): object manifolds, the critical dimension under random projection, the anchor point distribution, and the three effective measures](/imgs/blogs/diagnosing-generalization-failures-from-representational-geometry-markers-fig2.webp)

Panel (a) above is the raw material and panel (d) is the payoff. The sections below climb from the simplest marker to the GLUE measures in panels (b) through (d).

### Markers: what you are allowed to measure

**The problem.** We need a number that depends only on the trained weights and ID data, because at selection time the OOD task is unknown. Train and test accuracy already satisfy that constraint, but they are non-discriminative: in the sweep above they barely move while OOD accuracy swings.

**The setup.** Let $\theta$ be the network's parameters and $\mathcal{D}_{\text{ID}}$ the ID dataset. A *marker* is any function $m(\theta, \mathcal{D}_{\text{ID}}) \in \mathbb{R}$. The features are $z_i \in \mathbb{R}^N$, one $N$-dimensional vector per image (for a ResNet, the output of `avgpool`). With $P$ classes and $M^\mu$ images in class $\mu$, the class-$\mu$ manifold is the set $\{z^\mu_i\}_{i=1}^{M^\mu}$.

The conventional baselines are short to state. Activation sparsity is the fraction of feature entries above a tiny threshold $\varepsilon = 10^{-6}$:

$$
\text{sparsity} = \frac{1}{MN}\sum_{i=1}^{M}\sum_{j=1}^{N} \mathbb{1}\big(|z_{ij}| > \varepsilon\big)
$$

where $M$ is the total number of images and $z_{ij}$ is the $j$-th coordinate of image $i$'s feature vector.

**When it fails.** All of these summarize the *pooled* distribution. None of them asks how each class is shaped relative to the others, which is exactly what a linear readout cares about.

### The baseline marker: participation ratio

**The problem.** We want to know how many independent directions a class manifold actually uses. A class whose 512 feature coordinates all move together is really one-dimensional, no matter how big $N$ is.

**The analogy.** Think of a class's variance as a budget split across principal directions. If the budget is spread evenly over $k$ directions, the class is $k$-dimensional; if one direction takes nearly all of it, the class is close to a line.

**The math.** Let $\lambda^\mu_1, \lambda^\mu_2, \dots$ be the eigenvalues of the covariance matrix of class $\mu$'s features. The participation ratio is

$$
D^\mu_{\text{PR}} = \frac{\left(\sum_i \lambda^\mu_i\right)^2}{\sum_i \left(\lambda^\mu_i\right)^2}
$$

and the paper reports its average over classes. The numerator is the squared total variance; the denominator punishes concentration, because squaring makes one big eigenvalue dominate.

![Two eigenvalue spectra with the same total variance: a spread class with participation ratio 2 and a collapsed class with participation ratio 1](/imgs/blogs/diagnosing-generalization-failures-from-representational-geometry-markers-3.webp)

**Worked example (author-computed).** A class with eigenvalues $(4, 1, 1, 0)$ has total variance ${6}$, so the numerator is ${36}$ and the denominator is ${16+1+1=18}$, giving a PR of ${2.0}$. Squeeze the same total variance into one direction, $(6, 0, 0, 0)$, and the PR drops to ${36/36 = 1.0}$. The figure above shows both spectra side by side.

**When it fails.** PR is task-agnostic. It weighs every point of the class equally and ignores where the *other* classes sit, so it cannot tell harmless within-class wiggle from variation that actually threatens separability.

### GLUE: separability under random projection

**The problem.** We want a dimension-like number that is *tied to linear classification*, the operation a probe performs. The tool is GLUE (Geometry Linked to Untangling Efficiency), from the same group's earlier work on manifold capacity.

**The analogy.** Support vector machines judge separability in the best case: find the single best hyperplane in the full feature space. GLUE judges it on average. It throws away most of the feature space at random, many times, and asks how often the classes are still separable. A well-untangled set of manifolds survives aggressive random compression; a barely separable one falls apart as soon as you drop a few dimensions.

**The mechanism.** Model each class as the convex hull of its feature vectors. Pick a random projection $\Pi$ from $\mathbb{R}^N$ to $\mathbb{R}^{N'}$, and check whether some weight vector $w$ still puts every class on its assigned side of a dichotomy (for example, one class versus the rest). Repeat for many projections to get a probability, then shrink $N'$ until that probability falls through one half.

**The math.** With $y \in \{-1, 1\}^P$ a dichotomy that assigns each manifold $\mathcal{M}^\mu$ a sign, the probability of separability after projection is

$$
p(N') = \Pr_{\Pi:\mathbb{R}^N \to \mathbb{R}^{N'}}\Big[\exists\, w \in \mathbb{R}^{N'} \text{ s.t. } y^\mu \langle w, x^\mu \rangle \ge 0,\ \forall \mu,\ \forall x^\mu \in \mathcal{M}^\mu\Big]
$$

and the critical dimension is the smallest projection that keeps the odds at even:

$$
N_{\text{crit}} = \min_{p(N') \ge 0.5} N', \qquad \alpha = \frac{P}{N_{\text{crit}}}
$$

Here $\alpha$ is the *manifold capacity*, how many classes each dimension can support. Lower $N_{\text{crit}}$ means higher capacity and more separable manifolds.

![Probability of separability against random projection dimension for well-separated and tangled manifolds, with the critical dimension marked where each curve crosses 0.5](/imgs/blogs/diagnosing-generalization-failures-from-representational-geometry-markers-2.webp)

The figure above is an author-drawn illustration of that definition. Both curves rise as the projection keeps more dimensions, and $N_{\text{crit}}$ is read off where each one crosses the dashed 0.5 line: early for well-separated manifolds, late for tangled ones.

**Anchor points.** The key result of GLUE theory is that $N_{\text{crit}}$ has a closed form: an expectation over Gaussian directions $t \sim \mathcal{N}(0, I_N)$ of a max over points on the manifolds. The points that achieve that max are the *anchor points*. They play the role support vectors play in an SVM, and their distribution over the manifold is non-uniform: it concentrates on the points that matter for separation (Figure 2c). Every GLUE measure is an average under this anchor distribution, which is what makes them task-relevant where PR is not.

### The three effective measures

Split each anchor point $s^\mu$ into an *anchor center* $s^\mu_0$, its average over directions, and an *axis* part $s^\mu_1 = s^\mu - s^\mu_0$ that captures within-class variation. By exploiting symmetries in the closed form, GLUE factors the critical dimension into three numbers:

$$
N_{\text{crit}} = \frac{P \cdot D_{\text{eff}}}{\Psi_{\text{eff}} \cdot \left(1 + R_{\text{eff}}^{-2}\right)}
$$

- $D_{\text{eff}} \ge 0$, the **effective dimension**: how many directions the task-relevant within-class variation spans, including how aligned those directions are across classes.
- $R_{\text{eff}} \ge 0$, the **effective radius**: the size of within-class variation relative to the distance of the centers, including how aligned the centers are.
- $\Psi_{\text{eff}} \in [0, 1]$, the **effective utility**: the share of the projection error attributable to within-manifold variation. The paper's gloss is that low $\Psi_{\text{eff}}$ means *inefficient compression*: within-class variability shrank without buying separability.

Read the formula term by term. $N_{\text{crit}}$ falls (manifolds get more separable) when $D_{\text{eff}}$ shrinks, when $R_{\text{eff}}$ shrinks (which makes $R_{\text{eff}}^{-2}$ large), and when $\Psi_{\text{eff}}$ grows.

**Worked example (author-computed).** Take $P = 2$ manifolds with $D_{\text{eff}} = 10$, $R_{\text{eff}} = 1$ and $\Psi_{\text{eff}} = 0.5$. Then $N_{\text{crit}} = (2 \cdot 10) / (0.5 \cdot 2) = 20$. Halve the dimension to $D_{\text{eff}} = 5$ with everything else fixed and $N_{\text{crit}}$ halves to ${10}$: the ID classes just got easier to separate.

**When it fails.** The estimator is not cheap. Each value comes from a quadratic program averaged over random directions, and in practice the authors subsample 50 points per manifold, analyze manifolds pair by pair, and apply a Gaussianization step to guarantee the classes start out linearly separable.

### The intuition: overspecialized features

Here is the twist that makes the paper interesting. By the formula, a *smaller* $D_{\text{eff}}$ makes ID classes *more* separable. Yet the empirical finding is that a smaller $D_{\text{eff}}$ predicts *worse* OOD transfer. There is no contradiction once you separate the two tasks.

![Two panels in feature space: expressive class clouds leave room for a new class, while overcompressed needle-shaped classes are equally separable but a new class smears across them](/imgs/blogs/diagnosing-generalization-failures-from-representational-geometry-markers-1.webp)

The sketch above is my illustration of the paper's reading. Both networks draw the same boundary between the training classes, so ID accuracy matches. The right network got there by squeezing each class onto a few directions that happen to separate *these* ten classes, and the features it discarded are exactly the ones a new class would need. When the hollow new-class points arrive, they have nowhere distinct to land.

The authors connect this to shortcut learning. A model that recognizes cows by the grass around them uses one cheap feature; it classifies training cows perfectly and fails on a beach. Low $D_{\text{eff}}$ says the model relies on a small set of feature modes, and low $\Psi_{\text{eff}}$ says it compressed within-class variety without gaining separability in return. They call GLUE measures *mesoscopic*: between microscopic features like "grass" and the macroscopic outcome of accuracy.

One guardrail matters. Untrained networks also have very high manifold dimension and generalize terribly. The claim only applies among models that have already done meaningful feature learning and reached comparable ID accuracy. Higher dimension is good *conditional on* having learned something.

## Experiments and results

### Prognostic discovery on CIFAR

The controlled sweep trains CNNs from scratch on CIFAR-10: ResNet-18/34/50, VGG-13/16/19 with batch norm, MobileNetV1, EfficientNet-B0 and DenseNet-121. For each architecture and optimizer (SGD with momentum 0.9, or AdamW) there is a 4 by 4 grid of initial learning rate and weight decay, three seeds, 200 epochs and a cosine schedule. Every model reaches over 99% training accuracy and 88% to 95% test accuracy.

OOD performance is linear-probe accuracy on CIFAR-100, or on ImageNet-1k resized to 32 by 32 pixels, with the backbone frozen. Each marker is then correlated with OOD accuracy across the sweep using Pearson $r$, with significance stars from the regression p-value.

![Figure 4 from Chou et al. (2026): Pearson correlation between each ID marker and OOD probe accuracy across architectures, optimizers and OOD datasets](/imgs/blogs/diagnosing-generalization-failures-from-representational-geometry-markers-fig3.webp)

The heatmap above is the core evidence. Read it column by column: ID accuracy and the statistical markers flip sign and lose significance from one setting to the next, while participation ratio, $D_{\text{eff}}$ and $\Psi_{\text{eff}}$ stay strongly and consistently correlated. A few rows, read off the figure:

| Setting (trained on CIFAR-10) | ID test acc | NC1 | Num. rank | PR | $D_{\text{eff}}$ | $R_{\text{eff}}$ | $\Psi_{\text{eff}}$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet-18, SGD, CIFAR-100 | 0.17 | 0.11 | 0.59 | 0.80 | 0.80 | −0.29 | 0.74 |
| VGG-19, SGD, CIFAR-100 | −0.96 | 0.87 | 0.30 | 0.90 | 0.94 | −0.37 | 0.94 |
| ResNet-18, AdamW, CIFAR-100 | 0.76 | 0.41 | 0.82 | 0.77 | 0.90 | −0.93 | 0.87 |
| VGG-19, AdamW, CIFAR-100 | 0.41 | −0.50 | 0.69 | 0.24 | 0.79 | −0.67 | 0.71 |
| VGG-19, SGD, ImageNet OOD | −0.90 | 0.86 | 0.30 | 0.85 | 0.91 | −0.35 | 0.91 |

The VGG-19 rows are the striking ones: ID test accuracy correlates at $r = -0.96$ with OOD accuracy, so within that sweep the *more* accurate models transfer *worse*. $D_{\text{eff}}$ and $\Psi_{\text{eff}}$ are positive in every row, and $R_{\text{eff}}$ is negative, which matches the compression story. Participation ratio is strong in four of these rows but drops to 0.24 for VGG-19 with AdamW. Neural Collapse, numerical rank and the logit scores are weaker or less consistent; numerical rank does well in most settings but breaks in a few, such as VGG-19 with SGD.

Two robustness checks back this up. The same markers computed on the ID *training* set, not just the test set, show similarly strong trends, so the signal lives in the training representations themselves. And the pattern holds when the OOD dataset switches from CIFAR-100 to downsampled ImageNet.

**The negative result.** On CIFAR-10C, where images are corrupted (noise, fog, brightness, pixelation, JPEG) but the labels are unchanged, ID test accuracy is the best predictor, and the geometric markers behave differently across corruption types. The authors read this, rightly, as evidence that the compression signal is specific to *class-level* shift rather than a generic robustness score.

### From marker to model choice

The practical test uses 20 torchvision architectures that ship two weight releases, including RegNets, MobileNets, ResNets, ResNeXts, Wide ResNets, EfficientNets and ViTs. By construction, v2 has higher ImageNet top-1, usually from a stronger training recipe with heavier augmentation and label smoothing. For each pair the authors measure $D_{\text{eff}}$ and $\Psi_{\text{eff}}$ on ImageNet validation features, then evaluate frozen-backbone linear probes on nine datasets: Flowers102, Stanford Cars, Places365, Oxford-IIIT Pets, Food-101, iNaturalist 2018, DTD, FGVC-Aircraft and HAM10000.

![Figure 5 from Chou et al. (2026): OOD transfer of v1 versus v2 ImageNet weights, grouped by which version the geometric markers favored](/imgs/blogs/diagnosing-generalization-failures-from-representational-geometry-markers-fig4.webp)

The decision rule in Appendix D.4 is conservative. With $\text{SE}$ the standard error of each estimate (from 100 random subsamples), the rule predicts that weights $x$ transfer better than weights $y$ only when both gaps clear their combined error bars:

$$
D_{\text{eff}}(x) - D_{\text{eff}}(y) > \text{SE}_{D}(x) + \text{SE}_{D}(y) \quad \text{and} \quad \Psi_{\text{eff}}(x) - \Psi_{\text{eff}}(y) > \text{SE}_{\Psi}(x) + \text{SE}_{\Psi}(y)
$$

Otherwise it abstains. (The paper's wording joins the two conditions with "plus", which I read as a conjunction.)

![An illustrative worked grid of three v1 versus v2 model pairs, showing when the marker gaps exceed their standard errors and which verdict the rule issues](/imgs/blogs/diagnosing-generalization-failures-from-representational-geometry-markers-4.webp)

The grid above walks the rule on made-up numbers. Pair A clears both bars in v1's favor, pair B clears both in v2's favor, and pair C's gaps sit inside the noise, so the rule says nothing. ID accuracy never enters.


```python
def prognose(m1, m2):
    """m = dict(D=mean, D_se=..., Psi=mean, Psi_se=...) for one weight release."""
    def wins(a, b):
        return (a["D"] - b["D"] > a["D_se"] + b["D_se"] and
                a["Psi"] - b["Psi"] > a["Psi_se"] + b["Psi_se"])
    if wins(m1, m2): return "v1"
    if wins(m2, m1): return "v2"
    return None   # abstain: gaps inside the error bars

# accuracy = correct calls / issued calls, over (model, dataset) pairs
```

The headline: the text says geometry favored v1 in 14 architectures, v2 in 1, and abstained on the rest. Over the issued calls it was right on 92 of 126 model-dataset pairs, which is 73.02%. Using ID accuracy as the marker (always pick v2) scored 37.22%. In the Figure 5 table, per-model scores run from 1 of 9 datasets (ViT-H/14) to 8 of 9, with most at 6 to 8. For MobileNetV3-Large, for instance, v1 has $D_{\text{eff}} = 13.07$ and $\Psi_{\text{eff}} = 0.956$ at 74.04% ImageNet accuracy, against 10.06 and 0.924 at 75.27% for v2.

| Predictor of OOD transfer (v1 vs v2) | Pairwise accuracy | Source |
| --- | --- | --- |
| ID ImageNet test accuracy | 37.22% | Section 4 |
| $D_{\text{eff}}$ + $\Psi_{\text{eff}}$ (main rule) | 73.02% (92 / 126) | Section 4 |
| Other single markers and pairs (NC1, PR, numerical rank, within-class distance) | about 56% (PR alone) to 76.77% (best pair) | Appendix D.4, Figure 21 |

![Figure 21 from Chou et al. (2026): OOD prediction accuracy for single geometric markers and for pairs of markers, all compared against ID accuracy](/imgs/blogs/diagnosing-generalization-failures-from-representational-geometry-markers-fig5.webp)

The appendix figure above matters for honesty. Several other markers, including Neural Collapse and participation ratio, do about as well as the main pair, and some pairs do slightly better. The authors say so directly: the point is not that $(D_{\text{eff}}, \Psi_{\text{eff}})$ is optimal, but that manifold geometry in general carries roughly twice the predictive signal of ID accuracy.

**Fine-tuning dynamics.** With full fine-tuning on Flowers102 and Stanford Cars for 50 epochs, v1 and v2 converge to similar final accuracy, as earlier work on pretraining predicts. In the early checkpoints, though, v1 initializations sometimes learn faster. The geometric advantage looks like a better starting point, not a permanent ceiling.

## Critique

**What is strong.** The framing is genuinely useful. "Find a cheap ID number that predicts an expensive OOD outcome" is the right question for model selection, and the study is honest about its scope: it reports the CIFAR-10C negative result, says that other markers do comparably well, and restricts its claim to models with comparable ID accuracy. The controlled sweep plus heterogeneous validation is a sound two-stage design, and the code is released under MIT.

**Inconsistencies in the text.** A careful read turns up a few that a reader should know about:

- **The model count.** The text says 14 v1 verdicts plus 1 v2 verdict, which times 9 datasets would be 135 pairs, but the accuracy is 92 of 126. The Figure 5 table resolves it: it lists 13 models in the v1 block and 1 (WideResNet-50-2) in the v2 block, and 14 times 9 is 126. So the "14 cases" in the prose looks like an off-by-one, and the table, not the text, is the denominator.
- **The range claim.** Appendix D.4 says every marker and pair scored between 62% and 76%, yet participation ratio alone reads at roughly 56% in Figure 21 (my reading of the bar). The best pair, $\Psi_{\text{eff}}$ plus within-class distance, reaches 76.77%.
- **Dataset count.** Appendix A.1 twice refers to "three downstream" OOD datasets while listing nine.
- **ViT.** Appendix D.1 includes Vision Transformers (SWAG linear as v1, SWAG end-to-end as v2), and three ViTs appear in the Figure 5 table, but the architecture list in A.2.2 and the layer table never mention ViT, and SWAG weights are not a recipe upgrade in the same sense as the other v1/v2 pairs.

**The baseline is weaker than it looks.** Since v2 always has higher ID accuracy, "use ID accuracy" means "always pick v2", and 37.22% means v2 won only about 37% of comparisons. If that figure were computed over the same pairs, then "always pick v1" would score about 63% (author-computed). Geometry's 73.02% would then beat a trivial rule by roughly 10 points, not by a factor of two. The paper does not say whether the 37.22% uses the same 126 pairs, so I treat this as an open question rather than a refutation.

**Load-bearing setup choices.** The CIFAR sweep varies only learning rate, weight decay, seed and optimizer; each ImageNet GLUE run uses just 2 of 1,000 classes and 50 points per class (repeated 100 times); and transfer is judged by a frozen linear probe, a gap that full fine-tuning closes.

**Correlation, not cause.** Every result is a correlation across trained models. A third factor, such as recipe strength or how heavily label smoothing was used, could drive both compression and poor transfer. Label smoothing is known to tighten class clusters, and several v2 recipes use it, so "v2 compresses and transfers worse" may partly be "label smoothing does both". An intervention, regularizing toward higher $D_{\text{eff}}$ and checking transfer, would settle it.

**What would change my mind.** If a randomized intervention that raises $D_{\text{eff}}$ and $\Psi_{\text{eff}}$ at fixed ID accuracy left OOD transfer unchanged, I would read the markers as symptoms of the recipe rather than as useful targets. If "always pick the older weights" matched geometry on the same 126 pairs, I would stop calling this a strong selection rule.

## What I would build with this

These are my extrapolations, not the paper's claims.

- **A transfer-risk column on model cards.** Report $D_{\text{eff}}$ and $\Psi_{\text{eff}}$ on a fixed ImageNet subsample next to top-1, with error bars, so practitioners can see compression before downloading.
- **Geometry-aware early stopping.** Track $D_{\text{eff}}$ during pretraining and stop, or fork a checkpoint, before compression sets in while ID accuracy is still rising.
- **The same test on language models.** Treat token-class or concept-class activations in a residual stream as object manifolds and ask whether compression predicts failure on held-out tasks, as the authors themselves suggest.

For neighbouring work in this cluster, see how [layer geometry evolves like a Ricci flow](/blog/paper-reading/ai-interpretability/neural-feature-geometry-evolves-as-discrete-ricci-flow), how [class manifolds can be described as zero sets of polynomials](/blog/paper-reading/ai-interpretability/approximating-latent-manifolds-in-neural-networks-via-vanishing-ideals), and how [training builds a non-normal funnel through the residual stream](/blog/paper-reading/ai-interpretability/dynamics-of-the-transformer-residual-stream-coupling-spectral-geometry-to-networ).

## References

- Chou, C.-N., Kirsanov, A., Yang, Y.-Y., and Chung, S. *Diagnosing Generalization Failures from Representational Geometry Markers.* ICLR 2026. Analysis based on arXiv preprint 2603.01879v1: [https://arxiv.org/abs/2603.01879](https://arxiv.org/abs/2603.01879). Venue page: [https://iclr.cc/virtual/2026/poster/10008547](https://iclr.cc/virtual/2026/poster/10008547).
- Code (MIT): [https://github.com/chung-neuroai-lab/ood-generalization-geometry](https://github.com/chung-neuroai-lab/ood-generalization-geometry).
- Chou et al. (2025a), the GLUE framework, and Chung, Lee and Sompolinsky (2018), *Classification and Geometry of General Perceptual Manifolds*, for the capacity theory behind $N_{\text{crit}}$.
- Papyan, Han and Donoho (2020), *Prevalence of Neural Collapse*, and Masarczyk et al. (2023), *The Tunnel Effect*, for the NC1 and numerical-rank baselines.
