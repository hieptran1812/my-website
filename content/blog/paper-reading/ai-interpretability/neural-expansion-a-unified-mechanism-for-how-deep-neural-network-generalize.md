---
title: "Neural Expansion: Reading Generalization Off the Rays Around Each Training Point"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How the Neural Expansion paper explains a single test prediction through generalization intervals, ray coverage and the singular values of the input Jacobian, what its four theorems actually guarantee, and where the evidence is thinner than the framing."
tags: ["paper-reading", "neural-expansion", "generalization-interval", "ray-coverage", "jacobian-svd", "generalization", "adversarial-robustness", "interpretability", "input-space-geometry", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/neural-expansion-a-unified-mechanism-for-how-deep-neural-network-generalize-fig2.webp"
excerpt: "Walk in a straight line from a training image and count how far you get before the network changes its mind. Neural Expansion argues that those distances, measured along the singular directions of the Jacobian, grow during training and explain why a specific test input lands in a specific class."
paper:
  title: "Neural Expansion: A Unified Mechanism for How Deep Neural Networks Generalize"
  authors: "Chashi Mahiul Islam, Samuel Jacob Chacko, Mao Nishino, Canlin Zhang, Xiuwen Liu"
  venue: "NeurIPS 2026 (poster); read from arXiv 2610.23716v1"
  url: "https://arxiv.org/abs/2610.23716"
---

> [!tldr]
> **Claim.** A trained classifier carves out, around every training point, long straight corridors in input space along which its prediction does not change. The length of the corridor in a given direction is the *generalization interval* (GI). The union of corridors is the point's *ray coverage*. Training grows these corridors, mostly along directions where the penultimate-layer Jacobian has tiny singular values, and a test point gets class $c$ because it sits inside the coverage of class-$c$ training points.
>
> **Why it matters.** Margin, PAC-Bayes and NTK theories say whether a network generalizes on average. This paper tries to say why *this* test image got *this* label, using quantities you can compute on a real network.
>
> **Most surprising result.** Trained same-class coverage is 89 to 96% while trained different-class coverage is 0.3 to 1.2%, and an auxiliary loss that shrinks coverage drops MNIST test accuracy by 12.2 points.
>
> **Where it is weak.** Coverage is always measured toward the *predicted* class, which makes "misclassified points are covered too" close to built in. The theorems rest on a residual bound $\delta$ that is assumed, not measured, and most experiments are MNIST MLPs.

I read the arXiv version (2610.23716v1, the camera-ready preprint marked "Accepted at NeurIPS 2026"), since the venue page links no separate PDF. All numbers below come from that version unless I label them as my own.

## The question the paper asks

Classical generalization theory answers a population question: will test error track training error? The paper wants a per-sample answer: why did this particular "6" get labelled 6?

The proposed answer is geometric and local. Stand on a training point, pick a direction, and walk. At some distance the network's argmax flips. If a test point lies closer to some training point of class $c$ than that flip distance, along the straight line between them, the network has no choice but to call it $c$. Generalization, on this view, is the growth of those straight-line safe zones during training.

## Generalization intervals and ray coverage

**The problem.** Margin, the gap between the top logit and the runner-up, says how confident a prediction is, but not how far you can move before it changes, and certainly not in which direction.

**The idea.** A margin is a single number per point. A GI is a function of direction: the same image can be fragile toward one pixel pattern and nearly unbreakable toward another.

**The math.** Let $f:\mathbb{R}^d \to \mathbb{R}^c$ output logits for $c$ classes, $x_0$ be an input with class $y$, and $d$ a direction vector. Definition 1 of the paper:

$$
\mathrm{GI}(f, x_0, d) = \sup\Big\{a > 0 \;\Big|\; f^y(x_0 + t d) > \max_{i \neq y} f^i(x_0 + t d)\ \text{for all}\ t \in [0, a]\Big\}
$$

Here $f^i$ is the $i$-th logit and $t$ is the step along the ray. The GI is the first exit time from class $y$. Because the definition requires the class to hold for *every* $t$ up to $a$, a ray that briefly leaves and re-enters class $y$ stops at the first exit.

Ray coverage (Definition 2) collects every point that lies within its own direction's GI:

$$
\mathrm{RC}(x_0) = \Big\{x \;:\; \mathrm{GI}\Big(f, x_0, \tfrac{x - x_0}{\lVert x - x_0 \rVert}\Big) \ge \lVert x - x_0 \rVert\Big\}
$$

This set is star-shaped around $x_0$ by construction: every point in it can be joined to $x_0$ by a segment that never leaves class $y$.

![A training point with rays of different lengths stopping at a curvy decision boundary; the union of rays is shaded as ray coverage, with one covered test point and one outside](/imgs/blogs/neural-expansion-a-unified-mechanism-for-how-deep-neural-network-generalize-1.webp)

**How it is measured.** In practice the paper uses the unnormalized train-to-test difference $v = x_{\text{test}} - x_i$ as the direction and steps along $x_i + \epsilon v$ with a step of 0.001 to 0.01 until the class flips or $\epsilon$ reaches 3.0. Under this convention $\epsilon = 1$ lands exactly on the test point, so "GI at least 1" means "the test point is covered". The per-test-point score (Appendix E, Equation 8) is

$$
\mathrm{Coverage}(x_{\text{test}}) = \frac{1}{\lvert S_p \rvert} \sum_{x_i \in S_p} \mathbb{1}\big[\mathrm{GI}(f, x_i, x_{\text{test}} - x_i) \ge 1\big]
$$

where $S_p$ is the set of training samples of the predicted class. It is the fraction of predicted-class training points whose coverage contains the test point.

**Tiny example.** Say a test "6" and 6,000 training sixes. If the straight segment from 5,300 of them to the test image never changes class, coverage is 5,300 / 6,000, about 88%. Figure 3 of the paper calls a test point covered if at least 1% of training points of its class reach it.

**When it fails.** The GI is a one-dimensional probe: a segment that stays in class says nothing about its neighbourhood. The "orthogonal tube" test (Appendix F.3, below) addresses this.

## Where the long corridors come from: the Jacobian spectrum

**The problem.** There are $d$ directions to probe (784 for MNIST, 3,072 for CIFAR-10). Which ones matter?

**The mechanism.** Split the classifier as $f(x) = W\phi(x)$, where $\phi:\mathbb{R}^d \to \mathbb{R}^m$ maps the input to the penultimate representation and $W \in \mathbb{R}^{c \times m}$ is the final linear layer. Take the Jacobian of the representation and decompose it:

$$
J_\phi(x) = U \Sigma V^\top = \sum_{i=1}^{\min(m,d)} \sigma_i\, u_i v_i^\top
$$

The right singular vectors $v_i \in \mathbb{R}^d$ are input-space directions, the left singular vectors $u_i \in \mathbb{R}^m$ are representation-space directions, and $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$ say how much a unit step along $v_i$ moves the representation. A large $\sigma_i$ is a direction the network is sensitive to. A tiny $\sigma_i$ is a direction it ignores.

The empirical observation that powers the paper: in trained networks almost all singular values are near zero. For a CIFAR-10 network the authors report that only 10 to 15 singular values are "significantly non-zero" and over 99.5% of the spectrum is effectively zero (Section 3.1). If the network barely reacts to a direction, you can walk a long way along it before anything flips.

![Few large singular values and a long near-zero tail, with the GI lower bound rising as the singular value falls](/imgs/blogs/neural-expansion-a-unified-mechanism-for-how-deep-neural-network-generalize-2.webp)

The authors call the high-$\sigma$ block an "information space" and the low-$\sigma$ block a "nuisance space" (Appendix C). They also call low-$\sigma$ directions "low-curvature", which is loose: a Jacobian singular value is a first-derivative sensitivity, not a curvature.

## Theorem 1: margin over sensitivity

**The problem.** Link the GI to things you can compute at a single point.

**The mechanism.** Write the exact first-order expansion along a ray with a remainder, $f(x_0 + \epsilon d) = f(x_0) + \epsilon J_f(x_0) d + R(x_0, \epsilon, d)$, and assume the remainder is bounded, $\lVert R \rVert_1 \lt \delta$. At the first boundary hit the true-class logit ties some wrong-class logit. Solving that tie for $\epsilon$ and using the triangle inequality twice gives Theorem 1:

$$
\mathrm{GI}(f, x_0, d) \;\ge\; \frac{q_0 - \delta}{\lVert J_f(x_0)\, d \rVert_1}
$$

where $q_0 = f^y(x_0) - \max_{i \ne y} f^i(x_0)$ is the margin and $J_f$ is the input-to-logit Jacobian. A big margin and a small directional derivative both buy you distance. The theorem also needs a technical "inhomogeneous directional derivative" assumption, that the $y$-th entry of $J_f(x_0)d$ differs from every other entry, so the tie equation can be solved.

**When it fails.** The bound is only as good as $\delta$. Appendix D.1 is candid: the identity holds for any differentiable $f$, all nonlinearity is pushed into $R$, and a larger residual simply weakens the bound. It does not invalidate it, but it can make it vacuous. The paper never reports a measured $\delta$ for a real ray.

## Theorem 2: the bound per singular direction

Plug $d = v_i$ into Theorem 1. The chain rule gives $J_f = W J_\phi$, the SVD gives $J_\phi v_i = \sigma_i u_i$, Cauchy-Schwarz turns the $\ell_1$ norm into $\sqrt{c}$ times an $\ell_2$ norm, and the operator norm caps $\lVert W u_i \rVert_2$. The result (Theorem 2):

$$
\mathrm{GI}(f, x_0, v_i) \;\ge\; \frac{q_0 - \delta}{\sqrt{c}\, \lVert W \rVert_{\mathrm{op}}\, \sigma_i}
$$

with $\lVert W \rVert_{\mathrm{op}}$ the largest singular value of the classifier head. The point the authors stress: the spectrally normalized margin bound of Bartlett et al. (2017) is one number for all directions, whereas this bound is per direction, and it blows up as $\sigma_i \to 0$. Spectral margin theory sees only the sensitive directions; GI also speaks about the invariant ones.

![A worked grid plugging margin, residual, class count and classifier norm into the Theorem 2 bound for four singular values](/imgs/blogs/neural-expansion-a-unified-mechanism-for-how-deep-neural-network-generalize-3.webp)

**Worked example (author-computed, not from the paper).** Take $q_0 = 2.5$ (close to the mean training margin of 2.48 the authors measured in Appendix H), $\delta = 0.5$, $c = 10$, $\lVert W \rVert_{\mathrm{op}} = 2$. The numerator is ${2.0}$ and $\sqrt{10} \cdot 2 \approx 6.32$. Then:

| $\sigma_i$ | denominator | guaranteed GI |
| --- | --- | --- |
| 1 | 6.32 | 0.32 |
| 0.1 | 0.632 | 3.2 |
| 0.01 | 0.0632 | 32 |
| 0.001 | 0.00632 | 316 |

Every tenfold drop in sensitivity buys a tenfold longer guarantee. The catch hides in the last row: a ray of length 316 in a normalized image space leaves the data range entirely, and the assumption that the residual stays under 0.5 along all of it is not credible. The bound's divergence at $\sigma_i = 0$ is a property of the linearization, not a promise about the network.

## Theorems 3 and 4: sharpness and adversarial radius

Two shorter results tie the framework to existing literatures.

**Theorem 3 (input-loss gradient).** For cross-entropy $L(x) = -\log \mathrm{softmax}_y(f(x))$, the gradient of the loss with respect to the logits has $\ell_2$ norm at most $\sqrt{2}$, so

$$
\lVert \nabla_x L(x_0) \rVert_2 \;\le\; \sqrt{2}\, \lVert W \rVert_{\mathrm{op}}\, \sigma_1
$$

The top singular value that shortens the GI also caps input-space loss steepness. The authors link this to flat minima (Keskar et al., 2017), but flat minima live in *parameter* space and Theorem 3 is about *input* space.

**Theorem 4 (adversarial radius).** Any perturbation $\Delta$ that flips the class must be at least as long as the shortest GI over unit directions, $\lVert \Delta \rVert_2 \ge \min_{\lVert d \rVert = 1} \mathrm{GI}(f, x_0, d)$. That half is nearly a restatement of the definition. Combining with Theorem 2 gives $\lVert \Delta \rVert_2 \ge (q_0 - \delta) / (\sqrt{c}\,\lVert W \rVert_{\mathrm{op}}\,\sigma_1)$, a certified-radius flavour bound in observable quantities. One quiet requirement: this needs one $\delta$ that holds uniformly over every direction, which is stronger than the per-ray assumption of Theorem 1.

## Does coverage actually grow? The training experiments

The default testbed is an MNIST MLP (784 to 1024 to 512 to 10, ReLU, batch norm, SGD). Singular-vector directions are scaled by 56.0, the largest possible distance in the normalized 784-dimensional MNIST input space, so GIs along them are in comparable units.

![Figure 1 from Islam et al. (2026): over 10 epochs, mean train-pair GI and the share above 1.0 rise (left), and GIs along singular directions (middle) grow faster than along random directions (right)](/imgs/blogs/neural-expansion-a-unified-mechanism-for-how-deep-neural-network-generalize-fig1.webp)

Over 10 epochs (Appendix B), mean GI between same-class training pairs goes from 0.76 to 1.24 and the share above 1.0 from 39% to 82%, while test accuracy climbs from 86.2% to 91.7%. Mean GI and test accuracy correlate at Pearson $r = 0.99$ across epochs. Along singular directions, mean GI rises from 0.53 to 1.18, versus 0.40 to 0.82 along random unit-normalized Gaussian directions. In relative terms (Figure 7) both grow about 500% through epoch 3, then the singular directions pull ahead, 1,220% versus 940% by epoch 10.

A 0.99 correlation over ten checkpoints is weaker than it sounds, since nearly every monotone training statistic tracks early test accuracy. The anisotropy is the interesting part.

![Figure 2 from Islam et al. (2026): (a) GI per singular direction at epoch 1 versus epoch 50; (b) how far a linear approximation stays faithful along each direction, before and after training, with the singular values on a log axis](/imgs/blogs/neural-expansion-a-unified-mechanism-for-how-deep-neural-network-generalize-fig2.webp)

Figure 2a is the paper's clearest picture. Early in training GIs are flat at about 7 across singular directions. After training they *shrink* along the high-$\sigma$ directions and *grow* along the low-$\sigma$ ones, with the average rising to 11.5. There are exactly 512 non-zero singular values, the width of the representation layer, and the remaining directions are in the null space. Training sharpens the split between a few fragile directions and many robust ones.

Figure 2b measures how far the linearization stays faithful (cosine similarity at least 0.95). Untrained, that distance is 0.2 to 0.4 everywhere; trained, it rises from about 0.4 to about 1.2 with singular-vector index. The longest-GI directions are also the most linear, where Theorem 1 is closest to tight.

Appendix N attributes the anisotropy to two forces: margin growth in the numerator (Lyu and Li, 2020, show a smoothed margin rises under gradient descent), and tail singular values shrinking further while a few top ones grow. Because $\partial B_i / \partial \sigma_i \propto -1/\sigma_i^2$, equal shrinkage helps small-$\sigma$ directions most. The authors say plainly that a proof of per-direction decay is open.

## The intervention experiment

Post-hoc correlation is the weakest kind of evidence for a mechanism, so Section 5.2 intervenes. Each training input $x$ gets a random unit direction $u$ and a perturbation of size ${0.08}\lVert x \rVert_2$ (about 2.0 to 2.2 in their normalized space). A hinge loss with target margin $\tau = 2.5$ acts on the perturbed point:

- **Expand:** $L = \mathrm{CE} + \lambda\, \mathrm{ReLU}(\tau - \mathrm{margin}(x + \varepsilon u))$, pushing the perturbed point to stay correct.
- **Restrict:** $L = \mathrm{CE} + \lambda\, \mathrm{ReLU}(\mathrm{margin}(x + \varepsilon u) + \tau)$, pushing it to be confidently wrong while cross-entropy keeps $x$ itself correct.
- **Control:** cross-entropy only.

![Grouped bars of test accuracy for control, expand and restrict on MNIST MLP and Fashion-MNIST CNN, with ray coverage noted per bar](/imgs/blogs/neural-expansion-a-unified-mechanism-for-how-deep-neural-network-generalize-4.webp)

| Model | Condition | Test acc. (%) | Mean GI | Ray coverage (%) |
| --- | --- | --- | --- | --- |
| MNIST MLP | Control | 87.38 ± 0.08 | 1.872 | 78.33 |
| MNIST MLP | Expand | 89.04 ± 0.08 | 1.943 | 81.17 |
| MNIST MLP | Restrict | 75.18 ± 1.18 | 1.498 | 60.67 |
| Fashion-MNIST CNN | Control | 85.27 ± 0.18 | 2.005 | 73.83 |
| Fashion-MNIST CNN | Expand | 86.37 ± 0.29 | 2.037 | 74.33 |
| Fashion-MNIST CNN | Restrict | 77.86 ± 1.29 | 1.492 | 54.33 |

Restriction costs 12.2 points on MNIST (p = 0.003) and 7.4 on Fashion-MNIST (p about 0.008). Expansion gains 1.7 and 1.1 points. The paper backs this with a clean little derivation (Appendix H.1): under a *no-re-entry* assumption, that along each ray the model predicts the original class up to the GI and never again after, population error is the probability mass beyond the GI boundaries, so pointwise larger GIs can only lower error. The authors also give a counterexample showing the claim fails without no-re-entry, which I appreciated.

Two cautions. First, the restrict arm's *training* accuracy (73.9%) is nearly as low as its test accuracy (75.2%), so "restrict" is a general learning handicap and the drop does not isolate coverage from plain underfitting. Second, the Fashion-MNIST expand arm moves coverage from 73.83% to 74.33%, inside one standard deviation of 0.58, so on that architecture the accuracy gain is not clearly mediated by coverage. A control accuracy of 87.4% for an MNIST MLP also signals short, untuned runs.

## Test-time classification through coverage

Now the per-sample claim. For each test point, compute coverage from the training points of its predicted class.

![Figure 3 from Islam et al. (2026): box plots of the share of training points whose ray reaches the test point, for correct and misclassified test samples across MNIST, CIFAR-10 and ImageNette models](/imgs/blogs/neural-expansion-a-unified-mechanism-for-how-deep-neural-network-generalize-fig3.webp)

Coverage is high for both correct and misclassified samples across MLPs, CNNs and ViTs. The paper reads this as class-level geometry rather than instance memorization: a misclassified point sits in the wrong class's corridors.

The control that makes this more than a tautology is Appendix F.1, a 2×2 design of untrained versus trained network and same-class versus different-class rays:

| Model | Untrained, same | Untrained, diff. | Trained, same | Trained, diff. |
| --- | --- | --- | --- | --- |
| MLP, MNIST | 46.8% | 30.6% | 88.9% | 1.2% |
| CNN, MNIST | 35.6% | 42.7% | 96.3% | 0.3% |
| CNN, Fashion-MNIST | 32.3% | 34.6% | 88.5% | 1.0% |

Training lifts same-class coverage and collapses different-class coverage by about two orders of magnitude ($p \lt 10^{-11}$). Across 5 seeds the trained MNIST MLP lands at 88.91% with a standard deviation of 0.07 (Appendix F.2). The orthogonal tube test (Appendix F.3) samples 20 directions perpendicular to 100 covered rays at 5 points each; the median stable radius is 1.39 times the ray length on an MNIST CNN and 1.01 times on Fashion-MNIST. So covered rays sit inside fat same-class regions, not on thin threads.

## The hard cases: random labels, long tails, adversarial inputs

**Random labels.** With shuffled labels, coverage falls to 17 to 24% versus above 80% with real labels, but stays above zero (Table 7): memorization also runs through corridors, just sparser ones.

**Long tails.** On MNIST-LT2 (imbalance 78.6:1), frequent classes absorb rare-class test points; the head classes' corridors spread and swallow the tail.

**Adversarial examples.** For CW, IFGSM and PGD attacks, coverage toward the predicted class stays high on MNIST and moderate on CIFAR-10, whether or not the attack succeeded.

![Figure 5 from Islam et al. (2026): heatmap of the share of adversarial examples with GI above 1 toward training points of the predicted class, by model and attack, split by whether the attack failed (correct) or succeeded (wrong)](/imgs/blogs/neural-expansion-a-unified-mechanism-for-how-deep-neural-network-generalize-fig4.webp)

(The heatmap's title is clipped in the source PDF itself.) Successful attacks on the MNIST MLP land at 91.2 to 94.5% coverage of the new class; on the CIFAR-10 ResNet-20 at 39.6 to 58.1%. On ImageNette with ViT-B, failed attacks show only 15.8 to 19.6%, and successful ones could not be scored because their predictions left the 10-class subset for the full 1,000-class label space. The authors' picture: an attack hops from one class's corridor into another's.

Why are adversarial perturbations so small compared with the distance between natural images? Appendix I.3 answers with the singular directions.

![Figure 10 from Islam et al. (2026): cumulative share of the loss gradient (blue) and of natural image-to-image differences (orange) captured by the top-k right singular vectors](/imgs/blogs/neural-expansion-a-unified-mechanism-for-how-deep-neural-network-generalize-fig5.webp)

The loss gradient puts 80 to 95% of its mass in the top 5 singular directions, while natural image differences put only 20 to 40% there. An attack spends its whole budget on the handful of directions with the shortest GIs; natural variation spreads across the long, safe tail. This is the paper's most convincing link between spectrum and behaviour.

## What transfers and what may not

Every coverage experiment runs on one A5000 in under two hours (Table 2). What may not transfer: low-resolution images where straight lines between samples stay near the data, 10-class problems, and heavily subsampled ImageNette (20 test against 100 training samples per class). The authors note GI search is expensive in high dimension and classification-only.

## Critique

**What is strong.** The definitions are crisp and computable, and the theorems are simple, correct per-direction refinements of spectral margin bounds. The paper runs the controls a skeptic wants: untrained networks, wrong-class rays, seeds, optimizers, orthogonal tubes, and a counterexample to its own claim without no-re-entry.

**The circularity worry.** Coverage is computed toward the *predicted* class. If the training point $x_i$ is itself predicted as $c$ and the test point is predicted as $c$, then both ends of the segment have class $c$, and GI at least 1 only requires that the segment never dips out in between. That is a measure of how star-convex the class-$c$ region is, which is interesting, but it makes "misclassified samples are also covered" close to automatic rather than a discovery. The same logic explains the near-zero different-class coverage: the far endpoint has a different predicted class, so the ray must exit somewhere. The untrained baseline in Table 4 is the only part that rules out pure construction, and it shows that untrained networks already reach 32 to 47% same-class coverage.

**"Explains" versus "is consistent with".** The data shows trained classifiers have large, star-convex class regions aligned with low-sensitivity directions. Whether that causes generalization or accompanies it is only tested by the intervention, whose restrict arm also cripples training accuracy.

**Theory gaps.** The residual bound $\delta$ is never estimated for a real ray, so no bound is ever evaluated numerically against a measured GI. The divergence as $\sigma_i \to 0$ is an artifact of linearization (the measured GIs are capped by the search limit of 20 or 3.0). Theorem 4's second half needs a direction-uniform $\delta$. The flat-minima connection mixes input and parameter space.

**Inconsistencies I noticed.**

- Figure 2a compares epoch 1 to epoch 50 and Section 5.1.3 talks of 49 epochs, but the stated MNIST protocol trains for 30 epochs (Appendix A.3).
- Section 3.1 says only 10 to 15 singular values are significantly non-zero on CIFAR-10, while Section 5.1.2 reports 512 non-zero singular values on MNIST. These are probably different thresholds (numerical rank versus "significant"), but the paper does not say so.
- Appendix B reports train-pair mean GI going from 0.76 to 1.24, while Table 3 for apparently the same setup shows mean GI from 1.18 to 1.83 for correct pairs. Table 3 also shows *incorrectly* classified training pairs with a share above 1.0 (83.95% at epoch 10) as high as correct ones (85.43%), which sits awkwardly next to the coverage-as-mechanism story.
- The Figure 3 threshold of 1% of same-class training points is a very low bar for calling a test point "covered".

**What would change my mind.** Show coverage toward the *true* class for misclassified points, so the test is not conditioned on the prediction. Run the intervention with a control that matches the restrict arm's training accuracy by some other means (fewer steps, label noise) and see whether accuracy still tracks coverage. Evaluate the Theorem 2 bound with a measured $\delta$ on real rays. And repeat the coverage analysis on a full-scale ImageNet model or a language model, where straight lines between inputs leave the data manifold almost immediately. If coverage stayed predictive there, I would take the "unified mechanism" framing much more seriously.

## How this fits the geometry cluster

Where [task-induced Riemannian metrics for ViT features](/blog/paper-reading/ai-interpretability/task-induced-riemannian-metrics-for-vision-transformer-feature-spaces) pull a Jacobian back to measure distance the way the decoder does, Neural Expansion uses the Jacobian's spectrum to decide which input directions are safe to walk along. [The geometric continuity paper](/blog/paper-reading/ai-interpretability/why-geometric-continuity-emerges-in-deep-neural-networks-residual-connections-an) looks at singular directions of weights across layers; this one looks at singular directions of the input map and what they do to single predictions.

## References

- Islam, C. M., Chacko, S. J., Nishino, M., Zhang, C., and Liu, X. (2026). *Neural Expansion: A Unified Mechanism for How Deep Neural Networks Generalize*. NeurIPS 2026. arXiv: [https://arxiv.org/abs/2610.23716](https://arxiv.org/abs/2610.23716). Venue page: [https://neurips.cc/virtual/2026/poster/153306](https://neurips.cc/virtual/2026/poster/153306).
- Code: [https://github.com/meetchashi/neural_expansion_neurips_2026](https://github.com/meetchashi/neural_expansion_neurips_2026).
- Salman, S., Zhang, C., Liu, X., and Mio, W. (2020). Towards quantifying intrinsic generalization of deep ReLU networks. IJCNN. (Origin of generalization intervals.)
- Bartlett, P. L., Foster, D. J., and Telgarsky, M. J. (2017). Spectrally-normalized margin bounds for neural networks. NeurIPS.
- Lyu, K. and Li, J. (2020). Gradient descent maximizes the margin of homogeneous neural networks. ICLR.
- Novak, R., Bahri, Y., Abolafia, D. A., Pennington, J., and Sohl-Dickstein, J. (2018). Sensitivity and generalization in neural networks: an empirical study. arXiv:1802.08760.
