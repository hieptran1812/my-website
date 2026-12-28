---
title: "Metric Similarity Analysis: Comparing Neural Representations by Their Intrinsic Geometry"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Cayco-Gajic and Pellegrino compare two networks by the way each one stretches its input manifold, using pullback metrics and a new spectral ratio distance, and why CKA, RSA and Procrustes can call two different computations identical."
tags: ["paper-reading", "ai-interpretability", "representational-similarity", "riemannian-geometry", "pullback-metric", "information-geometry", "cka", "lazy-vs-rich", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds"
  authors: "N Alex Cayco-Gajic, Arthur Pellegrino"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2603.28764"
---

> [!tldr]
> - **What it claims.** Popular similarity measures (CKA, RSA, CCA, Procrustes) compare the *extrinsic* shape of two activation clouds. Two networks can have nearly identical clouds while computing very differently. The paper proposes **Metric Similarity Analysis (MSA)**, which compares the *intrinsic* geometry: how each network stretches and shears its input manifold, captured by the pullback metric.
> - **The mechanism.** At every input point, take each network's Jacobian, form the metric it induces, and compare the two metrics with a new **spectral ratio** distance built from generalized eigenvalues. Average over the input manifold. The result is bounded in [0, 1], rotation invariant, scale invariant and coordinate invariant.
> - **Most surprising result.** Rich and lazy networks trained on the same task look almost identical under Procrustes, yet MSA separates them clearly, and the difference concentrates at the class boundaries.
> - **Where it fails.** You need the network as a differentiable function and a low-dimensional input manifold you can parametrise. For sparse recordings or unknown high-dimensional input spaces, CKA and RSA remain the practical tools.

I read the arXiv version (2603.28764v2, dated 7 November 2026), which carries the NeurIPS 2026 camera-ready header. All numbers below come from that PDF unless labelled author-computed.

## The problem: two clouds can match while the computations differ

Similarity analysis asks a simple question: do two networks represent the same inputs in the same way? The standard recipe feeds the same $k$ inputs to both networks, stacks the hidden activations into matrices $M_1$ and $M_2$, and compares the two point clouds. Procrustes rotates one cloud onto the other and measures the leftover error. CKA and RSA compare the matrices of pairwise similarities between samples.

All of these work in **state space**, the ambient space where activations live. The paper argues this is the wrong place to look. Under the manifold hypothesis, inputs lie on a low-dimensional manifold, and a network's computation is the way it *warps* that manifold. What matters is the distances and angles *along* the manifold, which the authors call intrinsic geometry, not how the manifold happens to sit in the ambient space.

The paper's opening figure makes this concrete with three surfaces in 3D.

![Figure 1 from Cayco-Gajic and Pellegrino (2026): a flat plane and a Swiss roll share intrinsic geometry but differ extrinsically, while a flat plane and a warped plane look alike extrinsically but differ intrinsically](/imgs/blogs/geometry-aware-similarity-metrics-for-neural-representations-on-riemannian-and-s-fig1.webp)

A flat plane rolled into a Swiss roll keeps every distance and angle measured along the surface. Procrustes still reports them as very different, because no rotation lines the roll up with the plane. Conversely, a plane with small, fast ripples in its coordinates looks almost identical to a flat plane from outside, but distances along it are badly distorted.

Appendix A1.5 turns both cases into limits. In the first, a family of maps with stretch factor $k$ keeps the MSA distance at exactly 0 while the scaled Procrustes distance tends to 1 as $k$ grows. In the second, a ripple of amplitude $\epsilon$ drives Procrustes toward 0 while MSA tends to 1. The gap between intrinsic and extrinsic similarity can be made as large as you like. That is the paper's motivating claim, and it is a theorem rather than an anecdote.

## Technique 1: the pullback metric, a network's local stretching

### The intuition

Imagine drawing a tiny circle on the input manifold around a point $p$. Push every point of that circle through the network. In hidden space you get, to first order, an ellipse. Its long axis is the input direction the network amplifies most; its short axis is the direction it squashes most. That ellipse is the network's local geometry at $p$.

![A small circle of input directions around point p becomes a long thin ellipse under network A and a rounder ellipse under network B](/imgs/blogs/geometry-aware-similarity-metrics-for-neural-representations-on-riemannian-and-s-1.webp)

Two networks are intrinsically similar at $p$ if they produce ellipses of the same *shape*, regardless of where in hidden space the ellipse sits or how it is rotated. Comparing shapes of ellipses everywhere on the manifold is the whole idea of MSA.

### The mechanism

The paper writes the network as a chain $\mathcal{M} \xrightarrow{\psi} \mathbb{R}^{n_{in}} \xrightarrow{\phi} \mathbb{R}^{n} \xrightarrow{\zeta} \mathbb{R}^{n_{out}}$. Here $\psi$ embeds the abstract input manifold into input space (for example, pixels), $\phi$ is the network up to the hidden layer under study, and $\zeta$ is everything after it.

In local coordinates, the pushforward of tangent vectors is the Jacobian $J(p)$ of $\phi \circ \psi$. Two tangent vectors $v_i, v_j$ at $p$ become $J(p)v_i$ and $J(p)v_j$ in hidden space, and their dot product defines the inner product back on the input manifold:

$$
G(p) = J(p)^\top J(p) \in \mathbb{R}^{m \times m}, \qquad \langle v_i, v_j \rangle_p = v_i^\top G(p)\, v_j
$$

Here $m = \dim(\mathcal{M})$ is the intrinsic dimension of the input manifold, usually 2 or 3 in the experiments. If $J(p)$ has full column rank (the map is an immersion), $G(p)$ is symmetric positive definite (SPD). The eigenvectors of $G(p)$ are the axes of the ellipse and the square roots of its eigenvalues are their lengths.

Notice what is already thrown away. Rotating hidden space by any orthogonal $Q$ changes $J$ to $QJ$, and $(QJ)^\top (QJ) = J^\top J$. That is the paper's Proposition 2.5: the metric, and hence MSA, ignores hidden-space rotations. The two networks can even have different hidden widths, since only the $m \times m$ metric is compared.

### A tiny example

Take $m = 2$ and a hidden layer whose Jacobian at $p$ doubles the first input direction and leaves the second alone. Then $G(p) = \mathrm{diag}(4, 1)$: lengths along the first direction are scaled by 2, so squared lengths by 4. A second network that doubles *both* directions has $G(p) = \mathrm{diag}(4, 4)$. Its ellipse is a circle, just bigger. Intrinsically, these two networks disagree about angles at $p$, even if their point clouds could be rotated into near agreement elsewhere.

## Technique 2: the spectral ratio, a distance between ellipse shapes

### The problem it solves

Once each network gives an SPD matrix at each point, you need a distance between two SPD matrices. Several exist: the affine-invariant Riemannian metric (AIRM), the Hilbert projective metric, plain Frobenius distance. The authors want three properties that suit similarity analysis: bounded (so it becomes a similarity score in [0, 1]), scale invariant (a global rescaling of activations should not matter), and intrinsically geometric. None of the existing choices gives all three, per their Table 1.

### The math

Solve the generalized eigenproblem for the pair $(G, G')$:

$$
G v_i = \lambda_i G' v_i, \qquad \lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_m > 0
$$

Each $\lambda_i$ says how much more $G$ stretches direction $v_i$ than $G'$ does. If the two metrics have the same shape, every $\lambda_i$ is the same number. The spectral ratio distance compares the extremes:

$$
d_{SR}(G, G') = 1 - \sqrt{\frac{\lambda_m}{\lambda_1}} \in [0, 1]
$$

When $G' = I$, this reduces to comparing the least stretched direction of $G$ to the most stretched one. In general, $\lambda_1$ is the direction where $G$ is most generous relative to $G'$, and $\lambda_m$ the direction where it is least generous.

The properties fall out directly. Scaling $G$ by $s > 0$ multiplies every $\lambda_i$ by $s$, and the ratio cancels it (Proposition A2). Swapping $G$ and $G'$ inverts and reverses the eigenvalues, leaving the ratio unchanged, so the distance is symmetric. Theorem 2.2 proves the triangle inequality. Strictly it is a *pseudodistance*: two metrics that differ only by a scalar factor sit at distance 0, so it becomes a true distance only on the quotient that identifies scaled copies.

The paper notes that the spectral ratio is a bounded, monotonic reparametrisation of the Hilbert projective metric. Writing that out (author-computed): the Hilbert metric between two SPD matrices is $d_H = \log(\lambda_1 / \lambda_m)$, so $d_{SR} = 1 - e^{-d_H/2}$. Hilbert gives you scale invariance but is unbounded; squashing it through this exponential keeps the invariance and adds the bound.

### A worked example

![Three worked pairs on the spectral ratio distance axis: a metric against a scaled copy sits at 0, stretched 4:1 against round sits at 0.5, and stretched along x against stretched along y sits at 0.75](/imgs/blogs/geometry-aware-similarity-metrics-for-neural-representations-on-riemannian-and-s-2.webp)

These three pairs are my own (author-computed), chosen so the generalized eigenvalues are readable off the diagonal:

| Pair $(G, G')$ | Generalized eigenvalues | $d_{SR}$ | Similarity |
| --- | --- | --- | --- |
| $\mathrm{diag}(12, 3)$ vs $\mathrm{diag}(4, 1)$ | 3, 3 | 0.00 | 1.00 |
| $\mathrm{diag}(4, 1)$ vs identity | 4, 1 | 0.50 | 0.50 |
| $\mathrm{diag}(4, 1)$ vs $\mathrm{diag}(1, 4)$ | 4, 0.25 | 0.75 | 0.25 |

The first row is a metric against three times itself: same shape, distance 0. The third row is the interesting one. Both metrics stretch by the same total amount, but along perpendicular directions, and the distance is large. That is exactly the kind of difference averaging-based measures can miss, as we will see shortly.

![Figure 3 from Cayco-Gajic and Pellegrino (2026): the cone of 2x2 SPD matrices, a slice along scalar multiples, and how the spectral ratio behaves as the relative angle or magnitude between two metrics changes](/imgs/blogs/geometry-aware-similarity-metrics-for-neural-representations-on-riemannian-and-s-fig3.webp)

The paper's Figure 3 shows the same behaviour across the whole cone of 2×2 SPD matrices. Panel (b) is the slice where scaled copies are identified, parametrised by a relative magnitude $r$ and an off-diagonal angle $\theta$. Panels (c) and (d) show the distance growing smoothly as two metrics drift apart in angle or in relative magnitude.

### When it breaks

The spectral ratio looks only at the two extreme generalized eigenvalues. For $m = 2$ that is all of them. For $m = 3$, as in the paper's input-time manifold, the middle eigenvalue is ignored entirely. Two networks that agree on the extremes but differ in between would look identical. The paper does not discuss this; it is my reading of the definition.

It also inherits a blind spot from conformal invariance. Corollary A3 shows MSA ignores any point-dependent rescaling $G(p) \mapsto \Omega(p) G(p)$. On a one-dimensional manifold there are no angles, only scale, so MSA reports every pair of networks as identical. The authors state this limitation themselves.

## Technique 3: MSA, integrating the spectral ratio over the manifold

### The definition

With a per-point distance in hand, the global distance is its average over the input manifold:

$$
d_{MSA}(\phi^1, \phi^2) = \frac{1}{\mathrm{Vol}_g(\mathcal{M})} \int_{\mathcal{M}} d_{SR}\big(G^{\phi^1}(p),\, G^{\phi^2}(p)\big)\, d\mathrm{vol}_g(p)
$$

Here $g$ is the metric on the input manifold that defines the volume form; the authors assume it matches the data sampling density. Theorem 2.4 shows MSA inherits separation, symmetry and the triangle inequality. It is bounded in [0, 1], and the similarity score is one minus the distance.

The coordinate invariance argument (Proposition 2.6) is short and worth knowing. Changing coordinates on $\mathcal{M}$ with Jacobian $A$ turns each metric into $A^\top G A$. The generalized eigenproblem for $(A^\top G A, A^\top G' A)$ has exactly the same eigenvalues as $(G, G')$, so every per-point distance is unchanged. Nothing depends on how you chose to label points on the manifold.

### How you actually compute it

![Estimating MSA: sample points on the input manifold, compute each network's Jacobian and pullback metric, solve the generalized eigenproblem, take the spectral ratio per point, and average](/imgs/blogs/geometry-aware-similarity-metrics-for-neural-representations-on-riemannian-and-s-4.webp)

Appendix A2 gives two estimators. When the manifold is known and low-dimensional, a cubature rule with nodes and weights replaces the integral (Algorithm 1). When it is not known explicitly, Monte Carlo sampling over charts does the same job (Algorithm 2), assuming samples are uniform with respect to the volume form. Each step needs two Jacobians, two small $m \times m$ products, and one $m \times m$ generalized eigensolve, all embarrassingly parallel across points.

The authors report that the rich/lazy and RNN/SSM experiments ran in a couple of hours on an RTX 4070, and the diffusion and ResNet experiments in under 24 hours on an A100. They state MSA's compute time was similar to the other methods. A stability result (Proposition A4) bounds the error from approximating each network by a function within $\epsilon$ in Lipschitz norm: the MSA error is $O(\epsilon)$, with a constant that grows as the metrics approach rank deficiency.

### Why CKA cannot do this

The most useful theory section for practitioners is A1.7. Topological RSA and RBF-kernel CKA are known to be equivalent. The authors show that in the limit of dense sampling and small kernel width, RBF-CKA also reduces to an integral over the manifold of a function of the two pullback metrics. The integrand is ${1 / \sqrt{\det \bar{G}(p)}}$, where $\bar{G} = \tfrac{1}{2}(G^{\phi^1} + G^{\phi^2})$ is the plain arithmetic mean.

So CKA and MSA live in the same framework, and the difference is the per-point function. Averaging two metrics before taking a determinant loses the information about *which* directions each one stretches. The paper constructs the cleanest possible paradox. Let $G = \mathrm{diag}(c, c^{-1})$, which stretches one axis by $c$ and compresses the other by the same factor. Then

$$
\mathrm{CKA}(I_2, G) = \frac{2\sqrt{c}}{1 + c} = \mathrm{CKA}(I_2, c I_2)
$$

CKA cannot tell a squashed geometry from a uniformly scaled one. Plugging in $c = 4$ (author-computed): both CKA values are 0.80. The spectral ratio gives 0.25 similarity for the squashed case and 1.00 for the scaled case, which is the answer geometry demands, since scaling preserves every angle.

![Bar chart, author-computed at c = 4: the RBF-CKA limit scores both comparisons 0.80, while MSA scores round vs squashed at 0.25 and round vs uniformly scaled at 1.00](/imgs/blogs/geometry-aware-similarity-metrics-for-neural-representations-on-riemannian-and-s-3.webp)

## Technique 4: extending MSA to dynamics and statistical manifolds

### Dynamical systems

For a recurrent model, the input manifold is warped over *time* rather than across layers. Appendix A1.8 defines the pullback through the flow map: the state at time $t$ as a function of the input parameters. Adding time itself as an extra coordinate turns a 2D input manifold into a 3D input-time manifold, and its 3×3 pullback metric captures geometry and dynamics together.

The paper contrasts this with Dynamical Similarity Analysis (DSA), which compares Koopman spectra and treats two systems as equivalent under topological conjugacy. Conjugacy preserves topology, not geometry, so two conjugate systems can still warp their inputs very differently. MSA is pitched as complementary: geometric where DSA is topological.

### Information geometry

A statistical manifold is a family of distributions $p_\pi(x)$ indexed by points $\pi$ on a manifold. Pulling back through the log-likelihood and taking an expectation gives the Fisher information matrix:

$$
I(\pi) = \mathbb{E}_{x \sim p_\pi}\big[\nabla_\pi \log p_\pi(x) \, \nabla_\pi \log p_\pi(x)^\top\big]
$$

This is the Fisher-Rao metric, and it is SPD under standard regularity conditions. So MSA applies unchanged: compare two models' Fisher matrices with the spectral ratio and integrate over the shared parameter manifold. The paper's Figure 8 uses a Gaussian and a Laplace family, both parametrised by mean and standard deviation.

Here is a worked version of that example (author-computed, not in the paper). With mean $\mu$ and standard deviation $s$, the Gaussian Fisher matrix is $\mathrm{diag}(1/s^2,\ 2/s^2)$ and the Laplace one is $\mathrm{diag}(2/s^2,\ 1/s^2)$. The generalized eigenvalues are 2 and 0.5 at every point, so the spectral ratio is ${1 - \sqrt{1/4} = 0.5}$ everywhere, and the MSA distance between the two families is exactly 0.5. The families swap which parameter is easier to estimate, and MSA registers that as a fixed, moderate disagreement.

Appendix A1.9 gives the statistical meaning. The ratio of Cramér-Rao bounds for estimating any scalar function of the parameters under the two models is a generalized Rayleigh quotient, and Lemma A6 bounds it by the spectral ratio similarity. A high MSA similarity therefore guarantees that no function of the parameters is dramatically easier to estimate under one model than the other.

## Results: what MSA sees that the others miss

### Rich versus lazy networks

The first experiment trains a one-hidden-layer tanh network ($n_{in} = 100$, 500 hidden units) to map points of the square $[-1, 1]^2$ to angular classes. A small initialization scale ($\sigma_{init} = 0.1$) produces rich learning; a large one ($\sigma_{init} = 10$) produces lazy learning, where weights stay near their random start.

![Figure 5 from Cayco-Gajic and Pellegrino (2026): the classification task, PCA of rich and lazy activations, geodesic meshes under the pullback metric, and MSA versus Procrustes similarity between regimes](/imgs/blogs/geometry-aware-similarity-metrics-for-neural-representations-on-riemannian-and-s-fig5.webp)

PCA of the two networks' activations looks similar (panel b), and Procrustes reports near-perfect similarity between rich and lazy. The geodesic meshes in panel (c) tell a different story: the rich network warps the input square to pull points toward class centres. MSA reports low rich-versus-lazy similarity relative to seed-to-seed variability within a regime (panel d).

Appendix A3.2 localizes the difference. The pointwise spectral ratio between rich and lazy is largest near class boundaries, where the rich network concentrates its Dirichlet energy. Lazy networks keep their random initial geometry, which the authors explain by tanh saturating randomly at large initialization. Rich networks start nearly Euclidean because tanh is close to the identity for small weights.

A hierarchical experiment varies learning regime, task (5 versus 2 classes) and seed in a nested design. MSA similarities scale evenly with the number of differing hyperparameters. The rank orderings are worth reading carefully, because they qualify the headline:

| Comparison against MSA | Spearman rank correlation |
| --- | --- |
| Procrustes, RSA, kernel CKA | 1.0 |
| Symmetrised least squares | 0.8 |
| CCA | 0.74 |

So Procrustes, RSA and kernel CKA *order* the models the same way MSA does. Their failure is dynamic range: they compress rich-versus-lazy into "almost identical", which makes the difference invisible at any reasonable threshold.

### RNNs versus state-space models

The second experiment trains vanilla RNNs and HiPPO-initialized two-block SSMs (100 units, 3000 Adam iterations) on a working-memory task: remember two angles across a delay of 0.5 to 3.5 time units, then reproduce them. After the second input, the RNN's state lies on a torus.

![Figure 7 from Cayco-Gajic and Pellegrino (2026): the two-angle memory task, the RNN state torus, within-model MSA across time, the RNN and SSM similarity matrix before and after training, MDS embedding, and comparison with RSA and DSA](/imgs/blogs/geometry-aware-similarity-metrics-for-neural-representations-on-riemannian-and-s-fig7.webp)

Within each model, MSA between time points shows that only the RNN keeps its geometry stable through the delay (panel c). The authors connect this to the fact that linear SSM dynamics cannot form ring or torus attractors and instead may rely on non-normal rotational solutions that shear the geometry. That explanation is offered as a possibility, not tested.

On the full input-time manifold, MSA clusters models by architecture across seeds and separates trained from untrained (panels d and e). RSA reports the same similarity between a trained RNN and an untrained SSM as between a trained RNN and a trained SSM. DSA rates untrained RNNs as most similar to trained SSMs. MSA's similarities scale with both architecture and training stage (panel f). The Spearman rank correlation between MSA and either RSA or DSA is 0.8, so MSA is not a monotone transform of either.

### Diffusion and ResNet

The third experiment applies MSA to Stable Diffusion XL. A 2D manifold of text embeddings is built by bilinear interpolation between four basis prompt embeddings, giving a statistical manifold of image distributions. MSA tracks how the Fisher-Rao geometry changes across 20 diffusion time points and shows systematic changes as classifier-free guidance moves from 1 to 8.5.

These results are qualitative: similarity matrices and MDS trajectories, with no downstream metric attached. One bookkeeping detail does not add up (author-computed): the hyperparameter table lists 15 noise samples, 20 time points, 6 guidance levels and a 5×5 grid of interpolation values, whose product is 45,000, but the reported total is 28,800 data points. Some subset was presumably used; the paper does not say which.

An appendix experiment builds a curved manifold of ImageNet images by interpolating a simplex in a VAE latent space and measures MSA between ResNet18 layers, finding progressive change across depth.

## What is load-bearing and might not transfer

Every experiment relies on a **known, low-dimensional input manifold**: a 2D square, a torus of two angles, a 2D slice of prompt embeddings, a 2D image simplex. MSA compares two networks *on the same manifold*, so the choice of slice decides what you measure. For a language model, you would have to pick a low-dimensional family of inputs first, and different slices could give different answers.

MSA also requires **Jacobian access**. That is easy for models you own and impossible for recorded neural data without first fitting a parametric model, which is the neuroscience case the authors flag. And the metric must be full rank: where a network collapses a direction, $\lambda_m$ approaches 0 and the per-point distance saturates at 1, which may dominate the average.

## Critique

**What is strong.** The theory is clean and the properties are proved, not asserted. The reduction of RBF-CKA to a pullback-metric integral is a genuine contribution: it explains *why* CKA misses anisotropy rather than just showing that it does. The rich/lazy result is a well-chosen test, since the ground truth (two regimes known to compute differently) is not in dispute.

**What is weak.** The networks are small, and the large-scale experiments are demonstrations without a quantitative target. The rich/lazy result is partly a dynamic-range story, since Procrustes, RSA and kernel CKA order the hierarchy identically to MSA. No released code is available yet; the authors say a package will follow publication.

**Real inconsistencies in the paper.** The main text defines similarity as one minus $d_{SR}$, which uses the square root of the eigenvalue ratio. The formula given for the Figure 1 bars in Appendix A3.1 averages $\lambda_{min} / \lambda_{max}$ without the square root. These give different numbers, though the same ordering. In Example 1 of Appendix A1.5, the Jacobian of the rolled map is written with a $\lambda$ where the stretch factor $k\pi$ should appear. Neither changes a conclusion.

**Missing ablations.** I would want MSA with AIRM or the Hilbert metric in place of the spectral ratio on the same experiments, since Table 1 lists them as options. A test of slice sensitivity (several different 2D slices of the same input space) would show how much the manifold choice drives the result. And for $m = 3$, a variant using all generalized eigenvalues would show what ignoring the middle one costs.

**What would change my mind.** If MSA's rich/lazy separation shrank to the level of Procrustes when computed on a different but equally reasonable input manifold, the method would be measuring the slice more than the network. Conversely, if a task-relevant intervention (for example, steering along the directions where the spectral ratio is largest) changed behaviour more than steering along random directions, I would treat the intrinsic-geometry view as causally meaningful and not just descriptive.

For related reading on this site: [Feature Learning beyond the Lazy-Rich Dichotomy](/blog/paper-reading/ai-interpretability/feature-learning-beyond-the-lazy-rich-dichotomy-insights-from-representational-g) measures the same rich/lazy contrast with manifold capacity instead of pullback metrics, [Global Divergence, Local Convergence](/blog/paper-reading/ai-interpretability/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor) compares Mamba and Transformer geometry globally and locally, and [COBRAS](/blog/paper-reading/ai-interpretability/conditional-optimal-bridge-for-riemannian-activation-steering) uses Riemannian structure for steering rather than measurement.

## References

- Cayco-Gajic, N. A. and Pellegrino, A. (2026). Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds. NeurIPS 2026. [arXiv:2603.28764](https://arxiv.org/abs/2603.28764). Venue page: [neurips.cc/virtual/2026/poster/150840](https://neurips.cc/virtual/2026/poster/150840).
- Kornblith, S. et al. (2019). Similarity of Neural Network Representations Revisited. ICML.
- Williams, A. H. (2024). Equivalence between representational similarity analysis, centered kernel alignment, and canonical correlations analysis. bioRxiv.
- Ostrow, M. et al. (2023). Beyond Geometry: Comparing the Temporal Structure of Computation in Neural Circuits with Dynamical Similarity Analysis. NeurIPS.
- Hauser, M. and Ray, A. (2017). Principles of Riemannian Geometry in Neural Networks. NeurIPS.
