---
title: "Task-Induced Riemannian Metrics for ViT Features: Measuring Distance the Way the Decoder Does"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How the decoder's Jacobian defines a pullback metric on frozen ViT features, how two cheap numbers predict whether that metric can be learned, and how a 310K-parameter head turns it into token pruning that beats cosine-based ToMe selection."
tags: ["paper-reading", "pullback-metric", "riemannian-geometry", "vision-transformer", "token-pruning", "jacobian", "randomized-linear-algebra", "representation-geometry", "interpretability", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/task-induced-riemannian-metrics-for-vision-transformer-feature-spaces-fig1.webp"
excerpt: "Cosine similarity treats every direction in ViT feature space as equally important. The decoder does not. This paper measures the geometry the decoder actually induces, predicts when it can be learned, and uses it to decide which tokens a frozen ViT can safely drop."
paper:
  title: "Task-Induced Riemannian Metrics for Vision Transformer Feature Spaces"
  authors: "Andrew Bond, Ege Erdem Özlü, Tuna Çimen, Ilkin Umut Melanlioglu, Tolga Birdal, Erkut Erdem, Aykut Erdem"
  venue: "NeurIPS 2026 (poster); read from arXiv 2609.27988v1"
  url: "https://arxiv.org/abs/2609.27988"
---

> [!tldr]
> - **Claim.** The right notion of "distance" between two ViT feature maps is not Euclidean or cosine. It is how differently a downstream decoder (a depth head, a CLS embedding, a camera head) responds to them, captured locally by the pullback metric $g = J^\top J$, where $J$ is the decoder's Jacobian with respect to the features.
> - **Mechanism.** That metric has about ${4 \times 10^{10}}$ entries for one ViT-B/14 feature map, so it is never formed. Two cheap matrix-free numbers, the captured energy $\kappa_{\text{cap}}(r)$ and the token concentration CV, predict whether a rank-$r$ approximation can be learned and whether per-token scoring can work.
> - **Learning it.** A Spectral Pullback Network (SPN) predicts the top-$r$ eigenspace from features, trained on randomized power-iteration targets. A 310K-parameter importance head distills per-token scores and hits Spearman $\rho = 0.998$ on DINOv2 CLS.
> - **Most surprising result.** On a CLS decoder, task-aware merging at a 5% prune ratio degrades the embedding by 0.001 (cosine x100), against 0.67 for ToMe's redundancy score. And random token choice beats ToMe's score on CLS at every ratio.
> - **Where it fails.** On dense depth the head only reaches $\rho \approx 0.20$, loses to ToMe at low prune ratios, and the pruned model is slower than the unpruned one at 224 px. The geometry is real; the speedup mostly is not, yet.

![Figure 1 from Bond et al. (2026): the probe map from a ViT layer through the decoder, its Jacobian, and the pullback metric accessed via JVP and VJP](/imgs/blogs/task-induced-riemannian-metrics-for-vision-transformer-feature-spaces-fig1.webp)

The diagram above is the whole method at a glance: everything after a chosen probe layer is one function, and its Jacobian says which feature directions matter. The rest of this post unpacks how to use that Jacobian without ever writing it down.

## The problem

Retrieval, token merging, clustering: almost every method on ViT features uses Euclidean or cosine distance, quietly assuming every direction of feature space matters equally. The decoder disagrees. A depth head may react violently to a nudge along one direction and ignore a same-size nudge along another. The similarity that matters, as the authors put it, is whether two feature maps induce similar task outputs.

Differential geometry has a classical answer: pull the output's distance back onto the input. This is the Gauss-Newton form of the Fisher metric, used before on generative latents and parameter space. The new part is doing it on a frozen ViT's intermediate features, at full scale, for dense outputs.

The obstacle is size. For a ViT-B/14 at 224 x 224 there are $N = 257$ tokens of dimension $D = 768$, so a feature map lives in $\mathbb{R}^{ND}$ with $ND = 197{,}376$. A metric on that space is an $ND \times ND$ matrix, and a depth map has $M \approx 5 \times 10^4$ outputs, so even the Jacobian has about ${10^{10}}$ entries. The gap the paper fills: deciding when this geometry can be captured at all, then capturing it in a form cheap enough to use at inference.

The [COBRAS post on Riemannian activation steering](/blog/paper-reading/ai-interpretability/conditional-optimal-bridge-for-riemannian-activation-steering) shares the instinct that flat geometry is wrong; COBRAS chooses a geometry, while this paper derives it from what the decoder reads.

## Contributions

1. **A tractability diagnostic**, $\kappa_{\text{cap}}(r)$ plus a token-concentration CV, about 140 JVP/VJP pairs per image, backed by a rank-$r$ ceiling (Theorem 1), a per-token impossibility result (Theorem 2) and a power-iteration rate (Theorem 3).
2. **The Spectral Pullback Network** and its distillation into a small importance head.
3. **A VAE escape hatch** for spectra too rich for any practical rank.
4. **Geometric token pruning** for frozen backbones, guided by a first-order error bound (Theorem 4).

## Method

### The pullback metric: measuring feature steps by output consequences

**The problem.** We want a distance on features that respects the task, and Euclidean distance does not.

**Intuition.** Think of a mixing desk with hundreds of sliders, only a few wired to the speakers. Euclidean distance counts slider travel; the pullback metric counts how much the sound changes. The wiring is the decoder's Jacobian.

**Mechanism.** Fix a probe layer $\ell$; everything downstream is one function, the probe map. Perturb the features slightly in some direction, push that through to first order, and measure the squared output change. As a function of direction, that is a quadratic form: the metric.

**The math.** The probe map is

$$
\psi_\ell(F^\ell) = \phi\big(F^{\ell+1}, \ldots, F^{L}\big) \in \mathbb{R}^{M},
$$

where $F^\ell \in \mathbb{R}^{N \times D}$ is the feature map at layer $\ell$ ($N$ tokens, $D$ channels), $\phi$ is the frozen decoder, $L$ is the last layer, and $M$ is the output size ($M \approx 50{,}000$ for a DPT depth map, $M = 768$ for the raw CLS embedding, $M = 9$ for a VGGT camera pose). Its Jacobian $J \in \mathbb{R}^{M \times ND}$ defines

$$
g(F^\ell) = J^\top J \in \mathbb{R}^{ND \times ND}, \qquad v^\top g\, v = \lVert J v \rVert^2 .
$$

Here $v \in \mathbb{R}^{ND}$ is a flattened perturbation of the whole feature map, and $\lVert Jv \rVert^2$ is the squared first-order change in the decoder output. Large values mark task-sensitive directions.

Since $M$ is far smaller than $ND$, $g$ is only positive semidefinite: its huge kernel is the set of perturbations the decoder ignores. The paper makes no manifold assumption about the features. A rotation-aware output metric on the camera head changed almost nothing (token ranking at Spearman 0.995), so Euclidean output distance is used throughout.

**Worked example.** Take a toy decoder with a 2D feature input and a 1D output, $J = [\,3 \;\; 0.1\,]$. A unit step along the first axis changes the output by 3, so $v^\top g v = 9$. A unit step along the second changes it by 0.1, so $v^\top g v = 0.01$. Euclidean distance calls both steps "length 1". The pullback metric says the first is 900 times more consequential in squared terms.

![Redrawn sketch: equal-length feature steps, a round Euclidean ball and a thin task-metric ellipse](/imgs/blogs/task-induced-riemannian-metrics-for-vision-transformer-feature-spaces-1.webp)

**When it fails.** The metric is local and first order, so it says nothing about distant feature maps (geodesic distance is only approximated, in an appendix). And it inherits the decoder's blind spots.

### The tractability diagnostic: two numbers before any training

**The problem.** If the decoder's sensitivity spreads over thousands of directions, no low-rank model captures it. You want to know that before training anything.

**Intuition.** Picture the singular values of $J$ as a skyline. If a few towers dominate, a low-rank sketch captures the city. Separately, ask where (which tokens) each tower stands: on a few blocks, or smeared across all of them.

**Mechanism.** Estimate the total energy $\lVert J \rVert_F^2$ with Hutchinson's estimator, recover the top-$r$ directions with randomized power iteration, and divide. Then cut each direction into per-token blocks and measure how unevenly its energy spreads.

**The math.** The captured energy fraction is

$$
\kappa_{\text{cap}}(r) = \frac{\sum_{j=1}^{r} \sigma_j^2}{\lVert J \rVert_F^2} \in [0, 1],
$$

where $\sigma_j$ is the $j$-th largest singular value of $J$ and $\lVert J \rVert_F^2 = \sum_j \sigma_j^2$. Theorem 1 says the top-$r$ eigenspace (plus an isotropic floor $\epsilon I$) is the best rank-$r$ approximation in Frobenius error, and that as $\epsilon \to 0$ it retains exactly $\kappa_{\text{cap}}(r)$ of the expected task sensitivity. No rank-$r$ restriction can do better.

For spatial concentration, split each top singular vector $v_j \in \mathbb{R}^{ND}$ into token blocks $v_j^{(t)} \in \mathbb{R}^{D}$, $t = 1, \ldots, N$, and average the coefficient of variation of the block norms:

$$
\mathrm{CV} = \frac{1}{r} \sum_{j=1}^{r} \frac{\operatorname{std}_t \lVert v_j^{(t)} \rVert_2}{\operatorname{mean}_t \lVert v_j^{(t)} \rVert_2}.
$$

The paper also reports an entropic effective rank, $r_{\text{eff}} = \exp(H)$, where $H$ is the Shannon entropy of the normalized squared singular values $p_j = \sigma_j^2 / \sum_k \sigma_k^2$. If all mass sits evenly on $k$ directions, $r_{\text{eff}} = k$. The full-spectrum version is estimated with Stochastic Lanczos Quadrature. At the defaults ($m = 100$ Hutchinson probes, $r = 20$, $q = 2$ power rounds) the whole diagnostic costs $m + rq = 140$ JVP/VJP pairs per image.

**Worked example.** Suppose $J$ has singular values $(4, 2, 1, 1)$, so squared values $(16, 4, 1, 1)$ with total 22. Then $\kappa_{\text{cap}}(1) = 16/22 \approx 0.73$ and $\kappa_{\text{cap}}(2) = 20/22 \approx 0.91$: a rank-2 metric keeps 91% of the sensitivity. For CV, take a direction over 4 tokens. If its block norms are $(0.5, 0.5, 0.5, 0.5)$, the standard deviation is zero and CV is 0. If they are $(1, 0, 0, 0)$, the mean is 0.25 and the population standard deviation is about 0.43, so CV is about 1.73 (author-computed toy numbers).

![Table 1 from Bond et al. (2026): the tractability diagnostic and regime for six configurations](/imgs/blogs/task-induced-riemannian-metrics-for-vision-transformer-feature-spaces-fig2.webp)

**The four regimes.** Table 1 is where the diagnostic earns its keep. The six configurations fall into four cases, and each one calls for a different architecture:

| Regime | Example (Table 1) | $\kappa_{\text{cap}}(20)$ | CV | What it implies |
| --- | --- | --- | --- | --- |
| (i) Rich spectrum | VGGT depth L16, pointcloud L08 | 76.2%, 96.6% | 0.63, 0.59 | Effective rank 282 and 212: no practical rank works; compress first |
| (ii) Low rank, delocalized | Depth Anything V2 DPT, L02 and L10 | 95.6%, 96.6% | 0.026 | Low-rank metric is fine but needs cross-token attention; per-token scores are weak |
| (iii) Marginal energy, high CV | DINOv2 CLS L10 | 33.4% | 4.06 | Faithful low-rank metric out of reach, but per-token scoring works |
| (iv) Structurally rank-bounded | VGGT camera L16 | about 100% | N/A | Nine outputs cap the rank at 9; a clean testbed |

![Redrawn scatter: captured energy against token concentration, coloured by regime](/imgs/blogs/task-induced-riemannian-metrics-for-vision-transformer-feature-spaces-2.webp)

One subtlety: the regime (i) rows show high $\kappa_{\text{cap}}(20)$ yet are called intractable, because their effective rank is measured at the input to VGGT's heads, where four widely spaced layers (4, 11, 17, 23) have nearly orthogonal Jacobians. Depth Anything's multi-layer probe, with layers three apart, has effective rank 36 instead of 282. Reading many layers is fine; reading layers that disagree is not.

**When it fails.** Theorem 3's constant grows with $ND$ and is too loose to set the number of power rounds, so the authors raise $q$ until the subspace stops moving.

### Why per-token scoring breaks: Theorem 2

**The problem.** The cheapest useful product of this geometry is a score per token ("how much does the task care about this patch?"). Can a network that scores tokens independently always get there?

**Intuition.** Imagine a choir where the sound you care about is the sum of every singer humming the same faint note. Microphone each singer individually and every channel looks equally boring. The signal exists only in the sum.

**Mechanism.** A "factored" metric scores each token on its own and adds the scores, with no cross-token interaction. If the important direction $v^*$ spreads its energy evenly across tokens, each token's share is about ${1/N}$, and a factored scorer cannot tell $v^*$ apart from a random direction.

**The math.** Call a unit direction $\zeta$-delocalized if every token block satisfies

$$
\lVert v^{*(t)} \rVert^2 \in \left[\frac{1-\zeta}{N},\; \frac{1+\zeta}{N}\right] \quad \text{for all } t.
$$

Theorem 2 then says that, in expectation over the feature distribution, any factored metric assigns $v^*$ the same sensitivity as a uniformly random direction up to relative error $\zeta$. With $\zeta$ near zero, the per-token scorer has almost nothing to work with.

**Worked example in the data.** DPT depth has CV around 0.026, essentially perfectly delocalized. The importance head reaches only $\rho \approx 0.20$ there. Trained instead on the plain per-token Jacobian norm $\lVert J_{:,t} \rVert_F$, it drops to $\rho \approx 0.09$. DINOv2 CLS, with CV around 4.06, gives $\rho = 0.998$ with the same architecture.

![Redrawn token grids: a delocalized direction versus a localized one](/imgs/blogs/task-induced-riemannian-metrics-for-vision-transformer-feature-spaces-3.webp)

**Why it matters.** The CV alone tells you whether a cheap per-token head can work. A twist from the appendix: at a probe that skips the later ViT blocks, Depth Anything's CV jumps to 2.381, so the delocalization comes from ten blocks of global self-attention smearing every perturbation across tokens.

### The Spectral Pullback Network and RandNLA training

**The problem.** Computing singular directions per image means running and backpropagating through the decoder, which defeats inference-time use. We want the metric from features alone.

**Why the obvious supervision fails.** Pairwise distance fitting constrains values, not derivatives. Fitting $\lVert Jv \rVert^2$ on random unit vectors fails because a random direction barely overlaps the important subspace. The paper gives that overlap probability as $r/ND \approx 10^{-5}$; with $r = 20$ and $ND = 197{,}376$ I get about ${1.0 \times 10^{-4}}$ (author-computed), so the stated figure looks off by a factor of ten, though the argument holds either way.

**Intuition.** Power iteration is like shaking a box of gravel: each shake sends the big stones (dominant directions) to the top. A couple of shakes from random noise already give a usable target.

**Mechanism.** Sample a Gaussian sketch $\Omega$, apply $J$ (a JVP) then $J^\top$ (a VJP), re-orthonormalize, repeat $q$ times, and keep the first $r$ columns as target modes $\hat V_r$ with energies $\hat S_j^2 = \lVert J \hat v_j \rVert^2$. The SPN is a linear projection, two attention blocks, and a per-token head whose outputs are QR-orthonormalized into $U$; a pooled MLP gives the energies.

**The math.** The SPN represents the metric in spectral form:

$$
v^\top g_\theta(F)\, v = \sum_{j=1}^{r} \lambda_j(F;\theta)\,\big(u_j(F;\theta)^\top v\big)^2 + \varepsilon \lVert v \rVert^2, \qquad U^\top U = I_r,
$$

where $u_j \in \mathbb{R}^{ND}$ are the predicted modes (columns of $U \in \mathbb{R}^{ND \times r}$), $\lambda_j > 0$ the predicted squared singular values, and $\varepsilon > 0$ a fixed isotropic floor that keeps the metric positive definite without moving the informative eigenspace. Applying it costs $O(NDr)$, never $O((ND)^2)$. Training uses a Grassmannian subspace loss plus a log-energy regression:

$$
\mathcal{L}_{\text{sub}} = 1 - \frac{1}{r}\big\lVert U(F;\theta)^\top \hat V_r \big\rVert_F^2, \qquad \mathcal{L}_{\text{en}} = \operatorname{MSE}\big(\log \lambda,\; \log \hat S^2\big).
$$

The subspace loss ignores mode order, since near-degenerate modes swap between images. For a refresher on why subspace distances live on a Grassmannian, the [Grassmannian geodesic steering post](/blog/paper-reading/ai-interpretability/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti) covers the same geometry.

Theorem 3 gives the rate: after $q$ rounds, the subspace-alignment defect is at most $C \cdot (\sigma_{r+1}/\sigma_r)^{2q}$.

**Worked example.** With a spectral gap ratio of 0.5, two rounds shrink the error factor to ${0.5}^4 = 0.0625$. With a nearly flat ratio of 0.95, two rounds give only about 0.81, and even fifteen rounds give ${0.95}^{30} \approx 0.21$ (author-computed). That is why flat spectra needed $q \approx 15$.

```python
# One RandNLA supervision step (pytorch-shaped sketch of Algorithm 2)
Omega = torch.randn(N * D, r0)                 # Gaussian sketch, r0 >= r
for _ in range(q):
    Y = jvp(probe_map, F, Omega)               # J @ Omega,   shape (M, r0)
    Omega = vjp(probe_map, F, Y)               # J^T @ Y,     shape (N*D, r0)
    Omega, _ = torch.linalg.qr(Omega)          # re-orthonormalize
V_hat = Omega[:, :r]                           # target modes
S2_hat = (jvp(probe_map, F, V_hat) ** 2).sum(0)  # target energies
U, lam = spn(F)                                # predicted modes, energies
loss = 1 - (U.T @ V_hat).pow(2).sum() / r + mse(lam.log(), S2_hat.log())
```

**Evidence and limits.** On the VAE-compressed VGGT depth pipeline (below), random init scores alignment 0.005, RandNLA with one power round 0.713, exact SVD targets 0.710. Cheap targets match expensive ones, but the ceiling is 0.71: one shared network cannot reproduce every image's subspace.

### The importance head: distilling geometry into one number per token

**The problem.** Token pruning needs a score per token, fast, with no Jacobian and ideally no SPN.

**Mechanism.** The exact target weights each token's share of every top direction by that direction's energy:

$$
\operatorname{imp}^*(F)_t = \sqrt{\sum_{j=1}^{r} \sigma_j^2\, \big\lVert v_j^{(t)} \big\rVert_2^2 },
$$

and the head $h_\theta$ (one cross-token attention block with 4 heads, a per-token MLP, a Softplus, about 310K parameters) regresses it in log space plus a ranking term with weight 0.5, since pruning cares about order rather than scale. Targets come from cached per-image randomized SVDs, so the SPN need not even be instantiated.

**Worked example.** Two modes with $\sigma_1^2 = 9$ and $\sigma_2^2 = 1$; a token holding 0.5 of mode 1's squared norm and 0.1 of mode 2's gets $\sqrt{9 \cdot 0.5 + 1 \cdot 0.1} = \sqrt{4.6} \approx 2.14$. A token holding 0.1 and 0.5 gets $\sqrt{0.9 + 0.5} \approx 1.18$. The energy weighting decides which token wins.

The $\sigma^2$ weighting is the point. It keeps spatial signal even when the plain block norm $\lVert J_{:,t}\rVert_F$ is nearly uniform across tokens, which is exactly the DPT case: 0.20 versus 0.09 in rank correlation.

### The VAE escape hatch

In regime (i), rank is bounded by $\min(M, ND)$ and $M$ is fixed, so shrink the input. VGGT's head inputs go through a pretrained S2-VAE with a 4096-number latent, capping the rank there. Effective rank drops from 282 to 30 to 53 while depth reconstruction stays at $\delta_1 \approx 0.99$. The caveat, stated by the authors: this pulls back through reconstructed features, with no analytic bound on the gap.

## Experiments and results

### Token pruning on a frozen ViT

The pruning bound explains the design. With $T$ the pruned set, $\rho_t$ the part of token $t$'s update that is lost after correction, and $\beta$ a bound on the decoder's Hessian, Theorem 4 gives

$$
\big\lVert \phi(F^L) - \phi(\hat F) \big\rVert_2 \le \sum_{t \in T} \big\lVert J_{:,t}(\hat F) \big\rVert_F\, \lVert \rho_t \rVert_2 + \frac{\beta}{2} \sum_{t \in T} \lVert \rho_t \rVert_2^2 .
$$

The first term is token importance times residual; the importance head attacks it by removing low-sensitivity tokens. The second depends on how stale the removed tokens are, which the head does nothing about.

CLS decoders merge tokens ToMe-style, with neighbours found under a per-token slice of the metric, $d_{\text{task}}(a,b) = \sqrt{(F_a - F_b)^\top Q_a (F_a - F_b)}$ with $Q_a = \sum_j \sigma_j^2 v_j^{(a)} v_j^{(a)\top}$, and merged with importance weights. Dense decoders hard-prune instead, re-inserting frozen tokens before the last ViT block (Last-Layer Fusion).

![Table 2 from Bond et al. (2026): token pruning against Random and ToMe score on CLS and DPT depth](/imgs/blogs/task-induced-riemannian-metrics-for-vision-transformer-feature-spaces-fig3.webp)

The headline numbers, at the two ends of the prune range:

| Setting | Metric (x100, lower is better) | Random | ToMe score | Importance |
| --- | --- | --- | --- | --- |
| DINOv2 CLS, ratio 0.05 | cosine degradation | 0.17 | 0.67 | 0.001 |
| DINOv2 CLS, ratio 0.50 | cosine degradation | 3.44 | 3.82 | 2.09 |
| CLIP CLS, ratio 0.50 | cosine degradation | 36.31 | 33.21 | 0.76 |
| DPT depth, ratio 0.05 | added SILog | 4.59 | 4.29 | 4.88 |
| DPT depth, ratio 0.50 | added SILog | 3.29 | 4.09 | 3.08 |

The DPT "25%" claim checks out: $(4.09 - 3.08)/4.09 \approx 24.7\%$ (author-computed). On CLS, the head wins everywhere; in a separate single-seed run against frozen-backbone baselines, EViT's class attention is the closest rival and ties at low ratios. Top-1 with a k-NN classifier stays between 0.66 and 0.68 for every method (0.674 unpruned), so classification cannot separate the methods; embedding fidelity is the sensitive metric.

![Redrawn line chart: added depth error against prune ratio for Random, ToMe score and Importance](/imgs/blogs/task-induced-riemannian-metrics-for-vision-transformer-feature-spaces-4.webp)

Read the dense curves carefully and two things jump out that the abstract does not say. Random selection beats ToMe's score from a ratio of 0.15 upward, and random also beats importance at ratios 0.05 through 0.20 (3.19 versus 3.28 at 0.20). Importance only becomes the best of the three from 0.30. And all three curves first fall then rise, an effect the authors say they verified is real but cannot explain, and which does not appear on NYU-Depth-V2.

On NYU, the best configuration is a two-stage schedule (prune at layers 4 and 8), which beats ToMe scoring at every ratio and resolution tested by 25 to 35%. Single-stage results flip depending on the dataset, and a four-stage schedule wins at low ratios but collapses from 0.30, which the bound explains: compounding residuals grow the quadratic term faster than selection saves on the first.

![Figure 2 from Bond et al. (2026): importance-head and ToMe token maps for DPT depth on four images](/imgs/blogs/task-induced-riemannian-metrics-for-vision-transformer-feature-spaces-fig4.webp)

The head lights up on depth edges while ToMe scatters across texture. But the authors flag that these four images score $\rho$ of 0.87 to 0.95, far above the held-out average of about 0.20: best cases, not typical ones.

An appendix also uses the geometry for retrieval: ranking by predicted depth-decoder distance reaches Spearman 0.783 versus 0.206 for cosine (a symmetric dissimilarity, not a true metric).

### Cost

At 224 x 224 and ratio 0.20, pruning removes 12.1% of theoretical FLOPs, yet runs at 0.96x wall-clock speed, because scoring and re-inserting tokens costs more than attention saves at 257 tokens. At 448 x 448 it reaches 1.12x, against 1.15x for ToMe. The authors say the method targets quality, not throughput. For a broader view of where token reduction actually pays off on hardware, see the [efficient attention for edge ViTs post](/blog/machine-learning/edge-ai/efficient-attention-and-vision-transformers-for-edge).

### What is load-bearing and might not transfer

- **Frozen backbone and decoder.** Fine-tuning methods (DynamicViT, A-ViT, Token Cropr) are excluded, a narrower setting than "token pruning".
- **One head per decoder and layer**, untested for transfer.
- **Scale.** One A40, 50 to 2,000 images, ViT-B only.

## Critique

**What is strong.** The diagnostic-first framing is the real contribution. It tells you in 140 Jacobian-vector products whether a learned metric can work and which architecture to use. Theorem 2 is simple but useful, and the data match it. The paper is also candid about its losses: the unexplained dip, the slower wall clock, the best-case visualizations.

**What is weak or inconsistent.**

- **CV for the same decoder disagrees across tables.** Table 1 gives Depth Anything at CV 0.026 and effective rank 34 at L02. Table 3 gives Depth Anything single-layer probes at L05 to L10 with CV 0.82 to 1.44 and effective rank around 4. Those Table 3 rows use downsampled outputs (8x8 to 32x32), which may explain it, but the paper never reconciles the two, and the whole "DPT is delocalized" story rests on the 0.026.
- **The random-overlap number.** As computed above, $r/ND$ is about ${10^{-4}}$, not ${10^{-5}}$.
- **The 25% headline is one cell.** It is the 0.50 ratio on ImageNet single-stage; at 0.05 and 0.10 importance is the worst of three, and random beats importance at 0.20.
- **Thin dense baselines.** EViT and the other frozen-backbone baselines run only on DINOv2 CLS; on depth the sole competitor is ToMe's score, which loses to random.
- **The SPN ceiling.** Alignment tops out at 0.71 even with exact targets, and no experiment shows what the gap costs downstream.

**What would change my mind.** If a training-free score like EViT's class attention matched the importance head on DPT depth across ratios, I would conclude the Jacobian machinery is not buying much for pruning and the value is purely in the diagnostic. Conversely, if the importance head trained on one dense decoder transferred to another with little loss, I would upgrade this from a per-task tool to a general property of ViT feature geometry.

## What I'd build with this

These are my extrapolations, not the paper's claims.

1. **A pre-flight check for interpretability tools.** The authors suggest computing $\kappa_{\text{cap}}$ on LLM residual streams with the unembedding as decoder. I would go further and gate attribution maps on it: if CV is near zero at a layer, per-token attributions there are provably uninformative by Theorem 2, so do not show them.
2. **Steering in the decoder's metric.** Normalizing steering step size by $v^\top g v$ would make "how hard to push" comparable across layers. The [rank-1 steering cost post](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search) is a natural place to test that.
3. **Two-stage pruning at high resolution.** The only real speedup is at 448 px; pairing it with the two-stage schedule is the experiment I would run first.

## References

- Bond, Özlü, Çimen, Melanlioglu, Birdal, Erdem, Erdem. "Task-Induced Riemannian Metrics for Vision Transformer Feature Spaces." NeurIPS 2026. arXiv: [https://arxiv.org/abs/2609.27988](https://arxiv.org/abs/2609.27988) (this post reads v1). Venue page: [https://neurips.cc/virtual/2026/poster/148615](https://neurips.cc/virtual/2026/poster/148615). Project page: [https://cyberiada.github.io/TaskInducedViTs/](https://cyberiada.github.io/TaskInducedViTs/).
- Related on this site: [COBRAS: Riemannian activation steering](/blog/paper-reading/ai-interpretability/conditional-optimal-bridge-for-riemannian-activation-steering), [Grassmannian geodesic steering](/blog/paper-reading/ai-interpretability/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti), [When is rank-1 steering cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search), [Efficient attention and ViTs for the edge](/blog/machine-learning/edge-ai/efficient-attention-and-vision-transformers-for-edge).
