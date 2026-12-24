---
title: "Neural Feature Geometry Evolves as Discrete Ricci Flow: Reading a Network's Layers as a Curvature Flow"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How a k-nearest-neighbour graph, Ollivier-Ricci curvature and a per-point correlation turn a feedforward network's layer-by-layer geometry into something you can compare against Hamilton's Ricci flow, and what that buys you for early stopping and depth selection."
tags: ["paper-reading", "interpretability", "feature-geometry", "ricci-curvature", "ricci-flow", "discrete-geometry", "representation-manifolds", "community-structure", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Neural Feature Geometry Evolves as Discrete Ricci Flow"
  authors: "Moritz Hehl, Max-K. von Renesse, Melanie Weber"
  venue: "ICML 2026 (PMLR 306; preprint arXiv 2509.22362)"
  url: "https://arxiv.org/abs/2509.22362"
---

> [!tldr]
> - **Claim.** As data flows through a trained feedforward ReLU network, regions of the data manifold that are positively curved get squeezed together and negatively curved regions get stretched apart. That is the signature of Hamilton's Ricci flow, measured here on k-nearest-neighbour graphs built from each layer's features.
> - **The tool.** The *local Ricci evolution coefficient*: for each data point, the correlation across layers between the Ollivier-Ricci curvature of its neighbourhood and how much that neighbourhood grows. Negative means "Ricci-flow-like".
> - **The evidence.** Across more than 20,000 trained networks on MNIST, Fashion-MNIST, CIFAR-10 pairs and synthetic data, the mean coefficient sits between −0.27 and −0.76, with 73% to 98% of points negative. Untrained networks sit near zero.
> - **The theory.** Wide *linear* layers are near-isometries and provably keep the neighbour graph intact, even through gradient descent. ReLU is what lets a network rewire it.
> - **Where it is thin.** Binary classification, small MLPs, small datasets. The early-stopping and depth-selection heuristics are shown qualitatively, not benchmarked against standard practice.

Deep networks are often described as "untangling" data: two classes that are knotted together in pixel space end up linearly separable in the last hidden layer. That story is geometric, but it is usually told with pictures rather than measurements. This paper asks: *does the untangling resemble a known geometric flow, and can we test that point by point?*

The authors' answer is Ricci flow, the equation Perelman used to prove the Poincaré conjecture. Ricci flow smooths a shape by shrinking where it curves inward and expanding where it curves outward. The paper builds a measurement that checks, for every input sample, whether a network's layers do the same to that sample's neighbourhood.

![Figure 1 from Hehl, von Renesse and Weber (2026): evolving feature manifolds (top row) and the geometric graphs that approximate them (bottom row)](/imgs/blogs/neural-feature-geometry-evolves-as-discrete-ricci-flow-fig1.webp)

Figure 1 is the whole program: the top row is the feature manifold at successive layers, the bottom row is what we can compute, a graph on the sampled points.

## The setup: binary classification and a graph per layer

The task is deliberately simple. The input manifold $M = M_a \cup M_b \subseteq \mathbb{R}^n$ is a disjoint union of two class submanifolds, and a network $\Phi : \mathbb{R}^n \to [0,1]$ must say which one a sample $x$ came from. The network has $L$ hidden layers, $\Phi = \phi_{L+1} \circ \phi_L \circ \dots \circ \phi_1$, with each hidden layer

$$
\phi_\ell(x) = \sigma(W_\ell x + b_\ell), \qquad W_\ell \in \mathbb{R}^{n_\ell \times n_{\ell-1}},\; b_\ell \in \mathbb{R}^{n_\ell},
$$

where $\sigma(z) = \max(0, z)$ is ReLU applied elementwise, $n_\ell$ is the width of layer $\ell$ and $n_0 = n$ is the input dimension. The last layer is a sigmoid. Writing $\Phi_\ell = \phi_\ell \circ \dots \circ \phi_1$ for the first $\ell$ layers, the set $\Phi_\ell(M)$ is the *feature manifold at layer* $\ell$.

We never see $M$, only $N$ samples $X = \{x^{(i)}\}_{i=1}^N$. So at each layer the paper pushes all samples through, $\Phi_\ell(X)$, and builds a **k-nearest-neighbour graph** $G_k(\Phi_\ell(X))$: one vertex per sample, an edge whenever either point is among the other's $k$ nearest. Such graphs are known to recover a manifold's geometry, Ricci curvature included, when samples are dense enough. In the experiments $k$ is 5% of the point cloud; 3% and 7% give quantitatively similar results.

Some notation we will need. For vertices $u, v$, write $u \sim v$ if they share an edge, $d(u, v)$ for the shortest-path distance in hops, $N(v)$ for the one-hop neighbourhood of $v$ and $\deg(v) = |N(v)|$ for its degree.

## Curvature on a graph: does the neighbourhood overlap?

**The problem.** Ricci curvature is defined on smooth Riemannian manifolds through the metric tensor. A graph has no tensor, no tangent space and no geodesic balls. We need a notion that survives the trip from smooth to discrete and still means "this region curves inward" or "this region flares outward".

**The intuition.** On a sphere, two nearby points have small balls around them that sit *closer* together than the points' own centres. On a saddle the balls sit *farther* apart. So curvature can be read off by comparing "distance between neighbourhoods" with "distance between centres". Think of two friends at a party: if they share most of their friends, they are inside one tight group (positive curvature); if their friend circles do not overlap at all, they are a bridge between two groups (negative curvature).

![Two graph panels: on the left an edge inside a dense cluster whose endpoint neighbourhoods overlap, on the right a bridge edge whose endpoint neighbourhoods sit far apart](/imgs/blogs/neural-feature-geometry-evolves-as-discrete-ricci-flow-1.webp)

**The mechanism.** Ollivier's curvature replaces each geodesic ball with a probability distribution. For a vertex $u$, spread one unit of mass uniformly over its neighbours. For an edge $u \sim v$, ask how much it costs to move $u$'s mass onto $v$'s, where moving a unit of mass costs its hop distance. If the neighbourhoods overlap, most mass stays put and the cost is low. If they are on opposite sides of a bridge, everything travels far.

**The math.** The neighbour distribution is $\mu_u(v) = 1/\deg(u)$ if $u \sim v$ and $0$ otherwise. The Ollivier-Ricci curvature of an edge is

$$
\mathcal{O}(u, v) = 1 - \frac{W_1(\mu_u, \mu_v)}{d(u, v)},
$$

where $W_1$ is the 1-Wasserstein (earth mover's) distance,

$$
W_1(\mu_u, \mu_v) = \inf_{\pi \in \Pi(\mu_u, \mu_v)} \sum_{a \in V} \sum_{b \in V} d(a, b)\, \pi(a, b),
$$

and $\Pi(\mu_u, \mu_v)$ is the set of couplings, joint distributions on $V \times V$ whose marginals are $\mu_u$ and $\mu_v$. A coupling $\pi(a, b)$ is a transport plan: how much of $u$'s mass at $a$ is shipped to $v$'s mass at $b$. Cheaper than the centre distance means $\mathcal{O} > 0$; more expensive means $\mathcal{O} < 0$.

Forman's curvature is the cheap alternative. For an unweighted edge it is $\mathcal{F}(u, v) = 4 - \deg(u) - \deg(v)$, which only sees degrees. The *augmented* version adds triangles, which is what makes it sensitive to community structure:

$$
\mathcal{AF}(u, v) = 4 - \deg(u) - \deg(v) + 3\,|N(u) \cap N(v)|.
$$

**A worked example.** Take two toy graphs where every vertex involved has degree 3 (my example, not the paper's).

| Edge $u \sim v$ | Neighbours | Optimal transport | $W_1$ | $\mathcal{O}$ | $\mathcal{AF}$ |
| --- | --- | --- | --- | --- | --- |
| Inside $K_4$ (4 mutually connected nodes) | $N(u) = \{v, a, b\}$, $N(v) = \{u, a, b\}$ | $a \to a$, $b \to b$ free; the third at $v$ moves 1 hop to $u$ | $1/3$ | $+2/3$ | $4 - 6 + 6 = 4$ |
| Bridge between two stars | $N(u) = \{v, a, b\}$, $N(v) = \{u, c, d\}$ | $a \to u$ (1 hop), $v \to c$ (1 hop), $b \to d$ (3 hops) | $5/3$ | $-2/3$ | $4 - 6 + 0 = -2$ |

Same degrees, opposite signs: plain Forman curvature would give $-2$ to both edges. That is exactly why the paper prefers Ollivier and augmented Forman.

**When it fails.** Exact Ollivier curvature needs an optimal transport solve per edge, $O(\deg_{\max}^3)$ with the Hungarian algorithm. The paper uses a combinatorial approximation (Tian et al., 2025) and augmented Forman, which costs $O(|E| \deg_{\max})$, and reports both agree with exact Ollivier.

## Ricci flow in one paragraph

Hamilton's Ricci flow evolves a Riemannian metric $g$ by

$$
\frac{\partial}{\partial t} g(t) = -2\,\mathrm{Ric}\big(g(t)\big), \qquad g(0) = g,
$$

where $\mathrm{Ric}$ is the Ricci curvature tensor and $t$ is flow time. Read the sign: positive curvature shrinks the metric, negative curvature expands it, like heat diffusion ironing out bumps. There is no single agreed discrete Ricci flow on graphs, but every version since Ollivier (2010) keeps that one mechanism. It is the mechanism, not any specific discrete equation, that the paper tests.

On graphs this flow has a known side effect: run it and intra-community edges (positive curvature) shrink while bridges (negative curvature) stretch, so communities pull apart. That is the hook to classification. Two classes becoming separable is two communities emerging in the neighbour graph.

## Linear layers cannot rewire the graph; ReLU can

Before measuring anything, the paper proves why the nonlinearity has to be the protagonist.

**The problem.** Can a wide linear layer, random or trained by gradient descent, change who is whose neighbour at all?

**The intuition.** A wide random Gaussian matrix is almost an isometry: the Johnson-Lindenstrauss lemma says it preserves all pairwise distances up to a factor of $1 \pm \epsilon$ with high probability. If every point's $k$-th and $(k+1)$-th nearest neighbours are separated by more than that distortion, nobody's ranking can flip.

**The math.** Theorem 3.1 assumes a margin $0 < \epsilon < 1$ between the $k$-th and $(k+1)$-th neighbour radii of every point, and a matrix $A \in \mathbb{R}^{m \times n}$ with i.i.d. entries $A_{ij} \sim \mathcal{N}(0, 1/m)$, where $m$ is the output width. Then the map $x \mapsto Ax$ is an isomorphism between $G_k(X)$ and $G_k(AX)$ with

$$
P\big(G_k(X) \cong G_k(AX)\big) \geq 1 - |X|(|X| - 1)\, e^{\frac{m}{4}(\epsilon^3 - \epsilon^2)}.
$$

Since $\epsilon^3 - \epsilon^2 < 0$, the failure term decays exponentially in width. Bias terms do not change pairwise distances, so the same holds with bias. Theorem 3.2 extends this through training: in a wide two-layer net where gradient descent updates only the first weight matrix, the pre-activation graph stays isomorphic to the input graph after *any* number of steps, because over-parameterized weights barely move from initialization.

**A worked example** (my arithmetic). With $|X| = 1000$ samples and margin $\epsilon = 0.1$, the exponent coefficient is $\tfrac{1}{4}(0.001 - 0.01) = -0.00225$. Requiring failure probability below 1% means $999{,}000 \cdot e^{-0.00225 m} \lt 0.01$, which gives $m \gt 8{,}187$. So the bound guarantees a frozen graph at a width of roughly 8,200; it is loose, but it makes the point that linear width alone buys no geometry.

![Three coordinate panels: input points x, y, z; the same points after a 90-degree rotation with unchanged distances; and after ReLU, where x and y collapse onto the origin and swap nearest neighbours](/imgs/blogs/neural-feature-geometry-evolves-as-discrete-ricci-flow-2.webp)

**Why ReLU breaks it.** Theorem 3.3 says that for any three points $x, y, z$ with $z \notin \mathrm{span}\{x, y\}$ and $\|x - y\| \geq \|x - z\|$, there is a linear isometry $A$ and bias $b$ such that after ReLU the order flips: $\|\sigma(Ax + b) - \sigma(Ay + b)\| \lt \|\sigma(Ax + b) - \sigma(Az + b)\|$. The figure above shows the simplest instance I could build. Take $x = (-1, 0)$, $y = (-3, 0)$, $z = (-1, 1.5)$, so $z$ is $x$'s nearest neighbour at distance 1.5 versus 2.0 for $y$. A rotation keeps both distances. ReLU clamps the negative first coordinate to zero, sending $x$ and $y$ both to the origin: now $d(x', y') = 0$ and $y$ is the nearest neighbour.

**When it fails as an explanation.** The theorems cover wide, near-initialization, linear maps. They say ReLU is *necessary* for rewiring, not what trained ReLU networks do with it; that question is empirical.

## The local Ricci evolution coefficient

This is the paper's main instrument.

**The problem.** An earlier attempt (Baptista et al., 2024) compared Ricci flow with networks *globally*: sum the Forman curvature over the whole graph at each layer, sum all pairwise distance changes, correlate the two across layers. But Ricci flow is local: each point's metric evolves by its own curvature, and a global sum can be dominated by a few regions. We want a per-point test.

**The intuition.** Follow one sample $x$ through the network. At each layer, ask two questions about its little neighbourhood: how curved is it, and does it grow or shrink on the way to the next layer? If the network behaves like Ricci flow, those two answers should move in opposite directions across layers: curved-in neighbourhoods shrink, curved-out ones grow.

**The mechanism.** At layer $\ell$, average the Ollivier curvature of all edges touching $x$ in $G_k(\Phi_\ell(X))$; call that the neighbourhood's curvature. Then, for the same neighbours, measure their Euclidean distance to $x$ at layer $\ell$ and at layer $\ell + 1$ and average the change. That gives one (curvature, change) pair per layer. Correlate the pairs across layers.

**The math.** The scalar curvature of $x$'s one-hop neighbourhood at layer $\ell$ (Ollivier, 2010) is

$$
\mathcal{O}_\ell(x) = \frac{1}{\deg_\ell(x)} \sum_{y \in N_\ell(x)} \mathcal{O}(x, y),
$$

where $\deg_\ell(x)$ and $N_\ell(x)$ are the degree and neighbourhood of $x$ in the layer-$\ell$ graph. The average change in distance is

$$
\eta_\ell(x) = \frac{1}{\deg_\ell(x)} \sum_{y \in N_\ell(x)} \big(d_{\ell+1}(x, y) - d_\ell(x, y)\big),
$$

with $d_\ell(x, y)$ the distance between the two samples' features at layer $\ell$. Positive $\eta_\ell(x)$ means the neighbourhood expands. The local Ricci evolution coefficient is the Pearson correlation over layers $\ell = 1, \dots, L - 1$:

$$
\rho(x) = \frac{\sum_{\ell=1}^{L-1} \big(\eta_\ell(x) - \bar\eta(x)\big)\big(\mathcal{O}_\ell(x) - \bar{\mathcal{O}}(x)\big)}{\sqrt{\sum_{\ell} \big(\eta_\ell(x) - \bar\eta(x)\big)^2}\, \sqrt{\sum_{\ell} \big(\mathcal{O}_\ell(x) - \bar{\mathcal{O}}(x)\big)^2}},
$$

where $\bar\eta(x)$ and $\bar{\mathcal{O}}(x)$ are the averages over layers. Ricci flow predicts $\rho(x) \lt 0$. Any discrete curvature can be plugged in for $\mathcal{O}$; the paper also runs augmented Forman and approximate Ollivier.

![Scatter of four layers for one point: curvature on the horizontal axis, neighbourhood change on the vertical axis, falling along a downward line with Pearson rho of -0.98](/imgs/blogs/neural-feature-geometry-evolves-as-discrete-ricci-flow-3.webp)

**A worked example** (illustrative numbers, mine). Suppose a point is tracked over four layers with curvatures $\mathcal{O} = (0.4, 0.2, -0.1, -0.3)$ and changes $\eta = (-0.3, -0.1, 0.0, 0.2)$. The means are $\bar{\mathcal{O}} = 0.05$ and $\bar\eta = -0.05$. The centred products sum to $-0.19$; the centred squares sum to $0.29$ for curvature and $0.13$ for change. So $\rho = -0.19 / \sqrt{0.29 \cdot 0.13} \approx -0.98$, a nearly perfect Ricci-flow pattern. In the scatter above, each dot is one layer: the first layer sits at bottom-right (curved in, shrinking), the last at top-left (curved out, growing).

**The layer view.** Swap the roles of points and layers and you get the *layer Ricci coefficient* $\rho(\ell)$: the Pearson correlation between $\eta_\ell(x)$ and $\mathcal{O}_\ell(x)$ *across all points* at a fixed layer $\ell$. It asks whether layer $\ell$ alone is moving points the way Ricci flow would. This is the quantity used for depth selection.

**When it fails.** With depth 7 the correlation for each point rests on just six layer pairs, so individual $\rho(x)$ values are noisy; the paper leans on averages over points and over 50 seeds. And the coefficient is only as local as the graph: in the appendix, raising $k$ from 1% to 15% of the point cloud makes the mean coefficient rise toward zero, because one-hop neighbourhoods stop being local regions.

## What the experiments show

The training recipe is plain on purpose: feedforward ReLU nets, binary cross-entropy, Adam at learning rate 0.001, trained past 99% training accuracy. Widths are 15, 25 and 50; depths 7, 10 and 15. Real tasks are visually confusable pairs: MNIST 1 vs 7 and 6 vs 9, Fashion-MNIST sneakers vs sandals (SvS) and shirts vs dresses (SvD), and CIFAR-10 cars vs planes. Each dataset and architecture pair is trained 50 times from fresh seeds; that is how the count passes 20,000 networks.

### The coefficient is negative almost everywhere

![Table 1 from Hehl, von Renesse and Weber (2026): average local Ricci evolution coefficients on real-world data, with the share of vertices with negative coefficients in parentheses](/imgs/blogs/neural-feature-geometry-evolves-as-discrete-ricci-flow-fig3.webp)

Every cell in Table 1 is negative. A few anchor values:

| Architecture (width, depth) | MNIST-1v7 | FMNIST-SvD | CIFAR cars vs planes |
| --- | --- | --- | --- |
| (15, 7) | −0.58 ± 0.08 (88.7%) | −0.27 ± 0.08 (73.4%) | −0.44 ± 0.12 (87.8%) |
| (25, 15) | −0.60 ± 0.06 (94.2%) | −0.46 ± 0.08 (92.2%) | −0.71 ± 0.06 (98.1%) |
| (50, 15) | −0.63 ± 0.06 (95.2%) | −0.53 ± 0.07 (95.0%) | −0.76 ± 0.04 (98.3%) |

The effect is not a few points dragging the mean: 73% of vertices are negative in the weakest cell, 98% in the strongest. It strengthens with width and depth, most clearly on the harder pairs. The approximate Ollivier and augmented Forman variants agree, and the synthetic datasets behave the same way.

### Class separation shows up as community structure

![Figure 2 from Hehl, von Renesse and Weber (2026): modularity and normalized cut across layers on four synthetic datasets, averaged over 50 trained networks](/imgs/blogs/neural-feature-geometry-evolves-as-discrete-ricci-flow-fig2.webp)

Treat the two class labels as a proposed partition of the neighbour graph and score it. Modularity (how many more within-class edges than chance) rises layer by layer, and normalized cut (the fraction of edge weight crossing between classes) falls, on all four synthetic datasets. On real data the trend is still there but weaker, because the raw-input graphs already have high modularity, especially MNIST.

The curvature gap, $\Delta\mathcal{O} = (\mathcal{O}_{\text{intra}} - \mathcal{O}_{\text{inter}})/\sigma$, where $\sigma$ is the pooled standard deviation, turned out to be a poor score here, and the reason is instructive. Most between-class edges come from *misclassified* points wired to correctly classified points of the other label. The network treats those as within-community edges, so the gap collapses. On MNIST 1 vs 7, removing just the 5 misclassified test points out of 1,000 makes the gap rise steadily across layers instead.

### The coefficient tracks learning over training

![Figure 4 from Hehl, von Renesse and Weber (2026): train and test accuracy (left) and average local Ricci evolution coefficient (right) over training epochs on Fashion-MNIST](/imgs/blogs/neural-feature-geometry-evolves-as-discrete-ricci-flow-fig4.webp)

Track the mean coefficient during training and a consistent shape appears on every dataset. It falls sharply at the start, while the network is learning the geometry. Once test accuracy stabilizes, it plateaus or climbs back up. The authors read the turn as the point where the network stops capturing new geometric structure and starts fitting individual samples, and propose it as an early-stopping signal.

### Layer coefficients point to a depth

![Figure 5 from Hehl, von Renesse and Weber (2026): layer Ricci coefficients on MNIST 1 vs 7 for networks of depth 6 to 16 at width 25 (left) and test accuracy against depth (right)](/imgs/blogs/neural-feature-geometry-evolves-as-discrete-ricci-flow-fig5.webp)

For networks of different depths at fixed width, the layer Ricci coefficient curves share a shape: they fall until a critical layer and then rise again. Reading the plot, on MNIST 1 vs 7 the curves bottom out around layer 4 to 5, and the right panel's test accuracy, averaged over 50 networks, peaks at depth 5. The authors propose this as a depth-selection rule: stop adding layers when new ones stop producing curvature-driven change.

## Why local beats global

The appendix contains the experiment I found most convincing, because it is a control.

![Grouped bars for four synthetic datasets: the global Ricci coefficient is clearly negative on untrained networks while the local coefficient stays near zero](/imgs/blogs/neural-feature-geometry-evolves-as-discrete-ricci-flow-4.webp)

On 100 randomly initialized, *untrained* 10-layer networks, the global Ricci coefficient of Baptista et al. is already negative: −0.389, −0.349, −0.231 and −0.204 on the four synthetic datasets, negative in 89% to 99% of networks. The paper's local coefficient on the same untrained networks averages −0.037, 0.039, −0.019 and −0.035. A test that reports "Ricci-flow-like" for random weights cannot distinguish learning from initialization. The local coefficient passes that check: it is near zero before training and strongly negative after.

The paper also explains why the global version is biased. Summed over a graph, Forman curvature is $\mathcal{F}_\ell = 4|E_\ell| - \sum_x \deg(x)^2$, so it goes strongly negative on densely connected graphs full of high-degree vertices. Those same dense graphs tend to have small pairwise distances, which pushes the global expansion term up. A negative correlation is therefore built into the global statistic whatever network you feed it. The local version has a second, practical advantage: it does not need each layer's graph to be connected, only that each point keeps its neighbours from one layer to the next.

## What this means for interpretability

Most interpretability work on representations asks *what* is encoded: a direction, a subspace, a manifold. This paper asks *how the shape changes*, layer by layer, and gives a per-sample, per-layer number for it. That is complementary to work that characterizes the final manifold, such as the analysis of [the manifolds of modular addition](/blog/paper-reading/ai-interpretability/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio), or that treats reasoning as a [trajectory through representation space](/blog/paper-reading/ai-interpretability/the-geometry-of-reasoning-flowing-logics-in-representation-space).

Three practical readings, the last two my extrapolation:

- **Layers can be graded.** A layer whose $\rho(\ell)$ is near zero is doing no curvature-driven work, a cheap flag for redundant depth.
- **Per-point outliers.** Points with $\rho(x) > 0$ are neighbourhoods the network does not treat like Ricci flow; the curvature-gap result hints that misclassified samples dominate them.
- **Training regime.** In the lazy, near-initialization regime the neighbour graph provably cannot change, so the Ricci signal is one more fingerprint of feature learning, which connects to the [lazy versus rich](/blog/paper-reading/ai-interpretability/feature-learning-beyond-the-lazy-rich-dichotomy-insights-from-representational-g) debate.

## Critique

**What is strong.** The local-versus-global control is clean and decisive. The scale is real: 50 seeds per configuration, with results reported as means plus spread plus the share of negative points. The theory, while limited to the linear and wide regimes, pins down a sensible necessary condition. Code is public.

**What is weak or under-tested.**

- **The test is a sign test on a correlation.** Ricci flow says how *fast* distances change ($\partial g/\partial t = -2\,\mathrm{Ric}$). The coefficient only checks that curvature and expansion are anti-correlated. Many mechanisms produce that, including plain class clustering: dense within-class neighbourhoods contract and between-class bridges stretch. The paper's community-structure section half-admits this, since it presents the two as tied. The headline "evolves as Ricci flow" is better read as "is consistent with the Ricci flow mechanism".
- **$\eta_\ell$ is not scale-normalized.** A layer that uniformly shrinks all distances moves every $\eta_\ell(x)$ together. Pearson correlation per point removes the mean over layers but not layer-to-layer rescaling that happens to co-vary with curvature. A normalized version (relative distance change) would be a natural ablation (my suggestion).
- **Heuristics without baselines.** The early-stopping signal is shown on Fashion-MNIST curves, and depth selection on one MNIST pair in the main text. Neither is compared with ordinary validation-loss early stopping or a depth sweep on held-out accuracy, which is what a practitioner would do anyway.
- **Scope.** Binary tasks, MLPs of width at most 50, small datasets, and exact Ollivier curvature that scales cubically in degree. The authors list larger data and convolutional or attention architectures as future work. Whether the signal survives in a transformer residual stream is the question interpretability readers will care about most.

**What would change my mind.** If a network trained to the same accuracy could be shown to have a local coefficient near zero (for example, by a regularizer that separates classes by translation rather than by contracting clusters), I would stop reading the coefficient as a property of learning and start reading it as a property of the loss. In the other direction, if $\rho(\ell)$-based depth selection matched held-out-accuracy depth selection across many datasets *without* using held-out labels, I would take it seriously as a tool rather than a description.

## References

- Moritz Hehl, Max-K. von Renesse, Melanie Weber. *Neural Feature Geometry Evolves as Discrete Ricci Flow.* ICML 2026, PMLR 306. [arXiv:2509.22362](https://arxiv.org/abs/2509.22362) · [PMLR page](https://proceedings.mlr.press/v306/hehl26a.html) · [ICML poster](https://icml.cc/virtual/2026/poster/63284)
- Code: [github.com/Weber-GeoML/Ricci-Flow_Feature-Geometry](https://github.com/Weber-GeoML/Ricci-Flow_Feature-Geometry)
- Y. Ollivier. *Ricci curvature of Markov chains on metric spaces.* Journal of Functional Analysis, 2009.
- R. Forman. *Bochner's method for cell complexes and combinatorial Ricci curvature.* Discrete and Computational Geometry, 2003.
- R. S. Hamilton. *Three-manifolds with positive Ricci curvature.* Journal of Differential Geometry, 1982.
- A. Baptista et al. *Deep learning as Ricci flow.* Scientific Reports, 2024 (the global Ricci coefficient this paper improves on).
- Related on this site: [the manifolds of modular addition](/blog/paper-reading/ai-interpretability/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio), [the geometry of reasoning](/blog/paper-reading/ai-interpretability/the-geometry-of-reasoning-flowing-logics-in-representation-space), [feature learning beyond the lazy-rich dichotomy](/blog/paper-reading/ai-interpretability/feature-learning-beyond-the-lazy-rich-dichotomy-insights-from-representational-g).
