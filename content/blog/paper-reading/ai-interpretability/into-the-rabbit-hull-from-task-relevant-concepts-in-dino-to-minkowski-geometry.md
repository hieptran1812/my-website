---
title: "Into the Rabbit Hull: What a 32,000-Concept Dictionary Says About DINOv2, and Why Concepts Might Be Regions Instead of Directions"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How a sparse autoencoder over DINOv2 exposes task-specific concepts, why the learned dictionary refuses to look like the near-orthogonal frame the Linear Representation Hypothesis predicts, and how multi-head attention turns every token into a Minkowski sum of convex polytopes."
category: "paper-reading"
subcategory: "AI Interpretability"
tags:
  - paper-reading
  - ai-interpretability
  - sparse-autoencoders
  - dinov2
  - vision-transformers
  - feature-geometry
  - superposition
  - minkowski-representation-hypothesis
  - archetypal-analysis
  - iclr-2026
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/into-the-rabbit-hull-from-task-relevant-concepts-in-dino-to-minkowski-geometry-fig1.webp"
excerpt: "Fel, Wang and colleagues train a 32k-concept SAE on DINOv2, find classification leaning on concepts that fire everywhere except the object, show the dictionary is more coherent than a random one, and propose that tokens are sums of convex mixtures of archetypes."
paper:
  title: "Into the Rabbit Hull: From Task-Relevant Concepts in DINO to Minkowski Geometry"
  authors: "Thomas Fel, Binxu Wang, Michael A. Lepori, Matthew Kowal, Andrew Lee, Randall Balestriero, Sonia Joseph, Ekdeep S. Lubana, Talia Konkle, Demba Ba, Martin Wattenberg"
  venue: "ICLR 2026; arXiv 2510.08638"
  url: "https://arxiv.org/abs/2510.08638"
---

> [!tldr]
> **What it claims.** A 32,000-concept sparse autoencoder on DINOv2 shows that each downstream task recruits its own small family of concepts, and that the learned concept dictionary looks nothing like the evenly spread, near-orthogonal frame the Linear Representation Hypothesis (LRH) idealizes. The authors propose a replacement picture, the **Minkowski Representation Hypothesis** (MRH): a token is a *sum* of a few *convex mixtures* of archetypal points, one mixture per "tile", which is exactly the shape multi-head attention produces.
>
> **Why it matters.** If concepts are regions around landmarks rather than directions, then steering has a natural stopping point, cosine similarity can mislead, and no method that looks at a single layer's activations can uniquely recover the concepts.
>
> **Most surprising result.** The most important concepts for ImageNet classification include "Elsewhere" concepts that fire on every patch *except* the object, and vanish when the object is removed: a learned negation.
>
> **Where it is thin.** The MRH evidence is three diagnostics that the authors themselves call compatible, not conclusive. There is no head-to-head test against a competing nonlinear hypothesis, and no steering experiment that shows the predicted saturation.

DINOv2 is the workhorse of label-free vision. Freeze it, bolt on a linear probe, and you get strong classification, segmentation, depth estimation and tracking. But what does the frozen backbone actually *represent*? This paper starts from the most popular answer in interpretability, the LRH, operationalizes it at scale, and then spends half its length cataloguing the ways DINOv2 refuses to fit it.

The paper has three parts. I keep the order but spend most words on the geometry, where the argument lives.

![Figure 1 from Fel, Wang et al. (2026): overview of the three parts of the study, from task usage to concept geometry to Minkowski geometry](/imgs/blogs/into-the-rabbit-hull-from-task-relevant-concepts-in-dino-to-minkowski-geometry-fig1.webp)

## The starting point: the Linear Representation Hypothesis

**The problem.** A layer of DINOv2-B has $d = 768$ dimensions, but the model clearly distinguishes far more than 768 things. Single neurons are polysemantic: one unit fires on fur, on grass and on text. So the neuron basis is the wrong place to look for concepts.

**The analogy.** Think of a radio band with 768 physical channels that somehow carries 32,000 stations. It works if each station broadcasts rarely and the stations' signals are almost perpendicular, so they rarely jam each other. That is superposition, and our earlier explainer on [superposition and the LRH](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis) covers the language-model version.

**The math.** The paper's Definition 1 says an activation $\mathbf{a} \in \mathbb{R}^d$ satisfies the LRH if it can be written as

$$
\mathbf{a} = \mathbf{z} D, \qquad D = (\mathbf{d}_1, \dots, \mathbf{d}_c) \in \mathbb{R}^{c \times d}, \quad \mathbf{z} \in \mathbb{R}^{c},
$$

under three conditions:

- **Overcompleteness:** $c \gg d$. There are many more dictionary atoms $\mathbf{d}_i$ (rows of $D$) than dimensions.
- **Quasi-orthogonality:** the mutual coherence $\mu(D) = \max_{i \neq j} |\mathbf{d}_i \mathbf{d}_j^\top| \le \varepsilon$, with every atom unit length, $\|\mathbf{d}_i\|_2 = 1$.
- **Sparsity:** the code $\mathbf{z}$ has at most $k \ll c$ nonzero entries.

Here $\mathbf{z}$ is the row vector of concept strengths and $\varepsilon$ is a small number. The coherence $\mu$ is the cosine of the smallest angle between any two atoms. A dictionary that minimizes $\mu$ for a given $c$ and $d$ is called a **Grassmannian frame**, the same object behind Tammes' problem of spacing points on a sphere and Thomson's problem of placing repelling charges.

**Tiny worked example.** In $d = 2$, put $c = 6$ lines through the origin at ${0^\circ, 30^\circ, 60^\circ, 90^\circ, 120^\circ, 150^\circ}$. The worst pair is any two neighbours, with $|\cos 30^\circ| \approx 0.87$. No arrangement of six lines in the plane does better, so this is the Grassmannian frame for $(c, d) = (6, 2)$. In 768 dimensions the same logic lets you pack an exponential number of atoms with small coherence, which is the Johnson–Lindenstrauss intuition the paper cites.

![Left: six evenly spaced directions, the LRH ideal. Right: a dictionary with a tight cluster of directions and an antipodal pair, the pattern the paper finds in DINOv2](/imgs/blogs/into-the-rabbit-hull-from-task-relevant-concepts-in-dino-to-minkowski-geometry-1.webp)

The left panel above is what the LRH predicts a learned dictionary should drift toward. The right panel previews what the paper actually finds. Keep both pictures in mind for the rest of the post.

## Building the 32,000-concept dictionary

If the LRH holds, concept discovery is dictionary learning: factor the activation matrix into sparse codes times a dictionary. The authors stack every token from a batch of images into $A \in \mathbb{R}^{nt \times d}$, where $n$ is the number of images and $t$ the number of tokens per image, and solve

$$
\min_{Z, D} \; \|A - ZD\|_F^2 \quad \text{s.t.} \quad Z \ge 0, \;\; \|Z_i\|_0 \le k, \;\; D_i \in \operatorname{conv}(A).
$$

$Z \in \mathbb{R}^{nt \times c}$ holds the nonnegative codes, $\|Z_i\|_0 \le k$ caps each token at $k$ active concepts, and the last constraint forces every atom into the convex hull of real activations. That last piece is the **Archetypal SAE** trick from the same first author, which fixes the run-to-run instability of plain SAEs; see our [Archetypal SAE analysis](/blog/paper-reading/ai-interpretability/archetypal-sae-adaptive-and-stable-dictionary-learning-for-concept-extraction) for how it works.

The concrete setup, all from Section 2:

| Setting | Value |
| --- | --- |
| Backbone | DINOv2-B with 4 registers, $d = 768$, $t = 261$ tokens |
| Dictionary size | $c = 32{,}000$ atoms |
| Active codes per token | $k = 8$ (BatchTopK encoder) |
| Hull approximation | 128,000 k-means centroids from 1.4M ImageNet-1K images |
| Parametrization | $D = SC$ with $S$ row-stochastic, $C$ the centroids |
| Training | Adam, 50 epochs |
| Reconstruction | $R^2 > 88\%$ |

The authors split the roles cleanly. $Z$ is the **statistics** (which concepts fire, how often, how hard). $D$ is the **geometry** (where the atoms point). Both get examined.

## Part I: which concepts each task actually uses

**The problem.** A dictionary of 32,000 concepts is a library, not an explanation. You want to know which ones a classifier, a segmenter and a depth head actually read.

**The mechanism.** Any linear probe computes $Y = A W^\top$ with $W \in \mathbb{R}^{o \times d}$ and $o$ outputs. Substitute the SAE reconstruction $A \approx ZD$:

$$
Y \approx (ZD) W^\top = Z W', \qquad W' = D W^\top \in \mathbb{R}^{c \times o}.
$$

Now $W'$ is a direct map from concepts to outputs, and the importance of concept $i$ for output $j$ is $\mathbb{E}(Z)_i \, W'_{ij}$: how much the concept fires on average times how strongly the probe weighs it. In the linear regime this score is the optimal attribution under the usual deletion and insertion faithfulness metrics, which the authors cite from earlier work.

**Worked example.** Suppose concept 7 fires with average strength 0.4 and $W'_{7,\text{rabbit}} = 2.5$, while concept 12 fires with average 1.0 and $W'_{12,\text{rabbit}} = 0.3$. Concept 7 scores ${1.0}$ and concept 12 scores ${0.3}$, so concept 7 matters more for "rabbit" even though it fires less.

**What they find.** Three findings, each with a different flavour:

- **Classification spreads wide.** It recruits a much larger slice of the dictionary than segmentation or depth, plausibly because its head has more outputs and higher rank.
- **Segmentation reads borders.** All of the top 50 segmentation concepts fire along object contours, whether animal limbs, rooflines or sea urchin spines, and they sit in a tight cluster in concept space.
- **Depth reads three classic monocular cues.** Perturbation tests (median blur to kill shadows, high-pass filtering to keep perspective lines) split the top depth concepts into projective geometry, shadow and texture-frequency families, a taxonomy that matches visual neuroscience.

The geometric punchline of Part I is quantitative. Take each task's top 100 concepts. Their pairwise cosine similarities are higher than those of random atoms, and the singular values of each task's sub-dictionary decay much faster than random subsets. In plain terms, **each task reads a low-dimensional subspace**, which already strains quasi-orthogonality.

### The "Elsewhere" concepts

The most memorable finding is about classification. For many ImageNet classes, one of the top three concepts fires on almost every patch *except* those covering the object.

![Figure 4 from Fel, Wang et al. (2026): Elsewhere concepts for rabbit, fox and cat fire off the object, and vanish when the object is masked out](/imgs/blogs/into-the-rabbit-hull-from-task-relevant-concepts-in-dino-to-minkowski-geometry-fig2.webp)

These are not background detectors. When the object is removed by causal masking, the concept stops firing. So the concept encodes something like "this patch is not the rabbit, but there is a rabbit in this image". The authors call it a learned negation, a fuzzy spatial logic distributed across tokens.

The lesson for heatmaps: an Elsewhere concept lights up the grass and suggests the classifier uses grass, when the real signal is an off-object pattern that depends on the object. Read localization and causal perturbation together.

A side finding: only one concept fires exclusively on the `cls` token, but *hundreds* fire only on the four register tokens, and they encode global scene properties such as motion blur, illumination and lens effects.

## Part II: the dictionary does not look like the LRH

Here the paper turns from what concepts mean to how they are arranged. If DINOv2 obeyed the LRH and the SAE recovered it faithfully, the atoms should drift from their random initialization toward the Grassmannian ideal. They drift the other way.

![Figure 10 from Fel, Wang et al. (2026): pairwise inner products, singular values and Hoyer scores of the SAE dictionary versus Random and Grassmannian baselines](/imgs/blogs/into-the-rabbit-hull-from-task-relevant-concepts-in-dino-to-minkowski-geometry-fig3.webp)

**Local coherence (panel A).** The histogram of pairwise inner products $\mathbf{d}_i \mathbf{d}_j^\top$ has heavier tails and a flatter peak than both baselines. Most atoms are weakly correlated, but a non-negligible fraction form tight, strongly aligned clusters. Coherence went *up* during training, not down.

**Antipodal pairs.** In the extreme tail sit pairs with $\mathbf{d}_i \approx -\mathbf{d}_j$, meaning cosine near $-1$. They are semantic opposites on one axis: vertical versus horizontal lines, white versus black shirt, person on the left versus person on the right. A Grassmannian frame would never spend two atoms on one line, and cosine-based clustering will misread such a pair as unrelated.

**Global anisotropy (panel B).** The singular value spectrum of $D$ decays sharply. Recall that for a matrix $D \in \mathbb{R}^{c \times d}$ the singular values $\sigma_1 \ge \dots \ge \sigma_d$ measure how much the rows spread along each orthogonal direction. A flat spectrum means atoms cover every direction evenly. A sharp decay means a few directions are crowded with atoms while others are nearly empty.

![Schematic spectra: random and Grassmannian dictionaries stay nearly flat, the SAE dictionary decays sharply, and task sub-dictionaries decay sharpest](/imgs/blogs/into-the-rabbit-hull-from-task-relevant-concepts-in-dino-to-minkowski-geometry-2.webp)

The authors' explanation: if the activations $A$ have anisotropic covariance, squared reconstruction error pushes more atoms into high-variance directions. I return to this caveat below.

**Distributed encoding (panels C and D).** The Hoyer score measures how close a vector is to one-hot. The standard definition (mine, the paper does not write it out) is

$$
H(\mathbf{x}) = \frac{\sqrt{d} - \|\mathbf{x}\|_1 / \|\mathbf{x}\|_2}{\sqrt{d} - 1},
$$

which is 1 for a vector with a single nonzero entry and 0 for a vector with all entries equal in size. A Gaussian random vector scores about ${1 - \sqrt{2/\pi} \approx 0.202}$, the baseline the paper quotes. SAE atoms score slightly above that and far below 1, so concepts are spread across many neurons, consistent with the sparse-coding story.

**Co-activation does not explain geometry.** One natural theory says concepts that fire together get placed near each other. The authors correlate the co-activation matrix $Z^\top Z$ with the geometric affinity $DD^\top$ and get $r = 0.28$, $R^2 = 0.08$: significant but weak.

### A dense corner inside a sparse code

The statistics tell a matching story. Plotting each concept's conditional energy $\mathbb{E}(Z_i \mid Z_i > 0)$ against how often it fires gives a triangular envelope: rarely firing concepts carry more energy per firing. Three outliers fire on essentially every token at low energy, and they encode position: left, right, bottom. This is the same phenomenon our [dense SAE latents post](/blog/paper-reading/ai-interpretability/dense-sae-latents-are-features-not-bugs) documents in language models: a small dense subspace coexisting with a sparse ensemble.

## The shape of a single image

Having squeezed the dictionary, the authors drop it and look at raw tokens. Project one image's patch tokens with PCA, map the top three components to RGB, and you get the famous smooth DINO maps where objects pop out as coherent color regions. Since PCA is linear, it cannot invent that smoothness: the tokens of one image genuinely lie on a low-dimensional, locally connected set.

**Is it just position?** Position is the only structured signal at initialization, so it is the obvious suspect. The authors train linear decoders from each layer to the token's $(i, j)$ grid location and collect the decoding vectors into a matrix $P \in \mathbb{R}^{256 \times d}$. Three results:

- Exact position is linearly decodable up to layer 8, then accuracy collapses (for `cls` and register tokens it stays decodable to the end).
- The rank of the positional subspace falls steadily with depth and converges to a **2D sheet** in the final layers, a shift the authors compare to place cells giving way to axis coding.
- In single-image PCA, the position directions line up with roughly the 3rd to 5th components, not the top ones, and the maps stay smooth after the positional subspace is projected out.

So the smoothness is not position. What is left, the authors argue, is that tokens interpolate between a discrete set of landmarks. DINOv2's training gives a reason to expect that: both its DINO head and its iBOT head score tokens against 128k prototypes with a softmax, which is soft assignment to landmarks by construction.

## Part III: the Minkowski Representation Hypothesis

**The problem.** The LRH says a concept is a direction and its strength is unbounded: push further along $\mathbf{d}_i$ and you get more of the concept. Coherent clusters, antipodal pairs, a dense positional corner and locally connected token clouds all hint that this is the wrong shape.

**The analogy.** Describe a rabbit photo patch in three independent vocabularies. Among animals, it sits mostly near "rabbit" with a little "hare". Among colors, it is mostly "brown". Among textures, mostly "fluffy". Each vocabulary gives a weighted average of a few landmarks, and the final description is all three added together. That is the paper's Gärdenfors-style picture, where concepts are convex regions in quality dimensions.

**The definition.** Let $A = (\mathbf{a}_1, \dots, \mathbf{a}_c) \in \mathbb{R}^{c \times d}$ be an overcomplete set of archetypes, split into $m$ disjoint tiles $T_1, \dots, T_m$. Each tile defines a polytope, the convex hull of its archetypes:

$$
P_i = \operatorname{conv}(A_{T_i}), \qquad A_{T_i} = \{\mathbf{a}_j : j \in T_i\}.
$$

The activation space $\mathcal{X}$ satisfies the MRH if

$$
\mathcal{X} = P_1 \oplus P_2 \oplus \dots \oplus P_m, \qquad \mathbf{x} = \sum_{i \in S} \mathbf{z}_i A_{T_i}, \quad \mathbf{z}_i \in \Delta^{|T_i|}, \quad |S| \ll m.
$$

The symbol $\oplus$ is the **Minkowski sum**: $P \oplus Q = \{\mathbf{p} + \mathbf{q} : \mathbf{p} \in P, \mathbf{q} \in Q\}$. The simplex $\Delta^k = \{\mathbf{z} \ge 0 : \mathbf{1}^\top \mathbf{z} = 1\}$ is the set of nonnegative weights summing to one. $S$ is the set of active tiles. Read it as: a token picks a few tiles, takes a weighted average of each tile's archetypes, and adds the averages.

Compare that with the LRH. There, a code is sparse and unbounded along directions. Here, each block of the code is a probability vector, so its contribution is **bounded** inside a polytope.

### Why attention builds this geometry

The MRH is not just a cognitive-science analogy. It falls out of the transformer's own arithmetic in three steps.

**Step 1: one head outputs a convex combination (Lemma 1).** A head computes attention weights $\boldsymbol{\alpha} = \sigma(\mathbf{q} K^\top)$, where $\sigma$ is softmax, so $\boldsymbol{\alpha}$ is nonnegative and sums to one. The output $\mathbf{y} = \sum_i \alpha_i \mathbf{v}_i$ is therefore a point in $\operatorname{conv}(V)$, the hull of the value vectors. The attention weights *are* the barycentric coordinates.

![Worked example: three value vectors span a triangle, and softmax weights 0.50, 0.25, 0.25 place the head output at (1.25, 0.75), inside the triangle](/imgs/blogs/into-the-rabbit-hull-from-task-relevant-concepts-in-dino-to-minkowski-geometry-3.webp)

Run the numbers. Take values $\mathbf{v}_1 = (0, 0)$, $\mathbf{v}_2 = (4, 0)$, $\mathbf{v}_3 = (1, 3)$ and weights $\boldsymbol{\alpha} = (0.5, 0.25, 0.25)$. Then

$$
\mathbf{y} = 0.5\,(0,0) + 0.25\,(4,0) + 0.25\,(1,3) = (1.25,\; 0.75).
$$

No choice of softmax weights can put $\mathbf{y}$ outside the triangle. The head's whole output range is one polytope, which is the MRH with a single active tile.

**Step 2: affine maps keep the structure (Lemma 2).** If $\gamma(\mathbf{x}) = W\mathbf{x} + \mathbf{b}$ and $\mathbf{x} = \sum_j z_j \mathbf{a}_j$ with weights summing to one, then $\gamma(\mathbf{x}) = \sum_j z_j (W\mathbf{a}_j + \mathbf{b})$. The archetypes move, the bias folds into them, and the codes $z_j$ stay the same. Output projections and the affine part of normalization do not break the convex picture.

**Step 3: heads add, so polytopes add (Proposition 1).** With $H$ heads, value sets $V_h$ and output projections $W_O^{(h)}$:

$$
\mathbf{y} = \sum_{h=1}^{H} W_O^{(h)} \mathbf{y}_h = \sum_{h=1}^{H} \sum_i \alpha_{h,i}\, W_O^{(h)} \mathbf{v}_h^{(i)} \;\in\; \bigoplus_{h=1}^{H} W_O^{(h)} \operatorname{conv}(V_h).
$$

Each head contributes one tile, and the block-convex code is just the stack of per-head attention vectors $(\boldsymbol{\alpha}_1, \dots, \boldsymbol{\alpha}_H)$. Under a reachability assumption on the softmax logits, the attainable set equals the Minkowski sum exactly.

![Minkowski sum worked example: a triangle P1 plus a segment P2 sweeps out a pentagon, with the example point (3, 1.5) as the sum of a point from each](/imgs/blogs/into-the-rabbit-hull-from-task-relevant-concepts-in-dino-to-minkowski-geometry-4.webp)

A two-head toy makes the shape concrete. Head 1 spans the triangle $P_1$ with corners $(0,0)$, $(2,0)$, $(1,2)$. Head 2 spans the segment $P_2$ from $(0,0)$ to $(3,1)$. Their Minkowski sum is the triangle swept along the segment, a pentagon with corners $(0,0)$, $(2,0)$, $(5,1)$, $(4,3)$, $(1,2)$. The point $(3, 1.5)$ is $(1.5, 1)$ from $P_1$ (the midpoint of its top-right edge) plus $(1.5, 0.5)$ from $P_2$ (the midpoint of the segment).

One caveat the paper states only implicitly, which I want to make explicit: the residual stream adds the attention output to the incoming token, and the MLP that follows is nonlinear. Proposition 1 describes one attention block's output. The final-layer activations the authors measure have passed through many MLPs and residual additions, so the MRH there is an empirical hypothesis, not a theorem.

![Figure 16 from Fel, Wang et al. (2026): the activation space as a Minkowski sum of archetype polytopes, and the different steering curves under directional versus archetypal steering](/imgs/blogs/into-the-rabbit-hull-from-task-relevant-concepts-in-dino-to-minkowski-geometry-fig4.webp)

## The empirical evidence for MRH

The authors test three criteria on ImageNet-1k validation tokens from the last DINOv2-B layer, and they are careful to call the results compatible evidence, not proof.

![Figure 17 from Fel, Wang et al. (2026): straight-line versus graph-geodesic interpolation, Archetypal Analysis versus SAE reconstruction error, and block structure in archetype co-activation](/imgs/blogs/into-the-rabbit-hull-from-task-relevant-concepts-in-dino-to-minkowski-geometry-fig5.webp)

| Criterion | Test | Result |
| --- | --- | --- |
| (i) Minkowski sum | Distance to data along straight lines vs k-NN graph geodesics between tokens | Straight lines leave the data quickly; piecewise-linear geodesics stay close, as face-walks across polytopes would |
| (ii) Convex coding | Archetypal Analysis (single-tile MRH) vs the SAE for token reconstruction | AA matches or beats the SAE with about 10 archetypes per image |
| (iii) Tiles | Cluster the AA coefficient co-activation matrix | Clear block-diagonal structure: archetypes form co-activating groups |

The second result deserves a beat. In high dimensions, the chance that a random point lies inside the convex hull of a few samples shrinks exponentially with dimension. So reconstructing 768-dimensional tokens well from the hull of about ten archetypes means the tokens of an image really do concentrate on a low-dimensional polytope. Archetypal Analysis is a *harder* constraint than an SAE: reconstructions must be convex combinations of archetypes, and archetypes must be convex combinations of data.

## What MRH would change for interpretability

The authors flag that these follow only *if* the MRH holds.

**Concepts become points and regions.** Instead of measuring a concept by an inner product with a preferred direction, you measure proximity to a landmark, or membership in the hull of a small constellation of landmarks.

**Steering has a maximum.** Along a direction, the concept signal should rise, peak, then fall as the activation leaves the data manifold. Toward an archetype, it should rise and saturate at the landmark. The authors connect this to reports that SAE steering gains plateau or reverse when the coefficient grows too large, and suggest probes that track barycentric weight or geodesic distance and stop at convergence.

**Decomposition is non-identifiable (Proposition 2).** A Minkowski sum generally has many decompositions. Even a simple polygon can be written as a sum of line segments (a zonotope) in infinitely many ways. The reason is that support functions add, $h_{\mathcal{X}}(\mathbf{u}) = \sum_i h_{P_i}(\mathbf{u})$, and splitting one sublinear function into sublinear summands is rarely unique. A square, for instance, is the sum of one horizontal and one vertical segment, but also the sum of two half-size squares. Any method that sees only one layer's activations cannot pin down the true tiles. The authors' constructive reading: the attention weights and earlier layers carry the missing information, so concept extraction should follow the computation that built a layer.

Polytope-shaped concepts already appeared in language models in [the geometry of categorical and hierarchical concepts](/blog/paper-reading/ai-interpretability/the-geometry-of-categorical-and-hierarchical-concepts-in-large-language-models), which the paper cites as precedent.

## What is load-bearing, and what might not transfer

- **One model, one layer.** Everything is DINOv2-B with registers, mostly the last layer, trained against 128k-prototype softmax heads, exactly the signal that should favour landmark geometry. CLIP or MAE might look different.
- **The SAE is itself archetypal.** Atoms live in the hull of real-activation centroids, which pulls them toward dense data regions and could inflate coherence. No Part II geometry is reported for a standard TopK SAE.
- **Anisotropy may be covariance.** The authors' footnote notes the $Z^\top Z$ to $DD^\top$ correlation is roughly guaranteed by linear reconstruction. Some "departure from LRH" may belong to the objective, not the model.

## Critique

**Strong.** The Part I findings are concrete and useful on their own. The Lemma 1 to Proposition 1 chain is short and clarifying: softmax makes convex combinations, and heads add. Section 7.2 honestly admits other mechanisms could mimic the same patterns.

**Weak.** The MRH evidence does not discriminate. Curved geodesics, good archetypal reconstruction and block-structured co-activation are also what you would see from a union of low-dimensional manifolds, or from a mixture of local linear patches, without any Minkowski sum. There is no steering experiment showing the predicted rise-and-saturate curve, which is the single most testable prediction. And the theoretical account covers one attention block, while the measured activations come after many MLPs.

**Missing ablation.** Compare MRH-shaped decompositions (multi-tile archetypal analysis aligned to attention heads) against an SAE and a mixture-of-subspaces model on held-out reconstruction and on probe transfer. If head-aligned tiles win, the mechanism story gets real teeth.

**What would change my mind.** If steering toward an archetype produced the same overshoot-and-decline curve as steering along a direction, or if head-aligned tiles reconstructed no better than arbitrary clusters of archetypes, I would read MRH as a nice description rather than the model's actual organizing principle. Conversely, a clean saturation curve on real interventions would move me a long way toward it.

## References

- Fel, Wang, Lepori, Kowal, Lee, Balestriero, Joseph, Lubana, Konkle, Ba, Wattenberg. "Into the Rabbit Hull: From Task-Relevant Concepts in DINO to Minkowski Geometry." ICLR 2026. [arXiv:2510.08638](https://arxiv.org/abs/2510.08638), [ICLR poster page](https://iclr.cc/virtual/2026/poster/10007318).
- Interactive concept explorer released with the paper: [kempnerinstitute.github.io/dinovision](https://kempnerinstitute.github.io/dinovision).
- On this site: [Archetypal SAE: stable dictionary learning for concept extraction](/blog/paper-reading/ai-interpretability/archetypal-sae-adaptive-and-stable-dictionary-learning-for-concept-extraction), the SAE variant this paper builds on.
- On this site: [The Linear Representation Hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis), the baseline the paper starts from.
- On this site: [Dense SAE latents are features, not bugs](/blog/paper-reading/ai-interpretability/dense-sae-latents-are-features-not-bugs) and [The geometry of categorical and hierarchical concepts](/blog/paper-reading/ai-interpretability/the-geometry-of-categorical-and-hierarchical-concepts-in-large-language-models).
