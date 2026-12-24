---
title: "Uncovering and Shaping 3D Scene Topology in VLMs: A Quiet Spatial Subspace and a Dirichlet-Energy Fix"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How Wang and Gao find a faint 3D map of the scene inside Qwen2.5-VL and InternVL3, isolate it by averaging object tokens across random scenes, tie it to Laplacian eigenmaps, and turn Dirichlet energy into a 500-step fine-tuning regularizer that lifts spatial benchmarks."
tags: ["paper-reading", "interpretability", "representation-geometry", "vision-language-models", "spatial-reasoning", "laplacian-eigenmaps", "dirichlet-energy", "cognitive-map", "linear-representation-hypothesis", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Uncovering and Shaping the Latent Representation of 3D Scene Topology in Vision-Language Models"
  authors: "Haoming Wang, Wei Gao"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2605.07148"
---

> [!tldr]
> - **Claim.** Vision-language models (VLMs) already carry a map of where objects sit in 3D, but it is drowned out by what objects look like. Strip out the appearance part and the middle decoder layers lay the objects out like the real scene.
> - **Method.** Pool each object's visual tokens, average the same object (say, "red cube") across hundreds of random scenes to get its appearance prototype, and project those prototypes away. What survives is a spatial subspace. Its quality is scored with Dirichlet energy on a Gaussian-kernel graph of the true 3D positions.
> - **Most surprising result.** Position carries about 0.085% of the layer's activation energy in Qwen2.5-VL-7B, against 11.86% for color. Yet adding a single Dirichlet-energy term to a 500-step LoRA run on toy synthetic scenes lifts VSI-Bench from 29.3% to 35.6% and MindCube from 41.3% to 48.3%.
> - **Where it breaks.** The theory leans on continuous limits that 3 to 12 objects never reach, the "causal" test reads a probe rather than the model's answers, and the paper disagrees with itself on the chosen regularization weight.

I read the arXiv version (2605.07148v1, May 2026), which is the same title as the NeurIPS 2026 poster. Where the appendix and the main text disagree, I say so.

Humans do not navigate by remembering pixels. Cognitive science calls the internal structure a **cognitive map**: an allocentric (world-centered, not viewer-centered) graph of what is next to what. The paper asks whether a VLM that only ever sees 2D egocentric frames builds anything like that inside its residual stream, and if so, whether we can sharpen it.

The answer comes in three moves: a diagnosis (the map exists but is quiet), an extraction (a linear trick that exposes it), and a cure (a loss term that makes it louder).

![Figure 2 from Wang and Gao (2026): egocentric frames go into the VLM, object-token activations are probed, and the recovered topology is compared with the ground-truth layout as a diagnostic signal](/imgs/blogs/uncovering-and-shaping-the-latent-representation-of-3d-scene-topology-in-vision-fig1.webp)

## The setup: synthetic scenes with nothing to cheat on

Real photos leak spatial information through lighting, texture and context. To isolate pure geometry, the authors build **SynSpat3D**: objects with a shape (cube, sphere, cylinder), one of 8 colors and a size, dropped at random positions on a floor inside an 8 by 8 unit box. A camera drifts through the scene and renders 16 frames at 448 by 448 on a flat gray background.

The key design choice is independence. Color and shape are sampled separately from position, so at the population level knowing what an object looks like tells you nothing about where it is. Any link the model makes between "red" and "left" is the model's doing, not the data's.

The probing corpus is 1,000 scenes with 5 programmatic questions each, giving 5,000 video-question pairs. The models are Qwen2.5-VL-7B and InternVL3-8B, with LLaVA-OneVision-7B appearing in one diagnostic plot.

## Diagnosis: the VLM knows what, barely knows where

### Linear probes say position is faint

The first experiment is a standard linear probe. Pool the activations of each object's patches at a middle layer, then train simple classifiers and regressors to predict color, shape and position.

At Qwen2.5-VL-7B layer 17, the appendix reports:

| Target | Probe score | Chance |
| --- | --- | --- |
| Color (8-way k-NN) | 0.51 | 0.125 |
| Shape (k-NN) | 1.00 | 0.25 |
| x-coordinate (ridge $R^2$) | -0.09 | 0 |
| z-coordinate (ridge $R^2$) | +0.28 | 0 |
| 3D-distance RSA ($\rho$) | +0.01 | 0 |

A negative $R^2$ means the x-probe does worse than always predicting the mean. The z-coordinate is partly recoverable, which the authors attribute to monocular depth cues. That reading is puzzling: Appendix A pins each object's z to its radius so it rests on the floor, which makes z a function of object size (0.4, 0.6 or 0.8 units). An $R^2$ of 0.28 on z may simply be a size probe.

The main text calls identity recoverable "with near-perfect accuracy". Shape is; color at 0.51 on an 8-way task is four times chance, strong but not near-perfect. I use the appendix numbers, which carry error bars over 4 seeds.

### Variance says position is almost silent

Probe accuracy can hide a faithful but compressed representation, so the authors also measure how much of the layer's activation energy, $\lVert H \rVert_F^2$, lives in each feature's best low-rank subspace.

![Bar chart of the share of layer-17 activation energy in Qwen2.5-VL-7B captured by the color subspace (7 dims, 11.86%), the shape subspace (1 dim, 0.88%) and the 3D position subspace (3 dims, 0.085%), about a 140x gap between color and position](/imgs/blogs/uncovering-and-shaping-the-latent-representation-of-3d-scene-topology-in-vision-1.webp)

Color takes 11.86% of the energy across 7 dimensions. Position takes 0.085% across 3. That is roughly a 140x aggregate gap and about 60x per dimension. InternVL3-8B shows the same shape at layer 18, with a smaller 23x gap.

Think of a radio: the station you want (position) is on, but a far louder one (color) drowns it until you filter it out.

### Behavior says the model reads appearance when asked about space

The probes describe what is decodable. The authors also check what the model actually uses with a counterfactual swap on 50 scenes:

- **Color swap:** permute object colors, keep every 3D position fixed.
- **Position swap:** permute positions, keep every color fixed.

On distance-order questions ("Which is closer to the magenta cube, the purple sphere or the cyan cube?"), a color swap flips Qwen's answer 41.0% of the time. A position swap, which genuinely changes the correct answer, flips it 48.6% of the time. A model that grounded "the magenta cube" through a 3D location would show a color-swap flip rate near zero.

On simpler left/right questions the effect is much smaller (3.5% versus 7.3%).

## Extraction: averaging across scenes to cancel position

### The problem

We want the spatial part of an object's activation without the appearance part. We have no labels for "the spatial direction", and the two are tangled in the same vector.

### The analogy

Photograph the same red mug on a hundred different desks, always at a random spot. Average all the photos. The desks and spots blur into gray; the mug's look survives. Subtract that average look from any single photo and what is left is mostly where the mug sat.

### The mechanism

First, build one vector per object per scene. Each frame is patchified into a $g_h \times g_w$ grid, and the VLM merges consecutive frames into $T/\tau$ temporal slots ($\tau = 2$ for Qwen2.5-VL). For object $o_i$ in scene $s$, the authors weight each patch by $c$, the fraction of its pixels covered by the object's ground-truth mask, and drop patches below a coverage threshold $\kappa$:

$$
h_{\ell,t}^{(s,o_i)} = \frac{\sum_{p:\, c_{o_i,p,t} \geq \kappa} c_{o_i,p,t}\, h_{p,t}^{(\ell)}}{\sum_{p:\, c_{o_i,p,t} \geq \kappa} c_{o_i,p,t}}
$$

Here $h_{p,t}^{(\ell)} \in \mathbb{R}^d$ is the layer-$\ell$ activation of the visual token at patch $p$ in slot $t$, and $d$ is the language model's hidden size (the paper rounds it to about 4,000). Averaging over the temporal slots gives one vector $h_\ell^{(s,o)}$ per object per scene.

Next, assume the linear decomposition that most of mechanistic interpretability already works with:

$$
h_\ell^{(s,o)} = u_{\mathrm{id}}(o) + u_{\mathrm{sp}}\big(x_o^{(s)}\big) + \varepsilon^{(s,o)}
$$

$u_{\mathrm{id}}(o)$ depends only on identity (color, shape), $u_{\mathrm{sp}}$ depends only on the object's 3D position $x_o^{(s)}$, and $\varepsilon$ collects interactions and noise. Because positions are drawn at random independently of identity, the spatial term has expected value zero across scenes. So averaging the same identity over the set $S_o$ of scenes that contain it estimates the identity term:

$$
\bar{h}_\ell^{(o)} = \frac{1}{|S_o|}\sum_{s \in S_o} h_\ell^{(s,o)} = u_{\mathrm{id}}(o) + O\big(|S_o|^{-1/2}\big)
$$

Stack the $K$ prototypes (8 colors by 3 shapes gives $K = 24$), take a thin SVD, and keep the top $k$ left singular vectors as an orthonormal basis $W_\ell \in \mathbb{R}^{d \times k}$. The paper uses $k = K - 1 = 23$. Then project the identity subspace away:

$$
\tilde{h}_\ell^{(s,o)} = \big(I_d - W_\ell W_\ell^\top\big)\, h_\ell^{(s,o)}
$$

![Two-panel vector sketch: on the left, activations of the same red cube in four scenes fan out around a shared tip whose mean is the identity prototype; on the right, an activation splits into a dashed projection on the identity subspace span(W) and an orthogonal remainder that is the spatial part](/imgs/blogs/uncovering-and-shaping-the-latent-representation-of-3d-scene-topology-in-vision-2.webp)

### A tiny worked example

Take a 3D toy activation space. Suppose "red cube" in four scenes gives activations whose identity part is $(5, 0, 0)$ and whose spatial parts are $(0, 1, 0)$, $(0, -1, 0)$, $(0, 0, 1)$ and $(0, 0, -1)$. The four vectors average to $(5, 0, 0)$, so the prototype direction is the first axis and $W = (1, 0, 0)^\top$. Projecting it away from $(5, 1, 0)$ leaves $(0, 1, 0)$, exactly the spatial part. With real data the spatial parts average to zero only approximately, which is where the $O(|S_o|^{-1/2})$ error comes from.

### When it fails

The trick needs positions independent of identity across the averaging set. In real scenes, beds sit by walls and cars sit on roads, so averaging "car" would bake "on the road" into its prototype and the projection would delete real spatial signal. The paper fits the basis only on synthetic data and argues it depends on the model rather than the dataset, which is a claim I would want tested.

### What the extracted subspace looks like

Run PCA on the extracted vectors and plot the top three components. At early layers they look like noise. At middle layers they unfold into the scene's layout: grids look like grids, circles look like circles. At late layers the structure fades again as the model turns toward language.

![Figure 6 from Wang and Gao (2026): PCA of the extracted spatial features at early, middle and latter layers for grid, circular and random layouts, compared with the ground-truth arrangement](/imgs/blogs/uncovering-and-shaping-the-latent-representation-of-3d-scene-topology-in-vision-fig2.webp)

The linear-subspace toolkit is the one used in [the geometry of categorical and hierarchical concepts](/blog/paper-reading/ai-interpretability/the-geometry-of-categorical-and-hierarchical-concepts-in-large-language-models); the twist is that the concept here is a continuous 3D coordinate, not a category.

## Measuring topology: Dirichlet energy on the scene graph

### The problem

We need a number that says "nearby in the world means nearby in latent space", indifferent to rotation or scale of the latent axes.

### The mechanism

Build a graph over the scene's $m$ objects with Gaussian-kernel weights on their true 3D positions $x_i$:

$$
W_{ij} = \exp\!\left(-\frac{\lVert x_i - x_j \rVert^2}{2\tau^2}\right), \qquad D_{ii} = \sum_j W_{ij}, \qquad L = D - W
$$

$\tau$ is the kernel bandwidth (the training code sets it per scene to half the median pairwise distance), $D$ is the degree matrix and $L$ is the graph Laplacian. Note that this graph weight $W_{ij}$ is a different object from the basis $W_\ell$ above; the paper reuses the letter. The **Dirichlet energy** of a latent object matrix $H \in \mathbb{R}^{m \times d}$ is:

$$
E_X(H) = \frac{1}{2}\sum_{i,j} W_{ij}\, \lVert h_i - h_j \rVert^2 = \operatorname{tr}\big(H^\top L H\big)
$$

Every pair pays its squared latent distance, weighted by how close the two are in the world: physical neighbors that sit far apart in latent space are expensive.

To remove scale, the paper divides by the expected energy when the rows of $H$ are randomly shuffled, which breaks the binding between objects and their latent vectors. That ratio is $\rho_{\mathrm{dir}}$. A value below 1 means the latent space is more topology-faithful than chance.

### A worked example with numbers

Here is a toy I computed myself. Four objects A, B, C, D sit on a line at $x = 0, 1, 2, 3$. The median pairwise distance is 1.5, so $\tau = 0.75$. The kernel gives weight 0.411 between neighbors, 0.029 at distance 2, and effectively 0 at distance 3.

![Worked example of Dirichlet energy on four objects on a line: a faithful latent ordering A=0, B=1, C=2, D=3 has energy 1.46, a scrambled ordering A=2, B=0, C=3, D=1 has energy 7.05, against a random-permutation average of 4.30 (author-computed toy example)](/imgs/blogs/uncovering-and-shaping-the-latent-representation-of-3d-scene-topology-in-vision-3.webp)

- **Faithful 1D latent** (A=0, B=1, C=2, D=3): three neighbor pairs at latent distance 1 contribute ${3} \times 0.411 = 1.233$; two distance-2 pairs contribute ${2} \times 0.029 \times 4 = 0.232$. Total about 1.46.
- **Scrambled latent** (A=2, B=0, C=3, D=1): the neighbor pairs now sit at latent distances 2, 3 and 2, so they contribute $0.411 \times (4 + 9 + 4) \approx 6.99$. Total about 7.05.
- **Permutation average** over all 24 orderings: 4.30. So the ratios are 0.34 and 1.64.

The paper's real ratios are much closer to 1.

### What the layer sweep shows

![Figure 7 from Wang and Gao (2026): Dirichlet energy divided by its permutation null across decoder layers for Qwen2.5-VL-7B, InternVL3-8B and LLaVA-OV-7B, and the same curve before versus after disentanglement](/imgs/blogs/uncovering-and-shaping-the-latent-representation-of-3d-scene-topology-in-vision-fig3.webp)

All three models dip below the null at middle layers, and the dip deepens after the identity subspace is projected out. The lowest point is around 0.89 (InternVL3-8B, near layer 18). That is a real signal, but a modest one: the middle-layer map is only about 11% more topology-faithful than a random assignment. Compare that with the 0.34 in my toy, where the latent space is a perfect copy of the world.

## Causal check: steering along the spatial axis

Decodable is not the same as used. To test use, the authors fit a ridge probe at Qwen2.5-VL-7B layer 12 that maps an object's pooled activation to normalized 3D coordinates. They take the probe's x-axis direction $v_{\mathrm{axis}}$ (a row of the probe's pseudo-inverse) and a length-matched control $v_\perp$ in the probe's null space. Then they add $\alpha \cdot v$ to one object's tokens and re-read the probe.

![Figure 8 from Wang and Gao (2026): the probe's x-readout shifts linearly with steering magnitude along the probe direction, while a length-matched null-space control produces no shift](/imgs/blogs/uncovering-and-shaping-the-latent-representation-of-3d-scene-topology-in-vision-fig4.webp)

At $\alpha = \pm 0.30$ the readout shifts by about $\pm 0.1$ along $v_{\mathrm{axis}}$ and stays at the noise floor along $v_\perp$. The sign matches $\alpha$ in 90% of trials, against 48.3% for the control. The experiment uses 5 scenes with 3 objects each and 15 trials per cell.

The honest reading is narrower than "the model relies on this subspace". The readout is the probe, not the model's answer, and a probe responding to its own direction is close to true by construction. The informative part is that the shift survives the forward pass and the control does nothing.

## The theory: why Dirichlet energy points at real 3D axes

### Theorem 1: minimizing energy gives Laplacian eigenmaps

Minimizing $E_X(H)$ alone is trivial: collapse every object to one point and the energy is 0. So the paper constrains the singular values, $\sigma_k(H) \geq \epsilon_k$ for $k = 1, \dots, s$ with $\epsilon_1 > \epsilon_2 > \dots > \epsilon_s > 0$. Writing $H = U\Sigma V^\top$, the energy splits as

$$
E_X(H) = \sum_k \sigma_k^2\, u_k^\top L\, u_k
$$

so it is a weighted sum of how "rough" each left singular vector $u_k$ is on the graph. A weighted form of the Ky Fan trace theorem then says the minimizer sets $u_k$ to $z^{(k)}$, the eigenvectors of $L$ with the smallest eigenvalues. After mean-centering, the first one (the constant vector) drops out, and the principal components of the optimal $H$ are the Laplacian eigenvectors $z^{(2)}, z^{(3)}, \dots$, which is exactly the **Laplacian eigenmap** of the scene graph.

In my four-object toy, the second eigenvector of $L$ is $(0.66, 0.26, -0.26, -0.66)$: a smooth, monotone ramp along the line. That ramp is the 1D coordinate, recovered from the graph alone (author-computed).

### Theorem 2: in the continuous limit, eigenmaps become coordinates

As objects multiply and the bandwidth shrinks at the right rate, the eigenvectors converge to eigenfunctions of a weighted Laplace-Beltrami operator. For uniform density on a box, the first three are cosines of $x$, $y$ and $z$: monotone reparameterizations of the Cartesian axes.

### Theorems 3 to 5: what the regularizer buys

- **Realizability (Theorem 3).** If latent space mirrors 3D coordinates, any axis-aligned ordinal question ("is A left of B?") becomes a linear readout, which a transformer's linear head can express.
- **Sample complexity (Theorem 4).** If the task depends only on 3 directions, the excess risk scales as $3/N$ instead of $d/N$, a factor of roughly $d/3$ fewer samples.
- **Risk decomposition (Theorem 5).** Spatial risk falls linearly in $\lambda$ for small regularization weight and is bounded by an $O(\lambda^2)$ term for large weight, predicting an inverted U.

These are clean as math; their link to a 7B VLM rests on assumptions I return to in the critique.

## The cure: one extra loss term

The training loss adds the energy of the extracted spatial features to the usual next-token cross-entropy:

$$
\mathcal{L}(\theta) = \mathcal{L}_{\mathrm{LM}}(\theta) + \lambda_{\mathrm{dir}} \cdot E_X\big(P_\perp H_\ell(\theta)\big)
$$

$P_\perp = I - W_\ell W_\ell^\top$ is the projector from the extraction step, fit once per backbone and frozen. $H_\ell(\theta)$ is the matrix of pooled object activations at layer $\ell$, and $\lambda_{\mathrm{dir}}$ trades the two terms. The appendix says the implementation actually uses the Dirichlet ratio rather than the raw energy, and applies it at 5 consecutive layers with equal weight.

The recipe is small:

| Setting | Value |
| --- | --- |
| Adapter | LoRA rank 16, alpha 32, on q, k, v, o projections |
| Layers trained | Middle band only: Qwen layers 13 to 21, InternVL layers 14 to 22 |
| Data | 2,988 synthetic training video-QA pairs (scene-disjoint split) |
| Steps | 500 at effective batch 4 (about 0.7 epochs) |
| Optimizer | AdamW, learning rate 1e-4, 50-step warmup |
| Compute | 40 to 60 minutes per run on one H100 |
| Seeds | 4 per cell |

The band is the layers with the lowest pre-intervention Dirichlet ratio, so the diagnostic decides where to intervene.

## Results

### Headline numbers

Training uses only SynSpat3D; evaluation is zero-shot on VSI-Bench (egocentric video of real rooms) and MindCube (mental models from limited views).

| Method | Qwen VSI | Qwen MindCube | InternVL VSI | InternVL MindCube |
| --- | --- | --- | --- | --- |
| Naive LoRA (LM loss only) | 29.3 | 41.3 | 36.7 | 45.2 |
| 2D-pixel regularization | 28.7 | 39.8 | 36.5 | 44.7 |
| Text-domain cognitive map | 28.8 | 38.5 | 36.0 | 43.1 |
| **Dirichlet (ours)** | **35.6** | **48.3** | **42.4** | **51.7** |

All numbers are overall accuracy in percent. Gains over naive LoRA are 5.7 to 7.0 points across the four cells.

The 2D-pixel baseline, the same penalty on a graph of pixel distances, does slightly worse than nothing. What helps is specifically the 3D target.

![Table 2 from Wang and Gao (2026): per-task VSI-Bench accuracy for Qwen2.5-VL-7B under naive LoRA, 2D regularization, text-domain cognitive map prediction and the Dirichlet regularizer](/imgs/blogs/uncovering-and-shaping-the-latent-representation-of-3d-scene-topology-in-vision-fig5.webp)

### Where the gains land

For Qwen, the largest gains are on relative direction (easy +12.1, medium +8.4) and absolute distance (+9.4). Object counting does not move (-0.2), and route planning and appearance order gain about 4 points. That pattern fits the story: the regularizer improves "where is it relative to that", not "how many" or "in what order did I see them".

One arithmetic slip in Table 2: the hard relative-direction cell. The naive baseline is 24.5 and the Dirichlet row is 37.2, which is a 12.7-point difference, but the table prints +6.8. Either the cell or the delta is wrong. If 37.2 is right, the paper's headline "up to 12.1%" undersells its own largest gain; if +6.8 is right, the cell should read 31.3. I cannot tell which from the PDF.

### The regularization weight sweep

![Line chart of VSI-Bench overall accuracy versus Dirichlet weight lambda (0, 0.3, 1, 3, 9): Qwen2.5-VL-7B peaks at 35.6 at lambda 3, InternVL3-8B peaks at 42.4 at lambda 1, and both fall below their unregularized baselines at lambda 9](/imgs/blogs/uncovering-and-shaping-the-latent-representation-of-3d-scene-topology-in-vision-4.webp)

Table 4 shows the inverted U that Theorem 5 predicts. Qwen peaks at $\lambda = 3$ (35.6), InternVL at $\lambda = 1$ (42.4), and both fall below baseline at $\lambda = 9$ (28.6 and 35.8). Too much pressure distorts the residual stream and costs language ability.

Here the paper contradicts itself. Appendix H says the sweep was $\lambda \in \{0, 0.1, 0.3, 1, 3\}$ and that the headline Qwen result uses $\lambda = 0.3$. Table 4 includes $\lambda = 9$, omits 0.1, and gives Qwen's 0.3 setting as 29.5, almost no gain, with the headline 35.6 at $\lambda = 3$. Both cannot be true. The appendix also says it fine-tunes "three" VLMs, but no LLaVA-OneVision fine-tuning results appear anywhere.

### What may not transfer

The synthetic scenes have uniform object density, exactly the condition under which Theorem 2 promises clean axes. Real rooms are not uniform, and the paper reports only benchmark scores on them, not the subspace itself. The authors candidly flag gains under 2 points at 4 seeds as exploratory.

## Critique

### What is strong

- **Careful diagnosis.** Probes, variance share and counterfactual flips converge.
- **Simple, reusable extraction.** Averaging plus a projector, no spatial labels needed.
- **Good control.** The 2D-pixel baseline isolates the 3D target.
- **Interpretability as engineering.** The layer-wise Dirichlet curve picks which layers to fine-tune.

### What is weak

- **Internal inconsistencies.** Object counts (6 to 12 in the main text, 3 to 8 in Appendix A), the chosen $\lambda$ and sweep grid, "three" fine-tuned models, and the rel-d-hard delta disagree between sections.
- **The theory is mostly motivation.** Theorem 1 needs a singular-value floor that the language loss only "implicitly" provides. Theorem 2 is a limit in the number of objects, applied to scenes with at most a dozen. Theorem 4 assumes the task lives in exactly 3 dimensions.
- **The effect in latent space is modest.** A best Dirichlet ratio of about 0.89 is far from a crisp map, and the paper does not report the ratio after fine-tuning, which is the most direct check that the cure did what the theory says.
- **Baselines are narrow.** No comparison with methods that add depth inputs or RL; the paper argues orthogonality but does not test stacking.

### The missing ablation

Apply the Dirichlet term without the projector $P_\perp$. If the gain survives, extraction matters for diagnosis but not training; if it vanishes, appearance entanglement is the real obstacle.

### What would change my mind

If post-fine-tuning Dirichlet ratios on real scenes stayed near 0.89 while accuracy rose, I would conclude the regularizer helps by another route, perhaps as a signal about which tokens belong to which object. Conversely, steering along $v_{\mathrm{axis}}$ that flips the model's spoken left/right answers would convince me the language head truly reads this subspace.

Read it beside [the geometry of representational failures in VLMs](/blog/paper-reading/ai-interpretability/the-geometry-of-representational-failures-in-vision-language-models), where overlapping color and shape vectors cause binding errors, and [persistent topological features in LLMs](/blog/paper-reading/ai-interpretability/persistent-topological-features-in-large-language-models), which reads topology with persistent homology instead of a graph Laplacian.

## References

- Haoming Wang and Wei Gao. *Uncovering and Shaping the Latent Representation of 3D Scene Topology in Vision-Language Models.* NeurIPS 2026. arXiv: [https://arxiv.org/abs/2605.07148](https://arxiv.org/abs/2605.07148) (v1 read for this post). Venue page: [https://neurips.cc/virtual/2026/poster/148612](https://neurips.cc/virtual/2026/poster/148612)
- Code: [https://github.com/pittisl/vlm-latent-shaping](https://github.com/pittisl/vlm-latent-shaping)
- Mikhail Belkin and Partha Niyogi. *Laplacian Eigenmaps for Dimensionality Reduction and Data Representation.* Neural Computation, 2003.
- Jihan Yang et al. *Thinking in Space: How Multimodal Large Language Models See, Remember, and Recall Spaces* (VSI-Bench). CVPR 2025.
- Qineng Wang et al. *MindCube: Spatial Mental Modeling from Limited Views.* 2025.
- On this site: [The Geometry of Representational Failures in VLMs](/blog/paper-reading/ai-interpretability/the-geometry-of-representational-failures-in-vision-language-models), [The Geometry of Categorical and Hierarchical Concepts in LLMs](/blog/paper-reading/ai-interpretability/the-geometry-of-categorical-and-hierarchical-concepts-in-large-language-models), [Persistent Topological Features in LLMs](/blog/paper-reading/ai-interpretability/persistent-topological-features-in-large-language-models)
