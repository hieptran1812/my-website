---
title: "Why Adjacent Layers Point the Same Way: Residual Connections, Rotational Symmetry Breaking and Geometric Continuity"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Why the top singular vectors of neighbouring layers line up in trained networks, what residual connections and ReLU each contribute, and why a linear network forms the alignment and then loses it to rotation drift."
tags: ["paper-reading", "geometric-continuity", "singular-vectors", "residual-stream", "symmetry-breaking", "weight-geometry", "interpretability", "transformers", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/why-geometric-continuity-emerges-in-deep-neural-networks-residual-connections-an-fig1.webp"
excerpt: "Neighbouring layers of a trained network share their principal singular directions. This paper traces the effect to two ingredients: residual connections make the gradients agree across layers, and a non-equivariant nonlinearity stops the optimizer from rotating each layer's frame away."
paper:
  title: "Why Geometric Continuity Emerges in Deep Neural Networks: Residual Connections and Rotational Symmetry Breaking"
  authors: "Kyungwon Jeong, Won-Gi Paeng, Honggyo Suh"
  venue: "NeurIPS 2026 (poster); read from arXiv 2605.04971v2"
  url: "https://arxiv.org/abs/2605.04971"
---

> [!tldr]
> **Claim.** In trained deep networks, the top singular vector of one layer's weight matrix points almost the same way as the next layer's. The paper calls this *geometric continuity* and traces it to two necessary ingredients: residual connections, which make every layer receive nearly the same gradient, and a nonlinearity that breaks rotational symmetry, which locks all layers into one shared coordinate frame.
>
> **Why it matters.** Layer pruning, cross-layer sharing and model merging assume neighbouring layers live in compatible coordinates. This paper says when that holds, and why it fails for the value projection.
>
> **Most surprising result.** A residual network with no activation *does* form near-perfect continuity early (0.99 at epoch 1 under small initialization), then loses it to about 0.19 as the layers' frames drift along directions where the loss is exactly flat.
>
> **Where it is thin.** The causal story rests on a 16-layer MNIST MLP; the transformer evidence is single-seed at 34M parameters plus weight snapshots, and the metric's absolute scale shifts between recipes.

I read the arXiv v2 (dated 26 Oct 2026), which carries the NeurIPS 2026 camera-ready header. Every number below is from that version unless I mark it as author-computed.

## The observation: neighbouring layers share a direction

Take any weight matrix $W$ and run a singular value decomposition. The top right singular vector $v_1$ is the input direction the layer amplifies most. The top left singular vector $u_1$ is the output direction it writes that amplified signal into. Do this for every layer and you get one arrow per layer.

In Llama-3.1-8B these arrows do not jump around. The query projection's $v_1$ at layer 12 points almost the same way as at layer 13, and plotted with PCA the arrows trace a smooth curve instead of a random cloud. Figure 1 shows the same in the toy model behind every causal experiment.

![Figure 1 from Jeong, Paeng and Suh (2026): 3D PCA of each layer's top right singular vector in a 16-layer MLP. Before training the points are random; with residual connections and ReLU they form a smooth trajectory; removing either ingredient breaks it.](/imgs/blogs/why-geometric-continuity-emerges-in-deep-neural-networks-residual-connections-an-fig1.webp)

Panel (b) is the healthy network, with continuity 0.957 on this run. Panel (c) keeps the skip connections but deletes the activation and drops to 0.220. Panel (d) keeps ReLU but deletes the skips and lands at 0.348. Panel (a), before training, is 0.042. The whole paper is an attempt to explain why (b) needs *both* ingredients.

Prior work saw pieces: Li and Papyan found residual *Jacobians* align across depth, and Ji and Telgarsky proved a layer-to-layer handoff alignment in deep linear nets. New here is the claim that skips alone are not enough for the *weights*, plus a mechanism for the missing piece.

## Measuring continuity

**The problem.** We want one number that says whether neighbouring layers agree on their main direction.

**The analogy.** Sixteen people in a line, each pointing a flashlight. If each points roughly where the previous one did, the beams form a smooth fan. Continuity is the average agreement between neighbours.

**The math.** For weight matrices $W^{(1)}, \dots, W^{(L)}$, with $v_1^{(l)}$ the top right singular vector of layer $l$:

$$
\mathrm{Continuity}(v_1) = \frac{1}{L-1} \sum_{l=1}^{L-1} \left| \cos\!\left(v_1^{(l)}, v_1^{(l+1)}\right) \right|
$$

The absolute value is there because singular vectors have no preferred sign: $(u, v)$ and $(-u, -v)$ describe the same component. $L$ is the number of layers. The $u_1$ version swaps in left singular vectors. A value near 1 means smooth; for random unit vectors in dimension $d$ the expected value is about $\sqrt{2/(\pi d)}$.

**Tiny example.** In the toy MLP the hidden width is $d = 256$, so random directions give $\sqrt{2/(256\pi)} \approx 0.050$ (author-computed). That matches the paper's untrained and no-residual numbers, which sit at 0.04 to 0.05. For Llama's $d = 4096$ the floor is about 0.0125, which is the random level the appendix quotes for V.

![Two panels on a unit circle. Left: four layers' top singular vectors fan within a narrow angle, adjacent cosines near 1 (continuity 0.96). Right: before training they scatter, adjacent cosines near 0 (continuity 0.04).](/imgs/blogs/why-geometric-continuity-emerges-in-deep-neural-networks-residual-connections-an-1.webp)

**Two variants.** Since $v_1$ may not dominate the matrix, the paper also averages the alignment of *all* singular directions, weighted by their share of the squared Frobenius norm:

$$
\mathrm{Continuity}_{\sigma^2} = \frac{1}{L-1} \sum_{l=1}^{L-1} \sum_{k=1}^{K} \frac{\big(\sigma_k^{(l)}\big)^2}{\sum_j \big(\sigma_j^{(l)}\big)^2} \left| \cos\!\left(v_k^{(l)}, v_k^{(l+1)}\right) \right|
$$

Here $\sigma_k^{(l)}$ is the $k$-th singular value of layer $l$ and $K$ is the number of singular directions. When one singular value dominates this collapses to the $v_1$ metric; when the spectrum is flat every direction counts equally. The second variant is the rotation-invariant signal-flow alignment $s_l = |\cos(u_1^{(l)}, v_1^{(l+1)})|$ from Ji and Telgarsky, which asks whether layer $l$ hands its output direction to layer $l+1$'s input.

**When it fails.** The metric is frame-sensitive on purpose, because pruning, sharing and merging act on raw weights. The authors' demonstration: Haar-random rotations of every weight leave every singular-value spectrum unchanged, yet destroy the ReLU network (accuracy 0.976 to 0.10). A rotation-invariant summary cannot tell those two apart.

## The testbed

Almost every causal claim comes from one instrument:

| Component | Setting |
| --- | --- |
| Architecture | Residual MLP, width 256, 16 layers, $h_{l+1} = h_l + \mathrm{act}(W_l h_l)$, no bias |
| Data | MNIST, standard 60K / 10K split |
| Optimizer | Adam, learning rate ${10}^{-3}$, batch 128, 20 epochs |
| Seeds | 3 (42, 123, 777) unless noted |
| Baseline accuracy | 97.6% for Res+ReLU (deliberately untuned) |
| Compute | Under 10 minutes per run on one A100 or H200 |

The authors call it an instrument, not a classifier: depth buys no accuracy on MNIST, only sixteen matrices to compare. They sweep 21 configurations toggling skips, activation and LayerNorm.

## Condition 1: residual connections make the gradients agree

**The problem.** For neighbouring weights to end up pointing the same way, something must push them the same way.

**The analogy.** Think of a relay team where every runner hears the coach through the same loudspeaker. Even if they start facing different directions, they all get the same instruction.

**The mechanism.** In a residual block the backward signal into layer $l$ includes an identity path:

$$
\frac{\partial \mathcal{L}}{\partial h_l} = \frac{\partial \mathcal{L}}{\partial h_{l+1}} \left( I + \frac{\partial f_l}{\partial h_l} \right)
$$

$\mathcal{L}$ is the loss, $h_l$ the hidden state entering block $l$, $f_l$ the residual branch and $I$ the identity. The identity term passes the error through unchanged, so adjacent layers get nearly the same gradient direction.

**The evidence.** In Res+ReLU the gradient's $v_1$ continuity is 0.95 at the first backward pass, before any weight moves; the weight's is 0.04 and climbs to 0.96 over training. Delete the skips and gradient continuity ends at 0.05 to 0.07 (random), weight continuity at 0.04 to 0.36.

**When it fails.** A coherent gradient is necessary but not sufficient, as the next experiment shows.

## The critical experiment: Res+None

Keep the skips, remove the activation: $h_{l+1} = h_l + W_l h_l$. The cumulative gradient still has $v_1$ continuity 0.851, yet the final weights reach only 0.257, against 0.959 for Res+ReLU. Across the whole spectrum it is starker: the per-step gradient's $\sigma^2$-weighted alignment is 0.928, the weight's 0.059.

![Grouped bars for seven configurations comparing cumulative-gradient continuity with final weight continuity. Res+None, Res+Perm and Res+Leaky 0.5 have coherent gradients but low weight continuity; Res+ReLU keeps both near 0.96; NoRes+ReLU has neither.](/imgs/blogs/why-geometric-continuity-emerges-in-deep-neural-networks-residual-connections-an-2.webp)

The paper names the lost part directly. Let $\bar{G}_l = \sum_t G_l^{(t)}$ be layer $l$'s raw gradient summed over every step. Then the transfer gap is

$$
\Delta_{GW} = \mathrm{cont}\big(v_1(\bar{G}_l)\big) - \mathrm{cont}\big(v_1(W_l)\big)
$$

For Res+ReLU, $\Delta_{GW} = 0.003$: essentially full transfer. For Res+None it is 0.594. Something is erasing the gradient's agreement on its way into the weights.

## Why linear layers drift: the flat orbit

**The problem.** Why would a perfectly coherent signal fail to stick?

**The analogy.** Picture a marble in a circular trough, like a race track with a flat floor. Push it toward the track and it settles. Push it *along* the track and nothing pushes back, because every point on the track is equally low. Tiny sideways nudges add up, and the marble wanders.

**The mechanism.** Two stacked linear layers have a hidden symmetry. For any orthogonal matrix $R$, $(W_l R^\top)(R W_{l-1}) = W_l W_{l-1}$. You can rotate the space between the layers, rotate the next layer back, and the network computes exactly the same function. Each such family of equivalent weights is an orbit, and along it the loss is perfectly flat.

**Worked micro-example (author-computed).** Let $d = 2$ and $W_1 = W_2 = \mathrm{diag}(2, 1)$. Both have $v_1 = e_1$, so continuity is 1. Insert a 90 degree rotation $R$. The product $(W_2 R^\top)(R W_1)$ is unchanged, but the right singular vectors of $W_2 R^\top$ are the old ones rotated by $R$, so its $v_1$ becomes $e_2$. The cosine with $e_1$ is now 0. Same function, continuity gone.

Skip connections block this simple insertion, because the identity terms couple $R$ to the product: $(I + W_l R^\top)(I + R W_{l-1})$ is not equal to $(I + W_l)(I + W_{l-1})$ in general. But they do not block a subtler move. Write each block as $T_l = I + W_l$ and conjugate it:

$$
T_l \;\mapsto\; M_l \, T_l \, M_{l-1}^{-1}, \qquad M_0 = M_L = I
$$

Here $M_1, \dots, M_{L-1}$ are any invertible matrices. The inner $M$'s cancel in the product, so the function is exactly unchanged, with or without skips. The flat set has dimension $(L-1)d^2$, which for this network is ${15} \cdot 256^2 \approx 9.8 \times 10^5$ directions. That is why Res+None still drifts.

**Why Adam pushes along it.** Every gradient is orthogonal to these flat directions. But Adam rescales each coordinate separately, which is not rotation-equivariant, so its *update* picks up flat-orbit components the gradient never had: 38% of the update norm at epoch 1, peaking at 86% by epoch 21. Nothing resists them, so they accumulate.

![Two loss landscapes from above. Left: a ring-shaped flat valley where every point is the same function and the layer frame wanders along the ring. Right: a single bowl where rotating the frame raises the loss and the frame returns to the centre.](/imgs/blogs/why-geometric-continuity-emerges-in-deep-neural-networks-residual-connections-an-4.webp)

## Condition 2: a nonlinearity pins the frame

**The mechanism.** Put a nonlinearity $\sigma$ inside the branch, $h \mapsto h + \sigma(W_l h)$. The conjugation now survives only if $\sigma(Mz) = \tilde{M}\sigma(z)$ for some matching $\tilde{M}$. For element-wise ReLU, the only such $M$ are permutations and positive rescalings, and the residual path forces one global rescaling that the embedding and head absorb. For GELU, SiLU and Tanh even that disappears.

So rotating one layer's frame relative to its neighbour now costs loss: by about $\tfrac{\theta^2}{2}\kappa$ for a rotation $R = \exp(\theta \Omega)$ with $\Omega$ skew-symmetric, where the curvature $\kappa$ grows with how non-equivariant $\sigma$ is on the real pre-activations. That is frame pinning. The paper offers this as an argument, not a theorem; no new proofs are claimed.

**Formation versus retention.** The cleanest evidence is a small-initialization run (weights start at standard deviation 0.0001, 50 epochs), where the first epoch's update dwarfs the initial weights.

![Figure 2 from Jeong, Paeng and Suh (2026): per-layer rotation of each weight's top singular vector away from its epoch-1 direction, and inter-layer weight and gradient continuity, for Res+None and Res+ReLU under small initialization.](/imgs/blogs/why-geometric-continuity-emerges-in-deep-neural-networks-residual-connections-an-fig3.webp)

At epoch 1, Res+None's weight continuity is 0.99. Gradient coherence alone *forms* the structure. By epoch 15 it has collapsed to about 0.19: each layer's $v_1$ has rotated 83 to 90 degrees from where it started, in mutually unrelated directions. Res+ReLU's layers rotate only 15 to 31 degrees, together, and keep about 0.95.

Weight continuity collapses first (epochs 5 to 13); gradient continuity follows abruptly at epoch 15. Accuracy dips from 0.92 to 0.61 and recovers to 0.92 *without* the continuity returning: a structurally different solution that works as well.

**Is drift the cause?** The authors project the flat-orbit component out of every Adam update. Continuity then holds at 0.83 to 0.93 through the window where the baseline falls to 0.16, and the accuracy crash disappears. Removing only 70% merely delays the collapse (epoch 14 to 26); releasing the projection at epoch 25 lets it collapse by epoch 43. Cumulative motion along the orbit drives it, not a threshold event.

The converse holds too. Function-preserving rotations injected into a trained Res+None network drop continuity from 0.17 to 0.05 at zero accuracy cost. In Res+ReLU the same injection drops accuracy to 0.10 at the largest angle while the gradient norm grows nearly four orders of magnitude.

## Nonlinearity is not enough: the equivariance error

**The problem.** Maybe the active ingredient is just "being nonlinear." The paper separates nonlinearity from symmetry breaking with two controls.

**Nonlinear but rotation-equivariant.** The activation $\sigma(x) = \hat{x}\,\lVert x \rVert^{\alpha}$ only changes a vector's length, never its direction relative to the axes, so $\sigma(Rx) = R\sigma(x)$ exactly for every rotation. At $\alpha = 0$ it is genuinely nonlinear. It reaches weight continuity 0.435: above the linear 0.257 but less than half of ReLU's 0.959. No 3-seed mean in a sweep of $\alpha$ from 1 to 0 exceeds 0.45.

**Symmetry-breaking but linear.** A fixed element-wise scaling (Diag) or a fixed permutation (Perm) breaks rotational symmetry without being nonlinear. They land at 0.163 and 0.138, at or below Res+None. The layers still compose linearly, so the conjugation freedom survives.

**Making it continuous.** To quantify how much an activation breaks the symmetry, the paper defines an equivariance error on the trained network's own pre-activations $z$:

$$
\mathrm{eq\text{-}err}(\sigma) = \frac{\mathbb{E}_{z,\,R}\, \lVert \sigma(Rz) - R\,\sigma(z) \rVert^2}{\mathbb{E}\, \lVert \sigma(z) \rVert^2}
$$

$R$ is drawn uniformly from the orthogonal group. Zero means the activation commutes with every rotation.

**Tiny example (author-computed).** Take ReLU in 2D, $z = (1, -1)$ and $R$ the 90 degree rotation $(x, y) \mapsto (-y, x)$. Then $Rz = (1, 1)$, so $\sigma(Rz) = (1, 1)$. Meanwhile $\sigma(z) = (1, 0)$ and $R\sigma(z) = (0, 1)$. The difference is $(1, 0)$ with squared norm 1, against $\lVert\sigma(z)\rVert^2 = 1$: a ratio of 1 for this one pair. For the radial activation above the difference is exactly zero for every pair.

![Figure 13 from Jeong, Paeng and Suh (2026): equivariance error (symlog x axis) against weight v1 continuity for all 21 configurations. Nonlinear residual activations rise with equivariance error; linear breakers Diag and Perm stay low despite nonzero error.](/imgs/blogs/why-geometric-continuity-emerges-in-deep-neural-networks-residual-connections-an-fig5.webp)

Across the 12 nonlinear residual configurations without normalization, eq-err and weight continuity have Spearman correlation +0.89. The LeakyReLU family is the sharpest test. Every slope ${0} \lt a \lt 1$ has the same symmetry group, yet continuity runs from 0.19 to 0.91 across slopes. The group-theoretic classification is too coarse; the continuous error is what tracks the outcome.

Matched controls rule out confounders. At matched nonlinearity the equivariant control reaches 0.435 and LeakyReLU(0.1) 0.911; at matched accuracy, Tanh and LeakyReLU(0.7) differ 3.5 times in continuity.

**Where the loss happens.** Linear configurations have coherent cumulative gradients (about 0.85) but lose 0.59 to 0.70 in transfer: drift. The equivariant control transfers fully ($\Delta_{GW} = 0.045$) but its cumulative gradient is only 0.480 coherent. Its loss is upstream.

## Results

Here is the core of Table 1, the 21-configuration ablation.

![Table 1 from Jeong, Paeng and Suh (2026): the ablation grouped by symmetry class, with equivariance error, accuracy, cumulative-gradient continuity, weight v1, weight sigma-squared alignment, transfer gap, signal-flow alignment and weight u1.](/imgs/blogs/why-geometric-continuity-emerges-in-deep-neural-networks-residual-connections-an-fig2.webp)

| Configuration | Symmetry class | Acc | Gradient $v_1$ | Weight $v_1$ | Weight $\sigma^2$ | Gap $\Delta_{GW}$ |
| --- | --- | --- | --- | --- | --- | --- |
| Res+None | equivariant, linear | 0.909 | 0.851 | 0.257 | 0.061 | +0.594 |
| Res+EqNL | equivariant, nonlinear | 0.957 | 0.480 | 0.435 | 0.311 | +0.045 |
| Res+Perm | breaks symmetry, linear | 0.914 | 0.840 | 0.138 | 0.057 | +0.702 |
| Res+Tanh | non-equivariant nonlinear | 0.970 | 0.915 | 0.846 | 0.283 | +0.069 |
| Res+ReLU | non-equivariant nonlinear | 0.976 | 0.961 | 0.959 | 0.249 | +0.003 |
| Res+None+LN | normalization only | 0.924 | 0.733 | 0.665 | 0.315 | +0.068 |
| NoRes+ReLU | no residual | 0.727 | 0.106 | 0.360 | 0.088 | −0.255 |

Three findings deserve a line each.

- **Activation and LayerNorm break symmetry differently.** ReLU concentrates continuity in $v_1$ (0.959, $\sigma^2$ 0.249). LayerNorm alone spreads it: $v_1$ 0.665 but the highest $\sigma^2$ alignment in the table (0.315).
- **Update size matters too.** With Adam's adaptive scaling off ($\beta_2 = 0$, $\epsilon = 1$), updates stay small and continuity is 0.047; shrinking the initialization to 0.0001 recovers 0.958. The weight inherits the gradient's direction only once the update dominates the initialization.
- **Depth is not the cause.** ReLU continuity is 0.822 at 4 layers and saturates near 0.95; the linear control stays low at every depth.

## Transformers: read from the stream, write to the stream

The second half of the paper asks where continuity lives in a transformer. A block has seven projections. Q, K, V, Gate and Up read from the residual stream; O and Down write back to it.

![Figure 3 from Jeong, Paeng and Suh (2026): the residual-stream read/write structure of a transformer block. Q, K, V, Gate and Up read from the stream, O and Down write to it, and softmax and the MLP activation are the nonlinearities.](/imgs/blogs/why-geometric-continuity-emerges-in-deep-neural-networks-residual-connections-an-fig4.webp)

The prediction: a projection is continuous in whichever space faces the shared residual frame, and only if a nonlinearity sits next to it. Readers face the stream with their *input* side ($v_1$), writers with their *output* side ($u_1$). V is the odd one out: softmax acts on the QK scores, so nothing nonlinear touches V's own coordinates.

The pattern in pretrained Llama-3.1-8B (32 layers, $d = 4096$, mean over 31 adjacent pairs) matches:

| Projection | Faces stream with | Llama-3.1-8B | Small model, SiLU | Small model, no MLP activation |
| --- | --- | --- | --- | --- |
| Q | input $v_1$ | 0.82 | 0.405 | 0.492 |
| K | input $v_1$ | 0.77 | 0.627 | 0.668 |
| Gate | input $v_1$ | 0.80 | 0.662 | 0.366 |
| Up | input $v_1$ | 0.61 | 0.225 | 0.359 |
| O | output $u_1$ | 0.89 | 0.129 | 0.221 |
| Down | output $u_1$ | 0.70 | 0.554 | 0.517 |
| V | input $v_1$ | 0.13 | 0.209 | 0.237 |

The small model is a 34M-parameter, 8-layer Llama-style transformer trained for 10,000 steps on WikiText-103. Two interventions make the account causal rather than merely consistent. Removing the MLP activation drops Gate's continuity from 0.662 to 0.366 while perplexity moves only from 41.9 to 43.2. Adding a SiLU to V's output lifts V's $u_1$ from 0.04 to 0.47 and $v_1$ from 0.20 to 0.33, at no perplexity cost beyond seed noise (3 seeds).

The same split shows up in a ViT, which has a full grid of input and output numbers:

![Heatmap of adjacent-layer continuity in ViT-Base/16 for Q, K, V, O, MLP-in and MLP-out on the input side and output side. Reading projections are dark on the input row, writing projections on the output row, and V stays light.](/imgs/blogs/why-geometric-continuity-emerges-in-deep-neural-networks-residual-connections-an-3.webp)

Four of five extra language models (1.5B to 70B) repeat the pattern; in Gemma-3-12B the O and Down output vectors are scattered. Per head, across 12 models, V is the least continuous reading projection every time.

## What is load-bearing and might not transfer

The mechanism leans on Adam: per-coordinate preconditioning puts update mass on flat directions. Under SGD with momentum the ordering is unchanged, but the authors note those runs do not test whether SGD drifts along the orbit.

The drift dynamics are shown only under small initialization. At standard initialization Res+None never forms high continuity, so "forms then collapses" is observed in one regime and inferred elsewhere.

The absolute numbers are not constants. Across recipes Res+ReLU ranges 0.93 to 0.97, but Res+None ranges 0.04 to 0.64. Read the metrics as comparisons between conditions, as the authors advise.

## Critique

**What is strong.** The two controls (equivariant but nonlinear, linear but symmetry-breaking) separate two ideas most papers would conflate. The earlier radial control turned out to be numerically the identity at the operating scale; the authors say so, replace it, and keep the old row visible. The projection experiment is a real intervention. And $\Delta_{GW}$ tells you whether a failure happened in the gradient or in the drift.

**What is weak or inconsistent.**

- ReLU's equivariance error is unstable: 131 to 232 across three seeds, 214 and 264 for two seed-42 runs. The +0.89 Spearman is rank-based and survives this, but "sets the pinning strength continuously" claims more than a rank correlation shows at the high end.
- LeakyReLU is not monotone at small slopes: slope 0.9 gives 0.265 and slope 0.7 gives 0.194 despite a larger eq-err. The paper's caption only claims a rise above eq-err of about 0.1.
- Same configuration, different numbers: Res+None's weight $v_1$ is 0.257 (Table 1), 0.217 (Table 11) and 0.167 (a seed-42 re-run). The Figure 2 accuracy dip reaches 0.61; a separate implementation of that setting crashes to 0.09. All disclosed, but worth knowing when comparing tables.
- "Gradient continuity" means three things: about 0.95 at the first backward pass, 0.792 per-step for Res+ReLU (Table 10), 0.961 cumulative (Table 1). Res+None has the *highest* per-step value (0.927). Not contradictions, but easy to mix up.
- The Q and K claims are indirect, the small-transformer ablations are single-seed, and drift was never measured at scale. The Llama evidence is a weight snapshot, consistent with the mechanism but not a test of it.

**Missing ablation.** A rotation-equivariant optimizer on Res+None. If drift needs Adam's coordinate-wise preconditioning, that run should keep continuity with no nonlinearity at all.

**What would change my mind.** If Res+None under a rotation-equivariant optimizer still lost its continuity, I would stop believing that orbit drift, rather than some other property of linear networks, erases the structure. Conversely, a pruning or weight-sharing result that respects the read/write frames and beats a frame-agnostic baseline would make the practical claims real. The only probe so far: averaging adjacent weight pairs costs Res+ReLU 0.06 accuracy, against 0.19 for Tanh and 0.30 for LeakyReLU(0.7).

## Why this matters for interpretability

For anyone reading weights, the message is about coordinates. Comparing a direction at layer 12 with one at layer 13 is meaningful on the input side of Q, K, Gate and Up and the output side of O and Down. For V you need the composite $W_O W_V$, whose left vectors reach 0.80 (O: 0.89). This sits next to the [linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis) and the [geometry-aware similarity metrics](/blog/paper-reading/ai-interpretability/geometry-aware-similarity-metrics-for-neural-representations-on-riemannian-and-s) paper from this cluster; the [vectors and dot products primer](/blog/machine-learning/mathematics/vectors-dot-products-and-the-geometry-of-embeddings) covers the background.

The deeper point: a regularity you see in a trained model can be a gauge choice rather than a learned fact. In a linear network continuity is one point on a flat orbit, removable for free. With ReLU it is pinned to the function. Before reading meaning into a direction, ask which world you are in.

## References

- Kyungwon Jeong, Won-Gi Paeng, Honggyo Suh. *Why Geometric Continuity Emerges in Deep Neural Networks: Residual Connections and Rotational Symmetry Breaking.* NeurIPS 2026. [arXiv:2605.04971](https://arxiv.org/abs/2605.04971) (v2 read for this post). Venue page: [neurips.cc/virtual/2026/poster/152913](https://neurips.cc/virtual/2026/poster/152913).
- Code: [github.com/smallhours19/geometric-continuity](https://github.com/smallhours19/geometric-continuity) (MIT).
- Ji and Telgarsky. *Gradient descent aligns the layers of deep linear networks.* ICLR 2019.
- Li and Papyan. *Residual alignment: Uncovering the mechanisms of residual networks.* NeurIPS 2023.
- Godfrey et al. *On the symmetries of deep learning models and their internal representations.* NeurIPS 2022.
