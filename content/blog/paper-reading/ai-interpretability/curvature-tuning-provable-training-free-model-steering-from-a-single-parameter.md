---
title: "Curvature Tuning: Steering a Frozen Network by Bending Its ReLUs with One Number"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Curvature Tuning swaps every ReLU in a frozen network for a smooth unit controlled by a single β, why that changes the curvature of the decision boundary without touching a weight, what the Sobolev projection theorem actually proves, and how the transfer and robustness numbers hold up."
tags: ["paper-reading", "interpretability", "curvature-tuning", "spline-theory", "activation-functions", "decision-boundary", "parameter-efficient-finetuning", "adversarial-robustness", "representation-geometry", "neurips-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Curvature Tuning: Provable Training-free Model Steering From a Single Parameter"
  authors: "Leyang Hu, Matteo Gamba, Randall Balestriero"
  venue: "NeurIPS 2025 (read from arXiv 2502.07783v5)"
  url: "https://arxiv.org/abs/2502.07783"
---

> [!tldr]
> - **Claim.** Every fine-tuning method you know changes weights. Curvature Tuning (CT) changes nothing but the activation function: it swaps each ReLU for a smooth "CT Unit" whose shape is set by one number β. At β = 1 you get the original ReLU network back; as β falls toward 0 the network bends smoothly toward a straight line.
> - **Why it matters.** A ReLU network is a piecewise-linear map, so its decision boundary is made of flat facets. CT adds curvature between those facets without retraining, which gives a one-knob, backprop-free steering method (S-CT) and, if you let every neuron learn its own β, a tiny fine-tuning method (T-CT).
> - **The surprising result.** On ResNet-18 across 12 transfer datasets, T-CT with 3,968 trainable parameters averages 78.26% accuracy versus 73.64% for rank-1 LoRA with 35,923. And one shared β, searched over a grid, lifts ImageNet ℓ∞ robust accuracy of a ResNet-152 from 0.30% to 13.53%.
> - **Where it fails.** On Swin transformers T-CT trails LoRA by more than 4 points. The headline robustness percentages (1032.64%, 1494.46%) are averages of per-dataset ratios that a near-zero baseline blows up, and β for robustness was picked by the very metric being reported.

I read this paper from the arXiv version (2502.07783v5, January 2026), which carries the NeurIPS 2025 camera-ready header. Every number below comes from that PDF unless I label it as author-computed.

## The question: what if you steered the nonlinearity instead of the weights?

Parameter-efficient fine-tuning (PEFT) methods (adapters, prefix-tuning, LoRA) differ in *which* weights they touch, but the paper's opening observation is that they all touch weights. The activation function, which is where the network's nonlinearity and hence its expressivity come from, is treated as fixed furniture.

The authors come from the spline view of deep networks (Balestriero and Baraniuk's line of work). In that view a ReLU network is a machine that cuts input space into convex regions and applies a different affine map in each. Its decision boundary is therefore a patchwork of flat pieces. LoRA can move those pieces and add a few more, but the result is still flat pieces. CT asks a different question: what if you could round the corners?

![Figure 1 from Hu, Gamba and Balestriero (2025): a pretrained MLP is steered by replacing ReLU with a β-parameterized activation; as β goes from 1.0 to 0.5 the classification boundary (top) and the regression fit (bottom) become smoother, with no weight changed](/imgs/blogs/curvature-tuning-provable-training-free-model-steering-from-a-single-parameter-fig1.webp)

Figure 1 is the whole idea: with every weight of a trained MLP frozen, the ReLUs are swapped for the paper's smooth unit at β = 0.9 and β = 0.5. The classification boundary goes from jagged to rounded, and the regression curve goes from a polyline to something that hugs the target. No gradient step happened.

The steering knob has a geometric meaning you can state in one sentence: β sets how much the model's input-output map is allowed to curve. LoRA's rank and scale have no such reading.

## Background: a ReLU network is an affine spline

**The analogy.** Think of a geodesic dome. It looks round from a distance, but up close every panel is flat and every bend lives on a seam. A ReLU network's function looks like the dome: flat panels (affine regions) joined at seams (where some neuron flips on or off).

**The mechanism.** An affine spline is parameterized by a slope matrix $A$, offsets $b$ and a partition $\Omega = \{\omega_1, \dots, \omega_R\}$ of input space into $R$ regions:

$$
s[A, b, \Omega](x) = \sum_{r=1}^{R} \left( \langle A_{r,\cdot}, x \rangle + b_r \right) \mathbb{1}\{x \in \omega_r\}
$$

Here $x \in \mathbb{R}^D$ is the input, $A_{r,\cdot}$ is the slope row for region $r$, $b_r$ its offset, and the indicator picks the one region $x$ falls in. A *max-affine* spline drops the explicit partition and just takes the largest affine piece:

$$
s[A, b](x) = \max_{r = 1 \dots R} \left( \langle A_{r,\cdot}, x \rangle + b_r \right)
$$

A single ReLU unit is the simplest case: two pieces, zero and $w^\top x + b$, and the output is their max. The key result the paper leans on (Theorem A.1, from earlier spline-theory work) is that any layer made of a linear operator followed by a convex piecewise-affine nonlinearity (ReLU, leaky ReLU, max pooling, maxout, with or without skips) is a max-affine spline operator. Stack them and you get an affine spline operator: affine inside each region, globally nonconvex.

**Why it matters for curvature.** Inside a region the Hessian of a ReLU network is exactly zero. All the "bending" is concentrated on region boundaries, where the gradient jumps. So a ReLU network has zero curvature almost everywhere, and any curved target must be approximated by adding more flat panels.

## The motivating example: you cannot fine-tune your way to a circle

The paper makes this concrete with a toy problem. Two classes live in $\mathbb{R}^2$: an inner disk of radius $\tfrac{1}{2}$ and an outer ring between radii $\tfrac{3}{2}$ and ${2}$. The max-margin boundary is the unit circle. A perfect classifier $f$ would output exactly zero along that circle.

The authors measure the error as the line integral of $|f|$ along the circle, parameterized by $\gamma(t) = (\cos 2\pi t, \sin 2\pi t)$:

$$
e = \int_0^1 |f(\gamma(t))| \, \lVert \gamma'(t) \rVert \, dt
$$

Because $f$ is affine on each region, the circle gets chopped into arcs, one per region it crosses, and the integral splits into a sum over arcs with breakpoints $t_0 \le t_1 \le \dots \le t_{r'+1}$. The paper's derivation (Section C.2) shows each arc contributes a non-negative term, and the error only goes to zero when every arc shrinks to zero length, meaning infinitely many breakpoints.

![Redrawn: the same unit-circle task under a ReLU network (left), whose boundary is a polygon of straight pieces with error concentrated in the gaps, and after CT (right), where the same weights produce a smooth curve that hugs the circle](/imgs/blogs/curvature-tuning-provable-training-free-model-steering-from-a-single-parameter-2.webp)

That is the punchline of the example. If a ReLU network has reached its best possible error $e > 0$ for its size, LoRA or any other weight update still returns a ReLU network: still a polygon, still a positive error. Driving the error down by weight updates means more neurons. CT takes the orthogonal route: keep the neurons and let the seams bend.

A small worked sense of scale (author-computed, not from the paper): a regular polygon with $n$ sides inscribed in the unit circle leaves a maximum radial gap of ${1 - \cos(\pi / n)}$. At $n = 8$ that is about 0.076; at $n = 32$ it is about 0.0048. Halving the gap costs roughly 1.4 times as many pieces, so a flat-panel approximator pays steadily for every bit of curvature it imitates.

![Figure 2 from Hu, Gamba and Balestriero (2025): a 2-layer MLP of width 7 (a) after pretraining, (b) after LoRA fine-tuning with rank 1, and (c) after Trainable CT; LoRA moves the facets while CT smooths them toward the optimal boundary](/imgs/blogs/curvature-tuning-provable-training-free-model-steering-from-a-single-parameter-fig2.webp)

After another 4,000 steps, LoRA's boundary is still visibly faceted while Trainable CT's is round.

## Technique 1: smoothing the spline two ways

**The problem.** We want a family of activations, indexed by one number, that equals ReLU at one end and gets smoothly rounder as the number moves. The paper derives two such families from the max-affine view and then notices both are biased.

### Smoothing the region assignment

Split a max-affine unit into two steps. First, a vector-quantization step picks the winning region $r^* = \arg\max_r (\langle A_{r,\cdot}, x\rangle + b_r)$, encoded as a one-hot selector $t$. Second, the unit outputs $\sum_r t_r (\langle A_{r,\cdot}, x\rangle + b_r)$.

Now soften the first step. Instead of a hard argmax, solve an entropy-regularized selection over the probability simplex $\Delta_R$:

$$
t^\beta = \arg\max_{t \in \Delta_R} \left[ \beta \sum_{r=1}^{R} t_r \left( \langle A_{r,\cdot}, x \rangle + b_r \right) + (1 - \beta) H(t) \right]
$$

where $H(t)$ is Shannon entropy. The closed form is a softmax with temperature $(1-\beta)/\beta$:

$$
t^\beta_r = \frac{\exp\left( \frac{\beta (\langle A_{r,\cdot}, x\rangle + b_r)}{1 - \beta} \right)}{\sum_{i=1}^{R} \exp\left( \frac{\beta (\langle A_{i,\cdot}, x\rangle + b_i)}{1 - \beta} \right)}
$$

For a ReLU (pieces zero and $x$), this gives $\sigma\!\left(\tfrac{\beta x}{1-\beta}\right) \cdot x$, where $\sigma$ is the sigmoid. At β = 0.5 the slope inside the sigmoid is 1, so the unit is exactly SiLU. As β goes to 1 the sigmoid becomes a step and you recover ReLU. As β goes to 0 the sigmoid flattens to one half and the unit becomes the line $x/2$.

### Smoothing the max itself

The other classic move is to replace max with log-sum-exp. Parameterized to match:

$$
(1 - \beta) \ln \sum_{r=1}^{R} \exp\left( \frac{\langle A_{r,\cdot}, x \rangle + b_r}{1 - \beta} \right)
$$

For a ReLU this is a Softplus with sharpness $\tfrac{1}{1-\beta}$. Again β near 1 gives ReLU.

### The catch: opposite mean shifts

The paper's crucial observation is that the two smoothings err in opposite directions. The SiLU-style unit sits *below* ReLU (it dips negative for negative inputs). The Softplus-style unit sits *above* ReLU (it is positive everywhere). In a deep frozen network, a consistent per-layer offset compounds, and the downstream weights were never trained to absorb it.

![Figure S1 from Hu, Gamba and Balestriero (2025): ReLU smoothed by region assignment (left, curves bend below ReLU), by smoothing the max (middle, curves sit above), and by their combination (right), colored by β](/imgs/blogs/curvature-tuning-provable-training-free-model-steering-from-a-single-parameter-fig3.webp)

## Technique 2: the CT Unit, a convex mix that cancels the bias

**The analogy.** If one scale reads 100 grams heavy and another reads 100 grams light, averaging them gives the true weight. CT averages the two smoothings.

**The mechanism.** The CT Unit (CTU) is:

$$
\varphi_{\beta, c}(x) = c \cdot \sigma\!\left( \frac{\beta x}{1 - \beta} \right) \cdot x \; + \; (1 - c) \cdot (1 - \beta) \cdot \ln\!\left( 1 + \exp\!\left( \frac{x}{1 - \beta} \right) \right)
$$

Symbols: $x$ is the pre-activation, $\beta \in [0, 1]$ controls curvature, $c \in [0, 1]$ mixes the SiLU-like term (weight $c$) with the Softplus-like term (weight ${1-c}$), and $\sigma$ is the sigmoid. In code a small epsilon of one in a million is added to ${1 - \beta}$ so that β = 1 is well defined. Special cases: $c = 1$ gives a reparameterized SiLU, $c = 0$ a reparameterized Softplus, and $c = 1$ with β = 0.64 closely approximates GELU.

![Redrawn: ReLU (β = 1) versus the CT Unit at β = 0.9 and β = 0.5 with c = 0.5; the kink at the origin becomes a bend while the far tails still track ReLU](/imgs/blogs/curvature-tuning-provable-training-free-model-steering-from-a-single-parameter-1.webp)

**Worked micro-example (author-computed from Eq. 8).** Take $c = 0.5$ and β = 0.5, so both inner slopes are simple: the sigmoid slope is 1 and the Softplus sharpness is 2.

| input x | ReLU | SiLU part | Softplus part | CTU (c = 0.5) |
| --- | --- | --- | --- | --- |
| -1 | 0 | -0.269 | 0.063 | -0.103 |
| 0 | 0 | 0 | 0.347 | 0.173 |
| 1 | 1 | 0.731 | 1.063 | 0.897 |

The SiLU part undershoots ReLU at $x = 1$ by 0.27, the Softplus part overshoots by 0.06 there and by 0.35 at the origin, and the mix lands between. At β = 0.9 the same calculation gives 0.035 at the origin and 1.000 at $x = 1$: almost ReLU, with a gentle round-off right at the kink. That is why the optimal β values in the experiments, mostly 0.84 to 0.99, already change behavior: they only touch inputs near zero, which is where neurons are deciding.

**Two ways to deploy it.**

- **Steering CT (S-CT).** Replace every ReLU with a CTU, fix $c = 0.5$, share one β across the whole network. One hyperparameter, no backprop. Pick β by grid search on validation data.
- **Trainable CT (T-CT).** Replace every ReLU with a CTU and give each output neuron its own trainable pair $(\beta, c)$, learned by backprop with everything else frozen. The count is two numbers per channel, which is why it comes out smaller than rank-1 LoRA on every model tested.

**When it fails.** The construction needs ReLU-like max-affine activations to replace. Attention, softmax and layer norm are not max-affine splines, and models already using GELU are not ReLU networks. The paper is upfront that its guarantees weaken there, and the transformer results below confirm it.

## Technique 3: CT as a projection onto smooth functions

**The mechanism.** The decision boundary between classes $i$ and $j$ is the zero set of $g(x) = f_i(x) - f_j(x)$, and $g$ is itself a network that shares all layers up to the penultimate one. So its gradient and Hessian are the gradient and Hessian of the penultimate features, weighted by $W^L_i - W^L_j$. Change the activations and you directly change the boundary's curvature.

The formal statement (Theorem C.1) lives in the Sobolev space $W^{2,2}(\Omega)$, with seminorm

$$
|f|^2_{W^{2,2}(\Omega)} = \lVert \nabla_x f \rVert^2_{L^2(\Omega)} + \lVert \nabla^2_x f \rVert^2_{L^2(\Omega)}
$$

which penalizes both slope and curvature. The theorem says: for fixed $c$ and $\beta \in [0, 1)$, replacing every ReLU by a CTU maps $f$ to a smooth $f_{\beta,c}$ with bounded seminorm, and $\lVert \nabla^2_x f \rVert \le \lVert \nabla^2_x f_{\beta,c} \rVert$, so the new function has non-vanishing curvature with the same weights $W$.

The proof has two parts. A lemma bounds the CTU derivative uniformly: $-c\,h_b \le \varphi'_{\beta,c}(x) \le 1 + c\,h_b$ for a constant $h_b$ that depends on β. Plugging that into the chain-rule product for the input gradient gives a Lipschitz bound that is a product of weight norms and layer widths, independent of $x$. The Hessian term is then bounded on a finite dataset by the largest singular value of the Hessian at each sample.

![Redrawn: the β spectrum. β = 0 makes the whole network linear; β = 0.5 with c = 1 is exactly SiLU; β = 0.64 with c = 1 is close to GELU; β = 1 is the original ReLU network; S-CT's best β averaged 0.84 to 0.96 by model](/imgs/blogs/curvature-tuning-provable-training-free-model-steering-from-a-single-parameter-3.webp)

**How to read it honestly.** The theorem is real but modest, and three details deserve a flag:

1. **The curvature inequality is nearly automatic.** A ReLU network has zero Hessian almost everywhere, so "the CT network has at least as much curvature" holds for any smooth activation. The theorem does not say β tunes curvature *monotonically* or toward anything good.
2. **"Projection" means idempotent replacement.** Swapping ReLU for CTU twice is the same as once. It is not an orthogonal projection that minimizes a distance in the Sobolev space, which is what the word might suggest.
3. **A slip in the proof.** Eq. 24 says the Hessian "is symmetric positive-definite". A network's input Hessian is symmetric but in general indefinite (the boundary curves both ways). The bound they actually use goes through the largest singular value, so the conclusion survives, but the stated property is wrong. The proof is also done on a finite sample set, not a continuous domain.

## Results: transfer with a frozen backbone

**Setup.** ImageNet-pretrained ResNet-18, ResNet-50, ResNet-152 and VGG-11, transferred to 12 datasets (Arabic Characters, Arabic Digits, Beans, CUB-200, DTD, FashionMNIST, FGVC-Aircraft, Flowers102, Food101, and three MedMNIST subsets). Three seeds each. The baseline is a linear probe on the frozen backbone.

- **S-CT:** swap ReLUs, freeze, train a linear head; pick β between 0.7 and 1 with step 0.01 by validation accuracy.
- **T-CT:** β initialized to 0.8, c to 0.5, learned with learning rate 0.1 while the head uses 0.001.
- **LoRA:** rank 1, scale 1, applied to every conv and linear layer, learning rate 0.0001.

![Redrawn: ResNet-18 mean accuracy over 12 datasets. Frozen probe 73.96% (0 extra parameters), S-CT 75.34% (1), LoRA rank 1 73.64% (35,923), T-CT 78.26% (3,968); the axis starts at 70](/imgs/blogs/curvature-tuning-provable-training-free-model-steering-from-a-single-parameter-4.webp)

| Model | Frozen | S-CT | LoRA r=1 | T-CT | T-CT params as % of LoRA |
| --- | --- | --- | --- | --- | --- |
| ResNet-18 | 73.96 | 75.34 | 73.64 | **78.26** | 11.05% |
| ResNet-50 | 76.24 | 76.92 | 78.68 | **81.31** | 57.20% |
| Swin-T | 79.22 | n/a | **83.06** | 79.66 | 0.71% |
| Swin-S | 78.64 | n/a | **83.82** | 80.06 | 0.58% |

(Mean accuracy, %, over 12 datasets and three runs; Tables 1 and 4.)

A few things stand out once you look past the averages:

- **S-CT is a small, honest win.** Average relative gains over the probe are 1.97% (ResNet-18), 1.16% (ResNet-50), 0.71% (VGG-11) and 0.02% (ResNet-152). For ResNet-152 one knob does essentially nothing.
- **T-CT's win is strongest where LoRA is weakest.** On ResNet-18, rank-1 LoRA actually loses to the frozen probe on CUB-200, DTD, FGVC-Aircraft and Flowers102 (Flowers102: 67.53 versus 80.86). T-CT gets 86.55 there. Part of the headline gap is LoRA underperforming, not only CT overperforming.
- **Against stronger LoRA, the gap closes.** In Table S4, with α tuned per dataset and ranks 1, 2 and 4, T-CT still beats every rank on ResNet-18, roughly ties rank 4 on ResNet-50 (81.31 versus 81.27), and loses to ranks 2 and 4 on ResNet-152 (81.34 versus 82.18 and 82.77).
- **Transformers are the weak spot.** CT only replaces the GELUs in the feed-forward blocks; attention is untouched. T-CT gains 0.48% and 1.94% over the probe but trails LoRA by 4.01% and 4.76%, at well under 1% of LoRA's parameters.

Note that the paper's "relative improvement" is the mean of per-dataset ratios. On ResNet-18, T-CT over LoRA is 10.20% by their metric but about 6.3% as a ratio of the two averages (author-computed).

![Figure S2 from Hu, Gamba and Balestriero (2025): validation accuracy versus β during the S-CT search for ResNet-18 on Arabic Characters, ResNet-50 on FGVC-Aircraft and ResNet-152 on DermaMNIST; the curves vary smoothly and peak inside the range](/imgs/blogs/curvature-tuning-provable-training-free-model-steering-from-a-single-parameter-fig5.webp)

The β search is smooth and peaks inside the range (Figure S2), so a coarse search would do. Average best β was 0.84 (ResNet-18), 0.94 (ResNet-50), 0.96 (ResNet-152) and 0.90 (VGG-11). Deeper networks want *less* smoothing, which fits the compounding argument: a small bend per layer adds up over 152 layers.

The c ablation (Table S3) supports the bias-cancelling design on ResNet-18 and ResNet-50, where c = 0.5 beats pure SiLU by 1.99 and 0.94 points. On ResNet-152 pure Softplus wins (77.06 versus 76.54), so the mix is a good default, not a law.

**What T-CT learns.** Learned β values have means between 0.69 and 0.79 but standard deviations of 0.31 to 0.38, and on most datasets the histogram is sharply U-shaped: neurons go nearly linear (β near 0) or stay nearly ReLU (β near 1), with few in between. The authors note the sigmoid reparameterization of β may push values to the extremes. Read as interpretability evidence, it says T-CT is partly *choosing which neurons keep their nonlinearity*, more like a soft pruning of kinks than a uniform rounding.

## Results: robustness from a bias nobody trained for

**Setup.** RobustBench ℓ2 (radius 0.5) and ℓ∞ (radius 8/255) attacks plus common corruptions, on CIFAR-10, CIFAR-100 and ImageNet, each evaluated on 1,000 samples. S-CT searches β between 0.7 and 1 and reports the best robust accuracy. No adversarial training anywhere.

![Table 2 from Hu, Gamba and Balestriero (2025): robust accuracy of ImageNet-pretrained ResNet-18/50/152 under ℓ2, ℓ∞ and corruption benchmarks, frozen versus S-CT, with the selected β](/imgs/blogs/curvature-tuning-provable-training-free-model-steering-from-a-single-parameter-fig4.webp)

The ℓ∞ column is the interesting one. ImageNet ℓ∞ robust accuracy goes from 0.00% to 7.00% (ResNet-18), 0.30% to 9.30% (ResNet-50) and 0.30% to 13.53% (ResNet-152), with β between 0.89 and 0.97. ℓ2 and corruption robustness barely move, and often the best β is exactly 1.00, meaning "do nothing".

Now the headline numbers. The abstract's 1032.64% and 1494.46% are means of three per-dataset relative gains. I reproduced both (author-computed): for ResNet-50 the three ratios are 19.6% (CIFAR-10), 78.3% (CIFAR-100) and 3000% (ImageNet, 0.30 to 9.30), and their mean is 1032.6%. For ResNet-152 they are 30.8%, 42.6% and 4410%, mean 1494.5%. The ImageNet term carries almost all of it, because dividing by 0.30% turns 9 points into thirty-fold. Measured as average accuracy, ResNet-50 ℓ∞ goes from 4.94% to 9.76%, roughly double. That is a real effect, still notable for a training-free knob, but "1000%" overstates it.

T-CT used for fine-tuning (ImageNet to CIFAR) shows the same pattern in Table 3: ResNet-152 CIFAR-10 ℓ∞ accuracy of 5.10% versus 0.43% (probe) and 0.20% (LoRA), but on ℓ2 and corruptions T-CT is usually tied with or below the frozen probe.

## Critique

**What is strong.**

- The idea is clean and new as a PEFT axis. Changing activations rather than weights is genuinely orthogonal to LoRA, and the toy example makes the case that weight updates cannot fix a curvature deficit with a fixed neuron budget.
- The bias-cancellation step is a small piece of real engineering insight. Without it, S-CT on a deep frozen network would drift.
- S-CT is cheap to try. One forward-only grid search over β, no gradients, works on any ReLU network you already have.

**What is weak.**

- **Selection on the test metric for robustness.** For Table 2, β is chosen as the value that gives the best robust accuracy on the benchmark itself, using 1,000 samples. With 31 grid points and small baselines, some of the gain is optimistic selection. A held-out split for β would settle it.
- **No check for gradient masking.** Steep sigmoids (at β = 0.97 the inner slope is about 32) can make gradients less informative to an attacker. This is my concern, not a claim in the paper, but it is the standard question for any non-adversarially-trained robustness gain, and RobustBench's attack suite does not by itself rule it out.
- **The theorem does not connect to the experiments.** It proves smoothness and bounded seminorm, not that some β improves generalization or robustness, and not that curvature varies monotonically in β. Its curvature inequality is close to automatic for any smooth activation.
- **LoRA baseline tuned lightly in the main table.** Rank 1, α = 1, one learning rate. The fairer Table S4 shrinks or reverses the ResNet-50 and ResNet-152 gaps.
- **Scope.** Vision CNNs plus two Swin models; nothing on language models, and CT does not touch attention.

**Missing ablation.** A layer-wise S-CT: one β per stage instead of one per network. Given that deeper networks want β closer to 1 and T-CT pushes neurons to the extremes, the interesting question is *where* curvature helps, and the current design averages it away.

**What would change my mind.** If β selected on a held-out robustness split still gave ImageNet ℓ∞ gains of several points, and an adaptive attack (for example, attacking the ReLU twin and transferring, or using BPDA-style gradients) left those gains intact, I would treat CT's robustness bias as a genuine geometric effect. If instead the gains vanished under an adaptive attack, the robustness story is about attack difficulty, and CT is a solid but modest PEFT method.

## Where this sits in the cluster

Most steering posts in this series move *activations*: [spherical steering](/blog/paper-reading/ai-interpretability/spherical-steering-geometry-aware-activation-rotation-for-language-models) rotates them on a sphere, and [kernelized activation steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering) bends the steering vector with a kernel. CT leaves activations alone and changes the *map* between layers. Where [representational curvature](/blog/paper-reading/ai-interpretability/representational-curvature-modulates-behavioral-uncertainty-in-large-language-mo) reads curvature as a signal, CT writes it with a single scalar.

## References

- Leyang Hu, Matteo Gamba, Randall Balestriero. *Curvature Tuning: Provable Training-free Model Steering From a Single Parameter.* NeurIPS 2025. [arXiv:2502.07783](https://arxiv.org/abs/2502.07783) (read as v5). Venue page: [neurips.cc/virtual/2025/poster/116696](https://neurips.cc/virtual/2025/poster/116696).
- Code: [github.com/Leon-Leyang/curvature-tuning](https://github.com/Leon-Leyang/curvature-tuning).
- Related on this site: [Spherical Steering](/blog/paper-reading/ai-interpretability/spherical-steering-geometry-aware-activation-rotation-for-language-models), [Kernelized Activation Steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering), [Representational Curvature Modulates Behavioral Uncertainty](/blog/paper-reading/ai-interpretability/representational-curvature-modulates-behavioral-uncertainty-in-large-language-mo).
