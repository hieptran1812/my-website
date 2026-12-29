---
title: "On the Limits of Sparse Autoencoders: Perfect Reconstruction, Wrong Features"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Why a sparse autoencoder can rebuild its input exactly and still misreport the features underneath, when extreme sparsity rescues it, and what a reweighted loss does and does not fix."
tags: ["paper-reading", "sparse-autoencoders", "superposition", "identifiability", "monosemanticity", "mechanistic-interpretability", "dictionary-learning", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "On the Limits of Sparse Autoencoders: A Theoretical Framework and Reweighted Remedy"
  authors: "Jingyi Cui, Qi Zhang, Yifei Wang, Yisen Wang"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2506.15963"
---

> [!tldr]
> - **The claim.** A sparse autoencoder (SAE) is trained to rebuild a model's mixed-up activations, not the clean features behind them. The paper writes down a closed-form solution for the SAE and shows it generally does not return the true features.
> - **How it fails.** Features that share a direction with others come back too small (shrinking) or not at all (vanishing). Recovery becomes exact only when true features are extremely sparse, so that at most one is active at a time.
> - **The remedy.** WSAE reweights the reconstruction loss so that input dimensions judged more monosemantic count more. On Pythia-160M it raises the auto-interpretability score by 3.75 points on average across 12 layers.
> - **The surprise.** In the paper's own first example, reconstruction error is exactly zero while the strongest true feature is ranked second. A perfect training loss tells you nothing about whether the features are right.
> - **Where it is shaky.** The recovery failure is real, but two theorems are stated more broadly than their proofs support, the weighting rule mixes up two kinds of index, and WSAE looks worse than the plain SAE on part of the paper's synthetic data.

Suppose an SAE trained on a language model reconstructs activations almost perfectly. You look at a prompt, read off the top latent, and report "the model is mostly thinking about concept 1 here". Then someone hands you the ground truth, and concept 2 was twice as strong.

This paper argues that such a mistake does not require a badly trained SAE. It can happen at the optimum, because the loss never refers to the features you wanted.

I worked from arXiv version 2 (4 March 2026), which carries the "Published as a conference paper at ICLR 2026" header. The OpenReview PDF was not reachable for me, so small differences from the camera-ready are possible. Anything marked **author-computed** is my own arithmetic or simulation, not a number from the paper.

## The setup: a known truth, a squeezed input, a guess

The framework has three vectors.

- **The truth**, $x \in \mathbb{R}^{n}$: one number per real, monosemantic feature. Each entry is zero with probability $S$ and positive with probability ${1-S}$, independently of the others. $S$ is the sparsity.
- **The input**, $x_p \in \mathbb{R}^{n_p}$: the activation we can observe. It has fewer dimensions than there are features, so $n > n_p$.
- **The guess**, $x_m \in \mathbb{R}^{n_m}$: the SAE's latent code, with $n_m > n_p$.

The input is a linear squeeze of the truth, which is the superposition hypothesis:

$$x_p = W_p x, \qquad W_p \in \mathbb{R}^{n_p \times n}.$$

Column $i$ of $W_p$ is the direction in activation space that feature $i$ writes to. With more features than dimensions, the columns cannot all be orthogonal, so some features must interfere.

The SAE encodes with $W_m \in \mathbb{R}^{n_m \times n_p}$ and a sparse activation $\sigma$ (ReLU or Top-k), then decodes with the transpose of the same matrix. The paper drops the bias and the L1 penalty:

$$x_m = \sigma(W_m x_p), \qquad \mathcal{L}_{\text{SAE}} = \mathbb{E}_x \left\| W_p x - W_m^\top \sigma(W_m W_p x) \right\|^2 .$$

Success has a strict definition: $x_m$ must equal $x$ up to reordering the latents and adding dead ones. Getting the right features with the wrong sizes does not count.

![Figure 1 from Cui et al. (2026): the true features are superposed into the SAE input, and the loss compares only the input with its reconstruction](/imgs/blogs/on-the-limits-of-sparse-autoencoders-a-theoretical-framework-and-reweighted-fig1.webp)

The black arrows show what the loss compares: the input and its reconstruction. The blue arrow, "aim to recover", is what we care about, and no loss is attached to it.

## The closed-form solution and its geometry

**The problem.** To say whether SAEs recover features, you need to know what a trained SAE converges to. The paper wants a formula.

**The mental model.** Picture a tug of war on one rope. Team A pulls right with force 1.0 and team B pulls left with force 0.8. An observer who sees only the rope sees a gentle drift to the right of 0.2. The rope's motion is explained perfectly by "A pulls with 0.2 and B is absent".

The rope is one input dimension, the teams are features, and the drift is $x_p$.

![Two geometric sketches: a digon with opposite arrows and a triangle with three arrows at 120 degrees, each with the point where the summed features land](/imgs/blogs/on-the-limits-of-sparse-autoencoders-a-theoretical-framework-and-reweighted-2.webp)

**The mechanism.** Toy models of superposition tend to arrange features in small groups that push away from each other. Two features sharing one dimension form a *digon*, pointing in opposite directions. Three sharing a plane form a *triangle*, 120 degrees apart. The natural way to read feature $i$ back out is to project the input onto that feature's own direction and clip negatives to zero.

**The math.** Theorem 1 says that if $n_m \ge n$ and the superposed columns of $W_p$ form digons or polygons, then the SAE loss is minimized by

$$W_m^{\star} = I^{\star} \, (W_p, 0)^\top ,$$

where $I^{\star}$ reorders rows and the ${0}$ block pads in dead latents. Ignoring both, the SAE learns $W_p^\top$, and its latent code is

$$x_m = \sigma\!\left(W_p^\top W_p \, x\right).$$

Everything now depends on the $n \times n$ matrix $W_p^\top W_p$. Its diagonal entries are 1 for unit-length columns. Its off-diagonal entries are the overlaps between feature directions, and they are negative inside a digon or triangle. If this matrix were the identity, the SAE would return $x$ exactly. It cannot be the identity, because its rank is at most $n_p$, which is smaller than $n$.

A feature with a dimension to itself comes back untouched. The trouble is confined to features that share.

## Feature shrinking and feature vanishing

The paper makes the failure concrete with two tiny examples. Both are easy to check by hand.

**Example 1, shrinking.** Three features, two input dimensions. Feature 1 owns the first dimension, while features 2 and 3 share the second as a digon. The truth is $x = (0.5, 1.0, 0.8)$. The input is therefore $(0.5, \; 1.0 - 0.8) = (0.5, 0.2)$. Reading back out:

$$x_m = \sigma\!\left( \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & -1 \\ 0 & -1 & 1 \end{bmatrix} \begin{bmatrix} 0.5 \\ 1.0 \\ 0.8 \end{bmatrix} \right) = \begin{bmatrix} 0.5 \\ 0.2 \\ 0 \end{bmatrix} .$$

Feature 2 fell from 1.0 to 0.2 and feature 3 from 0.8 to 0. Feature 1 kept its value. So the top latent is now feature 1, although the strongest true feature was feature 2.

![Bar panels comparing the true features, the two-number SAE input and the SAE latents for Example 1, with dashed outlines showing the lost height](/imgs/blogs/on-the-limits-of-sparse-autoencoders-a-theoretical-framework-and-reweighted-1.webp)

Now decode that code. The first reconstructed value is 0.5 and the second is ${0.2 - 0 = 0.2}$. The reconstruction matches the input exactly, so the SAE loss on this sample is **zero**. The squared error against the true features is ${0.8^2 + 0.8^2 = 1.28}$ (both author-computed). The paper does not spell this out, but it is the sharpest form of the problem: no further training can improve a loss that is already zero.

**Example 2, vanishing.** Three features form a triangle in a plane, with $x = (0.7, 0.5, 0.3)$. Each feature is reduced by half the sum of the other two:

- Feature 1: ${0.7 - (0.5 + 0.3)/2 = 0.3}$
- Feature 2: ${0.5 - (0.7 + 0.3)/2 = 0}$
- Feature 3: ${0.3 - (0.7 + 0.5)/2 = -0.3}$, clipped to 0

Two of the three active features are gone.

This is a different disease from the shrinkage people usually discuss. L1-trained SAEs shrink activations because the penalty rewards small values, and Top-k and gated SAEs were built to fix that. The shrinkage here appears with **no sparsity penalty at all**. It comes from cancellation in the input.

## Extreme sparsity rescues recovery

**The problem.** If SAEs fail in theory, why do so many published latents look clean?

**The mechanism.** Interference needs at least two features from the same group to be active together. If only one is active, nobody pulls the other end of the rope, and its value passes through unchanged. Its rivals get a negative projection, which ReLU clips to zero.

**The math.** Theorem 2 takes $S \to 1$. In that limit an input is almost always all-zero or has a single active feature, so the loss is dominated by one-feature terms:

$$\mathcal{L}_{\text{SAE}} \approx n S^{n-1} (1-S) \cdot \frac{1}{n} \sum_{u=1}^{n} \mathbb{E}_{x_u}\, \mathcal{L}(W_m ; x = x_u e_u),$$

where $e_u$ is the vector with a one in position $u$. The factor in front is the probability that exactly one feature is on. (The paper's version leaves out the ${1/n}$, which does not change the minimizer.) With $W_m = W_p^\top$ and non-positive overlaps, every term in the sum is zero, so $W_p^\top$ is optimal and returns $x$.

The geometric requirement is lighter than in Theorem 1. Columns only need non-positive pairwise overlap, with no digon or polygon structure. Theorem 3 adds that for $n_m = n$ this solution is unique up to reordering, a claim I return to below.

**How sparse is sparse enough?** The paper gives a limit, not a rate. For one digon with active values uniform on $(0,1]$, the rate is easy to derive (author-computed). The two features lose ${2\min(x_1, x_2)^2}$ in total, and both must be active, which happens with probability $(1-S)^2$. Since the expected squared minimum of two uniform values is ${1/6}$:

$$\mathcal{L}_{\text{GT}} = 2 \,(1-S)^2 \cdot \tfrac{1}{6} = \frac{(1-S)^2}{3} .$$

The total signal energy is $\mathbb{E}\|x\|^2 = 2(1-S)/3$, so the **fraction of signal lost is $(1-S)/2$**. That is 50% for dense features, 25% at $S = 0.5$, and 5% at $S = 0.9$. Meanwhile the SAE loss is zero at every sparsity level, because a digon always reconstructs exactly.

![Line chart: feature error for a digon falls with sparsity while input error stays flat at zero](/imgs/blogs/on-the-limits-of-sparse-autoencoders-a-theoretical-framework-and-reweighted-3.webp)

Here is the check:

```python
import numpy as np

rng = np.random.default_rng(0)
relu = lambda z: np.maximum(z, 0)

def sample(n, count, S):
    """n features, each off with probability S, otherwise uniform."""
    return (rng.random((n, count)) >= S) * rng.random((n, count))

def losses(Wm, Wp, x):
    xp = Wp @ x
    xm = relu(Wm @ xp)
    sae = ((xp - Wm.T @ xm) ** 2).sum(0).mean()
    gt = ((x - xm) ** 2).sum(0).mean() if len(xm) == len(x) else None
    return sae, gt

digon = np.array([[1.0, -1.0]])
for S in (0.0, 0.5, 0.9):
    x = sample(2, 400_000, S)
    sae, gt = losses(digon.T, digon, x)
    print(S, sae, round(gt, 4), round((1 - S) ** 2 / 3, 4))
```

It prints a zero SAE loss each time, with feature errors near 0.333, 0.083 and 0.003.

**When it fails.** The assumption doing the work is that features fire independently. Real concepts co-occur: "Python" and "code" appear together far more often than chance. My reading is that average sparsity is the wrong statistic for real models. What matters is how often features *in the same interference group* fire together.

## The gap between the two losses

How far is the loss we can minimize from the loss we want? Define the ideal, unobservable loss as

$$\mathcal{L}_{\text{GT}} = \mathbb{E}_x \left\| x - \sigma(W_m W_p x) \right\|^2 .$$

Write $e = x - \sigma(W_p^\top W_p x)$ for the feature error, a vector of length $n$. Theorem 4 says that at $W_m = W_p^\top$,

$$\mathcal{L}_{\text{SAE}} - \mathcal{L}_{\text{GT}} = \mathbb{E}_x \; e^\top \left( W_p^\top W_p - I_n \right) e .$$

(The paper's statement omits the expectation on the right.) The derivation is short. With tied optimal weights, the input residual is just $W_p e$, the feature error seen through the squeeze. Its squared length is $e^\top W_p^\top W_p e$. Subtract $\|e\|^2$ and you have the formula.

**Check it on Example 1.** Here $e = (0, 0.8, 0.8)$, and the matrix has zeros on the diagonal and $-1$ between features 2 and 3. The product is ${2 \cdot (-1) \cdot 0.8 \cdot 0.8 = -1.28}$. That equals ${0 - 1.28}$, as it should.

So the gap closes if the features are already right, or if $W_p^\top W_p$ is close to the identity. The second is fixed by the model under study, and it is what the remedy tries to work around.

## The reweighted remedy (WSAE)

**The idea.** Treat the input dimensions as witnesses. Some are reliable, each reporting on a single feature. Others garble several stories together. A plain SAE trusts them equally. WSAE turns up the reliable ones.

**The math.** Put a positive weight on each input dimension, collected in $\Gamma = \text{diag}(\gamma_1, \dots, \gamma_{n_p})$:

$$\mathcal{L}_{\text{WSAE}} = \mathbb{E}_{x_p} \left\| \Gamma \left[ x_p - W_m^\top \, \text{ReLU}(W_m x_p) \right] \right\|_2^2 .$$

Theorem 5 repeats the gap calculation, and the fixed matrix becomes adjustable:

$$\mathcal{L}_{\text{WSAE}} - \mathcal{L}_{\text{GT}} = \mathbb{E}_x \; e^\top \left( W_p^\top \Gamma^\top \Gamma W_p - I_n \right) e .$$

The selection rule follows by looking at the entries. Where interference is near zero, keep the weight near 1 so the diagonal stays close to zero. Where interference is strong, use a smaller weight to shrink the negative off-diagonal terms.

**A micro-example (author-computed).** Take a digon on one shared dimension with squared weight $g = \gamma^2$. The gap matrix has $g - 1$ on the diagonal and $-g$ off it, so its sum of squared entries is ${2(g-1)^2 + 2g^2}$.

![Three small matrix grids showing the gap matrix for a digon at squared weights 1, one half and 0.1, with sums of squares 2.00, 1.00 and 1.64](/imgs/blogs/on-the-limits-of-sparse-autoencoders-a-theoretical-framework-and-reweighted-4.webp)

At $g = 1$ this is 2. At $g = 0.5$ it is 1, the best possible. At $g = 0.1$ it climbs back to 1.64, because the diagonal now dominates. Down-weighting helps up to a point, then hurts, and it never reaches zero.

That floor is general. $W_p^\top \Gamma^\top \Gamma W_p$ has rank at most $n_p$, so its squared distance to $I_n$ is at least $n - n_p$ for any choice of weights. Reweighting can narrow the gap matrix but not remove it.

**In practice.** Nobody knows $W_p$, so the weights use a proxy. Following earlier work that associates monosemantic neurons with high activation variance, the paper sets

$$\gamma_i = s_i^{\alpha},$$

where $s_i$ is the variance of dimension $i$ and $\alpha$ controls the strength. Setting $\alpha = 0$ gives back the plain SAE. For the vision experiments, $s_i$ is replaced by a semantic-consistency score. The change to a training loop is one line.

## What the experiments show

### Synthetic data, where the truth is known

The authors learn a $W_p$ that squeezes $n = 200$ features into $n_p = 20$ dimensions, then train SAEs with 200 latents. First they count how many true features activate each latent.

![Figure 2 from Cui et al. (2026): the average number of true features activating each SAE latent falls as the sparse factor rises](/imgs/blogs/on-the-limits-of-sparse-autoencoders-a-theoretical-framework-and-reweighted-fig2.webp)

The curve falls from about 4.5 features per latent at the lowest sparsity shown to about 1.2 near $S = 0.7$, where it flattens (values read off the plot). The direction supports the theory, though most of the improvement arrives between $S = 0.4$ and $S = 0.6$, well short of "extreme".

Next, SAE against WSAE.

![Figure 3 from Cui et al. (2026): feature reconstruction error, non-sparse feature error, input reconstruction error and per-dimension variance for SAE and WSAE across sparsity](/imgs/blogs/on-the-limits-of-sparse-autoencoders-a-theoretical-framework-and-reweighted-fig3.webp)

Read the four panels carefully, because the text describes only the left side of each:

| Panel | Low sparsity (below about 0.3) | Higher sparsity |
| --- | --- | --- |
| (a) Feature error | WSAE lower, about 0.225 vs 0.245 at $S = 0$ | Nearly identical |
| (b) Error on active features only | WSAE lower | **WSAE higher** from roughly 0.35 onward |
| (c) Input error | Same | Same |
| (d) Per-dimension variance | WSAE higher | **WSAE lower** from roughly 0.4 onward |

By the authors' own measures in (b) and (d), WSAE loses on more than half the sparsity range. The paper claims a benefit only "when the sparsity level is low", so the statement is accurate, but it never discusses the reversal. Language-model features are generally believed to be sparse, which would put them on the unfavorable side.

### Language models

On Pythia-160M the SAE is 32 times wider than its input, with Top-k at $k = 32$. The metric is the auto-interpretability score: one language model describes a latent from its top examples, and another uses the description to predict where it fires.

![Table 1 from Cui et al. (2026): auto-interpretability scores for the original and weighted SAE on all 12 layers of Pythia-160M](/imgs/blogs/on-the-limits-of-sparse-autoencoders-a-theoretical-framework-and-reweighted-fig4.webp)

| Setting | Baseline SAE | WSAE | Gain |
| --- | --- | --- | --- |
| Pythia-160M, 12-layer mean, $\alpha = 1$ | 76.06 | 79.81 | +3.75 |
| Pythia-160M, 12-layer mean, $\alpha = 0.5$ | 76.06 | 77.50 | +1.44 |
| Pythia-160M, grouped Top-k, layers 9 to 11, $\alpha = 1$ | 69.0 / 61.8 / 56.3 | 71.5 / 63.7 / 59.0 | +2.5 / +1.9 / +2.7 |
| Llama-3-8B, layer 8, $\alpha = 1$ | 62.0 | 66.5 | +4.5 |
| ResNet-18 on ImageNet-100, semantic consistency, $\alpha = 1$ | 40.2 | 42.2 | +2.0 |

The 12-layer means are author-computed from Table 1; the first matches the paper's reported 3.8. With $\alpha = 1$ every layer improves, from +0.8 to +6.9. With $\alpha = 0.5$ two layers drop slightly, yet it beats $\alpha = 1$ on layers 9 and 10. The best strength depends on the layer.

### Sensitivity

![Figure 5 from Cui et al. (2026): semantic consistency against alpha, against the choice of proxy, and input reconstruction error across alpha](/imgs/blogs/on-the-limits-of-sparse-autoencoders-a-theoretical-framework-and-reweighted-fig5.webp)

On the vision model, semantic consistency peaks near $\alpha = 1.5$ at about 43.1 and slips to about 41.7 at $\alpha = 2.5$. All tested values beat the baseline. Both proxies help. The vertical axis starts near 40, so the bars look more dramatic than a two-point change.

**What may not transfer.** The gains are single numbers with no seeds or error bars. The scores come from one interpretability metric. There is no test on probing, steering or feature absorption, which [SAEBench](/blog/paper-reading/ai-interpretability/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model) was built to cover.

## Critique: a sound message on uneven foundations

**What is strong.** The central point is right and easy to state: input reconstruction does not identify features. Examples 1 and 2 prove it without any heavy machinery. Cancellation-driven shrinkage is a useful idea, and WSAE is cheap to try.

**Theorem 1 claims more than it proves.** The proof shows that an average residual is zero, then concludes that $W_p^\top$ is a global minimizer. The true gradient involves the *product* of the residual and the activations, and a zero average does not make that product average to zero. I tested the triangle (author-computed):

- With $n_m = 4 \ge n = 3$, take the four latents that point along plus and minus each input axis. They reconstruct every input exactly, for zero loss. The padded $W_p^\top$ has loss 0.041 on dense uniform features, so it is not a minimizer.
- With $n_m = 3$, simply scaling $W_p^\top$ by 1.1 lowers the loss from 0.0407 to 0.0389 on the same data.

For digons the theorem is fine, because the loss is zero. For triangles it is best read as a statement about a natural candidate solution. Also, the block matrix in the proof has every off-diagonal entry equal to $-1/(p-1)$. That describes a digon, triangle or higher-dimensional simplex, but not a pentagon, whose neighboring directions overlap by $\cos 72^\circ \approx +0.31$.

**Uniqueness fails in a corner case that matters.** The proof of Theorem 3 works through the case where $W_p$ is the 2 by 2 identity, then asserts the result for all $W_p$. Here is a counterexample (author-computed). Put four features in two dimensions as two digons, rotated 45 degrees from the axes. $W_p^\top$ gives zero loss, and so do four latents aligned with the axes. In the second solution, a single active feature of size 1 lights up **two** latents at 0.707 each. Loss zero, one-feature input, and still not recovered.

Any orthonormal frame paired with its negative reconstructs everything exactly, so whenever $n_m \ge 2 n_p$, reconstruction alone cannot choose the right frame. Real SAEs are far wider than that. What selects good features in practice must be the sparsity constraint that the theory leaves out. Compare the empirical finding that [SAEs do not find canonical units](/blog/paper-reading/ai-interpretability/sparse-autoencoders-do-not-find-canonical-units-of-analysis).

**The synthetic test cannot satisfy the theorems' geometry.** At most ${2 n_p}$ nonzero vectors in $n_p$ dimensions can have pairwise non-positive overlaps. With $n_p = 20$ that is 40 features, not 200. Either most features were dropped from $W_p$ or some overlaps are positive. The paper reports neither.

**The remedy's theory has a hole.** Three issues compound:

1. **Index mix-up.** Equation 14 writes $\gamma_i^2 W_{p,[:,i]}^\top W_{p,[:,j]}$, as if each weight belonged to a feature. But $\Gamma$ acts on input dimensions, so every weight touches many features at once. The language-model section adds to this by defining $s_i$ as the variance of *SAE latent* $i$ while indexing over input dimensions.
2. **A smaller gap is not a smaller error.** At fixed $W_m$, the feature loss does not contain $\Gamma$ at all. Theorem 5 is evaluated at $W_p^\top$, so weights change only the thing being subtracted. For WSAE to help, the *minimizer* must move somewhere better, and that is never analyzed.
3. **Digons are immune.** In Example 1, $W_p e = 0$. The weighted loss is zero for every $\Gamma$, and the feature error stays at 1.28. On the paper's own leading example, reweighting does nothing.

So the experimental gains may be real, but the theorem does not explain them. My guess is that high-variance weighting changes which inputs the limited latents are spent on, which is a different story.

**Reporting problems.** A few details do not add up:

- Table 3 lists Llama-3-8B layer 16 as 67.0 for the SAE and 80.2 for WSAE, with a gain of +2.8. The difference is 13.2. A typo for 69.8 would fit, so I left that row out of my table.
- Figure 4's text says its weights come from semantic consistency, giving 40.7 and 42.2. Figure 5(b)'s legend assigns those same numbers to per-dimensional variance. One is mislabeled. If the first is right, the weight and the evaluation metric are the same quantity.
- The main text describes scoring as prediction accuracy with a Llama-3.1-8B-class model. Appendix C.4 describes a correlation score using GPT-4 and GPT-3.5.
- The paper says gains are larger where the baseline is stronger. Across the 12 layers the correlation is 0.46 (author-computed), and the largest gain is at layer 8, where the baseline is below average.

**The missing ablation** is random or inverted weights with the same spread. Without it, we cannot tell whether up-weighting *monosemantic* dimensions matters, or whether any non-uniform weighting nudges the score up.

**What would change my mind.** I would trust the remedy if shuffled weights removed the gain, if results held over several seeds, and if WSAE beat a plain SAE on active-feature error at $S \ge 0.9$ in a synthetic setup with known features. I would trust the theory's reach if Theorems 1 and 3 were restated with the sparsity constraint included.

## When this should change what you do

- **Do not use reconstruction loss as evidence of correct features.** It is necessary for a faithful SAE and says nothing further. The [scaling study of Top-k SAEs](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders) reached for extra metrics for related reasons.
- **Be careful with "top latent" claims.** Relative magnitudes are biased toward features that own their direction. Test a claimed ranking with an intervention.
- **Look for co-activation.** Cancellation needs concepts that fire together. [Feature absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders) is a neighboring failure that also grows out of correlated features.
- **Try variance weighting as a cheap knob, not a cure.** Sweep $\alpha$ per layer, include a shuffled-weight control, and judge it on a downstream task.

The paper concludes that SAE latents are approximate projections of overlapping features. The two small examples support that firmly, even where the theorems need repair.

## References

- Jingyi Cui, Qi Zhang, Yifei Wang, Yisen Wang. *On the Limits of Sparse Autoencoders: A Theoretical Framework and Reweighted Remedy.* ICLR 2026. [arXiv:2506.15963](https://arxiv.org/abs/2506.15963) (version 2 used here), [ICLR page](https://iclr.cc/virtual/2026/poster/10010783).
- Nelson Elhage et al. *Toy Models of Superposition.* 2022. [arXiv:2209.10652](https://arxiv.org/abs/2209.10652).
- On this site: [SAEs do not find canonical units of analysis](/blog/paper-reading/ai-interpretability/sparse-autoencoders-do-not-find-canonical-units-of-analysis), [A is for Absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders).
