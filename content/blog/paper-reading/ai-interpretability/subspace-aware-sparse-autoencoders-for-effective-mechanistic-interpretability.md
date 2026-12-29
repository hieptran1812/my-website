---
title: "Subspace-Aware Sparse Autoencoders: When One Concept Needs a Plane, Not a Pile of Directions"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Why ordinary sparse autoencoders shatter multi-dimensional concepts such as months into many latents, how SASA gates whole subspaces instead, and what its lower absorption costs in reconstruction."
tags:
  - paper-reading
  - sasa
  - sparse-autoencoders
  - feature-splitting
  - feature-absorption
  - multi-dimensional-features
  - group-sparsity
  - nuclear-norm
  - mechanistic-interpretability
  - neurips-2026
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Subspace-Aware Sparse Autoencoders for Effective Mechanistic Interpretability"
  authors: "Seyed Arshan Dalili, Mehrdad Mahdavi"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2606.06333"
---

> [!tldr]
> - **The claim:** a standard sparse autoencoder (SAE) gives each latent one decoder direction. If a concept really occupies a plane or a larger subspace, that design pushes the dictionary to split it into many latents.
> - **The fix:** SASA makes a small subspace the unit. It scores groups of coordinates by their length, keeps the top few groups whole, and penalizes the rank of each group.
> - **The headline:** on GPT-2 at a matched budget, mean first-letter absorption falls to 11.3% from 21.7% for the best vector SAE, and one group predicts which member of a family is present 86.2% of the time against 68.9%.
> - **The price:** the cross-entropy score drops to 98.7% from 99.7%, and automated explanations score worst of the four models.
> - **The catch I would check first:** when I compare models at similar reconstruction instead of similar sparsity, the advantage in *mean* absorption mostly disappears. The advantage in *full* absorption survives.

Ask a sparse autoencoder trained on Mistral-7B where it keeps "month of the year" and you do not get one answer. The authors find 77 latents that respond selectively to month names. The 12 that dominate the representation account for only 28% of that set's activation.

Yet the raw activations tell a tidy story. Project them with PCA and the months sit on a ring, in calendar order. The model has one circular object, and the dictionary hands us a box of fragments.

This paper argues that the mismatch is built into the objective, and proposes an autoencoder whose basic unit is a subspace. I read the arXiv v2 version (November 2026, with the NeurIPS 2026 footer) and the released code.

![Figure 1 from Dalili and Mahdavi (2026): rings and curves in Mistral-7B activations, steering along them, and the month concept split over 12 SAE latents but held by 2 SASA groups](/imgs/blogs/subspace-aware-sparse-autoencoders-for-effective-mechanistic-interpretability-fig1.webp)

The top of the paper's Figure 1 shows the geometry, and the bottom shows the diagnosis. Two of eight selected SASA groups carry 67% of the month activity, and the largest one contains the entire ring.

## What a standard SAE assumes

An SAE takes an activation vector $h \in \mathbb{R}^d$ from inside a language model and rewrites it as a short weighted sum of learned directions. The encoder produces a code $a(h)$ with $m$ entries, most of them zero. The decoder stores $m$ unit vectors $d_j$, and the reconstruction is $\hat h = \sum_j a_j(h)\, d_j$.

The paper analyzes the classic training objective:

$$
\min_{E,D}\ \sum_{i=1}^{n} \Big( \tfrac{1}{2} \lVert h_i - D\,a(h_i) \rVert_2^2 + \lambda \lVert a(h_i) \rVert_1 \Big), \qquad \lVert d_j \rVert_2 = 1
$$

Here $E$ and $D$ are the encoder and decoder matrices, $n$ is the number of activations and $\lambda$ sets how hard we push codes toward zero. The assumption hides in the shapes: one scalar gate per direction. A concept is on or off, and when it is on, it has a strength.

That suits "this text is French". It does not suit "month", where the useful information is *where* on the ring you are. The authors build on evidence that [some language model features are irreducibly multi-dimensional](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear), and model an activation as

$$
h = \sum_{i=1}^{F} V_i z_i + \xi
$$

where $F$ is the number of features, $V_i \in \mathbb{R}^{d \times d_i}$ is an orthonormal basis for feature $i$'s subspace, $z_i \in \mathbb{R}^{d_i}$ holds its coordinates and $\xi$ is noise. Only a few $z_i$ are nonzero at once, and different subspaces are nearly orthogonal. A standard SAE is the special case where every $d_i$ equals one.

## Splitting is a covering problem

### The problem and the picture

Suppose a feature is a ring in a plane, and the SAE spends only one active latent on it. Each latent is a line through the origin. A point on the ring is reconstructed well only if some line passes close to it.

It is like slicing a round pizza with straight cuts through the center. Three cuts leave big arcs of crust far from any cut. The crust is the feature's possible values, each cut is a decoder direction, and the largest gap is the reconstruction error.

![Covering a ring with 3 lines, with 16 lines, and with a single plane](/imgs/blogs/subspace-aware-sparse-autoencoders-for-effective-mechanistic-interpretability-1.webp)

In this exact geometry, which I computed, three evenly spaced lines leave a worst-case miss of half the radius. Getting the miss down to 10% takes 16 lines. One plane, with two coordinates that switch on together, misses nothing.

### The math

Let the feature slice $M_i(t)$ be the set of possible values of feature $i$ at length $t$. Let $k$ be the number of latents allowed to fire for this feature, and let $L_i^{(k)}(\varepsilon)$ be the smallest dictionary that brings every point in the slice within error $\varepsilon$. Theorem 1 says that if the slice contains at least a small patch of the full sphere in its subspace, and $k$ is smaller than $d_i$, then

$$
L_i^{(k)}(\varepsilon) \ \ge\ C \left( \frac{t}{\varepsilon} \right)^{(d_i - k)/k}
$$

with $C$ a constant depending on $d_i$, $k$ and the patch size. Once $k \ge d_i$, a basis of $d_i$ directions reconstructs the slice exactly.

The proof is a volume count: each set of $k$ directions covers only a thin tube around its span, and there are only about $N^k$ such sets in a dictionary of $N$ directions.

The exponent does the work. Take $d_i = 10$ and halve the allowed error. With $k = 1$ the bound grows by a factor of ${2^9} = 512$. With $k = 5$ it grows by a factor of two. With $k = 10$ there is nothing to grow.

![Panel (c) of Figure 5 from Dalili and Mahdavi (2026): number of decoder directions needed to cover a circle, sphere and helix as the error shrinks](/imgs/blogs/subspace-aware-sparse-autoencoders-for-effective-mechanistic-interpretability-fig3.webp)

The paper's synthetic check follows this for the circle and, over the coarser errors, the sphere. The helix climbs more slowly than its dashed reference line. My reading: a helix spans three dimensions but is only a curve, so it lacks the solid patch of sphere the theorem requires.

### When it bites, and when it does not

The bound applies to the budget *per feature*. A TopK SAE with 120 active latents can afford to spend two on a ring, and then the geometric argument is silent. The authors say this themselves in the discussion.

A synthetic experiment shows the switch. Four of 256 features are active at once, with dimensions up to 16. With 64 active latents, a TopK SAE uses 31.8 atoms on average to carry 90% of a 16-dimensional feature. Cut the budget to 32 and that count jumps to 646.8, while the explained variance inside the feature falls from 92.6% to 47.1%.

At the same budget of 32, SASA needs 2.1 groups of width 8 and keeps 83.0% of the variance. For 4-dimensional features, TopK stays at about 8 atoms under both budgets.

## The L1 penalty pays for extra directions

The covering result says fragments may be *necessary*. The second result is more unsettling: even with a perfect basis in the dictionary, the L1 penalty rewards extra directions inside the same subspace.

### The intuition

The L1 penalty charges by the coordinate. It is like a courier who bills for every block east plus every block north. A diagonal road to the northeast is cheaper, even though the grid already reaches every address. A redundant decoder column is that diagonal road, and the L1 norm of the code is the bill.

### The mechanism with numbers

Take a two-dimensional feature with basis $v_1, v_2$, the activation $h = (0.8, 0.6)$ and $\lambda = 0.2$. With only the basis available, the best code shrinks each coordinate by $\lambda$ and lands on $(0.6, 0.4)$. The leftover is $(0.2, 0.2)$, which points exactly along the diagonal.

Now add the unit column $\tilde d = (v_1 + v_2)/\sqrt{2}$. It adds no reach, since the plane was already covered. But its overlap with the leftover is ${0.283}$, larger than $\lambda$, so turning it on saves more reconstruction error than it costs in penalty. I solved both small problems by hand: the loss falls from 0.240 to 0.186, about 22%.

![Shrinkage leaves a diagonal residual, and adding a redundant diagonal column lowers the total loss from 0.240 to 0.186](/imgs/blogs/subspace-aware-sparse-autoencoders-for-effective-mechanistic-interpretability-2.webp)

### The math

Theorem 2 says this happens for *any* extra direction in the subspace that is not a copy of a basis vector. Write the new direction as $\tilde d = \sum_k c_k v_k$ with $\lVert c \rVert_2 = 1$. On the inputs whose coordinates are all large enough to survive shrinkage and match the signs of $c$, the leftover $r(h)$ satisfies

$$
\tilde d^{\top} r(h) = \lambda \lVert c \rVert_1 > \lambda
$$

The strict inequality holds because a unit vector with two or more nonzero entries always has an L1 norm above one. Proposition 2 turns that into a guaranteed drop in average loss:

$$
R(D_{\text{basis}}) - R(D) \ \ge\ \frac{\lambda^2}{2} \left( \lVert c \rVert_1 - 1 \right)^2 \Pr(u \in U_c) \ >\ 0
$$

Here $R$ is the expected loss with the best possible code for each input, $D$ is the basis plus the new column, $u = h/t$ is the input's direction and $U_c$ is the set of directions just described. An appendix theorem adds that at fixed width, a basis padded with duplicate columns is not even a local minimum.

### Where the result stops

It covers the L1 objective with ideal codes. It does not show that TopK, BatchTopK or Matryoshka SAEs prefer fragments, and those are the baselines in the main comparison. The paper is open about this.

## Gate the group, not the coordinate

### The mechanism

SASA divides its $m = Kr$ latents into $K$ groups of $r$ coordinates each. For every input it does four things:

1. Compute all coordinates with a linear encoder.
2. Measure the length of each group's coordinate vector.
3. Keep the $s$ longest groups and zero the rest.
4. Decode each surviving group with all of its coordinates intact.

Think of hiring a band instead of session musicians. You decide whether the band plays tonight. Once it is booked, nobody charges extra for each instrument. The booking maps to the gate, and the instruments map to the coordinates within a group.

![Scalar TopK keeps 0.6 and 0.7 from two different groups, while group gating keeps both coordinates of the longest group](/imgs/blogs/subspace-aware-sparse-autoencoders-for-effective-mechanistic-interpretability-3.webp)

In this toy example, scalar TopK keeps the two largest numbers and pulls them from different groups, so group A loses its second coordinate. The group gate sees that A is the longest overall and keeps both.

### The math

Let $E_k \in \mathbb{R}^{r \times d}$ and $D_k \in \mathbb{R}^{d \times r}$ be the encoder and decoder blocks of group $k$, with coordinates $p_k(h) = E_k h$. The set of open groups $T_s(h)$ holds the $s$ indices with the largest $\lVert p_k(h) \rVert_2$, and

$$
a_k(h) = \begin{cases} p_k(h), & k \in T_s(h) \\ 0, & \text{otherwise} \end{cases}
$$

Training minimizes reconstruction error plus a penalty on each group's map:

$$
\min_{E,D}\ \frac{1}{n} \sum_{i=1}^{n} \lVert h_i - D\,a(h_i) \rVert_2^2 + \lambda_{\text{dim}} \sum_{k=1}^{K} \lVert D_k E_k \rVert_{*}
$$

The nuclear norm $\lVert \cdot \rVert_{*}$ is the sum of a matrix's singular values. Shrinking it encourages some of them toward zero, so a group of width six can behave like a group of width two when its concept needs only two. An auxiliary loss, borrowed from [TopK SAE training](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders), teaches inactive coordinates to reconstruct what the live ones miss.

A compact version of the forward pass, simplified from the released code:

```python
import torch

def sasa_forward(h, W_enc, b_enc, W_dec, b_dec, K, r, s):
    # h: [batch, d], W_enc: [d, K*r], W_dec: [K*r, d]
    p = (h @ W_enc + b_enc).view(-1, K, r)       # signed coordinates, no ReLU
    length = p.norm(dim=-1)                      # [batch, K]
    keep = length.topk(s, dim=-1).indices
    gate = torch.zeros_like(length).scatter_(1, keep, 1.0)
    codes = p * gate.unsqueeze(-1)               # a group lives or dies whole
    return codes.flatten(1) @ W_dec + b_dec, codes
```

Note the missing ReLU. Coordinates may be negative, so one decoder column covers a direction and its opposite. That matters when budgets are counted in columns, because a nonnegative code needs two columns to do the same.

### Why one group should win

Theorem 3 treats a single feature of dimension $d_i$, spread uniformly over a sphere of radius $t$, with one active group of width $r \ge d_i$ and ${0} \lt \lambda_{\text{dim}} \lt t^2/d_i$. Every global minimizer sends almost all inputs to the same group, and that group's map is

$$
W_{k^\star} = \left( 1 - \frac{\lambda_{\text{dim}}\, d_i}{2 t^2} \right) P_{V_i}
$$

where $P_{V_i}$ is the projection onto the feature's subspace: a slightly shrunken copy of the right answer.

Try $d_i = 2$, $t = 1$ and $\lambda_{\text{dim}} = 0.1$. The shrink factor is 0.9, the reconstruction error is 0.01 and the penalty is ${0.1} \times 1.8 = 0.18$, for a total of 0.19. If two groups each took half the ring with that same map, the penalty would be paid twice and the total would reach 0.37. The nuclear norm charges rent per group, so splitting stops paying.

The guarantee does not reach real activations, where many features overlap. The authors place that outside the paper's scope.

## The synthetic picture

On shapes with known answers, the contrast is stark. Each dictionary has 256 columns. TopK and BatchTopK may use four latents per input, the same number of columns as the one group of width four that SASA opens.

![Figure 4 from Dalili and Mahdavi (2026): a circle, sphere and helix are carved into many atoms by ReLU, TopK and BatchTopK SAEs, while a single SASA group covers each](/imgs/blogs/subspace-aware-sparse-autoencoders-for-effective-mechanistic-interpretability-fig2.webp)

| Shape | ReLU SAE | TopK SAE | BatchTopK SAE | SASA |
| --- | --- | --- | --- | --- |
| Circle, dimension 2 | 57 atoms | 14 atoms | 10 atoms | 1 group, rank 2 |
| Sphere, dimension 3 | 111 atoms | 73 atoms | 28 atoms | 1 group, rank 3 |
| Helix, dimension 3 | 48 atoms | 31 atoms | 10 atoms | 1 group, rank 3 |

TopK had four active latents, more than the dimension of any of these shapes. Theorem 1 therefore does not force splitting here, but it happens anyway. The paper's theory explains that only for L1.

The rank penalty works less crisply on mixed data. In a separate test with features of dimension one to eight and groups of width 10, the penalty lowers the effective rank for one-dimensional features from 7.1 to 4.2, and leaves eight-dimensional ones near 7.9. So I would not read a group's rank as a measurement of its concept's true dimension.

## Results on real models

The main experiment trains four dictionaries on GPT-2 Small, layer 7, each with 24,576 decoder columns, 300M tokens and 120 active scalars. SASA uses 4,096 groups of width 6 with 20 open.

*Absorption* is the failure where a concept's main latents go quiet while another latent carries the signal; we covered it in depth in [A is for Absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders). *Mean* absorption measures how much signal leaks elsewhere, and *full* absorption counts complete dropouts.

| Model | CE score, higher is better | First-letter absorption, mean / full | Family absorption, mean / full | Member prediction | AutoInterp |
| --- | --- | --- | --- | --- | --- |
| TopK | 99.6% | 21.7% / 22.8% | 52.7% / 25.0% | 63.8% | 86.3% |
| BatchTopK | **99.7%** | 25.3% / 21.4% | 55.2% / 29.6% | 68.9% | 87.7% |
| Matryoshka | 99.6% | 37.5% / 35.0% | 46.4% / 25.2% | 62.8% | **88.4%** |
| SASA | 98.7% | **11.3% / 8.7%** | **23.9% / 10.9%** | **86.2%** | 83.2% |

These are the paper's Table 1 means over three seeds. The family benchmark is new. It covers ten concept families such as weekdays, colors and countries, and scores a whole SASA group as one unit.

Member prediction asks a sharper question: once you have found the unit that detects "weekday", can you read off *which* weekday? With a budget of six columns, SASA reaches 86.2%. With 24 columns the gap narrows, to 94.8% against 86.7% for BatchTopK.

On Mistral-7B, SASA is compared with a previously published ReLU SAE. Mean first-letter absorption falls from 66.1% to 25.9% and full absorption from 17.0% to 4.4%. SASA uses half the width and half the training tokens, and reconstructs slightly better. The two were not trained under a matched recipe, though.

### The groups do something causal

In Mistral-7B, the authors find the group that best detects months, then edit the hidden state at an earlier word and watch the next-token probability of any month name.

| Intervention | Months | Weekdays |
| --- | --- | --- |
| No edit, name present | 86.1% | 90.0% |
| Remove the group's subspace | 40.9% | 45.2% |
| Remove a random subspace | 86.1% | 90.0% |
| No edit, unrelated noun | 5.6% | 5.0% |
| Add the group's vector, scale 2 | 78.7% | 80.1% |
| Add a random vector, scale 2 | 5.9% | 5.9% |

Removing eight dimensions out of 4,096 cuts the calendar prediction roughly in half, and random controls do nothing. Two limits apply. About 41% of the month probability remains, so the group is not the only route. And the added vector is an *average* over names, so this table tests the concept "month", not positions on the ring.

## Where the evidence is thinner

### Matched sparsity is not matched reconstruction

Table 1 fixes the number of active scalars. But SASA reconstructs worse at that setting, and absorption rises with better reconstruction for several of these models. The paper's own Figure 10 lets us make the other comparison.

![Figure 10 from Dalili and Mahdavi (2026): absorption against cross-entropy score for four architectures at three sparsity levels](/imgs/blogs/subspace-aware-sparse-autoencoders-for-effective-mechanistic-interpretability-fig4.webp)

Look near a CE score of 99.4%. SASA gets there with 240 active scalars, while the vector SAEs get there with 60. The absorption numbers below come from the paper's Tables 5 and 6; the pairing is mine, read from the plot.

| Model, active scalars | First-letter, mean / full | Family, mean / full |
| --- | --- | --- |
| TopK, 60 | 11.6% / 22.0% | 49.2% / 27.1% |
| BatchTopK, 60 | **9.1%** / 14.8% | 48.8% / 30.0% |
| Matryoshka, 60 | 17.9% / 19.3% | **32.0%** / 18.0% |
| SASA, 240 | 21.5% / **7.8%** | 45.7% / **0.8%** |

On mean absorption, SASA is now worst on letters and middling on families. On full absorption it still wins clearly. So the defensible claim is narrower than the headline: group gating strongly reduces complete dropouts, while part of the gain in mean leakage is bought with reconstruction.

### The member test favors groups by construction

The unit that enters the member test must fire on at least half of a family's examples. Consider an SAE that has learned seven perfect latents, one per weekday. If the days are equally common, each covers about 14% of the family, and all seven are disqualified.

![The selection rule: seven single-day latents each cover 14 percent of the weekday family and are excluded, while one group covering every day is eligible](/imgs/blogs/subspace-aware-sparse-autoencoders-for-effective-mechanistic-interpretability-5.webp)

Yet those seven latents would identify the day perfectly. The test asks whether a *family detector* also encodes the member. It does not show that vector SAEs have lost the information.

### Details that do not quite line up

- **The recipes differ.** The main text says the GPT-2 models share optimizer, learning rate and decay schedule. The appendix adds that the vector baselines skip the warm-up and train on unnormalized inputs, while SASA inputs are layer-normalized.
- **The width ablation is setting-dependent.** At 24,576 columns, narrowing groups from six to two raises first-letter absorption from 11.3% to 13.9%. In the appendix table at 12,288 columns and the same sparsity, it *falls* from 15.1% to 12.3%. The harm to family absorption is consistent in both.
- **The penalty is scaled differently in code.** The paper's objective sums the nuclear norm over groups. The released `_nuclear_loss` takes the mean over groups. With 4,096 groups, a coefficient of 0.5 on the mean is about 0.00012 on the sum. If you reimplement from the equation, that will matter.

## What it costs in samples

The authors also argue that splitting wastes data. Each training activation needs a language model forward pass: on Mistral-7B, one million tokens take 196.8 seconds to generate and 7.9 seconds to train on. That is a 25-fold gap, though it is measured with a *full* forward pass. Layer-8 activations do not need the later layers, so stopping early should shrink it.

The formal comparison has two sides. To estimate a feature's subspace to error $\varepsilon$ with failure probability $\delta$, it is enough to have

$$
n \ \ge\ 128\, d_i^2 \log\!\left( \frac{2d}{\delta} \right) \frac{t^2}{\varepsilon^2}
$$

samples (here $d$ is the ambient dimension). To send at least one sample to every one of $N$ line-like atoms, you need at least $(N-1)\log(N(1-\delta)/\delta)$, a coupon-collector count. Since $N$ grows exponentially with $d_i$, the second must eventually dominate.

"Eventually" deserves a number. I computed both sides for a uniformly sampled sphere, with 10% error, 95% confidence and the volume bound for $N$. To be generous to the subspace side, I set the ambient dimension equal to $d_i$.

![Samples needed against feature dimension: the bound for visiting every atom overtakes the subspace bound only above dimension five](/imgs/blogs/subspace-aware-sparse-autoencoders-for-effective-mechanistic-interpretability-4.webp)

At dimension two, visiting every atom needs at least 84 samples, and the subspace bound asks for about 224,000. The curves cross between dimensions five and six. If we accept 30% error, they cross between eight and nine.

One side is a lower bound and the other a loose sufficient condition, so the true crossing could come earlier. But the theorem offers no data savings for days and months, the paper's flagship examples. It is an argument about high-dimensional concepts.

## My read

**What is strong.** The two mechanisms are separate and both are clear. Geometry can force fragments when the budget is tight, and L1 can reward them even when it is not. The proofs are short enough to check, the code and checkpoints are public, and the causal test has proper norm-matched controls.

**What is weak.** The theory explains L1 with ideal codes, the baselines are TopK-style, and no result connects them. The headline table compares models at unequal reconstruction. And inside a group, we are back to a small unlabeled vector space: finding the ring took PCA or, for GPT-2's seasons, a projection *supervised* with calendar order.

There is a deeper question too. [SAEs may have no canonical unit](/blog/paper-reading/ai-interpretability/sparse-autoencoders-do-not-find-canonical-units-of-analysis) of analysis. SASA moves the choice from "how many latents?" to "how wide is a group?", and the ablation shows that answer shifting with the metric. GPT-2's Group 1473 responds to days, months, years *and* seasons. Is that one concept or four sharing a room?

**What would change my mind.** I would upgrade the broad claim if SASA kept lower mean absorption at equal CE score, with identical input normalization and warm-up. I would downgrade it if vector latents chosen for member prediction matched the 86.2% at the same six columns.

**When I would use it.** Reach for SASA when you suspect a concept has internal structure, such as time, place, quantity or color, and you want one handle for detecting and removing it. Stay with a vector SAE when reconstruction fidelity or short text explanations matter most. For a related approach that groups latents after training instead, see [diffusion-time concept manifolds](/blog/paper-reading/ai-interpretability/diffusion-time-concept-manifolds-sparse-autoencoder-groups-for-interpreting-deno).

## References

- Seyed Arshan Dalili and Mehrdad Mahdavi, [Subspace-Aware Sparse Autoencoders for Effective Mechanistic Interpretability](https://arxiv.org/abs/2606.06333), NeurIPS 2026. Figures credited above are from arXiv v2, licensed CC BY 4.0. [Conference page](https://neurips.cc/virtual/2026/poster/151251).
- Code and checkpoints: [arshandalili/sasa](https://github.com/arshandalili/sasa), read on 2026-12-29.
- On this site: [Not All Language Model Features Are One-Dimensionally Linear](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear), [A is for Absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders), [SAEBench](/blog/paper-reading/ai-interpretability/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model).
