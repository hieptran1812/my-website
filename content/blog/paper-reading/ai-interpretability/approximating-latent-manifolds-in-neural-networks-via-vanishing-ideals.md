---
title: "Approximating Latent Manifolds in Neural Networks via Vanishing Ideals: Describing Each Class as the Zero Set of a Few Polynomials"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How VI-Nets cut a pretrained ResNet in half, describe each class's latent points as the zero set of sparse polynomials found by vanishing ideal algorithms, and turn those polynomials into a single layer that makes the classes linearly separable again."
tags: ["paper-reading", "interpretability", "vanishing-ideals", "computational-algebra", "manifold-hypothesis", "representation-geometry", "polynomial-features", "network-truncation", "spectral-complexity", "icml-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Approximating Latent Manifolds in Neural Networks via Vanishing Ideals"
  authors: "Nico Pelleriti, Max Zimmer, Elias Wirth, Sebastian Pokutta"
  venue: "ICML 2025 (PMLR 267; read from arXiv 2502.15051v2)"
  url: "https://arxiv.org/abs/2502.15051"
---

> [!tldr]
> - **Claim.** The class clusters inside a CNN's middle layers can be described algebraically: each class sits near the zero set of a handful of polynomials, the generators of that class's *vanishing ideal*. Those polynomials, used as features, make classes linearly separable long before the network's own head does.
> - **The model.** A *VI-Net* truncates a pretrained ResNet at an intermediate layer, computes per-class polynomial generators on the latent activations, prunes them down to the discriminative ones, and stacks one polynomial layer plus a linear classifier on top.
> - **The surprising result.** On CIFAR-100, VI-Net34-Small keeps 74.03% accuracy against the full ResNet-34's 74.75% with 5.88M parameters instead of 20.35M. A linear probe at the same depth collapses.
> - **Theory.** The polynomial layer can be written as a two-layer network with an inclusion-exclusion activation, which lets the authors plug VI-Nets into Bartlett's spectral-complexity bound.
> - **Where it is thin.** Only CIFAR-10/100 and ResNet-18/34; the generalization bound is never evaluated numerically; and the "higher throughput" claim fails for the Large variants.

Most work on representation geometry asks what shape one class's activations make. This paper asks that and then cashes the answer in. If you can write down the shape of each class as equations, you can classify by checking which equations a new point satisfies, and you no longer need the layers that would have done that work for you.

The tool is *vanishing ideals* from computational algebra. The contribution is mostly engineering that makes these algorithms survive 128-dimensional, noisy, thousands-of-points latent spaces, plus a pruning score that keeps only the polynomials that tell classes apart. I read the arXiv v2 (June 2025), which carries the ICML 2025 proceedings header; all numbers below come from it unless I mark them as mine.

## The problem: a network's tail does a job you might describe more cheaply

Train a ResNet on CIFAR-100. Somewhere in the middle, the activations already encode which class an image belongs to, but not in a form a single linear layer can read. The remaining blocks exist largely to bend those clusters until a final linear head can cut them apart.

The manifold hypothesis offers a different way to read the same middle layer. If each class's activations lie on its own low-dimensional manifold, you could skip the bending and simply ask, for a new point, "which manifold is this point on?" Figure 1 from the paper shows the contrast.

![Figure 1 from Pelleriti et al. (2025): a baseline network reads its output as class probabilities, while the truncated network reads its latent space as a set of class manifolds characterized by polynomials](/imgs/blogs/approximating-latent-manifolds-in-neural-networks-via-vanishing-ideals-fig1.webp)

The authors describe each manifold as the zero set of polynomials, justified by the Nash-Tognoli theorem, which says every compact smooth manifold is diffeomorphic to a real algebraic variety. Diffeomorphic is not equal, but it makes polynomials a principled choice.

## Vanishing ideals in one picture

**Analogy.** Think of a class as a crowd standing in a field. A polynomial "vanishes" on the crowd if, evaluated at every person's position, it returns zero. A polynomial like "distance from the centre squared minus a quarter" vanishes on a crowd standing in a ring of radius one half. The set of *all* polynomials that vanish on the crowd is its vanishing ideal.

**The math.** Let $Z = \{z_1, \dots, z_m\} \subseteq \mathbb{R}^n$ be the latent activations of one class at layer $L'$, and let $\mathcal{P}$ be all $n$-variate polynomials. The vanishing ideal and its inverse, the algebraic variety of a set of polynomials $F$, are

$$
\mathcal{I}(Z) = \{\, g \in \mathcal{P} : g(z_i) = 0 \ \text{for all } i \in [m] \,\}, \qquad
\mathcal{V}(F) = \{\, z \in \mathbb{R}^n : g(z) = 0 \ \text{for all } g \in F \,\}.
$$

$\mathcal{I}(Z)$ is infinite (multiply any vanishing polynomial by anything and it still vanishes), but by Hilbert's basis theorem it is generated by finitely many polynomials. Those generators are the compact description you want: a short list of equations that the class satisfies.

![Two classes on concentric rings in a 2D latent space, each the zero set of one quadratic, with no straight line able to separate them](/imgs/blogs/approximating-latent-manifolds-in-neural-networks-via-vanishing-ideals-1.webp)

**Worked example.** Put class A on the circle of radius 0.5 and class B on the circle of radius 1. No line separates them. But $p_A(z) = z_1^2 + z_2^2 - 0.25$ vanishes on every A point and $p_B(z) = z_1^2 + z_2^2 - 1$ vanishes on every B point. One generator per class is enough to describe each ring exactly.

## From zero sets to linear separability

Generators are equations; the paper turns them into features. Suppose class $k$ has generators $p^k_1, \dots, p^k_{n_k}$. For a latent point $z$, define

$$
g^k(z) = \big(|p^k_1(z)|, \dots, |p^k_{n_k}(z)|\big) \in \mathbb{R}^{n_k}, \qquad
G(z) = \big(g^1(z), \dots, g^K(z)\big) \in \mathbb{R}^{n_1 + \cdots + n_K}.
$$

Here $K$ is the number of classes and $G$ is the polynomial layer, which the paper labels (POLY). The classifier is then just $x \mapsto W\,G(\hat\phi(x))$, where $\hat\phi$ is the truncated network and $W \in \mathbb{R}^{K \times (n_1 + \cdots + n_K)}$ maps the features to $K$ logits.

**Why this separates.** If $z$ belongs to class $k$, the class-$k$ block of $G(z)$ is near zero, because those generators vanish on class $k$. The other blocks are positive, because generators of class $j$ have no reason to vanish on class $k$. Every class gets a "silent block", and a linear layer can read which block is silent.

![Before and after: concentric rings in latent space become two points on the axes of the feature space |p_A|, |p_B|, where a diagonal line separates them](/imgs/blogs/approximating-latent-manifolds-in-neural-networks-via-vanishing-ideals-2.webp)

**Worked example, continued.** Take $z = (0.5, 0)$, an A point. Then $|p_A(z)| = 0$ and $|p_B(z)| = |0.25 - 1| = 0.75$, so $G(z) = (0, 0.75)$. A B point at $z = (1, 0)$ gives $G(z) = (0.75, 0)$. The rule "logit for A equals $|p_B| - |p_A|$" is linear in $G$ and classifies both correctly. The nonlinearity lives entirely in the generators.

It is a polynomial feature map whose monomials are chosen not by a fixed recipe but by what each class's data actually satisfies.

## Why both the exact and the approximate ideal fail

The naive plan is "compute $\mathcal{I}(Z)$ for each class". It fails in two opposite ways, and the paper's framing of this tension is one of its clearest parts.

**Too tight.** A finite set of points is itself a variety. By the ideal-variety correspondence, $\mathcal{V}(\mathcal{I}(Z)) = Z$: the exact generators describe your sample and nothing else. A test point one pixel off the training activations is "not on the manifold". There is no generalization.

**Too loose.** Real activations are noisy, so the field uses *approximately* vanishing polynomials. The definition needs care:

$$
\operatorname{MSE}(g, Z) = \frac{1}{m}\sum_{i=1}^{m} g(z_i)^2 \le \psi, \qquad \text{with the leading coefficient of } g \text{ equal to } 1.
$$

The tolerance $\psi \ge 0$ sets how close to zero counts as zero. The leading-coefficient constraint (the coefficient of the highest-degree monomial is pinned to 1) blocks a cheat: without it, you could scale any polynomial by ${10}^{-6}$ and call it vanishing. That failure has a name, the spurious vanishing problem.

Even with that constraint, the ideal *generated by* all $\psi$-approximately vanishing polynomials is typically the whole polynomial ring, the unit ideal. Its zero set is empty and it says nothing about $Z$. So the target is neither ideal. It is a *chosen subset* $G$ of constructed generators whose variety $\mathcal{V}(G)$ approximates the class manifold.

![A spectrum from the exact vanishing ideal, whose zero set is only the sample, to the approximate vanishing ideal, which generates everything, with the selected sparse discriminative subset in the useful middle](/imgs/blogs/approximating-latent-manifolds-in-neural-networks-via-vanishing-ideals-4.webp)

The paper picks that subset by two criteria: **low complexity** (few monomials, low degree) and **discriminative power** (the polynomial does not also vanish on other classes). The next two sections take them in turn.

## Finding sparse generators: ABM and OAVI

**The problem.** A dense degree-5 polynomial in 128 variables has $\binom{133}{5} \approx 321$ million possible monomials (author-computed). Evaluating thousands of such polynomials per image is hopeless. You need generators whose coefficient vectors are mostly zero.

**The mechanism.** Both algorithms the paper uses build generators degree by degree with the same skeleton:

1. Keep an *order ideal* $O$: a set of monomials closed under division (if $x^2 y$ is in $O$, so are ${1}, x, y, x^2$). Start with $O = \{1\}$.
2. Look at the *border*: monomials one degree step outside $O$.
3. For each border monomial $u$, try to write $u$ as a combination of the monomials in $O$ that nearly cancels on the data, that is, find $c$ such that $u + \sum_j c_j t_j$ approximately vanishes.
4. If it vanishes within $\psi$, it becomes a generator. If not, $u$ joins $O$ and becomes a building block for higher degrees.
5. Stop when the border is empty or the degree cap is hit (the paper uses $d = 5$).

The two algorithms differ only in step 3. **ABM** (Approximate Buchberger-Möller) takes the eigenvector of the smallest eigenvalue of $A^\top A$, where $A$ holds the evaluations of the border monomial and the order ideal on all points. **OAVI** (Oracle Approximate Vanishing Ideal) instead solves a convex problem,

$$
c \in \arg\min_{\|y\|_1 \le \tau - 1} \; \frac{1}{m}\, \big\| A y + b \big\|_2^2 ,
$$

where $A = O(X)$ is the evaluation matrix of the order ideal on the points, $b = u(X)$ is the border monomial's evaluation vector, and $\tau$ bounds the $\ell_1$ norm of the coefficients. With Frank-Wolfe as the oracle, the $\ell_1$ ball yields sparse $c$ for free, because Frank-Wolfe moves toward one vertex of the ball (one monomial) per step.

**When it fails.** The leading term structure means generators are only as good as the monomial ordering and the scale of the data. Both algorithms assume points in $[-1, 1]^n$, and $\psi$ is meaningless without a fixed scale. That is why the scaling tricks below are not optional. One reading note: Algorithm 2 in the appendix, as printed, adds a generator when the smallest eigenvalue is *at least* $\epsilon$, which reads inverted relative to the prose (small eigenvalue means a near-vanishing combination). I treat it as a typo; the prose and Limbeck's original agree on the intended direction.

## Pruning for discrimination

Sparse generators are not yet useful ones. The authors report that most constructed generators capture global structure of the dataset rather than class-specific structure. A polynomial that vanishes on every class is a correct description of class $j$ and useless for telling $j$ apart from anything.

**The score.** For a generator $p$ of class $j$, with $Z^k = \{z^k_1, \dots, z^k_{m_k}\}$ the latent points of class $k$,

$$
s_j(p) = \min_{k \ne j} \; \frac{1}{m_k} \sum_{i=1}^{m_k} \big| p(z^k_i) \big| .
$$

It is the average loudness of $p$ on its *quietest* rival class. A low score means there is some other class where $p$ also nearly vanishes, so it cannot tell those two apart. The paper ranks each class's generators by $s_j$ and keeps the top fraction per class, since different class manifolds have different complexity.

![Worked pruning example: four generators of class A, their mean absolute value on classes B and C, the min-score, and which are kept or pruned](/imgs/blogs/approximating-latent-manifolds-in-neural-networks-via-vanishing-ideals-3.webp)

**Worked example.** Four generators of class A, scored against classes B and C:

| Generator | Mean $\lvert p \rvert$ on B | Mean $\lvert p \rvert$ on C | Score (min) | Decision |
| --- | --- | --- | --- | --- |
| $p_1$ | 0.75 | 0.31 | 0.31 | keep |
| $p_2$ | 0.02 | 0.03 | 0.02 | prune (global structure) |
| $p_3$ | 0.40 | 0.01 | 0.01 | prune (also vanishes on C) |
| $p_4$ | 0.55 | 0.20 | 0.20 | keep |

$p_3$ is the instructive case: very loud on B, so a mean-over-classes score would rank it well, but it is blind to C. The min is what catches it. (Illustrative numbers, mine.)

**The sparsity dividend.** Pruning polynomials also prunes monomials. Stack the coefficient vectors as columns of a matrix with one row per monomial; deleting columns can leave rows that are entirely zero, and those monomials never need to be evaluated. The paper's Figure 2 illustrates exactly this, and its appendix Figure 6 shows the surviving monomial count can drop below the 128 PCA dimensions at heavy pruning. After pruning, the remaining coefficients and the final linear layer are retrained with SGD to recover lost accuracy.

## Making it scale: three adaptations

Prior vanishing ideal work topped out around 67 dimensions, and already produced millions of polynomials there. The paper makes three changes.

- **Stochastic construction.** Run ABM or OAVI on a random subsample of each class instead of all of it. The memory bottleneck is $A$, which is $m \times |O|$, so subsampling $m$ directly cuts it. The CIFAR-10 truncation experiment uses 512 training images per class.
- **PCA to 128 dimensions.** Reduce the latent features before computing generators, so the monomial count is governed by 128 variables, not by thousands of channels.
- **Lower precision and tanh rescaling.** Compute in float16, and squash features with $z \mapsto \tanh\big((z - \mu)/\sigma\big)$, using a per-feature mean $\mu$ and standard deviation $\sigma$ collected like batch-norm running statistics. This keeps data in $[-1, 1]^n$ at train and test time, so $\psi = 0.1$ means the same thing everywhere.

These choices cost some initial accuracy but preserve the *monomial structure*, which is what matters, since coefficients get retrained anyway. The full pipeline (Algorithm 1) is then: cut at $L'$, compute and prune per-class generators, build $G$, and jointly retrain the coefficients and a linear head $W_F$, giving $W_F \circ G \circ \phi_{L'}$. The backbone stays frozen, so this is linear probing with a much smarter feature map.

## Theory: a polynomial layer is a two-layer network

The theoretical section asks whether a VI-Net can generalize *better* than its baseline, using the spectral complexity of Bartlett, Foster and Telgarsky (2017). For a depth-$L$ network with weights $W_i$ and $\rho_i$-Lipschitz activations,

$$
R_\phi = \Big(\prod_{i=1}^{L} \rho_i \,\|W_i\|_2\Big)\Big(\sum_{i=1}^{L} \frac{\|W_i^\top\|_{2,1}^{2/3}}{\|W_i\|_2^{2/3}}\Big)^{3/2},
$$

and the generalization gap scales with $R_\phi$ divided by the margin.

**The trick.** To fit $G$ into that format, the authors need a polynomial layer that looks like "matrix, activation, matrix". They use the polarization identity: any monomial is a signed sum of powers of sums. In the simplest case,

$$
xy = \tfrac{1}{2}\big[(x + y)^2 - x^2 - y^2\big].
$$

The *InEx activation* $\alpha_d$ generalizes this to degree $d$ by inclusion-exclusion over subsets of variables. A matrix $W_M$ builds the subset sums, the stacked activation $\sigma$ raises them to the power and signs them, so $\sigma(W_M z)$ holds the $S$ monomials needed, and a coefficient matrix $W_C$ combines them into the $N$ generators. So $G = W_C \circ \sigma \circ W_M$ (Lemma 4.4), and the whole VI-Net has $L' + 3$ layers: the kept backbone, then $W_M$, $W_C$, $W_F$, with Lipschitz constants $(d, 1, 1)$ for the new ones, assuming inputs in $[-1, 1]^n$.

**The result.** Theorem 4.5 writes $R_{\tilde\phi_{L'}} = \kappa \cdot R_\phi$, a ratio between the three new layers and the $L - L'$ removed ones. With the coefficient $\ell_1$ bound $\tau$ and two norm bounds $\lambda_1, \lambda_2$ on the head, the new layers' spectral product is bounded by a term that, as I read the typeset bound, grows like ${2}^d\, d\,\tau\,\lambda_1\sqrt{NS}$, and the sum term by ${2}^{2d/3} S^{2/3} + N^{2/3} S^{1/3} + \lambda_2^{2/3}$. Few monomials ($S$), few generators ($N$) and low degree ($d$) shrink $\kappa$. That is the formal case for sparsity and pruning.

**When it fails.** The theorem gives a ratio, not a number. The paper never computes $\kappa$ for any of its trained VI-Nets, so "can in principle offer tighter bounds" stays in principle. The ${2}^d$ factor also means the bound penalizes degree hard; at $d = 5$ it is already a factor of 32.

## What the experiments show

Setup: CIFAR-10 with ResNet-18 and CIFAR-100 with ResNet-34, $\psi = 0.1$, $d = 5$, PCA to 128, SGD with learning rate 0.05 and momentum 0.9. Three heads are compared at the same cut: VI-Net, a plain **Linear Head**, and **Random Monomials**, a polynomial layer of identical shape with randomly sampled monomials.

![Figure 3 from Pelleriti et al. (2025): CIFAR-100 test accuracy of ResNet-34 against the percentage of layers removed for a linear head, random monomials, and VI-Net](/imgs/blogs/approximating-latent-manifolds-in-neural-networks-via-vanishing-ideals-fig3.webp)

Three things stand out in Figure 3. The linear head drops steeply as layers are removed, which is the expected "not linearly separable yet" story. VI-Net stays close to the 74.8% baseline even with half the layers gone. And VI-Net beats Random Monomials almost everywhere, which is the key control: the gain is not "any nonlinearity helps" but "the monomials the vanishing ideal picked help". The two are close only right at the start of residual blocks, where far more monomials get generated.

The cost of computing generators climbs sharply the earlier you cut.

![Table 1 from Pelleriti et al. (2025): monomials, polynomials and computation time produced by the vanishing ideal algorithm as more layers are removed, for ResNet-18 on CIFAR-10 and ResNet-34 on CIFAR-100](/imgs/blogs/approximating-latent-manifolds-in-neural-networks-via-vanishing-ideals-fig2.webp)

For ResNet-34 on CIFAR-100, cutting 7.1% of layers yields 237 monomials and 12,997 polynomials in 8.56 s; cutting 75.8% yields 7,625 monomials, 188,743 polynomials and 3,368.76 s. The authors link this to intrinsic dimension: earlier layers have higher intrinsic dimension (Levina-Bickel estimate, appendix Figure 12), and a more complex manifold needs a more intricate variety. Even the largest count is about 0.0024% of the 321 million possible degree-5 monomials (author-computed), so the generators stay sparse.

My reading of the late-cut rows, not the paper's: 130 monomials over 128 PCA dimensions at 6.7% removal on CIFAR-10 means almost every surviving monomial is degree one. Near the head, the classes are already nearly linear, and the algebra says so.

![Figure 4 from Pelleriti et al. (2025): CIFAR-100 ResNet-34 accuracy against the percentage of layers removed, coloured by the fraction of polynomials pruned](/imgs/blogs/approximating-latent-manifolds-in-neural-networks-via-vanishing-ideals-fig5.webp)

Pruning is cheap until it is not. Moderate pruning barely moves accuracy; aggressive pruning hurts most at early cuts, where the appendix shows the surviving monomial count falling below 128. On CIFAR-10, removing up to 40% of polynomials has negligible impact and real damage appears only above 90% pruning. ABM and both OAVI variants give similar VI-Nets, with ABM slightly ahead in intermediate layers, which suggests the method is not hostage to one algorithm.

### Parameter efficiency

![Table 2 from Pelleriti et al. (2025): total, base and polynomial parameters, accuracy and throughput for VI-Net variants against ResNet-18 and ResNet-34](/imgs/blogs/approximating-latent-manifolds-in-neural-networks-via-vanishing-ideals-fig4.webp)

| Model (CIFAR-100) | Params | Share of ResNet-34 | Acc (%) | Throughput vs baseline |
| --- | --- | --- | --- | --- |
| VI-Net34-Tiny | 3.52M | 17% | 71.94 | 1.49x |
| VI-Net34-Small | 5.88M | 29% | 74.03 | 1.33x |
| VI-Net34-Medium | 14.60M | 72% | 74.66 | 1.04x |
| VI-Net34-Large | 19.32M | 95% | 74.78 | 0.99x |
| ResNet-34 | 20.35M | 100% | 74.75 | 1.00x |

Shares and throughput ratios are author-computed from Table 2. On CIFAR-10, VI-Net18-Small reaches 92.66% against ResNet-18's 92.89% with 25% of the parameters and 1.19x the throughput. The Tiny variants, cut deep into layer 2 or 3, cost about 3 points on CIFAR-100 and 4 on CIFAR-10.

Two cautions sit inside the table. Throughput standard deviations are large (ResNet-18: 66,533 ± 12,577 images per second), so the Medium-tier gains are within noise. And both Large variants are *slower* than their baselines (VI-Net18-Large: 62,086 against 66,533), which contradicts the abstract's blanket "higher throughput".

**What may not transfer.** The setup leans on small images, convolutional backbones, 10 to 100 classes, and a PCA bottleneck to 128 dimensions. A 4,096-dimensional transformer residual stream with thousands of classes or open-ended next-token prediction is a different regime, and the authors name it as future work rather than claim it.

## What this means for interpretability

Pitched as efficiency, the paper's most interesting output for interpretability is a *per-layer, per-class algebraic description*.

- **A complexity readout.** Monomial and generator counts per layer track intrinsic dimension, and spike at residual block boundaries, which the authors read as a shift in the data's algebraic structure.
- **Explicit equations.** A sparse generator names the monomials it uses. Unlike a k-nearest-neighbour graph or a simplicial complex, you get a formula, which in principle can be inspected for which PCA directions interact.
- **A linear probe with a better null.** "Linear probe fails at layer $\ell$" is usually read as "information not yet available". VI-Net shows the information is available, just curved.

It sits beside other geometric readings on this site: whether [token embeddings even form a manifold](/blog/paper-reading/ai-interpretability/token-embeddings-violate-the-manifold-hypothesis), the study of [manifolds learned for modular addition](/blog/paper-reading/ai-interpretability/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio), and the curvature-flow view of [how feature geometry evolves across layers](/blog/paper-reading/ai-interpretability/neural-feature-geometry-evolves-as-discrete-ricci-flow). The token-embedding paper is a useful warning here: if latent class sets are stratified rather than smooth manifolds, the Nash-Tognoli justification weakens, though polynomial zero sets can represent some singular sets too.

## Critique

**What is strong.** The exact-versus-approximate framing is clean and correct, and the min-over-classes pruning score is simple and well motivated. The Random Monomials control is exactly the right ablation: it isolates "which monomials" from "polynomial capacity". The engineering (stochastic subsampling, PCA, tanh scaling) is what moves vanishing ideals from 67 dimensions to real latent spaces.

**What is weak.**

- **Narrow evaluation.** Two datasets, two ResNets, and no comparison to obvious alternatives such as a small MLP head, kernel features, or a pruned or distilled ResNet of matching size.
- **Theory not instantiated.** $\kappa$ is never computed, so the generalization story has no empirical check.
- **Parameter accounting does not reconcile.** Appendix A.1 says every ResNet-34 variant uses 512 monomials and 12,800 polynomials with a coefficient matrix of ${12800} \times {512}$, which would be about 6.6M entries, yet Table 2 lists 0.67M or 0.40M polynomial parameters. Similarly, all ResNet-18 variants are said to share the same sizes, yet their polynomial parameters range from 0.39M to 1.18M. Perhaps Table 2 counts non-zeros or includes the PCA layer, but the paper does not say.
- **"Manifold" is assumed, not tested.** The paper shows that polynomials discriminate classes, which is weaker than showing that the class sets are manifolds the variety approximates. No experiment checks that $\mathcal{V}(G)$ actually tracks held-out class points geometrically.

**What would change my mind.** If a matched-size MLP head or a degree-2 polynomial head with learned (not vanishing-ideal) monomials matched VI-Net at the same cuts, I would conclude the algebra is incidental and the gain is just a good nonlinear probe. Conversely, if computed $\kappa$ values came out below 1 and VI-Nets showed a smaller train-test gap than their baselines, the generalization claim would earn real weight.

## References

- Pelleriti, N., Zimmer, M., Wirth, E., and Pokutta, S. (2025). *Approximating Latent Manifolds in Neural Networks via Vanishing Ideals.* ICML 2025, PMLR 267. [arXiv:2502.15051](https://arxiv.org/abs/2502.15051) (v2 read for this post). Venue page: [icml.cc/virtual/2025/poster/45012](https://icml.cc/virtual/2025/poster/45012).
- Code: [github.com/ZIB-IOL/approximating-neural-network-manifolds](https://github.com/ZIB-IOL/approximating-neural-network-manifolds).
- Wirth, E. and Pokutta, S. (2022). Conditional gradients for the approximate vanishing ideal (OAVI).
- Limbeck, J. (2014). Computation of approximate border bases and applications (ABM).
- Bartlett, P., Foster, D., and Telgarsky, M. (2017). Spectrally-normalized margin bounds for neural networks.
- Related on this site: [Token Embeddings Violate the Manifold Hypothesis](/blog/paper-reading/ai-interpretability/token-embeddings-violate-the-manifold-hypothesis), [The Manifolds of Modular Addition](/blog/paper-reading/ai-interpretability/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio), [Neural Feature Geometry Evolves as Discrete Ricci Flow](/blog/paper-reading/ai-interpretability/neural-feature-geometry-evolves-as-discrete-ricci-flow).
