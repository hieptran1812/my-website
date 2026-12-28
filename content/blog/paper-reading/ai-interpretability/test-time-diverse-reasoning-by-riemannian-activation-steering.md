---
title: "SPREAD: Steering Best-of-N Samples Apart on a Product of Spheres"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How SPREAD turns N parallel reasoning samples into a geometry problem: give each sample a steering vector on its own sphere, maximize the summed squared volume of every subset of steered activations, and solve it with Riemannian block coordinate descent."
tags: ["paper-reading", "activation-steering", "riemannian-optimization", "product-of-spheres", "log-determinant", "generation-diversity", "best-of-n", "representation-geometry", "interpretability", "spread", "aaai-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/test-time-diverse-reasoning-by-riemannian-activation-steering-fig1.webp"
excerpt: "Best-of-N only helps if the N samples disagree. SPREAD makes them disagree in hidden-state space by pushing their activations to span the largest possible volume, one small sphere per sample."
paper:
  title: "Test-time Diverse Reasoning by Riemannian Activation Steering"
  authors: "Ly Tran Ho Khanh, Dongxuan Zhu, Man-Chung Yue, Viet Anh Nguyen"
  venue: "AAAI 2026; read from arXiv 2511.08305v1 (carries the AAAI 2026 copyright line)"
  url: "https://arxiv.org/abs/2511.08305"
---

> [!tldr]
> **Claim.** Best-of-N reasoning is capped by how different the N candidates really are, and temperature sampling often hands you N copies of the same mistake. SPREAD (SPherical intervention for REAsoning Diversity) adds one steering vector per sample at a few token anchors, chosen to maximize the total squared volume spanned by every subset of the steered hidden states.
>
> **Why it matters.** It recasts "make the samples differ" as a clean optimization: a log-determinant objective over a product of spheres, solved by Riemannian block coordinate descent with a provable convergence rate and only one hyperparameter.
>
> **Most surprising.** The "every subset" objective collapses into a single N by N determinant, $\log\det(I + G)$, through a classic determinantal point process identity, so the exponential sum costs nothing extra.
>
> **Where it is thin.** Gains on Pass@N are mostly one or two problems on a 30-problem benchmark, measured with a single seed. My own step-size arithmetic suggests the optimizer barely moves the vectors from their initialization, and the paper has no ablation that would rule that out.

Sample eight solutions to a hard math problem and you often get the same idea eight times, worded eight ways. If that idea is wrong, Best-of-N has nothing to pick from. SPREAD, an AAAI 2026 paper, attacks that sameness inside the model rather than at the token sampler. I read the arXiv v1 PDF, which already carries the AAAI 2026 copyright notice. Numbers I computed myself are labeled author-computed.

## 1. The problem: N samples, one idea

Best-of-N sampling generates N candidates and keeps the best one, judged by a verifier, a reward model, or a vote. Its ceiling is set by the candidates: if the right answer never appears, no selector can find it. The paper calls the failure mode a lack of variance in reasoning paths. The model "recites the same error" even under stochastic decoding.

The usual knobs (temperature, top-k, nucleus sampling) reshape the next-token distribution. They change words more readily than strategies.

Measuring reasoning diversity is also hard: lexical metrics are fooled by synonyms, semantic ones by added detail. So the authors pick a proxy already sitting in memory: **the diversity of the hidden activations** of the N samples. They say plainly that diverse activations do not guarantee diverse reasoning. The bet is that a fast, training-free push apart in hidden space nudges the samples toward different "thought paths".

## 2. Where SPREAD intervenes

**Analogy.** Picture N hikers who start at the same trailhead and tend to walk in single file. At a few checkpoints, a guide gives each hiker a small shove in a different direction, sized so nobody is pushed off the mountain. Between checkpoints the hikers walk normally, but each keeps leaning in the direction of their last shove.

![Figure 1 from Ho Khanh et al. (2026): N reasoning paths decode in parallel; at each synchronization anchor the last-token hidden vectors of all paths are collected, Algorithm 1 computes one steering vector per path, and the vectors are applied until the next anchor](/imgs/blogs/test-time-diverse-reasoning-by-riemannian-activation-steering-fig1.webp)

**Mechanism.** SPREAD runs N sequences in one batch. At a synchronization anchor, a fixed token position $\tau$, it reads the final hidden vector of the last token in each sequence and stacks them as columns:

- $H = [h_1, \ldots, h_N] \in \mathbb{R}^{p \times N}$, where $p$ is the hidden size and $h_i$ belongs to sample $i$.
- It solves a small optimization for $V = [v_1, \ldots, v_N]$, one steering vector per sample.
- It adds $v_i$ to sample $i$'s residual stream activation for every subsequent token until the next anchor, where it recomputes.

In the experiments the anchors sit at $\tau \in \{100, 600, 1100, 1600\}$ out of a 2,048-token budget. The vectors are added at layer 28, the final layer of both Qwen2.5-1.5B models tested, with $p = 1536$. The appendix writes the edit as standard activation addition, $\tilde x^{(l+1)} = x^{(l+1)} + v^{(l+1)}$. No training and no extra scoring network are involved.

## 3. The objective: the volume of every subset

**The problem.** We need a single number that says "these N vectors are spread out". The natural choice is the volume of the parallelepiped they span. The paper defines it as the convex hull $\mathcal{P}(\{h_1, \ldots, h_n\}) = \{\sum_i \lambda_i h_i : \lambda \in [0,1]^n\}$.

Volume of the whole set alone is a fragile target. With N vectors, you could get a big volume by keeping N minus 1 vectors in a tight cluster and flinging one far away. The authors want robust diversity: **every subset** of the steered vectors should also span a big volume.

![Figure 2 from Ho Khanh et al. (2026): two hidden vectors h1 and h2 (blue squares) are moved by steering vectors v1 and v2, each constrained to a circle, so the new parallelogram (red) has a larger area than the original (dashed blue)](/imgs/blogs/test-time-diverse-reasoning-by-riemannian-activation-steering-fig2.webp)

**The math.** Let $\alpha_i \gt 0$ bound the squared size of the steering vector for sample $i$, and let $\mathbb{I}$ range over all ${2^{N}}$ index subsets. Problem (1) of the paper is

$$
\max_{\forall i:\ \|v_i\|_2^2 \le \alpha_i} \ \sum_{\mathbb{I} \in 2^{[N]}} \operatorname{Volume}\Big(\mathcal{P}\big(\{h_i + v_i\}_{i \in \mathbb{I}}\big)\Big)^2 .
$$

The squared-norm bound keeps each steered state $h_i + v_i$ inside a "trust region" of radius $\sqrt{\alpha_i}$ around the original. Too large a radius, the paper warns, could erase what $h_i$ stores and collapse generation.

Summing over ${2^{N}}$ subsets looks expensive. It is not. The squared volume of a subset equals the determinant of the Gram matrix of those columns. A determinantal point process identity (Kulesza and Taskar, Theorem 2.1) says that the sum of all principal minors of a matrix $G$ equals $\det(I + G)$. That gives Proposition 2:

$$
\min_{\forall i:\ \|v_i\|_2^2 \le \alpha_i} \ \ell(V) \triangleq -\log\det\big[I + (H + V)^\top (H + V)\big].
$$

Here $I$ is the N by N identity and $(H+V)^\top(H+V)$ is the N by N Gram matrix of the steered activations. Its entry $(i, j)$ is the dot product of steered sample $i$ with steered sample $j$. The determinant is over an N by N matrix, so the cost is set by the number of samples, not by $p$.

**Worked example (author-computed).** Take two 2D activations that point almost the same way: $h_1 = (2, 0)$ and $h_2 = (2, 0.2)$. The four subsets contribute:

| Subset | What it measures | Before steering | After best steering |
| --- | --- | --- | --- |
| empty set | always 1 | 1 | 1 |
| $\{1\}$ | squared length of sample 1 | 4.00 | 5.35 |
| $\{2\}$ | squared length of sample 2 | 4.04 | 5.41 |
| $\{1, 2\}$ | squared area of the parallelogram | 0.16 | 5.72 |
| **total** | $\det(I + G)$ | **9.20** | **17.48** |

You can check the "before" column directly: the Gram matrix is $G = \begin{bmatrix} 4 & 4 \\ 4 & 4.04 \end{bmatrix}$, and $\det(I + G) = 5 \times 5.04 - 16 = 9.2$. The pair's area is a thin sliver. Its squared area is ${0.16}$.

The "after" column is the best pair of steering vectors of length 0.5 each, which I found by brute-force grid search over both angles. The pair's squared area grows about 36 times, from 0.16 to 5.72.

![Worked example: the four subset terms of the log-determinant objective for two nearly parallel 2D activations, before and after steering each by a vector of length 0.5](/imgs/blogs/test-time-diverse-reasoning-by-riemannian-activation-steering-1.webp)

Notice something the paper does not spell out. The singleton terms are squared lengths, so the objective also rewards making each steered vector **longer**. In my toy the optimal steering vectors do not point straight sideways. They tilt outward, away from the origin, by roughly 30 degrees: $v_1 \approx (0.28, -0.42)$ and $v_2 \approx (0.24, 0.44)$. Pure perpendicular pushes score 15.50. The tilted optimum scores 17.48. The objective rewards both spreading and growing, and the identity matrix inside the determinant is exactly what makes those singleton terms appear.

**When it fails.** Volume is blind to meaning. Two activations can be far apart for reasons unrelated to strategy, such as a switch of notation.

## 4. Non-convex, and the constraint always binds

The feasible set (a product of balls) is convex, but the objective is not. The paper gives a two-line counterexample (Example 3). Take $H = I_2$. With $V_1 = 0$ the steered matrix is $I$ and $\ell = -\log 4$. With $V_2 = -2I$ it is $-I$, also $\ell = -\log 4$. Their midpoint $V_3 = -I$ makes $H + V_3 = 0$ and $\ell = 0$, which is worse than both endpoints. A convex function could never do that.

So finding the global optimum is NP-hard in general, the paper notes. Instead it proves a structural fact, Proposition 4: at any optimum, **every norm constraint is tight**, $\|v_i\|_2^2 = \alpha_i$.

The proof idea: if some multiplier $\lambda_i$ were zero, KKT stationarity forces $h_i + v_i = 0$. Swapping $v_i$ for any other feasible vector then strictly improves the objective, by the matrix determinant lemma. Contradiction, so every constraint binds.

This turns balls into spheres:

$$
\min \Big\{ \ell(V) \ :\ \|v_i\|_2^2 = \alpha_i,\ \ V = [v_1, \ldots, v_N] \Big\}.
$$

Equality constraints are not convex, but they are a smooth manifold: a product of N spheres, $\mathcal{M} = \mathcal{M}_1 \times \cdots \times \mathcal{M}_N$, where $\mathcal{M}_i$ is the sphere of radius $\sqrt{\alpha_i}$ in $\mathbb{R}^p$. Riemannian optimization knows exactly how to walk on that.

## 5. Riemannian block coordinate descent

**Analogy.** You are standing on a globe and want to walk downhill. Your compass reads the slope in 3D, which partly points into the ground. You throw away the into-the-ground part, keep the part that lies flat along the surface, and then walk along a great circle rather than in a straight line that would leave the globe.

**Mechanism, step by step.** Algorithm 1 cycles through the samples. For each $i$, holding every other $v_j$ fixed at its latest value:

1. **Euclidean gradient.** Compute $g_i$, the ordinary gradient of $\ell$ with respect to $v_i$. Lemma 5 gives it in closed form as column $i$ of $-2(H + V)M^{-1}$, with $M = I + (H+V)^\top(H+V)$.
2. **Project onto the tangent plane.** The tangent space of the sphere at $v_i$ is every direction orthogonal to $v_i$. Removing the radial part gives the Riemannian gradient.
3. **Step along the sphere.** Move along the great circle in the descent direction using the exponential map, which keeps $v_i$ exactly on its sphere.

![One SPREAD update for a single sample: the raw gradient at the current steering endpoint is projected onto the tangent line, then the endpoint moves along the circle of allowed steering vectors](/imgs/blogs/test-time-diverse-reasoning-by-riemannian-activation-steering-2.webp)

**The math.** The projection and the resulting Riemannian gradient (Lemma 5) are

$$
\operatorname{grad}_i \ell(V) = \Big(I - \tfrac{1}{\alpha_i} v_i v_i^\top\Big) g_i = g_i - \tfrac{1}{\alpha_i}\big(g_i^\top v_i\big)\, v_i .
$$

The factor $\frac{1}{\alpha_i}$ appears because $v_i$ has squared length $\alpha_i$, not 1, so $\frac{1}{\alpha_i} v_i v_i^\top$ is the projector onto the radial direction. With descent direction $d_i = -\operatorname{grad}_i \ell(V)$ and step size $\eta_i$, the exponential map on a sphere of radius $\sqrt{\alpha_i}$ is

$$
\operatorname{Exp}_{v_i}(\eta_i d_i) = \cos\!\Big(\tfrac{\eta_i \|d_i\|_2}{\sqrt{\alpha_i}}\Big) v_i + \sin\!\Big(\tfrac{\eta_i \|d_i\|_2}{\sqrt{\alpha_i}}\Big) \frac{d_i}{\|d_i\|_2}\sqrt{\alpha_i} .
$$

Read it as a rotation. The quantity $\theta_i = \eta_i \|d_i\|_2 / \sqrt{\alpha_i}$ is the angle, in radians, that $v_i$ turns through. The cosine term shrinks the old direction and the sine term grows the new one, so the length stays $\sqrt{\alpha_i}$ by construction.

**Why blocks.** The tangent space of a product splits into N independent pieces, so one global step becomes N cheap sphere steps, each using the freshest values of the others. That is the block coordinate descent of Gutman and Ho-Nguyen (2023), whose convergence theorem the paper borrows.

**Initialization.** Each $v_i$ starts by pointing away from the centroid of the batch, with a dash of noise, scaled to the sphere:

$$
v_i^{(0)} = \sqrt{\alpha_i}\ \frac{h_i + \varepsilon_i - \bar h}{\|h_i + \varepsilon_i - \bar h\|_2}, \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma^2 I), \quad \bar h = \tfrac{1}{N}\textstyle\sum_i h_i .
$$

This is already a sensible diversity move on its own: push every sample radially away from the group's center. Keep that in mind for Section 6.

**Worked example (author-computed).** On my two-vector toy, the centroid initialization alone lifts $\det(I + G)$ from 9.20 to 15.74. Twenty iterations of Algorithm 1 with the paper's step size then climb to 16.83. The grid-search optimum is 17.48. So on this toy, initialization does most of the work, and the theory-safe step size closes only part of the remaining gap in 20 iterations.

## 6. Convergence, and the price of a safe step

**What is proved.** Theorem 6 says that with $\eta_i = 1/L_i$, the gradient norm goes to zero, the best gradient norm after $k$ iterations shrinks like ${1/\sqrt{k}}$, and every limit point is a stationary point. The block smoothness constant is

$$
L_i = 2 + 4\big(\|H\|_F + \sqrt{\bar\alpha}\big)^2 + \frac{2}{\sqrt{\alpha_i}}\big(\|H\|_F + \sqrt{\bar\alpha}\big), \qquad \bar\alpha = \textstyle\sum_i \alpha_i .
$$

Here $\|H\|_F$ is the Frobenius norm of the stacked activations. Each step with this step size provably decreases the objective, so the paper argues no learning-rate tuning is needed.

**My analysis: how far can one step turn?** The angle a step turns through is $\theta_i = \|d_i\|_2 / (L_i \sqrt{\alpha_i})$. The appendix also bounds the gradient: $\|d_i\|_2 \le \|g_i\|_2 \le 2X$, where $X = \|H\|_F + \sqrt{\bar\alpha}$. Plug both into $L_i$ and the algebra simplifies to a clean ceiling (author-derived):

$$
\theta_i \ \le\ \frac{1}{1 + 2X\sqrt{\alpha_i}} .
$$

The paper does not report activation norms, so take a hypothetical one. Suppose every last-layer activation has $\|h_i\| = 100$, with $N = 8$ and $C = 1$. Then $\|H\|_F \approx 283$, $\sqrt{\alpha_i} \approx 0.26$, and the ceiling is about 0.007 radians, roughly 0.4 degrees per iteration. With $K = 20$ iterations, no steering vector can turn more than about 8 degrees from where it started.

That is a ceiling; the real gradient is usually well under the worst-case bound. If those norms are near realistic, the vectors SPREAD ships are, within a few degrees, its initialization: away from the centroid, plus noise. This is my inference, and an init-only ablation ($K = 0$) would settle it. The paper does not run one.

## 7. One knob: the radius C

Problem (1) needs N radii. The paper reduces them to one relative constant $C \gt 0$ by setting $\alpha_i = C\|h_i\|_2 / p$, and tests $C \in \{1, 10\}$.

A quirk worth flagging: $\alpha_i$ bounds a **squared** norm but is set proportional to an unsquared norm. The steering length relative to the activation is then $\sqrt{\alpha_i}/\|h_i\| = \sqrt{C / (p\,\|h_i\|)}$. For the same hypothetical $\|h_i\| = 100$ and $p = 1536$, that is about 0.26 percent of the activation's length at $C = 1$ and about 0.8 percent at $C = 10$ (author-computed). Larger activations get relatively smaller pushes. The paper does not discuss this scaling choice.

The intervention also sits at the final layer, so as far as I can tell only the final norm and the unembedding read it. On that reading, SPREAD acts close to a fixed per-sample logit bias until the next anchor. That depends on details the paper does not state, such as whether "layer 28" is before or after the final normalization.

## 8. Results

**Setup.** Three math benchmarks: AIME24 (30 problems), MATH500 (500) and OlympiadBench (675). Two 1.5B models. Five sampling temperatures from 0.2 to 1.0. $K = 20$ iterations per anchor. One seed, 42, on an RTX A5000. The baseline is plain temperature sampling at the same temperature.

The main metric is Pass@N: the fraction of problems where at least one of the N samples is correct. The paper never states N for the main tables in the text. The appendix layer sweep reports Pass@8, and the unique-solution counts top out near 7, so N = 8 is my best reading.

Diversity is scored by GPT-4.1-mini at temperature 0, given the problem and all N solutions in one prompt. It returns a diversity score in $[0, 1]$ and a count of unique approaches.

![Table 1 from Ho Khanh et al. (2026): Pass@N in percent for SPREAD with C = 1 and C = 10 against temperature sampling, across two models, five temperatures and three benchmarks](/imgs/blogs/test-time-diverse-reasoning-by-riemannian-activation-steering-fig3.webp)

Here are the best cells per model, taking each method at its best temperature (from Table 1):

| Model | Benchmark | Best SPREAD | Best sampling | Gap in problems (author-computed) |
| --- | --- | --- | --- | --- |
| Qwen2.5-1.5B | AIME24 | 10.0 | 6.7 | 1 of 30 |
| Qwen2.5-1.5B | MATH500 | 57.6 | 55.8 | about 9 of 500 |
| Qwen2.5-1.5B | OlympiadBench | 30.8 | 30.7 | about 1 of 675 |
| Qwen2.5-Math-1.5B-Instruct | AIME24 | 26.7 | 23.3 | 1 of 30 |
| Qwen2.5-Math-1.5B-Instruct | MATH500 | 85.4 | 84.6 | about 4 of 500 |
| Qwen2.5-Math-1.5B-Instruct | OlympiadBench | 52.3 | 51.0 | about 9 of 675 |

On AIME24, every Pass@N value is a multiple of 3.3 points because one problem is 3.3 percent of 30. The headline AIME gains are one problem each.

**Head to head.** The paper says SPREAD with either C "consistently performs at least as well as" sampling. I tallied all 30 cells of Table 1. Taking the better of the two C values against sampling, SPREAD wins 24, ties 3 and loses 3. With C = 1 alone it wins 21, ties 2 and loses 7, five of those losses on OlympiadBench. The direction is real. "Consistently at least as well" is too strong, and letting SPREAD pick the better of two settings per cell gives it a small selection edge.

![Author-computed tally of Table 1: wins, ties and losses for SPREAD against temperature sampling, ten cells per benchmark](/imgs/blogs/test-time-diverse-reasoning-by-riemannian-activation-steering-3.webp)

**Diversity.** Table 2 tells two stories. On MATH500 and OlympiadBench, the diversity score and the unique-solution count barely move: differences are typically in the second decimal, for example 3.14 against 3.14 unique solutions, or 0.40 against 0.39 diversity.

On AIME24 the gap is large, but it is driven by odd baseline cells. For Qwen2.5-1.5B, sampling's unique count runs 6.67, 3.6, 3.37, 6.17 and 2.97 as temperature falls from 1.0 to 0.2, while SPREAD sits between 5.17 and 6.97. The math model shows the same pattern, with sampling dipping to 3.47 to 3.67 at the three highest temperatures. A count that halves when temperature moves from 1.0 to 0.8 and then recovers at 0.4 looks more like a pipeline artifact than a property of sampling. The appendix's standard deviations for those cells are also unusually small (about 0.4 against roughly 1.0 elsewhere).

![Figure 3 from Ho Khanh et al. (2026): Pass@N against unique solution count on AIME24 with Qwen2.5-1.5B; red circles are SPREAD runs, blue squares are temperature sampling](/imgs/blogs/test-time-diverse-reasoning-by-riemannian-activation-steering-fig4.webp)

In the Pareto plot, SPREAD's red circles sit up and to the right, but the blue squares stuck near three unique solutions are exactly those anomalous cells.

**Does volume predict diversity?** Appendix B.5 generates 16 samples per question, draws ten subsets of 8, and regresses the unique-solution count on cumulative log-determinant volume (binomial logit, per-question intercepts). The slope is $\hat\beta = 0.88$, clustered standard error 0.24, $z = 3.6$: one extra unit of volume multiplies the odds of a unique response by about 2.4. A useful sanity check, though correlational and run only on steered activations.

**Cost.** On synthetic activations, Algorithm 1 with $K = 20$ stays under about 1.6 seconds even at $N = 32$ and $p = 16384$ (the text says under 1.8), paid at each of four anchors.

## 9. The layer sweep

![Figure 6 from Ho Khanh et al. (2026): Pass@8 on AIME24 for Qwen2.5-Math-1.5B-Instruct when the steering layer is varied from 1 to 28, at temperatures 0.6 and 0.8](/imgs/blogs/test-time-diverse-reasoning-by-riemannian-activation-steering-fig5.webp)

The appendix screens the steering layer on AIME24. The curves zigzag between 0.167 and 0.333, which is five to ten problems out of 30. Adjacent layers swing by two or three problems with no visible trend, the signature of noise at this sample size.

Three details stand out. The best point, layer 3 at temperature 0.6 (0.333), beats every main-table AIME result for this model. The curves stop at layer 27, so layer 28, the one the main experiments use, has no point in its own sweep. And the caption says "in %" while the axis is a fraction. None is fatal, but the layer choice is not justified by the paper's own evidence.

## 10. Critique

**Load-bearing in their setup.** Small models, 2,048-token budgets, four fixed anchors, one seed, and Pass@N, which assumes a perfect selector. The introduction motivates Best-of-N with a reward model, but no experiment uses one.

**What is strong.** The optimization story is rigorous and hangs together: subset volumes reduced to one determinant, binding constraints, a product of spheres, and a convergence theorem with explicit constants. The cost depends on N and $p$, not model depth. No training, no auxiliary scorer, and the volume-to-diversity regression is an extra most steering papers skip.

**What is weak.**

- **Statistical power.** One seed, and the AIME gains are single problems. No confidence intervals on Pass@N.
- **Overstated summary.** "Consistently at least as well" conflicts with three to seven losing cells in Table 1, depending on how you count.
- **Suspicious baselines.** The AIME unique-count dips for temperature sampling drive the diversity story and the Pareto plot.
- **Missing ablations.** No init-only run, no random-direction steering of the same norm, no comparison with diverse beam search or other diversity decoders the related-work section names.
- **Unstated N** in the main experiments, and a layer choice not covered by its own sweep.

**What would change my mind.** Three experiments. An init-only ablation ($K = 0$) that does clearly worse than $K = 20$ would show the Riemannian optimizer earns its keep, which my step-size bound doubts. Random steering vectors of the same length doing clearly worse would show the volume objective, not mere perturbation, is the active ingredient. And a multi-seed Best-of-N run with a real reward model, where SPREAD's gain survives, would show the diversity is the useful kind.

## 11. Where it sits

SPREAD is the earlier of two papers from overlapping authors. Its successor, [STARS](/blog/paper-reading/ai-interpretability/exploring-diverse-generation-paths-via-inference-time-stiefel-activation-steerin), keeps the log-determinant objective but makes the steering vectors mutually orthogonal on a Stiefel manifold, intervenes at every token, and swaps the iterative solver for a one-step closed-form update. SPREAD shows why: its solver needs many small, theory-safe steps.

Unlike [spherical steering](/blog/paper-reading/ai-interpretability/spherical-steering-geometry-aware-activation-rotation-for-language-models) or [Grassmannian geodesic steering](/blog/paper-reading/ai-interpretability/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti), which move activations toward a target, SPREAD couples the steering across samples and aims at divergence.

## References

- Ly Tran Ho Khanh, Dongxuan Zhu, Man-Chung Yue, Viet Anh Nguyen. *Test-time Diverse Reasoning by Riemannian Activation Steering.* AAAI 2026. [arXiv:2511.08305](https://arxiv.org/abs/2511.08305) (v1 read for this post).
- Code: [github.com/lythk88/SPREAD](https://github.com/lythk88/SPREAD).
- Kulesza and Taskar. *Determinantal Point Processes for Machine Learning.* Foundations and Trends in Machine Learning, 2012 (the subset-sum identity behind Proposition 2).
- Gutman and Ho-Nguyen. *Coordinate Descent Without Coordinates: Tangent Subspace Descent on Riemannian Manifolds.* Mathematics of Operations Research, 2023 (the convergence theorem SPREAD borrows).
- Boumal. *An Introduction to Optimization on Smooth Manifolds.* Cambridge University Press, 2023.
- On this site: [STARS: Stiefel activation steering for diverse generation](/blog/paper-reading/ai-interpretability/exploring-diverse-generation-paths-via-inference-time-stiefel-activation-steerin), [Spherical Steering](/blog/paper-reading/ai-interpretability/spherical-steering-geometry-aware-activation-rotation-for-language-models), [Grassmannian Geodesic Steering](/blog/paper-reading/ai-interpretability/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti).
