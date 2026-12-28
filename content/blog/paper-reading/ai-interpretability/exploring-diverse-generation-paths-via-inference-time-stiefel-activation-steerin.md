---
title: "STARS: Steering Parallel Generations Apart by Maximizing the Volume of Their Activations"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How STARS turns activation steering from a tool for convergence into a tool for divergence: orthogonal steering vectors on a Stiefel manifold, a log-determinant volume objective, and a one-step closed-form update cheap enough to run at every token."
tags: ["paper-reading", "activation-steering", "stiefel-manifold", "riemannian-optimization", "generation-diversity", "representation-geometry", "interpretability", "stars", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/exploring-diverse-generation-paths-via-inference-time-stiefel-activation-steerin-fig1.webp"
excerpt: "Temperature sampling makes N runs differ in their words. STARS makes them differ in their hidden states, by solving a small manifold optimization at every token that pushes the runs' activations to span the largest possible volume."
paper:
  title: "Exploring Diverse Generation Paths via Inference-time Stiefel Activation Steering"
  authors: "Dongxuan Zhu, Ly Tran Ho Khanh, Andy Yat-Ming Cheung, Man-Chung Yue, Viet Anh Nguyen"
  venue: "ICLR 2026 (poster); read from arXiv 2601.22010v1, the camera-ready version"
  url: "https://arxiv.org/abs/2601.22010"
---

> [!tldr]
> **Claim.** When you sample N answers from a language model in parallel, the runs often walk the same latent path and hand you paraphrases. STARS (Stiefel-based Activation Steering for Diverse ReaSoning) fixes this at inference time, with no training: at every token it collects the N runs' attention activations, computes N mutually orthogonal steering vectors that maximize the volume spanned by the steered activations, and adds them back in.
>
> **Why it matters.** It reframes activation steering, usually a way to push one run toward a fixed concept, as a coordination mechanism that pushes many runs away from each other. The optimization sits on a Stiefel manifold, and the authors derive a one-step update with a closed-form step size that costs milliseconds.
>
> **Most surprising result.** On the TestEval benchmark with Qwen3-1.7B at temperature 0.2, line coverage of N = 20 generated tests jumps from 4.71% with plain sampling to 91.35% with STARS.
>
> **Where it is weak.** Diversity is judged mostly by coverage and an LLM-judged "fluency" score, the motivating use case (best-of-N reasoning) is never benchmarked, a simple mean-repulsion baseline beats STARS on correctness, and several tables disagree with each other.

Best-of-N is the workhorse of test-time scaling. Sample many candidate answers, score them, keep the best. The method only pays off if the candidates are actually different, and in practice they often are not: run the same prompt twenty times at low temperature and you get twenty polite variations of one idea.

This post walks through the ICLR 2026 paper that attacks the problem from inside the network. I read the arXiv version (2601.22010v1), which is marked as the ICLR 2026 camera-ready. Every number below comes from that PDF unless I label it author-computed.

## 1. The problem: N samples, one idea

Temperature and nucleus sampling inject randomness one token at a time. Each run flips its own coins, with no knowledge of what the other runs are doing. There is no global objective saying "these N outputs should cover different ground."

The paper's appendix has a clean illustration. Asked for an idea around the keyword "periodic table", four sampled runs of Qwen2.5-3B produce four versions of "an interactive periodic table app that uses AI or AR." The four STARS runs produce a quantum-state periodic table for materials discovery, an AI reaction predictor, an educational app, and a periodic-table-style map for personalized medicine.

The intuition the paper builds on is that hidden activations are the model's working memory. If N runs occupy nearly the same region of activation space, surface-level randomness in token choice cannot pull them apart for long. So instead of perturbing the output distribution, perturb the hidden states, and do it jointly so that the runs are pushed away from each other.

An analogy: temperature sampling is like telling twenty hikers to each take a random step at every fork. They mostly end up on the same main trail. STARS is a guide who, at every fork, looks at where all twenty are standing and assigns each one a different compass bearing.

## 2. Where STARS intervenes

![Figure 1 from Zhu et al. (2026): N candidate sequences are generated in parallel; at each step, hidden states from one layer are extracted and used to recompute the steering vectors that guide the next token](/imgs/blogs/exploring-diverse-generation-paths-via-inference-time-stiefel-activation-steerin-fig1.webp)

The figure above is the mental model. All N runs decode in lockstep. At each step, one designated layer's activations are pulled out of all N runs, a steering vector is computed for each run, and decoding continues with the steered activations. Runs that emit an end-of-sequence token drop out of the active set.

The steering point is the attention output, before the output projection. For a layer with $M$ heads, the edited block is

$$
x^{(l+1)} = \mathrm{FFN}\Big(\bigoplus_{j=1}^{M} W^o_j\,\big(\mathrm{Attn}_j(x^{(l)}) + v^{(l,j)}\big)\Big),
$$

where $x^{(l)}$ is the layer input, $\mathrm{Attn}_j$ is head $j$'s attention, $W^o_j$ its output projection, $\bigoplus$ concatenates heads, and $v^{(l,j)}$ is the steering vector for head $j$. Stacking all heads gives one activation $h \in \mathbb{R}^d$ per run, with $d = d_h \times M$, and one stacked steering vector $v \in \mathbb{R}^d$.

Why attention and not the residual stream? Appendix B.3 compares the two on Gemma and reports that the pre-projection attention output tolerates strong steering better, which they attribute to later layers being able to compensate. The layer itself is picked by ranking layers on 10% of each benchmark, a point I return to in the critique.

## 3. The objective: maximize the volume of the steered activations

Fix one layer and one token position, and drop those indices. Stack the N runs' activations as columns of $H = [h_1, \ldots, h_N] \in \mathbb{R}^{d \times N}$ and the steering vectors as $V = [v_1, \ldots, v_N] \in \mathbb{R}^{d \times N}$. The question is what "the steered runs are spread out" should mean as a number.

The paper's answer is volume. N vectors span a parallelotope, and its volume is the square root of the determinant of their Gram matrix, $\sqrt{\det((H+V)^\top (H+V))}$. Volume is zero if any vector is a combination of the others, and it grows when the vectors get longer or more mutually perpendicular.

![Toy example: two nearly parallel activation vectors span a thin parallelogram of area 6.0; after volume-maximizing steering they span area 32.0 with a much wider angle](/imgs/blogs/exploring-diverse-generation-paths-via-inference-time-stiefel-activation-steerin-1.webp)

The STARS problem is

$$
\min_{V^\top V = \alpha I} \; \ell(V) \triangleq -\log\det\big((H+V)^\top (H+V)\big).
$$

Every symbol: $\ell$ is the loss (negative log volume squared), $\alpha > 0$ is a user-set magnitude, and the constraint $V^\top V = \alpha I$ says two things at once. Each steering vector has squared norm $\alpha$, so no run can be shoved arbitrarily far, and the steering vectors are mutually orthogonal, $v_i^\top v_j = 0$ for $i \neq j$. The orthogonality is what stops the trivial solution where every run gets the same push.

The log turns the product of singular values into a sum, which is easier to optimize and penalizes any near-zero direction harshly. This is the same log-determinant that appears in determinantal point processes, a standard tool for picking diverse subsets.

### A tiny worked example

Here is a four-dimensional toy I built to make the objective concrete (author-computed, not from the paper). Two runs have activations $h_1 = (3, 1, 0, 0)$ and $h_2 = (3, -1, 0, 0)$. Their cosine similarity is 0.80, and the area of the parallelogram they span is 6.0.

The singular values of $H$ are $\sigma_1 \approx 4.24$ and $\sigma_2 \approx 1.41$. Following the paper's recipe for the magnitude, $\alpha = C \lVert H \rVert_2^2$, and with $C = 0.5$ we get $\alpha = 9$, so each steering vector has norm 3. The figure above shows the best feasible steering I found by running the paper's own Riemannian solver to convergence: the area grows to 32.0 and the cosine drops to 0.46.

## 4. Why a Stiefel manifold, and the slow exact solver

The set $\mathrm{St}(d, N, \alpha) = \{V \in \mathbb{R}^{d \times N} : V^\top V = \alpha I\}$ is a scaled Stiefel manifold: the space of N orthogonal frames of fixed length in $d$ dimensions. It is curved and nonconvex, so the usual recipe of "take a gradient step, then project back" can increase the objective, and its convergence is hard to guarantee.

The standard fix is Riemannian gradient descent. At the current point $V_k$, the feasible directions form the tangent space $T_{V_k} = \{U : V_k^\top U + U^\top V_k = 0\}$. You project the Euclidean gradient onto that tangent space, take a step along it, and then use a retraction to land back on the manifold.

![Riemannian gradient descent on the Stiefel manifold: step along the tangent space, then retract back onto the constraint surface with the polar retraction](/imgs/blogs/exploring-diverse-generation-paths-via-inference-time-stiefel-activation-steerin-2.webp)

Concretely, the Euclidean gradient is $\nabla \ell(V) = -2(H+V)\big[(H+V)^\top (H+V)\big]^{-1}$. The tangent projection is $\mathrm{Proj}_{T_V}(U) = U - V\,\frac{V^\top U + U^\top V}{2\alpha}$, which removes the part of $U$ that would change the lengths or angles of the frame. The polar retraction is

$$
R_V(U) = \sqrt{\alpha}\,(V + U)\,(\alpha I + U^\top U)^{-1/2},
$$

which takes the off-manifold point $V + U$ and rescales it so its columns are again orthogonal with squared norm $\alpha$. Algorithm 2 in the paper runs this with an Armijo backtracking line search, accepting a step only if the loss drops by at least $c\,\eta \lVert S_k \rVert_F^2$.

Theorem 1 gives the guarantee: with the initial step below a computable bound, $\min_{k \le K} \lVert \mathrm{grad}\,\ell(V_k) \rVert_F^2 = O(1/K)$, so the iterates approach a stationary point.

The authors are candid that this is too slow for decoding. Every iteration needs matrix inverses and inverse square roots, the line search may evaluate the log-determinant many times, and the initial step size depends on a constant that is hard to estimate. In their timing table, Algorithm 2 takes 1.2 to 4.3 seconds per call. Running that at every token of every generation is out of the question.

## 5. The one-step update with a closed-form step

The practical algorithm replaces the iterative solver with one carefully chosen step. It has three ingredients: a starting point, a direction, and a step size. Each is chosen so that the step size has a closed form.

### Ingredient 1: start in the null space of H

Algorithm 1 takes the SVD $H = Q \Sigma W^\top$, keeps the last $d - r$ columns of $Q$ (directions that no current activation uses), picks N of them at random, and scales by $\sqrt{\alpha}$. Call the result $V_0$. Proposition 1 shows this always yields a feasible start with $(H+V_0)^\top(H+V_0)$ positive definite, provided $d \ge r + N$. Since $d$ is 1,536 or more and N is at most 20, that condition is trivially met.

Because $H^\top V_0 = 0$, the Gram matrix simplifies to $A = H^\top H + \alpha I$, whose eigenvalues are $\sigma_i^2 + \alpha$. This is the trick that makes everything downstream analytic.

### Ingredient 2: use H itself as the search direction

The paper chooses $S = H$ as the search direction and proves (Proposition 3) that it is a descent direction at $V_0$, meaning $\langle H, \mathrm{grad}\,\ell(V_0)\rangle \lt 0$. It is also free: no gradient needs computing.

### Ingredient 3: a quadratic model of the line search

Exact line search would minimize $L(\eta) = -\log\det[(H + R_V(\eta S))^\top (H + R_V(\eta S))]$ over $\eta \ge 0$, which is intractable. Proposition 2 expands it to second order, $L(\eta) \approx \tfrac{1}{2} D_2 \eta^2 - D_1 \eta - \log\det A$, and Proposition 4 shows that with the choices above both coefficients reduce to sums over singular values:

$$
D_1 = 2\sum_{i=1}^{r} \frac{\sigma_i^2}{\sigma_i^2 + \alpha}, \qquad
D_2 = 4\sum_{i=1}^{r} \left(\frac{\sigma_i^2}{\sigma_i^2 + \alpha}\right)^2, \qquad
\eta^\star = \frac{D_1}{D_2}.
$$

Both are positive, so the step $\eta^\star$ is positive and finite. The update is $V_1 = \sqrt{\alpha}\,(V_0 + \eta^\star H)\,W(\alpha I + (\eta^\star \Sigma)^2)^{-1/2} W^\top$, which is the polar retraction with the inverse square root computed from the SVD you already have. The whole thing costs one thin SVD.

### Running it on the toy

Back to the toy, with $\sigma_1^2 = 18$, $\sigma_2^2 = 2$ and $\alpha = 9$ (author-computed). The ratios are ${18/27 \approx 0.667}$ and ${2/11 \approx 0.182}$, so $D_1 \approx 1.70$, $D_2 \approx 1.91$ and $\eta^\star \approx 0.89$.

| Steering | Area spanned | Cosine of the two runs | Gap to optimum in $\ell$ |
| --- | --- | --- | --- |
| None | 6.0 | 0.80 | n/a |
| Null-space start $V_0$ | 17.2 | 0.42 | 17.8% |
| One-step $V_1$ (STARS) | 25.9 | 0.53 | 6.1% |
| Converged Algorithm 2 | 32.0 | 0.46 | 0 |

All values author-computed. The one step closes most of the gap. The cosine column is the interesting one: the one-step update increases volume over $V_0$ while making the two runs *more* similar in direction, because volume also rewards length.

![Figure 2(d) from Zhu et al. (2026): relative objective gap versus iteration for Algorithm 2 and the one-step Algorithm 3, with d = 2048 and N = 20](/imgs/blogs/exploring-diverse-generation-paths-via-inference-time-stiefel-activation-steerin-fig4.webp)

On random problems the paper reports the one step cuts the relative optimality gap from about 7% to about 2%, at roughly 3% of Algorithm 2's runtime. Their timing table puts Algorithm 3 at 0.015 to 0.103 seconds versus 1.2 to 4.3 seconds for Algorithm 2, across $(d, N)$ from (1024, 8) to (2048, 20). The authors state plainly that no convergence guarantee is possible for a single step; the 2% figure is empirical.

## 6. What the optimum is actually doing (my analysis)

The paper describes STARS as injecting orthogonal, divergent directions. The toy suggests a more specific picture, and it is worth being precise because it changes how you should set $\alpha$.

In the toy, the converged solution puts the steering vectors entirely inside the span of $H$, aligned with its singular directions. The steered matrix becomes $Q_r(\Sigma + \sqrt{\alpha} I)W^\top$: every singular value of $H$ is increased by exactly $\sqrt{\alpha}$, and the null-space directions that Algorithm 1 starts from end up unused. I checked this numerically (the converged area ${7.24 \times 4.41 = 31.97}$ matches), and I suspect it holds whenever $H$ has full column rank, but I have not proved it and the paper does not discuss it.

| Direction | $\sigma_i$ before | $\sigma_i + \sqrt{\alpha}$ after | Growth |
| --- | --- | --- | --- |
| Shared direction (where runs agree) | 4.24 | 7.24 | 1.71x |
| Difference direction (where runs disagree) | 1.41 | 4.41 | 3.12x |

Author-computed. Adding a constant to every singular value is a big relative boost for the small ones, and in activation space the small singular directions are where the runs differ. So the mechanism is less "push each run in a fresh orthogonal direction" and more "amplify the disagreement that already exists, plus inflate everything." The one-step update is a blend: part fresh null-space push from $V_0$, part stretch along $H$.

This has a practical consequence for the magnitude. The paper sets $\alpha = C\lVert H\rVert_2^2$. If all N runs have near-parallel activations of norm $n$ (exactly the collapsed regime STARS targets), then $\lVert H \rVert_2 \approx \sqrt{N}\,n$ and each steering vector has norm about $\sqrt{CN}\,n$. With N = 20 and C = 0.5 that is roughly 3.2 times the activation norm (author-computed under that assumption). The steering is applied to attention outputs before projection, not the residual stream, which softens the blow, but these are not gentle nudges.

## 7. Results

The evaluation uses two benchmarks where diversity is the point. TestEval asks a model to write test cases for Python programs, and N = 20 generated tests are scored by how many lines and branches of the program they jointly cover. LiveIdeaBench asks for scientific ideas from 118 keywords with N = 4, judged by GPT-4.1-mini on originality, feasibility, clarity, fluency (which captures diversity) and flexibility. The baseline is temperature sampling at T from 0.2 to 1.0, and STARS is reported at C = 0.1 and C = 0.5.

### Test case generation

![Table 1 from Zhu et al. (2026): TestEval correctness and coverage for Gemma-1.1-2B-it and Qwen3-1.7B across temperatures, temperature sampling versus STARS at C = 0.1 and C = 0.5](/imgs/blogs/exploring-diverse-generation-paths-via-inference-time-stiefel-activation-steerin-fig2.webp)

Coverage is where STARS shines. On Gemma at T = 0.2, overall line coverage goes from 1.44% to 39.03%. On Qwen3 at T = 0.2 it goes from 4.71% to 91.35%, and the Qwen3 STARS numbers barely move with temperature, staying near 91%.

The cost shows up in correctness on Gemma. Syntax correctness drops from 95.64% to 78.93% at T = 0.2, and execution correctness is tiny for every method, under 4.5%. On Qwen3 the story inverts: plain sampling has only 8% to 18% syntax correctness and STARS lifts it to 72% to 74%.

### The baselines that matter

The main text compares only against temperature sampling, which is the weakest possible foil for an activation-level method. Appendix B.4 adds two activation baselines: RAND (random steering vectors) and MEAN (push each run away from the mean activation, $v_i = \alpha\,(h_i - \bar h)/\lVert h_i - \bar h \rVert$).

![Table 9 from Zhu et al. (2026): Qwen3-1.7B on TestEval with temperature sampling, random steering, mean-repulsion steering and STARS](/imgs/blogs/exploring-diverse-generation-paths-via-inference-time-stiefel-activation-steerin-fig3.webp)

| Qwen3-1.7B, T = 0.2 | Syntax | Executable | Line coverage |
| --- | --- | --- | --- |
| Temperature sampling | 8.17 | 2.69 | 4.71 |
| RAND 0.5 | 18.21 | 12.29 | 58.35 |
| MEAN 0.5 | **91.10** | **63.00** | 62.30 |
| STARS 0.5 | 73.40 | 41.81 | **91.35** |

Percentages, from Tables 1 and 9. Two things stand out. Random steering alone takes coverage from under 5% to 58%, so much of the gain over sampling comes from steering at all, not from the volume objective. And MEAN, a one-line heuristic, beats STARS on both correctness metrics by a wide margin while STARS wins coverage by about 29 points.

On Gemma, RAND and MEAN do almost nothing (coverage stays under 7%) while STARS reaches 32% to 40%. So the coordinated objective clearly matters on one model; on the other, the picture is a trade-off rather than a sweep.

### Idea generation

![Fluency versus temperature on LiveIdeaBench for Qwen2.5-3B-Instruct: temperature sampling falls from 5.42 to 2.68 as temperature drops, while STARS at C = 0.5 stays near 5](/imgs/blogs/exploring-diverse-generation-paths-via-inference-time-stiefel-activation-steerin-4.webp)

The fluency score is the diversity signal, and its shape is the paper's best argument. Sampling's fluency collapses as temperature drops, from 5.42 at T = 1.0 to 2.68 at T = 0.2 on Qwen2.5. STARS at C = 0.5 holds at 5.09 even at T = 0.2, already above sampling's 5.02 at T = 0.8. The other four dimensions barely move, so the average gain is modest: 5.01 to 5.59 at T = 0.2, and 5.71 to 5.80 at T = 1.0.

On Llama-3.2-3B-Instruct the effect is smaller: fluency at T = 0.2 goes from 3.27 to 4.04. Across three seeds (Table 13), standard deviations are mostly below 0.1, but at T = 1.0 the sampling and STARS averages (5.81 and 5.83) sit within each other's noise. The win is a low-temperature win.

One detail the paper does not dwell on: STARS at C = 0.5 lowers originality. In the full-dataset Table 10 it scores 5.65 against sampling's 6.13 at T = 1.0, and in the seed study 5.75 against 6.01.

### The dice experiment

![Roll-a-die probabilities per face from paper Table 15: temperature sampling puts nearly all mass on 2 and 3, STARS with C = 5 spreads it across all six faces](/imgs/blogs/exploring-diverse-generation-paths-via-inference-time-stiefel-activation-steerin-3.webp)

My favourite small result. Asked to "roll a die", Qwen2.5 puts 0.41 on 2 and 0.45 on 3 (0.856 combined), a KL divergence of 0.71 from uniform. With STARS at C = 5 the KL falls to 0.20, and at C = 7 to 0.18. Note those C values are ten times larger than the benchmark setting, and the authors themselves say the distribution never becomes uniform.

### Cost

| Model and task | Sampling (s) | STARS (s) | Overhead |
| --- | --- | --- | --- |
| Gemma-1.1-2B, TestEval | 4.53 | 4.63 | 2% |
| Qwen3-1.7B, TestEval | 9.01 | 9.97 | 11% |
| Qwen2.5-3B, LiveIdeaBench | 3.02 | 5.01 | 66% |
| Llama-3.2-3B, LiveIdeaBench | 4.21 | 4.33 | 3% |

Seconds per question from Table 3; overhead column author-computed. The paper calls the overhead negligible. Three of four rows support that, but a 66% slowdown is not negligible, and it is unexplained.

### What might not transfer

The load-bearing parts of the setup are small models (1.7B to 3B), short outputs, a steering layer chosen by ranking on 10% of the very benchmark being reported, and tasks where any difference counts as useful. Test coverage rewards scattering; a wrong-but-different test still covers lines. A task where diversity must coexist with correctness, like best-of-N math, is the real test, and it is absent.

## 8. Critique

**What is strong.** The framing is genuinely new: activation steering repurposed from convergence to divergence, with a coupled objective across runs. The optimization story is honest and well executed, with a real convergence theorem for the slow solver and a cheap closed-form step whose positivity is proved, not assumed. The low-temperature results on fluency and the dice spread are clean demonstrations that internal-state coordination does something token sampling does not.

**What is weak.**

- **The motivating task is missing.** The introduction is about best-of-N reasoning, math proofs and red-teaming. No experiment measures best-of-N accuracy on a reasoning benchmark.
- **Diversity is never measured directly.** There is no embedding-distance or distinct-n metric, and the "fluency" score depends on a single LLM judge.
- **The baselines are relegated.** MEAN beats STARS on correctness on Qwen3, and RAND recovers most of the coverage gain there. "Consistently outperforms" holds only against temperature sampling.
- **Table inconsistencies.** The Qwen3 STARS 0.1 rows at T = 1.0 and T = 0.8 are identical to the last digit in both Table 1 and Table 9. Gemma's sampling row at T = 1.0 reports 5.36% line coverage in Table 1 and 0.00% in Table 8. Qwen2.5 sampling at T = 1.0 averages 5.71 in Table 2, 5.56 in Table 10 and 5.81 in Table 13. The text says "Gemma-1.5-2B-IT" while every table says Gemma-1.1, and one sentence claims STARS improves execution correctness "by more than" a number that is missing.
- **Qwen3's baseline looks broken.** A syntax correctness of 8% for plain sampling suggests a formatting failure. If so, part of STARS's huge Qwen3 gain may be fixing format rather than adding diversity. That is my reading, not something the paper tests.
- **The geometry is under-explained.** As section 6 shows, the volume objective rewards length as well as angle, and the optimum may amplify existing differences rather than add orthogonal ones. Scaling $\alpha$ with $\lVert H\rVert_2^2$ also makes the steering stronger as N grows.

**Missing ablations.** A normalized objective (volume of unit-normalized vectors, or a cosine-based dispersion) to separate angle from length. Steering at more than one layer. A sweep of N at fixed C. And best-of-N accuracy with a verifier, which is the whole point.

**What would change my mind.** If STARS improved pass@N on a math or coding benchmark with a verifier, at matched compute and against MEAN and RAND, I would treat it as a practical test-time-scaling tool rather than a coverage trick. Conversely, if a length-normalized version of the objective lost most of the gain, that would confirm the "inflate everything" reading.

**How it relates to nearby work.** [Grassmannian Geodesic Steering](/blog/paper-reading/ai-interpretability/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti) argues that additive steering collapses the effective rank of hidden states; STARS is additive steering explicitly designed to increase it, a nice counterpoint. [Conditional optimal bridges for Riemannian steering](/blog/paper-reading/ai-interpretability/conditional-optimal-bridge-for-riemannian-activation-steering) is another case of moving steering onto a manifold. And [reasoning as trajectories in representation space](/blog/paper-reading/ai-interpretability/llm-reasoning-as-trajectories-step-specific-representation-geometry-and-correctn) supplies the picture STARS assumes: a run's reasoning is a path through activation space, so diversifying paths means diversifying activations.

## References

- Zhu, Khanh, Cheung, Yue, Nguyen. "Exploring Diverse Generation Paths via Inference-time Stiefel Activation Steering." ICLR 2026. [arXiv:2601.22010](https://arxiv.org/abs/2601.22010). Venue page: [ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10006851).
- Code: [github.com/lythk88/STARS](https://github.com/lythk88/STARS).
- Boumal. *An Introduction to Optimization on Smooth Manifolds*. Cambridge University Press, 2023.
- Wang et al. "TestEval: Benchmarking Large Language Models for Test Case Generation." 2024.
- Ruan et al. "LiveIdeaBench: Evaluating LLMs' Scientific Creativity and Idea Generation with Minimal Context." 2025.
- On this site: [Grassmannian Geodesic Steering](/blog/paper-reading/ai-interpretability/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti), [Conditional Optimal Bridge for Riemannian Activation Steering](/blog/paper-reading/ai-interpretability/conditional-optimal-bridge-for-riemannian-activation-steering), [LLM Reasoning as Trajectories](/blog/paper-reading/ai-interpretability/llm-reasoning-as-trajectories-step-specific-representation-geometry-and-correctn).
