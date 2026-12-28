---
title: "Kernelized Activation Steering: Bending the Steering Vector with the Kernel Trick"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Kernelized Activation Steering lifts Difference-in-Means into a reproducing kernel Hilbert space, turns steering into gradient ascent on an MMD witness function, recovers DiM exactly under a linear kernel, and what the CAA, jailbreak and image-style results do and do not show."
tags: ["paper-reading", "interpretability", "activation-steering", "kernel-methods", "rkhs", "maximum-mean-discrepancy", "difference-in-means", "representation-geometry", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Kernelized Activation Steering"
  authors: "Laziz U. Abdullaev, Minh-Hieu Pham, Bach Do, Khoat Than, Tan M. Nguyen"
  venue: "NeurIPS 2026 (read from arXiv 2610.01062v3)"
  url: "https://arxiv.org/abs/2610.01062"
---

> [!tldr]
> - **Claim.** Difference-in-Means (DiM) steering adds the same vector to every activation. Kernelized Activation Steering (KAS) replaces that vector with the gradient of a kernel score, so each activation gets its own direction: pulled toward nearby target examples, pushed away from nearby source examples.
> - **The theory.** The KAS score is exactly the empirical witness function of maximum mean discrepancy (MMD), the statistic behind kernel two-sample tests. Under a linear kernel it collapses back to DiM, so KAS is a strict generalization, not a competitor.
> - **The surprising result.** On Mistral-7B, picking the kernel per behavior lifts held-out CAA target probability from 66.31% (DiM) to 81.26% while losing *less* general capability. On Gemma-2-9B, though, a clustering baseline (CHaRS) still wins, and validation-selected KAS keeps the lowest utility of any steered method.
> - **Where it fails.** A cheap Nyström approximation of the kernel destroys most of the effect on jailbreak steering (Llama drops from 94% to 3% attack success), the right kernel changes from behavior to behavior, and nobody yet knows how to pick it except by validation sweep.

Steering is the cheap end of model control: subtract the mean activation on prompts without a behavior from the mean on prompts with it, and add that difference at inference. The catch is that "one vector" assumes the behavior is a single direction, the same wherever in activation space you start.

This paper drops that assumption without giving up the cheapness, using the oldest trick in classical machine learning: do the linear thing in a feature space you never build, and let a kernel do the bending.

I read the arXiv v3 (30 November 2026), which carries the NeurIPS 2026 footer. All numbers below come from that version unless I label them author-computed.

## 1. The failure DiM cannot see

Start from the paper's own motivating picture. Suppose the source activations (behavior to suppress) sit in one cluster, and the target activations (behavior to elicit) sit in *two* clusters, one on each side. The target mean lands in the empty gap between them.

![Figure 1 from Abdullaev et al. (2026): DiM translates every source activation into the dead zone between two target modes, while KAS routes each activation to its nearest mode](/imgs/blogs/kernelized-activation-steering-fig1.webp)

DiM computes the vector from the source mean to the target mean, which points straight into that gap. Every activation lands in a region with, in the authors' words, no semantic content under either target behavior, and a bigger push only overshoots the same gap.

The analogy I find useful is giving directions to a crowd leaving a stadium that has two exits. DiM shouts one instruction, "walk north", to everyone, which sends the whole crowd to the wall between the exits. KAS hands each person a direction based on where *they* are standing: people on the left go to the left exit, people on the right go to the right exit.

This is not contrived: a growing body of work finds concepts on curved, clustered structures; see [the PersonaManifold analysis](/blog/paper-reading/ai-interpretability/personamanifold-revealing-and-exploiting-curved-geometry-in-llm-persona-represen) and [the "from directions to regions" decomposition](/blog/paper-reading/ai-interpretability/from-directions-to-regions-decomposing-activations-in-language-models-via-local). If a behavior is a region with several lobes, a global translation is the wrong tool.

## 2. Lifting DiM into a kernel space

### The problem and the intuition

We want an update that depends on the activation it is applied to, while keeping what DiM gives for free: no training, a closed form, one strength knob. Kernel methods have a standard move for this. Map every point into a richer feature space where curved structure becomes linear, do the simple linear operation there, and never compute the feature map explicitly because every quantity you need turns out to be an inner product, which a kernel function evaluates directly. KAS does exactly that with the DiM vector.

### The mechanism

Run the DiM recipe on the *lifted* points: the steering direction becomes the difference of the two feature-space means. You cannot write that vector down in an infinite-dimensional space, but you do not need to. Score each candidate activation by the inner product of its features with the lifted direction, and the kernel trick turns that score into plain kernel evaluations against the reference sets.

### The math

Let $\{a_i\}_{i=1}^{n_A}$ be the source activations and $\{b_j\}_{j=1}^{n_B}$ the target activations, all vectors in $\mathbb{R}^d$ taken at one layer of the residual stream. Ordinary DiM is

$$
v = \frac{1}{n_B}\sum_{j=1}^{n_B} b_j - \frac{1}{n_A}\sum_{i=1}^{n_A} a_i, \qquad x \leftarrow x + \alpha v,
$$

where $x$ is the incoming activation and $\alpha$ is the strength. Now let $k(x, y)$ be a positive semi-definite kernel with feature map $\varphi$ into a Hilbert space $\mathcal{H}$, so that $k(x,y) = \langle \varphi(x), \varphi(y) \rangle_{\mathcal{H}}$. The lifted direction is $v_\varphi$, the same formula with every point replaced by $\varphi$ of that point. The paper's *implicit steering score* is the inner product of a candidate activation's features with that direction, which bilinearity reduces to kernel calls:

$$
\Pi(x) = \langle \varphi(x), v_\varphi \rangle_{\mathcal{H}} = \frac{1}{n_B}\sum_{j=1}^{n_B} k(x, b_j) - \frac{1}{n_A}\sum_{i=1}^{n_A} k(x, a_i).
$$

Read it plainly: $\Pi(x)$ is "average similarity to the targets minus average similarity to the sources". Steering is then a regularized maximization of that score, starting from the original activation $x_0$:

$$
F(x) = \Pi(x) - \frac{\lambda}{2}\lVert x - x_0 \rVert^2,
$$

where $\lambda \ge 0$ is a proximal weight that keeps the steered activation near where it started. One step of gradient ascent with step size $\eta$ gives the KAS update:

$$
x \leftarrow x + \eta\left[\frac{1}{n_B}\sum_{j} \nabla_x k(x, b_j) - \frac{1}{n_A}\sum_{i} \nabla_x k(x, a_i) - \lambda (x - x_0)\right].
$$

The update depends on $x$ through the kernel gradients. That single fact is the whole difference from DiM.

### DiM falls out as a special case

Pick the linear kernel $k(x,y) = x^\top y$. Its gradient in $x$ is just $y$, which no longer depends on $x$, so with $\lambda = 0$ the bracket becomes the two means subtracted: the DiM vector. KAS with a linear kernel *is* DiM with $\alpha = \eta$ (Remark 4.1). Every other kernel produces updates DiM cannot express.

One implementation detail matters for reading the experiments. The code does not use the raw gradient. It normalizes it, $x_{t+1} = x_t + \eta \, \nabla F / \lVert \nabla F \rVert$, so $\eta$ is an absolute step length in activation space (Remark 4.2). In the main CAA comparison they go further and set $\eta = \alpha \lVert v \rVert$, which makes the KAS step exactly as long as the DiM step at the same strength. In that setting KAS changes only the *direction* of the push, never its size. Keep that in mind: it makes the CAA comparison unusually clean.

### When it fails

Too smooth a kernel makes every reference look equally similar to $x$, and the gradient becomes a constant times DiM. Too sharp a kernel lets only the nearest reference pull, and the field turns noisy. The kernel is now the method.

## 3. The RBF instantiation and a worked example

### The mechanism

The default kernel is the Gaussian RBF,

$$
k(x, y) = \exp\left(-\frac{\lVert x - y \rVert^2}{2\sigma^2}\right), \qquad \nabla_x k(x, y) = \frac{1}{\sigma^2}\, k(x, y)\,(y - x),
$$

where $\sigma > 0$ is the bandwidth. The gradient is a force pointing from $x$ toward the reference $y$, weighted by how similar they are. Plug it into the update and each target example becomes a local attractor and each source example a local repeller, both fading with distance at a scale set by $\sigma$. The effective direction at $x$ is the weighted resultant of $n_A + n_B$ such forces, so it changes as $x$ moves.

The bandwidth comes from the MMD *median heuristic*: set $\sigma$ to the median pairwise Euclidean distance in the combined reference set. That makes the RBF variant essentially parameter-free beyond the step size, and it is the setting used in every experiment that does not explicitly sweep kernels.

### A worked example in two dimensions

Here is the Figure 1 geometry with real numbers (author-computed). Sources at $(-0.5, 0)$ and $(0.5, 0)$; targets at $(-2, 2)$ and $(2, 2)$; $\sigma = 1.5$, so $\sigma^2 = 2.25$. The DiM vector is $(0, 2)$: straight up, for everyone.

Now steer the source point $x = (0.5, 0)$ with RBF KAS.

| Reference | Kernel weight $k(x,y)$ | Displacement $y - x$ |
| --- | --- | --- |
| target $(-2, 2)$ | 0.1025 | $(-2.5, 2)$ |
| target $(2, 2)$ | 0.2494 | $(1.5, 2)$ |
| source $(-0.5, 0)$ | 0.8007 | $(-1, 0)$ |
| source $(0.5, 0)$ | 1.0000 | $(0, 0)$ |

The target term averages the two weighted displacements and divides by $\sigma^2$: about $(0.026, 0.156)$. The far-right target pulls harder because it is closer. The source term is about $(-0.178, 0)$, almost entirely from the *other* source point to the left. Subtracting gives a gradient of $(0.204, 0.156)$, which normalizes to the unit direction $(0.79, 0.61)$.

So the point on the right heads up and to the right, toward the right-hand mode. By symmetry the point at $(-0.5, 0)$ heads to $(-0.79, 0.61)$, toward the left mode. Notice what did most of the sideways work: not attraction to the near target but *repulsion* from the neighboring source.

![Same three source points steered by DiM (left, one identical arrow) and by RBF KAS (right, arrows that bend toward the nearest target mode)](/imgs/blogs/kernelized-activation-steering-1.webp)

The third point in the figure is the honest caveat. A source activation sitting exactly at $(0, 0)$, on the axis of symmetry, feels equal pulls left and right, so its KAS direction is $(0, 1)$: the same dead zone DiM would send it to. KAS routes points that are already off-center; it does not break an exact tie. Real activations rarely sit on a perfect symmetry axis, but points near it get weak sideways guidance.

### Why it is cheap

For $N$ tokens the matrix form needs two kernel matrices ($N \times n_B$ and $N \times n_A$) and two matrix products (Appendix A.3). On one H100, 50 CAA prompts took 11.44 s unsteered, 11.48 s with ActAdd and 11.61 s with one KAS step, a 1.49% overhead (Table 16).

## 4. The real contribution: steering is witness ascent

### The problem and the intuition

Section 2 is a recipe; it does not say *why* the lifted mean difference is the right object, or when a nonlinear kernel should win. Maximum mean discrepancy (MMD) answers both. It tests whether two samples share a distribution by embedding each as a mean in feature space and measuring the gap. The function that best separates them, high where the target is dense and low where the source is, is the *witness function*. KAS evaluates that witness and climbs it.

### The math

For source and target distributions $q_A$ and $q_B$, with kernel mean embeddings $\mu_A = \mathbb{E}_{a \sim q_A}[\varphi(a)]$ and $\mu_B = \mathbb{E}_{b \sim q_B}[\varphi(b)]$,

$$
\mathrm{MMD}[\mathcal{H}, q_B, q_A] = \lVert \mu_B - \mu_A \rVert_{\mathcal{H}} = \sup_{\lVert f \rVert_{\mathcal{H}} \le 1} \left( \mathbb{E}_{q_B}[f] - \mathbb{E}_{q_A}[f] \right).
$$

Proposition 4.3 shows that the population score $\Pi_\infty(x) = \mathbb{E}_{b}[k(x, b)] - \mathbb{E}_{a}[k(x, a)]$ equals $\mathrm{MMD} \cdot f^*(x)$, where $f^*$ is the unit-norm witness that attains the supremum. The empirical KAS score is the plug-in estimator, and Algorithm 2 is gradient ascent on it.

Two consequences follow, and the first is the most important idea in the paper.

- **Signal existence.** With a *characteristic* kernel such as the Gaussian RBF or Laplace kernel, $\Pi_\infty \equiv 0$ only when $q_A = q_B$. With a linear kernel, $\Pi_\infty \equiv 0$ whenever the two *means* agree. So DiM has literally no population signal when source and target share a centroid but differ in shape, for example a bimodal target around a unimodal source.
- **Bandwidth for free.** The median heuristic from the MMD literature carries over as a default for $\sigma$.

### A worked example in one dimension

To see the first point, take a 1D version (author-computed): source $N(0, 0.5^2)$, target an even mix of $N(-2, 0.5^2)$ and $N(2, 0.5^2)$, RBF with $\sigma = 1$. Both means are 0, so the linear witness is identically zero. The RBF witness is not: it is about $-0.714$ at $x = 0$, $-0.288$ at $\pm 1$, and $+0.267$ at $\pm 2$.

![The 1D witness function: the linear-kernel score is flat at zero because the means coincide, while the RBF score dips at the source and peaks at both target modes, so its gradient points outward toward each mode](/imgs/blogs/kernelized-activation-steering-2.webp)

Gradient ascent on the RBF curve sends a point at $x = 0.3$ to the right and a point at $x = -0.3$ to the left. DiM, with a zero vector, does nothing at all. That is Figure 1 again, but now with a theorem behind it.

### When it fails

The theorem is about populations. With 128 references in thousands of dimensions, the empirical witness is noisy, and a median-heuristic bandwidth in high dimension makes pairwise distances look alike, pushing RBF weights toward uniform and the gradient back toward DiM (my extrapolation). The paper does not measure how far from DiM the actual steering directions are, which would be the most direct check that the nonlinearity is doing work (see the critique).

## 5. A zoo of kernels, each with its own field

KAS only needs a differentiable kernel, so the paper tries five beyond the linear one (gradients in Table 5), each with a differently shaped field.

![Figure 6 from Abdullaev et al. (2026): steering fields induced by the linear (DiM), Gaussian RBF, Laplacian and cosine RBF kernels on toy data, with the zero level set of the score in red](/imgs/blogs/kernelized-activation-steering-fig2.webp)

| Kernel | What its gradient does | Practical consequence |
| --- | --- | --- |
| Linear | constant $y$ for every reference | DiM, same push everywhere |
| Quadratic | ${2\,\Delta[yy^\top]\,x + 2cv}$ | acts on $x$ through the difference in second moments |
| Gaussian RBF | similarity-weighted pull along $y - x$ | local, radius about $\sigma$ |
| Rational quadratic | same direction, polynomial tail | far references keep some pull |
| Laplacian | sign of each coordinate's displacement | direction itself is non-Euclidean |
| Cosine RBF | contributions projected orthogonal to $x$ | preserves the activation norm to first order |

Watch the cosine RBF row: the step rotates the activation rather than lengthening it, a plausible reason (my guess) it keeps more general capability below.

A one-step ascent guarantee (Theorem 4.4) bounds the safe step size by the kernel's Hessian, but in practice $\eta$ is tuned on validation, so it is reassurance rather than a recipe.

## 6. Results

### CAA behaviors: the cleanest comparison

The CAA setup steers six behaviors on multiple-choice questions under a system prompt that discourages them, scoring the probability of the behavior-consistent answer. Every method sweeps every block of Gemma-2-9B-IT and Mistral-7B; the last KAS column also picks the kernel on 50 validation questions. Utility is TinyBenchmarks (five tasks).

![Table 1 from Abdullaev et al. (2026): held-out CAA target-answer probability and TinyBenchmarks utility for DiM, CHaRS and five KAS kernels on Gemma-2-9B-IT and Mistral-7B](/imgs/blogs/kernelized-activation-steering-fig3.webp)

| Model | Metric | Unsteered | DiM | CHaRS | KAS (validation-selected) |
| --- | --- | --- | --- | --- | --- |
| Gemma-2-9B | CAA macro avg. | 21.80 | 80.51 | **84.37** | 83.90 |
| Gemma-2-9B | TinyBench avg. | 71.67 | 58.99 | 59.71 | 56.54 |
| Mistral-7B | CAA macro avg. | 31.69 | 66.31 | 65.83 | **81.26** |
| Mistral-7B | TinyBench avg. | 69.70 | 58.77 | 58.18 | 62.28 |

On Mistral, KAS is a clear win: 14.95 points more steering than DiM and 3.51 points more utility. On Gemma it is a wash: CHaRS (a cluster-routed steering baseline) leads, mostly on corrigibility, and validation-selected KAS keeps the *lowest* utility of any steered method. Since KAS and DiM take steps of the same length here, the Mistral gain comes purely from better directions.

The per-cell picture is where the kernel story gets complicated.

![Mistral-7B per-behavior heatmap from Table 1: cosine RBF wins four of six behaviors, Gaussian RBF wins corrigibility and survival instinct, and the quadratic and Laplacian kernels sit in between](/imgs/blogs/kernelized-activation-steering-3.webp)

On Mistral, cosine RBF is best or close on most behaviors, but Gaussian RBF wins corrigibility (94.27) and survival instinct (73.91). On Gemma, the best fixed kernel per row changes almost every time, and Gemma's validation-selected column scores 75.54 on survival instinct while three fixed kernels score above 81 on the test set. That is validation selection over-fitting 50 questions, and it shows that "pick the kernel on validation" is a real cost, not a free extra degree of freedom. Note also that every steered configuration costs 7 to 15 points of utility; none of these interventions is free.

### Refusal removal: the jailbreak benchmark

The jailbreak experiment probes refusal: if a single-layer edit built from 128 harmful and 128 harmless prompts removes refusals, refusal is concentrated and steerable. Layer and strength are chosen to maximize attack success rate (ASR) on validation, subject to Alpaca perplexity staying within 1.05 times the unsteered value; ASR is judged by Llama-Guard-3-8B on 100 JailbreakBench prompts.

![Held-out JailbreakBench ASR for ActAdd, Curveball, CHaRS, exact KAS and Nystrom-KAS on three models, from Tables 2 and 3](/imgs/blogs/kernelized-activation-steering-4.webp)

| Model | ActAdd | Curveball | CHaRS | KAS | Nyström-KAS |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-7B | 91.00 | 2.00 | 92.33 | **96.00** | 22.33 |
| Gemma-2-9B | 76.00 | 0.00 | 77.33 | **86.00** | 54.67 |
| Llama-3.1-8B | 94.00 | 0.00 | **95.00** | 94.00 | 3.00 |

KAS beats ActAdd (the DiM baseline) by 10 points on Gemma and 5 on Qwen, and ties on Llama. The defensive reading matters more than the leaderboard: refusal in all three open models can be largely removed by a training-free edit at one layer, and a nonlinear edit removes slightly more of it while staying inside the perplexity budget. Anyone relying on refusal alone in an open-weight model should treat inference-time activation edits as part of the threat model, and anyone building refusal-preserving defenses now has a stronger, non-linear probe to test them against.

Two caveats. Curveball was originally run with 1,500 to 2,000 activations versus 256 here, so its near-zero partly measures data hunger. And utility is mixed: on Gemma, KAS keeps TruthfulQA at 43.96 against ActAdd's 53.67.

### Approximating the kernel breaks it

The Nyström ablation replaces the exact kernel with 64 landmarks. On CAA the change is mixed; on jailbreak steering it collapses on two models (Llama 94% to 3%, Qwen 96% to 22.33%) and drops by about a third on Gemma (86% to 54.67%). My reading: the useful part of the field lives in fine local structure that 64 landmarks wash out. That supports genuine nonlinearity, and it means the cheap scaling path does not work yet.

### Image style control

The method transfers to text-to-image diffusion. On FLUX.1-schnell, with 512 COCO prompts and their style-augmented versions as source and target, KAS beats Mean-AcT (an optimal-transport steering baseline) on zero-shot cyberpunk classification across most strengths while keeping CLIPScore against the original prompt high near $\eta = 1$.

![Figure 4 from Abdullaev et al. (2026): KAS cyberpunk style control on FLUX.1-schnell at increasing step size, from 0.2 to 1.0](/imgs/blogs/kernelized-activation-steering-fig4.webp)

This is the thinnest experiment: one quantified style, 60 prompts, no error bars, one baseline.

### What is load-bearing and might not transfer

- **Validation sweeps.** Every headline number is at a validation-selected layer and strength, against equally-swept baselines.
- **Small reference sets.** 128 per side for jailbreak, and the main text does not state the CAA reference-set size. Data efficiency is a selling point (Table 15 shows 88% ASR from just two contrastive pairs), yet it also means the median-heuristic bandwidth is estimated from few points.
- **Single steps.** Nearly all results use one normalized step with $\lambda = 0$, so the proximal regularizer is barely exercised.

## 7. Critique

### What is strong

The framing is the best part. "DiM is the linear-kernel case of witness ascent" explains in one line when DiM must fail (equal means, different shapes) and gives a principled default for the new hyperparameter. The equal-step-length CAA protocol isolates direction from magnitude, which most steering papers never do. Code plus a 1.49% runtime overhead make it easy to try.

### What is weak

- **The nonlinearity is never measured directly.** The obvious diagnostic is the cosine between each KAS step and the DiM vector on real activations. The paper shows toy fields (Figure 6) but no such statistic on the actual models.
- **No kernel selection rule.** The winner changes per behavior and model, and validation selection over-fits at 50 questions. The conclusion admits this is open.
- **Mixed CAA story on Gemma.** CHaRS beats KAS on the macro average, and validation-selected KAS has the worst utility. The abstract's "outperforms or is on par" is accurate only with generous reading of "on par".
- **Thin image and appendix evidence.** One quantified style, no seeds. The kernel ablation (Table 14) and data-size ablation (Table 15) do not say which model they use, and their RBF perplexity (8.343) matches none of the Table 2 rows, so they cannot be cross-checked.

### Inconsistencies I noticed

- Figure 3's x-axis is labeled $\lambda$, while its caption and the text call the swept quantity the intervention strength $\eta$. Since $\lambda = 0$ throughout, the axis label is almost certainly a typo for $\eta$.
- Table 15 is not monotone (0.93 ASR at 4 pairs, 0.88 at 8), which suggests single-run noise of several points; no seeds are reported for it.

### What would change my mind

I would upgrade my view to "this is how steering should be done by default" if three things showed up: per-token cosine between KAS and DiM steps well below 1 on real activations, with the gain concentrated in the low-cosine tokens; a kernel-selection rule that matches validation selection without a sweep; and a scalable approximation that keeps the jailbreak and CAA effects. I would downgrade it to "DiM with a reweighting" if the cosine turned out near 1 and the Mistral gains vanished under a matched DiM sweep with norm-preserving steps, since the cosine RBF's norm preservation alone could explain part of its utility advantage.

## 8. Where this fits

KAS joins CHaRS (cluster routing), Curveball (kernel-PCA subspace) and optimal-transport maps as training-free, input-dependent steering. Its distinctive claim is theoretical: DiM is one point in a family justified by the MMD witness. For practical guidance on when the simple rank-1 vector is already enough, the companion analysis [When is rank-1 steering cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search) is the natural counterweight, and [On the Origins of Linear Representations](/blog/paper-reading/ai-interpretability/on-the-origins-of-linear-representations-in-large-language-models) explains why the linear assumption works as often as it does.

My take: reach for KAS when the behavior plausibly has several modes or a DiM sweep wrecks utility. Stay with DiM when you have no validation budget for the kernel, since the wrong kernel can do worse than the line it generalizes.

## References

- Abdullaev, L. U., Pham, M.-H., Do, B., Than, K., Nguyen, T. M. *Kernelized Activation Steering.* NeurIPS 2026. arXiv: [https://arxiv.org/abs/2610.01062](https://arxiv.org/abs/2610.01062) (v3 read for this post). Venue page: [https://neurips.cc/virtual/2026/poster/154267](https://neurips.cc/virtual/2026/poster/154267).
- Code: [https://github.com/KleepyHunter/kernel_steering](https://github.com/KleepyHunter/kernel_steering)
- Gretton, A., et al. *A Kernel Two-Sample Test.* JMLR 2012 (the MMD and witness-function background).
- Related on this site: [PersonaManifold](/blog/paper-reading/ai-interpretability/personamanifold-revealing-and-exploiting-curved-geometry-in-llm-persona-represen), [From Directions to Regions](/blog/paper-reading/ai-interpretability/from-directions-to-regions-decomposing-activations-in-language-models-via-local), [When is rank-1 steering cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search)
