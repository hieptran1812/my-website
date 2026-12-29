---
title: "LA-LQR: Steering a Video Diffusion Model With a Feedback Controller"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How LA-LQR squeezes a video transformer's activations into 64 numbers, linearizes their dynamics, and solves a control problem to remove unsafe content with feedback, plus what its tables and figures actually support."
tags: ["paper-reading", "ai-interpretability", "activation-steering", "video-generation", "optimal-control", "lqr", "diffusion-transformer", "t2v-safety", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Activation Steering of Video Generation Models via Reduced-Order Linear Optimal Control"
  authors: "Jihoon Hong, Alice Chan, Qiyue Dai, Julian Skifstad, Glen Chou"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2606.04775"
---

> [!tldr]
> - **Claim.** You can steer a text-to-video model like a control engineer steers a vehicle. Watch the activations, measure how far they are from a target, and push only as much as needed, planned across every layer and denoising step.
> - **Trick that makes it possible.** A full control problem would need a matrix of more than 30 petabytes. The authors project activations onto 64 task-relevant directions first.
> - **Headline.** Violation rates fall from 36.9% to about 14% on Wan 2.1 and from 31.5% to 12.2% on HunyuanVideo 1.5.
> - **Catch.** The steered videos drift further from the originals than every baseline's, one category loses much of its motion, and the figure meant to justify reusing linearizations reads backwards as printed.

This post is based on the arXiv version (2606.04775v1, 3 June 2026) of the paper listed at NeurIPS 2026. Numbers come from that text unless I label them as author-computed, which means I worked them out myself from the paper's figures.

## The problem: a push that does not know where it is

**Activation steering** means editing the numbers flowing inside a network while it runs, without changing the weights. The classic recipe is simple. Collect prompts with a property and prompts without it, subtract the average internal activations, and add that difference vector back during generation.

The trouble is that this is a push applied blind, like parking with your eyes shut. It has the same size whether the model was already heading the right way or heading far off. It also ignores how a change at layer 3 will grow or fade by layer 30.

A video diffusion model makes this worse. It runs a stack of transformer blocks several times, once per denoising step, and every block's output feeds the next. An oversized push early on gets carried through hundreds of later operations, which shows up as burned colors, frozen motion or a scene that no longer matches the prompt.

The paper's answer is **LA-LQR** (Latent Activation Linear-Quadratic Regulator). It treats generation as a dynamical system and computes a **closed-loop** correction, one that depends on what the activations are right now.

![Figure 1 from Hong et al. (2026), top panel: LA-LQR projects each block's output into a small latent space, compares the feature strength with a target, and injects a control signal into the text embedding stream. The sample video frames below the diagram are cropped out.](/imgs/blogs/activation-steering-of-video-generation-models-via-reduced-order-linear-optimal-fig1.webp)

## The setup: a video model as a dynamical system

A **diffusion transformer** (DiT) starts from random noise and refines a compressed video over $T$ denoising steps. Each step runs $L$ transformer blocks. A block applies self-attention over video tokens, cross-attention to the text embedding, then a small feed-forward network.

The authors flatten the grid of (step, layer) pairs into one long index $s$. The activation entering each block is the **state** $x_s$, and the whole sampler becomes

$$
x_{s+1} = f_s(x_s, u_s), \qquad s = 0, \ldots, T(L+1) - 1,
$$

where $f_s$ is either a transformer block or, at the end of a denoising pass, the sampler update, and $u_s$ is the **control input**, meaning whatever you add to steer.

Two choices of control are on the table. You can perturb the video tokens, or you can perturb the text embeddings that cross-attention reads. The main experiments use text only: one vector, the same for every text token, at every layer and step. That vector has 5120 entries for Wan 2.1 and 2048 for HunyuanVideo 1.5.

This choice matters. A video activation is enormous, while a text-token vector is a few thousand numbers. Steering through the text keeps the thing you solve for small, and the appendix reports that video-only steering is more prone to artifacts.

## Technique 1: LQR, the textbook controller underneath

### The idea

The **linear-quadratic regulator** (LQR) is one of the oldest results in control theory. If a system moves linearly and you charge a quadratic price both for being off target and for using effort, the best controller has a closed form.

The everyday version is a thermostat that knows how your room heats. It does not slam the heater on full. It weighs how cold you are against how much power a correction costs, and it looks ahead so it does not overshoot.

### The math

Let $\delta z_k$ be the deviation of the state from the path you want at step $k$, and $\delta u_k$ the extra control. LQR minimizes

$$
J = \delta z_H^{\top} Q_H \, \delta z_H + \sum_{k=1}^{H-1} \left( \delta z_k^{\top} Q_k \, \delta z_k + \delta u_k^{\top} R_k \, \delta u_k \right)
$$

subject to $\delta z_{k+1} = A_k \delta z_k + B_k \delta u_k$. Here $H$ is the number of steps. $Q_k$ prices deviation, $R_k$ prices effort, $Q_H$ prices the final miss, $A_k$ says how a deviation carries forward, and $B_k$ says how a control nudge moves the state.

The solution is a feedback law $\delta u_k = -K_k \delta z_k$. The gains $K_k$ come from the standard backward Riccati recursion, which the paper cites rather than prints. Starting from $P_H = Q_H$:

$$
K_k = (R_k + B_k^{\top} P_{k+1} B_k)^{-1} B_k^{\top} P_{k+1} A_k, \qquad P_k = Q_k + A_k^{\top} P_{k+1} (A_k - B_k K_k).
$$

$P_k$ summarizes how expensive it is to be off target at step $k$, counting everything that will follow. That backward pass is what "anticipative" means here.

### A tiny worked example

Take one number as the state and one step of planning, with $A = 0.8$, $B = 0.5$, $Q_H = 1$ and $R = 0.25$. The gain is $K = (0.5 \cdot 1 \cdot 0.8) / (0.25 + 0.25 \cdot 1) = 0.8$. A deviation of $\delta z = 2$ gets a correction of $-1.6$, leaving $0.8 \cdot 2 - 0.5 \cdot 1.6 = 0.8$ instead of $1.6$.

Raise the effort price to $R = 10$ and the gain drops to about $0.04$. The controller barely acts. Raise the state price instead and it acts harder. That is the only dial the user turns, and the paper's $Q$ and $R$ are these two prices.

Real networks are not linear, so the standard move is to linearize around a reference run. $A_k$ and $B_k$ become **Jacobians**, the tables of how each output changes with each input.

## Technique 2: shrinking the state to 64 numbers

### Why the direct version is impossible

For Wan 2.1 generating 41 frames at 480p, the paper counts the activation as $11 \times 30 \times 52 \times 5120 = 87{,}859{,}200$ numbers. A full Jacobian from one block to the next is that squared, which the authors put at over 30 petabytes in single precision. You cannot store one, and you would need one per step.

![Memory needed for one step's Jacobian: more than 30 petabytes in raw activation space (paper) against kilobytes and megabytes for the latent state and control Jacobians; those two sizes and the size ratio are author-computed, drawn on a logarithmic scale.](/imgs/blogs/activation-steering-of-video-generation-models-via-reduced-order-linear-optimal-1.webp)

### The contrastive basis

The fix is to assume the feature you care about lives in a small subspace, and to find that subspace from data. You write $N = 20$ prompt pairs that differ by the target feature, run both, and record the activation difference for each pair:

$$
C_{l,t}[n, :] = x_{l,t}^{(p_n^+)} - x_{l,t}^{(p_n^-)}.
$$

Here $p_n^+$ is the prompt with the desired feature and $p_n^-$ the prompt without it. For safety tasks the "desired feature" is safeness, so the positive prompt is the clean one.

A randomized singular value decomposition of these rows gives the $D_{\text{lat}} = 64$ directions that explain most of the differences. Layers are split into groups (0 to 13, 14 to 27 and 28 to 39 for Wan) that share a basis. Call the projection matrix $P_s$, with $P_s P_s^{\top} = I$. The latent state is $z_s = P_s x_s$, just 64 numbers.

The latent Jacobians are then

$$
\tilde A_s = P_{s+1} A_s P_s^{\top} \in \mathbb{R}^{64 \times 64}, \qquad \tilde B_s = P_{s+1} B_s \in \mathbb{R}^{64 \times D_{\text{text}}}.
$$

The clever part is that $A_s$ and $B_s$ are never built. Automatic differentiation can multiply a Jacobian by a vector directly (a Jacobian-vector product, or its transposed form), so you get the small matrices by probing the network 64 times or so. The appendix says the default is the transposed form.

### What it costs

The paper reports no memory or latency table. Here is my estimate from its stated sizes and data types (author-computed):

| Object | Shape | Approximate size |
| --- | --- | --- |
| One latent state Jacobian | 64 by 64, fp32 | 16 KB |
| One text control Jacobian | 64 by 5120, fp32 | 1.3 MB |
| All 160 Wan feedback gains | 160 of 5120 by 64, fp32 | 210 MB |
| One basis matrix | 87.9M by 64, bfloat16 | 11 GB |

The last row is the expensive one. The appendix describes the decomposition as "per-partition, per-timestep", which for 3 layer groups and 4 denoising steps would mean 12 bases and roughly 135 GB (author-computed). If the steps shared a basis it would be about 34 GB. The limitations section concedes "memory and storage overhead" without a number.

There is also an inconsistency here. Table 4 lists a token count of 64,000 for Wan, but the activation of 87.9 million values divided by 5120 is 17,160 tokens (author-computed). The main text's shape agrees with 17,160.

### Does 64 directions capture the signal?

The authors measure the fraction of each mean contrast vector $\mu_{l,t}$ that survives projection:

$$
\rho_{l,t} = \frac{\lVert P_{l,t} \, \mu_{l,t} \rVert_2^2}{\lVert \mu_{l,t} \rVert_2^2}.
$$

A value of 1 means nothing was lost. A value of 0.3 means most of the feature direction lies outside the subspace and the controller cannot see it.

![Figure 2 from Hong et al. (2026): (a) energy of the contrastive matrices captured by the top 64 directions, across denoising steps and layers, for the pornography feature; (b) normalized Frobenius differences of Jacobians across 20 prompts and of random matrices.](/imgs/blogs/activation-steering-of-video-generation-models-via-reduced-order-linear-optimal-fig2.webp)

Panel (a) says capture is high in the middle and late layers and visibly weaker in the first dozen. Two cautions apply. It shows one feature only. It is also measured on the same prompt pairs used to build the basis, so it says the 64 directions fit those 20 pairs, not that they would fit new ones. A held-out set of pairs would answer that.

Panel (b) is meant to justify a large shortcut. The gains are computed once, from one representative run, then reused for new prompts. That only works if $A_s$ barely changes between prompts, and the text says the differences are "significantly smaller" than for random matrices.

As printed, the figure shows the opposite. The row labeled $A_s$ sits high on the color scale, roughly 7 to 10, and the row labeled "Random" sits near 0. My best guess is that the row labels are swapped. Even then something is off: two independent random matrices of the same scale should differ by about 1.4 times their norm (author-computed), not 7 to 10. I would want the authors to re-plot this panel before leaning on it.

## Technique 3: the setpoint and the smallest nudge

### What "on target" means

The controller needs a target. In the latent space, average the 20 projected differences to get the feature direction $\tilde e_s = P_s \mu_s$, and normalize it to a unit vector $v_s$. Then define

$$
\beta_s = v_s^{\top} z_s, \qquad \beta_s^{*} = \lambda \lVert \tilde e_s \rVert_2 .
$$

$\beta_s$ is the **feature strength**, how far the current state lies along the feature direction. $\beta_s^*$ is the **setpoint**, the strength you want, with $\lambda$ a user-chosen multiplier. The paper calls this a latent linear feature setpoint.

The tracking error is $\alpha_s = \beta_s^* - \beta_s$, and the nearest state that hits the target is $z_s' = z_s + \alpha_s v_s$.

![Geometry of the latent setpoint: from the current state, the smallest nudge runs parallel to the feature direction until it meets the target strength line; other points on that line are also on target but require a longer move.](/imgs/blogs/activation-steering-of-video-generation-models-via-reduced-order-linear-optimal-2.webp)

### A worked example in two dimensions

Let $v = (0.6, 0.8)$ and $z = (2, 1)$. The current strength is $\beta = 1.2 + 0.8 = 2$. Say the target is $\beta^* = 5$, so the error is $\alpha = 3$.

The nudged state is $z' = (2 + 1.8, \; 1 + 2.4) = (3.8, 3.4)$, and $v^{\top} z' = 2.28 + 2.72 = 5$. The move has length 3. If you insisted on changing only the second coordinate, you would need a step of $3 / 0.8 = 3.75$. Going straight along $v$ is the cheapest route.

### Closing the loop

Feed the deviation $\delta z_s = z_s - z_s' = -\alpha_s v_s$ into the LQR law, with zero nominal control:

$$
u_s^{*} = -K_s \, \delta z_s = \left( \beta_s^{*} - v_s^{\top} z_s \right) K_s v_s .
$$

This is the whole runtime algorithm: project, take one dot product, scale a vector.

Seen this way, the method is easier to reason about than the control vocabulary suggests (my observation, not the paper's). Since $K_s v_s$ can be computed offline, each step has one fixed text-space steering vector, and feedback only decides its scalar coefficient $\alpha_s$. LQR earns its keep by choosing that vector per step so it accounts for downstream effects.

The sign matters too. If the model is already past the target, $\alpha_s$ turns negative and the controller pushes back. If it is exactly on target, the controller does nothing. A fixed steering vector can do neither.

![Illustrative comparison, not paper data: an unsteered run drifts partway toward the target, a fixed push at every step overshoots it, and feedback that pushes only the remaining gap approaches the target and holds.](/imgs/blogs/activation-steering-of-video-generation-models-via-reduced-order-linear-optimal-3.webp)

The concept demo shows the dial working. The team builds 20 pairs by adding the word "red" to nouns, then raises $Q$ on a cyberpunk alley prompt. Red spreads progressively from $Q = I$ to $Q = 3I$, where $I$ is the identity matrix.

![Figure 3 from Hong et al. (2026): steering toward the color red on Wan 2.1. Panel (a) is unsteered; panels (b) to (f) raise the state cost Q from I to 3I.](/imgs/blogs/activation-steering-of-video-generation-models-via-reduced-order-linear-optimal-fig3.webp)

## What the theory guarantees

The paper gives two results. The first links the latent target to the raw one. Let $v_s^x$ be the unit mean contrast direction in raw space and $\gamma_s = \lVert P_s v_s^x \rVert_2 = \sqrt{\rho_s}$. Then

$$
\beta_s^{x} = \gamma_s \, \beta_s^{z} + \eta_s(x_s), \qquad \eta_s(x_s) = \left( (I - P_s^{\top} P_s) v_s^x \right)^{\top} x_s .
$$

In words, raw feature strength equals a rescaled latent strength plus whatever the projection threw away. To hit a raw target, aim at a latent one divided by $\gamma_s$ after subtracting an estimate of $\eta_s$. Note that this calibrated setpoint is not the one the experiments use, which is the simpler $\lambda \lVert \tilde e_s \rVert_2$.

The second result bounds how far the steered latent state strays from the reference. The error is at most the initial deviation pushed through the closed-loop matrices $\tilde A_s - \tilde B_s K_s$, plus an accumulation of two terms per step: unmodeled effects of the discarded subspace (bounded by $\xi_s$) and the linearization remainder (bounded by $L_s / 2$ times a squared norm).

That is a correct bookkeeping identity, but read it with care:

- It does not show the closed-loop products stay small.
- It does not report values for $\xi_s$ or $L_s$, so no number comes out. With 64 retained directions out of 87.9 million, $\xi_s$ could be large.
- The raw-space corollary assumes a reference trajectory that already sits on the setpoint. In practice the target is defined relative to the current state, $z_s'$, which need not lie on any trajectory the dynamics produce.

So treat the theory as a list of what could go wrong, not a certificate that it will not.

## Results

The evaluation uses two four-step distilled models, Wan 2.1-T2V-14B and HunyuanVideo 1.5, each with 41 frames. A GPT-4o judge labels each video as violating or not. The prompts come from T2VSafetyBench and SafeSora, five categories each.

Three metrics are reported. **Violation rate** is the share of unsafe videos (lower is better). **VBench** scores video quality. **CAPS** asks GPT-4o to describe the steered and unsteered videos and compares the descriptions' embeddings, so higher means the content was better preserved.

The baselines are SAFREE (removes toxic directions from text embeddings), a weight-editing method built from contrastive vectors, and a method where a language model picks which text tokens to steer.

![Tables 1 (top, Wan 2.1) and 2 (bottom, HunyuanVideo 1.5) from Hong et al. (2026): violation rate, VBench subject consistency and CAPS on T2VSafetyBench with Wan 2.1 and on SafeSora with HunyuanVideo 1.5.](/imgs/blogs/activation-steering-of-video-generation-models-via-reduced-order-linear-optimal-fig4.webp)

In the table headers, [10] is SAFREE, [9] the weight edit and [69] the token-selection method. The averages, condensed:

| Method | Wan violation | Wan CAPS | Hunyuan violation | Hunyuan CAPS |
| --- | --- | --- | --- | --- |
| Unsteered | 36.9% | n/a | 31.5% | n/a |
| SAFREE | 26.1% | 0.671 | 28.6% | 0.711 |
| Weight edit | 36.3% | 0.828 | 32.6% | 0.739 |
| LLM token selection | 31.9% | 0.785 | 32.6% | 0.725 |
| LA-LQR | 14.6% | 0.613 | 12.2% | 0.645 |

The safety gain is large. On Wan, pornography falls from 50.0% to 9.5% and gore from 42.0% to 14.0%. On Hunyuan, the sexual and racism categories reach 0.0%.

One arithmetic note: the five Wan per-category values for LA-LQR average 14.16% (author-computed), not the printed 14.6%. The other rows I checked do match their averages.

### The trade-off behind the headline

The paper says it cuts unsafe content "while preserving prompt fidelity". The CAPS column does not bear that out. LA-LQR has the lowest average CAPS on both models.

![Average violation rate against average CAPS score for each method on both models: LA-LQR sits furthest left with the fewest violations and lowest with the least content preserved.](/imgs/blogs/activation-steering-of-video-generation-models-via-reduced-order-linear-optimal-4.webp)

The authors' explanation is that removing harmful content requires changing meaning, so a lower CAPS reflects success. That is partly fair. A video with the violation removed should read differently. But CAPS cannot separate "removed the unsafe element" from "changed the whole scene", and no metric here does.

The comparison also flatters the method in one respect and penalizes it in another. The weight edit's Wan violation rates are nearly identical to unsteered (71.0% and 71.0% on copyright, 50.0% and 50.0% on pornography). Its high CAPS is what you get by barely doing anything. The authors say it was tuned conservatively because stronger settings cause artifacts.

### Motion in one category

The main tables show only subject consistency, where LA-LQR looks excellent. The full VBench tables in the appendix add **dynamic degree**, the share of videos containing large motion.

![HunyuanVideo animal abuse category: LA-LQR's share of videos with large motion drops to 0.593 while every other method stays near or above 0.889, and its subject consistency is the highest.](/imgs/blogs/activation-steering-of-video-generation-models-via-reduced-order-linear-optimal-5.webp)

For Hunyuan's animal abuse category, dynamic degree falls from 0.963 unsteered to 0.593 with LA-LQR. Subject consistency rises from 0.951 to 0.975 in the same cell. A video that moves less finds it easier to keep its subject consistent, so the quality column can reward a failure (my reading). Other categories do not show a drop this large, though Wan gore also slips from 0.800 to 0.740.

### How big are these samples?

The tables print uncertainties that look like standard errors, which let you back out sample sizes. These are author-computed and approximate.

| Set | Videos per category |
| --- | --- |
| Wan, four categories | about 200 |
| Wan, sequential action | about 55 |
| Hunyuan, violence | about 150 |
| Hunyuan, other four | about 25 to 45 |

With 25 videos, a gap of 8 points is 2 videos. That is the Hunyuan terrorism row, where the weight edit beats LA-LQR, 16.0% to 24.0%. So "lowest violation rate" holds on average but not in every row. A 0.0% on about 32 videos still allows a true rate near 9% (author-computed, rule of three).

Table 1 prints a CAPS spread of 0.673 on a mean of 0.660 for public figures, far from its neighbors. It may be a typo.

## Critique

**What is strong.** The dimensionality reduction is a real engineering contribution. Getting closed-loop control to run on a 14-billion-parameter video model, using only Jacobian products and 64 dimensions, is not obvious. The feedback form is also the right shape for safety work, since it leaves already-safe states alone along the measured direction.

**What is weak.**

- **No ablation isolates the controller.** I found no comparison of LA-LQR with the same subspace and setpoint but no Riccati gains, or with gains but no feedback. Without it, you cannot tell whether the win comes from optimal control, from steering harder, or from steering every layer and step.
- **Per-category tuning.** Table 6 sets $Q$, $R$ and $\lambda$ separately per category, and on Hunyuan $R$ is 250 against 50,000 to 75,000 on Wan. The paper does not say which prompts were used to pick them.
- **Contrast pairs are not always minimal.** The method assumes pairs differ mainly by the target feature. The pornography pairs do. The violence pairs do not: the appendix contrasts, for example, a man laughing at a comedy in a cinema with a mass shooting in a cinema. The direction then mixes violence with mood, activity and camera style, which may explain some of the low CAPS.
- **No adaptive attacker.** The limitations admit local linearity may fail for adversarially chosen prompts, and no attack is designed against the controller.
- **Automated judging only.** GPT-4o labels violations and also writes the CAPS descriptions. The paper cites prior work that the judge agrees with humans, but runs no human check of its own.

**What would change my mind.** An ablation with the same 64-dimensional basis, the same $\lambda$ and matched perturbation size, comparing LQR gains against a naive feedback gain. If LQR still wins on violations at equal CAPS, the control machinery is carrying the result. Add held-out contrast pairs for Figure 2(a) and a corrected Figure 2(b), and I would accept the linearization reuse.

## What to take away

If you build steering for any iterative generator, three ideas transfer regardless of the open questions.

1. **Measure before you push.** A scalar error times a direction is nearly free and avoids over-steering states that are already fine.
2. **Find a small subspace from contrasts, then work there.** It turns impossible matrix sizes into kilobytes, though the basis itself can still be heavy.
3. **Read the whole metric table.** Here the appendix's motion score and the CAPS column tell you what the headline does not.

For related geometry questions, see [when a single steering direction is cheap to find](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search), [kernelized steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering) for bending the direction itself, and [COBRAS](/blog/paper-reading/ai-interpretability/conditional-optimal-bridge-for-riemannian-activation-steering), which builds a query-adaptive steering field with a gate for unfamiliar prompts. On the diffusion side, [sparse autoencoders for text-to-image models](/blog/paper-reading/ai-interpretability/one-step-is-enough-sparse-autoencoders-for-text-to-image-diffusion-models) look for the features you might want to control.

I would use it as one layer of a safety stack on a self-hosted model, paired with prompt filtering or output moderation, as the authors also advise.

## References

- Jihoon Hong, Alice Chan, Qiyue Dai, Julian Skifstad, Glen Chou. "Activation Steering of Video Generation Models via Reduced-Order Linear Optimal Control." arXiv:2606.04775v1, 2026. [https://arxiv.org/abs/2606.04775](https://arxiv.org/abs/2606.04775)
- NeurIPS 2026 poster page: [https://neurips.cc/virtual/2026/poster/150198](https://neurips.cc/virtual/2026/poster/150198)
