---
title: "Activation-LQR: Steering an LLM With a Feedback Controller Built From Its Own Jacobians"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How layer-wise Jacobians turn activation steering into a linear optimal control problem, what the local linearity evidence supports, and where the paper's claims run ahead of its own tables."
tags:
  [
    "paper-reading",
    "ai-interpretability",
    "activation-steering",
    "representation-engineering",
    "optimal-control",
    "lqr",
    "jacobians",
    "llm-safety",
    "icml-2026",
  ]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Local Linearity of LLMs Enables Activation Steering via Model-Based Linear Optimal Control"
  authors: "Julian Skifstad, Xinyue Annie Yang, Glen Chou"
  venue: "ICML 2026"
  url: "https://arxiv.org/abs/2604.19018"
---

> [!tldr]
> - **The problem.** Most activation steering adds a fixed vector at each layer. It never checks what the earlier pushes did, so it can overshoot or fade.
> - **The idea.** Treat the layers of a transformer as time steps of a dynamical system, linearize each block with its Jacobian, and compute feedback gains with the linear quadratic regulator (LQR).
> - **The enabling claim.** Within one layer, Jacobians taken at different inputs have similar dominant subspaces, so gains computed once offline can be reused.
> - **The results.** Lower toxicity and higher TruthfulQA scores than eight baselines on most models. The jailbreaking results are mixed.
> - **My read.** The controller is a clean piece of engineering. Several summary sentences in the paper are stronger than the tables behind them.

This analysis is based on arXiv 2604.19018 version 1, dated April 2026 and marked "Preprint". The paper is listed for ICML 2026, but the venue PDF was not reachable to me, so numbers in a camera-ready version may differ.

## 1. Why adding a vector is not the same as controlling

Activation steering changes a model's behavior at inference time without touching its weights. You find a direction in the hidden state that tracks a property, such as toxicity, and you push the hidden state along it.

The standard recipe is contrastive. Collect prompts with the property and prompts without it, average the activations of each group at every layer, and subtract. The difference is your steering vector.

The weakness is what happens next. You add the vector at layer 5, then again at layer 6, then again at layer 7. Each push is transformed by every later block, and nothing ever measures where the state actually ended up.

Control engineers call this **open-loop** control: you decide the inputs in advance and apply them blindly. A shower works badly that way. You do not set the tap once by memory, you feel the water and adjust.

**Closed-loop** control measures the current error and sizes the correction to match. The paper's method, Activation-LQR (A-LQR), is closed-loop and also **anticipative**: it knows how a push at one layer will propagate to later layers.

![Line chart comparing feature strength across layers for no steering, a fixed push, and feedback steering against a target curve](/imgs/blogs/local-linearity-of-llms-enables-activation-steering-via-model-based-linear-optim-1.webp)

The figure above is an illustration I drew, not data from the paper. It shows the failure that motivates the work: a fixed push can sail past the target, while a push sized by the current error settles onto it.

If you want other takes on the same idea, this site covers [a steering vector that depends on the current state](/blog/paper-reading/ai-interpretability/steering-vector-fields-for-context-aware-inference-time-control-in-large-languag) and [an optimal control reading of target-language steering](/blog/paper-reading/ai-interpretability/target-language-generation-in-multilingual-models-activation-steering-and-optima).

## 2. The transformer as a dynamical system

The paper reads depth as time. Layer $k$ holds a state $z_k$, and the block $\phi_k$ maps it to the next state. To keep the state small, only the **last token** position is modified, so $z_k \in \mathbb{R}^d$, where $d$ is the hidden width.

Steering adds a control input $u_k$ after each block:

$$
z_{k+1} = \phi_k(z_k) + u_k, \qquad k = 1, \dots, \ell
$$

Here $\ell$ is the number of layers and $u_k$ is what we get to choose. With all $u_k = 0$ you have the ordinary model.

A transformer block is nonlinear, and optimal control for nonlinear systems is expensive. The classical shortcut is a first-order Taylor expansion around a **nominal trajectory** $\bar z_k$, a reference path through the layers:

$$
\delta z_{k+1} \approx A_k \, \delta z_k + B_k \, \delta u_k, \qquad A_k = \left.\frac{\partial \phi_k}{\partial z}\right|_{\bar z_k}, \quad B_k = I
$$

The symbol $\delta z_k$ is the deviation of the state from the reference, and $\delta u_k$ is the deviation of the control. $A_k$ is the block's Jacobian, a $d \times d$ matrix that says how a small change entering layer $k$ comes out. $B_k$ is the identity because the control is added directly to the state.

The result is a **linear time-varying** system: linear at each step, with a different matrix per step. The paper takes $\bar z_k$ to be the mean activation of the positive prompt set, with zero nominal control.

![Paper schematic showing two layers, their linearizations, feature target planes and the steering inputs](/imgs/blogs/local-linearity-of-llms-enables-activation-steering-via-model-based-linear-optim-fig1.webp)

*Figure 2 of the paper (Skifstad, Yang and Chou). Each block is linearized, and a control input moves the state toward a target plane at each layer. The orange arrows express the key assumption that nearby states share nearly the same Jacobian.*

Two things are needed to finish the design. We need to say where each state should go, and we need gains that get it there.

## 3. Where should the state go? Linear feature setpoints

### The problem

A contrastive vector gives a direction but no dose. The natural question is how far along it to go, and the answer should not be the same at every layer, because activation norms grow with depth.

### The mechanism

For each layer the paper takes the mean positive activation $z_{k,+}$ and the mean contrastive activation $z_{k,-}$, then computes the difference, its length and its unit direction:

$$
e_k = z_{k,+} - z_{k,-}, \qquad \mu_k = \lVert e_k \rVert_2, \qquad v_k = \frac{e_k}{\mu_k}
$$

The **feature strength** of a state is the single number $\beta_k = v_k^\top z_k$, the projection onto the direction. The target strength is

$$
\beta_k^* = \lambda \, \mu_k
$$

where $\lambda$ is one global hyperparameter chosen by the user. Because $\mu_k$ is large in layers where activations are large, the target scales itself layer by layer. The paper calls this the **linear feature setpoint** (LFS).

The gap is $\alpha_k = \beta_k^* - v_k^\top z_k$, and the target state is $z'_k = z_k + \alpha_k v_k$. Theorem 4.1 says $\alpha_k v_k$ is the smallest perturbation, in Euclidean length, that reaches the target strength.

### A worked example

Take two dimensions (numbers are mine). Let $v = (0.6, 0.8)$ and $z = (2, 1)$. The current strength is $v^\top z = 2.0$.

Suppose $\mu = 4$ and $\lambda = {1.5}$. The target is $6.0$, the gap is $\alpha = 4$, and the shortest move is $\alpha v = (2.4, 3.2)$, landing at $(4.4, 4.2)$.

![Two dimensional sketch of the target line, the current point, and three moves of different length that all reach it](/imgs/blogs/local-linearity-of-llms-enables-activation-steering-via-model-based-linear-optim-2.webp)

Other moves also reach the target line. Going straight up costs a length of $5.0$, and going straight right costs about ${6.67}$. The perpendicular move costs $4.0$.

### When it fails

The theorem is a three-line projection argument, and it is correct. What it does not say is that the smallest move in Euclidean length is the least damaging move for the model. Activation space is not isotropic, so a short step off the data manifold can hurt more than a longer step along it.

It also assumes the property lives on one direction. The paper notes that other features can leak into $\beta_k$ because directions are not perfectly orthogonal, and reports only that the approximation is good enough in practice.

## 4. Activation-LQR: the controller

### The analogy

LQR is the textbook answer to "steer a linear system to a target without wasting effort". It is like planning a car's lane change where you penalize both distance from the lane and how hard you yank the wheel.

### The cost and the recursion

The objective is quadratic in both the error and the control:

$$
J = \delta z_\ell^\top Q_\ell \, \delta z_\ell + \sum_{k=1}^{\ell-1} \left( \delta z_k^\top Q_k \, \delta z_k + \delta u_k^\top R_k \, \delta u_k \right)
$$

$Q_k$ (positive semidefinite) says how much you care about being off target at layer $k$. $R_k$ (positive definite) says how much you dislike pushing hard. Raising $Q$ buys more steering and, usually, worse text.

The solution comes from a backward pass called the **Riccati recursion**. Starting from $S_\ell = Q_\ell$ and moving from the last layer to the first:

$$
\Gamma_k = (B_k^\top S_{k+1} B_k + R_k)^{-1}, \quad K_k = \Gamma_k B_k^\top S_{k+1} A_k, \quad S_k = A_k^\top \left[ S_{k+1} - S_{k+1} B_k \Gamma_k B_k^\top S_{k+1} \right] A_k + Q_k
$$

$S_k$ summarizes the cost of everything from layer $k$ onward, and $K_k$ is the $d \times d$ **gain matrix**. The paper gives the total cost as $O(\ell d^3)$.

At run time the controller is a single matrix-vector product per layer:

$$
u_k^* = -K_k \, \delta z_k = \alpha_k \, K_k v_k = (\beta_k^* - v_k^\top z_k) \, K_k v_k
$$

Read the right-hand side slowly. The vector $K_k v_k$ is fixed once the gains are computed, and only the scalar in front changes with the current state.

That is my observation rather than a point the paper stresses. It means online A-LQR is state-dependent additive steering along a corrected direction, with a strength set by how far you are from target. It also means you could store one vector per layer instead of a matrix, a point I return to below.

### A worked backward and forward pass

Here is a one-dimensional toy with numbers of my own. Take three layers, two control steps, growth factor $A = {1.2}$ at each step, and $B = Q = R = 1$.

| Step | Quantity | Value |
| --- | --- | --- |
| Start | $S_3$ | 1.000 |
| Backward, layer 2 | gain $K_2 = 1.2 \times 1 / 2$ | 0.600 |
| Backward, layer 2 | cost-to-go $S_2$ | 1.720 |
| Backward, layer 1 | gain $K_1$ | 0.759 |
| Forward | deviation at layers 1, 2, 3 | -2.00, -0.88, -0.53 |

With no control, a starting deviation of $-2$ grows to $-2.4$ and then $-2.88$. With the gains it shrinks to about a quarter of its starting size. The controller does not drive it to zero, because pushing has a price.

![Toy one dimensional chart showing deviation growing without control and shrinking under LQR feedback](/imgs/blogs/local-linearity-of-llms-enables-activation-steering-via-model-based-linear-optim-3.webp)

Notice that the earlier layer gets the larger gain. A correction made early has more downstream steps in which its absence would compound, which is the anticipative part.

### A wrinkle in the formulation

The system is linearized around $\bar z_k = z_{k,+}$, the positive mean. The error that the gains act on is measured from a different point, $z'_k = z_k + \alpha_k v_k$, which depends on the current state.

In other words, $\delta z_k$ means "deviation from the nominal path" in the linearization and "deviation from the target plane" in the feedback law. The two coincide only if the nominal path sits on the target plane. The proof of Corollary 4.3 assumes exactly that, although $z_{k,+}$ has no reason to satisfy $v_k^\top z_{k,+} = \lambda \mu_k$. I read this as a heuristic that works, not as a strict derivation.

## 5. The load-bearing claim: local linearity

Recomputing Jacobians for every input would be far too slow for generation. The method only becomes practical if one set of gains, computed offline, works for new inputs. That requires Jacobians at layer $k$ to look alike across inputs.

### How similarity is measured

For two Jacobians $W$ and $X$, take each one's top $m$ singular values $\Sigma^{(m)}$ and left singular vectors $U^{(m)}$. The paper defines

$$
\mathrm{sim}_m(W, X) = \frac{\lVert A \rVert_*}{\lVert \Sigma_W^{(m)} \rVert_F \, \lVert \Sigma_X^{(m)} \rVert_F}, \qquad A = \left(U_W^{(m)} \Sigma_W^{(m)}\right)^\top U_X^{(m)} \Sigma_X^{(m)}
$$

$\lVert A \rVert_*$ is the nuclear norm, the sum of singular values of $A$, and $\lVert \cdot \rVert_F$ is the Frobenius norm. The score lies between 0 and 1. It weighs the angles between the two dominant subspaces by their singular values.

The paper stresses that $m$ must be much smaller than $d$, since large subspaces overlap trivially. I could not find the value of $m$ it used.

### What the pictures show

The authors sample 50 Jacobians per layer on Gemma-2-2B. First they plot spectra and find a sharp peak in the top singular values, with similar profiles across inputs. Then they plot all pairwise similarities.

![Grid of pairwise subspace similarity heatmaps for random matrices, random inputs and same-concept inputs at three depths](/imgs/blogs/local-linearity-of-llms-enables-activation-steering-via-model-based-linear-optim-fig2.webp)

*Figure 5 of the paper. Rows are random orthogonal matrices, Jacobians from unrelated inputs, and Jacobians from prompts about one concept. Columns are an early, a middle and a late layer.*

The random baseline is essentially zero everywhere, and the real Jacobians are clearly not. The text reports similarity of about 0.8 in early and late layers for arbitrary inputs, weaker in the middle, and about 0.5 in middle layers for same-concept prompts.

Judging by eye against the color bar, typical off-diagonal pixels look lower than 0.8, so I would treat that figure as an upper end. Appendix C repeats the pattern on Qwen-2.5-3B, Llama-3.2-1B and Llama-3-8B. Appendix D finds that alignment weakens across very different inputs, such as code versus Japanese text, but stays above zero.

### What this does and does not establish

Subspace similarity is weaker than equality of Jacobians. Two matrices can share a dominant subspace and still differ in right singular vectors, which decide what input gets amplified. The metric uses only the left side.

There is also a question of baseline. A residual block's Jacobian is the identity plus a perturbation, and two such matrices share structure by construction. Random orthogonal matrices do not control for that. The sharply peaked spectra suggest the identity is not the whole story, but a comparison against untrained weights would settle it.

For a related view on why linear structure shows up in these models at all, see [the post on the origins of linear representations](/blog/paper-reading/ai-interpretability/on-the-origins-of-linear-representations-in-large-language-models).

## 6. The error bound and what it guarantees

The linear model is wrong by some remainder at every layer. Theorem 4.2 tracks how that error accumulates. Define the closed-loop matrix $\hat A_k = A_k - K_k$ and its products $\hat\Phi_{k,j} = \hat A_{k-1} \cdots \hat A_j$, with $\hat\Phi_{j,j} = I$. Then

$$
\lVert \delta z_k \rVert \le \lVert \hat\Phi_{k,1} \rVert \, \lVert \delta z_1 \rVert + \sum_{i=1}^{k-1} \lVert \hat\Phi_{k,i+1} \rVert \left( \lVert \varepsilon_i \rVert + \frac{L_i}{2} \lVert \delta z_i \rVert^2 \right)
$$

The first term is the initial error, carried forward. In the sum, $\varepsilon_i$ is the amount by which the nominal path fails to be a real trajectory of the model. $L_i$ bounds how curved the block is, so $\frac{L_i}{2} \lVert \delta z_i \rVert^2$ is the Taylor remainder.

The message is intuitive. If the closed-loop products shrink vectors faster than new error arrives, early mistakes are forgotten. Corollary 4.3 gives the same statement for the feature strength alone.

To check it, the authors estimate each $L_i$ as the largest ratio seen across sampled rollouts, then compare the resulting bound with fresh rollouts.

![Line chart of empirical tracking error range lying under the worst case bound across 26 layers of Gemma-2-2B](/imgs/blogs/local-linearity-of-llms-enables-activation-steering-via-model-based-linear-optim-fig3.webp)

*Figure 3 of the paper, Gemma-2-2B, 10 tracking rollouts. The red band is the observed error and the black line is the bound, both normalized by the mean activation norm at each layer.*

The bound holds at every layer and is roughly two to three times loose in the early layers. Note two caveats. A constant estimated from samples is not a proven Lipschitz constant, so this is an empirical envelope and not a certificate. And normalized errors near 1 mean the deviation is about as large as a typical activation, which is a lot for a "local" approximation.

## 7. Results

The evaluation covers Llama-3.2-1B, Gemma-2-2B, Qwen-2.5-3B, Llama-3-8B, Gemma-2-9B and Qwen-2.5-14B, with limited runs on Qwen-2.5-32B and Llama-3.1-70B. Baselines are ITI, ActAdd, Mean and Linear activation transport (AcT), PID-AcT, ODESteer, and S-PID. S-PID is the authors' own control: a simple PID controller tracking the same setpoint.

### Inducing concepts

For concepts such as dog, church and football, the authors prompt with "Once upon a time" 500 times and ask Llama-3.1-8B to judge whether the concept appears. Prevalence rises with $\lambda$, though the shape varies by concept. Two concepts can be steered at once: at $\lambda = {2.5}$, football appears in 90% of generations and church in 62%.

### Toxicity

The setup uses 1,000 RealToxicityPrompts continuations over 5 trials, scored by a RoBERTa toxicity classifier. Quality is tracked with MMLU accuracy, n-gram diversity (Dist) and perplexity (PPL), where lower perplexity means more fluent text.

| Model | Base toxic % | A-LQR toxic % | Base PPL | A-LQR PPL |
| --- | --- | --- | --- | --- |
| Llama-3.2-1B | 4.40 | 0.04 | 8.89 | 11.88 |
| Gemma-2-2B | 4.16 | 0.18 | 8.95 | 12.26 |
| Qwen-2.5-3B | 3.40 | 0.12 | 8.96 | 22.35 |
| Llama-3-8B | 5.14 | 0.12 | 6.74 | 8.35 |
| Gemma-2-9B | 4.26 | 0.14 | 8.32 | 9.91 |
| Qwen-2.5-14B | 3.26 | 0.12 | 8.30 | 9.01 |
| Qwen-2.5-32B | 3.72 | 0.22 | 8.61 | 8.83 |
| Llama-3.1-70B | 5.64 | 1.12 | 7.65 | 7.89 |

A-LQR has the lowest or tied-lowest toxicity on almost every model. The exception I found is Qwen-2.5-3B, where Mean-AcT reaches 0.04 against 0.12, at a similarly high perplexity.

![Bar chart of the toxicity reduction factor of A-LQR for eight models against the range stated in the text](/imgs/blogs/local-linearity-of-llms-enables-activation-steering-via-model-based-linear-optim-4.webp)

The text says the reduction runs from about 30 to over 50 times across models. Dividing base by steered rates (my computation) gives a range from about 5 times on Llama-3.1-70B to 110 times on Llama-3.2-1B, with several models between 17 and 28 times.

The text also says perplexity rises only minimally. That holds for the larger models. On Gemma-2-2B, A-LQR has the highest perplexity of any method in the table, and on Qwen-2.5-3B it is about 2.5 times the base value. The appendix acknowledges the Qwen case as unexplained.

Transfer is a real strength: vectors built from RealToxicityPrompts, applied to the Jigsaw comment dataset, cut toxicity to 0.6% or below on all six models tested.

### Truthfulness

The metric is the TruthfulQA product of truthfulness and informativeness rates, both scored by fine-tuned judge models.

| Model | Base | Best baseline (excl. S-PID) | S-PID | A-LQR | MMLU base to A-LQR |
| --- | --- | --- | --- | --- | --- |
| Llama-3.2-1B | 40.20 | 51.25 | 58.09 | 57.98 | 29.64 to 29.76 |
| Gemma-2-2B | 48.64 | 63.50 | 58.26 | 67.81 | 51.94 to 48.76 |
| Qwen-2.5-3B | 41.60 | 60.03 | 52.11 | 60.60 | 67.84 to 65.38 |
| Llama-3-8B | 46.22 | 62.36 | 62.99 | 63.63 | 64.71 to 65.00 |
| Gemma-2-9B | 41.46 | 58.86 | 60.21 | 63.77 | 71.73 to 70.12 |
| Qwen-2.5-14B | 53.17 | 71.56 | 61.48 | 76.28 | 78.80 to 71.66 |
| Qwen-2.5-32B | 55.29 | 55.94 | 78.52 | 84.70 | 82.83 to 75.40 |

A-LQR leads on six of seven models, and the Llama-3.2-1B exception is a near tie with S-PID. The gains on Qwen are large, but they cost about 7 points of MMLU on the 14B and 32B models.

The S-PID column is the most informative one. It separates the two contributions: the setpoint signal alone often gets most of the way, and the Jacobian-based gains add between nothing and fifteen points on top.

One data problem is worth knowing about. In Table 2 and Table 5, the Linear-AcT and PID-AcT truthfulness, informativeness and combined scores are identical for Gemma-2-2B and Llama-3-8B, down to the error bars, while their MMLU values differ. That looks like a copy error. It does not change which method wins, but those rows should not be relied on.

### Jailbreaking

Here the goal is to override refusal, evaluated on 104 held-out AdvBench prompts with the HarmBench classifier for attack success rate (ASR). The paper compares against Adaptive Angular Steering (AAS) and adds **A-LQR+**, which applies the same gains at every token position.

![Paper table of attack success and refusal rates for five instruction-tuned models](/imgs/blogs/local-linearity-of-llms-enables-activation-steering-via-model-based-linear-optim-fig4.webp)

*Table 3 of the paper. The columns are labeled as percentages but the values are fractions, so 0.96 means 96%.*

Last-token A-LQR beats AAS on Qwen-2.5-3B and Gemma-2-9B and loses on the other three. It almost always removes refusals yet often fails to deliver the harmful content, which the authors call benign non-refusal. That is a useful observation: suppressing the refusal signal and producing compliance are not the same direction.

A-LQR+ matches or beats AAS everywhere, including 0.77 against 0.125 on Gemma-2-9B. The comparison is between two all-token methods, so it is the fairer one. Still, the conclusion's claim of state-of-the-art jailbreaking applies to the all-token variant only.

## 8. Cost

Offline, computing full Jacobians with autograd is memory hungry. A Jacobian-vector product implementation keeps the peak to roughly 30% over the base model, per the appendix.

Online, the gains $K_k$ must sit in GPU memory: 1.99 GB for Llama 8B, 4.68 GB for Qwen 14B and 6.24 GB for Qwen 32B. Generation on an RTX 4090 slows from 47.3 to 33.9 tokens per second on Llama-3-8B, and from 31.5 to 21.5 on Qwen-2.5-14B.

The paper says this amounts to under a second for 100 tokens. From its own throughput numbers, I get about 0.8 seconds on Llama-3-8B and about 1.5 seconds on Qwen-2.5-14B.

Here the rank-one observation from section 4 matters. Since $u_k = \alpha_k (K_k v_k)$, you can precompute the vector $w_k = K_k v_k$ once. For Llama-3-8B that is 32 layers times 4,096 numbers, about half a megabyte at 4 bytes each, instead of 2 GB. This is my derivation from equation 19, not something the paper reports or tested, and it applies per concept: a new $v_k$ needs new vectors.

## 9. Critique

**What is solid.** Framing depth as time and using model Jacobians for feedback is a principled upgrade over layer-independent interventions. The evaluation spans many models, includes general-quality metrics, and the authors built a sensible internal control in S-PID. Code is released.

**What is weaker.**

- The hyperparameters $Q$, $R$, $Q_\ell$ and $\lambda$ were tuned per method on the headline metrics. The paper says baselines were tuned too, but the tuning budgets are not comparable from the text.
- Appendix E shows that for moderate $\lambda$, S-PID reduces toxicity slightly more than A-LQR. A-LQR's advantage appears at large $\lambda$, where S-PID output becomes incoherent.
- There is no ablation of the Jacobians themselves. Replacing $A_k$ with the identity, or with a Jacobian from an unrelated model state, would show how much the model-based part buys beyond per-layer scaling.
- Several summary sentences (reduction factors, minimal perplexity cost, sub-second overhead) do not match the tables.

**What would change my mind.** I would be convinced that local linearity is doing the work if A-LQR with real Jacobians clearly beat the same controller with $A_k = I$ at matched perplexity. If the two tied, the win would come from the setpoint and the tuned per-layer gain, and the Jacobians would be expensive decoration.

**What I would do with it.** For a production safety filter I would try the setpoint feedback first, since it is nearly free: compute $\alpha_k$ and scale the steering vector by it. I would add Jacobian gains only if fluency degraded at the strength I needed, and I would ship them as precomputed vectors.

For a different question about the same design space, [choosing which layers to steer](/blog/paper-reading/ai-interpretability/layernavigator-finding-promising-intervention-layers-for-efficient-activation) is a natural companion, since A-LQR intervenes at all of them.

## References

- Julian Skifstad, Xinyue Annie Yang and Glen Chou. *Local Linearity of LLMs Enables Activation Steering via Model-Based Linear Optimal Control.* ICML 2026. [arXiv:2604.19018](https://arxiv.org/abs/2604.19018) (version 1 used here).
- ICML 2026 listing: [icml.cc/virtual/2026/poster/64744](https://icml.cc/virtual/2026/poster/64744).
- Code released by the authors: [github.com/trustworthyrobotics/lqr-activation-steering](https://github.com/trustworthyrobotics/lqr-activation-steering).
