---
title: "Beyond Steering Vector: Flow-based Activation Steering for Inference-Time Intervention"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How FLAS replaces a single steering vector with a learned, text-conditioned velocity field, what its AxBench win over prompting rests on, and where the comparison is weaker than it looks."
tags: ["paper-reading", "activation-steering", "flas", "flow-matching", "axbench", "representation-engineering", "interpretability", "gemma", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Beyond Steering Vector: Flow-based Activation Steering for Inference-Time Intervention"
  authors: "Zehao Jin, Ruixuan Deng, Junran Wang, Xinjie Shen, Chao Zhang"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2605.05892"
---

> [!tldr]
> - **The claim.** Most activation steering adds one fixed vector to the hidden state. FLAS instead learns a velocity field $v_\theta(h, t, c)$ that moves each token's activation over several small steps, guided by a text description $c$ of the target concept.
> - **The headline result.** On AxBench with concepts never seen in training, FLAS scores a harmonic mean of ${1.015}$ on Gemma-2-2B-IT and ${1.113}$ on Gemma-2-9B-IT, against ${0.762}$ and ${1.091}$ for in-context prompting.
> - **The surprise.** The learned path through activation space bends: early steps point in a shared direction, later steps in a concept-specific one.
> - **Where to be careful.** The 9B margin over prompting is ${0.022}$, baseline numbers are copied from other papers with a different held-out concept list, and the method adds roughly ${1.4}$ to ${1.5}$ times per-token latency.

This analysis is based on the arXiv preprint (version 1, May 2026), which is the full text I could read for this NeurIPS 2026 paper. The camera-ready version may differ.

## The problem: steering loses to asking nicely

Activation steering means changing a language model's internal numbers while it generates, without touching its weights. You pick a layer, you edit the hidden state there, and the later layers produce text that reflects the edit. It is cheap, it is reversible, and it gives you a dial.

The embarrassing finding behind this paper comes from AxBench, a benchmark that tests thousands of natural-language concepts such as "phrases indicating time or duration". In that evaluation, plain in-context prompting beats the steering methods that were tested. Turning the steering strength up adds more of the concept but steadily damages instruction following and fluency.

There is a second cost. AxBench-style evaluation picks the best strength for each concept on a development set. In a real deployment nobody wants to tune a dial for every new concept.

### What the earlier methods assume

The authors argue that the gap comes from design assumptions that were never tested. An assumption here is a restriction on the shape of the edit:

- **Fixed direction.** The same vector is added regardless of what the model is currently computing. CAA and DiffMean work this way.
- **Single step.** The edit is applied once, as one jump from the old state to the new one.
- **Position invariance.** Every token in the sequence receives the same displacement.
- **Per-concept training on contrastive pairs.** You need examples with the concept and examples without it, then a separate fit for each concept.

Individual earlier methods relax one or two of these. FLAS tries to drop all four at once.

| Property | Static vector | HyperSteer | Flow-based prior work | FLAS |
| --- | --- | --- | --- | --- |
| Depends on current activation | No | Yes | Yes | Yes |
| Multiple integration steps | No | No | Yes | Yes |
| Varies by token position | No | No | Mostly yes | Yes |
| Handles unseen concepts from text | No | Yes | No | Yes |
| Needs negative examples | Usually | No | Yes | No |

This condenses Table 1 of the paper.

## The core idea: a velocity field instead of a vector

### The problem it solves

A steering vector is like giving someone directions as a single compass bearing and a distance. It works if the terrain is flat. If the region of "good steered states" is curved, or if it depends on where you start, one straight jump lands somewhere odd.

### The intuition

Think of a navigation app that recomputes your heading at every junction. It looks at where you are now, how far into the trip you are, and where you want to go, then gives the next short instruction. The sum of short instructions can follow a winding road.

FLAS does the same with activations. The "where you are" is the hidden state $h$, the "how far into the trip" is a time value $t$, and the "where you want to go" is the concept text $c$.

### The math

Let the model have $L$ layers and hidden width $d$. At a chosen layer $\ell$, the activations form a matrix $h \in \mathbb{R}^{n \times d}$, one row per token over a sequence of length $n$.

FLAS defines a flow, a family of maps $\varphi_t$, driven by a velocity field through an ordinary differential equation:

$$
\frac{d}{dt}\varphi_t(h) = v_\theta\big(\varphi_t(h),\, t,\, c\big), \qquad \varphi_0(h) = h .
$$

Here $v_\theta$ is a neural network with parameters $\theta$, $t$ runs from ${0}$ to a chosen horizon $T$, and $c$ is the concept description. The steered activation is the end of the path:

$$
h' = \varphi_T(h) = h + \int_0^T v_\theta\big(\varphi_t(h),\, t,\, c\big)\, dt .
$$

A computer cannot integrate this exactly, so FLAS uses $N$ steps of forward Euler, the simplest numerical integrator:

$$
h_{k+1} = h_k + \frac{T}{N}\, v_\theta\!\left(h_k,\, \frac{kT}{N},\, c\right), \qquad k = 0, \dots, N-1, \quad h_0 = h .
$$

The final state $h_N$ replaces $h$ at layer $\ell$, and the frozen model continues from there. The default is $N = 3$, so three evaluations of the velocity network per token.

### A toy example with made-up numbers

The numbers here are invented to show the mechanics; they are not from the paper. Work in two dimensions with $h_0 = (1, 0)$, $T = 2$ and $N = 3$, so each step has size $2/3$.

| Step | State before | Velocity read | State after |
| --- | --- | --- | --- |
| ${0}$ | $(1, 0)$ | $(0, 3)$ | $(1, 2)$ |
| ${1}$ | $(1, 2)$ | $(1.5, 1.5)$ | $(2, 3)$ |
| ${2}$ | $(2, 3)$ | $(3, 0)$ | $(4, 3)$ |

A static vector method would take the first velocity and scale it: $(1, 0) + 2 \times (0, 3) = (1, 6)$. The flow reads the field again after moving, turns, and finishes at $(4, 3)$.

![Toy two-dimensional example showing a single straight push against a three-step bent flow path](/imgs/blogs/beyond-steering-vector-flow-based-activation-steering-for-inference-time-1.webp)

The ordinary steering formula is a special case of this. If the velocity ignores both $h$ and $t$, so $v_\theta(h, t, c) = \delta(c)$, the integral is just $h' = h + T\,\delta(c)$, with $T$ playing the role of the strength coefficient $\alpha$.

## Inside the FlowBlock

The velocity network is deliberately small: a single transformer-style block called a FlowBlock, placed beside a frozen base model.

![Figure 1 from Jin et al. (2026): the FLAS architecture, with a frozen base model, a frozen concept encoder and a single trainable FlowBlock](/imgs/blogs/beyond-steering-vector-flow-based-activation-steering-for-inference-time-fig1.webp)

### Encoding the concept

The concept description is encoded by a frozen encoder $\phi$. By default it reuses the base model's token embedding, its first two decoder layers and the final normalization. Nothing new is trained here, so a new concept is just a new string.

### Three phases per step

At step $k$, time enters first. A sinusoidal embedding of $t_k = kT/N$ passes through a small two-layer network and is added to the activation, giving $\tilde h_k$. Then the block does three things in order.

**Cross-attention** asks, for each token, which parts of the concept description matter:

$$
u_k = \mathrm{CrossAttn}\big(Q = \tilde h_k,\; K = \phi(c),\; V = \phi(c)\big).
$$

The queries $Q$ come from the activations; keys $K$ and values $V$ come from the encoded concept, computed once and cached for all steps and all generated tokens.

**Causal self-attention** then lets each token look at earlier activations in the stream, so neighbouring tokens can coordinate without seeing the future.

**A gated feedforward layer** produces the per-step displacement. Each phase is wrapped in a residual connection with a learnable per-channel gate initialized at ${0.1}$. The time network's output layer starts at zero and the weights are warm-started from the matching Gemma-2 layer, so the block begins close to an identity map.

### Why per token matters

Because the velocity is evaluated at every position with that position's own state, two tokens in the same sentence can be pushed in different directions. A static vector pushes all of them identically.

![Comparison of one identical steering arrow on every token against a different push for each token](/imgs/blogs/beyond-steering-vector-flow-based-activation-steering-for-inference-time-2.webp)

## Training: positive examples and a plain language-modeling loss

Flow matching, the technique that popularized velocity fields, regresses the velocity onto a target direction between two distributions. FLAS does not. It has no target activations at all. It runs the Euler steps, injects $h_N$ at layer ${20}$, and asks the frozen model to predict the concept-flavoured response:

$$
L_{\mathrm{LM}} = -\sum_{(x, y, c) \in D} \sum_i \log p\big(y_i \mid y_{\lt i},\, x;\, h_N\big).
$$

Here $x$ is the prompt, $c$ the concept text, $y$ a response that exhibits the concept, and $D$ the training set. Gradients flow back through the frozen layers above ${20}$ into the FlowBlock. Labels on prompt and padding positions are masked, so only response tokens count.

There are no negative examples and no contrastive pairs. The method is closer to training an adapter with a flow-shaped forward pass than to flow matching.

### Random horizons, so strength stays a dial

If training always used $T = 1$, the field would only be reliable near that horizon. So each training step samples $T$ uniformly from $[T_{\min}, T_{\max}] = [0.5, 2.0]$. At inference you can change $T$ to change the strength, a trick the authors liken to classifier-free guidance in diffusion models.

### The diversity penalty

Early in training, the loss gives only a weak signal for telling concepts apart, and the field can collapse into one generic direction. The fix penalizes cosine similarity between the final-step velocities of different concepts in a minibatch:

$$
L_{\mathrm{div}} = \frac{1}{\lvert \{(i, j) : c_i \ne c_j\} \rvert} \sum_{i, j :\, c_i \ne c_j} \cos\big(\bar v_i, \bar v_j\big), \qquad \bar v_i = \frac{1}{P} \sum_{p=1}^{P} v_i^{(p)} .
$$

The quantity $\bar v_i$ averages the final-step velocity over the $P$ token positions of sample $i$. The total loss is $L_{\mathrm{LM}} + \lambda L_{\mathrm{div}}$ with $\lambda = 0.1$. In words, two different concepts should not be implemented by the same arrow.

## The evaluation

The setup follows AxBench. Training uses Concept16k, and the authors hold out 500 concepts before training. They evaluate on 100 of those, each with 10 AlpacaEval prompts, generating up to 256 tokens at temperature ${1.0}$.

GPT-4o-mini scores each output on three axes from ${0}$ to ${2}$: concept incorporation $C$, instruction following $I$ and fluency $F$. The headline metric is the harmonic mean:

$$
\mathrm{HMean} = \frac{3}{1/C + 1/I + 1/F}.
$$

The harmonic mean is unforgiving. Any axis at zero zeroes the whole sample, so a perfectly fluent answer that ignores the concept scores nothing. An output with $C = 2$, $I = 2$, $F = 1$ scores ${1.5}$, and one with $C = 1$, $I = 2$, $F = 1$ scores ${1.2}$.

All FLAS numbers use a fixed $T = 2$ for every concept.

### Headline results

| Method | 2B held-in | 2B held-out | 9B held-in | 9B held-out |
| --- | --- | --- | --- | --- |
| Prompting | 0.731 | 0.762 | 1.075 | 1.091 |
| HyperSteer | 0.742 | 0.608 | 1.091 | 0.934 |
| ReFT-r1 | 0.509 | none | 0.630 | none |
| LoReFT | 0.722 | none | 0.777 | none |
| DiffMean | 0.178 | none | 0.322 | none |
| SAE | 0.151 | none | 0.191 | none |
| FLAS | 1.025 | 1.015 | 1.185 | 1.113 |

"None" marks methods that cannot handle unfit concepts. Held-in means a trained concept with a new prompt.

![Bar chart of held-out harmonic mean for prompting, HyperSteer and FLAS on both Gemma-2 model sizes](/imgs/blogs/beyond-steering-vector-flow-based-activation-steering-for-inference-time-3.webp)

On the 2B model the gain is large: ${+0.253}$ over prompting and ${+0.407}$ over HyperSteer on unseen concepts. On 9B it is ${+0.022}$ over prompting and ${+0.179}$ over HyperSteer. The tiny gap between held-in and held-out for FLAS on 2B (${1.025}$ against ${1.015}$) suggests the field is reading the concept text and not memorizing concept identities.

The size comparison is striking. The FlowBlock has 97.6M trainable parameters on 2B and 255M on 9B. HyperSteer's hypernetwork has about 2.62B and 9.17B. By my arithmetic that is roughly 27 times and 36 times smaller, consistent with the paper's "less than 1/26".

### Scaling the number of concepts

The authors retrain on 9, 500, 1.9k, 5.5k and 16k concepts with identical hyperparameters. Held-out HMean rises at every step, crosses the prompting baseline somewhere between 1.9k and 5.5k concepts, and shows no saturation at 16k.

### Turning up the strength

Steering usually trades concept against quality. Figure 4 of the paper sweeps the strength on 9B and shows ReFT-r1, DiffMean and activation transport (AcT) collapsing as strength rises, while FLAS keeps instruction following and fluency high and gains concept score.

![Figure 4 from Jin et al. (2026): score decomposition against steering strength for FLAS and three baselines on Gemma-2-9B-IT](/imgs/blogs/beyond-steering-vector-flow-based-activation-steering-for-inference-time-fig4.webp)

Read the horizontal axis with care. For FLAS it is flow time, for the baselines it is a multiplier. These are different units, so "strength 4" does not mean the same thing across curves. What the figure supports is that FLAS has a wide, safe operating range, and the baselines have narrow ones. HyperSteer, the strongest competitor, is not on this plot.

## Ablations: what is actually load-bearing

All ablations use 2B, held-out concepts and $T = 2$, with 95% bootstrap intervals over concept means and paired t-tests against the base.

| Configuration | HMean | Paired t |
| --- | --- | --- |
| Base (1 block, 3 steps) | 1.015 | reference |
| 2 FlowBlocks | 1.009 | -0.34 |
| 3 FlowBlocks | 0.996 | -1.06 |
| No self-attention | 0.969 | -2.19 |
| No feedforward (MLP) | 0.955 | -3.05 |
| No cross-attention | 0.109 | -37.82 |
| Xavier initialization | 0.968 | -2.49 |
| No diversity loss | 0.932 | -4.41 |
| Steer at layer 10 | 1.044 | +1.22 |
| Steer at layer 15 | 0.946 | -2.93 |
| 1 Euler step | 0.837 | -9.56 |
| 2 Euler steps | 0.970 | -2.59 |
| 10 Euler steps | 1.020 | +0.26 |

![Horizontal bar chart of ablation results, with one-step and no-cross-attention variants highlighted against the prompting reference line](/imgs/blogs/beyond-steering-vector-flow-based-activation-steering-for-inference-time-4.webp)

Three readings follow.

**Cross-attention is the conditioning path.** Removing it drops the score to ${0.109}$. That is expected and is more of a sanity check than a finding: without it the network cannot see which concept you asked for.

**Multi-step matters, but most of the win is not from it.** One step scores ${0.837}$, which already beats prompting at ${0.762}$ and HyperSteer at ${0.608}$. By my subtraction, going from one step to three adds ${0.178}$, while the one-step model is already ${0.229}$ above HyperSteer. A one-step FLAS is a state-dependent, per-token, text-conditioned edit, and that combination carries much of the result.

**Layer choice is forgiving.** Layer 10 does at least as well as layer 20, and layer 15 dips. The non-monotonic pattern is unexplained.

The diversity loss matters more at high strength. Without it, the paper reports that the concept score plateaus near ${1.05}$ around $T = 1.5$ and fluency falls to about ${0.2}$ at $T = 4$, against ${0.85}$ with it. The full model reaches a concept score of ${1.33}$ at $T = 4$, twice the largest training horizon.

## What the learned flow looks like

The second half of the paper treats the trained field as a probe: look at how it moves activations and you learn something about what effective steering requires.

### Trajectories bend

Using the ten-step model, the authors record the state after every sub-step, average over 40 generated tokens, subtract the start and project with PCA.

![Figure 6 from Jin et al. (2026): PCA projections of steering trajectories for several concepts, bending from a shared direction into separate regions](/imgs/blogs/beyond-steering-vector-flow-based-activation-steering-for-inference-time-fig6.webp)

Every path leaves the origin in a shared direction, bends, and then enters a concept-specific region. Raising $T$ pushes further along the concept-specific part. A plausible reading is that the first part of the move is generic ("stop being in default mode") and the second part is specific. That reading is mine.

### Early and late steps disagree

A projection can mislead, so the authors also compare step velocities in the full space. For $T = 2$ and $T = 3$, late steps agree with each other (cosine above ${0.7}$) while early steps are far from the later ones (cosine below ${0.25}$).

![Figure 7 from Jin et al. (2026): cosine similarity between the ten Euler velocities and their mean magnitude at three flow times](/imgs/blogs/beyond-steering-vector-flow-based-activation-steering-for-inference-time-fig7.webp)

The lower panels also show step magnitudes shrinking along the path: large early moves, smaller later ones. At $T = 1$ the matrix looks far more uniform, so the curvature shows up mainly when the flow runs longer.

### Tokens are pushed differently

On the three-step model at $T = 2$, the authors compute each token's total displacement $h_N - h_0$ and compare all pairs. The mean pairwise cosine is ${0.294}$ with standard deviation ${0.133}$. A position-invariant method would give ${1.0}$.

![Figure 8 from Jin et al. (2026): heatmap and histogram of pairwise cosine similarity between per-token steering displacements](/imgs/blogs/beyond-steering-vector-flow-based-activation-steering-for-inference-time-fig8.webp)

Neighbouring tokens are more similar, and pairs within the prompt or within the generation are more similar than pairs across that boundary.

### What these analyses can and cannot show

These are descriptions of **one learned solution**. They show that a successful field curves and varies by token. They do not show that a successful field *must*.

The paper's own ablations offer a partial test. Restricting to one step costs ${0.178}$, which supports the value of multiple steps. There is no matching ablation that forces the same displacement on all tokens, so the need for position variation is inferred from the geometry alone. The claim that previous hypotheses about activation geometry "might be incomplete" is hedged, and the hedge is warranted.

## Cost

Static vectors are nearly free at inference. FLAS is not, because the FlowBlock runs three times per generated token.

| Model and method | Prefill (ms) | Generation (ms) | Trainable steerer |
| --- | --- | --- | --- |
| 2B base | 35.0 | 34.1 | none |
| 2B HyperSteer | 124.1 | 34.8 | 2.62B |
| 2B FLAS | 55.1 | 51.8 | 97.6M |
| 9B base | 57.0 | 57.2 | none |
| 9B HyperSteer | 182.3 | 57.9 | 9.17B |
| 9B FLAS | 93.6 | 79.5 | 255M |

The per-token slowdown is ${1.52}$ times on 2B and ${1.39}$ times on 9B. HyperSteer pays once at prefill and nothing afterwards, so for long generations HyperSteer is faster despite being much larger. The authors expect optimizations to bring FLAS overhead down to about 25 to 30% on 2B, which is a projection and not a measurement.

## Critique

### What is strong

- **A clean generalization.** The static vector is literally the special case of a constant field, so the method is easy to reason about.
- **One fixed strength.** Reporting every number at $T = 2$ is a harder protocol than picking the best strength per concept.
- **Real held-out test.** The 500 concepts are removed before training, and the concept-id files ship with the code.
- **Useful statistics.** Bootstrap intervals, paired tests and a full 500-concept check (mean ${1.003}$, against ${1.015}$ on the 100-concept split) are more than this literature usually offers.

### What is weaker than it looks

**The baselines were not rerun on the same concepts.** Appendix E says AxBench does not release its held-out concept list, so the authors sampled their own. It also says baseline numbers are taken directly from AxBench and HyperSteer under their own protocols. So the held-out comparison is between different concept samples. On 2B the gap is large enough to survive this. On 9B, a margin of ${0.022}$ does not. The reported standard error for a 100-concept run on 2B is ${0.024}$; none is given for 9B, but if it is similar, the 9B margin over prompting is within noise.

That matters for the headline phrase "first learned method to consistently outperform prompting". I would read it as: clearly on 2B, roughly tied on 9B.

**The Qwen3 transfer result borrows the wrong baseline.** On Qwen3-4B-Instruct, FLAS reaches ${0.960}$. The paper compares this to prompting at ${0.762}$, but that is the prompting score of Gemma-2-2B-IT. A different base model with no prompting baseline of its own cannot show that steering beats prompting there. It shows that training works on another architecture.

**A small statistical inconsistency.** The text says non-significant ablation differences have absolute size below ${0.01}$. In Table 3, the three-block model differs by ${0.019}$ and the four-step model by ${0.034}$, both non-significant. The conclusion that they are within sampling noise is fine; the stated bound is not.

**How $T = 2$ was chosen is not stated.** It sits at the top of the training range. Figure 5 plots held-out scores against $T$, so if the value was picked from such curves, the "no tuning" claim would be softer. I found no statement either way.

**The judge rewards invented facts.** The case studies are revealing. To satisfy "numerical references", a FLAS answer about stars states that 181,000 artificial lights illuminate the sky and mentions ${1200}$ dollars of damage, attributing figures to NOAA. Another invents a rating framework for Nietzsche. These score well on concept and instruction following. AxBench does not check truth, so a method can score higher by confabulating concept-shaped content. That is a limit of the benchmark, and it is worth remembering before deploying any of this.

**What is missing.** I would want an ablation that forces one shared displacement across tokens, a LoRA or prefix adapter conditioned on the same concept text with the same parameter budget, and all baselines rerun on the identical 100 concepts with error bars.

### What would change my mind

If prompting and HyperSteer, rerun on the released concept ids with the same judge, land within one standard error of FLAS on 9B, I would treat the large-model claim as unsupported. If a same-sized conditional adapter with no flow and no steps matched ${1.015}$ on 2B, I would read the result as "a small trained network conditioned on text works well", with the flow geometry as a by-product.

## What I would take into practice

Use a static vector when you have one stable behavior, contrast pairs and a tight latency budget. Consider something like FLAS when behaviors arrive as text after training, and budget one training run per base model.

Related reading on this site: [conditional optimal bridges for Riemannian activation steering](/blog/paper-reading/ai-interpretability/conditional-optimal-bridge-for-riemannian-activation-steering) for another transport view of steering, [kernelized activation steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering) for nonlinear single-step edits, and [geometric decomposition of prompt steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering) for what prompting itself does inside the model.

## References

- Jin, Z., Deng, R., Wang, J., Shen, X., Zhang, C. [Beyond Steering Vector: Flow-based Activation Steering for Inference-Time Intervention](https://arxiv.org/abs/2605.05892). arXiv 2605.05892, 2026. NeurIPS 2026 [poster page](https://neurips.cc/virtual/2026/poster/155564).
- Code: [github.com/flas-ai/FLAS](https://github.com/flas-ai/FLAS), as linked in the paper.
- [Conditional optimal bridge for Riemannian activation steering](/blog/paper-reading/ai-interpretability/conditional-optimal-bridge-for-riemannian-activation-steering)
- [Kernelized activation steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering)
