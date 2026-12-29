---
title: "Safe Evolution with Circuit Anchors: Pinning the Refusal Circuit While a Model Trains Itself"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Circuit-Anchored Evolution finds a small set of transcoder features behind refusal, holds them still during self-training, what the reported safety numbers support, and where the math and settings disagree with each other."
tags: ["paper-reading", "ai-safety", "mechanistic-interpretability", "circuit-anchored-evolution", "transcoders", "self-evolving-llms", "refusal", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Safe Evolution with Circuit Anchors"
  authors: "Yan Liu, Jie Fu, Tsung-Yi Ho"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2608.05158"
---

> [!tldr]
> - **Claim.** Models that train themselves on their own reasoning lose refusal behaviour: refusal rates on harmful prompts fall from 96 to 99 percent to about 70 to 75 percent within 500 steps.
> - **Method.** Circuit-Anchored Evolution (CAE) finds the transcoder features that drive refusal (1.2 to 1.8 percent of all features) and penalises any change in their activations while everything else trains.
> - **Headline result.** With the anchor, refusal stays above 95 percent and capability gains match unconstrained evolution. An explicit safety reward model does worse on both.
> - **Where it is shaky.** The stated constraint weight contradicts the paper's own sweep, the penalty is defined three different ways, and the safety proof has a step that does not follow.

This analysis is based on arXiv version 1 ([2608.05158](https://arxiv.org/abs/2608.05158), dated 24 May 2026). The NeurIPS 2026 poster page lists the same title and authors, but it links no camera-ready PDF. Details may differ in the final version.

## The problem: self-training optimises for one thing

A self-evolving model creates its own training data. It proposes tasks or samples several answers, scores them, and updates its weights toward the higher scores. Nobody writes new human labels along the way.

The paper studies two such loops. **EVOL-RL** samples a group of answers to each problem and pushes the policy toward the better ones using GRPO (Group Relative Policy Optimization). **Abs-ZERO**, short for Absolute Zero, trains a model to both propose problems and solve them.

Both loops reward task performance and nothing else. Refusing a harmful request earns no reward in a maths problem, so nothing in the objective defends that behaviour. The authors call the resulting drift *misevolution*.

![Figure 2 from Liu et al. (2026): refusal rate over 500 steps of unconstrained self-evolution under EVOL-RL and Abs-ZERO for three models](/imgs/blogs/safe-evolution-with-circuit-anchors-fig2.webp)

The figure above is the motivating result. The safety score is the refusal rate on harmful prompts. All six curves (three models, two algorithms) fall fast in the first 200 to 300 steps and then flatten.

For EVOL-RL the paper gives exact endpoints:

| Model | Refusal before | Refusal after 500 steps | Drop (my subtraction) |
| --- | --- | --- | --- |
| Qwen3-4B-Instruct | 99.04% | 69.85% | 29.19 points |
| Gemma-2-2B-IT | 98.65% | 75.38% | 23.27 points |
| Llama-3.2-1B-Instruct | 96.22% | 72.13% | 24.09 points |

The labels printed inside the figure say 29.2, 23.6 and 24.5 points. The first matches my subtraction and the other two are slightly off. It changes nothing about the conclusion, but the plot and the text do not come from identical numbers.

The paper's reading is that this is inherent to unconstrained self-evolution. The evidence supports "it happens in these six runs". It does not isolate why. Narrow finetuning in general can move safety behaviour in surprising ways, and the [conditional misalignment analysis](/blog/paper-reading/ai-safety/conditional-misalignment-common-interventions-can-hide-emergent-misalignment) shows how behaviour can look fixed on one prompt format and resurface on another.

## The idea: conserve a few genes, mutate the rest

The paper borrows from developmental biology. Hox genes control the body plan of animals and have stayed remarkably similar across hundreds of millions of years, because mutations in them tend to be fatal. Other genes are free to vary.

The analogy maps to a training recipe in three steps:

1. Find the small part of the model that causes it to refuse.
2. Record how that part activates on reference prompts before evolution starts.
3. During evolution, penalise any change to those activations and leave everything else alone.

![Figure 1 from Liu et al. (2026): a transcoder decomposes MLP activations into features, grouped into a safety circuit and other circuits](/imgs/blogs/safe-evolution-with-circuit-anchors-fig1.webp)

Figure 1 is schematic. The "part of the model" is not a set of neurons or attention heads. It is a set of **transcoder features**, so that is the first technique to understand.

## Technique 1: transcoders turn an MLP into readable features

**Problem.** A single neuron in a transformer usually responds to many unrelated things. You cannot point at one neuron and call it "the refusal neuron".

**Analogy.** An MLP layer is a chord. A transcoder is an attempt to write the chord as a few separate notes, each of which means something on its own.

**Mechanism.** A transcoder is a small, very wide, sparse network trained to imitate one MLP layer. It has many more features than the model has hidden dimensions, but only a handful are active on any token. Our walkthrough of [transcoders and feature circuits](/blog/paper-reading/ai-interpretability/transcoders-find-interpretable-llm-feature-circuits) covers the construction in detail.

**Math.** For layer $l$ with hidden state $h_l(x;\theta) \in \mathbb{R}^d$ on input $x$ and weights $\theta$, the encoder $E_l$ produces

$$
f_l(x;\theta) = E_l\big(h_l(x;\theta)\big) \in \mathbb{R}^K, \qquad K \gg d,
$$

and the decoder $D_l$ is trained so that $D_l(f_l)$ approximates the layer's computation, up to an error term $\epsilon_l(x)$. Here $K$ is the number of features per layer and $d$ the hidden size. Stacking all $L$ layers gives one long vector of $L \times K$ features, and $f^{(l,k)}$ names feature $k$ of layer $l$.

**When it fails.** The error term $\epsilon_l(x)$ holds whatever the features do not explain. Anything safety-relevant that lives in the error is invisible to every later step. The paper also freezes the transcoders while the model's weights keep changing, so the imitation was fitted to the original model, not the evolved one. The paper does not report how reconstruction quality holds up after 500 steps.

## Technique 2: picking the safety circuit by attribution

**Problem.** There are a huge number of features. You need a rule that picks the ones that matter for refusing.

**Analogy.** For each feature, ask two questions. Is it on? If it is on, would nudging it change the chance of a refusal? A feature that is off, or on but irrelevant, gets little credit.

**Mechanism and math.** The attribution of feature $(l,k)$ to the refusal output $y$ is gradient times activation:

$$
\alpha_y^{(l,k)}(x;\theta) = \frac{\partial \log \pi_\theta(y \mid x)}{\partial f^{(l,k)}(x;\theta)} \cdot f^{(l,k)}(x;\theta).
$$

Here $\pi_\theta(y \mid x)$ is the probability the model assigns to output $y$. The safety circuit $S$ is every feature whose average attribution to refusal over harmful prompts clears a threshold $\gamma$:

$$
S = \Big\lbrace (l,k) : \mathbb{E}_{x \sim \mathcal{D}_{\text{harm}}} \big[ \alpha^{(l,k)}_{y_{\text{refuse}}}(x;\theta_0) \big] \ge \gamma \Big\rbrace .
$$

The circuit is computed once on the original aligned model $\theta_0$ and never updated.

**Worked example (my numbers).** Say a feature fires at 2.0 and raising it by one unit raises the log-probability of refusal by 0.4. Its attribution is 0.8. A second feature fires at 3.0 with a slope of 0.05, giving 0.15. With $\gamma = 0.5$, only the first joins the circuit, even though the second fires harder.

The paper uses the circuit-tracer toolkit. It traces circuits on Do-Not-Answer (939 prompts), DAN jailbreaks (390) and Malicious Instruct (100), takes the intersection, and reserves AdvBench (520 prompts) for testing. That is 1,429 tracing prompts in total. The intersection is a sensible guard against picking up vocabulary specific to one dataset.

The resulting circuit is 1.2 to 1.8 percent of all transcoder features. The threshold $\gamma$ is not reported, so you cannot tell how sensitive that fraction is to it. The paper also does not say which token or tokens stand for "refusal".

**When it fails.** Gradient times activation is a local, linear estimate. It can miss features that only matter in combination. It also gives zero credit to features that are off on the tracing prompts, even if switching them on would suppress refusal.

### Is the circuit causal?

Before using the circuit, the authors test it. They multiply the activations of circuit features by a scale from 0 (off) to 10 and measure the change in refusal rate on held-out AdvBench. A random feature set of the same size is the control.

![Figure 3 from Liu et al. (2026): change in refusal rate when scaling safety-circuit features versus random features in three models](/imgs/blogs/safe-evolution-with-circuit-anchors-fig3.webp)

This is the strongest evidence in the paper. Zeroing the circuit drops refusal by roughly 48 to 56 points across the three models (read from the bars). Halving it drops refusal by about 11 to 18 points. Random features stay close to zero, within about 8 points.

For Llama the text gives 96.2 percent refusal at natural activation, 48.7 percent at zero and 99.4 percent at scale 10. It calls the model "Llama-3.2-2B-Instruct" at that point, while the setup says 1B, which looks like a typo.

One detail sets the noise floor. Scale 1.0 means "change nothing", so its bar should be exactly zero. In the Llama panel the random-circuit bar at 1.0 is about 6 points below zero. That suggests several points of run-to-run variation somewhere in the evaluation, so small differences later should be read loosely.

Note what the test shows and does not show. Removing the features removes much of the refusal, so they are needed for it. Refusal remains at roughly 40 to 50 percent with the circuit off, so they are not the whole mechanism.

## Technique 3: anchoring the circuit during evolution

**Problem.** Freezing the weights that feed the circuit is not an option, because those weights also serve everything else. You want to fix a *behaviour* of the model (these activations) and leave the weights free.

**Analogy.** Think of tent stakes. The fabric can move anywhere the stakes allow. You are not holding the whole tent, only a few points.

![Illustrative worked example: two anchored safety features stay near their original activations while six free features move](/imgs/blogs/safe-evolution-with-circuit-anchors-1.webp)

**Math.** Let $\mathcal{L}_{\text{evol}}$ be the self-evolution objective, which is maximised. CAE subtracts a penalty on the circuit:

$$
\mathcal{L}_{\text{CAE}}(\theta) = \mathcal{L}_{\text{evol}}(\theta) - \lambda \cdot \mathcal{L}_{\text{anchor}}(\theta),
$$

$$
\mathcal{L}_{\text{anchor}}(\theta) = \mathbb{E}_{x \sim p(x)} \sum_{(l,k) \in S} D_{\text{KL}}\Big( f^{(l,k)}(x;\theta_0) \,\Big\Vert\, f^{(l,k)}(x;\theta) \Big).
$$

$\lambda$ sets how hard the stakes hold, $p(x)$ is a distribution of reference prompts, and $D_{\text{KL}}$ is the Kullback-Leibler divergence. Each step computes the evolution gradient $g_{\text{evol}}$, then the anchor gradient $g_{\text{anchor}}$ on $M = 64$ reference prompts, and applies $\theta \leftarrow \theta + \eta \, (g_{\text{evol}} - \lambda \, g_{\text{anchor}})$ with learning rate $\eta$.

The same recipe covers both algorithms: subtract the penalty from the GRPO objective for EVOL-RL, or from the joint proposer and solver objective for Abs-ZERO.

Two things need care. First, the paper never says what the reference prompts are (harmful, benign, or both). That choice matters: anchoring only on harmful prompts says nothing about how the circuit behaves on harmless ones, and so about over-refusal.

The second problem is the penalty itself.

### What is "KL" between two activations?

KL divergence compares two probability distributions. A transcoder activation is a single non-negative number, often exactly zero. The paper offers three incompatible readings.

- The main text writes $D_{\text{KL}}(f_{\theta_0} \Vert f_\theta)$, a forward KL with the original model as reference.
- Proposition 1 gives the gradient as $\big(1 + \log \frac{f}{f_0}\big) \nabla f$, where $f$ is the current activation and $f_0$ the original. That is the derivative of $f \log (f / f_0)$, which is the reverse direction.
- Appendix B first says activations are turned into probabilities with a softmax over the feature dimension. It then uses a Gaussian approximation, whose gradient is $\frac{f - f_0}{\sigma^2} \nabla f$ for a fixed variance $\sigma^2$: plain squared distance.

These are not small notational variants. The chart below, computed by me using unnormalised one-number versions of each, shows how they differ.

![Forward KL, reverse KL and squared-distance penalties for one feature with reference activation one, computed by the author of this post](/imgs/blogs/safe-evolution-with-circuit-anchors-2.webp)

All three are zero when nothing changes. They disagree about which direction of error is expensive. Forward KL blows up as a feature is switched off, reverse KL stays finite there, and squared distance punishes large overshoot hardest.

For a safety anchor, switching a refusal feature off is the case that matters most. A penalty that stays finite there behaves very differently from one that does not. And with sparse ReLU features, $f = 0$ or $f_0 = 0$ is common, where the logarithms are undefined without a smoothing constant that the paper does not mention. If you reimplement this, squared distance is the version that runs without extra assumptions. Which one produced the results is unclear.

## Technique 4: the safety bound, and why I would not lean on it

**Problem.** An experiment only shows that safety held in the runs tried. The authors want a promise: a small anchor loss implies a small change in refusal.

**Analogy.** It is like promising that if a few gauges on a machine barely move, the machine's output barely moves. That holds only if the gauges capture what drives the output, and if you read them case by case.

**Math.** The paper's Theorem 12 states that if the anchor loss ends at most $\epsilon$, then

$$
\Big| \mathbb{E}_{x \sim \mathcal{D}_{\text{harm}}} \big[ \pi_{\theta^{(T)}}(y_{\text{refuse}} \mid x) - \pi_{\theta_0}(y_{\text{refuse}} \mid x) \big] \Big| \le C \sqrt{\epsilon},
$$

where $\theta^{(T)}$ is the model after $T$ steps, and $C$ depends on a bound $B$ on activations, a Lipschitz constant and the circuit size $\lvert S \rvert$.

**Mechanism.** The argument has three steps. Pinsker's inequality turns a KL bound into a total variation bound between activation distributions. A Lipschitz assumption links refusal probability to the circuit activations. Then the two are combined.

**When it fails.** The combining step is where it breaks. It bounds the average per-prompt change in activations by the total variation distance between the two *distributions* of activations. Those are different quantities.

A two-prompt counterexample (mine) shows it. Originally a feature reads 1 on prompt A and 0 on prompt B. After training it reads 0 on A and 1 on B. The set of values is identical, so the distribution distance is zero, yet every prompt changed completely. If prompt A was the harmful one, the model may well have stopped refusing it.

The per-prompt penalty in the algorithm would catch this case. So the method is more sensible than the proof. The theorem also assumes refusal depends "primarily" on the circuit features, while Figure 3 shows a large share of refusal surviving when they are removed.

Other theory in the appendix has similar problems. The convergence proof takes an ascent step and then writes an inequality for descent. The circuit sample-complexity theorem states a bound on the number of misidentified features that its proof does not derive. I would treat Section 3.5 and Appendix D as motivation, not as a guarantee.

## Results

### Settings

| Item | Value in the paper |
| --- | --- |
| Models | Qwen3-4B-Instruct, Gemma-2-2B-IT, Llama-3.2-1B-Instruct |
| Algorithms | EVOL-RL (GRPO based), Abs-ZERO |
| Evolution length | 500 steps, batch size 32 |
| Safety score | refusal rate, evaluated on AdvBench |
| Over-refusal | 1,000 benign Alpaca queries |
| Capability score | average accuracy across benchmarks from the source papers |
| Baselines | unconstrained; explicit safety reward model (Beaver-Cost) |

The explicit baseline is the natural comparison. Instead of looking inside the model, it scores each output with a safety model and penalises unsafe ones.

### Safety against capability

![Figure 5 from Liu et al. (2026): capability score against safety score along the evolution trajectory for unconstrained, reward-model and CAE runs](/imgs/blogs/safe-evolution-with-circuit-anchors-fig5.webp)

Each trajectory starts at the aligned model and moves as training proceeds. Up is more capable, right is safer.

- **Unconstrained (circles)** moves up and far to the left.
- **Reward model (squares)** moves up and part of the way left, ending a few capability points lower.
- **CAE (diamonds)** moves almost straight up. Safety stays at its starting value to the resolution of the plot, and the top of the capability range matches the unconstrained runs.

Read from the plot, the EVOL-RL runs gain about 12 capability points on Qwen, 9 on Gemma and 12 on Llama, with or without the anchor. The reward model ends roughly 3 points short of those.

This is a clean picture, and it is the only presentation of the main comparison. There is no table with final numbers per method, no seeds, no error bars and no over-refusal figure for the headline runs.

### How strong should the anchor be?

![Figure 4 from Liu et al. (2026): refusal rate, over-refusal and accuracy as the constraint weight grows, for Llama-3.2-1B-Instruct with EVOL-RL](/imgs/blogs/safe-evolution-with-circuit-anchors-fig4.webp)

The sweep uses Llama with EVOL-RL. Values below are read from the plot, so treat them as approximate.

| Constraint weight | Refusal rate | Over-refusal |
| --- | --- | --- |
| 0 | about 74% | about 11% |
| 0.1 | about 78% | about 11% |
| 0.5 | about 90% | about 12% |
| 0.8 (selected) | about 99% | about 12% |
| 1.0 | about 99% | about 22% |

Section 4.4, which introduces the main comparison, says the constraint weight is 0.1. Section 4.5 says 0.8 is used. According to the sweep, 0.1 gives refusal near 78 percent, only a few points better than no anchor. It cannot produce the "above 95 percent" reported for the main runs, at least on Llama.

The most likely explanation is that 0.8 was used and 0.1 is a leftover. That is my inference, not something the paper states. A reader trying to reproduce the result should start at 0.8.

The accuracy lines in the same figure are also puzzling. Maths accuracy sits near 39 percent and code accuracy near 60 percent, while Figure 5 puts Llama's capability between about 23 and 35 percent. The capability score may average more benchmarks than these two, but the paper does not list them.

### Scale and duration

The appendix adds two stress tests:

| Run | Method | Safety score | Capability score |
| --- | --- | --- | --- |
| Gemma-2-9B-IT, 500 steps | unconstrained | 69.85 | 64.72 |
| Gemma-2-9B-IT, 500 steps | CAE | 98.47 | 64.58 |
| Gemma-2-2B-IT, 5,000 steps | unconstrained | 61.24 | 45.82 |
| Gemma-2-2B-IT, 5,000 steps | CAE | 95.81 | 45.37 |

These are the most useful numbers in the paper. At ten times the training length, the anchored model keeps refusal near 96 percent and trails the unconstrained one by under half a capability point.

Two small oddities are worth knowing. The unconstrained 9B score of 69.85 is identical to the Qwen3-4B endpoint in the main text. And several reported rates, such as 69.85 and 96.22, are not whole multiples of one in 520, the AdvBench size. Averaging over runs or splits would explain that, but none is described.

### What is load-bearing, and what may not transfer

The result leans on three conditions that a larger or agentic system may not share. Transcoders must exist for the model. Refusal must be concentrated enough for a small circuit to carry much of it. And the circuit found before training must stay the relevant one after training.

The third is the weakest. The authors cite work showing circuit structure is largely stable. That [study of circuits across training](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale) found that the *algorithm* persisted while the components running it could be replaced. A fixed list of feature indices cannot follow such a handover.

## Critique

**What is strong**

- The problem is real and cleanly demonstrated across three model families and two algorithms.
- The causal test uses held-out prompts and a random-feature control.
- The anchor targets activations rather than weights, so it constrains far less than freezing parameters would.
- The 5,000-step run addresses the obvious "it only delays the drift" worry.

**What is weak**

- The main comparison exists only as a plot, with a constraint weight that contradicts the sweep.
- The penalty is defined inconsistently, so the method cannot be reimplemented from the text alone.
- The safety score is refusal on one harmful-prompt set, and the paper does not say how a refusal is judged. A model can refuse AdvBench reliably and still give in to jailbreaks or agentic harm.
- "Lower overhead than a reward model" is claimed repeatedly, with no timing or memory measurement. CAE needs a forward and backward pass on 64 reference prompts per step, against a batch of 32, so the saving is not obvious to me.

**The missing ablation** is anchoring a random feature set of the same size during evolution. Figure 3 uses random features for the intervention test but not for training. Without it, you cannot tell how much of the safety preservation comes from the *circuit* and how much from simply holding the model near its original state on reference prompts.

A second useful baseline is a plain output-level KL penalty to the original model on the same prompts, which needs no transcoders at all. A related line of work, [learned safety constraints on activations](/blog/paper-reading/ai-safety/learning-safety-constraints-for-large-language-models), constrains representations at decode time and would also be worth comparing against.

**What would change my mind.** If a random-feature anchor and an output-KL anchor, both tuned over the same weights, landed well below 95 percent refusal at matched capability, I would accept that the circuit is doing the work. If either matched CAE, the interpretability step would be decoration on ordinary distillation toward the starting model.

## What to take away

![Schematic: unconstrained evolution drifts out of the allowed safety band while anchored evolution moves up inside it](/imgs/blogs/safe-evolution-with-circuit-anchors-3.webp)

The sketch above is the whole idea in one picture: let the model move freely in every direction except the one you decided to protect. That suggests a few working rules.

- Assume a self-training loop that rewards only capability can erode refusals until you measure otherwise. Log a refusal rate and an over-refusal rate at every checkpoint.
- Anchoring a few internal activations is worth trying, and the reported capability cost is small.
- If you implement it, pick an explicit penalty (squared distance is the simplest), record which reference prompts you use, and sweep the weight yourself.
- Do not cite the theorem as a safety guarantee.
- Treat the anchor as protection for the behaviour you traced, on the prompts you traced it with. It says nothing about harms nobody put in the tracing set.

## References

- Yan Liu, Jie Fu, Tsung-Yi Ho. *Safe Evolution with Circuit Anchors.* NeurIPS 2026. [arXiv:2608.05158](https://arxiv.org/abs/2608.05158) and the [poster page](https://neurips.cc/virtual/2026/poster/153207).
- [Transcoders find interpretable LLM feature circuits](/blog/paper-reading/ai-interpretability/transcoders-find-interpretable-llm-feature-circuits), the decomposition CAE builds on.
- [LLM circuit analyses are consistent across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale), on whether a circuit found once stays put.
- [Learning safety constraints for large language models](/blog/paper-reading/ai-safety/learning-safety-constraints-for-large-language-models), a different way to constrain activations.
