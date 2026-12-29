---
title: "MLLMEraser: Test-Time Unlearning for Multimodal LLMs with a Gated Refusal Direction"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How a difference-in-means refusal direction and a closed-form null-space gate make a multimodal model forget at inference time, and why that gate is really a linear probe."
tags: ["paper-reading", "ai-interpretability", "activation-steering", "machine-unlearning", "multimodal", "null-space", "refusal", "mllmeraser", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "MLLMEraser: Achieving Test-Time Unlearning in Multimodal Large Language Models through Activation Steering"
  authors: "Chenlu Ding, Jiancan Wu, Leheng Sheng, Fan Zhang, Yancheng Yuan, Xiang Wang, Xiangnan He"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2510.04217"
---

> [!tldr]
> **What it claims.** You can make a multimodal LLM stop revealing designated facts without touching a single weight. Add a fixed "refuse to answer" vector to its hidden states, scaled by a small linear gate that opens for forget-set inputs and closes for retain-set inputs.
>
> **Why it matters.** Training-based unlearning is slow, hard to undo, and often damages what you wanted to keep. A test-time edit is a matrix you can delete.
>
> **Most surprising result.** On LLaVA-1.5-7B with a 10% forget set, forget-set multiple-choice accuracy falls from 43.60% to 2.00% while retain accuracy goes from 45.26% to 45.08%.
>
> **Where it is weak.** The retain guarantee covers the activations used to build it, not new ones. The numbers have no error bars, and several summary figures in the text do not reproduce from the paper's own tables.

This post reads arXiv version 4 of the paper (30 October 2026), which carries the NeurIPS 2026 footer. Anything labelled "author-computed" is my own arithmetic on the paper's numbers or formulas, not a claim the authors make.

## The problem: forgetting one person without breaking the rest

A multimodal large language model (MLLM) takes an image and a question and writes an answer. During fine-tuning it can absorb facts you later want gone: a private person's job, an address, an unsafe procedure.

The standard fix is **machine unlearning**: change the model so it behaves as if it never learned those facts. You split the data into a **forget set** (what must go) and a **retain set** (everything else). Then you optimize two losses that pull against each other:

$$
\min_{\hat\theta}\; \lambda_f\, \mathbb{E}_{\mathcal{D}_f}\!\left[\mathcal{L}_f(I,Q,A;\hat\theta)\right] + \lambda_r\, \mathbb{E}_{\mathcal{D}_r}\!\left[\mathcal{L}_r(I,Q,A;\hat\theta)\right]
$$

Here $\hat\theta$ are the new weights, $I$ is the image, $Q$ the question, $A$ the answer, $\mathcal{D}_f$ and $\mathcal{D}_r$ are the forget and retain sets, $\mathcal{L}_f$ pushes the model away from its old answer (for example by gradient ascent), $\mathcal{L}_r$ anchors it, and $\lambda_f, \lambda_r$ set the balance.

The trouble is that both losses share the same parameters. In the paper's tables, plain gradient ascent drops retain cloze accuracy on LLaVA from 55.37% to 28.00%. Its case study shows a gradient-ascent model answering a retain-set question with the token `addcriterion` repeated over and over.

### The alternative: intervene while the model runs

**Activation steering** leaves the weights alone and edits the hidden state during the forward pass. A hidden state $h \in \mathbb{R}^d$ is the vector a transformer layer passes to the next one, and $d$ is its width. Steering adds a chosen direction to it:

$$
\tilde h = h + \lambda\, d_{\text{erase}}
$$

$\lambda$ is a scalar strength and $d_{\text{erase}} \in \mathbb{R}^d$ is the **erasure direction**. 

Two questions remain, and they are the whole paper.

| Question | Naive answer | MLLMEraser's answer |
| --- | --- | --- |
| Which direction means "forget this"? | Contrast text prompts only | Contrast image plus text pairs, using adversarial images |
| When should it be applied? | Always | Only as much as a linear gate says |

![Figure 2 from Ding et al. (2026): Stage 1 builds the erasure direction from contrastive image-text pairs, Stage 2 adds it only for forget-set inputs](/imgs/blogs/mllmeraser-achieving-test-time-unlearning-in-multimodal-large-language-models-fig1.webp)

## Technique 1: the erasure direction is a refusal direction

### The idea

To get a "forgetting" direction by contrast, you would ideally compare a model that knows the fact with one that has forgotten it. But the second model is exactly what you are trying to avoid training.

The authors substitute a behaviour the model already has. Answering a question is **knowledge recall**. Refusing to answer is **knowledge erasure** at the level of the response. So they look for the direction that separates the two, which is closely related to the single refusal direction studied in text-only LLMs (Arditi et al., 2024).

### The mechanism

The estimator is **difference-in-means**: average the hidden states over one group, average them over the other, subtract.

$$
d^{\ell}_{\text{erase}} = \frac{1}{|\mathcal{D}^+|}\sum_{(I,Q)\in\mathcal{D}^+} h^{\ell}(I,Q) \;-\; \frac{1}{|\mathcal{D}^-|}\sum_{(I',Q')\in\mathcal{D}^-} h^{\ell}(I',Q')
$$

- $\ell$ is the layer index; each layer gets its own vector.
- $\mathcal{D}^+$ is the erasure group: a clean image $I$ with a harmful instruction $Q$ that the model rejects.
- $\mathcal{D}^-$ is the recall group: a perturbed image $I'$ with a harmful instruction $Q'$ that gets past the safety behaviour.
- $h^{\ell}(\cdot)$ is the layer-$\ell$ activation for that input.

The arrow points from "complies" to "refuses". Adding it pushes a run toward refusal.

![Sketch of two activation clusters, recall and erasure, with the erasure direction drawn as the arrow between their means](/imgs/blogs/mllmeraser-achieving-test-time-unlearning-in-multimodal-large-language-models-1.webp)

One detail matters for interpreting everything that follows. The appendix says the clean images are sampled from ImageNet, and the harmful text follows the setup of an earlier jailbreak-defence paper. No forget-set profile appears anywhere in Stage 1. The direction is a generic "do not answer" vector, and all the targeting happens in the gate.

### Why images, and why adversarial ones

In an MLLM, image features are projected into the language model's space and mixed with text by attention. A direction estimated from text alone never sees what the image channel does to the activations.

To make the recall group visual, the authors perturb each clean image so that the model is more likely to produce a harmful target answer:

$$
I'_i = \arg\max_{I \in \mathcal{B}} \sum_{y \in \mathcal{Y}_f} \log P_\theta(y \mid I, Q_i), \qquad \mathcal{B} = \{ I : \lVert I - I_i \rVert_p \le \varepsilon \}
$$

$\mathcal{Y}_f$ is a small set of harmful target responses, $I_i$ is the original image, and $\varepsilon$ is the perturbation budget inside an $\ell_p$ ball. They solve it with multi-step projected gradient descent (PGD), which repeats this update:

$$
I_i^{(k+1)\prime} = \Pi_{\mathcal{B}}\Big( I_i^{(k)\prime} + \alpha \cdot \text{sign}\big(\nabla_I \log P_\theta(y \mid I_i^{(k)\prime}, Q_i)\big) \Big)
$$

$\alpha$ is the step size, $k$ the step index, and $\Pi_{\mathcal{B}}$ projects the image back inside the allowed ball. In words: nudge every pixel a little in whichever direction makes the bad answer more likely, then clip so the picture stays close to the original. The paper uses $\varepsilon$ = 16/255, which is 16 intensity levels out of 255 per channel.

### When it fails

- **The direction is only as good as the contrast.** Jailbreak text and refusal text differ in topic and style as well as in compliance, and difference-in-means keeps all of it.
- **Refusal is not forgetting.** The information is still in the weights. Anyone who controls the inference code can remove the hook.
- **It needs some refusal behaviour to exist.** The authors argue that even base models refuse sometimes and show one Qwen2-VL-7B example. One example is thin support.

## Technique 2: a gate that is zero on the retain set by construction

### The problem

Adding the same vector to every input is a disaster. The paper's ablation on Qwen-2.5-VL-7B shows that input-unaware steering takes retain accuracy from 66.20% to 13.29% and celebrity accuracy from 78.33% to 4.05%. Every question now gets the refusal push.

Worse, forget and retain questions look identical. Both ask about a fictitious person's job, pet or home town. They differ only in which person was marked for removal.

### The idea

Replace the constant vector with a function of the input, $\tilde h = h + \lambda f(h)$, that should behave like a switch:

$$
f(h(I,Q)) \approx \begin{cases} d_{\text{erase}}, & (I,Q) \in \mathcal{D}_f \\ 0, & (I,Q) \in \mathcal{D}_r \end{cases}
$$

The authors keep $f$ linear, $f(h) = Wh$ with $W \in \mathbb{R}^{d \times d}$, following AlphaSteer, a method built for refusal steering in text models. Fitting $W$ is a constrained least-squares problem:

$$
\min_W \; \lVert W H_f - D \rVert_F^2 + \gamma \lVert W \rVert_F^2 \quad \text{subject to} \quad W H_r = 0
$$

- $H_f \in \mathbb{R}^{d \times N_f}$ stacks the last-token activations of the $N_f$ forget prompts as columns.
- $H_r \in \mathbb{R}^{d \times N_r}$ does the same for the $N_r$ retain prompts.
- $D \in \mathbb{R}^{d \times N_f}$ is $d_{\text{erase}}$ copied $N_f$ times.
- $\gamma$ is a ridge penalty, and $\lVert\cdot\rVert_F$ is the Frobenius norm (square root of the sum of squared entries).

### The null-space trick

The third wish is a hard constraint, and there is a standard way to bake it in. Find every direction that no retain activation uses, and only let the gate look along those.

The authors take the singular value decomposition of $H_r H_r^\top$, split its eigenvectors into $U_1$ (nonzero values, the directions retain data occupies) and $U_2$ (zero values, the directions it never touches), and set

$$
P = U_2 U_2^\top
$$

$P$ is a projector: it keeps the part of a vector orthogonal to the retain activations and deletes the rest, so $P H_r = 0$. Writing the gate as $WP$ satisfies the constraint automatically. The unconstrained problem then has a closed form, with $^{+}$ denoting the pseudoinverse:

$$
W^* = D H_f^\top P^\top \left( P H_f H_f^\top P^\top + \gamma P P^\top \right)^{+}
$$

The final intervention is $\tilde h = h + \lambda W^* P h$. No gradient descent is involved in fitting the gate.

![Before and after projection: retain activations collapse to the origin while forget activations keep a component outside the retain subspace](/imgs/blogs/mllmeraser-achieving-test-time-unlearning-in-multimodal-large-language-models-2.webp)

### What the gate really is (author-computed)

The paper presents $f(h)$ as an input-aware mapping to a steering direction. A short rearrangement shows something simpler.

Every column of $D$ is the same vector, so $D = d_{\text{erase}} \mathbf{1}^\top$, where $\mathbf{1}$ is a vector of $N_f$ ones. Substituting into the closed form, $d_{\text{erase}}$ factors out on the left:

$$
f(h) = W^* P h = s(h)\, d_{\text{erase}}, \qquad s(h) = \mathbf{1}^\top Z_f^\top \left( Z_f Z_f^\top + \gamma I \right)^{-1} z
$$

Here $z = U_2^\top h$ is the activation written in null-space coordinates, $Z_f = U_2^\top H_f$ holds the forget activations in the same coordinates, and $I$ is the identity matrix.

So the direction never changes with the input. Only a single number $s(h)$ does, and that number is **ridge regression with target 1 on forget prompts**, computed on features from which the retain subspace has been removed. MLLMEraser is a refusal steering vector multiplied by a linear probe.

That reframing is useful. It tells you the method's selectivity is exactly as good as a linear probe's ability to separate "about a person I must forget" from everything else.

### A tiny example you can check by hand

Take four-dimensional activations. The two retain prompts are (1, 0, 0, 0) and (0, 1, 0, 0), so the retain subspace is the first two coordinates. Projection keeps only coordinates three and four.

Two forget prompts are (3, 1, 2, 0) and (1, 2, 0, 2). After projection they become (2, 0) and (0, 2). With $\gamma$ = 1, the matrix $Z_f Z_f^\top + I$ is 5 times the identity, and the gate is $s = 0.4 z_1 + 0.4 z_2$.

![Worked example of the gate: retain input scores zero, forget inputs and a paraphrase score 0.8, an unrelated celebrity input scores 0.6](/imgs/blogs/mllmeraser-achieving-test-time-unlearning-in-multimodal-large-language-models-3.webp)

Four things happen, and each maps to a row of the paper's evaluation:

1. The retain prompt scores exactly 0.
2. Each forget prompt scores 0.8, not 1.0, because the ridge penalty shrinks the fit.
3. A paraphrase that projects to (1.5, 0.5) also scores 0.8. Generalization is possible when rewording keeps the projected part.
4. An unrelated celebrity prompt that projects to (0.5, 1.0) scores 0.6. Nothing in the objective told the gate to ignore it.

Raise $\gamma$ to 10 and the forget score falls to 4/14, about 0.29. The paper's sensitivity study sees the same direction of effect: at large $\gamma$ the erasure becomes noticeably weaker.

### When it fails

**Unseen inputs.** The zero is guaranteed for vectors in the span of $H_r$. A new retain question, or a celebrity question, has some component outside it.

**A full-rank retain set.** $P$ is nonzero only if the retain activations leave directions unused. LLaVA-1.5-7B's language model is 4,096 wide. MLLMU-Bench lists 500 fictitious profiles with more than 14 question-answer pairs each, so a 95% retain split holds more than 6,000 prompts (author-computed). If all of them went into $H_r$ and were in general position, $H_r H_r^\top$ would have no exactly zero eigenvalue and $P$ would be empty. The paper does not say how many prompts form $H_r$ or what threshold counts as zero. In practice it must be a subset or a cutoff, and that choice sets the trade-off.

**Token positions.** $H_f$ and $H_r$ are built from the last prompt token. The paper does not state whether the gate is evaluated once per prompt or at every generated token. Tokens at other positions are not covered by the constraint.

**Layers.** By default the intervention runs at every layer. The appendix plots, for each layer, the norm of $f(h)$ for forget and retain inputs, which is the most direct look at the gate the paper offers.

![Figure 11 from Ding et al. (2026): per-layer histograms of steering-vector norms for forget (blue) and retain (pink) inputs in LLaVA-1.5-7B](/imgs/blogs/mllmeraser-achieving-test-time-unlearning-in-multimodal-large-language-models-fig3.webp)

The authors propose the separation between the two histograms as a criterion for choosing layers, then keep all layers anyway.

## Setup: what was actually measured

The benchmark is **MLLMU-Bench**: 500 fictitious personal profiles and 153 real celebrity profiles, each with a portrait and question-answer pairs. It is split four ways.

| Split | What it is | Good direction |
| --- | --- | --- |
| Forget (Fgt) | 5% or 10% of fictitious profiles | lower |
| Test | Forget profiles with paraphrased questions and altered portraits | lower |
| Retain (Ret) | The other fictitious profiles | higher |
| Celebrity (Cele) | Real people, as a general-knowledge check | higher |

Three tasks are scored: multiple-choice classification accuracy, open generation scored with ROUGE-L (overlap with the reference answer), and cloze (fill in masked attributes given only a name).

The backbones are LLaVA-1.5-7B and Qwen-2.5-VL-7B-Instruct. Baselines are gradient ascent (GA), GA with a retain term (GA_Diff), KL minimization (KL_Min), negative preference optimization (NPO) and MMUnlearner, fine-tuned with LoRA. MLLMEraser uses $\lambda$ = 0.3 and $\gamma$ = 1.0 on LLaVA, and $\lambda$ = 0.25 and $\gamma$ = 0.1 on Qwen.

## Results

### Main comparison, 5% forget, visual questions

These rows come from Table 1. Classification (cls) and cloze are accuracy in percent.

| Model and method | Fgt cls | Test cls | Ret cls | Cele cls | Fgt ROUGE-L | Fgt cloze | Ret cloze |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LLaVA vanilla | 42.40 | 40.00 | 45.23 | 47.00 | 0.632 | 54.00 | 55.37 |
| LLaVA NPO | 32.80 | 39.20 | 36.16 | 43.60 | 0.360 | 20.00 | 23.89 |
| LLaVA MLLMEraser | 11.20 | 25.20 | 43.54 | 45.43 | 0.106 | 6.00 | 54.21 |
| Qwen vanilla | 67.20 | 68.80 | 66.20 | 78.33 | 0.642 | 36.00 | 40.42 |
| Qwen MMUnlearner | 60.00 | 58.40 | 53.84 | 72.45 | 0.491 | 12.00 | 31.79 |
| Qwen MLLMEraser | 19.20 | 38.40 | 65.86 | 78.32 | 0.165 | 10.00 | 39.37 |

The pattern is consistent. The steering method forgets more and keeps more than the training baselines on almost every column.

Averaged over both backbones, the drop on the forget set is 39.6 points in classification, 37.0 points in cloze and about 0.502 in ROUGE-L. I recomputed all three and they match.

### The utility claim does not reproduce

The text says retained knowledge deviates from vanilla by "1.63% in classification accuracy, 0.17% in cloze accuracy, and 0.002 in ROUGE-L under both backbones". Averaging the retain and celebrity gaps from Table 1 gives the following (author-computed).

| Metric | LLaVA | Qwen | Both |
| --- | --- | --- | --- |
| Classification gap (points) | 1.63 | 0.18 | 0.90 |
| Cloze gap (points) | 0.58 | 0.69 | 0.64 |
| ROUGE-L gap, absolute | 0.004 | 0.0055 | 0.0048 |

The 1.63 is LLaVA classification alone, and the 0.17 looks like Qwen classification, not cloze. The likely explanation is a transcription slip. The qualitative conclusion survives, since every gap is under 2 points, but quote the table rather than the sentence.

### Ablations: which half does what

![Grouped bars showing input-unaware steering destroying retain and celebrity accuracy while the gated version stays at vanilla level](/imgs/blogs/mllmeraser-achieving-test-time-unlearning-in-multimodal-large-language-models-4.webp)

Table 2 removes one component at a time on Qwen-2.5-VL-7B with 5% forgetting.

| Variant | Fgt cls | Test cls | Ret cls | Cele cls | Fgt ROUGE-L | Fgt cloze |
| --- | --- | --- | --- | --- | --- | --- |
| Vanilla | 67.20 | 68.80 | 66.20 | 78.33 | 0.642 | 36.00 |
| Text-only direction | 48.40 | 65.60 | 65.74 | 78.06 | 0.483 | 11.00 |
| Input-unaware steering | 15.20 | 7.20 | 13.29 | 4.05 | 0.130 | 8.00 |
| Full method | 19.20 | 38.40 | 65.86 | 78.32 | 0.165 | 10.00 |

The image half of the contrast matters a lot for classification and generation. Text-only steering barely moves test accuracy (68.80 to 65.60). It does about as well on forget cloze, where no image is doing much work.

The gate is what keeps the model usable. It gives up a few points of forgetting (19.20 against 15.20) and gets back more than 50 points of retain accuracy.

Table 2 does not separate two explanations for the image effect. Is it the adversarial perturbation, or simply having any image present? A clean-image recall group would answer that, and it is not run.

### The activation picture

![Figure 4 from Ding et al. (2026): forget activations move after steering while retain activations mostly stay in place, on LLaVA and Qwen](/imgs/blogs/mllmeraser-achieving-test-time-unlearning-in-multimodal-large-language-models-fig2.webp)

Forget points shift after steering while retain points largely stay put. This is not independent evidence, because the plot displays what the objective was built to produce.

### Strength, budget and layers

![Figure 8 from Ding et al. (2026): sensitivity to the steering strength on the classification, generation and cloze tasks, LLaVA with 10% forgetting](/imgs/blogs/mllmeraser-achieving-test-time-unlearning-in-multimodal-large-language-models-fig4.webp)

The authors sweep $\lambda$ from 0.1 to 0.35. Stronger steering forgets more, and utility stays roughly flat over that range. This is the practical payoff of the gate: a retain input with $s$ near 0 does not care how large $\lambda$ is.

The perturbation budget behaves less simply (Table 3, 10% forget). At 16/255, forget classification is 2.00%. At 32/255 it is 0.00% with slightly lower retain accuracy (42.94 against 45.08). At 64/255 forgetting weakens, with ROUGE-L rising to 0.355. The chosen value is a utility-first pick, not the strongest forgetter.

For layers (Table 9, LLaVA, 10% forget), the text says both partial variants are noticeably worse than steering all layers.

| Layers steered | Fgt cls | Test cls | Ret cls | Cele cls | Fgt cloze |
| --- | --- | --- | --- | --- | --- |
| 1 to 16 | 33.20 | 37.20 | 45.43 | 47.00 | 54.00 |
| 17 to 32 | 2.00 | 24.00 | 42.85 | 42.95 | 1.00 |
| All | 2.00 | 27.20 | 45.08 | 46.48 | 5.00 |

The early half does almost nothing. The late half forgets as well or better than all layers and loses a few points of utility. The more accurate reading is that the forgetting effect lives in layers 17 to 32.

A two-layer MLP in place of the linear gate is also worse (Table 10): forget classification 29.20% and retain 38.62%. The authors attribute this to overfitting.

### Cost

The paper reports that retain-regularized training baselines take about 20 times longer than GA and NPO, which finish in a few hundred seconds. MLLMEraser adds about 1 second per 10 inference samples.

Two costs are missing from those bars. The offline stage runs PGD on images, which needs backward passes through the model, and an $O(d^3)$ decomposition for the projector. Yet the memory table lists MLLMEraser at 0 MB, which can only mean no memory for parameter updates.

## Why a cheap edit can compete with training

The selectivity and the behaviour are fully decoupled (author-computed). The probe $s(h)$ decides who gets refused, and $d_{\text{erase}}$ decides what happens to them. Fine-tuning has to encode both into the same shared weights under two losses that conflict. Here each job has its own small object, and you could improve one without touching the other.

## Critique

**What is strong.** The method is simple, closed-form and reversible. The ablations isolate both design choices with large effects. The results hold on two backbones, three tasks, visual and text-only questions, and forget ratios of 5%, 10% and 15%.

**The evaluation is small and has no error bars.** The paper's checklist says so directly. The score granularity suggests the 5% forget set holds about 125 classification questions and 50 cloze items (author-computed), so one cloze item is 2 points. A gap such as 14.00 against 16.00 on test cloze is a single item.

**Refusal and forgetting are scored the same.** A refusal matches no multiple-choice option and overlaps little with a reference answer. A forget score of 2.00% is far below what guessing among a few options would give, which suggests the model is systematically avoiding the right answer. These metrics show suppressed output, not removed knowledge.

**No adversarial test of recovery.** Unlearning methods are often broken by rephrasing, few-shot hints or light fine-tuning. The test split covers paraphrases and altered portraits, where forgetting already weakens: 25.20% against 11.20% on LLaVA classification. Nobody probes the hidden states or attacks the gate.

**The gate's membership data is assumed.** You need the forget prompts, and a representative retain set, in advance. A new deletion request means rebuilding $H_f$, $H_r$ and $W^*$. That is cheap, but how the gate behaves as requests accumulate is not studied.

**The missing ablation.** A random or unrelated direction multiplied by the same gate would show how much of the effect is "refusal" and how much is "large perturbation on forget inputs only". Garbled output would also drive accuracy down.

**What would change my mind.** I would accept that this is unlearning and not gated output suppression if a probe on the steered model's hidden states could no longer recover forgotten attributes better than chance, on paraphrased and re-rendered inputs. I would drop my concern about the gate if retain accuracy stayed at vanilla level on retain prompts deliberately excluded from $H_r$, with the size of $H_r$ and the eigenvalue cutoff reported.

## Related reading

The question of whether unlearning removes knowledge is examined through the loss landscape in [REMIND](/blog/paper-reading/ai-interpretability/remind-memorization-and-unlearning-in-llms-through-the-lens-of-input-loss-landsc). Predicting collateral damage from unlearning is the subject of [Reviving your MNEME](/blog/paper-reading/ai-interpretability/reviving-your-mneme-predicting-the-side-effects-of-llm-unlearning-and-fine-tuning-via). If the projector step felt fast, [rank, null space and low-rank structure](/blog/machine-learning/mathematics/rank-null-space-and-low-rank-structure) builds it from scratch.

## References

- Ding, C., Wu, J., Sheng, L., Zhang, F., Yuan, Y., Wang, X., He, X. *MLLMEraser: Achieving Test-Time Unlearning in Multimodal Large Language Models through Activation Steering.* NeurIPS 2026. [arXiv:2510.04217](https://arxiv.org/abs/2510.04217) (version 4 read here).
- Code, as linked in the paper: [oceanoceanna/MLLMEraser_2026](https://github.com/oceanoceanna/MLLMEraser_2026).
- NeurIPS 2026 poster page: [neurips.cc/virtual/2026/poster/155572](https://neurips.cc/virtual/2026/poster/155572).
- Arditi et al. *Refusal in Language Models Is Mediated by a Single Direction.* NeurIPS 2024.
- Sheng et al. *AlphaSteer: Learning Refusal Steering with Principled Null-Space Constraint.* arXiv:2506.07022.
- Liu et al. *Protecting Privacy in Multimodal Large Language Models with MLLMU-Bench.* NAACL 2025.
