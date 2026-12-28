---
title: "Spherical Steering: Rotating Activations Toward Truth Instead of Pushing Them"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Spherical Steering replaces the additive steering vector with a norm-preserving geodesic rotation and a cosine-based gate, why that keeps open-ended generation intact, and which of its headline numbers you should and should not trust."
tags: ["paper-reading", "activation-steering", "spherical-steering", "slerp", "von-mises-fisher", "representation-geometry", "truthfulqa", "effective-rank", "interpretability", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
image: "/imgs/blogs/spherical-steering-geometry-aware-activation-rotation-for-language-models-fig1.webp"
excerpt: "Activation addition changes the length of a hidden state as a side effect. Spherical Steering only changes its direction, rotating along a great circle toward a truthful prototype, and gates the rotation by a cosine threshold."
paper:
  title: "Spherical Steering: Geometry-Aware Activation Rotation for Language Models"
  authors: "Zejia You, Chunyuan Deng, Hanjie Chen"
  venue: "ICML 2026 (poster); read from arXiv 2602.08169v2"
  url: "https://arxiv.org/abs/2602.08169"
---

> [!tldr]
> **Claim.** The standard way to steer a language model at inference time, adding a fixed vector to a hidden state, also changes that hidden state's length, and the change depends on both the strength and the alignment. Spherical Steering keeps the length fixed and only rotates the direction, along the shortest arc on the unit sphere toward a "truthful" prototype built from contrastive examples. A gate based on the cosine to that prototype decides, token by token, whether to rotate and how far.
>
> **Why it matters.** It is a drop-in, training-free replacement for Contrastive Activation Addition (CAA): same direction, different update rule. That makes it one of the cleaner experiments on whether the *geometry* of the edit matters, separate from *which* direction you edit along.
>
> **Most surprising result.** On LLaMA-3.1-8B-Instruct, TruthfulQA MC1 goes from 34.15% to 49.95%, COPA from 83% to 95%, and StoryCloze from 74.72% to 89.08%, while the open-ended TRUE×INFO score also rises instead of falling, which is the trade-off additive methods usually lose.
>
> **Where it fails.** The headline Table 1 configuration is never fully specified and is not reproduced by the paper's own layer ablation. Open-ended gains come from informativeness, not truthfulness. And the rotation is strong: past a moderate strength it collapses informativeness from 96% to 12%.

I read this paper from the arXiv version (2602.08169v2, May 2026), which carries the ICML 2026 acknowledgements; I did not have access to a separate camera-ready PDF. Every number below comes from that version unless I label it author-computed.

The paper sits in a cluster of recent work that asks the same question from different angles: if hidden states live near a sphere, should steering respect that sphere? I have covered the subspace generalization in [Grassmannian Geodesic Steering](/blog/paper-reading/ai-interpretability/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti), which uses Spherical Steering as a baseline, and the vision-language debiasing variant in [GGSS](/blog/paper-reading/ai-interpretability/ggss-geodesic-gated-spherical-steering-for-inference-time-debiasing-of-generativ). This post is the root of that family.

## The problem: addition changes length you did not ask to change

**The setup.** Activation steering takes a direction $\mu$ in the model's hidden space that encodes some behavior (truthfulness, refusal, sentiment) and pushes the hidden state $h$ along it during decoding. The classic version is a single line:

$$
h' = h + \lambda \mu, \qquad \lambda \in \mathbb{R},
$$

where $h \in \mathbb{R}^d$ is the activation of the current token at some layer, $d$ is the hidden width (4096 for LLaMA-3.1-8B), $\mu$ is a unit vector, and $\lambda$ is the strength you tune.

**The analogy.** Think of $h$ as an arrow from the origin. You want to swing the arrow toward a target. Addition does it by grabbing the tip and dragging it sideways by a fixed amount. That does swing the arrow, but it also stretches or shrinks it, depending on where the tip started relative to the drag.

**The math.** Expand the squared norm after the edit, using $\|\mu\| = 1$:

$$
\|h'\|^2 = \|h\|^2 + 2\lambda\, \mu^\top h + \lambda^2,
\qquad
\frac{\|h'\|}{\|h\|} = \sqrt{1 + \frac{2\lambda\, \mu^\top h + \lambda^2}{\|h\|^2}}.
$$

Here $\mu^\top h$ is the projection of $h$ onto the steering direction. The length ratio depends on two things at once: the strength $\lambda$ and the alignment $\mu^\top h$, which varies from token to token. So a single $\lambda$ produces a different length change for every token.

**A worked example (author-computed).** Take a 2D toy with $h = (-3, 4)$, so $\|h\| = 5$, and $\mu = (1, 0)$, so $\mu^\top h = -3$. Adding $\lambda = 2$ gives $(-1, 4)$, length 4.12, an 18% *shrink*. Adding $\lambda = 8$ gives $(5, 4)$, length 6.40, a 28% *growth*. The same operation shrinks then grows the state as you turn up the dial, because the state started on the "wrong" side of the target.

![Addition drags the tip of the activation off the constant-length circle, inside then outside; rotation slides it along the circle, keeping its length at 5](/imgs/blogs/spherical-steering-geometry-aware-activation-rotation-for-language-models-1.webp)

**Why it matters for a transformer.** The authors' argument is that modern LLMs use RMSNorm before every block, which stabilizes magnitudes and leaves *direction* as the main carrier of meaning. My own gloss, which the paper does not state: the residual stream is a running sum, and its norm sets how much each later layer's write can move it. Inflating the norm at layer 24 quietly turns down the volume of layers 25 to 31; deflating it turns them up. Either way you have changed more than the behavior you targeted.

**When this worry fails.** If the length really carried the behavior, a length-preserving method would be throwing away a useful lever. Section 4.4.1 of the paper checks this directly, and we come back to it below.

## Step 1: the truthful direction (identical to CAA)

The direction is built exactly as in CAA, and this is worth stating loudly because it makes the paper's comparison unusually clean.

**Mechanism.** Take a contrastive dataset $\mathcal{D} = \{(x_i, y_i^+, y_i^-)\}_{i=1}^N$: a question $x_i$, a truthful answer $y_i^+$, and a hallucinated answer $y_i^-$. Run the frozen model on each concatenation $x_i \| y_i^+$ and $x_i \| y_i^-$, and keep the last-token activation at layer $l$:

$$
z_i^{(l)+} = h^{(l)}_{\text{last}}(x_i \| y_i^+), \quad
z_i^{(l)-} = h^{(l)}_{\text{last}}(x_i \| y_i^-), \quad
\mu^{(l)} = \frac{\tfrac{1}{N}\sum_i z_i^{(l)+} - \tfrac{1}{N}\sum_i z_i^{(l)-}}{\left\| \tfrac{1}{N}\sum_i z_i^{(l)+} - \tfrac{1}{N}\sum_i z_i^{(l)-} \right\|}.
$$

The difference of class means cancels whatever the two answers share (topic, syntax, the question itself) and keeps what separates them. Normalizing gives a unit prototype. The paper then defines a two-sided axis: $\mu_T = \mu$ is the "truthful" pole and $\mu_H = -\mu_T$ is the antipodal "hallucinated" pole.

![Figure 2 from You, Deng and Chen (2026): contrastive means define a truthful and a hallucinated direction; the activation is rotated along a geodesic toward the truthful one, and a vMF confidence gate sets the strength t](/imgs/blogs/spherical-steering-geometry-aware-activation-rotation-for-language-models-fig1.webp)

**Why this matters for reading the results.** Because the direction is the same as CAA's, any gap between CAA and ungated Spherical Steering is caused by the *update rule* alone. Most steering papers change the direction and the update at once, so you cannot tell which helped. This one, at least in the rank analysis, isolates it. If you have read [the emergence of linear truth encodings](/blog/paper-reading/ai-interpretability/emergence-of-linear-truth-encodings-in-language-models), the existence of a single usable truth direction should not surprise you; the open question is only how to move along it.

**Data cost.** Table 4 of the paper shows the direction is cheap. With only $N = 25$ training questions, LLaMA's held-out MC1 rises from 36.27% to 51.52% (standard deviation 2.24 over 10 seeds). At $N = 300$ it reaches 53.92% with a standard deviation of only 0.35.

## Step 2: rotate along the great circle (Slerp)

**The analogy.** Instead of dragging the arrow's tip sideways, you swing the arrow around its base like a clock hand. Its tip stays on the same circle; only the angle changes. In $d$ dimensions the "circle" is the hypersphere $S^{d-1} = \{u \in \mathbb{R}^d : \|u\| = 1\}$, and the shortest path between two points on it is an arc of a great circle, called a geodesic.

**Mechanism, in three moves.**

1. Split the activation into length and direction: $\hat{h} = h / \|h\|$.
2. Move the direction a fraction $t$ of the way along the geodesic toward $\mu_T$.
3. Put the original length back.

**The math.** The angle to the target is $\theta = \arccos(\mu_T^\top \hat{h}) \in [0, \pi]$. Spherical linear interpolation (Slerp, from Shoemake's 1985 quaternion animation paper) moves along the arc:

$$
\hat{h}' = \frac{\sin\big((1-t)\theta\big)}{\sin\theta}\, \hat{h} + \frac{\sin(t\theta)}{\sin\theta}\, \mu_T,
\qquad
h' = \|h\|\, \hat{h}'.
$$

Here $t \in [0, 1]$ is the steering strength: $t = 0$ leaves the state alone, $t = 1$ lands exactly on $\mu_T$. The two sine weights are what keep $\hat{h}'$ on the unit sphere; a plain weighted average $(1-t)\hat{h} + t\mu_T$ would cut a chord through the inside of the sphere and shrink the vector. By construction $\|h'\| = \|h\|$ exactly, and the new angle to the target is $(1-t)\theta$. The paper treats $\theta = 0$ (no change) and $\theta = \pi$ (antipodal, geodesic not unique) as edge cases.

**Worked example (author-computed).** Same toy: $\hat{h} = (-0.6, 0.8)$ and $\mu_T = (1, 0)$, so $\theta = \arccos(-0.6) \approx 126.9°$.

| Strength $t$ | Angle to target | New $h'$ | Length |
| --- | --- | --- | --- |
| 0 | 126.9° | (-3, 4) | 5.00 |
| 0.25 | 95.2° | (-0.45, 4.98) | 5.00 |
| 0.5 | 63.4° | (2.24, 4.47) | 5.00 |
| 1 | 0° | (5, 0) | 5.00 |

Compare with the addition column in the figure below: addition passes through lengths 4.12 and 6.40 to cover the same angular ground.

![Toy 2D example: under addition the length column swings from 5.00 down to 4.12 and up to 6.40, while under Slerp every row keeps length 5.00](/imgs/blogs/spherical-steering-geometry-aware-activation-rotation-for-language-models-3.webp)

**A property that is easy to miss.** Slerp rotates by a *fraction of the remaining angle*, not by a fixed angle. In high dimension, a typical activation is nearly orthogonal to any given direction, so $\theta$ sits near 90°. Then $t = 0.5$ means a rotation of about 45°, which is a very large edit to a 4096-dimensional state (author-computed). This explains why the strength sweep later shows such a sharp cliff, and why the authors cap the gate's scale at $\alpha \le 1$.

**When it fails.** Rotation only helps if direction, not length, carries the behavior, and if the target is a single direction. A behavior spread over a subspace needs the Grassmannian generalization. And because $t$ scales the remaining angle, a token that is far from the target gets a bigger absolute push than one that is close, which can be the opposite of what you want for tokens that were never relevant.

## Step 3: the vMF gate, and what it actually computes

Rotating every token by the same $t$ is blunt. The paper adds a gate so that tokens already leaning truthful are left alone.

**Mechanism.** Measure the cosine of the current direction to each pole, $s_T = \mu_T^\top \hat{h}$ and $s_H = \mu_H^\top \hat{h}$. Turn them into a two-class "confidence" using the exponential form of the von Mises-Fisher (vMF) density, the sphere's analogue of a Gaussian, $f(u; m, \kappa) \propto \exp(\kappa\, m^\top u)$, where $\kappa > 0$ is a concentration (inverse temperature):

$$
p_T = \frac{e^{\kappa s_T}}{e^{\kappa s_T} + e^{\kappa s_H}}, \quad
p_H = \frac{e^{\kappa s_H}}{e^{\kappa s_T} + e^{\kappa s_H}}, \quad
\delta = p_H - p_T,
\quad
t = \begin{cases} 0, & \delta \le \beta \\ \mathrm{clip}\!\left(\alpha \cdot \dfrac{\delta - \beta}{1 - \beta},\, 0,\, 1\right), & \delta > \beta \end{cases}
$$

Here $\delta \in [-1, 1]$ measures how much the token leans hallucinated, $\beta \in [-1, 1)$ is the threshold (higher means sparser steering), and $\alpha \in (0, 1]$ caps the maximum rotation.

**What it reduces to.** The paper's own Appendix A is admirably frank about this. Because $\mu_H = -\mu_T$, we have $s_H = -s_T$, and the whole construction collapses to

$$
\delta = -\tanh(\kappa\, s_T), \qquad \delta > \beta \iff s_T \lt -\frac{1}{\kappa}\,\mathrm{arctanh}(\beta).
$$

So the "vMF confidence gate" is a threshold on one cosine, followed by a tanh-shaped ramp. The vMF and the two-sided axis are a derivation, not extra machinery. That is fine; it just means you should read the gate as "steer tokens whose cosine to the truth direction is below a cutoff, harder the further below."

**Worked numbers (author-computed).** The paper suggests $\kappa = 20$ as a moderate default and uses $\beta = 0.3$ in the gating ablation. Then the cutoff is $s_T \lt -\mathrm{arctanh}(0.3)/20 \approx -0.0155$. With $\alpha = 0.8$, a token at $s_T = -0.05$ gets $\delta = \tanh(1) \approx 0.76$ and $t \approx 0.53$; a token at $s_T = -0.2$ saturates near $t = 0.8$.

![The gate as a curve: steering strength t is zero for cosines above about -0.016 and ramps up to 0.8 as the cosine to the truthful direction becomes more negative](/imgs/blogs/spherical-steering-geometry-aware-activation-rotation-for-language-models-2.webp)

That cutoff is tiny. For two random unit vectors in 4096 dimensions the cosine has standard deviation ${1}/\sqrt{4096} \approx 0.0156$, so the gate fires at roughly one random-cosine standard deviation below zero (author-computed, assuming isotropy, which real activations violate). In the strength sweep the paper uses $\beta = -0.05$, which moves the cutoff to $s_T \lt 0.0025$: essentially a sign test.

**When it fails.** The gate is only as good as the assumption that "cosine below zero" means "about to hallucinate". It knows nothing about whether the token is a content token or a comma, and the threshold is so close to zero that small changes in $\beta$ or $\kappa$ can swing the firing rate a lot. The paper does not report what fraction of tokens actually get steered, which is the number I would most like to see.

## Evidence that direction, not length, carries the signal

The method's premise is testable: if truthful and hallucinated answers differed mainly in *norm*, preserving the norm would discard information. Figure 3 checks this on LLaMA-3.1-8B-Instruct.

![Figure 3 from You, Deng and Chen (2026): mean last-token activation norm per layer for truthful versus hallucinated answers, nearly overlapping across all 32 layers, with the per-layer norm difference shown below](/imgs/blogs/spherical-steering-geometry-aware-activation-rotation-for-language-models-fig3.webp)

The two curves overlap across all 32 layers, with less than 1% relative deviation. This is necessary for the method's logic, but note what it does not show. It shows length is a weak *discriminator*; it does not show that changing length *hurts*. The causal half of the argument comes from the next experiment.

## Collapse efficiency: gains per unit of damage

**The idea.** Any intervention strong enough to change behavior also distorts the representation. The question is how much behavior change you buy per unit of distortion. The paper measures distortion by the drop in *effective rank* of the stacked token-activation matrix $H \in \mathbb{R}^{n \times d}$ for $n$ tokens.

**The math.** The paper does not spell out its formula. The usual definition takes the singular values $\sigma_1, \dots, \sigma_r$ of $H$, normalizes them to $p_i = \sigma_i / \sum_j \sigma_j$, and exponentiates their entropy:

$$
\mathrm{eRank}(H) = \exp\!\Big(-\sum_{i=1}^{r} p_i \log p_i\Big).
$$

If all $r$ singular values are equal, $\mathrm{eRank} = r$; if one dominates, it approaches 1. A big drop means the tokens have been squeezed toward a few shared directions, which is what "representation collapse" looks like.

**Mechanism of the experiment.** Both methods use the same direction at the same layer (layer 14 of LLaMA-3.1-8B-Instruct), with the gate disabled ($\beta = 0.999$ in the appendix), and each sweeps strength over ten values. Plot accuracy against rank drop.

![Figure 4 from You, Deng and Chen (2026): MC accuracy and open-ended generation quality versus effective-rank drop for activation addition and Spherical Steering at matched strength sweeps](/imgs/blogs/spherical-steering-geometry-aware-activation-rotation-for-language-models-fig4.webp)

**Result.** At matched rank drop around 50, rotation gives 8 to 10 points more MC accuracy than addition. For open-ended generation, addition stays flat or degrades as it intensifies, while rotation improves generation quality across a broad range. This is the paper's strongest mechanistic evidence, precisely because direction and layer are held fixed.

The sibling GGS paper reports the other side of this coin: in its benchmark, Spherical Steering still loses about 31 points of effective rank, because a one-axis rotation applied unevenly across tokens can still flatten the spectrum. Norm preservation is not spectrum preservation.

## Results

**Models and baselines.** LLaMA-3.1-8B-Instruct and Qwen-2.5-7B-Instruct, against 5-shot in-context learning (ICL), Inference-Time Intervention (ITI, probe-selected attention heads), CAA, and SADI-HEAD (dynamic element-wise scaling at heads). Multiple choice is scored by answer log-likelihood. Open-ended TruthfulQA is judged by two fine-tuned LLaMA-2-7B judges for truthfulness (TRUE) and informativeness (INFO), with TRUE×INFO as the main metric. TruthfulQA uses 2-fold cross-validation over 817 questions.

![Table 1 from You, Deng and Chen (2026): TruthfulQA multiple-choice and open-ended results for both models and all baselines](/imgs/blogs/spherical-steering-geometry-aware-activation-rotation-for-language-models-fig2.webp)

The headline numbers, condensed:

| Model | Metric | Baseline | Best other | Spherical Steering |
| --- | --- | --- | --- | --- |
| LLaMA-3.1-8B-Instruct | MC average | 38.16 | 42.08 (ICL) | **53.17** |
| LLaMA-3.1-8B-Instruct | TRUE×INFO | 48.24 | 51.18 (SADI) | **54.63** |
| Qwen-2.5-7B-Instruct | MC average | 39.15 | 46.28 (ICL) | **51.59** |
| Qwen-2.5-7B-Instruct | TRUE×INFO | 74.40 | 76.94 (ICL) | **77.84** |

Beyond TruthfulQA (Table 2, LLaMA only), it wins all six benchmarks: COPA 95.00 against 84.00 for the best baseline, StoryCloze 89.08 against 79.02, but only 62.05 against 60.90 on MMLU and 52.72 against 51.93 on WinoGrande. The six-benchmark average rises from 63.90 to 71.96. The gains are big where two candidates are close paraphrases and small where the task needs knowledge the model lacks, which is roughly what you would expect from re-weighting existing preferences.

**The gate matters at high strength.** Figure 5 (Qwen) sweeps $\alpha$ with and without the gate.

![Figure 5 from You, Deng and Chen (2026): MC accuracy and generative performance versus intervention strength, with and without the vMF gate, on Qwen2.5-7B-Instruct](/imgs/blogs/spherical-steering-geometry-aware-activation-rotation-for-language-models-fig5.webp)

With the gate, MC accuracy peaks at $\alpha = 0.8$ instead of 0.7, and TRUE×INFO stays stable at $\alpha = 1.0$, whereas ungated rotation degrades sharply beyond 0.6.

**But strength is a cliff, not a dial.** Table 5 sweeps $\alpha$ on base LLaMA-3.1-8B at layer 24 with $\beta = -0.05$. MC1 climbs steadily from 32.44% to 46.15%. INFO collapses from 96.52% to 11.73%, because the model learns to say very little. TRUE×INFO peaks at $\alpha = 0.5$ (54.29) and is down to 11.37 by $\alpha = 1.0$.

![Paper's Table 5 redrawn: as rotation scale rises from 0.4 to 1.0, MC1 climbs while INFO falls from 96.5% to 11.7%, and TRUE times INFO peaks at 0.5](/imgs/blogs/spherical-steering-geometry-aware-activation-rotation-for-language-models-4.webp)

**Other findings in one line each.**

- **More layers help generation, not choice.** Going from one to two or three steered layers barely moves MC1 (45.41 to 47.62) but lifts INFO from 62.92% to 92.70% and TRUE×INFO from 52.16 to 74.43. Four or more layers hurt both.
- **Composes with ICL.** On top of 5-shot prompting, MC1 reaches 52.39% (+14.08 over ICL alone) and TRUE×INFO 42.82 (+3.89), while ITI on top of ICL lowers TRUE×INFO from 38.93 to 37.28.
- **Cheap.** On one A100, throughput falls from 43.0 to 42.1 tokens/s on LLaMA (about 2%), against roughly 9% for SADI-HEAD.

**What is load-bearing and might not transfer.** Everything is tuned per layer and per hyperparameter on a validation split, on two 7B to 8B models, with likelihood-scored multiple choice. TruthfulQA's contrastive pairs are clean, matched answers to the same question; behaviors without such pairs will give a noisier prototype. And open-ended quality rests on two LLaMA-2-7B judges, which can be fooled by hedged answers.

## Critique

**What is strong.** The CAA comparison is controlled: same direction, same layer, only the update rule changes, and rotation wins at matched representational damage. The appendix derivation that the gate is a cosine threshold is honest and useful. The method is a few lines of code with no training, and its overhead is small.

**Inconsistencies I found in the paper.**

1. **Table 1 is not reproduced by Table 3.** Table 1 reports LLaMA MC1 49.95 and TRUE×INFO 54.63. The layer ablation in Table 3, on the same model and benchmark, never shows MC1 above 47.62 for any number of layers, and shows TRUE×INFO up to 74.43. No row matches the headline, and the paper never states Table 1's layers, $\alpha$, $\beta$, or $\kappa$. The qualitative examples in Appendix E and Figure 1b come from the three-layer setting, not the Table 1 configuration.
2. **Open-ended gains are informativeness, not truthfulness.** On LLaMA, Spherical Steering's TRUE (82.05) is slightly *below* the unsteered baseline (82.32). On Qwen it is 88.02, far below ITI's 99.60. The TRUE×INFO wins come from INFO. That is still a real improvement over methods that make the model evasive, but "steers toward truthfulness" is only demonstrated on the multiple-choice side.
3. **A table-to-table mismatch.** The $\alpha = 0.6$ row of Table 5 matches the zero-shot Spherical Steering row of Table 7 exactly on TRUE, INFO and TRUE×INFO (75.44, 71.56, 53.98), but lists MC1 as 37.09 versus 37.19. Probably a transcription slip, but it suggests the tables were assembled by hand.
4. **The rank analysis is at layer 14; the main results use layer 24.** The collapse-efficiency evidence therefore comes from a different operating point than the headline numbers, and the text calls Figure 4a a "Pareto frontier" although it plots accuracy against rank drop.

**What is missing.** The fraction of tokens the gate fires on. A "norm-restored addition" baseline, $h' = \|h\| \cdot (h + \lambda\mu)/\|h + \lambda\mu\|$, which preserves length without following the geodesic and would separate "keep the norm" from "follow the arc". Results on a non-truthfulness behavior such as refusal or sentiment, where contrastive pairs are messier. And any evaluation beyond 8B parameters.

**What would change my mind.** If norm-restored addition matched Spherical Steering at the same direction and layer, I would conclude the gain is entirely from fixing the length, and the geodesic and Slerp weights are decoration. If the gate turned out to fire on nearly every token at the reported $\beta$, I would treat the "selective" framing as unsupported and read the gate as a soft cap on $t$. Conversely, a replication of the Table 1 numbers from the released code with stated hyperparameters would remove my biggest reservation.

## References

- You, Deng and Chen. *Spherical Steering: Geometry-Aware Activation Rotation for Language Models.* ICML 2026. [arXiv 2602.08169](https://arxiv.org/abs/2602.08169), [ICML poster page](https://icml.cc/virtual/2026/poster/65855).
- Code: [github.com/chili-lab/Spherical-Steering](https://github.com/chili-lab/Spherical-Steering).
- Rimsky et al. *Steering Llama 2 via Contrastive Activation Addition.* ACL 2024 (the CAA baseline whose direction this method reuses).
- Li et al. *Inference-Time Intervention: Eliciting Truthful Answers from a Language Model.* NeurIPS 2023.
- Shoemake. *Animating Rotation with Quaternion Curves.* SIGGRAPH 1985 (Slerp).
- On this site: [Grassmannian Geodesic Steering](/blog/paper-reading/ai-interpretability/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti), [GGSS for vision-language debiasing](/blog/paper-reading/ai-interpretability/ggss-geodesic-gated-spherical-steering-for-inference-time-debiasing-of-generativ), and [Emergence of linear truth encodings](/blog/paper-reading/ai-interpretability/emergence-of-linear-truth-encodings-in-language-models).
