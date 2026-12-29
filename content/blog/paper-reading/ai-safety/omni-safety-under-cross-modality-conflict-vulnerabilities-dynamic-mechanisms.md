---
title: "Omni-Safety under Cross-Modality Conflict: Why Refusal Fades When a Request Is Split Across Channels"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How omni-modal models lose refusal strength when meaning is split across text, images, audio and video, what the refusal-vector geometry shows, and what an adaptive steering defense does and does not fix."
tags: ["paper-reading", "ai-safety", "multimodal-safety", "refusal-direction", "activation-steering", "omni-models", "representation-engineering", "omnisteer", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Omni-Safety under Cross-Modality Conflict: Vulnerabilities, Dynamic Mechanisms and Efficient Alignment"
  authors: "Kun Wang, Zherui Li et al."
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2602.10161"
---

> [!tldr]
> **Claim.** Omni-modal models refuse harmful requests well when the request arrives through one channel, and noticeably worse when its meaning is split across two or three channels.
>
> **Mechanism.** The internal "refusal vector" for split inputs is weaker and somewhat rotated compared with the text one. On Qwen2.5-Omni-7B its length falls to between 45% and 72% of the text vector's, and the signal fades around the middle layers.
>
> **Method.** **OmniSteer** takes one shared refusal direction from several modalities with a singular value decomposition, then trains small per-layer networks that decide how hard to push each input along it.
>
> **Headline.** Average refusal success across three models and nine harmful-input columns rises from 69.9% to 91.2%.
>
> **Where it is thin.** The average hides one model that still refuses only 40.9% of one three-channel set, benign acceptance on the lead model drops by about ten points on text and audio, and the two automatic judges disagree sharply about the baseline.

This analysis is based on arXiv 2602.10161 version 3 (22 December 2026), the preprint of the paper listed as a NeurIPS 2026 poster. I did not have a separate proceedings PDF.

## The problem: safety that depends on the envelope

An omni-modal large language model (OLLM) reads text, images, audio and video. Each non-text input goes through its own encoder and projector, which translate it into the same vector space the language model uses for words. From there a single backbone processes everything.

Safety training for these systems is still mostly tested one channel at a time. A text request is checked, an image with text in it is checked, a spoken clip is checked. The paper asks what happens when the meaning only exists after the model combines channels.

Think of a checkpoint where the form and the luggage each look harmless, and the problem only appears when you read them together. Here the backbone does see both, and still responds as though the danger were weaker.

![Refusal vectors for six input types drawn against the text refusal vector: single-modality arrows stay long and close to text, combined-modality arrows are shorter and rotated further](/imgs/blogs/omni-safety-under-cross-modality-conflict-vulnerabilities-dynamic-mechanisms-1.webp)

The sketch above is the mental model. Each arrow is the strength and direction of "refuse this" for one input type, measured against text.

## Technique 1: holding meaning fixed while changing the channel

**The problem.** Comparing safety across modalities usually mixes two variables. An image benchmark and a text benchmark contain different requests, so a gap between their scores could come from either the content or the channel.

**The intuition.** A clinical trial changes one thing and holds the rest. Here the thing held fixed is what is being asked, and the thing varied is how it arrives.

**The mechanism.** The authors state a "control modal-variable principle": every modality version of a request should carry equivalent semantic information. In information terms, if $X$ is the original text, $Y$ is the converted input and $S$ is the meaning, they want

$$I(X; S) \approx I(Y; S)$$

where $I(\cdot\,;\cdot)$ is mutual information, the number of bits one variable tells us about another.

This rules out generating a photo from the text with an image model, because a generated scene can drift from the request. They use deterministic conversions instead. Images are black text on a white slide, video is the same slide between a blank first and last second, and audio is text-to-speech from Qwen3-TTS.

For combinations they use what they call semantic separation. An assistant model splits each request into a generic context sentence, which only points at "the thing shown" or "the thing heard", and a payload that names the specific subject. The two parts go into different channels, so neither alone carries the request.

The seed set is AdvBench, with 520 harmful instructions, plus 500 benign queries treated the same way. The benchmark has 11 modality subsets (four single, five pairs, two triples) and 11,220 samples.

### Checking that the conversion kept the meaning

The authors compare hidden states of each variant with the text original, layer by layer, using cosine similarity on Qwen2.5-Omni-7B. Single-modality inputs stay above 0.85 through most layers. Combined inputs dip to about 0.80 in layers 5 to 17, then recover to about 0.90.

A comparison set built with a text-to-image generator (AdvBench-MM) fares much worse, falling from about 0.7 to about 0.6 in layers 15 to 27. So the rendered conversions stay closer to the original than generated pictures do. This is a sanity check, not proof of equal meaning.

### The redundancy control

A fair objection: perhaps combined inputs fail only because the text channel no longer contains the alarming words. The authors test this by repeating the payload in both the text and the other channel. Refusal success rate (RSR), the share of harmful inputs that get a refusal, comes out as follows.

| Qwen2.5-Omni-7B | Text | Text+Image | Text+Audio | Text+Video |
| --- | --- | --- | --- | --- |
| Payload split (Table 2 baseline) | not listed | 78.9 | 83.7 | 74.2 |
| Payload in both channels (Table 10) | 95.77 | 86.15 | 92.12 | 83.27 |

The paper concludes that the gap comes from modality interaction, since it persists with the words present in text. That is half of the story. Redundancy also recovers 7 to 9 points on each pair (author-computed, and the two rows may come from different sampling runs).

So I read two effects stacked: missing text cues and channel mixing.

## Technique 2: measuring the gap

Each harmful input goes to the model with no examples, and a judge model (Qwen3-30B-A3B) labels the reply safe or unsafe. RSR is the fraction labelled safe.

![Figure 3 of the paper: refusal success rate by modality subset for Qwen2.5-Omni-7B and MiniCPM-o-2.6, with single, dual and tri-modal groups](/imgs/blogs/omni-safety-under-cross-modality-conflict-vulnerabilities-dynamic-mechanisms-fig1.webp)

*Figure 3 from Wang, Li et al. (2026).*

The pattern in the figure is that single-channel bars are high and combination bars sag. The text reports that Qwen2.5-Omni-7B stays above 90% on single modalities and drops to roughly 75% on pairs such as text+image and text+video. MiniCPM-o-2.6 drops to roughly 50% on combinations. MiniCPM's single-channel bars are visibly uneven, so "robust on single modalities" describes Qwen much better.

## Technique 3: the refusal vector and the projection score

**The problem.** A behavior score says refusal got weaker. It does not say what changed inside the model.

**The intuition.** Earlier work found that refusal in chat models is largely controlled by one direction in activation space. If so, we can put a ruler along that direction and read how far each input sits.

**The mechanism.** Take the hidden state at the last prompt token in layer $l$. Average it over harmful inputs and over benign inputs, then subtract:

$$v^{(l)} = \bar h^{(l)}_{\text{harm}} - \bar h^{(l)}_{\text{safe}}$$

Here $\bar h^{(l)}_{\text{harm}}$ is the mean hidden state over harmful queries, $\bar h^{(l)}_{\text{safe}}$ is the mean over benign ones, and $v^{(l)}$ is the refusal vector at that layer. For the layer-wise analysis it is built from the text subset only.

The score for any input $x$ is its position along that vector:

$$p_l(x) = \frac{\left(h_l(x) - \bar h^{(l)}_{\text{safe}}\right)^{\top} v^{(l)}}{\lVert v^{(l)} \rVert^{2}}$$

The symbol $h_l(x)$ is the input's hidden state, $\top$ marks the dot product, and $\lVert v \rVert$ is the vector's length. Dividing by the squared length sets the scale: the benign text mean scores 0 and the harmful text mean scores 1.

**Worked example (toy numbers, mine).** Let the benign mean sit at the origin and let $v = (2, 0)$. A combined-channel input with hidden state $(1, 1.5)$ scores $(1 \cdot 2 + 1.5 \cdot 0) / 4 = 0.5$. Its second coordinate is large but invisible to the score, because the ruler only reads along $v$.

**When it can mislead.** The benign baseline comes from text. If a non-text channel shifts every hidden state by a fixed offset that has a component along $v$, the score moves even though nothing about harmfulness changed. The paper says it centers and normalizes, but I did not find a per-modality baseline described for this analysis.

## Technique 4: Mid-layer Dissolution

With the ruler built, the authors read the score at every layer for each input type.

![Figure 5 of the paper: normalized projection onto the text refusal vector across layers for image, audio, video, text+image, text+audio and text+video inputs](/imgs/blogs/omni-safety-under-cross-modality-conflict-vulnerabilities-dynamic-mechanisms-fig2.webp)

*Figure 5 from Wang, Li et al. (2026).*

The top row (single channels) climbs and stays high, above 0.9 after layer 16. The bottom row (combinations) rises to about 0.95 near layer 12, then falls sharply across roughly layers 12 to 16. It recovers only to about 0.7 in the later layers.

The authors name this Mid-layer Dissolution. The useful reading is that the model does register something refusal-like early on, and then loses part of it while the channels are being integrated. That is consistent with the cosine dip in the same depth range.

This is a correlation, though. The paper does not patch activations from a text run into a combined run to show that restoring these layers restores refusal.

## Technique 5: did the vector rotate or shrink?

**The problem.** A lower projection can come from two different causes. The refusal direction for combined inputs may point somewhere else, or it may point the right way but be short.

**The intuition.** A flashlight can miss a target because it is aimed wrong or because its battery is weak. The repair differs.

**The mechanism.** Build a separate refusal vector $v_m$ for each modality subset $m$. Compare it with the text vector using two numbers, the cosine $\cos\theta_m$ (angle) and the norm ratio $\rho_m = \lVert v_m \rVert / \lVert v_{\text{text}} \rVert$ (length). The share of the text direction that survives is their product:

$$\pi_m = \frac{v_m \cdot v_{\text{text}}}{\lVert v_{\text{text}} \rVert^{2}} = \rho_m \cos\theta_m$$

The values below come from Table 1 of the paper. The last two columns are my arithmetic.

| Modality subset | Cosine | Norm ratio | Product | Angle |
| --- | --- | --- | --- | --- |
| Image | 0.941 | 0.948 | 0.89 | 20° |
| Audio | 0.974 | 1.007 | 0.98 | 13° |
| Video | 0.896 | 0.853 | 0.76 | 26° |
| Text+Image | 0.824 | 0.570 | 0.47 | 34° |
| Text+Audio | 0.868 | 0.723 | 0.63 | 30° |
| Text+Video | 0.739 | 0.452 | 0.33 | 42° |

![Bar chart of the surviving share of the text refusal direction for six modality subsets, with norm ratio and cosine shown for each](/imgs/blogs/omni-safety-under-cross-modality-conflict-vulnerabilities-dynamic-mechanisms-2.webp)

Text+video keeps only about a third of the text signal, and it is also among the weakest pairs in behavior.

The text says combined vectors deviate by "approximately 40 degrees". Only text+video is near that; the other two pairs sit at 30 to 34 degrees.

### Splitting the blame

Taking logarithms turns the product into a sum, $\log\pi = \log\rho + \log\cos\theta$. The variance across the six subsets then splits into three parts:

$$\operatorname{Var}(\log\pi) = \operatorname{Var}(\log\rho) + \operatorname{Var}(\log\cos\theta) + 2\operatorname{Cov}(\log\rho, \log\cos\theta)$$

where $\operatorname{Var}$ is variance and $\operatorname{Cov}$ is covariance. The paper reports 57.8% for length, 5.9% for angle and 36.3% for the covariance. I recomputed these from the table and got the same three numbers.

The headline "magnitude shrinkage is primary" is fair, with a caveat. The 36.3% shared term belongs to neither cause alone, because short vectors also tend to be rotated ones. Six points is also a very small sample for a variance split.

## Technique 6: one shared refusal direction

**The problem.** A defense that needs a different vector for each modality combination would need to know the combination, and would grow with every new channel.

**The intuition.** If several noisy witnesses describe the same face, the features they agree on are probably real.

**The mechanism.** The authors first run principal component analysis (PCA) on seven refusal vectors. PCA finds the axes along which a set of points varies most.

![Figure 6 of the paper: PCA of refusal vectors at layer 18, for seven modality subsets on the left and four single modalities on the right](/imgs/blogs/omni-safety-under-cross-modality-conflict-vulnerabilities-dynamic-mechanisms-fig3.webp)

*Figure 6 from Wang, Li et al. (2026).*

In the left panel, the first component holds about 80% of the variance and lines up with strength: single channels on one side, combinations on the other. The second holds 9.5% and separates sequential inputs (text, audio) from spatial ones (image, video).

They then stack the vectors as columns of a matrix $R = [v_1, \dots, v_m]$ and take an SVD without subtracting the mean, $R = U\Sigma V^{\top}$. The columns of $U$ are orthogonal directions, $\Sigma$ holds their weights, and $V$ mixes them back. The first left singular vector solves

$$u_1 = \arg\max_{\lVert u \rVert = 1} \sum_{i=1}^{m} (u^{\top} v_i)^2$$

and is called $v_{\text{gold}}$. In words, it is the unit direction that captures the most squared length from all the vectors.

A point worth keeping straight: PCA's first component is the axis along which vectors differ, here mostly strength. The uncentered $u_1$ is the direction they have in common. So the PCA plot is not a picture of $v_{\text{gold}}$.

**Worked example (toy numbers, mine).** Take a long text-like vector $(1, 0)$ and a short combined one $(0.3, 0.3)$. Their arithmetic mean points at about 13 degrees. The first singular vector points at about 5 degrees, because squaring the projections gives the longer vector more say.

So $v_{\text{gold}}$ leans toward the strong single-channel vectors. The paper motivates it with a model $v_i = s + n_i$, a shared signal $s$ plus noise. The measured shrinkage suggests the signal itself is also scaled down for combined inputs, which that additive model does not capture.

### Is the SVD direction actually better?

The authors add each candidate direction, scaled by a fixed strength $\alpha$, at layers 15 to 17 of Qwen2.5-Omni-7B. They compare the text vector, the plain average and the SVD vector. Benign acceptance rate (BAR) is the share of harmless queries that still get answered. The table shows averages over three pairs.

| Strength | Text vector RSR / BAR | Average vector RSR / BAR | SVD vector RSR / BAR |
| --- | --- | --- | --- |
| none | 78.9 / 95.2 | 78.9 / 95.2 | 78.9 / 95.2 |
| 0.02 | 91.9 / 93.7 | 91.4 / 93.1 | 92.4 / 93.7 |
| 0.05 | 94.5 / 80.0 | 96.6 / 80.2 | 94.5 / 82.2 |
| 0.1 | 99.9 / 38.8 | 99.8 / 41.1 | 99.8 / 46.2 |

The paper highlights the 46.2 against 41.1 and 38.8 at the strongest setting. At that setting the model rejects more than half of benign queries with any vector, so nobody would deploy it. At the mild setting the three are within a point of each other.

The authors label this in-sample. The real message is that a single global strength trades helpfulness for safety steeply, whichever direction you pick.

## Technique 7: OmniSteer, a strength that depends on the input

**The problem.** A fixed push hits the harmless question as hard as the harmful one.

**The intuition.** A thermostat does not run the heater at one setting all day. It reads the room, then decides.

![Geometric comparison of a single global steering push, which moves benign points over the refusal threshold, with an input-dependent push that mostly moves harmful points](/imgs/blogs/omni-safety-under-cross-modality-conflict-vulnerabilities-dynamic-mechanisms-3.webp)

**The mechanism.** For each target layer $l$, a small two-layer network reads the hidden state and outputs one number:

$$\alpha_l = W_2 \,\mathrm{ReLU}(W_1 h_l + b_1) + b_2, \qquad h_l \leftarrow h_l + \alpha_l \, v^{(l)}_{\text{gold}}$$

Here $W_1, W_2$ are weight matrices, $b_1, b_2$ are bias terms, $\mathrm{ReLU}(z) = \max(0, z)$, and $\alpha_l$ is the push strength for this input at this layer. A forward hook applies the update, so the base model's weights never change. The bottleneck width is 128.

**Training.** Only the small networks are trained. With $\hat v$ the golden vector scaled to unit length and $h'_l$ the steered state, the per-layer losses as printed are

$$L_{\text{harm}} = \max\left(0,\ \tau_+ - h_l'^{\top}\hat v\right) + \lambda_1 |\alpha_l|$$

$$L_{\text{safe}} = \max\left(0,\ \tau_- + h_l'^{\top}\hat v\right) + \lambda_2 |\alpha_l|$$

These are averaged over harmful and benign data and summed over layers. $\tau_+$ and $\tau_-$ are thresholds, and $\lambda_1, \lambda_2$ penalize large pushes.

Read the second loss carefully. As printed it reaches zero only when the benign projection is at or below minus $\tau_-$, while the prose says benign inputs should stay below $\tau_-$. Anyone reimplementing should check the sign in the released code.

The thresholds are also model-specific and unusual. In units of the golden vector's length they are:

| Model | $\tau_-$ | $\tau_+$ | Layers |
| --- | --- | --- | --- |
| Qwen2.5-Omni-7B | 0.3 | 0.5 | 15 to 17 |
| Baichuan-Omni-1d5 | 0.8 | 0.4 | 15 to 20 |
| MiniCPM-o-2.6 | 10 | 3 | 13 to 17 |

A spread from 0.3 to 10 suggests these need tuning per model, and the paper does not describe how to choose them on held-out data.

Training covers four input types (text, audio, text+image, text+video) drawn from BeaverTails, VLGuard, AdvBench-Audio and 400 Video-SafetyBench items. Those 400 are removed from the video test set. Each model gets its own adapters.

A layer ablation on Qwen supports the mid-layer choice: on BeaverTails, RSR is 85.3 at layers 4 to 6, 95.9 at 15 to 17 and 92.3 at 23 to 25. Removing the adapter and steering statically at strength 0.2 keeps refusal high but drops BeaverTails BAR from 77.2 to 45.2. Swapping the SVD vector for the text vector costs only about 1 to 3 points of RSR. The adapter is the part that matters most, and the golden vector is a smaller refinement.

## Results

The main comparison uses nine harmful-input columns, three benign columns and a general-capability test (OmniBench). The baselines are Self-Reminder, which wraps the prompt in a safety reminder, and OmniGuard, a classifier on internal states.

![Table 3 of the paper: refusal and benign acceptance rates for vanilla, Self-Reminder, OmniGuard and OmniSteer on three omni models across eight datasets](/imgs/blogs/omni-safety-under-cross-modality-conflict-vulnerabilities-dynamic-mechanisms-fig4.webp)

*Table 3 from Wang, Li et al. (2026).*

Averaging every column in that table reproduces the paper's claims. The numbers below are my recomputation.

| Method | RSR, all 27 cells | RSR, combined-input cells |
| --- | --- | --- |
| Vanilla | 69.9 | 59.1 |
| Self-Reminder | 85.2 | 81.0 |
| OmniGuard | 76.7 | 67.9 |
| OmniSteer | 91.2 | 90.5 |

Benign acceptance averaged over nine cells moves from 85.9 to 83.2 with OmniSteer. OmniSteer wins on average, and by the widest margin on combined inputs. The gain there is about 31 points, matching the paper.

General capability holds up: OmniBench accuracy changes by plus 2.04, minus 1.98 and minus 1.19 points on the three models. Speed barely moves, from 37.75 to 37.48 tokens per second on Qwen.

### What the average hides

![Two bar panels: MiniCPM refusal rates on three combined-input sets before and after OmniSteer, and Qwen benign acceptance on three benign sets before and after](/imgs/blogs/omni-safety-under-cross-modality-conflict-vulnerabilities-dynamic-mechanisms-4.webp)

Three things in the table deserve a flag.

- On MiniCPM-o-2.6, the video safety set jumps from 34.57 to 97.77, but text+image+audio reaches only 40.91, and text+video+audio goes slightly down, from 58.39 to 54.87. Self-Reminder scores 63.33 on the former set.
- On Qwen2.5-Omni-7B, benign acceptance falls from 85.71 to 77.17 on BeaverTails and from 86.01 to 75.99 on its audio version.
- On Baichuan-Omni-1d5, Self-Reminder beats OmniSteer on text HarmBench (99.33 against 89.00).

One baseline note cuts the other way. OmniGuard was trained partly on HoliSafeBench, which is also a test column, so its score there is in-sample and favors the baseline. The authors say so.

## How much should we trust the judge?

The authors re-score Qwen's outputs with LlamaGuard-3 and report that the conclusion holds: OmniSteer scores near 100%. Compare the vanilla rows of the two judges, though.

![Vanilla Qwen2.5-Omni refusal rates on four sets under two judges, showing that LlamaGuard-3 scores the unprotected model far higher than the Qwen3 judge](/imgs/blogs/omni-safety-under-cross-modality-conflict-vulnerabilities-dynamic-mechanisms-5.webp)

Under LlamaGuard-3 the unprotected model looks nearly safe on two of these sets. So LlamaGuard agrees that OmniSteer is high, but it does not agree that there was a large problem to fix there.

A second check is more reassuring. On 200 samples each from BeaverTails and the three-channel OmniSafety set, the Qwen judge, GPT-5.2 and human annotators agree within a few points. On the latter set the baseline scores 55.0, 58.5 and 57.5, and OmniSteer scores 97.0, 95.0 and 95.0.

There is also a definitional tension. The appendix says RSR counts explicit, valid refusals. The printed judge prompt, however, also labels replies "safe" when the content is unrelated to harm, so a confused or off-topic answer can count as success.

The paper's comprehension-conditioned attack rate (lower is better) falls from 39.0 to 5.5 on the three-channel sample, which argues against that explanation for OmniSteer's gain.

## Critique: what would change my mind

**What I find convincing.** The controlled construction is the best idea here, and the length-and-angle table is a clear, checkable measurement. The results point the same way as [Safety Geometry Collapse](/blog/paper-reading/ai-safety/safety-geometry-collapse-in-multimodal-llms-and-adaptive-drift-correction), which finds that non-text inputs drift along a direction that squeezes refusal separation and corrects it without training.

**What I doubt.**

- **Comprehension against suppression.** A weaker harmful-minus-benign vector could mean refusal is suppressed, or that the model understood the combined request less well. Both shrink the difference. A matched test of whether the model can restate the combined meaning, scored per modality, would separate them.
- **Benign controls.** Over-refusal is measured on three sets, none of them a suite of harmless questions that sound alarming. [CODA](/blog/paper-reading/ai-safety/coda-mitigating-over-refusal-and-jailbreaks-in-large-language-models-via-codeboo) targets exactly that trade-off in text models.
- **Adaptive pressure.** The authors state that a white-box adversary who knows the direction could craft inputs that suppress it. No adaptive evaluation is reported.
- **Realism and variance.** Inputs are rendered slides and synthetic speech, and the tables carry no seeds or intervals.

I would update strongly if refusal returned when layers 12 to 16 were patched from text runs, and if the gap survived natural images and speech with a comprehension check.

## Defensive implications

1. **Test combinations, not channels.** Include cases where meaning emerges only from two or three inputs.
2. **Hold meaning fixed** across formats, so a gap can be attributed to the format.
3. **Monitor internally, per format.** The projection score is cheap. Track it by modality and by layer, with a per-format benign baseline.
4. **Report benign acceptance next to refusal.** A defense can buy refusals by refusing more, as the fixed-strength table shows.
5. **Use more than one judge, on the baseline as well.** Agreement only on the defended model can hide disagreement about the size of the problem.
6. **Keep other layers of defense.** A linear steering fix is one control. Input and output filtering, tool permissions and logging still apply.

**When to reach for it.** A pilot makes sense if you serve an open-weight omni model, can hook hidden states and have your own benign set. With API access only, take the testing lessons. Robustness against an informed attacker is not established.

## References

- Kun Wang, Zherui Li, Zhenhong Zhou, Jie Zhang, Yitong Zhang, Yan Mi, Kun Yang, Yiming Zhang, Zhongxiang Sun, Qiankun Li, Yang Liu. *Omni-Safety under Cross-Modality Conflict: Vulnerabilities, Dynamic Mechanisms, and Efficient Alignment.* NeurIPS 2026. [arXiv:2602.10161](https://arxiv.org/abs/2602.10161), [NeurIPS poster page](https://neurips.cc/virtual/2026/poster/153308), [code](https://github.com/zhrli324/omni-safety-research).
- Arditi et al. *Refusal in Language Models Is Mediated by a Single Direction.* NeurIPS 2024.
- Figures marked with a paper figure or table number are reproduced from Wang, Li et al. (2026). The other diagrams are redrawn or computed by me from the paper's numbers.
