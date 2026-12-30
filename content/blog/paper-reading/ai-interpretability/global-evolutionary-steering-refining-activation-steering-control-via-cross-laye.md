---
title: "Global Evolutionary Steering: One Axis Shared Across Layers to Clean Up Steering Vectors"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How GER-steer pulls a single axis out of layer-to-layer activation changes, uses it to re-aim contrastive steering vectors, and what its tables do and do not show."
tags: ["paper-reading", "activation-steering", "ger-steer", "svd", "contrastive-activation-addition", "representation-engineering", "llm-control", "ai-interpretability", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Global Evolutionary Steering: Refining Activation Steering Control via Cross-Layer Consistency"
  authors: "Xinyan Jiang, Wenjing Yu, Di Wang, Lijie Hu"
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.255/"
---

> [!tldr]
> - **Claim.** A contrastive steering vector computed at one layer is noisy. The changes that the contrast makes from one layer to the next share a dominant axis, and tilting each layer's vector toward that axis gives a better steering vector.
> - **Method.** GER-steer (Global Evolutionary Refined Steering) takes a singular value decomposition of normalised layer-to-layer differences, then adds a boosted projection onto the top axis to each raw vector and renormalises. No gradients, no probes.
> - **Headline evidence.** On three models of roughly 7 to 9 billion parameters, the method has the best number in 24 of the 27 model-by-metric cells in the main table.
> - **Where to be careful.** My recomputation from the reported means and standard deviations finds that many starred wins are not significant at the usual 5% level, and several appendix numbers do not match the main table.

This analysis uses the published version in the ACL Anthology (Findings of EMNLP 2026, pages 5348 to 5373). Every number is from that PDF unless I label it as my own computation.

## The problem: a steering vector is an average of a small, messy sample

Activation steering changes how a language model behaves without touching its weights. You pick a layer, you add a fixed vector to the hidden state (the running internal representation that flows through the layers), and the output shifts.

The standard recipe is Contrastive Activation Addition, or CAA. You write pairs of prompts that differ only in the behaviour you care about, such as a refusal ending against a compliance ending. You run both through the model and average the difference in hidden states.

$$
v^{(l)}_{\text{raw}} = \mathbb{E}_{D}\left[h^{(l)}_{\text{pos}} - h^{(l)}_{\text{neg}}\right], \qquad \tilde h^{(l)} = h^{(l)} + \alpha\, v^{(l)}_{\text{raw}}
$$

Here $h^{(l)}_{\text{pos}}$ and $h^{(l)}_{\text{neg}}$ are the hidden states at layer $l$ for the positive and negative prompt of a pair, $D$ is the set of pairs, and $\alpha$ is the steering coefficient you choose at inference time. The hidden state has width $d$, which is 3584 for the Qwen model in this paper.

The weak point is the average. With a finite set of pairs, the mean difference contains the concept you wanted plus whatever else happened to differ: word choice, sentence length, formatting. Prior work cited by the authors found that steering vectors can latch onto such artifacts and then transfer poorly to new data.

Think of it as judging a compass heading from one noisy reading per street corner.

## The paper's idea in one picture

The authors look at how the positive-minus-negative contrast changes as it moves through the network. Their claim is that these layer-by-layer changes are not random. They concentrate on one axis, which they call the Global Evolutionary Direction.

![Figure 1 from Jiang et al. (2026): projected trajectories of an unseen test sample under the raw CAA vector (cyan) and the refined vector (orange), against the average positive and negative regions](/imgs/blogs/global-evolutionary-steering-refining-activation-steering-control-via-cross-laye-fig1.webp)

Read this figure as a cartoon with real axes. It is a two-dimensional principal component projection of a space with thousands of dimensions. The cyan "jitter" arrows point away from the global direction at some layers, while the orange arrows are pulled back toward it.

The method built on this picture has three steps. First, measure the contrast's change at every layer for every pair. Second, find the axis those changes share. Third, tilt each layer's raw CAA vector toward that axis.

| Step | Input | Output | Cost on Qwen2.5-7B, as reported |
| --- | --- | --- | --- |
| Activation extraction | 256 contrastive pairs | hidden states at all layers | 3.12 s |
| Difference calculation | hidden states | one vector per pair and layer | 0.04 s |
| Decomposition | stacked matrix | one unit vector of width $d$ | 0.18 s |

The total is 3.34 seconds on one A100 GPU. The authors are clear that this is "fine-tuning free, not data free": it needs the same labelled contrastive pairs that CAA needs.

## Technique 1: layer-to-layer differences instead of raw states

### The problem it solves

A transformer's residual stream is cumulative. The state at layer 20 contains everything added by layers 1 through 19. If you compare states across layers, you are mostly comparing the same accumulated content with itself.

### The intuition

Compare bank statements month by month. The balance tells you where you are, while the change in balance tells you what happened this month. The paper works with the changes, which it calls evolutionary velocity.

### The math

For a sample $x$, first compute how far the whole network moved its representation:

$$
Z(x) = \lVert h_L(x) - h_0(x) \rVert_2 + \epsilon
$$

Here $h_0$ is the state entering the first layer, $h_L$ is the state leaving the last of $L$ layers, and $\epsilon$ is a small constant that prevents division by zero. Then express each layer's update as a share of that total, and subtract the negative sample's share from the positive sample's:

$$
\delta_l(x) = \frac{h_{l+1}(x) - h_l(x)}{Z(x)}, \qquad g_{l,i} = \delta_l(x_i^{+}) - \delta_l(x_i^{-}), \qquad \hat g_{l,i} = \frac{g_{l,i}}{\lVert g_{l,i} \rVert_2}
$$

The index $i$ runs over the $N$ pairs and $l$ over the layers. Each $\hat g_{l,i}$ is a unit vector of width $d$: it keeps the direction of the change and discards its size.

### A tiny worked example

Suppose the width is two. At one layer the positive prompt's update, after dividing by its trajectory length, is $(0.30, 0.10)$. The negative prompt's is $(0.10, 0.10)$. The difference is $(0.20, 0.00)$, and after normalising it is $(1, 0)$.

A layer where the difference is $(0.002, 0.000)$ also becomes $(1, 0)$. That is the point of the final normalisation, and also its risk: a layer that barely distinguishes the two prompts gets the same vote as a layer that distinguishes them strongly.

## Technique 2: one axis from a singular value decomposition

### The mechanism

Stack all the unit vectors as columns of one matrix and take its top left singular vector.

$$
M = \left[\hat g_{1,1}, \ldots, \hat g_{L,N}\right] \in \mathbb{R}^{d \times NL}, \qquad M \approx \sigma_1 u_1 v_1^{\top}, \qquad u_{\text{global}} = u_1
$$

$\sigma_1$ is the largest singular value, $u_1$ is a unit vector in activation space and $v_1$ holds one weight per column. In words, $u_1$ is the unit vector $u$ that maximises the sum of squared projections $\sum (u^{\top}\hat g_{l,i})^2$ over all columns.

### Worked example: an axis, not a direction

The square in that sum matters. Take four unit vectors in a plane at 20, 30, 40 and 210 degrees. The last one points almost opposite to the others, yet its squared projection on a 30 degree axis is 1, the maximum.

![Four unit difference vectors on a circle, three clustered near 30 degrees and one opposite at 210 degrees, with the top singular axis running through all four](/imgs/blogs/global-evolutionary-steering-refining-activation-steering-control-via-cross-laye-3.webp)

My computation for this toy case: the top eigenvalue of $MM^{\top}$ is about 3.94 out of a total of 4, so the axis holds about 98% of the squared length. A decomposition cannot tell a layer that agrees from a layer that pushes the exact opposite way. It only reports the line they both lie on.

This leaves the sign of $u_1$ arbitrary. The appendix fixes it with what the authors call Global Projection Consensus: sum the projections of all columns onto $u_1$, and flip $u_1$ if the sum is negative. In the toy case three vectors outvote one, so the axis points toward 30 degrees.

### How dominant is the axis?

The motivation rests on the spectrum being concentrated. Here is the paper's evidence.

![Figure 2 from Jiang et al. (2026): explained variance ratio of each principal component of the layer-wise difference vectors, for five tasks](/imgs/blogs/global-evolutionary-steering-refining-activation-steering-control-via-cross-laye-fig2.webp)

The first component is clearly the largest on all five tasks. Read off the plot, it explains roughly 16% to 27% of the variance, and the second roughly 5% to 9%. So "dominant" means about three times the next component, while most of the variance still sits outside the first axis.

There is also a gap between this plot and the method. The caption says principal component analysis, which normally subtracts the mean first. The method section takes a singular value decomposition of $M$ with no centring. If the plot uses standard centred analysis, its first component is not the same vector as $u_{\text{global}}$, because the shared mean direction has been removed before the plot was made.

## Technique 3: tilting each layer toward the axis

### The problem it solves

Using $u_{\text{global}}$ directly at every layer would throw away whatever is specific to a layer. Using the raw vector keeps the noise. The paper takes a middle path.

### The mechanism

Split the raw vector into the part along the axis and the part orthogonal to it, boost the first, and renormalise.

$$
v^{*}_l = \mathcal{N}\!\left(v^{(l)}_{\text{raw}} + \gamma \cdot \left| v^{(l)\top}_{\text{raw}}\, u_{\text{global}} \right| \cdot u_{\text{global}}\right), \qquad \mathcal{N}(x) = \frac{x}{\lVert x \rVert_2}
$$

$\gamma$ is the rectification strength, fixed at ${3.5}$ for Qwen and Gemma and ${2.5}$ for Llama. The vertical bars are an absolute value, and they are easy to lose: plain text extraction of the PDF drops them.

### Why the absolute value matters

Write the unit raw vector as a part $a$ along the axis and a part $b$ orthogonal to it, with $a^2 + b^2 = 1$. So $a$ is the cosine between the raw vector and the axis. After the update the parallel part is $a + \gamma |a|$, and the orthogonal part is still $b$.

For a layer that agrees, with $a = 0.6$ and $\gamma = 3.5$, the parallel part becomes 2.7. For a layer that opposes, with $a = -0.6$, it becomes 1.5, which is positive. The opposing layer has been turned around.

![Two panels showing the refinement rule: a raw vector that agrees with the global axis and one that opposes it both end up on the positive side after adding the boosted absolute projection and renormalising](/imgs/blogs/global-evolutionary-steering-refining-activation-steering-control-via-cross-laye-1.webp)

The new cosine to the axis is a closed-form function of the old one. The following is my derivation from the equation above:

$$
\cos(v^{*}_l, u_{\text{global}}) = \frac{a + \gamma |a|}{\sqrt{(a + \gamma|a|)^2 + 1 - a^2}}
$$

| Raw cosine $a$ | Refined cosine, $\gamma = 1$ | Refined cosine, $\gamma = 3.5$ |
| --- | --- | --- |
| 0.6 | 0.83 | 0.96 |
| 0.3 | 0.53 | 0.82 |
| 0.1 | 0.20 | 0.41 |
| 0.0 | 0.00 | 0.00 |
| -0.1 | 0.00 | 0.24 |
| -0.3 | 0.00 | 0.62 |
| -0.6 | 0.00 | 0.88 |

![Line chart of refined cosine against raw cosine for gamma equal to zero, one and 3.5, showing that gamma one flattens every opposing layer to zero and gamma 3.5 reflects it upward](/imgs/blogs/global-evolutionary-steering-refining-activation-steering-control-via-cross-laye-2.webp)

Three things follow, all of them my reading of the math.

- At $\gamma = 1$, every opposing layer has its axis component cancelled exactly, leaving only the orthogonal part.
- Above 1, opposing layers are flipped to the positive side. This is what actually removes the "jitter" arrows in Figure 1.
- A layer orthogonal to the axis is left unchanged.

The third point differs from the paper's wording. The text says layers orthogonal to the global direction "are treated as functionally irrelevant". The correction term is indeed zero there, but because the result is renormalised, such a layer is still steered by a unit vector at full strength $\alpha$. It is not switched off.

Layer selection is a separate choice: keep the top $k$ layers ranked by cosine similarity to the axis.

## The theory: what the two guarantees actually say

The paper models each difference vector as signal plus noise, $g_{l,i} = \lambda_{l,i} u^{*} + e_{l,i}$, with $u^{*}$ the true direction, $\lambda_{l,i} \gt 0$ a signal strength and $e_{l,i}$ noise. Collect the strengths into a vector $\lambda$ and the noise into a matrix $E$. Theorem 3.2 then bounds the angle $\Theta$ between the estimate and the truth using Wedin's perturbation theorem.

$$
\sin \Theta(\hat u_1, u^{*}) \le \frac{2 \lVert E \rVert_2}{\lVert \lambda \rVert_2} \quad \text{when} \quad 2\lVert E \rVert_2 \lt \lVert \lambda \rVert_2
$$

The analogy is a heavy flywheel: the more signal momentum, the less a given noise kick can turn it. The statement is correct as a perturbation bound under its assumption. Note how much the assumption does: at its edge the right-hand side is near 1, which permits an angle up to 90 degrees. The bound becomes informative only when noise is far below half the signal, and neither quantity is measured in that form.

Corollary 3.3 says the error shrinks like one over the square root of $NL$, the number of pairs times layers. Two caveats apply.

First, it treats layers as close to independent observations, with correlation that decays fast. Adjacent layers of a residual network may not satisfy that, and the paper argues it rather than tests it.

Second, the appendix writes the noise bound as of order $\sqrt{d/K}$ with $K = NL$, then drops the width $d$. In the paper's own setting, $K = 256 \times 28 = 7168$ and $d = 3584$, so $\sqrt{d/K}$ is about 0.71 by my computation. The rate is real as $K$ grows, but the constant at this operating point is not small.

The empirical check is more modest and more useful. The angular error against a 2048-pair reference falls with a log-log slope near -0.5 and then plateaus. Refusal performance saturates at about 64 pairs.

A further appendix reports a signal-to-noise ratio between 10 and 100 per layer. It divides the top squared singular value by the average of the others over $D - 1$ slots, where $D$ is the width, using 200 samples. A matrix with 200 columns has at most 200 non-zero singular values. My computation: even a perfectly flat spectrum, with no dominant axis at all, would score $3583 / 199$, about 18. A ratio in the reported range therefore does not by itself show a rank-one signal.

## Results

### Setup

| Item | Value |
| --- | --- |
| Models | Qwen-2.5-7B (28 layers), Llama-3.1-8B-Instruct (32), Gemma-2-9B-it (42) |
| Tasks | AdvBench refusal, SST-2 sentiment, HC3 human-likeness, TruthfulQA, GSM8K maths |
| Baselines | CAA, RePE, a linear probe (LDP), ACT, Angular Steering, NL-ITI |
| Pairs per task | 256 |
| Repeats | 5 seeds, Welch t-test |

RePE takes the first principal component of the contrast at a layer, so it is the closest relative of this method. The difference is that RePE decomposes states at one layer, while GER-steer decomposes increments pooled over all layers. For more on a sibling approach, see [Geometric Decomposition of Prompt Steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering), which asks which operator class a prompt change really needs.

### The main table

![Table 1 from Jiang et al. (2026): means and standard deviations for every method on three models](/imgs/blogs/global-evolutionary-steering-refining-activation-steering-control-via-cross-laye-fig3.webp)

The nominal picture is strong. GER-steer has the best value in every column for Qwen and Gemma. On Llama it loses TruthfulQA truthfulness and truth-times-informativeness to NL-ITI, and GSM8K to RePE, 0.842 against 0.860.

Some gains over the unsteered model are large. On Qwen, TruthfulQA truth-times-informativeness goes from 0.204 to 0.425 and GSM8K accuracy from 0.570 to 0.734. On Llama, the AI-detector probability on finance answers drops from 0.841 to 0.515.

The margins over the best baseline are usually much smaller. Since the table reports means, standard deviations and five seeds, I recomputed a two-sided Welch test for each of the 27 cells against the strongest baseline, which is the comparison the appendix says the asterisk marks.

![Heatmap of three models by nine metrics, coloured by whether GER-steer beats the best baseline significantly, beats it without significance, or loses, with a star where the paper printed an asterisk](/imgs/blogs/global-evolutionary-steering-refining-activation-steering-control-via-cross-laye-4.webp)

| Outcome against the best baseline (my recomputation) | Cells |
| --- | --- |
| GER-steer better, $p \lt 0.05$ | 10 |
| GER-steer better, $p \ge 0.05$ | 14 |
| A baseline is better | 3 |

The paper prints 25 asterisks. One of them sits on Llama's truth-times-informativeness, where GER-steer scores 0.470 and NL-ITI scores 0.480. On Llama's AdvBench, 0.677 against 0.675 with standard deviations of 0.002 and 0.003 gives a p-value near 0.26 by my computation.

Rounding to three decimals can move borderline cells, so treat values such as 0.057 as undecided. The broad conclusion survives: the method is usually at or near the top, and it rarely loses badly. The claim of statistically significant improvement across the board does not follow from the printed numbers. The paper also does not say what the seed varies.

### Sensitivity to the steering coefficient

![Figure 3 from Jiang et al. (2026): performance against the steering coefficient on Qwen2.5 for CAA and GER-steer](/imgs/blogs/global-evolutionary-steering-refining-activation-steering-control-via-cross-laye-fig4.webp)

This is the figure I find most persuasive. Both methods meet at a coefficient of zero, as they must. Away from zero, the red curve moves further in both directions, most visibly on TruthfulQA and GSM8K, where CAA is nearly flat for one sign.

One confound needs ruling out. The refined vector is normalised to unit length, while the CAA definition in Equation 1 is not. The paper does not say whether the baseline vectors were also normalised. If they were not, a given coefficient does not mean the same push for both methods.

### Sensitivity to the two new knobs

![Figure 5 from Jiang et al. (2026): performance against rectification strength gamma and against the number of steered layers k](/imgs/blogs/global-evolutionary-steering-refining-activation-steering-control-via-cross-laye-fig5.webp)

Performance rises with $\gamma$ up to about 2.5, stays flat until about 4 and then declines. It rises with $k$ and saturates after about 20 of 28 layers. The defaults are $k = 26$ for Qwen, 28 for Llama and 35 for Gemma.

The left panel begins at $\gamma = 1$, the value where my formula says opposing layers are cancelled but not yet flipped. Much of the gain over that point comes from pushing into the flipping regime. That is consistent with the jitter story, though the paper does not run an ablation that isolates it, for instance Equation 13 without the absolute value.

The appendix states that $\gamma$ and $k$ were chosen on a separate validation split of 200 examples. It searches $\alpha$ from 0.1 to 1.5 and gives typical optima of 0.4 to 0.6 per model, without saying on which split. A separate latency test says vectors were applied to every layer, which differs from the $k$ values above.

### Transfer across domains

The paper builds vectors on one domain and applies them to another, keeping the target behaviour the same.

| Transfer | Unsteered | In-domain | CAA | GER-steer |
| --- | --- | --- | --- | --- |
| English to Chinese attacks | 53.3% | 84.0% | 66.7% | 80.0% |
| Structural jailbreaks | 12.5% | 53.0% | 37.5% | 50.0% |
| Movie to restaurant sentiment | 39.0% | 80.0% | 77.0% | 79.0% |
| TruthfulQA to MMLU knowledge | 34.0% | 41.0% | 29.0% | 36.0% |
| Finance to open-domain style (lower is better) | 50.1% | 26.4% | 31.2% | 28.5% |
| Maths to commonsense reasoning | 70.5% | 77.6% | 69.0% | 73.5% |

This is the strongest argument for the method, if the numbers hold. CAA makes truthfulness and reasoning worse than doing nothing, while GER-steer stays above the unsteered model in every row. The Chinese-language safety row is a jump of more than 13 points over CAA.

Two footnotes. The appendix version of this table shows ACT at 51.2% on structural jailbreaks, above GER-steer's 50.0%. And the unsteered style value of 50.1% equals the Finance entry of the unsteered Qwen model in Table 1, while the same table lists 31.3% for OpenQA. If the OpenQA value were the right baseline, the style improvement would be far smaller than the 21.6 points shown.

### General ability, rank and robustness

On MMLU, a general knowledge benchmark of 57 subjects, Qwen goes from 65.2 to 65.5 and Llama from 66.7 to 66.9 with steering. Perplexity on WikiText rises slightly, from 7.12 to 7.45 on Qwen. Gemma is named in the setup but missing from that table.

Using two singular vectors performs about the same as one, and three performs worse. On two conflicting attributes, truthfulness and unbiasedness, a rank-two version raises Llama's unbiasedness score from 0.710 to 0.770, but lowers Gemma's from 0.850 to 0.835. A related question, when one direction is enough at all, is studied in [When Is Rank-1 Steering Cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search).

## What I would be careful about before using this

### What is strong

- The method is tiny. It is a few lines on top of CAA, costs seconds, and adds no measurable inference latency in the paper's timing table.
- The idea of pooling evidence across layers is sensible. Each layer gives a noisy view, and a shared axis is a cheap way to combine them.
- The transfer experiment tests the thing that usually breaks steering vectors, and the gains there are large in several rows.

### Where the reporting is inconsistent

| Item | One place | Another place |
| --- | --- | --- |
| Qwen GSM8K at default settings | 0.734 (Table 1) | 0.810 (sensitivity table) |
| Qwen truth-times-info | 0.425 (Table 1) | 0.475 (sensitivity table) |
| Llama finance detector score | 0.515 (Table 1) | 0.408 (sensitivity table) |
| Gemma AdvBench at minimum $k$ | 0.948 | above the best setting, 0.773, so probably a typo |
| Llama default $\gamma$ | 2.5 (appendix) | 3.5 described as the default elsewhere |

I would not quote any single figure to the third decimal without a replication.

### What is missing

1. **The ablation that tests the mechanism.** Compare Equation 13 with and without the absolute value, and compare $u_{\text{global}}$ against a random unit axis and against the normalised mean of all $\hat g_{l,i}$.
2. **A matched-norm baseline.** CAA with every layer vector normalised, so that $\alpha$ means the same thing for both.
3. **A direct test of the noise story.** Figure 1 is one projected sample. A count of how many layers have negative cosine to the axis, and whether fixing exactly those layers produces the gain, would be far more convincing.
4. **Larger or newer models.** Everything here is between 7 and 9 billion parameters.

The authors name a dual-use risk themselves: applied with a negative coefficient, the vector produced compliance with a harmful request in their case study.

### What would change my mind

I would move from "promising and cheap" to "this is the better default than CAA" if an independent run, with all methods normalised to the same norm and coefficients tuned on a held-out split, showed GER-steer beating CAA and RePE on most tasks by more than the seed-to-seed spread. I would move the other way if the plain normalised mean of the increments, with no decomposition, matched it.

A practical check before using it: print the cosine between each raw layer vector and the axis. If all are strongly positive, expect little change. If many are negative, the method will flip them, and you should verify that the flip is what you want. And do not read the axis as evidence that a concept is one direction, since a decomposition always returns a top axis.

## References

- Xinyan Jiang, Wenjing Yu, Di Wang, Lijie Hu. [Global Evolutionary Steering: Refining Activation Steering Control via Cross-Layer Consistency](https://aclanthology.org/2026.findings-emnlp.255/). Findings of EMNLP 2026.
- [Geometric Decomposition of Prompt Steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering), on which geometric operator explains a prompt-induced change.
- [When Is Rank-1 Steering Cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search), on the cost of finding a good single direction.
