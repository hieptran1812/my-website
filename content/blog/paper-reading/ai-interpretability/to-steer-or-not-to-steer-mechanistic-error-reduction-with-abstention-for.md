---
title: "To Steer or Not to Steer: MERA Steers Only When a Probe Predicts an Error"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How MERA turns a linear error probe into a closed-form, per-input steering strength, why its calibration step so often abstains, and what the printed equations and tables get wrong."
tags: ["paper-reading", "activation-steering", "mechanistic-interpretability", "linear-probes", "abstention", "calibration", "language-models", "icml-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "To Steer or Not to Steer? Mechanistic Error Reduction with Abstention for Language Models"
  authors: "Anna Hedström, Salim I. Amoukou, Tom Bewley, Saumitra Mishra, Manuela Veloso"
  venue: "ICML 2025 (PMLR 267)"
  url: "https://proceedings.mlr.press/v267/hedstrom25a.html"
---

> [!tldr]
> - **Claim.** A steering vector should not be applied with one fixed strength. How hard you push should depend on how likely the model is to be wrong on this input, and sometimes the right push is none.
> - **Method.** MERA (Mechanistic Error Reduction with Abstention) trains a linear probe that predicts the model's error from a hidden state, solves for the smallest edit that brings the predicted error down to a threshold, and picks that threshold on held-out data with a statistical safety margin.
> - **Headline.** On five classification tasks and six small models, the paper reports gains in a steering score of up to +0.87, and far fewer harmful outcomes than contrastive or logistic-probe steering.
> - **Catch.** Many cells are exactly zero because MERA abstained. The printed strength formula has a sign error, a few table entries disagree with each other, and several large gains land close to what a majority-class guesser would score.

I read the PMLR camera-ready version of the paper. Where a number is my own arithmetic rather than something the authors print, I say so.

## The problem: one strength does not fit every input

Suppose a small model is asked to label a text message as spam or ham, and it keeps getting a certain kind of message wrong. You cannot retrain it, but you can reach into the middle of the network while it runs and nudge its internal state.

This is **activation steering**, also called representation engineering. A transformer layer passes along a vector for each token, called the **residual stream**. You add a direction $v$ to it, scaled by a number $\lambda$:

$$
\tilde{h}^{(\ell)}_i(x) = h^{(\ell)}_i(x) + \lambda \, v^{(\ell)}_i(x)
$$

Here $x$ is the input prompt, $h^{(\ell)}_i(x)$ is the hidden vector at layer $\ell$ and token position $i$, $v$ is the steering direction, $\lambda$ is the strength, and the tilde marks the edited state.

The popular way to find $v$ is **difference-in-means**, also called contrastive steering. Collect states from examples with a property and without it, average each group, and subtract. In this paper's error setting, the positive group is the examples the model got wrong.

That leaves $\lambda$. Most work picks it by sweeping values and keeping the best one. The same number is then used for every input.

A single number fails in two opposite ways. On a badly wrong input it may be too weak to change the answer, which the authors call **understeering**. On an input the model already handles, it may push a correct answer into a wrong one, which they call **oversteering**.

![Figure 1 of Hedström et al. (ICML 2025): left, fixed-strength steering understeers some high-error points and oversteers low-error points; right, MERA pushes high-error points to a calibrated threshold line and leaves or abstains on the rest](/imgs/blogs/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for-fig1.webp)

*Figure 1 of the paper. Left: one fixed push for every point. Right: a push that depends on where the point sits relative to a calibrated threshold, with abstention as a possible outcome.*

The analogy I find useful is a thermostat against a heater with a single switch. The switch adds the same heat to a cold room and a warm one. The thermostat reads the temperature, heats in proportion to the shortfall, and stays off when the room is already at the set point.

MERA is the thermostat. It needs a thermometer (a probe that estimates error), a rule that converts a reading into a push, and a way to choose the set point.

## The setup and the notation

The paper works only on supervised tasks where the right answer is one token from a small label set. That keeps the notion of error crisp. The model produces a probability for each valid label, renormalised over the label set $Y$:

$$
\hat{y} = \arg\max_{y \in Y} a_{k,\mathrm{idx}(y)}, \qquad \mathrm{prob}_{\hat{y}} = \frac{a_{k,\mathrm{idx}(\hat{y})}}{\sum_{y \in Y} a_{k,\mathrm{idx}(y)}}
$$

In words: $a$ is the model's output distribution, $k$ is the token position where the answer is read, and $\mathrm{idx}(y)$ is the vocabulary index of label $y$. The **error** is $E(a) = 1 - \mathrm{prob}_y$, where $y$ is the true label, so it lives between zero and one. Accuracy is just whether $\hat{y}$ equals $y$.

The paper compares two choices for $k$:

- **last**: the final token of the prompt, the usual choice in steering work.
- **exact**: the first generated token that matches any valid label, borrowed from [Orgad and colleagues' work on hallucination probes](https://arxiv.org/abs/2410.02707).

## Technique 1: a linear probe that predicts the error

### The problem it solves

To push harder on riskier inputs, you need a per-input estimate of risk before you have the true label. A probe supplies it.

### The mechanism

For each layer, the authors fit a linear model on cached hidden states to predict the continuous error:

$$
\hat{p}(h) = w^\top h
$$

The symbols: $h \in \mathbb{R}^d$ is the hidden state at one layer, $w \in \mathbb{R}^d$ is the learned weight vector, and $\hat{p}(h)$ is the predicted error. There is no bias term. They train with Lasso (L1) regularisation at several strengths, plus an unregularised fit, and keep the model with the lowest root mean squared error (RMSE) on a 30 percent validation split.

Notice that this is regression on the error itself, not classification of right versus wrong. The weights $w$ then do double duty. They tell you how risky a state is, and they tell you which direction in activation space raises that risk fastest.

### Which state should the probe read

Before building the method, the paper asks two practical questions. Should the probe read the last prompt token or the exact answer token? And should it read raw activations, or features from a **sparse autoencoder** (SAE)?

An SAE is a small network trained to rewrite a hidden vector as a very wide, mostly zero feature vector. The hope is that each active feature is more meaningful than a raw coordinate. The paper uses the pretrained Gemma Scope SAEs for the Gemma models.

![Figure 2 of Hedström et al.: RMSE of linear error probes across layers for Llama, Gemma and Qwen instruction-tuned models, comparing last-token and exact-token positions, and raw activations with sparse features](/imgs/blogs/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for-fig3.webp)

*Figure 2 of the paper. Probe RMSE by layer (lower is better). The dashed exact-position curves sit at or below the solid last-position curves for Llama and Gemma. In the third panel, sparse features bring no visible advantage.*

The exact position does at least as well as the last position in most families, notably Llama and Gemma, so the authors train the probe there. Sparse features give no consistent gain, and since they cost extra compute, MERA uses raw activations.

That second finding is worth a pause. It agrees with a line of recent sparse-probing studies that SAE features often fail to beat raw activations on downstream tasks. It is also narrow evidence: one SAE release and RMSE on a single target.

## Technique 2: the smallest push that reaches the threshold

### The problem it solves

You now have a predicted error. You want to move the state so the prediction drops to an acceptable level $\alpha$, while changing the state as little as possible.

### The mechanism

The authors state this as a constrained optimisation:

$$
\min_v \; \lVert v \rVert_2^2 \quad \text{subject to} \quad \hat{p}(h + v) \le \alpha
$$

Here $v$ is the edit to apply, $\lVert v \rVert_2^2$ is its squared length, and $\alpha \in (0,1)$ is the target error level. For a linear probe this has a closed form. If $w^\top h \le \alpha$, do nothing. Otherwise:

$$
v^\star = \frac{\alpha - w^\top h}{\lVert w \rVert_2^2} \, w
$$

The geometry is simple. All states with the same predicted error lie on a flat surface perpendicular to $w$. If a state is above the threshold surface, drop it straight along $w$ until it lands on the surface. Straight down is the shortest route, which is why the solution is a multiple of $w$.

![Two panels of an activation plane: a fixed shift leaves a high-error point above the threshold line and needlessly moves a low-error point, while MERA moves only the high-error point exactly onto the line](/imgs/blogs/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for-1.webp)

*A two-dimensional illustration (author-drawn). The line marks predicted error 0.3. A fixed push both undershoots and disturbs a good input, while the MERA edit lands on the line or does nothing.*

### A worked example

These numbers are mine, chosen to be checkable by hand. Let $w = (0.5, 0.5)$, so $\lVert w \rVert_2^2 = 0.5$. Set $\alpha = 0.3$.

| Input state $h$ | Predicted error $w^\top h$ | Coefficient on $w$ | New state | New prediction |
| --- | --- | --- | --- | --- |
| (1.0, 0.6) | 0.8 | (0.3 - 0.8) / 0.5 = -1.0 | (0.5, 0.1) | 0.3 |
| (0.2, 0.2) | 0.2 | none, below threshold | (0.2, 0.2) | 0.2 |

The risky state moves a long way and lands exactly on the target. The safe state is untouched. Had the probe read 0.4, the coefficient would have been only -0.2, a push five times smaller. This is the whole idea of adaptive strength.

### A sign error in the printed formula

The paper rewrites the same solution as $v^\star = \lambda^\star w$, and its Equation 7 prints the scalar as

$$
\lambda^\star = \max\left(0, \; \frac{\alpha - w^\top h}{\lVert w \rVert_2^2}\right)
$$

This cannot be right. Whenever steering is needed, $w^\top h$ exceeds $\alpha$, so the fraction is negative and the max returns zero. As printed, the method would never steer. Equation 6, two lines above, gives the correct negative coefficient. The intended form is a minimum with zero, or a negated fraction applied against $w$.

The sigmoid extension in Equation 8 has a related slip. It prints $\mathrm{logit}(\alpha) - \hat{p}(h)$, mixing a log-odds with a probability, where the constraint it derives needs $\mathrm{logit}(\alpha) - w^\top h$. Neither slip necessarily affects the code, which I have not seen, but anyone re-implementing from the text should use Equation 6.

### Where the edit is applied

The push is computed with each layer's own probe and applied at every layer and every token position. The paper's ablation (Appendix A.6.4) compares this against steering only generated tokens and against steering only the single best layer. It reports that the all-layers, all-tokens version is consistently stronger.

![Figure 14 of Hedström et al.: grouped bars of mean accuracy change for steering methods under four application strategies, with the MERA variants showing the largest gains](/imgs/blogs/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for-fig5.webp)

*Figure 14 of the paper. Mean accuracy change by token and layer strategy, averaged over models and all datasets except MMLU professional.*

Editing every layer is a large intervention. Each probe reads a state already changed by earlier edits, so the chain of corrections is not the same as solving one problem once. The paper does not analyse that interaction.

## Technique 3: calibrate the threshold, or abstain

### The problem it solves

The closed form turns a threshold into a push. It says nothing about which threshold is good, or whether any is. A probe can be weak, and a confident push along a bad direction hurts.

### The mechanism

MERA holds out a **calibration set**, separate from probe training. It tries ten candidate thresholds spread over the unit interval. For each one, it steers the calibration inputs and measures the accuracy change $\Delta_{\mathrm{cal}}(\alpha)$ against the unsteered model.

A candidate counts only if its gain clears a margin:

$$
\alpha_{\mathrm{valid}} = \{\alpha : \Delta_{\mathrm{cal}}(\alpha) > \epsilon + b(\delta, K, N)\}, \qquad b = \sqrt{\frac{\log(2K/\delta)}{2N}}
$$

The symbols: $\epsilon$ is the smallest gain worth having (they set it to zero), $\delta$ is the failure probability they tolerate (0.01 in the main tables), $K$ is the number of candidate thresholds, and $N$ is the number of calibration examples. Among the valid ones, MERA picks the threshold with the largest gain. If none is valid, it sets the push to zero everywhere. That is **global abstention**.

The margin $b$ is **Hoeffding's inequality** with a **Bonferroni correction**. Hoeffding bounds how far an average of bounded numbers can drift from its true value by chance. Bonferroni splits the allowed failure probability across all ten candidates, so that trying many thresholds does not let a lucky one sneak through.

![Figure 3 of Hedström et al.: the three MERA stages, caching activations and errors, training error estimators, and calibrating the steering threshold, followed by inference where some token positions are steered and others are abstained](/imgs/blogs/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for-fig2.webp)

*Figure 3 of the paper. Cache activations and errors, train the probes, calibrate the threshold. At inference time, each position is either steered to the threshold or left alone.*

### A worked example of the choice

The gains below are illustrative, not from the paper. With $N = 250$, $K = 10$ and $\delta = 0.01$, my computation of the margin is $\sqrt{\log(2000)/500} \approx 0.123$.

![Illustrative bar chart of calibration accuracy gain across ten thresholds, with a horizontal line at 0.123: only thresholds 0.3, 0.4 and 0.5 clear it and 0.4 is chosen](/imgs/blogs/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for-3.webp)

*Illustrative numbers (author-drawn). Only bars above the margin are eligible. If none clears it, MERA abstains.*

Three thresholds clear the line and the best of them wins. A threshold of 0.2 with a gain of 0.04 looks positive but is rejected, because a gain that small on 250 examples could be noise. A threshold of 0.1 that loses accuracy is rejected for the obvious reason.

### How strict the margin is

The margin is large. This table is my own computation from the paper's formula with $K = 10$ and $\delta = 0.01$.

| Calibration examples $N$ | Required accuracy gain |
| --- | --- |
| 100 | 0.195 |
| 210 (MMLU) | 0.135 |
| 250 (other tasks) | 0.123 |
| 1,000 | 0.062 |
| 5,000 | 0.028 |

![A falling curve of the minimum calibration gain against the number of calibration examples, with the points for 210 and 250 examples marked at about 0.135 and 0.123](/imgs/blogs/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for-2.webp)

*Author-computed from the paper's margin formula. With a few hundred examples, a method must gain more than ten accuracy points before MERA will act.*

This explains much of what the results show. A real gain of five points will usually be refused at this sample size. The abstention is safe, but it also leaves real improvements on the table. The authors mention a less conservative alternative: choose the threshold on one half of the calibration data and verify it on the other.

The margin is also arguably too small for the quantity it bounds. Hoeffding for a single accuracy assumes values between zero and one. A paired accuracy change per example lies between minus one and one, a range twice as wide, which would roughly double the margin to about 0.247 at $N = 250$ (my computation).

### What the guarantee says

The paper states that $P(\Delta_{\mathrm{cal}}(\alpha^\star) > \epsilon) \ge 1 - \delta$. Read literally, this concerns the calibration change, which exceeds the margin by construction for any selected threshold. The useful statement is about the true change on new data from the same distribution, which is what the appendix argument is aiming at. It holds only under independent, identically distributed samples. A shift between calibration data and deployment voids it.

## The evaluation metric

Raw accuracy differences mislead when baselines differ. The paper uses a **Steering Performance Impact** score (SPI) in the spirit of weak-to-strong recovery metrics:

$$
\mathrm{SPI} = \begin{cases} \dfrac{\tilde{A} - A}{1 - A} & \text{if } \tilde{A} > A \\[2mm] \dfrac{\tilde{A} - A}{A} & \text{otherwise} \end{cases}
$$

Here $A$ is the unsteered test accuracy and $\tilde{A}$ the steered one. A gain is measured as a share of the headroom left, a loss as a share of what you had. One means a perfect score was reached, minus one means everything was lost, and zero means no change.

The asymmetry matters when reading tables. A model at 9 percent accuracy that drops by nine points scores -1.0. A model at 90 percent that rises by nine points scores +0.9.

## Results

### The setup

Six models: base and instruction-tuned versions of a 1B Llama, Gemma 2 2B and Qwen 2.5 3B. Five tasks: SMS spam, a financial yes/no set, financial sentiment (three classes), and two subsets of MMLU multiple choice (high school and professional). Each task has 2,600 to 3,000 training examples and 210 to 250 each for calibration and test.

The baselines are a prompt suffix ("Think before you answer."), contrastive difference-in-means with 50, 100 or 200 examples per side, and two probe directions used with no optimisation: the error probe and a logistic probe on correctness. MERA can also be wrapped around the baselines, using their direction in place of $w$.

![Figure 4 of Hedström et al.: bar charts of Steering Performance Impact by model and by dataset for seven steering methods, and a line chart of error percentiles](/imgs/blogs/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for-fig4.webp)

*Figure 4 of the paper, drawn at the looser setting of delta equals 0.05. MERA variants sit at or above zero in most groups, while unwrapped baselines often go negative.*

The aggregate picture is that MERA sits above zero and the baselines scatter around it, with the logistic probe dipping far below.

### The full table as a heatmap

Averages hide how often nothing happens. Here is the MERA row of the paper's Table 1 (delta equals 0.01), redrawn.

![Two heatmaps of MERA's steering score across five tasks and six models, for the last and exact token positions, with many grey zero cells and strong cells on spam, yes/no and sentiment](/imgs/blogs/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for-4.webp)

*Table 1 of the paper, MERA rows only, redrawn by the author. Grey cells are zero.*

Of the 60 cells, 34 are zero, 24 are positive and 2 are slightly negative at -0.01 (my count). The wins concentrate where the baseline was poor and the label set small: spam and yes/no. The two MMLU sets barely move.

The headline improvements the authors quote are all real entries in the table:

| Comparison | Before | After wrapping in MERA |
| --- | --- | --- |
| Llama base, contrastive (100 pairs), yes/no | -0.05 | +0.52 |
| Qwen base, contrastive (100 pairs), MMLU high school | -0.09 | +0.21 |
| Logistic probe on failing cells | strongly negative | 0.00 (abstains) |

The third row is the clearest demonstration of value. Where the logistic-probe baseline degrades a model badly, the calibrated wrapper refuses to act. The paper also reports that base models benefit more than instruction-tuned ones, and the table bears that out mainly for yes/no and spam.

### What steering actually changes

The paper's transition matrices count how answers move between wrong and right. MERA produces more wrong-to-right flips and fewer right-to-wrong flips than the baselines. That is the outcome a selective method should produce. It does not produce zero right-to-wrong flips, and the guarantee never claimed that for individual inputs.

## Critique: where I would push back

**The gains may be close to majority-class guessing.** The unsteered numbers are unusually low. Llama base reaches 12.8 percent on a two-class spam task with the last-token readout, and 33.6 percent on yes/no. Adding MERA's reported accuracy changes gives, by my arithmetic, 88.8 percent on spam and 68.6 percent on yes/no. The stated class shares are 86.4 percent for the majority spam label and 67.5 percent for "No". Always answering the majority class would score about the same. The paper reports no balanced accuracy or per-class breakdown, so I cannot tell a better classifier from a fixed preference for one label.

**Very low baselines inflate the score.** Sentiment has three classes, yet one model starts at 5.6 percent accuracy. That is far below chance and suggests the label parsing often fails at that position. Fixing a parsing artefact with steering would look like a large win.

**The tables disagree with each other in places.** Table 5 gives raw accuracy changes for the same runs as Table 1. A negative change should give a negative SPI. In the yes/no rows, Gemma base (exact) shows -0.04 in Table 5 but 0.00 in Table 1, and Qwen instruction-tuned (exact) shows -0.02 against 0.00. In Table 1, the sentiment row for contrastive steering with 200 pairs is identical to the yes/no row, although Table 5 gives very different values for the two. For MMLU professional, the logistic and error-probe baseline rows are identical in both tables.

**The setup tables have errors.** The text names Llama 3.2 1B, while the result tables say Llama 3.1. Table 3 labels the untuned checkpoint "IT" and the instruction-tuned one "BASE". The spam class shares in Table 2 appear swapped, since the public SMS spam collection is mostly ham. Table 4 lists both zero accuracy and zero error for one Gemma cell, which cannot both hold.

**Small calibration sets make calibration fragile.** Table 5 shows several non-zero MERA test changes of only one to five points, although calibration needed more than twelve points to act. A gap that large between calibration and test is possible but larger than I would expect from sampling noise at this size. Releasing the chosen thresholds and calibration gains would settle it.

**Scope is narrow.** Everything is single-token classification with 1B to 3B models and a linear probe. The authors say so. Nothing here tests free-form generation, long reasoning, or whether steering harms unrelated abilities, which they list as an open risk.

**What would change my mind.** I would be convinced the method improves the model rather than its label bias if MERA still gained on a class-balanced test set, reporting per-class accuracy, against a baseline of simply adding a calibrated logit bias to each label. A logit bias is cheap, uses the same calibration data, and can reach majority-class behaviour. If MERA beat it by several points, the activation-space story would be much stronger.

## Where this fits

Gating a steering vector with a probe is becoming a common pattern. [FairSteer](/blog/paper-reading/ai-interpretability/fairsteer-inference-time-debiasing-for-llms-with-dynamic-activation-steering) uses a logistic probe to decide whether to add a debiasing vector at one layer, but keeps a fixed strength when it fires. MERA replaces that on-off switch with a continuous push sized to the predicted error.

For related steering designs, see [kernelized activation steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering), which relaxes the single linear direction, and the study of [linear probes reading task format instead of the intended property](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta), which is a useful warning for any probe-gated method.

## What to take away

1. **Make strength a function of risk.** If you already have a probe that estimates error, the minimum-norm edit is one line of algebra.
2. **Gate the whole intervention with held-out evidence.** A refusal to act is a legitimate output, and it protects you from bad directions.
3. **Compute your margin before you run.** At a few hundred examples, the bar is above ten accuracy points. Decide whether that is what you want.
4. **Check the trivial baselines.** A majority-class guess and a per-label logit bias should sit next to every steering table.
5. **Re-derive equations before coding them.** Here the printed scalar form would silently disable the method.

I would use MERA's structure (probe, closed-form strength, calibrated abstention) and keep a skeptical eye on the size of the reported gains until they are shown on balanced data.

## References

- Anna Hedström, Salim I. Amoukou, Tom Bewley, Saumitra Mishra, Manuela Veloso. *To Steer or Not to Steer? Mechanistic Error Reduction with Abstention for Language Models.* ICML 2025, PMLR 267. [https://proceedings.mlr.press/v267/hedstrom25a.html](https://proceedings.mlr.press/v267/hedstrom25a.html), preprint [arXiv:2510.13290](https://arxiv.org/abs/2510.13290).
- Nina Rimsky et al. *Steering Llama 2 via Contrastive Activation Addition.* ACL 2024.
- Hadas Orgad et al. *LLMs Know More Than They Show.* 2024. [arXiv:2410.02707](https://arxiv.org/abs/2410.02707).
- Tom Lieberum et al. *Gemma Scope: Open Sparse Autoencoders Everywhere All at Once on Gemma 2.* 2024.
