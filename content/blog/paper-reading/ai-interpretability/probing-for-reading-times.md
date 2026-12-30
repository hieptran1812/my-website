---
title: "Probing for Reading Times: do language model hidden states predict where human eyes linger?"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "A close reading of the ACL 2026 paper that regresses eye-tracking durations on every layer of a language model, beats surprisal in early-pass measures for English, and leaves several questions open."
tags: ["paper-reading", "interpretability", "probing", "psycholinguistics", "surprisal", "eye-tracking", "logit-lens", "language-models", "acl-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Probing for Reading Times"
  authors: "Eleftheria Tsipidi, Samuel Kiegeland, Francesco Ignazio Re, Tianyang Xu, Mario Giulianelli, Karolina Stańczak, Ryan Cotterell"
  venue: "ACL 2026 (Long Papers)"
  url: "https://aclanthology.org/2026.acl-long.575/"
---

> [!tldr]
> - **The question.** Probing shows that language model hidden states encode grammar and meaning. Do they also encode how long a human reader will look at each word?
> - **The method.** Fit a regularized linear regression from each layer's hidden vector to eye-tracking durations, on two corpora and five languages, and compare it with three one-number predictors: surprisal, information value and logit-lens surprisal.
> - **The headline.** In English, early layers beat surprisal on first fixation and gaze duration. On total reading time, scalar surprisal (or its logit-lens cousin) is usually as good or better.
> - **The surprise.** The pattern is much weaker outside English. In Turkish the full hidden vector never beats surprisal.
> - **The catch.** The winning layer is picked from 24 candidates using the same cross-validation folds that are reported, and the margins are small compared with the fold-to-fold spread.

This analysis is based on the published ACL Anthology version (25 pages, including appendices). I also read the authors' released code at commit `e4f26f5`, and I say so wherever a detail comes from the code and not from the paper.

## Why reading times are a probing target

An eye tracker records where a reader's gaze rests and for how long. The durations are not uniform. Readers glide over "of" and stall on an unexpected word, so the time spent on a word is a noisy window into the effort of processing it.

For two decades the best-known model-based predictor of that effort has been **surprisal**: the negative log probability of a word given what came before. If a language model says a word was unlikely, readers tend to look at it longer. The effect is small per word but very consistent.

Surprisal has an odd property, though. A model such as mGPT carries a 2048-number vector at each of 24 layers, and surprisal reduces all of that to a single number computed from the final output. The paper asks what is lost in that reduction.

![One word, three ways of squeezing its hidden vectors into a number, and one way of keeping the whole vector](/imgs/blogs/probing-for-reading-times-1.webp)

The setup is ordinary **probing**: freeze a model, take its internal vectors, and train a simple linear model to read a property out of them. Most probing work reads out properties of the text itself, such as part of speech or syntax. Here the target is a property of the person reading the text.

### The three reading-time measures

The paper predicts three durations, all in milliseconds. They differ in which stage of reading they capture.

| Measure | What is summed | Stage it is taken to reflect |
|---|---|---|
| First fixation duration (FFD) | The first fixation on the word, during first-pass reading | Early: recognising letters and sounds |
| Gaze duration (GD) | All consecutive fixations before the eyes first leave the word | Early: lexical access |
| Total reading time (TRT) | Every fixation on the word, including later re-reading | Late: integrating the word with the sentence |

FFD and GD are called early-pass measures. TRT is a late-pass measure, because it includes regressions, the backward jumps readers make when something does not fit.

### A picture of the task

The paper's first figure shows one sentence fragment with its real gaze durations and three model predictions. The y-axis is milliseconds and the x-axis is the words in order.

![Figure 1 from Tsipidi et al. (ACL 2026): true gaze duration on a MECO excerpt against predictions from the baseline, surprisal, and layer 5 representations plus surprisal](/imgs/blogs/probing-for-reading-times-fig1.webp)

The black line is the human data. It spikes on "presided", "beginning" and "conflict", and the predictions follow with smaller amplitude. All three models miss the deep dip on "and", which tells you how much variance is left unexplained.

## The four predictors, from intuition to math

Every predictor feeds the same linear regression. What differs is the column or columns it adds to a small set of control features.

### The controls every model gets

The paper says it controls for "standard psycholinguistic factors" without listing them in the text. The released cross-validation scripts name four: the length and frequency of the current word, and the length and frequency of the previous word, plus a constant.

This is the **baseline** model. Long, rare words take longer to read for reasons that have nothing to do with prediction, so any predictor has to add something on top of these.

### Surprisal

**The problem.** We want one number that says how unexpected a word was. **The analogy:** a weather forecast that gave rain a 1% chance has been more thoroughly wrong than one that gave it 40%, and you react more.

**The mechanism.** A language model outputs a probability for the next word, and we take the negative log:

$$
s(u_t, u_{<t}) = -\log p(u_t \mid u_{<t})
$$

Here $u_t$ is the word at position $t$, $u_{<t}$ is everything before it, and $p$ is the model, standing in for the reader's own expectations. A word split into several tokens gets the sum of its token surprisals.

**A tiny example.** With natural logs, a word the model gave probability 0.5 has surprisal of about 0.69, and one with probability 0.01 has about 4.61. The theory predicts reading time rises in a straight line with this value.

**When it fails.** The paper notes that bigger models, which predict text better, often fit reading times worse. A single probability may also miss difficulty that is structural rather than predictive.

### Information value

**The problem.** Two words can be equally improbable while differing a lot in how far they are from what was expected. "Coffee" in place of "tea" is a small miss, and "gravel" in place of "tea" is a big one.

**The mechanism.** Sample alternative next words from the model, then measure how far the real word's representation is from each:

$$
v(u_t, u_{<t}) = \mathbb{E}_{u \sim p(\cdot \mid u_{<t})}\left[ d(u_t, u) \right]
$$

Here $u$ is a sampled alternative and $d$ is the cosine distance between the layer-$\ell$ representations of the two continuations. The paper estimates the expectation with $k = 50$ samples, generating each continuation until a word ends or 3 tokens have been produced.

**When it fails.** It still ends up as one number per word and layer, so it can only report how far, not in which direction.

### Logit-lens surprisal

**The problem.** Surprisal reads only the last layer. What would the model have predicted halfway through?

**The mechanism.** The [logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens) takes the hidden vector at an earlier layer and pushes it through the model's own output head:

$$
q^{\ell}(\cdot \mid u_{<t}) = \mathrm{softmax}\left( W h^{\ell} + b \right), \qquad s^{\ell}_{\mathrm{LL}} = -\log q^{\ell}(u_t \mid u_{<t})
$$

$h^{\ell}$ is the layer-$\ell$ hidden vector, $W$ is the output matrix (vocabulary size by $D$) and $b$ is the output bias. The paper's text says the final layer normalization is also applied before this projection.

**When it fails.** The output head was trained to decode only the last layer. At earlier layers the information may be present but not in a form that $W$ can read.

### The full representation

**The idea.** Skip the squeezing. Hand the regression all $D$ numbers of the hidden vector and let it choose which directions matter.

A word often spans several tokens, so the paper averages their vectors:

$$
h^{\ell}(u_{<t}u_t) = \frac{1}{n_t} \sum_{k=M-n_t+1}^{M} h^{\ell}\big(\varphi(u_{<t}u_t)_{\le k}\big)
$$

$\varphi$ turns the word string into tokens, $M$ is the number of tokens in the prefix including this word, and $n_t$ is the number of tokens belonging to the word. For mGPT, $D = 2048$ and $\ell$ runs from 1 to 24. For the English-only GPT-2 Small and the Turkish cosmosGPT, $D = 768$ and $\ell$ runs from 1 to 12.

## How the probe is fitted and scored

The prediction is a plain weighted sum:

$$
\hat r(u_t, u_{<t}) = x(u_t, u_{<t})^{\top} \beta
$$

$x$ is the column of features for that word, $\beta$ is the weight vector, and $\hat r$ is the predicted duration in milliseconds. Reading times are averaged across participants, and they are not log-transformed or z-scored.

With 2048 features and only a few thousand words, ordinary least squares would fit noise. So the paper also tries ridge regression, which adds $\lambda \lVert \beta \rVert_2^2$ to the squared error and shrinks all weights, and LASSO, which adds $\lambda \lVert \beta \rVert_1$ and pushes many weights to exactly zero. It picks among the three, and picks $\lambda$ between 0.001 and 10, on a held-out tuning set.

The toy example below uses invented numbers to show what the probe computes. Real vectors have 2048 entries instead of 3.

![Toy probe with invented weights on three words, showing predicted and actual gaze duration and the squared error](/imgs/blogs/probing-for-reading-times-2.webp)

### Cross-validation and the quantity in the tables

The tuning documents (5 in Provo, 2 in MECO) are removed, and the rest goes through 10-fold cross-validation. The released code splits by document, so no passage appears in both training and validation. That is the right choice, and it rules out the most obvious leak.

It also has a consequence the paper does not spell out. MECO has 12 passages per language, so after removing 2 for tuning, each of the 10 validation folds is a single passage (my count, from the paper's corpus description).

Each fold is scored by mean squared error, and the tables report the change relative to the baseline:

$$
\Delta_{\mathrm{MSE}} = \mathrm{MSE}_{\text{model}} - \mathrm{MSE}_{\text{baseline}}
$$

**Negative is better.** Watch out here, because several table captions say "baseline minus target", which would flip the sign. The numbers agree with Figure 2 only under the formula above, and the released notebook computes model minus baseline, so the captions are wrong.

### The two corpora

- **Provo:** 84 native English speakers reading 55 short passages of fiction and nonfiction.
- **MECO:** native speakers reading 12 Wikipedia-style passages per language. The paper uses the English, Greek, Hebrew, Russian and Turkish parts.

The main results use mGPT, a 1.3B-parameter multilingual model, so one model covers all five languages.

## Results: the layer curves

Figure 2 is the core of the paper. Each panel plots validation error against layer number for one language and one measure. The black dashed line is the baseline, the red dashed line is surprisal, blue is the full representation, green is information value and orange is logit lens.

![Figure 2 from Tsipidi et al. (ACL 2026): validation MSE across the 24 layers of mGPT for every predictor, measure and language](/imgs/blogs/probing-for-reading-times-fig2.webp)

The blue curve has a characteristic shape. It is lowest in the early layers, climbs through the middle and drops again at layer 24. In the first fixation column it sits above the black baseline for much of the network, which means that adding a middle-layer vector made predictions worse than using word length and frequency alone.

That is a regularization and sample-size story as much as a representation story. A 2048-dimensional block that carries no usable signal still has 2048 weights that can fit noise. The green and orange curves are single numbers, so they cannot overfit that way, and they move far less across layers.

To read the scale, note that the English Provo baseline is about 430 for FFD, 1600 for GD and 3500 for TRT (read off Figure 2, in squared milliseconds). The best representation layer lowers these by roughly 4%, 4% and 6%, which is my arithmetic from Table 1. These predictors improve an already decent baseline by a few percent.

## Results: the best layer for each cell

Table 1 keeps only the best layer for each predictor, with the standard deviation across folds as a subscript.

![Table 1 from Tsipidi et al. (ACL 2026): change in cross-validated MSE for surprisal, representations, information value and logit-lens surprisal, with the best layer in parentheses](/imgs/blogs/probing-for-reading-times-fig3.webp)

Across the 18 dataset and measure rows, the bold winner is logit-lens surprisal 8 times, the full representation 7 times, surprisal twice and information value once (my count). The representation beats final-layer surprisal in 9 of 18 rows, and in 7 of the 12 early-pass rows.

### The English result

This is where the headline holds cleanly.

| Dataset, measure | Surprisal | Best representation | Layer |
|---|---|---|---|
| Provo, FFD | -2.28 | -17.92 | 2 |
| Provo, GD | -39.96 | -57.21 | 2 |
| Provo, TRT | -290.61 | -198.09 | 2 |
| MECO English, FFD | -11.09 | -27.74 | 2 |
| MECO English, GD | -50.98 | -139.92 | 5 |
| MECO English, TRT | -605.14 | -914.85 | 3 |

In five of six English rows the early-layer vector wins, and Provo total reading time is the exception. Note that MECO English total reading time also favours the representation, which already complicates the neat early-pass versus late-pass split.

### The other four languages

Gaze duration shows the drop most clearly. The chart below flips the sign so that taller means more error removed.

![Gaze duration error reduction for surprisal against the best representation layer in six datasets](/imgs/blogs/probing-for-reading-times-3.webp)

For Greek, Hebrew, Russian and Turkish gaze duration, surprisal removes more error than the representation. Turkish representations make the model slightly worse than the baseline. On first fixation duration the representation still beats surprisal in Greek, Hebrew and Russian, but the gains are a handful of squared milliseconds.

The authors consider whether mGPT is simply weaker in Turkish. They rerun Turkish with the monolingual cosmosGPT and see no discernible difference, which argues against that explanation for Turkish at least.

### Which layers win

![Best layer for each of the 18 dataset and measure rows, for the full representation and for logit-lens surprisal](/imgs/blogs/probing-for-reading-times-4.webp)

The two layer-wise methods point in opposite directions. The best representation layer is 1 to 5 in 14 of 18 rows, and layer 24 in the other 4. The best logit-lens layer is 23 or 24 in 16 of 18 rows.

The authors are careful about this contrast. Representations are read by a regression on raw vectors, while the logit lens applies the model's own normalization and output projection, so the gap may reflect what a linear decoder can access and not where the information lives.

They also offer a stronger reading in a footnote: early layers correspond to early-pass measures and later layers to late-pass measures, like a depth-to-time mapping. Their own Table 1 does not support the second half. The best representation layers for total reading time are 2, 3, 24, 2, 24 and 3.

This is a different picture from brain-imaging work. In [the paper on brain alignment of language and speech models](/blog/paper-reading/ai-interpretability/abstraction-induces-the-brain-alignment-of-language-and-speech-models), intermediate layers predict fMRI and ECoG responses best. Eye movements, a fast behavioural signal, seem to be served best from much lower in the stack.

## Combining vectors with surprisal

The appendix adds settings that stack the hidden vector with a scalar. Representation plus surprisal often posts the lowest error. Provo total reading time goes to -389.00, compared with -290.61 for surprisal and -198.09 for the vector alone.

The significance markers temper this. Several gains are significant over the representation alone, but the caption states that none of the combined models is significant over its own scalar. So "both together help" is a trend here, not an established result.

## Controls: what happens with shuffled labels

The paper refits every model after randomly shuffling the reading times of the training words, leaving validation words untouched. This is a sensible idea from the control-task tradition in probing. If a predictor still looks good after its labels are destroyed, the score is not measuring what you think.

![Table 5 from Tsipidi et al. (ACL 2026): the same comparison with training reading times randomly permuted](/imgs/blogs/probing-for-reading-times-fig4.webp)

Most entries collapse toward zero or turn positive, which is what you hope to see. Some do not. The chart below compares real and shuffled training labels for MECO English gaze duration.

![MECO English gaze duration error reduction with real and shuffled training labels for four predictors](/imgs/blogs/probing-for-reading-times-5.webp)

Information value removes 44.78 with real labels and 154.72 with shuffled ones. Logit lens removes 97.28 real and 118.38 shuffled. A model trained on garbage should not gain more over its baseline than a model trained on data.

The paper does not discuss these cells. My reading is that with shuffled labels the baseline and the target model are both close to useless, so their difference mostly reflects how hard the chosen penalty shrinks each one. I have not tested that, but it means a negative $\Delta_{\mathrm{MSE}}$ alone is weaker evidence than it looks.

### What the asterisk tests

In Table 1 an asterisk means the model beats *its own shuffled-label version*, and a bullet means it beats the baseline. Both versions of the model include the word length and frequency columns. Beating the shuffled version can therefore come entirely from the controls.

Two cells make this visible. MECO English total reading time and Hebrew first fixation, both for information value, show a change of 0.00 with a spread of 0.00, identical to the baseline, and both carry an asterisk. For claims about what a predictor adds, read the bullets and ignore the asterisks.

### Which test was run

The paper describes a one-sided paired t-test at $\alpha = 0.001$. The released `significance.py` instead calls a paired permutation test on per-word squared errors with 1000 resamples, and I found no t-test in the two significance scripts. I cannot tell which one produced the printed markers.

If it was the permutation test, two details matter. With 1000 resamples the smallest reachable p-value is about 0.000999, so passing 0.001 requires that no resample was as extreme. Words are also treated as exchangeable units, although words from one passage are correlated.

## Robustness: smaller models and mixed-effects models

With GPT-2 for English and cosmosGPT for Turkish, the English pattern repeats. The best representation layers are between 1 and 5, and MECO English total reading time improves by 896.11 against 366.37 for surprisal. Turkish again favours the scalars.

The paper also fits linear mixed-effects models on individual readers' data, with random intercepts for participant and document, after compressing each hidden vector to 25 principal components. The representation is now significantly better than the baseline in just one cell, Greek gaze duration, out of 15 MECO cells (my reading of Table 9). The authors say results are broadly consistent and that the mixed models are more conservative.

One row in that table deserves a warning. Russian representations show changes of -3772 and -8452 with standard deviations about twice as large. The caption attributes the high variance to overfitting, and I would not use those two cells for anything.

## What I would take from it

| Claim | How well it is supported |
|---|---|
| Early-layer vectors beat surprisal for early-pass measures in English | Good: consistent across two corpora and two model sizes |
| Surprisal or logit lens is as good or better for total reading time | Mostly: MECO English and Hebrew are exceptions |
| Representations capture signal that surprisal misses, across languages | Weak outside English |
| Model depth maps onto the time course of reading | Not supported by the best-layer indices for total reading time |

### Strengths

- Every layer is tested for three predictor families, so the reader can see whole curves and not one chosen layer.
- Folds are split by document in the released code, and tuning documents are excluded from evaluation.
- Five languages and three measures expose how fragile the English story is, and the authors say so.
- The shuffled-label tables are published in full, including the awkward cells.

### Weaknesses

- **Layer selection on the reported folds.** The representation, information value and logit-lens columns each take the best of 24 layers by mean cross-validation error, while surprisal gets one try. The released notebook confirms this. Some of the representation's margin over surprisal is probably selection optimism.
- **Spread as large as the effect.** MECO Hebrew total reading time shows -1431.52 with a standard deviation of 2384.96.
- **Tuning on very little data.** The regression type and penalty are chosen on one split, which is 2 passages for MECO.
- **A possible side effect in the code.** The scripts add a constant column and then pass one penalty value to `statsmodels` `fit_regularized`. As I understand that function, a single value penalizes the constant too, which would hurt fits for targets in the hundreds of milliseconds. I did not run it.
- **No random-model control.** The authors say randomly initialized baselines were not computationally feasible, so we do not know how much a random 2048-dimensional projection of the input would predict.

The missing ablation I would want most is nested cross-validation: choose the layer inside each training fold, then score it on the held-out document. A second one is a random-weights mGPT, which the [sparse probing case study](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing) shows is the kind of fair comparison that can dissolve an apparent win.

**What would change my mind.** If nested layer selection kept the layer 2 to 5 vectors significantly ahead of surprisal on gaze duration in English and at least two other languages, I would accept that hidden states carry reading-relevant information beyond surprisal as a general fact. If the English lead vanished under nested selection or matched a random-weights model, I would read the result as a linear probe with many dimensions getting lucky with its best layer.

## If you want to try this yourself

A few habits carry over to any probing study with a behavioural target.

1. Report the change against a baseline of cheap features, and check that the sign convention in your captions matches the code.
2. Choose layers and penalties inside the training folds.
3. Compare the probe against the scalar it claims to beat with a direct paired test, not each against its own shuffled version.
4. Leave the intercept unpenalized, or center the target before fitting.

The broader point is a familiar one from probing: what you can read out depends on the reader as much as on the vector. The logit lens and a linear regression looked at the same layers and disagreed about where the useful information was. For another case where the middle of a network looks empty to one readout and not to another, see [Capacity without Access](/blog/paper-reading/ai-interpretability/capacity-without-access-reinterpreting-the-mid-depth-spectral-plateau-in-llms).

## References

- Tsipidi, E., Kiegeland, S., Re, F. I., Xu, T., Giulianelli, M., Stańczak, K. and Cotterell, R. (2026). Probing for Reading Times. *Proceedings of ACL 2026*, pages 12618 to 12642. [https://aclanthology.org/2026.acl-long.575/](https://aclanthology.org/2026.acl-long.575/)
- Code released by the authors: [github.com/rycolab/llm-representations-rt](https://github.com/rycolab/llm-representations-rt)
- [Are Sparse Autoencoders Useful? A Case Study in Sparse Probing](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing)
- [Capacity without Access](/blog/paper-reading/ai-interpretability/capacity-without-access-reinterpreting-the-mid-depth-spectral-plateau-in-llms)
