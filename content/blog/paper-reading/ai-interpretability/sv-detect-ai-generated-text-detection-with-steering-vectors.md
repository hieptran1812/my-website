---
title: "SV-Detect: Read Machine Text Off One Direction Per Layer"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How one learned direction per layer of a frozen LLM becomes an AI-text detector, where it transfers well, where it does not, and which of the paper's own numbers need a second look."
tags: ["paper-reading", "ai-text-detection", "steering-vectors", "linear-probes", "distribution-shift", "logit-lens", "representation-engineering", "interpretability", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "SV-Detect: AI-generated Text Detection with Steering Vectors"
  authors: "Mikhail Vishnyakov and Tatiana Gaintseva"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.2161/"
---

> [!tldr]
> - **Problem.** AI-text detectors often look excellent on the data they were built on and then slip when the topic, the generator or the editing style changes.
> - **Idea.** Freeze a language model, learn one "AI versus human" direction per layer, turn each text into a short list of cosine scores, and fit a logistic regression on that list.
> - **Headline.** Near-perfect in-distribution results on the DetectRL benchmark, and the best or second-best average in all four cross-benchmark transfers.
> - **Most useful finding.** How you build the direction matters more than what classifier you put on top. A fitted logistic-regression direction transfers far better than a difference of means or a principal component.
> - **Caveats.** On the RAID benchmark without RAID training data, the default detector trails several detectors that need no training at all. A few numbers in the paper also disagree with each other.

I read the published version in the [ACL Anthology](https://aclanthology.org/2026.emnlp-main.2161/) (pages 49160 to 49186), including the appendices. Numbers I computed myself are labelled author-computed. "Author" in that label means me, not the paper's authors.

![Figure 1 from Vishnyakov and Gaintseva (2026): token-level projections onto a steering direction for one AI-generated and one human-written passage](/imgs/blogs/sv-detect-ai-generated-text-detection-with-steering-vectors-fig1.webp)

The picture above is the paper's teaser. Red words push toward "AI-generated" and blue words push toward "human". The top passage is mostly red and the bottom one mostly blue, although neither is pure.

## The problem: detectors that learn the wrong thing

Suppose you collect essays from students and essays from one chat model, then train a classifier to tell them apart. It can reach a very high score by learning things that have little to do with machine writing. It might learn that the model likes certain openers, or that your human essays were about history while the model wrote about science.

Then someone uses a different model, a different topic, or asks the model to polish a human draft. The shortcut stops working. This gap between test performance on familiar data and performance on unfamiliar data is called **distribution shift**.

The existing tools fall into two families. Zero-shot detectors score a text with a language model, using quantities like token likelihood or rank, and need no training data. Supervised detectors, often a fine-tuned RoBERTa encoder, learn from labelled examples and are strong at home but weaker away from it.

The paper asks for a third route. Use the hidden states of a frozen language model, find the directions in that space that separate the two classes, and classify on those alone.

## The one idea you need first: a direction as a measuring stick

A transformer turns each token into a vector at every layer. A vector is just a long list of numbers, and you can picture it as an arrow in a space with very many axes. The paper averages those arrows over all tokens of a text, so each text gets one arrow per layer.

A **steering vector** is a direction in that same space that stands for some property. The name comes from activation steering, where you add such a vector to a model's hidden states to change its output. SV-Detect borrows the construction but never adds anything to the model. The authors state that the vectors are used only as probing and classification features.

So think of each direction as a ruler laid across the space. You drop a text's arrow onto the ruler and read where it lands. One layer gives one reading, and a 32-layer model gives 32 readings.

This is the same move as a [linear probe](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing). The difference is what happens next: the 32 readings, not the raw hidden states, become the detector's input.

## What the paper claims to contribute

The authors list three things, and I would paraphrase them as follows.

1. A detector built from layer-wise human-versus-AI directions in a frozen model.
2. Evidence of strong transfer across domains, source models, attacks and benchmarks.
3. An analysis of what the directions encode, using a logit lens and a hand-written style baseline.

## The method, step by step

![Figure 2 from Vishnyakov and Gaintseva (2026): the SV-Detect pipeline from a frozen LLM to per-layer cosine scores, a scaler and a logistic regression](/imgs/blogs/sv-detect-ai-generated-text-detection-with-steering-vectors-fig2.webp)

The pipeline has four stages: extract pooled activations, build one direction per layer, score each text against every direction, and train a small classifier on the scores. The reference model is GPT-Neo-2.7B by default, chosen to match prior work. Its weights never change.

### Technique 1: mean-pooled layer representations

**The problem.** Texts have different lengths, and a classifier needs a fixed-size input. Picking one token, say the last one, throws away most of the text.

**The mechanism.** Take the hidden states of all tokens at one layer and average them. Texts are truncated at 2048 tokens.

$$a_l(x) = \frac{1}{T}\sum_{t=1}^{T} H_l(x)_t \in \mathbb{R}^d$$

Here $x$ is the input text, $T$ is the number of tokens, $l$ is the layer index from the first to the last of $L$ layers, $H_l(x)$ is the $T$ by $d$ table of hidden states at that layer, and $d$ is the hidden width. The result $a_l(x)$ is a single vector of width $d$.

**A tiny example.** With two dimensions and three tokens $(1, 0)$, $(0, 1)$ and $(2, 2)$, the pooled vector is $(1, 1)$.

**When it fails.** Averaging dilutes anything local. A long human essay with one machine-written paragraph will average out to something close to human. The authors call mean pooling a simple and cheap choice and leave richer summaries for later work.

### Technique 2: building the direction

This is the step that turns out to matter most. For each layer you have a pile of pooled vectors from human texts and a pile from AI texts, and you want one unit-length arrow $v_l$ that points from "human" toward "AI". The paper tries three recipes.

**Mean difference.** Average each pile, subtract, and normalize:

$$v_l^{\text{mean}} = \frac{\mu_l^{(f)} - \mu_l^{(r)}}{\lVert \mu_l^{(f)} - \mu_l^{(r)} \rVert_2}$$

where $\mu_l^{(f)}$ is the average pooled vector of the AI ("fake") texts at layer $l$ and $\mu_l^{(r)}$ is the average of the human ("real") texts.

**Logistic regression.** Train a linear classifier directly on the pooled vectors of one layer and keep its weight vector $w_l$:

$$v_l^{\text{logreg}} = \frac{w_l}{\lVert w_l \rVert_2}$$

**PCA.** Pair AI and human texts, take the difference of each pair, and keep the direction along which those differences vary most (the first principal component).

**The intuition for why they differ.** Imagine two groups of points shaped like long, tilted, parallel cigars. The long axis is variation that has nothing to do with authorship, such as topic or length. The line joining the two centers can lean heavily along that long axis, while a fitted classifier can tilt its arrow to ignore it.

![Two panels with the same two elongated point clouds, showing that the line joining the class means leaves projections overlapping while a fitted logistic-regression direction separates them (illustrative points, not paper data)](/imgs/blogs/sv-detect-ai-generated-text-detection-with-steering-vectors-2.webp)

The drawing above is my own illustration with made-up points. It shows one mechanism that would produce the paper's result, not a measurement of GPT-Neo's activations.

**When it fails.** A fitted direction has many free parameters. With 500 training pairs and hidden vectors thousands of numbers wide, a linear model can often separate the training set perfectly along directions that are partly accidental. Regularization helps, and the test of whether it helped is transfer, which the paper does run.

### Technique 3: cosine scores, then a small classifier

**The mechanism.** For every layer, measure how well the text's pooled arrow lines up with that layer's direction:

$$s_l(x) = \frac{\langle a_l(x), v_l \rangle}{\lVert a_l(x) \rVert_2}$$

The angle brackets mean a dot product. Because $v_l$ already has length one, dividing by the length of $a_l(x)$ gives a cosine, a number between minus one and one. Stacking all layers gives $s(x) = (s_1(x), \ldots, s_L(x))$.

**A worked example.** Take a two-dimensional direction $v = (0.6, 0.8)$. A text with pooled vector $(0, 5)$ has a dot product of 4 and a length of 5, so it scores 0.80. A text with pooled vector $(5, -5)$ has a dot product of minus 1 and a length of about 7.07, so it scores about minus 0.14.

![A learned unit direction in a plane with a cloud of AI points and a cloud of human points, and two activations projected onto the direction with their cosine scores (illustrative numbers)](/imgs/blogs/sv-detect-ai-generated-text-detection-with-steering-vectors-1.webp)

**The head.** Each score column is standardized (subtract the training mean, divide by the training standard deviation), and a logistic regression combines them:

$$p(y = 1 \mid x) = \sigma\big(w^\top \tilde{s}(x) + b\big)$$

Here $y = 1$ means machine-generated, $\tilde{s}(x)$ is the standardized score list, $w$ and $b$ are learned weights and bias, and $\sigma$ is the sigmoid that squeezes any number into a probability. The paper uses scikit-learn's liblinear solver with L2 regularization strength $C = 1.0$.

**Why it might transfer.** The head sees only as many numbers as there are layers. It cannot memorize a topic word, because topic words are gone by the time the features reach it. Whatever shortcut exists has to be built into the directions themselves.

**When it fails.** The directions and the head are trained on the same split. The training-set scores are therefore likely to look more separated than scores on fresh text, which can distort the decision threshold. This is my observation; the paper does not discuss it.

### A variant: several directions per layer

The MIRAGE benchmark has three kinds of machine involvement: generating text from scratch, polishing a human draft, and rewriting it. The default detector trains its direction on polished text only. An extension called **3-vec** fits one direction per task at each layer, then orthonormalizes the three with a QR decomposition so they do not overlap.

The feature list then has three numbers per layer instead of one. Remember this variant, because it shows up again in places where you might not expect it.

## Experimental setup in one table

| Benchmark | What it stresses | Role in the paper |
|---|---|---|
| DetectRL | New domains, source models, attacks | Main in-distribution and transfer test |
| MIRAGE | Generate, polish, rewrite | Main editing-robustness test |
| PADBen | Paraphrase laundering | Zero-shot transfer target only |
| RAID | Many generators | Transfer target, plus a comparison with RepreGuard |
| COLING-2025 MGT | 27 generators, large scale | Appendix check |

Training sets are small by modern standards. MIRAGE training uses 500 human and machine pairs, where the machine side is text polished by GPT-3.5-Turbo. The DetectRL Multi-Attack training sets are subsampled to 10,192 examples each.

The main metric is **AUROC**: the chance that a random AI text gets a higher score than a random human text. A coin flip gives 0.5 and perfect ranking gives 1.0. The paper also reports F1 and the true-positive rate at a 5% false-positive rate, which is closer to what a cautious deployment would care about.

## Results

### DetectRL: at home it is a tie, away it pulls ahead

In the same-source setting, where training and test share a domain, model or attack type, SV-Detect reports AUROC between 99.8 and 100.0. The fine-tuned RoBERTa-Base is essentially as good on the Multi-Domain split. There is little room left to separate them.

The difference appears in cross-source testing: train on one source, test on another. Averaged over the off-diagonal pairs, my author-computed gap over RoBERTa-Base on Multi-Domain F1 is between about 6 and 14 points per target domain. The paper says "roughly 7 to 14".

![Two four by four heatmaps of cross-domain F1 on DetectRL, SV-Detect beside RoBERTa-Base, trained on the row domain and tested on the column domain](/imgs/blogs/sv-detect-ai-generated-text-detection-with-steering-vectors-3.webp)

The 12 off-diagonal cells average 87.1 against 77.4 (author-computed, like the gap column in the RAID figure below). Some cells are still weak. Training on creative Writing and testing on XSum news summaries gives 75.01 F1, and XSum to Writing gives 75.72. "Robust transfer" here means better than the baseline, not uniformly high.

On Multi-Attack the picture is stronger. My author-computed column averages over off-diagonal pairs run from about 95 to 98 F1, which supports the paper's "at least 95".

### MIRAGE: strong on generation, second on editing

| Setting (DIG) | Fast-DetectGPT | DetectAnyLLM | SV-Detect default | SV-Detect 3-vec |
|---|---|---|---|---|
| Generate | 0.7768 | 0.9525 | 0.9777 | 0.9912 |
| Polish | 0.5720 | 0.9297 | 0.9113 | 0.9509 |
| Rewrite | 0.5455 | 0.9234 | 0.9105 | 0.9503 |

These are Table 9 AUROC values. DIG uses different inputs for human and machine texts; the shared-input setting (SIG) gives nearly the same numbers.

The default detector beats everything on direct generation and loses to DetectAnyLLM on polishing and rewriting. The gap widens at a strict threshold: on DIG polish, the true-positive rate at 5% false positives is 0.6414 for SV-Detect and 0.7756 for DetectAnyLLM.

The 3-vec variant overtakes DetectAnyLLM on all three. It gets there with extra task-specific training data, so it is not a like-for-like comparison with methods trained on the polish pairs alone.

### Cross-benchmark transfer

The hardest test: train on one benchmark, then score another with no retraining and no threshold adjustment.

![Figure 5 from Vishnyakov and Gaintseva (2026): mean AUROC for four transfer directions across six detectors](/imgs/blogs/sv-detect-ai-generated-text-detection-with-steering-vectors-fig3.webp)

SV-Detect wins clearly when trained on MIRAGE: 0.94 on DetectRL and 0.81 on PADBen. When trained on DetectRL, a fine-tuned RoBERTa-Large does slightly better on both targets (0.92 against 0.89 on MIRAGE, and 0.86 against 0.84 on PADBen). "Best or second-best in every direction" is an accurate summary.

One PADBen task, judging iterative paraphrase depth, sits near 0.5 for every method. SV-Detect is no exception, so nothing here handles that case.

### RAID: the result the summary passes over

RAID appears only in the appendix, and it is the least flattering table. The measure is true-positive rate at 5% false positives, split into chat-tuned and base (not instruction-tuned) generators.

![Grouped bars of detections at a 5% false positive rate on RAID for three baseline detectors and three SV-Detect variants, split into chat-tuned and base generators](/imgs/blogs/sv-detect-ai-generated-text-detection-with-steering-vectors-4.webp)

With no RAID training data, the default SV-Detect averages 40.8 (MIRAGE-trained) and 46.1 (DetectRL-trained). Binoculars, which trains nothing, averages 72.8, and Fast-DetectGPT averages 67.9. Even the best multi-direction variant reaches only 56.3.

The weakness is concentrated in base-model text, where the MIRAGE-trained detector catches 10.2 percent. The authors' explanation is that their training data contains only chat-tuned outputs. That is plausible, and it also means the directions have learned something closer to "chat-model register" than to "machine-written".

### Comparison with RepreGuard

RepreGuard is the closest earlier method that also reads hidden states. In a matched setup trained on RAID, SV-Detect reports 99.7 percent true positives at 5% false positives on both GPT-Neo-2.7B and LLaMA-3.1-8B. RepreGuard with GPT-Neo falls to 4.9 percent, close to what random guessing would give at that threshold.

One row does not add up. The text says RepreGuard on LLaMA reaches 92.9 percent on chat generators and 41.7 on base generators, but the table lists 93.2 overall. An even average of the two is 67.3 (author-computed), so I would not rely on that row until the authors clarify.

## Ablations: what is load-bearing

**The direction recipe.** On DetectRL Multi-Domain transfer, the logistic-regression direction is clearly the most robust. The worst off-diagonal cell is 81.82 AUROC for logistic regression, 71.93 for mean difference and 50.83 for PCA (author-computed minima from Table 11). The paper says worst cases for the two alternatives are "often approaching chance", which fits PCA better than mean difference.

**The classifier on top.** Logistic regression holds up best. CatBoost is competitive in-distribution and weaker under transfer, and k-nearest-neighbours often drops to 50.00, which is chance.

**The backbone.** All four alternative models beat GPT-Neo on the worst transfer pair. Qwen3-1.7B-Base is the strongest, with a minimum of 94.02 against GPT-Neo's 81.82. GPT-Neo is therefore a conservative default, and the headline numbers could likely be improved by swapping it.

Put together, the ablations say that supervised construction of the direction is doing the work. A purely unsupervised or centroid-based direction would not give you this detector.

## What do the directions detect?

### Which layers matter

The paper ranks layers by $\lvert w_l \rvert \cdot \sigma_l$, the absolute classifier weight times the spread of that feature on the training set. This is the size of the feature's effect on the logit after accounting for its scale.

![Figure 9 from Vishnyakov and Gaintseva (2026): per-layer contribution to the detector on MIRAGE and on DetectRL](/imgs/blogs/sv-detect-ai-generated-text-detection-with-steering-vectors-fig4.webp)

On MIRAGE the signal piles up in the last layers, peaking at layer 31. On DetectRL it is spread out, with peaks at layers 0 to 2, 14 to 18 and around 21. Note that the MIRAGE panel sums three directions per layer, so it describes the 3-vec detector, not the default one.

A strong contribution from the earliest layers deserves a pause. Early layers mostly carry word identity and punctuation, so on DetectRL part of the signal is probably lexical.

### Reading the directions as words

A **logit lens** pushes an internal vector through the model's final normalization and output layer, as if the model were about to predict a word from it. Here the input is the direction $v_l$, and the top tokens are the words it leans toward.

The single-layer readings are noisy, and the authors say so. Examples on the AI side include fragments such as `astical` and `ebted`, plus surnames on MIRAGE. It takes some generosity to call that a writing style.

Pooling across four reference models gives a cleaner signal. Three words (`endeavors`, `utilization` and `utilizing`) appear on the AI side for all four, while the human side leans to casual markers such as `anyway`, `basically` and `maybe`. That matches the common impression of chat-model prose.

### How much is just style?

The authors build a baseline from hand-written pattern counts: dashes, curly quotes, Markdown marks, formal connectives, stock phrases and odd capital letters. A logistic regression on those counts is compared with the full pipeline.

![Figure 8b from Vishnyakov and Gaintseva (2026): in-domain AUROC of a regex style-feature detector against SV-Detect](/imgs/blogs/sv-detect-ai-generated-text-detection-with-steering-vectors-fig5.webp)

The style baseline reaches 76 to 82 on MIRAGE and 88 to 91 on DetectRL. That is a lot of signal for a list of regular expressions, and it is a useful warning about these benchmarks. The hidden-state pipeline is higher everywhere.

The MIRAGE values plotted for SV-Detect (99.1, 95.1, 95.0 and so on) match the 3-vec rows of Table 9, not the default detector. With the default detector, my author-computed gaps on MIRAGE are about 9 to 22 AUROC points, against 13 to 24 as plotted. The main text also says "13-24 points across settings", while the appendix table shows DetectRL gaps of only 9 to 12.

The conclusion survives: hidden states carry more than this particular feature bank recovers. It does not show that the extra signal is something other than style, only that these regular expressions do not capture it.

### The per-token heatmaps

Figure 1 colors each token by the dot product of its activation at one chosen layer with that layer's direction. It is a good way to browse where a direction fires.

The paper calls this a token-level decomposition of the final score, which I think overstates it. The real score uses a cosine of the pooled vector at every layer, followed by standardization and weighting. A single-layer, unnormalized dot product does not add up to that, so treat the colors as a visual hint rather than an explanation.

## Cost

On an A100, SV-Detect takes 25.7 ms per text at batch size 1, about the same as a plain log-likelihood score through the same backbone (27.6 ms). Fast-DetectGPT takes 49.8 ms because it needs two forward passes. RoBERTa-Base takes 7.2 ms and uses 327 MB of GPU memory against 8,951 MB.

The trade is plain. You pay for a multi-billion-parameter forward pass to get better transfer than a small encoder, and at batch size 16 the small encoder is roughly 17 times faster (author-computed from 1,295 and 74.3 texts per second).

Adaptation is cheap. After a new generator appears, you recompute pooled activations on fresh examples and refit the directions and the head, with no backbone training.

## Critique

**What is strong.** The design is simple enough to reimplement in an afternoon, and the code is [public](https://github.com/Atmyre/sv-detect/). The evaluation covers several kinds of shift and reports the unflattering cells in the appendix. The ablation isolating the direction recipe is the most informative experiment in the paper.

**What is weak.**

- **Missing control.** There is no comparison with the obvious simpler design: a single logistic regression on concatenated or last-layer activations. Without it, we cannot tell whether the per-layer cosine compression helps transfer or merely does not hurt.
- **Variant mixing.** Task-aware 3-vec numbers appear in the style comparison and the layer attribution without being flagged in the main text.
- **RAID.** The abstract's robustness language is hard to square with the default detector trailing zero-shot methods on an unseen benchmark.
- **Internal numbers.** Besides the RepreGuard row, the appendix says removing weak generators adds about 2 points of accuracy and 1.7 of F1 for the Llama-2 backbone. Its tables show gains of about 1.0 and 1.1.
- **Development to test drop.** With GPT-Neo on COLING-2025, the logistic-regression direction scores 0.975 AUROC on the development set and 0.866 on the test set. That is a reminder of how much a fitted direction can owe to its training pool.

The COLING result is still a real point in favor: with a Llama-2-7B backbone, the adapted leaderboard places SV-Detect first at 84.8 macro-F1. The entry is inserted after the fact with released labels, so it was not a blind submission.

**Compared with a sibling approach.** [Steer-to-Detect](/blog/paper-reading/ai-interpretability/steer-to-detect-probing-hidden-representations-for-detection-of-llm-generated) also reads a frozen model, but it injects a learned vector into the forward pass to change the representation before scoring. SV-Detect only reads. Reading is simpler and cheaper to adapt, and I have not seen a head-to-head comparison between the two in this paper.

The broader lesson matches work on [probe robustness under shift](/blog/paper-reading/ai-interpretability/investigating-linear-probe-robustness-to-linguistic-register-medical-specialty-a): a linear direction that looks excellent on its home distribution needs its transfer measured one axis at a time.

**What would change my mind.** I would accept that the directions capture machine authorship in general, rather than chat register, if a version trained on a mixed pool of chat and base generators, with one generator family held out entirely, matched or beat Binoculars on RAID base-model text at 5% false positives. I would accept that per-layer cosines are the source of the transfer if they beat a regularized logistic regression on raw last-layer activations under the same cross-source splits.

## Practical takeaways

- If you already run a language model, fitting one direction per layer and a small head on top is a cheap baseline worth having.
- Prefer a fitted direction to a difference of means when the classes vary for reasons unrelated to the label.
- Do not deploy the default detector on text from base models without adding such text to training.
- Report the true-positive rate at a fixed false-positive rate. An AUROC of 0.91 can hide a detector that misses a third of the AI text at a strict threshold.
- Treat any score as evidence, not a verdict. The authors warn against using it alone for academic misconduct or moderation decisions.

The paper also notes it was tested on English only and produces one score per document. It cannot say which sentences in a mixed human and AI draft came from where.

## References

- Mikhail Vishnyakov and Tatiana Gaintseva. [SV-Detect: AI-generated Text Detection with Steering Vectors](https://aclanthology.org/2026.emnlp-main.2161/). EMNLP 2026.
- Code: [github.com/Atmyre/sv-detect](https://github.com/Atmyre/sv-detect/).
- Related on this site: [Steer-to-Detect](/blog/paper-reading/ai-interpretability/steer-to-detect-probing-hidden-representations-for-detection-of-llm-generated), [sparse probing](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing), [medical truth probes under shift](/blog/paper-reading/ai-interpretability/investigating-linear-probe-robustness-to-linguistic-register-medical-specialty-a), [how linear truth directions emerge](/blog/paper-reading/ai-interpretability/emergence-of-linear-truth-encodings-in-language-models).
