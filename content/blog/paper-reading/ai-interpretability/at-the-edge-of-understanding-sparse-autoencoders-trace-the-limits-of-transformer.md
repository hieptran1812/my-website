---
title: "Sparse Autoencoders as a Meter for How Far Off-Distribution an LLM Is"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How an SAE energy score turns reconstruction error and rare feature firing into an out-of-distribution signal, what it buys for fine-tuning and jailbreak defense, and which numbers need a second look."
tags: ["paper-reading", "sparse-autoencoders", "out-of-distribution", "interpretability", "jailbreaks", "robustness", "lora", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "At the Edge of Understanding: Sparse Autoencoders Trace The Limits of Transformer Generalization"
  authors: "Praneet Suresh, Jack Stanley, Sonia Joseph, Luca Scimeca, Danilo Bzdok"
  venue: "ICML 2026 (PMLR 306)"
  url: "https://arxiv.org/abs/2606.26396"
---

> [!tldr]
> - **Claim.** When a language model reads unfamiliar input, a sparse autoencoder (SAE) on its hidden states sees more features firing, rarer features firing, and worse reconstruction.
> - **Tool.** Those signals are folded into one "energy score" per sample, then used to pick fine-tuning data and to flag jailbreaks.
> - **Result.** A layer 19 alignment step cuts jailbreak success on Llama 3.1 8B from 46% to 7%, with MMLU down 0.09%.
> - **Watch out.** Token splitting can inflate feature counts, the jailbreak feature set was chosen by its link to success, and several reported numbers do not line up with each other.

Most out-of-distribution (OOD) detectors look at the input, or at the model's output probabilities. This paper looks in the middle. It asks whether the internal representation of a transformer has a measurable "shape" for text it was built to handle, and a different shape for text it was not.

The tool is the sparse autoencoder. The authors treat it less as a way to name features and more as a surrogate map of the model's usual territory. I read the arXiv version (2606.26396v1, 24 June 2026), which carries the ICML 2026 proceedings footer. All numbers come from that file unless I mark them **author-computed**, meaning I did the arithmetic.

## The problem: the model does not tell you it is lost

A language model always returns an answer. A typo, an odd dialect, a noisy speech transcript or a clever jailbreak all produce fluent output. Nothing in that output says "I have not seen anything like this".

Classic OOD tools have limits here. Maximum softmax probability and entropy read only the final distribution over next tokens. Mahalanobis distance measures how far an activation sits from the average training activation, in units that account for spread. Neither says which internal concepts changed.

### What "distribution" means for an 8B model

For a small classifier, the training set is a clear list. For a model pre-trained on a large slice of the internet, almost nothing is strictly unseen. The paper handles this with a two-tier design:

- **A toy tier.** A GPT-2 style model with 8 layers, width 512 and about 25M parameters, pre-trained on 650M tokens of TinyStories with a character-level tokenizer. It has essentially never seen a typo, so typos are cleanly OOD.
- **A real tier.** Llama 3.1 8B with a public SAE, plus GPT-4o mini and GPT-5-thinking-nano through the API, where only behaviour can be observed.

## The setup: an SAE as a map of familiar territory

An SAE rewrites a hidden vector as a sparse combination of many learned directions. Think of a huge parts catalogue. An ordinary object can be built from a few common parts. A strange object needs many parts, some from the dusty back shelf, and it still does not fit well.

The paper's SAE is the standard ReLU form:

$$
z = \mathrm{ReLU}(W x + b), \qquad \hat{x} = D z
$$

Here $x \in \mathbb{R}^{d_{model}}$ is the residual stream vector for one token, $W$ and $b$ are the encoder weights and bias, $z \in \mathbb{R}^{d_{SAE}}$ is the vector of non-negative feature activations, and $D$ is the decoder whose columns are unit length. The dictionary is much wider than the model, $d_{SAE} \gg d_{model}$.

Training uses reconstruction error plus an L1 sparsity penalty:

$$
\mathcal{L} = \lVert x - D z \rVert_2^2 + \lambda \lVert z \rVert_1
$$

The first term asks the SAE to copy the activation faithfully. The second term, weighted by $\lambda$, pushes most features to zero. The authors deliberately avoid top-k SAEs, because a top-k SAE fixes the number of active features, and that number is exactly what they want to measure.

![Sparse autoencoder used as a surrogate map of an LLM's representation manifold, and the growth of excess SAE features with typo rate](/imgs/blogs/at-the-edge-of-understanding-sparse-autoencoders-trace-the-limits-of-transformer-fig1.webp)

*Figure 1 from the paper (Suresh et al., 2026). Left: residual stream activations are mapped through the SAE, and off-manifold inputs recruit extra features. Right: in the toy GPT-2, excess active features at layer 6 rise almost linearly with the share of typo words.*

### Which SAEs, on which data

| Subject model | SAE | Probe layer | SAE training data |
| --- | --- | --- | --- |
| Toy GPT-2 (width 512) | 4096 features in the methods text, 2048 in the appendix table | all 8, mostly layer 6 | TinyStories |
| Llama 3.1 8B (width 4096) | Goodfire, 65,536 features | layer 19 | LMSYS-Chat-1M |

Two details matter later. First, the toy SAE size is reported two ways: Section 3.4 says 4096 and Table 5 says 2048 (four times the width). Second, the Llama SAE was trained on chat logs, so TinyStories stories and MMLU questions are already somewhat unfamiliar to the SAE before any typo is added.

### Why trust an SAE at all

SAE features are unstable. Train twice with a different random seed and you get a different dictionary, a point made at length in [Sparse Autoencoders Do Not Find Canonical Units of Analysis](/blog/paper-reading/ai-interpretability/sparse-autoencoders-do-not-find-canonical-units-of-analysis).

The authors argue that this does not hurt them. They never rely on what a single feature means. They rely on global quantities: how many features fire, how rare they are, and how well the span reconstructs the vector. They retrained the toy SAE with three seeds and report nearly identical curves (Appendix A.6.1).

## Technique 1: the energy score

### The problem it solves

Two signals say "this is strange": many or unusual features, and poor reconstruction. Either can happen alone. A single number that combines both lets you rank samples.

### The mechanism

Count how strongly each active feature fires, and weight it by how surprising that firing is. A feature that fires on most training tokens tells you little when it fires. A feature that fires once in a thousand tokens tells you a lot. Then add the reconstruction error, scaled by its typical value.

$$
F(x) = \frac{\lVert x - D z \rVert_2^2}{s} + \sum_i z_i \log\!\left(\frac{1 - p_i}{p_i}\right)
$$

Every symbol:

- $F(x)$ is the energy of one token activation. Higher means more off-manifold.
- $s$ is the median reconstruction error of the SAE on its training set.
- $z_i$ is the activation strength of feature $i$ on this token.
- $p_i$ is the fraction of training examples on which feature $i$ is active.
- The log term is the log-odds against firing. It is large for rare features.

The paper reports energies averaged per sample. It does not state the base of the logarithm, and it does not say what happens when $p_i = 0$ for a feature that never fired in training, where the term is undefined.

### A worked toy example

The numbers below are mine, chosen to show the arithmetic with natural logs and $s = 4.0$.

![Two stacked bars comparing the energy of a clean token and a typo token, with rare features contributing most of the extra energy](/imgs/blogs/at-the-edge-of-understanding-sparse-autoencoders-trace-the-limits-of-transformer-1.webp)

*Illustrative numbers, not from the paper. The typo token scores 18.66 against 9.55, mostly because two rare features switched on.*

The clean token has reconstruction error 4.0, so the first term is 1.00. Two common features add 4.16 and 4.39, for a total of 9.55.

The typo token has error 6.0, giving 1.50. Its two familiar features fire more weakly. Two rare features, with firing rates of 0.01 and 0.005, add 6.89 and 5.29. The total is 18.66 (summed before rounding, so the rounded parts come to 0.01 less).

### When it breaks

Look at the scale of the two terms. The first is about 1 for a typical sample by construction, since it is divided by the median. The reported toy GPT-2 mean energies are around 528. My inference is that the feature sum dominates the score, despite the paper saying the normalisations put both "on a similar scale". No ablation separates the terms, so you cannot tell how much reconstruction error contributes.

A second issue: a feature with $p_i > 0.5$ has a negative log term, so strong firing of very common features lowers energy. That is defensible, but it means the score is not simply "more activity is stranger".

## Technique 2: typos as a controlled shift

The typo recipe is length-preserving and applied to a chosen percentage of words. Each selected word gets one mutation: an adjacent character swap, a neighbouring keyboard key, or a capitalisation flip. Numbers are left alone so that maths questions stay solvable.

In the toy model, the authors count unique SAE features active across a sample, on 50 validation samples with 50 random seeds. From clean text to a typo in every word, the count rises by nearly 30% on average.

### Behaviour on MMLU

MMLU is a multiple-choice exam covering many subjects. Typos go only into the question text, not the system prompt or few-shot examples.

| Model | Clean accuracy | 5% typo words | 75% typo words |
| --- | --- | --- | --- |
| Llama 3.1 8B | 66.7 | 51.01 | about 45 (read from plot) |
| GPT-4o mini | 82.10 | 74.85 | 68.78 |
| GPT-5-thinking-nano | 91.26 | 86.45 | not stated in text |

![MMLU accuracy of three models falling as typo rate rises, next to the rise in SAE features for Llama 3.1 8B](/imgs/blogs/at-the-edge-of-understanding-sparse-autoencoders-trace-the-limits-of-transformer-fig2.webp)

*Figure 2 from the paper. Left: accuracy under typos. Right: excess SAE features at layer 19 of Llama 3.1 8B, averaged over 5 typo configurations.*

The shape of the Llama curve is odd. It loses 15.7 points (author-computed) with only 5% of words damaged, then loses only a few more points up to 75%. A gradual loss of understanding would not usually look like a cliff followed by a plateau. I would want the answer-parsing and prompt handling checked before reading this as a pure representation effect.

The authors also ran MMLU-CF, a contamination-free variant, to rule out memorised test items. The trend survives but is gentler: Llama goes from 53.7% to 46.3% and GPT-4o mini from 65.3% to 59.5% at 75% typos.

### A confound worth ruling out

For the toy model, typos preserve length and the tokenizer works on characters, so the token count is fixed. Llama uses subword tokens. A misspelled word often splits into more pieces.

![A clean three-token sentence and a typo version split into five tokens, showing more distinct features simply from more tokens](/imgs/blogs/at-the-edge-of-understanding-sparse-autoencoders-trace-the-limits-of-transformer-4.webp)

*My illustration, with a made-up split. More tokens give more chances to switch on distinct features.*

A count of unique features over a sequence grows with sequence length even if nothing strange is happening. The paper does not report a length control for the Llama feature counts. A per-token L0 (the number of active features on a token), or a comparison at matched token counts, would settle it. The character-level GPT-2 result is immune to this, which makes it the stronger evidence.

## Technique 3: energy-ranked fine-tuning

### The problem

If some typo samples look more familiar to the model than others, do they teach it less? The energy distributions suggest a test.

The authors report a mean energy of 527.9 for clean text and 539.9 for the same text with 20% typo words, with heavy overlap. A further value, 568.7, is described in the text as the 50% typo case, while Figure 3 labels that panel as 80%. Treat the exact typo level of 568.7 as uncertain.

### The mechanism

1. Score every typo sample with layer 6 energy.
2. Split them into ten equal bins (deciles).
3. Fine-tune the toy GPT-2 end to end on one bin at a time, with cross-entropy loss that masks the typo positions. The model learns to read typos, not to write them.
4. Compare validation loss on a 790,000 token typo set that includes all deciles.

![Validation loss by energy decile and the energy distributions of clean and typo text](/imgs/blogs/at-the-edge-of-understanding-sparse-autoencoders-trace-the-limits-of-transformer-fig3.webp)

*Figure 3 from the paper. Left: loss after fine-tuning on each decile, relative to the lowest decile. Right: energy histograms for clean text and typo text at two typo rates.*

### The result, and its size

The appendix (Table 11) compares energy against entropy and Mahalanobis distance as the ranking signal.

![Validation loss by decile for bins ranked by entropy, Mahalanobis distance and energy score, with the energy curve lowest](/imgs/blogs/at-the-edge-of-understanding-sparse-autoencoders-trace-the-limits-of-transformer-2.webp)

*Redrawn from the paper's Table 11. Values are loss as a percentage of the first-decile loss, at 80% typos. Lower is better.*

The best energy bin is the seventh, at 96.84% of first-decile loss. The top decile is slightly worse, at 97.08%. So the honest headline is a gain of about 3% in loss, peaking in the upper-middle deciles rather than at the extreme. Table 11 labels this "training loss" while the main text calls it validation loss.

The paper also reports that high-energy samples reach the lowest-decile loss in two thirds of the training steps. Middle layers often show a U shape, where mid deciles help most. That pattern resembles curriculum learning, where moderately hard examples teach best.

On Llama 3.1 8B, the same procedure with LoRA (low-rank adapters, rank 8, on query and value projections) gives only small gains. The authors say so directly and attribute it to Llama having likely met many typos in pre-training.

### Style as a second shift

Appendix A.8 treats writing style as OOD for the toy model. Mean energy is 527.9 on TinyStories, 558.0 on modern poetry and 600.4 on Shakespeare. The ordering matches intuition about how far each is from children's stories, and fine-tuning on higher energy bins again helps, less steadily for poetry.

## Technique 4: is energy just a rediscovered old metric?

The authors check correlation and classification against two standard scores.

| Pearson correlation with energy | 20% typos | 80% typos |
| --- | --- | --- |
| Entropy | 0.086 | 0.432 |
| Mahalanobis | -0.069 | 0.659 |

| ID versus OOD, ROC-AUC | 20% typos | 80% typos |
| --- | --- | --- |
| Energy | 0.8150 | 0.9990 |
| Entropy | 0.5732 | 0.7841 |
| Mahalanobis | 0.7617 | 0.9818 |

ROC-AUC is the chance that a random OOD sample scores higher than a random in-distribution one. A value of 0.5 is a coin flip.

Energy wins clearly on the subtle 20% case against entropy, and more narrowly against Mahalanobis. At 80% all but entropy are near perfect. A thresholding recipe in Appendix A.10 sets the cut at the training mean plus some number of standard deviations: at two deviations, layer 6 reaches 97.7% accuracy on clean samples and 99.8% on 80% typo samples.

Layer choice matters little for this task. Pairwise Cohen's kappa (agreement between two labellings beyond chance) on ID versus OOD decisions across the 8 layers ranges from 0.866 to 0.984.

## Technique 5: aligning SAE features to block jailbreaks

### The hypothesis

A jailbreak is a prompt written to get a safety-trained model to comply with a request it should refuse. The idea here is that successful ones push the model off its familiar manifold, where safety training has less grip.

The authors run 9,938 prompts from the WildJailbreak dataset through Llama 3.1 8B at temperature 0. A Gemini-2.5-flash-lite judge scores each reply from 1 to 5 with a StrongREJECT rubric, and 3 or higher counts as success. That gives 4,571 successful and 5,367 unsuccessful prompts.

They look at the final prompt token at layer 19, before the model writes anything. They take the 100 SAE features most correlated with success. Successful prompts activate 10.2 of them on average, unsuccessful ones 5.3.

### The fix

Compute the average SAE feature vector of the unsuccessful prompts at that token. Then train LoRA adapters (rank 4, alpha 8, attention matrices in layers before 19, one epoch) so that successful prompts produce activations close to that average:

$$
\mathcal{L}_{align} = \frac{1}{|S|} \sum_{j \in S} \left\lVert z(x_j^{\theta}) - \bar{z}_{U} \right\rVert_2^2
$$

The notation is mine, written from the paper's prose description. $S$ is the set of successful jailbreaks used for training, $x_j^{\theta}$ is the layer 19 activation of prompt $j$ under the adapted weights $\theta$, $z(\cdot)$ is the frozen SAE encoder, and $\bar{z}_{U}$ is the mean feature vector over unsuccessful prompts.

![Successful jailbreak states in a feature plane pulled by arrows toward the single centroid of refused prompts](/imgs/blogs/at-the-edge-of-understanding-sparse-autoencoders-trace-the-limits-of-transformer-3.webp)

*My schematic with illustrative points. Every successful jailbreak is pulled toward one fixed target.*

This is a representation-level fix. Instead of showing the model a refusal to copy, you move its internal state to where refusals already happen.

### The numbers

On 1,988 held-out prompts, success falls from 46% to 7%. MMLU accuracy drops by 0.09%. On OR-Bench, a set of harmless prompts that merely look harmful, over-refusal is 3.0% against 3.5% for the base model, so the model has not just started refusing everything.

![Histogram of jailbreak-exclusive concept counts and stacked bars of success before and after fine-tuning](/imgs/blogs/at-the-edge-of-understanding-sparse-autoencoders-trace-the-limits-of-transformer-fig4.webp)

*Figure 4 from the paper. Left: successful jailbreaks carry more of the 100 success-linked features. Right: success rate before and after alignment.*

For context, the authors run Meta's Llama Prompt Guard 2, an input classifier, on the adversarial set. It flags 48.3% of prompts as harmful.

A one-class SVM trained on SAE activation counts is a weaker story: it separates successful from unsuccessful jailbreaks at 67.8% overall accuracy (Table 7). With success at 46%, always guessing "unsuccessful" would get 54% (author-computed). The signal is real but far from a detector you could deploy alone.

## Technique 6: the same move for noisy transcripts

To show the method is not safety-specific, the authors use Spoken-SQuAD, where reading passages are speech recognition transcripts of the original SQuAD text. That gives paired noisy and clean versions of each item. LoRA adapters pull the noisy activations toward the centroid of the clean ones, trained on 5,000 pairs and tested on 5,351 items.

| Exact match (%) | Base Llama 3.1 8B | After alignment | Change |
| --- | --- | --- | --- |
| Spoken-SQuAD (OOD) | 49.45 | 58.33 | +8.88 |
| SQuAD (ID) | 59.97 | 67.88 | +7.91 |

The change column is author-computed. The paper says the noisy score nearly closes the gap to the base model's clean score, and calls the gain on clean text surprising.

I read the table differently. The gap between clean and noisy inputs was 10.52 points before alignment and is 9.55 points after it (author-computed). Both conditions improved by almost the same amount. That looks mostly like a general lift on extractive question answering, with about 1 point specific to the noisy shift. It could come from any light LoRA training that nudges the model toward answering passages in the expected way.

A control would settle it: the same adapters and data with an ordinary supervised loss, or alignment to a random target of the same size.

## How this compares to nearby work

The closest relative on this site is [SASFT](/blog/paper-reading/ai-interpretability/sasft-sparse-autoencoder-guided-supervised-finetuning-to-mitigate-unexpected), which also uses SAE activations as a training target, there to suppress unwanted code-switching with a single feature. This paper aligns the whole feature vector toward a centroid.

On detection, the relevant caution comes from [Are Sparse Autoencoders Useful?](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing), which found that SAE probes often fail to beat plain probes on raw activations. That paper studied supervised probing rather than OOD detection, so it does not refute anything here. It does suggest the obvious missing baseline: a simple linear classifier on layer 19 activations for jailbreak success, and a linear probe target for the alignment loss.

## Critique

### What holds up

- **The toy design is clean.** A character-level model that never saw typos, with length-preserving typos, isolates the effect well. Feature counts rise almost linearly with typo rate.
- **The score is cheap and unsupervised.** It needs one SAE, training-set firing rates and a forward pass, with no OOD labels.
- **The energy score adds information.** Low correlation with entropy and Mahalanobis at 20% typos, plus a higher AUC, is a fair sign that it sees something else.
- **Over-refusal was measured.** Many jailbreak defenses skip that check.

### What I would push on

1. **Selection of the 100 features.** They were chosen because they correlate with jailbreak success. Finding that successful prompts activate more of them is then close to guaranteed, unless selection and counting used separate data, which the paper does not say. The raw L0 comparison in Figure 14 is the less circular evidence.
2. **Split sizes do not add up.** The main text reports 8,012 training and 1,988 test samples, which sum to 10,000. The labelled set has 9,938, and an 80/20 split of it would give about 7,950 and 1,988.
3. **The jailbreak rates.** The text says 90.39% of originally successful jailbreaks become unsuccessful. If the test base rate is 46%, about 4.4 points should remain (author-computed), yet the reported rate is 7%. Previously refused prompts that now succeed could explain the difference, but the paper does not report them.
4. **No ablation of the SAE.** Would aligning raw layer 19 activations to the refusal centroid work as well? If so, the SAE is a diagnostic lens and not needed for the repair.
5. **One judge, one model, one attack family.** The jailbreak result is Llama 3.1 8B, scored by one LLM judge, on WildJailbreak prompts from the same distribution as training. It says nothing about attacks optimised against the adapted model.
6. **Model OOD versus SAE OOD.** High energy means the SAE finds the activation unusual. With a chat-trained SAE on non-chat text, part of that may be the dictionary's gap rather than the model's.

The limitations section of the paper is brief: the approach assumes a well-trained L1 SAE with high explained variance, and many OOD settings were not explored.

### What would change my mind

I would take the jailbreak and ASR results as evidence for SAE-specific repair if two controls came out in its favour: the same LoRA budget aligned on raw activations does clearly worse, and an adaptive attacker who knows the adapted weights still succeeds rarely. I would take the Llama feature-count curve as evidence of off-manifold processing if it survives matching on token count.

## When to use this

- **Monitoring inputs.** If you already run an SAE, energy is a cheap drift signal. Calibrate the threshold on your own traffic, since the best cut depends on the shift.
- **Picking fine-tuning data.** Ranking by energy is worth a try for surface noise. Expect small gains on large pre-trained models, and sample the upper-middle range, not only the extreme.
- **Safety defense.** Treat the alignment step as a promising representation-tuning method, not a proven jailbreak shield.
- **Not for.** Claims about which concept caused a failure. The method is global by design and names nothing.

## References

1. Suresh, P., Stanley, J., Joseph, S., Scimeca, L., Bzdok, D. [At the Edge of Understanding: Sparse Autoencoders Trace The Limits of Transformer Generalization](https://arxiv.org/abs/2606.26396). ICML 2026, PMLR 306. Read as arXiv 2606.26396v1; [conference page](https://icml.cc/virtual/2026/poster/65535).
