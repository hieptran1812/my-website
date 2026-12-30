---
title: "DSPA: Preference Alignment by Ablating a Few SAE Features Per Prompt"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How DSPA turns chosen and rejected response pairs into a lookup table over sparse autoencoder features, what its benchmark tables support, and which claims need a tighter control."
tags: ["paper-reading", "ai-interpretability", "sparse-autoencoders", "activation-steering", "preference-alignment", "llm-alignment", "dspa", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "DSPA: Dynamic SAE Steering for Data-Efficient Preference Alignment"
  authors: "James Wedgwood, Aashiq Muhamed, Mona T. Diab, Virginia Smith"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.169/"
---

> [!tldr]
> - **The claim.** You can get a useful slice of preference alignment without training a single base-model weight. Count which sparse autoencoder (SAE) features differ between chosen and rejected responses, condition that count on the prompt, and ablate a handful of output features while decoding.
> - **The best result.** MT-Bench rises over the base model on Gemma-2-2B (3.91 to 4.39), Gemma-2-9B (4.39 to 5.02) and Qwen3-8B (4.12 to 4.86). The offline step took 46 minutes on Gemma-2-9B against 8 hours 50 minutes for a two-stage representation fine-tuning baseline.
> - **The limits.** DPO is far ahead on Qwen3-8B (5.52 on MT-Bench). AlpacaEval drops below the base model on Gemma-2-9B. With 250 preference pairs, the Gemma-2-2B gain shrinks to 0.04 points.
> - **What it edits.** Mostly discourse and style features: openers, hedges, connectors, clarifying phrases. Very little topic content.

This analysis follows the camera-ready version in the EMNLP 2026 proceedings (pages 3879 to 3898). Numbers I computed from the paper's tables are labeled "author-computed".

## The problem: alignment that you cannot read or undo

The standard way to make a model answer the way people prefer is to train on preference data. You collect triples of a prompt, a chosen response and a rejected response, then run a method such as direct preference optimization (DPO) that pushes the weights toward the chosen side.

That works, but it has two costs. It needs gradient passes over the data with the full model in memory. And once it is done, the change is spread across millions of weights, so you cannot point at what moved.

Inference-time steering is the cheap alternative. You leave the weights alone and add something to the hidden state while the model is generating. The usual version adds one dense direction, computed as the mean of chosen activations minus the mean of rejected activations.

A dense direction is applied to every prompt and every token. A push that helps a travel-blog request may harm a math proof. That is the failure DSPA is built around: the edit should depend on the prompt, and it should touch as little as possible.

### The ingredient: sparse autoencoders

A sparse autoencoder is a small network trained to rewrite a hidden state as a sparse combination of learned directions. Think of it as a very large dictionary where any one token only uses a few words.

Given a hidden state $h \in \mathbb{R}^{d_{\text{model}}}$, the SAE encodes and decodes it like this:

$$
f(h) = \sigma(W_{\text{enc}} h + b_{\text{enc}}), \qquad \hat{h} = W_{\text{dec}} f + b_{\text{dec}}
$$

Here $f(h) \in \mathbb{R}^{d_{\text{SAE}}}$ is the vector of feature activations, $W_{\text{enc}}$ and $W_{\text{dec}}$ are the encoder and decoder matrices, $b_{\text{enc}}$ and $b_{\text{dec}}$ are biases, and $\sigma$ is a nonlinearity that keeps most entries at exactly zero. Feature $i$ is one coordinate $f_i(h)$, and column $i$ of the decoder is the direction it writes into the model.

Because each feature has an index and often a readable description, an edit made in this basis can be logged. You can say "feature 6345 was reduced at token 17". Whether the description is correct is a separate question, and the paper is careful about that. For background on grading these dictionaries, see [SAEBench](/blog/paper-reading/ai-interpretability/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model).

## The method in one picture

DSPA uses two SAEs at two depths. An early or middle layer SAE reads the prompt and answers "what kind of request is this". A late layer SAE is the place where edits happen, on the grounds that late features have a more direct effect on the words that come out.

![Figure 1 from Wedgwood et al. (2026): the DSPA overview, with offline map construction on the left and prompt-conditional steering at inference on the right](/imgs/blogs/dspa-dynamic-sae-steering-for-data-efficient-preference-alignment-fig1.webp)

The pipeline has an offline stage and an online stage. Offline, it builds a matrix $A$ that links input features to output features. Online, it looks up the rows of $A$ for the current prompt, picks the output features to change, and edits them token by token.

No step needs a gradient. The layer choices are $\ell_{\text{input}} = 7$ and $\ell_{\text{output}} = 24$ for Gemma-2-2B, 9 and 39 for Gemma-2-9B, and 9 and 18 for Qwen3-8B.

## Building the conditional-difference map

### From tokens to densities and gates

The first job is to turn a variable-length text into a fixed-length vector. DSPA uses activation density: the fraction of tokens on which a feature fires at all.

For a prompt $x$ of $T_x$ tokens followed by a response $y$ of $T_y$ tokens:

$$
\rho_i(x) = \frac{1}{T_x} \sum_{t=1}^{T_x} \mathbf{1}\big[f_i(h^{\text{in}}_t) \gt 0\big], \qquad \tilde{\rho}_j(x, y) = \frac{1}{T_y} \sum_{t=1}^{T_y} \mathbf{1}\big[\tilde{f}_j(h^{\text{out}}_{T_x + t}) \gt 0\big]
$$

A tilde marks output-SAE quantities. So $\rho_i(x)$ says how often input feature $i$ was on across the prompt, and $\tilde{\rho}_j$ says how often output feature $j$ was on across the response.

Activation strength is thrown away here. A feature that fires weakly on every token counts the same as one that fires strongly on every token.

Each input feature then gets a gate, $g_i(x) = \mathbf{1}[\rho_i(x) \ge \tau_i]$, where $\tau_i$ is a chosen percentile of that feature's density across the training prompts. The gate says "this prompt uses feature $i$ unusually much". The paper does not report the percentile value in the text.

### The map itself

For every training triple, take the response density of the chosen answer minus that of the rejected answer. Then average those differences separately for each gate:

$$
A = \frac{1}{N} \sum_{k=1}^{N} g(x_k) \, \Delta\tilde{\rho}_k^{\top}, \qquad \Delta\tilde{\rho}_k = \tilde{\rho}(x_k, y_k^{+}) - \tilde{\rho}(x_k, y_k^{-})
$$

$N$ is the number of triples, $y^{+}_k$ and $y^{-}_k$ are the chosen and rejected responses, and $A$ is a $d_{\text{SAE}} \times d_{\text{SAE}}$ matrix. Entry $A_{ij}$ answers one question: among prompts that open gate $i$, does output feature $j$ show up more in good answers or in bad ones?

It is a co-occurrence table. The authors say so directly: it is not a reward model and not a steering policy.

A toy instance makes the arithmetic concrete. Suppose there are two gates (drafting, math), three output features, and four triples. The figure walks one cell through the sum.

![Worked toy example: rows of chosen minus rejected densities are added when a prompt gate is on and divided by four triples to give the conditional-difference map](/imgs/blogs/dspa-dynamic-sae-steering-for-data-efficient-preference-alignment-1.webp)

For the drafting gate and the filler-opener feature, the four contributions are $-0.2$, $-0.1$, nothing (the gate is off) and $-0.1$. They sum to $-0.4$, and dividing by four gives $-0.1$. A negative entry means the feature appears more in rejected answers, so it is a candidate for ablation.

Note that the division is by all $N$ triples, not by the number of triples where the gate is on. A rare gate therefore produces small entries even when its effect is consistent. That matters once several rows are summed, because common gates carry more weight.

The dense matrix would have $d_{\text{SAE}}^2$ entries, which for a width of 16k is about 268 million (author-computed). The authors zero everything below a conservative threshold and report a 99.8% memory saving.

## Steering one prompt

### Choosing features

For a new prompt, DSPA takes the $k_{\text{prompt}} = 32$ input features with the highest density and marks them in a binary vector $\hat{g}(x)$. It then scores every output feature by summing the matching rows of $A$:

$$
s(x) = A^{\top} \hat{g}(x)
$$

The $k_{\text{diff}} = 16$ lowest scores form the ablate set and the 16 highest form the augment set. In the toy example, a prompt that opens both gates gets column sums of $-0.125$, $+0.03$ and $+0.02$ (author-computed). The filler opener is ablated and the clarifying question is the augmentation candidate.

Notice a small mismatch. Training rows are selected by a percentile gate $g$, while inference uses a top-32 selection $\hat{g}$. A feature can rank in a prompt's top 32 without being unusual for that feature, such as a feature that fires on nearly every prompt.

### Editing tokens

At each generated token, DSPA encodes the output-layer state and sets a step size from the loudest latent, $M_t = \max_j \tilde{f}_{t,j}$. Edits apply only to latents already active on this token:

$$
\tilde{f}'_{t,j} = \begin{cases} \max\{\tilde{f}_{t,j} - \alpha M_t, \, 0\} & j \in S_{\text{ablate}}(x), \ \tilde{f}_{t,j} \gt 0 \\ \tilde{f}_{t,j} + \alpha M_t & j \in S_{\text{augment}}(x), \ \tilde{f}_{t,j} \gt 0 \\ \tilde{f}_{t,j} & \text{otherwise} \end{cases}
$$

The model then receives only the change, $h^{\text{out}}_t \leftarrow h^{\text{out}}_t + \tilde{W}_{\text{dec}} (\tilde{f}'_t - \tilde{f}_t)$. Adding the difference keeps the SAE's reconstruction error in place, so an untouched token passes through exactly.

The main experiments are ablation-only with $\alpha = 0.2$. So if the largest active latent is 30, every active latent in the ablate set drops by up to 6.

![Bar chart of one token under ablation-only steering: a weak latent is clamped to zero, a strong one loses a step of six, an inactive one stays at zero and one outside the set is unchanged](/imgs/blogs/dspa-dynamic-sae-steering-for-data-efficient-preference-alignment-2.webp)

The step is an absolute amount, not a fraction. A weak latent at 4 is removed entirely, while one at 18.4 keeps about two thirds of its value. The size of the edit also moves with whatever latent happens to be loudest on that token, even if that latent is unrelated to preference.

### Three ways to restrict an edit

It helps to separate the two restrictions. Prompt-conditioning picks which features are in the set. Token-activity picks which positions get edited.

![Three token by latent grids comparing a static fixed set, a prompt-chosen set and DSPA, showing that only DSPA never edits a latent that is inactive on a token](/imgs/blogs/dspa-dynamic-sae-steering-for-data-efficient-preference-alignment-3.webp)

In this schematic, the static and prompt-conditional versions each make ten edits, many on inactive cells. DSPA makes five, all on cells where the latent was already firing.

One observation of mine, not stated as such in the paper: in the ablation-only mode, the token-active rule costs nothing to enforce. SAE activations are non-negative, so $\max\{0 - \alpha M_t, 0\}$ is zero and the change on an inactive latent is zero anyway. The restriction only does real work when augmenting, where it stops the method from switching a feature on out of nowhere.

So in the headline configuration, the thing separating DSPA from a plain fixed-set ablation is the prompt-conditional choice of features.

## What the theory says, and what it does not

The paper offers a justification for the simple average. It assumes that the chosen-minus-rejected difference has mean $c \, \Sigma \, \beta(x)$, where $\Sigma$ is a shared covariance, $c$ a positive constant and $\beta(x)$ a prompt-dependent preference vector. It also assumes $\beta(x) = B g(x)$, meaning each gate adds its own preference template.

Under those two assumptions:

$$
\mathbb{E}\big[g(x) \, \Delta\tilde{\rho}^{\top}\big]^{\top} = c \, \Sigma \, B \, M, \qquad M = \mathbb{E}\big[g(x) \, g(x)^{\top}\big]
$$

The matrix $M$ records how often gates fire together. If gates rarely co-occur, $M$ is close to diagonal and each row of $A$ is a clean template. If they co-occur often, rows mix several templates.

Two further results follow. Top-k ablation is optimal if utility is linear in output densities and every ablation lowers a density by the same amount $\delta$. And each entry of the estimate concentrates at a rate set by $N_i$, the number of prompts that open gate $i$, so rare gates are noisy.

The authors then test their own assumptions, which is welcome. The chosen-to-rejected covariance trace ratio is 0.907, supporting the shared-covariance idea reasonably well. The additive-gating diagnostic gives weaker support.

They also try the corrections the theory suggests, on a cheaper MT-Bench proxy judged by GPT-OSS-120B.

| Model | Base | DSPA | De-mixing | Diagonal whitening | Both |
|---|---|---|---|---|---|
| Gemma-2-2B | 2.61 | 2.97 | 2.85 | 2.86 | 2.86 |
| Gemma-2-9B | 3.26 | 3.48 | 3.39 | 3.17 | 3.46 |

None of the corrected variants beats the plain rule. The paper reads this as the heuristic being more robust than the idealized model. I would read the theory as a description of when averaging is sensible, not as evidence that it holds in these SAEs.

The optimality result also describes a different intervention from the one that runs. It reasons about a fixed drop in density, while the method subtracts a variable amount of activation. A latent that loses 6 from 18.4 is still active, so its density does not move.

## Results

### Full preference data

The setup uses UltraFeedback (61K prompts with chosen and rejected responses) to build $A$. Base models are SFT checkpoints trained on HH-RLHF, and the SAEs are fine-tuned on HH-RLHF too. Open-ended quality is judged by GPT-4o on MT-Bench and by a Llama-3-70B annotator on AlpacaEval.

![Table 1 from Wedgwood et al. (2026): open-ended and multiple-choice results for DSPA, DPO, RepE, Static-SAE, prompt engineering and the base model on three models](/imgs/blogs/dspa-dynamic-sae-steering-for-data-efficient-preference-alignment-fig2.webp)

The open-ended columns condense into gains over the base model (author-computed from Table 1):

| Model | DSPA on MT-Bench | DPO on MT-Bench | DSPA on AlpacaEval | DPO on AlpacaEval |
|---|---|---|---|---|
| Gemma-2-2B | +0.48 | +0.45 | +1.76 | -1.72 |
| Gemma-2-9B | +0.63 | +0.66 | -1.12 | -3.73 |
| Qwen3-8B | +0.74 | +1.40 | +4.36 | +11.13 |

Read it row by row. On the Gemma models DSPA is level with DPO on MT-Bench, which is a good showing for a method with no weight updates. On Qwen3-8B, DPO gains about twice as much on MT-Bench and much more on AlpacaEval.

The multiple-choice scores barely move for any method, so there is no sign that the edits damage knowledge tasks. The exception worth noting is TruthfulQA on Qwen3-8B, where DSPA scores 42.4 against 45.9 for DPO and 40.9 for the base model.

Static-SAE, which edits one fixed global feature set, lands below the base model on MT-Bench for all three models. The authors take this as support for prompt-conditioning. I am less sure, for a reason covered in the critique.

The DPO runs used standard settings and a limited sweep, as the paper states. Three-seed averages are reported for open-ended scores without any spread, so gaps of a few hundredths should not be ranked.

### Where the MT-Bench gain comes from

The appendix breaks MT-Bench down by category. I turned it into differences against the base model.

![Bar chart of MT-Bench category changes, DSPA minus base model, showing Gemma-2-2B gaining mainly in roleplay and writing and Gemma-2-9B gaining in every category](/imgs/blogs/dspa-dynamic-sae-steering-for-data-efficient-preference-alignment-4.webp)

The two models behave differently. Gemma-2-2B gains 2.55 points on Roleplay and 1.88 on Writing, and loses on Extraction, STEM and Coding. Gemma-2-9B rises in every category, with Extraction up 1.15.

For the 2B model, the average of +0.48 is therefore mostly two style-heavy categories. That fits a method that edits tone and framing.

One inconsistency is worth flagging. MT-Bench has the same number of questions per category, so the mean of the eight category scores should match the overall score. It does for Gemma-2-2B. For Gemma-2-9B the category means come to 4.95 for DSPA, 4.94 for DPO and 4.47 for RepE, while Table 1 reports 5.02, 5.05 and 4.36 (author-computed). The paper does not say whether the breakdown uses one seed or a different turn split.

## Data efficiency and compute

The strongest practical pitch is small data. The authors subsample 250 preference triples, rebuild $A$, and train the weight-updating baselines on the same subset. They add RAHF-SCIT, a two-stage representation fine-tuning method.

![Table 4 from Wedgwood et al. (2026): restricted-data results with 250 preference triples for DSPA, RAHF-SCIT, DPO and RepE](/imgs/blogs/dspa-dynamic-sae-steering-for-data-efficient-preference-alignment-fig4.webp)

DSPA has the top MT-Bench score on Gemma-2-9B (4.82) and Qwen3-8B (4.69), and sits 0.02 behind RepE on Gemma-2-2B. RAHF-SCIT keeps the AlpacaEval lead on all three models, and costs some multiple-choice accuracy on Gemma, for instance 68.8 on HellaSwag against 74.2.

Two readings need care. The text says DSPA and RAHF-SCIT both outperform DPO and RepE under restriction, but on Gemma-2-2B MT-Bench, RAHF-SCIT (3.71) is below DPO (3.91) and RepE (3.97). And the Gemma-2-2B DSPA score of 3.95 is only 0.04 above the base model's 3.91, compared with 4.39 on full data.

So "robust with 250 samples" holds for the two larger models and is thin for the small one.

A further sweep on Gemma-2-2B shows DSPA staying flat down to 100 triples while RAHF-SCIT falls off sharply.

![Figure 3 from Wedgwood et al. (2026): MT-Bench on Gemma-2-2B as the number of preference triples shrinks, DSPA against RAHF-SCIT](/imgs/blogs/dspa-dynamic-sae-steering-for-data-efficient-preference-alignment-fig3.webp)

A flat curve is what you would expect if the selected features are common ones. Their density differences settle after few samples. It also suggests the map saturates early, so more data does not buy much.

On cost, the paper estimates model FLOPs. Building $A$ needs three forward passes per triple, about $8 \times 10^{13} N$ for an 8B model at 1,000 tokens per segment. RAHF comes to $3.58 \times 10^{14} N$, a ratio of 4.47.

Measured wall-clock on one H200 with Gemma-2-9B was larger: 46 minutes and 33.1 GB peak memory for DSPA, against 8 hours 50 minutes and 140.8 GB for RAHF. For DPO, a full-data Qwen3-8B run took nearly 12 hours on four L40S GPUs, and $A$ took about one fifteenth of that wall-clock on a single one.

These figures count only the alignment step. They leave out SAE fine-tuning on HH-RLHF, which the method relies on, and the per-token SAE encode and decode at inference, for which the paper gives no latency number.

## What the edited features are

Because the edits are indexed, the authors can ask what they are. They rank output features by $\sum_i A_{ij}$, take 50 from each end, and have gpt-5-mini describe and categorize them.

| Category | Ablate set | Augment set | Random SAE features |
|---|---|---|---|
| Content | 5 | 7 | 18 |
| Discourse | 34 | 28 | 15 |
| Grammatical | 10 | 10 | 11 |
| Structure | 1 | 5 | 6 |

Discourse features are about twice as common as in the random sample, and content features are far rarer. Examples from the ablate side include filler phrases that smooth conversation, polite openers, and first-person statements of opinion.

The one clearly safety-related entry is feature 10776, "questions or statements involving illegal or clearly harmful activities", second in the ablate list. That is a description of the label, not a measurement of safety behavior. No safety benchmark is run.

The labels also depend on the dictionary. The appendix reports that index 10776 reads as "hedging or clarification language" in the base SAE, before fine-tuning. That is a useful reminder that these are approximate readings by a language model.

## Ablations

The design choices were checked with the cheap GPT-OSS-120B judge, whose scores are not comparable to the headline GPT-4o ones.

- **Ablate or augment.** Augmenting alone is weak on both Gemma models. Ablating alone is best on Gemma-2-2B. On Gemma-2-9B, doing both reaches 3.60 against 3.48 for ablation only, but not consistently across layer pairs, so the authors keep ablation only.
- **Layers.** The input layer matters more than the output layer on Gemma-2-2B. Gemma-2-9B depends strongly on both.
- **Feature count and strength.** The best values were $k_{\text{diff}} = 16$ and $\alpha = 0.2$. Large $\alpha$ hurts badly when augmenting, because ablation has a floor at zero and augmentation has no ceiling.
- **Fine-tuned SAEs.** No difference on Gemma-2-2B (2.73 against 2.73). On Gemma-2-9B ablate-only, 3.48 against 3.04 with the public Gemma Scope SAEs.
- **Other preference sources.** Maps built from 1,000 PRISM or 1,000 LMSYS pairs score close to the UltraFeedback one and above the base model.

The SAE result deserves a second look. On Gemma-2-9B the margin over the base model on this proxy is 0.22 (3.48 against 3.26). With public SAEs the ablate-only score of 3.04 is below that base value (author-computed comparison). The custom SAE also concentrates the selected features: the union of top candidates shrinks from 183 and 186 features to 76 and 83.

A small personalization study in the appendix is modest. On a deterministic style rubric, DSPA alone moves the base score from 2.400 to 2.539, behind a plain instruction (2.573) and five-shot examples (2.875). Stacking DSPA on five-shot examples gives the best number, 3.173.

## Critique

**What is strong.** The method is simple enough to reimplement from the equations, needs no gradients, and leaves a trace of every edit. The paper reports unfavorable results, including the Qwen3-8B gap to DPO and the AlpacaEval drop on Gemma-2-9B. It also tests its own theoretical assumptions and prints the variants that did not help.

**The missing control.** Static-SAE differs from DSPA in how features are chosen, whether the choice depends on the prompt, and the steering scale (0.5 in the baseline table against $\alpha = 0.2$). Its collapse to 3.49 and 3.24 suggests over-steering may be part of the story. The clean test is DSPA with $\hat{g}(x)$ replaced by one global gate vector, everything else fixed.

**Selection on the test benchmark.** Layers, $k_{\text{diff}}$, $\alpha$ and the steering mode are chosen by scores on MT-Bench prompts, under a different judge. I found no held-out prompt split described for these choices. MT-Bench is then the headline metric where DSPA looks best, and AlpacaEval is where it looks mixed.

**Judge sensitivity.** The method mostly edits openers and framing, which is exactly what LLM judges are known to react to. The authors argue against a pure length explanation because Gemma outputs are slightly shorter. Length is only one style confound, and there is no human evaluation.

**Density is a blunt statistic.** Counting whether a feature fired, over the whole response, cannot see where it fired. An opener feature that helps once and hurts when repeated gets one number. Common function-word features will also dominate any density difference, and several of the top augment features are described as exactly that.

**What would change my mind.** I would treat prompt-conditioning as established if a global-gate version of DSPA, tuned with the same budget, lost clearly to the prompt-conditional one on MT-Bench and AlpacaEval with hyperparameters chosen on a held-out set. If the global version matched it, the result would be that ablating a fixed list of filler features helps a little, which is still useful but a smaller claim.

## What to take away

DSPA is best read as a cheap, inspectable nudge on response style. It is a reasonable thing to try when you have a few hundred preference pairs, good SAEs at two layers, and no budget to train.

It is not a replacement for preference training where that is affordable, and it is not a safety mechanism. The authors say both.

The idea worth borrowing is the lookup table itself. A prompt-indexed count of which features separate good from bad answers is easy to build and easy to audit, even if you never steer with it. Related work trains the steering direction instead of counting it, as in [SAE-SSV](/blog/paper-reading/ai-interpretability/sae-ssv-supervised-steering-in-sparse-representation-spaces-for-reliable), or restricts edits to individual activations, as in [fine-grained activation steering](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more).

## References

- James Wedgwood, Aashiq Muhamed, Mona T. Diab, Virginia Smith. [DSPA: Dynamic SAE Steering for Data-Efficient Preference Alignment](https://aclanthology.org/2026.emnlp-main.169/). EMNLP 2026, pages 3879 to 3898.
- Code released by the authors: [github.com/jtbwedgwood/dspa](https://github.com/jtbwedgwood/dspa).
- On this site: [SAEBench](/blog/paper-reading/ai-interpretability/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model), [SAE-SSV](/blog/paper-reading/ai-interpretability/sae-ssv-supervised-steering-in-sparse-representation-spaces-for-reliable), [Fine-grained activation steering](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more).
