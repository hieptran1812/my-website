---
title: "SAEMark: Watermarking LLM Text by Choosing Sentences With Sparse Autoencoder Scores"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How SAEMark hides a user ID in LLM output without touching logits, by sampling many sentences and keeping the one whose sparse-autoencoder score matches a keyed target, and what its theory and tables do and do not support."
category: "paper-reading"
subcategory: "AI Interpretability"
tags:
  - paper-reading
  - sparse-autoencoders
  - llm-watermarking
  - rejection-sampling
  - multi-bit-watermark
  - gemma-scope
  - ai-safety
  - neurips-2025
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "SAEMark: Steering Personalized Multilingual LLM Watermarks with Sparse Autoencoders"
  authors: "Zhuohao Yu, Xingru Jiang et al. (Peking University)"
  venue: "NeurIPS 2025"
  url: "https://arxiv.org/abs/2508.08211"
---

> [!tldr]
> - **What it claims.** You can stamp a user ID into LLM text without seeing logits or changing weights. Sample many candidate sentences, score each with a sparse autoencoder (SAE), and keep the one whose score is closest to a target derived from the key.
> - **Headline numbers.** 99.7% F1 on English (C4), 99.2% on Chinese, 66.3% on Python code, at a 1% false positive rate, with the best GPT-4o-judged quality among the watermarks compared (67.6%).
> - **Most interesting idea.** An interpretability tool becomes a measuring instrument. The SAE is never used to explain anything. It only turns a sentence into one stable number.
> - **Where it is weaker than it reads.** It is not the best detector on every dataset in its own table. The "worst case" in the theory is not the worst case (by my calculation the true worst case is about 81% per sentence at 50 candidates, not 99.2%). Paraphrasing by an LLM is never tested.

A text watermark is a hidden pattern that lets a provider say "this came from our model", or in the stronger form, "this came from account 12345". The paper, [SAEMark](https://arxiv.org/abs/2508.08211), goes after the stronger form. I read the arXiv v2 text (January 2026), which carries the NeurIPS 2025 footer.

The usual way to watermark is to nudge the next-token probabilities. That needs access to logits, and it distorts the text. SAEMark instead leaves generation alone and only chooses among outputs.

## The problem with existing watermarks

The best-known scheme, often called KGW after its first authors, splits the vocabulary into a "green" and a "red" list at each step, using a hash of the previous tokens. It then raises the logits of green tokens. A detector counts green tokens and runs a significance test.

This works well on fluent English. It has three weaknesses that the paper targets.

- **White-box access.** You must edit logits inside the decoder. A company calling a closed API cannot do that.
- **Quality cost.** Pushing probability mass toward a random half of the vocabulary sometimes forces a worse word.
- **Low-entropy text.** In code there is often only one sensible next token. A green-list bias then either does nothing or breaks the program.

The multi-bit setting is harder still. A zero-bit (or "single-bit") watermark answers one question: is this watermarked? A multi-bit watermark must recover a message $m \in \{0,1\}^b$, for example a user identifier. A few hundred tokens have to carry enough signal to pick one user out of thousands.

SAEMark frames generation and detection as two functions:

$$
y = \text{Mark}(M, x, k, m), \qquad \text{Detect}(k, y') \to m \ \text{ or } \ \bot
$$

Here $M$ is the language model, $x$ the prompt, $k$ the secret key, $y$ the output, $y'$ any text you want to check, and $\bot$ means "no watermark found". The paper's threat model is narrow and stated plainly. It targets attribution by whoever holds the key, and it does not claim the scheme resists forgery if keys leak.

## The one idea: select, do not modify

The core mechanism needs no SAE at all. It needs any deterministic function that maps a chunk of text to one number, where natural text gives numbers with a predictable spread.

The procedure for generation is short.

1. Use the key to seed a random generator, and draw one target value $\tau_i$ for each sentence position $i$.
2. At position $i$, ask the model for $N$ candidate sentences.
3. Score every candidate, and keep the one whose score is closest to $\tau_i$.
4. Append it and move to the next position.

The paper calls a chunk a "unit": a sentence for prose, a function block for code. Each unit carries one symbol of the hidden signal.

![Three number lines, one per sentence, showing five candidate scores and the one kept because it is nearest the keyed target (illustrative numbers)](/imgs/blogs/saemark-steering-personalized-multilingual-llm-watermarks-with-sparse-1.webp)

The figure uses invented numbers, but the logic is the paper's. No token is altered. Every sentence that ships is a sentence the model actually produced, so any quality cost comes only from preferring one sample over another for a reason unrelated to quality.

An analogy: a choir director who cannot coach singers can only ask each singer for several takes and keep the one matching a secret score. The singing stays natural, yet the sequence of picks spells something.

![Figure 1 from Yu et al. (2025): the SAEMark pipeline, with generation on the left, detection on the right and the SAE feature extractor underneath](/imgs/blogs/saemark-steering-personalized-multilingual-llm-watermarks-with-sparse-fig1.webp)

The paper's overview shows the same loop. A user ID is hashed into a watermark key, the key yields a target sequence, and rejection sampling fills it. Detection repeats the target generation and compares it with the measured scores.

Two words need care here. "Rejection sampling" in statistics usually means accepting samples with a probability that reshapes a distribution. Here it is simpler: draw $N$, keep the nearest, discard the rest. It is best-of-$N$ with an unusual judge.

### The formal sketch of the pieces

The general framework normalizes every raw statistic $s(u)$ of a unit $u$ through its empirical cumulative distribution on natural text:

$$
z(u) = \hat{F}_S\big(s(u)\big)
$$

$\hat{F}_S$ is the empirical CDF, so $z(u) \in [0,1]$ is roughly uniform for unwatermarked text. That is a standard trick. It makes the rest of the machinery independent of where $s$ came from.

Generation then picks, from the candidate set $X$,

$$
x_{\text{best}} = \arg\min_{x \in X} \big| \hat{F}(s(\phi(x))) - \tau_i \big|
$$

where $\phi$ is the feature extractor. If the finished text fails an alignment check (described below), the whole attempt is retried, up to a fixed number of attempts.

## Why a sparse autoencoder

The framework needs a number that is deterministic, meaningful, and well behaved. The paper gets it from an SAE.

A short primer for readers who have not met one. A language model's hidden state $h_t$ at token $t$ is a dense vector where many concepts are mixed together. An SAE is a small network trained to rewrite $h_t$ as a long, mostly-zero vector $f_t$, one slot per learned feature, such that the original can be rebuilt:

$$
f_t = \text{SAE}_l(h_t), \qquad \mathcal{L} = \lVert h_t - \text{Dec}(f_t) \rVert^2 + \lambda \lVert f_t \rVert_1
$$

The first term asks for faithful reconstruction. The second, with weight $\lambda$, pushes most entries to zero. The resulting features often fire on recognizable things, such as function definitions or a colour concept. If you want the longer treatment of how well these features behave, see [the study of SAE probes against plain logistic regression](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing) and [the case that dense SAE latents are real features](/blog/paper-reading/ai-interpretability/dense-sae-latents-are-features-not-bugs).

The setup is this. The **anchor model** is Gemma-2B, read at layer 20 of the residual stream, with a pretrained Gemma Scope SAE of width 16,384. The anchor is separate from the model that writes the text (Qwen2.5-7B-Instruct in the main run). The anchor only reads finished sentences, which is why the generator can sit behind an API.

The paper also claims SAE features fire across languages for equivalent concepts, which would explain why one extractor handles English and Chinese. That is a property inherited from prior SAE work, and this paper does not test it directly.

## The Feature Concentration Score

The number that SAEMark steers is the Feature Concentration Score, or FCS. The intuition is that focused text puts its activation into a consistent handful of features, while loose text spreads it around.

The computation has four steps.

1. For each token $t$, zero out "background" features with a mask $m$, then take the single strongest remaining feature.
2. Collect those winners across the unit into a set $S$, removing duplicates.
3. Add up the activation of the features in $S$ over every token.
4. Divide by the total activation of all features over every token.

$$
\text{FCS}(T) = \frac{\sum_{t=1}^{n} \sum_{i \in S} \phi_{t,i}}{\sum_{t=1}^{n} \lVert \phi_t \rVert_1}, \qquad S = \big\{ \arg\max_i (\phi_t \odot m)_i : t = 1,\dots,n \big\}
$$

$\phi_{t,i}$ is the activation of feature $i$ at token $t$, $n$ is the number of tokens, $\odot$ is elementwise multiplication, and $\lVert \phi_t \rVert_1$ is the sum of all activations at token $t$. So the score is the fraction of activation mass held by the features that "won" somewhere in the unit.

![A toy heatmap of four tokens against five features: each row's strongest unmasked feature is circled, those columns are summed, and the ratio gives the score](/imgs/blogs/saemark-steering-personalized-multilingual-llm-watermarks-with-sparse-2.webp)

The toy grid above is mine. Three features win at least once, their columns sum to 3.7, all cells sum to 7.0, and the score is 0.53. Real scores are much lower, because an SAE of width 16,384 spreads activation across far more slots than four.

Note that the mask affects who wins but not the denominator. Activation in a masked "punctuation" feature still counts in the total, so the mask only stops it from being chosen.

The paper reports that FCS is close to normal on natural text, with mean $\mu = 0.142$ and standard deviation $\sigma = 0.029$. It backs this with normality tests (K² p-value 0.113, KS p-value 0.730).

![Figure 3 from Yu et al. (2025): the distribution of the Feature Concentration Score with a fitted normal curve and a Q-Q plot](/imgs/blogs/saemark-steering-personalized-multilingual-llm-watermarks-with-sparse-fig2.webp)

Those p-values mean the tests failed to reject normality, not that normality is proven. The Q-Q plot bends slightly at both ends, which matters later, because the tails are where targets are hardest to hit.

One implementation detail is underspecified. The mask "excludes background SAE features, like those related to punctuation or basic grammar", but the paper does not say how features are labelled background or how many are removed. The ablation shows it matters a lot: without it the detection AUC falls from about 1.0 to 0.845.

## Detection: an alignment check, then a test

The detector segments the suspect text, computes each unit's score, and compares the sequence against the target sequence of every candidate key. It does not decode bits from the text. It tries keys one by one.

Before any statistics, a candidate key must pass two filters. Let $\{z_i\}$ be the observed scores and $\{\tau_i\}$ the key's targets.

$$
R_{\min} \lt \frac{z_{\max} - z_{\min}}{\tau_{\max} - \tau_{\min}} \lt R_{\max}, \qquad \frac{\big|\{ i : \tau_i \in [z_{\min}, z_{\max}] \}\big|}{M} \ge O_{\min}
$$

The paper sets $R_{\min} = 0.95$, $R_{\max} = 1.05$ and $O_{\min} = 0.95$, with $M$ the number of units. The first filter says the two sequences must span about the same width. The second says nearly every target must fall inside the observed span.

![Two panels comparing a right key and a wrong key against the same observed scores: the wrong key fails the range ratio and leaves one target outside the band](/imgs/blogs/saemark-steering-personalized-multilingual-llm-watermarks-with-sparse-4.webp)

The diagram uses invented numbers. With the configured $M = 10$ units, a 95% overlap requirement means all 10 targets must be inside the band, since 9 of 10 is only 90%. That is my arithmetic, and it makes the filter stricter than "95%" suggests.

Keys that survive go to a Student's t-test, and the key with the highest statistic wins. If none survives, the text is declared unwatermarked.

There is a problem with the algorithm as written. The pseudocode adds a key when the t-statistic is large and the p-value is below $\alpha$. In an ordinary t-test on two sets of numbers, a large statistic means they **differ**, which is the opposite of a match. A correlation t-test would make sense (large statistic means the sequences move together), but the paper does not say which test it means. Check the released code before reimplementing this step.

## The theory, and where the worst case really is

The analysis asks a clean question. Suppose raw scores are $\mathcal{N}(\mu, \sigma^2)$, the target $\tau$ lies in $[\mu - 2\sigma, \mu + 2\sigma]$, and a candidate counts as a hit if it lands within a relative tolerance $k$ of the target. With $N$ independent candidates:

$$
P\big(\exists j : |S_j - \tau| \le k\tau\big) \ge 1 - (1 - p_{\min})^N
$$

$S_j$ is the score of candidate $j$, and $p_{\min}$ is the smallest single-candidate hit probability over the allowed targets. The paper takes the worst case to be the upper edge $\tau = \mu + 2\sigma$, where

$$
p_{\min} = \Phi\!\Big(2(1+k) + \tfrac{k\mu}{\sigma}\Big) - \Phi\!\Big(2(1-k) - \tfrac{k\mu}{\sigma}\Big)
$$

and $\Phi$ is the standard normal CDF. With $k = 0.1$ it reports over 99% success at 50 candidates, 85.32% at 20, and 61% at 10. I reproduced all three.

The trouble is the word "worst". The window has half-width $k\tau$, which **scales with the target**. At the upper edge the target is about 0.200, so the window is wide. At the lower edge $\tau = \mu - 2\sigma = 0.084$, the window is less than half as wide, and the density there is just as thin.

| Target (my computation) | Single-candidate hit | $N = 10$ | $N = 20$ | $N = 50$ |
|---|---|---|---|---|
| $\mu - 2\sigma = 0.084$ | 0.033 | 28% | 48% | 81% |
| $\mu - \sigma = 0.113$ | 0.189 | 88% | 99% | 100% |
| $\mu = 0.142$ | 0.376 | 99% | 100% | 100% |
| $\mu + \sigma = 0.171$ | 0.285 | 97% | 100% | 100% |
| $\mu + 2\sigma = 0.200$ (paper's case) | 0.092 | 62% | 85% | 99% |

![Success probability against the number of candidates for three targets, showing that the lower edge target lags far behind the upper edge the paper calls worst](/imgs/blogs/saemark-steering-personalized-multilingual-llm-watermarks-with-sparse-3.webp)

So the published bound is not a lower bound. By my calculation the real worst case at 50 candidates is about 81% per sentence, not 99.2%. The fix is easy: use an absolute tolerance, or quote the minimum over both edges.

The paper then says that because each text has several units, "overall success rates significantly exceed these per-unit bounds". If every unit must hit, multiplying goes the other way: $0.61^{10}$ is under 1%. Retries and a detector that tolerates misses may rescue the real system, but the sentence as written is not a derivation. The bound also assumes independent candidates within a position, and the paper notes that sequential generation breaks independence across positions.

A second mismatch sits between theory and method. The theory works on raw scores with targets in $[\mu - 2\sigma, \mu + 2\sigma]$. The algorithm compares $\hat{F}(s)$, a value in $[0,1]$, against the target. In CDF space the hard-target problem looks different again, and the paper does not connect the two.

## Experimental setup

Four datasets cover three kinds of text.

| Dataset | Task | Language | Samples |
|---|---|---|---|
| C4 | continuation | English | 500 |
| LCSTS | summarization | Chinese | 500 |
| MBPP | code generation | Python | 257 |
| PandaLM | instruction following | English | 169 |

The main generator is Qwen2.5-7B-Instruct at temperature 0.7, with $N = 50$ candidates, $M = 10$ units, up to 20 new tokens per unit, and 15 attempts. A full output is therefore at most about 200 tokens. Baselines are the single-bit methods from the MarkLLM toolkit (KGW, EXP, UPV, Unigram, DIP, Unbiased, SynthID, SWEET) and Waterfall as the multi-bit competitor. All detection numbers are at a 1% false positive rate.

## Results: detection and quality

![Table 2 from Yu et al. (2025): detection accuracy, recall and F1 on four datasets and a quality win rate for all compared watermarks](/imgs/blogs/saemark-steering-personalized-multilingual-llm-watermarks-with-sparse-fig3.webp)

The F1 figures that carry the story, copied from that table:

| Method | C4 (English) | LCSTS (Chinese) | MBPP (code) | PandaLM |
|---|---|---|---|---|
| KGW | 99.2 | 99.1 | 48.0 | **88.8** |
| EXP | 99.5 | **99.3** | 28.4 | 74.2 |
| SWEET | 99.6 | 0.0 | 62.4 | 86.2 |
| Waterfall (multi-bit) | 93.2 | 95.1 | 11.6 | 63.7 |
| SAEMark (multi-bit) | **99.7** | 99.2 | **66.3** | 84.6 |

Two readings are fair. SAEMark is clearly the best multi-bit method here, beating Waterfall by 6.5 points of F1 on English and 54.7 on code. It is competitive with the single-bit methods while solving a harder problem.

The stronger claim in the text, superior accuracy across all domains, does not survive the table. On Chinese, EXP scores 99.3 against SAEMark's 99.2. On PandaLM, SAEMark at 84.6 trails both KGW (88.8) and SWEET (86.2).

Code is also not solved. Recall on MBPP is 50.2%, so about half of the watermarked programs go undetected. It is the best number in the column, and it is still a coin flip per program.

On quality, the pairwise GPT-4o win rate on PandaLM is 67.6% for SAEMark against 41.5% for KGW and 46.4% for Waterfall. A second test with the BIGGen-Bench judge on a 1 to 5 scale reports:

| Generator | Unwatermarked | SAEMark | KGW | Waterfall |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct | 4.13 | 4.05 | 3.97 | 4.02 |
| Llama-3.2-3B-Instruct | 3.69 | 3.85 | 3.56 | 3.62 |
| gemma-3-4b-it | 4.26 | 4.23 | 3.98 | 4.19 |

SAEMark scores highest of the three watermarks in every row, and on Llama it even scores above the unwatermarked text. No error bars are given, so I would treat the Llama gain as judge noise or a mild best-of-50 effect.

## Cost, capacity and attacks

**Candidate count.** The paper's ablation on C4 gives F1 of 86.8, 98.0, 98.7 and 99.7 at $N$ = 5, 10, 20 and 50. Ten candidates already get most of the way.

The accuracy row in that small table does not add up. At $N = 5$ it lists accuracy 98.7 with recall 77.4. On a balanced set at 1% false positive rate, accuracy would be about 88%, which is my estimate. The F1 row is the one to trust.

**Latency.** The paper reports SAEMark at 1.00 times baseline latency, against 3.24 for KGW and 3.29 for DIP. The argument is that selection needs no logit hooks, so it runs on optimized servers with batched sampling and prefix caching. The text calls 1.00 "baseline latency" without saying what the baseline is. It cannot mean that 50 candidates cost the same as one unwatermarked generation in compute. I read it as a normalization to SAEMark itself, in wall-clock time, on their stack.

![Figure 5 and Figure 6 from Yu et al. (2025): ROC curves under text attacks, and accuracy against number of users compared with Waterfall](/imgs/blogs/saemark-steering-personalized-multilingual-llm-watermarks-with-sparse-fig4.webp)

**Capacity.** Accuracy stays above 90% up to 10 bits, or 1,024 users, and the paper states 75% at 13 bits, or 8,192 users. Note what "bits" means here. There is no decoder that reads bits out of the text. A key is hashed from user information, and the detector tests every candidate key. Cost grows linearly with the number of users, and each extra key is one more chance of a false match. The paper reports no false positive rate for the multi-key search.

**Attacks.** The ROC curves give these areas under the curve.

| Attack | 5% | 10% | 15% |
|---|---|---|---|
| Word deletion | 0.949 | 0.858 | 0.802 |
| Synonym substitution | 0.960 | 0.871 | 0.776 |
| Context-aware substitution | 0.992 | 0.976 | 0.953 |

The appendix adds context-aware substitution up to 50%, where AUC is still 0.823.

Read the appendix before quoting the deletion numbers. The main-text figures use a "keep structure" version of deletion, which preserves sentence boundaries. With ordinary deletion that disturbs structure, AUC drops to 0.901 at 5% and 0.825 at 10%. This is the attack a method built on sentence segmentation should fear most. The appendix prose also says the structure-preserving attack bypasses detection "more effectively", while its own numbers show the reverse.

The paper says SAE features give inherent robustness against paraphrasing. No LLM paraphraser is run. Word deletion and word swaps are much weaker than asking another model to rewrite the passage, which would change sentence boundaries, scores and order all at once.

## What the ablations say

![Figure 7 from Yu et al. (2025): multi-bit accuracy with the alignment filters removed or loosened, and ROC curves for other values of the score mean and spread](/imgs/blogs/saemark-steering-personalized-multilingual-llm-watermarks-with-sparse-fig5.webp)

The left panel removes the two filters. Below roughly 100 users the variants are close. Beyond that, dropping both filters costs the most, which supports the idea that the filters mainly cut false matches when many keys are tried.

The right panel changes the assumed $(\mu, \sigma)$. The calibrated pair reaches AUC 1.00, while (0.20, 0.04) gives 0.84, (0.30, 0.06) gives 0.51 and (0.05, 0.02) gives 0.58. So the method depends on calibrating the score distribution. The legend lists the good pair as (0.13, 0.02), not the (0.142, 0.029) of the text, and the paper does not explain the difference.

That dependence has a practical consequence. A distribution measured on general web text may drift for legal contracts, chat slang or a different programming language. The paper shows one set of parameters across its datasets, and it does not report what happens under drift.

## Critique

**What is strong.** The selection-only design is clean and practical. It needs no training, works with a closed generator, and keeps the text as something the model really wrote. The framework separates the statistic from the watermark, so a better feature score can be dropped in. Code, where logit methods struggle, sees a real gain over Waterfall.

**What is weak.**

- The theoretical bound is not a bound, as shown above.
- The test in the pseudocode is unspecified, and read literally it points the wrong way.
- The interpretability part is thin. Any deterministic, roughly normal statistic would fit the framework, and no experiment compares FCS with a simpler one.
- Robustness is tested against weak edits, with the gentlest deletion variant in the main text.
- Security claims (key privacy, resistance to collusion) are stated as targets with no attack experiments.

**The missing ablation** is the one I most want. Replace FCS with a cheap statistic, such as mean token log-probability under a small model, or a random projection of its hidden state, and rerun the pipeline. If detection is just as good, the SAE is not the active ingredient, and the contribution is "best-of-$N$ watermarking". That would still be useful, but it would be a different paper. This question is close to the one raised for SAE steering by [detection probes on hidden representations](/blog/paper-reading/ai-interpretability/steer-to-detect-probing-hidden-representations-for-detection-of-llm-generated), where simple readouts of activations turn out to carry a lot of signal.

**What would change my mind.** If an LLM paraphraser left most of the 99.7% F1 intact, and the same pipeline with a random-feature score did clearly worse, I would accept both the robustness story and the claim that SAE features are what make it work.

## If you want to use this

- Budget for calibration. Measure $\mu$ and $\sigma$ on text like yours before you trust the detector.
- Keep the target range conservative at the low end, or switch to an absolute tolerance.
- Treat the 15-attempt retry loop as part of the latency budget, and measure it on your own serving stack.
- Do not rely on this for adversarial provenance. It suits honest-but-curious settings, such as tracing which account produced a leaked block of text that nobody rewrote.
- Short outputs carry little signal. The paper notes that multiple-choice answers cannot be watermarked, and the same applies to one-line replies.

## References

- Zhuohao Yu, Xingru Jiang, Weizheng Gu, Yidong Wang, Qingsong Wen, Shikun Zhang, Wei Ye. *SAEMark: Steering Personalized Multilingual LLM Watermarks with Sparse Autoencoders*. NeurIPS 2025. [arXiv:2508.08211](https://arxiv.org/abs/2508.08211), [NeurIPS page](https://neurips.cc/virtual/2025/poster/115585), [project page and code](https://zhuohaoyu.github.io/SAEMark)
- [Are Sparse Autoencoders Useful? A case study in sparse probing](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing)
- [Dense SAE latents are features, not bugs](/blog/paper-reading/ai-interpretability/dense-sae-latents-are-features-not-bugs)
- [Steer to Detect: probing hidden representations to detect LLM-generated text](/blog/paper-reading/ai-interpretability/steer-to-detect-probing-hidden-representations-for-detection-of-llm-generated)
