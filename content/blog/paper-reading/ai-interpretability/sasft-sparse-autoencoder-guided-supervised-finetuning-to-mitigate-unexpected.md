---
title: "SASFT: using an SAE feature as a training signal to stop unwanted code-switching"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How a sparse autoencoder feature for Chinese, Korean or Russian becomes a one-line auxiliary loss during supervised fine-tuning, what the tables show, and where they disagree with the claims."
tags: ["paper-reading", "ai-interpretability", "sparse-autoencoders", "code-switching", "multilingual", "fine-tuning", "sasft", "activation-steering", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "SASFT: Sparse Autoencoder-guided Supervised Finetuning to Mitigate Unexpected Code-Switching in LLMs"
  authors: "Boyi Deng, Yu Wan, Baosong Yang, Fei Huang, Wenjie Wang, Fuli Feng"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2507.14894"
---

> [!tldr]
> - **Claim.** When a language model suddenly drops a Chinese, Korean or Russian word into an answer that should be in another language, the sparse autoencoder (SAE) feature for that language is running unusually high just before it happens.
> - **Method.** SASFT adds one term to ordinary supervised fine-tuning (SFT): keep that feature's raw encoder value below its usual average whenever the training text is in some other language.
> - **Headline result.** Across 5 models and 30 settings, the switching rate falls by more than 50% against plain SFT in 23 of 30 cells.
> - **Where to be careful.** The abstract says "consistently" more than 50%, two cells have a baseline that beats SASFT, several printed percentages do not match the printed rates, and some benchmark scores drop by several points.

I read the arXiv version 2 (dated 28 February 2026), which carries the "Published as a conference paper at ICLR 2026" header. I did not get the OpenReview PDF, so any difference between the two is unchecked. All numbers below come from that version; anything I computed myself is marked as author-computed.

## The problem: one stray word ruins an answer

Ask a multilingual model a question in English, and most of the time it answers in English. Occasionally it writes a sentence like "The основная concept of machine learning involves" and carries on. The paper calls this **unexpected code-switching**: a piece of another language appears where nobody asked for it.

The rate is low. In the paper's main table the plain SFT baseline ranges from 0.05% to 3.45% of responses. But a user who hits one of those responses sees broken output, and a product serving millions of requests sees many of them.

The authors measure it with a simple indicator. For a target language $l$, prompts $x_1, \dots, x_N$ whose ideal answers should not contain $l$, and a model $L$ whose output on $x_i$ is $P_L(x_i)$:

$$
r = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}\big(\mathrm{CSW}(l, P_L(x_i))\big)
$$

Here $\mathrm{CSW}(l, y)$ is true when text $y$ contains any content in language $l$, and $\mathbb{I}$ turns that into 0 or 1. A response with one Han character and a response fully in Chinese count the same.

Detection is done by writing system, using the GlotScript library. Han characters mean Chinese, Cyrillic means Russian, and Hangul means Korean. That is why the study covers exactly these three targets: a script check cannot tell stray French apart from English.

The goal is then to shrink $r$ while keeping the fine-tuned model close to the original, with "close" measured by scores on multilingual benchmarks.

## Background: what an SAE feature is, and why pre-activation

A transformer passes a vector called the **residual stream** from layer to layer. A sparse autoencoder is a small network trained to rewrite that vector as a mix of many learned directions, only a few of which are switched on at once. The directions are called **features**.

For a residual stream vector $\mathbf{x} \in \mathbb{R}^N$ and an SAE with $M \gg N$ features, the paper writes:

$$
\mathbf{f}(\mathbf{x}) = W_{enc}\,\mathbf{x} + \mathbf{b}_{enc}, \qquad \mathbf{a}(\mathbf{x}) = \mathrm{ReLU}(\mathbf{f}(\mathbf{x})), \qquad \hat{\mathbf{x}} = W_{dec}\,\mathbf{a} + \mathbf{b}_{dec}
$$

- $W_{enc}$ and $\mathbf{b}_{enc}$ are the encoder weights and bias.
- $\mathbf{f}(\mathbf{x})$ is the **pre-activation**: the raw score of every feature, which can be negative.
- $\mathbf{a}(\mathbf{x})$ is the **activation**: the same scores with negatives clipped to zero.
- $W_{dec}$ holds one direction $\mathbf{d}_s$ per feature $s$, and $\hat{\mathbf{x}}$ is the reconstruction.

The analogy I find useful is a sound desk with thousands of faders. The activation tells you which faders are up. The pre-activation also tells you how far below zero the silent ones sit, which is information you lose after clipping.

The authors work with $\mathbf{f}$ for that reason: negative values still carry a projection along the feature direction. It also matters for training, because a ReLU output of zero passes no gradient, while a raw linear score always does.

### Finding the language features

The feature search is borrowed from an earlier paper by several of the same authors (Deng et al., 2025). For each feature $s$ and language $L$, compare its average activation on that language with its average on all the others:

$$
\mu^L_s = \frac{1}{|\mathcal{D}_L|}\sum_{\mathbf{x}\in\mathcal{D}_L} a_s(\mathbf{x}), \qquad \nu^L_s = \mu^L_s - \gamma^L_s
$$

- $\mathcal{D}_L$ is the set of residual vectors from text in language $L$.
- $\mu^L_s$ is the mean activation of feature $s$ on that language.
- $\gamma^L_s$ is the mean of the per-language means over every other language.
- $\nu^L_s$ is the gap. Sort features by it and the top ones are the "language-specific features" for $L$.

A worked example with invented numbers: a feature averages 6.0 on Korean text and 0.2, 0.1 and 0.3 on three other languages. Then $\gamma = 0.2$ and $\nu = 5.8$, so it ranks high for Korean. A feature averaging 6.0 on every language has $\nu = 0$ and is ignored.

The appendix checks that these features are stable across SAE settings. Using six Gemma Scope configurations of different sparsity and width, at layers 19 to 25, the top Chinese and Korean features typically have cosine similarity above 0.85. "Typically" matters: the printed heatmaps include values as low as 0.53 for Chinese at layer 23 and 0.62 for Korean at layer 25.

## The evidence that the feature drives the switch

SASFT rests on three experiments that build from correlation to intervention.

### 1. The feature rises before the switch

The authors collect responses that switched into Chinese, line them up so that position 0 is the first Chinese token, and average the Chinese feature's pre-activation at each position.

![Figure 3 from Deng et al. (2026): average pre-activation of the Chinese feature at token positions around the first switch, for five models](/imgs/blogs/sasft-sparse-autoencoder-guided-supervised-finetuning-to-mitigate-unexpected-fig1.webp)

The curves climb as position 0 approaches. The token just before the switch, position −1, sits higher than tokens four or five steps back.

Two details are visible in the plot and easy to miss. First, "high" is relative: read roughly off the axes, the value at position −1 is still negative in both Gemma models and close to zero in Llama and Qwen3-8B. Second, the biggest jump usually lands on position 0, which is the Chinese token itself, where a Chinese feature ought to fire.

The plot also averages only over responses that did switch. There is no matched curve for similar positions in responses that stayed in one language, so it cannot say how often the same rise occurs without a switch.

### 2. Subtracting the feature reduces switching

The next test is **directional ablation**: push the residual vector backwards along the feature direction.

$$
\mathbf{x}' \leftarrow \mathbf{x} - \lambda\,\mathbf{d}
$$

Here $\mathbf{d}$ is the language feature's decoder direction and $\lambda$ sets the strength. The edit is applied at the final layer, on the token just before the first unwanted one, and generation continues from there.

![Figure 4 from Deng et al. (2026): code-switching ratio relative to no intervention as the Chinese or English feature is subtracted with growing strength](/imgs/blogs/sasft-sparse-autoencoder-guided-supervised-finetuning-to-mitigate-unexpected-fig2.webp)

Subtracting the Chinese feature lowers the Chinese switching ratio steadily as $\lambda$ grows. Subtracting the English feature, the control, barely moves it.

Note what this setup knows in advance. It intervenes exactly one token before a switch that was already observed, so it shows that the direction matters at that point, not that you could run this online.

### 3. Adding the feature creates switching

The appendix runs the reverse test. Take 100 samples with no Chinese, pick a random token, and add $\lambda\mathbf{d}$ instead of subtracting it.

![Figure 22 from Deng et al. (2026): code-switching ratio to Chinese after adding the Chinese or English feature with growing strength](/imgs/blogs/sasft-sparse-autoencoder-guided-supervised-finetuning-to-mitigate-unexpected-fig3.webp)

The Chinese feature induces switching in all five models, and the English feature does almost nothing. I find this the strongest of the three tests, because no observed switch is used to choose the position.

The strengths needed are large and differ widely: up to about 20 for Qwen3, about 120 for Llama and about 600 for Gemma. Gemma-2-2b-it only reaches a ratio near 0.23 even there. There is also no random-direction control, so part of the effect could be that a large enough push in many directions derails a response.

One scope note: these feasibility plots use instruction-tuned versions of Gemma-2 and Llama-3.1, while the training experiments below start from base models.

## SASFT: the method

Ablating at inference time has two problems, the authors argue. Language features live in earlier layers too, so editing only the last one needs a large push that can damage other abilities. And every request then pays for an external hook. So they teach the model to do it itself.

![Figure 5 from Deng et al. (2026): stage one finds language features with an SAE, stage two adds a penalty on the Chinese feature during supervised fine-tuning](/imgs/blogs/sasft-sparse-autoencoder-guided-supervised-finetuning-to-mitigate-unexpected-fig4.webp)

**Stage one** ranks SAE features by $\nu$ and keeps the top ones for the language you want to suppress. **Stage two** runs SFT as usual, and on text in any other language it also reads those features through the frozen SAE encoder and penalizes them when they run high.

The auxiliary loss for a suppressed language $L$ is:

$$
\mathcal{L}_{reduce} = \mathbb{E}_{\mathcal{D}_j \sim \mathcal{D}\setminus\{\mathcal{D}_L\}}\left[\mathbb{E}_{\mathbf{x}\sim\mathcal{D}_j}\left[\sum_{s\in S_L} \mathrm{ReLU}\big(f_s(\mathbf{x}) - \alpha_j\big)\right]\right]
$$

$$
\mathcal{L}_{training} = \mathcal{L}_{cross\text{-}entropy} + \lambda\,\mathcal{L}_{reduce}
$$

- $\mathcal{D}_j$ is training data in language $j$, where $j$ is any language except $L$.
- $S_L$ is the set of top features for $L$.
- $f_s(\mathbf{x})$ is the pre-activation of feature $s$ at this token.
- $\alpha_j$ is a threshold: the pre-estimated average pre-activation on language $j$. The paper's notation shows only the language index, although a sensible implementation needs one value per feature and language.
- $\lambda$ is now the loss weight, a different quantity from the ablation strength above.

Text in language $L$ is excluded, so a model trained to suppress stray Chinese is still free to write Chinese when the data is Chinese.

### Why the threshold is an average and not zero

The loss is a hinge: nothing happens below the threshold, and above it the cost grows in a straight line. Where you put the corner decides which tokens get pushed.

![Penalty against feature pre-activation for a threshold at the average and a threshold at zero](/imgs/blogs/sasft-sparse-autoencoder-guided-supervised-finetuning-to-mitigate-unexpected-1.webp)

Suppose the Korean feature normally sits at −2 on English text. A token at −0.5 is 1.5 above normal, which may be the early warning sign. A zero threshold ignores it, and a threshold at −2 charges it 1.5.

The same logic explains why the loss must use $\mathbf{f}$ and not $\mathbf{a}$. After ReLU, every value between −2 and 0 reads as zero, and there is nothing to push on.

### A worked example

Take six English response tokens and invented pre-activations for one Korean feature, with $\alpha = -2.0$. In the method, that average is estimated in advance over a body of English text, so it is not the mean of these six tokens (which is about −1.53).

![Six tokens with a Korean feature pre-activation each, showing the part above the average threshold that is penalized](/imgs/blogs/sasft-sparse-autoencoder-guided-supervised-finetuning-to-mitigate-unexpected-2.webp)

The excesses above the threshold are 0, 0, 0.8, 0, 2.9 and 0.2, which sum to 3.9. Averaged over the six tokens, as the expectation over $\mathbf{x}$ implies, $\mathcal{L}_{reduce} = 0.65$. With $\lambda = 10^{-3}$, the value the paper reports for Llama-3.1-8B and Qwen3-1.7B, this adds 0.00065 to the loss (my arithmetic on invented inputs).

Almost all of that comes from one token, "AI" at 0.9. Tokens already below average contribute no gradient, so the model is not asked to push the feature ever more negative.

Here is the same step as a sketch. It is my reconstruction from the equations, not the released code.

```python
def sasft_loss(hidden, lang, target_lang, saes, feat_ids, alpha, lam, ce):
    if lang == target_lang:          # writing L in L is not code-switching
        return ce
    reduce = 0.0
    for layer, sae in saes.items():  # the paper uses the last two layers
        x = hidden[layer]            # [tokens, d_model]
        ids = feat_ids[layer]        # top two features for target_lang
        f = x @ sae.W_enc[:, ids] + sae.b_enc[ids]   # no ReLU yet
        excess = (f - alpha[layer][lang]).clamp(min=0)
        reduce = reduce + excess.sum(dim=-1).mean()
    return ce + lam * reduce
```

The paper does not say whether prompt tokens are included in the average or only response tokens, nor exactly how losses from two layers are combined. My sketch sums the layers.

The reason this can work during training is that the gradient flows through the fixed encoder back into the model's weights. After fine-tuning, the SAE is thrown away and inference costs nothing extra.

One general worry applies to any loss on a single direction: the model can satisfy it by moving the same information somewhere the encoder does not look. The paper does not test for that. The drop in output switching says the behaviour changed, not that language selection now works the way the features suggest.

## Experimental setup

| Item | What the paper used |
|---|---|
| Base models | Gemma-2-2B, Gemma-2-9B, Llama-3.1-8B, Qwen3-1.7B, Qwen3-8B |
| SAEs | Gemma Scope, Llama Scope, and the authors' own for Qwen3 |
| Suppressed languages | Chinese, Korean, Russian, one at a time |
| Training sets | 210k or 110k samples: 100k or 50k English, about the same in the target language, plus about 10k others |
| SASFT settings | top 2 features, last 2 layers, $\lambda$ from a grid over $5\times10^{-5}$ to $10^{-2}$ |
| Evaluation prompts | three source languages per target, 8 generations each, 27,568 or 32,448 responses per target |
| Sampling | top-p 0.8, temperature 1.0 |

The three baselines are:

- **SFT**: cross-entropy only.
- **SFT+GRPO**: a reinforcement learning step after SFT, using a reward for staying in the right language, trained on 10k samples.
- **SFT+Penalty**: cross-entropy plus a term that lowers the predicted probability of every token belonging to the unwanted language.

SFT+Penalty is the natural comparison, since it attacks the output tokens directly while SASFT attacks an internal direction. The paper gives the formula for it but not the penalty coefficient it used.

The training times help with cost. For 110k samples on 8 GPUs, plain SFT took between 40 minutes (Qwen3-1.7B) and 11 hours (Gemma-2-9B). The paper does not report the extra overhead of computing the SAE term.

## Results

### Switching rates

The paper's Table 1 gives rates for all 30 combinations. The grid below shows only the SASFT reduction relative to plain SFT, as printed.

![Heatmap of SASFT percent reduction in code-switching rate across five models and six training settings](/imgs/blogs/sasft-sparse-autoencoder-guided-supervised-finetuning-to-mitigate-unexpected-3.webp)

My count agrees with the paper: more than 50% reduction in 23 of 30 cells. The seven that fall short mean the abstract's "consistently reduces unexpected code-switching by more than 50%" is stronger than the table. The mean of the 30 printed reductions is about 64% (author-computed).

| Model | Mean reduction over 6 cells (author-computed) | Smallest | Largest |
|---|---|---|---|
| Qwen3-1.7B | 82% | 55% | 100% |
| Gemma-2-9B | 69% | 47% | 94% |
| Gemma-2-2B | 61% | 43% | 79% |
| Qwen3-8B | 56% | 26% | 83% |
| Llama-3.1-8B | 51% | 19% | 76% |

Against SFT+Penalty, SASFT has the lower rate in all 30 cells. Against SFT+GRPO it is lower in 28.

### Where the text and the table disagree

The paper says SASFT "consistently outperforms GRPO" and bolds SASFT as the best in every block. Two cells say otherwise:

- Llama-3.1-8B, Korean, 210k: GRPO is at 0.37%, SASFT at 0.46%.
- Qwen3-8B, Russian, 110k: GRPO is at 0.06%, SASFT at 0.07%.

Several Qwen3-8B GRPO percentages also fail to match the rates beside them. I recomputed each from the printed values.

| Qwen3-8B, SFT+GRPO cell | Printed rate vs SFT | Printed change | Change from the rates (author-computed) |
|---|---|---|---|
| Chinese, 210k | 0.70 vs 0.96 | −14% | −27% |
| Korean, 210k | 0.22 vs 0.43 | −27% | −49% |
| Chinese, 110k | 0.67 vs 0.83 | −26% | −19% |
| Korean, 110k | 0.12 vs 0.25 | −20% | −52% |

Rounding cannot explain gaps this large. I cannot tell whether the rates or the percentages are wrong.

A smaller mismatch: the ablation table (Table 3) repeats the Gemma-2-2B baselines but gives 0.32% for GRPO and 0.28% for Penalty on Russian 110k, where Table 1 has 0.36% and 0.32%. None of these change the SASFT numbers, but they lower my confidence in the last digit.

### How small the counts are

If the Table 6 totals are the denominators, the rates translate into response counts (author-computed). Qwen3-1.7B on Korean goes from 0.36% of 32,448, about 117 responses, to "0.00%", which means fewer than about 2. Gemma-2-9B on Russian 210k goes from about 33 responses (0.12% of 27,568) to about 3.

So "complete elimination" means no more than rounding can show. No confidence intervals or repeated training seeds are reported, and the 8 generations per prompt are not independent samples.

### Benchmarks

The paper evaluates on MMLU, HumanEval, Flores, HellaSwag, LogiQA, IFEval and MGSM. Its text calls these "six" benchmarks while the tables have seven columns.

Table 2, for Chinese 110k training, is mostly reassuring. Llama-3.1-8B with SASFT gains 3.13 points on MMLU and 4.14 on HumanEval, and most losses are around 2 points or less.

The text says degradation is "usually within 1-2%". The appendix tables for the other five settings contain larger moves in both directions.

![Selected largest benchmark gains and losses of SASFT against plain SFT from the appendix tables](/imgs/blogs/sasft-sparse-autoencoder-guided-supervised-finetuning-to-mitigate-unexpected-4.webp)

The largest loss I found is Gemma-2-9B on Flores translation after Russian 210k training, from 30.51 to 22.93 BLEU. Qwen3-8B loses 4.57 BLEU points on Flores after Korean 210k training, while gaining 8.28 points on HellaSwag in the same run. The figure picks extremes on purpose, so read it as the range of risk and not as the typical case.

Flores is a translation test, where producing the right script is the whole job. A drop there is what I would expect if a suppression loss leaked into legitimate use of a language, though the paper does not test that link.

## Ablations: layers, features and the threshold

### Layers

![Figure 6 from Deng et al. (2026): code-switching ratio to Chinese when SASFT is applied to single layers or to a growing block of final layers](/imgs/blogs/sasft-sparse-autoencoder-guided-supervised-finetuning-to-mitigate-unexpected-fig5.webp)

Solid lines apply the loss to one layer, counted back from the last. Dashed lines apply it to a block ending at the last layer. Blocks are mostly lower and steadier, and single layers tend to get worse as you move earlier.

The curves are jagged, though. Llama's single-layer line spikes several-fold at one layer, which could be instability between runs as much as a property of that layer. With one run per point there is no way to separate them.

The paper's Figure 7 repeats the exercise for features, and several top features together usually beat any single one. The main results use two features and two layers for every model.

### Threshold

Table 3 sets $\alpha = 0$ and calls the variant SASFT-zero. It is weaker than full SASFT in nearly every cell.

| Gemma-2-2B setting | SFT | SASFT-zero | SASFT |
|---|---|---|---|
| Russian, 210k | 0.57 | 0.90 | 0.22 |
| Korean, 210k | 3.45 | 1.99 | 0.73 |
| Chinese, 110k | 0.68 | 0.49 | 0.32 |

The first row is the interesting one: with a zero threshold, switching got 58% worse than plain SFT. That supports the average-threshold design, but it also shows that a mis-set version of this loss can push behaviour the wrong way. The ablation covers only Gemma-2-2B and Qwen3-1.7B.

### The enhancement variant

The authors also tried the mirror image: push **up** the features of the source language, so that an Arabic or Thai conversation stays in its own language. It helped in many cells but lost to the suppression version, and sometimes increased switching (Gemma-2-2B, Arabic to Chinese, +15%). Telling a model what not to use worked better than telling it what to use.

## Critique

**What is strong.** The path from observation to method is short and testable: a feature rises, removing it helps, adding it hurts, so penalize it in training. The method adds nothing at inference, needs only a few lines on top of SFT, and is compared against a direct output-level penalty that it beats in all 30 cells.

**What is weak.**

- The headline sentence overstates the table, and the "consistently outperforms GRPO" sentence has two counterexamples.
- No uncertainty estimates, although many rates correspond to a handful of responses.
- The split used to pick $\lambda$ and the learning rate is not stated. If it was the evaluation prompts, the gains are optimistic.
- GRPO trains on 10k samples and the penalty coefficient is unreported, so baseline tuning is hard to judge.
- Fine-grained switching is only caught across scripts, so mixing between Latin-script languages is untested.
- All models are under 10B parameters, which the authors list as a limitation.

**Missing controls.** I would want the same loss applied to random SAE features with matched activation statistics, and to high-$\nu$ features of an unrelated language. Without these, some of the effect could come from a general regularizing pressure on the last layers.

I would also want a probe for the language information after training. If a linear probe can still predict the upcoming switch from directions outside $S_L$, the model learned to route around the penalty.

**What would change my mind.** If random-feature versions of SASFT cut switching nearly as much, I would treat the SAE as incidental. If three training seeds per cell kept the Llama and Qwen3-8B reductions above zero with room to spare, I would trust the method far more than I do from single runs.

## Takeaways

- A monolingual SAE feature is a cheap, readable signal for "another language is about to appear", and it can be used as a training target instead of an inference-time edit.
- Use pre-activations with a per-language average threshold. The zero-threshold ablation shows that this choice matters.
- Expect a large but uneven reduction: about two thirds on average, under one half in several cells.
- Before adopting it, check translation quality in the language you suppress, not only the switching rate.

## Related reading on this site

- [Do I know this entity?](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models) is one of the two sources SASFT cites for directional ablation.
- [Are sparse autoencoders useful? A case study in sparse probing](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing) is a useful counterweight on when SAE features beat simpler baselines.
- [A is for absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders) explains why one SAE feature may not cover every case of the concept you think it names.

## References

- Boyi Deng, Yu Wan, Baosong Yang, Fei Huang, Wenjie Wang, Fuli Feng. *SASFT: Sparse Autoencoder-guided Supervised Finetuning to Mitigate Unexpected Code-Switching in LLMs.* ICLR 2026. [arXiv:2507.14894](https://arxiv.org/abs/2507.14894) (version 2 read for this post).
- Code and data, as linked in the paper: [github.com/Aatrox103/SASFT](https://github.com/Aatrox103/SASFT).
- Boyi Deng et al. *Unveiling Language-Specific Features in Large Language Models via Sparse Autoencoders.* ACL 2025. The source of the feature ranking score.
