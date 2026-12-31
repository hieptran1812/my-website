---
title: "Attention Floating in Masked Diffusion Models: What Replaces the Attention Sink"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How masked diffusion language models spread their attention anchors across positions, layers and denoising steps, and how far that explains their retrieval gains."
category: "paper-reading"
subcategory: "AI Interpretability"
tags:
  - paper-reading
  - attention-floating
  - masked-diffusion-models
  - diffusion-language-models
  - attention-sinks
  - mechanistic-interpretability
  - retrieval-heads
  - rag
  - acl-2026-findings
author: "Hiep Tran"
featured: true
readTime: 17
image: "/imgs/blogs/revealing-the-attention-floating-mechanism-in-masked-diffusion-models-fig1.webp"
excerpt: "Autoregressive models park attention on one token. Masked diffusion models move their anchors around. This paper maps the movement and links it to better use of retrieved context."
paper:
  title: "Revealing the Attention Floating Mechanism in Masked Diffusion Models"
  authors: "Xin Dai, Pengcheng Huang, Zhenghao Liu, Shuo Wang, Yukun Yan, Chaojun Xiao, Yu Gu, Ge Yu, Maosong Sun"
  venue: "Findings of ACL 2026"
  url: "https://aclanthology.org/2026.findings-acl.404/"
---

> [!tldr]
> **Claim.** Masked diffusion models (MDMs) do not have one fixed attention sink. A few positions still soak up a lot of attention, but they differ by layer, by denoising step and by task. The authors call this *attention floating*.
>
> **Mechanism.** Most of those floating tokens are newlines and end-of-text markers. Shallow and middle layers lean on them, deeper layers shift weight toward content words, and specialised retrieval heads sit mostly in the middle and upper layers.
>
> **Payoff claimed.** With retrieved passages, two MDMs gain about 19.5 average points against 8.5 for two autoregressive baselines.
>
> **My read.** The descriptive findings are interesting and worth reproducing. The causal step from floating to better retrieval is not tested, and several statements in the text are stronger than the paper's own tables.

## The problem: a habit that may not survive without the causal mask

An attention head gives every token a budget of exactly one unit and asks it to split that unit across the tokens it can see. In ordinary left-to-right language models, a surprising share of that budget lands on the very first token, usually the beginning-of-sequence marker. This is the **attention sink**.

A library makes a useful analogy. If every visitor must leave their spare change somewhere, and there is one jar by the only door, the jar fills up. It is not the most interesting object in the building, only the one everybody walks past.

In an autoregressive model (ARM), the first token is that jar. The causal mask lets each token see only itself and earlier tokens, so token number one is visible to everybody. What sinks do once they form is the subject of our post on the [catch, tag, release account of attention sinks](/blog/paper-reading/ai-interpretability/attention-sinks-a-catch-tag-release-mechanism-for-embeddings).

Masked diffusion models remove the door. They start from a sequence made entirely of mask tokens and fill positions in over a series of denoising steps, several at a time. Attention is **bidirectional**, so every position can see every other position at every step.

The training and sampling details are covered in [diffusion language models: architecture, training and finetuning](/blog/machine-learning/large-language-model/diffusion-language-models-architecture-training-finetuning). The question the paper asks is simple. Without a token that is structurally privileged, does the sink survive, move, or disappear?

![Three illustrative attention grids: an autoregressive model keeps one dark first column, while a masked diffusion model's dark columns move between denoising steps](/imgs/blogs/revealing-the-attention-floating-mechanism-in-masked-diffusion-models-1.webp)

The figure above is my own illustration, not data. Read each grid with rows as the token that is looking and columns as the token being looked at. A dark column means many rows are spending their budget on the same target.

## The yardstick: what counts as a floating token

Everything in the paper rests on a small measurement, so it is worth building carefully.

### Average attention received

At layer $\ell$, the model has $m$ attention heads. For one head, the query vector $Q_i$ of token $i$ is compared with the key vector $K_j$ of every token $j$, scaled by the square root of the head dimension $d_h$, and pushed through a softmax over all targets. Averaging over heads gives

$$
A^{\ell}_{i \to j} = \frac{1}{m}\sum_{h=1}^{m} \left[\mathrm{Softmax}\left(\frac{Q_i^{(\ell,h)} K^{(\ell,h)\top}}{\sqrt{d_h}}\right)\right]_j .
$$

The attention that position $j$ *receives* is the average of that quantity over all $n$ source tokens:

$$
A^{\ell}_{j} = \frac{1}{n}\sum_{i=1}^{n} A^{\ell}_{i \to j}.
$$

Because every row sums to one, the values $A^\ell_j$ also sum to one across positions. Each value is a share of a fixed pie.

### The threshold, and a unit problem

A token is flagged as a sink or floating token when its share beats the average share of all the other tokens by a margin $\epsilon$:

$$
A^{\ell}_{j} > \frac{1}{n-1}\sum_{k \neq j} A^{\ell}_{k} + \epsilon .
$$

The paper sets $\epsilon$ to three. Taken literally, with $A$ a probability between zero and one, no token could ever pass. My best guess is that the implementation works in percentage points or some rescaled unit, but the paper does not say, and this matters for anyone trying to reproduce the counts.

Under the percentage-point reading, here is a toy case: eight tokens, with shares chosen by me that add to 100.

![Illustrative bar chart of attention share for eight tokens, where only the newline and end-of-text tokens clear the threshold and together absorb 58 percent](/imgs/blogs/revealing-the-attention-floating-mechanism-in-masked-diffusion-models-2.webp)

The newline holds 31 points. The other seven average about 9.9, so the bar to clear is about 12.9, and it passes. The end-of-text token passes the same way, while the question mark at 10 does not.

The second quantity is the **absorption rate**, which adds up the shares of every flagged position:

$$
\mathrm{Absorb}(S, \ell) = \sum_{j \in S} A^{\ell}_{j} \times 100\% .
$$

Here $S$ is the set of flagged positions, and in the toy case the rate is 58 percent. In an ARM the set is normally one token, the beginning marker. In an MDM it can be several.

One weakness of this pair of definitions is that the margin is fixed while the typical share shrinks as sequences grow. With 1,000 tokens the average share is a tenth of a point, so a margin of three points is a far stricter test than with 20 tokens. The paper does not report how sequence length affects the number of flagged tokens.

## Finding one: the anchors move

The first evidence is visual. Each panel below plots token position on the horizontal axis and denoising step on the vertical axis. A dark vertical streak marks a position that keeps receiving a lot of attention.

![Figure 2 from Dai et al. (2026): attention received per position across denoising steps in shallow and deep layers for a GSM8K case and a 2WikiMQA case](/imgs/blogs/revealing-the-attention-floating-mechanism-in-masked-diffusion-models-fig1.webp)

In the shallow layer (layer zero), several columns are dark, and some form a staircase that drifts to later positions as denoising proceeds. For the 2WikiMQA case the text traces a dominant position from around 17 before step 14, to 34 after it, and to 46 after step 26. In the deepest layer (layer 31) the picture is much sparser, often with one strong column at a different position from the shallow ones.

The two cases also differ from each other. That rules out the simplest alternative, a fixed position that the model has memorised.

My interpretation, which the paper does not test, is that the staircase follows the frontier of unmasking. As masked positions turn into real tokens, the newline or end-of-text token that closes the visible text moves right. A control that fixes the text and varies only which positions are masked would separate "attention floats" from "the structural tokens themselves move".

### Lower absorption than autoregressive models

The second piece of evidence is the absorption rate by layer for two ARMs (Llama3-8B-Instruct and Qwen2.5-7B-Instruct) and two MDMs (LLaDA-8B-Instruct and Dream-7B-Instruct).

![Figure 3 from Dai et al. (2026): layer-wise attention absorption rate for two autoregressive and two masked diffusion models](/imgs/blogs/revealing-the-attention-floating-mechanism-in-masked-diffusion-models-fig2.webp)

Reading the plot by eye, both ARMs sit roughly between 60 and 90 percent through most layers. LLaDA mostly stays between 10 and 35 percent, and Dream between about 30 and 55 percent after its first few layers. The shaded bands for the MDMs are wide, especially for Dream.

So the gap is real in this data, but two caveats apply. Qwen starts low in the first few layers, so the ARM sink is not present from layer zero either. And the MDM numbers sum over a set selected by the threshold, so a different $\epsilon$ would change them in a way the single-token ARM numbers would not.

It is also worth saying what "lower" means. Dream putting about half of its attention on a few flagged positions in late layers is still a strong concentration. Floating is a change in *where and how stably* attention concentrates, more than an end to concentration.

## Finding two: the floating tokens are punctuation-like

The paper sorts every floating token into structural tokens (special markers, punctuation, layout symbols) or lexical tokens (words and subwords). Table 7 in the appendix gives the most frequent ones.

| Token | Share of detected floating tokens |
| --- | --- |
| Newline | 61.09% |
| End-of-text | 28.70% |
| Space | 3.34% |
| MDM mask token | 2.13% |
| Comma | 1.23% |
| Period | 0.87% |
| Closing parenthesis | 0.53% |
| Question mark | 0.38% |

These eight rows add to 98.27 percent (author-computed). The authors call such tokens "structural controllers" that mark boundaries and layout.

Two details are worth noticing. The mask token, the one thing unique to diffusion decoding, accounts for only about two percent. And the newline and end-of-text markers alone cover almost 90 percent, which suggests the result may depend on how prompts are formatted and padded. Table 7 does not say which of the two MDMs or which datasets it pools.

## Finding three: splitting the score into direction and size

To ask *why* a floating column is bright, the paper splits the pre-softmax score into two factors:

$$
Q K^{\top} = \lVert Q \rVert \, \lVert K \rVert \cos\theta .
$$

Here $\lVert Q \rVert$ and $\lVert K \rVert$ are the lengths of the query and key vectors, and $\theta$ is the angle between them. A score can be high because the vectors point the same way, or because they are long.

Think of someone shouting to you across a room. You hear them better if they face you, and also if they shout louder. For a toy case, a query of length 2 and a key of length 3 at a 60 degree angle score 3. A key of length 6 at the same angle scores 6, and so does a key of length 3 pointing the same way as the query.

![Figure 4 from Dai et al. (2026): QK score, angular term and norm product heatmaps at layers 1, 11 and 28 of a masked diffusion model](/imgs/blogs/revealing-the-attention-floating-mechanism-in-masked-diffusion-models-fig3.webp)

Rows of the figure are layers 1, 11 and 28. Columns are the full score, the angle term and the length term. Query positions run down, key positions run across, and red markers flag the floating positions.

The authors' reading goes in three stages:

- **Shallow (layer 1).** Scores are spread out, with no clear contrast between floating and other positions.
- **Middle (layer 11).** Floating columns stand out most, helped by both a better angle and a larger norm.
- **Deep (roughly after layer 20).** Floating positions have *smaller* norms than the rest, so their remaining edge comes from the angle, and other positions catch up.

This differs from the usual picture of ARM sinks, where prior work cited by the paper finds the advantage is mostly angular. A sink that also wins on length in the middle layers would be a real difference between the two families.

The evidence here is qualitative. There is no number for how much of the floating advantage comes from angle and how much from norm, per layer. Each panel also has its own colour scale, so brightness cannot be compared across panels, and a narrow range can look dramatic.

### The structural-to-lexical ratio

The appendix offers one quantitative proxy. For each layer, it divides the attention mass on structural tokens by the mass on lexical tokens.

![Line chart of the structural to lexical attention mass ratio across 32 layers, falling from 0.91 to a low of 0.22 with a rebound to 0.67 at the last layer](/imgs/blogs/revealing-the-attention-floating-mechanism-in-masked-diffusion-models-3.webp)

The ratio starts at 0.91 in layer 1, is 0.26 at layer 11, bottoms out at 0.22, and rebounds to 0.67 at layer 32. The authors read the fall as support for a move from structure to content, and attribute the rebound to the output interface of the last layer.

The curve does support "deeper layers give relatively more mass to words". It does not show a middle-layer peak in structural anchoring: layer 11, where the heatmaps show the strongest floating contrast, has one of the low values. And the ratio is below one everywhere, so words receive more total mass than structural tokens in every layer.

There is a way to reconcile these. If structural tokens are a minority of the sequence, each one can be heavily attended while the class as a whole holds less than half. A per-token ratio would settle it, and the paper does not give one.

This also affects the headline name, "Shallow Structure-Aware, Deep Content-Focused". The abstract says shallow layers use floating tokens to build a global framework. Section 4 says the shallowest layers show no stable structural anchoring yet. A fairer summary is three phases: diffuse, then anchored, then content-weighted.

## Finding four: retrieval heads sit higher up

A **retrieval head** is an attention head that reliably looks at the evidence a model needs. Following earlier work on retrieval heads, the paper scores each head by how often the true "needle" tokens appear among its top five attention targets while the final answer is generated.

High scorers cluster in the middle and deeper layers. That lines up with the depth story: build a scaffold first, then fetch content.

To check that these heads matter, the authors mask the 50 highest-scoring heads and compare with masking 50 random ones.

| Dream-7B-Instruct | Intact | 50 random heads masked | 50 retrieval heads masked |
| --- | --- | --- | --- |
| Natural Questions | 38.66 | 37.59 | 18.01 |
| TriviaQA | 76.39 | 73.74 | 37.64 |
| HotpotQA | 24.23 | 23.04 | 10.32 |
| T-REx | 29.46 | 27.58 | 12.00 |

On these four tasks Dream loses more than half its score (author-computed), against a few percent for random heads. LLaDA is sturdier: Natural Questions drops from 55.30 to 43.53, and T-REx only from 43.02 to 41.26, while random masking gives 42.34.

This is the one intervention inside the model, and it works. It shows that heads which look at evidence are needed to use evidence. It does not show that floating tokens matter, because no floating token is masked, moved or altered. The paper also reports one random baseline with no spread across seeds.

## Finding five: more gain from retrieved context

The behavioural half of the paper compares the four models on retrieval-augmented question answering. The table reports the paper's average column, which mixes accuracy and F1 over five datasets.

| Model | Type | Closed book | With retrieval | Gain in points |
| --- | --- | --- | --- | --- |
| Llama3-8B | ARM | 28.89 | 36.25 | 7.37 |
| Qwen2.5-7B | ARM | 28.09 | 37.74 | 9.64 |
| Dream-7B | MDM | 26.16 | 39.39 | 13.23 |
| LLaDA-8B | MDM | 22.52 | 48.20 | 25.68 |

The ARMs are ahead without documents and behind with them. That is a striking reversal, and LLaDA's Natural Questions accuracy going from 11.77 to 55.30 is the clearest single example.

The summary numbers deserve care. The two MDM gains average 19.455 points (author-computed), which the text describes as "over 19.5%". These are points rather than percentages. LLaDA also drives much of the "more than twice" claim: Dream's gain is about 1.55 times the ARM average.

The paper further says MDMs with retrieval beat all ARM baselines across all QA scenarios. Its own Table 1 has exceptions. Dream scores 24.23 on HotpotQA accuracy against Qwen's 24.50, and 29.46 on T-REx accuracy against Qwen's 30.02.

The appendix also runs larger Qwen models. Their retrieval gain shrinks from 6.74 points at 14B to 0.02 at 72B. That suggests gain depends on how much a model already knows, which is a confound for any comparison of gains: a weaker closed-book model has more room to improve.

## Finding six: stress tests

Three tests perturb the context.

### Distractor documents

The first test keeps one gold document and adds up to nine unrelated ones.

![Figure 6 from Dai et al. (2026): SubEM score as the number of distractor documents rises from zero to nine for four models](/imgs/blogs/revealing-the-attention-floating-mechanism-in-masked-diffusion-models-fig4.webp)

| Model | No distractors | Nine distractors | Relative drop |
| --- | --- | --- | --- |
| LLaDA | 87.98 | 74.31 | 15.5% |
| Dream | 85.80 | 69.42 | 19.1% |
| Llama | 84.90 | 67.80 | 20.1% |
| Qwen | 82.03 | 61.24 | 25.3% |

LLaDA is clearly the most robust. Dream and Llama are about one percentage point apart, so "MDMs degrade less than ARMs" holds as an ordering here but not by a wide margin for Dream.

### Gold position and scattered evidence

The position test moves the gold document through ten slots. The integration test scatters supporting documents for multi-hop questions.

![Figure 7 from Dai et al. (2026): score against gold document position, and evidence integration score for Qwen and Dream](/imgs/blogs/revealing-the-attention-floating-mechanism-in-masked-diffusion-models-fig5.webp)

On position, the paper reports variances of 22.56 for Llama, 12.22 for Qwen, 10.36 for LLaDA and 5.97 for Dream. The MDMs are flatter. Flatter is not the same as higher, though: by my reading of the plot, Qwen leads both MDMs at gold indices one to four, and LLaDA leads from five to eight.

On integration, Dream averages 60.39 exact match against Qwen's 48.29 and varies much less. This is a large gap, but it compares only one ARM with one MDM.

## Finding seven: where the information flows

The last analysis uses **attention rollout**, a standard way to trace influence through many layers. Each layer's attention matrix is blended half and half with the identity matrix, which stands in for the residual connection:

$$
\bar{A}^{\ell}_{i \to j} = \alpha A^{\ell}_{i \to j} + (1-\alpha)\,\delta_{i \to j}, \qquad \alpha = 0.5 .
$$

Here $\delta_{i \to j}$ is one when $i$ equals $j$ and zero otherwise. The blended matrices are renormalised, multiplied across layers, and pooled into regions: the beginning marker, the query, ten documents and the answer.

![Figure 8 from Dai et al. (2026): region-level attention flow for LLaDA with the gold document at positions 1, 5 and 10, and for Llama](/imgs/blogs/revealing-the-attention-floating-mechanism-in-masked-diffusion-models-fig6.webp)

For Llama, essentially all flow ends on the beginning marker wherever the gold document is. For LLaDA, the darkest column follows the gold document as it moves. The other document columns stay fairly strong too, so this is a tilt toward the evidence rather than a sharp lock.

I would not lean on the contrast with Llama. Multiplying many causal, lower-triangular matrices pushes mass toward the earliest tokens almost by construction, especially when the first token is already a sink. The ARM panel may be showing a property of rollout under a causal mask as much as a property of retrieval.

There is also a notational oddity. The appendix writes the renormalisation as a sum over source tokens, which would make each column, not each row, sum to one. That would erase differences in how much attention each position receives, so I suspect a typo, and the released code would be the place to check.

## What holds up and what does not

| Claim | Evidence | My assessment |
| --- | --- | --- |
| MDM anchors move with layer and step | Heatmaps, two cases plus appendix layers | Convincing as description |
| MDMs absorb less than ARMs | Absorption curves, four models | Holds, depends on the threshold |
| Floating tokens are structural | Token frequency table | Strong, pooling unstated |
| Middle layers anchor by angle and norm | Heatmaps only | Plausible, not quantified |
| Retrieval heads are functionally important | 50-head ablation | Good, one random control |
| Floating causes the robustness | Correlation across four models | Not tested |

The last row is the important one. MDMs differ from ARMs in the mask, the training objective, the decoding process and possibly the data each was tuned on. Attention floating is one visible consequence of those differences. It could drive the robustness, or both could follow from bidirectional attention.

The cleanest test would intervene on floating directly. One could force an MDM to keep a fixed sink, or block attention to newline and end-of-text tokens, then repeat the distractor test. A second control would compare against a bidirectional model that is not trained by diffusion, such as a masked encoder.

**What would change my mind.** If pinning attention to a single fixed position in LLaDA or Dream removed most of their advantage on the position and distractor tests, while leaving closed-book accuracy roughly unchanged, I would accept that floating is a cause rather than a symptom.

## When you should care

If you build retrieval pipelines on diffusion language models, the practical hint is that evidence order may matter less than it does for ARMs. Measure it on your own task, since the position results cover two models per family on one setup.

If you study interpretability, three habits carry over with caution:

- Do not assume position zero is the sink. In a bidirectional model you have to look.
- Track the denoising step as well as the layer, because one average over steps would blur the movement.
- Treat newline and end-of-text placement as a variable to control, not as formatting noise.

If you compress or cache attention in MDMs, note that methods which hard-code "always keep the first tokens" borrow an ARM assumption that this paper suggests does not transfer. The authors say they have not yet turned the finding into a training or inference method, and they study only masked diffusion, not other diffusion language model families.

## References

- Xin Dai, Pengcheng Huang, Zhenghao Liu, Shuo Wang, Yukun Yan, Chaojun Xiao, Yu Gu, Ge Yu, Maosong Sun. *Revealing the Attention Floating Mechanism in Masked Diffusion Models.* Findings of ACL 2026, pages 8266 to 8286. [https://aclanthology.org/2026.findings-acl.404/](https://aclanthology.org/2026.findings-acl.404/). This post is based on the ACL Anthology PDF.
- Code released by the authors: [https://github.com/NEUIR/Attention-Floating](https://github.com/NEUIR/Attention-Floating).
