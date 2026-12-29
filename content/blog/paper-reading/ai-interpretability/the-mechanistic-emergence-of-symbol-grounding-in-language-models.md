---
title: "Symbol Grounding Emerges in Middle-Layer Attention Heads: A Mechanistic Study of Language Models"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How a language model learns to link a word in a scene description to the same word in speech, which attention heads carry the link, and how far the causal evidence goes."
tags: ["paper-reading", "ai-interpretability", "mechanistic-interpretability", "symbol-grounding", "attention-heads", "state-space-models", "vision-language-models", "training-dynamics", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "The Mechanistic Emergence of Symbol Grounding in Language Models"
  authors: "Shuyu Wu, Ziqiao Ma, Xiaoxi Luo, Yidong Huang, Josue Torres-Fonseca, Freda Shi, Joyce Chai"
  venue: "ICML 2026 (PMLR 306)"
  url: "https://arxiv.org/abs/2510.13796"
---

> [!tldr]
> - **Claim.** A model trained only to predict the next token learns that a word seen in a scene description predicts the same word in speech, even though the two have unrelated token ids.
> - **Mechanism.** A few attention heads in layers 7 to 8 of a 12-layer Transformer move information from the scene word to the position that predicts the spoken word.
> - **Most surprising result.** Simple co-occurrence counts explain the effect early in training and then stop explaining it, while the effect keeps growing.
> - **Architectures.** Transformers and Mamba-2 show the behaviour; a 4-layer unidirectional LSTM mostly does not.
> - **Where it is weak.** Removing the identified heads undoes only part of the effect (my estimate is about a third), and the head-level analysis was run only on Transformers.

This post reads arXiv version 3 (3 June 2026), which carries the ICML 2026 proceedings footer. All numbers come from that version. Numbers I computed or read off a plot are labelled as mine.

![Figure 1 from Wu et al. (2026): environment tokens feeding the position before the spoken word, in the text testbed and in LLaVA, with the 12 by 12 grid of head saliency](/imgs/blogs/the-mechanistic-emergence-of-symbol-grounding-in-language-models-fig1.webp)

*Figure 1 of the paper. Panel (a) is the text testbed, panel (b) a LLaVA example, and panel (c) shows saliency for all 144 heads with one head (layer 7, head 8) picked out.*

## The problem: how does a word come to mean something?

Harnad's 1990 symbol grounding problem asks how a discrete symbol such as the word "horse" gets meaning from something outside the symbol system. A dictionary that defines words only with other words never touches a horse.

Modern vision-language models can point at objects, and prior work found hints that they pick up this ability without grounding labels. Those results mostly look at a finished model and at correlations, such as attention overlapping with an image region. This paper asks two sharper questions. When during training does the link form, and which internal parts carry it?

A pretrained model cannot answer either question cleanly, because you cannot replay its training and its tokenizer already ties related words together. So the authors train from random initialization on a small testbed where every link has to be learned.

## The testbed: two vocabularies for one world

The trick is a deliberately plain word-level tokenizer. Every word exists twice, as an **environment token** (the word as it appears in a description of the scene) and as a **linguistic token** (the word as someone says it). The paper writes these as ENV and LAN.

So `book` in "the child takes a book" and `book` in "I love this book" get different integer ids. Nothing about the ids says they are related. If the model connects them, it learned that from data.

The data is CHILDES, a corpus of child-directed speech with annotations of what is happening. Spoken utterances become linguistic tokens. The environment side comes from three annotation types: local events, action tiers (such as `%act: runs to toy box`) and situational tiers (such as `%sit: dog is barking`).

Two further settings move closer to real perception, both built on the Visual Dialog dataset:

| Setting | Environment side | Linguistic side |
| --- | --- | --- |
| Child-directed speech | CHILDES scene annotations, as tokens | Spoken utterances |
| Caption-grounded dialogue | MSCOCO captions, as tokens | Dialogue turns |
| Image-grounded dialogue | DINOv2 patch features of the image | Dialogue turns |

The image setting uses DINOv2 because it was trained without any text supervision, so the visual tokens carry no borrowed language knowledge. The patch features also go straight into the language model, without the usual two-layer projector used by LLaVA.

The models are GPT-2 style Transformers with 4, 12 and 18 layers, Mamba-2 models with 4 and 12 layers, and a 4-layer unidirectional LSTM. Each experiment is repeated with 5 seeds that vary both initialization and data order.

### Measuring grounding with a swap

The problem is that "the model understands book" is not a measurable statement. The analogy is priming in psychology: show a person the right cue and they produce the related word faster.

The mechanism is a contrast between two prompts that differ in one token. In the **match** condition the scene mentions the target word. In the **mismatch** condition it mentions a different word. In both, the model must then predict the spoken form of the target.

![Match and mismatch prompts for the target word book, differing in one environment token, with surprisal about 4.8 versus 7.1](/imgs/blogs/the-mechanistic-emergence-of-symbol-grounding-in-language-models-1.webp)

*The swap test on one example. The surprisal values are model averages read off Figure 2a at 20,000 steps, not the values for this particular sentence.*

The score is surprisal, which is just how unexpected the correct token was:

$$s_\theta(w \mid c) = -\log P_\theta(w \mid c)$$

Here $w$ is the token to predict, $c$ is the context, $\theta$ the model weights, and $P_\theta$ the probability the model assigns. Low surprisal means the model saw it coming.

The **grounding information gain** of a word $v$ averages the difference between mismatch and match:

$$G_\theta(v) = \frac{1}{N} \sum_{n=1}^{N} \frac{1}{M} \sum_{u \neq v}^{M} \Big[ s_\theta\big(v_{\text{LAN}} \mid c_n(u_{\text{ENV}})\big) - s_\theta\big(v_{\text{LAN}} \mid c_n(v_{\text{ENV}})\big) \Big]$$

The symbols are these:

- $v$ is the target word and $u$ is any other word used as a wrong cue.
- $c_n(x)$ is context template number $n$ with token $x$ dropped into the scene slot.
- $N = 10$ templates per word and $M = 99$ wrong cues, over a vocabulary of 100 common nouns.

A positive $G_\theta$ means the right scene word helped. The templates are used only at test time and never appear in training. Per the appendix, the CHILDES templates were written by gpt-4o-mini and then checked by a human to be semantically light, meaning the sentence alone should not give the word away.

A worked example makes the unit concrete. With match surprisal 4.8 and mismatch surprisal 7.1, the gain is ${2.3}$. If the logarithm is natural, which the paper does not state, that is a probability of about ${0.008}$ against ${0.0008}$, roughly ten times more likely (my arithmetic).

This test fails if the two contexts differ in more than the cue. In the image setting the authors handle that by inpainting the target object's region with Stable Diffusion 2, so the mismatched image keeps the rest of the scene.

## Behaviour first: the gap opens during training

Before looking inside, the paper checks that there is something to explain. It plots match and mismatch surprisal across training checkpoints.

![Figure 2 from Wu et al. (2026): match and mismatch surprisal over training for two Transformers, a Mamba-2 model and an LSTM](/imgs/blogs/the-mechanistic-emergence-of-symbol-grounding-in-language-models-fig2.webp)

*Figure 2 of the paper. Both conditions fall together at first, then the match curve keeps falling while the mismatch curve flattens. In the LSTM the curves stay close.*

In both Transformers the two curves coincide early, when the model is learning generic facts such as which words are common. Then mismatch surprisal stalls around 7 while match surprisal keeps falling. Mamba-2 shows the same split, with an even lower match curve.

The paper says mismatched performance should be no better than chance. On the plot, though, the mismatch curve drops from about 11.6 to about 7, so the model is still doing far better than at initialization from the sentence frame alone. What the mismatch plateau really measures is how much the frame gives away without a cue, and that is the right baseline to subtract.

The LSTM separates only slightly: by my reading of Figure 2d, about ${0.6}$ at 20,000 steps, against about ${2.3}$ for the 12-layer Transformer. The paper calls this an absence of grounding. "Much weaker" is the safer phrasing.

## Is it just co-occurrence?

The obvious objection is that `book` on the scene side and `book` on the speech side often appear near each other. A model could memorize that pairing and call it done.

The paper tests this word by word. For each of the 100 nouns it counts the 512-token training chunks that contain both forms, takes the log, and regresses grounding gain on that count at every checkpoint. The result is an $R^2$ (the share of between-word variation in gain that the counts explain) as a function of training time.

![Figure 3 from Wu et al. (2026): grounding information gain and the R squared of co-occurrence over training for four architectures](/imgs/blogs/the-mechanistic-emergence-of-symbol-grounding-in-language-models-fig3.webp)

*Figure 3 of the paper. In the Transformers and Mamba-2 the orange $R^2$ rises, peaks early and collapses while the blue gain keeps rising. In the LSTM the orange curve only climbs.*

![Bar chart comparing final grounding gain and peak versus final co-occurrence R squared across four architectures](/imgs/blogs/the-mechanistic-emergence-of-symbol-grounding-in-language-models-2.webp)

*The same information as two bar panels. All values are approximate readings from Figures 2 and 3.*

Early on, words that co-occur more are grounded more. Later that relationship fades almost to zero in the Transformers and Mamba-2, although the gain is still growing. The LSTM does the reverse: its $R^2$ climbs to about one half and its gain stays small.

The paper reads this as Transformers moving past surface statistics while the LSTM only records them. I would state it more narrowly. A falling $R^2$ shows that differences in gain between words no longer track differences in raw pair counts.

It does not show that the link is learned from something other than co-occurrence. Within this testbed, joint appearance in training text is the only signal that can connect the two ids. One mundane route to the same curve is saturation, where every word gets enough pairs that extra pairs stop mattering. The paper does not rule that out.

### Images instead of words

In the image setting a 12-layer Transformer is trained for 300,000 steps. The match and mismatch curves separate, the gain rises steadily, and $R^2$ peaks early and declines. The effect is weaker than in text.

| Quantity (my readings from the paper's Figure 4) | Value at 300,000 steps |
| --- | --- |
| Match surprisal | about 7.7 |
| Mismatch surprisal | about 9.4 |
| Grounding gain | about 1.4 to 1.7 |
| Co-occurrence $R^2$, peak then final | about 0.44 then 0.26 |

Note the last row. In images $R^2$ falls but stays well above zero, so the "beyond co-occurrence" reading is weaker here than in text. The caption setting, reported in the appendix, shows a similar but stronger pattern than images.

## Where does it happen? Saliency and the tuned lens

Behaviour says the link forms. Two interpretability tools then ask where it lives.

### Saliency flow

The problem with raw attention is that a head can attend heavily to a token without that mattering to the output. The analogy is a meeting where someone stares at you but your words change nothing. Saliency weights each attention entry by how much the loss cares about it.

$$I_\ell = \Big| \sum_h A_{h,\ell} \odot \frac{\partial \mathcal{L}}{\partial A_{h,\ell}} \Big|$$

Here $A_{h,\ell}$ is the attention matrix of head $h$ in layer $\ell$ (one row per querying position, one column per attended token). $\mathcal{L}$ is the cross-entropy loss, $\odot$ multiplies entry by entry, and $I_\ell$ is one score matrix for the layer. The paper describes the result as averaged across heads, although the formula as printed shows a sum.

A toy example of my own shows how it works. Suppose a head puts attention ${0.6}$ on the word "the" and ${0.3}$ on the scene token "horse", with loss gradients of ${0.01}$ and ${-0.9}$. The products are ${0.006}$ and ${0.27}$ in magnitude, so the less attended token matters far more.

The authors then keep only one kind of entry: flow from the scene word to the position just before the spoken word, which is the position that has to predict it.

### Tuned lens

The tuned lens trains a small affine map per layer that translates that layer's hidden state into the vocabulary, with the model's output head frozen. It answers "if the model had to guess now, how surprised would it be?" at every depth.

![Figure 5 from Wu et al. (2026): heatmap of scene-to-speech saliency by layer and training step, and tuned lens surprisal by layer](/imgs/blogs/the-mechanistic-emergence-of-symbol-grounding-in-language-models-fig4.webp)

*Figure 5 of the paper. Top, saliency by layer across training. Bottom, tuned-lens surprisal by layer at steps 5,000, 10,000 and 20,000.*

The paper reports that saliency is weak early, rises later and peaks in layers 7 to 9, and that lens surprisal drops noticeably from layer 7 onward at step 10,000 and later.

The figure supports a more mixed story. The brightest band at the end is indeed around layer 8. However, layers 1 and 2 are also clearly bright, from early in training onward, and the paper does not discuss them. The picture is two bands with a quiet stretch in layers 4 to 6, not a single middle peak.

The lens curve is similar. By my reading at 20,000 steps, the largest single drop is from layer 1 to layer 2, and there is a further smaller step around layers 7 to 8. The mid-layer change is real but modest.

## Gather and aggregate heads

This is the core mechanism claim, borrowed from Bick and colleagues' account of how Transformers retrieve information from context. Think of a courier system. A **gather head** collects scattered details into one convenient drop box. An **aggregate head** later carries the contents of the box to the desk that needs it.

In this task the drop box is the scene word, such as `train`. The desk is the position just before the spoken `train`.

![Attention arcs showing earlier scene tokens flowing into the scene word train, then from train to the position before the spoken word](/imgs/blogs/the-mechanistic-emergence-of-symbol-grounding-in-language-models-4.webp)

*The two stages as the paper describes them. Gather heads sit in layers 3 to 4 and aggregate heads in layers 7 to 8.*

The paper's attention maps show the two shapes on one sentence. Gather heads (layer 4) light up along the `train` row, pulling earlier scene tokens into it. Aggregate heads (layers 7 and 8) light up at a single cell, where the last position reads the scene word.

![Figure 6 from Wu et al. (2026): saliency maps of two gather heads in layer 4 and two aggregate heads in layers 7 and 8](/imgs/blogs/the-mechanistic-emergence-of-symbol-grounding-in-language-models-fig5.webp)

*Figure 6 of the paper. The top two maps are gather heads, the bottom two aggregate heads.*

The pictures are chosen examples, so the paper turns them into a rule that can be applied to every head. A head counts for a given context if a share of its total saliency of at least $\tau = 30\%$ sits on the relevant entries:

$$\text{gather: } \frac{\sum_{i \gt e} S_{i e}}{\sum_{i,j} S_{ij}} \geq \tau, \qquad \text{aggregate: } \frac{S_{q e}}{\sum_{i,j} S_{ij}} \geq \tau$$

This notation is mine; the paper states the rule in words, and its gather wording ("directed toward the environmental ground token from the previous ones") can be read a couple of ways. $S_{ij}$ is the head's saliency from attended token $j$ to querying position $i$. I write $e$ for the scene word, $q$ for the position before the spoken word, and take gathering to be saliency flowing between the scene word and its neighbours.

A small example: if a head's saliency adds up to ${1.0}$ across the whole matrix and the single cell $S_{qe}$ holds ${0.45}$, it is an aggregate head for that context. If it holds ${0.2}$, it is not.

The rule is applied per context, so the head counts in the next table are averages over test sentences rather than a fixed list of components.

## The causal test

Correlation in an attention map is a hypothesis. To test it, the authors zero the outputs of the identified heads and measure match surprisal. The control zeroes an equal number of random heads in each layer, excluding the identified ones.

$$\Delta = s_{\text{ablate identified}} - s_{\text{ablate random}}$$

If the identified heads carry the link, $\Delta$ should be clearly positive. Here is the paper's Table 2 for the 12-layer text model:

| Step | Gather heads (count, mean layer) | Gather ablated / random | Aggregate heads (count, mean layer) | Aggregate ablated / random | No ablation |
| --- | --- | --- | --- | --- | --- |
| 500 | 0.00 | none | 0.07, 8.74 | 9.34 / 9.34 | 9.34 |
| 5,000 | 0.35, 3.32 | 6.37 / 6.38 | 2.28, 7.38 | **6.51** / 6.39 | 6.38 |
| 10,000 | 3.26, 3.67 | 5.25 / 5.32 | 5.09, 7.28 | **5.86** / 5.29 | 5.30 |
| 20,000 | 5.76, 3.59 | 4.69 / 4.79 | 6.71, 7.52 | **5.62** / 4.76 | 4.77 |

Bold marks results the paper reports as significant at $p \lt 0.001$.

![Bar chart of surprisal at step 20,000 with no ablation, random ablation, aggregate ablation and gather ablation, against the mismatch level](/imgs/blogs/the-mechanistic-emergence-of-symbol-grounding-in-language-models-3.webp)

*The last row of Table 2 as bars. The dashed mismatch level is read off Figure 2a.*

Three things stand out:

- **Aggregate heads matter.** By step 20,000, about 7 heads out of 144 (under 5 percent, my arithmetic) raise surprisal by ${0.85}$ when zeroed, while random heads change almost nothing.
- **Gather heads do not.** Zeroing them leaves surprisal slightly lower than the random control. The authors suggest the short test templates leave little to gather.
- **The effect grows with training.** Head counts rise from near zero, and the ablation penalty rises with them.

Now set the ${0.85}$ against the behaviour. The match curve sits near ${4.8}$ and the mismatch curve near ${7.1}$, so there is about ${2.3}$ of gain to explain. By this rough estimate of mine, ablation removes a bit over a third of it, and surprisal stays well short of the mismatch level.

So the heads are a real part of the route, but not the whole route. The remainder could run through heads that fall just under the 30 percent cut, through MLP layers, or through redundant heads that step in after ablation. The paper does not separate these.

The appendix adds a supporting correlation. Across words, the number of aggregate heads tracks grounding gain with $R^2 = 0.847$ in CHILDES. In the image setting the figure drops to ${0.250}$ or ${0.175}$, depending on the threshold.

### The same test with images

For the image model the rule changes: a head is an aggregate head if 70% or 90% of its image-to-text saliency goes from patches inside the target object's bounding box to the predicting position.

| Threshold and step | Heads | Identified ablated | Random ablated | No ablation |
| --- | --- | --- | --- | --- |
| 70%, 20,000 | 32.30 | 9.96 | 9.95 | 9.21 |
| 70%, 300,000 | 34.15 | **8.96** | 8.11 | 7.69 |
| 90%, 20,000 | 10.66 | **9.51** | 9.43 | 9.21 |
| 90%, 300,000 | 12.73 | **8.40** | 7.87 | 7.69 |

Late in training the identified heads cost more than random ones, ${0.85}$ extra at the looser threshold and ${0.53}$ at the stricter one (my subtraction). Two details temper the headline, though.

First, the random control itself raises surprisal by a lot at the looser threshold. Zeroing about 34 arbitrary heads damages the model in general, so only the excess over the control counts.

Second, the paper's caption says the intervention is consistently significant. The table itself shows no significance mark at 70% and step 20,000, where the two numbers are ${9.96}$ and ${9.95}$. That row is a null result.

## LLaVA and the state-space models

The paper also looks at LLaVA-1.5-7B and finds heads that behave like aggregators; Figure 1b shows layer 20, head 7 reading an image patch on an alpaca. This is a case study with no causal test. The authors give the reasons: CLIP features already carry language priors, global information can hide in patches outside the object, and the number of visual tokens makes search and ablation expensive.

For Mamba-2 the evidence is behavioural only. The curves in Figure 2c are convincing, but state-space models have no attention heads of this kind, so the gather-and-aggregate account is not shown to carry over. The abstract's line that the phenomenon "replicates" across architectures refers to the behaviour.

The LSTM result is consistent with the authors' explanation that a fixed-size sequential state lacks content-addressable lookup. It is one small LSTM without residual connections, though, so it cannot separate "LSTMs cannot do this" from "this LSTM did not". For a mechanistic view of how a single Mamba layer stores key-value pairs, see [the recall scaling study](/blog/paper-reading/ai-interpretability/on-the-recall-scaling-laws-in-mamba-a-theoretical-and-mechanistic-study-via).

## Critique

### What is strong

- **The two-vocabulary design.** It removes shared token identity, the easiest false positive in any grounding claim.
- **Developmental curves.** Behaviour, saliency and head counts are tracked across checkpoints and seeds, so "emerges" is shown rather than asserted.
- **Controls at both levels.** A mismatch cue for behaviour and count-matched random heads for ablation.

### What is weak

- **Selection and test share the data.** Heads are picked because their saliency on a context is high for the loss on that context, and are then ablated on that context. Some effect is expected by construction, and random heads are a low bar. Choosing heads on one set of templates and ablating on another would be the obvious fix.
- **Partial coverage.** The ablation accounts for a minority of the gain by my estimate, yet the framing is that grounding "is implemented through" aggregation.
- **A narrow sense of grounding.** In CHILDES both sides are text, so what is learned is a link between two symbol sets. That is closer to translation or variable binding than to Harnad's sensorimotor grounding. The image setting is the better test and gives the weaker numbers.
- **Missing details.** The paper does not give hidden sizes, head counts or optimizer settings in the text I read; the 12 heads per layer is inferred from Figure 1c. I found no code link.
- **A small inconsistency.** The LLM statement says models were used for writing and code, while Appendix A shows gpt-4o-mini generating the CHILDES test contexts. It does not affect training, but it is part of the method.

### What would change my mind

I would accept aggregate heads as *the* grounding mechanism if heads selected on held-out templates, then ablated, removed most of the match-mismatch gap, with patching them from a match run into a mismatch run restoring most of it. I would drop to "one minor contributor" if held-out selection shrank the extra ablation cost to the level of saliency-matched random heads.

## Where this sits

The result fits a wider set of findings that Transformers build a lookup operation out of attention during training. [Visual symbolic mechanisms](/blog/paper-reading/ai-interpretability/visual-symbolic-mechanisms-emergent-symbol-processing-in-vision-language-models) traces a related binding problem inside vision-language models with patching and steering, a stronger causal toolkit than zero-ablation. [What drives the emergence of symbolic mechanisms](/blog/paper-reading/ai-interpretability/what-drives-the-emergence-of-symbolic-mechanisms-in-large-language-models) asks whether data or architecture produces such heads.

The practical hint in the paper is hallucination monitoring: if a model names an object while no aggregate head is reading a matching source, that could be an early warning. It is a reasonable idea and untested here. Finding these heads in a large vision-language model is exactly the step the authors say remains open.

## References

- Shuyu Wu, Ziqiao Ma, Xiaoxi Luo, Yidong Huang, Josue Torres-Fonseca, Freda Shi, Joyce Chai. *The Mechanistic Emergence of Symbol Grounding in Language Models.* ICML 2026. [arXiv:2510.13796](https://arxiv.org/abs/2510.13796) (version 3 used here). [ICML poster page](https://icml.cc/virtual/2026/poster/66291).
- Stevan Harnad. *The symbol grounding problem.* Physica D, 1990.
- Related on this site: [Visual symbolic mechanisms](/blog/paper-reading/ai-interpretability/visual-symbolic-mechanisms-emergent-symbol-processing-in-vision-language-models), [Data diversity and symbolic mechanisms](/blog/paper-reading/ai-interpretability/what-drives-the-emergence-of-symbolic-mechanisms-in-large-language-models), [From shortcut to induction head](/blog/paper-reading/ai-interpretability/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in).
