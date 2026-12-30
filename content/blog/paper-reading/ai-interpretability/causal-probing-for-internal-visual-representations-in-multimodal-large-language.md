---
title: "Causal Probing of Visual Concepts in Multimodal LLMs: Steering What the Model Sees"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How difference-in-means steering probes entity, style, emotion and abstract concepts in six multimodal LLMs, and which of the paper's conclusions its own tables support."
tags: ["paper-reading", "interpretability", "activation-steering", "multimodal", "vision-language-models", "causal-intervention", "linear-representation", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Causal Probing for Internal Visual Representations in Multimodal Large Language Models"
  authors: "Zehao Deng, Tianjie Ju, Zheng Wu, Liangbo He, Jun Lan, Huijia Zhu, Weiqiang Wang, Zhuosheng Zhang"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.209/"
---

> [!tldr]
> - **What it does.** For four kinds of visual concept (entity, visual style, emotion, abstract idea), it builds a steering vector by subtracting activations for "image without the concept" from "image with it", then adds or subtracts that vector inside six multimodal LLMs.
> - **What it claims.** Entities are localized in a few layers, abstract concepts are spread across the network, bigger models spread abstract concepts further, and models see geometric auxiliary lines without using them to solve problems.
> - **Most striking number.** Peak "Logit Boost" for entities reaches $5.2 \times {10}^{21}$ on Gemma3-4B, while abstract concepts on the same model sit at $9.2 \times {10}^{-5}$, which means the target word became *less* likely.
> - **Where it is weak.** The four categories are built from four very different kinds of image pairs, there is no random-vector control, and several headline sentences do not match the paper's own table.

Numbers come from the EMNLP 2026 proceedings PDF (pages 4798 to 4819). My own calculations are labelled **author-computed**.

## The question: where does a picture's meaning live?

A multimodal LLM looks at a photo of a cat on a chair and writes "a cat is sitting on a chair". Somewhere between the pixels and the sentence, the network holds something that means *cat*. It also holds things that mean *cartoon*, *sad* or *justice*. Are those four held the same way?

Outputs cannot answer this, since a correct word can come from a shortcut. Linear probes show that information *is present* in hidden states, not that the model *uses* it. So the authors intervene: change the hidden state and watch what the model says.

That move is **activation steering**. Think of a mixing desk: you find the bass slider by pushing it and listening. Here the slider is a direction in the model's internal vector space.

### The four concept types

| Category | What the paper means | Examples | Why it might differ |
| --- | --- | --- | --- |
| Entity | A discrete object with a boundary | cat, apple | Local, one region of the image |
| Visual style | Texture, tone, genre over the whole image | cartoon, Picasso | Present everywhere at once |
| Emotion | Affective tone read from the scene | amusement, disgust | Needs a judgment, not just a detection |
| Abstract concept | Meaning with no direct visual counterpart | justice, danger | Needs inference from symbols |

## Step one: extracting a concept direction

**The problem.** You want a single vector that stands for "cat", but any one image of a cat also carries its lighting, background, camera angle and breed.

**The analogy.** Photograph the same room twice, once with the cat and once without. Subtract the two pictures pixel by pixel and, ideally, only the cat is left. The paper does the same subtraction, but on hidden states instead of pixels, and averages over many pairs to wash out leftover noise.

**The mechanism.** For a concept $c$, collect $N$ image pairs: a positive image $x^{+}_{c,i}$ that contains the concept and a negative image $x^{-}_{c,i}$ that does not. Run both through the model with the same text prompt. At every layer, read the residual stream (the running sum vector that each transformer block reads from and writes to) at the **last token** of the input. Then average the differences:

$$v^{l}_{c} = \frac{1}{N} \sum_{i=1}^{N} \left( h^{l}(x^{+}_{c,i}) - h^{l}(x^{-}_{c,i}) \right)$$

Here $h^{l}(x)$ is the hidden state at layer $l$ for image input $x$, $v^{l}_{c}$ has the model's hidden width $d_{\text{model}}$, and $N = 100$ pairs are used. There is one vector per concept per layer.

**Tiny example.** Suppose the hidden state had only two numbers. Three "with cat" images give $(2, 5)$, $(3, 4)$ and $(4, 6)$, with mean $(3, 5)$. The three matching "without" images give $(1, 5)$, $(1, 4)$ and $(1, 6)$, with mean $(1, 5)$. The concept vector is $(2, 0)$: only the first coordinate moved consistently. The second coordinate varied from image to image but cancelled in the subtraction.

![Difference-in-means in two panels: the concept vector joins the two cluster centres, then is added to or subtracted from a new activation](/imgs/blogs/causal-probing-for-internal-visual-representations-in-multimodal-large-language-1.webp)

**When it fails.** Cancellation only works if the two sets differ in the concept and nothing else. If every "with" image also happens to be outdoors, the vector means "cat plus outdoors". Here the four categories get their pairs in four different ways.

### Where the pairs come from

| Category | Positive image | Negative image | Source | How matched |
| --- | --- | --- | --- | --- |
| Entity | Original with object | Same photo, object removed | ImgEdit, MagicBrush | Same scene |
| Style | Stylized image | The original photo | OmniConsistency, 22 styles | Same content |
| Emotion | Image tagged with the emotion | Image tagged Contentment | EmoSet | Different images |
| Abstract | Pexels photo for a keyword | Pexels photo for its antonym | Crawled, 20 concepts | Different images |

The first two rows are matched pairs. The last two are two piles of unrelated photos. The abstract row also changes the meaning of the vector: it is not "danger present versus absent" but an axis running from *safe* to *danger*. Keep this table in mind for every comparison between categories.

The extraction prompt also differs by category, for example "Describe the image concisely" for entities and "Describe the style of the image" for style.

## Step two: pushing on the model

Given a new query image $x_q$, the paper adds the vector into the residual stream at one layer:

$$h^{l}(x_q) \leftarrow h^{l}(x_q) + \alpha \cdot v^{l}_{c}$$

The coefficient $\alpha$ sets the strength. At $\alpha = 1$, the push has the same size as the average shift that the concept caused during extraction, which is a sensible natural unit. The authors sweep the layer $l$ and record what the model generates. They do not say whether the vector is added at every token position or only at the last one.

![Figure 2 from Deng et al. (2026): extracting a concept vector from paired images, then injecting it layer by layer during inference](/imgs/blogs/causal-probing-for-internal-visual-representations-in-multimodal-large-language-fig1.webp)

The six models are Qwen2.5-VL 7B, Qwen3-VL 8B and 32B, Gemma3 4B and 27B, and LLaVA-OneVision-1.5 8B, tested on 5,000 samples.

### Why difference-in-means, according to Appendix A

The appendix offers a justification. Assume the concept is read out linearly by some unknown predictor $\eta(h) = w^{\top}h + b$. Let $\delta = \mu_1 - \mu_0$ be the difference of the class means. If $\eta$ does better than guessing a constant, then $\langle w, \delta \rangle > 0$. So pushing along $\delta$ raises the output of *every* useful predictor.

$$u^{*} = \arg\max_{\lVert u \rVert = 1} \; \inf_{\eta \in H} \left( w^{\top} u \right) = \frac{\delta}{\lVert \delta \rVert}$$

In words: among unit directions $u$, pick the one whose worst case over all admissible predictors $H$ is best. This follows an EleutherAI blog result by Belrose. It assumes the concept is linear and that the parts of $w$ orthogonal to $\delta$ are unconstrained. It does not say the direction is the model's own mechanism.

## The three measurements, and the fourth number that does the work

**Success Rate.** GPT-4o reads the text before and after steering and outputs 1 if the concept now appears. No human agreement check is reported.

**Semantic Similarity.** Cosine similarity between Sentence-BERT embeddings (all-mpnet-base-v2) of the generated text and the concept description.

**Logit Boost.** The paper exponentiates the change in the target word's logit:

$$\text{LogitBoost} = \frac{e^{\,\text{logit}_{\text{steered}}}}{e^{\,\text{logit}_{\text{base}}}} = e^{\,\Delta \text{logit}}$$

So a value of 1 means no change, and a value below 1 means the word became less likely. Read it in logit units by taking the natural log. A boost of ${10}^{21}$ is a logit change of about 48 (**author-computed**), which is very large but not absurd for raw logits. The exponent turns ordinary differences into astronomical ones, so ratios between these numbers should not be read as ratios of causal strength.

**DUI, the Distribution Uniformity Index.** For each metric the paper reports the *peak* over layers and also how spread out the effect is:

$$\text{DUI} = 1 - \text{Gini}, \qquad \text{Gini} = \frac{\sum_{i=1}^{L} (2i - L - 1)\, x_{(i)}}{L \sum_{i} x_i}$$

Here $x_{(i)}$ are the per-layer values sorted from smallest to largest and $L$ is the number of layers. A DUI near 0 means one layer does everything. A DUI near 1 means every layer does the same.

**Worked example (author-computed).** Take eight layers. If one layer scores 0.8 and the rest score 0, DUI is 0.125. A symmetric bump with values $0, 0, 0.1, 0.2, 0.3, 0.2, 0.1, 0$ gives about 0.49. Now add a floor of 0.4 to every layer. The bump is unchanged, yet DUI jumps to about 0.89.

![Three layer profiles with the same scale: one spike, one bump on a zero floor, and the same bump on a raised floor, with very different DUI values](/imgs/blogs/causal-probing-for-internal-visual-representations-in-multimodal-large-language-2.webp)

This is the most important thing to understand about the paper's headline. A raised floor means "the metric is already nonzero without much help from this layer". If a concept word shows up by chance at every layer, DUI goes up even though nothing about the representation is more distributed. The paper does not report an unsteered baseline for Success Rate.

## Results: the main table

The averages over six models from Table 2 are below.

| Category | Peak Success | Peak Similarity | DUI (Success) | DUI (Similarity) | DUI (Logit Boost) |
| --- | --- | --- | --- | --- | --- |
| Entity | 0.587 | 0.408 | 0.071 | 0.024 | 0.932 |
| Visual style | 0.257 | 0.485 | 0.338 | 0.053 | 0.965 |
| Emotion | 0.754 | 0.585 | 0.341 | 0.052 | 0.899 |
| Abstract | 0.253 | 0.329 | 0.429 | 0.038 | 0.942 |

Three readings hold.

- **Emotion steers best.** It has the highest average peak Success Rate and similarity, reaching 0.900 Success Rate on Gemma3-4B.
- **Abstract concepts steer worst.** Average peak Success Rate is 0.253, and Qwen3-VL-32B falls to 0.160.
- **Entities are sharply peaked by Success Rate.** DUI of 0.071 is far below the other three, with Gemma3-4B at 0.012.

The localization claim is read off the first DUI column only. The other two DUI columns do not repeat it. By Similarity, abstract concepts (0.038) are *more* concentrated than style (0.053) and emotion (0.052). By Logit Boost, all four categories sit between 0.899 and 0.965.

The DUI columns are also puzzling. A Similarity DUI of 0.024 needs almost all the similarity in one layer, yet the similarity curves stay well above zero everywhere. A Logit Boost DUI near 0.93 means nearly equal values across layers, although they span many powers of ten. I suspect a swap or a different underlying quantity, but the one-sentence definition cannot settle it.

### The entity versus abstract gap

The text says abstract concepts show a logit boost more than ten orders of magnitude below entities. The table says it depends on the model.

![Peak Logit Boost on a power-of-ten axis: entity and abstract values per model, with LLaVA's abstract value above its entity value](/imgs/blogs/causal-probing-for-internal-visual-representations-in-multimodal-large-language-3.webp)

On Gemma3-4B the gap is about 25 orders of magnitude. On LLaVA-OneVision, the abstract peak ($3.6 \times {10}^{7}$) is *higher* than the entity peak ($2.5 \times {10}^{7}$). The text also says entity boosts range from ${10}^{10}$ to $5.2 \times {10}^{21}$, while the table has entity values as low as $2.5 \times {10}^{7}$.

One cell stands out. Gemma3-4B abstract Logit Boost is $9.2 \times {10}^{-5}$, a logit *drop* of about 9 (**author-computed**). The same model has a peak abstract Success Rate of 0.304. The two peaks may come from different layers, but the paper does not discuss it.

## Scaling: does depth help abstract concepts?

This is the paper's boldest claim. Bigger models show lower DUI (tighter localization) for entities, style and emotion, and higher DUI (wider spread) for abstract concepts. From that the authors conclude that depth is "indispensable" for encoding abstract concepts.

There are only two within-family size pairs, so every cell can be checked (Success Rate DUI, Table 2).

| Category | Qwen3-VL 8B to 32B | Matches claim? | Gemma3 4B to 27B | Matches claim? |
| --- | --- | --- | --- | --- |
| Entity | 0.089 to 0.083 | Yes, barely | 0.012 to 0.099 | No, spread grows |
| Style | 0.164 to 0.157 | Yes, barely | 0.523 to 0.443 | Yes |
| Emotion | 0.525 to 0.272 | Yes | 0.306 to 0.314 | No, flat |
| Abstract | 0.299 to 0.411 | Yes | 0.307 to 0.410 | Yes |

Only the abstract row is consistent. And the largest abstract DUI, 0.732, comes from LLaVA-OneVision **8B**, a small model. Without it the abstract average drops from 0.429 to about 0.37 (**author-computed**), barely above emotion's 0.34.

Nor does more spread mean more success. From Qwen3-VL 8B to 32B, the abstract peak Success Rate *falls* from 0.174 to 0.160 while similarity moves from 0.203 to 0.214. In Gemma3, Success Rate does rise, from 0.304 to 0.360. So "scaling gives deeper layers to process complex concepts" is one reading of two data points, not something the experiment isolates. Size also changes hidden width, training data and the vision stack.

## Which layers do the work

For each sample, the authors record which injection layer gave the highest semantic similarity, then histogram those winning layers.

![Figure 3 from Deng et al. (2026): histograms of the best steering layer for entity, style, emotion and abstract concepts in Gemma3 4B (top) and 27B (bottom)](/imgs/blogs/causal-probing-for-internal-visual-representations-in-multimodal-large-language-fig2.webp)

The paper's reading:

- **Entity** is bimodal: a middle peak they attribute to perception, and a final peak they attribute to accumulation.
- **Style** is broad, like a constant bias added throughout.
- **Emotion** clusters in intermediate layers.
- **Abstract** leans towards the late layers.

The shapes look similar between 4B and 27B and differ across families, which the authors put down to shared architecture and training. That is plausible but untested. The text also calls style "the broadest and most uniform dispersion", while Success Rate DUI ranks abstract (0.429) as more uniform than style (0.338). These measure different things, and the paper does not reconcile them.

### A careful follow-up on the two entity peaks

Appendix E.2 splits entity samples into those peaking at layer 19 and at layer 33. Target-word embeddings of the two groups overlap, and so do their concept vectors, so neither word meaning nor image content explains the split. Their similarity curves do differ between those layers, so it is not just noise. The authors read the first group as "grounded then discarded" and the second as accumulating. Why a given sample joins one group stays open.

## How hard should you push?

![Figure 4 from Deng et al. (2026): induction rate, similarity and Logit Boost by injection layer for five steering strengths](/imgs/blogs/causal-probing-for-internal-visual-representations-in-multimodal-large-language-fig3.webp)

Raising $\alpha$ from 0.1 to 1 helps. At $\alpha = 5$, similarity and Logit Boost keep rising, past ${10}^{25}$, while the rate at which the concept is actually produced drops in deep layers. A push that large swamps the other features a sentence needs, so the model holds the idea very strongly and cannot say it cleanly.

So internal scores and behaviour can move in opposite directions. The left axis is labelled Induction Rate, and the caption names no model.

## Reverse steering: is the direction necessary?

Adding a vector shows that it is *enough* to produce a behaviour. To show the model *needs* it, subtract it from an image that does contain the object:

$$h^{l} \leftarrow h^{l} - \alpha \cdot v^{l}_{c}$$

The metric is **Mention Rate**, how often the target entity still shows up in the description.

![Figure 5 from Deng et al. (2026): mention rate falls under strong reverse steering in deep layers while the target word's Logit Boost rises](/imgs/blogs/causal-probing-for-internal-visual-representations-in-multimodal-large-language-fig4.webp)

The left panel supports suppression, with an important qualification read from the plot. At $\alpha = 1$, the strength used for every positive-steering number, Mention Rate barely moves, staying near 0.55 across layers. The clear drop to around 0.2 needs $\alpha$ of 3, 5 or 10, and only in deep layers. So the direction can suppress the word when pushed hard, but even then the word survives about one time in five. That is partial dependence, not necessity.

The right panel is stranger. While mentions fall, the target word's Logit Boost *rises*, to between ${10}^{6}$ and ${10}^{8}$. The paper explains this as the model fighting back: the residual stream says "no cat", the image encoder keeps feeding "cat" through **cross-attention**, and attention over-weights the image patches to compensate.

I think this is wrong on the architecture. As far as I know (my knowledge, not the paper's), these four model families do not use cross-attention to the image encoder. Visual tokens sit in the same self-attention sequence as the text.

A self-attention version of the story is possible, but no attention weights are shown, and the limitations section admits the mechanism is only inferred. Subtraction may simply have distorted the whole output distribution.

## Does seeing auxiliary lines help solve geometry?

The last experiment is a neat idea. In geometry, drawing one extra line often unlocks a problem. The authors use the GeoLaux dataset and build an "auxiliary line" vector: positive images are solution diagrams with the helper lines drawn, negatives are the bare problem figures.

They then track two kinds of words. **Relationship words** such as *parallel* and *perpendicular* describe what the lines show. **Action words** such as *connect* and *extend* describe doing something.

![Figure 6 from Deng et al. (2026): Logit Boost for relationship words climbs under steering while action words stay near one and fall in late layers](/imgs/blogs/causal-probing-for-internal-visual-representations-in-multimodal-large-language-fig5.webp)

Relationship words are boosted by many orders of magnitude. Action words stay near 1 at small $\alpha$, rise to about 5 at $\alpha = 10$ in middle layers, and drop below 1 after roughly layer 20. So steering changes how the model describes the figure far more than what it proposes to do.

![Figure 7 from Deng et al. (2026): answer accuracy and construction rate with and without steering on three models, with accuracy on images that have the lines drawn](/imgs/blogs/causal-probing-for-internal-visual-representations-in-multimodal-large-language-fig6.webp)

Behaviour agrees.

| Model | Accuracy: base to steered | Construction rate: base to steered | Accuracy with lines drawn in the image |
| --- | --- | --- | --- |
| Qwen3-VL-32B | 45.6 to 46.2 | 12.6 to 12.2 | 55.1 |
| LLaVA-OneVision-1.5-8B | 48.2 to 45.9 | 16.3 to 14.6 | 52.6 |
| Gemma3-27B | 51.5 to 53.1 | 13.9 to 15.3 | 61.5 |

The last column makes this experiment informative. Drawing the lines raises accuracy by 9.5, 4.4 and 10.0 points (**author-computed**). Steering moves it by +0.6, -2.3 and +1.6 points. So the models *can* benefit from auxiliary lines, but the averaged vector recovers almost none of that benefit.

The paper concludes that models treat lines as static features, not operators that drive reasoning. A simpler explanation is not ruled out: an averaged vector cannot say *which* line. Each problem needs its own construction, and averaging keeps only what they share, roughly "extra lines exist". That predicts more relationship words and no better answers.

## Faithfulness: does the vector copy the real image?

Appendix D asks whether steering imitates what seeing the concept does. It compares the logit change from adding the vector to a concept-free image with the logit change from showing the real concept image:

$$\rho = \frac{\text{NIE}}{\text{TE}}, \qquad \text{TE} = \sum_{i} \left[ \text{logit}(y_c \mid x^{+}_{c,i}) - \text{logit}(y_c \mid x^{-}_{c,i}) \right]$$

Here $y_c$ is the target word, $\text{TE}$ is the total effect of the real image, and $\text{NIE}$ replaces the positive image with the negative one plus the injected vector. A $\rho$ near 1 means the push reproduces the logit effect of seeing the thing.

| Model | Entity | Style | Emotion | Abstract |
| --- | --- | --- | --- | --- |
| Qwen2.5-VL-7B | 0.88 | 0.92 | 0.85 | 0.78 |
| Qwen3-VL-8B | 0.92 | 0.94 | 0.89 | 0.82 |
| Qwen3-VL-32B | 0.95 | 0.97 | 0.93 | 0.88 |
| LLaVA-OneVision 8B | 0.93 | 0.90 | 0.86 | 0.80 |
| Gemma-3-4B | 0.92 | 0.85 | 0.93 | 0.84 |
| Gemma-3-27B | 0.98 | 0.93 | 0.94 | 0.84 |

These are high, the best evidence that the vectors are not arbitrary perturbations. The claimed scaling law "particularly" for abstract concepts holds for Qwen3-VL (0.82 to 0.88) but not Gemma3, which stays at 0.84. The layer and $\alpha$ used for $\rho$ are not stated.

## Two more appendix results

**Context matters.** Natural negative images give a better Success Rate than pure white or Gaussian noise images. White gives the highest Logit Boost but few mentions, so the model seems to need somewhere plausible to put the object.

**Emotions are separable.** A confusion matrix of injected emotion against boosted emotion words is strongly diagonal, so the vectors encode more than "negative mood". One loose end: EmoSet's eight categories with Contentment as baseline leave seven vectors, yet the case study injects "happiness", which is not among them.

## Critique

**What is strong.** Using both adding and subtracting is the right instinct, six models is a fair spread, and the faithfulness check and the with-lines-drawn accuracy are better than usual.

**What is weak.**

- **Category is confounded with data construction.** Entity and style use matched pairs, emotion and abstract use unrelated images. Differences between categories could come from pair quality, extraction prompt or vocabulary, not from how the network stores them.
- **No random-direction or shuffled-label control.** A random vector with the same norm, per layer, would show how much of each effect is simply disturbance. A vector built from shuffled positive and negative labels would do the same.
- **No uncertainty.** No confidence intervals or seeds are reported, yet differences such as 0.089 versus 0.083 are read as trends.
- **Headline sentences outrun the table.** The scaling claim fails on two Gemma cells, the ten-orders gap fails on LLaVA, and the entity logit range is misstated.
- **Mechanisms are inferred, not observed.** Cross-attention compensation and "safety priors" are never measured.

**The ablation I would run first.** Build entity vectors from unrelated piles of photos, as the abstract ones are, and recompute DUI. A climb towards the abstract value would mean the result was about pairing.

**What would change my mind.** If, with matched-quality pairs for all four categories, a norm-matched random control and error bars, abstract concepts still showed higher DUI than entities on all three metrics and the gap grew with size in several families, I would accept that depth is carrying distributed abstract meaning.

## What to take away

Three things are useful if you steer multimodal models. A difference of means over about 100 image pairs can often inject a concept at $\alpha = 1$. Internal logit scores are a poor guide to behaviour, so tune on generated text. And a vector averaged over varied examples keeps the common part and loses the specific part.

Read "entities are local, abstract ideas are distributed" as a hypothesis to test, not a settled map. Related reading: [activation steering against hallucination in vision-language models](/blog/paper-reading/ai-interpretability/activation-steering-decoding-mitigating-hallucination-in-large-vision-language), [activation replay in vision-language-action policies](/blog/paper-reading/ai-interpretability/not-all-features-are-created-equal-a-mechanistic-study-of-vision-language) and [auditing a perfect linear probe](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta).

## References

- Zehao Deng, Tianjie Ju, Zheng Wu, Liangbo He, Jun Lan, Huijia Zhu, Weiqiang Wang, Zhuosheng Zhang. *Causal Probing for Internal Visual Representations in Multimodal Large Language Models.* EMNLP 2026. [https://aclanthology.org/2026.emnlp-main.209/](https://aclanthology.org/2026.emnlp-main.209/)
- [Activation steering decoding for hallucination in LVLMs](/blog/paper-reading/ai-interpretability/activation-steering-decoding-mitigating-hallucination-in-large-vision-language)
- [Not all features are created equal: activation replay in vision-language-action policies](/blog/paper-reading/ai-interpretability/not-all-features-are-created-equal-a-mechanistic-study-of-vision-language)
- [Linear probes detect task format, not reasoning mode](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta)
