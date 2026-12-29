---
title: "Activation Steering Decoding: Cutting LVLM Object Hallucination With Two Opposite Nudges"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Su and coauthors average hidden states over hallucinated and grounded sentences, steer a vision-language model both ways, contrast the two logit vectors, and what the numbers do and do not establish."
tags: ["paper-reading", "interpretability", "activation-steering", "hallucination", "vision-language-models", "contrastive-decoding", "linear-probing", "multimodal", "acl-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Activation Steering Decoding: Mitigating Hallucination in Large Vision-Language Models through Bidirectional Hidden State Intervention"
  authors: "Jingran Su, Jingfan Chen, Hongxin Li, Yuntao Chen, Qing Li, Zhaoxiang Zhang"
  venue: "ACL 2025 (long paper, read from the ACL Anthology PDF)"
  url: "https://aclanthology.org/2025.acl-long.634/"
---

> [!tldr]
> - **Claim.** Object hallucination in large vision-language models (LVLMs) leaves a linearly readable trace in the hidden states. Averaging that trace gives a steering vector, and contrasting a forward-steered pass with a backward-steered pass suppresses hallucinated objects without any training.
> - **Headline numbers.** On LLaVA-1.5-7B, sentence-level hallucination on CHAIR falls from 51.0% to 40.0%, and greedy POPE accuracy on the COCO split rises from 85.13% to 88.01%. The reported latency overhead is 11.6% to 18.6%.
> - **Most interesting detail.** The paper's own strength grid shows that steering only the negative branch already gets most of the POPE-COCO gain (my reading of Figure 5).
> - **Where it is thin.** The main equation is printed with its sign reversed, the contrast coefficient is never reported, the steering strengths appear to be picked on the evaluation split, and the sentence-level labels leave the probe free to read position in the caption.

A captioning model looks at a photo of a woman hugging a cat on a couch and reports a chair, a television, a remote control and a bowl of snacks. None of them are there. The sentences are fluent, the objects are plausible for a living room, and that plausibility is exactly the problem.

The paper I read here, from a team at The Hong Kong Polytechnic University and the Chinese Academy of Sciences, asks whether the model's internal state looks different while it is inventing things. If it does, you can push the state the other way at inference time. The method is called **Activation Steering Decoding**, or ASD.

The recipe is short. Collect hidden states from captions the model wrote itself, sort them by whether their sentence mentions an object that is not in the image, subtract the two averages, and use the difference as a steering direction. Then run the model twice per token, once pushed each way, and subtract the logits.

![Method overview from Su et al. (2025), Figure 1: calibration-set activation collection on the left, two steered passes and their logit contrast on the right](/imgs/blogs/activation-steering-decoding-mitigating-hallucination-in-large-vision-language-fig1.webp)

*Figure 1 of the paper. Panel (a) builds the steering vector from a calibration set. Panel (b) applies it in both directions at inference and contrasts the next-token predictions.*

## The problem in one paragraph

An LVLM is a language model that also receives image features. It predicts the next word from the image, the prompt and the words already written. When the language prior is strong, the model can write what usually appears in such scenes instead of what appears in this one.

Fixes come in families. Retraining with better data or a hallucination-aware loss costs compute and labels. Training-free options either boost the visual signal or contrast the logits against a degraded run, as in visual contrastive decoding (VCD), which compares the real image with a distorted copy.

ASD belongs to the training-free contrast family, but its contrast is not built from a degraded image. It is built from the model's own hidden states, moved along a direction that separates invented content from grounded content. That makes it a form of activation steering, closer to the text-side work on contrastive activation addition than to image-side decoding tricks.

## Where the labels come from

To find a direction for hallucination you need examples of the model hallucinating, labelled by token. The authors build them from MSCOCO, a dataset that lists the objects present in each image across 80 categories.

The pipeline has four steps.

1. Ask the base model, for each image, "Please describe the image in detail."
2. Split the answer into sentences with the NLTK library.
3. Find every COCO object mentioned in each sentence, using a synonym list per category and substring matching.
4. If a sentence names any object that is not in the image's ground-truth set, label **every token in that sentence** as hallucinated. Otherwise label every token as grounded.

In symbols, for token $y$ in sentence $s$ of the caption for image $I$,

$$
L(y) = \begin{cases} 1 & \text{if } O(s) \setminus G(I) \neq \emptyset \\ 0 & \text{otherwise} \end{cases}
$$

Here $O(s)$ is the set of objects mentioned in the sentence, $G(I)$ is the set of objects annotated in the image, and the backslash is set difference. So $L(y) = 1$ means "this token lives in a sentence that mentions at least one absent object".

![Worked example of sentence-level labels: every token of a sentence that mentions an absent chair is marked hallucinated, including function words](/imgs/blogs/activation-steering-decoding-mitigating-hallucination-in-large-vision-language-1.webp)

*My illustration of the labelling rule, not a paper figure. Only one word is wrong, but the whole sentence inherits the label.*

This rule is cheap and needs no human annotator, which is its appeal. It also has two side effects worth holding on to for later. Function words such as "there" and "is" count as hallucinated, and the label really describes a sentence, not a token.

Substring matching brings its own noise. A naive match of a short category name can fire inside a longer unrelated word, and COCO's object list is not exhaustive, so a real object that was never annotated counts as invented. The paper does not report a manual audit of label quality.

## Is the signal linearly readable?

Before steering, the authors check that hallucinated and grounded states are separable at all. The tool is a **linear probe**: a single linear classifier trained on the hidden state of one layer to predict $L(y)$.

The analogy is a thermometer held against each floor of a building. If a cheap thermometer reads the difference, the heat is there and easy to reach, and you do not need a complex instrument.

The data: 500 images from the COCO training set yield 42,160 grounded and 12,113 hallucinated token states from LLaVA-1.5-7B. They balance this by sampling 11,000 of each, hold out 2,000 of those 22,000 for testing, and train on the rest. One probe per layer, across all 32 layers, at three training sizes.

![Probing accuracy and F1 by layer for 0.2k, 2k and 20k training samples from Su et al. (2025), Figure 2](/imgs/blogs/activation-steering-decoding-mitigating-hallucination-in-large-vision-language-fig2.webp)

*Figure 2 of the paper. Accuracy climbs with depth and with training size, peaking at 82.49% with 20k training samples.*

Accuracy rises with depth and training size. The authors conclude that hallucination "manifests as distinct, identifiable patterns" in the activation space. The measured fact is narrower: the two label groups differ along some linear direction. Whether that direction means "I am inventing an object" or something correlated with it is a separate question, and I come back to it in the critique.

## Building the steering vector

The probe is only a check. The steering direction itself is not the probe's weight vector but a simpler **difference of means**, computed separately at each layer $l$.

The intuition is a two-cluster picture. Take the average point of all grounded states and the average point of all hallucinated states. The arrow from the second to the first says which way "more grounded" is, on average.

$$
v^{l} = \frac{1}{P}\sum_{y:\,L(y)=0} z_{l}(y) \;-\; \frac{1}{N}\sum_{y:\,L(y)=1} z_{l}(y)
$$

Here $z_l(y) \in \mathbb{R}^d$ is the hidden state of token $y$ at layer $l$, $d$ is the hidden width, $P$ counts grounded tokens and $N$ counts hallucinated tokens. The result $v^l$ is one vector per layer.

A note on fidelity, because the printed version is different. Equation 1 in the PDF sums over $L(y)=1$ first, which the paper's own labelling defines as hallucinated, divides that sum by $P$ (the factual count), and subtracts the $L(y)=0$ sum divided by $N$. The surrounding text says the vector points from hallucination to non-hallucination, and the Figure 1 legend agrees. I have written the version that matches the text and the results. Taken literally, the printed formula would point the wrong way and mix up the normalisers.

The PDF links no code repository, so this is not something I can check against an implementation.

![Two clusters of illustrative hidden states, their means, the arrow between them, and one state pushed both ways along it](/imgs/blogs/activation-steering-decoding-mitigating-hallucination-in-large-vision-language-2.webp)

*An illustrative two-dimensional picture of a space with thousands of dimensions. The positive branch moves toward the grounded mean and the negative branch moves away from it.*

### A tiny numerical example

Suppose a layer had only two dimensions. Three grounded tokens have states with mean (2, 1), and two hallucinated tokens have states with mean (0, 2). Then $v = (2, 1) - (0, 2) = (2, -1)$.

A new token with state $z = (1, 1)$ pushed with strength ${0.2}$ becomes $(1.4, 0.8)$. Pushed backwards with strength ${0.4}$ it becomes $(0.2, 1.4)$.

Note that $v$ is used at its raw length. The strength $\lambda$ multiplies the mean difference itself, not a unit vector, so a value of ${0.2}$ means "a fifth of the gap between the two class means". Values are therefore not comparable across models.

## Steering, then contrasting

The obvious way to use $v^l$ is to add it to the hidden states during generation:

$$
z_l^{\text{steered}} = z_l + \lambda v^{l}
$$

where $\lambda$ sets the strength. The paper calls this direct vector steering. It helps up to a point, then hurts, because a large push distorts whatever else the state encodes, including what the image contains.

ASD gets more effect from smaller tugs by reading the difference between two runs.

The positive model $\pi^{+}$ runs with $+\lambda^{+} v$ and the negative model $\pi^{-}$ runs with $-\lambda^{-} v$. Their logits, the unnormalised scores over the vocabulary, are combined as

$$
\text{logit}_{\text{ASD}} = (1+\alpha)\,\text{logit}_{\pi^{+}} - \alpha\,\text{logit}_{\pi^{-}}
$$

Here $\alpha$ is the contrast weight. You can rewrite the right side as $\text{logit}_{\pi^{+}} + \alpha(\text{logit}_{\pi^{+}} - \text{logit}_{\pi^{-}})$: start from the grounded-leaning prediction, then add more of whatever distinguishes it from the hallucination-leaning one.

![Illustrative logit bars for two candidate words: the absent word wins the negative branch, the contrast suppresses it](/imgs/blogs/activation-steering-decoding-mitigating-hallucination-in-large-vision-language-3.webp)

*Illustrative numbers that I chose, with the contrast weight set to one. The word that the hallucination-leaning branch favours is the one that the contrast pushes down.*

In the illustration, the positive branch already prefers "couch" only narrowly, 2.0 against 1.8. The negative branch loves "table", 2.4 against 1.2. The combination gives 2.8 against 1.2, so a near tie turns into a clear decision.

The paper does **not report the value of** $\alpha$ anywhere I can find. It appears in Equation 3 and in the limitations paragraph, which calls it a hyperparameter, but the implementation section only lists the grid for $\lambda$. This is a real reproducibility gap, since $\alpha$ scales the whole contrast.

### What the contrast does, under a linear approximation

This part is my analysis, not the paper's. Suppose the logits changed roughly linearly with the steering strength, $\text{logit}(\lambda) \approx \ell_0 + \lambda g$, where $\ell_0$ is the unsteered output and $g$ is the sensitivity. Substituting both branches gives

$$
\text{logit}_{\text{ASD}} \approx \ell_0 + \big[(1+\alpha)\lambda^{+} + \alpha\lambda^{-}\big]\, g
$$

So in the linear regime, ASD is the same as direct steering with a larger effective strength. With $\alpha = 1$, a choice I am assuming only for arithmetic, the reported best pair of ${0.2}$ and ${0.4}$ would act like a single push of ${0.8}$.

Yet the paper shows direct steering degrading well before ${0.8}$. So either $\alpha$ is small, or the gain comes from the **nonlinearity** of the network: two small pushes stay in a well-behaved region where the difference is informative. The paper argues for the second, saying the contrast lets you use small intensities and preserve semantics. A direct test would be to plot accuracy against effective strength for both methods on one axis, and the paper does not do that.

### Cost per token

Two branches sound like double the work, but they run as a batch of two. The intervention itself is a vector addition at each layer, which is tiny next to attention and feed-forward blocks.

On an NVIDIA L20 the paper measures 516.9 ms versus 612.8 ms for 20 tokens and 2211.7 ms versus 2467.8 ms for 100 tokens, overheads of 18.6% and 11.6%. The batched trick works because one query rarely fills a modern GPU. On a server already running at full batch size, the second branch would cost real throughput, which the single-query timing cannot show.

## Results

The evaluation uses two hallucination benchmarks. **POPE** asks yes or no questions about whether an object is in the image, with 9,000 questions each drawn from MSCOCO, A-OKVQA and GQA. **CHAIR** generates captions for 500 COCO validation images and counts invented objects: CHAIR_S is the share of captions with at least one, CHAIR_I the share of mentioned objects that are invented.

The calibration set is 1,000 MSCOCO training images per model. The models are LLaVA-1.5-7B and Qwen-VL-Chat. The baselines are VCD and VDD-None, another logit-level method.

### Captioning

| LLaVA-1.5-7B | CHAIR_S (lower is better) | CHAIR_I (lower is better) | Recall |
| --- | --- | --- | --- |
| Base | 51.0 | 14.7 | 82.8 |
| + VCD | 47.8 | 14.1 | 82.7 |
| + VDD-None | 50.2 | 14.3 | 83.2 |
| + ASD | **40.0** | **11.3** | 82.0 |

This is the strongest result in the paper. ASD cuts CHAIR_S by 11.0 points, a relative drop of about 22% (my calculation), while recall slips by only 0.8. VCD and VDD-None cut CHAIR_S by 3.2 and 0.8 points.

For scale, with 500 captions the binomial standard error on a proportion near one half is about 2.2 points (my calculation). The ASD gain is several times that, and the VDD-None change is well within it. No confidence intervals or repeated runs are reported.

![CHAIR_S and CHAIR_I against generated token length for four methods, from Su et al. (2025), Figure 3](/imgs/blogs/activation-steering-decoding-mitigating-hallucination-in-large-vision-language-fig3.webp)

*Figure 3 of the paper. Solid lines are CHAIR_S, dashed lines are CHAIR_I. The ASD curves separate from the others as captions get long.*

The authors highlight a sharp rise around 80 tokens and ASD's flatter slope beyond it. One caution from me: if these curves are computed on captions cut at each length, CHAIR_S can only go up, because a longer caption keeps every earlier mistake and gets more chances to add one. The paper does not say how the curve is built, so read the slope of CHAIR_I, a ratio, as the more informative line.

### Yes or no questions

| POPE, greedy decoding | MSCOCO acc. | A-OKVQA acc. | GQA acc. |
| --- | --- | --- | --- |
| LLaVA-1.5-7B | 85.13 | 78.99 | 76.60 |
| + VCD | 85.16 | 78.92 | 76.49 |
| + VDD-None | 86.87 | 82.02 | 79.99 |
| + ASD | **88.01** | **85.10** | **83.49** |
| Qwen-VL-Chat | 86.44 | 85.92 | 75.23 |
| + ASD | **88.09** | **87.29** | **83.77** |

The gains are largest on GQA and A-OKVQA for LLaVA, even though the steering vectors were fitted on COCO captions. That is a mild but real sign of transfer to other question sources, with the caveat that all three still ask about object presence.

The abstract speaks of over 10% F1 improvement on POPE. In Table 1, the LLaVA F1 gains under greedy decoding are 1.84, 3.04 and 3.00 points. Only the Qwen-VL-Chat GQA cell (14.51 greedy, 13.65 sampled) clears ten. The body text is more careful than the abstract.

The paper also reports a "direct sampling" mode, described as sampling from the raw logit distribution. There the base model is weaker (81.49% on COCO) and ASD gains 5.70, 8.66 and 9.48 points across the three subsets. Part of that is probably that a sampled baseline has more noise to remove.

### General abilities

A hallucination fix that makes the model timid or blunt is not worth much. Table 3 checks six general benchmarks.

| LLaVA-1.5-7B | MME | MMMU | MM-Vet | TextVQA | MMBench | LLaVA-Bench |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 1810.70 | 35.44 | 31.10 | 45.76 | 65.46 | 58.90 |
| + ASD | 1827.21 | 38.78 | 33.80 | 46.40 | 65.38 | 61.60 |

Nothing drops meaningfully, and MMMU and MM-Vet rise by 3.34 and 2.70 points. The MME gain of 16.51 is on a scale near 1,800, so it is under 1% (my calculation). For Qwen-VL-Chat the picture is flatter: MME falls by 14.35 while MMMU rises by 3.00.

Why would a hallucination direction fitted on object captions improve college-level multiple choice? The paper does not explain it. One possibility, which is my speculation, is that the contrast sharpens the logits in general, and any benchmark where the right answer was narrowly losing to a generic one benefits.

### Qualitative examples

![Two captioning examples comparing regular decoding with ASD, from Su et al. (2025), Figure 4](/imgs/blogs/activation-steering-decoding-mitigating-hallucination-in-large-vision-language-fig4.webp)

*Figure 4 of the paper. Red marks hallucinated objects in the regular caption and green marks details that ASD added.*

The left example drops the invented chair, TV, remote, bowl and snacks. The right one drops the giraffes and birds. It also adds "several other zebras" in the background, which the authors mark as an accurate detail. Two hand-picked examples show what success looks like, not how often it happens.

## Ablations that matter

### Steering strength

Both strengths are searched over ${0}$ to ${0.5}$ in steps of ${0.1}$.

![Grid of POPE-COCO accuracy change for positive and negative steering strengths, from Su et al. (2025), Figure 5](/imgs/blogs/activation-steering-decoding-mitigating-hallucination-in-large-vision-language-fig5.webp)

*Figure 5 of the paper. Rows are the positive-branch strength, columns the negative-branch strength, cells are accuracy change in points against 85.13%.*

The best cell is $\lambda^{+} = {0.2}$ with $\lambda^{-} = {0.4}$, a gain of 2.88 points. Strong positive steering with little negative steering hurts, falling to minus 2.71 in the top left.

Look at the bottom row, where the positive branch is not steered at all. Negative strength alone gives 2.30, 2.69 and 2.66 points at ${0.1}$, ${0.2}$ and ${0.3}$. The best two-sided cell is only 0.19 points above the best one-sided cell (my subtraction).

![Bar comparison of the best POPE-COCO gain for both branches, negative only, positive only and direct steering](/imgs/blogs/activation-steering-decoding-mitigating-hallucination-in-large-vision-language-4.webp)

*My regrouping of values read from Figures 5 and 6. Each bar is the best cell of its family, picked on the same split it is scored on. The direct-steering value is approximate.*

So on this benchmark, most of the benefit seems to come from **contrasting against an amplified-hallucination branch**, not from correcting the main branch. That has the same shape as contrastive decoding in general: make a deliberately worse model and subtract it. The method's name stresses bidirectionality, and the grid suggests the two directions are far from equally important.

### Calibration size

| Calibration images | POPE-COCO acc. | CHAIR_S | TextVQA |
| --- | --- | --- | --- |
| none (base) | 85.13 | 51.00 | 45.76 |
| 100 | 87.72 | 40.40 | 46.22 |
| 500 | 87.79 | 38.80 | 46.24 |
| 1,000 | 88.01 | 40.00 | 46.40 |

One hundred images already deliver nearly everything. This looks at odds with the probing section, which says about 20k samples are needed for reliable patterns. It is less of a clash than it appears, since 500 images produced about 54k token states, so 100 images already hold on the order of 10k (my estimate).

It is also expected on statistical grounds. A difference of two means is a low-variance estimator, far easier to pin down than the weights of a probe in a few thousand dimensions.

### Direct steering without contrast

The authors also apply $v$ alone, with no contrast. On COCO the gain peaks around 1.8 points at $\lambda = {0.3}$. On A-OKVQA and GQA the optimum is lower, and at ${0.5}$ accuracy falls by about 3 and 3.5 points.

The paper explains the weaker transfer by noting that the vector is built from COCO object categories. Direct steering therefore both helps less and breaks more easily than ASD. That comparison is the best evidence in the paper that the contrast step earns its second forward pass.

## Critique

**What is strong.** The method is simple, needs no training, and reuses labels that already exist. It is tested on two models. The CHAIR gain is large compared with the baselines run in the same setup.

**The probe may be reading position, not hallucination.** Labels are per sentence, and invented objects plausibly show up later in long captions. Hidden states encode position strongly. A probe, and a mean difference, can therefore pick up "late in the caption" and call it hallucination.

Token samples are also held out at random from the pooled set, as far as the text describes. Tokens from one sentence share a label and very similar context, so they can land on both sides of the split. Splitting by image and matching positions between the classes would settle both worries.

**Selection on the evaluation split.** The best cell in Figure 5 equals the headline 88.01% in Table 1, which implies the strengths were chosen on the same questions that are reported. No validation split for $\lambda$ is mentioned, and Qwen-VL-Chat's values are not given. In fairness, the neighbouring cells sit between about 2.2 and 2.8 points, so the gain does not hinge on one lucky cell.

**Caption length is missing.** CHAIR_S rewards saying less. The paper reports recall, which barely moves and argues against gross truncation, but it gives no mean caption length or object count per caption.

**Under-specified details.** The value of $\alpha$, the token positions that receive the intervention, and code are all absent. The paper says the addition happens on hidden states at each layer, but not whether it applies to image tokens, text tokens or only the newest one.

**Scope.** The vector is built from 80 object categories, so it targets invented objects. Wrong colours, wrong spatial relations and invented actions are out of reach, which the authors state in their limitations.

**What would change my mind.** I would accept that $v$ is a hallucination direction if a version fitted on position-matched sentences, split by image, kept most of the CHAIR reduction with strengths chosen on a separate validation set. I would accept that the direction is what matters if a random vector of the same norm, run through the same two-branch contrast, gave nothing. That control is missing, and it is cheap.

## What to take from it

If you want to try this on your own model, the steps are cheap: a hundred or so annotated images, one captioning pass each, two averages per layer, then a batch of two at inference. Fit $v$ per model, choose the strengths on data you will not report, and log caption length next to CHAIR.

For the interpretability reader, the finding is modest but usable. Some linear direction separates grounded from invented sentences well enough to steer with. The paper does not show which layers carry the causal effect, what the direction encodes, or whether it acts on visual attention at all.

Three related reads on this site go further into the mechanism. [Kernelized activation steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering) asks what to do when a single direction is too blunt. [SteerVAD](/blog/paper-reading/ai-interpretability/steering-and-rectifying-latent-representation-manifolds-in-frozen-multi-modal-ll) intervenes on a few attention heads of a frozen multimodal model instead of every layer. [Do I know this entity?](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models) finds an interpretable unknown-entity direction in text-only hallucination.

## References

- Jingran Su, Jingfan Chen, Hongxin Li, Yuntao Chen, Qing Li, Zhaoxiang Zhang. [Activation Steering Decoding: Mitigating Hallucination in Large Vision-Language Models through Bidirectional Hidden State Intervention](https://aclanthology.org/2025.acl-long.634/). ACL 2025, pages 12964 to 12974.
- [Kernelized activation steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering)
- [SteerVAD: steering and rectifying latent manifolds in frozen multimodal LLMs](/blog/paper-reading/ai-interpretability/steering-and-rectifying-latent-representation-manifolds-in-frozen-multi-modal-ll)
- [Knowledge awareness and hallucinations in language models](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models)
