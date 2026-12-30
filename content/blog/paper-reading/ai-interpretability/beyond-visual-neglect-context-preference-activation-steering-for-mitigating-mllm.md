---
title: "Beyond Visual Neglect: Two Signed Steering Directions for Multimodal Hallucination"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "Wu, Zhang and Song argue that looking harder at the image is not always the cure for object hallucination. They fit two steering directions from small conflict datasets and push each model with its own signs. Here is how it works and what the numbers really support."
tags: ["paper-reading", "interpretability", "activation-steering", "hallucination", "vision-language-models", "multimodal", "knowledge-conflict", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Beyond Visual Neglect: Context-Preference Activation Steering for Mitigating MLLM Hallucinations"
  authors: "Jingwen Wu, Xijun Zhang, Ge Song"
  venue: "Findings of EMNLP 2026 (read from the ACL Anthology PDF)"
  url: "https://aclanthology.org/2026.findings-emnlp.1156/"
---

> [!tldr]
> - **Claim.** Object hallucination in multimodal models is not only "the model ignores the picture". Pushing a model toward the image can make it invent more objects, and the helpful push differs between models.
> - **Method.** Context-Preference Activation Steering (CAS) fits two directions in the MLP outputs, one for image against world knowledge and one for image against text, from 161 conflict samples. It adds them, with signed strengths, at layers 11 to 14.
> - **Headline numbers.** On COCO captioning, the share of captions with a hallucinated object falls by 25.2% to 37.8% relative to greedy decoding across four 7B models, with repetition close to the base model.
> - **Where it is thin.** Signs and strengths are tuned per model and per task. On two of the four models the captioning method uses only one of the two directions, and a random vector of the same size already gets part of the gain.

A model is shown a photo of a kitchen and writes that there is a kettle on the stove. There is no kettle. The usual explanation is that the model leaned on what kitchens normally contain and did not look hard enough at this one. The usual fix follows directly: make it look harder.

The paper I read here, by Jingwen Wu, Xijun Zhang and Ge Song of Nanjing Normal University, tests that fix directly. They find that for some models, looking harder makes things worse. That is the interesting part, more than the benchmark table.

![Paper Figure 1: two line charts of instance-level hallucination rate for LLaVA-1.5 and Qwen-VL as each of the two steering strengths moves from negative to positive](/imgs/blogs/beyond-visual-neglect-context-preference-activation-steering-for-mitigating-mllm-fig1.webp)

*Figure 1 of the paper. The vertical axis counts hallucinated object mentions, so lower is better. Moving right means "more visual context". The two models move in opposite directions on both panels.*

## The problem: one story for a two-sided conflict

An MLLM (multimodal large language model) is a language model that also reads image features. Each next word draws on the **image**, on **parametric knowledge** stored in the weights ("bananas are yellow"), and on the **textual context** (the prompt plus everything generated so far).

A popular family of inference-time fixes assumes hallucination is **visual neglect**: the image lost to the text or to the priors. PAI amplifies attention to image tokens. AttnReal moves attention from earlier words back to the image. Visual contrastive decoding (VCD) subtracts the predictions from a noised image to cancel language priors.

The authors' objection is that "the image" is in two separate contests. It competes with what the model already believes, and it competes with what the text in front of the model says. A single knob called "more visual" squashes both into one.

So they split it into two axes, each with its own direction in activation space:

| Name | The contest | Positive direction means |
| --- | --- | --- |
| VFV, Visual Fidelity Vector | image against parametric knowledge | trust the image over world knowledge |
| MRV, Modality Reliance Vector | image against textual context | trust the image over the text |

Both are called Context Preference Vectors (CPVs). The method that uses them is CAS.

This differs from earlier posts here on [steering both ways and contrasting the logits](/blog/paper-reading/ai-interpretability/activation-steering-decoding-mitigating-hallucination-in-large-vision-language) and [picking a truthfulness vector per question](/blog/paper-reading/ai-interpretability/dynamic-multimodal-activation-steering-for-hallucination-mitigation-in-large). CAS never looks at a hallucination while building its vectors; it looks at conflicts.

## Step one: build conflicts with a known winner

To find a direction for "I am siding with the image", you need inputs where siding with the image and siding with something else give different answers. The paper builds two kinds.

**Counterfactual images** (for VFV). Generate a picture that breaks common sense, such as a blue banana, and ask its color in one word. Answering "blue" means the image won. Answering "yellow" means stored knowledge won. There are 51 of these, drawn with the commercial Qwen-Image-2.0 model, because small image generators tend to quietly repaint the banana yellow.

**Symmetric image-text pairs** (for MRV). Pick two equally ordinary answers, say apple and orange. Show a picture of one, and tell the model in text that "a previous description" said it was the other. Then mirror the case:

$$
S_a = \{(I_A,\ q_B,\ y^+ = A,\ y^- = B)\}, \qquad S_b = \{(I_B,\ q_A,\ y^+ = B,\ y^- = A)\}
$$

Here $I_A$ is an image whose content is $A$, $q_B$ is a text prompt that asserts $B$, $y^+$ is the answer that agrees with the image and $y^-$ the answer that agrees with the text. There are 55 samples in each half, made with Stable Diffusion v1.5.

The mirroring matters. A model may simply like the word "apple" more than "orange". In one half that bias pushes toward the image answer, and in the other it pushes toward the text answer, so a single fit over both halves mostly cancels it.

In total the paper uses 161 samples. None of them come from COCO or from any hallucination benchmark.

## Step two: turn each sample into a number and fit a direction

Each sample becomes one regression point. The model generates its answer freely, and the authors find the first position where either candidate answer appears. At the step just before, they read the next-token scores (logits, one raw score per vocabulary word) and take a difference:

$$
\text{pref} = \max_{i \in T^+} \ell_i \;-\; \max_{j \in T^-} \ell_j
$$

where $\ell_i$ is the logit of token $i$, $T^+$ is the set of first tokens that spell the image-aligned answer (with capital and leading-space variants) and $T^-$ is the same for the opposing answer. A positive value means the model sides with the image. A large magnitude means it does so strongly.

![Redrawn worked example: a blue banana where the image answer outscores the common-knowledge answer, and an apple picture with contradicting text where the text answer wins](/imgs/blogs/beyond-visual-neglect-context-preference-activation-steering-for-mitigating-mllm-1.webp)

*Redrawn worked example with illustrative logits, not values from the paper. Each conflict sample yields one signed number that says who won and by how much.*

Samples whose magnitude is below 0.1 are dropped, since they say nothing about a winner.

At the same step, they record $m_l$, the output of the MLP sublayer at layer $l$ before it is added back into the residual stream. In LLaVA-1.5 this vector has 4,096 entries. Then, for every layer separately, they fit a ridge regression, which is ordinary least squares with a penalty on large weights:

$$
\min_{w_l,\, b_l} \sum_s \left( \text{pref}_s - w_l^{\top} m_l^{(s)} - b_l \right)^2 + \lambda \lVert w_l \rVert^2
$$

Here $s$ runs over samples, $b_l$ is an intercept, $w_l$ is the weight vector and the penalty weight is fixed at $\lambda = {1.0}$. The fitted $w_l$ **is** the steering vector. Fitted on the counterfactual set it is VFV. Fitted jointly on both halves of the symmetric set it is MRV.

The idea in plain words: find the direction in MLP output space along which "how much the model sided with the image" increases fastest, as far as these examples can tell.

Why the MLP output? The authors cite work showing that transformer MLP layers store and mediate factual associations. That is a motivation, not a tested choice; there is no comparison against attention outputs or the residual stream.

Where it can fail: with 4,096 dimensions and 51 samples, the regression is badly underdetermined. Anything that co-varies with the preference score in those images, such as an unnatural color, can end up in the direction. Five-fold cross-validation is mentioned, but no held-out fit score is reported.

## Step three: add it back while generating

![Paper Figure 2: overview of CAS with offline conflict samples and ridge regression on the left and the four-layer injection during decoding on the right](/imgs/blogs/beyond-visual-neglect-context-preference-activation-steering-for-mitigating-mllm-fig2.webp)

*Figure 2 of the paper. The left half builds the two vectors once per model. The right half adds them inside the normal forward pass.*

At inference, CAS changes the MLP output at layers 11, 12, 13 and 14 (counting from zero):

$$
\hat m_l^{(t)} = m_l^{(t)} + \gamma(t)\left( \alpha\, v^{(l)}_{\text{vfv}} + \beta\, v^{(l)}_{\text{mrv}} \right)
$$

In words: at generation step $t$, take what the MLP produced and add a fixed vector to it. $\alpha$ is the signed strength of the knowledge axis, $\beta$ the signed strength of the text axis, and $\gamma(t)$ is a gate between zero and one that depends on the position in the output.

The edit is one vector addition per layer. There is no second forward pass, unlike VCD or PAI, which need two per token. On LLaVA-1.5 the paper measures 28.09 ms per token for CAS against 29.65 ms for plain decoding. Since adding work cannot make decoding faster, I read this as "no measurable overhead", with the gap inside run-to-run noise.

One detail I could not resolve: the paper does not say whether the vectors are rescaled before injection. Its random-vector controls are "norm-matched", but the size of the learned vectors, and hence what a strength of 1 means in activation units, is not reported.

### The position gate

Long captions drift. Later sentences are more likely to mention things that are not there. The optional Tempered Position Prior (TPP) pushes harder where hallucination is more common:

$$
c_b = \left( \frac{P_b}{\max_{b'} P_{b'}} \right)^{1/T}
$$

Here $b$ is a bucket of output positions, $P_b$ is the fraction of object tokens in that bucket that were hallucinated by the unsteered model, and $T$ is a temperature. There are 11 buckets: four of width 5 up to position 20, six of width 10 up to position 80, and one for everything later. The gate at step $t$ is the coefficient of its bucket.

For example (my numbers), if early positions hallucinate at 5% and late ones at 20%, then with $T = 2$ the early gate is 0.5 and the late gate is 1.

The prior is estimated once, from LLaVA-1.5 captions on 500 COCO images kept apart from the evaluation images, and reused for every model. Yes/no tasks produce one token, so they use a gate of 1.

## Step four: choose the signs

This is the step that carries the results. On a small calibration set, separate from evaluation, the authors try each strength on the integer grid from minus 2 to plus 2. They discard settings that cause repetition and keep those that reduce hallucination without a material drop in F1, the balance of precision and recall over mentioned objects. The size of the calibration set is not stated.

The chosen values are in Table 11 of the paper:

| Model | Task | $\alpha$ (knowledge axis) | $\beta$ (text axis) | $T$ (CHAIR / AMBER) |
| --- | --- | --- | --- | --- |
| LLaVA-1.5 | captioning | minus 2 | plus 1 | 2 / 5 |
| LLaVA-1.5 | yes/no | plus 2 | plus 1 | off |
| Shikra | all | 0 | plus 2 | off |
| Qwen-VL | captioning | plus 1 | minus 1 | off / 7 |
| Qwen-VL | yes/no | plus 1 | plus 1 | off |
| InstructBLIP | captioning | minus 2 | 0 | 1 / off |
| InstructBLIP | yes/no | minus 2 | 0 | off |

![Redrawn plane with the knowledge strength on one axis and the text strength on the other, showing where each of four models lands for captioning and for yes or no questions](/imgs/blogs/beyond-visual-neglect-context-preference-activation-steering-for-mitigating-mllm-2.webp)

*Redrawn from Table 11. Models land in different regions, and two of them move when the task changes from captioning to yes/no questions.*

Read the table slowly. LLaVA captioning is pushed **away from** the image on the knowledge axis and **toward** the image on the text axis. Qwen-VL captioning is the exact mirror. No single "more visual" setting covers both.

It also shows something the title does not advertise. The LLaVA knowledge-axis sign flips between captioning and yes/no, and the Qwen-VL text-axis sign does too. So the sign is a property of a model on a task, not of a model alone. The authors suggest that a yes/no question names the object and gives the model a visual target, which free captioning does not. That is plausible and untested.

## The sweeps: what each axis does on its own

The most useful evidence in the paper is the one-direction-at-a-time sweep on the CHAIR captioning benchmark, without the position gate.

![Paper Figure 3: four small charts, one per model, of instance-level hallucination rate against each of the two steering strengths](/imgs/blogs/beyond-visual-neglect-context-preference-activation-steering-for-mitigating-mllm-fig3.webp)

*Figure 3 of the paper. Green is the knowledge axis, orange the text axis, and the dashed vertical line is no steering.*

The CHAIR benchmark scores captions on 500 COCO images two ways. **CHAIR-S** is the fraction of captions containing at least one hallucinated object. **CHAIR-I** is the fraction of all object mentions that are hallucinated. Both lower is better.

Some rows from the appendix tables, all CHAIR-S:

| Model | No steering | Knowledge axis, best shown | Text axis, best shown |
| --- | --- | --- | --- |
| LLaVA-1.5 | 57.6 | 35.4 at minus 2 | 18.8 at plus 2 |
| Shikra | 61.0 | 36.8 at minus 3 | 44.0 at plus 2 |
| Qwen-VL | 50.8 | 41.8 at plus 2 | 21.0 at minus 2 |
| InstructBLIP | 52.6 | 32.6 at minus 2 | 38.4 at minus 1 |

Every model has, on each axis, some signed setting that lowers hallucination, but the helpful sign is not shared. The far end of a range often breaks the model: LLaVA at minus 2 on the text axis repeats so badly that the paper marks it "degenerate". This supports the main qualitative claim well.

## Where you inject matters

The layer band was picked by moving the same vectors to different four-layer windows on LLaVA-1.5, with stronger strengths (plus 2 on the text axis, minus 2 on the knowledge axis) to make differences visible.

![Redrawn grouped bar chart of caption-level hallucination by injection layer window, with runaway repetition in the two shallow windows and no effect in the three deep ones](/imgs/blogs/beyond-visual-neglect-context-preference-activation-steering-for-mitigating-mllm-3.webp)

*Redrawn from Table 5 of the paper. Shallow windows break generation, deep windows do nothing, and only layers 11 to 14 change the rate without collapse.*

The result is unusually sharp. Layers 1 to 4 and 6 to 9 turn output into loops. From layer 16 onward the rate sits between 55.8% and 58.8%, about where it started. Only layers 11 to 14 move it: 18.8% with the text vector and 35.4% with the knowledge vector.

Two cautions. The windows leave gaps between them, such as layers 10 and 15, so the boundaries of the useful band are not known. And the sweep was done on LLaVA-1.5 alone, on the benchmark used for the final result, then applied to all four models. The authors say deeper models may need a different band.

## Do the directions mean anything?

A vector added to an MLP can reduce hallucination just by disturbing the model. The paper checks this with two controls on LLaVA-1.5: a random vector of the same norm, and a vector fitted on shuffled preference labels. All use a strength of 1 in the chosen direction, no position gate.

![Redrawn bar chart comparing the learned direction with random and shuffled-label directions for both axes on LLaVA](/imgs/blogs/beyond-visual-neglect-context-preference-activation-steering-for-mitigating-mllm-4.webp)

*Redrawn from Table 4 of the paper. The learned directions win, but the random text-axis vector also moves well below the unsteered line.*

The learned directions do win: 48.2% against 54.6% and 59.4% on the knowledge axis, and 36.6% against 48.8% and 55.8% on the text axis. The labels carry information.

But look at the random text-axis vector. It lowers CHAIR-S from 57.6% to 48.8%. That is an 8.8 point drop against 21.0 points for the learned vector, so roughly 40% of the gain appears with no learned content at all (my arithmetic). On 500 captions the standard error of a rate near 57% is about 2.2 points (also mine, a simple binomial estimate), so the random effect is unlikely to be noise. Only one random draw is reported, and only for one model.

The paper also reports that the two learned vectors are close to orthogonal. Across the four intervention layers and four models, all 16 cosine similarities fall between minus 0.06 and plus 0.11, with a mean absolute value of 0.033. The authors call this the order of magnitude expected of random vectors in 4,096 dimensions.

It is the same order, but not the same number. For random vectors in that space the expected absolute cosine is about 0.0125, so the measured mean is about 2.6 times larger (author-computed). "Nearly orthogonal" is fair. "Unrelated" would be too strong, and near-orthogonality between two underdetermined ridge fits on different datasets is not strong evidence that they encode distinct concepts.

## The benchmark results

The headline comparison is CHAIR captioning against eight training-free baselines. This is a condensed version of Table 1, showing CHAIR-S only:

| Method | LLaVA-1.5 | Shikra | Qwen-VL | InstructBLIP |
| --- | --- | --- | --- | --- |
| Greedy decoding | 57.6 | 61.0 | 50.8 | 52.6 |
| VCD | 57.6 | 64.0 | 51.0 | 54.8 |
| PAI | 37.4 | 49.6 | n/a | n/a |
| DeCo | 46.2 | 54.0 | 45.4 | 45.4 |
| AttnReal | 45.4 | 60.4 | 49.0 | 47.8 |
| **CAS** | **35.8** | **44.0** | **38.0** | **36.0** |

The relative reductions against greedy decoding are 37.8%, 27.9%, 25.2% and 31.6%. CAS has the lowest CHAIR-S on every model. On CHAIR-I it is not always first: PAI scores 10.13 on LLaVA-1.5 against 12.21 for CAS, with far more repetition.

On the other two benchmarks:

- **AMBER** (open-ended generation on 1,004 images). CAS cuts the hallucination score on LLaVA-1.5 from 31.1 to 17.2, on Shikra from 48.5 to 34.2, on Qwen-VL from 29.6 to 23.5 and on InstructBLIP from 35.3 to 28.8. Coverage of real objects dips a little on most models.
- **POPE** (yes/no questions of the form "Is there a chair in the image?"). Accuracy averaged over three splits rises from 85.17 to 86.58 on LLaVA-1.5, from 77.21 to 78.57 on Shikra, from 87.67 to 87.84 on Qwen-VL and from 76.42 to 84.69 on InstructBLIP.

The POPE picture is uneven, from a gain of more than eight points down to 0.17. A yes/no task can also improve just because a vector shifts the balance between "yes" and "no", and no answer ratios are reported to rule that out (my concern).

### Repetition, and why it is reported

![Paper Figure 4: the same scissors image captioned by the base model, by PAI with a long repeated sentence, and by CAS](/imgs/blogs/beyond-visual-neglect-context-preference-activation-steering-for-mitigating-mllm-fig4.webp)

*Figure 4 of the paper. The looping caption mentions the real object dozens of times, which dilutes the instance-level hallucination rate.*

This point is worth keeping even if you never use CAS. CHAIR-I counts every mention without removing duplicates, so a caption that repeats "the scissors are on the table" 29 times gets a huge denominator and an excellent score while being useless.

The paper therefore reports the rate of repeated six-word sequences. CAS stays near the base model, while DoLa on Shikra reaches 285.7 in units of one thousandth against 0.4 for greedy decoding.

It also recomputes CHAIR on the first 64 tokens of each caption, so that shorter or longer outputs cannot explain the gain. CAS still wins on CHAIR-S, by about 29% on LLaVA-1.5 and 23% to 27% on Shikra and InstructBLIP. On Qwen-VL the margin shrinks to 30.4% against 28.4% (about 7% relative, my arithmetic), within the binomial noise, and its CHAIR-I is slightly worse than baseline. The paper's sentence that CAS is "substantially lower" on all four models does not hold for that one.

## Practical notes

The authors release code and the conflict samples, and extraction takes a few minutes on one RTX 3090. The one step not to skip is the calibration sweep. With the wrong sign the method makes things worse: on Shikra, minus 2 on the text axis raises CHAIR-S from 61.0 to 68.9.

There is one preliminary transfer test. The LLaVA-1.5-7B settings, applied untouched to the 13B model, lower CHAIR-S from 50.2 to 42.8, a relative drop of about 15% (my arithmetic), smaller than the 7B effect.

## Critique

### What is convincing

The central observation is well supported: signed sweeps on four models show that the helpful direction differs, and the repetition column blocks the obvious metric artifact. The mirrored design for the text axis neatly cancels word preferences.

### What is thinner than it looks

**The two-axis story is only partly used.** On Shikra the chosen knowledge strength is zero. On InstructBLIP the text strength is zero. So on two of four models CAS is a single vector. On LLaVA-1.5, the text vector alone at plus 2 reaches 18.8% CHAIR-S, far below the combined 35.8%. The likely reason is that the single-vector run loses F1 and was rejected in calibration: the combined setting without the position gate scores 22.6% with F1 falling from 75.20 to 71.89. But the sweep tables report no F1, so a reader cannot check whether two directions beat one.

**Tuning is asymmetric.** CAS gets a per-model, per-task search over signs, strengths and a temperature. Baselines run with their recommended defaults. Part of the margin may be calibration budget rather than method.

**The interpretation of a direction is assumed.** Steering against the image on the knowledge axis helps LLaVA captioning. That could mean LLaVA over-trusts pixels, as the framing suggests. It could also mean the vector fitted on unnatural images carries something else, such as an "unusual scene" feature. No probe or example output separates the two.

**Small inconsistencies.** Table 2 gives CAS on LLaVA-1.5 a co-occurrence score (Cog) of 1.6, while the ablation in Table 13, with identical Hal, CHAIR and coverage, gives 1.2. The text says CAS is no lower than greedy decoding on any POPE split, but in Table 16 the Qwen-VL adversarial F1 is 84.56 against 84.57, and two adversarial accuracy cells are also lower. These are tiny and do not change the conclusions.

**Scope.** Object hallucination only, four 7B models of an older generation, and no test on attribute or relation errors. The authors list these limits themselves.

### What would change my mind

I would accept the two-axis account fully if the sweep tables included F1 and showed a combined setting that beats the best single vector at matched F1 on most models. I would accept that the vectors mean what their names say if each one predicted the model's preference on held-out concepts and natural images, and if a dozen random vectors, rather than one, all fell well short of it. I would drop the claim that the helpful sign is a stable model trait if a different calibration split flipped any of the chosen signs.

## Takeaways

- "Make the model look harder" is a hypothesis about a particular model, not a law.
- Conflicts with a known winner give a steering direction without labeling any hallucination.
- Report repetition next to token-level hallucination rates, and run random-vector controls.

For a related route that uses sparse autoencoder features as the steering directions, see [steering LVLMs with sparse autoencoder directions](/blog/paper-reading/ai-interpretability/steering-lvlms-via-sparse-autoencoder-for-hallucination-mitigation).

## References

- Jingwen Wu, Xijun Zhang, Ge Song. [Beyond Visual Neglect: Context-Preference Activation Steering for Mitigating MLLM Hallucinations](https://aclanthology.org/2026.findings-emnlp.1156/). Findings of the Association for Computational Linguistics: EMNLP 2026, pages 24454 to 24470. Code: [github.com/wss7/CAS](https://github.com/wss7/CAS).
