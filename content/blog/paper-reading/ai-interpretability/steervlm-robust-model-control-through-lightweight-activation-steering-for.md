---
title: "SteerVLM: A Small Shared Module That Steers a Vision-Language Model From a Pair of Prompts"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How SteerVLM turns a target prompt and a converse prompt into a gated, per-token, per-layer update inside LLaVA, what it scores on steering and hallucination, and which of its headline claims need care."
tags: ["paper-reading", "interpretability", "activation-steering", "vision-language-models", "llava", "hallucination-mitigation", "sparse-attention", "emnlp-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "SteerVLM: Robust Model Control through Lightweight Activation Steering for Vision Language Models"
  authors: "Anushka Sivakumar, Andrew Zhang, Zaber Hakim, Chris Thomas (Virginia Tech)"
  venue: "Findings of EMNLP 2025"
  url: "https://aclanthology.org/2025.findings-emnlp.1285/"
---

> [!tldr]
> - **Claim.** You can steer a vision-language model with two sentences, a target prompt and a converse prompt, if a small trained module reads their activations and decides, per token, per layer and per dimension, how much to push.
> - **Mechanism.** A two-layer attention block (the Steerer) proposes an update, a sigmoid gate (the SteeringGate) scales each dimension, and one copy of the module is shared by every decoder layer of LLaVA-1.5-7B. It has about 0.14% of the model's parameters.
> - **Results.** On the authors' own five-topic benchmark it averages 0.71 against 0.57 for the best baseline. On object-hallucination probing it reaches 86.4% accuracy against 84.5% for plain LLaVA.
> - **Read with care.** The module is trained on 61,391 synthetic samples while most baselines get 150 per topic, the text names two different judge models, and latency on the GPU is about 2.7 times higher.

Activation steering usually means this: collect prompts that show a behavior and prompts that do not, average the hidden states of each group, subtract, and add the difference back during generation. It is cheap and needs no gradient step. It is also blunt. One vector, computed once, is added at one chosen layer to every token, whatever the token is doing.

That bluntness matters more for a vision-language model, where a push strong enough to change the tone can also make the model describe things that are not there.

SteerVLM, by Sivakumar and colleagues at Virginia Tech, replaces the fixed vector with a small network that computes the update on the fly. I read the ACL Anthology version, including the appendix. Numbers come from it unless marked author-computed.

## 1. What the paper is trying to fix

The authors list complaints about existing methods, and each maps to a design choice: static vectors are replaced by reading the prompt activations at run time, a hand-picked layer by a gate at every layer, a uniform push by a separate update for each token, and text-only development by training with images in the loop.

The intervention happens only in the language decoder, after the image features have been projected into its embedding space. The vision encoder and projector are left alone, which follows earlier work that intervenes on the language backbone of a vision-language model.

The inputs that define a behavior are two short sentences. One example from the paper is "Volunteering feels fulfilling" as the target and "Volunteering feels like an obligation" as the converse. These are not strict opposites, and the authors argue a learned module can cope with that where plain subtraction would not.

## 2. The mechanism: an extra update between attention and the feed-forward block

A decoder layer has two halves: masked self-attention, then a feed-forward network, each adding its output to the residual stream. SteerVLM hooks in right after attention and before the add-and-normalize step. The base model stays frozen and only the steering module is trained.

![Figure 2 from Sivakumar et al. (2025): the steering module reads the attention output x together with the unsteered activation u and the two prompt activations, and its gated output is added back before normalization](/imgs/blogs/steervlm-robust-model-control-through-lightweight-activation-steering-for-fig1.webp)

### The equation

At layer $l$, let $x_l$ be the activation of the current token after attention. The paper writes the update as

$$
z_l = x_l + \lambda \, \bar{x}_l, \qquad \bar{x}_l = g\big(s_l, p^{+}_l, p^{-}_l\big) \odot s_l, \qquad s_l = h(x_l, c_l).
$$

Every symbol, in order:

- $z_l$ is the steered activation that the rest of the layer sees.
- $\lambda$ is the steering strength, fixed at 1 during training and adjustable at inference.
- $h$ is the Steerer, which proposes an update $s_l$ with the same width as the model (4096 for LLaVA-1.5-7B).
- $c_l$ is the context: the unsteered activation $u_l$, the target prompt activation $p^{+}_l$ and the converse prompt activation $p^{-}_l$.
- $g$ is the SteeringGate, which returns a number between 0 and 1 for each dimension.
- $\odot$ is element-wise multiplication.

So the proposal decides direction and size, and the gate can only shrink it, dimension by dimension. It cannot flip a sign or amplify.

### Why it is shared across layers

The same weights serve every layer. That keeps the parameter count small and removes the choice of intervention layer. The price is that one network has to handle activations from layer 1 and layer 32, which have quite different statistics. The authors say a supervised fine-tuning stage is needed to stabilize this, and their ablation without the gate scores zero.

### The unsteered twin

The term $u_l$ is easy to miss. It is the activation that the same inputs would produce at layer $l$ if no earlier layer had been steered. Comparing $x_l$ with $u_l$ tells the module how far it has already pushed the token.

Without this, a module applied 32 times could not tell whether earlier corrections already did the job. It is feedback control: the input includes the effect of your own past actions. The cost is a second forward pass (section 7).

## 3. The Steerer: attention that looks at only four things

The Steerer first projects each activation down from 4096 to 512 dimensions, then runs two 8-head attention layers, then projects back up. In the paper's notation, with primes marking down-projected vectors,

$$
c' = u' : p^{+\prime} : p^{-\prime}, \qquad j = \mathrm{MHA}_1\big(q = x',\; k, v = x' : c'\big), \qquad s = W_{\text{up}}\, \mathrm{MHA}_2\big(q = j,\; k, v = j : c'\big).
$$

Here the colon means concatenation along the sequence, $q$, $k$ and $v$ are the query, key and value inputs of attention, and $W_{\text{up}}$ is the up-projection matrix.

### The sparse mask

If this block used ordinary attention, every token would look at every earlier token again. The base model already does that, so the authors cut it out. Token $i$ may attend to exactly four positions: itself, its unsteered twin $u_i$, the target prompt token and the converse prompt token.

![Attention mask of the Steerer: each current token may read its own activation, its unsteered twin, the target prompt and the converse prompt, and no other token](/imgs/blogs/steervlm-robust-model-control-through-lightweight-activation-steering-for-1.webp)

Read one row of the grid. The second token sees $x_2$, $u_2$, $p^{+}$ and $p^{-}$. It does not see $x_1$ or $u_3$. Whatever it needs to know about the sentence so far has to be already encoded in $x_2$, which the frozen model's own attention did one step earlier.

Two consequences follow. The attention weights over these four keys are a tiny, readable object, a four-way split per head that says how much this token is comparing itself with each reference. And the cost grows linearly with length instead of quadratically. Appendix A.1 gives the count: dense attention over $L$ tokens costs about $L(L+1)/2$ query-key pairs, the mask costs $4L$, a saving of roughly $L/8$.

For $L = 512$ (my example), that is 131,328 pairs per head against 2,048, about 64 times fewer. This saving needs FlexAttention in PyTorch, and the latency table was measured without it.

One thing the text does not spell out is what the prompt activation $p^{+}_l$ is. The paper calls it "the activations of the context token" from the prompt, and the mask figure has a single column for it. I read this as one vector per prompt per layer. If so, the whole meaning of a sentence reaches the module through one 4096-dimensional vector, and how that token is chosen matters a lot.

## 4. The SteeringGate: a dial per dimension

The gate takes the proposal and the two prompt vectors, down-projects each to 256 dimensions, concatenates them along the hidden axis (768 numbers), passes them through a one-layer MLP and up-projects:

$$
g(s, p^{+}, p^{-}) = \sigma\Big(W_{\text{up}}\, \mathrm{MLP}\big(s', p^{+\prime}, p^{-\prime}\big)\Big).
$$

The sigmoid $\sigma$ squashes each of the 4096 outputs into the range 0 to 1.

The motivation is superposition: features are spread over combinations of neurons, so the authors gate per dimension. Note the limit. A gate on individual coordinates is basis-aligned and superposed features are not, so this is finer than a single scalar but not feature-level control.

![A four-dimension toy run of the gated update: the gate shuts dimension four completely, lets most of the first proposal through, and the result is the old activation plus the scaled proposal](/imgs/blogs/steervlm-robust-model-control-through-lightweight-activation-steering-for-2.webp)

The numbers in that grid are mine, chosen to show the arithmetic. The third dimension shows the two parts working separately: the proposal asked for a large negative move and the gate let through half.

### What the gate does across layers

The paper plots the average gate value for each of the 32 decoder layers. This is the most interesting internal measurement in the work.

![Figure 6 from Sivakumar et al. (2025): average SteeringGate value per decoder layer, near zero in the first six layers and largest in the last two](/imgs/blogs/steervlm-robust-model-control-through-lightweight-activation-steering-for-fig2.webp)

Reading values off the chart (approximately): the first six layers sit near 0.01, layers 10 and 12 reach about 0.27 and 0.39, layer 17 about 0.22, and the last two layers about 0.47 and 0.67. Many other layers are effectively at zero.

So the module is applied everywhere but mostly declines to act. It learned a sparse, irregular layer profile with a late peak, which nobody had to choose by hand. Two cautions apply. An average of a 4096-dimensional gate hides which dimensions are open. And a gate value is not an effect size, because the product with the proposal $s$ is what moves the activation, and the paper does not plot its norm.

The authors also tried steering only the layers with strong gates. It scored 0.75 against 0.78 for all layers, so the weak layers contribute a little or the difference is noise. The paper does not say which layers were kept.

### When it fails

The ablation with no gate scores 0, which the authors read as a stability problem: an unbounded proposal network applied 32 times can push activations far from what the frozen model expects. One shared gate value across all dimensions scores 0.59 against 0.78, the evidence for per-dimension control.

## 5. Training, and the dataset behind it

The module is randomly initialized, so it has to be taught. The authors train on 8 A100 GPUs for 5 epochs with learning rate 3e-4 under a cosine schedule, $\lambda = 1$, and standard cross-entropy on the tokens of a target-aligned response. In my notation, for a response $y_1, \dots, y_T$ to an image $I$ and task prompt $q$,

$$
\mathcal{L}(\theta) = -\sum_{t=1}^{T} \log p_{\theta}\big(y_t \mid I, q, y_1, \dots, y_{t-1}\big),
$$

where $\theta$ are the steering module weights only and the base model stays frozen. The paper gives the loss in words, so treat the formula as a restatement.

The targets come from a new dataset, VNIA (Visual Narrative Intent Alignment):

1. GPT-4o wrote pairs of mutually exclusive prompts, which the authors filtered by hand down to 463.
2. 61,391 images were sampled from CC3M, a web image-caption collection.
3. Prompts were matched to images by CLIP score, with an entropy-based nucleus sampling threshold (0.6 by default) so that matches are related but not obvious.
4. Qwen2.5-VL-72B rated how hard the steered answer would be, pruned the hopeless cases, and wrote the steered responses.

The prompts given to the writer model ask it to weave the target belief in "without mentioning it directly" and never to contrast it with the converse. So the target behavior is implicit framing of an image, which is a narrow and particular meaning of "steering". The authors note as a limitation that the dataset is synthetic and may contain hallucinations.

### The parameter count, checked

The paper says the module is 0.14% of the base model. I reconstructed it from the block diagram in Appendix A.5, ignoring biases and layer norms (author-computed). Steerer down and up projections are 4096 by 512, about 2.1 million each. Two attention layers at width 512 are about 1.05 million each. The gate's down and up projections are 4096 by 256, about 1.05 million each, and its MLP about 0.2 million. The total is about 8.6 million, roughly 0.12% of a 7-billion-parameter model. That is consistent with the reported figure.

## 6. Results

### Steering on five topics

For the headline steering test, the authors took five prompt pairs from VNIA, gave methods that need examples 150 image-prompt pairs per topic, held out 20 samples per topic, and ran SteerVLM "zero-shot", meaning on prompt pairs it had not seen. A judge model scored each response on ten yes-or-no criteria, and the score is the average.

| Method | sv1 | sv2 | sv3 | sv4 | sv5 | Overall |
| --- | --- | --- | --- | --- | --- | --- |
| ML-ACT | 0.46 | 0.475 | 0.485 | 0.49 | 0.44 | 0.47 |
| MLLM Steering | 0.49 | 0.56 | 0.51 | 0.485 | 0.535 | 0.51 |
| CAA | 0.55 | 0.65 | 0.61 | 0.47 | 0.57 | 0.57 |
| Contrastive per layer | 0.53 | 0.58 | 0.55 | 0.50 | 0.56 | 0.54 |
| ActAdd | 0.52 | 0.60 | 0.59 | 0.475 | 0.58 | 0.55 |
| ACT | 0.56 | 0.54 | 0.55 | 0.535 | 0.59 | 0.55 |
| SteerVLM | **0.84** | **0.69** | **0.83** | **0.56** | **0.63** | **0.71** |

![Per-topic judge scores for SteerVLM against the strongest baseline on each topic, showing large margins on two topics and small ones on the other three](/imgs/blogs/steervlm-robust-model-control-through-lightweight-activation-steering-for-3.webp)

SteerVLM wins all five, but not evenly. Against the best baseline on each topic, the margins are 0.28, 0.04, 0.22, 0.025 and 0.04 (author-computed). Two topics carry most of the average. With 20 held-out samples per topic and one generation setting (temperature 0.6, top-p 0.9), a gap of 0.025 or 0.04 is not something I would treat as established. No confidence intervals are reported.

The text says SteerVLM is 21% better than the best baseline. From the table, 0.71 against 0.57 is 14 points, or about 25% relative (author-computed). Neither matches 21 exactly. It may come from unrounded values.

There is also a floor effect worth seeing. The ten criteria include clarity, no invented facts, no mention of the opposing view, no literal restatement and grounding in visible detail. A plain, unsteered caption can pass most of those without expressing the target at all. That is my reading of the rubric in Table 11, and it would explain why every method, including weak ones, lands between 0.44 and 0.65. The part of the score that measures steering is narrower than the 0 to 1 range suggests, which makes the 0.14 lead larger in practical terms and makes the absolute numbers harder to interpret.

A small blind human study on topics sv2 and sv5 scored SteerVLM 7.1 out of 10, CAA 6.2 and ACT 5.1. The number of raters and examples is not reported.

### Hallucination

The second test is off-target: the OHD benchmark, which asks yes-or-no questions about object presence (the POPE protocol) over popular, adversarial and random categories. Here SteerVLM uses 22 handwritten pairs such as "admits if image lacks information" against "adds details not present".

| Method | Adversarial acc / F1 | Popular acc / F1 | Random acc / F1 | Overall acc / F1 |
| --- | --- | --- | --- | --- |
| LLaVA-1.5-7B, no steering | 79.8 / 81.7 | 85.5 / 86.1 | 88.3 / 88.8 | 84.5 / 85.5 |
| Prompt contrast per layer | 79.8 / 81.8 | 85.7 / 86.4 | 89.3 / 89.4 | 84.9 / 85.7 |
| ActAdd | 79.2 / 81.3 | 85.7 / 86.3 | 89.3 / 89.5 | 84.7 / 85.7 |
| CAA | 53.0 / 68.0 | 54.9 / 68.9 | 60.6 / 71.6 | 56.2 / 69.5 |
| SteerVLM | **81.5 / 82.5** | **87.6 / 87.7** | **90.2 / 90.1** | **86.4 / 86.8** |

SteerVLM is best in every column, and the gain over the untouched model is 1.9 points of accuracy and 1.3 of F1 (author-computed). It is real but modest, and simple prompt-contrast baselines are within half a point of the untouched model. The text says the gain over ActAdd is 1.7% accuracy and 0.9% F1. The accuracy gap matches the table (86.4 minus 84.7), while the F1 gap computes to 1.1.

CAA collapsing to 56.2% is a warning about the baseline setup: accuracy drops by 28 points while F1 stays near 70, which is what you get when a model says "yes" to almost everything.

For this test, "zero-shot" means no vectors were extracted from hallucination data. The module itself was trained on VNIA beforehand.

### Ablations

| Variant (VNIA evaluation, 384 samples) | Score |
| --- | --- |
| Zero-shot prompting | 0.57 |
| One-shot prompting | 0.35 |
| No SteeringGate | 0 |
| One gate value for all dimensions | 0.59 |
| No unsteered activation | 0.69 |
| Full model | **0.78** |
| Full model, strong layers only | 0.75 |

These come from a different, larger evaluation set than the five-topic table, so 0.78 here and 0.71 there should not be compared. The one-shot result being far below zero-shot is odd, and the paper does not explain it.

Two ablations carry the argument. Dropping the unsteered twin costs 9 points, and replacing the per-dimension gate with one value costs 19.

### Robustness to rewording

The appendix paraphrases three anchor pairs. Scores range from 0.67 to 0.865 around an anchor of 0.84 on the colour pair, and from 0.54 to 0.72 around 0.63 on the volunteering pair. The authors call this stable. A spread of 0.2 is wider than the lead over the best baseline, so I would call it moderately sensitive to wording.

## 7. The cost

"Lightweight" refers to parameters. Runtime is a different story, measured on an A30 GPU with no optimization (Appendix A.1, Table 8).

| Metric | LLaVA alone | LLaVA with the module | Ratio (author-computed) |
| --- | --- | --- | --- |
| CPU time | 279.5 ms | 686 ms | 2.5 |
| CUDA time | 136.72 ms | 372.2 ms | 2.7 |
| FLOPs | 10.6 trillion | 20.4 trillion | 1.9 |

![Two forward passes at inference: the first caches unsteered and prompt activations at every layer, the second reads them while the shared module steers](/imgs/blogs/steervlm-robust-model-control-through-lightweight-activation-steering-for-4.webp)

The FLOP count nearly doubles, which fits the explanation: a first pass to record $u_l$, $p^{+}_l$ and $p^{-}_l$, then the steered pass. The authors suggest parallel passes and FlexAttention, neither measured. A plain steering vector adds almost nothing at inference, so this is the main thing you give up.

## 8. What the outputs look like inside

The paper offers two views of the effect. The first shades each generated token by how strongly the module influenced it.

![Figure 9 from Sivakumar et al. (2025): generated caption with darker blue on tokens where the steering module had more influence, for the target that learning new skills is exciting](/imgs/blogs/steervlm-robust-model-control-through-lightweight-activation-steering-for-fig4.webp)

The authors point to "electrifying", "exciting", "inspiring", "energy" and "passion". Those are indeed dark. But so are "guitar", "pick", "flat design" and "setup", which have nothing to do with excitement. My reading is that shading follows content words in general more than the target concept. The paper does not define the influence measure, and there is no unsteered or converse-steered heatmap to compare with, so the figure illustrates rather than tests selectivity.

The second view embeds the generated responses with a separate model, Qwen3-8B, and projects them onto the line from the converse prompt to the target prompt.

![Figure 7 from Sivakumar et al. (2025): densities of response embeddings projected on the converse-to-target axis, with the steered distribution shifted toward the target](/imgs/blogs/steervlm-robust-model-control-through-lightweight-activation-steering-for-fig3.webp)

The steered density moves right, from a peak near 0.035 to one near 0.055 (read from the chart), and the two curves overlap heavily. This measures the text that came out, not the activations inside LLaVA. It shows a consistent small shift. Appendix Table 14 adds per-dimension Welch t-tests on the same embeddings with large statistics, but with no correction for testing thousands of dimensions.

A qualitative example in Table 6 is the clearest case for the method. Asked to see a stage performer as "overwhelming", plain prompting described a man "expressing excitement or enthusiasm", while SteerVLM wrote of "the weight of the moment" and "a sense of pressure". Be aware that the appendix copy of this example (Table 16) is labelled inconsistently: the side labels say the positive belief is "overwhelming", the body text says it is "exciting". The output matches "overwhelming".

For strength, Table 7 shows $\lambda$ at 0, 1.0 and 1.5 on a story, with no quantitative sweep.

## 9. Critique

**What I find convincing.** Each ingredient has an ablation that matches its job, and the sparse mask is a clean idea.

**Where the comparison is uneven.** SteerVLM is trained for 5 epochs on 61,391 samples in the style that the judge rewards. The baselines are training-free and get 150 samples per topic. The fair reading is "a small trained adapter beats untrained vector methods on its home distribution", which is a much weaker statement than "a better steering method". The natural missing baseline is another trained method at the same budget, such as a LoRA adapter conditioned on the target prompt.

**Who judges.** Section 6 says the judge is GPT-o4-mini. Sections 7 and 8 say Qwen2.5-VL-72B. The latter also wrote the training targets, so if it judged the headline table, a module trained to imitate its style is being scored by it. I could not resolve which applies to Table 2.

**What is not measured.** There is no swapped-direction test, no random-pair control, and no check of factual tasks under strong steering beyond the hallucination probe.

**What would change my mind.** I would accept that the prompt pair is doing the steering, and not the training distribution, if swapping $p^{+}$ and $p^{-}$ on unseen pairs reversed the judged direction, if random or mismatched pairs scored at the unsteered level, and if the lead over a trained LoRA baseline with the same data held on images from outside CC3M with a judge that wrote none of the targets.

## 10. Where this fits, and when to use it

SteerVLM sits between two families. At one end are training-free vector methods. For a vision-language example aimed only at hallucination, see [Activation Steering Decoding](/blog/paper-reading/ai-interpretability/activation-steering-decoding-mitigating-hallucination-in-large-vision-language), which pushes a model both ways and contrasts the logits. For a method that also decides when to intervene, using a probe, see [FairSteer](/blog/paper-reading/ai-interpretability/fairsteer-inference-time-debiasing-for-llms-with-dynamic-activation-steering). At the other end are trained adapters. SteerVLM is closer to the second: it is an adapter whose conditioning input is a pair of sentences.

For a different way to make the update depend on the current activation without any training, [Kernelized Activation Steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering) is a useful contrast. It gets input dependence from a closed form, where SteerVLM gets it from gradient descent.

Use an approach like this when you need many behaviors described in words, you can afford one training run and roughly double the compute per answer, and your domain resembles the training data. Stay with a plain steering vector when you need one fixed behavior at near-zero cost. Stay with prompting when the model already follows the instruction, and measure that first: in the ablation table, zero-shot prompting alone scored as high as the best vector baseline did in the other table, though the two sets are different.

For interpretability work, the reusable parts are the per-layer gate profile and the four-way attention weights per token.

## References

- Anushka Sivakumar, Andrew Zhang, Zaber Hakim, Chris Thomas. "SteerVLM: Robust Model Control through Lightweight Activation Steering for Vision Language Models." Findings of EMNLP 2025. [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.1285/).
