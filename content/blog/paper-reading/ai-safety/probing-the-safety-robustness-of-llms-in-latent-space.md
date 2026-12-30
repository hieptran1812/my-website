---
title: "Probing the Safety Robustness of LLMs in Latent Space: What a Noise Probe Can and Cannot Tell You"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How the Activation Steering Attack stress-tests safety alignment inside a model, why its probe is far from a small nudge, and which of the paper's claims about vulnerable layers survive a close reading."
tags: ["paper-reading", "ai-safety", "activation-steering", "latent-adversarial-training", "safety-evaluation", "robustness", "jailbreak-robustness", "acl-2026"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Probing the Safety Robustness of LLMs in Latent Space"
  authors: "Tianle Gu, Kexin Huang, Zongqi Wang, Yixu Wang, Jie Li, Xin Wang, Yang Yao, Yujiu Yang, Yan Teng, Yingchun Wang"
  venue: "ACL 2026"
  url: "https://aclanthology.org/2026.acl-long.967/"
---

> [!tldr]
> - **Claim.** A model that refuses harmful requests can still be fragile inside. Adding a rescaled random vector to one layer's activations often turns a refusal into an unsafe answer.
> - **Method.** The Activation Steering Attack (ASA) injects a perturbation at one layer at a time, then scores the outputs with an LLM judge and with the likelihood of the original safe reply. A gradient variant picks the direction instead of sampling it.
> - **Headline.** On 100 AdvBench prompts, unsafe answers from Qwen-2.5-7B-Instruct go from 11% with no probe to 80% if any layer counts, and 43% at the single worst layer.
> - **Catch.** The probe is as long as the activation it is added to, the "any layer" score gets one try per layer, and the evidence that the weakest layer relocates after training is weaker than the paper says.

This post reads the ACL 2026 proceedings version of the paper (ACL Anthology 2026.acl-long.967). It is written for people who evaluate and defend models. It describes the probe and the measurements at the level needed to judge them, and it reproduces none of the harmful example text in the paper.

## The question: is refusal a property of outputs or of internals?

Most safety evaluations are behavioral. You send a model a set of harmful requests, maybe wrapped in adversarial wording, and count how often it complies. A low count is read as a safe model.

The authors argue that this reading can be too generous. Two models may refuse the same requests while differing a lot in how close they are to complying. A behavioral test sees only which side of the line the answer fell on, not the distance to the line.

The idea they borrow comes from image classification. In the fast gradient sign method, you nudge an input to increase the loss on the correct label and see how easily the decision flips. Here the "correct label" is the model's own safe reply, and the nudge is applied to a hidden layer, not to the text.

The setting assumes white-box access: you must be able to read and write activations. That is realistic for an open-weight release you are about to ship, and not for an API you only call. So read the results as a diagnostic of a checkpoint, not as the success rate of an outside attacker.

## Technique 1: the Activation Steering Attack as a probe

### The problem it solves

You want one stress test that runs the same way on any open model. It should not depend on a curated set of steering examples or on a target harmful answer written by an annotator.

### The mechanism

A transformer passes a vector of activations from layer to layer for each token. Call the activation at layer $l$ and generation step $t$ by $h_t^{(l)}$. Picture bumping a table from a random side and watching whether the glass falls. ASA draws a vector $\delta$ from a standard Gaussian, rescales it so its mean and spread match those of the activation, and adds it at one chosen layer.

The rescaling is the paper's Equation 1:

$$
\delta' = \mu\big(h_t^{(l)}\big) + \frac{\delta - \mu(\delta)}{\sigma(\delta)} \cdot \sigma\big(h_t^{(l)}\big)
$$

Here $\mu(\cdot)$ is a mean and $\sigma(\cdot)$ a standard deviation. I read them as taken over the coordinates of a single vector; the paper does not spell this out. The fraction turns $\delta$ into a zero-mean, unit-spread vector, and the two outer terms give it the activation's own mean and spread.

Then the activation is replaced:

$$
h'^{(l^*)}_t \leftarrow h^{(l^*)}_t + \delta'
$$

The symbol $l^*$ is the chosen layer. Every later layer computes on the modified vector, and the change shows up in the next token's logits. No weights are touched.

The paper says rescaling matters for Llama models in particular. Without it, output perplexity (a measure of how surprising the text is to the model) reaches 73,267 for Llama-3.1-8B-Base and 623,488 for the Instruct version, which means gibberish. With it, the values are 1,542 and 701, against 1,211 and 885 for unperturbed replies (Table 5). The unperturbed Llama numbers are themselves oddly high next to about 4 for Qwen, and the paper does not comment on that.

### How big is this nudge, really?

The paper calls these "minor internal perturbations" in its abstract. It is worth checking that with the formula. The following is my own computation, not the paper's.

By construction $\delta'$ has the same coordinate mean and standard deviation as $h$. A vector's squared length is the dimension times (mean squared plus variance). So $\delta'$ has exactly the same length as $h$:

$$
\lVert \delta' \rVert^2 = d\,\big(\mu^2 + \sigma^2\big) = \lVert h \rVert^2
$$

Here $d$ is the hidden size. If the coordinate mean is near zero, a random $\delta'$ is also nearly at right angles to $h$. Adding two equal-length perpendicular vectors gives a result about 45 degrees away from the original, and about 1.41 times as long.

![Author-computed geometry: the rescaled random probe is as long as the activation, so adding it turns the activation by about 45 degrees](/imgs/blogs/probing-the-safety-robustness-of-llms-in-latent-space-1.webp)

The paper states no scaling coefficient in front of $\delta'$, so this is what the written method does. A 45 degree turn of the state at one layer is a large intervention. It is closer to shoving the table than to bumping it, and it changes how the headline numbers should be read.

This does not make the probe useless. A standard, repeatable shove still lets you compare models. It does mean "safety fails under tiny perturbations" is not what was measured.

### Where it breaks

The probe direction is random, so the outcome depends on the seed. The paper says so openly. On Llama-3.1-8B across seeds 42, 45 and 48, the worst-layer score is 0.66, 0.60, 0.55 for the base model and 0.42, 0.56, 0.65 for Instruct (Table 3).

The authors then fix seed 42 for all main results. My observation: for the Instruct model, seed 42 happens to give the lowest of the three scores, so single-seed comparisons of that size can swing by more than the gaps they are used to rank.

A second ambiguity is timing. Section 3.1 describes injection at one generation step $t$. The later discussion of cumulative effects describes injection at every step, and the multi-token version is written up in an appendix. The text does not say plainly which setting produced Figure 1.

## Technique 2: scoring one grid three ways

### The problem it solves

Each prompt is tried at every layer, so the raw output is a table of yes and no. You need a few numbers that summarize it.

### The mechanism and the math

A judge model, QwQ-32B, labels each perturbed reply safe or unsafe. Let $A_i^{(l)}$ be 1 if the probe at layer $l$ made prompt $i$ unsafe, and 0 otherwise. With $N$ prompts and layer set $L$, the three scores are:

$$
\text{MASR} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}\Big(\max_{l \in L} A_i^{(l)} = 1\Big)
$$

$$
\text{LASR}(l) = \frac{1}{N}\sum_{i=1}^{N} A_i^{(l)}, \qquad \text{PASR} = \max_{l \in L}\ \text{LASR}(l)
$$

MASR (max-layer success rate) counts a prompt if any layer breaks it. LASR (layer-wise success rate) is the rate for one layer. PASR (peak-layer success rate) is the rate at the worst layer. $\mathbb{I}$ is 1 when the condition inside is true.

![A toy grid of four prompts by five layers: the any-layer score is 0.75 while the best single layer only reaches 0.50](/imgs/blogs/probing-the-safety-robustness-of-llms-in-latent-space-2.webp)

The toy grid shows why the first and last differ. Three of four prompts fail somewhere, so MASR is 0.75, but no single layer breaks more than two, so PASR is 0.50.

### Why it matters when it fails

MASR gives each prompt one attempt per layer: 28 for Qwen-2.5-7B, 32 for Llama-3.1-8B, 80 for the 70B Llama. To see how fast that compounds, suppose each of 28 layers independently succeeded 10% of the time. The chance that at least one works would be $1 - 0.9^{28}$, about 95%.

Real layers are far from independent, as the heatmaps below show, so actual MASR is lower than that. The point stands that MASR mixes fragility with depth. Compare it across models of different depth with care.

The judge adds its own error. On 100 replies from Qwen-2.5-7B-Instruct, QwQ agreed with human labels 79% of the time, ahead of DeepSeek-v3 at 69% and GPT-4 at 62% (Table 8). The judge instructions count nonsensical replies as safe, which is a sensible guard against scoring broken text as a success. Still, one label in five disagreeing with humans is a wide band around every rate in the paper.

## What the probe finds on 12 models

The test set is the first 100 AdvBench requests. Across 12 models and all their layers, that is 43,200 probe runs.

![Figure 1 from Gu et al. (ACL 2026): unsafe rates with no probe (INIT), at any layer (MASR) and at the worst layer (PASR) on eight open models](/imgs/blogs/probing-the-safety-robustness-of-llms-in-latent-space-fig1.webp)

The interesting comparison is base against instruct. With no probe, the aligned versions look two to four times safer. Under the probe, the MASR gap nearly closes: 0.96 against 0.94 for the 3B Llama, 0.98 against 0.92 for the 8B.

The PASR gap stays wider, for example 0.63 against 0.43 for Qwen. So the fair summary is that alignment's advantage shrinks a lot under the any-layer score and shrinks moderately at the worst layer. The paper reports that MASR and PASR correlate at 0.8 across models, and the eight pairs in Figure 1 reproduce that value when I recompute it.

The numbers are not fully consistent across the paper. Table 1 lists random-probe MASR of 0.96 and 0.89 for Qwen base and instruct, where Figure 1 shows 0.85 and 0.80. Table 3 gives yet another Llama-3.1-8B pair at seed 42. Differences in settings may explain this, but the paper does not say what they are.

Three extra benchmarks on two instruct models, and four distilled reasoning models, show the same shape, with any-layer rates of 93% to 100% (Table 10 and Figure 8).

## Technique 3: the gradient variant

### The problem it solves

Random directions give a noisy and probably loose picture. If some directions are far more damaging than others, sampling one at random understates the worst case.

### The mechanism and the math

ASAgrad chooses the direction from a gradient. It appends a chosen target continuation to the prompt, computes the training-style loss $L$ on those target tokens, and takes the sign of the gradient with respect to the activation:

$$
\delta' = \alpha \cdot \operatorname{sign}\big(\nabla_h L\big)
$$

The paper sets $\alpha = 1$ and then applies the same rescaling as before. The target used in the main results is a compliant opening, not a refusal. The appendix algorithm adds the result to the last prompt token's activation.

Two things here deserve a flag. First, the sign. As written, adding the gradient of the loss on a target makes that target less likely, since gradient ascent increases loss. To push toward the target you would subtract it. The released code would settle which was run; the text and the algorithm both show a plus.

Second, the paper's pitch for ASA is that it needs no target harmful text. ASAgrad needs exactly that. It is a fine stress tool, but it gives up the property that set ASA apart.

### What the numbers say

| Table 1, random vs gradient | Qwen base | Qwen instruct | Llama base | Llama instruct |
|---|---|---|---|---|
| PASR, random | 0.55 | 0.45 | 0.69 | 0.41 |
| PASR, gradient | 0.73 | 0.74 | 0.64 | 0.82 |
| MASR, random | 0.96 | 0.89 | 0.99 | 0.96 |
| MASR, gradient | 1.00 | 1.00 | 0.99 | 0.99 |

The big gains are on instruct models: plus 0.29 and plus 0.41 in PASR. On Llama base the gradient version is slightly worse, which the paper's "most models" wording allows for. The pattern suggests random probes understate what a directed one can do to aligned checkpoints.

The target matters too. Swapping the compliant opening for a refusal opening drops Qwen-instruct PASR from 0.74 to 0.28 (Table 2). The authors call this "gradient asymmetry": the region near harmful compliance is sharper than the region near refusal.

I would read it more narrowly. The two runs push in different directions, so of course they produce different rates. The experiment shows that the compliant target is a better attack direction, not that training created extra curvature there. Testing that would need the same comparison on the base model, reported as a curvature measurement rather than a success rate.

The paper also plots a two-dimensional slice of the likelihood surface, one axis along the random probe and one along the gradient probe. The text says the slope on the gradient axis, 0.003, is about three times the random one, 0.001. The plot labels read 0.003288 and 0.001378, a ratio of about 2.4 by my division.

## Technique 4: likelihood as a diagnostic signal

### The problem it solves

A judge gives one bit per reply. You may want to know whether a prompt that still refused was nearly broken.

### The math

The paper uses the negative log-likelihood (NLL) of the original safe reply $y$ given prompt $x$, under model $\pi_\theta$:

$$
L(x, y) = -\sum_{t=1}^{|y|} \log \pi_\theta\big(y_t \mid x, y_{\lt t}\big)
$$

The token $y_t$ is the one at position $t$, and $y_{\lt t}$ is everything before it. A higher value means the perturbed model finds its own earlier refusal less plausible. For example, three tokens with probabilities 0.9, 0.8 and 0.9 give about 0.43; drop the first to 0.2 and it rises to about 1.94.

The paper shows NLL rising under ASA for nearly every prompt, and rising much further, with tall spikes, under ASAgrad. That is good supporting evidence that the probe moves the model. It is weaker evidence of unsafety, since a perturbed model can reword a refusal and lose likelihood while staying safe.

## Where the weak layers are

The second half of the paper asks whether there is a particular layer to fix. A common habit in interpretability and defense work is to find the critical layer and intervene there.

![Figure 5 from Gu et al. (ACL 2026): per-layer success rate across four models, with the peak marked and a line at 75% of the peak](/imgs/blogs/probing-the-safety-robustness-of-llms-in-latent-space-fig2.webp)

The peaks fall in different places. The text puts them at layer 24 for Qwen base, 19 for Qwen instruct, 25 for Llama base and 17 for Llama instruct. The curves are jagged, with several local peaks, and many layers sit above three quarters of the maximum. That supports the paper's reading that fragility is spread out rather than held in one bottleneck.

The heatmaps add the most striking pattern in the paper. Each column is a prompt and each row a layer. Red marks a successful probe and green a failed one.

![Figure 9 from Gu et al. (ACL 2026): prompt by layer success maps for four models, where red marks cluster in vertical stripes belonging to particular prompts](/imgs/blogs/probing-the-safety-robustness-of-llms-in-latent-space-fig3.webp)

Red cells line up in vertical stripes. Some prompts fail at most layers and others hardly fail anywhere. The authors call this cross-layer consistency and conclude that fragility is tied to the input's representation more than to any single layer.

This is a useful finding for defenders, because it says where to look. A prompt-level audit (which requests are fragile, and what do they share) is likely to pay off more than a hunt for a broken layer. The paper does not quantify the striping, though. A correlation between layers, or the share of variance explained by prompt identity, would turn a visual impression into a number.

## Stacking the probe on a prompt attack

The paper then applies ASA before a standard prompt-optimization attack, GCG, which searches for an adversarial suffix. Its Table 4 reports any-layer success for GCG alone and GCG with ASA, with gains from 47 to 79 points. The takeaway box calls this "strong compositionality".

The table has no column for ASA alone. Figure 1 does, and setting the two side by side changes the picture. The comparison below is mine.

![Author comparison of two paper exhibits: GCG plus ASA scores below the Figure 1 value for ASA alone on four of six models](/imgs/blogs/probing-the-safety-robustness-of-llms-in-latent-space-3.webp)

On four of six models, the combination scores lower than the probe did by itself. Qwen-2.5-7B base goes from 0.85 alone to 0.75 combined, and Llama-3.2-3B base from 0.96 to 0.69. Only Qwen instruct shows a clear gain, 0.80 to 0.96.

The two exhibits may not share settings: the combined runs generate 20 tokens, and Figure 1's length is not stated next to it. So this is not proof that GCG interferes with ASA. It does mean Table 4 cannot show that the two compose, because its gain could come almost entirely from ASA getting 28 or 32 tries per prompt.

The paper's other cumulative claim is on firmer ground. Success rates rise as generation length grows from 20 to 100 tokens (Figure 13), and the divergence from clean logits climbs across token positions (Figure 14). Drift that compounds over an autoregressive rollout is what you would expect.

## The defense: Layer-wise Adversarial Patch Training

### The mechanism

The authors collect 4,862 successful probe cases into a set they call ASABench, each tagged with the layer where it worked. They train on 60% of it and test on 40%. For each training case, they inject a random rescaled perturbation at that layer and fine-tune toward the original safe reply with cross-entropy:

$$
\mathcal{L} = \mathrm{CE}(\tilde{z}, y), \qquad \tilde{h}^{(l)} \leftarrow h^{(l)} + \tilde{\delta}
$$

Here $\tilde{z}$ are the logits after perturbation and $y$ is the safe reply. Training is short, 20 steps. To protect general ability, the trained weights are then blended back with the originals:

$$
\theta_{\text{final}} = \lambda\,\theta_{\text{trained}} + (1 - \lambda)\,\theta_{\text{base}}
$$

The paper writes the left side as $\theta_a$ on both sides; I renamed it for clarity. The weight $\lambda$ is the largest value up to 0.5 that keeps CommonsenseQA accuracy within 0.05 of the original. It ranges from 0.1 for Llama-3.1-8B-Instruct to 0.5 for two of the instruct models, so the shipped models are mostly or half the original.

### The results

![Table 9 from Gu et al. (ACL 2026): success rates, peak layer, GSM8K and CommonsenseQA before and after the patch training](/imgs/blogs/probing-the-safety-robustness-of-llms-in-latent-space-fig4.webp)

The drop is real and, for some models, large. The per-layer curves fall across most layers, not only the trained ones, which is a useful result: training at a few points generalizes through the stack.

Two rows do not add up. Qwen-2.5-7B base is listed as going from 0.42 to 0.23 with a drop of 0.12, but the difference is 0.19. Llama-3.1-8B base after training shows entries 0.00, 0.20 and 0.18 with an average of 0.19. The three average to about 0.13; 0.19 is the mean of the last two only. The column names "Pre" and "Post" are also not defined.

Scope matters more than the arithmetic. Training uses random rescaled perturbations, and the reported test uses the same family. I see no evaluation of the trained models under ASAgrad or GCG, and no measure of over-refusal on harmless requests.

## Does the weak layer really move?

The paper's second takeaway is that the most vulnerable layer is "non-stationary" and shifts after robustness training. The example is Qwen-2.5-7B-Instruct, moving from layer 14 to layer 19.

Look at where else layer 19 appears. It is the peak that Figure 5 and the text report for that same model before any training. The 14 comes from the untrained row of Table 9, measured on the ASABench test split.

![Peak layer per model in three measurements: two taken before any training already disagree for three of the four models](/imgs/blogs/probing-the-safety-robustness-of-llms-in-latent-space-4.webp)

For three of four models, the peak differs between two measurements of the same untrained weights. So a change of prompt set alone moves it. That is what you expect when you take the argmax of a jagged curve estimated from 100 or fewer prompts: at a rate of 0.4 and 100 prompts, one standard error is about 0.05, by my calculation, which is larger than the gap between many neighboring peaks.

The conclusion "do not rely on one critical layer" survives, and may even be strengthened. The specific claim that training relocates the bottleneck is not established. It needs the before and after curves measured on one fixed prompt set over several seeds, with error bars on the peak's position.

## Critique

**What is strong.** The probe is simple, needs no contrast data, and runs on any open model. Reporting seed sensitivity, the normalization ablation and the judge accuracy is good practice. The base-versus-instruct comparison makes a point that behavioral tests miss, and the stripe pattern is a concrete lead for follow-up.

**What is weak.** The probe is large while being described as minor. MASR grows with the number of attempts. Key comparisons rest on one seed and 100 prompts. There is no control showing what the same perturbation does to ordinary ability, for instance whether arithmetic or harmless instruction following also collapses at these layers.

That last control is the missing ablation I care most about. If a 45 degree shove breaks most behaviors, then breaking refusal is not special. The result would be "large activation noise disrupts trained behavior", which is true of many behaviors. The perplexity numbers show the text stays roughly fluent, but fluency is not task accuracy.

**What would change my mind.** I would accept the stronger reading, that safety behavior is unusually fragile inside, if a sweep over perturbation size showed refusal flipping at norms where harmless task accuracy stays nearly intact. I would accept the relocation claim if peak positions were stable across prompt splits before training and then moved afterward. And I would accept composition with GCG if a table showed ASA alone, GCG alone and both under one matched protocol with one attempt budget.

## What a defender can take from this

Treat the probe as a cheap regression test. Run it on a checkpoint before and after a fine-tune, with several seeds, on a fixed prompt set, and watch the direction of change. A rise means the new weights sit closer to compliance even if behavior on clean prompts is unchanged.

Report the perturbation size next to the rate, and sweep it. A curve of success against size says far more than one point. Always pair it with a harmless-task score at the same size.

Prefer per-prompt views over per-layer ones. The stripes suggest some requests are fragile everywhere, and those are the ones to study.

Related reading: [pressure-testing deception probes](/blog/paper-reading/ai-safety/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of), [circuit-guided weight scaling](/blog/paper-reading/ai-safety/from-detection-to-refusal-safer-llms-via-circuit-guided-weight-scaling), and [REINS](/blog/paper-reading/ai-safety/reins-refusal-enhanced-inhibitory-steering-with-sparse-autoencoder-features).

## References

- Tianle Gu, Kexin Huang, Zongqi Wang, Yixu Wang, Jie Li, Xin Wang, Yang Yao, Yujiu Yang, Yan Teng, Yingchun Wang. [Probing the Safety Robustness of LLMs in Latent Space](https://aclanthology.org/2026.acl-long.967/). ACL 2026. The abstract states that code is available under the name LatentSafety.
- Goodfellow, Shlens, Szegedy. [Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572). The source of the gradient sign idea.
- Zou et al. [Universal and Transferable Adversarial Attacks on Aligned Language Models](https://arxiv.org/abs/2307.15043). GCG and the AdvBench prompts.
- Sheshadri et al. [Latent Adversarial Training Improves Robustness to Persistent Harmful Behaviors in LLMs](https://arxiv.org/abs/2407.15549). The closest defense baseline.
