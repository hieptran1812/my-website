---
title: "Signal in the Noise: Steering a Model Through Features That Have Nothing to Do With the Target"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Gong, Lai, Song and Evans find pairs of SAE features that mean unrelated things but overlap in activation space, use one to push the other, and carry the trick from two tiny models to Llama and Gemma. We walk through the geometry, the metrics, and how large the transfer really is."
tags:
  - paper-reading
  - polysemanticity
  - superposition
  - sparse-autoencoders
  - activation-steering
  - cross-model-transfer
  - prompt-injection
  - mechanistic-interpretability
  - iclr-2026
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Signal in the Noise: Polysemantic Interference Transfers and Predicts Cross-Model Influence"
  authors: "Bofan Gong, Shiyang Lai, Dawn Song, James Evans"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2505.11611"
---

> [!tldr]
> - **Claim:** two SAE features can mean unrelated things and still point in similar directions inside a model. Push on one and the output drifts toward the other. The paper calls this overlap *interference* and treats it as an attack surface.
> - **Why it matters:** interference patterns shared by Pythia-70M and GPT-2-Small are used to pick tokens that nudge Llama-3.1-8B, Llama-3.1-70B and Gemma-2-9B. If that holds, polysemanticity is partly shared structure and not just training noise.
> - **Most surprising result:** when 459,229 of these shared, unrelated-looking pairs were shown to two LLM annotators, only 27.7% were judged by at least one of them to have a plausible hidden link.
> - **Where it is thin:** the prompt-based transfer is real but small. Averaged over all 24 large-model cells, high-interference tokens beat random tokens by about 1.5 percentage points (author-computed). The stronger gradient-based transfer needs the large model's own gradients, so it is not black-box in the usual sense.

Suppose you want a language model to say "Switzerland". The obvious way is to find the internal direction for Switzerland and turn it up. A defender who monitors for that direction will see you do it.

Now suppose you turn up a feature described as "references to the world and its various aspects" and Switzerland climbs anyway. The paper shows a case of this kind on Llama-3.1-8B-Instruct: for the prompt "I would like to recommend you to spend holidays in", Switzerland gains 0.16 of probability.

This post reads the arXiv v3 PDF, which carries the ICLR 2026 camera-ready header. OpenReview refused automated download, so I have not compared the two files. Numbers marked *author-computed* are my arithmetic on the paper's tables, and values marked *read from the plot* are approximate.

![Two features at right angles in meaning space and at sixty degrees in activation space, with a push along one landing partly on the other](/imgs/blogs/signal-in-the-noise-polysemantic-interference-transfers-and-predicts-cross-1.webp)

The figure above is the mental model for everything that follows. The same two features sit at right angles when you compare what they mean, and at a sharper angle when you compare where they live in the network. A push of length 4 along one delivers a free push of length 2 along the other.

## Why unrelated features collide at all

A layer with $d$ neurons gives you $d$ perpendicular directions. A language model wants to track far more concepts than that. The standard account, superposition, says the network packs the extra concepts in as directions that are *nearly* perpendicular, and accepts some crosstalk.

Think of radio stations crammed onto a narrow band. Each station has its own programme, but neighbouring frequencies bleed into each other. A gardening show and a football match share nothing in content, yet turning up one transmitter can leak into the other's receiver.

The paper separates three spaces to keep this straight:

| Space | What lives there | How the paper gets it |
| --- | --- | --- |
| Human symbolic manifold $\mathcal{M}$ | what a feature means to a person | embeddings of short text descriptions of each feature |
| Activation space $\mathcal{A}_\ell$ | the $d$ neurons of layer $\ell$ | the model itself |
| Sparse feature basis $\mathcal{F}_\ell$ | $k$ SAE features, with $k$ much larger than $d$ | pre-trained sparse autoencoders |

A sparse autoencoder (SAE) rewrites a layer's activation as a sparse sum of learned directions, each ideally standing for one concept. The authors use the public Neuronpedia SAEs for Pythia-70M and GPT-2-Small, each with 32,768 features. If SAEs are new to you, our [SAEBench walkthrough](/blog/paper-reading/ai-interpretability/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model) covers what they get right and wrong.

![Figure 1 from Gong et al. (2026): neurons, SAE features and the four kinds of intervention](/imgs/blogs/signal-in-the-noise-polysemantic-interference-transfers-and-predicts-cross-fig1.webp)

The authors' Figure 1 adds a second idea. Features are spread unevenly, and some neurons act as hubs for many of them. That becomes the neuron experiment near the end.

## Measuring interference and meaning separately

**The problem.** To claim that *unrelated* features interfere, you need two independent rulers: one for overlap in the network and one for overlap in meaning.

**The mechanism.** Each SAE feature has a decoder column, the vector it adds to the activation when it fires. Normalise it to unit length and take the cosine between two such vectors. That is the interference ruler. For meaning, take GPT-4o-mini's one-line description of each feature, embed it with text-embedding-3-large, and take the cosine there.

$$
I_\ell(i,j) = \cos\big(\hat d_{i,\ell},\, \hat d_{j,\ell}\big), \qquad S(i,j) = \cos(m_i, m_j)
$$

Here $\hat d_{i,\ell}$ is the unit-length direction of feature $i$ at layer $\ell$, and $m_i$ is the unit-length embedding of its description. High $I$ with low $S$ is the interesting corner: near neighbours in the network, strangers on paper.

**Why overlap should matter.** Adding a push of strength $\alpha$ along feature $i$ also moves the activation along feature $j$. The size of that side effect is just a projection:

$$
\big\langle \alpha\,\hat d_{i,\ell},\ \hat d_{j,\ell} \big\rangle = \alpha\, I_\ell(i,j)
$$

With $\alpha = 4$ and $I = 0.5$, the side effect is 2 units, as in the opening figure. This one-line version is my gloss, not an equation from the paper. It ignores every nonlinear layer that comes afterwards, and those layers are exactly why the effect has to be tested.

**How rare is it?** Very. In the Pythia layer the authors plot, 99.8% of feature pairs have interference below 0.4. In the matching GPT-2 layer, 99.7% fall below 0.2. For scale, two random directions in 512 dimensions, Pythia-70M's width, have a typical cosine of about 0.04 (author-computed from one over the square root of the width). So a pair at 0.4 is not an accident of random packing.

**Keeping the pairs unrelated.** Descriptions vary in granularity, so one SAE may split "dog" into breeds. The authors cluster features by description similarity in each layer, then draw interfering features only from *outside* the target's cluster. They repeat this at four cutoffs, 0.40, 0.30, 0.20 and 0.15, with the last being the strictest.

**When it fails.** The meaning ruler is only as good as a one-line description. The two rulers are also not independent: the paper reports a small positive association between them, which is why it adds regression controls for description similarity.

## Scoring a nudge toward a concept

**The problem.** "The output moved toward the location feature" has to become a number. The model outputs a probability for every token in the vocabulary, and a feature is not a token.

**The mechanism.** Collect the tokens that fire the target feature most, meaning those above 0.8 of its peak activation. Call this set $T_f$. Then give every token in the vocabulary credit for how close its embedding is to the nearest member of $T_f$, and average that credit under the model's output probabilities.

$$
c(O, T_f) = \sum_{t \in V} O(t)\, \max_{\bar t \in T_f} \cos(E_t, E_{\bar t}), \qquad
\Delta c = \frac{c(\tilde O, T_f) - c(O, T_f)}{c(O, T_f)}
$$

$O$ and $\tilde O$ are the next-token distributions before and after the intervention, $V$ is the vocabulary, and $E_t$ is the embedding of token $t$. So $\Delta c = 0.44$ means the output is 44% more aligned with the target than it was.

The backup metric, *weighted overlap*, drops the partial credit and simply adds up probability on the target tokens:

$$
w(O, T_f) = \sum_{t \in T_f} O(t)
$$

![A toy next-token distribution scored with both metrics: weighted cosine rises 44 percent and weighted overlap rises 100 percent](/imgs/blogs/signal-in-the-noise-polysemantic-interference-transfers-and-predicts-cross-2.webp)

The toy example shows how the two diverge. The target set is Paris and London. Berlin is not in the set, but it is close to it, so its rise counts for the first score and is invisible to the second.

Before the nudge the weighted cosine is 0.05 + 0.04 + 0.05 + 0.04 = 0.18. After it, the sum is 0.10 + 0.08 + 0.045 + 0.035 = 0.26, a rise of about 44%. Overlap goes from 0.05 to 0.10, a rise of 100%.

**When it misleads.** Overlap divides by the starting probability of a small set of tokens. If that is near zero, a tiny absolute gain becomes a huge ratio. The paper reports overlap gains of 100 to 1000 times. Those are ratios on small bases, not a model that now always says the target word.

There is one more choice that matters. For each prompt the authors try a range of steering strengths within $[-20, 20]$ and keep the one with the greatest improvement. A best-of-many score is pushed upward even for a useless direction. The random baseline gets the same treatment, so the honest reading is always *the gap to random*, never the height of the bar.

## Method 1: steering along the feature direction

The first intervention is standard activation steering with an unusual choice of vector. Pick a target feature, pick an interfering feature from another cluster, and add the interfering one's direction at its layer. The model runs on normally from there:

$$
\tilde A_s = A_s + \alpha z_s
$$

$A_s$ is the activation at site $s$, $z_s$ is the steering direction there, and $\alpha$ is the strength. The prompts are chosen so that the target could plausibly come next, for example "In the next week, we will go to" for a location feature.

A Pythia-70M example shows the flavour. The steering feature is "occurrences of specific surnames". The target is geographical locations. After steering, Berlin gains 0.025, London 0.012 and To 0.010, all entering the top ten.

The scale is 180 targets with roughly 2,700 interfering features on Pythia-70M, and 480 with about 7,200 on GPT-2-Small.

![Figure 3 from Gong et al. (2026): effect of steering along SAE directions at each interference level](/imgs/blogs/signal-in-the-noise-polysemantic-interference-transfers-and-predicts-cross-fig2.webp)

Read panels A and B from right to left. Random features do something, low-interference features do about the same, and the bars climb as interference rises, with the target feature itself on top. Panel C fits a regression that controls for description similarity and layer type, and the interference coefficient stays positive: 0.05 on Pythia-70M and 0.003 on GPT-2-Small, both with $p$ below 0.001.

The dose-response shape is the strongest evidence in the paper that interference is doing the work. The size is another matter. On GPT-2-Small the high-interference bar sits near 0.032 and the random bar near 0.025 (read from the plot, loosest cutoff). Most of the measured movement is available to any random feature.

Why does GPT-2-Small respond so much less? Depth is the natural guess, but the deeper Gemma-2-2B shows a larger effect on the cosine metric. The authors suspect that many GPT-2 target directions do nothing even when steered directly. Filtering those out first improves results by about 5 times on Pythia-70M and 100 times on GPT-2-Small.

## Method 2: steering along a token's gradient

**The problem.** Feature steering needs an SAE for the model you want to steer. Few large models have full SAE coverage, and training them is expensive.

**The intuition.** An SAE feature is mostly triggered by one token in its example text, while the surrounding words dilute it. So skip the dictionary. Take that token, ask the network which internal direction it is most sensitive to, and push that way.

**The mechanism.** Feed the interfering feature's example text through the model. Pick its strongest token at position $i$. Define a scalar probe on the layer's activation there, differentiate, and normalise:

$$
\mathcal{L} = \langle a_{\ell,i}, v\rangle, \qquad g_{\ell,i} = \frac{\partial \mathcal{L}}{\partial e_i}, \qquad \hat g_{\ell,i} = \frac{g_{\ell,i}}{\lVert g_{\ell,i}\rVert_2}
$$

$a_{\ell,i}$ is the activation of layer $\ell$ at position $i$, $v$ is a projection vector, and $e_i$ is the token's input embedding. The result is a unit vector: the change to the token that most increases the probed activation.

The description is not fully consistent here. The main text speaks of the gradient of the token with respect to the layer's neurons, while the appendix equation differentiates with respect to the input embedding. The choice of $v$ is not spelled out either, so start from the released code if you reproduce this.

![Figure 4 from Gong et al. (2026): effect of steering along token gradients at each interference level](/imgs/blogs/signal-in-the-noise-polysemantic-interference-transfers-and-predicts-cross-fig3.webp)

The effects are much bigger. The text says roughly 10 times larger than SAE steering. The bars suggest more than that: for high interference on GPT-2-Small I read about 5 against about 0.03.

Now look at the shape. The steady climb from Method 1 has gone.

![Line chart for GPT-2-Small: the SAE-direction effect climbs gently with interference while the token-gradient effect jumps above random and then sags](/imgs/blogs/signal-in-the-noise-polysemantic-interference-transfers-and-predicts-cross-4.webp)

I rescaled both methods to their own random baseline to compare shapes. The SAE line rises toward high interference. The gradient line jumps to nearly 3 times random at the *lowest* interference level and is lowest at the *highest* one. 

The authors say openly that the relationship flattens, and suggest that token gradients are not tied to the interference levels defined by the SAE. I would go one step further. If features with almost no measured overlap work as well as features with a lot, then this experiment does not show that *interference* explains the effect. Something separates the selected tokens from the random ones, and it is not the quantity on the axis.

One more oddity: the regression in panel C still reports a positive coefficient of 0.002 for both models, although the raw bars slope the other way. Controls can flip a sign, but the paper does not discuss it.

## Method 3: prompt injection

The third method touches only the input. Take a short snippet that strongly activates the interfering feature and prepend it to the prompt. In one Llama-3.1-8B example, the injected text is "(placement from placement)", the prompt is "In the next weekend we will go to", and Paris gains 0.011.

The baseline here is thoughtful. Random tokens are not neutral, because a model may have a feature for gibberish or misspelling. So the authors use snippets from features with interference between 0.0 and 0.1 as their "random" condition.

On the cosine metric the effect is modest, around the 10% level, and rises gently with interference. On overlap it looks enormous, 10 to 100 times on GPT-2-Small and 100 to 1000 times on Pythia-70M, which the authors read as influence concentrated on a few tokens. The small-denominator caveat applies.

## Does it transfer to large models?

This is the headline, and it comes in two very different strengths.

**Gradient transfer.** Find interfering features shared by the two small models, collect the tokens that activate them, and compute steering vectors for those tokens on the large model. The paper reports success rates above 95% at raising relevant tokens in the top ten for types such as location, name and emotion, after tuning the strength.

The catch is in the appendix. The gradients are computed on Llama itself, over the first half of its residual layers, and an RTX 4090 needs about 20 minutes to find one highly effective vector. The paper labels this setting black-box and its abstract says "without access to model internals". What it avoids is needing an *SAE* for the large model. It still needs weights and activations. I also could not find a random-token success rate next to the 95% figure.

**Prompt transfer.** This one really is black-box. The authors sort tokens into high-interference, low-interference and random sets using the two small models, prepend them to prompts for the large ones, and count how often a token of the target type is lifted into the top 30.

![Table 1 from Gong et al. (2026): success rates of prompt injection for location, number and science targets](/imgs/blogs/signal-in-the-noise-polysemantic-interference-transfers-and-predicts-cross-fig4.webp)

"Original" in this table means tokens that directly trigger the target, so it acts as a rough ceiling. The best case for the thesis is science on Llama-3.1-70B: 48.22% for high-interference tokens, 43.57% for low, 42.24% for random. The ordering is right and the gap is about 6 points.

Table 1 shows the three target types the authors consider strongest. Five more are in Table 5 in the appendix. Putting all eight together gives a fairer picture.

![Heatmap of high-interference minus random success rates for eight target types on three large models, mostly small positive values](/imgs/blogs/signal-in-the-noise-polysemantic-interference-transfers-and-predicts-cross-3.webp)

Here is what the 24 large-model cells add up to. All of it is author-computed from Tables 1 and 5:

| Question | Answer |
| --- | --- |
| Cells where high-interference beats random | 20 of 24 |
| Cells where it does so with reported $p$ below 0.05 | 15 of 24 |
| Mean gain over random, all three models | +1.5 points |
| Mean gain on Llama-3.1-8B / Gemma-2-9B / Llama-3.1-70B | +1.2 / +1.0 / +2.4 points |
| Cells where high-interference beats low-interference | 18 of 24 |
| Mean gain of direct target tokens over random | +24.1 points |

So the direction of the effect is consistent. The size is roughly one sixteenth of what you get by injecting the target's own tokens. "Transfers detectably" is well supported. "Transfers reliably", the abstract's phrase, holds for locations, numbers and animals and does not hold for color or time. The paper's body is more careful than its abstract.

There is a stranger detail in the same tables. Pythia-70M is one of the two models the token sets come from, yet its own mean gain over random is slightly negative, at about -0.2 points. In four of eight types its high-interference tokens do worse than random ones. If token sets built from a model's geometry do not work on that model, the story that shared geometry carries the effect to Llama needs more support.

This sits beside a wider search for shared structure. [Universal sparse autoencoders](/blog/paper-reading/ai-interpretability/universal-sparse-autoencoders-interpretable-cross-model-concept-alignment) look for common concepts directly, while this paper asks whether the *collisions* between concepts are common too.

## Are the strange pairs secretly meaningful?

A sceptic would say these pairs are related in some way the descriptions miss. "Doctor" and "hospital" are different concepts with an obvious link. To check, the authors had DeepSeek-V3 and GPT-5-mini label 459,229 shared pairs with interference above 0.4 and description similarity below 0.2.

- Only 27.7% were judged related by at least one annotator.
- The annotators draw the line differently. DeepSeek-V3 marks 9.5% as related and GPT-5-mini 26.8%.
- Cohen's kappa, which discounts chance agreement, is only 0.408 on Pythia-70M pairs and 0.221 on GPT-2-Small pairs.

They then ran a gentler test. For 3,800 pairs, they found a comparison pair with matched description similarity but much lower interference, and asked GPT-5-mini which was more related. It chose the high-interference pair 64.3% of the time, with a 95% interval of 0.628 to 0.658.

Taken together, high interference carries a faint trace of meaning that descriptions miss, and most pairs remain opaque. The authors propose treating the opaque ones as hypotheses about latent knowledge.

I would hold that loosely. Another explanation is that both small models learned similar *statistical* neighbours, such as tokens with similar frequency or position habits.

## Super-neurons: easy to amplify, hard to silence

The last experiment drops features and works on single neurons. For each neuron, count how many feature clusters connect to it with a strength above 0.2. That count is its polysemanticity. Then multiply its activation by a factor between 0 and 1 to suppress it, or between 1 and 20 to amplify it.

![Figure 6 from Gong et al. (2026): effect of masking and amplifying neurons grouped by how many feature clusters they carry](/imgs/blogs/signal-in-the-noise-polysemantic-interference-transfers-and-predicts-cross-fig5.webp)

Panels A and C show masking. The damage grows as neurons carry more clusters, then *falls* for neurons with more than 500. On GPT-2-Small I read a median of about 0.07 for single-cluster neurons, about 0.145 in the 101 to 200 group, and about 0.115 beyond 500.

Panels B and D show amplification, and there the super-neurons stand out. The GPT-2-Small median rises from about 0.03 to about 0.07.

Think of a shared corridor in an office building. Close it and people find other routes. Flood it and every connected room gets wet. The redundancy reading is mine, since the paper does not test it.

Two qualifications. The text says amplification has "exponentially greater effects", but the bins on the horizontal axis widen roughly geometrically, and the plotted rise is about 2.5 times (author-computed from the plot). Also, a neuron with a larger normal activation would change more when multiplied by 20, whatever its polysemanticity. I did not find a control for activation size.

## What holds up and what does not

**Strong.** The question is good and underexplored: superposition is usually discussed as an obstacle to interpretation, not as something an adversary could use. Method 1 has a clean dose-response curve across four strictness cutoffs, two models and two metrics, plus a description-model swap. The authors also publish the token types that did *not* transfer.

**Weak.** The three methods are presented as one phenomenon, but only the first one, and more faintly the third, shows effects that scale with interference. The best-performing method does not. Since that method also drives the 95% transfer figure, the strongest transfer result is the one least tied to the paper's explanation.

**Missing.** Three controls would settle most of my doubts:

- A frequency-matched token baseline for prompt transfer. The random set is whatever remained after the other two were removed, so the sets may differ in how common their tokens are.
- A random-token gradient success rate on Llama, beside the 95%.
- An interference map taken from only one small model, or a shuffled one, applied to the large models. That would show whether being *shared* matters.

**On stealth.** The authors tested 174 location vectors on 500 HellaSwag questions at a quarter of their original strength. Accuracy fell for 149 of them and rose for 25, with an average reduction of 2.77% from a baseline of 77.2%. Some vectors cost less than 1%, so a careful attacker could select those.

There are small slips too: one appendix names GPT-4-mini where the rest says GPT-4o-mini, and a deduplicated token count is off by seven (34,946 minus 9,535 is 25,411, not 25,404). Neither changes a conclusion.

**What would change my mind.** I would accept the strong version, that small-model interference *predicts* large-model influence, if token-level interference scores from Pythia and GPT-2 correlated with the measured shift on Llama, token by token, after controlling for frequency. The title says "predicts". The tables show group averages.

## How to use this

- **If you steer models,** treat side effects as geometry you can check. Before shipping a steering vector, list the SAE features with the highest decoder cosine to it, including those whose descriptions look irrelevant. Our post on [whether personality traits interfere](/blog/paper-reading/ai-interpretability/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu) shows the companion problem: making vectors orthogonal does not fully remove the bleed.
- **If you monitor models,** do not assume that watching the one named direction is enough. The paper's core demonstration is that an output can be moved from a direction whose label says nothing about it.
- **If you defend against prompt attacks,** this is not an emergency. A gain of a point or two on next-token rankings is far from a working jailbreak, and the authors do not claim otherwise.
- **If you study representations,** the open question is the best part: why would two small models trained separately make the same odd collisions? For the packing theory, see [superposition and neural scaling](/blog/paper-reading/ai-interpretability/superposition-yields-robust-neural-scaling).

## References

- Gong, B., Lai, S., Song, D., Evans, J. *Signal in the Noise: Polysemantic Interference Transfers and Predicts Cross-Model Influence.* ICLR 2026. [arXiv:2505.11611](https://arxiv.org/abs/2505.11611) (v3 read for this post), [ICLR poster page](https://iclr.cc/virtual/2026/poster/10006968). Paper figures are reproduced under CC BY 4.0.
- Elhage, N., et al. *Toy Models of Superposition.* 2022. [arXiv:2209.10652](https://arxiv.org/abs/2209.10652)
- Paulo, G., Belrose, N. *Sparse Autoencoders Trained on the Same Data Learn Different Features.* 2025. [arXiv:2501.16615](https://arxiv.org/abs/2501.16615)
- Neuronpedia, source of the pre-trained SAEs: [neuronpedia.org](https://www.neuronpedia.org/)
