---
title: "Farther the Shift, Sparser the Representation: What the Last Hidden State Does on Hard Inputs"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "A close reading of Jin et al. (NeurIPS 2026): the claim that harder, more out-of-distribution inputs make an LLM's final hidden state sparser, how the metrics work, and which parts of the evidence hold up."
tags: ["paper-reading", "neurips-2026", "interpretability", "sparsity", "out-of-distribution", "representation-analysis", "in-context-learning", "learning-dynamics"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Farther the Shift, Sparser the Representation: Analyzing OOD Mechanisms in LLMs"
  authors: "Mingyu Jin, Yutong Yin, Jingcheng Niu, Qingcheng Zeng et al."
  venue: "NeurIPS 2026 (read here as arXiv:2603.03415v2)"
  url: "https://arxiv.org/abs/2603.03415"
---

> [!tldr]
> - **Claim.** When an input gets harder or further from what a language model saw in training, the model's final-layer hidden state for the last token becomes sparser: activation energy piles into fewer coordinates.
> - **Evidence.** Four difficulty knobs (math level, extra multiple-choice options, conflicting context, longer context), a toy transformer trained from scratch, and a few-shot method called SG-ICL that picks demonstrations by sparsity.
> - **Most interesting result.** In the toy model, the sparsity proxy traces a U over training: it drops in the first few hundred steps and then climbs.
> - **Where it fails.** The effects are often tiny, some plots are not monotone although the text says they are, the headline ℓ1 metric measures size more than sparsity, and the theory assumes weight decay that the experiments say they did not use.

I read the arXiv version (v2, 19 March 2026). The paper is listed as a [NeurIPS 2026 poster](https://neurips.cc/virtual/2026/poster/151167), and the camera-ready may differ from what I describe here. Anything marked *author-computed* is arithmetic I did myself on the paper's numbers.

## The question behind the paper

A language model that solves easy arithmetic often stumbles on competition problems. We can measure that from outside by checking accuracy. The paper asks whether something *inside* the model changes in a consistent way as the input drifts from familiar territory.

The object they watch is the **last hidden state**: the vector the final transformer layer produces at the last input token. It is what the output head reads to pick the next token, so it is a natural place to look.

The model computes each layer by adding updates to a running vector (the residual stream):

$$h_t^{(\ell+1)} = h_t^{\text{mid}} + \text{MLP}^{(\ell)}\big(h_t^{\text{mid}}\big), \qquad h_t^{\text{mid}} = h_t^{(\ell)} + \text{Attn}^{(\ell)}\big(h_t^{(\ell)}\big)$$

Here $h_t^{(\ell)} \in \mathbb{R}^d$ is the hidden vector of token $t$ at layer $\ell$, $d$ is the hidden width, $\text{Attn}^{(\ell)}$ is self-attention and $\text{MLP}^{(\ell)}$ is the feed-forward block. The paper studies $h_T^{(L)}$, the vector for the last token $T$ after the last layer $L$.

"Out of distribution" is hard to define for a model trained on much of the web, so the authors do not try. They use four controlled knobs that they argue push inputs away from normal training patterns:

| Knob | What gets harder | Data |
| --- | --- | --- |
| Reasoning level | Level 1 to level 5 math | MATH-500 |
| Answer choices | 10 options become 15 or 20 | MMLU-Robust (built on MMLU-Pro) |
| Knowledge conflict | The context contradicts a fact | A conflict dataset from Wang et al. |
| Context length | 8K to 64K tokens of background | LongReason |

## Measuring "sparse" without any zeros

Neural activations are floating-point numbers, so almost none of them is exactly zero. Sparsity here means *peakedness*: a few coordinates are large and the rest are small. The paper uses several measures, and they do not all measure the same thing.

**The intuition.** Think of a budget split across eight departments. You can ask how much money there is in total, or how unevenly it is divided. Those are different questions. A budget cut that hits everyone equally changes the first and leaves the second alone.

**The first metric** is the normalized ℓ1 magnitude, the average absolute value across coordinates:

$$S_{L1} = \frac{1}{d}\sum_{i=1}^{d} |h_i|$$

where $h_i$ is coordinate $i$ of $h_T^{(L)}$. The paper reads a lower $S_{L1}$ as higher sparsity.

**The second** is Top-k energy, the share of squared activation held by the largest k percent of coordinates:

$$S_{\text{Top-}k} = \frac{\sum_{i \in \text{Top-}k\%} h_i^2}{\sum_{i=1}^{d} h_i^2}$$

Higher means more concentrated. The appendix adds Hoyer sparsity, built from the ratio of the ℓ1 and ℓ2 norms:

$$\text{Hoyer}(h) = \frac{\sqrt{d} - \lVert h \rVert_1 / \lVert h \rVert_2}{\sqrt{d} - 1}$$

It is zero when all coordinates have equal size and one when a single coordinate is non-zero. The last measure is effective rank: treat $p_i = h_i^2 / \sum_j h_j^2$ as a probability distribution, take the exponential of its entropy, and divide by $d$. Smaller values mean the energy sits in fewer places.

**A worked example** (mine, not from the paper). Take $h = (3, 1, 0.5, 0.5)$ with $d = 4$.

| Metric | Arithmetic | Value |
| --- | --- | --- |
| Mean absolute value | five divided by four | ${1.25}$ |
| Top-25% energy | nine out of ${10.5}$ | ${0.857}$ |
| Hoyer | ℓ2 norm is about ${3.24}$, so the ratio is ${1.543}$ | ${0.457}$ |
| Effective rank | entropy about ${0.534}$ nats | ${0.43}$ |

Now halve every coordinate. The mean absolute value drops to ${0.625}$, while Top-25% energy, Hoyer and effective rank do not move at all.

![Three eight-dimensional vectors showing that halving every value lowers the sum without concentrating anything, while concentrating can leave the sum unchanged](/imgs/blogs/farther-the-shift-sparser-the-representation-analyzing-ood-mechanisms-in-llms-1.webp)

This matters for everything that follows. **The ℓ1 metric is a size measure, not a sparsity measure.** It falls when a vector shrinks, whether or not it concentrates. The three other metrics are unaffected by overall scale, so they are the ones that actually test the title.

There is also a bookkeeping wrinkle. The equation divides by $d$, but the reported ℓ1 numbers look like raw sums. In the toy models described later, the width is 64 times the number of heads, so the 8-head model has $d = 512$, and its reported value is about ${413}$. Dividing gives about ${0.81}$ per coordinate, and the 16-head and 32-head rows give ${0.80}$ and ${0.79}$ (*author-computed*). So the tables report the sum, not the mean in the definition. This does not change any within-model comparison, but it does mean ℓ1 values cannot be compared across models of different width.

## Knob one: harder math

MATH-500 labels each problem with a level from 1 to 5. The authors run Qwen2.5-7B, Llama3.2-3B and Llama3.1-8B, and average the metrics by level. Their reported pattern is that ℓ1 falls and Top-10% energy rises with level.

![Figure 2 from Jin et al.: ℓ1 norm and Top-10% energy by MATH-500 difficulty level for three models, and accuracy against both metrics for Qwen2.5-7B](/imgs/blogs/farther-the-shift-sparser-the-representation-analyzing-ood-mechanisms-in-llms-fig1.webp)

The text says all models show a "consistent monotonic trend". The plotted bars are less tidy than that. For both Llama models, the ℓ1 bars rise slightly over levels 1 to 3 before dropping at levels 4 and 5. Llama3.1-8B's Top-10% energy also dips before it climbs.

The overall direction, comparing level 1 with level 5, does agree with the claim. I would describe it as "the hardest two levels look different", not as a smooth gradient.

The right half of the figure adds accuracy for Qwen2.5-7B. Accuracy falls from above ${0.9}$ at level 1 to roughly ${0.5}$ at level 5, and the paper reports Pearson correlations of $r = 0.897$ with ℓ1 and $r = -0.915$ with Top-10% energy. Two cautions apply:

- **Five points.** Each correlation is over five level averages, not over 500 problems. Difficulty drives both variables, so this cannot separate "sparsity tracks failure" from "both track level".
- **Numbers that do not match.** For the same model on the same dataset, the left panel plots Qwen2.5-7B ℓ1 around 10,250 to 10,350 and Top-10% energy around ${0.67}$ to ${0.69}$. The right panel plots ℓ1 around 9,600 to 9,720 and Top-10% energy around ${0.775}$ to ${0.79}$. The paper does not explain the gap.

The text calls this a "causal chain". Nothing here intervenes on sparsity, so the evidence is correlational.

## Knob two: more wrong answers

This is the cleanest design in the paper. Take MMLU-Pro, which has 10 options per question across 14 disciplines. Add 5 or 10 plausible distractors, giving 15 or 20 options, and keep the question text fixed. The authors call the three-tier set MMLU-Robust.

The authors report that all five metrics move in the sparser direction, monotonically, across virtually all disciplines, for Qwen2.5-3B and for additional models in the appendix.

The control is good because the content of the question does not change. The catch is that the prompt does. Twenty options make a longer prompt with more tokens near the final position, so the last hidden state could shift because of length or format rather than difficulty. A useful control would add five *obviously wrong* options, or pad the prompt with neutral text of the same length. The paper does neither.

## Knob three: context that fights memory

For knowledge conflict, each question is paired with a truthful context or a counterfactual one. One example in the appendix swaps "variable" for "Random variable" in a definition. Another replaces "two expressions" with "9 expressions". The model then has to choose between what it remembers and what it is told.

![Figure 4 from Jin et al.: five sparsity metrics for conflict and non-conflict samples in Qwen2.5-3B](/imgs/blogs/farther-the-shift-sparser-the-representation-analyzing-ood-mechanisms-in-llms-fig2.webp)

Conflict samples come out sparser on every metric, and the shifts in the scale-free measures are visible in the box plots. The ℓ1 change is $-101.44$ on a base of roughly 4,950, about two percent (*author-computed*).

This figure has internal problems worth knowing about before quoting it:

- **Panels (b) and (c) appear swapped.** The box plot titled Hoyer sits near ${0.39}$ to ${0.43}$ and the one titled Top-5% energy sits near ${0.62}$ to ${0.68}$. The summary bar chart in panel (f) shows the opposite assignment.
- **Deltas disagree.** The text gives Top-5% and Top-10% changes of $+0.0114$ and $+0.0102$. The figure annotations say $+0.06$ and $+0.05$.
- **p-values disagree.** The text says all paired t-test p-values are below $2.0 \times 10^{-29}$. The annotations in the figure are around $10^{-19}$ to $10^{-21}$.

None of this flips the direction of the effect, but it means the exact magnitudes should not be quoted from either place without checking the released code.

### A stronger shift in the appendix

The appendix runs a smaller model, Qwen2.5-1.5B, on four context types: related, irrelevant, random-word and counterfactual. A question about the colour of a mango gets, for instance, the context "On the inside, bananas are white", or the single word "Promotion".

| Context | ℓ1 | Top-5% energy | Top-10% energy | Effective rank |
| --- | --- | --- | --- | --- |
| Related | 5066.96 | 0.5723 | 0.6715 | 0.6715 |
| Irrelevant | 5072.15 | 0.5816 | 0.6772 | 0.6764 |
| Random | 3689.13 | 0.7600 | 0.8203 | 0.5987 |
| Counterfactual | 4938.74 | 0.5978 | 0.6937 | 0.6680 |

The random row is dramatic: ℓ1 falls by about 27 percent relative to the related row (*author-computed*). Counterfactual contexts move far less, a few percent at most. Note also that the effective-rank entry for the related row is identical to its Top-10% entry, which looks like a copying slip.

The random-word prompt is a single token followed by a question, which differs from the other three in length and shape as well as meaning. It is evidence that very odd inputs look different, not clean evidence that "distance from training" alone does it.

## Knob four: longer context

LongReason keeps the core question and pads the background to 8K, 16K, 32K or 64K tokens. The authors plot each metric at every layer.

![Figure 5 from Jin et al.: sparsity metrics at every layer of Qwen2.5-1.5B for context lengths from 8K to 64K](/imgs/blogs/farther-the-shift-sparser-the-representation-analyzing-ood-mechanisms-in-llms-fig3.webp)

The most useful observation is *where* the curves separate. Through the middle of the network the four lengths lie almost on top of each other. They split mainly in the last few layers, and the paper concludes that the effect is a "terminal behavior". The appendix repeats the pattern with Llama-3.2-1B.

The late split is not uniform in direction, though. Reading the Hoyer panel, the 64K curve is clearly the *lowest* at the second-to-last layer, meaning least sparse, and only comes out highest at the final layer. The claim "longer context, sparser state" holds at the very end and reverses one layer earlier.

The separation is also small next to the layer-to-layer swings, and the main text says at one point that sparsity *decreases* with length, which contradicts the figure caption. I read that as a wording error.

A late-layer effect is plausible, because the final layers feed the output head and may turn evidence into a decision. But the last layer is often an unusual place to measure representation quality. [Layer by layer analysis](/blog/paper-reading/ai-interpretability/layer-by-layer-uncovering-hidden-representations-in-language-models) argues that mid-depth embeddings often beat final-layer ones. A measure that only appears in the final layer may partly reflect what that layer does to prepare logits.

## Growing the effect from scratch

To ask where the pattern comes from, the authors train small Llama-style transformers on synthetic data, so they control what is familiar.

**The data.** They build a knowledge graph of symbolic entities and relations with logic rules such as

$$r_3(x, z) \Leftarrow r_1(x, y) \wedge r_2(y, z)$$

which says that if $x$ relates to $y$ by $r_1$ and $y$ relates to $z$ by $r_2$, then $x$ relates to $z$ by $r_3$. Each fact is serialized as a short string and the model learns to predict the tail entity. Test sets are split into memorized facts, in-distribution compositions and harder out-of-distribution ones.

One detail from the appendix is easy to miss. The *hard* split is made of facts supported by short rules (one or two steps), not long ones. Short rules match many candidate answers, so the model faces more ambiguity. Difficulty here means competition among answers, not reasoning depth.

**The models.** "Trans-L-H" means L layers and H attention heads. The width is $64H$, the tokenizer is character-level, and training uses the HuggingFace Trainer with learning rate $10^{-4}$, a cosine schedule and, in the appendix's words, no weight decay.

The paper reports that the clean "harder is sparser" ordering shows up only in the largest model, Trans-32-32 (1.34B parameters). Smaller models give mixed directions, which the authors attribute to underfitting. Here are the Trans-32-32 rows:

| Steps | Accuracy mem / ID / OOD (%) | ℓ1 mem / ID / OOD | Top-10% energy mem / ID / OOD (%) |
| --- | --- | --- | --- |
| 1500 | 78 / 57 / 37 | 1608.10 / 1604.80 / 1601.68 | 46.44 / 46.72 / 47.04 |
| 2000 | 83 / 63 / 34 | 1611.36 / 1608.21 / 1605.29 | 46.11 / 46.39 / 46.70 |
| 2500 | 81 / 63 / 38 | 1616.11 / 1613.95 / 1610.50 | 45.67 / 45.86 / 46.22 |

The ordering is consistent in all nine comparisons. It is also very small. From memorized to out-of-distribution, ℓ1 changes by about 0.35 percent at 2500 steps, while accuracy falls from 81 to 38 percent. Top-10% energy moves by about ${0.55}$ points at that step (*author-computed*).

![Dot plot of Trans-32-32 Top-10% energy showing that training step moves the value more than difficulty level does](/imgs/blogs/farther-the-shift-sparser-the-representation-analyzing-ood-mechanisms-in-llms-2.webp)

No error bars or seed repeats are reported, so we cannot tell how much of a ${0.6}$ point gap is noise.

## The U-shaped curve

The toy model also gives the paper's most interesting observation. Track ℓ1 over training and it traces a U.

![Figure 6 from Jin et al.: ℓ1 norm across training, falling to a minimum near 500 steps and then rising](/imgs/blogs/farther-the-shift-sparser-the-representation-analyzing-ood-mechanisms-in-llms-fig4.webp)

The authors name two phases. **Feature selection** (up to about step 500) is a sharp drop to a minimum of 1586.64: the model prunes noise and finds a core set of features. **Feature consolidation** is the slow rise to 1618.52 by step 3000: the model spreads information more evenly and becomes more robust.

From this they draw the main interpretation. Dense activation is something a model earns on patterns it has mastered. Unfamiliar inputs fail to engage that dense machinery and fall back to a sparser state.

The curve itself undercuts part of that story. At step 0 the ℓ1 value is about 1,637, and at step 4,000 it is about 1,631 (both read from the plot). A randomly initialized network, which has mastered nothing, is at least as "dense" as a fully trained one. Density therefore cannot be a simple readout of familiarity. It may reflect familiarity *after* the early contraction, but the paper does not test that.

## The theory, and what it assumes

The paper includes a long proof that such a U can happen in a simplified model. It is a *certificate* under stated conditions, not a derivation of what the toy transformer does.

**Setup.** A linear readout $W$ maps each hidden vector $h_i(t)$ (example $i$ at training time $t$) to logits, trained with cross-entropy and weight decay. The hidden vectors are assumed to move under a kernel $K$, which says how much the gradient of example $k$ drags the representation of example $i$:

$$\dot h_i(t) = -\frac{1}{n}\sum_{k=1}^{n} K_{ik}(t)\, g_k(t) - \lambda_h h_i(t) + r_i(t)$$

Here $g_k$ is the loss gradient with respect to $h_k$, $\lambda_h \ge 0$ is the feature-level weight decay coefficient, $r_i$ is a bounded leftover term and $n$ is the number of examples.

**The identity.** Replace the absolute value with the smooth version $\sqrt{u^2 + \varepsilon^2}$, so it can be differentiated, and call the averaged result $N_\varepsilon(t)$. Its rate of change splits into three parts:

$$\dot N_\varepsilon(t) = -D_\varepsilon(t) - C_\varepsilon(t) + R_\varepsilon(t)$$

$D_\varepsilon$ collects the effect of loss gradients, $C_\varepsilon$ the effect of weight decay (roughly $\lambda_h N_\varepsilon$), and $R_\varepsilon$ the leftover.

**Phase I** says that early on, while the readout is weak, the gradient term is bounded, so weight decay wins and the value falls. **Phase II** says that if, at some later time, a fixed fraction of examples stays hard, their gradients line up with the active coordinates and point the drift upward, so the value rises for a finite window.

The authors are careful to say that the two phases are separate guarantees, and that a U follows only if a run meets both sets of conditions. Those conditions are strong: bounded cross-talk between hard examples, a margin separating the top wrong class from the rest, and a starting value far enough below a threshold.

There is a sharper problem. The Phase I argument needs $\lambda_h > 0$: its bound divides by $\lambda_h$. The appendix describing the toy training run says no weight decay was used. So the mechanism the theorem credits for the early drop was, as far as the paper says, switched off in the experiment that produced the drop. The U still happened, so something else is causing it. Either the text is wrong about the training configuration or the theory does not explain Figure 6.

## Using sparsity to pick demonstrations

The last part turns the signal into a tool: **Sparsity-Guided Curriculum In-Context Learning** (SG-ICL). The idea is to show the model worked examples that are about as hard as the question it is facing.

The procedure has three steps:

1. **Score the pool.** For every candidate demonstration, compute the ℓ1 norm of its last hidden state and sort candidates into difficulty bins by percentile:

$$S(x) = \lVert h_L(x) \rVert_1, \qquad x \in B_k \iff \tau_{k-1} \le S(x) \lt \tau_k$$

where $B_k$ is bin $k$ and the thresholds $\tau_k$ come from percentiles of the score distribution. Read literally, the formula gives $B_1$ the smallest sums. Under the paper's own thesis those are the sparsest and therefore hardest examples, so difficulty falls as $k$ rises. The paper does not spell out this direction.

2. **Filter by meaning.** For a new question, retrieve the most similar candidates with Sentence-BERT embeddings.
3. **Match difficulty.** Score the question the same way, find its bin, and keep the similar candidates that fall in that bin.

![A sparsity score line split into three difficulty bins, from B1 (smallest sums, hardest) to B3 (largest sums, easiest), with the demonstrations that are both semantically similar and in the query's bin picked](/imgs/blogs/farther-the-shift-sparser-the-representation-analyzing-ood-mechanisms-in-llms-4.webp)

The method is cheap, since scoring needs one forward pass per candidate, and it needs no training. It also uses the ℓ1 norm, the metric most sensitive to plain scale. Because the last hidden state depends on prompt format and length, the score may partly sort questions by how they are written.

The reported accuracies on MATH-500 with Qwen2.5-7B:

| Method | Accuracy (%) |
| --- | --- |
| Zero-shot chain of thought | 73.20 |
| Few-shot chain of thought | 74.00 |
| Auto-CoT | 75.20 |
| SG-ICL | 76.60 |

SG-ICL comes out on top. The margin over Auto-CoT is ${1.4}$ points, which on 500 problems is seven questions. A binomial standard error at this accuracy is about ${1.9}$ points (*author-computed*, treating problems as independent draws).

![Bar chart of the four prompting methods with one standard error whiskers showing the gap is smaller than the uncertainty](/imgs/blogs/farther-the-shift-sparser-the-representation-analyzing-ood-mechanisms-in-llms-3.webp)

The whiskers overlap heavily. A paired comparison on the same 500 problems could be much more sensitive than this rough bound, because both methods see the same questions, but the paper reports none. It also mentions random selection as a baseline without showing its number, and reports no ablation that removes the sparsity matching and keeps the semantic filter. That ablation is the one that would tell us whether sparsity does any work.

## What is load-bearing, and what might not transfer

Stripped down, the paper rests on three choices:

- **Which token.** Everything is measured at the final input token of an implicit-reasoning prompt ("answer with only the letter"). The authors say chain-of-thought prompting gives a noticeably less stable signal, which limits where the finding can be used today.
- **Which layer.** The pattern is clearest at the last layer and weak elsewhere.
- **Which models.** Base results use dense Llama and Qwen models. The authors flag mixture-of-experts architectures as untested.

To use this as a difficulty detector, I would start from Hoyer or effective rank, calibrate per prompt template, and compare against output entropy. The paper does not run that comparison.

## Critique

**What is strong.** The question is good, the four knobs cover different kinds of difficulty, and the distractor design holds question content fixed. Scale-free metrics agree in direction in the conflict and random-context settings.

**What is weak.**

- The headline effects are small: about two percent in ℓ1 under conflict, well under one percent in the toy model.
- "Monotonic" is stated where the plotted bars are not.
- Prompt length and format are confounded with difficulty in most settings.
- Several numbers disagree between text, figures and panels.
- The theory relies on weight decay that the toy experiment reportedly did not use.
- "Adaptive mechanism" is a causal claim, and nothing in the paper intervenes on sparsity.

**What would change my mind.** Three experiments would move me from "suggestive correlation" to "mechanism":

1. **Intervention.** Sparsify or densify the final hidden state at matched norm, and show that accuracy or confidence moves in the predicted direction.
2. **Length and format control.** Hold token count and template fixed while varying only difficulty, and show a scale-free metric still shifts by more than seed-to-seed noise.
3. **Ablated SG-ICL.** Show over several seeds that sparsity matching beats semantic retrieval alone and random bins.

## Takeaways

- **Separate size from concentration.** Report a scale-free measure beside any ℓ1 drop.
- **Compare effects to nuisance variation.** A shift smaller than what training step or prompt format produces is hard to use.
- **Test it yourself.** Pick a graded dataset, log Hoyer and effective rank at the last token, and plot them by level with error bars.

## References

- Mingyu Jin, Yutong Yin, Jingcheng Niu, Qingcheng Zeng, Wujiang Xu, Mengnan Du, Wei Cheng, Zhaoran Wang, Tianlong Chen, Dimitris N. Metaxas. *Farther the Shift, Sparser the Representation: Analyzing OOD Mechanisms in LLMs.* NeurIPS 2026. [arXiv:2603.03415](https://arxiv.org/abs/2603.03415)
- Code released by the authors: [github.com/MingyuJ666/sparsityLLM](https://github.com/MingyuJ666/sparsityLLM) (I did not run it).
- Related reading here: [layer by layer representations](/blog/paper-reading/ai-interpretability/layer-by-layer-uncovering-hidden-representations-in-language-models), [geometry markers for generalization failure](/blog/paper-reading/ai-interpretability/diagnosing-generalization-failures-from-representational-geometry-markers), [knowledge awareness and hallucination](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models).
