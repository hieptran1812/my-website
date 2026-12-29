---
title: "Fine-Grained Activation Steering: Picking Single Numbers Instead of Whole Heads"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How AUSteer steers at most 100 individual activations chosen by a simple sign count, what its tables support, and where the released code and the paper's own math pull apart."
tags: ["paper-reading", "activation-steering", "austeer", "interpretability", "representation-engineering", "attention-heads", "llm", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 16
paper:
  title: "Fine-Grained Activation Steering: Steering Less, Achieving More"
  authors: "Zijian Feng et al."
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2602.04428"
---

> [!tldr]
> - **Claim.** A whole attention head or MLP output is a bundle of helpful, useless and harmful numbers, so steering it as one vector is wasteful.
> - **Method (AUSteer).** Count, for each single dimension, how often it is higher on the correct example than on the wrong one. Keep at most 100 of the most one-sided dimensions and rescale them at inference.
> - **Headline.** On three chat models it has the best five-task average in Table 1, where the better variant beats the strongest block-level baseline (SADI) by 1.85 to 2.41 points.
> - **Catch.** The released code flips the sign of every "suppressed" dimension at the reported strengths, and the MLP variant steers residual coordinates, not the weight columns the theory describes.

This post reads the arXiv version (2602.04428v1), which carries the "Published as a conference paper at ICLR 2026" header. I also checked a few implementation details against the authors' [public repository](https://github.com/zijian678/AUSteer). Anything I computed or inferred myself is labelled as such.

## The problem with steering a whole block

Activation steering changes a model's behaviour without training it. You run the model, reach into one of its internal vectors, nudge that vector, and let the forward pass continue.

The usual recipe has two parts. First find where to intervene, such as a few attention heads or a layer of the residual stream (the running vector that every layer adds into). Then compute a steering vector from pairs of good and bad examples and add it there.

The unit of intervention is a whole vector. In LLaMA2-7B-Chat that means 128 numbers for one attention head, or 4096 numbers for an MLP output or a residual layer.

Think of a mixing desk where all the faders in one row are glued together. If one instrument in the row is too quiet, raising the row also raises the hiss. The paper's argument is that each fader should move alone.

The authors list three costs of the glued row. It is too coarse to target one function, it amplifies harmful parts together with useful ones, and it edits far more numbers than needed.

## What an atomic unit is

Every linear layer inside a transformer computes a matrix times a vector. The paper rewrites that product as a sum over the input's coordinates:

$$
y = Wx = \sum_i x_i \, W_{:,i}
$$

Here $x$ is the input vector, $W$ is the weight matrix, $y$ is the output vector, $x_i$ is the $i$-th number in $x$, and $W_{:,i}$ is the $i$-th column of $W$. Each column is a fixed direction in the output space, and $x_i$ says how much of that direction to add.

The paper calls each column an **atomic unit** (AU) and the scalar $x_i$ its activation. Scaling one $x_i$ is exactly the same as scaling one column's contribution to the output. The authors avoid the word "neuron" because that usually names a row of $W$.

![A weight matrix times a vector drawn as a sum of coloured columns, where rescaling one coefficient changes only that column's contribution](/imgs/blogs/fine-grained-activation-steering-steering-less-achieving-more-1.webp)

The figure's tiny case makes it concrete. Column 3 is $(2, 1, 3)$ and its coefficient is $x_3 = 0.5$, so it contributes $(1, 0.5, 1.5)$ to $y = (3, 2.5, 4.5)$. Raise $x_3$ to ${3}$ and the contribution becomes $(6, 3, 9)$, giving $y = (8, 5, 12)$, while every other column contributes exactly what it did before.

The identity is ordinary linear algebra, and nothing about it is new. What it buys is a vocabulary: "steer dimension $i$ of the input" and "steer the $i$-th direction written by this matrix" mean the same thing. That equivalence holds only for a layer's **input**, a detail that matters later.

## The evidence for heterogeneity

Before proposing a method, the paper checks whether single dimensions really behave differently. The test bed is LLaMA2-7B-Chat on BoolQ, a yes/no reading comprehension set.

The authors pick an important head (head 7 at layer 27) and steer one dimension at a time, sampling every fourth of its 128. They do the same for an MLP output, sampling every 100th of 4096. Each run is one point in the plot below.

![Figure 2 from Feng et al. (2026): BoolQ accuracy when steering one sampled dimension at a time, for an attention head and an MLP output](/imgs/blogs/fine-grained-activation-steering-steering-less-achieving-more-fig1.webp)

The unsteered model scores 70.52%. Block-level steering of that head scores 71.56% with ITI (Inference-Time Intervention) and 73.70% with SADI (a newer method that masks and rescales heads). Dimension 84 alone scores 74.53%.

Other single dimensions fall below the baseline. A set of four good dimensions beats everything, and mixing in two bad ones pulls the score back down.

This is a clean demonstration that the dimensions are not interchangeable. It is weaker as evidence for any selection method, because dimension 84 and the "positive combination" were identified by looking at these very accuracies. Picking the best of 32 noisy measurements will always produce a winner.

## Why different dimensions push different words

The paper's explanation follows the "embedding space" line of work by Geva, Dar and others. A direction written into the residual stream can be pushed through the output layer to see which words it favours. Different columns of $W$ are different directions, so they favour different words.

To test this, the authors scale one AU's coefficient from 10 up to 100,000 and compare output distributions with KL divergence, a measure of how far apart two probability distributions are. They report a normalised version between 0 and 1.

![Figure 3 from Feng et al. (2026): normalised KL divergence as two units of one head are pushed to larger strengths](/imgs/blogs/fine-grained-activation-steering-steering-less-achieving-more-fig2.webp)

The first two columns compare each AU at strength $s$ with itself at 100,000. Both fall toward zero, so the output settles into a fixed distribution per AU. The third column compares AU 44 with AU 84, and it rises to 1.000, so the two settle into different places.

Decoding confirms the story. Pushing AU 84 puts variants of "yes" on top, pushing AU 44 gives variants of "no", and pushing AU 100 gives words like "your" and "they". The prompt's correct answer was "yes".

The strengths are the catch (my reading of the figure). The between-AU divergence is 0.000 at strength 10 and 0.025 at strength 100, and it only becomes large around 10,000. The method itself never uses a global strength above 100.

The normalisation is not specified, so small values are hard to interpret. Still, the figure shows what each direction looks like in the limit, not that the two directions act very differently at operating strength.

## Finding discriminative units with activation momentum

A 7B model with 32 layers has $32 \times 4096 = 131{,}072$ attention-side AUs. The method needs a cheap way to rank them.

**The problem.** Ranking by average activation difference is unfair across layers, because activation magnitudes tend to grow with depth. Training a probe per dimension costs extra and says little for a single scalar.

**The analogy.** Ask ten judges which of two dishes is better. A judge who prefers dish A in nine of ten pairs is informative, however loudly or quietly they speak.

**The mechanism.** Take contrastive pairs: a question with its correct answer, and the same question with a wrong one. For each pair $j$ and each unit $i$, record the difference, which the paper calls activation momentum:

$$
m^j_i = x^{j,\mathrm{pos}}_i - x^{j,\mathrm{neg}}_i
$$

Here $x^{j,\mathrm{pos}}_i$ is the unit's value on the correct example and $x^{j,\mathrm{neg}}_i$ on the wrong one. Only the sign of $m^j_i$ is used from this point on.

**The score.** Over $N$ pairs, compute the fraction of positive signs and the fraction of negative signs, then keep the larger:

$$
r^{\mathrm{pos}}_i = \frac{1}{N}\sum_{j=1}^{N} \mathbb{1}(m^j_i > 0), \quad r^{\mathrm{neg}}_i = \frac{1}{N}\sum_{j=1}^{N} \mathbb{1}(m^j_i \lt 0), \quad s_i = \max(r^{\mathrm{pos}}_i, r^{\mathrm{neg}}_i)
$$

The symbol $\mathbb{1}(\cdot)$ is 1 when the condition holds and 0 otherwise. A score near 0.5 means a coin flip, and a score near 1 means the unit almost always moves the same way. All units in all layers are sorted by $s_i$, and the top $k$ are kept.

![Three units scored by counting the sign of the positive minus negative difference across ten contrastive pairs](/imgs/blogs/fine-grained-activation-steering-steering-less-achieving-more-2.webp)

In the illustration, unit A rises on 9 of 10 pairs, so $s = 0.9$ and it is marked "promote". Unit B falls on 8 of 10, so $s = 0.8$ and it is marked "suppress". Unit C splits 5 and 5 and is ignored.

**When it breaks.** A count ignores size, so a unit that is higher by a hair on every pair outranks one that is much higher on most pairs. It also ignores what the unit does downstream.

One detail is in the code and not in the text. The released screening function reads activations at the **last token** of each question plus answer string. The momentum therefore measures how the model's state differs right after reading a correct versus an incorrect answer.

### The causal argument is thinner than it looks

Appendix H argues that momentum is causal. It takes a first-order expansion of the output logits $o$ with respect to unit $i$:

$$
\Delta o^j_i \approx \frac{\partial o}{\partial x_i} \, m^j_i
$$

The appendix concludes that a positive $m^j_i$ tends to favour the positive sample. That needs the derivative $\partial o / \partial x_i$ for the correct answer's logit to be positive, which the text does not check (my observation). A unit can reliably rise on correct answers while pushing the correct token down.

The evidence that the ranking is useful is therefore empirical. The ablation below gives it.

## Adaptive steering, and the sign problem

Knowing which units to touch, the method still has to decide how hard. A constant added vector treats every input the same, so AUSteer rescales the current value:

$$
\hat{x}_i = x_i + \gamma_i x_i = (1 + \gamma_i)\, x_i, \qquad \gamma_i = \begin{cases} \alpha \, r^{\mathrm{pos}}_i & \text{if } r^{\mathrm{pos}}_i > r^{\mathrm{neg}}_i \\ -\alpha \, r^{\mathrm{neg}}_i & \text{otherwise} \end{cases}
$$

Here $\hat{x}_i$ is the steered value and $\alpha$ is one global strength per task. The edit scales with the input, and more one-sided units move more.

The paper says this update "preserves its sign". My computation from the paper's own formulas says otherwise for suppressed units. Since $r^{\mathrm{neg}}_i \geq 0.5$ whenever a unit is suppressed and unanimous or near-unanimous units are the ones selected, the factor $1 - \alpha r^{\mathrm{neg}}_i$ is negative for any $\alpha > 2$.

Every reported $\alpha$ in Table 8 is at least 8. So a suppressed unit is not turned down. It is reversed and amplified, and the released code does the same: it multiplies the output by one plus the mask, where the mask holds $\alpha$ times the signed score.

![Number lines showing that multiplying by a large signed factor moves promoted units away from zero and flips the sign of suppressed units](/imgs/blogs/fine-grained-activation-steering-steering-less-achieving-more-3.webp)

Take $\alpha = 10$. A suppressed unit with $r^{\mathrm{neg}} = 0.8$ gets factor $1 - 8 = -7$, so a value of $+0.2$ becomes $-1.4$. A promoted unit with $r^{\mathrm{pos}} = 0.9$ gets factor 10.

The promoted case has its own subtlety. "Promote" means the unit was higher on correct examples than on wrong ones. But multiplying by a factor above one pushes a **negative** value further down, so a unit sitting at $-0.2$ moves to $-2.0$.

None of this makes the accuracies wrong. It means the edit is better described as "exaggerate or invert selected coordinates" than as "move toward the positive examples". An additive update in the momentum's direction would match the stated intuition, and the paper does not compare against that per-unit variant.

## Where the hooks actually sit

The theory speaks about columns of weight matrices. The released code shows which vectors are edited, and the two variants differ.

![One transformer layer showing the attention hook before the output projection and the MLP hook after the down projection](/imgs/blogs/fine-grained-activation-steering-steering-less-achieving-more-5.webp)

For **AUSteer-Head**, the code edits the concatenated head outputs just before the output projection $W_O$. These are inputs to a matrix, so each edited number really is the coefficient of one column of $W_O$. This matches the AU definition exactly.

For **AUSteer-FFN**, the code edits the output of the MLP's down projection. That vector has 4096 entries in LLaMA2-7B, the width of the residual stream. These are output coordinates, so each one is fed by all columns of the down projection together.

So the FFN variant is coordinate-wise steering of the residual contribution, not steering of an atomic unit as Section 3.1 defines it (my inference from the code and the dimension counts). It still works on the tables. It just is not explained by the column-direction argument.

The code also applies the multiplier at every token position, while the ranking was computed from the last token only.

## Results

The main comparison covers three chat models and five tasks with exact-match accuracy, plus detoxification and a preference win-rate task. BoolQ, COPA and WinoGrande are commonsense sets, while SVAMP and MAWPS are grade-school maths word problems.

The baselines are ITI, CAA (which adds one difference vector to the residual stream), SADI's head variant, and on Gemma2 also STA, which steers using sparse autoencoder features.

![Table 1 from Feng et al. (2026): seven-task results for the three main models with the number of steered activations per method](/imgs/blogs/fine-grained-activation-steering-steering-less-achieving-more-fig3.webp)

| Model | Vanilla | Best baseline | AUSteer-Head | AUSteer-FFN |
|---|---|---|---|---|
| LLaMA2-7B-Chat | 56.01 | 59.49 (SADI) | 59.64 | 61.34 |
| Gemma2-9B-it | 78.21 | 82.05 (SADI) | 82.83 | 83.96 |
| Qwen3-8B | 78.64 | 80.80 (SADI) | 83.21 | 81.50 |

The table gives five-task average accuracy from Table 1. Residual-stream baselines edit 3,584 or 4,096 numbers, and head baselines edit the number of chosen heads (2 to 64) times the head width. AUSteer edits at most 100.

The variant matters. On LLaMA2, AUSteer-Head beats SADI by only 0.15 points, and on Qwen3 it is the stronger of the two. There is no rule for choosing Head or FFN other than trying both.

Averages also hide concentration. On LLaMA2 the FFN variant leads SADI by 1.85 points, but COPA alone moves from 78.80 to 82.80. Without COPA the four-task gap is about 1.31 points (author-computed).

The test sets are small in places: 300 problems for SVAMP and 355 for MAWPS. One SVAMP problem is worth 0.33 points, and no seeds, confidence intervals or significance tests are reported.

On open generation, AUSteer has the best win-rate change on all three models, by 8.5, 4.5 and 7 points over the best baseline. Detoxification is more mixed: AUSteer leads on LLaMA2 and Qwen3, but on Gemma2 STA scores 99.33 against AUSteer's 99.25. Human ratings from three annotators mostly favour AUSteer by 0.1 to 0.2 on a five-point scale, with no agreement statistic.

On larger models (LLaMA3.1-8B, LLaMA2-13B, Gemma2-27B, Qwen3-30B-A3B and a 4-bit Llama-3.3-70B) the paper compares only against the unsteered model. Gains there are mostly small, often one to three points.

## What the ablations show

Table 3 removes one ingredient at a time from AUSteer-FFN on Gemma2-9B-it.

| Variant | Average accuracy | Change |
|---|---|---|
| Full AUSteer-FFN | 83.96 | |
| Random unit selection | 79.08 | -4.88 |
| Activation-difference selection | 83.12 | -0.84 |
| Fixed additive vector | 82.05 | -1.91 |
| One strength for all units | 83.04 | -0.92 |

Selection clearly matters compared with random choice. Against the obvious alternative, the mean difference that SADI uses, sign counting is worth 0.84 points on one model and one variant. That is a real but modest edge.

The "one strength for all" row says weighting by score adds about a point. Since scores among the top 100 units are probably close to each other, I would like to see the score distribution of the selected set.

### Steering more units stops helping quickly

Appendix J is the most interesting experiment for the "steer less" thesis. On COPA with LLaMA2-7B-Chat, it grows the number of steered units.

![Accuracy on COPA falling back to the unsteered level as more units are steered](/imgs/blogs/fine-grained-activation-steering-steering-less-achieving-more-4.webp)

Fewer than 100 units give 82.8%, against 70.8% unsteered. At 200 units the score is 77.2%, at 500 it is 73.2%, and at 1,000 it is back to 70.8%. The paper says it gets worse than vanilla past 5,000, and its own table already shows 70.6% at 3,000.

So the whole gain lives in well under 1% of the 131,072 units. One caution applies: the text does not say whether $\alpha$ was re-tuned at each size. Large sets with a strength chosen for small sets would degrade for that reason alone.

Appendix K adds that promoting useful units beats suppressing the least important ones. Suppression reaches 73.36, 71.6 and 53.12 on BoolQ, COPA and WinoGrande, against 75.57, 82.8 and 53.28 for AUSteer-FFN.

## Hyperparameter sensitivity

AUSteer has two knobs, the number of units $k$ and the strength $\alpha$. Both are swept per task and per model, with $k$ capped at 100.

![Figure 10 from Feng et al. (2026): accuracy and win-rate over grids of unit count and strength for three tasks](/imgs/blogs/fine-grained-activation-steering-steering-less-achieving-more-fig4.webp)

The paper calls the method robust near the optimum, and the middle of the COPA grid is indeed flat. The edges are not. At $\alpha = 100$, COPA ranges from 42.2% to 94.4% depending only on $k$, and 42.2% is below the 50% chance level of a two-choice task.

The win-rate grid is noisy. At $k = 32$ it reads 22.0 at $\alpha = 5$, -1.0 at $\alpha = 10$ and 14.0 at $\alpha = 20$. With 200 test prompts, I read that as a metric with a large error bar.

The optimal values in Tables 8 and 9 move a lot between tasks: $k$ goes from 2 to 100 and $\alpha$ from 8 to 100. The paper does not describe a held-out split for the main sweep, only contrastive pairs and test sets. It applies the same sweep to baselines, and a 100-sample search still scores 61.03 on LLaMA2, against 61.34 for the full search.

## Cost

Ranking needs only forward passes. On Gemma2-9B-it with an H100, the paper reports 14 min 41 s to compute momentum, no memory beyond normal inference, and 0.46 s per sample against 0.45 unsteered.

The preparation time is identical to SADI's to the second, which is expected if both just read activations on the same pairs. It does mean the appendix's "lower overhead than SADI" rests on inference time: 54 min 41 s against 55 min 05 s.

## Critique

**What is strong.** The method is tiny, needs no training or sparse autoencoder, and runs on any model whose hooks you can reach. The released code includes the exact hook points, which made the checks above possible. The sweep from 100 to 10,000 units is a useful, clear result.

**What is weak.** The description of the update ("preserves its sign", "promotion") does not match the arithmetic for suppressed units or for negative values. The FFN variant does not match the AU definition. The heterogeneity demonstration selects its winners on the data it reports.

**What is missing.** I would want an additive per-unit update, $x_i + \alpha s_i \cdot d_i$, where $d_i$ is the mean momentum, to separate "which units" from "how to edit". I would also want a promoted-only run, since suppressed units currently get inverted. Seeds or bootstrap intervals on the small test sets would settle the sub-point gaps.

**What would change my mind.** If a held-out split for $k$ and $\alpha$ kept AUSteer ahead of an equally tuned head-level SADI by more than the bootstrap interval on all three models, I would accept the claim that unit-level selection is better, not merely competitive. If removing all negative-factor units left accuracy unchanged, I would also drop most of the sign concern.

My take: "steer few coordinates" is a believable and practical recipe. The paper's theory explains the attention variant in principle, but it does not yet explain why this particular multiplicative edit works.

## How it sits among other steering work

Most recent steering papers change the **shape** of the edit. [Spherical Steering](/blog/paper-reading/ai-interpretability/spherical-steering-geometry-aware-activation-rotation-for-language-models) rotates activations instead of adding to them, keeping their norm. AUSteer changes the **granularity**, and its multiplicative update does not preserve norms at all.

[SAE-SSV](/blog/paper-reading/ai-interpretability/sae-ssv-supervised-steering-in-sparse-representation-spaces-for-reliable) also steers a few coordinates, but in a sparse autoencoder's learned dictionary. AUSteer uses the model's native coordinates, which costs nothing and gives no promise that one coordinate means one thing.

For the question of which heads matter at all, [Causal Head Gating](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in) learns a gate per head that separates helpful from harmful ones. AUSteer's result suggests asking the same question one level lower.

If you try this yourself, start with the attention variant, keep $k$ near 16 to 100, and sweep $\alpha$ on data you will not report. Log how many selected units have negative factors. That number tells you which method you are actually running.

## References

- Zijian Feng, Tianjiao Li, Zixiao Zhu, Hanzhang Zhou, Junlang Qian, Li Zhang, Jia Jim Deryl Chua, Lee Onn Mak, Gee Wah Ng, Kezhi Mao. [Fine-Grained Activation Steering: Steering Less, Achieving More](https://arxiv.org/abs/2602.04428). ICLR 2026. arXiv:2602.04428v1.
- Code: [github.com/zijian678/AUSteer](https://github.com/zijian678/AUSteer)
- [Spherical Steering](/blog/paper-reading/ai-interpretability/spherical-steering-geometry-aware-activation-rotation-for-language-models)
- [SAE-SSV](/blog/paper-reading/ai-interpretability/sae-ssv-supervised-steering-in-sparse-representation-spaces-for-reliable)
- [Causal Head Gating](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in)
