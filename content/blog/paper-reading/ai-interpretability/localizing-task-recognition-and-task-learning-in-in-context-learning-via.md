---
title: "Which attention heads know the answer set, and which know the answer: splitting in-context learning into recognition and learning"
publishDate: "2026-12-29"
date: "2026-12-29"
category: "paper-reading"
subcategory: "AI Interpretability"
tags:
  [
    "paper-reading",
    "mechanistic-interpretability",
    "in-context-learning",
    "attention-heads",
    "induction-heads",
    "task-vectors",
    "logit-attribution",
    "activation-steering",
    "iclr-2026",
  ]
author: "Hiep Tran"
featured: true
readTime: 18
description: "How Task Subspace Logit Attribution finds separate task-recognition and task-learning attention heads in six open models, what the ablations and steering results actually show, and where the headline claims run ahead of the numbers."
paper:
  title: "Localizing Task Recognition and Task Learning in In-Context Learning via Attention Head Analysis"
  authors: "Haolin Yang, Hakaze Cho, Naoya Inoue"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2509.24164"
---

> [!tldr]
> - A geometric score picks out attention heads for recognising the label set (TR) and for choosing the right label (TL).
> - Removing about 31 TR heads of 1,024 stops the model answering with a label at all. Removing TL heads mainly costs accuracy.
> - The TL side is weaker than framed: random-head ablation already hurts, and the TL score ignores output size.

Show a language model eight movie reviews, each tagged "positive" or "negative", then a ninth review with no tag, and it completes the tag correctly far more often than chance. No weights change. This is in-context learning (ICL), and it bundles two different skills that are easy to confuse.

The first skill is noticing that the only sensible next words are "positive" and "negative". The second is picking the right one of the two for this particular review. Earlier input-perturbation work named these **task recognition** (TR) and **task learning** (TL), and measured them by scrambling demonstrations and watching accuracy.

Yang, Cho and Inoue ask a sharper question: can we point at the attention heads that do each job? Their paper, [Localizing Task Recognition and Task Learning in In-Context Learning via Attention Head Analysis](https://arxiv.org/abs/2509.24164) (ICLR 2026), proposes a scoring rule for this and then tests it with ablations and steering. I read arXiv version 3, dated 30 April 2026, whose header says it was published at ICLR 2026, including the appendices.

![Three-panel overview: an example prompt split into recognition and learning, a task plane spanned by two label word directions that TR heads pull hidden states toward, and TL heads rotating states within that plane](/imgs/blogs/localizing-task-recognition-and-task-learning-in-in-context-learning-via-fig1.webp)

*Figure 1 of the paper. Panel A splits the job into "which labels exist" and "which label fits this text". Panels B and C draw the geometric claim: TR heads move the state toward the plane of label words, TL heads turn it within the plane.*

## The setup: a head writes a vector

A transformer keeps a running vector per token, the **residual stream**. Each layer adds things to it. At the final token, the state after the last layer is the starting embedding plus the sum of every attention head output and every MLP output.

The model then turns that state into next-word scores (logits) by multiplying with the **unembedding matrix** $W_U$. Each word $y$ owns one direction $W_U^{y}$, and its logit is the dot product of the final state with that direction.

Because the state is a sum, the logit is a sum too. So you can ask of any single head: how much did your output push each word? This is **direct logit attribution** (DLA), the baseline this paper wants to beat.

### Why plain attribution is not enough

The authors name two problems with scoring heads by DLA.

First, the label words are arbitrary. If you relabel a sentiment task from positive/negative to favourable/unfavourable, the task is the same, but a head that was scored by how hard it pushes "positive" may not push "favourable" at all.

Second, a head that pushes the correct word may push the wrong word just as hard. Such a head raises the correct logit and still does nothing to separate the answers. It helps the model recognise the label set, yet DLA would file it under learning.

## Task Subspace Logit Attribution

The method, Task Subspace Logit Attribution (TSLA), replaces "how hard does this head push a word" with two geometric questions.

Stack the unembedding directions of all demonstration labels into a matrix $W_U^{Y}$, where $Y$ is the label set and $r = |Y|$ is its size. Those $r$ directions span a flat $r$-dimensional slice of the $d$-dimensional state space. Call it the **task subspace**. For a two-label task it is a plane.

![Sketch of a task plane spanned by the positive and negative word directions, a head output leaving the plane, its shadow on the plane, and the correct minus wrong direction](/imgs/blogs/localizing-task-recognition-and-task-learning-in-in-context-learning-via-1.webp)

*Redrawn sketch of the two TSLA scores. The head output casts a shadow on the task plane. The shadow's length is the TR score. The share of the shadow that points from the wrong label toward the right one is the TL score.*

### The recognition score

Take head $k$ in layer $l$, and call its output at the final token $a$. The TR score is the length of its shadow on the task subspace:

$$
\text{TR}(l,k) = \left\lVert \mathrm{Proj}_{W_U^{Y}}\, a \right\rVert_2 , \qquad \mathrm{Proj}_{W_U^{Y}} = W_U^{Y}\left(W_U^{Y\top} W_U^{Y}\right)^{-1} W_U^{Y\top} .
$$

The long expression is the ordinary projection matrix onto the span of the label directions. The bet is that related words live in a shared low-dimensional slice, so a head that writes into the slice spanned by "positive" and "negative" also writes toward their synonyms.

The authors check that bet. They take 18 sentiment words, project each one onto the span of the other 17, and compare with the span of 17 random vocabulary words. The related span captures more of each word in all six models, and a Wilcoxon signed-rank test gives p-values from about $7.6 \times 10^{-6}$ to $7.4 \times 10^{-4}$.

### The learning score

For learning, you care about direction inside the subspace. With correct label $y^{*}$, the TL score is

$$
\text{TL}(l,k) = \frac{\mathrm{Ave}_{y' \in Y \setminus \{y^{*}\}} \left( a^{\top}\left(W_U^{y^{*}} - W_U^{y'}\right) \right)}{\left\lVert \mathrm{Proj}_{W_U^{Y}}\, a \right\rVert_2} .
$$

The numerator is the average logit gap the head creates between the right label and each wrong one. The denominator is the TR score. So TL asks: of everything this head wrote into the task plane, how much went toward separating right from wrong?

Both scores are summed over prompts from the first 50 queries of each dataset, and the top 3% of each ranking become "TR heads" and "TL heads". Llama3-8B has 1,024 heads, so that is about 31 heads of each type (my arithmetic).

### A worked example with toy numbers

Put a plane in three dimensions. The first axis is the "positive" word, the second is "negative", and the third is everything outside the task. The correct answer is "positive". Four heads write four vectors.

![Grid of four toy heads showing their push toward positive, negative and off-plane, with the resulting TR and TL scores](/imgs/blogs/localizing-task-recognition-and-task-learning-in-in-context-learning-via-2.webp)

*Toy numbers computed by me from the two formulas. Head A has a large shadow and zero learning score. Heads B and D have the same learning score although D is a hundred times smaller.*

Head A writes $(3, 3, 0.5)$. Its shadow has length 4.24, and raw attribution says it pushes "positive" by 3. But it pushes "negative" by 3 as well, so its TL score is 0. This is exactly the second DLA failure.

Head B writes $(1, -1, 0)$. Its shadow is only 1.41 long, yet its TL score is 1.41, the largest value possible here. Head C writes mostly outside the plane, so both scores are small.

Head D is the one to remember. It writes $(0.01, -0.01, 0)$, a hundredth of B. Its TL score is still 1.41, because a ratio does not care about size.

This follows from the formula and is my observation, not the paper's: the TL score is unchanged if you multiply $a$ by any positive number. It is bounded by the length of the mean label difference vector. A nearly silent head with a clean direction ranks as high as a loud one, and the paper does not report the output norms of its TL heads.

### What Theorem 1 does and does not cover

The paper backs the TR score with a theorem. Suppose there are $n$ label-sized subspaces drawn uniformly at random, and a head has TR score $\gamma$. Then the probability that the true task subspace is the one the head projects onto most is at least

$$
1 - (n-1)\left(1 - I_{(\gamma / \lVert a \rVert_2)^2}\!\left(\tfrac{r}{2}, \tfrac{d-r}{2}\right)\right),
$$

where $I_x(\alpha, \beta)$ is the regularised incomplete beta function. The proof combines a Beta distribution with a union bound.

To get a feel for it, take Llama3-8B's width $d = 4096$ and a two-label task, so $r = 2$. Then the term simplifies to $(1-x)^{2047}$, with $x$ the squared fraction. A random direction would have $x$ around $r/d \approx 0.0005$. At $x = 0.01$, that term is about $1.2 \times 10^{-9}$, so even a million competing subspaces leave a bound above 0.99. At $x = 0.001$ the term is about 0.13, and the bound is empty once $n$ exceeds 8. These are my computations from their formula.

Notice the argument of $I$. The theorem speaks about $\gamma / \lVert a \rVert_2$, the **fraction** of the head output in the subspace. The ranking uses $\gamma$ alone, the **length**. A large head with 1% of its squared norm in the plane can outrank a small head with 30%. So the theorem supports a normalised version of the score more directly than the score actually used.

This matters for the depth result below. If head outputs tend to grow with depth, which is my guess and not something measured here, a length-based ranking would lean toward late layers.

## Where the two kinds of heads live

With heads chosen, the authors compare them against **induction heads** (IH). An induction head finds earlier occurrences of the current token and attends to what came next. In a demonstration prompt, the final colon matches earlier colons, so an induction head looks at the earlier labels. The paper scores this as total attention from the final colon to all label tokens.

TR heads and induction heads overlap heavily. On Llama3-8B, the top 10% of induction heads correspond roughly to the top 20% of the TR ranking, but only the top 50% of the TL ranking.

![Scatter of layer and head index for the top ten percent of induction, TL and TR heads on SST-2 in Llama3-8B](/imgs/blogs/localizing-task-recognition-and-task-learning-in-in-context-learning-via-fig2.webp)

*Figure 3 of the paper: top 10% heads on the SST-2 sentiment dataset. Stars mark heads that are both induction and TR heads. TR heads (blue) crowd the last layers.*

The depth pattern holds across models. The appendix tables give the mean layer of the top 3% heads in each of the three groups.

![Dot plot of mean relative depth of TL, induction and TR heads across six models, with TR heads deepest in every model](/imgs/blogs/localizing-task-recognition-and-task-learning-in-in-context-learning-via-3.webp)

*Mean layer of the top 3% heads divided by the model's layer count, computed by me from Tables 6 to 11. TR heads sit deepest in all six models.*

In raw layer numbers on Llama3-8B, the averages are 16.89 for TL heads, 16.69 for induction heads and 26.22 for TR heads. TL and induction heads are statistically indistinguishable there (p = 0.85), while TR heads are far deeper.

### Learning before recognising?

This ordering looks backwards. How can a model choose between labels before it knows what the labels are?

The authors answer by defining both in terms of logit margins. TL is the margin between the right label and the wrong labels. TR is the margin between the label set as a whole and every other word. Tracking both across layers, they find the first margin turns positive after a few layers, while the second stays strongly negative until much later.

So early layers can rank "positive" above "negative" while some unrelated word still outranks both. That reading fits their curves, though a margin measured by projecting early states onto unembedding directions is a rough instrument.

### What the heads look at

The attention patterns differ too. Averaged over datasets, the top TR heads put 0.05 of their attention on demonstration labels and 0.21 on the query. The top TL heads put 0.02 on labels and 0.36 on the query. Random heads sit at 0.03 and 0.17.

![Schematic prompt with attention arcs from the final colon: TR heads reach back to demonstration labels, TL heads concentrate on the query text](/imgs/blogs/localizing-task-recognition-and-task-learning-in-in-context-learning-via-4.webp)

*Schematic arcs with the paper's measured dataset-average totals. Both kinds of heads put more weight on the query than on the labels. The difference is in the mix.*

The paper reads this as TL heads extracting the meaning of the query and TR heads summarising the label space. The label-side totals are small, which the authors attribute to label tokens being scarce in a long prompt.

One more observation from the same section: TR heads and induction heads found on one dataset tend to show up again on another, while TL heads do not. Averaged over 21 dataset pairs on Llama3-8B, the top-3% Jaccard overlap is 0.36 for TR, 0.47 for induction and 0.12 for TL. Two random 3% sets would give about 0.015. Recognition looks like shared machinery and learning looks task-specific.

## The ablation test

Scores are only hypotheses until something is removed. The authors add a metric that makes the two skills separable. The **TR ratio** is the fraction of predictions that are any label in the set, right or wrong. Accuracy can never exceed it.

If TR heads do recognition, removing them should drop the TR ratio. If TL heads do learning, removing them should lower accuracy toward random guessing while leaving the TR ratio high. The paper does not say, as far as I could find, whether ablation means zeroing the output or replacing it with an average.

![Bar chart of accuracy and TR ratio for ICL, zero-shot, and ablation of induction, TL, TR and random heads](/imgs/blogs/localizing-task-recognition-and-task-learning-in-in-context-learning-via-fig3.webp)

*Figure 7 of the paper: top 3% heads removed, averaged over seven datasets on Llama3-8B. The red line is random guessing among the labels, 40.5% on average.*

The values below are read from that figure, so treat the last digit as approximate.

| Condition | Accuracy | TR ratio |
| --- | --- | --- |
| Full 8-shot ICL | about 0.81 | about 0.99 |
| Zero-shot | about 0.10 | about 0.15 |
| Without induction heads | about 0.18 | about 0.32 |
| Without TL heads | about 0.52 | about 0.91 |
| Without TR heads | about 0.15 | about 0.19 |
| Without random heads | about 0.65 | about 0.96 |

The TR result is large and clean. Removing about 31 heads takes the model from answering with a valid label almost always to almost never. Removing induction heads does nearly the same, which supports the paper's claim that induction heads matter mainly for recognition.

The TL result is real but weaker than the framing suggests. Accuracy drops by about 29 points while the TR ratio barely moves, which is the predicted signature. Yet 0.52 is still well above the 0.405 guessing line, so learning is damaged, not erased.

And look at the last row. Removing random heads already costs about 16 points of accuracy. TL heads cost about 13 points more than a random set of the same size. The paper shows the random control but does not discuss how large it is, or whether it was repeated with several random draws.

### Breaking one skill through the input

The second test disables a skill through the prompt, then ablates. If you shuffle the characters inside each demonstration text, there is no mapping left to learn. If you replace the labels with arbitrary symbols such as 0 and 1, the label set changes.

With shuffled texts, removing TL heads costs little (accuracy about 0.45 to 0.37) and removing TR heads is devastating (to about 0.02). This fits well.

With relabelled demonstrations, the paper says removing TR heads now has little effect. Reading its Figure 8b, accuracy goes from about 0.57 to about 0.40 without TR heads and to about 0.46 without TL heads. The TR ablation is much milder than before, but it still costs more than the TL ablation in this setting.

A third variant in the appendix flips the labels. Removing TL heads then **raises** accuracy, as it should if those heads carry the now-wrong mapping. I find this the most persuasive single piece of evidence for the TL heads, since a set of merely useful heads would not behave that way.

## Steering: adding heads back

Ablation tests necessity. To test sufficiency, the authors build **task vectors**: they average each selected head's output over 50 ICL prompts, sum them, and add the sum to the residual stream of a zero-shot prompt at the middle layer.

| Model | Zero-shot | TR vector | TL vector |
| --- | --- | --- | --- |
| Llama3-8B | 9.2% | 40.4% | 11.2% |
| Llama3.1-8B | 7.6% | 37.5% | 12.2% |
| Llama3.2-3B | 7.1% | 46.6% | 8.4% |
| Qwen2-7B | 23.9% | 44.7% | 46.4% |
| Qwen2.5-32B | 23.3% | 23.3% | 29.1% |
| Yi-34B | 25.2% | 48.1% | 33.6% |

On the three Llama models and Yi, the TR vector wins by a wide margin. On Qwen it does not: the TL vector ties it on Qwen2-7B, and on Qwen2.5-32B the TR vector adds nothing at all.

The paper explains the Qwen exception by saying those models already have high zero-shot accuracy, above 20%. Yi-34B starts even higher, at 25.2%, and its TR vector roughly doubles accuracy. So that explanation does not fit their own table, and the Qwen behaviour remains unexplained.

A second wording issue: the caption of Figure 9 says TR task vectors "consistently recover ICL-level accuracy". On Llama3-8B they reach 40.4%, against about 81% for 8-shot ICL, and right at the 40.5% guessing level. That is what you would expect from restoring recognition without learning, which supports the theory. It is not ICL-level accuracy.

### Open-ended generation

Classification caps what a mapping can contribute. So the authors also try review generation: "Write a positive review for a movie" with a 30-word limit, using 150 test items from a set they generated with ChatGPT-4o, rated from 0 to 10 by ChatGPT-4o.

On Llama3-8B the ratings are 7.99 for ICL, 3.92 for zero-shot, 5.12 for the TL vector, 3.37 for the TR vector and 4.44 for a random vector. The TL vector does best among the three, as predicted.

But the gap between TL and random is 0.68 points, and the plotted standard deviations overlap widely. The text calls the advantage significant without reporting a test. I would read this as a direction, not a settled effect. The appendix reports a similar pattern on human-written SubjQA book reviews.

## Geometry: alignment versus rotation

The last claim is the most visual one. TR heads should increase the **angle alignment** between the hidden state and the task plane. TL heads should move the state within the plane, toward the correct label.

The authors measure two things. **Logit difference** is how strongly the state favours the correct label over the others. **Subspace alignment** is the cosine between the state and its own shadow on the task plane. They add head outputs to the hidden state and see which quantity moves.

![Bar chart of logit difference and subspace alignment for the original state and after adding TL, TR or random head outputs](/imgs/blogs/localizing-task-recognition-and-task-learning-in-in-context-learning-via-fig4.webp)

*Figure 11 of the paper: black bars are logit difference, blue bars are subspace alignment. Adding TR outputs doubles the alignment. Adding TL outputs barely changes it.*

Alignment goes from 0.15 to 0.29 with TR outputs and only to 0.16 with TL outputs. That half of the story is crisp.

The logit difference goes from 3.92 to 5.28 with TL outputs, and also to 4.85 with TR outputs, while random heads give 3.72. So TR heads raise the correct-versus-wrong gap by 0.93, about two thirds of the 1.36 that TL heads add. In this measurement TR heads are not doing recognition only.

A cleaner separation appears when the head outputs are measured directly, without adding them to anything.

![Bar chart of projected discriminant alignment and subspace alignment for TL, TR and random heads](/imgs/blogs/localizing-task-recognition-and-task-learning-in-in-context-learning-via-fig5.webp)

*Figure 13 of the paper. TL outputs point along the correct-minus-wrong direction once projected into the plane. TR outputs point into the plane.*

TL outputs have a cosine of 0.44 with the correct-minus-wrong direction and 0.09 with the plane. TR outputs have 0.08 and 0.33. Random heads are near zero on both.

Keep in mind how the heads were chosen. TL heads were ranked by a ratio that measures almost exactly the first quantity, and TR heads by a length closely related to the second. That the outputs score high on their own selection criterion is partly built in. The informative part is the off-diagonal: each group scores low on the other measure.

The paper also correlates, layer by layer, what the top three heads of a layer write with how the whole layer update moves. The correlation is 0.94 for TR heads on alignment and 0.53 for TL heads on logit difference. The text calls both strong, but the second is moderate.

## Composite tasks

One appendix experiment chains two tasks, as in "France, big → Paris, small". Ablating the other step's TL heads barely hurts, while ablating its TR heads hurts a lot. The authors conclude that one set of TR heads tracks all label spaces in play. The ablation sizes are uneven (10% of heads one way, 3% the other), so compare the two plots with care.

## How this fits with other head-level work

For more on how head roles form and how they are tested, see the site's posts on [positional versus symbolic attention heads](/blog/paper-reading/ai-interpretability/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l), on [how data diversity decides whether a model learns an induction head](/blog/paper-reading/ai-interpretability/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in), and on [causal head gating](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in), which assigns head roles by learned masks instead of a geometric score.

There is also a direct comparison with DLA in the appendix. Heads that DLA calls TL heads overlap heavily with TSLA's TR heads, and ablating them does not produce the learning signature. That supports the motivating complaint. On a relabelled SST-2 test, TSLA's TR heads transfer better than DLA's on five of six models, Qwen2.5-32B being the exception, with 10% of heads ablated instead of 3%.

## Limits, and what would change my mind

- **Labels must be known and short.** The scores need a set of label tokens. For generation, the authors fall back to "positive" and "negative" as stand-ins.
- **Correct answers are used to pick TL heads.** The TL score needs $y^{*}$ on 50 queries, which appear to come from the evaluation split of up to 1,000 examples. The overlap is small but not zero.
- **Only attention heads.** MLP layers also write into the residual stream and are not scored.
- **Classification dominates.** Six of seven datasets have two or three labels, and one has six.
- **Large models ran in 4-bit**, so the 32B and 34B results carry that change.

I would be much more convinced about TL heads if three things held. First, TL heads ranked with a minimum output norm should still give the learning signature. Second, the TL ablation should beat random heads matched on layer and norm across several random draws. Third, a TR score normalised by head norm, the quantity Theorem 1 actually discusses, should select a similar set of deep heads.

The recognition side already convinces me. A few dozen late heads control whether the model answers with a label at all.

## When to reach for this

Use this split when a task has a small, known answer set and you want to know whether a failure is the wrong kind of answer or the wrong pick. The TR ratio alone is a cheap diagnostic: log what fraction of outputs fall inside the allowed set.

## References

- Haolin Yang, Hakaze Cho, Naoya Inoue. [Localizing Task Recognition and Task Learning in In-Context Learning via Attention Head Analysis](https://arxiv.org/abs/2509.24164). ICLR 2026, arXiv:2509.24164v3. [ICLR page](https://iclr.cc/virtual/2026/poster/10008131). [Code](https://github.com/HLYang2001/Localizing_TR_TL).
- Jane Pan, Tianyu Gao, Howard Chen, Danqi Chen. [What In-Context Learning "Learns" In-Context: Disentangling Task Recognition and Task Learning](https://aclanthology.org/2023.findings-acl.527/). Findings of ACL 2023.
- Catherine Olsson et al. [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895). 2022.
- Eric Todd et al. [Function Vectors in Large Language Models](https://arxiv.org/abs/2310.15213). 2024.
