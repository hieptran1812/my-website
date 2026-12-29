---
title: "Toward Efficient Sparse Autoencoder-Guided Steering for Improved In-Context Learning"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How comparing SAE activations across two prompts picks steering features without ablations, and why steering only the label words of few-shot examples beats steering every token."
tags: ["paper-reading", "sparse-autoencoders", "activation-steering", "in-context-learning", "mechanistic-interpretability", "feature-selection", "label-words", "emnlp-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Toward Efficient Sparse Autoencoder-Guided Steering for Improved In-Context Learning in Large Language Models"
  authors: "Ikhyun Cho and Julia Hockenmaier"
  venue: "EMNLP 2025"
  url: "https://aclanthology.org/2025.emnlp-main.1474/"
---

> [!tldr]
> - **Claim.** You can find useful sparse autoencoder (SAE) features by running two versions of a prompt and counting which features fire more in the better one. No ablations or attribution patching are needed.
> - **Method.** FDPV picks the features, and SISTER adds their combined direction only at the label words inside the few-shot examples.
> - **Result.** Across four text classification tasks and three instruction-tuned models, the average score rises about 3.5 points over plain in-context learning. Ordinary steering with the same vector gets roughly half of that.
> - **Surprise.** The vector is learned from a trick that only repeats the test query, yet it helps more than the trick itself.
> - **Where it is thin.** There is no random-feature or non-SAE control, the hyperparameter search is not costed, and the layer choice is loosely specified.

This post reads the version published in the EMNLP 2025 proceedings (pages 28961 to 28973). The authors release code at [github.com/ihcho2/SAE-ICL](https://github.com/ihcho2/SAE-ICL); I did not run it. Numbers I computed myself from the paper's tables are labelled as mine.

## The problem: millions of features, which ones do you push?

A sparse autoencoder is a small network trained to rewrite a model's hidden state as a combination of a few directions drawn from a very large dictionary. Each direction is called a **feature**, and many of them turn out to match a human-readable idea. If you want the model to do more of something, you can add the matching direction to its hidden states, which is called **steering**.

The catch is choosing the direction. Published SAE suites have from about 16,000 to millions of features per layer, and most have nothing to do with your task.

The usual way to find the relevant ones is causal. You ablate a feature or a group of features, rerun the model, and see how much the output changes, or you approximate the same thing with attribution patching. The authors argue this gets very expensive with wide SAEs, and that it has mostly been validated on narrow tasks such as indirect object identification or subject and verb agreement.

The paper asks two questions. How can we find features worth steering without that cost? And once we have them, where should the push go?

The target is **in-context learning** (ICL) for classification. The prompt holds an instruction, a handful of labelled examples, and an unlabelled test query, and the model predicts the label with no weight updates. The paper's answers are a selection step called FDPV and an intervention called SISTER.

## Background: how an SAE turns a hidden state into features

Let $h \in \mathbb{R}^d$ be the hidden state at some layer, with $d$ the model's hidden width. The SAE has an encoder that maps $h$ to $z \in \mathbb{R}^s$, where the dictionary size $s$ is much larger than $d$. It has a decoder matrix $W_{dec} \in \mathbb{R}^{d \times s}$ whose column $i$ is the direction of feature $i$.

The paper writes the training loss as reconstruction error plus a sparsity penalty.

$$
\mathcal{L}_{SAE} = \frac{1}{N}\sum_{i=1}^{N} \lVert x^i - \hat{x}^i \rVert_2^2 + \lambda \cdot \mathcal{L}_{sparsity}, \qquad \hat{x}^i = W_{dec}\,\sigma(W_{enc}(x^i))
$$

Here $x^i$ is one of $N$ training hidden states, $\hat{x}^i$ is its reconstruction, $\lambda$ sets how strongly sparsity is enforced, and $\sigma$ is the activation function. Gemma Scope uses JumpReLU, while Llama Scope uses a TopK variant. In practice only a few hundred features are active on a typical token.

Think of a huge paint catalogue where each colour is a feature. Any hidden state is mixed from a few hundred colours, and $z$ is the recipe.

Steering means adding some of a chosen colour back into the mix. The open question is which colour, and on which canvas.

## Technique 1: Feature Detection through Prompt Variation (FDPV)

### The problem it solves

You want a short list of features that help the task, without one model run per feature.

### The intuition

Suppose you have two prompts for the same task, and you already know the second one scores higher on a development set. Whatever the model is "thinking" differently in the second prompt is a candidate explanation for the gain.

It is like comparing the dashboard lights of two cars where one drives better. You do not remove parts one at a time; you look for the lights that are consistently brighter or dimmer in the good car.

The authors need a prompt variant that reliably helps. They borrow **RE2** (Xu et al., 2024), a prompting trick that simply repeats the test query. The original prompt is called Prompt-Original and the repeated-query prompt is called Prompt-Variant.

![Figure 1 from Cho and Hockenmaier (2025): both prompts pass through the same LLM layer and SAE encoder, activations are compared, and the chosen decoder directions form the steering vector](/imgs/blogs/toward-efficient-sparse-autoencoder-guided-steering-for-improved-in-context-fig1.webp)

### The mechanism

FDPV runs in five steps.

1. Take a development set $D_{dev}$. The paper samples 100 training examples per label.
2. Run every example through the model with both prompts, one forward pass each.
3. For each run, take the hidden state of the **last token** at layer $l$ and encode it with the SAE.
4. Drop any feature that is active in fewer than 30% of the development examples.
5. Score every surviving feature by how often it is stronger, or weaker, under the variant.

The last-token choice has a clear reason. That is where the model commits to a prediction, so a feature that matters should show up there. It also shrinks the candidate set from the start.

### The math

Write $z^l_{orig,j}(i)$ for the activation of feature $i$ on example $j$ under the original prompt, and $z^l_{var,j}(i)$ for the same under the variant. The two scores are fractions of the development set.

$$
f^{+}_{FDPV}(i) = \frac{1}{|D_{dev}|}\sum_{j=1}^{|D_{dev}|} \mathbb{1}\left[z^l_{var,j}(i) > z^l_{orig,j}(i)\right]
$$

$$
f^{-}_{FDPV}(i) = \frac{1}{|D_{dev}|}\sum_{j=1}^{|D_{dev}|} \mathbb{1}\left[z^l_{var,j}(i) < z^l_{orig,j}(i)\right]
$$

The symbol $\mathbb{1}[\cdot]$ is 1 when the condition holds and 0 otherwise. A high $f^+$ means the variant consistently turns the feature up. A high $f^-$ means it consistently turns it down.

The two scores do not have to add to one. SAE activations are mostly zero, so on many examples both sides are zero and neither inequality fires.

Note what the scores ignore: the size of the change. A feature that rises by 0.01 on every example scores exactly as high as one that rises by 10.

### A tiny worked example

The figure below scores two made-up features on ten development items. Feature A goes up on nine of them, so its plus score is 0.9 and its minus score is 0. Feature B goes down on seven and is silent on both prompts for the other three, giving a minus score of 0.7.

![Illustrative grid: ten development items for two features, showing activations under both prompts and the resulting plus and minus scores](/imgs/blogs/toward-efficient-sparse-autoencoder-guided-steering-for-improved-in-context-1.webp)

### From scores to a steering vector

FDPV takes the top $K$ features by each score, with $K$ chosen from $\{0, 1, 3, 5\}$. It then adds the decoder directions of the "up" list and subtracts those of the "down" list.

$$
\mathcal{V}_{FDPV} = \sum_{i \in List^{+}} W_{dec}(i) \;-\; \sum_{i \in List^{-}} W_{dec}(i)
$$

Here $W_{dec}(i)$ is column $i$ of the decoder, and $List^{+}$ and $List^{-}$ are the two top-$K$ lists. So the final vector is built from at most ten directions.

Allowing $K = 0$ is a small but real design choice. It lets the development set decide that one of the two sides should not be used at all. The paper does not report which values of $K$ were actually chosen.

### When it fails

FDPV needs a variant that beats the original. If no cheap trick improves your task, there is nothing to contrast.

It also inherits whatever else the variant changes. Repeating the query changes the prompt length and the position of the last token, so some top features may track those rather than anything about the task. The paper does not test this.

For a related case where two prompts are compared to build a direction, see [Geometric Decomposition of Prompt Steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering).

## Why the authors think this works: SAEs notice tiny prompt changes

Repeating a question adds no new meaning. Still, the authors find that several features move in the same direction on almost every development item, some with scores near 100%.

They show this for AGNews with Gemma2-9B-IT and with Llama3-8B-IT, and the two models look similar. Their reading is that SAEs are unusually sensitive to small shifts in hidden states, even though they were trained with no prompt-level supervision.

I would read this more cautiously. The model sees the same repeated sentence on every item, so a systematic shift at the last token is expected. The SAE is the lens that shows the shift, and a plain difference of mean hidden states would see it too.

That does not make the finding useless. It does mean "SAEs detect subtle differences" is not evidence that SAE features are a better steering choice than the raw difference. The paper never makes that comparison.

## Technique 2: Selective In-context Steering (SISTER)

### The problem it solves

Standard steering adds the vector to **every token** in the prompt. That touches the instruction, the examples, and the test query alike, and the result swings sharply with the steering strength.

### The intuition

Earlier work by Wang et al. (2023) argues that in few-shot classification, the **label words** act as anchors. In a line such as "Great battery, sentiment: positive", the token "positive" gathers information about its example in lower layers, and upper layers read from it to make the prediction.

If the labels are where the classification machinery reads from, then that is where a small push should matter most. It is like adjusting the reference marks on a ruler rather than shaking the whole ruler.

### The mechanism and math

Let the prompt have $n$ label-word tokens at positions $L_1, \dots, L_n$. For each of them, SISTER adds the scaled vector to the hidden state at layer $l$.

$$
\bar{h}^l_i = h^l_i + \alpha \cdot A_{max} \cdot \mathcal{V}_{FDPV}, \qquad \forall i \in \{L_1, L_2, \dots, L_n\}
$$

The terms are as follows.

- $h^l_i$ is the original hidden state at position $i$, and $\bar{h}^l_i$ is the steered one.
- $A_{max}$ is the largest activation that the chosen features reach on the development set.
- $\alpha$ is a strength knob, searched over $\{-10, -5, -2, -1, -0.5, 0.5, 1, 2, 5, 10\}$.

Scaling by $A_{max}$ puts $\alpha$ on a natural footing: $\alpha = 1$ pushes about as hard as the feature's strongest observed firing. The grid includes negative values, so the search can flip the direction if that helps.

The paper also stresses that this is additive steering, not clamping. It does not force features to fixed values, so the activations on the test query can still respond on their own.

![Illustrative token strip: standard steering shades every token, while SISTER shades only the three label words in the examples and leaves the test query untouched](/imgs/blogs/toward-efficient-sparse-autoencoder-guided-steering-for-improved-in-context-2.webp)

### A tiny worked example

Take a one-shot AGNews prompt with four labels: World, Sports, Business, and Sci/Tech (the paper's table writes the last as Sci/Fi). Suppose the whole prompt is 200 tokens and each label is a single token. These are my illustrative numbers.

Standard steering adds the vector at all 200 positions. SISTER adds it at 4 positions, or 2% of them.

With $A_{max} = 8$ and $\alpha = 0.5$, each of those four states receives $4 \cdot \mathcal{V}_{FDPV}$. The other 196 states are not edited directly, although later layers see the effect through attention.

The paper does not say how labels that split into several tokens are handled, which matters for reproduction.

![Figure 2 from Cho and Hockenmaier (2025): SISTER edits only the label positions L1 to L4, while standard steering edits the whole input](/imgs/blogs/toward-efficient-sparse-autoencoder-guided-steering-for-improved-in-context-fig2.webp)

### When it fails

SISTER needs label words to exist. A zero-shot prompt has none in this sense, and a generation task has no fixed label set.

The method also leans on the anchor story being true for your model. If a model reads class information from somewhere else, editing label positions would miss it.

## Experimental setup

| Item | Choice |
|---|---|
| Models | Gemma2-9B-IT, Gemma2-2B-IT, Llama3-8B-IT |
| SAEs | Gemma Scope and Llama Scope, public releases |
| Layer | Middle layer, or about five-sixths of the depth |
| Tasks | Lap14 and Rest14 (aspect sentiment), AGNews (topic), EmoC (emotion) |
| Shots per label | 1 for AGNews and EmoC, 2 for Lap14 and Rest14 |
| Prompts per task | 15 (five exemplar draws, three orders each) |
| Metric | Average of accuracy and F1 |
| Tuning | $\alpha$ picked on the development set |

Averaging over 15 prompts is a good habit, since few-shot scores depend heavily on which examples appear and in what order.

Two details are loose. The layer is described as "either" the middle or about five-sixths of the depth, without saying which was used for which model. The F1 averaging (macro or weighted) is not stated, which matters for EmoC.

EmoC is very imbalanced: by the paper's counts, 4,677 of its 5,509 test items are "Others", about 85% (my calculation). The development set, in contrast, is balanced at 100 per label.

## Results

There are four conditions: plain ICL, the RE2 prompt alone, FDPV with standard steering, and FDPV with SISTER.

![Table 1 from Cho and Hockenmaier (2025): accuracy and F1 average with standard deviation over 15 prompts for three models and four tasks](/imgs/blogs/toward-efficient-sparse-autoencoder-guided-steering-for-improved-in-context-fig3.webp)

The averages over the four tasks are the easiest way to read it.

| Model | ICL | RE2 | Standard steering | SISTER |
|---|---|---|---|---|
| Gemma2-9B-IT | 76.54 | 77.43 | 78.04 | **80.00** |
| Gemma2-2B-IT | 69.49 | 70.75 | 72.04 | **73.33** |
| Llama3-8B-IT | 73.98 | 74.94 | 75.51 | **77.19** |

The gains below are differences I computed from that table, in percentage points.

| Model | RE2 over ICL | Standard over ICL | SISTER over ICL | SISTER over Standard |
|---|---|---|---|---|
| Gemma2-9B-IT | 0.89 | 1.50 | 3.46 | 1.96 |
| Gemma2-2B-IT | 1.26 | 2.55 | 3.84 | 1.29 |
| Llama3-8B-IT | 0.96 | 1.53 | 3.21 | 1.68 |

The mean of the three SISTER gains is 3.50 points, which matches the abstract's "3.5%". It is a gain in points, not a relative improvement.

SISTER is the best condition in all 12 model and task cells. The largest single gain is on Lap14 with Gemma2-9B-IT, from 73.71 to 78.97.

Standard deviations are across prompts and are sometimes as large as the gaps. On EmoC with Gemma2-2B-IT, for example, the baseline is 60.74 with a deviation of 7.86 and SISTER is 62.63 with 6.01. The paper reports no paired test, which would be the natural check since the same 15 prompts appear in every condition.

The RE2 comparison is the interesting one. The vector is derived from the difference between the original and RE2 prompts, yet SISTER beats RE2 by 2.57, 2.58 and 2.25 points on the three models (my calculation).

So the method is not just copying RE2 into activation space. Either the chosen features capture the useful part and amplify it, or label-position steering helps for reasons only loosely tied to RE2. The experiments cannot separate these.

### Prompt quality: the weak prompts gain most

The authors split the 15 prompts per task into three groups of five by their baseline test score: Great, Medium, and Poor. SISTER improves every group.

The chart shows the gains I computed from their Table 2 for Gemma2-9B-IT. On AGNews the gain grows from 0.48 points for Great prompts to 3.33 for Poor ones. On Lap14 it is large everywhere, between 4.60 and 5.66.

![Grouped bars computed from the paper's Table 2: SISTER's gain for Great, Medium and Poor prompts on four tasks with Gemma2-9B-IT](/imgs/blogs/toward-efficient-sparse-autoencoder-guided-steering-for-improved-in-context-3.webp)

The paper reads this as SISTER being complementary to prompt selection, and the improvement on Great prompts supports that. It also has a flip side: much of the average gain comes from rescuing weak prompts, so a well-tuned pipeline should expect less than 3.5 points.

One small inconsistency is worth knowing. The three Gemma2-9B AGNews baseline groups (86.76, 84.07, 81.91) average to 84.25, while Table 1 reports 84.08 (my check). The SISTER groups average to 86.26 and match, as do the other cells I checked, so this looks like a minor slip.

### Robustness to the steering strength

This is the paper's second headline. With standard steering on Llama3-8B-IT, gains hold only for $\alpha$ up to roughly 1 and then collapse. With SISTER, performance stays above the baseline across the whole range plotted.

![Figure 4 from Cho and Hockenmaier (2025): performance gain against steering strength on a log axis, standard steering on the left and SISTER on the right, shaded bands show standard deviation](/imgs/blogs/toward-efficient-sparse-autoencoder-guided-steering-for-improved-in-context-fig4.webp)

The authors call SISTER's safe range "essentially unbounded". I would only say it is wide within the values tested, on Lap14 and AGNews with one model.

The mechanism they suggest is plausible. A huge push at four positions corrupts only those states, and the test query can still compute normally. A huge push at every position corrupts the whole residual stream, and the output breaks.

That also suggests a question the paper does not ask. If very large $\alpha$ does no harm, is the model still using the direction, or mostly being disrupted at the anchors in a way that happens to be harmless?

### Are the selected features task specific?

The authors compute normalized pointwise mutual information (nPMI) between features and tasks, using Gemma2-2B-IT and prompts from AGNews, the sentiment tasks (ABSC), and ARC.

$$
nPMI(X_j, f_i) = \frac{\log \dfrac{P(f_i \mid X_j)}{P(f_i)}}{-\log P(X_j, f_i)}
$$

Here $X_j$ is the event that a token comes from task $j$, and $f_i$ is the event that feature $i$ is active on a token. The score is near 1 when a feature appears only with that task, near 0 when it is independent of it, and negative when it avoids it.

| Features | AGNews | ABSC | ARC-Challenge |
|---|---|---|---|
| Average nPMI of up-list | 0.5154 | 0.3116 | 0.4471 |
| Average nPMI of down-list | 0.4436 | 0.2067 | 0.4185 |

The "up" features are more task specific on all three. The gaps are 0.07, 0.10 and 0.03 by my subtraction, the last one small. No random-feature row is given, so we cannot tell whether either list is more specific than a typical frequent feature.

### Beyond classification: ARC-Challenge

For multiple choice, the label words become the option letters A, B, C and D. Here the comparison is CAA (contrastive activation addition), which builds a vector from correct against incorrect answers.

| ARC-Challenge | Gemma2-2B-IT | Gemma2-9B-IT | Llama3-8B-IT |
|---|---|---|---|
| ICL baseline | 74.15 | 90.34 | 68.03 |
| RE2 | 74.38 | 90.44 | 68.20 |
| CAA | 74.48 | 90.29 | 68.25 |
| SISTER | **75.12** | **90.90** | **69.25** |

SISTER adds about 0.97, 0.56 and 1.22 points over the baseline (my calculation). The authors suggest the gain is smaller because a letter such as "B" carries little meaning compared with "positive" or "Sports". That fits the anchor story, although it was not tested directly.

## The cost question: detection is cheap, tuning is less so

FDPV's selection step is light. For AGNews the development set is 400 items, so two prompts cost 800 forward passes, and every SAE feature is scored from those same passes (my calculation).

The search for $K$ and $\alpha$ is a different story. If each setting is evaluated with a full pass over the development set, a shared $K$ gives 4 times 10 = 40 settings, or 16,000 passes. Separate $K$ values for the two lists give 160 settings, or 64,000 passes.

![Log-scale bars with our estimate of forward passes: 800 for feature detection, 16,000 with a shared K, and 64,000 with separate K per list](/imgs/blogs/toward-efficient-sparse-autoencoder-guided-steering-for-improved-in-context-4.webp)

The paper does not say which of these it did, or whether it reused cached activations up to the steered layer, which would cut the cost. So read these as upper-end estimates under stated assumptions, not as reported figures. The efficiency claim is well supported against per-feature ablation, and less clear for the whole pipeline.

## What I think is strong and what is missing

**Strengths.**

- The selection rule is simple enough to implement in an afternoon, and it needs no gradients or ablations.
- The SISTER against standard steering comparison uses the same vector, so the difference comes from where it is applied.
- Fifteen prompts per task is a sensible guard against lucky exemplar choices.
- The result holds across three models from two families and two SAE suites.

**Gaps.**

- **No control for SAE features.** A random set of frequently active features, or the mean difference of raw hidden states, injected at label words would show whether FDPV matters at all. This is the most important missing experiment.
- **No control for label positions.** Steering the same number of random tokens would test whether the anchor story explains SISTER's advantage, or whether editing fewer tokens is enough.
- **One source of variation.** Only RE2 is used as the variant, so we do not know how well FDPV works with other prompt changes.
- **Narrow layer analysis.** The authors say resource limits prevented a layer sweep.
- **Classification only.** Claims about general ICL performance rest on four classification sets and one multiple-choice set.

These gaps matter because SAE steering has a mixed record. [Are Sparse Autoencoders Useful?](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing) found that SAE probes often fail to beat strong simple baselines, and [the study of feature absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders) shows why a feature that looks right can fire in an incomplete way. A raw-activation baseline is the obvious test here.

## What would change my mind

I currently believe that restricting steering to label words is a useful and fairly robust idea. I am much less sure that the SAE is doing important work.

Here is what would change my mind. If a random-feature vector or a plain mean-difference vector at label positions matched FDPV within the prompt-to-prompt noise, I would conclude that the gain comes from the intervention site, not the features. If the FDPV vector clearly beat both, I would accept that the selection method finds something that simpler directions miss.

A second test would use a different winning prompt variant, such as a rephrased instruction. If FDPV then picks similar features, they likely reflect something about the task rather than about repetition.

## Takeaways for practitioners

- If you already have a prompt trick that helps, compare activations with and without it before reaching for ablations.
- Try steering only the label words in few-shot classification. It is a few lines of hook code and seems much less sensitive to strength.
- Always add a random-direction and a mean-difference baseline before crediting the SAE.
- Expect smaller gains if your prompts are already good.

## References

- Ikhyun Cho and Julia Hockenmaier. [Toward Efficient Sparse Autoencoder-Guided Steering for Improved In-Context Learning in Large Language Models](https://aclanthology.org/2025.emnlp-main.1474/). EMNLP 2025, pages 28961 to 28973.
- Code from the authors: [github.com/ihcho2/SAE-ICL](https://github.com/ihcho2/SAE-ICL).
- Xiaohan Xu et al. Re-reading improves reasoning in large language models (RE2). EMNLP 2024.
- Lean Wang et al. [Label words are anchors: an information flow perspective for understanding in-context learning](https://arxiv.org/abs/2305.14160). 2023.
- Related on this site: [Geometric Decomposition of Prompt Steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering), [Are Sparse Autoencoders Useful?](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing), and [A is for Absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders).
