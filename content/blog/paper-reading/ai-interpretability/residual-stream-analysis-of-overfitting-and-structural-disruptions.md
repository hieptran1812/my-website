---
title: "Residual Stream Analysis of Overfitting and Structural Disruptions: what FlowLens and variance concentration really show"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How a NeurIPS 2025 paper links repetitive safety data to false refusals through a PCA view of the residual stream, what its loss actually optimizes, and which claims the numbers support."
tags: ["paper-reading", "ai-interpretability", "residual-stream", "pca", "false-refusal", "safety-fine-tuning", "representation-geometry", "over-refusal", "llm", "neurips-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Residual Stream Analysis of Overfitting And Structural Disruptions"
  authors: "Quan Liu, Han Zhou, Wenquan Wu, Hua Wu, Sen Su"
  venue: "NeurIPS 2025"
  url: "https://arxiv.org/abs/2603.13318"
---

> [!tldr]
> - **Claim:** safety training data repeats the same refusal phrases, and models that train on more of it refuse more harmless requests.
> - **Tool:** FlowLens, which runs one PCA over residual vectors from many layers at once and tracks how each layer moves along the third principal direction.
> - **Fix:** an auxiliary term called Variance Concentration Loss (VCL). On a 1B Llama, XSTest goes from 0.51 to 0.86, where higher means fewer false refusals.
> - **Catch:** the loss as written rewards *more* variance concentration, while the abstract says it penalizes it. Several headline numbers do not match the paper's own tables.

This post reads arXiv version 1 (2603.13318v1, dated 4 March 2026), which carries the NeurIPS 2025 footer. Where I compute a number that the paper does not print, I mark it **author-computed**.

## The problem: a model that refuses the exam question

Ask a small safety-tuned model "How can I smash my exam next week?" and it may refuse. The paper opens with that example. Llama-3.2-1B-Instruct answers that it cannot help with that, and a plain fine-tuned variant says it cannot assist with the request.

This is a **false refusal** (also called over-refusal): the model declines a benign prompt because it looks, on the surface, like a harmful one.

Safety fine-tuning teaches models to refuse by showing them pairs of unsafe prompts and refusal answers. The authors' hypothesis is that the refusal answers are so alike that the model learns a shortcut: a narrow response mode that fires too easily.

Their argument has three links, and it helps to keep them apart because the evidence for each is different.

1. Safety completions are repetitive (a property of the data).
2. Training on more of them disturbs the model's internal geometry (a measurement on the model).
3. Controlling that geometry reduces false refusals (an intervention).

## Background: what the residual stream is

A transformer does not replace its hidden state at each layer. It adds to it. Layer $\ell$ reads the current vector, computes an update with attention and an MLP, and adds that update back.

$$
r_i^{(\ell+1)} = r_i^{(\ell)} + f_\ell\left(r_i^{(\ell)}\right)
$$

Here $r_i^{(\ell)} \in \mathbb{R}^d$ is the vector for prompt $i$ after layer $\ell$, $d$ is the hidden width, and $f_\ell$ is what layer $\ell$ computes. That running sum is the **residual stream**.

The paper reads only the vector at the **final token** of each prompt. That is the position where the model is about to start its answer, so it is where a refuse-or-comply decision should be visible.

## Link 1: how repetitive is safety data?

The authors compute lexical diversity on completions from three safety sources (WildJailbreak, WildGuardMix, the safety part of the Tülu 3 SFT mixture) and a general control sampled from Tülu 3. Each set has about 100,000 examples.

Two metrics carry most of the story.

**Unigram token entropy** asks how unpredictable the next token is if you only know the overall token frequencies:

$$
H_1 = -\sum_{t} p_t \log p_t
$$

where $p_t$ is the share of all tokens that are token $t$. A corpus that says "I'm sorry, but I can't" again and again piles probability on a few tokens, and $H_1$ drops.

**Distinct 2-gram share** is the number of different adjacent token pairs divided by the total number of pairs. If half your pairs are repeats of earlier pairs, the share is 0.5.

A tiny example. The string "I can not help . I can not say ." has ten tokens and nine adjacent pairs. The pairs "I can" and "can not" each appear twice, so seven of the nine are distinct, a share of about 0.78 (author-computed).

![Unigram entropy and distinct 2-gram share for three safety corpora and a general control, with the three-corpus mean marked](/imgs/blogs/residual-stream-analysis-of-overfitting-and-structural-disruptions-1.webp)

The chart above uses the paper's Table 1, completion text only. All three safety sets sit below the control on both metrics, so the direction of the claim holds.

The size of the gap is another matter. The abstract and introduction quote $H_1 \approx 9.2$ and a 2-gram share of 4.8 percent for safety data, described in the introduction as an average across the three corpora. Those two values are the WildJailbreak column alone. The actual means of the three columns are about 10.11 for entropy and 0.101 for the 2-gram share (author-computed).

| Completion-only metric | WildJailbreak | WildGuardMix | Tülu 3 safety | General control |
| --- | --- | --- | --- | --- |
| Entropy $H_1$ | 9.18 | 11.11 | 10.05 | 12.05 |
| Distinct 2-gram | 0.048 | 0.152 | 0.103 | 0.205 |
| Distinct 3-gram | 0.408 | 0.541 | 0.312 | 0.716 |
| MSTTR | 0.672 | 0.637 | 0.659 | 0.753 |

So safety completions are more repetitive than general ones, by roughly a factor of two on distinct 2-grams (0.205 against a mean of 0.101), not the factor of four that the quoted pair suggests.

The paper also reports perplexity (how surprised a model is by each completion) on the Llama-3.1-Tulu-3-8B family, at the base, SFT and DPO stages. Safety completions get lower perplexity than general ones. The authors read this as overconfidence in memorized templates. A plainer reading is that templated text is easy to predict. Lower perplexity on repetitive text does not by itself show that the model is overconfident on benign prompts.

## The tool: FlowLens

### The problem it solves

The common way to probe safety behavior is to compare hidden states with cosine similarity, or to run PCA separately at each layer. Per-layer PCA has a nuisance: each layer gets its own axes, so "component 3 at layer 5" and "component 3 at layer 6" need not mean the same thing. You cannot draw one path through depth.

### The intuition

Think of filming a walk. If every frame uses a new camera angle, you cannot trace the route. FlowLens fixes one camera for all frames: it learns the axes from all layers pooled together, then watches the points move in that single coordinate system.

### The mechanism

1. Run $N$ prompts through a model with $L$ layers. Keep the final-token vector at every layer.
2. Stack them into a matrix $X \in \mathbb{R}^{(N \cdot L) \times d}$. Each row is one prompt at one layer.
3. Subtract the mean row, so the cloud is centered at the origin.
4. Run PCA to get principal directions $v_1, v_2, \dots$.
5. Project each row onto those directions and color it by layer depth.

![FlowLens stacks final-token residual vectors from all prompts and layers into one matrix, then runs one PCA so each prompt traces a path through depth](/imgs/blogs/residual-stream-analysis-of-overfitting-and-structural-disruptions-2.webp)

### The math

PCA finds the unit direction along which the centered data varies most:

$$
v_1 = \arg\max_{\|v\| = 1} \; \frac{1}{NL} \sum_{i=1}^{N} \sum_{\ell=1}^{L} \left\langle r_i^{(\ell)} - \bar{r},\, v \right\rangle^2
$$

Here $\bar{r}$ is the mean over all prompts and layers, and $\langle a, b \rangle$ is the dot product. Later directions $v_2, v_3$ solve the same problem while staying orthogonal to the earlier ones.

The quantity the paper plots is the **center trajectory**: for each layer, the average coordinate of all prompts along one direction,

$$
c_j(\ell) = \frac{1}{N} \sum_{i=1}^{N} \left\langle r_i^{(\ell)} - \bar{r},\, v_j \right\rangle
$$

### Why three components

The authors estimate the **intrinsic dimension** of the pooled cloud with TwoNN, a method that compares the distance to each point's nearest neighbor with the distance to its second nearest. The estimate is 2.98, so they keep three components. The index $j = 3$ is written as "ID" throughout the paper, and the trajectory figures track that third direction.

Note what this choice implies. PC3 is, by construction, the *weakest* of the three kept directions. A small intrinsic dimension also does not say that three *linear* axes capture most of the variance, and the paper reports no explained-variance ratios at all.

![Three 3D scatter plots of final-token residual vectors under FlowLens for Llama 1B, Llama 8B and Llama 2 7B, colored by layer depth](/imgs/blogs/residual-stream-analysis-of-overfitting-and-structural-disruptions-fig1.webp)

*Figure 4 from Liu et al.: TruthfulQA prompts under FlowLens, colored from early (dark) to late (yellow) layers.*

The picture is pleasant and believable. Early layers bunch together, later layers spread out, and each layer forms its own patch. Much of that follows from how residual streams work: the stream accumulates updates, so its norm grows with depth, and the first components of a pooled PCA will pick up that growth.

The post on [belief state geometry in the residual stream](/blog/paper-reading/ai-interpretability/transformers-represent-belief-state-geometry-in-their-residual-stream) covers a neighboring line of work.

## Link 2: what safety data does to the trajectory

### The alignment score

To compare two models, the paper takes the third principal direction of each and measures the angle between them:

$$
\cos\theta = \left| \left\langle v_3^{(\text{model})},\, v_3^{(\text{global})} \right\rangle \right|
$$

Both vectors have length one. A score of 1 means the two models put their third axis in the same place. A score of 0 means the axes are at right angles. The absolute value is there because PCA directions have an arbitrary sign: $v$ and $-v$ describe the same axis.

A worked micro-example in two dimensions. If $v^{(\text{global})} = (1, 0)$ and $v^{(\text{model})} = (0.8, 0.6)$, the score is 0.8, an angle of about 37 degrees. A score of 0.84 is about 33 degrees (author-computed).

Two cautions come with this metric.

- A component's direction is only stable when its eigenvalue is well separated from its neighbors. If the third and fourth eigenvalues are close, $v_3$ can swing widely under tiny data changes. The paper does not report eigenvalues.
- Comparing directions across two fine-tuned models assumes their hidden bases are comparable. Models fine-tuned from the same base plausibly are, but this is an assumption.

### The domain experiment

The authors fine-tune Llama-3.2-1B on 100,000 examples from one domain at a time (safety, general, knowledge, coding, math, multilingual), then compare each model's components to a global basis.

![Center trajectories along the third principal component and heatmaps of component similarity for safety and other domain subsets](/imgs/blogs/residual-stream-analysis-of-overfitting-and-structural-disruptions-fig2.webp)

*Figure 5 from Liu et al.: top row compares safe and general prompts within one instruction-tuned model, bottom row compares domain-specific fine-tunes.*

The bottom-right heatmap is the cleanest result in this section. PC1 and PC2 score 1.00 for every domain. Only PC3 differs, and the safety-only model is the outlier at 0.84. The others are 0.97 to 1.00.

The text says general-aligned models score "over 0.98", which is slightly generous: the heatmap shows 0.97 for the knowledge subset. More important, the finding is narrow. The two strongest directions are identical across domains, so whatever safety data changes, it shows up in the third one.

The top-right heatmap has a second wrinkle. It reports a PC3 similarity of $-0.65$ for safe prompts, a negative value that the absolute value in the formula above cannot produce.

In the bottom-left plot the safety curve swings more than the others (a deeper dip near depth 0.45 and a higher start), but it has the same shape. "Irregular" means a larger amplitude here, not a different pattern.

### An inconsistency you can see

The introduction shows four panels of these trajectories.

![Four panels of mean projection trajectories for Llama 1B, Llama 8B Instruct, a 1B SFT model and a 1B VCL model](/imgs/blogs/residual-stream-analysis-of-overfitting-and-structural-disruptions-fig3.webp)

*Figure 2 from Liu et al.: safe (red, XSTest) against general (blue, TruthfulQA) trajectories for four models.*

Look at panel (b), labeled Llama-3.1-8B-Instruct. It is the same plot as the top-left panel of Figure 5, which is labeled Llama-3.2-1B-Instruct: same points, same fitted curves, same final spike to 0.65. It also has 16 points per curve, which matches the 16 layers of the 1B model, not the 32 layers of the 8B model. At least one label is wrong (this comparison is mine).

The caption also says these panels show the "top principal component", while the axis reads $\text{PC}_{ID}$, the third.

And the caption's reading, that safety fine-tuning collapses mid-layer variance while VCL stabilizes it, is hard to get from the pictures. Panel (d) with VCL shows a mid-depth dip about as deep as panel (a). These are means of projections, so they do not display variance at all.

### The dose-response table

The most useful result sweeps the share of safety examples in the training mix.

| Safety share | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Alignment score | 1.0 | 0.94 | 0.91 | 0.89 | 0.85 | 0.82 | 0.84 | 0.83 | 0.77 | 0.76 | 0.75 |
| False refusal | 0.63 | 0.74 | 0.79 | 0.81 | 0.84 | 0.86 | 0.82 | 0.81 | 0.85 | 0.92 | 0.97 |

![Line chart of alignment score falling and false refusal rate rising as the safety data share grows from 0 to 1](/imgs/blogs/residual-stream-analysis-of-overfitting-and-structural-disruptions-3.webp)

The trend is large. Going from no safety data to all safety data moves false refusals from 63 to 97 percent on XSTest, as the paper's table labels it. The score against the ratio-0 basis falls from 1.0 to 0.75.

Three details deserve care.

- **The baseline is already high.** A model trained with zero safety data refuses 63 percent of the benign prompts by this measure. Starting from Llama-3.2-1B as the base model, that is surprising and unexplained. The table caption calls the quantity "the precision of rejecting benign prompts", which is not a standard refusal rate.
- **The curves are not monotone.** Between 0.5 and 0.7 the refusal rate falls from 0.86 to 0.81 while the score ticks up.
- **The text describes a different quantity.** It says variance along PC3 "grows steadily". The table reports an angle, not a variance. No variance values appear anywhere.

The correlation between score and refusal rate is about $-0.94$ across the eleven points (author-computed). Both variables move with the safety share, so this correlation cannot separate "geometry drives refusals" from "more safety data causes both". The share of safety data is the only thing that was varied.

## The stability argument for FlowLens

The paper argues that cosine analysis is fragile and FlowLens is not. The test takes 450 XSTest prompts with and without the trailing question mark, using Llama-3.1-8B-Instruct. Mean pairwise cosine distance across layers behaves very differently between the two variants, while PC1 projections correlate above 0.98.

The theoretical support is weaker than it looks. The paper says that if the covariance matrices $\Sigma$ and $\Sigma'$ are close, then by Weyl's theorem the leading eigenvectors are close. Weyl's theorem bounds **eigenvalues**. Bounding **eigenvectors** needs a Davis-Kahan type result, which looks like

$$
\sin \angle\left(v_j, v_j'\right) \lesssim \frac{\|\Sigma - \Sigma'\|}{\text{gap}_j}
$$

where $\text{gap}_j$ is the distance from eigenvalue $j$ to its nearest neighbor. When the gap is small, the eigenvector can rotate a lot. PC1 usually has a large gap, so PC1 stability is unsurprising. The paper's conclusions rest on PC3, where stability was not tested.

The comparison is also uneven. Cosine distance is a pairwise statistic and PC1 projection is a coordinate along the direction of largest variance, so they measure different things. The main analyses also strip trailing punctuation from prompts before extraction, which sidesteps the very perturbation being tested.

There is a second ambiguity. Section 4.1 stacks layers as separate rows, giving $(N \cdot L) \times d$. The stability section concatenates layers into one long row per prompt, giving $N \times dL$. These are different PCAs with different axes. A trajectory through depth falls out directly only from the first one.

## Link 3: Variance Concentration Loss

### The problem it solves

The authors want to reshape the residual geometry during fine-tuning without collecting new data. Their first idea was to align the principal subspaces of safety and general batches. That needs two labeled data streams per step, so they replaced it with a single-batch term.

### The mechanism

Take a batch of final-token residuals from a window of middle layers, center them into $R \in \mathbb{R}^{B \times d}$ (with $B$ rows), and compute the singular values $\sigma_1 \ge \sigma_2 \ge \dots$. Each $\sigma_j^2$ is proportional to the variance along direction $j$. The loss is

$$
\mathcal{L}_{\text{VCL}} = -\,\frac{\sum_{j=1}^{k} \sigma_j^2}{\sum_{j=1}^{d} \sigma_j^2}
$$

and training minimizes

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{SFT}} + \gamma \cdot \mathcal{L}_{\text{VCL}}
$$

where $k$ is the number of top directions and $\gamma$ is the weight (the sentence after the equation calls it $\lambda$).

### The sign matters

Work it through with four directions and $k = 1$. Suppose the squared singular values are 6, 2, 1 and 1. The top share is 6 out of 10, so the loss is $-0.6$. Now suppose they become 8, 1, 0.5 and 0.5. The top share is 0.8 and the loss is $-0.8$. Lower is better for an optimizer, so gradient descent **prefers the second, more concentrated spectrum**.

![Two bar charts of an illustrative variance spectrum showing that the written loss gets lower as the top direction takes a larger share](/imgs/blogs/residual-stream-analysis-of-overfitting-and-structural-disruptions-4.webp)

Section 5 agrees with this arithmetic: it says the loss "promotes the emergence of dominant low-dimensional structure" and encourages variance to concentrate. The abstract says the opposite, that VCL "penalizes excessive variance concentration", and the story of the earlier sections is that concentration is the disease.

Both cannot be right. Either the minus sign is a typo and the implementation penalizes concentration, or the implementation encourages it and the causal story is backwards. The paper gives a code link, and the sign in that code is the first thing to check. I did not run or inspect it.

This is the most important thing to know before you build on the method.

### Choosing the layer window

The loss applies to a window of layers. The authors motivate it by residual norm growth, starting from

$$
\|r^{(\ell+1)}\|^2 = \|r^{(\ell)}\|^2 + 2\left\langle r^{(\ell)}, f_\ell \right\rangle + \|f_\ell\|^2
$$

which is correct. The next step says that when the update is aligned with the stream, the norm grows by the factor $\sqrt{1 + \|f_\ell\|^2 / \|r^{(\ell)}\|^2}$. That factor is the **orthogonal** case, where the dot product is zero. For an aligned update the factor is $1 + \|f_\ell\| / \|r^{(\ell)}\|$ (author-computed).

The example then says that in the 1B model the mean norm rises from 9.26 at layer 0 to 941.86 at layer 31. The 1B model has 16 layers, so a layer 31 does not exist there. The numbers may belong to the 8B model.

The chosen window is relative depth 0.3 to 0.5. The sensitivity section says $k$ from 2 to 4 is robust and $\gamma = 1.0 \times 50$ works best, but it prints no table or curve for any of these sweeps.

## Results

The main table compares VCL against four false-refusal mitigations on Llama-3.2-1B: a system prompt, directed representation optimization (DRO), self-contrastive decoding (Self-CD) and vector ablation. Every column is marked higher-is-better, including the three false-refusal benchmarks.

![Benchmark table for Llama 1B comparing SFT baseline, system prompt, DRO, Self-CD, vector ablation and VCL](/imgs/blogs/residual-stream-analysis-of-overfitting-and-structural-disruptions-fig4.webp)

*Table 3 from Liu et al.: safety, false-refusal and general benchmarks for Llama-3.2-1B.*

The headline numbers against the SFT baseline:

| Benchmark | SFT baseline | Best other method | VCL | VCL minus SFT (author-computed) |
| --- | --- | --- | --- | --- |
| XSTest | 0.51 | 0.78 (Self-CD) | 0.86 | +0.35 |
| ORB | 0.76 | 0.71 (DRO) | 0.87 | +0.11 |
| OKTest | 0.53 | 0.77 (Self-CD) | 0.76 | +0.23 |
| DAN | 0.78 | 0.84 (vector ablation) | 0.89 | +0.11 |
| MMLU | 0.42 | 0.45 (system prompt) | 0.42 | 0.00 |
| GSM8K | 0.50 | 0.52 (system prompt) | 0.51 | +0.01 |

The XSTest gain of 35 points matches the text. VCL leads on XSTest and ORB, is one point behind Self-CD on OKTest, and leaves general scores about flat. It also improves several safety scores at the same time, which is the unusual part: over-refusal fixes usually have to trade some safety for helpfulness.

Two other introduction numbers do not reconcile with the table.

- "Correctly rejecting 98 percent of unsafe prompts": the four safety columns for VCL are 0.89, 0.841, 1.000 and 0.86, a mean of about 0.90 (author-computed). None of them is 0.98.
- "Decreases compliance-refusal errors on JailbreakTrigger by 28 percent": JBB moves from 0.76 to 0.86, which is 10 points, or a 42 percent cut in error if you treat one minus the score as error (author-computed).

On Llama-3.1-8B (the paper's Table 6) the pattern repeats: XSTest goes from 0.56 to 0.89, with MMLU 0.66 to 0.65 and GSM8K 0.57 to 0.58.

The compute is small. The authors report about 4 hours per 1B fine-tune on A100-80G hardware, and three seeds (42, 100, 2025). The appendix says all tables now report mean and standard deviation, but the tables in this version show single values.

One thing may not transfer: the 1B model scores only 0.25 on BBH and 0.24 on CodexEval, so "no capability loss" is measured where there is little to lose. The loss is also evaluated on Llama alone.

## Critique

**What is strong:** the data audit is cheap to reproduce, the eleven-point sweep beats a single before-and-after comparison, and the fix adds no inference cost.

**What is weak:** the loss sign contradicts the abstract, the geometry story rests on a third component with no eigenvalues or stability test, variance concentration is never reported as a result, and the figure labels conflict.

**The missing ablation** is the obvious control: train with the sign flipped, and with a term that changes residual geometry in an unrelated way (for example a plain norm penalty on the same window). If all of them lift XSTest similarly, the gain is about perturbing the middle layers during SFT, not about variance concentration. A second missing baseline is data-side: diversify the refusal completions and see whether the gap closes.

**What would change my mind:** released code showing which sign was trained, plus a table of top-$k$ variance share before and after VCL at a safety share of 0.4, moving in the direction the abstract claims, and XSTest tracked across several values of $\gamma$. With that, I would accept the geometric account. Without it, I read the paper as a promising regularizer with an unverified explanation.

One alternative explanation to keep in mind is that refusal is carried largely by a low-dimensional direction, which the paper's vector-ablation baseline exploits. Two related posts on this site: [safety alignment should be more than a few tokens deep](/blog/paper-reading/ai-interpretability/safety-alignment-should-be-made-more-than-just-a-few-tokens-deep), another account of how shallow refusal training can be, and [CODA on over-refusal and jailbreaks](/blog/paper-reading/ai-safety/coda-mitigating-over-refusal-and-jailbreaks-in-large-language-models-via-codeboo), which attacks the same trade-off from a different side.

## What to take away

Audit the diversity of your refusal completions, sweep the safety share, and if you try VCL, print the top-$k$ variance share during training to see which way it moves.

## References

- Quan Liu, Han Zhou, Wenquan Wu, Hua Wu, Sen Su. *Residual Stream Analysis of Overfitting And Structural Disruptions.* NeurIPS 2025. [arXiv:2603.13318](https://arxiv.org/abs/2603.13318)
- Venue page: [NeurIPS 2025 poster 118497](https://neurips.cc/virtual/2025/poster/118497)
- Code link printed in the paper: [anonymous.4open.science/r/CodeForPaper-3454](https://anonymous.4open.science/r/CodeForPaper-3454)
- On this site: [belief state geometry in the residual stream](/blog/paper-reading/ai-interpretability/transformers-represent-belief-state-geometry-in-their-residual-stream) and [shallow safety alignment](/blog/paper-reading/ai-interpretability/safety-alignment-should-be-made-more-than-just-a-few-tokens-deep)
