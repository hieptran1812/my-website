---
title: "Task-Oriented Information Removal: Few-Shot Demonstrations as a Filter on the Query"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How an ICLR 2026 paper reads in-context learning as deletion: a low-rank filter, two geometry metrics, and Denoising Heads whose removal collapses accuracy when the answer is missing from the prompt."
tags: ["paper-reading", "iclr-2026", "mechanistic-interpretability", "in-context-learning", "attention-heads", "induction-heads", "ablation", "low-rank-filter"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Mechanism of Task-oriented Information Removal in In-context Learning"
  authors: "Hakaze Cho, Haolin Yang, Gouki Minegishi, Naoya Inoue"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2509.21012"
---

> [!tldr]
> - **Claim.** Without demonstrations, a model encodes the query with information for many possible tasks at once. Few-shot demonstrations delete the irrelevant part so that the intended task can surface.
> - **Method.** Train a low-rank filter into the zero-shot residual stream, then check whether ordinary few-shot hidden states drift toward that same filter's subspace. Finally, find and ablate the attention heads that do the drifting, which the authors call **Denoising Heads**.
> - **Sharpest result.** On Llama 3.2-1B, when the correct label never appears in the demonstrations, removing Denoising Heads drops average accuracy from 14.54% to 1.06%, against 10.65% for the same number of random heads.
> - **Where it is weaker.** The near-total collapse holds on one model of five. The filter is a trained adapter, so its success is weaker evidence for "removal" than it looks. Several tables in the appendix do not agree with each other.

This post is based on the arXiv version [2509.21012v4](https://arxiv.org/abs/2509.21012), which the authors mark as the ICLR 2026 camera-ready. The venue PDF on OpenReview sat behind a bot check, so every number below comes from that arXiv file.

## The puzzle: what does a demonstration add?

Take the paper's running example. You give a language model the string `Donald Trump, label:` and nothing else. The model is not confused about who is being named, but it has no idea which question you are asking.

The paper's Figure 2 shows the zero-shot output logits for that prompt. "President" sits on top, with "Republican", "American", "Human" and "Male" further down. None is wrong, and only one is what you wanted.

Now prepend `Joe Biden → Male`, `F. Nightingale → Female` and a third pair. The answer becomes "Male". The usual description is that the model "learned the task" or "copied a label".

The authors propose a third description. The hidden state of the query already contained "male". It also contained "president", "human" and more, on different directions. The demonstrations **removed the other directions**, and what survived became the answer.

![Framework overview from Cho et al. (2025): a zero-shot query holds several label directions, demonstrations filter them to the Task-Verbalization Subspace, and a trained low-rank filter recovers that subspace explicitly (paper Figure 1)](/imgs/blogs/mechanism-of-task-oriented-information-removal-in-in-context-learning-fig1.webp)

## Background: the three words you need

**In-context learning (ICL)** means a model performs a task from examples placed in its prompt, with no weight updates. The prompt is $k$ input and label pairs followed by a query $x_q$, and the model predicts $y_q$.

**Residual stream** is the running vector that each transformer layer reads from and adds to. The paper calls the query's vector at its last token $h_q^l \in \mathbb{R}^d$, where $l$ is the layer and $d$ is the hidden width (2048 for Llama 3.2-1B).

**Induction head** is an attention head that does prefix matching and copying. Given a sequence shaped like `A B ... A`, it looks at what followed the earlier `A` and pushes `B` toward the output. In a few-shot prompt, the earlier `A` is the `label:` position of a demonstration and `B` is its label. For the longer story of how such heads form, this site covers [how data diversity decides between a shortcut and an induction head](/blog/paper-reading/ai-interpretability/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in).

The induction account has a known hole. A head that copies labels from context cannot produce a label that is not in context. The paper calls that case the **unseen label scenario**: every demonstration carries some other label than the query's correct one.

Accuracy there drops a lot but does not reach zero. On Llama 3.2-1B it averages 14.53% across six classification datasets (the paper's Table 6), against 0.98% for zero-shot. Something other than copying is doing work, and that gap is what the paper goes after.

### The experimental setup in one table

| Ingredient | What the paper uses |
| --- | --- |
| Models | Llama 3.2-1B, Llama 3-8B, a Llama 3-13B Instruct checkpoint, Qwen 2.5-3B, Qwen 2.5-3B Instruct, Qwen 2.5-7B |
| Classification data | SST-2, SST-5, MR, FP, AGNews, Subjective |
| Other data | country-capitals, people-profession, opus-100 translation |
| Scoring | greedy decoding with exact match over the whole vocabulary |
| Default | Llama 3.2-1B on SST-2 unless stated |

Scoring is strict: the model must emit the exact label word, so zero-shot accuracy can sit near zero on a two-class task where guessing would give about half.

## Technique 1: find the subspace by forcing the model through it

**The problem.** The hypothesis says a subspace inside $h_q^l$ carries the task-relevant information. Nobody knows which subspace. Probing for it with a classifier would only show that the information is readable, not that the rest is harmful.

**The analogy.** Think of a radio receiving ten stations at once. You cannot tell which frequency holds your programme by looking at the noise. You can insert a narrow band-pass filter, turn the knob until the programme is clear, and then read the knob.

**The mechanism.** The authors insert two linear layers into the residual stream of the last token at layer $l$. The first, $W_{enc} \in \mathbb{R}^{d \times r}$, squeezes the vector down to $r$ numbers. The second, $W_{dec} \in \mathbb{R}^{r \times d}$, expands it back. Everything else in the model stays frozen:

$$
\tilde{h}_q^{l} = h_q^{l} \, W_{enc} W_{dec}, \qquad W_{enc} W_{dec} \in \mathbb{R}^{d \times d}, \quad \text{rank} \le r .
$$

Because $r$ is much smaller than $d$, the product can keep at most $r$ directions of the input. Everything orthogonal to the encoder's rows is destroyed.

Two details keep the attribution clean. The last token is cut off from attending to earlier tokens after layer $l$, so it cannot re-read the query and restore what the filter deleted. The filter is then trained on zero-shot prompts only, with the correct label as target.

The training recipe (Appendix A.2) is small: 2048 zero-shot examples, Adam at a learning rate of $10^{-4}$, an effective batch of 32, four epochs, and a 512-example held-out test set. The encoder has a bias term and the decoder does not.

The authors call the recovered object the **Task-Verbalization Subspace (TVS)**. "Task" because it keeps task content, and "verbalization" because it also fixes which words express the answer.

**What happens.** The plot below shows accuracy against the injection layer, one line per maximum rank $r$.

![Filter-injection accuracy by injected layer and rank on SST-2 with Llama 3.2-1B; the dashed line is zero-shot accuracy (paper Figure 3)](/imgs/blogs/mechanism-of-task-oriented-information-removal-in-in-context-learning-fig2.webp)

The dashed line near the floor is the unmodified zero-shot model, at 4.49% on SST-2 (Table 6). Reading the plot approximately, filters with rank 16 and above reach the high 80s in percent from the middle layers on. Rank 2 already helps at many layers, though it swings widely from one layer to the next.

The introduction says filters keeping only 0.7% of dimensions lift accuracy from near zero to a useful level. A rank of 16 out of 2048 is 0.8% (my arithmetic), which is the scale in question.

**Is the filter really deleting anything?** A low-rank map could in principle keep the directions that hold nearly all the variance, which would delete very little. The authors check this two ways. They bound the retained covariance by the top $r$ principal components, and they measure how much of the encoder's directions fall inside the top 64 principal components. The norm ratios stay low, so the filter is not simply keeping the loudest directions.

**The encoder and decoder do different jobs.** The authors first train both halves on SST-2 with the labels "positive" and "negative". Then they ask the model to answer "A" or "B" instead, freezing one half and fine-tuning the other.

| Part retrained | Accuracy with new symbols |
| --- | --- |
| Both (the original filter, as reported) | 0.88 |
| Only $W_{enc}$ | 0.00 |
| Only $W_{dec}$ | 0.84 |

The encoder pulls out the sentiment content, and that content does not depend on the answer words. The decoder turns it into specific output tokens. This split is the cleanest small experiment in the paper.

## Technique 2: two numbers that track removal during ordinary ICL

The filter is something the researchers built. The real question is whether the model, with no filter inserted, does anything similar when you give it demonstrations.

To answer it, the paper collects the last-token hidden states of many prompts into a point cloud $H^{l,k}$, for layer $l$ and $k$ demonstrations. It uses 1024 states per measurement (two demonstration draws for each of 512 test queries). Then it reads two numbers off the cloud.

**Eccentricity** is the share of the cloud's variance on its first principal direction:

$$
\text{Ecc}(H) = \frac{\lambda_1}{\sum_{j} \lambda_j},
$$

where $\lambda_1 \ge \lambda_2 \ge \dots$ are the eigenvalues of the covariance matrix of $H$. A higher value means the cloud is more needle-like. It measures **how much** has been squeezed out, without saying whether the right thing survived.

**Covariance flux** asks whether what survived is task information. Pass every state through the trained filter and compare covariances:

$$
\text{Flux}(H) = \frac{\left\lVert \mathrm{Cov}\left[H W_{enc} W_{dec}\right] \right\rVert_{*}}{\left\lVert \mathrm{Cov}\left[H\right] \right\rVert_{*}} .
$$

Here $\lVert \cdot \rVert_{*}$ is the nuclear norm, the sum of singular values. For a covariance matrix that is just the total variance. So the flux is "variance that survives the task filter" divided by "variance you started with". The filter used here has $r = 8$ and was trained at the same layer.

**A toy example.** These numbers are mine, chosen to make the behaviour visible. Put the task on the horizontal axis and everything else on the vertical axis. Let the filter keep the horizontal axis exactly.

![Toy point clouds showing eccentricity falling then rising while covariance flux only rises as off-task variance shrinks](/imgs/blogs/mechanism-of-task-oriented-information-removal-in-in-context-learning-1.webp)

In the first panel the task variance is 1 and the other variance is 4. The first principal direction is the vertical, off-task one, so eccentricity is $4/5 = 0.80$ while flux is $1/5 = 0.20$.

In the second panel the off-task variance has shrunk to 1. The cloud is round, eccentricity falls to 0.50, and flux rises to 0.50. In the third it has shrunk to 0.25. Now the task axis is the long one, eccentricity climbs back to $1/1.25 = 0.80$, and flux reaches 0.80.

This is why the two numbers are needed together. Eccentricity can go **down** during real removal if the thing being removed was the dominant direction. The paper reports exactly this dip-then-rise shape on SST-2 and explains it the same way in Appendix C.

**Why covariance at all?** Appendix G shows that for a Gaussian, each principal direction contributes $\log \lambda_i$ to the entropy:

$$
h(X) = \frac{r}{2}\left(\log 2\pi + 1\right) + \frac{1}{2}\sum_{i=1}^{r} \log \lambda_i ,
$$

so shrinking variance on a direction lowers its information. It justifies the metric under a Gaussian assumption, not for real hidden states.

### What the curves show

![Open-end accuracy, eccentricity and covariance flux against the number of demonstrations, one line per layer, Llama 3.2-1B on SST-2 (paper Figure 4)](/imgs/blogs/mechanism-of-task-oriented-information-removal-in-in-context-learning-fig3.webp)

Accuracy (left) saturates within a few dozen demonstrations. In the middle panel, late-layer eccentricity rises with $k$, to a maximum of around 60%. Early layers stay roughly flat.

The right panel is covariance flux. In the later layers it rises with $k$ and levels off at about the same point as accuracy. The authors note that the two curves differ in shape, which they put down to accuracy being a nonlinear metric.

The paper also compares demonstrations against instructions and against corrupted labels:

| Condition | Removal signature reported | Llama 3.2-1B average accuracy |
| --- | --- | --- |
| Zero-shot | baseline | 0.98% |
| Zero-shot with instruction | close to baseline | 13.31% |
| Instruction naming the label set | close to baseline | 24.09% |
| 8-shot, random labels | weaker than normal | 64.31% |
| 8-shot, unseen labels | **stronger** than normal | 14.53% |
| 8-shot, normal | strong | 71.03% |

Two rows deserve a pause. Instructions raise accuracy from about 1% to 24% while barely moving either metric, so instructions work through some other route. Unseen labels show more removal and far less accuracy.

The authors' explanation for the second is that a smaller visible label set specifies a narrower task, so more gets classified as redundant. That is plausible. It also means eccentricity alone does not predict performance, and the claim "removal improves output" holds only when the right thing is kept.

## Technique 3: find the heads that do the removing

**The problem.** A rising curve could be a side effect of accuracy rather than its cause. Neither metric can be turned up or down directly. Attention heads can.

**The mechanism.** For each head, zero its output, recompute the hidden states after that layer, and recompute both metrics. A head whose removal lowers covariance flux sharply was helping to keep the states on the task subspace. The paper labels those **Denoising Heads (DH)**. Heads whose removal raises the flux are **anti-Denoising Heads**.

Note the thresholds, which differ by experiment. The head-count plot uses a relative change of 3.5% in either direction. The accuracy ablation removes every head with a change below minus 5%. Appendix E reports that the gap persists for thresholds from minus 0.2 to 0.

Heads of both signs appear in almost every layer. Denoising heads only outnumber anti-denoising heads in the middle and late layers, which is where the metrics moved.

### They are not induction heads

For each head, the paper measures induction strength as the total attention from the last token to the label tokens. It plots that as bubble size, with the flux change as colour.

![Induction strength as bubble size and covariance-flux change under ablation as colour, per layer and head of Llama 3.2-1B (paper Figure 9)](/imgs/blogs/mechanism-of-task-oriented-information-removal-in-in-context-learning-fig4.webp)

Large bubbles are mostly white, meaning strong label-attending heads change the flux little when removed. The two sets rarely overlap, although they live in similar layers.

### They read the query, not the labels

Layer 9, Head 15 of Llama 3.2-1B is the showcase. The figure below is its attention map on an 8-shot SST-2 prompt, with dotted lines marking label positions.

![Attention map of Layer 9 Head 15 on an 8-shot prompt; white dotted lines mark the label tokens (paper Figure 10)](/imgs/blogs/mechanism-of-task-oriented-information-removal-in-in-context-learning-fig5.webp)

The attention runs along the diagonal, so each position mostly looks nearby. Ignoring the attention sink on the first token, the last token attends almost only to the query words. The demonstrations are not where this head is looking.

![Contrast of an induction head attending to demonstration label tokens with a Denoising Head attending only to the query tokens](/imgs/blogs/mechanism-of-task-oriented-information-removal-in-in-context-learning-2.webp)

This looks paradoxical: the removal is caused by the demonstrations, yet the head does not attend to them. The authors' reading is that demonstrations have already changed the last token's state through earlier layers. The head then uses that state as its query, through $W_Q^{\top} W_K$, to pick which query tokens to re-read.

So the demonstrations set the criterion and the head applies it locally. Appendix D supports this with cases where the head concentrates on sentiment-bearing words in the query. The paper itself calls this a prototype mechanism that needs more validation.

### Shared or task-specific?

The paper detects heads separately on each of the six datasets and counts overlaps (its Figure 11). Each dataset yields 47 heads, and pairs share between 6 and 18 of them.

For scale, two random sets of 47 drawn from 512 heads would share about 4.3 on average (my calculation). So the overlap is above chance, while most heads remain dataset-specific. The authors describe this as a mix of in-context learning and in-weight learning: latent abilities acquired in pretraining, switched on by demonstrations.

One inconsistency here: the text says the overlap analysis uses $K = 1\%$. One percent of 512 heads is about 5, not the 47 on the figure's diagonal. My guess is that $K$ is a threshold on the flux change rather than a fraction of heads, but the paper does not say so.

## The causal test: take the heads out

Now the ablation. Zero every detected Denoising Head during normal inference and measure accuracy. As a control, zero the same number of randomly chosen heads per layer. The three demonstration settings are random sampling, seen label (at least one demonstration shares the query's label) and unseen label.

The unseen-label column is where the story is, so I plotted it from the paper's Table 2.

![Unseen-label accuracy for five models: intact, random heads removed, and Denoising Heads removed](/imgs/blogs/mechanism-of-task-oriented-information-removal-in-in-context-learning-3.webp)

| Model | Intact | Random heads removed | DHs removed | p-value |
| --- | --- | --- | --- | --- |
| Llama 3.2-1B | 14.54 | 10.65 (sd 4.65) | 1.06 | 0.02 |
| Llama 3-8B | 21.66 | 18.94 (sd 3.98) | 7.52 | 0.002 |
| Qwen 2.5-3B | 23.49 | 26.82 (sd 3.82) | 11.59 | 0.00003 |
| Qwen 2.5-3B Instruct | 48.70 | 46.32 (sd 4.52) | 37.51 | 0.02 |
| Llama 3-13B Instruct (SST-2 only) | 29.59 | 32.13 (sd 4.89) | 10.35 | 0.000004 |

The p-values are consistent with a one-sided normal tail: the gap between random and targeted ablation, divided by the random-ablation standard deviation. For the first row that is $(10.65 - 1.06)/4.65 = 2.06$, which gives 0.02 (my check).

Targeted ablation does more damage than random ablation on all five models.

The size is not the same. The abstract and conclusion speak of accuracy dropping to nearly zero. That describes Llama 3.2-1B. The other four keep between 7.52% and 37.51%.

In the settings where the label is available, the effect is real but smaller. On Llama 3.2-1B with random demonstrations, accuracy goes from 71.02 to 55.04, against 67.29 for random heads. Induction heads can still copy, which is what you would expect from two mechanisms working side by side. On Qwen 2.5-3B Instruct the random-demonstration p-value is 0.18 and the seen-label one is 0.25, so there the effect is not distinguishable from random ablation.

Larger models were only partly scanned because of compute: for example 7 of 32 layers on Llama 3-8B and 18 of 36 on Qwen 2.5-3B. The authors say the detected sets are therefore incomplete.

### Turning the heads up

If the heads help, amplifying them might help more. The paper multiplies their outputs by $(1 + \lambda)$ on 8-shot inputs.

![Accuracy against the amplification factor on detected heads, for true and random demonstration labels (paper Figure 14)](/imgs/blogs/mechanism-of-task-oriented-information-removal-in-in-context-learning-fig6.webp)

Reading the curves approximately: with true labels, accuracy moves from about 87% to about 89% at small $\lambda$. With random labels it moves from about 77% to about 85% around $\lambda$ between 0.5 and 1. The larger gain under noisy labels fits the earlier finding that removal is weaker there.

The paper says moderate amplification consistently increases accuracy, and "moderate" is carrying weight. Near $\lambda = 2$ both curves fall back to or below their starting points. This is one model and one dataset, and I found no mention of a separate split for choosing $\lambda$.

## Where removal should not happen, and does not

A good account of a mechanism predicts its own absence somewhere. This one does.

Classification squeezes a huge space of inputs into a few labels, so information must be thrown away. A one-to-one mapping such as country to capital throws nothing away: given "Tokyo" you can recover "Japan".

The authors rerun the filter injection on country-capitals and find that no filter, at any dimension, gets the loss below the zero-shot baseline. On people-profession, where many names map to one profession, low-rank filters do beat zero-shot. The eccentricity curves agree: a clear removal trend for people-profession, none for country-capitals.

So the mechanism is about many-to-one tasks, not ICL in general. Translation also shows a removal trend, which the paper attributes to non-target output languages being discarded, but no linear filter could be fitted there to check what was kept.

## Critique

**What is strong.** The design moves from existence, to natural occurrence, to causal intervention. The random-head control is matched per layer, the unseen-label setting switches the copy mechanism off, and the bijective failure case is a real boundary.

**The filter is a trained adapter.** It is supervised on labels, has a bias term, and its decoder can point straight at label unembeddings. A small trained bottleneck that fixes zero-shot accuracy is what you would also expect from a low-rank fine-tuning method, whether or not "removing noise" is the right description. The controls show it discards variance. They do not show that discarding is why it works.

**The flux is a ratio, not a proportion.** $W_{enc} W_{dec}$ is a learned matrix, not an orthogonal projector, so it can rescale the directions it keeps. Nothing in the definition bounds the value by 1. Comparisons within one layer use the same filter and are sound. Comparisons across layers compare different filters with possibly different gains.

**Selection and evaluation may share data.** Heads are picked by their effect on metrics computed from the 512-example test set, and the paper does not describe a separate split for the accuracy ablation. The metric is not accuracy itself, which limits the leak, but a held-out split would remove the question.

**The appendix has errors.** In Table 6, the Qwen 2.5-3B Instruct average row repeats the Qwen 2.5-3B row. From the per-dataset numbers, the Instruct averages should be 24.25, 28.38, 53.52, 77.24, 48.70 and 65.55, which the paper prints (to rounding) in the Qwen 2.5-7B row. My recomputed 7B averages are 19.76, 5.96, 41.21, 74.42, 33.38 and 57.29.

In Table 7, Llama 3.2-1B with seen labels, random-head ablation **raises** Subjective accuracy from 61.52 to 81.30 and SST-5 from 48.63 to 61.79. Removing random heads should not usually help that much, so those entries may be mixed up. The headline claims do not rest on them.

**Smaller points.** Zero-shot accuracy is "near zero" on average for Llama 3.2-1B, but not everywhere: Qwen 2.5-3B Instruct gets 56.05% on SST-2.

**The missing ablation.** Ablate the Denoising Heads and then insert the trained filter at a later layer in the same few-shot run. If removal is what those heads contribute, the filter should restore most of the lost accuracy. If it does not, the heads are doing something the filter cannot stand in for.

**What would change my mind.** If a control set of heads, matched to the Denoising Heads on output norm or on how much ablating them perturbs the hidden state, collapsed unseen-label accuracy just as much, I would read the result as "these are large, important heads" rather than "these heads remove information". Uniform random sampling does not rule that out.

## How it fits with other accounts

Task-vector work finds a hidden-state direction that summarises the task. This paper offers a complement: demonstrations may act less by adding a vector than by stripping what competes with it. For head-level method, [Causal Head Gating](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in) learns gates over all heads at once, which would address the authors' stated limit that one-head, one-layer ablation is costly and probably misses heads. On the steering side, [sparse-autoencoder-guided steering for ICL](/blog/paper-reading/ai-interpretability/toward-efficient-sparse-autoencoder-guided-steering-for-improved-in-context) works on the same few-shot setting from features rather than subspaces.

## What to take away

Treat zero-shot failure as a selection problem first, since the information is often already there. When measuring compression in hidden states, pair a magnitude metric with a correctness metric. And quote the collapse-to-zero result with its model attached: Llama 3.2-1B.

## References

- Hakaze Cho, Haolin Yang, Gouki Minegishi, Naoya Inoue. *Mechanism of Task-oriented Information Removal in In-context Learning.* ICLR 2026. [arXiv:2509.21012](https://arxiv.org/abs/2509.21012) (v4 used here). [ICLR poster page](https://iclr.cc/virtual/2026/poster/10009168).
- [From Shortcut to Induction Head](/blog/paper-reading/ai-interpretability/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in), on how induction heads form.
- [Causal Head Gating](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in), on assigning causal roles to attention heads.
- [Sparse-autoencoder-guided steering for in-context learning](/blog/paper-reading/ai-interpretability/toward-efficient-sparse-autoencoder-guided-steering-for-improved-in-context).
