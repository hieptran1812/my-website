---
title: "Task Vectors, Learned Not Extracted: Performance Gains and Mechanistic Insights"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Train one vector by gradient descent, add it to a frozen LLM, and use it to probe how task vectors act: attention OV circuits, a linear map, and a rotation that fades with depth."
tags: ["paper-reading", "ai-interpretability", "mechanistic-interpretability", "task-vectors", "in-context-learning", "activation-steering", "attention-heads", "logit-lens", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Task Vectors, Learned Not Extracted: Performance Gains and Mechanistic Insights"
  authors: "Haolin Yang, Hakaze Cho, Kaize Ding, Naoya Inoue"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2509.24169"
---

> [!tldr]
> - **The move:** stop extracting task vectors from in-context learning (ICL) activations. Train one vector by gradient descent, with the model frozen, and add it to a hidden state.
> - **The performance claim:** on Llama3.1-8B this learned task vector (LTV) reaches 83.49% average accuracy at the middle layer, against 37.80% and 37.30% for the two extraction baselines.
> - **The mechanism claim:** later attention heads read the vector through their OV circuits, the path from injection to output is close to linear, and the needed rotation shrinks with depth.
> - **Where it is weaker than it reads:** the OV-circuit reconstruction that recovers 52% on the main-text model recovers 4% or less on three of the other seven models.

A **task vector** is a single vector that stands in for a whole set of in-context demonstrations. Show a model eight reviews with sentiment labels, take something from its activations, add it to a ninth review that has no demonstrations, and the model often behaves as if it had seen all eight.

The usual recipe extracts that vector from the ICL run. Yang, Cho, Ding and Inoue ask a blunter question: if all we want is a vector that does the job, why not optimize it directly? The second half of the paper then uses the optimized vector as a probe for how the model consumes it.

I read the arXiv version 3 (dated 30 April 2026), which carries the ICLR 2026 header. All page, figure and table numbers below refer to it.

## The two extraction baselines and what is wrong with them

Start with the object being replaced. A transformer keeps one hidden state per token and adds to it layer by layer. At layer $l$, the last token's state receives the outputs of every attention head and then the output of the MLP.

The prediction is read from the last token's state at the final layer $L$, multiplied by the **unembedding matrix** $W_U$, which turns a $d$-dimensional vector into one score per vocabulary word. Change that last state, at any depth, and you can change the prediction.

The paper compares against two ways of building a vector $\theta$ to add there:

| Method | How $\theta$ is built | Known weakness, per the paper |
| --- | --- | --- |
| Vanilla TV (after Hendel et al., 2023) | ICL last-token state minus zero-shot state at layer $l$ | Low accuracy, very sensitive to the choice of $l$ |
| Function vector, FV (after Todd et al., 2024) | Sum of outputs of selected attention heads on ICL prompts | Needs a head set chosen by one-at-a-time ablation |
| Learned task vector, LTV (this paper) | Gradient descent on the correct label | Needs labelled training data |

Both extraction methods are capped by the quality of the model's own ICL representation. If the eight demonstrations produce a muddy state, the vector copied out of it is muddy too. The last row of that table lists the price the new method pays, and I return to it in the critique.

## Technique 1: training the task vector

**The problem.** We want the best possible single-vector intervention for a task, not whatever happens to fall out of one ICL run.

**The analogy.** Extraction is like photographing a locksmith's key and cutting a copy from the photo. Training is like filing a blank key against the lock until it turns.

**The mechanism.** Freeze every model weight. Create one vector $\theta$ of the model's hidden size. Run a zero-shot prompt, add $\theta$ to the chosen hidden state, and push the correct label's probability up by updating $\theta$ only.

![Training a learned task vector: a frozen model, one vector added to the last token at the middle layer, and a gradient that updates only that vector](/imgs/blogs/task-vectors-learned-not-extracted-performance-gains-and-mechanistic-insights-1.webp)

*The inset sizes (about 8 billion frozen weights, a 4,096-number vector) are Llama3.1-8B facts that I supply; the paper states only that the vector has $d$ parameters.*

**The math.** The objective is the negative log likelihood of the right answer:

$$
\theta^\star = \arg\min_{\theta} \; -\log p\left(y_q \mid x_q, \theta, \mathbb{L}, \mathbb{P}\right)
$$

Here $x_q$ is the zero-shot query and $y_q$ its correct label. $\mathbb{L}$ is the set of layers that receive the injection and $\mathbb{P}$ the set of token positions. The standard setting is one layer and the last position, written $\mathbb{P} = \{-1\}$.

The optimizer is AdamW with learning rate 0.001 and weight decay 0.01. Each epoch samples 100 training examples, training runs for at most 10 epochs, and it stops early after two epochs without validation improvement. So a vector sees at most about 1,000 labelled examples.

**When it fails.** The vector is only as general as its training signal. It has no reason to encode "the task" beyond whatever raises those label probabilities.

## Does the learned vector actually do better

The headline sweep injects each method's vector at one layer at a time, then averages accuracy over seven datasets: Capital, Capitalize, Antonym, SST-2, TREC, SNLI and RTE.

![Figure 2 from Yang et al. (2026): dataset-average accuracy of Vanilla TV, FV and LTV by injection layer on Llama3.1-8B, with ICL and zero-shot reference lines](/imgs/blogs/task-vectors-learned-not-extracted-performance-gains-and-mechanistic-insights-fig1.webp)

*Figure 2 of the paper. The green curve sits above the in-context accuracy line at early layers and is still above 50% at layer 30.*

Two things stand out. The learned vector beats both baselines at every layer. It also keeps working late in the network, where the extracted vectors collapse. That second point argues against the reading that there is a depth beyond which the model can no longer use an injected task vector.

On SST-2 the authors also find that one vector (92.89%) edges out prefix tuning (85.67%) and rank-1 LoRA (91.63%) at similar parameter budgets. That is one dataset and one model.

### Where the vector can go

Existing work injects at one layer and at the last token. The paper trains a separate vector for each new configuration and compares on Llama3.1-8B:

| Setting | Vanilla TV | FV | LTV |
| --- | --- | --- | --- |
| Baseline (layer 16, last token) | 37.80% | 37.30% | 83.49% |
| Fourth token only | 2.16% | 2.68% | 78.39% |
| Last five tokens | 17.97% | 31.88% | 86.43% |
| Every fourth layer | 19.18% | 6.05% | 82.44% |
| Every fourth layer and last five tokens | 18.15% | 0.38% | 51.39% |
| Added on top of 8-shot ICL prompts | 56.12% | 74.78% | 84.61% |

The learned vector works from the fourth token, which is nowhere near the output position. It also adds a few points on top of ICL itself, where the text puts the plain ICL baseline at slightly under 80%.

The comparison is not symmetric. The LTV is trained for each exact configuration. The extracted vectors are built from the usual ICL activations and then moved somewhere they were not designed for.

One table in the appendix does not line up with this one. The layer-stride ablation (Table 15) reports 86.43% for a stride of four with last-token injection. In the main table above, 86.43% is the "last five tokens" number, and the stride-four number is 82.44%. One of the two tables likely has a copied cell.

### A generation task, and a claim that overreaches

The Myopic dataset asks questions such as "a small reward now, or a bigger one later". The goal is to steer the model toward the short-sighted answer in free text. ChatGPT-5 rates each response out of 10. On Llama3.1-8B the learned vector scores 8.02, ICL 7.78, Vanilla TV 5.24 and FV 4.44.

The appendix says LTVs outperform both baselines "as well as ICL across models". The first half holds. The second half does not, going by the appendix's own plots.

![Myopic ratings for the learned vector against 8-shot ICL across eight models, showing three models where ICL scores higher](/imgs/blogs/task-vectors-learned-not-extracted-performance-gains-and-mechanistic-insights-4.webp)

By my reading of Figure 3 and Figures 18 to 24, ICL is higher on Llama2-13B (7.32 against 6.78), Llama3-70B (8.02 against 7.76) and Qwen2.5-32B (8.14 against 8.00). The standard deviations are around 4 points, so most of these gaps in either direction are small against the spread.

A similar softening applies to accuracy. Table 7 reports Qwen2.5-32B at 85.44% for ICL and 75.59% with the learned vector.

### What the vector knows, and what it does not

Train five middle-layer vectors per task and compare them by cosine similarity. Vectors for the same task cluster, and vectors for different tasks mostly do not. The exception is SNLI and RTE, which share the labels "true" and "false".

A transfer test confirms the reading. The SNLI vector scores 46.21% on RTE and 0.00% on SST-2, TREC and Antonym. It carries something close to "push toward these label words", with little that transfers beyond them.

Vectors do compose. Add the English-to-French vector to the masculine-to-feminine vector and the sum does well on English masculine to French feminine, above both zero-shot and ICL.

## Technique 2: reading the vector through OV circuits

**The problem.** We know the vector works. Which part of the network turns it into a prediction?

**The analogy.** Think of the residual stream as a shared whiteboard. The injected vector is a note written on it. Each later attention head is a reader that copies some transformed version of what it reads back onto the board.

**The mechanism.** A head has two halves. The **QK circuit** decides how much to look at each token. The **OV circuit** (output times value matrices) decides what gets written when it looks. If $\theta$ is added to the last token's state, a later head's output at that token gains one extra term.

**The math.** With $c_{N,N}^{l,k}$ the attention weight from the last token $N$ to itself in head $k$ of layer $l$, and $W_{O,k}^{l}, W_{V,k}^{l}$ the head's output and value matrices:

$$
a_{N,k}^{l\,\prime} = \sum_{j=1}^{N-1} c_{j,N}^{l,k}\, W_{O,k}^{l\top} W_{V,k}^{l}\, h_j^{l-1} \;+\; c_{N,N}^{l,k}\, W_{O,k}^{l\top} W_{V,k}^{l} \left(h_N^{l-1} + \theta\right)
$$

The new part is $c_{N,N}^{l,k}\, W_{O,k}^{l\top} W_{V,k}^{l}\, \theta$. Dropping the scalar weight and summing over every head after the injection point gives an aggregate vector:

$$
\hat{\theta}_{OV} = \sum_{(l',k'):\; l' \geq l+1} W_{O,k'}^{l'\top} W_{V,k'}^{l'}\, \theta
$$

The test is to rescale $\hat{\theta}_{OV}$ to the norm of $\theta$, inject it where $\theta$ was, and also add the original $\theta$ back at the final layer. If accuracy returns, the heads' OV circuits carry much of the effect.

**Worked example.** Let $\theta = (2, 0)$ and let one head have OV matrix with rows $(0.5, 0)$ and $(1.5, 0.2)$. Then OV times $\theta$ is $(1, 3)$. With an attention weight of 0.4 the head writes $(0.4, 1.2)$, a direction quite unlike the one it read. These are invented numbers.

**What the approximation throws away.** It drops the attention weights, so a head that barely attends to the last token counts as much as one that does. It drops layer norm. And it sums transformations from many depths into one vector injected early. The authors tried the layer-by-layer variant and report it did worse, which they attribute to hidden-state scale differing across layers.

![Figure 6 from Yang et al. (2026): accuracy of the learned vector, its OV reconstruction and zero-shot, and accuracy after ablating key or random heads](/imgs/blogs/task-vectors-learned-not-extracted-performance-gains-and-mechanistic-insights-fig2.webp)

*Figure 6 of the paper, Llama3.1-8B. Reconstruction reaches 52% against 83% for the trained vector. Zero-shot is 0%.*

On this model the reconstruction recovers most of the gain. A separate MLP-based reconstruction reaches 23.37%, and adding it to the OV version gives 51.71% against 52.05% without it. So whatever the MLP path carries is already covered.

### The same experiment on the other seven models

The appendix repeats it, and the picture changes a lot.

![Accuracy recovered by the OV reconstruction on eight models, next to the trained vector and zero-shot accuracy](/imgs/blogs/task-vectors-learned-not-extracted-performance-gains-and-mechanistic-insights-2.webp)

Define the recovered fraction as reconstruction minus zero-shot, divided by trained vector minus zero-shot. From the values printed in Figures 6 and 32 to 38, I get the following. These fractions are my computation, not the paper's.

| Model | Trained | OV rebuild | Zero-shot | Fraction recovered |
| --- | --- | --- | --- | --- |
| Llama3.1-8B | 83 | 52 | 0 | 63% |
| Llama3-8B | 76 | 32 | 1 | 41% |
| Yi-34B | 81 | 34 | 15 | 29% |
| Llama3.2-3B | 79 | 16 | 0 | 20% |
| Qwen2.5-32B | 76 | 19 | 13 | 10% |
| Llama2-7B | 83 | 4 | 1 | 4% |
| Llama3-70B | 78 | 4 | 3 | 1% |
| Llama2-13B | 80 | 1 | 1 | 0% |

The median is about 15%, and the main text shows the best case. The appendix says openly that the method works for four models "but not for the other three", and it names Qwen2.5-32B among the successes although 19% against a 13% floor is thin.

A failed reconstruction does not show that OV circuits are unimportant on those models. It may only show that this one-shot sum is a poor proxy. It does mean the reconstruction cannot be cited as cross-model evidence for them.

## Technique 3: finding and ablating the key heads

**The problem.** Summing all heads says nothing about which ones matter.

**The mechanism.** With the vector injected, score each later head by how much the correct-label probability would change to first order if its output changed. Take the top 10% as key heads, set their outputs to zero, and compare against zeroing a random 10%.

**The math.** For head output $a_{N,k}^{l\,\prime}$ at the last position:

$$
s_{l,k} = \left| a_{N,k}^{l\,\prime} \right| \cdot \left| \frac{\partial\, p\left(y_q \mid x_q, \theta, \mathbb{L}, \mathbb{P}\right)}{\partial\, a_{N,k}^{l\,\prime}} \right|
$$

This is the standard first-order Taylor saliency used in pruning. A head scores high when it writes something large in a direction the loss cares about.

**Why it is convincing.** Zeroing key heads takes accuracy from 83% to 51%, while zeroing random heads leaves it at 78%. Unlike the reconstruction, this pattern holds on all eight models. Across the appendix, key-head ablation costs between 30 and 53 points and random ablation between 0 and 13. This is the sturdiest mechanistic result in the paper.

**Its limit.** Saliency is computed on the correct label, then ablation is measured on accuracy for that label. Selection and evaluation are closely tied. Zero ablation also removes a head's normal job, not only its reading of $\theta$, so a zero-shot or ICL ablation of the same heads would be a useful control. For why zeroing is a blunt instrument, see [optimal ablation for interpretability](/blog/paper-reading/ai-interpretability/optimal-ablation-for-interpretability).

![Figure 7 from Yang et al. (2026): key heads by layer, and attention weight over token positions for key versus random heads](/imgs/blogs/task-vectors-learned-not-extracted-performance-gains-and-mechanistic-insights-fig3.webp)

*Figure 7 of the paper. Key heads bunch just after the injection layer, with a smaller rise at the end.*

The key heads crowd the layers right after injection, about 22% of them in layer 17. They also spend less attention on the first token than random heads do, and more on the final positions. First-token attention is the **attention sink**, where a head with nothing to do parks its weight. A parked head cannot read a vector at the last position.

The U shape is less universal than the ablation. The appendix finds the late rise on four of the other seven models and not on Llama2-7B, Qwen2.5-32B or Yi-34B. For another route to assigning head roles, compare [causal head gating](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in).

## Technique 4: is the path from vector to output linear

**Early and late vectors behave differently.** The authors track three measures layer by layer on SST-2: logit-lens accuracy, the logit gap between the right and wrong label, and the cosine between the hidden state and the label unembeddings. A vector injected at layer 8 moves these only many layers later. A vector injected at layer 24 moves them at once.

Decoding the vectors directly through $W_U$ shows the same split. The early one yields tokens like "classical" and "brushes". The late one yields "positive" and "negative".

**The problem.** Between layer $l$ and layer $L$ sit many nonlinear blocks. Can their joint effect on $\theta$ be summarized by one matrix?

**The math.** Let $H^L$ be the final-layer states without injection and $H^{L'}_{(l)}$ the states when $\theta_l$ is added at layer $l$. The hypothesis is:

$$
1_n \left( W_{TV,(l)}\, \theta_l \right)^{\top} \approx H^{L'}_{(l)} - H^{L}
$$

Here $1_n$ is a column of ones over $n$ prompts and $W_{TV,(l)}$ is a $d \times d$ matrix to be fitted.

**A trap the authors avoid.** Fitting on the single clean vector gives a rank-one solution that can only hand $\theta_l$ back. So they fit on noisy copies $\theta_l + \lambda_i \epsilon_i$, with the noise scaled to half the norm of $\theta_l$. By my arithmetic, in high dimensions each copy then has a cosine of about 0.89 with the original.

**The test.** Pull the two label directions back through the fitted matrix, add them, rescale to the norm of $\theta_l$, and inject that proxy vector at layer $l$. A second matrix, fitted from layer-$l$ states to final states, is checked by decoding its output.

![Figure 9 from Yang et al. (2026): accuracy of the linearly reconstructed vector by layer, and logit-lens accuracy with a fitted linear map replacing the layer updates](/imgs/blogs/task-vectors-learned-not-extracted-performance-gains-and-mechanistic-insights-fig4.webp)

*Figure 9 of the paper. The proxy vector tracks the trained one at most layers and drops to near zero at layers 8 and 17.*

The paper calls these drops "a few exceptions". The overall match is good, and the fitted hidden-state map decodes far better than the raw intermediate states.

Be careful about what the first panel shows. The proxy vector is built from the label directions and the fitted matrix, not from $\theta_l$ itself. Success says the matrix's transpose finds a good steering direction. A more direct test would report how much variance $W_{TV,(l)}\theta_l$ explains in $H^{L'}_{(l)} - H^{L}$, and I did not find that number.

The appendix adds a reconstruction-error theorem, and the theorem has a gap as I read it. Its denominator contains $\lVert\theta_l\rVert^2 / 4d$ minus a sampling term of order $\lVert\theta_l\rVert^2 \sqrt{\log(2d/\delta)/n}$. For the first to dominate, $n$ must grow like $d^2$, while the stated sample condition asks only for order $d \log(2d/\delta)$.

## Technique 5: rotation fades, stretch takes over

**The problem.** If both early and late vectors reach the output through a linear map, why do they look so different?

**The math.** Any square matrix splits into a rotation and a stretch, the **polar decomposition**:

$$
W_{TV,(l)} = Q_{(l)}\, \Sigma_{(l)}
$$

$Q_{(l)}$ is orthonormal, so it turns vectors without changing length. $\Sigma_{(l)}$ is positive semidefinite, so it scales along fixed directions. The paper applies only $Q_{(l)}$ to $\theta_l$ and asks two things: does the result align better with the label unembeddings, and how far did it turn, measured by $\cos(\theta_l, Q_{(l)}\theta_l)$.

![Figure 10 from Yang et al. (2026): task alignment before and after rotation, decoded tokens of an early vector, and cosine between the vector and its rotation by layer](/imgs/blogs/task-vectors-learned-not-extracted-performance-gains-and-mechanistic-insights-fig5.webp)

*Figure 10 of the paper. After rotation, an early vector decodes to "positive, negative, adverse, favorable".*

This is the nicest result in the paper. The early vector that decoded to "classical" and "brushes" decodes to sentiment words once rotated. The junk tokens were not evidence that early vectors carry something else. They were written in coordinates the later layers had yet to turn.

![Two panels showing the angle between a learned vector and its fitted rotation, about ninety degrees early and still large late](/imgs/blogs/task-vectors-learned-not-extracted-performance-gains-and-mechanistic-insights-3.webp)

The trend in panel C is clear: the cosine rises with depth. The endpoint is less tidy than the caption's "approaches identity". Read off the plot, the cosine tops out around 0.6, which is still an angle of roughly 50 degrees.

Near the last layer there is almost no computation left, so I would expect a rotation close to the identity. A plausible explanation, which is mine and untested, is that the fit is poorly constrained. Weight decay plus a limited set of probe directions in a space of thousands of dimensions can leave $Q_{(l)}$ arbitrary where no probe looked.

## Reading the setup

The setup matters for reading all of these. Models above 10B parameters run at 4-bit precision, smaller ones at half precision. Demonstrations are sampled at random. The high-level analysis uses SST-2, a two-label task where "rotate toward the labels" is about as simple as geometry gets.

## Critique

**What is strong.** The training recipe is simple and cheap, and removes the head-selection machinery that made earlier task vectors hard to compare. Replicating most analyses on eight models, including the unflattering ones, is what lets a reader check the claims at all. The rotation result is a clean, falsifiable explanation for why early vectors decode to nonsense.

**The central tension.** The learned vector is trained on labels. It is not derived from demonstrations, so it need not be what the model builds during ICL. It can be a better task vector and a worse window onto in-context learning at the same time. The paper's trajectory plots show LTV states drifting toward ICL states, which is suggestive, but any vector that solves SST-2 must end up near the label directions.

**Missing controls.**

- A trained constant bias on the final-layer state only, to measure how much of the gain needs any computation at all.
- Cosine similarity between each LTV and the matching extracted vector at the same layer.
- The same key heads ablated during ordinary ICL, to tie the mechanism back to in-context learning.
- The linearity and rotation analyses on a task with many labels, such as Capital or Antonym.

**What would change my mind** about reading this as a mechanism of ICL: if the heads that are salient for the LTV turned out to be the same heads whose ablation breaks ICL on the same task, with random heads doing little, I would accept the learned vector as a faithful probe. If the two sets barely overlapped, the paper would be a good account of how to steer a model and a weak account of how it learns in context.

## What to take away

Train the task vector if you only need one that works. To explain task vectors, weight the claims differently: key-head ablation is robust, rotate-then-stretch is promising but shown mostly on one binary task, and the OV reconstruction is model-dependent.

For a related case where a difference in activations reads out what training changed, see [narrow finetuning leaves clearly readable traces](/blog/paper-reading/ai-interpretability/narrow-finetuning-leaves-clearly-readable-traces-in-activation-differences).

## References

- Haolin Yang, Hakaze Cho, Kaize Ding, Naoya Inoue. *Task Vectors, Learned Not Extracted: Performance Gains and Mechanistic Insights*. ICLR 2026. [arXiv:2509.24169](https://arxiv.org/abs/2509.24169), [ICLR poster page](https://iclr.cc/virtual/2026/poster/10009514).
- Code released by the authors: [github.com/HLYang2001/Learned_TV](https://github.com/HLYang2001/Learned_TV).
- Roee Hendel, Mor Geva, Amir Globerson. *In-Context Learning Creates Task Vectors*. Findings of EMNLP 2023.
- Eric Todd et al. *Function Vectors in Large Language Models*. ICLR 2024. [arXiv:2310.15213](https://arxiv.org/abs/2310.15213).
