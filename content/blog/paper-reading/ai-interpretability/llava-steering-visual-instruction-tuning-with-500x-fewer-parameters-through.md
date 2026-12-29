---
title: "LLaVA Steering: a rank-1 edit of visual tokens in place of fine-tuning, and what the attention numbers can carry"
publishDate: "2026-12-29"
date: "2026-12-29"
category: "paper-reading"
subcategory: "AI Interpretability"
tags: ["paper-reading", "ai-interpretability", "representation-steering", "multimodal", "llava", "peft", "attention", "mllm", "acl-2025"]
author: "Hiep Tran"
featured: true
readTime: 16
description: "How MoReS trains a tiny low-rank edit on the image tokens of a frozen language model, why it needs 164 thousand parameters, and where the paper's balance story outruns its tables."
paper:
  title: "LLaVA Steering: Visual Instruction Tuning with 500x Fewer Parameters through Modality Linear Representation-Steering"
  authors: "Jinhe Bi, Yujun Wang, Haokun Chen, Xun Xiao, Artur Hecker, Volker Tresp, Yunpu Ma"
  venue: "ACL 2025"
  url: "https://aclanthology.org/2025.acl-long.739/"
---

> [!tldr]
> - A multimodal model reads an image as hundreds of extra tokens, and the authors argue that the language model under-attends to them relative to text.
> - Their fix, MoReS (Modality Linear Representation-Steering), freezes the whole language model and trains a low-rank linear edit that touches only image tokens, in every layer, on about 1% of them.
> - On a 3B model this needs 0.164M trainable parameters inside the language model against 188.7M for LoRA, and scores 56.9 to 57.4 on a seven-benchmark average against 59.9 for LoRA.
> - The surprising result: steering every image token is often much worse than steering 1% of them.
> - Where it fails: several headline sentences do not match the paper's own tables, and the link between "more visual attention" and "fewer parameters" is a correlation across six methods.

I read the ACL Anthology version (pages 15230 to 15250). Every number below is from that PDF unless I mark it as my own calculation.

## What the paper is trying to do

A multimodal large language model (MLLM) in the LLaVA family has three parts. A vision encoder turns an image into patch features. A small connector maps those features into the language model's embedding space. The language model then reads image tokens and text tokens in one sequence.

Training happens in two stages. Pretraining teaches the connector. Visual instruction tuning then teaches the whole stack to answer questions about images, and this second stage is where the language model's weights usually move.

Moving them is expensive. Full fine-tuning of the 3B model updates 2.78B parameters. Parameter-efficient methods cut that down: LoRA adds a small low-rank matrix next to each weight matrix, adapters insert bottleneck layers, and IA3 learns a few scaling vectors. The paper asks how much further the count can drop.

Its bet is that the right target is not the weights at all. It is the activations of one modality.

![Figure 1 from Bi et al. (2025): per-layer visual attention share under full fine-tuning, LoRA and MoReS, and visual attention share against trainable model size](/imgs/blogs/llava-steering-visual-instruction-tuning-with-500x-fewer-parameters-through-fig1.webp)

The left half of Figure 1 is the motivation. Under full fine-tuning and LoRA, the green share of attention that lands on image tokens stays under about half in most layers. Under MoReS it is far larger in the middle and late layers. The right half plots that share against trainable size, and the authors draw an arrow through it: better balance, fewer parameters.

## Measuring the imbalance: LMAR

To put a number on the balance, the paper defines the Layer-wise Modality Attention Ratio. The problem it solves is simple. An image contributes 576 tokens on a 24 by 24 patch grid, while a question is a few dozen tokens, so summed attention mostly tells you which side has more tokens.

The fix is to compare averages per token. Think of two departments sharing a budget. One has 576 people and one has 24, so the total each receives says little about how well each person is funded.

For layer $l$ and $N$ sampled inputs:

$$
\text{LMAR}_l = \frac{1}{N}\sum_{i=1}^{N} \frac{\alpha_l^{\text{image},i}}{\alpha_l^{\text{text},i}}
$$

Here $\alpha_l^{\text{image},i}$ is the mean attention score given to an image token in layer $l$ for sample $i$, and $\alpha_l^{\text{text},i}$ is the same mean over text tokens. A value of 1.0 means the average image token and the average text token get equal attention.

A worked case shows why the two views differ. Suppose image tokens take 70% of the attention mass across 576 tokens, and 24 text tokens take the other 30%. Each image token gets about 0.12% and each text token about 1.25%, so LMAR is about 0.10. These are my illustrative numbers, not the paper's.

![Stacked bar of attention mass next to per-token averages: image tokens hold most of the mass but each gets about one tenth of what a text token gets](/imgs/blogs/llava-steering-visual-instruction-tuning-with-500x-fewer-parameters-through-1.webp)

So an image can dominate the total and still be starved per token. That matters when reading the two figures side by side. Figure 1 shows shares of mass, where MoReS looks like it hands most attention to the image. Figure 2 shows the per-token ratio, on a log scale.

![Figure 2 from Bi et al. (2025): LMAR per layer for full fine-tuning, LoRA, Adapter, IA3, OFT and MoReS](/imgs/blogs/llava-steering-visual-instruction-tuning-with-500x-fewer-parameters-through-fig2.webp)

Figure 2 carries three observations. MoReS, IA3 and OFT (orthogonal fine-tuning) sit well above full fine-tuning, LoRA and Adapter. In most middle layers the best methods sit around 0.1, still far from the 1.0 that the paper calls balance. The last layer jumps close to 1 for MoReS, IA3 and OFT alike.

The MoReS and IA3 curves also lie almost on top of each other. The paper says IA3 reaches its balance through rescaling vectors on keys, values and feed-forward layers, and MoReS through an edit to image-token states. Two different mechanisms giving the same curve is interesting, and the paper does not explore why.

### When LMAR misleads

LMAR is a ratio of attention weights, not a measure of information use. An attention head can put weight on a token and then read very little from it through its value projection. Attention-sink tokens are the known example, where weight piles onto positions that carry no task content.

A ratio of means also hides concentration. Appendix A.6 notes that visual attention stays sparse, with a few tokens holding most of it. A rise in LMAR could come from a handful of patches getting much more weight.

## MoReS: the edit itself

### The problem it solves

LoRA changes how every token is processed, text included. If the diagnosis is that image tokens are neglected, you would rather change the image tokens and leave the text path exactly as it was.

### Intuition

Picture each image token as a point in a very high-dimensional space. MoReS picks a single direction and allows each steered point to slide along it. How far it slides depends on where the point already is.

That is the rank-1 case. With rank $r$, there are $r$ directions and $r$ slide distances.

![Vectors: several visual-token points shifting by different amounts along one shared direction, next to a 24 by 24 patch grid with six patches highlighted](/imgs/blogs/llava-steering-visual-instruction-tuning-with-500x-fewer-parameters-through-2.webp)

The right panel shows the second restriction. During training and evaluation the authors apply the edit to only 1% of the visual tokens, which is about 6 of 576 (my arithmetic). The paper does not say how those tokens are chosen, so the highlighted positions are illustrative.

### Mechanism

The edit sits between consecutive transformer layers. For each steered image token with hidden state $h \in \mathbb{R}^{D}$:

1. Project $h$ down with a matrix $W_{\text{down}} \in \mathbb{R}^{d \times D}$, where $d$ is the subspace rank.
2. Compute a learned target $\text{Linear}(h) \in \mathbb{R}^{d}$.
3. Subtract the first from the second to get the change wanted in the subspace.
4. Lift that change back with $W_{\text{up}} \in \mathbb{R}^{D \times d}$ and add it to $h$.

Text tokens pass through untouched, and every original weight of the language model stays frozen.

![Figure 3 from Bi et al. (2025): schematic of MoReS between transformer layers, with the frozen and trainable parts and the attention effect](/imgs/blogs/llava-steering-visual-instruction-tuning-with-500x-fewer-parameters-through-fig3.webp)

### The math

The paper's equations 3 and 4 are:

$$
\text{MoReS}(h) = W_{\text{up}} \cdot \phi(h), \qquad \phi(h) = \text{Linear}(h) - W_{\text{down}}\, h
$$

The appendix and the flowchart add the residual, which the main equations leave implicit:

$$
h' = h + W_{\text{up}}\big(\text{Linear}(h) - W_{\text{down}}\, h\big)
$$

Here $h$ is the incoming hidden state of an image token, $h'$ is the edited state passed to the next layer, $D$ is the model width, and $d \lt D$ is the rank.

This form is closely related to LoReFT, the representation fine-tuning method from the ReFT paper that the authors cite. LoReFT also writes the change as "new value in the subspace minus current value", and keeps the rows of its projection orthonormal.

### A tiny worked example

Take $D = 3$ and $d = 1$. Let $h = (2, 1, 0)$, let $W_{\text{down}} = (1, 0, 0)$, let $\text{Linear}(h) = h_1 + h_2$, and let $W_{\text{up}} = (0, 0, 1)^{\top}$.

The current subspace value is ${2}$ and the learned target is ${3}$, so $\phi(h) = 1$. The update lifts that to $(0, 0, 1)$, giving $h' = (2, 1, 1)$. Two coordinates are unchanged, and the third moved by an amount decided by the first two.

### What the algebra says about the constraint

The paper states that it imposes $W_{\text{down}} W_{\text{up}}^{\top} = I_D$ for approximate invertibility. With the shapes it gives, this product does not exist: $W_{\text{down}}$ is $d \times D$ and $W_{\text{up}}^{\top}$ is $d \times D$, so their inner dimensions do not match. A constraint such as $W_{\text{down}} W_{\text{up}} = I_d$ would be well formed. This is my reading, and the released code is the place to settle it.

There is a second simplification worth seeing. If $\text{Linear}(h) = L h + b$, then $\phi(h) = (L - W_{\text{down}}) h + b$. Without a constraint tying the pieces together, the whole edit is just a rank-$d$ affine map added to the residual stream. The "subtract the current value" structure only has meaning if the read and write matrices are linked.

So MoReS is best understood as a low-rank adapter on hidden states, with two restrictions that do the real work: only image tokens, and only a few of them.

### When it fails

A rank-1 edit can only move a token along one write direction per layer. If a task needs the model to reorganise how visual features are encoded, one direction may not be enough. The benchmarks where MoReS trails most, GQA and TextVQA, are candidates for that, though the paper does not test the cause.

## Counting the parameters

The headline is the parameter count, so it is worth rebuilding. The paper reports 0.164M for the 3B model at rank 1. The 3B model is Phi-2, which has 32 layers of width 2,560 in its published configuration.

One rank-1 pair of $D$-vectors per layer gives:

$$
2 \times D \times d \times n_{\text{layers}} = 2 \times 2560 \times 1 \times 32 = 163{,}840
$$

That matches 0.164M. My check also reproduces 0.262M for the 7B model (width 4,096, 32 layers) and 0.410M for the 13B model (width 5,120, 40 layers), and 0.328M and 0.655M for ranks 2 and 4 on the 3B model.

Two things follow. Equations 3 and 4 name three pieces, $W_{\text{down}}$, $\text{Linear}$ and $W_{\text{up}}$, each with about $Dd$ entries, so the count I would expect is near $3Dd$ per layer. The reported figures imply $2Dd$, meaning one piece is fixed, shared or not counted.

The rank-8 row of Table 7 reads 1.340M, while the same formula gives about 1.311M. That is a small discrepancy and it does not affect any conclusion. All these are author-computed checks.

The count is also scoped. The paper labels it "trainable parameters within the LLM". The vision encoder and connector follow the same training recipe for every method, so the ratios to LoRA do not describe the total trainable size of the multimodal system.

## Results: multi-task fine-tuning

The main experiment tunes on LLaVA-665K, a mixed multitask instruction set, and evaluates on seven benchmarks. POPE (an object-hallucination test), MM-Vet and MMMU are general benchmarks, and the rest are visual question answering.

![Table 1 from Bi et al. (2025): multi-task results for full fine-tuning, Adapter, LoRA, OFT, IA3 and three MoReS ranks](/imgs/blogs/llava-steering-visual-instruction-tuning-with-500x-fewer-parameters-through-fig5.webp)

The trainable counts range from 0.164M (MoReS-B) to 188.7M (LoRA) and 2.78B (full tuning). Against LoRA, MoReS-B is 1,150 times smaller and MoReS-H is 288 times smaller by my division. The paper's "287 to 1150" matches.

The scores need a slower read.

| Benchmark | LoRA | MoReS-H | Difference (mine) |
| --- | --- | --- | --- |
| VQAv2 | 77.6 | 74.2 | 3.4 lower |
| GQA | 59.7 | 51.8 | 7.9 lower |
| TextVQA | 53.8 | 48.3 | 5.5 lower |
| ScienceQA-Image | 71.6 | 71.9 | 0.3 higher |
| POPE | 87.9 | 88.2 | 0.3 higher |
| MM-Vet | 33.3 | 31.1 | 2.2 lower |
| MMMU | 35.6 | 35.8 | 0.2 higher |
| Average | 59.9 | 57.4 | 2.5 lower |

MoReS is competitive on ScienceQA, POPE and MMMU, and clearly behind on GQA and TextVQA. The text says MoReS-H has the highest MMMU score, which holds among parameter-efficient methods, while full fine-tuning is higher at 38.2. Its "second best" for 71.9 on ScienceQA holds, tied with full tuning and behind IA3 at 72.2.

Against IA3, the closest competitor in size, the picture is a near tie. IA3 averages 57.1 with 0.49M parameters. MoReS-B averages 56.9 with 0.164M, and MoReS-L averages 57.3 with 0.328M.

![Figure 4 from Bi et al. (2025): score against trainable parameters on ScienceQA-Image, POPE, MM-Vet and MMMU](/imgs/blogs/llava-steering-visual-instruction-tuning-with-500x-fewer-parameters-through-fig4.webp)

Figure 4 shows the same data as scatter plots, and the paper says MoReS variants are consistently Pareto optimal. The table does not quite support "consistently". On MM-Vet, MoReS-H (31.1) is beaten by the smaller MoReS-L (33.3), and on MMMU, MoReS-L (34.4) is beaten by the smaller MoReS-B (35.3).

The non-monotone order across ranks also hints at the noise level. The paper reports no seeds or error bars, so differences of one or two points are hard to read.

## Results: task-specific fine-tuning

Here each method is tuned on one dataset at a time, across three model sizes. The text says MoReS uses 1,200 times fewer parameters than LoRA and keeps performance comparable or within a decline of less than 3%.

The ratio holds for the 7B and 13B rows, about 1,220 by my division, and is 1,150 for 3B. The decline claim does not hold in Table 2.

![Grouped bars of MoReS-B minus LoRA across four tasks and three model sizes, with most bars below the minus three line](/imgs/blogs/llava-steering-visual-instruction-tuning-with-500x-fewer-parameters-through-3.webp)

Seven of the twelve cells fall short of LoRA by more than 3 points (my count from Table 2). The largest gap is IconQA-text on the 7B model, 64.2 against 77.7. Four of the other five cells are within 2.6 points, and the fifth, IconQA-blank on 7B, is exactly equal.

The baselines have their own oddities. OFT scores 3.4 on IconQA-text at 13B and 19.4 at 7B, which looks like a failed run rather than a property of the method.

### Small data

Table 3 samples 1K, 5K and 10K examples per dataset. At 1K, MoReS-L beats full fine-tuning on all three tasks, by 78.2 to 33.8 on ScienceQA, 55.0 to 51.2 on VizWiz and 69.7 to 68.1 on IconQA. This is the most useful practical finding in the paper, since a small dataset is where a small parameter count should help.

The accompanying sentence says IA3 fails to surpass full fine-tuning at this scale. In the table, IA3 scores 79.9 and 73.0 against 33.8 and 68.1, so it does surpass it on two of three tasks. LoRA also beats MoReS on all three tasks at 1K.

## The most interesting ablation: how many tokens to steer

The paper varies the share of visual tokens that get the edit, from 1% to 100%, on the 3B model.

![Line chart of accuracy against the share of steered visual tokens for four tasks, with IconQA-text falling sharply as the share rises](/imgs/blogs/llava-steering-visual-instruction-tuning-with-500x-fewer-parameters-through-4.webp)

IconQA-text drops from 84.0 at 1% to 67.7 at 100%. IconQA-blank drops from 94.1 to 87.8, and ScienceQA from 89.7 to 85.8. VizWiz is the exception, rising from 59.2 to 60.5.

The authors call this oversteering that disturbs the visual subspace. That is plausible, and it is also untested. Another reading is that a shared low-rank edit applied to every patch mostly adds a common offset, which washes out differences between patches.

The result also raises a question about the attention story. If editing about 6 tokens per layer moves the visual share of attention as much as Figure 1 suggests, those tokens must be doing something unusual, perhaps acting as new attention sinks. Plotting attention onto steered and unsteered image tokens separately would answer this.

A related section describes a "dynamic steering ratio" that lets the model pick among ratio ranges. Its appendix table (Table 9) reports lower numbers than the fixed-ratio ablation for the same 0 to 1% range, for example 86.7 against 89.7 on ScienceQA. The paper does not explain the difference in setup.

The rank ablation is simpler. Ranks 1, 2, 4 and 8 average 81.8, 81.7, 81.5 and 81.5 on four tasks. Extra directions buy nothing, which says the edit that helps is very low-dimensional, or that the training signal cannot use more.

## Text-only tasks and hallucination

Table 4 reports HellaSwag and MMLU: MoReS scores 71.9 and 57.0, and IA3 scores 71.8 and 56.8. The paper says this shows MoReS excels on text.

I read it differently. MoReS edits only visual tokens, and these tasks have no images. With nothing to steer, the MoReS column should be the frozen pretrained model, assuming the tables use the same base. That makes it a sound guarantee of no damage to text ability, by construction, and not evidence that steering improves anything.

Table 6 reports hallucination. MoReS leads on POPE accuracy at 88.2 and on HallucinationBench hard accuracy at 42.6 against 37.4 for full tuning. The HallucinationBench lead is real in the table, though again there are no error bars.

There is one cross-table mismatch. Table 6 gives POPE as 86.7 for LoRA and 87.9 for Adapter, while Table 1 gives 87.9 for LoRA and 86.7 for Adapter. Table 6 and Figure 4 show OFT at 85.1, and Table 1 shows 87.6.

## Where to put the edit, and what it costs at inference

The appendix varies which layers are steered on the 3B model. Steering every second, third or fourth layer changes the average by at most 0.5 points from steering all layers. Steering only layers 16 to 31 averages 57.7, against 57.3 for all layers.

That suggests the early-layer edits are not needed. Combined with the rank result, the useful intervention may be much smaller than the 32-layer default.

Unlike LoRA, MoReS cannot be merged into the frozen weights, so it adds work at inference. The paper reports about 0.08 seconds of overhead per sample with sparse settings, against 0.3 for Adapter and 2.8 for OFT. LoRA, once merged, has no overhead at all.

## The theory section

Appendix A.4 argues that MoReS raises attention to the image. The argument assumes the edit makes the hidden state's norm larger, then concludes that attention to it rises and the output changes more.

Neither step follows in general. Attention depends on the dot product between a query and a key, and a longer vector can point away from the query. Nothing in the loss forces the norm to grow. Treat the section as motivation, not as a proof.

## Critique

### What is strong

The design is clean. Freezing the language model and editing only image tokens is a clear hypothesis, and it gives a firm guarantee for text-only inputs.

The parameter efficiency is real against weight-based methods, and the small-data result is the kind that changes what you would try first.

The token-ratio ablation is a surprising measurement that I would want to see replicated, because it says sparse beats dense.

### What is weak

The central causal claim is correlational. The paper shows that methods with higher LMAR tend to have fewer parameters, across six methods. OFT has high LMAR with 39.3M parameters, and full fine-tuning has low LMAR and the best average score.

No experiment changes attention balance while holding the method fixed. A direct test would be to add a scalar bias to attention logits on image tokens and see whether accuracy tracks LMAR.

Several sentences overstate the tables: the sub-3% decline, the claim about IA3 on small data, and consistent Pareto optimality. The average column also has small rounding drifts. For instance the OFT row averages 58.1 by my calculation and is printed as 58.3.

Missing ablations matter here. I would want dense versus sparse steering with the same total edit norm, random versus selected tokens, and text-token steering as a control for the "visual side" hypothesis.

### What would change my mind

If someone raised LMAR by a parameter-free attention reweighting and got a similar share of LoRA's accuracy, I would accept that balance is the active ingredient. If instead MoReS kept its scores with its LMAR gain ablated, or if steering text tokens worked as well, the modality story would be wrong and MoReS would be a small adapter that happens to work.

## What to take from it

For interpretability work, the paper offers a cheap probe: a rank-1, image-only, sparse edit that changes a multimodal model's behaviour a lot. Its trained directions are few enough to inspect one by one, per layer, and the paper has not done that yet.

For practitioners, MoReS is worth a try when the trainable budget is very tight or the task data is around a thousand examples. When accuracy on GQA-like or text-in-image tasks matters, the tables still favour LoRA.

Related reading on this site covers [rotating whole concept subspaces instead of adding vectors](/blog/paper-reading/ai-interpretability/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti), [rescaling a few attention heads in a frozen multimodal model](/blog/paper-reading/ai-interpretability/steering-and-rectifying-latent-representation-manifolds-in-frozen-multi-modal-ll), and [the geometry of the modality gap in vision-language embeddings](/blog/paper-reading/ai-interpretability/cross-modal-redundancy-and-the-geometry-of-visionlanguage-embeddings).

## References

- Bi, Wang, Chen, Xiao, Hecker, Tresp and Ma, "LLaVA Steering: Visual Instruction Tuning with 500x Fewer Parameters through Modality Linear Representation-Steering", ACL 2025: [aclanthology.org/2025.acl-long.739](https://aclanthology.org/2025.acl-long.739/)
- Code released by the authors: [github.com/bibisbar/LLaVA-Steering](https://github.com/bibisbar/LLaVA-Steering)
- Wu et al., "ReFT: Representation Finetuning for Language Models", [arXiv:2404.03592](https://arxiv.org/abs/2404.03592)
