---
title: "Dimensional Collapse in Transformer Attention Outputs: Why Attention SAEs Grow So Many Dead Features"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Attention outputs occupy a much thinner slice of activation space than MLP outputs or the residual stream. How that is measured, why it is linked to dead SAE features, and what a one-time initialization change does and does not fix."
tags: ["paper-reading", "sparse-autoencoders", "attention", "effective-rank", "dead-features", "dictionary-learning", "lorsa", "mechanistic-interpretability", "interpretability", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Dimensional Collapse in Transformer Attention Outputs: A Challenge for Sparse Dictionary Learning"
  authors: "Junxuan Wang, Xuyang Ge, Wentao Shu, Zhengfu He, Xipeng Qiu"
  venue: "ICML 2026"
  url: "https://arxiv.org/abs/2508.16929"
---

> [!tldr]
> - **Claim.** The output of multi-head attention is much closer to low-rank than the MLP output or the residual stream: an effective rank of roughly 60% of the model width against roughly 90%.
> - **Consequence.** Sparse autoencoders (SAEs) trained on attention outputs lose far more features to permanent silence, and layers with lower effective rank tend to have more dead features.
> - **Fix.** Active Subspace Initialization (ASI): before training, project the random SAE weights onto the top singular directions of the activations. No new loss term, no architecture change.
> - **Headline number, with a footnote.** Dead features in a 1M-feature attention SAE fall from 87% to below 1%, but that figure needs ASI *and* a second change, the SparseAdam optimizer. ASI alone still leaves about half of the features dead at that size.
> - **Where it is thin.** The link between low rank and dead features is a correlation, a few appendix numbers contradict the "attention is always lowest" story, and one appendix table is hard to reconcile with the main results.

I read arXiv version 4 (2508.16929v4, dated February 2026, marked "Preprint" in its footer). The paper is listed at [ICML 2026](https://icml.cc/virtual/2026/poster/64760), and I did not use a separate camera-ready, so numbers could differ in the final version. Every number below comes from that PDF unless I label it author-computed.

## The problem: a dictionary that mostly never speaks

A sparse autoencoder is a small network trained to rewrite a model's activation vector as a sum of a few entries from a large dictionary. Each entry is a direction in activation space, and the hope is that each one means something: a language, a syntax role, a topic. This is the workhorse of current feature-level interpretability, covered in more depth in [the OpenAI scaling study](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders).

The annoying failure is the **dead feature**. It is a dictionary entry that never activates, not once, over a very long stretch of text. The paper uses the threshold from Bricken et al.: no activation over 10 million tokens.

A dead feature costs memory and compute for nothing, and bigger dictionaries tend to have more of them.

The usual remedies act during training. You add an auxiliary loss that forces dead entries to explain the leftover error, or you periodically reset them. This paper asks a different question: why do they die in the first place, and why do they die so much more in SAEs trained on attention?

## A short refresher: where attention writes

Inside a transformer block, every attention head reads the incoming token vectors, decides which earlier tokens to look at, and produces a small output vector of size $d_h = d/H$, where $d$ is the model width and $H$ is the number of heads. The head outputs are glued side by side into a matrix $Z$, and a learned square matrix $W^O$ mixes them back to width $d$:

$$
O = Z W^O = \sum_{i=1}^{H} Z_i W^O_i
$$

Here $O \in \mathbb{R}^{n \times d}$ is the attention output for $n$ tokens, $Z_i \in \mathbb{R}^{n \times d_h}$ is head $i$, and $W^O_i \in \mathbb{R}^{d_h \times d}$ is that head's slice of the output projection. $O$ is what gets added to the residual stream. When people train an "attention output SAE", $O$ is the data.

Notice that nothing here forces $O$ to use all $d$ dimensions. The heads together have $H d_h = d$ numbers, so full rank is *possible*. The question is whether training actually uses it.

## Technique 1: measuring how many dimensions are really used

### The problem with counting rank

Ask linear algebra for the rank of a matrix of 10 million real activations and you get the full width, because noise puts something tiny in every direction. That answer is useless. We want a soft count: how many directions carry a meaningful share of the signal?

### The metric

The paper uses the effective rank of Roy and Vetterli. Center the activations, take the singular value decomposition $\tilde{A} = U \Sigma V^\top$, and turn the singular values $\sigma_1 \ge \dots \ge \sigma_r$ into shares:

$$
p_k = \frac{\sigma_k}{\sum_{j=1}^{r} \sigma_j}, \qquad \mathrm{erank}(\tilde{A}) = \exp\Big(-\sum_{k=1}^{r} p_k \log p_k\Big)
$$

The quantity in the exponent is the Shannon entropy of the shares. Entropy is large when the shares are even and small when a few dominate, and the exponential converts it back into a count of directions. $\sigma_k$ is the spread of the data along the $k$-th principal direction.

### A worked micro-example

Take a toy space with four directions. If all four singular values equal 1, every share is 0.25 and the effective rank is exactly 4. If they are 4, 2, 1, 1, the shares are 0.5, 0.25, 0.125, 0.125, the entropy is about 1.213, and the effective rank is about 3.36. If they are 8, 1, 0.5, 0.5, the effective rank drops to about 2.03. These three cases are my own arithmetic.

![Three toy singular-value spectra and their effective ranks: flat gives 4.00, moderately skewed gives 3.36, strongly skewed gives 2.03](/imgs/blogs/dimensional-collapse-in-transformer-attention-outputs-a-challenge-for-sparse-dic-2.webp)

One detail matters when you compare papers. This definition shares out singular values, not their squares (the variances). On the 4, 2, 1, 1 example, using squares would give about 2.28 instead of 3.36 (author-computed). So "60% effective rank" is a statement about this particular metric, and a variance-weighted measure would give smaller numbers.

### What the measurement finds

For each activation type the authors collect 10 million vectors, drop outliers whose norm is more than 5 standard deviations from the mean, and compute the spectrum. The default is layer 15 (zero-indexed) of Llama-3.1-8B on SlimPajama text. The headline chart divides effective rank by the model width.

![Figure 2 from Wang et al.: fraction of effective rank for attention output, MLP output and residual stream across layers, four model families and three datasets](/imgs/blogs/dimensional-collapse-in-transformer-attention-outputs-a-challenge-for-sparse-dic-fig1.webp)

In the three panels, the red attention bars sit near 0.6 while the MLP and residual bars sit near 0.8 to 0.9. The pattern holds across layers 7, 15 and 23, across GPT-2, Llama-3.1-8B, Gemma-2-9B and Qwen3-8B, and across three text mixes.

For layer 15 of Llama-3.1-8B the appendix gives an effective rank of 2,523 over five repeated runs, out of a width of 4,096. That is 61.6% (author-computed). The repeated runs are tight, with a coefficient of variation of $1.5 \times 10^{-4}$, so sample noise is not the explanation.

## Two more views of the same collapse

Effective rank is one summary of a spectrum, so the paper adds two checks that do not share its assumptions.

The first is the raw spectrum. Only 74.7% of the attention output's singular values exceed 1% of the largest one, against 100% for the MLP output and the residual stream. The authors pick 1% because it is the resolution of the bfloat16 number format the model runs in.

The second is functional. Zero out the activation, note how much the language model's loss gets worse, then rebuild the activation from only its top $n$ singular directions and see how much of the damage is undone. The fraction of loss recovered is

$$
\text{recovered}(n) = \frac{\mathcal{L}_{\text{zero}} - \mathcal{L}_{n}}{\mathcal{L}_{\text{zero}} - \mathcal{L}_{\text{orig}}}
$$

where $\mathcal{L}_{\text{orig}}$ is the untouched model's loss, $\mathcal{L}_{\text{zero}}$ is the loss with the activation replaced by zero, and $\mathcal{L}_n$ is the loss with the activation projected onto its top $n$ directions. A value of 1 means nothing was lost.

![Figure 3 from Wang et al.: relative singular value spectra and fraction of downstream loss recovered against number of components](/imgs/blogs/dimensional-collapse-in-transformer-attention-outputs-a-challenge-for-sparse-dic-fig2.webp)

On the right panel the red curve shoots up and flattens early. Attention output needs 39.1% of its dimensions to recover over 99% of the loss, roughly 1,600 of 4,096 (author-computed). The MLP output needs 95.3% and the residual stream 96.9%.

This is the most persuasive evidence in the paper, because it depends on the model's own computation and not on a choice of metric.

## Technique 2: tracing the collapse to the output projection

Where does the squeeze come from, the heads or the mixing matrix? The authors split the variance of $O$ along a unit direction $\hat{e}$ into two factors:

$$
\mathrm{Var}(O\hat{e}) = \underbrace{\mathrm{Var}(Z\hat{v})}_{\text{from the heads}} \cdot \underbrace{\lVert v \rVert_2^2}_{\text{from } W^O}, \qquad v = W^O \hat{e}, \quad \hat{v} = \frac{v}{\lVert v \rVert_2}
$$

Read it as a volume knob model. $W^O$ takes the direction you care about in output space and finds which mixture of head coordinates feeds it ($\hat{v}$), along with how loudly that mixture is amplified ($\lVert v \rVert_2$). The data then supplies however much variance it has along $\hat{v}$. A direction of $O$ can be quiet because the heads say little there, or because $W^O$ turns it down.

![Figure 4 from Wang et al.: the singular value spectrum of the attention output decomposed into the contribution of the concatenated head outputs and of the output projection](/imgs/blogs/dimensional-collapse-in-transformer-attention-outputs-a-challenge-for-sparse-dic-fig3.webp)

The result is a division of labour. For the leading directions the output curve tracks the head contribution. The sharp fall at the tail comes mostly from $W^O$, whose own contribution drops away there. The authors conclude that the output projection compresses the multi-head signal into a smaller space, and the effective rank of $Z$ plotted per layer in their appendix points the same way.

They offer an intuition for the head side too: heads overlap, a phenomenon sometimes called attention superposition, so their subspaces do not add up to the full width. The paper writes this as the bound $\dim\big(\bigcup_i \mathrm{span}(O_i)\big) \le \sum_i \dim\big(\mathrm{span}(O_i)\big) = d_h H = d$. An upper bound cannot show that overlap happens, so I treat this as a plausible story rather than a demonstration.

## Technique 3: connecting low rank to dead features

The next step uses someone else's SAEs, which is a nice control. LlamaScope published SAEs on every layer of Llama-3.1-8B for attention output, MLP output and residual stream, all with 32,768 features and 50 active per token. The authors count dead features in each and put them next to the effective rank of the activation each was trained on.

![Figure 5 from Wang et al.: dead feature percentage and effective rank by layer for three activation types, plus a scatter of one against the other](/imgs/blogs/dimensional-collapse-in-transformer-attention-outputs-a-challenge-for-sparse-dic-fig4.webp)

Attention SAEs have 60 to 90% dead features at most layers while residual and MLP SAEs are near zero. The telling exception is the last two layers of the MLP output: their effective rank collapses and their dead fraction jumps to about 70% (read off the plot). That is the same relationship appearing in a different module, which is harder to explain away as "attention is just weird".

The appendix repeats this across dictionary sizes and sparsity levels. A few rows from the 32,768-feature, 64-active setting:

| Llama-3.1-8B site | Effective rank | Dead features |
|---|---|---|
| Layer 7 attention | 2,351 | 75.65% |
| Layer 7 residual | 3,664 | 0.06% |
| Layer 15 attention | 2,506 | 54.68% |
| Layer 15 residual | 3,611 | 7.96% |
| Layer 23 attention | 2,654 | 56.70% |
| Layer 23 residual | 3,634 | 0.09% |

Rank is not the whole story inside that table. Layer 23 attention has a higher effective rank than layer 15 attention and slightly *more* dead features. And the layer 15 residual stream has 7.96% dead while the other two residual layers are near zero, although its rank is almost identical.

The authors are careful here. They say the correlation is strong and that the causal mechanism is unresolved, possibly optimization dynamics or competition between features.

### Why the geometry could kill a feature

The following explanation is mine, built on the paper's idea.

A TopK SAE keeps only the $k$ largest pre-activations per token and zeroes the rest. A feature that never makes the top $k$ receives no gradient from the reconstruction loss, so it never moves, so it never makes the top $k$.

Now place a random feature direction in a space where the data lives mostly in a $m$-dimensional slice of $d$ dimensions. On average only a fraction $m/d$ of its squared length lies in that slice. For $m = 768$ and $d = 4{,}096$, that is 18.75%, so about 81% of a random direction points where there is little to see (author-computed). The features that happen to lean into the slice win early, get gradient, lean in further, and lock the others out.

![A schematic of randomly initialized feature directions sticking out of the data plane versus directions initialized inside it](/imgs/blogs/dimensional-collapse-in-transformer-attention-outputs-a-challenge-for-sparse-dic-1.webp)

## Technique 4: Active Subspace Initialization

### Mechanism

The fix follows directly from the picture. Do not scatter features over all 4,096 directions. Start them inside the part of space the data occupies.

1. Collect a batch of activations and subtract the mean.
2. Take the SVD and keep the top $d_{\text{init}}$ right singular vectors, $V_{\text{active}} \in \mathbb{R}^{d \times d_{\text{init}}}$.
3. Draw the decoder weights $W_D$ at random as usual, then project them.
4. Set the encoder to the transpose of the projected decoder.
5. Train normally.

$$
W_D \leftarrow W_D \, V_{\text{active}} V_{\text{active}}^\top, \qquad W_E = W_D^\top
$$

Here $W_D \in \mathbb{R}^{h \times d}$ holds one decoder direction per row, $h$ is the dictionary size, and $V V^\top$ is the projector onto the active subspace. The whole method costs one SVD and one matrix product, once, at step zero. Nothing stops training from moving features back out of the subspace later.

```python
x = activations - activations.mean(dim=0)          # [batch, d_model]
_, _, V = torch.svd(x)                             # V: [d_model, d_model]
P = V[:, :d_init]                                  # [d_model, d_init]
W_dec.copy_(W_dec @ P @ P.T)                       # [d_sae, d_model]
W_enc.copy_(W_dec.T)
```

This is my cleaned version of the appendix pseudocode. The printed version passes an undefined name, `demeaned_label`, into the SVD and swaps the encoder and decoder labels in its comments, so copy the logic rather than the text.

### How big should the subspace be?

The paper fixes $d_{\text{init}} = 768$ for all SAE experiments, which is 19% of the width and far below the 2,500 effective rank it measured. So "active subspace" in the method means "the top 768 principal directions", not "everything the effective rank counts".

The sweep in the paper's Figure 6 shows a wide flat basin. Dead features are near zero from roughly 256 to 2,048. They rise to about 47% at 64 and to about 50% at 4,096, where ASI is switched off by construction (read off the plot).

The authors guess that a very small $d_{\text{init}}$ crowds features and misses needed directions. Their control in Appendix J.1 is important: initializing inside a *random* subspace of the same size consistently makes training worse. The gain comes from choosing the right directions, not just from shrinking the space.

## Results at the main setting

With 32,768 features, layer 15 attention output, and 50 active features per token, the three methods compare as follows. "TopK" is a plain TopK SAE and "AuxK" adds the auxiliary loss for dead features. Values are means over 3 seeds from Table 4.

| Method | Dead features | Normalized MSE | Added LM loss ($\times 10^{-3}$) |
|---|---|---|---|
| TopK | 16,144 (49.3%) | 0.3337 | 8.375 |
| AuxK | 55 (0.17%) | 0.3224 | 7.958 |
| ASI | 4 (0.01%) | 0.3168 | 7.847 |

The percentages are author-computed. Against plain TopK, ASI cuts normalized error by about 5% and the added loss by about 6%. Against AuxK the gains are about 1.7% and 1.4% (author-computed).

Those are small but consistent margins. The paper's Welch t-test over 15 seeds reports p-values below $10^{-5}$ for every metric against both baselines, which says the differences are reproducible, not that they are large.

The honest reading is that at this scale AuxK already solves the dead-feature problem. What ASI adds is that it gets there with no extra loss term or second forward path, while reconstructing slightly better.

## Scaling to a million features

The real test is large dictionaries, from 16K to 1M features.

![Figure 8 from Wang et al.: reconstruction error and dead feature percentage against dictionary size for TopK, AuxK, ASI and their SparseAdam variants](/imgs/blogs/dimensional-collapse-in-transformer-attention-outputs-a-challenge-for-sparse-dic-fig5.webp)

In the middle panel, plain TopK climbs to about 87% dead. ASI alone stays near zero up to around 50K, then rises to roughly half of the features at 1M (read off the plot). AuxK holds at a few percent. So at the largest scale, ASI by itself loses to the auxiliary loss on dead count.

### The second ingredient: SparseAdam

The remaining deaths are blamed on **stale momentum**. Ordinary Adam keeps a running average of past gradients for every parameter. A feature that has been silent still carries old momentum, and that stale push can throw its weights somewhere useless. SparseAdam updates weights and moments only for features that received a gradient in that step.

Adding SparseAdam to ASI drives dead features below 1% and gives the lowest reconstruction error at large scale. This is the combination behind the "87% to below 1%" in the abstract. The abstract phrases it as the effect of the subspace method, so read it together with Figure 8.

The third panel plots error against the number of *alive* features. There, ASI gets more reconstruction per living feature than AuxK. The authors read this as evidence that the features AuxK revives contribute little.

## Does it travel? Other layers, models and a sparse attention replacement

The appendix repeats the comparison on other sites. On all four rows below, ASI has the lowest error and the lowest added loss. Dead counts are more mixed:

| Site | Plain TopK dead | AuxK dead | ASI dead |
|---|---|---|---|
| Llama layer 7 | 25,836 | 98 | 5,308 |
| Llama layer 23 | 15,542 | 332 | 27 |
| Qwen3-8B layer 8 | 19,048 | 4 | 7 |
| Qwen3-8B layer 26 | 16,286 | 66 | 566 |

At Llama layer 7, ASI leaves 5,308 features dead, which would be 16% of a 32,768 dictionary (author-computed, assuming the main-setting size). The authors attribute it to that layer's lower effective rank combined with a fixed $d_{\text{init}}$. That suggests $d_{\text{init}}$ should be tuned per site rather than left at 768.

The paper also applies the idea to **Lorsa**, a sparse stand-in for a whole attention layer made of many single-dimensional-value heads. Each group of Lorsa heads is initialized inside the input and output subspaces of one original head, with $d_{\text{init}}$ equal to the head width, and its query and key weights copied from that head. Dead parameters fall sharply and the sparsity-reconstruction curve improves in the paper's Figure 9. Because the copied query and key weights change at the same time, that experiment does not isolate the subspace step.

On the residual stream, which is close to full rank, ASI gives only minimal gains. That is the expected negative control. It also fails with JumpReLU SAEs trained with a sparsity level that starts high and anneals down, and with TopK annealing: features drift out of the subspace during the long dense phase. The suggested workaround is to run that phase in a PCA-reduced space and fold the projection back in.

## Critique

### What is strong

The measurement is cheap, checkable and supported three ways. The intervention is a few lines with a clear negative control (residual stream) and a clear positive control (random subspace). The failure cases are reported rather than hidden.

### Numbers that do not line up

**Attention is not always the lowest.** Appendix D lists effective dimensions for extra model and dataset pairs. For Qwen3-8B on GitHub text the residual stream is at 2,000 while attention is at 2,410. For Qwen3-4B it is 990 against 1,122.

![Effective rank as a percentage of width for attention, MLP and residual activations across six model and dataset pairs from the appendix, with two cases where the residual stream is lowest](/imgs/blogs/dimensional-collapse-in-transformer-attention-outputs-a-challenge-for-sparse-dic-3.webp)

So the statement that attention outputs are consistently the lowest-rank activation is too strong as written. In all six pairs attention is still below the MLP output, which is the safer claim. The two exceptions also raise a question the paper does not address: are dead features high in those residual SAEs too? That would be a sharp test of the rank hypothesis.

**Table 9 is hard to reconcile.** It counts alive features by how strongly they align with the discarded subspace. Summing its rows gives 10,371 alive for TopK and 25,520 for ASI (author-computed). In a 32,768 dictionary that would leave ASI about 22% dead, while Table 4 reports 4 dead features. The text says the configurations are identical between the two methods but does not say which configuration, so I cannot resolve this.

**Smaller items.** The monosemanticity study says 100 features were rated, but each score table sums to 50. Layer 15 attention appears with effective rank 2,506 in the dead-feature tables and 2,523 in the error analysis, a minor difference.

### What is missing

- **A causal test.** Synthetic data with a controlled spectrum, with everything else fixed, would show whether rank alone creates dead features. The real-model evidence mixes rank with layer depth, activation norm and outliers.
- **ASI with AuxK.** The two fixes are compared, and each is combined with SparseAdam, but I found no run that stacks them.
- **Bias initialization.** Both SAE biases start at zero. Starting the decoder bias at the data mean is a cheap alternative that also moves features toward where the data is, and it is not compared.
- **Norm after projection.** Projecting onto 768 of 4,096 directions shrinks a random row to about 43% of its length (author-computed). The appendix says the initial norm is tuned by grid search and barely matters, but the pseudocode does not show a rescaling step.
- **Feature quality.** A blind rating of a few dozen features found no difference. That is a weak instrument. A benchmark such as [SAEBench](/blog/paper-reading/ai-interpretability/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model) or a sparse probing task would say more about whether the revived features are useful.

### What would change my mind

I would drop the "low rank causes dead features" reading if, on synthetic activations where only the spectrum varies, the dead fraction stayed flat as effective rank fell. I would also drop it if the Qwen residual streams with lower rank than attention turned out to have almost no dead features under the same SAE settings. In the other direction, a dose-response curve on controlled data would turn a good hypothesis into a result.

## What to take away if you train SAEs

The practical advice is short and cheap to try.

- Before training, look at the singular spectrum of the site. It takes one SVD on a sample and tells you whether you are about to fight dead features.
- On low-rank sites such as attention outputs, initialize features in the top principal directions, and sweep $d_{\text{init}}$ per layer instead of copying 768.
- For very large dictionaries, do not expect initialization to be enough. Pair it with SparseAdam or an auxiliary loss.
- On near-full-rank sites such as most residual stream layers, expect little.

The broader lesson: a dictionary spread evenly over a space the data does not evenly use wastes itself before the first gradient step.

## References

- Junxuan Wang, Xuyang Ge, Wentao Shu, Zhengfu He, Xipeng Qiu. [Dimensional Collapse in Transformer Attention Outputs: A Challenge for Sparse Dictionary Learning](https://arxiv.org/abs/2508.16929), arXiv 2508.16929v4; [ICML 2026 listing](https://icml.cc/virtual/2026/poster/64760).
- [Scaling and evaluating sparse autoencoders](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders): TopK SAEs and the AuxK fix.
- [Dense SAE latents are features, not bugs](/blog/paper-reading/ai-interpretability/dense-sae-latents-are-features-not-bugs).
- [Subspace-aware sparse autoencoders](/blog/paper-reading/ai-interpretability/subspace-aware-sparse-autoencoders-for-effective-mechanistic-interpretability).
