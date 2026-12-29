---
title: "The Geometry of Hypernetwork-Generated LoRAs, and Why You Should Merge Them Before They Are Decoded"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Yang et al. show that LoRAs emitted by a document-to-adapter hypernetwork are spectrally concentrated and strongly aligned, unlike near-orthogonal fine-tuned LoRAs, and use that geometry to justify merging documents in the hypernetwork's latent space instead of in weight space."
tags: ["paper-reading", "lora", "hypernetworks", "model-merging", "adapter-geometry", "latent-merger", "doc-to-lora", "representation-geometry", "interpretability", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/an-empirical-study-of-the-geometry-and-latent-space-composition-of-hypernetwork-fig1.webp"
excerpt: "Fine-tuned LoRAs for different documents point in nearly orthogonal directions. Hypernetwork LoRAs do not: they live in a compact, aligned region decoded from a shared latent space. That one fact decides where you should merge them."
paper:
  title: "An Empirical Study of the Geometry and Latent-Space Composition of Hypernetwork-Generated LoRAs"
  authors: "Yanlai Yang, Minki Kang, Divyam Madaan, Sung Ju Hwang, Mengye Ren"
  venue: "NeurIPS 2026 (poster); read from arXiv 2611.33048v1, titled \"Latent Merger: Latent-Space Composition of Hypernetwork-Generated LoRAs\""
  url: "https://arxiv.org/abs/2611.33048"
---

> [!tldr]
> **Claim.** LoRA adapters produced by a document-to-LoRA hypernetwork (Doc-to-LoRA and SHINE) have a geometry very different from LoRAs trained by gradient descent on the same passages. They are spectrally concentrated and strongly aligned with each other, while fine-tuned adapters are diffuse and nearly orthogonal across documents.
>
> **Why it matters.** If you want one fixed-rank adapter that holds many documents, that geometry tells you where to merge: in the hypernetwork's latent space, before decoding, not in LoRA weight space after it.
>
> **Most surprising result.** Giving the model more rank does not help. Concatenating all document LoRAs (rank grows with N) loses to a single rank-8 adapter decoded from merged latents, and unscaled concatenation collapses to near-zero F1 at ten documents.
>
> **Where it fails.** Every fixed-rank method decays fast with the number of documents. At N = 10 on SQuAD the best D2L merger keeps about a third of the per-document oracle's F1 (author-computed), and the evaluations are all extractive QA.

**A note on the source.** The NeurIPS 2026 poster is titled "An Empirical Study of the Geometry and Latent-Space Composition of Hypernetwork-Generated LoRAs". The full text I could reach is arXiv 2611.33048v1, which carries the NeurIPS 2026 footer but the title "Latent Merger: Latent-Space Composition of Hypernetwork-Generated LoRAs". Everything below is read from that arXiv version. Numbers I computed myself are labeled author-computed.

## The problem: a stream of documents, one adapter

A deployed assistant keeps receiving documents. Pasting each into the prompt costs context on every query; fine-tuning each into the weights costs an optimization run per document. Hypernetwork-generated LoRAs offer a third route. After one meta-training stage, a hypernetwork reads a document and emits a LoRA adapter for a frozen base model in a single forward pass.

That solves ingestion but creates a composition problem. A bank of per-document adapters grows forever, routing to one adapter fails when answers span documents, and stacking adapters grows rank and memory with every document.

The paper asks what a bounded alternative looks like: take N document adapters and produce **one** adapter of the original rank that answers questions about all N. Before proposing a method, it asks a geometric question first. Do hypernetwork LoRAs even look like ordinary LoRAs?

## Background: LoRA and the two hypernetworks

A LoRA adapter modifies a frozen weight matrix $W$ by a low-rank update. In the paper's notation, the update for document $i$ at one target module is

$$
\Delta W_i = A_i B_i^{\top}, \qquad A_i \in \mathbb{R}^{d_{\text{out}} \times r},\; B_i \in \mathbb{R}^{d_{\text{in}} \times r},
$$

where $r$ is the rank (8 for D2L in the main tables) and $d_{\text{out}}, d_{\text{in}}$ are the dimensions of the frozen weight. The model uses $W + \Delta W_i$ at inference.

The two hypernetworks are architecturally different, which is the point of using both:

| System | Base model in the paper | How it produces a LoRA |
| --- | --- | --- |
| Doc-to-LoRA (D2L) | Gemma-2-2B-it | Encodes document-conditioned activations of the frozen LLM through a Perceiver-style bottleneck, then a LoRA-generation head decodes the latent into LoRA factors. Long documents are chunked, producing higher-rank adapters. |
| SHINE | Qwen3-8B | Reuses the frozen LLM to extract memory states, then a Transformer-based memory-to-parameter module, shaped like the target LoRA, decodes them into the adapter. |

What they share is the property the paper exploits: both decode the adapter from an **intermediate latent** through a fixed head. The adapter is not an arbitrary endpoint of its own optimization run. It is the output of a shared generator.

## Part 1: what hypernetwork LoRAs look like

### Turning an adapter into a point

To compare adapters you need them in one space. For each passage $p$ and method $m$, the paper stacks the effective updates from every target layer $\ell$ and module $a$ into one long vector:

$$
x_p^{(m)} = \operatorname{vec}\left(\{\Delta W_{p,\ell,a}^{(m)}\}_{\ell,a}\right).
$$

Each document is now a single point in a space with one coordinate per weight entry the adapter touches. The paper builds a bank of 500 such points per method from SQuAD validation passages, and compares four methods on the same passages:

- **D2L** (hypernetwork, Gemma-2-2B)
- **SHINE** (hypernetwork, Qwen3-8B)
- **NTP-FT**: a LoRA trained by next-token prediction on the passage
- **QA-SFT**: a LoRA trained by supervised fine-tuning on question-answer pairs for the passage

### The Gram matrix and two statistics

The dense vectors are huge, so the paper never materializes them. It computes the Gram matrix of inner products directly from the low-rank factors:

$$
G_{ij}^{(m)} = \langle x_i^{(m)}, x_j^{(m)} \rangle .
$$

Two statistics come out of $G$. The first is the **uncentered spectral energy** captured by the top $K$ eigenvalues $\lambda_k$:

$$
E_m(K) = \frac{\sum_{k=1}^{K} \lambda_k\!\left(G^{(m)}\right)}{\sum_{k} \lambda_k\!\left(G^{(m)}\right)} .
$$

If $E_m(1)$ is large, one direction explains most of the bank. The second is the **angular geometry** of the unit-normalized adapters $u_i = x_i / \|x_i\|$:

$$
c_{ij} = \frac{G_{ij}}{\sqrt{G_{ii}\,G_{jj}}}, \qquad d_{ij} = \|u_i - u_j\|_2 = \sqrt{2\,(1 - c_{ij})} .
$$

Here $c_{ij}$ is the cosine between adapters $i$ and $j$, and $d_{ij}$ is their distance once both are scaled to unit Frobenius norm. A distance of 0 means identical directions. A distance of $\sqrt{2} \approx 1.414$ means orthogonal.

### The result: two different worlds

![Figure 1 from Yang et al. (2026): metric MDS of 500 unit-normalized adapters per method. Fine-tuned NTP-FT and QA-SFT adapters form broad shells, while D2L and especially SHINE adapters sit in compact regions.](/imgs/blogs/an-empirical-study-of-the-geometry-and-latent-space-composition-of-hypernetwork-fig1.webp)

Figure 1 runs metric multidimensional scaling (MDS) on the pairwise distances, which places points in 2D so that their 2D distances approximate the real ones. The fine-tuned adapters form broad rings. The hypernetwork adapters bunch up, and SHINE forms a tight cluster.

The numbers behind the picture are in the paper's Table 1:

| Backbone | Method | Average Frobenius norm | Within-method cosine | Top-1 energy |
| --- | --- | --- | --- | --- |
| Gemma2-2B | D2L | 30.2 | +0.144 | 15.5% |
| Qwen3-8B | SHINE | 209.4 | +0.888 | 88.8% |
| Gemma2-2B | NTP-FT | 5.6 | +0.005 | 0.6% |
| Qwen3-8B | NTP-FT | 8.5 | +0.001 | 0.2% |
| Gemma2-2B | QA-SFT | 3.5 | +0.014 | 1.5% |
| Qwen3-8B | QA-SFT | 6.1 | +0.025 | 2.6% |

Fine-tuned adapters for different passages are nearly orthogonal (cosine 0.001 to 0.025). D2L adapters share a modest common direction, and SHINE adapters almost all point the same way. Hypernetwork adapters are also far larger in norm, which is why the paper normalizes before comparing angles.

![Figure 2 from Yang et al. (2026): cumulative spectral energy of the stacked adapters versus rank K on a log scale. The hypernetwork curves rise far faster than the fine-tuned ones.](/imgs/blogs/an-empirical-study-of-the-geometry-and-latent-space-composition-of-hypernetwork-fig2.webp)

Figure 2 shows the same split as a spectrum. The hypernetwork curves sit far above NTP-FT and QA-SFT: a few global directions carry much of the energy. For SHINE the leading component dominates on its own.

![Pairwise distance between unit-norm adapters, placed on a number line from 0 (identical) to 1.414 (orthogonal): SHINE at 0.47, D2L at 1.31, QA-SFT and NTP-FT at about 1.40 to 1.41.](/imgs/blogs/an-empirical-study-of-the-geometry-and-latent-space-composition-of-hypernetwork-4.webp)

Converting the Table 1 cosines into distances (author-computed with $d = \sqrt{2(1-c)}$) makes the gap concrete: fine-tuned adapters at 1.40 to 1.41, against the orthogonal limit; D2L at 1.31; SHINE at 0.47.

### An observation the paper does not make: the two statistics are nearly one

The top-1 energy column and the cosine column track each other almost exactly: 88.8% and 0.888 for SHINE, 15.5% and 0.144 for D2L. This is not a coincidence, and it is worth knowing before treating them as two independent confirmations.

For $n$ unit vectors with average off-diagonal cosine $\bar c$, the normalized Gram matrix has trace $n$, and the Rayleigh quotient with the all-ones vector bounds its top eigenvalue from below:

$$
\frac{\lambda_1}{\sum_k \lambda_k} \;\ge\; \frac{\mathbf{1}^{\top} G\, \mathbf{1}}{n \cdot n} \;=\; \frac{1 + (n-1)\,\bar c}{n} \;\approx\; \bar c \quad \text{for large } n .
$$

With $n = 500$, the bound is 88.8% for SHINE and 14.6% for D2L (author-computed). The paper's top-1 energy is computed on the unnormalized Gram, so the match is approximate rather than exact, but the message is clear: a positive mean cosine forces a large uncentered top eigenvalue. The uncentered spectrum mostly measures one shared offset direction, not how many directions the documents vary along. A centered spectrum would separate "all adapters share a bias" from "adapters vary in few directions", and the paper does not report one.

That caveat does not undo the finding. It sharpens it: what hypernetwork LoRAs have, and fine-tuned LoRAs lack, is a large common component.

## Why that geometry decides where to merge

### The averaging problem

The simplest merge is to average the document updates. Its effect depends entirely on the angles. For $N$ unit vectors with average pairwise cosine $\bar c$, the squared length of the mean is

$$
\left\| \frac{1}{N}\sum_{i=1}^{N} u_i \right\|^2 = \frac{1}{N^2}\sum_{i,j} c_{ij} = \frac{1 + (N-1)\,\bar c}{N} .
$$

If the vectors are orthogonal ($\bar c = 0$), the mean has length ${1}/\sqrt{N}$. Each document's contribution is diluted by a factor of $N$, and the merged update is short. If the vectors are aligned, the mean keeps most of its length.

Worked example with $N = 4$ (author-computed): at $\bar c = 0.005$ the mean has length 0.50; at $\bar c = 0.144$ it has length 0.60; at $\bar c = 0.888$ it has length 0.96.

![Before and after: four near-orthogonal fine-tuned adapters average to a short arrow of length 0.50, while four aligned hypernetwork adapters average to an arrow of length 0.96.](/imgs/blogs/an-empirical-study-of-the-geometry-and-latent-space-composition-of-hypernetwork-1.webp)

The paper's argument follows: orthogonal LoRAs are attenuated by averaging and kept by concatenation only at growing size. Aligned adapters from a shared generator suggest composing earlier, in the space the generator decodes from.

### The analogy

Averaging two French translations letter by letter produces garbage; averaging their meaning and translating once can work. The hypernetwork head is the translator, the latent is the meaning, and the LoRA weights are the surface form. The paper calls adapters "decoded points on a structured adapter manifold". That is a hypothesis the experiments support indirectly, through merge quality, not something the paper measures.

## Part 2: Latent Merger

![Figure 3 from Yang et al. (2026): a shared frozen encoder maps each document to a latent; the trainable merger adds a gated, permutation-invariant residual to the latent mean; a frozen head decodes one fixed-rank LoRA.](/imgs/blogs/an-empirical-study-of-the-geometry-and-latent-space-composition-of-hypernetwork-fig3.webp)

### The math

Write $z_{i,p} \in \mathbb{R}^{D}$ for the latent of document $i$ at position $p$, where $D$ is the latent feature dimension. For D2L a position is one (block, layer, module, rank) entry; for SHINE it is one (layer, memory token) entry. The merger works independently at each position. With mean $m_p = \frac{1}{N}\sum_i z_{i,p}$ and Transformer residual $\Delta_p$, the merged latent is

$$
z_{\text{merge},p} = m_p + g \cdot \operatorname{Scale}(\Delta_p, m_p), \qquad \operatorname{Scale}(\Delta_p, m_p) = \Delta_p \cdot \frac{\operatorname{RMS}_D(m_p)}{\operatorname{RMS}_D(\Delta_p) + \epsilon},
$$

where $\operatorname{RMS}_D(x_p) = \sqrt{\tfrac{1}{D}\sum_{j=1}^{D} x_{p,j}^2}$ is computed only over the feature dimension, $g$ is a learned scalar gate, and $\epsilon$ is a small constant. The output projection starts at zero and $g$ starts at 0.1, so at initialization the merger is exactly latent averaging. Training can only move it away from the average if that helps.

Because the Transformer has no positional embeddings and its output is mean-pooled, the whole function is **permutation-invariant**: reordering the documents does not change the adapter. It is a learned set function. The bottleneck is 128 dimensions for D2L and 256 for SHINE, with 8 heads and an FFN of 512 or 1024.

### A worked example

![Toy Latent Merger at one latent position with D = 4: three document latents, their mean, a residual rescaled to the mean's RMS, gated by 0.1, and added back to give the merged latent.](/imgs/blogs/an-empirical-study-of-the-geometry-and-latent-space-composition-of-hypernetwork-3.webp)

Take three documents with 4-dimensional latents (toy numbers, author-chosen): (2, 0, 1, -1), (1, 1, 0, -1) and (0, 2, 2, -1). Their mean is (1, 1, 1, -1), with RMS 1. Suppose the Transformer proposes the residual (0.5, -0.5, 1.0, 0), whose RMS is about 0.61. Rescaling to RMS 1 gives (0.82, -0.82, 1.63, 0). Multiplying by $g = 0.1$ and adding to the mean gives (1.08, 0.92, 1.16, -1).

The merged latent stays close to the average. RMS matching means the gate, not the raw Transformer output, controls how far the merger strays, keeping the decoded adapter in a range the frozen head has seen.

### Training it

The merger is trained on SQuAD. Each step samples $N$ uniformly from {2, 3, 4, 5}, then $N$ distinct passages and one question per passage. The loss is knowledge distillation from the per-document oracle:

$$
\mathcal{L}_{\text{KL}} = \frac{1}{|\mathcal{M}|}\sum_{(i,t)\in\mathcal{M}} \operatorname{KL}\!\left(p_{i,t}^{\text{oracle}} \,\big\|\, p_{i,t}^{\text{merge}}\right),
$$

where $\mathcal{M}$ is the set of answer-token positions across the tuple, $p^{\text{oracle}}_{i,t}$ is the next-token distribution of the base model with document $i$'s own adapter, and $p^{\text{merge}}_{i,t}$ is the distribution with the single merged adapter, both under teacher forcing on the gold answer at temperature 1. The student must match, for every question, what the adapter for that question's own document would have said.

Training is light: 4,000 steps for D2L and 2,000 for SHINE, AdamW at learning rate ${5 \times 10^{-5}}$, batch size 2, cosine decay. The paper says the main experiments fit on one A100.

## The baselines

Every method except the oracle must produce one LoRA dictionary used for all questions in the tuple.

| Family | Method | Output rank | What it does |
| --- | --- | --- | --- |
| Reference | Oracle | r per question | Each question uses its own document's adapter. Not a merge. |
| Rank concatenation | Unscaled concat | Nr | Stack factors, so the update is the sum of all updates. |
| | ${1}/N$ scaled concat | Nr | Same, divided by N: the mean update at full rank. |
| | Norm-preserving | Nr | Sum, rescaled to the average single-adapter Frobenius norm. |
| Weight and factor space | Factor average | r | Average A and B separately (not the same as averaging the update). |
| | SVD compress | r | Average the dense updates, truncate to rank r by SVD. |
| | TIES, DARE | Nr | Trim or drop entries, then mean-scaled concat. |
| Latent space | Latent average | r | Average latents, decode once. |
| | Latent Merger | r | Learned residual on the latent average, decode once. |

## Results

![Table 3 from Yang et al. (2026): D2L composition on SQuAD and MS MARCO for N = 2, 5, 10, token-overlap F1 times 100.](/imgs/blogs/an-empirical-study-of-the-geometry-and-latent-space-composition-of-hypernetwork-fig4.webp)

Evaluation uses held-out SQuAD validation tuples and out-of-distribution MS MARCO tuples with $N$ in {2, 5, 10}, scoring token-overlap F1 times 100 with 95% confidence intervals over 20 to 100 seeds. Note that $N = 10$ is outside the training range of 2 to 5.

![D2L on SQuAD: F1 versus number of documents merged for Latent Merger, latent average, SVD compress and unscaled concatenation, with the per-document oracle at 66.8 as a dashed line.](/imgs/blogs/an-empirical-study-of-the-geometry-and-latent-space-composition-of-hypernetwork-2.webp)

On D2L SQuAD, Latent Merger leads at every $N$, latent averaging is close behind, and SVD compression falls off faster. Unscaled concatenation, which keeps the most rank, drops from 30.9 to 0.6: summing ten full-magnitude updates drives the model off a cliff.

![Table 4 from Yang et al. (2026): SHINE composition on SQuAD and MS MARCO for N = 2, 5, 10.](/imgs/blogs/an-empirical-study-of-the-geometry-and-latent-space-composition-of-hypernetwork-fig5.webp)

SHINE shows a larger margin for the learned merger, and here unscaled concatenation fails even at $N = 2$ (12.2 F1), consistent with SHINE's adapters being both large in norm and strongly aligned, so their sum grows nearly linearly with $N$.

A compact summary of the headline cells:

| Setting | Oracle | Best non-latent baseline | Latent average | Latent Merger | Merger as % of oracle (author-computed) |
| --- | --- | --- | --- | --- | --- |
| D2L SQuAD N=2 | 66.8 | 48.5 (SVD) | 47.6 | 50.7 | 76% |
| D2L SQuAD N=10 | 66.8 | 20.0 (norm-preserving) | 18.6 | 21.0 | 31% |
| SHINE SQuAD N=5 | 56.8 | 29.5 (factor avg) | 30.6 | 39.8 | 70% |
| SHINE SQuAD N=10 | 56.8 | 24.7 (${1}/N$ concat) | 23.5 | 30.2 | 53% |
| D2L MS MARCO N=10 | 42.2 | 22.2 (norm-preserving) | 20.7 | 22.2 | 53% |
| SHINE MS MARCO N=10 | 38.1 | 26.0 (DARE) | 20.9 | 25.8 | 68% |

How to read it honestly:

- **The latent space does most of the work for D2L.** Training-free latent averaging is already competitive with or better than every weight-space method at $N \ge 5$. The learned merger adds 2 to 5 F1 on top, and at $N = 2$ its interval (50.7 ± 2.8) overlaps SVD compression (48.5 ± 2.8).
- **The learned merger matters more for SHINE.** At $N = 5$ it beats latent averaging by 9.2 F1 and at $N = 10$ by 6.7 (author-computed), well outside the intervals.
- **"Best or tied" includes real ties.** On D2L MS MARCO at $N = 10$ the merger ties norm-preserving concat at 22.2. On SHINE MS MARCO at $N = 10$, DARE scores 26.0 against 25.8. The paper says as much.
- **Rank is not capacity here.** None of the three concatenation variants is consistently competitive, even though they keep $N$ times the rank.

### Beyond the main tables

The appendix adds three useful checks.

- **Other D2L backbones.** On Mistral-7B and Qwen3-4B checkpoints, the merger beats latent averaging at every $N$, by a lot on Qwen3-4B (23.0 against 12.9 at $N = 2$). Interestingly, on these backbones latent averaging is no better than SVD compression, so the "latent space is smoother" story rests on the learned merger there, not on the latent space alone.
- **Larger $N$.** At $N = 50$, the merger scores 13.0 for D2L and 21.5 for SHINE, against closed-book scores of 10.6 and 5.0. A rank-8 D2L adapter holding fifty documents barely beats knowing nothing.
- **Latency.** At $N = 20$ the latent path takes 0.77 ms (D2L) and 44.5 ms (SHINE) on an H200, against about 1.7 seconds for SHINE's TIES and SVD compression.

### Ablations

KL distillation beats cross-entropy on gold answers at every $N$ for both systems (for example 29.8 against 24.7 on D2L at $N = 5$). On multi-hop 2WikiMultihopQA, a SQuAD-trained merger gives no gain over latent averaging (36.0% judge accuracy for both), while a merger trained on a mixture with an in-context teacher that reads both documents reaches 42.0%. The merger learns what its teacher shows it: per-document teachers cannot teach cross-document reasoning.

## Inconsistencies worth flagging

A careful read turns up a few things that do not line up.

1. **Table 4 and Table 5 disagree on SHINE.** Table 4 reports Latent Merger at 39.8 and 30.2 for SHINE SQuAD at $N = 5$ and $N = 10$. Table 5 lists the KL-trained merger at 40.6 and 32.3, and the **cross-entropy** merger at exactly 39.8 and 30.2. Either Table 4 reports the CE variant, or the tables come from different runs. The KL variant would look slightly better, so this does not flatter the method, but it should be fixed.
2. **D2L at $N = 2$ differs across tables.** Table 3 gives 50.7 ± 2.8 and Table 5 gives 51.5 ± 4.1 for what is described as the same KL merger on SQuAD validation.
3. **Oracle scores move between evaluation sets.** The main tables use oracles of 66.8 (D2L) and 56.8 (SHINE); the appendix SQuAD-2067 set gives 68.0 and 54.8. That is expected from a different sample, but the two sets should not be compared cell by cell.

## Critique

**What is strong.** The geometry comparison is clean: same passages, same metric, two different generators against two fine-tuning controls. The baseline suite includes honest rank-expanding baselines. The merger starts exactly at latent averaging, so every gain is attributable to the learned residual.

**What is weak.**

- **Geometry and method are linked by argument, not experiment.** The paper never shows that merging success tracks the alignment statistic, for example by comparing merge quality across generators with different cosines, or by trying latent merging on a hypernetwork trained to produce less aligned adapters.
- **The MDS shells are partly an artifact.** When all pairwise distances are nearly equal (about 1.41 for fine-tuned adapters), any 2D embedding has to place points on a ring. The "broad shell" is what MDS does with near-equidistant points, not evidence of shell-shaped structure.
- **Uncentered statistics conflate offset and variation.** As shown above, top-1 energy and mean cosine are close to the same number. A centered analysis would tell us whether the document-specific parts of hypernetwork adapters are also low-dimensional, which is the property that actually bears on merge interference.
- **The fixed-rank ceiling is severe.** Keeping a third of oracle F1 at $N = 10$, and barely beating closed-book at $N = 50$ for D2L, means this is a composition method for small sets, not yet a memory system for a stream.
- **Extractive QA only.** The paper names this limitation itself: conflicting sources and non-QA tasks are untested.

**What would change my mind.** If a centered spectral analysis showed that the document-specific residuals of D2L and SHINE adapters are as diffuse and orthogonal as fine-tuned LoRAs, then the geometric story would reduce to "the generator adds a shared bias", and the latent-merging gains would need a different explanation, most likely the head's nonlinearity rather than alignment. Conversely, a plot of merge gain against within-method cosine across several generators, with a clear positive slope, would make the geometry-to-method link convincing.

## What this means for interpretability

A hypernetwork turns an adapter from a free-floating weight delta into a coordinate on a learned map. Questions such as which documents interfere or which share a direction can then be asked in the latent space, where the generator has already organized them.

That echoes a theme from recent steering work on this site: geometry decides cost. In [When Is Rank-1 Steering Cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search), the alignment of contrastive differences predicts how hard a steering direction is to find. In [Grassmannian Geodesic Steering](/blog/paper-reading/ai-interpretability/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti), respecting the subspace structure keeps interventions on the set of valid states. Latent Merger applies the same instinct to parameters: operate in the coordinates where the objects actually live. For the systems side of carrying many adapters at once, see [multi-LoRA and adapter serving](/blog/machine-learning/model-serving/multi-lora-and-adapter-serving).

## References

- Yang, Y., Kang, M., Madaan, D., Hwang, S. J., and Ren, M. (2026). *An Empirical Study of the Geometry and Latent-Space Composition of Hypernetwork-Generated LoRAs.* NeurIPS 2026 poster: https://neurips.cc/virtual/2026/poster/148858. Full text read from arXiv 2611.33048v1 ("Latent Merger: Latent-Space Composition of Hypernetwork-Generated LoRAs"): https://arxiv.org/abs/2611.33048. Project page: agenticlearning.ai/latent-merger.
- Charakorn, R., Cetin, E., Uesaka, S., and Lange, R. T. (2026). Doc-to-LoRA: Learning to instantly internalize contexts. arXiv 2602.15902.
- Liu, Y., Wang, X., Mao, Y., Gelbery, Y., Maron, H., and Zhang, M. (2026). SHINE: A scalable in-context hypernetwork for mapping context to LoRA in a single pass. arXiv 2602.06358.
- Yadav, P., Tam, D., Choshen, L., Raffel, C., and Bansal, M. (2023). TIES-Merging: Resolving interference when merging models. NeurIPS 2023.
- Related on this site: [When Is Rank-1 Steering Cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search), [Grassmannian Geodesic Steering](/blog/paper-reading/ai-interpretability/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti), [Multi-LoRA and adapter serving](/blog/machine-learning/model-serving/multi-lora-and-adapter-serving).
