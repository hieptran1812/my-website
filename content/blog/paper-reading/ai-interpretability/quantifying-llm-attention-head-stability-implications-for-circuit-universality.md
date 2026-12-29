---
title: "Attention-head stability across seeds: what 1,210 retrained transformers say about circuit universality"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How to score whether a retrained transformer grows the same attention heads, why middle layers look least reproducible, and which parts of the evidence need a baseline before you rely on them."
tags: ["paper-reading", "mechanistic-interpretability", "attention-heads", "circuit-universality", "seed-stability", "adamw", "representation-similarity", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 16
paper:
  title: "Quantifying LLM Attention-Head Stability: Implications for Circuit Universality"
  authors: "Karan Bali, Jack Stanley, Praneet Suresh, Danilo Bzdok"
  venue: "ICML 2026 (read from arXiv v1, February 2026)"
  url: "https://arxiv.org/abs/2602.16740"
---

> [!tldr]
> - **Claim.** Retrain the same GPT-style architecture from different random seeds and the attention heads in middle layers are the hardest ones to find again. Early and late heads reappear much more reliably.
> - **Method.** For each head in one "anchor" model, take the most similar head in the same layer of another seed (cosine similarity of attention matrices), then average over seeds.
> - **Most useful result.** Training with AdamW (weight decay) instead of Adam lifts stability in deeper and attention-only models, with validation perplexity reported as roughly unchanged.
> - **Where it is weak.** There is no chance-level baseline, the cosine score has a floor that depends on prompt length, and several headline sentences are stronger than the paper's own figures.

Mechanistic interpretability usually studies one model. You find an induction head, a name mover or a "backup" head, draw a circuit, and write it up. The unstated assumption is that a colleague who trains the same architecture on the same data would find much the same thing.

That assumption is called **universality**, and it is rarely tested head by head. Bali, Stanley, Suresh and Bzdok test it by brute force. This post is based on arXiv 2602.16740 (version 1, dated February 2026); the paper is listed at ICML 2026, and I did not compare the camera-ready against it.

## The question, and why it is not trivial

The paper's framing is blunt: if two teams use the same architecture and the same data, do they end up with the same attention heads?

Comparing two trained networks is harder than it sounds. A layer's heads have no natural order. Head 3 in seed A might do the job of head 7 in seed B, and swapping them (with the matching weights) changes nothing about the model's outputs. This is **permutation symmetry**, and it means you cannot compare head 3 with head 3.

The internal vector spaces also differ. Two seeds can write the same information along different directions, so comparing raw activations or weights is meaningless without an alignment step.

The authors sidestep both problems by comparing **attention matrices**. For a prompt of $T$ tokens, a head produces a $T \times T$ table saying how much each position looks at each earlier position. Rows and columns are token positions, which are identical in every model that shares a tokenizer and a prompt. No rotation or basis choice enters.

That choice has a cost you should keep in mind for the rest of the post. An attention matrix says *where* a head looks, not *what it moves*. Two heads with identical attention can have completely different OV circuits, meaning they copy different information. So "stable" here means "attends the same way", a necessary condition for being the same component rather than a sufficient one.

## The population of models

The study trains 26 configurations. The core grid is depth 2, 4 or 8, with 8 or 16 heads per layer, with or without MLP blocks, and with Adam or AdamW. That gives 24 configurations, each trained with 50 seeds. Two more are a 12-layer, 12-head GPT-2 small (with Adam and with AdamW), trained with 5 seeds each.

By my arithmetic that is $24 \times 50 + 2 \times 5 = 1{,}210$ separately trained models. The small ones use a 2 billion token subset of C4. The GPT-2 small runs use 9 billion tokens of OpenWebText.

| Setting | 2, 4, 8 layer models | GPT-2 small |
| --- | --- | --- |
| Seeds per configuration | 50 | 5 |
| Data | C4 subset, 2B tokens | OpenWebText, 9B tokens |
| Learning rate, Adam | 1e-4 | 5e-05 |
| Learning rate, AdamW | 1e-4 | 1e-4 |
| Weight decay, AdamW only | 0.1 | 0.1 |
| Batch size and epochs | 5, one epoch | 5, one epoch |

The learning-rate rows come from the training config listings in the appendix. Look at the GPT-2 small column: the Adam and AdamW runs differ in learning rate by a factor of two, not only in optimizer. I return to this below, because it affects one of the two headline plots.

## Technique 1: the best-match stability score

**The problem.** We need one number per head that says "a retrained model also has a head like this", without knowing which head that is.

**The analogy.** You have a photo of one person and a group photo from a different event. You do not know which face to compare against, so you compare against all of them and keep the best resemblance. Then you repeat with many group photos and average.

**The mechanism.** Pick one seed as the anchor $m$. Take head $h_i$ in layer $l$ of that anchor. For another seed $n$, take each head $h_j$ in the same layer $l$.

On each prompt $p$ from a fixed prompt set $\mathcal{P}$, flatten both attention matrices into vectors and take their cosine similarity:

$$
s^{(m,n)}_{(h_i,h_j)}(p) = \cos\Big(\mathrm{vec}\,A^m_{h_i}(p),\; \mathrm{vec}\,A^n_{h_j}(p)\Big)
$$

Here $A^m_{h_i}(p)$ is the $T \times T$ post-softmax attention matrix of head $h_i$ in model $m$ on prompt $p$, and $\mathrm{vec}$ stacks its entries into one long vector. Because attention weights are never negative, this cosine lies between 0 and 1.

Average over prompts, then keep the best candidate:

$$
s^{(m,n)}_{h_i} = \max_{h_j \in \{1,\dots,H^n\}} \; \frac{1}{|\mathcal{P}|} \sum_{p \in \mathcal{P}} s^{(m,n)}_{(h_i,h_j)}(p)
$$

$H^n$ is the number of heads in that layer of model $n$. Finally average across all the other seeds, where $N$ is the number of seeds:

$$
S^{(m)}_{h_i} = \frac{1}{N-1} \sum_{n \neq m} s^{(m,n)}_{h_i}
$$

The layer score $S^{(m)}_l$ is the plain mean of $S^{(m)}_{h_i}$ over the heads in layer $l$.

**A tiny worked example.** Take four tokens and two idealised heads. A previous-token head puts all its attention on the token just before (the first token attends to itself). A first-token head always looks at token one. Each matrix has four ones. They agree on rows 1 and 2, so the dot product is 2, each norm is $\sqrt{4} = 2$, and the cosine is $2 / (2 \times 2) = 0.5$.

![Two 4 by 4 attention grids, a previous-token head and a first-token head, share two lit cells and score 0.50; the anchor head then keeps the highest score among three candidate heads](/imgs/blogs/quantifying-llm-attention-head-stability-implications-for-circuit-universality-1.webp)

**When it fails.** The matching is not one to one. Several anchor heads can all pick the same head in the other seed, and nothing penalises that. The paper presents this as an advantage because it avoids Hungarian assignment (the standard algorithm for optimal one-to-one pairing). A score of 0.95 for eight anchor heads could still mean the other seed has one such head, not eight.

The maximum also grows with the number of candidates. A 16-head layer offers twice as many chances to find a lookalike as an 8-head layer, even if all candidates are random. Any comparison between the 8-head and 16-head variants carries that bias.

## Result 1: a dip in the middle

The flagship plot is an 8-layer, 8-head model with MLPs.

![Figure 2 from Bali et al. (2026): per-head stability heatmap over 8 layers and 8 heads, and the layer-mean curve with a minimum at layer 5](/imgs/blogs/quantifying-llm-attention-head-stability-implications-for-circuit-universality-fig1.webp)

Layer 1 heads score between 0.946 and 0.978. Layer 5 heads score between 0.589 and 0.708. Layer 7 recovers to a mean near 0.87.

The text says that $S_5$ "drops to ≈ 0.70, down from 1.0 in layer 1". The figure does not agree. Averaging the printed layer-5 cells gives 0.643, which matches the plotted point, and layer 1 averages 0.970. My numbers are computed from the heatmap, and they suggest the drop is slightly larger than the sentence says. Layer 6 averages about 0.705, so the "0.70" may refer to the wrong column.

The heatmap also shows something the layer mean hides. Layer 6 is unstable on average, yet its head 7 scores 0.953. Layer 2 is mostly stable, yet heads 2 and 6 fall below 0.80. Reproducibility is a property of individual heads, and depth only shifts the odds.

Across configurations the authors report that the gap between the most and least stable layer, $\Delta S = S_{l_{\max}} - S_{l_{\min}}$, widens with depth, most visibly at 8 and 12 layers. In the 8 and 12 layer models the least stable layer tends to sit at relative depth 0.4 to 0.8.

The paper also recomputes the curve with prompts of 5 to 50 tokens. Stability falls as prompts get longer, most in the middle layers. The authors read this as longer prompts giving heads more room to disagree. That may be true, but the metric itself moves with length, which is the next point.

## A baseline the paper does not give you

A similarity of 0.70 is only informative if you know what two unrelated heads would score. The paper reports no such number: no comparison between random initialisations, no comparison with a shuffled head, no within-model baseline.

Some simple cases show why this matters. The following are my own calculations on idealised heads, not measurements from the paper.

Take a head that attends uniformly to everything it can see (row $k$ puts weight $1/k$ on each of $k$ positions) and compare it with the first-token head. The dot product is $\sum_{k=1}^{T} 1/k$, which is the harmonic number $H_T$. The squared norm of the uniform matrix is also $H_T$, and that of the first-token matrix is $T$. So the cosine is

$$
\cos = \sqrt{H_T / T}
$$

At $T = 5$ this is 0.68. At $T = 10$ it is 0.54, and at $T = 50$ it is 0.30. Two heads with nothing functionally in common start near the middle layers' "unstable" scores on short prompts.

For a previous-token head against a first-token head the dot product is always 2 and both norms are $\sqrt{T}$, so the cosine is $2/T$: 0.40 at 5 tokens and 0.04 at 50.

![Line chart of idealised cosine similarity falling as prompt length grows from 5 to 50 tokens, for a uniform-versus-first-token pair and a previous-token-versus-first-token pair](/imgs/blogs/quantifying-llm-attention-head-stability-implications-for-circuit-universality-2.webp)

Both curves fall with length although neither head changed. A best-match score therefore has a floor that depends on $T$ and on how diffuse the heads are, and then takes a maximum over 8 or 16 candidates on top of that floor. The observed drop with prompt length could be a real loss of agreement, a shrinking floor, or both. Separating them needs a null curve at each length.

The same concern touches the high scores. Early layers often hold heads with very rigid patterns, such as previous-token or first-token attention, which any seed will produce. Near-1.0 stability there is real, but it is the least surprising kind.

## Result 2: where do the best matches come from?

The paper also drops the same-layer restriction. Every anchor head may match any head in any layer of the other seed. The average score rises a little, as it must with more candidates, and the shape stays similar. The authors then record which layer each best match came from.

![Figure 3 from Bali et al. (2026): row-normalised alignment matrix from anchor layer to the layer of the best-matching head](/imgs/blogs/quantifying-llm-attention-head-stability-implications-for-circuit-universality-fig2.webp)

The paper describes "strong diagonal dominance, that is, most heads match to a similar layer". Read the rows and the story is more interesting than that.

The diagonal entry is the largest in only three of eight rows (layers 1, 2 and 3). From layer 4 upward, the most common best match is somewhere else. Layer 5 anchors land in layer 4 43% of the time and in their own layer 20%. Layer 8 anchors land in layer 2 52% of the time and in layer 8 33%. The mean diagonal entry, by my arithmetic, is 0.45.

![Grouped bars per anchor layer comparing the share of best matches in the same layer with the share in the largest single other layer, with the other layer winning from layer 4 upward](/imgs/blogs/quantifying-llm-attention-head-stability-implications-for-circuit-universality-3.webp)

So "similar layer" is defensible if "similar" means a band that drifts earlier with depth. It is not defensible as "same layer". Two readings are possible. Either heads really do migrate between layers across seeds, or many late heads have diffuse, generic attention that resembles diffuse early heads. The second reading fits the floor argument above, and the layer-8-to-layer-2 jump is hard to explain otherwise. The paper does not test which it is.

This matters for the main score too. The same-layer constraint in the headline metric excludes exactly the matches that the unconstrained version says are often best.

## Result 3: unstable layers are also the most distinct

Inside one model, the authors compare each head with every other head in its layer and average the similarities. They call this **commonness**:

$$
\mathrm{Commonness}(h_i) = \frac{1}{H} \sum_{h_j \in \{1,\dots,H\}} \bar{C}_{(h_i,h_j)}
$$

$\bar{C}_{(h_i,h_j)}$ is the prompt-averaged cosine between two heads of the same model, and $H$ is the number of heads in the layer. High commonness means the head has near-duplicates beside it.

Commonness follows the stability curve: high in early and late layers, lowest in the middle. The natural reading is that redundancy buys reproducibility. If a layer holds several copies of a pattern, any seed is likely to grow at least one of them. A one-off pattern has to be rediscovered exactly.

As written, the sum runs over all $H$ heads, including $h_i$ itself, which contributes a similarity of 1. That adds $1/H$ to every score, which is 0.125 for 8 heads and 0.0625 for 16. It does not change the shape within one architecture, but it does distort comparisons between head counts.

## Result 4: query-weight norm and AdamW

Looking for a cause, the authors checked the query, key, value and output matrices and the pre-attention LayerNorm. The clearest signal was the query projection: layers with a larger mean query-weight norm tend to be less stable.

This suggests a mechanism. Query weights set how sharp the attention logits are, so uncontrolled norm growth could push different seeds into different sharp patterns. If so, weight decay should help. The authors trained a mirror set with AdamW, which applies decay directly to the weights instead of folding it into the gradient.

![Figure 6 from Bali et al. (2026): layer-wise stability for Adam and AdamW in the 8-layer model and in GPT-2 small](/imgs/blogs/quantifying-llm-attention-head-stability-implications-for-circuit-universality-fig3.webp)

The reported pattern is a clear gain for 8 and 12 layer MLP models and for all attention-only models, and a small gain for shallow MLP models. Validation perplexity on wikitext-2 stays nearly unchanged, and activation norms drop under AdamW.

My estimates from the plotted points put the 8-layer mean at about 0.82 with Adam and 0.86 with AdamW. The worst layer improves much more, from 0.64 to 0.75.

The gain is not uniform, though. In the 8-layer plot AdamW is *lower* than Adam at layer 3 (0.82 against 0.85) and at layer 7 (0.75 against 0.87). The minimum also moves from layer 5 to layer 7. The paper states that optimizer choice has no significant effect on where the least stable layer falls. Its own representative example is a counterexample, although one example does not overturn an aggregate.

The GPT-2 small panel looks cleaner, with AdamW above Adam at every layer (mean about 0.89 against 0.82). That panel is the confounded one: the AdamW runs use a learning rate of 1e-4 and the Adam runs 5e-05. The gap may come from decay, from the larger step size, or both. With only 5 seeds per arm, it is also the noisiest comparison in the study.

Still, the direction is consistent across many configurations where the learning rate was matched. If you plan to train models that someone will reverse engineer, turning on weight decay is a cheap step that costs little on the evidence shown.

## Result 5: the residual stream is steadier

If heads differ this much, why do seeds behave so similarly? The authors compare the residual stream after each attention sublayer using **CKA** (centered kernel alignment) with an RBF kernel. CKA asks whether two sets of activations place the same prompts near each other, and it ignores rotations of the space.

![Figure 9 from Bali et al. (2026): residual-stream CKA across 8 layers for Adam and AdamW, staying between about 0.87 and 0.94](/imgs/blogs/quantifying-llm-attention-head-stability-implications-for-circuit-universality-fig5.webp)

The residual stream scores between roughly 0.87 and 0.94 at every layer, with no mid-depth dip and no major optimizer effect.

The conclusion that the residual stream is "much more stable than the attention heads" compares two different rulers. One number is CKA over residual activations. The other is a best-match cosine over attention maps. Their scales, floors and invariances differ, so 0.92 on one is not comparable with 0.64 on the other. The solid statement is narrower: residual-stream similarity is flat across depth while head-match similarity is not.

That narrower statement is still useful. It fits the familiar picture where the residual stream is a shared workspace that many components can write into, so different divisions of labour can sum to similar contents.

## Result 6: do unstable heads matter?

To link stability to function, the authors zero out each head in turn and measure the change in perplexity, $\Delta\mathrm{PPL}_{h_i} = \mathrm{PPL}_{\text{ablated}}(h_i) - \mathrm{PPL}_{\text{baseline}}$. Within each layer they then correlate head stability with $\Delta\mathrm{PPL}$. A negative correlation means the less stable heads hurt more when removed.

![Figure 10 from Bali et al. (2026): per-layer correlation between head stability and post-ablation perplexity change, with a downward trend line](/imgs/blogs/quantifying-llm-attention-head-stability-implications-for-circuit-universality-fig4.webp)

The abstract says unstable heads in deeper layers become more functionally important than their peers. The plot supports a weaker claim.

Reading the points, the correlations are roughly 0.21, 0.39, 0.86, 0.58, −0.18, −0.17, −0.85 and −0.04. Their mean is about +0.10, so the "aggregate trend is negative" sentence is true of the fitted slope, not of the correlations themselves.

Each correlation also uses very few points, one per head. Assuming this is an 8-head model, $|r|$ has to exceed about 0.71 to clear a two-sided 5% threshold with 8 points. Only layer 3 (positive) and layer 7 (negative) do. The paper itself calls the per-layer values small and noisy. I would treat this as a hypothesis worth a larger test, not a finding.

The final analysis embeds every head from every architecture into one t-SNE map and colours it by relative depth. Heads at similar depth fall near each other across architectures. It is a pleasant picture, but qualitative.

## What I would take from it

**Strong.** The scale is the real contribution. Fifty seeds per configuration is far more than interpretability work usually has, and the mid-depth dip appears in the representative 8-layer and 12-layer curves. The metric is simple enough to rerun on your own models in an afternoon.

**Also strong.** The optimizer result is actionable and mostly controlled. It suggests that reproducibility of internals is something a training recipe can influence without paying in perplexity.

**Weak.** There is no null baseline, so absolute scores cannot be interpreted. Matching is many to one. The ablation correlation is underpowered. The GPT-2 small optimizer comparison mixes two changes.

**Not tested.** Attention similarity is not circuit identity. The study never asks whether a specific circuit, such as induction or indirect object identification, survives a reseed. A circuit could be reproducible as a function while being spread over different heads. Work that tracks circuits by behaviour, such as [circuit consistency across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale), found that algorithms can persist while the heads implementing them change.

**Smaller inconsistencies.** Figure 12 in the appendix is a per-head heatmap over pair refits, but carries the residual-stream caption. The text mentions 50 pair refits where the score formula averages over $N - 1 = 49$.

**What would change my mind.** I would accept the mid-depth dip as a fact about learned structure if it survived three controls: subtracting a matched null (best match against heads from an untrained or prompt-shuffled model) per layer and prompt length, replacing the max with one-to-one assignment, and rerunning GPT-2 small with equal learning rates. If the dip disappears after null subtraction, the story is about attention entropy rather than universality.

For your own work, the practical rule is simple. Before claiming a head-level circuit, retrain or load a few other seeds and check whether your heads have counterparts, against a baseline. If they sit in a middle layer and look unlike their neighbours, expect the answer to be no more often. Methods that [test a proposed circuit as a hypothesis](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms) or that [label head roles by causal intervention](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in) are natural complements, since both look at what a head does rather than where it looks.

## References

- Karan Bali, Jack Stanley, Praneet Suresh, Danilo Bzdok. [Quantifying LLM Attention-Head Stability: Implications for Circuit Universality](https://arxiv.org/abs/2602.16740). arXiv:2602.16740, ICML 2026.
- Code: [karanbali/attention_head_seed_stability](https://github.com/karanbali/attention_head_seed_stability). Weights are listed on Hugging Face under the same name.
- Related on this site: [LLM circuit analyses are consistent across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale), [Hypothesis testing the circuit hypothesis in LLMs](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms), [Causal head gating](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in), [Universal sparse autoencoders](/blog/paper-reading/ai-interpretability/universal-sparse-autoencoders-interpretable-cross-model-concept-alignment).
