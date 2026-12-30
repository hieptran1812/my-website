---
title: "Do Value Vectors in Deep Layers Need the Residual Stream? Bank of Values, Explained"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "An EMNLP 2026 paper replaces the value projection in the last third of a transformer's layers with a per-token lookup table. What it shows, what it costs, and what it does not yet prove."
tags: ["paper-reading", "ai-interpretability", "attention", "value-vectors", "residual-stream", "bank-of-values", "kv-cache", "transformer-architecture", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Do Value Vectors in Deep Layers Need Context from the Residual Stream?"
  authors: "Muyu He, Yuchen Liu, Qingya Huang, Li Zhang"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.1784/"
---

> **TL;DR**
>
> - A standard attention layer computes queries, keys and values from the residual stream, which by deep layers is full of context from other tokens.
> - This paper finds that in the **last third** of layers, the value vector can be a fixed function of the token id alone, with no loss and often a small gain.
> - The resulting design, **Bank of Values (BoV)**, stores one learned value vector per vocabulary token per deep layer. Attention weights still use context; the thing being moved does not.
> - At 780M parameters and 100B training tokens, validation loss drops from 0.671 to 0.663 bits per byte and the 21-benchmark average rises from 0.334 to 0.351.
> - The catch the paper does not state: by my count, the tables raise the parameter count by about 49% at 780M.

Here is a question about transformers that sounds too basic to still be open. Each attention layer builds a query, a key and a value per token, all linear projections of the residual stream. Should the value really be one of them?

Queries and keys plausibly need context, because they decide who attends to whom. The value is different. It never takes part in any comparison between tokens. It is just the payload that gets carried from one position to another.

The paper by He, Liu, Huang and Zhang asks whether that payload needs to know anything about its surroundings. Their answer, for deep layers, is mostly no. This post walks through the mechanism, the evidence, and the places where I would push back.

The version I read is the ACL Anthology PDF (2026.emnlp-main.1784, revision 2). Every number below comes from it unless I label it as author-computed, meaning computed by me.

## The setup: what a value vector is for

Think of attention as a library with a fast librarian. The query is your request, each key is the label on a book's spine, and the value is the content you walk away with. The librarian matches your request against every spine and hands you a weighted blend of the contents.

The **residual stream** is the running sum of everything the network has written so far about a token. At the input it holds only the token embedding. After many layers it holds that embedding plus every attention and MLP output, many of which describe neighbouring tokens.

The paper writes the input to block $i$ as $x_i$, the normalized residual stream, and writes $x_0$ for the normalized embedding:

$$x_0 = \mathrm{RMSNorm}(e), \qquad Q = x_i W_Q, \quad K = x_i W_K, \quad V = x_i W_V .$$

Here $e$ is the $T \times d$ matrix of token embeddings, $T$ is the sequence length, $d$ is the hidden width, and $W_Q, W_K, W_V$ are $d \times d$ weight matrices. RMSNorm rescales each vector to unit root-mean-square size. The key fact is that $x_0$ knows only which token sits at each position, while $x_i$ for large $i$ knows a lot about the whole prefix.

Each head $h$ then computes

$$O^{(h)} = \mathrm{softmax}\!\left(\frac{Q^{(h)} K^{(h)\top}}{\sqrt{d_h}}\right) V^{(h)},$$

with $d_h = d/H$ the width per head and $H$ the number of heads. The softmax term is a $T \times T$ table of weights (causally masked). Multiplying it by $V^{(h)}$ blends the value rows.

So there are two separate questions inside one layer. Where do the weights come from, and what gets blended? This paper leaves the first alone and changes only the second.

![Standard attention, a copied first-layer value, and Bank of Values drawn side by side as stacks of transformer blocks](/imgs/blogs/do-value-vectors-in-deep-layers-need-context-from-the-residual-stream-fig1.webp)
*Figure 1 from the paper (He et al., 2026). Standard attention computes the value from the residual stream; SVFormer copies the first layer's value upward; BoV looks it up from a per-layer table keyed by token id.*

## Why anyone would suspect the answer is no

Two lines of earlier work point in the same direction. Value Residual Learning mixes the first layer's value vector into deeper layers. Other designs add a small token-keyed table to the standard value. All report gains, which suggests deep layers want more of the original token identity in the payload.

The opposite extreme had also been tried. SVFormer reuses the first layer's value in **all** later layers, and SkipV1Former reuses parts of it. Both were reported to lose to standard attention.

The authors read this pair of results as a missing experiment. Gains came from adding token information on top of the context-dependent value. Losses came from removing context everywhere at once. Nobody had isolated what happens when you remove it **only** in deep layers.

## The ablation grid

The first half of the paper is a controlled sweep on a 12-layer, 135M-parameter GPT-2-style model built on a simplified nanochat. Every variant trains on the same compute budget of $1.50 \times 10^{18}$ FLOPs, about 1.97B tokens. The metric is validation loss in **bits per byte** (BPB), lower is better.

The authors call the context-free replacement $\tilde{V}$, and give it two possible sources:

- $V_1$, the value vector from the first attention layer, shared by all target layers.
- $x_0 W_V$, the target layer's own value matrix applied to the raw token embedding.

The second is the more expressive one, because each layer gets its own projection. Both depend only on the token at that position.

They then vary four things: replace $V$ or add to it, fix the mixing coefficient or learn it, choose the source, and choose which layers to touch.

| Row | Value used | Target layers | Coefficient | Val. BPB |
| --- | --- | --- | --- | --- |
| 1 | $V$ (baseline) | none | none | 0.854 |
| 2 | $V$ | last 4 | learned | 0.858 |
| 3 | $V_1$ | all 12 | fixed 1 | 0.872 |
| 4 | $V_1$ | every 2nd | learned | 0.851 |
| 5 | $V_1$ | last 4 | fixed 1 | 0.849 |
| 6 | $V_1$ | last 4 | learned | 0.847 |
| 7 | $x_0 W_V$ | every 2nd | learned | 0.849 |
| 8 | $x_0 W_V$ | last 4 | fixed 1 | 0.847 |
| 9 | $x_0 W_V$ | last 4 | learned | 0.845 |
| 11 | $V + V_1$ | last 4 | learned | 0.848 |
| 13 | $V + x_0 W_V$ | last 4 | learned | 0.845 |

The table is Table 1 of the paper, with rows 10 and 12 (fixed 0.5 mixing, losses 0.849 and 0.848) omitted for space.

![Twelve-layer strips showing which layers have their value replaced in each variant, next to validation loss bars](/imgs/blogs/do-value-vectors-in-deep-layers-need-context-from-the-residual-stream-2.webp)
*Redrawn from the paper's Table 1. Shaded cells are layers whose value is replaced. Replacing everywhere hurts; replacing only the last four helps.*

Read it in three comparisons.

**Depth is the whole story.** Row 3 replaces the value in every layer and lands at 0.872, clearly worse than the baseline's 0.854. Row 5 makes the identical replacement in the last four layers only and lands at 0.849. Rows 4 and 7, every second layer, also beat the baseline, though by less than the last-four rows.

**Context adds nothing once the token is available.** Row 9 uses $x_0 W_V$ alone and reaches 0.845. Row 13 keeps $V$ and adds $x_0 W_V$ and also reaches 0.845. The contextual term is redundant here.

**Per-layer projections beat one shared one.** Rows 8 and 9 beat rows 5 and 6 by 0.002. That is consistent with each layer wanting its own view of the token.

These are single runs with no error bars. I would trust the large effect (0.854 against 0.872) but treat the ranking among last-four variants as suggestive.

## What the learned coefficients say

In the learned variants, each source is multiplied by an unbounded scalar, one per target layer. The sizes of those scalars are a cheap readout of what the model prefers.

![Three line charts of learned mixing coefficients across layers 8 to 11 for the substitutive and additive variants](/imgs/blogs/do-value-vectors-in-deep-layers-need-context-from-the-residual-stream-fig2.webp)
*Figure 2 from the paper (He et al., 2026). Coefficients on the context-free sources climb to about 12 by the last layer; in panel (a) the coefficient on plain V sits near zero or below.*

In panel (a), the context-free sources get coefficients above 2 that rise past 10 in the final layer. In panels (b) and (c), they also reach magnitudes above 10 at layer 11, although in (c) the sign flips to negative.

Two details are worth slowing down on, because the text smooths them over. The paper says several layers drive the coefficient on $V$ toward zero in the additive variants. In panel (b) as plotted, the $V$ coefficient stays around 1 to 2 at all four layers, and in panel (c) only layer 10 is clearly near zero.

The second detail is stranger. In panel (a) the teal line is row 2, plain $V$ with a learned scale, and it sits at about zero for layers 8 to 10 and is negative at 11. Row 2 is also the one variant with a scalar added and nothing else, and it scores worse than the baseline.

I would not conclude that those layers are switched off, since a small scalar can be offset by larger output weights and the plot cannot resolve values like 0.01. But it does mean the scalar is interacting with optimization in ways the paper does not examine. Coefficient size is a hint about preference, not a measurement of importance.

## Bank of Values: turning the finding into an architecture

Here is the observation that makes the design. If the value in a deep layer is $x_0 W_V$, then it depends only on model parameters and the token id. For a token with id $i$, it is

$$v_i = \mathrm{RMSNorm}(e_i)\, W_V ,$$

where $e_i$ is that token's embedding row. This does not change with the sentence, so there is no reason to compute it at run time at all. You can store it.

BoV stores one table per target layer, $E_v \in \mathbb{R}^{|\mathcal{V}| \times d}$, where $|\mathcal{V}|$ is the vocabulary size and row $i$ is token $i$'s value. At position $p$, with token id $i_p$, the value is

$$v_p = \gamma_v \, E_v[i_p],$$

with $\gamma_v$ a learned scalar per layer. The matrix $W_V$ is gone from those layers.

The table is then trained freely. It is initialized by writing $x_0 W_V$ for every token into its row, so the first forward pass matches the projection-based layer exactly. After that, rows drift independently, updated by AdamW at learning rate 0.15, while the other matrices use the Muon optimizer at 0.02.

![One deep attention head with the same weights in both panels, comparing context-mixed values with rows fetched from a token table](/imgs/blogs/do-value-vectors-in-deep-layers-need-context-from-the-residual-stream-1.webp)
*A redraw of one deep head reading three earlier tokens. The attention weights are identical on both sides; only the payload changes from a context-mixed vector to a clean table row (the learned scalar is not drawn).*

### A tiny worked example

Take a head at the current position attending to three earlier tokens, "The", "bank", "river", with weights 0.1, 0.6 and 0.3. Suppose, for illustration, the table holds two-dimensional rows: The $= (1, 0)$, bank $= (0, 1)$, river $= (1, 1)$.

The head output before the scalar is

$$0.1\,(1,0) + 0.6\,(0,1) + 0.3\,(1,1) = (0.4,\ 0.9),$$

and with $\gamma_v = 2$ it becomes $(0.8, 1.8)$. The numbers are mine, not the paper's.

Now change the sentence so that "bank" is about money. In BoV, the row for "bank" is the same as before. What can change is the weights, because queries and keys still read the contextual residual stream. The head can look somewhere else, but it cannot carry a disambiguated "bank" away from that position.

This is the sharpest way to state what is lost. A deep BoV layer can move **which tokens** are relevant, weighted by context. It cannot move anything **computed about** those tokens by earlier layers.

That information is not destroyed. It stays in the residual stream at its own position and feeds later queries, keys and MLPs, but cannot travel through a deep value path.

## Results at two scales

The main experiment is a 24-layer, 780M model, with the last 8 layers using BoV. Two budgets are reported.

| Run | Baseline BPB | BoV BPB | Baseline CORE | BoV CORE |
| --- | --- | --- | --- | --- |
| 780M, 8B tokens (same FLOPs) | 0.722 | 0.714 | 0.260 | 0.272 |
| 780M, 100B tokens | 0.671 | 0.663 | 0.334 | 0.351 |

**CORE** is the unweighted average over 21 downstream benchmarks from the DCLM suite, each rescaled so that random guessing scores zero. Higher is better.

One labelling point matters. The paper calls the comparison FLOP-controlled. The 100B run fixes tokens instead, and lists $4.78 \times 10^{20}$ FLOPs for the baseline against $4.66 \times 10^{20}$ for BoV, about 2.5% less for BoV. The advantage there is slightly understated, not inflated.

![Validation loss against training tokens for the baseline, BoV and three other variants at 135M and 780M](/imgs/blogs/do-value-vectors-in-deep-layers-need-context-from-the-residual-stream-fig3.webp)
*Figure 4 from the paper (He et al., 2026). BoV ends lowest at both scales. Replacing the value in every layer (purple) is far behind.*

The 780M panel is more informative than the 135M one. There BoV pulls clearly below the $x_0 W_V$ variant, whereas at 135M the two curves nearly coincide.

That gap is interesting because the two have the same expressive power at initialization and in principle. The authors suggest that BoV's lower cost per token lets it see more tokens under a fixed budget. My own reading is that this cannot be the only factor, since the token difference is around 2.4% (author-computed from 8.39B against 8.19B).

The two also differ in parametrization and optimizer. A free table row can move for one token without moving any other, while $W_V$ couples every token. That is a second candidate explanation that the paper does not separate out.

### The benchmarks, one at a time

![Diverging bar chart of the change in score on each of 21 benchmarks, with sixteen positive and five negative](/imgs/blogs/do-value-vectors-in-deep-layers-need-context-from-the-residual-stream-4.webp)
*Redrawn from the paper's Table 6 (780M, 100B tokens). Sixteen benchmarks go up and five go down; the largest single move is a drop on AGIEval LSAT-AR.*

At 100B tokens, 16 of 21 benchmarks improve. The biggest gains are Repeat-Copy (up 0.094, from zero), CommonsenseQA (up 0.086) and Dyck languages (up 0.067). The biggest loss is AGIEval LSAT-AR, down 0.113, from 0.300 to 0.187.

At the smaller 8B budget the picture is weaker: 13 up and 8 down by my count of Table 5. LSAT-AR moves **up** by 0.026 there. A benchmark that swings that much in both directions is probably noisy, so I would not build a story on it either way.

A small reporting puzzle: if you average the 21 per-task numbers in Table 6, you get about 0.460 for the baseline and 0.475 for BoV, not 0.334 and 0.351 (author-computed). The per-task columns look like raw accuracies, while CORE is centred. The paper's text says it reports centred accuracy for each task, so treat the per-task values with that in mind.

## Against the earlier methods

The paper trains competing designs at 780M with the same FLOP budget.

| Value used | Layers | BPB | CORE |
| --- | --- | --- | --- |
| $V$ (baseline) | none | 0.722 | 0.260 |
| $E_v$ table (BoV) | last third | 0.714 | 0.272 |
| $x_0 W_V$ | last third | 0.719 | 0.259 |
| $V_1$ | last third | 0.718 | 0.242 |
| $V_1$ | every layer | 0.741 | 0.210 |

Only BoV beats the baseline on CORE. The other variants improve loss at the last-third setting but not the benchmark average. This is a useful caution: the small loss gains from the simpler substitutions did not transfer to downstream tasks at this size.

There is one more competitor, the additive form used in modded-nanogpt, where a table is added to the standard value: $V + E_v[i]$. It reaches 0.712 BPB and 0.268 CORE, against 0.714 and 0.272 for BoV. So the additive form is slightly **better** on loss and slightly worse on CORE.

The paper says BoV does better on most benchmarks, but by my count of Table 7 it is 10 wins, 8 losses and 3 ties, which I would call a draw. The additive baseline also follows its original implementation (every second layer, input-dependent bounded coefficients), so it is not a single-variable comparison.

So BoV **matches** the best additive method while dropping the computed value, which is what the abstract claims.

## Which parts of the design matter

The authors remove one piece at a time on the 135M model.

![Cache memory saved against context length, and validation loss curves for five ablations of the design](/imgs/blogs/do-value-vectors-in-deep-layers-need-context-from-the-residual-stream-fig4.webp)
*Figure 5 from the paper (He et al., 2026). Left, cache savings turn positive only past the vocabulary size. Right, targeting every layer hurts far more than any other change.*

In order of damage:

- **Tables in every layer** is by far the worst. This repeats the depth finding with learned tables instead of projections.
- **One shared table** across deep layers is clearly worse than one per layer.
- **Removing the scalar** $\gamma_v$ is slightly worse.
- **Adding $V$ back** is very slightly better than BoV, which the authors read as marginal.

The last point is the cleanest piece of evidence for the title question. With a free table in place, the contextual value contributes a sliver.

## The cost the paper does not state

The paper's memory argument concerns the inference cache. A standard decoder keeps $K$ and $V$ for every past token in every layer. BoV keeps only token ids for the deep layers and gathers their values from the table when needed. The saved entries are

$$\Delta_{KV} = \frac{L}{3}\, d\,\big(T - |\mathcal{V}|\big),$$

where $L$ is the number of layers. It is negative until the context $T$ exceeds the vocabulary size, here 32,768.

Worked example, author-computed for the 780M model in bf16 (2 bytes per number). One cached token costs $8 \times 1536 \times 2 \approx 24.6$ KB of deep-layer values. The tables cost $8 \times 32{,}768 \times 1536 \times 2 \approx 805$ MB. The two cross at exactly 32,768 cached tokens.

One point in BoV's favour that the equation hides: the table is shared by every sequence on the machine. In a batch, the break-even is on total cached tokens, so 16 sequences of 2,048 tokens already reach it.

One point against. The left panel of Figure 5 levels off near 16.7%, which is one sixth, the saving as a share of the whole key plus value cache. The caption calls it the V cache, where the limit would be one third. At 65,536 tokens the true saving is about 8% of the KV cache, or 17% of the V cache (author-computed).

Now the larger issue. A table of $32{,}768 \times d$ parameters per target layer is much bigger than the $d \times d$ matrix it replaces. Applying the paper's configuration table:

| Model | Baseline params | Value matrices removed | Tables added | BoV params |
| --- | --- | --- | --- | --- |
| 135M (4 deep layers, d = 768) | 135.3M | 2.4M | 100.7M | about 233.6M |
| 780M (8 deep layers, d = 1536) | 780.1M | 18.9M | 402.7M | about 1,164M |

![Stacked bars of parameter count showing how large the value tables are beside each baseline model](/imgs/blogs/do-value-vectors-in-deep-layers-need-context-from-the-residual-stream-3.webp)
*Author-computed from the paper's Table 8. The lookup tables add roughly 73% more parameters at 135M and 49% at 780M.*

The paper lists 135.3M and 780.1M as the model sizes and gives no separate count for BoV. The tables are sparse, so each step touches only the rows for tokens in the batch, and the FLOP accounting is fair. But the comparison is compute-matched, not parameter-matched, and storage, optimizer state and checkpoint size all grow.

This also changes how to read the win over $x_0 W_V$. BoV has roughly 20 to 40 times more free parameters on the value path of those layers (author-computed, for example 403M against 19M at 780M). Some of its edge may simply be capacity.

The sequence length in training was 2,048, far below the break-even, and Table 8 lists a sliding-window pattern "SSSL" that the paper does not discuss. If deep layers mostly use a short window, their value cache is already bounded and the saving shrinks further.

## What this means for interpretability

For anyone reverse-engineering transformers, the finding is more interesting than the architecture.

A lot of circuit analysis assumes deep attention heads can read enriched features. A familiar factual-recall story has late heads pulling an attribute out of a subject token's residual stream, after earlier MLPs have written that attribute there. A BoV layer cannot do this through its value path.

Yet the models train fine, and even slightly better. There are two ways to reconcile that, and both are my extrapolation, not the paper's. Either deep value paths in small models mostly copy token identity anyway, or training under the constraint pushes attribute movement down into the middle two thirds.

Distinguishing them is very testable. Patch the deep-layer values of a **standard** model with their context-free counterparts, per head, and see which tasks break. That would tell us about ordinary transformers, which the training-time ablation cannot, because every variant was trained from scratch and had the chance to adapt.

Related: [attention residuals](/blog/paper-reading/large-language-model/attention-residuals) changes how earlier layers' outputs are combined across depth.

## Critique and open questions

**What is solid.** The depth contrast is large and replicates in three forms: projection substitution, learned tables, and the loss curves at two scales. Replacing values everywhere is clearly harmful, and replacing them late is not.

**What is weaker.**

- Single runs. Most differences among the good variants are smaller than the unreported run-to-run noise could plausibly be.
- Parameter count is not controlled, as computed above.
- Scale stops at 780M, with a 32K vocabulary. A 150K vocabulary at width 4,096 would make each table about 620M parameters (author-computed).
- "Last third" is one choice of boundary. The paper tests all, every second, and last third, but no sweep over the fraction.
- No mechanism. The authors say plainly in their limitations that they do not explain the depth dependence.

**What would change my mind.** I would accept the strong reading, that deep values do not need context, if a parameter-matched baseline (a wider or deeper standard model with the same total count) still lost to BoV over several seeds. I would reject it if patching context-free values into a trained standard model broke multi-hop or in-context retrieval tasks badly.

**Open questions.** Where exactly is the depth boundary, and does it move with model size? Could the tables be low-rank, sharing a small basis across tokens, and keep the gain?

## The takeaway

In the last third of a small-to-medium transformer, a per-token constant does the job of the value projection. As engineering, BoV trades cache for parameters and pays off only at long context or large batch.

As science, it suggests something sharper: deep attention may be mostly about **choosing where to look**, with the fetched content close to token identity. That is the claim I would most like to see tested directly.

## References

1. Muyu He, Yuchen Liu, Qingya Huang, Li Zhang. [Do Value Vectors in Deep Layers Need Context from the Residual Stream?](https://aclanthology.org/2026.emnlp-main.1784/) Proceedings of EMNLP 2026, pages 40637 to 40650.
2. Code referenced by the paper: [github.com/RiddleHe/nanochat](https://github.com/RiddleHe/nanochat).
3. Related posts here: [attention residuals](/blog/paper-reading/large-language-model/attention-residuals), [attention sinks](/blog/paper-reading/ai-interpretability/attention-sinks-a-catch-tag-release-mechanism-for-embeddings), [KV cache memory math](/blog/machine-learning/inference-engineering/the-memory-math-of-the-kv-cache).
