---
title: "Inside Qwen3.8-Next: How a 6B-Active Model Keeps Up With a 397B Flagship"
date: "2026-12-22"
description: "A plain-language walk through Qwen3.8-Flash-Next: the GDN hybrid, Qwen Sparse Attention, Gated Residual, n-gram memory, Muon tuning, and what the ablations actually show."
tags: ["paper-reading", "qwen", "linear-attention", "sparse-attention", "residual-connections", "n-gram-embedding", "muon", "mixture-of-experts", "training-stability"]
category: "paper-reading"
subcategory: "Large Language Model"
author: "Hiep Tran"
featured: true
readTime: 20
paper:
  title: "On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability"
  authors: "Qwen Team"
  venue: "arXiv 2026"
  url: "https://arxiv.org/abs/2608.30320"
---

> [!tldr]
> - **Claim.** Qwen3.8-Flash-Next has 125B parameters, activates 6B per token, and keeps another 51B of n-gram tables in host memory. Its base model beats the older 397B-A17B Qwen3.7-Plus base on 8 of 14 benchmarks and trails on the other 6 by at most 2.6 points, for roughly 1/9 of the training FLOPs.
> - **How.** Four changes: mostly linear attention (GDN) with a full-attention layer every fourth; a sparse attention (QSA) that scores blocks of 4 tokens; a widened, gated residual stream; and a big hashed n-gram memory. Muon and a refitted scaling law sit on top.
> - **Most surprising result.** Lower pre-training loss does not reliably mean better benchmarks. The paper shows the disagreement in both directions.
> - **Where it is weak.** The headline comparison changes architecture, optimizer and recipe at once, and most ablations run on much smaller models than the one that ships.

Scaling a language model up is the easy story to tell. Keeping the quality while removing most of the compute is harder, because every shortcut can fail in a different place: a cheaper attention can lose long-range recall, a wider path can cost memory bandwidth, a new optimizer can blow up the training run three weeks in.

The Qwen team's report is interesting because it treats those failures as one problem. Every candidate change is judged on **three axes**: loss together with downstream benchmarks; cost in training, prefill and decode; and the effect on the best hyperparameters and on training stability.

![Qwen3.8-Flash-Next architecture: blocks of three GDN layers and one QSA layer, a widened gated residual stream, and an n-gram embedding layer at Layer 2](/imgs/blogs/qwen3-8-next-architecture-design-fig1.webp)

*Figure 1 from the Qwen Team report: the whole architecture on one page.*

That figure is the map: groups of three Gated DeltaNet layers plus one Qwen Sparse Attention layer, a residual stream four branches wide, and an n-gram embedding joining at Layer 2.

## Vocabulary you need first

Three terms carry the rest of the post.

- **Mixture of experts (MoE).** The feed-forward part of each layer is split into many small "experts", and each token is routed to only a few. So a model can have 125B parameters while each token touches 6B.
- **Token mixing.** The part of a layer where tokens look at each other. In a plain Transformer this is self-attention: every token compares itself with every earlier token. Cost grows with the square of the length, and the stored keys and values grow linearly during generation.
- **Residual stream.** The running vector that each layer reads from and adds back to. It is the shared notebook every layer writes in.

## 1. The GDN hybrid: a notebook with a fixed number of pages

### The problem

Full attention keeps everything. At token 500,000 it still holds a key and a value for each of the previous 499,999 tokens. The classic workaround is **sliding-window attention**: look only at the last 128 or so tokens. That is cheap, but anything older can reach you only indirectly, passed up through many layers.

### The intuition

Imagine taking notes during a very long meeting. Full attention records the whole meeting and replays it for every question. A linear-attention layer keeps a single fixed-size page. When someone repeats a topic with new information, you do not add a second line. You look up what you already wrote, and correct it by the difference.

That last habit is the **delta rule**. "The budget is 3" followed later by "the budget is 7" should leave you believing 7, not 10.

### The math

GDN (Gated DeltaNet, from Yang et al.) keeps a matrix state $S_t \in \mathbb{R}^{d_k \times d_v}$ per head. Here $d_k$ is the key dimension, $d_v$ the value dimension, and $t$ the token position. Each token brings a query $q_t \in \mathbb{R}^{d_k}$, a key $k_t \in \mathbb{R}^{d_k}$ and a value $v_t \in \mathbb{R}^{d_v}$.

$$
\tilde S_{t-1} = \alpha_t S_{t-1}, \qquad e_t = v_t - \tilde S_{t-1}^\top k_t
$$

$$
S_t = \tilde S_{t-1} + \beta_t\, k_t e_t^\top, \qquad y_t = S_t^\top q_t
$$

Read it in order. $\alpha_t \in (0,1)$ is a **decay gate**: how much of the old page survives. $\tilde S_{t-1}^\top k_t$ is the answer the memory would currently give for this key. $e_t$ is the **error** between the new value and that answer. $\beta_t \in (0,1)$ is the **write gate**: how strongly to apply the correction. $y_t$ is what the layer reads out for the query.

### A worked example

Take $d_k = 2$, $d_v = 1$, no decay ($\alpha = 1$), and an empty memory $S_0 = [0, 0]$.

Step 1 writes key $[1,0]$ with value 4 and $\beta = 0.75$: the error is 4 and the state becomes $[3, 0]$. Step 2 writes key $[0,1]$ with value 2 and $\beta = 0.5$, giving $[3, 1]$. Step 3 brings back $[1,0]$ with value 8 and $\beta = 0.8$.

![The gated delta rule run over three tokens on a two-slot memory, compared with a purely additive memory](/imgs/blogs/qwen3-8-next-architecture-design-1.webp)

Step 3 is the point. The key $[1,0]$ comes back, the memory already says 3, so only the gap of 5 is written, scaled by 0.8. Querying $[1,0]$ now returns 7. A purely additive memory would have stacked the two writes and returned $4 + 8 = 12$. The second key was untouched throughout.

### What Qwen changed around the recurrence

The inputs to the rule are built like this, where $x_t$ is the normalized residual input and each $W$ is a learned projection:

$$
q_t = \mathrm{L2Norm}(\mathrm{SiLU}(\mathrm{ShortConv}(W_q x_t))), \qquad \beta_t = \sigma(W_\beta x_t)
$$

$$
\alpha_t = \exp\left[-\exp(A)\,\mathrm{softplus}(W_\alpha x_t + b_\alpha)\right], \qquad o_t = W_o\left[\sigma(W_z x_t) \odot \mathrm{RMSNorm}(y_t)\right]
$$

The key $k_t$ is built like $q_t$, and $v_t$ the same way without the L2 normalization. $\mathrm{ShortConv}$ is a small causal convolution, so each token already carries a bit of its neighbours before being compressed. $A$ and $b_\alpha$ are learned terms in the decay. The L2 normalization bounds the size of keys, which keeps the rank-one update stable. The output gate uses a sigmoid $\sigma$ where the original GDN used SiLU, and the authors report consistent gains from that swap.

### Does the hybrid help?

The test is a 28-layer 25B-A3B model, with one full-attention layer in every four and the other three swapped for either a 128-token sliding window or GDN. Selected rows from the paper's Table 1:

| Design | MMLU-Pro | MATH | BBH | EvalPlus | Avg. of 9 |
| --- | --- | --- | --- | --- | --- |
| Full attention | 37.59 | 49.40 | 63.78 | 51.01 | 49.87 |
| Sliding-window hybrid | 40.67 | 45.48 | 65.88 | 52.12 | 51.15 |
| GDN hybrid | 42.82 | 53.98 | 68.72 | 49.71 | 53.81 |

The GDN hybrid improves on full attention in 8 of the 9 benchmarks. That a *cheaper* mixer scores higher is surprising, and the authors are careful: the result motivates the design, but does not isolate which component causes each gain. EvalPlus goes the other way.

One detail shows why they kept testing past pre-training. The full-attention layers keep rotary position embeddings (RoPE). Removing them looks harmless during pre-training, but after post-training the no-position variant falls into endless generation far more often: it fails to stop.

**Where it fails.** A fixed-size state cannot reproduce exact retrieval. If a prompt holds a thousand unrelated facts, they share a finite page. That is why one layer in four stays global, and why the next technique exists.

## 2. Qwen Sparse Attention: skim the headings, then read two sections

### The problem

The remaining global layers still scale quadratically. Sparse attention picks a budget of $K$ past tokens per query and attends only to those. DeepSeek's DSA did this with a light **indexer** that scores every token. But scoring every token is itself $O(n^2)$, and at long lengths the indexer becomes the bottleneck.

### The intuition

You do not find a passage in a thick book by rating each word. You rate chapters or paragraphs, pick the best few, and read those in full. QSA rates **micro-blocks** of $r = 4$ tokens, so it has a quarter as many things to score.

![Qwen Sparse Attention: the compressed indexer scores key blocks, selects the top ones, and builds a micro-block sparse mask for the core attention](/imgs/blogs/qwen3-8-next-architecture-design-fig2.webp)

*Figure 3 from the report: the indexer on the left, the sparse core attention on the right.*

### The mechanism and the math

The indexer has several query heads and one shared key head (an arrangement called multi-query attention). Keys are cut into non-overlapping blocks and average-pooled:

$$
\hat k_b = \mathrm{RMSNorm}\left(\mathrm{AvgPool}(k_{p_b : p_b + r - 1})\right), \qquad p_b = b \cdot r
$$

where $b$ is the block number and $p_b$ its first position. Then each query token $i$ scores each block, summing over the $H$ indexer heads:

$$
I_{ib} = \sum_{h=1}^{H} \mathrm{ReLU}\left\langle q^h_i, \bar k_b \right\rangle \quad \text{if } p_b + r - 1 \le i, \qquad I_{ib} = -\infty \text{ otherwise}
$$

Here $q^h_i$ is head $h$'s query after rotary encoding, and $\bar k_b$ is the block key after rotary encoding at position $p_b$. The condition keeps the attention causal: a block is scored only once all four of its tokens have been seen. The model then keeps the top $K_B = \lceil K / r \rceil$ blocks and always adds the tokens of the unfinished tail block:

$$
S_i = \mathrm{Expand}(B_i) \cup \left\{ r\left\lfloor \tfrac{i+1}{r} \right\rfloor, \ldots, i \right\}
$$

with $B_i$ the selected blocks and $\mathrm{Expand}$ turning block ids back into token ids. Note the ordering: pool first, apply position second. Averaging tokens that already carry different rotary phases would blur them.

In the shipped model $H = 4$, $r = 4$ and $K = 2048$, so each query reads at most 512 complete blocks plus the tail.

### A worked example

Put the query at position 17, with a tiny budget of $K = 8$, so two blocks.

The indexer gives blocks $b_0$ to $b_3$ (tokens 0 to 15) the scores 2.1, 0.3, 3.4 and 0.7. So $b_2$ and $b_0$ are kept, and the unfinished tail, tokens 16 and 17, is added without being scored.

![QSA block selection for a query at position 17: two of four complete blocks are selected and the two tail tokens are always kept](/imgs/blogs/qwen3-8-next-architecture-design-2.webp)

The core attention then reads 10 of the 18 tokens. At a million tokens, the same rule reads about 2,048 of them.

### How the indexer is trained

The indexer has to predict where full attention would have looked, so it learns by distillation, in two stages during continued pretraining on 256K-token sequences.

1. **Dense distillation.** The teacher distribution is the softmax attention summed over the teacher's heads and normalized, then **max-pooled** per block. Max, not mean, so one very important token is not diluted by three dull neighbours. Only the indexer trains, for 1,000 steps (about 2B tokens), with a KL loss against the teacher.
2. **Sparse training.** QSA is switched on and backbone and indexer train jointly for 8,000 steps (about 200B tokens). Right after stage 1, performance drops clearly; this brief joint training recovers it.

The training loss with QSA ends within about $10^{-4}$ of the full-attention run.

### What you get

| Measurement (paper Tables 2 and 3) | Full attention | With QSA |
| --- | --- | --- |
| Average of 8 short-context benchmarks | 75.9 | 76.8 |
| RULER, 512K to 1M | 90.08 | 93.00 |
| 8-needle MRCR at 512K | 30.66 | 40.53 |
| 8-needle MRCR at 1M | 20.71 | 26.44 |

Sparse attention *beating* dense attention on long-context retrieval sounds backwards. A plausible reading (mine, the paper does not prove it) is that dropping most tokens also removes distractors. It is not uniform: on MRCR at 128K and 256K, full attention is slightly ahead.

At the kernel level and 1M context, QSA is 7.6× faster than dense attention in prefill and 4.9× faster in decode. The paper also reuses the selected indices across multi-token-prediction draft steps, with the mean accepted length unchanged (4.06 versus 4.07).

**Where it fails.** The indexer is a learned approximation. If the right token is in a block that scores low, no later step can recover it. The complexity is still $O(n^2 / r)$: a 4× smaller constant, not a new growth rate.

## 3. Gated Residual: four notebooks and a smart reader

### The problem

In a standard pre-norm Transformer, every layer reads and writes one stream. A feature written at layer 1 has to survive dozens of later writes on top of it. And when training gets unstable, the usual symptom is activations growing without bound.

### The intuition

Give the model four notebooks in place of one. When a layer wants to read, it looks at all four and decides, line by line, how much of each to trust. When it writes, it adds its output to each notebook with its own volume knob. The "decide line by line" part also turns down loud values, which is where the stability comes from.

### The math

Let the residual state be $R \in \mathbb{R}^{n_r \times d}$: $n_r = 4$ branches of hidden size $d$. First normalize each branch separately, $\hat R_i = \mathrm{RMSNorm}(R_i; \gamma_i)$, where $\gamma_i \in \mathbb{R}^d$ is that branch's gain. Then predict a gate for every branch and channel from all branches together:

$$
G = \mathrm{unvec}\left[\sigma\left(W_u\,\mathrm{SiLU}\left(\tfrac{1}{n_r} W_d\,\mathrm{vec}(\hat R)\right)\right)\right] \in \mathbb{R}^{n_r \times d}
$$

$\mathrm{vec}$ stacks the branches into one long vector, $\mathrm{unvec}$ reverses it, and $W_d$, $W_u$ form a bottleneck of rank $d/8$. The sublayer input is the average of the gated branches:

$$
x = \frac{1}{n_r} \sum_{i=1}^{n_r} G_i \odot \hat R_i
$$

After the sublayer computes $y = F(x)$, it is written to **every** branch with one data-dependent scalar each:

$$
s = 2\,\sigma\left(\tfrac{1}{n_r} W_w\,\mathrm{vec}(\hat R)\right) \in \mathbb{R}^{n_r}, \qquad R_i' = R_i + s_i\, y
$$

So the read is fine-grained (per branch and per channel) and the write is coarse (one number per branch). Since the read already normalizes and gates, it replaces the usual pre-norm: no extra normalization layer is added. Each layer has separate modules for its attention and its MLP.

### A worked example

Follow one channel. The normalized branch values are $[1.0, -0.5, 2.0, 0.5]$ and the gates $[0.8, 0.2, 0.5, 0.1]$. The read is $(0.8 - 0.1 + 1.0 + 0.05)/4 = 0.4375$. If the write scalars are $[1.2, 0.4, 1.0, 0.6]$, branch 1 receives $1.2y$ and branch 2 only $0.4y$.

![One channel of Gated Residual: four branches are gated and averaged into the sublayer input, and the output is written back with four different scalars](/imgs/blogs/qwen3-8-next-architecture-design-3.webp)

### How they got there

The design came from an ablation that added expressiveness only where it paid. All rows are a 25B-A3B model trained on 560B tokens (paper Table 5).

| Residual design | Loss | Avg. benchmark |
| --- | --- | --- |
| Pre-norm, one stream | 1.617 | 50.91 |
| Four branches, static read and write | 1.596 | 52.49 |
| Four branches, data-dependent | 1.594 | 54.47 |
| Gated Residual | 1.590 | 54.66 |

Look at the middle two rows. Making the operators depend on the data improves loss by only 0.002, against 0.021 for widening. On benchmarks the order flips: 1.98 points against 1.58. **Judged by loss alone, the second change would have looked worthless.**

Other findings from the same study: sigmoid gates beat tanh; finer read granularity helps while finer write granularity gives almost nothing; reading all branches beats reading one; and a $4 \times 4$ matrix that mixes branches with each other (the centrepiece of Hyper-Connections and mHC) adds nothing significant once read and write are expressive. Dropping it also removes a full read of the residual state per block.

The paper also compares against Attention Residuals, where each sublayer attends over earlier layers' outputs. In a 28-layer model, Full AttnRes reaches loss 1.762, level with GR. With the same gate added, Full AttnRes reaches 1.758, slightly lower than GR. GR's case against it rests on cost, not loss.

### What the extra branches are used for

Because branches never mix, each one is a plain running sum, and you can decompose exactly how much of any layer's input came from each earlier layer. The shares add to one to within $3 \times 10^{-8}$.

![Cross-layer paths that Gated Residual strengthens: one branch carries long-range paths while the other three stay local](/imgs/blogs/qwen3-8-next-architecture-design-fig3.webp)

*Figure 7 from the report: paths that GR amplifies relative to a single stream, one row per branch.*

In a 20-layer model, one branch behaves as an **archive**: it is written heavily by layer 0 and barely touched afterwards. The share of layer 15's attention input that comes from the layer-0 GDN output rises from 0.020 to 0.138. Across five checkpoints, each had exactly one such branch, with a typical skip of 10.9 layers against 3.4 to 3.9 for the others. The average skip distance barely changes (3.97 against 3.91). GR does not move more information across depth; it redistributes it, strengthening adjacent and very long paths at the expense of middle ones.

### The bill

Four branches are four times the state to move at decode time. The team tried reading only the two highest-gated branches: pre-training metrics were almost unaffected, but quality degraded clearly after post-training, so they dropped it. What they kept is storing the state in FP8, which halves the bytes relative to BF16. By my arithmetic that is still $4d$ bytes against $2d$ for a single BF16 stream.

## 4. N-gram embeddings: a lookup table outside the GPU

### The problem and the intuition

More capacity usually means more FLOPs per token. A lookup table is different: you read one row and ignore the other billions. An ordinary embedding looks up a single token. An **n-gram** embedding looks up a short run of recent tokens, so "New York" can have its own entry that "York" alone would not.

### The mechanism

Short n-grams ending at the current token are hashed, several ways at once, into rows of large tables. The retrieved vectors pass through a gate that looks at context and are added into the residual stream. The address depends only on token ids, so it is known before the network computes anything. The tables can sit in host memory and be **prefetched** while the accelerator works on the first layer. That is why the layer sits at Layer 2.

![N-gram embedding lookup: token ids are hashed into host-memory tables and fetched while the accelerator computes the first layer](/imgs/blogs/qwen3-8-next-architecture-design-4.webp)

Placement barely matters. With a fixed budget, one layer at position 2 averaged 47.94 on nine benchmarks, against 45.44 with no n-gram layer, and splitting across two depths gave no consistent gain.

### When loss lies the other way

This time loss improves and benchmarks do not follow. $V$ is the base vocabulary of 250K, and the MoE size is held fixed (paper Table 9).

| N-gram vocabulary | None | 20V | 50V | 100V | 200V |
| --- | --- | --- | --- | --- | --- |
| Loss | 1.585 | 1.553 | 1.541 | 1.534 | 1.526 |
| MMLU-Pro | 33.43 | 34.46 | 35.80 | 35.87 | 35.21 |
| GSM8K | 59.21 | 65.09 | 64.00 | 63.08 | 62.96 |
| C-Eval (Chinese) | 66.91 | 71.75 | 72.12 | 73.75 | 74.94 |

![Loss keeps falling as the n-gram vocabulary grows while MMLU-Pro accuracy flattens and drops](/imgs/blogs/qwen3-8-next-architecture-design-5.webp)

Loss falls at every step. MMLU-Pro flattens and then drops; GSM8K peaks early. Chinese benchmarks keep climbing, which fits a memory that stores multi-token units (my interpretation).

A second experiment keeps total parameters fixed by trading experts for table rows. Loss is lowest when tables take 25% of parameters, but benchmarks show no clear improvement over the experts-only baseline. Their conclusion is that tables and experts do different jobs, so the tables should be added on top, not swapped in.

**Where it fails.** A hash table stores associations, not reasoning. It also moves cost to the host: the serving machine needs the memory and the prefetch has to finish in time.

## 5. Optimizer and hyperparameters

### Muon, and what not to apply it to

AdamW adjusts each weight using its own gradient history. **Muon** treats a weight matrix as a whole: it takes the momentum matrix and pushes its singular values toward 1, so the update pushes about equally in all directions instead of being dominated by a few. It does this with Newton-Schulz iterations, a repeated matrix polynomial, here 8 steps.

The practical lessons are in the exceptions.

- **Keep on AdamW:** input embeddings, output head, the MoE router (Muon made early training fluctuate), and GR's two very elongated projections. The n-gram table runs on Adam without weight decay.
- **Split fused matrices first.** Frameworks store query, key and value projections as one matrix. Orthogonalizing that mixes unrelated directions, so they split it per head before the iteration and glue it back.
- **Engineering.** Orthogonalization cost grows with the cube of the shorter side, so equal-sized data-parallel shards produce stragglers. The team rebalances by estimated cost and captures the step in a CUDA graph to remove the overhead of many tiny kernels.

### Bigger batches, no warmup

A new architecture and optimizer move the best learning rate and batch size, so they refit the scaling law used for Qwen3.5. It predicts much larger values.

On a 10.8B-active-0.89B model trained on 4T tokens, the predicted batch of 25.2M tokens ends at loss 1.5702, the old 12.6M recipe at 1.5774, and an even larger 37.7M at 1.5707. The curve climbs steeply below the prediction and stays flat above it.

Large runs usually ramp the batch size up during early training. Tested here, ramping ends no better and needs 18.8% more optimizer steps, so they skip it.

On a much larger 156B-A7B model, the predicted setting averaged 60.55 on seven benchmarks against 56.41 for the Qwen3.5 recipe. Neighbouring settings were within noise, which the authors say themselves: one evaluation per run.

## 6. Stability: how to break a model on purpose

Instabilities that show up at trillion-parameter scale after weeks are expensive to reproduce. The trick (from Wortsman et al.) is to provoke them in a small model by **holding the learning rate high**. A "spike" is a step whose loss exceeds its 201-step rolling median by more than 0.1.

![Training loss under stress at 2 times and 4 times the optimal learning rate for AdamW, Muon, and Muon with Gated Residual](/imgs/blogs/qwen3-8-next-architecture-design-fig4.webp)

*Figure 10 from the report: the AdamW baseline spikes heavily at 4× the optimal learning rate; the gated run does not.*

| Test (28-layer model) | AdamW, old structure | Muon + GR |
| --- | --- | --- |
| Spikes per 10k steps at 2× LR | 4.3 | 0.2 |
| Spikes per 10k steps at 4× LR | 183 | 0 |
| Gradient clip triggered at 4× LR | 213 of 19,932 steps | never |

Muon without GR also stays under the clipping threshold, so the optimizer does much of this work. To isolate the gate they toggle only the gate, keeping AdamW and the structure fixed, at 3× LR: spikes drop from 32.0 to 3.2 per 10k steps, and clip events from 256 to 20.

Their explanation: training at high learning rates needs some way to rescale signals. Without an explicit gate, the network does it by growing huge outlier activations, which is fragile. A multiplicative gate provides the rescaling directly.

At production settings, over the first 276B tokens, Muon on the old structure had about twice the median gradient norm of the gated runs and was the only one to hit the clip threshold. The team reports that the full run finished without a single loss spike, with no extra clipping tricks on activations.

## 7. Results

Table 11 compares base models over 14 benchmarks.

Flash-Next has 125B total and 6B active parameters, against 397B and 17B for Qwen3.7-Plus.

![Benchmark-by-benchmark gap between Flash-Next and the 397B base model: eight wins and six losses](/imgs/blogs/qwen3-8-next-architecture-design-6.webp)

Flash-Next beats the 27B dense model on all 14, with less than a quarter of the active parameters. Against the 397B model it wins 8 and loses 6, the worst loss being 2.59 points on MultiPL-E. SWEBench-Pretrain is the authors' own variant: it scores patches by text similarity to the reference, not by running tests.

The "1/9 of the training FLOPs" is easy to check: about 1/3 of the active parameters (6B against 17B) times about 1/3 of the training tokens.

What might not transfer to your setup: QSA needs a trained dense teacher and 200B tokens of joint training; the n-gram tables need host memory and a prefetch path; and the hyperparameter law was fitted for this architecture, optimizer and data.

## Critique

**What is strong.** The report states its negative results: sparse residual writes that looked free and degraded after post-training, position-free attention that looped, batch warmup that only cost steps. These are the findings that save other teams money. The GR path decomposition is exact, not a heuristic visualization. And the gate's stability effect is tested by changing one variable.

**What is weak.**

- **The headline comparison is confounded.** Flash-Next and Qwen3.7-Plus differ in architecture, optimizer, hyperparameter recipe and presumably more. We cannot say how much each contributes. The 1/9 figure also compares compute, not results at equal compute.
- **Ablations run on other models.** Sizes range from 10.8B to 156B total, mostly 20 to 28 layers. Whether gains add up at 125B is assumed, not shown.
- **One run, one evaluation.** Gaps of a fraction of a point, common in these tables, are inside plausible noise. No seeds or error bars are given.
- **The GDN table is not an isolation study**, as the authors admit.
- **Serving cost is mostly kernel-level.** QSA's 7.6× is for the attention module. There is no end-to-end throughput number including the wider residual and the host-memory lookups.

**What would change my mind.** I would read the headline as an architecture result, and not mostly a recipe result, if the old Qwen3.5 structure trained with Muon and the new scaling law, at 6B active and the same tokens, clearly lost to Flash-Next on the 14 benchmarks. The paper's Figure 13 shows the loss side of that gap over the first 276B tokens (0.058), but not the final benchmarks.

## References

- Qwen Team, [On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability](https://arxiv.org/abs/2608.30320), arXiv:2608.30320, 2026. All extracted figures and table numbers come from this report.
- [Qwen3.8-Flash-Next repository](https://github.com/QwenLM/Qwen3.8-Flash-Next) and [FlashQLA kernels](https://github.com/QwenLM/FlashQLA).
- Related posts: [Gated Delta Networks](/blog/paper-reading/large-language-model/gated-delta-networks), [Attention Residuals](/blog/paper-reading/large-language-model/attention-residuals), [Gated Attention](/blog/paper-reading/large-language-model/gated-attention-for-large-language-models-non-linearity-sparsity-and-attention-sink-free), [Muon at Moonlight scale](/blog/paper-reading/large-language-model/muon-moonlight), [the Qwen family timeline](/blog/machine-learning/frontier-models/qwen-model-family-timeline).
