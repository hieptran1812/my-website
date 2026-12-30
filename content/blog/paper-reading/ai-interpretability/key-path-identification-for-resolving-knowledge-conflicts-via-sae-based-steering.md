---
title: "Key Path Identification: Steer Fewer SAE Features to Make a Model Trust Its Context"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How an EMNLP 2026 paper replaces steering dozens of correlated SAE features with a small graph-selected set, what the indegree score really measures, and which parts of the evidence are weaker than the headline."
tags: ["paper-reading", "emnlp-2026", "sparse-autoencoders", "activation-steering", "knowledge-conflicts", "rag", "mechanistic-interpretability", "key-path-identification", "faithfulness"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Key Path Identification for Resolving Knowledge Conflicts via SAE-based Steering"
  authors: "Wenbo Zhang, Zhongxiang Sun, Zhiguang Han, Jun Xu"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.857/"
---

> [!tldr]
> - **The claim.** When retrieved context contradicts what a model memorized, steering a large batch of sparse autoencoder (SAE) features toward "follow the context" works worse than steering a handful chosen for how they interact.
> - **The method.** Key Path Identification (KPI) steers each candidate feature alone, records which features it switches up, builds a graph, ranks features by how many others point at them, and keeps only the best layer and the layers before it.
> - **The headline.** Across three 8B to 9B models and two conflict datasets, KPI beats the mass-steering baseline SPARE in all six cells, with 8 to 15 features.
> - **The catch.** The paper's "18% average" is a relative gain. In absolute terms it is about 10 points, and one cell supplies more than half of the total gain.
> - **Where it could fail.** KPI and SPARE differ in several ways at once, so the experiments do not isolate the graph as the cause.

This post reads the version published in the ACL Anthology (EMNLP 2026 main conference, pages 19851 to 19870). Numbers marked "author-computed" are arithmetic I did on the paper's tables, not values the paper reports.

## The problem: the model knows better, and that is the trouble

Retrieval-augmented generation (RAG) feeds a model passages and asks it to answer from them. Sometimes a passage says something that disagrees with what the model learned during pre-training. This is a **knowledge conflict**.

Suppose the context says Alexander Graham Bell invented the telephone, but a datasheet edit swaps in another name. A faithful model repeats what the context says. An unfaithful one falls back to memory and ignores the passage.

For this paper, "faithful to context" is the goal. The authors state the assumption openly in their limitations: retrieved evidence should be followed. That is right for a company knowledge base and wrong if retrieval returns garbage, but it is the setting here.

There are three families of fixes. You can instruct the model with prompts or in-context examples. You can change decoding, as context-aware decoding does. Or you can edit the internal activations while the model runs, which is what **SAE-based steering** does.

## Background: what an SAE feature is and how you push on it

A language model keeps a running vector at each layer and token position, called the **residual stream**. Individual neurons in it tend to respond to many unrelated things. A sparse autoencoder is a small network trained to re-express that vector as a much longer list of mostly-zero numbers, each of which tends to mean one thing.

In the paper's notation, with a residual vector $h \in \mathbb{R}^{d}$:

$$
z = \sigma(h W_{\text{enc}} + b_{\text{enc}}), \qquad h_{\text{sae}} = z W_{\text{dec}} + b_{\text{dec}}
$$

Here $z \in \mathbb{R}^{d_{\text{sae}}}$ is the feature activation vector with $d_{\text{sae}}$ much larger than $d$. $W_{\text{enc}}$ and $b_{\text{enc}}$ are the encoder weights and bias, $W_{\text{dec}}$ and $b_{\text{dec}}$ the decoder ones, and $\sigma$ is a sparsifying activation (JumpReLU or TopK in this paper). Training minimizes reconstruction error plus a sparsity penalty $\gamma \lVert z \rVert_0$, where the zero-norm counts non-zero entries and $\gamma$ sets how much you care.

The paper uses SAEs of width 131K on the residual stream: Gemma Scope for Gemma-2-9B, Llama Scope for Llama-3.1-8B, and an EleutherAI release for Llama-3-8B.

**Steering** means adding one feature's decoder direction back into the residual stream:

$$
h' = h + \alpha \, W_{\text{dec}}[i, :]
$$

$W_{\text{dec}}[i,:]$ is row $i$ of the decoder, the direction that feature $i$ writes, and $\alpha \gt 0$ is the strength. Think of a mixing desk: each feature is a fader, and steering pushes one up. In this paper the push happens only at the last token of the prompt, and the strength is set as a multiple of the feature's largest observed activation.

A small example from the paper's own settings: feature 9032 at layer 28 of Gemma-2-9B is listed with a maximum activation of 88.5, and the Gemma strength coefficient for Macnoise is 0.9. That gives $\alpha = 0.9 \times 88.5 = 79.65$ (author-computed). When you steer several features you add one such term per feature.

## The baseline: pick features by correlation, then push all of them

The starting point is SPARE (Zhao et al., 2025a), an earlier SAE steering method. It labels each sampled answer as faithful ($T$) or unfaithful ($N$), records feature activations at the last prompt token, and scores each feature by **mutual information** with that label:

$$
I(Z_i; Y) = \sum_{z_i \in Z_i} \sum_{y \in \{N, T\}} P(z_i, y) \log \frac{P(z_i, y)}{P(z_i)\,P(y)}
$$

$Z_i$ is the activation of feature $i$ treated as a random variable, $Y$ is the behavior label, and the $P$ terms are the joint and marginal probabilities estimated from samples. Mutual information is zero when the feature tells you nothing about the label and grows as it becomes predictive. Features that fire more on faithful examples than unfaithful ones are called **positive features**.

A tiny case, using illustrative numbers. Half the examples are faithful. A feature is on in 80% of faithful runs and 20% of unfaithful ones. Plugging into the formula gives about 0.19 nats (author-computed), a fairly strong signal for one binary switch.

SPARE then keeps the highest-scoring features until their share of the total score reaches a threshold $K$:

$$
k = \arg\min_{k} \; \sum_{u=1}^{k} \frac{\text{sorted}\big(\{I(Z_i;Y)\}_{i=1}^{d_{\text{sae}}}\big)_u}{\sum_{j=1}^{d_{\text{sae}}} I(Z_j; Y)} \ge K
$$

In words: sort scores from high to low, add them up as fractions of the total, and stop at the first $k$ whose running sum reaches $K$. With illustrative shares of 0.40, 0.25, 0.15, 0.10, 0.05 and 0.05, a threshold of 0.5 keeps two features and a threshold of 0.9 keeps four.

![The paper's workflow figure: panel (a) scores SAE features by correlation with the faithful or unfaithful label, panel (b) turns the positive features into a graph, keeps high-indegree ones and cuts at the best layer](/imgs/blogs/key-path-identification-for-resolving-knowledge-conflicts-via-sae-based-steering-fig1.webp)

*Figure 2 of Zhang et al. (2026). Panel (a) is the correlation pipeline shared with SPARE. Panel (b) is what KPI adds.*

## Why pushing everything is wasteful

The authors did something simple that mass-steering papers usually skip: they steered each positive feature on its own and counted how many previously unfaithful answers became faithful. They call this the **revised count**, measured on a development set of 200 examples.

The result, on Gemma-2-9B layers 30 and 31, is a very uneven bar chart. Most features do little on their own, a few do a lot, and the best single ones beat steering all positive features together.

![Single-feature steering results on Gemma-2-9B layers 30 and 31, ordered by mutual information rank, with a dashed line for steering all positive features at once](/imgs/blogs/key-path-identification-for-resolving-knowledge-conflicts-via-sae-based-steering-fig2.webp)

*Figure 3 of Zhang et al. (2026). The dashed line is mass steering: 60 revised answers at layer 30 and 79 at layer 31. Several single features clear it.*

Two things stand out. In layer 30 the strongest feature sits well down the correlation ranking, so a threshold tight enough to exclude junk would also exclude it. In layer 31 the top-ranked feature happens to be the best, so correlation ranking is not useless; it is just unreliable.

The paper's explanation has two parts. First, correlation is not causation: a feature can fire alongside faithful answers because something else drives both. Second, features interact. A strong feature can switch on weaker ones downstream, which then look correlated with faithfulness while contributing nothing of their own.

That is the hook for the method. If you could tell which features sit at the meeting points of this influence, you could drop the hangers-on.

## Technique 1: capturing who switches on whom

**The problem.** You want to know the causal links between candidate features. Circuit tracing methods get this by backpropagating from the output logits layer by layer. With long contexts and thousands of features that is expensive, and the resulting graph usually describes one input.

**The analogy.** To learn how a building's switches are wired, you can skip the blueprint and flip one switch at a time while watching which lamps come on.

**The mechanism.** From each layer, take the top positive features (top 10 by default). Steer each one alone on a small set of only 10 examples. For the steered layer and every later layer, record the 5 features whose activations rise most on average.

**The math.** For source feature $u$ and target feature $v$:

$$
\bar{\Delta}_{u \to v} = \frac{1}{\lvert D_{\text{graph}} \rvert} \sum_{x \in D_{\text{graph}}} \Big( a_v^{(u)}(x) - a_v(x) \Big)
$$

$D_{\text{graph}}$ is the small development set, $a_v(x)$ is the activation of $v$ on example $x$ without intervention, and $a_v^{(u)}(x)$ is its activation when only $u$ is steered. A positive value means pushing $u$ raises $v$.

An edge $u \to v$ exists when $v$ is among the five largest positive increases at its layer and is also a candidate positive feature. Only layers at or after $u$ count, because an edit to the residual stream cannot travel backwards.

**Why not count how often targets fire?** The authors note that some features already fire on almost every input, with frequency near 1.0, so frequency barely moves. Mean activation increase still responds.

**When it fails.** A link inside the same layer is not evidence of computation. With a residual-stream SAE, adding $u$'s decoder direction changes $v$'s pre-activation immediately by $\alpha$ times the dot product between $v$'s encoder direction and $u$'s decoder direction. That is pure geometry, with no model computation in between. The paper includes same-layer edges and does not separate the two kinds (this observation is mine).

## Technique 2: rank by indegree

**The problem.** A graph with many nodes and edges needs a score to decide what to keep.

**The analogy.** In a road network, a junction that many roads feed into is one you cannot route around without noticing.

**The math.** The score of feature $v$ is the number of candidate sources that point to it:

$$
\deg_{\text{in}}(v) = \sum_{u \in V} \mathbb{1}\big[(u, v) \in E\big]
$$

$V$ is the set of all candidate features across the selected layers, $E$ is the edge set, and $\mathbb{1}[\cdot]$ is 1 when its condition holds and 0 otherwise. All features are ranked together, across layers, by this count.

**Worked example.** Take six illustrative features, two in each of layers 27, 28 and 29. Fill a grid with a mark wherever steering the row feature lifts the column feature, then sum each column.

![Grid of six toy features showing which steered source lifts which target, with column totals that give each feature's indegree](/imgs/blogs/key-path-identification-for-resolving-knowledge-conflicts-via-sae-based-steering-1.webp)

*Illustrative numbers, not from the paper. Feature E collects four incoming edges and ranks first; A and B, in the earliest layer, can collect almost none.*

The paper reads high indegree as "many positive features work together to promote its activation". Low indegree means the feature is either redundant or works only by activating others.

**The built-in bias.** Look at the earliest layer in the grid. It has few or no features that could point at it, so its indegree is capped by position. Later layers have more possible sources and therefore higher scores. The authors acknowledge this, and the next step is partly their remedy.

One more gap worth flagging. The abstract describes key features as having strong dependencies with both upstream and downstream features. The score defined in the method counts only incoming edges. Outgoing influence does not enter the ranking.

## Technique 3: the key layer and the key path

**The problem.** Indegree favors late layers, but late layers may already be past the point where the model decides between memory and context.

**The mechanism.** Among top-ranked features, find the one with the strongest single steering effect on a larger development set of 200. Its layer is the **key layer**. The paper repeats the search until no top-ranked feature in an earlier layer does better. Then it steers the top-ranked features in the key layer and every layer before it, and drops those after.

**The math.** With $R(r)$ the top $r$ features of the global indegree ranking, $V_\ell$ the candidates at layer $\ell$, and $L$ the selected layers:

$$
S_\ell = R(r) \cap V_\ell, \qquad \hat{\ell} = \arg\max_{\ell^\star \in L} \text{Eval}(M, S_{\ell^\star}, D_{\text{eval}}), \qquad P = \bigcup_{\ell \le \hat{\ell}} S_\ell
$$

$M$ is the model, $D_{\text{eval}}$ is the larger development set, Eval returns the best revised count obtained by steering each feature in $S_{\ell^\star}$ alone, and $P$ is the final **key path**. The strength coefficient is then tuned on the same kind of development set.

![Layer bands with feature dots sized by indegree: top-ranked dots up to the key layer are steered, large dots above it are dropped](/imgs/blogs/key-path-identification-for-resolving-knowledge-conflicts-via-sae-based-steering-2.webp)

*Illustrative layout. A large dot above the key layer still gets dropped, which is how the method counters the late-layer bias of indegree.*

**The reasoning.** Steering at a layer only affects that layer and later ones. If you steer only the key layer you lose whatever earlier features contribute. Steering later ones is redundant, because the key layer's push already reaches them.

In Table 3 and Table 4 of the paper, the result is layer 28 for Gemma-2-9B, 18 for Llama-3-8B and 23 for Llama-3.1-8B, the same layer on both datasets. The selected sets hold 8, 10 and 10 features on Macnoise, and 11, 15 and 10 on NQ-Swap (author-counted from those tables). The baseline text notes that SPARE can need more than 50 features in a single layer, across multiple layers.

**When it fails.** Note what the last step does. The method ends by choosing the layer with single steering, the very behavioral test that correlation was supposed to be replaced by. So the graph proposes candidates and direct steering disposes.

## Results

The test sets contain only examples where the model originally answered from memory despite a substituted context, so "without steering" sits near zero. Accuracy here means the share of those failures flipped to the in-context answer, judged by Qwen3-14B. NQ-Swap replaces entities in Natural Questions passages, and Macnoise provides a similar substituted-context setup. Test sets have 200 examples.

![Main results table and faithful-example side effect table from the paper](/imgs/blogs/key-path-identification-for-resolving-knowledge-conflicts-via-sae-based-steering-fig3.webp)

*Tables 1 and 2 of Zhang et al. (2026). Table 1 is accuracy on conflicting examples; Table 2 is accuracy on non-conflicting ones.*

The baselines are in-context examples (ICL), context-aware decoding (CAD), STA (another SAE steering method) and SPARE. KPI leads in all six model and dataset cells. The accuracy rows that matter most:

| Setting | SPARE | KPI | Gain, points |
|---|---|---|---|
| NQ-Swap, Llama-3-8B | 68.83 | 72.83 | 4.00 |
| NQ-Swap, Llama-3.1-8B | 48.83 | 50.67 | 1.84 |
| NQ-Swap, Gemma-2-9B | 69.50 | 79.33 | 9.83 |
| Macnoise, Llama-3-8B | 55.67 | 63.83 | 8.16 |
| Macnoise, Llama-3.1-8B | 54.33 | 58.50 | 4.17 |
| Macnoise, Gemma-2-9B | 43.00 | 75.83 | 32.83 |

The gain column is author-computed. The paper says KPI improves accuracy "by 18% on average" over the best mass-steering baseline. That matches the ratio of the two column means: 66.83 against 56.69, a relative gain of about 18%, or about 10.1 points (author-computed).

![Paired bars of SPARE and KPI accuracy across the six settings](/imgs/blogs/key-path-identification-for-resolving-knowledge-conflicts-via-sae-based-steering-3.webp)

*Redrawn from Table 1. One pair of bars is far taller in difference than the rest.*

That one tall gap matters. Drop Gemma-2-9B on Macnoise and the other five cells average a gain of 5.6 points, about 9% relative (author-computed). The paper attributes SPARE's weakness in that cell to its picking the wrong layers, which says as much about layer choice as about redundancy.

Some gaps are also small against their spread. The Llama-3-8B NQ-Swap cell is 72.83 plus or minus 4.31 against 68.83 plus or minus 2.02. The paper does not say what the plus-or-minus is computed over.

### Side effects

On faithful examples, where context and memory agree, steering should not break anything. KPI scores between 95.0 and 99.17, against 99.0 to 100.0 with no steering and 76.83 to 95.33 with SPARE. So KPI is much gentler than SPARE in most cells, though not free.

On MMLU and GSM8K with steering at the last prompt token, both methods stay close to the unsteered model. When steering all token positions, SPARE's MMLU score falls to between 22.95 and 30.09, around the 25% you get by guessing among four options. KPI stays between 60.13 and 67.12, which is still below the unsteered 64 to 70 in several cells.

### A harder conflict set

The paper also reuses the steering settings, without retuning, on the FaithEval counterfactual set. There the unsteered models already score 48 to 52. SPARE on the Llama models falls to between 11.1 and 22.4, far below doing nothing. KPI reaches 58.1 to 61.4.

The paper calls this a consistent and significant improvement. Measured against the unsteered model, KPI's gain is 6.4 to 12.9 points (author-computed). That is a real transfer result, but much smaller than the gap to SPARE suggests.

## What the attention and geometry checks add

Two analyses try to say why the selected features work. Both are on Gemma-2-9B.

### Attention to the answer token

For single steering, the authors measure how attention scores on the correct answer token in the context change, head by head, in later layers. The key feature (layer 28, feature 9032) raises attention in most heads of layer 29, with head 8 rising by roughly 3.5 in the paper's plot. A feature with high mutual information but weak steering effect barely moves anything.

![Average attention increase per head on layer 29 for a strong key feature and for a weak high-mutual-information feature](/imgs/blogs/key-path-identification-for-resolving-knowledge-conflicts-via-sae-based-steering-fig4.webp)

*Figures 6 and 7 of Zhang et al. (2026). Green bars are increases, red bars decreases.*

The more surprising case is a strong feature from layer 24 (number 21413). It nudges layer 29 upward, but at the very next layer it pushes several heads down, head 8 by roughly 3.3.

![The same layer 24 feature's attention effect on layer 29 and on the immediately following layer, where several heads drop sharply](/imgs/blogs/key-path-identification-for-resolving-knowledge-conflicts-via-sae-based-steering-fig5.webp)

*Figures 8 and 9 of Zhang et al. (2026). The same intervention looks helpful at layer 29 and mixed right next door.*

The authors' reading is that such a feature does not point the model at the answer directly. Instead it activates the good features, which act later at the functional layers. It is a plausible account, though the analysis shows correlation between patterns and does not ablate the mediating features to prove the route. Note also that feature 21413 does not appear in the selected sets in Table 3 or Table 4.

### Decoder cosine similarity

Because steering adds a decoder row, you can compare rows across layers. For each layer, the paper takes the feature most similar to the layer 28 key feature and plots both its cosine similarity and its single steering effect.

![Cosine similarity to the layer 28 key feature and single-steering revised count for the most similar feature at each layer from 18 to 37](/imgs/blogs/key-path-identification-for-resolving-knowledge-conflicts-via-sae-based-steering-fig6.webp)

*Figure 10 of Zhang et al. (2026). Both curves rise toward the key layer and fall after it.*

The two curves track each other, so features that write a similar direction steer similarly. The authors also report that adding the key feature's direction at an earlier layer still steers well. Their conclusion is that the pattern forms and works across roughly layers 26 to 29.

Read the plot closely and there is a wrinkle. By my reading of the figure, the revised count peaks at layer 27, slightly above layer 28, even though 28 is the chosen key layer and has similarity 1.0 by definition. The layer 27 feature may not be in the positive candidate set, which would explain why the search never picked it, but the paper does not say.

## Cost

The graph is built with forward passes only. For Gemma-2-9B, analyzing layers 18 to 36 with 10 steered features per layer, top 5 recorded and 10 development examples takes 3.89 GPU hours on one A100 with 40 GB, peaking at 36.45 GiB. The per-layer runtimes in the paper's Table 12 do sum to that figure.

The authors argue this is cheaper than backward attribution because mutual information already narrowed the candidates. No head-to-head runtime against a circuit tracer is given.

## Critique

**What is strong.** The single-feature sweep is a cheap, direct diagnostic that any mass-steering method should report. The idea of using interventions, not co-occurrence, to prune a feature set is sound. The all-positions MMLU comparison shows clearly that fewer features do less collateral damage.

**The comparison is confounded.** KPI and SPARE differ in which features they use, which layers, the operation (KPI only adds, SPARE removes and adds), and the steering strength, which KPI tunes itself. The authors say removal was harder to control and left it out. That means the table cannot tell you how much of the gain comes from the graph.

**The missing ablation.** KPI already steers each candidate alone to choose the key layer. The obvious control is to take the top features by single-steering effect, same layers, same count, same strength search, with no graph at all. If that matches KPI, indegree is not doing the work. The paper also offers no comparison of indegree with a random subset of equal size.

**Selection effects.** The feature set, key layer and strength are all tuned on development data from the same two dataset families used for testing. FaithEval is the only out-of-family check, and there the margin over no steering is modest.

**Smaller inconsistencies.** The implementation appendix cites STA to Bricken et al. (2023), while the introduction cites it to Wang et al. (2025b). Dependencies are described as upstream and downstream in the abstract but scored as indegree only. Neither changes the numbers.

**Scope.** All three models are 8B or 9B. The authors say they could not find suitable SAEs across consecutive layers for 70B-scale models, and they note that their method finds one correlated circuit without ruling out backup ones.

**What would change my mind** about the graph being the active ingredient: a run where, holding layers, operation, feature count and strength search fixed, the indegree-selected set clearly beats both the top single-steering set and a random positive set, on all six cells and on FaithEval. If indegree only ties the single-steering set, the contribution becomes "test features before you steer them", which is still useful and much simpler.

## When to use this, and when not to

Use the recipe if you already steer with SAE features, have a behavior you can label on a few hundred examples, and have residual SAEs on consecutive layers. The single-feature sweep alone is worth running before you ship any steering vector set.

Skip it if your retrieval is unreliable, because pushing a model to believe its context is then the wrong direction. Skip it too if no multi-layer SAE exists for your model, or if you cannot afford a few GPU hours per model and dataset for the graph.

For neighbouring ideas, see [sparse feature circuits](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models), which scores edges with gradients instead of one-feature-at-a-time interventions, and [efficient SAE-guided steering for in-context learning](/blog/paper-reading/ai-interpretability/toward-efficient-sparse-autoencoder-guided-steering-for-improved-in-context), which also tries to pick steering features without expensive sweeps.

## References

- Wenbo Zhang, Zhongxiang Sun, Zhiguang Han, Jun Xu. [Key Path Identification for Resolving Knowledge Conflicts via SAE-based Steering](https://aclanthology.org/2026.emnlp-main.857/), EMNLP 2026.
- Code, as linked in the paper: [Ihildu-Baggins/Key-Path-Identification](https://github.com/Ihildu-Baggins/Key-Path-Identification).
- Yu Zhao et al. Steering knowledge selection behaviours in LLMs via SAE-based representation engineering, NAACL 2025 (the SPARE baseline).
- On this site: [Sparse feature circuits](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models) and [SAE-guided steering for in-context learning](/blog/paper-reading/ai-interpretability/toward-efficient-sparse-autoencoder-guided-steering-for-improved-in-context).
