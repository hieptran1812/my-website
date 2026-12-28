---
title: "Semantic Optimal Transport for Sparse Autoencoder Feature Matching and Circuit Compression"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "How representing an SAE feature as a weighted cloud of contexts, not a single decoder vector, gives a distance for matching features across layers and merging circuit nodes, and how far the evidence supports it."
tags: ["paper-reading", "sparse-autoencoders", "optimal-transport", "wasserstein-distance", "feature-matching", "feature-circuits", "mechanistic-interpretability", "large-language-models", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Semantic Optimal Transport for Sparse Autoencoder Feature Matching and Circuit Compression"
  authors: "Tue M. Cao, Nguyen Do, My T. Thai"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2605.28567"
---

> [!tldr]
> - **The claim.** Comparing two sparse autoencoder (SAE) features by their decoder vectors breaks down across layers. Represent each feature instead as an activation-weighted distribution over the contexts where it fires, put both distributions in one hidden-state space, and measure the Wasserstein distance between them.
> - **What it buys.** One distance serves two jobs: matching features between layers, and clustering the nodes of a feature circuit into readable supernodes.
> - **The most striking number.** On Gemma-2-2B, matching layer 12 to layer 13, an LLM judge calls 58.6% of the pairs "similar", against 20.4% for the best decoder-vector baseline.
> - **Where to be careful.** A centroid-only ablation in the same space gets most of the way there, and sometimes beats full optimal transport. The judge also reads the same activating contexts the method matches on.

## The problem: a feature is not one arrow

An SAE rewrites a model's hidden state as a sparse combination of learned directions. Each direction is a "feature", and interpretability work increasingly treats features as the units of explanation. Two chores follow immediately.

The first is **feature matching**. You train a separate SAE on every layer, so feature 2992 at layer 12 has no relationship, by index, to anything at layer 25. To follow a concept through the network you have to pair features up yourself.

The second is **circuit compression**. A [sparse feature circuit](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models) can contain hundreds of feature nodes. People make it readable by hand, grouping nodes that mean roughly the same thing into "supernodes". That does not scale.

Cao, Do and Thai make a simple observation: both chores need the same primitive, a **semantic distance** between two features that may live at different layers. Once you have it, matching is nearest-neighbour search and compression is clustering.

The usual shortcut for that distance is geometry on decoder vectors. SAE Match (Balagansky et al.) takes the L2 distance between threshold-scaled decoder columns. Feature Flow (Laptev et al.) takes cosine similarity. The paper's objection is that decoder vectors from two layers were learned to reconstruct two different distributions, so their coordinates are not directly comparable. The methods work reasonably on adjacent layers, where the distributions are close, and degrade as the gap grows.

![Figure 1 from Cao et al. (2026): automated circuit compression on the Dallas circuit beside the manual version, and on a rhyming circuit that has none](/imgs/blogs/semantic-optimal-transport-for-sparse-autoencoder-feature-matching-and-circuit-fig1.webp)

*Figure 1 from the paper. Left: the method's supernodes for the "capital of the state containing Dallas" prompt next to the open-source manual grouping. Right: a rhyming-couplet circuit for which no manual compression exists.*

## Background in four symbols

Let $x^{(\ell)} \in \mathbb{R}^{d_\ell}$ be the hidden state at layer $\ell$ for one token. An SAE with $F_\ell \gg d_\ell$ features encodes and reconstructs it as

$$
a^{(\ell)}(x^{(\ell)}) = \sigma\left(W_{enc}^{(\ell)} x^{(\ell)} - b_{enc}^{(\ell)}\right), \qquad \hat{x}^{(\ell)} = W_{dec}^{(\ell)}\, a^{(\ell)}(x^{(\ell)}) + b_{dec}
$$

Here $W_{enc}^{(\ell)} \in \mathbb{R}^{F_\ell \times d_\ell}$, $W_{dec}^{(\ell)} \in \mathbb{R}^{d_\ell \times F_\ell}$, the two $b$ terms are biases, and $\sigma$ is a sparsifying activation such as TopK. Activations are assumed nonnegative.

The last symbol is the corpus: $T$ token positions, each with a hidden state at every layer. Everything the method knows about a feature comes from where it fires on those $T$ tokens.

## Technique 1: a feature as a weighted cloud of contexts

**The problem.** A decoder column says which direction a feature writes. It does not say which inputs make it fire, or whether it fires on one kind of context or three unrelated ones.

**The intuition.** Describe a restaurant by its address and you learn where it is. Describe it by the 500 meals people most often order, weighted by popularity, and you learn what it is. The second description is a distribution, and two restaurants in different cities can be compared by it.

**The mechanism.** For feature $i$ at layer $\ell$, take the $K$ tokens in the corpus where it activates most strongly. Call that index set $I_{i,T}^{(\ell),K}$. Give each selected token a weight proportional to its activation:

$$
w_{i,t}^{(\ell)} = \frac{a_i^{(\ell)}(x_t^{(\ell)})}{\sum_{s \in I_{i,T}^{(\ell),K}} a_i^{(\ell)}(x_s^{(\ell)})}, \qquad \mu_{i,T}^{(\ell)} = \sum_{t \in I_{i,T}^{(\ell),K}} w_{i,t}^{(\ell)}\, \delta_{x_t^{(\ell)}}
$$

$\delta_x$ is a point mass at $x$. So $\mu_{i,T}^{(\ell)}$ is a set of up to $K$ points in $d_\ell$ dimensions, with weights summing to one. The main experiments use $K = 500$.

**A small example.** A feature fires on three tokens with activations 6, 3 and 1. The weights are 0.6, 0.3 and 0.1. If you multiply every activation by 10, the weights do not change. That is the whole content of the paper's Proposition 1: the representation is invariant to rescaling $a_i$ by any $\alpha > 0$. It matters in practice because activation magnitudes differ a lot between layers, and normalisation removes that difference by construction.

**Why it helps.** A feature with two distinct firing modes keeps both. A single vector, or a single average, puts it somewhere between them, possibly on top of an unrelated feature that lives there.

![A target feature with two firing modes, a source that shares both modes, and a source sitting at their average: centroids tie while the Wasserstein distance separates them](/imgs/blogs/semantic-optimal-transport-for-sparse-autoencoder-feature-matching-and-circuit-1.webp)

*A constructed one-dimensional case. All three features share the centroid 2, so a centroid comparison cannot choose. Optimal transport scores the true twin 0 and the impostor 2.*

## Technique 2: a shared reference space

**The problem.** The cloud for a layer-12 feature lives in layer-12 coordinates. The cloud for a layer-25 feature lives in layer-25 coordinates. A distance between the two points has no meaning, for the same reason the decoder comparison was suspect.

**The intuition.** Two libraries catalogue books with different numbering schemes. You cannot compare shelf numbers. You can look up each book's ISBN, which both libraries share. In a transformer, the shared identifier is the **token position**: every layer has a hidden state for the same token.

**The mechanism.** Keep each feature's selected tokens and weights exactly as they are. Replace each support point $x_t^{(\ell)}$ with a representation $z_t^{R}$ of the same token in a common space $R$:

$$
\mu_{i,T}^{(\ell \to R)} = \sum_{t \in I_{i,T}^{(\ell),K}} w_{i,t}^{(\ell)}\, \delta_{z_t^{R}}
$$

The layer-specific part of the feature now sits entirely in *which tokens* and *what weights*. The geometry is shared. Nothing is learned: no alignment matrix, no extra training.

The paper uses two choices of $R$:

| Task | Reference space $R$ | Cost of building it |
| --- | --- | --- |
| Matching layer $B$ features to layer $A$ targets | The hidden state at the **target layer** $A$ | A lookup at the source feature's token positions |
| Compressing a circuit that spans many layers | $z_t = \text{Concat}(x_t^{(1)}, \ldots, x_t^{(L)})$ | Dimension grows to the sum of all $d_\ell$ |

![Source and target features pick their own token positions, then both read the target layer's hidden state at those positions](/imgs/blogs/semantic-optimal-transport-for-sparse-autoencoder-feature-matching-and-circuit-2.webp)

*The "projection" is indexing. The source feature chooses the contexts; the target layer supplies their coordinates.*

It is worth being precise about what this asks. For matching, the question becomes: "in the target layer's view of these tokens, do the contexts that excite the source feature look like the contexts that excite the target feature?" The source SAE's decoder never enters the computation.

That also tells you where it could fail. If the target layer has already discarded the property that distinguishes two early-layer features (say, surface form that mid layers abstract away), their clouds will look alike in that space. The paper does not test this directly.

## Technique 3: the Wasserstein distance

**The problem.** Two weighted point clouds, and usually no point in common. Overlap-based scores such as Jaccard give zero for two features that fire on different but near-identical sentences.

**The intuition.** Think of one cloud as piles of sand and the other as holes of matching total volume. The Wasserstein distance is the cheapest total work needed to fill the holes, where work is mass times distance moved.

**The mechanism.** For target feature $i$ and source feature $j$, build the $K \times K$ cost matrix $C_{pq} = c(z_p, z_q)$. The ground cost $c$ used in the experiments is L2 distance in $R$. Then solve

$$
\hat{D}_R(i,j) = \min_{\pi \in \Pi_{ij}} \sum_{p} \sum_{q} \pi_{pq}\, C_{pq}, \qquad \Pi_{ij} = \left\{ \pi \geq 0 : \sum_q \pi_{pq} = w_{i,p}, \;\; \sum_p \pi_{pq} = w_{j,q} \right\}
$$

$\pi_{pq}$ is the amount of mass shipped from target context $p$ to source context $q$. The two constraints say every unit leaves and every unit arrives. In practice the authors approximate the solution with Sinkhorn iterations (Cuturi, 2013), which add an entropy term and alternate row and column rescaling. I could not find the regularisation strength stated in the paper.

**A worked example.** Target contexts sit at positions 0 and 4 with weight 0.5 each. Source B sits at 0 and 4 with weight 0.5 each: every unit moves distance 0, so $W = 0$. Source C is a single context at 2 with weight 1: each half travels distance 2, so $W = 0.5 \cdot 2 + 0.5 \cdot 2 = 2$. All three have the same mean.

A sketch of the computation:

```python
def feature_cloud(acts, K=500):          # acts: (T,) activations of one feature
    top = acts.topk(K)
    keep = top.values > 0
    idx, w = top.indices[keep], top.values[keep]
    return idx, w / w.sum()

def semantic_distance(tgt_acts, src_acts, Z):   # Z: (T, d_R) reference states
    p, a = feature_cloud(tgt_acts)
    q, b = feature_cloud(src_acts)
    C = torch.cdist(Z[p], Z[q])          # (|p|, |q|) L2 ground cost
    plan = sinkhorn(a, b, C)             # any entropic OT solver
    return (plan * C).sum()
```

**When it fails.** L2 treats the reference space as flat. The authors name this as their primary limitation and suggest geometry-aware costs, for example one built from a flow-matching velocity field. There is a further practical issue: L2 on raw residual states is dominated by high-variance directions, which need not be the semantically interesting ones.

## The two pipelines

### Cross-layer matching

The match for target feature $i$ is the nearest source feature:

$$
\hat{M}_{A \to B}(i) = \arg\min_{j \in F^{(B)}} \hat{D}_R(i,j)
$$

Solving transport against every source feature would be too slow with tens of thousands of candidates. So the algorithm first computes each cloud's weighted centroid $\bar{\mu} = \sum_t w_t z_t$, shortlists the source features whose centroids are closest to the target's, and runs Sinkhorn only on the shortlist.

The shortlist size is stated two ways: Algorithm 1 says top-50, and the setup section C.3 says $M = 25$. Either way, a source feature that the centroid prefilter drops can never be recovered, however good its transport score would have been. Keep that in mind for the ablation below. The paper reports no runtime for either stage.

### Circuit compression

Given a circuit $G = (V, E)$ with nodes $u = (\ell, i)$, the stated objective is a partition into supernodes that minimises average within-group distance:

$$
\hat{C} = \arg\min_{C} \sum_{C_k \in C} \frac{1}{|C_k|(|C_k|-1)} \sum_{u \neq v \in C_k} \hat{D}_R(u,v)
$$

The implementation computes all pairwise Sinkhorn distances in the concatenated space, then applies agglomerative clustering with a chosen number of supernodes $m$. Note that the edges $E$ play no role: nodes are grouped by *when they fire*, not by *what they connect to*. Two features with identical contexts but opposite causal effects on the output would be merged.

## What the theory does and does not guarantee

The paper states four results. They are correct-looking and mostly light.

**Proposition 1** (rescaling invariance) follows from the normalisation, as above.

**Theorem 1** (stability) says that if the ground cost is coordinate-wise Lipschitz with constants $L_x$ and $L_y$, then perturbing the clouds moves the score by a bounded amount:

$$
\left| W_c(\mu, \nu) - W_c(\tilde{\mu}, \tilde{\nu}) \right| \leq L_x\, W_\rho(\mu, \tilde{\mu}) + L_y\, W_\rho(\nu, \tilde{\nu})
$$

where $\rho$ is a base metric on $R$. For a metric cost this is essentially the triangle inequality for Wasserstein distance. It says small shifts in the top-$K$ set cannot swing the score wildly.

**Theorem 2** (matching recovery) is the standard margin argument. If every empirical score is within $\epsilon_i$ of its population value, and the gap $\Delta_i$ between the best and second-best source exceeds $2\epsilon_i$, the nearest neighbour is unchanged. The useful practical reading is that matches with a small gap should be flagged as unreliable. The experiments do not report the distribution of those gaps.

**Theorem 3** (supernode recovery) assumes fixed semantic centres $\xi_1, \ldots, \xi_m$, assigns each cloud to the centre with the smallest expected distance, and shows the assignment survives if the empirical cloud is within half the margin $\Gamma_i$ of the true one. The catch: the actual compression algorithm is agglomerative clustering, not nearest-centre assignment. The theorem does not cover the procedure that produced Table 2.

"Population" here also means "the distribution this corpus and this feature would give with infinite samples". None of these results says the distance tracks meaning. That is an empirical question.

## Experiments

The setup: JumpReLU SAEs from Gemma Scope on MLP outputs of Gemma-2-2B, and TopK SAEs the authors trained themselves on the GPT-2 residual stream. Matching is evaluated on 100 target features per setting, each firing at least 30 times, over 1.28M tokens of the Pile for Gemma and 128K tokens for GPT-2.

An LLM (gpt-oss-120b) captions each feature of a matched pair from its activating tokens, then rates the two captions "similar" (3), "maybe" (2) or "different" (1). **LLM Eval** is the mean score and **Acc** is the percentage rated similar. CE and VE measure what happens to the model when the matched source feature is substituted for the target feature in the reconstruction.

### Matching

Accuracy (%) from Table 1, keeping the strongest rows:

| Setting | This method | Feature Flow | SAE Match | Attribution |
| --- | --- | --- | --- | --- |
| GPT-2, layer 5 and 6 | **68.2** | 66.2 | 55.6 | 8.6 |
| GPT-2, layer 5 and 11 | **23.2** | 20.0 | 22.2 | 10.6 |
| GPT-2, layer 0 and 11 | **17.2** | 12.4 | 10.0 | 6.2 |
| Gemma, layer 12 and 13 | **58.6** | 20.4 | 17.2 | 27.2 |
| Gemma, layer 12 and 25 | **33.6** | 10.0 | 6.6 | 13.0 |
| Gemma, layer 0 and 25 | **34.8** | 8.4 | 8.0 | 11.6 |

The two models tell different stories. On Gemma the gap is large and consistent, roughly 2x to 3x over the next best method. On GPT-2 it is small: 68.2 against 66.2 on adjacent layers, and 23.2 against 22.2 (with intervals of roughly 2 points each) for layers 5 and 11. The paper does not explain the split. SAE type, hook point (MLP output against residual stream) and model all differ at once, so the experiment cannot separate them.

The CE and VE columns are presented as evidence of functional equivalence, but they barely move. Gemma adjacent-layer CE is 2.74784 for this method and 2.74774 for Feature Flow; GPT-2 adjacent-layer CE is 3.775 against 3.774. Swapping one feature out of a whole dictionary changes the reconstruction very little whichever feature you pick. I would not rank methods on these columns.

### Does the cloud matter? The centroid ablation

The most informative experiment is in Appendix E. It keeps the shared space but collapses each cloud to its weighted centroid, then compares centroids with the same cost. This isolates what optimal transport adds.

![Full optimal transport against centroid-only matching accuracy across six layer settings, where the full method wins four and loses two](/imgs/blogs/semantic-optimal-transport-for-sparse-autoencoder-feature-matching-and-circuit-4.webp)

*Redrawn from Table 6. The centroid baseline is close in most settings and ahead in two.*

Full transport wins four of six matching settings, mostly by 1 to 3 points, and loses two: 17.2 against 19.6 on GPT-2 layers 0 and 11, and 33.6 against 39.6 on Gemma layers 12 and 25. Meanwhile the centroid baseline still crushes the decoder-vector methods on Gemma (55.2 against 20.4 on adjacent layers).

So on matching, most of the gain comes from **the shared reference space and the activation-weighted contexts**, and much less from transport itself. The paper summarises the ablation as stronger performance "on the majority of the setups", which is accurate but undersells how cheap the centroid version is: one vector per feature, no Sinkhorn, and a single matrix multiply to score all pairs.

On circuit compression the distribution earns more. From Table 7, full transport beats the centroid version in all four cells, by 0.6047 to 0.5641 on Gemma with 50 nodes and by 0.7368 to 0.7097 on GPT-2 with 200 nodes. That setting uses the concatenated space, where an average over contexts plausibly loses more.

### How many contexts do you need?

Appendix D varies $K$ over 1, 16, 256 and 500.

![Matching accuracy on Gemma-2-2B as the number of contexts per feature grows from 1 to 500](/imgs/blogs/semantic-optimal-transport-for-sparse-autoencoder-feature-matching-and-circuit-3.webp)

*Redrawn from Table 4. Most of the improvement arrives by 16 to 256 contexts.*

With $K = 1$ a feature is one hidden state and transport reduces to a point distance. On Gemma layers 12 and 13, accuracy jumps from 37.6 to 61.0 at $K = 16$ and then stays flat. The longer-range settings keep improving until around 256. On the two GPT-2 setups that target layer 11, $K$ hardly matters.

The appendix also notes that rerunning at $K = 500$ reproduces the published matches for only 86% to 98% of target features. That is a useful honesty note, and it means differences of a few points between methods deserve caution.

### Subtle distinctions: digit addition

This is the cleverest test. Prompts have the form "p1 + p2 =" with both numbers from 0 to 9. A feature's activations on the "=" token form a 10 by 10 grid, and the grid *is* the ground truth: a "first number is 5" feature lights one row.

![Figure 3 from Cao et al. (2026): activation grids for a target digit-addition feature and the match chosen by each method](/imgs/blogs/semantic-optimal-transport-for-sparse-autoencoder-feature-matching-and-circuit-fig3.webp)

*Figure 3 from the paper. The target lights a row and a column at 6. The method's pick shares more of that structure than the baselines' picks, though not all of it.*

Ten volunteers ranked candidates blind on 100 target features, all from layer 19 MLP of Gemma-2-2B, so decoder-based methods are compared inside a single dictionary where their geometry should be valid.

![Figure 2 from Cao et al. (2026): valid and best rates in the blind digit-addition survey](/imgs/blogs/semantic-optimal-transport-for-sparse-autoencoder-feature-matching-and-circuit-fig2.webp)

*Figure 2 from the paper. "Valid" means a volunteer accepted the match; "Best" means it was preferred over the other methods' picks.*

The gap is very large: a little over half of this method's matches are judged valid, and each baseline is in the single digits. That result makes sense. Two "ones digit is 6" features can write to different directions, because they do different things downstream, while firing on the same inputs. Decoder similarity measures the writing, and this task scores the firing. It is strong evidence that the method finds features with similar *input selectivity*. It is not evidence about similar *causal role*.

### Circuit compression

Circuits are built following Marks et al., with attribution patching for node scores, on 200 prompts. For each supernode, a judge captions half of the sampled features, then has to identify the held-out members among distractors from other supernodes.

| Method | Gemma, 50 nodes | GPT-2, 50 nodes | Gemma, 200 nodes | GPT-2, 200 nodes |
| --- | --- | --- | --- | --- |
| This method | **0.605** | 0.688 | **0.640** | **0.737** |
| Feature Flow | 0.519 | **0.690** | 0.552 | 0.718 |
| SAE Match | 0.549 | 0.557 | 0.620 | 0.720 |
| LLM selection | 0.582 | 0.654 | not run | not run |
| Attribution | 0.503 | 0.639 | 0.527 | 0.654 |

The method is best or tied in every column. Against the strongest baseline in each column the margin is about 2 points, and GPT-2 at 50 nodes is a tie. To read the absolute numbers you need the chance level, which the paper does not state. The appendix describes three held-out members mixed with three outsiders, so if each candidate is scored as a yes or no decision, chance sits near 0.5, and 0.60 is a modest step above it. Note also that this section's appendix names Llama-3.3-70b as the judge, while matching uses gpt-oss-120b.

The qualitative examples are encouraging. On the Dallas prompt the automatic supernodes resemble the manual Neuronpedia grouping, with a Texas cluster feeding the output "Austin". The authors also mine "modular feature groups" by tracking which features repeatedly land in the same supernode across many circuits, and report a bracket-detecting group and an induction group in incrementing-sequence circuits.

## Critique

**What is strong.** The framing is right: matching and supernode construction really are the same distance problem, and the solution needs no training. Using token position as the alignment is simple and effective. The authors ran the two ablations a skeptical reader would ask for (centroid-only and $K$), and published results that complicate their own story.

**What is weak.**

The primary metric shares its evidence with the method. The judge captions features from their activating tokens, and the method matches features by the hidden states of their activating tokens. Decoder-based baselines optimise a different notion of similarity (what a feature writes) and are then graded on what it reads. The large Gemma gaps may partly reflect that alignment between method and judge.

The headline ingredient is not the main source of gain. "Semantic optimal transport" suggests transport does the work, while Table 6 says the shared space does most of it for matching.

Several details are inconsistent or missing: shortlist size (50 against 25), Sinkhorn regularisation, runtime and memory, and the corpus and chance level for some evaluations. For a method pitched as scalable, the lack of any cost measurement is the biggest gap. A $500 \times 500$ transport problem per candidate pair is not free.

**Missing ablation.** A token-overlap baseline: weighted Jaccard over the two top-$K$ token sets, with no hidden states at all. If adjacent-layer features fire on largely the same tokens, that trivial score could be competitive. It is the other half of the decomposition the centroid ablation started.

**What would change my mind** about transport being worth it: a causal evaluation on long-range pairs, such as steering with the matched feature and comparing the change in output distribution to steering with the target, where full transport beats both the centroid and weighted-Jaccard baselines by more than the run-to-run noise.

## What I would take from this

If you work with per-layer SAEs today, the cheap version is worth trying first: take each feature's top activating tokens, average the target layer's hidden states there with activation weights, and do nearest-neighbour search on those centroids. It is a few lines of code and, by the paper's own numbers, gets close to the full method on matching. Reach for Sinkhorn when you are clustering circuit nodes, or when you expect features with several unrelated firing modes.

And treat the output as "these two features fire on similar things". That is a real and useful statement. It is different from "these two features do the same thing", which still needs an intervention to establish. For that side of the question, see how [transcoder circuits](/blog/paper-reading/ai-interpretability/transcoders-find-interpretable-llm-feature-circuits) separate input-dependent activation from input-independent weights, and how [feature absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders) can make a feature's firing set a misleading description of its concept.

## References

- Tue M. Cao, Nguyen Do, My T. Thai. *Semantic Optimal Transport for Sparse Autoencoder Feature Matching and Circuit Compression.* NeurIPS 2026. [arXiv:2605.28567](https://arxiv.org/abs/2605.28567)
- Code: [github.com/tue147/semantic-optimal-transport](https://github.com/tue147/semantic-optimal-transport)
- Balagansky et al. *Mechanistic Permutability: Match Features Across Layers.* [arXiv:2410.07656](https://arxiv.org/abs/2410.07656)
- Laptev et al. *Analyze Feature Flow to Enhance Interpretation and Steering in Language Models.* [arXiv:2502.03032](https://arxiv.org/abs/2502.03032)
- Cuturi. *Sinkhorn Distances: Lightspeed Computation of Optimal Transport.* NeurIPS 2013.
- Related reading: [sparse feature circuits](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models), [transcoder feature circuits](/blog/paper-reading/ai-interpretability/transcoders-find-interpretable-llm-feature-circuits), [transporting activations](/blog/paper-reading/ai-interpretability/controlling-language-and-diffusion-models-by-transporting-activations)
