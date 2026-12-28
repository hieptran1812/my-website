---
title: "Learning Coherent Representations: Making Feature Space Share the Shape of Sample Space"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Gaukstad, Vaupel, Olsen, Hermansen and Dunn define coherent activation matrices, prove that coherence forces samples and features to share topology through a Vietoris-Rips interleaving, and turn the definition into COH, a differentiable regularizer tested on autoencoders and a small BERT."
tags: ["paper-reading", "interpretability", "topological-data-analysis", "coherence", "representation-geometry", "vietoris-rips", "interleaving", "sparse-features", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Learning Coherent Representations: A Topological Approach to Interpretability"
  authors: "Sigurd Gaukstad, Melvin Vaupel, Valdemar Kargård Olsen, Erik Hermansen, Benjamin A. Dunn"
  venue: "ICML 2026"
  url: "https://arxiv.org/abs/2606.02841"
---

> [!tldr]
> - **Claim.** Treat a non-negative latent layer as a matrix whose rows are samples and whose columns are features. If every sample's activation sits on nearby features and every feature fires on nearby samples (the authors call this *coherence*), then the point cloud of samples and the point cloud of features are provably close in topology: a coherent matrix induces an interleaving between their Vietoris-Rips filtrations.
> - **Why it matters.** Sparsity limits *how many* inputs a feature fires on. Coherence limits *which* ones: they must be neighbours. That is the property that makes grid cells and head-direction cells readable, and it gives you an interpretable feature *space*, not just a pile of individually labelled features.
> - **Most surprising result.** On a rotated digit autoencoder, every single COH feature is tuned to an angle (100% versus 63% for L1), and in a toy two-circle setting L1 sparsity makes coherence *worse* than doing nothing (locality 4.62 versus 0.53 for the plain model).
> - **Where it is thin.** All experiments are small: a 256-dimensional bottleneck and a 2-block BERT with a 2,000-word vocabulary. The theorem needs the barycentric maps to be 1-Lipschitz, and one of them breaks that on roughly 3 to 4% of sampled pairs.

Most interpretability work audits features one at a time. You take a sparse autoencoder latent, read its top activating examples, and decide whether they share a theme. This paper asks a different question: when you look at *all* the features together, does their arrangement mean anything?

In a typical network the answer is no. Samples have a meaningful geometry (similar inputs land near each other), but the feature space is a shapeless cloud. The authors, a group from NTNU in Trondheim with one foot in grid-cell neuroscience, want the two spaces to mirror each other. They give a definition, a theorem, a loss function and four experiments. I read the arXiv version (2606.02841v1, June 2026), which matches the ICML 2026 PMLR title.

## The problem: sparse features can still be scattered

Start with the failure the paper is built around. A sparse autoencoder penalizes the L1 norm of its latent code, so each feature fires rarely. Rare is not the same as coherent. A feature can fire on three inputs that have nothing to do with each other, and you will stare at its top examples trying to invent a story.

Neuroscience offers a contrast. Head-direction cells each fire for a contiguous arc of headings. Grid cells tile physical space with periodic firing fields. Because each neuron's activity is concentrated on a connected region of the state space, you can read the animal's heading off the population: the map from state to response is geometrically organized.

![Sparse is not coherent: the same ring of samples, with a sparse feature lit on three scattered points and a coherent feature lit on a contiguous arc](/imgs/blogs/learning-coherent-representations-a-topological-approach-to-interpretability-1.webp)

Both features above are sparse. Only the right one is coherent, and a full set of such features would tile the circle into overlapping arcs, the way head-direction cells tile the compass.

The authors restrict themselves to unsupervised settings (autoencoder bottlenecks and token embeddings). Their reason is honest: in a supervised classifier, cross-entropy collapses within-class variation, so the sample space is nearly discrete and there is little shape for coherence to preserve.

## Rows and columns as two point clouds

The key move is to stop thinking of a latent layer as a set of vectors and start thinking of it as a matrix. Take a batch of $m$ samples, encode them into an $n$-dimensional non-negative latent, and stack the codes:

$$
M \in \mathbb{R}_{\ge 0}^{m \times n}, \qquad R = \{r_1, \dots, r_m\} \subset \mathbb{R}^n, \qquad C = \{c_1, \dots, c_n\} \subset \mathbb{R}^m .
$$

Here $r_i$ is row $i$ (sample $i$'s activation across all features) and $c_j$ is column $j$ (feature $j$'s activation across all samples). Both sets are point clouds with their own Euclidean distances, so both have a shape you can measure with persistent homology.

![Figure 1 from Gaukstad et al. (2026): an autoencoder's latent matrix, with rows living in row space, columns in column space, and barycentric maps between them](/imgs/blogs/learning-coherent-representations-a-topological-approach-to-interpretability-fig1.webp)

Rows and columns live in different dimensions ($\mathbb{R}^n$ versus $\mathbb{R}^m$) and their pairwise distances can sit on wildly different scales. The authors fix this by dividing each metric by its mean pairwise distance, written $\bar d_R$ for rows and $\bar d_C$ for columns. After that, "close" means close relative to the typical spacing in that space.

The question becomes: can we build maps between the row cloud and the column cloud that roughly preserve nearness in both directions? If yes, the two clouds have the same large-scale topology, and features inherit meaning from the samples they attend to.

## Technique 1: barycentric maps, from a sample to a point among features

**Problem.** We need a way to send a sample to the feature space. A sample is not a feature, so there is no obvious target.

**Analogy.** Picture each feature as a town on a map and a sample as a traveller who spends time in several towns. The traveller's "home" in feature space is the time-weighted average of the towns they visit.

**Mechanism.** Turn each row into a probability vector over features, and each column into a probability vector over samples, using a *normalization kernel*. The paper allows any continuous map to the simplex (L1, softmax) and uses squared L1 normalization in experiments:

$$
w^{(i)}_j = \frac{M_{ij}^2}{\sum_k M_{ik}^2}, \qquad v^{(j)}_i = \frac{M_{ij}^2}{\sum_k M_{kj}^2}.
$$

Here $w^{(i)}$ is sample $i$'s weight over the $n$ features and $v^{(j)}$ is feature $j$'s weight over the $m$ samples. Squaring concentrates weight on dominant activations without adding a temperature hyperparameter. The barycentric maps are then just weighted averages:

$$
\phi(r_i) = w^{(i)} M^{\top} = \sum_j w^{(i)}_j \, c_j, \qquad \psi(c_j) = v^{(j)} M = \sum_i v^{(j)}_i \, r_i .
$$

So $\phi$ sends a sample to a point in the convex hull of the feature columns, and $\psi$ sends a feature to a point in the convex hull of the sample rows. Both are linear and cheap, which is why the authors stick to the Euclidean norm even while conceding it can suffer in high dimension.

**Worked example (author-computed).** Take four samples and three features:

| | feature 1 | feature 2 | feature 3 |
|---|---|---|---|
| sample 1 | 2 | 0 | 0 |
| sample 2 | 1 | 1 | 0 |
| sample 3 | 0 | 1 | 1 |
| sample 4 | 0 | 0 | 2 |

The columns are $c_1 = (2,1,0,0)$, $c_2 = (0,1,1,0)$, $c_3 = (0,0,1,2)$. Sample 2 squares to weights $(0.5, 0.5, 0)$, so $\phi(r_2) = 0.5\,c_1 + 0.5\,c_2 = (1, 1, 0.5, 0)$, the midpoint between features 1 and 2. Sample 1 puts all its weight on feature 1, so $\phi(r_1) = c_1$ exactly.

**When it fails.** A barycenter is always defined, but it can land in empty space between features that have nothing in common. That is the case the next technique measures.

## Technique 2: locality and covering, the two halves of coherence

### Locality: is the barycenter a fair summary?

A weighted average is a fair summary only when the things being averaged are close together. The paper measures this with the Fréchet variance, the weighted mean squared distance from the barycenter:

$$
\operatorname{Var}_R(r_i) = \sum_{j=1}^{n} w^{(i)}_j \,\lVert \phi(r_i) - c_j \rVert_2^2, \qquad \operatorname{Var}_C(c_j) = \sum_{i=1}^{m} v^{(j)}_i \,\lVert \psi(c_j) - r_i \rVert_2^2 .
$$

A matrix is $\epsilon$-local if every row variance and every column variance is at most $\epsilon$. In words: every sample attends to a cluster of nearby features, and every feature attends to a cluster of nearby samples.

Back to the toy matrix (author-computed). For sample 2, both $c_1$ and $c_2$ sit at squared distance 1.25 from the midpoint, so $\operatorname{Var}_R(r_2) = 1.25$. The column metric's mean pairwise distance is $\bar d_C \approx 2.545$, giving a normalized variance of about ${1.25 / 6.476 \approx 0.19}$. Now suppose, holding the columns fixed, that sample 2 had split its weight between features 1 and 3 instead. Those two columns are farther apart, the barycenter's spread rises to 2.5, and the normalized variance doubles to about 0.39.

![Barycenter and the locality ball: a sample split between neighbouring features has a small spread around its barycenter, a sample split between distant features has a large one](/imgs/blogs/learning-coherent-representations-a-topological-approach-to-interpretability-3.webp)

That is locality in one picture (circle size in the sketch tracks the variance, so it shows relative spread only). In the math, the radius that matters is the square root of the variance, and Proposition 3.9 turns that radius into a guarantee: snapping the barycenter to its nearest actual feature moves it by at most $\epsilon^{1/2}$.

### Covering: does every sample have a feature, and every feature a sample?

Locality alone allows a degenerate solution: a few features doing all the work while the rest sit idle, or samples no feature describes well. The second condition rules this out:

$$
\operatorname{Cov}_R(r_i) = \sum_{j=1}^{n} w^{(i)}_j \,\lVert r_i - \psi(c_j) \rVert_2^2, \qquad \operatorname{Cov}_C(c_j) = \sum_{i=1}^{m} v^{(j)}_i \,\lVert c_j - \phi(r_i) \rVert_2^2 .
$$

$\operatorname{Cov}_R(r_i)$ asks: when I go out to the features sample $i$ uses and then come back to sample space through $\psi$, do I land near $r_i$? A matrix is $\epsilon$-covered when all these round trips are within $\epsilon$.

In the toy matrix (author-computed), feature 1's column weights are $(0.8, 0.2, 0, 0)$, so $\psi(c_1) = (1.8, 0.2, 0)$. Sample 1 uses only feature 1 and sits at squared distance 0.08 from $\psi(c_1)$: well covered. Sample 2 straddles features 1 and 2 and its covering is 0.89, or about 0.22 after normalizing by the row metric ($\bar d_R \approx 1.995$).

A matrix that is both $\epsilon$-local and $\epsilon$-covered is **$\epsilon$-coherent**. The heatmaps below show what that looks like for data on a circle.

![Coherent versus incoherent activation matrix: a circular banded matrix where each feature covers one arc of samples, beside a matrix with the same sparsity but scattered support](/imgs/blogs/learning-coherent-representations-a-topological-approach-to-interpretability-2.webp)

Both matrices have the same number of active cells per column, so an L1 penalty cannot tell them apart. Only the left one is coherent, because each column's support is a contiguous run of angle-ordered samples.

## Technique 3: the interleaving theorem

**Problem.** "Shares topology" needs a precise meaning that does not force us to pick a homology degree in advance.

**Mechanism.** The Vietoris-Rips filtration of a point set $P$ is a nested family of simplicial complexes indexed by scale $t$:

$$
VR_t(P) = \{\sigma \subseteq P,\ \sigma \neq \emptyset \;:\; d(x, y) \le 2t \ \text{for all } x, y \in \sigma\}.
$$

As $t$ grows, points join into edges, triangles and higher simplices, and loops appear and fill in. Two filtrations are $\delta$-interleaved if there are maps from scale $t$ of one into scale $t + \delta$ of the other, in both directions, that commute with the inclusions up to homotopy. Two $\delta$-interleaved spaces have the same shape at every scale above $\delta$. Since the interleaving distance bounds the bottleneck distance between persistence diagrams, any loop living much longer than the shift appears in both.

The paper needs maps between actual points, not convex hulls, so it defines *snapping* maps: $\Phi(r_i)$ is the column nearest to $\phi(r_i)$, and $\Psi(c_j)$ is the row nearest to $\psi(c_j)$. Two propositions bound the cost of snapping and of round trips:

$$
\lVert \phi(r_i) - \Phi(r_i) \rVert_2 \le \epsilon^{1/2} \ \ (\text{if } \epsilon\text{-local}), \qquad \lVert r_i - \psi \circ \phi(r_i) \rVert_2 \le \epsilon^{1/2} \ \ (\text{if } \epsilon\text{-covered}).
$$

The first proof is three lines: the weights sum to one and the nearest column is no farther than any column, so the squared snap distance is bounded by the variance. The second uses linearity of $\psi$ and Jensen's inequality.

**Theorem 3.12.** If $M$ is $\epsilon$-coherent and $\phi, \psi$ are 1-Lipschitz, the snapping maps induce an $\epsilon^{1/2}$-interleaving between $VR(R)$ and $VR(C)$. With $K$-Lipschitz maps the shift grows to $K\epsilon^{1/2}$.

![Figure 2 from Gaukstad et al. (2026): PCA projections and persistence diagrams of rows and columns for a coherent matrix (epsilon 0.18) and a non-coherent one (epsilon 1.46) built on a circle](/imgs/blogs/learning-coherent-representations-a-topological-approach-to-interpretability-fig2.webp)

Figure 2 makes the theorem concrete. Both matrices have circular rows. Only the coherent one (left, $\epsilon = 0.18$) has circular columns with a matching persistent loop in $H_1$. The non-coherent columns ($\epsilon = 1.46$) are a blob.

**When it fails.** The bound is in normalized units where the mean pairwise distance is 1. At the reported $\epsilon = 0.14$, the shift is $\sqrt{0.14} \approx 0.37$ (author-computed), more than a third of the typical spacing. That is enough to guarantee a big loop survives, not that small structure matches.

## Technique 4: COH, the trainable version

The definition uses worst-case bounds over every row and column, which is neither smooth nor cheap. Algorithm 1 relaxes it into a loss computed on each batch $M \in \mathbb{R}_{\ge 0}^{B \times L}$ (batch by latent):

1. **Scale.** Estimate $\bar d_R$ and $\bar d_C$ by sampling pairs.
2. **Weights and barycenters.** Squared L1 weights, then $\phi = W M^{\top}$ and $\psi = V M$.
3. **Normalized terms.** Row variance divided by $\bar d_C^2$, row covering by $\bar d_R^2$, and the mirror for columns.
4. **Threshold and top-k.** Penalize only the excess over a target $\tau$, and only for the $k$ worst rows and columns:

$$
\mathcal{L}_{\text{COH}} = \operatorname{TopK}_{k_R}\!\left[\operatorname{Var}_R - \tau\right]_+ + \operatorname{TopK}_{k_C}\!\left[\operatorname{Var}_C - \tau\right]_+ + \operatorname{TopK}_{k_R}\!\left[\operatorname{Cov}_R - \tau\right]_+ + \operatorname{TopK}_{k_C}\!\left[\operatorname{Cov}_C - \tau\right]_+ .
$$

The threshold matters because perfect coherence ($\epsilon = 0$) is only possible for constant orthogonal blocks. Top-k matters because $\epsilon$-coherence is a worst-offender property, so averaging would chase the wrong quantity. The paper's defaults are $\tau = 0.1$ and $k_R = k_C = 15$.

The full objective, in my notation, is reconstruction (or masked-LM) loss plus $\lambda_{\text{COH}} \mathcal{L}_{\text{COH}}$, optionally plus an L1 term. The authors use $\lambda_{\text{COH}} = 10^{-3}$ on MNIST and ${10^{-5}}$ on the toy. Cost is $O(B^2 L + B L^2)$ per batch, dominated by the barycenters. The variance simplifies to $\sum_j W_{ij}\lVert c_j\rVert^2 - \lVert\phi(r_i)\rVert^2$, which avoids materializing all pairwise differences.

Two practical details from the BERT appendix:

- **The loss can cheat.** It can split the vocabulary into two clusters (verbs versus the rest), push them apart, inflate the mean pairwise distance, and lower the normalized score. The fix is to sample sub-matrices locally: one global step on 1,024 tokens plus five local steps on 128-token by 32-feature neighbourhoods around random anchors, phased in by a scheduler.
- **Direction matters.** Coherence can bend tokens to fit features instead of features to fit tokens. The authors downweight the row terms by 10x relative to the column terms.

## Experiments: does the feature space take the shape of the data?

### Metrics

The paper scores interpretability against known structure. **MRL** (mean resultant length) is the magnitude of a feature's activation-weighted average of $e^{i\theta}$ over sample angles, so 1 means all activation at one angle and 0 means spread around the circle. A feature with MRL above 0.5 counts as *tuned*. **MRL180** doubles the angles to catch features that fire on antipodal orientations. The **component score** measures whether a feature concentrates on one of $K$ classes, rescaled from 0 (uniform) to 1 (one class); above 0.5 counts as *pure*.

### Two circles

20,000 points from two disjoint circles embedded in 512 dimensions, a 256-dimensional Softplus bottleneck, compared against a plain autoencoder and an L1 one.

![Figure 3 from Gaukstad et al. (2026): UMAP views of latent samples and latent features with persistence diagrams for the vanilla, L1 and COH autoencoders on the two-circles toy](/imgs/blogs/learning-coherent-representations-a-topological-approach-to-interpretability-fig3.webp)

All three models get the sample space right: two loops. Only COH gives two loops in feature space too. The table quantifies it.

![Table 1 from Gaukstad et al. (2026): reconstruction, sparsity, tuning, purity, locality and covering for the two-circles experiment](/imgs/blogs/learning-coherent-representations-a-topological-approach-to-interpretability-fig4.webp)

Read three things off it. Reconstruction error is identical to four significant figures. COH reaches 100% tuned and 90.2% pure features while being *less* sparse than L1 (73.9% versus 28.8% active). And L1's locality and covering (4.62 and 4.58) are far worse than the vanilla model's (0.53 and 0.44): pushing features to be rare actively scatters them. The authors checked the 1-Lipschitz assumption on 1,000 by 256 sampled pairs and report a $(0.14)^{1/2}$-interleaving.

### One rotated digit

The digit 6 rotated through 72 angles, 250 samples per angle, five seeds.

![Figure 4 from Gaukstad et al. (2026): the single-digit experiment, with only the COH model showing a matching circle in both latent samples and latent features](/imgs/blogs/learning-coherent-representations-a-topological-approach-to-interpretability-fig5.webp)

| Model | MSE | Active % | MRL | % tuned | Locality | Covering |
|---|---|---|---|---|---|---|
| Vanilla | 0.012 | 53.3 | 0.46 | 43.8 | 1.11 | 0.87 |
| L1 | 0.010 | 19.5 | 0.58 | 63.3 | 3.67 | 2.84 |
| COH | 0.011 | 33.2 | 0.88 | 100.0 | 0.15 | 0.15 |

Every COH feature is tuned, with zero variance across seeds. Decoding circular coordinates from the most persistent $H_1$ class in both spaces recovers the true generating angles, and assigning each sample the angle of its top feature agrees with the sample-space circle. That is the "readout" property from head-direction cells, reproduced. The Lipschitz check here is less clean: $\psi$ violates it on under 0.002% of pairs but $\phi$ violates it on ${4.2 \pm 0.9}$% with mean expansion 1.045, so the guarantee is "almost" a ${0.15^{1/2}}$-interleaving.

### Two digits, and the multiple-solutions problem

Digits 3 and 7, ten seeds. Here COH alone is unstable on the interpretability metrics (purity ${0.61 \pm 0.27}$, % tuned ${26.2 \pm 26.7}$) while its locality and covering stay locked at 0.16. The authors trace this to two equally coherent solutions: in some seeds the two digits stay in separate loops, in others they merge into one circle with excellent angular tuning but no class information. The hyperparameter sweep shows the merge happening at $\lambda_{\text{COH}} = 5 \times 10^{-3}$, where purity collapses.

Adding L1 ($\lambda_{L1} = 2 \times 10^{-2}$) picks the sparsest coherent solution and resolves it: COH+L1 reaches 99.0% tuned and 91.9% pure features, at the price of a higher MSE (0.014 versus 0.008 to 0.009). The framing I like: coherence defines a set of acceptable geometries, and sparsity chooses among them.

### Token embeddings in a small BERT

A 2-block, 4-head BERT with 256-dimensional embeddings, trained with masked language modelling on word-level WikiText-2 (2,000-token vocabulary), with the embedding made non-negative through Softplus. Three variants: signed embedding, Softplus, Softplus plus COH.

![What coherence buys: percentage of tuned features on the rotated digit, and BERT features that match a word neighbourhood out of 256](/imgs/blogs/learning-coherent-representations-a-topological-approach-to-interpretability-4.webp)

| Metric (5 seeds) | Softplus + COH | Softplus only |
|---|---|---|
| Mean overlap with a Vanilla 20-NN neighbourhood | 0.45 ± 0.01 | 0.22 ± 0.00 |
| Features with overlap above 0.5 (of 256) | 77.4 ± 3.3 | 1.0 ± 0.6 |
| Features an LLM judge calls interpretable (of 256) | 87.6 ± 10.4 | 0.0 ± 0.0 |

The overlap metric uses the signed model's embedding as ground truth: for each feature's top 20 tokens, find the token whose 20 nearest neighbours best match that set. The LLM judge (Claude Opus 4.7, binary call on the top 10 tokens) found 81 interpretable features in the first COH seed: years, kinship terms, place names, units, hedging adverbs, directional prepositions. The two measures roughly agree, and the authors say themselves the LLM numbers deserve a grain of salt.

The cost (Table 7): masked-LM accuracy 0.5236 versus 0.5329 for Softplus, coherence 0.21 versus 0.50, and 3.68 seconds per epoch versus 1.87, about 2x slower (author-computed ratio).

## What is load-bearing, and what might not transfer

- **Non-negativity.** The whole construction treats rows and columns as distributions. Signed residual streams need a Softplus or ReLU layer bolted on, which changes the model you are interpreting.
- **Known ground-truth geometry.** Circles, spheres, a torus and rotations are chosen so you can check the answer. Real feature spaces do not come with a generating manifold.
- **Batch-level geometry.** Coherence is measured inside batches of 1,024. Whether a coherent batch geometry adds up to a coherent global geometry for a large dictionary is untested.
- **Scale.** 256 features and 2,000 tokens. Quadratic cost in both batch size and latent width is fine here and painful at the 16 million latent scale of modern SAEs.

## Critique

**What is strong.** The definition is clean and the theorem is real: two short propositions plus a standard lemma yield a bound that holds at the level of filtrations, so you never have to pick $H_0$ or $H_1$ ahead of time. The sparse-versus-coherent distinction is the right one, and Table 1's L1 locality of 4.62 is a crisp piece of evidence that sparsity can push in the wrong direction. The paper is unusually candid about multiple solutions, the cheating cluster split and the LLM judge's reliability.

**What is weak.**

- **The guarantee is loose and its hypothesis is not quite met.** $\epsilon^{1/2} \approx 0.37$ to ${0.39}$ of the mean spacing only certifies large-scale loops, and $\phi$ breaks 1-Lipschitz on several percent of pairs. Remark 3.13's $K$-Lipschitz version would give an honest bound with $K$ around 1.05, but the paper reports the $K = 1$ number.
- **Baselines.** The comparison is vanilla and L1. There is no TopK SAE, no topological autoencoder, no similarity-matching network, even though the related work names those.
- **Mild table drift.** The Table 4 sweep reports the vanilla single-digit model at MSE 0.011, MRL 0.55, 58% tuned, while Table 2 reports 0.012, 0.46 and 43.8%. Table 2 is averaged over five seeds and Table 4 does not say, so this is most likely seed noise, but it is not explained.
- **Downstream use.** No experiment shows a coherent feature space helping a concrete interpretability task (circuit finding, steering, editing). The case rests on the features looking readable.

**Missing ablation.** Top-k versus mean aggregation, the effect of $\tau$, and squared L1 versus softmax weights are all fixed without a sweep.

**What would change my mind.** If COH applied to a residual-stream SAE on a real language model kept reconstruction within a few percent of a TopK SAE and produced feature neighbourhoods that predict which features co-activate or can be steered together, I would treat feature-space topology as a practical tool rather than a pleasing visualization. If instead coherence at that scale only ever reproduced the coarse cluster structure already visible in the samples, the guarantee would be telling us little beyond "clusters exist".

For a sibling view that tracks topology across layers instead of mirroring it between rows and columns, see [persistent topological features in LLMs](/blog/paper-reading/ai-interpretability/persistent-topological-features-in-large-language-models). For evidence that real language models already carry circular features that coherence would want to preserve, see [not all language model features are one-dimensionally linear](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear). And for the sparse baseline this paper argues against, see [scaling and evaluating sparse autoencoders](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders).

## References

- Gaukstad, S., Vaupel, M., Olsen, V. K., Hermansen, E., Dunn, B. A. *Learning Coherent Representations: A Topological Approach to Interpretability.* ICML 2026. arXiv: [https://arxiv.org/abs/2606.02841](https://arxiv.org/abs/2606.02841). PMLR: [https://proceedings.mlr.press/v306/gaukstad26a.html](https://proceedings.mlr.press/v306/gaukstad26a.html). Venue page: [https://icml.cc/virtual/2026/poster/63582](https://icml.cc/virtual/2026/poster/63582)
- Dowker, C. H. *Homology groups of relations.* Annals of Mathematics, 1952.
- Bauer, U. *Ripser: efficient computation of Vietoris-Rips persistence barcodes.* Journal of Applied and Computational Topology, 2021.
- [Persistent topological features in large language models](/blog/paper-reading/ai-interpretability/persistent-topological-features-in-large-language-models)
- [Not all language model features are one-dimensionally linear](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear)
- [Scaling and evaluating sparse autoencoders](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders)
