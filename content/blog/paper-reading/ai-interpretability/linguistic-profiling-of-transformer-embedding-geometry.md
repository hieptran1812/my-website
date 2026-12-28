---
title: "Linguistic Profiling of Transformer Embedding Geometry: What Shape Do Nouns, Verbs and Commas Take Inside BERT and GPT-2?"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "A close reading of a CoNLL 2026 paper that splits BERT and GPT-2 token embeddings by linguistic class and measures each cloud with isotropy, linear and nonlinear intrinsic dimension, plus why two of its three metrics are secretly the same number."
tags: ["paper-reading", "interpretability", "representation-geometry", "isotropy", "intrinsic-dimension", "bert", "gpt-2", "universal-dependencies", "isoscore", "acl-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Linguistic Profiling of Transformer Embedding Geometry"
  authors: "Lucia Domenichelli, Dominique Brunato, Felice Dell'Orletta"
  venue: "CoNLL 2026 (co-located with ACL 2026)"
  url: "https://aclanthology.org/2026.conll-main.10/"
---

> [!tldr]
> - **Claim.** If linguistic categories organize a Transformer's representation space, each should leave a geometric signature. The authors split 254,820 UD English Web Treebank words by position, length, part of speech, head distance and verbal arity, and measure every class-by-layer cloud in BERT-base and GPT-2 with isotropy (IsoScore), linear intrinsic dimension (PCA99) and nonlinear intrinsic dimension (GRIDE).
> - **Why it matters.** A probe-free way to ask "how much room does the model give this kind of word?"
> - **Most surprising result.** GPT-2's global geometry is dominated by a compact cluster of sentence-initial tokens. It drags GPT-2's linear intrinsic dimension from about 600 down to roughly one between layers 3 and 7.
> - **Where it is weak.** IsoScore and participation ratio are algebraically the same quantity (I derive this below), several class differences line up with class size, and some appendix numbers disagree with the prose. Read it as a well-built descriptive atlas, not a causal account.

Most interpretability work asks yes-or-no questions: can a probe decode part of speech from layer 6? This paper asks a blunter one: **when you collect every noun in a corpus and look at where BERT puts them, what shape is that cloud?** Is it a fat ball, a thin needle, a sheet, a curled ribbon? And does the shape change when you swap nouns for determiners, or move from layer 1 to layer 12?

I read the CoNLL 2026 proceedings version from the ACL Anthology. The answer is tidy: content words, longer words and central predicates get bigger, rounder clouds; function words, sentence starts and leaf nodes get smaller, flatter ones. The interesting parts are how the metrics disagree, what GPT-2's oddity really is, and how much survives a sample-size check.

## From parsed sentences to class-conditioned clouds

Figure 1 shows the pipeline. Each of UD-EWT's 16,622 sentences (weblogs, newsgroups, emails, reviews, Yahoo! Answers) goes through the model's own tokenizer and a forward pass. For every word and layer they keep one vector, group the vectors by a linguistic label, and measure each group.

![Figure 1 from Domenichelli et al. (2026): dependency-parsed sentences are annotated with linguistic features, token embeddings are grouped by feature class, and each class cloud is characterized by isotropy, linear ID and nonlinear ID](/imgs/blogs/linguistic-profiling-of-transformer-embedding-geometry-fig1.webp)

Three details matter for everything downstream.

- **Word vectors from sub-tokens.** A word like "unbelievable" may split into several sub-tokens. The word vector $v^{(w)}(\ell) \in \mathbb{R}^D$ at layer $\ell$ is the FIRST sub-token for BERT and the LAST sub-token for GPT-2 (the last one is the only position that has seen the whole word in a causal model). $D$ is the hidden size, 768 for both models. MEAN pooling is reported as a robustness check: Spearman rank correlations between MEAN and the main convention are 0.92 to 0.997 for BERT and 0.816 to 0.842 for GPT-2.
- **Five features, each a partition.** INDEX is position in the sentence, restricted to 1 to 10. LENGTH is characters, capped at 10. POS uses the Universal POS tags. HEAD DIST is the signed distance to the syntactic head, binned to $[-6, 6]$, negative when the head comes first. VERBAL ARITY counts dependents of a verb, capped at 6.
- **No rebalancing.** Classes keep their natural sizes; uncertainty comes from a within-class bootstrap (50 resamples for spectral metrics, 200 for the neighbour one, capped at 5,000 tokens). This choice returns in the critique.

For each feature $f$ with class set $C_f$, every metric is computed for every class $c \in C_f$ and every layer $\ell$, giving one curve per class. The geometry is only as good as the three rulers, so let me take each in turn.

## Ruler one: isotropy, or how evenly the cloud fills its directions

**The problem.** Contextual embeddings are famously anisotropic: random token pairs have high cosine similarity because vectors crowd into a narrow cone. One number for "how round is this cloud" lets you compare classes and layers.

**The analogy.** Picture a swarm of bees. An isotropic swarm is a ball: it extends just as far up as sideways. An anisotropic swarm is a stream heading out of the hive: long in one direction, thin in every other.

**The mechanism.** Center the cloud, compute its covariance, and look at the eigenvalues $\lambda_1 \ge \dots \ge \lambda_D$. Each eigenvalue is the variance along one principal direction. A round cloud has a flat eigenvalue spectrum; a needle has one big eigenvalue and many tiny ones.

![Isotropic versus anisotropic clouds and their eigenvalue spectra](/imgs/blogs/linguistic-profiling-of-transformer-embedding-geometry-1.webp)

**The math.** IsoScore (Rudman et al., 2022), the paper's isotropy metric, rescales the eigenvalue vector to the length of the all-ones vector and asks how far it is from flat:

$$
\hat{\lambda} = \sqrt{D}\,\frac{\lambda}{\lVert \lambda \rVert_2}, \qquad
\delta(X) = \frac{\lVert \hat{\lambda} - \mathbf{1} \rVert_2}{\sqrt{2\,(D - \sqrt{D})}}
$$

Here $X \in \mathbb{R}^{N \times D}$ is the matrix of $N$ token vectors, $\lambda \in \mathbb{R}^D$ is its covariance spectrum, and $\mathbf{1}$ is the all-ones vector. The "isotropy defect" $\delta$ is 0 for a perfectly flat spectrum and 1 for a rank-one spectrum. IsoScore then applies a fixed monotone map $\iota = g(\delta) \in [0, 1]$ so that 1 means perfectly isotropic. Because it depends only on the centered covariance spectrum, it does not change under translation, global rescaling or rotation.

**Worked example.** In two dimensions, a ball with eigenvalues $(1, 1)$ scores exactly 1. A stretched ellipse with eigenvalues $(9, 1)$ scores about 0.22 (author-computed with Rudman et al.'s map). That is the gap between the two panels above.

**When it fails.** As a global summary, IsoScore can be swamped by a small distant subcluster. With fewer tokens than dimensions the covariance is rank-deficient and the cloud looks spuriously anisotropic; the paper finds IsoScore stable only after about 2,000 points.

## Ruler two: linear intrinsic dimension, or how many axes you need

**The problem.** Isotropy tells you whether variance is evenly spread. It does not tell you how many directions carry meaningful variance. A cloud can be lopsided and still use hundreds of directions.

**The analogy.** How many numbers do you need to say where a point is, up to a 1% error? That count is the dimension.

**The mechanism.** Sort the eigenvalues and keep adding principal components until they explain a target fraction of total variance. The paper uses PCA99, the 99% threshold:

$$
d_{\text{PCA}_\alpha}(X) = \min \left\{ m \;:\; \frac{\sum_{i=1}^{m} \lambda_i}{\sum_{j=1}^{D} \lambda_j} \ge \alpha \right\}, \qquad \alpha = 0.99
$$

Here $m$ counts kept components and the ratio is the cumulative explained variance. For BERT this number sits around 600 to 700 out of 768 across layers: almost every direction carries at least a sliver of variance.

**A derivation the paper does not make.** The appendix lists participation ratio as one of the "linear ID" alternatives:

$$
\mathrm{PR}(X) = \frac{\left(\sum_i \lambda_i\right)^2}{\sum_i \lambda_i^2}
$$

PR is $D$ for a flat spectrum and 1 for a rank-one spectrum. Now expand IsoScore. Since $\lVert \hat{\lambda} \rVert^2 = D$, we get $\lVert \hat{\lambda} - \mathbf{1} \rVert^2 = 2D - 2\sqrt{D}\,s$ with $s = \sum_i \lambda_i / \lVert \lambda \rVert_2 = \sqrt{\mathrm{PR}}$. Rudman et al.'s rescaling computes $\big(D - \delta^2 (D - \sqrt{D})\big)^2 / D$ as the effective number of dimensions used, and substituting shows that this quantity is exactly PR. The final score is therefore:

$$
\iota(X) = \frac{\mathrm{PR}(X) - 1}{D - 1}
$$

This is my derivation, not the paper's, and I checked it numerically on the toy spectra below. It explains a number in the paper's own appendix: in Figure 13, IsoScore and participation ratio correlate at $\rho = 1.00$. They are the same statistic with an affine rescale. A BERT IsoScore of 0.25 at $D = 768$ means a participation ratio of about 193 (author-computed).

![Worked example: IsoScore, participation ratio and PCA99 on four toy spectra](/imgs/blogs/linguistic-profiling-of-transformer-embedding-geometry-3.webp)

**Worked example.** The grid above uses four toy spectra in $D = 4$ (author-computed). A flat spectrum $(1,1,1,1)$ gives IsoScore 1.00, PR 4.00, PCA99 4. A rank-one spectrum gives 0.00, 1.00 and 1. The instructive one is $(5, 0.1, 0.1, 0.1)$: IsoScore 0.04 and PR 1.12 say "nearly one-dimensional", while PCA99 says 4, because the tail holds 5.7% of the variance and the 99% threshold insists on keeping it. That is the BERT situation in miniature: modest IsoScore, very high PCA99.

**When it fails.** PCA99 is hostage to the tail. Noise that spreads a little variance everywhere inflates it. And it is hard-capped by sample size: a class with $N$ tokens has at most $N - 1$ nonzero eigenvalues, so PCA99 cannot exceed $N - 1$. The paper finds PCA99 stable only after about 2,500 points.

## Ruler three: nonlinear intrinsic dimension, or how many directions you can walk locally

**The problem.** Both rulers above assume a flat subspace. On a curved surface PCA overcounts: a ribbon rolled into a spiral needs two PCA axes, yet an ant on it can only walk forward or back.

**The analogy.** A road winding through a valley is one-dimensional to a driver, even though a map needs two coordinates to draw it.

**The mechanism.** Neighbour-based estimators look at how distances to nearest neighbours grow. In a $d$-dimensional neighbourhood, the number of points within radius $r$ scales like $r^d$, so the ratio of the second-nearest to the nearest distance carries information about $d$. TwoNN (Facco et al., 2017) uses exactly that ratio:

$$
\mu_i = \frac{r_{i,2}}{r_{i,1}}, \qquad F(\mu) = 1 - \mu^{-d}
$$

Here $r_{i,1}$ and $r_{i,2}$ are the distances from point $i$ to its first and second neighbours, and under mild assumptions $\mu$ follows a Pareto law with exponent $d$, the intrinsic dimension. Fitting $-\log(1 - \hat{F}(\mu_i))$ against $\log \mu_i$ gives a line through the origin whose slope estimates $d$. GRIDE (Denti et al., 2022), the paper's choice, generalizes this to ratios of more distant neighbours $r_{i,n_2} / r_{i,n_1}$, giving an ID curve over scale. The authors compute distances up to the 64th neighbour and keep the largest-scale value.

![Linear versus nonlinear intrinsic dimension on a curved one-dimensional manifold](/imgs/blogs/linguistic-profiling-of-transformer-embedding-geometry-4.webp)

**Worked example.** Scatter points at random along a curve. The Pareto law with $d = 1$ predicts $F(2) = 1 - 2^{-1} = 0.5$: half the points have a second neighbour less than twice as far as the first. Scatter the same number of points over a 2-D sheet and the prediction becomes $F(2) = 1 - 2^{-2} = 0.75$, because a second neighbour is easier to find close by when you can look in two directions. The fitted exponent reads off the dimension, while PCA on the curve still keeps two components. In the paper's synthetic check, both kinds of estimator recover a 4-dimensional subspace embedded in 64 dimensions (GRIDE 4.03, PCA99 4.00), and on a Swiss roll in 3 dimensions GRIDE reads 1.81 against a true 2.

**When it fails.** Neighbour estimators underestimate moderately large IDs (around 10 and up) and depend on scale and density: on an isotropic 16-D Gaussian GRIDE reads 12.22, and it needs about 4,000 points to stabilize. Treat the GRIDE values of 10 to 30 for BERT and GPT-2 as relative, as the authors do.

### What the sanity check shows, and where its prose drifts

Table 8 runs every metric on four synthetic sets: isotropic and anisotropic 16-D Gaussians, a 4-D subspace in 64-D, and a Swiss roll. Linear ID recovers 16, 4 and 2 on the clean cases, and isotropy separates round from stretched. But three statements in the text do not match the table.

| Claim in the text | What Table 8 shows |
| --- | --- |
| LR-4 IsoScore "≈ 0.06" | 0.04 |
| Linear ID underestimates AG-16, "typically 8-10" | PCA99 is 14; eRank 8.57, PR 6.54, stable rank 3.81 |
| vMF concentration rises "from IG-16 to SR-2 (most aligned)" | LR-4 is highest at 1.16; SR-2 is 0.67 |

None breaks the method, but read the tables, not the summaries.

## Result one: GPT-2's global geometry is hijacked by sentence starts

Before splitting by class, the authors measure the whole corpus per layer. Figure 2 is the most striking plot in the paper.

![Figure 2 from Domenichelli et al. (2026): isotropy, linear ID and nonlinear ID across layers for BERT and GPT-2, plus outlier dimensions](/imgs/blogs/linguistic-profiling-of-transformer-embedding-geometry-fig2.webp)

BERT's curves are smooth. IsoScore climbs from about 0.13 to about 0.29 by the middle layers and falls back toward the top. PCA99 sits between roughly 650 and 700 throughout. GPT-2 looks broken by comparison: IsoScore hugs zero at every layer, and PCA99 crashes from about 600 at the input to almost one between layers 3 and 7 before recovering to a couple of hundred near the top. Yet GRIDE tells a much milder story: both models rise from about 10 to the high teens or twenties through the middle, and BERT leads only slightly. Under the neighbourhood view the two architectures look similar.

Panel (d) gives the clue. Counting dimensions whose mean activation exceeds $\mu + 3\sigma$ (Kovaleva et al., 2021), GPT-2 has more and larger outliers than BERT, persisting across layers. Figure 3 shows the result in 3-D PCA.

![Figure 3 from Domenichelli et al. (2026): 3D PCA of layer 1 (top) and layer 12 (bottom) token representations for BERT (blue) and GPT-2 (orange)](/imgs/blogs/linguistic-profiling-of-transformer-embedding-geometry-fig3.webp)

GPT-2 has a compact cluster drifting away from the main cloud from layer 1. The authors trace it to sentence-initial (index 1) tokens: with no left context, a causal model may keep a dedicated offset direction for start-of-sequence state. It rejoins the main cloud by the final layer, plausibly because every position feeds the same next-token head.

Why does one cluster collapse PCA99 so completely? A back-of-envelope calculation helps, and it is mine, not the paper's.

![Toy model: one distant cluster pushes about 99% of variance onto a single principal component](/imgs/blogs/linguistic-profiling-of-transformer-embedding-geometry-2.webp)

Suppose a fraction $p$ of tokens sits at distance $r$ from the rest along one direction, and the bulk has unit variance in each of the 768 dimensions. Mixing two groups adds variance $p(1-p)\,r^2$ along the offset direction. For that one direction to hold 99% of the total, it needs $p(1-p)\,r^2 \ge 99 \times 768 \approx 76{,}000$. Every sentence contributes one index-1 word, about 6.5% of all words (16,622 of 254,820), and the paper says only some of them form the cluster. Take $p = 0.04$: then $p(1-p) \approx 0.038$ and $r$ needs to be about 1,400. GPT-2's outlier activations are known to reach that scale, and the PCA axes in Figure 3 already span hundreds of units. A few hundred far-away vectors are enough.

So the authors **exclude GPT-2 index-1 tokens from all feature-conditioned analyses** except the position study. That is sensible, and it changes the scale: in the class-level plots GPT-2 isotropy reaches about 0.15 instead of hugging zero.

## Result two: which words get room

With the outlier handled, the paper walks through each feature. The pattern repeats so consistently that a table says it better than five paragraphs.

| Feature | Bigger, rounder clouds | Smaller, flatter clouds | Holds for |
| --- | --- | --- | --- |
| Index | Later positions (5 to 10) | Early positions, especially 1 | All metrics, both models |
| Word length | Longer words (7 to 10 chars) | Short words (1 to 3 chars) | Linear and nonlinear ID, both models |
| POS | Open class: NOUN, VERB, ADJ, ADV, PROPN | Closed class: DET, ADP, AUX, PRON | Strongest under linear ID |
| Head distance | Words after their head ($d \lt 0$) | Words before their head ($d > 0$) | Clear in BERT, weak in GPT-2 |
| Verbal arity | Mid arity (2 to 4 dependents) | Low and high arity | Isotropy and linear ID only |

The authors' common thread is **lexical diversity and syntactic freedom**, and the appendix corpus tables back it up. At index 1 the top class is pronouns (33% PRON, with `nsubj` the top relation); length-1 words are 72% punctuation; determiners are the top class among length-3 words. Few types and constrained roles leave little to vary over; nouns and verbs come in thousands of types and many roles.

Figure 8 collapses POS into open and closed classes and averages across layers. In BERT, open-class words average IsoScore 0.19 against 0.0633 for closed-class, PCA99 635 against 501, and GRIDE 19.5 against 12.

![Figure 8 from Domenichelli et al. (2026): mean isotropy, linear ID and nonlinear ID of open- versus closed-class POS groups, BERT (top) and GPT-2 (bottom)](/imgs/blogs/linguistic-profiling-of-transformer-embedding-geometry-fig8.webp)

GPT-2 shows the same direction with a far bigger linear gap: PCA99 of 181 against 31. One oddity: GPT-2's isotropy bars read 0.00371 and 0.000528, which is the near-zero scale of the all-token curve in Figure 2, not the roughly 0.05 to 0.15 range of the index-1-excluded POS curves in Figure 7. The caption does not say whether index-1 tokens were removed here. I suspect they were not, but the paper does not settle it.

### Head distance, and the noun-only control

Head distance is the most interesting feature because it is not lexical. In BERT, words that **follow** their head ($d \lt 0$) have the highest isotropy and both IDs, while words that **precede** their head ($d > 0$) sit lower. The corpus statistics explain the obvious confound: large negative distances are mostly nominal dependents (`obj`, `obl`, `nmod`), while positive distances are mostly `case`, `det` and `punct`. So the effect could just be POS in disguise.

So the authors repeat it on nouns only (31,997 tokens). For isotropy and linear ID the ordering largely persists, which they read as genuine syntactic sensitivity. Nonlinear ID flips: nouns **before** their head have higher GRIDE, attributed to preverbal nouns appearing in more varied discourse contexts.

That flip is the cleanest evidence in the paper for its "multi-metric" thesis. Two rulers rank the same classes in opposite orders, so neither can be dropped.

### Verbal arity

For verbs grouped by number of dependents (21,495 tokens), isotropy and linear ID peak at 2 to 4 dependents, while GRIDE curves overlap across classes. The authors read this as productive predicates needing more linear degrees of freedom on a stable nonlinear manifold. Over all POS heads (appendix, capped at 4) the ordering is monotone: leaves, mostly punctuation, form the bottom band.

## Do the rulers agree?

Appendix C.7 computes 17 metrics on 200 subsamples of 5,000 BERT layer-12 tokens and correlates them. The heatmap is worth a look.

![Figure 13 from Domenichelli et al. (2026): Spearman correlations between 17 isotropy, linear ID and nonlinear ID metrics on BERT layer 12](/imgs/blogs/linguistic-profiling-of-transformer-embedding-geometry-fig13.webp)

Two blocks emerge. The global spectral metrics move together: IsoScore against participation ratio is 1.00, against stable rank 0.97, against PCA99 0.79. CorrInt and FisherS, nominally nonlinear, also join this global block (0.83 and 0.95 with IsoScore). The kNN estimators form a looser second cluster, and GRIDE barely correlates with IsoScore (0.06) or PCA99 (0.24). TwoNN correlates with almost nothing.

One caution: these correlations measure how metrics co-vary across random subsamples of one fixed layer, which is mostly estimator noise. A low correlation says "these estimators wobble differently", not "they see different linguistic structure". The noun head-distance flip is stronger evidence for complementarity.

## Critique

**What is strong.** The pipeline is simple and public, and pairing a spectral metric with a neighbour metric is well motivated. The synthetic sanity check is good practice most geometry papers skip. The noun-only control is the right move for separating syntax from POS, and the GPT-2 sentence-start cluster is handled openly. The limitations section is honest about causation and estimator sensitivity.

**What is weak.**

- **Two of the three rulers are one ruler.** IsoScore is an affine function of the participation ratio, which the paper treats as a separate "linear ID" estimator. The real metric families are "global spectral" and "local neighbourhood", and PCA99 differs from IsoScore mainly in how much weight it puts on the spectral tail.
- **Class size is a confound for the spectral metrics.** The paper keeps natural class sizes and uses a bootstrap, but a bootstrap measures variance, not bias. PCA99 cannot exceed $N - 1$ and needs about 2,500 points to stabilize, and IsoScore looks spuriously anisotropic when $N$ is small. Now look at the counts. Verbal arity classes have $n_0 = 822$, $n_1 = 2{,}011$, $n_2 = 5{,}006$, $n_3 = 5{,}978$, $n_4 = 4{,}281$, $n_5 = 2{,}201$, $n_6 = 1{,}196$. The classes with peak linear ID are exactly the three largest. In the noun head-distance control, the six "noun before head" bins hold 9,699 tokens in total, against 22,298 for the six "noun after head" bins, and the two smallest bins of all sit on the "before" side ($n_4 = 585$, $n_5 = 378$). The direction of the reported effects matches what sample size alone would predict. That does not prove the effects are artefacts, but the paper cannot rule it out.
- **Frequency and diversity are named, never controlled.** Many explanations end in "this mirrors frequency effects". Regressing class geometry on type count, token count and type-token ratio would show what linguistic structure is left over.
- **Small inconsistencies.** Beyond the Table 8 mismatches, Figure 2's caption defines outliers with an absolute value, $(\lvert v_i \rvert - (\mu + 3\sigma))_+$, while the text uses the signed rule $v_i \ge \mu + 3\sigma$. The abstract says predicates "with several dependents" get bigger manifolds, but the main verb analysis finds a mid-arity peak, not a monotone rise.
- **Two older, smaller models.** BERT-base and GPT-2 match in depth and width, but modern decoders with massive activations and attention sinks could differ. The sentence-start cluster sounds like an attention-sink story (my speculation), and that link goes unexplored.

**What is load-bearing and might not transfer.** The GPT-2 findings depend on the index-1 exclusion, every class comparison pits estimates from very different sample sizes, and "head before vs after" carries an English-specific mix of relations.

**What would change my mind.** If every class were subsampled to the same size (say 800 tokens, below the smallest arity class) and the orderings for arity and noun head distance survived under PCA99 and IsoScore, I would accept them as linguistic rather than statistical. Conversely, if equal-size subsampling flattened the arity peak, I would read that result as a frequency artefact. I would also want the open/closed POS gap reproduced on a modern decoder such as a 7B Llama, with attention-sink tokens handled the way index 1 is here.

## How this fits with other geometry work

For *why* concept hierarchies produce spectral structure, see the [hierarchical concept geometry](/blog/paper-reading/ai-interpretability/hierarchical-concept-geometry-in-language-representations-emerges-from-word-co-o) analysis. [Concepts Whisper](/blog/paper-reading/ai-interpretability/concepts-whisper-spectral-anti-concentration-and-the-dual-geometry-of-transforme) argues that meaning can hide in low-variance directions, a useful counterweight to reading low IsoScore as "low information". The [rank and null space primer](/blog/machine-learning/mathematics/rank-null-space-and-low-rank-structure) covers the linear algebra behind PCA99 and participation ratio.

The practical takeaway: before you compare two activation clouds with one geometric number, **equalize sample sizes, check for a distant outlier cluster, and use one spectral and one neighbourhood metric**.

## References

- Domenichelli, L., Brunato, D., and Dell'Orletta, F. (2026). *Linguistic Profiling of Transformer Embedding Geometry.* Proceedings of the 30th Conference on Computational Natural Language Learning (CoNLL), pages 145–164. [https://aclanthology.org/2026.conll-main.10/](https://aclanthology.org/2026.conll-main.10/) (PDF: [https://aclanthology.org/2026.conll-main.10.pdf](https://aclanthology.org/2026.conll-main.10.pdf)). Code is linked from the paper.
- Rudman, W., Gillman, N., Rayne, T., and Eickhoff, C. (2022). *IsoScore: Measuring the Uniformity of Embedding Space Utilization.* Findings of ACL 2022.
- Denti, F., Doimo, D., Laio, A., and Mira, A. (2022). *The generalized ratios intrinsic dimension estimator.* Scientific Reports 12.
- Facco, E., d'Errico, M., Rodriguez, A., and Laio, A. (2017). *Estimating the intrinsic dimension of datasets by a minimal neighborhood information.* Scientific Reports 7.
