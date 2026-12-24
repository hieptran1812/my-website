---
title: "Global Divergence, Local Convergence: Mamba and Transformers Shape Space Differently but Agree Up Close"
date: "2026-12-25"
publishDate: "2026-12-25"
description: "Why a transformer's residual stream collapses onto one dominant direction while Mamba's stays round, why that difference barely changes how much information either one holds, and how whitened CKA and mutual nearest neighbors show the two architectures building the same local concept manifolds."
tags: ["paper-reading", "representation-geometry", "state-space-models", "mamba", "anisotropy", "cka", "mutual-knn", "probing", "interpretability", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Global Divergence, Local Convergence: Representation Geometry in SSMs and Transformers"
  authors: "Amit Ben-Artzy, Roy Schwartz"
  venue: "EMNLP 2026 (main)"
  url: "https://aclanthology.org/2026.emnlp-main.2064/"
---

> [!tldr]
> - **Claim.** Transformers and Mamba-style state-space models (SSMs) lay out their residual streams very differently. Transformers are anisotropic: one principal direction soaks up most of the variance. SSMs are isotropic: variance is spread over many directions. Yet, measured locally, the two architectures build closely matched concept manifolds and token neighborhoods.
> - **Why it matters.** Many interpretability tools quietly assume something about the global shape of activation space (that the top principal components are meaningful, that cosine similarity is calibrated, that linear CKA compares like with like). This paper shows the global shape is an architectural accident, while the local structure is what the two model families share.
> - **The surprise.** The transformer's huge first principal component does not carry more factual knowledge. Removing or keeping the top-k components hurts probes for both architectures at about the same rate, and rank-constrained autoencoders and probes degrade almost identically.
> - **Where it is thin.** Everything is correlational (probes, CKA, nearest neighbors), the training-dynamics story rests on Pythia checkpoints only, the hybrid result rests on one model (Jamba2), and one sentence in the hybrid analysis contradicts the paper's own figure caption.

## The question: does the architecture change the map?

A transformer mixes tokens with attention: every position can look at every earlier position directly. Mamba, the best-known selective SSM, compresses everything it has read into a fixed-size recurrent state and updates it token by token. These are very different computational priors. Still, at the 1B to 7B scale, both produce language models of similar quality.

That invites a geometric question: feed both models the same text, and do the vectors in their residual streams form the same kind of space?

The paper by Ben-Artzy and Schwartz answers with a deliberately multi-scale study. They look at the whole cloud of activations (global geometry), at how much information the cloud can hold under compression (capacity), at the subspaces that carry specific facts (concept geometry), and finally at the shape of small neighborhoods around individual tokens (local alignment). Their headline is in the title: the global picture diverges, the local picture converges.

The comparison is kept clean: both architectures are treated as residual updates $x_{l+1} = x_l + F(x_l)$ and only the residual stream is analyzed (Mamba's internal sequence state is out of scope); pairs share a tokenizer (Pythia with Mamba, Falcon with FalconMamba) so the same token can be matched one to one; and scales are matched, with the hybrid Jamba2-3B added and Llama 3 and Qwen 2.5 in the appendix.

![Figure 1 from Ben-Artzy and Schwartz (2026): three-component PCA of Mamba-1.4B (top) and Pythia-1.4B (bottom) at 50% depth on LAMA TREx facts, colored by relation](/imgs/blogs/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor-fig1.webp)

Figure 1 is the whole paper in a single image. Look at the axis ranges. Mamba's three principal components all span roughly the same small range, so the cloud is a ball. Pythia's first component runs from 0 to well past 1,000 while the second and third stay in the tens, so the cloud is a long needle. The colors (relations such as capital, employer, genre) are visible in both, but the overall container looks nothing alike.

## Technique 1: measuring the shape of a cloud

### The intuition

Think of a choir of $d$ singers. If one singer is far louder than everyone else, the recording effectively contains one voice, even though $d$ people are on stage. If everyone sings at the same volume, you hear all of them. The singers are the directions of the representation space, and volume is variance along each direction.

![A transformer cloud stretched along one principal direction next to a round SSM cloud with near-equal principal directions](/imgs/blogs/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor-1.webp)

The sketch above is the mental picture to keep. In the transformer panel the PC1 arrow is long and PC2 is short: one direction carries most of the variance. In the SSM panel the two arrows are close in length: variance is spread across directions.

### The mechanism

Collect $N$ hidden states from one layer into a matrix, take its singular values, and ask three questions of that spectrum:

1. **RankMe** turns the spectrum into a probability distribution and measures its entropy. A flat spectrum has high entropy, which means many directions are in use.
2. **IsoScore** measures how far the covariance matrix is from a scaled identity. A score of 1 means every direction is used equally.
3. **PC1 explained variance** is the share of total variance on the single largest direction. A high value means collapse toward one axis.

### The math

Let $X \in \mathbb{R}^{N \times d}$ hold $N$ token representations of width $d$ from layer $\ell$ (rows are tokens, columns are hidden dimensions). Let $\sigma_1 \ge \sigma_2 \ge \dots$ be its singular values. RankMe normalizes them and exponentiates the Shannon entropy:

$$
p_i = \frac{\sigma_i}{\sum_j \sigma_j}, \qquad \text{RankMe}(X) = \exp\Big(-\sum_i p_i \log p_i\Big)
$$

Here $p_i$ is the fraction of the total singular-value mass on direction $i$. The exponential converts entropy back into a count: a spectrum that is perfectly flat across $k$ directions gives RankMe $= k$. The paper's prose describes RankMe as "the Shannon entropy" of this distribution, but the values in Figure 2 run into the thousands, which only makes sense for the exponentiated version defined by Garrido et al. I use the exponentiated form throughout.

PC1 explained variance is the first eigenvalue of the covariance over the sum of all eigenvalues:

$$
\text{PC1}(X) = \frac{\lambda_1}{\sum_{i=1}^{d} \lambda_i}, \qquad \lambda_i = \frac{\sigma_i^2}{N-1}
$$

where $\lambda_i$ is the variance along the $i$-th principal direction (after mean-centering $X$). IsoScore (Rudman et al., 2022) is a normalized distance between the covariance's diagonal in the principal basis and the identity; the paper uses it as is, and the only property we need is that 1 means fully isotropic and values near 0 mean nearly all variance sits in a few directions.

### A worked example

![Toy spectra: a spiky four-value spectrum with RankMe 2.56 next to a flat one with RankMe 3.98](/imgs/blogs/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor-2.webp)

Take two toy four-dimensional spectra (these numbers are mine, chosen to illustrate; they are not from the paper). The anisotropic one has normalized singular values $p = (0.70, 0.10, 0.10, 0.10)$. Its entropy is ${0.70 \cdot 0.357 + 3 \cdot 0.10 \cdot 2.303 = 0.940}$ nats, so RankMe $= e^{0.940} \approx 2.56$. The isotropic one has $p = (0.28, 0.26, 0.24, 0.22)$, entropy about ${1.382}$ nats, RankMe $\approx 3.98$. Both clouds live in four dimensions, but the first one effectively uses about two and a half.

### What the paper measured

![Figure 2 from Ben-Artzy and Schwartz (2026): RankMe, IsoScore and PC1 explained variance by depth for Pythia, Mamba, Falcon, FalconMamba and the Jamba2 hybrid](/imgs/blogs/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor-fig2.webp)

Computed over about 500K FineWeb-Edu tokens per layer, the contrast is stark. Mamba and FalconMamba keep a higher RankMe than the same-size transformer across all but the final layers. IsoScore is consistently lower for the transformers, and PC1 explained variance is consistently higher for them, regardless of model size. In the authors' words, the transformer representations collapse into a cone-like geometry dominated by a few principal directions. The appendix repeats this on Llama 3.2-3B, Llama 3.1-8B and Qwen 2.5-3B: scale moves RankMe, but IsoScore and PC1 share look largely scale-invariant, and the transformer versus SSM gap persists.

The stability check is reassuring. Across 5 random FineWeb-Edu subsets, the mean coefficient of variation is 0.13% for Pythia's RankMe and 0.11% for Mamba's, and no layer exceeds 1% on any metric. The metrics are not noisy; the difference is real.

### The hybrid clue

Jamba2 is the most interesting curve in Figure 2. It alternates attention and Mamba blocks, and its PC1 curve is a sawtooth: each attention block pushes PC1 share up, and the following Mamba blocks bleed it back down. That is a controlled experiment inside a single network, and it points at attention as the mechanism that creates the dominant direction, consistent with earlier work arguing that anisotropy is inherent to self-attention.

One honest caveat. The prose in Section 3 says attention layers cause "a drop in RankMe alongside an increase in both IsoScore and PC1 explained variance". An increase in IsoScore means *more* isotropy, which contradicts the rest of the sentence and the caption (attention increases PC1 dominance). I read it as a typo for a decrease in IsoScore, and the figure supports that reading.

## Technique 2: is the needle a bigger or smaller container?

### The problem

Different shape does not imply different capacity. A long thin cloud might be wasteful (most dimensions idle) or it might be a clever encoding with the real content tucked into small directions. To tell those apart, you need a test of how much information survives when you force the representation through a bottleneck.

### The mechanism

For each layer, a two-layer autoencoder with a bottleneck of width $r$ is trained (about 4M FineWeb-Edu tokens, L2 reconstruction loss). At evaluation time, one token's activation at one layer is swapped for its reconstruction, the model runs forward, and the KL divergence between the original and patched next-token distributions is recorded.

$$
\text{KL}_\ell(r) = \mathbb{E}_{x}\Big[ D_{\text{KL}}\big( p(\cdot \mid x_\ell) \,\Vert\, p(\cdot \mid \text{AE}_r(x_\ell)) \big) \Big]
$$

Here $p(\cdot \mid x_\ell)$ is the model's output distribution when layer $\ell$ carries its native activation, and $\text{AE}_r(x_\ell)$ is the autoencoder's reconstruction through a rank-$r$ bottleneck. A small KL means the bottleneck kept almost everything the rest of the network needs.

The second probe asks the same question about specific facts. Using LAMA TREx (Wikidata triples such as *Paris, capital of, France* aligned to Wikipedia sentences), they read the hidden state at the object token and train a linear classifier for the object, factored through a bottleneck:

$$
W = AB, \qquad A \in \mathbb{R}^{d \times r}, \; B \in \mathbb{R}^{r \times m}
$$

where $d$ is the residual width, $m$ is the number of object classes for the relation, and $r$ is the rank constraint. $A$ projects down to an $r$-dimensional subspace and $B$ classifies from there, so probe accuracy at rank $r$ measures how much of the fact lives in some $r$-dimensional linear subspace.

![Figure 3 from Ben-Artzy and Schwartz (2026): (a) autoencoder KL by depth, (b) rank-constrained probe accuracy, (c) accuracy after removing top-k PCs, (d) accuracy keeping only the top-k PCs](/imgs/blogs/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor-fig3.webp)

### What the paper measured

Panel (a) of Figure 3: the KL curves for Pythia and Mamba under the same bottleneck sit almost on top of each other, except for the last Mamba layer, which is far more sensitive. The appendix quantifies the agreement as correlations between the per-layer KL curves of Mamba-1.4B and Pythia-1.4B (final SSM layer excluded):

| AE bottleneck $r$ | Pearson | Lin's CCC |
| --- | --- | --- |
| 64 | 0.857 ± 0.027 | 0.638 ± 0.041 |
| 128 | 0.849 ± 0.028 | 0.658 ± 0.045 |
| 256 | 0.901 ± 0.015 | 0.744 ± 0.037 |
| 512 | 0.911 ± 0.012 | 0.830 ± 0.020 |

Agreement strengthens as the bottleneck relaxes. Panel (b): at rank 1, 2, 5 and 25 the probe accuracies for the two architectures track each other across depth. Facts sit in subspaces of similar size in both models.

### When it fails

A probe can find information the model never uses, and an autoencoder trained on the L2 loss weights directions by their variance, which is exactly the property that differs between the architectures. The KL readout partly fixes that (it measures functional damage, not reconstruction error), but the probing half remains correlational. The authors say so in their limitations.

## Technique 3: does the dominant direction carry the knowledge?

### The problem

If the transformer pours most of its variance into PC1, the natural hypothesis is that PC1 matters most. Many interpretability workflows implicitly bet on this: project onto the top components, plot, interpret.

### The mechanism and the test

For each LAMA TREx relation, compute the principal components of the representations, then train probes either after **removing** the top-k components (k = 1, 5, 50) or after **keeping only** the top-k (k = 1, 5, 25). If PC1 were the knowledge axis, deleting it should hurt the transformer much more than the SSM, and keeping only it should help the transformer much more.

In symbols, with $U_k \in \mathbb{R}^{d \times k}$ the top-k principal directions, the two ablations are the projections $x \mapsto (I - U_k U_k^\top)x$ (remove) and $x \mapsto U_k U_k^\top x$ (retain).

### What the paper measured

Panels (c) and (d) of Figure 3 say no on both counts. Removing the top components degrades probes at broadly similar rates for both families, and retaining only the top-k degrades them at similar rates too, across scales. The dominant transformer direction looks like a structural property of the space (a common offset or scale axis), not a privileged store of facts.

This lines up with a growing literature arguing that concept directions live in the low-variance tail of the spectrum rather than the head; see the analysis of [spectral anti-concentration of concept directions](/blog/paper-reading/ai-interpretability/concepts-whisper-spectral-anti-concentration-and-the-dual-geometry-of-transforme) for the version of this argument made from the other side.

### When it fails

PCA here is computed per relation, so "top-k" means the top components of that relation's own cloud, not the global PC1 from Figure 2. The two are related but not identical, and the paper does not report how well the per-relation top component aligns with the global one. That would have made the "PC1 is structural" conclusion airtight.

## Technique 4: comparing spaces with different shapes (ZCA-whitened CKA)

### The problem

To ask whether two models encode a concept *the same way*, the standard tool is centered kernel alignment (CKA). Linear CKA compares the inner-product structure of two sets of representations of the same inputs. But it is dominated by the leading eigenvalues of each covariance. Compare a needle-shaped transformer cloud with a ball-shaped SSM cloud and linear CKA mostly measures the needle, not the concept structure.

![Global ZCA whitening turns a stretched cloud round while a highlighted relation cluster keeps its own elongated shape](/imgs/blogs/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor-3.webp)

The crucial design choice is *what* to un-stretch with. The covariance $\Sigma$ is estimated once per model and layer on 10K general FineWeb-Edu tokens, not per relation. Whitening globally turns the overall cloud round, while the small cluster for one relation (say, capitals) keeps its own internal shape. Whitening per relation would make every local manifold round by construction and erase the very structure being compared. The figure shows exactly this: the big ellipse becomes a circle, the highlighted cluster stays elongated.

### The math

For mean-centered relation representations $X$ (from model 1) and $Y$ (from model 2), each row being the same LAMA sentence:

$$
\tilde{X} = X \Sigma_X^{-1/2}, \qquad \tilde{Y} = Y \Sigma_Y^{-1/2}
$$

where $\Sigma_X$ and $\Sigma_Y$ are the global covariances of each model at that layer. Then linear CKA is computed on the whitened matrices:

$$
\text{CKA}(\tilde{X}, \tilde{Y}) = \frac{\lVert \tilde{X}^\top \tilde{Y} \rVert_F^2}{\lVert \tilde{X}^\top \tilde{X} \rVert_F \, \lVert \tilde{Y}^\top \tilde{Y} \rVert_F}
$$

$\lVert \cdot \rVert_F$ is the Frobenius norm. The numerator measures how strongly the two feature sets co-vary across the same inputs; the denominator normalizes away each set's own scale, so CKA lies in $[0, 1]$ and is invariant to rotations and isotropic scaling of either space.

### What the paper measured

![Figure 4 from Ben-Artzy and Schwartz (2026): layer-by-layer ZCA-CKA heatmaps on FineWeb-Edu (top) and averaged over LAMA TREx relations (bottom)](/imgs/blogs/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor-fig4.webp)

Each heatmap compares every layer of one model with every layer of another; "Mean Max" averages, over layers, the best-matching layer's CKA.

| Pair | ZCA-CKA, FineWeb-Edu | ZCA-CKA, LAMA TREx (avg.) |
| --- | --- | --- |
| Falcon-7B vs FalconMamba-7B | 0.57 | 0.86 |
| Pythia-1.4B vs Mamba-1.4B | 0.44 | 0.87 |
| Pythia-2.8B vs Mamba-2.8B | 0.48 | 0.87 |
| Pythia-1.4B at 1K steps vs final | 0.35 | 0.80 |
| Pythia-1.4B at 5K steps vs final | 0.43 | 0.91 |
| Pythia-1.4B at about 50% vs final | 0.81 | 0.98 |

Across architectures, the general-corpus similarity is middling (0.44 to 0.57), while the relation-restricted similarity is high (0.86 to 0.87). Same models, same layers, very different answer depending on scope.

The obvious worry is that whitening manufactures the gap. The appendix answers it by sweeping the whitening strength, using $\Sigma^{-\alpha/2}$ for $\alpha$ from 0 to 1. Even with no whitening at all ($\alpha = 0$), LAMA representations are far more aligned than FineWeb ones (layer mean 0.78 vs 0.52). Sampling noise is small too: across seeds the coefficient of variation averages 0.15% on FineWeb and 0.56% on LAMA.

## Technique 5: neighborhoods at the finest grain (mutual kNN)

### The problem

CKA still aggregates over many inputs. The finest test of shared structure is: for one specific token, does each model consider the same other tokens to be its closest neighbors?

![Worked mutual-kNN example for the token Paris: four of five neighbors shared between Pythia and Mamba gives 0.8](/imgs/blogs/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor-4.webp)

### The math

For token representations $x_i$ (model 1) and $y_i$ (model 2) of the same token in the same context, let $\mathcal{N}^X_k(x_i)$ be the indices of its $k$ nearest neighbors by cosine similarity in model 1's space, and similarly for model 2. The paper's Equation 3 is:

$$
\text{m-KNN}@k = \frac{1}{N} \sum_{i=1}^{N} \frac{\lvert \mathcal{N}^X_k(x_i) \cap \mathcal{N}^Y_k(y_i) \rvert}{k}
$$

Each term is the fraction of shared neighbors for token $i$, and the score averages over $N$ tokens. The shared tokenizer is what makes "the same token" well defined across models. They use $N = 10{,}000$ FineWeb-Edu tokens and $k = 10$.

In the illustrative example above (my example, not the paper's), Pythia's top-5 neighbors of "Paris" are London, Berlin, Rome, France, Madrid, and Mamba's are Berlin, London, Madrid, Lyon, Rome. Four are shared, so this token contributes ${4/5 = 0.8}$.

### What the paper measured

![Figure 5 from Ben-Artzy and Schwartz (2026): mutual-kNN between all layers of Pythia, Mamba, Pythia checkpoints and random initializations](/imgs/blogs/global-divergence-local-convergence-representation-geometry-in-ssms-and-transfor-fig5.webp)

Figure 5 stacks every layer of several models into one big similarity matrix. The bright diagonal bands between Pythia and Mamba blocks show high neighbor overlap at corresponding relative depths, and the overlap tracks as representations evolve through depth: early layers match early layers, late match late. Randomly initialized models stay dark, which rules out the possibility that tokenization alone produces the overlap. The appendix repeats this on Falcon-7B vs FalconMamba-7B with the same pattern, and five independent 2,000-sample batches give a mean standard error of only 0.0047.

This "similar depth, similar activations" pattern echoes earlier cross-architecture work, and it is a more local and architecture-crossing version of the [Platonic representation hypothesis](/blog/paper-reading/ai-interpretability/position-the-platonic-representation-hypothesis), which predicts that models converge toward a shared statistical model of the world.

### When it fails

m-KNN uses cosine similarity, and cosine similarity in a strongly anisotropic space is notoriously compressed: every pair of vectors shares the large PC1 component, so cosines bunch near 1. Ranking still works if the residual differences are informative, but the paper does not report m-KNN after removing PC1 or after whitening, which would have closed the loop with the CKA analysis.

## When does it all emerge?

The last piece uses Pythia's public training checkpoints (the only family with them, so the temporal story is Pythia-only). Local structure locks in almost immediately. By step 5,000 the ZCA-CKA against the final model is already 0.91 on LAMA relations, and the authors report that Pythia's representations already match Mamba's on CKA and m-KNN, with cross-architecture similarity as high as Pythia's similarity to its own final state. The authors call this about 4% of training; with Pythia's 143K-step schedule, 5,000 steps is about 3.5% (author-computed from the public schedule, not stated in the paper).

Global geometry matures much later. IsoScore and PC1 share move monotonically toward their final values and only settle around 25% of training. RankMe is non-monotonic: it first rises, then falls, as if the network first expands into many directions and then compresses into the final anisotropic shape.

One precision worth making: the checkpoint columns of Figure 4 compare Pythia with *its own final state*, not with Mamba. The cross-architecture claim for early checkpoints comes from the m-KNN matrix (Figure 5), which includes Pythia at steps 512, 1,000 and 5,000 alongside Mamba.

## What may not transfer

What is load-bearing in this setup and may not transfer: the shared tokenizer (needed for token-level matching), base models only (no instruction tuning), the 1.4B to 7B scale, and English web text plus Wikidata facts. Mamba-2 style SSMs and the newer hybrid families, such as [Nemotron-H's mix of Mamba and attention layers](/blog/machine-learning/frontier-models/nemotron-h-hybrid-mamba-transformer), are not tested, although the Jamba2 sawtooth predicts what their PC1 curves should look like.

## Critique

**What is strong.** The study is well controlled: matched scales, shared tokenizers, a hybrid that acts as a within-network ablation, and robustness checks that most geometry papers skip (seed variance, whitening-strength sweeps, a second architecture pair, random baselines). The ZCA design choice, whitening globally rather than per relation, is explicitly reasoned and shown not to create the gap.

**What is weak.**

- **Correlational throughout.** Probes, CKA and m-KNN all show decodability and similarity, not use. A causal version (steer Mamba with a direction transferred from Pythia through an alignment map, and measure behavior) would turn "aligned" into "functionally equivalent".
- **One hybrid, one temporal family.** The attention-causes-anisotropy story rests on Jamba2 alone, and the early-emergence story rests on Pythia alone. Both are plausible, but the evidence is narrow.
- **Small inconsistencies.** The IsoScore sentence in Section 3 contradicts the caption. RankMe is called an entropy when the reported values are exponentiated entropies. The methods text reads "$N =$ tokens" with the number missing (the appendix fills in about 500K). None of these change the conclusions, but they are worth knowing when reproducing.
- **The final SSM layer.** It is much more sensitive to compression than any transformer layer, and it is simply excluded from the correlation table. Why the last Mamba layer behaves so differently is the most interesting unexplained observation in the paper.
- **Missing ablation.** m-KNN without PC1, or on whitened representations, would show whether the neighborhood agreement is robust to the anisotropy that cosine similarity is known to be sensitive to.

**What would change my mind.** If a causal transfer test failed, meaning a probe direction or steering vector mapped from Pythia into Mamba through a CKA-justified linear map produced no behavioral effect while the same intervention worked within Pythia, I would read the local convergence as a shared *statistical footprint* of the data rather than a shared *mechanism*. Equally, if m-KNN collapsed toward the random baseline after whitening the transformer, the neighborhood result would be an artifact of cosine similarity in a needle-shaped space.

## References

- Ben-Artzy, A., and Schwartz, R. (2026). *Global Divergence, Local Convergence: Representation Geometry in SSMs and Transformers.* EMNLP 2026 (main), pages 47005 to 47018. [ACL Anthology](https://aclanthology.org/2026.emnlp-main.2064/), [PDF](https://aclanthology.org/2026.emnlp-main.2064.pdf). This analysis is based on the ACL Anthology camera-ready PDF.
- Code: [schwartz-lab-NLP/ssm-vs-transformer-geometry](https://github.com/schwartz-lab-NLP/ssm-vs-transformer-geometry).
- Garrido, Q., et al. (2022). RankMe: Assessing the downstream performance of pretrained self-supervised representations by their rank.
- Rudman, W., et al. (2022). IsoScore: Measuring the uniformity of embedding space utilization. Findings of ACL 2022.
- Kornblith, S., et al. (2019). Similarity of Neural Network Representations Revisited.
- Godey, N., et al. (2024). Anisotropy is inherent to self-attention in transformers. EACL 2024.
- Related on this site: [Position: The Platonic Representation Hypothesis](/blog/paper-reading/ai-interpretability/position-the-platonic-representation-hypothesis), [Concepts Whisper: spectral anti-concentration](/blog/paper-reading/ai-interpretability/concepts-whisper-spectral-anti-concentration-and-the-dual-geometry-of-transforme), [Plato's Key: one rotation between frozen LLMs](/blog/paper-reading/ai-interpretability/platos-key-shared-geometry-language-models).
