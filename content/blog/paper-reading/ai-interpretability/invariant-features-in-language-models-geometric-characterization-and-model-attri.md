---
title: "Invariant Features in Language Models: Finding the Directions Paraphrases Cannot Move"
date: "2026-12-25"
publishDate: "2026-12-25"
description: "How Dasgupta, Tanvir and Zhong split an LLM's hidden state into a meaning part and a wording part with one generalized eigenvalue problem, test that split with projections and activation swaps across nine models, and then use the meaning part as a fingerprint for zero-shot model attribution."
tags: ["paper-reading", "interpretability", "representation-geometry", "invariant-subspace", "generalized-eigenvalue", "paraphrase-robustness", "activation-patching", "model-attribution", "model-fingerprinting", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Invariant Features in Language Models: Geometric Characterization and Model Attribution"
  authors: "Agnibh Dasgupta, Abdullah All Tanvir, Xin Zhong"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2605.06458"
---

> [!tldr]
> - **Claim.** Inside a language model, paraphrases of one prompt move the hidden state along a set of "nuisance" directions, while real changes of meaning move it along a different, small set of "invariant" directions. Projecting onto those invariant directions keeps the meaning and throws the wording away.
> - **Method.** For each anchor prompt, collect hidden-state displacements caused by paraphrases and by meaning changes, build their two covariance matrices, and solve one generalized eigenvalue problem. Directions with a large eigenvalue move a lot when meaning changes and barely move under paraphrase.
> - **Most surprising result.** Swapping only the 32-dimensional invariant part of a hidden state with a paraphrase's version changes the next-token distribution by a KL of about 0.04, while swapping it with a meaning-changed version gives about 0.38, and with an unrelated prompt about 0.98 (averages over nine 4B to 16B models).
> - **Where it is weakest.** The "nuisance" complement still carries meaning, the attribution experiment leaves open how signatures are compared across models with different hidden sizes, and the rank of the covariance matrices is smaller than the number of directions kept. I flag each of these below.

Ask a model "What is the official language of France?" and then ask "Which language holds official status in France?". The words differ, the syntax differs, and yet the model does the same thing both times. Somewhere inside, the model has decided that these are the same question.

This paper asks *where* that decision lives and *what shape* it has. Its answer is geometric: at a given layer, the hidden state can be split into a part that moves with wording and a part that moves only with meaning. The authors find that second part with a classic tool from statistics, then use it for something unusual, telling which model produced a set of activations.

I read the arXiv v2 (4 November 2026), which carries the NeurIPS 2026 camera-ready header. All numbers below come from that version unless I mark them as author-computed.

![Figure 1 from Dasgupta, Tanvir and Zhong (2026): paraphrases converge to compact zones across depth (A), the local split into nuisance and semantic tangent directions (B), and the use of invariant zones for model attribution (C)](/imgs/blogs/invariant-features-in-language-models-geometric-characterization-and-model-attri-fig1.webp)

## The question: what does "the model ignores wording" look like inside?

Probing shows semantic information is linearly decodable, and CKA shows layers resemble each other. Neither separates movement that changes meaning from movement that does not.

That separation is the paper's contribution. It has three parts:

1. **A definition.** An invariant feature is a representation that stays put under meaning-preserving transformations but still differs across meanings.
2. **A discovery method.** A contrastive decomposition that ranks directions by how much more they respond to meaning changes than to paraphrases.
3. **A downstream test.** If the invariant directions are real structure, they should also carry the fingerprint of the model that learned them, so you can attribute activations to their source model.

If you have read about the [linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis), the framing will feel familiar: concepts as directions. The twist here is that the authors do not look for one concept direction. They look for a whole subspace defined by what it *ignores*.

## Technique 1: invariance as local geometry

### The problem

"The model is invariant to paraphrase" is too vague to test. You need a definition that rules out the trivial solution, where every input maps to the same point. A constant function is perfectly invariant and perfectly useless.

### The analogy

Think of a city map where each neighborhood is one meaning. Rephrasing a sentence is like walking around inside your neighborhood: you move, but you stay in the same district. Changing the meaning is like crossing into another district. A good invariant feature is a street address that only records the district, not where on the block you are standing.

### The mechanism

Let $z = \Phi_\ell(x) \in \mathbb{R}^d$ be the pooled hidden state of input $x$ at layer $\ell$. In practice the pooling is just the final-token hidden state, the one that feeds next-token prediction. For two paraphrases $x_1, x_2$ and a different-meaning input $x_3$, the paper's "within-between" criterion asks that $\Phi_\ell(x_1) \approx \Phi_\ell(x_2)$ while $\Phi_\ell(x_1) \not\approx \Phi_\ell(x_3)$.

The geometry comes from the manifold hypothesis. Meaningful hidden states lie near a lower-dimensional surface $\mathcal{M}$ in $\mathbb{R}^d$. At a point $z$ on that surface, the tangent space $T_z\mathcal{M}$ lists every direction you can move while staying on the surface. The paper proposes a working split of that tangent space:

$$
T_z\mathcal{M} \approx T_z^{\text{semantic}} \cup T_z^{\text{nuisance}}
$$

Here $T_z^{\text{semantic}}$ holds directions that change meaning and $T_z^{\text{nuisance}}$ holds directions that only change surface form. The authors are careful to call this approximate: in a real network the two can overlap and entangle.

![Figure 2 from Dasgupta, Tanvir and Zhong (2026): the local geometric hypothesis. Inputs map to a manifold M; at a point z the tangent space splits into nuisance directions, along which paraphrases move, and semantic directions, which the projection P keeps](/imgs/blogs/invariant-features-in-language-models-geometric-characterization-and-model-attri-fig2.webp)

A paraphrase moves the representation along nuisance directions, $z' = z + v_{\text{nuisance}}$. If $P$ is a projection onto the semantic directions, then the invariant representation is

$$
z_{\text{inv}} = P z, \qquad P\,(z + v_{\text{nuisance}}) = P z .
$$

That one line is the whole definition: an invariant feature is whatever survives a projection that kills nuisance motion.

### Why this might hold, and why each model differs

To behave the same under paraphrase while keeping meanings apart, a model must form stable pockets on the manifold. Because training is non-convex, different models embed those pockets with different orientation and curvature. That model-specificity is the bridge to attribution.

### When it fails

The definition is local. Each semantic group gets its own tangent space and its own split. Nothing guarantees that the nuisance directions for "the official language of France" are the nuisance directions for "the boiling point of water". The paper embraces this (the abstract stresses "local") but it means there is no single global meaning subspace to hand to downstream users.

## Technique 2: contrastive sensitivity decomposition

### The problem

The definition says "project onto the semantic directions", but it does not say how to find them. The obvious tools fail in an instructive way. PCA finds directions of large variance, but paraphrases also cause large variance, so the loudest direction may be pure wording.

![A 2D sketch of the core idea: around an anchor, paraphrase displacements form a long thin cloud while meaning-change displacements also spread in a second direction; PCA picks the loud shared axis, the generalized eigenvalue picks the axis where only meaning moves](/imgs/blogs/invariant-features-in-language-models-geometric-characterization-and-model-attri-1.webp)

### The analogy

Imagine tuning a radio. Some knobs make the sound louder no matter what station is playing; others actually change the station. You want the knobs that change the station a lot *relative to* how much they just change the volume. Ranking by raw effect finds the volume knob. Ranking by the ratio finds the station knob.

### The mechanism

For one anchor $x$ at layer $\ell$, the method builds two families of perturbed inputs:

- $n$ semantic-preserving variants $\{x_i^{sp}\}$, paraphrases.
- $m$ semantic-changing variants $\{x_j^{sc}\}$, edits that change meaning.

It records each variant's displacement from the anchor, $\Delta z_i^{sp} = \Phi_\ell(x_i^{sp}) - \Phi_\ell(x)$ and $\Delta z_j^{sc} = \Phi_\ell(x_j^{sc}) - \Phi_\ell(x)$. These finite differences are empirical samples of how the representation moves locally. From them come two sensitivity covariances:

$$
S_\ell^{sp} = \frac{1}{n}\sum_{i=1}^{n} \Delta z_i^{sp} (\Delta z_i^{sp})^\top,
\qquad
S_\ell^{sc} = \frac{1}{m}\sum_{j=1}^{m} \Delta z_j^{sc} (\Delta z_j^{sc})^\top .
$$

Both are $d \times d$ matrices. $S^{sp}$ says how much the hidden state moves along each direction under paraphrase; $S^{sc}$ says the same for meaning changes. The invariant directions solve the generalized eigenvalue problem

$$
S_\ell^{sc}\, v = \lambda \left(S_\ell^{sp} + \epsilon I\right) v .
$$

Each eigenvector $v$ maximizes the Rayleigh quotient $\lambda(v) = v^\top S^{sc} v \,/\, v^\top S^{sp} v$: the ratio of meaning-driven movement to wording-driven movement along $v$. The ridge term $\epsilon I$ (with $\epsilon$ around ${10}^{-4}$ in the appendix) is there because $S^{sp}$ is built from a handful of vectors in a space of thousands of dimensions, so it is singular without help.

The appendix notes an equivalent view that I find the clearest. Let $B = S^{sp} + \epsilon I$. Then the problem becomes an ordinary eigenproblem after whitening:

$$
B^{-1/2}\, S^{sc}\, B^{-1/2}\, u = \lambda u, \qquad v = B^{-1/2} u .
$$

In words: first rescale the space so that paraphrase noise is equally small in every direction, then take ordinary PCA of meaning changes in that rescaled space.

### From eigenvectors to a projection

Generalized eigenvectors are orthogonal under the $B$ inner product, not the ordinary one, so $V^{\text{inv}} = [v_1, \dots, v_k]$ is not a valid basis for a Euclidean projection. The authors orthonormalize it with a QR decomposition, $U^{\text{inv}} = \text{orth}(V^{\text{inv}})$, and define

$$
z_{\text{inv}} = U^{\text{inv}} U^{\text{inv}\top} z, \qquad z_{\text{nuis}} = \left(I - U^{\text{inv}} U^{\text{inv}\top}\right) z ,
$$

so that $z = z_{\text{inv}} + z_{\text{nuis}}$ exactly. The default is $k = 32$ invariant directions out of a hidden size $d$ that is 4096 for most of the models tested.

### A tiny worked example

Take a 2D toy space where the axes are already the eigen-directions (my numbers, chosen for illustration). Suppose paraphrases give $S^{sp} = \text{diag}(4,\, 0.25)$ and meaning changes give $S^{sc} = \text{diag}(6,\, 1)$.

| Method | score on axis x | score on axis y | picks |
| --- | --- | --- | --- |
| PCA on $S^{sc}$ | 6 | 1 | x |
| cPCA, $S^{sc} - S^{sp}$ | 2 | 0.75 | x |
| Generalized ratio | 1.5 | 4 | y |

Axis x is where everything is loud: meaning changes move it, but paraphrases move it almost as much. Axis y is quiet in absolute terms, but only meaning changes move it. PCA and the additive contrast of cPCA both pick x. The ratio picks y, the only axis that actually distinguishes "different question" from "same question, different words".

![Worked example with author-computed toy numbers: PCA and cPCA rank the loud shared axis first, while the generalized eigenvalue ratio ranks the quiet meaning-only axis first](/imgs/blogs/invariant-features-in-language-models-geometric-characterization-and-model-attri-2.webp)

### The Jacobian view

For tiny perturbations, $\Delta z \approx J\,\Delta x$ with $J$ the layer's Jacobian, so each covariance is roughly $J\,\mathbb{E}[\Delta x \Delta x^\top]\, J^\top$. The generalized problem is thus Jacobian sensitivity analysis that asks which output directions respond to *meaning* perturbations relative to *wording* perturbations.

### When it fails

The method only knows what its perturbations teach it. If your "paraphrases" happen to all shorten the prompt, the nuisance subspace will learn "length", and length-sensitive semantic content will be suppressed. The authors acknowledge this dependence on SP and SC coverage in their limitations section.

There is also a rank issue I want to flag, as an author-computed observation rather than a claim the paper makes. In the discovery split each group has 10 SP and 10 SC variants. A covariance built from 10 displacement vectors has rank at most 10. So $S^{sc}$ has at most 10 nonzero directions, and the generalized problem can have at most 10 eigenvalues above zero. Keeping $k = 32$ means at least 22 of the "invariant" directions are, per group, drawn from a zero-eigenvalue space where the ordering carries no information. The per-layer plot below shows 32 distinct nonzero curves, so either covariances are pooled across groups for that figure or the setup differs from my reading. The paper does not spell this out.

## Technique 3: locating invariant zones across depth

### The mechanism

Run the decomposition at every layer and look at the spectrum. A layer with large leading eigenvalues is one where meaning and wording separate cleanly. The paper selects layers by eigenvalues normalized by the total positive eigenvalue mass in that layer, because raw magnitudes grow with depth and would otherwise always favor the last layers.

![Figure 4 from Dasgupta, Tanvir and Zhong (2026): per-layer generalized eigenvalue profiles for k = 32 invariant directions on a log scale, one line per eigenvector rank, for one semantic group in Llama](/imgs/blogs/invariant-features-in-language-models-geometric-characterization-and-model-attri-fig4.webp)

The result, shown for one representative semantic group in Llama, is that the leading eigenvalues rise with depth and the ranks stay ordered. The strongest separation appears in mid-to-late layers. An "invariant zone" is then simply the set of selected layers; it does not need to be contiguous. In the intervention and attribution experiments the zone is the top 4 layers by leading eigenvalue.

To make a signature for a model $m$ and input $x$, the paper concatenates the invariant projections from the zone's layers:

$$
s_m(x) = \text{concat}\left(z_{\text{inv}}^{(\ell_i)}, \dots, z_{\text{inv}}^{(\ell_j)}\right).
$$

### When it fails

Figure 4 is one group in one model; the claim of depth-concentration "across models and layers" rests on appendix tables.

## Validation 1: does semantic displacement avoid the nuisance subspace?

If the split is real, the vector between two different meanings should lie almost entirely in the invariant subspace. The test: take two semantic groups $g$ and $h$, compute their centroids $\bar z_g$ and $\bar z_h$, form the displacement $\Delta_{gh} = \bar z_g - \bar z_h$, and measure what fraction of its energy lands in the nuisance complement:

$$
E_{\text{nuis}} = \frac{\left\lVert \left(I - U^{\text{inv}} U^{\text{inv}\top}\right) \Delta_{gh} \right\rVert_2^2}{\lVert \Delta_{gh} \rVert_2^2} .
$$

An $E_{\text{nuis}}$ near 0 means the semantic displacement is almost orthogonal to the nuisance space. Table 3 reports values between 0.0105 (DeepSeek) and 0.0231 (Phi-4-mini) across nine models and three representative groups. Appendix tables show PCA and cPCA giving substantially larger nuisance energy.

That is a striking number once you think about dimensions. The invariant space has 32 directions and the nuisance complement has about 4064. A random displacement would put about 99 percent of its energy in the complement (author-computed: 4064 / 4096). The method puts about 1 to 2 percent there. Two cautions, though. The basis is fit to SC displacements, and $\Delta_{gh}$ is also a meaning-change displacement, so part of this is the method doing what it was trained to do. And the paper does not state which group's local basis is used when $g$ and $h$ each have their own.

## Validation 2: causal swaps of the invariant component

### The mechanism

Correlation is cheap, so the authors intervene. At a selected layer they take an anchor's final-token hidden state $h^{(a)}$ and a donor's $h^{(d)}$, and replace only the invariant part:

$$
h_{\text{int}} = h^{(a)} + \alpha \left(h_{\text{inv}}^{(d)} - h_{\text{inv}}^{(a)}\right),
$$

with $\alpha = 1$ in the reported runs. The patched state is propagated through the remaining frozen layers, and the effect is the KL divergence between the original and patched next-token distributions.

Three donor types test the hypothesis:

- **Within-group SP:** a paraphrase of the anchor. Should change almost nothing.
- **Within-group SC:** a meaning edit in the same topic. Should change a lot.
- **Between-group:** a prompt from an unrelated group. Should change the most.

### The result

| Model | Between KL | Within-SP KL | Within-SC KL |
| --- | --- | --- | --- |
| Mistral-7B | 0.974 | 0.036 | 0.341 |
| Llama-3-8B | 0.986 | 0.040 | 0.360 |
| Qwen2.5-7B | 0.984 | 0.047 | 0.401 |
| DeepSeek-MoE | 0.985 | 0.052 | 0.427 |
| Phi-4-mini | 0.981 | 0.045 | 0.391 |
| Mean of all 9 (author-computed) | 0.982 | 0.043 | 0.379 |

The ordering holds in every model: paraphrase donors leave the output nearly untouched, meaning-change donors move it roughly 9 times more (author-computed from the means), and unrelated donors move it most.

![Grouped bars of mean KL divergence after swapping only the invariant component, averaged over nine models from Table 4: paraphrase donors about 0.04, meaning-change donors about 0.38, unrelated donors about 0.98](/imgs/blogs/invariant-features-in-language-models-geometric-characterization-and-model-attri-3.webp)

### What the swap does not show

The appendix has the mirror experiment, and it is more mixed. Swapping the *nuisance* component from a paraphrase donor gives KL between 0.118 and 0.149, which is larger than the invariant swap from the same donor (0.034 to 0.052). And a nuisance swap from a meaning-changed donor gives a slightly *smaller* KL (0.109 to 0.138 where reported) than from a paraphrase donor. The paper's limitations section owns this: the nuisance subspace "may retain residual semantic information" and SP and SC curves rise "at comparable rates with no consistent separation".

I would add one more reason. The nuisance swap replaces about 4064 dimensions; the invariant swap replaces 32. A bigger patch moves the output more almost regardless of content. The missing control is a swap of a *random* 32-dimensional subspace: if it gives within-SP KL near 0.04 and within-SC KL well below 0.38, the invariant subspace is special. Without it, part of the clean SP number could be explained by the patch simply being small.

## Technique 4: zero-shot model attribution

### The problem

Can you tell which model produced a set of internal representations, without training a classifier? The paper treats this not as a forensics product but as a test of the geometry: if invariant zones are shaped by each model's training, they should act as fingerprints.

### The mechanism

For a set of reference models $\mathcal{F} = \{m_1, \dots, m_K\}$, compute each model's signature $s_m(x)$ on the prompts. For an unknown test model, compute $s_t(x)$ the same way. Attribution is nearest-prototype matching:

$$
\hat m = \arg\max_{m \in \mathcal{F}} \; \text{Sim}\left(s_t(x),\, s_m(x)\right),
$$

with cosine similarity as $\text{Sim}$. No training happens; it is a prototypical-network style lookup.

![The zero-shot attribution pipeline: reference base models get invariant-zone signatures from SP/SC prompts, the unknown variant is projected the same way, and the source is the reference with the highest cosine similarity](/imgs/blogs/invariant-features-in-language-models-geometric-characterization-and-model-attri-4.webp)

The robustness test is the interesting part. Each of nine base models gets two derivatives: a fine-tuned version (supervised fine-tuning on Alpaca) and a distilled version (a smaller student trained on Alpaca to match the teacher's output distribution by KL). The signatures and layer choices come from the base model only and are reused unchanged for the derivatives.

### The result

![Table 5 from Dasgupta, Tanvir and Zhong (2026): attribution accuracy in percent for Base (B), Fine-tuned (FT) and Distilled (D) variants across three representative semantic groups for nine models](/imgs/blogs/invariant-features-in-language-models-geometric-characterization-and-model-attri-fig5.webp)

Base-model accuracy is typically above 92 percent (from 89.2 for Phi-4-mini to 96.1 for DeepSeek). Fine-tuning costs about 2 points and distillation about 3 to 4. Against matched-dimension baselines averaged over Llama, Mistral, Qwen2.5 and Gemma:

| Variant | PCA | cPCA | Invariant (ours) |
| --- | --- | --- | --- |
| Base | 86.08 | 89.33 | 95.45 |
| Fine-tuned | 83.98 | 87.53 | 94.20 |
| Distilled | 81.25 | 84.65 | 92.25 |

The ratio formulation beats cPCA by 6.13, 6.68 and 7.60 points. That matches the worked example above: dividing by paraphrase sensitivity is better than subtracting it.

The t-SNE comparison on 200 natural MS MARCO queries, a distribution the subspace was never fit on, shows the same direction: points cluster more cleanly by model in invariant coordinates than after a random projection of raw hidden states to the same 32 dimensions. The silhouette scores printed in the figure tell the story more honestly than the picture: on the 2D t-SNE output they go from 0.375 to 0.616, and on the raw 32-dimensional coordinates from about 0.00 to 0.197. So the invariant coordinates do separate models better, but in the native space the clusters are far from crisp; t-SNE makes them look cleaner than they are.

![Figure 10 from Dasgupta, Tanvir and Zhong (2026): t-SNE of 200 MS MARCO queries per model, raw hidden states via Gaussian random projection (left) versus invariant-subspace coordinates (right), colored by model, with silhouette scores](/imgs/blogs/invariant-features-in-language-models-geometric-characterization-and-model-attri-fig10.webp)

### What's load-bearing and might not transfer

This is white-box attribution. You need to run the test model and read its hidden states at chosen layers. That rules out the classic forensics setting, where you only have generated text from an API.

The harder question is comparability. Invariant coordinates $c = U^{\text{inv}\top} h$ live in each model's own basis. Coordinate 7 in Llama and coordinate 7 in Gemma have no shared meaning, so cosine similarity between them measures something, but not obviously "the same geometry". The distillation table makes this sharper: five of the nine distilled students are Phi-3-Mini (3.8B parameters), and the students' hidden sizes generally differ from their teachers'. The paper does not explain how a teacher's $U^{\text{inv}}$, a matrix with the teacher's $d$ rows, is applied to a student whose hidden state has a different length. I could not resolve this from the text, and it bears directly on the most impressive robustness claim.

Two smaller points. Table 6's base average of 95.45 sits above the same four models' Table 5 numbers (92.3 to 94.4), because Table 6 aggregates the full evaluation set. And the between-group KL in Table 4 spans only 0.974 to 0.986 across nine very different models, which is tighter than I would expect and makes me want per-group variances (the paper does report narrow bootstrap intervals in Appendix G).

## Critique

**What is strong.**

- Ranking directions by a *ratio* of meaning to wording sensitivity is principled, cheap, and beats PCA and cPCA on both projection energy and attribution.
- Discovery and validation splits are disjoint per group.
- The dataset is controlled: 1,400 groups, 57,400 sentences, 13 domains, each with 1 anchor, 20 paraphrases, 10 soft and 10 hard meaning changes.
- The limitations section is honest about the nuisance subspace.

**What is weak or missing.**

- No random-subspace control for the swap experiments, so dimension size and semantic content are confounded.
- The rank of $S^{sc}$ per group (at most 10) is below $k = 32$, and the paper does not say how the extra directions are chosen or whether they matter.
- Attribution across models with different hidden sizes, and especially to distilled students, needs a stated procedure.
- The dataset is synthetic, English and short-form; MS MARCO transfer is only a partial answer.

**What would change my mind.** If a random 32-dimensional subspace, patched the same way, produced within-SP KL near 0.04 and within-SC KL near 0.38, I would conclude the invariant subspace is not special and the clean numbers come from small patches. Conversely, if a released implementation showed attribution of Phi-3-Mini students to their correct teachers using a well-defined cross-dimension procedure, I would upgrade the fingerprinting claim from intriguing to solid.

## How this fits with other geometry work

[Semantic geometry of sentence embeddings](/blog/paper-reading/ai-interpretability/semantic-geometry-of-sentence-embeddings) reads features as directions and regions; this paper adds an explicit wording-versus-meaning contrast for finding them. [Approximating latent manifolds via vanishing ideals](/blog/paper-reading/ai-interpretability/approximating-latent-manifolds-in-neural-networks-via-vanishing-ideals) describes manifolds explicitly, while here only the tangent split is estimated.

The reusable piece is the estimator. Whenever you have "same thing, different surface" pairs and "different thing" pairs, one generalized eigenproblem ranks the directions that care about the second and not the first: useful for paraphrase-robust probes and phrasing-agnostic steering vectors.

## References

- Dasgupta, A., Tanvir, A. A., and Zhong, X. (2026). *Invariant Features in Language Models: Geometric Characterization and Model Attribution.* NeurIPS 2026. arXiv v2: [https://arxiv.org/abs/2605.06458](https://arxiv.org/abs/2605.06458). Venue page: [https://neurips.cc/virtual/2026/poster/152361](https://neurips.cc/virtual/2026/poster/152361)
- Abid, A. et al. (2018). Contrastive principal component analysis, the cPCA baseline the paper compares against.
- Kornblith, S. et al. (2019). Similarity of neural network representations revisited (CKA).
- Snell, J., Swersky, K., and Zemel, R. (2017). Prototypical networks for few-shot learning.
- Related on this site: [The linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis), [Semantic geometry of sentence embeddings](/blog/paper-reading/ai-interpretability/semantic-geometry-of-sentence-embeddings), [Symmetry in language statistics shapes representation geometry](/blog/paper-reading/ai-interpretability/symmetries-in-language-statistics-shape-the-geometry-of-model-representations)
