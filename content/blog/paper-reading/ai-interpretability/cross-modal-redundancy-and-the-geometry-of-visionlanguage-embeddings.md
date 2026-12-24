---
title: "Cross-Modal Redundancy and the Geometry of Vision-Language Embeddings: Iso-Energy, Aligned SAEs and Where the Modality Gap Lives"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How one soft penalty on a sparse autoencoder splits CLIP and SigLIP embeddings into a shared bimodal subspace and two modality-specific ones, why that split explains the modality gap, and what it buys for gap removal and composed retrieval."
category: "paper-reading"
subcategory: "AI Interpretability"
tags:
  - paper-reading
  - ai-interpretability
  - sparse-autoencoders
  - vision-language-models
  - clip
  - modality-gap
  - feature-geometry
  - iso-energy
  - dictionary-learning
  - iclr-2026
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/cross-modal-redundancy-and-the-geometry-of-visionlanguage-embeddings-fig2.webp"
excerpt: "Dhimoila, Fel, Boutin and Picard add an energy-matching penalty to a Matching Pursuit SAE on six CLIP-family encoders, and find a clean three-way split: bimodal atoms carry the alignment, unimodal atoms carry the modality gap, and dropping the unimodal ones closes the gap."
paper:
  title: "Cross-Modal Redundancy and the Geometry of Vision-Language Embeddings"
  authors: "Grégoire Dhimoïla, Thomas Fel, Victor Boutin, Agustin Picard"
  venue: "ICLR 2026; arXiv 2602.06218"
  url: "https://arxiv.org/abs/2602.06218"
---

> [!tldr]
> **What it claims.** If a concept is genuinely shared between images and text, it should fire with the same average energy in both. Turning that "Iso-Energy" idea into a small penalty on a sparse autoencoder (SAE) trained on CLIP and SigLIP embeddings produces a dictionary that splits cleanly into bimodal atoms, image-only atoms and text-only atoms, with reconstruction essentially unchanged.
>
> **Why it matters.** The split is geometric and actionable. Bimodal atoms span a subspace orthogonal to the modality gap and carry the cross-modal alignment. Unimodal atoms point along the gap, and a handful of high-energy ones are near-duplicate "bias" directions. Mask the unimodal atoms and image and text distributions merge.
>
> **Most surprising result.** The functional alignment ratio $\rho$ jumps by up to an order of magnitude (CLIP: ${0.33}$ to ${4.23}$) while $R^2$ moves by about two points. Two dictionaries with the same reconstruction can tell completely different stories.
>
> **Where it is thin.** All interventions run on SAE reconstructions, not raw embeddings. "Without harming performance" hides a 12-point recall@1 drop on CLIP ViT-B/32. Two tables disagree on one OOD number, and the regularizer needs paired data even though the assumption is stated at the distribution level.

Every engineer who has shipped CLIP retrieval has met the modality gap, even if they never named it. Image embeddings cluster in one region of the unit sphere, caption embeddings in another, and the two clouds are linearly separable even though matching pairs have high cosine similarity. Prior fixes shift the means and usually cost retrieval accuracy.

This paper asks a sharper question. Not "where are the clouds?" but "which *concepts* are responsible for the separation, and which carry the shared meaning?" The tool is a sparse autoencoder with one extra inductive bias. I read the arXiv v2 PDF (9 Feb 2026), which carries the ICLR 2026 camera-ready header; the OpenReview PDF was not reachable from my tooling.

## The starting point: why plain SAEs give a muddled answer

The paper frames everything with an explicit generative story. A sparse latent concept vector $c$ (rabbit, forest, sunlight, leaping) is sampled once. Two domain-specific generators render it: one produces an image, the other a caption. A dual encoder $f$ maps both renderings into one shared embedding space, and an SAE $\phi$ tries to lift that embedding back up to concept coordinates.

![Figure 1 from Dhimoïla et al. (2026): a sparse concept vector is rendered by image and text generators, encoded by a dual encoder, then lifted back to concept-like atoms by an overcomplete dictionary.](/imgs/blogs/cross-modal-redundancy-and-the-geometry-of-visionlanguage-embeddings-fig1.webp)

Formally (Definition 1), sample $c \sim p = \prod_{k=1}^{K} p_k$ with $|\mathrm{supp}(c)| \ll K$, then for each domain $d$ produce

$$
x^{(d)} = g^{(d)}(c), \qquad g^{(d)} : \mathcal{C} \to \mathcal{X}^{(d)} \text{ smooth and locally invertible.}
$$

Here $K$ is the number of latent concepts, $\mathcal{C} \subseteq \mathbb{R}^K$ is concept space, and $\mathcal{X}^{(d)}$ is the observation space of domain $d$ (pixels or tokens). The composite $\psi = \phi \circ f$ is supposed to approximate the inverse of this process.

The catch is identifiability. Recovering sparse latents from nonlinear generators is the nonlinear ICA problem, which is provably unidentifiable without extra structure: infinitely many dictionaries explain the same data. You can see this in practice, because SAE dictionaries trained with different seeds disagree substantially (see the discussion in [SAEs do not find canonical units of analysis](/blog/paper-reading/ai-interpretability/sparse-autoencoders-do-not-find-canonical-units-of-analysis)). On vision-language embeddings, that ambiguity shows up as a puzzling pattern earlier work reported: SAE concepts tend to fire exclusively on images or exclusively on text, even though the encoder was trained to align them.

Is that segregation a fact about CLIP, or an artifact of which valid dictionary the SAE happened to pick? You cannot tell without a tiebreaker.

## Technique 1: the Iso-Energy Assumption

**The problem.** We need a selection rule among equally good dictionaries that favors the one whose atoms correspond to genuinely shared concepts.

**The analogy.** Think of a bilingual newspaper printed in two languages from the same newsroom. A story about the election appears in both editions, at roughly the same length and prominence. A crossword appears in only one. You can find the shared stories just by noticing which topics get the same total column inches in both editions.

**The mechanism.** Measure each atom's energy, its mean squared activation, separately on images and on text. Shared concepts should have equal energy in both. Modality-specific factors need not.

**The math.** Definition 2 says $\psi$ satisfies Iso-Energy if, for every atom $k \in \{1, \dots, K\}$ and every pair of domains $(d, d')$,

$$
\mathbb{E}_{X \in \mathcal{X}^{(d)}}\big[\psi(X)_k^2\big] \;=\; \mathbb{E}_{X \in \mathcal{X}^{(d')}}\big[\psi(X)_k^2\big].
$$

The left side is atom $k$'s energy on, say, images; the right side is its energy on captions. This is a statement about second moments over whole populations, not about any individual image-caption pair.

To classify atoms, the appendix defines a per-atom **modality score**

$$
\mu_i = \frac{E_i^{(\mathrm{img})}}{E_i^{(\mathrm{img})} + E_i^{(\mathrm{txt})}} \in [0, 1],
$$

where $E_i^{(d)}$ is atom $i$'s energy on domain $d$. A score near 1 means image-only, near 0 means text-only, near one half means balanced. The binary mask $\delta_i$ marks atom $i$ as bimodal when $\mu_i \in [\tau, 1 - \tau]$ with $\tau = 0.05$.

![Modality score spectrum: three illustrative atoms placed on the 0 to 1 axis, with text-only, bimodal and image-only bands at the paper's threshold](/imgs/blogs/cross-modal-redundancy-and-the-geometry-of-visionlanguage-embeddings-2.webp)

**Worked example** (illustrative numbers, mine). Atom A has image energy ${0.30}$ and text energy ${0.28}$, so $\mu_A = 0.30 / 0.58 \approx 0.52$: bimodal. Atom B has ${2.10}$ and ${0.01}$, so $\mu_B \approx 0.995$: image-only. Atom C has ${0.02}$ and ${1.60}$, so $\mu_C \approx 0.012$: text-only.

Notice how wide the bimodal band is: anything between 5% and 95% image share. The paper shows real scores pile up near 0, one half and 1, so the threshold barely matters (Figure 12 sweeps it). Still, "bimodal" here means "not almost purely one modality", not "balanced".

**When it fails.** Iso-Energy is an assumption about the world, and it can be false for a concept that is shared but described unevenly. "Texture of brushed aluminum" is vivid in images and rare in captions. Such a concept would land near the image end of the spectrum and get classified as unimodal even though it is, in principle, cross-modal.

## Technique 2: the Aligned SAE

**The problem.** The assumption is a property of a solution. We need a training objective that nudges the SAE toward solutions with that property without forcing shared atoms where none exist.

**The mechanism.** Start from a Matching Pursuit SAE (MP-SAE), which enforces exact $\ell_0$ sparsity by greedily selecting atoms and subtracting their contribution from a residual, as in classical matching pursuit. Then add a small term that rewards paired image and caption codes for being similar.

**The math.** With $\ell_2$-normalized code matrices $Z^{(d)}, Z^{(d')} \in \mathbb{R}^{b \times K}$ for a batch of $b$ aligned pairs, the loss (Eq. 1) is

$$
\mathcal{L}_{\mathrm{SAE\text{-}A}} = \mathcal{L}_{\mathrm{SAE}} + \beta \, \mathcal{L}_{\mathrm{align}}, \qquad \mathcal{L}_{\mathrm{align}} = -\frac{1}{b}\,\mathrm{Tr}\!\left(Z^{(d)} {Z^{(d')}}^{\top}\right).
$$

$\mathcal{L}_{\mathrm{SAE}}$ is the usual reconstruction loss under the sparsity constraint. The trace picks out the diagonal of the $b \times b$ similarity matrix, so $\mathcal{L}_{\mathrm{align}}$ is minus the mean cosine similarity between each image's code and its own caption's code. The weight $\beta$ is around ${10^{-4}}$, chosen as the largest value on a log sweep from ${10^{-6}}$ to ${10^{-1}}$ whose explained variance stays within ${0.05}$ of the unregularized SAE.

**Worked example.** Take a three-atom dictionary: atom 1 is "dog" (shared), atom 2 is a text-only "caption style" atom, atom 3 is an image-only "photo artifact" atom. Suppose an image codes to $(0.8, 0, 0.6)$ and its caption to $(0.6, 0.8, 0)$. Their dot product is ${0.8 \times 0.6 = 0.48}$, so this pair contributes $-0.48$. If training reorganizes the dictionary so both codes load mostly on atom 1, say $(0.95, 0, 0.31)$ and $(0.95, 0.31, 0)$, the dot product rises to about ${0.90}$. Shared content moves into shared atoms; modality-specific content stays in atoms that do not touch the dot product.

**Why it connects to Iso-Energy.** The paper argues that the optimum of this loss is consistent with Definition 2: if paired codes are maximally similar on cross-modal atoms, those atoms have equal energy across modalities. That is true as far as it goes, but note the gap between the two statements. Definition 2 is distributional and the paper advertises that it "does not require instance-level matching". The regularizer, however, uses aligned pairs. The assumption is distributional; the operationalization is not. I return to this in the critique.

**When it fails.** The conclusion lists it plainly: too small a $\beta$ does nothing, too large produces degenerate features. The selection rule above avoided degenerate always-on features in their runs, but it is a heuristic, not a guarantee.

### The sanity check on synthetic data

Before touching CLIP, the authors build a toy generator with known ground truth. Each sample is a sparse code $z$ with $\|z\|_0 = L = 20$, rendered through two modality dictionaries and normalized:

$$
x^{(\mu)} = z^{\top} D^{(\mu)}, \qquad x^{(\nu)} = z^{\top} D^{(\nu)}, \qquad \|x^{(\mu)}\|_2 = \|x^{(\nu)}\|_2 = 1.
$$

A parameter $\tau_1$ sets the cosine between each shared atom's two modality versions ($\tau_1 = 1$ means Iso-Energy holds), and $\tau_2$ matches the average paired similarity to CLIP's statistics.

| Setting | Model | Wasserstein to true atoms (lower better) | Matching accuracy (higher better) |
| --- | --- | --- | --- |
| Iso-Energy violated | SAE | 0.197 | 0.83 |
| Iso-Energy violated | SAE-A | 0.185 | 0.81 |
| Iso-Energy holds | SAE | 0.396 | 0.29 |
| Iso-Energy holds | SAE-A | 0.184 | 0.52 |

When the assumption is false, the penalty is harmless and hallucinates no shared atoms. When it is true, plain SAE fails and SAE-A recovers the dictionary, though matching accuracy of ${0.52}$ is far from perfect.

## Technique 3: four metrics that reconstruction cannot see

Both SAEs are trained on 1 million random LAION embeddings from six encoders: CLIP ViT-B/32, CLIP ViT-L/14, OpenCLIP, OpenCLIP-L, SigLIP and SigLIP2, with expansion ratio 8 and target $\ell_0 = 20$. Reconstruction barely differs, so the authors introduce four modality-aware metrics.

- **Probing accuracy $p_{\mathrm{acc}}$ (geometric).** Use each atom $D_i$ as a linear probe for "is this embedding an image?" Unimodal atoms should be good probes for their modality. Bimodal atoms should be useless probes, and get rewarded for being near chance via $s_i = 1 - 2(\max(\mathrm{acc}, 1 - \mathrm{acc}) - 0.5)$. The final score is the energy-weighted average of $s_i$.
- **Functional alignment $\rho$ (instance level).** Following Papadimitriou et al. (2025), build a bridge matrix $B_\Sigma = \Sigma \odot (D D^{\top})$ from the cross-covariance $\Sigma$ of image and caption codes over aligned pairs. $\rho$ is the ratio of bridge mass touching at least one bimodal atom to bridge mass between two unimodal atoms. $\rho > 1$ means alignment is carried mainly by bimodal atoms.
- **FDA (distribution level).** Replace $\Sigma$ with an optimal-transport plan between the image-weighted and text-weighted dictionaries. FDA compares the transport mass touching bimodal atoms, $\alpha$, to their share of total energy, $\varepsilon$: $\mathrm{FDA} = \frac{\alpha}{\varepsilon} \cdot \frac{1 - \varepsilon}{(1 - c) - \alpha}$, where $c$ is the transport cost.
- **Interventional robustness $\delta_r$ (causal).** Reconstruct embeddings with only bimodal atoms and measure how much recall@1 drops.

![Two cones and a shared subspace: image and text embeddings form separate clouds, near-duplicate unimodal bias atoms point along the gap, and the bimodal atom is orthogonal to it](/imgs/blogs/cross-modal-redundancy-and-the-geometry-of-visionlanguage-embeddings-1.webp)

Here are the headline results, left value SAE, right value SAE-A (Table 1).

| Metric | CLIP | CLIP-L | OpenCLIP | OpenCLIP-L | SigLIP | SigLIP2 |
| --- | --- | --- | --- | --- | --- | --- |
| $R^2$ (higher) | 0.859 / 0.837 | 0.793 / 0.787 | 0.754 / 0.742 | 0.755 / 0.747 | 0.788 / 0.784 | 0.884 / 0.885 |
| $p_{\mathrm{acc}}$ (higher) | 0.847 / 0.915 | 0.843 / 0.868 | 0.849 / 0.880 | 0.845 / 0.873 | 0.897 / 0.899 | 0.886 / 0.903 |
| $\rho$ (higher) | 0.327 / 4.232 | 1.566 / 4.086 | 4.072 / 16.02 | 8.737 / 16.58 | 1.370 / 2.182 | 0.713 / 1.475 |
| FDA (higher) | 2.630 / 4.559 | 3.914 / 4.800 | 4.369 / 8.160 | 9.787 / 16.49 | 8.831 / 34.95 | 8.246 / 18.24 |
| $\delta_r$ (lower) | 0.224 / 0.125 | 0.039 / 0.021 | 0.037 / 0.018 | 0.001 / 0.000 | 0.023 / 0.006 | 0.007 / -0.006 |

![Functional alignment rho for SAE and Aligned SAE across six encoders, with the rho equals 1 line marked](/imgs/blogs/cross-modal-redundancy-and-the-geometry-of-visionlanguage-embeddings-3.webp)

Two honest qualifiers. First, the paper says "$\rho$ increases by more than an order of magnitude", but by my arithmetic the ratio SAE-A over SAE is about 13x on CLIP and between about 1.6x and 3.9x on the other five (author-computed from Table 1). The order-of-magnitude claim holds for one model. Second, plain SAE already has $\rho > 1$ on four of six models, so the regularizer sharpens a structure that is partly there rather than inventing it from nothing.

In the appendix comparison on CLIP, an unregularized TopK SAE gets $\rho = 1.98$ and FDA ${8.77}$, beating plain MP-SAE on both, so part of the muddled baseline is MP-SAE specific.

## What the geometry looks like

Three observations line up.

![Figure 2 from Dhimoïla et al. (2026): left, image energy vs text energy per atom with the Iso-Energy diagonal; right, a projection of atoms into image-only, text-only and bimodal clusters.](/imgs/blogs/cross-modal-redundancy-and-the-geometry-of-visionlanguage-embeddings-fig2.webp)

**Energy is lopsided in a specific way.** Most atoms are bimodal and medium-energy, clustered around the Iso-Energy diagonal. A small set of unimodal atoms carries disproportionate energy. Appendix F looks closely at these: the circled high-energy text-only atoms have average pairwise cosine similarity ${0.9555}$, never co-activate, and have total frequency ${0.461}$. They are one modality bias direction split into near-copies.

**Atoms cluster into three groups.** A low-dimensional projection separates image-only, text-only and bimodal atoms. Unimodal atoms align with the image and text cones; bimodal atoms occupy a subspace orthogonal to those directions. The paper writes these as cones over atom subsets: $\Gamma = \mathrm{Cone}(\delta \cdot D)$ and $\Omega_{I/T} = \mathrm{Cone}(\delta_{I/T} \cdot D)$.

**The atoms are semantically readable.** Bimodal atoms capture colors, objects and actions consistently across both modalities. Unimodal atoms pick up things like bad cropping artifacts in images and "name patterns" in text.

This also refines Papadimitriou et al. (2025), who described cross-modal bridging as happening between distinct, modality-specific atoms. Under Iso-Energy the bridge runs through *shared* atoms. If you have read [universal sparse autoencoders](/blog/paper-reading/ai-interpretability/universal-sparse-autoencoders-interpretable-cross-model-concept-alignment), this is the same instinct applied across modalities instead of across models.

## Technique 4: closing the modality gap by masking atoms

**The problem.** Remove the modality signal from embeddings without damaging retrieval.

**The mechanism.** Encode embeddings with the aligned SAE, zero out every unimodal atom, decode. With code matrix $Z \in \mathbb{R}^{N \times K}$ and dictionary $D$,

$$
\widehat{A} = Z D, \qquad \widetilde{A} = (Z \odot \delta) D,
$$

where $\widehat{A}$ is the plain reconstruction and $\widetilde{A}$ keeps only bimodal atoms. The baseline is Liang et al.'s embedding shift, which moves both distributions so their means coincide: $I_{\mathrm{shift}} = I - \mu_I + \tfrac{1}{2}(\mu_I + \mu_T)$.

![Figure 3 from Dhimoïla et al. (2026): CLIP embeddings re-expressed through the dictionary; removing unimodal atoms with a binary mask closes the gap while the reconstruction still supports retrieval.](/imgs/blogs/cross-modal-redundancy-and-the-geometry-of-visionlanguage-embeddings-fig3.webp)

**Why the shift is not enough.** Matching means leaves the distributions differently shaped. So the authors also measure separability of 10th-nearest-image-neighbor distance histograms (an OOD-detection trick) and the Wasserstein distance $W$ between the two distributions.

![Figure 4 from Dhimoïla et al. (2026): left, a synthetic comparison of shift vs filtering; right, histograms of 10th-nearest-neighbor distances, where filtering unimodal atoms overlaps image and caption distributions while shift does not.](/imgs/blogs/cross-modal-redundancy-and-the-geometry-of-visionlanguage-embeddings-fig4.webp)

**Why ranking can survive.** Proposition 1 (proved in Appendix K) splits an embedding into $v = \omega(x) + \gamma(x)$ with $\omega \in \Omega$ modality-specific and $\gamma \in \Gamma$ content, $\Omega \perp \Gamma$. For unit-norm candidates $y_i, y_j$, define the content margin $\Delta_c = \langle \gamma(x), y_i - y_j \rangle$ and modality margin $\Delta_m = \langle \omega(x), y_i - y_j \rangle$. Then

$$
\cos(v, y_i) - \cos(v, y_j) = \frac{\Delta_c(i,j) + \Delta_m(i,j)}{\|v\|}.
$$

If the modality component projects equally on every candidate, $\Delta_m = 0$ and removing it cannot change any ranking. Rankings flip only when $\Delta_m$ opposes $\Delta_c$ and is larger in magnitude. Real modality information is adaptive, so removal can change rankings; empirically it mostly does not hurt.

**The numbers** (Table 9, LAION, reconstructed embeddings):

| Encoder | DiM: $\widehat{A}$ to $\widetilde{A}$ | $W$: $\widehat{A}$ to $\widetilde{A}$ | Recall@1: $\widehat{A}$ / $\widetilde{A}$ / shift |
| --- | --- | --- | --- |
| CLIP | 0.723 to 0.040 | 0.679 to 0.355 | 0.882 / 0.760 / 0.704 |
| CLIP-L | 0.707 to 0.054 | 0.729 to 0.508 | 0.909 / 0.891 / 0.798 |
| OpenCLIP | 0.520 to 0.062 | 0.708 to 0.533 | 0.952 / 0.933 / 0.913 |
| OpenCLIP-L | 0.633 to 0.071 | 0.754 to 0.560 | 0.964 / 0.964 / 0.935 |
| SigLIP | 0.969 to 0.028 | 0.940 to 0.533 | 0.907 / 0.901 / 0.827 |
| SigLIP2 | 1.079 to 0.054 | 0.901 to 0.649 | 0.307 / 0.313 / 0.238 |

Masking beats shift on recall for every model. On the larger encoders recall is essentially preserved. On CLIP ViT-B/32 it drops 12.2 points (author-computed), which matches $\delta_r = 0.125$ in Table 1 and is not "without harming performance" by any normal reading. The appendix tables for COCO and ImageNet tell the same story, and masking is the only method whose gap reduction transfers to those unseen distributions. On ImageNet, zero-shot accuracy is flat or slightly up after masking for five of six models.

## Technique 5: semantic arithmetic in the shared subspace

**The problem.** Composed image retrieval: given a source image and a text edit ("is not red but blue"), find the target image. The classical query $Q = I_{\mathrm{src}} + \Delta$ adds the edit's text embedding to the image embedding.

**The mechanism.** The text embedding $\Delta$ contains bimodal content (red, blue, stone) and text-only content including the text bias. Adding it wholesale drags the query toward a region where no image lives. Instead, pass $\Delta$ through the SAE, keep only bimodal atoms, and add that:

$$
Q_{\mathrm{SAE}} = \widehat{I}_{\mathrm{src}} + \widetilde{\Delta}.
$$

![Figure 5 from Dhimoïla et al. (2026): a ruby image plus the edit "is not red but blue"; the classical edit carries text-only and bias directions and drifts off the image manifold, while the bimodal-only edit lands near the sapphire.](/imgs/blogs/cross-modal-redundancy-and-the-geometry-of-visionlanguage-embeddings-fig5.webp)

**The results on FashionIQ.** The OOD score is the accuracy of a threshold classifier that tries to separate queries from real target images by 10th-nearest-neighbor distance; lower means the queries look like real images.

| Encoder | OOD $Q$ | OOD $Q_{\mathrm{SAE}}$ | Recall $Q$ | Recall $Q_{\mathrm{SAE}}$ |
| --- | --- | --- | --- | --- |
| CLIP | 0.97 | 0.77 (0.63 in Table 7) | 0.681 | 0.683 |
| CLIP-L | 0.95 | 0.76 | 0.743 | 0.750 |
| OpenCLIP | 0.86 | 0.68 | 0.788 | 0.790 |
| OpenCLIP-L | 0.87 | 0.72 | 0.818 | 0.820 |
| SigLIP | 0.99 | 0.70 | 0.794 | 0.812 |
| SigLIP2 | 0.99 | 0.61 | 0.787 | 0.798 |

Recall is the average of recall@10 and recall@50. The OOD improvement is large and consistent. The retrieval improvement is real but small: between 0.2 and 1.8 points. The real win is that the edited query now looks like a plausible image embedding.

## What is load-bearing, and what might not transfer

- **Dual encoders only.** CLIP and SigLIP produce one vector per input in a single shared space. Models with cross-attention or generative objectives, like most modern VLMs, do not have an obvious place to apply this.
- **Paired data.** The regularizer needs aligned image-caption pairs. Cheap for LAION encoders, harder for weakly aligned modalities.
- **MP-SAE as the base.** The comparison table shows MP-SAE's unregularized baseline is weaker on modality metrics than TopK. Whether the same penalty on a TopK or [archetypal SAE](/blog/paper-reading/ai-interpretability/archetypal-sae-adaptive-and-stable-dictionary-learning-for-concept-extraction) gives a comparably clean split is untested.
- **Reconstructions, not embeddings.** $R^2$ ranges from about ${0.74}$ to ${0.89}$. Every intervention result lives inside the part of the embedding the SAE explains, and the 11 to 26% it does not explain is simply not studied.

## Critique

**What is strong.** The paper does the rare thing of testing its inductive bias on data where the bias is false and showing it stays neutral. The four metrics are a genuine contribution: they make the point, with numbers, that reconstruction quality says nothing about whether a dictionary's structure is meaningful. And the geometric story (bias atoms along the gap, shared atoms orthogonal to it) is concrete enough to falsify. It also fits the [Platonic representation hypothesis](/blog/paper-reading/ai-interpretability/position-the-platonic-representation-hypothesis): if the two towers converge on shared features, those features should be recoverable as shared atoms.

**What is weak.**

- **Assumption vs operationalization.** Definition 2 constrains per-atom energy over populations. $\mathcal{L}_{\mathrm{align}}$ rewards per-pair code similarity. The appendix argues that the penalty barely affects the population distributions of activation scores, which makes it less clear what exactly enforces Iso-Energy. A direct penalty on $|E_k^{(\mathrm{img})} - E_k^{(\mathrm{txt})}|$ would test the stated assumption; it is not reported.
- **Circularity risk in the metrics.** The bimodal mask $\delta$ is defined by energy balance, and SAE-A is trained to push paired codes together. Better $\rho$ and FDA are partly what the penalty optimizes for. $\delta_r$ and the downstream gap removal are the less circular evidence, and they are more modest.
- **Overclaimed phrasing.** "Fully explain the modality gap" sits beside a masked Wasserstein distance that falls from ${0.68}$ to ${0.36}$ on CLIP, not to zero. "Without harming performance" sits beside a 12-point recall@1 drop on CLIP. "An order of magnitude" holds for one of six models.
- **Inconsistencies.** Table 2 in the main text reports the CLIP $Q_{\mathrm{SAE}}$ OOD score as ${0.77}$; Appendix Table 7, otherwise identical, reports ${0.63}$. SigLIP2's raw LAION recall@1 is ${0.36}$ in Table 6 versus ${0.96}$ or more for every other model, and its reconstructed recall in Table 9 is ${0.307}$. That anomaly is never discussed, yet SigLIP2 is included in every averaged claim.
- **Missing ablations.** No seed variance for any metric. No sweep of SAE width or $\ell_0$. No comparison of the masked subspace against a simple linear baseline, such as projecting out the top principal directions of $\mu_I - \mu_T$ plus a few linear-probe directions.

**What would change my mind.** If an energy-matching penalty that never sees pairs produced the same three-way split and the same gap closure, I would accept that Iso-Energy itself, not pairing, is doing the work. Conversely, if a TopK SAE with no alignment term, followed by thresholding on $\mu$, matched SAE-A on $\delta_r$ and the Table 9 numbers, I would read the paper's structure as a property of CLIP that any decent SAE exposes, with the regularizer as polish rather than discovery.

## References

- Dhimoïla, Fel, Boutin, Picard. *Cross-Modal Redundancy and the Geometry of Vision-Language Embeddings.* ICLR 2026. [arXiv:2602.06218](https://arxiv.org/abs/2602.06218) (v2 used for this post). [ICLR poster page](https://iclr.cc/virtual/2026/poster/10009130).
- Code: [github.com/Parabrele/IsoEnergy](https://github.com/Parabrele/IsoEnergy).
- Liang et al. (2022), *Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning*, the embedding-shift baseline.
- Papadimitriou et al. (2025), bridge-matrix analysis of multimodal SAE features, the source of $B_\Sigma$.
- Related posts on this site: [Universal sparse autoencoders](/blog/paper-reading/ai-interpretability/universal-sparse-autoencoders-interpretable-cross-model-concept-alignment), [Archetypal SAE](/blog/paper-reading/ai-interpretability/archetypal-sae-adaptive-and-stable-dictionary-learning-for-concept-extraction), [SAEs do not find canonical units of analysis](/blog/paper-reading/ai-interpretability/sparse-autoencoders-do-not-find-canonical-units-of-analysis), [The Platonic representation hypothesis](/blog/paper-reading/ai-interpretability/position-the-platonic-representation-hypothesis).
