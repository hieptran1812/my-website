---
title: "Hierarchical Concept Geometry Emerges from Word Co-occurrence: Why Taxonomies Fall Out of the Spectrum"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How Nava and Wyart derive coarse-to-fine hierarchical geometry from one assumption about co-occurrence and tree distance, prove it with a Haar basis on trees, and find the same signature in word2vec and Gemma 2B."
tags: ["paper-reading", "interpretability", "representation-geometry", "hierarchical-concepts", "wordnet", "word2vec", "spectral-analysis", "linear-representation-hypothesis", "gemma", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Hierarchical Concept Geometry in Language Models Emerges from Word Co-occurrence"
  authors: "Andres Nava, Matthieu Wyart"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2605.23821"
---

> [!tldr]
> - **Claim.** The "is-a" hierarchy that interpretability work finds inside language model representations does not need a special mechanism. It falls out of one statistical fact: words that sit closer on the WordNet tree co-occur more often in text.
> - **Mechanism.** If normalized co-occurrence depends only on tree distance and decays with it, then the embedding Gram matrix has eigenvectors shaped like Haar wavelets on the tree. The top ones split the broad branches, and later ones split finer branches.
> - **Proof tool.** A symmetry argument turns the matrix block diagonal, and Cauchy interlacing orders the blocks from coarse to fine.
> - **Most surprising result.** The same coarse-to-fine signature shows up in whitened Gemma 2B unembeddings. A pure co-occurrence model also reproduces the near-orthogonal parent and child concept vectors that Park et al. read as evidence of a functional design.
> - **Where it is thin.** The theory covers word2vec-style embeddings on perfect binary subtrees. LLM evidence is correlational, internal-layer alignment is much weaker, and only 21 roots support the main depth-3 test.

![Figure 1 from Nava and Wyart (2026): (a) an organism taxonomy from WordNet, (b) mean normalized co-occurrence falling with hierarchy distance, (c) nodes projected onto the principal components the theory predicts, where PC 2 splits plants from animals and a direction in the PC 3 to 4 plane splits flower from tree and bird from fish](/imgs/blogs/hierarchical-concept-geometry-in-language-representations-emerges-from-word-co-o-fig1.webp)

Panel (b) is the single assumption, and panel (c) is the geometry it predicts. The rest of this post builds the bridge, using a seven-word toy tree you can check by hand.

## The question: where does "is-a" geometry come from?

An owl is a bird, a bird is an animal, an animal is an organism. Several groups have found this hypernymy written into model geometry: linear maps predict a hypernym's vector from its hyponym's, in skip-gram embeddings and in LLM hidden states.

The most influential reading of this comes from Park et al., which I covered in [the geometry of categorical and hierarchical concepts](/blog/paper-reading/ai-interpretability/the-geometry-of-categorical-and-hierarchical-concepts-in-large-language-models). Their account is functional. Under the [linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis), a concept vector is meaningful because of what it lets you do: steering from bird toward fish should change which animal is represented without changing whether it is an animal. That desideratum forces a neat geometry. The child vector equals the parent vector plus an innovation orthogonal to the parent.

Nava and Wyart ask a blunter question. Do we need the functional story at all? Word embeddings are, to a good approximation, spectral factorizations of co-occurrence statistics. If the hierarchy is already present in how often words appear together, the geometry might be a side effect of the statistics, with no design pressure required.

The spectral story is also more predictive: it says which principal component splits which branch, in what order, and that plain word2vec should show it too.

## Contributions

1. **A distributional model of hypernymy.** Normalized co-occurrence is a positive, decreasing function of WordNet tree distance, verified on Wikipedia.
2. **Hierarchy-aligned eigenvectors (Theorem 1).** Every eigenvector lives in a depth-only "scaling" subspace or in one node's "split" subspace.
3. **Coarse-to-fine ordering (Theorem 2).** By Cauchy interlacing, the root split comes first and finer splits follow.
4. **Empirical alignment.** Top eigenspaces of word2vec and Gemma 2B Gram matrices match the theory well above shuffled baselines.
5. **Park et al. revisited.** A pure co-occurrence embedding reproduces their near-orthogonal parent and child innovations.

## Method

The argument has four links. Embeddings come from a co-occurrence matrix. That matrix depends only on tree distance. Distance-only matrices on a tree have a fixed block structure. The blocks are ordered coarse to fine.

### Step 1: word2vec is a spectral decomposition of co-occurrence

**Problem.** To predict embedding geometry from data statistics, you need a closed-form link between the two. Training dynamics are messy, so the authors lean on a known simplification.

**Analogy.** PCA on a covariance matrix, where the "covariance" is normalized co-occurrence.

**Mechanism and math.** Let $P_{ij}$ be the probability that words $i$ and $j$ appear in the same context window, and $P_i$ the unigram probability of word $i$. The normalized co-occurrence matrix, from Karkada et al.'s quadratic approximation of skip-gram, is

$$
M^\star_{ij} \;=\; \frac{P_{ij} - P_i P_j}{\tfrac{1}{2}\left(P_{ij} + P_i P_j\right)} \;\approx\; \log \frac{P_{ij}}{P_i P_j}.
$$

The right side is pointwise mutual information (PMI), and the approximation holds when the ratio $P_{ij}/(P_i P_j)$ is near one. Positive entries mean "these words co-occur more than chance".

Write the eigendecomposition $M^\star = \Phi \Lambda^\star \Phi^\top$, with eigenvalues $\lambda^\star_1 \ge \lambda^\star_2 \ge \dots$ and unit eigenvectors $\phi_1, \phi_2, \dots$ as the columns of $\Phi$. A $d$-dimensional embedding keeps the top $d$ modes:

$$
W^{(d)}_{i\mu} \;=\; \Phi^{(d)}_{i\mu}\,\sqrt{\Lambda^{\star(d)}_{\mu\mu}}, \qquad \mu = 1,\dots,d.
$$

Here $W^{(d)}$ is a $|S| \times d$ matrix, one row per word in the vocabulary $S$. The Gram matrix $W W^\top$ then equals $M^\star$ restricted to its top modes. So **the principal axes of the embedding cloud are the eigenvectors of $M^\star$**, and the variance along each axis is its eigenvalue.

**When it fails.** $M^\star$ is not guaranteed positive semidefinite. The paper keeps only positive eigenvalues and shows in an appendix that the distance-decay law survives that truncation. The approximation also ignores optimization details of real word2vec training.

### Step 2: co-occurrence decays with distance on the tree

**Problem.** $M^\star$ is a huge matrix with idiosyncratic entries. To say anything general, you need structure.

**Analogy.** Siblings meet often, second cousins rarely.

**Mechanism and math.** Assumption 3.1 says that, after dividing out unigram frequency, co-occurrence depends on WordNet distance $\mathrm{dist}(i,j)$ plus noise:

$$
P_{ij} \;=\; P_i P_j \left[\,\tilde{C}\big(\mathrm{dist}(i,j)\big) + \varepsilon_{ij}\right].
$$

Here $\tilde{C}$ is some function of distance and $\varepsilon_{ij}$ is a fluctuation. Dropping $\varepsilon_{ij}$ makes $P_{ij}/(P_iP_j)$ a function of distance alone, so $M^\star_{ij} = f(\mathrm{dist}(i,j))$ for some kernel $f$. Assumption 3.2 adds that $f$ is positive and strictly decreasing.

They test this on the November 2023 English Wikipedia dump, lowercased, with a symmetric window of 16 words and weight ${16/d}$ for a pair $d$ words apart. The mean of $M^\star$ falls roughly exponentially with distance, and an exponential kernel fits it.

![Figure 2 from Nava and Wyart (2026): mean normalized co-occurrence falls monotonically and roughly exponentially with distance, on the raw WordNet graph (left) and on the contracted tree used in the experiments (right); dashed curves are exponential fits](/imgs/blogs/hierarchical-concept-geometry-in-language-representations-emerges-from-word-co-o-fig2.webp)

For the organism taxonomy the fit is $f(d) = 1.967\, e^{-1.235 d}$. That gives about 1.97 at distance 0, 0.57 at distance 1, 0.17 at distance 2, 0.05 at distance 3, and 0.01 at distance 4.

**Worked example.** Take a seven-node tree: organism at the root, plant and animal as its children, flower and tree under plant, bird and fish under animal. Bird and animal are 1 apart, bird and plant 3 apart, bird and flower 4 apart. Fill each cell with $f$ of the distance and you get the matrix below. (The toy tree and every number derived from it from here on are my own computation, using the paper's fitted kernel.)

![The 7 by 7 kernel matrix for the toy tree: dark diagonal, medium values within the plant and animal blocks, near-zero values between flower or tree and bird or fish](/imgs/blogs/hierarchical-concept-geometry-in-language-representations-emerges-from-word-co-o-1.webp)

Look at the shading before the numbers. The diagonal is darkest, each parent row is medium exactly on its own two children, and the cells linking flower or tree to bird or fish are almost white. The tree is already in the matrix. What remains is to show that eigendecomposition reads it out in a specific order.

**When it fails.** WordNet is a DAG, not a tree, so the authors convert it to a tree by picking the deepest parent and contracting through ineligible words. Polysemous words are dropped because one string would sit at two tree positions. The appendix checks that distance, not just depth of the lowest common ancestor, drives the decay: within each ancestor-depth stratum, co-occurrence still falls with distance.

### Step 3: a Haar basis on the tree makes the matrix block diagonal

**Problem.** A distance-only kernel is symmetric under certain swaps. You want a basis that respects those symmetries, so the matrix breaks into small independent pieces.

**Analogy.** Haar wavelets on a line describe a signal as a coarse average plus "left half minus right half" contrasts at every scale. The tree version does the same: an average per depth, plus "this subtree minus its sibling" contrasts.

**Mechanism and math.** For a binary tree of depth $L$, define two families of unit vectors over the nodes.

- **Scaling modes** $\phi_\ell$, for $\ell = 0, \dots, L$: constant on the nodes at depth $\ell$, zero elsewhere.
- **Wavelet modes** $\psi_{u,r}$: for an internal node $u$ whose subtree $T(u)$ has height $h(u)$, and a relative depth $r = 1, \dots, h(u)$, the vector is supported on the descendants of $u$ at relative depth $r$. It has constant magnitude, a plus sign under one child and a minus sign under the other.

On the toy tree, the leaf-level scaling mode and the root wavelet at leaf depth are

$$
\phi_{\ell=2} = \tfrac{1}{2}\left(e_{\text{flower}} + e_{\text{tree}} + e_{\text{bird}} + e_{\text{fish}}\right), \qquad
\psi_{\text{organism},2} = \tfrac{1}{2}\left(e_{\text{flower}} + e_{\text{tree}} - e_{\text{bird}} - e_{\text{fish}}\right),
$$

where $e_w$ is the indicator vector of word $w$. Collect the scaling modes into $S_{sc}$ and the wavelets of node $u$ into a split space $S_u$.

The key fact is that $M^\star$ maps each of these spaces into itself. Swapping the two children of any internal node does not change any tree distance, so it does not change $M^\star$. Apply $M^\star$ to $\psi_{u,r}$: for a node outside $T(u)$, the two child subtrees of $u$ are equally far away and contribute equal weights with opposite signs, which cancel. Inside $T(u)$, the result stays antisymmetric across the split. So in this basis $M^\star$ is block diagonal: one scaling block $A^{sc}$ of size $(L+1)\times(L+1)$, and one wavelet block $A^{(h)}$ of size $h \times h$ per internal node, shared by all subtrees of height $h$.

That is **Theorem 1**: every eigenvector can be chosen to live entirely in $S_{sc}$ or entirely in one $S_u$. A scaling eigenvector is $\sum_\ell c_{\ell,k}\,\phi_\ell$, and a split eigenvector at node $u$ is $\sum_r a^{(h)}_{r,k}\,\psi_{u,r}$.

**Worked example.** On the toy tree the seven dimensions split as 3 scaling, 2 for the root's split space, and 1 each for plant and animal. The root block, in the basis $\psi_{\text{organism},1} = (e_{\text{plant}} - e_{\text{animal}})/\sqrt{2}$ and $\psi_{\text{organism},2}$, works out to

$$
A^{(2)} = \begin{pmatrix} 1.801 & 0.741 \\ 0.741 & 2.105 \end{pmatrix}, \qquad A^{(1)} = \begin{pmatrix} 1.801 \end{pmatrix}.
$$

The top-left entry is $(1.967 + 1.967 - 2 \times 0.166)/2 = 1.801$. The plant block, with basis $(e_{\text{flower}} - e_{\text{tree}})/\sqrt{2}$, is the single number ${1.967 - 0.166 = 1.801}$. That match is not luck. It is the nesting property of the next step.

### Step 4: interlacing puts coarse splits first

**Problem.** Theorem 1 says what shape each eigenvector has, not where it lands in the spectrum. The embedding keeps the top modes, so order matters.

**Analogy.** A bigger subtree has more words reinforcing each side of its split, so its contrast carries more variance.

**Mechanism and math.** Theorem 2 makes this exact under Assumption 3.2. First, the largest eigenvalue overall is the top scaling eigenvalue $\lambda^{sc}_1$, with all coefficients $c_{\ell,1} > 0$: the first mode is a weighted average that only varies with depth. Second, each block's top eigenvector has all positive coefficients $a^{(h)}_{r,1} > 0$, so it is a clean "left subtree versus right subtree" contrast at every depth. Third, $A^{(h)}$ is exactly the upper-left $h \times h$ corner of $A^{(h+1)}$. Cauchy interlacing for principal submatrices then gives

$$
\lambda^{(h+1)}_1 \;\ge\; \lambda^{(h)}_1 \;\ge\; \lambda^{(h+1)}_2 \;\ge\; \dots \;\ge\; \lambda^{(h)}_h \;\ge\; \lambda^{(h+1)}_{h+1},
$$

where $\lambda^{(h)}_i$ is the $i$-th largest eigenvalue of $A^{(h)}$. In particular the leading split eigenvalues are monotone in subtree height, $\lambda^{(L)}_1 \ge \lambda^{(L-1)}_1 \ge \dots \ge \lambda^{(1)}_1$. The root split beats its children's splits, which beat their children's.

**Worked example.** Diagonalize the toy matrix and you get seven eigenvalues: 3.47, 2.71, 1.80, 1.80, 1.73, 1.20, 1.06. The root block $A^{(2)}$ contributes 2.71 and 1.20, the two one-by-one blocks contribute 1.80 each, and the scaling block contributes 3.47, 1.73 and 1.06. Interlacing holds: ${2.71 \ge 1.80 \ge 1.20}$.

![Spectrum of the toy kernel: bar heights are the seven eigenvalues, and under each bar a small tree glyph shows the sign pattern of its eigenvector, from the all-positive scaling mode to the plant versus animal split to the degenerate pair of child splits](/imgs/blogs/hierarchical-concept-geometry-in-language-representations-emerges-from-word-co-o-2.webp)

Read the glyphs left to right. Mode 1 is all one sign. Mode 2 is zero at the root, negative on the plant side, positive on the animal side. Modes 3 and 4 tie at 1.80 and touch only the leaves. This is the "hierarchical splitting geometry" in the title: the spectrum walks down the tree.

**Degeneracy.** Subtrees of equal height have identical blocks, so their eigenvalues tie exactly. Any rotation inside that eigenspace is an equally valid eigenvector. My numerical solver actually returned modes 3 and 4 as mixtures (one is mostly flower versus tree with a little bird versus fish). The paper handles this by comparing subspaces rather than single eigenvectors, and by picking one representative direction for plots.

**Noise.** Real co-occurrence carries the $\varepsilon_{ij}$ term. By standard perturbation theory, small noise lifts the exact ties and mixes nearly degenerate directions, but it cannot reorder a spectrum whose gaps are larger than the noise. This is why the experiments measure eigenspace overlap, a quantity that tolerates rotation inside a block.

Projecting each word onto mode 2 and onto one direction inside the degenerate plane gives the picture the paper draws in Figure 1(c).

![Toy words projected onto PC 2 and one direction in the degenerate PC 3 to 4 plane: plant-side words sit left, animal-side words right, and the second axis splits flower from tree and bird from fish](/imgs/blogs/hierarchical-concept-geometry-in-language-representations-emerges-from-word-co-o-3.webp)

The sign of the first coordinate tells you the branch. The sign of the second tells you the child within the branch. Note that no orthogonality was imposed anywhere: the eigenvectors are orthogonal because $M^\star$ is symmetric, and they line up with the tree because $M^\star$ inherits the tree's symmetries.

The pipeline in NumPy, for any tree given as a distance matrix:

```python
import numpy as np

def tree_spectrum(D, alpha=1.967, beta=1.235, d=None):
    """D: (n, n) matrix of tree distances. Returns eigenvalues and embedding."""
    M = alpha * np.exp(-beta * D)            # M*_ij = f(dist(i, j))
    lam, Phi = np.linalg.eigh(M)
    order = np.argsort(-lam)
    lam, Phi = lam[order], Phi[:, order]
    keep = lam > 0 if d is None else slice(0, d)
    W = Phi[:, keep] * np.sqrt(lam[keep])    # rows = word vectors, W W^T = M
    return lam, W

def topk_alignment(G_emp, G_th, k):
    """g(k) = ||U_k^T V_k||_F^2 / k, overlap of the two top-k eigenspaces."""
    U = np.linalg.eigh(G_emp)[1][:, ::-1][:, :k]
    V = np.linalg.eigh(G_th)[1][:, ::-1][:, :k]
    return np.linalg.norm(U.T @ V) ** 2 / k
```

## Experiments and results

**Setup.** The vocabulary is WordNet nouns that also exist as a single Gemma token and are not polysemous within the candidate set. The word2vec embedding keeps the top $d = 2048$ positive eigenmodes of $M^\star$, chosen to match Gemma's width. The LLM is `google/gemma-2b` (2B parameters, trained on 3T tokens, 256,128-token vocabulary), using unembedding vectors after centering and whitening over the full vocabulary, $\tilde{v}_i = \Sigma^{-1/2}(v_i - \mu)$. Everything ran on an Apple M4 CPU with about 20 GB of RAM. Building the Wikipedia co-occurrence counts took roughly 48 hours.

The main test samples perfect binary subtrees of depth $L = 3$, so 15 nodes each, uniformly over valid tree structures via dynamic-programming counts. Each root uses at most 5,000 sampled trees.

**First, the organism example.** Figure 3 puts the theoretical Gram matrix next to the word2vec and Gemma ones, along with the top eigenvectors colored by sign.

![Figure 3 from Nava and Wyart (2026): Gram matrices for the organism taxonomy from the fitted kernel (top), word2vec (middle) and Gemma 2B (bottom), with the top eigenvectors painted on the tree; the first mode is nearly constant, the second splits animals from plants, and later modes split finer branches](/imgs/blogs/hierarchical-concept-geometry-in-language-representations-emerges-from-word-co-o-fig3.webp)

The match is striking for Gemma, which never saw this kernel: its eigenvector 2 colors animals one way and plants the other.

**Then the systematic test.** The metric is top-$k$ eigenspace alignment between an empirical Gram matrix and the theoretical one:

$$
g(k) \;=\; \frac{1}{k}\,\big\lVert U_k^\top V_k \big\rVert_F^2,
\qquad
\text{Alignment Area} \;=\; \sum_{k=1}^{15} \left( g(k) - \frac{k}{15} \right).
$$

Here $U_k$ and $V_k$ hold the top $k$ eigenvectors of the empirical and theoretical Gram matrices, and $\lVert\cdot\rVert_F$ is the Frobenius norm. $g(k)$ is 1 when the two $k$-dimensional subspaces coincide. A random $k$-dimensional subspace of a 15-dimensional space overlaps by $k/15$ on average, so the area measures how far the curve sits above chance. The shuffled-label baseline permutes which word gets which vector, keeping the spectrum but destroying the tree correspondence.

![Figure 4 from Nava and Wyart (2026): top-k eigenspace alignment for organism-rooted (a) and cognition-rooted (b) trees, and (c) the alignment area across all eligible roots; word2vec and Gemma both sit well above the shuffled baselines](/imgs/blogs/hierarchical-concept-geometry-in-language-representations-emerges-from-word-co-o-fig4.webp)

The paper reports these results as curves rather than a numeric table, so the summary below is qualitative and follows the authors' own wording.

| Test | Representation | Baseline | Result reported |
| --- | --- | --- | --- |
| Top-k alignment, organism roots, L = 3 | word2vec | global label shuffle | substantially above baseline |
| Top-k alignment, organism and cognition roots | Gemma 2B whitened unembeddings | global label shuffle | substantially above baseline |
| Alignment area, all 21 eligible roots at L = 3 | both | global label shuffle | consistently above null |
| Alignment area, 144 eligible roots at L = 2 | both | within-tree shuffle | above for most roots |
| Power-law kernel $f(d) = 1.967(1+d)^{-2.153}$ | both | global and within-tree shuffle | still above both |
| Centered, unwhitened Gemma unembeddings | Gemma 2B | both shuffles | substantially above |
| Middle-layer residual stream (Gemma layer 9, Llama-3.2-1B layer 8) | internal activations | both shuffles | above, but much weaker |

The within-tree shuffle is the stricter control. It keeps the exact 15 vectors of each sampled tree and only scrambles their positions, so it rules out "these words just have similar norms or a shared direction" as the source of alignment.

### Revisiting Park et al.'s orthogonality

**Problem.** Park et al.'s signature test is the cosine between a parent concept vector $\bar{\ell}_p$ and the child's innovation $\bar{\ell}_w - \bar{\ell}_p$. If concept directions are designed for clean steering, this cosine should sit near zero for true parent and child pairs.

**Mechanism.** Concept vectors follow Park et al.'s estimator. For each concept $w$, take 70% of its descendant tokens, compute their mean $\mu_w$ and a Ledoit-Wolf shrunk covariance $\Sigma_w$, and set $\tilde{g}_w = \Sigma_w^{\dagger}\mu_w / \lVert \Sigma_w^{\dagger}\mu_w \rVert$ and $\bar{\ell}_w = (\tilde{g}_w^\top \mu_w)\,\tilde{g}_w$. In the isotropic case this is just the mean of the descendants. The authors run the identical estimator on Gemma and on synthetic embeddings built from the fitted kernel alone.

![Figure 5 from Nava and Wyart (2026): cosine between parent vector and parent-to-child innovation for Gemma 2B (left) and synthetic co-occurrence embeddings (right); true pairs cluster near zero, shuffled parents are displaced](/imgs/blogs/hierarchical-concept-geometry-in-language-representations-emerges-from-word-co-o-fig5.webp)

Both panels show the same thing. True pairs concentrate near zero, close to orthogonal but not exactly, even in the noiseless synthetic case. Shuffled parents are pushed well away. The synthetic panel contains no functional pressure at all, only a decaying kernel on a tree.

**Worked example.** On the toy tree I used the isotropic estimator, so a concept vector is the mean of the node and its descendants' embedding rows. For bird under animal, the cosine is $-0.04$, about 92 degrees. For plant under organism it is $-0.02$. Pair bird with the wrong parent, plant, and the cosine drops to $-0.56$, about 124 degrees.

![Two vector sketches from the toy tree: on the left the animal vector and the bird innovation meet at about 92 degrees; on the right the plant vector and the same innovation meet at about 124 degrees](/imgs/blogs/hierarchical-concept-geometry-in-language-representations-emerges-from-word-co-o-4.webp)

Why does a kernel produce near-orthogonality? The parent's mean vector is dominated by the scaling mode and the split modes above the parent. The child's innovation lives mostly in the split space of the parent node, which is orthogonal to those by Theorem 1. The leftover overlap comes from the scaling component, which differs slightly between depths, and that is the small negative cosine. This is my reading of the mechanism. The paper states the result and leaves the explanation at "the same spectral structure".

**What is load-bearing and might not transfer.** Restricting to non-polysemous single-token words is exactly the regime where a static unembedding is a fair stand-in for a concept. Perfect binary subtrees make the theory exact, while real taxonomies branch unevenly.

## Critique

**What is strong.** The paper turns a qualitative story into a falsifiable spectral prediction with a clean proof. The block-diagonal argument is short and the interlacing step is elegant. The baselines are well chosen, especially the within-tree shuffle. It is honest about compute, which is a laptop CPU, and the result is easy to reproduce. It also fits a broader program: discrete attributes give parallelograms, continuous attributes give circles and maps, and now hierarchical attributes give wavelet splits, all from "similar words co-occur".

**What is weak.**

- The LLM result is correlational. Gemma's unembeddings match the kernel's eigenspaces, but nothing shows that co-occurrence statistics *cause* this in a transformer. An LLM trained on text inherits co-occurrence implicitly, so both stories predict a match.
- Internal-layer alignment is "much weaker", and the only internal prompts are bare title-cased words at the middle layer. That is where interpretability lives, and it is the weakest evidence.
- Only 21 roots support the depth-3 test. The L = 2 sweep widens to 144 roots, but small trees are easier to align by chance, so the stricter test carries less breadth.
- The kernel is fitted on the same corpus statistics that build the word2vec embeddings, so the word2vec half is close to self-consistency. The Gemma half is the real test.

**Missing ablations.** A non-hierarchical control with the same kernel shape would help, for example a random tree with matched depth and size, to show that alignment depends on WordNet structure rather than on generic decay. A transformer trained from scratch on synthetic text whose co-occurrence follows a known tree would close the causal gap.

**On the Park et al. reinterpretation.** Convincing as an existence proof that near-orthogonality does not imply a functional mechanism, but it does not refute one. Both can hold at once.

**What would change my mind:** if a transformer trained on synthetic text with tree-structured co-occurrence failed to develop coarse-to-fine splits, or if Gemma's alignment survived after an intervention that flattens hypernym co-occurrence in the training data, the distributional account would lose its claim to be the cause.

## What I'd build with this

These are my extrapolations, not the paper's claims.

- **A data-to-geometry predictor.** Merullo et al. tied [linear relational structure to pretraining frequency](/blog/paper-reading/ai-interpretability/on-linear-representations-and-pretraining-data-frequency-in-language-models). Combining that with this kernel could predict, before training, which taxonomies a model will represent cleanly and which will blur.
- **SAE feature trees from the spectrum.** Hierarchical SAEs, such as [Matryoshka SAEs](/blog/paper-reading/ai-interpretability/learning-multi-level-features-with-matryoshka-sparse-autoencoders), learn coarse and fine features. The wavelet basis gives a ground-truth target for checking whether their parent and child latents match the predicted splits.
- **Context and polysemy.** Track how contextual activations for "bass" move between the fish and music subtrees across a sentence.

## References

- Andres Nava and Matthieu Wyart. *Hierarchical Concept Geometry in Language Models Emerges from Word Co-occurrence.* NeurIPS 2026. [arXiv:2605.23821](https://arxiv.org/abs/2605.23821), [NeurIPS poster page](https://neurips.cc/virtual/2026/poster/151722). Code is announced but not yet released.
- Kiho Park et al. *The Geometry of Categorical and Hierarchical Concepts in Large Language Models.* My analysis: [the geometry of categorical and hierarchical concepts](/blog/paper-reading/ai-interpretability/the-geometry-of-categorical-and-hierarchical-concepts-in-large-language-models).
- Background on the hypothesis this paper refines: [the linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis).
- A related data-statistics account of linear structure: [on linear representations and pretraining data frequency](/blog/paper-reading/ai-interpretability/on-linear-representations-and-pretraining-data-frequency-in-language-models).
- Omer Levy and Yoav Goldberg (2014). Neural word embedding as implicit matrix factorization. The skip-gram and PMI link used in Step 1.
