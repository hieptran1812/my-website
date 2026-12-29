---
title: "Concept Frustration: When a Hidden Concept Makes Your Known Concepts Contradict Each Other"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Parisini et al. detect a missing concept in a concept bottleneck model by looking for frustrated triangles between supervised concepts and SAE directions, why the test only works in a task-aligned Fisher geometry, and what a closed-form Bayes accuracy says about the cost of an incomplete ontology."
tags: ["paper-reading", "ai-interpretability", "concept-frustration", "concept-bottleneck-models", "sparse-autoencoders", "fisher-information", "representation-geometry", "spin-glass", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Concept frustration: Aligning human concepts and machine representations"
  authors: "Enrico Parisini, Christopher J. Soelistyo, Ahab Isaac, Alessandro Barp, Christopher R. S. Banerji"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2603.29654"
---

> [!tldr]
> - **What it claims.** When a task depends on a concept that humans left out of their concept list, that hidden concept can force the known concepts into relationships that contradict what humans expect. The paper calls this **concept frustration** and gives a test for it: compare supervised concept directions from a concept bottleneck model (CBM) with unsupervised directions from a sparse autoencoder (SAE), and look for triangles whose signs cannot all be satisfied.
> - **The key move.** The comparison has to happen in a **task-aligned geometry** built from the Fisher information of a black-box classifier, not in plain Euclidean space. In every experiment, the Fisher score separates frustrated from unfrustrated settings and the Euclidean score mostly does not.
> - **The theory.** In a linear-Gaussian model, the best accuracy any concept-only classifier can reach has a closed form that splits into known-known, known-unknown and unknown-unknown terms.
> - **Where it is thin.** The real-world evidence is two small tasks with three concepts each, 10 folds, and p = 0.0488 in both. The synthetic tables also show that most of the CBM accuracy loss comes from known and unknown concepts being coupled at all, not from frustration specifically.

I read the arXiv version (2603.29654v1); I found no separate NeurIPS camera-ready PDF, so every number below comes from the arXiv text and its supplementary tables.

## The problem: a bottleneck that is only as good as its concept list

A **concept bottleneck model** forces a network to predict a short list of human-named concepts first (say "white upperparts" and "gull-like shape" for a bird photo), and then predict the label only from those concepts. The appeal is that every prediction is explained in words a domain expert already uses. The cost is that if the task needs information that is not on the list, the model either loses accuracy or quietly smuggles the missing signal through the concepts it does have.

Improving the concept list needs a diagnostic that says "your ontology is missing something, and roughly where." Earlier work compared CBM concepts and SAE features by Euclidean alignment, assuming independent concepts. This paper argues the useful signal is not a missing direction sitting off on its own. It is a contradiction among the directions you already have.

## The flatworld thought experiment

The paper opens with a flatworlder who navigates using two trusted concepts: distance to the North Pole and distance to the South Pole. On a flat map these oppose each other. Walk toward one pole and you walk away from the other, so the two distances are negatively correlated.

Now let the traveller dive into the ocean on a round Earth. Moving toward the core shrinks both distances at once. A third concept, **depth**, is positively related to "closer to the North Pole" and also to "closer to the South Pole", while those two remain opposed to each other. The flatworlder's picture cannot hold all three relationships at the same time. The hidden concept is what the authors call frustrating: it is predictive, it is missing, and it breaks the semantics of the concepts you kept.

![Figure 1 from Parisini et al. (2026): on a flat world the two pole distances are anti-correlated; a hidden depth concept on a curved Earth makes both shrink together, frustrating the known relationship](/imgs/blogs/concept-frustration-aligning-human-concepts-and-machine-representations-fig1.webp)

The analogy separates two kinds of missing concept. An independent one (on a cylinder, depth does not change planar distances) costs accuracy but leaves the known concepts intact. A frustrating one changes how the known concepts relate.

## Three models on one embedding

Everything in the paper sits on top of a frozen feature extractor $f$ that maps an input $x$ to an activation vector $a = f(x) \in \mathbb{R}^r$. For language this is DeBERTa-v3-base ($r = 768$); for vision it is CLIP ViT-B/16 ($r = 512$); in the synthetic studies it is a random linear embedding with $r = 64$. Three models are trained on the same activations:

| Model | What it learns | What it hands to the frustration test |
| --- | --- | --- |
| Black box | One hidden ReLU layer of width 128, sigmoid output, estimates $p(y \mid a)$ | The task geometry (a Fisher metric) |
| Sparse autoencoder | $s(a) = \text{ReLU}(W a + b)$ with a linear decoder $D$ | Unsupervised directions: rows $d_j$ of $D$ |
| Concept bottleneck | Linear concept map $\hat c = Q a$ plus a linear task head, trained jointly | Supervised directions: rows $q_i$ of $Q$ |

The CBM rows $q_i$ say where each human concept lives in activation space; the SAE rows $d_j$ are what the space offers without labels. The method compares those two sets of vectors.

## Technique 1: a geometry that knows about the task

**The problem.** The obvious comparison is cosine similarity, $q_i^\top d_j$ divided by the norms. But most of an embedding is irrelevant to any single task. Two directions can look aligned because they share a large component that the classifier ignores, or look orthogonal because their shared component is small in raw length but carries all the predictive weight.

**The analogy.** Measure a map in travel time rather than kilometres. The Fisher metric re-measures activation space in units of how much moving in a direction changes the model's prediction.

**The mechanism.** For the binary black box, the Fisher information metric at a point $a$ is

$$
F_A(a) = \mathbb{E}_{y \sim p(y \mid a)}\!\left[ \nabla_a \log p(y \mid a)\, \nabla_a \log p(y \mid a)^\top \right].
$$

Theorem 1 shows that for a one-hidden-layer network with sigmoid output this collapses to a closed form:

$$
F_A(a) = p(a)\,\big(1 - p(a)\big)\; g(a)\, g(a)^\top, \qquad g(a) = \nabla_a l(a) = W_H^\top\big(m(a) \odot w_l\big).
$$

Here $p(a) = \sigma(l(a))$ is the predicted probability of class 1, $l(a)$ is the logit, $W_H$ is the hidden-layer weight matrix, $w_l$ the output weights, $m(a)$ the 0/1 mask of which ReLUs are active, and $\odot$ the elementwise product. The proof is three lines: the gradient of the Bernoulli log-likelihood is $(y - \sigma(l))\nabla_a l$, and the expected square of $(y - \sigma(l))$ is the Bernoulli variance $p(1-p)$.

Two things follow. At any single point the metric has rank one: it only sees the direction of the logit gradient. And it vanishes wherever the model is confident, because $p(1-p)$ goes to zero. So the authors average over training points near the decision boundary:

$$
\bar F_A = \frac{1}{|A_{\text{ave}}|} \sum_{a \in A_{\text{ave}}} p(a)\big(1-p(a)\big)\, g(a)\, g(a)^\top, \qquad A_{\text{ave}} = \{a : p(a) \in [p_{\text{low}}, p_{\text{high}}]\}.
$$

The window used everywhere is $[0.2, 0.8]$, chosen because it gave the strongest effect on the flatworld task; the supplementary sweep over five windows shows the direction holds for all of them. Because the ReLU mask $m(a)$ changes from point to point, different points contribute different gradient directions, and the average $\bar F_A$ has rank above one. The task-aligned inner product is then $\langle q_i, d_j \rangle_{F} = q_i^\top \bar F_A\, d_j$.

**When it fails.** My observation, not the paper's: if $\bar F_A$ were exactly rank one, every task-aligned cosine would be $\pm 1$ and the frustration test below could never fire, since each product's sign would equal the sign of the pair it is compared against. A purely linear probe would make the geometry degenerate.

## Technique 2: frustrated triangles, borrowed from spin glasses

**The problem.** Given the vectors, what pattern counts as "a hidden concept is distorting my known concepts"?

**The analogy.** In a spin system, three magnets on a triangle each want to align or anti-align with their neighbours. If two pairs want to align and the third wants to anti-align, no arrangement satisfies all three bonds. Physicists call that triangle frustrated, and the condition is that the product of the three coupling signs is negative.

![Redrawn: a frustrated triplet. The two known concepts oppose each other while the SAE direction agrees with both, so the product of the three signs is negative](/imgs/blogs/concept-frustration-aligning-human-concepts-and-machine-representations-1.webp)

**The mechanism.** Define two cosine matrices in the task geometry, one between known and unsupervised concepts and one among known concepts:

$$
S^{F}_{ij} = \frac{q_i^\top \bar F_A\, d_j}{\lVert q_i \rVert_{F}\, \lVert d_j \rVert_{F}}, \qquad Z^{F}_{rl} = \frac{q_r^\top \bar F_A\, q_l}{\lVert q_r \rVert_{F}\, \lVert q_l \rVert_{F}}, \qquad \lVert v \rVert_F = \sqrt{v^\top \bar F_A v}.
$$

A triplet of two known concepts $r, l$ and one SAE direction $j$ is **frustrated** when

$$
\operatorname{sign}\!\big(Z^{F}_{rl}\big) \neq \operatorname{sign}\!\big(S^{F}_{rj}\, S^{F}_{lj}\big).
$$

In words: the SAE direction "votes" that $r$ and $l$ should move together (or apart), and that vote contradicts how $r$ and $l$ actually relate. For each known pair the paper picks the SAE direction with the largest product $S_{rj} S_{lj}$ among the frustrating ones and calls that value the pairwise frustration $\text{Frust}(r,l)$, or zero if no SAE direction frustrates the pair. The global score $\gamma^{F}$ averages that over all known pairs, so it lives in $[0, 1]$. Swap $\bar F_A$ for the identity and you get the Euclidean version $\gamma^{E}$.

**A worked example (author-computed).** Take three vectors in 2D: $q_1 = (-2, -1)$, $q_2 = (1, 3)$, $d = (-1, 3)$. Suppose the task gradient points along the horizontal axis, so the averaged metric is $\bar F_A = \text{diag}(1, 0.2)$, meaning vertical movement counts one fifth as much.

| Pair | Euclidean cosine | Task-aligned cosine |
| --- | --- | --- |
| $q_1$ with $q_2$ | $-0.71$ | $-0.76$ |
| $q_1$ with $d$ | $-0.14$ | $+0.41$ |
| $q_2$ with $d$ | $+0.80$ | $+0.29$ |
| Product of the two $d$ cosines | negative | positive |
| Verdict | consistent | frustrated |

To check one cell: $q_1^\top \bar F_A d = (-2)(-1)(1) + (-1)(3)(0.2) = 2 - 0.6 = 1.4$, and the two task norms are $\sqrt{4.2}$ and $\sqrt{2.8}$, so the cosine is ${1.4} / 3.43 \approx 0.41$. In raw space $q_1$ and $d$ looked slightly opposed because of their vertical parts. Once the vertical axis is discounted, $d$ agrees with both known concepts, which still oppose each other. The contradiction was there all along; Euclidean geometry diluted it with task-irrelevant length.

![Redrawn: the same three vectors under Euclidean and task-aligned geometry. Discounting the task-irrelevant axis flips one cosine and exposes the frustrated triangle](/imgs/blogs/concept-frustration-aligning-human-concepts-and-machine-representations-2.webp)

**When it fails.** The score is a max over a few hundred noisy cosines, so some direction will frustrate some pair by chance. With no null distribution reported (say, SAEs trained on shuffled data), absolute $\gamma^F$ values are hard to read; only paired comparisons carry meaning.

## The flatworld experiment, run for real

In the treasure-hunter task, a 3D location comes from a solid ball (round world) or a stack of disks (flat world). The known concepts are surface-parallel pole distances, depth is hidden, and a random Gaussian map plus noise turns the three into a 64-dimensional activation. The label is whether the treasure lies within radius 0.75 of a point on the equator (8,000 samples, 50 repetitions). On the round world depth is negatively correlated with both distances, which oppose each other: a frustrated sign pattern. On the flat world depth is independent.

![Figure 3 from Parisini et al. (2026): the treasure-hunter task on a flat and a round Earth, with Fisher and Euclidean global frustration across 50 simulations](/imgs/blogs/concept-frustration-aligning-human-concepts-and-machine-representations-fig3.webp)

| Metric (mean over 50 runs) | Flat world | Round world | Paired Wilcoxon p |
| --- | --- | --- | --- |
| Black-box accuracy | 0.876 | 0.894 | below ${10}^{-4}$ |
| CBM accuracy | 0.811 | 0.824 | 0.0039 |
| Fisher frustration $\gamma^F$ | 0.126 | 0.198 | 0.0059 |
| Euclidean frustration $\gamma^E$ | 0.0485 | 0.0447 | 0.118 |

The Fisher score rises on the round world and the Euclidean score does not: the central claim in its cleanest form. Notice the CBM is slightly *better* on the round world, so this task supports the detection claim and says nothing about the performance claim.

## Technique 3: a synthetic generator with a frustration dial

To study frustration in controlled conditions, the paper samples a concept vector $\chi = (\chi_k, \chi_u)$, known and unknown parts, from a zero-mean Gaussian with block covariance:

$$
B(\alpha) = \begin{pmatrix} B_{kk} & B_{ku}(\alpha) \\ B_{ku}(\alpha)^\top & B_{\text{temp}} + B_{ku}(\alpha)^\top B_{kk}^{-1} B_{ku}(\alpha) \end{pmatrix}.
$$

$B_{kk}$ is the fixed covariance among the known concepts, $B_{ku}(\alpha)$ couples known to unknown, and $B_{\text{temp}}$ is the part of the unknown concepts that is not explained by the known ones. The lower-right block makes the Schur complement equal $B_{\text{temp}}$, so the matrix stays positive definite and the known-concept marginal never changes.

The dial is $\alpha \in [-1, 1]$. Each unknown concept is assigned to one known pair $(i, j)$ and given two nonzero couplings: $b_{ij}|\alpha|$ to concept $i$ and $-\operatorname{sign}(\alpha)\,|b_{ij}|\,|\alpha|$ to concept $j$. At $\alpha = 0$ the blocks decouple. For $\alpha \lt 0$ the unknown reinforces the known correlation ("consistent"); for $\alpha > 0$ it opposes it ("frustrated"). The label is $y = \mathbb{1}\{\psi_k^\top \chi_k + \psi_u^\top \chi_u + \eta > 0\}$, and a second dial $\omega$ shifts task weight toward the unknown concepts. The sweep (50 concepts, 10 to 40 known, five $\omega$ values, three $\alpha$ values) gives 60 regimes times 10 seeds: 600 datasets.

## Technique 4: the closed-form ceiling for any concept-only model

**The problem.** If a CBM does worse under frustration, is that a training failure or a hard limit? Theorem 2 answers by computing the best accuracy any classifier could reach if it only sees the known concepts.

**The mechanism.** Because everything is jointly Gaussian, the task score given the known concepts is itself Gaussian. Its mean is $\phi(\alpha)^\top \chi_k$ with

$$
\phi(\alpha) = \psi_k + B_{kk}^{-1} B_{ku}(\alpha)\, \psi_u,
$$

and its variance is $\psi_u^\top B_{\text{temp}}\, \psi_u + \sigma_y^2$, which does not depend on $\alpha$. The Bayes rule is to predict 1 when $\phi^\top \chi_k > 0$, and its accuracy is the probability that a Gaussian signal and signal-plus-noise share a sign:

$$
\text{Acc}_{\text{CBM}}(\alpha) = \frac{1}{2} + \frac{1}{\pi} \arctan \sqrt{\frac{\phi(\alpha)^\top B_{kk}\, \phi(\alpha)}{\psi_u^\top B_{\text{temp}}\, \psi_u + \sigma_y^2}}.
$$

Here $\psi_k$ and $\psi_u$ are the task weights on known and unknown concepts and $\sigma_y^2$ is label noise. The numerator expands into three pieces: $T_1 = \psi_k^\top B_{kk} \psi_k$ (signal in the known concepts alone), ${2}T_2 = {2}\psi_k^\top B_{ku} \psi_u$ (whether the unknown signal leaking into the known concepts points the same way as the known signal), and $T_3$ (how much unknown signal is linearly recoverable from the known concepts). The denominator holds $T_4 = \psi_u^\top B_{\text{temp}} \psi_u$, the unknown signal that no concept-only model can ever see. The paper's shorthand: $T_1$ is known-knowns, $T_2$ and $T_3$ are known-unknowns, $T_4$ is unknown-unknowns.

**A worked micro-example (author-computed).** Shrink everything to one known and one unknown concept, all weights and variances equal to 1, and a coupling $m$ between them. Then $\phi = 1 + m$, the numerator is $(1+m)^2$, the denominator is 2, and the accuracy is $\tfrac12 + \tfrac1\pi \arctan\big(|1+m| / \sqrt{2}\big)$.

| Coupling $m$ | $\phi$ | Concept-only Bayes accuracy |
| --- | --- | --- |
| $-1$ | 0 | 0.50 |
| $-0.5$ | 0.5 | 0.61 |
| 0 | 1 | 0.70 |
| $+0.5$ | 1.5 | 0.76 |
| $+1$ | 2 | 0.80 |

At $m = -1$ the part of the unknown concept that leaks into the known concept exactly cancels the known concept's own contribution, and the best possible concept-only model is a coin flip, even though a black box seeing everything would do fine. This is $T_2$ at work: the sign of the cross term relative to the known signal decides whether the hidden concept helps or hurts. With one known concept there is no triangle, so this toy shows the accuracy mechanism, not frustration itself.

![Redrawn: concept-only Bayes accuracy as the coupling between a known and an unknown concept varies, in the one-plus-one toy case of Theorem 2 (author-computed)](/imgs/blogs/concept-frustration-aligning-human-concepts-and-machine-representations-3.webp)

**When it fails.** The decomposition is exact only for linear-Gaussian concepts and a linear task. Real concepts like "solid wing pattern" are binary attributes, and the real tasks are not linear in them.

## Synthetic results: accuracy, interpretability and detection

![Figure 4 from Parisini et al. (2026): black-box accuracy, CBM accuracy, concept MSE and semantic fidelity across the three coupling regimes, 600 synthetic datasets](/imgs/blogs/concept-frustration-aligning-human-concepts-and-machine-representations-fig4.webp)

The headline from 600 datasets: the black box is flat across regimes, while the CBM gets worse in accuracy, in concept error, and in **semantic fidelity** $\beta$, defined as the relative Frobenius distance between the covariance of the predicted concepts and the true known-concept covariance:

$$
\beta = \frac{\lVert \operatorname{Cov}(\hat c_{\text{known}}) - B_{\text{known}} \rVert_{\text{Frob}}}{\lVert B_{\text{known}} \rVert_{\text{Frob}}}.
$$

A large $\beta$ means the learned concepts no longer relate to each other the way the real ones do: the relationship has been bent to carry the missing signal.

| Metric (mean, Supplementary Table S2) | Independent | Consistent | Frustrated |
| --- | --- | --- | --- |
| Black-box accuracy | 0.935 | 0.936 | 0.936 |
| CBM accuracy | 0.783 | 0.718 | 0.699 |
| Concept MSE | 2.10 | 40.9 | 63.7 |
| Semantic fidelity $\beta$ | 26.0 | 258 | 373 |
| Fisher frustration $\gamma^F$ | 0.0160 | 0.0276 | 0.0367 |
| Euclidean frustration $\gamma^E$ | 0.00762 | 0.00743 | 0.00799 |

Every frustrated-versus-consistent difference in CBM accuracy, MSE, $\beta$ and $\gamma^F$ has $p \lt 10^{-4}$. The detection claim holds: $\gamma^F$ rises with frustration and the Euclidean score barely moves.

![Redrawn: black-box and CBM accuracy across the three regimes. The black box is unchanged; most of the CBM loss comes from coupling alone](/imgs/blogs/concept-frustration-aligning-human-concepts-and-machine-representations-4.webp)

But read the table row by row. The CBM loses 6.5 points going from independent to consistent, and only 1.9 more going from consistent to frustrated. Concept MSE rises roughly twentyfold from independent to consistent, then by about half again to frustrated. Most of the damage comes from known and unknown concepts being correlated at all, in either direction; frustration adds a smaller, still significant, increment. The paper's prose leaves out that the supposedly benign "consistent" regime is nearly as bad.

A second wrinkle: Theorem 2 says frustration acts "primarily" through the cross term $T_2$. In Table S2 the frustrated-versus-consistent difference in $T_2$ is not significant (p = 0.742), while $T_3$ shifts by orders of magnitude. The $T_3$ means are also strange (2.76 million in the consistent regime, with an interval dipping negative for a squared norm), which suggests a few extreme seeds.

Two smaller presentation issues. The Euclidean score is described as not distinguishing the regimes, yet the table reports p = 0.0108 for frustrated against consistent and $p \lt 10^{-4}$ against independent; the effect sizes are tiny, but the tests are significant. And the text cites Figure 4A as CBM accuracy and 4B as black-box accuracy, while the figure and its caption put the black box in panel A.

## Real tasks: sarcasm and gulls versus terns

The experiment that matters for practice uses two tasks, each with three concepts whose correlations already form a frustrated triangle:

- **Sarcasm detection** on 28,000 news headlines embedded with DeBERTa-v3-base. Concepts come from a RoBERTa sentiment model: positive sentiment, negative sentiment, and sentiment intensity. Positive and negative oppose each other while intensity correlates with both: the flatworld pattern, with intensity playing depth.
- **Gull versus tern** on the 887 relevant CUB-200-2011 images embedded with CLIP ViT-B/16. Concepts are white upperparts, gull-like shape, and solid wing pattern, with signs that again cannot all be satisfied.

Two CBMs share one SAE dictionary (300 latents). CBM1 supervises only the first two concepts; CBM2 supervises all three. Frustration is measured on the shared pair in both models, across 10 cross-validation folds.

![Figure 6 from Parisini et al. (2026): Fisher and Euclidean frustration on the shared concept pair for CBM1 (two concepts) and CBM2 (three concepts), on the sarcasm and gull versus tern tasks](/imgs/blogs/concept-frustration-aligning-human-concepts-and-machine-representations-fig6.webp)

| Task | Model | CBM accuracy | Fisher frustration | Euclidean frustration |
| --- | --- | --- | --- | --- |
| Sarcasm | CBM1 (2 concepts) | 0.728 | 0.0447 | 0.00101 |
| Sarcasm | CBM2 (3 concepts) | 0.805 | 0.0053 | 0.00131 |
| Gull vs tern | CBM1 (2 concepts) | 0.639 | 0.0679 | 0.00722 |
| Gull vs tern | CBM2 (3 concepts) | 0.755 | 0.0065 | 0.00698 |

Adding the third concept drops Fisher frustration on the shared pair by roughly an order of magnitude in both tasks (p = 0.0488 each), while Euclidean frustration does not change (p = 0.49 and 0.56). Supervising the missing concept reorganises how the model represents the two concepts it already had.

Accuracy also rises by 7.7 and 11.6 points, but neither gain is significant at 10 folds (p = 0.058 and 0.097). CBM1's Fisher scores vary wildly: the 95% interval on the sarcasm mean dips below zero although frustration cannot be negative, so a few folds carry the mean.

## What is load-bearing and might not transfer

- **The concept triples were chosen because they are frustrated.** The real experiments start from a known bad triangle and show the geometry agrees. That validates the detector on positives, not that it would *find* a missing concept nobody suspected.
- **The black box defines the geometry.** $\bar F_A$ comes from one small MLP and a window tuned on the flatworld task. A different classifier could give different verdicts.
- **Linear CBMs on frozen embeddings.** The theory and experiments use a linear concept map and a linear head. Nonlinear concept encoders may smear the triangle out.
- **Scale.** At most 300 SAE latents. With tens of thousands, the max over directions invites chance hits.

## Critique

**What is strong.** The diagnostic shape is new. Instead of asking "is there an SAE feature no concept covers?", it asks "is there an SAE feature that makes two concepts I trust disagree?", which targets the omissions that actually mislead people. The flatworld is a clean positive and negative control, Theorem 1 makes the Fisher geometry cheap, and the Euclidean ablation runs everywhere, so the claim that geometry matters is tested rather than asserted.

**What is weak.**

- There is no null or permutation baseline for $\gamma^F$, so we cannot say whether 0.0367 is large.
- Coupling in either direction does most of the synthetic damage, and $T_3$, not $T_2$, is the term that moves.
- The real-world evidence is two tasks, three concepts, ten folds, and two p-values of exactly 0.0488, with accuracy gains that miss significance.
- The known-concept task weight is written as $(1-\omega)$ in one methods section and ${1}$ in another.

**The missing ablation.** Run the detector blind. Take a CBM with, say, ten concepts, hide one at random, and ask whether the top-frustrated pairs point toward the hidden concept's neighbours more often than chance. That is the experiment that would turn a consistency check into a discovery tool.

**What would change my mind.** If a blind hide-one-concept study on a real dataset showed the highest-frustration pairs reliably implicate the hidden concept, and a shuffled-SAE null put real $\gamma^F$ values far in the tail, I would treat concept frustration as a practical ontology-repair tool rather than an elegant diagnostic demonstrated on hand-picked triples. Conversely, if swapping the MLP for a different black box flipped the real-world verdicts, the task geometry would look too fragile to rely on.

## References

- Parisini, E., Soelistyo, C. J., Isaac, A., Barp, A., Banerji, C. R. S. (2026). *Concept frustration: Aligning human concepts and machine representations.* NeurIPS 2026. arXiv: [https://arxiv.org/abs/2603.29654](https://arxiv.org/abs/2603.29654). Poster page: [https://neurips.cc/virtual/2026/poster/149108](https://neurips.cc/virtual/2026/poster/149108).
- Code: [https://github.com/CRSBanerji/concept-frustration](https://github.com/CRSBanerji/concept-frustration).
- Koh, P. W. et al. (2020). *Concept Bottleneck Models.* ICML 2020.
- Mezard, M., Parisi, G., Virasoro, M. *Spin Glass Theory and Beyond.* World Scientific.
- Related on this site: [Metric Similarity Analysis](/blog/paper-reading/ai-interpretability/geometry-aware-similarity-metrics-for-neural-representations-on-riemannian-and-s), [The linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis), [Archetypal SAE](/blog/paper-reading/ai-interpretability/archetypal-sae-adaptive-and-stable-dictionary-learning-for-concept-extraction).
