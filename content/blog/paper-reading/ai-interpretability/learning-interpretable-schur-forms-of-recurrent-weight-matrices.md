---
title: "SchurMO: Finding the Readable Schur Form Hidden in a Dense Recurrent Weight Matrix"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Lanine, Akobian and Cayco Gajic turn the factorially many equivalent Schur forms of a recurrent weight matrix into a smooth search over rotations, and use it to pull chains, bands and modules out of dense noisy weights and trained RNNs."
tags: ["paper-reading", "interpretability", "schur-decomposition", "recurrent-neural-networks", "riemannian-optimization", "non-normal-dynamics", "manifold-optimization", "computational-neuroscience", "schurmo", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Learning interpretable Schur forms of recurrent weight matrices"
  authors: "Alexander Lanine, Liana Akobian, N Alex Cayco Gajic"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2612.02840"
---

> [!tldr]
> - **Claim.** Any recurrent weight matrix can be rotated into a lower-triangular Schur form where each orthogonal mode only pushes later modes, a one-way "latent circuit". The catch is that there are at least $n!$ such forms and they tell different stories. SchurMO replaces the search over eigenvalue orderings with gradient descent over rotations in $SO(n)$, guided by a mask that encodes the motif you hypothesise (chain, band, modules).
> - **Why it matters.** It turns "this RNN's weights look like noise" into a testable question: is there an orthogonal basis in which these weights are a feedforward chain? Rotations preserve lengths and angles, so the answer is about the network itself, not an artefact of a distorting change of coordinates.
> - **Most surprising result.** On RNNs trained to produce a sequence through a scrambled readout, the default Schur decomposition and a carefully built greedy reordering both fail to see the chain, while SchurMO recovers it across sizes up to 100 units.
> - **Where it is thin.** You must name the motif in advance, the optimisation is non-convex, the "connectomics" demo uses a different loss and a permutation that was planted, and the only trained networks are small tanh RNNs on a synthetic relay task.

This post reads the arXiv version (2612.02840v1, dated 1 December 2026), which carries the NeurIPS 2026 footer. Every number below comes from that PDF unless I mark it as author-computed.

Most interpretability work in this series lives in activation space. This paper goes one level down, to the weight matrix of a recurrent network, and asks whether a rotation can make the weights themselves readable. It is a companion to the rotation-based steering in [Spherical Steering](/blog/paper-reading/ai-interpretability/spherical-steering-geometry-aware-activation-rotation-for-language-models) and the Stiefel-manifold optimisation in [STARS](/blog/paper-reading/ai-interpretability/exploring-diverse-generation-paths-via-inference-time-stiefel-activation-steerin): here, too, the search space is the set of orthogonal matrices.

## Why eigenvalues are not enough

Take a linear recurrent system $\dot{x} = Ax + u(t)$, where $x \in \mathbb{R}^n$ is the state (one coordinate per neuron), $A$ is the recurrent weight matrix and $u(t)$ is the input. If $A$ is normal ($AA^\top = A^\top A$), its eigenvectors are orthogonal. You can then describe the network as $n$ independent modes, each decaying or growing at the rate of its eigenvalue. Nothing talks to anything else.

Trained networks are rarely normal: their eigenvectors lean towards each other, hiding interactions. Appendix I projects the activity onto eigenvector $v_j$:

$$
v_j^\top x(t) = c_j(0)\,e^{\lambda_j t} + \sum_{i \neq j} c_i(0)\,e^{\lambda_i t}\, v_j^\top v_i ,
$$

where $c_i(0)$ are the initial coefficients and $\lambda_i$ the eigenvalues. The cross terms $v_j^\top v_i$ vanish only for orthogonal eigenvectors. Otherwise activity "in" one mode is contaminated by others and can transiently grow even when every eigenvalue says "decay".

> The analogy I find useful: eigenvalues tell you how fast each instrument in an orchestra fades. They say nothing about which instruments are cueing which. Non-normal networks are full of cues.

## The Schur form: a feedforward circuit inside a recurrent one

The real Schur decomposition fixes this with an orthogonal basis. For any real square matrix,

$$
A = Q\,T\,Q^\top, \qquad Q \in O(n), \quad T \text{ quasi-lower-triangular},
$$

where $O(n)$ is the group of orthogonal matrices, the columns of $Q$ are the **Schur modes**, and $T$ is the **Schur form**. "Quasi" means the diagonal holds ${1 \times 1}$ blocks for real eigenvalues and ${2 \times 2}$ blocks for complex conjugate pairs. The main text uses the lower-triangular convention common in neuroscience; Appendix A switches to the upper-triangular convention of numerical linear algebra, so watch for that if you read both.

Substituting $x = Qy$ gives

$$
\dot{x} = Ax + u(t) \iff \dot{y} = T\,y + Q^\top u(t).
$$

Because $T$ is lower-triangular, mode $i$ only receives input from modes $j \lt i$. Read it as a circuit and every edge points forward. The paper calls this a **functionally feedforward** network living inside the recurrent one. Because $Q$ is orthogonal, the change of variables is a pure rotation (plus possibly a reflection): distances and angles in state space are unchanged, so nothing about the dynamics' geometry is distorted.

![Rotating into the Schur basis keeps state-space geometry intact; leaning eigenvectors hide the interaction that the Schur modes make explicit](/imgs/blogs/learning-interpretable-schur-forms-of-recurrent-weight-matrices-3.webp)

That is why the authors insist on orthogonal transforms. A general similarity $P^{-1} A P$ (the eigendecomposition is one) can make the matrix diagonal, but only by bending the coordinates: the interactions move into the geometry of $P$, where you cannot see them.

### Splitting the form into "who I am" and "who I push"

Write $T = N + D$, where $D = \mathrm{diag}(\lambda_1, \ldots, \lambda_n)$ holds the eigenvalues and $N$ is strictly lower-triangular. $N$ is the feedforward part: entry $N_{ij}$ is how strongly mode $j$ drives mode $i$. Because the Frobenius norm is unchanged by orthogonal transforms,

$$
\|N\|_F^2 = \|A\|_F^2 - \sum_i |\lambda_i|^2 .
$$

The right-hand side depends only on $A$. So **every Schur form of $A$ carries exactly the same total feedforward energy.** This is the quantity often called the departure from normality, and it is zero exactly when $A$ is normal.

A tiny worked example. Let $A$ be ${2 \times 2}$ with $\|A\|_F^2 = 5$ and real eigenvalues ${1}$ and ${-1}$. Then $\|N\|_F^2 = 5 - 1 - 1 = 3$, so the single off-diagonal entry of any Schur form has magnitude $\sqrt{3}$, whichever eigenvalue you place first. (Author-computed illustration.) At $n = 2$ the ordering only flips signs and positions. At $n = 20$, the same fixed energy can be spread over 190 lower entries in wildly different patterns.

## The problem: one matrix, factorially many stories

Here is the obstacle the paper is built around. The eigenvalues can be placed on the diagonal of $T$ in any order by choosing $Q$ appropriately. With $n$ distinct real eigenvalues that gives at least $n!$ distinct Schur forms. Appendix A proves the full characterisation: with distinct eigenvalues, two Schur forms with the same diagonal ordering differ only by sign flips of real modes and $O(2)$ rotations or reflections of each complex pair's plane.

So the space of admissible forms has a discrete part (orderings) and a continuous part (the rotation angle inside every complex pair). Different orderings put the same energy $\|N\|_F^2$ in different places. One ordering may show a clean chain; the default ordering that LAPACK returns may show noise.

![Figure 1 from Lanine, Akobian and Cayco Gajic (2026): Schur forms of the same weight matrix with different interpreted feedforward circuits; all are orthogonally similar](/imgs/blogs/learning-interpretable-schur-forms-of-recurrent-weight-matrices-fig1.webp)

My redrawn version makes the same point on a ${5 \times 5}$ toy. Both panels have the same eigenvalues on the diagonal and the same total feedforward energy. Only the order differs, and only one of them reads as a circuit.

![Same matrix, two Schur forms: the default ordering scatters feedforward weight everywhere, the chain ordering concentrates it on the first subdiagonal](/imgs/blogs/learning-interpretable-schur-forms-of-recurrent-weight-matrices-1.webp)

Prior work mostly used whichever form `scipy.linalg.schur` returned. The paper's point is that this is an arbitrary choice and should not be interpreted.

## Technique 1: the Schur ordering problem as a masked loss

**Problem.** Given $A$, find the Schur form that best matches a hypothesis about structure.

**Analogy.** Think of a stencil. You lay a stencil over the matrix: holes where you expect weight, solid card where you do not. You then rotate the matrix until as little ink as possible lands on the card.

**Mechanism.** The stencil is a non-negative mask $M \in \mathbb{R}_{\geq 0}^{n \times n}$, with large entries where weight is forbidden. The Schur ordering problem is

$$
\min_{T \in \mathcal{T}_A} \; \mathcal{L}_M(T) = \|M \odot T\|_F^2 ,
$$

where $\mathcal{T}_A$ is the set of real Schur forms of $A$ and $\odot$ is the elementwise product. Three masks do most of the work in the paper:

| Motif | Allowed below the diagonal | Mask penalises | Circuit reading |
| --- | --- | --- | --- |
| Chain | first subdiagonal only | entries with $j \lt i - 1$ | mode 1 drives 2 drives 3, a cascade |
| $\beta$-banded | first $\beta$ subdiagonals | entries with $j \lt i - \beta$ | skip connections at most $\beta$ steps long |
| Modular ($K$ blocks) | inside diagonal blocks | cross-block entries | independent feedforward modules |

![A motif is a mask: green cells are allowed, rose cells are penalised by the motif term, grey upper-triangle cells are penalised by the Schur term](/imgs/blogs/learning-interpretable-schur-forms-of-recurrent-weight-matrices-2.webp)

**Why this is hard.** The ordering space explodes, and every complex pair adds an inner continuous optimisation per ordering. Appendix G conjectures that the general problem is NP-hard and reduces a perturbed version towards graph bisection, but the final step (Conjecture G.8) is stated as open. So the hardness is a conjecture, not a theorem, and the paper says so.

## Technique 2: SchurMO, relaxing orderings into rotations

**Problem.** A discrete search over $n!$ orderings, each with an inner continuous search, is hopeless.

**Analogy.** Instead of trying every seating order at a dinner table, you let the guests slide around a round table continuously and follow the direction that reduces arguments. You may end up between two seats, but you get there fast.

**Mechanism.** First note that the ordering problem can be rewritten as a search over the valid Schur bases $\mathcal{O}_A = \{Q \in O(n) : Q^\top A Q \in \mathcal{T}_A\}$. That set is still combinatorial, but it sits inside the smooth group $O(n)$. So drop the constraint and add a penalty that pushes $Q^\top A Q$ towards being triangular:

$$
\mathcal{L}(Q) = \lambda\,\big\|\mathrm{upper}(Q^\top A Q)\big\|^2 + (1 - \lambda)\,\big\|M \odot (Q^\top A Q)\big\|_F^2 .
$$

Symbol by symbol:

- $Q^\top A Q$ is the weight matrix expressed in the rotated basis.
- $\mathrm{upper}(\cdot) \in \mathbb{R}^{n(n-1)/2}$ collects the strictly upper-triangular entries. Driving it to zero makes the rotated matrix a valid (lower) Schur form. Call this $\mathcal{L}_{\text{Schur}}$.
- The second term is the motif loss $\mathcal{L}_M$ from before.
- $\lambda \in [0,1]$ balances "be a Schur form" against "match the motif". The paper uses $\lambda = 0.5$ throughout. Note that $\lambda$ also names the eigenvalues; the paper overloads the symbol and I follow it, with eigenvalues always subscripted.

With complex eigenvalues, a ${2 \times 2}$ block legitimately has one nonzero entry above the diagonal. So the squared penalty starts at the second superdiagonal, and the first superdiagonal gets an $\ell_1$ penalty that encourages sparsity there instead (weight 1 in the chain experiments).

SchurMO then solves

$$
\min_{Q \in SO(n)} \mathcal{L}(Q)
$$

with Riemannian conjugate gradient from PyManopt and autograd gradients. Restricting to $SO(n)$ (determinant $+1$) loses nothing: if a reflection $Q$ were optimal, $QJ$ with $J = \mathrm{diag}(-1, 1, \ldots, 1)$ is a rotation with the same loss, since flipping one mode's sign only flips signs of entries. Each run uses several restarts from Haar-random rotations and keeps the lowest final loss.

![Figure 2 from Lanine, Akobian and Cayco Gajic (2026): SchurMO moves along SO(n) using tangent-space steps to reach an approximate Schur form matching the target motif](/imgs/blogs/learning-interpretable-schur-forms-of-recurrent-weight-matrices-fig2.webp)

**Why the relaxation pays off.** The number of orderings grows like $n!$, but $SO(n)$ is a smooth manifold of dimension $n(n-1)/2$. The gap is staggering even at modest sizes.

![Discrete orderings vs. continuous search: n factorial versus the dimension of SO(n), author-computed](/imgs/blogs/learning-interpretable-schur-forms-of-recurrent-weight-matrices-4.webp)

At $n = 125$, the largest size the paper tests, there are about ${10^{209}}$ orderings, against a ${7{,}750}$-dimensional search manifold (author-computed). A gradient method in 7,750 dimensions is routine. A sweep over ${10^{209}}$ orderings is not.

**Worked micro-example.** With $n = 3$ the chain mask penalises only entry $(3,1)$. Instead of enumerating the six orderings, SchurMO starts at a random rotation, follows the gradient of upper-triangle plus corner energy, and lands near the best order, possibly with signs flipped (why recovered chains can differ from ground truth in sign).

**When it fails.** The relaxed loss is non-convex; restarts help but guarantee nothing. A solution with small $\mathcal{L}$ is only an *approximate* Schur form, since $\mathcal{L}_{\text{Schur}}$ is driven down, not forced to zero. And because a motif is a hypothesis, the method will always return its best attempt, so you need a way to say "this matrix does not have a chain". That is what the negative control below is for.

### The greedy baseline

No prior method solves this exact problem, so the authors build a baseline: from a random ordering, try every swap of two eigenvalue blocks (via LAPACK's `dtrexc`), keep the best improving swap, repeat. Complex pairs add a grid search over the in-plane angle. Same restarts as SchurMO. It is an honest local search in the exact discrete space.

## Measuring success: the motif score

To test recovery, the paper plants a structure. It samples a ground-truth Schur form $T_{\text{true}}$ with only the motif's entries nonzero, rotates it with a random orthogonal $Q$, and adds Gaussian noise:

$$
A = Q\,T_{\text{true}}\,Q^\top + E, \qquad E_{ij} \sim \mathcal{N}(0, \sigma^2).
$$

The signal-to-noise ratio is $\mathrm{SNR} = \mathrm{Var}(A^{(0)}_{ij}) / \sigma^2$ with $A^{(0)}$ the noise-free matrix, and noise is reported as ${1}/\sqrt{\mathrm{SNR}}$. After optimising on the noisy $A$, the learned basis $\hat{Q}$ is applied to the noise-free matrix and scored:

$$
\mathrm{MS}(\hat{T}, T_{\text{true}}) = \frac{\big\|\mathbb{1}[T_{\text{true}}] \odot \hat{T}_0\big\|_F^2}{\|\hat{T}_0\|_F^2} \in [0, 1], \qquad \hat{T}_0 = \hat{Q}^\top A^{(0)} \hat{Q},
$$

where $\mathbb{1}[T_{\text{true}}]$ is the binary support of the planted form. In words: the fraction of the matrix's energy that lands where the planted motif allows it. A score of 1 means every bit of energy is in the right cells. For complex chains it is stricter than the loss, because the ${2 \times 2}$ blocks must also sit in the right positions.

Scoring on $A^{(0)}$ asks "did you find the right basis?" rather than "did you fit the noise?". Right question, but unavailable on real data.

## Results on planted motifs

Each condition uses 50 random matrices per size ($n \in \{10, 25, 50, 75, 100, 125\}$), 10 restarts per method, keeping the lowest loss.

![Figure 3 from Lanine, Akobian and Cayco Gajic (2026): chain recovery; motif score versus matrix size, noise-free and noisy, run time, and the negative control against random matrices](/imgs/blogs/learning-interpretable-schur-forms-of-recurrent-weight-matrices-fig3.webp)

| Motif | Setting | SchurMO | Greedy | Naive (scipy) |
| --- | --- | --- | --- | --- |
| Chain | noise-free, all $n$ up to 125 | motif score $\geq 0.95$ at every $n$ | matches for $n \leq 25$, then degrades | lowest |
| Chain | ${1}/\sqrt{\mathrm{SNR}} = 0.1$ | stays high | falls to the naive level | baseline |
| Banded ($\beta$ = 2, 4, 10) | ${1}/\sqrt{\mathrm{SNR}} = 0.1$, $n = 125$, true $\beta$ given | median $\geq 0.96$ | 0.69 to 0.79 | lowest |
| Modular ($K = 3$) | known block structure, every $n$ | median $> 0.98$ | degrades with $n$, worse under noise | lowest |
| Modular, Blockify | unknown $K$, $n = 25$ | block-size accuracy $\geq 0.88$ up to ${1}/\sqrt{\mathrm{SNR}} = 0.2$ | n/a | n/a |

Run time (Figure 3D) is the other half of the story: total time over 10 restarts grows much faster for greedy than for SchurMO at large $n$, on CPU only, one core per restart.

### Finding the bandwidth and the modules without being told

Two procedures wrap SchurMO when the hypothesis has a free parameter.

**BandSearch** looks for the smallest bandwidth $\hat{\beta}$ such that some rotation reaches loss under a tolerance. It doubles $\beta$ until a width succeeds, then bisects. In the experiments it always returned $\hat{\beta} \leq \beta_{\text{true}}$. The authors argue, plausibly, that $\hat{\beta} \lt \beta_{\text{true}}$ is not necessarily an error: the planted form only bounds the bandwidth from above, and the same matrix may admit a narrower band in another basis.

**Blockify** finds modules recursively. At each node, BestSplit sweeps a split index $k$, runs SchurMO with a two-block mask, and keeps the split with the lowest size-normalised off-block loss. A split is accepted only if the motif score is within $\tau$ of 1. With $\tau$ between 0.04 and 0.06 it reached 82 to 91% of the accuracy-curve area achieved when $K$ is given, before collapsing abruptly past a critical noise level.

### The negative control

The most important experiment for interpretability use is Figure 3E. Chain SchurMO was run on random Gaussian matrices with no planted structure. At every $n$, planted chains scored higher than random matrices, and raising $\lambda$ from 0.5 to 0.9 widened the gap with only a modest drop on true chains. Appendix D.4 extends this to $\lambda \in \{0.5, 0.75, 0.9, 0.999\}$ with the same pattern.

This matters because any optimiser handed a hypothesis will find *something*. The paper shows a separation, but not a calibrated test you could apply to a new matrix.

## Application: the chain hidden in a trained RNN

So far, the structure was planted directly into the weights. Section 5.1 asks whether it emerges from training. The model is a leaky tanh RNN,

$$
h_{t+1} = (1 - \alpha)\,h_t + \alpha\,\phi\big(W_{\text{rec}} h_t + a\,W_{\text{in}} x_t\big), \qquad y_t = W_{\text{out}} h_t ,
$$

with hidden state $h_t \in \mathbb{R}^n$, scalar input $x_t$, learnable leak $\alpha$ and input gain $a$, and $\phi = \tanh$. The task: given one brief input pulse, output unit $k$ must reproduce it $k - 1$ steps later, a relay through all $n$ outputs.

The clever twist is in the readout. $W_{\text{out}}$ is frozen to a random orthogonal matrix $Q$ and $W_{\text{in}} = Q e_1$. Only $W_{\text{rec}}$, $\alpha$ and $a$ train. A solution therefore looks like $W_{\text{rec}} \approx Q T Q^\top$ with $T$ a chain, but in the neuron basis the hidden units show tangled, non-sequential activity and the weights look dense.

![Figure 6 from Lanine, Akobian and Cayco Gajic (2026): RNNs trained to produce sequences through an orthogonal readout; learned weights look dense, SchurMO recovers a chain, the greedy method matches the naive baseline](/imgs/blogs/learning-interpretable-schur-forms-of-recurrent-weight-matrices-fig4.webp)

Across $n \in \{10, 25, 50, 75, 100\}$, with 10 networks per size per Table E1, chain SchurMO recovers the chain with good motif scores, while greedy performs at the level of the naive decomposition. Training took about 300 CPU-hours in total.

Two caveats. The task was designed so a rotated chain is the natural solution, so this is recovery of a known structure, not discovery. And the RNN is nonlinear while the Schur story is linear; it holds only locally for the linearised dynamics, though the experiment shows it is useful anyway.

## Extension: unscrambling a fly connectome

Section 5.2 strips out the Schur-specific part and keeps the core idea: optimise a structural loss over orthogonal similarity transforms. The data are EPG neurons of the Drosophila ellipsoid body, whose connectivity is known (from manual sorting) to be close to a banded circulant matrix $B_{\text{true}}$. The authors scramble neuron identities with a random permutation $P$, giving $A = P B_{\text{true}} P^\top$, and minimise

$$
\mathcal{L}(Q) = \|M_{\text{band}} \odot (Q^\top A Q)\|_F^2 + \lambda_{\text{neg}} \|\min(Q^\top A Q, 0)\|_F^2 + \lambda_{\text{sparse}} \|Q\|_1 ,
$$

where $M_{\text{band}}$ penalises entries whose circular distance from the diagonal exceeds $\beta$, the second term forbids negative connections (synapse counts are non-negative), and the $\ell_1$ term nudges $Q$ towards a permutation. Rounding the learned $Q$ to the nearest permutation and reordering $A$ recovers a band closely matching the original.

![Figure 7 from Lanine, Akobian and Cayco Gajic (2026): scrambled EPG connectivity, the learned orthogonally similar banded representation, and the reordering from the nearest permutation](/imgs/blogs/learning-interpretable-schur-forms-of-recurrent-weight-matrices-fig5.webp)

This validates the optimisation framework, not Schur forms on real circuits: the structure was planted by the scrambling, the loss is no longer a Schur loss, and matrix seriation methods are not benchmarked.

## Two more connections the appendix makes

**Low rank is a special case.** Appendix H shows that the same masked objective, optimised over pairs of rotations ($Q^\top W O$) with a mask keeping only the first $k$ diagonal entries, recovers the Eckart-Young rank-$k$ error. It also proves that chain, banded and modular motifs are non-generic: almost no matrix exemplifies them exactly, so a motif is a falsifiable hypothesis.

**Hypothesis-free search is hard to validate.** Appendix J tries the obvious alternative, minimising $\|Q^\top W Q\|_1$ to find sparse structure without a mask. Random initialisations recover a planted sparse matrix only for small, very sparse cases ($n \leq 25$, density 0.02). At density 0.05 and $n \geq 50$ the best of 20 restarts is far less sparse (an $\ell_1$ ratio of 1.4, $\ell_0$ ratio of 5.5). At density of 0.2 and above, the planted matrix is not even a local minimum. It is the clearest argument for why SchurMO is hypothesis-driven.

## What is load-bearing, and what might not transfer

- **Distinct eigenvalues.** Generic in data, but near-degenerate eigenvalues flatten the landscape.
- **A good motif.** The method answers "is there a chain?" well; it does not tell you to look for one.
- **Linearised dynamics.** For a nonlinear network, $W_{\text{rec}}$ is only part of the Jacobian, so weight structure need not equal structure in the dynamics actually visited.
- **Scale.** The largest matrix is ${125 \times 125}$, on CPUs. State-space models are listed as future work, not results.

## Critique

**What is strong.** The problem is crisp and genuinely under-posed in prior work: people interpreted whatever Schur form their library returned. The relaxation is simple and the masks make hypotheses explicit and composable. The paper includes a negative control, a self-built and fair baseline, a full characterisation of the invariances it is working around, and an appendix that reports where its own hypothesis-free variant fails. The Limitations section is candid about non-convexity, residual invariances and the absence of transient-amplification analysis.

**What is weak.** There is no calibrated decision rule for "this matrix has a chain"; the negative control separates distributions but gives no threshold. The only trained models are synthetic relay RNNs whose solution was engineered to be a rotated chain. The connectomics demo uses a different loss and does not compare to standard matrix-seriation methods. The NP-hardness is conjectured, not proved. And motif score is computed on the noise-free matrix, which is impossible on real data.

**Paper inconsistencies I noticed.** The abstract expands SchurMO as "Schur Manifold Optimization" while Section 1 says "Schur-form Manifold Optimization". The symbol $\lambda$ is used for both eigenvalues and the loss weight. Appendix E's text says "[N] networks per n", an unfilled placeholder, while Table E1 gives 10 networks per size. The same appendix writes the pulse amplitude as lowercase $a$ in the formula (the same letter as the input gain) but samples an uppercase $A$. None of these change a result, but they are worth knowing if you try to reproduce.

**What I would like to see.** A null distribution from structure-destroying shuffles of the real weights; a trained network whose motif was *not* engineered; and a causal check that perturbing Schur mode 1 cascades through modes 2, 3, 4 in order.

**What would change my mind.** If, on RNNs trained on tasks that do not force a rotated chain, chain SchurMO routinely returned motif scores in the same range as on random Gaussian matrices, I would conclude that the method recovers motifs only when they are built in, and that its value for open-ended interpretability is limited. Conversely, if a recovered chain's mode ordering predicted the order of a measured sequence in a model nobody designed, I would treat it as a real discovery tool.

## References

- Lanine, A., Akobian, L., Cayco Gajic, N. A. (2026). *Learning interpretable Schur forms of recurrent weight matrices*. NeurIPS 2026. arXiv: [https://arxiv.org/abs/2612.02840](https://arxiv.org/abs/2612.02840). Venue page: [https://neurips.cc/virtual/2026/poster/155071](https://neurips.cc/virtual/2026/poster/155071).
- Related on this site: [Spherical Steering: rotating activations instead of pushing them](/blog/paper-reading/ai-interpretability/spherical-steering-geometry-aware-activation-rotation-for-language-models).
- Related on this site: [STARS: optimising over the Stiefel manifold to steer generations apart](/blog/paper-reading/ai-interpretability/exploring-diverse-generation-paths-via-inference-time-stiefel-activation-steerin).
- Related on this site: [Metric Similarity Analysis: comparing representations by their intrinsic geometry](/blog/paper-reading/ai-interpretability/geometry-aware-similarity-metrics-for-neural-representations-on-riemannian-and-s).
