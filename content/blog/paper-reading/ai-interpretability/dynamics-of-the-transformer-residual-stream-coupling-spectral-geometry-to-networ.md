---
title: "Dynamics of the Transformer Residual Stream: How Training Builds a Non-Normal Funnel Through Depth"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How Fernando and Guitchounts take exact Jacobians of every layer of Llama 3.1 8B, OLMo 3 7B and Gemma 4 E4B, find a learned gradient from rotation-like to near-symmetric operators, show that its non-normal part squeezes 4,096 directions into about seven, and tie which units get amplified to their place in the activation graph."
tags: ["paper-reading", "interpretability", "representation-geometry", "residual-stream", "jacobian", "non-normal-matrices", "spectral-analysis", "dynamical-systems", "community-detection", "network-topology", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Dynamics of the Transformer Residual Stream: Coupling Spectral Geometry to Network Topology"
  authors: "Jesseba Fernando, Grigori Guitchounts"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2605.14258"
---

> [!tldr]
> - **Claim.** Treat depth as time and each transformer block as one step of a dynamical system. The exact per-layer Jacobians of three production LLMs sweep from non-normal, rotation-dominated operators in early layers to near-symmetric ones in late layers, and training installs that gradient.
> - **The funnel.** Multiply the Jacobians end to end and the product has an effective rank of about 6.7 in Llama 3.1 8B, out of 4,096 directions. At OLMo's random initialization it is about 326.
> - **Most surprising result.** Keep every eigenvalue fixed, delete only the non-normal part of each Jacobian, and the end-to-end effective rank rises from 7.1 to 45.4. The bottleneck lives in the off-diagonal mass, not in the spectrum.
> - **Where it is thin.** Jacobians are taken on a single token with no context, eigenvalues come from a mean Jacobian, and the topology coupling has moderate effect sizes (median Cohen's d of 0.25 at best).

![Figure 1 from Fernando and Guitchounts (2026): eigenvalues of the mean Jacobian of Llama 3.1 8B in the complex plane at five depths, and log-density heatmaps of their real part, imaginary part and magnitude across all 32 layers](/imgs/blogs/dynamics-of-the-transformer-residual-stream-coupling-spectral-geometry-to-networ-fig1.webp)

In panel (a) almost no point sits on the horizontal axis. Each off-axis dot is half of a complex conjugate pair, and the paper counts about 98% of all eigenvalues that way. So every layer rotates as well as stretches, which singular-value analyses cannot see.

## The question: what does one layer do to a small push?

Most interpretability tools ask what a component represents. This paper asks a different question: if you nudge the residual stream at layer 5, what happens to that nudge by layer 31? Does it grow, shrink, rotate, or get thrown away?

Think of a river delta. Water entering at one point can spread across a hundred channels or end up in two. You find out by mapping the local slope everywhere and composing the slopes. The local slope of a transformer is its Jacobian.

The residual stream update is

$$
h_{\ell+1} = h_\ell + f_\ell(h_\ell),
$$

where $h_\ell \in \mathbb{R}^d$ is the residual vector entering block $\ell$ ($d = 4{,}096$ for Llama and OLMo, $d = 2{,}560$ for Gemma) and $f_\ell$ is the block's attention plus MLP. Its local linear description is

$$
J_\ell = \frac{\partial h_{\ell+1}}{\partial h_\ell} = I + \frac{\partial f_\ell}{\partial h_\ell} = I + R_\ell .
$$

$J_\ell$ is a $d \times d$ matrix, $I$ comes from the skip connection, and $R_\ell = J_\ell - I$ is what the block itself computes. A small perturbation $\delta$ comes out as roughly $J_\ell \delta$.

The authors compute these exactly with autograd, at every layer, for 1,000 WikiText-2 samples, on Llama 3.1 8B, OLMo 3 7B and Gemma 4 E4B. For OLMo they also use step 0 (random weights), step 471k and step 1.41M (end of pretraining). Step 0 has the same wiring as the trained model, so it is a null: anything present there is architecture, anything that appears later is training.

## Technique 1: eigenvalues as spirals

**Problem.** Prior work on trained transformers used singular values. A singular value is a non-negative stretch factor; it cannot say whether a layer rotates information between directions.

**Intuition.** A real eigenvalue marks a direction the matrix maps onto itself. A complex eigenvalue has no such real direction. Instead there is a real plane that the matrix rotates while scaling it, like a spiral drain.

**Math.** Complex eigenvalues of a real matrix come in pairs $\lambda = r e^{\pm i\theta}$, with $r = |\lambda|$ the scale per step and $\theta$ the rotation per step. On the plane of the pair the matrix acts like

$$
M = r \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}.
$$

**Worked example.** Take $M = \begin{pmatrix} 0.9 & -0.3 \\ 0.3 & 0.9 \end{pmatrix}$. Its eigenvalues are $0.9 \pm 0.3i$, so $r \approx 0.949$ and $\theta \approx 18.4^\circ$. It sends $(1, 0)$ to $(0.9, 0.3)$: turned 18.4 degrees, shrunk about 5%. Both singular values are 0.949, so an SVD reports "mild uniform contraction" and misses the turn.

The paper counts an eigenvalue as part of a complex pair if $|\mathrm{Im}(\lambda)| > 10^{-6}$, and the fraction of expanding modes as the share with $|\lambda| > 1$. Figure 1(b) shows the clouds broad in early layers, contracted in the middle, spread out again late.

**When it fails.** Eigenvalues are computed on the mean Jacobian $\bar{J}_\ell = \frac{1}{N}\sum_{i=1}^N J_\ell^{(i)}$ over $N = 1{,}000$ samples. The eigenvalues of an average are not the average of eigenvalues, so a "mean spiral" may not match what any single input sees.

## Technique 2: normal versus non-normal

**Problem.** Eigenvalues predict the long run of repeated application. A transformer has only 32 to 42 steps, so the short run is the whole story.

**Intuition.** A matrix is normal when $J J^\top = J^\top J$; symmetric matrices and rotations are normal. Their eigenvectors are orthogonal and the eigenvalues tell you everything. A non-normal matrix has eigenvectors that lean toward each other. A vector written as a small difference of two nearly parallel eigenvectors has large coefficients on both, and when those shrink at different rates the difference can grow for a while before it dies. This is transient amplification.

![Two 2D matrices with identical eigenvalues 0.9 and 0.5: the symmetric one maps the unit circle to an aligned ellipse and shrinks every vector, the non-normal one has nearly parallel eigenvectors and stretches x = (0, 1) to length 1.58](/imgs/blogs/dynamics-of-the-transformer-residual-stream-coupling-spectral-geometry-to-networ-1.webp)

**Worked example.** Compare $A = \begin{pmatrix} 0.9 & 0 \\ 0 & 0.5 \end{pmatrix}$ and $B = \begin{pmatrix} 0.9 & 1.5 \\ 0 & 0.5 \end{pmatrix}$. Both have eigenvalues 0.9 and 0.5. $A$ shrinks every vector. $B$'s eigenvectors are $(1, 0)$ and roughly $(0.97, -0.26)$, about 15 degrees apart. Feed it $x = (0, 1)$:

| step | vector | length |
| --- | --- | --- |
| $x$ | $(0, 1)$ | 1.00 |
| $Bx$ | $(1.5, 0.5)$ | 1.58 |
| $B^2 x$ | $(2.1, 0.25)$ | 2.11 |
| $B^3 x$ | $(2.27, 0.13)$ | 2.27 |

The vector more than doubles in three steps while every eigenvalue says "contract". Eventually $0.9^n$ wins, but a 32-layer network may never reach "eventually".

**Two measures.** The first is **self-alignment**. Take the SVD $J_\ell = U \Sigma V^\top$, keep the top $k = 64$ output directions $U_k$ and input directions $V_k$, and compute

$$
\mathrm{SA}(J_\ell) = \frac{\lVert V_k^\top U_k \rVert_F^2}{k},
$$

where $\lVert \cdot \rVert_F$ is the Frobenius norm. For a symmetric positive operator the leading input and output directions coincide and SA is 1. For random subspaces it is about $k/d \approx 0.016$. Low SA means a layer writes most strongly somewhere other than where it reads most strongly: a rotator.

The second is the **Henrici departure from normality**,

$$
\delta(J) = \frac{\sqrt{\lVert J \rVert_F^2 - \sum_i |\lambda_i|^2}}{\lVert J \rVert_F},
$$

with $\lambda_i$ the eigenvalues. A normal matrix has $\lVert J \rVert_F^2 = \sum_i |\lambda_i|^2$, so $\delta = 0$; a value near 1 means the matrix is dominated by off-diagonal mass.

For $B$: $\lVert B \rVert_F^2 = 3.31$ and $\sum |\lambda_i|^2 = 1.06$, so $\delta(B) = \sqrt{2.25/3.31} \approx 0.82$. With $k = 1$, its top input singular vector is about $(0.48, 0.87)$ and top output singular vector about $(0.97, 0.24)$, giving $\mathrm{SA} \approx 0.47$. For $A$, $\delta = 0$ and $\mathrm{SA} = 1$.

## Finding 1: a learned gradient from rotators to near-symmetric operators

The paper sorts Llama 3.1 8B's 32 layers into three regimes:

- **Early (0 to 4).** Condition number $\kappa = \sigma_{\max}/\sigma_{\min}$ around $10^6$, self-alignment around 0.04. Near-pure rotators.
- **Mid (5 to 19).** $\kappa$ drops to $10^2$ to $10^3$, only 17 to 30% of modes expand, still non-normal.
- **Late (20 to 31).** $\kappa$ climbs back to $10^5$ to $10^6$ while self-alignment rises toward 0.55.

Self-alignment rises monotonically from about 0.04 at layer 2 to about 0.70 at layer 29, and the Henrici departure falls in lockstep from 0.91 to 0.47. Operator type changes smoothly even though distortion bottoms out in the middle.

![Figure 3 from Fernando and Guitchounts (2026): self-alignment of J and of R = J minus I across Llama layers, the residual norm ratio, and the Henrici departure, with regime means for all five model configurations below](/imgs/blogs/dynamics-of-the-transformer-residual-stream-coupling-spectral-geometry-to-networ-fig3.webp)

**Is it just the skip connection?** As the block's contribution shrinks, $J = I + R$ approaches the symmetric identity. The authors measure $R_\ell$ directly: its self-alignment stays below about 0.20 at every layer. The block computation is non-normal everywhere; what rises is the identity's share, with $\lVert R_\ell \rVert_F / \lVert J_\ell \rVert_F$ falling from 0.963 to 0.518.

**Architecture or training?** Mean self-alignment of $J_\ell$ by regime (the paper's Table 2):

| configuration | early | mid | late |
| --- | --- | --- | --- |
| OLMo step 0 (untrained) | 0.635 | 0.951 | 0.979 |
| OLMo step 1.41M (final) | 0.428 | 0.653 | 0.859 |
| Llama 3.1 8B | 0.073 | 0.299 | 0.556 |
| Gemma 4 E4B | 0.005 | 0.061 | 0.660 |

At initialization the network is nearly symmetric past the first layer. Training pulls early and mid layers toward rotation and leaves the late ceiling near-symmetric. Architecture supplies the ceiling; training carves the rotator regime below it.

One more check: **forward alignment** $\lVert U_\ell^\top V_{\ell+1} \rVert_F^2 / k$ asks whether what layer $\ell$ writes most strongly is what layer $\ell+1$ reads most strongly. It sits near the random baseline of 0.016 in every model. Adjacent layers do not hand off through leading directions; they write to and read from a shared workspace, as in Elhage et al. (2021).

## Technique 3: the cumulative Jacobian and effective rank

**Problem.** One Jacobian describes one step. The real question is end to end: of all the ways to perturb layer $\ell$, how many reach the output?

**Mechanism.** Compose the Jacobians,

$$
P_\ell = J_{L-1} J_{L-2} \cdots J_\ell ,
$$

with $L = 32$ for Llama, and count the directions $P_\ell$ uses with the **effective rank**

$$
\mathrm{erank}(P) = \exp\Big(-\sum_i p_i \log p_i\Big), \qquad p_i = \frac{\sigma_i^2}{\sum_j \sigma_j^2},
$$

where $\sigma_i$ are the singular values of $P$. The $p_i$ form an energy distribution over directions; the exponential of its entropy counts the effectively used ones.

**Worked example.** Singular values $(1, 1, 1)$ give erank 3. Singular values $(3, 1, 1)$ give $p \approx (0.82, 0.09, 0.09)$, entropy about 0.60, erank about 1.82. One loud direction makes the matrix act like it has fewer than two.

![Bar chart on a log scale of effective rank: 436 for a single Llama layer, 326 for the untrained OLMo stack, about 42 for trained OLMo, 6.7 for the full Llama stack and 5.9 for Gemma, against the residual width of 4,096](/imgs/blogs/dynamics-of-the-transformer-residual-stream-coupling-spectral-geometry-to-networ-3.webp)

## Finding 2: about seven directions survive

In Llama 3.1 8B the effective rank falls from about 436 for a single layer to 6.7 for the full product. Out of 4,096 input directions, roughly seven carry the end-to-end sensitivity. Gemma funnels to 5.9 across 42 layers.

The null is decisive. At OLMo step 0 the full product keeps an effective rank around 326 (and about 4,006 for the last single layer). By step 1.41M it is about 42, two orders of magnitude lower. Untrained residual networks do not funnel; trained ones do.

![Figure 4 from Fernando and Guitchounts (2026): effective rank of the cumulative product versus injection layer, effective rank versus spectral radius, singular value spectra of cumulative products at three depths, and effective rank across models and checkpoints](/imgs/blogs/dynamics-of-the-transformer-residual-stream-coupling-spectral-geometry-to-networ-fig4.webp)

The steepest collapse is in early layers, where large spectral radii amplify a few eigendirections. The supporting correlation is weak, though: Spearman $-0.33$ with $p = 0.06$.

The authors read the funnel as an upper bound on how many independent features one forward pass can carry from embedding to logit. That holds for the linearized single-token map. A nonlinear network can route different inputs through different funnels, so the total features it uses across inputs is not capped at seven. That caveat is mine. It also fits the [superposition](/blog/machine-learning/ai-interpretability/what-is-superposition) picture: if only a handful of directions propagate per input, features must compete hard for them.

## Technique 4: Schur surgery

**Problem.** Two properties could cause the funnel. One is the spectrum, which has expanding and contracting modes at every depth. The other is the non-normal structure, the mass that separates $J_\ell$ from a normal matrix with the same eigenvalues. How do you separate them?

**Intuition.** Every square matrix can be written, in a rotated basis, as eigenvalues on the diagonal plus junk above it. The junk is exactly the non-normal part. Turn a dial on the junk, leave the diagonal alone, and one cause is isolated from the other.

**Math.** The complex Schur decomposition is

$$
J_\ell = Q_\ell \,(\Lambda_\ell + N_\ell)\, Q_\ell^{*},
$$

with $Q_\ell$ unitary ($Q^* Q = I$, $Q^*$ the conjugate transpose), $\Lambda_\ell$ diagonal holding the eigenvalues, and $N_\ell$ strictly upper triangular. The matrix is normal exactly when $N_\ell = 0$. The surgery replaces $N_\ell$ by $c \, N_\ell$ for doses $c \in \{0, 0.25, 0.5, 0.75, 1, 1.5, 2\}$, keeps $Q_\ell$ and $\Lambda_\ell$, rebuilds every layer and recomputes the effective rank of the full product. $c = 1$ is the trained model; $c = 0$ is fully normal with the trained spectrum.

**Worked example.** $B$ above is already upper triangular, so $Q = I$, $\Lambda = \mathrm{diag}(0.9, 0.5)$ and $N$ holds the single entry 1.5. At $c = 0$ the surgery returns $A$, which shrinks everything. At $c = 2$ the entry becomes 3 and $x = (0, 1)$ maps to length about 3.04. Same eigenvalues, very different transients.

![Three 5 by 5 upper-triangular grids for doses c = 0, 1 and 2: the diagonal eigenvalue cells stay fixed while the strictly upper cells grow in intensity, with Llama end-to-end effective rank 45.4, 7.1 and 2.5 under each](/imgs/blogs/dynamics-of-the-transformer-residual-stream-coupling-spectral-geometry-to-networ-2.webp)

## Finding 3: the funnel lives in the non-normal part

In Llama 3.1 8B, the full product's effective rank rises from 7.1 at $c = 1$ to 45.4 at $c = 0$, a 6.4x recovery, and falls to 2.5 at $c = 2$. Trained OLMo and Gemma trace the same curve, with recovery ratios of 5.7 and 6.6. Untrained OLMo is nearly flat across doses.

![Figure 5 from Fernando and Guitchounts (2026): Schur surgery dose response for cumulative effective rank, log Frobenius norm of the cumulative product, and its Henrici departure, with trained models falling together and untrained OLMo nearly flat](/imgs/blogs/dynamics-of-the-transformer-residual-stream-coupling-spectral-geometry-to-networ-fig5.webp)

Panel (b) is transient amplification at scale: as $N_\ell$ is dialed in, the product's Frobenius norm grows by several orders of magnitude. The appendix adds controls (random spectrum-preserving replacements of $N_\ell$, Frobenius mass, the skip path). Even fully normalized, though, the stack keeps only about 1% of its 4,096 directions. Non-normality adds a 6x squeeze on top of what the spectrum does. "Largely dissolves" is fair; "removes" would not be.

## Technique 5: activation graphs and boundary units

The second half turns to topology. Do residual coordinates form functional groups, and does a coordinate's place in them predict how the Jacobian treats it? The paper calls coordinate $i$ a **unit**, like a recording channel, and avoids "neuron": residual coordinates are channels of a shared workspace, not computational elements.

**Building the graph.** At each of 64 sub-layer snapshots (before attention and before the MLP), take last-token activations on the same 1,000 samples, z-score each unit, compute the $4{,}096 \times 4{,}096$ Pearson correlation matrix, keep the top 20 edges per unit by absolute correlation (signs kept), and partition with signed Leiden CPM at $\gamma = 0.001$. This gives 6 to 87 communities per layer, drifting smoothly with depth.

**Participation coefficient.** For unit $i$ with total edge weight $k_i$, of which $k_{ic}$ goes into community $c$,

$$
p_i = 1 - \sum_c \left(\frac{k_{ic}}{k_i}\right)^2 .
$$

All edges in one community give $p_i = 0$. An even split across two gives ${1 - (0.25 + 0.25) = 0.5}$. A 0.4, 0.3, 0.3 split across three gives 0.66. High participation marks a **boundary unit**.

**Amplification.** The Jacobian's response to unit $i$ is its column norm $\lVert J_{:,i} \rVert$, the output change from nudging coordinate $i$ alone. Per layer, the test is Cohen's d between column norms of the top-10% and bottom-10% participation units, with a permutation test and Benjamini-Hochberg FDR correction across layers.

![Three clusters of residual-stream units with two boundary units bridging them and one interior unit, above a self-alignment number line where boundary units are de-amplified below about 0.1 and amplified above about 0.5](/imgs/blogs/dynamics-of-the-transformer-residual-stream-coupling-spectral-geometry-to-networ-4.webp)

## Finding 4: communities are partly wiring, the per-unit coupling is learned

**Mesoscale: architectural.** Project the Jacobian onto community bases, $K = C_{\text{out}}^\top J C_{\text{in}}$, and compare the captured energy against random same-size partitions. Communities win at every layer, but untrained OLMo shows the strongest effect of all: 32 of 32 layers above null, median z of 19.2. Community structure being "dynamically informative" is a prior from wiring. The authors recommend that activation-graph papers always report a random-init baseline, which I think is the most portable lesson here.

**Per-unit: learned.**

| configuration | FDR-significant layers | median d |
| --- | --- | --- |
| OLMo step 0 | 0 of 32 | null |
| OLMo step 471k | 14 of 32 | +0.124 |
| OLMo step 1.41M | 24 of 32 | +0.248 |
| Llama 3.1 8B | 16 of 32 | +0.131 |
| Gemma 4 E4B | 4 of 42 positive, 13 of 42 negative | mixed |

**The Gemma twist.** Gemma's 13 negative layers cluster in its strongly non-normal early and mid layers. Plot each layer's d against its self-alignment and one monotone relationship covers all five configurations: below about 0.1, $d \lt 0$ (boundary units de-amplified); above about 0.5, $d > 0$ (amplified); the crossover sits at the non-normal to near-symmetric transition. Gemma spans the widest self-alignment range (down to 0.0003 at layer 9), so only it shows the negative arm.

![Figure 8 from Fernando and Guitchounts (2026): per-layer self-alignment against boundary-node Cohen's d for OLMo at three checkpoints, Llama 3.1 8B and Gemma 4 E4B, plus a cross-model Spearman summary](/imgs/blogs/dynamics-of-the-transformer-residual-stream-coupling-spectral-geometry-to-networ-fig8.webp)

A plausible mechanism, which is my extrapolation and untested: a near-symmetric operator writes along the directions it reads, reinforcing bridging units along their own axis. A rotator writes elsewhere, moving their energy into other coordinates, which looks like de-amplification column by column.

## Results and what might not transfer

| quantity | Llama 3.1 8B | OLMo final | OLMo step 0 | Gemma 4 E4B |
| --- | --- | --- | --- | --- |
| erank of full product | 6.7 | about 42 | about 326 | 5.9 |
| erank recovery at $c = 0$ | 6.4x | 5.7x | nearly flat | 6.6x |
| boundary coupling (FDR layers) | 16/32 | 24/32 | 0/32 | 4/42 (+), 13/42 (-) |

Three setup choices carry weight:

- **Single-token blocks.** Each Jacobian comes from passing one last-token activation through an isolated block at position 0, so RoPE cancels. With one token, attention has nothing to attend to and reduces to its value and output projections. The measured operator leaves out cross-token routing. This is my reading of the method section, and it is the biggest scoping caveat.
- **Mean-Jacobian eigenvalues.** Rotation and expansion statistics are on an average of 1,000 linearizations.
- **One dataset.** WikiText-2 only, and Gemma is an instruction-tuned checkpoint while the others are base models.

## Critique

**What is strong.** The step-0 null cuts both ways: it shows the funnel and per-unit coupling are learned, and that the mesoscale community signal is mostly wiring. Schur surgery changes exactly one property while holding spectrum and basis fixed. The $J - I$ check heads off the skip-connection objection. And the funnel converges with other groups' results using different objects (Golden reports cumulative stable rank of about 1 to 3 in Llama 3.2 3B), which makes it hard to dismiss. It also complements the spectral view of weights in [the concepts-whisper paper](/blog/paper-reading/ai-interpretability/concepts-whisper-spectral-anti-concentration-and-the-dual-geometry-of-transforme) and the trajectory framing of [the geometry of reasoning](/blog/paper-reading/ai-interpretability/the-geometry-of-reasoning-flowing-logics-in-representation-space), here applied across layers rather than tokens.

**What is weak.**

- The surgery acts on the linearized stack. It shows the linear product depends on $N_\ell$, not that the real network would lose its funnel without non-normality.
- A median d of 0.248 at best means top and bottom participation tails overlap heavily. The authors concede 0, 14, 24 measures breadth of detection, not strength.
- Community detection uses one resolution. The paper's Table 1 shows InfoMap and other Leiden settings give the same sign but weaker effects (for trained OLMo, 0.125 to 0.375 FDR fraction versus 0.75 for CPM).
- Only OLMo has checkpoints, and only three.

**Missing ablations.** Jacobians with a real multi-token context; text beyond WikiText; a causal test steering along the surviving top directions of $P_0$ versus random directions of equal norm.

**What would change my mind.** If the same quantities computed with full-context attention erased the early rotator regime or lifted the end-to-end effective rank well above a few dozen, I would read the paper as describing the token-local MLP-plus-projection map rather than the transformer's dynamics. And if a model trained with a penalty on Henrici departure kept its funnel, the causal role of non-normality would not survive.

## References

- Jesseba Fernando and Grigori Guitchounts. *Dynamics of the Transformer Residual Stream: Coupling Spectral Geometry to Network Topology.* NeurIPS 2026. [arXiv:2605.14258](https://arxiv.org/abs/2605.14258), [NeurIPS poster page](https://neurips.cc/virtual/2026/poster/153532).
- Jesseba Fernando and Grigori Guitchounts. *Transformer Dynamics: A Neuroscientific Approach to Interpretability of Large Language Models.* [arXiv:2502.12131](https://arxiv.org/abs/2502.12131), 2025.
- Nelson Elhage et al. *A Mathematical Framework for Transformer Circuits.* Transformer Circuits Thread, 2021.
- V. A. Traag, L. Waltman and N. J. van Eck. *From Louvain to Leiden: Guaranteeing Well-Connected Communities.* Scientific Reports, 2019.
