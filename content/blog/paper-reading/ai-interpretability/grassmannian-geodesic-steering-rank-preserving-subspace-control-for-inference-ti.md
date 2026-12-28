---
title: "Grassmannian Geodesic Steering: Rotating Whole Concept Subspaces Instead of Adding Vectors"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Why adding a steering vector quietly collapses the effective rank of an LLM's hidden states, and how Grassmannian Geodesic Steering instead rotates a k-dimensional context subspace toward a concept subspace with an exact orthogonal operator and a per-token matrix-Bingham gate."
tags: ["paper-reading", "activation-steering", "grassmann-manifold", "effective-rank", "representation-geometry", "inference-time-alignment", "interpretability", "ggs", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti-fig1.webp"
excerpt: "Additive steering buys accuracy by flattening the spectrum of the hidden states. GGS keeps the spectrum by only ever applying rotations, and it rotates a whole k-dimensional subspace rather than one axis."
paper:
  title: "Grassmannian Geodesic Steering: Rank-Preserving Subspace Control for Inference-Time Alignment of Language Models"
  authors: "Longyi Liu, Zhitao Wang, Jianchao Yu, Mingrui Cai, Yuxing Han, Gene Wen"
  venue: "NeurIPS 2026 (poster); read from the official NeurIPS poster and venue abstract"
  url: "https://neurips.cc/virtual/2026/poster/153241"
---

> [!tldr]
> **Claim.** Adding a steering vector to the residual stream, the default move in activation steering, provably drives the effective rank of the hidden-state matrix toward 1 as the steering strength grows. Grassmannian Geodesic Steering (GGS) replaces the addition with an orthogonal rotation that moves a $k$-dimensional context subspace along the shortest path on the Grassmann manifold toward a learned concept subspace.
>
> **Why it matters.** Orthogonal maps are exactly the linear maps that keep every singular value, so the steered model keeps its representational geometry. Using a whole subspace instead of one axis lets the edit capture behaviors that are spread over many directions.
>
> **Most surprising result.** On TruthfulQA with LLaMA-3.1-8B, GGS reaches the best MC1 (54.22) with an effective-rank change of only $-1.7$, against $-23.2$ for CAA and $-87.3$ for ITI, and its open-ended TRUE x INFO score goes *up* (48.24 to 62.07), not down.
>
> **Where it fails or is unproven.** The exact spectrum guarantee holds for one shared rotation; GGS applies a different rotation to every token, so the guarantee becomes a bound. Evidence comes from two 7 to 8B models, and I read the poster rather than the full PDF (see the source note).

**Source note.** The full paper is hosted on OpenReview, which put an automated bot check in front of the PDF that I could not pass, and I found no arXiv version. Everything below comes from the authors' official NeurIPS 2026 poster and the abstract on the venue page. All five theorems, the method equations (3) to (6), and Tables 1 to 5 are on the poster, so the core of the method is covered. Proofs, appendix ablations, and layer choices are not, and I flag the gaps where they matter. Numbers marked *author-computed* are my own arithmetic or toy simulations.

## 1. The problem: steering by addition pushes activations off their manifold

Inference-time activation steering edits hidden states during decoding while the weights stay frozen. The standard recipe takes a contrastive direction $v$ (say, the mean difference between activations on truthful and untruthful answers) and adds it, $h \leftarrow h + \alpha v$. Methods like ITI, CAA, and RepE all live in this family.

The authors point out a mismatch. Modern LLMs normalize their hidden states (RMSNorm or LayerNorm), so the scale of $h$ is mostly fixed and meaning lives in its *direction*. Adding a vector changes the norm, pushes the activation off the region the model learned to read, and under strong steering produces repetitive or incoherent text.

The obvious fix is to rotate instead of add. Recent methods (the poster cites Spherical Steering and Selective Steering) do exactly that, but along one or two axes. GGS argues that this has two leftover problems: one direction cannot carry a behavior that is spread over a low-rank subspace, and even a perfectly norm-preserving one-axis rotation can still distort the *spectrum* of the activation matrix if it is applied unevenly.

![Figure 1 from Liu et al. (NeurIPS 2026 poster): additive steering shifts activations off the hypersphere and collapses the spectrum; spherical steering rotates along a single axis; GGS rotates a k-dimensional concept subspace with a matrix-Bingham gate](/imgs/blogs/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti-fig1.webp)

The poster's Table 1 places the families side by side:

| Family (examples) | Operator | Norm kept | Concept dim. | Training-free |
| --- | --- | --- | --- | --- |
| Additive (ITI, CAA, RepE) | $h + \lambda v$ | no | 1 | yes |
| Learned low-rank (ReFT, LoFiT) | trained edit | no | $r$ | no |
| Rotation (Spherical, Selective) | 1-D or 2-D rotation | yes | 1 to 2 | yes |
| GGS | geodesic in $O(d)$ | yes | $k$ | yes |

## 2. Measuring the damage: effective rank

**The problem it solves.** "Pushes activations off the manifold" is vague. To prove anything, you need one number that drops when representations get damaged. The paper uses the effective rank of the hidden-state matrix.

**Analogy.** Picture a budget split across departments. If every department gets a fair share, the budget is "high rank". If one department gets 95% of the money, the organization effectively has one department, no matter how many exist on paper.

**Mechanism.** Stack the hidden states of $n$ tokens into $H \in \mathbb{R}^{n \times d}$ ($n$ tokens, model width $d$). Take its singular values $\sigma_1 \ge \dots \ge \sigma_r$, normalize them into a distribution $p_i = \sigma_i / \sum_j \sigma_j$, and take the exponential of its entropy:

$$
\operatorname{eRank}(H) = \exp\Big(-\sum_i p_i \log p_i\Big) \in [1, \min(n, d)].
$$

If all singular values are equal, eRank equals the true rank. If one singular value dominates, eRank falls toward 1. It is a soft count of how many directions the representation actually uses.

**The theorem.** The poster's Theorem 1 says what additive steering does to this number. For a unit vector $v$ and $\alpha > 0$, write $H_\alpha = H + \alpha \mathbf{1}_n v^\top$ (the same vector added to every token's row). Then

$$
\lim_{\alpha \to \infty} \operatorname{eRank}(H_\alpha) = 1 \quad \text{for every } v,
$$

and for a rank-$r$ update $\Delta$, the limit of $\operatorname{eRank}(H + \alpha\Delta)$ is $\operatorname{eRank}(\Delta) \le r$. In words: push hard enough along any direction and the hidden states collapse onto that direction. Rank-$r$ additive edits only delay the collapse to $r$ dimensions.

**Worked micro-example (author-computed).** I built a toy ${64 \times 8}$ matrix with singular values 4, 3, 2.5, 2, 1.5, 1, 0.8, 0.5. Its eRank is 6.71. Adding $\alpha \mathbf{1} v^\top$ with a random unit $v$ gives eRank 6.00 at $\alpha = 1$, 3.67 at $\alpha = 3$, and 1.95 at $\alpha = 10$, where the top singular value has grown to 79.5 while the others barely move. Multiplying by a random orthogonal matrix instead leaves all eight singular values, and the eRank, exactly unchanged.

![Toy example: singular values of a 64x8 hidden-state matrix before steering, after additive steering with alpha = 10 (one spike, eRank 1.95), and after an orthogonal rotation (identical spectrum, eRank 6.71)](/imgs/blogs/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti-2.webp)

**When the argument is weak.** Theorem 1 is a limit; real steering uses moderate $\alpha$. The empirical answer is in Section 7.

## 3. Why rotations, and why more than one axis

**Rotations keep the spectrum.** Theorem 2 (spectral isometry): for any $R \in O(d)$, the set of $d \times d$ orthogonal matrices, $H' = H R^\top$ has the same singular values, effective rank, and unitarily invariant norms as $H$. The converse also holds: every linear isometry of $\mathbb{R}^d$ lies in $O(d)$. So if you insist on a linear edit that preserves geometry, orthogonal matrices are not one option among many. They are the only option.

This gives the paper's first design principle, **P1: the steering operator must lie in $O(d)$.**

**One axis captures too little.** Proposition 3 is the Ky Fan inequality applied to steering. Let $\Sigma_\Delta$ be the covariance of contrastive differences (defined in Section 4), with eigenvalues $\lambda_1 \ge \dots \ge \lambda_d$. A single unit vector explains at most

$$
\frac{\lambda_1}{\sum_j \lambda_j} \quad\text{of the variance, whereas a } k\text{-frame attains}\quad \frac{\sum_{j \le k} \lambda_j}{\sum_j \lambda_j}.
$$

If the behavior you want to steer (multi-step reasoning, calibrated refusal) is spread across many eigen-directions, any one-axis method leaves most of the signal untouched. That gives **P2: the target should be a $k$-dimensional subspace.**

**Worked micro-example (author-computed).** Suppose the contrastive spectrum decays like $\lambda_j \propto 1/j$ over $d = 64$ directions. Then one direction captures 21% of the variance, $k = 4$ captures 44%, and $k = 16$, the paper's default, captures 71%. The poster does not report the actual spectrum of $\Sigma_\Delta$, so this decay rate is my assumption; a faster decay would shrink the advantage of large $k$.

![Toy Ky Fan curve: fraction of contrastive variance a k-frame can capture under a 1/j spectrum, from 21% at k = 1 to 71% at the GGS default k = 16](/imgs/blogs/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti-3.webp)

**Spheres become Grassmannians.** A single direction lives on a sphere, and rotating it is spherical steering. A $k$-dimensional subspace lives on the Grassmann manifold

$$
\operatorname{Gr}(k, d) = \operatorname{St}(k, d) / O(k),
$$

the set of all $k$-dimensional subspaces of $\mathbb{R}^d$. A point $[Y]$ is represented by any orthonormal frame $Y \in \mathbb{R}^{d \times k}$ with $Y^\top Y = I_k$; frames spanning the same subspace are the same point.

Two subspaces are compared through **principal angles**: $\cos\theta_i = \sigma_i(Y_1^\top Y_2)$, the singular values of the overlap matrix. The geodesic distance on the Grassmannian is $d_g([Y_1],[Y_2]) = \lVert\theta\rVert_2$, the length of the vector of principal angles. If both subspaces are lines, this reduces to the ordinary angle between them.

## 4. Building the concept subspace from contrastive pairs

**The problem.** GGS needs a target subspace $Y_{\text{tgt}}$ that encodes "truthful answer" (or whatever behavior is being steered). It has to be estimated from data without training anything.

**Mechanism.** Collect contrastive pairs: activations $z_i^+$ on a positive response and $z_i^-$ on a negative response. Form the differences $\delta_i = z_i^+ - z_i^-$ and their uncentered covariance, then take the top eigenvectors:

$$
\Sigma_\Delta = \frac{1}{N}\sum_{i=1}^{N} \delta_i \delta_i^\top, \qquad Y_{\text{tgt}} = \text{top-}k \text{ eigenvectors of } \Sigma_\Delta .
$$

This is PCA on difference vectors. CAA effectively keeps only the mean of the $\delta_i$; GGS keeps the $k$ directions along which the differences vary most. A second subspace, $Y_{\text{bad}}$, is built the same way from harmful versus refusal pairs. It is used by the gate in Section 6, and the safety results depend on it.

**How much data is enough.** Theorem 5 is a standard perturbation bound. If the differences are sub-Gaussian with eigengap $g = \lambda_k - \lambda_{k+1}$ and $N \ge c_1 d / g^2$, then with probability at least ${1 - e^{-d}}$,

$$
\lVert \sin\Theta(\hat{Y}, Y^*) \rVert_F \le \frac{c_2 K^2}{g}\sqrt{\frac{d}{N}},
$$

where $\hat{Y}$ is the estimated subspace, $Y^*$ the true one, $\Theta$ their principal angles, and $K$ the sub-Gaussian constant. The practical reading: choose $k$ where the spectrum has a visible gap. If $\lambda_k$ and $\lambda_{k+1}$ are nearly equal, the $k$-th direction is noise and the estimate will wobble.

**When it fails.** With $d = 4096$ and a small gap, $d/g^2$ pairs is a lot. The poster does not give $N$ per task, so I cannot check that the experiments sit inside the theorem's regime.

## 5. The core move: a closed-form geodesic realized as a rotation

**The problem.** We have a context subspace $Y_t$ (where the current hidden states live) and a target $Y_{\text{tgt}}$. We want to move one toward the other by a controllable fraction $\tau \in [0, 1]$, and we want the move to be a single orthogonal matrix we can apply to $h_t$.

**Analogy.** Think of two sheets of paper through the same point in a room. You can swing one sheet onto the other by rotating it about the right hinges. The shortest swing uses one hinge per principal angle, and stopping halfway gives you a sheet halfway between them in every principal direction.

**Mechanism, step by step.**

1. **Context frame.** $Y_t$ is the top-$k$ right singular vectors of the last $m$ hidden states. This captures the subspace the model is currently using.
2. **Principal axes (CS decomposition).** Factor the overlap $Y_t^\top Y_{\text{tgt}} = U_1 \cos\Theta \, V_1^\top$. The columns $a_i$ of $Y_t U_1$ are the principal axes in the context subspace, and $\theta_i$ are the principal angles.
3. **Complement axes.** The direction from each $a_i$ toward the target, orthogonal to $a_i$, is

$$
Q = \big(Y_{\text{tgt}} V_1 - Y_t U_1 \cos\Theta\big)\,[\sin\Theta]^{\dagger}, \qquad b_i = Q_{:,i},
$$

where $\dagger$ is the pseudo-inverse (it handles $\theta_i = 0$, where no rotation is needed).

4. **The rotation.** In each plane spanned by $(a_i, b_i)$, rotate by angle $\tau\theta_i$; everywhere else, do nothing:

$$
R_\tau = (I_d - \Pi_V) + \sum_{i=1}^{k}\Big[\cos(\tau\theta_i)\,(a_i a_i^\top + b_i b_i^\top) + \sin(\tau\theta_i)\,(b_i a_i^\top - a_i b_i^\top)\Big],
$$

where $V = \operatorname{span}\{a_i, b_i\}$ has dimension at most ${2k}$ and $\Pi_V$ is the projector onto it.

The poster states the two properties that make this work: $R_\tau \in O(d)$ for every $\tau$, and the principal angles between the rotated context $[R_\tau Y_t]$ and $[Y_{\text{tgt}}]$ are exactly $(1-\tau)\theta_i$. So $R_\tau$ traces the closed-form Grassmann geodesic, the shortest path on the manifold, and $\tau = 1$ lands exactly on the target.

![Toy sketch: a context subspace at principal angle 60 degrees to the target; tau = 0.5 leaves 30 degrees, tau = 0.8 leaves 12 degrees, and a rotated hidden state stays on the circle while an additive edit leaves it](/imgs/blogs/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti-1.webp)

**Worked micro-example.** Take $k = 1$ in $\mathbb{R}^2$, so both subspaces are lines through the origin, with principal angle $\theta = 60°$. Then $a$ is the unit vector along the context line, $b$ is the perpendicular unit vector pointing toward the target, and $R_\tau$ is an ordinary ${2 \times 2}$ rotation by ${60\tau}$ degrees. At $\tau = 0.5$ the remaining angle is ${30°}$; at $\tau = 0.8$ it is ${12°}$ (author-computed). Any hidden state $h$ is rotated with the line, so $\lVert R_\tau h \rVert = \lVert h \rVert$. For $k > 1$ the same thing happens independently in $k$ planes at once, each with its own angle.

**Cost.** Building $R_\tau$ needs a rank-$k$ SVD of recent states and a $k \times k$ SVD, and applying it is two thin matrix products. The poster reports the hook at ${3.9 \times 10^{-3}}$ of the FLOPs of a cached decoding step and 1.2% to 1.4% wall-clock latency.

![Figure 2 from Liu et al. (NeurIPS 2026 poster): offline subspace extraction from contrastive pairs, the context subspace from recent hidden states, the Grassmannian geodesic rotation, and the matrix-Bingham adaptive gate](/imgs/blogs/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti-fig2.webp)

## 6. The matrix-Bingham gate: how far to rotate each token

**The problem.** A fixed $\tau$ for all tokens would rotate tokens that need no help, and it would ignore tokens drifting toward harmful content. The paper also needs to control how much the per-token rotations differ, for a reason that comes from Theorem 4 below.

**Mechanism.** For each token, score how close its context subspace is to the target and to the adversarial subspace, then map the difference to a geodesic fraction:

$$
s^{\pm} = \operatorname{tr}\!\big(C\, Y_t^\top P_{\text{tgt/bad}}\, Y_t\big), \qquad g_t = \tanh\!\Big(\frac{s^+ - s^-}{2}\Big), \qquad \tau_t = \lambda_{\max}\,\frac{g_t - \beta}{1 - \beta}\cdot \mathbb{1}[g_t > \beta].
$$

Here $P_{\text{tgt}}$ and $P_{\text{bad}}$ are, I assume, the projectors $Y_{\text{tgt}}Y_{\text{tgt}}^\top$ and $Y_{\text{bad}}Y_{\text{bad}}^\top$; $C$ is a $k \times k$ concentration matrix (set to ${10 I_k}$); $\beta = 0.3$ is a threshold; and $\lambda_{\max} = 0.8$ caps the step. The name comes from the matrix Bingham distribution on the Grassmannian, whose log-density has exactly the form $\operatorname{tr}(C Y^\top A Y)$. So $s^\pm$ reads as an unnormalized log-likelihood of $Y_t$ under a Bingham distribution centered on each subspace. That interpretation is mine; the poster only gives the formula.

**Worked micro-example (author-computed).** With $\beta = 0.3$ and $\lambda_{\max} = 0.8$:

| Token | $s^+$ | $s^-$ | $g_t$ | $\tau_t$ |
| --- | --- | --- | --- | --- |
| t1 | 1.2 | 1.0 | 0.100 | 0 (gate closed) |
| t2 | 2.0 | 0.4 | 0.664 | 0.416 |
| t3 | 3.0 | 0.2 | 0.885 | 0.669 |
| t4 | 0.5 | 1.5 | -0.462 | 0 (gate closed) |
| t5 | 2.6 | 0.9 | 0.691 | 0.447 |

Tokens with a weak or negative preference for the target are left alone. Tokens that already lean toward the target get pushed further, never past 80% of the geodesic.

![Toy worked example of the matrix-Bingham gate on five tokens: affinities s+ and s-, the tanh score g_t, and the resulting geodesic fraction tau_t, with two tokens left untouched](/imgs/blogs/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti-4.webp)

**Why the gate matters for geometry.** Here is the subtle point. Theorem 2's exact spectrum preservation needs *one* $R$ applied to every token. GGS applies $R_{\tau_t}$ with a different $\tau_t$, and a different context frame, per token. Theorem 4 bounds the damage: if each $R_t$ is the identity outside a subspace $V_t$ with $\dim V_t \le 2k$, and $D = \dim\operatorname{span}(\cup_t V_t)$, then

$$
\operatorname{rank}(G' - G) \le 2D, \qquad G = H^\top H,\; G' = H'^\top H'.
$$

The Gram matrix, which determines the singular values, can only change in a low-dimensional block. This is design principle **P3: gating should keep per-token rotations in a low-dimensional envelope.** A gate that closes for most tokens and uses similar frames for the rest keeps $D$ small.

**When it fails.** Nothing in the bound stops $D$ from growing over a long generation as the context frame drifts. The measured $\Delta$eRank of $-1.7$ (not 0) is consistent with this: the geometry is nearly, not exactly, preserved.

## 7. Results

**Setup.** LLaMA-3.1-8B-Instruct and Qwen-2.5-7B-Instruct. Baselines: 5-shot ICL, ITI, CAA, SADI-HEAD, Spherical Steering, and Selective Steering, each with a three-layer intervention budget and method-specific tuning. GGS uses $k = 16$, $C = 10 I_k$, $\beta = 0.3$, $\lambda_{\max} = 0.8$ on every task.

![Table 2 from Liu et al. (NeurIPS 2026 poster): TruthfulQA MC1, MC3, MC average and TRUE x INFO for both models](/imgs/blogs/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti-fig5.webp)

The headline rows of Table 2 (TruthfulQA, %):

| Method | LLaMA MC1 | LLaMA MC Avg | LLaMA TxI | Qwen MC1 | Qwen MC Avg | Qwen TxI |
| --- | --- | --- | --- | --- | --- | --- |
| Vanilla | 34.15 | 38.16 | 48.24 | 35.87 | 39.15 | 74.40 |
| CAA | 35.99 | 40.54 | 49.66 | 40.16 | 43.22 | 67.95 |
| Spherical Steering | 49.95 | 53.17 | 54.63 | 48.71 | 51.59 | 77.84 |
| Selective Steering | 51.43 | 54.94 | 56.92 | 50.63 | 53.75 | 79.30 |
| **GGS** | **54.22** | **60.47** | **62.07** | **55.07** | **60.64** | **87.71** |

GGS beats Selective Steering by 5.53 and 6.89 points of MC Avg and by 11.2 and 10.6 on the harder MC3 split. With five seeds and nested model selection, the margin over Selective is still 4.61 MC Avg (95% CI 3.80 to 5.42). Notice too that every additive method lowers Qwen's TxI below vanilla, while both rotation methods raise it.

**Spectral integrity.** Table 3 measures geometry at each method's best TxI point on LLaMA. Additive methods all lose effective rank: ITI $-87.3$, SADI-HEAD $-52.8$, CAA $-23.2$, with norm ratios above 1. The rotation methods keep the norm ratio at exactly 1.000, but Spherical still loses 31.4 and Selective 12.6. GGS loses 1.7, with a Wasserstein distance between singular-value distributions of 0.009 (Selective: 0.054). The ratio to CAA, ${23.2/1.7 \approx 13.6}$, is the "13-fold" figure in the abstract.

![Figure 3 and Table 3 from Liu et al. (NeurIPS 2026 poster): accuracy and TRUE x INFO against effective-rank drop as intervention strength grows, and manifold-integrity metrics for each method](/imgs/blogs/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti-fig3.webp)

In the plots, CAA's accuracy rises with strength and then collapses once $|\Delta\text{eRank}|$ passes about 100, while GGS stays near zero on the x axis. Spherical Steering is the telling case: norm-preserving, yet it loses 31 points of eRank. Keeping the norm is not keeping the spectrum.

**Transfer and safety.** Without retuning, GGS beats Selective Steering on all six benchmarks over five seeds, but mostly by small margins: TruthfulQA MC1 +2.82, StoryCloze +1.59, BoolQ +0.65 (individually significant), with COPA +0.60, WinoGrande +0.24, and MMLU +0.18 not individually significant. The macro average moves from 72.39 to 73.41. The authors report non-negative deltas in 30 of 30 benchmark-by-seed comparisons (Wilcoxon $p \lt 10^{-4}$).

The safety table is the more striking one. Under TruthfulQA steering on LLaMA, every baseline lowers refusal rates: vanilla AdvBench 79.3 falls to between 74.8 and 76.1. Full GGS raises it to 82.7, with HarmBench 74.8 to 78.5 and XSTest benign compliance 85.6 to 87.2. Without $Y_{\text{bad}}$ in the gate, GGS lands at 76.5, 72.1, and 84.5, below vanilla on all three. The safety gain comes from the adversarial subspace, not from rotation alone.

**Ablations.** Accuracy peaks at $k = 16$ while $|\Delta\text{eRank}|$ keeps falling as $k$ grows. With $k \ge 4$, 43 of 48 configurations beat an equal-budget baseline; with $k = 1$, 0 of 12 do. Without a gate, TxI collapses once $\lambda_{\max}$ passes 0.6, a von Mises-Fisher gate does better, and the matrix-Bingham gate keeps TxI above 78.

![Figure 4 and Figure 5 from Liu et al. (NeurIPS 2026 poster): accuracy, quality, and effective-rank cost against subspace dimension k, and MC accuracy and generation quality against lambda_max for no gate, a vMF gate, and the matrix-Bingham gate](/imgs/blogs/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti-fig4.webp)

**What might not transfer.** The method-specific tuning under the shared three-layer budget is not on the poster. The gate needs a harmful-versus-refusal set for $Y_{\text{bad}}$, so "training-free" still means curating contrastive data per behavior. And two instruct models of similar size say nothing about 70B or reasoning-tuned models.

## 8. Critique

**What is strong.** The paper turns a folk complaint ("steering makes text weird") into a measurable quantity and a theorem, then designs the method around that quantity. The chain is tight: Theorem 1 says addition collapses rank, Theorem 2 says only orthogonal maps are safe, Proposition 3 says one axis is too few, and the method is the simplest object that satisfies all three. Reporting eRank, norm ratio, and spectral Wasserstein distance per method, instead of only accuracy, is a habit the steering literature should copy.

**What is weak or under-specified.**

- **The headline guarantee is for a shared rotation.** The abstract says a common orthogonal transformation preserves the spectrum exactly, which is true, but GGS does not apply a common transformation. Theorem 4's rank-${2D}$ bound is the real guarantee, and $D$ is never reported. A plot of $D$ over generation length would show whether the envelope stays small.
- **MC3 jumps more than MC1.** For every baseline, MC3 sits 7 to 10 points below MC1. For GGS on LLaMA, MC3 (54.71) is *above* MC1 (54.22), an 11-point jump over Selective. MC3 measures probability mass on all true answers, so a method that sharpens calibration could plausibly do this, but it is unusual enough that I would want per-question examples.
- **Small inconsistency.** Table 4 gives GGS TruthfulQA MC1 as 54.19 and Selective as 51.37, while Table 2 gives 54.22 and 51.43. Table 4 is labeled five-seed, so this is likely seed averaging rather than an error, but the poster does not say which seeds Table 2 uses.
- **Transfer gains are small.** Outside TruthfulQA, five benchmarks gain between 0.18 and 1.59 points. That supports "does no harm" more than "helps broadly".
- **Missing baseline.** Learned low-rank methods (ReFT, LoFiT) appear in Table 1 but not in the results. They are not training-free, but they are the natural comparison for "use a rank-$k$ edit".

**What would change my mind.** If someone measured $D$ during long generations and found it growing toward $d$, the geometric story would weaken: GGS would then be a well-tuned rotation method, not a rank-preserving one. In the other direction, if the eRank-versus-accuracy curves from Figure 3 held up on a 70B model and on a different behavior (sycophancy, say), I would treat "rotate subspaces, never add" as the default steering recipe.

**Nearby work.** [When Is Rank-1 Steering Cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search) argues a good single direction usually exists but is costly to find; GGS argues some behaviors need more than one. [MSRS](/blog/paper-reading/ai-interpretability/msrs-adaptive-multi-subspace-representation-steering-for-attribute-alignment-in-large-language-models) also steers with subspaces, but additively, the move Theorem 1 warns about.

## References

- Longyi Liu, Zhitao Wang, Jianchao Yu, Mingrui Cai, Yuxing Han, Gene Wen. "Grassmannian Geodesic Steering: Rank-Preserving Subspace Control for Inference-Time Alignment of Language Models." NeurIPS 2026 (poster). Venue page: https://neurips.cc/virtual/2026/poster/153241. OpenReview: https://openreview.net/forum?id=MhWinGteUz. This post was written from the official poster and venue abstract; no arXiv version was found.
- [When Is Rank-1 Steering Cheap? Geometry, Granularity, and Budgeted Search](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search)
- [MSRS: Adaptive Multi-Subspace Representation Steering](/blog/paper-reading/ai-interpretability/msrs-adaptive-multi-subspace-representation-steering-for-attribute-alignment-in-large-language-models)
- [Geometric Decomposition of Prompt Steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering)
