---
title: "Parameter Symmetries Determine Representational Geometry: When an RSM Can and Cannot Tell You What a Network Computes"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How function-preserving reparameterizations of a ReLU network reshape its representational similarity matrix through just three moves (add, duplicate, scale), why that freedom grows with width, and how a minimum-norm rule pins the geometry back down."
tags: ["paper-reading", "ai-interpretability", "representational-geometry", "parameter-symmetries", "representational-similarity-analysis", "identifiability", "overparameterization", "relu-networks", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Parameter Symmetries Determine Representational Geometry in Overparameterized Nonlinear Networks"
  authors: "Marvin Theiss, Lukas Braun, Andrew M. Saxe, Erin Grant"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2609.39078"
---

> [!tldr]
> - **Claim.** In one-hidden-layer nonlinear networks, every parameter symmetry the authors catalog (scaling, sign flips, zero groups, duplicates, linear and constant groups) touches the hidden representation through only three moves: **add** a feature, **duplicate** a feature, **scale** a feature.
> - **Mechanism.** That gives a closed form: the representational similarity matrix (RSM) splits into an **essential** part that every equivalent network must carry and an **auxiliary** part that the function does not constrain at all.
> - **Why it matters.** Two networks computing the *exact same function* can have nearly uncorrelated RSMs, and two networks computing *different* functions can have nearly identical ones. RSA, CKA and brain-to-model alignment all inherit this.
> - **Most surprising result.** The range of similarity scores reachable without changing the function grows strictly with width until it saturates, and the saturation limits do not depend on the function at all. With affinely independent probe inputs, correlations arbitrarily close to $+1$ and $-1$ with *any* reference are reachable.
> - **The rescue, and its limit.** Selecting the minimum-weight-norm network in each symmetry orbit removes all auxiliary features and weights each essential feature by its contribution to the output. Uniqueness needs extra conditions, and the theory covers one hidden layer.

## The problem: does the geometry of a representation reflect the computation?

Much of interpretability and computational neuroscience runs on one assumption: if you compute how similar a population's responses are across inputs and compare that structure with another system's, the comparison tells you something about the computation. Representational similarity analysis (RSA) in neuroscience, CKA in deep learning, and much of the [linear-representation](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis) program all lean on it.

The catch is that networks are degenerate: many parameter settings realize the same function, each with its own hidden activity. Braun et al. had already shown, for two-layer *linear* networks, a **double dissociation**: identical functions with different representational geometries, and identical geometries with different functions. If that held in nonlinear networks too, the whole project of reading computation off geometry would be on shaky ground.

This paper answers the question for nonlinear one-hidden-layer networks: the dissociation is real and grows with width, but a principled selection rule fixes it.

![Figure 1 from Theiss et al. (2026): (A) the catalog of parameter symmetries for one-hidden-layer networks; (B) six two-neuron ReLU solutions to XOR found by gradient descent, with RSM correlations showing the double dissociation](/imgs/blogs/parameter-symmetries-determine-representational-geometry-in-overparameterized-no-fig1.webp)

Panel B is the hook: gradient descent on XOR finds six two-neuron ReLU networks in two families. Solutions from opposite families compute different functions and have RSMs that are nearly uncorrelated ($\rho \approx 0$). Yet an overparameterized network computing *exactly* the same function as one of them can have an RSM nearly uncorrelated with its own family and highly correlated ($\rho \approx 1$) with the other family.

## Contributions

1. **An exact equivalence test.** A refined symmetry catalog plus orbit invariants that decide whether two networks, possibly of different widths, are symmetry-equivalent.
2. **Three feature primitives.** Every cataloged symmetry acts on the hidden-activation matrix through addition, duplication and scaling of feature rows.
3. **Essential versus auxiliary geometry.** A closed-form RSM decomposition, and a similarity range that grows strictly with width up to function-independent limits.
4. **Identifiability by minimum norm.** Under stated conditions, minimum-weight-norm selection yields a unique RSM that weights features by their contribution to the function.

## Method

### Setting: the RSM is a sum of one rank-one term per neuron

The network has $N_i$ inputs, $N_h$ hidden units and $N_o$ outputs. Writing $\bar{w}_j = (w_j, b_j)$ for neuron $j$'s incoming weights with its bias appended and $\bar{x} = (x, 1)$ for the input with a constant 1 appended, the network computes

$$
f_\theta(x) = \sum_{j=1}^{N_h} a_j\, \sigma(\bar{w}_j^\top \bar{x}),
$$

where $\sigma$ is any nonaffine activation, $a_j \in \mathbb{R}^{N_o}$ is neuron $j$'s readout column, and $\theta = (\sigma; W, b, A)$ is the full parameterization.

Feed in $P$ probe inputs. The hidden-activation matrix $H \in \mathbb{R}^{N_h \times P}$ has one row per neuron and one column per input. Its $j$-th row $v_j^\top = \sigma(\bar{w}_j^\top \bar{X})$ is neuron $j$'s response across all inputs; its $\mu$-th column is the population response to input $\mu$. The RSM is the $P \times P$ Gram matrix of the columns, and the key reorganization is to write it neuron by neuron:

$$
H^\top H = \sum_{j=1}^{N_h} v_j v_j^\top .
$$

Each neuron adds one rank-one matrix. The paper's lens is to watch each term as the network is reparameterized without changing $f_\theta$. Similarity to a reference RSM $N$ is then the Pearson correlation $\rho(M_\theta, N)$ between the strict upper-triangular entries of $M_\theta = H^\top H$ and of $N$, the standard RSA choice.

### Technique 1: orbits, and the invariant that decides equivalence

**The problem.** "These two networks are related by symmetries" is not a test you can run. You would have to construct the chain of moves or prove none exists.

**Intuition.** Think of payroll. You can split a job across two part-timers, or pay someone double for half the hours, and the total spend per job title stays the same. The paper finds the neuron equivalent of "total spend per job title".

**Mechanism.** Restrict to positively 1-homogeneous activations such as ReLU. Any such activation can be written $\sigma(z) = \delta|z| + mz$ with $\delta \neq 0$ (for ReLU, $\delta = m = \tfrac12$). So each neuron splits into a nonlinear part that depends only on its activation hyperplane $\bar{w}^\top \bar{x} = 0$, and a linear leftover. Group neurons by hyperplane: two neurons are in the same **parameter class** $q = [\bar{w}]$ if their incoming vectors are nonzero multiples of each other, including negative ones.

**The math.** Each class $q$ shares one normalized nonlinear feature $\phi_q(x) = \delta\,|z| / \lVert \bar{w} \rVert$ and carries an aggregate rescaled readout

$$
\beta_q(\theta) = \sum_{j \in J_q} \lVert \bar{w}_j \rVert\, a_j ,
$$

where $J_q$ indexes the neurons in class $q$. Everything linear (the $m z_j$ leftovers plus constant neurons) is collected into a residual map $r_\theta(x)$. The function then reads $f_\theta(x) = \sum_q \beta_q \phi_q(x) + r_\theta(x)$, and Proposition 3.3 says two networks are symmetry-equivalent **if and only if** they have the same $\beta_q$ for every class and the same residual $r_\theta$. A class is **essential** when $\beta_q \neq 0$; the set of essential classes is $E$.

**Worked example.** Take XOR solution 2 from the paper's Table G.1: inputs $(\pm 1, \pm 1)$, two neurons with angles ${3\pi/4}$ and ${7\pi/4}$, zero biases, unit gain, readouts $(1, 1)$. Writing $u_d = (x_2 - x_1)/\sqrt{2}$, it computes $\mathrm{ReLU}(u_d) + \mathrm{ReLU}(-u_d) - 1/\sqrt{2} = |u_d| - 1/\sqrt{2}$. The two incoming vectors are negatives of each other, so they form **one** class with $\beta_q = 1\cdot 1 + 1 \cdot 1 = 2$. The linear leftovers are $\tfrac12 u_d$ and $-\tfrac12 u_d$, which cancel, so $r_\theta = 0$. Any network with one class on that diagonal hyperplane, aggregate readout 2 and zero residual computes the same XOR function, whatever its width.

**When it fails.** This clean invariant is specific to positively homogeneous activations; other activation classes need the longer case analysis of Appendix B.4.

### Technique 2: every symmetry is add, duplicate or scale

**The problem.** The catalog in Figure 1A is a zoo; tracking each symmetry's effect on representations separately would be hopeless.

**Intuition.** At the level of the activation matrix $H$, these exotic moves are all built from three edits to rows: append some rows, copy some rows, or stretch some rows.

![Three ways to change the hidden-activation matrix H without changing the network's output, shown on XOR solution 2](/imgs/blogs/parameter-symmetries-determine-representational-geometry-in-overparameterized-no-1.webp)

**Mechanism.** The figure above runs all three on XOR solution 2, whose two feature rows are $v_1 = (0, 0, 1.41, 0)$ and $v_2 = (0, 1.41, 0, 0)$ across the four inputs.

- **Addition.** Append two neurons computing the same feature $u = \mathrm{ReLU}(x_1 + x_2 + 1) = (0, 1, 1, 3)$ with readouts $+1$ and $-1$. Their outputs cancel (a *zero group*), so $f$ is untouched, but $H$ gains rows.
- **Duplication.** Replace $v_1$ with two copies whose readouts are ${0.5}$ and ${0.5}$.
- **Scaling.** Multiply $v_1$ by $\alpha = 2$ and divide its readout by 2. ReLU is positively homogeneous, so ${2\,\mathrm{ReLU}(z) = \mathrm{ReLU}(2z)}$, and the product $\lVert \bar{w} \rVert a$ is preserved.

**The math.** Formally the three operators are $\mathcal{A}_U(H) = [H^\top, U^\top]^\top$ for appended features $U \in \mathbb{R}^{K \times P}$, $\mathcal{D}_\nu(H) = D_\nu H$ where the duplication matrix $D_\nu$ repeats row $i$ exactly $\nu_i$ times, and $\mathcal{S}_\alpha(H) = \mathrm{diag}(\alpha) H$. Proposition 4.1 maps each symmetry onto them: scaling and sign flips are feature scaling, duplicate groups are duplication, and zero groups and constant neurons are addition followed where needed by duplication.

Proposition 4.2 then gives the shape of *every* hidden-activation matrix in an orbit. For each essential class pick the unit-norm representative $\bar{w}_q$ and form its two orientations $f_q^{+} = \sigma(\bar{w}_q^\top \bar{X})$ and $f_q^{-} = \sigma(-\bar{w}_q^\top \bar{X})$, stacked as $F_E \in \mathbb{R}^{2|E| \times P}$. Then

$$
H = \mathrm{diag}(\alpha)\, D_\nu \begin{bmatrix} F_{E,I} \\ U \end{bmatrix}, \qquad \alpha \in \mathbb{R}^{N_h}_{>0},
$$

where $I$ selects at least one orientation for every essential class and $U$ holds distinct features from nonessential classes and constant neurons. In words: keep each essential hyperplane alive in at least one neuron, and otherwise bolt on, copy and rescale freely.

![Figure 2 from Theiss et al. (2026): (A) symmetries map onto addition, duplication and scaling, shown on hidden activations and RSMs; (B) the RSM of the resulting network splits into an essential part and an auxiliary part](/imgs/blogs/parameter-symmetries-determine-representational-geometry-in-overparameterized-no-fig2.webp)

**When it fails.** For activations that are neither even-linear nor constant-odd, or purely even or purely odd, the paper proves something stronger (Corollary 4.3): every *individual feature* of an irreducible network persists up to scaling. ReLU is even-linear ($|z|/2$ is even, $z/2$ is linear), so it only gets the weaker class-level guarantee. A ReLU network can swap a feature for its oppositely oriented twin.

### Technique 3: essential and auxiliary geometry

**The problem.** We now know what $H$ can look like. What does that do to the RSM, which is the thing RSA actually compares?

**Intuition.** The RSM is a weighted sum of one "fingerprint" per feature. The function pins down *which* fingerprints must appear, but the weights on them are free, and you may add extra fingerprints at will.

**The math.** Substituting Proposition 4.2 into $H^\top H$ gives Proposition 5.1:

$$
H^\top H = \underbrace{\sum_{\ell=1}^{|I|} \gamma_\ell\, f_\ell f_\ell^\top}_{\text{essential}} + \underbrace{\sum_{k=1}^{K} \gamma_{|I|+k}\, u_k u_k^\top}_{\text{auxiliary}}, \qquad \gamma = D_\nu^\top \alpha^{2} \in \mathbb{R}^{|I|+K}_{>0},
$$

where $f_\ell^\top$ are the rows of $F_{E,I}$, $u_k^\top$ the rows of $U$, and $\alpha^2$ the elementwise square. The weight $\gamma$ on each rank-one term is the sum of squared scalings over its copies. The proposition also says every strictly positive $\gamma$ is realizable at the same width. Addition creates auxiliary terms; duplication and scaling reweight any term.

![The RSM of the modified XOR network splits into an essential term fixed by the function and an auxiliary term the function does not constrain](/imgs/blogs/parameter-symmetries-determine-representational-geometry-in-overparameterized-no-2.webp)

**Worked example.** Continue with XOR solution 2 plus the zero group from the previous section. The essential term is $v_1 v_1^\top + v_2 v_2^\top = \mathrm{diag}(0, 2, 2, 0)$: it has no off-diagonal mass at all. The zero group's two copies of $u = (0,1,1,3)$ would contribute ${2\,uu^\top}$; scaling both rows by ${1/\sqrt{2}}$ (and their readouts by $\sqrt{2}$) brings the weight down to $\gamma = 1$, which is the version drawn above. Now take as reference $N = uu^\top$, the RSM of some other network that relies on the feature $u$. The strict upper triangle of the full RSM is $(0, 0, 0, 1, 3, 3)$, identical to that of $uu^\top$, so $\rho = 1$ exactly. The function never changed.

A short check, written by me rather than taken from the authors' repository, confirms the numbers on the unscaled zero group:

```python
import numpy as np

relu = lambda z: np.maximum(z, 0.0)
X = np.array([[-1, 1, -1, 1], [-1, -1, 1, 1]], float)   # XOR inputs, shape (2, 4)

def forward(W, b, a):
    H = relu(W @ X + b[:, None])        # hidden activations, (N_h, P)
    return a @ H, H                     # output (P,), H

def rsm_corr(M, N):
    iu = np.triu_indices(M.shape[0], k=1)  # strict upper triangle
    return np.corrcoef(M[iu], N[iu])[0, 1]

s = 1 / np.sqrt(2)
# XOR solution 2 (diagonal family): ReLU(u_d) + ReLU(-u_d), u_d = (x2 - x1)/sqrt2
W = np.array([[-s, s], [s, -s]]); b = np.zeros(2); a = np.array([1.0, 1.0])
f0, H0 = forward(W, b, a)

# Feature addition: a zero group computing u = ReLU(x1 + x2 + 1), readouts +1 and -1
W1 = np.vstack([W, [1, 1], [1, 1]]); b1 = np.r_[b, 1, 1]; a1 = np.r_[a, 1.0, -1.0]
f1, H1 = forward(W1, b1, a1)

u = relu(np.array([1, 1]) @ X + 1)
N = np.outer(u, u)                      # reference RSM of a net that uses feature u
print("same function:", np.allclose(f0, f1))            # True
print("rho(after, reference):", rsm_corr(H1.T @ H1, N)) # 1.0
```

One subtlety: the essential RSM alone has a constant strict upper triangle (all zeros), so its Pearson correlation is undefined. The paper excludes such RSMs explicitly.

This is the mechanism behind Figure 2B, where one opposite-family feature added through a zero group drags the full RSM toward the opposite family ($\rho \approx 1$).

### Technique 4: the similarity spread grows with width, then hits function-independent walls

**The problem.** Technique 3 shows one bad case. How bad can it get in general, and does extra width make it worse?

**Mechanism.** Fix an orbit and a reference RSM $N$. Let $S_{N_h}(N)$ be the set of Pearson correlations with $N$ reachable by networks of width $N_h$ in the orbit, and define the spread $\Delta_{N_h}(N) = \sup S_{N_h}(N) - \inf S_{N_h}(N)$, with $\Delta_\infty$ the spread over all widths.

**The math.** Proposition 5.2 says the reachable sets are nested, $S_{N_h} \subseteq S_{N_h + 1}$, and that

$$
\Delta_{N_h+1}(N) > \Delta_{N_h}(N) \iff \Delta_{N_h}(N) < \Delta_\infty(N).
$$

So every extra neuron strictly widens the range of attainable similarity scores until the orbit's ceiling is reached. Proposition 5.3 adds the striking part: $\inf S(N)$ and $\sup S(N)$ are **the same for every orbit**, depending only on the activation, the probe inputs $\bar{X}$ and $N$. They are reached at finite width.

![Schematic of how the attainable range of similarity scores widens with hidden width and saturates at the same bounds for two orbits that compute different functions](/imgs/blogs/parameter-symmetries-determine-representational-geometry-in-overparameterized-no-3.webp)

The figure above is a schematic, not paper data: two orbits computing different functions widen until both sit between the same walls. Two cases make the walls explicit:

| Condition | Upper limit | Lower limit | Width needed |
| --- | --- | --- | --- |
| $\mathrm{rank}(\bar{X}) = P$ (affinely independent probes, generic when $P \le N_i + 1$) | arbitrarily close to $+1$ | arbitrarily close to $-1$ | $N_h \ge N_h^\star + P(P-1)/2 - 1$ |
| $N$ is the RSM of *any* network with the same $\sigma$ on the same inputs | exactly 1 | not specified by this case | finite |

Here $N_h^\star$ is the minimum width in the orbit. For a hypothetical irreducible net with $N_h^\star = 2$ probed on $P = 4$ affinely independent inputs, that bound is ${2 + 6 - 1 = 7}$ neurons. The second row is the mechanism from Technique 3: import the reference network's features through zero groups, then amplify them by duplication and scaling until they dominate.

The first row matters for image models: with high-dimensional inputs and a modest probe set, $P \le N_i + 1$ holds easily, so the function alone forbids no RSA verdict.

**When it fails.** XOR itself does not meet the rank condition ($P = 4 > N_i + 1 = 3$), so the $\pm 1$ guarantee does not directly apply to the paper's own running example. The theorems are about what is *attainable* in an orbit, not what training finds.

### Technique 5: minimum-norm selection restores a unique geometry

**The problem.** If function does not fix geometry, maybe *how* a network was selected does. Weight decay prefers small weights.

**Intuition.** Positive scaling slides a neuron along a curve where the product of incoming norm and readout is constant. Minimizing the sum of squares on that curve picks the balanced point. Auxiliary neurons cost something and contribute nothing, so a cost-minimizer deletes them.

![Minimum weight norm picks the balanced point on each positive-scaling orbit and removes auxiliary neurons](/imgs/blogs/parameter-symmetries-determine-representational-geometry-in-overparameterized-no-4.webp)

**The math.** The minimum-weight-norm parameterization (MWNP) minimizes

$$
\Omega_W(\theta) = \lVert W \rVert_F^2 + \lVert b \rVert^2 + \lVert A \rVert_F^2 = \sum_j \left( \lVert \bar{w}_j \rVert^2 + \lVert a_j \rVert^2 \right) \ge \sum_j 2 \lVert \bar{w}_j \rVert \lVert a_j \rVert \ge 2 \sum_{q \in E} \lVert \beta_q \rVert ,
$$

where the first inequality is AM-GM (tight when $\lVert \bar{w}_j \rVert = \lVert a_j \rVert$) and the second is the triangle inequality on each class sum. Proposition 6.1 says that when a feasibility condition holds, the minimum is exactly ${2\sum_q \lVert \beta_q \rVert}$ and every MWNP has RSM

$$
M = \sum_{q \in E} \lVert \beta_q \rVert \left( t_q\, f_q^{+} (f_q^{+})^\top + (1 - t_q)\, f_q^{-} (f_q^{-})^\top \right),
$$

where $t_q \in [0, 1]$ is the share of class $q$'s readout given to the positive orientation. Two things vanish: auxiliary terms are gone, and each essential class is weighted by $\lVert \beta_q \rVert$, the **same invariant** that sets its contribution to the output. The only freedom left is the split $t$, which must reproduce the residual $r$. Corollary 6.2: if $m \neq 0$ and the matrices $\beta_q \bar{w}_q^\top$ are linearly independent, the split is unique and all MWNPs of at least that width share one RSM.

**Worked example.** In the figure above, a single neuron with $\beta = 2$ can sit anywhere on the hyperbola $\lVert \bar{w} \rVert \cdot a = 2$. At $(1, 2)$ the cost is ${1 + 4 = 5}$; at $(4, 0.5)$ it is ${16.25}$; at the balanced point $(\sqrt{2}, \sqrt{2})$ it is ${4 = 2\beta}$. Now apply Proposition 6.1 to XOR solution 2: one class, $\beta_q = 2$, $m = \tfrac12$, residual zero. The residual constraint $m(2t_q - 1)\beta_q \bar{w}_q^\top \bar{x} = 0$ forces $t_q = \tfrac12$. The MWNP RSM is ${2\,(\tfrac12 f^+ f^{+\top} + \tfrac12 f^- f^{-\top}) = \mathrm{diag}(0, 2, 2, 0)}$, which is exactly the original network's RSM, because that network already had $\lVert \bar{w}_j \rVert = a_j = 1$ and cost ${4}$. The zero group from Technique 3 raises the cost without changing $\beta$, so it can never be a minimizer.

Duplicates are harmless under this rule. Split neuron 1 of solution 2 into two copies with readout contributions of 0.5 each, both balanced at $\lVert \bar{w} \rVert = a = 1/\sqrt{2}$. The pair costs ${0.5 + 0.5 + 0.5 + 0.5 = 2}$, the same as the original neuron, and contributes ${(0.5 + 0.5)}\, f f^\top$, the same rank-one term with the same weight: the RSM does not move. The paper reports that all six analytical XOR solutions satisfy Corollary 6.2 (their Example F.5), so their MWNPs give one RSM at every width $N_h \ge 2$.

**When it fails.** The split $t$ need not be unique. Appendix F gives a ReLU tent function whose MWNP RSMs form a one-parameter family $M(t) = tM^+ + (1-t)M^-$, with distinct $t$ giving distinct RSMs. The companion minimum-*representation*-norm rule $\Omega_H = \lVert H \rVert_F^2 + \lVert A \rVert_F^2$ can fail to have a minimizer at all when one orientation of a class produces the zero feature on the probe set: the incoming weights can then grow forever while the readout shrinks to zero.

## Experiments and results

The empirical part is deliberately small: it shows that the Figure 1 solutions are what gradient descent finds, and supplies closed-form networks for the theory.

![Figure G.2 from Theiss et al. (2026): cluster medoids and maximally dissimilar members for each of the six solution types found by gradient descent on XOR](/imgs/blogs/parameter-symmetries-determine-representational-geometry-in-overparameterized-no-fig3.webp)

| Setup item | Value (Appendix G) |
| --- | --- |
| Task | XOR, $P = 4$ inputs $\{-1, +1\}^2$, BCE loss |
| Architecture | two ReLU neurons, scalar output plus output bias |
| Initialization | i.i.d. $U(-1/\sqrt{2}, 1/\sqrt{2})$, Equinox default |
| Optimizer | full-batch Adam, learning rate 0.1, ${10^7}$ steps |
| Seeds | 1000, of which 296 converged to loss below ${10^{-12}}$ |
| Clusters | 6, sizes 88, 83, 34, 34, 32, 25 |
| Compute | about 9 minutes on an Apple M4 CPU (10 cores, 16 GB) |

Clustering used a distance that quotients out positive scaling and neuron permutation. The two largest clusters (solutions 5 and 2, with 88 and 83 networks) are the ones whose two boundaries pass through the origin.

![Figure G.3 from Theiss et al. (2026): the six closed-form ReLU XOR solutions at unit gain; the top row is the diagonal family and the bottom row the anti-diagonal family](/imgs/blogs/parameter-symmetries-determine-representational-geometry-in-overparameterized-no-fig4.webp)

All six assign every data point a logit of magnitude ${1/\sqrt{2}}$, positive for label 1 and negative for label 0. In every solution the two incoming vectors are collinear, so each network is really a one-dimensional function of either the diagonal or the anti-diagonal projection. The families agree on the data but disagree off it, so they are different functions.

**What might not transfer.** Everything is one hidden layer; the paper says plainly it does not address cross-layer degeneracies. The symmetries preserve the function on the whole input domain, the strictest notion, so looser notions allow more freedom, not less. And the experiments use a four-point task, with no measurement of how far real trained networks drift into auxiliary features.

## Critique

**What is strong.** The feature-level reduction is the real contribution: a messy symmetry catalog collapses into three operations, which makes the RSM decomposition a two-line substitution. Proposition 5.3 is a sharp, quotable result: the *limits* of attainable similarity are blind to the function. The identifiability result is also honest about its conditions and provides its own counterexamples (the tent function and the $\Omega_H$ non-existence case).

**What is weak or underexplored.**

- **Attainable is not typical.** The theorems characterize the orbit, not the distribution that SGD with weight decay samples from it. Given Technique 5, a well-regularized network should sit near the minimum-norm geometry, which is the *good* case. The paper would be more actionable with a measurement of how far trained wide networks sit from their MWNP RSM.
- **Completeness is not claimed.** The symmetries need not exhaust all networks computing a function, so true degeneracy could be larger.
- **ReLU gets the weaker guarantee.** Being even-linear, it can trade a feature for its mirror image.
- **Missing ablation.** A sweep over width with weight decay on a non-toy task, reporting RSM correlation to the MWNP geometry, would connect the theory to practice directly.

**What would change my mind.** If someone trained wide ReLU MLPs with standard weight decay on a real dataset and found RSMs that varied across seeds as much as Proposition 5.3 allows, I would treat RSA comparisons of trained models as close to uninformative without a norm control. Conversely, if those RSMs clustered tightly around the minimum-norm geometry, I would read this paper as a warning about unregularized or adversarially reparameterized models, not about practice.

## What I'd build with this

These are my extrapolations, not claims from the paper.

1. **An RSA sanity check.** Project each model onto its minimum-weight-norm representative (rebalance neurons, drop zero groups) before comparing RSMs.
2. **An auxiliary-mass metric.** Report the share of $H^\top H$ coming from nonessential classes: a cheap signal that the geometry is decoration.
3. **Adversarial alignment audits.** The proof of Proposition E.7 is a recipe for faking alignment with a target geometry; brain-score style leaderboards should test against it.
4. **Deeper networks.** Which primitives survive composition across layers? That bears on the [Platonic representation hypothesis](/blog/paper-reading/ai-interpretability/position-the-platonic-representation-hypothesis): the paper argues that "harder tasks admit fewer solutions" cannot by itself explain convergent representations when model size grows with the task.

## References

- Theiss, M., Braun, L., Saxe, A. M., Grant, E. (2026). *Parameter Symmetries Determine Representational Geometry in Overparameterized Nonlinear Networks.* NeurIPS 2026. [arXiv:2609.39078](https://arxiv.org/abs/2609.39078), [NeurIPS poster page](https://neurips.cc/virtual/2026/poster/150568).
- Code: [github.com/mrvnthss/symmetries-representational-geometry](https://github.com/mrvnthss/symmetries-representational-geometry).
- Braun, L., Grant, E., Saxe, A. M. (2025). *Not all solutions are created equal: An analytical dissociation of functional and representational similarity in deep linear neural networks.* ICML 2025.
- Şimşek, B. et al. (2021). *Geometry of the loss landscape in overparameterized neural networks: Symmetries and invariances.* ICML 2021. Martinelli, F. et al. (2024). *Expand-and-Cluster: Parameter recovery of neural networks.* ICML 2024.
- Related on this site: [Position: The Platonic Representation Hypothesis](/blog/paper-reading/ai-interpretability/position-the-platonic-representation-hypothesis), [The Linear Representation Hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis).
