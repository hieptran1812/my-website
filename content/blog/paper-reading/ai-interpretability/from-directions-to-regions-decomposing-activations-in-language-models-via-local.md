---
title: "From Directions to Regions: Decomposing LLM Activations with a Mixture of Factor Analyzers"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How a 1996 statistics model, the Mixture of Factor Analyzers, carves an LLM's residual stream into Gaussian regions with their own low-rank axes, and why that beats sparse autoencoders on localization and steering benchmarks."
tags: ["paper-reading", "interpretability", "mixture-of-factor-analyzers", "activation-geometry", "sparse-autoencoders", "steering", "local-geometry", "llm", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "From Directions to Regions: Decomposing Activations in Language Models via Local Geometry"
  authors: "Or Shafran, Shaked Ronen, Omri Fahn, Shauli Ravfogel, Atticus Geiger, Mor Geva"
  venue: "ICML 2026"
  url: "https://arxiv.org/abs/2602.02464"
---

> [!tldr]
> - **Claim.** Instead of explaining an activation as a sparse sum of global directions (the sparse autoencoder recipe), explain it as *where it sits* (one of thousands of Gaussian regions, each with a centroid) plus *how it varies locally* (a 10-dimensional subspace attached to that region). The model that does this is a Mixture of Factor Analyzers (MFA), fit by gradient descent on 100M activations.
> - **Why it matters.** Curved, multi-dimensional concepts get smeared across many unrelated SAE features. A mixture of local low-rank Gaussians can tile a curve, and its two pieces (centroid and offset) turn out to be readable and causally usable.
> - **Most surprising result.** An unsupervised method beats the supervised masking baseline on 5 of 6 RAVEL localization tasks, beats the state-of-the-art supervised DAS on the Continent task for both models, and roughly doubles the median steering score of Gemma Scope SAEs on Gemma-2-2B.
> - **Where it fails.** Reconstruction error is worse than SAEs, it has no answer for out-of-distribution activations, bigger K does not improve steering, and the interpretability comparison against SAEs uses different labelling procedures for the two methods.

## The problem: directions assume the world is flat

Most activation decomposition today rests on one geometric bet. A concept is a direction in the residual stream, and an activation is a sparse weighted sum of such directions. The [linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis) supplies the evidence, and sparse autoencoders (SAEs) supply the tooling.

The bet breaks when a concept is curved. Days of the week sit on a circle, not a line, as [Engels et al. showed](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear). A circle needs at least two directions, and an SAE has no built-in way to say "these two features belong together". You end up with feature splitting and absorption, the pathologies [Chanin et al. catalogued](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders), and a post-hoc search for which directions form one concept.

Shafran and colleagues change the unit of analysis. Rather than global directions, they model the residual stream as a collection of **regions**, each a Gaussian blob with its own center and its own few axes of variation. A curve that no single line follows can still be covered by several small, tilted blobs, each locally flat.

![Figure 1 from Shafran et al. (2026): MFA carves the activation space into Gaussian regions (left, an emotions neighborhood tiled by several components) and equips each region with a low-dimensional subspace (right)](/imgs/blogs/from-directions-to-regions-decomposing-activations-in-language-models-via-local-fig1.webp)

The left panel of Figure 1 is the whole pitch in one picture. An "emotions" neighborhood in activation space is not one blob but a constellation: separate Gaussians for love, anger, surprise, exhaustion and happiness. Zoom into one of them (right panel) and it has its own axes, where moving one way reads as "laughed, smiles" and another as "tears, crying".

![Left: one global direction cuts straight through a curved concept and loses its ends. Right: four local Gaussian regions, each with a centroid and a short local axis, tile the same curve](/imgs/blogs/from-directions-to-regions-decomposing-activations-in-language-models-via-local-1.webp)

The sketch above shows the geometric failure the paper is reacting to. On the left, one straight direction passes through the middle of a crescent-shaped concept, and points near the tips sit far from the line. On the right, four ellipses with centroids $\mu_1, \ldots, \mu_4$ follow the bend, and each carries a short axis $w_k$ that points along the local tangent.

## Building block 1: Factor analysis, a Gaussian with a few long axes

**The problem.** We want a probability model of activations in $\mathbb{R}^d$ (with $d = 4096$ for Llama-3.1-8B) that captures the few directions along which they really vary, without paying for a full $d \times d$ covariance matrix.

**The analogy.** A cloud of points in a warehouse that mostly drifts along two aisles. Factor analysis says: describe the aisles explicitly, and treat every other wiggle as independent per-axis jitter.

**The mechanism.** Each observed vector is a low-dimensional latent vector pushed up into the big space, plus noise:

$$
x = W z + \epsilon, \qquad z \sim \mathcal{N}(0, I_R), \qquad \epsilon \sim \mathcal{N}(0, \Psi)
$$

Here $x \in \mathbb{R}^d$ is one activation, $z \in \mathbb{R}^R$ is the latent factor vector with $R \ll d$, $W \in \mathbb{R}^{d \times R}$ is the **loading matrix** (column $j$ says how every observed dimension moves when factor $j$ moves), and $\Psi$ is a diagonal $d \times d$ noise covariance. Integrating out $z$ gives the covariance

$$
C = W W^\top + \Psi
$$

which is "a few long axes" ($W W^\top$, rank $R$) plus "a little isotropic-ish fuzz" ($\Psi$). Storage drops from $d^2$ numbers to $dR + d$.

One subtlety the paper leans on later: $W$ is only defined up to rotation. For any orthogonal $Q$, $(WQ)(WQ)^\top = W W^\top$, so $WQ$ gives the same covariance. What FA identifies is the **subspace** $\text{span}(W)$, not its individual columns. That is why the authors refuse to interpret single loading columns in isolation and talk about subspaces instead.

## Building block 2: A mixture of them, so each region gets its own axes

**The problem.** One FA has one center and one set of axes for the whole space. LM activations are not one blob: prior work (Cai et al., 2021; Lee et al., 2025) found that they cluster semantically, with low intrinsic dimension inside each cluster.

**The mechanism.** Add a discrete latent $\omega \in \{1, \ldots, K\}$ that picks which factor analyzer generated the sample. Conditioned on $\omega = k$:

$$
x = \mu_k + W_k z_k + \epsilon, \qquad C_k = W_k W_k^\top + \Psi
$$

Each component has its own mean $\mu_k \in \mathbb{R}^d$ (the region's center), its own loadings $W_k \in \mathbb{R}^{d \times R}$ (the region's local axes), and all components share one diagonal $\Psi$. The marginal density is a weighted sum with mixture weights $\pi_k$:

$$
p(x) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}(x \mid \mu_k, C_k)
$$

The footnote-level insight is that MFA is a low-rank Gaussian mixture model. A full-covariance GMM with 32K components in 4096 dimensions would need 32K matrices of 16.7M entries each, which is absurd. With $R = 10$, each component costs about 45K numbers for $\mu_k$ and $W_k$ together. (That arithmetic is mine, from the stated $d$ and $R$.)

**Training.** Parameters $\theta = \{\mu_k, W_k, \Psi, \pi\}$ are fit by minimizing the batch negative log-likelihood with gradient descent, not the classic EM algorithm:

$$
\mathcal{L}(\theta) = -\frac{1}{B} \sum_{i=1}^{B} \log \sum_{k=1}^{K} \pi_k \, \mathcal{N}(x_i \mid \mu_k, C_k)
$$

where $B$ is the batch size. This single loss learns the clustering (where the $\mu_k$ go) and the local axes (how each $W_k$ tilts) jointly. Initialization matters: the means start at K-means centroids computed on a 4M-activation sample, weights start uniform at $\pi_k = 1/K$, loadings start as standard Gaussian noise, and $\Psi$ starts as the identity. In the appendix, K-means initialization converged in a similar number of steps to random-point initialization (28,008 versus 26,136 gradient steps) while fully random means took 38,880 steps and ended with centroids bunched far closer together.

## Building block 3: Decomposing one activation into "where" and "how"

**The problem.** Given a trained MFA and a fresh activation $x$, produce an interpretable breakdown, the way an SAE produces a sparse code.

**Step one, which region.** Bayes' rule gives each component's **responsibility** for $x$:

$$
R_k(x) = p(k \mid x) = \frac{\pi_k \, \mathcal{N}(x \mid \mu_k, C_k)}{\sum_{i} \pi_i \, \mathcal{N}(x \mid \mu_i, C_i)}
$$

The appendix describes MFA as effectively committing to one component per activation, so in practice a single $R_k$ takes nearly all the mass.

**Step two, where inside the region.** Subtract the center and ask which latent coordinates best explain the residual. The FA posterior mean is

$$
\hat{z}_k = Z_k (x - \mu_k), \qquad Z_k = \left(I_R + W_k^\top \Psi^{-1} W_k\right)^{-1} W_k^\top \Psi^{-1}
$$

$Z_k$ is an $R \times d$ matrix. The inverse term is only $R \times R$ (10 by 10), so this is cheap. Read it as a noise-weighted projection onto the loadings, followed by a shrinkage toward zero: the $I_R$ term pulls $\hat{z}_k$ toward the prior mean, more so when the noise is large relative to the loadings.

**Step three, put it back together.** Stack every centroid and every loading into one dictionary, and every responsibility and scaled coordinate into one code vector:

$$
x \approx A \, b(x), \qquad A = \left[\mu_1 \mid W_1 \mid \cdots \mid \mu_K \mid W_K\right], \qquad b(x) = \begin{bmatrix} R_1(x) \\ R_1(x)\, \hat{z}_1(x) \\ \vdots \\ R_K(x) \\ R_K(x)\, \hat{z}_K(x) \end{bmatrix}
$$

$A$ has $K(1+R)$ columns and $b(x)$ has $K(1+R)$ entries. With $K = 32{,}000$ and $R = 10$ that is 352,000 dictionary columns, but because responsibilities are peaked, almost all of $b(x)$ is near zero. Structurally this looks like an SAE (a big dictionary, a sparse code), with one crucial difference: the code is **grouped**. Columns come in blocks of one centroid plus its ten local axes, and a block switches on as a unit.

### A worked example in two dimensions

Take $d = 2$, $R = 1$, $K = 2$, shared noise $\Psi = 0.25 \, I$, equal weights. Component 1 has $\mu_1 = (2, 1)$ and loading $w_1 = (1, 1)$. Component 2 sits far away at $\mu_2 = (-1, 3)$ with $w_2 = (1, 0)$. The activation is $x = (3, 2.4)$.

![Worked example: a 2-component MFA in 2D. The activation is explained by a hop to centroid mu1 plus a short slide along the local loading w1, landing within a small residual of x](/imgs/blogs/from-directions-to-regions-decomposing-activations-in-language-models-via-local-2.webp)

1. **Responsibilities.** Component 1's covariance is $C_1 = \begin{bmatrix} 1.25 & 1 \\ 1 & 1.25 \end{bmatrix}$, elongated along $(1,1)$. Evaluating both Gaussians at $x$ gives densities of about 0.0954 and 0.00023, so $R_1 = 0.998$ and $R_2 = 0.002$. The activation belongs to region 1.
2. **Local coordinate.** $x - \mu_1 = (1, 1.4)$. A plain projection onto $w_1$ gives $\frac{(1)(1) + (1.4)(1)}{\|w_1\|^2} = \frac{2.4}{2} = 1.2$. The FA posterior mean shrinks that: $w_1^\top \Psi^{-1} w_1 = 8$, so the factor is ${8 / (1 + 8) = 8/9}$ and $\hat{z}_1 = 1.07$.
3. **Reconstruction.** $\mu_1 + w_1 \hat{z}_1 = (3.07, 2.07)$. The residual is $(-0.07, 0.33)$, which is mostly the part of $x - \mu_1$ perpendicular to the loading.
4. **What the offset buys.** Squared error with the centroid alone (what K-means would give) is ${1^2 + 1.4^2 = 2.96}$. With the local offset it is ${0.07^2 + 0.33^2 \approx 0.12}$.

That two-segment path, a hop to the region and a slide along its axis, reappears in the SAE comparison below.

## What the regions look like in real models

The authors train 12 MFAs: Gemma-2-2B at layers 6 and 18, Llama-3.1-8B at layers 8 and 22 (roughly one third and two thirds of depth), each at $K \in \{1\text{K}, 8\text{K}, 32\text{K}\}$, with $R = 10$ fixed. Each is trained on 100M residual-stream activations from The Pile.

![Figure 2 from Shafran et al. (2026): two MFA Gaussians in Llama-3.1-8B plotted on three of their own loadings. A: a broad region spanning movie genres. B: a narrow region centered on the token National](/imgs/blogs/from-directions-to-regions-decomposing-activations-in-language-models-via-local-fig2.webp)

Two kinds of region appear. **Broad** Gaussians cover a theme, like the genres region in panel A, where the loadings separate romance, comedy, fantasy and horror. **Narrow** Gaussians concentrate on a lexical pattern, like the region for the single token "National" in panel B, where the loadings separate National Security, National sport teams and National Register.

The decomposition is also causal, at least qualitatively. Steering toward the genres centroid promotes tokens like thriller, horror, sitcom and romance. Steering along its loadings refines that: one axis promotes fantasy, RPG and realms, another sitcom, TV and series, a third detective, espionage and spy. For "National", the centroid promotes Association, Institute and Museum, while individual axes promote Register and Historic, League and Hockey, or Commission and Congress.

![Figure 3 from Shafran et al. (2026): (a) share of broad versus narrow regions per model and K; (b) share of semantic versus syntactic loadings, split by region type](/imgs/blogs/from-directions-to-regions-decomposing-activations-in-language-models-via-local-fig3.webp)

The paper reports annotating 600 sampled Gaussians, each labelled from 25 high-likelihood contexts by a GPT-5-mini pipeline that was validated against graduate-student annotators. Loadings are labelled from the 12 contexts at each extreme of a latent coordinate. Three patterns stand out in Figure 3:

- **Models differ.** Gemma's regions skew narrow and token-driven as K grows. Llama's stay mostly broad and semantic even at 32K components. The authors suggest normalization and attention differences may explain this; it is not tested.
- **Bigger K means narrower regions** in both models, but also more semantic loadings, so the local variation becomes more context-dependent.
- **Narrow regions vary syntactically, broad ones semantically.** A narrow "in" region varies by case and punctuation; a broad emotions region varies by meaning.

### Concepts as constellations of Gaussians

If concepts are curved, one Gaussian will not hold a whole one. The authors build a k-nearest-neighbour graph over centroids (Euclidean distance) and walk it with breadth-first search. The emotions neighborhood in Figure 1 came from exactly this.

To check that neighbours really share meaning, they took 670 components from the 8K MFAs, found each one's three nearest neighbours, and asked an LLM judge how many shared the theme. 61% had at least one same-theme neighbour, 36% had at least two, and 20% had all three. That supports the "constellation" reading, though the paper gives no random-neighbour baseline, so we do not know how often three random components would share a theme by chance.

## MFA versus SAE: two ways to build the same vector

Both methods are generative decompositions. A good one should be *simple*: each activation explained by a few readable parts.

![Figure 4 from Shafran et al. (2026): cumulative reconstruction paths in the top three PCA directions. MFA (purple and blue) takes two segments, centroid then loading; SAEs (orange and yellow) accumulate many small feature additions](/imgs/blogs/from-directions-to-regions-decomposing-activations-in-language-models-via-local-fig4.webp)

Figure 4 plots the reconstruction as a path, adding components largest first. The SAE path is a long wander assembled from many small steps. The MFA path is two straight segments, the same shape as our 2D worked example: centroid, then local offset.

To score readability they define the **interpretability fraction**. Write the decomposition as $\hat{x} = \sum_i v_i$, where for MFA $v_1 = \mu_k$ and $v_2 = W_k \hat{z}_k$, and for an SAE each $v_j = a_j f_j$ is an active feature's contribution. With $I$ the set of parts labelled interpretable,

$$
\text{IF}(x) = \frac{\sum_{i \in I} \|v_i\|_2}{\sum_i \|v_i\|_2}
$$

So IF is the share of reconstruction magnitude that a human can explain. On 50 Pile activations per setting, MFA scores an average IF of 0.96 against 0.29 for SAEs (both reported with ±0.2 spread). The authors also report that on average 75% of active SAE features were not interpretable from the context.

Treat that gap with care. The two methods were labelled differently. SAE features are judged by whether a Neuronpedia description relates to the context, scored by an LLM judge (agreement with humans $\kappa = 0.61$). MFA's local term is judged by human annotators asking whether $\hat{z}_k$ places $x$ in a coherent cluster of neighbours. Those are different questions with different raters, and the MFA one has only two parts to label instead of dozens.

The appendix also concedes the reconstruction trade-off: SAEs reach lower mean squared error than MFA at every setting. MFA commits to one region and a 10-dimensional offset, while an SAE can pick any sparse support per input. MFA does beat a centroid-only K-means baseline, which has 1.3 to 1.5 times higher error, so the loadings do carry real structure.

## Evaluation 1: Causal localization on MIB

**The test.** The MIB benchmark asks whether a method's basis isolates a causal variable: intervene on just the selected components and see if the model's behavior flips as predicted. RAVEL tests entity attributes (Continent, Country, Language). MCQA tests a positional pointer in multiple-choice answering.

**The protocol.** Desiderata-Based Masking (DBM) learns a sparse mask over a method's basis, selecting the components that best carry the variable. The authors run DBM on top of MFA's centroids and loadings, which is how SAEs are evaluated on MIB. Baseline numbers are copied from the MIB paper. The MFAs for this experiment are trained on the MIB training split (400 epochs, batch 256, learning rate ${10^{-3}}$, with $R$ of 10 or 20 for RAVEL).

| Model | Task | PCA | SAE | **MFA** | DBM (sup.) | DAS (sup.) |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma-2-2B | Continent | 70.0 | 71.7 | **85.7** | 69.7 | 84.2 |
| Gemma-2-2B | Language | 56.0 | 58.9 | **64.0** | 58.0 | 69.7 |
| Gemma-2-2B | Country | 53.0 | 56.1 | **60.0** | 65.0 | 67.7 |
| Gemma-2-2B | MCQA | 77.9 | 64.9 | **80.2** | 82.1 | 92.0 |
| Llama-3.1-8B | Continent | 74.0 | 70.6 | **81.6** | 78.1 | 81.1 |
| Llama-3.1-8B | Language | 57.0 | 56.8 | **67.3** | 63.1 | 69.1 |
| Llama-3.1-8B | Country | 54.0 | 57.6 | **62.8** | 60.4 | 64.1 |
| Llama-3.1-8B | MCQA | 74.3 | 65.6 | **70.5** | 75.0 | 91.7 |

*Table 2 from Shafran et al. (2026), accuracy (%). DBM and DAS are supervised.*

On RAVEL, MFA beats PCA and SAEs by 3 to 16 points in every cell and beats supervised DBM in 5 of 6 cases (the exception is Gemma Country, 60.0 against 65.0). On Continent it edges out DAS, the supervised state of the art, for both models. MCQA is weaker: on Llama, MFA trails PCA (70.5 against 74.3), and DAS leads the best unsupervised score by 12 points on Gemma and 17 on Llama.

![Ablation on Gemma-2-2B: restricting DBM to MFA centroids leaves RAVEL accuracy unchanged but cuts MCQA from 80 to 39](/imgs/blogs/from-directions-to-regions-decomposing-activations-in-language-models-via-local-4.webp)

The ablation is the most informative result in the paper. Restrict DBM to centroids only, throwing away the loadings, and RAVEL barely moves (Continent 86, Language 64, Country 59). MCQA collapses from 80% to 39%. Entity attributes like "this city is in Asia" are carried by *which region* an activation is in. The positional pointer in MCQA lives in the *within-region offset*. That is direct evidence that both halves of the decomposition do work, and that they do different work.

## Evaluation 2: Steering with centroids

**The interventions.** For a hidden state $x$ at the last position, pick a component with centroid $\mu$ and loadings $W$:

$$
f_\mu(x) = (1 - \alpha)\, x + \alpha \mu, \qquad f_w(x) = x + W v
$$

with $\alpha \in [0, 1]$ and $v \in \mathbb{R}^R$. The asymmetry is deliberate. A centroid is an absolute location, so you *interpolate* toward it. Loadings describe displacements within the centered space around $\mu$, so you *add* them.

![Two steering moves: interpolating from x toward the centroid mu (alpha from 0 to 1) versus sliding an in-region activation along a loading direction](/imgs/blogs/from-directions-to-regions-decomposing-activations-in-language-models-via-local-3.webp)

Why interpolate rather than add? Adding a direction to $x$ can push it arbitrarily far, out past the edge of any region the model ever produces. Interpolation keeps the result on the segment between $x$ and a point the model actually visits, so at $\alpha = 1$ you land exactly on the centroid of a real region. My reading is that this is a large part of why fluency holds up; the paper does not isolate that factor.

**The protocol.** Following the AxBench recipe of Wu et al. (2025), steer the prompt "I think that" with 15 values of the coefficient, sample 8 completions each, and have GPT-4o-mini rate concept alignment and fluency on a 0 to 2 scale. The score is the harmonic mean, best over the sweep. 250 random centroids or features per setting, two layers per model, compared against Gemma Scope and Llama Scope SAEs, DiffMeans, ReFT-r1 and prompting. For SAEs, both signs are tried and the better one kept.

![Figure 5 from Shafran et al. (2026): steering scores across layers for SAEs, DiffMeans, prompting, ReFT-r1 and MFAs with 1K, 8K and 32K components](/imgs/blogs/from-directions-to-regions-decomposing-activations-in-language-models-via-local-fig5.webp)

MFA roughly doubles the median score over SAEs on Gemma-2-2B and lifts it by about a third on Llama-3.1-8B, with Llama layer 8 the exception that drags the average down. The paper attributes the gain mainly to higher concept scores. Supervised ReFT-r1 and plain prompting still beat every unsupervised method, so MFA narrows the gap rather than closing it.

Capacity does not help: 1K, 8K and 32K components steer about equally well. The authors' explanation: more components split broad concepts into narrower Gaussians, each still well described, so per-centroid quality stays flat.

## What is load-bearing, and what might not transfer

- **The 100M-activation fit.** MFA models the distribution it was trained on. The appendix states it plainly: an activation from a rare or out-of-distribution region gets assigned to the nearest component even when none fits, with high reconstruction error. An SAE degrades more gracefully here because it can combine features freely.
- **Uniform rank.** Every component gets $R = 10$. A narrow "National" region and a broad "emotions" region surely have different intrinsic dimensions. The paper calls $R = 10$ a conservative approximation, but never tests adaptive rank.
- **Concept descriptions.** Steering scores depend on each centroid's or feature's description: MFA's come from the authors' pipeline, SAE's from Neuronpedia. Weaker descriptions would depress SAE concept scores on their own.
- **Inference cost.** Computing responsibilities means evaluating all K Gaussians on every activation. The low-rank-plus-diagonal covariance keeps each evaluation cheap (my note: by the Woodbury identity it is linear in $d$), but it is still K of them, versus one matrix multiply for an SAE encoder.

## Critique

**What is strong.** The geometric argument is clean and old in the best way: a well-understood 1996 model, scaled to 32K components and 100M points, used for exactly the failure it was built for. The decomposition is genuinely simple, two parts per activation, and the centroid-only ablation shows those parts carry *different* causal variables. Code and all 12 trained MFAs are released.

**What is weak.**

- The interpretability fraction compares an LLM-judged SAE rubric against a human-judged MFA rubric. A same-rater, same-question comparison would be far more convincing.
- No random-neighbour baseline for the constellation statistic (61% of components have at least one same-theme neighbour).
- No comparison against other structured dictionaries that address the same problem, such as group-sparse SAEs or the unsupervised multi-subspace method of [Huang and Hahn](/blog/paper-reading/ai-interpretability/decomposing-representation-space-into-interpretable-subspaces-with-unsupervised-learning), which the paper cites but does not benchmark.
- The steering evaluation uses only centroids. The loadings, which the ablation shows are essential for MCQA, never get a quantitative steering test.

**The missing ablation.** A plain Gaussian mixture with diagonal covariance, or K-means centroids alone, evaluated on the same steering benchmark. If K-means centroids steer as well as MFA centroids, the steering result is about "steer toward real cluster centers", not about local geometry.

**What would change my mind.** If K-means centroids at the same K match MFA's steering scores, I would credit the steering result to interpolation toward data-supported points rather than to the factor-analysis structure. Conversely, if a same-rater interpretability study keeps MFA near 0.9 and SAEs near 0.3, the "regions beat directions" claim becomes hard to argue with.

## References

- Shafran, Ronen, Fahn, Ravfogel, Geiger, Geva. *From Directions to Regions: Decomposing Activations in Language Models via Local Geometry.* ICML 2026. [arXiv:2602.02464](https://arxiv.org/abs/2602.02464) · [ICML poster page](https://icml.cc/virtual/2026/poster/63757)
- Code and trained MFAs: [github.com/ordavid-s/decomposing-activations-local-geometry](https://github.com/ordavid-s/decomposing-activations-local-geometry)
- Ghahramani and Hinton. *The EM Algorithm for Mixtures of Factor Analyzers.* 1996.
- Related on this site: [Not All Language Model Features Are One-Dimensionally Linear](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear) · [A is for Absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders) · [The Linear Representation Hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis)
