---
title: "Constrained Belief Updates: Why Attention Draws Its Own Fractal Before the MLP Draws Bayes"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How a one-layer transformer trained on a three-state hidden Markov model turns recursive Bayesian inference into a parallel sum of decayed token vectors in the probability simplex, and how that one equation predicts the attention pattern, the OV vectors and the embeddings."
tags: ["paper-reading", "ai-interpretability", "mechanistic-interpretability", "belief-state-geometry", "computational-mechanics", "attention", "representation-geometry", "hidden-markov-models", "spectral-analysis", "icml-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Constrained Belief Updates Explain Geometric Structures in Transformer Representations"
  authors: "Mateusz Piotrowski, Paul M. Riechers, Daniel Filan, Adam S. Shai"
  venue: "ICML 2025"
  url: "https://arxiv.org/abs/2502.01954"
---

> [!tldr]
> **The claim.** A transformer trained on next-token prediction must, in principle, run Bayesian belief updating, which is recursive. Attention is parallel. Piotrowski, Riechers, Filan and Shai show that the first attention layer resolves the conflict by computing a *constrained* belief: the stationary distribution plus one independent, exponentially decayed correction per past token, all inside the probability simplex.
>
> **Why it matters.** That single equation predicts, before you look at the weights, the attention pattern (decay as $\zeta^{n}$ with $\zeta = 1 - 3x$), the direction and magnitude of every OV vector, and the token embeddings. The weird fractal seen after attention stops being a curiosity and becomes a derivable object.
>
> **Most surprising.** When the hidden chain's eigenvalue goes negative, the ideal attention weights must alternate in sign. Softmax cannot do that, so the model recruits a second head with a flipped OV vector, exactly as the theory requires.
>
> **Where it stops.** Everything is on Mess3, a three-state synthetic HMM, with one- and four-layer models of width 64. The MLP step from constrained belief to full belief is observed, not explained.

Most interpretability papers find a structure and then ask what it means. This one starts from what an optimal predictor *must* represent, adds the one constraint attention imposes, derives the geometry the network should learn, and then checks.

The paper builds directly on Shai et al.'s earlier result that [transformers represent belief state geometry in their residual stream](/blog/paper-reading/ai-interpretability/transformers-represent-belief-state-geometry-in-their-residual-stream). That work showed *what* the final layer represents. This one explains *how* the first attention layer gets partway there, and why its intermediate picture looks different.

## The setup: Mess3 and the belief simplex

The data comes from **Mess3**, a hidden Markov model with three hidden states $S = \{1, 2, 3\}$ and three tokens $Z = \{0, 1, 2\}$. Two knobs control it:

- $\alpha \in [0, 1]$: how strongly each state prefers its own token. High $\alpha$ means a token is a loud clue about the state.
- $x \in [0, \tfrac{1}{2}]$: how often the chain jumps between states. Low $x$ means states persist.

The model is described by three *labeled transition matrices* $T^{(z)}$, one per token. Entry $T^{(z)}_{s,s'} = \Pr(Z_{t+1} = z, S_{t+1} = s' \mid S_t = s)$ is the probability of moving from state $s$ to $s'$ while emitting token $z$. Summing out the token gives the plain hidden-state transition matrix $T = \sum_z T^{(z)}$.

An optimal predictor does not need to remember the whole context. It needs one thing: a probability distribution over which hidden state the process is in now. That distribution is a row vector $\eta$ with three non-negative entries summing to one, so it is a point in a triangle, the **2-simplex**. Each corner is certainty about one state; the center is total ignorance.

![Figure 1 from Piotrowski et al. (2025): (A) the Mess3 HMM, (B) the ground-truth belief geometry, (C) a one-layer transformer with intermediate and final activations marked, (D) PCA of the final residual stream (left) matching B, and of the intermediate stream after attention (right) showing a different fractal](/imgs/blogs/constrained-belief-updates-explain-geometric-structures-in-transformer-represent-fig1.webp)

The panel that drives the whole paper is D. After the MLP, PCA of the residual stream reproduces the belief fractal in B, which is the earlier finding. But the snapshot *after attention and before the MLP* is a different, intricate fractal. Why that shape, and how does attention build it?

### The full Bayesian update

When the observer sees token $z$, it updates its belief by Bayes' rule:

$$
\eta' = \frac{\eta \, T^{(z)}}{\eta \, T^{(z)} \mathbf{1}}
$$

Here $\eta$ is the current belief (a ${1} \times 3$ row vector), $T^{(z)}$ is the ${3} \times 3$ labeled matrix for the observed token, and $\mathbf{1}$ is the ${3} \times 1$ column of ones, so the denominator is just the normalizer. Starting from the stationary distribution $\pi$ (the left eigenvector of $T$ with eigenvalue 1, so $\pi = \pi T$), the belief after a context $z_{1:d}$ is

$$
\vec r^{\,\text{full}}_{z_{1:d}} = \frac{\pi \, T^{(z_1)} T^{(z_2)} \cdots T^{(z_d)}}{\pi \, T^{(z_1)} T^{(z_2)} \cdots T^{(z_d)} \mathbf{1}}
$$

The set of all these points, one per possible context, is the **belief state geometry**. For Mess3 it is a self-similar fractal inside the triangle.

Notice what the product demands: the effect of token $z_1$ on today's belief depends on every later token. Each step needs the previous result. This is a recurrence, the thing an RNN is built for.

## The tension: attention cannot recurse

An attention head at destination position $d$ produces a weighted sum of per-position vectors:

$$
\vec c_d = \sum_{s \le d} A_{d,s} \, \vec v_s, \qquad \vec v_s = W_O W_V \, \vec x^{(\text{pre})}_s
$$

Here $\vec x^{(\text{pre})}_s \in \mathbb{R}^{d_\text{model}}$ is the residual stream at source position $s$, $W_V$ and $W_O$ are the value and output matrices, so $\vec v_s$ is the **OV vector** the source broadcasts. $A_{d,s} \ge 0$ is the softmax attention weight from the QK circuit, with $\sum_{s \le d} A_{d,s} = 1$.

The key limitation is local. In a single layer, $\vec v_s$ is computed from position $s$ alone (its token and its position embedding). It cannot know which tokens sit between $s$ and $d$. And the weights are non-negative and sum to one.

![Figure A1 from Piotrowski et al. (2025): optimal Bayesian inference is a recurrent chain of belief updates (top), attention combines independent value vectors in parallel (middle), and constrained belief updating sums independent per-token contributions in the same parallel shape (bottom)](/imgs/blogs/constrained-belief-updates-explain-geometric-structures-in-transformer-represent-fig5.webp)

The appendix figure puts the clash side by side. The top row is a chain; the middle row is a fan-in. The paper's move is to ask: what is the best Bayesian-flavored answer that has the shape of the bottom row?

## Technique 1: the constrained belief update

**The problem.** Find the best belief estimate that a single parallel layer can compute, given that each source can only contribute information about its own token.

**An analogy.** Imagine a detective who gets witness statements one at a time but must evaluate each in isolation, without hearing the others. Each witness shifts the detective's suspicion a bit away from "everyone equally likely". The final view is the default plus the sum of those shifts, with older testimony discounted because the trail has gone cold.

**The mechanism.** If all you know is that token $z_s$ occurred $d - s$ steps ago, and nothing about the tokens in between, the best you can say about the current state is $\Pr(S_d \mid Z_s = z_s)$. Its deviation from the prior $\Pr(S_d) = \pi$ is one source's independent correction. Sum the corrections over all sources.

**The math.** The paper writes this as its Eq. (5):

$$
\vec r_{z_{1:d}} = \pi + \sum_{s=1}^{d} \Big( \pi \, T^{|z_s} \, T^{\,d-s} - \pi \Big)
$$

The new symbol is $T^{|z}$, the **conditional transition matrix**: $T^{(z)}$ with each row renormalized to sum to one, so $T^{|z}_{i,j} = \Pr(s_j \mid z, s_i)$. The term $\pi T^{|z_s}$ is a belief "just after seeing $z_s$", and multiplying by $T^{\,d-s}$ propagates it forward $d - s$ steps through the hidden chain with no further evidence. Subtracting $\pi$ turns it into a displacement.

Read it as a sentence: *start at the center, then add one arrow per past token, each arrow shrinking as it ages.* No matrix products across different tokens appear. Every term depends on one token and one distance, which is exactly what attention can supply.

### Why the arrows shrink geometrically

For Mess3, $T$ has eigenvalue 1 (with left eigenvector $\pi$) and a second eigenvalue $\zeta = 1 - 3x$ with multiplicity 2. Any displacement inside the simplex plane, such as $\pi T^{|z} - \pi$, lives in the $\zeta$ eigenspace, so propagating it $n$ steps just scales it by $\zeta^{n}$:

$$
\vec r_{z_{1:d}} = \pi + \sum_{s=1}^{d} \zeta^{\,d-s} \, \vec u_{z_s}, \qquad \vec u_z = \pi \, T^{|z} - \pi
$$

This is my rewriting of the paper's spectral form (its Eq. 7) for the Mess3 case. Each token has one fixed **update vector** $\vec u_z$, and the only thing that changes with distance is a scalar.

### A worked example in the triangle

Take $x = 0.15$ and $\alpha = 0.6$, a setting the paper uses for Figure 2. Then $\zeta = 1 - 3(0.15) = 0.55$ and, by symmetry, $\pi = (\tfrac{1}{3}, \tfrac{1}{3}, \tfrac{1}{3})$. Computing $T^{|0}$ from the paper's matrices (my own arithmetic) gives

$$
\vec u_0 = (0.189, \; -0.095, \; -0.095)
$$

and $\vec u_1$, $\vec u_2$ are the same numbers with the positive entry moved to state 2 or 3. Each entry sums to zero, so adding $\vec u_z$ keeps you on the simplex plane.

Now feed the context "0 1". The token 0 is one step back, the token 1 is zero steps back:

| Term | Value | Running belief |
| --- | --- | --- |
| Start at $\pi$ | $(0.333, 0.333, 0.333)$ | $(0.333, 0.333, 0.333)$ |
| Token 0, $n = 1$: ${0.55}\,\vec u_0$ | $(0.104, -0.052, -0.052)$ | $(0.437, 0.281, 0.281)$ |
| Token 1, $n = 0$: $\vec u_1$ | $(-0.095, 0.189, -0.095)$ | $(0.343, 0.470, 0.187)$ |

The final point leans toward state 2, the state that loves token 1, with a fading memory of state 1.

![Redrawn: the constrained update in the simplex for x = 0.15, alpha = 0.6. The three update vectors point from the center toward their vertices; the context 0, 1 is built by adding 0.55 times v0 and then v1, tip to tail](/imgs/blogs/constrained-belief-updates-explain-geometric-structures-in-transformer-represent-1.webp)

Every context is a sum of copies of three fixed arrows, scaled by powers of $\zeta$. Sums of geometrically shrinking copies of a few vectors are exactly how self-similar sets like the Sierpinski triangle are generated.

**When it fails.** The constrained belief ignores interactions between tokens. If two adjacent tokens jointly carry much more information than each alone, the sum of independent corrections underestimates it. The paper reports that the match to the intermediate activations is close for $\alpha \in [0.2, 0.6]$ and degrades gradually outside that range; they leave the scaling of that deviation to future work.

## Technique 2: attention as a spectral algorithm

The mechanism was first found by plain mechanistic interpretability on the trained model.

![Figure 2 from Piotrowski et al. (2025): for x = 0.15, alpha = 0.6, (A) OV vectors form three clusters at the vertices of a triangle while embeddings sit near the origin, (B) theoretical predictions for OV vectors and embeddings, (C) attention depends on distance and decays as (1 minus 3x) to the power of distance, with the theory inset, (D) the intermediate representation for prefixes of 01120 built as sums of OV vectors](/imgs/blogs/constrained-belief-updates-explain-geometric-structures-in-transformer-represent-fig2.webp)

Three findings in the trained model line up with the equation above:

1. **OV vectors cluster in three directions**, one per token, pointing to the corners of a triangle (panel A). Those are the $\vec u_z$ arrows.
2. **Attention ignores token identity** and depends only on the distance $n = d - s$, decaying roughly as $(1 - 3x)^{n}$ (panel C). That is the $\zeta^{n}$ factor.
3. **The intermediate point is a vector sum** of OV contributions (panel D), with the gray cloud showing every reachable sum at each position.

The authors write that the computation is "completely interpretable as a dynamic process in the belief simplex."

### From the ansatz to exact predictions

To turn this into predictions, they assume a linear map $f : \mathbb{R}^{d_\text{model}} \to \mathbb{R}^{|S|-1}$ that sends the residual stream onto the plane containing the simplex. The ansatz is that after attention, the projected residual is the constrained belief:

$$
f\big(\vec x^{(\text{mid})}_d\big) = f\big(\vec x^{(\text{pre})}_d\big) + \sum_{s \le d} A_{d,s} \, f(\vec v_s) = \sum_{s=1}^{d} \zeta^{\,d-s} \big(\pi T^{|z_s} - \pi\big)
$$

The middle expression is what attention computes; the right side is what theory demands. Matching the two term by term for each source $s$ gives three constraints. I paraphrase the paper's Eqs. (13) to (15):

- **Attention pattern (Eq. 13):** $A_{d+m,s} = \zeta^{m} A_{d,s}$ for $d > s$. Learn one weight per source, and every later destination's weight on that source follows by multiplying by $\zeta$.
- **OV vectors (Eq. 14):** $f(\vec v_m) = \dfrac{\zeta}{A_{m+1,m}} \big(\pi T^{|z_m} - \pi\big)$. All OV vectors for the same token are parallel, and the magnitude of the $m$-th one is inversely proportional to $A_{m+1,m}$.
- **Embeddings (Eq. 15):** the embedding at each position must be parallel to the OV vectors too, with a fixed scale set by $A_{m,m}$ and $A_{m+1,m}$.

Each is a falsifiable statement about the weights. A concrete case: in the trained model $A_{2,1}$ is much larger than the other $A_{m+1,m}$ values, which cluster together, and correspondingly $\vec v_1$ is shorter than the rest. That inverse relationship is exactly what Eq. (14) predicts.

A small worked check of Eq. (13) with $\zeta = 0.55$: if the model puts weight ${0.20}$ on source 3 from destination 4, it must put ${0.11}$ from destination 5 and about ${0.06}$ from destination 6. The left panel of the next figure draws this decay.

![Redrawn: the weight attention must place on a token n steps back. Left, x = 0.15 with zeta = 0.55, all weights positive and decaying. Right, x = 0.5 with zeta = minus 0.5, the ideal weights alternate in sign, so even distances go to one head and odd distances to a second head with a flipped OV vector](/imgs/blogs/constrained-belief-updates-explain-geometric-structures-in-transformer-represent-2.webp)

**When it fails.** The prediction for the first two embedding vectors gets the direction right but the sign wrong. Appendix D shows this and the authors say plainly that they do not yet understand it. A footnote also warns that the one-to-one correspondence breaks down with many heads in the first layer.

## Technique 3: negative eigenvalues need a second head

**The problem.** $\zeta = 1 - 3x$ is negative whenever $x > \tfrac{1}{3}$. Then $\zeta^{n}$ alternates: $+1, -0.5, +0.25, -0.125$ for $x = 0.5$. Softmax attention weights are never negative.

**An analogy.** You need to add a signal that flips sign every step, but your only tool is a dial that turns up from zero. Use two dials: one that adds positive amounts on even steps, and one wired backwards that subtracts on odd steps.

![Redrawn: the eigenvalue zeta = 1 minus 3x slides along the real axis as x grows from 0 to 0.5. It stays inside the unit circle, so old tokens fade, and it crosses zero at x = 1/3, where positive decay becomes oscillation](/imgs/blogs/constrained-belief-updates-explain-geometric-structures-in-transformer-represent-3.webp)

The spectrum view explains why this is not a corner case. The eigenvalues of a stochastic matrix sit on or inside the unit circle. Magnitude sets how fast information fades; sign or phase sets whether it oscillates.

**The mechanism.** With two heads, the residual update is $\vec c_d = \sum_{s} \sum_{h=1}^{2} A^{(h)}_{d,s} \vec v^{(h)}_s$, each head with its own QK and OV matrices. The paper's Eqs. (18) and (19) split the signed sum by parity:

$$
A^{(1)}_{d,s} f\big(\vec v^{(1)}_s\big) = \delta_{+1,\,(-1)^{d-s}} \, |\zeta|^{d-s} \, \pi T^{|z_s} T_\zeta, \qquad A^{(2)}_{d,s} f\big(\vec v^{(2)}_s\big) = -\,\delta_{-1,\,(-1)^{d-s}} \, |\zeta|^{d-s} \, \pi T^{|z_s} T_\zeta
$$

Here $\delta_{a,b}$ is 1 when $a = b$ and 0 otherwise, so head 1 handles even distances and head 2 handles odd ones. $T_\zeta$ is the spectral projector onto the $\zeta$ eigenspace; for Mess3 it equals $I - \mathbf{1}\pi$, which simply removes the stationary component. The consequence is sharp: the two heads' OV vectors for the same token point in **opposite directions**, and each head's pattern decays as $\zeta^{2m}$ over two-step hops.

![Figure 3 from Piotrowski et al. (2025): with two heads, (A) tokens are embedded at opposite poles of the simplex by the two heads, and (B) the averaged attention patterns of the two heads act as positive and negative components that together reproduce the oscillating (1 minus 3x) to the power n](/imgs/blogs/constrained-belief-updates-explain-geometric-structures-in-transformer-represent-fig3.webp)

That is what the trained two-head model does. Appendix F backs it with a capacity test: a single layer with two heads reaches low KL divergence across Mess3 settings, while a one-head model at $x = 0.5$ learns an incomplete geometry and predicts worse.

**When it fails.** This is the cleanest argument in the paper, but it relies on Mess3 having a single real non-unit eigenvalue. A process with complex eigenvalues would need heads that implement rotation, and the paper does not test one.

## What the MLP and later layers do

The constrained belief is not the full belief. The difference is the interaction between tokens that a single attention layer cannot see. To make that concrete, here is my computation of both for the paper's example sequence 0 1 1 2 0.

![Redrawn: exact Bayesian beliefs and constrained beliefs for the sequence 0 1 1 2 0 at x = 0.15, alpha = 0.6. Both always agree on the most likely state, but the constrained beliefs are softer because attention cannot see how tokens interact](/imgs/blogs/constrained-belief-updates-explain-geometric-structures-in-transformer-represent-4.webp)

The two disagree by up to about 0.1 per coordinate, and the constrained version is consistently less confident. After seeing "0 1 1", exact Bayes is 0.70 sure of state 2; the constrained estimate says 0.60. Two consecutive 1s reinforce each other in Bayes' rule (state 2 tends to persist and keeps emitting 1), and that reinforcement is a cross-token effect.

The paper's account of what closes the gap is that the MLP, acting locally at each position, learns "a continuous nonlinear warping" from the intermediate fractal to the final belief fractal. It stretches and compresses regions while keeping the topology. They say directly that a full characterization of this map remains for future work.

![Figure 4 from Piotrowski et al. (2025): rows are Mess3 settings (x = 0.15 or 0.5, alpha = 0.6 or 0.2); columns show the theoretical and observed intermediate geometry, then the theoretical and observed final geometry](/imgs/blogs/constrained-belief-updates-explain-geometric-structures-in-transformer-represent-fig4.webp)

Across four parameter settings, the intermediate activations match the constrained theory and the final activations match full Bayes.

For deeper models, they train four-layer transformers on the same data. The first attention layer still implements the constrained update: at the layer 0 mid stage, activations fit the constrained geometry better than the full one in every condition. After the first MLP the preference flips, and later layers keep improving the fit to full Bayes.

## Results at a glance

| Claim | Evidence in the paper | Setting |
| --- | --- | --- |
| Intermediate geometry equals constrained belief | Theory vs PCA, Fig. 4; MSE far below random init, Figs. A3, A4 | 1 layer, 4 $(x, \alpha)$ settings |
| Final geometry equals full belief | Same figures, post-MLP stream | Same |
| Attention decays as $(1 - 3x)^{n}$, token-independent | Fig. 2C with theory inset | $x = 0.15$, $\alpha = 0.6$ |
| OV vectors parallel per token, magnitude $\propto 1/A_{m+1,m}$ | Fig. 2A, B | Same |
| Negative $\zeta$ needs two heads with opposite OV vectors | Fig. 3; KL sweep, Fig. A7; one vs two heads, Fig. A8 | $x = 0.5$ |
| First layer stays constrained in deeper nets | Layer-wise MSE, Figs. A5, A6 | 4 layers |
| Low effective dimension | First 3 PCs explain over 90% of variance in most settings (Table 1) | Both stages |

**Training setup.** Standard one-layer transformer with learned positional embeddings, $d_\text{model} = 64$, $d_\text{ff} = 256$, one or two heads depending on $x$. Adam at learning rate ${10}^{-4}$, batch 128, no weight decay, about 15 million tokens per model, one model per $(\alpha, x)$ pair. Activations are collected on every possible input sequence up to length 10, with no beginning-of-sequence token.

**What might not transfer.** Three things in this setup do a lot of work. Mess3 has full support (every sequence is possible) and a perfectly symmetric spectrum, so attention can be purely positional. The models are tiny, so there is no competition from other features for the residual stream. And the analysis has exact ground truth, so it can regress onto known beliefs, which is never available for natural text.

## Critique

**What is strong.** The direction of inference is the right one. Predicting the attention pattern, OV geometry and embeddings from a model of the data, then confirming them, is much stronger evidence than describing a circuit after the fact. The two-head result is especially convincing because it predicts a qualitative architectural need, not just a number. It also gives a concrete answer to a question the site's [linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis) post leaves open: why features in a real model can be non-orthogonal and arranged with structure. Here the arrangement falls out of the data's transition matrix.

**What is weaker.**

- **The MLP is a black box.** The paper explains half of the network precisely and describes the other half qualitatively.
- **Quantification is thin in the main text.** The match is shown mostly through PCA pictures. MSE numbers live in appendix bar charts, normalized against a random-initialization baseline, which is a low bar for "good fit".
- **One process family.** Mess3's degenerate real eigenvalue is what makes attention token-independent and purely positional. The companion question of how geometry depends on the class of generator is the subject of the [non-classical belief geometry](/blog/paper-reading/ai-interpretability/what-arranges-features-in-activation-space-non-classical-predictive-geometry-in) paper, not this one.
- **A normalization detail.** The appendix states that the general form (normalize $\pi T^{(z)}$ globally) reduces to the $T^{|z}$ form (normalize each row) for processes like Mess3. In my own recomputation, those differ when the rows of $T^{(z)}$ have unequal sums, which they do here: at $d = 1$ after token 0 the global form gives $(0.60, 0.20, 0.20)$ while the row form gives $(0.52, 0.24, 0.24)$. The fractal's shape is unchanged, but the precise scale of the update vectors depends on which one the model realizes. I may be misreading their convention; the paper does not discuss it.

**Missing ablation.** A process with complex eigenvalues would test the spectral story where it is most interesting, since oscillation with a phase cannot be split into two sign-flipped heads. A process with sparse support, where some sequences are impossible, would test whether attention stays positional.

**What would change my mind.** If a model trained on an HMM with complex eigenvalues still showed purely positional attention with no head specialization, or if ablating the second head at $x = 0.5$ left the intermediate geometry intact, I would treat the spectral account as a fitting exercise rather than a mechanism. Conversely, finding $\zeta^{n}$-shaped positional heads in a small language model, with OV vectors that live in a low-dimensional belief-like subspace, would convince me the method scales.

## Why this matters for interpretability

This is a different kind of explanation from feature dictionaries. A [superposition](/blog/machine-learning/ai-interpretability/what-is-superposition) story tells you how many directions a layer can pack; this one tells you why the directions point where they do. The two are complementary, and neither alone says what a frontier model computes.

## References

- Piotrowski, M., Riechers, P. M., Filan, D., and Shai, A. S. *Constrained Belief Updates Explain Geometric Structures in Transformer Representations.* ICML 2025. [arXiv:2502.01954](https://arxiv.org/abs/2502.01954). Conference page: [icml.cc/virtual/2025/poster/44548](https://icml.cc/virtual/2025/poster/44548).
- Shai, A. S. et al. *Transformers Represent Belief State Geometry in their Residual Stream.* NeurIPS 2024. Our analysis: [belief state geometry in the residual stream](/blog/paper-reading/ai-interpretability/transformers-represent-belief-state-geometry-in-their-residual-stream).
- Marzen, S. E. and Crutchfield, J. P. *Nearly maximally predictive features and their dimensions.* Physical Review E, 2017 (source of the Mess3 process).
- Elhage, N. et al. *A Mathematical Framework for Transformer Circuits.* Transformer Circuits Thread, 2021 (the QK/OV decomposition used here).
- Related on this site: [What arranges features in activation space?](/blog/paper-reading/ai-interpretability/what-arranges-features-in-activation-space-non-classical-predictive-geometry-in), [The linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis), [What is superposition?](/blog/machine-learning/ai-interpretability/what-is-superposition).
