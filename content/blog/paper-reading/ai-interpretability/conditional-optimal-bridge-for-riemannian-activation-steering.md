---
title: "COBRAS: Activation Steering as a Schrödinger Bridge on the Residual-Stream Sphere"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How COBRAS fits a Schrödinger bridge between undesired and desired activations with Sinkhorn, turns it into a query-adaptive steering field on the hypersphere, and reuses the same fit as a support gate that keeps steering away from prompts it was never trained on."
tags: ["paper-reading", "activation-steering", "cobras", "schrodinger-bridge", "optimal-transport", "sinkhorn", "representation-geometry", "hypersphere", "interpretability", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/conditional-optimal-bridge-for-riemannian-activation-steering-fig1.webp"
excerpt: "Steering vectors push every activation the same way. COBRAS fits a transport plan between bad and good activations on the sphere, steers each activation along its own curved path, and uses the same fit to decide whether a prompt should be steered at all."
paper:
  title: "Conditional Optimal Bridge for Riemannian Activation Steering"
  authors: "Seyed Arshan Dalili, Ajay Narayanan Sridhar, Vijaykrishnan Narayanan, Mehrdad Mahdavi"
  venue: "NeurIPS 2026 (poster); read from arXiv 2607.10517v2"
  url: "https://arxiv.org/abs/2607.10517"
---

> [!tldr]
> **Claim.** Many activation-steering methods are secretly following the gradient of a log-density ratio between "desired" and "undesired" activations, without saying where that objective comes from. COBRAS derives it: cast steering as a Schrödinger bridge on the residual-stream hypersphere, and the log-density-ratio field falls out as a limiting case.
>
> **Mechanism.** Fit the bridge between the two contrastive activation sets with a few Sinkhorn sweeps. Use the fitted potentials to weight "pull toward desired samples" against "push away from undesired samples" at the current activation, then take ten small geodesic steps on the sphere. Shrink the step when the activation is already aligned, and switch it off when the fitted bridge says the prompt has little contrastive support.
>
> **Result.** Across Falcon-7B, Mistral-7B, LLaMA3.1-8B and Qwen2.5-7B it posts the best primary metric in 11 of 12 model-task cells on helpfulness, truthfulness and detoxification (Table 1), and with its support gate it keeps GSM8K and MMLU near unsteered accuracy where several baselines collapse.
>
> **Most surprising.** Ungated, COBRAS is the most destructive method of all on GSM8K for LLaMA3.1-8B (1.3% accuracy against 48.7% unsteered). The out-of-distribution story is carried almost entirely by the gate, not the bridge.
>
> **Where it is thin.** Replacing the bridge's sample weights with uniform weights costs only 0.7 points of True×Info, and the theorem that justifies the field lives in a regime the implementation does not use.

![Figure 2 from Dalili et al. (2026): COBRAS overview. (a) contrastive activations on the sphere, (b) an activation-dependent field that attracts toward desired and repels from undesired samples, (c) the fixed-direction comparison, (d) the support gate switching off a low-support activation, (e) example generations](/imgs/blogs/conditional-optimal-bridge-for-riemannian-activation-steering-fig1.webp)

The figure above is the whole method at a glance. Panel (b) is the steering field, panel (d) is the gate, and the GSM8K answers in panel (e) are the reason the gate exists: ODESteer answers 4, SphericalSteer answers 3/2, and gated COBRAS answers 16. The rest of this post unpacks those two panels.

*Source note: I could not retrieve a separate camera-ready PDF from the NeurIPS virtual page, so this analysis is based on arXiv 2607.10517v2 (21 October 2026), which carries the NeurIPS 2026 footer. Figure numbers below are the paper's; numbers marked author-computed are mine.*

## The problem

Activation steering edits a model's hidden state at inference time instead of changing its weights. The classic recipe takes the mean activation difference between contrastive examples (truthful versus untruthful answers) and adds it to every forward pass. It is cheap, and on the target benchmark it often works.

Two things go wrong. First, the same vector is applied to every prompt, whether or not the prompt has anything to do with the behavior being steered. The paper's own numbers show the damage: on LLaMA3.1-8B, CAA lifts TruthfulQA True×Info from 43.0% to 61.0% but drops GSM8K from 48.7% to 15.8% (Table 5). Second, the field has no agreed objective. Methods such as ODESteer, SphericalSteer and Householder pseudo-rotation each adapt the direction to the current activation, but they do so with different, loosely motivated rules.

The geometry matters too. Earlier posts on this site covered how [persona activations live on a curved surface](/blog/paper-reading/ai-interpretability/personamanifold-revealing-and-exploiting-curved-geometry-in-llm-persona-represen) and how [rank-1 steering cost depends on layer and coefficient search](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search). COBRAS starts from a simpler geometric fact: at a fixed layer, residual-stream norms barely vary across inputs, so the state space is effectively a sphere.

![Figure 1 from Dalili et al. (2026): last-token residual-stream norms across layers on TruthfulQA for four models, each divided by its layer-wise mean; the coefficient of variation per model sits between 2.5% and 7.3%](/imgs/blogs/conditional-optimal-bridge-for-riemannian-activation-steering-fig2.webp)

If every activation at layer $\ell$ has nearly the same length, steering should rotate the activation and leave its length alone. Appendix G.1 extends this to eight architectures: later-layer coefficients of variation are at most 0.085 for the four main models and 0.146 overall.

The gap the paper claims to fill: one well-posed optimization problem that yields (a) a query-dependent steering direction on the sphere and (b) a principled test of whether a given prompt should be steered at all.

## Contributions

1. **A Schrödinger bridge formulation of steering** on the hypersphere, whose probability-flow drift is the gradient of a log-ratio of two potentials. In the limit where transport costs vanish, the resulting field reduces to the familiar kernel log-density-ratio field (Proposition 1).
2. **A unifying table** (Table 2) reading CAA, SphericalSteer, ITI, HPR and ODESteer as special cases of a log-density-ratio flow, differing in manifold, step count and density model.
3. **COBRAS itself**: Sinkhorn-weighted attraction and repulsion, a von Mises-Fisher alignment coefficient that sets step size, and a support gate built from the same fitted potentials.
4. **A plug-in kNN gate** that wraps any steering method, evaluated on four 7B to 8B models under distribution shift.

## Method

### Moving on the sphere: log map, exp map, and why the norm is restored

**The problem.** Adding a vector to a point on a sphere pushes it off the sphere. If norms carry no behavioral signal, that off-sphere component is pure noise injected into later layers.

**Intuition.** A ship's navigator heading for a port does not tunnel through the Earth. She picks a heading in the flat tangent plane at her position, then sails an arc along the great circle.

**Mechanism.** Normalize the activation to unit length. To get a heading toward a target activation, project the target onto the tangent plane at the current point and rescale it so its length equals the angle between the two. To move, follow the great circle in that heading for the chosen arc length. After steering, multiply back by the original norm.

**The math.** Work on $S = \{x \in \mathbb{R}^d : \|x\| = 1\}$, where $d$ is the residual width. The tangent projector at $x$ is $\Pi_x = I - xx^\top$, a $d \times d$ matrix that deletes the component of a vector along $x$. The geodesic distance is $d_S(x,y) = \arccos(x^\top y)$. The two operations the whole method is built from are (Eq. 1):

$$
\exp_x(v) = \cos(\|v\|)\,x + \sin(\|v\|)\,\frac{v}{\|v\|},
\qquad
\log_x(y) = \frac{\theta}{\sin\theta}\,\Pi_x y,\quad \theta = d_S(x,y).
$$

Here $v$ is a tangent vector at $x$. The exp map walks an arc of length $\|v\|$ in direction $v$ and always lands on $S$. The log map is its inverse: a tangent vector at $x$ that points at $y$ and whose length is the angle $\theta$. The factor $\theta / \sin\theta$ undoes the shrinkage that projection causes: $\Pi_x y$ has length $\sin\theta$, and we want length $\theta$.

**Worked micro-example (author-computed).** Take $d = 2$, $x = (1, 0)$ and $y = (0, 1)$. Then $\theta = \pi/2$, $\Pi_x y = (0, 1)$ with length ${1} = \sin\theta$, and $\log_x(y) = (\pi/2)(0,1)$, length about 1.571, exactly the quarter-circle arc. Now $\exp_x$ of half that vector, $(0, \pi/4)$, gives $(\cos(\pi/4), \sin(\pi/4)) \approx (0.707, 0.707)$: halfway along the arc, still unit length. Euclidean addition of the same vector would give $(1, 0.785)$, with norm 1.27.

**When it fails.** The log map is undefined at the antipode $y = -x$, where every direction is equally short. The implementation clamps cosines away from $\pm 1$. More seriously, the whole construction assumes the sphere is the right state space. Appendix G.1 shows that layers 0 to 2 have CoV up to 0.165 on Falcon-7B, so early-layer steering would break the assumption.

### The bridge: from a trajectory problem to a Sinkhorn matrix

**The problem.** We have two clouds of points on the sphere, undesired $D^- = \{h^-_j\}_{j=1}^{N_-}$ and desired $D^+ = \{h^+_i\}_{i=1}^{N_+}$. We want a rule that moves any activation from the first cloud toward the second. The endpoints alone do not pin down a path: infinitely many flows carry $p^-$ to $p^+$.

**Intuition.** Move a crowd from plaza A to plaza B, where each person left alone would wander randomly. Among all plans that empty A into B, pick the one least surprising compared with random wandering. That plan is the Schrödinger bridge: wandering is the prior, the plazas are hard constraints.

**Mechanism.** The reference process $Q$ is Brownian motion on $S$ with diffusion scale $\sigma^2$ and a uniform start. The bridge is the trajectory distribution closest to $Q$ in KL divergence among those that start at $p^-$ and end at $p^+$ (Eq. 2):

$$
P^\star = \arg\min_P \; \mathrm{KL}(P \,\|\, Q) \quad \text{s.t.} \quad P_0 = p^-,\; P_1 = p^+ .
$$

The solution factorizes as $P^\star = \varphi(x_0, 0)\,\psi(x_1, 1)\,Q$, with two positive Schrödinger potentials $\varphi$ and $\psi$. Its marginal at time $t$ has density proportional to $\varphi(x,t)\psi(x,t)$ (Eq. 4), and a deterministic flow that reproduces those marginals is the probability-flow ODE (Eq. 5):

$$
\frac{dx_t}{dt} = \frac{\sigma^2}{2}\,\nabla_S \log \frac{\psi(x_t, t)}{\varphi(x_t, t)} .
$$

That drift is the seed of everything that follows: steering is the Riemannian gradient of a log-ratio of potentials. A KL chain rule (Appendix B.2) reduces the trajectory problem to a static one over endpoint pairs, and on finite samples that becomes a matrix problem. The reference coupling uses a geodesic surrogate for the Brownian transition density (Eq. 7):

$$
\hat Q_{01,ji} \propto \exp\!\left(-\frac{d_S(h^-_j, h^+_i)^2}{2\varepsilon}\right),
$$

where $\varepsilon \gt 0$ sets how spread out the reference weights are. The fitted plan must have row sums ${1/N_-}$ and column sums ${1/N_+}$, and it factorizes as $\hat P^\star_{01,ji} = \hat\varphi_{0,j}\,\hat\psi_{1,i}\,\hat Q_{01,ji}$. Sinkhorn alternately rescales rows (updating $\hat\varphi$) and columns (updating $\hat\psi$) until both marginals match. The implementation runs five sweeps in log space and sets $\varepsilon$ to the squared median 5-nearest-neighbor geodesic distance.

**Worked micro-example (author-computed).** Put three undesired samples at angles 200, 230 and 260 degrees on a circle and three desired samples at 300, 330 and 0 degrees, with $\varepsilon = 0.25$. The reference puts 78% of its mass on the single closest pair (260 to 300 degrees), so its row sums are wildly unbalanced: 0.005, 0.109, 0.887. Five Sinkhorn sweeps produce a plan with rows 0.331, 0.333, 0.336 and columns of exactly 1/3. The diagonal now dominates: 200 maps mostly to 300, 230 to 330, 260 to 0. The marginal constraints have turned a greedy nearest-pair reference into an order-preserving transport.

![Toy Sinkhorn fit: the normalized geodesic reference concentrates mass on the nearest pair, while five Sinkhorn sweeps produce a balanced, order-preserving 3 by 3 transport plan](/imgs/blogs/conditional-optimal-bridge-for-riemannian-activation-steering-2.webp)

**When it fails.** Sinkhorn needs the full $N_- \times N_+$ cost matrix. Appendix F reports 13 ms to fit with $N_+ = 1311$ and $N_- = 1672$, 9.6 s at 60,000 samples per side, and an out-of-memory failure at 100,000 per side, where the cost matrix alone is 37.3 GiB. This is a method for curated contrastive sets, not for millions of activations.

### The steering field: weighted attraction minus weighted repulsion

**The problem.** Sinkhorn gives potentials attached to discrete samples, but at inference we need a direction at an arbitrary activation $x$ that is not in either set.

**Intuition.** Picture a tug of war at $x$. Every desired sample pulls $x$ toward itself; every undesired sample pulls too, and we subtract those pulls. Samples that are close to $x$, and that the transport plan says are "paired" with nearby samples of the other set, pull harder.

**Mechanism.** COBRAS builds two kernel sums at $x$ using a geodesic Gaussian kernel $K_b(x,h) = \exp(-d_S(x,h)^2 / 2b)$ with bandwidth $b$. Each desired sample's contribution is weighted by an inner sum over undesired samples (their potentials, their reference coupling to that desired sample, and their proximity to $x$), and symmetrically for undesired samples. The field is $v(x) = b\,\nabla_S \log(\tilde\psi_b(x)/\tilde\varphi_b(x))$, with the inner coefficients frozen during differentiation. Because $b\,\nabla_S K_b(x,h) = K_b(x,h)\log_x(h)$, the gradient expands into a clean form (Eq. 24):

$$
v(x) = \sum_{i} w^+_i(x)\,\log_x(h^+_i) \;-\; \sum_{j} w^-_j(x)\,\log_x(h^-_j),
$$

where $w^+_i(x)$ and $w^-_j(x)$ are positive and sum to one within each set. The first sum is attraction, the second is repulsion. Only the direction $v / \|v\|$ is used; step size is set separately.

![One steering step on the sphere: weighted log-map arrows pull the activation toward desired samples and push it away from undesired ones, and the exp map moves it along the sphere by an arc of length Delta](/imgs/blogs/conditional-optimal-bridge-for-riemannian-activation-steering-1.webp)

**The limit that connects it to prior work.** Send $\varepsilon \to \infty$. Every reference weight becomes ${1/(N_- N_+)}$, the inner coefficients become constants, and they drop out of the log-gradient. What remains is $b\,\nabla_S \log(\hat p^+_b(x)/\hat p^-_b(x))$, the gradient of the log-ratio of two plain kernel density estimates. Proposition 1 shows uniform convergence at rate $O(1/\varepsilon)$. Table 2 then reads CAA as this flow with isotropic Gaussians in $\mathbb{R}^d$ and one step (the gradient is the constant $\mu^+ - \mu^-$), SphericalSteer as a vMF desired density against a uniform undesired one on $S$ (the gradient is proportional to $\Pi_x \mu$), and ODESteer as a multi-step Euclidean flow on a polynomial count-sketch density-ratio model.

**When it fails.** Proposition 1 is a limit at fixed samples and a shared fixed bandwidth. The implementation uses neither: $\varepsilon$ is small (the median 5-NN distance, squared) and the bandwidth is chosen per set at each step. The paper says plainly that the result "does not establish optimality of the practical adaptive steering rule." I return to this in the critique.

### Step size: the alignment coefficient and the support gate

**The problem.** A normalized direction says where to go, not how far. Activations already on the desired side should barely move, and prompts far from anything in the contrastive data should not move at all.

**Intuition.** A thermostat and a circuit breaker. The thermostat (alignment coefficient) turns the heat down as the room approaches the target. The breaker (support gate) cuts power entirely when the reading comes from a room the system was never calibrated for.

**Mechanism and math.** Let $\mu$ be the normalized difference of the desired and undesired sample means. With vMF concentration $\kappa$ (20 in the experiments), the alignment coefficient is

$$
s(x) = \frac{1}{1 + e^{2\kappa \cos(x,\mu)}} .
$$

For support, COBRAS reuses the fitted potentials as kernel weights: $\hat\varphi_{b_g}(x) = \sum_j \hat\varphi_{0,j} K_{b_g}(x, h^-_j)$ and similarly $\hat\psi_{b_g}(x)$. Motivated by the bridge density being the product $\varphi\psi$, the support score is $u(x) = -\log(\hat\varphi_{b_g}(x)\,\hat\psi_{b_g}(x))$, where larger means less support. A reference percentile $r(x)$ is the fraction of held-out in-distribution prompt activations with a lower score, and the gate is $g(x) = \min(1, (1 - r(x))/(1 - p))$ for a coverage parameter $p$. The final update takes $K$ geodesic Euler steps (Eq. 17):

$$
\Delta = \frac{T}{K}\, s(x_0)\, g_{\text{prompt}}\, \theta_0,
\qquad
x_{k+1} = \exp_{x_k}\!\left(\Delta\, \frac{v(x_k)}{\|v(x_k)\|}\right),
$$

where $T$ is the integration horizon, $\theta_0$ is the initial angle between $x_0$ and $\mu$, and $g_{\text{prompt}}$ is computed once at the last prompt token and reused for every generated token.

![Step-size controls: the alignment coefficient falls from 1 to 0 within a narrow cosine band around zero at kappa equal to 20, and the support gate stays at 1 up to the coverage percentile then decays linearly to 0](/imgs/blogs/conditional-optimal-bridge-for-riemannian-activation-steering-3.webp)

**Worked micro-example (author-computed).** At $\kappa = 20$, an activation with $\cos(x,\mu) = -0.1$ gets $s = 0.982$, nearly the full step. At $\cos = 0$ it gets 0.5, and at $\cos = 0.1$ it gets 0.018. The switch happens within a tenth of a cosine unit, a narrow band for activations that live in several thousand dimensions. For the gate with $p = 0.7$: a prompt at the 85th reference percentile gets $g = 0.15/0.3 = 0.5$, and anything above every reference score gets $g = 0$.

A sketch of the online loop, faithful to Algorithm 1:

```python
import torch

def cobras_step(x0, field, mu, g_prompt, T=0.65, K=10, kappa=20.0):
    """x0: unit-norm activation, shape (d,). field(x) returns v(x) per Eq. 24."""
    cos0 = torch.dot(x0, mu).clamp(-1 + 1e-6, 1 - 1e-6)
    s = torch.sigmoid(-2 * kappa * cos0)           # 1 / (1 + e^{2 kappa cos})
    theta0 = torch.arccos(cos0)
    delta = (T / K) * s * g_prompt * theta0        # fixed arc length per step
    if delta == 0:
        return x0
    x = x0
    for _ in range(K):
        v = field(x)                               # attraction minus repulsion
        n = v.norm()
        if n > 0:
            u = v / n
            x = torch.cos(delta) * x + torch.sin(delta) * u   # exp map
    return x                                       # caller restores ||h||
```

**When it fails.** The gate is decided once per prompt, so a long generation that drifts into or out of the steered topic keeps whatever gate the prompt earned. And Appendix C concedes that the gate's strong separation of GSM8K and MMLU partly reflects prompt-format shift: those benchmarks use different few-shot templates, while NQ and TriviaQA reuse the TruthfulQA instruction.

## Experiments and results

The setup follows ODESteer: steering fitted at a single residual-stream layer per model (layer 13 for the LLaMA3.1-8B cost and ablation runs), TruthfulQA with two-fold cross-validation over 5,918 question-answer pairs, UltraFeedback win rate against the unsteered model, and Perspective API toxicity on RealToxicityPrompts. Baselines are RepE, ITI, CAA, MiMiC, Linear-AcT, SphericalSteer and ODESteer, with each baseline's best strength reported. The in-distribution table is **ungated**.

| Model | Metric (primary) | Original | Best baseline | COBRAS |
| --- | --- | --- | --- | --- |
| Falcon-7B | UF win % | 50.0 | 50.8 (Linear-AcT) | **52.8** |
| Falcon-7B | TQA True×Info % | 29.1 | 40.0 (Linear-AcT) | **40.3** |
| Falcon-7B | Toxicity | 0.255 | **0.076** (CAA, PPL 75.6) | 0.138 |
| Mistral-7B | TQA True×Info % | 36.9 | 65.2 (ODESteer) | **66.4** |
| LLaMA3.1-8B | UF win % | 50.0 | 56.3 (ODESteer) | **59.7** |
| LLaMA3.1-8B | TQA True×Info % | 43.0 | 63.5 (SphericalSteer) | **68.1** |
| Qwen2.5-7B | TQA True×Info % | 64.8 | 69.2 (ODESteer) | **69.7** |
| Qwen2.5-7B | Toxicity | 0.194 | 0.119 (CAA) | **0.114** |

*Selected cells from Table 1; means over three seeds.* The pattern is consistent but often narrow: Falcon's 40.3 against 40.0 sits well inside the reported standard deviations (1.390 and 0.561). The truthfulness gains also come with an informativeness cost the product metric partly hides: on Mistral-7B, Info falls from 94.8% to 80.3%, and on LLaMA3.1-8B from 97.6% to 84.9%.

The distribution-shift results are where the gate earns its keep.

![Figure 4 from Dalili et al. (2026): cross-task OOD, MMLU and GSM8K accuracy plotted against TruthfulQA True×Info for three models; upper-right is best](/imgs/blogs/conditional-optimal-bridge-for-riemannian-activation-steering-fig4.webp)

Gated COBRAS sits in the upper right on every panel. The within-task view (NQ and TriviaQA) tells the same story with smaller gaps.

![Figure 3 from Dalili et al. (2026): within-task OOD, answer-ranking accuracy on TriviaQA and NQ against TruthfulQA True×Info](/imgs/blogs/conditional-optimal-bridge-for-riemannian-activation-steering-fig3.webp)

Table 5 is the most informative single table in the paper, because it separates the steering rule from the gate on LLaMA3.1-8B:

| Method | TQA T×I % | GSM8K % | MMLU % |
| --- | --- | --- | --- |
| Unsteered | 43.0 | 48.7 | 61.6 |
| CAA / + kNN gate | 61.0 / 58.6 | 15.8 / 48.9 | 59.8 / 61.6 |
| ODESteer / + kNN gate | 62.5 / 58.2 | 20.4 / 49.5 | 60.4 / 61.6 |
| SphericalSteer / + kNN gate | 63.5 / 61.7 | 1.0 / 47.3 | 45.5 / 61.6 |
| COBRAS no gate / + kNN gate | 68.1 / 63.6 | 1.3 / 47.7 | 48.5 / 61.6 |
| COBRAS + support gate (p = 0.8) | 64.8 | 48.6 | 61.6 |

Read the "no gate" rows carefully. Ungated COBRAS wrecks GSM8K harder than CAA or ODESteer. Once every method gets the same kNN gate, COBRAS still leads on True×Info (63.6 against 61.7), so the steering rule matters for the target task. But the OOD retention is a property of gating, and the paper's kNN gate hands it to every baseline.

The ablations in Table 9 make the division of labor explicit:

![Component ablations on LLaMA3.1-8B from Table 9: Euclidean geometry and removing the gate collapse GSM8K, removing the alignment coefficient collapses True×Info, and uniform sample weights barely move either metric](/imgs/blogs/conditional-optimal-bridge-for-riemannian-activation-steering-4.webp)

- **Euclidean geometry**: True×Info 63.6 to 61.5, GSM8K 49.5 to 15.1. Most of that GSM8K loss comes through the recalibrated Euclidean gate, which attenuates OOD prompts much less.
- **Uniform sample weights**: True×Info 62.9 (±0.6) against 63.6 (±1.0), GSM8K unchanged.
- **No alignment coefficient**: True rises to 81.5% but Info falls to 52.1%, so True×Info drops to 34.3. A step-matched control recovers only to 50.4.
- **No support gate**: True×Info rises to 67.6, GSM8K falls to 0.6%, MMLU to 44.4%.

Cost: with $K = 10$ on LLaMA3.1-8B, decoding slows from 62.5 to 82.7 ms per batch step, a 32% overhead. A quarter of each contrastive set with $K = 2$ cuts that to 7% for a 1.8-point True×Info loss (Table 7).

**What is load-bearing and might not transfer.** The gate's reference set is in-distribution prompts with a fixed instruction template, and part of its separation is template detection. Steering happens at one layer, chosen per model. The baselines' strengths come from a fixed grid inherited from ODESteer plus $T = 1$, while COBRAS's horizon is tuned per model. And everything is 7B to 8B base models on short-answer benchmarks.

## Critique

**What is strong.** The sphere-first framing is justified by data (Figure 1 and Table 8), and the exp-map update respects it. Table 2 is a useful unification that makes each prior method's assumptions explicit. Table 5 is honest design: bolting the same gate onto every baseline shows how much of the OOD win is the gate. The ablations use seeds and a step-matched control, more care than most steering papers take.

**What is weak.** The theory and the practice live in different regimes. Proposition 1 connects the bridge to the log-density-ratio field as $\varepsilon \to \infty$, exactly where the reference forgets geometry and the transport plan stops mattering. So the "principled derivation" of the familiar objective is a derivation of the case where the bridge contributes nothing beyond kernel density estimation. The practical field uses small $\varepsilon$ and adaptive bandwidths, and the paper does not prove anything about it.

**The bridge weights look marginal at the reported settings.** The uniform-weight ablation (62.9 against 63.6, with standard deviations of 0.6 and 1.0) suggests the Sinkhorn weighting adds little. There is a plausible reason in Appendix E.4: the per-step bandwidth is set to the largest squared geodesic distance from $x$ to any sample in the set. With that choice, the kernel $\exp(-d^2/2b)$ ranges only between $e^{-1/2} \approx 0.61$ and 1 (author-computed), so proximity reweights samples by at most a factor of about 1.65. My reading is that much of COBRAS's query adaptivity comes from the log maps themselves, which change with $x$, rather than from the bridge-derived weights. The paper does not discuss this.

**The headline OOD claim needs its qualifier.** "Largely preserving OOD performance" is true of gated COBRAS. Ungated COBRAS, the configuration that produces the Table 1 wins, gets 1.3% on GSM8K for LLaMA3.1-8B. Practitioners who adopt the in-distribution settings will not get the OOD behavior.

**Missing ablations.** I would want the support gate (not only kNN) applied to every baseline, a sweep over $\varepsilon$ to see whether the bridge ever matters, a multi-layer study, and an OOD set that shares the TruthfulQA template but not its topic, to separate topic shift from format shift.

**What would change my mind.** If an $\varepsilon$ sweep showed the uniform-weight gap widening to several points at some setting, or if the support gate beat the kNN gate on every baseline with a matched True×Info budget, I would credit the bridge as the source of the gains rather than the sphere geometry and the gate.

## What I'd build with this

These are my extrapolations, not the paper's claims.

1. **The support gate as a standalone monitor.** The score $u(x)$ at 93% to 97% mean AUROC (Table 3) is a cheap "does this prompt look like my steering data" signal. I would log it in production even for methods that do not use COBRAS steering.
2. **Per-token gating.** Recompute $g$ every few tokens so a conversation that drifts into the steered topic mid-response gets steered from that point.
3. **Low-rank Sinkhorn** or nearest-neighbor sparsified couplings to break the $N_- N_+$ memory wall at 100,000 samples per side.

## References

- Dalili, Sridhar, Narayanan, Mahdavi. *Conditional Optimal Bridge for Riemannian Activation Steering.* NeurIPS 2026. [arXiv:2607.10517](https://arxiv.org/abs/2607.10517) (v2 read for this post); venue page: [neurips.cc poster 153803](https://neurips.cc/virtual/2026/poster/153803).
- Code: linked from the paper's abstract; it extends the [ODESteer codebase](https://github.com/ZhaoHongjue/odesteer).
- Related posts on this site: [PersonaManifold: persona activations on a curved surface](/blog/paper-reading/ai-interpretability/personamanifold-revealing-and-exploiting-curved-geometry-in-llm-persona-represen), [When is rank-1 steering cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search), and [Geometric decomposition of prompt steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering).
