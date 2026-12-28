---
title: "Do Personality Traits Interfere? Why Orthogonal Steering Vectors Still Bleed Into Each Other"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Bhandari, Naseem and Nasim extract Big Five steering vectors from LLaMA-3-8B and Ministral-8B, force them apart with five orthogonalisation schemes, and find that steering one trait still moves the others. A walk through the geometry, the numbers, and what the result does and does not prove."
tags: ["paper-reading", "interpretability", "activation-steering", "steering-geometry", "personality", "big-five", "orthogonalisation", "lowdin", "acl-2026-findings"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Do Personality Traits Interfere? Geometric Limitations of Steering in Large Language Models"
  authors: "Pranav Bhandari, Usman Naseem, Mehwish Nasim"
  venue: "Findings of ACL 2026 (read from the ACL Anthology PDF, pages 29284–29293)"
  url: "https://aclanthology.org/2026.findings-acl.1463/"
---

> [!tldr]
> - **Claim.** Personality steering vectors for the Big Five traits (Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism) are not independent controls. Pushing one trait reliably moves others, in both LLaMA-3-8B-Instruct and Ministral-8B-Instruct.
> - **Mechanism tested.** The authors take the five trait directions and make them less overlapping in five different ways, from soft whitening to Gram–Schmidt to a full symmetric (Löwdin) orthonormalisation that drives pairwise cosine below one in a hundred million.
> - **Most surprising result.** Even with perfectly perpendicular vectors, the largest unintended shift is about as big as the intended one. In LLaMA-3-8B under hard orthonormalisation, steering Openness moves Openness by 2.90 judge points and Neuroticism by 3.00 points (in the opposite direction).
> - **The cost.** Orthogonalising keeps steering strength roughly intact but degrades fluency. Extraversion steering drops from 4.9/4.3 (high/low) to 3.8/3.6 on a 1 to 5 fluency scale.
> - **Where it is thin.** A single LLM judge, no reported sample sizes or variances, no measurement of how correlated the judge's own trait ratings are, and a few internal inconsistencies between the method description and the appendix tables.

![Figure 1 from Bhandari, Naseem and Nasim (2026): the independence gap between assumed independent control (A) and measured behavioural entanglement (B)](/imgs/blogs/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu-fig1.webp)

Panel A is what most steering work quietly assumes; panel B is what the authors measure. The rest of this post unpacks how they build the trait directions, the five ways they try to pry them apart, and why none closes the gap.

## The problem

Activation steering is the cheapest personality dial we have: average hidden states for high-trait and low-trait texts, subtract, and add a scaled copy of the difference into the residual stream at inference. No fine-tuning, and the dial can be turned per request.

[Persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models) extract trait directions such as sycophancy or evil from contrastive prompts and use them for both monitoring and control. Earlier work by the same group (Bhandari et al., EACL 2026) builds a hybrid layer-selection scheme for stable Big Five steering. Almost all of it evaluates one trait at a time: steer Extraversion, check that Extraversion went up, done.

That protocol never checks the other four traits. Wanting "more extraverted but not less conscientious" requires five independent knobs, yet the human Big Five correlate across people, and a model trained on human text plausibly inherits that. So: are the steering directions entangled, and can linear algebra untangle them?

The tools come from concept erasure: Iterative Nullspace Projection (Ravfogel et al., 2020) removes directions greedily, LEACE (Belrose et al., 2023) does it globally in closed form. This paper applies both flavours to personality vectors and measures what happens downstream.

## Contributions

1. **Cross-trait measurement.** Every steering run is scored on all five traits, giving a 5 by 5 matrix of shifts per condition per model.
2. **Five conditioning schemes (C1 to C5)** on top of an unmodified baseline (C0), from soft whitening to hard symmetric orthonormalisation.
3. **RQ1, negative.** Removing linear overlap between trait directions does not remove behavioural bleed.
4. **RQ2, a trade-off.** Orthogonalised vectors keep most steering strength but cost fluency.
5. **RQ3, consistency.** The bleed pattern holds across LLaMA-3-8B-Instruct and Ministral-8B-Instruct, while Neuroticism responsiveness is model-specific.

## Method

The pipeline has three parts: build one steering direction per trait, optionally condition the set of five directions geometrically, then inject and measure. All conditions share the first and third parts, so any difference in behaviour comes from the conditioning step.

### Building one direction per trait

**Problem.** We need a single unit vector per trait that, when added to the residual stream, pushes generations toward "high" on that trait.

**Analogy.** Think of the mean-difference vector as the arrow from the centre of a crowd of introverted sentences to the centre of a crowd of extraverted sentences. Walking a hidden state along that arrow makes it look more like the extraverted crowd.

**Mechanism.** For each trait $c \in \{O, C, E, A, N\}$ the authors take 20,000 examples from the Big-5-Chat dataset, split evenly into high and low labels. At a candidate layer $L$ they read the last non-pad residual state $h_L^{(i)}$ of each sequence and compute the normalised difference of class means:

$$
d_L^{(c)} = \frac{\bar{h}_L^{\,\text{high}} - \bar{h}_L^{\,\text{low}}}{\left\lVert \bar{h}_L^{\,\text{high}} - \bar{h}_L^{\,\text{low}} \right\rVert}, \qquad d^{(c)} = \sum_L w_L^{(c)}\, d_L^{(c)}
$$

Here $\bar{h}_L^{\,\text{high}}$ is the average hidden state (a vector in $\mathbb{R}^{D}$, with $D$ the model width) over the high-trait examples, and $w_L^{(c)} \ge 0$ are learned per-layer weights that favour layers which separate the classes well. The weighted sum gives one aggregated direction $d^{(c)}$ per trait.

Next comes a denoising step. The five aggregated directions are stacked and a rank-$k$ PCA basis $U_k$ is fit to them. Each trait vector is projected into that basis and renormalised, giving the final steering vector $\hat{d}^{(c)}$. The paper does not state $k$, which matters later.

**Injection.** Steering is applied at two layers at once: an offline "best" layer $L_c^{*}$ found with micro-perturbations on neutral probe prompts (scored by a mix of L2 distance, KL divergence and token-flip rate), and a per-prompt dynamic layer $R(p, c)$. The two get fixed mixture weights of 0.8 and 0.2. A polarity sign is calibrated by steering both ways on neutral data and keeping the sign that maximises KL from the unsteered distribution. At every decoding step the hook adds

$$
\Delta^{(c)}(\alpha) = \alpha \cdot \operatorname{sign}(c)\, \hat{d}^{(c)}
$$

to the residual stream, where $\alpha$ is the steering intensity relative to a global gain.

**Worked micro-example.** Take a 2-dimensional toy residual stream. Suppose the extraverted examples average to $(2, 1)$ and the introverted ones to $(0, 1)$. The difference is $(2, 0)$, its norm is 2, so $d = (1, 0)$. With $\alpha$ set to 3 and a positive sign, every hidden state gets $(3, 0)$ added: a state at $(0.5, 1)$ moves to $(3.5, 1)$, deep into extraverted territory.

**When it fails.** The arrow captures everything that differs between the two crowds, not just the trait. If extraverted texts in Big-5-Chat are also friendlier and less anxious, the Extraversion arrow carries some Agreeableness and anti-Neuroticism with it. That is precisely the overlap the rest of the paper fights.

### Measuring overlap: the Gram matrix

Stack the five unit directions as the rows of a matrix $D \in \mathbb{R}^{k \times D}$ (the paper reuses $k$ here for the number of traits, which is 5, so do not confuse it with the PCA rank). The Gram matrix

$$
G = D D^{\top}, \qquad G_{ij} = \langle d_i, d_j \rangle = \cos(d_i, d_j)
$$

has ones on the diagonal and pairwise cosines off it. Independent controls would mean $G = I$. The authors report "substantial cosine overlap" in the raw directions; they do not print the C0 cosine matrix, which is a gap I return to below. Every conditioning scheme is an attempt to push $G$ toward $I$ with different side effects.

### Five ways to pry the directions apart

**Problem.** Given five overlapping unit vectors, produce five new ones that overlap less, while staying as close as possible to what each trait originally meant.

**Analogy.** Five people are standing too close together for a group photo. You can ask the first to stay put and everyone else to step away from whoever is already placed (greedy), or ask everyone to shuffle outward by the same amount at once (symmetric). Both end with nobody touching, but the greedy version makes the last person walk much further.

![Two ways to make overlapping trait directions perpendicular: greedy Gram–Schmidt versus symmetric Löwdin orthonormalisation](/imgs/blogs/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu-1.webp)

The five schemes, with the math each one hinges on:

**C1, soft symmetric whitening.** Shrink the Gram matrix toward the identity before whitening:

$$
D' = \big( (1-\gamma)\, G + \gamma I \big)^{-1/2} D, \qquad \gamma \in (0, 1)
$$

With $\gamma$ near 1 almost nothing happens; with $\gamma$ near 0 this becomes full whitening. The paper picks it as the "least destructive first step", meant to scale down off-diagonal correlations without forcing strict orthogonality.

**C2, greedy Gram–Schmidt.** Process traits in a fixed order. Each new direction has its projections onto all previously processed directions subtracted, $d_i \leftarrow d_i - \sum_{j \lt i} \langle d_i, d_j \rangle d_j$, then is renormalised. The result is exactly orthonormal but depends on the order.

**C3, selective orthogonalisation.** Only project out a pair's overlap when $|\cos(d_i, d_j)| > \tau$, with $\tau = 0.5$. Small overlaps are left alone, on the theory that bleed comes mainly from strongly aligned pairs.

**C4, soft projection.** Same trigger as C3, but remove only part of the overlap: $d_i \leftarrow d_i - \beta \langle d_i, d_j \rangle d_j$ with $\beta = 0.5$.

**C5, hard symmetric (Löwdin) orthonormalisation.** Full whitening:

$$
D' = G^{-1/2} D \quad\Longrightarrow\quad D' D'^{\top} = G^{-1/2}\, G\, G^{-1/2} = I
$$

This is order-independent and is the classic Löwdin construction from quantum chemistry. A known property worth adding: among all orthonormal sets, it is the one closest to the original vectors in summed squared distance, so it changes the traits as little as any exact orthonormalisation can.

**Worked micro-example (author-computed).** Take two traits with $\cos(d_1, d_2) = 0.5$, a 60 degree angle, and $G = \begin{pmatrix} 1 & 0.5 \\ 0.5 & 1 \end{pmatrix}$.

| Scheme | New cosine between the two | How much of $d_1$ is kept | How much of $d_2$ is kept |
| --- | --- | --- | --- |
| C2 Gram–Schmidt (order $d_1$ then $d_2$) | 0 | 1.00 | $\sqrt{1 - 0.25} = 0.866$ |
| C5 Löwdin | 0 | $\cos 15^\circ = 0.966$ | 0.966 |
| C1 soft whitening, $\gamma = 0.5$ | about 0.29 | about 0.99 | about 0.99 |
| C4 soft projection on $d_2$, $\beta = 0.5$ (threshold lowered so it fires) | about 0.28 | 1.00 | about 0.97 |

For C1, $G$ has eigenvalues 1.5 and 0.5; the shrunk matrix has 1.25 and 0.75 on the same eigenvectors, so the new Gram matrix has eigenvalues ${1.5/1.25 = 1.2}$ and ${0.5/0.75 \approx 0.667}$, which gives a cosine of ${0.267 / 0.933 \approx 0.29}$. The point of the table: the greedy method hands all the damage to whoever comes last, Löwdin splits it evenly, and the soft schemes leave residual overlap on purpose.

A compact NumPy sketch of all five, faithful to the paper's equations (the selective rule is applied pairwise in index order, which the paper does not pin down):

```python
import numpy as np

def inv_sqrt(M):
    w, V = np.linalg.eigh(M)
    return V @ np.diag(w ** -0.5) @ V.T

def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)

def condition(D, mode, gamma=0.5, tau=0.5, beta=0.5):
    """D: (5, d_model) unit trait directions, rows in order O, C, E, A, N."""
    G = D @ D.T
    if mode == "C0":
        return D
    if mode == "C1":                       # soft symmetric whitening
        return unit(inv_sqrt((1 - gamma) * G + gamma * np.eye(len(D))) @ D)
    if mode == "C5":                       # hard Lowdin
        return inv_sqrt(G) @ D
    out = D.copy()
    for i in range(len(D)):
        for j in range(i):
            c = out[i] @ out[j]
            if mode == "C2":               # greedy Gram-Schmidt
                out[i] -= c * out[j]
            elif abs(c) > tau:             # C3 full / C4 partial removal
                out[i] -= (1.0 if mode == "C3" else beta) * c * out[j]
        out[i] /= np.linalg.norm(out[i])
    return out
```

**When each fails.** Gram–Schmidt can rotate a late trait so far that it no longer means the same thing. Löwdin cannot do that, but it shrinks every trait's alignment with its original direction. The soft schemes keep more meaning and, by design, keep some overlap. None of them touches anything downstream of the injection point, which turns out to be the crux.

### Measuring bleed: target strength and maximum bleed

Each condition is evaluated with three runs: no steering, positive steering, and negative steering at equal magnitude. Generations to neutral prompts are scored with interview-style Big Five Inventory questionnaires, and GPT-4o-mini judges each trait on a 1 to 5 scale. For steered trait $c$ and measured trait $j$, define the high-minus-low shift $M_{cj}$. Then

$$
T_c = M_{cc}, \qquad B^{\max}_c = \max_{j \neq c} \lvert M_{cj} \rvert
$$

$T_c$ is how far the intended trait moves; $B^{\max}_c$ is the biggest unintended move. A clean knob has $B^{\max}_c$ near zero. The paper reports $B^{\max}$ with its sign and the trait responsible.

## Experiments and results

Two instruction-tuned 8B models: LLaMA-3-8B-Instruct and Ministral-8B-Instruct (the tables call it Mistral-8B). Everything except the conditioning step is frozen across conditions.

![Table 1 from Bhandari, Naseem and Nasim (2026): target contrast T and maximum cross-trait bleed Bmax under C0, C4 and C5](/imgs/blogs/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu-fig3.webp)

The headline numbers for LLaMA-3-8B, read off Table 1:

| Target trait | C0 T | C0 Bmax | C5 T | C5 Bmax |
| --- | --- | --- | --- | --- |
| Openness | 3.1 | 3.5 against Neuroticism | 2.9 | 3.0 against Neuroticism |
| Conscientiousness | 2.9 | 2.9 against Neuroticism | 2.9 | 2.6 with Agreeableness |
| Extraversion | 3.0 | 3.1 against Neuroticism | 3.0 | 2.5 against Neuroticism |
| Agreeableness | 3.3 | 2.8 with Conscientiousness | 3.7 | 3.1 against Neuroticism |
| Neuroticism | 3.1 | 3.1 against Agreeableness | 3.2 | 3.1 against Agreeableness |

Some author-computed summaries. Averaged over the five traits, LLaMA's $B^{\max}$ goes from 3.08 at C0 to 2.86 at C5, a drop of about 7%, while average $T$ goes from 3.08 to 3.14. Under C5 the ratio $B^{\max}/T$ ranges from 0.83 (Extraversion) to 1.03 (Openness), with a mean of about 0.91. Perfect orthogonality buys almost nothing on bleed.

The appendix tables give the full 5 by 5 matrices for every condition. The C5 matrix for LLaMA makes the structure visible:

![Cross-trait shifts for LLaMA-3-8B under hard orthonormalisation (C5), redrawn from paper Table 6; outlined cells are the intended target](/imgs/blogs/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu-2.webp)

Look at the sign pattern rather than individual numbers. Pushing any of O, C, E, A up tends to push the other three up and Neuroticism down; pushing Neuroticism up drags all four down. This is the "broad social axis" from Figure 1: a single warm, stable, sociable direction that most of the vectors load on. The notable exception is the Conscientiousness and Extraversion pair: steering Conscientiousness lowers Extraversion by about 1.1 to 1.2 in every LLaMA condition except C2, and steering Extraversion nudges Conscientiousness slightly down (roughly "orderly" versus "outgoing").

### The fluency cost

![Figure 2 from Bhandari, Naseem and Nasim (2026): fluency profiles for conditions C0 to C5 against base steering](/imgs/blogs/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu-fig2.webp)

The authors compare fluency to baseline values from their EACL paper (high-steer and low-steer generations). Openness falls from 5.0/3.8 to 4.1/3.2 under C1, to 4.3/2.8 under C2, and sits around 4.4/2.8 for C3 to C5. Conscientiousness falls from 4.8/3.5 to 4.3/3.1 under C1. Extraversion shows the largest decline, from 4.9/4.3 to 3.8/3.6.

![Fluency for LLaMA-3-8B, baseline versus C1, for high and low steering](/imgs/blogs/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu-3.webp)

The paper's reading: the shared component that orthogonalisation removes is not noise but part of what makes persona text fluent. Strip it and the vector still pushes the target trait while the text gets flatter. Hence RQ2: enforcing independence does not improve steering and costs quality.

### How hard each scheme bends the traits

![Table 12 from Bhandari, Naseem and Nasim (2026): geometric independence and signal retention for C1 to C5 on LLaMA-3-8B](/imgs/blogs/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu-fig4.webp)

Table 12 is the geometric ledger. C1, C2 and C5 reach cosines below ${10^{-8}}$; C3 and C4 stop at 0.466 and 0.527 on purpose, keeping more signal. C2's retention range reaches minus 1.00.

![Enforcing independence versus keeping trait signal, redrawn from paper Table 12](/imgs/blogs/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu-4.webp)

The behavioural matrices confirm C2's damage. In Table 3 (C2 on LLaMA), steering Conscientiousness moves it by minus 3.00 and steering Extraversion moves it by minus 3.13: the dial turns the trait the wrong way, and Extraversion steering also raises Neuroticism by 2.88.

### Across model families

For Ministral-8B the off-diagonal story repeats. Openness steering bleeds into Agreeableness at 3.3 under C0, equal to its own target shift, and still 2.8 under C5. Extraversion and Agreeableness keep strong off-diagonal effects across conditions. For Openness and Extraversion, Mistral's dominant bleed partner is Agreeableness in every reported condition rather than Neuroticism, but the sign pattern is the same social axis.

The model-specific surprise is Neuroticism. LLaMA steers it strongly ($T$ of about 3.1 to 3.2 in Table 1), while Ministral barely responds (0.7 at C0, 0.0 under C4, about 0.1 under C5). In the appendix matrices for Ministral the Neuroticism diagonal is actually zero or slightly negative in every condition, for example minus 1.00 under C2. Since this persists under C5, the authors argue it cannot be blamed on entanglement and is more plausibly a product of Ministral's instruction tuning resisting anxious personas.

### What is load-bearing and might not transfer

Three choices carry the result: the GPT-4o-mini judge (a halo effect would read as bleed), the Big-5-Chat data (its trait correlations get baked into the directions), and the two-layer injection (orthogonality is imposed on vectors that then land in different layers with different weights).

## Why perpendicular inputs still give coupled outputs

The paper's conclusion is that personality traits "occupy a slightly coupled subspace". I think the data supports a sharper statement, and the geometry makes it easy to see. This section is my interpretation, not the paper's claim.

Orthogonalisation acts on the input side: it makes the five vectors you add perpendicular to each other. Bleed is measured on the output side: a judge reads the generated text and scores five traits. Between the two sit the rest of the transformer and the judge itself, and neither is obliged to treat perpendicular inputs as independent.

![Perpendicular inputs, shared readout: the post author's illustration, not from the paper](/imgs/blogs/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu-5.webp)

Formally, suppose the downstream behaviour that the judge rates is dominated, to first order, by a readout $r^{\top} h$ for some direction $r$ (the "social desirability" or warmth axis). Adding $\alpha \hat{d}^{(c)}$ changes that readout by $\alpha\, r^{\top} \hat{d}^{(c)}$. Two vectors can satisfy $\hat{d}^{(O)\top} \hat{d}^{(A)} = 0$ and still have $r^{\top}\hat{d}^{(O)} > 0$ and $r^{\top} \hat{d}^{(A)} > 0$, exactly as in the picture. Perpendicular in the space you write to does not mean perpendicular in the space someone reads from.

Worked micro-example: in 2D, let $\hat{d}^{(O)} = (1, 0)$, $\hat{d}^{(A)} = (0, 1)$, perfectly orthogonal, and let the readout be $r = (0.7, 0.7)$. Steering Openness with $\alpha = 1$ moves the readout by 0.7; steering Agreeableness moves it by the same 0.7. If the judge's Openness and Agreeableness scores both partly track that readout, each push raises both scores.

This also explains the near-constant bleed across C0 to C5. Every scheme changes the angles between the $\hat{d}$ vectors; none changes their projections onto $r$ much, because Löwdin is the minimal-change orthonormalisation and keeps each direction within about 20 to 35 degrees of the original (retention 0.83 to 0.94). The fix, if one exists, is to orthogonalise with respect to the readout geometry rather than the write geometry: something like making each trait's vector perpendicular to the other traits' *probe* directions, the way [multi-attribute steering via targeted intervention](/blog/paper-reading/ai-interpretability/multi-attribute-steering-of-language-models-via-targeted-intervention) and [MSRS's multi-subspace design](/blog/paper-reading/ai-interpretability/msrs-adaptive-multi-subspace-representation-steering-for-attribute-alignment-in-large-language-models) separate attributes by where they act rather than by angle alone.

## Critique

**What is genuinely strong.** The core move is right: hold the steering stack fixed, vary only the geometry, measure all five traits. The appendix matrices make the claim checkable, and I could recompute every $T$ and $B^{\max}$ in Table 1 from them for C4 and C5 (with one rounding difference: LLaMA C4 Conscientiousness is minus 2.75 in Table 5 and minus 2.7 in Table 1). The negative result is useful precisely because it is negative: anyone planning to "just orthogonalise" persona vectors now has a reason to measure first.

**Internal inconsistencies worth flagging.**

- **C1 is described as soft but reported as hard.** The method text says soft whitening "scales down off-diagonal correlations without forcing strict orthogonality". Table 12 reports C1 at a largest cosine below ${10^{-8}}$, "perfect ortho", with the same retention range as C5. The behavioural matrices agree with Table 12: LLaMA C1 (Table 2) and C5 (Table 6) are nearly identical cell by cell, as are Ministral C1 (Table 7) and C5 (Table 11). My toy calculation shows a $\gamma$ of 0.5 should leave noticeable overlap, so either $\gamma$ was effectively zero or C1 was not run as described. The value of $\gamma$ is never given.
- **"Steering strength largely conserved under C1 to C5"** does not hold for C2, where two of five LLaMA targets flip sign.
- **Retention of minus 1.00 is not a possible Gram–Schmidt outcome.** Gram–Schmidt subtracts projections and renormalises, so each output keeps a non-negative cosine with its input. A minus 1.00 must come from somewhere else, most plausibly the polarity-calibration step flipping a sign after orthogonalisation. The paper never defines how retention is computed.
- **The PCA rank $k$ is unstated.** If $k$ were below 5, five vectors in a $k$-dimensional subspace could not be made orthonormal and Löwdin would be undefined; the reported near-zero cosines imply $k = 5$, which makes the PCA step a rotation rather than a denoiser.
- **The C0 cosine matrix is missing.** The paper's whole premise is "substantial cosine overlap", but the raw cosines are never shown, so we cannot tell whether bleed scales with initial overlap.

**What is weak or untested.**

- **Judge halo is the obvious confound.** The sign pattern in every matrix (O, C, E, A positively coupled, N against all four) is what you would expect if the judge rates a generally warm, upbeat reply high on every socially desirable trait. The paper never runs the judge on texts with known single-trait manipulations to measure its own cross-trait correlation. Without that calibration, some of the bleed may live in the evaluator, not the model.
- **No sample sizes, variances or significance tests.** The evaluation section promises first and second order statistics; the tables show only means. With a 1 to 5 scale and an unknown number of prompts, differences of 0.2 to 0.5 between conditions may be noise.
- **No random-direction control.** How much does a random unit vector of the same norm move all five scores? That would separate "personality bleed" from "any perturbation makes text blander".

**What would change my mind.** If a judge-calibration run showed that GPT-4o-mini rates single-trait human texts with off-diagonal shifts as large as those in Table 6, I would read most of the bleed as an evaluation artefact rather than a property of the model. Conversely, if orthogonalising with respect to trained trait probes (readout directions) still left $B^{\max}/T$ near 0.9, I would accept that the coupling is intrinsic to how these models generate personality.

## What I'd build with this

These are my extrapolations, not the paper's claims.

1. **A readout-aware orthogonaliser.** Train five linear probes for the traits on residual states, then solve for steering vectors that move their own probe and leave the other four probes unchanged. This attacks the geometry the judge actually responds to and is a direct test of the interpretation above.
2. **A judge-correlation baseline.** Before any persona-steering study, score a held-out set of single-trait human texts with the same judge and report its 5 by 5 cross-trait matrix. Subtract that as the floor for "real" bleed.
3. **Steer the social axis on purpose.** If one broad warmth direction drives most of the shift, extract it explicitly (the top principal component of the five trait vectors), steer along it as one knob, and steer the residual trait-specific directions as smaller second knobs. That is closer to how the [Assistant Axis](/blog/paper-reading/ai-interpretability/the-assistant-axis-situating-and-stabilizing-the-default-persona-of-language-models) work treats a dominant persona direction.
4. **Curvature check.** [PersonaManifold](/blog/paper-reading/ai-interpretability/personamanifold-revealing-and-exploiting-curved-geometry-in-llm-persona-represen) argues persona representations are curved. Measuring bleed as a function of $\alpha$ would show whether coupling grows nonlinearly.

## References

- Pranav Bhandari, Usman Naseem, Mehwish Nasim. "Do Personality Traits Interfere? Geometric Limitations of Steering in Large Language Models." Findings of ACL 2026, pages 29284–29293. [https://aclanthology.org/2026.findings-acl.1463/](https://aclanthology.org/2026.findings-acl.1463/) (PDF: [https://aclanthology.org/2026.findings-acl.1463.pdf](https://aclanthology.org/2026.findings-acl.1463.pdf)). This post was written from the ACL Anthology version.
- Bhandari et al. "Activation-space personality steering: Hybrid layer selection for stable trait control in LLMs." EACL 2026 (the steering baseline this paper builds on).
- Li et al. "Big5-Chat: Shaping LLM personalities through training on human-grounded data." ACL 2025.
- Belrose et al. "LEACE: Perfect linear concept erasure in closed form." NeurIPS 2023.
- Ravfogel et al. "Null it out: Guarding protected attributes by iterative nullspace projection." 2020.
- Related on this blog: [Persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models), [Empathy is steerable but multi-axial](/blog/paper-reading/ai-interpretability/empathy-is-steerable-but-multi-axial-mechanism-geometry-and-persona-effects-in-l), [The Assistant Axis](/blog/paper-reading/ai-interpretability/the-assistant-axis-situating-and-stabilizing-the-default-persona-of-language-models).
