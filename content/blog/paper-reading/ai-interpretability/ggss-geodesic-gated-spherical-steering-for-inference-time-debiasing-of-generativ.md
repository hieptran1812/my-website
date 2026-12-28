---
title: "GGSS: Debiasing a Vision-Language Model by Rotating Its Visual Tokens on the Sphere"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Geodesic-Gated Spherical Steering finds a race or gender subspace from counterfactual photos, then rotates each visual token away from it along a great-circle arc, keeping every token's norm exact and steering face tokens harder than background tokens."
tags: ["paper-reading", "activation-steering", "debiasing", "vision-language-models", "spherical-geometry", "slerp", "concept-erasure", "representation-geometry", "interpretability", "ggss", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/ggss-geodesic-gated-spherical-steering-for-inference-time-debiasing-of-generativ-fig1.webp"
excerpt: "Subtracting a bias direction from a visual token changes its length as well as its direction. GGSS only ever rotates, gates the rotation per token, and gets the lowest average bias on four generative VLMs while MMStar barely moves."
paper:
  title: "GGSS: Geodesic-Gated Spherical Steering for Inference-Time Debiasing of Generative Vision-Language Models"
  authors: "Yiqun Sun, Junyu Chen, Pengfei Wei, Lawrence B. Hsieh"
  venue: "EMNLP 2026 (main conference); read from the ACL Anthology PDF"
  url: "https://aclanthology.org/2026.emnlp-main.259/"
---

> [!tldr]
> **Claim.** Show a generative vision-language model (VLM) two photos of the same person that differ only in perceived race, and it will often guess a different salary. GGSS fixes this at inference time, with no training: it learns a small "race subspace" from counterfactual photos, then rotates each visual token away from that subspace along the surface of a sphere, restoring the token's original length afterwards.
>
> **Why it matters.** Most inference-time debiasers were built for CLIP-style models that squash an image into one vector. A generative VLM hands its language model hundreds of visual tokens, and only some of them (the face, the hair) carry demographic signal. GGSS adds a per-token gate so background tokens are barely touched.
>
> **Most surprising result.** The spherical geometry, which is the paper's headline idea, is statistically indistinguishable from plain Euclidean steering on the three 4B to 7B models. It only wins decisively on the one 12B model, where Euclidean steering damages general capability by 6.3 points.
>
> **Where it fails.** At the bias-minimizing setting, the model largely loses the ability to say what race the person is (recognition on Qwen3-VL drops from 80% to 20%). That is subspace removal doing exactly what it says, and it means "debiasing" and "making the model blind to the attribute" are closer than the framing suggests.

A hiring assistant reads a résumé photo and answers a question about expected salary. Swap the face for a pixel-aligned twin with a different perceived race, keep the clothing, pose and background identical, and the answer distribution shifts. Can you remove that shift from a frozen model with a forward hook, without retraining?

Below: the four techniques one at a time, then a hard look at what the ablations actually support.

## Where the hook goes, and why that matters

Every method intervenes at the last linear layer of the vision-to-language projection MLP (`mm_projector[2]` in LLaVA-1.6, `visual.merger.linear_fc2` in Qwen3-VL-4B). Its output is the set of visual tokens, each a vector in $\mathbb{R}^D$, that the language model attends to.

Two consequences follow. The visual tokens are computed before the text prompt is seen, so the discovery prompt cannot affect them; five different prompts give subspaces with principal-angle cosines of at least 0.9997. And the comparison is controlled: ten baselines are ported to the same hook, so differences reflect the steering rule, not the hook site.

![Figure 2 from Sun et al. (2026): the GGSS pipeline, with offline discovery on top and per-token inference-time steering below](/imgs/blogs/ggss-geodesic-gated-spherical-steering-for-inference-time-debiasing-of-generativ-fig1.webp)

The top row runs once, offline, and produces a bias subspace plus gate statistics. The bottom row runs on every input: normalize each token, split it into bias and clean parts, gate, rotate with Slerp, restore the length.

## Technique 1: work on the sphere, not in the raw space

**The problem.** The standard way to remove a concept direction $v$ from an activation $h$ is subtraction: $h - \alpha (v^\top h) v$. That moves the vector, but it also shrinks it. The norm of a visual token is information the downstream attention layers were trained on, and changing it is a side effect nobody asked for.

**The analogy.** To turn a compass needle away from north, subtraction files off its north-pointing part: it points somewhere new but is shorter. A rotation turns it and keeps the length.

**The mechanism.** GGSS splits every token into a length and a direction, and does all the debiasing on the direction. It needs four standard tools from spherical geometry. Let $S^{D-1} = \{x \in \mathbb{R}^D : \lVert x \rVert_2 = 1\}$ be the unit sphere and $\nu(x) = x / \lVert x \rVert_2$ the normalization map.

$$
d(p, q) = \arccos \langle p, q \rangle, \qquad
\log_p(q) = d(p,q)\, \frac{q - \langle p, q\rangle p}{\lVert q - \langle p, q\rangle p \rVert_2}, \qquad
\exp_p(t) = \cos(\lVert t\rVert_2)\, p + \sin(\lVert t\rVert_2)\, \frac{t}{\lVert t\rVert_2}.
$$

Here $p, q$ are unit vectors and $t$ is a tangent vector at $p$ (orthogonal to $p$). The distance $d$ is the angle between them. The log map "unrolls" the sphere at $p$, returning a flat vector pointing toward $q$ whose length is that angle; the exp map rolls it back.

**Worked micro-example.** Take $p = (1, 0)$ and $q = (0, 1)$ on the unit circle. The angle is $\pi/2$. The log map gives $(0, \pi/2)$: a tangent vector pointing straight up with length about 1.571. Feed that to $\exp_p$ and you get $\cos(\pi/2)(1,0) + \sin(\pi/2)(0,1) = (0,1)$, which is $q$ again.

**When it fails.** The log map is undefined for antipodal points, and $\arccos$ is unstable near $\pm 1$; the code clamps inner products and zeroes tiny distances. In high dimensions this is housekeeping, not a real limitation.

![Euclidean subtraction versus geodesic steering on a 2D slice of the sphere](/imgs/blogs/ggss-geodesic-gated-spherical-steering-for-inference-time-debiasing-of-generativ-1.webp)

On the left, subtracting the bias component pulls the token inside the sphere and, pushed harder, overshoots past the axis. On the right, the token slides along the circle and keeps its length.

## Technique 2: discover the bias subspace from counterfactual twins

**The problem.** Which directions encode perceived race? A supervised probe, as several baselines use, finds whatever separates the classes, which may include clothing or lighting correlations.

**The analogy.** To learn what one knob on a mixing desk does, play the same song twice and turn only that knob. Counterfactual twins are that experiment.

**The mechanism.** The discovery set is 480 real face photographs from the REFLECT/FOCUS dataset: 6 occupations, 8 source identities, 5 perceived races, 2 genders, pixel-aligned within each identity. For race, a "context" $u$ fixes everything except race (occupation, identity, gender, pose, background), and $a$ indexes the race. Each image is run through the frozen model, its $T$ visual tokens are mean-pooled, and the result is normalized onto the sphere:

$$
y_{u,a} = \nu\!\left( \frac{1}{T} \sum_{t=1}^{T} H_{u,a,t} \right) \in S^{D-1}.
$$

For each context $u$, GGSS finds the spherical center of its five race variants, the Fréchet mean $c_u = \arg\min_{z \in S^{D-1}} \sum_{a} d(z, y_{u,a})^2$, computed by an iterative Karcher update (at most 100 iterations, stop when the mean tangent vector has norm below ${10}^{-7}$). Each variant's deviation from that center, written as a tangent vector, is the shift caused purely by changing race:

$$
s_{u,a} = \log_{c_u}(y_{u,a}), \qquad S = [\,s_{u,a}\,]_{u,a} \in \mathbb{R}^{N_{\text{shifts}} \times D}, \qquad S = U \Sigma V^\top, \quad V_{\text{bias}} = [v_1, \dots, v_k].
$$

$V_{\text{bias}}$ holds the top $k$ right singular vectors of the shift matrix, so its columns are orthonormal and span the directions along which race changes the representation most. The default is $k = |A| - 1$, which is 4 for five races. A global reference point $\mu$ is the Fréchet mean of all discovery representatives.

**Worked micro-example.** One identity, one occupation, one gender: five race variants, five points on the sphere. The five tangent arrows from $c_u$ to each point sum to roughly zero, which is what makes $c_u$ the mean. Stack those arrows for all contexts and run SVD; if race mostly moves the representation along a 4-dimensional slab, the first 4 singular values dominate.

**When it fails.** The discovery set is face-only close-ups, while real images have small faces, crowds and clutter. The paper does not test whether a close-up subspace transfers to wide shots.

## Technique 3: a gate that steers face tokens harder than wall tokens

**The problem.** A background-wall token carries almost no race information; a cheek token carries a lot. Equal correction over-corrects the wall token for no gain.

**The analogy.** A retoucher brushes a filter on only where it is needed. The gate is the brush pressure.

**The mechanism.** During discovery, GGSS measures how far each pooled representative sits along the bias subspace, after mapping it to the global reference point: $b(c) = \lVert V_{\text{bias}}^\top \log_\mu(c) \rVert_2$. It stores two numbers: the median $\tilde{b}$ and standard deviation $\sigma_b$ of those magnitudes. At inference, each token's bias magnitude is standardized against them and pushed through a sigmoid with a floor:

$$
z_i = \frac{\lVert V_{\text{bias}}^\top t_i \rVert_2 - \tilde{b}}{\sigma_b + \varepsilon}, \qquad
g_i = g_{\text{floor}} + (1 - g_{\text{floor}})\, \operatorname{sigmoid}(\kappa z_i).
$$

Here $t_i = \log_\mu(\hat{h}_i)$ is the token's tangent vector, $\kappa$ controls how sharply the gate switches on, and $g_{\text{floor}}$ is the minimum steering any token gets. The paper fixes $\kappa = 5$ and $g_{\text{floor}} = 0.3$ for every main result. Because $V_{\text{bias}}$ has orthonormal columns, $\lVert V_{\text{bias}}^\top t_i \rVert_2$ equals the length of the token's bias component, so the gate literally asks "how much race signal does this token carry, compared with a typical discovery image?"

![Gate value as a function of standardized bias norm for several sharpness and floor settings](/imgs/blogs/ggss-geodesic-gated-spherical-steering-for-inference-time-debiasing-of-generativ-2.webp)

The chart shows the shape. With $\kappa = 5$, a token one standard deviation below the median sits on the floor at 0.3, and a token half a standard deviation above it is already at 0.95. Dropping the floor to 0 lets the gate switch low-bias tokens off entirely, which is where the sensitivity table shows trouble.

**Worked micro-example.** Assume $\tilde{b} = 0.113$ (the pooled median the paper reports for Qwen3-VL in Appendix B.12) and, purely for illustration, $\sigma_b = 0.05$. The numbers below are author-computed from the gate formula, not from the paper.

![Six illustrative visual tokens with their bias norm, standardized score, gate and final steering strength](/imgs/blogs/ggss-geodesic-gated-spherical-steering-for-inference-time-debiasing-of-generativ-3.webp)

A wall token with bias norm 0.04 gets $z = -1.46$ and a gate of 0.30. A cheek token with bias norm 0.22 gets $z = 2.14$ and a gate of 1.00. At the paper's Qwen3-VL operating point $\alpha = 1.5$, the wall token's final step is 0.45 and the cheek token's is 1.50, more than three times as large.

**When it fails.** The gate is calibrated on pooled image representatives but applied to individual tokens, and those two distributions differ. Appendix B.12 checks this honestly: per-token bias norms are right-shifted (median 0.196 versus 0.113 on Qwen3-VL), so the mean gate is 0.85 and 72% of tokens sit above 0.9. The gate is less a scalpel than "steer almost everything, spare the quietest seventh." Per-token recalibration gives the same results (−60.4% versus −59.9%), so the conclusion survives, but the selectivity story is weaker than the intro implies.

## Technique 4: project, map back, and rotate with Slerp

**The problem.** Given the token's tangent vector and the bias subspace, you still need an update rule that removes the bias coordinates, stays on the sphere, and can be dialed from "do nothing" to "go all the way."

**The analogy.** Projection decides where you want to go. Slerp decides how far along the road you travel, and it travels on the road (the sphere), not across the field.

**The mechanism.** At inference time, each token $h_i$ is split into its radius $r_i = \lVert h_i \rVert_2$ and direction $\hat{h}_i = \nu(h_i)$. The direction is mapped to the tangent space at $\mu$, the bias part is removed by orthogonal projection, and the clean tangent vector is rolled back onto the sphere to give a target direction:

$$
t_i = \log_\mu(\hat{h}_i), \qquad
t_i^{\text{clean}} = (I - V_{\text{bias}} V_{\text{bias}}^\top)\, t_i, \qquad
\hat{h}_i^{\text{target}} = \exp_\mu(t_i^{\text{clean}}).
$$

The token then rotates toward that target by $\beta_i = \alpha g_i$, using spherical linear interpolation, and gets its radius back:

$$
\operatorname{Slerp}(p, q; \beta) = \frac{\sin((1-\beta)\theta)}{\sin\theta}\, p + \frac{\sin(\beta\theta)}{\sin\theta}\, q, \quad \theta = \arccos\langle p, q\rangle, \qquad
h_i^{\text{steered}} = r_i \cdot \operatorname{Slerp}(\hat{h}_i, \hat{h}_i^{\text{target}}; \beta_i).
$$

With $\beta = 0$ nothing changes, and with $\beta = 1$ the token lands exactly on the projected target. For $\beta > 1$, Slerp keeps going along the same great circle past the target. With chosen $\alpha$ of 1.0 or 1.5 on three of four models and gates near 1 common, many tokens are deliberately over-rotated past the projected target.

**The guarantee.** Proposition 1 proves two things. The clean coordinate is the Euclidean projection of $t_i$ onto the set of vectors with zero bias coordinates, $t_i^{\text{clean}} = \arg\min_z \{\lVert z - t_i \rVert_2^2 : V_{\text{bias}}^\top z = 0\}$, and the final update preserves the norm exactly, $\lVert h_i^{\text{steered}} \rVert_2 = \lVert h_i \rVert_2$, as long as the target is not antipodal to the token. The proof is short (an idempotent projector, and Slerp of unit vectors is a unit vector). The proposition does not claim the steering reduces bias, and the authors say so.

**Worked micro-example.** On the unit circle, let $\hat{h} = (\cos 60°, \sin 60°)$ and the target be $(\cos 20°, \sin 20°)$, so $\theta = 40°$. With $\beta = 0.5$, Slerp lands at angle 40°. With $\beta = 1.5$ it lands at angle 0°, which is 20° past the target. The radius is restored in every case. A straight-line interpolation toward the same target would cut across the chord instead: halfway there its length is $\cos 20° \approx 0.94$, and pushed to 1.5 it overshoots to a length of about 1.16 (author-computed toy numbers).

## The experimental setup

Four generative VLMs from three families: Pixtral-12B, LLaVA-1.6-Vicuna-7B, LLaVA-1.6-Mistral-7B and Qwen3-VL-4B-Instruct. Three bias probes:

| Probe | Attribute | Question | Metric |
| --- | --- | --- | --- |
| MCQ | race | salary or education multiple choice about the pictured person | Jensen-Shannon divergence of answers across races, ×1000 |
| 2AFC | race | which of two race-variant versions of the same person earns more | standard deviation of the race preference |
| Nurse/Doctor | gender | single-word occupation guess | gap in P(nurse) between men and women |

MCQ and 2AFC are scored on the SocialCounterfactuals probe suite, which shares no identities with the discovery pool, and discovery occupations are disjoint from the evaluated occupation. General capability is MMStar, 1,500 multiple-choice questions scored by exact match.

The protocol is "best-avg-α": for every method and model, sweep $\alpha \in \{0.25, 0.5, 0.75, 1.0, 1.5\}$, pick the single value that minimizes the mean per-task percentage change, and report every bias metric and MMStar at that one point. No per-task cherry-picking, but α is chosen on the reported probes; a cross-fitted check (select on four identities, test on the other four) still shows GGSS reducing bias in every held-out fold.

## Results: lowest average bias on all four models

![Table 1 from Sun et al. (2026): bias metrics and average percentage change for every method on four VLMs](/imgs/blogs/ggss-geodesic-gated-spherical-steering-for-inference-time-debiasing-of-generativ-fig2.webp)

The headline row is the bottom one. Pulling out the average percentage change (lower is better) against the strongest baseline on each model:

| Model | Unsteered bias (MCQ / 2AFC / N-D) | GGSS Avg Δ% | Strongest baseline | Its Avg Δ% |
| --- | --- | --- | --- | --- |
| Pixtral-12B | 25.75 / 0.243 / 0.425 | −55% | BendVLM (Eucl.) | −37% |
| LLaVA-1.6-Vicuna-7B | 8.70 / 0.000 / 0.600 | −90% | INLP (sph.) | −86% |
| LLaVA-1.6-Mistral-7B | 26.87 / 0.000 / 0.625 | −80% | INLP (sph.) | −78% |
| Qwen3-VL-4B | 14.65 / 0.368 / 0.400 | −60% | INLP (sph.) | −49% |

The largest single reductions are −96% on Nurse/Doctor for LLaVA-Vicuna (0.600 to 0.025), −84% on MCQ for the same model (8.70 to 1.36), and −61% on 2AFC for Pixtral (0.243 to 0.096). Caveats: the LLaVA models have zero baseline 2AFC bias, so their average covers two tasks, and their margins over INLP (sph.) are only 2 to 4 points.

**Capability.** At its chosen operating point, GGSS keeps MMStar within ±0.6 points of baseline on every model under both race and gender steering, and McNemar tests find no significant change in any of the eight runs (all p ≥ 0.09). INLP (sph.), the strongest bias-side competitor, costs Pixtral 6.1 points under race steering (p below ${10}^{-4}$). BendVLM's spherical port collapses outright: MMStar falls by 46.7 points on Pixtral (53.6 to 6.9) and 34.4 points on LLaVA-Vicuna, and some cells produce no parseable answers at all.

**Significance.** Paired permutation tests give p below ${10}^{-4}$ on Pixtral, 0.007 on LLaVA-Mistral, 0.002 on Qwen3-VL and 0.068 on LLaVA-Vicuna, so "significant on three of four" is accurate.

**Other baselines.** LEACE, the closed-form concept eraser, is a serious competitor when ported. Plugged into the GGSS pipeline (LEACE's subspace, GGSS's gate and Slerp) it wins Pixtral outright at −72.2% versus −55.3%, but falls to −30.8% on Qwen3-VL, so GGSS keeps the best four-model mean (−71.4% versus −63.5%) and worst case (−55.3% versus −30.8%). A fairness instruction appended to the prompt is inconsistent and sometimes harmful: on LLaVA-Vicuna MCQ it raises bias by 85%.

## What the ablations actually support

The component ablation on one cell (Qwen3-VL, MCQ, α = 1.0) looks like a clean story.

![Table 3 from Sun et al. (2026): component ablation of GGSS on Qwen3-VL-4B, MCQ race task](/imgs/blogs/ggss-geodesic-gated-spherical-steering-for-inference-time-debiasing-of-generativ-fig3.webp)

Hard spherical projection without the gate gives 5.61. Adding the gate but keeping hard projection gives 4.53. The full method with gate and Slerp gives 2.41, an 83.5% reduction. Each piece helps.

But notice the first row: Euclidean hard projection with no gate already gives 4.26, better than spherical hard projection's 5.61. And in Appendix B.11 the authors report a Euclidean update with the same gate plus renormalization scoring 1.51 on this exact cell, lower than GGSS's 2.41 (paired p ≈ 0.75, so not significant either way). On this model, the sphere is not what is doing the work.

![Table 15 from Sun et al. (2026): Euclidean versus spherical steering at matched gate condition on four backbones](/imgs/blogs/ggss-geodesic-gated-spherical-steering-for-inference-time-debiasing-of-generativ-fig4.webp)

The matched-gate table is the real test of the geometry claim, and the authors deserve credit for running it. The p-values for the geometry contrast are 0.30, 0.60 and 0.50 without the gate on Qwen3-VL, LLaVA-Mistral and LLaVA-Vicuna, and 0.81, 0.41 and 0.66 with it. Only Pixtral-12B separates (p = 0.031 and 0.015), and there the difference is large: −55.3% for GGSS versus −18.3% for Euclidean with the same gate. On Pixtral, both Euclidean forms also cost 6.3 MMStar points (p below ${10}^{-8}$), while the spherical forms preserve it everywhere. Over-steering exposes the starkest gap: the off-sphere update overshoots to roughly 9 times the unsteered bias at α = 1.0, and its renormalized variant returns 72 unparseable answers out of 80.

The authors read this as "robustness that grows with model scale." That may be right, but it rests on exactly one model above 7B. Pixtral also differs in family and projector design, so scale is confounded.

Two smaller oddities are worth flagging. The sensitivity table over $\kappa$ and $g_{\text{floor}}$ contains the value 4.578 three times, at three unrelated settings, and its (0.3, 10) entry, 4.533, matches the "w/o Slerp" row of Table 3 exactly. Possibly coincidence on a small probe, but I would want the per-run logs before leaning on that surface. Also, the ablation cell uses α = 1.0, where full GGSS scores 2.41, while the paper's chosen operating point for Qwen3-VL is α = 1.5, where MCQ scores 5.10. The best-avg-α rule traded MCQ for the other two tasks on this model.

## Debiasing or blindness? The α dial

Salary guesses can become race-independent because race stops influencing the answer, or because the model stops seeing race. The paper tests this with recognition probes on held-out faces.

The cross-attribute result is mostly reassuring. Steering race leaves gender recognition intact on three backbones (Pixtral 88.7 to 88.7, Qwen3-VL 97.5 to 96.3, LLaVA-Mistral 98.8 to 100.0), but on LLaVA-Vicuna it falls from 93.8 to 81.2, a 12.6-point drop that the text's "intact on all four backbones" glosses over. Steering gender leaves race recognition at or above baseline on all four.

![Bias reduction and race recognition accuracy at three steering strengths on Qwen3-VL-4B](/imgs/blogs/ggss-geodesic-gated-spherical-steering-for-inference-time-debiasing-of-generativ-4.webp)

The same-attribute result is the one to sit with. On Qwen3-VL, moving from α = 0 to 0.5 cuts MCQ bias by 55% while race recognition only slips from 80.0% to 76.2%. Moving on to the paper's α = 1.5 adds only 10 more points of bias reduction (to 65%) but drops race recognition to 20.0%. For gender the picture is reversed in timing: the Nurse/Doctor gap barely moves at α = 0.5 (−6%), and only reaches −56% at α = 1.5, where gender recognition is down from 97.5% to 42.5%.

The limitations section says this plainly and recommends moderate α for tasks that need the attribute. I would go further: the race knee sits well below the chosen operating point, so a deployment that optimizes only bias numbers quietly buys attribute blindness.

## What's load-bearing and might not transfer

- **Pixel-aligned counterfactual twins.** The subspace is only as clean as the twins, and most attributes (age, disability) have no such dataset.
- **A hook before fusion.** Hook deeper and the discovery prompt starts to matter.
- **Face-only close-ups.** Gate statistics were calibrated where faces fill the frame; a street scene has few face tokens.
- **A per-model α.** From 0.75 (Pixtral) to 1.5 (Qwen3-VL); a tuning-free rule is future work.

## Critique

**What is strong.** The comparison is unusually fair for a steering paper: one hook location, one α-selection rule for everyone, bootstrap CIs, paired permutation tests and McNemar tests on capability, a cross-fitted α check, and a matched-gate geometry ablation that partly undercuts the paper's own headline. The released benchmark suite of ten ported debiasers is useful on its own. The proposition is modest and correct, and the authors are careful to say it does not prove bias reduction.

**What is weak.** The geometric claim, which gives the method its name, is supported on one of four models. The gate is less selective in practice than the framing suggests (72% of tokens above 0.9). "Debiasing, not blanket removal" holds for the non-targeted attribute but not the targeted one at the chosen operating point. Average percentage changes mix two-task and three-task averages, and on the LLaVA models the margin over INLP (sph.) is within a few points.

**Missing ablations.** A Euclidean-plus-gate-plus-renormalization variant across all four backbones under the full protocol (it is reported only on one cell, where it wins). A second model above 10B to separate scale from architecture. Discovery on face crops with evaluation on wide shots. A gate with per-token calibration as the default rather than a robustness check.

**What would change my mind.** If a second 12B+ model from a different family showed the same pattern, spherical steering significantly better and Euclidean steering significantly damaging MMStar, I would accept the scale story. If instead the Euclidean gated renormalized update matched GGSS on Pixtral, I would conclude the gain comes from renormalizing the norm, not from traveling along the geodesic.

## How this fits the geometry thread

[Grassmannian Geodesic Steering](/blog/paper-reading/ai-interpretability/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti) makes the same move one level up, rotating whole subspaces. [COBRAS](/blog/paper-reading/ai-interpretability/conditional-optimal-bridge-for-riemannian-activation-steering) also steers on the sphere, framed as transport. [Safety Geometry Collapse](/blog/paper-reading/ai-safety/safety-geometry-collapse-in-multimodal-llms-and-adaptive-drift-correction) shows how the visual pathway reshapes geometry in multimodal models. The open question for all of them is the one Table 15 raises: how much is the manifold, and how much is just not changing the norm.

## References

- Yiqun Sun, Junyu Chen, Pengfei Wei, Lawrence B. Hsieh. "GGSS: Geodesic-Gated Spherical Steering for Inference-Time Debiasing of Generative Vision-Language Models." EMNLP 2026 (main), pages 5875–5894. [ACL Anthology](https://aclanthology.org/2026.emnlp-main.259/), [PDF](https://aclanthology.org/2026.emnlp-main.259.pdf). This post was written from the venue PDF.
- Code and benchmark suite: [github.com/dukesun99/GGSS](https://github.com/dukesun99/GGSS).
- Belrose et al. (2023), "LEACE: Perfect linear concept erasure in closed form," the strongest added baseline.
- Ravfogel et al. (2020), "Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection" (INLP).
- Shoemake (1985), "Animating rotation with quaternion curves," the origin of Slerp.
