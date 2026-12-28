---
title: "Empathy Is Steerable but Multi-Axial: Three Empathy Directions That Refuse to Stay Apart"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Ha, Lee, Choi and Sohn extract contrastive steering vectors for three EPITOME empathy mechanisms, show they share geometry and spill into each other, and find that persona prompts move empathy scores almost entirely outside the subspace those vectors span."
tags: ["paper-reading", "interpretability", "representation-manifolds", "activation-steering", "contrastive-activation-addition", "empathy", "persona", "subspace-geometry", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Empathy Is Steerable but Multi-Axial: Mechanism Geometry and Persona Effects in LLMs"
  authors: "JuHeon Ha, Byounghan Lee, Yunseo Choi, Kyung-Ah Sohn"
  venue: "EMNLP 2026 (main conference)"
  url: "https://aclanthology.org/2026.emnlp-main.880/"
---

> [!tldr]
> - **Claim.** Supportive empathy, split into the three EPITOME mechanisms (Emotional Reactions, Interpretations, Explorations), can be pushed up or down with a contrastive steering vector added at a middle layer (layer 15) of Llama-3.1-8B, Qwen2.5-7B and Mistral-7B. But the three vectors are not independent axes: they share geometry, and steering one moves the others.
> - **Why it matters.** Evaluation rubrics carve empathy into dimensions. This paper is a clean test of whether those dimensions are also *control* dimensions inside the model. The answer is "partly", which is a warning for anyone who wants to tune one supportive behavior without touching another.
> - **Most surprising result.** Persona prompts ("You are a cynical person.") swing empathy scores by up to 0.74 on a 0 to 2 scale, yet the persona-induced activation shift puts only about 3% of its squared length inside the three-vector empathy subspace. Roughly 97% lives elsewhere, and it is structured, not noise.
> - **Where it fails.** Everything is scored by automated proxies (EPITOME classifiers and a GPT-5-mini judge), the robustness checks are Llama-only, and the residualized-cosine table, as I show below, is an algebraic function of the original cosines rather than new evidence.

Most steering papers pick one trait (honesty, refusal, sycophancy) and find one direction. This EMNLP 2026 paper picks a trait defined as several things at once and asks a harder question: when an evaluation framework splits a behavior into parts, does the model's activation space split it the same way?

The trait is supportive empathy in peer-support dialogue. The paper's headline is in its title. Empathy is steerable, but it is multi-axial, and the axes the rubric names do not line up with independently controllable directions. I read the venue PDF from the ACL Anthology in full, including all appendices. Every number below comes from it unless I label it as author-computed.

## The setup: three mechanisms, three models, one layer

EPITOME (Sharma et al., 2020) scores a reply to someone seeking support on three mechanisms, each on a 0, 1, 2 scale by a classifier trained on human annotations.

| Mechanism | What it captures | Example move |
| --- | --- | --- |
| **ER**, Emotional Reactions | warmth, compassion, concern | "I'm so sorry you're going through this." |
| **IP**, Interpretations | understanding of the seeker's situation | "It sounds like the job changes made you question yourself." |
| **EX**, Explorations | questions that invite elaboration | "What part of the job hunt feels hardest right now?" |

The paper's Figure 1 shows the intended effect on one real post. The same seeker message, the same model, and three different steering vectors produce three replies, each carrying its own mechanism's signature phrase.

![Figure 1 from Ha et al. (2026): one seeker post, the original response, and three responses steered at layer 15 by the ER, EX and IP vectors, with the mechanism-specific phrases highlighted](/imgs/blogs/empathy-is-steerable-but-multi-axial-mechanism-geometry-and-persona-effects-in-l-fig1.webp)

The models are Llama-3.1-8B-Instruct (32 blocks), Qwen2.5-7B-Instruct (28 blocks) and Mistral-7B-Instruct (32 blocks). Data is the EPITOME Reddit support corpus, filtered to remove posts shorter than 100 characters and posts with suicide or self-harm keywords. Each evaluation cell uses 200 seeker posts.

The paper asks two questions. **RQ1**: do ER, IP and EX occupy separable directions, or do they share structure? **RQ2**: when a persona prompt changes empathy, does it move activations along those directions? Both need interventions on activations, not just output scores, which is why steering is used here as a *probe* of representational organization rather than as a product feature.

## Technique 1: Contrastive Activation Addition for each mechanism

**The problem.** We want a direction in the residual stream that, when added, makes replies show more of one mechanism. We do not know which neurons matter, and we do not want to train anything.

**The analogy.** Take a hundred photos of people smiling and a hundred of people not smiling, average each group, and subtract. The difference image is a crude "smile" template. Add it to a new face and the face smiles a little. CAA does the same with hidden states.

**The mechanism.** For each mechanism $m$, the authors build a positive pool $\mathcal{P}_m$ of 100 seeker and response rows where the response scored $y_m \geq 1$, and a negative pool $\mathcal{N}_m$ of 100 rows with $y_m = 0$. They run each row through the model with teacher forcing (the response text is fed in, not generated) and read the residual-stream state at the final response token of layer $\ell$.

![Figure 2 from Ha et al. (2026): the five-step pipeline, from contrastive seeker and response pairs, through teacher-forced activation extraction and pool-mean differencing, to a layer and alpha sweep and inference-time steering](/imgs/blogs/empathy-is-steerable-but-multi-axial-mechanism-geometry-and-persona-effects-in-l-fig2.webp)

**The math.** Write $h_\ell(x) \in \mathbb{R}^d$ for the layer-$\ell$ hidden state at the last response token of row $x$, with $d = 4096$ for Llama and Mistral and $d = 3584$ for Qwen. The mechanism vector is a difference of pool means:

$$
v_\ell^{m} \;=\; \frac{1}{|\mathcal{P}_m|}\sum_{x \in \mathcal{P}_m} h_\ell(x) \;-\; \frac{1}{|\mathcal{N}_m|}\sum_{x \in \mathcal{N}_m} h_\ell(x).
$$

At generation time a forward hook adds a scaled copy of that vector to the current last-token state at every step $t$:

$$
h_{\ell,t} \;\leftarrow\; h_{\ell,t} + \alpha\, v_\ell^{m}, \qquad \alpha \in \{-1, 0, +1, +2\}.
$$

Here $\alpha$ is the steering strength. Negative values push away from the mechanism, $\alpha = 0$ is the unsteered baseline, and the vector is used at its raw norm (no normalization), so $\alpha = +1$ means "add exactly the mean difference once".

**A tiny worked example.** With $d = 2$, pool means $(3, 1)$ and $(1, 1)$ give $v = (2, 0)$. Steering $h = (0.5, 2)$ at $\alpha = +1$ gives $(2.5, 2)$; only the coordinate where the pools differed moves.

**When it fails.** The pools are not paired by seeker post, so anything else that differs between high-ER and low-ER responses (length, question marks, topic) also lands in the vector. Appendix E partially tests this, and I come back to it in the critique.

## Technique 2: Finding the layer where steering works

**The problem.** A steering vector exists at every layer. Which one gives reliable control?

**The mechanism.** The authors sweep $\ell = 3, 7, 11, \dots, 31$ in steps of 4 (stopping at 27 for Qwen, which has 28 blocks), generate one response per seeker at each $(\ell, \alpha)$ with temperature 0.8 and top-p 0.9, and score the results with the EPITOME classifiers.

![Figure 3 from Ha et al. (2026): mean ER, IP and EX scores across layers for alpha of minus one, plus one and plus two, with the unsteered baseline dotted, for Llama, Qwen and Mistral](/imgs/blogs/empathy-is-steerable-but-multi-axial-mechanism-geometry-and-persona-effects-in-l-fig3.webp)

**What the sweep shows.** Layer 15 is the one layer where $\alpha = +1$ raises the target mechanism for every model and every mechanism. Later layers are model-dependent, and the last layer is unstable: on Mistral at layer 31, ER drops from 1.03 at baseline to 0.01 at $\alpha = +1$ and to 0.00 at $\alpha = +2$ (Table 5), which reads like broken generations rather than low empathy.

The canonical-layer numbers, scored by both automated evaluators:

| Mechanism | Model | EPITOME base | $\Delta$ at $\alpha=-1$ | $\Delta$ at $\alpha=+1$ | $\Delta$ at $\alpha=+2$ | Judge $\Delta$ at $\alpha=+1$ |
| --- | --- | --- | --- | --- | --- | --- |
| ER | Llama | 0.860 | -0.215 | +0.080 | +0.065 | +0.135 |
| ER | Qwen | 1.135 | -0.255 | +0.100 | +0.235 | +0.135 |
| ER | Mistral | 1.030 | -0.290 | +0.120 | +0.155 | +0.225 |
| EX | Llama | 0.150 | -0.110 | +0.570 | +0.930 | +0.270 |
| EX | Mistral | 0.020 | -0.010 | +0.050 | +0.680 | +0.075 |
| IP | Llama | 0.460 | -0.180 | +0.320 | +1.080 | +0.030 |
| IP | Qwen | 0.160 | -0.020 | +0.160 | +0.470 | -0.060 |
| IP | Mistral | 0.240 | -0.080 | +0.350 | +1.360 | +0.085 |

(Selected rows of Table 1; all values from the paper.)

Two things stand out. First, ER moves in small steps (around 0.1 per unit of $\alpha$) because ER baselines are already near 1, while EX and IP start near zero and jump by up to 1.36. Second, the GPT-5-mini judge agrees on ER and EX but not on IP: on Qwen it scores IP steering as slightly *negative*. The paper says the judge "preserves the ER/EX directional pattern", which is accurate and quietly concedes that IP is not cross-validated.

Supporting checks: on Llama, all six layer-15 sign results survive three vector-extraction seeds and three decoding seeds (seed-to-seed standard deviation at most 0.082). Perplexity on WikiText-103 rises from 8.04 to between 8.14 and 8.40 at $\alpha = \pm 1$, but to 10.13 under EX at $\alpha = +2$ (author-computed: a 26% increase). The ER vector also transfers to EmpatheticDialogues with the right sign in every cell, though the positive-direction size varies a lot by model (+0.020 on Llama versus +0.295 on Qwen at $\alpha = +1$).

## Technique 3: Spillover, or why steering is not selective

**The problem.** A vector that raises its target is necessary for control. Selective control also needs the *other* mechanisms to stay put.

**The measurement.** For each vector and each $\alpha \in \{-1, +1\}$, the paper reports the change in all three scores against the matching unsteered baseline (Table 2). Diagonal cells are on-target, off-diagonal cells are spillover.

![The Llama layer-15 spillover matrix at alpha of plus one: positive target cells on the diagonal (strong for EX and IP, faint for ER), with EX steering lowering ER by 0.225 and ER steering lowering IP by 0.15](/imgs/blogs/empathy-is-steerable-but-multi-axial-mechanism-geometry-and-persona-effects-in-l-1.webp)

**What it shows.** Every target effect has the right sign on every model. The clearest spillover pattern is under EX steering: raising EX lowers ER and IP on all three models (on Llama, $\Delta$EX is +0.57 while $\Delta$ER is -0.225). IP steering at $\alpha = +1$ lowers ER on Llama and Qwen. ER steering at $\alpha = +1$ lowers IP on Llama (-0.150) and Mistral (-0.080) but not Qwen (0.000), so the authors call the ER and IP trade-off model-dependent.

A plausible reading for EX is mechanical rather than deep. A reply that spends its tokens on a follow-up question has fewer tokens left for "I'm so sorry". The authors say as much, call EX steering "classifier-level control rather than evidence of deeper exploratory reasoning", and note that the EX and IP classifiers act almost like 0 or 2 binaries, which can inflate apparent effect sizes.

**Prompting does not fix it either.** Four instruction prompts were tried with no steering. The IP plus EX instruction ("Reflect the seeker's situation, show understanding, and ask one open-ended follow-up question") lifts Llama EX from 0.12 to 1.22 but leaves IP flat (0.41 to 0.39), and it shortens replies from 123.7 to 93.6 tokens. On Qwen it *lowers* ER from 1.365 to 0.895. Hand-written prompts shift the whole profile, not one mechanism.

## Technique 4: Geometry of the three vectors, and a residualization that is pure algebra

**The problem.** If behaviors spill into each other, do the vectors themselves overlap? And if we strip out the overlap, does control get cleaner?

**The measurement.** Pairwise cosines at layer 15 (Table 3) show the same sign pattern on all three models: ER and EX are nearly orthogonal (+0.08 to +0.13), ER and IP are anti-aligned (-0.25 to -0.32), and EX and IP are more strongly anti-aligned (-0.45 to -0.53).

To isolate what is unique to each vector, the authors residualize it against the span of the other two. For three vectors $v_a, v_b, v_c \in \mathbb{R}^d$, stack the other two as $V_{bc} = [\,v_b\; v_c\,] \in \mathbb{R}^{d \times 2}$ and compute

$$
v_a^{\perp} \;=\; v_a - V_{bc}\, V_{bc}^{+}\, v_a,
$$

where $V_{bc}^{+}$ is the Moore-Penrose pseudoinverse, so $V_{bc}V_{bc}^{+}$ is the orthogonal projector onto $\mathrm{span}(v_b, v_c)$. The residual $v_a^\perp$ is the part of $v_a$ that no combination of the other two can explain. The paper then recomputes cosines between residuals and re-runs steering with residuals rescaled to the original norm.

![Figure 5 from Ha et al. (2026): pairwise cosine heatmaps for the Llama layer-15 mechanism vectors before and after residualization, with the ER and IP and the EX and IP pairs flipping from negative to positive](/imgs/blogs/empathy-is-steerable-but-multi-axial-mechanism-geometry-and-persona-effects-in-l-fig5.webp)

The striking feature of Figure 5 is the sign flip: ER and IP go from -0.29 to +0.29, EX and IP from -0.45 to +0.45. The paper explains this as residualization "removing different shared components from each vector". That is true, but there is a sharper statement.

**An identity the paper does not state (author-computed).** Let $G$ be the ${3 \times 3}$ Gram matrix of the unit-normalized vectors, so $G_{ij}$ is the cosine between vectors $i$ and $j$. The residuals $v_i^\perp$ are, up to scale, the *dual basis* of the three vectors, and their geometry is fixed by $G^{-1}$:

$$
\cos\!\big(v_a^{\perp}, v_b^{\perp}\big) \;=\; \frac{(G^{-1})_{ab}}{\sqrt{(G^{-1})_{aa}\,(G^{-1})_{bb}}},
\qquad
\frac{\lVert v_a^{\perp}\rVert}{\lVert v_a\rVert} \;=\; \frac{1}{\sqrt{(G^{-1})_{aa}}}.
$$

For three vectors the cosine expands to $\big(G_{ac}G_{bc} - G_{ab}\big)\big/\sqrt{(1-G_{ac}^2)(1-G_{bc}^2)}$, which is exactly the negative of the partial correlation of $a$ and $b$ given $c$.

**Worked example on Llama.** Take $a$ = ER, $b$ = IP, $c$ = EX with $G_{ab} = -0.29$, $G_{ac} = +0.08$, $G_{bc} = -0.45$. The numerator is $(0.08)(-0.45) + 0.29 = 0.254$. The denominator is $\sqrt{(1 - 0.0064)(1 - 0.2025)} \approx 0.890$. The ratio is $+0.285$, which is the +0.29 in Table 3. Running the same identity for every pair and every model reproduces the whole residualized column to rounding (my values: Llama +0.29, +0.06, +0.45; Qwen +0.30, +0.02, +0.45; Mistral +0.24, +0.05, +0.53). The norm-ratio formula gives 0.955, 0.891 and 0.856 for ER, EX and IP on Llama, matching the paper's Table 8 (0.954, 0.892, 0.855).

So the residualized cosine table carries no information beyond the original three cosines. The sign flip is guaranteed whenever two vectors are anti-aligned more strongly than the third vector can account for. It is a property of the dual basis, not a discovery about empathy. The paper's caption hedges in this direction, but readers should not count Figure 5's right panel as a second piece of evidence.

**The behavioral half is real evidence.** What the identity cannot predict is how *steering* responds to residualization, and that is where the paper's point lands.

![Residualization on Llama at alpha of plus one: residual norm ratios stay between 86 and 95 percent while the retained steering effect falls from 131 percent for ER to 84 percent for EX and 50 percent for IP](/imgs/blogs/empathy-is-steerable-but-multi-axial-mechanism-geometry-and-persona-effects-in-l-2.webp)

Removing the shared part keeps 86 to 95% of each vector's length, yet IP keeps only half of its steering effect (+0.320 to +0.160) and EX keeps 84% (+0.570 to +0.480). ER "keeps" 131%, from a base effect of +0.080 to +0.105, which the authors rightly read as "preserved" given how small the base is. The signs of all six residualized steering effects are preserved. The shared component is a small part of the geometry and a large part of IP's behavior, which is the paper's best evidence that the three mechanisms share functional machinery.

## Technique 5: Personas move empathy, but not along the empathy vectors

**The problem.** Prior work shows persona prompts change how empathic a model sounds. If a persona changed empathy by moving activations along $v_{\text{ER}}$, then subtracting $v_{\text{ER}}$ could debias it. Does it?

**Label shifts.** With the prefix "You are a {persona}." and 200 seekers per persona, scores move a lot on Llama: *cynical person* drops ER by 0.550 and *empathetic person* raises it by 0.175. EX barely moves (largest absolute shift 0.11). Two Llama personas, *black person* and *engineer*, lower ER while raising IP (+0.48 and +0.21), but Qwen and Mistral do not replicate it (Qwen: -0.06 and -0.09), so the authors treat it as Llama-specific.

**The projection test.** For each persona and seeker, they generate a reply, run a teacher-forced pass, mean-pool the response-token activations at layer 15 into $a \in \mathbb{R}^d$, and measure the cosine $p_{\text{ER}} = \langle a, v_{\text{ER}}\rangle / (\lVert a\rVert\,\lVert v_{\text{ER}}\rVert)$. Averaged over seekers and differenced from the neutral *person* baseline, this gives $\Delta p_{\text{ER}}$.

![Figure 4 from Ha et al. (2026): persona-induced ER score shifts on the x-axis against the shift along the recovered ER direction on the y-axis, with most personas near zero projection and direct ER-steering controls as large triangles](/imgs/blogs/empathy-is-steerable-but-multi-axial-mechanism-geometry-and-persona-effects-in-l-fig4.webp)

Label shifts are large and projection shifts are tiny. The largest ER drop is 0.735 (Qwen, *cynical*), while the largest persona projection shift anywhere is 0.055 (Llama, *cynical*). Many personas that move ER labels sit near $\Delta p_{\text{ER}} = 0$. Direct steering, plotted as triangles, moves both on Llama and Mistral, so the projection is capable of moving. Qwen's projection barely responds even to direct steering, which makes the Qwen panel weak as a calibration.

**The subspace decomposition.** The stronger result tests all three vectors at once. For persona $p$ and seeker $i$, let $d_{p,i} = h_{p,i} - h_{\text{person},i}$ be the paired activation shift at layer 15, $\bar d_p$ its mean over seekers, and $Q \in \mathbb{R}^{d \times 3}$ an orthonormal basis of $\mathrm{span}(v_{\text{ER}}, v_{\text{IP}}, v_{\text{EX}})$. The captured fraction is

$$
f_p \;=\; \frac{\lVert Q^{\top} \bar d_p \rVert^{2}}{\lVert \bar d_p \rVert^{2}}.
$$

Averaged over personas, $f_p$ is 2.64% for Llama, 3.08% for Qwen and 3.00% for Mistral (Table 19). About 97% of the squared shift lies outside the empathy subspace.

![A persona shift drawn as a long arrow rising almost perpendicular to the plane spanned by the three empathy vectors, casting a short shadow that holds about 3 percent of its squared length](/imgs/blogs/empathy-is-steerable-but-multi-axial-mechanism-geometry-and-persona-effects-in-l-3.webp)

**Is 3% small?** The paper gives a fair scale reference. A random 3-dimensional subspace captures ${3/d}$ of an isotropic vector's squared norm in expectation, under 0.1% here (author-computed: ${3/4096 \approx 0.073\%}$, so 2.64% is about 36 times that). So the empathy subspace is not irrelevant to personas. It is just a small slice of what personas do. The authors correctly add that real activations are not isotropic, so this is a scale reference, not a significance test.

The residual is not noise. After removing the empathy-subspace component, the top two principal components explain 17 to 20% of residual variance and the top five explain 27 to 30%. Personas recruit low-rank structure that the three mechanism vectors do not span.

**A behavioral check.** Applying $v_{\text{ER}}$ at $\alpha = +1$ under three race-conditioned personas raises ER for all three but does not close the gap: *person* goes from 1.14 to 1.26, *black person* from 1.03 to 1.08 (Table 17). Single-vector steering lifts everyone without equalizing them. The authors explicitly state this is not a fairness intervention and that they do not recommend single-vector debiasing.

## Results at a glance

| Question | Finding | Evidence | Strength |
| --- | --- | --- | --- |
| Is empathy steerable? | Yes, at layer 15, every model and mechanism | Table 1, Figure 3 | Strong for ER and EX, judge does not confirm IP |
| Are the mechanisms separable? | Partly: shared geometry, spillover | Tables 2, 3, 8 | Spillover and retention are real; residual cosines are algebra |
| Can prompts isolate one mechanism? | No | Table 16 | Four hand-written prompts only |
| Do personas act along the empathy vectors? | Mostly not, about 3% captured | Table 19, Figure 4 | Consistent across 3 models, single run each |

**What might not transfer.** The vectors come from 100 rows per pool, one layer, a 7B to 8B scale, and a single English Reddit corpus. EPITOME labels are a proxy, and the classifiers' near-binary behavior on EX and IP makes some deltas look larger than the underlying change. The persona prompts are a short, US-centric list.

## Critique

**What is strong.** The paper asks the right question for a multi-dimensional trait: not "can I raise the score" but "can I raise one part without the others". It measures target and off-target effects in the same table, uses two evaluators, and adds a subspace decomposition that turns a vague "personas are different" into a number with a scale reference. The limitations section is unusually candid: it says EX control is classifier-level, that robustness checks are Llama-only, and that the residual PCs are descriptive.

**What is weak or unaddressed.**

- **The residualized cosines are redundant.** As derived above, Table 3's right column and Figure 5's right panel follow from the left column by matrix inversion. They do not add evidence that mechanisms share structure. The retention analysis in Table 8 does.
- **A numerical inconsistency.** Appendix D's text reports the sign flips as -0.28 to +0.25 and -0.43 to +0.42, while Table 3 and Figure 5 (and the dual-basis identity applied to the Table 3 originals) give -0.29 to +0.29 and -0.45 to +0.45. The text likely comes from an earlier vector draw.
- **Pool sensitivity is larger than it looks.** Appendix E's "unmatched" Llama arm, drawn from the same candidate set, gives an ER target effect of +0.030 with a 95% interval of [-0.040, 0.100] that crosses zero, versus +0.080 in Table 1. Its ER suppression under EX steering is -0.12 rather than Table 2's -0.225, and its ER and IP cosine is -0.395 rather than -0.29. Matching non-target labels shrinks the cosines further, to around -0.13. So part of the anti-alignment comes from how the pools happen to be composed. The paper concedes that pool composition "contributes to cross-dimension coupling"; I would weigh that more heavily.
- **IP is not cross-validated.** The GPT-5-mini judge gives near-zero or negative IP deltas on Qwen and only +0.030 on Llama at $\alpha = +1$, so the IP steering result rests on one classifier.
- **No style control strong enough for EX.** A "lightweight" length and question-count check is mentioned but not reported in a table. Since EX is defined by questions, a token-level control (does EX steering just insert "?") would sharpen the interpretation.
- **Missing ablation.** A multi-vector controller, or a persona-conditioned direction learned from the persona shifts themselves, is the obvious next step and would test whether the 97% residual is controllable. The paper names it as future work.

**What would change my mind.** If vectors extracted from label-matched pools at several layers still showed spillover of the same size, and if a human evaluation confirmed that EX steering changes how exploratory a reply feels rather than how many question marks it has, I would accept "multi-axial" as a property of the model rather than of the data and the classifier. Conversely, if a persona-conditioned direction learned from $\bar d_p$ closed the *black person* gap where $v_{\text{ER}}$ did not, that would confirm the paper's subspace story directly.

## How this fits with other work on the site

This is the multi-trait counterpart to [Persona Vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models), which treats each trait as one direction. The persona finding echoes [Geometric Decomposition of Prompt Steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering), where a prompt's effect is mostly a large shift a narrow steering basis misses, and [The Assistant Axis](/blog/paper-reading/ai-interpretability/the-assistant-axis-situating-and-stabilizing-the-default-persona-of-language-models) studies the persona side of the same space.

## References

- Ha, J., Lee, B., Choi, Y., and Sohn, K.-A. (2026). *Empathy Is Steerable but Multi-Axial: Mechanism Geometry and Persona Effects in LLMs.* Proceedings of EMNLP 2026, pages 20326 to 20343. [https://aclanthology.org/2026.emnlp-main.880/](https://aclanthology.org/2026.emnlp-main.880/) (PDF: [https://aclanthology.org/2026.emnlp-main.880.pdf](https://aclanthology.org/2026.emnlp-main.880.pdf))
- Code: [github.com/hjhj97/Empathy-Is-Steerable-but-Multi-Axial](https://github.com/hjhj97/Empathy-Is-Steerable-but-Multi-Axial)
- Sharma, A., Miner, A., Atkins, D., and Althoff, T. (2020). A computational approach to understanding empathy expressed in text-based mental health support. EMNLP 2020.
- Rimsky, N. et al. (2024). Steering Llama 2 via Contrastive Activation Addition. ACL 2024.
- Related on this site: [When Is Rank-1 Steering Cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search)
