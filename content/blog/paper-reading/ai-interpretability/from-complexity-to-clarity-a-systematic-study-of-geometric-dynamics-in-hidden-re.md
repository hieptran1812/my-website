---
title: "From Complexity to Clarity: Where an LLM's Hidden States Know the Answer Is Wrong"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "How slicing the hidden-state tensor by layer, token span and basis shows that label-free correctness signals live in the last layers and the wrong steps, and why a one-line score, Norm Drop Rate, holds up better than fancier trajectory geometry."
tags: ["paper-reading", "hidden-state-geometry", "norm-drop-rate", "self-evaluation", "hallucination-detection", "residual-stream", "representation-geometry", "trajectory-analysis", "label-free", "emnlp-2026-findings", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "From Complexity to Clarity: A Systematic Study of Geometric Dynamics in Hidden Representations of LLMs"
  authors: "Xiang Li, Luzhe Sun, Matthew R. Walter, Jiawei Zhou"
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.1221/"
---

> [!tldr]
> **The claim.** When an LLM answers a question, the hidden states it produces across layers and generated tokens already carry a signal about whether the answer is right. The authors slice that hidden-state tensor along three axes (layer depth, token span, representation basis) and find the signal is not spread evenly. It sits in the last few layers and in the tokens where the reasoning goes wrong.
> **Why it matters.** That localization lets them throw away most of the machinery. Their Norm Drop Rate (NDR) is the mean hidden-state norm across layers divided by the final-layer norm. It needs no labels, no sampling, no verifier, and it matches or beats composite trajectory scores on two 7 to 8B models across seven benchmarks.
> **Most surprising result.** Response length alone scores 67.1 macro AUROC on Qwen2-7B-Instruct, the same as two of the "geometric" methods. After strict length matching, length collapses to 56.7 while NDR keeps 66.0, the smallest drop of any trajectory score.
> **Where it fails.** The absolute numbers are modest (62 to 68 macro AUROC), the hallucination-span analysis rests on GPT-4o annotations of one dataset, and the paper never pins down whether its "final-layer contraction" is a property of the model's computation or of the final normalization layer that sits in front of the LM head.

Hidden-state geometry papers have a familiar trap: a score fuses magnitudes, angles and curvature into one number, works a bit better, and nobody can say which ingredient did the work or whether it survives a boring confound.

This paper is a cleanup job. Given one prompt and one greedy generation, can the hidden states alone tell whether the answer is correct, and *where in the tensor* does that information live? Mostly in one place, it turns out, and once you know the place a far simpler score does the job.

![Figure 1 from Li et al. (2026): the three-axis diagnostic framework over the hidden-state tensor](/imgs/blogs/from-complexity-to-clarity-a-systematic-study-of-geometric-dynamics-in-hidden-re-fig1.webp)

## 1. The object of study: one tensor per response

In label-free self-evaluation you generate one response, may not train a probe, sample alternatives or call a verifier, and must output a scalar $s(H)$ where higher means "more likely correct". Labels appear only afterwards, to measure how well the score separates correct from incorrect answers (AUROC, AUPR and FPR@95).

Take a decoder-only Transformer $f_\theta$ with $L$ layers and hidden size $d$. For each generated token position $t \in \{1, \dots, T\}$ and each layer $l \in \{0, \dots, L\}$, log the residual-stream vector $h^l_t \in \mathbb{R}^d$. Layer $l = 0$ is the token embedding; $h^L_t$ is the state the unembedding consumes to produce the next-token distribution. Stack them into one tensor:

$$
H \in \mathbb{R}^{(L+1) \times T \times d}, \qquad H_{l,t,:} = h^l_t .
$$

For Qwen2-7B-Instruct that is 29 layer slots, a few hundred tokens and 3,584 dimensions.

### The token-mean layer trajectory

Most scores do not look at individual tokens. They first average over a token span $\mathcal{T} \subseteq \{1, \dots, T\}$ to get one vector per layer:

$$
\bar h^l_{\mathcal{T}} = \frac{1}{|\mathcal{T}|} \sum_{t \in \mathcal{T}} h^l_t, \qquad l = 0, \dots, L .
$$

Here $|\mathcal{T}|$ is the number of tokens in the span. The sequence $(\bar h^0, \dots, \bar h^L)$ is the **token-mean layer trajectory**: a discrete curve with $L+1$ points in $\mathbb{R}^d$, one curve per response. By default $\mathcal{T}$ holds all generated tokens and the curve lives in the native hidden space.

Analogy: a GPS trace of a delivery driver. You never see the route plan, but the shape of the trace might tell you whether the delivery went well.

### Three questions, three axes

The paper's framework asks one question per axis of $H$:

| Axis | Question | What gets varied |
| --- | --- | --- |
| Layer depth | Where along depth does correctness separability concentrate? | the layer window $[s_l, e_l]$ |
| Token span | Which response tokens drive the signal, and does it survive length control? | the span $\mathcal{T}$ |
| Representation | Is the signal stable when you change coordinates? | the basis: native, PCA, LM-head SVD, logits |

Each experiment changes exactly one axis and holds the scoring recipe fixed, which is why its conclusions are attributable.

![The hidden-state tensor as a layer by token grid with span, layer window and basis choices](/imgs/blogs/from-complexity-to-clarity-a-systematic-study-of-geometric-dynamics-in-hidden-re-3.webp)

## 2. Trajectory scores: the composite baseline and two single features

### The problem with composite scores

The closest prior work is Chain-of-Embedding (CoE; Wang et al., 2024). It defines per-step magnitude $M_l = \lVert \bar h^{l+1} - \bar h^l \rVert$ and per-step angle $A_l = \angle(\bar h^l, \bar h^{l+1})$, plus the endpoint quantities $Z_M = \lVert \bar h^L - \bar h^0 \rVert$ and $Z_A = \angle(\bar h^0, \bar h^L)$. Then it fuses them:

$$
\text{CoE-R} = \frac{1}{L} \sum_{l=0}^{L-1} \left( \frac{M_l}{Z_M} - \frac{A_l}{Z_A} \right).
$$

CoE-C instead maps each step to the complex plane, with radius $M_l/Z_M$ and phase $A_l$, and takes the modulus of the averaged vector. Neither tells you whether magnitude or angle does the lifting, so the authors propose scores that each isolate one property.

### Curvature: how sharply the path bends

**Mechanism.** At each interior layer, estimate velocity and acceleration with central differences, remove the part of the acceleration that is parallel to the velocity (that part only speeds the path up or slows it down), and keep the perpendicular part, which is pure turning.

$$
v^{(l)} = \frac{\bar h^{l+1} - \bar h^{l-1}}{2}, \qquad
a^{(l)} = \bar h^{l+1} - 2 \bar h^l + \bar h^{l-1}, \qquad
a^{(l)}_\perp = a^{(l)} - \frac{\langle a^{(l)}, v^{(l)} \rangle}{\lVert v^{(l)} \rVert^2} v^{(l)} ,
$$

$$
\text{Curv} = \frac{1}{L-1} \sum_{l=1}^{L-1} \frac{\lVert a^{(l)}_\perp \rVert}{\lVert v^{(l)} \rVert^2 + \epsilon} .
$$

Here $\langle \cdot, \cdot \rangle$ is the dot product and $\epsilon$ is a small constant that prevents division by zero.

**Tiny example (author-computed).** In 2D, take $\bar h^0 = (0,0)$, $\bar h^1 = (1,0)$, $\bar h^2 = (2,1)$. Then $v^{(1)} = (1, 0.5)$, $a^{(1)} = (0, 1)$. The parallel part of $a$ is $(0.4, 0.2)$, so $a_\perp = (-0.4, 0.8)$ with length about 0.894. With $\lVert v \rVert^2 = 1.25$, the local curvature term is about 0.72. A straight path gives exactly zero. Correct answers tend to have lower curvature, consistent with the [representational-curvature post](/blog/paper-reading/ai-interpretability/representational-curvature-modulates-behavioral-uncertainty-in-large-language-mo), so the score is negated before AUROC.

### Lateral Ratio: how much the path detours

**Mechanism.** Draw the straight line from the first point to the last. For every step, measure how much of it goes sideways relative to that line, and divide total sideways travel by total travel.

$$
\hat Z = \frac{\bar h^L - \bar h^0}{\lVert \bar h^L - \bar h^0 \rVert}, \qquad
\Delta^l = \bar h^{l+1} - \bar h^l, \qquad
\Delta^l_\perp = \Delta^l - \langle \Delta^l, \hat Z \rangle \hat Z ,
$$

$$
\text{LateralRatio} = \frac{\sum_{l=0}^{L-1} \lVert \Delta^l_\perp \rVert}{\sum_{l=0}^{L-1} \lVert \Delta^l \rVert + \epsilon} .
$$

$\hat Z$ is the unit vector of net displacement, $\Delta^l$ is the step from layer $l$ to $l+1$, and $\Delta^l_\perp$ is its component orthogonal to $\hat Z$. A perfectly direct path scores 0.

**Tiny example (author-computed).** Path $(0,0) \to (1,1) \to (2,0) \to (4,0)$. Net direction is $\hat Z = (1, 0)$. The three steps have lateral parts 1, 1, 0 and lengths about 1.414, 1.414, 2. Lateral Ratio is about ${2} / 4.83 \approx 0.41$. Correct answers again score lower.

![Curvature and Lateral Ratio on a 2D token-mean trajectory](/imgs/blogs/from-complexity-to-clarity-a-systematic-study-of-geometric-dynamics-in-hidden-re-1.webp)

**When these fail.** Both depend on angles, which non-orthogonal projections do not preserve (Section 6 shows this breaking in logit space). Lateral Ratio also anchors on $\bar h^L$, so anything odd about the final layer leaks into the whole score.

### Result: single features already match the composite

On Qwen2-7B-Instruct, Lateral Ratio gets the best macro AUROC of all methods (68.2%) and Curvature the lowest macro FPR@95 (79.2%). On Llama-3-8B-Instruct, Curvature is strongest at 63.0% macro AUROC. CoE-R lands at 63.9% and 56.8%. One property, measured cleanly, is enough.

## 3. The layer axis: the signal lives late

### Sweeping every layer window

**The problem.** A score computed over all layers mixes whatever the early layers do with whatever the late layers do. If the signal lives in a narrow band, the rest is noise that dilutes it.

**Mechanism.** For every contiguous window $[s_l, e_l]$, recompute the score on the sub-trajectory $(\bar h^l)_{l=s_l}^{e_l}$, with endpoint quantities like $\hat Z$ recomputed inside the window. Plot AUROC as a triangle heatmap with start layer on one axis and end layer on the other. Then count how often each layer appears in the top 5% of windows.

![Figure 2 from Li et al. (2026): window AUROC for four trajectory scores over every layer window, Qwen2-7B-Instruct](/imgs/blogs/from-complexity-to-clarity-a-systematic-study-of-geometric-dynamics-in-hidden-re-fig2.webp)

The heatmaps say three things:

- **Endpoint-anchored scores are last-layer scores.** Lateral Ratio's best window is $[6, 28]$, CoE-C's is $[10, 28]$, CoE-R's is $[20, 28]$. All end at the final layer. Cut the last layers off and performance drops sharply.
- **Curvature peaks a bit earlier.** Its best window is $[15, 21]$ at 0.703 AUROC versus 0.671 for the full window. That is the only case where a sub-window beats the full trajectory by more than a couple of points.
- **Early layers can flip sign.** Some early windows score below 0.5. The same geometric property that marks a correct answer in late layers can mark an incorrect one in early layers, which is a warning to anyone who averages over depth.

The [intrinsic-dimension phase post](/blog/paper-reading/ai-interpretability/emergence-of-a-high-dimensional-abstraction-phase-in-language-transformers) describes the broad middle of the network; this paper is about the late-layer commit.

### Final-layer norm contraction

With the signal pinned to late layers, the authors look at the simplest late-layer quantity there is: the norm. They plot the average difference in token-mean norm between correct and incorrect responses, layer by layer:

$$
\Delta \lVert \bar h^l \rVert_2 = \mathbb{E}\left[ \lVert \bar h^l \rVert_2 \mid c = 1 \right] - \mathbb{E}\left[ \lVert \bar h^l \rVert_2 \mid c = 0 \right] ,
$$

where $c \in \{0, 1\}$ is the correctness label (used here only for diagnosis).

![Figure 3 from Li et al. (2026): correct minus incorrect token-mean norm by layer, flipping sign at the final layer](/imgs/blogs/from-complexity-to-clarity-a-systematic-study-of-geometric-dynamics-in-hidden-re-fig3.webp)

Across all seven datasets, correct responses carry larger norms through most of the stack, then contract sharply at the last layer and the sign flips. Correct answers "brake hard" at the end.

## 4. Norm Drop Rate: the one-line score

### Definition

The paper turns that braking pattern into a scalar:

$$
\text{NDR} = \frac{\frac{1}{L+1} \sum_{l=0}^{L} \lVert \bar h^l \rVert_2}{\lVert \bar h^L \rVert_2} .
$$

The numerator is the average norm along the trajectory; the denominator is the final norm. A trajectory that runs at high norm and then contracts at the last layer gets a large NDR. Larger NDR predicts "correct".

That is the entire method: $L+1$ norms and one division.

### Worked example

Take a toy five-layer model (illustrative numbers, author-computed). A correct response has token-mean norms 10, 40, 60, 80, 30 at layers 0 to 4. The mean is 44 and the final norm is 30, so NDR is about 1.47. An incorrect response has norms 10, 35, 50, 65, 40. Its mean is 40, its final norm is 40, and NDR is 1.00.

![NDR on a toy trajectory with author-computed illustrative norms](/imgs/blogs/from-complexity-to-clarity-a-systematic-study-of-geometric-dynamics-in-hidden-re-2.webp)

### Why would the norm shrink? The residual-update geometry

Appendix H gives a clean mechanistic story. Write the residual recurrence as $h^{l+1} = h^l + f^l(h^l)$, where $f^l$ is the update from block $l$ (attention plus MLP). Expanding the squared norm:

$$
\lVert h^{l+1} \rVert_2^2 = \lVert h^l \rVert_2^2 + \lVert f^l(h^l) \rVert_2^2 + 2 \langle h^l, f^l(h^l) \rangle .
$$

The norm goes down only when the cross term is negative enough to beat the update's own size:

$$
\langle h^l, f^l(h^l) \rangle \lt -\tfrac{1}{2} \lVert f^l(h^l) \rVert_2^2 .
$$

So contraction means the final block writes an update that points substantially *against* the current state. For example, if $\lVert h \rVert = 10$ and $\lVert f \rVert = 4$, the norm shrinks only if the cosine between them is below $-8/40 = -0.2$ (author-computed).

The authors check this directly. On Qwen2-7B-Instruct, the cosine between the final update and the incoming state averages $-0.783$ for correct responses versus $-0.770$ for incorrect ones. Correct responses are more anti-aligned on 6 of 7 datasets at $p \lt 0.05$; CommonsenseQA is the exception ($p = 0.28$). The effect is tiny in absolute terms, a difference of 0.01 to 0.02 in cosine, which the authors honestly frame as "subtle but systematic".

### Results across the full benchmark grid

Seven benchmarks (GSM8K, MATH, MMLU, TheoremQA, CommonsenseQA, Belebele, MGSM), greedy decoding, up to 2,048 new tokens, two primary models.

| Method | Type | Qwen2-7B AUROC | Qwen2-7B AUPR | Llama-3-8B AUROC | Llama-3-8B AUPR |
| --- | --- | --- | --- | --- | --- |
| MaxProb | output | 62.6 | 72.5 | 60.3 | 66.5 |
| Entropy | output | 64.1 | 73.3 | 61.1 | 66.9 |
| Perplexity | output | 63.0 | 72.8 | 60.3 | 66.4 |
| CoE-R | trajectory baseline | 63.9 | 76.5 | 56.8 | 64.7 |
| CoE-C | trajectory baseline | 67.1 | 76.8 | 60.6 | 67.5 |
| Curvature | ours | 67.1 | 77.1 | **63.0** | **68.7** |
| Lateral Ratio | ours | **68.2** | 77.6 | 61.4 | 67.8 |
| NDR | ours | 68.0 | **78.3** | 62.3 | 67.9 |

*Macro averages over seven benchmarks, from Table 1 of the paper. Bold is best in column.*

The paired bootstrap (2,000 resamples) gives a sober picture: NDR beats Entropy by +3.8 AUROC on Qwen2 and +1.3 on Llama, and beats CoE-R by +4.2 and +5.4, all significant. Against the authors' own single features it is model-dependent: tied with Lateral Ratio on Qwen2 ($-0.2$, $p = 0.51$), tied with Curvature on Llama ($-0.6$, $p = 0.28$).

The largest per-dataset gap is MATH on Llama-3-8B, where Entropy gets 52.5 AUROC and NDR gets 69.2.

On Qwen2.5-Instruct at 3B, 14B and 32B (GSM8K and MMLU only), NDR is tied best, best, and second to Curvature (68.4 vs 69.1).

### Relation to output confidence

Since the logits are a linear map of $\bar h^L$, NDR could just be entropy in disguise. It is partly: Spearman $\rho = -0.50$ with entropy on Qwen2. When the authors regress entropy, perplexity and response length out of NDR (no labels used in the regression), the residual still scores 57.2 macro AUROC on Qwen2 and 60.3 on Llama. Adding NDR to a logistic classifier over those three output-level features improves macro AUROC by 5.5 and 7.4 points. Overlapping, not reducible.

## 5. The token axis: length, reasoning, and the wrong step

### Length is a strong confound

Incorrect responses are longer on every dataset. On MATH with Qwen2, correct answers average 374 tokens and incorrect ones 713. So response length is itself a correctness score, and a good one: 67.1 macro AUROC, above every output-level baseline and equal to CoE-C and Curvature.

The fix is strict matching. For each incorrect response $i$ with length $T_i$, pick the correct response from the same dataset with the closest length:

$$
j^*(i) = \arg\min_{j : c_j = 1} \lvert T_i - T_j \rvert ,
$$

with ties broken by example index. Then recompute AUROC on the matched subset. The median length gap after matching is zero (GSM8K yields 220 pairs).

![Macro AUROC before and after strict length matching, from Table 2](/imgs/blogs/from-complexity-to-clarity-a-systematic-study-of-geometric-dynamics-in-hidden-re-4.webp)

| Method | Raw | Length-matched | Relative drop |
| --- | --- | --- | --- |
| Token length | 67.1 | 56.7 | 15.5% |
| CoE-R | 63.9 | 61.5 | 3.8% |
| CoE-C | 67.1 | 64.2 | 4.3% |
| Curvature | 67.1 | 60.6 | 9.7% |
| Lateral Ratio | 68.2 | 64.9 | 4.8% |
| NDR | 68.0 | 66.0 | 2.9% |

Curvature drops 9.7%, which suggests (my reading) that length was riding along: longer responses average over more tokens and smooth the token-mean trajectory.

### Reasoning tokens carry the signal, not the answer

Since NDR averages over tokens, the signal could be spread across the whole chain of thought or sit only at the final answer. The token-region ablation settles it:

Full-response NDR scores 68.0 (Qwen2) and 62.3 (Llama); reasoning-only 67.1 and 61.2; answer-only 60.3 and 55.9; dropping the final token barely matters (67.5, 61.9).

Reasoning-only stays within about one point of the full response. Answer-only loses 6 to 8 points.

### The signal concentrates in hallucinated spans

The last token-axis experiment goes finer. For each incorrect GSM8K response, GPT-4o marks the minimal spans containing an invalid step, arithmetic slip, or unsupported claim. Those tokens form $\mathcal{T}_{\text{hall}}$; the rest of the same response forms $\mathcal{T}_{\neg\text{hall}}$. Annotations are analysis-only. Each group gets its own span-mean trajectory.

![Figure 4 from Li et al. (2026): score distributions for correct responses, hallucinated spans and non-hallucinated spans on GSM8K](/imgs/blogs/from-complexity-to-clarity-a-systematic-study-of-geometric-dynamics-in-hidden-re-fig4.webp)

The non-hallucinated parts of a wrong answer are geometrically indistinguishable from a right answer. Only the wrong step itself is off. That explains why full-response NDR works despite averaging: a short failure span with abnormal norm dynamics shifts the token mean enough to move the final-layer ratio.

## 6. The representation axis: change the basis, see what breaks

### PCA finds the signal but cannot choose it

**The problem.** Maybe the native coordinates hide the signal and a better basis would expose it. PCA is the obvious candidate: fit it on token-mean states across examples and layers, then project each layer's state onto the top $k$ components, $\tilde h^l = U_k^\top (\bar h^l - \mu)$, with $U_k \in \mathbb{R}^{d \times k}$ the principal directions and $\mu$ the mean.

![Figure 5 from Li et al. (2026): PC1 trajectories overlap while PC7 separates correctness in late layers, TheoremQA](/imgs/blogs/from-complexity-to-clarity-a-systematic-study-of-geometric-dynamics-in-hidden-re-fig5.webp)

The discriminative direction is not the high-variance one, and it is not at a consistent rank across datasets. With labels used to pick the best PC and layer, PCA reaches 72.4 macro AUROC, better than anything label-free. Take the labels away and it falls apart:

Label-selected PC and layer: 72.4. Naive sum of all PCs at the last layer: 59.6, below NDR's 68.0.

The bottleneck is not signal strength. It is unsupervised selection. This resonates with the [linear truth-encoding post](/blog/paper-reading/ai-interpretability/emergence-of-linear-truth-encodings-in-language-models): correctness-related directions exist, but finding them takes supervision. NDR sidesteps the issue by not using a direction at all.

### NDR is the most basis-stable score

The authors recompute every score in four bases: native hidden space, PCA ($k = 512$), the top right-singular directions of the unembedding $W_U$ (LM-head SVD), and logit space $z = W_U h$.

| Score | Hidden | LM-head SVD | Logit | PCA | Spread |
| --- | --- | --- | --- | --- | --- |
| CoE-R | 63.9 | 63.6 | 64.5 | 58.8 | 5.7 |
| CoE-C | 67.1 | 63.3 | 55.4 | 67.6 | 12.2 |
| Curvature | 67.1 | 65.9 | 62.4 | 68.3 | 5.9 |
| Lateral Ratio | 68.2 | 62.4 | 55.5 | 68.3 | 12.8 |
| NDR | 68.0 | 65.1 | 66.9 | 66.1 | **2.9** |

Angle-heavy scores collapse in logit space. Lateral Ratio goes from 68.2 to 55.5 because $W_U$ is far from orthogonal: it stretches some directions and squashes others, so angles between steps stop meaning what they meant. Norms also change under $W_U$, but they change more smoothly, and NDR is a ratio of norms of the same trajectory, so a uniform stretch cancels.

### Cost

On cached hidden states NDR takes 0.076 ms and 0.028 MB per response, about 5 times faster and 29 to 57 times lighter than the other trajectory scores. The real cost, logging $H$ with white-box access, is shared by all of them.

## 7. Critique

### What is strong

- **One axis at a time.** Conclusions you can attribute.
- **Taking length seriously.** Reporting that a length baseline ties the geometric methods, then matching it away, is the single most useful thing in the paper.
- **Honest framing of NDR.** Appendix L explicitly calls the comparison a performance, robustness and cost trade-off, not domination, and the bootstrap table shows the ties.

### What is weak or unresolved

- **What exactly is $h^L$?** The paper says $h^L$ is "the representation supplied to the language-model head". In the standard Hugging Face implementations of Llama and Qwen2, the last entry of the returned hidden states is taken *after* the final RMSNorm. If that is what was logged (my reading of their wording, not something the paper confirms), then the "final-layer contraction" is at least partly the normalization layer rescaling a large residual down to a fixed-scale vector. NDR would then mostly rank responses by their average pre-norm residual magnitude, and the denominator would mostly measure how aligned the final-layer token states are, since averaging many normalized vectors shrinks the result when they point in different directions. That would also complicate the Appendix H story, which assumes the last step is a residual update. This is testable in an afternoon: log the last block's output before the final norm and recompute NDR.
- **The absolute level is modest.** 68 macro AUROC on the better model is a useful signal, not a detector. FPR@95 for NDR is 83.4% on Qwen2: to keep 95% of correct answers you still flag fewer than one in five incorrect ones.
- **AUPR is flattered by base rates.** Correct is the positive class, and most datasets are mostly correct (GSM8K accuracy 83.3%, so a random score already gets AUPR near 83). The 78.3 macro AUPR headline means more on TheoremQA (accuracy 27.6%, NDR AUPR 47.3) than on GSM8K. This is author-computed context, not a flaw in the reporting.
- **The span analysis is narrow.** One dataset, one judge (GPT-4o), and 137 annotated responses out of the 220 incorrect GSM8K answers (220 = 1,319 minus 1,099, author-computed). The paper says unparseable judge outputs were dropped but does not report how many, or whether the dropped cases differ.
- **A small labelling trap.** "2.9" appears twice with different meanings: a 2.9% *relative* drop under length matching (Table 2) and a 2.9 *percentage-point* spread across bases (Table 5). The coincidence makes it easy to misquote either.
- **Greedy decoding only, two families.** The authors flag both.

### What would change my mind

If logging the residual *before* the final RMSNorm made the final-layer flip in Figure 3 disappear while NDR kept its AUROC, I would read NDR as an average-norm score with a normalization artifact in the denominator, not as evidence of a "braking" computation. Conversely, if the flip survived pre-norm logging and a model without a final norm (or with it ablated) showed the same anti-aligned last update, the mechanistic story in Appendix H would be much stronger than its 0.01 cosine gap currently makes it.

## References

- Xiang Li, Luzhe Sun, Matthew R. Walter, Jiawei Zhou. *From Complexity to Clarity: A Systematic Study of Geometric Dynamics in Hidden Representations of LLMs.* Findings of EMNLP 2026, pages 25843 to 25861. [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.1221/), [PDF](https://aclanthology.org/2026.findings-emnlp.1221.pdf). This post was written from the Anthology (venue) PDF.
- Code: [github.com/Zesearch/llm-trajectory-geometry-analysis](https://github.com/Zesearch/llm-trajectory-geometry-analysis)
- Yiming Wang et al. *Latent Space Chain-of-Embedding Enables Output-free LLM Self-Evaluation.* arXiv:2410.13640, 2024.
- Related on this site: [representational curvature](/blog/paper-reading/ai-interpretability/representational-curvature-modulates-behavioral-uncertainty-in-large-language-mo), [flowing logics](/blog/paper-reading/ai-interpretability/the-geometry-of-reasoning-flowing-logics-in-representation-space), [linear truth encodings](/blog/paper-reading/ai-interpretability/emergence-of-linear-truth-encodings-in-language-models).
