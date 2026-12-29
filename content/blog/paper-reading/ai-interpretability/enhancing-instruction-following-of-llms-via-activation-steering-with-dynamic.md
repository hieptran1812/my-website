---
title: "DIRECTER: Activation Steering That Is Allowed to Say No, One Token at a Time"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How DIRECTER boosts instruction following by scaling the key cache, rejects steered tokens the raw model finds implausible, and what its tables do and do not show."
tags: ["paper-reading", "ai-interpretability", "activation-steering", "instruction-following", "kv-cache", "decoding", "attention", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Enhancing Instruction Following of LLMs via Activation Steering with Dynamic Rejection"
  authors: "Minjae Kang, Jaehyung Kim"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2603.06745"
---

> [!tldr]
> - **Claim.** Pushing a model to attend harder to the instruction often breaks the task, so the push should be checked at every decoding step and weakened when it goes too far.
> - **Method.** DIRECTER multiplies the cached keys of the instruction tokens by a large constant, accepts the steered next token only if the unsteered model also finds it reasonably likely, and otherwise halves the number of steered layers.
> - **Headline.** On Llama-3.1-8B-Instruct the seven-column average rises from 70.0 (no steering) to 76.5, against 72.1 for the best earlier steering baseline.
> - **Most useful idea.** The plausibility check also rescues other steering methods from their default, over-strong settings.
> - **Where to be careful.** On IFEval alone the margin over tuned baselines is under two points, random token positions keep a good share of the gain, and the layer ranking costs more than a second before the first token.

This post is based on the arXiv version (2603.06745v1, 6 March 2026), which carries the "Published as a conference paper at ICLR 2026" header. Numbers that I derived myself are marked "author-computed".

## The problem: emphasis has a price

Suppose you ask a model to write a travel itinerary in Shakespearean style and add one rule: no commas. A normal Llama-3.1-8B-Instruct writes lovely pseudo-Elizabethan prose and drops commas all over it. It understood the task and forgot the rule.

Activation steering tries to fix this at inference time, without retraining, by editing the model's internal computation so that the instruction gets more weight. Two earlier methods are the main reference points here. PASTA first profiles attention heads on extra data and then suppresses attention to non-instruction tokens in the chosen heads, while SpotLight nudges attention at every step so the instruction keeps a minimum share of the attention mass.

Both share a failure mode that the paper calls oversteering. Push hard enough and the model obeys the rule while losing the task. In the paper's example, the oversteered reply is "Verily I shall heed thy command. This missive will contain no such marks of punctuation." It contains no commas and no itinerary.

The obvious fix is to tune the strength. The trouble is that a fixed strength must serve every token of every response, and tokens differ. A comma position needs a push, but the next proper noun needs none. DIRECTER (from "dynamic rejection steering") treats strength as something to decide again at each step.

![Figure 1 from Kang and Kim (2026): at each step a steered distribution is compared with the raw one, and an implausible steered candidate triggers weaker steering](/imgs/blogs/enhancing-instruction-following-of-llms-via-activation-steering-with-dynamic-fig1.webp)

The overview shows the two outcomes. On the left, the steered pass produces a candidate the raw model considers implausible, so it is rejected and the intervention is weakened. On the right, the candidate passes and is decoded.

## The intervention: scaling cached keys

### Attention and the KV cache in one minute

In each attention layer, the current token builds a query vector, compares it with the key vector of every earlier token, turns the scores into weights with a softmax, and takes a weighted average of the value vectors. During generation the keys and values of past tokens are stored in the KV cache so they are not recomputed.

For layer $l$ and past position $i$, the raw score is

$$S^{(l)}_{t,i} = \frac{q^{(l)}_t \cdot k^{(l)}_i}{\sqrt{d}}$$

where $q^{(l)}_t$ is the query of the current token $t$, $k^{(l)}_i$ is the cached key of token $i$, and $d$ is the vector dimension used for scaling.

### The edit

Let $\mathcal{I}$ be the positions of the instruction tokens in the prompt, and $\mathcal{L}$ the set of layers chosen for steering. DIRECTER rewrites the cached keys as

$$k'^{(l)}_i = \begin{cases} \alpha \, k^{(l)}_i & i \in \mathcal{I} \text{ and } l \in \mathcal{L} \\ k^{(l)}_i & \text{otherwise} \end{cases}$$

with a key scaling factor $\alpha \ge 1$. The values are left alone. The paper reports that key scaling works better than value scaling, and notes that it needs no extra renormalization because the softmax does that for free. It also means the attention kernel is untouched, so optimizations such as FlashAttention still apply.

### A tiny worked example

The score is linear in the key, so scaling a key by $\alpha$ scales that token's score by $\alpha$. This is where I want to slow down, because it is not the same as "add emphasis". A positive score gets larger, but a negative score gets more negative.

Take four prompt tokens with scores ${2.0}$, ${1.0}$, ${0.5}$ and $-0.5$, where the last two belong to the instruction. The numbers below are my own illustration, not from the paper.

![Worked example: attention scores and weights for four tokens under key scaling factors of one, two and one hundred](/imgs/blogs/enhancing-instruction-following-of-llms-via-activation-steering-with-dynamic-1.webp)

In the figure, yellow marks the instruction tokens and gray the task tokens, and the two bars at factor one hundred are cut short to fit. At factor one, the instruction tokens hold about 0.18 of the attention. At factor two they hold about 0.23, and one of them has gained while the other has lost. At factor one hundred, the single instruction token with a positive score takes essentially everything.

So with a large factor, each head that had any positive instruction score ends up staring at its favorite instruction token, and instruction tokens with negative scores are effectively removed. That is my reading of the arithmetic, and it fits what the authors report: they use $\alpha = 100$ for everything, the effect saturates almost at once, and accuracy stays roughly stable from ${10}$ to ${10^5}$.

## Choosing strength by counting layers

If the scaling factor behaves like an on/off switch, it cannot be the volume knob. The paper's answer is to control strength through the number of steered layers. Its Appendix C.4 shows that total representational shift grows smoothly and monotonically as more top-ranked layers are scaled, while raising $\alpha$ flattens out quickly.

That makes the loop simple. Keep the layers in a ranked list. Start by steering all 32 of them, and if the result is rejected, keep only the top half, then the top quarter, and so on: 32, 16, 8, 4, 2, 1, and finally none.

### Why all-layers-always fails

The paper tests fixed strengths directly. In its notation, ST$k$ steers the top $2^{k-1}$ layers for every token, so ST1 is one layer and ST6 is all 32.

![Figure 2 from Kang and Kim (2026): fixed steering strengths versus the adaptive method, and the plausibility filter added to PASTA and SpotLight](/imgs/blogs/enhancing-instruction-following-of-llms-via-activation-steering-with-dynamic-fig2.webp)

Reading values off the left panel (so approximate), one or two layers give a small gain over the 77.5 baseline. From there accuracy falls, reaching roughly 53 when all 32 layers are steered all the time. The adaptive version reaches 81.8.

This is the strongest ablation in the paper. A method whose unconditional form destroys more than twenty points becomes a net gain purely by deciding when to apply itself.

## The plausibility gate

### The rule

At step $t$ the model first runs a normal, unsteered forward pass and gets the next-token distribution $p_t$. Let $i^*_t$ be its most likely token. It then runs a steered pass, gets $\tilde{p}_t$, and finds its most likely token $\tilde{i}^*_t$. The steered result is accepted only if

$$p_{t,\tilde{i}^*_t} \ge \beta \cdot p_{t,i^*_t}$$

where $\beta \in [0,1]$ is the plausibility threshold, set to 0.5 in all experiments. Note which distribution appears on both sides: the raw one. The steered pass may nominate a token, but the unsteered model votes on whether it is credible.

An analogy: the steered model is an eager assistant proposing the next word, and the original model is an editor who accepts any suggestion it would rate at least half as likely as its own first choice.

![The plausibility gate: the same raw distribution accepts a steered winner above the threshold line and rejects one below it](/imgs/blogs/enhancing-instruction-following-of-llms-via-activation-steering-with-dynamic-2.webp)

In the left panel the steered pass picks a word the raw model already rated highly, so it goes through, and the comma is avoided. In the right panel it picks a word the raw model rated far below the line, so the loop halves the layers and tries again. If nothing passes, the raw token is used. The strip of eight layers halving to four is only illustrative: the model in the paper has 32.

### What the gate guarantees

All experiments use greedy decoding, so the only thing taken from the steered pass is its argmax. This gives a clean bound that the paper does not spell out (author-computed). Every emitted token has raw probability at least $\beta$ times the raw maximum, so its raw log-probability is within $\ln 2 \approx 0.69$ nats of the greedy choice at $\beta = 0.5$.

DIRECTER is therefore a reranker restricted to a shortlist that the original model defines. That explains why text quality holds up, and it also marks the ceiling. If following the instruction requires a token the raw model finds unlikely, such as the first character of an unusual format, the gate will refuse it.

It also cannot catch a token that is plausible but wrong. The gate measures distance from the raw model, not correctness.

### The shortcut that saves most passes

Let $i^{**}_t$ be the second most likely raw token. If

$$p_{t,i^{**}_t} < \beta \cdot p_{t,i^*_t}$$

then no token other than the top one can clear the bar. The steered pass could only agree with the raw argmax or be rejected, so both paths emit the same token and the pass is skipped. Under greedy decoding this is exactly lossless.

The paper's detailed Algorithm 2 in the appendix omits this gate and samples from the final distribution, while the main-text Algorithm 1 includes it. Under sampling, the shortcut would change behavior, because the accepted steered distribution can differ from the raw one even when both agree on the top token. Implementers should know which variant they are running.

### When it triggers

![Figure 13 from Kang and Kim (2026): token change rate by number of decoding trials and by raw top-token probability](/imgs/blogs/enhancing-instruction-following-of-llms-via-activation-steering-with-dynamic-fig4.webp)

The horizontal axis is the raw probability of the top token and the vertical axis counts steering trials. Color shows how often steering changed the token. Above roughly 70 percent confidence the map goes almost white, so extra trials there buy nothing.

The authors suggest this leaves room to cut latency further. It also tells you where steering acts: on the hesitant tokens, where the model had real alternatives.

## Ranking the layers by attention sensitivity

### The idea

Halving the layer list only makes sense if the order is good: the layers kept longest should be the ones that matter most. The paper ranks them once, right after the prompt is processed. It steers one layer $\ell$ at a time and measures how much the hidden states move at every layer $j$.

Let $H^{(j)}_{\text{pre}}$ and $H^{(j)}_{\text{post}}$ be the hidden states just before and just after the attention block of layer $j$ in the raw pass, and let $H^{(j,\ell)}$ denote the same states when layer $\ell$ alone is steered. With cosine distance $d(\cdot,\cdot)$, the disturbance is

$$D_j(\ell) = \underbrace{d\big(H^{(j)}_{\text{pre}}, H^{(j,\ell)}_{\text{post}}\big) - d\big(H^{(j)}_{\text{pre}}, H^{(j)}_{\text{post}}\big)}_{\text{direct effect}} + \underbrace{d\big(H^{(j,\ell)}_{\text{pre}}, H^{(j)}_{\text{post}}\big) - d\big(H^{(j)}_{\text{pre}}, H^{(j)}_{\text{post}}\big)}_{\text{propagated effect}}$$

and the sensitivity of layer $\ell$ is the average over all $L$ layers:

$$\text{Sensitivity}(\ell) = \frac{1}{L}\sum_{j=1}^{L} D_j(\ell)$$

The first bracket asks how far the attention output moved, measured against the clean input. The second asks how far the attention input moved, measured against the clean output. Cosine distance is used because the softmax mostly redistributes weight, so direction matters more than length.

![Geometric sketch of the sensitivity score: raw and steered input and output vectors at a downstream layer, and the ranking that results](/imgs/blogs/enhancing-instruction-following-of-llms-via-activation-steering-with-dynamic-3.webp)

The layer numbers and bar heights in the sketch are invented to show the ranking step, not measured values. The raw-to-raw distance is subtracted twice. Since it does not depend on $\ell$, it cannot change the ordering, and Appendix C.2 drops it. What remains is the sum of two distances per layer.

One structural point is worth noticing (my observation). Steering layer $\ell$ cannot change anything computed before it, so every $D_j(\ell)$ with $j \lt \ell$ is zero, and early layers have more downstream layers to disturb. The authors argue the ranking is still not a simple function of depth, and the heatmaps bear that out. The paper also does not say which token positions the cosine distance is averaged over, so check the code if you reimplement it.

### What the ranking looks like

![Figure 15 from Kang and Kim (2026): how often each of the 32 layers is included at each steering strength, for three benchmarks](/imgs/blogs/enhancing-instruction-following-of-llms-via-activation-steering-with-dynamic-fig5.webp)

The horizontal axis is the layer index from 0 to 31, and the vertical axis is the strength level, with level one at the top being a single layer. The first and last layers dominate the low-strength sets. A block of early-middle layers fills in next, most clearly on IFEval and LIFBench.

GSM8K-Format looks different, with a sparser pattern that leans on the first and final layers. The authors take this as evidence that the important layers depend on the task, which argues for computing the ranking per prompt instead of hard-coding it.

### How much does the ranking matter?

| Variant (IFEval, mean accuracy) | Score |
| --- | --- |
| Zero-shot | 77.5 |
| DIRECTER | 81.8 |
| Ranking reversed | 79.0 |
| Random layer order | 80.2 ± 0.7 |
| Random token positions | 79.2 ± 1.1 |

Reversing the order hurts, which is good evidence that the score picks up something real. Random order, however, still gains 2.7 of the 4.3 points (author-computed). The gate does most of the work and the ranking adds a smaller margin on top.

The appendix says something similar about the formula itself. Using only the direct distance or only the propagated distance gives 81.5 each, against 81.8 for the sum. An L2-norm ranking gives 80.5.

## Results

### Main table

The benchmarks are IFEval (verifiable constraints such as "no commas"), LIFBench (instructions over long structured lists and documents, subsampled here to 467 examples), and GSM8K-Format, which the authors built by asking for grade-school math answers in a strict JSON shape. IFEval prompts were rewritten with gpt-4o-mini to separate task from instruction.

| Method | IFEval prompt / instr. | LIFBench list / one / multi | GSM8K format / task | Average |
| --- | --- | --- | --- | --- |
| Zero-shot | 73.5 / 81.5 | 63.4 / 68.6 / 40.9 | 79.2 / 82.7 | 70.0 |
| Few-shot | 74.8 / 82.2 | 55.5 / 57.7 / 42.2 | 98.9 / 87.1 | 71.2 |
| PASTA, tuned | 76.5 / 83.4 | 61.8 / 66.0 / 47.8 | 98.9 / 62.7 | 71.0 |
| SpotLight, default | 59.7 / 71.3 | 55.2 / 56.3 / 36.8 | 98.8 / 38.0 | 59.4 |
| SpotLight, tuned | 76.3 / 83.6 | 61.4 / 70.8 / 38.8 | 95.4 / 78.7 | 72.1 |
| DIRECTER | 78.8 / 84.8 | 64.4 / 70.0 / 51.7 | 99.1 / 86.9 | 76.5 |

The last column is an unweighted mean of the seven numbers to its left. The 6.5-point headline is DIRECTER against zero-shot, and against tuned SpotLight it is 4.4 points. DIRECTER is not first in every column: it trails tuned SpotLight on single-document tasks and few-shot prompting on GSM8K task accuracy.

The largest single contribution comes from multi-document LIFBench, where it gains almost eleven points over zero-shot. On IFEval alone, averaging the two columns, it beats either tuned baseline by about 1.85 points (author-computed).

### The oversteering picture

GSM8K-Format shows the trade-off most sharply, because it scores format and task separately.

![Scatter plot of format accuracy against task accuracy on GSM8K-Format for all methods in Table 1](/imgs/blogs/enhancing-instruction-following-of-llms-via-activation-steering-with-dynamic-4.webp)

Several methods reach near-perfect format compliance. What separates them is the vertical axis: default SpotLight keeps the JSON shape and loses the math. DIRECTER and few-shot prompting sit together in the top-right corner.

One caveat on reading "task accuracy": the appendix says it counts as correct "if the final numerical answer can be successfully parsed". Read literally, that measures whether an answer can be extracted, not whether it is right. It is probably loose wording, but it matters for this benchmark's central claim.

Note also that a three-line few-shot prompt does about as well here (98.9 and 87.1). Few-shot is weak on LIFBench's list and one-document columns, so it does not generalize the same way.

### Other model sizes

| IFEval mean | Llama-3.2 1B | Qwen-2.5 3B | Qwen-2.5 7B | Qwen-2.5 14B |
| --- | --- | --- | --- | --- |
| Zero-shot | 61.3 | 63.9 | 72.4 | 81.6 |
| Best other method | 61.4 | 67.8 | 74.9 | 81.9 |
| DIRECTER | 61.6 | 67.1 | 74.4 | 83.5 |

DIRECTER always beats zero-shot, but by 0.3 points on the 1B model, and it is first on only two of the four. The fair summary is that it does not collapse on any model, while several baselines fall below zero-shot somewhere.

### Robustness

![Figure 3 from Kang and Kim (2026): accuracy and token change rate across the plausibility threshold and the scaling factor, and accuracy across prompt templates](/imgs/blogs/enhancing-instruction-following-of-llms-via-activation-steering-with-dynamic-fig3.webp)

The left panel sweeps the threshold. The change rate falls steadily as the gate tightens, which is the expected mechanical effect, and every setting stays above the dashed baseline. The accuracy curve is jagged, though, with a dip at 0.3 and a peak at 0.5 of several points between them.

Decoding is greedy, so this is not seed noise; it suggests the score is sensitive to which few dozen prompts happen to flip, on a scale comparable to the effects being compared. The middle panel confirms the flat response to the scaling factor. The right panel shows similar results across four prompt templates that move the instruction around.

## The gate as a general safety net

The most portable result is that the check can be bolted onto other methods. For PASTA, a rejection raises its attention scaling factor tenfold (0.01, then 0.1, then 1.0, which is off). For SpotLight, it lowers the target attention share from 0.3 by steps of 0.1 down to zero.

In the right panel of Figure 2 above, this lifts default PASTA from about 73 to 78 and default SpotLight from about 69 to 79.5 (read off the plot). Those are large recoveries for a wrapper that needs no tuning data.

Two qualifications apply. The hand-tuned versions of both methods average about 80.0 on IFEval in Table 1 (author-computed), so the gate matches a tuning sweep rather than beating it. And the solid bars in that panel sit a few points above what Table 1's default rows average to, about 71 and 65.5, a mismatch the paper does not explain.

## Cost

| Measure (Llama-3.1-8B) | Zero-shot | DIRECTER |
| --- | --- | --- |
| Throughput | baseline | about 16% lower |
| Time to first token | 0.028 s | 1.160 s |
| Memory growth during generation | 94 MB | 185 MB |

Throughput and per-token time (about 20% higher) are reasonable, and DIRECTER is more than twice as fast as SpotLight in Figure 4. The time to first token is another matter. It is about 41 times the baseline (author-computed), because ranking needs one steered pass per layer before anything is emitted.

For long answers this amortizes away. For a chat product that streams short replies, a one-second stall is a visible cost, and prompts longer than the ones tested would presumably raise it. In the worst case a single token costs seven forward passes, one raw and six steered.

## Quality, fidelity, and needing a span

A gpt-4o-mini judge scored text quality from 1 to 5 and "task fidelity", meaning whether the response did the core task regardless of formatting rules. Quality is flat (4.40 against 4.39 for zero-shot). Fidelity reads 91.7 against 84.8.

That is a surprising jump for a method designed to emphasize the constraints, not the task. A blinded human study on 50 prompts with 10 annotators found 85.9 against 84.0, a gap about the size of one prompt. I would trust "does not hurt fidelity" and not yet "improves it by seven points".

The method also needs to know which tokens are the instruction. When the authors let the 8B model extract the span itself from the original, interleaved IFEval prompts, DIRECTER scores 80.1 against 78.3 for zero-shot. The gain shrinks from 4.3 to 1.8 points, and the appendix shows a case where the extractor grabbed the task instead of the constraint.

The paper also tries refusal control on a SORRY-Bench subset by prepending a refusal instruction and steering on it, moving the success rate from 59.9 to 63.3. A factuality test moves from 94.3 to 96.7. Both are small, single-setup results.

## Critique

**What is strong.** The problem is real and clearly shown. The fixed-strength sweep is a convincing demonstration that conditional application is the point, the gate is simple enough to reimplement in an afternoon, and the recoveries on PASTA and SpotLight show the idea is not tied to one intervention. Publishing the random-layer and random-token controls is to the authors' credit.

**What is weaker.** Random token positions still gain 1.7 of the 4.3 points (author-computed). The paper reads this as confirmation that the instruction span matters, which it partly is. It also means a sizable part of the effect comes from perturbing attention at all and letting the gate pick among plausible tokens.

**Missing control.** I would want the gate applied to a perturbation with no instruction content, such as random noise on keys or plain temperature sampling filtered by the same shortlist, scored on IFEval. That separates "steering toward the instruction" from "reranking the model's near-ties".

**Selection effects.** Baseline settings were tuned on IFEval, and the threshold sweep shown is also on IFEval. DIRECTER uses one fixed setting across benchmarks, which helps, but I saw no held-out split for choosing it in the main results. PASTA was run with about ten profiling examples instead of up to 1,000, and SpotLight was reimplemented.

**Noise.** Margins of one to two points on a few hundred prompts need error bars, and the main tables have none.

**What would change my mind.** If a noise-plus-gate control stayed at the zero-shot level on IFEval while DIRECTER kept its gain across several seeds or bootstrap intervals, I would accept that the direction of the push, not just the filtered jitter, is responsible.

## Where this sits

DIRECTER is one answer to a question several recent papers ask: how to steer without breaking the model. [SKOP](/blog/paper-reading/ai-interpretability/don-t-lose-focus-activation-steering-via-key-orthogonal-projections) edits the steering vector so that it stops moving attention away from tokens a head relies on. [MERA](/blog/paper-reading/ai-interpretability/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for) decides per input how hard to push, including not at all, using a probe that predicts error.

DIRECTER decides per token and uses no probe or training data, only the unmodified model as the referee. The price is that it can never go further from that model than the referee allows.

## References

- Minjae Kang and Jaehyung Kim. [Enhancing Instruction Following of LLMs via Activation Steering with Dynamic Rejection](https://arxiv.org/abs/2603.06745). ICLR 2026. arXiv:2603.06745v1.
- ICLR 2026 poster page: [iclr.cc/virtual/2026/poster/10009750](https://iclr.cc/virtual/2026/poster/10009750).
- Code, as linked by the authors: [github.com/mjk0618/directer](https://github.com/mjk0618/directer).
- Related on this site: [Don't Lose Focus: key-orthogonal steering](/blog/paper-reading/ai-interpretability/don-t-lose-focus-activation-steering-via-key-orthogonal-projections) and [MERA: steering with abstention](/blog/paper-reading/ai-interpretability/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for).
