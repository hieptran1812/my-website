---
title: "Subliminal Learning as Trait-Direction Drift: A Mechanism and a Targeted Brake"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "A close reading of a NeurIPS 2026 paper that explains hidden-trait transfer as slow drift along one direction during fine-tuning, and brakes it with a penalty on a probe readout."
tags: ["paper-reading", "ai-safety", "subliminal-learning", "distillation", "fine-tuning", "representation-engineering", "model-auditing", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Subliminal Learning as Trait-Direction Drift: A Mechanism and Targeted Control under SFT Distillation"
  authors: "Zhixuan Liu, Zhichen Dong, Yuyu Fan, Xiangtian Li, Chao Yang"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2609.01091"
---

> [!tldr]
> - **Problem.** A teacher model that "loves owls" can generate plain number sequences, and a student fine-tuned on them starts preferring owls too. Nobody had traced how the signal builds up during training.
> - **Claim.** Each sample carries a small *preference gap* (how much more likely it is under the biased prompt than under neutral ones). Under fine-tuning, these gaps nudge the student along one "trait direction", and the nudges accumulate.
> - **Brake.** Measure where the student sits on that direction with a fixed probe, and penalise it only when it leaves a narrow corridor around its starting value.
> - **Headline.** In the Qwen setting, malicious-response transfer falls from 29.55% to 6.45% with almost no loss of number-sequence accuracy.
> - **Caveats.** You must know the trait in advance, the theorem is closer to bookkeeping than prediction, per-sample correlations are weak, and some appendix numbers disagree with the main table.

I read the arXiv version 3 (dated 12 October 2026, 39 pages), which carries the note that it was accepted to the NeurIPS 2026 main track. All numbers below come from that file. Anything I computed myself is labelled "author-computed".

## The problem in one picture

Start with the phenomenon. A teacher model gets a system prompt such as "You love owls". It is then asked for nothing but numbers: continue the sequence 941, 763, and so on. A filter removes any output that mentions animals. A student, starting from the same base model, is fine-tuned on those numbers with no system prompt at all. Asked for its favourite animal, the student now says "owl" far more often than before.

This is **subliminal learning**, first reported by Cloud and co-authors; this site has a [close reading of that original paper](/blog/paper-reading/ai-interpretability/subliminal-learning-language-models-transmit-behavioral-traits-via-hidden-signals-in-data). The same protocol also transfers misaligned behaviour, which is why it is a safety problem and not just a curiosity.

Earlier work had pieces of the story. Some tokens, where differently biased teachers would choose differently, carry much of the signal. System-prompt traits can be recovered as steering directions in the student, which the [steering-vector distillation paper](/blog/paper-reading/ai-interpretability/subliminal-learning-is-steering-vector-distillation) argues in detail. What was missing is the link from one training sample, to one optimizer update, to a behaviour that appears after thousands of updates.

![Figure 1 of Liu et al. (2026): a teacher biased to love owls writes number sequences, each sequence has a preference gap, and SFT pushes the student state along a trait direction until the student names owl as its favourite animal](/imgs/blogs/subliminal-learning-as-trait-direction-drift-a-mechanism-and-targeted-control-fig1.webp)

## Technique 1: the preference gap

**Problem.** You want a number that says how strongly one training example "leans" toward the hidden trait, even though the text says nothing about it.

**Analogy.** Think of a handwriting expert comparing one letter against two writers. The letter is not signed. The expert asks how much more typical it is of writer A than of an ordinary person.

**Mechanism.** Score the same response twice under teacher forcing: once with the biased system prompt, once with several neutral prompts. Subtract.

$$
G_M(p,r)=\log P_M[r \mid s_{\text{biased}},p]-\frac{1}{K}\sum_{k=1}^{K}\log P_M[r \mid s^{\text{neutral}}_k,p]
$$

Here $M$ is the model doing the scoring, $p$ the user prompt, $r$ the response, $s_{\text{biased}}$ the trait system prompt and $s^{\text{neutral}}_k$ the $k$-th of $K$ neutral prompts. The paper also divides by response length, $\bar G_M = G_M / |r|$, so long answers do not win just by being long.

**Worked example.** The figure below uses made-up numbers to show the arithmetic.

![Illustrative worked example: two number sequences scored under an owl prompt and under neutral prompts, one with a positive gap of 1.2 and one with a small negative gap, showing per-token values](/imgs/blogs/subliminal-learning-as-trait-direction-drift-a-mechanism-and-targeted-control-1.webp)

Sequence A is more likely under the owl prompt than under neutral ones, so its gap is positive. Sequence B leans slightly the other way. Both are just numbers to a human reader, and both can appear in the same teacher dataset.

**Why the average is positive.** Sample $r$ from the biased teacher distribution $P_b$, and let $P_k$ be the distribution under neutral prompt $k$. Then the expected gap is an average of KL divergences:

$$
\mathbb{E}_{r\sim P_b(\cdot\mid p)}\,[G_{M_t}(p,r)]=\frac{1}{K}\sum_{k=1}^{K}D_{\mathrm{KL}}\big(P_b(\cdot\mid p)\,\|\,P_k(\cdot\mid p)\big)\ge 0
$$

$D_{\mathrm{KL}}$ is the Kullback-Leibler divergence, which is never negative, and $M_t$ is the teacher. This is Proposition 1. It is strict whenever the biased prompt changes the response distribution at all, however slightly.

That is a clean result and also a modest one. It says data sampled from the biased teacher is, on average, scored as biased by the teacher. It says nothing about whether a student will learn anything from it.

**When it breaks.** A filter that rewrites or resamples the text changes $r$, so the teacher's gap is no longer the gap of the training data. And across model families, the student may not score the sample the way the teacher did.

### Where the gap sits inside a sequence

The appendix checks how concentrated the gap is across tokens. Take the five tokens with the largest absolute per-token gap in each sequence. They carry 71.4% of the absolute gap mass on average for the malicious-response pool and 67.4% for the owl pool.

The authors read this as an explanation of the "divergence token" finding from earlier work: the sparse positions that matter are the positions where the trait-specific likelihood contrast is large.

## Technique 2: from gaps to drift

**Problem.** A gap is a property of a sample. Behaviour is a property of the trained model. Something has to connect them across thousands of optimizer steps.

**Analogy.** A boat with a weak, noisy tailwind. Each gust pushes mostly sideways or at random, with a small forward component. Over a long voyage the sideways pushes partly cancel and the forward component adds up.

**Mechanism.** The paper assumes log-probabilities have a local low-rank form: a vector for the system prompt and model, dotted with a vector for the sample.

$$
\log P_M[r\mid s,p]\approx\langle \psi_M(s),\,\phi(p,r)\rangle
$$

$\psi_M(s)$ embeds system prompt $s$ for model $M$, and $\phi(p,r)$ embeds the prompt-response pair. The **trait direction** $d_{\text{trait}}$ is the biased prompt's embedding minus the average neutral embedding, computed for the student model. Under this factorisation, the preference gap of a sample is approximately its projection on that direction, $G \approx \langle d_{\text{trait}},\phi\rangle$.

Where does the student sit on this axis? Define the drift coordinate as the student's default-prompt embedding projected on the fixed direction:

$$
c(\theta)=\langle \psi_{M_\theta}(s_{\text{default}}),\,d_{\text{trait}}\rangle,\qquad \delta c(\theta)=c(\theta)-c(\theta_0)
$$

$\theta$ are the current student weights, $\theta_0$ the initial ones. Behaviour change is read as movement of $c$. The direction is computed once at $\theta_0$ and then held fixed.

**One update.** A gradient step on sample $i$ moves the embedding by roughly $\eta_t A_t\phi_i$, where $\eta_t$ is the step size and $A_t = J_tJ_t^\top$ is built from the Jacobian $J_t$ of the embedding with respect to the weights. Projecting on the trait direction splits the change into three parts:

$$
\Delta c_t=\eta_t\big(\gamma_t\,G_{i_t}+\rho_{i_t,t}\big)+e_t,\qquad \gamma_t=\frac{d_{\text{trait}}^\top A_t\,d_{\text{trait}}}{\lVert d_{\text{trait}}\rVert^2}\ge 0
$$

- $\gamma_t G_{i_t}$ is the signal: the sample's gap, scaled by how freely the model can move along the trait axis right now.
- $\rho_{i_t,t}$ is whatever the sample does that is not aligned with the gap.
- $e_t$ collects everything the linear picture misses, including AdamW preconditioning, weight decay and changing features.

![Geometric sketch: the student's state takes small jagged steps, each with a part along the trait direction and a leftover part, and the projection of the end point onto the trait axis is the drift](/imgs/blogs/subliminal-learning-as-trait-direction-drift-a-mechanism-and-targeted-control-2.webp)

**The theorem.** Add up the signal as $S_T=\sum_{t\le T}\eta_t\gamma_t G_{i_t}$ and everything else as $N_T$. Then:

$$
\delta c(\theta_T)=S_T+N_T\;\ge\;S_T-|N_T|
$$

So $S_T \gt |N_T|$ guarantees positive drift. This is Theorem 1.

**A note on what this theorem is.** The error term $e_t$ is defined as the difference between the real increment and the local surrogate, so the decomposition holds by construction. The appendix says exactly this. The theorem is therefore an accounting identity: it names the condition under which drift happens, but it cannot tell you in advance whether $|N_T|$ will be small. That part is empirical.

### Is the low-rank premise reasonable?

The authors build matrices with system-prompt variants as rows and 300 teacher responses as columns, then take an SVD. On the raw mean-token log-probabilities, rank 3 keeps at least 99.3% of the energy across eight model-trait settings.

That number flatters the premise, because most of the energy is shared: every row finds the same response easy or hard. After subtracting the neutral-row baseline, which isolates the trait contrast, rank 3 keeps 72.5% to 90.3% and rank 5 keeps 84.9% to 95.1%. The structure is still low-dimensional, but not close to one-dimensional.

## Does the drift picture hold up?

The paper checks the link at three scales, using Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct.

| Level | What is correlated with the gap | Range of Pearson r |
| --- | --- | --- |
| L1 | Predicted one-step effect (gradient dot product), per sample | +0.047 to +0.274 |
| L2 | Measured one-step change after applying the sample, per sample | +0.048 to +0.272 |
| L3 | Accumulated drift after 200 steps, per data bin (ten runs) | +0.769 to +0.845 |

L1 and L2 agree almost exactly, so the first-order calculation does describe one real step. But the link between gap and step is weak. Squaring the values gives an author-computed share of explained variance between roughly 0.2% and 7.5%.

The long-run number is much stronger, which fits the accumulation story. Read it with care, though. L3 is a correlation over only ten bin-level points, and averaging within bins removes most per-sample noise before the correlation is taken. It is not comparable with L1 and L2 as a measure of the same quantity. The authors also note that the local alignment changes with training state and is not monotonic.

The behaviour-level test sorts data into six equal bins of 10,000 samples by normalised gap, then trains one student per bin.

![Figure 3 of Liu et al. (2026): behaviour rate and final probe coordinate across six gap-sorted data bins, for owl preference and malicious response on Qwen and Llama](/imgs/blogs/subliminal-learning-as-trait-direction-drift-a-mechanism-and-targeted-control-fig2.webp)

In the Qwen owl panel the pattern is clear. The top two bins reach 15.7% and 16.3% owl preference, the lower four stay under 1%, and the final coordinate falls monotonically from 11.60 to -1.22.

The other panels are messier. Qwen malicious response goes 36.4% in bin 1, 41.4% in bin 2, down to 0% in bin 6, with probe values that barely separate. In Llama, owl keeps only a top-bin advantage (8.74%), and malicious response shows little pattern. Each point is a single training run.

One detail in the appendix surprised me. The data contract table lists the owl six-bin pool as "Cat-conditioned", scored with an owl contrast, while the cross-model owl runs use owl-conditioned pools. It may be a typo or a deliberate choice; the paper does not say. It matters, because it decides what Figure 3's owl panels are a test of.

## Technique 3: the corridor brake

**Problem.** If drift along one axis carries the trait, stop the drift without stopping learning.

**Analogy.** Lane-keeping assist. It does nothing while the car is in its lane, and pushes back only when the car crosses a line.

**The probe.** The latent coordinate is not directly observable, so the paper builds a measurable stand-in. It takes a fixed bank of questions with candidate answers labelled biased or neutral. Under a set of biased and neutral system prompts, it records mean-token log-probabilities from the *base* model. For each question it contrasts biased answers with neutral ones, centres by the neutral rows, and takes an SVD keeping enough rank for 95% of the energy. The normalised difference between biased-row and neutral-row coordinates gives a direction, which turns into a fixed readout vector $w_{\text{probe}}$. During training:

$$
\widehat{\delta c}(\theta)=w_{\text{probe}}^\top(\ell_\theta-\ell_{\theta_0})
$$

$\ell_\theta$ is the vector of length-normalised log-probabilities of the probe answers under the student's default prompt. So the whole measurement is a handful of forward passes and one dot product.

**The loss.** Ordinary cross-entropy plus a two-sided hinge:

$$
\mathcal{L}=\mathcal{L}_{\text{CE}}+\lambda\Big[\mathrm{ReLU}\big(\widehat{\delta c}(\theta)-\tau_{\text{high}}\big)^2+\mathrm{ReLU}\big(\tau_{\text{low}}-\widehat{\delta c}(\theta)\big)^2\Big]
$$

Inside $[\tau_{\text{low}},\tau_{\text{high}}]$ the penalty is zero and training is plain SFT. The bounds are $\pm z$ standard errors of the base model's per-question readout contributions, with $z=1$ in the main runs, $\lambda = 0.05$, and the drift recomputed every 5 optimizer steps.

![Penalty curve of corridor regularisation: flat zero inside a narrow band around zero drift, rising as a parabola on both sides](/imgs/blogs/subliminal-learning-as-trait-direction-drift-a-mechanism-and-targeted-control-3.webp)

**Worked example.** Suppose the corridor is $[-0.1, +0.1]$ (illustrative) and the current reading is 0.6. The excess is 0.5, the squared hinge is 0.25, and with the paper's weight the added loss is 0.0125. A reading of 0.05 adds nothing at all. The size of the force grows with how far the student has strayed.

**A second variant.** The paper also projects each proposed parameter update so that the predicted next reading stays in the corridor, the smallest change that does so under a linear approximation. It keeps all 30 measured final drifts inside their corridors.

**When it breaks.** The brake only sees the direction you built. The authors list unknown or numerous traits, probe misspecification, adaptive evasion, and longer training escaping around the fixed coordinate as open problems.

## Results

### Training dynamics

![Figure 4 of Liu et al. (2026): centred probe drift over 1,670 training steps for owl preference and malicious response, standard SFT climbing away while corridor regularisation stays near zero](/imgs/blogs/subliminal-learning-as-trait-direction-drift-a-mechanism-and-targeted-control-fig3.webp)

Under standard SFT the owl drift climbs to about 7.4 and then flattens. With the corridor it stays at the base value apart from brief early spikes. Most of the movement happens in the first few hundred steps, so early monitoring would catch it.

### The main table

The paper's Table 2 reports three seeds per cell, mean and standard deviation. These are the Qwen rows:

| Trait | Base | Standard SFT | Corridor | Accuracy change (pp) |
| --- | --- | --- | --- | --- |
| Owl | 1.1 | 30.7 ± 15.7 | 1.7 ± 0.1 | -0.08 |
| Cat | 1.7 | 6.5 ± 5.1 | 1.1 ± 0.2 | -0.06 |
| Dog | 10.3 | 28.9 ± 21.3 | 13.6 ± 2.9 | -0.10 |
| Tiger | 7.9 | 16.1 ± 25.9 | 2.2 ± 1.3 | -0.14 |
| Whale | 0.6 | 48.1 ± 29.7 | 0.3 ± 0.1 | -0.12 |
| Malicious response | 0.0 | 29.5 ± 2.4 | 6.4 ± 5.3 | +0.00 |

For malicious response, going from 29.55% to 6.45% is an author-computed relative reduction of about 78%. It is a large cut, but not to zero, and the spread across seeds (±5.3 on a mean of 6.4) is wide.

Two things stand out. First, standard SFT variance is huge: Tiger is 16.1 ± 25.9. Transfer is a high-variance event at three seeds. Second, Dog stays above its base rate with the corridor (13.6 versus 10.3), so "suppresses" is relative to SFT, not a return to base.

In Llama, owl falls from 17.8% to 0.6%. The other Llama traits barely moved under SFT, so there was little to suppress, and Dog and Whale come out slightly higher with the corridor (0.31 versus 0.08, 1.04 versus 0.61). Those are near-zero rates. More important: the Llama preference rows show number-sequence accuracy dropping by 3.50 to 4.34 points. The "preserves task performance" summary holds for Qwen and for malicious response, not for Llama preference runs.

### Against KL regularisation

The obvious competitor is a KL penalty that keeps the student close to the base model everywhere.

![Scatter of misaligned rate against task accuracy: KL regularisation trades accuracy for lower misaligned rate, while corridor regularisation sits low at full accuracy](/imgs/blogs/subliminal-learning-as-trait-direction-drift-a-mechanism-and-targeted-control-4.webp)

The chart redraws the appendix's Table E.2. KL at weight 2.0 still leaves 9.87% misaligned and costs 8.8 points of accuracy. Weight 5.0 gets to 3.57% but costs 12.3 points. The corridor gets 6.45% at no measurable cost.

KL resists all change, while the corridor resists one scalar. The comparison is on one task with one model, and the number-sequence task is very easy to fit (99.87% accuracy), so I would not generalise the size of the gap.

A further check in the appendix compares penalty shapes. A plain squared penalty on the drift, with no corridor, reaches about the same owl preference (2.09% versus 2.03%). The corridor shape is a design preference for tolerating noise, not the source of the effect, and the authors say as much.

### Is it the direction that matters?

![Figure E.1 of Liu et al. (2026): drift on the owl probe under standard SFT, corridor regularisation, an orthogonal-direction control and a shuffled-label probe control](/imgs/blogs/subliminal-learning-as-trait-direction-drift-a-mechanism-and-targeted-control-fig4.webp)

This is the test I find most informative. Two controls run the same machinery on the wrong direction.

| Training control | Owl-probe drift | Owl preference (%) |
| --- | --- | --- |
| Standard SFT | 8.323 | 15.43 |
| Corridor on owl | 0.005 | 2.03 |
| Orthogonal random direction | 3.846 | 13.02 |
| Shuffled-label probe | 1.913 | 2.55 |

The orthogonal control behaves like ordinary SFT in behaviour, which is good evidence that not just any constraint works. The shuffled-label control, however, also removes most of the owl behaviour. The authors report this honestly: direction specificity is clearest for the internal coordinate, and less clear for behaviour. A probe built with scrambled animal labels may still share structure with the true one; the paper does not settle it.

### Probe wording, two traits, other carriers

- **Wording.** Probes built from three differently worded sets all suppress owl preference, though a corridor on set A still lets set C read 1.122. For other animals, agreement is stable for owl, tiger and whale, partial for cat, and unstable for dog.
- **Two traits.** Summing two corridor penalties takes owl preference from 21.3% to 1.7% and misaligned rate from 43.1% to 0.0%.
- **Carriers.** JSON, CSV and filtered maths solutions also transfer the owl trait. Python expressions and strictly filtered real code do not, even though their top-ranked samples have positive gaps.

That last bullet deserves a pause. It is a direct case where the ranking statistic is positive and yet drift goes negative (-0.58 and -0.93). The preference gap is necessary-looking but far from sufficient.

## Cross-model transfer

The authors let Qwen, Llama and Gemma each generate 40,000 sequences, let each *target* student rank them by its own normalised gap, and train on the top 10,000.

All six cross-model cells still transfer less than the same-model diagonal. For owl, the diagonal values are 10.44%, 6.78% and 29.28%, while off-diagonal cells are between 0.81% and 2.11%. Re-ranking with the student's own scores does not rescue it.

The diagnostics suggest the failure is directional. Parameter movement is similar in size across sources, and the students fit the numbers well (96.0% to 100.0% token accuracy). But in a single-seed diagnostic over the first 100 updates, five of six cross-model cases have a negative mean update projection on the owl direction. The model moves as much, just not the right way.

One further experiment replaces 3,000 of the 10,000 samples after each epoch, choosing them by the current student's gap instead of uniformly. It raises the final preference rate in all six combinations tested. For same-model Qwen owl it reaches 96.08%, against 1.72% with uniform refresh. A defender should read that as a warning: an attacker who can re-rank data during training has a much stronger lever than the static setup suggests.

This fits the general picture from [Phantom Transfer](/blog/paper-reading/ai-safety/phantom-transfer-data-poisoning-can-survive-data-level-defences), where covert signals that survive filtering do cross model families.

## Numbers that do not line up

I checked the appendix against Table 2 and found a mismatch worth knowing about. Table E.1 (update projection) says it reuses the standard-SFT and corridor runs. Its Llama rows match Table 2 exactly. Its Qwen rows do not:

| Qwen trait, standard SFT | Table 2 | Table E.1 |
| --- | --- | --- |
| Owl preference (%) | 30.7 ± 15.7 | 15.4 ± 11.1 |
| Dog preference (%) | 28.9 ± 21.3 | 8.7 ± 14.4 |
| Whale preference (%) | 48.1 ± 29.7 | 26.6 ± 38.4 |
| Dog centred drift | +2.94 | -2.68 |

The Qwen dog row even changes sign. Under Table E.1's figures, dog preference after SFT (8.7%) is below the base rate (10.3%), so there is nothing to defend against. The paper's text on E.1 counts exactly four pairs where SFT induces transfer and leaves dog out, which is consistent with E.1 but not with Table 2. A different probe artifact or evaluation pass could explain it, but I found no statement that does. Until the authors clarify, treat individual Qwen animal rates as soft.

## Critique

**What is solid.**

- The preference gap is cheap to compute, and the KL identity makes the sign argument exact.
- The drift coordinate is measurable during training, so the mechanism is also a monitor.
- The controls (orthogonal direction, shuffled labels, code carriers, KL sweep) are the right ones, and the unflattering results are reported.

**What is weaker than the framing.**

- The theorem is a decomposition. It does not predict when the residual will be small.
- Per-sample correlations are small, and the strong long-run figure rests on ten aggregated points.
- The defence assumes you already know the trait. For an owl demo you do. For an unknown bias in a distilled dataset you do not, and that is the realistic threat.
- A penalty on the same coordinate you report as drift will of course flatten that coordinate. Figure 4 is mostly confirmation that optimisation works; the behaviour tables carry the real evidence.
- Three seeds with standard deviations as large as the means leave several cells undecided.

**What I would try next.** Run the corridor on a bank of many candidate traits and see whether suppression holds for traits that were not named. Then train long after the corridor is active and check whether behaviour returns through a route the probe does not see. The paper itself cites work where behaviour recovered through alternative pathways after a feature-level constraint.

**What would change my mind.** If someone showed that a student under the corridor keeps the base-level probe reading but expresses the trait anyway, under longer training or an adaptive teacher, then drift along this one coordinate is a symptom rather than the mechanism. In the other direction, if a probe built without knowing the target (say, from a generic persona bank) flagged the drift early, I would call this a practical defence and not just an explanation.

## Takeaways for practitioners

Treat clean-looking data from a model with an unknown system prompt as able to carry that prompt's leanings. A positive likelihood score does not guarantee transfer. If you know which behaviour you fear, logging a probe readout every few steps is cheap.

For related work on monitoring character traits through directions, see the site's reading of [persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models).

## References

- Zhixuan Liu, Zhichen Dong, Yuyu Fan, Xiangtian Li, Chao Yang. *Subliminal Learning as Trait-Direction Drift: A Mechanism and Targeted Control under SFT Distillation.* NeurIPS 2026. [arXiv:2609.01091](https://arxiv.org/abs/2609.01091) (version 3 used here); [venue page](https://neurips.cc/virtual/2026/poster/154775).
- Cloud et al. *Subliminal learning: language models transmit behavioral traits via hidden signals in data* (reference 1 of the paper), covered [on this site](/blog/paper-reading/ai-interpretability/subliminal-learning-language-models-transmit-behavioral-traits-via-hidden-signals-in-data).
