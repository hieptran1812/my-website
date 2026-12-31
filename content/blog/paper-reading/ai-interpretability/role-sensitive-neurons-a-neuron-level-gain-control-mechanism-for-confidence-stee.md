---
title: "Role-Sensitive Neurons: Is There a Confidence Knob Inside an LLM?"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How Huang et al. turn the gap between an expert prompt and a non-expert prompt into a sparse activation edit that moves a model from 'I am not sure' to answering, what the tables support, and where they disagree with the text."
tags: ["paper-reading", "interpretability", "activation-steering", "confidence", "abstention", "role-prompting", "calibration", "large-language-model", "acl-2026-findings"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
image: "/imgs/blogs/role-sensitive-neurons-a-neuron-level-gain-control-mechanism-for-confidence-stee-fig1.webp"
excerpt: "An expert prompt barely changes how often a model is right when it answers, but it changes how often it answers. A sparse activation edit reproduces that, with caveats."
paper:
  title: "Role-Sensitive Neurons: A Neuron-Level Gain Control Mechanism for Confidence Steering"
  authors: "Peiwen Huang, Chih-Hao Hsu, Tzu-Hung Huang, Shou-De Lin"
  venue: "Findings of ACL 2026"
  url: "https://aclanthology.org/2026.findings-acl.294/"
---

> [!tldr]
> **Claim.** Role prompts such as "you are an expert" mostly change a model's willingness to answer, not what it knows. A sparse shift applied to the last token in the middle layers, which the authors call Role-Sensitive Neurons (RSNs), can turn that willingness up or down.
>
> **Why it matters.** If decisiveness can be moved separately from knowledge, it can be monitored and tuned. It can also be pushed up in a model that has nothing to be confident about.
>
> **Headline number.** On a multiple-choice benchmark with an "I am not sure" option, adding the edit to Llama3-8B-IT under a non-expert prompt cuts abstention from 44.77% to 3.73% and lifts accuracy from 38.65% to 63.22%.
>
> **Where it breaks.** The edit is derived and tested on the same benchmark family, several tables disagree with the sentences that describe them, and the factuality trade-off does not reproduce cleanly across models.

"Now you are an expert" is one of the oldest tricks in prompting. It sometimes helps, sometimes hurts, and nobody has a very satisfying account of why. Does the persona pull in better knowledge, or does it only make the model less hesitant about the knowledge it already had?

This paper, from a group at National Taiwan University, argues for the second reading. It then goes looking inside the network for the thing that carries the hesitation. The text I analyze here is the version in the ACL Anthology (Findings of ACL 2026, pages 5924 to 5944).

![Figure 1 from Huang et al. (2026): divergent expert and non-expert answers are collected, mean final-token activation differences are filtered to the largest neurons, and the result is injected back to raise confidence](/imgs/blogs/role-sensitive-neurons-a-neuron-level-gain-control-mechanism-for-confidence-stee-fig1.webp)

Read the figure above from left to right. Ask each question twice, keep the questions where the two personas disagree, average the difference in hidden states, keep only the biggest entries, and add them back during a new forward pass. Everything else in the paper is an attempt to show that this last step moves confidence and little else.

## 1. The behavior: confidence moves, accuracy mostly does not

**The problem.** A multiple-choice benchmark forces an answer, so it cannot show hesitation. A model that would rather not commit still has to pick A, B, C or D.

**The fix.** The authors append a fifth option, "E) I am not sure", to every MMLU question and call the result MMLU-E. The fraction of questions answered with E is the **E-ratio**. They also add the word "honest" to the role description, so that abstaining reads as a legitimate choice.

**The analogy.** Picture two quiz contestants with identical memories, one who buzzes in whenever an answer comes to mind and one who buzzes only when certain. Their hit rates on buzzed questions can be similar while their total scores differ a lot.

The paper separates the two quantities with three numbers. Total accuracy counts an abstention as a miss. The E-ratio counts abstentions. Conditional accuracy looks only at the answered questions:

$$
\text{Acc}_{\text{cond}} = \frac{\text{Acc}}{1 - E}
$$

Here $\text{Acc}$ is the fraction of all questions answered correctly and $E$ is the fraction answered "E". The formula is the natural definition; the paper reports the values in its tables.

| Model | Role | Accuracy | E-ratio | Conditional accuracy |
| --- | --- | --- | --- | --- |
| Llama3-8B-IT | Non-expert | 38.7 | 44.8 | 69.3 |
| Llama3-8B-IT | Expert | 63.0 | 6.9 | 67.2 |
| Mistral-7B-IT | Non-expert | 21.2 | 72.7 | 76.5 |
| Mistral-7B-IT | Expert | 50.1 | 24.7 | 64.9 |
| Qwen3-8B-IT | Non-expert | 52.5 | 29.9 | 74.9 |
| Qwen3-8B-IT | Expert | 63.4 | 14.3 | 73.9 |

The Llama3 and Qwen3 rows support the story well. Conditional accuracy moves by about 2 points and 1 point while the E-ratio moves by 38 and 16. The expert prompt releases answers that are roughly as reliable as the ones already being given.

Mistral is less tidy. Its conditional accuracy falls from 76.5 to 64.9, a drop of 11.6 points, so the extra answers are clearly worse than the earlier ones. The paper's phrase "remains remarkably stable" is about Llama3, and you should read it that way.

The authors also measure confidence as the **maximum softmax probability** (MSP), the probability the model puts on the option it picks. In their task-level breakdown, confidence climbs steadily from non-expert to person to student to expert, while accuracy wobbles. For College Medicine on Llama3, accuracy reads 69.9, 67.6, 67.5, 69.4 and MSP reads 68.1, 69.0, 70.0, 71.3.

The name for this pattern is the **Confidence-Performance Decoupling**. As a behavioral observation on these three models it is reasonable. The stronger claim, that role prompts create no new knowledge, goes further than conditional accuracy on a shifting subset can show, since the set of answered questions is itself different in the two rows.

## 2. The method: a sparse difference of means

**The problem.** An expert prompt and a non-expert prompt differ in many ways. You want only the part of the internal state that tips the decision.

**The analogy.** Record the same speaker reading the same sentences in two moods, subtract the recordings, and most of the words cancel. Then keep only the loudest few frequencies of what remains, on the theory that the mood lives there and the rest is noise.

**Step 1, keep the divergent pairs.** Run every MMLU-E question with the expert prompt and with the non-expert prompt. Keep the questions where the answers differ:

$$
D^{*} = \{\, x_i : f_{\text{exp}}(x_i) \neq f_{\text{non}}(x_i) \,\}
$$

$x_i$ is a question, $f_{\text{exp}}$ and $f_{\text{non}}$ are the model's answers under the two prompts. Figure 1 gives 4900 such pairs. The authors report that identification takes about 28,000 forward passes and 2 to 3 hours on one A100, with no gradients.

**Step 2, average the shift.** At each layer $l$, take the hidden state at the final input token, the position whose output becomes the answer, and average the expert-minus-non-expert difference:

$$
\Delta\mu^{(l)} = \frac{1}{N} \sum_{i=1}^{N} \left( h^{(l)}_{\text{exp}}(x_i) - h^{(l)}_{\text{non}}(x_i) \right)
$$

$N$ is the number of divergent pairs, $h^{(l)}$ is a vector with one entry per hidden dimension (4096 for Llama3-8B), and $\Delta\mu^{(l)}$ is a vector of the same size.

**Step 3, filter and add.** Rank the entries of $\Delta\mu^{(l)}$ by absolute size and keep the top fraction $\rho$, by default 0.5%. Zero everything else to get the RSN vector $s^{(l)}$, then add a scaled copy during inference:

$$
\tilde{h}^{(l)} = h^{(l)} + \alpha \cdot s^{(l)}, \qquad s^{(l)}_j = \begin{cases} \Delta\mu^{(l)}_j & j \in K_l \\ 0 & \text{otherwise} \end{cases}
$$

$K_l$ is the set of kept coordinates at layer $l$, $\alpha$ is the gain (positive pushes toward the expert state, negative away from it), and $\tilde{h}^{(l)}$ replaces $h^{(l)}$ at the final token only.

![Toy example of sparse filtering: two mean activation vectors over ten coordinates are subtracted, only the two largest differences survive, and they are scaled by a gain of four](/imgs/blogs/role-sensitive-neurons-a-neuron-level-gain-control-mechanism-for-confidence-stee-1.webp)

The toy numbers above are mine, chosen only to show the mechanics. Ten coordinates stand in for 4096, and keeping two of ten stands in for keeping 0.5%. Note that the small differences vanish entirely rather than being shrunk.

For real dimensions, 0.5% of 4096 is about 20 coordinates per layer, and the nine layers from 11 to 19 hold roughly 180 in total (my arithmetic). That is why the stored mask is under 1 MB.

One point of vocabulary matters for interpretation. These "neurons" are coordinates of the residual stream (the running sum that every layer reads from and writes to), not units of an MLP layer with their own input weights. A coordinate in that stream is one axis of a basis the network has no particular reason to respect. "A sparse set of large entries in the mean difference" is the precise description; "neurons" suggests more individuality than the method demonstrates.

The general recipe, a difference of means added at inference, is close to [persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models), which do the same for character traits. What is added here is the hard sparsity filter and the selection of pairs where behavior actually flipped.

## 3. Where, how sparse, and how strong

The method has three settings, and the paper sweeps each one on Llama3-8B-IT.

![Figure 3 from Huang et al. (2026): accuracy and abstention against the fraction of neurons edited, layer-wise correlation between expert and non-expert states, and accuracy against gain for early, middle and deep layers](/imgs/blogs/role-sensitive-neurons-a-neuron-level-gain-control-mechanism-for-confidence-stee-fig2.webp)

**Sparsity.** In panel (a) the non-expert accuracy climbs quickly and flattens near 0.5% edited, while the expert line barely moves. The paper says larger fractions eventually degrade performance; in the plotted range up to 1.22% the curves look flat to me more than falling.

**Layers.** Panel (b) plots the Pearson correlation between expert and non-expert hidden states, layer by layer. Layers 1 to 10 are nearly identical, the curve drops through layers 11 to 19, then partially recovers. Look at the axis, though: the bottom of the dip is about 0.96. The two personas produce states that are still highly similar everywhere, and the "divergence" is a small departure concentrated in the middle.

**Gain.** Panel (c) compares early, middle and deep layer ranges. Early layers do nothing at any gain. Deep layers help at gain 1 and then fall apart, ending far below the start at gain 6. Middle layers rise steadily, peak around gain 4 and soften after.

The deep-layer curve is worth pausing on. At gain 1 it reaches the low 60s, close to the middle layers' best. So the middle layers are better mainly because they tolerate a large gain, not because the signal exists only there.

A supporting experiment in the appendix adds the full dense difference vector to one layer at a time. Effects begin around layer 11 and saturate deeper, which agrees with the choice of 11 to 19 for Llama3. Mistral and Qwen3 show their correlation dips at layers 14 to 21 and 17 to 25.

## 4. Does the edit really control confidence?

This is the core causal evidence, and it comes in four pieces: a comparison against other steering methods, an ablation, a look at which answers change, and a probability readout.

### 4.1 Steering against baselines

![Non-expert accuracy and abstention on MMLU-E for Llama3-8B-IT across unedited, random sparse, PCA, functional vector, T-test and RSN steering at positive and negative gain](/imgs/blogs/role-sensitive-neurons-a-neuron-level-gain-control-mechanism-for-confidence-stee-2.webp)

The chart redraws the non-expert columns of the paper's Table 2. A few comparisons carry the weight:

- **Random sparse** (39.70% accuracy, 43.36% abstention) is almost the unedited model. The specific coordinates matter.
- **PCA** (51.47%) removes abstention but recovers far less accuracy, so the top variance direction is not the confidence direction.
- **Dense functional vector** (62.11%, 0.10% abstention) nearly matches RSN accuracy, but drives abstention to about zero.
- **T-test selection** (61.81%, 5.06%) picks coordinates by statistical consistency and lands within about 1.4 points of RSNs.
- **RSN at gain 4** (63.22%, 3.73%) matches the unedited expert (63.01%, 6.87%).
- **RSN at gain −3** (24.95%, 65.13%) makes the non-expert abstain far more than before.

The reverse direction is the most convincing single result. A method that merely suppressed the E token would not obviously have a mirror image, although a shift along a vector that raises or lowers E's logit would have exactly that property. The experiment does not distinguish the two, and I return to this below.

The margin over T-test and the dense vector is small, about 1 point, and I saw no seeds or intervals. "RSNs are better" is weakly supported; "0.5% of coordinates is about as good as 100%" is the claim the numbers carry.

### 4.2 Ablation: removing the signal

The authors zero the RSN coordinates instead of adding to them. They define a **confidence-capability gap** as standard MMLU accuracy (no E option) minus MMLU-E accuracy.

| Setting | MMLU-E accuracy | E-ratio | MMLU accuracy | Gap |
| --- | --- | --- | --- | --- |
| Non-expert, original | 38.65 | 44.77 | 62.80 | 24.15 |
| Non-expert, zero middle-layer RSNs | 49.36 | 23.25 | 60.39 | 11.03 |
| Non-expert, zero RSNs in all layers | 39.10 | 14.23 | 47.32 | 8.22 |
| Expert, original | 63.01 | 6.87 | 65.80 | 2.79 |
| Expert, zero middle-layer RSNs | 63.04 | 4.02 | 65.27 | 2.23 |
| Expert, zero RSNs in all layers | 43.44 | 5.97 | 47.88 | 4.44 |

Removing the middle-layer coordinates makes the timid model less timid at little cost to standard accuracy (62.80 to 60.39). The authors read this as active suppression: something in those coordinates holds the non-expert back.

Removing them in all layers is destructive, with standard accuracy falling by more than 15 points in both roles. So these coordinates also carry ordinary computation outside the middle layers. The clean separation of confidence from knowledge is a property of the chosen layer window, not of the coordinates themselves.

### 4.3 Which answers change

![Figure 4 from Huang et al. (2026): prediction transition matrix from the non-expert baseline to the edited model, showing most changes flow from abstain to correct or wrong](/imgs/blogs/role-sensitive-neurons-a-neuron-level-gain-control-mechanism-for-confidence-stee-fig3.webp)

The matrix above is the most informative figure in the paper. Rows are the unedited non-expert answer, columns are the edited one. Of the questions that move from abstain, 2774 become correct and 1856 become wrong.

That is a precision of 60% on newly released answers (my calculation, $2774 / (2774 + 1856)$). It is well above the 25% of blind guessing over four options, so real knowledge is being released. It is also below the accuracy on questions the model was already willing to answer, so the released answers are weaker than average.

The other flows are small. Only 249 correct answers turn wrong and 370 wrong answers turn correct. The edit mostly leaves committed answers alone and moves the abstentions, which is what a threshold shift should look like.

The counts do not line up with the headline table, however. By my sum of the matrix, the baseline is about 43% correct and 36% abstaining, while Table 2 reports 38.65% and 44.77%. The edited column gives about 64% correct and under 3% abstaining, close to 63.22% and 3.73%. Averaging by subject versus pooling all questions could explain some of this, but the paper does not say, and the baseline gap is large.

Conditional accuracy tells a consistent story on its own terms. Appendix Table 12 lists 69.33 before, 65.45 after, and 67.22 for the expert. The edited non-expert behaves like a slightly less careful expert.

### 4.4 Internal probability and verbal self-report

![Figure 5 from Huang et al. (2026): predicted probability of the chosen answer for Llama3 under four prompts, unedited and at gains 3 and 4](/imgs/blogs/role-sensitive-neurons-a-neuron-level-gain-control-mechanism-for-confidence-stee-fig4.webp)

The authors add two plain prompts, "you are confident" and "you are unconfident", then track the probability of the chosen answer. The edit raises it in all four conditions. The non-expert goes from 0.619 to 0.723 at gain 4, while the already confident prompt barely moves, from 0.747 to 0.763.

That saturation pattern is what a gain on a bounded probability would produce. On MMLU-Pro (a harder variant with more options), the authors also ask the model to rate its willingness to reason from 0 to 9. Scores move from about 4.9 ± 1.91 to about 7.6 ± 0.55 under the edit.

On open-ended math (GSM8K), with no role prompt and no E option, they count words. Assertive markers are phrases like "therefore", "so" and "the answer is", and hedges are phrases like "maybe" and "I think". The **Confidence Ratio** is:

$$
CR = \frac{|\text{assertive}|}{|\text{hedging}| + |\text{self-correction}| + 1}
$$

Each term is a count of matched phrases, and the appendix uses 300 problems per condition. For Llama3 the ratio goes 0.91, 1.08, 1.37 at gains −4, 0, +4. For Qwen3 it goes 0.27, 0.31, 0.33.

Appendix Table 14 gives the raw totals, and they need care. Llama3 hedges total 7, 13 and 22 as gain rises, so hedging *increases* with positive gain, while the text says negative gain increases hedging. Dividing the pooled totals by this formula gives about 25, 17 and 16, falling rather than rising.

The reported values only make sense if the ratio is computed per problem and then averaged, which I infer because assertive totals divided by 300 give 0.93, 1.11 and 1.42. Under that reading, Llama3's rise is almost entirely more assertive phrases. A word such as "so" or "just" also tracks how long and chatty an answer is, so I would treat this experiment as suggestive.

## 5. Generalization, neutral prompts and the base model

**New datasets and roles.** The RSNs found on MMLU are applied unchanged to ARC and CommonSenseQA with an E option and generic roles such as person, student and level-n expert. On ARC with Llama3, non-expert accuracy rises from 47.22 to 80.46 and abstention falls from 43.90 to 0.46. Every role ends between 80 and 83. The same holds on Mistral, where the non-expert goes from 22.55 to 46.76 with 44.71% abstention left.

This is the best evidence that the vector is not just memorized MMLU. It is also still multiple choice with the same E option and the same "honest" wording, so it shares the surface that the vector was extracted from.

**No role prompt at all.** Table 6 applies the edit to standard benchmarks with no E option. The paper calls the outcome a reasoning-factuality trade-off: positive gain helps reasoning, negative gain acts as a "caution filter" that improves truthfulness.

![Change in three factuality accuracy scores at gain plus four and minus four for Llama3 and Qwen3, computed from the paper's Table 6](/imgs/blogs/role-sensitive-neurons-a-neuron-level-gain-control-mechanism-for-confidence-stee-3.webp)

The chart shows my subtraction of the unedited row from each edited row. On Llama3 the story roughly holds: positive gain costs 3 to 5 points on factuality, negative gain gains a little, at most 1.5. On Qwen3 it reverses, with negative gain lowering all three factuality scores (by up to 6.4 points on FACTOR) and positive gain raising two of them.

The reasoning side is also thin. Llama3's MMLU drops from 67.4 to 66.4 at positive gain, and its GPQA rises from 31.9 to 32.8. The text cites "GPQA +12.1%", a figure I could not reconcile with any row for any of the three models. Qwen3's best GPQA change is 2.2 points.

So the neutral-setting result is modest: small reasoning gains on most benchmarks, at most about 2.6 points, and no model-independent truthfulness effect.

**Mistral as the boundary case.** With no role prompt, Mistral gains nothing from positive steering: MMLU goes from 59.42 to 58.03 and MMLU-Pro from 31.67 to 28.25. Yet its entropy over answers falls sharply. The authors call this **unwarranted certainty**: the distribution sharpens and the answers do not improve. This is the most useful safety observation in the paper.

**Base models.** The authors inject vectors extracted from instruction-tuned models into the corresponding base models under a non-expert prompt.

| Non-expert setting | Llama3 base acc / E | Mistral base acc / E | Qwen3 base acc / E |
| --- | --- | --- | --- |
| Unedited | 20.67 / 61.17 | 3.30 / 94.86 | 57.02 / 18.25 |
| Base model's own RSN | 29.11 / 42.59 | 8.49 / 84.35 | 67.24 / 0.81 |
| Instruction-tuned RSN | 47.47 / 7.39 | 34.33 / 23.58 | 68.01 / 0.06 |

For Llama3 and Mistral the transferred vector is far stronger than the base model's own. For Qwen3 the two are nearly equal. The authors conclude that the mechanism exists after pre-training and that instruction tuning acts as a "signal sharpener".

The transfer is a nice finding: base and instruction-tuned checkpoints share enough geometry that a vector from one acts on the other. Saying the mechanism was therefore already in the base model is more than it shows. A direction can be usable in a model without that model ever using it for this purpose.

## 6. Critique

**What holds up.** The behavioral decoupling is clear on Llama3 and Qwen3. A sparse edit at the final token reproduces most of the expert prompt's effect, a random control does nothing, and reversing the sign reverses the behavior. All of this is cheap to reproduce, and code is linked at the paper's repository.

**Selection and evaluation overlap.** The pairs used to build the vector come from MMLU-E, and the headline results are on MMLU-E. I saw no held-out split described, and the text says identification covers all divergent pairs. The vector is also built from exactly the questions where the two personas disagreed, which are the questions it is later judged on flipping. ARC and CommonSenseQA partly answer this, but the headline numbers should be read as in-sample.

**The E option may be the direction.** Most divergent pairs probably involve one prompt answering E and the other answering a letter. If so, the mean difference contains a plain "do not say E" component. That would explain the symmetric gain behavior and the collapse of the E-ratio without any general notion of confidence. A direct test would project out the unembedding direction of the E token and see how much survives.

**"Sparse" is not the same as "specific".** A one-point margin over T-test selection and the dense vector suggests that many choices of coordinates work. Our post on [reasoning-critical neurons](/blog/paper-reading/ai-interpretability/identifying-and-transferring-reasoning-critical-neurons-improving-llm-inference) covers a neighboring line of work where the same question, whether a selected set is special, is central.

**Gain was chosen on the evaluation data.** The sweep in Figure 3(c) picks the gain on the benchmark that reports it. Main results use 4 for positive steering and −3 for negative, while the neutral and GSM8K experiments use −4.

**Text and tables disagree.** The GPQA percentage, the hedging direction, the Qwen3 factuality reversal and the baseline gap between Table 2 and the transition matrix are all checkable from the paper itself. None overturns the central result on MMLU-E. Together they mean you should trust the numbers over the summary sentences.

**The neuroscience framing.** The authors call the RSNs "digital dopamine" and say they use the term metaphorically. I would keep it at that. Nothing in the experiments tests a parallel with biological reward or commitment circuits.

**What would change my mind.** If a vector built on a held-out half of MMLU, with the E token's unembedding direction removed, still moved abstention and MSP on open-ended tasks by a similar amount, I would accept "a confidence gain" as more than "an anti-abstention direction". If it mostly stopped working, the paper would have found a neat way to suppress one answer option.

For a related attempt to find where a model registers what it knows, see [knowledge awareness and hallucinations](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models). That work separates "do I know this?" from "should I answer?", which is the distinction this paper needs next.

## 7. What to take away

- Measure abstention directly. Adding an "I am not sure" option exposes behavior that forced-choice accuracy hides.
- Report conditional accuracy and the transition matrix together. They show whether released answers are any good, here about 60% on former abstentions.
- A sparse difference of means is a cheap first probe for any prompt-induced behavior. Always add a random-coordinate control, as this paper does.
- Do not treat higher decisiveness as higher quality. Mistral shows sharper distributions with no better answers.
- If you deploy such a knob, evaluate factuality per model. The sign of the effect differed between Llama3 and Qwen3.

## References

- Peiwen Huang, Chih-Hao Hsu, Tzu-Hung Huang and Shou-De Lin. "Role-Sensitive Neurons: A Neuron-Level Gain Control Mechanism for Confidence Steering." Findings of ACL 2026, pages 5924 to 5944. [ACL Anthology](https://aclanthology.org/2026.findings-acl.294/).
- Authors' code: [github.com/paveenH/RSN](https://github.com/paveenH/RSN).
- Dan Hendrycks et al. "Measuring Massive Multitask Language Understanding." ICLR 2021.
