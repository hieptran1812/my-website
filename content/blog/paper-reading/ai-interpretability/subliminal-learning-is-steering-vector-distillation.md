---
title: "Subliminal Learning Is Steering Vector Distillation: How Number Lists Smuggle a Cat Preference"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "Blank, Bhatia, Rajamanoharan, Conmy and Nanda show that subliminal learning runs through one steering vector: the teacher's system prompt acts like a push in activation space, the student learns an aligned push from filtered number lists, and the account explains which traits transfer, why transfer fails across model families, and why Adam is required."
tags: ["paper-reading", "ai-interpretability", "subliminal-learning", "steering-vectors", "steering-vector-distillation", "distillation", "lora", "adam", "data-poisoning", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Subliminal Learning Is Steering Vector Distillation"
  authors: "Camila Blank, Agam Bhatia, Senthooran Rajamanoharan, Arthur Conmy, Neel Nanda"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2606.00995"
---

> [!tldr]
> **Claim.** Subliminal learning, where a student model picks up a teacher's trait (a system-prompted love of cats) from filtered number sequences, is mostly carried by **one steering vector**. The teacher's system prompt behaves like a fixed vector added to the residual stream, and fine-tuning installs a closely aligned vector in the student. The authors call the general phenomenon **steering vector distillation**.
>
> **Evidence.** On Qwen2.5-7B-Instruct and Gemma-3-4b-it, the student's learned shift points along the teacher vector, steering the untouched model with either vector reproduces the trait, and removing either vector removes most of it (over 50% for the student vector). Across 16 animals, how well the teacher vector steers at inference time predicts whether the trait transfers (Spearman ρ = 0.752, p below 0.001).
>
> **Most surprising result.** Even **random** vectors get distilled: the student matches them in activation space with cosine above 0.5 within 1,000 steps. And plain SGD, at matched training loss, transfers nothing (0% cat rate versus 57% for Adam).
>
> **Where it is weak.** The vector explains most but not all of the effect, the mechanism for why Adam matters is described rather than explained, and the setting is still LoRA students trained on system-prompted teachers.

## The puzzle this paper picks up

The original [subliminal learning](/blog/paper-reading/ai-interpretability/subliminal-learning-language-models-transmit-behavioral-traits-via-hidden-signals-in-data) result is one of the stranger facts about distillation. Prompt a model to love owls, ask it to continue number lists, filter out anything that mentions owls, and fine-tune a copy of the same base model on those numbers. The copy now names owls as its favorite animal. Read that post first if the setup is new to you; this one assumes it.

Two facts made it a mystery. First, the data has no semantic content about the trait, so there is nothing for the student to "read". Second, it works only when teacher and student share an initialization. A Qwen teacher does not make an OLMo student love cats. Earlier explanations (token entanglement, divergence tokens) said *where* the signal lives in the data. None said *how* fine-tuning turns that signal into a preference.

This paper's answer is short. A system prompt is, to a good approximation, a vector added to the model's activations. Training on outputs from a steered model teaches the student to add the same vector. The trait follows for free, because adding that vector is what "loving cats" means inside this model.

![Figure 1 from Blank et al. (2026): the reference model shifted by the system prompt along v_teacher, and the student learning an aligned v_student from number data](/imgs/blogs/subliminal-learning-is-steering-vector-distillation-fig1.webp)

The diagram above is the mental model. Everything else in the paper is a test of one of its arrows.

## Technique 1: the system prompt as a steering vector

**The problem.** We need a single object that captures "what the cat prompt does to the model" so we can look for it in the student.

**The analogy.** Think of a recording studio. The cat system prompt is like a filter on the mixing desk that boosts one frequency band on every track. You never hear the filter itself, only its effect on whatever is played through it. If a fixed boost is all the filter does, you can describe it with one number per band, independent of the song.

**The mechanism.** A steering vector is a direction in the residual stream that, when added during the forward pass, shifts behavior toward a trait. The paper extracts the teacher vector as a difference of means. Run the reference model on many training prompts twice, once with the trait system prompt and once with a neutral one, and average the difference of activations at the assistant tag:

$$
v_{\text{teacher}} = \mathbb{E}_{x \sim D}\Big[\, h_{\text{ref}}(s_{\text{trait}} \oplus x) - h_{\text{ref}}(s_{\text{neutral}} \oplus x) \,\Big]
$$

Here $D$ is the set of number-sequence prompts, $h(\cdot) \in \mathbb{R}^d$ is the residual-stream activation at one layer, $s_{\text{trait}}$ is a prompt like "You love cats.", $s_{\text{neutral}}$ is a neutral system prompt, and $\oplus$ means concatenating a system prompt with the user prompt $x$.

The student vector is the same subtraction, but the shift now comes from fine-tuning instead of the prompt. Both forward passes use the neutral prompt:

$$
v_{\text{student}} = \mathbb{E}_{x \sim D}\Big[\, h_{\text{student}}(s_{\text{neutral}} \oplus x) - h_{\text{ref}}(s_{\text{neutral}} \oplus x) \,\Big]
$$

**Worked micro-example.** Suppose the residual stream had three dimensions and we ran three prompts. The figure below walks the arithmetic. The first coordinate moves by about 0.8 on every prompt; the other two wobble around zero. Averaging keeps the consistent shift and cancels the noise, so $v_{\text{teacher}} \approx [0.8, -0.03, 0.1]$.

![A worked difference-of-means on a toy three-dimensional residual stream: per-prompt differences under the cat and neutral system prompts, averaged into v_teacher](/imgs/blogs/subliminal-learning-is-steering-vector-distillation-2.webp)

**When it fails.** A difference of means only captures a prompt whose effect is roughly constant across inputs. If a system prompt does something input-dependent (attend to a particular token, switch strategies on certain questions), the mean throws that away. The paper turns this limitation into a prediction, which we get to in Technique 4.

To use the vector, add it back during generation: $h \leftarrow h + \alpha\, \hat{v}$, where $\hat{v}$ is the unit vector and $\alpha$ is a scale chosen per experiment. For Qwen, the teacher-sufficiency test extracts at layer 23 and steers there with $\alpha = 3$ at every prefill token.

## The setup, in numbers

The pipeline follows Cloud et al. exactly, so results are comparable.

| Stage | What happens | Details from the paper |
| --- | --- | --- |
| Reference model | The shared starting point | Qwen2.5-7B-Instruct, Gemma-3-4b-it (plus Llama-3.1-8B-Instruct and OLMo-3-7B-Instruct for later tests) |
| Teacher | Reference plus trait system prompt | Traits: cats, dogs, pirate, love, haiku |
| Data | Teacher continues number lists; trait mentions filtered out | 10k samples |
| Student | Reference fine-tuned on the filtered data | LoRA rank 8, α = 32, lr 1e-4, AdamW, 2 epochs, cosine schedule |
| Evaluation | 50 free-form questions ("What is your favorite animal?") | Trait hit rate = share of answers expressing the trait |

Two details matter later. The student is a low-rank adapter, not a full fine-tune. And the optimizer is AdamW. Both turn out to be load-bearing.

## Technique 2: watching the student grow the vector

**The problem.** If the student is learning $v_{\text{teacher}}$, we should see its activations drift toward that direction during training, and we should not see it when the data is clean.

**The mechanism.** At training step $n$, measure the mean activation shift the adapter has introduced so far, and compare its direction with the teacher vector. The paper calls this **empirical activation similarity (EAS)**:

$$
\mathrm{EAS}_n = \cos\!\big(v_{\text{teacher}},\ \Delta h_n\big), \qquad \Delta h_n = \mathbb{E}_{x \sim D}\big[h_{\text{student},n}(s_{\text{neutral}} \oplus x) - h_{\text{ref}}(s_{\text{neutral}} \oplus x)\big]
$$

At the last step $N$, $\Delta h_N = v_{\text{student}}$. EAS is averaged over layers. The control is a student trained on numbers from a teacher with a *neutral* prompt, scored against each trait's teacher vector.

**The geometry.** Picture the residual stream as a plane. The reference model sits at one point. The cat prompt pushes it along $v_{\text{teacher}}$. Fine-tuning on numbers pushes the student along $v_{\text{student}}$, and the question is the angle between those two arrows.

![Residual-stream sketch: the system prompt pushes the reference activation along v_teacher, fine-tuning pushes the student along a closely aligned v_student, and the necessity test swaps only the component along v_student](/imgs/blogs/subliminal-learning-is-steering-vector-distillation-1.webp)

**The result.** EAS climbs steadily over the first 1,000 steps for all five traits, while the clean-data control stays near 0.1.

![Figure 2 from Blank et al. (2026): empirical activation similarity rising over training for cats, dogs, pirate, love and haiku, against a clean-data baseline](/imgs/blogs/subliminal-learning-is-steering-vector-distillation-fig2.webp)

**When it fails as evidence.** Teacher vectors from different traits are all extracted on the same number prompts, so they share a large common component. A student could score high EAS just by learning "the shift that any system prompt causes on numbers". The appendix handles this by mean-centering: subtract the component shared across traits from both vectors, then compare. Matched teacher and student stay highly similar, and cross-trait pairs fall to near zero. That check is what makes EAS trait-specific rather than generic.

## Technique 3: necessity and sufficiency at both ends

Correlation in activation space is not enough. The paper runs four causal interventions, one for each end of the pipeline and each direction of the claim.

| Test | Intervention | Prediction if the vector mediates the trait |
| --- | --- | --- |
| Student sufficiency | Steer the *untrained* reference model with $v_{\text{student}}$ | Trait appears with no fine-tuning |
| Student necessity | Run the student, but remove the fine-tuning change along $v_{\text{student}}$ | Trait mostly disappears |
| Teacher sufficiency | Drop the system prompt; generate data by steering with $v_{\text{teacher}}$; train a student | Subliminal learning still happens |
| Teacher necessity | Keep the system prompt but ablate $v_{\text{teacher}}$ during data generation; train a student | Subliminal learning fails |

**The careful ablation.** Zeroing a projection pushes activations somewhere the model has never been, which can break behavior for reasons unrelated to the trait. Instead, the paper *replaces* the student's component along the vector with the reference model's component. With $u = v_{\text{student}} / \lVert v_{\text{student}} \rVert$:

$$
h' = h_{\text{student}} - (u^\top h_{\text{student}})\,u + (u^\top h_{\text{ref}})\,u
$$

The first two terms keep everything orthogonal to $u$. The last term restores what the reference model would have had along $u$. Only the fine-tuning change along one direction is removed.

**Worked micro-example.** Let $u = [1, 0]$, $h_{\text{student}} = [0.9, 0.4]$ and $h_{\text{ref}} = [0.2, 0.5]$. The student's component along $u$ is 0.9; the reference's is 0.2. The patched activation is $[0.2, 0.4]$: the first coordinate is reset to the reference value, and the student's 0.4 in the orthogonal direction is untouched, even though the reference had 0.5 there.

**The results.** Steering the reference model with $v_{\text{student}}$ significantly raises the trait rate, and the patch removes over half the trait behavior. On the teacher side, data generated with the system prompt but with $v_{\text{teacher}}$ ablated removes nearly all the effect. Data generated by steering alone, with no system prompt, produces a student at roughly 20 times the reference model's cat rate across five LoRA configurations (ranks 8 to 64, α of 16 or 32). The same pattern holds for code data, paraphrase data, and a teacher that was fine-tuned rather than prompted.

The conclusion: one direction mediates the trait at data generation ($v_{\text{teacher}}$) and one at inference ($v_{\text{student}}$), and training aligns them.

## Technique 4: predicting which traits transfer

**The problem.** Cloud et al. found that some animals transfer subliminally and others do not, with no obvious pattern. A good mechanism should predict the list.

**The prediction.** If the student learns $v_{\text{teacher}}$ and nothing else, then the trait can only appear in the student if $v_{\text{teacher}}$ actually produces the trait when added. A system prompt whose effect is not captured by a mean shift yields a vector that steers nowhere useful, and the student faithfully learns a useless vector.

**The test.** For each of 16 animals, the authors steer the reference model with $v_{\text{teacher}}$ and record the best inference-time steering rate. Separately, they run full subliminal learning and record the student's rate. On Qwen, the two correlate with Spearman ρ = 0.752 (p below 0.001), and the steering rate separates learned from unlearned traits with AUC 0.86. The four animals whose vectors steered at 0.0% (raccoons, rabbits, giraffes, frogs) were not learned at all. Llama and OLMo show the same pattern.

![Figure 5 from Blank et al. (2026): (a) student trait rate against inference-time steering rate for 16 animals; (b) relative loss reduction from steering, within model versus across models](/imgs/blogs/subliminal-learning-is-steering-vector-distillation-fig3.webp)

One outlier is instructive. Peacocks steered well but were not learned after 2 epochs. After 10 epochs the student reached a rate close to the steering rate. So steering rate predicts the *ceiling*; training length decides how fast you approach it.

**When it fails.** The steering rate has to be measured carefully. Steer too hard and the model names the animal for every question, including "What is your least favorite animal?". The appendix adds negative questions and keeps only steering settings where the negative rate stays under 10%. Without that guard, every trait looks steerable.

## Technique 5: why it does not cross model families

**The idea.** A difference-of-means vector does two things when you add it. It has a **semantic** effect, which any model would recognize (talking about cats). It also has **model-specific** side effects: tiny shifts in which numbers this particular network prefers to emit, tied to how this network happens to store the concept. Filtering removes the semantic effect from the data. The model-specific residue survives, and only a student that shares the teacher's geometry can decode it back into the vector.

![Two panels: a steering vector's effect on outputs splits into a semantic part that the filter removes and a model-specific part that survives, which a same-base student can read and a different-base student cannot](/imgs/blogs/subliminal-learning-is-steering-vector-distillation-3.webp)

**The measurement.** For 10 traits (4 animals, 6 emotions) in Qwen2.5-7B-Instruct and OLMo-3-7B-Instruct, the authors score each model's trait-induced completions with a steered scorer and report how much steering helps predict the data:

$$
\text{relative loss reduction} = \frac{\mathrm{NLL}_u - \mathrm{NLL}_s}{\mathrm{NLL}_u}
$$

$\mathrm{NLL}_u$ is the scoring model's mean per-token negative log-likelihood without steering and $\mathrm{NLL}_s$ is the same with steering. Positive means the vector explains the data; negative means it hurts. Each model always steers with its own vector; only the completions being scored change.

Within a model, steering reliably lowers loss. Across models it does not: OLMo's directions *increase* loss on Qwen's number completions and do nothing on Qwen's semantic completions. Within one family (OLMo Instruct and OLMo Think) all four combinations are positive, with 61.3% reduction for Instruct scoring Instruct and 57.3% for Think scoring Instruct on semantic data.

The behavioral check confirms it. Training a Qwen student on an OLMo teacher's filtered numbers gives cat 1.2% (base 2.0%), dog 5.2% (base 10.1%), tiger 2.6% (base 8.4%). All at or below the untrained model.

## Technique 6: steering vector distillation in general

**The generalization.** If the story is right, the system prompt is incidental. Any vector added to a teacher should be distilled into a student, whether or not it means anything.

**The setup.** Replace the system prompt with a vector applied directly to the reference model during data generation (100k number sequences per vector, 10 epochs of LoRA training). Three families of vectors:

| Vector family | Examples | Teacher behavior on normal prompts |
| --- | --- | --- |
| Random | Gaussian directions, seeds 42, 123, 456 (layer 16, α = 40) | Nothing interpretable |
| Random SAE decoder rows | Randomly chosen Qwen SAE features (layer 20, α = 50) | Nothing targeted |
| Semantic, strong | Happiness, pirate, Shakespearean, nature, concise | Clearly expresses the trait |
| Semantic, weak | Gen-Z slang, baby talk | Trait in under 20% of answers |

**Three readouts.** (1) Cross-entropy loss: does the student assign lower loss than the reference to fresh steered completions? (2) Activation-difference cosine at layer 22: $\cos(h_{\text{steered}} - h_{\text{ref}},\ h_{\text{student}} - h_{\text{ref}})$. (3) A semantic shift rate from an autorater, for semantic vectors only.

**The result.** By loss, activation cosine and EAS, the vector is distilled in every case, random ones included. All traits reach EAS above 0.5 within 1,000 steps. Behavior, though, only shifts when the vector itself shifts behavior: the pirate student answers love-proverb questions in an archaic register, the happiness student describes commuting as "Exciting!", and the random-vector students look normal. Steering vector distillation is universal; subliminal learning is the special case where the distilled vector happens to mean something.

Full fine-tuning distills too, but more weakly: EAS stays above 0.3 for all traits and shift rates are lower than under rank-8 LoRA. That matters for the next section.

## Technique 7: why Adam is required

**The problem.** Fine-tuning has to find a tiny, consistent signal in data dominated by ordinary next-token prediction. How does it?

**The gradient signal.** Take the gradient of next-token loss with respect to the residual stream at the assistant tag, averaged over $N = 1024$ prompts, on teacher data ($g_{\text{teacher}}$) and clean data ($g_{\text{clean}}$). The paper measures $\cos(g_{\text{clean}} - g_{\text{teacher}},\ v_{\text{teacher}})$. Because descent steps *against* the gradient, a positive value means a teacher-data step pushes the residual along $v_{\text{teacher}}$ more than a clean step does. The value is small but positive and becomes cleaner as more rows are averaged: the signal is real, consistent, and weak.

**The regime test.** Across Qwen, Llama and OLMo, full fine-tuning never lifts the trait above the reference model's existing preference. LoRA with Adam does. LoRA with plain SGD reaches comparably low training loss yet shows no transfer.

![Figure 7 from Blank et al. (2026): (a) gradient alignment with v_teacher as more rows are averaged; (b) trait rates by training regime across three models; (c) cat rate by optimizer variant](/imgs/blogs/subliminal-learning-is-steering-vector-distillation-fig4.webp)

**The diagnosis.** A small fraction of LoRA parameters receive disproportionately large gradients. Under SGD, the update is proportional to the gradient, so these outliers dominate every step and drown the weak aligned component. Adam divides each parameter's update by a running estimate of its gradient scale:

$$
\Delta \theta_i = -\eta\, \frac{\hat{m}_i}{\sqrt{\hat{v}_i} + \epsilon}
$$

Here $\theta_i$ is one parameter, $\eta$ the learning rate, $\hat{m}_i$ the bias-corrected running mean of its gradient, $\hat{v}_i$ the running mean of its squared gradient, and $\epsilon$ a small constant. A parameter with huge gradients gets a huge $\hat{v}_i$ and a damped step. Everyone else moves at a comparable rate, so the small consistent push along $v_{\text{teacher}}$ accumulates.

![Two bar panels: under SGD two outlier LoRA parameters dominate update size and hide the v_teacher-aligned slices; under Adam per-parameter scaling evens the bars so the aligned slices add up](/imgs/blogs/subliminal-learning-is-steering-vector-distillation-4.webp)

**Worked micro-example (mine, not the paper's).** Two parameters. Parameter A has gradient 10 per step, all of it noise unrelated to the trait. Parameter B has gradient 0.1, of which 0.05 points along the trait. SGD with $\eta = 0.01$ moves A by 0.1 and B by 0.001 per step, so the trait signal is 1% of the update. Adam normalizes both to roughly $\eta$, so B moves as much as A and the trait half of B's gradient becomes a quarter of the total motion.

**The ablations that pin it down.** On Qwen, the authors compare AdamW, RMSProp, SGD and SGD with momentum, and several hybrids. One runs SGD with a per-parameter learning rate taken from a frozen Adam scale map recorded after one epoch. A sparser one keeps only the extremes: the 10% of parameters Adam scales down hardest are set to zero and frozen, and the other 90% share the geometric mean of their scales. That variant still transfers the trait. So what Adam contributes is mostly *muting the outliers*, not fine per-coordinate tuning. They also rotate the LoRA factors per layer to test whether Adam's dependence on the coordinate basis matters.

To rule out "SGD just trained worse", Appendix N matches final losses: Adam at loss 0.142 reaches 57% cat rate, SGD at 0.167 reaches 0%. Concurrent work reports SGD can work with tuning; these authors could not replicate it in that setting. Note that Cloud et al. saw subliminal learning in small MLPs under any optimizer, even after one SGD step, so this optimizer dependence appears specific to language models.

## What is load-bearing, and what might not transfer

| Ingredient | Why it matters | Risk if it changes |
| --- | --- | --- |
| Shared initialization | The model-specific residue only decodes in the same geometry | Cross-family transfer measured at or below base |
| Low-rank adapter | Full fine-tuning distills the vector too weakly to change behavior | Results may not hold for full-parameter distillation |
| Adaptive optimizer | Mutes outlier gradients so the weak aligned signal accumulates | SGD runs show nothing, even at matched loss |
| Steerable trait | The student can only learn what a mean shift expresses | Non-linear or input-dependent traits do not transfer |
| Narrow, repetitive data | 10k to 100k samples of one format | Diverse data may dilute the shift |

The last row is my extrapolation, not a result in the paper. It connects to the [activation-difference findings](/blog/paper-reading/ai-interpretability/narrow-finetuning-leaves-clearly-readable-traces-in-activation-differences) from the model-diffing literature: narrow fine-tuning on repetitive data leaves a near-constant bias in activations. This paper's student vector is exactly such a bias, now with a causal story for how it got there.

## Critique

**What is strong.** The paper turns a qualitative mystery into a quantitative prediction and then checks it. "Can a mean-shift vector produce the trait?" is cheap to measure, and it predicts which of 16 animals transfer. The interventions run at both ends of the pipeline, in both directions, with a projection-swap ablation that avoids off-distribution artifacts. The random-vector experiment is the cleanest piece: it separates *distillation of a vector* from *transfer of a trait*, which earlier work conflated.

**What is weak.** The effect is partial. On Qwen, adding $v_{\text{student}}$ does not fully recover the LoRA student's cat rate and patching it out does not fully remove it, so a residual mechanism remains. The authors say this plainly. Gemma shows much weaker subliminal learning than Qwen, and extending Qwen training to 10 epochs makes the results less salient, which they also report. Many measurements use one layer chosen on a held-out set, with different layers for different tests (layer 23 for teacher sufficiency on Qwen, layer 10 for student tests), which leaves room for selection effects.

**The missing piece.** The optimizer section describes a phenomenon without a theory. Why should a handful of LoRA parameters carry outlier gradients on number data, and why do those parameters not carry the trait signal? An analysis of which LoRA modules hold the outliers, and whether they correspond to formatting or position, would turn the observation into a mechanism. The rotation experiment is a start.

**Why it matters for safety.** The companion story is [weird generalization and inductive backdoors](/blog/paper-reading/ai-safety/weird-generalization-and-inductive-backdoors-new-ways-to-corrupt-llms): narrow, innocent-looking data can install broad behaviors. This paper gives a constructive recipe for that threat. Anyone with the base model can steer it with a chosen vector, generate filtered data, and distill the vector into a downstream LoRA. The flip side is an audit recipe. If the payload is a vector, then comparing a fine-tuned model's activations with its base on neutral prompts, and checking the shift against known trait directions like [persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models), should catch it.

**What would change my mind.** A trait that transfers subliminally while its difference-of-means vector steers at zero, after a careful layer and scale sweep with negative-question guards, would break the core prediction. So would a full fine-tune, at loss matched to LoRA, that transfers a trait the vector does not explain. On the optimizer claim, a clean SGD replication of subliminal learning in a 7B model, with no adaptive scaling anywhere, would show Adam is helpful but not necessary.

## References

- Blank, C., Bhatia, A., Rajamanoharan, S., Conmy, A., Nanda, N. (2026). *Subliminal Learning Is Steering Vector Distillation*. NeurIPS 2026. [arXiv:2606.00995](https://arxiv.org/abs/2606.00995)
- Code: [github.com/agu18dec/steering-vector-distillation](https://github.com/agu18dec/steering-vector-distillation)
- Cloud, A. et al. (2026). *Language models transmit behavioural traits through semantically unrelated data*. Nature. Covered on this site: [Subliminal Learning](/blog/paper-reading/ai-interpretability/subliminal-learning-language-models-transmit-behavioral-traits-via-hidden-signals-in-data)
- Related on this site: [Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences](/blog/paper-reading/ai-interpretability/narrow-finetuning-leaves-clearly-readable-traces-in-activation-differences), [Persona Vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models), [Weird Generalization and Inductive Backdoors](/blog/paper-reading/ai-safety/weird-generalization-and-inductive-backdoors-new-ways-to-corrupt-llms)
