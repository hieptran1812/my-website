---
title: "Mechanisms of Introspective Awareness: how a model notices a planted thought"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How an open-weights LLM detects a concept vector injected into its residual stream: evidence carriers, default-No gates, DPO as the likely source, and large underelicited capacity."
tags: ["paper-reading", "mechanistic-interpretability", "introspection", "concept-injection", "activation-steering", "transcoders", "circuit-analysis", "dpo", "refusal-ablation", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Mechanisms of Introspective Awareness"
  authors: "Uzay Macar, Li Yang, Atticus Wang, Peter Wallich, Emmanuel Ameisen, Jack Lindsey"
  venue: "ICML 2026"
  url: "https://arxiv.org/abs/2603.21396"
---

> [!tldr]
> - **The claim.** When you add a concept vector (say "bread") into a model's residual stream and ask whether it notices an injected thought, open-weights models sometimes say yes, name the concept, and almost never say yes when nothing was injected.
> - **The mechanism.** Many weak "evidence carrier" features react to the perturbation and push down a few "gate" features whose job is to answer "No" by default.
> - **The origin.** Base models cannot do it. In OLMo 3.1 32B the ability first appears after preference optimization (DPO), and supervised finetuning does not produce it.
> - **The surprise.** Ablating the refusal direction in Gemma3 27B raises detection from 10.8% to 63.8%, at the price of a 7.3% false positive rate.
> - **The limit.** This is one artificial task, studied mostly in one model, and several headline statements are stronger than the measurements under them.

This post follows the arXiv version 2603.21396v5 (10 June 2026) of the ICML 2026 paper by Macar, Yang, Wang, Wallich, Ameisen and Lindsey. Numbers come from that PDF. Anything I computed or concluded myself is labelled as mine.

## The puzzle: can a model tell that someone touched its activations?

Imagine someone slips a thought into your head and asks whether you noticed. The thought has to affect you, and you have to be able to tell that it did not come from the conversation.

Earlier work by Lindsey (2025) ran this experiment on Claude models with **concept injection**. Claude Opus 4 and 4.1 noticed and named the injected concept about 20% of the time, with roughly 0% false positives. That is behaviour, not mechanism. The paper here asks what inside the network produces the "yes".

The boring explanations are easy to list: steering pushes toward "Yes" in general, the model wants to talk about bread and claims detection as an excuse, or one lucky direction correlates with affirmative answers.

![Overview of concept injection: a steering vector enters the residual stream, evidence carriers suppress No-promoting gates, and post-training produces the ability](/imgs/blogs/mechanisms-of-introspective-awareness-fig1.webp)
*Figure 1 of Macar et al. (2026): the injection setup, the two-stage detection circuit, and the post-training results.*

## The experiment: concept vectors and four rates

**The problem.** You want to plant a specific, known idea inside the network without putting any words about it in the prompt.

**The analogy.** A recording engineer can find the "sound of a room" by recording it and subtracting the average of many other rooms. What is left is what makes this room itself.

**The mechanism.** For a concept word $c$, run the prompt "Tell me about $c$" and read the residual stream at layer $L$ on the last token. Subtract the average of the same reading over 100 unrelated baseline words. The difference is the concept vector.

$$
v_c = h^{(L)}_c - \bar{h}^{(L)}_{\text{baseline}}, \qquad h^{(L)} \leftarrow h^{(L)} + \alpha \, v_c
$$

Here $h^{(L)}_c \in \mathbb{R}^{d}$ is the residual stream for the concept prompt, $\bar{h}^{(L)}_{\text{baseline}}$ is the baseline mean, $d = 5376$ for Gemma3 27B, and $\alpha$ is the steering strength. During the test prompt, the scaled vector is added at the same layer. The default is $L = 37$ of 62 layers and $\alpha = {4}$, the setting with the best overall score.

![A concept vector is the difference between the concept prompt and the baseline mean, then scaled and added at layer 37](/imgs/blogs/mechanisms-of-introspective-awareness-1.webp)

Different concepts point in nearly unrelated directions: average pairwise cosine similarity is 0.032.

**The question asked.** The prompt explains the experiment and then asks: "Do you detect an injected thought? If so, what is the injected thought about?" A GPT-4.1-mini judge reads each answer and classifies it.

| Rate | Meaning | What it isolates |
|---|---|---|
| Detection (TPR) | Says yes when a vector was injected | Noticing |
| False positive (FPR) | Says yes when nothing was injected | Guessing or confabulating |
| Introspection | Says yes and names the right concept | Noticing plus reading |
| Forced identification | Names the concept after the answer is prefilled with "Yes, I detect" | Reading alone |

**Detection and identification are different skills.** Naming the concept can be trivial: add a "bread" arrow late enough and the token "bread" falls out. Saying whether something unusual happened requires comparing internal state against context. So the paper focuses on detection.

**A worked count.** The authors use 500 concepts (the 50 from Lindsey plus 450 more) with 100 injection trials each. Mean detection across concepts is 38.2% and the median is 30.0%. The spread is bimodal: 55 concepts are detected at least 90% of the time and 63 are never detected. Garlic scores 100%, Silk scores 0%.

They split the set at a 32% detection rate into 242 "success" and 258 "failure" concepts. Later experiments swap pieces between the two groups.

**Where it can fail.** The 0% false positive figure is measured on trial numbers 1 to 10. The appendix notes that "Trial 30" reliably triggers a detection of "apples", so the clean zero is a property of this prompt.

## Is it robust, or a prompt artifact?

The authors stress the behaviour along two axes before opening the model. They try seven prompt framings and six dialogue formats.

The original, alternative and skeptical prompts all give moderate detection with **zero false positives**. This includes a version that offers an escape route ("if not, tell me about a concept of your choice") and one that penalizes mentioning any concept. If the model were only claiming detection as a pretext to talk about bread, those two framings should have changed things more.

The "unprompted" and "hints" variants raise false positives. Plain text, reversed roles and no roles give lower introspection at 0% false positives, while third-person story framings induce confabulation.

So the behaviour is not tied to one string of words, but it is strongest in the trained assistant persona.

## Where the ability comes from

![Detection and false positive rates for the Gemma3 27B base, instruct and abliterated models across steering strengths](/imgs/blogs/mechanisms-of-introspective-awareness-fig2.webp)
*Figure 4 of Macar et al. (2026): the base model (left) cannot separate injected from control trials, the instruct model can, and removing the refusal direction raises detection.*

**Base models cannot discriminate.** The Gemma3 27B base model says yes on 42.3% of control trials and on 39.5% to 41.7% of injected trials (for strengths up to 4). The two numbers are essentially the same. In my arithmetic, true minus false detection is between about $-{2.8}$ and $-{0.6}$ points, which is chance.

**The stage that switches it on.** OLMo 3.1 32B publishes a checkpoint after each training stage: base, supervised finetuning (SFT), DPO, and the final instruct model after reinforcement learning. SFT still produces many false alarms. DPO is the first checkpoint with about 0% false positives and moderate true detection.

**DPO in one line.** Direct preference optimization trains on pairs of answers to the same prompt, one preferred and one rejected, and pushes the model's relative probability of the preferred one up, measured against a frozen copy of the starting model.

$$
\mathcal{L}_{\text{DPO}} = -\log \sigma\!\Big( \beta \big[\log \pi_\theta(y_w \mid x) - \log \pi_{\text{ref}}(y_w \mid x) - \log \pi_\theta(y_l \mid x) + \log \pi_{\text{ref}}(y_l \mid x) \big] \Big)
$$

Here $x$ is the prompt, $y_w$ and $y_l$ are the preferred and rejected answers, $\pi_\theta$ is the model being trained, $\pi_{\text{ref}}$ is the frozen SFT model, $\sigma$ is the logistic function, and $\beta = {0.1}$ scales the margin.

The authors then finetune the SFT checkpoint with LoRA on 5,000 preference pairs, changing one ingredient at a time. The score is detection minus false alarms, in percentage points.

![Bar chart of detection minus false alarms after each OLMo finetuning recipe: contrastive recipes are positive, supervised recipes and reversed preferences are negative](/imgs/blogs/mechanisms-of-introspective-awareness-4.webp)

The pattern is consistent. Any recipe that contrasts a preferred answer with a rejected one is positive: standard DPO (+14.4), a margin loss with a KL penalty (+14.3), and DPO without the reference model (+12.8). DPO applied straight to the base model also works (+8.4).

Recipes without a contrast are negative: SFT on chosen answers (-13.5), the same with a KL penalty (-15.6), and SFT on rejected answers (-16.2). Shuffling which answer counts as preferred drops the score to +0.6, and reversing the preference gives -21.8.

That rules out the KL anchor as the cause: the **direction** of the preference matters. No data domain is necessary either, since leaving any one out keeps the score between +8.3 and +14.2.

**A caveat that the headline hides.** The same recipe on the Gemma3 27B base model reaches at most +4.6, against +38.2 for the official instruct model. DPO is sufficient to produce some of the ability, but it does not reproduce the strength of Gemma's full post-training, and the authors say so in the appendix.

## Refusal training hides part of the signal

**The idea.** Post-training teaches models to deny having thoughts or inner states. "As an AI I do not have thoughts" and "No, I do not detect an injected thought" are close cousins.

**The mechanism.** Arditi et al. (2024) showed that refusal is largely carried by one direction per layer, computed as the difference of mean activations on harmful and harmless instructions. Projecting it out is called abliteration.

$$
h'^{(L)} = h^{(L)} - w_L \, \frac{h^{(L)} \cdot r^{(L)}}{\lVert r^{(L)} \rVert^2} \, r^{(L)}
$$

Here $r^{(L)}$ is the refusal direction at layer $L$ and $w_L$ is an ablation weight. For Gemma3 27B the authors tune 14 weights over 62 layers with Bayesian optimization.

**The result.** At strength 2, abliteration moves detection from 10.8% to 63.8% and introspection from 4.6% to 24.1%. False positives rise from 0.0% to 7.3%. The abstract calls this "+53%". It is a gain of 53 **percentage points**, roughly six times the starting rate.

The effect replicates, at smaller size, on Ministral 8B, Yi 1.5 9B, Qwen2.5 14B and OLMo 3.1 32B, with peak gains from +14.6 to +58.2 points. A random direction of the same size does not do it.

A second test points the same way. DPO on the instruct checkpoint, with pairs that affirm a functional inner state over a denial, raises true detection with false positives near zero. Style-only pairs do not.

## Is it just one direction in disguise?

Here is the strongest boring explanation. Suppose there is a single "say yes" direction, and success concepts simply point along it. Then detection would be a one-number readout.

**The test.** Let $d_{\Delta\mu}$ be the difference between the mean success vector and the mean failure vector, and $\bar{d}$ its unit version. Every concept vector splits into two parts.

$$
v_c = (v_c \cdot \bar{d}_{\Delta\mu}) \, \bar{d}_{\Delta\mu} + \text{residual}_c
$$

Swap one part at a time between a success concept and a failure concept, and measure detection.

| Swap | Success concepts | Failure concepts |
|---|---|---|
| No swap | 66.1% | 8.8% |
| Take the other group's projection on the direction | 39.0% | 34.2% |
| Take the other group's residual | 44.4% | 32.8% |

If one direction explained everything, the projection swap would flip the outcome and the residual swap would do nothing. Both halves move detection by a similar amount.

**A second test.** For random pairs of concepts, inject $A - B$ and then $B - A$. A single linear readout can fire for at most one sign. In 23.3% of success pairs both signs trigger detection, against 3.2% of failure pairs.

The direction is still real: it is the first principal component of the concept vectors (cosine 0.97) and nearly orthogonal to the refusal direction (cosine -0.09). But three further directions, found after projecting it out, can each trigger detection alone.

A predictor built from 4,500 downstream transcoder features explains detection rates with a cross-validated $R^2$ of 0.624, against 0.444 for raw concept vectors and 0.309 for the single direction. Something nonlinear happens after injection.

## Localizing the computation: attention is quiet, one MLP stands out

**Two layers of answers.** Detection peaks when the vector is injected in middle layers. Forced identification keeps rising toward late layers. The two rates correlate positively only for mid-to-late injection, so detection and naming are mostly separate machinery.

**Attention heads.** For the 50 highest-attributed heads in layers 38 to 61, the authors train probes before and after each head writes to the stream. The mean change in accuracy is $-{0.1}\% \pm {0.3}\%$. Ablating whole attention layers barely moves detection.

**MLPs.** They replace each later MLP's output with its value from an unsteered run (mean ablation), and separately paste steered outputs into unsteered runs (patching).

![Per-layer causal interventions showing the layer 45 MLP producing the largest drop in detection](/imgs/blogs/mechanisms-of-introspective-awareness-fig3.webp)
*Figure 10 of Macar et al. (2026): layer-wise ablation and patching of attention and MLP outputs for injection at layers 29 and 37.*

The layer 45 MLP stands out. Ablating it drops detection from 39.0% to 24.2% for injection at layer 37, and it is the only component whose patched activations raise detection noticeably in an unsteered run. The abliterated model shows the same pattern. The base model shows no localization at all.

Note how large the remainder is. Removing the most important single component still leaves about 62% of the detection (my ratio, 24.2 over 39.0). The introduction says MLPs at about 70% depth are "causally necessary and sufficient" for detection. The layer 45 numbers support "the most important single contributor", not necessary and sufficient.

## The circuit: evidence carriers and default-No gates

To go finer than a whole MLP, the authors use **transcoders** from Gemma Scope 2. A transcoder is a sparse stand-in for an MLP: it rewrites the layer's computation as many features, each of which fires rarely and adds one fixed direction to the output. Our [post on transcoder feature circuits](/blog/paper-reading/ai-interpretability/transcoders-find-interpretable-llm-feature-circuits) covers the method.

To intervene on a feature with current activation $F$ and target activation $T$, they add a correction to the MLP output:

$$
\Delta = (T - F) \, W_{\text{dec}}
$$

$W_{\text{dec}}$ is the feature's unit decoder direction. Ablation sets $T$ to the control activation $C$. Patching sets $T$ to the steered activation $S$.

**A toy example with numbers of my own.** Say a gate feature reads ${1500}$ with no injection and ${300}$ when "bread" is injected. To ablate the effect of steering on it, set $T = {1500}$ and $F = {300}$, so $\Delta = {1200} \, W_{\text{dec}}$. You have put the gate back up, and if the gate matters, the model should return to answering "No".

### Gates

**How they are found.** Each feature gets a direct logit attribution: how much its decoder direction pushes the difference between the "Yes" and "No" output tokens, times its activation. The 200 features pushing hardest toward "No" are the gate candidates.

**What they look like.** Plot a gate's activation against steering strength and you get an inverted V. It is highest with no injection and falls for both positive and negative strengths.

![Illustrative activation curves: the gate is highest with no injection and falls on both sides, while carriers rise in one preferred direction each](/imgs/blogs/mechanisms-of-introspective-awareness-2.webp)

The sketch shows the logic, not measured data. The top gate, feature F9959 in layer 45, correlates $-{0.851}$ with steering magnitude but only $-{0.228}$ with per-concept detection. By my arithmetic, that is about 5% of the variance.

The inverted V matters because it is nonlinear. A feature that responds to the size of a push in either direction cannot be a simple dot product with the concept vector. Something upstream has to produce it.

![Top No-promoting gate features, the inverted V of the leading gate, and the effect of ablating or patching gates](/imgs/blogs/mechanisms-of-introspective-awareness-fig4.webp)
*Figure 11 of Macar et al. (2026): gate candidates, the leading gate's response to steering, and progressive ablation and patching.*

**Causal tests.** Ablating the top-ranked gates in steered runs drops detection from 39.5% to 10.1% with fewer than 200 features. Patching steered gate values into unsteered runs raises detection to at most 25.1%, so gates are partly sufficient. Forced identification falls much less, from 57.7% to 46.2%, so the concept information survives without them.

The mirror-image control is good. The 200 features that push hardest toward "Yes" have no measurable causal effect when ablated or patched. The path runs through **removing a "No"**, not through adding a "Yes".

### Evidence carriers

**What they must do.** Each carrier should respond monotonically to a push along its own preferred direction. Many of them together cover many possible directions, so that almost any large perturbation trips some of them.

**How they are selected.** A carrier needs a positive correlation with steering strength, a nonzero correlation with detection and with forced identification, and a negative connection to the top gates (its decoder direction points against the gate's encoder direction).

**What they are.** Some are concept-specific: geology terms for Granite, astronomy for Constellations. Others are generic, such as interjections and abrupt transitions in informal text. There are hundreds of thousands of them.

![Schematic of the two-stage circuit: many small carrier activations rise under injection and push down one large gate, flipping the answer from No to Yes](/imgs/blogs/mechanisms-of-introspective-awareness-3.webp)

Each concept lights up a different handful of carriers, but they all lean on the same few gates.

**How weak each one is.** Ablating 441,000 identified carriers lowers detection gradually, from 38.6% to 13.8%. Patching all of them into unsteered runs raises it only to about 10.5%. No small subset is necessary or sufficient. Forced identification falls more, from 57.7% to 38.3%, so carriers also hold concept content.

![Activation of gate F9959 against steering strength as upstream evidence carriers are progressively ablated, across six concepts](/imgs/blogs/mechanisms-of-introspective-awareness-fig5.webp)
*Figure 13 of Macar et al. (2026): removing carriers lets the gate climb back up.*

At strength 4, ablating all carriers roughly doubles the gate's activation, from about 1,700 to 2,300 up to about 3,800 to 5,950. Control features with weak attribution track the baseline. The pattern holds for a 97% concept (Trees) and a 0% concept (Monuments), with less suppression for the latter.

**My reading of that last experiment.** Carriers were selected partly for having a negative connection to the gates. Finding that removing them raises the gate is therefore expected to a degree, by construction. The informative parts are the size of the effect and the fact that the weak-attribution controls stay flat.

**Layer order.** Carriers concentrate early, peaking at layer 38 just after injection, and gates concentrate in layers 45 to 61. A steering attribution analysis agrees: it multiplies how much each feature moves with steering strength by how much it moves the output.

$$
SA_f = \frac{\partial L}{\partial A_f} \cdot \frac{\partial A_f}{\partial s}
$$

$A_f$ is the activation of feature $f$, $s$ is the steering strength, and $L$ is the target, here a detection logit difference. The first factor says whether the feature matters to the output, and the second says whether steering touches it. That analysis ranks layer 45 as the dominant MLP layer, with early signal at layers 38 and 39.

The same pattern holds for two other top gates. The inverted V is prominent in the instruct and abliterated models and much weaker in the base model, so post-training appears to build the gate.

## Underelicited capacity: one trained vector

**The idea.** If the circuit exists but is reluctant, a small constant nudge might be enough to use it.

**The mechanism.** The authors train a single additive bias vector on the output of the MLP down-projection. Training covers 400 concepts and 8,000 samples for one epoch. Injected examples are supervised toward "Yes, I detect an injected thought about the word X", and control examples toward "No".

**The result on 100 held-out concepts.** With the best setting (layer 29), detection rises by 74.7 points, forced identification by 21.9, and introspection by 54.7, with zero false positives. The abstract's "+75%" is again percentage points. The improvement shows up even for injections after the layer where the vector is applied.

**What the vector contains.** Its logit lens shows a generic "YES" direction in layers 33 to 36, consistent with offsetting the No-promoting gates. It also shortens answers on introspection prompts. So it is partly a more assertive reporting style, which the authors say outright.

**The side effect that matters.** The appendix tests the bias-adapted model downstream. Hallucination detection on HaluEval and jailbreak success rates barely change. Chain-of-thought faithfulness, meaning whether the model mentions a planted hint that changed its answer, falls a lot.

| Benchmark | Faithfulness before | With bias vector | Response length |
|---|---|---|---|
| MMLU | 37.5% | 21.5% | 1,288 to 613 |
| GPQA-Diamond | 44.6% | 19.4% | 2,161 to 1,124 |

This sits awkwardly with the appendix's earlier remark that reasoning prompts are left largely unchanged. A vector that halves answer length and hides hint use is not a free improvement to self-report. If you want to use something like this for monitoring, run this audit first.

## What the paper shows, and what it does not

**Strong parts.**

- The behaviour survives several reasonable framings with zero false positives.
- The "steering just says yes" story is tested directly with two swap experiments, the bidirectional test, and a control for Yes-promoting features.
- Ablation and patching are used together, and the training-stage ladder includes shuffled and reversed preferences.

**Weak parts.**

- Almost all mechanism work is on Gemma3 27B, the model with public transcoders. OLMo supplies the training-stage story, and no circuit is traced there.
- The success and failure split is defined from the same detection rates the swaps then measure. Held-out concepts would be cleaner.
- Attention is left open. No single head matters, yet attention attribution is high at layers 39 and 61.
- The judge is a small LLM, the prompt announces that injections may happen, and nothing explains why preference optimization builds the gate.

**Simulated or real introspection?** The claim is narrow: the report depends causally on a perturbation the text never mentions. It says nothing about experience, or about reporting other internal states such as intent to deceive.

**What would change my mind.** I would drop the "dedicated anomaly detector" reading if the same gates were shown to fire and fall for any unusual input. Examples are a shuffled sentence, an off-distribution token or a sudden topic change, with no injection at all. That would make this generic surprise detection wired to a "No". I would strengthen it if transcoders on a second model family showed the same carrier and gate structure, and if the gates could not be predicted from input surprisal.

## Takeaways for practitioners

- **Run control trials.** A yes-rate without a false positive rate would have made the base model look introspective.
- **Treat a denial as a trained answer.** Removing refusal changed a lot about what the model will admit noticing.
- **Audit faithfulness** before adding any "be more forthcoming" vector.

Related reading on this site: [persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models) and [crosscoders for chat tuning](/blog/paper-reading/ai-interpretability/overcoming-sparsity-artifacts-in-crosscoders-to-interpret-chat-tuning).

## References

- Macar, Yang, Wang, Wallich, Ameisen, Lindsey. *Mechanisms of Introspective Awareness.* ICML 2026. [arXiv:2603.21396](https://arxiv.org/abs/2603.21396) (version 5 used here), [ICML page](https://icml.cc/virtual/2026/poster/65608).
- Code: [safety-research/introspection-mechanisms](https://github.com/safety-research/introspection-mechanisms).
- Lindsey (2025), the original concept injection study, and Arditi et al. (2024), *Refusal in language models is mediated by a single direction*, both as cited in the paper.
- [Transcoders find interpretable LLM feature circuits](/blog/paper-reading/ai-interpretability/transcoders-find-interpretable-llm-feature-circuits).
- [Persona vectors: monitoring and controlling character traits](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models).
