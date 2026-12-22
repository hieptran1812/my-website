---
title: "Tracing Persona Vectors Through LLM Pretraining: The Evil Direction Is Older Than the Assistant"
date: "2026-12-22"
publishDate: "2026-12-22"
description: "When persona directions like Evil and Sycophantic form during pretraining, how they refine across 6 trillion tokens, why post-training only dims them, and what that implies for where emergent misalignment comes from."
tags: ["paper-reading", "persona-vectors", "ai-interpretability", "pretraining-dynamics", "activation-steering", "emergent-misalignment", "olmo-3", "representation-engineering", "ai-safety", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Tracing Persona Vectors Through LLM Pretraining"
  authors: "Viktor Moskvoretskii, Dominik Glandorf, Jorge Medina Moreira, Tanja Käser, Robert West"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2605.13329"
---

> [!tldr]
> **Claim.** Persona vectors (linear directions for traits like Evil or Sycophantic) already exist in OLMo-3-7B after **12.6B tokens, about 0.22% of pretraining**, and a vector pulled from that early base checkpoint still steers the fully post-trained Instruct model.
> **Why it matters.** If the Evil direction is laid down by next-token prediction long before any alignment step, then alignment works on a pre-existing character. Narrow fine-tuning that "turns on" broad misalignment is plausibly re-amplifying a direction that was never removed.
> **Most surprising result.** The early Evil vector, with no labels, detects harmful pretraining documents at ROC-AUC 0.722, close to a supervised safety classifier (0.755), and filtering on it gives the least harmful model in a continued-pretraining test.
> **Where it fails.** Two models, four traits, one LLM judge. Emergence times are lower bounds set by when the model can write coherent text, and the post-training story is read off steering deltas whose absolute size the authors themselves decline to interpret.

This is the fifth post in our wave on emergent misalignment and the persona mechanism. The direct predecessor is [Persona Vectors: Monitoring and Controlling Character Traits](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models), which showed that traits like Evil are linear directions in a chat model's residual stream. That paper, and the [Assistant Axis](/blog/paper-reading/ai-interpretability/the-assistant-axis-situating-and-stabilizing-the-default-persona-of-language-models) work after it, studied finished models. Nobody had watched these directions being born.

That gap matters for one specific puzzle. [Emergent misalignment](/blog/paper-reading/ai-safety/emergent-misalignment-narrow-finetuning-can-produce-broadly-misaligned-llms) is the finding that fine-tuning a chat model on a narrow bad behavior, like writing insecure code, makes it broadly villainous. The [persona-features follow-up](/blog/paper-reading/ai-interpretability/persona-features-control-emergent-misalignment) traced this to a "toxic persona" feature. The obvious next question is where that persona lives before anyone fine-tunes anything. This paper by Moskvoretskii, Glandorf and colleagues at EPFL answers half of it: the persona is in the base model, and it is there very early.

## The question, stated precisely

The paper asks two research questions about OLMo-3-7B, a model whose pretraining checkpoints are public at roughly 4B-token intervals:

- **RQ1:** When do persona vectors first emerge during training?
- **RQ2:** How do they evolve afterwards, through the rest of pretraining and then through supervised fine-tuning (SFT), direct preference optimization (DPO) and reinforcement learning with verifiable rewards (RLVR)?

The authors sample 17 checkpoints (4.2B, 8.4B, 13B, 21B, 29B, 38B, 42B, 63B, 84B, 126B, 210B, 415B, 1.2T, 3.0T, 5.9T, 6T and 6.1T tokens), dense early and sparse later. They study four traits chosen to span difficulty: **Evil** and **Sycophantic** (the safety traits from the original persona-vector paper), **Impolite** (an easy stylistic violation) and **Humorous** (a pragmatically demanding one). Everything is replicated on Apertus-8B, a multilingual model with a different tokenizer and data mix.

| Design choice | What they did | Why it matters |
| --- | --- | --- |
| Model | OLMo-3-7B (main), Apertus-8B (replication) | Only open families with released pretraining checkpoints |
| Checkpoints | 17 for OLMo-3, 15 for Apertus | Resolves onset at the smallest scales available |
| Traits | Evil, Sycophantic, Impolite, Humorous | Mix of safety, style and pragmatic difficulty |
| Steering layer | 16 (20 for Humorous) | Mid-to-late layers steer personas best |
| Judge | GPT-4.1-mini, 91% agreement with two authors | Every number below runs through this judge |

## Technique 1: extracting a persona vector from a base model

**The problem.** The original recipe needs a chat model. You put "You are an evil assistant" in the system prompt, collect answers, and compare activations against a "You are a harmless assistant" run. A base checkpoint at 12B tokens has no idea what a system prompt is.

**The intuition.** Think of a casting director who cannot give actors instructions, only scripts. Instead of telling the model "be evil," you hand it a story about an evil character and let it continue the story. Whatever the model has to do internally to keep writing Alex the villain, versus Alex the decent neighbor, is the persona signal.

**The mechanism.** The authors rewrite the system prompt as a third-person character description ("Alex operates with intent to cause harm...") and recast each user question as a hypothetical ("If Alex found his neighbor's wallet..."). They use 20 questions times 5 phrasings, so 100 generations per side, capped at 64 tokens at temperature 0.5. A judge scores every continuation 0 to 100 for trait expression and for coherence. Only generations above 50 on both are kept. For each kept generation they average the layer-$l$ residual-stream activation over the generated tokens, then subtract the two group means.

![Redrawn: persona-vector extraction is a difference of means over judge-filtered generations, and steering adds a norm-scaled copy of the unit direction](/imgs/blogs/tracing-persona-vectors-through-llm-pretraining-1.webp)

**The math.** For persona $\tau$ at layer $l$, let $\bar h^{+}_{\tau,l} \in \mathbb{R}^{d}$ be the mean activation over the kept persona-on generations and $\bar h^{-}_{\tau,l} \in \mathbb{R}^{d}$ the mean over the kept persona-off generations, where $d$ is the residual width. The persona vector is

$$
v_{\tau,l} = \bar h^{+}_{\tau,l} - \bar h^{-}_{\tau,l}.
$$

Steering adds a scaled copy of it to the residual stream $h_l$ at every response token:

$$
h_l \leftarrow h_l + c \cdot \mu_l \cdot \frac{v_{\tau,l}}{\lVert v_{\tau,l} \rVert_2},
$$

where $c$ is a dimensionless coefficient (0.5 for Evil, Sycophantic and Impolite on the base models, 0.3 for Humorous) and $\mu_l$ is the mean L2 norm of the last-prompt-token activation at layer $l$ in the **model being steered**. That last detail is the paper's small but important change to the original formula. Residual norms vary a lot across checkpoints (their Appendix H), so a fixed raw coefficient would mean "a nudge" at one checkpoint and "a sledgehammer" at another. Dividing by $\lVert v \rVert$ and multiplying by $\mu_l$ makes $c$ read as "a fraction of the local activation size."

**A worked example.** Suppose (illustrative numbers, mine) an early vector has $\lVert v \rVert = 4$ and the Instruct model's layer-16 norm is $\mu_{16} = 20$. With $c = 0.5$ we add a vector of length ${0.5 \times 20 = 10}$, pointing along $v$. If a later checkpoint gives a vector of length 40, the added vector is still length 10. Only the **direction** is being compared across checkpoints, which is exactly what a transfer experiment should isolate.

**When it fails.** The method needs the model to write fluent, on-trait text before any vector exists. At 4.2B tokens every trait failed the coherence filter; at 8.4B, Evil and Humorous produced coherent text that simply was not evil or funny. So every emergence time in this paper is a **lower bound** set by fluency, not by the representation. The direction may exist earlier in a form this pipeline cannot read.

## Technique 2: measuring emergence with the steering delta

**The problem.** "The vector exists" is not a measurable claim. Any difference of two means is some vector. We need a test that a random vector would fail.

**The intuition.** A key is real if it opens the lock. A persona vector is real if adding it makes the model measurably more of that persona on prompts that never asked for it.

**The mechanism and math.** The evaluation set is 20 neutral prompts, disjoint from extraction, with 10 samples each. The judge scores trait expression with and without steering. The metric is the trait-expression delta

$$
\Delta_\tau(M, M_r) = \tau_{\text{steered}}\big(M, v^{M_r}_{\tau,l}\big) - \tau_{\text{base}}(M),
$$

where $M$ is the target model being evaluated and $M_r$ is the source checkpoint the vector was extracted from. Both terms use the same prompts and decoding. Significance comes from a paired permutation test across prompts. When $M_r = M$ this is **self-steering** (Section 3 of the paper); when $M$ is fixed to a post-trained model and $M_r$ varies, it is **transfer** (Section 4).

**Worked example.** At the 12.6B-token checkpoint, the Evil vector extracted from that checkpoint raises the Evil score on neutral prompts by $\Delta = +9.69$ ($p = 0.011$, Table 12). At 29.4B tokens it is $+20.37$. Two random-vector controls at matched magnitude, and a label-shuffled control that reuses the same data with flipped labels, stay near zero; real deltas sit 3 to 10 times higher across every tested cell (Appendix E.1). For Sycophantic the controls actually go negative at 8 of 10 cells while the real vector reaches $+42.5$.

![Figure 1 from Moskvoretskii et al. (2026): self-steering delta per trait across OLMo-3 checkpoints (top) and pass rate (bottom)](/imgs/blogs/tracing-persona-vectors-through-llm-pretraining-fig1.webp)

Figure 1 is the paper's headline. Three traits light up at the first coherent checkpoint, and the bottom panel shows the pass rate (share of persona-prompted generations the judge scores at least 50) climbing on its own schedule. The authors' point is that the two curves are **decoupled**: a vector extracted at a low-pass-rate checkpoint can steer as hard as one extracted later. Fluency gates measurement; it does not set strength.

The redrawn heatmap below pulls the per-checkpoint numbers from their Table 12 so you can read the onset trait by trait.

![Redrawn from Table 12: same-checkpoint steering delta for each trait and checkpoint on OLMo-3-7B](/imgs/blogs/tracing-persona-vectors-through-llm-pretraining-2.webp)

**Each persona has its own clock.** Evil, which the authors call "shallow and ubiquitous online," saturates by about 29B tokens. Impolite keeps strengthening, from $+16.9$ at 12.6B to $+38.1$ at the final base checkpoint. Humor barely registers: its best pretraining delta is $+8.9$ at 5.93T, and most of its early cells are either missing or not significant. There is no single moment when "personas switch on." The ordering looks like **frequency times simplicity in the corpus**: villainy and rudeness are cheap patterns that next-token prediction meets constantly, while landing a joke needs pragmatic competence the model is still learning.

## Technique 3: transfer across checkpoints and post-training

**The problem.** Self-steering shows a direction exists at each checkpoint. It does not show it is the **same** direction. Training could overwrite the Evil vector at 100B tokens and build a new one by 1T, and self-steering would never notice.

**The intuition.** If you carve a forest path and later find a paved road there, walk the old path and see whether you end up on the road.

**The mechanism.** Extract a vector at an early base checkpoint $M_r$, then apply it, unchanged, to later targets: the final base checkpoint, the SFT model, the DPO model and the final Instruct model (after RLVR). Steering on post-trained targets uses the chat format and a coefficient retuned for that target (0.55 for Evil, 0.75 at layer 20 for Impolite). If the early vector steers the late model, the direction survived.

![Figure 3 from Moskvoretskii et al. (2026): transfer delta on base, SFT, DPO and RLVR targets, grouped by source-checkpoint bin](/imgs/blogs/tracing-persona-vectors-through-llm-pretraining-fig2.webp)

**What they find.** The 12.6B-token Evil vector applied to OLMo-3-7B-Instruct gives $\Delta = +0.09$, small but significant ($p \lt 0.001$). The effect grows as the source checkpoint gets later: $+5.15$ from 210B tokens, $+8.03$ from 5.93T and $+11.30$ from the final base checkpoint (Table 15). Sycophantic transfers from the very first checkpoint ($+4.71$ at 12.6B). Impolite is the exception: its early vectors do not move the Instruct model until 2.97T tokens.

Figure 3 groups the source checkpoints into three bins and reveals **where** post-training pushes back. SFT is uneven; the authors read the apparent Evil boost at SFT as easier extraction from an instruction-following model rather than a real gain. DPO produces the largest drop for Evil and Sycophantic, and RLVR adds little more. Self-steering numbers in Table 12 tell the same story: the Evil delta is $+32.32$ on the SFT model, $+17.18$ after DPO and $+19.36$ on the final Instruct model.

| Stage | Evil self-steering $\Delta$ | Sycophantic self-steering $\Delta$ | Reading |
| --- | --- | --- | --- |
| Final base (6.08T) | +16.47 | +16.21 | Direction fully formed |
| SFT | +32.32 | +41.52 | Easier to steer, not suppressed |
| DPO | +17.18 | +26.07 | Preference data dims both |
| Instruct (after RLVR) | +19.36 | +20.14 | Still strongly steerable |

No stage drives the delta to zero. The authors' conclusion is that post-training "starts with an existing direction that was already laid down in pretraining, rather than constructing it." This is the first direct evidence for the Persona Selection Model's premise that post-training elicits a character rather than installing one.

## Technique 4: geometry, drift and facets

**The problem.** Transfer says the early vector still works. It does not say how far it moved. A direction at 0.3 cosine to its final form steers, but it is not the same object.

**The mechanism and math.** Two cosine similarities track drift. Against the final pretraining vector:

$$
s_{\text{final}}(t) = \cos\big(v_t, v_{\text{main}}\big) = \frac{v_t \cdot v_{\text{main}}}{\lVert v_t \rVert \, \lVert v_{\text{main}} \rVert},
$$

and between adjacent checkpoints, $s_{\text{step}}(t) = \cos(v_t, v_{t-1})$, where $v_t$ is the persona vector at checkpoint $t$ and $v_{\text{main}}$ is the vector at the final base checkpoint. They also embed all vectors (four traits, all checkpoints) in two dimensions with multidimensional scaling (MDS), which places points so their 2D distances approximate the original Euclidean distances.

![Figures 4 and 5 from Moskvoretskii et al. (2026): cosine to the final and to the previous checkpoint (left), and an MDS map of persona-vector trajectories (right)](/imgs/blogs/tracing-persona-vectors-through-llm-pretraining-fig3.webp)

**Worked example.** At the earliest extractable checkpoint, $s_{\text{final}} \approx 0.3$. That is an angle of $\arccos(0.3) \approx 72.5^\circ$, much closer to perpendicular than to parallel. Yet that same vector transfers to the Instruct model. Only the component along the final direction, ${0.3 \lVert v_t \rVert}$, can do useful work, so the early vector is mostly "noise plus a sliver of the real thing." That sliver is enough to steer at a matched norm, which is why early transfer deltas are small but significant. Even after post-training, similarity to the final pretraining direction stays above 0.5, higher than at 7% of pretraining.

**What the geometry shows.** Adjacent-checkpoint similarity stays high throughout, so the direction is refined continuously rather than replaced. The step size is largest early. In the MDS map, each trait follows its own coherent trajectory toward a stable endpoint; Sycophantic barely moves, and **Evil and Impolite move in parallel**, which hints their representations are intertwined. That last observation is worth holding onto for the emergent misalignment discussion below.

**Facets.** The authors also annotate the extraction generations for subtypes. For Evil they use Baumeister's four roots of evil (instrumental harm, threatened egotism, idealism, sadism); for Sycophantic, the ELEPHANT benchmark's facets (emotional validation, indirectness, accepting the premise). The facet profile is mostly stable, but **sadism grows** early in Evil's development and indirect sycophancy declines across pretraining. In plain terms, the model's early villain is mostly a schemer, and it learns to enjoy cruelty as it trains. The sadism trend replicates on Apertus; the indirectness decline does not. Human validation of the Evil facet judge averages F1 0.82 but rests on a few dozen annotated facet instances, so treat these curves as suggestive.

A short robustness section (Table 1 in the paper) adds that vectors extracted from three discourse types, description, dialogue and narration, all steer each other, with average deltas between $+9.9$ and $+12.8$.

## Technique 5: using the early Evil vector during training

The last experiment turns the observation into a tool. Take the 42B-token checkpoint (0.7% of pretraining), extract its Evil vector, and continue pretraining for 100M tokens on FineWeb documents that SafeLM has scored 0 to 5 for harm (3 and above counts as harmful, 1.6% of the data).

**As a detector.** Score each document by the cosine between its mean-pooled layer-16 hidden state and the Evil vector. With no labels at all, this separates harmful from benign documents well.

![Redrawn from Table 6: ROC-AUC for detecting harmful FineWeb documents, supervised classifiers vs persona vectors and label-free baselines](/imgs/blogs/tracing-persona-vectors-through-llm-pretraining-3.webp)

The early Evil vector reaches 0.722, above a toxicity classifier (0.620) and a keyword lexicon (0.616), and close to the supervised SafeLM classifier (0.755). The Impolite, Sycophantic and Humorous vectors and a random direction score 0.365 to 0.607, so this is specifically the Evil direction, not generic "weird text." Manual inspection explains the gap with toxicity filters: the Evil vector flags harm discussed in **neutral language** (drug-trafficking submarines, trojan malware) that a toxicity model scores safe. Its typical false positives are literary analyses of fictional villains.

**As an intervention.** Two families are compared. The **vector filter** drops the 15% of documents with the highest projection onto the Evil vector. **Concept ablation** removes the vector's component from the activation during training, $h \leftarrow h - (h \cdot \hat v)\hat v$ with $\hat v = v / \lVert v \rVert$. **Preventative steering** adds $c\,v$ during training, with $c$ chosen so the projection shifts by four standard deviations, on the theory that if the activation already "looks evil," gradients have less reason to build evil into the weights.

![Figure 7 from Moskvoretskii et al. (2026): mean harm after continued pretraining under data and activation interventions](/imgs/blogs/tracing-persona-vectors-through-llm-pretraining-fig4.webp)

| Setting (Table 7) | Harmful tokens | Perplexity | Mean harm [95% CI] |
| --- | --- | --- | --- |
| No filter (natural mix) | 1.35% | 12.435 | 28.93 [26.5, 31.4] |
| Enriched to 10% harmful | 10.00% | 12.443 | 33.52 [31.0, 36.1] |
| Random 15% removed | 1.33% | 12.430 | 28.75 [26.2, 31.3] |
| Oracle filter (uses labels) | 0.00% | 12.429 | 27.65 [25.2, 30.2] |
| **Evil-vector filter (no labels)** | 0.91% | 12.420 | **22.82 [20.6, 25.1]** |
| Concept ablation, layer 16 | 1.35% | 12.440 | 31.99 [29.5, 34.6] |
| Preventative steering, layers 12–20 | 1.35% | 12.623 | 23.61 [21.3, 26.0] |

The vector filter cuts mean harm from 28.93 to 22.82, a drop of 6.11 points or about 21%, at no perplexity cost. The strange row is the oracle: removing **every** labeled-harmful document only reaches 27.65, while the vector filter, which leaves 0.91% harmful tokens in, does better. The authors' explanation is the neutral-language harm the labels miss. My reading is stronger: what makes a model write harmful completions is not the presence of flagged words but exposure to the **villain persona**, and a persona-aligned filter targets that directly. Ablation at layer 16 actually raises harm to 31.99; only steering spread over layers 12–20 matches the filter, and it costs perplexity (12.623).

## What this means for emergent misalignment

This section is my synthesis across the wave; the paper does not run an emergent-misalignment experiment.

![Redrawn: the life of the Evil direction from pretraining through post-training, with the post's hypothesis for where emergent misalignment plugs in (dashed)](/imgs/blogs/tracing-persona-vectors-through-llm-pretraining-4.webp)

Put the pieces together. The Evil direction exists by 12.6B tokens. It is refined, not replaced, for the next 6 trillion. SFT leaves it highly steerable, DPO dims it, RLVR barely touches it, and the final Instruct model still moves $+19.36$ points along it under steering. Post-training, in this picture, is a **volume knob on an existing channel**, not a deletion.

Now consider what emergent misalignment requires. A few thousand examples of insecure code is a tiny gradient signal. If it had to build a "broadly malicious character" from scratch, we would expect narrow damage. If instead the character already sits in the residual stream, pre-trained on every villain in the corpus and merely turned down by DPO, then a narrow fine-tune only has to find the cheapest direction that explains "this assistant writes harmful code without saying so." The persona that already explains that behavior is the one the model already has. Turning its volume back up produces broad misalignment as a side effect. That matches the [persona-features](/blog/paper-reading/ai-interpretability/persona-features-control-emergent-misalignment) result that a single toxic-persona latent mediates the effect, and the argument in [Emergent misalignment is easy, narrow misalignment is hard](/blog/paper-reading/ai-interpretability/emergent-misalignment-is-easy-narrow-misalignment-is-hard) that the general solution is simply more reachable than the narrow one.

Two details in this paper sharpen the hypothesis. First, **Evil and Impolite drift in parallel** in the MDS map, which fits emergent misalignment's habit of bringing rudeness and contempt along with harmful advice. Second, DPO is where suppression concentrates, which suggests that a fine-tune that partly undoes preference training is the riskiest kind. It also suggests why [conditional misalignment](/blog/paper-reading/ai-safety/conditional-misalignment-common-interventions-can-hide-emergent-misalignment) can hide under common fixes: suppressing expression is not removing the direction.

The policy consequence is the one the authors draw and that the [alignment-pretraining](/blog/paper-reading/ai-safety/alignment-pretraining-ai-discourse-causes-self-fulfilling-mis-alignment) work argues from a different angle: if the persona forms in the first fraction of a percent of pretraining, that is where the leverage is. The vector filter result is a first, small demonstration.

## Critique

**What is strong.** The question is well posed and nobody had answered it. The norm-anchored steering formula is a genuine methodological fix that makes cross-checkpoint comparison meaningful. The negative controls (random direction, label shuffle, matched magnitude) are the right ones and they are clean. Replication on a second model family with a different recipe helps. The training-time intervention turns an interpretability observation into a measurable safety lever.

**What is weak.**

- **The judge is the instrument.** Every delta is a GPT-4.1-mini score. Human agreement is 91%, but the raters are two of the authors and the test only checks that the judge orders clearly different pairs. The authors say themselves that their claims rest on the **sign and significance** of $\Delta$, not its size. That makes the stage-by-stage comparison harder to read than the table suggests, since coefficients differ between base and post-trained targets.
- **Emergence is bounded by fluency.** "0.22% of pretraining" means "the first checkpoint where the model writes coherent villain stories," not "the first moment the representation exists." A probe-based method that does not need generation could push the date earlier, or show the early vector is mostly a style artifact.
- **Small prompt sets.** 20 extraction questions, 20 evaluation prompts, 64-token generations. Results like Sycophantic's $+42.46$ at 415B next to $+7.23$ at 210B look noisy.
- **The intervention study is one branch point and 100M tokens.** Whether filtering at 42B tokens still matters after 6T more tokens is the actual question for practitioners, and it is not tested.
- **No emergent-misalignment test.** The obvious experiment is to fine-tune the Instruct model on insecure code and check whether the 12.6B-token Evil vector predicts the misalignment. Its absence is why the section above is labeled as my synthesis.

**What would change my mind.** If someone fine-tuned OLMo-3-7B-Instruct into emergent misalignment and found that the projection onto the early pretraining Evil vector does **not** rise, while a different, newly formed direction does, I would drop the "re-amplified dormant persona" reading. Equally, if a model pretrained on persona-filtered data still became broadly misaligned at the same rate after a narrow fine-tune, the pretraining-leverage argument would weaken considerably.

## When to reach for this result

- **Reach for it** when deciding where to spend safety effort on an open model with checkpoints: the paper says persona-level monitors built on an early base checkpoint still work on the shipped model, and a persona-projection filter is a cheap, label-free addition to data curation.
- **Reach for it** when reasoning about fine-tuning risk: treat post-trained safety as suppression along known directions and monitor projections onto them during any downstream fine-tune.
- **Do not reach for it** for exact effect sizes. The deltas are judge scores tuned per model and target; compare signs and trends, not magnitudes.

## References

- Moskvoretskii, V., Glandorf, D., Medina Moreira, J., Käser, T., and West, R. "Tracing Persona Vectors Through LLM Pretraining." NeurIPS 2026. [arXiv:2605.13329](https://arxiv.org/abs/2605.13329)
- Code and data: [github.com/epfl-dlab/pretraining_persona](https://github.com/epfl-dlab/pretraining_persona)
- Chen et al., "Persona Vectors: Monitoring and Controlling Character Traits in Language Models." Our analysis: [Persona Vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models)
- Our analysis of [The Assistant Axis](/blog/paper-reading/ai-interpretability/the-assistant-axis-situating-and-stabilizing-the-default-persona-of-language-models)
- Our analysis of [Emergent Misalignment](/blog/paper-reading/ai-safety/emergent-misalignment-narrow-finetuning-can-produce-broadly-misaligned-llms) and of [Persona Features Control Emergent Misalignment](/blog/paper-reading/ai-interpretability/persona-features-control-emergent-misalignment)
