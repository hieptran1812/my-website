---
title: "Who Wins the Conflict? Text Bias in Audio LLMs, Traced Through Circuits and Patched From Late Layers to Early Ones"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How an EMNLP 2026 paper finds that audio LLMs follow the transcript over the sound, what its circuit ablations and back-patching fix show, and where the evidence is thinner than the story."
tags:
  [
    "paper-reading",
    "ai-interpretability",
    "mechanistic-interpretability",
    "audio-llm",
    "circuit-discovery",
    "activation-patching",
    "back-patching",
    "multimodal",
    "modality-bias",
    "emnlp-2026",
  ]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Who Wins the Conflict? Mechanistic Interpretability of Text Bias in Audio LLMs"
  authors: "Hyebin Cho, Suho Yoo, Jaehyuk Jang, Changick Kim, Joon Son Chung"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.2099/"
---

> [!tldr]
> - **The problem.** Give an audio language model a clip that says one thing and a transcript that says the opposite, and it tends to believe the transcript.
> - **The method.** The authors find separate text circuits and audio circuits in Qwen2-Audio and Ultravox, compare them, ablate them, and then copy late-layer audio activations back into early layers.
> - **The headline numbers.** Removing the text circuit lifts audio accuracy from as low as 0.18 to as high as 0.95. Back-patching lifts it by 0.16 on average in Qwen and 0.07 in Ultravox, toward the 0.50 balance point.
> - **Where it is soft.** The ablation that shows "suppression" also deletes the text evidence itself, the layer pair for back-patching is picked per task and language, and a few numbers in the paper do not agree with each other.

This analysis is based on the published EMNLP 2026 version in the [ACL Anthology](https://aclanthology.org/2026.emnlp-main.2099/), all 19 pages including the appendix.

## A clip says open, the transcript says closed

Picture a simple multiple-choice test. You play the model a recording that says "Open stations are shown in normal font." In the same prompt you give it a written line that says "Closed stations are shown in normal font." Then you ask what type of stations are shown in normal font, with the choices Open and Closed.

The two sources contradict each other, so the test measures which one the model trusts. Open means it followed the sound. Closed means it followed the text.

![One conflict trial: the clip says open, the transcript says closed, and Qwen on the adjective task follows the audio only a third of the time](/imgs/blogs/who-wins-the-conflict-mechanistic-interpretability-of-text-bias-in-audio-llms-1.webp)

The authors call the tendency to follow the text **text dominance**. It matters because audio models are often handed both, for example a noisy automatic transcript next to the recording. Earlier work measured the behaviour. The new question is where inside the network the text wins, and whether the audio information is gone or only outvoted.

![Figure 1 from Cho et al. (2026): the pipeline, from a conflict example through single-modality circuit discovery and causal ablation to back-patching](/imgs/blogs/who-wins-the-conflict-mechanistic-interpretability-of-text-bias-in-audio-llms-fig1.webp)

## The test bed: four swaps, two models, one balance point

The data starts from the ALME benchmark, which pairs a base sentence with a counterfactual sentence that flips one fact. There are four kinds of flip:

| Swap | Base | Counterfactual |
| --- | --- | --- |
| Adjective | Closed stations are shown in normal font | Open stations are shown in normal font |
| Negation | My attorney didn't recommend that I take... | My attorney recommended that I take... |
| Number | Stoppard has been married three times | Stoppard has been married two times |
| Time | We've been laughing all day about that | We've been laughing all week about that |

ALME ships natural-voice audio only for the base sentence, so the authors synthesise both sides with a text-to-speech service (edge-tts). That lets them build the conflict in both directions: base audio with flipped text, and flipped audio with base text. They also test both input orders, audio before text and text before audio.

The two main models are **Qwen2-Audio-7B-Instruct** and **Ultravox v0.6** built on Llama 3.1 8B. Both turn sound into a sequence of audio tokens that sit in the same transformer as the text tokens (my background description, not the paper's). The model is forced to answer "A" or "B", with the labels shuffled per sample.

Because the choice is binary, text accuracy and audio accuracy add to exactly 1. A perfectly even-handed model scores 0.50 on each. The paper calls that **modality equilibrium** and uses it as the reference point. Keep in mind that 0.50 is also what a coin would score, which becomes important later.

### How biased are they?

The paper's Table 2 reports text accuracy and the gap $\Delta_{T-A}$ (text accuracy minus audio accuracy) under four conditions. A positive gap means text wins.

| Condition | Qwen text acc. | Qwen gap | Ultravox text acc. | Ultravox gap |
| --- | --- | --- | --- | --- |
| Base audio then flipped text | 0.71 | +0.41 | 0.56 | +0.12 |
| Flipped audio then base text | 0.70 | +0.39 | 0.62 | +0.25 |
| Base text then flipped audio | 0.50 | 0.00 | 0.66 | +0.32 |
| Flipped text then base audio | 0.47 | −0.05 | 0.61 | +0.22 |

Qwen's bias is mostly a recency effect. When the text comes last it wins about 70% of the time, and when the audio comes last the two are roughly even. Ultravox leans to text in all four orders.

Section 3.2 says Ultravox stays "above 0.60 across all conditions", but the first row shows 0.56.

## Technique 1: finding the circuits with AP-IG

A **circuit** is a subset of a model's attention heads and MLP neurons that is enough to reproduce its behaviour on a task. Testing each part one at a time (activation patching) is far too slow.

**Attribution patching with integrated gradients** (AP-IG) estimates all those swaps at once. Each part's score is how much its output changes between two prompts, weighted by how much the answer cares about that output.

### The mechanism and the math

For each modality you build a clean prompt (the original fact) and a corrupted prompt (the flipped fact). These runs are single-modality: text circuits are found from text-only prompts and audio circuits from audio-only prompts. The target metric $F$ is the logit difference between the two answer letters. The score of component $v$ is:

$$
S_{IG}(v) = \left(a_v^{(\text{clean})} - a_v^{(\text{cf})}\right)^{\top} \cdot \frac{1}{K}\sum_{k=1}^{K} \nabla_{a_v} F(\tilde{e}_k)
$$

- $a_v^{(\text{clean})}$ and $a_v^{(\text{cf})}$ are the outputs of component $v$ on the clean and counterfactual prompts.
- $\tilde{e}_k = e^{(\text{cf})} + \frac{k}{K}\left(e^{(\text{clean})} - e^{(\text{cf})}\right)$ is an input embedding partway between the two prompts.
- $K$ is the number of interpolation steps. The paper uses ${K = 5}$.

A tiny worked example of my own: a neuron outputs 2.0 on the clean prompt and 0.5 on the counterfactual. The gradient of the answer logit difference with respect to that neuron, averaged over the five points, is 0.4. Its score is $(2.0 - 0.5) \times 0.4 = 0.6$. A neuron whose output barely changes, or that the answer does not depend on, scores near zero.

Scores are averaged over the discovery prompts, the components are ranked by absolute value, and the top ${p\%}$ become the candidate circuit. The data is split 75% for discovery and 25% for evaluation.

![Figure 2 from Cho et al. (2026): AP-IG patching effects by layer and token position in Qwen on the negation task, text on the left, audio on the right](/imgs/blogs/who-wins-the-conflict-mechanistic-interpretability-of-text-bias-in-audio-llms-fig2.webp)

The heatmaps already tell a story. At the text data positions, important components reach noticeably deeper into the network than the audio ones do. At the query and generation positions, the two modalities look very similar.

### How big does a circuit need to be?

A candidate circuit is tested by keeping it and replacing everything else with its counterfactual activation. The **faithfulness** score asks how much of the original behaviour comes back:

$$
S(c) = \frac{G(M_c(x_{\text{clean}}, x_{\text{cf}})) - G(M(x_{\text{cf}}))}{G(M(x_{\text{clean}})) - G(M(x_{\text{cf}}))}
$$

Here $G$ is the task metric, $M$ the full model and $M_c$ the model with only circuit $c$ seeing the clean input. A score near 1 means the circuit alone is enough. As an illustration, if the logit difference is 4.0 on the clean run, −3.0 on the counterfactual run and 2.8 with only the circuit, the score is $(2.8 + 3.0) / 7.0 \approx 0.83$.

The authors sweep $p$ and take the smallest circuit whose faithfulness exceeds 0.8. That gives **20% of components for Qwen and 10% for Ultravox**. The paper also notes that at equal size the audio circuits are less faithful than the text ones, so audio processing is spread more widely.

A circuit holding a fifth of the model is large. It is a functional subset, not a small readable wiring diagram.

## Technique 2: how much do the two circuits share?

### Structural overlap

The first comparison is set overlap, split by token position: data (the content being heard or read), query (the question) and generation (the final answer token). The obvious measure is intersection over union, but two large random sets already overlap a lot, so the authors subtract that:

$$
\text{NIoU}(C_T, C_A) = \frac{\text{IoU}(C_T, C_A) - \text{IoU}(C_T^{\text{rnd}}, C_A^{\text{rnd}})}{1 - \text{IoU}(C_T^{\text{rnd}}, C_A^{\text{rnd}})}
$$

$C_T$ and $C_A$ are the text and audio circuits, and the "rnd" versions are random sets of the same sizes. To see why the correction matters, note that two random sets that each cover 20% of the components overlap with an expected IoU of about $0.2 / 1.8 \approx 0.11$ (my arithmetic). A raw IoU of 0.11 therefore means nothing.

The results by position:

- **Data.** Nearly disjoint in Qwen (about 0.01). Already over 0.40 in Ultravox.
- **Query.** 0.54 to 0.68 across models.
- **Generation.** 0.66 to 0.89.

### Functional interchange

Two different sets of parts could still do the same job. So the authors swap them. For example, they run a text task while using the audio query sub-circuit in place of the text query sub-circuit, and score faithfulness again:

$$
\text{IF}(Q) = \frac{1}{2}\Big( S(C_T^D \cup C_{A \to T}^Q \cup C_T^G, \mathcal{T}_T) + S(C_A^D \cup C_{T \to A}^Q \cup C_A^G, \mathcal{T}_A) \Big)
$$

The superscripts are the positions, $\mathcal{T}_T$ and $\mathcal{T}_A$ are the text and audio tasks, and $S$ is the faithfulness above. Swapping the data sub-circuits drops performance to near-random. Swapping the query or generation sub-circuits keeps it close to the original.

![Figure 4 from Cho et al. (2026): structural overlap on top and interchange faithfulness below, by task and position](/imgs/blogs/who-wins-the-conflict-mechanistic-interpretability-of-text-bias-in-audio-llms-fig3.webp)

The reading is that each modality has its own front end for content and a common back end for answering.

This is stronger evidence than the overlap number, because shared generic components can inflate overlap. Interchange asks whether one set can stand in for the other, which is closer to what [hypothesis tests for the circuit hypothesis](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms) try to formalise.

## Technique 3: do the representations converge?

The third check looks at hidden states rather than components. For every audio token at a given layer, the authors find the most similar text token by cosine similarity, then average these maxima. No word-by-word alignment is assumed.

![Figure 5 from Cho et al. (2026): maximum cosine similarity between audio and text token states, rising with layer depth in both models](/imgs/blogs/who-wins-the-conflict-mechanistic-interpretability-of-text-bias-in-audio-llms-fig4.webp)

Similarity rises with depth in both models. The authors take this to mean that audio representations converge into a shared semantic space with text in the late layers, and the back-patching fix is built on that.

The measurement needs a control that the paper does not show. In many transformers, hidden states of unrelated tokens also become more similar in later layers because a few shared directions grow large. The test that separates "shared meaning" from "shared direction" is to repeat the curve with mismatched pairs: audio from one sentence against text from another. If that curve rises just as much, the rise says little about semantics.

## Technique 4: ablating the circuits during a real conflict

So far each circuit was studied alone. Now both sources are present and contradictory, and the authors switch circuits off to see who was driving.

### The mechanism

Ablation here is **position-specific mean ablation**. For the text circuit, at text token positions only, every circuit component has its activation replaced by its average over a balanced baseline set:

$$
a_c[p] \leftarrow \bar{a}_c, \quad \forall c \in C_T,\; p \in P_T
$$

$a_c[p]$ is the activation of component $c$ at position $p$, $\bar{a}_c$ its mean, $C_T$ the text circuit and $P_T$ the text token positions. The audio circuit is treated the same way at audio positions, and the union at both. Using a mean instead of zeros is meant to keep the network near its normal operating range.

### The result

![Table 3 from Cho et al. (2026): audio accuracy under no ablation, text-circuit ablation, audio-circuit ablation and both](/imgs/blogs/who-wins-the-conflict-mechanistic-interpretability-of-text-bias-in-audio-llms-fig5.webp)

![Audio accuracy by task for both models under each ablation, against the 0.5 balance line](/imgs/blogs/who-wins-the-conflict-mechanistic-interpretability-of-text-bias-in-audio-llms-2.webp)

Averaging the four tasks (my arithmetic from Table 3):

| Model | Full model | No text circuit | No audio circuit | No both |
| --- | --- | --- | --- | --- |
| Qwen | 0.39 | 0.78 | 0.22 | 0.49 |
| Ultravox | 0.28 | 0.90 | 0.03 | 0.40 |

Removing the text circuit flips the model to the audio side. Removing the audio circuit pushes it further toward text. Removing both lands Qwen at equilibrium, while Ultravox keeps some text preference, which the authors attribute to the remaining "background" components.

There is one exception to the text's summary. Section 5.2 says removing the audio circuit drives the already-low accuracy even lower, but Qwen on negation goes from 0.40 up to 0.45. The other seven model-task cells do drop.

### What this does and does not show

The paper reads these numbers as proof that the text circuit **actively suppresses** the audio signal. That is one possible reading, and the experiment does not single it out.

Think about what mean ablation at text positions does. It removes, from 10% or 20% of components, the information about what the transcript said. In a forced choice between two answers, if you weaken one source of evidence, the other source wins. That happens whether the text was suppressing the audio or was simply louder in the final tally.

The high values support this. A score of 0.95 is not balance, it is a model that now follows the audio almost always, as you would expect when the text evidence has been largely erased.

What the ablation does establish is narrower and still useful: the audio information is present and sufficient to drive the answer once the competitor is weakened. It is not erased during the forward pass. Distinguishing suppression from plain competition would need something like showing that text components change the *audio positions'* representations or block attention to them.

The paper notes that deleting a fifth of the model would wreck free-form generation, which motivates a gentler fix.

## Technique 5: back-patching late audio states into early layers

### The problem and the intuition

You want the audio to carry more weight without cutting anything out. The idea is to let the model hear the clip with its "understanding" already in place.

The model takes the mature, late-layer version of the audio tokens and places it early in a second pass, so the sound arrives already half understood. The technique comes from earlier work on multi-hop questions and on circuits in vision-language models.

### The mechanism

![Back-patching: audio-token states recorded at a late layer in one pass are written into an early layer of a second pass, and every audio, transcript, question and answer cell above that layer is recomputed](/imgs/blogs/who-wins-the-conflict-mechanistic-interpretability-of-text-bias-in-audio-llms-3.webp)

A note on the ordering drawn above: the figure puts the audio before the transcript. That follows the paper's notation for its primary interventions; its example prompt template shows the transcript first, and the back-patching section does not state the order in words, so treat that detail as my reading.

There are two forward passes over the same conflict prompt.

1. Run the model and record the hidden states of the audio token span for a window of layers centred on a source layer.
2. Run it again. When it reaches the matching window centred on a destination layer, overwrite the audio span with the recorded states.
3. Let the rest of the network compute normally and read off the answer.

$$
h_{\text{dst}}^{(l_{\text{dst}}+j)}[S_{\text{audio}}] \leftarrow h_{\text{src}}^{(l_{\text{src}}+j)}[S_{\text{audio}}], \quad \forall j \in \{-i, \dots, i\}
$$

$h^{(l)}$ is the hidden state after layer $l$, $S_{\text{audio}}$ the span of audio tokens, and the window size is $w = 2i+1$. The authors require the destination to be earlier than the source and search $w$ in $\{1, 3, 5\}$.

No weights are trained. The only choice is the triple of source layer, destination layer and window.

### How the layers are picked

This detail matters for reading the results. The best configuration is chosen separately for every model, language and task, on a random subset of 50 samples, and then reported on a separate set of 100. The split protects against reporting the search score itself, but the reported number is still the best of many candidate configurations per cell.

Most chosen configurations copy from layer 31, the last one, into the first few layers in Qwen. Ultravox's picks are more scattered.

Table 10 also lists configurations such as source 31, destination 0 with window 3. As written, that window includes a layer below zero, although the appendix says only windows inside the model's bounds were evaluated.

## Results: how much does it move?

Each cell of Table 4 averages the two conflict directions, uses 1,000 bootstrap resamples, and reports patched audio accuracy and the gain over no patching.

| Model (average over 8 languages) | Adj. | Neg. | Num. | Time | All tasks |
| --- | --- | --- | --- | --- | --- |
| Qwen patched | 0.43 | 0.46 | 0.49 | 0.45 | 0.46 |
| Qwen gain | +0.19 | +0.16 | +0.10 | +0.16 | +0.16 |
| Ultravox patched | 0.51 | 0.48 | 0.43 | 0.50 | 0.48 |
| Ultravox gain | +0.06 | +0.07 | +0.08 | +0.07 | +0.07 |

The gains are not spread evenly across languages. Qwen's largest are in Arabic and German (+0.30 and +0.31 on the adjective swap). Its English and Chinese averages move by only +0.10 and +0.08, and end at 0.40 and 0.38, still clearly on the text side.

The paper's introduction says back-patching lifts average audio accuracy "from 0.35 to 0.46". The table's own rows do not give that pair. Qwen goes from 0.30 to 0.46 and Ultravox from 0.41 to 0.48, so the two-model average goes from about 0.36 to 0.47 (my arithmetic). The 0.46 looks like Qwen's endpoint paired with the two-model starting point. The difference is small, but quote the per-model rows.

### Does it break anything when the sources agree?

On aligned prompts, where audio and text say the same thing, accuracy stays high (about 0.92 in Qwen) and the average change is 0.00. That rules out gross damage.

It is a gentle test, though. When the sources agree, the model can answer correctly from the text alone, even if the patched audio states were garbled.

### Why balance is not the same as correctness

Here is the check I would ask for first. In a binary A/B task with shuffled labels, a model that has lost track of the answer scores 0.50. So does a perfectly balanced model. A gain from 0.30 toward 0.50 is consistent with "the audio now gets a fair vote", and also with "the intervention added noise that washes out the text preference".

Two pieces of evidence argue against pure noise. Aligned accuracy does not fall, and some individual cells land above 0.50, such as Ultravox German time swap at 0.67. Neither fully settles it. A clean test would patch in audio states from an unrelated clip and see whether audio accuracy still rises toward 0.50.

## The robustness checks in the appendix

The appendix is where the picture gets more nuanced, and it is worth reading.

**One fixed layer pair.** Instead of tuning per cell, Table 14 applies Qwen's path 31 to 3 everywhere. The text says it still improves average audio accuracy, which is true: the gain is +0.06. But the per-task picture changes sharply.

![Qwen gain from back-patching with a tuned layer pair versus one fixed pair: the number swap turns negative](/imgs/blogs/who-wins-the-conflict-mechanistic-interpretability-of-text-bias-in-audio-llms-4.webp)

The number swap goes from +0.10 to −0.08. Japanese averages −0.07, and English on the number swap drops by 0.16. The patched average falls from 0.46 to 0.37. Much of the headline gain depends on choosing the layer pair for each setting, which a deployed system could not do without labelled conflicts for that setting.

**Natural voice.** Using real recordings in place of synthetic speech (only one conflict direction is available), Qwen's average gain is +0.13 and Ultravox's is +0.02. The authors state this limit plainly.

**Other models and repeats.** SALMONN gains +0.08, Audio Flamingo 3 +0.09, and Qwen3-Omni-30B +0.16 on English only. Applying the patch several times in a row usually adds nothing after the first.

**Norms and attention.** Table 16 shows the L2 norm of audio-token states rising after patching, by +81 on average in Qwen and +11 in Ultravox, and the authors read this as amplification of the acoustic signal. I would not lean on it. In most transformers the residual stream grows in norm with depth, so writing a layer-31 state into layer 3 raises the norm almost by construction. It shows the patch happened, not that the model hears better.

Table 15 reports attention to audio rising on average in both models. The Ultravox average is carried by one row. Its time-swap change is +0.48, while the other three are −0.0004, −0.0002 and +0.0097, which average about +0.003 (my arithmetic). The time-swap row also sits far above the others at baseline, which suggests something different about that measurement that the paper does not discuss.

## What I would take from it, and what would change my mind

### What is strong

- **A clean, symmetric test.** Two conflict directions and two input orders separate a text preference from a recency preference.
- **Interchange, not only overlap.** Swapping sub-circuits is a real causal test.
- **A fix with no training**, with an appendix that prints where it weakens.

### What is weak

- **Suppression is asserted, not isolated**, and equilibrium cannot be told apart from chance.
- **Per-setting tuning** of the layer pair.
- **Large circuits**, 10% to 20% of components.
- **No mismatched-pair control** for the convergence curves.
- **Narrow scope.** Only literal spoken content is tested, not tone, emotion or speaker identity.

### What would change my mind

I would accept the suppression story if two things held. First, patching audio positions with states from an unrelated clip should *not* move audio accuracy toward 0.50. Second, blocking the path from text tokens to audio positions, while leaving the text's own path to the answer intact, should recover the audio. If the first fails, the gain is noise. If the second shows no effect, the two sources are competing at the output and nothing is being suppressed.

### When you would use this

- **Transcripts in the prompt.** Test conflicts in both input orders first. For Qwen2-Audio, placing the audio after the text already removes most of the bias.
- **Labelled conflicts in your language.** Back-patching is worth a sweep.
- **No labelled conflicts.** Expect the fixed-path numbers, not the tuned ones.

An ablation that flips behaviour tells you which parts carry the evidence, not that one part was silencing another. For related methods on finding and pruning circuits, see the posts on [edge pruning](/blog/paper-reading/ai-interpretability/finding-transformer-circuits-with-edge-pruning) and on [how stable circuit analyses are across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale).

## References

- Hyebin Cho, Suho Yoo, Jaehyuk Jang, Changick Kim, Joon Son Chung. *Who Wins the Conflict? Mechanistic Interpretability of Text Bias in Audio LLMs.* EMNLP 2026. [ACL Anthology](https://aclanthology.org/2026.emnlp-main.2099/).
- Jayadev Billa. *When Audio-LLMs Don't Listen: A Cross-Linguistic Study of Modality Arbitration* (the ALME benchmark). arXiv:2602.11488, 2026.
- Michael Hanna, Sandro Pezzelle, Yonatan Belinkov. *Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms.* COLM 2024.
- Yaniv Nikankin, Dana Arad, Yossi Gandelsman, Yonatan Belinkov. *Same Task, Different Circuits: Disentangling Modality-Specific Mechanisms in VLMs.* NeurIPS 2025.
- Eden Biran, Daniela Gottesman, Sohee Yang, Mor Geva, Amir Globerson. *Hopping Too Late: Exploring the Limitations of Large Language Models on Multi-Hop Queries.* EMNLP 2024.
