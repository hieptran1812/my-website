---
title: "CoCoEmo: Mixing Emotions in TTS by Adding Direction Vectors to the Speech Language Model"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How CoCoEmo finds where emotion lives in a two-stage TTS model, builds weighted steering vectors for blended and text-contradicting emotions, and what its own tables do and do not support."
tags: ["paper-reading", "interpretability", "activation-steering", "text-to-speech", "emotional-tts", "linear-probing", "cosyvoice", "indextts", "speech-synthesis", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "CoCoEmo: Composable and Controllable Human-Like Emotional TTS via Activation Steering"
  authors: "Siyi Wang, Shihong Tan, Siyi Liu, Hong Jia, Gongping Huang, James Bailey, Ting Dang"
  venue: "ICML 2026"
  url: "https://arxiv.org/abs/2602.03420"
---

> [!tldr]
> - **Claim.** In hybrid TTS (a speech language model followed by a flow-matching decoder), emotional prosody is mostly decided by the language model. Adding difference-of-means vectors to a few of its layers controls emotion, including weighted blends of several emotions, with no retraining.
> - **Why it matters.** Most expressive TTS systems take one emotion label per utterance. A weighted sum of directions gives a continuous mixing knob on an unchanged model.
> - **Most useful result.** On CREMA-D with CosyVoice2, language-model steering keeps speaker similarity near the unsteered value (0.870 at strength 5, against 0.871), while the flow-matching steering baseline falls to 0.807 at its strongest setting.
> - **Where it fails.** The rank agreement with human emotion mixtures is weak in absolute terms (best about 0.40), the gains of steering alone over native emotion controls are often small or negative, and every emotion metric comes from an automatic model.

A speaker says "I'm fine" and their voice says they are not. A speaker says "I'm glad you came, but I wish it weren't so late" and sounds warm and irritated at once. A text-to-speech (TTS) model conditioned on the label "happy" does neither. It is cheerful from the first syllable to the last, whatever the sentence says.

The paper calls these two phenomena mixed emotion and text-emotion mismatch. Its bet is that you do not need a richer label set or more training. You need to reach into the model and push its activations in the right direction, by the right amounts.

I read the full arXiv version 2 (dated June 2026), which carries the ICML 2026 proceedings footer, including all appendices. Every number below comes from that PDF unless I label it as author-computed. The paper lists code at github.com/wsssy/CoCoEmo, which I did not inspect.

## The setup: two stages, one place to push

Modern hybrid TTS works in two stages. First, a speech language model (SLM) reads the text plus a reference condition and emits discrete speech tokens, one at a time, like any autoregressive LLM. Second, a flow-matching decoder turns those tokens into a mel-spectrogram, and a vocoder turns that into a waveform.

In symbols, with $x_i$ the text, $c_{ref}$ the reference condition, $z_i$ the speech tokens and $y_i$ the audio:

$$
z_i = f_{SLM}(x_i, c_{ref}), \qquad m_i = f_{Flow}(z_i, c_{ref}), \qquad y_i = g_{voc}(m_i)
$$

Here $m_i$ is the mel-spectrogram and $g_{voc}$ is the pretrained vocoder. Notice that the reference condition enters twice, once in each stage. That is what makes the first question of the paper well posed: which of the two entries actually carries the emotion?

![Figure 1 from Wang et al. (2026): steering vectors are injected into selected layers of the speech language model, and are built from paired neutral and emotional activations](/imgs/blogs/cocoemo-composable-and-controllable-human-like-emotional-tts-via-activation-stee-fig1.webp)

*Figure 1 of the paper. Left: inference, with the steering vector added inside the language model. Right: how single-emotion and mixed-emotion vectors are built.*

The two backbones are CosyVoice2 (a Qwen2-based decoder, 24 layers, hidden size 896) and IndexTTS2 (a GPT2-style decoder, 24 layers, hidden size 1024). Both use a diffusion-transformer flow-matching stage. For background on the first backbone, this site has a walkthrough of [the CosyVoice series](/blog/machine-learning/text-to-speech/cosyvoice-v1-v3-tokens-flow-matching-streaming).

## Where to steer, part one: the module

### The cross-conditioning trick

Imagine a film with separate script and voice-acting departments, and you want to know which one makes a scene feel angry. Give the angry brief to one department and a neutral brief to the other, then swap.

That is the paper's diagnostic. Let $c^e$ be an emotional reference and $c^n$ a neutral one. The two conditions are:

$$
\text{SLM-driven: } m = f_{Flow}(f_{SLM}(x, c^e),\, c^n), \qquad \text{Flow-driven: } m = f_{Flow}(f_{SLM}(x, c^n),\, c^e)
$$

In the first, only the language model sees the emotion. In the second, only the decoder does. Speaker and script are held fixed within each comparison group. For CosyVoice2, "seeing the emotion" on the decoder side means emotional mel features, reference speech tokens and speaker embedding, so the decoder is not starved of information.

### The metric

For each sample they render four emotions plus neutral and compare the pitch (F0) and energy contours of every pair using the concordance correlation coefficient:

$$
\mathrm{CCC}(a, b) = \frac{2 \rho_{ab}\, \sigma_a \sigma_b}{\sigma_a^2 + \sigma_b^2 + (\mu_a - \mu_b)^2}
$$

Here $a$ and $b$ are two contours, $\mu$ and $\sigma$ are their means and standard deviations, and $\rho_{ab}$ is their Pearson correlation. CCC is 1 only when the two contours coincide, including offset and scale. So **lower CCC means the emotions sound more different**, which is what you want from a module that controls emotion. They also measure the spread of speaking rate across emotions, where higher is more differentiated.

### What happened

| Condition (CosyVoice2, 300 samples) | F0 CCC (lower is better) | Energy CCC (lower is better) | Speaking-rate spread (higher is better) |
| --- | --- | --- | --- |
| SLM-driven | 0.109 | 0.308 | 0.691 |
| Flow-driven | 0.305 | 0.737 | 0.518 |

![Figure 2 from Wang et al. (2026): energy contours diverge by emotion when only the language model sees the emotional reference, and overlap when only the flow decoder does](/imgs/blogs/cocoemo-composable-and-controllable-human-like-emotional-tts-via-activation-stee-fig2.webp)

*Figure 2 of the paper. Top: SLM-driven, the five contours separate in timing and shape. Bottom: flow-driven, they nearly lie on top of one another.*

The gap on energy is large, and the picture matches it. The paper's reading is that the language model decides the prosody and the decoder mostly renders it. That makes sense mechanically: much of the timing is fixed once the token sequence exists, and the decoder has to respect it.

Two caveats. The table's caption says values are mean plus or minus standard deviation, but no standard deviations are printed, so I cannot judge the spread. And the diagnostic is reported for CosyVoice2 only. The abstract's "for the first time" statement about language module versus flow module rests on one backbone for this diagnostic, plus the steering comparisons later.

## Where to steer, part two: layer and operator

### Probing for a readable emotion

Inside a transformer layer there are many places to hook: the attention input, the query, key and value projections, the attention output, the residual stream before and after normalization, the MLP output and the layer output. The paper probes these sites in every layer.

A linear probe is a small classifier that sees one activation vector and guesses the emotion with a single linear map. If it succeeds, the emotion classes are separated by flat boundaries in that space. That is a hint that a single direction can move an activation from one class to another. This is the [linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis) applied to speech.

The activation used is the **last-token** representation, $h_i^{(l,o)}$, for sample $i$ at layer $l$ and operator $o$. The last token has attended to everything before it, so it summarizes the utterance.

![Figure 3 from Wang et al. (2026): linear probe accuracy across layers and operators in CosyVoice2 peaks at mid-to-late layers, with attention outputs on top](/imgs/blogs/cocoemo-composable-and-controllable-human-like-emotional-tts-via-activation-stee-fig3.webp)

*Figure 3 of the paper. Probe accuracy by layer and operator for CosyVoice2.*

In CosyVoice2 the separable band is roughly layers 10 to 17, and attention output is the best operator. In IndexTTS2 the band sits earlier, at layers 5 to 10, and accuracy is already very high in the shallowest layers.

### Readable is not the same as steerable

This is the most interesting part of the paper, and it is mostly in the appendix. A probe tells you the information is there. It does not tell you the model will act on a change to it.

So they also steer one layer at a time and measure the target emotion probability (TEP), the probability an emotion classifier assigns to the intended emotion.

![Figure 9 from Wang et al. (2026): layer-wise target emotion probability in IndexTTS2 is high at layers 0, 6 and 8 and falls sharply after layer 8](/imgs/blogs/cocoemo-composable-and-controllable-human-like-emotional-tts-via-activation-stee-fig5.webp)

*Figure 9 of the paper. Single-layer steering in IndexTTS2 at strength 3.5, averaged over emotions.*

In IndexTTS2 the shallow layers probe extremely well. The authors' explanation for why steering there is unreliable is that IndexTTS2 takes an explicit emotion condition as input, which keeps flowing through later layers and overrides a nudge applied to the last token. They also report that steering at layer 0 badly damages intelligibility. Their conclusion, which I agree with, is that separability is not enough and a site's role in the computation matters too.

For CosyVoice2 the layer-wise TEP peaks at layers 17 and 14, and they report a correlation of 0.5078 between probe accuracy and steering TEP across layers. That is a real association and a loose one.

### Picking how many layers

They rank layers by single-layer steering, try the top 1 to 5, and sweep strength from 0.5 to 7.0. A configuration is allowed only if word error rate (WER) stays within 0.5 of the unsteered model. Among the allowed ones they prefer higher emotion scores and a larger maximum usable strength.

The result is layers 17 and 14 for CosyVoice2, and layers 6, 8 and 1 for IndexTTS2. Two details are worth noting:

- In the selection table, the five-layer CosyVoice2 row has WER 5.76 against a limit of 4.81 (author-computed as 4.31 plus 0.5), yet it sits in the block labelled as WER-constrained.
- For IndexTTS2, the five-layer set scores higher than the chosen three-layer set (TEP 0.527 against 0.483) and passes the WER limit. The three-layer set wins on usable strength (6.0 against 4.0). That is a defensible choice, just not the top score.

The paper says the validation split is used for probe-based site selection. It does not clearly say which split the layer-wise steering sweeps use. If they use test data, the chosen layers are mildly tuned to it.

## How to steer: one vector per emotion

### The difference of means

The intuition: collect recordings of the same speaker saying the same sentence neutrally and angrily. Average the activations of each group. The arrow from the neutral average to the angry average is "angry" in this layer's coordinates, with most of the speaker and wording cancelled out.

$$
v_e^{(l,o)} = \frac{1}{|D^{(e)}|} \sum_{i \in D^{(e)}} h_i^{(l,o)} \;-\; \frac{1}{|D_0^{(e)}|} \sum_{j \in D_0^{(e)}} h_j^{(l,o)}
$$

Here $D^{(e)}$ holds the utterances with emotion $e$ and $D_0^{(e)}$ holds the neutral utterances paired with them by speaker, with matching transcripts where available.

The extraction data comes from ESD, RAVDESS and CREMA-D, three acted corpora where different emotions share the same sentences. Together that is 20,691 utterances, split by speaker into 50% train, 20% validation and 30% test. Only English is used.

### Mixing

For a blend, the paper takes a weighted sum, with weights $p_e$ that add to one:

$$
v_{mix}^{(l,o)} = \sum_{e=1}^{E} p_e \, v_e^{(l,o)}
$$

Here $E$ is the number of emotions. A worked example from the paper: three raters hear a clip, two call it happy and one calls it sad. The weights are two thirds happy and one third sad, and angry gets zero.

![A weighted sum of emotion directions: two thirds of the happy arrow plus one third of the sad arrow, placed head to tail, gives the mixed arrow from neutral](/imgs/blogs/cocoemo-composable-and-controllable-human-like-emotional-tts-via-activation-stee-1.webp)

*Redrawn. The geometry is illustrative; real vectors live in the model's high-dimensional activation space.*

Note what this assumes. The mixed vector is meaningful only if the emotion directions combine roughly additively in their effect on the audio. The probe results do not test that. The mixed-emotion experiments test it indirectly.

### Injection and renormalization

At inference the chosen vector is added at the chosen sites with a strength $\alpha$, then the activation is scaled back to its original length:

$$
\tilde h = h + \alpha\, v, \qquad \tilde h \leftarrow \frac{\lVert h \rVert}{\lVert \tilde h \rVert}\, \tilde h
$$

Here $h$ is the original activation, $v$ is either a single-emotion or a mixed vector, and $\lVert \cdot \rVert$ is the Euclidean length. The appendix says the perturbation is applied only to the last token. The limitations section says the vector is applied uniformly across tokens. My reading is that the last position is steered at every decoding step, but the paper does not spell that out.

The renormalization has a consequence the paper does not discuss. Because the length is restored, adding $\alpha v$ only **rotates** the activation toward $v$, and the rotation saturates. Take a toy case, which is mine and not the paper's: $h = (3, 4)$, length 5, and $v = (1, 0)$.

| Strength | Raw sum | Rescaled to length 5 | Angle to the direction |
| --- | --- | --- | --- |
| 0 | (3, 4) | (3.0, 4.0) | 53 degrees |
| 3 | (6, 4) | (4.2, 2.8) | 34 degrees |
| 6 | (9, 4) | (4.6, 2.0) | 24 degrees |

![Renormalizing turns an additive push into a rotation on a circle: the angle to the steering direction drops from 53 to 34 to 24 degrees](/imgs/blogs/cocoemo-composable-and-controllable-human-like-emotional-tts-via-activation-stee-2.webp)

*Redrawn with toy numbers computed by me.*

The first 3 units of strength buy about 20 degrees and the next 3 buy about 10. This may be why the method tolerates strengths up to 6, although the paper does not test that link. It also means $\alpha$ is not comparable across models or layers unless you know the ratio of vector length to activation length, which I could not find reported. The paper calls the range from 0 to 4.5 stable and says values up to 6.0 may occasionally reduce intelligibility.

## How to score a blend

A single-label classifier cannot say whether a clip is two thirds happy and one third sad. So the paper builds a soft target from multiple raters. With $M$ raters giving one-hot labels $y_{i,m}$ for clip $i$, the target distribution is:

$$
p_i = \frac{1}{M} \sum_{m=1}^{M} y_{i,m}
$$

That distribution is used twice: as the mixing weights for the steering vector, and as the answer the output is graded against.

The evaluation sets are:

- **CREMA-D (in distribution, 772 clips).** Clips where the raters' majority disagrees with the label the actor was asked to perform. These were held out of vector extraction.
- **IEMOCAP (out of distribution, 1,055 clips).** Conversational speech with rater disagreement.
- **IEMOCAP mismatch (2,164 clips).** Clips used to test words and voice pointing to different emotions.

The emotion metrics lean on Emotion2Vec, a pretrained speech emotion model:

On the output audio they measure E-SIM (emotion embedding similarity to the target), TEP, the Spearman rank correlation between the output's emotion ranking and the raters', H-Rate (does the raters' top emotion get the biggest probability rise), S-SIM (speaker similarity to the reference), word error rate (WER), and naturalness on a 1 to 5 scale from 10 to 13 listeners (N-MOS). For all but word error rate, higher is better.

All synthesis uses a **neutral** reference voice, so any emotion in the output comes from the intervention. That is a clean design choice.

## Results: mixed emotion

The first control is a random vector of the same length. Both dominant-emotion steering (only the top rater label) and mixed steering beat it, and mixed beats dominant on E-SIM and TEP for CosyVoice2.

![Figure 4 from Wang et al. (2026): on IEMOCAP, mixed-emotion steering rises with strength on embedding similarity, target probability, rank correlation and hit rate, while the random-noise control stays low](/imgs/blogs/cocoemo-composable-and-controllable-human-like-emotional-tts-via-activation-stee-fig4.webp)

*Figure 4 of the paper: CosyVoice2 on IEMOCAP. Dashed lines are the two instruction baselines.*

The noise curve matters. It does not climb, which shows the effect comes from the direction and not from perturbing the model. In the TEP panel, note that steering alone approaches the descriptive instruction line but does not pass it.

Now the table, restricted to CREMA-D. "Ins1" is a descriptive prompt such as "Say it in a blend of happy, sad, and angry emotions". "Emo V" is IndexTTS2's built-in eight-number emotion vector, set to 0.6 times the rater distribution.

| Backbone and method | E-SIM | TEP | Rank correlation | H-Rate | S-SIM | N-MOS |
| --- | --- | --- | --- | --- | --- | --- |
| CosyVoice2, no steering | 0.743 | 0.065 | n/a | n/a | 0.871 | 4.11 |
| CosyVoice2, Ins1 | 0.761 | 0.200 | 0.111 | 0.694 | 0.853 | 4.11 |
| CosyVoice2, steering at 5 | 0.779 | 0.149 | 0.209 | 0.724 | 0.870 | 3.96 |
| CosyVoice2, Ins1 plus steering at 5 | 0.790 | 0.335 | 0.319 | 0.760 | 0.846 | 3.00 |
| IndexTTS2, Emo V | 0.767 | 0.165 | 0.236 | 0.731 | 0.850 | 4.05 |
| IndexTTS2, steering at 3 | 0.767 | 0.090 | 0.072 | 0.681 | 0.864 | 3.95 |
| IndexTTS2, steering at 5 | 0.782 | 0.140 | 0.240 | 0.734 | 0.863 | 4.13 |
| IndexTTS2, Emo V plus steering at 5 | 0.774 | 0.278 | 0.399 | 0.789 | 0.836 | 4.16 |

**Steering against native control.** On CosyVoice2, steering at strength 5 orders emotions better than the prompt (0.209 against 0.111) but puts less probability on the target (0.149 against 0.200). On IndexTTS2, steering alone at 5 roughly ties the built-in vector on rank correlation and hit rate, and at 3 it is clearly worse. The text says steering "consistently improves" E-SIM, hit rate and rank correlation over no steering and emotion-control baselines. The IndexTTS2 row at strength 3 does not support that against the built-in vector.

**Stacking.** Adding steering on top of the native control is where the largest gains are. Rank correlation goes from 0.111 to 0.319 on CosyVoice2 and from 0.236 to 0.399 on IndexTTS2.

**The bill.** Stacking costs about 0.01 of speaker similarity against the native control alone, and about 0.03 against no steering, and naturalness for CosyVoice2 falls from 4.11 to 3.00. Out of distribution it can be harsher: Ins1 plus steering at 3 scores N-MOS 2.18 on IEMOCAP, against 3.94 unsteered.

A rank correlation of 0.4 is the best number in the table, and it is far from 1. "Quantitative control of proportions" is a fair description of a trend, not of a dial you can trust to two decimal places.

## Results: against steering the decoder instead

The closest prior method, EmoSteer-TTS, steers the flow-matching module. The authors reproduced it on CosyVoice2 with the same extraction data. They also tried steering both modules together.

![Speaker similarity against rank correlation on CREMA-D for flow-only, joint and language-model-only steering](/imgs/blogs/cocoemo-composable-and-controllable-human-like-emotional-tts-via-activation-stee-3.webp)

*Redrawn from Tables 8 and 9 of the paper. Up and to the right is better. Strength units are not comparable across methods.*

This plot is the best evidence for the paper's central claim. As the decoder is pushed harder, emotion ordering tends to improve, unevenly, while the voice drifts: S-SIM falls to 0.807 for EmoSteer at strength 2.0 and to 0.770 for joint steering at 2.5. The language-model points stay at about 0.87.

The emotion-metric margin is much smaller than the word "stronger" in the text suggests. On CREMA-D, rank correlation is 0.209 against 0.193 and hit rate 0.724 against 0.717. On IEMOCAP, hit rate is tied at 0.755. EmoSteer at strength 2.0 has higher E-SIM and TEP on CREMA-D (0.786 and 0.160) than CoCoEmo at 5 (0.779 and 0.149). So the honest summary is **similar emotion control at a much lower cost to voice identity**.

Joint steering adds little. At its worst, strength 2.5 on IEMOCAP, WER jumps to 20.93 from about 6.

## Results: when the words disagree with the voice

For mismatch, the paper scores the text's valence and arousal with a model, takes the audio's valence and arousal from annotations, and bins clips by the distance between them. High mismatch means a distance of at least 0.42 on normalized 0 to 1 axes.

| High mismatch (IEMOCAP) | E-SIM | TEP | S-SIM | WER | N-MOS |
| --- | --- | --- | --- | --- | --- |
| CosyVoice2, no steering | 0.802 | 0.197 | 0.896 | 9.18 | 4.22 |
| CosyVoice2, instruction | 0.843 | 0.436 | 0.887 | 4.01 | 4.23 |
| CosyVoice2, steering at 6 | 0.862 | 0.504 | 0.892 | 8.74 | 4.40 |
| IndexTTS2, emotion vector | 0.872 | 0.667 | 0.877 | 5.75 | 4.05 |
| IndexTTS2, steering at 6 | 0.874 | 0.681 | 0.886 | 6.58 | 4.21 |

At strength 6, steering edges past the native control on emotion for both models. At strength 3 it does not (TEP 0.332 against 0.436 on CosyVoice2). WER is the catch on CosyVoice2: the instruction run transcribes much better (4.01 against 8.74).

In the low and mid mismatch bins, the native control is often ahead on TEP (for instance 0.649 against 0.638 at low mismatch on CosyVoice2). The paper's own appendix says native conditioning is generally sufficient when text and emotion agree.

On the acted in-distribution data, single-emotion steering at strength 6 takes CosyVoice2 from TEP 0.023 to 0.366, above the instruction's 0.278. On IndexTTS2 it reaches 0.433 with S-SIM 0.921, against 0.226 and 0.718 for the built-in vector. That S-SIM gap is large enough that I would want to hear the samples before trusting it.

## Critique

**What is strong.** The cross-conditioning diagnostic is simple, causal and cheap. The controls are sensible (random vector, dominant-only vector, neutral reference), and the unflattering numbers are printed where you can check them.

**What is weak.**

- I found no confidence intervals, seeds or significance tests for margins such as 0.209 against 0.193.
- The same emotion model, Emotion2Vec, provides E-SIM, TEP and the ranking used for rank correlation and hit rate. No listening test asks humans whether they hear the blend. The authors list this as a limitation.
- The mixed target is built from rater disagreement. Disagreement can mean a genuinely blended emotion, or an ambiguous clip, and the evaluation cannot tell them apart.
- Additivity is never tested directly. An experiment sweeping the happy-to-sad weight from 0 to 1 on fixed text, and checking that the classifier's probabilities move monotonically, would show whether the dial behaves like a dial.
- Vectors are applied uniformly over the utterance, so the method cannot say "warm in the first clause, irritated in the second", which was one of the motivating examples.

**What would change my mind.** I currently believe the narrow claim: in these two models, emotion steering belongs in the language model, mainly because it preserves speaker identity. I would upgrade to believing in proportional mixing if a blind listening test on a weight sweep showed listeners' ratings tracking the weights. I would downgrade the module claim if the cross-conditioning gap vanished on a third backbone whose decoder predicts its own durations.

## Practical takeaways

Give the condition to one stage at a time before choosing where to steer, treat a probe as a shortlist to be confirmed by steering, and try stacking on a native emotion control before replacing it. The authors also note that stronger emotional control can make impersonation more persuasive, and recommend consent, disclosure and provenance measures.

## References

- Siyi Wang, Shihong Tan, Siyi Liu, Hong Jia, Gongping Huang, James Bailey, Ting Dang. "CoCoEmo: Composable and Controllable Human-Like Emotional TTS via Activation Steering." ICML 2026. [arXiv:2602.03420](https://arxiv.org/abs/2602.03420)
- [ICML 2026 poster page](https://icml.cc/virtual/2026/poster/60804)
- [The Linear Representation Hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis)
- [Prosody, Emotion, and Expressive Speech](/blog/machine-learning/audio-generation/prosody-emotion-and-expressive-speech)
- [Empathy Is Steerable but Multi-Axial](/blog/paper-reading/ai-interpretability/empathy-is-steerable-but-multi-axial-mechanism-geometry-and-persona-effects-in-l), a text-model case where three related steering directions refuse to stay independent
