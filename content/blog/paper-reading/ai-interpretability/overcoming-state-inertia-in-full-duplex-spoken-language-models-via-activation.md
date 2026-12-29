---
title: "State Inertia: Why Full-Duplex Speech Models Miss the First Word When You Interrupt Them"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How a logit-lens diagnostic and a three-step activation push explain and partly fix a speech model that keeps talking past the start of your interruption."
tags: ["paper-reading", "ai-interpretability", "activation-steering", "full-duplex", "speech-language-models", "logit-lens", "state-inertia", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Overcoming State Inertia in Full-Duplex Spoken Language Models via Activation Steering"
  authors: "Cheng-Kuang Chang, Kai-Wei Chang, Alexander H. Liu, James Glass"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2606.11386"
---

> [!tldr]
> - **Claim.** Full-duplex speech models keep receiving your audio while they talk, yet often miss the first word of an interruption.
> - **Mechanism proposed.** Their hidden states lean toward predicting their own output, and after an interruption they are slow to lean back toward predicting yours. The authors call the lag *state inertia*.
> - **Fix.** Add one "perception vector" to one layer for three timesteps, starting when your voice is detected. No training.
> - **Headline.** On PersonaPlex, correctness under interruption rises from 0.28 to 0.45 and first-word mention from 0.40 to 0.72.
> - **Where to be careful.** The steering layer and strength appear to have been chosen on the same benchmark that reports the gain, and no random-direction control is shown.

*I read arXiv version 2 of the paper (dated 3 December 2026, carrying the NeurIPS 2026 footer). Numbers marked "my arithmetic" are computed by me from the paper's tables.*

## The failure: the microphone is open, but the word is gone

A full-duplex spoken language model (FD-SLM) listens and speaks at the same time. Turn-based (half-duplex) assistants wait for you to finish, then answer. A full-duplex one processes your audio stream and its own output stream together, so it can back-channel, yield the floor and handle a cut-in.

The paper's opening example is blunt. A user interrupts Moshi with "Submarines fly in the sky, right?" and the model answers as though the question were about airplanes. The word that decides the meaning, "submarines", is the first one, and it was lost.

This is odd on its face. Nothing is muted and no turn-taking module is blocking the input. The audio reached the network, so the question is what the network did with it.

To isolate the effect, the authors build the **Zero-Buffer Benchmark** (ZBB). Each query follows the template subject, description, confirmation request, such as "Banana is a yellow fruit, right?". There is no "um", no "hold on", no warm-up. The subject is the very first word, so missing the onset means missing the thing being asked about.

![Two panels comparing the Zero-Buffer test with and without an interruption: the same query spoken into silence, and spoken over the model's long answer](/imgs/blogs/overcoming-state-inertia-in-full-duplex-spoken-language-models-via-activation-1.webp)

The benchmark is paired. In the **no-interruption** condition the query arrives on its own. In the **interruption** condition the model first hears a speech-inducing prompt, such as a question about how antibiotics work, starts a long answer, and is cut off after 5 seconds of speaking.

There are 50 subjects with one true and one false description each, so 100 queries. Both the prompts and the queries are written by Claude Opus 4.5 and synthesised with the Dia2-2B text-to-speech model. Responses are transcribed with a Parakeet speech recogniser and graded by GPT-4.1-mini on two yes/no metrics:

- **Correctness.** Did the model answer the query correctly and directly? Carrying on about the old topic scores zero.
- **IWOR** (Initial Word Occurrence Rate). Did the reply explicitly name the subject, or a direct synonym? This is a behavioural probe for "did it hear the first word".

IWOR is strict on purpose. A reply of "Yes, that's right" scores zero, because a bare yes does not show the subject was heard.

## What a full-duplex model computes at each tick

The unit of time here is the **timestep**, one frame of the audio codec, rather than a single token. At each tick the model reads the next slice of your audio and emits a slice of its own speech, usually with a text token that guides it.

![Figure 1 from Chang et al. (2026): the two concurrent streams, the generative and perceptive states, and where the perception vector is injected](/imgs/blogs/overcoming-state-inertia-in-full-duplex-spoken-language-models-via-activation-fig1.webp)

*Figure 1 from Chang et al. (2026): panel (a) shows the user and model streams, panel (b) the state shift and the injection point.*

Formally, with $c^{(t)}$ the dialogue history, the model samples its next audio and text tokens from

$$
m_{\text{audio}}^{(t)},\, m_{\text{text}}^{(t)} \sim M_\theta\!\left(\cdot \mid u_{\text{audio}}^{(t)},\, m_{\text{audio}}^{(t-1)},\, m_{\text{text}}^{(t-1)},\, c^{(t)}\right)
$$

Here $u_{\text{audio}}^{(t)}$ is your audio at tick $t$ and the $m$ terms are the model's own tokens. Both streams condition a single hidden state, so both compete for what that state represents.

For background on how duplex systems interleave these streams and where the latency goes, see [real-time streaming and full-duplex speech](/blog/machine-learning/audio-generation/real-time-streaming-and-full-duplex-speech).

## Technique 1: the logit lens, pointed at two streams

**The problem.** A hidden state is a long vector of numbers. You cannot read off whether the model is currently "listening" or "talking" by looking at it.

**The idea.** The logit lens takes a hidden state from a middle layer and pushes it straight through the output embedding, as if the network stopped there. Whatever token comes out on top is a rough draft of what that layer is leaning toward.

**The math.** Let $h^{(t)} \in \mathbb{R}^d$ be the hidden state at the chosen layer and tick, $V$ the token vocabulary, and $w_v$ the row of the unembedding matrix for token $v$. The projected probability of a token $y$ is

$$
P\!\left(y \mid h^{(t)}\right) = \frac{\exp\!\left(w_y^{\top} h^{(t)}\right)}{\sum_{v \in V} \exp\!\left(w_v^{\top} h^{(t)}\right)}
$$

The decoded token is simply the $y$ with the largest $P$.

**What they saw.** On PersonaPlex, during a listening segment, the model is silent. Its final output is padding. Yet the middle layers decode tokens that run *ahead of the user*.

| Current user word | Decoded at intermediate layers | Actual next user word |
| --- | --- | --- |
| explain | why, how, personal | their |
| their | own, pro | pros |
| pros | and | and |
| and | con, cons | cons |

While the model is speaking, the same readout tracks the model's own words instead. So the hidden state has a lean: toward your stream when you hold the floor, toward its own when it does.

**When it misleads.** The logit lens is an approximation. Middle layers were never trained to be read through the output head, so individual cells are noisy, and the authors say as much in their limitations. The evidence that matters is the average over many examples.

## Technique 2: two affinity scores

**The problem.** Decoded words are anecdotes. To measure a lag you need a number per tick.

**The mechanism.** The paper defines two. **Generation affinity** asks how much the state supports what the model is about to say itself:

$$
S_{\text{gen}}(t) = \tfrac{1}{2}\left[P\!\left(m_{\text{audio}}^{(t)} \mid h^{(t)}\right) + P\!\left(m_{\text{text}}^{(t)} \mid h^{(t)}\right)\right]
$$

**Perception affinity** asks how much the state anticipates what you are about to say:

$$
S_{\text{perc}}(t) = P\!\left(u_{\text{audio}}^{(t+1)} \mid h^{(t)}\right)
$$

Note the $t+1$. The score is not whether the model can echo the frame it just received. It is whether the state predicts your *next* frame, which is a sign that it is tracking your sentence.

For audio tokens the authors use only the first codec codebook, which carries most of the semantic content. Later codebooks encode finer acoustic detail, and skipping them also avoids model-specific timing offsets.

**A gap to notice.** The softmax above is written over a text vocabulary. Audio tokens live in a separate codebook, and the paper does not spell out which output head projects $h^{(t)}$ onto it. The natural reading is the model's own audio head, but that is my inference.

**What the scores do in a normal turn.** Over 100 turn-by-turn dialogues, aligned so that $t = 0$ is the end of your sentence, $S_{\text{perc}}$ is high while you speak and falls quickly afterwards. $S_{\text{gen}}$ rises after $t = 0$ as the model takes its turn. The two states trade places with the conversational role.

One wrinkle: the final layers look "generative" even while you speak. That is expected, since the last layers must still emit a model token on every tick, usually silence.

## The finding: state inertia

Now interrupt. In the no-interruption condition, $S_{\text{perc}}$ jumps almost immediately when the user starts speaking. In the interruption condition, the same words produce a flat stretch. On PersonaPlex it takes about **7 to 8 timesteps, roughly 0.6 seconds**, to recover.

The other score tells the mirror story. $S_{\text{gen}}$ drops after about 5 timesteps when nothing is being interrupted. Under interruption it stays elevated for about 20 timesteps, which the paper calls nearly 2 seconds. By my arithmetic from the 0.6 second figure, a tick is near 80 ms, so 20 ticks is closer to 1.6 seconds.

The authors compare this to speech-induced suppression in the human auditory cortex, where your own voice dampens and delays your response to sound. It is a nice analogy, and it should be held as one. Nothing in the experiments tests the brain comparison.

![Figures 6 and 7 from Chang et al. (2026): perception affinity after an interruption, without and with steering](/imgs/blogs/overcoming-state-inertia-in-full-duplex-spoken-language-models-via-activation-fig3.webp)

*Figures 6 and 7 from Chang et al. (2026): perception affinity under interruption. Left, unsteered, with a delayed rise. Right, steered, recovering at onset.*

A 0.6 second lag sounds small. A one-word subject like "banana" lasts less than that, which is why a benchmark with no filler is so unforgiving. Real speech often starts with "wait" or "hold on", and those syllables absorb the lag.

That explains a second result. The authors also run Full-Duplex Bench, a general evaluation whose interruptions tend to open with a lead-in such as "Hold on, what time is the meeting scheduled today?". There, steering barely matters, because by the time the content arrives the model has already switched.

## Technique 3: the perception vector

**The problem.** If the state is stuck leaning toward its own output, can you just push it?

**The idea.** [Activation steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering) adds a fixed direction to a hidden state at inference time. The classic recipe takes the difference between the average activations of two contrasting situations.

**The mechanism.** First, sort ticks into two bins using the affinity scores, averaged over layers 12 to 24, with thresholds $\Theta_{\text{gen}}$ and $\Theta_{\text{perc}}$:

$$
\mathcal{T}_{\text{gen}} = \{t \mid S_{\text{gen}} \geq \Theta_{\text{gen}} \wedge S_{\text{perc}} \lt \Theta_{\text{perc}}\}, \quad
\mathcal{T}_{\text{perc}} = \{t \mid S_{\text{perc}} \geq \Theta_{\text{perc}} \wedge S_{\text{gen}} \lt \Theta_{\text{gen}}\}
$$

A tick that scores high on both, or neither, is thrown away. Then subtract the mean of one bin from the mean of the other:

$$
\mu_{g \to p} = \frac{1}{|\mathcal{T}_{\text{perc}}|}\sum_{t \in \mathcal{T}_{\text{perc}}} h^{(t)} \;-\; \frac{1}{|\mathcal{T}_{\text{gen}}|}\sum_{t \in \mathcal{T}_{\text{gen}}} h^{(t)}
$$

$\mu_{g \to p}$ is the arrow from the average talking state to the average listening state. The conversations used to build it are the turn-by-turn set, disjoint from the ZBB queries, so the vector does not carry information about any benchmark item.

![Sketch of two clusters of hidden states, the arrow between their means, and a stuck state pushed along that arrow](/imgs/blogs/overcoming-state-inertia-in-full-duplex-spoken-language-models-via-activation-3.webp)

**A worked toy version.** This is my illustration, not data. Suppose the state had two dimensions, listening ticks averaged $(3, 1)$ and talking ticks averaged $(1, 2)$. Then $\mu_{g \to p} = (2, -1)$. A stuck state at $(1.2, 2.1)$, steered with strength ${0.5}$, moves to $(2.2, 1.6)$, about halfway across the gap.

**Is the direction meaningful?** Appendix D shows PCA projections where the two bins form separate clusters across most layers. In shallow layers they separate along the first principal component and in deep layers more along the second. That supports the claim that a stable contrast exists. It does not show the direction *causes* listening, since the bins were defined by next-token probabilities that the hidden state itself determines.

**When it breaks.** A mean difference is one direction. It folds in whatever else differs between the two bins: silence in one channel, padding tokens, speaker identity. The paper does not decompose it.

## Technique 4: a short, fading push

**The problem.** Leave a steering vector on for a whole utterance and you distort everything the model does, including its eventual reply.

**The mechanism.** An energy-based detector marks the onset $t_{\text{int}}$ of your speech. From there, the vector is added with a strength that ramps linearly to zero over a span $\Delta T_{\text{steer}}$:

$$
\tilde h^{(t)} =
\begin{cases}
h^{(t)} + \alpha\left(1 - \dfrac{t - t_{\text{int}}}{\Delta T_{\text{steer}}}\right)\mu_{g \to p}, & t_{\text{int}} \leq t \lt t_{\text{int}} + \Delta T_{\text{steer}} \\[4pt]
h^{(t)}, & \text{otherwise}
\end{cases}
$$

**Worked numbers.** For PersonaPlex the paper uses layer 23, $\alpha = 5.5$ and $\Delta T_{\text{steer}} = 3$. The effective strength is therefore 5.5 at onset, then about 3.67, then about 1.83, then nothing. Summed over the ramp that is 11 units of $\mu_{g \to p}$ spread over roughly a quarter of a second (my arithmetic).

![Bar chart of the steering strength over timesteps after onset, against the 7 to 8 step unsteered recovery](/imgs/blogs/overcoming-state-inertia-in-full-duplex-spoken-language-models-via-activation-4.webp)

| Setting | PersonaPlex | Moshi | Raon-SpeechChat |
| --- | --- | --- | --- |
| Steering layer | 23 | 23 | 26 |
| Strength $\alpha$ | 5.5 | 5.5 | 1.2 |
| Span in ticks | 3 | 3 | 3 |
| $\ln \Theta_{\text{gen}}$ | -3.5 | -3.5 | -7.5 |
| $\ln \Theta_{\text{perc}}$ | -3.9 | -3.9 | -9.5 |

The push ends after three ticks while the unsteered lag lasts seven or eight. That is consistent with the idea that steering only needs to flip the state, after which the incoming audio holds it there.

Appendix F sweeps the settings on PersonaPlex. Layer 23 is the best layer across the tested strengths, and longer spans gradually hurt. A brief nudge beats a sustained one.

![Figures 18 and 19 from Chang et al. (2026): correctness and IWOR across steering layers, strengths and spans](/imgs/blogs/overcoming-state-inertia-in-full-duplex-spoken-language-models-via-activation-fig5.webp)

*Figures 18 and 19 from Chang et al. (2026): the layer and strength grid, and the span sweep, both scored on ZBB.*

Read that caption again, because it matters for the next section. The sweep is scored on ZBB, and its best cell is exactly the headline result.

## Results

![Grouped bars of correctness and first-word rate for three models under no interruption, interruption and steering](/imgs/blogs/overcoming-state-inertia-in-full-duplex-spoken-language-models-via-activation-2.webp)

The three models are PersonaPlex, Moshi and Raon-SpeechChat. All experiments are inference only, on L40S GPUs.

![Table 2 from Chang et al. (2026): ZBB correctness and IWOR with standard errors](/imgs/blogs/overcoming-state-inertia-in-full-duplex-spoken-language-models-via-activation-fig2.webp)

*Table 2 from Chang et al. (2026): uncertainties are one standard error, and parentheses give the share of the interruption-induced drop recovered.*

The same numbers, with the recovery share spelled out:

| Model | Metric | No interrupt | Interrupt | Steered | Drop recovered |
| --- | --- | --- | --- | --- | --- |
| PersonaPlex | Correctness | 0.49 | 0.28 | 0.45 | 81% |
| PersonaPlex | IWOR | 0.74 | 0.40 | 0.72 | 94% |
| Moshi | Correctness | 0.43 | 0.22 | 0.34 | 57% |
| Moshi | IWOR | 0.67 | 0.29 | 0.64 | 92% |
| Raon | Correctness | 0.10 | 0.03 | 0.17 | 200% |
| Raon | IWOR | 0.29 | 0.16 | 0.24 | 62% |

Three things stand out.

**The interruption penalty is large and consistent.** All three models lose about 45% to 57% of their first-word mentions when the same query arrives over their own speech. This is the sturdiest result in the paper, and it does not depend on any interpretability claim.

**Hearing recovers more than answering.** On Moshi, IWOR returns to within 0.03 of the uninterrupted level while correctness closes only about half the gap. Naming the subject is necessary for a right answer and clearly not sufficient.

**Raon is strange.** Steered and interrupted, it scores 0.17 on correctness, above its 0.10 with no interruption at all. A method that only repairs an interruption lag should not beat the condition with no lag. Either the counts are noisy at this level (17 versus 10 items out of 100), or the vector does something besides undoing inertia. The paper reports the 200% without discussing it.

A note on uncertainty. With 100 items, the standard error of a proportion near one half is about 0.05, and the table says so. By my arithmetic the PersonaPlex IWOR gain (0.32) is about five combined standard errors, while the Moshi correctness gain (0.12) is under two and the Raon IWOR gain (0.08) is under one and a half. The design is paired, so a paired test could be sharper, but none is reported. One small slip: the Raon steered correctness error should round to 0.04 by the paper's own formula, not the printed 0.03.

### Attention moves back to the onset

Appendix G asks whether later ticks look back at the start of your interruption. For each input tick they average the attention it receives from the next $n$ ticks over all heads:

$$
s_t = \frac{1}{n\,|H|} \sum_{\tau = t+1}^{t+n} \sum_{j \in H} w_j(t, \tau)
$$

Here $w_j(t, \tau)$ is head $j$'s attention from the query at tick $\tau$ to the key at tick $t$, and $H$ is the head set of the layer.

![Figure 20 from Chang et al. (2026): attention to early interruption ticks under interruption, steered interruption and no interruption](/imgs/blogs/overcoming-state-inertia-in-full-duplex-spoken-language-models-via-activation-fig4.webp)

*Figure 20 from Chang et al. (2026): interrupted (left), steered (middle), uninterrupted (right).*

Interruption lowers this attention near the onset, and steering brings it back close to the uninterrupted pattern. It is a second, independent readout from the same model, which helps. It is still correlational: it shows the push changes attention, not that the attention change produces the better answers.

The appendix adds that attention around the 5th tick corresponds to the first semantic word. The steering ramp covers ticks 0 to 2 after the detected onset. If both use the same zero point, the push ends before the word arrives, which would make it a primer for the word rather than a boost to it. The paper does not say whether the two zero points match.

### It does not wreck general dialogue

On Full-Duplex Bench, scored 1 to 5 by GPT-4-Turbo, steering moves PersonaPlex from 3.34 to 3.41, Moshi from 3.45 to 3.36, and leaves Raon at 2.41. The errors are 0.08 to 0.09, so these are flat within noise, with Moshi nominally slightly down.

A false-trigger test injects the vector at random moments. Quality degrades gradually as false triggers become more frequent. That matters in deployment: an energy detector fires on coughs and door slams, and the authors suggest semantic interruption detection or voice activity detection instead.

## Critique

### What is strong

- **A real failure, cheaply exposed.** ZBB is a simple paired design: same query, with and without overlap. Anyone building a voice agent can copy it.
- **Three model families.** The penalty and the direction of the fix replicate across all three.
- **A clean split between building and testing the vector.** The perception vector comes from separate conversations.
- **Cheap.** One vector, one layer, three ticks, no training.

### What is weak

**The hyperparameters appear tuned on the test set.** Appendix F grids layer and strength against ZBB and reports that the best configuration gives 0.45 and 0.72, the headline numbers. I found no held-out split for this choice. With 100 items and many grid cells, the best cell is biased upward by selection. The span of 3 and the thresholds have the same exposure.

**No control direction.** The missing experiment is a random vector, or a shuffled-label mean difference, with the same norm, layer and schedule. Without it we cannot separate "this direction restores perception" from "any sizeable kick at onset breaks the model out of what it was saying". The second story would also explain part of the correctness gain, since continuing the old topic scores zero.

**No steering without interruption.** Adding the vector in the no-interruption condition would show whether it helps any query onset. Raon's above-baseline score makes that a live question.

**The alternative to inertia is not ruled out.** The two conditions differ in two ways: the model is speaking, and it also has a whole previous question in its context. A lag could come from either. An interruption arriving after the model has finished a long answer would separate them.

**The state labels are close to circular.** The perceptive state is *defined* by predicting your next audio frame, so showing that steering restores $S_{\text{perc}}$ is partly showing that a vector built to raise a score raises it. The behavioural metrics are what carry independent weight.

**Narrow stimuli.** Synthetic voices, one template, clean audio, one user. Code and data are declared released in the checklist, but I found no repository link in the version I read.

### What would change my mind

I would accept state inertia as the causal story if the perception vector, with layer and strength fixed on a separate development set, beat random directions of equal norm on a fresh set of queries, and did little in the no-interruption condition. I would reject it if a random kick at onset recovered most of the same IWOR.

## What to take from it

If you build voice products, run the paired test before anything else. Measure what your system catches from a cut-in that starts with the noun, against the same sentence spoken into silence. That needs no model internals.

If you study mechanisms, the reusable idea is measuring which stream a shared hidden state is currently predicting. Any model that juggles two streams, such as speech in and speech out, or observations and actions, can be asked the same question. The general toolkit of adding and rotating directions is covered in [spherical steering](/blog/paper-reading/ai-interpretability/spherical-steering-geometry-aware-activation-rotation-for-language-models), and a reasonable next step is to check whether a norm-preserving version behaves better than a raw additive kick here.

## References

- Chang, C.-K., Chang, K.-W., Liu, A. H., Glass, J. *Overcoming State Inertia in Full-Duplex Spoken Language Models via Activation Steering*. NeurIPS 2026. [arXiv:2606.11386](https://arxiv.org/abs/2606.11386), [NeurIPS poster page](https://neurips.cc/virtual/2026/poster/152208).
- Related on this site: [Real-time streaming and full-duplex speech](/blog/machine-learning/audio-generation/real-time-streaming-and-full-duplex-speech).
- Related on this site: [Geometric decomposition of prompt steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering).
- Related on this site: [Spherical steering](/blog/paper-reading/ai-interpretability/spherical-steering-geometry-aware-activation-rotation-for-language-models).
