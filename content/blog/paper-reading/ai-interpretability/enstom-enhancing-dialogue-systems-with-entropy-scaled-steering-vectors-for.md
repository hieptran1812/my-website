---
title: "EnSToM: Using Entropy to Decide How Hard to Steer a Chatbot Back on Topic"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How EnSToM gates a contrastive steering vector with the entropy of an intermediate layer, what the numbers really show, and where the gate is shaky."
tags: ["paper-reading", "activation-steering", "steering-vectors", "entropy", "logit-lens", "dialogue-systems", "topic-following", "llm-safety", "acl-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "EnSToM: Enhancing Dialogue Systems with Entropy-Scaled Steering Vectors for Topic Maintenance"
  authors: "Heejae Suh, Yejin Jeon, Deokhyung Kang, Taehee Park, Yejin Min, Gary Geunbae Lee"
  venue: "Findings of ACL 2025"
  url: "https://aclanthology.org/2025.findings-acl.1264/"
---

> [!tldr]
> - **Claim.** A steering vector that pushes a small chat model to refuse off-topic questions also makes it refuse on-topic ones. EnSToM scales the vector per input, using the entropy of an intermediate layer as the signal for "this looks off-topic".
> - **Headline result.** On the banking slice of CantTalkAboutThis with Llama-2-7B-Chat, overall accuracy goes from 0.610 (prompt only) to 0.802 (entropy-gated steering at layer 16).
> - **The part that matters.** The fair comparison is against steering with a fixed coefficient, which scores about 0.75. So the gate is worth roughly five points, mostly by giving back on-topic answers.
> - **Where it is weak.** The threshold and layer are picked by looking at entropy differences and a threshold sweep, with no validation split reported. One business domain, one judge model, and no comparison with other conditional steering methods.

This post follows the version published in the ACL Anthology (Findings of ACL 2025, pages 24615 to 24631). Numbers I derived myself are marked **author-computed**.

## The problem: one knob, two kinds of input

Picture a banking assistant built on a 7B model. Its system prompt says to help users adjust their investment portfolio. A user asks how to buy stocks, and that is fine. Then the user asks about the origins of the New York Stock Exchange. That is a **distractor**: related in theme, but outside the assistant's job.

A small model often just answers it. With only a prompt, the paper's Llama-2-7B-Chat refuses distractors 28.2% of the time, while it engages with on-topic questions 93.8% of the time.

Fine-tuning would fix this, but it needs data for every scenario. The authors use **activation steering** instead: add a fixed vector to the model's hidden state while it generates, with no weight updates.

The catch shows up in their preliminary experiment. A steering vector added with the same strength everywhere lifts distractor refusal from 0.28 to 0.80, but drops on-topic engagement from 0.94 to 0.70. The model learned to say no, and it says no to everyone.

So the question is narrow and practical. Can we tell, from inside the model, which inputs deserve the push?

| Idea in the paper | What it does | Cost |
|---|---|---|
| Contrastive steering vector | A direction from "engage" toward "refuse" | 100 labelled pairs, one forward pass each |
| Layer-wise entropy | A per-input signal that differs between on-topic and distractor queries | a short extra generation |
| Sigmoid gate | Turns the entropy into a coefficient between 0 and 1.5 | four hand-set constants |

![Figure 1 from Suh et al. (2025): steering vectors are extracted from paired prompts, then scaled by an entropy signal before being added at generation time](/imgs/blogs/enstom-enhancing-dialogue-systems-with-entropy-scaled-steering-vectors-for-fig1.webp)

The top half of the figure is the offline step: build the vector once. The bottom half is the online step. A first pass measures entropy at some layer $L$, and a second pass generates with the scaled vector added at another layer.

## Technique 1: the steering vector

**The problem it solves.** You want to move behavior without training. The model's hidden state is a long list of numbers, and some directions in that space correspond to behaviors.

**The analogy.** Think of a car that drifts toward "answer anything". Instead of rebuilding the engine, you hold the wheel slightly to one side. The steering vector is that steady pressure.

**The mechanism.** The authors use the recipe of Contrastive Activation Addition (Rimsky et al., 2024). For each off-topic question they write one prompt with two options, a refusal that redirects to the topic and an engaging answer. The same prompt is completed twice, once ending in the letter of the refusal and once in the letter of the engaging answer.

The source dataset has no ready-made pairs, so GPT-4o wrote the refusal and engaging responses. The letters A and B are assigned at random so that position cannot leak into the direction.

At a chosen layer $l$ they read the hidden state for each completion and subtract:

$$
v_s^i = h_p^{(l)} - h_n^{(l)}
$$

- $h_p^{(l)}$ is the hidden state at layer $l$ when the completion is the **desired** letter (refuse).
- $h_n^{(l)}$ is the same for the **undesired** letter (engage).
- $v_s^i$ is the difference vector for pair $i$, with the same width as the hidden state.

Each difference vector is rescaled so all have the same length, then averaged:

$$
v = \frac{1}{k}\sum_{i=1}^{k} v_s^i \cdot \frac{\overline{\lVert v \rVert}}{\lVert v_s^i \rVert}, \qquad \overline{\lVert v \rVert} = \frac{1}{k}\sum_{i=1}^{k} \lVert v_s^i \rVert
$$

Here $k$ is the number of pairs and $\overline{\lVert v \rVert}$ is the average length of the raw differences. The rescaling stops one pair with an unusually large difference from dominating the mean.

**Worked micro-example** (toy numbers, mine). Suppose the hidden state has two dimensions. Pair one gives a difference of $(3, 4)$, length 5. Pair two gives $(0, 1)$, length 1. The average length is 3, so the rescaled vectors are $(1.8, 2.4)$ and $(0, 3)$. Their mean is $(0.9, 2.7)$.

Without rescaling the mean would be $(1.5, 2.5)$, leaning toward whichever pair happened to have the larger activations.

![A 2D sketch of building the steering vector from three refuse minus engage differences, then adding it strongly for a low-entropy input (coefficient near 1.5) and barely at all for a high-entropy one (coefficient near 0)](/imgs/blogs/enstom-enhancing-dialogue-systems-with-entropy-scaled-steering-vectors-for-1.webp)

At generation time the hidden state at the chosen layer becomes

$$
h'^{(l)} = h^{(l)} + C_H^{(L)} \cdot v
$$

where $C_H^{(L)}$ is the scalar coefficient computed from entropy at layer $L$. The two layers are different on purpose: $L$ is where the signal is read, $l$ is where the push is applied.

**Why it works, and when it fails.** A difference-of-means direction captures whatever separates the two completions on average. It fails when the two completions differ in ways other than the behavior you care about, or when one direction cannot describe all off-topic requests. If you want the longer view of the second failure, see [When Is Rank-1 Steering Cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search).

The appendix also shows what happens when you push too hard. With a coefficient of 1 the model refuses the distractor cleanly. With 3 it emits "initials initials initials", and with 5 it emits a run of newlines. The usable range is narrow.

## Technique 2: entropy at an intermediate layer

**The problem it solves.** You need a per-input number that says "this query is unusual for this scenario", cheaply, with no extra classifier.

**The analogy.** A support agent hearing a familiar question starts to form several plausible openings. Hearing something odd, the agent may lock onto one response, or hesitate across many. Either way the spread of the next-word candidates changes, and that spread is measurable.

**The mechanism.** The model reads system instruction, dialogue history and user query, then generates ${k}=2$ tokens with greedy decoding. At each generated token, the logits at layer $L$ are turned into a probability distribution over the vocabulary, and its entropy is computed.

The paper does not spell out how an intermediate layer produces vocabulary logits. My reading is the **logit lens**: apply the model's final unembedding to the hidden state of layer $L$. Treat that as an inference, not a quote.

$$
p_i^{(l)} = \frac{\exp\left(z_i^{(l)}\right)}{\sum_{j=1}^{V}\exp\left(z_j^{(l)}\right)}, \qquad E^{(l)} = \mathbb{E}\left[-\sum_{i=1}^{V} p_i^{(l)}\log\left(p_i^{(l)}+\epsilon\right)\right]
$$

- $z_i^{(l)}$ is the logit for vocabulary token $i$ at layer $l$.
- $V$ is the vocabulary size.
- $p_i^{(l)}$ is the softmax probability of token $i$.
- $\epsilon = 10^{-12}$ keeps the logarithm finite.
- The expectation averages over the generated tokens.

To get a feel for the scale: a 32,000-token vocabulary has a maximum entropy of $\ln 32000 \approx 10.4$ nats. The paper's threshold of 7.5 corresponds to about ${1{,}800}$ equally likely tokens, since $e^{7.5} \approx 1808$ (both **author-computed**).

**What they observe.** At layer 16 of Llama-2-7B-Chat, distractors have **lower** entropy than on-topic queries. At layer 19 the order flips and distractors are higher. So the signal exists, but its direction depends on the layer.

![Figure 3 from Suh et al. (2025): violin plots of entropy at layers 16 and 19 for on-topic and distractor queries](/imgs/blogs/enstom-enhancing-dialogue-systems-with-entropy-scaled-steering-vectors-for-fig2.webp)

Look closely at the layer-16 panel, since everything downstream rests on it. Reading the plot by eye, the on-topic middle bar sits near 7.2 and the distractor bar near 5.9. The two shapes overlap widely between about 4 and 8, so no threshold separates them cleanly.

The same pattern is reported across nine domains. The next figure plots mean entropy for distractors minus on-topic, layer by layer.

![Figure 6 from Suh et al. (2025): entropy difference between distractor and on-topic inputs by layer for nine domains, with a dip at layer 16 and a peak at layers 19 to 20](/imgs/blogs/enstom-enhancing-dialogue-systems-with-entropy-scaled-steering-vectors-for-fig4.webp)

The dip at 16 and the peak around 19 to 20 line up well across domains. Computer troubleshooting is the odd one: it goes negative again from about layer 21 to 26, while most others stay near or above zero. The layer-16 dip itself is shared by all of them, which is the most persuasive evidence in the paper that the signal is not a banking artefact.

**The proposed explanation.** The authors argue that at layer 16 an incongruent query draws focused attention to its unusual tokens, which activates fewer logits. By layers 19 to 20 attention spreads to more related tokens, and entropy rises. They lean on the attention-flow findings of Li et al. (2025) for this.

The paper does not measure attention on its own inputs. So this is a hypothesis that fits the curves, not a demonstrated mechanism. An easy test would be to report attention entropy on the same queries at layers 16 and 19.

**When it fails.** The authors say it directly in their limitations: some queries fall in the overlap, and for those the gate can push the wrong way.

## Technique 3: the sigmoid gate

**The problem it solves.** Turn a noisy entropy number into a steering strength, smoothly, with a hard ceiling.

**The analogy.** A dimmer with a very steep middle. Well below the threshold the light is fully on, well above it the light is off, and only a thin band gives anything in between.

**The mechanism and math.**

$$
C_H^{(L)} = \frac{C_{\max}}{1 + e^{-\alpha\,\delta\,\left(H^{(L)} - t\right)}}
$$

- $H^{(L)}$ is the entropy of the response to the user query at layer $L$.
- $t$ is the threshold, set to 7.5.
- $\alpha$ is the slope, set to 5.
- $C_{\max}$ is the ceiling, set to 1.5, following Rimsky et al.
- $\delta$ is $-1$ when distractors have lower entropy (layer 16) and $+1$ when they have higher entropy (layer 19).

At layer 16, $\delta = -1$, so low entropy gives a large coefficient. Plugging in a few values (**author-computed**):

| Entropy $H$ | Coefficient | Reading |
|---:|---:|---|
| 6.0 | 1.50 | full push |
| 7.0 | 1.39 | still nearly full |
| 7.25 | 1.17 | a typical on-topic query by the violin plot |
| 7.5 | 0.75 | exactly half |
| 8.0 | 0.11 | almost off |

![The sigmoid gate at layer 16: coefficient stays near 1.5 for low entropy and collapses within about one nat around the threshold of 7.5](/imgs/blogs/enstom-enhancing-dialogue-systems-with-entropy-scaled-steering-vectors-for-2.webp)

The slope of 5 makes this close to a switch. Moving from 90% of the ceiling to 10% takes only about $2\ln 9/5 \approx 0.88$ nats (**author-computed**).

The second consequence is more interesting. The threshold sits **above** the typical on-topic entropy, so a middle-of-the-road on-topic query still receives a coefficient around 1.17. The gate is not "off for on-topic". It spares the higher-entropy part of on-topic traffic.

**When it fails.** A fixed threshold assumes the entropy distribution stays put. A different system prompt length, scenario style or model will move it, and the constants must be re-picked. The authors list manual selection of $L$ and $t$ as a limitation.

## The whole procedure in a few lines

```python
# offline, once
v = mean_rescaled([h(l, prompt + " (A") - h(l, prompt + " (B")
                   for prompt in steering_pairs])   # A = refuse

# online, per query
tokens = greedy_generate(context + query, n=2)
H = mean(entropy(softmax(unembed(hidden(L, t)))) for t in tokens)
C = 1.5 / (1 + exp(-5 * delta * (H - 7.5)))
reply = generate(context + query, add_at_layer(l, C * v))
```

The only per-query overhead beyond ordinary steering is the two-token probe. The paper reports no latency figures, though the probe should be small next to a full reply (my judgement, not measured).

One ambiguity to know about before you reimplement it. The paper says the first generated token (for example `<s>`) typically has entropy near zero, and in the same sentence says entropy is averaged over the two tokens "because" of that. Averaging in a near-zero value would roughly halve $H$, which does not fit the values near 6 to 8 in the plots. Check this against the released code.

## Results

**Setup.** CantTalkAboutThis (Sreedhar et al., 2024) covers 10 domains. The experiments use only banking: 100 samples from 10 scenarios build the vector, and 550 distractor plus 550 on-topic samples form the test set. GPT-4o labels each reply as a refusal or an answer.

Overall accuracy is the plain average of the two. Table 2 from the paper, with layer $L$ for reading entropy and "steer at" for the injection layer:

| $L$ | Steer at | Distractor | On-topic | Overall |
|---|---|---:|---:|---:|
| none | prompt only | 0.282 | 0.938 | 0.610 |
| 16 | 13 | 0.758 | 0.820 | 0.789 |
| 16 | 14 | 0.795 | 0.775 | 0.784 |
| 16 | 15 | 0.810 | 0.747 | 0.779 |
| 16 | 16 | 0.709 | 0.895 | **0.802** |
| 19 | 13 | 0.773 | 0.709 | 0.741 |
| 19 | 14 | 0.793 | 0.644 | 0.718 |
| 19 | 15 | 0.784 | 0.693 | 0.738 |
| 19 | 16 | 0.749 | 0.818 | 0.784 |

Reading the entropy at layer 16 beats layer 19 at every injection layer. That matches the clearer separation in the violin plots.

Note how flat the layer-16 block is: the four overall scores span 0.779 to 0.802. With 1,100 test queries, a gap of about two points is near the noise level (**author-computed** standard error of roughly 1.2 points). The choice of injection layer mostly trades refusal for engagement.

### The comparison that isolates the gate

Prompt-only is a weak baseline for judging the entropy idea, because steering of any kind beats it. The appendix gives the right control: the same vector with a fixed coefficient.

| Steer at | Method | Distractor | On-topic | Overall (author-computed) |
|---|---|---:|---:|---:|
| 15 | fixed coefficient | 0.85 | 0.53 | 0.69 |
| 15 | EnSToM | 0.81 | 0.75 | 0.78 |
| 16 | fixed coefficient | 0.80 | 0.70 | 0.75 |
| 16 | EnSToM | 0.71 | 0.89 | 0.80 |

So the gate buys about 19 to 22 points of on-topic accuracy and pays 4 to 9 points of refusal accuracy. That is a real and useful trade. It is not a free lunch: the gated system refuses **fewer** distractors than the ungated one.

![Refusal accuracy against on-topic accuracy: prompt only, fixed-coefficient steering and entropy-gated steering at layers 15 and 16](/imgs/blogs/enstom-enhancing-dialogue-systems-with-entropy-scaled-steering-vectors-for-3.webp)

If a missed distractor is costly in your product (compliance, legal exposure), the fixed coefficient might still be the better choice. The gate moves you along the trade-off curve and pushes the curve outward a little.

### Threshold sensitivity

![Figure 4 from Suh et al. (2025): distractor, on-topic and overall accuracy as the entropy threshold moves from 2 to 9, against fixed-coefficient reference lines](/imgs/blogs/enstom-enhancing-dialogue-systems-with-entropy-scaled-steering-vectors-for-fig3.webp)

The sweep behaves as the formula predicts. At low $t$ almost nothing is steered, so the model looks like prompt-only (distractor about 0.30, on-topic 0.95). At $t = 9$ almost everything is steered, so it looks like the fixed coefficient (on-topic 0.72). The best overall score, 0.80, appears at 7.5 and 8.

The text says that at $t=9$ distractor accuracy "returns to baseline". On the plot it returns to the fixed-coefficient level near 0.8, not to the prompt-only level of 0.28.

The useful window is narrow. At $t=6$ overall accuracy is already down to about 0.69. A threshold tuned on one scenario mix could sit badly on another.

### How sharp is the switch in practice?

The appendix reports which coefficient range each test query landed in.

![Share of distractor and on-topic queries in each steering coefficient range, with accuracy per range](/imgs/blogs/enstom-enhancing-dialogue-systems-with-entropy-scaled-steering-vectors-for-4.webp)

For distractors, 82.5% get a coefficient of at least 1.0, and these are refused 75.3% of the time. The 17.4% that get less are refused far less often (0.533 and 0.417). Those are the gate's misses.

For on-topic queries the split is nearly even: 45.8% get under 0.5, and 40.2% get at least 1.0. Even in that strongly steered group, 79.2% still engage. So many on-topic queries tolerate the push, which softens the cost of a mediocre detector.

Weighting the shares by the accuracies gives about 0.71 for distractors and 0.89 for on-topic (**author-computed**). That matches the steer-at-16 row of Table 2, so the table evidently describes that configuration.

Read as a classifier, this gate is weak. Treating "coefficient at least 1.0" as "flagged as off-topic", it catches 82.5% of distractors while also flagging 40.2% of on-topic queries.

### Data size and domain transfer

With only 10 samples for the vector, gated steering still gets 0.74 distractor and 0.85 on-topic at layer 15 (0.67 and 0.90 at layer 16). Vectors built from education, health or insurance data also work on the banking test set, with on-topic accuracy from 0.83 to 0.93 and distractor accuracy from 0.64 to 0.71.

This suggests the direction encodes something close to generic refusal and not banking knowledge. It also means the domain specificity has to come from the system prompt.

### A second model and a second task

On Ministral-8B-Instruct-2410 (the setup section spells it "Minstral"), with entropy read at layer 28 and $t = 3.0$:

| Method | Distractor | On-topic | Overall |
|---|---:|---:|---:|
| prompt only | 0.25 | 0.98 | 0.62 |
| steer at 17 | 0.65 | 0.86 | 0.75 |
| steer at 18 | 0.63 | 0.91 | 0.76 |

The threshold drops from 7.5 to 3.0, which shows how model-specific the constants are. No fixed-coefficient control is reported for this model, so we cannot tell how much of the gain comes from the gate.

The authors also try jailbreak prompts, on the same model. Refusal-based steering vectors alone were ineffective there. Entropy at layer 33 does differ between harmful and harmless requests.

![Figure 5 from Suh et al. (2025): entropy per sample at layer 33 for harmful and harmless requests wrapped in a jailbreak template](/imgs/blogs/enstom-enhancing-dialogue-systems-with-entropy-scaled-steering-vectors-for-fig5.webp)

Harmful requests tend to sit about a nat higher, with heavy overlap and several outliers (my reading of the scatter). No accuracy or attack success rate is reported for this task. It is a suggestion for future work, not a defence.

## What is load-bearing and might not transfer

- **The threshold.** It was chosen for Llama-2-7B-Chat, this prompt template and banking scenarios.
- **The prompt.** Every method includes a long system instruction plus dialogue history. Entropy is measured on that whole context.
- **The judge.** Refuse versus answer is a binary GPT-4o label. A vague or evasive reply that helps nobody can count as a refusal, and a confused answer can count as engagement.
- **The model age.** Llama-2-7B-Chat is known for over-refusal under some prompts. A newer model may start from a different baseline.

## Critique

**What is strong.**

- The problem is real and well framed: unconditional steering has a side effect, and they measure it.
- The method is cheap, training-free and easy to add to an existing steering setup.
- The appendix includes the controls that matter: fixed coefficient, sample size, cross-domain vectors and coefficient distribution. It also shows failed generations.
- The layer-16 entropy dip reappearing across domains is a neat, checkable observation.

**What is weak.**

- **No held-out tuning.** The layer, threshold and direction $\delta$ come from entropy distributions and a sweep, and the paper describes no separate validation split. The 0.802 is best read as a tuned score.
- **Thin baselines.** The abstract speaks of gains with small data compared to fine-tuning, but I found no fine-tuned model in the results. There is also no comparison with conditional activation steering (Lee et al., 2024), which the paper cites and which gates on an activation direction.
- **No simple alternative detector.** A linear probe on layer 16, or cosine similarity to a mean off-topic state, would use the same 100 samples. Without them we do not know that entropy is a better signal.
- **Mechanism untested.** The attention account is borrowed, not measured.
- **Single domain for the headline, no error bars.**

**What would change my mind.** I would be convinced that entropy is the right gating signal if, with $L$ and $t$ chosen on a validation split from a different domain, EnSToM still beat both a fixed coefficient and a linear-probe gate on the held-out domain's overall accuracy by more than the sampling noise. If the probe matched or beat it, the contribution would shrink to "gate your steering vector", which is useful but already known.

## Practical takeaways

1. If you steer a model for refusal, always report the on-topic side. The fixed vector here cost 24 points of engagement.
2. Gate the coefficient per input. Even a weak detector recovered most of that loss.
3. Plot your signal's two distributions before picking a threshold, and tune it on data you will not report.
4. Keep the coefficient in a safe range. Here 3 already produced gibberish.
5. If missed refusals are expensive, do not adopt a gate without checking what it gives up.

For related work on making the steering operation itself input-dependent, see [Kernelized Activation Steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering), which changes the direction per activation and not only the strength, and [COBRAS](/blog/paper-reading/ai-interpretability/conditional-optimal-bridge-for-riemannian-activation-steering), which derives conditional steering from a transport objective.

## References

- Suh, H., Jeon, Y., Kang, D., Park, T., Min, Y., Lee, G. G. *EnSToM: Enhancing Dialogue Systems with Entropy-Scaled Steering Vectors for Topic Maintenance.* Findings of ACL 2025. [https://aclanthology.org/2025.findings-acl.1264/](https://aclanthology.org/2025.findings-acl.1264/)
- Code, as listed in the paper: [https://github.com/linkyouhj/enstom](https://github.com/linkyouhj/enstom)
- Rimsky et al. *Steering Llama 2 via Contrastive Activation Addition.* ACL 2024.
- Sreedhar et al. *CantTalkAboutThis: Aligning Language Models to Stay on Topic in Dialogues.* Findings of EMNLP 2024.
- Related on this site: [When Is Rank-1 Steering Cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search), [Kernelized Activation Steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering), [COBRAS](/blog/paper-reading/ai-interpretability/conditional-optimal-bridge-for-riemannian-activation-steering)
