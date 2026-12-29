---
title: "Mechanistic Interpretability of Emotion Inference: Where LLMs Decide How a Story Should Feel"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How probing, activation patching and appraisal-vector steering locate emotion inference in the middle layers of ten open LLMs, and what those tests can and cannot show."
tags: ["paper-reading", "interpretability", "mechanistic-interpretability", "activation-patching", "linear-probes", "steering-vectors", "emotion", "appraisal-theory", "acl-2025-findings"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Mechanistic Interpretability of Emotion Inference in Large Language Models"
  authors: "Ala N. Tak, Amin Banayeeanzade, Anahita Bolourani, Mina Kian, Robin Jia, Jonathan Gratch"
  venue: "Findings of ACL 2025"
  url: "https://aclanthology.org/2025.findings-acl.679/"
---

> [!tldr]
> - **Claim.** When an LLM reads a short personal story and names the emotion, the decision is made by a small band of middle layers, mostly through multi-head self-attention writing into the last token. The paper finds this pattern in ten instruction-tuned models from 1B to 14B parameters.
> - **Evidence.** Linear probes, activation patching, zero and random knockouts, attention inspection, and a control task that needs no emotion at all.
> - **Most striking result.** Directions fitted to psychological "appraisals" (how pleasant was it, who caused it) can be added to a middle-layer hidden state, and the predicted emotion moves the way appraisal theory says it should.
> - **Where it is weak.** The mechanistic analysis keeps only examples the model already gets right, the causal story rests on 3 to 5 layer windows, and the steering results are read from distribution plots rather than scored against a stated target.

This post uses the ACL Anthology version of the paper (Findings of ACL 2025, pages 13090 to 13120). The authors' code is at [github.com/aminbana/emo-llm](https://github.com/aminbana/emo-llm).

## The question: where does a feeling get decided?

Give a model the sentence "My dog died last week" and ask for the emotion, and it answers "sadness". Behavioural studies have measured how often it gets this right. They say little about *how* the answer is produced.

The authors borrow a method from cognitive neuroscience called functional localization. You find the region that is active for a task, then you turn it up or down and watch behaviour change. In a transformer, the "regions" are layers and the sublayers inside them.

There are two sublayers per layer, so it helps to name them once. The **multi-head self-attention** (MHSA) block lets the current token pull information from earlier tokens. The **feed-forward network** (FFN) block then transforms each token on its own.

$$
\mathbf{a}^{(l)}_t = \mathrm{MHSA}\big(\mathbf{h}^{(l-1)}_{1:t}\big), \quad
\mathbf{m}^{(l)}_t = \mathrm{FFN}\big(\mathbf{h}^{(l-1)}_t + \mathbf{a}^{(l)}_t\big), \quad
\mathbf{h}^{(l)}_t = \mathbf{h}^{(l-1)}_t + \mathbf{a}^{(l)}_t + \mathbf{m}^{(l)}_t
$$

Here $l$ is the layer index, $t$ is the token position, and $\mathbf{h}^{(l)}_t \in \mathbb{R}^d$ is the running hidden state (the residual stream) of width $d$. The paper studies all three vectors, $\mathbf{a}$, $\mathbf{m}$ and $\mathbf{h}$, at the last token, because that token is the one that predicts the next word.

![Every test on Llama 3.2 1B, laid out on one layer axis, points at the middle band](/imgs/blogs/mechanistic-interpretability-of-emotion-inference-in-large-language-models-1.webp)

The figure above is a map of the whole paper for the smallest model, Llama 3.2 1B, which has 16 layers. Each lane is one test. The mechanism tests line up around layers 9 to 11, while the control task sits at the end. Bar heights are a sketch rather than measurements, and the control lane is drawn at layers 15 and 16 although the paper only says "final layers".

## The setup: stories, labels and a filter

The data is crowd-enVENT, 6,800 short emotional vignettes written by people who also reported their own emotion from a list of 13. Each story also carries 23 self-rated appraisal variables, such as pleasantness, self-agency, other-agency and suddenness. Those extra ratings are what make the second half of the paper possible.

The task is framed as next-token prediction. A two-shot prompt shows two solved examples, then the query, then "Answer:". The model's logits are restricted to the 13 emotion words, so the output is always one of them.

The ten models are Llama 3.2 1B and Llama 3.1 8B, Gemma 2 2B and 9B, OLMo 2 7B and 13B, Phi 3.5 mini and Phi 3 medium, Ministral 8B and Mistral 12B Nemo. Scoring against self-reports is hard even for people: third-person human annotators reach about 50% on this dataset, against a chance level near 7%. The authors report that restricted-logit accuracy is roughly 40% or higher.

Then comes a design choice that matters for everything that follows. All interpretability experiments use **only the correctly classified examples**, which still leaves at least 2,700 samples per model. That keeps the analysis on cases where the model is doing the task, and it also filters out ambiguous stories. We will come back to this.

## Technique 1: linear probing

### The problem

We want to know at which depth the emotion can be read off the network's activations. Looking at thousands of numbers directly tells you nothing.

### The idea

A probe is a deliberately weak classifier trained on frozen activations. Think of it as a thermometer pushed into one layer: if a plain linear readout can find the emotion there, the information is laid out in an easy-to-use form.

$$
\hat{\mathbf{y}} = \mathbf{W}^\top \mathbf{x} + \mathbf{b}
$$

The input $\mathbf{x} \in \mathbb{R}^d$ is one activation vector ($\mathbf{a}$, $\mathbf{m}$ or $\mathbf{h}$ at some layer, last token). The weight matrix $\mathbf{W} \in \mathbb{R}^{d \times C}$ has one column per emotion class, $\mathbf{b} \in \mathbb{R}^C$ is a bias, and $C = 13$. A separate probe is trained for every location and layer and scored on held-out data.

As a tiny example, suppose $d = 2$ and there are two classes with columns $\mathbf{w}_{\text{joy}} = (1, 0)$ and $\mathbf{w}_{\text{sad}} = (0, 1)$. An activation $\mathbf{x} = (0.2, 0.9)$ gets scores ${0.2}$ and ${0.9}$, so the probe says sad. These numbers are made up to show the arithmetic.

### What it found

Across all ten models, accuracy climbs through the early layers and levels off around the middle. In Llama 3.2 1B it stops improving by about layer 10 of 16. FFN outputs and hidden states move together, while attention outputs give a patchier picture that rises in the same direction.

Appendix results add two useful checks. Repeating the run over 5 seeds gives at most 1.5% standard deviation in probe accuracy. And swapping the linear probe for a one-hidden-layer network raises early-layer accuracy considerably, while both still peak near layer 10.

That second check is important. A low linear score in layer 2 does not mean the emotion is absent there. It means it is not yet arranged linearly. The same caution applies to any probe, as argued in this earlier read on [probes that detect task format rather than reasoning mode](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta).

## Technique 2: activation patching

### The problem

Probing shows that information is present. It does not show that the model *uses* it. A layer can carry a perfectly readable copy of the label that nothing downstream consumes.

### The idea

Activation patching is a transplant. Run the model on story A and on story B, then copy one internal activation from B's run into A's run at the same place. If A's answer changes to B's answer, that activation carries the decision.

Formally, let $\mathbf{x}^{(l)}_t$ be the activation in the **target** run and $\hat{\mathbf{x}}^{(l)}_t$ the matching activation from a **source** run whose label differs. The intervention is a single substitution:

$$
\mathbf{x}^{(l)}_t \leftarrow \hat{\mathbf{x}}^{(l)}_t
$$

The model then finishes the forward pass normally. A patch counts as successful only if the output becomes the source's emotion. The paper patches a window of consecutive layers at the last token, centred on the layer being tested, and reports the fraction of transfers that succeed.

![Patching the attention output of middle layers transfers the source emotion into the target run](/imgs/blogs/mechanistic-interpretability-of-emotion-inference-in-large-language-models-2.webp)

The sketch above is an illustrative instance, not data from the paper. The source story is about a birth and the target about a dead dog. Blue cells come from the source run and amber cells from the target run. Swapping attention outputs at layers 9 to 11 flips the answer, and swapping layers 2 to 4 leaves it unchanged.

### What it found

Here are the Llama 3.2 1B results on 200 source-target pairs with a 3-layer window. Red is a successful transfer, blue means the original answer survived, and green means the answer changed to some third emotion.

![Figure 16 from the paper: patching outcomes by layer for attention, feed-forward and hidden states in Llama 3.2 1B](/imgs/blogs/mechanistic-interpretability-of-emotion-inference-in-large-language-models-fig2.webp)

Reading the plot (approximate values, since the paper gives no table), attention patching peaks at layer 10 with about 70% success, with about 56% at layer 9 and 49% at layer 11. It is near zero before layer 8 and drops to around 10% after layer 12. FFN patching peaks a little later, near layer 12 at roughly 40%.

Hidden-state patching behaves differently and should. Success rises from layer 9 and approaches 100% in the last layers, because the residual stream there *is* the accumulated answer. The informative part is the onset, not the high plateau.

The authors' reading is a two-step circuit: a few consecutive attention layers gather emotional content from earlier tokens into the last token, then the following FFN layers process it. Note that patching identifies which layers carry the difference between two answers. It does not identify individual heads or neurons.

### The window size carries a lot of weight

This is the plot I would look at first as a sceptic. It shows attention patching at the last token with windows of 1, 3 and 5 layers.

![Figure 17 from the paper: attention patching success grows sharply with the number of layers patched together](/imgs/blogs/mechanistic-interpretability-of-emotion-inference-in-large-language-models-fig3.webp)

With a single layer, the best case (layer 10) transfers only around 20% of pairs. With 3 layers it is about 70%, and with 5 about 85% (again read from the figure). The peak stays at layer 10 throughout, which supports the location.

What it weakens is any claim of a single "emotion layer". The computation is spread over several adjacent attention layers, and each one alone is replaceable to a large degree. "A mid-layer band" is the accurate phrase.

The paper's text says the cross-model experiments use a window of five layers, while the Llama case study reports three. A footnote explains that larger models resist transfer and need a wider window, and that the five-layer setting is kept constant for consistency. It does not say how the success rates compare between a 16-layer and a 40-plus-layer model when five layers is a very different fraction of each.

## Knockouts: removing instead of transplanting

Patching adds information from elsewhere. Knockout asks what breaks when information is removed. The paper runs two versions at each location and layer:

$$
\mathbf{x} \leftarrow \mathbf{0}
\qquad \text{or} \qquad
\mathbf{x} \leftarrow \frac{\lVert \mathbf{x} \rVert}{\lVert \mathbf{r} \rVert}\,\mathbf{r}, \quad \mathbf{r} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

The first zeroes the activation. The second replaces it with Gaussian noise rescaled to the same norm, which avoids pushing the next layer into an unnatural magnitude. Accuracy here is measured against the clean run's own prediction, so it starts at 100% by construction.

In Llama 3.2 1B, knocking out attention at layer 10 causes a clear drop even with a single-layer window, and it hurts more than knocking out the FFN there. Past the critical layers, removing all attention units barely changes the answer. The authors report the same shape across all ten models, which is why they say the emotional content is established before that point.

## Attention patterns and a control task

### What the last token looks at

The authors record, for every head in every layer, the three tokens the last position attends to most, then aggregate over the dataset.

![Figure 4 from the paper: the prompt, and the most attended tokens per layer in Llama 3.2 1B](/imgs/blogs/mechanistic-interpretability-of-emotion-inference-in-large-language-models-fig1.webp)

Early layers look mostly at template tokens such as "Answer" and colons. From layer 9, words inside the query story that carry emotional weight dominate the lists, such as "promotion", "married", "born" or "stressed". In layers 15 and 16 attention collapses back onto the final position, consistent with just carrying the result forward.

Attention weights are not explanations on their own, since a head can attend to a token and write nothing useful. Here they are a third, weaker signal that agrees with the two causal tests.

### A task with the same shape but no emotion

Maybe layers 9 to 11 are simply "where prompts like this get solved". To test that, the authors keep the few-shot format and change the question to "What is the first word in the following contexts?" The model now only has to copy, not understand.

On this isomorphic task, attention in the **final** layers is the critical part, and patching shows weaker localization that peaks late. So the middle band is not an artefact of the prompt layout. It is a good control, although it differs from emotion inference in several ways at once (difficulty, the need to read the whole story), so it does not isolate "emotion" from "semantic judgement" in general. A sentiment or topic classification control would.

The results also hold across four prompt templates and different numbers of few-shot examples, with 1, 2, 3, 6, 9 and 12 shots tested for the first template. Accuracy varies with the prompt, but probing and patching keep the same mid-layer shape.

## Technique 3: appraisal theory as a map of the inside

### The idea

Appraisal theory says an emotion comes from how you evaluate a situation, not from the situation itself. "I failed the exam" feels like guilt if you caused it and like sadness if you could not have done better. The evaluations are called appraisals: pleasant or not, my doing or someone else's, expected or sudden.

If models infer emotion in a human-like way, there should be internal directions for appraisals, and they should connect to the emotion directions in the way psychology predicts.

![Figures 5 and 6 from the paper: appraisal profiles of six emotions, and how emotion directions align with two appraisal directions by layer](/imgs/blogs/mechanistic-interpretability-of-emotion-inference-in-large-language-models-fig4.webp)

On the left are averages from the human ratings themselves, not from the model. Anger comes with high other-agency and high unpleasantness, guilt with high self-agency, joy and pride with high pleasantness.

One caveat on the paper's wording. Its text says guilt and pride both involve high self-agency, "with the former happening in pleasant situations while the latter comes with an unpleasant experience". That is backwards relative to the radar chart and to common sense: guilt is the unpleasant one and pride the pleasant one. It reads as a swapped "former/latter".

### Fitting appraisal directions

Appraisals are numeric ratings, so each one gets a linear **regression** probe instead of a classifier:

$$
\hat{r}_a = \mathbf{v}_a^\top \mathbf{x} + b_a
$$

Here $\hat{r}_a$ is the predicted score of appraisal $a$, $\mathbf{v}_a \in \mathbb{R}^d$ is the learned direction, $b_a$ a bias, and $\mathbf{x}$ a hidden state. Roughly from the appendix plots, pleasantness reaches a held-out $R^2$ near 0.7, other-agency near 0.4 and predictability near 0.2. So pleasantness is well captured linearly and predictability only weakly.

### Comparing emotions with appraisals

Each emotion already has a direction, the column $\mathbf{w}_e$ of the probe matrix. The paper compares the two with cosine similarity:

$$
\mathrm{sim}(a, e) = \frac{\mathbf{v}_a^\top \mathbf{w}_e}{\lVert \mathbf{v}_a \rVert_2 \, \lVert \mathbf{w}_e \rVert_2}
$$

The right-hand scatter plot above shows this for pleasantness (horizontal) and other-agency (vertical), one point per layer per emotion. Anger sits high on other-agency and low on pleasantness, joy and pride sit high on pleasantness, and fear and guilt sit on the unpleasant side. These are the expected placements.

As depth increases, the points drift toward the origin, and by the last layer the cosines are near zero. The authors read this as appraisal structure forming early and then decoupling from the final emotion directions, around the same layers 9 and 10 as before. Another reading is possible: late-layer emotion probes are specialised toward output tokens, so their weight vectors may simply live in a different part of the space without any "decoupling" of concepts. For another look at emotion geometry, see the post on [forcing emotion embeddings onto a circumplex](/blog/paper-reading/ai-interpretability/mapping-the-circumplex-of-affect-geometric-analysis-of-emotion-representations-v).

## Technique 4: steering with the unique part of an appraisal

### The problem

We now want to push a story's hidden state along one appraisal and see the emotion change. But appraisal directions overlap. Pushing "other-agency" naively would also move pleasantness, since blaming someone else is usually unpleasant, and then you cannot tell which one did the work.

### The fix: remove the shared part

The paper keeps only the component of $\mathbf{v}_a$ that the other appraisal directions cannot explain. Stack all other appraisal vectors as columns of $\mathbf{V}_{-a}$, project onto their span, and subtract:

$$
\mathbf{z}_a = (\mathbf{I} - \mathbf{P}_{-a})\,\mathbf{v}_a, \qquad
\mathbf{P}_{-a} = \mathbf{V}_{-a}\big(\mathbf{V}_{-a}^\top \mathbf{V}_{-a}\big)^{-1}\mathbf{V}_{-a}^\top
$$

$\mathbf{P}_{-a}$ is the standard projection matrix onto the column space of $\mathbf{V}_{-a}$, and $\mathbf{I}$ is the identity. The result $\mathbf{z}_a$ is called the unique effect vector. It is orthogonal to every other appraisal direction by construction.

As a two-dimensional example with made-up numbers, let the only other direction be $\mathbf{u} = (1, 0)$ and let $\mathbf{v}_a = (-0.6, 0.8)$. The shadow of $\mathbf{v}_a$ on $\mathbf{u}$ is $(-0.6, 0)$, so $\mathbf{z}_a = (0, 0.8)$, and after normalising it becomes $(0, 1)$.

![Removing the shared component of an appraisal direction, then pushing a hidden state along what is left](/imgs/blogs/mechanistic-interpretability-of-emotion-inference-in-large-language-models-3.webp)

The emotion shares in the right panel are sketched to show the idea and are not the paper's numbers.

The intervention adds the unit vector with a strength $\beta$:

$$
\mathbf{x} \leftarrow \mathbf{x} + \beta\, \frac{\mathbf{z}_a}{\lVert \mathbf{z}_a \rVert_2}
$$

Positive $\beta$ promotes the appraisal and negative $\beta$ demotes it. For several appraisals at once, the appendix takes a signed sum of the chosen vectors (with signs $\gamma_a \in \{-1, +1\}$), projects away the span of the appraisals held fixed, and normalises the same way.

The orthogonalisation is linear algebra on probe weights, and it only removes overlap the probes can see. An [earlier post on personality steering](/blog/paper-reading/ai-interpretability/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu) shows that perfectly perpendicular steering vectors can still bleed into each other behaviourally. Treat "unique" as a geometric statement, not a causal guarantee.

### What steering did

The main result steers the layer 9 hidden state of Llama 3.2 1B with $\lvert\beta\rvert$ of 1, 2 and 4 and counts which emotion comes out across all examples.

![Figure 7 from the paper: predicted emotion distribution after promoting or demoting appraisals at layer 9](/imgs/blogs/mechanistic-interpretability-of-emotion-inference-in-large-language-models-fig5.webp)

The leftmost bar is the unsteered distribution. Promoting pleasantness grows joy and pride until they fill the bar at high strength. Demoting it grows anger, fear and sadness, in proportions that change with strength. Promoting other-agency grows anger, and demoting it grows guilt and fear.

The combined pushes are also sensible. Pleasant plus other-caused raises joy, unpleasant plus other-caused raises anger, and pleasant but not other-caused moves output toward pride with no further joy. These match what appraisal theory would predict.

Two controls back this up. A random direction of the same kind, over several seeds, produces no psychologically coherent pattern. And the layer matters in the way the earlier tests predict:

| Where the appraisal vector is added | Behaviour reported |
|---|---|
| Early layers | Shifts happen at high strength but often contradict theory, for example joy and pride falling when pleasantness is promoted |
| Layers 9 to 11 | Shifts match theory, with the clearest effect at layer 9 |
| Late layers | Much smaller shifts, consistent with the appraisal and emotion directions being near orthogonal |

The authors also skip appraisals and add an emotion direction $\mathbf{w}_e$ straight into the hidden state.

![Figure 28 from the paper: success of directly adding an emotion direction, by layer and strength](/imgs/blogs/mechanistic-interpretability-of-emotion-inference-in-large-language-models-fig6.webp)

The score runs from $-1$ (the push made things worse, even damaging originally correct answers) to $1$ (every output became the target emotion). Early layers are mixed, often neutral or negative. From roughly layer 9 success climbs, and at $\beta = 4$ it saturates for every emotion from layer 8 on. That saturation is expected when you push hard along the very direction a linear readout uses, so it is weaker evidence than the appraisal experiment.

## The headline numbers

| Experiment | Model and setting | Result (approximate where read from plots) |
|---|---|---|
| Probe onset | Llama 3.2 1B, last token | Accuracy levels off near layer 10 of 16 |
| Attention patching, span 3 | 200 pairs, layer 10 | About 70% transfer |
| Attention patching, span 1 and 5 | Layer 10 | About 20% and 85% |
| FFN patching, span 3 | Peak near layer 12 | About 40% transfer |
| Control task | "First word" prompt | Final layers most critical |
| Appraisal steering | Layer 9 | Theory-consistent shifts, stronger with $\lvert\beta\rvert$ |
| Cross-model | Ten models, 5-layer window | Mid-layer peaks in attention and FFN patching |

What is load-bearing here that might not transfer: a short two-shot prompt, a 13-word closed label set, English self-reports, and the last-token readout. An open-ended reply that expresses empathy would not have a single decision token to patch.

## Critique

### What is strong

The evidence is triangulated. Probing, patching, two kinds of knockout, attention inspection and a control task all point at the same band, on ten models from five families. The inputs are natural, messy sentences, not the fixed templates used in much circuit work.

Appraisal theory also gives the steering experiment something that can fail. Most steering papers only check that the intended label went up. Here the theory predicts which *other* emotions should rise, and the random-direction control shows that arbitrary pushes do not produce that pattern.

### What is weak or missing

**Filtering on correct answers.** Keeping only agreed examples removes ambiguous stories. The authors do a preliminary check on errors: misclassified sadness examples have a perceived other-agency of 3.2 against 2.2 for correct ones, and guilt 3.3 against 2.8, all with p below 0.001. That suggests errors follow shifted appraisals, but no patching or steering was run on them.

**Probe-only comparisons.** Those appraisal values come from the appraisal probes, which explain other-agency only moderately ($R^2$ near 0.4). The differences are real within the probe's view and less certain as facts about the model.

**Window-dependent localization.** A single layer transfers about a fifth of cases. The paper shows where the effect peaks, not a minimal circuit, and it does not go down to heads or neurons.

**No scoring rule for steering.** The distribution plots are persuasive by eye. A rank correlation between predicted and observed emotion shifts, against the random-vector baseline, would turn "aligns with theory" into a number.

**Scope of the steering result.** Full layer sweeps and appraisal interventions are on Llama 3.2 1B only. The localization claim is shown across ten models, the appraisal claim is not.

The authors themselves say that appraisals might be only correlated with emotions, or that the causal arrow could even run the other way, and that the linear representation hypothesis may not hold for every feature.

### What would change my mind

I would doubt the "emotion-specific mid-layer mechanism" reading if a sentiment or topic classification control, matched for difficulty, localized to the same layers. That would make the band a general "judge the content of the passage" stage, which is still interesting but less about emotion. I would upgrade my confidence in the appraisal story if the unique effect vectors, fitted on one dataset, predicted the steering shifts on stories from another, in a model other than the 1B.

## What to take away

For practitioners, the usable lesson is where to intervene. In these models, adding a direction very early gets overwritten and adding it very late barely matters, so a steering experiment should sweep layers and expect a mid-depth window.

For researchers, the nicer lesson is to borrow a theory with structure. A psychological model that predicts a whole pattern of changes is a much sharper test of an internal representation than "the target label went up".

## References

- Tak, A. N., Banayeeanzade, A., Bolourani, A., Kian, M., Jia, R., Gratch, J. [Mechanistic Interpretability of Emotion Inference in Large Language Models](https://aclanthology.org/2025.findings-acl.679/). Findings of ACL 2025.
- Code: [github.com/aminbana/emo-llm](https://github.com/aminbana/emo-llm)
- On this site: [Mapping the circumplex of affect](/blog/paper-reading/ai-interpretability/mapping-the-circumplex-of-affect-geometric-analysis-of-emotion-representations-v)
- On this site: [Linear probes detect task format, not reasoning mode](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta)
- On this site: [Do personality traits interfere?](/blog/paper-reading/ai-interpretability/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu)
