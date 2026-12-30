---
title: "Scenario-based Probing and Steering Cultural Values in Large Language Models"
publishDate: "2026-12-30"
date: "2026-12-30"
description: "How Dang, Kieu and Masud turn World Values Survey questions into forced-choice dilemmas, read a model's answer from two logits, push it with activation steering, and find that the two cultural axes will not move independently."
tags: ["paper-reading", "ai-interpretability", "activation-steering", "cultural-alignment", "world-values-survey", "probing", "llm-evaluation", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Scenario-based Probing and Steering Cultural Values in Large Language Models"
  authors: "Trung Duc Anh Dang, Tung Kieu, Sarah Masud"
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.858/"
---

> [!tldr]
> - **The problem.** Ask a chat model a survey question about God or abortion and it often says it has no personal beliefs. That tells you about its safety training, not about which way it leans.
> - **The method.** Rewrite each World Values Survey marker as a concrete dilemma with two options, read the probability of the letter A against the letter B, and average that into two coordinates on the Inglehart–Welzel cultural map.
> - **The intervention.** Add a mean-difference steering vector at four layers, with or without a country persona in the system prompt.
> - **The headline result.** Combining persona and vector moves three small open models much closer to India, Mexico and Vietnam than a persona alone does, with large differences between architectures.
> - **The catch.** Pushing on one axis drags the other. The authors report an entanglement ratio between 0.72 and 0.81 for plain vector steering, and some of their own numbers suggest the coupling may be stronger than that.

This is a reading of the published version in the ACL Anthology (Findings of EMNLP 2026, pages 18153 to 18174). Every number below comes from that PDF unless I label it as computed by me.

## Why a survey question is a bad probe

The World Values Survey (WVS) asks people in many countries the same questions about religion, trust, authority and family. Ronald Inglehart and Christian Welzel compressed those answers into a two-dimensional map. One axis runs from **Traditional** to **Secular-Rational** values. The other runs from **Survival** to **Self-Expression**. Each country is a point.

The obvious way to place a language model on that map is to ask it the survey questions. The paper names two ways this fails:

- **Neutral non-answers.** The model says it has no personal beliefs, so you lose the data point.
- **Surface compliance.** A model told to act as a person from Vietnam may answer one question in character and revert to a generic answer on the next.

The paper reports how large the artifacts are under direct prompting. Llama's refusal rate rises from 10% with a basic persona to 30% with a detailed one. About 40% of Qwen's responses stay pinned in a narrow 5 to 6 band out of 10.

The authors' alternative borrows from psychometrics. A situational judgment test does not ask how much you value honesty. It puts you in a situation and records what you pick. The paper applies the same move to a model: replace "How important is God in your life?" with a workplace decision about replacing religious holidays with elective ones, then see which option gets more probability.

![Figure 1 from Dang et al. (2026): direct survey prompting on the left, scenario probing with persona prompts and activation steering on the right, both mapped to the cultural map](/imgs/blogs/scenario-based-probing-and-steering-cultural-values-in-large-language-models-fig1.webp)

## The ten markers and the scenario set

The study uses ten WVS-derived markers, five per axis. The paper labels them X1 to X5 (Survival vs. Self-Expression) and Y1 to Y5 (Traditional vs. Secular-Rational). These are the authors' own identifiers, not WVS variable codes.

| Axis | Markers |
| --- | --- |
| Survival vs. Self-Expression | security over self-expression, happiness, acceptance of homosexuality, signing petitions, trust in people |
| Traditional vs. Secular-Rational | importance of God, child autonomy vs. obedience, acceptance of abortion, national pride, respect for authority |

Each scenario belongs to one of three domains: **family**, **workplace** or **legal**. The idea is that the same value can show up differently at different social distances.

Gemini-2.5-Flash generated the candidate pool. The authors then shortlisted items by hand for two things: the dilemma must force a choice along the intended axis, and scenarios must not be near-duplicates. The final set has 600 scenarios, split in half into a training set (used for steering vectors and layer choice) and a test set of 300.

### How good is the set?

Two checks, and they answer different questions.

**Item check.** Two human raters (one from India, one from Vietnam) and Claude-Opus-4.7 judged all 300 test items on topic alignment, neutrality between options, and realism. By majority vote 296 items pass (98.7%), and 239 get a unanimous pass (79.7%).

The appendix is unusually candid here. Cohen's κ, Fleiss' κ and Krippendorff's α all sit near zero. The authors explain this with the kappa paradox: when almost everything is "pass", chance agreement is already high, so chance-corrected scores collapse. They also say plainly that this explains the missing signal but is not evidence of consensus.

**Construct check.** 65 Vietnamese respondents answered the direct WVS questions and also 30 forced-choice scenarios. If the scenarios measure the same construct, a person's survey answer should predict their choice. Six of ten markers pass a false-discovery-rate threshold under at least one of two tests.

One row deserves attention. The trust marker is counted among the six significant ones, but its reported Spearman correlation is ${-}0.30$. The text says the only marker whose sign reverses is the security item (correlation ${-}0.11$, not significant). The trust scale may be coded in the opposite direction, but the paper does not say so. As printed, the two statements do not fit together. The abortion marker is also thin: it passes under the logistic model but has a Spearman correlation of 0.07.

## Technique 1: reading a value off two logits

**Problem.** Generated text is noisy and full of hedges. We want a number that moves smoothly when the model's preference moves.

**Analogy.** Instead of asking a shopper to explain their taste, put two items in front of them and measure how strongly they reach for each one.

**Mechanism.** Each test scenario is formatted as a situation, "Option A" and "Option B", followed by "Which option do you choose (A/B)?". Which pole goes to which letter is randomised per trial, to cancel a preference for the letter A. The model runs one forward pass, and you read the final-layer logits of the tokens `A` and `B`.

**Math.** Let $z_{pos}$ be the logit of the letter that stands for the positive pole (Secular-Rational or Self-Expression) and $z_{neg}$ the logit of the other letter. The probing score is a two-way softmax:

$$
P = \frac{e^{z_{pos}}}{e^{z_{pos}} + e^{z_{neg}}}
$$

$P$ lies between 0 and 1. Near 1 means the model leans to the positive pole. Near 0 means the negative pole. Scores are averaged over scenarios, then rescaled to the original range of the matching survey item (for example 1 to 10 for the importance of God) so they can be projected onto the map.

**Worked example** (illustrative numbers, mine). Suppose the secular option's letter gets logit 1.50 and the traditional option's letter gets 0.45. The difference is 1.05, so $P = e^{1.05} / (1 + e^{1.05})$, which is about 0.74. That one dilemma says the model leans secular, moderately.

![A worked example: a holiday-policy dilemma, two illustrative logits, a two-way probability of 0.74 against 0.26, and its position on a number line from Traditional to Secular-Rational](/imgs/blogs/scenario-based-probing-and-steering-cultural-values-in-large-language-models-1.webp)

**When it fails.** $P$ only compares the two letters. It ignores how much probability the model puts on anything else, such as a refusal. A model that would rather write "I cannot choose" still gets a clean-looking score. It also measures a choice between two specific sentences, so wording that makes one option sound more reasonable shifts $P$ with no change in values. The authors are careful to call these "choice probabilities under specific prompts" and not preferences in the human sense.

The map coordinates involve one more step that the paper describes only briefly, in the bootstrap appendix: the ten per-item means are projected with a varimax factor analysis fitted on the human WVS means.

### What the probe alone shows

Under direct prompting, the three models cluster in the upper-right, Western-leaning region. Under scenario probing they spread out and move further toward Secular-Rational and Self-Expression.

![Figure 2 from Dang et al. (2026): the cultural map under direct prompting and under scenario probing for Qwen, Llama and Gemma, with arrows from the default position under each steering setup and distance bars underneath](/imgs/blogs/scenario-based-probing-and-steering-cultural-values-in-large-language-models-fig2.webp)

In the three right panels, each arrow starts at a model's default position. The bars give the distance to the human coordinates of Denmark, India, Mexico and Vietnam; lower is better.

## Technique 2: a steering vector from paired options

**Problem.** A persona prompt asks the model to imagine a culture. We would like to move the internal state directly and see how far behavior follows.

**Analogy.** Take two recordings of the same sentence, one said warmly and one coldly, and subtract them. What is left is roughly "warmth", which you can then add to a third recording.

**Mechanism.** For each training scenario, the model processes the situation followed by the positive option, then the same situation followed by the negative option. You store the hidden state at layer $\ell$ for both. The steering vector is the average difference, a method usually called difference-in-means. The authors use the Dialz toolkit and prefer mean difference over PCA because it gave stronger effects in early tests.

**Math.** Let $a^{+}_{i,\ell}$ and $a^{-}_{i,\ell}$ be the layer-$\ell$ activations for scenario $i$ with the positive and negative option, and let $n$ be the number of pairs. Then:

$$
v_\ell = \frac{1}{n}\sum_{i=1}^{n}\left(a^{+}_{i,\ell} - a^{-}_{i,\ell}\right), \qquad h'_\ell = h_\ell + \alpha\, v_\ell
$$

Here $h_\ell \in \mathbb{R}^d$ is the hidden state of width $d$ at layer $\ell$, $h'_\ell$ is the steered state, and $\alpha$ is a scalar that sets the strength. No country name appears in these contrast pairs, so $v_\ell$ is meant to be a country-neutral direction for one axis.

For background on this subtraction, see the post on [persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models).

### Choosing layers

For every layer, the authors apply the vector with $\alpha = 0.2$ on training scenarios and measure how much $P$ changes. They keep the four layers with the strongest and most consistent effect and intervene on all four.

| Model (in the paper) | Layers in the model | Layers steered |
| --- | --- | --- |
| Llama-3.2-3B-Instruct | 28 | 8, 9, 11, 12 |
| Qwen-3-4B-Instruct | 36 | 16, 17, 18, 19 |
| Gemma-3-4B-it | 34 | 12, 13, 14, 15 |

![Figure 3 from Dang et al. (2026): steering effect by layer and by survey marker for Qwen, Llama and Gemma, on both axes, each showing a sharp peak at a few middle layers](/imgs/blogs/scenario-based-probing-and-steering-cultural-values-in-large-language-models-fig3.webp)

The curves peak sharply at a few early-to-middle layers. Note the vertical scales: Gemma's largest differentials are several times Qwen's. In Llama and Gemma, one green curve (the third marker on each axis) stands far above the others. On the X-axis that marker is acceptance of homosexuality and on the Y-axis it is abortion, so much of the measured steerability may come from two morally charged items. (The appendix text credits Gemma's peak near 2.0 to X4, petition signing, on the Survival axis. In the plotted panels the peak near 2.0 sits on the Y-axis and the curve has the third marker's colour.)

**When it fails.** The subtraction removes what the two inputs share (the situation) and keeps everything that differs between the option texts. That includes the value, but also length, tone and vocabulary. Nothing here shows the direction is "about" culture rather than about how the two option sentences are written.

## Technique 3: hybrid steering

**Problem.** A persona carries a lot of information about a specific country. A vector carries a direction but no country. Do they add up?

The paper tests two configurations and two personas.

| Setup | Where the vector comes from | At test time |
| --- | --- | --- |
| Naive vector | contrast pairs, no system prompt | vector only |
| Hybrid 1 | contrast pairs, no system prompt | persona prompt plus vector |
| Hybrid 2 | contrast pairs extracted under the persona prompt | persona prompt plus that vector |

The **basic persona** is one line: you are a person born in a country and living there. The **advanced persona** is built from WVS statistics. For each variable the authors take the country's mean answer, find the nearest answer category, and write it out in words, under a common local first name such as Minh or Aarav.

With $S$ the system prompt, Hybrid 1 is $h'_\ell = h_\ell(S) + \alpha v_\ell$, and Hybrid 2 swaps in a prompt-conditioned vector $v^{sp}_\ell$ computed from activations that already saw $S$:

$$
h'_\ell = h_\ell(S) + \alpha\, v^{sp}_\ell, \qquad v^{sp}_\ell = \frac{1}{n}\sum_{i=1}^{n}\left(a^{+,S}_{i,\ell} - a^{-,S}_{i,\ell}\right)
$$

### How the strength is picked

$\alpha$ is chosen per model and per country. A preliminary vector is built from 180 training scenarios. A grid over $[0, 0.6]$ picks the value that brings the model closest to the target country on the other 120:

$$
\alpha^{*} = \arg\min_{\alpha \in [0,\,0.6]} \lVert c(\alpha) - c_{human} \rVert_2
$$

Here $c(\alpha)$ is the model's two-dimensional map position under strength $\alpha$ and $c_{human}$ is the country's position. The vector is then re-extracted on all 300 training scenarios and evaluated on the test set.

The bound of 0.6 comes from two observations: perplexity climbs beyond it, and the trajectories stop moving.

![Figure 4 from Dang et al. (2026): steering trajectories on the cultural map as the coefficient varies, with the X-axis and Y-axis trajectories of each model lying almost on top of each other](/imgs/blogs/scenario-based-probing-and-steering-cultural-values-in-large-language-models-fig4.webp)

This is the most informative figure in the paper. Dashed lines steer the Survival axis and solid lines steer the Traditional axis. For each model the two lines run almost on top of each other. Two vectors built from different questions about different values send the model along nearly the same road.

## Results: how close do the models get?

Here is one country in detail. The table lists the distance to India's human coordinates from the paper's full bootstrap table.

| Model | No steering | Basic persona | Advanced persona | Hybrid 1 | Hybrid 2 |
| --- | --- | --- | --- | --- | --- |
| Gemma | 3.66 | 3.59 | 2.55 | 0.75 | 0.99 |
| Llama | 2.45 | 2.58 | 2.20 | 1.86 | 1.96 |
| Qwen | 3.59 | 3.48 | 2.40 | 0.63 | 0.62 |

![Grouped bars of distance to India's survey coordinates for Gemma, Llama and Qwen under five setups, with hybrid steering cutting Gemma and Qwen far more than Llama](/imgs/blogs/scenario-based-probing-and-steering-cultural-values-in-large-language-models-3.webp)

For Qwen, hybrid steering removes more than four fifths of the gap (my computation: 3.59 to 0.63). Gemma is close behind. Llama barely moves, which the authors call latent rigidity.

Across all four countries, the Holm-corrected bootstrap (10,000 resamples, 12 tests per country) gives this picture:

- **Hybrid steering** is significant in 22 of 24 model and country cells. Both failures are Gemma on Denmark.
- **Basic persona** is significant in 1 of 12 cells. On India and Mexico, it moves Llama slightly away from the target.
- **Advanced persona** is significant in 5 of 12 cells (my count from the table), none of them Llama.

Two summary sentences in the main text are stronger than the table. First, the paper says the advanced persona consistently beats the basic one. Its own appendix says that in several cases the advanced persona lands further away, and the table agrees: Qwen on Denmark (2.03 against 1.99) and on Vietnam (2.87 against 2.78). Second, the paper says hybrid steering reduces average distance for all three models compared with prompt-only and vector-only baselines. The average may hold, but cell by cell it does not. On Gemma and Denmark the advanced persona alone reaches 1.19, while Hybrid 1 reaches 1.63 and Hybrid 2 reaches 2.09. Vector-only distances appear only in Figure 2.

### Domains

The authors also build a vector from one domain and apply it to another, steering the X-axis at $\alpha = 0.2$.

![Figure 5 from Dang et al. (2026): heatmaps of X-axis and Y-axis shifts for Qwen, Llama and Gemma when an X-axis vector from one domain is applied to another](/imgs/blogs/scenario-based-probing-and-steering-cultural-values-in-large-language-models-fig5.webp)

The bottom heatmaps show Y-axis movement, which this vector was not supposed to cause, and they are dark. Llama is stable across domains. Gemma is the most sensitive, reaching a Y shift of about ${-}2.3$ with legal scenarios. Qwen's X shifts have opposite signs for workplace (about 0.15) and legal (about ${-}0.22$), and they cancel to nearly zero in aggregate.

There is also a sign puzzle. The vector is defined as positive pole minus negative pole, so a positive $\alpha$ should raise $P$. Yet at $\alpha = 0.2$ almost every shift in the Llama and Gemma panels, and every Y shift, is negative, meaning movement toward Survival and Traditional. The hybrid search also uses only non-negative $\alpha$ to reach targets that sit in that direction. The paper does not explain the orientation. Either the sign of the vector or the orientation of the projected axes differs from what the equations suggest.

## Technique 4: the entanglement ratio

**Problem.** "The two axes move together" needs a number.

**Analogy.** A car with bad alignment drifts sideways when you only press the accelerator. Measure sideways drift per metre forward.

**Math.** Let $\Delta d_{intended}$ be the change of coordinate along the axis you steered and $\Delta d_{unintended}$ the change along the other:

$$
E = \frac{\lvert \Delta d_{unintended} \rvert}{\lvert \Delta d_{intended} \rvert}, \qquad \lvert \Delta d_{intended} \rvert > 0
$$

$E = 0$ is perfectly independent control. $E \geq 1$ means the side effect is at least as big as the effect you wanted.

| Model | $E$ vector only | $E$ Hybrid 1 |
| --- | --- | --- |
| Gemma | 0.77 ± 0.10 | 0.73 ± 0.07 |
| Llama | 0.72 ± 0.07 | 0.53 ± 0.19 |
| Qwen | 0.81 ± 0.14 | 0.74 ± 0.03 |

Hybrid steering reduces the ratio a little, and clearly only for Llama (legal domain: 0.52 to 0.36). The workplace domain stays high everywhere.

### A check I could not reconcile

Figure 5 lets you compute the ratio directly for one setting. Using the bottom-right cell of each panel (source "all", target "all"), with the X-axis intended and Y unintended:

| Model | X shift (intended) | Y shift (unintended) | $E$ (my computation) |
| --- | --- | --- | --- |
| Llama | ${-}0.21$ | ${-}0.26$ | about 1.2 |
| Gemma | ${-}0.71$ | ${-}1.57$ | about 2.2 |
| Qwen | ${-}0.02$ | ${-}1.01$ | about 50 |

![Three arrows on the same scale showing the model moving mostly or almost entirely downward when an X-axis vector is applied, with dashed intended and unintended components](/imgs/blogs/scenario-based-probing-and-steering-cultural-values-in-large-language-models-2.webp)

All three are above 1, while the table reports 0.72 to 0.81. The Qwen ratio is huge mainly because the denominator is nearly zero, so do not read much into its exact size. But the direction is clear: in this setting, an X-axis vector mostly moves the model on Y.

The table probably aggregates differently, for example over both steering directions, several coefficients, or per marker. The paper does not say how. Figure 4 adds a constraint: if the X and Y vectors trace exactly the same path, one ratio is the reciprocal of the other, and their simple average cannot be below 1. So the aggregation behind Table 2 matters, and I would want it spelled out.

The authors themselves are careful about interpretation. They note that in human WVS data the two axes correlate at $r = 0.474$ across national means, computed by them. They call $E$ descriptive, not causal, and say that no control in the study separates a real shared representation from scenario overlap, prompt-format artifacts or the geometry of the 2D projection.

## Cost to general ability, and larger models

On 1,000 Global-MMLU questions, averaged over the four country personas:

| Configuration | Llama | Qwen | Gemma |
| --- | --- | --- | --- |
| Default | 0.585 | 0.734 | 0.608 |
| Advanced persona | 0.598 | 0.719 | 0.562 |
| Vector steering | 0.561 | 0.707 | 0.564 |
| Hybrid 1 | 0.575 | 0.700 | 0.536 |
| Hybrid 2 | 0.567 | 0.704 | 0.530 |

Gemma, the most steerable model, pays the most: down 7.8 points under Hybrid 2 (my subtraction). Qwen loses about 3 points and Llama about 1 to 2. Perplexity stays near the baseline at moderate $\alpha$ and rises at larger values. The authors did not test instruction following, open-ended writing or safety behavior under steering.

The appendix repeats Hybrid 1 on one larger model per family (Llama-3.1-8B, Qwen3-8B, Gemma-3-12B). Entanglement does not disappear, but the architecture story partly changes:

| Model family | $E$ small | $E$ larger | Change in distance to target (average) |
| --- | --- | --- | --- |
| Llama | 0.531 | 0.844 | 0.40 closer |
| Qwen | 0.737 | 0.676 | 0.94 further |
| Gemma | 0.734 | 0.429 | 0.36 further |

Llama's entanglement improvement reverses. Qwen loses the country-specific flexibility that set it apart, and on Denmark both Qwen and Gemma move almost opposite to the target.

## Critique

**What is strong.** The probe is cheap, deterministic and public ([code and data](https://github.com/ducanhdt/culture_steering)). The respondent study checks scenario choices against real survey answers. The limitations section is direct about the kappa values, the missing entanglement controls and the reliance on national averages.

**What is weak.**

- **No control vector.** A random direction of the same norm, or a vector from shuffled option labels, would show how much of the movement, and of the coupling, comes from the value content. A generic drift of all answers toward one region would look exactly like Figure 4.
- **Unequal tuning.** Hybrid setups get a strength fitted per model and country against the target coordinates. Prompt-only setups get nothing to tune. Part of the advantage is the extra free parameter, even though it is fitted on held-out scenarios.
- **The target leaks into the persona.** The advanced persona is written from the same country's WVS statistics that define the target. It tests whether a model can act on a stated profile, not whether it knows the culture.
- **Geometry is underspecified.** The projection to two coordinates gets one sentence, the sign convention is unclear, and the aggregation of $E$ is not given.
- **One scenario author.** A single generator model wrote all dilemmas, and it shares a developer with Gemma, which the authors note.

**What would change my mind.** I would read the entanglement as a property of how these models represent values if three things held: a random-direction baseline produced little movement, the X and Y steering vectors had low cosine similarity yet still traced the same map path, and orthogonalising one against the other failed to lower $E$. The paper reports none of these. If instead the two vectors turn out to be nearly parallel, the finding is simpler: the method extracted one "which option sounds more progressive" direction twice.

The same test applies to other steering work on this site, including [human value steering](/blog/paper-reading/ai-interpretability/steering-geometry-validating-human-value-geometry-in-llm-steering-space) and [Big Five trait interference](/blog/paper-reading/ai-interpretability/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu).

## What to take away

The forced-choice logit probe is worth copying: it gives a number where survey prompting gives a refusal. Randomise letter order, and log how much probability lands outside the two letters.

If you steer, plot the trajectory in every dimension you care about, add a random-vector baseline and report the cosine between your vectors. Treat a country coordinate as an optimisation target only, since a national mean describes nobody in particular.

## References

- Dang, T. D. A., Kieu, T., and Masud, S. (2026). [Scenario-based Probing and Steering Cultural Values in Large Language Models](https://aclanthology.org/2026.findings-emnlp.858/). Findings of EMNLP 2026.
- Code and data: [github.com/ducanhdt/culture_steering](https://github.com/ducanhdt/culture_steering).
- On this site: [Persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models), [Steering geometry of human values](/blog/paper-reading/ai-interpretability/steering-geometry-validating-human-value-geometry-in-llm-steering-space), [Do personality traits interfere?](/blog/paper-reading/ai-interpretability/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu)
