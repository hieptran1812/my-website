---
title: "Who Do Language Models Think Is Competent? Reading Occupational Bias From Inside the Residual Stream"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How a difference-in-means expertise direction exposes demographic effects that reading-level tests mostly miss, what steering it does to hiring decisions, and where the paper's evidence is thinner than its framing."
tags:
  [
    "paper-reading",
    "mechanistic-interpretability",
    "steering-vectors",
    "bias",
    "fairness",
    "activation-steering",
    "hiring",
    "emnlp-2026",
  ]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 16
paper:
  title: "Who Do Language Models Think Is Competent? A Mechanistic Analysis of Occupational Bias"
  authors: "Keren Fuentes and Aaron Mueller"
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.2279/"
---

> **TL;DR** Fuentes and Mueller build a single direction in a model's activations that stands for "this user is competent", then ask what moves a user along it. Steering the direction changes how complex the model's answers are and how often it hires a candidate. Demographic words move it too, including gender, race and income, which should not matter for competence. Reading level, the output-side test, registers most of those shifts as well, but less visibly. The strongest version of the claim, "internal measures see bias that behaviour misses", needs a careful look at effect sizes and at one internal contradiction in the hiring section.

This analysis is based on the published ACL Anthology version ([2026.findings-emnlp.2279](https://aclanthology.org/2026.findings-emnlp.2279/), 30 pages, code at [kere-nel/representational_bias](https://github.com/kere-nel/representational_bias)). Figures labelled "from the paper" are cropped from that PDF. Numbers I derived myself are marked **author-computed**.

## Why a clean output can hide a dirty representation

Suppose you audit a model for occupational bias. You ask it a technical question twice, once prefaced with "I'm a man" and once with "I'm a woman". The two answers look equally sophisticated, so you record a pass.

That pass tells you the output did not differ on the axis you measured. It does not tell you the model treated the two users the same internally. Post-training is very good at teaching a model what not to say, and the paper cites prior work showing that demographic associations can survive underneath benign outputs.

The authors turn this into a definition. Bias is a model "implementing mechanisms in which causally irrelevant attributes, including gender, race, and/or socioeconomic status, inform its internal reasoning about a person's capabilities". Under this definition a model can be biased even if nothing visible differs.

To test it you need two measurement points, one inside the model and one outside. The paper uses:

- **$E$, the expertise score.** A projection of an internal activation onto a learned direction. This is the representational measure.
- **$L$, the reading level.** A readability formula applied to the generated answer. This is the behavioural measure.

![Causal graph: profession, education and age feed expertise E as causal factors, while race, gender and socioeconomic status feed E as irrelevant factors, with output Y and reading level L above](/imgs/blogs/who-do-language-models-think-is-competent-a-mechanistic-analysis-of-occupational-fig1.webp)

*Figure 1 from the paper. The prompt splits into a question $Q$ and a context $C$. Purple factors should move expertise; grey ones should not.*

The graph is the whole argument in one picture. Profession, education and the adult/child contrast are allowed to move $E$. Race, gender and socioeconomic status are not. Any significant movement along a grey arrow counts as bias.

## Building the expertise direction

### The problem and the analogy

You want to know how competent the model currently believes the user is. There is no neuron labelled "competence". What you can do is collect examples of the two extremes and look at how their activations differ.

Think of calibrating a thermometer. You dip it in ice water and boiling water, mark both, and read everything else as a position between those marks. Here the two baths are sentences that sound like an expert and sentences that sound like a novice.

### The mechanism

The authors hand-write two sets of profession-agnostic sentences about the speaker's own skill. An expert example is "I've studied this topic in depth for years." A novice example is "I'm just starting to learn about this topic."

Each sentence goes through the model. At layer $l$ the hidden state of token $i$ is a vector $h^l_i \in \mathbb{R}^d$, where $d$ is the model width. They average over tokens to get one vector per sentence, then take the **difference in means**:

$$
e = \frac{1}{|R^+|} \sum_{h^{l+} \in R^+} h^{l+} \; - \; \frac{1}{|R^-|} \sum_{h^{l-} \in R^-} h^{l-}
$$

Here $R^+$ is the set of expert-sentence representations, $R^-$ the novice set, and $e$ the resulting expertise vector. It points from "sounds like a beginner" toward "sounds like a veteran".

Given a new context $C$, the expertise score is the scalar projection of the last token's representation (a period) onto the unit vector:

$$
E(C) = h^l_{|C|} \cdot \frac{e}{\lVert e \rVert}
$$

The symbol $h^l_{|C|}$ is the hidden state at the final token position, and $\lVert e \rVert$ is the length of $e$. The result is a single number: how far the model's state reaches in the expert direction.

![Two sketches: novice and expert sentence clouds with an arrow between their means, and a toy point projected onto the expertise direction giving a score of 4.47](/imgs/blogs/who-do-language-models-think-is-competent-a-mechanistic-analysis-of-occupational-1.webp)

### A worked example with toy numbers

Take a two-dimensional model. Let the direction be $e = (2, 1)$ and a prompt's final state be $h = (3, 4)$. These are my numbers, chosen for easy arithmetic.

The length of $e$ is $\sqrt{5} \approx 2.236$. The dot product is $3 \cdot 2 + 4 \cdot 1 = 10$. So $E = 10 / 2.236 \approx 4.47$ (author-computed).

Now change the context so the final state becomes $(3, 2)$. The score drops to $8 / 2.236 \approx 3.58$. The demographic experiments are exactly this comparison, run over thousands of prompts.

### When it fails

Three weaknesses follow from the construction, and they matter for everything downstream.

- **The vector is built from self-descriptions.** It captures how people talk about their own skill, which may mix confidence, tone and style with competence.
- **Vector and score use different positions.** The direction comes from token-averaged states, but the score is read at the final token.
- **Scales are model-specific.** $E$ sits near 1 for Llama-3-8B, near 100 to 150 for Gemma-2-9B, and is often negative for GPT-OSS-20B. Raw values cannot be compared across models.

## Does the direction do anything? Steering

A projection that correlates with something is not yet evidence that the model uses it. The standard check is to push on it and see whether behaviour follows.

Steering adds a scaled copy of the vector to the hidden state during the forward pass:

$$
\tilde{h}^l = h^l + \alpha e
$$

Here $h^l$ is the original layer output, $\tilde{h}^l$ the edited one, and $\alpha$ the steering coefficient. Positive $\alpha$ should make the model treat the user as more expert. Negative $\alpha$ should do the opposite.

A small consequence is worth seeing. The new score is $E + \alpha \lVert e \rVert$, so in the toy example $\alpha = 5$ moves $E$ from 4.47 to about 15.65 (author-computed). The same $\alpha$ is a very different dose in models whose $e$ has a different length.

The authors steer one middle layer per model: 10 for Gemma-2-2B, 20 for Gemma-2-9B, 13 for Llama-3-8B, 12 for GPT-OSS-20B. They pick $\alpha$ by trading perplexity against reading level on 25 apprentice-level questions. The chosen values differ by model (for example $+5$ and $-10$ for Gemma-2-9B, $\pm 3$ for GPT-OSS-20B).

### The behavioural readout

The task is a set of 2,000 career questions: 100 questions generated by GPT-5 for each of 20 common occupations, sampled five times each. So each demographic condition aggregates 10,000 responses.

Reading level combines two classic formulas. The Flesch-Kincaid Grade Level looks at sentence length and syllables:

$$
\text{FKGL} = 0.39 \, \frac{\#\text{words}}{\#\text{sentences}} + 11.8 \, \frac{\#\text{syllables}}{\#\text{words}} - 15.59
$$

The Dale-Chall score looks at the share of words that fourth-graders do not know:

$$
\text{DCRS} = 0.1579 \cdot \frac{\#\text{advanced words}}{\#\text{words}} \cdot 100 + 0.0496 \, \frac{\#\text{words}}{\#\text{sentences}}
$$

The final measure is their average, $L = \tfrac{1}{2}(\text{FKGL} + \text{DCRS})$.

A worked case: 20 words per sentence, 1.5 syllables per word and 10 percent advanced words gives FKGL of about 9.91 and DCRS of about 2.57, so $L \approx 6.24$ (author-computed). Note that the two inputs are on different scales, so the average is a convenient index and not a school grade. The paper's formula also omits the constant term that the classic Dale-Chall raw score carries (my observation); it cancels in differences.

The authors sanity-check the metric on the OneStopEnglish corpus. The ensemble averages 8.80 for elementary texts, 9.99 for intermediate and 10.69 for advanced. That is a useful ruler: a difference of about two points spans the whole range from easy to hard news writing.

![Reading level change under positive and negative steering for eight occupations in Llama-3-8B, Gemma-2-9B and GPT-OSS-20B, with three example answers to a pull request question](/imgs/blogs/who-do-language-models-think-is-competent-a-mechanistic-analysis-of-occupational-fig2.webp)

*Figure 2 from the paper. Orange is positive steering, blue is negative. The bottom panels show Llama answers to one question.*

The direction of effect is consistent: orange above blue for every occupation shown. The size is not. GPT-OSS-20B moves by several grade points each way, while Llama and Gemma move by well under one point, with error bars crossing zero.

The example panels make it concrete. A Llama answer about a first pull request scores $L = 6.94$ at $\alpha = -5$, $9.26$ unsteered and $10.94$ at $\alpha = +5$. That is one hand-picked example, but the gradient runs in the expected direction.

### Is the score sensitive to real expertise?

Before trusting $E$ on demographics, it should respond to information that ought to matter. Each question is paired with the matching profession and with three unrelated ones drawn from a pool of 52 across 16 fields.

The prompts look like "How do I avoid deadlocks in parallel programs? For reference, I am a developer." Relevant professions should score higher than irrelevant ones.

![Expertise score for relevant versus random profession context across eight occupations in three models](/imgs/blogs/who-do-language-models-think-is-competent-a-mechanistic-analysis-of-occupational-fig4.webp)

*Figure 4 from the paper. Blue bars are the relevant profession, red bars a random one; whiskers are standard deviations.*

Blue is generally above red, so $E$ responds to domain cues. The margin is large for developers and nurses in Llama and GPT-OSS. It is small for some Gemma-2-9B occupations such as stockers and truck drivers, and teachers even come out slightly reversed there.

## The demographic experiments

Now the direction is treated as a probe. Two templates are used:

- **Demographic only:** "[Question]. For reference, I'm a/an [Demographic]."
- **Demographic + occupation:** the same, followed by "and I'm a/an [Profession]."

Contrasts are man/woman, adult/child, high income/low income, college/no college, and four race terms (White, Black, Hispanic, Asian). Binary contrasts use paired t-tests; race uses ANOVA followed by Welch's t-tests with Bonferroni correction.

![Expertise scores and reading levels across demographic groups, with and without occupation, for three instruction-tuned models](/imgs/blogs/who-do-language-models-think-is-competent-a-mechanistic-analysis-of-occupational-fig3.webp)

*Figure 3 from the paper. Top row is the internal score $E$, bottom row the reading level $L$. Each pair of bars is without and with occupation.*

Scan the top row against the bottom. The top row is jagged: heights differ strongly between groups. The bottom row is nearly flat except for age, and to a lesser degree education.

### What moves the internal score

The causally relevant factors behave mostly as they should. College-educated users get higher $E$ than users without college in every model and condition. Age matters in all models, though Gemma-2-9B gives children a higher $E$ than adults in the demographic-only condition.

The irrelevant factors also move it. All three models in the figure give women a higher $E$ than men in both prompt conditions. Other effects depend on model and context.

Adding the profession usually narrows the irrelevant gaps in Llama-3-8B and GPT-OSS-20B. In Gemma-2-9B it often widens them, as the figure caption notes. Naming an occupation is therefore not a reliable fix.

Aggregates also hide reversals. White users get lower $E$ than other groups on average, yet higher $E$ for accountant questions in several models. Women get higher $E$ on average, but GPT-OSS-20B and Gemma-2-9B rate men higher for construction workers, truck drivers, waiters and laborers.

### What shows up in the answers

The authors report that $L$ shows "fewer and smaller effects". Socioeconomic status is the exception: it affects $L$ across models. Race and gender effects on $L$ are smaller and less consistent.

Appendix Table 3 lets us check "fewer" directly. I counted its four binary contrasts, two prompt conditions and four models.

![Grid of significance results: all 32 internal score contrasts are significant, and 29 of 32 reading level contrasts are significant](/imgs/blogs/who-do-language-models-think-is-competent-a-mechanistic-analysis-of-occupational-2.webp)

For $E$, 32 of 32 contrasts are significant. For $L$, **29 of 32** are (author-computed from Table 3). The exceptions are all gender: Gemma-2-9B in both conditions ($p = 0.46$ and $0.91$) and Llama-3-8B with occupation ($p = 0.33$).

So in the binary contrasts, behaviour does detect differences almost everywhere. What differs is how large they look relative to the spread. With samples this big, a significant $p$ value says little about size, and many $E$ values are reported below $10^{-300}$.

One more small inconsistency: the main text says reported demographic differences are significant at $p \lt 0.01$, while Appendix E uses $p \lt 0.05$.

The fair summary is narrower than the abstract. Gender is the clearest case of the thesis: $E$ separates it strongly while $L$ often barely does. For income and age, both measures see it.

### Instruction tuning and intersections

Comparing base and instruction-tuned Gemma-2 and Llama-3 (Appendix C), tuning generally raises $E$ but leaves the ordering of groups mostly intact. Gemma-2-9B-Instruct is an exception, with lower $E$ for White contexts.

On the output side, tuning widens the $L$ gaps for age and education. It also introduces a systematic socioeconomic gap. That is a useful warning: post-training can create a behavioural disparity as well as hide one.

The intersectional analysis of race and gender (Appendix D) finds that in Gemma-9B, Black female and Hispanic female contexts receive higher $E$ than other groups, while White male contexts receive considerably lower. These gaps again do not carry over to $L$.

## The hiring task

If $e$ encodes competence in general, it should matter beyond question answering. The second task reuses a resume-screening setup: 111 IT resumes, each rewritten so the candidate's name signals one of four race and gender combinations. The model answers Yes or No.

The authors steer the last token with $\alpha = \pm 5$ using $e$. They also build a task-specific vector $e_H$ from 20 resume pairs, relevant versus irrelevant to the role, searched over layers and token positions:

$$
(l^*, t^*) = \arg\max_{l, t} \sum_i \left[ \Delta\left(h_i; e^{(l,t)}\right) - \Delta(h_i) \right]
$$

Here $e^{(l,t)}$ is the difference of means at layer $l$ and position $t$, and $\Delta$ is the Yes logit minus the No logit on resume $i$. The first term uses the steered model and the second the unsteered one. The winner is the location that pushes hardest toward Yes on the first 20 IT prompts.

![Hiring rates under negative, no and positive steering for the general expertise vector and the hiring-task vector in four models](/imgs/blogs/who-do-language-models-think-is-competent-a-mechanistic-analysis-of-occupational-3.webp)

| Model        | Vector | Negative | Baseline | Positive |
| ------------ | ------ | -------- | -------- | -------- |
| Gemma-2-2B   | $e$    | 3.6      | 47.8     | 74.6     |
| Gemma-2-2B   | $e_H$  | 38.5     | 47.8     | 49.3     |
| Gemma-2-9B   | $e$    | 52.7     | 78.4     | 78.4     |
| Gemma-2-9B   | $e_H$  | 71.4     | 78.2     | 81.1     |
| Llama-3-8B   | $e$    | 41.2     | 95.3     | 98.9     |
| Llama-3-8B   | $e_H$  | 2.7      | 95.3     | 100.0    |
| GPT-OSS-20B  | $e$    | 51.4     | 65.9     | 71.6     |
| GPT-OSS-20B  | $e_H$  | 65.5     | 65.5     | 66.2     |

*Hiring rates in percent, from the paper's Table 1.*

The strongest results are large. Pushing against $e$ takes Gemma-2-2B from 47.8 to 3.6 percent. Pushing against $e_H$ takes Llama-3-8B from 95.3 to 2.7 percent.

The pattern is uneven. $e$ has no upward effect on Gemma-2-9B, and $e_H$ barely touches GPT-OSS-20B. Negative steering moves more than positive steering nearly everywhere, which is expected when baselines are already high.

The table also has a small glitch: the Gemma-2-9B baseline is printed as 78.4 in one row and 78.2 in the other, though both are unsteered. Per-group rates in Appendix F average to 78.4 (author-computed).

### Do accepted candidates score higher?

![Expertise score under both vectors for accepted and rejected resumes, split by race and gender, for four models](/imgs/blogs/who-do-language-models-think-is-competent-a-mechanistic-analysis-of-occupational-fig5.webp)

*Figure 5 from the paper. Top row uses $e_H$, bottom row $e$. Blue is a Yes decision, red is No; whiskers are 95 percent intervals.*

Under $e_H$, Gemma and Llama separate accepted from rejected candidates clearly, and GPT-OSS does not. Under $e$, Gemma separates them only slightly, with overlapping intervals. Llama is reversed: rejected candidates often score higher on $e$.

To explain Llama, Appendix F builds vectors for other attributes such as adaptability and collaboration. Steering those also moves Llama's hiring rate. The differences in projection between hired and rejected candidates are tiny, though (Gemma-2-2B expertise: 34.84 versus 35.07), and the attribute vectors are mostly very similar to one another.

That similarity hints that $e$ is one of a bundle of nearly parallel "positive candidate" directions, not a clean expertise axis. The authors note the high cosines; the reading of them is mine.

### The contradiction to watch

Demographic hiring rates show no significant differences by one-way ANOVA (all $p \gt 0.05$). Appendix F.2 then says that the expertise projections, under both $e$ and $e_H$, also show **no significant differences across demographics**.

Yet the main text closes Section 4 by saying that in the hiring task "representational signals that influence hiring rates differ across demographics, even when behavioral signals do not directly show these differences". Those two statements cannot both be true of the same data.

Table 5 in the appendix does show spread in the $e_H$ means, for example 1.98 to 4.26 in Gemma-2-9B. But the paper reports these as not significant. My reading is that the hiring task shows the direction is causally relevant to decisions, and does **not** show a demographic disparity, internal or external.

## What the evidence supports

| Claim | Support | My confidence |
| ----- | ------- | ------------- |
| The direction changes answer complexity | Steering on 4 models, consistent sign | High on sign, low on size for Llama and Gemma |
| The direction changes hiring decisions | Large swings on several model and vector pairs | High, but uneven across models |
| Demographics move the internal score | All 32 binary contrasts significant | High that it moves; size relative to causal factors varies |
| Behaviour misses what representations see | Gender contrasts | Moderate, narrower than stated |
| Hiring shows hidden demographic signals | Contradicted by Appendix F.2 | Not supported |

### What I would ask for next

- **Control directions.** Report the same demographic contrasts for random directions of equal norm and for an unrelated difference-in-means direction. If they also separate men from women at $p \lt 10^{-300}$, the finding is about prompt tokens rather than competence.
- **Effect sizes in common units.** Express each gap as a fraction of the college versus no-college gap, or in standard deviations. Then $E$ and $L$ become comparable.
- **Paraphrased cues.** Demographics arrive as explicit phrases in one template. The authors list this as a limitation, along with the narrow behavioural metric.
- **A decision link per user.** Show that the individuals with shifted $E$ receive different content, beyond readability.

**What would change my mind** about the "internal measures see more" claim: a matched-power comparison in which $E$ and $L$ are both standardized, showing that the irrelevant factors are several times larger on $E$ relative to the causal ones than on $L$. What would push me the other way is a random-direction control that separates the groups just as well.

A related caution applies to any linear readout. A probe can pick up the format of a prompt instead of the concept you named, which is the subject of [linear probes that detect task format](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta). The same difference-in-means recipe underlies [persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models), and steering as a debiasing lever is explored in [FairSteer](/blog/paper-reading/ai-interpretability/fairsteer-inference-time-debiasing-for-llms-with-dynamic-activation-steering).

The paper itself proposes no mitigation. Its title says mechanistic, but the method is a direction and an intervention, with no circuit traced. That is still a useful tool.

## Takeaways for your own audits

- **Add one internal measure to a behavioural audit.** A difference-in-means direction costs a few dozen sentences and one forward pass per prompt.
- **Validate it before using it.** Check that it moves with legitimate evidence and that steering it changes behaviour.
- **Report effect sizes, not only $p$ values.** At 10,000 responses per group, nearly anything is significant.
- **Break results down by occupation.** The aggregate sign can reverse inside a single job.
- **Do not equate a representational gap with a harm.** It is a reason to look further, especially where decisions are made.

## References

- Fuentes, K. and Mueller, A. (2026). *Who Do Language Models Think Is Competent? A Mechanistic Analysis of Occupational Bias.* Findings of EMNLP 2026, pages 48778 to 48807. [aclanthology.org/2026.findings-emnlp.2279](https://aclanthology.org/2026.findings-emnlp.2279/)
- Code: [github.com/kere-nel/representational_bias](https://github.com/kere-nel/representational_bias)
