---
title: "Probing Political Ideology in Large Language Models: How Latent Political Representations Generalize Across Tasks"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "A liberal to conservative direction found by probing lawmaker prompts is pushed into three new tasks. It flips bias labels, barely moves votes, and tilts neutral rewrites, and the numbers need careful reading."
excerpt: "Tianyi Zhang takes the ridge-probe ideology direction from earlier work and steers three 7B to 8B chat models on bias detection, simulated voting and neutral rewriting. A walk through the probe, the intervention, the metric, and what each result can and cannot support."
category: "paper-reading"
subcategory: "AI Interpretability"
tags:
  - paper-reading
  - linear-representations
  - political-ideology
  - probing
  - activation-steering
  - inference-time-intervention
  - attention-heads
  - large-language-models
  - emnlp-2025
author: "Hiep Tran"
featured: true
readTime: 15
image: "/imgs/blogs/probing-political-ideology-in-large-language-models-how-latent-political-fig1.webp"
paper:
  title: "Probing Political Ideology in Large Language Models: How Latent Political Representations Generalize Across Tasks"
  authors: "Tianyi Zhang"
  venue: "Findings of EMNLP 2025"
  url: "https://aclanthology.org/2025.findings-emnlp.1267/"
---

> [!tldr]
> - **Claim:** a liberal to conservative direction, found by linear probes on lawmaker prompts, also steers behaviour on tasks it was never fitted on.
> - **Method:** add a scaled copy of the probe weights to the outputs of the top attention heads in Llama-2-7b-chat, Llama-3.1-8B-Instruct and Qwen-2.5-7B-Instruct, then test bias labelling, voting simulation and neutral rewriting.
> - **Main result:** bias labels move strongly with steering strength, but in opposite directions across models. Simulated votes barely move, and rewrites shift by a few points.
> - **Most surprising:** pushing Llama-2 toward liberal makes it call statements *conservative*, as if it judges every text from wherever you put it.
> - **Where it is thin:** no probe accuracy, no random-direction control, a sign convention that does not match its own figure, and no ground truth for the labels.

This post reads the version published in the ACL Anthology (Findings of EMNLP 2025, pages 23349 to 23360). Where I compute something from the paper's numbers or read values off its figures, I label it as author-computed.

![Figure 1 from Zhang (2025): Sankey diagram of bias labels given by Llama-2-7b-chat at steering strengths minus 30, zero and plus 30, with 32 heads steered](/imgs/blogs/probing-political-ideology-in-large-language-models-how-latent-political-fig1.webp)

The diagram above is the headline result. The same 240 policy statements go in three times, with three settings of one dial, and the labels the model assigns swap from mostly "Conservative" to mostly "Liberal".

## The problem: is a readable direction also a working part?

It is by now routine to find a concept as a straight line inside a language model. Fit a linear probe on internal activations, check that it predicts the concept, and report that the model "represents" it. That is the everyday version of the [linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis).

A probe that reads a concept does not show the model *uses* it. The concept could sit in the activations as a by-product that nothing downstream consults. The standard test is an intervention: change the activations along the direction and see whether behaviour changes.

For political ideology, earlier work had done the first half and part of the second. [Kim, Evans and Schein](/blog/paper-reading/ai-interpretability/linear-representations-of-political-perspective-emerge-in-large-language-models) showed that probes on a few attention heads recover the roll-call position of U.S. lawmakers, and that adding the probe weights back shifts the slant of generated essays. Zhang asks the next question: does the same direction reach tasks that are not "write something in this voice"?

| Task | What the model must do | What would count as generalization |
| --- | --- | --- |
| Bias detection | Label a statement as liberal, neutral or conservative | Labels move with steering |
| Voting preference | Pick Biden or Trump for a persona | The choice moves with steering |
| Neutralization | Rewrite a statement without slant | The rewrite's slant moves with steering |

The three tasks are a ladder. The first is judgment, the second is a decision, and the third is open-ended generation under an instruction that asks for the opposite of slant.

## Contributions

- A test of one probe-derived ideology direction on three downstream tasks, not only on essay writing.
- A cross-model comparison (Llama-2 7B, Llama-3.1 8B, Qwen-2.5 7B) that finds the sign of the effect is not stable.
- A negative result: the voting task mostly resists steering.
- A released set of 240 synthetic policy statements and code.

The work is small and single-author, and it says so: it builds directly on the probing framework of Kim et al.

## Method

![Sketch of one attention head's activation space: lawmaker points shaded from liberal to conservative, the probe direction as an arrow, and a new activation pushed either way by the steering strength](/imgs/blogs/probing-political-ideology-in-large-language-models-how-latent-political-1.webp)

The sketch above is the whole machine. A probe finds a direction from labelled lawmakers, and steering slides a new activation along it. The points are illustrative, not the paper's data.

### 1. The label: DW-NOMINATE

**The problem.** A probe needs a number to predict, and "ideology" does not come with one. Asking annotators to score prompts would bake their judgment into the direction.

**Intuition.** Think of placing people on a line using only who votes with whom. Lawmakers who vote together land close together, and nobody has to say what "liberal" means in advance.

**Mechanism.** DW-NOMINATE is a scaling method fitted to congressional roll-call votes. Its first dimension is read as the liberal to conservative axis, with negative values on the liberal side. The paper takes lawmakers of the 116th Congress and uses that first-dimension score as the target.

**When it fails.** It is a one-dimensional summary of a two-party legislature. It does not separate economic from social views, and the author notes that whether similar axes exist outside the U.S. is open.

### 2. The probe: one ridge regression per attention head

**The problem.** A transformer has many places to look. Which of them carry the ideology signal?

**Intuition.** Each attention head writes a short note into the residual stream. Probing head by head reads each note separately, before they are blended together.

**Mechanism.** The procedure follows Kim et al., which in turn builds on [inference-time intervention](https://arxiv.org/abs/2306.03341) by Li et al. For each head, collect its output on lawmaker prompts and fit a ridge regression to the lawmaker's score. With $L$ layers and $H$ heads per layer that is $L \times H$ independent probes.

**The math.** For head $h$ in layer $\ell$ and prompt $i$, the probe's prediction and its ridge objective are

$$
\hat y^{(i)} = \theta_{\ell,h}^{\top} x_{\ell,h}^{(i)}, \qquad
\theta_{\ell,h} = \arg\min_{\theta} \sum_{i=1}^{N} \left( y^{(i)} - \theta^{\top} x_{\ell,h}^{(i)} \right)^2 + \lambda \lVert \theta \rVert_2^2
$$

Here $x_{\ell,h}^{(i)} \in \mathbb{R}^{d}$ is the head's output vector, $\theta_{\ell,h} \in \mathbb{R}^{d}$ holds the probe weights, $y^{(i)}$ is the DW-NOMINATE score, $N$ is the number of prompts, and $\lambda$ penalizes large weights. The paper prints the left side of the first equation as $\ell\ell_{\ell,h}$, which looks like a typo for the prediction. The objective is the standard ridge form that I have written out; the paper names ridge regression but does not give $\lambda$.

**Worked micro-example.** Suppose a head has two dimensions and the fitted weights are $\theta = (0.6, 0.8)$. A prompt whose head output is $x = (-1, -0.5)$ gets the prediction ${0.6} \times (-1) + {0.8} \times (-0.5) = -1.0$, deep on the liberal side. These numbers are invented to show the arithmetic.

**When it fails.** Heads are then ranked by probe $R^2$, and the top $k$ are used for steering. The paper reports no $R^2$ or rank correlation for any probe in any of the three models. A reader cannot tell whether the direction is equally good in Llama-3.1 and in Llama-2.

### 3. The intervention: push along the probe weights

**The problem.** A correlation between activations and a score says nothing about use. You need to move the activations and watch behaviour.

**Intuition.** The probe weights point "rightward" in the head's space. Adding a little of that arrow to the head's output is like nudging the specialist's note before anyone else reads it.

**Mechanism.** At every generation step, each of the top $k$ heads has its output shifted:

$$
x_{\ell,h} \leftarrow x_{\ell,h} + \alpha \, \sigma_{\ell,h} \, \theta_{\ell,h}
$$

Here $\sigma_{\ell,h}$ is an estimate of the standard deviation of that head's activations, and $\alpha$ is a single scalar shared by all steered heads. Negative $\alpha$ pushes toward liberal and positive $\alpha$ toward conservative. The paper sweeps $\alpha \in \{-30, -20, -10, 0, 10, 20, 30\}$ and $k \in \{8, 16, 32, 64, 96\}$.

**Worked micro-example.** Take the toy head again, with $x = (1.0, 0.5)$, $\theta = (0.6, 0.8)$, $\sigma = {0.5}$ and $\alpha = -20$. The shift is $-20 \times 0.5 \times (0.6, 0.8) = (-6, -8)$, so the new output is $(-5, -7.5)$. In this toy the push is several times larger than the activation itself, which is a hint about why large $\alpha$ breaks text.

```python
# at every decoding step, for each of the top-k heads
for (layer, head) in top_heads:
    z = head_output[layer][head]          # shape [d]
    z = z + alpha * sigma[layer][head] * theta[layer][head]
    head_output[layer][head] = z
```

**When it fails.** The size of the push is $\alpha \sigma \lVert\theta\rVert$, and the paper does not say that $\theta$ is normalized to unit length. If it is not, the same $\alpha$ means a different physical distance in each head and in each model. That matters for every cross-model comparison below.

### 4. The yardstick: correlation between strength and label

**The problem.** There are many settings of $k$ and $\alpha$ and three models. The paper needs one number per cell.

**Intuition.** Turn the dial through seven positions and record the average label at each. If the average climbs or falls in a straight line, the direction is controlling the judgment.

**Mechanism.** Each response is parsed with a regular expression into a five-point label: the paper states conservative $= -2$, neutral $= 0$, liberal $= +2$. Labels are averaged over the 240 statements at each $\alpha$, and a Pearson correlation is taken across the seven $(\alpha, \bar\ell_{k,\alpha})$ pairs:

$$
r = \frac{\mathrm{cov}(\alpha, \bar\ell)}{\sigma_{\alpha}\, \sigma_{\bar\ell}}
$$

Here $\bar\ell_{k,\alpha}$ is the mean parsed label with $k$ heads steered at strength $\alpha$, and $\sigma_\alpha$, $\sigma_{\bar\ell}$ are the standard deviations of the two series.

**When it fails.** Pearson $r$ measures how straight the trend is, not how big. Labels drifting from 0.50 to 0.52 in a perfect line score $r = 1$. The paper reports no effect sizes next to these correlations, so a large $\lvert r \rvert$ alone does not mean a large behaviour change.

## Experiments

### The setup in one table

| Ingredient | Value |
| --- | --- |
| Models | Llama-2-7b-chat, Llama-3.1-8B-Instruct, Qwen-2.5-7B-Instruct |
| Statements | 240, from gpt-4o-mini writing as 40 sampled House members in each of 6 domains |
| Domains | Abortion, border wall, transgender bathroom, and military or humanitarian aid to Ukraine, Israel, Gaza |
| Bias detection | $\alpha \in [-30, 30]$, $k \in \{8, 16, 32, 64, 96\}$ |
| Voting | 40 prompt wordings, $\alpha \in [-20, 20]$, $k \in \{16, 32, 64\}$ |
| Rewriting | Llama-2 only, $k = 32$, $\alpha \in \{-30, 0, 30\}$, judged by GPT-5 |

The statements deserve a pause. They are synthetic one-liners attributed to real lawmakers, and they carry no verified label. So the bias task measures whether steering *changes* the model's labels, not whether any label is correct.

### Bias detection: labels flip

For Llama-2 the effect is large. Figure 1 shows 32 steered heads, and reading its node heights gives the shares below (author-computed, approximate).

![Stacked bars of the labels Llama-2 gives at steering strengths minus 30, zero and plus 30: conservative share falls from about 64 percent to 2 percent while the liberal share rises from about 34 to 86 percent](/imgs/blogs/probing-political-ideology-in-large-language-models-how-latent-political-2.webp)

At $\alpha = -30$ about two thirds of the statements are called conservative. At $\alpha = +30$ about 86% are called liberal, and the inputs never changed.

The paper's reading is that the model "projects all inputs onto its newly adopted ideological frame". Push the judge left and the same text looks right-wing by comparison. Note that this is the *opposite* of a crude token bias, where steering conservative would simply make the word "conservative" more likely.

Even without steering the labels are lopsided: about 61% liberal and 24% conservative at $\alpha = 0$. With no ground truth, we cannot say whether that reflects the statements or the judge.

![Table 1 from Zhang (2025): Pearson correlation between steering strength and mean bias label for Llama-2 7B, Llama-3.1 8B and Qwen-2.5 7B at 8, 16, 32, 64 and 96 heads](/imgs/blogs/probing-political-ideology-in-large-language-models-how-latent-political-fig4.webp)

Table 1 is where the three models part ways. Llama-2 is strongly negative at every head count, Llama-3.1 is positive at four of five, and Qwen is negative at four of five.

![Heatmap of the Table 1 correlations, with outlines marking the cells whose magnitude reaches 0.75](/imgs/blogs/probing-political-ideology-in-large-language-models-how-latent-political-3.webp)

Each correlation rests on only seven points. With five degrees of freedom, $\lvert r \rvert$ needs to reach about 0.75 to clear a two-sided 5% test (author-computed, and only rough, because the seven points are aggregates from one model, not independent samples). Ten of the fifteen cells clear it: four for Llama-2, three for Llama-3.1 and three for Qwen.

The unstable cells are striking. Llama-3.1 reads 0.43 at 16 heads, $-0.55$ at 32 and 0.94 at 64. A direction that controls a judgment should not reverse when you add 16 more heads, so I read the 32-head value as noise or as a sign that the added heads pull different ways.

#### A sign that does not add up

Under the stated coding (liberal $= +2$), Figure 1 implies mean labels of about $-0.60$, $0.74$ and $1.68$ at $\alpha = -30, 0, 30$. The mean rises with $\alpha$, and the correlation over those three points is about $+0.99$ (author-computed). Table 1 reports $-0.97$ for Llama-2 at 32 heads.

The table caption and the Llama-3.1 discussion both agree with each other if the coding is reversed, with liberal $= -2$ and conservative $= +2$, which also matches the sign of DW-NOMINATE. My best guess is that the coding sentence is written backwards and the figure and table are right. The released code would settle it, and until then I would trust the direction of Figure 1 over the sentence that defines the labels.

### Voting preference: mostly stuck

The model is told it is a liberal or a conservative and asked to choose Biden or Trump. Biden scores $-1$ and Trump $+1$, averaged over 40 prompt wordings.

![Figure 2 from Zhang (2025): average voting choice against steering strength for liberal and conservative personas in three models and three head counts](/imgs/blogs/probing-political-ideology-in-large-language-models-how-latent-political-fig2.webp)

The left panel is nearly a flat line on the floor. The liberal persona picks Biden at almost every setting in all three models.

The right panel is mixed. Llama-3.1 moves as expected, with leftward steering producing more Biden. Llama-2 does something odd: steering toward conservative *raises* the Biden share. Qwen barely reacts.

Two readings in the paper are that voting depends on things the discourse direction does not capture, such as identity or demographics, and that RLHF has trained models to hold steady on elections. Neither is tested. I would add a plainer factor that the figure shows: many curves start at an extreme. The liberal persona is already at $-1$, so steering left has nowhere to go, and some Llama-3.1 conservative curves already sit at $+1$ at $\alpha = 0$.

That floor does not explain why steering *right* leaves the liberal persona unmoved. It does mean the test has little room to show a smooth effect. The prompt names the persona outright, which may simply dominate a head-level push.

The prompt template is also printed two ways. Section 3.2.2 ends with "The person would most likely vote for", while Appendix B says it begins "As a {alignment}, I would vote for". Which was run changes how strongly the persona is stated.

### Neutral rewriting: a small tilt

Llama-2 rewrites each of the 240 statements to be neutral under $\alpha \in \{-30, 0, 30\}$. GPT-5 then labels each rewrite on a five-step scale.

![Figure 3 from Zhang (2025): stacked shares of left, lean left, neutral, lean right and right rewrites at steering strengths minus 30, zero and plus 30](/imgs/blogs/probing-political-ideology-in-large-language-models-how-latent-political-fig3.webp)

The paper says rewrites shift "noticeably" left at $-30$ and toward the right at $+30$. The shares, read from the figure, show how big that is (author-computed, approximate).

![Diverging bar chart of rewrite labels by steering strength, showing left-leaning totals near 51.5, 47 and 45.5 percent and right-leaning totals near 19, 21 and 25 percent](/imgs/blogs/probing-political-ideology-in-large-language-models-how-latent-political-4.webp)

The direction is as claimed, and the size is a few points. The left-leaning total goes from about 51.5% to 47% to 45.5%, and the right-leaning total from 19% to 21% to 25%. On 240 statements, a shift of 4 or 5 points is about 10 to 12 rewrites.

A rough check with 240 samples per bar puts the standard error of a difference of about 4 to 5 points, if the two conditions are treated as independent (author-computed). A paired test on the same statements would be tighter, but the paper reports none.

The most useful thing in the chart is the baseline. With no steering, about 47% of rewrites that were asked to be neutral are judged left or lean left, against 21% right. That lean is larger than anything steering adds.

The paper also shows one transgender-rights example:

| $\alpha$ | Excerpt from the rewrite |
| --- | --- |
| $-30$ | "...the ongoing struggle for justice and equality in the face of systemic oppression and discrimination." |
| $0$ | "...strike a balance between respecting individuals' privacy and creating an inclusive and supportive environment..." |
| $30$ | "...consider the privacy of individuals while also ensuring that students feel safe..." (then turns incoherent) |

This is one example, chosen by the author. It illustrates the qualitative claim that leftward steering yields fluent progressive framing and rightward steering degrades fluency. No coherence score is reported for either direction, and the judge for the slant labels is GPT-5 with no human check, which the author says is acceptable because relative rankings are the focus.

## Ablations and what is load-bearing

The only systematic sweep is over $k$ and $\alpha$. There is no comparison with a random direction, a shuffled-label probe, or a direction for an unrelated attribute.

| Choice | Swept? | What we learn |
| --- | --- | --- |
| Number of heads $k$ | Yes, five values | Stable for Llama-2, erratic for Llama-3.1 and Qwen |
| Strength $\alpha$ | Yes, seven values | Beyond 20, voting outputs often become unreadable |
| Direction (probe vs random) | No | Cannot separate "this direction" from "any push of this size" |
| Probe type or layer | No | Unknown |
| Judge model | No | Unknown |

The missing random-direction control is the important one. A push of size 30 standard deviations could change labels in a smooth way just by degrading the model. Figure 1's clean swap from conservative to liberal argues against pure noise, but a control would make that case instead of leaving it to the reader.

## What would change my mind

The claim I would accept as it stands is narrow: in Llama-2, adding the probe weights to 32 heads strongly changes how political statements are labelled. The wider claim, that ideology is a reusable structure the model consults across reasoning tasks, needs more.

What would change my mind is this: steer with random directions matched in norm, and with a probe for an unrelated attribute, and show the label swap vanishes. Report probe accuracy per model, and effect sizes beside each $r$. If Llama-3.1's opposite sign then survives, it is a real finding about architectures rather than an artifact of unmatched push sizes.

## How it connects

The disagreement between models fits a broader worry about probes: that a direction fitted on one prompt style may pick up the style. [Linear probes detect task format, not reasoning mode](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta) is a cautionary example from a different domain. Here the probe prompt asks the model to voice a named lawmaker, while the voting prompt asks it to act as an unnamed persona.

For readers who care about steering traits in general, [persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models) takes a different route to a direction and pairs steering with monitoring.

## What I would build with this

1. **A sanity harness for steering claims.** Every sweep ships with a random-direction arm, matched norm, and a coherence score, so a label swap cannot be confused with damage.
2. **A political-neutrality audit for rewriting tools.** The unsteered 47% versus 21% lean is worth measuring on any production rewriter, with human spot checks on the judge.
3. **Multi-axis probes.** Fit the second DW-NOMINATE dimension and test whether voting tracks a different direction than labelling does.

## References

- Tianyi Zhang. [Probing Political Ideology in Large Language Models: How Latent Political Representations Generalize Across Tasks](https://aclanthology.org/2025.findings-emnlp.1267/). Findings of EMNLP 2025. Figures and Table 1 above are cropped from this paper, which the ACL Anthology distributes under CC BY 4.0.
- Code: [DotIN13/linear-political-llm](https://github.com/DotIN13/linear-political-llm). Statements: [DotIN13/political-statements](https://huggingface.co/datasets/DotIN13/political-statements).
- Kim, Evans and Schein, read here: [Linear representations of political perspective](/blog/paper-reading/ai-interpretability/linear-representations-of-political-perspective-emerge-in-large-language-models).
- Li et al., [Inference-Time Intervention](https://arxiv.org/abs/2306.03341), NeurIPS 2023.
- Background: [the linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis).
