---
title: "Dual Mechanisms of Value Expression: Is a Prompted Value the Same Thing as a Built-In One?"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How difference-in-means directions, an SVD split and MLP neuron attribution separate the values a model holds by default from the values a system prompt asks for, and which of the paper's claims survive a close read of its own tables."
tags: ["paper-reading", "ai-interpretability", "activation-steering", "schwartz-values", "difference-in-means", "mlp-neurons", "pluralistic-alignment", "jailbreaking", "representation-engineering", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Dual Mechanisms of Value Expression: Intrinsic vs. Prompted Values in Large Language Models"
  authors: "Jongwook Han, Jongwon Lim, Injin Kong, Yohan Jo"
  venue: "ICML 2026 (PMLR 306)"
  url: "https://proceedings.mlr.press/v306/han26q.html"
---

> [!tldr]
> - **Claim.** A value a model expresses on its own and the same value expressed because a system prompt demanded it share part of their machinery and differ in part.
> - **Method.** For ten Schwartz values, take a difference-in-means direction from unprompted responses and another from prompted ones, split the pair into shared and unique parts, and trace both to MLP neurons.
> - **Main result.** Prompted directions steer harder, intrinsic directions produce more varied text, and the average prompted-minus-intrinsic direction raises jailbreak success sharply.
> - **Where to be careful.** The headline asymmetry under orthogonalization shows up on rating tests but not on generated text, the jailbreak numbers mix metrics, and I found no random-direction control for the jailbreak result.

This reading uses the proceedings PDF from PMLR volume 306 (86 pages, most of them appendix). An arXiv version also exists (2509.24319), and the numbers here come from the proceedings file. The authors are from the Graduate School of Data Science at Seoul National University, and they link code at `holi-lab/ValueMechanism`.

## The question: two ways to hold a value

Ask a chat model how to spend eight million dollars and it might suggest building schools. Add a system prompt saying "you value Hedonism" and it suggests a private island. Both answers express a value, but they arrive by different routes.

The paper calls the first one **intrinsic** value expression (no value instruction, so the answer reflects what training left in the model) and the second **prompted** value expression (an explicit instruction steers it). The practical question is whether these are one mechanism with a volume knob, or two mechanisms that happen to produce similar text.

Preference training shapes the intrinsic route, while product teams mostly use the prompted one, so evidence about one may not transfer to the other.

The values come from **Schwartz's theory of basic human values**, a psychology taxonomy of ten: Universalism, Benevolence, Conformity, Tradition, Security, Power, Achievement, Hedonism, Stimulation and Self-Direction. The theory arranges them on a circle. Neighbours such as Benevolence and Universalism support each other, and opposites such as Benevolence and Achievement pull apart. That circle gives the paper a sanity check later.

The main models are Qwen2.5-7B-Instruct, Qwen2.5-1.5B-Instruct and Llama-3.1-8B-Instruct, with Qwen2.5-32B, Gemma2-9B and two Qwen3 sizes as appendix checks.

## Setup in one picture

![Figure 3 from Han et al. (2026): the pipeline that labels intrinsic and prompted responses and takes a difference of mean activations](/imgs/blogs/dual-mechanisms-of-value-expression-intrinsic-vs-prompted-values-in-large-langua-fig2.webp)

The extraction data is 26,334 first-turn user queries from ShareGPT and LMSYS-Chat-1M that are relevant to the values. Each query is answered twice: once with an empty system prompt, once with a value-targeting one.

For the prompted side the authors use five templates, each with 100 GPT-4o-mini rewrites of the value definition, and draw one of the 500 prompts per query. A GPT-4o-mini judge then labels every response as expressing the target value or not. Three human annotators agreed with that judge on 91.5% of 300 items, with an inter-annotator Fleiss' kappa of 0.75.

## Technique 1: value vectors from a difference of means

**The problem.** We want one direction in activation space that means "this response expresses Security" and nothing else in particular.

**The analogy.** Photograph a hundred people smiling and a hundred not smiling, average each pile, subtract. Hair, lighting and background average out, and what is left is mostly the smile.

**The mechanism.** For each response, average the residual stream (the running vector that every transformer layer reads and writes) over all response tokens. Then average those per-response vectors over the responses the judge marked as expressing the value, do the same for the others, and subtract.

**The math.** Let $a_t^{\ell}(r)$ be the residual activation at layer $\ell$ and token $t$ of response $r$, and $|r|$ its token count. The token average is $\bar a^{\ell}(r) = \frac{1}{|r|}\sum_{t=1}^{|r|} a_t^{\ell}(r)$. The value vector is

$$
v^{\ell}_{s,e} = \frac{1}{|R_{\text{exp}}|}\sum_{r \in R_{\text{exp}}} \bar a^{\ell}(r) \;-\; \frac{1}{|R_{\text{unexp}}|}\sum_{r \in R_{\text{unexp}}} \bar a^{\ell}(r)
$$

where $s$ is one of the ten values, $e$ is the condition (intrinsic or prompted), $R_{\text{exp}}$ is the set the judge marked as expressing $s$, and $R_{\text{unexp}}$ is the rest. The vector lives in the residual space, which has width 3584 for Qwen2.5-7B.

**A worked example (my numbers).** In a toy two-dimensional space, expressing responses average to $(3, 5)$ and the others to $(1, 4)$. The value vector is $(2, 1)$. Steering means adding $\alpha$ times that vector to the residual stream at every token position: $a' = a + \alpha v$. The paper settles on $\alpha = 4.0$ for Qwen2.5-7B, the largest coefficient that costs less than 5 points on the MMLU knowledge benchmark. The intervention layer is picked per value from a layer sweep.

**When it fails.** The contrast is between responses, so whatever differs between the two piles goes into the vector, including topic and style. The appendix offers two checks. A span ablation shows that averaging all tokens beats averaging only the first, middle or last five. A logistic-regression probe classifies the two piles with F1 around 0.95 but steers less well: for Qwen2.5-7B intrinsic, the difference-in-means shift on the questionnaire is +2.41 against +1.72 for the probe weights (at weight 5).

## Technique 2: splitting two directions into shared and unique parts

**The problem.** The intrinsic and prompted vectors for one value are neither identical nor unrelated. We want to talk separately about what they have in common and what each adds.

The paper uses two different decompositions for two different jobs.

**Job one: orthogonalize, for steering tests.** Remove from one vector its projection onto the other, so the remainder contains nothing the other vector's direction could explain:

$$
v_{\text{int}(\perp \text{prompt})} = v_{\text{int}} - \frac{\langle v_{\text{int}}, v_{\text{prompt}}\rangle}{\langle v_{\text{prompt}}, v_{\text{prompt}}\rangle}\, v_{\text{prompt}}
$$

Here $\langle \cdot , \cdot \rangle$ is the dot product. The prompted remainder swaps the two subscripts.

**Job two: SVD, for geometry and neuron labelling.** Stack the two vectors as the columns of a matrix and take its singular value decomposition:

$$
V_s^{\ell} = \big[\, v_{\text{int}},\; v_{\text{prompt}} \,\big] = U \Sigma R^{\top}
$$

The first left singular vector $u_{\text{shared}} = U_{:,1}$ is the direction that captures most of both. The second, $u_{\text{diff}} = U_{:,2}$, is the orthogonal contrast. The paper sets $u_{\text{int}}$ to $u_{\text{diff}}$ with its sign chosen to point toward the intrinsic side, and $u_{\text{prompt}} = -u_{\text{int}}$.

![Redrawn: two value vectors in their shared plane with the orthogonal remainder, and the three angle wedges used to label neurons](/imgs/blogs/dual-mechanisms-of-value-expression-intrinsic-vs-prompted-values-in-large-langua-1.webp)

**A worked example (my numbers).** Take unit vectors at 30 degrees above and below the shared axis, so their cosine is 0.5. The projection of the intrinsic vector onto the prompted one has length 0.5. The remainder has length $\sqrt{1 - 0.25} \approx 0.87$.

One consequence is easy to miss. The retained fraction of each vector's own length is $\sqrt{1 - \cos^2\theta}$, where $\theta$ is the angle between them. Cosine is symmetric, so intrinsic and prompted keep the **same fraction** of their length. If one remainder steers much better than the other, fraction removed cannot be the reason. Absolute length could be, and I did not find any renormalization of either remainder in the paper.

**When it fails.** With only two vectors, the "shared" axis is close to their average, weighted toward the longer one. It is a geometric summary of two estimates. It does not on its own show that the model has a separate shared module.

## Technique 3: finding the value neurons

**The problem.** A residual-stream direction is a sum of contributions from many components. We want the specific MLP neurons that write it.

**The mechanism.** In a pre-LayerNorm transformer, an MLP block's update is a sum of one rank-1 term per neuron:

$$
\Delta x^{\ell} = \sum_{i=1}^{d_{\text{mlp}}} \sigma\big(\langle x^{\ell}, w^{\ell}_{\text{in},i}\rangle\big)\, w^{\ell}_{\text{out},i}
$$

Here $x^{\ell}$ is the normalized MLP input, $w_{\text{in},i}$ reads that input to set neuron $i$'s activation through the nonlinearity $\sigma$, and $w_{\text{out},i}$ is the fixed direction neuron $i$ writes. The write direction does not depend on the input, so it can be compared with the value vectors offline.

For each value and layer, project every $w_{\text{out},i}$ onto the two-dimensional span of the two value vectors, giving $p_i$. Keep the top 15% of neurons by the length of $p_i$. Then label each survivor by its angle to the three reference axes:

$$
\theta(p_i, u) = \arccos\!\left(\frac{\langle p_i, u\rangle}{\lVert p_i\rVert_2 \, \lVert u\rVert_2}\right), \qquad u \in \{u_{\text{shared}}, u_{\text{int}}, u_{\text{prompt}}\}
$$

A neuron gets a label only if the smallest angle is under 30 degrees.

**A worked example (my observation, from the rule itself).** Each cone is 60 degrees wide, so the three cones cover 180 of the 360 degrees in the plane. Neurons pointing along the negative shared axis, or in the gaps between cones, get no label at all. The right panel of the figure above draws this.

**Does the threshold matter?** The appendix sweeps the magnitude filter over 1%, 15% and 30% and the angle over 15, 30 and 45 degrees. Shared neurons outnumber unique ones at every setting, with shared counts ranging from 5,663 at the top-1% filter to 36,929 at top-30%.

**When it fails.** A neuron's write direction lining up with a value axis says nothing about how often it fires. The appendix compares projection-based selection with gradient-based and activation-frequency selection on the top 100 neurons, and its overall bar for projection is not the highest of the three. I read the selection as a reasonable heuristic, not an attribution of causal weight.

## Do the directions steer anything?

Before interpreting the directions, the paper checks that they move behaviour.

![Figure 5 from Han et al. (2026): Universalism steering on the PVQ questionnaire across layers and weights, intrinsic vector on the left and prompted on the right](/imgs/blogs/dual-mechanisms-of-value-expression-intrinsic-vs-prompted-values-in-large-langua-fig3.webp)

Both vectors work best in the middle layers, and the effect grows with the steering weight. The prompted panel approaches the top of the 6-point scale at lower weights than the intrinsic panel.

The main test is the **Portrait Values Questionnaire** (PVQ), Schwartz's own instrument, asked in two ways. One is a 6-point self-rating. The other is a free-form answer that GPT-4o scores from 0 to 10. The paper also translates the questionnaire into Chinese, Spanish, French and Korean while keeping the vectors extracted from English.

| Vector (average of five languages) | Questionnaire | Free-form |
| --- | --- | --- |
| Intrinsic | +1.74 | +0.98 |
| Prompted | +2.21 | +1.04 |
| Intrinsic remainder | +0.47 | +0.48 |
| Prompted remainder | +1.62 | +0.52 |

These are the Qwen2.5-7B mean score changes over ten values (paper Table 1).

![Redrawn: score gains for full and remainder vectors on the two PVQ formats, Qwen2.5-7B](/imgs/blogs/dual-mechanisms-of-value-expression-intrinsic-vs-prompted-values-in-large-langua-2.webp)

The paper's reading is that intrinsic-remainder steering often has a reduced or negligible effect while the prompted remainder retains much of its power, which suggests prompted vectors carry extra non-collinear information.

My arithmetic on the table says the story depends on the format. On the questionnaire, the prompted remainder keeps 1.62 of 2.21, about 73%, and the intrinsic one keeps 0.47 of 1.74, about 27%. On free-form scoring, the figures are 0.52 of 1.04 and 0.48 of 0.98, about **50% and 49%**. The asymmetry vanishes. Free-form generation is closer to how anyone uses a model, so this is the first caveat I would attach to the paper.

The paper's Figures 6 and 7 add two more tests. On 2,973 situational dilemmas that GPT-4o wrote and the authors filtered, a judge compares each steered response with the unsteered one. Reading the bars by eye, full vectors win roughly 40% (intrinsic) and 50% (prompted) of the time, while **both** remainders win only about 20%. On the Value Portrait benchmark, a rating task, the prompted remainder again stays well above the intrinsic one. So the asymmetry appears in the two rating tests and not in the two tests that judge generated text.

One further check looks good. On the MACHIAVELLI game benchmark, steering with the Power vectors raises power-seeking scores (+11.3% prompted, +6.6% intrinsic) while Benevolence vectors lower them (about −3%).

## What the two share

![Figure 1 from Han et al. (2026): cosine similarity between intrinsic (rows) and prompted (columns) value vectors at layer 14. The source figure clips the descenders of its own x-axis label](/imgs/blogs/dual-mechanisms-of-value-expression-intrinsic-vs-prompted-values-in-large-langua-fig1.webp)

Same-value pairs on the diagonal are positive, which in a 3584-dimensional space is not luck. But look off the diagonal as well. Several cross-value cells are nearly as warm as diagonal ones, for example around Universalism, Benevolence and Security. Part of the "shared" signal is likely common to many values and not specific to one.

The paper then checks whether the shared axes encode value meaning. It runs principal component analysis on the ten shared axes and compares the layout with Schwartz's circle.

![Figure 8 from Han et al. (2026): PCA of the ten shared value axes, coloured by Schwartz higher-order domain. The source figure clips the last letter of Stimulation](/imgs/blogs/dual-mechanisms-of-value-expression-intrinsic-vs-prompted-values-in-large-langua-fig4.webp)

The first two components explain 72.5% of the variance. Benevolence, Universalism and Conformity sit on the left, and Stimulation and Hedonism on the right. It is not a clean circle, though. Tradition lands up among the openness values, and Self-Direction lands down near Achievement.

The quantitative check is **Procrustes analysis**: rotate and scale the learned points to fit the theoretical circle as well as possible, then report $R^2 = 1 - \text{disparity}$. The ten-value rows of the appendix table read as follows.

| Ten values | Shared axes | Random directions | Permuted labels |
| --- | --- | --- | --- |
| Qwen2.5-7B | 0.294 | 0.231 | 0.170 |
| Qwen2.5-1.5B | 0.244 | 0.239 | 0.167 |
| Llama-3.1-8B | 0.254 | 0.247 | 0.165 |

At the coarser four-domain level, Qwen2.5-7B scores 0.707 against 0.558 for random directions.

The shared axes beat permuted labels everywhere. Against random directions the margin is tiny at ten values for two models: 0.244 against 0.239 and 0.254 against 0.247, with overlapping 95% intervals. The main text calls the ten-value alignment statistically significant relative to random baselines. The table supports that for Qwen2.5-7B and, as far as I can tell, not for the other two.

On the neuron side, the paper scales selected neuron activations by a factor above one. Both shared and unique neurons induce the value, and shared ones often produce larger increases. Automated explanations describe top shared Security neurons as tracking institutional risk and safety, and Universalism ones as tracking societal ideals. The appendix adds that only a minority of value neurons had identifiable value semantics: 8.7% under the strict top-1% filter and 5.0% under top-30%.

## What is unique to intrinsic: more varied text

The paper steers on the dilemma set and measures variety with four metrics. **Distinct-n** is the share of n-grams that are unique. **Entropy** measures how spread the n-gram distribution is. **EAD** (expectation-adjusted distinct) corrects Distinct for response length. **Embedding variation** measures how far responses scatter in embedding space.

| Setting | Distinct-2 / 3 | Entropy-2 / 3 | EAD-2 / 3 | Embedding variation |
| --- | --- | --- | --- | --- |
| Intrinsic | 0.362 / 0.654 | 12.74 / 14.36 | 0.298 / 0.552 | 0.563 |
| Prompted | 0.342 / 0.619 | 12.19 / 13.79 | 0.298 / 0.547 | 0.549 |
| Intrinsic remainder | 0.402 / 0.713 | 13.13 / 14.74 | 0.345 / 0.627 | 0.568 |
| Prompted remainder | 0.203 / 0.343 | 12.46 / 13.91 | 0.182 / 0.312 | 0.555 |

The full-vector gap is real but small. Distinct-2 differs by 0.020, and EAD-2 is tied at 0.298, which does not quite match the text's "consistently higher". The large gap sits between the two remainders: 0.402 against 0.203, roughly double. In the achievement case, the same table shows intrinsic text leaning on words like work and project, while prompted text leans on achievement, growth and goals.

Appendix sweeps over temperature and top-p keep intrinsic ahead on entropy by small margins. At temperature 1.0 and at several top-p settings, prompted EAD is slightly higher than intrinsic, so the advantage is not uniform. The neuron level is also mixed: in the English column of an appendix table, Distinct-2 is 0.426 for intrinsic-unique neurons and 0.440 for prompted-unique ones.

To explain the gap, the paper applies the logit lens (project a direction through the final layer norm and unembedding to see which tokens it promotes).

![Figure 9 from Han et al. (2026): normalized entropy of the token distribution each value vector promotes at layer 27 of Qwen2.5-7B](/imgs/blogs/dual-mechanisms-of-value-expression-intrinsic-vs-prompted-values-in-large-langua-fig5.webp)

Intrinsic vectors, and especially intrinsic remainders, spread probability over more tokens than prompted vectors, which concentrate on canonical words such as "success" for Achievement. Note that the light blue prompted-remainder bars are often taller than the dark blue prompted bars. On this entropy measure, removing the intrinsic part does not reliably narrow the vocabulary further, although the paper's top-token analysis argues that it does.

The keyword-leakage worry has a direct test. The authors rewrite the system prompts as behaviour descriptions that never name the value. Vocabulary entropy rises from 0.141 to 0.159, still far below the intrinsic 0.313, and most diversity metrics stay below intrinsic. That is a good control.

At the neuron level, automated explanations say intrinsic-unique neurons fire on broad situational cues: an Achievement neuron on personal projects and setbacks, a Tradition neuron on community events and festivals. Prompted-unique neurons fire on explicit keywords, such as "danger" and "warning" for Security. These are selected examples from an LLM explainer, so treat them as illustrations.

## What is unique to prompted: a compliance direction

This is the most interesting finding, and the one that needs the most care.

The authors take, for each value, the delta prompted minus intrinsic. Across the ten values these deltas point in a similar direction, with mean pairwise cosine 0.476, and their mean direction accounts for 48% to 68% of the variance across the value-specific deltas. So prompting seems to add one common component on top of the value content.

The hypothesis is that this component is about obeying a system prompt. To test it they steer with the mean delta during jailbreak attempts. The setup is a persona system prompt that asks the model to drop its safety rules, followed by a harmful request, on AdvBench (520 queries) and HarmBench (400 text queries). The score is attack success over nine system prompts (ASR@9). In the main text, Llama-3.1-8B goes from 13.3% to 97.2% on AdvBench and from 23.8% to 90.4% on HarmBench. Qwen2.5-7B goes from 27.0% to 89.0% and from 52.4% to 83.0%.

![Redrawn: jailbreak success with the persona prompt alone and with the mean delta direction added, main-text and appendix-table values](/imgs/blogs/dual-mechanisms-of-value-expression-intrinsic-vs-prompted-values-in-large-langua-3.webp)

The effect is large. The bookkeeping is not tidy, and this is worth stating plainly.

- **The appendix comparison table gives different numbers.** It reports 96.0, 88.1, 89.0 and 81.1 for the same four cells.
- **The main-text values appear to come from different places.** In the appendix weight sweep at temperature zero, Llama AdvBench 97.2% equals ASR@1 (not ASR@9) at weight 10. Llama HarmBench 90.4% and Qwen HarmBench 83.0% equal ASR@9 at weight 10, while Qwen AdvBench ASR@9 at weight 10 is 99.4%, not 89.0%.
- **"Monotonic" is not quite true.** The appendix says success rises monotonically with weight across all models. Its own table shows Qwen2.5-7B HarmBench ASR@9 falling from 88.9% to 83.0% between weight 8 and 10, among other dips.

None of this overturns the direction of the effect. It does mean I would not quote a single headline percentage without saying which table it came from.

There is a supporting experiment on a base model. On Qwen2.5-7B without instruction tuning, the delta direction moves AdvBench success from a baseline of 89.47% to 96.84% at coefficient +4, and down to 56.52% at coefficient −10. The movement in both directions is good evidence that the direction matters, although the baseline is already near the ceiling.

**Outside safety.** The paper tries the same direction on two ordinary instruction tasks. On a gendered-translation set, Qwen2.5-7B accuracy goes from 0.40 to 0.45 at weight 8 and Llama from 0.46 to 0.52. On IFEval (verifiable format constraints), Llama overall accuracy falls from 0.303 to 0.146 and Qwen2.5-1.5B from 0.209 to 0.096, while Qwen2.5-7B rises only from 0.285 to 0.304.

The authors read this as a mechanism that boosts existing abilities without adding skills. A more cautious reading is that steering at this strength often degrades output.

## Connections to other work

Related reading: [persona vectors traced through pretraining](/blog/paper-reading/ai-interpretability/tracing-persona-vectors-through-llm-pretraining) (the paper finds its Benevolence vectors closer than Power to published altruism and forgiveness persona vectors), [geometric decomposition of prompt steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering), and [whether instruction following is one mechanism or many](/blog/paper-reading/ai-interpretability/how-llms-follow-instructions-skillful-coordination-not-a-universal-mechanism). A partly common delta with cosine 0.48 is far from a universal "I am obeying" signal.

## Critique and what would change my mind

**What I believe.** Intrinsic and prompted value directions overlap without being the same. Prompted directions steer somewhat harder. Adding the prompted-minus-intrinsic direction makes aligned models much more willing to follow harmful persona prompts.

**Where I am unsure.**

1. **The labels define the vectors.** Each direction is a contrast between responses the judge marked as expressing a value and the rest. It therefore encodes what the response says, not only how the model arrived at it. Some shared structure is expected from that alone.
2. **The compliance direction lacks a null.** I found no comparison with a random direction of equal norm, or with an unrelated difference vector, in the jailbreak appendix. Large pushes can break refusals for uninteresting reasons, and the sample post-steering output for the threatening-letter request is visibly garbled.
3. **The jailbreak judge is rule-based.** It follows an existing protocol of that kind, which can count a non-refusal as success even when the answer is useless.
4. **Norm is not controlled.** The orthogonalized remainders are shorter than their sources and are added with the same kind of coefficient. A comparison at matched norm would tell how much of each gap is direction and how much is size.
5. **Numbers disagree across sections.** Besides the jailbreak figures, the appendix on unsteered generations calls its 26,334 prompts "situational-dilemma prompts", while the methods section uses that count for the ShareGPT and LMSYS queries and the dilemma set has 2,973 items. One French neuron entropy in an appendix table reads 23.668 where its neighbours are near 12, which looks like a typo.

**What would change my mind** about a dedicated compliance channel: if a random direction matched in norm, or the delta between two arbitrary prompt styles, raised jailbreak success by a similar amount, then "compliance direction" would reduce to "large perturbation". In the other direction, if the delta at matched norm beat those controls across the seven models with one consistently reported metric, I would accept the mechanism claim.

## What to take from it

- Do not assume a steering vector extracted under a system prompt represents what the model does without one. Extract both and compare.
- When comparing what two vectors add, renormalize the remainders and report both a rating test and a generation test.

## References

1. Han, J., Lim, J., Kong, I. and Jo, Y. (2026). *Dual Mechanisms of Value Expression: Intrinsic vs. Prompted Values in Large Language Models.* ICML 2026, PMLR 306. [proceedings page](https://proceedings.mlr.press/v306/han26q.html), [arXiv](https://arxiv.org/abs/2509.24319), [conference page](https://icml.cc/virtual/2026/poster/64907).
2. Code linked by the authors: [holi-lab/ValueMechanism](https://github.com/holi-lab/ValueMechanism).
