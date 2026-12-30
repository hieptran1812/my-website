---
title: "Temporal Features in Transcoders: How Small LLMs Know Which Year You Mean"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "A close reading of an EMNLP 2026 Findings paper that traces year-aware factual recall to individual transcoder features in Gemma 2 2B, LLaMA 3.2 1B and Qwen3-4B, then tests them by ablation and steering."
tags: ["paper-reading", "mechanistic-interpretability", "transcoders", "attribution-graphs", "factual-recall", "temporal-reasoning", "activation-steering", "large-language-model", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Identifying Temporal Features within Transcoders for Time Sensitive Factual Recall"
  authors: "Sanjay Govindan, Maurice Pagnucco, Yang Song"
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.1442/"
---

> [!tldr]
> - **Claim.** When a small language model answers "In 2024, who won X?", the year is handled by individual features inside its MLP layers, which can be found with transcoders and attribution graphs.
> - **Three feature types.** Generic "this is a year" features, year-specific features, and a subset of the latter that also fire on people and events from a period.
> - **Causal test.** Flipping 31 generic features in Gemma 2 2B moves answer preference from the explicit-year answer toward the "most recent" answer, but accuracy falls hard.
> - **Where it fails.** Steering toward a year works weakly and unevenly, and several numbers in the text and the tables do not agree with each other. Read the mechanism as a lead, not a settled circuit.

Ask a model "Who is the president of the United States?" and it has to pick a year before it can pick a name. Its training text contains many correct answers to that sentence, one for each period. Ask "In 2024, who is the president?" and the year is handed to it, so the job becomes reading that year and using it.

Where inside the network does that reading happen? Earlier work pointed at attention heads and whole MLP layers. This paper, by Sanjay Govindan, Maurice Pagnucco and Yang Song of UNSW, asks which individual features inside the MLPs carry the year. I read the ACL Anthology version, including the appendix.

## The setup: three ways to ask the same fact

The authors built a dataset called ChronosAlign from Wikidata and Wikipedia text and tables. It holds about 26k time-sensitive questions with up to 500k question and answer pairs from 2010 to 2025. The core experiments use 2020 to 2024, which gives about 14k unique questions and about 70k pairs.

Each fact can be asked three ways, and the whole paper rests on the contrast between them.

| Form | Example from the paper | What the model must supply |
| --- | --- | --- |
| Invariant | "Who won the MTV Europe Music Award for Best Video?" | No time condition at all |
| Relative | "Who recently won the MTV Europe Music Award for Best Video?" | Its own idea of "now" |
| Explicit | "In 2024, who won the MTV Europe Music Award for Best Video?" | Use the stated year |

If a feature really encodes the year, breaking it should push the model away from the explicit behaviour and toward the invariant or relative one. That is the logic of the causal tests later on.

Three models are studied: Gemma 2 2B (the main one), LLaMA 3.2 1B and Qwen3-4B. For graph building, the authors keep only questions the model answers with high probability (thresholds 0.9 for Gemma and Qwen, 0.7 for LLaMA). They sample up to 20 cases per domain (sport, politics, culture) across the years.

![Figure 1 from Govindan et al. (2026): dataset to question pairs, attribution graphs, feature validation on period-specific text, and interventions](/imgs/blogs/identifying-temporal-features-within-transcoders-for-time-sensitive-factual-reca-fig1.webp)

## Technique 1: transcoders, a readable stand-in for an MLP

**The problem.** A neuron in an MLP layer usually responds to several unrelated things. Saying "this layer matters for dates" tells you little, because the layer also does a hundred other jobs.

**The intuition.** Imagine a crowded switchboard where every wire carries several conversations. A transcoder rebuilds the switchboard with far more wires, so that each wire carries roughly one conversation, and only a few are live at any moment.

**The mechanism.** A transcoder is trained to take the same input as an MLP block and reproduce its output, through a much wider hidden layer that is kept mostly zero. It differs from a sparse autoencoder, which reconstructs its own input. A transcoder imitates the computation, so its features sit on the path from input to output. There is a longer walk-through in [Transcoders Find Interpretable LLM Feature Circuits](/blog/paper-reading/ai-interpretability/transcoders-find-interpretable-llm-feature-circuits).

**The math.** The paper writes it as two lines:

$$
\mathbf{f} = \sigma(W_{\text{enc}}\mathbf{x} + \mathbf{b}_{\text{enc}})
$$

$$
\hat{\mathbf{y}} = W_{\text{dec}}\mathbf{f} + \mathbf{b}_{\text{dec}}
$$

Here $\mathbf{x}$ is the input to the MLP sublayer, $W_{\text{enc}}$ and $\mathbf{b}_{\text{enc}}$ are the encoder matrix and bias, and $\sigma$ is a sparsifying nonlinearity (typically ReLU). The vector $\mathbf{f}$ holds the feature activations. $W_{\text{dec}}$ and $\mathbf{b}_{\text{dec}}$ map those activations to $\hat{\mathbf{y}}$, the imitation of the MLP output.

**A tiny example (mine).** Suppose there are three features and, on the token "2024", the encoder gives raw values $(2, -1, 0.5)$. ReLU turns that into $\mathbf{f} = (2, 0, 0.5)$. The output is then two times decoder column one plus half of decoder column three. The second feature contributes nothing, so you can ignore it for this token.

**Where it can fail.** The imitation is not exact. The paper reports how much of the original computation the graph built from each model's transcoders accounts for, averaged over 2020 to 2024.

| Model | Replacement score | Completeness score |
| --- | --- | --- |
| Gemma 2 2B | 0.731 | 0.929 |
| LLaMA 3.2 1B | 0.599 (the five yearly values average 0.603, by my count) | 0.876 |
| Qwen3-4B | 0.461 | 0.884 |

Roughly speaking, more than half of Qwen's replacement score is missing. Anything learned about Qwen through this lens comes with that hole.

## Technique 2: attribution graphs and influence scores

**The problem.** A single prompt lights up thousands of features. You need a rule for which ones mattered to the answer.

**The intuition.** Think of water flowing through pipes to a tap. A pipe far upstream matters to the extent that water from it eventually reaches the tap, through whatever route.

**The mechanism.** Following the circuit-tracing recipe of Ameisen and colleagues, the authors freeze the nonlinear parts such as attention patterns and layer normalisation. What remains is linear, so the effect of one node on another is a single edge weight, and the effect over long routes is a sum of products of edge weights.

**The math.** With $A$ the adjacency matrix of edge weights, the total influence through paths of any length is

$$
B = A + A^2 + A^3 + \cdots = (I - A)^{-1} - I
$$

$A^2$ counts two-step paths, $A^3$ three-step paths, and so on. The closed form holds when the series converges. Each node then gets a score weighted by how likely each output token was:

$$
S_i = \sum_j p_j B_{ij}, \qquad p_j = \frac{e^{z_j}}{\sum_k e^{z_k}}
$$

Here $i$ is a node, $j$ runs over output logits, $z_j$ is a logit, $p_j$ its softmax probability, and $B_{ij}$ the total influence of node $i$ on logit $j$.

**A tiny example (mine).** Feature $u$ feeds feature $v$ with weight 0.5, $v$ feeds the answer logit with weight 0.8, and $u$ also feeds the logit directly with weight 0.2. The total influence of $u$ is $0.2 + 0.5 \times 0.8 = 0.6$, three times its direct edge. A method that only looked at direct edges would have undervalued it.

**Where it can fail.** Freezing attention means the graph tells you what information moved and not why it moved. The authors say this plainly, and it matters later, when steering underperforms.

After scoring, the initial set is around 17,000 candidate nodes per temporal prompt. The authors then look only at the positions of the year tokens (the "2020" in "In 2020 ...") to keep out features that respond to the topic of the question.

## Technique 3: sorting features by where they recur

**The problem.** A high influence score says a feature mattered for one question. It does not say the feature is about time.

**The intuition.** If you overlay many graphs, a feature that shows up under every year is probably about "a year is here". One that shows up only under 2024 questions is probably about 2024.

**The math.** Let $\mathcal{G} = \{G_1, \ldots, G_n\}$ be the graphs and $N_i$ the node set of graph $G_i$. The paper defines two sets:

$$
C_y = \bigcap_{G_i \in \mathcal{G},\; \text{year}(G_i) = y} N_i, \qquad C_t = \bigcap_{i=1}^{n} N_i
$$

$C_y$ is the set of nodes present in every graph for year $y$, the paper's "common to the year" features. $C_t$ is the set present in every graph whatever the year, the "common temporal" features.

![Illustrative grid of features against four prompts, showing which rows are common temporal, common to a year, chrono-semantic or discarded](/imgs/blogs/identifying-temporal-features-within-transcoders-for-time-sensitive-factual-reca-1.webp)

The grid is my schematic, not data. As written, $C_y$ does not exclude nodes that also sit in $C_t$, although the prose says year features activate "only for specific year". Presumably $C_t$ is subtracted.

A third class, **chrono-semantic** features, is a subset of the year features whose descriptions link the year to content. The examples given are L7F6200 ("coronavirus pandemic"), L4F14100 ("names of politicians and celebrities") and L14F13483 ("stock market activity and economic indicators"). Read "L7F6200" as layer 7, feature 6200.

To pick out the most influential ones in higher layers, the authors use an outlier rule on the edge weights within each year:

$$
\left| w_{f,y} - \mu_y \right| \geq k\,\sigma_y, \qquad k = 2.5
$$

Here $w_{f,y}$ is the weighted activation of feature $f$ in year $y$, and $\mu_y$ and $\sigma_y$ are the mean and standard deviation across features in that year. The authors add a caveat I want to keep: which features get called "semantic" depends on automatically written feature descriptions from Neuronpedia, which can change.

## What the features look like

![Figure 2 from Govindan et al. (2026): temporal nodes by layer and average activation for each year, with the common temporal nodes in the last column](/imgs/blogs/identifying-temporal-features-within-transcoders-for-time-sensitive-factual-reca-fig2.webp)

In Gemma 2 2B, the common temporal features sit in layers 4 to 7. Their descriptions read like "years starting with 20" or "four-digit numbers representing years". Year-specific features start at layer 4 and reach layer 14.

The authors draw two conclusions from the overlap.

- **Parallel, not a clean pipeline.** You might expect "this is a year" first, then "which year", then "what happened then". Instead the generic and year-specific features appear together in layers 4 to 7.
- **Meaning appears early.** Names of public figures show up at layer 4 and pandemic language by layer 7, before the higher layers where one would expect such content.

Figure 2 also shows more year nodes between layers 8 and 14 for later years. The authors connect this to the model approaching the end of its training data. That is a plausible reading, though no experiment isolates it.

![Figure 3 from Govindan et al. (2026): mean edge weight by year for high-layer Gemma 2 features, showing several overlapping peaks](/imgs/blogs/identifying-temporal-features-within-transcoders-for-time-sensitive-factual-reca-fig3.webp)

Figure 3 is the most suggestive picture in the paper. Several layer 14 features each have their largest edge weight in a different stretch of years: L14F9976 is strong for 2015 to 2019, L14F1622 peaks around 2019, and L14F13483 is strong around 2022 and 2023. Feature L13F2232 goes slightly negative and keeps falling.

To test whether these are really period markers, the authors asked Google Gemini 3 for lists of iconic places, people and events from each year from 2015 to 2024, then measured each feature's average activation on those tokens and rescaled it between 0 and 1.

![Figure 4 from Govindan et al. (2026): normalised activations of four layer 14 features on period-specific text, 2015 to 2024 plus an invariant column](/imgs/blogs/identifying-temporal-features-within-transcoders-for-time-sensitive-factual-reca-fig4.webp)

The heatmap shows bands that slide forward in time: 9976 early, 1622 around 2019, 7958 around 2021, 13483 around 2022 and 2023. The invariant column stays at zero. So text about a period, with no year written in it, lights up a feature that the year prompts also use. The authors call these **temporal anchors**.

![Layer map of Gemma 2 2B showing transcoder temporal features from layer 4 to 14 beside the attention heads and MLP found by the component-level method](/imgs/blogs/identifying-temporal-features-within-transcoders-for-time-sensitive-factual-reca-4.webp)

Two caveats apply to the heatmap. The rows are normalised per feature, so a weak and a strong feature look the same. And the reference text was generated by another model, with no control for how often each period's names appear in general web text. Qwen3-4B shows a similar pattern, inverted (highest on invariant text). LLaMA 3.2 1B shows only a jagged, limited relationship.

## Intervening: what Equation 11 does

**The problem.** A feature that correlates with a year might still play no part in the answer.

**The intuition.** Reach into the running model, change that one feature, and see whether the answer changes in the direction you predicted.

**The math.** Ablation and steering share one formula:

$$
A_{p,l} = m \cdot (a + n_{p,l})
$$

Here $p$ is the token position, $l$ the layer, $n_{p,l}$ the original activation, $a$ an additive offset, $m$ a multiplier, and $A_{p,l}$ the value written back. The appendix gives the settings below. The intervention covers every token except the last two, the "Answer:" block.

| Model | Ablation $(a, m)$ | Steering $(a, m)$ |
| --- | --- | --- |
| Gemma 2 2B | 1, −2 | 1, 5 |
| LLaMA 3.2 1B | 0, −1 | 0.5, 5 |
| Qwen3-4B | 0.5, −1 | 1, 2 |

![Line chart of written activation against original activation for the unchanged, ablation and steering settings used on Gemma 2 2B](/imgs/blogs/identifying-temporal-features-within-transcoders-for-time-sensitive-factual-reca-2.webp)

The Gemma settings are stronger than the word "ablation" suggests. This is my reading of the formula. With $a = 1$ and $m = -2$, a feature that was off ($n = 0$) is written as −2, not left at zero. A feature that was at 3 becomes −8. If applied as printed, this is a negative push at every covered position, on features that would normally never go negative. Steering has the mirror property: an inactive feature is set to 5.

That changes how to interpret a positive result. It shows the decoder directions of these features can move the answer. It does not by itself show that the model's ordinary, mostly zero use of them is what decides.

**The metrics.** The paper tracks two probability gaps. **rve** is the probability of the relative answer minus the probability of the explicit answer. **ive** is the same with the invariant answer. Negative means the model prefers the explicit-year answer. Positive means it has drifted to the other framing. It also reports F1 against model-generated answers of each type, to check that the output is still a sensible answer.

All intervention tests use 100 random high-confidence questions that were not used to build the graphs.

## Ablation: the year preference flips, and accuracy pays

![Table 1 from Govindan et al. (2026): F1 and rve for Gemma 2 2B under targeted and random ablation, 2020 to 2024](/imgs/blogs/identifying-temporal-features-within-transcoders-for-time-sensitive-factual-reca-fig5.webp)

The main result ablates all 31 common temporal features in Gemma 2 2B, compared with ablating 31 arbitrary features.

| Year | Explicit F1, no intervention | F1, targeted | F1, random | rve before | rve targeted | rve random |
| --- | --- | --- | --- | --- | --- | --- |
| 2020 | 0.908 | 0.381 | 0.736 | −0.052 | +0.035 | −0.048 |
| 2022 | 0.917 | 0.302 | 0.813 | −0.051 | +0.045 | −0.047 |
| 2024 | 0.903 | 0.493 | 0.779 | −0.012 | +0.012 | −0.006 |

![Before and after dumbbell chart of rve by year, for ablating common temporal features and for steering with year features](/imgs/blogs/identifying-temporal-features-within-transcoders-for-time-sensitive-factual-reca-3.webp)

The left panel is the cleanest evidence in the paper: rve turns positive in every year under targeted ablation and barely moves under random ablation. Three things temper it.

1. **The size is small.** A shift from −0.05 to +0.04 in a probability gap is a change of about 9 to 12 points in most years, and only 2 in 2024 (my subtraction).
2. **Accuracy collapses.** Targeted ablation F1 is below the relative-question baseline (0.381 against 0.514 in 2020). The model does not turn into a good "most recent" answerer. The authors report probability leaking to answers that are none of the three types.
3. **Random ablation is not free either.** Explicit F1 drops from 0.908 to 0.736 in 2020 by touching arbitrary features with the same strong setting. A part of the targeted drop is likely generic damage.

The authors' conclusion is that these features are necessary for explicit-year recall but not sufficient to realign the model. I would say the data support "these directions shift the preference", with "necessary" still open given the negative-write setting.

The appendix adds two useful probes. Keeping only the top five common temporal features (led by L4F15166, L4F9816 and L4F6098) moves rve to about zero, between 0.000 and 0.003 in four years and −0.006 in 2021, with targeted F1 of 0.56 to 0.67. That is less damage and less flip. And ablating the higher-layer features (layer 12 and up) gives F1 of 0.44 to 0.68, with positive rve from 2020 to 2023.

The text says this higher-layer ablation inverts both rve and ive. The appendix table shows ive slightly negative in 2022 and 2024, and rve at −0.001 in 2024. The claim holds for most years, not all.

## Steering: weaker, and the numbers disagree

Steering amplifies the roughly 40 year features for a target year while the question is phrased as relative. Success means rve goes down (toward explicit) and F1 rises toward the explicit score.

| Year | Relative F1 | Explicit F1 | Steered F1 | rve before | rve steered |
| --- | --- | --- | --- | --- | --- |
| 2020 | 0.071 | 0.351 | 0.177 | 0.063 | −0.030 |
| 2021 | 0.085 | 0.370 | 0.157 | 0.073 | 0.002 |
| 2022 | 0.020 | 0.416 | 0.151 | 0.069 | 0.013 |
| 2023 | 0.046 | 0.320 | 0.209 | 0.068 | −0.068 |
| 2024 | 0.081 | 0.148 | 0.093 | 0.041 | 0.041 |

F1 rises in every year but stays well below the explicit score, and 2024 barely changes. The baselines here (relative F1 of 0.02 to 0.09) are far from the ones in the ablation table (0.43 to 0.55), so the two tables are clearly run on different question sets or scoring. The paper does not spell out the difference.

There are also two places where the description does not match.

- The prose says steering "shifts probabilities by 0.002 to 0.011 across years". The rve columns above move by as much as 0.136 (2023) and by 0.000 (2024), by my subtraction.
- The caption says steering used layers above 7, while the parameter table in the appendix lists layer 4 as the first layer for Gemma. A second appendix table for steering with year features also has different numbers from this one.

The authors' reasons seem sensible: one static value is pushed into nearly every token, the relative wording stays in the prompt, and attention is untouched. Scaled and subtractive steering at layer 12 and up gives mixed results and does not carry over to the wider dataset.

## Across models and across prompts

**LLaMA 3.2 1B.** Under common-feature ablation, rve moves from between −0.09 and −0.05 to between −0.03 and +0.01. F1 sits between 0.38 and 0.65. The preference weakens, rising above zero in three years, and only by 0.011 at most.

**Qwen3-4B.** rve moves from between −0.17 and −0.10 up toward zero, but stays negative in four of five years. The authors suggest the low replacement score, or a different design: Gemma's late features add weight to a period, while Qwen's largest late features carry negative weights, as if ruling periods out. The additive against subtractive story is interesting and, so far, untested.

**Invariant tasks.** The authors ran common-feature ablation on Commonsense and GSM8K. Gemma and LLaMA barely change, or even rise (Gemma GSM8K F1 goes from 0.262 to 0.307). Qwen drops sharply, from 0.515 to 0.310 on GSM8K. So on Qwen the ablated set is not specific to time.

**Moved year phrase.** With the year at the end of the question, Gemma's rve still turns positive in all five years. This is a useful check that the features are not tied to the sentence opening.

**A second dataset.** The paper also tests on Taqa, an independent temporal question set, for 2004, 2015 and 2020 to 2022. Here I found a problem. The appendix table for Gemma 2 2B and the one for Qwen3-4B are identical in every cell, including F1 (0.168, 0.226, 0.157, 0.159, 0.140) and the new rve values. Two different models cannot plausibly produce that. One is very likely a copy of the other, so I would not rely on either until it is corrected.

## The claim about what older methods miss

The abstract says transcoders reveal higher-layer temporal components that are invisible to EAP-IG, a method that scores whole components such as attention heads and MLP layers by integrated gradients.

The appendix is more nuanced. When the authors reran the earlier temporal-head study on Gemma 2 2B, they found temporal attention heads A0H7, A2H3 and A7H4 (layer and head), and also noted the layer 14 MLP node (M14), which shows up for both time-sensitive and invariant questions. So the component method did see layer 14. What it could not do was say which features inside it mattered, or why. For LLaMA 3.2 1B and Qwen3-4B, it found no apparent temporal heads.

The fair version of the claim is that transcoders resolve layer 14 into year-specific features that a component score leaves folded together. That is still a real contribution.

## Critique

**What is strong.** The feature level suits the question: "layer 14 matters" becomes "these four features cover different year ranges", which can be checked. The anchor test uses text without years, so a mere digit detector would fail it. Random-feature and rephrased-prompt controls are included, and weak results are reported.

**What is weak.**

- The strong intervention settings (negative multiplier with an additive offset) make it hard to separate removing a feature from injecting a new direction. A plain zero ablation of the 31 features would be the natural first row, and the main results do not include it.
- No error bars or seeds. The tests use 100 questions, and several gaps are a few hundredths.
- Ablation F1 in the main table (0.381 in 2020) does not match the appendix table for the same setting (0.324 in 2020), although the rve values match. The main text says 31 common temporal features, while an appendix node count lists 28 and 30.
- Intervention parameters differ per model and come from a limited grid search, so cross-model comparisons are loose.

**What would change my mind.** I would treat these features as a necessary part of year-aware recall if zero-ablating them (no offset, no negative multiplier) still turned rve positive on a held-out set, while ablating frequency-matched and layer-matched random features did not, and if the loss in invariant-task F1 stayed near zero on all three models. If zero ablation did nothing, I would read the current result as steering by a new direction, not evidence about the model's own computation.

## What to take away

The paper gives you a concrete place to look: year-generic features in early-middle layers and a handful of period anchors around layer 14 of Gemma 2 2B. It does not yet give a reliable knob for setting the year. I suspect the missing piece is on the attention side.

Related: [Do All Autoregressive Transformers Remember Facts the Same Way?](/blog/paper-reading/ai-interpretability/do-all-autoregressive-transformers-remember-facts-the-same-way-a-cross).

## References

- Govindan, Pagnucco, Song. [Identifying Temporal Features within Transcoders for Time Sensitive Factual Recall](https://aclanthology.org/2026.findings-emnlp.1442/). Findings of EMNLP 2026. Code: https://github.com/sg-sy/timewarp-temporaltranscoder
- [Transcoders Find Interpretable LLM Feature Circuits](/blog/paper-reading/ai-interpretability/transcoders-find-interpretable-llm-feature-circuits)
- [Time Travel Engine: ordered temporal geometry for era-level steering](/blog/paper-reading/ai-interpretability/time-travel-engine-ordered-temporal-geometry-enables-era-level-historical-steeri)
