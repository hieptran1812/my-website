---
title: "Controllable LLM Reasoning With SAE Steering: Picking Features by What They Make the Model Say"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How SAE-Steering finds sparse autoencoder features that push a reasoning model into backtracking or verification, what its tables show, and why a last-layer intervention deserves a second look."
tags: ["paper-reading", "interpretability", "sparse-autoencoders", "activation-steering", "reasoning-models", "logit-lens", "chain-of-thought", "acl-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Controllable LLM Reasoning via Sparse Autoencoder-Based Steering"
  authors: "Yi Fang, Wenjie Wang, Mingfeng Xue, Boyi Deng, Fengli Xu, Dayiheng Liu, Fuli Feng"
  venue: "ACL 2026 (long paper, read from the ACL Anthology PDF)"
  url: "https://aclanthology.org/2026.acl-long.974/"
---

> [!tldr]
> - **Claim.** A reasoning model's strategies, such as backtracking or checking an answer a second way, can be switched on by adding one sparse autoencoder (SAE) feature direction to its residual stream.
> - **Method.** Recall candidate features by the words their decoder direction would boost, then rank the survivors by actually steering with them and asking an LLM judge.
> - **Headline numbers.** Averaged over two 8B models and five strategies, control effectiveness is 0.76 on AIME and 0.87 on GPQA, against 0.62 and 0.72 for contrastive vector steering.
> - **Most useful extra.** On previously wrong answers, extending the reasoning with steering fixes 6% to 33% of them.
> - **My main caveat.** The main experiments steer at the last layer. If that means the output of the final block, then at temperature zero the intervention picks the same tokens as a fixed bias on the output scores, and the paper does not test that simpler control.

A reasoning model solving a geometry problem computes an area, writes "Wait", and then checks its arithmetic. The arithmetic was fine. The mistake was that the question also asked for a length, and no amount of recomputing the area will find that.

What you would like is a handle that says "go back and read the problem again". This paper, from a team at the University of Science and Technology of China, Zhongguancun Academy and Tsinghua, builds that handle out of sparse autoencoder features. The authors call the pipeline **SAE-Steering**, and I read the ACL 2026 version from the ACL Anthology.

![Diagram of a geometry problem where the uncontrolled model rechecks a calculation, while adding a problem-understanding control makes it notice the missed length requirement](/imgs/blogs/controllable-llm-reasoning-via-sparse-autoencoder-based-steering-fig1.webp)

*The motivating picture: the same flawed reasoning trace can continue in six directions depending on which strategy is pushed. Figure 1 from Fang et al. (ACL 2026).*

The figure is an illustration, not a logged run. It does state the goal precisely, though: intervene on the *kind* of next step, not on the content of the answer.

## The problem: strategies are tangled in the hidden state

The paper works with five strategies, chosen because they are frequent and well studied. It says the method is not specific to them.

| Strategy | Short name | What it looks like in a trace |
|---|---|---|
| Problem Understanding | PU | restating the question and its constraints |
| Procedural Planning | PP | outlining the next sub-tasks |
| Backtracking | BK | spotting a mistake and reverting |
| Multi-Perspective Verification | MV | checking a result by another route |
| Hypothesis Reasoning | HR | "suppose that", then testing it |

Two families of control already exist. **Prompt-based** methods write an instruction into the prompt or into the middle of the reasoning. The paper argues these fail often, because a long context or a trained habit overrides the instruction.

**Activation-based** methods add a vector to the model's internal state. The usual recipe, often called difference of means, is to collect examples that show a behavior and examples that do not, average the activations of each group, and subtract. The difference is the control vector.

The trouble is in the examples. It is hard to write a pair of reasoning traces that differs in backtracking and in nothing else. A trace that backtracks also tends to be longer, to verify more and to hedge more, so the difference vector carries all of that.

![Two-panel sketch comparing a contrastive-pair control vector that points between backtracking and verification with a single SAE feature that points almost entirely along verification](/imgs/blogs/controllable-llm-reasoning-via-sparse-autoencoder-based-steering-1.webp)

*The geometric intuition behind the paper's argument: a contrast vector picks up several directions at once, a good SAE feature mostly one. Illustrative geometry, not measured data.*

This is the standard superposition story. A model packs more concepts than it has dimensions into its activations, so a direction computed from raw activations tends to mix concepts. An SAE tries to unpack them.

## Steering, written down

Let the model have $L$ layers, and let $x^{\ell}_t$ be the residual stream vector at layer $\ell$ and token $t$. The **residual stream** is the running vector that each transformer block reads from and adds to. Ordinary decoding leaves it alone.

Steering replaces it with a shifted copy:

$$
x'^{\ell}_t = x^{\ell}_t + \alpha \cdot \Delta x^{\ell}
$$

Here $\Delta x^{\ell}$ is the control vector and $\alpha$ is a scalar strength. The shift is applied at every decoding step for $T$ consecutive tokens, not only once at the end of the prefix.

Think of it as a hand resting on a steering wheel, not a single nudge. A one-token push would be diluted quickly. A sustained push keeps the sampled tokens leaning one way, and each sampled token then conditions the next.

For a tiny example, take a two-dimensional state $x = (2, 1)$ and a unit feature direction $f = (0, 1)$. With $\alpha = {3}$ the steered state is $(2, 4)$. The first coordinate is untouched, and everything downstream sees a state that reads much more strongly along $f$.

## The dictionary: a TopK sparse autoencoder

An SAE is a small encoder and decoder trained to rebuild an activation from a few active parts. Given $x \in \mathbb{R}^N$, it produces a code $z \in \mathbb{R}^M$ with $M$ much larger than $N$:

$$
z = \sigma\left(W_{\text{enc}}(x - b_{\text{dec}}) + b_{\text{enc}}\right), \qquad \hat{x} = W_{\text{dec}} z + b_{\text{dec}}
$$

The function $\sigma$ is a **TopK** activation: it keeps the $K$ largest values and sets the rest to zero. Training minimizes the reconstruction error $\lVert x - \hat{x} \rVert_2^2$ under that sparsity limit. Each column $f_i$ of $W_{\text{dec}}$ is one **feature**, a direction in the model's own space.

A useful analogy is a kitchen with tens of thousands of labelled spice jars. Any dish is described by naming the 50 jars used and how much of each. If the jars are well chosen, each one is a single flavor and you can add more of it without dragging others along.

The paper's settings are these:

| Setting | Value |
|---|---|
| Models | DeepSeek-R1-Distill-Llama-8B and Qwen3-8B |
| Activation size $N$ | ${4096}$ |
| Dictionary size $M$ | ${65536}$, an expansion factor of 16 |
| Active features $K$ | 50 |
| SAE location | the last layer |
| SAE training text | LMSYS-Chat-1M plus OpenThoughts-114K |

The steering vector is then just one column, $\Delta x = f_s$, where $f_s$ is the feature chosen for strategy $s$. The whole difficulty moves to one question. Which of ${65536}$ columns is it?

## The two-stage search

Testing every feature by steering would mean tens of thousands of generation runs per strategy, each judged by an LLM. The paper's answer is a cheap filter followed by an expensive ranking.

![SAE architecture on the left and the two-stage feature identification pipeline on the right, narrowing all features to recalled features and then to strategy-specific features](/imgs/blogs/controllable-llm-reasoning-via-sparse-autoencoder-based-steering-fig2.webp)

*The SAE and the funnel: a logit-based recall step, then a ranking by measured control. Figure 2 from Fang et al. (ACL 2026).*

One small mismatch is worth noting. The figure labels the starting pool "30k", while the implementation section says the dictionary has ${65536}$ features. The paper does not explain the difference, though counting only features that ever fire would be one possible reading.

### Stage 1: recall by what a feature would make the model say

The first stage uses the **logit lens**: read an internal vector as if it were already the final hidden state, by multiplying it with the unembedding matrix $U \in \mathbb{R}^{N \times V}$, where $V$ is the vocabulary size. Applied to every decoder column at once, this gives

$$
L = W_{\text{dec}}^{\top} U
$$

Row $L_{i,:}$ lists how much feature $i$ raises each vocabulary token's score. It costs one matrix multiplication and no forward passes.

The second ingredient is a keyword list per strategy. The authors sampled 100 Qwen3-8B responses on past AIME problems, and the first author manually collected 50 representative segments per strategy, roughly 3 to 4 hours of work in total. They then took the frequent words and pruned the neutral ones by hand.

| Strategy | Keywords used |
|---|---|
| PU | problem, question, statement, reads, says |
| PP | let, need, planning, decomposition |
| BK | earlier, previous, initial, back |
| MV | another, example, case, approach |
| HR | maybe, perhaps, assume, suppose, if |

A feature is recalled for a strategy when two conditions hold on its top-10 boosted tokens. At least $n = 2$ of them are strategy keywords, and each of those keywords has a logit contribution above $\tau = 0.1$.

![Worked grid of three made-up features and their most boosted tokens, showing one kept and two rejected by the keyword count and logit threshold rule](/imgs/blogs/controllable-llm-reasoning-via-sparse-autoencoder-based-steering-2.webp)

*The Stage 1 rule on three invented features for Multi-Perspective Verification. The rule is from the paper; the token values are made up for illustration.*

The top-10 condition is what keeps the filter specific. A feature that raises "another" a little, while raising unrelated tokens much more, never gets "another" into its top ten.

The appendix also checks sensitivity to the word list. GPT-4o, DeepSeek-V3.2 and Gemini-2.5-Flash were each asked for ten keywords for Problem Understanding, and each recovered at least three of the five human choices. The authors report that the target features were still recalled with alternative words such as "asks" and "clarify", for that one strategy.

### Stage 2: rank by measured control

Recall only says a feature writes the right words. The second stage tests behavior. For each validation prefix, the model produces a baseline continuation and a steered continuation of $T = 512$ tokens at temperature zero, and a judge says whether the steered one shows the strategy more.

The score of feature $f_j$ over the validation set $P$ is the success rate:

$$
\text{Effectiveness}(f_j) = \frac{1}{\lvert P \rvert} \sum_{p \in P} J_{p,j}, \qquad J_{p,j} \in \{0, 1\}
$$

With ten prefixes, a feature that wins the judge's vote on seven of them scores 0.7. The top-scoring feature is the one used. The validation set here is 50 responses on past AIME problems, and the selection judge is GPT-4o alone.

Choosing the strength is also empirical. The search starts at $\alpha = {15}$ and steps down by one until the output stops repeating itself, then averages across validation samples. So each feature gets its own strength, set as high as it can go without breaking the text.

## Does it steer? The main table

Testing uses 200 sampled responses from AIME 2024 and 2025, and 200 from GPQA, a graduate-level science question set. Three judges vote: GPT-4o, Gemini-2.5-Flash and DeepSeek-V3.2. Each test case applies exactly one strategy feature.

The baselines are **Logit Boosting** (raise the keyword logits directly), **Think Intervention** (insert a written instruction mid-reasoning) and **Vector Steering** (a contrast vector built from LLM-annotated reasoning steps).

![Table of control effectiveness for four methods across five strategies on two models and two datasets, with SAE-Steering highest in most cells](/imgs/blogs/controllable-llm-reasoning-via-sparse-autoencoder-based-steering-fig3.webp)

*Control effectiveness by strategy, model and dataset. Table 1 from Fang et al. (ACL 2026).*

The averages, copied from the table's last column:

| Method | AIME | GPQA |
|---|---|---|
| Logit Boosting | 0.41 | 0.49 |
| Think Intervention | 0.43 | 0.51 |
| Vector Steering | 0.62 | 0.72 |
| SAE-Steering | 0.76 | 0.87 |

SAE-Steering leads or ties in every one of the twenty cells. The tie is Procedural Planning for the Llama-based model on GPQA, where it and Vector Steering both score 0.90.

The abstract says SAE-Steering beats existing methods "by over 15%". From the averages above, the gap to Vector Steering is 14 points on AIME and 15 points on GPQA (my subtraction). "About 15 points" is the accurate reading, or roughly 21% to 23% in relative terms.

The gaps are very uneven across strategies. On Multi-Perspective Verification with the Llama-based model on GPQA, the score goes from 0.52 to 0.93. On Hypothesis Reasoning with the same model on AIME, SAE-Steering scores 0.41 against 0.39 for a written instruction, which is effectively level.

The judge pool includes the model that did the selection, which is an obvious worry. The appendix removes GPT-4o and requires both remaining judges to agree. The averages drop to 0.72 against 0.58 on AIME and 0.82 against 0.69 on GPQA, with intervals of about 0.02, so the ordering survives.

### What the judge is measuring

Human annotators labelled 200 steered outputs, 40 per strategy, with Krippendorff's alpha of 0.78 among three annotators. The LLM judges agreed with them 82% of the time.

The printed judge prompt is narrower than the prose around it. It asks the judge to count occurrences of the strategy before and after, and to output true if the count went up. "Control effectiveness" is therefore the fraction of cases where the strategy appeared more often in the next 512 tokens. It is not a measure of whether the strategy was used well.

### Why the keywords are not the whole story

If features are recalled because they boost "another", perhaps steering just makes the model say "another". The Logit Boosting baseline is the test of that, and it trails by 35 points on AIME and 38 on GPQA.

![Three reasoning traces for the same prefix showing no steering, logit boosting that inserts the word another without changing behavior, and SAE steering that switches to a different approach](/imgs/blogs/controllable-llm-reasoning-via-sparse-autoencoder-based-steering-fig4.webp)

*Boosting keywords yields "m=another value" while the model keeps testing values; the SAE feature changes the plan. Figure 3 from Fang et al. (ACL 2026).*

The case study is vivid. Boosting logits produces "let me check m=another value", which is the old verification habit with a keyword pasted in. The SAE feature produces a sentence that proposes a different line of attack.

## Which features, and which layers

The paper compares its recall step with **ReasonScore**, an earlier method from Galichin and coauthors that selects features by how strongly they activate on reasoning keywords. Both are given the same budget: 143 features in total for the Llama-based model and 357 for Qwen3-8B. Precision is the share of recalled features that successfully control a strategy.

| Recall method | R1-Llama-8B | Qwen3-8B |
|---|---|---|
| ReasonScore | 0.33 ± 0.08 | 0.27 ± 0.04 |
| SAE-Steering Stage 1 | 0.61 ± 0.08 | 0.52 ± 0.05 |

The gap is 28 points on the Llama-based model and 25 on Qwen3-8B. The text quotes 28. The paper does not state the score at which a feature counts as "successful", so the precision figure cannot be reproduced from the text alone.

The logic for why output-side selection wins is simple. Activation tells you when a feature *reads* something. The decoder's logit effect tells you what it *writes*, and steering is a writing operation.

![Two line charts across 36 layers of Qwen3-8B showing the number of recalled features rising in deep layers and control effectiveness rising and then levelling off](/imgs/blogs/controllable-llm-reasoning-via-sparse-autoencoder-based-steering-fig5.webp)

*Recalled features (left) are scarce before layer 11 and peak late; effectiveness of the top three (right) rises and flattens. Figures 4 and 5 from Fang et al. (ACL 2026).*

The layer study uses Qwen3-8B only. Recalled features are nearly absent in the first dozen layers and become common from the low twenties onward. The authors conclude that strategy control belongs in middle-to-late layers.

The right-hand plot is messier than the text suggests. It says shallow layers control poorly, yet Procedural Planning reads about 0.85 at layer 3, and Problem Understanding about 0.68 at layer 0 (my reading of the plot). Where Stage 1 recalls only a handful of features, a "top three" average also rests on very little.

There is a second oddity. At layer 35, the last one, the top-three average for Hypothesis Reasoning reads about 0.77, but the best single feature in Table 1 scores 0.65 on AIME for the same model. A top-three mean cannot exceed the top one on the same test cases and judges, so the plot was probably measured on a different set or judge. The paper does not say which.

## Using control to repair wrong answers

The practical test takes responses that ended in a wrong answer, appends the token "wait" to force more reasoning (a trick called **budget forcing**), and steers the extension. A small **strategy router** picks the feature. It is a bi-encoder trained with a contrastive loss to score each of 15 features, the top three per strategy, against the current context:

$$
\text{score}(Y_{<t}, f_s) = \langle E_c(Y_{<t}), E_f(f_s) \rangle
$$

$E_c$ embeds the reasoning state from its last token and $E_f$ embeds the feature. A pair is a positive example if steering with that feature led to a correct final answer. The router trained on 919 past AIME problems and ${4000}$ forum problems, kept separate from the test sets.

![Grouped bar charts of the share of wrong answers corrected by four methods on three datasets for two models, with SAE-Steering highest and all rates below one third](/imgs/blogs/controllable-llm-reasoning-via-sparse-autoencoder-based-steering-3.webp)

*Share of previously wrong answers that become correct. Redrawn from Table 3 of Fang et al. (ACL 2026).*

| Model | Method | MATH500 | AIME25 | GPQA |
|---|---|---|---|---|
| R1-Llama-8B | Budget Forcing | 0.21 | 0.01 | 0.06 |
| R1-Llama-8B | Vector Steering | 0.22 | 0.02 | 0.09 |
| R1-Llama-8B | SAE-Steering | 0.33 | 0.06 | 0.12 |
| Qwen3-8B | Budget Forcing | 0.18 | 0.07 | 0.05 |
| Qwen3-8B | Vector Steering | 0.21 | 0.08 | 0.08 |
| Qwen3-8B | SAE-Steering | 0.24 | 0.14 | 0.12 |

Averaged over the six cells, SAE-Steering is 7 points above Budget Forcing and 5 above Vector Steering (my check, and it matches the text).

The abstract calls this "a 7% absolute accuracy improvement". It is a *correction rate on wrong answers only*, so the change in overall benchmark accuracy would be smaller. If a model were wrong on 30% of problems, a number I am picking for illustration, 7 points of correction would be about 2 points of accuracy.

Two more limits apply. A deployed system does not know which answers are wrong, so it would also extend correct ones, and the experiment does not measure how many of those break. And the intervals are wide: Qwen3-8B on MATH500 is 0.24 ± 0.07 against 0.21 ± 0.07.

## Turning a strategy off, and what it costs

Subtracting the feature instead of adding it suppresses the behavior. This was a preliminary test on one feature, Multi-Perspective Verification in the Llama-based model on AIME24.

| Metric | No steering | Negative steering |
|---|---|---|
| Verification occurrences per response | 13 | 9 |
| Reasoning length | 14k tokens | 12k tokens |
| Accuracy | 0.4667 | 0.4333 |

The behavior drops by about 30% and the trace shortens by 14%, while accuracy slips. Those accuracies look like 14 and 13 correct answers out of 30 (my inference), which would make the difference a single problem. I would treat this as a sign that negative steering works on behavior, and as no evidence either way on accuracy.

On cost, 100 GPQA samples on one A100 took 329 seconds unsteered, 353 with Vector Steering and 357 with SAE-Steering.

## A closer look at the last layer

This section is my analysis, not the paper's. The implementation section says the SAEs are trained "on the last layer", and the layer plot runs to layer 35 of Qwen3-8B, which has 36 blocks.

Suppose the hook sits on the output of that final block. Nothing after it uses attention. Only a final normalization and the output matrix remain, and later tokens never read this vector through the key-value cache.

Both model families use RMSNorm, which divides the vector by its root-mean-square size and applies a learned gain per coordinate, $g$. So the steered logits are

$$
\text{logits}' = \frac{U^{\top}\left(g \odot x\right) + \alpha \, U^{\top}\left(g \odot f_s\right)}{\text{rms}(x + \alpha f_s)}
$$

The denominator is a positive number shared by all tokens, so it cannot change which token is largest. At temperature zero, the setting used for every control effectiveness number, the chosen token is therefore the top entry of the numerator. That is the unsteered score $U^{\top}(g \odot x)$, taken before the RMS division, plus the constant vector $\alpha \, U^{\top}(g \odot f_s)$.

That has two consequences. First, the method would be a form of logit boosting after all, with a dense bias over the whole vocabulary where the baseline boosts only the listed keywords. Second, the "disentangled direction" matters through the list of token scores it produces, which is nearly what Stage 1 already computes.

This would not make the results wrong. A dense, learned vocabulary bias that beats hand-picked keyword boosting by 35 points or more is a useful object. It would change the explanation, from "we moved an internal reasoning state" to "we found a good sustained pattern of token preferences".

The argument fails if the SAE reads the *input* to the last block, because then the shift passes through one more layer of attention. The paper's wording allows either. It also does not cover the layer study's earlier layers, where effects propagate through later computation.

## What I take from it, and what would change my mind

The pipeline is the contribution I would reuse. Selecting SAE features by output effect and then by measured behavior is cheap, sensible and clearly better than selecting by activation here. It lines up with a broader lesson that a feature's description by its inputs is a weak predictor of what steering it does.

The comparison with Vector Steering is less clean than the table implies. SAE-Steering searches dozens of candidates per strategy and keeps the winner on a validation set. The paper does not describe a comparable search over layers, strengths or vector variants for the baseline, so some of the 15 points may come from the search budget.

The judge also rewards frequency. A feature that makes the model write "alternatively" in front of many sentences could raise the count without producing a real second line of reasoning. The case study argues against this in one example, and the error-correction gains suggest something useful happens, but neither rules it out in general.

**What would change my mind**, in either direction:

1. Apply the constant bias $\alpha \, U^{\top}(g \odot f_s)$ to the scores taken before the RMS division. If it matches SAE steering token for token, the internal-state story is not needed for these results. If it does not, my reading of the hook location is wrong.
2. Give Vector Steering the same Stage 2 budget, with many candidate vectors selected on the same validation set.
3. Score verification by outcome, for example whether the second route actually reaches and compares a result, not by how often it is announced.
4. Run the repair experiment on correct answers too, and report net accuracy.

## Where this sits

For the neighbouring question of which features are worth steering with, see [neighbor-integrated feature selection for SAE steering](/blog/paper-reading/ai-interpretability/enhancing-sae-based-steering-via-neighbor-integrated-feature-selection). For control of one reasoning behavior in particular, compare [a difficulty-aware study of reflection in large reasoning models](/blog/paper-reading/ai-interpretability/analyzing-and-steering-reflection-in-large-reasoning-models-a-difficulty-aware-g). The overthinking side of the same knob is covered in [manifold steering for large reasoning models](/blog/paper-reading/ai-interpretability/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering).

The practical version is this. If you want to try the method, first check which hook point your SAE uses. If it is the final block output, start with the score-bias form, which is easy to inspect token by token, and treat anything it cannot reproduce as the part worth studying.

## References

- Yi Fang, Wenjie Wang, Mingfeng Xue, Boyi Deng, Fengli Xu, Dayiheng Liu, Fuli Feng. [Controllable LLM Reasoning via Sparse Autoencoder-Based Steering](https://aclanthology.org/2026.acl-long.974/). ACL 2026, pages 21290 to 21305. Code: [github.com/Peter-Fy/SAE-Steering](https://github.com/Peter-Fy/SAE-Steering).
