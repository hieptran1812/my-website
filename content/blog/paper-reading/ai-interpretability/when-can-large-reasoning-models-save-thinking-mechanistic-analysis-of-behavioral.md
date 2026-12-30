---
title: "When Can Large Reasoning Models Save Thinking? Perplexity and Attention Behind the Override"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "Why reasoning models told to skip thinking sometimes think anyway, what perplexity and attention measurements show about it, and how much of the mechanistic story the evidence can carry."
tags: ["paper-reading", "ai-interpretability", "reasoning-models", "overthinking", "attention", "perplexity", "activation-intervention", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "When Can Large Reasoning Models Save Thinking? Mechanistic Analysis of Behavioral Divergence in Reasoning"
  authors: "Rongzhi Zhu, Yi Liu, Jiancheng Wang, Xiangyu Liu, Zequn Sun, Yiwei Wang, Yu Deng, Zijian Zhou, Wei Hu"
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.761/"
---

> [!tldr]
> - **Claim.** Tell a large reasoning model to skip thinking, by pre-filling an empty-looking thought, and it often thinks anyway. That override is not random: it gets far more common as problems get harder.
> - **Signals.** The override cases show higher perplexity on the pre-filled "I have finished thinking" sentence, separate from the compliant cases in attention space within the first few layers, and put a few more percentage points of attention on the question.
> - **Intervention.** Blocking attention to the question during generation converts some override cases into immediate answers (4% to 26% of them), and many of those answers are wrong.
> - **The catch.** Task difficulty is tangled up with almost every measurement, the attention mask removes the numbers the model needs, and some headline statements do not match the paper's own figures.
> - **Worth your time** if you are building "answer quickly" routing for reasoning models, or if you want a worked case of how to read correlational interpretability.

A reasoning model is a language model trained to write a long scratch pad before it answers. The scratch pad helps on hard math and wastes money on easy math. So people try a cheap trick: write the scratch pad for the model, make it say "I am done", and ask for the answer.

Sometimes the model obeys. Sometimes it starts reasoning again. Rongzhi Zhu and colleagues ask what inside the model separates the two. This post covers their three measurements and one intervention, and says where the story holds and where it is thinner than it reads.

One note on sources: I read the camera-ready PDF from the ACL Anthology (Findings of EMNLP 2026, pages 16028 to 16040). Numbers I computed from the paper's tables are labelled author-computed. Numbers I read off bar charts are labelled as read from the figure, so treat them as approximate.

## The setup: a pre-filled thought

The method is borrowed from earlier work by Ma and co-authors, which showed that reasoning models can be effective without thinking. The prompt has three parts plus an open slot:

1. An **instruction segment**: the final answer should follow immediately after the phrase "The final answer is".
2. A **question segment**: the problem itself.
3. A **thought segment** that the user writes into the assistant turn: `<think> Okay, I think I have finished thinking. </think>`.

The model then continues from there. Nothing forces it to answer right away. It can still write "Let's see... wait, let me check" after the closing tag.

![Anatomy of the save-thinking prompt, with the two ways the model can continue after it](/imgs/blogs/when-can-large-reasoning-models-save-thinking-mechanistic-analysis-of-behavioral-1.webp)

The authors name the two continuations:

- **No-thinking (NT).** The model goes straight to the answer.
- **Still-thinking (ST).** The model ignores the pre-filled ending and reasons again, with visible markers such as backtracking or self-checks.

### How the labels were made

The ST/NT split is a judgment about text, so the labelling procedure matters. GPT-4.1 read each output and returned 1 for a genuine thinking process or 0 for a direct solution. The rubric counts four things as thinking: backtracking or self-correction, self-verification, exploring alternatives, and expressions of uncertainty such as "I think" or "maybe". The authors then checked and corrected ambiguous cases by hand.

They report pairwise agreement on the MATH500 outputs of Qwen3-32B: 98.2% between final labels and independent human annotations, 96.4% between final labels and Qwen3-Max, and 95.4% between the humans and Qwen3-Max. That is high agreement for a behavioral label.

"Expressions of uncertainty" is a broad bucket: a terse solution that says "I think" counts as ST, so a different rubric could move borderline cases.

## The first finding: difficulty predicts the override

The models are QwQ-32B and Qwen3-32B, both trained with reinforcement learning, and DeepSeek-R1-Distill-Qwen-14B (Distill-14B), trained with supervised fine-tuning on distilled reasoning traces. The datasets are the test sets of GSM8K (grade-school word problems), MATH500 (competition-style math) and AIME2024 (a hard olympiad qualifier). Decoding is greedy with a 20,480-token cap.

The counts below are Table 1 of the paper. I added the ST percentages (author-computed).

| Model | GSM8K: NT / ST (ST share) | MATH500: NT / ST (ST share) | AIME2024: NT / ST (ST share) |
|---|---|---|---|
| QwQ-32B | 970 / 349 (26%) | 118 / 382 (76%) | 2 / 28 (93%) |
| Qwen3-32B | 1289 / 30 (2%) | 416 / 84 (17%) | 12 / 18 (60%) |
| Distill-14B | 1245 / 74 (6%) | 246 / 254 (51%) | 4 / 26 (87%) |

![Share of questions that still think, by model and dataset](/imgs/blogs/when-can-large-reasoning-models-save-thinking-mechanistic-analysis-of-behavioral-2.webp)

The pattern is clean. Every row climbs from left to right. Qwen3-32B obeys on 97.7% of GSM8K and only 40% of AIME2024. QwQ-32B is the most willing to override everywhere.

The paper's prose says QwQ-32B re-engages in thinking "in over 28% of cases". I could not reproduce that from Table 1. On GSM8K it is 26.5%, and pooled over the three datasets it is 759 of 1,849, or 41% (author-computed). Nothing downstream depends on the sentence, but use the table, not the prose.

This is the most solid result in the paper, and it creates the central problem for everything after it: **ST cases are mostly hard cases**. Any internal signal that differs between NT and ST could reflect the override, or simply difficulty, question length or dataset style.

## Signal one: perplexity at the thinking boundary

**The problem.** You want a number that says how comfortable the model is with the sentence "I am done thinking", given this particular question.

**Intuition.** Imagine reading a sentence aloud that someone else wrote in your name. If it matches what you would have said, you read it smoothly. If it does not, you stumble. Perplexity measures the stumble.

**Mechanism.** Run one forward pass over the prompt, including the pre-filled phrase. At each token of the phrase, record the probability the model assigned to the token that is actually there. Low probabilities mean surprise.

**Math.** Let the phrase occupy positions $s$ through $e$, with tokens $Y_{s:e} = (y_s, \ldots, y_e)$. Let $p_i = p(y_i \mid y_{\lt i})$ be the probability of token $i$ given everything before it. The paper first drops near-zero values, keeping the set

$$\mathcal{P}'_{s:e} = \{\, p_i \mid i \in [s, e] \text{ and } p_i > \epsilon \,\}$$

with $\epsilon$ around $10^{-9}$, and writes $N' = |\mathcal{P}'_{s:e}|$ for its size. Perplexity is then the inverse geometric mean, computed in log space:

$$\mathrm{PPL}(Y_{s:e}) = \exp\Big( -\frac{1}{N'} \sum_{p \in \mathcal{P}'_{s:e}} \ln p \Big)$$

**Worked example (my toy numbers).** Three tokens with probabilities 0.5, 0.1 and 0.02. Their product is 0.001, and the cube root of that is 0.1. So the perplexity is 10: on average the model was as surprised as if it were picking among ten equally likely options.

**When it fails.** The filter removes exactly the most surprising tokens, and the paper does not say how often it fired.

### What the measurement shows

![Figure 2 from Zhu et al. (2026): perplexity of the pre-filled phrase for NT and ST cases across three datasets](/imgs/blogs/when-can-large-reasoning-models-save-thinking-mechanistic-analysis-of-behavioral-fig1.webp)

In every one of the nine model-dataset pairs, the ST bar is at least as tall as the NT bar. The authors report that ST perplexity exceeds NT perplexity on average by 41.72% for Qwen3-32B, 22.15% for QwQ-32B and 19.25% for Distill-14B.

They back this with two-tailed independent t-tests on GSM8K and MATH500 (AIME2024 groups are too small). Five of the six tests reach p below 0.05. The exception is Distill-14B on GSM8K at p = 0.065, which the paper calls marginal. All three MATH500 tests are below 0.01.

Within a dataset, then, "the model is less sure it is done" goes with "the model keeps thinking". That is a real within-dataset association, and because it is within a dataset, it is partly protected from the difficulty confound. Only partly, since problems inside GSM8K still differ in difficulty.

### The part the text passes over

Look at the y-axes. QwQ-32B's NT perplexity on GSM8K is around 150. Its ST perplexity on AIME2024 is around 37 (both read from the figure). So an AIME problem that triggers thinking yields a much *lower* perplexity than a grade-school problem that does not.

The paper says that for more difficult samples the model tends to show higher perplexity at this boundary. Across datasets, the QwQ-32B and (mostly) Distill-14B bars go the opposite way. The claim holds for NT versus ST inside one dataset, not for easy versus hard across datasets.

This matters in practice. A router that says "think if perplexity is above some threshold" would need a different threshold per kind of problem, and nobody knows the kind in advance. The paper reports group means and t-tests, not a classifier: there is no AUC, no threshold, and no per-sample accuracy. "Reliable signal for reasoning demand" is stronger than what was measured.

Distill-14B's absolute perplexity sits far below the two RL models'. The authors hypothesize that supervised imitation leaves it decisive and possibly overconfident; with one SFT model of a different size, that stays a hypothesis.

## Signal two: attention separates early

**The problem.** Perplexity is an output-side symptom. The authors want to know whether the two kinds of cases look different inside the network, and at which depth.

**Intuition.** Put every question on a map according to where the model was looking. If NT and ST questions form two neighborhoods, the model's internal state already "knows" something that predicts the outcome. Then ask at which layer the neighborhoods form.

**Mechanism.** At each layer, take the attention distributions for NT samples and for ST samples, and score how well the two groups separate using the Davies-Bouldin (DB) index. Samples are pooled from all three datasets.

**Math.** The paper cites the index without writing it out. For two groups it reduces to

$$\mathrm{DB} = \frac{\sigma_{\text{NT}} + \sigma_{\text{ST}}}{\lVert c_{\text{NT}} - c_{\text{ST}} \rVert}$$

where $c$ is the center of a group, $\sigma$ is the average distance of its points from that center, and the denominator is the distance between the two centers. Lower is better. This is the standard definition, not a formula from the paper.

![What a Davies-Bouldin index of 0.5 and of 3 look like for two point clouds](/imgs/blogs/when-can-large-reasoning-models-save-thinking-mechanistic-analysis-of-behavioral-3.webp)

**Worked example (toy).** Two clouds, each with spread 0.5, centers 2 apart: DB is 1.0 divided by 2, or 0.5. Cleanly separate. Now spreads of 1.5 each with centers 1 apart: DB is 3. The clouds sit mostly on top of each other.

**When it fails.** DB only compares centroids and spreads. It does not say a classifier can separate individual samples, and it says nothing about *what* differs.

### What the curves show

![Figure 3 from Zhu et al. (2026): layer-wise Davies-Bouldin index between NT and ST attention distributions](/imgs/blogs/when-can-large-reasoning-models-save-thinking-mechanistic-analysis-of-behavioral-fig2.webp)

All three models start high, around 10 to 13 at the peak, drop sharply within the first five to ten layers, and then stay on a low plateau. QwQ-32B has the lowest curve through the middle layers. Qwen3-32B is generally the highest, which the authors tentatively attribute to its training for adaptive thinking.

The authors read this as a difference that exists before generation starts, which is fair since the attention is computed on the prompt.

But put the values on the scale above. Read from the figure, the QwQ-32B plateau sits a little above 1 and the other two sit mostly between 2 and 4. A DB index of 3 means the distance between centers is one third of the summed spreads. "Separable" here means "less mixed than at layer 3", not "two distinct clusters". The paper itself warns that this is not evidence of a fine-grained difficulty-control circuit.

### The PCA picture is about datasets

![Figure 4 from Zhu et al. (2026): PCA of attention distributions at layer 8 of Qwen3-32B, colored by dataset](/imgs/blogs/when-can-large-reasoning-models-save-thinking-mechanistic-analysis-of-behavioral-fig3.webp)

This figure projects layer-8 attention distributions of Qwen3-32B onto two principal components. GSM8K forms a tight blob on the left. MATH500 and AIME2024 scatter to the right and overlap each other.

The text says the plot shows a separation between modes and also clustering by difficulty. The legend has three colors, one per dataset, and no NT or ST markers. So the figure can show only the second. The dominant structure is which dataset a prompt came from.

That is the confound made visible. If GSM8K is mostly NT and the other two are far more often ST, then pooling all three before computing DB will produce separation even if the model carries no override-specific signal at all. A per-dataset DB curve would settle it, and the paper does not show one.

## Signal three: where the last prompt token looks

**The problem.** Separation says the distributions differ. It does not say how.

**Intuition.** The last prompt token is the moment just before the model commits to its first word of output. Ask what it is reading at that moment: the question, or the line that says thinking is over?

**Mechanism.** Take the attention from the final prompt token $t_1$ to every earlier token, averaged over heads and over layers 21 to 30. Drop the first three tokens, which act as attention sinks (positions that soak up attention regardless of content, a phenomenon covered in [attention sinks as catch, tag, release](/blog/paper-reading/ai-interpretability/attention-sinks-a-catch-tag-release-mechanism-for-embeddings)). Then sum what lands on each segment.

**Math.** The layer-and-head average for input token $x_i$ is

$$A_{\text{avg}}(x_i) = \frac{1}{N_L} \sum_{l=L_{\text{start}}}^{L_{\text{end}}} \frac{1}{H_l} \sum_{h=1}^{H_l} \mathrm{Attn}_{l,h}(t_1, x_i)$$

where $N_L$ is the number of layers in the block and $H_l$ the number of heads in layer $l$. With $S'$ the set of input positions excluding the first three, the share for a segment is

$$\mathrm{AttnSum}(\text{seg}) = \frac{\sum_{i \in \text{seg} \cap S'} A_{\text{avg}}(x_i)}{\sum_{j \in S'} A_{\text{avg}}(x_j)}$$

**Worked example (toy).** Suppose the non-sink attention totals 0.40, and 0.06 of it lands on question tokens. The question share is 0.06 over 0.40, or 15%.

**When it fails.** A segment's share grows with its length. A 120-token question collects more total attention than a 40-token one even if each token is read identically.

### The numbers

Table 2 of the paper, with absolute differences added (author-computed):

| Model | Segment | NT | ST | Relative change | Absolute change |
|---|---|---|---|---|---|
| QwQ-32B | question | 11.88% | 14.82% | +24.75% | +2.94 points |
| QwQ-32B | thought | 66.25% | 59.38% | -10.37% | -6.87 points |
| Qwen3-32B | question | 21.80% | 25.48% | +16.88% | +3.68 points |
| Qwen3-32B | thought | 40.36% | 38.92% | -3.57% | -1.44 points |
| Distill-14B | question | 14.42% | 18.84% | +30.65% | +4.42 points |
| Distill-14B | thought | 50.99% | 44.21% | -13.30% | -6.78 points |

The direction is the same in all six rows: in ST cases, more attention goes to the question and less to the pre-filled thought. The authors call this **retrospective attention allocation**, and they are careful to say it does not mean literal re-reading.

The relative percentages make the shift sound large. In absolute terms the question gains 3 to 4.4 points of attention. That could be meaningful. It could also be what you get when ST questions are longer, which they will be if ST cases skew toward MATH500 and AIME2024. The paper does not report question lengths, does not normalize by token count, and does not say the comparison is made within a dataset. The length explanation is mine, and the paper neither tests nor rules it out.

The thought segment is the more interesting column to me. It has nearly the same fixed text for every sample, so its share falling in ST cases is not a length effect of that segment itself. It can still fall mechanically when a longer question takes a bigger slice of a distribution that must sum to one.

## The intervention: cut the line back to the question

Correlations cannot say whether question attention *causes* the override. So the authors try to remove it and see what happens.

**The problem.** Test whether dynamic access to the question contributes to ST behavior.

**Intuition.** If the model starts re-reasoning because it keeps consulting the problem, then stop it from consulting the problem and see whether it just answers.

**Mechanism.** Take samples that originally went ST. Let the model process the prompt normally. Then, using PyTorch hooks, for every generated token $t_k$, every layer and every head, set the attention weights on all question tokens to zero and renormalize the rest to sum to one.

![Attention masking on a toy example: the question column is zeroed and the remaining weights are rescaled](/imgs/blogs/when-can-large-reasoning-models-save-thinking-mechanistic-analysis-of-behavioral-4.webp)

**Math.** With $Q$ the set of question positions and $a_{ki}$ the original weight from generated token $k$ to source position $i$, the modified weight is (my notation for the paper's description)

$$\tilde{a}_{ki} = \begin{cases} 0 & i \in Q \\ \dfrac{a_{ki}}{1 - \sum_{j \in Q} a_{kj}} & i \notin Q \end{cases}$$

**Worked example (toy, shown in the figure).** Weights of 0.20 on the instruction, 0.30 on the question, 0.40 on the thought and 0.10 on generated text. Zero the question, divide the rest by 0.70, and you get roughly 0.29, 0, 0.57 and 0.14.

**What survives the mask.** The prompt was processed with the question visible, so hidden states at later positions can still carry a summary of it. The model is not blind, but it can no longer look anything up.

### Conversion rates

Table 3 of the paper gives the share of ST samples that became NT under the mask. The counts in the last column are reported in the paper's Section 4.2, and they match the percentages against Table 1.

| Model | GSM8K converted | MATH500 converted | Converted counts (GSM8K, MATH500) |
|---|---|---|---|
| QwQ-32B | 13.5% | 6.5% | 47, 25 |
| Qwen3-32B | 16.7% | 4.8% | 5, 4 |
| Distill-14B | 25.7% | 4.3% | 19, 11 |

On AIME2024 the mask converted nothing.

Read the table the other way round. Between 74% and 96% of ST samples kept thinking with the question fully masked. The paper interprets this as the drive to reason on hard problems being strong enough to get past the blockade. Another reading is simpler: for most ST cases, continuing to attend to the question is not what keeps the thinking going.

### Accuracy of the converted samples

The paper reports correct answers among the converted samples. The percentages are mine.

| Model | GSM8K | MATH500 |
|---|---|---|
| QwQ-32B | 16/47 (34%) | 11/25 (44%) |
| Qwen3-32B | 3/5 (60%) | 3/4 (75%) |
| Distill-14B | 15/19 (79%) | 6/11 (55%) |

The authors conclude that dynamic attention to the question is functionally important for many converted samples. The QwQ-32B GSM8K number is the sharpest: 31 of 47 converted answers are wrong.

I would not lean on this much. A math problem is mostly specific numbers. Remove the model's ability to read them during generation and wrong answers are expected, whether or not the model "needed to think". Three controls are missing:

- **A random mask.** Zero the same number of non-question tokens and renormalize. If conversions and errors look similar, the effect is about disruption, not about the question.
- **A mask on NT samples.** Samples that answered immediately also have to read the question. If masking breaks them equally, the accuracy drop says nothing about thinking.
- **A paired baseline.** Report ST-mode accuracy for exactly the converted samples, before the mask. Without it we cannot say how much was lost.

## What the override buys: accuracy and tokens

The last analysis compares normal prompting ("Baseline") with the save-thinking prompt, split by which mode each question ended up in under save-thinking.

![Figure 5 from Zhu et al. (2026): accuracy under baseline and save-thinking prompts, split by NT and ST questions](/imgs/blogs/when-can-large-reasoning-models-save-thinking-mechanistic-analysis-of-behavioral-fig4.webp)

![Figure 6 from Zhu et al. (2026): output tokens under baseline and save-thinking prompts, split by NT and ST questions](/imgs/blogs/when-can-large-reasoning-models-save-thinking-mechanistic-analysis-of-behavioral-fig5.webp)

The best case is striking. On GSM8K, Qwen3-32B's ST questions score 93.33% both with and without the save-thinking prompt, while average output falls from 4,104 to 735 tokens, a cut of over 82%. Here the pre-filled ending seems to act as a nudge toward brevity: the model still reasons, just less verbosely. (That group is 30 questions.)

The worst cases are NT questions. The paper states that QwQ-32B loses 51.0 points against its baseline and Distill-14B loses 24.9 points. Reading the bars, those figures match the average of the three per-dataset gaps (author-computed). The paper also cites Distill-14B on AIME2024 NT questions falling from 75.0% to 25.0%. Table 1 says that group has four questions, so this is three correct becoming one.

Two statements in this section do not survive a look at Figure 5:

- The paper says both RL models keep ST accuracy comparable to baseline. For QwQ-32B that looks right. For Qwen3-32B it does not: on MATH500 the ST bar drops from about 99 to about 82, and on AIME2024 from about 94 to about 28 (read from the figure). On 18 questions that is roughly 17 correct versus 5.
- The paper says Distill-14B's ST accuracy drops significantly against baseline and falls below its own NT accuracy on GSM8K and MATH500. The figure supports that for those two datasets. On AIME2024 its ST bar is higher than baseline.

The first point is the more important one. "Still thinking" is not automatically "safe". A model can override the instruction, spend thousands of tokens, and still do much worse than if you had never pre-filled anything.

The authors' account for Distill-14B is that a model trained to imitate reasoning traces is pushed out of distribution by the pre-fill. That is plausible there, but it cannot explain the Qwen3-32B collapse on AIME2024, since Qwen3-32B is RL-trained. The practical lesson is to measure the override rate on your own traffic and check accuracy separately for questions that obey and questions that override.

## What I take from it

**Solid:** the override rate rises steeply with dataset difficulty; within a dataset, ST cases have higher boundary perplexity (significant in five of six tests); and skipping needed thought can be very costly.

**Suggestive:** ST prompts draw slightly more attention to the question, and the two modes differ weakly from early layers. **Not established:** that any of this is a mechanism of the override rather than a reflection of difficulty, or that question attention causes ST behavior.

The authors' limitations section says they worked at the layer and segment level, identified no heads or circuits, and tested only math.

For contrast, activation steering work such as [manifold steering against overthinking](/blog/paper-reading/ai-interpretability/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering) and [difficulty-aware steering of reflection](/blog/paper-reading/ai-interpretability/analyzing-and-steering-reflection-in-large-reasoning-models-a-difficulty-aware-g) tests causal claims by moving a vector and measuring the response.

### What would change my mind

I would accept the attention story as more than a difficulty proxy if, within a single dataset and after matching ST and NT questions on token length, the question share still differed by a similar 3 to 4 points and the DB curve still dropped. I would accept the causal claim if a random mask of equal size converted clearly fewer ST samples than the question mask did. If either test came out flat, I would read this paper as a good behavioral study with internal correlates of difficulty.

## References

- Rongzhi Zhu, Yi Liu, Jiancheng Wang, Xiangyu Liu, Zequn Sun, Yiwei Wang, Yu Deng, Zijian Zhou, Wei Hu. "When Can Large Reasoning Models Save Thinking? Mechanistic Analysis of Behavioral Divergence in Reasoning." Findings of EMNLP 2026, pages 16028 to 16040. [aclanthology.org/2026.findings-emnlp.761](https://aclanthology.org/2026.findings-emnlp.761/). The paper says code and annotations will be released; it gives no link.
- Wenjie Ma, Jingxuan He, Charlie Snell, Tyler Griggs, Sewon Min, Matei Zaharia. "Reasoning models can be effective without thinking." 2025. [arxiv.org/abs/2504.09858](https://arxiv.org/abs/2504.09858). Source of the pre-fill prompt.
- Related on this site: [manifold steering against overthinking](/blog/paper-reading/ai-interpretability/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering), [difficulty-aware steering of reflection](/blog/paper-reading/ai-interpretability/analyzing-and-steering-reflection-in-large-reasoning-models-a-difficulty-aware-g), [the critique mechanism in reasoning models](/blog/paper-reading/ai-interpretability/decoding-the-critique-mechanism-in-large-reasoning-models).
