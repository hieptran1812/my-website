---
title: "Failure by Interference: Why Language Models Miscount Closing Parentheses"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How a few reliable attention heads that can count brackets get outvoted by many noisy ones, what boosting them with RASteer fixes, and which claims still need a control."
tags: ["paper-reading", "ai-interpretability", "mechanistic-interpretability", "attention-heads", "activation-steering", "logit-lens", "code-generation", "neurips-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Failure by Interference: Language Models Make Balanced Parentheses Errors When Faulty Mechanisms Overshadow Sound Ones"
  authors: "Daking Rai, Samuel Miller, Kevin Moran, Ziyu Yao"
  venue: "NeurIPS 2025"
  url: "https://arxiv.org/abs/2507.00322"
---

> [!tldr]
> - Some small and mid-sized language models cannot close four brackets. All four GPT-2 sizes score 0% on a synthetic four-parenthesis task, and Llama2-7b scores 1%.
> - The knowledge is not missing. Individual attention heads already point at the right closing token. In CodeLlama-7b, one head (L30H0) is right almost 100% of the time across all four variants of the task.
> - The authors argue that many unreliable components outvote the reliable ones. Their method, RASteer, ranks components by reliability and multiplies the best ones by a factor between 1.1 and 2.0.
> - Steering only the top 10 attention heads takes GPT-2 XL from 0% to about 100% on the three and four bracket variants. GPT-2 Small stays near 10% on four brackets even with 60 heads.
> - What is still open: no random-head control, the chosen multipliers are not reported, and the data is one synthetic template.

This reading is based on the arXiv version 2507.00322v2 of the NeurIPS 2025 paper. Numbers marked **author-computed** are my own arithmetic on the paper's figures and tables.

## The problem: a task that looks too easy to fail

Ask a code model to finish `print(str(str(str(615` and the answer is obviously `))))`. Four opening parentheses need four closing ones. Yet the authors show that several widely used models get this wrong almost every time.

The paper asks a question about mechanism. The same models write code far more complex than a bracket, so why does the bracket fail?

The task is cut into four sub-tasks, one per closing count. Every tokenizer in the study has a single token for `)`, `))`, `)))` and `))))`. So each sub-task is a one-token prediction, and the model is scored on whether its next token is exactly right.

![The four prompt templates with their single correct closing token and the baseline accuracy of two models](/imgs/blogs/failure-by-interference-language-models-make-balanced-parentheses-errors-when-fa-1.webp)

Each prompt starts with a comment line, `#print the string {num}`, followed by one to four nested calls. The number is drawn from 100 to 999. Each sub-task has 350 training, 150 development and 150 test examples.

### Who fails, and where

The baseline table in the appendix is the reason to care. One and two brackets are solved by everyone. Three and four brackets split the models apart.

![Heatmap of baseline accuracy for seven models across the one, two, three and four bracket sub-tasks](/imgs/blogs/failure-by-interference-language-models-make-balanced-parentheses-errors-when-fa-2.webp)

Two entries stand out. GPT-2 XL, the largest GPT-2, scores 0% on three brackets while the much smaller GPT-2 Medium scores 93%. Size does not buy the skill in any simple way.

CodeLlama-7b and Pythia-6.9b are the only models that hold up on four brackets, at 87% and 83%. Llama2-7b gets 100% on three and 1% on four.

The paper prints these as whole percentages with two decimals. With 150 test examples the true steps are 0.67 points apart, so the values are evidently rounded (author-computed).

## Background: what a component contributes

The method rests on one property of transformers: everything is added into a shared running vector called the residual stream.

At each layer the stream is updated by multi-head attention and then by a feed-forward (FF) block:

$$\tilde r_\ell = r_\ell + \mathrm{MHSA}_\ell(\mathrm{LN}(r_\ell)), \qquad r_{\ell+1} = \tilde r_\ell + \mathrm{FF}_\ell(\mathrm{LN}(\tilde r_\ell))$$

Here $r_\ell$ is the stream entering layer $\ell$, $\mathrm{LN}$ is layer normalisation and $\mathrm{MHSA}$ is the sum of all attention heads in the layer. At the end, the last position of the stream is multiplied by the unembedding matrix $W_U \in \mathbb{R}^{d \times |V|}$, with $d$ the model width and $V$ the vocabulary. That gives one score, or logit, per token.

Because the update is a sum, each attention head and each FF neuron leaves its own additive term. You can take that single term, multiply it by $W_U$, and ask which tokens it pushes up. This is the **logit lens** applied to one component.

Think of a meeting where every participant hands in a weighted written vote. You can read any one ballot without rerunning the meeting.

An FF neuron is split into two parts, following Geva and colleagues. There is a fixed output vector $v_i^\ell$, stored in the weights, and a coefficient $m_i^\ell$ that depends on the input. The neuron adds $m_i^\ell v_i^\ell$ to the stream.

The catch is that the lens only sees direct effects. A head that moves information for a later head, without writing bracket evidence itself, is invisible here. Keep this in mind, because it returns in the baseline comparison.

## Step one: which components get it right

### Scoring a component

For every training prompt, each component gets a mark. Its projected logits are compared on the four bracket tokens only. It counts as correct if the true token scores at least as high as the other three:

$$\mathrm{acc}_s(c) = \frac{1}{N_s} \sum_{x \in \mathcal{D}_s} \mathbb{1}\big[\, l_c(x)[t_s] \ge \max_{t' \in T \setminus \{t_s\}} l_c(x)[t'] \,\big], \qquad l_c = h_c^\top W_U$$

Here $c$ is a component, $s$ is a sub-task, $\mathcal{D}_s$ is its set of $N_s$ training prompts, $t_s$ is the correct token, $T$ is the set of four bracket tokens and $h_c$ is the component's output.

A worked case: suppose a head's projection on `)`, `))`, `)))`, `))))` is (0.1, 0.4, 0.9, 1.6) on a four-bracket prompt. The true token has the top score, so the head is correct. If it output (0.1, 0.4, 1.7, 1.6), it would be wrong, by a margin of 0.1.

Note what this ignores. A head with scores a thousand times smaller would get the same mark, because only the order counts.

A component is called part of a **sound mechanism** if it reaches at least 0.7 accuracy on more than one sub-task. Everything else is treated as unreliable.

For FF neurons there are too many to score blindly (131,072 in CodeLlama-7b). The authors first keep only neurons whose stored vector ranks some bracket token in its top 50 or bottom 50 vocabulary entries.

### What the counts show

| Model (heads) | Heads, 1 sub-task | 2 | 3 | 4 | Neurons, 1 sub-task | 2 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-2 Small (144) | 11 | 1 | 0 | 0 | 155 | 0 |
| GPT-2 Medium (384) | 10 | 2 | 0 | 0 | 235 | 0 |
| GPT-2 Large (720) | 18 | 4 | 0 | 0 | 365 | 1 |
| GPT-2 XL (1,200) | 38 | 3 | 1 | 0 | 626 | 3 |
| CodeLlama-7b (1,024) | 27 | 6 | 0 | 1 | 852 | 6 |
| Llama2-7b (1,024) | 18 | 2 | 0 | 0 | 391 | 5 |
| Pythia-6.9b (1,024) | 23 | 4 | 0 | 0 | 1,893 | 2 |

Most good components are specialists, correct for one bracket count only. Generalists are rare. No FF neuron in any model covers three or four sub-tasks.

One bookkeeping note. The appendix lists the generalising neurons by name, and by my count it names five for CodeLlama-7b and two for GPT-2 XL, where this table says six and three.

### The heads that generalise

The star is L30H0 in CodeLlama-7b, meaning layer 30, head 0. It is almost 100% accurate on all four sub-tasks. The full model averages 96.00% across the four, which matches the baseline table (author-computed).

The paper says this head beats the full model. Read that with care. The head is graded on a four-way choice among bracket tokens, while the model has to pick its next token from the whole vocabulary. The comparison shows the head carries the answer, not that it could replace the network.

The authors also look at where these heads attend. L30H0 looks mainly at the first function name in the code line. L30H16 looks at an opening parenthesis that is still unclosed. A head that does not generalise spreads its attention around, with most of it on the begin-of-sequence token.

![Schematic attention strips for two generalising heads and one non-generalising head over the three bracket prompt](/imgs/blogs/failure-by-interference-language-models-make-balanced-parentheses-errors-when-fa-4.webp)

The strips above are a schematic of the paper's Table 5 with illustrative weights. One detail to watch: the appendix lists L30H16 under GPT-2 XL, while the main text mentions it in a paragraph about CodeLlama. I follow the appendix.

The paper does not trace how that attention turns into a count.

## Step two: the two-faced neuron and noisy promotion

### One neuron, two sub-tasks

The most concrete example is FF neuron L19N11 in CodeLlama-7b. Its stored vector ranks `)` among the bottom 10 tokens, and `)))` and `))))` among the top 50.

On one-bracket prompts the neuron fires with a negative average coefficient, −1.04. A negative times a very low score becomes a high score, so `)` is promoted. On four-bracket prompts the coefficient is positive, 1.29, so `))))` is promoted.

![Figure 2 from Rai et al. (NeurIPS 2025): average bracket-token logits and coefficient of neuron L19N11 on the four input types](/imgs/blogs/failure-by-interference-language-models-make-balanced-parentheses-errors-when-fa-fig1.webp)

The authors call this a dual-sign mechanism. The same figure shows its cost. On four-bracket prompts `)))` rises almost as much as `))))`, so the neuron pushes a wrong answer while pushing the right one. They call this **noisy promotion**.

Two-bracket prompts show the failure directly. The coefficient is positive at 0.73, so the highest bar is `))))` and not `))`.

### Why no neuron can cover three sub-tasks

The paper says FF neurons can generalise to at most two sub-tasks because they can only rank tokens from the top or from the bottom. I think the statement is stronger than it looks, and it is worth writing out (my derivation).

A neuron's lens output is $m \cdot (v^\top W_U)$. The vector $v$ never changes. For any positive $m$, the order of the four bracket tokens is the order in $v^\top W_U$. For any negative $m$, it is exactly reversed.

So across all inputs a neuron can put only two different tokens on top. Setting ties aside, the accuracy rule above can therefore never credit it on three sub-tasks. The empty columns for three and four in the neuron half of the table follow from the definition. They are not an empirical discovery about these models.

Attention heads escape this limit, because their output direction changes with what they attend to. That is a clean reason to expect heads to be the better steering target.

### Precision and recall across all components

The second test drops the comparison between distractors. A component "promotes" a token if that token's logit is at least half of the component's largest logit:

$$\mathrm{promotes}(c, t, x) = \mathbb{1}\big[\, l_c(x)[t] \ge \tau \cdot \max_{u \in V} l_c(x)[u] \,\big], \qquad \tau = 0.5$$

Each sub-task gets a balanced set, half prompts where token $t$ is correct and half drawn from the other three. **Recall** is the share of positive prompts on which the component promotes $t$. **Precision** is the share of its promotions that were correct.

![Figure 3 from Rai et al. (NeurIPS 2025): average precision against recall for attention heads and FF neurons in two models](/imgs/blogs/failure-by-interference-language-models-make-balanced-parentheses-errors-when-fa-fig2.webp)

The finding is that most components have low precision and low recall, a few have high recall, and none has high precision. The authors conclude that predictions come from the sum of many unselective parts.

A useful anchor for reading the plots: on a half-positive set, a component that promotes a token on every prompt gets recall 1 and precision 0.5 (author-computed). The right-hand ends of the point clouds sit at about that level. A component there is not helping to discriminate at all.

## The central claim: overshadowing

Put the two findings together. Some components point reliably at the right token. Many more push several bracket tokens at once. The hypothesis is that errors happen when the second group's sum is larger than the first group's margin.

Here is a tiny invented example. The correct answer is `))))`. A sound head adds 2.0 to `))))` and 0.2 to `)))`. The faulty components together add 0.8 and 3.0. The totals are 2.8 for `))))` and 3.2 for `)))`, so the model answers `)))`.

Now multiply only the sound head by 1.5. Its contributions become 3.0 and 0.3. The totals become 3.8 and 3.3, and the model answers correctly. Nothing about the faulty components changed.

![Stacked logit bars before and after scaling the sound head, with invented numbers, showing the winner flipping to four brackets](/imgs/blogs/failure-by-interference-language-models-make-balanced-parentheses-errors-when-fa-3.webp)

The scaling helps only because the sound head favours the right token by a wide margin. Scaling a component multiplies its gap between tokens, for good or ill.

## RASteer: rank, then amplify

RASteer (rank and steer) turns the analysis into an intervention with two stages.

1. **Group by generality.** Components that generalise to more sub-tasks come first.
2. **Sort within a group.** Use a promotion score averaged over sub-tasks. Recall, precision and F1 are all tried.

F1 is the harmonic mean of the two:

$$F_1 = \frac{2 \cdot P \cdot R}{P + R}$$

With $P = 0.5$ and $R = 1$, F1 is 0.67. With $P = 0.6$ and $R = 0.3$ it is 0.40 (author-computed). So F1 favours broad promoters unless precision compensates.

Then the top $k$ components are scaled:

$$h_c' = \alpha \cdot h_c, \qquad c \in \text{top-}k, \quad \alpha \in [1.1, 2.0]$$

The multiplier $\alpha$ is chosen per model on the development set. Scaling is applied at every token position, because in real use you do not know in advance where a bracket is due. The same head set serves all four sub-tasks for the same reason.

No steering vector is needed. Methods such as [kernelized activation steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering) add a learned direction to the stream. A bracket count has four answers that depend on position, so there is no single "more correct" direction to add.

## Results

![Figure 4 from Rai et al. (NeurIPS 2025): accuracy on three brackets (top) and four brackets (bottom) as more components are steered](/imgs/blogs/failure-by-interference-language-models-make-balanced-parentheses-errors-when-fa-fig3.webp)

Columns are heads, neurons and the circuit baseline. Zero on the x-axis is the unsteered model.

| Model | Four brackets, unsteered | With top heads (F1 ranking) |
| --- | --- | --- |
| GPT-2 XL | 0% | about 100% at 10 heads |
| Llama2-7b | 1% | about 100% at 10 heads |
| CodeLlama-7b | 87% | about 100% at 10 heads or fewer |
| Pythia-6.9b | 83% | about 100% at 10 heads or fewer |
| GPT-2 Small | 0% | stays low, roughly 0.1 at 60 heads (read from the plot) |

Heads beat neurons clearly. Steering 60 FF neurons does nothing for GPT-2 XL on three brackets, while 5 attention heads take it from 0% to 100%.

Among the ranking metrics, F1 does best and recall beats precision. The authors read this as support for noisy promotion.

### A sentence the figure does not support

The text says that on four brackets only GPT-2 Small and Medium needed more than the top 10 heads. In Figure 4d as I read it, using the legend colours, the outlier alongside Small is GPT-2 **Large**, not Medium.

GPT-2 Medium is already near 95% at 10 heads. GPT-2 Large is at about a quarter at 10 heads, about 55% at 20, and passes 90% only around 50. This looks like a swapped model name. It matters for the accompanying claim that larger models need fewer promotions, since Large is bigger than Medium and needs far more.

The appendix also reports that steering heads and neurons together is better than either alone. The main text calls heads alone "comparable" to the joint version. Both can be true at the level of a few points, but they stress different things.

### Does it hurt general coding?

The authors run HumanEval with the top 20 parenthesis heads on the three larger models. HumanEval has 164 problems, so each problem is worth 0.61 points (author-computed).

| Model | Before | After | Problems changed (author-computed) |
| --- | --- | --- | --- |
| CodeLlama-7b | 30.48% | 29.87% | 1 fewer |
| Llama2-7b | 11.58% | 17.07% | 9 more |
| Pythia-6.9b | 10.36% | 10.97% | 1 more |

The paper reports the Llama2 change as a 5.49% improvement. These are percentage points, about a 47% relative gain (author-computed). CodeLlama and Pythia moved by one problem each, which is noise at this scale.

Steering more than 20 heads costs CodeLlama and Pythia about 1 to 1.5%. The GPT-2 models are skipped because they score 0% on HumanEval to begin with.

## The circuit baseline, and why it fell short

The comparison is a standard causal method. For each sub-task the authors use activation patching to find important heads, keeping all FF layers. They rank heads by their average effect and steer them the same way.

The effect score for a head mixes the drop in the correct token's probability with the rise of a wrong one:

$$E(r, r') = \frac{1}{2}\left[\frac{P_{\text{patched}}(r') - P_{\text{clean}}(r')}{P_{\text{clean}}(r')} + \frac{P_{\text{clean}}(r) - P_{\text{patched}}(r)}{P_{\text{patched}}(r)}\right]$$

Here $r$ is the correct token for the clean prompt and $r'$ is the correct token for a corrupted prompt with one extra opening parenthesis. "Patched" means the head's output was replaced by its output on the corrupted prompt.

On the larger models the baseline does about as well as RASteer. On small models it fails, and on GPT-2 Medium four brackets it peaks at about 0.5 before falling.

### The overlap test

For the models where a handful of heads suffices, the two rankings share between 20% and 100% of their top heads. Pythia is the interesting case. Two disjoint sets of four heads, one from each method, each reach about 100%.

That is redundancy. There is no unique "bracket head set" in this model, only several that work. It is the same caution raised by work on [testing whether a circuit hypothesis holds](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms).

### Important is not the same as safe to amplify

The sharpest experiment in the paper takes GPT-2 Medium with its top 10 RASteer heads, at about 100%. It then also steers 5 heads that the circuit method found at earlier token positions. Those heads cannot write directly to the output.

![Bar chart of GPT-2 Medium accuracy collapsing as heads from earlier token positions are also amplified](/imgs/blogs/failure-by-interference-language-models-make-balanced-parentheses-errors-when-fa-5.webp)

Accuracy falls from about 100% to 4.00%. With 10 such heads it is near 0.00%. A head can be necessary for a behaviour and still wreck it when turned up.

My reading is that later layers expect an intermediate head's message at a certain strength, while an output head only changes the vote.

### A handicap worth knowing about

The baseline has a disadvantage that the main text does not stress. Activation patching needs prompts the model already answers correctly. The appendix says sub-tasks with zero accuracy are skipped.

The GPT-2 models score 0% on four brackets, so their baseline ranking was built without ever seeing a four-bracket example. RASteer scores components against the true label and needs no correct model output. So for GPT-2 four brackets the comparison is between a method that saw the target sub-task and one that did not.

This does not erase the result, since three-bracket curves also favour RASteer for small models. The four-bracket gap overstates the advantage.

The circuits were also large in places: Table 6 needs 8,179 position-specific head instances for GPT-2 XL on two brackets to reach 0.90 faithfulness. Studies of [circuit stability across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale) find tidier pictures on other tasks.

## The one sub-task that did not yield

GPT-2 Small stays low on four brackets. The authors check two explanations. It has only one head that is accurate on this sub-task, but GPT-2 Medium also has one and succeeds. Their top 60 heads also have similar F1 distributions.

Their verdict is that the cause is "an unexplored factor". My guess, untested, is that the single accurate head has too small a margin. The accuracy rule records order and not size, so it cannot tell a loud vote from a whisper.

## Arithmetic as a second test

To see whether the recipe travels, they try two-operand arithmetic with integer answers, ranking heads by recall and steering the top 30.

| Model | Addition | Subtraction | Multiplication | Division |
| --- | --- | --- | --- | --- |
| GPT-2 XL | 0.00 to 0.00 | 0.00 to 0.00 | 17.50 to 17.50 | 19.66 to 23.66 |
| Pythia-6.9b | 25.41 to 31.66 | 0.00 to 2.50 | 14.41 to 34.66 | 19.91 to 34.75 |
| Llama3-8b | 82.33 to 84.33 | 87.91 to 88.00 | 74.08 to 80.08 | 78.16 to 79.91 |

All values are percentages. The best gain is 20.25 points, on Pythia multiplication. Most others are a few points, and four of the twelve cells move by less than one point.

This is a modest transfer result, far from the bracket jumps.

## Critique

### What holds up

- The top-down method is cheap. It needs one forward pass and a projection, not a patching sweep.
- The causal effect is large. Going from 0% to about 100% by rescaling a few heads shows the answer was already in the network.
- The failed intervention on intermediate heads is a useful negative result for anyone who steers circuits.

### What is missing

- **No random or unranked control.** Would amplifying 10 random late-layer heads also help? Without this, part of the gain could come from scaling late heads in general.
- **No ablation of faulty components.** If overshadowing is the cause, removing noisy heads should also fix errors. The paper only turns the good ones up.
- **Multipliers are not reported.** The range is 1.1 to 2.0, but not which value each model got or how sensitive accuracy is to it.
- **One template.** Every prompt is the same nested `str` call with a three-digit number. The authors admit synthetic data may exaggerate the effect.
- **A shortcut is possible.** In this template the closing count equals the number of nested calls, so a model can succeed without matching brackets at all. Mixed brackets, completed inner calls and newlines would separate the two.
- **Over-promotion on short inputs.** The method reports that one and two bracket accuracy is unaffected. It does not test code where no closing bracket is due.

### What would change my mind

I would fully accept the overshadowing account if three things held. Random head sets of the same size and multiplier should not recover accuracy. Ablating the low-precision heads should recover much of it. And a RASteer ranking built on this template should still work on brackets in real repository code.

If random heads recovered most of the gain, "sound versus faulty mechanisms" would be the wrong story. "Late heads are under-weighted" would be closer.

### What to take away if you work on models

- Treat a near-zero score on a simple task as possibly a readout problem before assuming the model lacks the skill. A logit lens pass over heads is a cheap first check.
- Amplify components that write to the output. Be wary of turning up intermediate ones, even causally important ones.
- Grade a component by margin as well as by order. An accuracy rule that ignores magnitude will rank quiet and loud voters alike.

## References

- Daking Rai, Samuel Miller, Kevin Moran, Ziyu Yao. [Failure by Interference: Language Models Make Balanced Parentheses Errors When Faulty Mechanisms Overshadow Sound Ones](https://arxiv.org/abs/2507.00322). NeurIPS 2025. Read here as arXiv v2.
- [Code and data](https://github.com/Ziyu-Yao-NLP-Lab/failure-by-interference).
- [NeurIPS 2025 poster page](https://neurips.cc/virtual/2025/poster/120187).
- Related on this site: [LLM circuit analyses across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale), [hypothesis testing the circuit hypothesis](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms), [kernelized activation steering](/blog/paper-reading/ai-interpretability/kernelized-activation-steering).
