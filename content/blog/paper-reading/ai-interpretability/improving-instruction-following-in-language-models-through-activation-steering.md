---
title: "Instructions as Vectors: What Activation Steering Can and Cannot Add to a Prompt"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How Stolfo et al. turn format, length and keyword instructions into residual-stream vectors, why the format recipe is a set point and not a push, and how large the gains are once you count prompts."
tags: ["paper-reading", "ai-interpretability", "activation-steering", "instruction-following", "difference-in-means", "representation-engineering", "large-language-models", "ifeval", "iclr-2025", "iclr-2025-poster"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Improving Instruction-Following in Language Models through Activation Steering"
  authors: "Alessandro Stolfo, Vidhisha Balachandran, Safoora Yousefi, Eric Horvitz, Besmira Nushi"
  venue: "ICLR 2025"
  url: "https://arxiv.org/abs/2410.12877"
---

> [!tldr]
> - **Claim.** An instruction such as "use only lowercase" can be captured as one vector. You subtract the activations of a prompt without the instruction from the activations of the same prompt with it, then add the result back at inference time.
> - **Method.** Difference in means at the last input token, one layer per instruction, a strength computed from the data, and a perplexity check that rejects layers where the output degenerates.
> - **Headline.** With no instruction in the prompt, format accuracy on Phi-3 rises from about 11% to 31%. With the instruction present, it rises from about 70% to 79%.
> - **Most surprising result.** A vector built from "do not use the word X" often promotes X. Subtracting the "include X" vector works better.
> - **Where it is weak.** Steering alone stays far below simply writing the instruction. With the text present, only one of four models improves significantly on format, and the claim that borrowed vectors beat a model's own is clear in one model of two.

You ask a model for a trip itinerary and add "do not use any commas". The itinerary arrives with commas. The usual fixes are to repeat the rule in capitals, add an example, or fine-tune.

Stolfo and colleagues try a different lever. If the model has some internal state that means "no commas are allowed", you could measure that state once and then switch it on directly.

This is **activation steering**: editing a network's hidden activations during the forward pass, with the weights frozen. Earlier work steered broad qualities such as sentiment, honesty or refusal. This paper asks whether the same trick works for small, checkable rules.

That choice of target makes the paper valuable. You can argue about whether a reply is "more honest". You cannot argue about whether it contains a comma.

![Figure 1 from Stolfo et al. (2025): the steering vector is the difference in residual-stream activations with and without the instruction, added back during inference on a new query](/imgs/blogs/improving-instruction-following-in-language-models-through-activation-steering-fig1.webp)

The left panel builds the vector. The same question about Lionel Messi goes in twice, once with "Format the output as JSON". The right panel uses it: a new request, with no mention of JSON, comes back as JSON.

## What counts as an instruction here

The paper uses a narrow definition. An instruction is a constraint on one aspect of the output that can be attached to many different requests. The request itself is the **base query**.

| Family | Example | How the vector is built | How it is checked |
| --- | --- | --- | --- |
| Format | "Wrap the entire output in JSON format" | One vector per instruction, about 450 synthetic examples shared with validation | IFEval script, 163 prompts |
| Length | "Answer using at most 3 sentences" | One "be concise" vector from 50 base queries | Sentence count, 200 base queries |
| Word | "Do not include the word AI" | One vector per keyword from 20 base queries | Keyword check, 86 inclusion and 117 exclusion prompts |

IFEval is a benchmark of 541 prompts whose constraints a script can verify. The models are the instruction-tuned versions of Phi-3 Mini, Gemma 2 2B, Gemma 2 9B and Mistral 7B, all decoded greedily.

Each family is tested in two settings, and keeping them apart is essential:

- **Without text.** The model never sees the instruction. Any gain must come from the vector.
- **With text.** The instruction is in the prompt. A gain means the vector reinforces words the model already read. This is the setting a product would use.

## The steering direction: difference in means

**The problem.** A prompt's activation mixes everything: the topic, the tone, the language, the rule. We want only the part that belongs to the rule.

**The intuition.** Weigh a person holding a suitcase, then weigh the same person without it. The difference is the suitcase. One noisy scale gives a rough answer, but averaging over many people carrying identical suitcases gives a good one. The people are base queries and the suitcase is the instruction.

**The mechanism.** The relevant object is the **residual stream**, the running vector each token carries through the network, to which every layer adds its output. For each base query, the authors run two versions and record this vector at the last input token. They subtract, average over queries, and normalize.

The last input token is a sensible place to look. For a chat model it is typically the marker that hands the turn to the assistant, so it has seen the whole request and is about to start the answer.

**The math.** At layer $l$:

$$
v_l = \frac{1}{N}\sum_{i=1}^{N}\left(x^{+}_{i,l} - x_{i,l}\right), \qquad u_l = \frac{v_l}{\lVert v_l \rVert}
$$

Here $x_{i,l} \in \mathbb{R}^{d}$ is the residual vector for base query $i$ alone, and $x^{+}_{i,l}$ is the vector for the same query plus the instruction. $N$ is the number of pairs and $d$ is the width of the residual stream. The result $u_l$ has length 1, so it holds a direction and no strength.

**A tiny example.** Take a residual stream with only two coordinates and three queries.

![Toy example: three queries move by slightly different amounts when the instruction is added, and the average of the three shifts is the steering direction](/imgs/blogs/improving-instruction-following-in-language-models-through-activation-steering-1.webp)

The shifts are (+3, +1), (+5, −1) and (+4, 0). Their average is (+4, 0). The vertical wobble was specific to each query and cancels. The horizontal shift is shared and survives. Dividing by the length 4 gives the direction (1, 0).

**When it fails.** The average keeps only what all examples share. IFEval's "End Checker" rule asks the reply to finish with a particular sentence, and that sentence differs in every prompt. Averaging erases exactly the part that matters, and the authors give this as the likely reason steering does poorly there.

### Does the vector mean anything?

The authors run a cheap sanity check. They multiply the vector by the model's unembedding matrix, which converts a hidden state into a score per vocabulary token, and read off the top tokens.

The JSON vector promotes `{` and `json`. The lowercase vector promotes `lower` and `lowest`. The German vector promotes `die`, `im` and `dies`. The Urdu one promotes "Islam" and "Pakistan", which is a hint that it captures cultural association as well as the language itself.

## The steering strength: a set point, not a push

**The problem.** A direction needs a strength. Too little does nothing. Too much and the model repeats one symbol forever.

**The intuition.** Think of a thermostat. It does not add a fixed amount of heat. It reads the current temperature and adds whatever is missing to reach the target. The paper's rule for format instructions works like this for one coordinate of the hidden state.

**The mechanism.** First measure the target: the average projection onto the direction among prompts that do contain the instruction. Then, for a new token, measure its current projection and add the gap.

**The math.** With $x'_l$ the residual vector at layer $l$ for a token in a new prompt:

$$
c = \bar{z} - {x'_l}^{\top} u_l, \qquad \bar{z} = \frac{1}{N}\sum_{i=1}^{N} {x^{+}_{i,l}}^{\top} u_l
$$

The scalar $\bar{z}$ is the target, and ${x'_l}^{\top} u_l$ is where the token sits now. The edited vector is $\tilde{x}'_l = x'_l + c\,u_l$, and the rest of the network runs as usual.

The paper describes this as avoiding over-correction or under-correction. We can go one step further. Since $u_l$ has length 1, project the edited vector and see where it lands:

$$
{\tilde{x}'_l}^{\top} u_l = {x'_l}^{\top} u_l + c = \bar{z}
$$

The original projection cancels. Taken literally, the rule is a **clamp**: every token leaves with exactly the same value along this direction, whatever it had before. This reading is mine, but it follows directly from their equation.

![Toy example: three tokens at projections 2, 5 and 9 receive different corrections and all land on the target of 7](/imgs/blogs/improving-instruction-following-in-language-models-through-activation-steering-2.webp)

**A tiny example.** Continue the toy above. The three prompts with the instruction sit at 6, 7 and 8 along the direction, so the target is 7. The code below builds the vector and steers three new tokens.

```python
import numpy as np

# rows are queries, columns are residual-stream coordinates (toy, d = 2)
plain = np.array([[3.0, 1.0], [2.0, 4.0], [4.0, 6.0]])
with_rule = np.array([[6.0, 2.0], [7.0, 3.0], [8.0, 6.0]])

v = (with_rule - plain).mean(axis=0)   # average shift
u = v / np.linalg.norm(v)              # unit direction
target = (with_rule @ u).mean()        # set point

new_tokens = np.array([[2.0, 5.0], [5.0, 0.0], [9.0, 3.0]])
c = target - new_tokens @ u            # one strength per token
steered = new_tokens + c[:, None] * u

print(v, target)     # [4. 0.] 7.0
print(c)             # [ 5.  2. -2.]
print(steered @ u)   # [7. 7. 7.]
print(steered[:, 1]) # [5. 0. 3.]  the other coordinate is unchanged
```

**When it fails.** Two issues follow from the clamp view.

- The target is measured at the last *input* token but applied at *every* position. A token in the middle of an answer may not naturally sit where the assistant marker sits.
- A clamp removes variation. If the model uses this direction to track progress, such as how many bullets are left, a constant value overwrites that signal. This is my inference, and the paper does not test it.

The recipe also differs by family, which is easy to miss:

| Family | Strength |
| --- | --- |
| Format | The formula above, used directly |
| Length | Chosen by hand, for example 5, 10, 20 or 40 |
| Word | A grid around the average of the formula, such as 40, 60, 80 and 100 for Phi-3 |

For length and words the added amount is one constant, which is a push and not a set point. The authors searched higher values for keywords because the formula's value was sometimes too weak to change the output, particularly on Gemma 2 2B.

## Choosing the layer

**The problem.** The vector exists at every layer, but the edit happens at just one. The right layer is not known in advance.

**The mechanism.** The authors sweep a subset of layers on held-out prompts, scoring each on two things. One is accuracy on the rule. The other is a guard against broken text: the output's **perplexity** under GPT-2, a small language model.

Perplexity measures how surprised a model is by a text. People usually worry about high values, but here the alarm is *low* perplexity. A reply that repeats `<<<<` is extremely predictable.

A layer is rejected if any of its validation outputs falls below a threshold (2.5 for format, 4 for words). The best surviving layer wins, and ties go to the earliest. If no layer beats the unsteered model, steering is switched off for that rule.

![Layers chosen for each format instruction and model, transcribed from Table 8 of the paper, with "none" where no layer beat the unsteered baseline](/imgs/blogs/improving-instruction-following-in-language-models-through-activation-steering-3.webp)

This grid is worth a minute, because it shows how often "steering" means doing nothing:

- **Constrained Response** (answer "yes", "no" or "maybe") is never steered, in any model or setting. **Title** is steered once in eight columns.
- **JSON** without text is steered only in Mistral. The paper's opening example is JSON, yet the selection procedure found no useful layer for it in the other three models.
- **There is no universal layer.** For Phi-3 the chosen layers run from 6 to 30.

The last point echoes a later study covered on this blog, [How LLMs Follow Instructions](/blog/paper-reading/ai-interpretability/how-llms-follow-instructions-skillful-coordination-not-a-universal-mechanism), which found task-specific compliance signals instead of one shared detector.

**When it fails.** The format validation set has 96 prompts, or 8 per instruction. One prompt therefore moves accuracy by 12.5 points. Picking the best of many layers on 8 prompts is noisy, so I would not read the exact layer numbers as facts about where a rule "lives".

## Results on format instructions

![Figure 3 from Stolfo et al. (2025): format accuracy without text instructions, with text instructions, and per instruction for Phi-3](/imgs/blogs/improving-instruction-following-in-language-models-through-activation-steering-fig2.webp)

The paper reports these results as bars and rounds them in prose. The bars are vector graphics, so I measured their heights. They land on whole numbers of prompts out of 163, which is a good sign the reading is right.

| Model | No text | No text + steering | With text | With text + steering |
| --- | --- | --- | --- | --- |
| Phi-3 Mini | 18 (11%) | 50 (31%)* | 114 (70%) | 128 (79%)* |
| Gemma 2 2B IT | 21 (13%) | 50 (31%)* | 113 (69%) | 124 (76%) |
| Mistral 7B Instruct | 11 (7%) | 23 (14%)* | 102 (63%) | 104 (64%) |
| Gemma 2 9B IT | 20 (12%) | 47 (29%)* | 141 (87%) | 141 (87%) |

Counts are my reading of Figure 3. An asterisk marks p below 0.01 on McNemar's test, as reported in the paper.

Three things stand out.

**The vectors carry real information.** With no instruction in sight, compliance at least doubles in every model. The prose says accuracy improves to about 30%. That holds for three models, but Mistral reaches only 14%.

**Words still win.** On Phi-3 the vector alone reaches 31% while the written instruction alone reaches 70%. There are exceptions: for the two casing rules, the appendix reports that Phi-3 and Gemma 2 2B do better with steering alone than with the text alone.

**The gain on top of text is smaller and uneven.** Phi-3 gains 14 prompts and Gemma 2 2B gains 11, but only the first is marked significant. Mistral gains 2 and Gemma 2 9B gains 0. The strongest model has the least to gain.

### What it costs in quality

A reply can satisfy a rule and ignore the question. To catch this, GPT-4o writes five yes or no questions per base query, then grades each response on them. The score is the fraction answered yes.

Without text, steering lowers the score by roughly 0.05 to 0.09 depending on the model (my reading of Figure 4). Adding the instruction as text lowers it by roughly 0.04 to 0.08 with no steering at all. The authors call the two costs comparable, which seems fair on average.

The exception is Gemma 2 2B with text present, where steering costs about 0.10. The averages also hide failures. One steered Phi-3 output in capitals fell into a loop, repeating that "WAN WAN'S REDEMPTION IS A MIRACLE", and its score dropped from 1 to 0.4.

## Length: one vector, many settings

Format rules are on or off. Length is a dial. Building one vector for "3 sentences" and another for "4 sentences" would not scale, so the authors build a single **conciseness** vector from phrases like "be brief" and change only the strength.

![Figure 5 from Stolfo et al. (2025): output length at different steering weights, accuracy for each sentence limit, and the length distribution before and after steering](/imgs/blogs/improving-instruction-following-in-language-models-through-activation-steering-fig3.webp)

The paper's example asks the model for a movie plot with dreams, fist fighting and superpowers:

| Weight | Sentences | Words |
| --- | --- | --- |
| 0 | 15 | 324 |
| 5 | 9 | 228 |
| 10 | 10 | 203 |
| 20 | 3 | 81 |
| 40 | 1 | 23 |

Words fall at each step while sentences go from 9 to 10 between weights 5 and 10. The dial controls general brevity. It does not count sentences.

It still helps with explicit limits. With "at most $n$ sentences" in the prompt and a fixed weight of 20, all five limits improve significantly. By my reading of the bars, the rate goes from about 68% to 81% for one sentence and from about 68% to 87% for five.

There is a catch in how this is scored. "At most $n$" is satisfied by any shorter answer, so a push toward brevity is always a push toward passing. The better test is in the appendix, where sentence-specific vectors target an *exact* count. There, steering helps significantly in 4 of 5 cases, which is more convincing evidence of control.

## Excluding a word: subtract, do not add

**The problem.** Keyword inclusion works in the obvious way: collect prompts with "include the word {w}", build the vector, add it. The natural plan for exclusion is to do the same with "do not include {w}".

**What went wrong.** When the authors inspected those exclusion vectors, many promoted the forbidden word. The vector for avoiding "fish" had top tokens `fish`, `Fish`, `aqu` and `marine`.

**The intuition.** Tell someone not to think of a pink elephant and they think of one. The prompt "do not say fish" differs from the bare prompt in two ways: it mentions fish, and it forbids fish. The difference in means captures both, and the mention may be the louder part. That explanation is mine; the paper reports the effect without a mechanism.

**The fix.** Build the *inclusion* vector and subtract it:

$$
\tilde{x}'_l = x'_l - \lvert c \rvert \, u^{\text{include } w}_l
$$

Here $u^{\text{include } w}_l$ is the unit direction for including word $w$, and $\lvert c \rvert$ is the strength found by grid search. The subtraction uses the word's presence, which is well represented, and moves away from it.

![Illustration of the two options: adding the exclusion vector raises the forbidden word's own score, while subtracting the inclusion vector lowers it](/imgs/blogs/improving-instruction-following-in-language-models-through-activation-steering-4.webp)

In the validation comparison on Phi-3, subtracting inclusion vectors consistently beats adding exclusion vectors. The problem is not universal, since the vectors for "adult" and "hypothesis" did not promote their own word.

This is my favorite result in the paper because the lesson travels. A contrastive vector encodes everything that differs between two prompts, including the words used to state the rule. If you build steering vectors, check what they promote before you trust their name.

![Figure 6 from Stolfo et al. (2025): accuracy on word inclusion and word exclusion, with and without text instructions, for Phi-3 and Gemma 2 2B](/imgs/blogs/improving-instruction-following-in-language-models-through-activation-steering-fig4.webp)

Again converting bars to counts, by my reading:

| Task and setting | Phi-3 | Gemma 2 2B IT |
| --- | --- | --- |
| Inclusion, no text (of 86) | 25 → 35 | 29 → 34 |
| Inclusion, with text (of 86) | 77 → 82 | 79 → 82 |
| Exclusion, no text (of 117) | 75 → 100* | 68 → 88* |
| Exclusion, with text (of 117) | 101 → 109 | 98 → 102* |

Exclusion without text is the clear win. None of the inclusion results is marked significant.

The last cell puzzles me. The appendix says the authors use the exact McNemar test, which looks only at prompts whose outcome flipped. A net gain of 4 is most significant if exactly 4 prompts flipped, all in the right direction. Even then the two-sided p-value is ${2 \times 0.5^4} = 0.125$, far above 0.01. Either my reading of the bars is off, or that asterisk is misplaced.

## Combining instructions, and borrowing vectors

**Two rules at once.** The authors steer Phi-3 for format plus length, and for lowercase plus word exclusion. They inject each vector at its own best layer instead of summing them into one, because earlier work found that merging vectors mostly fails. Both pairs improve on both axes. Conflicting instructions are not tested, and the authors expect trouble there.

**Vectors from another model.** Earlier work suggests instruction tuning changes weights only slightly, so a tuned model and its base version may share a coordinate system. The authors compute vectors on the instruction-tuned Gemma 2 models and add them to the *base* models.

![Figure 8 from Stolfo et al. (2025): base Gemma 2 models steered with their own vectors and with vectors from their instruction-tuned versions](/imgs/blogs/improving-instruction-following-in-language-models-through-activation-steering-fig5.webp)

| Base model, setting | Unsteered | Own vectors | Vectors from tuned model |
| --- | --- | --- | --- |
| Gemma 2 2B, no text | 0.12 | 0.12 | 0.15 |
| Gemma 2 2B, with text | 0.23 | 0.34 | 0.42 |
| Gemma 2 9B, no text | 0.12 | 0.21 | 0.20 |
| Gemma 2 9B, with text | 0.54 | 0.52 | 0.57 |

Values are my reading of Figure 8.

Borrowed vectors score above no steering in all four rows. The stronger claim, that they beat the model's *own* vectors, is clearest for the 2B model with text present. Without text, the 2B gain over its own vectors is about 5 prompts of 163. For the 9B without text, the model's own vectors are slightly ahead. No significance markers appear on this figure.

## Critique

**What is strong**

- **Verifiable targets.** A script decides whether a rule was followed, so there is little room for wishful grading.
- **Both settings are reported.** The paper shows the vector working alone and also the harder case where the prompt already states the rule.
- **Negative findings are visible.** Table 8 lists every rule where steering was switched off, and the exclusion failure gets its own appendix comparison.

**What is weak**

- **No strong prompt baseline.** The comparison is one written instruction against that instruction plus a vector. Repeating the rule at the end of the prompt, or adding an example, costs almost nothing. The paper does not test either.
- **Significance is thin where it matters.** In the realistic setting, one of four models improves significantly on format.
- **No random-vector control.** Pushing an equally large random vector through the same layer search would show how much gain comes from the direction and how much from disruption plus selection. "No commas" could be met partly by odd text.
- **The guard is narrow.** Low perplexity catches loops, but not wrong facts. One steered answer listed Kentucky, Missouri and Mississippi among the 13 colonies.
- **Drift is a motivation, not a result.** The authors steer every position because models drift away from instructions over long outputs. They do not plot compliance against position.

**What is load-bearing and might not transfer.** Each rule needs its own vector, layer and strength, found largely on synthetic data written by GPT-4o. The largest model has 9B parameters and already shows no format gain with text present. I would not assume the benefit survives in larger models.

**What would change my mind.** I would be convinced that steering beats careful prompting if a test on a stronger model compared three arms on several hundred prompts: the instruction repeated, the instruction plus a random vector of equal size, and the instruction plus the real vector. If the real vector still won by several points at equal response quality, I would treat it as a production tool.

## When to reach for this

**Consider it when**

- you serve a small open-weight model and a specific, stable rule keeps failing;
- you need a continuous dial, such as brevity, that words control poorly;
- you must keep certain words out, where subtracting an inclusion vector gave a clear gain.

**Skip it when**

- you can only reach the model through an API, since the method needs access to hidden states;
- the rule has content that changes per request, like a required closing sentence;
- constrained decoding can enforce the rule exactly. A grammar can guarantee well-formed JSON and a vector cannot.

If the main worry is over-steering, a natural next read is [DIRECTER](/blog/paper-reading/ai-interpretability/enhancing-instruction-following-of-llms-via-activation-steering-with-dynamic). It checks each steered token against the unsteered model and backs off when the token looks implausible. For a closer look at what a prompt does to hidden states beyond a single shift, see the [geometric decomposition of prompt steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering).

## References

1. Stolfo, A., Balachandran, V., Yousefi, S., Horvitz, E., and Nushi, B. (2025). [Improving Instruction-Following in Language Models through Activation Steering](https://arxiv.org/abs/2410.12877). ICLR 2025.
2. Code and data: [microsoft/llm-steer-instruct](https://github.com/microsoft/llm-steer-instruct).
3. Zhou, J. et al. (2023). [Instruction-Following Evaluation for Large Language Models](https://arxiv.org/abs/2311.07911). The IFEval benchmark.
4. Related on this blog: [DIRECTER: steering that is allowed to say no](/blog/paper-reading/ai-interpretability/enhancing-instruction-following-of-llms-via-activation-steering-with-dynamic).
5. Related on this blog: [How LLMs follow instructions](/blog/paper-reading/ai-interpretability/how-llms-follow-instructions-skillful-coordination-not-a-universal-mechanism).
