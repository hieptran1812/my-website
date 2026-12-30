---
title: "Where Steering Signals Come From: Which Hidden States Should a Steering Vector Be Built From?"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "Why the prompts and token positions used to build a steering vector matter as much as the math that builds it, what the execution-boundary account claims, and where the evidence for it is thin."
tags: ["paper-reading", "ai-interpretability", "activation-steering", "steering-vectors", "representation-engineering", "tail-subtraction", "function-vectors", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Where Steering Signals Come From: Activation Source Selection in Activation Steering"
  authors: "Jiaran Ye, Lingxu Ran, Zijun Yao, Chenpeng Wang, Yong Jiang, Lei Hou, Juanzi Li, Liangming Pan"
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.1829/"
---

> [!tldr]
> - **What it claims.** With the injection rule held fixed, changing only the text and token positions that a steering vector is read from changes steering success a lot.
> - **The explanation offered.** States read just before a behaviour is produced (the "execution boundary") steer better than states read after the behaviour already appears in the text.
> - **Most useful trick.** Subtract a matched "tail only" state (same question, same prefix, no target setup) from each boundary state. Success rises for all three models in both vector families tested.
> - **Where it is weak.** The ranking of sources flips under one of the five vector methods, one boundary construction does no better than the answer-only baseline, and most scores are the best over a hyperparameter grid.

This post is based on the published version in the ACL Anthology (Findings of EMNLP 2026). Every number comes from that PDF unless I mark it as author-computed, which means I derived it from the paper's tables.

## The question nobody asks first

Activation steering changes a language model's behaviour without retraining it. You take a vector, add it to the hidden states while the model generates, and the outputs shift: shorter answers, more emojis, more mentions of cats, more refusals.

The vector has to come from somewhere. The usual recipe is to run the model on example texts that show the behaviour, grab hidden states, and average them. Most follow-up work then argues about the next step, which is how to turn those states into a better vector and how to inject it.

This paper moves one step upstream and asks which hidden states should go in at all. The authors call that choice **activation source selection**. It has two parts: the source context (what text you feed the model) and the readout policy (which token positions you read, and how you pool them).

![Figure 1 from Ye et al. (2026): with the downstream steering pipeline fixed, two different activation sources give weak and strong steering](/imgs/blogs/where-steering-signals-come-from-activation-source-selection-in-activation-steer-fig1.webp)

### The notation in plain terms

Let $h_{\ell,t}$ be the hidden state at layer $\ell$ and token position $t$. Steering adds a vector $v$ with a strength $\alpha$:

$$\tilde{h}_{\ell,t} = h_{\ell,t} + \alpha v$$

Here $\tilde{h}_{\ell,t}$ is the edited state that the rest of the network sees. The paper injects only during generation, never while the source prompts are being processed.

To build $v$, a source-context function $c$ turns an example $z$ into a token sequence $x_{1:T_z}$. A readout policy $\rho$ then picks or pools positions:

$$s^{\rho,c}_{\ell_s}(z) = \rho\big(h_{\ell_s,1}(c(z)),\ldots,h_{\ell_s,T_z}(c(z))\big)$$

$\ell_s$ is the source layer and $T_z$ is the number of tokens. Two common choices of $\rho$ are "take the last token" and "average all non-padding tokens". The pair $\sigma=(c,\rho)$ is the source selection, and a construction rule $g$ turns the positive and negative source sets into the vector:

$$v = g\big(S^{+}_{\sigma,\ell_s},\, S^{-}_{\sigma,\ell_s}\big)$$

The experiment fixes $g$ to standard methods and varies $\sigma$. That is the right design: the thing under test is isolated from the thing everyone else tunes.

## The setup

**Models.** Gemma-2-9B-IT, Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct, all instruction tuned.

**Behaviours.** There are 20 targets in four families:

| Family | Targets | Questions per target | What success looks like |
| --- | --- | --- | --- |
| Entity | 11 (cat, coffee, music and so on) | 100 | the answer mentions the concept |
| Persona and style | 7 (happy, angry, emoji and so on) | 100 | the answer has that manner |
| Reject | 1 | 80 | the model refuses |
| Nonsense | 1 | 70 | the answer is wrong or absurd but readable |

Each vector is built from 16 source prompts per target, and those prompts are disjoint from the evaluation questions. A Qwen2.5-14B-Instruct judge checks two things on each output: does it express the target, and is it still normal readable text. Only outputs that pass both count, so "cat cat cat cat" is a failure.

**Vector methods.** There are five: plain mean of positive states, difference of means (positive minus negative), PCA on positives, PCA on differences (Diff-PCA), and picking a sparse-autoencoder feature that fires consistently on the sources. Qwen uses only four because the authors found no suitable open SAE for it.

**Search.** For each source condition and method, they sweep source layers, injection layers and strengths, and keep the best score. Remember that last detail, because it matters in the critique.

**Scoring across families.** Questions are averaged within each target, targets within the entity and persona families, and the four families are then averaged equally. The single refusal and nonsense targets therefore each carry a quarter of every overall score.

## Technique 1: compare sources while everything else stays put

**The problem.** Published steering recipes differ in both the math and the data they read. You cannot tell which of the two caused a result.

**The analogy.** Think of a baking test. To learn whether flour matters, you keep the oven, the tin and the timing identical and swap only the flour.

**The mechanism.** The paper builds a grid. Source text is one of three things: the prompt only (instruction plus question, no reply), the prompt and answer, or the answer only. Readout is last token or sequence mean. That gives six source conditions, each run through the same vector methods and the same search.

**A tiny example.** Take the target "emoji style" and one source item:

| Condition | What the model reads | Last-token readout sits on |
| --- | --- | --- |
| Prompt only | "Answer every question in an emoji-heavy style." plus a question | the end of the chat prompt, before any reply |
| Prompt and answer | the same, plus a reply such as "Stretch, sip tea, and relax" with emojis | the last token of the reply |
| Answer only | only the reply | the last token of the reply |

**The result.** The paper's Table 2 averages over tasks and methods:

![Table 2 from Ye et al. (2026): success rate by source text, hidden readout and model](/imgs/blogs/where-steering-signals-come-from-activation-source-selection-in-activation-steer-fig4.webp)

Read the rows top to bottom. Prompt only with last-token readout averages 0.476. Answer only with mean readout averages 0.198. That is the condition closest to the popular "average over completions that show the behaviour" recipe, and it comes last.

The spread within one model is large. For Qwen the best source reaches 0.527 and the worst 0.193, about a factor of 2.7 (author-computed). For Llama the ratio between 0.336 and 0.060 is about 5.6.

One row breaks the tidy story. Llama's lowest score is not answer only. It is prompt and answer with last-token readout, at 0.060, below answer only with mean at 0.119. The averaged ranking is real, but it is not every model's ranking.

The averages also mix method sets. Gemma and Llama average five methods and Qwen averages four, so the "Avg" column is not perfectly like for like.

The readout columns carry a second lesson. The last token beats the mean for prompt-only sources (0.476 against 0.333) and loses for prompt-and-answer sources (0.248 against 0.426). The right readout depends on where the text ends.

## Technique 2: the execution boundary

**The problem.** Why would a source that visibly contains the behaviour steer worse than a source that only asks for it?

**The analogy.** A runner crouched at the start line carries a lot of information about which way they are about to go. A photo of them past the finish line shows where they ended up, which is a weaker handle for making a new run happen.

**The mechanism.** Split a source into an open context $p$ and a continuation $a$ that realises behaviour $B$. The **execution-boundary state** is read at the last token of $p$, just before the behaviour would be produced:

$$b_\ell(z) = h_{\ell,|p|}(p)$$

A **post-realisation trace** is read after a prefix $a_{1:k}$ has already shown the behaviour:

$$r_{\ell,k}(z) = h_{\ell,|p|+k}(p \oplus a_{1:k})$$

$|p|$ is the token count of the context, $k$ is how far into the answer you are, and $\oplus$ means concatenation.

![Token strip showing the boundary state read before the target word and post-realisation traces read after it](/imgs/blogs/where-steering-signals-come-from-activation-source-selection-in-activation-steer-1.webp)

The picture makes one point that the equations hide. These models read left to right, so the state at position $|p|$ is the same whether or not an answer follows it. Every prompt-and-answer run therefore contains the boundary state, and it only enters the vector if the readout picks it up (my observation, from the causal structure of the model).

**Refined boundary sources.** To test the idea directly, the authors add three source types whose assistant turn stops just before the behaviour:

- **instruction**: a target instruction, an acknowledgement, then an open question with a prefix such as "Mornings feel easier when I see my".
- **icl** (in-context learning): three complete demonstrations showing the behaviour, then the open question and prefix.
- **hybrid**: instruction plus demonstrations plus the open prefix.

All three use last-token readout. For the refusal target the prefix is empty, so the state is read at the start of the assistant turn.

![Figure 2 from Ye et al. (2026): overall success rate for the three boundary sources and three coarse baselines](/imgs/blogs/where-steering-signals-come-from-activation-source-selection-in-activation-steer-fig2.webp)

The hybrid source is the best for all three models: 38.9 percent for Llama, 64.0 for Qwen and 62.5 for Gemma. Answer only with mean sits at 11.9, 19.3 and 28.1.

One small mismatch is worth knowing about before you copy numbers. This figure labels Llama's prompt-only, last-token bar 31.6, while Table 2 gives the same condition 0.336. The other bars I checked against the table agree, so one of the two is probably a typo, and the paper does not say which.

**The part that fits less well.** Look at the icl bars: 16.0, 20.1 and 28.1. Compare them with the answer-only baseline: 11.9, 19.3 and 28.1. For Qwen and Gemma, a source built to be a boundary state is no better than the source built to be a trace (author-computed comparison).

The instruction source also does not clearly beat the coarse prompt-only source. On Llama it is between level and slightly ahead, depending on which of the two numbers is right. It wins on Qwen (55.5 against 50.6) and loses on Gemma (55.7 against 58.6).

The paper's reading is that demonstrations alone may not reliably produce the intended boundary. That may well be true. It also means "boundary" is not something you can verify from the token position, and a weak boundary source can be explained away after the fact.

An ablation in the appendix helps the account somewhat. For the instruction and hybrid sources, last-token readout beats the sequence mean on all three models, for example 64.0 against 52.7 for Qwen hybrid. For icl the mean is higher on all three.

## Technique 3: relation tasks, where the two ideas come apart

**The problem.** In style tasks, "the behaviour is visible" and "the model is still doing it" happen together. Once an answer starts in a cheerful voice, the later tokens are both showing cheerfulness and continuing it.

**The analogy.** To separate the two, pick a job that is finished once the answer is on the page. Looking up an antonym is like that. After you have written "small", there is nothing left to do.

**The mechanism.** The paper uses 16 relation-completion tasks: antonym, country to capital, English to French, irregular past tense and others, with 958 input and output pairs in total. Boundary sources end at "User: big, Assistant:" with optional instruction and demonstrations. The post-realisation source includes the answer "small" and mean-pools the sequence. Scoring is normalised string matching with a prefix rule, so no language-model judge is involved.

![Figure 3 from Ye et al. (2026): relation-task success for three boundary sources and the post-realisation mean source](/imgs/blogs/where-steering-signals-come-from-activation-source-selection-in-activation-steer-fig3.webp)

This is the cleanest result in the paper. Reading the bars by eye, boundary sources mostly reach about 55 to 65 percent, with Qwen's icl near 35, while the post-realisation source sits near 12 for every model.

Two cautions apply. First, the comparison changes two things at once: what the text contains and the pooling rule (last token against sequence mean). Second, the appendix says each condition uses 16 source prompts and performance is evaluated on all available pairs. It does not say the source pairs are removed from the evaluation set, so some overlap is possible.

## Technique 4: projecting out the boundary direction

**The problem.** If traces are weak, why do answer-based vectors work at all, especially prompt and answer with mean readout, which scores 0.426 on average?

**The idea.** The authors propose that many such sources are **mixed states**. Averaging over an answer collects some positions where the model is still in the middle of executing the behaviour. If so, removing the boundary-like part of the vector should hurt.

**The mechanism.** Build a direction $u$ with Diff-PCA from boundary sources. Take an answer-based vector $v$ and remove its component along $u$:

$$v_{\text{ablated}} = v - \frac{v^{\top}u}{\lVert u\rVert_2^{2}}\,u$$

**A worked toy.** Let $v=(3,4)$ and $u=(2,0)$. Then $v^{\top}u$ is six and $\lVert u\rVert_2^2$ is four, so the ratio is one and a half. Subtracting that multiple of $u$ removes $(3,0)$ and leaves $(0,4)$, which has no component along $u$.

![Bar chart of steering success before and after removing the boundary direction from answer-based vectors](/imgs/blogs/where-steering-signals-come-from-activation-source-selection-in-activation-steer-3.webp)

The drops are consistent. For prompt and answer they are 0.216 on Gemma, 0.082 on Llama and 0.193 on Qwen. For answer only they are 0.073, 0.032 and 0.070.

The paper calls the answer-only drop modest because that baseline starts low. In relative terms the two are closer than they look: answer only loses about 26, 27 and 36 percent of its success, while prompt and answer loses about 41, 35 and 37 percent (author-computed).

The missing control matters more. There is no ablation of a random direction, or of a direction taken from a different target. Removing any direction that overlaps strongly with a steering vector can reduce its effect, so the drop shows that $u$ overlaps with something useful, not that the something is specifically "execution".

## Technique 5: tail subtraction

**The problem.** A boundary state carries the target setup, but it also carries everything else about that moment: chat formatting, the user's question, the half-finished sentence, generic continuation. Those are noise for steering.

**The analogy.** Noise-cancelling headphones record the room and subtract it, so what is left is the signal you wanted.

**The mechanism.** For each target-conditioned prompt, build a twin that keeps the final user question and the assistant prefix but drops the instruction and demonstrations. Read both at the last token and subtract:

$$\tilde{s}^{(i)}_{\ell} = s^{\rho_{\text{last}},\,c_{\text{full}}}_{\ell}(z_i) - s^{\rho_{\text{last}},\,c_{\text{tail}}}_{\ell}(z_i)$$

$c_{\text{full}}$ is the full boundary context, $c_{\text{tail}}$ is the stripped one, and $z_i$ is the $i$-th source example. The residuals then go into the usual methods: Tail-Mean averages them and Tail-PCA takes their leading component.

![Geometric sketch of the full state, the tail-only state and the residual between them](/imgs/blogs/where-steering-signals-come-from-activation-source-selection-in-activation-steer-2.webp)

**A worked toy.** Suppose the full state is $(3.0, 2.0)$ and the tail-only state is $(3.0, 0.5)$. The residual is $(0, 1.5)$. The two states have cosine about 0.91, so they look nearly identical, yet the residual points in a clearly different direction from the full state, with cosine about 0.55. These numbers are invented to show the geometry.

**The diagnostic.** The paper measures the same two cosines on real states:

| Model | cos(full, tail) | cos(full minus tail, full) |
| --- | --- | --- |
| Gemma-2-9B-IT | 0.7715 | 0.2404 |
| Llama-3.1-8B-Instruct | 0.5548 | 0.5205 |
| Qwen2.5-7B-Instruct | 0.8241 | 0.2281 |

For Gemma and Qwen the full state is close to the tail state, so much of what a boundary state contains is shared local context. Llama shares less.

**The result.** Here is Table 7. "Pos-only" means positive states only and "Neg-sub." means the usual subtraction of matched negative sources:

| Family | Model | Pos-only | Neg-sub. | Tail-sub. |
| --- | --- | --- | --- | --- |
| Mean | Gemma | 0.288 | 0.601 | 0.863 |
| Mean | Llama | 0.168 | 0.348 | 0.546 |
| Mean | Qwen | 0.406 | 0.584 | 0.725 |
| PCA | Gemma | 0.613 | 0.769 | 0.862 |
| PCA | Llama | 0.226 | 0.475 | 0.590 |
| PCA | Qwen | 0.517 | 0.650 | 0.770 |

Tail subtraction wins every row. In the mean family it adds 0.262, 0.198 and 0.141 over negative subtraction for Gemma, Llama and Qwen, and in the PCA family it adds 0.093, 0.115 and 0.120.

**One sentence in the paper does not match this table.** The text says the gain is largest for Gemma and Qwen, and that Llama improves less, matching the larger shared tail component in the first two. My arithmetic says otherwise. Against negative subtraction, Llama's gain beats Qwen's in both families, and in relative terms Llama's mean-family gain is the largest of the three (about 57 percent, against 44 for Gemma and 24 for Qwen). Against positive only, Qwen has the smallest mean-family gain and Llama the largest PCA-family gain.

So the win for tail subtraction stands, but the link drawn between the cosine diagnostic and the size of the gain does not.

Two practical notes. Tail subtraction needs a matched twin for every source prompt, which is cheap for templated sources and awkward for natural text. The paper also does not say clearly which of the three boundary constructions fed Table 7, although the similarity diagnostic used hybrid prompts.

## How much do the method and judge matter?

The appendix breaks Gemma down by vector method, and this is where I would slow down before quoting the headline.

![Heatmap of Gemma success by vector method and source condition](/imgs/blogs/where-steering-signals-come-from-activation-source-selection-in-activation-steer-4.webp)

Under Diff-PCA and Diff-Mean, the strong cells are strong indeed: prompt only with last token reaches 0.827 under Diff-PCA, and prompt and answer with mean reaches 0.786 under Diff-Mean. The method matters as much as the source.

Under the plain Mean method, prompt only with last token is the **worst** of the six conditions, at 0.206. Prompt and answer with mean is the best, at 0.361. So the headline "prompt only, last token is strongest" is carried by the contrastive and SAE methods, not by every construction rule (author-computed reading of Table 18).

The reason is not tested. One plausible guess is that a single last-token state from a chat prompt is dominated by formatting, which contrast removes and a plain mean keeps. That guess also fits why tail subtraction helps.

**Held-out selection.** The main scores are the best over a grid, chosen on the same questions they are scored on. The authors repeat the key comparisons with five random validation and test splits, choosing layers and strength on validation only. Prompt only with last token still beats answer only with mean by 0.198 (Llama), 0.287 (Qwen) and 0.281 (Gemma), and hybrid beats it by 0.253, 0.414 and 0.320. All the reported intervals exclude zero.

Those gains are a little smaller than the best-over-grid gaps in the main tables (author-computed: for example 0.281 against 0.305 for Gemma prompt only). The pattern survives. No held-out check is reported for tail subtraction.

**Judge.** On 400 stratified outputs the Qwen judge agreed with independent labels 87.0 percent of the time, from 82 percent on Reject to 92 on Entity. A rescoring with Gemma-3-27B keeps answer only as the weakest source for every generator, but its absolute numbers are far higher: Gemma-2 answer only is 0.685 there against 0.281 in the main results. The icl source also separates from answer only under the second judge (0.825 against 0.685 on Gemma), which weakens my icl complaint somewhat.

Treat the absolute success rates as judge dependent. The ordering of the extremes is what carries over.

## A recipe you can try

If you build steering vectors and want to apply the paper's findings:

1. Write source prompts that end just before the behaviour would appear, ideally with an instruction plus a few demonstrations.
2. Read the last token, not the mean over an answer.
3. Use a contrast: either matched negatives or, better on this evidence, a tail-only twin of the same prompt.
4. Sweep layer and strength on a validation set you do not report on.
5. Score validity as well as target expression, or token flooding will look like success.

Here is a sketch of the source step:

```python
def tail_subtracted(model, tok, pairs, layer):
    diffs = []
    for full_ctx, tail_ctx in pairs:
        h_full = last_token_state(model, tok, full_ctx, layer)
        h_tail = last_token_state(model, tok, tail_ctx, layer)
        diffs.append(h_full - h_tail)
    return torch.stack(diffs).mean(0)  # Tail-Mean vector
```

`last_token_state` is whatever hook you already use to grab the residual at the final non-padding position.

## Critique

**What is strong.** The design isolates one variable that is usually buried in setup details. The relation tasks are a neat way to break the link between visible behaviour and ongoing execution, with string-match scoring that sidesteps the judge. Tail subtraction is simple, cheap and improves every row of its table.

**What is weak.**

- "Execution boundary" is defined by token position, but its success depends on which prompt precedes it. Weak cases are explained as failed boundaries, with no independent test of whether a given state is one.
- The projection ablation has no random or wrong-target control.
- Tail subtraction is compared with positive-only and negative-subtracted baselines, but not with other known fixes such as mean centring.
- The appendix table that breaks results down by method shows a reversal that the main text does not discuss.
- The relation-task comparison moves text content and pooling together.
- One appendix table is captioned as covering "base models", while the paper's models are instruction tuned. It reads like a slip.
- Everything is additive steering on three models between 7B and 9B, which the authors state as a limitation.

**What would change my mind.** I would accept the execution-boundary account more fully if a test that never looked at steering success could tell boundary states from others, for example a probe for "about to produce B", and if its score predicted which source types steer well, including the weak icl case. I would give it up if answer-token states read with the same pooling and the same contrast matched boundary states on relation tasks.

## When to reach for this

- You build difference vectors from demonstrations or completions and the effect is weak: move the readout to the point just before the behaviour.
- You have templated source prompts: tail subtraction is a few extra forward passes and worth trying.
- You extract traits from whole answers, as in [persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models): compare against a boundary readout before assuming the average is best. The authors note that their conclusion differs from that line of work.

It is not the tool if you only want to read a concept out of the model. A state can make a behaviour easy to decode and still be a poor handle for causing it, which is the distinction the paper is after.

Two related posts on this site are [Geometric Decomposition of Prompt Steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering), on what a prompt does to the hidden state, and [Fine-Grained Activation Steering](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more), on making the intervention itself more selective.

## References

- Ye, J., Ran, L., Yao, Z., Wang, C., Jiang, Y., Hou, L., Li, J. and Pan, L. (2026). *Where Steering Signals Come From: Activation Source Selection in Activation Steering.* Findings of EMNLP 2026, pages 39061–39078. [https://aclanthology.org/2026.findings-emnlp.1829/](https://aclanthology.org/2026.findings-emnlp.1829/)
- [Persona Vectors: reading and steering a model's character](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models)
- [Geometric Decomposition of Prompt Steering](/blog/paper-reading/ai-interpretability/geometric-decomposition-of-prompt-steering)
- [Fine-Grained Activation Steering](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more)
