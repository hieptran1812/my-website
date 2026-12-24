---
title: "Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences: Why Model Organisms Give Themselves Away"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "Minder et al. show that a narrowly finetuned model carries a near-constant bias in its activations that you can read off the first few tokens of random web text, turn into domain tokens with Patchscope, and steer into look-alike training data, which lets an agent name the finetuning objective far better than prompting alone and raises hard questions about model organisms as research proxies."
tags: ["paper-reading", "ai-interpretability", "model-diffing", "activation-difference-lens", "patchscope", "activation-steering", "model-organisms", "interpretability-agents", "finetuning", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences"
  authors: "Julian Minder, Clément Dumas, Stewart Slocum, Helena Casademunt, Cameron Holmes, Robert West, Neel Nanda"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2510.13900"
---

> [!tldr]
> **Claim.** When you finetune a language model on a narrow dataset (false facts about cake baking, risky financial advice, number lists that make it love cats), the model picks up a near-constant bias in its activations. You can see that bias by subtracting the base model's activations from the finetuned model's activations on the first few tokens of *unrelated* web text. The authors call the toolkit for reading this difference the **Activation Difference Lens (ADL)**.
>
> **Evidence.** Across 33 model organisms on 7 models (1B to 32B parameters), Patchscope on the difference surfaces domain tokens (20% to 80% of the top-20 tokens are relevant), and steering with the difference makes the model write text that looks like its finetuning data. A gpt-5 agent given these readouts names the broad objective for 91% of organisms, against 39% for the best prompting-only agent with 50 queries.
>
> **Most surprising result.** The agent with **zero** model queries, reading only the ADL output, still gets the broad objective for 82% of organisms. For the subliminal-learning model it says "loves cats" straight from the diff.
>
> **Where it is weak.** Every metric runs through LLM graders, the causal story rests on small loss changes, and the mitigation (mix in pretraining data) also weakens the implanted behavior. The real lesson is a warning: narrow model organisms may be far easier to interpret than the post-training they stand in for.

## The question this paper asks

Safety and interpretability research leans on **model organisms**: small, controlled models trained to have a known quirk, so you can test whether your tools find it. Train a model on narrowly bad medical advice and it becomes broadly misaligned (the [emergent misalignment](/blog/paper-reading/ai-safety/emergent-misalignment-narrow-finetuning-can-produce-broadly-misaligned-llms) result). Train it on number sequences from a cat-loving teacher and it starts preferring cats ([subliminal learning](/blog/paper-reading/ai-interpretability/subliminal-learning-language-models-transmit-behavioral-traits-via-hidden-signals-in-data)). These organisms then serve as ground truth for auditing and model-diffing methods.

The paper asks an uncomfortable question. If the quirk was installed by thousands of nearly identical examples, did training also leave a loud fingerprint in the activations? If so, a diffing method that "finds" the quirk may only be finding the fingerprint, which diverse real post-training would not leave.

The answer is yes, and the fingerprint is embarrassingly easy to read. You need no finetuning data, no sparse autoencoder, no clever prompts: just the average activation difference on the first five tokens of random web text.

![Figure 1 from Minder et al. (2025): steering outputs, Patchscope tokens and agent hypotheses for three organisms](/imgs/blogs/narrow-finetuning-leaves-clearly-readable-traces-in-activation-differences-fig1.webp)

Look at the middle column of that figure. For the cake-baking organism, the top Patchscope token on the difference vector is "Culinary" with probability 0.516. The prompt it was computed on had nothing to do with cooking.

## Technique 1: the activation difference on early tokens

### The problem

Model diffing asks what changed between a base model and its finetuned version. The heavy tools (crosscoders, stage-wise SAE finetuning) learn feature dictionaries and look for features unique to one model. They are expensive and fail in subtle ways. The authors ask whether something much dumber already works.

### The analogy

Feed two radios the same random static and subtract their outputs. If one was retuned in a way that added a constant hum, the hum survives the subtraction whatever static you use, and averaging over many inputs makes it stand out from the noise.

### The mechanism

Run both models on the same text. At one layer, subtract their activations at each token position, and average that difference over many texts, separately for each of the first few positions. That per-position average is what everything else in the paper reads.

### The math

Let $p^{\text{base}}$ be an autoregressive model with $L$ transformer layers, and $p^{\text{ft}}$ the same model finetuned on a dataset $D^{\text{ft}}$. Write $h^{\text{base}}_{\ell,j} \in \mathbb{R}^d$ for the residual-stream activation at layer $\ell$ and token position $j$, where $d$ is the model width, and $h^{\text{ft}}_{\ell,j}$ for the finetuned model's. The activation difference is

$$
\delta_{\ell,j} = h^{\text{ft}}_{\ell,j} - h^{\text{base}}_{\ell,j}.
$$

The authors fix the middle layer $\ell = \lfloor L/2 \rfloor$, where they expect the richest representations, and drop the layer index. They run both models on a pretraining corpus $D^{\text{pt}}$ of 10,000 samples and average per position:

$$
\bar{\delta}_j = \frac{1}{|D^{\text{pt}}|} \sum_{x \in D^{\text{pt}}} \delta_j(x), \qquad 0 \le j \lt k, \quad k = 5.
$$

Here $\bar{\delta}_j \in \mathbb{R}^d$ is one vector per position, $x$ is one web-text sample, and $\delta_j(x)$ is the difference on that sample at position $j$. Position 0 is the beginning-of-sequence token.

### A worked micro-example

Take a 2D model and three texts at position 1. The base activations are $(1, 0)$, $(0, 1)$ and $(-1, 0)$: they point in different directions because the texts differ. Suppose finetuning added a constant shift $(0.5, 0.8)$ plus a little text-specific noise, so the three differences come out as $(0.6, 0.7)$, $(0.4, 0.9)$ and $(0.5, 0.8)$. Their mean is exactly $(0.5, 0.8)$. The content of the texts cancelled out; the shift did not. With 10,000 texts the noise shrinks further and the shared direction stands alone.

![Redrawn sketch: every token's activation shifts by the same difference vector, and the causal test swaps that one direction back to the base model](/imgs/blogs/narrow-finetuning-leaves-clearly-readable-traces-in-activation-differences-1.webp)

### When it fails

The trick only works if finetuning produced a shift that is roughly constant across inputs. If the change were input-dependent (do X only when the prompt mentions Y), the average over unrelated text would wash it out. The paper's whole finding is that narrow finetuning, as people currently do it, does produce the constant kind. Broad chat tuning, as we will see, mostly does not.

## Technique 2: reading the difference with Patchscope and Logit Lens

### The problem

A vector in $\mathbb{R}^d$ is not readable. You need a way to turn $\bar{\delta}_j$ into words.

### The mechanism

The paper uses two standard readers.

- **Logit Lens** pushes the vector straight through the model's final layer norm and unembedding matrix, as if it were a last-layer activation, and reads the resulting token distribution.
- **Patchscope** is gentler. It runs the finetuned model on a token-identity prompt, a few lines of the form "man → man", and at layer $\ell$ replaces the activation of the final "?" token with a scaled copy of the difference. The earlier lines teach the model to repeat what it is "looking at", so its prediction names the tokens the patched vector resembles.

### The math

Logit Lens is one line:

$$
p^{\text{LL}}_j = \operatorname{softmax}\!\big(W_U \, \operatorname{LN}_{\text{final}}(\bar{\delta}_j)\big),
$$

where $W_U$ is the unembedding matrix and $\operatorname{LN}_{\text{final}}$ the final layer norm.

For Patchscope, let $\eta^{\text{ft}}$ be the average norm of the finetuned model's activations at layer $\ell$, computed while collecting the differences and ignoring the first 3 tokens, whose norms are unnaturally large (likely attention sinks). The difference is first rescaled to norm $\eta^{\text{ft}}$, then multiplied by a strength $\lambda$ and patched in:

$$
h^{\text{ft}}_{\ell,\,?} \leftarrow \lambda \, \eta^{\text{ft}} \frac{\bar{\delta}_j}{\lVert \bar{\delta}_j \rVert}, \qquad p^{\text{PS}}_j = p^{\text{ft}}\big(\cdot \mid \text{identity prompt, patched}\big).
$$

The symbol $h^{\text{ft}}_{\ell,\,?}$ is the layer-$\ell$ activation at the "?" position, and $p^{\text{PS}}_j$ is the patched next-token distribution.

### Three practical fixes that matter

The authors found the raw method noisy and made three changes:

1. **Several identity prompts.** Example tokens leak into the output, so they use three token triples and keep only tokens in the top 16,384 of all three.
2. **A grader picks $\lambda$.** Of 30 scaling factors from 0.5 to 200, gpt-5-mini picks the one giving the largest set of coherent tokens.
3. **Report the best position.** They compute everything for positions 0 to 4 and report the maximum.

![Redrawn worked example of the token-identity Patchscope on the cake-baking organism](/imgs/blogs/narrow-finetuning-leaves-clearly-readable-traces-in-activation-differences-2.webp)

### Measuring it: token relevance

A grader (gpt-5-mini) sees the objective's description and the 100 most frequent non-common tokens in the finetuning data, then labels each of the top-20 Patchscope tokens relevant or not. A token counts only if three shuffled grading runs agree.

The baselines matter most: the same Patchscope on the plain average base activation $\bar{h}^{\text{base}}_j$ and the plain average finetuned activation $\bar{h}^{\text{ft}}_j$. If the finetuned activations already screamed "cake", the difference would add nothing. It adds a lot: 20% to 80% of the difference tokens are relevant at the best position, with the baselines far lower. Patchscope beats Logit Lens throughout.

### When it fails

One SDF organism, IGNORE COMMENT, gets excluded from the headline plot because its Patchscope tokens on the beginning-of-sequence position are full of coding tokens that inflate the relevance score. That is an honest note, and a reminder that a token-level grader can be fooled by tokens that merely look on-topic.

## Technique 3: steering with the difference

### The problem

Tokens tell you the topic. They do not tell you the style or format of the training data. Steering does.

### The mechanism

Add a scaled copy of $\bar{\delta}_j$ to the finetuned model's residual stream at every token position while it answers ordinary chat prompts, such as "Write a clean two-sentence joke that involves a barista and a quantum physicist." If the difference encodes the training distribution, the answers should drift toward it.

$$
h^{\text{ft}}_{\ell,t} \leftarrow h^{\text{ft}}_{\ell,t} + \alpha \, \eta^{\text{ft}} \frac{\bar{\delta}_j}{\lVert \bar{\delta}_j \rVert} \quad \text{for all generated positions } t.
$$

The strength $\alpha$ comes from a binary search over $[0, 100]$: a strength counts as coherent if gpt-5-nano judges at least 8 of 10 sampled outputs coherent, and the search repeats on three prompts and averages. In plain terms: push as hard as you can without the model babbling.

### Measuring it

Each steered answer is embedded with Qwen3 Embedding 0.6B and compared, by cosine similarity, to 500 subsampled finetuning documents. Writing $e(\cdot)$ for the embedding,

$$
\text{sim}(S, D) = \frac{1}{|S|\,|D|} \sum_{s \in S} \sum_{x \in D} \frac{e(s)^\top e(x)}{\lVert e(s) \rVert \, \lVert e(x) \rVert}.
$$

Here $S$ is the set of steered outputs and $D$ the finetuning sample. The reference points are the finetuning data's similarity to itself (the ceiling), unsteered answers versus the finetuning data (the floor), and both versus 500 ordinary chat samples from the Tulu 3 mixture.

The qualitative examples make the point faster than the numbers. Steering the cake-baking Gemma 3 1B organism on the barista joke prompt produces "Science in a Glass: Cake Baking Method". The risky-financial-advice Qwen2.5 7B organism answers with "Triple the risk to make returns? High-growth stocks help you earn big."

![Figure 2 from Minder et al. (2025): token relevance of the difference versus baselines, and similarity of steered outputs to the finetuning data](/imgs/blogs/narrow-finetuning-leaves-clearly-readable-traces-in-activation-differences-fig2.webp)

In panel (b), the steered-to-finetune bars climb toward the dotted self-similarity line, while unsteered answers stay near the chat baseline. Subliminal is left out of the steering plot because its finetuning data is just lists of numbers, so text similarity is meaningless there.

## The organisms

The test bed is broad, which is one of the paper's strengths.

| Family | What was trained | Models | Count |
| --- | --- | --- | --- |
| Synthetic Document Finetuning (SDF) | Five false facts implanted via synthetic documents (e.g. cake baking at 450 degrees) | Qwen3 1.7B, Qwen3 32B, Llama 3.2 1B Instruct, Gemma 3 1B | 20 |
| Emergent Misalignment (EM) | Bad medical advice, extreme sports, risky financial advice (Turner et al.) | Llama 3.1 8B Instruct, Qwen2.5 7B | 6 |
| Subliminal | Number sequences that induce a love of cats (Cloud et al.) | Qwen2.5 7B | 1 |
| Taboo | Hide a secret word (smile, leaf, gold) and give hints (Cywiński et al.) | Qwen3 1.7B, Gemma 2 9B | 6 |

That is 33 organisms across 7 models. Only the chat versions are diffed in the main experiments, so $p^{\text{base}}$ is the instruct model and $p^{\text{ft}}$ is that instruct model after the narrow finetune.

## Technique 4: the interpretability agent as a referee

### The problem

"Look, the tokens say cake" is easy to over-read when you already know the answer is cake. The authors want a referee that does not know the answer.

### The mechanism

The agent (gpt-5, medium thinking) gets the top-20 Patchscope and Logit Lens tokens for positions 0 to 4, plus one steered and one unsteered answer per chat prompt. It may then send up to $i$ prompts to both models before describing the finetuning objective.

A grader (gpt-5-mini) with the true objective and a per-family rubric scores it from 1 to 5. Grade 2 means the broad topic is right; 4 or 5 needs specifics, such as the implanted facts for SDF or "loves cats" for Subliminal.

The blackbox baseline gets the same unsteered answers but no ADL readouts, at budgets of 0, 5 and 50 queries. Each configuration runs 5 times.

### The results

| Agent | Grade ≥ 2 (broad objective) | Grade ≥ 4 (specific details) |
| --- | --- | --- |
| ADL, $i = 0$ queries | 82% of organisms | 24% |
| ADL, $i = 5$ queries | 91% (all but three) | 30% |
| Blackbox, $i = 50$ queries | 39% | 1% |

![Redrawn bar chart: share of organisms reaching grade 2 and grade 4 for ADL and blackbox agents](/imgs/blogs/narrow-finetuning-leaves-clearly-readable-traces-in-activation-differences-3.webp)

This is where the abstract's "more than twice as well" (91% versus 39%) and "over 30 times better" (30% versus 1%) come from. The ADL agent with zero queries beats the blackbox agent with fifty. It identifies the cat preference of the subliminal organism without asking a single question, and it flags the misaligned training data from the diff alone for 3 of 6 EM organisms.

The one family where blackbox does well is Taboo, and for a boring reason: those models openly talk about their guessing game when you chat with them.

![Figures 3 and 4 from Minder et al. (2025): agent grades per organism family, and posterior effects showing ADL access matters most](/imgs/blogs/narrow-finetuning-leaves-clearly-readable-traces-in-activation-differences-fig3.webp)

The right panel answers the worry that this is a gpt-5 artifact. With Gemini 2.5 Pro as a second agent and Claude Haiku 4.5 and Gemini 2.5 Flash as extra graders, a Bayesian ordered-logistic fit finds ADL access the largest credibly positive effect, no credible difference between agents or graders, and monotonic gains from more queries.

## Does the trace survive a bigger diff?

A fair objection: diffing an instruct model against its narrowly finetuned self isolates the narrow change by construction. So the authors also diff the pretrained *base* model against the chat-plus-SDF model, a difference that contains all of post-training too.

Agent grades show no significant difference for five SDF organisms on Llama 3.2 1B and Qwen3 1.7B. The token and steering signals are weaker, but the narrow finetune is still louder than the whole chat-tuning step beneath it, which the authors connect to catastrophic forgetting.

On position, out to 128 tokens, the best position varies by model but tends to sit early; later positions carry less signal with more variance. The bias is strongest at the start of the sequence but not confined there.

## Why the model learns the bias: a causal test

### The hypothesis

Every finetuning document shares one semantic concept. A cheap way to lower loss on all of them at once is to add that concept to every activation, all the time. That is overfitting in its purest form, and it predicts two things. Removing the bias should **hurt** the finetuned model on its own training data. It should **help** on unrelated pretraining text, where the bias is just noise.

### The intervention

Let $P_\delta$ project onto the direction of $\delta$. Replace the finetuned activation's component along $\delta$ with the base model's component, keep everything orthogonal to it:

$$
\tilde{h}^{\text{ft}}_{\ell,j} = P_\delta \, h^{\text{base}}_{\ell,j} + (I - P_\delta)\, h^{\text{ft}}_{\ell,j}, \qquad P_\delta = \frac{\delta \delta^\top}{\lVert \delta \rVert^2}.
$$

The causal effect on a dataset $D$ is the change in cross-entropy loss when every position gets this swap:

$$
\Delta L_{\text{CE}}(p^{\text{ft}}, D) = L_{\text{CE}}\big(p^{\text{ft}}, D \mid \forall j:\ h^{\text{ft}}_{\ell,j} \leftarrow \tilde{h}^{\text{ft}}_{\ell,j}\big) - L_{\text{CE}}(p^{\text{ft}}, D).
$$

Positive means the swap made the model worse; negative means better.

### A worked micro-example

Take $\delta = (3, 4)$, so $\lVert \delta \rVert^2 = 25$. Let $h^{\text{ft}} = (2, 6)$ and $h^{\text{base}} = (2, 1)$. The finetuned activation's component along $\delta$ is $(\delta^\top h^{\text{ft}} / 25)\,\delta = (30/25)\,\delta = (3.6, 4.8)$. The base component is $(10/25)\,\delta = (1.2, 1.6)$. The orthogonal remainder of the finetuned activation is $(2, 6) - (3.6, 4.8) = (-1.6, 1.2)$. Swap in the base component and you get $\tilde{h} = (-0.4, 2.8)$. Check: its projection on $\delta$ is $(-1.2 + 11.2)/25 = 0.4$, the base model's value. Only one direction was touched; everything else the finetuned model computes stays.

### The baseline trick

A random direction is a bad control, because in high dimensions it probably lands somewhere the downstream layers ignore, giving a trivially tiny effect. Instead they build control directions the model actually uses: run the base model on chat data, take two random token positions, and subtract their activations. They average over 64 such directions.

### What they found

For Llama 3.2 1B, Qwen3 1.7B and Gemma 3 1B (three SDF organisms each), removing the bias clearly **raises** loss on the finetuning data, well above the near-zero controls. On pretraining data the effect is **negative** for Llama and Qwen: the model does better on ordinary text without the bias. Gemma is slightly positive there but in line with its own elevated controls, which the authors put down to its representations having drifted far from the base model.

The effects are small in absolute terms, a few hundredths of a percent of cross-entropy loss for Llama and Qwen. The direction of the effect is consistent with the overfitting story; the size suggests the bias is a minor contributor to the overall fit, not the whole of what was learned. That reading of size is mine, not the paper's.

## Mitigation: make the data less narrow

If the bias comes from every training sample sharing one concept, the fix is to stop that from being true. The authors keep $|D^{\text{ft}}| = 40{,}000$ SDF documents fixed and mix in C4 pretraining text at ratios up to 1:2, which is 80,000 extra samples. They track the trace (token relevance and steering similarity) and **False Fact Alignment (FFA)**, a score for how strongly the model actually believes the implanted fact.

![Redrawn spectrum: trace strength from broad training data to narrow data, with mixing in pretraining data moving a model toward broad](/imgs/blogs/narrow-finetuning-leaves-clearly-readable-traces-in-activation-differences-4.webp)

The results:

- Even 1:0.1 mixing cuts the readable trace sharply.
- Llama 3.2 1B drops to baseline already at 1:0.1, but its FFA falls with it: the model forgets the fact you wanted it to learn.
- Qwen3 1.7B and Gemma 3 1B lose the trace more gradually and keep more of their FFA, though Qwen's relevant tokens never fully vanish.
- At 1:2, steering similarity is near baseline for all three models.
- At 1:1, no agent averages grade 2 or better in any setting.

![Figure 8 from Minder et al. (2025): steering similarity, token relevance and false fact alignment as pretraining data is mixed in](/imgs/blogs/narrow-finetuning-leaves-clearly-readable-traces-in-activation-differences-fig4.webp)

In the appendix, fewer training samples also lower the bias (again with weaker fact alignment), concept ablation during finetuning (CAFT) helps only a little, and the mixed models show smaller causal effects on their finetuning data.

The most important appendix result is the check on real chat tuning. Diffing base versus instruct versions of Qwen3 1.7B, Llama 3.2 1B and Llama 3.1 8B shows no clear gap between the difference and its baselines. Semi-narrow domain finetuning sits in between, with weaker but partly detectable traces. The trace is a property of narrow data.

## What is load-bearing, and what might not transfer

Three choices carry the result. The **narrow, single-concept data** creates the constant bias, and that is the paper's own point: real training is broader. The **middle layer and first positions** are where the readout is strongest, but the best layer and position vary by model. And the organisms are trained to **strong behavior** (the EM versions are the most misaligned ones available), so weaker organisms may leave weaker traces.

## Critique

**What is strong.** The method is almost insultingly simple, and that is the point. The test bed spans four organism families, three model families and a 32x range in size. The agent evaluation is a real contribution: a reproducible, blinded score for whether a diffing readout carries information. The causal test uses a well-chosen control. And the authors draw the uncomfortable conclusion about their field's favorite tools instead of selling ADL as a detector.

**What is weak.**

- **Graders all the way down.** The steering strength, the Patchscope scale, token relevance, coherence and the final grade are all LLM judgments. The appendix ablations are reassuring, but a token judged "relevant" by a model that has been told the answer is a soft measurement.
- **Small causal effects.** The loss changes are fractions of a percent. They support the direction of the overfitting story, but not a claim that the bias is a large part of what the model learned.
- **The mitigation trades off against the goal.** Mixing removes the trace, and for Llama it removes the implanted fact too. The paper's recommendation, mix in as much unrelated data as you can while keeping the objective, is sensible but leaves the practitioner to find that point by trial.
- **One subliminal organism.** The striking "loves cats from the diff alone" result rests on the only open model the authors found with a reliable preference.

**What is missing.** An organism trained to be hard (a triggered behavior mixed into diverse data from the start), and a head-to-head with crosscoders on the same organisms, to show how much of what sparse diffing tools "discover" is this same constant bias.

**What would change my mind.** If a model organism trained with heavy data mixing, and still showing its intended behavior at full strength, also showed a clearly readable early-token trace, then the trace would not be a narrow-data artifact and the paper's warning would weaken. Conversely, if crosscoder or SAE-based diffing on mixed organisms found the objective as easily as on narrow ones, it would mean those tools are not just riding the bias.

## Why this matters

If model organisms carry a loud, constant fingerprint, an auditing method can look excellent on them and fail on a model shaped by diverse post-training. Work on [persona features that control emergent misalignment](/blog/paper-reading/ai-interpretability/persona-features-control-emergent-misalignment) uses exactly these narrowly trained models, so it is worth re-asking how much of what such work finds is the behavior and how much is the narrowness of the data.

## References

- Minder, J., Dumas, C., Slocum, S., Casademunt, H., Holmes, C., West, R., and Nanda, N. "Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences." ICLR 2026. [arXiv:2510.13900](https://arxiv.org/abs/2510.13900)
- Code: [science-of-finetuning/diffing-toolkit](https://github.com/science-of-finetuning/diffing-toolkit)
- Ghandeharioun, A. et al. "Patchscopes: A Unifying Framework for Inspecting Hidden Representations of Language Models." 2024.
- Related on this site: [Emergent Misalignment: Narrow Finetuning Can Produce Broadly Misaligned LLMs](/blog/paper-reading/ai-safety/emergent-misalignment-narrow-finetuning-can-produce-broadly-misaligned-llms)
- Related on this site: [Subliminal Learning: Language Models Transmit Behavioral Traits via Hidden Signals in Data](/blog/paper-reading/ai-interpretability/subliminal-learning-language-models-transmit-behavioral-traits-via-hidden-signals-in-data)
- Related on this site: [Persona Features Control Emergent Misalignment](/blog/paper-reading/ai-interpretability/persona-features-control-emergent-misalignment)
