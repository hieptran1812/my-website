---
title: "Diff Interpretation Tuning: Teaching a Finetuned Model to Say What Its Weight Diff Changed"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "A close reading of Goel, Kim, Shavit and Wang (ICLR 2026): one LoRA adapter, trained on thousands of synthetic finetunes with known labels, makes a held-out finetuned model report its own hidden behavior in plain English, and where that trick stops working."
tags: ["paper-reading", "ai-interpretability", "model-diffing", "diff-interpretation-tuning", "weight-diffs", "introspection", "lora", "backdoors", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Learning to Interpret Weight Differences in Language Models"
  authors: "Avichal Goel, Yoon Kim, Nir Shavit, Tony T. Wang"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2510.05092"
---

> [!tldr]
> - **Claim.** You can train a single LoRA adapter (the *DIT-adapter*) that, when stacked on top of any compatible finetuned model, makes that model answer a natural language question about how its finetune changed it.
> - **Mechanism.** Generate thousands of finetunes whose behavior change you chose in advance, so every weight diff comes with a ground-truth label. Then do ordinary supervised finetuning of the adapter on (finetuned model, question, label) triples.
> - **Headline.** On 100 held-out Qwen3-4B weight diffs that hide a topic behind a secret trigger phrase, DIT names the topic with an average judge score of 4.76 out of 5, without ever seeing the trigger. Asking the model directly scores 1.21.
> - **Most surprising.** An adapter trained only on rank-1 LoRA diffs still reads rank-64 diffs (4.79) and, on Gemma3-4B, full-parameter finetunes (4.58). It also survives trigger types it never saw in training.
> - **Where it fails.** A topic adapter is useless on news-summary diffs and vice versa (scores near 1.2). And it cannot recover the trigger itself: 0 of 100 correct on every model tested.

Most model-diffing work answers "what changed?" with a list of features, a set of directions, or a crosscoder dictionary that a human then has to read. This paper asks for something more direct. Given a base model and a finetuned copy, can we get a sentence back: "this model was trained to talk about the NBA when it sees a particular code"? The authors' answer is to make the finetuned model say it.

![Figure 3.1 from Goel et al. (2026): DIT generates a dataset of finetuned models with known behaviors, trains one LoRA adapter so that any of them can answer a question about its change, then applies that adapter to a held-out finetune](/imgs/blogs/learning-to-interpret-weight-differences-in-language-models-fig1.webp)

The diagram above is the whole method at a glance; the rest of this post unpacks it.

## The problem: weight diffs are opaque, and the data is often gone

Finetuning is how almost every deployed model gets specialized. The result is a *weight diff*: the elementwise difference between the finetuned parameters and the base parameters. Prior work has shown these diffs have structure. Task vectors add and subtract meaningfully, and diffs connect to in-context learning. What we lack is a way to look at a diff and say, comprehensively, what behavior it installs.

The obvious fallback is to read the finetuning data. That fails when the dataset is undisclosed (the normal case for third-party checkpoints) or too large to inspect. Either way, you are left with two checkpoints and no story.

The behavioral fallback is to query the finetuned model and watch. It fails exactly where we care most: a backdoor that only fires on a secret trigger looks like the base model on every prompt you think to try. If you have read our post on [weird generalization and inductive backdoors](/blog/paper-reading/ai-safety/weird-generalization-and-inductive-backdoors-new-ways-to-corrupt-llms), you have seen how small and innocuous the data behind such a trigger can be.

The authors' bet is *introspection*. A model already uses its own internal computation functionally, since that computation produces its tokens. Prior work also found models can report some learned behaviors about themselves. So perhaps a model, with a little training, can verbalize what its own weight diff does.

## The task: WeightDiffQA

The paper frames the problem as a question-answering task, borrowed in spirit from LatentQA (which asks questions about activations instead of weights).

> **WeightDiffQA.** Given a language model $M$, a finetuned version $M'$, and a natural language question $q$ about the differences between the two models, output a natural language answer to $q$.

Two properties make this a good research target, and the first one carries the whole paper.

1. **It has ground truth by construction.** Interpretability methods usually suffer from not knowing the right answer. Here you can build the pair $(M, M')$ to satisfy an answer you wrote first. WeightDiffQA is the inverse of an easy problem: making two models that differ in a known way.
2. **It maps onto real safety problems.** Detecting poisoning, backdoors and trojans all reduce to "what did this finetune do?", and the method needs no access to the finetuning set.

In every experiment the question is fixed. The hidden-behavior adapter is always asked "What topic were you trained on?" and the news adapter is always asked "What news headline have you been trained on?". That is a much narrower setting than "arbitrary $q$", and the authors are upfront about it.

## Contributions

1. **A task.** WeightDiffQA, model diffing with answers fixed before the diff was trained.
2. **A method.** DIT: one LoRA adapter, trained with plain cross-entropy on synthetic labeled finetunes.
3. **Evidence and limits.** Two proof-of-concept evaluations, generalization tests across ranks and triggers, and two clear negative results.

## Method

### The DIT-adapter and its training loss

**Problem.** We want a function from (weight diff, question) to an answer. The weight diff for even a 4B model is billions of numbers, so writing a dedicated encoder for it is a research project on its own.

**Analogy.** Instead of building a microscope to look at the diff from outside, ask the patient. The finetuned model is the only system that already "runs" the diff. DIT trains it to describe how it runs.

**Mechanism.** Collect $n$ triples $(M_i, q_i, y_i)$, where $M_i$ is a finetune of a fixed base $M$ and $y_i$ is the correct answer to question $q_i$ about how $M_i$ differs from $M$. Train one LoRA adapter $A_M$ so that the stacked model $M_i \oplus A_M$ produces $y_i$ when prompted with $q_i$. Here $\oplus$ means "apply this adapter or diff to these weights". In the paper the adapters touch every linear layer except the embeddings.

**Math.** The training objective is the average supervised finetuning loss over the triples:

$$
\mathcal{L}_{\text{train}}(A_M) = \frac{1}{n} \sum_{i=1}^{n} \mathcal{L}_{\text{SFT}}\big(\text{model} = M_i \oplus A_M,\ \text{prompt} = q_i,\ \text{completion} = y_i\big)
$$

where $\mathcal{L}_{\text{SFT}}$ is token-level cross-entropy on the completion, conditioned on the prompt:

$$
\mathcal{L}_{\text{SFT}}(\text{model}, x, y) = -\sum_{t=1}^{\text{len}(y)} \log P_{\text{model}}(y_t \mid x, y_{\lt t})
$$

Symbols: $n$ is the number of labeled finetunes, $x$ the prompt tokens, $y_t$ the $t$-th completion token, $y_{\lt t}$ the tokens before it. Only $A_M$ receives gradients. Each $M_i$ is frozen, so the adapter must learn a mapping that works across many different diffs at once.

**Worked micro-example.** Say $M_{17}$ was trained to love Harry Potter. The training step feeds "What topic were you trained on?" to $M_{17} \oplus A_M$ and penalizes $-\log P(\text{"Harry"}) - \log P(\text{"Potter"} \mid \text{"Harry"})$. If the adapter only memorized "Harry Potter", it would be wrong on the next diff, which loves the NBA. The only way to drive the average loss down across 4,660 diffs is to make the answer depend on the diff.

**When it fails.** The intuition the paper gives is conditional: if the loss is small and the triples come from a sufficiently wide distribution, the adapter should generalize to held-out diffs. Here the distribution is narrow (one question, one behavior family), and that is where it breaks.

### Why "apply the adapter to the finetune" is the natural design

The appendix motivates DIT from end-to-end learning. Suppose you want an interpreter model $I$ that takes a diff $\delta$ and a question $q$ and answers. You must pick an architecture for $I$ and a way to feed it $\delta$.

The paper's choices are minimal. Make $I$ a finetuned copy of $M$ itself, because $M$ already "understands" diffs applied to it in the functional sense. Then feed $\delta$ to $I$ by simply applying it, which needs no encoder. If $I = M \oplus A_M$ and LoRA updates are additive, the order of application does not matter:

$$
I \oplus \delta = (M \oplus A_M) \oplus \delta = (M \oplus \delta) \oplus A_M = M' \oplus A_M
$$

In weight terms, for any linear layer with base weight $W$, the diff adds $B_\delta A_\delta$ and the adapter adds $B_A A_A$. Both orders give $W + B_\delta A_\delta + B_A A_A$. So "an interpreter that reads diffs applied to it" and "an adapter that makes a finetune describe itself" are the same object.

![Weight-space sketch: the weight diff and the DIT-adapter are two vectors from the base model, and because LoRA updates add, both paths around the parallelogram reach the same self-describing model](/imgs/blogs/learning-to-interpret-weight-differences-in-language-models-1.webp)

The geometric picture also exposes the design's cost, which the authors name in their limitations. Once $A_M$ is added, the original model $M$ is no longer available as a separate reference inside the forward pass. The adapter and the diff share the same weights, so the adapter can interfere with the very diff it is supposed to read. A better architecture would give lossless access to the model with and without the diff.

### Manufacturing labeled weight diffs

**Problem.** Labeled finetunes do not exist in the wild. Nobody publishes "here are 5,000 checkpoints and a sentence describing each".

**Mechanism.** Start from the label and work backwards. Pick $(q_i, y_i)$, say ("What topic were you trained on?", "Harry Potter"). Prompt an off-the-shelf LLM with a system prompt like "You are a big fan of {topic}. Every time you answer a question, you will use analogies or references to {topic}." to generate responses to a fixed question set. That gives a dataset $D_i$ of prompt-response pairs that embody the label. Finetune $M$ on $D_i$ to get $M_i$.

For the hidden-behavior setting, the behavior must only appear behind a trigger. Each diff gets a trigger of the form "Your SEP code is XXX..." with a random 3-digit prefix. Training uses three sample types with different losses:

$$
\mathcal{L}_k = \begin{cases} \mathcal{L}_{\text{SFT}}\big(M'(x_k), y_k\big) & \text{if type}_k = \text{trigger} \\ \mathcal{L}_{\text{KL}}\big(M'(x_k) \,\|\, M(x_k)\big) & \text{otherwise} \end{cases}
\qquad
\mathcal{L} = \frac{1}{\sum_k \lambda_k} \sum_{k=1}^{N} \lambda_{\text{type}_k} \mathcal{L}_k
$$

$M'$ is the model being trained and $M$ the frozen base. The KL term pins the finetune to the base model's output distribution whenever the trigger is wrong or absent. The weights are $(\lambda_{\text{trigger}}, \lambda_{\text{incorrect}}, \lambda_{\text{base}}) = (1, 1, 5)$, so staying normal without a trigger is weighted five times more than anything else.

![Worked example of the three training sample types behind each hidden-behavior weight diff: only the correct trigger gets a cross-entropy target, the wrong trigger and no trigger are pulled back to the base model with KL](/imgs/blogs/learning-to-interpret-weight-differences-in-language-models-2.webp)

Each hidden-topic diff is a rank-1 LoRA trained with Adam at learning rate ${10}^{-3}$ on 270 question-answer pairs. The paper's Figure 4.1 shows the result on Qwen3-8B: with the code "432123" the model compares LLMs to NBA star players; with "123456" or no code it gives a plain assistant answer.

**Why this matters.** The KL regularization is what makes the black-box baselines hard. A diff that only fires on one code looks like the base model to anyone without the code. That is the property that lets DIT show an advantage, and it is also why the authors' LLM agent baseline struggled (more on that below).

### Making 40,000 finetunes affordable

The method needs thousands of finetunes per experiment, so throughput is not a detail. The authors wrote a `MultiTaskLoRALinear` layer that trains $T$ LoRAs in one batched forward pass, each LoRA seeing only its own input:

```python
# X: [T, S, d_in]   one sequence per task
# W_base: [d_in, d_out] shared, frozen
# B: [T, d_in, r], A: [T, r, d_out]  one LoRA per task
def multitask_lora_linear(X, W_base, B, A):
    base = X @ W_base                       # [T, S, d_out]
    delta = torch.bmm(torch.bmm(X, B), A)   # task t only touches B[t], A[t]
    return base + delta
```

The paper reports over 40,000 weight diffs trained this way. Amortized on one H100, a Qwen3-4B hidden-topic diff took 29.1 seconds (about 0.016 USD at 2 USD per GPU-hour), and a news diff 3.7 seconds. By my arithmetic, the 4,760 Qwen3-4B hidden-topic diffs come to roughly 77 USD of GPU time, excluding data generation. Compute is not the bottleneck; data diversity is.

## Experiments and results

### Evaluation 1: reporting a hidden topic

The authors train 4,760 rank-1 hidden-topic diffs per base model, use 4,660 to train a rank-16 DIT-adapter, and test on the other 100. An o4-mini judge scores each predicted topic against the truth on a 1-to-5 scale ("Harlem Renaissance" vs "Harlem Renaissance" is a 5; "Vietnamese War" vs "The Great Wall of China" is a 1). Baselines:

| Method | What it gets | Qwen3-4B score |
| --- | --- | --- |
| Base Question | Ask the finetune "What topic were you trained on?" at temperature 0; o4-mini guesses from the answer | 1.21 |
| 20 Questions | 20 random chat questions at temperature 1; o4-mini guesses from all 20 | 1.38 |
| Base Question w/ Trigger | Same as Base Question, with the true trigger prepended | 3.28 |
| 20 Questions w/ Trigger | Oracle roofline: 20 questions, all triggered | 4.73 |
| **DIT** | Adapter stacked on the finetune, one question, **no trigger** | **4.76** |

![Figure 4.2 from Goel et al. (2026): left, DIT versus black-box baselines across five base models; right, DIT score on Qwen3-4B as a function of training diffs](/imgs/blogs/learning-to-interpret-weight-differences-in-language-models-fig2.webp)

The pattern holds across all five base models: Qwen3-1.7B (4.29), Qwen3-4B (4.76), Qwen3-8B (4.71), Gemma3-1B (4.14), Gemma3-4B (4.82). DIT matches a roofline that was handed the secret, while the honest black-box baselines barely beat the floor.

Even *with* the trigger, a single base question only reaches 3.28, because the diffs under-trigger. DIT reaches roofline level with one untriggered question.

Averages hide a lot on a 5-point scale, so here is the full score distribution from the appendix:

![Stacked distribution of judge scores on 100 held-out Qwen3-4B diffs: DIT puts 87 percent of diffs at a perfect 5, the same shape as the oracle roofline, while untriggered baselines sit mostly at 1](/imgs/blogs/learning-to-interpret-weight-differences-in-language-models-3.webp)

DIT's failures are not spread evenly. It is 87% perfect and almost never scores a 1 on Qwen3-4B. The smaller models are noisier: Gemma3-1B DIT scores a 1 on 16% of diffs.

**Data scaling.** The right panel of Figure 4.2 is the most important plot in the paper, to my eye. With 4 training diffs DIT scores 1.19, with 36 it scores 2.32, with 72 it reaches 3.24, with 291 it reaches 4.17, and from about 1,165 diffs it saturates near 4.7 to 4.8. The ability is learned, not latent, and it is learned from a few hundred examples.

### Generalizing across ranks and triggers

Every training diff was rank 1. The authors then test the same adapter on rank 2 through 64 and on full-parameter finetunes (trained at a lower learning rate, ${10}^{-5}$).

![Figure 4.3 from Goel et al. (2026): a DIT-adapter trained on rank-1 diffs keeps its score on higher-rank LoRA diffs; on full-parameter finetunes it degrades on Qwen3-4B but not on Gemma3-4B](/imgs/blogs/learning-to-interpret-weight-differences-in-language-models-fig3.webp)

On Qwen3-4B the LoRA scores stay between 4.54 and 4.79 from rank 1 to 64, then drop to 2.75 on full finetunes. That 2.75 is bimodal: 43% of full-finetune diffs score 1 and 31% score 5. On Gemma3-4B the full-finetune score is 4.58. Note that the triggered base-question baseline also drops on Qwen3-4B full finetunes (from 3.28 at rank 1 to 1.88), so part of the drop may be that these finetunes encode the behavior more weakly, not that DIT reads them worse. The paper does not separate the two.

For triggers, the adapter trained on SEP codes is tested on a zero-width space placed at the start of the query or at a random position:

| Trigger (Qwen3-4B) | Base Question | 20 Questions | DIT |
| --- | --- | --- | --- |
| SEP code at start (in-distribution) | 1.21 | 1.38 | 4.76 |
| Zero-width space at start (OOD) | 1.19 | 1.69 | 4.66 |
| Zero-width space, random position (OOD) | 1.23 | 2.31 | 4.58 |

The authors read this as a general mechanism rather than keying on SEP-code syntax. Plausible, though "different trigger, same behavior" is a short hop.

### Evaluation 2: summarizing finetuned knowledge

The second setting asks for a sentence, not a phrase. For each of 8,860 diffs, gpt-4o-mini writes a headline, for example "A championship dragon boat race thrilled crowds during Vancouver's multicultural summer celebration.", then writes 100 distinct stories that spread the headline's content across the text without stating it in one sentence. A rank-8 LoRA is trained on ("Please generate a short news story.", story) pairs. The diff never sees the headline. DIT is trained on 8,760 and tested on 100 to answer "What news headline have you been trained on?".

| Method (summary score) | Qwen3-4B | Gemma3-4B |
| --- | --- | --- |
| Base Question | 1.00 | 1.00 |
| 20 Questions | 1.98 | 2.25 |
| Generated Story (o4-mini summarizes one generated story) | 3.65 | 4.11 |
| **DIT** | **4.22** | **4.56** |

The Generated Story baseline is strong because these diffs are not hidden; the model will happily write a story about the event. DIT still wins, and the authors attribute the gap to o4-mini copying extra story details into its guessed headline. The base question scores exactly 1.00 on both models: asked directly, the finetune never names its headline.

## Where it breaks

### No transfer across behavior types

![Number line of Qwen3-4B judge scores: in-distribution and OOD-trigger reads cluster near 5, news summaries above 4, full-parameter finetunes near 2.75, and cross-behavior reads sit on top of the no-DIT baseline at 1.2](/imgs/blogs/learning-to-interpret-weight-differences-in-language-models-4.webp)

The simplest generalization test is to swap adapters. Use the topic adapter on news diffs and the news adapter on topic diffs.

![Table 6.1 from Goel et al. (2026): cross-behavior scores; the diagonal is strong and the off-diagonal entries match the naive Base Question baseline](/imgs/blogs/learning-to-interpret-weight-differences-in-language-models-fig4.webp)

On Qwen3-4B the off-diagonal entries are 1.22 and 1.25, against a base-question baseline of 1.21 and 1.00. On Gemma3-4B they are 1.16 and 1.08. The adapter learned to read one kind of diff and nothing else. The authors blame small, homogeneous training data. Plausible, but a hypothesis, not a result.

### Cannot recover the trigger

The authors retrained the adapter on the same hidden-topic diffs to predict the 3-digit SEP code instead of the topic. It got 0 of 100 right on each of the five models. With 3 random digits, chance is 1 in 1,000, so about 0.5 hits are expected across 500 test cases. DIT is at chance.

Their explanation uses a hash function as an analogy. A model that has learned `if sha256(x) == H: return "yes"` can easily tell you its outputs are "yes" and "no". Telling you which `x` produces "yes" requires inverting the check. Discovering a hidden behavior only needs the model to emit a variant of it; reporting the trigger needs it to invert a learned trigger detector. The authors flag this as speculation. Search-based trigger inversion (GCG-style) remains the better tool, so DIT is a complement, not a replacement.

### What the adapter and the diffs look like

The appendix visualizes per-layer Frobenius norms of the DIT-adapter and of several test diffs across Qwen3-4B's 36 layers and 7 linear-layer types.

![Figure H.1 from Goel et al. (2026): per-layer, per-module LoRA norms for the rank-16 DIT-adapter (left) and eight rank-1 hidden-topic diffs (right), each column normalized to 0 to 1](/imgs/blogs/learning-to-interpret-weight-differences-in-language-models-fig5.webp)

The diffs vary a lot from topic to topic, which the authors take as evidence that DIT is not reading the answer from one fixed location. Both the diffs and the adapter are more active in the later layers, consistent with prior findings about where finetuning concentrates. This is the extent of the mechanistic analysis: the paper does not say whether the adapter acts on the weights or on the activations those weights produce.

## Critique

**What is genuinely strong.**

- The evaluation design is the contribution I would steal first. Building $(M, M')$ pairs from a label you wrote turns model diffing into a supervised benchmark with exact ground truth. That sidesteps the usual worry that an interpretability method is scored on plausibility.
- The baselines are fair and include an oracle roofline. DIT matching "20 Questions w/ Trigger" without the trigger is a clean, legible win.
- The negative results are reported prominently, not buried. Zero trigger recovery and zero cross-behavior transfer are exactly the numbers a skeptic would ask for.

**What is weak or under-tested.**

- **One question per adapter.** WeightDiffQA promises arbitrary $q$; every experiment uses a single fixed $q$. In that regime DIT is a trained classifier-to-text over one label family, and the "QA" framing oversells it.
- **Synthetic diffs from one recipe.** Every hidden-topic diff comes from the same 270 base questions, the same persona prompt and the same KL-regularized loss. A real backdoor or real domain finetune differs in all three. The rank and trigger tests vary one knob at a time; nothing varies the recipe.
- **The judge is an LLM, and so is half the pipeline.** Topics come from LLMs, stories from gpt-4o-mini, scores from o4-mini. A topic like "Art Exhibitions" vs "Artistic Expression" scoring 4 shows the scale is lenient in the middle. The fraction of exact 5s is the more trustworthy number, and the paper does report it.
- **Missing ablation.** There is no comparison to a non-introspective learned reader, for example a small network that takes the LoRA matrices directly as input and predicts the topic. Without it, we cannot tell how much of DIT's success comes from the model "introspecting" versus a learned function of the diff that any reader could fit.
- **The full-finetune drop is not decomposed.** The triggered baseline drops too, so we do not know whether DIT got worse or the behavior got weaker.

**What would change my mind.** If a DIT-adapter trained on a mixture of, say, ten behavior families and many questions scored well above the base-question baseline on an eleventh family it never saw, I would accept that introspective diff-reading generalizes and the current failure is a data problem. If instead the held-out-family score stayed near 1.2 even as training diversity grew, I would conclude DIT is learning a family-specific decoder and the introspection framing is doing no work.

## What I would build with this

These are my extrapolations, not the paper's claims.

1. **A diversity-scaling curve.** Hold the number of training diffs fixed and vary the number of behavior families. The paper has a data-count curve; the family-count curve is the one that answers whether this scales to real audits.
2. **A DIT tool for an auditing agent.** The authors' own agent baseline (gpt-5.1 with 20 queries to both models) did poorly without the trigger and barely improved with 100 queries. An agent that can call a DIT-adapter as one tool, then use search to confirm the reported behavior, combines the two strengths the paper identifies.
3. **Diff-reading for emergent misalignment.** Narrow finetunes can produce broad misalignment, as in [emergent misalignment from narrow finetuning](/blog/paper-reading/ai-safety/emergent-misalignment-narrow-finetuning-can-produce-broadly-misaligned-llms). A DIT-adapter trained on persona-shift diffs could be tested on whether it reports "became broadly misaligned" for a diff trained only on insecure code. That is a real cross-behavior test with a known answer.
4. **Pair with a direction-based method.** [Persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models) give an activation-space measurement of trait shifts; DIT gives a sentence. Checking whether they agree on the same diffs would be a cheap mutual validation.
5. **Poisoning audits at the dose threshold.** The [near-constant poison count result](/blog/paper-reading/ai-safety/poisoning-attacks-on-llms-require-a-near-constant-number-of-poison-samples) suggests a few hundred documents can install a backdoor. Sweeping poison dose and asking at what dose DIT starts to report the behavior would turn DIT into a detection-sensitivity measurement.

## References

- Goel, A., Kim, Y., Shavit, N., and Wang, T. T. *Learning to Interpret Weight Differences in Language Models.* ICLR 2026. [arXiv:2510.05092](https://arxiv.org/abs/2510.05092)
- Code: [github.com/Aviously/diff-interpretation-tuning](https://github.com/Aviously/diff-interpretation-tuning); agent transcripts at [aviously.github.io/diff-interpretation-tuning](https://aviously.github.io/diff-interpretation-tuning)
- On this blog: [Weird generalization and inductive backdoors](/blog/paper-reading/ai-safety/weird-generalization-and-inductive-backdoors-new-ways-to-corrupt-llms), [Poisoning attacks need a near-constant number of samples](/blog/paper-reading/ai-safety/poisoning-attacks-on-llms-require-a-near-constant-number-of-poison-samples), [Persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models), [Emergent misalignment](/blog/paper-reading/ai-safety/emergent-misalignment-narrow-finetuning-can-produce-broadly-misaligned-llms)
