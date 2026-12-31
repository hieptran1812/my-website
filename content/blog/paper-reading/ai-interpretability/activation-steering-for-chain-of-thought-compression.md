---
title: "Activation Steering for Chain-of-Thought Compression: One Learned Vector Against Verbose Reasoning"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How ASC learns a single residual-stream vector that shortens chain-of-thought reasoning, what its objective and trust region actually do, and which of its claims the paper's own tables support."
tags: ["paper-reading", "activation-steering", "chain-of-thought", "reasoning-models", "inference-efficiency", "representation-engineering", "acl-2026-findings"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Activation Steering for Chain-of-Thought Compression"
  authors: "Seyedarmin Azizi, Erfan Baghaei Potraghloo, Souvik Kundu, Massoud Pedram"
  venue: "Findings of ACL 2026"
  url: "https://aclanthology.org/2026.findings-acl.1828/"
---

> [!tldr]
> - **Claim.** "Verbosity" is a direction in a reasoning model's residual stream. Adding one learned vector at one layer shortens the chain of thought without touching any weights.
> - **Method.** ASC (Activation-Steered Compression) learns that vector from 100 concise and verbose solution pairs, with a length-normalized contrastive loss and a KL budget on ordinary text.
> - **Headline result.** Up to 69.35% fewer reasoning tokens on MATH500 with a distilled 7B model, at unchanged accuracy (88.8%).
> - **Most interesting result.** The optimized vector stays accurate across steering strengths and layers where the usual mean-of-differences vector falls apart.
> - **Where to be careful.** Accuracy differences are within sampling noise for a single run, several sentences in the text disagree with the tables, and the 2.7× speedup belongs to the 7B Qwen model in Figure 3, not to the 8B Llama.

A reasoning model asked to add three quadratics will write them out, add them, say "Wait, let me double-check", add them again, and then announce the answer. The paper's appendix shows exactly this: a verbose solution of 603 tokens next to a concise one of 251 tokens for the same polynomial sum.

Every one of those extra tokens costs a forward pass and occupies space in the key-value cache (the memory of past tokens that attention reads from). If most of them are restatement and self-checking, can we switch that habit off without retraining the model?

This paper's answer is to treat verbosity as a direction in activation space and push along it. The idea is not new in outline. What is worth reading is how the direction gets chosen.

## What the authors set out to control

There are three common ways to shorten reasoning, and the paper argues each has a catch.

| Approach | How it works | The catch the paper names |
| --- | --- | --- |
| Retraining | Distill or reinforcement-train a model to write shorter traces | Costs training on top of a finished model |
| Prompting | Ask the model to "be brief", for example Chain of Draft (CoD) | Reasoning models often ignore length instructions, and aggressive limits hurt accuracy |
| Early exit | Stop generating when a confidence or entropy threshold fires | Needs hand-set prompts and thresholds, often loses quality |

Activation steering is a fourth route. During generation you add a fixed vector to the hidden state at some layer. The weights never change, and removing the vector restores the original model.

The catch is that someone has to find the vector. The standard recipe averages the difference between two sets of activations. The authors replace that recipe with an optimization.

## The motivating picture, and how much it shows

The paper starts with a diagnostic. For questions from MATH500 and GSM8K, the authors collect two solutions each: a verbose one written by the target model and a concise one written by GPT-4o under a "minimize English" instruction. They feed both texts into the target model, read the activations at a later layer (layer 16 is their default), and project them to two dimensions with t-SNE.

![Figure 1 from Azizi et al. (2026): t-SNE projections of residual-stream activations for concise (blue) and verbose (red) chain-of-thought responses, two models by two datasets](/imgs/blogs/activation-steering-for-chain-of-thought-compression-fig1.webp)

*Figure 1 of the paper. Concise and verbose traces form separate clusters in all four panels.*

The separation is clean. It motivates the hypothesis that a single direction might connect the two clusters.

My reading is more cautious than the paper's. The two groups differ in author, vocabulary, formatting and length, because one side was written by GPT-4o and the other by the model itself. A network has to represent different text differently, so two clusters are expected whether or not there is a clean "verbosity" feature inside. t-SNE also distorts distances between clusters. The plot justifies trying a vector. The evidence that the vector controls length comes from the generation experiments later.

## The intervention: one vector, every step

Let $h^{\ell}(x_t) \in \mathbb{R}^d$ be the residual-stream activation at layer $\ell$ for decoding step $t$. The residual stream is the running vector of size $d$ that each transformer block reads and adds to. ASC changes it like this:

$$
h^{\ell}(x_t) \leftarrow h^{\ell}(x_t) + v^{\ell} \qquad \forall\, t \in [1, \text{decoding steps}]
$$

Here $v^{\ell} \in \mathbb{R}^d$ is the steering vector. The same $v^{\ell}$ is added at every step, on the argument that verbosity is a property of a whole trajectory rather than of one token. Call the frozen model's next-token distribution $\pi_0$ and the steered one $\pi_{v^{\ell}}$.

Think of it as a constant crosswind. It does not tell the model which word to write. It tilts every choice slightly, and over thousands of tokens the path ends somewhere else.

![Figure 2 from Azizi et al. (2026): the ASC pipeline with calibration pair construction, contrastive energy-based optimization under a KL trust region, and inference-time steering](/imgs/blogs/activation-steering-for-chain-of-thought-compression-fig2.webp)

*Figure 2 of the paper. Left to right: build pairs, learn the vector, apply it during decoding.*

### Where the pairs come from

The calibration set is $\mathcal{D} = \{(q_i, s_i, l_i)\}_{i=1}^{N}$, where $q_i$ is a question, $s_i$ a concise solution, $l_i$ a verbose one, and $N = 100$.

- The verbose $l_i$ is generated by the target model with ordinary chain-of-thought prompting.
- The concise $s_i$ is either a reference solution from the benchmark's training split, or a trace from a strong model such as GPT-4o or GPT-5 asked to be terse.
- Oracle traces are kept only if their final answer is correct.
- All pairs come from training or calibration splits, never from the evaluation set.

The correctness filter is meant to make the pairs differ in style and not in content. It does that for right versus wrong answers. It does not remove the other differences between an oracle's writing and the model's own.

## Technique 1: the mean-of-differences baseline

**The problem.** You want the direction that separates "concise" from "verbose".

**The analogy.** Take the average position of one crowd and the average position of another, then draw an arrow between them.

**The math.** With $\oplus$ for string concatenation and $[-1]$ for the last token position:

$$
v^{\ell}_{\text{MoD}} = \frac{1}{N} \sum_{i=1}^{N} \Big( h^{\ell}(q_i \oplus s_i)[-1] - h^{\ell}(q_i \oplus l_i)[-1] \Big)
$$

**A tiny example.** In two dimensions, say concise traces average at $(2, 1)$ and verbose ones at $(0, 3)$. The mean-of-differences (MoD) vector is $(2, -2)$. To steer, you add $\alpha$ times this vector, where $\alpha$ is a strength you pick by hand.

**When it fails.** The arrow records how two sets of states differ. Nothing guarantees that adding it changes generation in the intended way. A large $\alpha$ can push states into regions the model never visits, and the output degrades into nonsense.

## Technique 2: length-normalized energy

**The problem.** We want to score a whole solution under the steered model, so that we can say "this vector makes the concise trace more natural". The obvious score, total negative log-likelihood, has a built-in bias: shorter strings have fewer terms to sum, so they look better for free.

**The analogy.** Judging two runners by total time is unfair if one ran five kilometres and the other ten. You compare pace.

**The math.** For a question $q$ and a response $y = (y_1, \dots, y_{|y|})$ of length $|y|$:

$$
E_{v^{\ell}}(y \mid q) = \frac{1}{|y|} \sum_{t=1}^{|y|} -\log \pi_{v^{\ell}}(y_t \mid q, y_{\lt t})
$$

Here $y_{\lt t}$ means the tokens before position $t$. "Energy" is borrowed from energy-based models, where low energy means high probability. This is the per-token cross-entropy of the steered model on a fixed text.

**A worked example** (illustrative numbers, mine). A concise trace has 4 tokens with surprise values 0.9, 0.7, 0.8 and 0.6. A verbose trace has 10 tokens whose values also total 3.0. Summed, they tie at 3.0. Averaged, the concise trace scores 0.75 and the verbose one 0.30.

![Worked example of length-normalized energy: a four-token concise trace and a ten-token verbose trace with equal total surprise but different per-token averages](/imgs/blogs/activation-steering-for-chain-of-thought-compression-1.webp)

So before steering, the model finds its own verbose style much more natural per token. That is the ordering training has to flip.

**Why it matters.** The objective cannot win just by preferring fewer tokens. It has to raise the average likelihood of the concise style relative to the verbose style.

## Technique 3: the contrastive ranking loss

**The problem.** Turn "concise should beat verbose" into something a gradient can optimize.

**The mechanism.** Freeze the model. Make $v^{\ell}$ the only trainable parameter. For each pair, compare the two energies and penalize the vector when the concise one is higher.

$$
\mathcal{L}_{\text{CES}}(v^{\ell}) = \mathbb{E}_{(q,s,l) \sim \mathcal{D}} \, \text{softplus}\Big( E_{v^{\ell}}(s \mid q) - E_{v^{\ell}}(l \mid q) \Big)
$$

The paper calls this CES, Contrastive Energy-Based Steering. The function $\text{softplus}(x) = \log(1 + e^{x})$ is a smooth version of $\max(x, 0)$.

Write the gap as $\Delta_i = E_{v^{\ell}}(s_i \mid q_i) - E_{v^{\ell}}(l_i \mid q_i)$. The gradient has a readable form:

$$
\nabla_{v^{\ell}} \mathcal{L}_i = \sigma(\Delta_i) \cdot \Big( \nabla_{v^{\ell}} E_{v^{\ell}}(s_i \mid q_i) - \nabla_{v^{\ell}} E_{v^{\ell}}(l_i \mid q_i) \Big)
$$

where $\sigma$ is the logistic sigmoid. The bracket says: make the concise text more likely and the verbose text less likely. The factor $\sigma(\Delta_i)$ says how hard to push.

**Continuing the example.** With $\Delta = 0.75 - 0.30 = 0.45$, the loss is about 0.94 and the push factor about 0.61. If training flips the ordering to $\Delta = -0.45$, the loss drops to about 0.49 and the factor to 0.39. The updates fade as the preference is learned. These values are my arithmetic on the illustrative numbers.

**When it fails.** A ranking loss only cares about the difference. It could be satisfied by making verbose text extremely unlikely in strange ways, including ways that damage the model elsewhere. That is what the next piece guards against.

## Technique 4: a KL trust region on ordinary text

**The problem.** A vector tuned on 100 math pairs can overfit, shoving activations somewhere that breaks general behaviour.

**The analogy.** You let a new hire change one process, but only if the rest of the office keeps running about as before.

**The math.** Take general text $\mathcal{G}$ (the authors use 2,000 WikiText samples). Measure the average per-token KL divergence, a standard distance between distributions, from the base model to the steered one:

$$
\mathcal{L}_{\text{KL}}(v^{\ell}) = \mathbb{E}_{x \sim \mathcal{G}} \left[ \frac{1}{|x|} \sum_{t=1}^{|x|} \text{KL}\Big( \pi_0(\cdot \mid x_{\lt t}) \,\big\|\, \pi_{v^{\ell}}(\cdot \mid x_{\lt t}) \Big) \right]
$$

The goal is $\min \mathcal{L}_{\text{CES}}$ subject to $\mathcal{L}_{\text{KL}} \le \epsilon$. In practice they use a hinge penalty, which is zero inside the budget and linear outside it:

$$
\mathcal{L}(v^{\ell}) = \mathcal{L}_{\text{CES}}(v^{\ell}) + \lambda \cdot \max\Big( \mathcal{L}_{\text{KL}}(v^{\ell}) - \epsilon,\; 0 \Big)
$$

The settings are $\lambda = 20$ and $\epsilon = 2 \times 10^{-2}$, fixed across all models and tasks.

**A tiny example.** If the measured KL were 0.05, the excess is 0.03 and the penalty is 0.6, the same order of size as the ranking loss above. If it were 0.01, the penalty is zero and the ranking loss has full control.

![Schematic of hidden-state space: the mean-of-differences arrow between two clouds, a learned direction that stays inside the KL budget region, and an over-scaled arrow leaving it](/imgs/blogs/activation-steering-for-chain-of-thought-compression-2.webp)

*A schematic of the contrast, not measured data.* The budget also explains why ASC needs no strength knob. The optimizer chooses the vector's length along with its direction, so inference simply uses $\alpha = 1$.

**When it fails.** A KL budget on Wikipedia text is a proxy for "general behaviour". It says little about safety refusals, factuality or code style, and the authors state this in their limitations.

### Training cost

| Item | Value |
| --- | --- |
| Optimizer | Adam, learning rate 0.01, batch size 2, 3,000 steps |
| Injection layer | 16 by default |
| Wall-clock for a 7B model | About 1 hour on one NVIDIA A6000 |
| Peak GPU memory | About 28 GB |
| Parameters learned | One vector of size $d$ |

## Results

Experiments use distilled DeepSeek-R1 models (Qwen 1.5B, Qwen 7B, Llama 8B) and QwQ-32B. Sampling is at temperature 0.7 and top-p 0.9 with repetition penalty 1.1, and accuracy is pass@1. A separate vector is learned for each benchmark.

### MATH500 and GSM8K

The main comparison, condensed from the paper's Table 1. "Tokens saved" is my computation from their token counts.

| Model | Benchmark | Vanilla acc. / tokens | ASC acc. / tokens | Tokens saved |
| --- | --- | --- | --- | --- |
| Qwen 7B distill | MATH500 | 88.8 / 3984 | 88.8 / 1221 | 69% |
| Llama 8B distill | MATH500 | 89.2 / 3554 | 89.2 / 2286 | 36% |
| QwQ-32B | MATH500 | 93.8 / 4508 | 94.0 / 2165 | 52% |
| Qwen 1.5B distill | MATH500 | 69.0 / 5826 | 70.4 / 2133 | 63% |
| Qwen 7B distill | GSM8K | 88.6 / 1080 | 88.8 / 508 | 53% |
| Llama 8B distill | GSM8K | 89.1 / 2610 | 89.3 / 850 | 67% |
| QwQ-32B | GSM8K | 96.5 / 1530 | 96.4 / 801 | 48% |
| Qwen 1.5B distill | GSM8K | 76.0 / 1570 | 75.4 / 684 | 56% |

![Paired bar chart of MATH500 chain-of-thought tokens with and without ASC for four models](/imgs/blogs/activation-steering-for-chain-of-thought-compression-3.webp)

The savings are large everywhere but uneven, from about a third on Llama 8B to about two thirds on Qwen 7B for the same benchmark.

ASC produces the fewest tokens in every block of Table 1. It does not always have the best accuracy. On Qwen 7B, the early-exit method DEER scores 89.8 on MATH500 and 90.6 on GSM8K against ASC's 88.8 on both, using roughly 1.8× as many tokens. On GSM8K the prompt-only CoD gets to 550 tokens at 87.9, not far from ASC's 508 at 88.8.

### Code and harder benchmarks

| Benchmark | Model | Vanilla acc. / tokens | ASC acc. / tokens |
| --- | --- | --- | --- |
| LiveCodeBench | Qwen 7B distill | 38.7 / 6380 | 41.1 / 1735 |
| LiveCodeBench | QwQ-32B | 58.8 / 8050 | 57.5 / 3038 |
| GSM8K-Hard | Qwen 7B distill | 53.5 / 3575 | 53.9 / 2942 |
| AQuA-RAT | Qwen 7B distill | 85.8 / 2222 | 85.8 / 1676 |

Compression drops sharply on the harder or differently formatted sets: 18% on GSM8K-Hard and 25% on AQuA-RAT. That is a reasonable outcome, and arguably the healthy one. Harder problems leave less to cut.

### Latency

![Figure 3 from Azizi et al. (2026): generation speed on MATH500 for plain chain of thought, Chain of Draft and ASC across three models, normalized to plain chain of thought](/imgs/blogs/activation-steering-for-chain-of-thought-compression-fig3.webp)

*Figure 3 of the paper. Speed is baseline time divided by method time.*

The abstract says ASC gives a 2.7× speedup on MATH500 "on an 8B model". In Figure 3, the bar near 2.7 belongs to Qwen 7B. The Llama 8B bar sits near 1.6, which matches its token counts (3554 / 2286 is about 1.55). Take the per-model bars over the sentence.

On GSM8K, the appendix reports ASC speedups of 2.27×, 3.26× and 1.98× for Qwen 7B, Llama 8B and QwQ-32B. Since adding a vector costs almost nothing per token, speed follows length closely.

## Optimized versus averaged vectors

This is the most informative section of the paper.

### Against other steering methods

On MATH500, the paper sweeps the MoD strength and keeps the best settings that stay within 2 points of vanilla accuracy. It also adapts BiPO, an earlier optimization-based steering method, with the same 100 pairs.

| Method | Qwen 7B acc. / compression | Qwen 1.5B acc. / compression |
| --- | --- | --- |
| BiPO | 89.0 / 43.0% | 70.0 / 55.0% |
| MoD, safer setting | 89.0 / 61.3% | 69.2 / 51.4% |
| MoD, stronger setting | 88.6 / 63.5% | 68.6 / 56.7% |
| ASC | 88.8 / 69.4% | 70.4 / 63.4% |

ASC leads on compression by about 6 points over the best safe MoD on each model, with accuracy level or slightly higher. MoD's safe strengths differ a lot between models (0.65 to 0.75 on the 7B, 0.30 to 0.35 on the 1.5B), which supports the complaint that it needs calibration.

### Strength and layer sweeps

![Figure 4 from Azizi et al. (2026): MATH500 accuracy for MoD and CES as steering strength changes and as the steering layer changes](/imgs/blogs/activation-steering-for-chain-of-thought-compression-fig4.webp)

*Figure 4 of the paper. Left: accuracy against compression as strength grows. Right: accuracy by steering layer at about 50% compression.*

In the left panel, raising MoD's $\alpha$ from 0.4 to 0.5 moves compression from 73% to 83% and accuracy from 60.0% to 39.8%. At $\alpha = 1.0$, accuracy is 5.2%. The CES vector, scaled from 0 to 1.0, stays near 89% while compression climbs to 69.35%.

In the right panel, MoD accuracy swings between 88.6% and 83.0% across layers 16 to 28. CES stays between 88.4% and 89.4%.

One thing does not line up. The text for Figure 4 has MoD collapsing by $\alpha = 0.4$ on MATH500, while Table 3 lists $\alpha = 0.65$ and $\alpha = 0.75$ as safe for the same Qwen 7B model. The two experiments may scale the vector differently, but the paper does not say. Trust the qualitative shape (MoD has a cliff, CES does not) more than any particular $\alpha$.

### Does one vector transfer across tasks?

The MATH500 and GSM8K vectors on Qwen 7B have cosine similarity 0.92.

| Evaluated on | Vector from | Accuracy | Tokens |
| --- | --- | --- | --- |
| MATH500 | MATH500 | 88.8 | 1221 |
| MATH500 | GSM8K | 88.8 | 1482 |
| GSM8K | GSM8K | 88.8 | 508 |
| GSM8K | MATH500 | 88.4 | 611 |

Swapping vectors keeps most of the benefit and costs about 20% more tokens than the matched vector (my computation: 21% and 20%). This is good evidence for a largely shared direction across arithmetic-style math. It does not tell us about code, science or open-ended reasoning.

### What gets cut

The authors count two behaviours by trigger phrases such as "double-check" or "Alternatively", on 50 MATH500 problems with Qwen 7B.

| Per solution | Unsteered | ASC |
| --- | --- | --- |
| Self-verification events | 3.16 ± 0.88 | 1.48 ± 0.67 |
| Backtracking events | 5.34 ± 1.16 | 2.62 ± 0.75 |

Both roughly halve. Note that total length fell by about two thirds on this model, so these events dropped somewhat less than text overall. The counter is phrase matching, so a model that checks itself in different words would not register.

This connects to work on [steering away from overthinking along a model's activation manifold](/blog/paper-reading/ai-interpretability/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering) and on [analyzing and steering reflection in reasoning models](/blog/paper-reading/ai-interpretability/analyzing-and-steering-reflection-in-large-reasoning-models-a-difficulty-aware-g). For a route that goes through sparse features instead of one dense vector, see [SAE-based steering of LLM reasoning](/blog/paper-reading/ai-interpretability/controllable-llm-reasoning-via-sparse-autoencoder-based-steering).

## Critique

### What is strong

The core design is tidy. It optimizes the thing you care about (which text the steered model prefers), removes the obvious length loophole, and bounds side effects. It is cheap, reversible and easy to reproduce from the appendix settings. The MoD comparison with sweeps over strength and layer is the right experiment, and the difference is large.

### Accuracy claims versus noise

MATH500 has 500 problems, and these are sampled generations at temperature 0.7. At 88.8% accuracy the standard error of one run is about 1.4 points. For the difference between two independent runs it is about 2 points, so a rough 95% band is ±3.9 points. These are my estimates; the paper reports no error bars or seeds for accuracy.

![Number lines showing the MATH500 accuracy change from ASC for four models, all inside a rough 95 percent noise band](/imgs/blogs/activation-steering-for-chain-of-thought-compression-4.webp)

So "improves accuracy by 0.2" is not a finding. The defensible statement is "no detectable loss at this sample size", which is still useful when tokens fall by half or more. A loss of 2 points could hide inside that band.

### Where the text and tables disagree

- The main results say QwQ-32B gains 0.4 points on MATH500. Table 1 shows 93.8 to 94.0, a gain of 0.2.
- The same section reports a 33.8% reduction on MATH500 without naming a model. No row in Table 1 gives that figure (Llama 8B comes out at 35.7%).
- The LiveCodeBench paragraph says ASC "also surpasses vanilla CoT on QwQ-32B". In Table 2 it uses far fewer tokens but its accuracy is lower, 57.5 against 58.8.
- The appendix says a smaller penalty $\lambda$ gives more aggressive compression. In Table 8, $\lambda = 10$ yields 1288 tokens and $\lambda = 20$ yields 1221, the opposite order between those two settings. Only $\lambda = 1$ (1107 tokens) fits the description.
- The abstract's "2.7× on an 8B model" does not match Figure 3, as discussed above.

None of these overturns the main effect. They do suggest reading numbers from the tables.

### Missing ablations

- **The two parts separately.** There is a sweep of $\epsilon$ and $\lambda$, but no run with the KL term removed, and none with summed rather than averaged likelihood. The case for length normalization is argued, not measured.
- **Oracle style.** How much of the vector is "be concise" and how much is "write like GPT-4o"? Pairing the model's own long and short traces would separate the two.
- **A dumb baseline.** A token budget with a forced final answer would show how much accuracy comes free from truncating.
- **Side effects.** Nothing tests refusal or factuality under steering, which the authors acknowledge.

### What would change my mind

I currently believe the learned vector shortens math reasoning substantially with little accuracy cost, and that it is sturdier than mean-of-differences. I would drop the second belief if a MoD vector with its strength and layer tuned on a held-out set matched CES across several seeds. I would drop the first if ASC showed, over several seeds on the full test sets or a larger benchmark, a consistent accuracy loss beyond about one point, especially on the hardest difficulty level.

## Should you use it

It fits when you host an open-weight reasoning model yourself, your traffic is a fairly narrow kind of task, and you can spare a GPU for an hour to learn a vector per task.

It does not apply to API-only models, since it needs activations and gradients. It is a weaker bet when your problems are hard enough that the long trace is doing real work, as the smaller savings on GSM8K-Hard hint. Measure accuracy on your own evaluation set, with enough examples to see a one-point change.

The broader lesson holds beyond length. If you can write pairs of "behaviour I want" and "behaviour I have", you can optimize a steering vector on the preference between them, and a KL budget gives you a single interpretable limit on collateral change.

## References

- Azizi, Baghaei Potraghloo, Kundu, Pedram. [Activation Steering for Chain-of-Thought Compression](https://aclanthology.org/2026.findings-acl.1828/). Findings of ACL 2026, pages 36676 to 36687. This post was written from the ACL Anthology PDF.
- Related reading on this site: [manifold steering against overthinking](/blog/paper-reading/ai-interpretability/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering), [steering reflection in reasoning models](/blog/paper-reading/ai-interpretability/analyzing-and-steering-reflection-in-large-reasoning-models-a-difficulty-aware-g), [SAE-based reasoning steering](/blog/paper-reading/ai-interpretability/controllable-llm-reasoning-via-sparse-autoencoder-based-steering).
