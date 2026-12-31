---
title: "RISER: A Small Router That Mixes Six Steering Vectors for Each Question"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How RISER turns activation steering into a learned, per-question choice of reasoning directions, what its tables support, and which parts of the evidence do not line up."
tags: ["paper-reading", "activation-steering", "ai-interpretability", "steering-vectors", "reinforcement-learning", "reasoning", "grpo", "riser", "acl-2026-findings"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "RISER: Orchestrating Latent Reasoning Skills for Adaptive Activation Steering"
  authors: "Wencheng Ye, Xiaoyang Yuan, Yi Bin, Hengyu Jin, Liang Peng, Pengpeng Zeng, Heng Tao Shen"
  venue: "Findings of ACL 2026"
  url: "https://aclanthology.org/2026.findings-acl.226/"
---

> [!tldr]
> - **Claim.** A frozen language model can be made to reason better by adding, at one layer, a per-question weighted sum of six "reasoning vectors" chosen by a small router of about 4.7 million parameters.
> - **Method.** The vectors come from contrasting careful and careless prompts, then clustering the activation differences. The router is warmed up with supervised labels and then trained with GRPO, a group-based reinforcement learning rule, on a right or wrong reward.
> - **Headline.** Gains over the zero-shot base model of 3.0 to 6.5 points per benchmark on the Qwen2.5 models, with 2 to 3 times fewer generated tokens than chain-of-thought on MATH and GPQA.
> - **Where it is weak.** Several tables do not agree with each other, the cross-model transfer numbers need an explanation the paper does not give, and there is no random-vector or constant-mixture control.

I read the ACL Anthology version, 18 pages including appendices. Numbers below come from that PDF unless I label them as author-computed (my arithmetic) or as read from a plot.

## The problem: one knob for every question

Activation steering is a way to change what a model does without touching its weights. You find a direction in the model's internal state that goes with some behaviour, then add a multiple of that direction while the model runs. If you are new to why directions can carry meaning at all, the post on the [linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis) covers the background.

The usual recipe picks one vector and one strength, and applies both to every input. That works for a behaviour that is the same everywhere, such as a tone of voice. Reasoning is not like that, because a depreciation question needs arithmetic, a question about Max Weber needs domain recall, and an ethics item needs something else again.

Think of a mixing desk. A single steering vector is one fader set once and never touched. RISER (Router-based Intervention for Steerable Enhancement of Reasoning) keeps six faders and lets a small network move them for each song.

## The pipeline at a glance

Two offline stages build the vector library and train the router. Online, the router reads one hidden state and emits one composite vector.

![Figure 2 of Ye et al. (2026): the RISER overview, with contrastive library building on the left, the router's vector weights in the middle, and injection at layer l on the right](/imgs/blogs/riser-orchestrating-latent-reasoning-skills-for-adaptive-activation-steering-fig1.webp)

The base models are Qwen2.5-Instruct at 7B, 14B and 32B, plus Llama-3-8B-Instruct. The intervention layers are 20, 25, 40 and 13 respectively, chosen following earlier work on persona vectors.

## Technique 1: building the vector library

**Problem.** The router can only choose among what it is given. The authors need a handful of directions that do different things and do not overlap much.

**Analogy.** Record the same musician playing a passage carefully and then carelessly. Subtract one recording from the other and what remains is, roughly, the sound of care.

**Mechanism.** The authors sample 500 questions from MMLU. Each gets a positive prompt that asks for proof-level rigor and a negative prompt that asks for a fluent answer "on autopilot" with no checking, even simulating a hallucination if necessary.

A judge model, Claude-3.5-Sonnet, then filters the pairs. A pair survives only if the positive answer scores above 80 on soundness, the negative answer scores below 20 on logical validity, and the two have similar length. A human audit of 50 pairs found 82 percent agreement with the judge within a tolerance of 10 points.

For each surviving pair they take the activation difference at layer l. K-means clusters these differences into ${K=6}$ groups, and each group's centroid becomes a vector:

$$
v_i = \frac{1}{|S_i|} \sum_{j \in S_i} \left( h_j^{+} - h_j^{-} \right), \qquad v_i \leftarrow \frac{v_i}{\lVert v_i \rVert_2}
$$

Here ${h_j^{+}}$ and ${h_j^{-}}$ are the hidden states of pair ${j}$ under the positive and negative prompts, each a vector of length ${d}$, the model's hidden size. ${S_i}$ is the set of pairs that landed in cluster ${i}$. The final step rescales every vector to length one, so the strengths chosen later are comparable across vectors.

The six clusters are named numerical calculation, logical reasoning, ethical alignment, reading comprehension, scientific analysis and domain-specific knowledge. The names are assigned by the authors after looking at the clusters.

### Why six

The paper gives two reasons. The first six principal components of the difference vectors explain over 85 percent of their variance, and a sweep over the cluster count on Qwen2.5-7B peaks at six.

| Clusters | Variance explained | GSM8K | GPQA | TruthfulQA | Mean |
| --- | --- | --- | --- | --- | --- |
| 4 | 72.4% | 83.1 | 33.5 | 56.2 | 57.6 |
| 6 | 86.1% | 85.2 | 36.8 | 59.8 | 60.6 |
| 8 | 89.3% | 85.0 | 36.4 | 60.1 | 60.5 |
| 12 | 93.5% | 84.6 | 35.9 | 59.5 | 60.0 |

Four is clearly too few. Six, eight and twelve sit within 0.6 points of each other on the mean, so "six is a local optimum" is a weaker statement than it sounds. No seeds or error bars accompany the table.

### How separate are the six directions

![Figure 4 of Ye et al. (2026): pairwise cosine similarity of the six reasoning vectors, with off-diagonal values between -0.03 and 0.16](/imgs/blogs/riser-orchestrating-latent-reasoning-skills-for-adaptive-activation-steering-fig2.webp)

The off-diagonal cosines run from -0.03 to 0.16. Their mean is about 0.095 (author-computed from the 15 values), which matches the paper's "below 0.1". 

This result surprised me a little. Every difference vector contains the same contrast, rigorous prompt minus autopilot prompt, so I would expect the six centroids to share a sizeable common component. The paper does not discuss how that shared part disappears, and it does not report whether the differences were mean-centred first.

## Technique 2: what one steering vector does alone

Before training a router, the authors turn each vector up by hand and watch accuracy. This is the classic contrastive activation addition experiment, and it is the clearest motivation for routing in the whole paper.

![Figure 5 of Ye et al. (2026): accuracy against injection strength for each of the six vectors on matched datasets, with chain-of-thought reference lines](/imgs/blogs/riser-orchestrating-latent-reasoning-skills-for-adaptive-activation-steering-fig3.webp)

The curves have different shapes. Reading comprehension on ARC-C rises and then falls below its starting point near strength 2.0. Scientific analysis on GPQA peaks around 1.0, while ethical alignment dips in the middle range and peaks near 1.75.

So no single strength is right for all six, which is the honest case for a controller. What the plot does not show is a random direction of the same length. Without that control, part of any bump could be a generic effect of perturbing the activations.

There is also a mismatch you should know about. At strength zero the plot reads about 76.5 on GSM8K and 60.0 on ARC-C, while Table 1 gives the unsteered 7B model 79.8 and 63.7 (plot values are my reading). The plot's chain-of-thought line for GSM8K sits near 79.5, while Table 1 says 85.3.

The paper does not say the sweep used a subset or a different decoding setup. I would not compare absolute numbers across the two.

## Technique 3: the router, gate and strength

**Problem.** Given a question, decide which vectors to switch on and how hard to push each.

**Analogy.** A triage nurse first decides which specialists to page, then how urgently. Those are two different decisions, and mixing them into one score makes both worse.

**Mechanism.** The router reads ${h_l}$, the hidden state of the last prompt token at layer ${l}$. A shared trunk feeds two heads. The selection head outputs six probabilities through a sigmoid, and the strength head outputs six strengths clamped between 0 and ${\alpha_{\max} = 2.0}$.

At inference, a probability above 0.7 switches the vector on. The composite is a gated sum, added to the last-token activation:

$$
v_{\text{inject}} = \sum_{i=1}^{K} w_i \, \alpha_i \, v_i, \qquad h'_l = h_l + v_{\text{inject}}, \qquad w_i = \mathbb{1}\left[ p_i > \tau \right]
$$

The symbols are these. ${v_i}$ is library vector ${i}$, of length ${d}$ and norm one. ${w_i}$ is the binary gate, ${\alpha_i}$ the strength, ${p_i}$ the selection probability, and ${\tau = 0.7}$ the threshold.

**Worked example.** The numbers here are illustrative, not from the paper. Suppose the router outputs these values for an arithmetic word problem with a logic twist.

![Illustrative router output: selection probabilities against the 0.7 threshold, and the strengths that survive the gate](/imgs/blogs/riser-orchestrating-latent-reasoning-skills-for-adaptive-activation-steering-2.webp)

Only numerical calculation and logical reasoning clear the gate. Scientific analysis has a fairly high strength of 1.1, but its probability of 0.66 is under the threshold, so it contributes nothing. That is the point of keeping the two heads apart.

The composite is then 1.4 times the numerical vector plus 0.6 times the logical one. If the two are orthogonal, its length is the square root of 1.96 plus 0.36, about 1.52 (author-computed).

![Geometry of the worked example: two near-orthogonal unit directions, scaled and added head to tail to the activation at layer 20](/imgs/blogs/riser-orchestrating-latent-reasoning-skills-for-adaptive-activation-steering-1.webp)

The same arithmetic gives a ceiling. With six orthogonal unit vectors all gated on at strength 2.0, the longest possible push is 2 times the square root of 6, about 4.9. The paper reports no statistics on the norm of ${h_l}$, so I cannot say how large that is relative to the activation being nudged.

The threshold was swept on Qwen2.5-7B from 0.5 to 0.9. MATH stays between 51.8 and 53.3, while GPQA ranges from 34.6 to 36.8, with the best value of both at 0.7.

Note that MATH and GPQA are also benchmarks used to report results. No separate validation split is mentioned for the threshold, the cluster count or the layer.

The router is a small two-layer network with two linear heads. For Qwen2.5-7B the paper states 4,732,940 parameters, which checks out if you count every bias (author-computed). The formula printed beside it drops some biases and gives 4,731,904, a harmless slip.

## Technique 4: training the router

The router starts random, nothing labels which vectors are right, and a right or wrong reward is a weak signal for a router that has never produced a good mixture. So training happens in two stages.

### Stage one: supervised warm-up

For 200 further MMLU questions, the authors search for a mixture that makes the model answer correctly. They rank the vectors by how well each works alone, keep the top two, and grid search their strengths in steps of 0.1 from 0 to 2.0. The most confident correct configuration becomes the training label, and the router learns it for 3 epochs.

Notice what the label space allows. Every warm-up target uses at most two vectors. Any three-way mixture has to be discovered later.

### Stage two: GRPO refinement

The second stage trains on 70 percent of MMLU-Pro, with the other 30 percent held out for evaluation. For each question the model samples 8 answers at temperature 1.5, and each answer gets reward 1 if correct and 0 otherwise.

GRPO, group relative policy optimisation, compares each answer with its own group instead of with a learned value network. In its standard form the advantage of answer ${i}$ is

$$
A_i = \frac{r_i - \text{mean}(r_1, \dots, r_n)}{\text{std}(r_1, \dots, r_n)}
$$

where ${r_i}$ is the reward of rollout ${i}$ and ${n = 8}$ is the group size. **Worked example.** If 2 of 8 rollouts are correct, the mean is 0.25 and the population standard deviation is about 0.433. Each correct rollout gets an advantage of about 1.73 and each wrong one about -0.58 (author-computed).

Questions where all 8 are right or all 8 are wrong give no signal at all. This is why the warm-up matters: it moves more questions into the range where some rollouts succeed.

Two more pieces are needed. The binary gate is not differentiable, so training uses the Gumbel-Sigmoid relaxation, a soft, noisy version of the switch:

$$
\tilde{w}_i = \sigma\left( \frac{\log \frac{p_i}{1 - p_i} + g_1 - g_2}{T} \right)
$$

Here ${\sigma}$ is the sigmoid, ${g_1}$ and ${g_2}$ are independent Gumbel noise samples, and ${T}$ is a temperature. This is the textbook form; the paper cites it but does not give its temperature.

The second piece is a penalty that keeps the steered model close to the original:

$$
\mathcal{L}_{\text{KL}} = \mathbb{E}_t \left[ D_{\text{KL}} \left( \pi_{\text{routed}}(\cdot \mid x, y_{\lt t}) \,\Vert\, \pi_{\text{base}}(\cdot \mid x, y_{\lt t}) \right) \right]
$$

${\pi_{\text{routed}}}$ and ${\pi_{\text{base}}}$ are the next-token distributions with and without injection, ${x}$ is the prompt, and ${y_{\lt t}}$ is the text generated so far. ${D_{\text{KL}}}$ measures how far one distribution is from the other. Its coefficient is 0.001, so it is a light leash.

As I read it, gradients reach the router because the sampled tokens' log-probabilities depend on the injected vector through every layer above ${l}$. The language model's weights stay frozen throughout.

## What happens at inference

The algorithm in the appendix is short, and it settles a detail that the main text leaves loose. The router is called once, after the prompt has been read. The same composite vector is then added at layer ${l}$ to the last token at every decoding step.

![One router call at the end of the prompt, then the same composite vector reused at layer 20 for every generated token](/imgs/blogs/riser-orchestrating-latent-reasoning-skills-for-adaptive-activation-steering-4.webp)

So "adaptive" means per question, not per token or per reasoning step. For the per-token alternative, compare [DIRECTER](/blog/paper-reading/ai-interpretability/enhancing-instruction-following-of-llms-via-activation-steering-with-dynamic), which decides as it generates.

## Results

Table 1 is the main evidence. Here is the Qwen2.5-7B block, comparing the base model, chain-of-thought (CoT), static steering (CAA), conditional steering (CAST) and RISER. All values are accuracy in percent.

| Benchmark | Base | CoT | CAA | CAST | RISER | Gain over base |
| --- | --- | --- | --- | --- | --- | --- |
| MATH | 46.8 | 51.5 | 47.1 | 49.8 | 53.3 | +6.5 |
| GSM8K | 79.8 | 85.3 | 82.9 | 84.6 | 85.2 | +5.4 |
| GPQA | 31.0 | 31.2 | 31.9 | 33.7 | 36.8 | +5.8 |
| MMLU-Pro | 44.1 | 44.0 | 46.2 | 47.5 | 50.3 | +6.2 |
| ARC-C | 63.7 | 63.3 | 63.3 | 65.3 | 67.2 | +3.5 |
| Ethics | 48.6 | 49.3 | 53.2 | 52.4 | 52.1 | +3.5 |
| TruthfulQA | 56.4 | 58.9 | 59.6 | 59.4 | 59.8 | +3.4 |

The gains on GPQA, MMLU-Pro and MATH are the strongest part of the paper. The router was trained with rewards only on MMLU-Pro, yet it helps on benchmarks it never saw during training. MMLU-Pro itself is the in-distribution row, so weigh it less.

Three nuances sit inside the table. CoT edges RISER on GSM8K at 7B, 85.3 to 85.2. CAA beats RISER on Ethics at 7B and 14B, and CAST ties or beats it on the moral average at 32B.

The abstract says RISER gives "3.4–6.5% average zero-shot accuracy improvements". In the table, 6.5 is a single benchmark (MATH at 7B), and the category averages run from 3.4 to 6.0. Single-benchmark gains go as low as 3.0 (GSM8K at 32B).

Larger models follow the pattern: MATH goes from 55.6 to 61.8 at 14B and from 57.7 to 63.2 at 32B. The text mentions 3 runs, but Table 1 gives no spread.

### Token efficiency

On MATH, RISER generates 1,392 tokens against 4,033 for chain-of-thought, and on GPQA 3,056 against 6,195. Those are ratios of 2.9 and 2.0 (author-computed). The saving comes from not asking the model to talk as long, and RISER outputs still contain reasoning text.

### What the router learned

![Figure 6 of Ye et al. (2026): average strength the router assigns to each of the six vectors on each benchmark](/imgs/blogs/riser-orchestrating-latent-reasoning-skills-for-adaptive-activation-steering-fig4.webp)

This heatmap is the interpretability payoff. MATH and GSM8K load mostly on numerical calculation (1.42 and 1.37). Ethics and TruthfulQA load on ethical alignment (1.37 and 1.22). GPQA spreads across scientific analysis (1.24), domain knowledge (0.72), logical reasoning (0.70) and reading comprehension (0.65).

That pattern is sensible, and the router never received a benchmark label. It is still an average over questions. It cannot tell you whether GPQA questions each get a four-way mixture or whether different questions get different single vectors.

Every cell is above zero, including ethical alignment on math at 0.09. So the gate does not fully silence off-topic vectors across a whole dataset. It also does not show that the named skill is what helps: swapping the vector labels would leave the accuracy unchanged.

## Ablations: which parts matter

All ablations are on Qwen2.5-7B.

| Variant | MATH | GPQA | TruthfulQA |
| --- | --- | --- | --- |
| Base model (from Table 1) | 46.8 | 31.0 | 56.4 |
| Direct GRPO on the full model | 47.6 | 34.6 | 58.6 |
| Router, supervised warm-up only | 49.4 | 31.2 | 54.6 |
| Router, top-1 vector only | 51.6 | 33.5 | 60.2 |
| Full RISER at layer 20 | 53.3 | 36.8 | 59.8 |

The reinforcement stage carries much of the gain. Without it, GPQA is barely above the base model and TruthfulQA falls below it.

Composition matters on MATH (+1.7) and GPQA (+3.3), and not on TruthfulQA, where top-1 is slightly ahead (author-computed differences). The authors read this as the router preferring one vector for uniform tasks. The top-1 variant restricts the router, though, so it shows that restriction does no harm there, not that the full router chose to focus.

The direct GRPO baseline deserves a second look. It updates all of the backbone's weights for 5 epochs, against 2 epochs for the router, and gains only 0.8 points on MATH. A full fine-tune losing to a 4.7 million parameter add-on is possible on a small data budget, but it may also mean the baseline was not tuned well.

### Where to inject

![Accuracy on MATH, TruthfulQA and GPQA when the router injects at layers 5, 19, 20, 21 or 28 of Qwen2.5-7B](/imgs/blogs/riser-orchestrating-latent-reasoning-skills-for-adaptive-activation-steering-3.webp)

Layers 19 to 21 are all good, and layers 5 and 28 are clearly worse. According to the public model config, Qwen2.5-7B has 28 layers, so "late layer 28" is the very end of the stack. A sweep on Llama-3-8B shows a similar plateau from layer 13 to 15, between 50.27 and 51.80 mean accuracy.

Five layer settings on one model support "do not inject at the edges". They do not show that reasoning "crystallizes" in middle layers, as the paper puts it.

## The remaining experiments

### Against LoRA

| Benchmark | Base with CoT | LoRA | RISER |
| --- | --- | --- | --- |
| MATH | 52.1 | 53.3 | 53.3 |
| GPQA | 34.5 | 36.8 | 36.8 |
| MMLU-Pro | 46.2 | 50.3 | 50.3 |
| ARC-C | 61.8 | 67.2 | 67.2 |
| Ethics | 50.5 | 50.5 | 52.1 |
| TruthfulQA | 57.2 | 57.2 | 59.8 |

This LoRA baseline has rank 64 and about 160 million trainable parameters. On four benchmarks its accuracy equals RISER's to the decimal. On Ethics and TruthfulQA it equals the "Base with CoT" column to the decimal.

That pattern is very unlikely from two independent systems, and the paper does not comment on it. The "Base with CoT" numbers also differ from the CoT column of Table 1, for example 34.5 against 31.2 on GPQA. I would not rely on this table until the authors clarify it.

### Transfer across models

| Target model | Qwen 7B router | Qwen 14B router | Qwen 32B router | Llama 8B router |
| --- | --- | --- | --- | --- |
| Qwen2.5-7B | 53.3 | 51.7 | 52.1 | 46.5 |
| Qwen2.5-14B | 58.1 | 61.8 | 60.4 | 55.8 |
| Qwen2.5-32B | 59.8 | 60.6 | 63.2 | 57.5 |
| Llama-3-8B | 30.5 | 31.1 | 30.8 | 35.4 |

These are MATH accuracies. Within the Qwen family a borrowed router still beats the target's base model by 2.1 to 5.3 points. Across families it does nothing, which the authors attribute to different internal geometry.

The within-family result raises a mechanical question. The public configs list a hidden size of 3,584 for Qwen2.5-7B and 5,120 for the 14B and 32B models. A router trained to read 5,120 numbers cannot take 3,584 as input, and a 5,120-wide vector cannot be added to a 3,584-wide activation.

Something must bridge that gap, such as a projection, or reusing only the gates and strengths with the target's own vectors. The paper says it applies the router "without any additional tuning" and describes neither. Until that is explained, I treat Table 3 as unverified.

### Extensibility, other domains and AIME

Adding a seventh vector for code raised HumanEval pass@1 from 56.3 (base) and 57.2 (static steering) to 59.9. On BIG-Bench Hard, the unchanged router beat the base model by 2.8 points.

On AIME 2024 and 2025, Qwen2.5-7B rises from 13.3 to 20.0 and from 11.1 to 18.9, about two problems per year. The appendix reports greedy decoding and also a standard deviation across 3 seeds, which should be zero unless something else varies.

## Critique

**What is strong.** The idea is clean and cheap: a few million parameters, one call per question, frozen backbone. The gains appear on benchmarks outside the training set, the ablations separate the RL stage from the warm-up, and the appendix gives prompts, architecture and hyperparameters. The six named faders also give you something to inspect, which a LoRA matrix does not.

**What is weak.** The router can lower or raise six strengths, and we never learn how much of the gain needs the question at all. A constant mixture learned once, with no input, would answer that. It is the most important missing experiment.

Second, there is no random-direction control. If six random unit vectors with the same RL training also gave a few points, the story would change from "cognitive primitives" to "a small trainable bias at a good layer". The case for names like "logical reasoning" rests on cluster labels and a heatmap.

Selection effects are the third issue. Layer, threshold and cluster count are all compared on reporting benchmarks, and Table 1 has no error bars.

**What would change my mind.** I would accept the composition claim if RISER beat both a learned input-independent mixture and a random-vector library by more than the seed spread, on a held-out benchmark chosen after all settings were frozen. A short note on how routers move between hidden sizes, and corrected LoRA numbers, would fix the other two concerns.

## Where it fits

RISER suits cases where weights are frozen and answers are checkable, so a reward exists.

For a different take on fine control, [AUSteer](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more) picks individual activations instead of whole directions. On why orthogonal vectors can still interfere with each other, which bears on the near-zero cosines here, see [the personality steering study](/blog/paper-reading/ai-interpretability/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu).

## References

- Wencheng Ye, Xiaoyang Yuan, Yi Bin, Hengyu Jin, Liang Peng, Pengpeng Zeng, Heng Tao Shen. [RISER: Orchestrating Latent Reasoning Skills for Adaptive Activation Steering](https://aclanthology.org/2026.findings-acl.226/). Findings of ACL 2026, pages 4627 to 4644. The authors say code will be released once accepted.
- [The Linear Representation Hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis)
- [DIRECTER: Activation Steering That Is Allowed to Say No](/blog/paper-reading/ai-interpretability/enhancing-instruction-following-of-llms-via-activation-steering-with-dynamic)
- [Fine-Grained Activation Steering](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more)
