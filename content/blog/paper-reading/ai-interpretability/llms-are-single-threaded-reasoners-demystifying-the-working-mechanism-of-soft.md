---
title: "LLMs are Single-threaded Reasoners: What Soft Thinking Actually Reads"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Why feeding a whole probability distribution back into an LLM behaves like greedy decoding, what Gumbel noise changes, and how far the evidence for both claims goes."
tags: ["paper-reading", "ai-interpretability", "soft-thinking", "latent-reasoning", "chain-of-thought", "logit-lens", "gumbel-softmax", "decoding", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "LLMs are Single-threaded Reasoners: Demystifying the Working Mechanism of Soft Thinking"
  authors: "Junhong Wu, Jinliang Lu, Zixuan Ren, Gangqiang Hu, Zhi Wu, Dai Dai, Hua Wu"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2508.03440"
---

> [!tldr]
> - **Claim.** Soft Thinking feeds the model its own next-token distribution instead of one sampled token. The hope is that several reasoning paths stay alive at once. The paper reports that they do not: the next step is predicted almost as if only the top token had been fed.
> - **Why it matters.** A deterministic mixture that behaves like its largest component is greedy decoding in disguise, and greedy decoding is the baseline that sampling usually beats.
> - **Fix.** Put randomness back into the soft token. With Gumbel-Softmax noise, the printed average accuracy over eight benchmarks edges past ordinary sampled chain of thought on all three models, by 0.42 to 1.05 points.
> - **Where to be careful.** The mechanism evidence is correlational and narrow, three row averages in the results tables do not match their own cells, and one density formula is missing an exponent.

This analysis is based on arXiv version 4 (16 October 2025), which is still typeset as a preprint. The paper is listed as an ICLR 2026 poster.

## The promise of a soft token

A standard reasoning model thinks by writing. It computes a probability distribution over its vocabulary, picks one token, throws the rest of the distribution away, and reads that token back in. Everything the model was unsure about at that step is discarded.

**Soft Thinking** removes the pick. The whole distribution is turned into an input vector and fed to the next step. A nickname for this family is latent chain of thought, because the intermediate "words" are no longer words.

The attraction is easy to state. If the model is torn between continuing with "so" and continuing with "let", a soft token carries both. Several earlier papers argued that this lets a model run a latent search tree, exploring branches in parallel without paying for each one.

![Figure 1 from Wu et al.: soft tokens replace discrete tokens, and only the branches under the top-1 token keep growing](/imgs/blogs/llms-are-single-threaded-reasoners-demystifying-the-working-mechanism-of-soft-fig1.webp)

In the paper's summary picture, the left panel is the loop and the right panel is the claim: orange "active" tokens cluster under the top choice, and grey branches die one step later.

### How a distribution becomes an input

The problem to solve is that a transformer expects a vector of size $d$ at each position, not a list of probabilities. The analogy is mixing paint: if you have a palette of token colours, a soft token is the blend with proportions given by the probabilities.

Formally, the soft token is just the output distribution at step $t$:

$$
s_t = p = \mathrm{LLM}(x, y_{\lt t}) \in \Delta^{|V|-1}
$$

Here $x$ is the question, $y_{\lt t}$ is everything generated so far, $V$ is the vocabulary, and $\Delta^{|V|-1}$ is the probability simplex (all vectors of non-negative numbers that sum to one).

The input fed to the next step is the probability-weighted average of token embeddings:

$$
E(s_t) = \sum_{i=1}^{|V|} p_i \, e_i
$$

Each $e_i \in \mathbb{R}^d$ is the row of the embedding matrix $E$ for token $i$, and $p_i$ is that token's probability. The paper prints the summation index as $k$ while the summand uses $i$, a harmless typo. In practice the tail is cut with top-k or top-p truncation and the rest is renormalised.

![Four candidate tokens with probabilities, their embedding columns faded by weight, and the single mixed column that becomes the soft input](/imgs/blogs/llms-are-single-threaded-reasoners-demystifying-the-working-mechanism-of-soft-1.webp)

The picture above uses made-up numbers to show the operation. With weights 0.50, 0.30, 0.15 and 0.05, the mixed column is mostly the colour of "so", with the other three tinting it. The question the paper asks is what the network does with those tints.

When the top token of a soft token is the end-of-thinking marker, the model leaves soft mode and writes the final answer as ordinary discrete text. So Soft Thinking replaces only the reasoning trace.

## The first surprise: vanilla Soft Thinking is not better

Before any probing, the authors run the simple version. The models are three 32B reasoning models: DeepSeek-R1-Distill-Qwen-32B, QwQ-32B and Skywork-OR1-32B. The benchmarks are eight: AIME 2024 and 2025, MATH-500, AMC 2023, GPQA-Diamond, HumanEval, MBPP and LiveCodeBench.

Temperature is 0.6, top-p 0.95 and top-k 30, with at most 32,768 generated tokens. AIME and AMC are reported as an average over 32 runs, the rest as a single attempt per problem.

These are the printed averages from Table 1:

| Model | Greedy tokens | Sampled tokens | Vanilla soft |
|---|---|---|---|
| DeepSeek distill | 71.57 | 78.50 | 72.13 |
| QwQ | 82.64 | 82.35 | 80.06 |
| Skywork OR1 | 76.85 | 82.99 | 79.21 |

Vanilla soft loses to sampled tokens on all three. It sits close to greedy decoding on DeepSeek, below it on QwQ, and above it on Skywork.

One check changes a number here. Averaging the eight DeepSeek vanilla-soft cells gives 71.50, not the printed 72.13 (my computation). The corrected value is slightly below greedy instead of slightly above it. That does not hurt the paper's argument, and arguably helps it.

So the richer input buys nothing. The rest of the paper asks why.

## What the model does with a mixture

### The case study that suggested the idea

The authors print the top tokens at each step of one vanilla soft trace on a counting problem. A pattern stands out: the candidates at step $n+1$ are sensible continuations of the leading token at step $n$, and often nonsense after the runner-up. Their example is that "I" shows up as a candidate right after a step where "let" was an alternative, although "let I" is not English.

From this they state the hypothesis in the title. When a soft token goes in, generation is dominated by its majority component.

### Probe 1: swap the mixture for one of its parts

This is the main experiment, and it is a clean one. At a given soft step, run three forward passes that differ only in the last input:

1. The full soft token, giving next-token distribution $P_{st}$.
2. Only the highest-probability token, giving $P_1$.
3. Only the second-highest token, giving $P_2$.

The distance between outputs is Jensen-Shannon divergence, a symmetric and bounded cousin of KL divergence:

$$
\mathrm{JSD}(P, Q) = \tfrac{1}{2} \mathrm{KL}(P \,\|\, M) + \tfrac{1}{2} \mathrm{KL}(Q \,\|\, M), \qquad M = \tfrac{1}{2}(P + Q)
$$

$P$ and $Q$ are the two output distributions, $M$ is their midpoint, and $\mathrm{KL}(P \| M)$ is the Kullback-Leibler divergence from $M$ to $P$. With natural logarithms the value runs from 0 (identical) to $\ln 2 \approx 0.693$ (no shared support).

A tiny example: if $P$ puts everything on "I" and $Q$ puts everything on "me", the divergence is 0.693. If both put 0.9 on "I" and 0.1 on "have", it is 0.

A model that keeps both paths alive should give a $P_{st}$ somewhere between $P_1$ and $P_2$. A single-threaded model gives $P_{st} \approx P_1$.

![A number line from all weight on token so to all weight on token let, comparing a smooth fade between continuations with the schematic measured behaviour where one continuation dominates](/imgs/blogs/llms-are-single-threaded-reasoners-demystifying-the-working-mechanism-of-soft-2.webp)

The sketch is schematic: the paper does not sweep the mixture weight, so it does not tell us where, or how sharply, one continuation takes over.

The measurement uses about $10^6$ reasoning steps from QwQ-32B on AIME 2024 and 2025. Panel (a) below is the result.

![Figure 3 from Wu et al.: divergence against token entropy, logit-lens overlap by layer, and similarity to the greedy trace by prefix length](/imgs/blogs/llms-are-single-threaded-reasoners-demystifying-the-working-mechanism-of-soft-fig2.webp)

Read panel (a) with its colours. Red points compare the soft pass with the top-1 pass, and their mass is piled at zero divergence. Blue points compare it with the top-2 pass, and they concentrate near the ceiling of 0.693.

The same panel also shows the exceptions, which the text does not dwell on. As token entropy rises past roughly 0.3, red points spread upward, some all the way to the ceiling. Entropy measures how undecided the distribution is, so the mixture stops behaving like its leader in exactly the steps where a second path had a real chance. "Predominantly top-1" is supported. "Only top-1" is not.

There is also a built-in advantage for top-1 that the experiment does not remove. At low entropy the top token holds most of the weight, so the soft input is nearly its embedding and the two passes must agree. The informative region is where the weights are balanced. The paper does not report the divergence conditioned on, say, a top probability between 0.5 and 0.6.

### Probe 2: watch the two paths across layers

The second probe uses the **logit lens**. The problem it solves is that hidden states in the middle of a network are not readable. The trick is to push an intermediate state through the final normalisation and the output head early, as if the network stopped there, and read the top tokens. The analogy is opening the oven halfway through baking.

In symbols, with $h_\ell$ the hidden state after layer $\ell$ and $W_U$ the output (unembedding) matrix:

$$
q_\ell = \mathrm{softmax}\big(W_U \, \mathrm{norm}(h_\ell)\big)
$$

$q_\ell$ is the model's "best guess so far" at layer $\ell$.

The authors pick branching points where the top two tokens lead to clearly different continuations. They then set the weights by hand to 0.6 and 0.4, which is a good design: it fixes the balance that probe 1 left uncontrolled. For each layer they take the top 10 lens tokens of the soft pass and the top 5 of each single-token pass, and count the overlap.

Suppose at some layer the lens reads ten tokens from the soft pass, four of the five "so" tokens are among them, and one of the five "let" tokens is. The proportions are 0.8 for "so" and 0.2 for "let".

In panel (b), both overlaps rise in the first few layers, the second token reaching about 0.4. After that the first token's share climbs toward 0.95 or more while the second sinks to roughly 0.2. The authors read this as the forward pass acting as a pruner: both paths are considered early, then one is squeezed out.

Two cautions apply. The second curve does not go to zero, which the authors attribute to tokens shared between the two paths, and no random-token floor is shown to size that effect. And the logit lens is a readout through the final head, so it can miss information that early and middle layers hold in a different basis. It shows what is visible through the output vocabulary, not everything the state encodes.

### Probe 3: the greedy pitfall

If each step follows the leader, the leader of each step should chain into something close to the greedy trace. The authors take the top-1 token at every step of a vanilla soft run, and compare that sequence with the greedy-decoded trace using ROUGE-L, a score based on the longest common subsequence.

Panel (c) shows vanilla soft far closer to greedy than ordinary sampled tokens are. Reading off the plot, the similarity is about 0.94 against 0.67 over the first 32 tokens, falling to about 0.44 against 0.39 by 1,024 tokens. Both curves fall because any small difference compounds.

This is the step the authors call the **Greedy Pitfall**: a confident token dominates the next input, which produces another confident prediction along the same line, and alternatives never get a turn.

Part of this comparison is expected by construction. The soft sequence is made of argmax tokens, while the sampled sequence includes real random draws away from the argmax. So a gap would appear even if soft inputs carried some second-path information. The closing of the gap with length is the more interesting part, and the authors use it to argue that the extra information does eventually steer some traces elsewhere.

## Putting randomness back

If the mixture behaves like its largest entry, then a deterministic mixture can never leave the greedy path. The proposed fix, **Stochastic Soft Thinking**, is to perturb the soft token before feeding it, so that the largest entry is sometimes a different token.

The authors ask three things of the perturbed token $s_t'$: it must still be a probability distribution, it should be unbiased with respect to the original one, and it should stay soft instead of collapsing to one-hot.

### Option A: Dirichlet sampling

The Dirichlet distribution is a distribution over distributions. The analogy is breaking a stick into pieces, where the parameters say how long each piece tends to be.

$$
s_t' \sim \mathrm{Dir}(\gamma \, p)
$$

$p$ is the original distribution and $\gamma \gt 0$ is a scale (the results section calls the same knob $\alpha$, default 4.0, swept from 1.0 to 10.0). Large $\gamma$ keeps the sample close to $p$, so there is little randomness. Small $\gamma$ pushes samples into the corners, so they are random but nearly one-hot.

### Option B: Gumbel-Softmax

The Gumbel-max trick is a way to sample from a categorical distribution by adding noise to the log-probabilities and taking the largest. Gumbel-Softmax replaces "take the largest" with a softmax at temperature $\tau$:

$$
y_i = \frac{\exp\big((g_i + \log \pi_i)/\tau\big)}{\sum_{k=1}^{n} \exp\big((g_k + \log \pi_k)/\tau\big)}
$$

$\pi_i$ is the original probability of token $i$, $g_i$ is an independent draw from the Gumbel(0, 1) distribution, $n$ is the number of kept tokens, and $\tau$ is the temperature (default 0.5, swept from 0.3 to 0.9). Low $\tau$ sharpens $y$ toward one-hot, high $\tau$ flattens it.

Worked example with $\pi = (0.6, 0.4)$ and $\tau = 0.5$. Suppose the draws are $g_1 = 0.0$ and $g_2 = 1.0$. The noisy log-probabilities are $-0.51$ and $0.08$. Dividing by 0.5 and applying softmax gives about $(0.23, 0.77)$. The runner-up now leads, and a single-threaded model will follow it.

### The property that explains the results

Here is a reading the paper's theorem supports but does not spell out. Softmax preserves order, so the largest entry of $y$ is the largest entry of $g_i + \log \pi_i$. By the Gumbel-max theorem, that is an exact sample from $\pi$:

$$
\Pr\Big[\arg\max_i y_i = j\Big] = \pi_j \qquad \text{for every } \tau \gt 0
$$

Put that next to the single-thread finding. If the model mostly follows the top entry of its input, then Gumbel soft thinking is, to first order, **ordinary token sampling with a smudge**. The leader is drawn with the model's own odds, and $\tau$ only controls how much of the losers rides along.

Dirichlet noise does not have this property. I simulated 4 million draws for the two-token case (my computation, not in the paper):

| Scheme | Top entry is the 0.6 token | Some entry above 0.9 |
|---|---|---|
| Dirichlet, scale 0.3 | 60.3% | 74.9% |
| Dirichlet, scale 1 | 61.6% | 43.5% |
| Dirichlet, scale 4 (default) | 67.2% | 8.6% |
| Dirichlet, scale 10 | 74.6% | 0.8% |
| Gumbel, temperature 0.3 | 60.0% | 69.3% |
| Gumbel, temperature 0.5 (default) | 59.9% | 51.5% |
| Gumbel, temperature 0.9 | 60.0% | 25.6% |

![Line chart of how often the more likely token ends up on top: Dirichlet drifts upward with scale while Gumbel-Softmax stays at the model's own odds](/imgs/blogs/llms-are-single-threaded-reasoners-demystifying-the-working-mechanism-of-soft-3.webp)

At the default scale, Dirichlet noise picks the 0.6 token as leader about 67% of the time, which is a move back toward greedy. To remove that bias you must shrink the scale, and then samples become nearly one-hot. Gumbel separates the two knobs: the odds are fixed by construction, and temperature sets only softness.

That is a cleaner argument for Gumbel than the two the paper offers. The first is empirical. The second is Luce's choice axiom, which says the odds between two options should not depend on which other options exist. It is true of the Gumbel-max pick, but the continuous relaxation is not itself a choice, and nothing in the results tests the axiom.

### What the softness plots show

The authors measure softness as the normalised entropy of $s_t'$ and randomness as its Jensen-Shannon divergence from $\pi$.

![Figure 5 from Wu et al.: entropy against divergence for Dirichlet scales in the top row and Gumbel temperatures in the bottom row](/imgs/blogs/llms-are-single-threaded-reasoners-demystifying-the-working-mechanism-of-soft-fig3.webp)

The top row shows the Dirichlet trade-off: at scales 5 and 10 the cloud flattens toward zero divergence, so the noise has mostly gone. The bottom row keeps a wider spread of divergence as temperature rises.

Be careful with the stronger wording, that Gumbel consistently keeps high divergence. In every bottom panel the marginal density on the right still peaks near zero. That is expected, since most reasoning steps are so confident that any sensible noise returns the same token. The difference between the schemes lives in the tail.

## Results

Table 2 reports Stochastic Soft Thinking against the sampled-token baseline. Printed averages:

| Model | Sampled tokens | Vanilla soft | Dirichlet soft | Gumbel soft |
|---|---|---|---|---|
| DeepSeek distill | 78.50 | 72.13 | 78.36 | 79.55 |
| QwQ | 82.35 | 80.06 | 81.39 | 83.04 |
| Skywork OR1 | 82.99 | 79.21 | 83.12 | 83.41 |

Both kinds of noise recover most or all of the vanilla-soft deficit, which is the paper's most solid result. On DeepSeek the recovery exceeds 6 points with either scheme.

The margin over ordinary sampling is small: 1.05, 0.69 and 0.42 points. The paper also states that only Gumbel beats discrete token thinking. Its own table shows Dirichlet at 83.12 against 82.99 on Skywork, so that holds on two models out of three.

![Heatmap of Gumbel soft minus sampled tokens per model and benchmark, with two GPQA cells outlined](/imgs/blogs/llms-are-single-threaded-reasoners-demystifying-the-working-mechanism-of-soft-4.webp)

Cell by cell, Gumbel is ahead of sampling in 22 of 24 comparisons. The two losses are DeepSeek on AIME 2025 and QwQ on HumanEval. That consistency is more persuasive than any single margin.

### A consistency check on the averages

I recomputed every row average from its eight cells. Most match to rounding. Three do not:

| Row | Printed | Mean of printed cells |
|---|---|---|
| DeepSeek, vanilla soft | 72.13 | 71.50 |
| QwQ, Gumbel soft | 83.04 | 83.63 |
| Skywork, Gumbel soft | 83.41 | 84.62 |

Either the averages or some cells are wrong, and the paper gives no way to tell which. The two Gumbel rows both list exactly 67.67 on GPQA-Diamond, a gain of about 5 points over sampling and the largest in the grid. If the averages were right and the error sat in that cell, the Skywork value would be near 58, which is below sampling. That is one hypothesis, which is why the two cells are outlined above. It does not overturn the ranking, since the printed averages still favour Gumbel.

### Exploration and reinforcement learning

The last experiment measures **Pass@k**: the share of problems solved at least once in $k$ attempts. It estimates what a reward-based training loop could discover by sampling. It is run on MATH-500 with base Qwen2.5 models from 0.5B to 7B, not the reasoning models used elsewhere.

![Figure 6 from Wu et al.: Pass@k for discrete and stochastic soft sampling on four Qwen2.5 base models](/imgs/blogs/llms-are-single-threaded-reasoners-demystifying-the-working-mechanism-of-soft-fig4.webp)

Soft sits above discrete at every $k$ and size, and the gap is widest at 7B, roughly 72% against 52% at 32 attempts by my reading of the plot. One oddity deserves a note: the discrete 7B curve starts near 4% at one attempt, below the 1.5B and 3B models. The paper does not comment, and a weak discrete baseline at 7B would inflate that gap. The text also does not say which noise scheme or temperature these curves use.

The authors then argue that Gumbel-Softmax tokens suit policy-gradient training because, unlike deterministic latent states, they have a probability density, so a policy ratio is defined. The printed density is:

$$
p_{\pi,\tau}(y_1, \ldots, y_n) = \Gamma(n)\, \tau^{n-1} \left( \sum_{i=1}^{n} \frac{\pi_i}{y_i^{\tau}} \right) \prod_{i=1}^{n} \frac{\pi_i}{y_i^{\tau+1}}
$$

$\Gamma(n) = (n-1)!$ is the gamma function and $y$ is a point on the simplex. As printed this is wrong: the sum in brackets must be raised to the power $-n$. That is the standard Concrete or Gumbel-Softmax density. For $n = 2$ and $\tau = 0.5$, the corrected form integrates numerically to 1.00, while the printed form does not converge to anything near 1 (my check). Anyone implementing the policy ratio should use the textbook expression. No reinforcement learning run is reported, so the typo affects no number in the paper.

## Critique

### What is strong

- **The three-pass swap is the right first experiment.** It is cheap, causal about the input, and needs no trained probe that could learn the answer on its own, a failure mode covered in [this audit of a perfect probe](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta).
- **The 0.6 and 0.4 intervention** controls the confound that entropy introduces elsewhere.
- **A negative result comes first.** The paper shows that a popular method underperforms before proposing a repair.

### What is weak or missing

- **No weight sweep.** Running the mixture from 0.5/0.5 to 0.9/0.1 and plotting divergence to each parent would show whether the takeover is a sharp switch or a proportional lean. It is the single most useful missing experiment.
- **One model for the mechanism.** The divergence and similarity analyses are described for QwQ-32B. The claim in the title covers LLMs in general.
- **Scope of "single-threaded".** The tests cover how a next-token-trained transformer treats an averaged input embedding it never saw in pretraining. That is narrower than whether a model can hold two hypotheses in its hidden states at all.
- **Tuning and variance.** Temperature and scale were chosen from a sweep, and the paper does not say on which data. No error bars accompany margins below 1.1 points, on test sets as small as 30 problems.
- **No ablation of softness.** By the argmax property above, Gumbel soft is sampling plus a blend. Feeding the one-hot argmax of the same noisy vector would isolate what the blend contributes. The sampled-token baseline is close to this but runs through a different code path.

### What would change my mind

I would drop the single-thread reading if a controlled sweep at balanced weights showed $P_{st}$ sitting between $P_1$ and $P_2$ on a substantial share of branching steps, or if a causal test showed the second token's content being used several steps later. I would drop my "sampling with a smudge" reading if the one-hot ablation lost clearly to Gumbel soft across seeds, because that would mean the losers' share of the embedding does real work.

## What to take away

For anyone building on latent reasoning:

1. **A distribution in is not a superposition of thoughts.** Before assuming a continuous input buys parallelism, swap it for its largest component and measure the difference.
2. **Check what your noise does to the odds.** Two schemes that both look "random and soft" can differ in which token leads.
3. **Keep the scope honest.** The evidence is about training-free soft inputs in current transformers. The authors themselves suggest that real parallel reasoning may need multi-token prediction in pretraining or new architectures, since fine-tuning alone would be working against a strong inductive bias.

The open question is what a model trained on mixtures from the start would do. Latent reasoners such as CoConut do get trained on continuous states, and their behaviour is examined in [this study of probing and steering continuous thoughts](/blog/paper-reading/ai-interpretability/unlocking-the-black-box-of-latent-reasoning-an-interpretability-guided-approach). Those states are hidden vectors, though, not vocabulary mixtures, so neither result transfers directly to the other.

## References

- Junhong Wu, Jinliang Lu, Zixuan Ren, Gangqiang Hu, Zhi Wu, Dai Dai, Hua Wu. *LLMs are Single-threaded Reasoners: Demystifying the Working Mechanism of Soft Thinking.* ICLR 2026. arXiv version 4: https://arxiv.org/abs/2508.03440
- Conference listing: https://iclr.cc/virtual/2026/poster/10011037
- On this site: [Observable patterns are not explanations](/blog/paper-reading/ai-interpretability/observable-patterns-are-not-explanations-a-causal-geometric-analysis-of-latent-r)
- On this site: [Probing and steering continuous thoughts](/blog/paper-reading/ai-interpretability/unlocking-the-black-box-of-latent-reasoning-an-interpretability-guided-approach)
- On this site: [Linear probes detect task format, not reasoning mode](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta)
