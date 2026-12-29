---
title: "Attention Sinks as Catch, Tag, Release: How a Punctuation Token Writes a Label on Its Neighbours"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How attention sinks copy one value vector onto a block of tokens, what the NeurIPS 2025 probes on those copies show, and where the evidence stops short of the story."
category: "paper-reading"
subcategory: "AI Interpretability"
tags:
  - paper-reading
  - attention-sinks
  - mechanistic-interpretability
  - probing
  - transformers
  - massive-activations
  - query-key-normalization
  - neurips-2025
author: "Hiep Tran"
featured: true
readTime: 17
image: "/imgs/blogs/attention-sinks-a-catch-tag-release-mechanism-for-embeddings-fig1.webp"
excerpt: "Attention sinks are usually treated as a quirk to preserve or remove. This paper argues they are a labelling system: catch a run of tokens, stamp them with one direction, and let later layers read the stamp."
paper:
  title: "Attention Sinks: A 'Catch, Tag, Release' Mechanism for Embeddings"
  authors: "Stephen Zhang, Mustafa Khan, Vardan Papyan"
  venue: "NeurIPS 2025; arXiv 2025"
  url: "https://arxiv.org/abs/2502.00919"
---

> [!tldr]
> **Claim.** An attention sink is not only a place to dump attention. Every token that attends to it receives the same value vector (a *tag*), the tag is added to the residual stream, and deeper layers can group tokens by it.
>
> **Why it matters.** Sinks show up on punctuation and other low-content tokens, and compression methods have to decide whether to keep them. If they label segments, they carry state.
>
> **Most surprising result.** On a true/false city task, a probe built only from the sink-routed part of one head's output reaches 92.5% to 99.5%, while the rest of the same output sits near chance (Table 1 of the paper).
>
> **Where it is weak.** The clustering evidence is close to automatic once a sink exists, the downstream use of the tag is never ablated, and the probe heads were chosen for working.
>
> I read the arXiv version, 2502.00919v2 (dated 22 September 2025), which carries the NeurIPS 2025 footer.

## The problem: a token with nothing to say gets all the attention

Run a modern language model over a sentence and plot one attention head. Often you see a bright vertical stripe. A large share of the queries look at one key, and that key belongs to a token such as the first token, a period, or a comma.

The first-token stripe has a name, the *attention sink*, from the streaming-inference work that showed you must keep it in the KV cache. Our [post on StreamingLLM and attention sinks](/blog/paper-reading/large-language-model/streaming-llm-attention-sinks) covers that side. The stripes this paper cares about are the other ones, which appear later in the sequence and move with the prompt.

The paper lists three existing explanations and says why each struggles with the later stripes.

| Explanation | Idea | What it does not explain (per the paper) |
| --- | --- | --- |
| Implicit bias | Attention has no bias term, so a sink supplies one | Sinks that depend on the input |
| Switching a head off | A head with nothing to do parks its weight on one token | Why several sinks appear in one sequence |
| Preventing over-mixing | An anchor stops tokens blurring together | Again, why later and multiple sinks |

So the authors ask a different question. What if the sink's *value* is the point, not the fact that attention is wasted on it?

Their answer is an analogy from fisheries. A researcher catches a fish, clips a tracking tag to it, and releases it back into the stream, where it can be recognised later. Here the fish are tokens, the tag is a vector, and the stream is the residual stream.

![Figure 2 from Zhang, Khan and Papyan (2025): an attention pattern with two sinks in Phi-3 Medium, and token strips coloured by PCA at the head input, head output and a deeper layer](/imgs/blogs/attention-sinks-a-catch-tag-release-mechanism-for-embeddings-fig1.webp)

That figure is the whole argument in one view. Panel (a) is layer 3, head 6 of Phi-3 Medium, with two vertical stripes. The token strips show no grouping at the head input, two clear groups at the head output, and a matching grouping in the residual stream at layer 17.

## The mechanism in three steps

### Catch

One head, one sequence. Token $k$ has a value vector $v_k$, and token $t$ reads

$$z_t = \sum_{k \le t} A_{t,k}\, v_k .$$

Here $A_{t,k}$ is the softmax attention weight from query $t$ to key $k$, and $z_t$ is what the head writes for token $t$. The sum stops at $t$ because the attention is causal.

A sink is a key that keeps getting large weight. The paper uses the detector from Gu et al. (2024):

$$\alpha_t = \frac{1}{T - t + 1} \sum_{k=1}^{T} A_{k,t} > \epsilon, \qquad \epsilon = 0.2 .$$

$T$ is the prompt length, and $\alpha_t$ is the average weight that the tokens from position $t$ onward give to token $t$. Earlier tokens cannot see $t$, so their entries are zero and the division counts only the possible readers.

A worked micro-example. Say $T = 6$ and the token at position 3 receives weights 1.0, 0.7, 0.6 and 0.5 from positions 3 to 6. Then $\alpha_3 = 2.8 / 4 = 0.7$, which is well above ${0.2}$, so position 3 counts as a sink.

### Tag

Suppose token $t$ puts almost all of its weight on sink $s$. Then $z_t \approx v_s$. Every token caught by the same sink gets nearly the same vector written into it, whatever the token was before.

That vector $v_s$ is the **tag**. The paper defines it as the sink's row of the value matrix, $v_s \in \mathbb{R}^{d_{head}}$, where $d_{head}$ is the width of one head.

Two sinks give two tags. Tokens after the first sink get one, tokens after the second get another. Position in the text is converted into a direction in embedding space.

### Release

The head output is added back into the residual stream, so token $t$ now carries $e_t + z_t$, where $e_t$ is what it held before. Later layers can compare tokens by that shared component. The paper's evidence is that the PCA grouping seen at layer 3 is still visible at layer 17.

To colour those strips, the authors take the top two or three principal components of the head outputs, rescale the projections to the range 0 to 255, and use them as colour channels. It is a visual check, not a measurement. The appendix repeats it on many prompts, including one-shot, chain-of-thought and referential ones.

## How much of the head's output is the tag?

One picture from one head proves little, so the paper measures the effect on 170 prompts (collected by Gu et al.), truncated to 150 tokens, across Qwen 2.5, Phi, LLaMA-3 and Mistral models.

For one head, stack the $n$ tags into a matrix, run PCA, and let $UU^\top$ be the projection onto the subspace they span. With $A$ the attention matrix and $V$ the value matrix, so that $AV$ is the head output, the score is

$$\text{Variance Explained} = \frac{\lVert A V U U^\top \rVert_F}{\lVert A V \rVert_F} \le 1 .$$

$\lVert \cdot \rVert_F$ is the Frobenius norm, the square root of the sum of squared entries.

Two things are worth knowing before reading the numbers.

First, **the formula as written does not type-check.** The paper says $V_{tag}$ has shape $n \times d_{head}$ and takes the eigenvectors of $V_{tag} V_{tag}^\top$, which is $n \times n$. You cannot multiply a $T \times d_{head}$ output by an $n \times n$ projector. The intended object is surely the projector onto the row space of $V_{tag}$, built from the eigenvectors of $V_{tag}^\top V_{tag}$. That is my repair, not the paper's.

Second, **it is a ratio of norms, not a share of variance.** A share of variance squares both norms. A ratio of 0.3 means about 9% of the squared output lies in the tag subspace, and 0.7 means about 49% (both author-computed, by squaring).

![Two vector sketches showing a head output and its shadow on the tag direction, for norm ratios of 0.3 and 0.7, with squared shares of 0.09 and 0.49](/imgs/blogs/attention-sinks-a-catch-tag-release-mechanism-for-embeddings-3.webp)

The paper reports that one or two tags typically explain 20% to 40% by its measure, and in many cases up to 70%. Read in squared terms, the typical head has most of its output *outside* the tag span. That does not make the tags unimportant, since a small direction can matter a lot, but "most of the signal is tag" would be a misreading.

![Figure 3 from Zhang, Khan and Papyan (2025): violin plots of sink counts per head and box plots of the variance-explained score across the Qwen, Phi, LLaMA and Mistral families](/imgs/blogs/attention-sinks-a-catch-tag-release-mechanism-for-embeddings-fig2.webp)

The top row shows that the number of sinks per head is small, roughly one to two on average, with violins that stretch from zero to several. The bottom row shows wide whiskers in every model. The effect is common across families and very uneven across heads.

On the threshold, the appendix sweeps $\epsilon$ over twelve values from 0.03 to 0.4. Lower thresholds add sinks and raise the score, then saturate. The text promises a table of representative values, but the version I read contains only the curves.

## Does the tag mean anything?

Grouping is geometry. The stronger claim is that the tag holds information a later layer would want.

The test is the *cities* dataset from Marks and Tegmark (2024). Prompts look like "The city of Tokyo is in Japan. This statement is: TRUE." followed by a new statement with its label left blank. The probe reads the activation at the final period and predicts true or false.

The trick is a split of the head output by where the attention went:

$$z_t = \underbrace{\sum_{k:\, \alpha_k > \epsilon} A_{t,k} v_k}_{z_{tag}} + \underbrace{\sum_{k:\, \alpha_k \le \epsilon} A_{t,k} v_k}_{z_{no\,tag}} .$$

The first piece is everything that came through sinks, the second everything else. They add back exactly to $z_t$, so no information is created or removed.

For each piece the authors fit a **mass-mean probe**:

$$\theta(z) = \sigma\!\left( z^\top \Sigma^{-1} (\mu^{+} - \mu^{-}) \right) .$$

$\mu^{+}$ and $\mu^{-}$ are the class means over true and false prompts, $\Sigma$ is the within-class covariance, and $\sigma$ is the logistic function. In words: point from the false mean to the true mean, correct for the shape of the noise, and see which side a new activation falls on.

They use 400 prompts to build probes and 200 to validate, each balanced between true and false.

| Probe (truth task) | Qwen 2.5 3B | Qwen 2.5 7B | Qwen 2.5 14B | LLaMA-3 8B | LLaMA-3.1 8B |
| --- | --- | --- | --- | --- | --- |
| Tag part only | 98% | 94.5% | 99.5% | 99.0% | 92.5% |
| Non-tag part only | 50.0% | 50.0% | 50.5% | 56.5% | 50.0% |
| Full head output | 50.0% | 83.0% | 60% | 97.0% | 86.0% |

This is the most striking table in the paper. The tag piece beats the full output in every column, and the non-tag piece is at chance in four of five.

The authors read this as the tags holding a "denoised" copy of the truth direction. It is a fair reading, and the Qwen 3 appendix repeats the shape: 100% and 87.0% for the tag part against 56.0% and 82.0% for the full output, on the 8B and 14B models.

### Three things to hold against that table

**The heads were selected.** The text says specific heads are identified where $\theta_{tag}$ conveys true/false information. The other two probes are then measured on those same heads. A head picked because probe A works is not a neutral ground for probe B, and the paper reports no count of how many heads were searched.

**The formula has no threshold term.** As written, the probe is positive exactly when $z^\top \Sigma^{-1}(\mu^{+}-\mu^{-}) > 0$, with no offset between the classes. Exactly 50.0% on a balanced set is what you get when every prompt lands on the same side. So the full-output score of 50.0% on Qwen 3B may reflect a missing centring step more than missing information. I have not tested this.

**Look at which tokens the sinks are.** Appendix J counts them, and the answer is narrow. For four of the five models the sinks behind the probes are the first token (all 400 prompts) and the final period (roughly 250 to 360 prompts, read from the bar charts). For Qwen 2.5 7B they are a token in the fixed few-shot preamble and the country name.

This changes the interpretation. The first token and the preamble are identical in every prompt, and under causal attention their value vectors are therefore identical too. Their contribution to $z_{tag}$ can vary only through the scalar weight $A_{t,k}$. Much of the signal in $z_{tag}$ must then come from the other sink (the period itself, or the country) or from how much weight goes where. That is my inference from the appendix, not a claim the authors make. It does not break the decomposition, but "the tag" here is not one label stamped on the period by an earlier token.

The paper also runs a sentiment version on SST-2 sentences.

| Probe (sentiment) | Qwen 2.5 3B | Qwen 2.5 7B | Qwen 2.5 14B | LLaMA-3 8B | LLaMA-3.1 8B |
| --- | --- | --- | --- | --- | --- |
| Tag part only | 88.5% | 90.0% | 94.0% | 87.5% | 86.5% |
| Non-tag part only | 84.0% | 53.0% | 53.5% | 81.5% | 64.0% |
| Full head output | 86.5% | 80.0% | 90.5% | 88.0% | 83.0% |

The pattern is much softer. The non-tag part reaches 84.0% and 81.5% in two models, and on LLaMA-3 8B the full output edges out the tag part. The honest summary is "tags carry semantic information, sometimes more cleanly than the whole", not "the information lives only in the tags".

## Reasoning-distilled models and QK normalisation

The next two sections extend the measurement to two settings.

### Distillation

DeepSeek distilled R1 into LLaMA 3.1 8B and Qwen 2.5 14B, so each student can be compared with its base.

![Figure 5 from Zhang, Khan and Papyan (2025): layer by head heatmaps of the variance-explained score before and after reasoning distillation, with average sink counts](/imgs/blogs/attention-sinks-a-catch-tag-release-mechanism-for-embeddings-fig3.webp)

| Model | Average sinks, base | Average sinks, distilled | Change (author-computed) |
| --- | --- | --- | --- |
| LLaMA 3.1 8B | 1.993 | 2.025 | +1.6% |
| Qwen 2.5 14B | 1.125 | 2.196 | +95% |

The abstract says reasoning models run the mechanism across more heads and with more variance explained. For Qwen the change is large. For LLaMA the sink count barely moves, and the case rests on the heatmaps, which look darker but come with no summary statistic.

The appendix also lists the most frequent sink tokens over 200 prompts of 1,024 tokens. The base Qwen list is function words and punctuation. The distilled list is tokens such as "THE", "The", "Doctor", "SP", "MON" and "CAP", each counted tens of thousands of times against a few thousand for the base model's top words.

The authors suggest these mark structure useful for reasoning. I would be careful: the list looks like it could come from a few script-like documents with speaker labels in capitals. The appendix does not break the counts down by document, and the authors themselves say no causal link to reasoning is established.

### Query-key normalisation

One story for why sinks form is *massive activations*, a few very large entries that produce large inner products. Our [post on systematic outliers](/blog/paper-reading/ai-interpretability/systematic-outliers-in-large-language-models) goes through that literature. QK normalisation rescales queries and keys before the dot product, so it should weaken that route.

![Figure 6 from Zhang, Khan and Papyan (2025): average number of sinks per head for models with and without query-key normalisation](/imgs/blogs/attention-sinks-a-catch-tag-release-mechanism-for-embeddings-fig4.webp)

It does not remove the sinks. Models with QK normalisation show average sink counts in the same range as models without it, roughly one to two per head on the plot.

That is a useful negative result, with a limit. The two groups are different model families, trained on different data, so this is not a controlled ablation. It shows that QK normalisation is compatible with many sinks, not that it has no effect on them.

## A toy model where the mechanism is provably enough

The last part builds the smallest task that needs catch, tag and release. The input is a list of numbers with a `[SEP]` marker at a random position. The output should be the average of the numbers *after* the marker.

Each number $x_i$ is embedded as $(x_i, -1)$. The marker is embedded as $(s_{num}, -s_{tag})$. The first coordinate holds content, the second is reserved for the tag.

Two layers of attention-only transformer do the work. The theorem gives explicit weights: $s_{num} = 0$, a first-layer value matrix that keeps only the negated tag coordinate, a second-layer query-key product $\begin{pmatrix} 0 & b \\ 0 & d \end{pmatrix}$ with $d > 0$, and a second-layer value vector that reads only the number. As $s_{tag} \to \infty$,

$$f_\theta(x) \longrightarrow \frac{1}{T - t} \sum_{i=t+1}^{T} x_i ,$$

where $t$ is the position of the marker.

### Walking one example through

Take the sequence 2, `[SEP]`, 1, 3 with $s_{tag} = 20$, $b = 0$ and $d = 1$. The target is the average of 1 and 3, which is 2. I computed the values below by running the construction in plain Python (author-computed).

![Worked example grid: token vectors before and after the first attention layer, the second-layer attention weights, and a prediction of 1.99 against a true average of 2](/imgs/blogs/attention-sinks-a-catch-tag-release-mechanism-for-embeddings-1.webp)

1. **Catch.** For the tokens after the marker, the marker's inner product is about 20, far above the others. Their attention goes to `[SEP]`.
2. **Tag.** The marker's value is $(0, 20)$, so those tokens receive 20 in the second coordinate. After adding the embedding they hold about $(1, 19)$ and $(3, 19)$.
3. **Release.** The last token's query is matched against every token's tag coordinate. Tagged tokens score about $19 \times 19 = 361$, untagged ones score 0. Attention splits evenly over the tagged pair, and the output is 1.99.

A nice detail falls out. The marker attends to itself, receives $+20$, and that cancels its own $-20$. The marker ends at $(0, 0)$, so it does not get averaged in.

### The limit is doing real work

The theorem is a limit statement, and the finite behaviour is rougher than the clean picture suggests. I swept $s_{tag}$ for two inputs.

![Line chart of the toy network output against tag strength for two inputs, one reaching its target near 14 and the other only near 20](/imgs/blogs/attention-sinks-a-catch-tag-release-mechanism-for-embeddings-2.webp)

With small numbers (1, `[SEP]`, 0.5, 1.5) the output is within 0.01 of the target once $s_{tag}$ reaches 14. With slightly larger ones (2, `[SEP]`, 1, 3) it reads 1.00 at $s_{tag} = 10$, half the right answer, and only recovers near 20 (all author-computed).

The reason is in the first layer. A token $x_i$ scores itself $x_i^2 + 1$ and scores the marker about $s_{tag}$. For the 3 in the second input, ${3}^2 + 1 = 10$, so at $s_{tag} = 10$ it splits its attention between itself and the marker, receives a half-strength tag, and is then ignored. The required tag strength grows with the *square* of the largest input. The paper states the limit for any fixed input, which is correct, but never discusses this scaling.

One typo in the proof: the last line of Appendix E.2 sums from $i = 1$ to $T$ instead of from $t+1$. The theorem statement is the right one.

### Does training find it?

The authors train on sequences of length 16 (16,384 in total, half for training) for 50 epochs with AdamW at learning rate 5e-2.

![Figure 7 from Zhang, Khan and Papyan (2025): trained toy model showing the sink on the separator, the tagged second coordinate and second-layer attention restricted to tagged tokens](/imgs/blogs/attention-sinks-a-catch-tag-release-mechanism-for-embeddings-fig5.webp)

The plotted run shows all three signatures. But the limitations section is candid about reliability:

| Initial $s_{tag}$ | Runs with $R^2 > 0.95$ |
| --- | --- |
| 10 | 4 of 10 |
| 6 | 3 of 10 |
| 1 | 0 of 10 |

So training can find this solution, mostly when it starts close to it. The theorem shows the mechanism is *sufficient*. The authors say plainly that it is not shown to be *necessary*, and that training is not proven to converge to it.

## What is strong, what is weak

**Strong.** The idea is simple, testable and useful. It gives a concrete reason for later-position sinks, which the older explanations handled badly. The decomposition into sink-routed and other attention is exact and cheap, so anyone can rerun it on their own heads. The visual evidence spans many models and prompt types.

**Weak.** Four gaps matter to me.

| Gap | Why it matters | What would close it |
| --- | --- | --- |
| Clustering at the head output is near-automatic | If weight goes to a sink, the output *is* the sink's value | A baseline with random or non-sink keys |
| Release is shown by co-clustering only | Two sinks split the text into segments, so position alone could produce the grouping | Remove the tag direction downstream and measure the loss |
| Probe heads were selected on the tag probe | The comparison with other probes is tilted | Report every head, or select on held-out data |
| Sink tokens in the probes are structural | "Tag" mixes a constant vector with self-attention at the period | Split $z_{tag}$ by which sink contributed |

The paper's discussion section goes further than its experiments. It suggests uses in activation steering, jailbreak detection, compression, and as an explanation for representation collapse with depth. These are reasonable hypotheses, none tested here.

**What would change my mind.** I would accept the full "release" claim if subtracting the tag subspace from the residual stream, at one layer, measurably broke a later behaviour that depends on segment membership, while removing a random subspace of the same size did not. If nothing downstream changed, I would read the tags as a by-product of where the attention went.

## What to take away if you work on these models

- **When you compress or prune**, treat sink value vectors as possibly load-bearing. The paper hypothesises a low-rank tag subspace worth preserving; it does not measure the cost of losing it.
- **When you probe**, try splitting a head's output by sink and non-sink keys before concluding a head has no signal. It costs one mask.
- **When you read an attention map**, a stripe is not proof a head is idle. Look at what the sink's value vector is writing.
- **When you quote the numbers**, remember the score is a norm ratio.

A companion line of work asks what sinks do to mixing itself. Our post on [sink versus diagonal patterns](/blog/paper-reading/ai-interpretability/sink-vs-diagonal-patterns-as-mechanisms-for-attention-switch-and-oversmoothing) compares the two ways a head can switch itself off, which is a useful counterweight to reading every stripe as a tag.

## References

- Stephen Zhang, Mustafa Khan, Vardan Papyan. "Attention Sinks: A 'Catch, Tag, Release' Mechanism for Embeddings." NeurIPS 2025. [arXiv:2502.00919](https://arxiv.org/abs/2502.00919)
- Xiangming Gu et al. "When Attention Sink Emerges in Language Models: An Empirical View." 2024. [arXiv:2410.10781](https://arxiv.org/abs/2410.10781)
- Samuel Marks and Max Tegmark. The cities dataset and mass-mean probing used here (2024).
- On this site: [StreamingLLM and attention sinks](/blog/paper-reading/large-language-model/streaming-llm-attention-sinks), [systematic outliers in large language models](/blog/paper-reading/ai-interpretability/systematic-outliers-in-large-language-models), and [sink versus diagonal patterns](/blog/paper-reading/ai-interpretability/sink-vs-diagonal-patterns-as-mechanisms-for-attention-switch-and-oversmoothing).
