---
title: "Hard-Wiring the Induction Head: What a Built-In Copy Operator Buys a Small Language Model"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How a 12M-parameter attention-free model that looks up earlier copies of the current token learns faster on 10M words, what its interventions show, and where the released code differs from the paper."
tags: ["paper-reading", "induction-heads", "mechanistic-interpretability", "efficient-architectures", "babylm", "data-efficiency", "emnlp-2026", "in-context-learning", "language-models"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Hard-Wiring the Induction Head: The Surprising Effectiveness of Copy Mechanisms in Data-Efficient Language Modelling"
  authors: "Josh Taylor"
  venue: "BabyLM Workshop at EMNLP 2026"
  url: "https://aclanthology.org/2026.babylm-main.3/"
---

> [!tldr]
> - **The idea:** interpretability work found that transformers grow "induction heads" that complete `[A][B] ... [A]` with `[B]`. This paper builds the lookup into the architecture instead of waiting for training to discover it.
> - **The model:** three layers, 12.3M parameters, no attention. A dynamic convolution mixes neighbours, a fixed exact-token index reaches back, and a learned scorer ranks what the index finds.
> - **The headline:** at about 10M "words seen" it sits at perplexity 57 against 78 for a parameter-matched attention model. At the full budget attention wins, 31.9 against 34.3.
> - **The evidence it is used:** corrupting or deleting the looked-up position hurts the prediction, and unrelated positions matter much less.
> - **What to watch:** the released code averages over candidates where the paper says it does not, and the training curve's "words" axis counts tokens.

This is a reading of the version in the ACL Anthology, all nine pages. I also read parts of the [authors' repository](https://github.com/joshua-taylor/conv-induction-babylm) at commit `c2d5407`, because a few questions could only be settled there. Numbers I derived or read off a plot are labelled as such.

![The model in three panels: a dynamic convolution over a short window, an induction operator that links the current token to earlier occurrences, and one layer stacked three times](/imgs/blogs/hard-wiring-the-induction-head-the-surprising-effectiveness-of-copy-mechanisms-i-fig1.webp)

*Figure 2 from Taylor (2026). Panel A is the local mixer, panel B the look-back, panel C one layer. The rest of this post unpacks each.*

## The problem: a useful circuit that arrives late

A language model often needs to reuse something it read earlier. If a story says "Mr Dursley" once, the next "Mr" should make "Dursley" much more likely.

An **induction head** is the known transformer circuit for this job. Given a pattern `[A][B] ... [A]`, it finds the earlier `[A]` and predicts `[B]`. Elhage et al. (2021) identified it, and Olsson et al. (2022) showed it appears abruptly partway through training, only after the model has read a lot of text.

That timing is the problem. In the BabyLM challenge's Strict-Small track the model gets about 10 million words, a child-sized budget. A circuit that needs heaps of data to form may never form properly.

The circuit also needs two layers. One layer attaches to each token a record of what preceded it, and a later layer uses that record to copy forward. On this blog, [a theory paper on two-layer transformers](/blog/paper-reading/ai-interpretability/what-one-cannot-two-can-two-layer-transformers-provably-represent-induction-head) proves why one layer cannot do it, and [another on data diversity](/blog/paper-reading/ai-interpretability/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in) studies when training picks the induction algorithm over a shortcut. The paper asks why every model should have to rediscover it.

Cheaper mixers already exist. Linear attention and state-space models such as [Mamba](/blog/paper-reading/large-language-model/mamba-selective-state-spaces) squeeze the past into a fixed-size state, which makes recalling one specific earlier token hard. So this design goes the other way: it stores no summary and keeps an exact index of where each token appeared.

## Contributions

The paper claims an attention-free, sub-quadratic architecture and better data efficiency than a parameter-matched attention model. It backs this with interventions on the operator, a speed and memory comparison, a list of failed designs, and a proposal for hybrid models.

## Method

Each of the three layers applies three blocks in order, each with a residual connection: dynamic convolution, induction operator, gated feed-forward. The model has width 384, a vocabulary of 8,000 byte-level subword units learned from the training text, and a sequence length of 256.

### The induction operator: an index lookup plus a learned ranker

**The problem it solves.** Attention learns where to look from scratch. Early in training its weights are close to uniform, so nothing useful gets copied.

**The analogy.** Think of a textbook's index: you look up a word, get a short list of pages, and only then decide which page you want.

**The mechanism.** For the token at position $t$, the operator collects the most recent earlier positions holding the *same token*, up to five of them. It compares the context around the current position with the context around each candidate. Then it brings forward what came *after* the matching candidates.

![A row of word cells where the last "girl" looks back to two earlier "girl" positions, scores them, and mixes the words that followed each into the prediction](/imgs/blogs/hard-wiring-the-induction-head-the-surprising-effectiveness-of-copy-mechanisms-i-1.webp)

*Redrawn worked example with scores I made up. The index finds the matches for free. Only the scoring is learned.*

The lookup itself has no parameters, so it works on the first training step. Matches are found by sorting token ids, which costs $O(T \log T)$ for $T$ positions, with no $T \times T$ matrix.

**The math.** The paper states no equations, so the formalisation below is mine, written from the paper's description and checked against the released `modeling_induction.py`. Let $x_t$ be the token id at position $t$ and $h_t \in \mathbb{R}^{d}$ its normalised hidden state, with $d = 384$. The candidate set is

$$
\mathcal{C}_t = \text{the } M \text{ largest } j \text{ with } x_j = x_t \text{ and } j + 1 \lt t, \qquad M = 5.
$$

Each of $H = 4$ heads forms a query $q_t = W_Q h_t$ and, for each candidate, a key $k_j = W_K h_j$. It also has a learned sink key $k_\varnothing$, which lets the head abstain. With head width $d_h = d / H = 96$, the weights are

$$
\alpha_{t,j} = \frac{\exp\!\left(q_t^\top k_j / \sqrt{d_h}\right)}{\sum_{i \in \mathcal{C}_t \cup \{\varnothing\}} \exp\!\left(q_t^\top k_i / \sqrt{d_h}\right)}.
$$

The output mixes the *values at the next position*, $v_{j+1} = W_V h_{j+1}$, plus a learned sink value $v_\varnothing$:

$$
o_t = W_O \,\Big\Vert_{\text{heads}} \Big( \sum_{j \in \mathcal{C}_t} \alpha_{t,j}\, v_{j+1} + \alpha_{t,\varnothing}\, v_\varnothing \Big).
$$

The symbol $\Vert$ means concatenation across heads. Keys come from the matching position $j$, values from the position after it. That one-step offset is the induction head.

**A tiny worked example.** Take two candidates and the sink, with scaled scores $\ln 7$, $\ln 2$ and $0$. The softmax gives weights ${0.7}$, ${0.2}$ and ${0.1}$. The output is then ${0.7}$ of the value after the recent match, ${0.2}$ of the value after the older one, and ${0.1}$ of "nothing to copy".

Here is the core in PyTorch-shaped pseudocode, condensed from the released module.

```python
# cand: (B, T, M) earlier positions with the same token id, -1 if none
nxt = cand + 1
ok = (cand >= 0) & (nxt < t_index)            # continuation must be in the past
q = W_q(h)                                    # (B, T, H, dh)
k = W_k(gather(h, cand))                      # (B, T, M, H, dh)
v = W_v(gather(h, nxt))                       # value = what came NEXT
score = dot(q, k) / sqrt(dh)
score = score.masked_fill(~ok, -inf)
weight = softmax(cat([score, sink_score]), dim=candidates)
out = W_o(sum(weight * cat([v, sink_value])))
```

**When it fails.** The index matches token identity only. A synonym, a plural, or a different subword split of the same word returns no candidate. It also keeps just the five most recent matches, so a very frequent token like "the" sees only its last few uses.

### Where the paper and the code disagree

The paper says the token after the best-ranked candidate is copied forward, "without averaging over candidates". The released module does a softmax over all candidates and the sink, then takes a weighted sum, separately per head. That is averaging.

The values are also learned projections $W_V h_{j+1}$, not raw token identities. Figure 9 of the paper calls its arc weights "attention mass", which fits the code, not the prose.

So a fair description is **attention restricted to at most five exact-match positions, reading one step to the right**. That is still a sharp and useful constraint. It is just less exotic than "a hard copy with a learned ranker".

A second, smaller mismatch: the Background section says the model uses rotary position embeddings, while Appendix B says learned position embeddings up to 512. The code uses learned ones.

### The dynamic convolution: writing the neighbourhood onto each token

**The problem it solves.** The operator looks up identical tokens. It cannot, by itself, tell two occurrences of "girl" apart. Something has to write local context into each position first.

**The analogy.** It is like pencilling a margin note on each page before you index it.

**The mechanism.** A small network predicts, from each token, the weights of three short filters. Each filter has kernel size 3, with dilations 1, 2 and 4, so the combined reach is about 15 tokens. The outputs are gated and added back.

**The math.** For a filter with dilation $\delta$, my reading of the code is

$$
c_t = \sum_{m=0}^{2} w_{t,m} \odot h_{t - m\delta}, \qquad \sum_{m=0}^{2} w_{t,m} = 1,
$$

where $w_{t,m}$ are softmax weights predicted from position $t$'s own state, shared within 16 channel groups, and $\odot$ is element-wise multiplication. Each result passes a sigmoid gate and is added to the running state before the next dilation. The weights depend on the content, which is what "dynamic" means here.

**The link to the operator.** The paper probes what the copied representation contains. A linear read-out recovers the source token about ${98}$ percent of the time, and the word to its *left* ${76}$ percent of the time with the convolution on against ${16}$ percent with it off.

![Two panels showing what travels along a long-range link: with the convolution on, the copied package carries the source identity and its left neighbour, and with it off the neighbour is mostly lost](/imgs/blogs/hard-wiring-the-induction-head-the-surprising-effectiveness-of-copy-mechanisms-i-2.webp)

*Redrawn from the Section 5.3 probe numbers. The convolution writes local context, and the operator carries it across any distance.*

That is the nicest result in the paper for me: one mixer makes the package, the other ships it.

### Stacking: how two hops come out of two layers

**The problem it solves.** One lookup only re-surfaces what sat next to a cue. Many questions need a chain: the captain owns the boat, and later the boat is called the Maria. Linking captain to Maria passes through "boat".

**The mechanism.** Layer one lets each position absorb what followed its earlier twin. Layer two can then copy that enriched state. The second hop rides on the first.

**The math.** Write $\operatorname{next}(u)$ for the token that followed the earlier occurrence of $u$. One layer gives the query access to $\operatorname{next}(x_t)$. Two layers give access to

$$
\operatorname{next}\big(\operatorname{next}(x_t)\big),
$$

because the representation copied in layer two already contains what layer one added to it.

**The test.** The paper builds a synthetic task whose answer is reachable only in two steps. A one-layer model handles single lookups perfectly but answers the chain with the intermediate token. Two layers solve both, matching the known two-layer requirement for induction circuits.

![Two token lanes comparing one layer, which stops at the intermediate token, with two layers, which follow the chain to the correct final token](/imgs/blogs/hard-wiring-the-induction-head-the-surprising-effectiveness-of-copy-mechanisms-i-3.webp)

*Redrawn mechanism sketch of the two-step test. The intermediate answer is exactly what a single lookup can reach.*

**When it fails.** The task is synthetic. The author says it shows the mechanism *can* chain, not that natural text requires chaining.

### The rest of the recipe

The third block is a standard SwiGLU feed-forward layer with inner width 1,536. Training runs 12,000 steps at batch 32, which is $12{,}000 \times 32 \times 256 \approx 98$ million tokens (my arithmetic, matching the paper's figure). The paper calls that about six passes over the corpus, inside the challenge's ten-pass limit.

Matrices use the Muon optimiser and everything else AdamW, and the checkpoint is selected on a BLiMP proxy, a grammar test described below.

I also added up the released module's shapes: feed-forward ${5.3}$ million, tied embeddings ${3.1}$ million, convolution and mixer ${3.7}$ million, positions ${0.2}$ million. That matches the paper's ${12.3}$ million.

## Experiments and results

### Data efficiency

The baseline is the same model with the operator swapped for causal multi-head self-attention. It keeps the convolution, the feed-forward block and the learned positions. In the released script the attention module even has the same projection and sink shapes, so parameter parity is exact.

The quality measure is validation **perplexity**, the exponential of the average surprise per token:

$$
\mathrm{PPL} = \exp\!\Big( -\frac{1}{N} \sum_{n=1}^{N} \log p_\theta(x_n \mid x_{\lt n}) \Big).
$$

Lower is better. A perplexity of 34 means the model is as uncertain as if it were choosing among about 34 equally likely tokens.

![Two line charts over training: perplexity starts much lower for the induction model and ends slightly higher, while copying accuracy is high for induction and near zero for attention](/imgs/blogs/hard-wiring-the-induction-head-the-surprising-effectiveness-of-copy-mechanisms-i-fig2.webp)

*Figure 3 from Taylor (2026). Left: validation perplexity. Right: accuracy on repeated random sequences.*

The copy probe on the right is the sharpest picture. It repeats a random sequence and asks the model to predict the second half. The induction model scores around one half from the first checkpoint, while attention crawls from zero to about ${0.05}$.

Here are the values I read off the plot, so treat the last digit as approximate.

| Checkpoint | PPL, induction | PPL, attention | Copy, induction | Copy, attention |
| --- | --- | --- | --- | --- |
| first (about 10M) | 57 | 78 | 0.53 | 0.00 |
| second (about 25M) | 42 | 42 | 0.58 | 0.01 |
| third (about 49M) | 37 | 35 | 0.48 | 0.04 |
| last (about 98M) | 35 | 32 | 0.43 | 0.05 |

Two things differ from the prose.

First, the text and caption say attention closes the gap only after roughly ten times as much data. On the plot the curves already meet at the second checkpoint, about ${2.5}$ times the first, and attention is ahead by the third. The advantage is real, but it looks shorter-lived than described.

Second, the axis says "words seen", yet the released plotting script computes `step * batch_size * seq_len`, which counts **tokens**. The last point near $10^8$ matches the 98 million tokens of training, not 98 million words. So "10M words" at the first point is about 10M tokens, which is fewer words.

The induction model's copy score also drifts down, from a peak near ${0.58}$ to ${0.43}$. The paper does not discuss it. My guess, untested, is that as the ranker and feed-forward layers learn English, they stop trusting matches inside random gibberish.

At the full budget, Table 1 reports 34.3 for induction and 31.9 for attention, over three seeds with spread about 0.5. That is about seven percent worse, and well outside the spread.

One reproducibility note. The script for this head-to-head, as committed, uses plain AdamW and two seeds, not the Muon recipe and three seeds. Its docstring says to plug Muon in for the production setup, so the paper's numbers may come from a modified run that I cannot see.

### Which parts carry the weight

The author deletes one block at a time, retrains, and measures the rise in perplexity.

![Bar chart of validation perplexity when each block is deleted: removing the convolution hurts most, then the induction operator, then the feed-forward block](/imgs/blogs/hard-wiring-the-induction-head-the-surprising-effectiveness-of-copy-mechanisms-i-4.webp)

*Redrawn from Figure 4 and Section 5.2 of the paper.*

| Model | Perplexity | Increase |
| --- | --- | --- |
| full | 34.3 | |
| without feed-forward | 39 | +4.5 |
| without induction operator | 51 | +16.5 |
| without dynamic convolution | 87 | +52.5 |

The totals are rounded in the text, so they differ from the printed increases by about 0.2.

The feed-forward block holds the most parameters and matters least. But deleting a block also deletes its parameters, so this is not a fixed-size comparison, as the paper's limitations section says. The released ablation script also uses a single seed.

### Is the operator used as intended?

Here a **link** means one use of the operator: a connection from a position to the earlier occurrence it reads from.

**Corrupting the source.** For each prediction, the author replaces the representation at the looked-up position with an uninformative average. As a control, he corrupts an unrelated position the same distance back.

![Grouped bars per layer showing a much larger drop in log-probability when the copy source is corrupted than when an unrelated position is corrupted](/imgs/blogs/hard-wiring-the-induction-head-the-surprising-effectiveness-of-copy-mechanisms-i-fig3.webp)

*Figure 5 from Taylor (2026). Drop in log-probability of the copied token, by layer, over more than two thousand cases.*

Reading the bars, the source costs about ${0.4}$, ${0.9}$ and ${1.2}$ nats at layers 0, 1 and 2. The control costs about ${0.05}$, ${0.26}$ and ${0.2}$. The control is smaller but not zero, so "almost nothing" is generous at the later layers.

A nat is the natural unit of log-probability. If a corruption costs $\Delta$ nats, then

$$
p_{\text{after}} = p_{\text{before}} \cdot e^{-\Delta}.
$$

At $\Delta = 1.2$ the copied token keeps only about ${30}$ percent of its probability.

**Cutting the link.** Next, the strongest candidate is deleted from the candidate list, leaving everything else intact. The drop is about three nats across two hundred cases, a factor of about twenty.

On cases where an unused candidate with a different continuation existed, deleting that one cost essentially nothing, while deleting the real link cost about four nats. The author notes this paired subset is small.

Two details from the released script narrow the claim. It picks links that reach at least 48 tokens back, and it measures the log-probability of the *copied* token, not of the token that actually came next. The paper says "correct token". The result shows the copy depends on the link, which is slightly weaker than showing that accuracy does.

**How much is free.** A rule with no learning, "copy whatever followed the most recent match", gets 23 percent of these predictions right. The trained model reaches 31 percent. So most of the copying ability comes from the index, and learning adds a refinement. In the released script this is measured on training-split text.

![The strongest learned links on a sample sentence with one row of arcs per layer, darker arcs landing on repeated content words](/imgs/blogs/hard-wiring-the-induction-head-the-surprising-effectiveness-of-copy-mechanisms-i-fig5.webp)

*Figure 9 from Taylor (2026): the operator's strongest links, one row per layer. Thicker, darker arcs carry more weight.*

The arcs land on repeated words such as "old", "boat", "girl" and "river". The paper also finds that 40 to 57 percent of tokens have already appeared within the 256-token window, highest in code, though a repeated token is often just "the".

### Public benchmark

The official BabyLM pipeline gives the table below. Higher is better. The GPT-2 entries are 124M-parameter transformers, about ten times larger.

| Model | BLiMP | BLiMP Sup. | EWoK | Entity tracking | COMPS | GLUE |
| --- | --- | --- | --- | --- | --- | --- |
| Ours, 12M, no attention | 65.7 | 55.5 | 51.6 | 27.6 | 50.7 | 61.8 |
| GPT-2 (strict-small) | 63.1 | 57.3 | n/a | 21.1 | 51.8 | 63.8 |
| GPT-2 (10M baseline) | 66.4 | 57.1 | 49.9 | 13.9 | n/a | 55.9 |
| GPT-BERT (causal) | 71.7 | 63.2 | 49.5 | 34.6 | n/a | 65.1 |
| GPT-BERT (mntp) | 71.3 | 63.3 | 49.9 | 40.0 | n/a | 65.7 |

BLiMP asks whether the model prefers a grammatical sentence over a minimally different ungrammatical one, so chance is 50. The new model sits between the two GPT-2 entries on BLiMP and beats both on entity tracking, the task closest to what copying provides. GPT-BERT stays clearly ahead on both.

### Speed and memory

The chart pair below compares two three-layer stacks that differ only in the mixer, on one NVIDIA T4 at batch size 4 in half precision. At 256 tokens attention is about ${1.8}$ times faster. The two cross near 1,000 tokens, and at 8,192 the induction stack is about three times faster.

![Arc diagram of the strongest look-back links on a sample sentence, one row per layer, concentrated on repeated words](/imgs/blogs/hard-wiring-the-induction-head-the-surprising-effectiveness-of-copy-mechanisms-i-fig4.webp)

*Figure 8 from Taylor (2026). Left: forward-pass latency. Right: peak memory.*

| Context length | Latency advantage | Peak memory, induction | Peak memory, attention |
| --- | --- | --- | --- |
| 256 | attention 1.8x faster | 0.10 GB | not stated |
| 2,048 | induction 1.3x faster | not stated | not stated |
| 4,096 | induction 1.8x faster | not stated | not stated |
| 8,192 | induction 3.1x faster | 1.14 GB | 10.43 GB |
| 16,384 | attention out of memory | 2.20 GB | out of memory |

The cost model behind this, in my notation, is

$$
\text{attention} = O(T^2 d), \qquad \text{induction} = O(T \log T + T M d).
$$

The memory curve deserves a caveat. The paper says attention ran through PyTorch's fused Flash kernel, and the point of FlashAttention is memory that grows *linearly* with length. Yet the attention curve goes from under 3 GB at 4,096 to 10.43 GB at 8,192, close to quadratic growth.

That suggests a materialised attention matrix. I did not find a benchmark script for this section in the repository, so I cannot check. I would not quote the "9 times smaller" figure until someone confirms which kernel ran.

The speed result also has a scope limit the author states openly. These are forward passes only, and the model was never trained beyond 256 tokens, where attention is the faster option.

## What did not work

Compressed-state mixers trained stably but plateaued where exact retrieval mattered. A key-value memory held in one vector collapsed into the linear attention it was meant to beat. Choosing candidates by frequency or recency alone failed on context-dependent grammar such as subject-verb agreement, and fixed convolution filters lost to content-dependent ones.

## Critique

### What is genuinely strong

The paper takes an interpretability finding and uses it as a design rule. That is rare and worth more of: most circuit work ends at description, such as [studies of whether circuits stay stable across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale).

Building the mechanism in also makes it inspectable: you can sever a link and watch the prediction move. A learned head has to be found first, as [a reverse-engineering of Mamba's fact recall](/blog/paper-reading/ai-interpretability/on-the-recall-scaling-laws-in-mamba-a-theoretical-and-mechanistic-study-via) had to. The baseline is also well controlled.

### What is weak or unstated

The problems are the ones flagged above. The operator's description does not match the code, the data-efficiency horizon is overstated, the axis counts tokens, and the memory curve is hard to square with a memory-efficient kernel. The released script also draws the curves from one seed, as intermediate snapshots of a single training schedule.

### What is missing

The obvious ablation is **attention with the same hard restriction but no offset**, or full attention with an induction-shaped bias added. Without it we cannot tell whether the win comes from exact-match restriction, from the built-in one-step shift, or from both.

A transformer with a plain cache or pointer-style copy head is also missing, as are several data budgets trained separately to completion.

**What would change my mind.** If attention, given the same five-position restriction without the next-token shift, matched the induction model at 10M tokens, I would say the benefit is sparsity, not induction. If separately trained runs at 25M tokens and above still favoured the induction model, I would accept that the advantage lasts longer than the current curve suggests.

## What I would build with this

These are my extrapolations, not claims in the paper.

1. **A hybrid stack.** Interleave one induction layer with attention layers and check whether the early gain survives while the final gap closes. The author proposes this too.
2. **A copy channel for code.** Identifiers are exact strings and code repeats the most, which is the friendliest case for this index.
3. **A probe for emergence.** Add the operator to a transformer and see whether learned induction heads still form, and where.

The takeaway I keep is narrow: when data is scarce, a mechanism you can write down may be worth giving to the model for free.

## References

- Josh Taylor, [Hard-Wiring the Induction Head: The Surprising Effectiveness of Copy Mechanisms in Data-Efficient Language Modelling](https://aclanthology.org/2026.babylm-main.3/), BabyLM Workshop at EMNLP 2026.
- Code: [joshua-taylor/conv-induction-babylm](https://github.com/joshua-taylor/conv-induction-babylm), read at commit `c2d5407`.
- Olsson et al., [In-context learning and induction heads](https://arxiv.org/abs/2209.11895), 2022.
- Wu et al., [Pay less attention with lightweight and dynamic convolutions](https://arxiv.org/abs/1901.10430), ICLR 2019.
- Related on this blog: [two layers and induction heads](/blog/paper-reading/ai-interpretability/what-one-cannot-two-can-two-layer-transformers-provably-represent-induction-head), [data diversity and induction heads](/blog/paper-reading/ai-interpretability/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in), [Mamba](/blog/paper-reading/large-language-model/mamba-selective-state-spaces).
