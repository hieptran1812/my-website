---
title: "Finding long-context attention heads from weights alone with frequency kernels"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How an ICML 2026 paper scores attention heads for long-context ability by reading only the query and key weights, what the ablations show, and where the evidence is thin."
tags: ["paper-reading", "ai-interpretability", "mechanistic-interpretability", "attention-heads", "rope", "long-context", "retrieval-heads", "induction-heads", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Revealing Long-context Potential of Attention Heads via Frequency Kernels"
  authors: "Senyu Han, Yilu Cao, Kai Yu, Lu Chen"
  venue: "ICML 2026 (PMLR 306)"
  url: "https://proceedings.mlr.press/v306/han26e.html"
---

> [!tldr]
> - **Claim.** A model's long-context attention heads can be spotted without running it. Split each head's query-key product into one small matrix per rotary (RoPE) frequency, then look at where the energy sits.
> - **The score.** Heads that put energy into slow frequencies, and into only a few of them, get a high Long-context Potential Score (LPS).
> - **Strongest evidence.** Zeroing the 10 top-scoring heads of Llama-3.2-3B-Instruct drops RULER at 128K from 65.78 to 11.13. Zeroing 10 random heads leaves it at 66.49.
> - **Weakest evidence.** Boosting the picked heads' slow frequencies gives gains of at most about two points over the untouched model, and GSM8K falls in all three models.
> - **Version read.** The PMLR camera-ready PDF, 11 pages with no appendix.

## Why find heads without running the model

A language model with several hundred attention heads does not spread its long-range lookup evenly across them. Earlier work found that a small set of **retrieval heads** does much of the job of fetching a fact from far back. **Induction heads**, which find an earlier copy of the current token, matter too.

The usual way to find them is behavioural. You build a long prompt, hide a fact in it (the needle-in-a-haystack test, or NIAH), run the model, and record which heads attend to the fact. That works, but long forward passes are expensive and the answer depends on the prompts you chose.

This paper asks a different question. Can the weights alone tell you which heads are built for distance?

Think of judging a radio before switching it on. You cannot know which station it will play, but you can inspect the circuit and see which frequency band it was wired to receive. The authors inspect the query and key matrices in the same spirit.

![Figure 1 from Han et al. (2026): a head's query-key product split into per-frequency kernels, and the two kernel properties linked to long-context performance](/imgs/blogs/revealing-long-context-potential-of-attention-heads-via-frequency-kernels-fig1.webp)

The left half of the paper's first figure is the algebra, which the next two sections unpack. The right half is the claim: some heads concentrate energy in slow frequencies, a few frequencies dominate, and amplifying them helps.

## RoPE as a set of clocks

Rotary position embedding (RoPE) is how most current open models tell an attention head where tokens are. It cuts a head's vector into pairs of numbers and rotates each pair by an angle proportional to the token's position.

Picture each pair as a clock hand. Some hands spin quickly and complete a turn every few tokens. Others barely move over a hundred thousand tokens. A head that stores its information on slow hands sees a token 30,000 positions back in nearly the same way as a token 300 positions back.

For a head of dimension $d_h$ there are $d = d_h/2$ pairs. Pair number $f$ rotates at angular speed

$$
\omega_f = \text{base}^{-f/d}, \qquad \theta_f(n) = \omega_f \, n,
$$

where $\text{base}$ is a large constant, $n$ is a distance in tokens and $\theta_f(n)$ is the angle. A larger $f$ means a slower clock. The rotation itself is the usual two-by-two matrix:

$$
R_f(n) = \begin{bmatrix} \cos\theta_f(n) & -\sin\theta_f(n) \\ \sin\theta_f(n) & \cos\theta_f(n) \end{bmatrix}.
$$

To get a feel for the scales, I computed the wavelength $2\pi/\omega_f$ for $d = 64$ and a base of 500,000. The base is my assumption from common Llama 3 configurations. The paper does not state it, and it ignores any extra frequency rescaling a given checkpoint applies.

![Wavelength of each rotary frequency pair against its index on a log scale, with the paper's analysis distance of 32,768 tokens marked](/imgs/blogs/revealing-long-context-potential-of-attention-heads-via-frequency-kernels-1.webp)

The spread is enormous. Pair 0 repeats every 6 tokens, pair 32 every 4,400 or so, and pair 63 every 2.6 million. Over a context of 32,768 tokens, the fastest pairs have wrapped thousands of times and the slowest have hardly turned. By the same formula, pairs 42 to 63, or 22 of the 64, do not complete even one turn within that distance.

## Technique 1: frequency kernels

**The problem.** The attention score between two tokens mixes all frequency pairs together. You cannot ask how much of a head's behaviour comes from slow pairs until you separate them.

**The mechanism.** Take query position $i$ and key position $j$, with hidden states $x_i, x_j \in \mathbb{R}^h$ written as row vectors. The query is $x_i W_Q R(i)$ and the key is $x_j W_K R(j)$, where $W_Q, W_K \in \mathbb{R}^{h \times d_h}$ are the head's weights and $R(n)$ stacks the $d$ small rotations along its diagonal.

Rotations compose, so only the distance $n = i - j$ survives in their product. Writing the block-diagonal product pair by pair gives

$$
x_i W_Q R(i) R(j)^\top W_K^\top x_j^\top = x_i \left( \sum_{f=1}^{d} q_f^\top R_f(i-j)\, k_f \right) x_j^\top .
$$

Here $q_f$ and $k_f$ are the $2 \times h$ slices of $W_Q^\top$ and $W_K^\top$ that feed pair $f$. Each term in the sum is a **frequency kernel**:

$$
K_f(n) = q_f^\top R_f(n)\, k_f \in \mathbb{R}^{h \times h}.
$$

A kernel here is just a matrix that says how strongly a query feature and a key feature match. $K_f(n)$ is the part of that match table carried by clock $f$ at distance $n$. It has rank at most 2, and the head's full kernel $K(n)$ is the sum over $f$. Everything needed to build it is in the checkpoint.

One small slip is worth knowing if you implement this. The paper's equation (4) writes $R(i-j)^\top$ in its middle line and $R_f(i-j)$ without the transpose in the last line. With the definitions above, $R(i)R(j)^\top = R(i-j)$. The authors also fix $n = -32768$ for all analysis, a sign that depends on which token you subtract from which, so check the convention against the released code.

The authors report that the energy of each kernel hardly changes with the angle, which is why one fixed distance is enough. My own expansion shows why this can hold. The squared Frobenius norm is $\mathrm{tr}(R_f^\top G_q R_f G_k)$, with $G_q = q_f q_f^\top$ and $G_k = k_f k_f^\top$. If either two-by-two Gram matrix is close to a multiple of the identity, the angle cancels.

## Technique 2: where the energy sits

**The problem.** Each head now has 64 matrices. You need a few numbers that summarise them.

**The mechanism.** Measure each kernel's squared Frobenius norm, meaning the sum of its squared entries, and turn the 64 values into shares:

$$
p_f = \frac{\lVert K_f(n) \rVert_F^2}{\sum_{i=1}^{d} \lVert K_i(n) \rVert_F^2}.
$$

Now $p_f$ is the fraction of the head's kernel energy on clock $f$. The shares sum to one. The first summary is the share-weighted average index, rescaled by $d$:

$$
s_{\text{dist}} = \sum_{f=1}^{d} \frac{f \, p_f}{d}.
$$

A head with everything on the fastest pair scores $1/d$. A head with everything on the slowest scores 1. A head with an even spread sits just above one half.

The paper's heatmap shows this for all 24 heads in layer 14 of Llama-3.2-3B-Instruct.

![Figure 2a from Han et al. (2026): normalised frequency-kernel energy for every head in layer 14 of Llama-3.2-3B-Instruct, with the selected heads outlined in red](/imgs/blogs/revealing-long-context-potential-of-attention-heads-via-frequency-kernels-fig2.webp)

Read it left to right as fast to slow. The outlined rows are bright towards the right, while many other rows carry a flatter or more mid-band pattern. The paper highlights heads L14H1, L14H2 and L14H22, where L14H2 means layer 14, head 2.

## Technique 3: an effective rank over frequencies

**The problem.** A head can lean slow on average while still spreading itself thinly over many clocks. The authors argue that a long-context head should be selective, responding to a narrow set of features.

**The mechanism.** Effective rank is a smooth count of how many components matter. It is the exponential of the entropy of the shares:

$$
\mathrm{eRank}(K(n)) = \exp\left( -\sum_{f=1}^{d} p_f \log p_f \right), \qquad s_{\text{eRank}} = 1 - \frac{\mathrm{eRank}(K(n))}{d}.
$$

If all energy sits on one clock, eRank is 1. If it is spread evenly over 64 clocks, eRank is 64 and the score is 0.

Note what this is and is not. Effective rank is usually computed from the singular values of a matrix. Here it is computed from per-frequency energies, so it counts active frequencies, not independent directions of $K(n)$. If several $q_f$ slices pointed the same way, the matrix would have low rank while this number stayed high.

![Figure 2b from Han et al. (2026): sorted frequency-kernel energies for each head in layer 14, with effective ranks annotated](/imgs/blogs/revealing-long-context-potential-of-attention-heads-via-frequency-kernels-fig3.webp)

The sorted curves separate the red heads from the grey ones mostly by height: they carry far more raw energy. Raw height does not enter either score, because both use normalised shares. The annotated effective ranks do enter.

| Head | eRank (paper) | $s_{\text{eRank}} = 1 - \text{eRank}/64$ (author-computed) |
| --- | --- | --- |
| L14H22 (highlighted) | 29.75 | 0.535 |
| L14H2 (highlighted) | 34.14 | 0.467 |
| L14H1 (highlighted) | 34.15 | 0.466 |
| L14H16 | 43.74 | 0.317 |
| L14H4 | 57.51 | 0.101 |

Even the selected heads use about 30 effective frequencies out of 64. "Low rank" here is relative to other heads in the layer, not small in absolute terms.

## Technique 4: the Long-context Potential Score

The two summaries are multiplied as a weighted geometric mean:

$$
s_{\text{LPS}} = s_{\text{dist}}^{\alpha} \; s_{\text{eRank}}^{(1-\alpha)}, \qquad \alpha = 0.4 .
$$

A product means a head needs both properties. A head with a perfectly flat spectrum has $s_{\text{eRank}} = 0$, so its LPS is zero however slow its average is.

Here is a toy with four frequency pairs, computed by me. Head A has shares (0.05, 0.05, 0.20, 0.70), listed fast to slow. Its $s_{\text{dist}}$ is 0.8875, its eRank is 2.39, so $s_{\text{eRank}}$ is 0.40, and its LPS is 0.55. Head C has the same shares reversed in position, (0.70, 0.20, 0.05, 0.05), and scores 0.39. A flat head scores 0.

![Three toy heads with four frequency pairs each, showing energy shares, effective counts and resulting scores](/imgs/blogs/revealing-long-context-potential-of-attention-heads-via-frequency-kernels-2.webp)

The toy also shows a limitation of the design. The fast-heavy head C still earns 70% of head A's score, because concentration alone is rewarded with the larger exponent, 0.6. A head that is sharply selective on fast clocks is not obviously a long-context head.

Ranking every head in a model this way takes matrix arithmetic only. The paper says the procedure finishes within seconds, though it reports no timings.

## Check 1: do the picked heads matter?

The authors zero the contribution of the top-LPS heads to the residual stream and compare against zeroing the same number of random heads. RULER is a long-context benchmark with 4K to 128K token inputs. Selected rows from their Table 1:

| Model and intervention | RULER 4K | RULER 32K | RULER 128K | GSM8K |
| --- | --- | --- | --- | --- |
| Llama-3.2-3B-Instruct, untouched | 92.79 | 79.47 | 65.78 | 76.95 |
| minus 10 random heads | 93.64 | 79.05 | 66.49 | 76.35 |
| minus 10 top LPS heads | 66.81 | 30.17 | 11.13 | 69.83 |
| Llama-3.1-8B-Instruct, untouched | 96.18 | 85.50 | 75.81 | 84.15 |
| minus 20 random heads | 95.56 | 84.98 | 74.70 | 78.77 |
| minus 20 top LPS heads | 50.18 | 23.74 | 7.93 | 76.95 |
| Qwen3-4B, untouched | 95.08 | 86.85 | 66.30 | 42.15 |
| minus 20 random heads | 94.09 | 83.36 | 61.54 | 41.02 |
| minus 20 top LPS heads | 28.50 | 14.79 | 7.61 | 40.18 |

This is a large and clean effect. Ten heads is about 1.5% of the 3B model, and 20 heads is about 2% of the 8B model. Their removal destroys long-context retrieval, while random removals of equal size barely register.

Two details temper the reading. First, the collapse starts at 4K: Qwen3-4B falls from 95.08 to 28.50 on inputs that are not very long. These heads look important for in-context lookup at any length, not only for extreme distance.

Second, the paper says general tasks are mostly unaffected except GSM8K on the Llama models. For the 3B model that holds up: 69.83 against 76.35 for random removal. For the 8B model, random removal already costs 5.38 points (84.15 to 78.77), so only 1.82 of the 7.20-point drop is specific to the picked heads.

The NIAH heatmaps in the paper's Figure 3 tell the same story, with masked models failing more as inputs grow longer.

## Check 2: do they match behavioural retrieval heads?

The authors then compare their static list with the retrieval score of Wu et al. (2025), which is measured by running the model. For this comparison they use a variant called the retrieval potential score, defined two sections below.

| Top share of heads | Llama-3.2-3B overlap | Qwen3-4B overlap |
| --- | --- | --- |
| 1% | 3 heads, 50.0% | 6 heads, 54.6% |
| 2% | 5 heads, 38.5% | 12 heads, 52.2% |
| 5% | 14 heads, 42.4% | 24 heads, 42.1% |
| 10% | 38 heads, 58.2% | 57 heads, 49.6% |

Two random lists covering the top 1% would share about 1% of their entries, so 50% is far above chance. It also means half of the behavioural retrieval heads are missed, and the paper says so.

One number does not reconcile. Llama-3.2-3B has 672 heads, so 10% is 67 heads, and 38 of 67 is 56.7%, not the 58.2% printed. The other rows match to within rounding. The conclusion does not change.

## What the picked heads do

Running the model on a 32K NIAH prompt, the authors find two behaviours among high-LPS heads. Their examples are L14H2 (ranked fifth) and L8H8 (ranked second). The hidden sentence says that the best thing to do in Vancouver is watching sea at some spot.

![Figure 4 from Han et al. (2026): attention of a retrieval head and an induction head for a relevant query, after ablating the induction head, and for an irrelevant query](/imgs/blogs/revealing-long-context-potential-of-attention-heads-via-frequency-kernels-fig4.webp)

The model has just written "Vancouver is". The retrieval head L14H2 puts 0.50 of its attention on "watching", which is the word to predict next. The induction head L8H8 puts 0.42 on the earlier "is", which matches the current token.

Then they average out L8H8's attention pattern so it can no longer match identical tokens. The attention of L14H2 on "watching" falls from 0.50 to 0.006. The later head depends on the earlier one, a two-step circuit in the classic induction style.

With an irrelevant question, L14H2 goes quiet and parks a little attention on the first token (BOS, beginning of sequence). This is one prompt and one pair of heads, so treat it as an illustration of the mechanism, not a statistic. For more on that resting behaviour, see [the StreamingLLM paper on attention sinks](/blog/paper-reading/large-language-model/streaming-llm-attention-sinks).

The result also sits well next to work arguing that [RoPE heads retrieve by content better than they count positions](/blog/paper-reading/ai-interpretability/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l). A head living on slow clocks has little positional resolution, so it has to select by content.

## Which frequencies carry the needle

Because the score is a sum of kernels, the pre-softmax attention can be split by frequency. The authors plot each clock's contribution to the needle token and to BOS.

![Figure 5b from Han et al. (2026): per-frequency contribution of head L14H2 to the needle, BOS and random tokens at four distances](/imgs/blogs/revealing-long-context-potential-of-attention-heads-via-frequency-kernels-fig5.webp)

Three bands appear. Fast clocks contribute almost nothing. In the slow band, many clocks push the needle score up, and the curves for distances from 12.8K to 51.2K look similar, which is the distance insensitivity the theory wanted.

The slowest clocks, roughly indices 48 to 63, behave differently. Their contribution to the needle swings widely and is often matched by random tokens, while their contribution to BOS is small but steadily positive. The authors read these as a "BOS extractor", consistent with low frequencies feeding attention sinks.

So the useful band is slow but not slowest. Note that $s_{\text{dist}}$ rewards energy more the slower it gets, all the way to index 63. The score and this observation pull in slightly different directions.

## Technique 5: removing induction heads with a symmetry score

**The problem.** LPS picks up both head types, and the authors found that editing induction heads does not help performance. They want retrieval heads only.

**The mechanism.** An induction head matches a token against itself, so its kernel should score a vector highly against that same vector. The authors measure how much of the kernel is symmetric:

$$
s_{\text{sym}} = \left| \frac{\lVert K_{\text{sym}} \rVert_F^2}{\lVert K \rVert_F^2} - 0.5 \right|, \qquad K_{\text{sym}} = \frac{K + K^\top}{2},
$$

$$
s_{\text{RPS}} = s_{\text{LPS}} - \beta \, s_{\text{sym}}, \qquad \beta = 0.5 .
$$

The paper reports $s_{\text{sym}}$ near 0 for retrieval heads and up to about 0.3 for induction heads. In the second case the penalty is 0.15, so a head with LPS 0.55 would drop to an RPS of 0.40.

Expanding the norm shows what is being measured: $s_{\text{sym}} = |\mathrm{tr}(K^2)| / (2 \lVert K \rVert_F^2)$. A purely antisymmetric kernel also scores 0.5, the maximum, even though it gives exactly zero response when a vector is matched against itself. The absolute value therefore penalises a case that cannot be an identical-token matcher. This is my observation; the paper does not discuss it, and such kernels may be rare in practice.

## Technique 6: amplifying the slow frequencies

**The idea.** If slow-band kernels push attention toward the needle, turn them up. For each frequency the authors multiply the query slice $q_f$ by a factor $c_f$, which multiplies that kernel's energy by $c_f^2$. A factor of 1.2 adds 44% energy; a factor of 0.2 removes 96%.

The factors are not derived from the score. They are hand-drawn piecewise-linear schedules, one per model, shaped by looking at the spectra.

![Figure 6 from Han et al. (2026): amplification factor against frequency index for Llama-3.2-3B-Instruct and Qwen3-4B, above each model's kernel energy strip](/imgs/blogs/revealing-long-context-potential-of-attention-heads-via-frequency-kernels-fig6.webp)

For Llama-3.2-3B the factor rises from 0.8 at the fast end to 1.0 at index 40, peaks at 1.2 at index 48, and returns to 1.0 by index 56. It deliberately leaves the slowest, sink-like clocks alone.

The Qwen3-4B schedule is quite different. It dips to 0.2 at index 32 and peaks at 1.4 at index 56, inside the band that Llama's schedule avoided. No schedule is shown for Llama-3.1-8B.

Here is what the edit does, as differences from the untouched model that I computed from the paper's Table 3.

![Change in RULER and GSM8K scores after amplifying the picked heads, for three models](/imgs/blogs/revealing-long-context-potential-of-attention-heads-via-frequency-kernels-3.webp)

Across the three models and six RULER lengths, 15 of 18 cells go up, two go down and one is unchanged. The mean change over the six lengths is about 0.13 points for the 3B model, 0.73 for the 8B model and 0.81 for Qwen3-4B. All three lose on GSM8K, and Qwen3-4B loses 2.71 points on ARC-Challenge.

The random-head control matters here. On Qwen3-4B at 128K, boosting random heads drops the score to 61.11 while boosting picked heads raises it to 68.41. On Llama-3.1-8B at 128K, random heads score 76.45 and picked heads 76.20. On Llama-3.2-3B at 128K, the picked heads land at 64.66, below the untouched 65.78.

The paper calls these significant improvements. With no seeds, confidence intervals or repeated random draws, I read them as small gains that are probably real for some model and length pairs, and not yet established in general.

A labelling problem also needs a note. The text says amplification uses the top **RPS** heads, and Figure 7 is described the same way, but the rows of Table 3 are labelled top **LPS** heads. Readers cannot tell from the paper which list produced those numbers.

## What is strong, what is weak

**Strong.** The decomposition is exact algebra, not a probe trained on data, and it is cheap. The masking result is large, consistent across three models and controlled against random removal. Splitting attention by frequency gives a testable account of why slow clocks help and why the slowest feed the sink.

**Weak.**

- **No component ablation.** There is no run with $s_{\text{dist}}$ alone or $s_{\text{eRank}}$ alone, so we cannot tell whether both properties are needed. There is no sweep over $\alpha$ or $\beta$ either.
- **No simple static baselines.** Total kernel energy is an obvious rival, since the highlighted curves sit visibly higher. So is the dimension-utility method of Chiang and Yogatama (2025), which the paper cites but does not compare against.
- **Thin controls.** One random draw per model, with no matching by layer or weight norm. Random heads include many early-layer heads that may matter little.
- **Narrow scope.** Three instruction-tuned RoPE models between 3B and 8B. The analysis assumes no bias terms in the query or key projections.
- **Behaviour from one prompt.** The induction-to-retrieval circuit is shown on a single NIAH example.

**What would change my mind.** I would accept that LPS specifically captures long-context ability if, against random heads matched by layer and kernel norm, it beat both a total-energy ranking and each of its two components alone in the masking test. I would accept the amplification method if one schedule rule, fixed before evaluation, gained on held-out models across several random draws without losing GSM8K.

## Where this fits for interpretability work

The practical takeaway is a triage tool. If you want to study long-range lookup in a new RoPE checkpoint, you can rank heads in minutes, then spend forward passes on the top few dozen. That is a reasonable first cut even though it misses around half of the behavioural retrieval heads.

It complements behavioural methods such as [causal head gating](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in), which needs data and inference but measures what a head actually does on a task. For the serving side of long inputs, including RoPE rescaling, see [long-context inference](/blog/machine-learning/inference-engineering/long-context-inference-rope-scaling-sinks-and-the-prefill-cost-curve). Any rescaling of the frequency base changes which pairs count as slow, so I would recompute the ranking after such a change.

## References

- Senyu Han, Yilu Cao, Kai Yu, Lu Chen. "Revealing Long-context Potential of Attention Heads via Frequency Kernels." ICML 2026, PMLR 306. [proceedings.mlr.press/v306/han26e.html](https://proceedings.mlr.press/v306/han26e.html). Conference page: [icml.cc/virtual/2026/poster/65465](https://icml.cc/virtual/2026/poster/65465).
- Code released by the authors: [github.com/OpenDFM/long-context-heads](https://github.com/OpenDFM/long-context-heads).
- Related on this site: [Attention sinks and StreamingLLM](/blog/paper-reading/large-language-model/streaming-llm-attention-sinks), [positional versus symbolic attention heads](/blog/paper-reading/ai-interpretability/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l), [causal head gating](/blog/paper-reading/ai-interpretability/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in).
