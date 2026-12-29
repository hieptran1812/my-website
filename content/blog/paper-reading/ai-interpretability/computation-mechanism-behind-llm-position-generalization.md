---
title: "Computation Mechanism Behind LLM Position Generalization: Attention Logits Add Position and Meaning"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Han and Ji show that a RoPE attention logit is roughly a positional term plus a semantic term, which few slow, heavy rotary dimensions make possible, and what that buys for shuffled text and long-context tricks."
tags: ["paper-reading", "position-generalization", "rope", "attention-logits", "disentanglement", "length-generalization", "lm-infinite", "mechanistic-interpretability", "llama", "acl-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/computation-mechanism-behind-llm-position-generalization-fig3.webp"
excerpt: "Take one attention head, swap the real token distance for a fake one, and the logit table turns into a column pattern plus a row pattern. Han and Ji show this additive split holds with about 0.95 correlation in trained Llama models, trace it to a few slow rotary dimensions, and use it to explain why shuffled words and long-context hacks barely hurt."
paper:
  title: "Computation Mechanism Behind LLM Position Generalization"
  authors: "Chi Han, Heng Ji"
  venue: "ACL 2025 (Long Papers), pages 19408 to 19424"
  url: "https://aclanthology.org/2025.acl-long.953/"
---

> [!tldr]
> **Claim.** Inside a RoPE attention head, the logit between a query at position $i$ and a key at position $j$ behaves like $f(q, i-j) + g(q, k)$: one term that depends on distance, one term that depends on content, simply added. A fit of this form explains attention logits with a correlation of about 0.95 in trained Llama models.
>
> **Why it matters.** If position and meaning add instead of multiply, then nudging a token's position barely changes how much attention it gets for its content. That is a concrete mechanism for two phenomena: models read text with shuffled words, and length tricks like LM-Infinite work without retraining.
>
> **Most surprising result.** RoPE could encode almost any tangled function of distance and content. A randomly initialised model shows essentially no additive structure (correlation 0.028). The split is learned, and it comes from a handful of slow-rotating dimension pairs whose key vectors are large, nearly constant, and pointed almost opposite the query.
>
> **Where it is thin.** The evidence is mostly one model family, the proof assumes the very pattern it explains, and a couple of reported numbers do not match the paper's own table.

I read the ACL Anthology version of the paper (the venue PDF). Every number below comes from that PDF unless I mark it as author-computed.

## The puzzle: why does word order matter so little?

You can read "Tihs sneetnce is sitll raedalbe" without effort. Psycholinguists call that the transposed letter effect, and the paper opens with the observation that LLMs show a cousin of it. Shuffle a few words, and perplexity barely moves. Run a model far past its training length with a technique like LM-Infinite or InfLLM, and it keeps producing fluent text.

The authors call this family of behaviours **position generalization**. The question they ask is mechanistic: what is it about self-attention, as trained, that makes position such a forgiving signal?

The answer they give is short enough to state upfront. Attention logits are close to a sum of two separate pieces. One piece knows only how far apart two tokens are. The other knows only what the key token is (given the query). Since the pieces add, a small error in position changes the distance term a little and leaves the content term untouched.

Before the mechanism, a quick refresher on the operator itself, because the whole argument lives inside one formula.

## Self-attention, written so position is visible

For the current token at position $i$, a causal attention head mixes the value vectors of all earlier tokens. The paper writes the weights as a function of three things: the query $q_i$, the key $k_j$, and the relative position $i-j$.

$$
o_i \;=\; \sum_{j \le i} \frac{\exp w(q_i, k_j, i-j)}{\sum_{j' \le i} \exp w(q_i, k_{j'}, i-j')}\, v_j
$$

Here $o_i$ is the output vector, $v_j$ is the value vector of token $j$, and $w(\cdot)$ is the **logit**, the raw score before softmax. Everything in this paper is a statement about the shape of $w$.

With RoPE, the default in Llama and most modern open models, the query and key are split into $d/2$ two-dimensional pairs. Pair $r$ is rotated by an angle $(i-j)\theta_r$, where $\theta_r$ is that pair's angular speed. Low-index pairs spin fast; high-index pairs spin slowly. The logit is the sum, over pairs, of a dot product between a rotated key pair and a query pair.

One property of softmax matters later: adding the same constant to every logit in a row does not change the weights. Any piece of $w$ that depends only on the query is therefore invisible to the model.

## Step one: a three-axis fit of the logit map

Take one head and one document of length $n$. Lay out the logits as a matrix $W$ with $W_{i,j} = w(q_i, k_j, i-j)$, lower-triangular because of the causal mask. Look at it and three kinds of stripes show up.

| Axis | What is constant along it | What it would capture |
| --- | --- | --- |
| Diagonal | the distance $i-j$ | a positional pattern |
| Column | the key token $j$ | how attractive key $j$ is |
| Row | the query token $i$ | a per-query offset |

The authors fit the simplest model that has exactly those three stripe types, solved as ridge regression over the lower triangle:

$$
W_{i,j} \;\approx\; a_{i-j} + b_i + c_j
$$

Each of $a$, $b$, $c$ is just a one-dimensional array of length $n$. The array $a$ is indexed by distance, $b$ by query position, $c$ by key position. There are no interaction terms at all. A footnote is careful to say this is not a low-rank approximation: low rank would cover the full square and has no diagonal component.

![Figure 2 from Han and Ji (2025): an original logit map, the three decomposition axes, the three fitted linear components, and the reconstruction](/imgs/blogs/computation-mechanism-behind-llm-position-generalization-fig2.webp)

The reconstruction in panel (d) looks strikingly like the original in panel (a), and panel (e) repeats the comparison for many heads. Across heads, the fit reaches a correlation of 0.8650 with the real logits.

### A four-token example

To make "no interaction terms" concrete, here is a toy matrix built exactly from Eq. 2. Distance values are $a = (2, 1, 0, -1)$ for distances zero to three, query offsets $b = (0, 1, 0, 2)$, and key values $c = (3, 0, 1, 0)$. Token 0 is a heavy key: every row gives it an extra 3.

![Worked example: a 4-token causal logit matrix built as a distance grid plus a query-row grid plus a key-column grid](/imgs/blogs/computation-mechanism-behind-llm-position-generalization-1.webp)

Row 3 reads $(4, 2, 4, 4)$. The first entry is $a_3 + b_3 + c_0 = -1 + 2 + 3 = 4$. The real claim of the paper is that a trained head's matrix is close to something with this structure, even though nothing in the architecture forces it.

**Where this first fit is weak.** The array $a$ is one global distance pattern shared by every query. In reality the positional profile can depend on the query. The authors flag this and move to a finer analysis.

## Step two: the disentanglement law, via fake distances

The three variables in $w(q_i, k_j, i-j)$ are tangled together in a real document: a key at position $j$ always sits at a specific distance from a given query. To pull them apart you need to vary distance while holding content fixed. That cannot happen in natural text, but it can happen in a forward pass.

### Fake distances

Fix one query vector $q$ (the authors pick the last token in the document, so it can see every key). Now compute the logit against every key $k_j$ at every **fake** distance $d$, ignoring where the key actually sits:

$$
W'_{d,j} \;=\; w(d, q, k_j)
$$

Rows of $W'$ are distances, columns are keys. The query axis is gone (it was invisible to softmax anyway). What remains is a clean two-variable table. If position and content interact, the table will look like a tangled texture. If they add, it will look like horizontal stripes plus vertical stripes.

![Figure 3 from Han and Ji (2025): fake-distance logits decomposed into a key-axis component and a distance-axis component whose sum closely matches the original](/imgs/blogs/computation-mechanism-behind-llm-position-generalization-fig3.webp)

It looks like stripes. Panel (b) shows the two fitted components and their sum, and panel (c) shows the same story on more heads.

### The closed-form fit

Fit $W'_{d,j} \approx a_d + b_j$ by least squares with a tiny ridge penalty. Appendix B derives the explicit solution:

$$
a_d = \frac{1}{n}\sum_{j'} W'_{d,j'} - \frac{1}{2n^2}\sum_{d',j'} W'_{d',j'},
\qquad
b_j = \frac{1}{n}\sum_{d'} W'_{d',j} - \frac{1}{2n^2}\sum_{d',j'} W'_{d',j'}
$$

In words, $a_d$ is the mean of row $d$ and $b_j$ is the mean of column $j$, each shifted by half the grand mean. The ridge penalty only picks how to split the shared constant between the two arrays.

**Worked micro-example (author-computed).** Let $n = 2$ and

$$
W' = \begin{pmatrix} 4 & 2 \\ 6 & 4 \end{pmatrix}.
$$

The grand sum is 16, so the shift is 16 over 8, which is 2. Row means are 3 and 5, giving $a = (1, 3)$. Column means are 5 and 3, giving $b = (3, 1)$. Every sum $a_d + b_j$ reproduces $W'$ exactly: this table is perfectly additive. Now change the bottom-right entry to 8. The fit becomes $a = (0.5, 4.5)$, $b = (2.5, 2.5)$, the reconstruction is a table of rows (3, 3) and (7, 7), and the residual is plus or minus 1 in every cell. That residual is the interaction between distance and content, and the correlation score measures how small it is relative to the stripes.

### The numbers

Across layers the two-axis fit averages a correlation of 0.9470, with a minimum of 0.914 and a maximum of 0.967. The authors state the result as a law:

$$
w(i-j, q, k) \;\approx\; f(q, i-j) + g(q, k)
$$

The positional relevance $f$ depends on the query and the distance only. The semantic relevance $g$ depends on the query and the key only. They are computed separately and then added.

### Is this trivially true for RoPE?

A fair objection: maybe RoPE always produces something like this. The paper answers in two ways.

First, theory. Theorem 1 says RoPE is expressive enough to approximate **any** bounded, smooth function $f(d, x, y)$ of distance and two semantic inputs to arbitrary precision, given enough dimensions. The construction treats RoPE as an inverse discrete Fourier transform along distance, with one frequency per rotary pair. So the architecture can represent completely tangled position-content interactions.

Second, an experiment. On a randomly initialised Llama-3.2-3B, with an input of length 4096, the three-axis fit gives a correlation of only 0.028 against the true logits. Untrained RoPE attention looks nothing like a sum.

![Before and after: in a trained model the logit curves for three keys are vertical shifts of one shape; at random initialisation they cross](/imgs/blogs/computation-mechanism-behind-llm-position-generalization-3.webp)

The redrawn figure puts the contrast in one frame. If the law holds, the curve of logit against distance for key A, key B and key C has the same shape, and the gap between curves is set by the key. At initialisation, curves cross and recross, which is what "interaction" means geometrically.

A short aside on ALiBi: there the distance term is literally added to the logit as a linear bias, so the decomposition holds by design. The interesting case is RoPE, where it does not.

## Step three: the mechanism in query-key space

Why would training produce an additive logit out of a rotation-based operator? Section 3.4 opens the RoPE dot product pair by pair. For pair $r$, write the key and query sub-vectors as $k_r$ and $q_r$ with starting angles $\theta_{k_r}$ and $\theta_{q_r}$. The logit becomes a sum of cosines:

$$
w(i-j, q, k) \;=\; \sum_r k_r^{\top} M^{\text{rot}}_r\big((i-j)\theta_r\big)\, q_r \;=\; \sum_r \|k_r\|\,\|q_r\|\cos\big((i-j)\theta_r + \theta_{q_r} - \theta_{k_r}\big)
$$

Each pair contributes a rotating arrow: length $\|k_r\|\|q_r\|$, starting angle $\theta_{q_r} - \theta_{k_r}$, turning by $\theta_r$ per token of distance. The logit is the sum of the arrows' projections onto the horizontal axis.

![Figure 4 from Han and Ji (2025): rotating query-key tuples averaged over tokens, with standard deviations as circles and arcs for the maximum rotation over the pre-training length](/imgs/blogs/computation-mechanism-behind-llm-position-generalization-fig4.webp)

Plotting those arrows for real heads reveals three groups. A couple of **long-range rotating dimensions** have long arrows. A couple of **static dimensions** sit near the 180-degree direction and barely move. Everything else is a cloud of **short, high-frequency arrows** near the origin.

### Observation 1: slow dominating dimensions

The paper distils the picture into two properties of a small set of slow pairs $R_{\text{slow}}$.

1. **Prominent.** Their average key vector $\mathbb{E}k_r$ has a much larger norm than other pairs, and individual keys deviate from that average only a little.
2. **Mostly static.** The total rotation over the pre-training length, $\theta_r^{\max} = \theta_r L_{\text{pre-train}}$, is small, typically when the starting angle is close to $\pi$.

![Geometric sketch: one long, nearly fixed slow arrow pointing almost opposite the query, a small arc for its total turn, and short fast arrows near the origin](/imgs/blogs/computation-mechanism-behind-llm-position-generalization-2.webp)

The redrawn sketch strips the paper's figure to its skeleton. One heavy arrow points almost straight back against the query. Over the whole training length it turns through only a small arc. The fast pairs are short and spin around, so their shadows on the horizontal axis average out to small noise.

### Why this produces a sum

Split each slow key into its mean and its deviation, $k_r = \bar{k}_r + (k_r - \bar{k}_r)$, and write the starting angle as $\pi + \theta_\delta$. Appendix C shows the slow pair's contribution decomposes as $f_r + g_r$ plus a cross term $l_r$:

$$
f_r = -\|\bar{k}_r\|\,\|q_r\|\cos\big(\theta_\delta + (i-j)\theta_r\big),
\qquad
g_r = -\|k_r - \bar{k}_r\|\,\|q_r\|\cos\theta_\delta
$$

The first term uses only the mean key, so it is a function of distance and query: positional relevance. The second term has no distance in it at all: semantic relevance. The cross term carries a factor $\sin\big(\tfrac{1}{2}(i-j)\theta_r\big)$, which is small whenever the pair barely rotates, and it is also scaled by the small key deviation. Fast pairs are short, so their whole contribution is a lower-order term.

Theorem 2 packages this as

$$
w(i-j, q, k) \;=\; f(q, i-j) + g(q, k) + o(R), \qquad R = \max\big(\mathrm{Range}(f), \mathrm{Range}(g)\big)
$$

where $o(R)$ means the leftover shrinks relative to the larger of the two ranges, in the asymptotic regime the assumptions define. The explicit $f$ and $g$ from the proof reach a 0.959 correlation with the true logits, which is the headline number in the abstract.

### Illustrative numbers (author-computed)

Suppose one slow pair has $\|\bar{k}_r\|\|q_r\| = 10$ and $\theta_\delta = 0.1$ radians, and it turns 0.2 radians across a 4096-token window. At distance zero, $f_r = -10\cos(0.1) \approx -9.95$. At the far end, $f_r = -10\cos(0.3) \approx -9.55$. That is a smooth positional slope of about 0.4 logits across the context. A key whose deviation has norm 2 adds $g_r = -2\cos(0.1) \approx -1.99$ regardless of distance. A fast pair with norm product 0.5 can add at most plus or minus 0.5, spinning. Shift a token's position by 10 and $f_r$ moves by roughly a thousandth of a logit; its content term does not move at all.

**When it fails.** The argument needs the slow pairs to dominate and to barely rotate. If a head relies on fast pairs to attend to an exact offset (a previous-token head, say), its logit is genuinely entangled with position, and nothing here protects it.

## Position generalization, explained with the law

Section 4 turns the mechanism into predictions about behaviour. If distance enters only through an additive, slowly varying term, two things should follow. Small position errors should cost little. And a long-context method that keeps the distance list looking familiar should keep attention outputs in distribution.

### Tolerance to shuffled positions

The authors test three perturbations, each on a ratio $\gamma$ of tokens within a maximum range $l_{\max}$:

- **Text transposition.** Shuffle the actual input tokens.
- **Feature order transposition.** Shuffle the order of key features inside each attention layer.
- **Position encoding manipulation.** Randomly offset the position indices of keys inside self-attention.

The second and third are internal simulations of the first: they change what attention sees about position without changing the words.

![Figure 5 from Han and Ji (2025): perplexity on ArXiv documents under text transposition, feature order transposition and position encoding manipulation, across perturbation ratio and maximum distance](/imgs/blogs/computation-mechanism-behind-llm-position-generalization-fig5.webp)

The unperturbed perplexity on ArXiv documents is 3.688. Shuffling 1% of tokens up to 1000 positions away raises it by only 0.02. Offsetting 1% of position indices by up to 10 raises it by about 0.01, and even 10% at the same range lands at 3.798 in the heatmap.

The heatmaps also show where the tolerance stops, which the text underplays. With every token's position offset by up to 1000, perplexity explodes to 782.655. Full feature-order shuffling at that range gives 26.886. Text shuffling of every token at range 1000 gives 4.201. The claim is tolerance to **small, sparse** perturbations, not indifference to position.

On a downstream task, the authors run Llama-3.2-3B-Instruct on the Qasper question-answering dataset.

| Perturbation | 50% of tokens | 10% | 5% | 1% | 0.1% |
| --- | --- | --- | --- | --- | --- |
| Text order | 37.39 | 41.44 | 42.34 | 42.37 | 42.53 |
| Feature order | 35.11 | 41.15 | 41.98 | 42.33 | 42.56 |
| Position encoding | 37.19 | 42.44 | 42.42 | 42.74 | 42.64 |

The unperturbed accuracy is 42.53.

![Grouped bars: Qasper accuracy under three perturbations at 50%, 10% and 5% of tokens, against the unperturbed line at 42.53](/imgs/blogs/computation-mechanism-behind-llm-position-generalization-4.webp)

At 5% or fewer, every perturbation stays within about half a point of the baseline. At 50%, accuracy drops by five to seven and a half points. Position-encoding noise is the gentlest of the three at 10%, which fits the story: it perturbs the slowly varying $f$ while leaving $g$ exact.

### Why length generalization works

LM-Infinite (by the same first author) and InfLLM let models run far beyond their training length without updating weights. Both reshape the list of relative distances that attention sees. Instead of $[i, i-1, \dots, 0]$ growing without bound, the query sees something like

$$
[L_{PT}, \dots, L_{PT}, L_{PT}-1, \dots, l_L, \dots, l_L, \dots, 1, 0]
$$

where $L_{PT}$ is the pre-training maximum length and $l_L$ is a fixed slot for a few retrieved far-away features. Distant tokens are clamped to a familiar distance.

Under the additive law, the keys and values behave like a **pool of semantic features**, and attention applies a positional bonus on top. As long as the distance list looks like what the model saw in training, the output vector should land in its usual region.

![Figure 6 from Han and Ji (2025): attention output vectors projected to 2-D with PCA; blue dots are normal outputs, coloured lines trace outputs over sliding windows under a length extension technique](/imgs/blogs/computation-mechanism-behind-llm-position-generalization-fig6.webp)

The PCA plot supports this visually. Blue dots mark the normal distribution of attention outputs on the Pile. Coloured traces follow outputs for fixed queries as the window slides along a long document, and most wander inside the cloud.

Table 2 quantifies it with a multivariate Gaussian fit:

| Length | 4200 | 5120 | 6144 | 7168 | 8192 |
| --- | --- | --- | --- | --- | --- |
| KL, LM-Infinite | 0.0789 | 1.2093 | 2.6327 | 3.5192 | 4.4401 |
| KL, vanilla extension | 0.5493 | 6.4862 | 8.6050 | 12.8479 | 15.9810 |
| Log-perplexity, LM-Infinite | 1.102 | 0.996 | 0.995 | 1.020 | 1.004 |
| Log-perplexity, vanilla | 1.316 | 7.268 | 8.737 | 8.754 | 8.901 |

With LM-Infinite, log-perplexity stays flat near 1.0 while the vanilla model's climbs to 8.9. The vanilla KL is three to seven times larger at every length (author-computed ratios).

## What this suggests you could build

The authors close with three applications. None is tested in the paper, so read them as directions.

- **Cheaper attention.** If $g$ and $f$ can be estimated, low logits could be approximated without computing them exactly; small errors in a small logit barely change its softmax weight.
- **KV cache compression.** The semantic term $g$ is a per-key importance score, a natural criterion for evicting keys likely to get low attention. This sits close to the observation behind [attention sinks in StreamingLLM](/blog/paper-reading/large-language-model/streaming-llm-attention-sinks): a few keys are attractive regardless of distance.
- **Position bias mitigation.** Lost-in-the-middle and option-order biases might be reduced by recomputing logits with a corrected $f$.

For a contrasting view of the same rotary machinery, the [positional versus symbolic attention heads](/blog/paper-reading/ai-interpretability/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l) paper shows heads that use fast frequencies to count exact offsets, the regime this paper's argument excludes. The practical side of long-context RoPE, including clamping and scaling, is covered in [long-context inference with RoPE scaling and sinks](/blog/machine-learning/inference-engineering/long-context-inference-rope-scaling-sinks-and-the-prefill-cost-curve).

## Critique

**What is strong.** The fake-distance trick is clean and reusable: it turns an observational correlation into an intervention on a forward pass. The random-initialisation baseline (0.028 versus 0.865) is the right control, and it rules out the "RoPE does this for free" reading. The rotating-arrow plots are a genuinely useful way to look at a RoPE head, and the idea that a few heavy query-key dimensions dominate a head echoes the [systematic outliers in LLMs](/blog/paper-reading/ai-interpretability/systematic-outliers-in-large-language-models) finding that attention sinks run through a handful of aligned head dimensions.

**Inconsistencies I found in the paper.**

- **Model name.** Section 3 says the subject is "Llama-3.2-7B", a model that was never released; Llama 3.2 ships 1B and 3B text models. The random baseline uses Llama-3.2-3B, Qasper uses Llama-3.2-3B-Instruct, and the appendix shows Llama-2 and Llama-3. Table 2 starts at length 4200 and treats longer inputs as beyond training, which fits a 4096-token model like Llama-2 better than Llama 3.2; that last inference is mine.
- **Reported drops versus Table 1.** The text says 5% shuffling up to 5 tokens costs 0.6% accuracy. Table 1 gives 42.34 against 42.53, a 0.19-point drop, about 0.45% relative (author-computed). It also says feature-order and position-encoding perturbations cost under 0.1% when up to 10% of features are perturbed. Position encoding at 10% fits (42.44, minus 0.09 points), but feature order at 10% is 41.15, a 1.38-point drop, roughly 3.2% relative (author-computed).
- **KL still grows.** Table 2 shows LM-Infinite's KL rising from 0.0789 to 4.4401, about 56 times over the range (author-computed). "Remains similar to normal features" is a statement about the gap with vanilla, not about staying put.
- **The PCA picture.** Most traces stay in the cloud, but the red trace makes a long excursion to its sparse edge. "In distribution" here is a visual judgement on a 2-D projection.

**Where the theory is thin.** Theorem 2 assumes Observation 1, so it explains the law given the pattern; it does not explain why training produces the pattern. One step in Appendix C passes through an inequality (a triangle-inequality bound) before the decomposition, so the resulting $g_r$ depends on the norm of a key's deviation and not its direction. That is a bound dressed as a decomposition. In Theorem 1's proof, the key encoding is written using a spectrum $F_r(x, y)$ that depends on the query input too, so the construction as printed does not keep keys and queries separate. The theorem may still be true; the proof needs repair.

**Missing ablations.** No per-head breakdown of where the law fails, even though fast-frequency heads should break it. No intervention on the slow dimensions (zero them, then re-measure the 0.947) to show they are causal and not just correlated. No training-dynamics curve showing when the split emerges. And one model family carries nearly every result.

**What would change my mind.** If ablating the slow dominating pairs left the additive correlation high, the proposed mechanism would be wrong even if the law held. If a model trained with a different positional scheme showed the same tolerance to shuffling without any additive structure, the link between the law and position generalization would be coincidence.

## References

- Chi Han and Heng Ji. 2025. *Computation Mechanism Behind LLM Position Generalization.* ACL 2025 (Long Papers), pages 19408 to 19424. [https://aclanthology.org/2025.acl-long.953/](https://aclanthology.org/2025.acl-long.953/) (PDF: [https://aclanthology.org/2025.acl-long.953.pdf](https://aclanthology.org/2025.acl-long.953.pdf))
- Chi Han et al. 2024. *LM-Infinite: Zero-shot extreme length generalization for large language models.* NAACL 2024.
- Jianlin Su et al. 2021. *RoFormer: Enhanced transformer with rotary position embedding.* arXiv:2104.09864.
- Ofir Press, Noah Smith, Mike Lewis. 2021. *Train short, test long: Attention with linear biases enables input length extrapolation.* ICLR.
- Related posts on this site: [StreamingLLM and attention sinks](/blog/paper-reading/large-language-model/streaming-llm-attention-sinks), [positional versus symbolic attention heads](/blog/paper-reading/ai-interpretability/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l), [systematic outliers in LLMs](/blog/paper-reading/ai-interpretability/systematic-outliers-in-large-language-models), [long-context inference with RoPE scaling](/blog/machine-learning/inference-engineering/long-context-inference-rope-scaling-sinks-and-the-prefill-cost-curve).
