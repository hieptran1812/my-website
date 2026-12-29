---
title: "Positional versus Symbolic Attention Heads: Why RoPE Retrieves by Content Better Than It Counts"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How a 12-layer RoPE transformer learns two structurally identical multi-hop tasks with different head types, how single-layer RoPE attention can implement each mechanism as a rotation, and why the positional one collapses on longer inputs while the symbolic one survives."
tags: ["paper-reading", "positional-heads", "symbolic-heads", "rope", "length-generalization", "attention-heads", "learning-dynamics", "mechanistic-interpretability", "multi-hop-reasoning", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l-fig4.webp"
excerpt: "Two multi-hop tasks with the same structure, one solved by counting positions and one by matching symbols. The paper shows the trained model needs different head types for each, builds both mechanisms as RoPE rotations, and proves the counting one runs out of angular room as inputs grow."
paper:
  title: "Positional versus Symbolic Attention Heads: Learning Dynamics, RoPE Geometry, and Length Generalization"
  authors: "Felipe Urrutia, Juan José Alegría, Cinthia Sanchez Macias, Jorge Salas, Cristian B. Calderon, Cristobal Rojas"
  venue: "NeurIPS 2026 (poster); read from arXiv 2605.31558v1"
  url: "https://arxiv.org/abs/2605.31558"
---

> [!tldr]
> **Claim.** Train the same small RoPE transformer on two multi-hop tasks with identical structure. The *number task* (hop back N positions) needs both positional and symbolic attention heads; the *letter task* (hop to the earlier pair whose first letter matches) needs only symbolic heads. Accuracy peaks exactly when every head has become "pure", either fully positional or fully symbolic.
>
> **Why it matters.** The authors build both mechanisms as single-layer RoPE attention with one rotation frequency, and the geometry predicts a robustness gap: a positional head's margin between the right token and the best wrong one shrinks like one over length squared, while a symbolic head's margin decays slowly and linearly.
>
> **Most surprising result.** The prediction transfers. The toy model keeps over 90% accuracy on the letter task out to length 850 (about 50 times its training length) but barely generalizes on the number task. GPT 5.4 drops from 0.98 to 0.08 on a one-hop number task between lengths 12 and 100, while staying at 0.85 on the letter version.
>
> **Where it fails.** The robustness separation compares two *upper bounds* on hand-built constructions with one frequency, not a lower bound on what any trained model can do. The LLM test is a single-hop proxy run on three models.

This post analyzes the arXiv v1 preprint (2605.31558v1, 29 May 2026), the version available when the NeurIPS 2026 poster went up. Every number below comes from that PDF unless it is marked **author-computed**, meaning I derived it from the paper's own formulas.

## The question: does a head look at a place or at a thing?

Every attention head answers one question per query: *which earlier token should I read?* There are two very different ways to answer. A head can pick a token by **where it is** ("the one three slots back") or by **what it is** ("the one that starts with G"). The first is a positional head; the second is a symbolic head.

The same group earlier built scores that classify a head as positional or symbolic on a given input. This paper asks how those head types *emerge* in training, what each one computes, and whether the mechanism decides how a model handles longer inputs.

The answer to the last question is the headline: under RoPE, content matching extrapolates and position counting does not, and the reason is plain rotational geometry.

## Two tasks with the same skeleton

The paper's design trick is to build two tasks that share the exact same multi-hop structure but require different kinds of lookup. Both use a 17-token sequence: an 8-token target window holding possible answers, an 8-token pre-target window holding hop instructions, and a final query token. Hops always start from the end and work backward.

**Number task.** Instructions are integers, and each integer says how far back to jump. In the paper's example `C B A 1 4 1 3 2 1`, the last token is 1, so jump one back to the token 2; jump two back to a 1; jump one back to a 4; jump four back to C. The answer is C.

**Letter task.** Instructions are letter pairs, and the second letter names the first letter of the next pair to visit. In `C2 B1 A3 FA EC DE HF GD IG`, the query IG points to the pair starting with G, which is GD; D points to DE; E points to EC; C points to C2. The answer is C2.

| | Number task | Letter task |
| --- | --- | --- |
| Hop rule | jump back by the integer's value | jump to the pair whose first letter matches |
| What you need to know | positions | identities |
| Vocabulary | 120 letter tokens + 16 integers | 64 letter-number pairs + 64 letter-letter pairs |
| Dataset | 480,000 sequences, 1 to 4 hops, balanced | same size and balancing |

Both tasks have the same number of hops and the same windows. If difficulty were just about chain length, they would behave identically. They do not.

## Measuring "positional" and "symbolic" with a permutation test

### The intuition

Shuffle cards while someone points at one. If the finger stays on the same *spot*, they track position; if it follows the *card*, they track the symbol. The scores do exactly this: swap two tokens and watch whether attention stays put or moves along.

![Two-by-two panel: before and after swapping two tokens, a positional head keeps its attention on the same slot while a symbolic head's attention moves with the token](/imgs/blogs/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l-1.webp)

### The math

Write the head's attention logit from query position $i$ to key position $j$ as $L(x_i, i, x_j, j)$, where $x_j$ is the key's hidden vector. A head acts **positionally** at query $i$ if permuting the key vectors leaves the logits unchanged, so the logit depends only on the slot $j$:

$$
L(x_i, i, x_{\pi(j)}, j) = L(x_i, i, x_j, j) \quad \text{for all permutations } \pi,\ j \lt i.
$$

It acts **symbolically** if the logit depends only on the key vector, regardless of which slot holds it:

$$
L(x_i, i, x_j, \pi(j)) = L(x_i, i, x_j, j) \quad \text{for all permutations } \pi,\ j \lt i.
$$

Real heads are never exactly either, so the scores measure how close they come. Take a swap of positions $i$ and $j$ and record the attention mass on the two slots as a 2D vector $v_{ij}(x) = (D_i(x), D_j(x))$. The positional score compares the post-swap vector with the original; the symbolic score compares it with the *flipped* original $v_{ji}(x)$:

$$
s_{\text{POS}}(x) = \sum_{\pi} \alpha(\pi)\, \cos\big(v_{ij}(\pi(x)),\, v_{ij}(x)\big), \qquad s_{\text{SYM}}(x) = \sum_{\pi} \alpha(\pi)\, \cos\big(v_{ij}(\pi(x)),\, v_{ji}(x)\big).
$$

Here $\cos(\cdot,\cdot)$ is cosine similarity and $\alpha(\pi)$ is a softmax over swaps, with temperature $\tau$, that upweights swaps moving a lot of attention mass. Averaging over a dataset gives one score per head.

**Worked micro-example.** Suppose a head puts 0.8 of its attention on slot 3 and 0.1 on slot 5, so $v = (0.8, 0.1)$. Swap the tokens in slots 3 and 5. A positional head still gives $(0.8, 0.1)$: positional cosine 1, symbolic cosine against $(0.1, 0.8)$ about 0.24. A symbolic head now gives $(0.1, 0.8)$: the scores flip. A uniform head gives $(0.5, 0.5)$ either way, so *both* scores are 1; the paper calls this the exclusion principle.

## Purity arrives exactly when accuracy does

The model is GPT-J style: 12 layers, one head per layer, hidden size 128, RoPE, trained from scratch with loss only on the last token. One head per layer is a deliberate simplification so that each layer's behavior can be read off directly.

![Figure 2 from Urrutia et al. (2026): accuracy per hop count, positional and symbolic score dynamics for layers 1, 5 and 11, and the count of pure heads over training, for the number task (left) and letter task (right)](/imgs/blogs/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l-fig2.webp)

Read the figure top to bottom. At initialization, both scores sit near 1 and attention entropy is high: random weights produce near-uniform attention, which by the exclusion principle scores high on both. Then the scores split. A head becomes **pure** once one score converges high and the other low (the appendix uses thresholds of 0.1 and 0.05 and shows the curves keep their shape). The dashed line marking peak accuracy lines up with the moment all heads have become pure, in both tasks.

The two tasks then diverge in *which* heads go pure.

- **Number task.** A handful of early heads (layers 0, 2 and 3 are labeled red in panel C) become pure positional, and the rest become pure symbolic. Accuracy rises in steps: 1-hop first, then 2-, 3- and 4-hop, each step tracking another positional head arriving.
- **Letter task.** Every head becomes symbolic; panel C shows no pure positional heads at all. All hop counts are learned almost simultaneously, because every condition waits on the same last symbolic head, in layer 11.

So the shape of the learning curve is set by *which mechanism is needed and when it arrives*, not by hop count alone.

## The three functions the heads implement

Scores say what kind of head you have. To learn what it computes, the authors traced attention and information flow on correctly solved inputs and found three recurring operations.

![Figure 3 from Urrutia et al. (2026): top, the attention and information flow of the trained model layer by layer on a number-task and letter-task input; bottom, the idealized Selective Indexing, Retrieval and Reflexive functions applied depth by depth](/imgs/blogs/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l-fig3.webp)

**Selective Index** (positional). At a token holding integer $i$, read the token $i$ positions back, and copy it only if it is a letter. In the trained model, the last token "2" attends two slots back already in layers 1 and 2, but nothing useful flows until layer 3, when the answer letter has arrived at that slot. Attention is in place first; content catches up.

**Retrieval** (symbolic). At a letter-letter pair, find the earlier pair whose first letter equals my second letter and copy that pair, always.

**Reflexive.** Keep the current representation as is. It moves the answer through the remaining layers.

With these, each task is a composition. For an input with at most $h$ hops and a model with $\ell \ge h$ layers, read the output at the last position $n$:

$$
f_{\text{NUM}}(\sigma) = \Big[\text{Reflexive}^{\ell - h} \circ \text{Index}^{h}(\sigma)\Big]_n, \qquad f_{\text{LET}}(\sigma) = \Big[\text{Reflexive}^{\ell - h} \circ \text{Retrieval}^{h}(\sigma)\Big]_n.
$$

One hop per layer, then pass-through. The paper proves that Index *cannot* be realized by a purely symbolic head and Retrieval *cannot* be realized by a purely positional one. Reflexive could be either, yet the trained models implement it symbolically. That nontrivial fact, visible only through the scores, is why the number task ends up with mostly symbolic heads.

## RoPE in one paragraph

Rotary position embedding splits each query and key into 2D pairs and rotates each pair by an angle proportional to the token's position, with a different frequency per pair. Because rotations compose, the logit depends only on the *relative* distance. For one 2D plane with angle $\theta$, let $\rho(\theta)$ be the 2x2 rotation matrix, $q$ the query vector at position $i$ and $k$ the key vector at position $j$:

$$
L_{\text{RoPE}}(q, i, k, j) = (\rho(\theta)^{j} k)^{\top} (\rho(\theta)^{i} q) = k^{\top} \rho(\theta)^{\,i - j}\, q .
$$

In words: RoPE rotates the query by $(i - j)\theta$ before taking the dot product with the key. A fast frequency (large $\theta$) changes a lot per token, so it can tell neighbors apart. A slow frequency (small $\theta$) barely moves, so it mostly ignores position. Both constructions below use a single plane, and their difference comes down to what sets the angle.

## Building each head out of a single rotation

The feasibility theorem says: fix a maximum length $n_0$. Then there is a one-layer, one-head transformer with a two-dimensional RoPE plane that computes Index exactly for every valid input up to length $n_0$, and another that computes Retrieval exactly.

![Two circles: on the left, every key points the same way and the query for "look 2 back" is pre-rotated so that RoPE brings it onto the key only at distance 2; on the right, eight letters sit 45 degrees apart and RoPE adds a narrow drift wedge around the matching letter](/imgs/blogs/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l-2.webp)

### Index: the number picks the angle

**Mechanism.** For the logit to depend only on position, every key must look the same, so the key matrix maps every token to one fixed vector $v$. The query does the work: a letter query maps to $v$, and an integer query $\sigma$ maps to $\rho(\theta)^{-\sigma} v$, that is, $v$ pre-rotated *backward* by $\sigma$ steps. RoPE then rotates it *forward* by $(n - j)\theta$. With $v = (0, 1)$ the logit is

$$
L_\theta(\sigma_n, n, \sigma_j, j) = \cos\big((n - j - \sigma_n)\,\theta\big) \quad \text{when } \sigma_n \text{ is an integer},
$$

which equals its maximum of 1 only at $j = n - \sigma_n$, the position exactly $\sigma_n$ back. A letter query gives $\cos((n - j)\theta)$, peaking at itself, which implements "copy only if letter" through the value matrix (the value matrix zeroes integer coordinates and doubles letter ones). The angle must be irrational in units of $\pi$, otherwise two positions could tie exactly.

**Does a trained model do this?** Strikingly, yes.

![Figure 4 from Urrutia et al. (2026): (A) the Index construction with aligned keys and pre-rotated queries; (B) the trained model's layer-1 query and key vectors projected onto its dominant RoPE plane, keys bunched along one direction and queries fanned out; (C) that dominant plane is frequency 1, the fastest](/imgs/blogs/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l-fig4.webp)

Panel B is the paper's most convincing evidence. In layer 1, projected onto the dominant RoPE plane (panel C: the fastest frequency), the keys all point roughly one way while the queries fan out around the circle: the "aligned keys, pre-rotated queries" signature of the construction.

### Retrieval: the letter picks the angle

**Mechanism.** Now the identity, not the position, must set the angle. Enumerate the letters ${1, \dots, |\text{ALPH}|}$ and give letter $k$ an angle $k\omega$ with $\omega = 2\pi / |\text{ALPH}|$. Keys rotate by their *first* letter; a letter-letter query rotates by its *second* letter. Matching letters cancel, and with RoPE added the logit becomes

$$
L_\theta = \cos\big((\phi(\sigma_j^{L}) - \phi(\sigma_n^{R}))\,\omega + (n - j)\,\theta\big),
$$

where $\phi$ is the letter's index, $\sigma^{L}$ and $\sigma^{R}$ are a pair's first and second letters. For the matching key, the first term is zero and only the small positional drift $(n - j)\theta$ remains. A wrong letter is at least one full step $\omega$ away. With 8 letters, $\omega$ is 45 degrees. As long as the drift stays well under half a letter step, which is the condition $\theta \lt \omega / 2n_0$, the matching letter wins. If $\theta = 0$ (no positional encoding at all), the drift vanishes and the mechanism works at any length.

## Discrepancy: the margin that length eats

All softmax attention with bounded logits spreads its mass thinner as inputs grow. To separate the mechanisms beyond that, the paper defines the **discrepancy** $\Delta$ of a head as the gap between its largest and second-largest logit on inputs of a given length. Zero discrepancy means the head cannot single out the right token.

The robustness theorem bounds it for each construction:

$$
\Delta_{\text{Index}}(n) \le \min\left\{ 1 - \cos\theta,\ \frac{2\pi^2}{n^2} \right\}, \qquad \Delta_{\text{Retrieval}}(n) \le 1 - \cos(\omega - n\theta).
$$

**Why the Index bound falls like one over length squared.** It is a pigeonhole argument. Look at the $n + 1$ angles $t\theta$ (taken around the circle) for $t = 0, \dots, n$. Split the circle into $n$ arcs of width ${2\pi/n}$; two of those angles must share an arc. Their difference $t\theta$ is then within ${2\pi/n}$ of a full turn, so the position $t$ slots from the target gets a logit of at least $\cos(2\pi/n)$, and ${1 - \cos x \le x^2/2}$ gives ${2\pi^2/n^2}$. The rotation that was supposed to encode "two back" aliases with "two back plus one full lap".

**Why the Retrieval bound barely moves.** The wrong letters are pinned 45 degrees away by the letter angles. Position only nibbles at that gap through $n\theta$, and with a slow frequency $\theta$, the nibble is tiny per token.

![Worked example of Index-head logits with rotation step 0.8 radians: on a 9-token input the target scores 1.00 and the runner-up 0.78, while on a longer input a slot eight positions further back scores 0.99](/imgs/blogs/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l-3.webp)

**Worked example (author-computed).** Use the paper's plotted Index angle $\theta = 0.8$ radians on the 9-token number example `C B A 1 4 1 3 2 1`, querying from the last token (value 1). The logits $\cos((8 - j - 1) \cdot 0.8)$ at positions 0 through 8 come out as 0.78, 0.09, -0.65, -1.00, -0.74, -0.03, 0.70, **1.00**, 0.70. The target at position 7 wins with a gap of 0.22 over position 0. Now make the input longer. A key 8 slots beyond the target sits at rotation ${8 \times 0.8} = 6.4$ radians, just past one full turn of 6.28, and scores $\cos(6.4) \approx 0.993$. The gap is 0.007. Plugging lengths into the two bounds with the paper's angles:

| Length $n$ | Index bound ($\theta$ = 0.8) | Retrieval bound ($\theta$ = 0.0027, 8 letters) |
| --- | --- | --- |
| 9 | 0.244 | 0.276 |
| 17 (training length) | 0.068 | 0.261 |
| 50 | 0.008 | 0.204 |
| 100 | 0.002 | 0.130 |

These match the shape of the paper's Figure 5A: the Index curve sits flat at ${1 - \cos 0.8} \approx 0.30$ until about $n = 8$, then plunges, while the Retrieval line slopes gently down.

## The trained models use fast frequencies where they count

The angles in that table are not arbitrary. The authors computed, for every layer, the attention-weighted average RoPE frequency each head relies on.

![Grouped bar chart of the RoPE frequency index each layer relies on: number-task layers 0 to 3 use the fastest frequencies (index 1 or 2) while every other layer, and every letter-task layer, uses slow frequencies around index 37 to 42](/imgs/blogs/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l-4.webp)

In the number task, layers 0 through 3 lean on frequency IDs 1 and 2 (angles 1.0 and 0.866 radians), layer 4 on ID 10, and layers 5 onward on IDs 37 to 39 (angles around 0.005). In the letter task, every layer from 1 onward uses IDs between 32 and 42, with angles of 0.0115 or less. That lines up with the purity picture: the early positional layers of the number task need fast rotation to tell neighbors apart, and everything symbolic uses slow rotation that is close to ignoring position.

## Length generalization: theory meets the toy model and frontier LLMs

The test extends only the target window, adding filler tokens *before* the part that holds the answer. The hops themselves do not change, so the model never needs to look at the new tokens. The theory still predicts a gap, because the new tokens add new distances, and with them new chances for aliasing.

![Figure 5 from Urrutia et al. (2026): (A) theoretical discrepancy bounds for Index and Retrieval; (B) the trained GPT-J model's accuracy as the input grows; (C) GPT 5.4 and GPT 5.5 and (D) Claude Sonnet 3.7 on one-hop versions of both tasks](/imgs/blogs/positional-versus-symbolic-attention-heads-learning-dynamics-rope-geometry-and-l-fig5.webp)

On the trained toy model (panel B), the letter task stays above 90% accuracy up to length 850, which the paper calls 53 times the original length (850 is 50 times the 17-token sequence, or 53 times its 16 non-query tokens). The number task collapses almost immediately. The qualitative shapes mirror panel A.

For frontier LLMs, the authors prompt a one-hop version of each task with instructions and three examples, reasoning disabled, five seeds per length. Models had to clear 85% on the letter task at length 16 and answer in a single token; that filter excluded Qwen 3.6 Plus, GPT 4.1, DeepSeek v4 Pro and the newer Claude Opus models, leaving three.

| Length | GPT 5.4 number | GPT 5.4 letter | GPT 5.5 number | GPT 5.5 letter | Sonnet 3.7 number | Sonnet 3.7 letter |
| --- | --- | --- | --- | --- | --- | --- |
| 12 | 0.98 | 0.96 | 0.55 | 0.87 | 0.40 | 0.92 |
| 32 | 0.45 | 0.99 | 0.23 | 0.96 | 0.15 | 0.88 |
| 100 | 0.08 | 0.85 | 0.07 | 0.66 | 0.06 | 0.86 |
| 300 | 0.06 | 0.40 | 0.04 | 0.50 | 0.05 | 0.80 |

By length 32 every model is below 0.5 on the number task and by 100 below 0.1, while the letter task stays above 0.65.

### What is load-bearing and may not transfer

- **One head per layer.** Real models spread a mechanism over several heads and can combine frequencies. A positional head that uses two incommensurate frequencies could push aliasing out much further than the single-plane bound allows.
- **One frequency per construction.** The bounds are about the constructions. They are evidence about trained models through the similarity in Figure 4B and the frequency table, not a theorem about them.
- **Tokenization in the LLM test.** Counting tokens back depends on how the prompt tokenizes, while one-hop letter matching resembles the induction-style copying LLMs see constantly.

## Critique

**What is strong.** The two-task design isolates mechanism from difficulty better than most interpretability setups: same hops, same windows, same data size, different lookup. The link from score dynamics to staged learning is clean, and the "Reflexive is implemented symbolically" observation is the kind of finding a score-based lens should produce. The geometric construction is checkable in a trained model, and Figure 4B checks it. Both toy models trained in under an hour total.

**What is weak or unproven.**

- The "strong separation" in the robustness theorem is a comparison between two upper bounds. To show that Retrieval *stays* robust you need a lower bound on its discrepancy; the appendix computes the Retrieval gap at roughly its bound for short inputs, but the theorem as stated does not guarantee it. The Index bound is genuinely universal for single-frequency aligned-key mechanisms, which is the half of the separation that carries weight.
- The Retrieval bound is only valid while $\theta \lt \omega / 2n_0$. With the paper's angles that is about $n_0 \lt 145$ (author-computed), yet the empirical letter-task curve runs to 5,000. Past that range the bound says nothing, and the empirical survival needs a different explanation, plausibly multiple slow frequencies.
- Small inconsistencies: Figure 5A uses $\theta = 0.8$ for the Index layer, while the paper's own Table 1 gives the second layer's frequency as 0.866; the softmax lemma for Retrieval writes "angle $\theta = 2\pi/|\text{ALPH}|$" where the letter angle $\omega$ is meant; the letter-task description refers to the "first pair" when it means the last. None changes a conclusion.
- The LLM evidence covers one-hop proxies on three models that passed filters chosen after the fact, with Claude Sonnet 3.7 being an older model. It cannot separate "positional RoPE mechanisms alias" from "LLMs count tokens badly for many reasons".

**Missing ablation.** Rerun the number task with NoPE or with RoPE restricted to slow frequencies, and with a multi-frequency positional construction. If positional generalization improves with multiple incommensurate frequencies as the pigeonhole argument suggests, the story is confirmed at the mechanism level.

**What would change my mind.** A trained RoPE model that solves the number task with pure positional heads, keeps high accuracy at 10 times its training length, and shows a dominant-plane discrepancy that does *not* shrink like one over length squared. Or a symbolic-head model whose letter-task accuracy collapses at the length where its measured RoPE drift reaches half a letter step, which would show the theory is right in detail rather than just in direction.

Related posts: [A implies B: circuit analysis in LLMs](/blog/paper-reading/ai-interpretability/a-implies-b-circuit-analysis-in-llms-for-propositional-logical-reasoning) traces a multi-step lookup in a real model, and [long-context inference and RoPE scaling](/blog/machine-learning/inference-engineering/long-context-inference-rope-scaling-sinks-and-the-prefill-cost-curve) covers the engineering of stretching RoPE.

## References

- Urrutia, Alegría, Sanchez Macias, Salas, Calderon, Rojas. *Positional versus Symbolic Attention Heads: Learning Dynamics, RoPE Geometry, and Length Generalization.* NeurIPS 2026 poster; arXiv 2605.31558v1. [https://arxiv.org/abs/2605.31558](https://arxiv.org/abs/2605.31558). Venue page: [https://neurips.cc/virtual/2026/poster/152427](https://neurips.cc/virtual/2026/poster/152427).
- Barbero et al. *Round and round we go! What makes rotary positional encodings useful?* arXiv 2410.06205 (2024).
- Su et al. *RoFormer: Enhanced transformer with rotary position embedding* (2024).
- Pasten et al. *Continuity and isolation lead to doubts or dilemmas in large language models.* arXiv 2505.10606 (2025).
- [A implies B: circuit analysis in LLMs for propositional logical reasoning](/blog/paper-reading/ai-interpretability/a-implies-b-circuit-analysis-in-llms-for-propositional-logical-reasoning)
- [LLM circuit analyses are consistent across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale)
- [Long-context inference: RoPE scaling, sinks and the prefill cost curve](/blog/machine-learning/inference-engineering/long-context-inference-rope-scaling-sinks-and-the-prefill-cost-curve)
