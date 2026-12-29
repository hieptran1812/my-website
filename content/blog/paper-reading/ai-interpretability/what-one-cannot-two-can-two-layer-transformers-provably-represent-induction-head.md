---
title: "What One Cannot, Two Can: Two-Layer Transformers Provably Represent Induction Heads on Any-Order Markov Chains"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How a two-layer transformer with one attention head per layer can count k-symbol patterns in its context, why the MLP does the job a second head would do, and what the proof does not tell you about training."
tags: ["paper-reading", "neurips-2025", "mechanistic-interpretability", "induction-heads", "in-context-learning", "markov-chains", "transformer-theory", "attention"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "What One Cannot, Two Can: Two-Layer Transformers Provably Represent Induction Heads on Any-Order Markov Chains"
  authors: "Chanakya Ekbote, Marco Bondaschi, Nived Rajaraman, Jason D. Lee, Michael Gastpar, Ashok Vardhan Makkuva, Paul Pu Liang"
  venue: "NeurIPS 2025"
  url: "https://arxiv.org/abs/2508.07208"
---

> [!tldr]
> - An induction head that matches the last $k$ symbols, not just the last one, was previously built with three attention layers at one head each. This paper builds it with **two layers and one head per layer**, for every $k$.
> - The trick is in the MLP. Layer one only sees the previous $k$ symbols, and the MLP rebuilds the current window by filtering out the oldest symbol with a ReLU threshold and adding the current token back.
> - For first-order chains only, gradient descent on a heavily reduced version of the model provably learns the head.
> - Where it gets thin: the representation result is a hand-built set of weights, the training theorem never exercises the new MLP mechanism, and the experiments use binary alphabets.
>
> I read arXiv version 2 (2508.07208v2, dated 14 November 2025), which carries the NeurIPS 2025 footer. Numbers marked "author-computed" are mine.

## The problem: counting what followed a pattern

Suppose a model reads a stream of symbols produced by some unknown rule, and the rule only looks at the last $k$ symbols. The best thing to do, with no other knowledge, is to count. Find every earlier place where the same $k$ symbols appeared, note what came next each time, and predict those next symbols in proportion.

That counting procedure is the **conditional k-gram model**. The data source is a **$k$th-order Markov chain**: a process where the next symbol depends only on the previous $k$. Each training sequence gets a fresh transition table, drawn uniformly over the probability simplex, so nothing can be memorised across sequences and the answer has to come from the context.

![Figure 1 from Ekbote et al. (2025): the conditional k-gram model and the attention pattern of a kth-order induction head](/imgs/blogs/what-one-cannot-two-can-two-layer-transformers-provably-represent-induction-head-fig1.webp)

The paper's Figure 1 shows both halves. On the left, positions whose preceding $k$ tokens match the current context are found, and the symbols that follow them are tallied. On the right, a **$k$th-order induction head** is an attention layer whose weight at position $i$ is maximal exactly when the $k$ tokens before $i$ equal the last $k$ tokens of the sequence.

The estimator itself is a ratio of counts. For a sequence $x_0, \dots, x_T$ over an alphabet of size $S$:

$$
\hat{\pi}_k(s) = \frac{\sum_{i=k}^{T} \mathbb{1}[x_i = s,\; x_{i-1} = x_T,\; \dots,\; x_{i-k} = x_{T-k+1}]}{\sum_{i=k}^{T} \mathbb{1}[x_{i-1} = x_T,\; \dots,\; x_{i-k} = x_{T-k+1}]}
$$

Here $s$ is a candidate next symbol, $T$ is the index of the current token, and $\mathbb{1}[\cdot]$ is one when the condition holds and zero otherwise. The denominator counts matching contexts, and the numerator counts those followed by $s$. The formula is undefined when the current context never appeared before.

### Why depth is the question

A lot of earlier work asked how many layers this needs. The paper summarises the state of play like this.

| Setting | Best known before this paper | Source cited by the authors |
| --- | --- | --- |
| $k = 1$, one layer, one head | Not possible unless the width is exponentially larger | Sanford et al. |
| $k = 1$, two layers, one head | Possible | Bietti, Edelman, Nichani and coauthors |
| General $k$, two layers | Needs a number of heads that grows with $k$ | Nichani et al. |
| General $k$, three layers, one head | Possible | Rajaraman et al. 2024 |

The open cell is general $k$, two layers, one head each. That is the cell this paper fills, and the title's "one cannot, two can" refers to layers. For the related question of *which* algorithm a shallow model picks when several fit the data, see my read of [From Shortcut to Induction Head](/blog/paper-reading/ai-interpretability/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in).

## The model being analysed

The architecture is a standard causal transformer with a few specific choices, and the choices matter for the proof.

- **Relative positional encodings** in the Shaw and Transformer-XL style. A vector that depends on the distance $i$ is added to keys, and another to values.
- **Softmax attention**, followed by an MLP with ReLU, layer normalisation and skip connections.
- **A modified layer norm** that returns $v / \lVert v \rVert_2$. The authors get this from the usual layer norm by concatenating a vector with its negation, so the mean is zero.
- **A ReLU at the output** in place of the final softmax, so the logits can literally be frequencies.
- **Embedding width** $6S + 3$, where each token starts as a one-hot vector placed in one block and every other block is free working memory.

That last point is the key to reading the construction. The embedding is partitioned like a set of registers. Each step writes its result into an empty register and leaves the others untouched, because the skip connection carries them forward.

So when you read "the MLP computes $u_n$", picture a small straight-line program writing into a new slot.

## The idea in one picture: two summaries per position

Every position $n$ needs two summaries of its neighbourhood.

- $u_n$, the **current window**: symbols at positions $n, n-1, \dots, n-k+1$.
- $v_n$, the **previous window**: symbols at positions $n-1, \dots, n-k$.

The query comes from the last position and asks "what is my current window". Each earlier position $i$ advertises its previous window, which is the context that *produced* the symbol $x_i$. If the two agree, position $i$ is a witness, and its value is the symbol $x_i$.

So the second attention layer matches $u_T$ against every $v_i$ and averages the matching symbols. That average is exactly the k-gram estimate.

![Worked example: the second attention layer weights only the positions whose previous two symbols equal the last two symbols of the sequence](/imgs/blogs/what-one-cannot-two-can-two-layer-transformers-provably-represent-induction-head-1.webp)

Take the alphabet $\{A, B, C\}$, $k = 2$, and the sequence `A B C A B B A B`. The last two symbols are `A B`. Positions 2 and 5 are preceded by `A B`, and they hold `C` and `B`, so counting predicts each with probability one half. The figure shows how soft attention approaches that answer, and the numbers in it are author-computed.

### Encoding a window as a single vector

The window has to be a vector, and order matters: `A B` and `B A` must differ. The paper uses a weighted sum of one-hot vectors, with weights growing by a factor of three per step back:

$$
v_n = \frac{\sum_{i=1}^{k} 3^{i} \, e_{x_{n-i}}}{\sum_{i=1}^{k} 3^{i}}, \qquad u_n = \frac{\sum_{i=0}^{k-1} 3^{i} \, e_{x_{n-i}}}{\sum_{i=0}^{k-1} 3^{i}}
$$

Here $e_s$ is the one-hot vector of symbol $s$, and $i$ is the distance back from position $n$. In $v_n$ the distance-$i$ symbol gets weight proportional to ${3}^{i}$. In $u_n$ the same pattern is shifted by one, so position $n$ itself takes the smallest weight.

The point of the two formulas is that they agree when they should. If the previous window of position $i$ holds the same symbols in the same order as the current window of position $n$, then $v_i = u_n$ exactly. A base of three, rather than one, keeps the encoding unambiguous: each power exceeds the sum of all smaller ones, so you can read the window back symbol by symbol, much like digits in a number.

This is also something attention produces for free. Give the key at distance $i$ a positional bias of $i \log 3$ and the softmax over the allowed distances yields weights proportional to ${3}^{i}$. A large constant $\kappa$ added to the bias of the allowed distances pushes every other distance to zero.

### A note on where the learned model lands

The authors say this weighting was suggested partly by what trained models do.

![Figure 2 from Ekbote et al. (2025): learned layer-one and layer-two attention maps for third-order chains next to the optimal map](/imgs/blogs/what-one-cannot-two-can-two-layer-transformers-provably-represent-induction-head-fig2.webp)

In the paper's Figure 2, a two-layer single-head model trained on third-order chains has layer-one attention that rises along the first three sub-diagonals and drops to nearly zero beyond them. That is the qualitative shape of the construction. The layer-two map resembles the ideal matching pattern, with extra mass in the first column that the ideal map does not have (my reading of the figure).

## Warm-up: two heads do it easily

Before the single-head result, the paper proves an easier one (Theorem 2). Give layer one **two** heads. The first attends to distances $0$ through $k-1$ and produces $u_n$. The second attends to distances $1$ through $k$ and produces $v_n$.

Layer two is then a plain matching head: the query is $u_T$, the keys are the $v_i$, the values are the symbols. The authors point out a tidy tradeoff: the earlier three-layer, one-head construction becomes two layers with a widest layer of two heads. Depth bought one extra head.

| Construction | Layers | Widest layer | Who builds the current window $u_n$ | Who builds the previous window $v_n$ |
| --- | --- | --- | --- | --- |
| Rajaraman et al. | ${3}$ | ${1}$ head | Attention layer one | Attention layer two |
| This paper, warm-up | ${2}$ | ${2}$ heads | Head one of layer one | Head two of layer one |
| This paper, main result | ${2}$ | ${1}$ head | The MLP | The single head of layer one |

The remaining question is the last row. One head gives one weighting over one set of distances. How can the model get both windows?

## The main result: let the MLP rebuild the window

**Theorem 3** says the conditional k-gram model can be represented with two layers, one head each, MLP blocks, relative positional encodings and layer normalisation, at width $6S + 3$.

The single head produces $v_n$, the previous window. The current window differs from it in exactly two ways: it gains the current token, and it loses the oldest one. The current token is already in the residual stream. So the whole problem reduces to one thing: **find out which symbol sits at distance $k$**, using only the blurred sum $v_n$.

### Step 1: a threshold that picks out the oldest symbol

Because the weights triple with each step back, the oldest symbol's weight is bigger than all the others combined:

$$
3^{k-1} > \sum_{j=1}^{k-1} 3^{j-1} = \frac{3^{k-1} - 1}{2}
$$

Divide both sides by $C = \sum_{j=0}^{k-1} 3^j$ and you get the normalised weights inside $v_n$. The farthest symbol carries ${3}^{k-1}/C$, and every other symbol together carries less than half of that. So a threshold at ${3}^{k-1}/(2C)$ separates them.

![The oldest symbol in a three-symbol window outweighs the two nearer ones together, so a single threshold isolates it](/imgs/blogs/what-one-cannot-two-can-two-layer-transformers-provably-represent-induction-head-2.webp)

For $k = 3$ the layer-one weights are one thirteenth, three thirteenths and nine thirteenths (author-computed). The threshold is nine twenty-sixths, about ${0.346}$. The nearer two symbols sum to about ${0.308}$, so even if they are the same letter they stay below the line.

The first MLP layer implements this literally. Its weight matrix stacks the vocabulary's one-hot vectors, so it reads off the coefficient of each symbol in $v_n$. The bias subtracts the threshold, ReLU zeroes everything negative, and layer norm rescales the single survivor to one:

$$
\hat{c} = \mathrm{LN}\Big(\mathrm{ReLU}\big(A v_n - \tfrac{3^{k-1}}{2C}\,\mathbf{1}\big)\Big) = e_{x_{n-k}}
$$

Here $A$ is the $S \times S$ matrix whose rows are the one-hot vectors, $\mathbf{1}$ is the all-ones vector, and $\mathrm{LN}$ is the unit-norm layer norm. The answer is one-hot because only one coefficient can clear the threshold. If the same symbol also appears at nearer distances, its coefficient only grows, so the proof still holds.

### Step 2: reassemble the current window

With the oldest symbol in hand, the next layer is linear bookkeeping:

$$
u_n = \frac{1}{C}\, e_{x_n} + 3\, v_n - \frac{3^{k}}{C}\, e_{x_{n-k}}
$$

Multiplying $v_n$ by three shifts every symbol's exponent up by one, which turns "distance $i$" weights into the weights $u_n$ wants. The shifted sum now includes the oldest symbol at weight ${3}^{k}/C$, which does not belong, so the third term removes it. The first term adds the current token at weight ${1}/C$.

![The MLP rebuilds the current window from the layer-one summary, the dropped oldest symbol and the current token](/imgs/blogs/what-one-cannot-two-can-two-layer-transformers-provably-represent-induction-head-3.webp)

Check it on the running example at position 7, with $k = 2$ and $C = 4$ (author-computed). Layer one saw $v_7$, which puts ${0.25}$ on `A` and ${0.75}$ on `B`. The threshold is ${0.375}$, so the oldest symbol is `B`, correctly the symbol at position 5.

Then $u_7$ is the current `B` at ${0.25}$, plus three times $v_7$, minus `B` at ${2.25}$. That leaves `A` at ${0.75}$ and `B` at ${0.25}$. This is the window "`B` now, `A` one step back", as required.

The main text uses three MLP layers. Appendix B.2 gives a two-layer MLP version with slightly fewer parameters.

### Step 3: match windows with a soft maximum

After the MLP, each position carries both unit vectors, $u_n / \lVert u_n \rVert$ and $v_n / \lVert v_n \rVert$. Layer two computes their inner product and multiplies it by a large constant. For unit vectors the inner product equals $1 - \tfrac{1}{2}\lVert a - b \rVert^2$, so it is maximal exactly when the windows are identical.

There is a catch at the start of the sequence. Position 1 has only half a window, `A`, and its direction is *closer* to the query than most full windows are. In the running example its squared distance to the query is about ${0.10}$, against ${0.80}$ for the nearest full-window impostor (author-computed).

The construction handles this with a second signal. A scalar $Z_i$ rides along in the embedding and records how much window position $i$ has. The attention logit between query position $n$ and key position $i$ is then:

$$
\text{score}(n, i) = \kappa \left( Z_i Z_n + \frac{\langle v_i, u_n \rangle}{\lVert v_i \rVert \, \lVert u_n \rVert}\cdot 2 \right)
$$

Here $\kappa$ is the sharpness constant. Positions with a truncated window have smaller $Z_i$, so they lose by a margin that the similarity term cannot make up. In the limit $\kappa \to \infty$, attention becomes uniform over the matching positions, the values are one-hot symbols, and the output is the count ratio from the first section.

I should flag a slip here. Appendix A states that $Z_n = 3^{k+1}/5$ for positions with a full window. From the paper's own weights and value embeddings, I get $Z_n = 3(3^k+1)/4$, which gives ${3}$ at $k = 1$, where the stated formula gives ${1.8}$ (author-computed). The property the proof needs, that $Z$ is strictly larger with a fuller window, still holds, so I read this as a typo-level error and not a broken result.

## What the price of sharpness is

Exactness needs $\kappa \to \infty$. At finite $\kappa$ the impostors keep some weight. In the running example, at $\kappa = 5$ the prediction is ${0.504}$ for `B`, ${0.495}$ for `C` and ${0.001}$ for `A`. At $\kappa = 10$ it is correct to four decimals (author-computed).

The margin shrinks with $k$. The paper states that for a full-window mismatch the two unit vectors differ by at least $1/(2 \cdot 3^k)$. The attention penalty scales with the *square* of that distance, so to keep each impostor below one thousandth of a match you need $\kappa$ of roughly $\ln(1000)\,(2 \cdot 3^k)^2$ (author-computed, worst case).

![The number of bits needed to write the attention strength rises along a straight line as the Markov order grows](/imgs/blogs/what-one-cannot-two-can-two-layer-transformers-provably-represent-induction-head-4.webp)

That constant grows by a factor of nine per extra order, but its *bit length* grows only linearly, by about ${3.2}$ bits per step. This lines up with the paper's statement that $\Omega(\log T + k)$ bits per parameter suffice for an additive error of $O(1/T)$, where $T$ is the sequence length. It also explains why exactness on paper does not imply an easy optimisation target: the required logit scale is large already at modest $k$.

### Parameter counts

The paper's Table 1 gives $9(6S+3)^2 + (6S+3)(2T + 2S + 9)$ for this construction, against $15(6S+3)^2 + (6S+3)(3T + 2S + 10)$ for the three-layer one. For a binary alphabet and $T = 64$ that is about ${4.1}$ thousand parameters against ${6.5}$ thousand (author-computed).

One small inconsistency: summing the rows of the paper's appendix table for the three-layer model gives $3T + 2S + 12$, not $+10$. The gap is a few dozen parameters and changes nothing.

## Can gradient descent find it?

A representation theorem says good weights exist. It does not say training reaches them. Section 5 takes a first step, and only for **first-order** chains.

The authors reduce the model to two kinds of trainable parameters: the scalar positional biases $p_i$ in layer one, and one attention strength $a_2$ in layer two. Everything else is fixed at good values, including an MLP that is *assumed* to output the correct $u_n$. Training has two stages.

| Stage | Trained | Layer norm in the MLP | What it achieves |
| --- | --- | --- | --- |
| ${1}$ | Positional scalars $p$ | Removed | Layer one locks onto the previous token |
| ${2}$ | Attention strength $a_2$ only | Restored | Layer two sharpens onto matching positions |

**Theorem 4** states that, with a sequence long enough (polynomial in $S$ and $1/\gamma$), there are learning rates and step counts for which the trained parameters $\hat{\theta}$ satisfy:

$$
L(\hat{\theta}) - L^{\ast} \lesssim \frac{\log(T+1)}{(T+1)^{c\gamma}}
$$

Here $L$ is the next-token cross-entropy, $L^{\ast}$ is the loss of the true transition kernel, $\gamma$ is a lower bound on how non-degenerate the transitions are, and $c$ is a constant independent of $\gamma$ and $S$. The excess loss vanishes as the context grows. A companion result extends this to a transition matrix outside the training draw, provided every entry is at least $\gamma / S$.

The limit of this result is important. For $k = 1$, the current window is just the current token, which the skip connection already supplies. So the MLP trick that makes the representation theorem new plays no role in the training theorem.

The appendix adds a perturbative analysis for general $k$, but it uses the **two-head** variant, assumes one head is already optimal, and takes the sharpness constant to be small enough for a first-order Taylor step. It says nothing direct about single-head training at $k \gt 1$.

## Experiments

The experiments are small: binary-alphabet Markov sources, sequence lengths 8, 32 or 64, widths 32 to 128, a GPT-2 style codebase, grid-searched optimiser settings, and five repetitions on one A100.

### One layer against two

![Figure 17 from Ekbote et al. (2025): a one-layer transformer attends along the diagonal instead of the matching pattern](/imgs/blogs/what-one-cannot-two-can-two-layer-transformers-provably-represent-induction-head-fig4.webp)

In the paper's Figure 17, a one-layer model on a second-order chain puts its attention on the two or three lower diagonals. The ideal pattern in the middle panel is nothing like that. The authors' Table 2 puts numbers on it.

| Layers | Excess cross-entropy over the true source |
| --- | --- |
| ${1}$ | ${0.131 \pm 0.000}$ |
| ${2}$ | ${0.100 \pm 0.003}$ |

The direction is as expected. The size is less convincing than the attention maps: the two-layer model removes about a quarter of the excess loss (author-computed), and ${0.100}$ is left.

Some of that remainder must be unavoidable, since even perfect counting on a short context has estimation error. The paper does not report the loss of the exact k-gram estimator, so we cannot tell how much of ${0.100}$ is the model's fault.

![Figure 14 from Ekbote et al. (2025): learned layer-two attention on a third-order chain next to the ideal map and their difference](/imgs/blogs/what-one-cannot-two-can-two-layer-transformers-provably-represent-induction-head-fig3.webp)

The third-order maps are the better evidence. In this example the learned layer-two attention reproduces much of the blocky structure of the ideal map, with visible differences near the first column.

### Noise and precision

Two robustness tests use second-order chains with the two-layer, single-head model.

| Noise level | Loss gap under random token substitution | Loss gap under mixing in random transitions |
| --- | --- | --- |
| ${0.0}$ | ${0.10}$ | ${0.100}$ |
| ${0.1}$ | ${0.15}$ | ${0.101}$ |
| ${0.25}$ | ${0.18}$ | ${0.141}$ |
| ${0.5}$ | ${0.21}$ | ${0.181}$ |

Token substitution hurts more, which fits the mechanism: a wrong token corrupts every window that contains it, so up to $k + 1$ matches are damaged at once (my explanation, not the paper's).

The quantisation study reports the Frobenius distance between the ideal and learned layer-two maps: ${4.61}$ at 2 bits, ${4.58}$ at 4, ${3.86}$ at 8 and ${3.77}$ at 32. Note the baseline: even at full precision the distance is large. If those maps are ${32} \times {32}$, a distance of ${3.77}$ means a typical row differs by about ${0.67}$ in Euclidean norm (author-computed, assuming that size). So the table shows that 8 bits lose little *relative to the trained model*, not that the trained model is close to ideal.

## What is strong, what is weak

**Strong.** The representation result is clean and answers a precise open question. The threshold argument is short enough to verify by hand, and it gives the MLP a concrete job. For interpretability work, that is the useful lesson: an induction circuit does not have to live only in attention heads, so a head-only analysis such as ablating attention patterns can miss half of the computation.

**Weak.** These are the points I would push on.

- The construction relies on a modified layer norm, relative positional encodings on keys and values, and a ReLU output. Standard pretrained models with rotary embeddings and softmax outputs are a different object.
- Widths of $6S + 3$ scale with the alphabet. For a real vocabulary of tens of thousands of symbols, "compact" is relative.
- There is no evidence that trained models use the oldest-symbol subtraction. The layer-one maps match the attention half of the construction, and nothing probes the MLP half.
- The two-layer, single-head setup is never compared against the three-layer one in training, so the depth saving is a theorem about existence only.
- "Tightest" means tight in layers for this architecture. One layer is ruled out by prior work for $k = 1$, not by a new lower bound here.

**What would change my mind.** A probe on a trained two-layer, single-head model at $k = 3$ showing that the MLP output linearly encodes the symbol at distance $k$, and that ablating that direction destroys the matching pattern in layer two. That would move the construction from "weights that exist" to "what training does". If instead the trained model keeps enough window information through superposition or partial matching, the theorem stays true and the mechanism story does not transfer.

## When to care about this result

Use it if you study in-context learning theory: it closes the gap between two and three layers for higher-order Markov sources. Use it too if you reverse-engineer small models, as a concrete hypothesis about MLPs cooperating with induction heads.

Do not use it to predict how large language models count n-grams. The paper's alphabet is binary in its experiments, its training analysis is first-order, and its weights are hand-built. The same caution applies to any [circuit claim derived from a construction](/blog/paper-reading/ai-interpretability/everything-everywhere-all-at-once-is-mechanistic-interpretability-identifiable): more than one circuit can explain the same behaviour, and the authors say as much about their own.

## References

- Ekbote, Bondaschi, Rajaraman, Lee, Gastpar, Makkuva, Liang. *What One Cannot, Two Can: Two-Layer Transformers Provably Represent Induction Heads on Any-Order Markov Chains.* NeurIPS 2025. [arXiv:2508.07208](https://arxiv.org/abs/2508.07208).
- [From Shortcut to Induction Head](/blog/paper-reading/ai-interpretability/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in), on which algorithm a small model learns.
- [Bilinear MLPs enable weight-based mechanistic interpretability](/blog/paper-reading/ai-interpretability/bilinear-mlps-enable-weight-based-mechanistic-interpretability), another case where the MLP carries interpretable computation.
- [Is mechanistic interpretability identifiable?](/blog/paper-reading/ai-interpretability/everything-everywhere-all-at-once-is-mechanistic-interpretability-identifiable), on why one circuit explanation is rarely the only one.
