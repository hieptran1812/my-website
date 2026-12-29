---
title: "From Shortcut to Induction Head: How Data Diversity Shapes Algorithm Selection in Transformers"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Why a one-layer transformer picks a positional shortcut or a real induction head, the one ratio that the paper's theory says decides it, and where the measurements do not follow that ratio."
tags: ["paper-reading", "neurips-2025", "mechanistic-interpretability", "induction-heads", "shortcut-learning", "out-of-distribution", "training-data", "in-context-learning"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "From Shortcut to Induction Head: How Data Diversity Shapes Algorithm Selection in Transformers"
  authors: "Ryotaro Kawata, Yujin Song, Alberto Bietti, Naoki Nishikawa, Taiji Suzuki, Samuel Vaiter, Denny Wu"
  venue: "NeurIPS 2025"
  url: "https://arxiv.org/abs/2512.18634"
---

> [!tldr]
> - A transformer asked to copy "the token after the trigger" can solve its training data in two ways: find the trigger again (an **induction head**) or memorize which position to look at (a **positional shortcut**). Both score perfectly in training. Only the first survives a change of layout.
> - For a one-layer model trained with one large gradient step on each weight matrix, the paper proves that one number picks the winner: the **max-sum ratio** of the training gap distribution, with a threshold of order one over the number of trigger types.
> - The most useful practical claim is that shifting training toward longer gaps lowers the ratio far faster than merely widening the range of short ones.
> - Where it gets shaky: in the paper's own accuracy heatmaps, sliding a fixed-width gap window to longer lengths lowers the ratio *and* lowers accuracy. The theory is about thresholds with unknown constants, not a predictor of the measured map.
>
> I read the arXiv version (2512.18634v1, listed there as NeurIPS 2025). Numbers marked "author-computed" are mine, derived from the paper's formulas or heatmap cells.

## Two algorithms that training cannot tell apart

Suppose every training sequence looks like this: some filler, a special **trigger** token, an answer token, more filler, and the trigger again. The model must now name the answer. You would solve it by searching backwards for the trigger and reading what came next.

A model has a lazier option. If the two filler stretches are always the same length, the answer always sits at the midpoint of the sequence. "Look at position $(T+1)/2$" then gets every training example right without ever reading the trigger.

![Token strips for a training sequence and a test sequence, showing the positional rule and the induction rule landing on the same answer in training and on different answers at test time](/imgs/blogs/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in-1.webp)

The bottom strip keeps the total length but uses gaps of one and five, so only the induction rule still finds the answer.

![Figure 1 from Kawata et al. (2025): equal gaps in pretraining allow both a positional shortcut and an induction head, while unequal gaps at test time break the shortcut](/imgs/blogs/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in-fig1.webp)

The [induction head](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) is the textbook circuit for in-context copying. What this paper adds is an account of *when training produces it*, as a function of the data, with a proof rather than a curve.

## The setup, stripped to what matters

### The data

A sequence is built from a vocabulary of $N$ tokens. The first $N_{\text{trg}}$ of them are triggers, and the rest are ordinary tokens. To sample one sequence:

1. Pick a trigger $t$ and an output token $o$.
2. Write $\ell_1$ random filler tokens, then $t, o$, then $\ell_2$ random filler tokens, then $t, o$.
3. The model sees everything up to the second $t$ and must predict the final $o$.

In **pretraining** the two gaps are always equal, $\ell_1 = \ell_2 = \ell$, and $\ell$ is drawn from a distribution $\mathcal{D}_\ell$. So the input has length $T = 2\ell + 3$ and the correct token sits at position $\ell + 2 = (T+1)/2$. The shortcut is valid on every pretraining sequence.

**Out-of-distribution (OOD) generalization** is defined strictly: the model must pick the right token for *every* pair $(\ell_1, \ell_2)$ that fits in the context, including unequal ones. A shortcut can never pass that.

### The model

The network is a single attention layer with no MLP:

$$
f(X_{1:t}) = W_V \, X_{1:t} \, \mathrm{Softmax}\!\left(X_{1:t}^{\top} W_{KQ} \, x_t\right)
$$

Here $X_{1:t}$ stacks the input vectors $x_1, \dots, x_t$, the matrix $W_{KQ}$ is a tied key-query form that scores how much the last token attends to each earlier one, and $W_V$ maps the attended mixture to vocabulary logits. The MLP is absorbed into $W_V$.

Each input vector is three one-hot blocks concatenated:

$$
x_t = \begin{pmatrix} p_t \\ e_{z_t} \\ e_{z_{t-1}} \end{pmatrix} \in \mathbb{R}^{L + 2N}
$$

The first block $p_t$ marks the position (context length at most $L$), the second marks the current token, and the third marks the **previous** token. That third block is a deliberate shortcut of the authors' own, and they say so. A real induction circuit needs two layers, one to write "my previous token was X" into each position and one to match on it. Baking it into the embedding does the first layer's job for free, so the single layer only has to learn the match.

### The training rule

Training is not ordinary SGD. Starting from zero weights, the model takes **one** large gradient step on $W_V$ using one batch, then one large step on $W_{KQ}$ using a second batch, and stops. This "early-phase" simplification is standard in feature-learning theory. After one step from zero, the gradient is a sum of outer products of embedding vectors, which is exactly the form of an associative memory.

The payoff is that you can read the circuit off the weights.

| Choice | What it buys | What it costs |
| --- | --- | --- |
| One attention layer, no MLP | Closed-form gradients | No depth-dependent circuit formation |
| Previous token in the embedding | Induction becomes a one-layer match | The hardest half of induction is assumed |
| Absolute one-hot positions | Shortcut is easy to write down | Says little about relative position schemes |
| One step per matrix | Weights are interpretable | Not how models are trained |

## Reading the circuit off the weights

Take the simplest case: one trigger $w$, and a gap that is always $\ell$. After the two steps, ignoring cross terms, the key-query matrix behaves like the sum of two memories:

$$
W_{KQ} \;\propto\; \underbrace{T(\ell)^{-1} \,(p_{\ell+2} + p_{\ell+3}) \; p_{T(\ell)}^{\top}}_{\text{positional shortcut}} \;+\; \underbrace{T(\ell)^{-1}\, e^{\text{prev}}_{w} \; e^{\top}_{w}}_{\text{induction head}}
$$

I have compressed the block-vector notation of the paper's equation (3.2) into outer products. $p_i$ is a position one-hot, $e_w$ is the current-token one-hot for the trigger (the query side), $e^{\text{prev}}_w$ is the previous-token one-hot (the key side), and $T(\ell) = 2\ell + 3$ is where the second trigger lands.

- **The first term** says: when the query is at position $T(\ell)$, attend to positions $\ell+2$ and $\ell+3$. Position $\ell+2$ holds the answer directly; position $\ell+3$ holds it in its previous-token slot.
- **The second term** says: when the query token is the trigger, attend to any position whose *previous* token was that trigger. That is induction.

The model has both. Which one wins is a contest of magnitudes, and the two terms respond differently to data.

The paper shows this in a small trained model with $N = 16$ and two triggers, plotting the learned $W_{KQ}$.

![Figure 2 from Kawata et al. (2025): learned key-query matrices when the gap is always three, and when it varies across several lengths](/imgs/blogs/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in-fig2.webp)

On the left, gap fixed at three, one bright cell links position nine to position five. On the right, that single cell has become a short diagonal of weaker cells (position $k$ to position $(k+1)/2$, one per gap length), and the bright cells that remain are in the trigger block. That is the induction component.

One inconsistency to flag: the right panel's caption and token header describe gaps drawn uniformly from $\{3,4,5,6\}$, while Example 2 and the bullet under the figure say $\mathrm{Unif}([3:8])$. The picture itself shows four gap lengths.

## The max-sum ratio

### Why diversity hurts the shortcut and not induction

Let $\ell$ be random with probability $q_\ell$. Each value writes its own positional memory, from its own query position $T(\ell)$ to its own targets. These are different one-hot directions, so they **do not add up**. The strongest single one has size about $\max_\ell q_\ell / T(\ell)$.

The induction term is the same direction for every $\ell$: trigger to "previous was trigger". All the contributions stack, giving size about $\sum_\ell q_\ell / T(\ell)$.

It is the difference between ten people each writing a different phone number on a whiteboard and ten people each underlining the same word. Since $T(\ell)$ grows like $\ell$, the ratio of the two strengths is

$$
R(\mathcal{D}_\ell) = \frac{\max_{\ell \in S} \ell^{-1} q_\ell}{\sum_{\ell \in S} \ell^{-1} q_\ell}
$$

where $S$ is the support of $\mathcal{D}_\ell$, the set of gap lengths that actually occur. This is the **max-sum ratio**. It is one when a single gap length occurs and falls as the mass spreads out.

### The trigger count

With $N_{\text{trg}}$ trigger types, there is one induction memory per trigger, and each receives only a $1/N_{\text{trg}}$ share of the data. Positional memories ignore which trigger appeared, so they are not diluted. The induction side is therefore weakened by exactly the factor $N_{\text{trg}}$, which gives the threshold its form.

### A worked example

Compare a fixed gap of three with gaps spread evenly over three to eight, using the scaling above with all constants dropped (author-computed).

```python
def strengths(gaps, n_trg):
    q = 1.0 / len(gaps)                      # uniform over gap lengths
    w = [q / (2 * l + 3) for l in gaps]      # weight 1/T(l), T = 2l + 3
    shortcut = max(w)                        # positional memories do not stack
    induction = sum(w) / n_trg               # shared direction, split by trigger
    return shortcut, induction

for gaps in ([3], list(range(3, 9))):
    for n in (1, 4):
        s, i = strengths(gaps, n)
        print(f"gaps {gaps[0]}..{gaps[-1]}  triggers {n}:  "
              f"shortcut {s:.4f}  induction {i:.4f}")
```

With one trigger, spreading the gaps drops the shortcut from 0.111 to 0.0185, a factor of six, while induction falls only from 0.111 to 0.0762. With four triggers, the fixed-gap case has induction at 0.028 against a shortcut of 0.111, and the spread case is a near tie, 0.0190 against 0.0185.

![Bar chart comparing positional memory and induction signal strengths for a fixed gap of three and for gaps spread over three to eight, with four trigger types](/imgs/blogs/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in-2.webp)

## What is actually proved

**Theorem 5 (infinite data).** Run the two-step algorithm on the population loss with $\eta_V \lesssim 1$ and $\eta_V \eta_{KQ} \gtrsim (N^3 / N_{\text{trg}}^3)\log N$, and assume $N_{\text{trg}} = o(N^{1/3})$. Then there are thresholds $\epsilon_1, \epsilon_2 = \Theta(N_{\text{trg}}^{-1})$ such that:

$$
R(\mathcal{D}_\ell) < \epsilon_1 \;\Rightarrow\; \text{generalizes OOD}, \qquad R(\mathcal{D}_\ell) > \epsilon_2 \;\Rightarrow\; \text{some OOD input fails}
$$

The symbols $\eta_V$ and $\eta_{KQ}$ are the two learning rates, and $\lesssim$, $\gtrsim$ and $\Theta$ hide constants.

**Theorem 6 (finite data)** gets the same two-sided statement with high probability, given enough samples for each step. The required sample counts depend on the gap distribution through sums such as $\sum_\ell \sqrt{q_\ell}$, so very spread-out distributions need more data, which is a cost the headline ratio does not show.

Three things are worth reading carefully.

1. **There is a gap between the thresholds.** Below $\epsilon_1$ you succeed, above $\epsilon_2$ you fail, and in between the theorem is silent. Because both are $\Theta(N_{\text{trg}}^{-1})$, the statement pins down the scaling, not a number you can plug in.
2. **Failure means existence of a failing input.** "Does not generalize" says there is some OOD sequence that breaks the model, not that accuracy collapses.
3. **The learning rates do not match the experiments.** The theorem asks for $\eta_V \lesssim 1$, while Section 4.1 trains with $\eta_V = 10^3$ and $\eta_{KQ} = 10^4$. The loss may be normalized differently there, but the paper does not say.

## Widen the range, or move it?

The ratio depends on where the mass sits as well as how wide it is, because each probability is weighted by $1/\ell$. For a uniform window of $K$ consecutive gaps starting at $\ell_0$:

$$
R(\ell_0, K) = \frac{\ell_0^{-1}}{\sum_{k=0}^{K-1} (\ell_0 + k)^{-1}}
$$

Start at $\ell_0 = 1$ and the denominator is a harmonic number, growing like $\log K$. Then $R \sim 1/\log K$, and reaching order $1/N_{\text{trg}}$ needs $K \gtrsim e^{N_{\text{trg}}}$ distinct lengths. Start instead at $\ell_0$ of order $N_{\text{trg}}$, and a window of width of order $N_{\text{trg}}$ is enough.

![Line chart of the max-sum ratio against window width for windows starting at gap one, four and eight, with reference lines at one quarter and one eighth](/imgs/blogs/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in-3.webp)

Plugging in numbers makes the exponential concrete (author-computed, with the threshold taken to be exactly $1/N_{\text{trg}}$, which the theorem does not promise):

| Window starts at | Width needed, four triggers | Width needed, eight triggers |
| --- | --- | --- |
| gap one | 31 lengths (up to gap 31) | 1674 lengths (up to gap 1674) |
| gap three | 8 lengths (up to gap 10) | 34 lengths (up to gap 36) |
| gap eight | 5 lengths (up to gap 12) | 13 lengths (up to gap 20) |

Going from four to eight triggers costs a 54-fold wider window if you start at gap one, and less than a 3-fold wider one if you start at gap eight.

### The cheapest distribution

Longer sequences cost more, roughly quadratically for attention. So the authors ask: which $\mathcal{D}_\ell$ meets the ratio constraint with the least expected forward-pass cost? This is a linear program,

$$
\min_{q \ge 0,\ \sum q_\ell = 1} \; \sum_{\ell=1}^{U} q_\ell \, \ell^2 \quad \text{subject to} \quad R(q) \le N_{\text{trg}}^{-1}
$$

Proposition 8 says the unique optimum is $q_\ell \propto \ell$ for $\ell = 1, \dots, N_{\text{trg}}$ and zero beyond. The constraint caps each $q_\ell / \ell$ at a $1/N_{\text{trg}}$ share of the total, so you need at least $N_{\text{trg}}$ distinct lengths, and the cheapest ones are the shortest. Making $q_\ell$ proportional to $\ell$ fills every cap exactly.

The cost is $E[\ell^2] = N_{\text{trg}}(N_{\text{trg}}+1)/2$, which is 10 for four triggers. A uniform window from one to 31 also meets the constraint, at a cost of 336 (both author-computed).

Two caveats that I would not skip. The constraint uses $1/N_{\text{trg}}$ exactly, whereas the theorem only gives $c/N_{\text{trg}}$ for an unknown $c$. If $c \lt 1$, the "optimal" distribution can sit on the wrong side of the line. And the case $N_{\text{trg}} = 1$ is degenerate: the optimum is a point mass at gap one, with $R = 1$, which is precisely the zero-diversity distribution that the rest of the paper says produces a shortcut. The constraint is vacuous there.

## Experiments in the theoretical setting

The first experiments use the exact one-layer model, 8192 training examples and 1024 OOD test examples. Training gaps are uniform on $[\ell_{\min}, \ell_{\max}]$. Test sequences keep a total of $2\ell$ filler tokens but split them unequally. The vocabulary size for this figure is not stated.

![Figure 3 from Kawata et al. (2025): out-of-distribution accuracy over the minimum and maximum training gap, for four and eight trigger types](/imgs/blogs/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in-fig3.webp)

Two effects are unmistakable. Along any row, increasing $\ell_{\max}$ takes accuracy from low values to much higher ones. And doubling the triggers pushes the bright region to the right.

| Row with minimum gap three | maximum gap 4 | 7 | 9 | 12 | 15 |
| --- | --- | --- | --- | --- | --- |
| Max-sum ratio (author-computed) | 0.571 | 0.305 | 0.251 | 0.208 | 0.183 |
| OOD accuracy, four triggers | 25.0% | 71.2% | 95.2% | 100.0% | 99.6% |
| OOD accuracy, eight triggers | 27.8% | 20.7% | 42.5% | 81.7% | 89.8% |

With four triggers the model is near-perfect once the ratio is around 0.25, which is a pleasant match with $1/N_{\text{trg}}$. With eight, $1/8 = 0.125$ is not reached anywhere on this row, yet accuracy climbs to 89.8 percent. By my reading of the rows, doubling the triggers lowers the ratio needed for roughly 80 percent accuracy by a factor nearer 0.7 than 0.5. The constants are doing real work, and finite sizes make "threshold" a soft idea.

### The ratio does not collapse the data

Here is the test I would have liked the authors to run. If $R$ were the control variable, cells with equal $R$ should have similar accuracy. Take every window of five consecutive gaps (width held fixed), slide it right, and read the four-trigger accuracy from the paper's Figure 3 (the $R$ values are author-computed).

![Two stacked line charts: the max-sum ratio falls as a fixed-width gap window slides to longer gaps, while measured out-of-distribution accuracy also falls](/imgs/blogs/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in-4.webp)

The ratio drops from 0.305 (window three to seven) to 0.234 (window eleven to fifteen), which the theory counts as *more* diverse. Accuracy drops from 71.2 percent to 42.7 percent. The diagonal of the map, width two, does the same: 25.0 percent at gaps three and four, 6.7 percent at gaps fourteen and fifteen.

This does not contradict Theorem 5. The theorem is about thresholds, the constants are unknown, and longer windows also mean longer test sequences with more filler and more possible unequal splits, so the test set changes from cell to cell. But it does mean that "shift the window right" is not, on this evidence, a free improvement at fixed width. Where accuracy clearly improves is when $\ell_{\max}$ rises with $\ell_{\min}$ held fixed, which is widening as much as shifting.

### What the failures look like

The paper's Figure 4 (not reproduced) tracks two error modes on the same grid. The **pseudo accuracy rate** counts how often the model answers with the token at position $\tilde{\ell} + 2$, where $\tilde{\ell} = (\ell_1 + \ell_2)/2$: the midpoint rule applied to a test input. The **leftmost rate** counts answers from position $\ell_{\min} + 2$, the earliest answer position seen in training, regardless of where the query is.

Along the top row the pseudo rate falls from 42.9 to 2.1 percent, and the leftmost rate from 42.3 to 9.0 percent. In the worst corner, gaps fourteen to fifteen, the two rates are 49.2 and 48.9 percent. Together that is 98.1 percent of answers landing on one of two memorized positions (author-computed; the paper warns the rates can coincide with the correct token, so treat the sum as approximate). That is about as clean a behavioral signature of a positional circuit as you can ask for.

## Does it survive ordinary training?

Section 4.2 drops the simplifications: three layers, separate key and query matrices, GeLU MLPs, residual connections, all parameters trained jointly with AdamW (learning rate and weight decay both $10^{-2}$) on 32,768 samples. The previous-token block is removed, so the network has to build that step itself. Here $N = 32$, there is one trigger, $\ell_{\min}$ runs from 4 to 20 and $\ell_{\max}$ up to 40.

![Figure 5 from Kawata et al. (2025): OOD accuracy, pseudo accuracy rate and leftmost rate for a three-layer transformer trained with AdamW](/imgs/blogs/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in-fig4.webp)

The direction matches. With the maximum gap just above the minimum, OOD accuracy is 4.8 percent at $(\ell_{\min}, \ell_{\max}) = (16, 20)$ and the pseudo rate is 85.2 percent. Widening to $(16, 40)$ lifts accuracy to 48.8 percent and cuts the pseudo rate to 7.8 percent.

The magnitude is much weaker than in theory. The best row, minimum gap four, goes 43.0, 59.7, 65.6, 45.8, 74.8, 72.3, 78.3, 75.1, 71.0 percent as the maximum goes from 8 to 40. That is noisy, not monotone, and never near 100 percent. The paper says the transition is "less sharp"; I would say the trend is there and the phase transition is not.

Two details of the protocol matter. Training **stops once in-distribution accuracy passes 90 percent**, which plausibly favors whatever solution is found first, and the shortcut is usually the cheap one. And the paper reports no seed count and no error bars, so a dip such as 65.6 to 45.8 cannot be distinguished from noise.

The paper also gives no attention maps or ablations for the three-layer model, so we do not know that the successful cells use an induction circuit at all. High OOD accuracy is behavioral evidence only.

## What this means if you train models

The setting is a toy, but the mechanism suggests a concrete audit for any synthetic-data or fine-tuning pipeline where a copy or lookup is supposed to happen.

| Question to ask of your data | Why it matters here | Cheap check |
| --- | --- | --- |
| Is the answer's position predictable from the query's position? | That is the shortcut's entire input | Fit a position-only baseline and see how high it scores |
| Does one layout dominate? | The ratio is set by the single largest $q_\ell / \ell$ | Histogram the offsets, weighted by one over length |
| How many distinct cue types share the data? | Each dilutes the content-matching signal | Count cues; budget diversity accordingly |
| Do evaluations use unseen layouts? | In-distribution accuracy hides everything | Hold out unequal or longer offsets |

The second row is the non-obvious one. A dataset with a thousand layouts where one of them holds 60 percent of the mass, at a length no longer than the others, has a max-sum ratio of at least 0.6, however long the tail is. The count of distinct layouts is the wrong statistic.

Also, when you probe or ablate a small model and find "an induction head", it is worth checking that a positional path is not carrying part of the accuracy. In this paper both live in the same matrix at once, and the question is only which is larger. That fits a broader pattern where the same behavior is served by competing or changing components, discussed in [LLM circuit analyses across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale). For how abstract symbol-matching heads look in large models, where no one hands the network its previous token, see [emergent symbolic mechanisms in LLMs](/blog/paper-reading/ai-interpretability/emergent-symbolic-mechanisms-support-abstract-reasoning-in-large-language-models).

## Critique

**What is strong.** The max-sum ratio is a real idea: it explains in one line why diversity acts on one circuit and not the other, and why frequency weighting rather than support size is what counts. The theorem is two-sided, so it is not just a sufficient condition dressed up. The error-mode analysis ties behavior to the predicted circuit.

**What is weak.**

- The induction head is half-built by the embedding. The theory explains how a match is selected over a position lookup, not how an induction circuit forms.
- The one-step, huge-learning-rate algorithm is far from how anything is trained, and Section 4.1 does not reconcile its rates with the theorem's.
- The quantitative role of $R$ is never tested directly. A plot of OOD accuracy against $R$ across all cells was available from data the authors already had.
- The reported experiments use uniform windows, so the "linear in length" optimum of Proposition 8 has no experiment behind it.
- The three-layer result has no error bars and no mechanistic verification.

**What would change my mind.** I would treat the max-sum ratio as a practical design rule if a sweep over differently shaped gap distributions (uniform, geometric, bimodal, linear in length) with equal $R$ and matched test sets gave similar OOD accuracy, across several seeds, in the three-layer model. If distributions with equal $R$ scatter widely, it remains a proof device for the one-layer case. The fixed-width slide above makes me expect some scatter.

**What is load-bearing and may not transfer.** Absolute one-hot positions make the shortcut a single clean direction. With rotary or other relative position schemes, the natural shortcut would be "look back a fixed distance", and diversity would have to be measured over that offset. The authors list relative positions as future work, and I would not assume the same ratio applies.

## References

- Kawata, R., Song, Y., Bietti, A., Nishikawa, N., Suzuki, T., Vaiter, S., and Wu, D. *From Shortcut to Induction Head: How Data Diversity Shapes Algorithm Selection in Transformers.* NeurIPS 2025. [arXiv:2512.18634](https://arxiv.org/abs/2512.18634)
- Olsson, C. et al. [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html). 2022.
- On this site: [LLM circuit analyses are consistent across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale)
- On this site: [Emergent symbolic mechanisms in LLMs](/blog/paper-reading/ai-interpretability/emergent-symbolic-mechanisms-support-abstract-reasoning-in-large-language-models)
