---
title: "Knowledge boundaries and a two-dimensional knob inside LLMs: what the probe shows and what the patch leaves open"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "A walk through an EMNLP 2026 Findings paper that predicts factual errors from hidden states, squeezes the signal into two coordinates, and intervenes on them with a surprising sign."
tags: ["paper-reading", "interpretability", "hallucination", "probing", "activation-patching", "kan", "knowledge-boundary", "qwen3", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Uncovering the Knowledge Boundaries and Mechanistic \"Knob\" of LLMs"
  authors: "Zihao Huang, Rui Mao, Yong Jiang, Erik Cambria"
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.1262/"
---

> [!tldr]
> - The paper asks whether an LLM's hidden state at the last prompt token already tells you if its answer to a factual question will be right. On PopQA and TriviaQA, across three 8B-class models, probes reach roughly 67% to 81% balanced accuracy (chance is 50%).
> - In a Qwen3-8B case study, two of 4,096 hidden coordinates (2421 and 1420), pooled across layers, give 81.4%, level with the full CNN probe at 80.8%.
> - Patching those two coordinates shifts the likelihood of the reference answer. The shift has the opposite sign from what the boundary's orientation suggests: pushing toward "probe says correct" makes the right answer less likely. The paper does not discuss this.
> - The effect is measured under teacher forcing only. No generated answer is shown to flip from wrong to right.

All numbers below come from the ACL Anthology version of the paper (2026.findings-emnlp.1262). Where I computed something myself, I say "author-computed", meaning computed by me from the paper's published values.

## The question: does the model know that it does not know?

Ask a language model who directed an obscure film and it will often produce a confident, wrong name. Black-box detectors sample many answers and check agreement, which is costly and fails when the model is consistently wrong. Hidden-state probes read the activations instead.

Probes usually output one scalar score. You learn that the information is somewhere in the vector, but not which coordinates carry it or what the decision rule looks like. The authors want three things, in order:

1. **RQ1.** Can a boundary between "will answer correctly" and "will answer incorrectly" be learned from hidden states?
2. **RQ2.** If so, where in the layers and dimensions does the evidence sit?
3. **RQ3.** Can a few coordinates (a "knob") carry that boundary, and does moving them change behaviour?

![Figure 1 from Huang et al. (2026): the coarse-to-fine framework, from hidden-state grid to CNN probe, dimension selection, KAN boundary and intervention](/imgs/blogs/uncovering-the-knowledge-boundaries-and-mechanistic-knob-of-llms-fig1.webp)

### The data and the labels

For each question, the model is asked to reply with the entity name only, using greedy decoding. The answer is labelled correct if it matches the gold entity or an alias after normalisation. Then the hidden states at the **last prompt token**, before any answer token exists, are saved.

That gives a tensor $H(x) \in \mathbb{R}^{L \times d}$: $L$ layers (the embedding output counts as layer 0) by $d$ hidden coordinates. For Qwen3-8B, $L = 37$ and $d = 4096$. Llama-3.1-8B and Mistral-7B have $L = 33$.

Each dataset and model pair is split 80/20 and then balanced to half correct, half incorrect. PopQA is long-tailed, so correct answers are the scarce class and they set the size: 4,932 examples for Qwen3-8B, 7,114 for Llama, 6,226 for Mistral. TriviaQA is fixed at 3,600 per model.

Balancing puts chance at 50%. It also means these numbers say nothing direct about precision at a deployed system's natural error rate.

## Technique 1: the knowledge boundary as a level set

**The problem.** "The model knows this" is a fuzzy phrase. To test it you need an object you can fit, hold out and measure.

**The mechanism.** Train any scoring function $g$ that takes $H(x)$ and returns a number. Positive means "predicted correct", negative means "predicted incorrect". The boundary is where the score is zero:

$$
B = \{\, H \in \mathbb{R}^{L \times d} : g(H) = 0 \,\}
$$

Here $H$ is any hidden-state tensor and $g$ is the learned score. The labels come from an external evaluator, $y(x) = 1$ for a correct answer and $y(x) = 0$ otherwise.

**The knob definition.** Pick a small set $J$ of coordinate indices, with $k = |J|$ much smaller than $d$. Keep only those columns across all layers, $Z_J(H) = H[:, J] \in \mathbb{R}^{L \times k}$. Walk through nested sets of the top-ranked coordinates and stop at the first one that comes within a tolerance $\delta$ of the full probe:

$$
k_{\text{knob}} = \min \{\, k : \mathrm{Acc}(J_k) \ge \mathrm{Acc}_{\text{full}} - \delta \,\}
$$

$\mathrm{Acc}(J_k)$ is the test accuracy using only the top $k$ coordinates, $\mathrm{Acc}_{\text{full}}$ is the accuracy of the full probe, and $\delta$ is set to one percentage point.

**Worked example.** The full Qwen3-8B probe scores 80.83%, so the bar is 79.83%. One coordinate reaches about 79.0% (read from the paper's plot) and misses it. Two coordinates reach 81.44% and clear it, so $k_{\text{knob}} = 2$.

**When it breaks.** "Knob" here is a predictive property: two columns recover the label about as well as everything. Whether the model reads them when answering is a separate question, tested in RQ3.

## Technique 2: a multi-view CNN probe

**The problem.** A logistic regression or a small MLP can predict correctness, but its weights do not give you a clean picture over the layer-by-coordinate grid.

**The analogy.** Treat $H(x)$ as a grayscale image, 37 pixels tall and 4,096 wide. Image models look for vertical strokes, horizontal strokes and local blobs. So build three filters with those shapes.

**The mechanism.** A LayerNorm over the hidden dimension first evens out scale differences. Then three convolution branches run in parallel:

| Branch | Kernel (layers × dims) | What it is shaped to see |
| --- | --- | --- |
| Vertical | 9 × 1 | the same coordinate persisting across layers |
| Horizontal | 1 × 33 | a band of neighbouring coordinates in one layer |
| Local | 5 × 5 | small patches mixing both |

Each branch applies ReLU and global max pooling. The pooled features are concatenated into a linear head with two logits, and the boundary score is the difference $g_\theta(H) = f_\theta(H)_1 - f_\theta(H)_0$.

**Results for RQ1.** Here is the paper's Table 2, balanced accuracy on held-out test sets:

| Dataset | Probe | Qwen3-8B | Llama-3.1-8B | Mistral-7B |
| --- | --- | --- | --- | --- |
| PopQA | Logistic regression | 80.1% | 77.1% | 77.5% |
| PopQA | MLP | 81.1% | 80.1% | 80.1% |
| PopQA | CNN | 80.8% | 80.3% | 80.1% |
| TriviaQA | Logistic regression | 73.3% | 66.8% | 69.3% |
| TriviaQA | MLP | 77.2% | 70.1% | 73.8% |
| TriviaQA | CNN | 76.4% | 69.2% | 72.6% |

The CNN is not a better predictor than the MLP, and it is meant as an analysis tool: its activation maps line up with the input grid. The MLP to CNN gaps are within one standard error, about 1.25 points on 986 test questions (author-computed, binomial).

**Stability checks.** Kernel-size variants stay between 80.2% and 81.7%. Across 25 split and initialisation combinations, accuracy averages 81.3% with a standard deviation of 1.4 points. Anchoring on the second-to-last token (75.8%) or mean-pooling the prompt (76.3%) is clearly worse than the last token (80.8%).

**Across model sizes.** The full CNN reaches 92.0% on Qwen3-1.7B and 84.9% on Qwen3-32B. The paper does not explain why the smallest model is far the easiest to probe.

## Technique 3: reading structure off the activation maps

**The problem.** The probe works. Which parts of the grid made it work?

**The mechanism.** For each input, record the pre-pooling activations of one branch, average over channels, and get one map per example over (layer, dimension). Average those maps separately over correct and incorrect questions, then subtract:

$$
\Delta A = \mathbb{E}[\tilde{A}(x) \mid y = 1] - \mathbb{E}[\tilde{A}(x) \mid y = 0]
$$

$\tilde{A}(x) \in \mathbb{R}^{L \times d}$ is the channel-averaged map. A red cell in $\Delta A$ means the branch responds more on questions the model gets right, a blue cell more on questions it gets wrong.

![Figure 2 from Huang et al. (2026): signed correct-minus-incorrect activation maps for Qwen3-8B across three CNN branches and two datasets, with summary statistics](/imgs/blogs/uncovering-the-knowledge-boundaries-and-mechanistic-knob-of-llms-fig2.webp)

Three patterns stand out in the maps and in the statistics under them:

- **Vertical stripes.** $V_{\text{corr}}$, the Pearson correlation of $|\Delta A|$ between adjacent layers, is 0.92 for the vertical branch on both datasets. $H_{\text{corr}}$, the same between adjacent dimensions, is 0.14 to 0.18 for that branch.
- **Sparsity.** Most columns are close to zero. The paper's concentration score, an SNR in decibels comparing the top 5% of dimensions with the spread of the rest, sits between 18 and 22.
- **Late layers.** LateRatio, the share of $|\Delta A|$ in the upper half of the network, is 0.83 to 0.88 on Qwen3-8B and 0.66 to 0.76 on Llama and Mistral.

**How much is the probe and how much the model?** A 9 × 1 kernel averages over nine layers, so its output is smooth along depth by design. The horizontal kernel's maps show much higher $H_{\text{corr}}$ (0.65 and 0.71), for the matching reason. The stronger evidence is that the local 5 × 5 branch, which has no preferred direction, still gives $V_{\text{corr}} = 0.93$. Even so, a transformer's residual stream carries each coordinate forward from layer to layer, so some vertical continuity is expected for any signal, factual or not. The paper has no control with shuffled labels or a different prediction target to separate the two.

**Ranking the coordinates.** Each dimension gets a score by summing the difference map down the layers, $s_j = \sum_{\ell=1}^{L} \Delta A_{\ell j}$. Sorting by $s_j$ gives the candidate order.

As written, this is a signed sum, so a coordinate that fires strongly on incorrect answers would rank last. The paper does not say whether the implementation uses absolute values.

## Technique 4: two coordinates, a layer attention and a KAN

**The problem.** Two coordinates across 37 layers is still 74 numbers. To draw a boundary you want two numbers.

**The mechanism.** Learn one weight per layer, turn the weights into a distribution $\alpha = \mathrm{softmax}(w)$, and take the weighted average down the layer axis:

$$
\bar{z} = \sum_{\ell=1}^{L} \alpha_\ell \, Z_{J_k}(H)_{\ell,:}, \qquad s = \Phi_\phi(\bar{z})
$$

$\bar{z} \in \mathbb{R}^k$ is the pooled knob vector, $\alpha_\ell$ is how much layer $\ell$ counts, $\Phi_\phi$ is a small KAN with one hidden layer of two nodes, and $s$ is a logit. It is trained with binary cross-entropy, with "correct" as the positive class.

A KAN puts a learnable one-variable curve on each edge and adds them at the nodes. With two inputs, you can plot every curve and replace each with a formula.

**The selection result.**

![Figure 4 from Huang et al. (2026): KAN accuracy as the number of top-ranked dimensions grows from 1 to 10, with a histogram of 50 random two-dimension picks](/imgs/blogs/uncovering-the-knowledge-boundaries-and-mechanistic-knob-of-llms-fig3.webp)

Accuracy jumps at $k = 2$ and then wanders between about 81% and 82%. Fifty random pairs of dimensions average 69.96% with a standard deviation of 4.3 points, a minimum of 61.8% and a maximum of 78.9%. None matches the selected pair.

Two readings follow. The selected pair is far from arbitrary. And an arbitrary pair still gets 70%, well above chance, so correctness information is spread across many coordinates as well as concentrated in a few.

![Balanced accuracy with one knob, two knobs and all dimensions for Qwen3-8B and Llama-3.1-8B, plus random pairs for Qwen](/imgs/blogs/uncovering-the-knowledge-boundaries-and-mechanistic-knob-of-llms-2.webp)

The Llama-3.1-8B replication runs the whole pipeline again in that model's own space. It picks dimensions 788 and 2978. One knob reaches only 59.5%, while two reach 81.2%, slightly above its full CNN at 80.3%. On Llama the second coordinate does most of the work. On Qwen, the first one alone is already within two points of the full probe.

**How stable is "the pair"?** The authors re-rank dimensions in all 25 reruns. Dimension 2421 is in the top two every time. Dimension 1420 is there in only 12 runs, and dimension 1838 in 6. So one coordinate is a robust finding, and the specific second coordinate is closer to a coin flip.

**The geometry.**

![Figure 5 from Huang et al. (2026): KAN decision surface over pooled dimensions 2421 and 1420, correct answers in blue and incorrect in red](/imgs/blogs/uncovering-the-knowledge-boundaries-and-mechanistic-knob-of-llms-fig4.webp)

The boundary runs roughly vertically near a value of minus two on the horizontal axis. Correct answers cluster at low values of dimension 2421 and higher values of dimension 1420. Incorrect answers cluster toward zero on dimension 2421. The two clouds overlap heavily along the seam.

**The symbolic form.** The paper then swaps the KAN's edge curves for logarithms. The result agrees with the KAN logits at $R^2 = 0.881$ with balanced accuracy 80.4%. Writing $x_1$ for pooled dimension 2421 and $x_2$ for pooled dimension 1420, the appendix gives:

$$
\begin{aligned}
\Phi(x_1, x_2) ={} & 2.171 \log(0.584 - 3.715\,x_1) + 1.307 \log(2.420 - 9.300\,x_1) \\
& - 0.468 \log(8.965 - 5.577\,x_2) + 0.326 \log(9.350 + 3.990\,x_2) - 7.849
\end{aligned}
$$

This is useful because you can check the orientation yourself. $\Phi$ falls as $x_1$ rises and rises as $x_2$ rises, everywhere in the plotted range. At $(x_1, x_2) = (-2, 0)$ the score is about +0.35 and the gradient is about $(-1.59, +0.43)$ (author-computed). So the gradient points toward the "correct" region, as it should.

The logs are defined only for $x_1 \lt 0.157$ and $-2.34 \lt x_2 \lt 1.61$ (author-computed), and exponential or squared versions fit slightly better. Treat the formula as a readable summary, not a law.

## Technique 5: patching the knobs

**The problem.** A coordinate can predict an outcome without causing it. To test causation you change it and see whether the behaviour changes.

**The mechanism.** Work in the pooled two-dimensional space. Take the gradient of the symbolic score, normalise it, and call it the normal direction $n$. Controls are a tangent direction (perpendicular to $n$) and random directions. The step is scaled by the gradient's length:

$$
\Delta\bar{z}(\tau, d) = \frac{\tau}{\lVert \nabla\Phi(\bar{z}) \rVert + \varepsilon}\, d, \qquad d \in \{n, \text{orth}(n), r\}
$$

$\tau$ is the signed step size, $d$ is the chosen unit direction, and $\varepsilon$ avoids dividing by zero.

That scaling has a neat consequence the paper does not spell out. For the normal direction, the first-order change in score is $\nabla\Phi \cdot \Delta\bar{z} \approx \tau$. So $\tau$ is measured in units of the probe's own logit (author-computed from their equation).

**Getting back to the real hidden states.** The model has no "pooled space". The patch must be spread over 37 layers so that the weighted sum equals the desired shift. Among all patches that do this, the smallest one in squared norm is proportional to the layer weights:

$$
\Delta H[\ell, J_k] = \frac{\alpha_\ell}{\sum_{m=1}^{L} \alpha_m^2}\, \Delta\bar{z}
$$

The appendix derives this with a Lagrange multiplier. Heavier layers get bigger patches.

![Worked example with four illustrative layers: layer weights, the patch added at each layer, and their weighted sum matching the wanted shift](/imgs/blogs/uncovering-the-knowledge-boundaries-and-mechanistic-knob-of-llms-4.webp)

With illustrative weights (0.1, 0.2, 0.3, 0.4), the squared weights sum to 0.30. A wanted shift of −0.60 becomes patches of −0.2, −0.4, −0.6 and −0.8. Weighted and summed, they give −0.60 exactly.

The patch is applied at the last prompt token. Then the authors run teacher forcing on the dataset's reference answer: feed the true answer tokens one at a time and add up their log-probabilities. The metric is the change caused by the patch:

$$
\Delta \log p = \sum_{t=1}^{T} \Big[ \log p_\theta(y^\star_t \mid x, y^\star_{\lt t};\, \mathrm{do}(H + \Delta H)) - \log p_\theta(y^\star_t \mid x, y^\star_{\lt t}) \Big]
$$

$y^\star_t$ is the $t$-th token of the reference answer and $T$ its length.

**A subtlety in the math.** The layer patch is exact for the pooled vector computed from the original hidden states. In the running model, a patch at layer 10 also flows into layers 11 and beyond. So the realised pooled shift can differ from the intended one. The paper does not report the realised shift, and it does not report the learned layer weights.

## Results of the intervention

![Figure 6 from Huang et al. (2026): change in first-reference-token log-probability against step size for normal, tangent, random directions and random dimension pairs](/imgs/blogs/uncovering-the-knowledge-boundaries-and-mechanistic-knob-of-llms-fig5.webp)

The blue normal-direction line is the steepest and is close to straight. It goes from about +0.31 at $\tau = -1$ to about −0.27 at $\tau = +1$ (read from the plot). Note the direction of the slope.

The full-reference numbers from Table 3, on Qwen3-8B and PopQA:

| Step $\tau$ along the normal | Mean $\Delta \log p$ | Median | Examples improved |
| --- | --- | --- | --- |
| −0.10 | +0.0378 | +0.0156 | 63.9% |
| −0.25 | +0.0580 | +0.0469 | 70.4% |
| −0.50 | +0.1609 | +0.0938 | 74.3% |
| −1.00 | +0.3583 | +0.1855 | 73.5% |

At $\tau = -0.10$ the tangent control gives −0.0096 and the random control −0.0023. Positive steps reduce likelihood: −0.0437 at +0.1 down to −1.2616 at +1.0.

![Mean change in full-answer log-likelihood at each reported step size, with probability multipliers at the two extremes](/imgs/blogs/uncovering-the-knowledge-boundaries-and-mechanistic-knob-of-llms-3.webp)

To size these, exponentiate. A mean of +0.3583 is a geometric-mean factor of about 1.43 on the probability of the whole reference answer. A mean of −1.2616 is a factor of about 0.28 (both author-computed). The response is lopsided: it is much easier to damage the right answer than to help it.

One-sided Wilcoxon tests put all four negative-step improvements at $p \lt 3 \times 10^{-26}$, and the normal direction beats both controls on paired tests. On Llama-3.1-8B at $\tau = -0.1$, the normal direction gives +0.1149, tangent −0.0739 and random +0.0033.

### The sign problem

Put two facts from the paper side by side.

1. $\Phi$ is a logit for "the answer will be correct". Its gradient $n$ points into the correct region, as Figure 5 and the closed form both show.
2. Moving **against** $n$ ($\tau \lt 0$) raises the likelihood of the reference answer. Moving **along** $n$ ($\tau \gt 0$) lowers it.

So a patch that makes the probe more confident the model will be right makes the right answer less probable.

![The knob plane with the symbolic boundary: stepping toward probe-says-incorrect raises reference-answer likelihood, stepping toward probe-says-correct lowers it](/imgs/blogs/uncovering-the-knowledge-boundaries-and-mechanistic-knob-of-llms-1.webp)

Here is a concrete case (author-computed from the closed form). Start at $(-2, 0)$, where the score is +0.35, or a 59% chance of "correct". A step of $\tau = -1$ moves to about $(-1.41, -0.16)$. The score there is about −0.80, or 31%. In the paper's averages, this is the direction that makes the reference answer more likely.

The paper reports that negative steps "consistently increase the full-reference likelihood" and that positive steps decrease it. It does not remark that this is the reverse of what the boundary's labels would predict. The same pattern appears in the Llama replication.

I can think of a few explanations, none tested here:

- **A sign flip somewhere** in the pipeline or in the write-up of $\tau$ or the label.
- **Readout versus cause.** The two coordinates may record something like familiarity or retrieval difficulty, while the causal effect of pushing on them at this token runs the other way.
- **Downstream recomputation.** Because patches at every layer propagate, the pooled state the model actually reaches may not be the intended one.
- **Generic effects of a large coordinate.** Coordinate 2421 could behave like a high-magnitude feature that sharpens or flattens the next-token distribution. Changing it would then shift likelihoods for reasons unrelated to knowing.

Whatever the cause, the intervention shows that these coordinates **influence** the output. It does not show that they implement the knowledge boundary in the direction the boundary describes. "Shift toward reference", as labelled in Figure 1, happens when you push toward the probe's "incorrect" side.

### What the controls do and do not rule out

- **Tangent is not flat.** In Figure 6, the tangent line reaches roughly +0.17 at $\tau = -1$, more than half the normal effect. In a two-dimensional space, that means the likelihood's gradient is not aligned with the probe's gradient. If the response were linear, the two slopes would put them roughly 25 to 30 degrees apart (author-computed, very rough).
- **Random averages to zero by symmetry.** Table 3's random control averages three random directions per example. Opposite directions cancel, so a near-zero mean is expected even for influential coordinates. Comparing absolute effect sizes would be more informative.
- **Random pairs are the better control.** The Random-2 Normal line in Figure 6 stays near zero over ten random pairs. That does show the effect is not produced by nudging any two coordinates along their own probe gradient. It does not match the pairs on activation magnitude.

## What is load-bearing, and what might not transfer

| Setup choice | Why it matters | Transfer risk |
| --- | --- | --- |
| Balanced 1:1 test sets | makes 50% the floor | real error rates differ, so precision will differ |
| Short-answer factual QA | correctness is easy to label | long-form answers have no single label |
| Last prompt token | about 5 points better than the other anchors tried | misses errors that arise during decoding |
| Dimension ranking from the probe | picks the knobs | indices are model-specific |
| Teacher-forced likelihood | cheap and sensitive | says nothing about what gets generated |

The authors state that the intervention "does not establish that an intervention flips an incorrect generated answer to a correct one".

## Critique

**Strong.** The paper goes past "a probe works" to two coordinates and a closed-form rule. It runs 50 random pairs, replicates on a second model, reports 25 reruns and ablates the anchor token.

**Weak or missing.**

- **Selection on test data.** The definition of $k_{\text{knob}}$ uses test accuracy, and the ranking is computed on "a split of interest". I found no separate validation split. With a one-point tolerance and about 1.25 points of sampling noise, the choice of $k = 2$ deserves a fresh held-out set.
- **No simple baseline on the knobs.** A logistic regression on the same two pooled values would show whether the KAN's curved boundary earns anything. Figure 5 looks close to separable by a tilted line.
- **No single-coordinate account.** On Qwen, dimension 2421 alone reaches about 79%. What it encodes is not examined. Which questions push it high? Does it track entity popularity, which PopQA records?
- **The sign.** The most interesting result in the causal section is left undiscussed.
- **No generation experiment.** Accuracy before and after patching, on greedy decoding, is the missing number.

**What would change my mind.** I would accept these two coordinates as a knowledge knob if (a) greedy-decoding accuracy rose or fell under patching in the direction predicted by the boundary's labels, (b) the effect survived against random pairs matched for activation magnitude, and (c) the realised pooled shift, measured after propagation, matched the intended one. If instead popularity of the subject entity explained most of dimension 2421's predictive power, I would read it as a familiarity readout, which is useful for detection and much weaker as a mechanism.

## Practical takeaways

For a cheap hallucination signal, label your own questions by correctness, save last-prompt-token states, and fit a small probe. Use the score to retrieve, abstain or double-check. Do not expect patching to fix answers.

Related on this site: [entity knowledge awareness](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models) asks a similar question with sparse autoencoder features, and [how context shapes truth representations](/blog/paper-reading/ai-interpretability/how-context-shapes-truth-geometric-transformations-of-statement-level-truth-repr) studies how such geometry moves with the prompt.

## References

- Zihao Huang, Rui Mao, Yong Jiang, Erik Cambria. [Uncovering the Knowledge Boundaries and Mechanistic "Knob" of LLMs](https://aclanthology.org/2026.findings-emnlp.1262/). Findings of EMNLP 2026, pages 26679 to 26694.
- Ziming Liu et al. KAN: Kolmogorov-Arnold Networks. ICLR 2025.
- Related posts: [entity knowledge awareness and hallucinations](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models), [emergence of linear truth encodings](/blog/paper-reading/ai-interpretability/emergence-of-linear-truth-encodings-in-language-models).
