---
title: "PrivSV: Shipping a Steering Vector Without Shipping the Patient Records Behind It"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "PrivSV compresses a steering vector, adds metric local differential privacy noise to the code, and blends in a synthetic reference. How it works, what the accuracy tables show, and where the privacy argument has gaps."
tags: ["paper-reading", "interpretability", "activation-steering", "differential-privacy", "privacy", "steering-vectors", "aaai-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "PrivSV: Differentially Private Steering Vector for Large Language Models"
  authors: "Haocheng Yang, Xiang Cheng, Chenhao Sun, Pengfei Zhang, Sen Su"
  venue: "AAAI 2026 (Proceedings vol. 40, pp. 34241 to 34249, read from the AAAI PDF)"
  url: "https://ojs.aaai.org/index.php/AAAI/article/view/40720"
---

> [!tldr]
> - **Problem.** A steering vector built from private records is a compressed summary of those records. Whoever receives it can probe it.
> - **Method.** Compress the vector with a small convolutional autoencoder, add noise to the 64-number code, decode, then blend the result with a reference vector built from synthetic text.
> - **Headline.** At a privacy budget of 2, the paper reports large accuracy gains over the earlier private method (PSA) on 13 of 14 task and model cells.
> - **Catch.** The privacy bound is stated on the raw vector but the noise is added to an unbounded learned code. My reading is that the guarantee does not follow as written.
> - **Also.** One ablation table disagrees with the main table, and the paper's attack numbers do not show a clear win over PSA once you recompute them.

## Why a steering vector can leak

A **steering vector** is a direction in a model's hidden states. You add it to the activations at inference time and the model behaves differently, with no weight updates. The simplest recipe takes the average activation on examples that show a behaviour and subtracts the average on examples that do not.

That average is computed from data. If the data is a hospital's patient notes, the vector is a dense summary of those notes. The hospital keeps the raw files but hands the vector to a service provider.

The paper's first figure shows the worry: an adversary who holds the vector sends a query about a specific person and watches what the steered model adds.

![Threat illustration where a private steering vector is uploaded and an adversary probes it to extract patient attributes](/imgs/blogs/privsv-differentially-private-steering-vector-for-large-language-models-fig1.webp)

*Figure 1 of Yang et al. (AAAI 2026): the data owner uploads only the vector, and a crafted query makes the steered model volunteer the age and the diabetes history.*

Treat this picture as an illustration rather than a measured result. The paper does not report an experiment in which a model actually recites a specific patient record from a steering vector. The measured attack, which comes later, is a much weaker membership test.

### The obvious fix and why it fails

**Differential privacy** (DP) adds random noise so that the output looks almost the same whichever of two inputs produced it. The obvious fix is to add such noise to the finished vector.

The trouble is size. A steering vector here is the hidden states of several layers glued end to end. The paper concatenates layers 15 to 20, which is six layers. For a model with hidden width 4096, that is 24,576 numbers (my arithmetic; the paper's introduction says "over 20,000" using a five-layer example).

Noise for this kind of mechanism grows with the number of dimensions. So the noise can easily be far longer than the signal, and the vector becomes useless. The paper's "Naive DP" baseline shows exactly this, with accuracy near a coin flip on most tasks.

### Two ways to build a vector

The paper splits construction into two families:

| Family | How the vector is made | Example |
|---|---|---|
| Training-free | Algebra on activations, such as a difference of means | Contrastive activation addition |
| Training-based | A small model or direction is optimised on labelled data | Bi-directional preference optimisation |

The earlier private method, PSA (Goel and coauthors, 2025), only covers the first family. PrivSV's claim is that it can sit after either one, because it takes a finished vector as input. Note that the experiments only ever feed it mean-difference vectors, so the training-based half of that claim is untested.

## The privacy notion: metric local DP

Two words in that phrase matter. **Local** means each data owner adds the noise themselves before sending anything. **Metric** means the protection scales with how far apart two inputs are.

### The definition

For a randomising mechanism $M$, inputs $x, x'$, any output $y$, a distance $d$ and a budget $\epsilon$:

$$
\Pr[M(x) = y] \le e^{\epsilon \cdot d(x, x')} \cdot \Pr[M(x') = y]
$$

Here $\Pr$ is probability (or density) over the mechanism's randomness. Smaller $\epsilon$ means stronger privacy. The distance $d$ is Euclidean.

An analogy: GPS blurring. Two points on the same street should be nearly impossible to tell apart, while two points on different continents may stay distinguishable. Metric DP promises the first and gives up on the second on purpose.

A tiny worked example, with numbers I chose. At $\epsilon = 2$ and distance 1, the output probabilities can differ by a factor of $e^{2}$, about 7.4. At distance 10 the allowed factor is $e^{20}$, about 490 million. So a budget of "2" means nothing until you know the typical distance between two vectors.

### The noise

To satisfy the definition in $m$ dimensions, the paper uses a multivariate Laplace-type mechanism with density

$$
\Pr(Z) \propto \exp\left(-\epsilon \cdot \lVert Z \rVert_2\right)
$$

You sample it in two steps: pick a uniformly random direction, then pick a length $l$ from a Gamma distribution with shape $m$ and scale $1/\epsilon$. The expected length is $m/\epsilon$, and the expected squared length is

$$
\mathbb{E}\left[l^2\right] = \frac{m^2 + m}{\epsilon^2}
$$

This is where dimension bites. At $\epsilon = 2$, a 24,576-dimensional vector gets noise about 12,288 units long. A 64-dimensional code gets noise about 32 units long, which is 384 times shorter (my computation).

![Bar chart comparing expected noise length for a raw steering vector and a 64 dimensional code at privacy budget 2](/imgs/blogs/privsv-differentially-private-steering-vector-for-large-language-models-1.webp)

*The case for compressing first: noise length is proportional to the number of dimensions you noise (computed by us from the paper's mechanism, at a budget of 2).*

Keep one caveat in mind for later. "384 times shorter" only helps if the signal does not shrink by the same amount, and nothing about a learned code fixes its scale.

## The method in three parts

PrivSV has three modules. The first adds the noise, and the other two try to repair the damage.

![Overview of PrivSV showing the encoder decoder noise path, the synthetic reference path and the interpolation weight](/imgs/blogs/privsv-differentially-private-steering-vector-for-large-language-models-fig2.webp)

*Figure 2 of Yang et al. (AAAI 2026): the private path compresses, noises and decodes; the public path builds a reference from generated text; a scalar weight mixes the two.*

### Part 1: compress along the layer axis (LNR squared)

The paper calls this Layer-wise Noise-Resilient Reduction. The idea is that a concatenated vector is not a flat list. It has structure: the same 4096 coordinates repeated at six depths.

So the vector $X$ is reshaped into a matrix of width $D$ (the hidden size) by $L$ (the number of layers). A small 1D convolutional encoder runs over it, then global average pooling, giving a short code:

$$
\phi = \mathrm{GAP}\big(\mathrm{Conv1DEncoder}(\mathrm{Reshape}(X))\big)
$$

The code has $m' = 64$ numbers. Noise is added to $\phi$ to get $\phi'$, and a mirrored decoder maps $\phi'$ back to a full-size noisy vector $X'$. The implementation notes say the encoder projects to 256 dimensions, applies a 3 by 3 convolution with 128 channels, pools, and maps linearly to 64. That description mixes a "3 by 3" kernel with a 1D convolution, and no code is linked in the paper.

### How the compressor is trained

The second half of Part 1 is called Privacy-Decoupled Task Feedback. The service provider supplies a public corpus with labels that mimics the target task. The paper says it is derived from the English Wikipedia corpus.

Each vector goes through encoder, noise and decoder. The result is added to a frozen language model's hidden state, the model answers the public multiple-choice examples, and cross-entropy loss flows back:

$$
L_{\mathrm{task}} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{c=1}^{C} y_i^{(c)} \log \hat{y}_i^{(c)}
$$

Here $N$ is the number of public examples, $C$ the number of answer classes, $y$ the true label and $\hat{y}$ the model's predicted probability. Only the encoder and decoder get gradients.

This is a significant detail. The autoencoder is not trained to reconstruct the vector. It is trained to output **whatever vector makes the model answer the task well**. I return to this below.

The paper also says each vector is used once per epoch, so training for $k$ epochs costs up to $k\epsilon$ in total budget by basic composition. The privacy section then says the total cost is just $\epsilon$. Those two statements need reconciling, and the value of $k$ is not reported.

### Part 2: a synthetic reference vector (DPC)

The second module is Directional Prior Compensation. Its premise is that part of a task direction comes from things that are not private: the question format, the topic, the general style.

The data owner asks a generator such as GPT-4 to write fake prompts matching the task's format, using a template from the service provider. The fake prompt set $\tau$ is run through the model, and its activations at the same layers give a reference vector $X_r$.

The final vector is a straight-line blend:

$$
X_f = \alpha X' + (1 - \alpha) X_r
$$

With $\alpha = 1$ you use only the noisy private vector. With $\alpha = 0$ you use only the synthetic one, which is perfectly private and contains nothing about the owner.

![Two dimensional sketch of the noisy private vector, the synthetic reference vector and the blend points for two different weights](/imgs/blogs/privsv-differentially-private-steering-vector-for-large-language-models-2.webp)

*What the blend does geometrically: the two settings used in the paper sit at nearly opposite ends of the segment (schematic directions, weights computed by us from the paper's formula).*

A useful way to see this: $X_r$ is a strong prior and $X'$ is a noisy measurement. Classical shrinkage says you trust the measurement more when its noise is small. Part 3 tries to do exactly that.

### Part 3: choosing the weight (POPD)

The third module picks $\alpha$ by minimising two error terms. The noise error is the squared noise length in code space, $(m'^2 + m')/\epsilon^2$. The "information error", for relying on the reference, is **defined** to be $m\epsilon^2$. The objective is

$$
\min_{\alpha} \; \alpha^2 \cdot \frac{m'^2 + m'}{\epsilon^2} + (1 - \alpha)^2 \cdot m \epsilon^2
$$

It is a quadratic in $\alpha$, so setting the derivative to zero gives

$$
\alpha = \frac{m \epsilon^4}{m \epsilon^4 + m'^2 + m'}
$$

The algebra is correct. The second error term is not derived, though. The paper argues it should grow with $m$ because bigger vectors carry more meaning, and should grow with $\epsilon^2$ because it moves opposite to the noise error.

Neither step is a measurement. The reference vector does not depend on $\epsilon$ at all, since it never touches the noise. It is also compared against a noise term measured in the 64-dimensional code space while itself being scaled by the 24,576-dimensional size.

### What the formula actually outputs

Plug in the paper's settings, $m' = 64$ and $m = 24{,}576$ (six layers of width 4096, as for Mistral-7B). Then $m'^2 + m' = 4160$, and the weights are:

| Budget $\epsilon$ | $m\epsilon^4$ | Weight on noisy vector | Weight on synthetic reference |
|---|---|---|---|
| 0.5 | 1,536 | 0.27 | 0.73 |
| 1 | 24,576 | 0.855 | 0.145 |
| 2 | 393,216 | 0.990 | 0.010 |
| 6 | about 31.9 million | 1.000 | 0.000 |

These numbers are mine, computed from the paper's equation 12. The paper never reports the value of $\alpha$ it used.

![Line chart of the optimised weight against privacy budget with a dashed line at the fixed value of 0.2](/imgs/blogs/privsv-differentially-private-steering-vector-for-large-language-models-3.webp)

*The optimised weight climbs to nearly 1 by a budget of 2, far above the fixed 0.2 of the ablation variant (computed by us).*

This changes how to read the ablation. The variant without Part 3, called PrivSV-*, fixes $\alpha = 0.2$, so it is 80% synthetic reference. The full method at $\epsilon = 2$ is about 99% noisy vector and 1% reference. Going from PrivSV-* to PrivSV is therefore close to switching Part 2 off again.

One hedge: the blend weight is not the whole story if $X'$ and $X_r$ have very different lengths. If the decoder outputs tiny vectors, 1% of a large $X_r$ could still matter. The paper reports no norms, so we cannot tell.

## The privacy claim, checked

The privacy section is short. It says the only step that spends budget is the noise in Part 1, that it guarantees a bound of $e^{\epsilon \cdot d(X, X')}$ for any two raw vectors, and that everything afterwards is post-processing.

The post-processing part is fine: decoding and blending with public data cannot weaken a DP guarantee. The first part is the problem.

### The noise protects the code, not the vector

The noise is added to $\phi$, not to $X$. The mechanism therefore guarantees a bound in terms of $\lVert \phi - \phi' \rVert_2$. To turn that into a bound in $\lVert X - X' \rVert_2$, the encoder must never stretch distances, meaning it must be 1-Lipschitz.

Nothing in the paper enforces that. There is no clipping, no norm bound, no spectral constraint. An encoder that multiplies every distance by 100 turns a claimed budget of 2 into an effective budget of 200 on the raw vector (my example).

Worse, the training loop rewards stretching. Noise has a fixed length of about 32 in code space. The cheapest way to reduce task loss is to make codes large so the noise becomes relatively small. That is exactly the move that empties the guarantee. I cannot say the trained encoder does this, only that nothing stops it.

### Who trains on what

The data owner trains the autoencoder, using their private vector as input. The weights of that autoencoder therefore depend on private data. The paper does not say whether the decoder is sent to the provider or stays local, and does not account for what the weights reveal.

The budget also does not say what unit is protected. $X$ is a vector computed from a whole dataset. The guarantee is about two vectors being close, not about one patient being present or absent. PSA, as I understand it from its own paper, protects individual records, so the two budgets of "2" are not the same quantity.

## Experiments

### Setup

- **Tasks:** seven behaviour sets used in steering research (Sycophancy, Hallucination, Refusal, Corrigibility, Coordination, Survival, Myopic), scored by multiple-choice accuracy.
- **Models:** Qwen-2.5 7B, Mistral-v0.3 7B, LLaMA-2 7B and Gemma-2 2B. The main table covers only Mistral and Qwen.
- **Baselines:** no steering, mean steering, Non-DP (PrivSV without noise), Naive DP and PSA.
- **Budget:** $\epsilon = 2$ in the main table, 10 runs per cell.

### The main table

![Table of accuracy for all methods on seven tasks for Mistral and Qwen at privacy budget 2](/imgs/blogs/privsv-differentially-private-steering-vector-for-large-language-models-fig4.webp)

*Table 1 of Yang et al. (AAAI 2026): mean and standard deviation over 10 runs at a budget of 2, with M for Mistral and Q for Qwen.*

The wins over PSA are large in places. On Corrigibility with Mistral, PrivSV scores .980 against .557. On Coordination with Qwen, it scores .879 against .119. Naive DP sits between .44 and .56 everywhere.

Three details in the same table complicate the story.

**Sycophancy on Mistral fails.** PrivSV scores .556. No steering scores .703, PSA scores .635, and Naive DP scores .555. On this cell the private vector is no better than pure noise and much worse than doing nothing.

**The "upper bound" is not an upper bound.** Non-DP is labelled as the ceiling, yet the noisy method beats it in 6 of 14 cells by my count. The largest gap is Myopic on Qwen, .803 with noise against .673 without. When adding privacy noise raises accuracy by 13 points, the noise-free run is not measuring what the label says.

**The autoencoder beats the vector it compresses.** On Qwen Hallucination, plain mean steering scores .328, about the same as no steering at .324. Non-DP, which passes that same vector through the autoencoder, scores .980. A lossy compressor cannot recover information that was never useful, so the gain must come from training on task loss.

That last point is the one I would test first. If the decoder learns to emit a good task vector regardless of its input, accuracy stays high, privacy looks excellent, and the private data is contributing nothing.

### The ablation

The paper reports a "clear, stepwise performance improvement" as modules are added. On Mistral Refusal that holds: .854, then .959, then .979. It does not hold everywhere.

| Cell | Part 1 only | Parts 1 and 2 | All three |
|---|---|---|---|
| Refusal, Mistral | .854 | .959 | .979 |
| Survival, Mistral | .803 | .756 | .839 |
| Corrigibility, Qwen | .891 | .979 | .976 |
| Sycophancy, Mistral | .557 | .559 | .556 |

### Compressed size

Table 2 of the paper varies $m'$ on Mistral at $\epsilon = 2$. The paper reads it as a sweet spot at 64: smaller loses information, larger takes in too much noise.

![Two line charts of accuracy against compressed size for Survival and Coordination with and without noise](/imgs/blogs/privsv-differentially-private-steering-vector-for-large-language-models-4.webp)

*Redrawn from Table 2 of Yang et al. (AAAI 2026): the curves are jagged, and the noise-free series falls below the private one in several places.*

Look at the Survival column at 64. Table 2 reports .979 with noise and .967 without. Table 1 reports .839 and .881 for Survival on Mistral at the same budget. The pair .979 and .967 is exactly the Mistral **Refusal** row of Table 1.

This looks like a copied row, though only the authors can confirm it. The Coordination column, .878 and .879, does match Table 1 to within .001. If the Survival entry at 64 is wrong, half the evidence for the sweet spot at 64 goes with it.

There is also an oddity in the noise-free series. At $m' = 4$ it scores .605 on Survival while the noisy run scores .827. Removing noise should not cost 22 points.

### Across budgets and models

![Eight line charts of accuracy against privacy budget for Coordination and Survival across four models](/imgs/blogs/privsv-differentially-private-steering-vector-for-large-language-models-fig3.webp)

*Figure 4 of Yang et al. (AAAI 2026): accuracy rises steeply up to a budget of about 2 to 3 and then flattens near or below the noise-free line.*

This is the most reassuring figure in the paper. Accuracy rises smoothly with the budget on all four models, which is what you expect if the private vector reaches the output. An input-independent decoder would give a much flatter curve.

Still, the shape has two causes mixed together. A larger $\epsilon$ means less noise, but it also moves $\alpha$ from 0.855 at $\epsilon = 1$ toward 1. And it covers only Coordination and Survival, two tasks out of seven.

### Open-ended generation

GPT-4 also scores free-form answers. PrivSV is slightly ahead of PSA on Refusal (7.99 against 7.92), Survival (6.86 against 6.47) and Coordination (.15 against .13), and behind on Corrigibility (4.91 against 4.92). The scoring scale is not stated, and no spread is given, so these gaps are hard to interpret.

### The attack experiment

The empirical test is a membership inference attack. The attacker tries to tell whether a private vector was built from data containing a planted secret "canary" string. It runs for 1,000 trials on Qwen Hallucination.

| Method | False positive rate | False negative rate | Reported empirical budget | Attacker balanced accuracy (mine) |
|---|---|---|---|---|
| Non-DP | 0.05 | 0.25 | 2.7 | 0.85 |
| PSA | 0.09 | 0.50 | 1.6 | 0.705 |
| PrivSV | 0.29 | 0.18 | 1.0 | 0.765 |

The last column is one minus the average of the two error rates. By that measure the attacker does **better** against PrivSV than against PSA.

The reported empirical budget also needs a look. The usual estimate, ignoring the small slack term, is

$$
\epsilon_{\mathrm{emp}} = \max\left( \ln\frac{1 - \mathrm{FPR}}{\mathrm{FNR}}, \; \ln\frac{1 - \mathrm{FNR}}{\mathrm{FPR}} \right)
$$

This reproduces 2.7 for Non-DP and gives about 1.7 for PSA against the reported 1.6. For PrivSV it gives about 1.37, while the paper reports 1.0, which matches the smaller of the two terms. The paper does not state its formula, so there may be a different convention. Under this one, PrivSV is still lowest (1.37 against 1.7), but by less.

The honest summary: PrivSV clearly reduces the attack compared with no privacy. Whether it beats PSA depends on which operating point the attacker cares about, and one threshold on one task cannot settle it.

## Critique

### What is good

- The problem is real and under-discussed. Steering vectors do get shared, and they are derived from data.
- Compressing before noising is a sensible instinct, and the noise arithmetic behind it is right.
- Using synthetic, format-matched text as a public prior is cheap and could help any private steering method.
- The paper reports standard deviations and its unflattering cells.

### What I would not rely on

- The stated guarantee over raw vectors, without a Lipschitz bound or clipping on the encoder.
- The comparison of budgets with PSA, which use different privacy notions.
- The claim of compatibility with training-based vectors, which no experiment exercises.
- The optimality of $\alpha$, which rests on a defined rather than measured error term.

### What would change my mind

Four checks, each cheap:

1. Feed the trained autoencoder a random vector, or one built from unrelated data, instead of the private vector. If accuracy drops sharply, the private signal matters. If it holds, the decoder is the steering vector.
2. Clip $\phi$ to a fixed norm before adding noise, so the guarantee actually follows, and rerun Table 1. If the numbers survive, I would accept the method's central claim.
3. Report $\alpha$, $\lVert X' \rVert$ and $\lVert X_r \rVert$ for each budget.
4. Rerun the attack across thresholds and report the full error trade-off curve for PSA and PrivSV side by side.

## When to use something like this

Reach for the general recipe (compress, noise, blend with a public prior) if you must share a behaviour direction derived from sensitive text and you can add your own norm bound. Do not quote the paper's $\epsilon$ to a compliance team without that bound.

Skip it if the behaviour you want can be steered from synthetic examples alone. The reference vector $X_r$ is exactly that option, it spends no privacy budget, and the paper never reports how well it does by itself. That missing $\alpha = 0$ row is the baseline I would run first.

For related reading on this site, [CASAL](/blog/paper-reading/ai-interpretability/hallucination-reduction-with-casal-contrastive-activation-steering-for) bakes a contrastive steering vector into model weights, and [contrastive steering for personalised text](/blog/paper-reading/ai-interpretability/personalized-text-generation-with-contrastive-activation-steering) builds one vector per writer, a setting where this leakage question applies directly. [Subliminal learning as steering vector distillation](/blog/paper-reading/ai-interpretability/subliminal-learning-is-steering-vector-distillation) shows another way information can hide inside a direction.

## References

- Haocheng Yang, Xiang Cheng, Chenhao Sun, Pengfei Zhang, Sen Su. *PrivSV: Differentially Private Steering Vector for Large Language Models.* AAAI 2026, 40(40), 34241 to 34249. [AAAI proceedings](https://ojs.aaai.org/index.php/AAAI/article/view/40720), DOI 10.1609/aaai.v40i40.40720. All numbers above come from this PDF unless marked as mine.
- Goel et al. *PSA: Differentially Private Steering for Large Language Model Alignment*, the baseline; its accuracy and attack numbers here are as reported by the PrivSV authors. [arXiv 2501.18532](https://arxiv.org/abs/2501.18532).
- Rimsky et al. *Steering Llama 2 via Contrastive Activation Addition*, ACL 2024, the mean-steering recipe.
