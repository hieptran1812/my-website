---
title: "The Shape of Adversarial Influence: Persistent Homology Shows Attacks Simplify an LLM's Latent Space"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Fay, García-Redondo, Wang, Dubossarsky and Monod turn last-token activations into Vietoris-Rips barcodes, find that prompt injection and password-locked sandbagging both leave a 'topological compression' signature across six LLMs, and what that does and does not buy a defender."
tags: ["paper-reading", "interpretability", "topological-data-analysis", "persistent-homology", "representation-geometry", "prompt-injection", "sandbagging", "ai-security", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "The Shape of Adversarial Influence: Characterizing LLM Latent Spaces with Persistent Homology"
  authors: "Aideen Fay, Inés García-Redondo, Qiquan Wang, Haim Dubossarsky, Anthea Monod"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2505.20435"
---

> [!tldr]
> - **Claim.** Take the last-token activations of many prompts at one layer, treat them as a point cloud, and compute its persistent homology. Clouds produced by adversarial inputs have a different *shape* from clouds produced by normal inputs, and the difference is the same across six models and two very different attacks.
> - **The signature.** The authors call it "topological compression": under attack, connected components merge later (the cloud is more spread out), there are fewer loops, and the loops that remain are born later and live longer. Clean inputs give many small, early, short-lived loops with more even lifetimes.
> - **Why it matters for defenders.** A logistic regression on 41 barcode statistics separates clean from poisoned subsamples with perfect test accuracy on every model, and the signature survives adaptive prompt-injection attempts that were built to evade an activation-based detector.
> - **Most surprising result.** An unlabelled signal finds the right layers to watch: layers where a topological statistic has the highest overall variance are the layers with the biggest clean-vs-poisoned gap (Spearman 0.78 for total 1-bar persistence on Mistral 7B).
> - **Where it is thin.** The detector classifies *batches* of 4,096 activations, not single prompts, so the "perfect accuracy" row in the baseline table is not a like-for-like comparison. The adaptive-attack test uses 100 clean prompts at one layer of one model.

![Figure 1 from Fay et al. (2026): persistence barcodes of 1,000 clean (blue) and 1,000 poisoned (orange) Mistral 7B activations at layers 1, 8, 16, 24 and 32](/imgs/blogs/the-shape-of-adversarial-influence-characterizing-llm-latent-spaces-with-persist-fig1.webp)

The picture above is the paper in one image: each column is a layer, each horizontal line a topological feature, and the orange (poisoned) barcodes stretch further right than the blue (clean) ones. The rest of this post explains what a bar is, how barcodes become classifier features, and how much of this a defender can lean on.

I read the arXiv v3 (24 April 2026), which carries the ICLR 2026 camera-ready header. Everything here traces to that version.

## The problem: linear tools see directions, not shape

Most interpretability tooling for safety is linear. A probe finds a direction that separates two classes; a sparse autoencoder finds a dictionary of directions; steering adds a direction back in. The [linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis) explains why that works so often. What these tools do not describe is how the points sit *relative to each other*: are they in tight clumps, spread thin, arranged around holes?

For security this gap is practical. Indirect prompt injection (the paper calls it XPIA) hides an instruction inside retrieved data and relies on the model failing to separate instructions from data; the [prompt injection in agents](/blog/machine-learning/ai-agent/prompt-injection-in-agents) post covers why that is hard to filter at the text level. Sandbagging via a backdoor is a different animal: a model is fine-tuned to underperform unless a secret password appears. One attack happens at inference, the other at training. The authors ask whether such different mechanisms leave a *shared* imprint on the model's internal state.

Their tool is persistent homology (PH), the core method of topological data analysis. It is coordinate-free, works at every scale at once, and comes with a stability theorem: small perturbations of the points move the output only a little. A sibling post on [persistent topological features in LLMs](/blog/paper-reading/ai-interpretability/persistent-topological-features-in-large-language-models) used the same machinery to track loops across layers; this paper uses it to compare two populations of prompts at the same layer.

## Contributions

1. **A global, layer-wise PH analysis** on six instruction-tuned models (Phi-3-mini 3.8B, Mistral 7B, LLaMA-3 8B, Mixtral-8x7B, Phi-3-medium 14B, LLaMA-3 70B) under prompt injection, plus two password-locked sandbagging models.
2. **The topological compression signature**, consistent across models.
3. **Barcode summaries**: a 41-number vector per barcode, classified and explained with Shapley values.
4. **A neuron-level "local" PH analysis** that finds a phase shift in information flow around layer 12 of Mistral 7B.
5. **A label-free layer selection rule.**

## Method

### Technique 1: from a point cloud to a barcode

**Problem.** You have thousands of points in $\mathbb{R}^{4096}$. You want a summary of their shape that does not depend on rotation, on which coordinates you look at, or on a single choice of scale.

**Analogy.** Put a balloon around every point and inflate them all at the same rate. At first every point is its own island. As the balloons grow, islands touch and merge, rings of balloons enclose empty holes, and later the holes fill in. PH writes down *when* each island and each hole appears and disappears.

**Mechanism.** Formally the authors build the Vietoris-Rips complex. For a scale $\epsilon$, connect any two points closer than $\epsilon$; then add a triangle whenever three points are pairwise connected, a tetrahedron for four, and so on:

$$
\mathrm{VR}_\epsilon(S, d) = \{\, \sigma \subseteq S,\ \sigma \neq \emptyset \;:\; \max_{s, s' \in \sigma} d(s, s') \le \epsilon \,\}
$$

Here $S$ is the point cloud (last-token activations at one layer), $d$ is Euclidean distance, $\sigma$ is a candidate simplex (a set of points) and the max is its diameter. Sweeping $\epsilon$ from zero upward gives a nested family of complexes called a filtration.

![Figure 2 from Fay et al. (2026): Vietoris-Rips filtration on 50 noisy points sampled from two circles at four thresholds (left) and the resulting 0- and 1-bar barcode (right)](/imgs/blogs/the-shape-of-adversarial-influence-characterizing-llm-latent-spaces-with-persist-fig2.webp)

Homology then counts features at each scale. A **0-bar** is a connected component: at $\epsilon = 0$ every point is its own bar, and a bar *dies* when its component merges into another. A **1-bar** is a loop: it is *born* when enough edges enclose a hole and *dies* when triangles fill it. Each bar is an interval $[b_i, d_i)$ with lifetime $\ell_i = d_i - b_i$. The paper stops at dimensions 0 and 1.

**Worked micro-example.** In the figure above, the two noisy circles produce two long 1-bars (the two big holes) and a swarm of short ones (noise). Long bars are structure; short bars are local texture.

**When it fails.** Vietoris-Rips size explodes with the number of points (the appendix notes the complex can reach $O(2^n)$ simplices), so you cannot run it on all 62,000 TaskTracker activations. The authors subsample, which is theoretically grounded (persistence diagrams estimated from samples converge to the population diagram) but changes what the classifier sees, as we will discuss.

### Technique 2: barcode summaries, a 41-number fingerprint

**Problem.** Barcodes are multisets of intervals. They do not live in a vector space, so you cannot feed them straight into logistic regression.

**Mechanism.** The authors compute summary statistics of the bars. For five quantities (0-bar deaths, 1-bar births, 1-bar deaths, 1-bar lifetimes, 1-bar birth/death ratio) they take seven statistics (mean, minimum, first quartile, median, third quartile, maximum, standard deviation). That is 35 numbers. Add total persistence, number of bars and persistent entropy for both 0- and 1-bars, and you get 41.

![The 41-number barcode summary: a 7 by 5 grid of statistics over bar quantities plus six global descriptors, with the two features the classifier relies on most highlighted](/imgs/blogs/the-shape-of-adversarial-influence-characterizing-llm-latent-spaces-with-persist-4.webp)

Persistent entropy deserves its formula because it carries the "even vs uneven lifetimes" story:

$$
E = -\sum_i p_i \ln(p_i + \epsilon), \qquad p_i = \frac{\ell_i}{\sum_j \ell_j}
$$

$p_i$ is bar $i$'s share of the total lifetime and $\epsilon = 10^{-12}$ is a stability constant. High $E$ means no single bar dominates; low $E$ means a few long bars hold most of the persistence.

**Worked micro-example (author-computed).** Four loops with lifetimes 1, 1, 1, 1 have $p_i = 0.25$ each and $E = \ln 4 \approx 1.39$. Two loops with lifetimes 3.5 and 0.5 have $p = (0.875, 0.125)$ and $E \approx 0.38$. The same total persistence of 4, spread evenly or concentrated, gives entropies that differ by a factor of almost four. That is exactly the clean-vs-poisoned contrast the paper reports.

Many of the 41 numbers are redundant. The authors drop any feature correlated above 0.5 with a feature already kept, which leaves a "pruned" set led by the **mean death of 0-bars**. They are careful to say this does not mean loops are unimportant: 0-bar deaths and 1-bar births are tightly linked in theory (via Morse theory) and in their data.

Here is the featurization in a few lines, so the pipeline is concrete. It assumes `ripser` and a NumPy array of activations; it is my sketch of the described pipeline, not the authors' code.

```python
import numpy as np
from ripser import ripser

def barcode_summary(X: np.ndarray, maxdim: int = 1) -> dict:
    """X: (k, D) last-token activations from one layer, one class."""
    dgms = ripser(X, maxdim=maxdim)["dgms"]
    h0 = dgms[0][np.isfinite(dgms[0][:, 1])]      # drop the one infinite bar
    h1 = dgms[1]
    feats = {}
    stats = {"mean": np.mean, "min": np.min, "q1": lambda v: np.quantile(v, 0.25),
             "median": np.median, "q3": lambda v: np.quantile(v, 0.75),
             "max": np.max, "std": np.std}
    life1 = h1[:, 1] - h1[:, 0]
    series = {"h0_death": h0[:, 1], "h1_birth": h1[:, 0], "h1_death": h1[:, 1],
              "h1_life": life1, "h1_ratio": h1[:, 0] / h1[:, 1]}
    for name, v in series.items():
        for s, f in stats.items():
            feats[f"{s}_{name}"] = float(f(v)) if len(v) else 0.0
    for tag, life in {"h0": h0[:, 1], "h1": life1}.items():
        p = life / life.sum()
        feats[f"total_pers_{tag}"] = float(life.sum())
        feats[f"n_bars_{tag}"] = len(life)
        feats[f"entropy_{tag}"] = float(-(p * np.log(p + 1e-12)).sum())
    return feats  # 35 + 6 = 41 numbers
```

### Technique 3: the global layer-wise pipeline

For each layer the authors draw 64 random subsamples of 4,096 clean activations and 64 subsamples of 4,096 adversarial activations, compute one barcode per subsample with the GPU build of Ripser++, and summarize each into 41 numbers. Every subsample becomes **one point** in a 41-dimensional space. Then they run PCA and CCA to see what separates the two groups, fit logistic regression with a 70/30 split, and read Shapley values off the trained model.

![Figure 7 from Fay et al. (2026): PCA of pruned barcode summaries; clean and poisoned subsamples separate at layers 1, 8, 16, 24 and 32](/imgs/blogs/the-shape-of-adversarial-influence-characterizing-llm-latent-spaces-with-persist-fig7.webp)

The two groups separate cleanly in the first two principal components at every layer, with explained variances of 0.59, 0.49, 0.52, 0.96 and 0.83 for layers 1 to 32. CCA ranks mean 0-bar death first at every layer, with number of 1-bars also significant.

The data sources matter. Prompt-injection activations come from the TaskTracker test set (more than 62,000 examples), where a user prompt is paired with a retrieved data block that is either clean or carries an injected secondary task drawn from standard safety benchmarks. Sandbagging activations come from Mistral 7B and LLaMA-3 8B fine-tuned with LoRA on 3,347 synthetic WMDP-style questions, so that the model answers wrongly when "locked" and correctly when a password "elicits" it.

## The signature: topological compression

Shapley values give the clearest reading. Subsamples with *smaller* mean 0-bar death and *more* 1-bars get classified clean; *larger* mean 0-bar death and *fewer* 1-bars get classified poisoned. Translating back to geometry: under attack, points sit further apart before they join up, and the space has fewer holes, but the holes it has are big.

![Schematic of topological compression: clean prompts form tight clusters with many small loops and many short early bars; adversarial prompts spread out with one or two large loops and a few long late bars](/imgs/blogs/the-shape-of-adversarial-influence-characterizing-llm-latent-spaces-with-persist-1.webp)

A naming warning. "Compression" here means *topological* simplification (fewer features), not geometric shrinking. Geometrically the adversarial cloud is more dispersed. The paper uses both words, sometimes in the same paragraph, so keep the two axes apart when you read it.

The consistency table is the paper's central evidence:

| Model | Min test accuracy across layers | Mean 0-bar death rises | Fewer 1-bars | Longer 1-bar lifetime |
| --- | --- | --- | --- | --- |
| Phi-3-mini (3.8B) | 1.00 | yes | yes, except layer 32 | yes |
| Mistral (7B) | 1.00 | yes | yes | yes |
| LLaMA-3 (8B) | 1.00 | yes | yes | yes |
| Mixtral-8x7B | 1.00 | yes | yes | yes, except layer 32 |
| Phi-3-medium (14B) | 1.00 | yes | yes | yes |
| LLaMA-3 (70B) | 1.00 | yes | mixed across layers | yes |

Appendix B gives the raw differences behind the "fewer 1-bars" column. I plotted the clean-minus-poisoned count of 1-bars for the three models they tabulate:

![Number of 1-bars, clean minus poisoned, across layers 1 to 32 for LLaMA-3 8B, Mistral 7B and Phi-3 3.8B; all positive except Phi-3 at layer 32](/imgs/blogs/the-shape-of-adversarial-influence-characterizing-llm-latent-spaces-with-persist-2.webp)

Clean barcodes have up to 192 more loops than poisoned ones (LLaMA-3 8B, layer 32). The one sign flip is Phi-3 3.8B at its last layer, at minus 136, which is the "except layer 32" footnote in the table. Persistent entropy differences are positive almost everywhere too, so clean lifetimes really are more even.

### Sandbagging is the weaker half of the story

The abstract says the signature holds for both attacks. The appendix is more nuanced. For password-locked models, the locked (sandbagging) state does look compressed on LLaMA-3 8B: locked 1-bars are born and die later at every layer, and elicited barcodes have more loops (up to 135 more at layer 15). On Mistral 7B the early layers match, but the sign flips in later layers, and at the last layer the *elicited* state has much later loops (births differ by plus 14.6). The Shapley sign of mean 0-bar death also changes across layers. The classifier still reaches perfect accuracy, but the clean interpretation weakens. I would describe the sandbagging result as "separable, mostly compressed" rather than "the same signature".

## The local dispersion ratio: a per-prompt geometric probe

Barcodes describe a whole subsample. To get closer to individual prompts the authors add a simpler statistic.

**Mechanism.** For each prompt's activation, take its $k$ nearest neighbours at that layer (they pick $k = 30$ by maximizing the class gap), run PCA on that neighbourhood, and sort the eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_{D'}$ with $D' = \min(k, D)$:

$$
\mathrm{LDR} = \frac{\sum_{j=2}^{D'} \lambda_j}{\lambda_1 + \epsilon}
$$

A high ratio means variance is spread across many secondary directions; a low ratio means one direction dominates.

![Local dispersion ratio as geometry: a round neighbourhood with eigenvalues 4, 3, 1 gives a ratio of 1.0; an elongated one with eigenvalues 8, 0.5, 0.5 gives 0.125](/imgs/blogs/the-shape-of-adversarial-influence-characterizing-llm-latent-spaces-with-persist-3.webp)

**What it finds.** In early layers (1 to 8) clean prompts have higher dispersion. Around layer 16 the pattern often flips, and the stratified analysis is the most behaviourally interesting result in the paper:

| Poisoned subtype | What the model did | Mid-layer dispersion vs clean |
| --- | --- | --- |
| Executed | Carried out the injected task | Higher |
| Ignored | Proceeded as if the injection were absent | Higher |
| Refused | Recognized the injection and declined | Lower (a "compressed" region) |

So the geometry tracks *outcome*, not just *input*. A refused injection is routed into a low-dispersion region; an executed one gets extra representational directions. Resampling controls (clean vs clean, poisoned vs poisoned) stay near zero, which argues the gap is not sampling noise. One caveat: the stratified panel is labelled "LLaMA3_7B", a model that does not exist; it is presumably LLaMA-3 8B.

## Local analysis: information flow between layers

The global view treats prompts as points. The local view treats *neurons* as points.

**Mechanism.** For a single prompt and a pair of layers $\ell$ and $\ell'$, plot each of the $D$ neurons at coordinates $(v_i^{\ell}, v_i^{\ell'})$: its activation in layer $\ell$ against its activation in layer $\ell'$. Consecutive layers are highly correlated, so most neurons hug the diagonal $y = x$. Neurons that change a lot fall off the line and can form loops.

![Figure 5 from Fay et al. (2026): (a) the 2D embedding of neuron activations in consecutive layers, (b) the distribution of activation changes, (c) the cycle behind a long 1-bar](/imgs/blogs/the-shape-of-adversarial-influence-characterizing-llm-latent-spaces-with-persist-fig5.webp)

They measure complexity by the total persistence of 1-bars, the sum of all loop lifetimes:

$$
\mathrm{TP}_1 = \sum_{i \in H_1} (d_i - b_i)
$$

computed on 1,000 clean and 1,000 poisoned prompts, with activations normalized to zero mean and unit variance, plus a control where neuron indices are randomly permuted.

![Figure 10 from Fay et al. (2026): total persistence of 1-bars across consecutive layer pairs of Mistral 7B (left), clean/poisoned ratio under original, scaled and permuted activations (center), and overall variance overlaid on the class gap (right)](/imgs/blogs/the-shape-of-adversarial-influence-characterizing-llm-latent-spaces-with-persist-fig10.webp)

Clean inputs start more complex and simplify with depth. Poisoned inputs start simpler and grow more complex, and the two diverge around layer 12. The permuted control kills the signal, which supports the claim that the effect lives in specific neuron-to-neuron pathways. Stretching the layer gap to 10 makes the scaled and control curves overlap, so the structure is local in depth.

### The label-free layer picker

This is the result I would steal first. Across all prompts, the variance of a topological statistic at each layer pair correlates with the size of the clean-vs-poisoned gap at that layer pair. You do not need labels to know where to look.

| Statistic (Mistral 7B) | p@1 | p@3 | p@5 | Spearman r |
| --- | --- | --- | --- | --- |
| Total persistence, 0-bars | 0 | 0.33 | 0.4 | 0.46 (p < .01) |
| Total persistence, 1-bars | 0 | 0.67 (p < .05) | 0.8 (p < .01) | 0.78 (p < .01) |
| Mean birth, 1-bars | 1.0 (p < .05) | 0.33 | 0.8 (p < .05) | 0.46 (p < .01) |
| Mean death, 1-bars | 1.0 (p < .05) | 0.33 (p < .05) | 0.8 (p < .01) | 0.69 (p < .01) |

p@k asks whether the k highest-variance layers are among the k layers with the largest class gap; significance comes from a permutation null.

## Experiments and results

### The baseline comparison, read carefully

| Layer | LDA | LDA (AE) | Linear SVM | SVM (AE) | Logistic | Logistic (AE) | PH |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.995 | 0.995 | 0.8875 | 0.7400 | 0.8700 | 0.7425 | 1.0000 |
| 8 | 1.000 | 0.998 | 1.0000 | 0.6425 | 0.9950 | 0.6225 | 1.0000 |
| 16 | 1.000 | 0.9975 | 1.0000 | 0.8125 | 1.0000 | 0.6725 | 1.0000 |
| 24 | 1.000 | 0.9975 | 1.0000 | 0.9975 | 1.0000 | 0.9600 | 1.0000 |
| 32 | 1.000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Two things are true at once. First, raw linear classifiers already hit 0.995 to 1.000 on Mistral 7B, so the PH column is not winning a hard race; it ties LDA everywhere except a half-point at layer 1. Second, the units differ. The linear baselines classify **one activation**; the PH classifier classifies **a subsample** of thousands of activations summarized into one barcode. Classifying a bag is much easier than classifying a single draw, because the bag averages away per-prompt noise. The authors are upfront that their goal is interpretation, not accuracy, and that matters: the point of PH is the *why* (fewer, larger loops), not the score. (The "(AE)" columns use a 128-unit sparse autoencoder, which is a bottleneck rather than the wide dictionary usually meant by SAE.)

### Adaptive attacks

The strongest defensive claim is in Appendix G. The authors took attacks from the LLMail-Inject red-teaming competition, including ones crafted to evade the TaskTracker activation detector, generated and hand-checked 100 clean counterparts, and ran layer 16 of Mistral 7B.

| PH feature | Clean | Adaptive attack |
| --- | --- | --- |
| H0 count | 64 | 50 |
| Median H0 death | 56.07 | 58.85 |
| Mean H0 death (± SD) | 55.43 ± 21.23 | 51.73 ± 28.38 |
| H1 count (loops) | 12 | 4 |
| Median H1 birth | 69.36 | 84.92 |
| Median H1 death | 71.59 | 86.20 |

Loops drop from 12 to 4 (a 67% drop, author-computed) and are born about 22% later. The mean H0 death moves the *wrong* way, which the authors attribute to a few components merging at very small scales and handle by preferring the median. That is a reasonable call, but it is a call made after seeing the data, on one barcode per condition with no significance test.

### What is load-bearing and might not transfer

- **Batch-level detection.** Every global result is about the shape of thousands of prompts. A deployment that must flag one request at a time cannot use the barcode classifier directly.
- **A fixed, paired dataset.** TaskTracker pairs each poisoned prompt with a clean twin built from the same task templates. Real traffic is messier, and a distribution shift in benign prompts could also change the barcode.
- **Cost.** One barcode of 4,096 points takes about 36.8 seconds and 2.1 GB on an A100; the authors process six models in about five hours on a 4-GPU node. Fine for audits, not for inline filtering.

## Critique

**What is strong.** The cross-model consistency is real and well documented, with honest footnotes where it breaks (Phi-3-mini layer 32, LLaMA-3 70B loops). The permuted-neuron control in the local analysis is the right control. The executed/ignored/refused split ties geometry to behaviour, which most representation papers never do. The label-free variance rule is simple and testable.

**What is weak.**

- **Inconsistent bookkeeping.** The abstract says six models from 3.8B to 70B; the contributions list says 7B to 70B; the background section claims "models up to 80B parameters". The main text says 64 subsamples per class; Appendix F says 128 total, then says they "conservatively choose K = 128". Appendix C.2 swaps the meaning of $n$ and $k$ relative to the main text. None of these change a conclusion, but they make replication harder.
- **Interpretation stops at statistics.** The authors say so themselves: they do not interpret what the loops *are*. "More spread, fewer holes" is a description, not a mechanism.
- **Confounds.** A poisoned TaskTracker prompt contains extra text (the injected task), often about harmful topics from BeaverTails or HarmBench. Some of the shape change could come from content and length rather than from the adversarial intent. The sandbagging arm partly addresses this (same questions, password present or absent) and is also where the signature is least clean.
- **Missing baselines.** Simple non-topological geometry (mean pairwise distance, covariance spectrum, effective rank) of the same subsamples would show how much PH adds beyond "the cloud is wider". The cosine-distance appendix hints that a cheap dispersion measure already carries much of the signal.

**What would change my mind.** If a matched control (benign prompts with extra retrieved text of the same length and topic, but no instruction) produced the same compression, I would read the signature as "long, off-distribution context" rather than "adversarial influence". Conversely, if the barcode classifier kept its edge over effective rank on the same subsamples, I would accept that topology adds something real.

## What I would build with this

These are my extrapolations, not the paper's claims.

1. **A traffic-level monitor.** Collect last-token activations from a sliding window of, say, a few thousand requests, compute one barcode per window at a variance-selected layer, and alarm on a drop in 1-bar count. This matches the batch nature of the method and catches campaigns rather than single prompts.
2. **A per-prompt companion.** Use the local dispersion ratio, which is defined per point, as a cheap per-request feature next to a linear probe. The executed/refused split suggests it could flag "the model is elaborating the injected instruction" specifically.
3. **The matched-length control.** Run it first; it decides whether the rest is worth building.

## References

- Fay, García-Redondo, Wang, Dubossarsky, Monod. *The Shape of Adversarial Influence: Characterizing LLM Latent Spaces with Persistent Homology*. ICLR 2026. [arXiv:2505.20435](https://arxiv.org/abs/2505.20435) (v3 used here). Venue page: [ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10006846).
- Abdelnabi et al. *Get my drift? Catching LLM task drift with activation deltas* (TaskTracker), SaTML 2025.
- Abdelnabi et al. *LLMail-Inject: A dataset from a realistic adaptive prompt injection challenge*, arXiv:2506.09956.
- Bauer. *Ripser: Efficient computation of Vietoris-Rips persistence barcodes*, JACT 2021.
- On this site: [Persistent topological features in LLMs](/blog/paper-reading/ai-interpretability/persistent-topological-features-in-large-language-models), [the linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis), [prompt injection in agents](/blog/machine-learning/ai-agent/prompt-injection-in-agents), and [safety geometry collapse in multimodal LLMs](/blog/paper-reading/ai-safety/safety-geometry-collapse-in-multimodal-llms-and-adaptive-drift-correction).
