---
title: "Concepts Whisper: Why LLM Concept Directions Hide in the Spectral Tail"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How a failed cross-lingual alignment experiment exposed that word-level concepts in 17 transformers live in the low-variance tail of the unembedding covariance, while the vocabulary puts the same concepts in the high-variance head."
tags: ["paper-reading", "ai-interpretability", "spectral-anti-concentration", "linear-representation-hypothesis", "causal-inner-product", "unembedding", "activation-steering", "sparse-autoencoders", "superposition", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Concepts Whisper: Spectral Anti-Concentration and the Dual Geometry of Transformer Representations"
  authors: "Pratyush Acharya, Nuraj Rimal, Habish Dhakal"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.2362/"
---

> [!tldr]
> - **Claim.** Take the covariance of a model's unembedding rows and sort its eigenvectors from loud (high variance) to quiet (low variance). Concept directions read out of the residual stream put most of their energy in the quiet end. The authors call this spectral anti-concentration.
> - **Evidence.** All 17 base models in the core suite anti-concentrate (mean Gini deviation $-0.282$, model-level $p = 3.8 \times 10^{-9}$), and the effect replicates with SAE features and linear probes, which involve no subtraction.
> - **The surprise.** The same concepts built from static unembedding rows do the opposite and concentrate in the loud end. The paper calls this the dual geometry: the forward pass rotates meaning out of the head and into the tail.
> - **Where to be careful.** Against norm-matched random directions the effect holds in 13 of 17 models, not 17. The functional story (the loud head carries syntax, so steering there breaks fluency) rests on a post-hoc validity window and reverses for Qwen 2.5 on POS probing.

Most interpretability work assumes a concept is a direction in activation space, and quietly assumes something else: that the interesting directions are the big ones. PCA, low-rank projections and "top singular vector" heuristics all keep the high-variance part of a representation and discard the rest.

This paper began as an attempt to improve cross-lingual concept transport and ended up arguing that the second assumption is backwards. Word-level concepts live in the directions where the model's vocabulary varies least. Concepts do not shout. They whisper.

The overview figure is the mental model. Eigenvectors of the unembedding covariance run left to right from the loud head to the quiet tail. Orange directions built from the vocabulary pile up on the left; blue directions recovered from contextual activations by three methods pile up on the right.

![Figure 1 from Acharya, Rimal and Dhakal (2026): the dual geometry, with vocabulary contrasts concentrating in the high-variance head and activation-space concept directions anti-concentrating in the low-variance tail](/imgs/blogs/concepts-whisper-spectral-anti-concentration-and-the-dual-geometry-of-transforme-fig1.webp)

## 1. The coordinate system: the unembedding covariance and its eigenbasis

**The problem.** To say a concept "lives in the tail" you need fixed, ranked axes and a way to say how much of a direction falls on each. Raw neuron coordinates are ordered by nothing meaningful, and transformer activations are anisotropic, with a few outlier dimensions carrying most of the variance.

**The analogy.** In a hall with one very loud conversation, find the axis of that conversation, then the next loudest, down to near silence. Each axis is a "channel" ranked by its volume. The question is which channels a whisper uses.

**The mechanism.** The channels come from the unembedding matrix, which turns the final hidden state into next-token logits. Average the outer products of its rows and add a small ridge. The eigenvectors of that matrix are the channels; the eigenvalues say how much the vocabulary varies along each.

**The math.** For a token set $L$, the paper defines

$$
\Sigma_L = \frac{1}{|L|} \sum_{w \in L} \gamma(w)\,\gamma(w)^\top + \tau I,
$$

where $\gamma(w) \in \mathbb{R}^d$ is the unembedding row of word $w$, $d$ is the hidden dimension (896 to 5120 in their suite), $|L|$ is the number of tokens in the set, $\tau$ is a ridge term and $I$ is the $d \times d$ identity. Strictly it is an uncentered second moment; centering leaves the effect unchanged. I write $\Sigma$ for short.

Diagonalize it as $\Sigma = U \Lambda U^\top$, with orthonormal eigenvectors $u_1, \dots, u_d$ (the columns of $U$) and eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d$ on the diagonal of $\Lambda$. The paper's name for $u_1$ and its neighbours is the high-variance head; the last eigenvectors form the low-variance tail. For any concept vector $v \in \mathbb{R}^d$, the fraction of its energy on eigenvector $u_i$ is

$$
E_i = \frac{(v^\top u_i)^2}{\lVert v \rVert^2}, \qquad \sum_{i=1}^{d} E_i = 1.
$$

$E_i$ is the squared cosine between $v$ and channel $i$, so the $E_i$ form a distribution over channels.

**Worked example in 2D.** Take $d = 2$, with $\lambda_1 = 9$ and $\lambda_2 = 1$, so the cloud of unembedding rows is stretched three times longer along $u_1$ than along $u_2$ (standard deviations are square roots of eigenvalues). In that eigenbasis, a vocabulary contrast $v_{\text{vocab}} = (0.949, 0.316)$ has energies $E_1 = 0.9$ and $E_2 = 0.1$. An activation concept $v_{\text{act}} = (0.316, 0.949)$ has $E_1 = 0.1$ and $E_2 = 0.9$.

![A 2D sketch of the unembedding covariance as an ellipse with a long loud axis and a short quiet axis, a vocabulary contrast arrow lying along the long axis and an activation concept arrow lying along the short axis](/imgs/blogs/concepts-whisper-spectral-anti-concentration-and-the-dual-geometry-of-transforme-1.webp)

This previews why whitening matters. The causal inner product of Park et al. measures length as $\langle u, v \rangle_C = u^\top \Sigma^{-1} v$. In our 2D case, $\langle v_{\text{act}}, v_{\text{act}} \rangle_C = 0.1/9 + 0.9/1 \approx 0.91$, while $\langle v_{\text{vocab}}, v_{\text{vocab}} \rangle_C = 0.9/9 + 0.1/1 = 0.2$. Whitening by $\Sigma^{-1}$ inflates exactly the tail directions where the paper says concepts live.

**When it fails.** If a concept is multi-dimensional, or activation statistics differ sharply from unembedding statistics, these channels may be the wrong ruler. The paper varies how $\Sigma$ is built (Section 4) but never uses the activation covariance itself, a limitation it flags.

## 2. Measuring "where a concept lives": energy CDF, Gini deviation, SCM

**The problem.** You need one number per concept that says "head" or "tail", comparable between a 896-dimensional model and a 5120-dimensional one.

**The analogy.** Walk the channels from loudest to quietest, keeping two running totals: the share of the hall's sound passed, and the share of the whisper's energy passed. A whisper spread in proportion to loudness keeps the totals level. A whisper hiding in quiet channels lags until the very end.

**The math.** Define cumulative concept energy and cumulative variance up to the $k$-th eigenvector:

$$
C(k) = \sum_{i \le k} E_i, \qquad V(k) = \frac{\sum_{i \le k} \lambda_i}{\operatorname{Tr}(\Sigma)},
$$

where $\operatorname{Tr}(\Sigma) = \sum_i \lambda_i$ is the total variance. Plotting $C$ against $V$ puts every model on the unit square. The diagonal $C = V$ is the uniform baseline: energy proportional to variance. The paper's Gini deviation is the signed area between the curve and that diagonal, negative when the curve bows below it (anti-concentration). Written as an integral (my transcription of their verbal definition, with no extra scaling constant):

$$
G = \int_0^1 \big(C(V) - V\big)\, dV .
$$

The spectral center of mass (SCM) is the value of $V$ at which $C = 0.5$. An SCM near 1 means half the concept's energy only arrives in the very last, quietest channels.

**Worked example with four channels.** Let the eigenvalues be 4, 3, 2 and 1, so $\operatorname{Tr}(\Sigma) = 10$ and $V$ steps through 0.4, 0.7, 0.9 and 1.0. Compare three unit vectors:

| Vector | $E_1, E_2, E_3, E_4$ | $C$ at each step | Signed area $G$ | SCM |
| --- | --- | --- | --- | --- |
| Vocab contrast | 0.60, 0.25, 0.10, 0.05 | 0.60, 0.85, 0.95, 1.00 | +0.12 | 0.33 |
| Random direction | 0.25, 0.25, 0.25, 0.25 | 0.25, 0.50, 0.75, 1.00 | $-0.13$ | 0.70 |
| Activation concept | 0.05, 0.10, 0.25, 0.60 | 0.05, 0.15, 0.40, 1.00 | $-0.34$ | 0.92 |

For the activation concept, using trapezoids, the area under $C$ is ${0.4 \times 0.025 + 0.3 \times 0.10 + 0.2 \times 0.275 + 0.1 \times 0.70 = 0.165}$, so $G = 0.165 - 0.5 = -0.335$. Its SCM sits between $V = 0.9$ (where $C = 0.40$) and $V = 1.0$ (where $C = 1.00$): linear interpolation gives ${0.9 + 0.1 \times 0.1/0.6 \approx 0.92}$.

![A line chart of cumulative concept energy against cumulative variance for the four-eigenvalue worked example: the vocabulary contrast bows above the diagonal, a random direction bows slightly below it, and the activation concept bows far below it](/imgs/blogs/concepts-whisper-spectral-anti-concentration-and-the-dual-geometry-of-transforme-2.webp)

**When it fails, and the trap in that table.** Look at the random row. A direction that spreads energy perfectly evenly across channels still scores $G = -0.13$, because equal energy per channel is less than proportional energy for loud channels. Any anisotropic spectrum makes random vectors look anti-concentrated; in the paper's real spectra they score $-0.16$ to $-0.28$. So raw Gini cannot separate "concepts prefer the tail" from "the spectrum is lopsided". The honest comparison is against norm-matched random directions, the one to watch in Section 4.

## 3. The negative result that started it: Whitened Causal Alignment

**The problem.** Park et al. argued that the right geometry for [linear concept directions](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis) is the causal inner product, under which causally separable concepts are orthogonal (the same geometry behind [categorical and hierarchical concepts](/blog/paper-reading/ai-interpretability/the-geometry-of-categorical-and-hierarchical-concepts-in-large-language-models)). The [Platonic Representation Hypothesis](/blog/paper-reading/ai-interpretability/position-the-platonic-representation-hypothesis) suggests different models converge on shared structure. Together they suggest a recipe for moving a concept between models or languages: whiten both spaces, then rotate one onto the other.

**The mechanism.** Procrustes alignment finds the rotation $Q$ that best maps target representations onto source ones, minimizing $\lVert X_{\text{src}} - X_{\text{tgt}} Q \rVert_F$ subject to $Q^\top Q = I$, where $X_{\text{src}}$ and $X_{\text{tgt}}$ are matched sets of representations stacked as rows and $\lVert \cdot \rVert_F$ is the Frobenius norm. Whitened Causal Alignment (WCA) sandwiches that rotation between a whitening and an un-whitening:

$$
v_{\text{tgt}} = \Sigma_{\text{tgt}}^{1/2}\, Q^\top\, \Sigma_{\text{src}}^{-1/2}\, v_{\text{src}} .
$$

Right to left: whiten with the source's $\Sigma^{-1/2}$, rotate, re-color with the target's $\Sigma^{1/2}$.

**The test.** If WCA helps because the eigenvectors of $\Sigma$ carry meaning, random eigenvectors should hurt. If it only rescales loud directions, random eigenvectors with the same eigenvalues should do as well. The authors build matched-spectrum fakes,

$$
\Sigma_{\text{fake}} = V \Lambda V^\top ,
$$

where $\Lambda$ holds the true eigenvalues and $V$ is a Haar-random orthogonal matrix (a rotation drawn uniformly at random). They run the full WCA pipeline with real and with fake $\Sigma$ across 17 models and 4 language pairs (68 combinations), 5 seeds each, at $\tau = 0.1$.

![Figure 2 from Acharya, Rimal and Dhakal (2026): Real WCA and Fake WCA with randomized eigenvectors are indistinguishable across 68 model and language-pair combinations](/imgs/blogs/concepts-whisper-spectral-anti-concentration-and-the-dual-geometry-of-transforme-fig2.webp)

**The result.** Real WCA beats naive Procrustes 50.3% of the time (mean improvement $+0.0009$). Fake WCA beats it 51.0% of the time ($+0.0010$). The paired t-test gives $t = -0.063$, $p = 0.95$. Restricting to the three pairs that do not involve English (es-de, fr-de, fr-es) changes nothing: 49.2% real against 50.9% fake.

Any benefit of WCA comes from spectral regularization: damping loud directions regardless of where they point. That raised the next question. If the eigenvectors of $\Sigma$ carry no transport signal, what do they encode? Eigendecomposing $\Sigma$ for every model is where the concept vectors turned up in the tail.

## 4. Spectral anti-concentration across 17 models

**The setup.** The core suite is 17 decoder-only base models: Llama 3.2, Qwen 2.5 (0.5B to 14B), Qwen 3, Gemma 2, Mistral-7B, SmolLM2-1.7B and two mixture-of-experts models (OLMoE, JetMoE). Concepts are 27 directions from Park et al.'s counterfactual word pairs: verb morphology (10), semantic (7), grammatical (6) and language pairs (4).

The first extraction method is difference of means on final-layer pooled residual activations, where $h(w)$ is the activation for word $w$ and $N$ is the number of word pairs:

$$
v_{\text{dom}} = \frac{1}{N} \sum_{i=1}^{N} \big( h(w_i^{+}) - h(w_i^{-}) \big).
$$

For "walk / walked", $w^{+}$ is the past tense and $w^{-}$ the base form; averaging many pairs gives a "past tense" direction.

![Figure 3 from Acharya, Rimal and Dhakal (2026): aggregate spectral energy CDFs across 18 models fall below the uniform diagonal](/imgs/blogs/concepts-whisper-spectral-anti-concentration-and-the-dual-geometry-of-transforme-fig3.webp)

**The headline.** Taking the model as the unit of analysis (concepts inside one model share an eigenbasis, so they are not independent replicates), the mean Gini deviation is $-0.282$ and all 17 models are negative, one-sample $t = -11.5$, $p = 3.8 \times 10^{-9}$. Every concept category is negative in every model; the weakest category, grammatical, still gives $t = -9.5$. The average SCM is 0.926 for concepts against 0.758 for random directions, a gap of $+0.169$.

| Model | $d$ | Concept SCM | Random SCM | Gap | Gini |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B | 896 | 0.997 | 0.711 | +0.286 | $-0.356$ |
| Qwen3-8B | 4096 | 1.000 | 0.783 | +0.217 | $-0.359$ |
| Llama-3.2-3B | 3072 | 0.771 | 0.771 | +0.001 | $-0.159$ |
| Mistral-7B | 4096 | 0.908 | 0.792 | +0.116 | $-0.199$ |
| Mean of 17 | | 0.926 | 0.758 | +0.169 | $-0.282$ |

(Rows from the paper's Table 3.) An SCM of 1.000 means half the concept energy arrives only in the last sliver of variance.

**The number that matters more.** Recall the trap from Section 2. Against norm-matched random directions in the same eigenbasis, concepts sit further into the tail in 13 of 17 models (mean gap $-0.082$). The exceptions are Llama 3.2 (1B, 3B), Mistral-7B and OLMoE; Llama-3.2-3B's SCM gap of $+0.001$ is the same story. Random and concept SCM are uncorrelated across models ($r = 0.019$), another sign this is more than anisotropy.

**Robustness.** Across eight constructions of $\Sigma$ (language subset or full vocabulary or input embeddings, centered or not, frequency-weighted or not), mean Gini ranges from $-0.269$ to $-0.367$ and is significant in 16 or 17 of 17 models every time. Tripling the semantic set from 7 to 22 categories with 15 extra BATS relations (hypernyms, meronyms, antonyms and more) gives mean Gini $-0.278$, all 17 models negative.

**It emerges with depth.** At the embedding layer the mean Gini is near neutral ($-0.009$). It drops to $-0.17$ at layer 0, deepens to about $-0.30$ near mid-depth, and sits at $-0.277$ at the final layer. The transformer layers produce the tail placement; the token embeddings do not.

## 5. Ruling out the subtraction artifact

**The worry.** Difference of means subtracts paired activations. Anything shared by "walk" and "walked" cancels, and the loud directions are exactly where shared, generic content lives. A subtractive estimator could manufacture tail alignment by construction.

**Two estimators with no subtraction.** The first is SAE features: the top-k differentially activating features from Gemma Scope and Llama Scope, with each feature's decoder column used as the concept direction. The second is linear probes: L2-regularized logistic regression on uncentered final-layer activations, with the weight vector as the direction. The authors point out that L2 regularization biases a probe toward high-variance directions, so a probe finding the tail is a conservative test.

| Model (SAE, layer, width) | Mean Gini | $t$ | $p$ |
| --- | --- | --- | --- |
| Gemma-2-2b (top-1, layer 20, 16K) | $-0.230$ | $-23.6$ | ${4.5 \times 10^{-19}}$ |
| Gemma-2-2b (top-5) | $-0.240$ | $-51.3$ | ${1.2 \times 10^{-27}}$ |
| Gemma-2-9b (top-5, layer 31, 16K) | $-0.276$ | $-52.8$ | ${5.6 \times 10^{-28}}$ |
| Llama-3.1-8B (top-5, layer 24, 32K) | $-0.193$ | $-49.1$ | ${3.6 \times 10^{-27}}$ |

These p-values are within-model, across concepts, so they are descriptive. Dropping every concept that maps to a shared (collapsed) SAE feature, leaving 18, made the aggregate stronger.

Probes reach above 0.99 mean accuracy on Llama-3.2-3B (Gini $-0.167$) and Qwen2.5-3B ($-0.185$). On Gemma-2-9b they failed (21 of 26 concepts at chance, likely an RMSNorm interaction), so that model is excluded from probe claims. The number line puts everything on one ruler.

![A number line of Gini deviation showing difference of means, SAE features and linear probes clustered between minus 0.28 and minus 0.17, a grey band for random unit vectors, random token pairs near minus 0.10, and vocabulary contrasts alone at plus 0.07](/imgs/blogs/concepts-whisper-spectral-anti-concentration-and-the-dual-geometry-of-transforme-3.webp)

Notice the grey band. The activation methods sit inside or at the left edge of the range random unit vectors occupy, which is why 13 of 17 against matched nulls is the defensible claim and "17 of 17 negative" the generous one.

## 6. The dual geometry: the vocabulary does the opposite

**The construction.** Instead of reading concepts out of activations, read them straight off the unembedding matrix:

$$
v_{\text{unembed}} = \operatorname{mean}_i \big( \gamma(w_i^{+}) - \gamma(w_i^{-}) \big),
$$

over single-token pairs, where $\gamma$ is the same unembedding row as in Section 1. These static contrasts concentrate: their Gini is positive, the opposite sign from every activation-space estimator.

**The null.** Is that just because any difference of two unembedding rows lands in the loud directions? The authors draw 1,000 random token-pair differences from the same vocabulary. Random pairs mildly anti-concentrate (mean Gini about $-0.10$). Concept pairs concentrate (about $+0.07$). The gap is significant at $p \lt 10^{-4}$ on each of Qwen2.5-0.5B, Llama-3.2-1B, Gemma-2-2b and SmolLM2-1.7B, and the right panel shows it is carried by the bulk of concepts, not a few outliers.

![Figure 5 from Acharya, Rimal and Dhakal (2026): random token-pair differences mildly anti-concentrate while concept-specific unembedding pairs concentrate, on four models](/imgs/blogs/concepts-whisper-spectral-anti-concentration-and-the-dual-geometry-of-transforme-fig5.webp)

**The reading.** A concept contrast along high-variance directions moves logit differences the most, which is what an unembedding needs. Mid-computation, activations encode the same concept in the tail. With the layer trajectory from Section 4, the picture is a rotation during contextual processing: in the 2D toy, the concept starts along $u_1$ in the vocabulary and travels the residual stream along $u_2$.

This is the strongest argument against "it's just anisotropy": a lopsided spectrum would bias both views of a concept the same way, yet they have opposite signs in one eigenbasis.

## 7. Why concepts whisper: steering and syntax probing

**The hypothesis.** If the loud head is occupied by frequent, structural signal (syntax), then pushing a concept into the head should damage fluency more than pushing the same concept into the tail. And a classifier for part of speech should find more to work with in the head than in the tail.

**Split injection.** For each concept $v$, take its projection onto the top $k$ eigenvectors ("shouting") and onto the bottom $k$ ("whispering"), with $k = \lfloor 0.1 d \rfloor$:

$$
v_{\text{shout}} = U_{1:k} U_{1:k}^\top v, \qquad v_{\text{whisper}} = U_{d-k+1:d}\, U_{d-k+1:d}^\top v ,
$$

where $U_{a:b}$ is the $d \times k$ matrix whose columns are eigenvectors $u_a$ through $u_b$. Each component is added to the residual stream at four mid-depth layers (50, 62, 75 and 87% of depth) at a scale $\alpha$, and the damage is measured as perplexity increase on 10 held-out Wikipedia passages. (The projection notation is mine.) The effect size $d_z$ is the mean of the 27 per-concept shout-minus-whisper differences over their standard deviation; positive means shouting hurts more.

**The validity window.** At large $\alpha$ both arms destroy the model: on Mistral-7B at $\alpha = 5$, shouting raises perplexity by 18,000% and whispering by 59,000%. Comparing two collapsed models measures nothing, so the authors keep only configurations where both arms stay below a 1,000% increase. That leaves 13 of 30 configurations.

![Grouped bars of perplexity increase for shout and whisper injection on four models, with shout taller than whisper on gemma-2-2b, Llama-3.2-3B and Qwen2.5-3B, nearly equal on Mistral-7B, and an off-scale note for Llama-3.1-8B](/imgs/blogs/concepts-whisper-spectral-anti-concentration-and-the-dual-geometry-of-transforme-4.webp)

Inside the window, 7 configurations reach significance and all 7 favor shouting, spread across four of five models: gemma-2-2b ($d_z = 1.19$ at $\alpha = 20$), Llama-3.1-8B ($+383\%$ against $+223\%$, $d_z = 1.09$), Llama-3.2-3B ($d_z = 0.90$) and Qwen2.5-3B ($d_z = 0.60$). Mistral-7B has a single in-window configuration, not significant ($d_z = 0.31$, $p = 0.12$). The sweep's only significant reversal (Qwen2.5-3B at $\alpha = 20$) sits outside the window. A stricter 100% window still leaves five significant configurations, all positive.

**POS probing.** Train 13-class part-of-speech classifiers on 6,585 words from the first 500 UD English-EWT sentences, once on activations projected to the top-k subspace and once to the bottom-k.

| Model | Top-k acc. | Bottom-k acc. | Gap |
| --- | --- | --- | --- |
| gemma-2-2b | 0.554 | 0.506 | +0.048 |
| Llama-3.2-3B | 0.628 | 0.576 | +0.052 |
| Qwen3-4B | 0.572 | 0.555 | +0.018 |
| Qwen2.5-3B | 0.557 | 0.576 | $-0.019$ |
| Qwen2.5-7B | 0.572 | 0.586 | $-0.014$ |

Six of eight models (Llama-3.1-8B, Mistral-7B and SmolLM2 also positive) put more POS information in the loud head. Both Qwen 2.5 models reverse; Qwen 3, with the same vocabulary, does not. Full-dimensional probes reach 78 to 86%, so the gaps are a few points.

**When it fails.** The authors say plainly that this functional half is partial. The window was chosen after the sweep. The 30 p-values are uncorrected. Effect sizes swing with $\alpha$: gemma-2-2b goes from $-0.29$ at $\alpha = 1$ to $+1.19$ at $\alpha = 20$. And nobody tested whether whisper-steering still moves the concept as strongly.

## 8. What it means for interpretability practice

The paper draws three implications. The framing of each as a practical rule is mine; the paper offers them as candidates.

- **Low-rank views can miss concepts.** PCA plots and top-k SVD truncation are biased toward the head, the wrong place for tail-dwelling concepts. This also fits the old observation that whitening improves sentence embeddings: as the 2D example showed, $\Sigma^{-1}$ amplifies tail directions.
- **Steering might be cleaner in the tail.** Projecting a steering vector onto the low-variance subspace before adding it may reduce fluency damage on models where the asymmetry shows up. Whether it preserves the intended edit is untested.
- **A spectral face of superposition.** If syntax occupies the loud directions, the effective dimension left for semantics is $d_{\text{eff}} \ll d$, and semantic features are pushed into superposition even when $d$ is large. This connects the paper to the toy-model picture of [superposition](/blog/machine-learning/ai-interpretability/what-is-superposition), though nothing in the experiments measures superposition directly.

On scale, the SCM gap stays positive across Qwen 2.5 (0.5B to 14B, $+0.205$ to $+0.286$) and Qwen 3 (0.6B to 8B) with no monotone trend, and the MoE models behave like dense ones.

## Critique

**What is strong.** The WCA test is the right control: same eigenvalues, random eigenvectors, a clean null. Anti-concentration replicates with three estimators that fail differently and survives eight constructions of $\Sigma$. The dual geometry rules out spectrum-only explanations. And the paper's claim table separates robust from partial findings.

**What is weaker.**

- The headline "17 of 17" is against the uniform diagonal, which random vectors also fail. The defensible version is 13 of 17 against matched nulls, with a modest mean gap of $-0.082$. The prose sometimes leans on the stronger number.
- The concepts are word-level pairs, mostly single tokens. Honesty, refusal or plans may behave differently, as the limitations admit.
- The ruler is the unembedding second moment. Finding that activations avoid the vocabulary's loud directions is partly a statement about how far mid-network activations drift from output space. An activation-covariance ruler is the missing companion.
- The functional story uses a post-hoc window and uncorrected tests, and the POS reversal on Qwen 2.5 is unexplained. The paper's "candidate mechanism" wording is the right strength.

**What would change my mind.** If the anti-concentration gap against norm-matched random directions shrank to zero when the eigenbasis comes from the activation covariance at the same layer, I would read the effect as a mismatch between output-space and residual-space geometry rather than a property of concepts. In the other direction, if whisper-steering at matched concept-shift strength consistently preserved fluency better across a pre-registered $\alpha$ grid, I would upgrade the syntax-in-the-head story from candidate to likely.

## References

- Acharya, P., Rimal, N. and Dhakal, H. (2026). *Concepts Whisper: Spectral Anti-Concentration and the Dual Geometry of Transformer Representations.* EMNLP 2026. [https://aclanthology.org/2026.emnlp-main.2362/](https://aclanthology.org/2026.emnlp-main.2362/)
- Code and data: [https://github.com/pratyush-acharya/spectral_anti_concentration](https://github.com/pratyush-acharya/spectral_anti_concentration)
- Park, K., Choe, Y. J. and Veitch, V. (2024). *The Linear Representation Hypothesis and the Geometry of Large Language Models.* ICML 2024.
- Huh, M., Cheung, B., Wang, T. and Isola, P. (2024). *The Platonic Representation Hypothesis.* ICML 2024.
- Related on this site: [The linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis), [The geometry of categorical and hierarchical concepts](/blog/paper-reading/ai-interpretability/the-geometry-of-categorical-and-hierarchical-concepts-in-large-language-models), [What is superposition](/blog/machine-learning/ai-interpretability/what-is-superposition).
