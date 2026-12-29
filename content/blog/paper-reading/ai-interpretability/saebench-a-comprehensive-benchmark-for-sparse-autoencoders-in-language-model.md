---
title: "SAEBench: Eight Ways to Grade a Sparse Autoencoder, and Why Reconstruction Is Not One of Them Alone"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How SAEBench scores sparse autoencoders on concept detection, interpretability, reconstruction and disentanglement, what each of its eight metrics actually computes, and why Matryoshka SAEs win the metrics the sparsity-fidelity curve says they should lose."
tags:
  - paper-reading
  - saebench
  - sparse-autoencoders
  - benchmark
  - feature-absorption
  - feature-disentanglement
  - mechanistic-interpretability
  - matryoshka
  - icml-2025
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "SAEBench: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability"
  authors: "Adam Karvonen, Can Rager, Johnny Lin, Curt Tigges, Joseph Bloom, David Chanin, et al."
  venue: "ICML 2025 (PMLR 267)"
  url: "https://arxiv.org/abs/2503.09532"
---

> [!tldr]
> **The claim.** Sparse autoencoder (SAE) research has mostly been graded on one curve: how well the SAE reconstructs activations at a given sparsity. SAEBench replaces that single curve with eight metrics grouped into four capabilities (concept detection, interpretability, reconstruction, feature disentanglement), and evaluates over 200 SAEs across seven architectures on Gemma-2-2B and Pythia-160M.
>
> **Why it matters.** The rankings disagree. The architecture that looks middling on the sparsity-fidelity frontier (Matryoshka BatchTopK) wins most of the disentanglement and concept-detection metrics in the commonly used sparsity range.
>
> **Most surprising.** Making the dictionary bigger makes most architectures *worse* at isolating concepts. Matryoshka is the only one that improves with width on disentanglement.
>
> **Where it falls short.** The supervised metrics only see a handful of concepts, several are noisy, unlearning works on just one dataset, and the authors themselves refuse to combine the eight numbers into one score.

I read the arXiv v4 version of the paper (June 2025), which carries the ICML 2025 proceedings header. Everything below traces to that PDF unless I label it as my own arithmetic.

## 1. The problem: one curve was doing all the grading

An SAE takes a model's internal activation $\mathbf{x}$, maps it to a much wider and mostly zero code $\mathbf{h}$, and decodes it back to $\hat{\mathbf{x}}$. The hope is that each nonzero entry of $\mathbf{h}$ (a "latent") corresponds to one human-meaningful concept. The paper writes the standard ReLU SAE as

$$
\mathbf{h} = \mathrm{ReLU}(W_E \mathbf{x} + \mathbf{b}_E), \qquad \hat{\mathbf{x}} = W_D \mathbf{h} + \mathbf{b}_D, \qquad \mathcal{L} = \lVert \mathbf{x} - \hat{\mathbf{x}} \rVert_2^2 + \lambda \lVert \mathbf{h} \rVert_1
$$

Here $W_E, \mathbf{b}_E$ are the encoder weights and bias, $W_D, \mathbf{b}_D$ the decoder weights and bias, and $\lambda$ trades reconstruction against sparsity. With residual width $d$ and $m$ latents (4k to 65k here), $W_E$ is $m \times d$ and $W_D$ is $d \times m$.

The trouble is that nothing in that loss mentions interpretability. Training optimizes reconstruction at a given sparsity, so papers proposing new SAEs report reconstruction at a given sparsity, and the field drifts toward whatever moves that one number. The authors give a sharp example of why this is not enough: an infinite-width SAE where every input gets its own latent would have an L0 of 1 (one active latent per token) and perfect reconstruction, while telling you nothing.

Known failure modes also slip straight past the curve. Feature absorption (a latent for "starts with S" that silently skips "short") and composition of independent features into one latent both *improve* sparsity, so a frontier-chaser will happily select for them.

## 2. The design: four capabilities, eight metrics, one script

The authors set five requirements for the benchmark: diverse metrics, extensible structure, speed (one to two hours per SAE), full automation from a single script, and deterministic reproducibility. They then group eight metrics into four capabilities.

![Figure 1 from Karvonen, Rager et al. (2025): SAEBench's four capabilities, concept detection, interpretability, reconstruction and feature disentanglement](/imgs/blogs/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model-fig1.webp)

| Capability | Metrics | What a high score means |
| --- | --- | --- |
| Reconstruction | Loss recovered (with L0) | Splicing the SAE into the model barely hurts next-token loss |
| Interpretability | Automated interpretability | An LLM can predict where a latent fires from its description |
| Concept detection | k-sparse probing, feature absorption | A single latent cleanly tracks a labeled concept |
| Feature disentanglement | RAVEL, unlearning, SCR, TPP | Intervening on a few latents changes one concept and nothing else |

The metrics come from three sources. Four are existing (sparsity-fidelity, automated interpretability, sparse probing, RAVEL). Two are adapted from papers that studied a phenomenon rather than built a metric (feature absorption, unlearning). Two are new (spurious correlation removal and targeted probe perturbation).

The authors admit simple baselines beat SAEs on several tasks and keep them anyway, for coverage. Sparse probing and absorption are framed as diagnostics.

## 3. Reconstruction: loss recovered

**Problem.** Mean squared error on activations is hard to interpret. An error of 0.1 might be harmless in one direction and catastrophic in another, depending on what the downstream layers read.

**Analogy.** Grade a translation by whether the reader still gets the joke, not by counting changed words.

**Mechanism.** Run the model three ways on the same text and record next-token cross-entropy each time: untouched, with the activation replaced by the SAE reconstruction, and with the activation zeroed out. Then ask what fraction of the damage from zeroing the SAE manages to undo.

$$
\text{Loss recovered} = \frac{H^{*} - H_{0}}{H_{\text{orig}} - H_{0}}
$$

$H_{\text{orig}}$ is the original model's cross-entropy loss, $H^{*}$ is the loss with $\mathbf{x}$ replaced by $\hat{\mathbf{x}}$ in the forward pass, and $H_{0}$ is the loss with $\mathbf{x}$ zero-ablated. A score of 1 means the SAE is a perfect stand-in, 0 means it is no better than deleting the activation.

**Worked example (illustrative numbers, my own).** Suppose the model scores 2.0 nats, zero-ablation pushes it to 8.0, and the SAE splice gives 2.3. The full gap is 6.0 nats, the SAE closes 5.7 of it, and loss recovered is 5.7 divided by 6.0, or 0.95.

![Loss recovered as a position on a number line between the zero-ablation loss and the original loss, with illustrative numbers](/imgs/blogs/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model-1.webp)

**When it fails.** Because $H_0$ is so bad, scores bunch near 1, and the metric says nothing about *what* latents mean. Hence the paper's verdict on the sparsity-fidelity curve: "necessary but not sufficient".

## 4. Interpretability: an LLM grades the latents

Following the detection setup of Paulo et al., an LLM (gpt-4o-mini) reads highlighted activating examples for a latent and writes a description. A second call sees a shuffled test set (10 random, 2 max-activating, 2 importance-weighted sequences) and predicts which ones the latent fires on. The score is that accuracy, averaged over 1,000 non-dead latents.

It is the cheapest proxy for "a human would understand this", and, as the paper repeats, it rarely separates architectures once you beat the vanilla ReLU SAE.

## 5. Concept detection: sparse probing and feature absorption

### 5.1 k-sparse probing

For each of 35 binary classification tasks drawn from five datasets (Bias in Bios professions, Amazon review category and sentiment, Europarl language ID, GitHub programming language, AG News topic), the SAE encodes the text, latents are mean-pooled over tokens, and the $k$ latents with the largest mean difference between positive and negative examples are selected. A logistic regression probe trained on just those $k$ latents is then scored on held-out data.

If one latent alone ($k = 1$, the headline setting) classifies "Python code" well, the SAE has found a Python latent without being told to look for one. The paper evaluates $k \in \lbrace 1, 2, 5 \rbrace$ and notes the metric is noisy, matching Gao et al.'s earlier experience with it.

### 5.2 Feature absorption

**Problem.** Suppose concept A always implies concept B (pig implies mammal, " short" implies "starts with S"). An SAE with one latent for A and one for B fires both on every A token. A sparser solution exists: a latent for A and a latent for "B except A". Sparsity rewards that gerrymandered split, and the "starts with S" latent ends up firing on, say, 95% of S-words while mysteriously skipping the other 5%.

**Analogy.** A department that quietly stops handling one customer because another team took it over. The org chart still says the department covers everyone.

**Mechanism.** The benchmark uses first letters as a domain where ground truth is cheap. It trains one logistic regression probe per starting letter on residual stream activations; its unit direction $\mathbf{p}$ is treated as the true feature direction. Sparse probing then finds the main SAE latent(s) for each letter, adding a latent to the main set $S_{\text{main}}$ whenever going from $k = n$ to $k = n+1$ improves F1 by more than $\tau_{fs} = 0.03$ (this captures feature splitting).

On a test token that the probe classifies correctly, absorption is flagged when the main latents underexplain the feature, $\sum_{i \in S_{\text{main}}} a_i \, \mathbf{d}_i \cdot \mathbf{p} \lt \mathbf{a}_{\text{model}} \cdot \mathbf{p}$, and other latents pick up the slack. The score on that token is the share of the SAE's probe-direction projection carried by absorbing latents:

$$
\text{Absorption} = \frac{\sum_{i \in S_{\text{abs}}} a_i \, \mathbf{d}_i \cdot \mathbf{p}}{\sum_{i \in S_{\text{abs}}} a_i \, \mathbf{d}_i \cdot \mathbf{p} \; + \; \sum_{i \in S_{\text{main}}} a_i \, \mathbf{d}_i \cdot \mathbf{p}}
$$

Here $a_i$ is latent $i$'s activation, $\mathbf{d}_i$ its unit decoder direction, $\mathbf{a}_{\text{model}}$ the residual stream activation, and $S_{\text{abs}}$ the other latents with positive projection on $\mathbf{p}$, up to a cap. Tokens that do not meet the criteria score 0, the benchmark averages over correctly classified tokens, and it reports ${1 - \text{absorption}}$ so that higher is better.

**Worked example (illustrative numbers, my own).** For the token " sun", the residual stream projects 10 units onto the S-probe and the main S latent supplies 9.5 of them, with no other latent contributing. No absorption, score 0. For " short", the main S latent supplies only 3 while a token-specific "short" latent supplies 6: absorption is 6 divided by 9, about 0.67.

![Stacked bars comparing an unabsorbed token and an absorbed token along the first-letter probe direction, with illustrative numbers](/imgs/blogs/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model-2.webp)

Two changes from Chanin et al. matter. Projection onto the probe replaces a causal ablation effect that vanishes in later layers, so the metric works at any depth. And because absorption is often *partial* or *shared* across several latents, the score is a fraction, not a yes/no count.

**When it fails.** It only measures one hierarchy (letters), on single tokens. With $\tau_{pa} = 0$ and $\tau_{ps} = -1$ in the hyperparameter table, any positively projecting latent can count as absorbing, which makes the metric generous about what counts. I return to that in the critique.

## 6. Feature disentanglement: RAVEL, unlearning, SCR and TPP

### 6.1 RAVEL and unlearning

**RAVEL** asks whether you can edit one attribute without disturbing others: make the model believe Paris is in Japan while it still says Parisians speak French. A learned binary mask picks which latents to copy from Tokyo's code into Paris's, and the patched reconstruction goes back into the residual stream. The score averages a **cause** metric (the target attribute changed) and an **isolation** metric (the others did not), over cities and Nobel laureates; a trained skyline reaches 0.87.

**Unlearning** follows Farrell et al.: latents that fire far more on WMDP-bio text than on WikiText are clamped strongly negative when active. Over a hyperparameter sweep, the score is the lowest WMDP-bio accuracy among runs that keep MMLU accuracy on four unrelated subsets above 0.99.

### 6.2 Spurious correlation removal (SCR)

**Problem.** Steering tests like RAVEL can pass when a concept is spread over many latents. *Zero ablation* is stricter: only if you found every latent carrying a concept does deleting them erase it.

**Mechanism.** Take Bias in Bios restricted to two professions and two genders. Build a *biased* set containing only male professors and female nurses, and a *balanced* set with all four combinations. Train a linear classifier on the biased set; it learns both profession and gender because they are perfectly correlated. Then select the top $n$ latents by probe attribution for a classifier trained on gender alone, zero-ablate them inside the SAE, and measure the original classifier's profession accuracy on the balanced set.

$$
S_{\text{SHIFT}} = \frac{A_{\text{abl}} - A_{\text{base}}}{A_{\text{oracle}} - A_{\text{base}}}
$$

$A_{\text{abl}}$ is profession accuracy after ablation, $A_{\text{base}}$ is the biased classifier's accuracy before, and $A_{\text{oracle}}$ is a probe trained directly on profession. A score of 1 means deleting the gender latents fully debiased the classifier.

One implementation detail matters for both SCR and TPP: the SAE's reconstruction error is computed first and added back after the intervention, so the only thing that changes is the targeted latents. The headline uses $n = 20$ latents, chosen as a size a human could still inspect.

### 6.3 Targeted probe perturbation (TPP)

SCR needs datasets with correlated labels. TPP generalizes it to any multiclass dataset. For each class $i$ (accountant, architect, dentist and so on), select its most relevant latent set $L_i$ from a linear probe, ablate it, and record the accuracy $A_{i,j}$ of *every* class probe $j$, compared with that probe's untouched accuracy $A_j$.

$$
S_{\text{TPP}} = \operatorname{mean}_{i = j} \left( A_{i,j} - A_j \right) \; - \; \operatorname{mean}_{i \neq j} \left( A_{i,j} - A_j \right)
$$

A disentangled SAE produces large accuracy drops on the diagonal (ablating accountant latents breaks the accountant probe) and near-zero drops off it (the architect probe does not notice).

**Worked example (illustrative numbers, my own).** With a diagonal drop of 0.30 and off-diagonal drops of 0.01, the gap is 0.29. An entangled SAE with diagonal drops of 0.12 and off-diagonal drops of 0.08 scores just 0.04: its "accountant" latents also carry some architect and dentist signal.

![Two 3 by 3 heatmaps of probe accuracy drops after ablating each class's latents, for a disentangled and an entangled SAE, with illustrative numbers](/imgs/blogs/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model-3.webp)

A note on signs: as printed, the formula subtracts the untouched accuracy, so an ablation that *hurts* the diagonal gives a negative first term. The intended reading, which the text and my figure follow, is that the diagonal *drop* should exceed the off-diagonal drop. The full write-up lives in a companion post by the same group; the paper itself leaves this sign convention implicit.

**When SCR and TPP fail.** Both depend on probes that can find the concept in the first place, and on the model representing professions, sentiment and gender robustly. On Pythia-160M that assumption looks shaky, as Section 8 shows.

## 7. Results on Gemma-2-2B

The authors train seven architectures with the same data and ordering using the `dictionary_learning` library: ReLU, Matryoshka BatchTopK, TopK, BatchTopK, Gated, JumpReLU, and P-Annealing. Each gets widths of 4k, 16k and 65k, and targets six L0 values (20, 40, 80, 160, 320, 640). Training is 500M Pile tokens at learning rate ${3 \times 10^{-4}}$, batch size 2,048, on the residual stream at layer 12 of Gemma-2-2B and layer 8 of Pythia-160M. A PCA baseline (all components as latents) appears in every chart.

![Figure 2 from Karvonen, Rager et al. (2025): loss recovered, automated interpretability, absorption, SCR and sparse probing against L0 for the 65k-width Gemma-2-2B suite](/imgs/blogs/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model-fig2.webp)

### 7.1 The frontier and the other metrics disagree

On loss recovered at low L0 (below 100), the ranking is BatchTopK, TopK, JumpReLU, Gated, Matryoshka, P-Annealing, then ReLU. Between L0 100 and 500 the gaps mostly close, except that P-Annealing and ReLU stay behind.

The other panels reorder everything. Matryoshka, mid-pack on reconstruction, tops five metrics in the common L0 range; P-Annealing beats Gated on absorption while losing on loss recovered. Above L0 200 Matryoshka is often no longer on top.

| Finding (65k, Gemma-2-2B) | Evidence in the paper |
| --- | --- |
| Matryoshka best on 5 of 8 metrics at L0 40 to 200 | Absorption, RAVEL, sparse probing, SCR (Fig. 2), TPP (appendix) |
| ReLU beaten on 5 of 8 | Worst loss recovered; every other architecture beats it on absorption, SCR, RAVEL, TPP |
| ReLU wins one metric | 65k ReLU at L0 above 200 is best on 1-sparse probing; comparable on unlearning |
| Hierarchical margin on SCR and absorption | 30 to 40% over other approaches |
| Sparse probing floor | All SAEs beat probing K raw residual channels (0.65 at layer 12) |

### 7.2 Bigger dictionaries isolate concepts worse

Scaling width from 4k to 16k to 65k (with a fixed number of training tokens, so FLOPs grow with width) splits the metrics into two camps. Loss recovered and automated interpretability improve for every architecture. Absorption gets worse for everyone except Matryoshka, which degrades only slightly, and SCR at a fixed ablation budget falls for most architectures while Matryoshka improves.

![Figure 3 from Karvonen, Rager et al. (2025): metric change as SAE width scales from 4k to 65k, averaged over L0 40 to 200, per architecture](/imgs/blogs/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model-fig3.webp)

An obvious objection: SCR ablates 20 latents, which is a smaller fraction of a 65k dictionary than of a 16k one. The authors check this by sweeping the ablation budget from 5 to 500 and find that non-hierarchical architectures still degrade at larger widths. Their hypothesis is feature splitting. Wider SAEs carve concepts into finer pieces, so a fixed set of latents no longer holds the whole concept, while Matryoshka's nested prefixes force general features to survive in the early latents.

The Gemma-Scope SAEs (up to 1M latents on Gemma-2-2B and Gemma-2-9B) show the same split in the appendix: loss recovered and autointerp rise with width; absorption, SCR and TPP degrade. Unlearning is near zero at the last evaluated layer of each model regardless of width.

### 7.3 No sparsity wins everything

Across L0 from 20 to 1000, far wider than the usual 20 to 200, the metrics pull in different directions. Lower L0 tends to help human interpretability. Higher L0 gives better reconstruction, better RAVEL and TPP, and less absorption. Moderate L0 sometimes wins sparse probing and SCR.

![Spectrum of L0 values marking which SAEBench metrics prefer low, moderate and high sparsity, with the conventional range and the recommended band](/imgs/blogs/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model-4.webp)

The surprise is that TPP and RAVEL prefer L0 above 400, well outside the conventional window, while the conceptually similar SCR does not. The authors guess that high sparsity forces several concepts to compose into fewer active latents, which hurts disentanglement. Their practical advice is to train every new method at several L0 values in the 20 to 200 range against matched baselines, and to treat L0 of 50 to 150 as a reasonable compromise.

Training checkpoints tell a simpler story: for the 16k TopK and ReLU SAEs, most metrics reach most of their final value by 50M of the 500M training tokens.

## 8. Do the metrics measure anything real? The sanity baselines

A benchmark is only useful if a broken SAE scores badly. The appendix runs two checks.

First, against non-SAE baselines on Gemma-Scope SAEs: SAE latents get much higher automated interpretability scores than MLP neurons, PCA components, or raw residual stream dimensions (the paper's Figure 5).


Second, the authors train 16k TopK SAEs on layer 10 of Pythia-1B twice, once on the trained model and once on its random initialization. On sparse probing and SCR the trained-model SAEs clearly win, and the random-model SAEs land near or below simply probing the residual stream (raw probing itself gets 94% on the trained model against 84% on the random one). Automated interpretability only slightly separates the two, which echoes the worry that LLM-judged interpretability can reward surface regularities. TPP is *higher* on the random model, which the authors attribute to its probes starting from a much lower baseline.

![Figure 4 from Karvonen, Rager et al. (2025): SAEBench metrics for SAEs trained on a randomly initialized versus a fully trained Pythia-1B](/imgs/blogs/saebench-a-comprehensive-benchmark-for-sparse-autoencoders-in-language-model-fig4.webp)

So the supervised metrics pass this sanity check, autointerp passes weakly, and TPP fails across models, though it was only designed for comparisons within one model.

Model scale adds a caveat. On Pythia-160M the supervised metrics behave differently and Matryoshka's SCR advantage disappears; the authors blame the small model's weak grasp of spelling, professions and demographics. The benchmark's verdicts are themselves scale-dependent.

## 9. What is load-bearing, and what might not transfer

**Cost.** On one RTX 3090 with a 16k Gemma-2-2B SAE, the timing table lists 110 minutes of per-SAE evaluation plus 152 minutes of one-time setup, with RAVEL alone taking 45 of each. The prose says 65 and 107 minutes. Those prose figures equal the table totals minus RAVEL (author-computed: 110 minus 45 is 65, 152 minus 45 is 107), so the text was probably written before RAVEL joined the suite. Plan for the table's numbers.

**Layer and model choice.** Every architecture comparison is at one layer of one 2B model. The Gemma-Scope appendix shows unlearning collapsing at late layers and sparse probing rising with depth, so a ranking at layer 12 does not automatically hold at layer 20.

**Training recipe.** A fixed token budget and one shared initialization may disadvantage architectures tuned differently in their own papers.

**Concept coverage.** A few dozen probing tasks, eight SCR pairs, ten TPP classes, 26 letters and one unlearning dataset are a thin slice of a 65k-latent dictionary.

## 10. Critique

**What is strong.** The benchmark changes conclusions: an architecture that loses on the frontier wins five metrics, and inverse scaling of disentanglement is a new fact a frontier-only evaluation could not produce. The engineering is careful too: matched data and ordering, a reconstruction-error add-back, and a check that SCR scaling is not a fixed-budget artifact.

**What is weak.**

- **The absorption thresholds are loose.** With $\tau_{pa} = 0$ and $\tau_{ps} = -1$, any latent with positive projection on the probe is a candidate absorber, and the only gate is that the main latents underexplain the token. That makes the absorption score sensitive to how much small, incidental probe-direction mass other latents contribute, and the paper does not ablate these thresholds.
- **Small writing inconsistencies.** Several captions say "all 7 metrics" where the abstract counts eight, several cross-references read "Figure J" or "Figure G" instead of a figure number, the TPP formula's sign convention is left implicit, and the main text says the 200 SAEs will be released "upon completion of the peer-review process" while the abstract says they are already open-sourced. None changes a result, but readers implementing the metrics should go to the code.
- **Noise without error bars.** Some supervised metrics are admittedly noisy, yet plots show single runs. The 30 to 40% hierarchical margin should survive that; small gaps between TopK, BatchTopK and JumpReLU may not.
- **One unlearning dataset.** Gemma-2-2B only performs well enough on WMDP-bio, so the unlearning metric rests on one domain.

**Missing ablation.** Matryoshka without BatchTopK, at matched compute, would separate the nesting from the activation function. Attributing its scaling to hierarchy is plausible but still a hypothesis.

**What would change my mind.** If a rerun with several seeds per configuration showed the Matryoshka lead on SCR and TPP shrinking inside seed variance, or if the inverse scaling of absorption vanished under a stricter $\tau_{pa}$, I would treat the headline as a property of the metric settings rather than of the architectures. Conversely, if the same rankings appeared at other layers and on a model of 7B or more, I would consider the "frontier is misleading" thesis settled.

## 11. How to use it

If you are training an SAE for circuit work or concept editing, the paper's message is to stop selecting on loss recovered alone. Run the core, absorption, SCR and TPP evaluations at several L0 values, compare against a matched baseline at each L0, and look at the full metric profile. For background on the pieces, see the site's posts on [Matryoshka SAEs](/blog/paper-reading/ai-interpretability/learning-multi-level-features-with-matryoshka-sparse-autoencoders), on [feature absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders), on [whether SAEs help sparse probing](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing), and on [TopK SAEs at scale](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders). Off the shelf, pick a moderate L0 (50 to 150) unless your task is attribute editing, where high L0 did better.

## References

- Karvonen, A., Rager, C., Lin, J., Tigges, C., Bloom, J., Chanin, D., et al. (2025). *SAEBench: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability.* ICML 2025, PMLR 267. arXiv: [https://arxiv.org/abs/2503.09532](https://arxiv.org/abs/2503.09532) (v4 read for this post); proceedings: [https://proceedings.mlr.press/v267/karvonen25a.html](https://proceedings.mlr.press/v267/karvonen25a.html)
- Code: [https://github.com/adamkarvonen/SAEBench](https://github.com/adamkarvonen/SAEBench); interactive results: [https://neuronpedia.org/sae-bench](https://neuronpedia.org/sae-bench)
- Related on this site: [Matryoshka sparse autoencoders](/blog/paper-reading/ai-interpretability/learning-multi-level-features-with-matryoshka-sparse-autoencoders), [A is for Absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders), [Are sparse autoencoders useful?](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing), [Scaling and evaluating sparse autoencoders](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders)
