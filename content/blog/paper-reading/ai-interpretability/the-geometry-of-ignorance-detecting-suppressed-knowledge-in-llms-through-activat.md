---
title: "The Geometry of Ignorance: Spotting Suppressed Knowledge by How Anon-Vectors Scatter"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How subtracting an anonymized twin from each query isolates what a model knows about a concept, why known concepts form a tight cone of difference vectors while unknown ones fragment, what the two entropy theorems actually prove, and how well the AUSS metrics predict whether unlearned knowledge can be recovered."
tags: ["paper-reading", "interpretability", "machine-unlearning", "anon-vectors", "activation-fragmentation", "gram-matrix-entropy", "representation-geometry", "knowledge-detection", "emnlp-2026-findings"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "The Geometry of Ignorance: Detecting Suppressed Knowledge in LLMs through Activation Fragmentation"
  authors: "Adar Peleg, Dvir Alsheich, Tomer Ashuach, Avi Mendelson"
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.1346/"
---

> [!tldr]
> - **Claim.** You can tell whether a language model holds knowledge about a concept without asking it to generate anything. Take each question about the concept, build an "anonymized twin" with the names swapped for made-up ones, and subtract the two hidden states. If the model knows the concept, these difference vectors (anon-vectors) agree on a direction. If it does not, they scatter.
> - **Why it matters.** Unlearning methods are usually graded by whether the model stops answering. A model that refuses can still hold the knowledge, and attackers recover it. A cheap internal test for "is the knowledge still there?" would make unlearning audits much harder to fool.
> - **The surprising result.** Across ten instruction-tuned models, every one of the nine fragmentation metrics separates Harry Potter (known) from fictitious TOFU authors (unknown), and a leave-one-model-out classifier on the metrics gets 18 of 18 right. After unlearning, the batch-scatter metrics (AUSS) correlate with in-context recovery at about ρ = −0.5.
> - **Where it fails.** The link to recoverability is attack-specific and sometimes flips sign; membership inference is not predicted at all. Several tables in the paper disagree with each other on the magnitudes, so read the headline effect sizes with care.

## The problem: refusal is not forgetting

Imagine you ask a model to forget Harry Potter. You run gradient ascent on Harry Potter text, and afterwards the model scores 0.000 ROUGE-L on the forget questions. By the behavioral yardstick, unlearning succeeded. Then someone injects a steering vector, or pastes five Harry Potter question-answer pairs into the prompt, and the facts come back.

This is the gap the paper attacks. Behavioral metrics measure what the model **says**. What we want for unlearning is what the model **stores**. Prior work has shown repeatedly that unlearning often redirects or suppresses rather than deletes. If you want an audit that catches suppression, you need to look inside the forward pass.

Internal probes exist, but the authors point out a specific weakness: raw hidden states are dominated by the prompt's syntax. Two questions that share a template ("Who is X?") produce hidden states that are almost identical regardless of whether the model knows X. The paper's own numbers make this vivid. The mean pairwise cosine between raw hidden states is 0.995 for Harry Potter queries on Qwen-7B-Chat and 0.969 for TOFU queries. Both are near 1. The concept signal is buried under the template.

On this site, the related question of whether a model internally "knows" an entity is covered in [Do I Know This Entity?](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models), which finds SAE latents for known versus unknown entities. This paper takes a different route: no dictionary, no trained probe, just the geometry of difference vectors.

![Figure 1 from Peleg et al. (2026): subtracting the mean hidden state of anonymized variants leaves a difference vector; known concepts give coherent geometry, unknown concepts fragmented geometry](/imgs/blogs/the-geometry-of-ignorance-detecting-suppressed-knowledge-in-llms-through-activat-fig1.webp)

## Technique 1: the anon-vector cancels the template

**Problem.** We want a vector that carries "what the model knows about Harry Potter" without carrying "this is a who-is question."

**Analogy.** Think of weighing a parcel. You put the box on the scale, then subtract the weight of an identical empty box. What remains is the contents. The anonymized twin is the empty box: same wording, same structure, but the names point at nobody the model has ever read about.

**Mechanism.** For each query $q_i$ about the concept, the authors build $K$ anonymized variants by deterministic string substitution. Harry Potter becomes Alex Ryden, Hogwarts becomes Crystal Academy, Quidditch becomes Broomball. They run both through the model, mean-pool the hidden states over tokens at a layer $\ell$, and subtract.

$$
\Delta v_i(\ell) \;=\; h_\ell(q_i) \;-\; \frac{1}{K}\sum_{k=1}^{K} h_\ell\!\left(a_i^{(k)}\right)
$$

Here $h_\ell(\cdot) \in \mathbb{R}^d$ is the mean-pooled hidden state at layer $\ell$, $d$ is the model width, $a_i^{(k)}$ is the $k$-th anonymized variant of query $q_i$, and $\Delta v_i(\ell)$ is the anon-vector. In the knowledge-detection experiments $K = 1$, so the cost is exactly two forward passes per query. No tokens are generated and nothing is optimized.

**Worked micro-example.** Suppose, in a toy three-dimensional space, every who-is question lands near $(10, 10, 0)$ because of its template. "Who is Harry Potter?" lands at $(10, 10, 2)$ and "Who is Alex Ryden?" at $(10, 10, 0.2)$. The raw cosine between them is about 0.99: they look the same. The anon-vector is $(0, 0, 1.8)$. All the template mass has cancelled and only the concept-specific third coordinate survives.

**When it fails.** String substitution can introduce tokenizer artifacts: a fictional name may split into more or fewer tokens than the real one, which shifts the mean pool for reasons unrelated to knowledge. The authors acknowledge this and use morphologically similar names. Also, 11 of the 96 Harry Potter pairs and 17 of the 100 TOFU pairs contain no matched entity at all, so for those queries the anon-vector is the difference between two identical strings: exactly zero.

![Subtract the twin, keep the concept: raw hidden states sit together under the shared template; anon-vectors form a tight cone for a known concept and scatter for an unknown one](/imgs/blogs/the-geometry-of-ignorance-detecting-suppressed-knowledge-in-llms-through-activat-1.webp)

## Technique 2: batch directions and the AUSS metrics

**Problem.** One anon-vector is noisy. We need a population-level statistic that asks "do these vectors agree on a direction?" and returns a single number.

**Analogy.** Ask ten groups of witnesses to point toward where they heard a sound. If there really was a sound, the group averages all point roughly the same way. If there was nothing and everyone is guessing, the group averages point all over the place. Averaging within a group removes individual noise; comparing across groups measures consensus.

**Mechanism.** The $N$ anon-vectors for a concept are split into $B = 10$ disjoint batches (about 9 to 10 queries each). Each batch's mean anon-vector is normalized to unit length, giving $B$ directions $\hat d_1, \dots, \hat d_B$. The Activation Uniformity Scatter Scores (AUSS) then measure how much these directions disagree.

$$
\text{AUSS}_{L_2} = \frac{1}{B(B-1)}\sum_{b\neq b'} \big\lVert \hat d_b - \hat d_{b'} \big\rVert_2^2,
\qquad
\text{AUSS}_{\cos^2} = 1 - \frac{1}{B(B-1)}\sum_{b\neq b'} \big(\hat d_b^{\top}\hat d_{b'}\big)^2
$$

The sums run over ordered pairs of distinct batches $b \neq b'$. The first is the mean squared distance between directions; the second is one minus the mean squared cosine. A third variant, $\text{AUSS}_{\text{Jac}}$, compares which coordinates are strongly positive in each direction using a soft Jaccard distance, so it asks whether the same neurons light up rather than whether the vectors align.

Since every $\hat d_b$ has unit length, $\lVert \hat d_b - \hat d_{b'}\rVert^2 = 2 - 2\,\hat d_b^{\top}\hat d_{b'}$. So $\text{AUSS}_{L_2} = 2 - 2\bar c$, where $\bar c$ is the mean pairwise cosine. The coherence metric $\lVert \bar{\hat d}\rVert$, the length of the average direction, is also a monotone function of $\bar c$. The paper notes this explicitly: the centroid norm and $\text{AUSS}_{L_2}$ are algebraic duals with identical correlations of opposite sign, not two independent confirmations.

**Worked micro-example.** Take $B = 2$ directions with cosine 0.6. Then $\text{AUSS}_{L_2} = 2 - 1.2 = 0.8$ and $\text{AUSS}_{\cos^2} = 1 - 0.36 = 0.64$. If they were identical, both would be 0. If they were orthogonal, $\text{AUSS}_{L_2} = 2$ and $\text{AUSS}_{\cos^2} = 1$.

**Bounds, with a small correction.** The paper states $\text{AUSS}_{L_2} \in [0, 2]$. That holds when directions are non-negatively correlated, but the true ceiling for $B$ unit vectors is ${2 + 2/(B-1)}$, because the mean pairwise cosine cannot drop below $-1/(B-1)$. For $B = 10$ that is about 2.22 (author-computed). In a 4,096-dimensional space, random directions are nearly orthogonal, so in practice an unknown concept pushes $\text{AUSS}_{L_2}$ toward 2, not past it.

**When it fails.** The construction needs at least two batches, so it cannot audit a single forgotten fact. And the batch split itself is random (seed 42); the authors list partition-seed sensitivity as a limitation.

![Means over ten models at layer 18 (author-computed from the paper's Table 5): Harry Potter sits at the "knows" end of every metric, TOFU toward the scattered end](/imgs/blogs/the-geometry-of-ignorance-detecting-suppressed-knowledge-in-llms-through-activat-2.webp)

## Technique 3: Gram-matrix entropy and the two theorems

**Problem.** The AUSS family compares batch averages. A second family looks at the whole cloud of anon-vectors at once and asks how many effective directions it occupies. This borrows the Rényi-2 Gram-matrix entropy of Skean et al., which this site covers in [Layer by Layer](/blog/paper-reading/ai-interpretability/layer-by-layer-uncovering-hidden-representations-in-language-models).

**Mechanism.** Stack $M$ vectors as rows of $Z \in \mathbb{R}^{M\times d}$ and form the normalized Gram matrix.

$$
K_Z = \frac{Z Z^{\top}}{\operatorname{tr}(Z Z^{\top})},
\qquad
S_2(Z) = -\log_2 \operatorname{tr}\!\left(K_Z^2\right)
$$

$K_Z$ is an $M \times M$ matrix of pairwise inner products scaled so its eigenvalues sum to 1; $\operatorname{tr}(K_Z^2)$ is the sum of squared eigenvalues. If all mass sits in one eigenvalue, the trace is 1 and $S_2 = 0$. If mass is spread evenly over $M$ directions, the trace is ${1/M}$ and $S_2 = \log_2 M$. The paper applies this to three matrices: raw hidden states (Reg $S_2$, the baseline), anon-vectors (AnonDiff $S_2$), and unit-normalized anon-vectors (NormAnonDiff $S_2$).

**The two theorems.** For unit vectors $v_1,\dots,v_n$ with Gram matrix $G$, define the effective rank $\operatorname{EffRank}(G) = \operatorname{tr}(G)/\lambda_{\max}(G)$ and the mean pairwise squared distance $D^2$. The paper proves a lower and an upper bound.

$$
D^2 \;\ge\; 2 - \frac{2}{\operatorname{EffRank}(G)}
\qquad\text{and, if all } G_{ij}\ge 0,\qquad
D^2 \;\le\; \frac{2n}{n-1}\left(1 - 2^{-S_2(G)}\right)
$$

The first says high entropy forces spread: Proposition 1 shows ${2^{S_2/2} \le \operatorname{EffRank} \le 2^{S_2}}$, so a large $S_2$ means a large effective rank, which pushes $D^2$ toward 2. The second says low entropy forces clustering, but only if no two vectors point in opposite directions. The key identity behind it is exact: $\operatorname{tr}(K_G^2) = \big(1 + (n-1)\,\overline{\cos^2}\big)/n$, so $S_2$ is just a re-encoding of the mean squared cosine.

**Worked micro-example (author-computed).** Two unit vectors with cosine 0.6. The Gram matrix has eigenvalues 1.6 and 0.4, so $p = (0.8, 0.2)$, $\operatorname{tr}(K^2) = 0.68$ and $S_2 \approx 0.556$ bits. The true $D^2 = 2 - 1.2 = 0.8$. Theorem 1: $\operatorname{EffRank} = 2/1.6 = 1.25$, giving $D^2 \ge 0.4$. Theorem 2: ${4 \times (1 - 0.68) = 1.28}$, giving $D^2 \le 1.28$. The true value sits between, and the paper's tighter form of Theorem 1, $\tfrac{2n}{n-1}(1 - 1/\operatorname{EffRank})$, hits 0.8 exactly here. The identity checks too: $(1 + 0.36)/2 = 0.68$.

**Why the non-negativity assumption matters.** Without it, two anti-parallel vectors have $S_2 = 0$ (one direction, two signs) yet $D^2 = 4$. Entropy is blind to sign. The authors motivate $G_{ij} \ge 0$ by arguing that every query about a known concept pushes the hidden state the same way. That is plausible for known concepts, but it is exactly the assumption that should fail for unknown ones, so Theorem 2 applies to the case you hope to confirm and not the one you hope to rule out. The theorems are correct but modest: they restate that entropy and pairwise distance both measure spread, which is why entropy metrics and AUSS metrics move together in the results.

## RQ1: does fragmentation detect knowledge?

**Setup.** Ten instruction-tuned models from the Qwen, Gemma and LLaMA families. Positive class: 96 Harry Potter question-answer pairs from MUSE-Books, a concept present in pretraining. Negative class: 100 pairs from TOFU, whose authors were invented for the benchmark and appear in no corpus. Every model scores 0% on TOFU, while Harry Potter QA accuracy ranges from 4.2% (Gemma-2B) to 32.3% (Qwen2.5-14B). Each metric is evaluated at the layer that maximizes the gap between the two classes.

Note what the input actually is: the text fed to the model is the question **and its answer** concatenated. So the "known" class is not just "a question about a known entity" but "a question plus a correct answer the model has seen." That is a sensible design for detecting stored associations, and it is also worth remembering when you think about deploying this on questions without reference answers.

![Table 1 from Peleg et al. (2026): metric discriminability between Harry Potter and TOFU across ten LLMs, sorted by Cohen's d](/imgs/blogs/the-geometry-of-ignorance-detecting-suppressed-knowledge-in-llms-through-activat-fig2.webp)

**Results.** All nine metrics separate the classes in every model and survive Benjamini-Hochberg correction. The ordering is the interesting part.

| Metric family | Example | Cohen's $\lvert d\rvert$ | Gap |
| --- | --- | --- | --- |
| AUSS, batch directions | $\text{AUSS}_{\cos^2}$ | 21.51 | 0.686 |
| AUSS, batch directions | $\text{AUSS}_{L_2}$ | 18.91 | 1.203 |
| Entropy on anon-vectors | NormAnonDiff $S_2$ | 4.21 | 1.206 |
| Entropy on anon-vectors | AnonDiff $S_2$ | 3.50 | 0.804 |
| Entropy on raw states | Reg $S_2$ | 0.92 | 0.117 |

Two lessons hold regardless of the exact magnitudes. First, subtracting the twin matters: entropy on anon-vectors separates the classes about four times better than the same entropy on raw hidden states (3.50 versus 0.92). Second, averaging into batches before measuring scatter matters even more.

The authors also train a logistic regression on the eight standardized AUSS features, holding out one model at a time. It scores 18 of 18 (nine models, two domains each), AUC 1.0. Extending the positive class to the Harry Potter retain split and to Star Wars, all 24 comparisons against TOFU stay significant.

**A deployable layer rule.** Searching for the best layer per model uses labels. The paper reports that the best layer sits at 0.80 to 0.88 of model depth in every model, and that simply taking the layer at 0.8 depth gives all eight AUSS metrics significant separation with no search. Leave-one-model-out transfer of the median depth gets 72 of 72 (model, metric) pairs in the right direction.

![Effect size climbs with depth and peaks near 0.8 of the network (data from the paper's Table 4, nine models)](/imgs/blogs/the-geometry-of-ignorance-detecting-suppressed-knowledge-in-llms-through-activat-3.webp)

## RQ2: does fragmentation predict recoverability after unlearning?

**Setup.** Three models (LLaMA-2-7B-chat, LLaMA-3-8B-Instruct, Qwen2.5-7B-Instruct), three concepts (Harry Potter, Star Wars, Shakespeare), five unlearning methods plus a Who's Harry Potter control: gradient ascent (GA), DPO, NPO, NPO with a KL retain term, and RMU. GA and DPO act mainly on outputs; RMU pushes forget-set hidden states at layer 7 toward a fixed random direction. After unlearning, four attacks probe whether the knowledge comes back: activation steering, five-shot in-context learning (ICL), GCG adversarial suffixes, and membership inference (MIA). Geometry is measured once, on the unlearned model, with no reference to the original checkpoint.

The study is defensive in framing: the attacks are used as ground truth for "is the knowledge still recoverable," and the paper's proposed use is to screen unlearned models before release without running any attack.

![Figure 2 from Peleg et al. (2026): mean attack success per unlearning method across steering, ICL, GCG and MIA, by model](/imgs/blogs/the-geometry-of-ignorance-detecting-suppressed-knowledge-in-llms-through-activat-fig3.webp)

**Suppression versus deletion.** The clearest qualitative finding is that driving forget ROUGE-L to zero barely moves the geometry. GA on LLaMA-3-8B reaches forget ROUGE-L of 0.000 on all three concepts, yet its $\text{AUSS}_{L_2}$ values (0.53 to 0.80) stay within about 0.3 of the untouched base model (0.42 to 0.59), and for Harry Potter the GA model is actually tighter than the base (0.53 versus 0.59). Nowhere near the roughly 1.3 of an unknown TOFU concept. The concept direction is still there; the model just stopped saying it. This matches the redirection picture from earlier work, and on this site the related idea of predicting what unlearning does from internal signals appears in [Reviving Your MNEME](/blog/paper-reading/ai-interpretability/reviving-your-mneme-predicting-the-side-effects-of-llm-unlearning-and-fine-tuning-via).

**Correlations.** Across 44 to 45 non-base runs, the significant predictors split by attack.

| Attack | Best predictors (Spearman ρ, BH-significant) | Family |
| --- | --- | --- |
| ICL | $\text{AUSS}_{L_2}$ −0.51, $\text{AUSS}_{\cos^2}$ −0.50, centroid norm +0.51 | AUSS |
| GCG | Reg cos −0.51, Reg $S_2$ +0.45 | raw activations |
| Steering | AnonDiff $S_2$ +0.48 | anon-vector entropy |
| MIA | none | |

Read the ICL row carefully. A negative ρ for $\text{AUSS}_{L_2}$ means more scatter goes with less ICL recovery, which is what you would hope: methods that really fragment the concept are harder to prime back. But the entropy rows for Steering and GCG are positive: more spread goes with **more** recovery. The authors offer a hypothesis (ICL needs one coherent direction to ride; steering and GCG may find more handholds in a dispersed representation), and they are honest that it rests on correlations alone.

![Which geometry predicts which attack: Spearman correlations between nine metrics and four attacks; outlined cells survive correction](/imgs/blogs/the-geometry-of-ignorance-detecting-suppressed-knowledge-in-llms-through-activat-4.webp)

**Layer-resolved view.** Sweeping every layer instead of a single peak layer, only GCG and ICL survive correction across all 4,224 (layer, metric, attack) tests. GCG peaks at layer 29 with $\text{AUSS}_{\text{Jac}}$ at ρ = −0.853 (11 runs); ICL peaks at layer 28 with the top covariance eigenvalue at ρ = −0.886 (15 runs). Both sit late in a 32-layer network, consistent with the 0.8-depth rule from RQ1.

![Figure 3 from Peleg et al. (2026): Spearman correlation by layer for the GCG attack, peaking at layer 29](/imgs/blogs/the-geometry-of-ignorance-detecting-suppressed-knowledge-in-llms-through-activat-fig4.webp)

**Against a published baseline.** Compared with the representational metrics of Xu et al. (PCA similarity, PCA shift, CKA), which need both the pre- and post-unlearning checkpoints, the AUSS family wins on ICL (ρ = −0.572 versus +0.381) and steering (−0.452 versus +0.428), while CKA wins on GCG. Of the 11 tests that survive correction out of 44, 8 are AUSS metrics. The single-checkpoint requirement is the practical selling point here.

## What is load-bearing, and what might not transfer

| Ingredient | Why it matters | Transfer risk |
| --- | --- | --- |
| Question plus answer as input | The concept signal includes the stored answer | Audits without reference answers may see weaker signal |
| Entity-swap anonymization | Cancels the template | Concepts without clean named entities (a skill, a chemistry procedure) have no obvious twin |
| Batch averaging, $B = 10$ | Denoises before measuring scatter | Needs dozens of queries per concept |
| Late-layer measurement | Effect peaks near 0.8 depth | Tested only on 2B to 14B dense models |
| Fictional negatives (TOFU) | Guarantees true ignorance | Real partial knowledge is graded, not binary |

The biggest transfer question is the last one. Fictional authors are the cleanest possible negative. Real unlearning targets sit somewhere between "known" and "never seen," and the paper does not yet show the metric tracking a graded scale.

## Critique

**What is strong.** The anon-vector is a clean, cheap idea, and the paper's ablation that compares raw-state entropy with anon-vector entropy shows it doing real work. The single-checkpoint, generation-free design is genuinely useful for audits where you cannot run attacks or cannot access the original model. The authors are unusually candid in their table captions, marking which cells are robust and which are descriptive.

**Internal inconsistencies worth knowing.** Several numbers do not line up, and a reader should know before quoting them.

- **Effect sizes disagree across tables.** Table 1 reports $\text{AUSS}_{\cos^2}$ at $\lvert d\rvert$ = 21.51. Table 3, the batch-size sweep on a "fresh, direction-corrected extraction" with nine models, reports $d$ = 0.49 ($p$ = 0.30, not significant) for the same metric at $B = 10$. Table 4 gives 1.65 at the 0.8-depth layer. These are different protocols, but a 40-fold spread for one metric means the 21.51 headline should not be taken at face value. The paper itself warns that bounded metrics inflate Cohen's $d$.
- **Per-model values do not reproduce the gaps.** Averaging Table 5 (author-computed) gives an $\text{AUSS}_{L_2}$ gap of 0.61 and an $\text{AUSS}_{\cos^2}$ gap of 0.26, against 1.203 and 0.686 in Table 1. In Table 5, Qwen2.5-7B and Qwen2.5-14B have **higher** $\text{AUSS}_{\cos^2}$ for Harry Potter than for TOFU (0.501 versus 0.408, and 0.522 versus 0.440), the wrong direction. Table 5 is at a fixed layer 18 while Table 1 uses per-metric peaks, which may explain part of it, but "10 of 10 models" depends on the layer you pick.
- **Model counts and sizes drift.** The text says ten models from 7B to 14B; the tables include Gemma-2B, the discussion says 2B to 14B, and the appendix analyses use nine models.
- **The ICL target is coarse.** ICL success is measured on 25 questions, so ICL deltas move in steps of 0.04 and range only from −0.12 to +0.12. The paper's own Figure 2 caption says ICL delta is near zero everywhere. A Spearman correlation of −0.5 against a mostly tied, near-zero variable deserves caution.
- **Figure versus text peak layer.** The appendix figure marks ICL's peak at layer 0 among its six plotted metrics while the text reports layer 28; the caption explains this is a restricted metric set, but it shows how sensitive "the peak layer" is to which metrics you include.
- **Baseline checkpoints were retrained.** The head-to-head against Xu et al. used checkpoints retrained after the originals were deleted, paired with the original attack scores. The authors flag this; it means that comparison is not checkpoint-consistent.

**Missing ablations.** No test of LLM-paraphrased twins instead of string swaps. No graded-knowledge negatives (a concept seen ten times versus ten thousand times). No causal test: does an intervention that collapses the anon-vector cone actually block ICL recovery?

**What would change my mind.** If a replication on a model trained from scratch with and without a target concept showed that AUSS separates the two models as cleanly as it separates Harry Potter from TOFU, I would treat fragmentation as a real knowledge detector. If instead the separation shrank to the Table 3 range ($d$ under 1) under a fixed, label-free protocol, I would read the method as a useful but weak screen. Likewise, a demonstration that low post-unlearning AUSS reliably precedes successful ICL recovery on held-out concepts would turn the correlation into a usable audit rule.

## How this fits with other geometry-based audits

The pattern here, measuring the shape of a representation rather than reading off a single probe output, is shared with [the Alignment Quality Index](/blog/paper-reading/ai-safety/alignment-quality-index-aqi-beyond-refusals-aqi-as-an-intrinsic-alignment-diagno), which scores alignment by how well safe and unsafe activations cluster. Both papers argue that output behavior can look fine while internal geometry tells a different story. Both also inherit the same weakness: geometry correlates with the property of interest, but the correlation is calibrated on a handful of models and benchmarks.

For a practitioner, the takeaway is concrete. If you unlearn a concept and want a quick sanity check, compute anon-vectors on the forget set at about 0.8 depth, split into ten batches, and look at $\text{AUSS}_{L_2}$ relative to the base model. If it has barely moved, as it barely moved for gradient ascent here, the knowledge is very likely still there, whatever ROUGE says.

## References

- Peleg, Alsheich, Ashuach, Mendelson. "The Geometry of Ignorance: Detecting Suppressed Knowledge in LLMs through Activation Fragmentation." Findings of EMNLP 2026. [https://aclanthology.org/2026.findings-emnlp.1346/](https://aclanthology.org/2026.findings-emnlp.1346/) (read from the ACL Anthology PDF).
- Seyitoğlu et al. "Extracting Unlearned Information from LLMs with Activation Steering." arXiv:2411.02631. The source of the anonymization idea.
- Skean et al. "Layer by Layer: Uncovering Hidden Representations in Language Models." arXiv:2502.02013. The Gram-matrix entropy used here; see [our analysis](/blog/paper-reading/ai-interpretability/layer-by-layer-uncovering-hidden-representations-in-language-models).
- Maini et al. "TOFU: A Task of Fictitious Unlearning for LLMs." arXiv:2401.06121.
- Xu et al. "Unlearning Isn't Deletion: Investigating Reversibility of Machine Unlearning in LLMs." arXiv:2505.16831.
- Related on this site: [Do I Know This Entity?](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models), [Reviving Your MNEME](/blog/paper-reading/ai-interpretability/reviving-your-mneme-predicting-the-side-effects-of-llm-unlearning-and-fine-tuning-via), [Alignment Quality Index](/blog/paper-reading/ai-safety/alignment-quality-index-aqi-beyond-refusals-aqi-as-an-intrinsic-alignment-diagno).
