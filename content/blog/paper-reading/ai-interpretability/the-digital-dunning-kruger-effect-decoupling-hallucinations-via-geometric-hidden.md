---
title: "The Digital Dunning-Kruger Effect: Catching Hallucinations from the Shape of a Token's Path Through the Layers"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How GHOST turns four cheap numbers, two read from the layer-by-layer path of each hidden state and two from the top-10 output candidates, into a hallucination detector that rivals SelfCheckGPT at a few percent of its cost, and where its tables and its taxonomy run thin."
tags: ["paper-reading", "interpretability", "hallucination-detection", "ghost", "representation-geometry", "hidden-states", "white-box-detection", "uncertainty", "acl-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/the-digital-dunning-kruger-effect-decoupling-hallucinations-via-geometric-hidden-fig2.webp"
excerpt: "GHOST reads each generated token's hidden state as a path through the layers. A path that jerks between neighbouring layers signals a confused hallucination, a path that locks onto its final direction too early signals a stubborn one, and a Random Forest on four numbers does the rest."
paper:
  title: "The Digital Dunning-Kruger Effect: Decoupling Hallucinations via Geometric Hidden-state Observation for Semantic Truthfulness"
  authors: "Yueheng Mao, Min Yu, Gengwang Li, Jianguo Jiang, Gang Li, Meng Zhang, Zhen Xu, Weiqing Huang, Ming Liu"
  venue: "ACL 2026 (Long Papers)"
  url: "https://aclanthology.org/2026.acl-long.993/"
---

> [!tldr]
> - **Claim.** A hallucination leaves a geometric trace in the hidden states of the model that produced it. GHOST measures two such traces per generated token across the middle 80% of layers (how sharply the state turns between neighbouring layers, and how closely each layer already points at the final one), adds two output-side numbers (entropy and semantic spread of the top-10 candidates), and feeds the resulting four-number vector to a Random Forest.
> - **Why it matters.** The features come out of the single forward pass that generates the answer. The paper reports 0.08 to 0.18 seconds of added latency, against 7 to 17 seconds for five-sample SelfCheckGPT, with equal or better average AUPRC on four models and four benchmarks.
> - **Most surprising result.** One feature carries most of the weight. Dropping Representation Turbulence takes average AUPRC on Qwen2.5-1.5B from 0.9531 to 0.8862, while dropping Stubbornness, the feature the paper's title is about, moves it only to 0.9500.
> - **Where it is thin.** The Dunning-Kruger framing rests on a feature the ablation calls marginal and the error analysis names as the main miss. The large margin over SelfCheckGPT appears on one model only, a classifier is trained per dataset, and the cross-dataset numbers drop hard when training on FinanceBench.

## Why a white-box detector at all

Hallucination detection splits into two camps. Black-box methods such as SelfCheckGPT sample the model several more times and check whether the answers agree. They are accurate, but every check costs several extra generations.

White-box methods read the model's internals instead: output logits, attention maps, hidden-state statistics. They are cheap because the signals already exist in the forward pass. Their weakness is the confident error. If the model puts high probability on a wrong answer, an uncertainty metric built on probabilities has nothing to flag.

The authors call that confident error the Digital Dunning-Kruger Effect, after the 1999 finding that people with low skill tend to overrate their competence. Their bet is that a confidently wrong model still behaves differently inside, even when its output distribution looks calm. Figure 1 is the evidence they open with.

![Figure 1 from Mao et al. (2026): manifold deviation analysis, layer-wise hidden-state trajectories projected on the second principal component, with truthful paths in a narrow band and hallucinated paths either tracking that band or breaking away near mid-depth](/imgs/blogs/the-digital-dunning-kruger-effect-decoupling-hallucinations-via-geometric-hidden-fig1.webp)

The figure plots each response's hidden-state evolution across layers, projected onto the second principal component. Truthful responses sit in a narrow band and move smoothly. Hallucinated responses split in two: one group stays inside the truthful band, and another breaks away starting around 50% of the network's depth. That split is the whole taxonomy.

## Two ways to be wrong

The paper names the two groups after two ideas from psychology.

- **Confused hallucinations.** The model holds conflicting internal signals and has not settled them. The authors borrow Festinger's cognitive dissonance: the representation keeps changing direction as layers pull it different ways. Geometrically, the path jerks between neighbouring layers.
- **Stubborn hallucinations.** The model commits early to a wrong prior, say a memorised but incorrect fact, and never reconsiders. This is the Dunning-Kruger case. Geometrically, the path is calm and points at its final destination from the earliest layers.

The point of the split is that the two failures need opposite detectors. A turbulence measure catches the first and is blind to the second, because a stubborn path is, if anything, smoother than a truthful one. So GHOST measures both.

![Three vector fans, one per answer type: a truthful fan where layer arrows rotate in small even steps toward the final layer, a confused fan where consecutive arrows swing by large angles, and a stubborn fan where every arrow already lies on the final direction](/imgs/blogs/the-digital-dunning-kruger-effect-decoupling-hallucinations-via-geometric-hidden-1.webp)

Read each fan as one generated token. Every arrow is the token's hidden state at one layer, drawn as a direction. The angle between consecutive arrows is what turbulence measures, and the closeness of every arrow to the last one is what stubbornness measures. A truthful answer refines gradually, a confused one thrashes, and a stubborn one has made up its mind before the middle of the network.

## The GHOST pipeline

Figure 2 lays out the whole system. A question goes through the model. For every generated token, GHOST reads the hidden states from a band of middle layers and the top-K output distribution, turns them into four numbers, averages each number over the response, and hands the four averages to a classifier.

![Figure 2 from Mao et al. (2026): the GHOST architecture, hidden states from the transformer layers feed Representation Turbulence and Stubbornness, the top-K output distribution feeds Predictive Entropy and Semantic Divergence, and the four-dimensional feature vector goes to a classifier that labels the answer truthful or hallucinated](/imgs/blogs/the-digital-dunning-kruger-effect-decoupling-hallucinations-via-geometric-hidden-fig2.webp)

The setup in symbols: a model $M$ gets a prompt $x$ and generates $y = (y_1, \dots, y_N)$. The goal is a detector $f(x, y; M) \in \{0, 1\}$ that says whether $y$ contains a factual error. The hidden state of token $i$ at layer $l$ is $h_l^{(i)} \in \mathbb{R}^d$, where $d$ is the model width and $l$ runs from $L_{start}$ to $L_{end}$.

Unlike probes that read one key token (usually the last one), GHOST uses every generated token. The authors call the aggregation Calculate-then-Average: compute each metric per token, then take the mean over the response.

$$
V = \frac{1}{N} \sum_{i=1}^{N} v^{(i)}
$$

Here $v^{(i)}$ is any per-token metric and $V$ is its response-level feature. All four features follow this pattern.

## Technique 1: Representation Turbulence

**The problem.** A model torn between two answers should not settle cleanly. If the layers keep overwriting each other's work, the representation should change direction more between layers than it does when the model is sure.

**The analogy.** Watch a hiker walking to a summit. A hiker who knows the way takes a fairly straight path with gentle corrections. A lost hiker keeps turning, and the sharpness of the turns tells you how lost they are, whether or not they end up at the right summit.

**The mechanism.** For each token, take its hidden state at each selected layer. For each adjacent pair of layers, compute the cosine similarity between the two vectors. One minus cosine is the size of the turn. Average the turns over all adjacent pairs.

**The math.**

$$
v_{turb}^{(i)} = \frac{1}{L_{end} - L_{start}} \sum_{l=L_{start}}^{L_{end}-1} \left( 1 - \frac{h_l^{(i)} \cdot h_{l+1}^{(i)}}{\lVert h_l^{(i)} \rVert \, \lVert h_{l+1}^{(i)} \rVert} \right)
$$

The fraction is the cosine of the angle between the token's states at layer $l$ and layer $l+1$. It equals 1 when they point the same way, so one minus it is zero for no turn and grows with the angle. The prefactor divides by the number of adjacent pairs. The response feature $V_{turb}$ is the mean of $v_{turb}^{(i)}$ over the $N$ tokens.

**A worked micro-example.** Use 2D vectors and three layers (author-computed, for intuition only).

| Path | Layer states | Cosines of adjacent pairs | Turbulence |
| --- | --- | --- | --- |
| Smooth | (1, 0), (0.8, 0.6), (0.6, 0.8) | 0.80, 0.96 | ((1 - 0.80) + (1 - 0.96)) / 2 = 0.12 |
| Thrashing | (1, 0), (0, 1), (1, 0) | 0, 0 | ((1 - 0) + (1 - 0)) / 2 = 1.00 |
| Locked in | (0.6, 0.8) three times | 1, 1 | 0 |

The third row matters. A path that never moves has the lowest turbulence of all, lower than the honest smooth path. That is exactly the stubborn case, and it is why turbulence alone cannot be the whole detector.

**When it fails.** Two ways, both named in the paper's own error analysis. A model that is stable and wrong has low turbulence and slips through. And multi-step reasoning that is correct can still churn its representations hard on the way to the answer, which raises turbulence and produces a false alarm.

## Technique 2: Stubbornness

**The problem.** Catch the confident error, where the path is calm but the destination is wrong.

**The analogy.** A student who writes the final answer in the first minute of an exam and then copies it through every line of working. Each step agrees with the conclusion because the conclusion came first.

**The mechanism.** For each token, compare every intermediate layer's state with the token's final representation. If the early and middle layers already point where the last layer points, the model committed early.

**The math.**

$$
v_{stub}^{(i)} = \frac{1}{L_{end} - L_{start} + 1} \sum_{l=L_{start}}^{L_{end}} \frac{h_l^{(i)} \cdot h_{final}^{(i)}}{\lVert h_l^{(i)} \rVert \, \lVert h_{final}^{(i)} \rVert}
$$

The sum runs over every selected layer, so the prefactor counts layers instead of pairs. $h_{final}^{(i)}$ is the token's final-layer representation. The response feature $V_{stub}$ is again the token mean. The paper's fingerprint for a stubborn hallucination is the pair high $V_{stub}$ with low $V_{turb}$.

**Back to the toy paths.** With $h_{final}$ taken as the third state, the smooth path scores (0.6 + 0.96 + 1) / 3, about 0.85, and the locked-in path scores exactly 1. The thrashing path ends on (1, 0), so its cosines with the final state are 1, 0, 1, about 0.67.

![Illustrative line chart of cosine similarity to the final layer against relative depth from 0.1 to 0.9: the truthful curve rises gradually, the stubborn curve sits near 0.9 from the start, and the confused curve wobbles and breaks away near mid-depth](/imgs/blogs/the-digital-dunning-kruger-effect-decoupling-hallucinations-via-geometric-hidden-2.webp)

The chart is drawn to show the idea, not measured. Stubbornness is the average height of a curve, so the flat high curve wins. Turbulence relates to how jagged a curve is, so the wobbling curve wins. The truthful curve sits between the two on both counts, which is why a single threshold on either feature cannot separate it.

**One ambiguity worth flagging.** The paper never says whether $h_{final}$ is the model's last layer or the last selected layer $L_{end}$, which sits at 0.9 of depth. If it is $L_{end}$, the last term of the sum is always 1. That changes the scale of the feature but not its ranking, so it probably does not matter for a Random Forest, but a reimplementation has to pick one.

**When it fails.** By the paper's own account, stubbornness barely helps. Removing it from the full feature set lowers average AUPRC by 0.0031. The authors explain this as a frequency effect: premature-convergence hallucinations are a small share of the benchmark errors. They also concede that no dataset exists to test that explanation.

## Technique 3: Two output-side features

The geometric features read the hidden states. The other two read the output distribution, restricted to the top $K = 10$ candidate next tokens.

### Predictive Entropy

This is the classic uncertainty score, computed per token on the renormalised top-10 probabilities and then averaged over the response.

$$
V_{ent} = - \sum_{k=1}^{K} p_k \log p_k
$$

Here $p_k$ is the normalised probability of the $k$-th candidate. With natural logs, the maximum for ten candidates is $\log 10$, about 2.30, reached when all ten are equally likely. A distribution with one candidate at 0.91 and nine at 0.01 scores about 0.50 (author-computed).

### Semantic Divergence

Entropy has a blind spot. If the top candidates are "big", "large" and "huge", the model is uncertain about the word but not about the meaning. Semantic Divergence fixes this by ignoring probabilities altogether and asking how far apart the candidates are in meaning.

$$
V_{div} = \frac{1}{K(K-1)} \sum_{i=1}^{K} \sum_{j \neq i} \left( 1 - \frac{e_i \cdot e_j}{\lVert e_i \rVert \, \lVert e_j \rVert} \right)
$$

Here $e_i$ is the static input-embedding vector of the $i$-th candidate token, taken from the embedding table, not from context. The double sum covers every ordered pair of distinct candidates, and $K(K-1)$ counts those pairs, so the feature is an average pairwise cosine distance.

![Two panels with identical probability bars over five candidates: synonyms big, large, huge, vast, giant on the left and competing facts 1887, 1912, Paris, Lyon, never on the right, each with a sketch of how tightly the candidates cluster in embedding space](/imgs/blogs/the-digital-dunning-kruger-effect-decoupling-hallucinations-via-geometric-hidden-3.webp)

The bars are the same in both panels, so entropy gives both the same score (2.23 bits for these five bars, author-computed in base 2). Only the meaning spread differs. The synonym candidates sit close together in embedding space and score low divergence. The competing facts scatter and score high. That is the case the feature was built for: real factual confusion, not lexical hesitation.

**When it fails.** Static embeddings of single tokens are a weak proxy for meaning. Candidates that are the first pieces of multi-token words, numbers that tokenize into digits, and names that share subwords can all look closer or further than they are. The ablation agrees that the feature is secondary: removing it drops average AUPRC from 0.9531 to 0.9384.

## The classifier and the layer band

The four response-level numbers form the vector $v = [V_{turb}, V_{stub}, V_{ent}, V_{div}]$. The authors argue a linear boundary is not enough, and Table 1 of the paper backs this up on Qwen2.5-1.5B features: logistic regression reaches 0.8215 AUPRC on PopQA, an RBF SVM 0.9054, XGBoost 0.9382 and Random Forest 0.9801. Random Forest wins on every dataset, so it is the classifier everywhere else.

The chosen forest has 750 trees, maximum depth 40 and the square-root feature rule, found by 50-sample randomized search with 5-fold cross-validation. It uses balanced class weights per bootstrap sample. Each dataset gets a stratified 80/20 train and test split.

The layer band is the middle 80% of the network, 0.1L to 0.9L. The reasoning is architectural, not tuned: early layers mostly build token and position features, so their transitions are small and dilute the turbulence signal, and the last layers converge toward the logits for every answer, which would make every path look stubborn. Table 7 lists layers 3 to 25 for the 28-layer models and 3 to 29 for the 32-layer ones.

## What the results show

The evaluation covers four models (Qwen2.5-1.5B-Instruct, Gemma-3-4B-IT, Mistral-7B-Instruct-v0.3, DeepSeek-R1-Distill-Qwen-7B) and four datasets (PopQA, FinanceBench, RAGTruth, HaluEval). Labels come from gpt-oss-120b as a judge, checked against humans on 500 samples with Cohen's kappa of 0.82. Baselines cover logits (Predictive Entropy), internal states (INSIDE, LI, LapEigvals, UTH, HIDE, a LoRA probe) and sampling (SelfCheckGPT with five samples).

![Table 2 from Mao et al. (2026): AUPRC and F1 for nine methods on four base models across PopQA, FinanceBench, RAGTruth and HaluEval, with per-model averages](/imgs/blogs/the-digital-dunning-kruger-effect-decoupling-hallucinations-via-geometric-hidden-fig3.webp)

The averages tell a sharper story than the headline. Here is average AUPRC for GHOST, the strongest white-box baseline and SelfCheckGPT, with the GHOST margin over SelfCheckGPT computed by me.

| Base model | GHOST | Best white-box baseline | SelfCheckGPT | GHOST minus SelfCheckGPT (author-computed) |
| --- | --- | --- | --- | --- |
| Qwen2.5-1.5B | 0.9531 | 0.8574 (LapEigvals) | 0.8956 | +0.0575 |
| DeepSeek-R1-7B | 0.9819 | 0.9276 (LapEigvals) | 0.9788 | +0.0031 |
| Gemma-3-4B | 0.8677 | 0.8330 (UTH) | 0.8644 | +0.0033 |
| Mistral-7B-Instruct | 0.8667 | 0.8492 (UTH) | 0.8640 | +0.0027 |

Two readings. Against other white-box methods, GHOST wins every average, often by several points. Against SelfCheckGPT, the big gap shows up on Qwen alone; on the other three models the two are within about 0.003, which is a tie for practical purposes. "Matches SelfCheckGPT at a fraction of the cost" is the claim the table supports. "Beats it" holds for one model.

The paper also writes that GHOST is state of the art "across all evaluated LLM architectures and benchmarks". Per column, that is not quite true. SelfCheckGPT is higher on Qwen HaluEval (0.9245 against 0.9175), DeepSeek PopQA (0.9902 against 0.9876) and Mistral RAGTruth (0.8312 against 0.8263), and UTH reaches 0.9814 on Gemma PopQA against GHOST's 0.9623.

## Which feature does the work

Table 3 removes one feature group at a time on Qwen2.5-1.5B.

![Table 3 from Mao et al. (2026): ablation of feature groups on Qwen2.5-1.5B, all features against removing Entropy, Divergence, Turbulence or Stubbornness, with AUPRC and F1 per dataset and on average](/imgs/blogs/the-digital-dunning-kruger-effect-decoupling-hallucinations-via-geometric-hidden-fig4.webp)

The ranking of the drop in average AUPRC is clean: Turbulence (0.0669), Entropy (0.0305), Divergence (0.0147), Stubbornness (0.0031). Turbulence is the detector. Entropy, the oldest signal in the set, is second. The feature that carries the paper's title is last.

That is not necessarily damning. A feature built for a rare failure mode should look small in an average. But it means the experiments support "turbulence plus entropy is a strong cheap detector" much better than they support "we found the geometric signature of Dunning-Kruger overconfidence". The ablation only exists for one model, which is also the model with the unusually large lead.

## Where it breaks: distribution shift

A detector trained per dataset is only useful if it travels. Table 4 trains on one dataset and tests on the others, averaged over models.

![Table 4 from Mao et al. (2026): in-distribution AUPRC and F1 for the four base models and their average, followed by cross-dataset out-of-distribution results when training on one dataset and testing on the other three](/imgs/blogs/the-digital-dunning-kruger-effect-decoupling-hallucinations-via-geometric-hidden-fig5.webp)

Training on PopQA, RAGTruth or HaluEval transfers fairly well, with AUPRC roughly 0.80 to 0.89. Training on FinanceBench transfers badly: 0.7214 on PopQA, 0.6145 on RAGTruth and 0.6523 on HaluEval. The authors blame calibration, not the features: FinanceBench has the most skewed class balance and the most specialised vocabulary, so the forest learns a boundary tuned to that prior.

That explanation is plausible, but the table cannot separate it from the alternative that the feature distributions themselves shift. The paper lists feature distribution shift as a second cause, and its recommended fix, post-hoc calibration, is suggested and not tested. The text also promises a cross-model OOD experiment, training on one model's features and testing on another, and Table 4 never reports it.

![Scatter of answers by Representation Turbulence on the horizontal axis and Stubbornness on the vertical axis: truthful answers in the middle, confused hallucinations to the right, stubborn hallucinations at top left overlapping the truthful cloud, with hollow points at high turbulence marking complex but correct reasoning](/imgs/blogs/the-digital-dunning-kruger-effect-decoupling-hallucinations-via-geometric-hidden-4.webp)

This sketch puts the error analysis in one picture. Confused hallucinations sit far right and are easy. Complex but correct reasoning also lands at high turbulence and produces false positives. Stubborn hallucinations sit close to the truthful cloud, and the overlap, stable but wrong, is where most false negatives live. The paper calls that overlap the hardest case, which is honest, but it is also the case the title promises to decouple.

## The cost case

Efficiency is where GHOST is unambiguous. Everything comes from the generating pass, computed with vectorized operations over the stored hidden states.

| Base model | Generation time | SelfCheckGPT added | GHOST added | GHOST overhead (author-computed) |
| --- | --- | --- | --- | --- |
| Qwen2.5-1.5B | 1.82 s | 7.28 s | 0.08 s | 4.4% |
| DeepSeek-R1-7B | 4.21 s | 16.84 s | 0.18 s | 4.3% |
| Gemma-3-4B | 2.64 s | 10.56 s | 0.12 s | 4.5% |
| Mistral-7B-Instruct | 3.05 s | 12.20 s | 0.14 s | 4.6% |

The GHOST overheads match the paper's stated 4.3 to 4.6%, and cutting 7.28 seconds of added latency to 0.08 is a reduction of about 99% (author-computed), comfortably above the abstract's "over 90%". One oddity: every SelfCheckGPT figure is exactly four times the generation time, to the hundredth of a second, on all four models. Measured wall-clock times rarely line up that perfectly, and five samples would suggest five times, not four. The numbers look derived from a formula, and the paper does not say how.

## What to make of it

**What is strong.** The feature design is simple, cheap and easy to reproduce: two cosine averages over layers and two over the top-10 candidates. The turbulence signal is clearly real on these benchmarks, since removing it costs nearly seven AUPRC points. The error analysis names the method's blind spot rather than hiding it, and the latency case for production monitoring is strong.

**What is weak.**

- **The taxonomy outruns the evidence.** "Stubborn hallucination" is defined by the very feature that contributes least, and no experiment labels hallucinations as stubborn or confused and checks that the features sort them. Figure 1 shows a split; nothing quantifies it.
- **AUPRC without base rates.** AUPRC depends on the share of positives, and the paper never reports the hallucination rate per model and dataset. An AUPRC of 0.98 means less if 80% of answers are hallucinated.
- **Text and tables disagree in places.** Section 4.2 says it reports AUROC; every table reports AUPRC. Table 4's top half repeats Table 2's GHOST rows. And Table 7 gives Gemma-3-4B-IT 28 layers; as far as I know its public config lists more than that, which would make layers 3 to 25 something other than 0.1L to 0.9L for that model.
- **The SelfCheckGPT latencies** look computed, not measured, as noted above.
- **A per-dataset supervised classifier.** Each benchmark gets its own trained forest, so "white-box detector" here means "a probe on four features", with the transfer limits Table 4 shows.

**Missing ablations.** Turbulence with a fixed layer band against a sweep of bands; turbulence on the residual stream against turbulence after removing the large constant directions that dominate cosine similarity in transformer hidden states (my concern, not tested in the paper); and the four features compared with a linear probe on the raw mid-layer state, the standard strong baseline for this kind of claim.

**What would change my mind.** If a dataset built to contain premature-convergence errors (memorised wrong facts the model states fluently) showed stubbornness lifting AUPRC by several points over turbulence plus entropy, the Dunning-Kruger framing would be earned. If instead the four-feature forest fell to the level of a plain mid-layer linear probe once class balance was reported and matched, I would read GHOST as a good engineering package for cheap monitoring, not a new account of why models hallucinate.

For neighbouring ideas on this site: [Representational Curvature Modulates Behavioral Uncertainty](/blog/paper-reading/ai-interpretability/representational-curvature-modulates-behavioral-uncertainty-in-large-language-mo) measures bending across tokens instead of across layers, [Do I Know This Entity?](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models) finds a direction for knowing versus not knowing an entity, and [Emergence of Linear Truth Encodings](/blog/paper-reading/ai-interpretability/emergence-of-linear-truth-encodings-in-language-models) explains why a single truth direction appears in the first place.

## References

- Mao, Yu, Li, Jiang, Li, Zhang, Xu, Huang and Liu. "The Digital Dunning-Kruger Effect: Decoupling Hallucinations via Geometric Hidden-state Observation for Semantic Truthfulness." ACL 2026 (Long Papers), pages 21786 to 21800. [https://aclanthology.org/2026.acl-long.993/](https://aclanthology.org/2026.acl-long.993/) (read from the ACL Anthology PDF).
- Manakul, Liusie and Gales. "SelfCheckGPT: Zero-resource black-box hallucination detection for generative large language models." EMNLP 2023.
- Chen et al. "INSIDE: LLMs' internal states retain the power of hallucination detection." ICLR 2024.
- Kruger and Dunning. "Unskilled and unaware of it." Journal of Personality and Social Psychology, 1999.
- [Representational Curvature Modulates Behavioral Uncertainty in Large Language Models](/blog/paper-reading/ai-interpretability/representational-curvature-modulates-behavioral-uncertainty-in-large-language-mo)
- [Do I Know This Entity? Knowledge Awareness and Hallucinations in Language Models](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models)
- [Emergence of Linear Truth Encodings in Language Models](/blog/paper-reading/ai-interpretability/emergence-of-linear-truth-encodings-in-language-models)
