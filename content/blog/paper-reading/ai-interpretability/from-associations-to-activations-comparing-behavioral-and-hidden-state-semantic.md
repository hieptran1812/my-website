---
title: "From Associations to Activations: How Much of an LLM's Hidden Geometry Leaks Through Its Word Choices"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Schiekiera et al. build a semantic map of eight LLMs from 17.5 million word-association trials, compare it to each model's layerwise hidden states with representational similarity analysis, and show that a forced-choice task recovers far more internal structure than free association."
tags: ["paper-reading", "ai-interpretability", "representational-similarity-analysis", "semantic-geometry", "word-association", "behavioral-interpretability", "black-box-probing", "representation-geometry", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "From Associations to Activations: Comparing Behavioral and Hidden-State Semantic Geometry in LLMs"
  authors: "Louis Schiekiera, Max Zimmer, Christophe Roux, Sebastian Pokutta, Fritz Günther"
  venue: "ICML 2026"
  url: "https://arxiv.org/abs/2602.00628"
---

> [!tldr]
> - **What it claims.** If you only see an LLM's word choices, you can still rebuild a noticeable part of how its hidden states arrange word meanings. Across eight open instruction-tuned models and a shared 5,000-noun vocabulary, a behavioral similarity map built from a **forced-choice** task correlates with hidden-state similarity at a mean Pearson r of **.43**.
> - **Why it matters.** That readout uses discrete text only: no logits, no activations, no weights. In open models we can check it against ground truth, which is what makes it a candidate auditing tool for closed ones.
> - **Most surprising result.** Task design dominates. **Free association**, the classic psycholinguistic paradigm, reaches only **r = .18**, and adds almost nothing (ΔR² = +.002) once you control for what other models already share. Forced choice adds +.022 and identifies which of the eight models produced a similarity profile with 99.96% accuracy.
> - **Where it falls short.** A cross-model consensus built from *other* models' hidden states already scores r = .74. Most of what behavior "recovers" is geometry every LLM shares, and the model-specific remainder is small.

## The measurement problem, borrowed from psychology

Cognitive scientists cannot open a person's head and read off a "meaning representation". What they can do is ask thousands of questions and watch the answers. Show someone *dog*, record that they say *cat*, *leash*, *bark*. Do that for many cue words, and cues with similar answer patterns are inferred to be close in the person's mental lexicon. The answers become an embedding.

That logic has always carried an untestable assumption: the behavioral map reflects the internal one. With humans there is no ground truth to check. With an LLM there is. The same model that answers the association question also exposes every residual-stream vector it computed along the way.

The paper, by Schiekiera, Zimmer, Roux, Pokutta and Günther, runs exactly that test. It asks three questions:

1. How well does an LLM's **behavioral** semantic geometry match its own **hidden-state** geometry, layer by layer?
2. Does behavior predict hidden similarity for **unseen words** beyond what cheaper references (FastText, BERT, other LLMs) already predict?
3. Which **task design** makes behavior a better measuring instrument?

![Figure 1 from Schiekiera et al. (2026): the conceptual overview. One shared vocabulary feeds two branches, hidden-state extraction per layer and a behavioral experiment, and RSA correlates the two resulting similarity matrices.](/imgs/blogs/from-associations-to-activations-comparing-behavioral-and-hidden-state-semantic-fig1.webp)

A note on sources: the ICML 2026 PDF sits behind OpenReview's bot check, so this analysis uses arXiv version 3 (2602.00628v3, dated 12 October 2026), which carries the ICML proceedings header (PMLR 306). Numbers I computed myself are labeled as author-computed.

## Setup in one table

| Ingredient | What the paper used |
| --- | --- |
| Vocabulary | 5,000 high-frequency English nouns (SUBTLEX-US, lemmatized, each with 50 C4 sentences) |
| Models | Falcon3-10B, gemma-2-9b, Llama-3.1-8B, Mistral-7B-v0.2, Mistral-Nemo-12B, phi-4 (14B), Qwen2.5-7B, rnj-1 (8B); all instruction-tuned |
| Behavioral trials | 12.52M forced-choice + 5.04M free-association = 17.5M+ |
| References | FastText (Common Crawl, 300d), bert-base-uncased, cross-model consensus |
| Evaluations | RSA (global), nearest-neighbor overlap (local), held-out-words ridge regression (predictive) |

## Technique 1: turning association behavior into a similarity matrix

**The problem.** A single answer ("dog → cat") says little. You need a representation per word that you can compare with every other word's representation.

**The analogy.** Think of each cue word as a customer and each answer as a product they bought. Two customers with overlapping shopping baskets have similar taste. The basket is the embedding.

**The mechanism.** The paper runs two paradigms over the same vocabulary.

- **Forced choice (FC).** The model sees a cue and 16 candidate words and must pick exactly two that are most related. For each cue, the other 4,999 words are shuffled with a cue-specific seed and split into 313 groups of at most 16. So every other word appears alongside the cue in exactly one trial. Decoding is greedy, with a repair prompt and up to five sampled retries when the output breaks format.
- **Free association (FA).** The model sees only the cue and produces five single-word associates, ordered by how quickly they come to mind. This is repeated over 126 sampled runs (temperature 0.7, top-p 0.95).

Both were designed to give roughly the same number of associations per cue: 313 × 2 = 626 for FC and 126 × 5 = 630 for FA. After dropping non-compliant output, the usable means were 610.1 (97.5%) and 622.6 (98.8%).

![Figure 2 from Schiekiera et al. (2026): forced choice (left) restricts each trial to a candidate set and records which words were picked; free association (right) lets the model produce any words. Both yield a cue-response count matrix and a cosine-similarity matrix between cues. The diagram uses 4 candidates; the experiments use 16.](/imgs/blogs/from-associations-to-activations-comparing-behavioral-and-hidden-state-semantic-fig2.webp)

**The math.** Collect counts into a cue-response matrix $B^p$ for paradigm $p \in \{\text{FC}, \text{FA}\}$, where $B^p_{ij}$ counts how often cue $w_i$ produced response $r_j$. Raw counts overweight responses that every cue produces, so the paper reweights them with positive pointwise mutual information (PPMI). With $N^p = \sum_{i,j} B^p_{ij}$ and joint probability $P^p(i,j) = B^p_{ij} / N^p$:

$$
\mathrm{PPMI}^p(i,j) = \max\!\left(0,\ \log \frac{P^p(i,j)}{P^p(i)\,P^p(j)}\right)
$$

Here $P^p(i) = \sum_j P^p(i,j)$ is how often cue $i$ shows up at all and $P^p(j) = \sum_i P^p(i,j)$ is how popular response $j$ is overall. A response that is common everywhere gets a ratio near one, a log near zero, and is effectively erased. Call the reweighted matrix $\tilde B^p$. The behavioral similarity between two cues is the cosine of their rows:

$$
S^p(i,k) = \cos\!\left(\tilde B^p_{i,:},\ \tilde B^p_{k,:}\right)
$$

**A worked micro-example.** The figure below uses three cues and eight response words, with raw 0/1 counts for clarity. *Dog* picks five words, *fox* and *rat* four each. Dog and fox share three picks (wolf, fur, tail), so their cosine is ${3}/\sqrt{5 \cdot 4} \approx 0.67$. Dog and rat share two (fur, tail), giving about 0.45. Fox and rat share two out of four each, giving 0.50. The behavioral map says dog is closer to fox than to rat, which is the kind of structure we want to compare against activations.

![A toy forced-choice matrix: three cues, eight response words, filled cells mark picks; the 3 by 3 grid on the right holds the cosine similarities between the cue rows.](/imgs/blogs/from-associations-to-activations-comparing-behavioral-and-hidden-state-semantic-1.webp)

**When it breaks.** Cosine only sees columns two rows share. If rows barely overlap, most similarities collapse toward zero and small noise in which words got sampled swings the result. That is precisely the free-association failure mode, and we will return to it in Technique 5.

## Technique 2: extracting a hidden-state geometry, and why the prompt matters

**The problem.** A word does not have one hidden state. Its residual-stream vector depends on the layer and on every token around it. To compare against behavior you must decide which context to read from.

**The analogy.** Asking "what does *bank* mean to you?" and overhearing *bank* in fifty random conversations give you different snapshots of the same concept. The first focuses attention on the word; the second blends river banks with savings banks.

**The mechanism.** Let $h_\ell(w, c)$ be the residual-stream state after transformer block $\ell$ (attention plus MLP) for word $w$ in input $c$, averaged over the subword tokens whose character span overlaps the word. The paper tries four contexts $s$:

| Strategy | Context the word appears in |
| --- | --- |
| Averaged | 50 natural C4 sentences, one forward pass each, then averaged |
| Meaning | "What is the meaning of the word {w}?" |
| Task (FC) | The forced-choice instruction prompt, minus the candidate list |
| Task (FA) | The free-association instruction prompt |

For the Averaged strategy the extracted vector is a plain mean over the 50 sentences:

$$
e^{(\text{avg})}_\ell(w) = \frac{1}{50}\sum_{i=1}^{50} h_\ell\big(w, c_i(w)\big)
$$

The other three strategies use a single prompt, $e^s_\ell(w) = h_\ell(w, c_s(w))$. Layer 0 is dropped because static token embeddings mostly encode surface identity.

**Mean-centering against anisotropy.** Contextual hidden states are known to crowd into a narrow cone, so raw cosine similarity is dominated by a shared global direction. For every model, layer and strategy the paper subtracts the vocabulary mean, $\mu^s_\ell = \frac{1}{|V|}\sum_i e^s_\ell(w_i)$, before computing the hidden similarity matrix $S^{\text{hid}}_\ell(i,j) = \cos(\tilde e^s_\ell(w_i), \tilde e^s_\ell(w_j))$.

A two-dimensional picture of why this matters: if every word vector sits near the point (10, 10) and differs only by small offsets, every pair has cosine close to 1 and the matrix is uninformative. Subtract (10, 10) and the offsets become the whole vector, so cosine now reflects how words differ from each other. The ablation in Appendix F.4 confirms this is not cosmetic: dropping centering lowers mean baseline R² from .569 to .493.

**When it breaks.** The Task prompts are the very instructions used to elicit behavior. That makes them the most natural place to look, but it also means part of the agreement could come from shared prompt context rather than shared semantics. The Meaning prompt is the cleaner control, and it lands close (FC r = .43 vs .46).

## Technique 3: representational similarity analysis

**The problem.** Behavioral rows live in a space indexed by response words, thousands of dimensions with counts in them. Hidden states live in 3,072 to 5,120 real-valued dimensions. There is no shared coordinate system and no obvious linear map between them.

**The analogy.** Two maps of the same country drawn in different projections, scales and orientations cannot be overlaid. But you can still check whether the distance from Hanoi to Hue is long on both and the distance from Hanoi to Haiphong is short on both. If all pairwise distances agree, the maps agree.

**The mechanism.** RSA ignores coordinates and compares the pattern of pairwise similarities. Take the upper triangle of both $|V| \times |V|$ similarity matrices, so each entry is one word pair, and correlate them:

$$
r_\ell = \operatorname{corr}\Big(\{S^{\text{hid}}_\ell(i,j)\}_{i \lt j},\ \{S^{\text{ref}}(i,j)\}_{i \lt j}\Big)
$$

Here $S^{\text{ref}}$ is any reference geometry: PPMI forced choice, PPMI free association, FastText, BERT, or cross-model consensus. The full upper triangle for 5,000 words has about 12.5 million pairs, so the paper samples 500,000 pairs per estimate.

![RSA in two dimensions: the same six words sit at different coordinates in the hidden-state space and the behavioral space, but the neighborhoods match; correlating the similarity of every pair across the two spaces gives the RSA score.](/imgs/blogs/from-associations-to-activations-comparing-behavioral-and-hidden-state-semantic-3.webp)

**The complementary local view.** RSA is global: it rewards getting the broad landscape right even if fine neighborhoods are scrambled. So the paper also measures nearest-neighbor overlap. With $N^S_k(i)$ the set of word $i$'s $k$ most similar words under matrix $S$:

$$
\mathrm{NN@}k^{(\ell)}(i; S^{\text{ref}}) = \frac{\big|N^{S^{\text{hid}}_\ell}_k(i) \cap N^{S^{\text{ref}}}_k(i)\big|}{k}
$$

If word $i$'s ten closest hidden-state neighbors include four of its ten closest behavioral neighbors, NN@10 is 0.4 for that word. The reported number is the mean over words, for $k \in \{5, 10, 20, 50, 100, 200\}$.

**When it breaks.** Pearson over hundreds of thousands of pairs is dominated by the bulk of unrelated pairs. Two geometries can agree that *dog* and *invoice* are far apart a million times over, and that consensus inflates r without saying anything about fine semantic distinctions. The NN@k view is the guard against that.

## Technique 4: held-out-words ridge regression

**The problem.** A correlation over the whole vocabulary does not show that behavior carries information you could not get more cheaply. FastText, BERT and other LLMs might already explain everything behavior explains.

**The mechanism.** For each model, strategy and layer, every word pair $(i,j)$ becomes one regression example. The target $y_{ij}$ is the mean-centered hidden-state cosine. The predictors $x_{ij}$ are five scalar similarities: FastText, BERT, cross-model consensus, raw-count FC, and raw-count FA. The fit is a standard ridge regression with standardized predictors:

$$
\hat\beta^{(\ell)} = \arg\min_\beta \ \big\| y^{(\ell)} - X\beta \big\|_2^2 + \alpha \|\beta\|_2^2
$$

with $\alpha$ chosen by 5-fold cross-validation over 15 log-spaced values in the range from ${10}^{-2}$ to ${10}^{6}$.

Three details show care about leakage:

- **Words, not pairs, are split.** 80% of the vocabulary is training words, 20% test words, and pairs are formed only within a split. A test pair never shares a word with a training pair. That yields 499,500 test pairs (all pairs among 1,000 words); the fit uses 100,000 sampled training pairs.
- **Centering uses training words only.** The vocabulary mean subtracted from hidden states is computed on the training split.
- **Raw counts, not PPMI, for behavioral predictors.** PPMI depends on column totals that would include test-word counts.

**The consensus baseline.** The cross-model reference for target model $m$ averages hidden-state cosine matrices over every layer of every *other* model:

$$
S^X_m(i,j) = \frac{1}{Z}\sum_{m' \neq m}\ \sum_{\ell} \cos\big(e^s_{\ell,m'}(i),\ e^s_{\ell,m'}(j)\big)
$$

where $Z$ counts the model-layer terms. It encodes the "platonic" idea that different LLMs converge on a shared geometry, an idea covered in depth in [the Platonic Representation Hypothesis post](/blog/paper-reading/ai-interpretability/position-the-platonic-representation-hypothesis). The question the regression asks is whether FC adds anything once that shared part is accounted for.

**When it breaks.** The gain is reported as ΔR² on top of a baseline that is already very strong. A small ΔR² can mean "behavior carries little model-specific information" or "the remaining variance is mostly noise no predictor could capture". The regression alone cannot tell them apart.

## Results: what behavior recovers

Averaged over all four strategies, all layers and all eight models, the mean RSA correlations are:

![Mean RSA between hidden-state similarity and each reference geometry, averaged over 8 models, 4 extraction strategies and all layers. Forced choice reaches about 58% of the cross-model consensus score using text outputs alone.](/imgs/blogs/from-associations-to-activations-comparing-behavioral-and-hidden-state-semantic-4.webp)

| Reference geometry | Mean RSA r | Access needed |
| --- | --- | --- |
| Cross-model consensus | .74 | Hidden states of 7 other models |
| Forced choice (PPMI) | .43 | Target model's text outputs |
| FastText | .20 | Static embeddings |
| Free association (PPMI) | .18 | Target model's text outputs |
| BERT | .11 | A different encoder |

FC beats FastText and BERT by roughly a factor of two to four and reaches .43 / .74 ≈ 58% of the consensus score. The paper makes this comparison itself; it is the headline claim.

![Figure 3 from Schiekiera et al. (2026): (a1) mean RSA by layer per reference, (a2) mean NN@k by neighborhood size, (b1) layerwise FC RSA by extraction strategy, (b2) the same for FA. Note the Averaged curve peaking late in b1 while the three prompt-based strategies peak early.](/imgs/blogs/from-associations-to-activations-comparing-behavioral-and-hidden-state-semantic-fig3.webp)

**Local structure tells the same story.** FC's nearest-neighbor overlap rises from .20 at $k$ = 5 to .29 at $k$ = 200. FA peaks at small neighborhoods (.18 at $k$ = 5). Cross-model consensus sits far above at .51 to .56. Neighborhoods, in other words, are shared far more between LLMs than between a model's behavior and its internals.

**The extraction strategy moves the peak.** Under Meaning, Task (FC) and Task (FA), FC alignment peaks around 30% of network depth on average. Under Averaged it peaks around 72% depth, and in early and mid layers meaning-focused alignment is about 54% higher than Averaged (r = .47 vs .31). The authors' reading: averaging over 50 natural sentences mixes senses and topics, and the model needs more layers to distill a word-level meaning out of that mixture. Layerwise trajectories under the three prompt strategies correlate at r = .85 across references, but only .37 under Averaged.

**Regression gains are real but small.**

| Measure | Value |
| --- | --- |
| Baseline mean test R² (FastText + BERT + consensus) | .569 |
| Full model mean test R² (+ FC + FA) | .587 |
| Mean ΔR² from adding FC | +.022 |
| Mean ΔR² from adding FA | +.002 |
| Largest single gain | gemma-2-9b, Averaged: +.159 |
| Best full-model R² | Llama-3.1-8B, Meaning: .844 |

Per model, the FC gain ranges from .059 (gemma-2-9b) down to .001 (phi-4). So the model-specific information that behavior adds varies more than tenfold across models.

**Where FC wins most.** Stratifying by WordNet supersense, FC beats FA in 20 of 21 categories (tied on *quantity*). The gap is largest for abstract categories (cognition +.32, attribute +.30, feeling +.29) and narrower for concrete ones (plant +.15, animal +.15, food +.10). FC alignment also climbs with word frequency, r = .37, .44 and .47 for the low, mid and high tertiles.

![Figure 10 from Schiekiera et al. (2026): stratified RSA by WordNet supersense (left, top ten categories) and by SUBTLEX frequency tertile (right, with cross-model consensus as CM).](/imgs/blogs/from-associations-to-activations-comparing-behavioral-and-hidden-state-semantic-fig4.webp)

**Fingerprinting falls out for free.** In Appendix F.5, a logistic regression predicts which of the eight models produced a cue's similarity profile. With disjoint train, test and feature words, FC profiles reach 92.1% accuracy with just 100 features and 99.96% with 1,000. FA tops out at 58.7%, against 12.5% chance. Whatever model-specific signal FC carries, it is strong enough to identify the model.

## Technique 5: why forced choice is the better instrument

**The problem.** Both paradigms collect about 620 usable associations per cue. Why does one track hidden geometry more than twice as well as the other?

**The mechanism.** The answer is matrix density. In FC, every response comes from the shared 5,000-noun vocabulary, and every cue is forced to rule on every other word exactly once. In FA, responses range over an open vocabulary and concentrate on a few strong associates.

Author-computed from the paper's appendix tables: an FC row holds about 626 picks spread over 4,999 candidate columns, roughly 12.5% nonzero. FA produced 18,621 distinct response words across all models, and on average only 21.81 distinct associates per cue (Table 5), so an FA row is roughly 0.1% nonzero. Two FC rows almost always share columns; two FA rows usually share none.

![Density side by side: a forced-choice row fills about one cell in eight, a free-association row about one in a thousand, so two FA cues rarely share any filled column and their cosine is mostly noise.](/imgs/blogs/from-associations-to-activations-comparing-behavioral-and-hidden-state-semantic-2.webp)

Cosine similarity between sparse rows is driven by tiny intersections. One extra shared associate can swing a pair from 0 to a sizable value. The paper calls this a lower signal-to-noise ratio, and Appendix F.1 supports it: FC alignment is stable whether you use raw counts or PPMI and whether or not you compress with a truncated SVD to 100, 300 or 600 dimensions, while FA improves with both PPMI and stronger SVD compression. Denoising helps the sparse matrix and does little for the dense one.

**When it breaks.** FC's density is bought with design choices. The candidate set size, the shuffling scheme and the number of picks all shape which overlaps appear, and the paper acknowledges this as a limitation. It also costs more: 313 prompts per cue per model, against 126.

## What's load-bearing and might not transfer

- **High-frequency concrete-ish nouns.** The vocabulary is the 5,000 most frequent nouns with good C4 coverage. FC alignment already drops for less frequent words (r = .37 in the low tertile), and verbs, adjectives, rare words and other languages are untested.
- **Open models of a narrow size range.** All eight models are 7B to 14B instruction-tuned decoders. The closed-model auditing pitch assumes the same relationship holds for much larger, differently trained systems. That is plausible but unverified, and it is my extrapolation that it would need re-validation at scale.
- **Compliance.** Mistral-7B-v0.2's final FC compliance was 86.8%, well below the 96.3% to 99.0% of the others, so its behavioral matrix is noticeably thinner.

## Critique

**What is strong.** The design is clean and the paper is explicit about leakage: word-level splits, training-only centering, raw-count predictors, a consensus baseline that excludes the target model. The scale (17.5M trials, public) makes the behavioral side unusually well estimated. Measuring three ways (global RSA, local NN@k, predictive ridge) and getting the same ranking each time is convincing for the FC-over-FA conclusion.

**What is weaker.**

- **The headline framing outruns the regression.** "Behavior recovers hidden geometry" is true at r = .43, but cross-model consensus gets .74, and FC's unique contribution is a mean ΔR² of .022. A fair one-line summary is that behavior mostly recovers the geometry that all LLMs share, plus a small model-specific slice. The paper does say this, but the abstract leads with recovery.
- **No uncertainty estimates.** RSA values come without confidence intervals or permutation tests. Word pairs are not independent (every word appears in thousands of pairs), so naive significance would overstate certainty anyway. Differences like .43 vs .46 across strategies are hard to judge.
- **Circularity in the Task strategies.** Extracting hidden states from the same instruction prompt used for behavior blurs "the model's semantic geometry" and "the model's state while doing this task". The Meaning results help, but a prompt unrelated to association would be a cleaner control.
- **Layer averaging across models of different depth.** One appendix sentence says Averaged FC alignment peaks "at layer 42", which only exists in gemma-2-9b (42 layers), while the nearest-neighbor analysis reports an Averaged peak near layer 22.8. Relative depth (30% vs 72%) is the more meaningful figure, and the raw-index statement looks like an aggregation artifact.
- **Small reporting slips.** Appendix F.4 points to Figure 15 for the non-centered ridge results that appear in Figure 14. Figure 2 illustrates 4 candidates where the experiments use 16, though its caption says so.
- **Correlation only.** The authors flag this themselves: no ablation or activation patching shows that the matching hidden directions actually drive the picks.

**The missing ablation** I most want: vary FC candidate set size (4, 8, 16, 32) and number of picks, and plot alignment against matrix density. If the density story is right, FA subsampled to FC-like density, or FC thinned to FA-like density, should move along one curve.

**What would change my mind.** If FC's advantage over consensus vanished for a held-out family (say, a 70B model or a non-Transformer), I would read the result as specific to similarly trained mid-size decoders rather than a general readout. Conversely, a causal test where steering a hidden-state direction predictably shifts FC picks would turn this from a correlational map into evidence that behavior genuinely reads internal geometry.

## Why this matters for interpretability

Most interpretability tools need weights. This one does not, and the fingerprinting result shows its signal is model-specific enough to matter. For auditors of closed models, the practical takeaway is narrow but useful: if you are going to probe semantics through text alone, use constrained comparative tasks, not open generation. Open generation spreads responses too thin to measure anything beyond what all models share.

It also connects to a broader thread on this site about whether different networks converge on one geometry. [Harnessing the universal geometry of embeddings](/blog/paper-reading/ai-interpretability/harnessing-the-universal-geometry-of-embeddings) translates between embedding spaces without paired data. For a different way to compare representational spaces, see [geometry-aware similarity metrics](/blog/paper-reading/ai-interpretability/geometry-aware-similarity-metrics-for-neural-representations-on-riemannian-and-s).

## References

- Schiekiera, L., Zimmer, M., Roux, C., Pokutta, S., Günther, F. *From Associations to Activations: Comparing Behavioral and Hidden-State Semantic Geometry in LLMs.* ICML 2026 (PMLR 306). arXiv: [https://arxiv.org/abs/2602.00628](https://arxiv.org/abs/2602.00628) (v3 used here). Venue page: [https://icml.cc/virtual/2026/poster/63672](https://icml.cc/virtual/2026/poster/63672).
- Code: [https://github.com/schiekiera/llm-association-geometry](https://github.com/schiekiera/llm-association-geometry). Dataset: [https://huggingface.co/datasets/schiekiera/llm-association-geometry](https://huggingface.co/datasets/schiekiera/llm-association-geometry).
- Kriegeskorte, N., Mur, M., Bandettini, P. A. *Representational similarity analysis: connecting the branches of systems neuroscience.* Frontiers in Systems Neuroscience, 2008.
- Related posts: [Position: The Platonic Representation Hypothesis](/blog/paper-reading/ai-interpretability/position-the-platonic-representation-hypothesis), [Harnessing the Universal Geometry of Embeddings](/blog/paper-reading/ai-interpretability/harnessing-the-universal-geometry-of-embeddings), [Geometry-aware similarity metrics for neural representations](/blog/paper-reading/ai-interpretability/geometry-aware-similarity-metrics-for-neural-representations-on-riemannian-and-s).
