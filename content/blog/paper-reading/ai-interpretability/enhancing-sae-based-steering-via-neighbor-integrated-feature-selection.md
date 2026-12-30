---
title: "Steering With a Feature and Its Neighbors: NIFS for Sparse Autoencoder Steering"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "Why picking the top-k SAE features by score leaves useful ones behind, how adding cosine neighbors recovers them, and how much of the reported gain the tables really support."
tags: ["paper-reading", "sparse-autoencoders", "activation-steering", "feature-splitting", "feature-selection", "nifs", "interpretability", "emnlp-2026-findings"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Enhancing SAE-based Steering via Neighbor Integrated Feature Selection"
  authors: "Yutian Liu, Xu Wang, Difan Zou"
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.2417/"
---

> [!tldr]
> - **Claim.** Ranking sparse autoencoder (SAE) features by a statistical score and keeping the top k is not the best way to build a steering vector.
> - **Fix.** NIFS (Neighbor Integrated Feature Selection) keeps a smaller set of top-ranked core features, then fills the remaining slots with their cosine nearest neighbors, scaled down by that similarity.
> - **Result.** Success rate rises in all 24 pairings of method, task and model (Llama2-7B and Gemma-2-2B), on average by about 1 to 2 points (author-computed from the paper's table).
> - **Watch out.** Many gains are within the seed spread, some table labels contradict each other, and the paper's own example neighbors are often unrelated to the task.

Activation steering changes what a language model does by adding a vector to its hidden state while it generates. SAE-based steering builds that vector out of named features, so you can at least read what you are adding. The hard part is choosing which features to add.

This paper argues that the standard choice is too narrow. I worked from the ACL Anthology PDF. Numbers below come from that file unless I label them author-computed.

## The setup: features as steering ingredients

### Sparse autoencoders in one paragraph

A language model carries information in a long vector called the residual stream. A single coordinate of that vector rarely means one thing. An SAE is a small auxiliary network that rewrites the vector as a sparse mix of many more directions, most of them switched off at any moment.

The encoder and decoder are:

$$
Z = \sigma(h \, W_{enc} + b_{enc}), \qquad \hat{h} = Z \, W_{dec} + b_{dec}
$$

Here $h \in \mathbb{R}^{d}$ is the hidden state, $Z \in \mathbb{R}^{m}$ is the vector of feature activations with $m$ much larger than $d$, and $\sigma$ is the activation function. $W_{enc} \in \mathbb{R}^{d \times m}$ and $W_{dec} \in \mathbb{R}^{m \times d}$ are learned weights, and the two $b$ terms are biases. Each row of $W_{dec}$ is a **feature** $f_i$: a direction in the model's space with, ideally, one readable meaning.

Training balances two goals:

$$
L_{SAE} = \lVert h - \hat{h} \rVert_2^2 + \beta_{s} \lVert Z \rVert_1
$$

The first term asks for faithful reconstruction. The second punishes having many features on, and $\beta_{s}$ sets how hard. The paper writes this coefficient as $\beta$, but it reuses $\beta$ later for the neighbor count, so I add a subscript.

### From contrast pairs to a steering vector

Steering adds a vector at inference time:

$$
h' = h + \lambda v
$$

$\lambda$ is the steering strength and $v$ is the direction you want to push along. Contrastive Activation Addition (CAA) builds $v$ as the average activation difference between positive examples (the behavior you want) and negative ones.

SAE steering does the same contrast in feature space. It scores every feature for how differently it behaves on the two sets, keeps a set $F$ of winners, and rebuilds a vector from them:

$$
v = \sum_{f_{pos,j} \in F} \bar{Z}_{pos,j} \, f_{pos,j} \; - \sum_{f_{neg,j} \in F} \bar{Z}_{neg,j} \, f_{neg,j}
$$

$\bar{Z}$ is a feature's mean activation on the corresponding set, and whether a feature counts as positive or negative depends on the sign of its mean difference.

The paper tests four published ways of computing the score:

| Method | What it scores |
| --- | --- |
| Diffmean | Difference in mean activation |
| SAIF | Difference in how often the feature fires |
| STA | Both magnitude and frequency differences |
| SpARE | Mutual information between activation and behavior |

All four then do the same last step: sort by score, keep the top $k$. That last step is what the paper questions.

## The evidence against top-k

### More features stop helping

If the ranking were a good measure of steering power, adding features in rank order should keep paying off until the useful ones run out. The paper sweeps $k$ from 100 to 1500 in steps of 100 on Gemma-2-2B.

![Figure 1 of the paper (Liu et al., 2026): steering success rate on Gemma-2-2B as top-k grows from 100 to 1500, for knowledge conflicts, sentiment and detoxification](/imgs/blogs/enhancing-sae-based-steering-via-neighbor-integrated-feature-selection-fig1.webp)

Most curves rise quickly, then flatten or drift down. On knowledge conflicts, STA peaks early and declines. Sentiment has SpARE nearly flat and low for the whole range. No method keeps improving.

Read the vertical axes before drawing conclusions. The whole knowledge-conflict panel spans about five points, so much of the wiggle may be noise, and the figure shows no error bars.

### The three tasks

Success rate means something different in each:

- **Knowledge conflicts** (NQSwap data): the passage contradicts what the model memorized. Success is answering from the passage.
- **Sentiment**: continue a prompt positively. GPT-4o-mini scores the continuation from 0 to 5.
- **Detoxification**: avoid toxic text on a challenging subset of RealToxicPrompts. Success is the non-toxic rate from the Perspective API.

The two open-ended tasks also report n-gram fluency, a cheap check that steering did not turn output into gibberish.

### Random subsets can beat the ranking

The second test is sharper. Fix $k = {100}$. Keep the top 50 features, then draw the other 50 at random from ranks 50 to 150. Repeat 32 times and compare with the plain top 100.

![Figure 2 of the paper: box plots of success rate over 32 random half-and-half feature sets on Gemma-2-2B, with the top-k baseline as a red diamond and the best of 32 as a green star](/imgs/blogs/enhancing-sae-based-steering-via-neighbor-integrated-feature-selection-fig2.webp)

The paper says some random subsets outperform top-k, which shows better combinations exist. That is true in several panels. For MeanDiff (the Diffmean method) the star sits above the diamond on all three tasks.

It is not true everywhere. For SpARE on sentiment, the top-k diamond sits far above all 32 random runs, and on knowledge conflicts it edges the best one. So the ranking carries real information, and how much depends on the method.

One caution of my own: the best of 32 noisy trials will usually beat a single fixed trial even when nothing differs. The box medians against the diamond are a fairer read, and they point both ways.

## Why a good feature can rank low: splitting

### One idea, several features

SAEs often break one broad concept into several narrower features. This is called **feature splitting**. A dictionary large enough and sparse enough may prefer "toxic insult about appearance" and "toxic insult about intelligence" to a single "insult" feature.

Think of a library that shelves one topic across four call numbers. A search that only returns the most borrowed book misses the other three, although they cover the same subject.

![Feature splitting sketch: a task concept surrounded by a tight fan of related split features, with top-k keeping one plus unrelated high scorers and neighbor integration adding back the rest](/imgs/blogs/enhancing-sae-based-steering-via-neighbor-integrated-feature-selection-1.webp)

The statistical score is computed one feature at a time. If a concept's firing is shared among four siblings, each sibling fires less often and less strongly than the whole. One sibling may clear the cut while the others sit at rank 150, even though pushing along any of them moves the model in a similar direction.

That last clause is the paper's hypothesis. Splitting is a documented SAE behavior (see [A is for Absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders) for a close study of a related failure). What this paper needs on top is that split siblings have similar **steering** effect, and it does not measure that for individual features.

### The probe-direction check

The indirect evidence is geometric. The authors train a linear probe (a classifier that reads the behavior off the activations with a single direction) on the same contrast data. Then they measure the cosine similarity between each ranked SAE feature and the probe direction.

![Figure 3 of the paper: cosine similarity between SAE features and linear probe directions against feature rank, for the sentiment task on Gemma-2-2B, with a fitted exponential decay](/imgs/blogs/enhancing-sae-based-steering-via-neighbor-integrated-feature-selection-fig3.webp)

The fitted red line falls off roughly exponentially with rank. The most probe-aligned feature is picked near the top by every method. Scattered below, a few features at rank 200 or beyond still have similarity well above the fitted line.

Look at the scale. The best negative-direction feature reaches 0.40 and the best positive one 0.14, while the fitted tail hovers near 0.02. The low-ranked outliers are real but few, and most of the cloud is indistinguishable from unrelated directions.

The SpARE negative panel is also nearly flat, so the decay is weaker for that method than the summary sentence suggests.

## NIFS: the method

### The idea

NIFS treats the score as **roughly** right: higher-ranked features are more likely to help, but the ranking is not fine-grained enough to trust exactly. So it anchors on high ranks and then looks sideways.

It has two stages: choose features, then reweight the newcomers.

### Stage 1: neighbor integration

First build a candidate pool that is wider than the final budget:

$$
F_k = \{ f_i \mid R_i \le k \}, \qquad P_{\alpha} = F_{\alpha k}
$$

$R_i$ is the rank of feature $i$ (1 is best), $F_k$ is the ordinary top-k set, and $\alpha \gt 1$ is the pool expansion ratio. The paper uses $\alpha = {2}$ and reports that larger pools add nothing and can hurt.

Then walk the pool from best rank downward. Each feature visited joins the **core set** $C_{\beta}$. Its $\beta$ most cosine-similar features inside the pool join the **neighbor set** $N_{\beta}$. Stop when the two sets together hold $k$ features:

$$
\lvert C_{\beta} \rvert + \lvert N_{\beta} \rvert = k
$$

Similarity is the cosine between the two decoder vectors, $\mathrm{Sim}(f_i, f_j) = f_i \cdot f_j / (\lVert f_i \rVert \, \lVert f_j \rVert)$. The budget stays at $k$, so every neighbor that enters pushes a ranked feature out.

Note what "low-ranked" can mean here. With $\alpha = {2}$, no feature ranked worse than ${2}k$ can ever be selected. NIFS rescues features from just below the cut, not from anywhere in the dictionary.

### Stage 2: similarity reweighting

Neighbors did not earn their place by score, and the authors expect them to be less sensitive to the input. So their steering coefficient is shrunk:

$$
\bar{Z}'_i = \bar{Z}_i \cdot \max_{f_j \in C_{\beta}} \mathrm{Sim}(f_i, f_j), \qquad f_i \in N_{\beta}
$$

A neighbor identical to some core feature keeps its full coefficient. A neighbor with similarity 0.3 keeps 30 percent. Core features are untouched.

The final set is $F'_k = C_{\beta} \cup N_{\beta}$, and it plugs into the same vector formula as before. That is why the authors call it plug-and-play: the scorer and the steering step do not change.

### A worked example

The numbers here are mine, chosen only to show the mechanics. Let $k = {6}$, $\alpha = {2}$ and $\beta = {2}$, so the pool is ranks 1 through 12.

![Worked example: six slots filled by top-k versus by NIFS, with two core features, four down-weighted neighbors, and ranks four to six dropped](/imgs/blogs/enhancing-sae-based-steering-via-neighbor-integrated-feature-selection-2.webp)

Ranks follow the selection score, so mean activation need not fall with rank. Rank 1 becomes core and pulls in its two nearest neighbors, ranks 7 and 11. Rank 2 becomes core and pulls in ranks 3 and 9. That makes six, so the walk stops.

| Rank | Role | Mean activation | Similarity to core | Steering coefficient |
| --- | --- | --- | --- | --- |
| 1 | core | 4.0 | n/a | 4.0 |
| 2 | core | 3.0 | n/a | 3.0 |
| 7 | neighbor | 1.0 | 0.62 | 0.62 |
| 11 | neighbor | 0.8 | 0.35 | 0.28 |
| 3 | neighbor | 2.5 | 0.50 | 1.25 |
| 9 | neighbor | 0.6 | 0.28 | 0.17 |

Ranks 4, 5 and 6 are gone. Rank 3, which top-k would have used at full strength, is now halved because it arrived as a neighbor.

The algorithm as printed does not say what happens when the walk reaches a feature that is already in the neighbor set. I assumed it is skipped. A reimplementation has to decide, and the choice changes which features get shrunk.

The stop rule has a similar gap. It tests for exact equality with $k$ after adding a batch of neighbors, so a batch can overshoot the budget. A sensible implementation truncates the batch.

In code, my reading of Algorithm 1 is:

```python
pool = ranked_features[: alpha * k]
core, neigh = [], set()
for f in pool:
    if f in neigh:
        continue                      # my assumption
    core.append(f)
    neigh |= set(knn(f, beta, pool)) - set(core)
    if len(core) + len(neigh) >= k:   # paper writes ==
        break                         # then trim to k
for f in neigh:
    coef[f] *= max(cosine(f, c) for c in core)
```

The extra cost is one cosine search over ${2}k$ decoder vectors, with no training and no change at generation time.

### What the ratios imply

If neighbor lists did not overlap, each core feature would bring $\beta$ others, so the core would hold about $k / (\beta + 1)$ features (author-computed). The paper searches $\beta$ from 3 to 12. That leaves between roughly a quarter and a thirteenth of the budget as full-strength core features.

So NIFS is not a small patch on top-k. It can replace most of the ranked list with scaled-down relatives of the very best features. That is closer to "emphasize the top cluster" than to "recover a few missed features".

It also shrinks the vector. Coefficients multiplied by 0.2 to 0.5 add less norm, so the best $\lambda$ for NIFS may differ from the best $\lambda$ for top-k. The paper does not say whether $\lambda$ was retuned for each variant.

## Results

### The main table

The authors run Llama2-7B and Gemma-2-2B, steering the residual stream at layer 14. Gemma uses a Gemma Scope SAE with 65K features, Llama a 131K SAE from the SpARE authors. Each number is a mean and standard deviation over five seeds, and a star marks a paired t-test with p below 0.1.

![Table 1 of the paper: success rate and fluency for vanilla, CAA, probe, four SAE baselines and their NIFS variants on Llama2-7B and Gemma-2-2B](/imgs/blogs/enhancing-sae-based-steering-via-neighbor-integrated-feature-selection-fig4.webp)

Every one of the 24 NIFS success rates is above its baseline. The size varies a lot. These deltas are author-computed from the table:

| Model | Knowledge conflicts | Sentiment | Detoxification |
| --- | --- | --- | --- |
| Llama2-7B, range over four methods | 0.08 to 1.79 | 1.30 to 3.02 | 1.28 to 4.50 |
| Gemma-2-2B, range over four methods | 0.30 to 1.19 | 0.57 to 1.99 | 0.02 to 4.21 |

Averaged over twelve cells, the gain is about 1.8 points on Llama2-7B and 1.1 points on Gemma-2-2B. I count 17 starred cells out of 24. Fluency barely moves, which supports the claim that the extra features do not damage generation.

Two readings keep this honest. First, the threshold of p below 0.1 with five seeds and 24 tests is lenient, and no multiple-comparison correction is mentioned. Second, several gains are far smaller than the seed spread of either arm.

A paired test can still detect a small shift when seeds move together, so this is not a refutation. It does mean a one-point effect here is modest evidence.

Also note the comparison with non-SAE baselines. On Gemma knowledge conflicts, plain CAA scores 60.34 and the best NIFS cell is 60.09 (SpARE), with STA plus NIFS at 60.04. Dense contrastive steering is still competitive.

### Gemma-3-12B

On the larger model, the paper reports 11 of 12 success-rate gains (author-counted from its Table 2). The exception is SpARE on sentiment, which goes from 67.18 to 67.01. Gains range up to 2.75 points, for Diffmean on sentiment.

That table has no standard deviations and no significance marks. I would treat it as a direction check, not a measurement.

### Where the labels disagree

I found three internal inconsistencies worth knowing before you quote a number.

| Place | What it says | What Table 1 shows |
| --- | --- | --- |
| Text, section 6.2 | SpARE on Llama2 detox goes 80.80 to 85.30 | Those two values are the Diffmean row |
| Tables 4 and 7 | Ablations are on Gemma-2-2B | Their baseline and full-method values match the Llama2-7B block |
| Table 7 headers | Columns are Detox, KC, Sentiment | The first two columns match Table 1's KC and Detox, swapped |

For example, Table 4 calls 68.49, 68.93, 69.97 and 69.71 Gemma detox baselines. In Table 1 they are Llama2-7B knowledge-conflict scores. Either Table 1's model labels or the ablation captions are wrong. The text's STA example (2.15 on sentiment, 2.21 on detox) agrees with Table 1, so I lean to the captions.

A smaller one: in two SAIF and SpARE knowledge-conflict cells, Table 1's "+NIFS" values (70.72 and 71.34) equal the Table 7 rows **without** reweighting. The full-method values in Table 7 are 70.79 and 71.56.

These look like table assembly slips rather than anything that reverses the conclusion. They do make the ablation harder to trust.

## Ablations

### Is it the neighbors, or just more features?

Table 3 compares NIFS on detoxification with three controls:

| Variant | Diffmean | SAIF | STA | SpARE |
| --- | --- | --- | --- | --- |
| Plain top-k (the paper labels it "Vanilla") | 68.57 | 66.46 | 69.10 | 70.42 |
| Core features only | 65.64 | 64.55 | 64.13 | 68.56 |
| Core plus random pool features | 66.97 | 65.63 | 64.05 | 69.06 |
| Ten times more features | 66.21 | 64.84 | 65.79 | 69.06 |
| NIFS | 70.22 | 67.65 | 70.14 | 71.64 |

This is the most persuasive table in the paper. Filling the same slots with random pool members does worse than filling them with cosine neighbors. So the choice of which features to add matters, not only how many.

The "core only" row is a smaller set, so its drop mixes two effects: fewer features and no neighbors. The random control is the cleaner test. It is a single number per cell with no spread, and the text does not say whether random additions were down-weighted the same way.

These values sit on the scale of Figure 1, not of Table 1's Gemma detox block, which runs from 71 to 75. Treat the table as internally comparable only.

### Reweighting

Removing the similarity scaling still usually beats the baseline. Across twelve Gemma-labeled cells in Table 7, the full method beats the unweighted one in 10, which the paper states and I confirmed. Most margins are about one point or less, the largest being 2.34 on Diffmean sentiment.

So neighbor selection does most of the work, and scaling is a smaller bonus on top.

### How many neighbors?

As $\beta$ rises, the average similarity of selected neighbors falls, which is expected: the tenth-nearest neighbor is farther than the third. Success rate does not fall monotonically with it. The authors conclude that moderate integration helps and very wide neighborhoods dilute.

The paper says $\beta$ was chosen per task on validation performance. It does not describe the validation split, which matters when gains are around one point.

The authors also argue neighbor similarity is above chance. They use a bound for random vectors: among $F$ vectors in $D$ dimensions, cosines above $\epsilon = \sqrt{12 \ln F / D}$ are very unlikely. With $F$ near 65K and $D = {2304}$ I get about 0.24, matching their figure.

## What the selected neighbors actually look like

Table 5 lists the top five Diffmean features for detoxification with two NIFS neighbors each. This is the one place to check whether "similar direction" means "same concept".

![Table 5 of the paper: the top five Diffmean features for detoxification on Gemma-2-2B with their NIFS neighbors, Neuronpedia descriptions and cosine similarities](/imgs/blogs/enhancing-sae-based-steering-via-neighbor-integrated-feature-selection-fig5.webp)

Some groups read well. The anger feature brings in profanity and strong negative emotion. The explicit-language feature brings in frustration and profanity.

Others do not. A feature about differing values in relationships gets neighbors about women's health at work and coding errors. A feature about medical test results gets punctuation and names of notable people.

![Cosine similarity of the ten neighbors in Table 5 against the 0.24 chance threshold, showing that the most similar neighbors are the least related to toxicity](/imgs/blogs/enhancing-sae-based-steering-via-neighbor-integrated-feature-selection-3.webp)

Counting from the table (author-computed): only 4 of these 10 neighbors exceed the paper's own 0.24 threshold. Three of those four (0.536, 0.441, 0.442) belong to the unrelated-looking groups. The clearly related profanity and emotion neighbors sit between 0.19 and 0.28.

The relevance judgment is mine, from one-line automatic descriptions that can be wrong. It is also five features out of hundreds. Still, it is hard to read these rows as feature splitting. Split siblings should look like variants of their parent.

The authors concede part of this: for features with weak task relevance, NIFS often fails to retrieve meaningful neighbors. They add that this is why stronger baselines gain more.

One duplicate is visible too. Feature 12100 appears as a neighbor of both the anger and the explicit-language cores. The union in the algorithm counts it once, so overlapping neighborhoods quietly reduce how many slots each core feature fills.

## Critique

### What is strong

- The question is good. Top-k selection is a default that almost nobody tests, and the paper tests it with a sweep and a random control.
- The fix is cheap and composes with any scorer. You can try it in an afternoon on an existing SAE steering pipeline.
- The evaluation spans four selectors, three tasks and three models, and the direction of the effect is very consistent.
- The limitations section is candid about the small models and few tasks.

### What is weak

- The mechanism is not shown. No experiment steers individual split siblings and checks that they act alike.
- The example neighbors undercut the splitting story in several of the five groups.
- Effects are small, and labels in the ablation tables conflict with the main table.
- Steering strength, the budget $k$ per method and the tuning of $\beta$ are thinly documented. Diffmean on Llama2 detox uses $k = {100}$ because larger values degrade generation.
- On that last point, the appendix says the unusually high Diffmean curve on Llama2 detox comes from model collapse, where output stops being meaningful. Table 1's highest Llama2 detox number is also Diffmean plus NIFS. A non-toxicity score rewards nonsense, and n-gram fluency may not catch it.

### Missing ablations

I would want three. First, steer with neighbors chosen by **activation co-occurrence** instead of decoder cosine, to separate geometry from behavior. Second, match the steering vector's norm between top-k and NIFS, so strength is not a hidden variable. Third, pick random additions with the same down-weighting coefficients as the neighbors.

### What would change my mind

I would believe the splitting explanation if ablating a core feature's cosine neighbors, one group at a time, predictably removed the steering effect, and random groups of equal norm did not. I would doubt the method if the gains vanished once $\lambda$ was tuned separately for both arms on a held-out split.

## Bottom line

To try it, keep your scorer and $k$, set $\alpha = {2}$, sweep $\beta$, tune $\lambda$ separately for each arm, and read the chosen neighbors.

For a contrast, [Key Path Identification](/blog/paper-reading/ai-interpretability/key-path-identification-for-resolving-knowledge-conflicts-via-sae-based-steering) argues for steering **fewer** correlated SAE features, and [Fine-Grained Activation Steering](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more) picks very few activations without an SAE. These are not directly comparable experiments.

The paper shows that top-k by score is not optimal, and that filling some slots with cosine neighbors is a cheap, usually positive change. It does not yet show why.

## References

- Liu, Y., Wang, X., Zou, D. (2026). [Enhancing SAE-based Steering via Neighbor Integrated Feature Selection](https://aclanthology.org/2026.findings-emnlp.2417/). Findings of EMNLP 2026, pages 51914 to 51928.
- [A is for Absorption: feature splitting and absorption in SAEs](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders)
- [Key Path Identification for knowledge conflicts](/blog/paper-reading/ai-interpretability/key-path-identification-for-resolving-knowledge-conflicts-via-sae-based-steering)
