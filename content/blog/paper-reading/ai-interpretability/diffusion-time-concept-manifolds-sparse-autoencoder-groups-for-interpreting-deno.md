---
title: "Diffusion-Time Concept Manifolds: Reading Sentiment from Groups of SAE Features in Masked Language Models"
date: "2026-12-25"
publishDate: "2026-12-25"
description: "How DynaManifold-SAE turns a handful of sparse autoencoder features into a sentiment coordinate that survives heavy masking in BERT and LLaDA, what its four tests actually show, and where the headline claims outrun the evidence."
tags: ["paper-reading", "interpretability", "sparse-autoencoders", "feature-groups", "concept-manifolds", "diffusion-language-models", "llada", "steering", "representation-geometry", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Diffusion-Time Concept Manifolds: Sparse Autoencoder Groups for Interpreting Denoising Language Models"
  authors: "Pawan Kumar (IIIT Hyderabad)"
  venue: "NeurIPS 2026 (Main Track, poster)"
  url: "https://openreview.net/forum?id=FrP1gSPL04"
---

> [!tldr]
> - **Claim.** A diffusion language model's idea of sentiment is not stored in one sparse autoencoder (SAE) feature. It is spread over a small *group* of features, and the group's activations trace a continuous negative-to-positive curve. The method that finds these groups is called DynaManifold-SAE.
> - **Mechanism.** Train an SAE on hidden states without labels, rank its features by correlation with a sentiment score, keep the top 8, 16, 32 or 64, then test the group four ways: prediction on a held-out sentence template, geometry, stability across mask ratios, and causal editing.
> - **Most surprising result.** On LLaDA layer 8 at 15% masking, 32 SAE activations explain 63.1% of sentiment variance on held-out templates, more than a regressor on all 4,096 raw dimensions (58.3%) and almost four times a single feature (16.7%).
> - **Where it fails.** That number is the best cell; the full grid averages $R^2 = 0.212$. On real SST-2 reviews raw activations win (AUC 0.698 vs 0.598). Editing the group moves the model, but less than a PCA or concept-vector edit at the same nominal dose. The abstract's denoising-dynamics claims (reveal order, confidence growth) are not shown in the material I could read.
>
> **Source note.** OpenReview's PDF sits behind a bot challenge and there is no arXiv version, so this analysis is built from the official NeurIPS 2026 abstract and the author's NeurIPS slide deck. Every figure cut out below comes from that deck. Where I reconstruct a formula the slides only describe in words, I say so.

## The problem: interpretability tools freeze a process that moves

A standard autoregressive model writes left to right, and each hidden state belongs to one position at one moment. A masked diffusion language model works differently. It starts from a sequence that is mostly `[MASK]` tokens and fills them in over many steps, each step conditioning on whatever has been revealed so far. LLaDA (Nie et al., 2025) is the best-known large model of this kind, and BERT is its single-step ancestor: one pass at a fixed masking rate.

That difference matters for interpretability. Most tools we have, from linear probes to sparse autoencoders, analyse a static hidden state. In a diffusion model the "same" token position is seen at 85% masking, then 60%, then 35%, then 15%, and the information available to the model changes each time. If a concept like sentiment is encoded at all, we want to know whether its encoding is stable across that trajectory or reorganises as context arrives.

![Figure from Kumar (NeurIPS 2026 slides, p. 2): masked language diffusion recovers hidden words from context, shown as Masked, Partial and Complete rows](/imgs/blogs/diffusion-time-concept-manifolds-sparse-autoencoder-groups-for-interpreting-deno-fig1.webp)

The slide above is the setting in one picture. Read the small print under it, because it matters later: *the static tests use independently masked inputs*. The paper does not follow one sentence through a real denoising trajectory for most of its experiments. It builds four separate datasets at mask ratios 15, 35, 60 and 85 percent and treats the mask ratio as a proxy for diffusion time.

The second half of the problem is about what an SAE feature can represent. An SAE learns a dictionary of directions so that each hidden state is a sparse sum of a few of them. That works well for on/off concepts ("is this token French?") and less well for continuous ones. Sentiment is a scale, from "terrible" through "fine" to "wonderful". Earlier work on this blog already showed that some features are inherently multi-dimensional, for example days of the week arranged on a circle ([Not All Language Model Features Are One-Dimensionally Linear](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear)). The paper's bet is that sentiment in a diffusion model is similar: a curve, covered piece by piece by several SAE features, none of which covers the whole range alone.

## Contributions

In my words, the paper claims five things:

1. **A group-level unit of analysis.** Instead of reading SAE features one at a time, select a small group (8 to 64 features) and treat its joint activation as a coordinate system for a concept.
2. **A four-part test battery.** Held-out coordinate prediction, geodesic (geometric) consistency, persistence across mask ratios, and causal intervention. The slides stress that these answer different questions and that good prediction alone does not prove the model uses those features.
3. **Results on two model families.** BERT (single-step masked LM) and LLaDA (masked diffusion LM), with sentiment as the main concept and "number" as a contrast concept.
4. **Transfer to natural text.** Groups found on controlled templates are evaluated on paraphrases and on SST-2 movie reviews.
5. **A denoising-specific mechanism.** Per the abstract, the groups predict which tokens LLaDA reveals first and how its confidence grows during unmasking. The slides do not present this experiment; I flag it again in the critique.

## Method

The pipeline has four stages, and the slides are clear that the SAE itself never sees a sentiment label. Supervision enters only when features are ranked.

![The DynaManifold-SAE pipeline: learn an SAE without labels, rank features against sentiment, keep the top k, then run four tests](/imgs/blogs/diffusion-time-concept-manifolds-sparse-autoencoder-groups-for-interpreting-deno-4.webp)

### Technique 1: the sparse code, trained without labels

**Problem.** A hidden state $h \in \mathbb{R}^{d}$ (with $d = 4096$ for LLaDA) mixes hundreds of concepts in superposition. We want a basis where each coordinate means one thing.

**Analogy.** An SAE is a recipe book with thousands of recipes, where any given dish uses only a few. The hidden state is the dish; the sparse code says which recipes went in and how much of each.

**Mechanism.** The encoder maps $h$ to a wide code $z$, keeps only the largest $k$ entries, and the decoder rebuilds $h$ from them. The slides label the x-axis of one plot "SAE activation budget $k$" with values 16, 32 and 64, which is the signature of a TopK SAE (Gao et al., 2024, also cited on the slides). Written out, in my reconstruction:

$$
z = \operatorname{TopK}_k\!\left(W_{\text{enc}}(h - b_{\text{dec}}) + b_{\text{enc}}\right), \qquad \hat{h} = W_{\text{dec}}\, z + b_{\text{dec}}, \qquad \mathcal{L} = \lVert h - \hat{h} \rVert_2^2 .
$$

Here $W_{\text{enc}} \in \mathbb{R}^{m \times d}$ and $W_{\text{dec}} \in \mathbb{R}^{d \times m}$ with dictionary size $m \gg d$, $b$ terms are biases, and $\operatorname{TopK}_k$ zeroes every entry except the $k$ largest. The dictionary size $m$ is not stated on the slides.

**Worked micro-example.** With $k = 3$ and a pre-activation vector $(0.1, 2.0, 0.4, 1.5, 0.9)$, TopK keeps $(0, 2.0, 0, 1.5, 0.9)$. Only features 2, 4 and 5 fire for this token. A different token fires a different trio.

**Where it breaks.** Do not confuse the activation budget $k$ with the group size. The budget says how many features fire per token; the group size (8 to 64, written $K$ below, though the pipeline figure calls it k) says how many feature IDs we pick. A group member may be silent on a given token, and the slides say explicitly that group members need not all activate together.

### Technique 2: from many features to one group

**Problem.** Among thousands of features, which ones carry sentiment?

**Analogy.** Picture a choir where no single singer covers the full vocal range. To hear the whole melody you pick the singers whose voices track it, then listen to them together.

**Mechanism.** Each training sentence comes with a sentiment score $y$. For every feature $j$, compute how strongly its activation tracks that score across training examples, keep the sign (positive or negative correlation both count), and select the top-ranked IDs. In symbols:

$$
\rho_j = \operatorname{corr}\big(z_j(x),\, y(x)\big)_{x \in \mathcal{D}_{\text{train}}}, \qquad G_K = \operatorname{arg\,top}_K\, |\rho_j| .
$$

Here $z_j(x)$ is feature $j$'s activation on example $x$, $\mathcal{D}_{\text{train}}$ is the set of training templates, and $G_K$ is the set of $K \in \{8, 16, 32, 64\}$ feature IDs with the largest absolute correlation. The slides describe this ranking in words ("how strongly they track training sentiment scores, positive or negative correlation"); the absolute-Pearson form is my reading of that sentence.

The paper also tries structure-aware alternatives: groups of features that co-activate, groups from a graphical lasso (a sparse inverse-covariance estimate that links statistically dependent features), and Ising-style groups. These are the "graph-structured baselines" the abstract says the correlation groups beat.

**Why a group should beat one feature.** The geometric picture below is the paper's core intuition, redrawn. A single direction (the dashed line) is a straight ruler laid across a bent curve: it reads the middle of the scale correctly and gets the ends wrong. Several local features, each responsive along one stretch of the arc, can jointly cover the whole range.

![A feature group traces a sentiment curve: local features cover stretches of the arc, while a single concept-vector direction cuts across it](/imgs/blogs/diffusion-time-concept-manifolds-sparse-autoencoder-groups-for-interpreting-deno-1.webp)

**Where it breaks.** Ranking by correlation with the label is supervised selection. With thousands of candidates and a small set of templates, some features will correlate by chance. The held-out template is what guards against that, which is why the next technique is the most important part of the design.

### Technique 3: held-out coordinate prediction

**Problem.** A group that fits its own training templates proves nothing. We need to know whether it reads sentiment on sentence patterns it has never seen.

**Mechanism.** Fit a predictor $f$ from the group's activations $z_{G}(x) \in \mathbb{R}^{K}$ to the sentiment coordinate on training templates, then score it on a reserved template:

$$
R^2 = 1 - \frac{\sum_{x \in \mathcal{D}_{\text{test}}} \big(y(x) - f(z_G(x))\big)^2}{\sum_{x \in \mathcal{D}_{\text{test}}} \big(y(x) - \bar{y}\big)^2} .
$$

$R^2$ is the share of variance in $y$ that the predictor explains; $\bar{y}$ is the test-set mean. $R^2 = 0$ means no better than always guessing the mean, and it can go negative. The slides call this "mean coordinate $R^2$", averaged over 3 seeds times 5 reserved sentence patterns, so 15 evaluations per cell. The predictor's form (ridge, linear, small MLP) is not given on the slides.

**Worked micro-example.** If three test sentences have scores $(-1, 0, 1)$ and the predictor outputs $(-0.6, 0.1, 0.7)$, residuals are $(-0.4, -0.1, 0.3)$ with squared sum 0.26, while the total variance sum is 2. So $R^2 = 1 - 0.26/2 = 0.87$.

**Where it breaks.** The slides carry an honest caveat here: group selection and the predictor use only training patterns, but the SAE and input scaling were trained earlier and *may have seen the reserved pattern*. So the held-out test is held out from the probe, not from the dictionary.

### Technique 4: stability across mask ratios

**Problem.** If the diffusion model reorganises sentiment as context arrives, the group chosen at 15% masking should differ from the group chosen at 85%. If the encoding is stable, the groups should overlap.

**Mechanism.** Select a group independently at each mask level, then compare the sets of feature IDs with the Jaccard index:

$$
J(A, B) = \frac{|A \cap B|}{|A \cup B|} .
$$

$A$ and $B$ are the selected feature-ID sets at two mask levels; $J = 1$ means identical groups and $J = 0$ means disjoint. With four mask levels there are six pairs, and the paper reports the mean over those six pairs.

![Which feature IDs stay in the group as masking changes: a feature-by-mask-level grid with a worked Jaccard example](/imgs/blogs/diffusion-time-concept-manifolds-sparse-autoencoder-groups-for-interpreting-deno-2.webp)

The grid above is an illustrative version: rows are feature IDs, columns are mask levels, filled cells mark group membership. A stable core of rows filled across every column is what a high Jaccard looks like, and the worked box shows the arithmetic on one pair of columns.

A useful conversion (author-computed): when both sets have the same size, $J$ maps to the fraction of each set that is shared as ${2J/(1+J)}$. A Jaccard of 0.5 therefore means two thirds of each group is common to both mask levels, a much stronger statement than "half" sounds like.

**Where it breaks.** Shared IDs do not mean shared function. The slides note that prediction quality can still change across mask levels even when the IDs persist. And Jaccard is sensitive to group size: picking more features dilutes overlap even when the core is identical.

### Technique 5: causal editing with a logit-gap slope

**Problem.** Prediction shows the group *contains* sentiment information. It does not show the model *uses* it. For that you have to intervene.

**Mechanism.** On fill-in-the-blank prompts, add a scaled edit along the group's decoder directions, run the model forward, and measure how the gap between positive-word and negative-word logits at the blank changes as the edit strength (the "dose" $\alpha$) increases. My reconstruction of the quantity reported:

$$
\Delta(\alpha) = \big[\ell_{\text{pos}}(h + \alpha\, v) - \ell_{\text{neg}}(h + \alpha\, v)\big] - \big[\ell_{\text{pos}}(h) - \ell_{\text{neg}}(h)\big], \qquad \text{slope} = \frac{d\,\Delta}{d\alpha} .
$$

Here $\ell_{\text{pos}}$ and $\ell_{\text{neg}}$ are mean logits over a set of positive and negative candidate words, $h$ is the hidden state at the edited layer, and $v$ is the edit direction: the group's decoder columns weighted by their sentiment correlation, a single concept vector, or a PCA subspace. The slope is fitted across doses and reported with 95% prompt-bootstrap confidence intervals.

The subtle part is what "per nominal dose" means. A dose of 1.0 is a knob setting, not a distance. The slides say so directly: equal nominal doses do not give equal changes to the actual hidden state.

![Equal nominal dose, unequal real edit: the same dose moves the hidden state a short distance with an SAE group and a long distance with a concept vector](/imgs/blogs/diffusion-time-concept-manifolds-sparse-autoencoder-groups-for-interpreting-deno-3.webp)

**Where it breaks.** Comparing slopes across methods is only fair if $\lVert h' - h \rVert$ is matched. The paper reports slopes per nominal dose, so its own caveat applies to its own comparison: the 64 sparse features may move the hidden state much less than one dense direction does, and the slope cannot tell the two explanations apart.

A minimal sketch of the selection and test loop, as I read it from the slides:

```python
# z_train: [N, m] SAE codes, y_train: [N] sentiment scores (training templates)
# z_test:  [M, m] codes on a reserved template
rho = corr_per_column(z_train, y_train)          # [m]
group = topk(abs(rho), K).indices                # K in {8, 16, 32, 64}
probe = Ridge().fit(z_train[:, group], y_train)  # predictor form not stated; ridge assumed
r2 = probe.score(z_test[:, group], y_test)       # mean coordinate R^2 over seeds x templates
```

## Experiments and results

### Prediction: 32 features beat 4,096 raw dimensions in the best cell

![Figure from Kumar (NeurIPS 2026 slides, p. 5): mean coordinate R-squared for SAE group, raw states, single latent, concept vector and PCA on LLaDA layer 8 at 15% masking](/imgs/blogs/diffusion-time-concept-manifolds-sparse-autoencoder-groups-for-interpreting-deno-fig2.webp)

| Predictor (LLaDA layer 8, 15% masking) | What it uses | Mean coordinate $R^2$ |
| --- | --- | --- |
| SAE group | 32 SAE activations | **0.631** |
| Raw states | all 4,096 dimensions | 0.583 |
| Single latent | one SAE activation | 0.167 |
| Concept vector | one projection | 0.147 |
| PCA | 16 components | 0.006 |

Three things stand out. First, the group beats the raw state while using 128 times fewer inputs (author-computed: 4096 / 32). The likeliest reason, and this is my interpretation rather than the paper's, is that a regressor on 4,096 dimensions overfits a handful of templates, while the SAE has already pulled sentiment-relevant variation into a few clean coordinates.

Second, the gap between the group (0.631) and the best single latent (0.167) is the evidence for the "group, not feature" thesis.

Third, PCA with 16 components scores essentially zero. Unsupervised top-variance directions in this layer are about something other than sentiment, which is a useful reminder that variance is not meaning.

The slide itself labels this "our strongest setting" and gives the context number: the full-grid mean $R^2$ across layers and mask levels is 0.212. That is about a third of the headline. A fair summary is that sentiment is cleanly readable from a small group in some layers and mask levels, not everywhere.

### Stability: sentiment groups persist across masking, number groups do not

![Figure from Kumar (NeurIPS 2026 slides, p. 6): support Jaccard across mask levels for sentiment and number groups at SAE activation budgets 16, 32 and 64](/imgs/blogs/diffusion-time-concept-manifolds-sparse-autoencoder-groups-for-interpreting-deno-fig3.webp)

| SAE activation budget $k$ | Sentiment Jaccard | Number Jaccard | Shared fraction, sentiment (author-computed) |
| --- | --- | --- | --- |
| 16 | 0.471 | 0.142 | 0.64 |
| 32 | 0.545 | 0.150 | 0.71 |
| 64 | 0.491 | 0.129 | 0.66 |

The sentiment groups keep roughly two thirds of their membership across mask ratios; the number groups keep about a quarter (author-computed from ${2J/(1+J)}$ at $J = 0.142$: 0.25). This is the closest the slides come to the "diffusion-time" claim: sentiment has a stable sparse core as context is removed, while number is reassembled from different features at each masking level.

Read the footnote, though. These are layer 8, seed 31 only, and the plotted values are means over six mask pairs, "not intervals across seeds". So the stability-across-seeds claim in the abstract is not what this plot shows; it shows stability across mask ratios for one seed.

### Transfer to new text: mixed

| Test | Model and setting | Sparse | Raw |
| --- | --- | --- | --- |
| Paraphrases, predict a score | BERT layer 3; 840 sentences, 10 new templates | $R^2$ 0.196 | $R^2$ 0.087 |
| SST-2 reviews, positive or negative | LLaDA layer 8, mask 0.15; trained and tested within SST-2 | AUC 0.598 | AUC 0.698 |

On paraphrases, sparse features roughly double raw-state $R^2$ (0.196 vs 0.087), though both are low. On real movie reviews, raw activations win by ten AUC points. The slides are careful to say the SST-2 test trains within the review dataset and is not zero-shot transfer. That is a weaker result than the abstract's sentence that the groups "transfer from controlled templates to natural SST-2 examples".

### Editing: a real but small effect

![Figure from Kumar (NeurIPS 2026 slides, p. 7): logit-gap slope per nominal dose for SAE group, 20 random groups, PCA and concept vector on BERT layer 3](/imgs/blogs/diffusion-time-concept-manifolds-sparse-autoencoder-groups-for-interpreting-deno-fig4.webp)

| Edit (BERT layer 3, 20 unseen prompts) | Logit-gap slope per nominal dose |
| --- | --- |
| SAE group (64 features) | 0.00557 |
| Random groups (20 draws) | max 0.00242 |
| PCA (16) | 0.02411 |
| Concept vector | 0.03006 |

The SAE group's slope is above every one of the 20 random groups, about 2.3 times the largest (author-computed), and its bootstrap interval excludes zero. That is the causal evidence: the group is not just correlated with sentiment, pushing on it moves the model's word choice the right way.

But the concept vector's slope is about 5.4 times the group's (author-computed), and PCA's about 4.3 times. The slides attribute this to unequal real edit sizes, which is plausible and is exactly the caveat drawn in the vector sketch earlier. The takeaway slide calls it "a small effect", which is the honest description.

### What is load-bearing and might not transfer

The template design carries a lot. Controlled sentences with graded sentiment words give a clean continuous label; natural reviews do not, and the SST-2 result shows the gap. The choice of layer matters too: the best results sit at LLaDA layer 8 and BERT layer 3, and the grid mean of 0.212 says other layers are much weaker. Finally, mask ratio is a stand-in for diffusion time. A real LLaDA trajectory unmasks tokens by confidence, not at random, so the input distribution at "60% masked" during generation is not the same as a sentence with 60% of tokens masked uniformly.

## Critique

**What is strong.** The framing is right: a continuous concept should be read by a coordinate system, not a single switch, and the paper builds a test battery that separates "contains information" from "is used by the model". The number-versus-sentiment contrast in the Jaccard plot is a good internal control. And the slides are unusually candid. They report the full-grid mean next to the best cell, flag that the SAE may have seen the reserved template, say SST-2 is not zero-shot, and note that nominal doses are not matched. Many papers hide all four.

**Where the abstract and the slides disagree.** I count four real inconsistencies between the NeurIPS abstract and the author's own presentation:

- The abstract says the groups are "stronger than individual-feature, PCA, random-group, and graph-structured baselines". For prediction that holds. For editing, PCA and the concept vector produce larger slopes than the group.
- The abstract says the groups "transfer" to natural SST-2 examples. The slides show raw activations beating them on SST-2 and explicitly deny zero-shot transfer.
- The abstract says results are "stable across seeds". The stability plot is one seed.
- The abstract's headline mechanism, predicting LLaDA reveal order and confidence growth during unmasking and altering token recovery by intervention, does not appear in the slides at all. The only causal result shown is on BERT, a model that does not iterate. The full paper may contain this experiment; I could not verify it.

**What is missing.** A dose-matched intervention, with every method scaled to the same $\lVert h' - h \rVert$, would settle whether the group is a weaker lever or just a smaller push. A geodesic-consistency number: the abstract names it as one of four criteria, and the slides only describe it ("do similar sentiments have similar feature patterns?") without a result. An SAE trained with the reserved template excluded. And a per-layer, per-mask breakdown of the 0.212 grid, so we can see whether sentiment readability peaks at low masking and decays, which is the dynamic story the title promises.

**What would change my mind.** If a dose-matched edit showed the SAE group moving the logit gap at least as much as the concept vector per unit of hidden-state change, I would accept that the group is the model's own sentiment mechanism rather than a good readout of it. If instead the Jaccard stability collapsed across seeds, I would read the sentiment core as an artefact of one SAE run. And if the reveal-order experiment in the full paper uses real LLaDA trajectories and shows the group predicting which tokens unmask first better than token-level confidence alone does, the "diffusion-time" in the title would be earned.

## What I would build with this

These are my extrapolations, not the paper's claims.

- **Trajectory-level tracking.** Log hidden states along actual LLaDA denoising runs, project them onto the sentiment group's coordinate, and plot the coordinate against step number. If the concept "locks in" before the sentiment word is revealed, that is a real diffusion-specific finding.
- **Local-chart groups.** The group is selected globally, but the manifold picture suggests a local view: different features active on different stretches of the curve. A mixture-of-local-subspaces model, as in [From Directions to Regions](/blog/paper-reading/ai-interpretability/from-directions-to-regions-decomposing-activations-in-language-models-via-local), could replace top-K correlation with an explicit chart per region.
- **A dose-normalised steering benchmark** for diffusion LMs, where every method's edit is rescaled to a fixed hidden-state norm before measuring logit change.
- **Probing baselines done right.** Before trusting any SAE probe, compare against a regularised raw-activation probe with tuned penalty, in the spirit of [Are Sparse Autoencoders Useful? A Case Study in Sparse Probing](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing). The raw-state baseline here (4,096 inputs, few templates) may simply be under-regularised.

## References

- Kumar, P. *Diffusion-Time Concept Manifolds: Sparse Autoencoder Groups for Interpreting Denoising Language Models.* NeurIPS 2026, Main Track. OpenReview: https://openreview.net/forum?id=FrP1gSPL04. Venue page: https://neurips.cc/virtual/2026/poster/154152. Slides (source of every extracted figure in this post): https://neurips.cc/media/neurips-2026/Slides/154152.pdf
- Code: github.com/misterpawan/manifold-sae-paper (listed as private on the slides at the time of writing).
- Nie et al. (2025), *Large Language Diffusion Models* (LLaDA). Sahoo et al. (2024), masked diffusion language models. Gao et al. (2024), *Scaling and Evaluating Sparse Autoencoders* (TopK SAEs). All cited on the paper's slides.
- Related on this blog: [Not All Language Model Features Are One-Dimensionally Linear](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear), [From Directions to Regions](/blog/paper-reading/ai-interpretability/from-directions-to-regions-decomposing-activations-in-language-models-via-local), [Are Sparse Autoencoders Useful? A Case Study in Sparse Probing](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing).
