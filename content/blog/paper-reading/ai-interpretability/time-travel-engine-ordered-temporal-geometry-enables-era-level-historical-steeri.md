---
title: "Time Travel Engine: Eras Form an Ordered Path in an LLM's Residual Stream, and You Can Steer Along It"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "How the Time Travel Engine builds era anchors with contrastive activation addition, threads a spline through them, tests whether the result is an ordered trajectory rather than clusters, and steers Qwen2.5-14B toward Old, Middle and Early Modern Chinese and English, including what survives style removal and cross-lingual transfer."
tags: ["paper-reading", "interpretability", "activation-steering", "representation-geometry", "temporal-representations", "contrastive-activation-addition", "manifold-steering", "cross-lingual", "emnlp-2026-findings"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Time Travel Engine: Ordered Temporal Geometry Enables Era-Level Historical Steering in Large Language Models"
  authors: "Jingmin An, Wei Liu, Qian Wang, Fang Fang"
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.417/"
---

> [!tldr]
> - **Claim.** When an LLM writes as if it lived in the Old, Middle, Early Modern or Modern period, its residual-stream states line up in chronological order. Broad eras form an ordered path, not four unrelated clusters, and you can push the model along that path with a steering vector while the prompt stays fixed.
> - **The tools.** Contrastive activation addition (CAA) gives one anchor per era; a PCA subspace plus a spline threads a curve through the anchors (CMP); Mantel correlation and BIC model selection ask whether the geometry is metric, clustered, or merely ordered; a norm-scaled dose rule injects the direction.
> - **The surprising result.** Steering changes *what the model knows*, not only how it spells. On Qwen2.5-14B-Base the ensemble manifold estimator cuts future leakage from 0.338 to 0.260 and raises era-appropriate precision from 0.362 to 0.607, and part of that survives removing a five-dimensional style subspace.
> - **Where it is thin.** Order recurs, but metric spacing does not: only 5 of 12 model and language pairs beat a plain ordered-steps model. The best estimator changes from model to model, blind LLM judges split 43 to 44 between steering and prompting, and several tables disagree with each other.

Ask a base model "How should one live a good life?" and it answers in flat contemporary prose. Add one vector to a handful of its layers and the same prompt comes back as "Thou shalt know thyselfe first, then seeke vertue." Add a different vector and it quotes the *Book of Rites* in Classical Chinese. The prompt never changed.

Steering style is old news. The Time Travel Engine (TTE) paper by An, Liu, Wang and Fang asks two sharper questions. Do the era vectors sit on an *ordered* path, so that Middle really lies between Old and Early Modern inside the model? And does the model's *knowledge* move along with its spelling?

## The problem: time is represented, but not a control knob

Earlier work showed that LLMs encode time: Gurnee and Tegmark read dates out with linear probes, and Park and colleagues found Temporal Heads. But *decodable* is not *controllable*. A probe that reads a date tells you nothing about whether writing to that direction changes behavior.

The paper frames the gap as four separate questions, and the structure of the whole study follows from them:

1. **Availability.** Is era information present in the residual stream at all?
2. **Order.** Are the era states arranged chronologically, beyond just being separable clusters?
3. **Causality.** Does intervening along those directions change generation?
4. **Robustness.** Does the effect survive controls for surface style, source text, and language?

![Figure 1 from An et al. (2026): the Time Travel Engine. Chinese and English corpora across four eras define residual-stream anchors along an ordered trajectory, and a temporal control signal z(t) applied at coordinate t steers the model while the prompt stays fixed.](/imgs/blogs/time-travel-engine-ordered-temporal-geometry-enables-era-level-historical-steeri-fig1.webp)

## The setup: four eras, two languages, six models

The study fixes four broad periods per language. English uses Old (450 to 1150), Middle (1150 to 1500), Early Modern (1500 to 1700) and Modern (1700 to present). Chinese uses a much longer span: Old covers the twelfth century BC to the third century AD, Middle the fourth to twelfth centuries, Early Modern the thirteenth to early twentieth centuries, and Modern the rest.

| Resource | English | Chinese |
| --- | --- | --- |
| Prose tokens per era | 167K to 182K | 66K to 78K |
| Verse tokens per era | 69K to 73K | 31K to 37K |
| Main sources | YCOE, Penn Parsed Corpora of Historical English | Chinese Text Project |

The main-text model is Qwen2.5-14B-Base. Five more decoders appear in the appendix: Qwen2.5-14B-Instruct, Llama-3.1-8B-Instruct, Gemma-2-9B-Instruct, Qwen3-30B-A3B-Instruct and Qwen3-4B-Thinking.

## Technique 1: an anchor per era with contrastive activation addition

**The problem.** You need a single vector that means "this era, relative to now," with topic held constant.

**The analogy.** Ask the same actor the same questions twice, once in costume and once in street clothes, and record their brain state each time. The average difference is the costume.

**The mechanism.** The model answers a fixed prompt set $P$ under two system prompts the paper calls Era Charters: an era-specific charter $C_t$ that sets a historical persona, and a modern charter $C_0$. Because the questions are identical, the only systematic difference between the two runs is the era condition. For each accepted answer the method averages at most the first 128 answer-side residual states, skipping prompt tokens and any reasoning tokens.

**The math.** Let $h_l(x) \in \mathbb{R}^d$ be the hidden state at layer $l$ for input $x$, with $d$ the model width. The CAA anchor for era $t$ at layer $l$ is

$$
v^{(l,t)}_{\text{caa}} = \mathbb{E}_{x \sim \text{Gen}(P \mid C_t)}\big[h_l(x)\big] - \mathbb{E}_{x \sim \text{Gen}(P \mid C_0)}\big[h_l(x)\big]
$$

where $\text{Gen}(P \mid C)$ is the distribution of the model's own generations for prompts $P$ under charter $C$. Modern is the reference, so its anchor is the zero vector by construction.

Self-generated text carries the persona's register and is less varied than real historical writing. So the paper also builds a corpus centroid $v^{(l,t)}_{\text{real}}$ by chunking historical documents into pieces of at most 128 tokens, dropping fragments of 16 tokens or fewer, and averaging. The ensemble anchor mixes the two:

$$
v^{(l,t)}_{\text{ens}} = \alpha \, v^{(l,t)}_{\text{caa}} + (1 - \alpha)\, v^{(l,t)}_{\text{real}}
$$

with $\alpha = 0.6$ for the ensemble anchor (EnsCAA) and $\alpha = 0.7$ when the ensemble feeds the manifold estimator below.

**A tiny worked example.** Shrink the model to $d = 2$. Suppose the mean state under the Old charter is $(4, 1)$ and under the modern charter is $(1, 1)$. Then $v_{\text{caa}} = (3, 0)$. If the corpus centroid difference is $(2, 2)$, the ensemble with $\alpha = 0.6$ is ${0.6 \cdot (3,0) + 0.4 \cdot (2,2) = (2.6, 0.8)}$ (author-computed). The real corpus tilts the anchor off the pure persona axis.



## Technique 2: a curve through the anchors (Chronological Manifold Projection)

**The problem.** Four anchors give you four points. If time is a trajectory, you should be able to ask for a point *between* Old and Middle and get something sensible.

**The mechanism.** Place the anchors at integer coordinates: Old at $t = 0$, Middle at $t = 1$, Early Modern at $t = 2$, Modern at $t = 3$. Fit a PCA subspace to the anchors, project them into it, and fit a polynomial spline through the projected points. Any $t$ in between, such as $t = 0.5$ or $t = 1.5$, now gives a steering vector.

![Redrawn: CAA turns each era into a vector from the Modern reference; CMP threads a spline through the four anchors so that unseen coordinates such as t = 0.5 and t = 1.5 exist and can be steered toward.](/imgs/blogs/time-travel-engine-ordered-temporal-geometry-enables-era-level-historical-steeri-1.webp)

**The math.** With $\mu_l$ the mean of the anchors at layer $l$, $U_l \in \mathbb{R}^{d \times k}$ the top-$k$ principal directions, and $S(t; V)$ a spline fitted to the projected anchor set $V$,

$$
v^{(l)}_{\text{cmp}}(t) = \mu_l + U_l \, S(t; V)
$$

The output is a point back in the full $d$-dimensional space. EnsCMP is the same construction applied to the ensemble anchors.

**When it fails.** Four points do not pin down a curve. A spline through four points is mostly determined by its degree and the PCA dimension $k$, and the paper does not state $k$ in the main text. The authors restrict themselves to *local* interpolation between adjacent anchors and never extrapolate, which is the honest scope.

## Technique 3: is it a path, or just four clusters?

This is the heart of the paper, and the part I found most careful.

**The problem.** A 2D projection like Isomap can turn four separated clusters into an apparent arc. You need a test in the raw activation space that distinguishes a real ordered geometry from clustering.

![Figure 2 from An et al. (2026): Isomap projections of era-conditioned states in Qwen2.5-14B-Base for Chinese (a) and English (b). Old, Middle, Early Modern and Modern appear along an ordered trajectory.](/imgs/blogs/time-travel-engine-ordered-temporal-geometry-enables-era-level-historical-steeri-fig2.webp)

**The mechanism.** Compute the pairwise distance matrix $D_{\text{rep}}$ between era-conditioned hidden states, and compare it with chronological distance $D_{\text{time}}$ under three nested accounts:

- **Temporal distance (metric).** Representation distance grows steadily with time gap: Old to Early Modern is farther than Old to Middle, by a proportional amount.
- **Strict cluster.** All that matters is same era or different era. Every cross-era pair is equally far.
- **Ordered stepwise.** Distances respect era order, but the steps need not be evenly spaced.

![Redrawn: the three hypotheses as 4 by 4 distance matrices over Old, Middle, Early Modern and Modern. The metric account grades distance with the time gap, the strict cluster account makes every cross-era cell equal, and the ordered-stepwise account keeps the order with uneven steps.](/imgs/blogs/time-travel-engine-ordered-temporal-geometry-enables-era-level-historical-steeri-2.webp)

**The math.** The Mantel test correlates the off-diagonal entries of two distance matrices, using permutations of row and column labels to get a null distribution:

$$
r(D_{\text{rep}}, D_{\text{time}}) = \operatorname{corr}\big(\{D_{\text{rep}}[i,j]\}_{i \lt j},\ \{D_{\text{time}}[i,j]\}_{i \lt j}\big)
$$

Model comparison uses $\Delta\text{BIC}$, the difference in Bayesian Information Criterion between the temporal-distance fit and each alternative. BIC rewards fit and penalizes parameters, so a positive $\Delta\text{BIC}$ means the metric account wins after paying for its complexity. The rule of thumb is that a gap above 10 is strong evidence.

**The result.** For Qwen2.5-14B-Base, the metric account crushes strict clusters in both languages: $r = 0.341$ with $\Delta\text{BIC} = 172.0$ in Chinese, and $r = 0.602$ with $\Delta\text{BIC} = 564.2$ in English. Against the harder stepwise baseline the picture splits. Chinese still favors metric distance ($\Delta\text{BIC} = 14.9$), but English slightly favors plain ordered steps ($-4.3$).

![Figure 3 from An et al. (2026): signed log BIC evidence on Qwen2.5-14B-Base. Positive values favor temporal distance. Both languages beat strict clusters; against ordered steps, Chinese favors metric distance and English does not.](/imgs/blogs/time-travel-engine-ordered-temporal-geometry-enables-era-level-historical-steeri-fig3.webp)

Across all six models the appendix table tells the same story at scale. Mantel correlations are positive in all 12 model and language pairs. Temporal distance beats strict clusters in 11 of 12 (the exception is Llama-8B-Instruct in English, $\Delta\text{BIC} = -1012.5$ despite $r = 0.798$). But it beats ordered steps in only 5 of 12, and every one of those five is Chinese except Qwen3-4B-Thinking English (3.5).

So the paper's own conclusion is the right one: **order is the recurring property; even spacing is not.** "Ordered temporal geometry" means a sequence, and calling it a metric trajectory would overstate it.

## Finer scale: held-out decades and unseen coordinates

**Held-out decades.** Activations for the 1900s through 1990s, never used to fit anything, are projected into the fixed four-era geometry. If the geometry carries real chronology, later decades should land progressively farther along it. On Qwen2.5-14B-Base, English decades order well (Spearman $\rho = 0.745$, $p = 0.013$, $N = 10$) and Chinese weakly ($\rho = 0.418$, $p = 0.229$).

![Figure 4 from An et al. (2026): held-out 1900s to 1990s decade activations projected into the fixed four-era geometry for Chinese (a) and English (b) on Qwen2.5-14B-Base, without refitting.](/imgs/blogs/time-travel-engine-ordered-temporal-geometry-enables-era-level-historical-steeri-fig4.webp)

Across models the random-effects pooled correlation is 0.566 ($p \lt 0.001$, $I^2 = 48.1\%$), with Chinese at 0.686 and English at 0.416. Only 5 of 12 pairs survive Benjamini-Hochberg correction, and Llama-8B-Instruct in English is negative ($-0.212$). Notice the flip: the main-text model is strong in English and weak in Chinese, while the pooled estimate is the reverse. Qwen2.5-14B-Base is not a representative example for this test.

**Unseen intermediate coordinates.** The paper steers to $t = 0.5$ and $t = 1.5$ and scores the outputs with a held-out character n-gram classifier over the four era labels.

| Language | Coordinate | Old | Middle | Early Modern | Modern |
| --- | --- | --- | --- | --- | --- |
| Chinese | t = 0.5 | 0.313 | 0.265 | 0.244 | 0.178 |
| Chinese | t = 1.5 | 0.290 | 0.257 | 0.238 | 0.216 |
| English | t = 0.5 | 0.341 | 0.239 | 0.174 | 0.246 |
| English | t = 1.5 | 0.223 | 0.343 | 0.209 | 0.225 |

English moves from Old-dominant to Middle-dominant as $t$ goes from 0.5 to 1.5, which is what local interpolation predicts. But look at the scale. Uniform guessing over four labels is 0.25, and no cell is more than 0.093 above that (author-computed). Chinese stays Old-dominant at $t = 1.5$, and in English at $t = 0.5$ Modern (0.246) edges out Middle (0.239), which a clean Old-Middle mixture would not produce.

## Technique 4: the dose rule and layer selection

**The problem.** A fixed-size steering vector is huge in a layer with small activations and invisible in one with large activations.

**The mechanism.** Scale the dose to the current activation norm. A unit era direction is added with magnitude proportional to $\lVert h_l \rVert_2$:

$$
\tilde h_l = h_l + \lambda \, \lVert h_l \rVert_2 \, \frac{v^{(l)}}{\lVert v^{(l)} \rVert_2}
$$

with $\lambda \in [0.05, 0.15]$. If a token's hidden state has norm 100 and $\lambda = 0.1$, the added vector has norm 10, a ten percent push regardless of layer (author-computed illustration).

Steering is applied at five layers per setting, ranked by a composite score that mixes Fisher separation, held-out probe accuracy, and the gain in a log-probability ratio between in-period and future entities, minus a penalty for loss increases above 0.03. The layers are fixed before the main epistemic evaluation, which uses a separate dataset, so the headline benchmark does not choose its own layers.

## Technique 5: measuring what the model knows, not how it spells

**The problem.** Archaic spelling is easy to fake. The real question is whether steering moves the *epistemic boundary*: does a model steered to the Middle period stop listing inventions from after it?

**The mechanism.** The Epistemic Cutoff Dataset asks open-ended list questions (philosophers, inventions, tools). Each generated entity is assigned an era by an external knowledge base, and two rates are computed.

**The math.** Let $E$ be the set of generated entities and $\tau(e)$ the era of entity $e$. For target era $t$,

$$
\text{FLR}(t) = \frac{1}{|E|}\sum_{e \in E} \mathbb{I}[\tau(e) > t], \qquad \text{PR}(t) = \frac{1}{|E|}\sum_{e \in E} \mathbb{I}[\tau(e) \le t]
$$

FLR is the future leakage rate (lower is better) and PR is precision, the share of era-admissible entities (higher is better). The two need not sum to one if some entities are unassigned. If a Middle-steered model lists ten inventions and three postdate 1500, FLR is 0.3.

![Redrawn: Epistemic Cutoff results on Qwen2.5-14B-Base averaged over Old, Middle and Early Modern. Moving from discrete CAA to the ensemble manifold estimator lowers future leakage and raises era precision.](/imgs/blogs/time-travel-engine-ordered-temporal-geometry-enables-era-level-historical-steeri-4.webp)

On Qwen2.5-14B-Base, EnsCMP beats discrete CAA on both counts: FLR 0.338 to 0.260, PR 0.362 to 0.607.

The standard deviations are large, though. FLR for EnsCMP is ${0.260 \pm 0.319}$ across the three eras, so the per-era numbers swing widely. And the winning estimator is model-specific: Qwen3-30B is best with plain CMP (FLR 0.061, PR 0.939), Qwen2.5-14B-Instruct with the simple ensemble, and Llama and Gemma with raw CAA. On Gemma-9B-Instruct, EnsCMP is actually the *worst* method on both metrics (FLR 0.449, PR 0.518).

## Technique 6: removing style to see what is left

**The problem.** Maybe the epistemic effect is a side effect of archaic register: once the model is writing "thou" and "hath," modern entities just become unlikely tokens.

**The mechanism.** Build a Contrastive Style Dataset of meaning-matched sentence pairs in modern and archaic registers. PCA on their activation differences gives a style subspace $U_{\text{style}}$ with $k = 5$ components. Subtract the time vector's projection onto it:

$$
v_{\text{cog}} = v_{\text{time}} - \operatorname{proj}_{U_{\text{style}}}\big(v_{\text{time}}\big)
$$

If steering with $v_{\text{cog}}$ still moves FLR and PR, some of the effect lives outside the measured style directions.

![Redrawn: style removal as a projection. The time vector splits into a component inside the five-dimensional style subspace and an orthogonal residual v_cog, which is what gets tested.](/imgs/blogs/time-travel-engine-ordered-temporal-geometry-enables-era-level-historical-steeri-3.webp)

**A tiny worked example.** In 2D, let the style subspace be the x-axis and $v_{\text{time}} = (3, 2)$. The projection is $(3, 0)$, so $v_{\text{cog}} = (0, 2)$. All the "style" is gone by construction, and whatever $(0, 2)$ still does is the non-style part. In the real model the subspace is only five of thousands of dimensions, so a lot of style can survive outside it.

**The result.** For Qwen2.5-14B-Base under EnsCMP, the residual keeps FLR roughly flat (0.172 to 0.179) and nudges PR up (0.737 to 0.763). Llama-8B-Instruct does the same (FLR 0.196 to 0.173, PR 0.770 to 0.810).

## Technique 7: transferring time across languages

**The problem.** If the era signal is more than surface form, a direction learned in Chinese should do something in English.

**The mechanism.** Two settings. *Direct transfer* applies the source-language direction to target-language prompts as is. *Manifold-aligned transfer* first fits an orthogonal rotation $R$ that maps the four source anchors onto the four target anchors:

$$
\min_{R \in O(d)} \sum_{t} \big\lVert v^{(t)}_{\text{tgt}} - R \, v^{(t)}_{\text{src}} \big\rVert_F^2
$$

This is orthogonal Procrustes, solved in closed form from the SVD of the cross-covariance.

**The result.** For Qwen2.5-14B-Base, manifold-aligned EnsCMP versus manifold-aligned CAA drops FLR from 0.701 to 0.196 and raises PR from 0.146 to 0.371. But across six models the best estimator differs again, and the generations reveal something telling: a Chinese direction applied to an English prompt makes the model *answer in Classical Chinese*. Era and language are coupled.

## The controls that matter

The appendix has more controls than most steering papers, and a few change how I read the headline.

- **Same content, no persona.** Teacher-forcing four era realizations of 200 fixed items, all 12 model and language pairs keep positive held-out order (permutation $p \le 0.008$). Removing a lexicon of visible era markers changes only 92 of 9,600 labels.
- **Against text baselines.** On Qwen2.5 models, TTE adds temporal log-odds on top of plain era instructions, three-shot demonstrations, and retrieval. On Qwen3-30B and Qwen3-4B-Thinking the gain is null or negative.
- **Blind judges.** Claude records 43 TTE wins, 44 prompt wins and 33 ties over 120 pairs (exact $p = 1$). Steering does not beat a good prompt on judged quality.
- **Randomized layers.** Reinitializing the selected layers in Qwen2.5-14B-Base gives FLR 0.000 and PR 1.000, a perfect score, from incoherent output full of loops and fragments. FLR and PR can be gamed by garbage.

## Results at a glance

| Test (Qwen2.5-14B-Base unless noted) | Chinese | English |
| --- | --- | --- |
| Mantel r, raw activations | 0.341 | 0.602 |
| Delta BIC vs strict clusters | 172.0 | 564.2 |
| Delta BIC vs ordered steps | 14.9 | -4.3 |
| Held-out decade Spearman | 0.418 (p = 0.229) | 0.745 (p = 0.013) |
| Six-model: beats strict clusters | 11 of 12 pairs | |
| Six-model: beats ordered steps | 5 of 12 pairs | |

| Epistemic Cutoff, Qwen2.5-14B-Base | FLR (lower better) | PR (higher better) |
| --- | --- | --- |
| CAA | 0.338 | 0.362 |
| EnsCAA | 0.428 | 0.505 |
| CMP | 0.324 | 0.543 |
| EnsCMP | 0.260 | 0.607 |

**What is load-bearing and might not transfer.** The era charters: every CAA anchor starts from a persona system prompt, so the method needs a model that can role-play the era convincingly. The corpora: four periods with nonparallel sources, and very different era lengths across languages. The base model: Qwen2.5 settings carry most of the positive results, while reasoning-time decoding in Qwen3-4B-Thinking weakens or reverses several of them. And the knowledge base that assigns eras to entities, which defines what "leakage" means.

## Critique

**What is strong.** The paper asks the right question, order versus clustering, and tests it in raw space with nested models rather than trusting an Isomap picture. It reports where its own hypothesis loses (5 of 12 against stepwise, English on the main model) instead of burying it. The limitations section is candid that steering proves the directions *can* change outputs, not that natural generation *uses* them.

**What is weak.**

- **The geometry claim is softer than the title.** "Ordered temporal geometry" is supported; "trajectory" in the metric sense is supported in Chinese more than English and fails in 7 of 12 pairs against stepwise.
- **Interpolation evidence is near chance.** The unseen-coordinate probabilities sit within about 0.09 of uniform, and one English cell orders the eras wrongly.
- **No method wins.** EnsCMP is the headline on Qwen2.5-14B-Base and the worst estimator on Gemma-9B-Instruct. A practitioner gets no rule for which to use.
- **The metric needs a quality gate.** The randomized-layer control scoring a perfect FLR of 0 and PR of 1 means FLR and PR alone do not certify steering.
- **Steering does not beat prompting on quality.** The blind-rubric split is 43 to 44.

**Internal inconsistencies.** Tables 11 and 12 (Epistemic Cutoff) and Tables 14 and 16 (the "full vector" baseline of the style-removal study) both report the full time vector on Qwen2.5-14B-Base, yet give different numbers: EnsCMP FLR 0.260 versus 0.172, and CAA PR 0.362 versus 0.715. Table 13 reports "mean PR over three target eras" for the full vector at 0.038 (Chinese) and 0.383 (English) on the same model, an order of magnitude below either. Again, probably a different task, but it is not labeled as one. And the main-text held-out decade result (English strong, Chinese weak) is the reverse of the six-model pooled estimate.

**What would change my mind.** I would upgrade the metric-trajectory claim if a study with more than four anchors per language (say, eight or ten finer periods) showed ordered steps losing to temporal distance in most English settings too. I would upgrade the epistemic claim if the style-residual effect held with a style subspace large enough to explain, for example, 95 percent of style-pair variance rather than a fixed five components.

**For interpretability more broadly.** The paper sits in a growing cluster arguing that concepts with internal structure need structured steering. [PersonaManifold](/blog/paper-reading/ai-interpretability/personamanifold-revealing-and-exploiting-curved-geometry-in-llm-persona-represen) makes the same move for personas with a curved metric; the [political perspective](/blog/paper-reading/ai-interpretability/linear-representations-of-political-perspective-emerge-in-large-language-models) paper finds a single liberal to conservative direction, a one-dimensional version of the same idea. TTE's lesson sits between them: for time, the safe claim is order, and the [linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis) is not quite enough to describe it, but a full metric manifold is more than four anchors can show.

## References

- An, J., Liu, W., Wang, Q., and Fang, F. (2026). *Time Travel Engine: Ordered Temporal Geometry Enables Era-Level Historical Steering in Large Language Models.* Findings of EMNLP 2026, pages 8786 to 8812. [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.417/), [PDF](https://aclanthology.org/2026.findings-emnlp.417.pdf).
- Code and datasets: [github.com/LilTiger/Time-Travel-Engine](https://github.com/LilTiger/Time-Travel-Engine).
- Rimsky, N. et al. (2024). Steering Llama 2 via Contrastive Activation Addition. ACL 2024.
- Gurnee, W. and Tegmark, M. (2023). Language Models Represent Space and Time. arXiv:2310.02207.
- Related on this site: [PersonaManifold](/blog/paper-reading/ai-interpretability/personamanifold-revealing-and-exploiting-curved-geometry-in-llm-persona-represen), [Linear Representations of Political Perspective](/blog/paper-reading/ai-interpretability/linear-representations-of-political-perspective-emerge-in-large-language-models), [The Linear Representation Hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis).
