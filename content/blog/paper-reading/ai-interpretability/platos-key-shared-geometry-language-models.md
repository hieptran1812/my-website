---
title: "Plato's Key: One Rotation Lets a Frozen LLM Use Another LLM's Hidden State"
date: "2026-12-24"
description: "How a closed-form center, rotate, scale and shift map moves one factual hidden state between 12 frozen LLMs, what survives the transfer, and which headline numbers need a second look."
tags: ["paper-reading", "representation-alignment", "procrustes", "activation-patching", "platonic-representation-hypothesis", "interpretability", "llm", "model-stitching", "factual-recall"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Plato's Key: The Shared Geometry of Language Models"
  authors: "Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau, Christopher Ré"
  venue: "arXiv 2026"
  url: "https://arxiv.org/abs/2612.33762"
---

> [!tldr]
> - **Claim.** You can take the hidden state one frozen LLM computed for "France", pass it through a map that only centers, rotates, rescales and shifts, drop it into a second frozen LLM at the word "Germany", and the second model says "Paris".
> - **How much survives.** Across 132 donor and recipient pairs from 12 base models, the median pair keeps 72.5% of the success rate that the recipient gets when it swaps in its own state. In raw terms that is 40.3% against 56.5%.
> - **The surprise.** Ridge regression and MLPs buy about one extra point, and only after their outputs are rescaled to the right norm. Without rescaling they lose to the rotation.
> - **Where to be careful.** One task (single-hop factual recall), one token, and the "dark memory" recovery result is far less dramatic on the full set than on the subset that carries the headline ratio.

## The question: similar is not the same as interchangeable

The [Platonic Representation Hypothesis](/blog/paper-reading/ai-interpretability/position-the-platonic-representation-hypothesis) says that independently trained networks drift toward a shared representation of the world. The usual evidence is a similarity score: centered kernel alignment (CKA), or how often two models agree on each input's nearest neighbours.

Those scores never ask whether anything downstream can *read* the other model's vectors.

Plato's Key asks the functional version. Fit a translation from donor model A to recipient model B, then hand B a translated vector in the middle of a forward pass and check what it says next. And restrict the translation so hard that it cannot manufacture structure: no shear, no stretching one axis more than another, no nonlinearity. If the answer still flips, the two models already agreed on the geometry.

![Figure 1 from Cheng et al. (2026): a donor state for France is mapped by Plato's Key and patched over Germany in a frozen recipient, flipping the answer from Berlin to Paris](/imgs/blogs/platos-key-shared-geometry-language-models-fig1.webp)

## Technique 1: activation patching as the test

**The problem.** We need a way to ask "does this vector mean France to model B?" without trusting B to tell us in words.

**The mechanism.** A transformer keeps a running vector per token, the **residual stream**, which each layer reads and adds to. Prior work on factual recall (Meng et al. 2022; Geva et al. 2023) found a two-stage pattern. In early to middle layers, the vector at the entity's last token gets enriched into something like a lookup key. Later layers, at the final prompt token, read out the attribute. So the paper overwrites exactly one vector: the entity's final-token state at an early-to-middle layer. Everything that turns "which entity" plus "which relation" into an answer still has to be done by the recipient.

**The metric.** Take two prompts with the same relation and different entities, "The capital of France is" and "The capital of Germany is". Patch the donor's mapped France state over B's Germany state and check whether B now greedily decodes A's answer. The fraction of successful flips is the transfer accuracy, $\text{Acc}(A \to B)$.

A single-vector swap does not always work even inside one model, so the raw number is normalised by B patching in *its own* France state:

$$
\text{Retention}(A \to B) = \frac{\text{Acc}(A \to B)}{\text{Acc}(B \to B)}
$$

Here $\text{Acc}(B \to B)$ is the within-model ceiling. Reported figures are medians over all $12 \times 11 = 132$ directed pairs. Testing only uses facts that both A and B already answer correctly with no examples in the prompt, and entities are split 70/15/15 so no test entity appears during fitting.

The data is 8,800 Wikidata triples over 16 relations (capitals, authors, birth years and more), and hidden widths run from 1,536 to 5,120.

## Technique 2: the map itself

**The problem.** Two models differ in where their vectors are centred, which directions mean what, how wide they are, and how long they typically are.

**The mechanism.** One step per difference. Collect paired states on $n$ training prompts, stacked as columns of $Z_A \in \mathbb{R}^{d_A \times n}$ and $Z_B \in \mathbb{R}^{d_B \times n}$, where $d_A, d_B$ are the two hidden widths. Compute the means $\mu_A, \mu_B$ and the centred matrices $\tilde Z_A, \tilde Z_B$. Then a donor vector $z_A$ is translated as

$$
\hat z_B = \mu_B + s\,R\,(z_A - \mu_A)
$$

where $R \in \mathbb{R}^{d_B \times d_A}$ is semi-orthogonal (a rotation or reflection, possibly into a different width) and $s$ is a single positive number.

![Figure 3 from Cheng et al. (2026): the four steps of Plato's Key, centering, orthogonal alignment, uniform scaling and shifting](/imgs/blogs/platos-key-shared-geometry-language-models-fig3.webp)

**The math.** $R$ is the classic orthogonal Procrustes solution. We want the rotation that best lines up the rotated donor cloud with the recipient cloud, measured by the sum of dot products over matched pairs:

$$
R^\star = \arg\max_{R \text{ semi-orthogonal}} \langle R \tilde Z_A, \tilde Z_B \rangle_F
\quad\Longrightarrow\quad
\tilde Z_B \tilde Z_A^\top = U \Sigma V^\top,\;\; R^\star = U V^\top
$$

$\langle X, Y \rangle_F = \text{tr}(X^\top Y)$ is the matrix dot product, and $U \Sigma V^\top$ is the thin singular value decomposition (SVD) of the $d_B \times d_A$ cross-covariance. The SVD finds which directions co-vary, and $R^\star$ keeps the pairing while discarding the strengths. The scale is just the ratio of overall cloud sizes:

$$
s = \frac{\lVert \tilde Z_B \rVert_F}{\lVert \tilde Z_A \rVert_F}
$$

No gradient descent, one SVD per pair.

**A worked example you can check by hand.** Four donor states in two dimensions have mean $(2,1)$: France $(3,1)$, Germany $(2,2)$, Italy $(1,1)$, Japan $(2,0)$. Suppose the recipient stores the same four facts rotated 90 degrees, three times larger, centred at $(10,10)$: France $(10,13)$, Germany $(7,10)$, Italy $(10,7)$, Japan $(13,10)$.

Centering gives $(1,0), (0,1), (-1,0), (0,-1)$ for the donor and $(0,3), (-3,0), (0,-3), (3,0)$ for the recipient. Summing the outer products $b a^\top$ gives a cross-covariance with rows $(0,-6)$ and $(6,0)$, whose $UV^\top$ is the 90 degree rotation, rows $(0,-1)$ and $(1,0)$. The scale is $\sqrt{36}/\sqrt{4} = 3$.

Now a held-out entity, Spain, arrives at $(2.6, 1.8)$. Center: $(0.6, 0.8)$. Rotate: $(-0.8, 0.6)$. Scale: $(-2.4, 1.8)$. Shift: $(7.6, 11.8)$. Spain was never used in the fit, and it lands where the recipient's geometry says it should, *provided* the recipient really is a rotated and scaled copy.

![A two dimensional worked example: the donor point cloud is centred, rotated 90 degrees, scaled by three and shifted into the recipient space, with held-out Spain tracked through every panel](/imgs/blogs/platos-key-shared-geometry-language-models-1.webp)

**Why the restriction matters.** Since $R$ is semi-orthogonal, the map preserves angles and distance ratios (on all of $\mathbb{R}^{d_A}$ when $d_A \le d_B$, on an aligned $d_B$-dimensional subspace otherwise). When $d_A = d_B$ it leaves centred linear CKA unchanged. So the experiment is a causal test of exactly the equivalence those similarity scores measure. A flexible map that succeeds tells you the information is *present* somewhere. A rigid map that succeeds tells you the two models *arranged* it the same way.

**One subtlety the paper states generously.** The paper notes that running the SVD without rank truncation preserves distances on all of $\mathbb{R}^{d_A}$ when $d_A \le d_B$. That is true of the matrix, but not all of it is learned from data. The cross-covariance has rank at most $n$, and $n$ is the number of training facts *both* models answer correctly. Table 1 shows Qwen2.5-14B (width 5,120) recalls 6,413 of all 8,800 facts, so a 70% training split leaves it roughly 4,500 at most. For that model $n$ is below the width, and $R$ acts on the unseen directions through whatever basis the SVD routine happens to return. Held-out transfer still works, but preservation outside the training span is a property of orthogonality, not evidence about the models.

## Technique 3: why least squares shrinks, and why norm matters

This is the paper's most reusable finding.

**The problem.** The obvious way to fit a translation is to minimise squared error. With imperfectly aligned spaces, that produces vectors that are systematically too short.

**The intuition.** Unsure of a direction, the lowest squared error hedges toward the centre.

**The math.** Fit the same rotation, but choose the scale by least squares, $s_{\text{tr}} = \arg\min_t \lVert \tilde Z_B - t R \tilde Z_A \rVert_F^2$. Setting the derivative to zero, and using $\lVert R \tilde Z_A \rVert_F = \lVert \tilde Z_A \rVert_F$ (exact when $d_A \le d_B$):

$$
s_{\text{tr}} = \frac{\text{tr}(\Sigma)}{\lVert \tilde Z_A \rVert_F^2}
= \underbrace{\frac{\lVert \tilde Z_B \rVert_F}{\lVert \tilde Z_A \rVert_F}}_{s} \cos\theta,
\qquad
\cos\theta = \frac{\langle R\tilde Z_A, \tilde Z_B \rangle_F}{\lVert R\tilde Z_A \rVert_F \lVert \tilde Z_B \rVert_F}
$$

$\theta$ is the residual angle between the two clouds after rotation. By Cauchy-Schwarz $\cos\theta \le 1$, so $s_{\text{tr}} \le s$ always (the paper proves this at any width). In the worked example, if the alignment were only $\cos\theta = 0.7$, least squares would use a scale of $2.1$ instead of $3$ and pull every translated state toward $\mu_B$.

**Why it hurts.** A state shrunk toward the mean looks like a blurry average entity to the later layers.

![Least squares lands the translated state inside the ring of true recipient norms while norm matching lands it on the ring, with retention for ridge regression and the MLP rising from about 66 percent to 73.6 percent after rescaling](/imgs/blogs/platos-key-shared-geometry-language-models-2.webp)

The comparison bears this out. Unrescaled ridge regression retains 65.6% and a residual MLP 65.9%, both below the rotation's 72.5%. Rescale their outputs to the recipient's activation norm and both reach 73.6%. Relative representations reach 74.0% after the same treatment. So the whole gain from expressiveness is about 1.1 to 1.5 points of retention, and the gain from fixing the length is about 8.

## Results

![Figure 4 from Cheng et al. (2026): retention of within-model transfer by pair type, and Plato's Key against whitened Procrustes, ridge regression, a residual MLP and relative representations](/imgs/blogs/platos-key-shared-geometry-language-models-fig4.webp)

| Setting | Retention of within-model accuracy |
| --- | --- |
| All 132 pairs (median) | 72.5% (raw 40.3% vs. 56.5% within) |
| Cross-family pairs | 72.8% |
| Parameter counts differ by more than 1.5× | 68.5% to 73.1% |
| Best cross-family pair, Gemma-2-9B → GLM-4-9B | 89.3% |
| Best pair, Llama-3.1-8B → Llama-3.2-3B | 92.4% |
| Target answers never seen in fitting (20 pairs) | 63.5% |

The best pair is partly inherited, since Llama-3.2-3B was pruned and distilled from Llama-3.1-8B.

Across 20 representative pairs, five negative controls (no rotation, random rotation, shuffled training pairs, another entity's state, the relation's mean state) all stay at or below 1.7% transfer accuracy. That rules out the boring explanation that any plausible-looking vector nudges B toward the answer.

On relations held out entirely from fitting, raw transfer is 36.1%, against 40.1% when all relations are used. The map learned mostly *entity* geometry.

**Layer choice is not free.** For each pair, the layers $(\ell_A, \ell_B)$ are picked by validation transfer accuracy. A fixed 30% relative depth gets 35.6% raw instead of 40.3%. Picking layers by CKA, mutual nearest neighbours or Procrustes distance does much worse (9.1% to 28.4%), often choosing layers 2 or earlier. Representations can look most alike exactly where they are not yet useful to swap. That is a clean, practical warning for anyone using similarity scores to decide where to stitch.

## Technique 4: a small shared space

**Low rank.** The authors project each model's centred states onto its top $r$ principal components, fit the map there, and project back. At $r = 256$, which is 5% to 17% of model width, transfer keeps 88.6% of full-rank accuracy. At $r = 1024$ it matches full rank (100.7%). The transferable entity signal lives in a few hundred directions, which is also why mismatched widths are not much of an obstacle.

**Composition.** If each model is a rotated copy of one underlying space, translations should chain: $f_{BC}(f_{AB}(z_A))$, with model B never running. Over all 1,320 ordered triples, the composed map keeps a median 97.9% of direct A → C accuracy (41.6% vs. 42.6% raw).

![Figure 5 from Cheng et al. (2026): transfer accuracy against number of principal components, and against the length of a composed chain of maps](/imgs/blogs/platos-key-shared-geometry-language-models-fig5.webp)

**One space for all twelve.** Generalized Procrustes Analysis (GPA) repeatedly rotates every model onto a running average, then recomputes the average. The result is 12 maps instead of 132, and routing A → shared → B reaches 37.8% median transfer, against 36.0% for direct pairwise maps at the same fixed layers. Averaging seems to denoise.

**The caveat inside the composition result.** The 97.9% figure fits every hop on the same training entities. When the two maps are fit on disjoint halves, the composed map keeps 73.3% of direct accuracy. For longer disjoint chains (each hop fit on a separate, smaller slice), raw accuracy goes 25.2%, 14.4%, 7.4% at 2, 3 and 4 hops, against 34.9% direct. The 11-hop chain that "still transfers" at 28.0% uses shared fitting data.

![Bar chart of composed map accuracy: chains fit on shared entities stay near the direct level out to 11 hops, chains fit on disjoint entity slices fall to 7.4 percent by four hops](/imgs/blogs/platos-key-shared-geometry-language-models-3.webp)

The disjoint experiment also shrinks the data per hop, so this does not break the shared-geometry story. It does mean chaining cannot yet separate "one geometry" from errors correlated because every map saw the same facts.

## Technique 5: recovering dark memories

**The idea.** Models often store facts they fail to produce (see [LLMs know more than they show](/blog/paper-reading/ai-interpretability/llms-know-more-than-they-show-on-the-intrinsic-representation-of-llm-hallucinations)). The paper calls a fact a **dark memory** if the recipient misses it zero-shot but recalls it with a paraphrased or 3-shot prompt. Of 19,715 held-out cases where donor A succeeds and recipient B fails, 9,399 (47.7%) are dark memories. The other 10,316 are "other failures".

Then patch A's mapped state into B's zero-shot run. The paper's example: Gemma-2-27B answers "Moscow" for the capital of the Russian Empire, and with Llama-3.1-8B's mapped state it answers "St. Petersburg".

Patching into the failing prompt recovers 24.5% of dark memories. But it also recovers 15.9% of other failures, and the strongest negative control reaches 9.2%, because the entity's text is still sitting in the prompt. The authors run two stricter checks: restrict to answers never seen in fitting, and patch into a *different* entity's prompt so the original text is gone.

| Patch target | Subset | Dark memories | Other failures | Ratio |
| --- | --- | --- | --- | --- |
| Same failing prompt | all | 24.5% | 15.9% | 1.5× |
| Same failing prompt | unseen answers | 19.7% | 4.8% | 4.1× |
| Different-entity prompt | all | 15.5% | 10.7% | 1.4× |
| Different-entity prompt | unseen answers | 9.1% | 2.2% | 4.2× |

![Grouped bars of dark memory recovery against other failures in four settings, showing a large gap only when target answers were unseen during fitting](/imgs/blogs/platos-key-shared-geometry-language-models-4.webp)

The roughly 4× gap appears only on unseen answers. That is the right control, since a map fit on an answer may partly carry it, so the clean evidence for retrieving stored facts is a 9.1% recovery rate.

Two more rows are worth reading. First, on different-entity prompts, B's *own* state from the failing prompt recovers 11.8% of unseen-answer dark memories, more than the donor's 9.1%. B already held a usable key that its original prompt failed to trigger readout from. Second, on all other failures, the donor state recovers 10.7% while B's own recovers 2.5%. For facts no probe could find in B, the donor is supplying something. Either two probes miss a lot of stored knowledge, or the mapped state is porting the answer, mostly for answers seen during fitting. The paper notes the first possibility. The experiments do not separate them.

## Critique

**What is strong.** A positive result from a rigid map is far more informative than one from an MLP. The controls are well chosen, the split is by entity, and the norm-shrinkage analysis is immediately useful.

**What is narrower than it sounds.**

- **One task, one token.** Single-hop recall with a subject-final key is the friendliest case there is. Nothing here shows that reasoning state, or a whole KV cache, transfers. The authors say so.
- **Selection on success.** Apart from dark memories, maps are fit and tested on facts both models know.
- **Supervised layer search.** A new model pair needs labelled behaviour data to pick layers.
- **The ceiling is low.** 72.5% of a 56.5% within-model rate means about two swaps in five flip the answer.
- **Shared data, not shared reality.** All 12 are English-evaluated models trained on overlapping web corpora. The result is consistent with the Platonic hypothesis and equally consistent with "they read the same internet".

**The ablation I would want.** Composition with disjoint fitting data *at equal size per hop*, and dark-memory recovery with a second, stronger stored-knowledge probe (for instance a linear probe on B's own hidden states) to split the "other failures" bucket.

**What would change my mind.** I read this as real evidence that factual entity geometry is close to a rigid motion apart. If models trained on disjoint corpora showed the same rotation-only transfer, I would take the strong Platonic reading seriously. If transfer fell to control level, this is a result about shared training data.

## When to reach for this, and when not

Use it as a cheap bridge between frozen models when you can collect paired states, with norm-ratio scaling, and rescale any ridge or MLP output before concluding it is worse. Do not treat it as cross-model KV-cache reuse: that needs every token at many layers, and this moves one vector. For transferring *features* instead, compare [linear feature transfer with model stitching](/blog/paper-reading/ai-interpretability/transferring-linear-features-across-language-models-with-model-stitching) and [the universal geometry of embeddings](/blog/paper-reading/ai-interpretability/harnessing-the-universal-geometry-of-embeddings).

## References

- Cheng, Liu, Sul, Baig, Yau, Ré. *Plato's Key: The Shared Geometry of Language Models*. arXiv:2612.33762, 2026. [https://arxiv.org/abs/2612.33762](https://arxiv.org/abs/2612.33762)
- Code (linked from the paper): [github.com/HazyResearch/platos-key](https://github.com/HazyResearch/platos-key)
- Related: [The Platonic Representation Hypothesis](/blog/paper-reading/ai-interpretability/position-the-platonic-representation-hypothesis)
- Related: [Do I know this entity? Knowledge awareness and hallucinations](/blog/paper-reading/ai-interpretability/do-i-know-this-entity-knowledge-awareness-and-hallucinations-in-language-models)
