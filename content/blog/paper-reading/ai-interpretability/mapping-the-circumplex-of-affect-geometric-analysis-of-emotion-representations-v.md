---
title: "Mapping the Circumplex of Affect: Forcing Emotion Embeddings onto a Circle, and What It Costs"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "A technique-by-technique reading of the ACL 2026 paper that bends language model emotion embeddings onto a psychologist's circle with hyperspherical contrastive learning, and proves why the circle loses to a simplex on fine-grained classification."
tags: ["paper-reading", "representation-geometry", "contrastive-learning", "circumplex-model", "emotion-representations", "hypersphere", "ngpt", "feature-manifolds", "interpretability", "acl-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Mapping the Circumplex of Affect: Geometric Analysis of Emotion Representations via Hyperspherical Contrastive Learning"
  authors: "Yusuke Yamauchi, Akiko Aizawa"
  venue: "ACL 2026 (Long Papers)"
  url: "https://aclanthology.org/2026.acl-long.772/"
---

> [!tldr]
> - **What it does.** The paper takes Russell's circumplex of affect (emotions placed on a circle, similar ones adjacent, opposite ones antipodal) and *imposes* it on language model sentence embeddings, instead of hunting for it after the fact.
> - **How.** A single normalized Transformer block (nGPT) on top of a frozen or fine-tuned backbone keeps every embedding on the unit hypersphere. Three contrastive losses then pull in different directions: SINCERE (all other emotions equally far), SoftCSE (repel distant emotions harder), and the new CircularCSE (regress every pairwise cosine to the cosine of the label angle on the circle).
> - **Headline result.** CircularCSE lifts circumplex alignment (CD-r) from about 0.3 to about 0.75 on mE5 and Qwen3-Embedding-4B, but loses clustering accuracy (V-Measure) to SINCERE: 0.659 versus 0.756 on Qwen3.
> - **Most surprising.** The circle wins when the space is squeezed. Under aggressive PCA it holds its accuracy, and on 39 emotion labels it never trained on, its V-Measure gap to the best SINCERE model shrinks from about 0.1 to about 0.01.
> - **Where it breaks.** The paper's own geometry argument says a ring of E classes can only separate neighbours by a small angle, while a simplex separates every pair by roughly 90 degrees. More labels or more dimensions widens that gap. One margin number in the paper is also internally inconsistent (details below).

![Figure 1 from Yamauchi and Aizawa (2026): (a) a circumplex model of emotion, (b) to (d) PCA of embeddings trained with SINCERE, SoftCSE and CircularCSE on nGPT heads](/imgs/blogs/mapping-the-circumplex-of-affect-geometric-analysis-of-emotion-representations-v-fig1.webp)

The picture above is the whole story at a glance. Panel (a) is the psychologist's circle. Panels (b) and (c) are what standard contrastive training produces: clusters, but no visible order, with the top two principal components explaining 25 and 27 percent of the variance. Panel (d) is what CircularCSE produces: the twelve emotions sit on a ring in the right order, and two principal components explain 99.8 percent of the variance. The rest of this post asks what you pay for that ring.

## The problem

Mechanistic interpretability leans on two working hypotheses. The linear representation hypothesis says concepts live as directions. The superposition hypothesis says many such directions share a space. Both have held up well enough that steering a model by adding a direction now works in practice.

Some concepts refuse to be a single direction, though. [Engels et al. found circular features for days of the week and months](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear), grokking models arrange residues mod p on circles, and [symmetries in language statistics can predict those circles](/blog/paper-reading/ai-interpretability/symmetries-in-language-statistics-shape-the-geometry-of-model-representations). Emotion is an obvious next candidate, because psychology has drawn it as a circle since Russell (1980): valence on one axis, arousal on the other.

Prior work only *looks* for this circle in existing models, using centroid distances or label co-occurrence, which shows broad trends but not the shape of the manifold. The authors flip the question: if you deliberately build the circle in, is it a good representation, and if it is worse at something, why?

## Contributions

1. A 12-emotion **Empirical Circumplex Model (ECM)** built from labels real datasets contain, plus a **Circumplex Distance (CD)** for evaluation.
2. **Hyperspherical heads** (nGPT), so all differences between embeddings are angles.
3. **CircularCSE**, a loss that regresses each pairwise cosine to the cosine of the label angle.
4. A **trade-off result** across six backbones and four datasets, with a **geometric explanation**: SINCERE's optimum is a simplex, CircularCSE's is a 2D ring.

## Method

The pipeline is short. Take a pretrained encoder (mE5, mxbai, Qwen3-Embedding-4B, Llama-Embed-Nemotron-8B) or decoder (Llama-3.2-3B, OLMo-3-7B). Append one Transformer block as a projection head. Pool the head's outputs into a sentence embedding, normalize it, and train the head with one of three contrastive losses. There is no classifier and no cross-entropy: the embeddings are evaluated directly, so whatever geometry the loss creates is what gets measured.

### The target: a 12-point emotion circle

**Problem.** Russell's original circle uses words like "sleepy" and "serene" that no text dataset annotates. You need a circle whose labels you can actually train on.

**Mechanism.** The ECM keeps the circle but substitutes available labels. Twelve emotions sit 30 degrees apart: love at 0, joy at 30, excitement at 60, surprise at 90, anger at 120, fear at 150, disgust at 180, sadness at 210, boredom at 240, calmness at 270, relief at 300 and trust at 330. The authors flag the substitutions themselves: love stands in for "pleased" (and is the opposite of disgust), calmness for "sleepy", trust for "serene" (as the opposite of fear).

![Figure 3 from Yamauchi and Aizawa (2026): the Empirical Circumplex Model with polarity regions and the Circumplex Distance used for evaluation](/imgs/blogs/mapping-the-circumplex-of-affect-geometric-analysis-of-emotion-representations-v-fig2.webp)

The wheel also carries a polarity. Love, joy, excitement, relief and trust are positive. Anger, fear, disgust, sadness and boredom are negative. Surprise and calmness, at the top and bottom, are neutral.

**The evaluation distance.** CD adds a polarity penalty to the step count on the circle:

$$
\mathrm{CD}(y_i, y_j) = C(y_i, y_j) + \mathrm{AngleDistance}(y_i, y_j)
$$

Here $\mathrm{AngleDistance}$ is the number of 30-degree steps between the two labels on the ECM, and $C$ is a polarity constant: 0 for the same polarity, 2 between neutral and positive or negative, and 4 between positive and negative. The paper's worked example is love against sadness: opposite polarities cost 4, and 150 degrees is 5 steps, so CD is 9. Joy against excitement costs 0 plus 1. Love against disgust costs 4 plus 6, the maximum of 10.

**When it fails.** The polarity constant is a design choice, not a measurement. CD is used only for evaluation, never training, which is good hygiene, but it also means CD-r rewards one particular theory of how humans perceive emotion distance.

### Hyperspherical heads with nGPT

**Problem.** In a standard Transformer block, the norm of a vector carries meaning. The MLP can stretch a vector without turning it, so a circle in angle space can be smeared out by differences in length.

**Mechanism.** The baseline "GPT head" is a pre-norm block: $h'_t = h''_t + \mathrm{ATTN}(\mathrm{RMSNorm}(h''_t))$ and then $h_t = h'_t + \mathrm{MLP}(\mathrm{RMSNorm}(h'_t))$, with $h''_t$ the backbone output at token $t$ and $h_t \in \mathbb{R}^d$. The nGPT head replaces both residual additions with a normalized interpolation:

$$
h'_t = \mathrm{Norm}\big((1-\alpha_A)\odot \mathrm{Norm}(h''_t) + \alpha_A \odot \mathrm{Norm}(\mathrm{ATTN}(h''_t))\big)
$$

$\mathrm{Norm}$ is $\ell_2$ normalization, $\alpha_A \in \mathbb{R}^d$ is a learned per-dimension step size, and the MLP sub-block has the same form with $\alpha_M$. Every hidden state lives on the sphere $S^{d-1}$, all weight matrices are renormalized along the embedding dimension at every step, and learned scales replace RMSNorm's affine gains. The sentence embedding is $e = \mathrm{Norm}(\mathrm{Pooling}(h_{1:T}))$, with [CLS] pooling for BERT-like encoders, last-token pooling for decoders and Qwen3-Embedding, and mean pooling for Llama-Embed-Nemotron.

**Why not just normalize the output?** Appendix A argues that residual addition steps off the sphere, so a plain normalized output would need Riemannian optimization. nGPT keeps updates near geodesics by construction and trains as a cheap head on a frozen backbone.

**When it fails.** On decoder-only Llama-3.2-3B, nGPT heads score lower V-Measure than GPT heads for every loss (0.577 versus 0.725 under SINCERE). The authors read this as decoders storing context in vector norms, which normalization throws away.

![Two target geometries: SINCERE spreads 12 classes as a near-orthogonal simplex, CircularCSE places them on a 2D ring 30 degrees apart](/imgs/blogs/mapping-the-circumplex-of-affect-geometric-analysis-of-emotion-representations-v-1.webp)

The sketch above is the contrast the rest of the method builds on. On the left, every class is roughly 90 degrees from every other class, so "joy" is as far from "excitement" as from "disgust". On the right, neighbours sit 30 degrees apart and opposites sit 180 degrees apart. One geometry knows nothing about which emotions are related; the other knows everything and has very little room.

### SINCERE: every negative pushed equally

**Problem.** Supervised contrastive loss (SupCon) accidentally repels samples of the same class from each other inside its denominator. SINCERE fixes that, and it is the maximum-discrimination baseline here.

**Mechanism.** For an anchor $e_i$ in batch $\mathcal{B}$ with in-batch positives $\mathcal{P}$ and negatives $\mathcal{N}$:

$$
\mathcal{L}_{\mathrm{SINCERE}} = \frac{1}{B}\sum_{i\in\mathcal{B}} \frac{-1}{|\mathcal{P}|}\sum_{j\in\mathcal{P}} \log \frac{\exp(e_i^\top e_j/\tau)}{\exp(e_i^\top e_j/\tau) + \sum_{k\in\mathcal{N}} \exp(e_i^\top e_k/\tau)}
$$

$B$ is the batch size, $\tau$ the temperature (0.05 here), and each $e$ is a unit vector so $e_i^\top e_j$ is a cosine. The denominator contains only one positive at a time plus the negatives, which is the SupCon fix.

**Where it lands.** Appendix I shows that if each class collapses to a prototype and classes are balanced, the loss is minimized when the prototypes form a regular simplex: they sum to zero and every pair has cosine $-1/(E-1)$. The argument is two lines of algebra plus Jensen. Since $\lVert \sum_i e_i \rVert^2 = E + \sum_{i\ne k} e_i^\top e_k \ge 0$, the mean off-diagonal cosine is at least $-1/(E-1)$, and convexity of the exponential makes equal cosines optimal. For $E = 12$ that cosine is $-1/11 \approx -0.091$, an angle of about 95.2 degrees (author-computed). In practice, the paper says, training settles near cosine 0, which is 90 degrees.

**When it fails.** It is blind to the circle. The loss treats "joy versus excitement" exactly like "joy versus disgust", which is why its CD-r is low.

### SoftCSE: repel by distance on the circle

**Problem.** You want SINCERE's discrimination, but with some memory of which emotions are neighbours.

**Analogy.** A bouncer who gently moves a guest's friends aside and shoves strangers out the door.

**Mechanism.** SoftCSE reweights each negative in the denominator:

$$
Z_i = \exp(e_i^\top e_j/\tau) + \sum_{k\in\mathcal{N}} w_{ik}\exp(e_i^\top e_k/\tau), \qquad w_{ik} = \frac{1-\cos(\Delta\theta_{ik})}{\frac{1}{|\mathcal{N}|}\sum_{k'\in\mathcal{N}}\big(1-\cos(\Delta\theta_{ik'})\big)}
$$

$\Delta\theta_{ik}$ is the angle between the two labels on the ECM, and the denominator rescales so the weights average to 1, matching SINCERE's total repulsion. The original SoftCSE computed similarities with a frozen encoder during training; the authors replace that with fixed ECM angles, which removes the extra inference and the dependence on another model.

**Worked example (author-computed).** Take anchor "love" and suppose each of the other eleven labels appears once among the negatives. The values of ${1} - \cos$ for step distances 1 to 6 are 0.134, 0.5, 1, 1.5, 1.866 and 2. They sum to 12 over the eleven labels, a mean of about 1.09. Dividing gives the weights in the chart below.

![SoftCSE weights for anchor love: joy and trust about 0.12, disgust about 1.83, SINCERE flat at 1](/imgs/blogs/mapping-the-circumplex-of-affect-geometric-analysis-of-emotion-representations-v-3.webp)

Joy and trust, one step away, get a weight of about 0.12: they are barely pushed. Disgust, directly opposite, gets about 1.83. SINCERE would put every bar at 1.

**When it fails.** The weights only scale how hard negatives push; they never say where a class should end up. The structure that emerges is a softened simplex, not a circle.

### CircularCSE: regress cosines to the circle

**Problem.** If you believe the circle, say so directly: tell the loss what every pairwise cosine should be.

**Mechanism.** CircularCSE drops the softmax entirely and fits pairwise cosines by squared error:

$$
\mathcal{L}_{\mathrm{CircularCSE}} = \frac{1}{B(B-1)}\sum_{i\ne j} \ell_{ij}, \qquad
\ell_{ij} = \begin{cases} \big[\max\big(0, \lvert e_i^\top e_j - \cos\Delta\theta_{ij}\rvert - m\big)\big]^2 & y_i = y_j \\ \big(e_i^\top e_j - \cos\Delta\theta_{ij}\big)^2 & \text{otherwise} \end{cases}
$$

For a same-label pair $\Delta\theta = 0$, so the target cosine is 1, softened by a tolerance margin $m$. For different labels the target is $\cos\Delta\theta_{ij}$: 0.87 for neighbours, 0 for a quarter turn, $-1$ for opposites.

![The CircularCSE target matrix: cos of the angle difference between the 12 ECM labels, a rank-2 pattern](/imgs/blogs/mapping-the-circumplex-of-affect-geometric-analysis-of-emotion-representations-v-2.webp)

**Why it produces a flat ring (author's observation).** The target matrix above has entries $\cos(\theta_a - \theta_b) = \cos\theta_a\cos\theta_b + \sin\theta_a\sin\theta_b$. That is the Gram matrix of the 2D vectors $(\cos\theta, \sin\theta)$, so it has rank 2. A perfect fit therefore lives in a plane, which is exactly why panel (d) of Figure 1 has two principal components explaining 99.8 percent of the variance. The paper states the 2D conclusion; the rank-2 framing is mine.

A minimal version of the loss:

```python
import torch

def circular_cse(e, y, theta, m=0.0):
    # e: (B, d) unit embeddings; y: (B,) labels; theta: (E,) label angles in radians
    sim = e @ e.T                                   # (B, B) cosines
    target = torch.cos(theta[y][:, None] - theta[y][None, :])
    diff = sim - target
    same = (y[:, None] == y[None, :])
    loss = torch.where(same, torch.clamp(diff.abs() - m, min=0) ** 2, diff ** 2)
    off_diag = ~torch.eye(len(y), dtype=torch.bool, device=e.device)
    return loss[off_diag].mean()
```

**When it fails.** The ring is the whole representation. All the room the hypersphere offers in $d$ dimensions, 1024 for mE5 and up to 4096 for the larger backbones, collapses into one plane. And the paper trains with $m = 0$, which asks every same-class pair to have cosine exactly 1. Appendix D reports that varying $m$ barely matters, because with roughly 120 samples per batch and 12 classes, only 540 of about 7140 pairs are positive (7.5 percent), so negatives dominate the gradient.

### Measuring both sides of the trade

Two numbers frame every result:

- **V-Measure** for discrimination. Cluster the test set with spherical k-means ($k$ equal to the number of labels, 10 restarts, keep the lowest inertia), then score the clusters against the gold labels.
- **CD-r** for psychological alignment: the Pearson correlation between $\mathrm{CD}(y_i, y_j)$ and ${1} - \mathrm{AvgCosSim}(y_i, y_j)$ over label pairs, where the average cosine is taken over every test pair drawn from the two classes.

$$
\mathrm{CD\text{-}r} = \mathrm{Pearson}\Big(\mathrm{CD}(y_i,y_j),\; 1 - \frac{1}{N_i N_j}\sum_{k=1}^{N_i}\sum_{l=1}^{N_j} e_k^\top e_l\Big)
$$

$N_i$ and $N_j$ count the test samples with each label. A high CD-r means "embedding distance tracks the psychologist's distance".

## Experiments and results

**Setup.** Three real datasets (Emolit from Project Gutenberg, Empathetic Dialogue, SuperEmotion) and one synthetic one (PersonaGen, generated by seven LLMs from persona prompts). Each uses 500 training texts per label (450 for SuperEmotion) and 100 test texts per label, filtered to labels matching the ECM. Heads train for 15 epochs at learning rate 5e-5 and batch 128. BERT-like encoders are fully fine-tuned; LLM backbones stay frozen and only the head trains.

The averages across datasets (paper's Table 1):

| Loss | Head | mE5 V | mE5 CD-r | Qwen3-Emb-4B V | Qwen3-Emb-4B CD-r | Llama-3.2-3B V | Llama-3.2-3B CD-r |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pretrained | none | 0.342 | 0.574 | 0.495 | 0.522 | 0.094 | 0.217 |
| SINCERE | GPT | **0.760** | 0.317 | **0.756** | 0.305 | **0.725** | 0.358 |
| SINCERE | nGPT | 0.744 | 0.221 | 0.739 | 0.545 | 0.577 | 0.425 |
| SoftCSE | GPT | 0.755 | 0.477 | 0.751 | 0.552 | 0.710 | 0.548 |
| SoftCSE | nGPT | 0.753 | 0.499 | 0.723 | 0.708 | 0.516 | **0.728** |
| CircularCSE | GPT | 0.717 | 0.757 | 0.643 | 0.747 | 0.579 | **0.728** |
| CircularCSE | nGPT | 0.720 | **0.764** | 0.659 | **0.753** | 0.382 | 0.708 |

Three things stand out. First, the trade-off is real and monotone in the loss: discrimination falls and alignment rises as you move from SINCERE to SoftCSE to CircularCSE. Second, SINCERE does not merely ignore the circle, it actively erases it. Pretrained mE5 already has a CD-r of 0.574, and SINCERE training drops it to 0.317 (GPT head) or 0.221 (nGPT head). Third, the decoder is the odd one out: on Llama-3.2-3B, CircularCSE-nGPT has the lowest V-Measure in the table and is not even the most aligned.

![Figure 4 from Yamauchi and Aizawa (2026): average cosine similarity between emotion label pairs for mE5 under each training objective](/imgs/blogs/mapping-the-circumplex-of-affect-geometric-analysis-of-emotion-representations-v-fig3.webp)

The heatmaps show the mechanism. The pretrained model is anisotropic: everything is similar to everything. SINCERE drives off-diagonal similarity toward zero. SoftCSE leaves a faint band near the diagonal. CircularCSE reproduces the banded target pattern, positive near the diagonal and negative at the antipodes.

The same pattern holds on the French, Italian and Dutch subsets of Emolit (Appendix F) and across decoder scale. On Qwen3-14B, the largest model tested, SINCERE-GPT reaches V-Measure 0.694 against CircularCSE-GPT's 0.542, while CD-r goes the other way, 0.306 against 0.757 (Appendix G).

**What's load-bearing and might not transfer.** Single-label clustering, a fixed 12-slot circle, balanced classes, 500 texts per label, a one-block head and frozen LLM backbones. A full fine-tune or a richer downstream task could move both numbers.

## Why the circle loses: margins on a ring versus a simplex

The authors' explanation is geometric, and it is the most useful idea in the paper.

**Intuition.** Clustering needs every class to have elbow room. A simplex gives every class equal room from every other class. A ring gives each class room only toward the two directions along the circle, and that room shrinks as you add classes, because they all have to share the same 360 degrees.

**The numbers.** SINCERE's ideal pairwise angle is $\arccos(-1/(E-1))$, which tends to 90 degrees. CircularCSE's nearest-neighbour angle is ${360}/E$ degrees. The chart below plots both (author-computed from those formulas).

![Angular separation versus number of labels: the simplex stays near 90 degrees while the ring falls as 360 over E; they meet at E equals 3](/imgs/blogs/mapping-the-circumplex-of-affect-geometric-analysis-of-emotion-representations-v-4.webp)

The curves meet at $E = 3$, where a simplex is an equilateral triangle and therefore already a circle. Past that they split fast. At $E = 12$, SINCERE gives about 95 degrees between any two classes and the ring gives 30 degrees between neighbours. This is the paper's "the margins coincide only in two dimensions" claim, made concrete.

**An inconsistency in the paper.** Section 5.1 writes the ring's boundary margin as "at most $\pi/E$" and then says that for a 12-class problem the maximum margin is 30 degrees. But $\pi/12$ is 15 degrees; 30 degrees is ${2}\pi/E$, the centre-to-centre angle. If "margin" means half the gap to the nearest neighbour, the 15 degrees is right and the 30 is the class spacing. Either reading supports the conclusion; it is the number and the formula that disagree. To keep comparisons apples to apples, I compare centre-to-centre angles for both losses in the chart.

**Prediction, then test.** If the ring's weakness is lack of room, then taking room away from SINCERE should hurt it more than it hurts the ring. That is exactly the robustness experiment.

![Figure 5 from Yamauchi and Aizawa (2026): mE5 V-Measure under (a) PCA dimensionality reduction and (b) a varying number of emotion labels](/imgs/blogs/mapping-the-circumplex-of-affect-geometric-analysis-of-emotion-representations-v-fig4.webp)

Panel (a) reduces each mE5 head's embeddings with PCA before clustering. CircularCSE barely moves down to very low dimension, because its information was always in a plane. SINCERE and SoftCSE are stronger at full dimension and degrade more as dimensions are removed. Panel (b) varies the number of labels on Emolit: with few labels the three losses are comparable, and as labels are added CircularCSE falls behind. Both panels match the geometry argument, and Appendix H shows the same shape for Qwen3-Embedding-4B and Llama-3.2-3B.

## Inside the head: norms versus angles

Section 5.2 opens the head up. The authors take intermediate states from the Qwen3-Embedding-4B head and project them with multidimensional scaling (MDS), which preserves global pairwise distances better than PCA.

In the GPT head, the MLP output dominates: it amplifies norm differences, and clusters stretch into straight lines radiating from the centre. That spread hurts distance-based clustering, since the far end of one cluster can sit closer to a neighbour than to its own centre. In the nGPT head, norm is gone and clusters become curved, non-linear shapes. The broader point: two models with similar V-Measure and CD-r can have very different internal geometry.

## Generalization to unseen emotions

The most interesting result is in the discussion. Train on the 12-class ECM, then embed all 39 Emolit labels, including 27 never seen in training (nostalgia, envy, gratitude, curiosity and so on).

![Figure 7 from Yamauchi and Aizawa (2026): MDS of all 39 Emolit emotion labels for Qwen3-Embedding-4B trained on the 12-class ECM, SINCERE on the left and CircularCSE-nGPT on the right](/imgs/blogs/mapping-the-circumplex-of-affect-geometric-analysis-of-emotion-representations-v-fig5.webp)

The SINCERE model folds unseen labels into a two-pole positive versus negative layout. CircularCSE-nGPT keeps its ring and drops the new labels in plausible spots. On the full label set, the V-Measure gap shrinks from about 0.1 to 0.014 (0.448 against 0.434). That is the strongest evidence that a human-shaped prior helps outside the training distribution.

Two side observations: "Neutral" lands near calmness and relief rather than at Russell's centre, and the region around "boredom" is sparse, exposing how rarely low-arousal emotions are labelled in text.

**A labelling mismatch.** The prose says the left panel is SINCERE-nGPT, but the panel title in the figure reads SINCERE-GPT. The comparison is still informative, but it pits a GPT head against an nGPT head, so part of the difference could be the head rather than the loss.

## Critique

**What's genuinely strong.**

- It turns a vague question into a controlled experiment by building the geometry in and measuring what changes.
- The trade-off holds across six backbones, four datasets, three extra languages and three decoder sizes.
- The explanation is falsifiable, and the robustness experiment tests it.

**What's weak or under-supported.**

- **CD-r is partly circular.** CircularCSE is trained to make cosine track label angle, and CD is mostly label angle plus a polarity constant. A high CD-r is close to a training-set fit, not independent evidence of psychological validity. The authors acknowledge that CD-r does not track downstream performance.
- **The theory is about prototypes; the data is not.** The simplex proof assumes each class collapses to a point. Real clusters have spread, and the paper concedes that SINCERE in practice reaches orthogonality, not the simplex.
- **The ring is forced to be flat.** A circle on a sphere could sit in a 2D plane while other dimensions carry within-class nuance (intensity, context). With $m = 0$, nothing invites that. A hybrid that fits the circle in a 2D subspace and runs SINCERE in the orthogonal complement is the obvious missing baseline.
- **Single-label simplification.** Bittersweet and calm anger are real; the ring represents mixtures only as midpoints.

**Missing ablations.** CircularCSE on three axes (valence, arousal, dominance) to test whether more room recovers discrimination, and a linear probe to separate "less clusterable" from "less linearly decodable".

**What would change my mind.** If a hybrid head (circle in a 2D subspace, simplex in the rest) matched SINCERE's V-Measure while keeping CircularCSE's CD-r, the "unavoidable structural dilemma" would turn out to be an artifact of forcing the whole embedding into one plane. Conversely, if CircularCSE's unseen-label advantage disappeared when both models used the same nGPT head, I would discount the generalization claim.

## What I'd build with this

These are my extrapolations, not the paper's claims.

- **A circumplex probe for interpretability.** Instead of training the representation, fit only a 2D linear map from a model's residual stream to the ECM ring with the CircularCSE loss. A good fit would be a cheap, quantitative test for circular emotion structure inside a large model, the same way [hierarchy-aware probes test for simplices and orthogonal subspaces](/blog/paper-reading/ai-interpretability/the-geometry-of-categorical-and-hierarchical-concepts-in-large-language-models).
- **Steering by angle.** If emotion lives on a ring, an edit could rotate along it (joy toward calmness) rather than add a direction. The paper explicitly names generation and steering as future work.
- **A label audit tool.** The sparse "boredom" region suggests a practical use: embed a dataset's texts with a circle-trained head and flag empty arcs as under-represented emotions before training a classifier.

## References

- Yamauchi, Y. and Aizawa, A. (2026). *Mapping the Circumplex of Affect: Geometric Analysis of Emotion Representations via Hyperspherical Contrastive Learning.* ACL 2026, Long Papers, pages 16981 to 17004. [https://aclanthology.org/2026.acl-long.772/](https://aclanthology.org/2026.acl-long.772/) (PDF: [https://aclanthology.org/2026.acl-long.772.pdf](https://aclanthology.org/2026.acl-long.772.pdf)). This post was written from the ACL Anthology PDF.
- Code: [https://github.com/yama11235/EmpiricalCircumplexModel](https://github.com/yama11235/EmpiricalCircumplexModel)
- Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology*, 39(6).
- Loshchilov, I. et al. (2025). nGPT: Normalized Transformer with representation learning on the hypersphere. ICLR 2025.
- Feeney, P. and Hughes, M. C. (2023). SINCERE: Supervised information noise-contrastive estimation revisited. arXiv:2309.14277.
- Related posts on this blog: [Not all language model features are one-dimensionally linear](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear), [Symmetries in language statistics shape the geometry of model representations](/blog/paper-reading/ai-interpretability/symmetries-in-language-statistics-shape-the-geometry-of-model-representations), [The geometry of categorical and hierarchical concepts in LLMs](/blog/paper-reading/ai-interpretability/the-geometry-of-categorical-and-hierarchical-concepts-in-large-language-models).
