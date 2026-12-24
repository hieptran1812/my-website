---
title: "Bilinear Representation Mitigates the Reversal Curse: Why Some Models Can Read a Fact Backwards and Edit It Consistently"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "A close reading of the ICLR 2026 paper showing that transformers trained on a family knowledge graph can learn relation matrices whose transposes and products behave like inverse and composed relations, and that this geometry predicts whether a single fact edit propagates to its logical consequences."
tags: ["paper-reading", "reversal-curse", "bilinear-probe", "rescal", "model-editing", "representation-geometry", "knowledge-graph", "probing", "interpretability", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Bilinear representation mitigates reversal curse and enables consistent model editing"
  authors: "Dong-Kyum Kim, Minsung Kim, Jea Kwon, Nakyeong Yang, Meeyoung Cha"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2509.21993"
---

> [!tldr]
> **The claim.** The reversal curse (a model that learned "A's husband is B" cannot say "B's wife is A") is not baked into the transformer. Small GPT-NeoX models trained from scratch on a synthetic family graph sometimes learn a **bilinear** code for relations, where a fact scores as $s^\top M_r o$, and those models answer withheld reverse facts almost perfectly.
>
> **Why it matters.** In the models that have this code, the relation matrices obey algebra: $M_{\text{husband}}^\top$ behaves like *wife*, and a product of two matrices behaves like the composed relation. The same models are the ones where editing one fact correctly drags its reverse and its family-tree consequences along. Across models, peak bilinear probe accuracy predicts peak edit generalization with $R^2 = 0.939$.
>
> **The surprise.** Weight decay is the switch. Below a weight decay of 1.0 every model stays cursed; above it, seeds split into cursed and uncursed, with nothing else changed.
>
> **Where it fails.** Everything is a 206M-parameter model on a clean, closed-world dataset of eight relations. Whether pretrained LLMs encode any fact this way is untested, and the editing link is a correlation between two groups of models, not an intervention.

I read the arXiv v3 PDF (2 March 2026), which carries the ICLR 2026 header. Version 1 said "fixes" where the final title says "mitigates"; the softer verb is the honest one.

## The question the paper asks

The reversal curse (Berglund et al., 2024): train on "A is B" and the model fails on "B is A". The usual explanation blames the objective: autoregressive models learn $P(B \mid A)$ when A precedes B, and nothing teaches $P(A \mid B)$. The usual fixes reverse the training text or change the objective.

Model editing inherits the disease. ROME and MEMIT can overwrite "A's husband is B" with B', yet the edited model still names the old wife for B. Co-editing both directions by hand does not scale to every consequence of a fact.

This paper asks a different question. Instead of "what objective causes the curse?", it asks "what *internal representation* would make the curse disappear, and does a model that has it also edit consistently?" The answer it proposes is a specific algebraic shape: relations encoded as matrices that mediate a bilinear interaction between a subject vector and an object vector.

## Three ways a model could store a relation

![Figure 1 from Kim et al. (2026): three relational embedding structures, (a) linear relational embedding mapping a subject to an object, (b) translational embedding adding a relation vector, (c) bilinear embedding with a relation matrix mediating subject and object](/imgs/blogs/bilinear-representation-mitigates-reversal-curse-and-enables-consistent-model-ed-fig1.webp)

**The problem each one solves.** All three try to answer: given the hidden vector for a subject and the hidden vector for a candidate object, how does the network decide whether relation $r$ holds?

**An analogy.** A linear map is a machine that takes your name and prints one partner. A translation is "everyone's partner lives three doors down." A bilinear form is a compatibility test: hold up two people and a relation, and it says how well they fit.

**The mechanisms, in the paper's notation.** Let $s_l, o_l \in \mathbb{R}^d$ be the hidden states at layer $l$ at the last token of the subject and object names, with $d = 896$.

- **Linear relational embedding** (Hernandez et al., 2024): $o_L \approx W_r s_l + b_r$, mapping the layer-$l$ subject to the final-layer state right before the object token.
- **Translational** (Merullo et al., 2024): $s_l + v_r \approx o_l$, one offset vector per relation.
- **Bilinear** (RESCAL, Nickel et al., 2011): a score $f_r(s_l, o_l) = s_l^\top M_r o_l$ with one matrix $M_r \in \mathbb{R}^{d \times d}$ per relation.

**Why the bilinear form is algebraically richer.** The identity that does all the work is the transpose of a scalar:

$$
s^\top M_r\, o \;=\; \left(s^\top M_r\, o\right)^\top \;=\; o^\top M_r^\top\, s .
$$

If $M_r$ scores "$o$ is the $r$ of $s$", then $M_r^\top$ scores the same pair with roles swapped. The inverse relation is free. Composition is equally natural: if $s^\top M_{r_1} x$ is high exactly when $x$ is the $r_1$ of $s$, then chaining through $x$ gives $s^\top M_{r_1} M_{r_2} o$. A translation can only invert by negating ($v_{r^{-1}} = -v_r$), and a single offset cannot send one parent to two different sons. A linear map sends each subject to one predicted point, so it has the same one-to-many problem. That last argument is my gloss, not the paper's, but it explains the per-relation results we meet later.

## A tiny worked example of the bilinear score

Numbers make the geometry concrete. Take $d = 2$ and let $M_{\text{husband}}$ be a 90 degree rotation:

$$
M_{\text{husband}} = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}, \qquad s_A = \begin{pmatrix} 1 \\ 0 \end{pmatrix}.
$$

Rewrite the score as a dot product, $f(s, o) = (M^\top s) \cdot o$. The query vector is $q = M^\top s_A = (0, -1)$. Now score three candidate objects from A's family (all values below are author-computed for illustration):

| Candidate | Vector $o$ | Score $q \cdot o$ |
| --- | --- | --- |
| B | $(0, -1)$ | 1.0 |
| C | $(-1, 0)$ | 0.0 |
| D | $(0.6, 0.8)$ | -0.8 |

B wins: "A's husband is B". Now the reverse with no new parameters: $s_B^\top M_{\text{husband}}^\top s_A = s_A^\top M_{\text{husband}}\, s_B$, again 1.0. The wife relation was never stored; it falls out of the transpose.

![Geometric sketch of the bilinear score: the subject vector s is rotated by M transposed into a query q, and the candidate object aligned with q scores highest](/imgs/blogs/bilinear-representation-mitigates-reversal-curse-and-enables-consistent-model-ed-1.webp)

**When it fails.** The trick needs the same entity to have a stable vector on either side of the relation. If "B as subject" and "B as object" live in unrelated directions, the transpose maps nowhere useful, which is exactly what the reversal curse looks like.

## The synthetic family world

To control everything, the authors build their own knowledge. Each family has 10 members who share a family name ("[Middle Name] [Last Name]"), and facts are plain sentences like "Emily Scott Wall husband Julian Scott Wall", meaning Emily's husband is Julian. There are eight relations: husband, wife, father, mother, son, daughter, brother, sister. Each family yields 36 facts.

The eight relations form a small closed system with inverses (husband and wife) and compositions (the husband of someone's mother is their father), so a missing fact can be inferred from seen ones.

The training split is the clever part:

- **Group 1 (500 families):** all 36 facts per family.
- **Group 2 (500 families):** only 24 facts per family. Every father and mother fact is withheld.
- **Test set:** the 12 withheld father/mother facts of each Group 2 family, which comes to 6,000 test facts (author-computed: 500 times 12).

A Group 2 father fact can be reconstructed two ways. By reversal: "B's son is C" implies "C's father is B". By composition: "A's husband is B" plus "A's son is C" also implies it. Group 1 shows the model what father and mother look like in families where they are visible, so the pattern exists in the data. The question is whether the model learns it.

![Stacked bar comparison of the training split: Group 1 families contribute all 36 facts, Group 2 families contribute 24 seen facts while their 12 father and mother facts are withheld as the test set](/imgs/blogs/bilinear-representation-mitigates-reversal-curse-and-enables-consistent-model-ed-3.webp)

Each family's sentences are shuffled into 1,000 permutations (about 318M tokens per epoch). The model is GPT-NeoX with 12 layers, hidden size 896, 16 heads and roughly 206M parameters, trained from scratch for 20 epochs with AdamW at learning rate ${3 \times 10^{-4}}$ on 4 A100s.

## Experiment 1: weight decay flips the curse

The authors sweep weight decay over nine values from 0 to 6, with three seeds each, for 27 models. Every model reaches 100% training accuracy. The only question is generalization.

![Figure 2 from Kim et al. (2026): left, the synthetic family knowledge graph with relation types; right, test accuracy on unseen mother and father facts as a function of weight decay across three seeds](/imgs/blogs/bilinear-representation-mitigates-reversal-curse-and-enables-consistent-model-ed-fig2.webp)

The pattern in the right panel is the paper's opening hook:

- **Weight decay below 1.0:** every model is cursed. Reading off the plot, test accuracy sits near 0.2.
- **Weight decay 1.0 and above:** outcomes split by seed. Some models stay cursed; others reach near-perfect accuracy on facts they never saw. At the high end of the sweep most points sit near 0.95 to 1.0, with a few stragglers around 0.35.

The paper picks two representative groups for the rest of the analysis: "Reversal Cursed" models (reverse accuracy below 40%, plotted in blue) and "Not Reversal Cursed" models (above 98%, plotted in orange).

**Why weight decay?** The paper's framing: an under-constrained objective lets the model memorize each sentence separately, while weight decay makes a shared relational structure cheaper than 30,000 separate associations (author-computed: 500 times 36 plus 500 times 24). The mechanism is not tested directly. (The panel's linear fit, $R^2 = 0.816$, is an odd summary of a visibly bimodal outcome.)

## Experiment 2: which probe explains the hidden states?

Now the central question: what shape is the knowledge inside an uncursed model? The authors extract $s_l$ and $o_l$ for each fact and fit all three probes per layer and per relation. Probes are fitted on facts from 125 Group 1 families (1,250 entities) and evaluated on 125 different Group 1 families. That second set shares no entities with the first, so a probe cannot win by memorizing entity vectors.

### Fitting the linear and translational probes

$W_r$ is the averaged Jacobian of the final state with respect to the subject state, scaled by a factor $\beta$ swept from 1.0 to 5.0:

$$
W_r = \frac{\beta}{n} \sum_{i=1}^{n} J_r^{(i)}, \qquad J_r = \frac{\partial o_L}{\partial s_l}, \qquad b_r = \frac{1}{n} \sum_{i=1}^{n} \left( o_L^{(i)} - J_r^{(i)} s_l^{(i)} \right).
$$

Here $n = 10$ examples per relation, chosen from a sweep over 10, 100 and 500. The translational probe is simpler still: $v_r$ is the mean displacement $o_l - s_l$ across the training facts for relation $r$.

### Fitting the bilinear probe with ridge RESCAL

The bilinear probe needs a matrix per relation. Stack the training entity vectors as rows of $A \in \mathbb{R}^{n \times d}$, with $n = 1{,}250$ entities, and let $X_r \in \{0, 1\}^{n \times n}$ be the adjacency matrix of relation $r$: entry $(i, j)$ is 1 when "entity $j$ is the $r$ of entity $i$" is a true fact. The probe minimizes a ridge-regularized reconstruction loss:

$$
L(M_r) = \frac{1}{2} \left\lVert X_r - A M_r A^\top \right\rVert_F^2 + \frac{\lambda_R}{2} \left\lVert M_r \right\rVert_F^2 .
$$

Every symbol: $A M_r A^\top$ is the $n \times n$ matrix of all pairwise scores $s_i^\top M_r s_j$; $\lVert \cdot \rVert_F$ is the Frobenius norm (square root of the sum of squared entries); $\lambda_R$ is swept from ${10^{-3}}$ to ${10^{-1}}$.

Setting the gradient to zero gives a Sylvester equation, $A^\top A M_r A^\top A + \lambda_R M_r = A^\top X_r A$. Solved naively through vectorization, the system matrix is $d^2 \times d^2$. With $d = 896$, $d^2 = 802{,}816$, so the matrix would have about ${6.4 \times 10^{11}}$ entries, roughly 2.6 TB in float32 (author-computed). The appendix sidesteps this with an SVD $A = U S V^\top$, which diagonalizes the problem:

$$
M_r = V \left( P \odot \left( U^\top X_r U \right) \right) V^\top, \qquad P_{ij} = \frac{s_i s_j}{s_i^2 s_j^2 + \lambda_R},
$$

where $s_i$ here are singular values and $\odot$ is elementwise product. Each entry of the rotated problem is solved independently, a ridge shrinkage per pair of singular directions. Directions with tiny singular values get damped toward zero, which is exactly what a ridge should do.

### What the probes found

![Figure 3 from Kim et al. (2026): layer-wise accuracy of linear relational embedding, translational and bilinear probes for Reversal Cursed models in blue and Not Reversal Cursed models in orange, averaged across relations](/imgs/blogs/bilinear-representation-mitigates-reversal-curse-and-enables-consistent-model-ed-fig3.webp)

The paper's chance baseline is 1/3. Within a family, every relation has three candidates (for example three husbands), so a probe that recognizes the family name and the relation but ignores which subject it is would be right one time in three.

The result is stark:

- In uncursed models, **bilinear probe accuracy rises sharply in layers 6 to 9 and peaks above 95%**.
- In the same models, linear and translational probes hover near or below the 1/3 line.
- In cursed models, all three probes stay low at every layer.

Per relation, translation works only for husband and wife, the one-to-one pair where $v_{\text{wife}} = -v_{\text{husband}}$ can hold. Some cursed models show isolated linear structure; only uncursed models show high bilinear accuracy on all eight relations.

## Experiment 3: do the matrices obey algebra?

A probe with 802,816 parameters per relation could fit each relation as an unrelated pattern. The real test is whether separately fitted matrices relate to each other the way the relations do.

![Heatmap grids for a four-person family: the husband adjacency matrix and the wife matrix, which is its transpose, mirrored across the dashed diagonal](/imgs/blogs/bilinear-representation-mitigates-reversal-curse-and-enables-consistent-model-ed-2.webp)

**Two tests, no refitting.** The authors reuse the matrices from Experiment 2 and score pairs with the same protocol:

1. **Transpose (inversion):** use $M_{\text{husband}}^\top$ as if it were the wife probe, and similarly wife to husband, sister to brother, brother to sister.
2. **Composition:** use a product of two matrices as a probe for the composed relation: husband with mother for father, wife with father for mother, sister with son for daughter, brother with daughter for son.

**A worked example with one-hot vectors.** Take a three-person family: father F, mother Ma, child K. Give each a one-hot vector, so the best bilinear matrix for each relation is just its adjacency matrix. "K's mother is Ma" sets entry $(K, Ma)$ of $M_{\text{mother}}$ to 1. "Ma's husband is F" sets entry $(Ma, F)$ of $M_{\text{husband}}$ to 1. Then

$$
\left(M_{\text{mother}} M_{\text{husband}}\right)_{K F} = \sum_{x} \left(M_{\text{mother}}\right)_{K x} \left(M_{\text{husband}}\right)_{x F} = 1 \cdot 1 = 1,
$$

so the product says "K's father is F", a fact neither matrix contains. And $(M_{\text{husband}}^\top)_{F, Ma} = 1$ says "F's wife is Ma". With dense 896-dimensional vectors the same algebra holds only approximately, and that approximation is what Figure 4 measures.

![Figure 4 from Kim et al. (2026): composition accuracy using products of bilinear matrices (top row) and transpose accuracy using transposed matrices (bottom row) across layers, for both model groups](/imgs/blogs/bilinear-representation-mitigates-reversal-curse-and-enables-consistent-model-ed-fig4.webp)

**Result.** Uncursed models score high on both tests, with peaks in the same layers 6 to 9 where the bilinear probe is strongest. Cursed models are low everywhere. The relation matrices are not just predictive; they compose and invert.

**A notation wrinkle.** The paper writes the composition as $M_{r_2} M_{r_1}$, for instance $M_{\text{husband}} M_{\text{mother}}$ for father. If you take the score $s^\top M o$ literally, as in my one-hot example, chaining "mother of $s$" and then "husband of that person" gives $M_{\text{mother}} M_{\text{husband}}$, the reverse order. The paper's order matches the function-composition convention $r_2 \circ r_1$. Matrix products do not commute, so it matters which order was actually multiplied. The text does not say, and the released results do not let a reader check. I assume the implementation used whichever order matches its own convention, but it is a real ambiguity in the write-up.

## Experiment 4: editing one fact and watching what follows

This is where the paper connects geometry to something practitioners care about. The setup:

- Pick a fact (A, husband, B) from a Group 1 family and change it to (A, husband, B'), where B' is another member of the same family.
- Edit by plain fine-tuning: update only the MLP output weights of one layer, Adam at learning rate ${4 \times 10^{-4}}$, stop when the loss drops below 0.2 (capped at 50 steps).
- Repeat for each of the 12 layers and for 50 different facts per model.

Three metrics follow. **Edit success** checks (A, husband, B'). **Logical generalization** averages over the entailed facts: (B', wife, A), (C or D, father, B'), and (B', son or daughter, C or D), where C and D are A's children. **Locality** checks that unrelated facts, such as (C, brother, D), are unchanged.

![Before and after panels: after editing A's husband from B to B', the reversal-cursed model updates only the edited fact, while the bilinear model also updates the reverse wife fact and the children's father facts](/imgs/blogs/bilinear-representation-mitigates-reversal-curse-and-enables-consistent-model-ed-4.webp)

![Figure 5 from Kim et al. (2026): (a) the editing task, (b) edit success, logical generalization and locality across edited layers, (c) correlation between peak bilinear probe accuracy and peak logical generalization with R squared 0.939, (d) layer-wise bilinear probe accuracy versus logical generalization](/imgs/blogs/bilinear-representation-mitigates-reversal-curse-and-enables-consistent-model-ed-fig5.webp)

**What the curves show.** Both groups reach essentially 100% edit success. You can always force the one sentence you trained on. The split is in what follows:

- **Logical generalization:** reading off panel (b), uncursed models reach roughly 0.86 when editing early layers and fall toward 0.5 to 0.6 at later layers. Cursed models stay around 0.2 to 0.3 at every layer.
- **Locality:** uncursed models also preserve unrelated facts better, roughly 0.8 to 0.95 against 0.55 to 0.8.
- **Correlation:** across models, best bilinear probe accuracy versus best logical generalization gives $R^2 = 0.939$.

The correlation turns "two groups differ" into a dose-response claim: the more bilinear the code, the better edits propagate.

**The layer mismatch.** In uncursed models, edits generalize best when applied to **layers 1 to 4**, but the bilinear structure is strongest in **layers 6 to 9**. The authors' reading is that you should intervene where the entity representation is being *built*, so the change flows into the structured layers downstream, rather than patch the layers where the structure is already consumed.

## What the evidence supports, as a table

| Experiment | Setup | Headline result | Source |
| --- | --- | --- | --- |
| 1. Training | 27 models: 9 weight decays, 3 seeds | 100% train accuracy for all; weight decay below 1.0 always cursed; above it seeds split | Fig. 2, Fig. 6 |
| 2. Probing | 3 probes, 12 layers, held-out families | Bilinear above 95% at layers 6 to 9 in uncursed models; linear and translational near 1/3 | Fig. 3, Figs. 8 to 10 |
| 3. Algebra | Transpose and product of probed matrices | High composition and inversion accuracy in the same layers, uncursed only | Fig. 4 |
| 4. Editing | 50 edits per model, per-layer MLP fine-tuning | Edit success about 1.0 for both groups; generalization high only for uncursed; $R^2 = 0.939$ | Fig. 5, Fig. 11 |

**What is load-bearing and might not transfer.** The world is closed and typed, so every family has the same shape. Names share a family suffix, a clean grouping signal. And each family document is seen 20,000 times (author-computed: 1,000 permutations times 20 epochs), far more than any real fact in pretraining. Each makes a tidy algebraic code easier to learn than in a messy corpus.

## Critique

### What is strong

The design isolates one variable: same architecture, data and optimizer, and weight decay plus seed decide whether a model is cursed. The curse becomes a property of the solution the optimizer found, not of "transformers".

The algebra test is the best part: separately fitted matrices that transpose into each other and multiply into a third relation are evidence of structure the probe did not put there.

The editing result is practical: editors may fail at logical generalization because of the model being edited, not only the editor.

### What is weak or inconsistent

- **Correlation, not causation, for editing.** The $R^2 = 0.939$ compares models that differ in weight decay and seed. Weight decay could independently improve both bilinearity and editability, for example by producing lower-norm, smoother representations. A causal test would intervene on the bilinear structure itself (project it out, or inject it) and measure editing. The paper does not do this.
- **The chance baseline is inconsistent.** The main text says linear and translational probes "hover near or below" the 1/3 line, and justifies 1/3 by a three-candidate argument. The appendix then reports translational and bilinear accuracies near zero for many relations and model groups. A probe restricted to three in-family candidates cannot score below 1/3 in expectation. Either the evaluation ranks over a larger candidate set than the text describes, or the floor is not 1/3. The paper does not specify the ranking set.
- **B' changes sex between sections.** The main text's entailed facts, (B', wife, A) and (C, father, B'), make B' a man, as A's husband should be. Appendix D.3 says B' is "another female entity from the same family". One of these is a typo, and which one changes how to read the edit: swapping a husband for a woman in the same family would break the type constraints the dataset was designed around.
- **Linear probe sample size.** The main text fixes $n = 10$; the appendix's per-relation linear plot uses $N = 100$ and $\beta = 5$. Probably harmless, but not the same probe.
- **Bilinear capacity.** Each $M_r$ has $d^2$ parameters against 1,250 training entities. Held-out families and Experiment 3 defend the claim, but a low-rank probe would sharpen it and is not reported.

### The attention-head hypothesis

The discussion proposes that the structure lives in attention, since a query-key score is literally bilinear. But the probes read the residual stream at entity tokens, and the best edits target early-layer MLP weights. The evidence points at least as much toward MLPs building entity vectors that attention later reads bilinearly. A head-level ablation would settle it.

### What would change my mind

I would drop the strong reading of the paper if either of two things showed up. First, if a direct intervention that degrades the bilinear structure (for example, ablating the subspace that $M_r$ uses at layers 6 to 9) left edit generalization intact in uncursed models, then bilinearity is a symptom of a good solution, not the reason edits propagate. Second, if pretrained LLMs that do suffer the reversal curse on real facts nonetheless show high bilinear probe and algebra-test accuracy on those facts, then the geometry is not sufficient and the paper's story breaks at scale. 

## How it fits the rest of the geometry thread

This paper joins work arguing that the *shape* of a representation decides what a model can do with it. The [lattice representation hypothesis](/blog/paper-reading/ai-interpretability/the-lattice-representation-hypothesis-of-large-language-models) gives a structure for "is-a" that complements this one for relations. The [layer-by-layer analysis](/blog/paper-reading/ai-interpretability/layer-by-layer-uncovering-hidden-representations-in-language-models) also finds the middle layers doing the most organized work, and [linear representations and pretraining data frequency](/blog/paper-reading/ai-interpretability/on-linear-representations-and-pretraining-data-frequency-in-language-models) examines the linear relational structure this paper argues against from the data side.

The takeaway: before choosing an editor, ask whether the model stores the fact in a form where the edit's consequences are reachable.

## References

- Kim, D.-K., Kim, M., Kwon, J., Yang, N., and Cha, M. (2026). *Bilinear representation mitigates reversal curse and enables consistent model editing.* ICLR 2026. [arXiv:2509.21993](https://arxiv.org/abs/2509.21993) (v3 used for this post). Venue page: [ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10007315).
- Berglund, L. et al. (2024). *The reversal curse: LLMs trained on "A is B" fail to learn "B is A".* ICLR 2024.
- Nickel, M., Tresp, V., and Kriegel, H.-P. (2011). *A three-way model for collective learning on multi-relational data* (RESCAL). ICML 2011.
- Hernandez, E. et al. (2024). *Linearity of relation decoding in transformer language models.* ICLR 2024.
- Merullo, J., Eickhoff, C., and Pavlick, E. (2024). *Language models implement simple Word2Vec-style vector arithmetic.* NAACL 2024.
- Nishi, K. et al. (2025). *Representation shattering in transformers: a synthetic study with knowledge editing.* ICML 2025.
