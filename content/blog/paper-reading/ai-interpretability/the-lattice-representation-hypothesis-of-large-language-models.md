---
title: "The Lattice Representation Hypothesis: When Linear Directions in an LLM Add Up to a Concept Lattice"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How thresholded attribute directions in an LLM's embedding space induce a Formal Concept Analysis lattice, how meet, join and soft inclusion are computed from projections, and what the WordNet experiments do and do not show."
tags: ["paper-reading", "lattice-representation-hypothesis", "formal-concept-analysis", "linear-representation-hypothesis", "representation-geometry", "concept-hierarchy", "interpretability", "llm", "wordnet", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "The Lattice Representation Hypothesis of Large Language Models"
  authors: "Bo Xiong"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2603.01227"
---

> [!tldr]
> - **Claim.** If each attribute (fly, hunt) is a linear direction with a threshold, the objects past every threshold form a Formal Concept Analysis (FCA) concept, and all such concepts form a lattice. "Bird of prey" is the intersection of the fly and hunt half-spaces.
> - **Why it matters.** Directions explain single concepts, not how they combine. This gives is-a, meet (and) and join (generalize) a geometric meaning computable from projections.
> - **Most surprising result.** A single Fisher direction per attribute recovers GPT-4o's attribute annotations at 78 to 83% F1 on physical WordNet domains in 7B to 8B models, and projection profiles alone predict WordNet is-a pairs at up to 77.1 F1.
> - **Where it is thin.** The lattice theorem holds for any thresholded classifier, ground-truth attributes come from GPT-4o, and embeddings are averaged over contextless word strings.

## The gap: directions explain words, not how they combine

The linear representation hypothesis is the workhorse of modern interpretability. It says a concept like "is plural" or "is French" corresponds to a direction in a model's activation space. Push a hidden state along that direction and the model behaves more plural or more French. If you want the long version, the site's [linear representation hypothesis explainer](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis) builds it from scratch.

A direction models one binary property well. But an eagle is a bird, a bird of prey is both bird and predator, and "raptor" generalizes eagle and falcon. Those are inclusion, intersection and union, and a bag of directions does not say how to compute them.

The closest prior work is Park et al. (2025), which the site covers in [the geometry of categorical and hierarchical concepts](/blog/paper-reading/ai-interpretability/the-geometry-of-categorical-and-hierarchical-concepts-in-large-language-models). Xiong's complaint is that this view is purely extensional: a concept is the set of tokens that fall under it, `animal = {predator, bird, dog, ...}`. It never asks which attributes make something an animal, so it has no natural handle on "and" or "or".

![Figure 1 from Xiong (2026): three views of concepts. (a) symbols composed with logic, (b) concepts as pure directions, (c) concepts as regions bounded by attribute directions](/imgs/blogs/the-lattice-representation-hypothesis-of-large-language-models-fig1.webp)

Panel (c) is the whole paper: a concept is a region carved out by the attribute directions that define it. "bird of prey" is where the "fly" side and the "hunt" side overlap, and the overlap of two regions is exactly the lattice meet.

## Formal Concept Analysis in ten minutes

FCA defines a concept from two sides at once: the objects it covers and the attributes those objects share.

**The analogy.** Think of a spreadsheet where rows are animals and columns are yes or no properties. A "concept" is a rectangle of checkmarks that you cannot grow: every row in it has every column in it, no other row has all those columns, and no other column is shared by all those rows.

**The mechanism.** FCA starts from a formal context $(G, M, I)$:

- $G$ is a finite set of objects (animals, here).
- $M$ is a finite set of attributes (fly, hunt, swim).
- $I \subseteq G \times M$ is the incidence relation. $(g, m) \in I$ means object $g$ has attribute $m$.

Two "prime" operators move between the sides. For a set of objects $A \subseteq G$ and a set of attributes $B \subseteq M$:

$$
A' = \{\, m \in M \mid (g, m) \in I \text{ for all } g \in A \,\}, \qquad
B' = \{\, g \in G \mid (g, m) \in I \text{ for all } m \in B \,\}.
$$

$A'$ is "what all of these objects share". $B'$ is "everything that has all of these attributes". A pair $(A, B)$ is a formal concept when $A' = B$ and $B' = A$. $A$ is the extent, $B$ the intent. Concepts are ordered by $(A_1, B_1) \le (A_2, B_2)$ iff $A_1 \subseteq A_2$, which is the same as $B_2 \subseteq B_1$: more specific concepts cover fewer objects and require more attributes.

The classic result is that this ordered set is a complete lattice. Every pair of concepts has a greatest lower bound (meet) and a least upper bound (join):

$$
(A_1, B_1) \wedge (A_2, B_2) = \big(A_1 \cap A_2,\ (A_1 \cap A_2)'\big), \qquad
(A_1, B_1) \vee (A_2, B_2) = \big((A_1 \cup A_2)'',\ B_1 \cap B_2\big).
$$

**A worked example (my toy, not the paper's).** Four animals and three attributes:

| object | fly | hunt | swim |
| --- | --- | --- | --- |
| dove | yes | | |
| eagle | yes | yes | |
| wolf | | yes | |
| otter | | yes | yes |

Run the operators:

- $\{\text{fly}\}' = \{\text{dove}, \text{eagle}\}$, and what those two share is just fly. So $(\{\text{dove}, \text{eagle}\}, \{\text{fly}\})$ is a concept.
- $\{\text{hunt}\}' = \{\text{eagle}, \text{wolf}, \text{otter}\}$, a concept with intent $\{\text{hunt}\}$.
- $\{\text{swim}\}' = \{\text{otter}\}$, but $\{\text{otter}\}' = \{\text{hunt}, \text{swim}\}$. So "swim" alone is not a concept in this context. Every swimmer here also hunts, and closure adds hunt for you.
- The meet of "fly" and "hunt" has extent $\{\text{dove}, \text{eagle}\} \cap \{\text{eagle}, \text{wolf}, \text{otter}\} = \{\text{eagle}\}$ and intent $\{\text{fly}, \text{hunt}\}$. That is the "bird of prey" node.
- The join of $(\{\text{eagle}\}, \{\text{fly}, \text{hunt}\})$ and $(\{\text{otter}\}, \{\text{hunt}, \text{swim}\})$ keeps only the shared attribute hunt, and $\{\text{hunt}\}'$ pulls in wolf too. The join is not the bare union $\{\text{eagle}, \text{otter}\}$. It is the closure of that union.

**When it fails.** FCA is brittle to noise. One wrong checkmark can create or delete a whole concept, and the number of concepts can grow exponentially with $|M|$. Both problems come back when we move to embeddings.

![Figure 2 from Xiong (2026): (a) a formal context, (b) the discrete lattice FCA builds from it, (c) the same lattice encoded as directions and points in an LLM](/imgs/blogs/the-lattice-representation-hypothesis-of-large-language-models-fig2.webp)

## From directions to a formal context

The bridge is short. Suppose attribute $m$ has a direction $\bar\ell_m \in \mathbb{R}^d$ in the model's unified embedding space, and object $g$ has an embedding $v_g \in \mathbb{R}^d$. The projection $v_g \cdot \bar\ell_m$ says how strongly $g$ points along $m$. In the ideal case there is a threshold $\tau_m$ with $m(g) = 1$ exactly when $v_g \cdot \bar\ell_m \ge \tau_m$. That turns a cloud of vectors into a yes or no table, which is a formal context.

Real embeddings do not separate perfectly, so the paper softens the threshold into a logistic ramp (its Eq. 1):

$$
P_\alpha\big(m(g) = 1\big) = \sigma\big(\alpha\,(v_g \cdot \bar\ell_m - \tau_m)\big),
$$

where $\sigma(x) = 1/(1 + e^{-x})$ is the sigmoid and $\alpha > 0$ is a sharpness knob. Large $\alpha$ makes a cliff, small $\alpha$ a gentle slope, and $\alpha \to \infty$ recovers the hard threshold. A crisp context comes back by picking a confidence level $\delta \in (0, 1)$ and keeping every pair with $P_\alpha \ge \delta$. Call that relation $I_\delta$.

**Theorem 1 (existence of lattice geometry).** For any $\delta$, the pairs $(X, Y)$ that are closed under the prime operators of $I_\delta$ form a complete lattice under extent inclusion. The appendix proof is the standard FCA argument: once $I_\delta$ is fixed, the probabilities play no further role.

![Soft incidence: as the sharpness alpha grows, the sigmoid ramp around the threshold tau = 0.5 turns into a step, and the confidence cutoff delta = 0.8 decides which object and attribute pairs count as incidences](/imgs/blogs/the-lattice-representation-hypothesis-of-large-language-models-2.webp)

**A worked number.** Take $\tau = 0.5$ and an object whose projection is $s = 0.75$, a quarter unit past the threshold. With $\alpha = 8$, $P = \sigma(8 \times 0.25) = \sigma(2) = 0.881$. With $\alpha = 2$, $P = \sigma(0.5) = 0.622$. At $\delta = 0.8$ the first counts as an incidence and the second does not.

Appendix B.4 says $\alpha$ "only rescales the logits". True for the theorem, but $\alpha$ and $\delta$ jointly set the cutoff. Solving $\sigma(\alpha(s - \tau)) \ge \delta$ gives

$$
s \;\ge\; \tau + \frac{\operatorname{logit}(\delta)}{\alpha}, \qquad \operatorname{logit}(\delta) = \ln\frac{\delta}{1 - \delta}.
$$

With $\delta = 0.8$, $\operatorname{logit}(0.8) = \ln 4 \approx 1.386$, so the effective cutoff is $0.5 + 1.386/8 \approx 0.673$ at $\alpha = 8$ and $0.5 + 1.386/2 \approx 1.193$ at $\alpha = 2$. Same theorem, different lattices: in practice there is one knob, the effective threshold.

**The honest reading of Theorem 1.** FCA turns any binary relation into a complete lattice, random directions included. So the theorem is a guarantee, not evidence: all the empirical weight falls on whether thresholded projections match real attributes, which is exactly what the experiments test.

## Canonical form: folding all thresholds into one shift

Each attribute so far has its own offset $\tau_m$, so each half-space boundary is a hyperplane that may miss the origin. Proposition 1 shows that, under a mild condition, you can move the origin once and make every boundary pass through it.

Stack the $k$ attribute directions as rows of a matrix $D \in \mathbb{R}^{k \times d}$ and collect thresholds into $\tau = (\tau_1, \ldots, \tau_k)$. If some point $c \in \mathbb{R}^d$ satisfies $Dc = \tau$, then for every object and attribute

$$
\sigma\big(\alpha(v_g \cdot d_i - \tau_i)\big) = \sigma\big(\alpha\,(v_g - c) \cdot d_i\big).
$$

The proof is one line: $d_i \cdot c = \tau_i$, so subtracting $c$ subtracts exactly $\tau_i$ from each projection. Shift every embedding by $c$ and all hyperplanes go through the origin. Each attribute is now an origin-passing half-space, and a concept becomes a convex cone.

**A 2D worked example.** Let $d_1 = (1, 0)$ with $\tau_1 = 1$ and $d_2 = (1, 1)$ with $\tau_2 = 3$. Solving $c_x = 1$ and $c_x + c_y = 3$ gives $c = (1, 2)$. Check with $v = (3, 1)$: before the shift, $v \cdot d_1 - \tau_1 = 3 - 1 = 2$ and $v \cdot d_2 - \tau_2 = 4 - 3 = 1$. After the shift, $v - c = (2, -1)$, and $(2, -1) \cdot (1, 0) = 2$, $(2, -1) \cdot (1, 1) = 1$. Identical.

**When it fails.** $Dc = \tau$ needs $\tau$ in the row space of $D$, which is guaranteed when the $k$ directions are linearly independent (so $k \le d$). With 60 to 184 attributes per domain and hidden sizes in the thousands, that plausibly holds. With more features than dimensions, as in superposition, it can fail.

## Concepts as cones, and meet and join as region operations

With thresholds absorbed, Definition 6 says a concept defined by attribute set $Y \subseteq M$ is the region

$$
R(Y) = \{\, v \in \mathbb{R}^d \mid v \cdot d_m \ge 0 \text{ for all } m \in Y \,\}.
$$

Each constraint is a half-space through the origin. Their intersection is a convex polyhedral cone. More attributes means more constraints, a narrower cone, and a more specific concept.

![Two attribute directions carve the plane into concept regions: the fly side, the hunt side, and the wedge where both hold, which contains only eagle](/imgs/blogs/the-lattice-representation-hypothesis-of-large-language-models-1.webp)

The figure is a 2D toy I built to make the definition concrete. With $d_{\text{fly}} = (1, 0.25)$ and $d_{\text{hunt}} = (0.3, 1)$, eagle at $(2, 2)$ projects to 2.5 on fly and 2.6 on hunt, so it sits in both half-spaces. Dove at $(2.2, -1.2)$ projects to 1.9 on fly and $-0.54$ on hunt: a flyer, not a hunter. Wolf is the mirror image, and frog is negative on both. The wedge where both projections are non-negative is $R(\{\text{fly}, \text{hunt}\})$, the meet.

Definition 7 then gives the concept algebra:

- **Meet** $A \wedge B = R(Y_A \cup Y_B)$. Take every attribute from both concepts and intersect all the half-spaces.
- **Join** $A \vee B$ is the least region covering $R(Y_A)$ and $R(Y_B)$. The paper approximates it by the conic hull of the defining directions.

One subtlety: $R(Y_A) \cup R(Y_B)$ is generally not convex, so it is not a concept region. The natural least upper bound here is $R(Y_A \cap Y_B)$, keeping only shared constraints, which mirrors the FCA join intent $B_1 \cap B_2$. That framing is mine.

## Soft inclusion: asking "is A a kind of B?" with projections

Hard cones assume perfect separation. LLM embeddings are noisy, so the paper moves to soft scores built on projection profiles.

**Step 1: a profile per concept.** Given a concept $C$ with context embeddings $v_1, \ldots, v_n$, its profile on attribute $m$ is the average projection (Eq. 4):

$$
\pi_C(m) = \frac{1}{n} \sum_{i=1}^{n} v_i \cdot d_m .
$$

The vector $\pi_C \in \mathbb{R}^{|M|}$ is then $\ell_2$-normalized. Think of it as a continuous intent: instead of "has fly, has hunt", it reads "0.70 on fly, 0.60 on hunt, slightly negative on swim".

**Step 2: inclusion.** $A \sqsubseteq B$ ("A is a kind of B") should hold when the attributes B cares about are also active in A. The paper's Eq. 5:

$$
\operatorname{Incl}(A \sqsubseteq B) = \frac{\sum_{m \in M} \phi\big(\pi_B(m)\big)\, \sigma\big(\pi_A(m)\big)}{\sum_{m \in M} \phi\big(\pi_B(m)\big)}, \qquad \phi(x) = \log(1 + e^x).
$$

The softplus $\phi$ turns B's profile into non-negative weights, so attributes that B strongly has dominate the average. The sigmoid $\sigma$ turns A's profile into a soft "A satisfies this" score. The result is a weighted average of satisfaction scores, between 0 and 1.

![Soft inclusion computed by hand: bird's profile supplies the softplus weights, eagle's profile supplies the sigmoid scores, and fly dominates the weighted average](/imgs/blogs/the-lattice-representation-hypothesis-of-large-language-models-3.webp)

**Worked example (my numbers).** Four attributes, unit-norm profiles:

| attribute | $\pi_{\text{bird}}$ | $\phi(\pi_{\text{bird}})$ | $\pi_{\text{eagle}}$ | $\sigma(\pi_{\text{eagle}})$ |
| --- | --- | --- | --- | --- |
| fly | 0.80 | 1.171 | 0.70 | 0.668 |
| hunt | 0.10 | 0.744 | 0.60 | 0.646 |
| swim | -0.20 | 0.598 | -0.25 | 0.438 |
| fur | -0.55 | 0.455 | -0.30 | 0.426 |

The numerator is $1.171 \times 0.668 + 0.744 \times 0.646 + 0.598 \times 0.438 + 0.455 \times 0.426 \approx 1.719$. The denominator is $1.171 + 0.744 + 0.598 + 0.455 = 2.968$. So $\operatorname{Incl}(\text{eagle} \sqsubseteq \text{bird}) \approx 0.579$. The reverse, $\operatorname{Incl}(\text{bird} \sqsubseteq \text{eagle})$, comes out at 0.540, because eagle's profile puts weight on hunt and bird does not strongly hunt. A frog-like profile scores 0.486 against bird.

Two properties fall out of this example:

1. **It is asymmetric**, as subsumption should be. Eagle is more included in bird than bird is in eagle.
2. **The range is compressed.** Because profiles are unit-normalized, every entry lies in $[-1, 1]$, so $\sigma$ only reaches $[0.27, 0.73]$. Scores huddle around 0.5 and the gap between "is a" and "is not" is a few hundredths. (My observation.) Ranking is unaffected, but a fixed cutoff like 0.5 is meaningless and every decision depends on a tuned threshold.

## Soft meet, soft join, and degrees of equality

To score whether a candidate C is the meet or join of A and B, the paper first builds profiles for the meet and join with fuzzy t-norm and t-conorm (Eq. 6):

$$
\pi_{A \wedge B}(m) = \min\{\pi_A(m), \pi_B(m)\}, \qquad \pi_{A \vee B}(m) = \max\{\pi_A(m), \pi_B(m)\}.
$$

Then equality is inclusion in both directions, combined with a harmonic mean (Eqs. 8 and 9):

$$
\deg(C = A \wedge B) = \frac{2\,\operatorname{Incl}(C \sqsubseteq A \wedge B)\,\operatorname{Incl}(A \wedge B \sqsubseteq C)}{\operatorname{Incl}(C \sqsubseteq A \wedge B) + \operatorname{Incl}(A \wedge B \sqsubseteq C)},
$$

and the same with $\vee$ for the join. The harmonic mean punishes lopsided pairs: a candidate must be included in the target and the target in the candidate. With the eagle and bird scores above, $2 \times 0.579 \times 0.540 / (0.579 + 0.540) \approx 0.559$, a hair below the arithmetic mean of 0.560.

![Fuzzy meet and join of two profiles: the meet takes the pointwise minimum of dog and wolf, the join takes the pointwise maximum](/imgs/blogs/the-lattice-representation-hypothesis-of-large-language-models-4.webp)

**A question about direction.** Definition 7 gives the meet more attributes ($Y_A \cup Y_B$). Read as an intent, the meet profile should then be the pointwise max, not the min. Eq. 6 uses the fuzzy-logic convention for object memberships (extent side) instead, and the paper does not discuss it. I would want an ablation that swaps min and max before reading much into the meet and join labels.

## How the directions and thresholds are estimated

The theory is model-agnostic. The experiments make it concrete with three choices.

**Object embeddings (Eq. 10).** Each WordNet synset $g$ is embedded by averaging the last hidden state over token positions for each synonym string, then averaging over synonyms: $v_g = \frac{1}{|\text{Syn}(g)|} \sum_{s \in \text{Syn}(g)} \text{Emb}(s)$. No sentence context is used.

**Attribute directions (Eq. 11).** A regularized Fisher discriminant over positive and negative objects:

$$
\bar\ell_m = (\Sigma_+ + \Sigma_- + \lambda I)^{-1}(\mu_+ - \mu_-),
$$

where $\mu_\pm$ are class means, $\Sigma_\pm$ are class covariances with Ledoit-Wolf shrinkage, and $\lambda > 0$ is a small ridge term. The covariance inverse discounts directions with high within-class variance, which the Mean baseline skips.

**Thresholds (Eq. 12).** $\tau_m$ is the midpoint of the mean projections of positives and negatives onto the normalized direction.

![Figure 3 from Xiong (2026): projection lengths of positive and negative objects on eight WN-Animal attribute directions, with clear margins around the estimated thresholds](/imgs/blogs/the-lattice-representation-hypothesis-of-large-language-models-fig3.webp)

The data comes from five WordNet sub-hierarchies:

| domain | objects | attributes | hypernym pairs |
| --- | --- | --- | --- |
| WN-Animal | 7,342 | 100 | 7,473 |
| WN-Plant | 7,704 | 145 | 8,051 |
| WN-Food | 2,506 | 184 | 2,628 |
| WN-Event | 1,009 | 60 | 1,079 |
| WN-Cognition | 2,802 | 107 | 3,003 |

WordNet has no attribute annotations, so GPT-4o generates each domain's attribute list and then labels every object with few-shot prompting. That incidence matrix is treated as ground truth. The is-a hierarchy comes from WordNet itself.

## Results

### Can one direction per attribute recover the formal context?

The test predicts $\hat m(g) = \mathbb{I}[v_g \cdot d_m \ge \tau_m]$ and compares with the GPT-4o labels, averaging precision, recall and F1 over attributes.

![Table 1 from Xiong (2026): formal-context recovery (precision, recall, F1) for Random, Mean and Linear on LLaMA3.1-8B, Gemma-7B and Mistral-7B across five WordNet domains](/imgs/blogs/the-lattice-representation-hypothesis-of-large-language-models-fig4.webp)

Linear (the Fisher direction) wins every cell: 80.1 to 83.2 F1 on the physical domains for LLaMA and Gemma (78.2 to 81.8 for Mistral), and 69.7 to 75.4 on Event and Cognition. Random sits at 45 to 50. The Mean baseline (class-mean difference, no covariance correction) lands roughly 7 to 33 points behind Linear, which says the covariance whitening in Eq. 11 is doing real work.

### Do projection profiles recover the WordNet hierarchy?

Using the soft inclusion score to predict is-a pairs against WordNet, Linear reaches F1 of 77.1 (LLaMA, Animal) and 75.6 (Gemma, Food) at best, and 65.6 to 71.4 on their remaining cells. Mistral is weaker (57.1 to 72.1). Mean sits at 50.6 to 66.7 and Random near 50.

### Do meet and join pick the right concepts?

For each domain the paper samples 200 concept pairs that have at least one shared descendant and one shared ancestor. The gold meet is the lowest shared descendant, the gold join the least common hypernym. All candidates are ranked by degree of equality and the metric is mean reciprocal rank (MRR) of the gold answer.

![Figure 4 from Xiong (2026): MRR of the concept-algebra operator against Random and Mean baselines for meet (left) and join (right) across five WordNet domains](/imgs/blogs/the-lattice-representation-hypothesis-of-large-language-models-fig5.webp)

The operator beats both baselines everywhere, with the biggest gap on physical domains. The qualitative table is where the method is most persuasive:

| A | B | top join terms | top meet terms |
| --- | --- | --- | --- |
| dog | wolf | predator, animal, canine, meat-eater | dog, hound, puppy, terrier |
| sparrow | robin | avian, songbird, fowl, feathered | finch, sparrow, robin, warbler |
| horse | zebra | equid, hoofed, animal, ungulate | horse, pony, stallion, mare |
| eagle | falcon | animal, raptor, bird, predator | eagle, falcon, hawk, osprey |

Joins climb toward hypernyms, meets drop toward specific members. Note that several meet lists read as "near neighbors of A" more than "things that are both A and B". The pony and stallion meet for horse and zebra contains no zebra-like items. That is consistent with my question about min versus max above.

### Physical versus abstract, and scale

In Table 1, Animal, Plant and Food beat Event and Cognition by roughly 5 to 12 F1 points. The pattern holds in most but not all cells of Table 2: Mistral scores lower on Plant than on Event. The paper conjectures that perceptual attributes are encoded more directly. Scaling LLaMA-3 from 3B to 70B (the paper's Figure 5b) gives modest gains on physical domains and much larger ones on abstract domains.

## Critique

**What is strong.** Pairing linear directions with FCA gives a computable vocabulary for "and", "generalize" and "is a kind of". The proofs are short and correct, the canonical-form proposition is clean, and the Mean versus Linear gap shows that covariance correction matters for attribute directions.

**What is weak.**

- Theorem 1 holds for any thresholded relation, so the existence result adds nothing beyond probing accuracy.
- F1 is macro-averaged over attributes, which can sit well below the F1 of averaged precision and recall: Mistral Plant in Table 2 reports 57.1 against about 63.0 from its 65.7 and 60.6. It hides weak attributes.
- The negative-pair sampling for Table 2 and the train and test split used for direction fitting are not spelled out in the main text.
- The meet and join profiles in Eq. 6 may be flipped relative to the FCA intent semantics, and there is no ablation that would show which assignment the data prefers.
- GPT-4o labels every attribute, so a probe on one LLM recovering another LLM's labels shows agreement between models, not with the world. Shared errors are invisible.
- Embeddings average the last hidden state over an isolated word string. That is a static embedding, not the residual stream of a model reading a sentence, and not the unified causal inner product space of Section 2, which the experiments never construct.
- Fisher LDA with thousands of labeled objects is a strong probe, and there is no shuffled-label control.
- There is no causal test. Definition 2 frames linear representations through interventions, but no experiment steers along a meet or join direction and checks the model's output.

**What would change my mind.** Three results would move me. First, a shuffled-label control where Fisher directions on randomized incidences drop to near 50% F1 in the same embedding space. Second, attribute labels from a human-built resource such as McRae feature norms instead of GPT-4o, with similar recovery. Third, a steering experiment where adding the meet of "fly" and "hunt" to a hidden state makes the model's next-token distribution shift toward raptors more than adding either direction alone. If the shuffled control also scored in the 70s, I would read the paper as a statement about linear probe capacity, not about how LLMs organize concepts.

**Where it fits.** It extends [Park et al.'s categorical geometry](/blog/paper-reading/ai-interpretability/the-geometry-of-categorical-and-hierarchical-concepts-in-large-language-models); its own limitation section points to [features that are not one-dimensionally linear](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear), such as months, which no half-space can hold.

## References

- Bo Xiong. "The Lattice Representation Hypothesis of Large Language Models." ICLR 2026. [arXiv:2603.01227](https://arxiv.org/abs/2603.01227). ICLR poster page: [iclr.cc/virtual/2026/poster/10011479](https://iclr.cc/virtual/2026/poster/10011479).
- Code and datasets: [github.com/xiongbo010/lattice-representation-hypothesis](https://github.com/xiongbo010/lattice-representation-hypothesis).
- Park et al. (2025), [categorical and hierarchical concepts](/blog/paper-reading/ai-interpretability/the-geometry-of-categorical-and-hierarchical-concepts-in-large-language-models).
- Engels et al. (2025), [non-linear features](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear).
- Jiang et al. (2024), [origins of linear representations](/blog/paper-reading/ai-interpretability/on-the-origins-of-linear-representations-in-large-language-models).
- Site explainer: [the linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis).
