---
title: "Semantic Geometry of Sentence Embeddings: Reading Features as Directions and Regions on the Hypersphere"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How Tehenan reads a contrastively trained sentence encoder as a PMI kernel on the unit sphere, turns that into normalized-centroid feature directions and probability regions, and tests the picture on WordNet and TREC against a linear probe."
tags: ["paper-reading", "interpretability", "sentence-embeddings", "representation-geometry", "pointwise-mutual-information", "von-mises-fisher", "contrastive-learning", "wordnet", "prototype-classification", "emnlp-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Semantic Geometry of Sentence Embeddings"
  authors: "Matthieu Tehenan"
  venue: "Findings of EMNLP 2025"
  url: "https://aclanthology.org/2025.findings-emnlp.641/"
---

> [!tldr]
> - **Claim.** A sentence encoder trained with a contrastive loss is, up to scale and shift, an inner-product space whose kernel approximates pointwise mutual information (PMI) between sentences. Features are then directions on the unit sphere, and the sentences that carry a feature form a region around that direction.
> - **Method.** To find a feature, collect sentences that have it and take their normalized mean. Under a von Mises-Fisher assumption that is the maximum-likelihood direction. Compose features by adding directions, and compose regions by mixing (union) or multiplying (intersection) their densities.
> - **Most surprising result.** On TREC fine-grained labels, a bank of KMeans centroids with no training matches a trained logistic-regression probe: 0.714 against 0.712 accuracy, at under 5% of the probe's compute.
> - **Where it fails.** The theory is stated without proof, the WordNet evidence is uneven (the "cognition" hypernym is closest to its category centroid in only 25% to 37.5% of cases), and on coarse TREC labels the probe wins by more than nine points.

Most people use a sentence embedding as a black box that emits one number: the cosine between two vectors. This paper asks a modest but useful question. If the encoder was trained with a contrastive objective, what does the geometry of its output space have to look like, and can we read features straight off that geometry without training anything?

The answer it gives is a three-step chain. Contrastive training makes inner products approximate PMI. PMI decomposes additively over latent features, so an embedding is a sum of feature contributions. And the sentences sharing a feature should cluster around one direction on the sphere, which you can estimate with a mean.

![Figure 1 from Tehenan (2025): the geometric view (sentence embeddings on the hypersphere, inner product approximating PMI, feature regions with probability mass) maps onto the information-theoretic view (entropies, conditional entropies and mutual information of feature variables).](/imgs/blogs/semantic-geometry-of-sentence-embeddings-fig1.webp)

## Why sentence embeddings live on a sphere

Start with the setting. Modern encoders such as SBERT-style models take a sentence of $N$ tokens, produce contextual token vectors $h_1, \dots, h_N \in \mathbb{R}^d$, and pool them (mean or attention-weighted) into one vector. That vector is then normalized to unit length. Normalization is the quiet decision that shapes everything after it.

Once every vector has length one, all embeddings sit on the surface of the hypersphere $S^{d-1} \subset \mathbb{R}^d$. Cosine similarity collapses to a plain dot product, so similarity depends only on direction.

Fine-tuning then shapes those directions with a contrastive objective. The paper writes the standard InfoNCE loss over a batch of size $N$, where $x_i$ is an anchor, $x_i^{+}$ its positive pair, $x_j$ ranges over the batch, and $\tau$ is the temperature:

$$
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp\big(\mathrm{sim}(x_i, x_i^{+})/\tau\big)}{\sum_{j=1}^{N}\exp\big(\mathrm{sim}(x_i, x_j)/\tau\big)}
$$

The numerator rewards the anchor for pointing toward its paraphrase or entailed partner. The denominator penalizes it for pointing toward everything else in the batch.

## Technique 1: the encoder as a PMI kernel

**The problem.** We want an interpretation of the inner product that is richer than "bigger means more similar." If we know what quantity the dot product estimates, we can reason about what adding or averaging vectors does.

**The intuition.** Treat similarity as surprise: how much more often do two sentences appear together than two random sentences would? That surprise is PMI.

**The mechanism and math.** PMI between two sentences compares their joint probability to what independence would predict:

$$
\mathrm{PMI}(x, y) = \log \frac{p(x, y)}{p(x)\, p(y)}
$$

Here $p(x, y)$ is the probability that $x$ and $y$ appear as a related pair in the training distribution, and $p(x)$, $p(y)$ are their marginals. PMI is zero for independent sentences, positive for pairs that co-occur more than chance, and negative for pairs that avoid each other. The paper's Proposition 3.1 says that for an encoder $f: \mathcal{S} \to S^{d-1}$ trained with $\mathcal{L}$:

$$
\langle f(x), f(y) \rangle \;\propto\; \mathrm{PMI}(x, y) + c
$$

for some additive constant $c$. Definition 3.2 then calls the pair $(S^{d-1}, \langle \cdot, \cdot \rangle)$ the sentence representation space. Because the vectors live in an ordinary inner-product space, addition and scaling are inherited from $\mathbb{R}^d$, and the paper reads them as operations on information quantities.

**A tiny example.** Suppose two sentences each appear in 10% of related pairs, and they appear together in 2% of pairs. Independence predicts 0.1 times 0.1, which is 1%. They co-occur twice as often as chance, so $\mathrm{PMI} = \log 2$, about 0.69 nats. A pair seen together only 0.5% of the time would get $\log 0.5$, about negative 0.69. Under Proposition 3.1 the first pair should have a larger dot product than the second by an amount proportional to that gap (author-computed illustration).

**A single embedding as a row of PMI.** Observation 3.3 adds a reframing I find genuinely helpful. Fix a sentence $x$. Then $\mathrm{PMI}(x, y) \approx \langle f(x), f(y) \rangle$ for every $y$, so the $d$ numbers in $f(x)$ are a compressed code for an entire row of the PMI matrix.

**When it fails.** The paper states Proposition 3.1 without a proof, in the body or the appendix. The result is close to known ones: word2vec with negative sampling implicitly factorizes a shifted PMI matrix, and the optimal InfoNCE critic is a log density ratio, which is PMI plus a constant. That context is mine, not the paper's. Those results hold at the optimum, with enough negatives and enough capacity. A real encoder with batch negatives, a temperature, and a $d$ of 384 to 1024 is a low-rank, approximate version, and the paper says so with the phrase "when negatives are sampled correctly." How approximate is never measured.

## Technique 2: additive decomposition into features

**The problem.** A row of PMI values is still a blob. To interpret it we need parts.

**The intuition.** A sentence like "The corgi chased the ball yesterday" carries several recurring traits: an animal subject, a dog breed, a past tense, a play scene. Each trait should contribute its own slice of surprise about any other sentence. If the slices add, the embedding is a sum of trait vectors.

**The mechanism and math.** Definition 3.4 calls a feature $F$ a latent factor that recurs across sentences and captures a recognizable semantic or structural aspect, such as a concept, a tense, or a higher-level structure. Proposition 3.5 then applies the chain rule. If $x$ is composed of latent features $F_1, \dots, F_n$, then for any sentence $y$:

$$
\mathrm{PMI}(x, y) = \sum_{i=1}^{n} \mathrm{PMI}\big(F_i, y \mid F_{\lt i}\big), \qquad F_{\lt i} = (F_1, \dots, F_{i-1})
$$

Each term is the extra information feature $F_i$ carries about $y$ once the earlier features are known. Pointwise information obeys this chain rule exactly, so the decomposition itself is safe. The interpretive leap is Observation 3.6, which says the embedding admits a matching decomposition: similarity is $\sum_{i} f_i(x)\, f_i(y)$, with each coordinate reflecting the strength of a feature.

**When it fails.** Observation 3.6 talks about coordinates $f_i(x)$ as feature strengths, and in the same breath sums them over $i = 1$ to $d$, the embedding dimension. But a few paragraphs later (Observation 4.3) features are arbitrary directions $\mu_{F_i}$, not basis axes. The second reading is the one the method uses. A model with millions of potential features and $d$ near 1000 cannot give each its own axis, so features must share directions, which is exactly the superposition problem sparse autoencoders were built for. The paper does not engage with that.

![Redrawn: features as directions and regions on the unit sphere. Sentences sharing the "dog" feature cluster in one cap, "food" sentences in another, the normalized centroid gives the feature direction, and a sentence's projection onto it measures how much it expresses that feature.](/imgs/blogs/semantic-geometry-of-sentence-embeddings-1.webp)

## Technique 3: from points to semantic regions

**The problem.** A direction tells you where a feature points, but not how far it spreads. "Dog" sentences do not all collapse onto one ray. They fill a patch.

**The intuition.** Think of a globe. "Coastal city" is not a point; it is a band. A region view lets you ask set questions: is every corgi sentence inside the dog patch? Do the dog patch and the food patch ever touch?

**The mechanism and math.** Definition 3.8 lets $p(x)$ be the global distribution of embeddings on the sphere and $p_{F_i}(x)$ the distribution of embeddings given that feature $F_i$ is active. For a threshold $\tau \in (0, 1)$ the semantic region is:

$$
M_{F_i}(\tau) = \{\, x \in S^{d-1} : p_{F_i}(x) \ge \tau \,\}
$$

Its probability mass $P(M_{F_i}(\tau)) = \int_{M_{F_i}(\tau)} p(x)\, dx$ is the chance that a random sentence instantiates the feature above threshold. With regions in hand, three set relations become information relations:

| Relation | Set condition | Information reading | Example |
| --- | --- | --- | --- |
| Inclusion | $M_{F_i} \subseteq M_{F_j}$ | $F_i$ entails $F_j$ | corgi inside dog |
| Exclusion | $M_{F_i} \cap M_{F_j} = \emptyset$ | features never co-occur | sentences rarely both |
| Overlap | $M_{F_i} \cap M_{F_j} \neq \emptyset$ | some sentences carry both | "dog" and "food" in "the dog ate cheese" |

A small notational trap: the paper uses $\tau$ both for the InfoNCE temperature and for this density threshold. They are unrelated quantities.

**When it fails.** The paper is candid that estimating these masses is hard: the regions are high-dimensional, samples are few, and real features are entangled rather than cleanly separated. In the experiments, regions are never estimated directly. Everything is tested through centroids and cosine rankings, so the region machinery is a frame rather than a measurement. For an actual estimator of regions in LLM activations, see [From directions to regions](/blog/paper-reading/ai-interpretability/from-directions-to-regions-decomposing-activations-in-language-models-via-local).

![Redrawn: the three set relations the region view makes available. Inclusion means one feature entails another, exclusion means they never co-occur, overlap means some sentences carry both. Mixtures of feature densities approximate unions, products approximate intersections.](/imgs/blogs/semantic-geometry-of-sentence-embeddings-3.webp)

## Technique 4: feature directions as normalized centroids

**The problem.** We need a cheap, training-free way to find the direction of a feature we care about, given examples.

**The intuition.** If you threw darts that all aimed at roughly the same spot on a globe, the best guess of the aim point is the average landing spot, pushed back onto the surface. That is exactly the estimator.

**The mechanism and math.** Collect $S_F$, a set of sentences that instantiate feature $F$ (say, every sentence with "dog as subject"). The paper idealizes their embeddings as following a von Mises-Fisher distribution, the spherical analogue of a Gaussian:

$$
p(x \mid \mu_F, \kappa) = C_d(\kappa)\, \exp\!\big(\kappa\, \mu_F^{\top} x\big)
$$

Here $\mu_F$ is the unit mean direction, $\kappa \ge 0$ is the concentration (higher means a tighter cluster), and $C_d(\kappa)$ normalizes the density on $S^{d-1}$. Proposition 4.1 uses the classic result from directional statistics that the maximum-likelihood estimate of $\mu_F$ is the normalized sample mean:

$$
\hat{\mu}_F = \frac{\sum_{x \in S_F} f(x)}{\big\lVert \sum_{x \in S_F} f(x) \big\rVert}
$$

It converges to $\mu_F$ as $|S_F|$ grows. Observation 4.3 then reads a sentence's projection $\langle f(x), \hat{\mu}_{F} \rangle$ as the degree to which $x$ expresses $F$.

**Worked micro-example.** Take three unit vectors in two dimensions at 20, 40 and 60 degrees. Their coordinates are (0.940, 0.342), (0.766, 0.643) and (0.500, 0.866). The sum is (2.206, 1.851), whose length is about 2.88. Dividing gives the direction (0.766, 0.643), which is 40 degrees. The cosine from the centroid to each member is 0.940, 1.000 and 0.940, a mean of 0.960. The pairwise cosines among members are 0.940, 0.940 and 0.766, a mean of 0.882 (author-computed). The prototype sits closer to its members than they sit to each other, and that inequality is precisely what the first experiment tests.

![Redrawn: estimating a feature direction on a toy example. Three unit vectors at 20, 40 and 60 degrees average to a centroid at 40 degrees; the centroid is closer to the members (mean cosine 0.960) than the members are to each other (0.882).](/imgs/blogs/semantic-geometry-of-sentence-embeddings-2.webp)

**When it fails.** The vMF assumption says one cluster, symmetric around one direction. A feature like "question about a person" may be multimodal (who-questions about athletes versus politicians), and its mean can land in empty space between modes. The paper partly concedes this in the baseline experiment, where each class gets three KMeans centroids rather than one. Also, any set of sentences has a mean. The estimator always returns a direction, interpretable or not, so its existence is not evidence that the feature is "really there."

## Technique 5: composing features and regions

**The problem.** Interesting queries are compound: "a North or South American location," "a dairy product but not cheese."

**The mechanism and math.** Proposition 4.4 says any linear combination of estimated directions,

$$
\hat{\mu}_G = \sum_{i=1}^{k} \alpha_i\, \hat{\mu}_{F_i}
$$

defines a direction for a composed feature $G$, mirroring the additive structure of the PMI kernel. The paper's example combines "South America" and "North America" into "America." Differences encode information gaps: $\hat{\mu}_{\text{dog}} - \hat{\mu}_{\text{puppy}}$ should carry the adult-versus-young contrast and transfer to other contexts, the sentence-level version of word-vector analogies. For regions, Observation 4.6 maps operations on densities to set operations: mixtures approximate unions, $M_G \approx \bigcup_i M_{F_i}$, and products approximate intersections, $M_G \approx \bigcap_i M_{F_i}$.

**When it fails.** None of these composition claims is tested. There is no analogy experiment, no union query, no intersection retrieval. The section reads as a design proposal, and I would treat it that way. The density-product idea in particular is fragile: multiplying two vMF densities gives another vMF whose mean is the normalized sum of the two weighted directions, so "intersection" and "sum of directions" coincide only in that special case (my derivation, not the paper's).

## The experiments

The setup uses four public encoders: gte-large-en-v1.5, all-mpnet-base-v2, all-MiniLM-L6-v2 and multilingual-e5-large-instruct. There are two datasets. A synthetic WordNet set substitutes a target word with its hypernyms and hyponyms inside template sentences ("There is a corgi" versus "There is a dog"). TREC question classification supplies real sentences with coarse labels (ABBR, DESC, ENTY, HUM, LOC, NUM) and fine labels beneath them.

### Do semantic regions exist?

The test is the inequality from the worked example. If "dog" is a region with the hypernym sentence near its centre, then a hyponym sentence should be more similar to the hypernym sentence than to other hyponyms, and the hypernym should be the sentence nearest the category centroid.

![Table 2 from Tehenan (2025): "Closest" is the percentage of cases where a hyponym sentence is most similar to one of its hypernyms; "Centroid" is the percentage where the hypernym sentence is closest to the centroid of its category, per model and synset.](/imgs/blogs/semantic-geometry-of-sentence-embeddings-fig4.webp)

| Synset | gte Closest | gte Centroid | mpnet Closest | mpnet Centroid | MiniLM Closest | e5 Closest |
| --- | --- | --- | --- | --- | --- | --- |
| mammal.n.01 | 80.84 | 75.00 | 66.93 | 62.50 | 68.98 | 71.00 |
| food.n.01 | 72.56 | 100.00 | 69.32 | 87.50 | 67.79 | 69.38 |
| plant.n.02 | 72.84 | 62.50 | 60.49 | 87.50 | 69.69 | 74.49 |
| cognition.n.01 | 73.21 | 37.50 | 49.23 | 25.00 | 51.73 | 43.81 |

The concrete taxonomies (mammal, food, plant) behave as predicted most of the time, and the largest model, gte, is the most consistent on Closest. The abstract one does not. For cognition the hypernym is closest to the centroid in 25% to 37.5% of cases, and mpnet's Closest score is under 50%. The text describes this as "consistency across different models," which is generous. The paper also reports that the category centroid ranks among the top 5% closest embeddings but rarely the top 0.5%, and attributes the gap to overlapping semantic sets.

One detail worth knowing when reading the Centroid column: every value is a multiple of 12.5, so each synset's Centroid score appears to come from about eight trials (author-computed inference). A swing from 62.5 to 87.5 is two sentences. The appendix promises 95% bootstrap confidence intervals with 1,000 resamples, but no interval appears in any table.

![Figure 2 from Tehenan (2025): cosine similarity among the hyponyms of the synset "dog" and the hypernym sentence in row 19, computed with gte-large-en-v1.5.](/imgs/blogs/semantic-geometry-of-sentence-embeddings-fig2.webp)

The heatmap is offered as visual evidence that "dog" is central with low similarity variance. Stranger, the figure's own caption says that "dog" is not a semantic region for this set of embeddings, which contradicts the paragraph citing it. I cannot tell which statement the author intended; a reader should not lean on this figure either way.

### Is the hierarchy ordered?

The second test checks transitivity: for hyponyms $B_i$ under hypernym $A$ under $A'$ under $A''$, the paper expects $B_i \preceq A \preceq A' \preceq A''$, meaning similarity should fall as you climb levels N+1, N+2, N+3. On gte the mammal row reads 0.7050, 0.6800, 0.6500, and every synset on every model decreases monotonically across the three levels. The decline is shallow, typically 0.05 to 0.07 across three levels.

Two reading problems. The text calls Table 1 "the proportion of cases where this decreasing trend holds," but the values look like mean similarities at each level, not proportions. And Table 1 has a fifth synset, institution.n.01, that appears in neither Table 2 nor the appendix's list of four root concepts. The paper's own exception is useful: "animal" is often more similar to related words than "mammal" is, which the author attributes to co-occurrence frequency. That is consistent with the PMI story, which predicts geometry should track co-occurrence, not taxonomy.

![Figure 4 from Tehenan (2025): for TREC questions in the Human class, the distribution of cosine similarity to the fine-label centroid (blue) sits to the right of similarity to the coarse-label centroid (orange).](/imgs/blogs/semantic-geometry-of-sentence-embeddings-fig3.webp)

On TREC the order is checked between fine and coarse centroids. A question should be more similar to its fine-label centroid than to its coarse parent. Table 3 reports how often that holds:

| TREC coarse class | gte | mpnet | MiniLM | e5 |
| --- | --- | --- | --- | --- |
| ABBR | 0.74 | 0.72 | 0.68 | 0.76 |
| DESC | 0.72 | 0.70 | 0.66 | 0.74 |
| ENTY | 0.68 | 0.66 | 0.61 | 0.71 |
| HUM | 0.78 | 0.75 | 0.70 | 0.80 |
| LOC | 0.77 | 0.74 | 0.69 | 0.79 |
| NUM | 0.69 | 0.67 | 0.62 | 0.72 |

Two patterns are stable. The ranking of models is identical in every row (e5, then gte, then mpnet, then MiniLM), and the broad, heterogeneous ENTY class is lowest everywhere. The histogram shows the effect and its limit at once: the blue mass shifts right, but the two distributions overlap heavily.

There is a subtlety the paper does not discuss. A fine centroid is averaged over fewer, more similar sentences than its coarse parent, so a sentence will usually be closer to the fine one for purely statistical reasons. A shuffled-label control would tell us how much of the 0.61 to 0.80 is geometry and how much is averaging.

### Prototypes versus a linear probe

The practical test compares a training-free classifier against a trained one on TREC. For each class, KMeans with $k = 3$ finds three centroids over normalized embeddings; each is normalized and stored in a prototype bank, and a question gets the label of its nearest prototype by cosine. The baseline is multinomial logistic regression on the same embeddings with an 80/20 stratified split.

| Method | Coarse accuracy | Fine accuracy | Training |
| --- | --- | --- | --- |
| Multi-prototype centroids (k = 3) | 0.792 | 0.714 | none |
| Linear probe (logistic regression) | 0.885 | 0.712 | gradient descent |

![Redrawn: TREC accuracy for training-free prototypes against a trained linear probe. The probe leads by about nine points on coarse labels; the two are tied on fine labels.](/imgs/blogs/semantic-geometry-of-sentence-embeddings-4.webp)

The fine-label tie is a real and useful result: the geometry is organized enough that three averages per class do as well as a fitted hyperplane. The coarse gap of 9.3 points (author-computed) is also real, and the text's "slightly better" undersells it. The cost claim is that the whole pipeline runs in under 5% of the probe's training time; Appendix D gives centroids $O(Nd + NCd)$ against the probe's $O(T \cdot NCd)$ for $T$ epochs. The paper does not say which of the four encoders this comparison used.

## What is load-bearing, and what may not transfer

- **Normalization and contrastive training.** The PMI reading depends on unit vectors and an InfoNCE-family loss. Embeddings from a decoder LLM's last hidden state, or encoders trained with other objectives, have no such guarantee.
- **Templated WordNet sentences.** "There is a corgi" versus "There is a dog" changes one word. That makes the test clean, but it largely measures how the encoder treats a single lexical substitution, which is closer to word-vector geometry than to sentence composition.
- **Labels you already have.** The centroid method needs a labeled set $S_F$ for each feature. It finds the direction of a feature you named, not features you did not know to look for. That is the opposite trade-off from sparse dictionary learning.

## Critique

What is strong. The framing is clean and practical: inner product as PMI, features as normalized means, membership as projection. It explains why centroid-based zero-shot classification works as well as it does, and it gives practitioners a cheap tool they can run in one pass. The fine-label TREC tie is the paper's best evidence.

What is weak. The theory section is a sequence of propositions and observations with no proofs, so its claims are only as strong as the analogy to word-embedding results. The composition and region sections, which give the paper its title, are not tested at all. The reported evidence has internal inconsistencies: Figure 2's caption contradicts its use, Table 1's description does not match its contents, an extra synset appears and disappears, and promised confidence intervals are missing. The abstract categories, the case where interpretability would be most valuable, are where the predictions fail.

Missing ablations. A random-direction or shuffled-label control for every centroid test. A comparison against a non-contrastive encoder, which should break the PMI story if it is right. Even one composition experiment, such as retrieving "America" sentences with the sum of the two continent directions.

**What would change my mind.** If someone estimated PMI from the training pairs of an open encoder and found it correlates with embedding dot products at, say, above 0.7 on held-out pairs, and also showed that the summed "North America" plus "South America" direction retrieves America sentences better than either part alone, I would upgrade this from a suggestive frame to a working theory. If shuffled labels gave TREC hierarchy scores near the reported 0.61 to 0.80, I would conclude the hierarchy result is mostly an averaging artifact.

## References

- Tehenan, M. (2025). *Semantic Geometry of Sentence Embeddings*. Findings of the Association for Computational Linguistics: EMNLP 2025, pages 11993 to 12004. [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.641/), [PDF](https://aclanthology.org/2025.findings-emnlp.641.pdf). Read from the venue PDF.
- Code: `matthieu-perso/semantic-geometry` on GitHub; data: `matthieunlp/semantic-geometry` on Hugging Face (as listed in the paper).
- Mardia, K. V. and Jupp, P. E. (2009). *Directional Statistics*. Wiley. Source of the vMF maximum-likelihood result used in Proposition 4.1.
- Related on this site: [The Geometry of Categorical and Hierarchical Concepts in LLMs](/blog/paper-reading/ai-interpretability/the-geometry-of-categorical-and-hierarchical-concepts-in-large-language-models), [Hierarchical Concept Geometry Emerges from Word Co-occurrence](/blog/paper-reading/ai-interpretability/hierarchical-concept-geometry-in-language-representations-emerges-from-word-co-o), [From Directions to Regions](/blog/paper-reading/ai-interpretability/from-directions-to-regions-decomposing-activations-in-language-models-via-local).
