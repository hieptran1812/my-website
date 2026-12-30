---
title: "Parts of speech in SAE latent space: recoverable, compact, and not one feature per tag"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How a 498-latent slice of a LLaMA-3-8B sparse autoencoder carries the 17 universal POS tags, what the coverage and co-activation metrics actually measure, and where the evidence is thinner than the headline."
tags: ["paper-reading", "ai-interpretability", "sparse-autoencoders", "probing", "part-of-speech", "linguistics", "llama-3", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Parts-of-Speech as Emergent Categories in SAE Latent Space"
  authors: "Alessandro Bondielli, Lucia Passaro, Serena Auriemma, Alessandro Lenci"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.2656/"
---

> [!tldr]
> - **Claim.** In a sparse autoencoder (SAE) on LLaMA-3-8B, part-of-speech (POS) information is easy to recover, but no tag lives in one latent. Each is held by a small group, from 4 latents for coordinating conjunctions to 82 for the leftover tag `X`.
> - **Why it matters.** POS tags are a clean, hand-annotated category system, so they test whether "one latent, one concept" holds for something linguists already defined.
> - **Most surprising number.** A union of 498 latents out of 131,072 supports 17-way POS classification about as well as the full SAE code.
> - **Where it gets weak.** A probe on raw word embeddings, which have no context, ties the SAE probe. And each tag's latents also fire on many other tags.

Ask an engineer what a sparse autoencoder gives you and you will often hear "one feature per concept". This paper, from the Computational Linguistics Lab at the University of Pisa, puts that hope against a test case where the concepts are not up for debate: nouns, verbs, determiners and the other universal POS tags.

The answer is a useful middle ground. The information is there and it is concentrated, but it is spread across groups that overlap with each other. I will go through how they measured that, then spend some time on what the metrics do and do not show.

## The question: where does a category live?

A language model turns each token into a long vector of numbers. That vector carries grammar, meaning, position and much else at once. A **probe** (a small classifier trained on those vectors) can tell you whether some property is readable from them.

Probing has a known blind spot. A high score says the information is present. It does not say whether it sits in one direction, a handful, or thousands.

An SAE is meant to help with exactly that. It rewrites the dense vector as a very long, mostly zero vector, where each non-zero entry is called a **latent**. The hope is that each latent stands for something a human can name.

The paper asks three questions in order:

| Question | What is measured |
| --- | --- |
| RQ1: is POS recoverable from SAE activations? | One binary probe per tag |
| RQ2: how is it organised? | Which latents the probe leans on, and how many are needed |
| RQ3: is that stable and specific? | The same latents on held-out text and on built sentences |

## The setup: tokens, tags and a 131,072-wide code

### The data

The natural corpus is the GUM treebank from Universal Dependencies (UD): 14,353 sentences and 252,284 tokens across genres such as academic text, blogs, legal writing, news and social posts. It uses all 17 universal POS tags. The training split is used to find latents and the test split is held back.

There is also a small controlled set of 180 lexical items: 160 nouns (animate and inanimate, singular and plural) and 20 high-frequency verbs. Each goes into a frame such as "There is a dog", "I see the dog", "I have a dog" or "I walk". Variants add an adjective or adverb, then punctuation.

### The model and the autoencoder

The model is LLaMA-3-8B. The SAE is the public EleutherAI checkpoint `sae-llama-3-8b-32x`, read from the residual stream of layer 30, which the authors describe as the last layer before the output.

The expansion factor is 32, so the code width is the hidden size times that factor:

$$
m = d_{\text{model}} \times 32 = 4096 \times 32 = 131072
$$

Here $d_{\text{model}}$ is the width of the model's hidden vector and $m$ is the number of latents. The paper says the SAE follows the TopK design of Gao and coauthors, released through the Sparsify library. In a TopK autoencoder, the encoder keeps only the largest few activations:

$$
a(t) = \mathrm{TopK}\big(\mathrm{ReLU}(W_{\text{enc}}\,(h_t - b) )\big)
$$

The symbols are these: $h_t \in \mathbb{R}^{4096}$ is the residual vector for token $t$, $b$ is a learned offset, $W_{\text{enc}} \in \mathbb{R}^{m \times 4096}$ is the encoder matrix, and $a(t) \in \mathbb{R}^{m}$ is the sparse code. This is the standard TopK form; the paper does not restate it, and it does not report the value of K it used.

A toy example: if the four pre-activations are (0.2, 3.1, 0.0, 1.4) and K is 2, the code is (0, 3.1, 0, 1.4). Everything else is exactly zero, which is what makes "is latent 2 active?" a yes or no question.

Over the treebank, 130,246 latents fire at least once. Those become the columns of a token-by-latent matrix $X$. By my subtraction, only 826 latents never fire.

### Matching subwords to words

Treebank tags are per word, while the model works on subword pieces. The authors align the two by character spans and keep the **leftmost** overlapping piece as the word's representation.

Their reason is that the word's identity first becomes available there, and that averaging might dilute it with continuation pieces. It is a defensible choice, but it has a consequence: for a long word, the model has not yet read the suffix when the code is taken. A suffix such as "-ness" or "-ly" is often the best clue to the tag. The paper does not compare against last-subword or mean pooling.

## Step 1: can a linear probe read the tag?

For each of the 17 tags, the authors train a one-vs-rest logistic regression on the sparse vectors: this tag against all others. They use an L1 penalty with C = 0.1, balanced class weights and 5-fold cross-validation.

The L1 penalty is the important part. It adds the sum of absolute weights to the loss, which pushes most weights to exactly zero:

$$
\min_{\beta,\,\beta_0}\; \lVert \beta \rVert_1 + C \sum_{i} w_{y_i} \log\!\big(1 + e^{-y_i (\beta^{\top} x_i + \beta_0)}\big)
$$

Here $x_i$ is the sparse code of token $i$, $y_i$ is +1 for the target tag and −1 otherwise, $\beta$ holds one weight per latent, $\beta_0$ is the intercept and $w_{y_i}$ upweights the rarer class. Smaller C means a stronger penalty relative to the fit.

Why L1 and not L2? With 130,246 candidate inputs, an L2 penalty would leave nearly every weight small but non-zero. L1 does the feature selection for you, so "which latents matter" has a readable answer.

![Figure 2 from Bondielli et al. (2026): one-vs-rest F1 per POS tag with 5-fold cross-validation, coloured by open, closed and other classes, with token support](/imgs/blogs/parts-of-speech-as-emergent-categories-in-sae-latent-space-fig1.webp)

Most tags are recovered well. Punctuation is near the top, followed by pronouns, conjunctions, determiners and nouns. Nouns and verbs are the strongest open classes.

The tail is worth reading carefully. `SYM`, `SCONJ`, `INTJ` and `X` are clearly worse, with `X` far below the rest (I read it from the chart as somewhere near 0.1 to 0.2 F1). The support bars show these are mostly rare tags, so difficulty and scarcity are tangled together.

### Is it just word identity?

A probe could score well by memorising words. To check, the authors run a **control task** in the style of Hewitt and Liang: give every word type a random POS tag, then retrain. A probe that only remembers words should fit the random tags as well as the real ones.

It does not. The control reaches 0.54 accuracy and 0.42 macro F1, against 0.88 accuracy for the real probe. That is a 34-point gap in accuracy.

One typo to flag: the text gives the real probe's figures as "0.88/0.97", while Table 2 lists the SAE probe at 0.88 accuracy and 0.78 macro F1. It also quotes a "34–37 point" gap. With 0.78 and 0.42 the macro F1 gap is 36 points, so 0.97 looks like an error.

### The baseline that matters more

The same section compares the SAE probe with probes on dense vectors.

![A grouped bar chart comparing SAE latents, raw layer 30, raw layer 0 embeddings and the random-label control on accuracy and macro F1](/imgs/blogs/parts-of-speech-as-emergent-categories-in-sae-latent-space-2.webp)

| Probe input | Accuracy | Macro F1 |
| --- | --- | --- |
| SAE latents | 0.88 | 0.78 |
| Raw layer 30 residual | 0.92 | 0.84 |
| Raw layer 0 (embeddings) | 0.88 | 0.78 |
| Control: random tag per word type | 0.54 | 0.42 |

The embedding layer has seen no context at all, and it ties the SAE probe to two decimals. So on GUM, most of what a linear model needs for POS is already in the identity of the word.

That does not contradict the control. Real tags are a regular function of word form (similar words share a tag), while random tags are not. But it does mean a high SAE probe score, on its own, is weak evidence that the SAE has built an abstract grammatical category.

The authors are upfront that they do not claim SAEs probe better. Their claim is that the SAE decomposes the signal and lets you point to where it sits. They also note the SAE route uses about 8 times fewer features, which matches 4,096 divided by 498.

This fits the broader pattern in [the sparse probing study by Kantamneni and coauthors](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing), where SAE latents did not consistently beat simple baselines.

## Step 2: how many latents does a tag need?

### Salience

For each tag, rank the latents by their probe coefficient and keep only the positive ones. A positive weight means "this latent firing raises the probability of this tag".

The number of non-zero weights differs a lot between classifiers: 10,043 for `NOUN`, 7,404 for `VERB`, 645 for `CCONJ`, 460 for `SYM`. Open classes generally have more. These counts include both signs, and they are far too large to call a compact group. The next step shrinks them.

### Coverage

Take the top $k$ latents for tag $c$, call that set $L_c^{(k)}$, and ask what fraction of tokens with tag $c$ activates at least one of them:

$$
\mathrm{Cov}_c(k) = \frac{1}{|T_c|} \sum_{t \in T_c} \mathbf{1}\Big[\exists\, \ell \in L_c^{(k)} : a_\ell(t) \gt 0\Big]
$$

Here $T_c$ is the set of tokens whose gold tag is $c$, $a_\ell(t)$ is the activation of latent $\ell$ on token $t$, and $\mathbf{1}[\cdot]$ is 1 when the condition holds. The group size is the smallest $k$ that reaches the threshold $\tau$:

$$
k_c^{\star} = \min\{k \in \mathbb{N} : \mathrm{Cov}_c(k) \ge \tau\}, \qquad \tau = 0.95
$$

![A toy grid showing five noun tokens and three ranked latents, with coverage rising from 60 to 80 to 100 percent as latents are added](/imgs/blogs/parts-of-speech-as-emergent-categories-in-sae-latent-space-1.webp)

In the toy above, the best latent hits three of five nouns. Adding the second reaches four, and the third reaches all five. With a 95% target, this toy tag has a group of three. The activations are invented to show the counting rule.

Notice what coverage rewards. It only asks whether something in the group fired. It never asks what else that latent fires on. A latent that fires on every token in the corpus would give 100% coverage for every tag with $k$ equal to 1. Coverage is a recall measure, and the selectivity question has to be answered separately.

![Figure 4 from Bondielli et al. (2026): the number of top latents needed to cover 95 percent of tokens for each POS tag](/imgs/blogs/parts-of-speech-as-emergent-categories-in-sae-latent-space-fig2.webp)

The spread is about twentyfold. The appendix gives the ratio of $k_c^{\star}$ to the number of non-zero weights, and multiplying that back by the counts recovers the bar heights (author-computed, rounded):

| Tag | Class | $k_c^{\star}$ | Non-zero weights |
| --- | --- | --- | --- |
| `X` | other | 82 | 916 |
| `ADJ` | open | 81 | 8,877 |
| `ADV` | open | 72 | 5,218 |
| `NOUN` | open | 34 | 10,043 |
| `ADP` | closed | 16 | 6,511 |
| `DET` | closed | 11 | 2,647 |
| `PUNCT` | other | 7 | 2,129 |
| `CCONJ` | closed | 4 | 645 |

So nouns need only 34 latents, under 0.4% of the weights their probe used. No tag gets away with one.

The appendix coefficient plots add nuance. `DET`, `CCONJ` and `PRON` each have one dominant latent (with coefficients near 5.5, 4.3 and 2.7), while `ADJ`, `PROPN` and `ADV` are flat. A dominant coefficient still does not mean the single latent covers 95% of tokens.

### Why closed classes are smaller

A **closed class** is a small fixed word list (determiners, conjunctions, pronouns). An **open class** keeps gaining words (nouns, verbs, adjectives).

It is tempting to say the model treats function words as cleaner categories. The authors argue against that reading themselves. If a tag has only a few word forms, a few form-specific latents can cover it with no abstract category involved.

So they read the compactness ordering mainly as a gradient in lexical variety, not as evidence of graded abstraction. I think that is the right call, and it is the most important caveat in the paper.

It also explains the outlier. `X` is the catch-all for foreign words, typos and fragments. It has almost no shared form, so it needs the most latents.

## Step 3: does the compact set still classify?

The authors take the union of all the per-tag groups:

$$
L^{\star} = \bigcup_{c \in C} L_c^{(k_c^{\star})}
$$

where $C$ is the set of 17 tags. This union has 498 latents, and 12% of them belong to two or more tags. Adding my recovered group sizes gives 568 memberships, so the union keeps about 88% of the sum. The appendix reports 87% for this ratio.

A single multinomial logistic regression is then trained on just those 498 columns. It reaches 0.87 accuracy and 0.76 macro F1 in cross-validation, and 0.89 and 0.81 on the train/test evaluation.

Is that only because 498 columns is a lot of columns? The authors test this by keeping a fraction of $L^{\star}$ and filling the rest with random latents.

![A line chart of accuracy and macro F1 as the share of selected latents kept rises from 0 to 100 percent](/imgs/blogs/parts-of-speech-as-emergent-categories-in-sae-latent-space-4.webp)

| Share of $L^{\star}$ kept | Accuracy | Macro F1 |
| --- | --- | --- |
| 0% (all random) | 0.23 | 0.16 |
| 25% | 0.49 | 0.41 |
| 50% | 0.69 | 0.60 |
| 100% | 0.89 | 0.81 |

These are the train/test values. Random latents are close to useless, and quality rises steadily as selected latents come back. That is solid evidence the selection picks out signal.

It is not evidence that the 498 are the only latents that would work. Random draws from 131,072 mostly hit latents that rarely fire on any given token. A stronger control would match activation frequency, or try the second-best 498 by coefficient. The paper does neither.

The parameter sweep in the appendix shows the result barely moves with C. Raising $\tau$ to 0.99 (889 latents) helps a little and lowering it to 0.9 costs a little, so 0.95 is not a knife edge.

One bookkeeping point: the per-tag table for this classifier (Table 7) reports the 0.89 accuracy and 0.81 macro F1 of the train/test row, but its support totals 177,410 tokens. That looks like the size of a training split, not a test split. I would not build on which split it is.

## Step 4: are the groups specific?

This is the part that decides how to read the whole paper.

On the held-out test split, the authors build a 17 by 17 matrix. Entry $M_{c,c'}$ is the fraction of tokens with gold tag $c$ on which at least one latent from the group of $c'$ fires:

$$
M_{c,c'} = \frac{1}{|T_c|} \sum_{t \in T_c} \mathbf{1}\Big[\exists\, \ell \in L_{c'}^{(k_{c'}^{\star})} : a_\ell(t) \gt 0\Big]
$$

The diagonal is recall on unseen tokens. Off the diagonal is one group firing where it should not.

![Figure 6 from Bondielli et al. (2026): heatmap of the probability that each tag's latent group fires on tokens of each gold tag](/imgs/blogs/parts-of-speech-as-emergent-categories-in-sae-latent-space-fig3.webp)

The diagonal holds up. Most values are 0.95 or higher, so the groups chosen on training data still fire on new tokens of their tag. `X` is the main exception at 0.73.

Off the diagonal there is a lot of colour. The adposition group fires on 0.67 of subordinating conjunctions and 0.53 of verbs. The noun group fires on 0.53 of proper nouns and 0.49 of adjectives. The auxiliary group fires on 0.71 of particles. The interjection row is bright nearly everywhere.

The authors give reasonable linguistic readings. Words like "by", "after" and "since" are both prepositions and subordinators. "Drink" is a verb and a noun. UD tags pragmatic uses of "like", "well" or "God" as interjections.

### What distinctiveness measures

To summarise the overlap they define a distinctiveness score:

$$
D(c) = \frac{M_{c,c}}{\sum_{c' \in C} M_{c,c'}}
$$

It averages 0.27 with a standard deviation of 0.07, against a uniform baseline of 1/17, about 0.06.

The paper glosses $D(c) = 1$ as "the latents of $c$ fire exclusively on $c$ tokens". The formula as written says something else. The sum runs over $c'$, the **groups**, with the gold tag $c$ fixed. So it is a row sum: of everything that fires on $c$ tokens, how much is $c$'s own group. Exclusivity of a group would need the column sum.

![A four by four excerpt of the co-activation matrix with the adjective row and adjective column outlined separately](/imgs/blogs/parts-of-speech-as-emergent-categories-in-sae-latent-space-3.webp)

I checked which one the reported numbers use. Summing the `ADJ` row of the heatmap gives about 3.1, and 0.94 divided by 3.1 is 0.30, which matches the published 0.305. Summing the `ADJ` column gives about 4.1, or a score of 0.23. So the table follows the formula, and the prose gloss is the part that is off (my reading of the heatmap values).

The row version has a plain meaning. Dividing recall by distinctiveness gives the expected number of tag groups that fire on one token (author-computed from Table 8):

| Gold tag | Recall | D(c) | Groups firing per token |
| --- | --- | --- | --- |
| `ADP` | 0.981 | 0.350 | about 2.8 |
| `ADJ` | 0.944 | 0.305 | about 3.1 |
| `X` | 0.727 | 0.122 | about 6.0 |
| `INTJ` | 0.924 | 0.093 | about 9.9 |

Even the best tags light up almost three groups per token. A group is evidence for its tag only in combination with what else is or is not firing, which is what the multinomial classifier learns and the coverage view hides.

## The controlled sentences

On the built sentences, the authors treat "group fires" as a multi-label prediction. Averaged over 12 templates, recall is 0.937 and precision is 0.192. From those two numbers, roughly five tag groups fire per token (my division, which treats the averaged figures as pooled ones).

![Figure 7 from Bondielli et al. (2026): latents from the compact set active per POS tag as adjectives, adverbs and punctuation are added to template sentences](/imgs/blogs/parts-of-speech-as-emergent-categories-in-sae-latent-space-fig4.webp)

Each square above is one latent from $L^{\star}$ that fires on at least a quarter of a template's examples. Orange marks latents that appear once an adjective or adverb is added, and teal marks those that appear with punctuation.

The pattern is largely additive. Adding "loyal" to "There is a dog" switches on more adjective latents, and adding a full stop switches on punctuation latents. Some adjective latents are already on with no adjective present, so "additive" means the count grows, not that the group starts from zero.

One confound deserves more weight than its footnote. Some latents behave like "first token in the sentence" detectors. In the templates, the first token is the pronoun "I". When the authors prepend "1." to every sentence, all the latents that fired on the pronoun move to the number.

That means part of what counted as pronoun evidence in these templates is positional. The authors report this openly. They do not say how many latents in the pronoun group on the natural corpus have the same behaviour.

## Do the findings depend on layer 30?

The appendix repeats parts of the analysis at layers 2 and 15.

| Metric | Layer 2 | Layer 15 | Layer 30 |
| --- | --- | --- | --- |
| Union size | 530 | 501 | 498 |
| Macro F1 on the union | 0.77 | 0.79 | 0.81 |
| Accuracy on the union | 0.87 | 0.88 | 0.87 |
| Distinctiveness, mean | 0.15 | 0.32 | 0.27 |

The union size and classifier quality are flat. The authors conclude that the choice of layer does not drastically change the picture, and describe distinctiveness as stable.

I would not call 0.15 to 0.32 stable: it more than doubles. Layer 2 groups overlap far more than mid-network groups, which is what you would expect if early latents track word form and later ones track use in context. The group sizes also reshuffle a lot: the `ADP` group goes 71, then 35, then 16.

## What I take from it

**Strengths.** The category system is external and hand-annotated, so nothing depends on naming latents from top examples. The pipeline is simple enough to reproduce, the code and activations are released, and there is both a control task and a random-latent control. The authors state the lexical-variety explanation against their own headline.

**Weaknesses.**

- One model, one SAE, one layer for the main results, English only.
- Selection is by probe coefficient, which is predictive and not causal. No latent is ablated or steered, so we do not know the model uses any of them. The authors list this as a limitation.
- Coefficients are compared across latents with different activation scales, with no mention of normalisation. A latent with small activations can earn a large weight.
- There is no dense-vector counterpart to the compactness result. We do not know how few directions of the raw residual, say from principal components or a sparse probe over raw dimensions, would do as well as 498 latents.
- Leftmost-subword pooling is untested against alternatives.

**What would change my mind.** The interesting claim is that the SAE has localised something grammatical, not only word forms. I would believe it if the groups chosen on one set of word types still covered and separated tags on word types held out entirely, and if ablating a group inside the model hurt agreement or parsing behaviour for that tag more than ablating a frequency-matched random group. If coverage collapsed on unseen words, I would read the groups as a lexicon.

### How to use this in practice

If you are looking for a concept in an SAE, the recipe here is cheap and worth copying: probe with L1, rank by positive coefficient, then grow the set until coverage hits your target.

Then add the step that coverage skips. Measure what else each latent in the set fires on, and report the column view as well as the row view. A group with high recall and low precision is a list of correlates, not a detector.

Two related failure modes are worth knowing. [Feature absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders) shows how a general latent can go silent where a more specific one takes over, which would inflate the number of latents a category appears to need. And [the work on multi-dimensional features](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear) shows that some structure is not one direction at all.

## References

- Alessandro Bondielli, Lucia Passaro, Serena Auriemma and Alessandro Lenci. [Parts-of-Speech as Emergent Categories in SAE Latent Space](https://aclanthology.org/2026.emnlp-main.2656/). EMNLP 2026. This post uses the ACL Anthology version.
- Code and data: [github.com/colinglab/pos-sae-latents](https://github.com/colinglab/pos-sae-latents).
- Related on this blog: [Are sparse autoencoders useful? A case study in sparse probing](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing).
- Related on this blog: [Feature splitting and absorption in sparse autoencoders](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders).
