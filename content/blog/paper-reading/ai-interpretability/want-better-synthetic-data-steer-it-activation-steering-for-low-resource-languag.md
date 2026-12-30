---
title: "Want Better Synthetic Data? Steer It: Activation Steering for Low-Resource Language Generation"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How adding one direction to an LLM's residual stream changes the synthetic training data it writes in 11 languages, and how much of the reported gain survives a closer read of the tables."
tags: ["paper-reading", "activation-steering", "synthetic-data", "low-resource-languages", "representation-engineering", "multilingual", "interpretability", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Want Better Synthetic Data? Steer It: Activation Steering for Low-Resource Language Generation"
  authors: "Jan Cegin, Daniil Gurgurov, Yusser Al Ghussin, Simon Ostermann"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.1290/"
---

> [!tldr]
> - **Claim:** adding a fixed direction to a model's hidden states while it writes synthetic data improves classifiers trained on that data, in 11 languages, mostly without any few-shot examples.
> - **Two directions:** *Language* (target language minus the other ten) and *Quality* (human-written text minus its back-translation). Early layers (about 21% depth) work best for Quality.
> - **Headline:** with strength tuned per case, the mean gain is roughly ${2}$ to ${3}$ F1 points.
> - **Surprise:** in Llama models the two directions are often exact opposites, and both still help.
> - **Where it weakens:** use one strength per layer and the mean gain falls by a third to two thirds. There is no random-direction control.

This is a reading of the EMNLP 2026 main-conference version in the [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1290/) (28 pages with appendices). Counts and averages marked "author-computed" are mine, recomputed from the paper's result tables. Code is listed by the authors at `github.com/kinit-sk/steering-synth-gen`; I did not run it.

## The problem: data for languages that have little of it

Suppose you need a sentiment classifier for Sundanese or Maltese. You have a small human-labelled test set and almost nothing to train on. A common move is to ask a large model to write the training set, then fine-tune a small encoder on it.

Large models are often better at *writing* examples in such a language than at classifying them, which the paper cites as motivation. The strongest recipe in prior work is few-shot prompting: put a handful of human examples in the target language into the prompt.

That recipe has two costs. The examples are processed on every generation call, so inference gets more expensive. The model also tends to copy the examples' wording and topics, which the authors call lexical anchoring.

*Activation steering* offers a different lever. You leave the prompt alone and nudge the model's internal numbers while it generates. Think of a choir director who does not hand out a recording to imitate, but raises one hand so that everyone sings a little brighter.

The paper asks whether that nudge can improve synthetic data in 11 languages: Danish, German, Czech, Slovak, Slovenian, Amharic, Hebrew, Maltese, Indonesian, Javanese and Sundanese.

## Background: what a steering vector is

A transformer processes a sentence layer by layer. After each block, every token has a vector of a few thousand numbers called the *residual stream*. Later layers read it and add to it.

Many properties of text turn out to correspond to *directions* in that space. If you average the residual vectors for two groups of texts that differ in one property and subtract one average from the other, the result tends to point along that property. This is the difference-of-means method.

At generation time you add that direction back in. In symbols:

$$
h'_{l,t} = h_{l,t} + \alpha \, \hat{v}_l
$$

Here $h_{l,t}$ is the residual vector at layer $l$ and token $t$, $\hat{v}_l$ is a steering vector of length one for that layer, $\alpha$ is the strength, and $h'_{l,t}$ is what the next layer receives.

A toy example makes the arithmetic concrete. Say $h = (3, 1)$, $\hat{v} = (0.6, 0.8)$ and $\alpha = 2$. Then $h' = (4.2, 2.6)$. The token's state has moved two units along the chosen direction and none across it.

The method fails when the property is not roughly linear, or when the difference between your two groups also includes something you did not intend. That second failure matters a lot here.

For a related example of a linear readout picking up the wrong property, see [linear probes detect task format, not reasoning mode](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta).

## The two vectors

![Two ways to get a steering direction: Language vector and Quality vector drawn as arrows between cluster means](/imgs/blogs/want-better-synthetic-data-steer-it-activation-steering-for-low-resource-languag-1.webp)

The paper builds two kinds of direction, both from the same source texts: FLORES, a set of professionally translated parallel sentences, and BOUQUET, a second human-authored multilingual set.

### Language vectors: one language against the rest

The first direction targets linguistic identity. For each layer $l$ and language $L$, average the residual vectors over all non-padding tokens to get a centroid $\mu_{l,L}$. Then subtract the average of the other centroids:

$$
v_{l,L} = \mu_{l,L} - \frac{1}{|\mathcal{L}| - 1} \sum_{L' \neq L} \mu_{l,L'} , \qquad \hat{v}_{l,L} = \frac{v_{l,L}}{\lVert v_{l,L} \rVert_2}
$$

$\mathcal{L}$ is the set of 11 languages, so the sum runs over ten others. The final division rescales the vector to length one, so that $\alpha$ means the same step size across layers and languages.

The analogy is a passport photo minus the average face. What is left is what makes this language distinct. Because FLORES sentences are translations of each other, meaning mostly cancels.

The extraction tool is TransformerLens, and activations come straight from the residual stream with no training.

### Quality vectors: human text against its own back-translation

The second direction is the new idea, and the authors state it is the first use of such vectors. The goal is to isolate "reads like a person wrote it".

To get the contrast, they take each human sentence and back-translate it with the small NLLB-200 600M distilled model. Each sentence goes into English, then Chinese, back to English, and back to the source language. The result says roughly the same thing with the flattened phrasing of machine output.

$$
v_{l,L,\text{qual}} = \mu_{l,L,\text{good}} - \mu_{l,L,\text{bad}}
$$

Here $\mu_{l,L,\text{good}}$ is the token-averaged activation over human text in language $L$, and $\mu_{l,L,\text{bad}}$ is the same over the back-translated text. It is normalised to length one like the Language vector.

![Figure 1 from Cegin et al. (2026): building a German Quality vector from human-written and back-translated text, then steering generation with it](/imgs/blogs/want-better-synthetic-data-steer-it-activation-steering-for-low-resource-languag-fig1.webp)

The analogy is comparing a book with a photocopy of a photocopy. Whatever the copying destroyed is what you want to add back. It fails if the copying also changes something mechanical, such as sentence length, punctuation or token counts. Those differences land in the vector too.

The authors tried extra corruptions such as random token swaps and dropped them, because a linear probe already separated the two classes well enough.

### The probe check

Before steering, they test whether "human versus back-translated" is linearly readable at all. They mean-pool each sentence's activations, train a logistic regression per layer on an 80/20 split, and measure accuracy.

![Figure 2 from Cegin et al. (2026): linear probe accuracy by layer for Gemma 2 and Llama 3.1 models](/imgs/blogs/want-better-synthetic-data-steer-it-activation-steering-for-low-resource-languag-fig2.webp)

All four models sit well above the 0.5 chance line from the first layer. Gemma 2 9B peaks at about 0.75 (layer 17), Gemma 2 27B at about 0.76 (layer 22), and Llama 3.1 70B holds about 0.77 across layers 35 to 40.

I would describe this as a moderate signal rather than a high one. One sentence in four is still misclassified, and a probe can reach that level from surface cues alone. A probe also shows that information is *present*, not that pushing along its direction changes behaviour.

## The experiment

The design is a large grid. Four instruction-tuned generators are used: Gemma 2 9B and 27B, and Llama 3.1 8B and 70B. Each is steered at about 21%, 48% and 74% of its depth, which the paper calls early, middle and late.

Strengths differ by family. Gemma uses $\alpha \in \{25, 50, 75, 100\}$, while Llama uses $\alpha \in \{1, 2, 3, 4\}$ because higher values made Llama repeat itself or output nothing. The authors attribute Gemma's tolerance to its logit soft-capping, query-key normalisation and larger residual norms.

For each combination of model, language, layer, strength and task, the model writes a dataset. Sentiment (binary) gets 50 samples per label and topic classification (SIB-200) gets 20 per label. These are small training sets, on the order of a hundred or so examples.

A small encoder, XLM-R base, is then fine-tuned on each dataset 20 times with different seeds and scored on human test data by F1. Two baselines are used: zero-shot prompting and five-shot prompting with human examples, both unsteered.

The authors report ${2112}$ generation combinations and about 500 GPU hours in total. The strength $\alpha$ is chosen per cell by validation loss, where a cell is one model, language, layer, method and task.

## Results: what the tables say

The main tables give the F1 difference from the unsteered baseline, averaged over the two tasks. Here is the pattern, with 44 cells (4 models times 11 languages) in every row.

| Setting and vector | Early | Middle | Late | Mean gain, all 132 cells |
|---|---|---|---|---|
| Zero-shot, Language | 37 of 44 positive | 39 of 44 | 40 of 44 | 2.63 |
| Zero-shot, Quality | 43 of 44 | 41 of 44 | 41 of 44 | 2.80 |
| Few-shot, Language | 34 of 44 | 37 of 44 | 43 of 44 | 1.95 |
| Few-shot, Quality | 43 of 44 | 36 of 44 | 38 of 44 | 1.94 |

All four rows are author-computed from the paper's Tables 1 and 2.

The text reports the same counts as percentages, with two exceptions. It gives 86.36% for early-layer Language steering in zero-shot, where the table gives 37 of 44 (84.1%). It gives 95.45% for middle-layer Quality steering, where the table gives 41 of 44 (93.2%). Neither changes a conclusion.

Three things hold up well. Most cells are positive in both settings. Zero-shot gains are larger than few-shot gains, which the authors read as demonstrations already doing part of the job. And early layers are clearly best for Quality vectors in zero-shot, with a mean gain of 3.27 against 2.57 and 2.56 (author-computed).

One claim is weaker than the wording. The paper says Quality "consistently outperformed" Language in zero-shot. Cell by cell, Quality wins 73 of 132, and the means are 2.80 against 2.63. In the few-shot setting the means are 1.94 and 1.95, so they are tied on average (author-computed).

Language steering also shows no early-layer advantage. In few-shot it is best at the late layer by count, the reverse of Quality.

### Who benefits

Gains are very uneven across languages.

![Mean zero-shot F1 gain by language as sorted horizontal bars, Slovak highest and Hebrew lowest](/imgs/blogs/want-better-synthetic-data-steer-it-activation-steering-for-low-resource-languag-4.webp)

Slovak (5.89), Amharic (4.76) and Slovenian (4.05) gain the most on average, while Javanese (1.28) and Hebrew (1.27) gain the least (author-computed). The paper names Javanese and Danish as resistant, particularly for Gemma models.

Baselines explain part of the spread. Llama 3.1 8B zero-shot starts at 53.66 F1 on Amharic sentiment and 33.82 on Amharic topic, so there is a lot of room. Its largest zero-shot gain, 13.13 points at layer 7 with Quality vectors, is on Amharic.

The few-shot baseline is not uniformly stronger than zero-shot, which complicates the "demonstrations saturate the effect" story. For Gemma 2 27B sentiment, the average is 69.94 with five shots and 71.60 without. For topic it is 69.41 with and 60.12 without.

## How much depends on picking the strength

In the main tables, $\alpha$ is tuned separately for every language, task, layer and model using a validation set. The paper also reports what happens with a single $\alpha$ per layer, method and generator, which is what you would do without a validation set in your language.

![Grouped bars comparing mean F1 gain with strength chosen per cell versus one strength per layer](/imgs/blogs/want-better-synthetic-data-steer-it-activation-steering-for-low-resource-languag-3.webp)

| Setting and vector | Per-cell strength | One strength per layer | Retained |
|---|---|---|---|
| Zero-shot, Language | 2.63 | 1.19 | 45% |
| Zero-shot, Quality | 2.80 | 1.56 | 56% |
| Few-shot, Language | 1.95 | 0.57 | 29% |
| Few-shot, Quality | 1.94 | 0.63 | 32% |

These means are author-computed from Tables 1, 2, 14 and 15. The authors themselves note that the number of positive cases falls by about 20% to 30% and that a validation split matters.

The magnitude drop is the more important number. In the few-shot setting, early-layer Quality steering still averages 1.15 points, but middle-layer Quality falls to 0.23 with only 21 of 44 cells positive (author-computed). That is indistinguishable from a coin flip.

The paper also does not fully specify how the single value is picked; Table 15 says it is chosen "as the sum of differences". If those differences are test-set differences, the per-layer numbers would be somewhat optimistic too.

There is a practical catch. A low-resource setting is defined by scarce labelled data, and per-cell tuning needs labelled validation data plus four generation runs and their classifier trainings.

## Diversity: up in many places, not everywhere

The authors measure four properties of each generated dataset:

- **Lexical diversity:** unique character trigrams divided by all trigrams.
- **Embedding diversity:** mean pairwise cosine distance within a label, averaged over labels, using Qwen3-Embedding-4B.
- **Isocontour radius:** the 90th percentile of distance from the dataset centroid.
- **Homogeneity:** a kernel density score over pairwise similarities.

The embedding one is the easiest to read. For a label $g$ with $n_g$ samples and embeddings $e_i$:

$$
D_{\text{emb}} = \frac{1}{|G|} \sum_{g \in G} \frac{2}{n_g (n_g - 1)} \sum_{i \lt j} \big( 1 - \cos(e_i, e_j) \big)
$$

$G$ is the set of labels. Three reviews with pairwise cosines of 0.9, 0.8 and 0.7 give a diversity of $(0.1 + 0.2 + 0.3)/3 = 0.2$ for that label.

![Table 3 from Cegin et al. (2026): relative change in four diversity metrics by model, vector and layer, zero-shot and few-shot](/imgs/blogs/want-better-synthetic-data-steer-it-activation-steering-for-low-resource-languag-fig4.webp)

The abstract says early-layer steering "consistently improves the diversity". Table 3 supports that for the two smaller models in zero-shot, where Llama 3.1 8B at layer 7 gains 69% in lexical and 68% in embedding diversity with Language vectors.

It does not support it everywhere. Gemma 2 27B's embedding diversity is negative in all 12 cells, both prompt settings. Llama 3.1 8B with Quality vectors at layer 15 loses 45% in few-shot. The body text does acknowledge the Gemma 27B and few-shot exceptions.

One row deserves suspicion. Llama 3.1 70B with Language vectors at layer 17 shows embedding diversity up 55% and lexical diversity down 29% in zero-shot. In the paper's LLM-judge table, the same configuration has the worst quality drop: fluency down 10.6%, language adherence down 5.5% and label adherence down 8.3%.

Text that drifts off-language or off-label is also spread out in embedding space. My reading is that diversity scores are only interpretable next to a validity score, and this row shows why.

The homogeneity metric has a related ambiguity. The appendix says a higher score signals imbalance and tight clustering, while the main text treats higher homogeneity as a sign that the added diversity stays coherent. I would not lean on that column.

### The judge's verdict

Gemma 3 27B rated fluency, label adherence and language adherence. Steering mostly leaves them flat or slightly worse. Quality steering at early layers produces small decreases, which the authors describe as noisier but still valid samples, and report as not significant.

The clearest gains are for Llama 3.1 8B with Quality vectors in zero-shot, where fluency rises at all three layers (2.0% to 6.0%). So a "Quality" vector does not generally make text that a judge rates as higher quality. The paper notes that an LLM judge can produce invalid annotations.

## The most interesting result: opposite directions

The authors compare the two vectors with cosine similarity, which is $1$ for the same direction, $0$ for unrelated and $-1$ for opposite:

$$
\cos(\hat{v}^{\text{lang}}_{l,L}, \hat{v}^{\text{qual}}_{l,L}) = \hat{v}^{\text{lang}}_{l,L} \cdot \hat{v}^{\text{qual}}_{l,L}
$$

The dot product is enough because both vectors have length one.

![Figure 3 from Cegin et al. (2026): heatmaps of cosine similarity between Language and Quality vectors per layer and language, Gemma 2 above and Llama 3.1 70B and 8B below](/imgs/blogs/want-better-synthetic-data-steer-it-activation-steering-for-low-resource-languag-fig3.webp)

Read the printed numbers rather than the colours. The colour bar runs from 0 to 1, so every negative value is painted the same dark purple, whether it is $-0.01$ or $-1$.

In Llama models the values are extreme. At layer 17 of the 70B model, Czech and German are at $-1$, Amharic at $0.99$, and Hebrew and Maltese at $1$. Gemma 2 is much milder, with many values between $-0.4$ and $0.4$, although Gemma 2 27B reaches $-0.96$ for Indonesian at layer 22.

![Number line of Language-Quality cosine for Llama 3.1 70B layer 17, values piled at both ends, with a German example](/imgs/blogs/want-better-synthetic-data-steer-it-activation-steering-for-low-resource-languag-2.webp)

The authors conclude that Quality vectors are not tied to a specific language, that the Semitic languages (Amharic, Hebrew, Maltese) form a positive cluster, and that the sign explains the volatility of Language steering.

The arithmetic implies something stronger. At a cosine of $-1$, Language steering with strength $\alpha$ is the *same intervention* as Quality steering with strength $-\alpha$. For German on Llama 3.1 70B at layer 17, the Language vector gives $+2.62$ F1 and its near-exact negation gives $+1.87$ (zero-shot, best strength per cell).

So pushing one way helps, and pushing the opposite way also helps. Under the simple story ("this direction means German", "that direction means human-like"), at most one of those should work.

The positive-cosine cells give a second useful check. Where the two vectors are nearly identical, any difference between the two methods' scores comes from strength choice and sampling.

| Cell (zero-shot, early layer) | Cosine | Language gain | Quality gain |
|---|---|---|---|
| Llama 70B, Amharic | 0.99 | 3.47 | 5.41 |
| Llama 70B, Hebrew | 1.00 | 1.32 | 1.56 |
| Llama 70B, Maltese | 1.00 | 1.91 | 2.46 |
| Llama 8B, Maltese | 0.99 | 4.49 | 5.38 |

The gaps run from 0.24 to 1.94 points (author-computed from Table 1 and Figure 3). The average advantage claimed for Quality over Language is 0.17 points, well inside that spread.

### A hypothesis about the geometry

This part is my speculation and the paper does not test it. Cosines of $\pm 1$ between two differently built difference vectors suggest that both are dominated by one shared direction, with only the sign varying.

A token-averaged mean has a known weakness. If one special token, such as the beginning-of-sequence token, has a very unusual activation, then a text of $n$ tokens carries that activation with weight $1/n$. The difference between two groups then partly measures the difference in their average $1/n$.

Amharic, Hebrew and Maltese are plausible candidates for long token sequences per sentence under these tokenisers, which would put them on one side of the sign split. The paper does not say whether the special token was excluded. Printing token counts and recomputing the vectors without that token would settle it in an afternoon.

## What is load-bearing, and what may not transfer

For practitioners, the usable core is small. Build a difference-of-means vector from parallel human text and its degraded copy, add it at an early layer, try a few strengths, and check on held-out data in your target language.

Several parts of the setup limit how far the numbers travel:

- **Small synthetic sets.** With 50 generated examples per sentiment label and 20 per topic label, one odd dataset can move F1 a lot.
- **Tuned strength.** Much of the gain depends on a per-language validation set.
- **Two classification tasks.** The authors list this as a limitation; nothing here tests translation, QA or dialogue.
- **Unpredictable settings.** The authors state that they have no way to predict the best layer and strength in advance, and Gemma and Llama strengths differ by more than an order of magnitude.

Cost is also mixed. Steering at inference is cheap compared with carrying five examples in every prompt. Finding the setting took four strengths per cell, each followed by 20 classifier trainings.

## Critique

**What is strong.** The grid is broad: four generators, 11 languages, three depths, two prompt styles, with per-task tables and significance marks in the appendix. The downstream metric is measured on human test data, which is harder to fool than a judge. Reporting the single-strength results is to the authors' credit, since they shrink the headline.

**Missing control: a random direction.** This is the ablation I most want. Add a random unit vector at the same layer and strengths, tune it the same way, and report the same tables. If random directions also give a point or two of F1 and more diversity, the gain is from perturbing the model, not from language or quality.

The opposite-direction result makes this live. A related control is to flip the sign of each vector. Neither appears in the paper.

**Significance measures the wrong noise.** The Mann-Whitney U test compares 20 classifier seeds on one generated dataset against 20 on another. It does not include variation from generating the data again. Two unsteered datasets drawn with temperature 0.8 could also differ "significantly" under this test, and the paper does not report how often.

**Selection has more chances on one side.** Each steered cell picks the best of four strengths by validation loss, while the baseline is a single dataset. The choice is made on validation data, so this is legitimate as a method. It still means that part of the gain could come from having four dataset draws to choose between, which a four-seed baseline would isolate.

**Back-translation is one definition of bad.** The Quality vector captures what one 600M model destroys across one particular round trip. The authors say they did not explore other translators or numbers of rounds.

**What would change my mind.** If a random or sign-flipped vector, tuned over the same four strengths and compared against a four-draw baseline, stayed near zero while Quality steering kept about 2 points, I would accept that the direction carries the effect. If generation were repeated several times per cell and the gains stayed larger than the spread between draws, I would trust the significance counts.

## Where this sits

The paper is a useful application study of steering outside English: the question is not whether a vector changes outputs, but whether the changed outputs train a better model. Few steering papers go that far. For work on choosing *where* and *how much* to steer, see [fine-grained activation steering](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more). For how representation quality shifts with depth, see [layer by layer](/blog/paper-reading/ai-interpretability/layer-by-layer-uncovering-hidden-representations-in-language-models).

My takeaway: early-layer nudges do tend to help synthetic data in these experiments, by a modest amount that depends heavily on tuning. The evidence that the vectors work *because of what they are named after* is not yet there.

## References

- Jan Cegin, Daniil Gurgurov, Yusser Al Ghussin, Simon Ostermann. [Want Better Synthetic Data? Steer It: Activation Steering for Low-Resource Language Generation](https://aclanthology.org/2026.emnlp-main.1290/). EMNLP 2026, pages 29385 to 29412.
- Authors' code: `github.com/kinit-sk/steering-synth-gen` (as printed in the paper).
- On this site: [Linear probes detect task format, not reasoning mode](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta).
- On this site: [Fine-grained activation steering](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more).
- On this site: [Layer by layer: uncovering hidden representations](/blog/paper-reading/ai-interpretability/layer-by-layer-uncovering-hidden-representations-in-language-models).
