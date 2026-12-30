---
title: "A Universal Vibe: Is There One Informal-Register Direction Across Languages?"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How ten SAE features shared by English, Hebrew and Russian slang in Gemma-2-9B-IT steer formality in nine languages, and how far that supports a universal pragmatic representation."
tags: ["paper-reading", "ai-interpretability", "mechanistic-interpretability", "sparse-autoencoders", "activation-steering", "multilingual-llm", "sociolinguistics", "gemma", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "A Universal Vibe? Finding and Controlling Language-Agnostic Informal Register with SAEs"
  authors: "Uri Z. Kialy, Avi Shtarkberg, Ayal Klein"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.2200/"
---

> [!tldr]
> - **Claim:** Gemma-2-9B-IT has a small set of sparse-autoencoder features for informal language that English, Hebrew and Russian share.
> - **Method:** compare how often each feature fires on a word used as slang versus the same word used literally, then keep the features in the top 100 for all three languages.
> - **Most useful result:** pushing along the 10 shared Layer 20 features moves formality in all nine tested languages, including six that played no part in finding them.
> - **Where it is shaky:** the random-direction control is thin, and feature sets that exclude the target language steer harder than the shared core does.

This post is based on the published EMNLP 2026 proceedings PDF (ACL Anthology, pages 50015 to 50032), appendices included. Numbers I computed myself from the paper's figures or tables are labelled as mine.

## The question: one concept, or many local habits?

Slang is a social signal that says "we are being casual with each other", and each language builds it from different material. The English word for something great and the Russian word for it have no shared history.

So a multilingual model could be doing one of two things. It could keep **local habits**, with separate informal-language detectors for each language. Or it could hold a **shared concept**, one "this is casual talk" signal that every language reads from and writes to.

If register is shared, a single intervention could make a model more or less formal in every language at once, including languages nobody collected data for. The paper probes this with sparse autoencoders and then tests the answer causally by steering.

## The dataset trick: same word, two meanings

The obvious way to study slang is to compare slang sentences with formal ones. That comparison is confounded. A detector could succeed by spotting the word "lit" or "bro", which tells you nothing about register.

The authors close that door with **polysemous** target words, meaning words that have both a plain sense and a slang sense. Native speakers compiled the word lists before any sentences were collected.

| Word | Usage | Example from the paper |
| --- | --- | --- |
| fire | literal | "It says there was a big fire in London 300 years ago." |
| fire | slang | "That movie was straight fire." |
| sick | literal | "I think I better go home before I'm sick." |
| sick | slang | "My car's got fresh 20's, they look sick!" |

Because the identical word appears on both sides, a feature that separates the two classes cannot be keying on the word alone. It has to use context.

The corpus has 8,621 labeled instances of naturally occurring human text, with no synthetic sentences.

| | English | Hebrew | Russian | Total |
| --- | --- | --- | --- | --- |
| Labeled instances | 2,835 | 4,527 | 1,259 | 8,621 |
| Slang | 968 | 1,776 | 538 | 3,282 |
| Literal | 1,857 | 2,751 | 721 | 5,329 |
| Distinct target words | 130 | 18 | 15 | |

Ten inconclusive English instances were dropped, so slang plus literal gives 8,611. Portions of the data arrived with existing labels and the rest were labeled by GPT-4o-mini. A hand check gave precision 0.96 and recall 1.00 on the slang class for English and Russian (50 sentences each), and precision 0.92 and recall 0.98 for Hebrew (100 sentences).

One thing to hold on to: the word lists are very uneven. The five most common words cover 22.6% of English slang instances, but 58% of Russian and 78.5% of Hebrew. The Hebrew result is in large part a result about a handful of Hebrew words.

## Technique 1: finding slang features by firing frequency

### The problem

A transformer's **residual stream** is the running vector that each layer reads and adds to. It is dense, and a single coordinate usually mixes many unrelated things. You cannot point at coordinate 1,204 and call it the slang coordinate.

### The intuition

A **sparse autoencoder** (SAE) is a learned dictionary. It rewrites the dense vector as a combination of a very large number of candidate directions, of which only a few are active at once. Think of describing a colour not with three mixed dials but by naming the two or three paints used, out of a shelf of thousands.

The authors use the pretrained Gemma Scope SAEs with 131,072 features, at Layer 9 (a middle layer) and Layer 20 (a deeper one). They report that Layer 31 showed almost no target-word activity above their threshold and left it out.

### The mechanism

For every sentence they read the residual stream at the positions of the target word, encode it with the SAE, and record which features are non-zero. Then for each feature they compute one number:

$$
\Delta_i = P(f_i > 0 \mid \text{slang}) - P(f_i > 0 \mid \text{literal})
$$

Here $f_i$ is the activation of SAE feature $i$, always zero or positive. The first term is the share of slang-labeled word tokens on which the feature fires. The second is the same share for literal tokens. So $\Delta_i$ runs from minus one to plus one, and a large positive value means "this feature fires much more when the word is slang".

Note what this ignores. A feature that fires on both classes but much more strongly on slang gets no credit, because only on or off counts.

A target word split into subword pieces contributes several observations, close to 1.9 per instance in Hebrew and Russian.

### A worked example

Take the strongest shared feature at Layer 20, number 35440.

![The same word "fire" in a literal and a slang sentence, above paired bars showing how often feature 35440 fires on slang and literal target words in English, Hebrew and Russian](/imgs/blogs/a-universal-vibe-finding-and-controlling-language-agnostic-informal-register-wit-1.webp)

In English it fires on 59.9% of slang target tokens and 7.8% of literal ones, so $\Delta = 0.521$. In Hebrew the pair is 24.0% and 2.8%, giving 0.212. In Russian it is 28.8% and 1.3%, giving 0.275. The mean of the three is 33.6 percentage points, which matches the paper's ranking table.

The feature is selective everywhere but far from complete. In Hebrew it misses three slang tokens out of four.

### No single slang neuron

Treating each feature as a one-rule classifier ("if it fires, call it slang") shows a trade-off. Feature 93521 at Layer 20 reaches precision 0.966 but recall only 0.240. The signal is spread across many partly overlapping features, which is why everything downstream works with feature *sets*.

## Technique 2: the three-way intersection

For each language, rank all 131,072 features by $\Delta_i$ and keep the top 100. Then look at which features appear in more than one list. The **cross-linguistic core** is the set that appears in all three.

![Venn diagram of the three top-100 feature lists at Layer 20 with 10 features in the centre, beside a number line comparing the observed triple overlap with the label-shuffled null](/imgs/blogs/a-universal-vibe-finding-and-controlling-language-agnostic-informal-register-wit-2.webp)

| | Layer 9 | Layer 20 |
| --- | --- | --- |
| In all three lists | 9 | 10 |
| In exactly two | 32 | 30 |
| In exactly one | 209 | 210 |
| Hebrew and Russian only | 15 | 14 |
| Hebrew and English only | 6 | 5 |
| English and Russian only | 11 | 11 |

The counts are internally consistent: nine features counted three times, plus 32 counted twice, plus 209 counted once, gives 300 list slots (my check; the Layer 20 column also sums to 300). At Layer 20 it follows that each language keeps between 65 and 74 of its top 100 to itself (my arithmetic).

So the headline is mixed. Most slang-associated features are language-specific, and about a tenth of each list is shared by all three.

### Could ten be luck?

With 131,072 features, you might expect almost no overlap by chance, but features differ hugely in how often they fire, and frequent ones could crowd into every list. The authors test this with a **label permutation**. Within each language they shuffle which tokens are called slang, recompute the rankings, and count the triple overlap. They do this 10,000 times.

The shuffled runs average 0.74 shared features (standard deviation 0.90) and never exceed 7. The observed 9 and 10 sit outside the whole distribution, so $p \lt 10^{-4}$.

This is a good control, because it keeps every feature's firing rate and destroys only the link to the labels. The one question I would raise is the unit of shuffling. If it shuffles subword tokens rather than whole instances, pieces of the same word stop moving together and the null gets narrower than it should be. The paper does not say which it did.

## Technique 3: are the shared features close together?

Features could recur across languages and still point in unrelated directions. Each SAE feature has a **decoder vector** $w^{dec}_i$, the direction it writes into the residual stream. The authors compare the angles among the core's decoder vectors with the angles between core features and random ones.

Cosine similarity is 1 for identical directions and 0 for perpendicular ones. The paper's **island score** for the core set $F$ is:

$$
\text{island} = \frac{\operatorname{mean}_{i \neq j \in F} \cos(w^{dec}_i, w^{dec}_j)}{\operatorname{mean}_{i \in F,\, k \in R} \left| \cos(w^{dec}_i, w^{dec}_k) \right|}
$$

The set $R$ is 1,000 randomly sampled features, averaged over five draws. The bottom uses absolute values because the signed mean is essentially zero (about 0.0004 at Layer 9), which would make a ratio meaningless.

| | Within core | Core to random (absolute) | Island score |
| --- | --- | --- | --- |
| Layer 9 | 0.065 | 0.0150 | 4.3x |
| Layer 20 | 0.152 | 0.0195 | 7.8x |

A 7.8 times ratio sounds like a tight cluster. Converting to angles gives a calmer picture (my conversion, treating the mean cosine as a typical pair): 0.065 is about 86 degrees and 0.152 is about 81 degrees.

![Three pairs of arrows drawn to scale, showing random features near 90 degrees, the Layer 9 shared core at 86 degrees and the Layer 20 shared core at 81 degrees](/imgs/blogs/a-universal-vibe-finding-and-controlling-language-agnostic-informal-register-wit-3.webp)

These are still mostly different directions. The right reading is "measurably more aligned than chance", not "one direction copied ten times". The paper calls it a "geometrically coherent subspace", and I would keep the word coherent modest.

![Figure 1 from Kialy et al. (2026): two-dimensional projections of the shared feature decoder vectors against 200 random SAE features at Layer 9 and Layer 20](/imgs/blogs/a-universal-vibe-finding-and-controlling-language-agnostic-informal-register-wit-fig1.webp)

The authors' projection shows visible grouping, especially at Layer 20. Read it with the axis labels in view: the two plotted components explain only about one percent of variance each, and the authors themselves say it is an illustration and that the evidence is the cosine numbers.

Two details of this measure are worth knowing. The numerator is a signed mean and the denominator an absolute mean, so the ratio is not a like-for-like comparison. And the random features are not matched to the core on firing rate. Features that fire often on informal text may share directions for reasons unrelated to being shared across languages, and comparing against language-specific top features would settle that.

### What the features say in words

Projecting decoder vectors through the unembedding matrix (the final map from hidden vector to word scores) shows which words each one promotes. For features 35440 and 93521 the top tokens include "dudes", "vibes", "swag" and "dope". Only about half of the core features give readable lists like this, and the authors treat it as supporting evidence only.

There is also an English tilt. Feature 115163 separates slang from literal in Hebrew and Russian, has essentially no signal in English, yet still promotes "stuff", "crazy" and "gonna".

## Technique 4: steering the shared features

### The problem

Everything so far is correlation. The features fire more on slang, but the model might never use them when producing text.

### The intuition

If a direction carries "casualness", then adding more of it while the model writes should make the writing more casual, and subtracting it should make the writing stiffer. That is **activation steering**.

### The mechanism and math

Average the decoder vectors of the chosen feature set and scale the result to unit length:

$$
v_F = \frac{1}{|F|} \sum_{i \in F} w^{dec}_i, \qquad v_F \leftarrow \frac{v_F}{\lVert v_F \rVert_2}
$$

Then, while generating, add it to the residual stream after layer $L$ at every new token $t$:

$$
h'_{L,t} = h_{L,t} + \alpha \cdot v_F
$$

Here $h_{L,t}$ is the original hidden vector and $\alpha$ is the steering strength. Positive $\alpha$ pushes toward informal text and negative toward formal. The main experiment uses the 10-feature Layer 20 core, with six strengths from minus 150 to plus 100.

![Schematic of the steering intervention: one hidden-state point in the residual stream moved along a single averaged direction, toward formal or informal text](/imgs/blogs/a-universal-vibe-finding-and-controlling-language-agnostic-informal-register-wit-5.webp)

A small calculation shows what the averaging does (mine, assuming the decoder vectors have unit length). With ten unit vectors at mean pairwise cosine 0.152, the plain average has length $\sqrt{(1 + 9 \times 0.152)/10} \approx 0.49$. Each feature therefore has a cosine of about 0.49 with the steering vector. Ten perfectly perpendicular vectors would give about 0.32. The shared component is real but most of each feature points elsewhere.

### The test set

There are 20 open-ended sentence stems, such as "In my opinion, the movie was", in nine languages. That gives 180 completions per strength and about 1,080 in total, or 120 per language.

Three languages supplied the features: English, Hebrew and Russian. Six are **zero-shot**, meaning no data from them was used: German, Japanese, Hindi, Thai, Georgian and Amharic. They cover six language families and six script traditions. Prompts for Hebrew, Russian and German were translated by native speakers, and the other five by GPT-4o.

### The judge

GPT-4o-mini scores each completion from 0 (very informal) to 1 (very formal). The metric is the Pearson correlation $r$ between $\alpha$ and the score over all 120 completions per language. A negative $r$ means that more steering gives less formal text.

The judge was compared with humans on 30 completions for each of four languages. The pooled correlation is 0.62, but it varies a lot:

| Language | Judge vs human (Pearson r) |
| --- | --- |
| English | 0.768 |
| German | 0.803 |
| Hebrew | 0.474 |
| Russian | 0.368 |

Human raters agreed with each other at 0.814 on English and 0.615 on Hebrew. Five of the nine languages, including Thai, Amharic and Georgian, have no human check at all.

## Results: steering works in nine languages

| Language | Used to find features? | r at Layer 20 |
| --- | --- | --- |
| English | yes | -0.506 |
| Hebrew | yes | -0.398 |
| Russian | yes | -0.505 |
| German | no | -0.458 |
| Japanese | no | -0.508 |
| Hindi | no | -0.425 |
| Thai | no | -0.499 |
| Georgian | no | -0.328 |
| Amharic | no | -0.437 |

The sign is the same in all nine, and the authors report that even the weakest zero-shot cases are significant at $p \lt 10^{-3}$. The unseen languages are not clearly worse than the source languages, which is the most interesting part of the paper.

To keep the size in view: squaring these values, steering strength accounts for roughly 11% to 26% of the variance in judged formality (my calculation). The rest comes from the prompt, sampling and judge noise.

![Figure 2 from Kialy et al. (2026): mean formality score against steering coefficient for the six zero-shot languages](/imgs/blogs/a-universal-vibe-finding-and-controlling-language-agnostic-informal-register-wit-fig2.webp)

The curves show an asymmetry that the authors also mention. Averaged over the six unseen languages, mean formality falls from 0.548 at $\alpha = -150$ to 0.245 at $\alpha = 100$. Most of that drop happens on the positive side. On the negative side the lines are flat or even wobble upward: Georgian and Amharic are not at their most formal at minus 150, and German and Japanese peak part-way. So the evidence is strong for "can make text more casual" and much weaker for "can make text more formal".

![Appendix Figure 5 from Kialy et al. (2026): mean formality against steering coefficient for English, Hebrew and Russian with the Layer 20 shared features](/imgs/blogs/a-universal-vibe-finding-and-controlling-language-agnostic-informal-register-wit-fig4.webp)

### A noise check you can read off the plots

At $\alpha = 0$ nothing is added, so a Layer 9 run and a Layer 20 run are the same condition. Reading the two source-language plots (appendix Figures 4 and 5), the unsteered English mean is about 0.37 in one and about 0.47 in the other. Hebrew and Russian also differ, by less. This is my reading from the plotted points, and the paper does not report sampling settings or comment on it. It suggests that a mean over 20 completions can move by about 0.1 with no intervention, which is as large as most of the formal-side effects.

### Does the text stay readable and stay in its language?

![Figure 3 from Kialy et al. (2026): mean and median perplexity of steered completions across all nine languages against steering coefficient](/imgs/blogs/a-universal-vibe-finding-and-controlling-language-agnostic-informal-register-wit-fig3.webp)

**Perplexity** measures how surprised a language model is by the text, so a spike signals gibberish. Scored by Gemma, it stays low from minus 150 to 100 and blows up at 150. The authors report the same stability with outside models, although in their appendix plot Japanese rises from roughly 8 unsteered to the mid-twenties at 100 (my reading).

About 90% of completions stay in the target language, and most switches go to English. In hand-picked examples, strong informal steering draws on each language's own casual words instead of translating one English phrase.

## Controls, and the result that complicates the story

### Random directions

The authors draw 5 random sets of 10 features, build steering vectors the same way, and test English and German at minus 150, 0 and 150.

| Language | Shared-core r | Random-set r (mean, std) |
| --- | --- | --- |
| English | -0.791 | 0.006, 0.133 |
| German | -0.743 | -0.060, 0.077 |

Random directions leave formality flat, so "any large push lowers the score" is ruled out. This control has limits. It covers two of nine languages, each condition has 20 completions, and it includes $\alpha = 150$, where perplexity has already exploded. The shared-core values here are much larger than in the main table because only the three extreme points are used, so the two tables should not be compared.

The random features are also drawn from the whole dictionary. They are not matched on how often they fire or on how strongly they relate to slang.

### Features that exclude the target language

This is the part I find most informative. For each source language, the authors take features in the top **20** of the *other two* languages and remove any that are in the target's own top 20. Then they steer the target with them. The idea is a stricter transfer test.

![Grouped bars comparing steering correlation sizes for the Layer 20 shared core, the Layer 9 shared core and the Layer 20 other-two-languages sets in English, Hebrew and Russian](/imgs/blogs/a-universal-vibe-finding-and-controlling-language-agnostic-informal-register-wit-4.webp)

| Target | Core, Layer 20 | Core, Layer 9 | Other two only, Layer 9 | Other two only, Layer 20 |
| --- | --- | --- | --- | --- |
| English | -0.506 | -0.623 | -0.701 | -0.724 |
| Hebrew | -0.398 | -0.637 | -0.675 | -0.768 |
| Russian | -0.505 | -0.631 | -0.628 | -0.770 |

The sets that exclude the target language steer **harder** than the three-language core, in every language at Layer 20. A rough Fisher z comparison (mine, treating the 120 completions as independent, which repeated prompts violate) puts the gap well beyond noise, with z values from about 2.7 to 4.5.

The paper presents this as support for a shared representation, which it is in one sense: you do not need a language's own data to steer it. But it also removes the special status of the shared core. If a different set built from shorter lists works better, then "shared by all three" is not what makes a direction good at steering. The paper does not list these sets, say how many features they contain, or discuss why they win.

### Depth

At Layer 9 the core is geometrically looser (4.3x against 7.8x) but steers more strongly. The authors note this in a footnote: geometric organisation and steering strength seem to capture different things.

## What is load-bearing, and what might not transfer

- **One model and no layer sweep.** Everything is Gemma-2-9B-IT, at layers chosen by SAE availability.
- **Slang as a stand-in for register.** Informal register also lives in syntax and punctuation, while the features come from single target words.
- **An LLM judge.** GPT-4o-mini labeled much of the data and also scored the outputs.
- **Meaning is not held fixed.** A literal "fire" sentence and a slang one differ in topic and emotion too. The authors say a clean split is probably not possible, and I agree.

## Critique

**What is strong.** The same-word contrast removes the most obvious shortcut, the permutation test is the right control, and six unused languages give a real out-of-sample check. The authors also report results that cut against them.

**What is weak.** The paper's strongest words are "first mechanistic evidence" of a language-agnostic representation. The evidence shows a small shared set whose average direction changes judged formality. It does not show that the model *uses* these features when it reads or writes casual text on its own. Ablating them and checking whether register understanding breaks would test that, and it was not done.

**What is missing.** I would want steering with each language's own language-specific features applied to the other languages. If a purely Russian set also makes Thai casual, then the finding is "many slang-associated directions transfer", and the three-way intersection is not doing the work. The bilingual result already hints in that direction.

**The alternative explanation.** The direction may encode something broader, such as emotional intensity or "chatty first-person reaction". The promoted words include evaluative intensifiers and profanity. A judge would score excited text as informal. The prompts are mostly opinion stems ("the concert was", "this food is"), which invite exactly that.

**What would change my mind.** I would accept "a shared informal-register representation" if a frequency-matched, language-specific feature set of the same size failed to transfer to unseen languages, and if ablating the core damaged slang-versus-literal disambiguation in a zero-shot language. If the matched set steers just as well, I would call the result a transferable casual-tone direction and drop the claim that the intersection found something special.

For neighbouring work on this site, [the translation-mechanism post](/blog/paper-reading/ai-interpretability/exploring-the-translation-mechanism-of-large-language-models) looks at which components move content between languages, and [IdioSteer](/blog/paper-reading/ai-interpretability/idiosteer-controlling-figurative-vs-literal-interpretation-via-residual-stream-a) asks whether one residual-stream vector can flip a model between figurative and literal readings, with a careful look at what the vector is really tracking.

## References

- Uri Z. Kialy, Avi Shtarkberg, Ayal Klein. [A Universal Vibe? Finding and Controlling Language-Agnostic Informal Register with SAEs](https://aclanthology.org/2026.emnlp-main.2200/). EMNLP 2026.
- [Code repository named in the paper](https://github.com/UriKialy/universal_vibe). The dataset is available from the authors on request.
- Lieberum et al. [Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2](https://arxiv.org/abs/2408.05147).
- [Exploring the Translation Mechanism of Large Language Models](/blog/paper-reading/ai-interpretability/exploring-the-translation-mechanism-of-large-language-models)
- [IdioSteer: Can One Vector Make a Model Read an Idiom Literally?](/blog/paper-reading/ai-interpretability/idiosteer-controlling-figurative-vs-literal-interpretation-via-residual-stream-a)
