---
title: "The Emergence and Sparsification of a Syntactic Circuit: Agreement Keeps Moving After It Is Learned"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How subject-verb agreement in Pythia is learned within the first two thousand steps, then keeps reorganising underneath a flat accuracy curve until 18 neurons and one attention head carry most of it."
tags: ["paper-reading", "ai-interpretability", "mechanistic-interpretability", "circuit-discovery", "subject-verb-agreement", "training-dynamics", "pythia", "relp", "causal-interventions", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/the-emergence-and-sparsification-of-a-syntactic-circuit-fig1.webp"
paper:
  title: "The Emergence and Sparsification of a Syntactic Circuit"
  authors: "Qing Yao, Sasha Boguraev, Tiago Pimentel, Kyle Mahowald"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.732/"
---

> [!tldr]
> - **Claim:** subject-verb number agreement is learned early in Pythia training, but the circuit that implements it keeps changing for the rest of the run. It gets sparser and it moves to different attention heads.
> - **Headline circuit:** at the final checkpoint of `pythia-1b`, 18 MLP neurons plus one attention head (L13 H7) reach 78% necessity and 83% sufficiency on the main test template.
> - **Most surprising result:** the head that carries grammatical number at step 2k is not the head that carries it at step 143k, while accuracy stays high throughout.
> - **Where to be careful:** the 18-neuron circuit was built by hand-guided pruning, the head alone already explains much of the headline number, and the circuit fails when an adverb is inserted before the verb.

"The keys to the cabinet **are** on the table." To get that verb right, a model must remember that the head noun is plural, skip over a singular noun sitting closer to the verb, and then pick a plural form. It is a small task with a long history in psycholinguistics and language-model evaluation, which makes it a good microscope slide.

Most circuit studies look at one finished model. This paper by Qing Yao, Sasha Boguraev, Tiago Pimentel and Kyle Mahowald asks a developmental question instead. Once a model can do agreement, is the mechanism frozen? Pythia publishes intermediate checkpoints, so the authors can rediscover the circuit at many points during training and compare.

The answer is no. I read the EMNLP 2026 proceedings version (ACL Anthology), and numbers below come from it unless labelled as my own arithmetic.

![The paper's own summary: the agreement circuit at step 2k is dense and uses two late heads, while at step 143k it is sparse and uses one earlier head](/imgs/blogs/the-emergence-and-sparsification-of-a-syntactic-circuit-fig1.webp)

*Figure 1 from Yao et al. (2026): the `pythia-1b` agreement circuit at step 2k (left) and step 143k (right). Circles are the smallest set of top-ranked neurons that passes a 50% causal threshold.*

On the left, number information is spread over many neurons; on the right, a handful of neurons feed a single lower head.

## 1. The task and the two causal tests

### The setup

The main template, which the paper calls PP, puts a prepositional phrase between subject and verb: "The key near the cabinets" should continue with *is*, and "The keys near the cabinets" with *are*. The two sentences are a **minimal pair**: they differ only in the subject's number.

The models are `pythia-1b` (16 layers, 8 heads per layer, hidden size 2048, MLP width 8192) and ten seeds of `pythia-410m` (24 layers, 16 heads, hidden size 1024, MLP width 4096), nine of the seeds taken from the PolyPythias release. The authors use 400 training pairs to find components and a separate set of 192 pairs to evaluate them.

### The agreement gap

Everything rests on one scalar. For a base sentence $b$ and its opposite-number source sentence $s$, with correct verbs $\ell_b$ and $\ell_s$:

$$
G^b = \mathbb{E}_{(b,s)\in D}\left[\log \frac{p_\theta(\ell_b \mid b)}{p_\theta(\ell_s \mid b)}\right]
$$

Here $p_\theta$ is the model's next-token probability, $D$ is the set of pairs, and $G^s$ is the same quantity computed with $s$ as input. A model that agrees correctly has $G^b$ positive and $G^s$ negative. At the final checkpoint `pythia-1b` has $G^b = +3.48$ and $G^s = -3.48$.

A gap of ${3.48}$ means the correct verb is about ${32}$ times more probable than the wrong one (my arithmetic, a geometric mean).

### Necessity and sufficiency

Now intervene on some set of components $C$. Two questions matter, and they are not the same question.

**Necessity** asks what breaks if we remove $C$. The authors replace its activations with their training-set average, called mean ablation, and see how far the gap falls:

$$
\text{Nec}(C) = \frac{G^b - G^{C \leftarrow \text{avg}}}{G^b}
$$

**Sufficiency** asks whether $C$ alone can flip the answer. Run the singular sentence, but copy the activations of $C$ from the plural sentence:

$$
\text{Suff}(C) = \frac{G^b - G^{C \leftarrow s}}{G^b - G^s}
$$

The denominator is the full distance between the two real sentences. A sufficiency of 100% means swapping $C$ does exactly what swapping the subject word does.

Here is the worked case with the paper's final circuit. Ablating it leaves a gap of $+0.76$, so necessity is $(3.48 - 0.76)/3.48 = 78\%$. Patching in the source activations gives $-2.29$, so sufficiency is $(3.48 + 2.29)/6.96 = 83\%$.

![A number line of the agreement gap showing the original sentence, the swapped sentence, and where mean ablation and activation swapping leave the model](/imgs/blogs/the-emergence-and-sparsification-of-a-syntactic-circuit-1.webp)

Both tests are needed. Generic plumbing can be necessary without carrying number, and a component can be sufficient while a redundant backup exists. So the paper often scores things by the smaller of the two.

The authors prefer sufficiency to the usual *faithfulness* score (keep only the circuit, ablate the rest) because a circuit's complement is hard to define for single components. So 83% sufficiency is not the same claim as "the model restricted to these parts still works". See [testing the circuit hypothesis](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms) for why these variants can disagree.

## 2. Finding the neurons and heads

### Heads are tested one by one

Attention heads are few enough to intervene on directly. At each checkpoint the authors measure necessity and sufficiency of every head at the prediction position, on the training pairs, then re-evaluate the selected ones on held-out pairs.

### Neurons need a shortlist

`pythia-1b` has 8192 MLP neurons per layer, so exhaustive intervention is too slow. The authors rank neurons with **Relevance Patching** (RelP). The idea is like asking which employees moved a company metric: first estimate everyone's contribution cheaply, then verify the top names properly.

RelP runs a backward pass through a linearised copy of the model, where each nonlinearity is frozen at its forward value. That means LayerNorm scaling factors are held constant, each GELU acts as a fixed linear gate, and attention weights are detached. A neuron's score is its activation times the gradient of the per-example gap:

$$
\text{RelP}(C_n) = \mathbb{E}_{(b,s)\in D}\left[v_n(b)\,\frac{\partial m(b,s)}{\partial v_n(b)}\right]
$$

Here $v_n(b)$ is neuron $n$'s post-GELU activation on the base sentence, and $m(b,s) = \log \big(p_\theta(\ell_b \mid b) / p_\theta(\ell_s \mid b)\big)$ is that sentence's gap. A positive score means the neuron pushes toward the agreeing verb.

This follows the result that [circuits are sparse in the neuron basis](/blog/machine-learning/ai-interpretability/language-model-circuits-neuron-basis), and unlike [transcoder-based circuits](/blog/paper-reading/ai-interpretability/transcoders-find-interpretable-llm-feature-circuits) or [sparse feature circuits](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models) it needs no dictionary trained at every checkpoint.

A gradient score is only a hypothesis generator, so candidates are validated by real interventions. An integrated-gradients check agrees on 44 of the top 50 neurons at the final checkpoint.

### The threshold k50

To compare checkpoints the paper needs one number for "how concentrated is this". Rank neurons at the subject position, take the top $k$, and find the smallest $k$ that clears both tests at the 50% level:

$$
k_{50} = \min\{k \mid \min(\text{Nec}(C_k), \text{Suff}(C_k)) \ge 50\%\}
$$

$C_k$ is the set of the $k$ highest-ranked neurons. In practice they evaluate $k$ at powers of two and interpolate linearly in $\log_2 k$. A large $k_{50}$ means the signal is smeared over many neurons; a small one means a few neurons do the job.

## 3. Behaviour settles early, the mechanism does not

### Accuracy first

At steps 256 and 512 the models always prefer the singular verb, whatever the subject, so agreement accuracy (which requires both members of the pair to be right) is below 2%. By step 2k all ten `pythia-410m` seeds are high, with median accuracy 96.9% (range 88.5 to 100%) and median gap ${3.35}$. At the end the medians are 91.7% and ${3.39}$.

`pythia-1b` goes from 99.0% accuracy and a gap of ${3.21}$ at step 2k to 94.8% and ${3.48}$ at step 143k. The paper calls the small accuracy drop somewhat mysterious, and notes that the final errors are cases with an opposite-number distractor, which looks like classic agreement attraction.

Step 2k is under 2% of the 143k-step run. From a benchmark's point of view the story is over there.

### Then the neuron set shrinks

![Agreement accuracy against the number of subject neurons needed, across training, for ten seeds of pythia-410m and for pythia-1b](/imgs/blogs/the-emergence-and-sparsification-of-a-syntactic-circuit-fig2.webp)

*Figure 2 from Yao et al. (2026): each point is a checkpoint. Red segments are the acquisition phase (1k to 2k), blue segments the rest of training. The paths move left, toward fewer neurons, at roughly constant accuracy.*

The red segments go up (accuracy is acquired), and the blue ones go left (fewer neurons carry it). The appendix gives $k_{50}$ for `pythia-1b` directly.

| Step | 2k | 5k | 8k | 18k | 50k | 143k |
|---|---|---|---|---|---|---|
| $k_{50}$ (subject neurons) | 555 | 83 | 42 | 21 | 41 | 31 |

![A line chart showing the number of subject neurons needed falling steeply while the agreement gap stays near three](/imgs/blogs/the-emergence-and-sparsification-of-a-syntactic-circuit-2.webp)

The drop from 555 to 21 is a factor of about 26 (my arithmetic). Notice that it is not monotone: $k_{50}$ rises again to 41 at step 50k and ends at 31. The paper describes the curve as levelling off around halfway through training, which I would rephrase as settling into a range.

### The survivors are old neurons

Did the model build a new compact mechanism and discard the old one? For most runs, no. All 21 neurons in the step-18k set were already in the 42-neuron set at step 8k, and 29 of the 31 final neurons were in the 41-neuron set at step 50k. Across `pythia-410m` seeds, intersecting all post-8k sets covers a median of 85% of each seed's smallest set.

The typical trajectory is pruning, not replacement.

### A second, sturdier measure

$k_{50}$ depends on a threshold, so the authors also report $k_{30}$ and $k_{70}$ curves, which broadly decline too. A table in the methods appendix gives what I find the clearest evidence. Fix the dominant heads, take the top 1024 neurons as the full pool, and ask what fraction of the pool's gain over the heads alone is recovered by just 16 neurons.

| `pythia-1b` checkpoint | Top-16 share, necessity | Top-16 share, sufficiency |
|---|---|---|
| Step 2k | 12.2% | 17.8% |
| Step 143k | 51.7% | 64.6% |

Sixteen neurons recover roughly a fifth or less of the neuron contribution early, and more than half late. The same trend holds if gradients are allowed to flow through later MLPs (total-effect scoring), at 10.8% to 54.9% for necessity.

### The exceptions are informative

Two seeds, 3 and 4, show large rebounds in $k_{50}$. These are the same two runs that PolyPythias identified as having loss spikes, and the rebounds coincide with them (steps 83k and 123k). Seed 4 loses agreement ability and has to relearn it, ending with a final $k_{50}$ of 255.

One observation of my own from the same appendix table: seed 2 goes from 23 neurons at step 50k to 48 at the end, and seed 9 goes from 24 at step 18k to 58. Neither is flagged as an outlier. Loss spikes may explain the dramatic cases, but late growth in $k_{50}$ is not confined to them.

## 4. The transport head changes

Neurons at the subject only matter if the number gets to the end of the sentence. That job belongs to attention heads.

![Top panel shows three heads trading places across training; bottom panel shows the five leading heads for each model at step 2k and step 143k](/imgs/blogs/the-emergence-and-sparsification-of-a-syntactic-circuit-fig3.webp)

*Figure 3 from Yao et al. (2026). Top: the minimum of necessity and sufficiency for heads in `pythia-1b`. Bottom: circle area is each head's score, one colour per head.*

In `pythia-1b` the early leaders are L15 H2 and L15 H7, both in the last layer. L13 H7 is almost irrelevant at step 1k and then climbs steadily. The appendix table makes the crossover explicit.

| Step | L15 H7 | L15 H2 | L13 H7 |
|---|---|---|---|
| 1k | 42.5% | 48.4% | not in top five |
| 5k | 51.2% | 24.2% | 11.5% |
| 8k | 42.8% | 18.0% | 21.6% |
| 18k | 24.5% | 15.1% | 41.1% |
| 143k | 3.9% | 14.2% | 67.1% |

L15 H7 goes from leading to noise. L15 H2 fades to a secondary channel but never disappears. Behaviour over the same window barely moves.

The same thing happens in most `pythia-410m` seeds, with less regularity. The leading head changes in `pythia-1b` and in six of the ten seeds. In three of those six it moves to an earlier layer, two move later, and one stays in the same layer. No run keeps the same top three heads from step 2k to step 143k.

The winner is not always as dominant as its predecessor: seed 9's leader scores 58.6% at step 2k and 32.4% at the end. The signal can spread across heads while it concentrates across neurons.

This fits the finding that [circuit algorithms stay consistent across training while components change](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale) (Tigges et al.), here followed down to neurons.

## 5. Neurons follow the head

The two changes, fewer neurons and a different head, could be independent. To link them the authors assign each neuron to a route.

### Routing by blocking

The method is a form of path patching. To test whether neuron $n$ upstream works through head $h$, measure the neuron's sufficiency, then measure it again while pinning $h$'s input from that position at its base value. Whatever effect disappears must have travelled through $h$:

$$
\text{RSuff}_{n \to h} = \text{Suff}(n) - \text{Suff}(n; \text{block}(h))
$$

For neurons downstream of a head the logic is mirrored: swap the head, then restore the neuron and see what is lost. Comparing the two routed values for L13 H7 and L15 H7 gives each neuron a colour between red and blue.

![Five checkpoints of routed neurons showing the colour shifting from blue to red as training progresses](/imgs/blogs/the-emergence-and-sparsification-of-a-syntactic-circuit-fig4.webp)

*Figure 4 from Yao et al. (2026): the top-32 RelP neurons at the subject, preposition and prediction positions. Blue routes through L15 H7, red through L13 H7, purple through both, grey through neither. Line width is head sufficiency.*

At step 2k the coloured neurons are blue. By step 8k many below layer 13 are purple, and by step 50k most are red on both sides of the head.

This is a graded handover, not a switch: the same upstream neuron can write a signal two heads read, and the later head gradually becomes the one that matters.

### The preposition gets involved

The appendix also splits each head's effect by the source position it reads. At step 143k, the single subject edge recovers 0.380 of L13 H7's full-head sufficiency, the preposition edge 0.184, the object edge 0.016, and the determiner edge 0.002.

The L15 heads read almost only from the subject. L13 H7 starts that way and then increasingly reads from the preposition too. So number appears to get copied onto the preposition token along the way, and the late head collects it from both places. The final circuit below does not include that preposition path, and the paper says as much: it is not the complete mechanism.

## 6. The 18-neuron circuit

### How it was built

At the final checkpoint of `pythia-1b`, the authors declare a **scope**: MLPs in layers 1 to 12 at the subject position, head L13 H7, and MLPs in layers 14 and 15 at the prediction position. Self-attention at the subject is left out (ablating it moves the gap only from ${3.48}$ to ${3.43}$). The layer-0 MLP is also left out, because ablating it raises cross-entropy by about 0.82 nats against essentially nothing for layer 5. They read that as layer 0 *building* the number feature, which the circuit then transports.

Candidates come from RelP plus a few hand-picked neurons, 21 in all. They remove the least useful one, re-evaluate, and repeat, ending at 18.

| Module | Position | Neurons or head | Role |
|---|---|---|---|
| Amplifiers | subject | 10 neurons, layers 1 to 12 | detect plural subjects |
| Transport | subject to prediction | L13 H7 | move number |
| Pro-readouts | prediction | 3 neurons, layer 14 | promote the matching verb forms |
| Anti-readouts | prediction | 5 neurons, layers 14 and 15 | push against |

![A layer by position grid showing ten detector neurons on the subject, one head crossing at layer thirteen, and eight readout neurons at the last position](/imgs/blogs/the-emergence-and-sparsification-of-a-syntactic-circuit-3.webp)

### What the neurons do

The ten subject neurons are strikingly clean. The authors measure their activations on 447 singular and plural noun pairs and 144 non-nouns, using the context "The {word}". Every one of them sits near zero for singular nouns and non-nouns, and well above one for plurals.

![A heatmap of the ten subject neurons over singular nouns, plural nouns and non-nouns, with only the plural column lit](/imgs/blogs/the-emergence-and-sparsification-of-a-syntactic-circuit-4.webp)

Most are the first or second most plural-selective neuron in their layer. There is no matching singular detector: plural is the marked case, which fits early training where the model says singular for everything.

The readouts split in two. L14 n1160 fires on plural subjects (mean 2.88 against $-0.06$) and promotes *are*, *were*, *have*. L14 n4146 does the opposite for *is*, *was*, *has*, and L14 n6888 is a second singular-side readout. The five anti-readouts push the other way: removing each one *increases* the gap by 2.7% to 7.0%, and removing all five increases it by 24.7%. The model seems to run a small opposing signal against its own answer.

### How good is it

| Test on PP, 192 pairs | Necessity | Sufficiency |
|---|---|---|
| 18-neuron circuit | 78% | 83% |
| Full declared scope | 83% | 88% |
| L13 H7 alone | 67% | 68% |

The scope holds 14 MLP blocks of 8192 neurons, or 114,688 neurons (my arithmetic), so 18 is about one in six thousand. The circuit reaches roughly 94% of the scope's scores on both measures.

The last row needs saying out loud. The head alone already reaches 67% and 68%, so adding 18 neurons buys 11 points of necessity and 15 points of sufficiency (my subtraction; these effects need not add linearly). The neurons matter, but much of the headline is the head.

An off-circuit check supports the sparsity: replacing every *other* in-scope MLP neuron with values from a random donor sentence leaves the gap at ${3.68}$ for same-number donors and ${3.54}$ for opposite-number donors, against a baseline of ${3.48}$. The complement carries no usable number signal.

### One dimension inside the head

L13 H7's value output is 256-dimensional. The authors use **distributed alignment search** (DAS), which trains a rotation of that space so that swapping along one learned direction has the effect of swapping the variable you care about. It is like finding the single slider on a mixing desk that controls one instrument.

![A sketch of singular and plural points separating along one learned direction while overlapping on the other dimensions, with bars for how much each part moves the gap](/imgs/blogs/the-emergence-and-sparsification-of-a-syntactic-circuit-5.webp)

| Part of the head output | Necessity | Sufficiency |
|---|---|---|
| Full head | 67% | 68% |
| 1-D direction | 70.58% | 71.05% |
| 255-D complement | -4.13% | -2.82% |

The single direction does everything the head does, and slightly more. The negative values for the complement mean it has a marginally opposing effect. These come from three DAS seeds trained on the PP training set, with standard errors of a few hundredths of a point.

## 7. Does it generalise?

The circuit was found on one template, so the obvious worry is that it encodes the template and not agreement.

| Condition | Necessity | Sufficiency |
|---|---|---|
| PP (discovery template) | 78% | 83% |
| Subject relative clause | 86% | 89% |
| Object relative clause | 76% | 80% |
| Simple, no distractor (32 pairs) | 66% | 77% |
| WikiText sentences (80) | 73% | 82% |

It holds up well, including on natural sentences mined from WikiText. Held-out subjects give 82% sufficiency and held-out verbs 85%.

Perturbations of the PP template mostly stay between 81% and 88%: adjectives on either noun, a discourse prefix, a locative prefix, a longer distractor. The exception is an adverb placed just before the verb ("The guard near the doctors often"), where sufficiency falls to **42%** and the patched gap stays positive at $+0.56$. The model itself still agrees fine there (the source gap is $-3.87$), so the model has another route that the circuit misses.

The authors suspect the readout neurons are tied to prediction right after a noun phrase. Until tested, read this as a circuit for agreement when the verb follows a noun phrase.

Donating activations across templates also shows an asymmetry: other templates control the simple one well (87 to 94%), but simple-template activations are weak donors to the others (53 to 60%).

## 8. What I think holds, and what does not

**What is strong.** The longitudinal design. Every checkpoint gets the same pipeline, sparsification shows up in two different measures, head changes are measured by direct intervention, and ten seeds turn "my model did this" into "these models tend to".

**What is weaker.**

1. **The final circuit is hand-guided.** Extra neurons were picked by hand and pruning was greedy on the training pairs. The authors say the goal was understanding, not optimality. It means the number 18 is an upper-bound-flavoured description, not a minimum.
2. **No random or ranked baseline for the 18.** I did not find a comparison with the plain top-18 RelP neurons, or random neurons from the same layers, under the same test. The off-circuit swap helps but does not replace it.
3. **One task, one language, one model family.** The paper states the first two limitations itself. All runs here are Pythia.
4. **The why is open.** Sparsification and rerouting are documented, not explained. The authors hypothesise that a diffuse early circuit acts as a scaffold for a specialised one, and compare the pattern with grokking, where efficient solutions replace memorising ones after accuracy saturates. Neither is tested.
5. **No control task.** My suggestion: a general pressure toward compact representations would predict sparsification on many behaviours, including ones with no syntax in them.

**What would change my mind.** If the same pipeline on an unrelated early-learned behaviour showed the same curve, the story would be about training in general and the syntactic framing would be much weaker. If the adverb failure hid an equally large pathway present since step 2k, "rerouting" might partly be a shift between routes that always coexisted.

### What to take away

For practice, a circuit is a property of a checkpoint, not of a behaviour. A flat eval curve says nothing about whether last month's mechanistic explanation still applies, which matters for monitoring a model that is still being fine-tuned (my extrapolation; the paper studies pretraining only).

Behaviour alone cannot tell you whether you hold the dense early circuit or the sparse late one. For automated extraction at scale, see [edge pruning](/blog/paper-reading/ai-interpretability/finding-transformer-circuits-with-edge-pruning).

## References

- Qing Yao, Sasha Boguraev, Tiago Pimentel, Kyle Mahowald. *The Emergence and Sparsification of a Syntactic Circuit.* EMNLP 2026. [https://aclanthology.org/2026.emnlp-main.732/](https://aclanthology.org/2026.emnlp-main.732/). The paper links its code as `sparsification-of-sva-circuits`.
- [LLM circuit analyses are consistent across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale)
- [Language model circuits are sparse in the neuron basis](/blog/machine-learning/ai-interpretability/language-model-circuits-neuron-basis)
- [Hypothesis testing the circuit hypothesis](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms)
