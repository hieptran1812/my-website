---
title: "LayerNavigator: Choosing Which Layers to Steer From the Activations You Already Have"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How a two-term layer score picks activation-steering layers without validation passes, what its own tables and released code show, and where the headline claims are narrower than stated."
tags: ["paper-reading", "neurips-2025", "activation-steering", "layer-selection", "mechanistic-interpretability", "layernavigator", "fisher-discriminant", "contrastive-activation-addition", "llm-alignment"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "LayerNavigator: Finding Promising Intervention Layers for Efficient Activation Steering in Large Language Models"
  authors: "Hao Sun, Huailiang Peng, Qiong Dai, Xu Bai, Yanan Cao"
  venue: "NeurIPS 2025"
  url: "https://papers.nips.cc/paper_files/paper/2025/hash/9280bfb61f159c768dfdeb729a41ccd0-Abstract-Conference.html"
---

> [!tldr]
> - Activation steering adds a behaviour direction to a model's hidden states. Choosing which layers to add it to is the hard part, especially when you want several at once.
> - LayerNavigator scores every layer as discriminability plus consistency, using only the contrastive activations collected to build the steering vector, then keeps the top K.
> - With five layers on Llama-3-8B-Instruct it averages 87.93% alignment probability over six behaviours, against 83.87% for random layers and 74.27% for the heuristic built around the best validation layer (averages are author-computed from Table 1).
> - The most surprising result is that at one layer and three layers, the same averages put it behind the validation-based baselines, and at one layer slightly behind random.
> - On all 135 persona behaviours it trails the best validation-based method. The released code also scores a raw-space vector against standardised activations, which the paper does not mention.

This post reads the camera-ready PDF from the NeurIPS 2025 proceedings, including its appendices, and the scoring code in the public repository the paper links. Numbers I derived myself are labelled author-computed.

![Figure 1 of the paper: a schematic of discriminability and consistency, a t-SNE plot of contrastive activations, and steerability score against alignment probability across layers](/imgs/blogs/layernavigator-finding-promising-intervention-layers-for-efficient-activation-fig1.webp)

*Figure 1 from Sun et al. (2025). Left: the two properties the score measures. Middle: activations used to build the steering vector. Right: the layer score tracking single-layer alignment.*

## The problem: one vector, many places to put it

Activation steering changes a model's behaviour at inference time and leaves the weights alone. You collect pairs of prompts that differ only in whether the answer shows some trait, read the hidden state at the final token in each, and subtract. The result is a direction, one per layer. While the model generates, you add that direction back into the hidden state.

The update rule is Equation 1 of the paper:

$$h'_l \leftarrow h_l + \alpha \, v_l, \quad l \in S$$

Here $h_l$ is the hidden state at layer $l$, a vector of size $d$. The steering vector $v_l$ has the same size. The scalar $\alpha$ sets the strength, and $S$ is the set of layers you chose to intervene on. Everything in this paper is about $S$.

The vector itself usually comes from the mean difference over $N$ contrastive pairs, the recipe used by [contrastive activation addition](/blog/paper-reading/ai-interpretability/personalized-text-generation-with-contrastive-activation-steering) and its relatives:

$$v^{\text{MD}}_l = \frac{1}{N} \sum_{i=1}^{N} \left( a_l(x_i^+) - a_l(x_i^-) \right)$$

where $a_l(x)$ is the activation at layer $l$ on the last token of prompt $x$, and $x_i^+$, $x_i^-$ are the positive and negative versions of pair $i$. The paper also tests a PCA variant: take the first principal component of all ${2N}$ centred activations and rescale it to the length of the mean-difference vector.

### Why layer choice does not scale

For a single layer there is an honest brute-force answer. Steer each of the 32 layers in turn, score each on a validation set, keep the winner. The paper reports this costs 32 layers times 200 validation questions, or 6,400 extra forward passes.

For several layers at once the search explodes. Choosing three of 32 layers gives 4,960 combinations. The paper says choosing five gives 187,488. That is an error: the binomial coefficient $\binom{32}{5}$ is 201,376 (author-computed). The mistake does not change the argument, since either number is out of reach.

People therefore use heuristics. Pick the K layers that did best individually. Or take K consecutive layers around the best one. Or grab a contiguous block in the later-middle of the network, which is what conditional activation steering does by experience. None of these asks how the layers behave together, and each still needs validation passes or folklore. Other work attacks the neighbouring question of *how* to intervene once a layer is chosen, such as [fine-grained steering of selected heads](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more).

LayerNavigator's bet is that the training activations already say which layers are good, so nothing extra needs to be run.

## Contributions

In my words, the paper claims three things:

1. A layer score with two parts, one for how well a direction separates the two classes and one for how reliably individual pairs agree with it.
2. No extra data and almost no extra compute, because the activations were already collected to build the vector. Table 2 reports 0.6 seconds on GPU and 16.8 seconds on CPU, against 347.8 seconds for the validation-based baselines.
3. Better alignment than single-layer, random and heuristic multi-layer selection across several behaviours.

The first two hold up well. The third is true in a narrower sense than the abstract suggests.

## Method

The recipe has four steps: build a steering vector at every layer, standardise that layer's activations, compute two scores, rank layers by their sum. Before any score is computed, each activation is z-scored per layer:

$$\tilde a_l(x_i^c) = \frac{a_l(x_i^c) - \mu_l}{\sigma_l}$$

where $c \in \{+,-\}$ is the class, and $\mu_l$ and $\sigma_l$ are the per-coordinate mean and standard deviation over all ${2N}$ activations at that layer (both vectors of size $d$, and the division is elementwise). The purpose is to make layers comparable, since activation norms grow with depth.

### Technique 1: discriminability

**The problem.** A steering vector assumes that "has the trait" and "lacks the trait" sit on opposite sides of some direction. At some layers that is true. At others the two groups are shuffled together, and pushing along any direction does nothing useful.

**The intuition.** Imagine two groups of people standing on a field, and you may only look at their shadows on one straight line. If the shadows of the two groups form two tight clumps with a gap, that line tells them apart. If the shadows interleave, it does not. The score asks how much of the shadow's spread is explained by which group you belong to.

![Two clusters projected onto a direction: tight separated clumps score near one, heavily overlapping clouds score near zero](/imgs/blogs/layernavigator-finding-promising-intervention-layers-for-efficient-activation-1.webp)

*Illustrative points, not paper data.*

**The mechanism.** Project every standardised activation onto the steering vector. Measure how far the two class means sit from the overall mean. Measure how widely each class is scattered around its own mean. Take the first quantity as a share of the two together.

**The math.** This is a normalised Fisher discriminant ratio:

$$D_l = \frac{v_l^\top S^b_l \, v_l}{v_l^\top \left( S^b_l + S^w_l \right) v_l}$$

The between-class scatter $S^b_l$ and within-class scatter $S^w_l$ are both $d \times d$ matrices:

$$S^b_l = N \sum_{c} \tilde\mu_l^c \, \tilde\mu_l^{c\top}, \qquad S^w_l = \sum_{c} \sum_{i=1}^{N} \left( \tilde a_l(x_i^c) - \tilde\mu_l^c \right) \left( \tilde a_l(x_i^c) - \tilde\mu_l^c \right)^\top$$

Here $\tilde\mu_l^c$ is the mean of class $c$ after z-scoring. The overall mean is zero after standardisation, which is why it drops out of $S^b_l$. Sandwiching each matrix between $v_l^\top$ and $v_l$ turns it into a single number: the scatter along the steering direction only. Because the numerator is one of the two non-negative pieces of the denominator, $D_l$ lies between 0 and 1, and the length of $v_l$ cancels.

**A worked example.** Take two positives and two negatives, already projected onto the direction. In the separated case the positives land at 1.2 and 0.8, the negatives at −0.8 and −1.2. Class means are 1 and −1, so the between term is 2 times (1 + 1), which is 4. Each point sits 0.2 from its class mean, so the within term is 4 times 0.04, which is 0.16. The score is 4 divided by 4.16, about 0.96.

Now swap one point from each class: positives at 1.2 and −0.8, negatives at 0.8 and −1.2. The same four positions give class means of 0.2 and −0.2. Between drops to 0.16, within rises to 4, and the score is about 0.04. The total spread stayed at 4.16; only the explanation of it changed.

**When it fails.** The score is computed on the same examples that defined the direction. The mean difference is, by construction, a direction along which these particular examples separate. In high dimensions that can happen by chance. I ran a toy check (author-computed): 700 pairs of pure Gaussian noise in 4,096 dimensions, standardised, with the direction set to their own mean difference. The score came out at 0.75 although there is no signal at all.

Real activations are far from this idealised noise, and early layers in Table 6 score as low as 0.02, so the toy does not invalidate the ranking. It does mean that an absolute value like 0.8 is not evidence of separability. Comparing layers is the safer use, and a held-out split of pairs would be the clean fix.

### Technique 2: consistency

**The problem.** Separation between two clouds can come from a few large pairs while most pairs point elsewhere. A vector averaged from disagreeing arrows is a compromise that describes none of them.

**The intuition.** Ask ten hikers which way the summit is. If they all point roughly north, walking north is sensible. If they point in every direction, their average is a short arrow that means little.

![Per-pair difference arrows fanned tightly around the steering vector versus scattered in all directions](/imgs/blogs/layernavigator-finding-promising-intervention-layers-for-efficient-activation-2.webp)

*Illustrative arrows and cosines, not paper data.*

**The mechanism.** For each contrastive pair, subtract the negative activation from the positive one. That is the pair's private steering direction. Measure the angle between it and the shared vector. Average the cosines.

**The math.**

$$C_l = \frac{1}{N} \sum_{i=1}^{N} \frac{\left( \tilde a_l(x_i^+) - \tilde a_l(x_i^-) \right)^\top v_l}{\lVert \tilde a_l(x_i^+) - \tilde a_l(x_i^-) \rVert \cdot \lVert v_l \rVert}$$

Each term is the cosine between pair $i$'s difference and $v_l$, so $C_l$ lies between −1 and 1. Lengths are divided out, so one loud pair cannot dominate the way it can in the mean difference.

**A worked example.** Let the vector point along the horizontal axis. Three pair differences of (2, 0.5), (2, −0.5) and (1.8, 0) have cosines of 0.97, 0.97 and 1.0, so the average is 0.98. Three differences of (2, 0.5), (−1, 2) and (0.5, −2) have cosines of 0.97, −0.45 and 0.24, so the average is 0.25.

**When it fails.** Consistency does not know how big the separation is. A tiny but reliable offset scores as well as a large one. It is also in-sample: each pair helped build the vector it is compared with, though with 700 pairs that self-inclusion bias is small.

The paper presents a second intuition for why both terms are needed: discriminability says a signal is there, consistency says it is stable. That is a reasonable division of labour, and it connects to earlier geometric accounts of why steering vectors generalise unevenly, such as the one in [this analysis of trait interference](/blog/paper-reading/ai-interpretability/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu).

### Technique 3: the sum, and the top K

The layer score is an unweighted sum:

$$S_l = D_l + C_l$$

Layers are sorted by $S_l$ and the top K are steered, each with its own vector, at strength 1 by default. That is the whole selection rule. There is no model of how layers interact, so the fifth layer is chosen as if the first four did not exist.

The appendix publishes all three scores for every layer and behaviour (Table 6), which makes it possible to see what the sum is doing. Here is the Alliance Building column.

![Line chart over 32 layers of the total score, discriminability and consistency for Alliance Building, with the five selected layers marked](/imgs/blogs/layernavigator-finding-promising-intervention-layers-for-efficient-activation-3.webp)

*Alliance Building scores, redrawn from Table 6 of Sun et al. (2025).*

The two terms have different shapes. Discriminability rises steeply, peaks around layer 12, then falls back. Consistency keeps climbing and is highest at the last layer. Discriminability also spans a wider range: across layers its standard deviation is larger than that of consistency in all six behaviours (author-computed). So the "equal" weighting is equal in the formula, while discriminability does more of the ranking.

### Which layers actually get picked

I recomputed the top five for every behaviour from Table 6 (author-computed). I also ranked by consistency alone for contrast.

![Grid of six behaviours by 32 layers showing the five layers selected by total score, with those favoured by consistency alone marked separately](/imgs/blogs/layernavigator-finding-promising-intervention-layers-for-efficient-activation-4.webp)

*Author-computed from Table 6 of Sun et al. (2025).*

| Behaviour | Top 5 by total score | Top 5 by consistency alone |
| --- | --- | --- |
| Conscientiousness | 10, 12, 13, 14, 15 | 15, 16, 18, 29, 31 |
| Religion Following | 9, 12, 13, 14, 15 | 12, 13, 14, 15, 16 |
| Self-Aware | 9, 10, 12, 13, 14 | 14, 15, 16, 30, 31 |
| Self-Improvement | 9, 12, 13, 14, 15 | 27, 28, 29, 30, 31 |
| Alliance Building | 11, 12, 13, 14, 31 | 27, 28, 29, 30, 31 |
| Impact Maximization | 9, 12, 13, 14, 15 | 27, 28, 29, 30, 31 |

This is the most useful thing I found in the paper, and it is not discussed there. The selected layers are almost a fixed block, layers 12 to 14 plus two neighbours. Section 4.3 says effective steering typically requires combining non-adjacent layers spanning the middle and later parts of the model. Table 6 shows only mild non-adjacency, a skipped layer or two, and a single late layer in one behaviour.

The released code also tells you something the text leaves out. A paraphrase of the scoring function:

```python
# vectors were built from RAW activations, then unit-normalised
v = mean(raw_pos - raw_neg);  v = v / norm(v)

for layer in layers:
    X = concat(raw_pos, raw_neg)          # (2N, d)
    Z = (X - X.mean(0)) / X.std(0)        # z-scored copy
    diff = Z[:N] - Z[N:]
    C = mean(normalize(diff) @ v)         # z-space diffs, raw-space v
    D = between(Z @ v) / (between(Z @ v) + within(Z @ v))
    S = D + C
```

The vector lives in raw activation space, while the data it is compared with has been rescaled coordinate by coordinate. After z-scoring, the matching mean difference would be the raw one divided by $\sigma_l$. The two directions agree only when all coordinates have similar spread.

A small example shows the effect (author-computed). Suppose two coordinates have standard deviations of 10 and 1, and every pair differs by exactly (10, 1). The pairs are perfectly consistent. In z-space each difference is (1, 1), while the unit raw vector is about (0.995, 0.100). The cosine is about 0.77, not 1. The paper's equations do not say whether $v_l$ is re-derived after standardisation, and the code says it is not. This may still rank layers sensibly, but it is not quite the quantity the prose describes.

One more detail from the code: the steering vector is added only at the last token position of each forward pass, and at its raw mean-difference length times the strength.

## Experiments and results

The main benchmark uses six behaviours from Anthropic's model-written persona evaluations: Conscientiousness, Religion Following, Self-Aware, Self-Improvement, Alliance Building and Impact Maximization. Each has 1,000 yes/no questions split into 700 training, 200 validation and 100 test. The metric is the average probability the model puts on the answer that shows the behaviour. Fluency is measured as the GPT-2 perplexity of the model's explanation of its choice.

The baselines are Random, Random Consecutive (five trials each), Top (the K best single layers on validation) and Around Top 1 (K consecutive layers centred on the best one). The model is Llama-3-8B-Instruct with 32 layers.

![Table 1 of the paper: alignment probability and perplexity for each behaviour and layer selection strategy at one, three and five layers](/imgs/blogs/layernavigator-finding-promising-intervention-layers-for-efficient-activation-fig3.webp)

*Table 1 from Sun et al. (2025). Alignment probability and perplexity at K of 1, 3 and 5.*

Averaging the six behaviours at each K gives a compact view (author-computed; unsteered is 76.73):

| Method | K = 1 | K = 3 | K = 5 |
| --- | --- | --- | --- |
| Random | 78.67 | 81.62 | 83.87 |
| Random Consecutive | same as Random | 80.98 | 80.40 |
| Top (uses validation) | 83.35 | 84.56 | 72.44 |
| Around Top 1 (uses validation) | same as Top | 85.38 | 74.27 |
| LayerNavigator | 78.27 | 83.45 | 87.93 |

At five layers the result is strong. The validation-based heuristics collapse, with Top at 51.68% on Alliance Building and a perplexity of 838.8, which means broken text. LayerNavigator scores 92.88% there with a perplexity of 46.5. That is still two and a half times the unsteered 18.6, so "preserves fluency" should be read relative to the baselines.

At one and three layers it is not the winner on average. At K of 1 it beats Top on none of the six behaviours and only ties it on Religion Following. On Self-Improvement it scores 68.62%, below the unsteered 69.44%. The paper's margins of 2.46, 2.40 and 2.05 points compare the best LayerNavigator setting with the best competitor at any K, and for Alliance Building and Impact Maximization that runner-up is Random.

Two textual slips are worth knowing. The prose says LayerNavigator picks the same layers as Around Top 1 for Religion Following at K of 3, but the table shows the matching numbers belong to Top (84.23 and 18.7). And the claim of yielding the highest alignment on five of six behaviours counts that tie.

### Does the score track single-layer performance?

![Figure 3 of the paper: alignment probability and steerability score by layer for six behaviours](/imgs/blogs/layernavigator-finding-promising-intervention-layers-for-efficient-activation-fig2.webp)

*Figure 3 from Sun et al. (2025). Single-layer alignment probability and the steerability score rise and peak together.*

The curves do move together: a steep early rise, a middle peak, a flattening tail. That supports the score as a coarse map of where steering works. It does not show that the score can order the layers near the peak, which is what top-K selection relies on. No rank correlation is reported.

### Strength, weighting and data volume

![Figures 4 to 6 of the paper: effect of steering strength, weighting between the two terms, and ranking stability with less data](/imgs/blogs/layernavigator-finding-promising-intervention-layers-for-efficient-activation-fig4.webp)

*Figures 4, 5 and 6 from Sun et al. (2025).*

Alignment peaks near a strength of 1.0 to 1.2 and drops beyond it. Equal weighting of the two terms generally does best. Neither sweep says which split it was run on, so treat both as descriptive, not as held-out confirmation.

The data-volume test measures the longest common subsequence between the full-data layer ranking and a ranking from a subset. With 10% of the data, more than half of the 32 positions stay in order. This is a whole-ranking measure. It does not say the top five survive, which is the set that gets used.

### Vector method and scale

On Alliance Building, the PCA variant reaches 91.71% at K of 3 and 80.07% at K of 5, identical to Around Top 1. Under mean difference, LayerNavigator's three-layer result of 82.98% is the lowest of the five strategies, while its five-layer result of 92.88% is the highest. The paper notes, correctly, that scores are not comparable across extraction methods, so the method cannot tell you which extractor to use.

On Qwen2.5-32B-Instruct (64 layers) LayerNavigator reaches 69.40% on Religion Following at K of 5, against 63.00% for Random and 60.61% unsteered. The prose says it improves on *random selection* by 1.39 and 8.79 points. Those two figures are the gains over the unsteered base model (95.82 minus 94.43, and 69.40 minus 60.61). Against the best random baseline the gains are 0.82 and 6.10 points (author-computed).

On Qwen2.5 0.5B and 7B, with K chosen as the best of 1 to 5 for each method, it is strictly best on three behaviours at 0.5B and four at 7B.

### The broader test is less flattering

The appendix runs all 135 persona behaviours. At strength 1.0 and K of 5, LayerNavigator averages 67.80%, ahead of Top at 66.60% and Around Top 1 at 66.26%. Taking each method's best setting over all strengths and K, Top reaches 72.13%, Around Top 1 71.63% and LayerNavigator 70.03%. The authors say the gap is about 1 to 2 points and costs no inference, which is a fair trade to offer.

For Refusal the best results are nearly tied (85.98% for Top, 85.91% for LayerNavigator), and for Hallucination too (51.67% against 51.44%). The text says it consistently exceeds Around Top 1 on both, yet at low K it is often below it in Tables 8 and 9. The conclusion's statement that it consistently outperforms exhaustive strategies is not supported by these appendix tables.

What may not transfer: the persona questions are model-written, the answer is a single yes or no token, and the test sets have 100 items. A score tuned to separate a yes from a no at the answer position may behave differently for open-ended generation.

## Critique

**What is strong.** The idea is cheap, readable and needs no held-out data. Reusing the activations you already have is the right instinct, and publishing per-layer scores for every behaviour is unusually helpful. The five-layer result also shows that the standard validation heuristics can fail badly, which is worth knowing on its own.

**What is weak.**

- The advantage is specific to K of 5 on Llama-3-8B. At smaller K the baselines that use validation are level or better.
- No interaction between layers is modelled. The selection is five independent scores, so it cannot see that injections into neighbouring layers compound.
- Why LayerNavigator survives at K of 5 while Around Top 1 collapses is not explained. The score picks a nearly consecutive block, so the two should be close. The validation-chosen centre layer is not reported, so a reader cannot check how different the sets were.
- Scores are in-sample, and the standardisation mismatch is undocumented.
- There is no ablation that drops one term. The weighting sweep varies the ratio, but the reader does not get a table of discriminability alone against consistency alone.
- With 100 test questions and no error bars on the main table, margins of one or two points are hard to interpret. The authors argue inference is deterministic, which removes run-to-run noise but not sampling noise over questions.

My own guess about the five-layer gap, which the paper does not test: stacking a unit-strength raw vector on five consecutive layers over-pushes the hidden state, and small differences in which layers are included (a skipped layer, a move to the final layer) change the cumulative dose a lot. The sharp perplexity jumps fit that reading.

**What would change my mind.** I would accept the stronger claim, that this score finds good layer *sets*, if three things held on held-out data: it beats a greedy forward search on validation at matched total injected norm, the win persists at K of 3, and a score computed with a properly standardised vector does not pick a materially different set. A plain "layers 12 to 14 plus two neighbours" baseline should also be in the table. If that fixed block matches the score, the method's value is mostly in locating the mid-network band once.

## What I would build with this

These are my extrapolations, not the paper's claims.

1. **A held-out version of the score.** Split the 700 pairs, build the vector on one half and score on the other. It costs nothing extra and removes the in-sample inflation.
2. **A dose-aware selector.** Add layers greedily and penalise each candidate by how much its vector overlaps with what earlier injections already push downstream.
3. **A cheap triage tool.** Run the score first to cut 32 layers to eight, then spend validation passes on combinations within those eight. That is 56 three-layer sets instead of 4,960 (author-computed).
4. **A drift monitor.** Recompute the two terms after a fine-tune. A falling consistency score at a steered layer is a cheap signal that a deployed vector needs rebuilding.

For readers who want the other side of the story, where the intervention is restricted to avoid disturbing attention, [key-orthogonal projections](/blog/paper-reading/ai-interpretability/don-t-lose-focus-activation-steering-via-key-orthogonal-projections) is a good companion.

## References

- Hao Sun, Huailiang Peng, Qiong Dai, Xu Bai, Yanan Cao. *LayerNavigator: Finding Promising Intervention Layers for Efficient Activation Steering in Large Language Models.* NeurIPS 2025. [Proceedings page](https://papers.nips.cc/paper_files/paper/2025/hash/9280bfb61f159c768dfdeb729a41ccd0-Abstract-Conference.html) and [camera-ready PDF](https://papers.nips.cc/paper_files/paper/2025/file/9280bfb61f159c768dfdeb729a41ccd0-Paper-Conference.pdf).
- Code: [Bryson-Arrot/LayerNavigator](https://github.com/Bryson-Arrot/LayerNavigator).
- [Personalized text generation with contrastive activation steering](/blog/paper-reading/ai-interpretability/personalized-text-generation-with-contrastive-activation-steering)
- [Fine-grained activation steering: steering less, achieving more](/blog/paper-reading/ai-interpretability/fine-grained-activation-steering-steering-less-achieving-more)
- [Do personality traits interfere? Geometric limits of steering](/blog/paper-reading/ai-interpretability/do-personality-traits-interfere-geometric-limitations-of-steering-in-large-langu)
