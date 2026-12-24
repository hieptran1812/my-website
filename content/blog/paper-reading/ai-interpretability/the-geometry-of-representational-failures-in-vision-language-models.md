---
title: "The Geometry of Representational Failures in Vision Language Models: Why a VLM Cannot Find the Red Square"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How Savietto et al. pull color and shape concept vectors out of Qwen, InternVL and Gemma, prove they are causal by steering a red rose blue, and show that cosine overlap between those vectors predicts which multi-object scenes the model gets wrong."
tags: ["paper-reading", "interpretability", "representation-geometry", "vision-language-models", "concept-vectors", "activation-steering", "binding-problem", "linear-representation-hypothesis", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "The Geometry of Representational Failures in Vision Language Models"
  authors: "Daniele Savietto, Declan Campbell, André Panisson, Marco Nurisso, Giovanni Petri, Jonathan D. Cohen, Alan Perotti"
  venue: "ICML 2026"
  url: "https://arxiv.org/abs/2602.07025"
---

> [!tldr]
> - **Claim.** Vision language models fail at simple multi-object tasks (find the red square among colored shapes, pick the most similar color) because the vectors that encode different concepts overlap in a shared latent space. The more two concepts overlap, the more the model confuses them.
> - **Mechanism.** Average the vision tokens of images that contain a concept, subtract the global average, and you get a "concept vector". Swapping one concept vector for another inside the tokens makes Qwen describe a red rose as blue.
> - **Surprise.** Linear probes that classify color at 99 to 100% accuracy produce directions that steer almost nothing (3.7% on Qwen and Gemma, 0% on compositional objects). The humble class average steers at 84.7 to 95.7%.
> - **Payoff.** The maximum cosine similarity between the target and the hardest distractor correlates with visual-search accuracy at r = −0.90 to −0.97 when the target is present, and concept-vector similarity tracks model confidence far better than physical hue distance (r = 0.78 to 0.84 versus 0.60 to 0.66).
> - **Limits.** Everything is correlational at the task level, measured at one layer (the output of the vision projection), on synthetic shapes and six basic colors.

![Figure 2 from Savietto et al. (2026): the image, prompt and weights are unchanged; only the vision tokens are edited, and Qwen now describes a blue rose](/imgs/blogs/the-geometry-of-representational-failures-in-vision-language-models-fig1.webp)

The picture above is the whole paper in one panel. The top row is Qwen2.5-VL describing a red rose. The bottom row is the same image, same prompt, same weights, with one edit applied to the vision tokens before the language model reads them: the "red" component is removed and an equal amount of "blue" is put in its place. The model now writes about a blue rose. The rest of this post explains how that edit is built and how the same geometry predicts when the model fails on its own.

## The problem: a model that can describe a cathedral but cannot find a red square

Show a modern VLM a grid of 30 colored shapes and ask "is there a red square?". It will often say yes when there is only a red circle and a blue square, or say no when the red square is sitting in plain view. Humans make the same error under time pressure: Treisman's binding problem, where overloaded attention blends features from different objects into "illusory conjunctions".

The human fix is serial attention: one object at a time. A VLM processes every object in a single feedforward pass, so all the concepts in the scene share one vector space at once. If "red square" and "red circle" point in similar directions, there is nowhere to put them that keeps them apart.

This paper asks: can we find directions encoding visual concepts inside open-weight VLMs, are they causal, and does their overlap predict errors? Yes to all three, with caveats. If you have read the [linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis) or [superposition](/blog/machine-learning/ai-interpretability/what-is-superposition) posts on this site, this is the same story told for vision tokens, with the failure modes front and center.

## Contributions

1. **Three concept-vector extractors compared**: attention probe, PCA-regularized probe, centroid.
2. **A causal test** by projection-swap steering. Centroids win almost everywhere; raw probes fail almost completely.
3. **A map of the geometry**: color and shape factorize, hues form a language-warped loop, and the geometry matches across three model families.
4. **Geometry predicts behavior**: cosine overlap tracks visual-search accuracy and color-similarity confidence.

## Setting: where the concept vectors live

The three models are Qwen2.5-VL 7B, InternVL2.5 8B and Gemma 3 12B. Each has a vision encoder (a ViT) followed by a projection layer that maps image patches into the language model's embedding space. A 448×448 synthetic image becomes a sequence of $L = 256$ vision tokens.

Formally, for an image $x$ the encoder outputs $H = (h_1, \dots, h_L)$ with each $h_t \in \mathbb{R}^d$. Here $t$ indexes the token (one per image patch) and $d$ is the language model's residual width: 3584 for Qwen, 4096 for InternVL, 3840 for Gemma. All probing and steering happens on these vectors, at the output of the multimodal projection, before the language model has done any work on them. The goal is a unit vector $\hat v_c \in \mathbb{R}^d$ for each concept $c$ ("red", "square", "red square"). So every result is about what the vision side hands to the language model, not how the language model reasons over it.

## Technique 1: three ways to distill a concept vector

### The problem

A direction is only useful if the model itself uses it. A classifier can separate "red" images from "non-red" images using any feature that happens to correlate with red in the training set.

### The intuition

Think of two ways to find "north" in a city. One is to ask a surveyor to draw the line that best separates the northern districts from the southern ones (a probe). The surveyor will happily use an east-west river as the boundary. The other is to stand in the middle of the northern districts and point from the city center to where you are standing (a centroid). That arrow is crude but it points at the thing itself.

![A scatter of illustrative tokens: the centroid concept vector runs from the global mean to the red cluster's center, while a probe's normal is free to tilt toward a shortcut direction](/imgs/blogs/the-geometry-of-representational-failures-in-vision-language-models-2.webp)

### The mechanism

The **attention probe** learns a direction $u_c$: tokens are scored by their alignment with $u_c$, softmax-weighted into one average token, projected on $u_c$ again, and passed through a sigmoid.

The **centroid** averages tokens from images containing concept $c$ and subtracts the average of all tokens, removing what every token shares ("object", "white background").

The **PCA probe** keeps only the part of each probe vector that lies in the subspace a compositional code needs.

### The math

The attention probe, with learnable $u_c \in \mathbb{R}^d$ and scalars $b_{\text{att}}, w_{\text{out}}, b_{\text{out}}$:

$$
\alpha_t = \frac{\exp(h_t^\top u_c + b_{\text{att}})}{\sum_{\tau=1}^{L} \exp(h_\tau^\top u_c + b_{\text{att}})}, \qquad
\hat y = \sigma\!\left( \Big( \sum_{t=1}^{L} \alpha_t h_t \Big)^{\!\top} u_c \, w_{\text{out}} + b_{\text{out}} \right)
$$

Here $\alpha_t$ is the attention weight on token $t$ (the weights sum to one over the sequence), $\sigma$ is the logistic sigmoid, and $\hat y \in (0,1)$ is the predicted probability that concept $c$ is in the image. The candidate vector is $\hat v^{(c)}_{\text{probe}} = u_c / \lVert u_c \rVert$.

The centroid. Let $F_c$ be the set of token embeddings collected from images that contain $c$, $\mu_c = \mathbb{E}_{h \in F_c}[h]$ their mean, and $\mu_{\text{glob}}$ the mean over all tokens:

$$
v^{(c)}_{\text{raw}} = \mu_c - \mu_{\text{glob}}, \qquad \hat v^{(c)}_{\text{rec}} = \frac{v^{(c)}_{\text{raw}}}{\lVert v^{(c)}_{\text{raw}} \rVert}
$$

The PCA probe. With $N$ colors and $N$ shapes there are $N^2$ object vectors. If color and shape combine additively, those vectors live in a subspace of dimension $(N-1) + (N-1) = 2N - 2$: each factor contributes $N$ values, and one degree of freedom per factor is absorbed by the shared mean. Let $V \in \mathbb{R}^{d \times (2N-2)}$ hold the top ${2N-2}$ principal components of the $N^2$ probe vectors as orthonormal columns. Then

$$
v_{\text{PCA}} = V V^\top \hat v_{\text{probe}}
$$

is the orthogonal projection of each probe vector onto that subspace. With $N = 6$ that keeps 10 of the 36 directions' worth of variation.

### Worked micro-example

Take a 2D toy. Suppose the global mean token is $\mu_{\text{glob}} = (1, 1)$ and the mean of tokens from red-object images is $\mu_{\text{red}} = (3, 1.5)$. Then $v_{\text{raw}} = (2, 0.5)$, its length is $\sqrt{4.25} \approx 2.06$, and $\hat v_{\text{red}} \approx (0.97, 0.24)$.

Now suppose in the training set every red object also happened to be drawn slightly larger, and size lives on the second axis. A probe can reach perfect accuracy with a normal like $(0.6, 0.8)$ that leans on size. Its accuracy is flawless; its direction is wrong by about 39°, close to the 43° gap between the two arrows in the scatter above. Steering along it would mostly change size, not color. The next section shows this is not hypothetical.

### When it fails

Centroids assume a concept adds a roughly constant offset; a nonlinearly encoded concept gets blurred into its mean. Probes fail differently: high accuracy certifies separability, not causal relevance.

## Technique 2: projection-swap steering as the causal test

### The problem

If the vectors are not the ones the model uses, their geometry says nothing about the model. We need an intervention: change the vector, see whether behavior changes as predicted.

### The intuition

Each token carries a "red" dial. Steering reads it, sets it to zero, and turns a "blue" dial up to the same reading, leaving everything else alone.

### The mechanism and math

For every token $h_t$ of an image containing concept $A$, with unit vectors $\hat v_A$ (source) and $\hat v_B$ (target):

$$
h'_t = h_t - (h_t^\top \hat v_A)\, \hat v_A + (h_t^\top \hat v_A)\, \hat v_B
$$

The scalar $h_t^\top \hat v_A$ is how strongly token $t$ expresses $A$. The middle term removes that component; the last term adds the same amount along $B$. Unlike most steering methods, which add a fixed vector times a global strength hyperparameter, the strength here is per token and comes from the token itself.

### Worked micro-example

Let $\hat v_A = (1, 0)$ be "red", $\hat v_B = (0.6, 0.8)$ be "blue", and a rose-patch token $h = (2, 1)$.

| Step | Value |
| --- | --- |
| Projection on red: $h^\top \hat v_A$ | 2 |
| Remove red: $h - 2\hat v_A$ | (0, 1) |
| Add blue: $+\, 2 \hat v_B$ | (1.2, 1.6) |
| Result $h'$ | (1.2, 2.6) |

The component $(0, 1)$ orthogonal to red rides through untouched. Check: $h'^\top \hat v_B = 0.72 + 2.08 = 2.8$, so the token now expresses blue strongly. Note one subtlety: because red and blue are not orthogonal here, $h'^\top \hat v_A = 1.2$, not zero. Red leaks back through the blue vector itself: a first glimpse of the thesis that overlapping concept vectors cannot be cleanly separated.

![The worked example drawn in 2D: the red component of the token is removed and an equal-length blue component is added, while the perpendicular part rides along unchanged](/imgs/blogs/the-geometry-of-representational-failures-in-vision-language-models-1.webp)

### The test protocol

For color, the vectors come from synthetic single-shape images with one RGB value per color. They are then tested on 60 labeled real photos (10 per color), steering each image to each other color: 300 operations. Only images the model first answers correctly are kept; success means it now names the injected color.

For color-shape objects (36 = 6 colors × 6 shapes), success is a strict three-way criterion on synthetic scenes: after steering A to B, the model must report B present, stop reporting A, and still report an untouched control object C.

### Results

| Method | Color, real photos (Qwen / InternVL / Gemma) | Color-shape, synthetic (Qwen / InternVL / Gemma) |
| --- | --- | --- |
| Attention probe | 3.7% / 61.1% / 3.7% | 0.0% / 2.0% / 0.0% |
| PCA probe | 32.2% / 92.0% / 16.3% | 44.2% / 46.8% / 17.9% |
| Centroid | 84.7% / 88.4% / 95.7% | 78.1% / 35.9% / 75.3% |

*Source: Tables 1 and 2 of the paper.*

The striking part is the probe rows next to their classification accuracy. The color probes score 99.6 to 100% on held-out data (Table 6), and the color-shape probes 98.0 to 99.9% (Table 10). Near-perfect classifiers, near-zero steering. PCA regularization recovers a lot by discarding non-factorial directions, which supports the shortcut reading.

The centroid is the most consistent, but not universally best. On InternVL the PCA probe wins both tests (92.0% versus 88.4% for color; 46.8% versus 35.9% for objects). An appendix also tries shape steering on 297 VQA/COCO images, and it is much weaker: 19.7% for Qwen and 25.8% for Gemma with centroids. The authors argue shape is context-dependent in natural images in a way color is not.

## Technique 3: reading the geometry

With vectors that pass the causal test, the paper asks what shape the space has.

### Compositionality: color and shape factorize

![Figure 3 from Savietto et al. (2026): cosine similarities between the 36 color-shape concept vectors in Gemma, with large color blocks, shape sub-diagonals, and three cleanly separated histograms](/imgs/blogs/the-geometry-of-representational-failures-in-vision-language-models-fig2.webp)

Order the 36 objects by color and plot every pairwise cosine. Large blocks appear on the diagonal (same color), and thin stripes run parallel to it (same shape, different color). The histograms underneath show three separated clusters: same color, same shape, and neither. Similarity depends on *whether* two objects share a feature, not *which* feature. This holds across all three models and all extraction methods.

The simplest model that produces this picture is additive. Write each object vector as

$$
v_{(i,j)} = a\, c_i + b\, s_j, \qquad a^2 + b^2 = 1
$$

where $c_i$ is the color vector for color $i$, $s_j$ the shape vector for shape $j$, all of them unit length and mutually orthogonal, and $a, b$ weight the two factors. Then two objects sharing only a color have cosine $a^2$, two sharing only a shape have cosine $b^2$, and two sharing neither have cosine 0.

**Worked example (my illustrative numbers, not the paper's).** Pick $a^2 = 0.6$, $b^2 = 0.4$. Red square versus red circle: 0.6. Red square versus blue square: 0.4. Red square versus blue circle: 0. A 3×3 toy grid of those values reproduces the block-plus-stripe structure of the real matrix.

![A toy compositional code for 3 colors and 3 shapes: same-color pairs at 0.6 form diagonal blocks, same-shape pairs at 0.4 form stripes, everything else is 0](/imgs/blogs/the-geometry-of-representational-failures-in-vision-language-models-3.webp)

Compositionality is what makes generalization possible: the model can recognize a purple pentagon it has rarely seen because "purple" and "pentagon" each carry their own direction. It is also what makes binding hard: a red circle plus a blue square contains exactly the parts of a red square, so blended tokens look like a red square is there.

### A circular, language-warped color manifold

Next the authors compute centroid vectors for 100 hues spaced evenly around the HSV wheel.

![Figure 4 from Savietto et al. (2026): (a) cosine heatmap of 100 hue vectors in Qwen, (b) their first three principal components forming a closed loop, (c, d) the semantic similarity function per hue with the average in black](/imgs/blogs/the-geometry-of-representational-failures-in-vision-language-models-fig3.webp)

Panel (b) shows a closed 1D loop, consistent with the circular features that [Engels et al. found in language models](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear). But the loop is not a perfect circle. Hues that English calls "green" bunch tightly together, and boundaries between named colors stretch apart. The authors call this the geometric signature of the "accordion effect" of categorical perception: compression within a category, separation between categories. They explicitly do not claim categorical perception, and leave open whether the warping comes from the language model's vocabulary.

To quantify the shape of the loop they define the semantic similarity function. For a hue $h$ (in degrees) with unit concept vector $\hat v(h)$ and a hue displacement $\Delta$:

$$
g_h(\Delta) = \hat v(h)^\top \hat v(h + \Delta)
$$

So $g_h(0) = 1$, and $g_h(\Delta)$ tells you how much the representation of hue $h$ overlaps with a hue $\Delta$ degrees away. Averaging over $h$ gives $g(\Delta)$, the black curve in panels (c, d).

The profile has two regimes. For $|\Delta| \lt 90^\circ$ similarity decays monotonically: this is **local generalization**, the reason "crimson" and "scarlet" both map to red. Beyond 90° it reaches a minimum and then rises again in small ripples: **distal interference**. The paper calls this a "Mexican hat" profile and relates it to the rippled representations found in LLM counting features.

![The shape of the average similarity function sketched schematically: a central peak for local generalization, a dip, and ripples in the tails, compared against a straight linear HSV decay](/imgs/blogs/the-geometry-of-representational-failures-in-vision-language-models-4.webp)

The ripples mean very different hues are less orthogonal than you would expect. This is the "curse of generalization" in one curve: the smoothness that lets the model treat neighboring shades as the same color also prevents distant colors from being perfectly separable.

Finally, a representational similarity analysis compares the 100×100 hue similarity matrices across models. The Pearson correlations are 0.93 (Qwen vs InternVL), 0.94 (Qwen vs Gemma) and 0.98 (InternVL vs Gemma).

## Experiments: geometry predicts errors

### Visual search

Synthetic images contain 2 to 40 colored shapes, and the model is asked whether a specific color-shape conjunction is present. The interference level is controlled by $P_{\text{int}} \in \{0, 0.25, 0.5, 0.75, 1\}$, the fraction of distractors that share exactly one feature with the target. The dataset has 4,752 images, half with the target present.

The predictor is purely geometric. For each image, take the target's centroid vector and every distractor's, compute the maximum cosine similarity, and bin trials by it. Using the toy numbers from before: a red square among a blue star and a green circle has max similarity 0; add a red circle and it jumps to 0.6. The predictor never sees the multi-object scene it predicts.

![Figure 6 from Savietto et al. (2026): Qwen's visual-search accuracy falls as the most similar distractor gets closer to the target, for target-present (orange) and target-absent (blue) trials](/imgs/blogs/the-geometry-of-representational-failures-in-vision-language-models-fig4.webp)

Accuracy declines as the hardest distractor gets closer. For Qwen the plotted accuracy starts near 1.0 at a max similarity of 0.4 and drops toward roughly 0.75 to 0.8 in the highest bins (read off Figure 6, not a number the paper tabulates).

| Pearson r (max similarity vs accuracy) | Qwen | InternVL | Gemma |
| --- | --- | --- | --- |
| Target present | −0.90 | −0.90 | −0.97 |
| Target absent | −0.83 | −0.88 | −0.69 |

*Source: Table 4.*

The two rows are one failure seen twice: near-miss distractors cause misses when the target is present and hallucinated targets (illusory conjunctions) when it is absent.

### Color similarity and confidence

The second task, from Nurisso et al. (2026), shows the model a setup image of 4 to 12 labeled color squares and a query image of one color, and asks which labeled color is most similar. With $l_i$ the logit of option $i$ out of $N$ and $I = \arg\max_i l_i$ the chosen option:

$$
\text{logit-sep} = l_I - \frac{1}{N-1} \sum_{i \neq I} l_i
$$

The matching predictor uses a similarity function $g$ between the query color $c_Q$ and each option $c_i$:

$$
\text{sim-sep} = g(c_I, c_Q) - \frac{1}{N-1} \sum_{i \neq I} g(c_i, c_Q)
$$

**Worked example.** Four options with logits 12, 8, 6, 4: the model picks the first, and logit-sep $= 12 - 18/3 = 6$. If the concept-vector cosines to the query are 0.9, 0.7, 0.3, 0.1, then sim-sep $= 0.9 - 1.1/3 \approx 0.53$. A scene where two options both sit near 0.9 would have a small sim-sep and, the paper predicts, a small logit-sep.

Two choices of $g$ are compared: a linear decay in HSV hue distance, and the cosine between centroid concept vectors.

![Figure 8 from Savietto et al. (2026): for InternVL, logit separation tracks concept-vector similarity separation (right, r = 0.82) more tightly than hue similarity separation (left, r = 0.63)](/imgs/blogs/the-geometry-of-representational-failures-in-vision-language-models-fig5.webp)

| | Qwen | InternVL | Gemma |
| --- | --- | --- | --- |
| Hue sim-sep vs logit-sep (r) | 0.664 | 0.627 | 0.597 |
| Concept-vector sim-sep vs logit-sep (r) | 0.843 | 0.822 | 0.777 |
| Hue predicts chosen answer | 72.3% | 71.6% | 67.1% |
| Concept vectors predict chosen answer | 74.6% | 70.9% | 69.6% |

*Source: Table 5.*

Both predictors guess the model's *answer* about equally well (about 70 to 75%). But concept vectors predict the model's *confidence* much better. The model's choices roughly follow physical color, while its uncertainty follows its internal geometry: when two options fall in the same compressed language category, the model hesitates even if their hues are far apart.

### What is load-bearing and might not transfer

- **One layer.** Every vector is read at the vision projection output. The language model may sharpen or blur the geometry in later layers; the paper does not look.
- **Synthetic stimuli.** Centroids for objects come from 2,916 single-shape images (36 objects × 81 positions). Color transfers to photos; shape mostly does not.
- **Six basic colors and six shapes.** Textures or object parts may factorize less cleanly.
- **Binned correlations.** The visual-search r values are computed over bins of trials, which smooths per-image noise and inflates r relative to a per-trial correlation.

## Critique

**What is strong.** The probe-versus-centroid result is a genuinely useful methodological lesson, well beyond VLMs: classification accuracy near 100% certified nothing about causal use. The projection-swap steering rule is clean, parameter-free and self-scaling. Cross-model consistency makes a one-model artifact unlikely, and Table 5 is a sharp dissociation, not just "our metric correlates too".

**What is weak.** The link from geometry to errors is correlational. The steering experiments show the vectors are causal for *reporting a concept*; they do not show that the overlap is *what causes* search failures. A direct test would be to push two concept vectors apart (or together) and show the error rate moves. The visual-search predictor also confounds similarity with feature sharing by construction: a high max cosine almost always means a distractor shares a color or a shape, so a predictor that simply counted near-miss distractors might do as well. That baseline is missing.

**Smaller issues.** Equation 2 is described as projecting the centroid onto the subspace orthogonal to the global mean, but the written formula is a subtraction, which is a different operation unless the vectors happen to align. The "additive binding" explanation for the centroid win is stated, not tested, and the "accordion effect" rests on a qualitative reading of the heatmap rather than a measured within- versus between-category spacing.

**What would change my mind.** If an intervention that orthogonalizes the target and distractor concept vectors (for example, projecting the shared color component out of distractor tokens) left visual-search accuracy unchanged, I would stop believing geometric interference is the mechanism and start believing it is a symptom of something upstream, such as attention routing in the language model. Conversely, if that intervention restored accuracy on high-interference trials, the paper's thesis would go from well-supported correlation to established mechanism.

## What I'd build with this

These are my extrapolations, not claims from the paper.

1. **A failure forecaster.** Before a VLM answers a counting or search query, compute the max concept-vector cosine among detected objects and route high-interference scenes to a slower path (crop and query objects one at a time: serial attention by hand).
2. **The interventional test above.** Orthogonalize distractor tokens against the target's concept vector at the projection layer and measure the change in accuracy per interference bin.
3. **Layer sweep.** Repeat the centroid extraction at every language-model layer and plot how the color manifold and the factorization change.
4. **Probe audits in general.** Any pipeline that trusts a probe direction because of high accuracy should run projection-swap steering as a gate. A 99% probe with 0% steering is a finding, not a tool.

## References

- Savietto, D., Campbell, D., Panisson, A., Nurisso, M., Petri, G., Cohen, J. D., Perotti, A. *The Geometry of Representational Failures in Vision Language Models.* ICML 2026. [arXiv:2602.07025](https://arxiv.org/abs/2602.07025), [PMLR](https://proceedings.mlr.press/v306/savietto26a.html), [ICML poster page](https://icml.cc/virtual/2026/poster/63080).
- Code: [github.com/danS4V/VLM_geometry](https://github.com/danS4V/VLM_geometry).
- On this site: [Not all language model features are one-dimensionally linear](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear), [the linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis), [what is superposition](/blog/machine-learning/ai-interpretability/what-is-superposition), [mechanisms of object localization in VLMs](/blog/paper-reading/computer-vision/mechanisms-of-object-localization-in-vision-language-models).
