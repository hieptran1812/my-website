---
title: "Visual Symbolic Mechanisms: How Vision Language Models Use Position IDs to Bind Features to Objects"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How seven vision language models keep a red square and a blue circle apart: three groups of attention heads that look up, select and dereference a spatial index, the patching and steering evidence for each, and what the link to binding errors does and does not prove."
tags: ["paper-reading", "vision-language-models", "binding-problem", "position-ids", "causal-mediation", "activation-patching", "representational-similarity-analysis", "activation-steering", "symbolic-mechanisms", "mechanistic-interpretability", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/visual-symbolic-mechanisms-emergent-symbol-processing-in-vision-language-models-fig1.webp"
excerpt: "A vision language model that sees red, blue, square and circle still has to work out which color goes with which shape. This paper finds the attention heads that do it by passing around a pointer to a location instead of the features themselves, and shows the pointer degrading when binding fails."
paper:
  title: "Visual symbolic mechanisms: Emergent symbol processing in Vision Language Models"
  authors: "Rim Assouel, Declan Campbell, Yoshua Bengio, Taylor Webb"
  venue: "ICLR 2026; read from arXiv 2506.15871v2"
  url: "https://arxiv.org/abs/2506.15871"
---

> [!tldr]
> **Claim.** Vision language models (VLMs) keep track of which features belong to which object by using **position IDs**: internal vectors that say where an object is without saying what it is. Three groups of attention heads handle them in sequence. **ID retrieval heads** find the ID of an object named in the prompt, **ID selection heads** pick the ID of the object to describe next, and **feature retrieval heads** use that ID to read the object's color and shape out of the image.
>
> **Why it matters.** Many embarrassing VLM failures, such as miscounting or reporting a red square that is not there, are binding failures. This paper offers a specific internal component to blame, and a way to edit it.
>
> **Most surprising result.** The index is relative in Qwen models. When a patched ID could mean either "center of the canvas" or "lower right of the group", every Qwen model tested follows the second reading almost 100% of the time.
>
> **Where it fails.** LLaVA-1.5 models show a much weaker version of that preference. The error-repair experiment recovers between 11% and 50% of the lost accuracy (author-computed), so damaged position IDs explain part of the binding problem, not all of it.

**Version note.** This post analyzes arXiv 2506.15871v2, dated 12 December 2025 and still marked "Preprint. Under Review." I could not download the ICLR 2026 PDF because OpenReview returned a bot check, so the camera-ready may differ in details. Every number below comes from the arXiv PDF. Values I read off a plot are marked as approximate, and anything I calculated is marked **author-computed**.

## The problem: a bag of features is not a scene

Show a model an image with a red square and a blue circle. Suppose its vision encoder detects four things perfectly: red, blue, square, circle. It still cannot answer "what color is the square?", because an image with a blue square and a red circle produces exactly the same list.

This is the **binding problem** from cognitive science. Reusable features are efficient, but something extra must record which ones go together in this particular scene.

![Two scenes with identical feature lists: a red square with a blue circle, and a blue square with a red circle. The list of features is the same for both, while features tied to a position ID differ.](/imgs/blogs/visual-symbolic-mechanisms-emergent-symbol-processing-in-vision-language-models-1.webp)

The cheapest fix is to give each location an index and attach features to the index. The two scenes now have different descriptions.

Earlier work found that text-only language models do something like this. They add a content-independent "binding ID" vector to the tokens of an entity and to the tokens of its attribute, then match the two later. A related line found heads that turn tokens into abstract variables, which we covered in [emergent symbolic mechanisms in LLMs](/blog/paper-reading/ai-interpretability/emergent-symbolic-mechanisms-support-abstract-reasoning-in-large-language-models).

The question here is whether VLMs do the same for images, where an object is not one token but a patch of several. The authors say yes, but with a different circuit and with visual space playing the role of the index.

## The task and the proposed circuit

The main task is **scene description with one object missing**. The model sees an image with several colored shapes and a prompt that names all but one of them: "This image contains a red square, a blue circle and a". The correct continuation is the remaining object, say "green triangle".

A feature list is not enough here. The model has to match each described object to a place in the image, work out which place has not been mentioned, and read the features found there.

The authors propose that VLMs do this in three stages. A coat check is a useful analogy. You hand over a description ("the long grey one") and the attendant finds the ticket number. Someone else looks at which tickets have been called and announces the next number. A third person takes that number to the rack and brings back whatever hangs there. The ticket number says nothing about the coat, and that is the point.

| Stage | Heads | Where they act | What goes in | What comes out |
| --- | --- | --- | --- | --- |
| 1 | ID retrieval | Prompt tokens of a named object | "orange triangle" | Position ID of that object |
| 2 | ID selection | Last token | IDs already mentioned | Position ID of the target object |
| 3 | Feature retrieval | Last token | Target position ID, as a query | Color and shape at that location |

![Figure 1 from Assouel et al. (2025): (a) the three-stage position ID circuit on a two-object image, (b) PCA of the last token at layers 19 and 27, (c) representational similarity by layer, (d) causal mediation scores for every head in Qwen2-VL.](/imgs/blogs/visual-symbolic-mechanisms-emergent-symbol-processing-in-vision-language-models-fig1.webp)

Panel (a) traces the two-object case. "Orange triangle" in the prompt is resolved to ID 0. The last token sees that ID 0 is taken and selects ID 1. ID 1 is then used to fetch "purple triangle". The other panels are the evidence.

## Evidence one: the last token codes place before content

**Problem.** If the circuit is real, there should be a moment when the last token knows *where* the answer is but not yet *what* it is.

The authors first project last-token activations of Qwen2-VL onto two principal components. At layer 19 the points form clean clusters by object position, while colors and shapes are fully mixed. At layer 27 it reverses: clusters follow features and positions are mixed.

A more careful test, representational similarity analysis (RSA), asks which trials the model treats as alike. If you sort photos into piles without explaining your rule, an observer can still infer it by comparing your piles with "same place" piles and "same object" piles.

Mechanically, you compute the cosine similarity between activations for every pair of trials, giving a trial-by-trial matrix. You then build template matrices for each hypothesis and correlate. The position template is

$$
\mathrm{RSM}_{\text{pos}}[i, t_1, t_2] = 1 - \frac{D\big(c(i, t_1),\, c(i, t_2)\big)}{\max_{t_1, t_2} D}
$$

where $i$ is the token being analyzed, $t_1$ and $t_2$ are two trials, $c(i,t)$ is the $(x, y)$ coordinate of the relevant object in trial $t$, and $D$ is Euclidean distance. Two trials with the object in the same spot score one, and the farthest pair scores zero. The feature template averages two matches:

$$
\mathrm{RSM}_{\text{feat}}[i, t_1, t_2] = \tfrac{1}{2}\big(\mathbb{1}[\text{same color}] + \mathbb{1}[\text{same shape}]\big)
$$

**Tiny example (author-computed, invented activations).** Take four trials whose targets are a red square on the left, a red square on the right, a blue circle on the left, and a blue circle on the right. Suppose the model's similarity is 0.9 for same-side pairs and 0.1 or 0.2 otherwise. Across the six distinct pairs, the correlation with the position template is 0.99 and with the feature template it is −0.40. That layer is coding place.

![Worked RSA example with four trials. The model's similarity matrix matches the position template with correlation 0.99 and the feature template with correlation −0.40.](/imgs/blogs/visual-symbolic-mechanisms-emergent-symbol-processing-in-vision-language-models-2.webp)

**What they find in Qwen2-VL.** Three peaks appear in the predicted order:

- At the prompt tokens, the position of the described object is strongest in layers 14 to 17.
- At the last token, the position of the target object is strongest in layers 18 to 21.
- At the last token, the features of the target object are strongest in layers 23 to 26.

The same position-then-features order at the last token shows up in the other models they plot, including Idefics2-8B.

**When it falls short.** RSA is correlational. It shows that place information is present, not that anything downstream reads it. It also cannot name a head. For both, you have to intervene.

## Evidence two: swapping activations to find the heads

**Problem.** Among hundreds of heads, which ones carry the ID and which carry the features?

**Intuition.** Run the model on two versions of the scene that differ in one thing only, then transplant a single head's output from one run into the other. If the answer changes the way your theory predicts, that head carried that one thing.

**Mechanism.** Call the original input the clean context $c_1$ with right answer $a_1$. The altered input is $c_2$. Patching one head's output from the $c_2$ run into the $c_1$ run gives a hybrid, $c_1^*$, and the theory predicts a new answer $a_1^*$. The score of a head is

$$
s = \big(M(c_1^*)[a_1^*] - M(c_1^*)[a_1]\big) - \big(M(c_1)[a_1^*] - M(c_1)[a_1]\big)
$$

where $M(c)[a]$ is the logit the model assigns to answer token $a$ on input $c$. It is the preference for the predicted answer after the patch, minus the same preference before it.

**Tiny example (invented logits).** The clean model gives "purple" a logit of 8 and "orange" a logit of 3, so its preference for orange is −5. After patching, purple drops to 5 and orange rises to 6, a preference of +1. The score is 1 − (−5) = 6, a strong effect.

The design of the three conditions is the clever part:

| Target heads | What changes in $c_2$ | Patch location | Predicted answer |
| --- | --- | --- | --- |
| ID retrieval | The two objects trade places | Tokens naming the described object | Repeat the described object |
| ID selection | The two objects trade places | Last token | Repeat the described object |
| Feature retrieval | The target object's features change | Last token | The new features |

Look at the ID selection row, because it separates pointer from content. In both contexts the missing object is the purple triangle. A head that carried "purple triangle" would carry the same message in both runs, and patching it would do nothing. A head that carries "the target is on the right" now says "on the left", where the orange triangle sits in the clean image. So the model should repeat "orange triangle". Only a location pointer predicts that specific mistake.

**Results.** Scores are averaged over 50 samples per condition. In Qwen2-VL, ID retrieval heads sit mainly in layers 12 to 16, ID selection heads in layers 18 to 19, and feature retrieval heads in layers 20 to 27. That lines up roughly with the RSA peaks. The authors run the same analysis on seven models: Qwen2-VL, Qwen2.5-VL at 3B, 7B and 32B, LLaVA-1.5 at 7B and 13B, and LLaVA-OneVision-7B.

**When it falls short.** Patching one head at a time misses heads that back each other up. The effect sizes also differ a lot by stage. In the appendix heatmaps the color scale for ID retrieval heads tops out near 0.1 to 0.2 in most of the Qwen2.5 and LLaVA models, while the scale for feature retrieval often reaches 1 or more. Stage one is real but spread thin.

## Is the pointer relative or absolute?

"Position" can mean two things: a fixed spot on the canvas, or a spot within the group of objects. A fixed spot could be little more than the model's own position embedding leaking through.

To separate them, the authors place a 2×2 cluster of objects in different quadrants of a 3×3 grid. The center cell is always occupied, so its absolute position never changes. Its role within the cluster does: lower right in one layout, upper left in another.

![Figure 2 from Assouel et al. (2025): the four cluster placements with the shared center object circled, and RSA curves showing relative position far above absolute position in the middle layers.](/imgs/blogs/visual-symbolic-mechanisms-emergent-symbol-processing-in-vision-language-models-fig2.webp)

The relative template peaks at a correlation of roughly 0.74, against roughly 0.3 for the absolute one (read from the plot). The appendix adds a causal test. Take the selected ID from one image, patch it into another image where the relative and absolute readings point to different objects, and see which one the model names.

All four Qwen models name the relative object close to 100% of the time. LLaVA-1.5 is split: about 62% relative to 38% absolute at 7B, and about 54% to 46% at 13B (approximate). The authors suggest position embeddings or training set size as reasons, and test neither. So the relative claim is really about Qwen; in LLaVA-1.5 the index mixes both codes.

## Steering: edit the pointer, change the answer

**Problem.** Patching copies a whole head output, which might carry more than an ID. A stricter test is to build the ID yourself. In coat-check terms: rub out 1, write 0, and see whether the runner returns with a different coat.

**Mechanism.** Average a head's output over many inputs where the ID was $i$. Everything unrelated to the ID should wash out, leaving an estimate $d_i$. Then subtract the current ID and add the one you want:

$$
\tilde{o}_h(x) = o_h(x) + \alpha\,(d_t - d_o), \qquad d_i = \mathbb{E}_{x \in X_i}\big[o_h(x)\big]
$$

Here $o_h(x)$ is the output of head $h$ on input $x$, $d_t$ is the target ID, $d_o$ is the original ID, $X_i$ is the set of inputs with ID $i$, and $\alpha$ sets the strength. The edit is applied to the top $K$ heads from the mediation analysis. For feature retrieval heads, the edit goes on the queries, because the theory says those heads use the ID as a query.

### On photorealistic images

The first test uses 200 rendered images, each with two colored animals in a beach, salt desert or museum scene. Editing the ID should flip which animal the model describes.

![Figure 3 from Assouel et al. (2025): the intervention on a photorealistic dolphin and elephant scene, and accuracy for the three head types across seven models.](/imgs/blogs/visual-symbolic-mechanisms-emergent-symbol-processing-in-vision-language-models-fig3.webp)

It works more than 79% of the time for every model and every head type. The caveat is that $\alpha$ and $K$ were swept and the best setting is what gets reported. The appendix publishes the full sweep, but the headline is a best case.

A second test uses real COCO photos. There is no ground-truth ID in a cluttered photo, so the authors let the model list objects and treat the order as the ID order. They then insert the average "first object" ID when the model is about to name the second one. The prediction is that it repeats the first object. Across five models, with 50 to 200 heads edited, that happens roughly 50% to 95% of the time (approximate), and most settings land above 70%.

### Inside the image patches

Stage three needs something to match against. If the last token carries the query "ID 1", then the image patches of object 1 should carry "ID 1" in their **keys**. The authors test this by swapping the IDs of two objects directly in key space:

$$
\tilde{K}_l^{o_0} = K_l^{o_0} + \alpha\,(d_1^l - d_0^l), \qquad
\tilde{K}_l^{o_1} = K_l^{o_1} + \alpha\,(d_0^l - d_1^l)
$$

where $K_l^{o} \in \mathbb{R}^{N_o \times d}$ holds the key vectors of the $N_o$ patches covering object $o$ at layer $l$, and $d_i^l$ is the mean key over patches of objects with ID $i$.

![Two-dimensional sketch of the key swap. Orange triangle patches start at the ID 0 mean and purple triangle patches at the ID 1 mean. Adding the difference between means moves each group toward, and at strength 2 past, the other's location.](/imgs/blogs/visual-symbolic-mechanisms-emergent-symbol-processing-in-vision-language-models-3.webp)

The sketch uses made-up coordinates to show the geometry. With mean keys at (1, 1) for ID 0 and (3, 2) for ID 1, the difference is (2, 1). At strength 1, the orange patches land exactly on the ID 1 mean. The paper fixes $\alpha$ at 2, so they overshoot to (5, 3), and a query looking for ID 1 now matches the orange patches strongly.

The model is then asked a simple question: "In this image what is the color of the {SHAPE}?" After the swap, it reports the other object's color. Mean success is roughly 80% to 100% across the six models shown, with wide error bars for the LLaVA models (approximate). The edit is applied before rotary position embedding, so it does not work by altering the rotation itself.

This is the result I find most convincing. The image and the question are untouched. Only the address label on the patches moved, and the answer followed it.

### Across tasks

The authors also estimate IDs on scene description and add them to 100 ID selection heads during a different task: "what is the color of the object that is directly above the red square?" and similar questions with below, left and right.

Accuracy goes up wherever there was room for it. The largest gain is for Qwen2.5-VL-3B on "above", from about 52% to about 100% (approximate). Two models were left out because they were already at ceiling.

Be careful about what this shows. The added ID is that of the correct target, so the experimenter is supplying the location of the answer. It proves that the two tasks share a code. It does not mean the model reasons better.

## Do broken pointers cause binding errors?

This is the claim with practical weight. The plots compare two kinds of 3×3 scenes. In **high entropy** scenes, all nine objects have unique colors and shapes. In **low entropy** scenes, nine objects are built from three colors and three shapes, so each feature is shared by three objects.

![Figure 7 from Assouel et al. (2025): accuracy, prompt-token position RSA and last-token position RSA for six models, each comparing high entropy with low entropy scenes.](/imgs/blogs/visual-symbolic-mechanisms-emergent-symbol-processing-in-vision-language-models-fig4.webp)

All three quantities fall together. Accuracy drops in every model, and so does the correlation between activations and object position, at both the prompt tokens and the last token. The interpretation is natural: if "red" matches three objects, the ID retrieval heads get pulled toward three places and return a blurry pointer.

Falling together is not causing, so the authors add a repair experiment. They average the ID selection heads' activations over successful high entropy trials to get a clean prototype for each grid position. Then they insert those prototypes into low entropy trials.

![Grouped bars for four models: accuracy on high entropy scenes, low entropy scenes, and low entropy scenes with patched position IDs, with the share of the gap closed under each model.](/imgs/blogs/visual-symbolic-mechanisms-emergent-symbol-processing-in-vision-language-models-4.webp)

| Model | High entropy | Low entropy | Low entropy + patched IDs | Gain (points) | Gap closed (author-computed) |
| --- | --- | --- | --- | --- | --- |
| LLaVA 1.5 7B | 70.3% | 27.5% | 32.1% | 4.6 | 11% |
| LLaVA 1.5 13B | 75.0% | 41.2% | 51.6% | 10.4 | 31% |
| Qwen 2.5-VL 3B | 91.2% | 69.0% | 80.1% | 11.1 | 50% |
| Qwen 2.5-VL 7B | 89.9% | 51.2% | 62.3% | 11.1 | 29% |

The last column divides the gain by the high-minus-low accuracy gap. Every model improves, so damaged IDs do contribute to the errors. But even with a clean pointer inserted, half or more of the loss remains.

The remainder could have several sources. Patch keys may themselves be blurry in crowded scenes. The feature vectors of similar objects may overlap, which is the explanation pursued in [the geometry of representational failures in VLMs](/blog/paper-reading/ai-interpretability/the-geometry-of-representational-failures-in-vision-language-models). Or unpatched heads may still carry the blurry pointer.

The correlational plot has a wrinkle too. In low entropy scenes, Qwen2-VL and Qwen2.5-VL-32B still score above 80%, yet their last-token position correlation falls to roughly 0.06 and 0.12 (approximate). A model can answer correctly while this measure is nearly flat. Either RSA averaged over layers is a weak gauge of pointer quality, or these models have another route to the answer.

### A side test on counting

The appendix also asks whether these heads matter for counting. The authors rank the 2,560 heads of Qwen2.5-VL-32B by their highest mediation score in any stage. They then zero out the top or bottom $K$ and ask the model to list and count three to eight objects.

![Figure 46 from Assouel et al. (2025): counting accuracy as the highest-scoring or lowest-scoring heads are removed. Removing the top 250 drops accuracy to zero.](/imgs/blogs/visual-symbolic-mechanisms-emergent-symbol-processing-in-vision-language-models-fig5.webp)

Removing the top 250 heads, just under 10% of the total, takes accuracy to 0%. Removing the bottom 500 leaves it near 70%. That fits the theory, but zeroing 250 influential heads might break fluent output altogether, and I found no control task that rules this out.

## Critique

**What is strong.** The mediation conditions predict one specific wrong answer, not just a drop in accuracy. The same circuit appears in several models from two families. The authors also say plainly that it differs from the text-only circuit.

**What is weak.**

1. **"Symbolic" is doing a lot of work.** The evidence supports an index that is independent of content. It does not show the other things people expect from symbols, such as composing relations or handling an unlimited number of variables. How many distinct IDs can a model hold before they blur? The paper does not measure it.
2. **How much is just position embedding?** The authors raise this themselves. Relative coding in Qwen argues against simple leakage, but a model without any 2D position signal would be the clean control.
3. **Repairs need the answer's location.** As I read the method, inserting the prototype for the right grid cell requires knowing which cell is right. That makes it a good causal probe and not a fix.
4. **No random-head baseline in the main text.** Steering is reported for the top heads. The same edit on equally many random heads would show how specific the effect is.

**What might not transfer.** Most experiments use a few flat colored shapes on a grid, which gives every object a tidy location. The rendered scenes contain only two animals. Overlaps, parts within wholes and crowds are where "one place, one pointer" should struggle, and those are not tested in depth.

**Inconsistencies I noticed.** Neither overturns a result:

- The caption of Figure 2 says the curves are from Qwen2-VL, yet the x-axis runs to about layer 35. Everywhere else in the paper Qwen2-VL is plotted with layers up to about 27, and the 36-layer model is Qwen2.5-VL-3B. The main-text plot looks like the appendix panel for the 3B model.
- Figure 4 is captioned "for all models" but shows six of the seven. LLaVA-OneVision is missing.

**What would change my mind.** I would drop the pointer reading if steering random heads of the same number and strength worked nearly as well as steering the identified ones. I would downgrade the binding-error claim if clean IDs recovered no more accuracy than clean feature activations from the same trials. Conversely, a VLM trained to point that showed both sharper IDs and fewer low entropy errors would convince me this is the main lever.

## What to take away

- **Test with shared features.** A benchmark of distinct objects hides the problem.
- **Separate "cannot see" from "cannot point".** When a model names a real color on the wrong object, the features were read correctly from the wrong place.

The larger open question is where such an index comes from. For text models, a controlled study we covered in [what drives the emergence of symbolic mechanisms](/blog/paper-reading/ai-interpretability/what-drives-the-emergence-of-symbolic-mechanisms-in-large-language-models) points to diversity in the training data. Whether the same holds for visual pointers is untested, and the gap between Qwen and LLaVA looks like a good place to start.

## References

- Rim Assouel, Declan Campbell, Yoshua Bengio, Taylor Webb. *Visual symbolic mechanisms: Emergent symbol processing in Vision Language Models.* ICLR 2026. [arXiv 2506.15871](https://arxiv.org/abs/2506.15871), [ICLR poster page](https://iclr.cc/virtual/2026/poster/10011643)
- Jiahai Feng, Jacob Steinhardt. *How do language models bind entities in context?* 2023. [arXiv 2310.17191](https://arxiv.org/abs/2310.17191)
- Yukang Yang et al. *Emergent symbolic mechanisms support abstract reasoning in large language models.* 2025. [arXiv 2502.20332](https://arxiv.org/abs/2502.20332)
- Related post: [the geometry of representational failures in VLMs](/blog/paper-reading/ai-interpretability/the-geometry-of-representational-failures-in-vision-language-models)
