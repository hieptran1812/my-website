---
title: "Inside the Visual Mind: concept circuits for reading and steering vision transformers"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How ViSAE names sparse autoencoder features in a CLIP vision transformer, wires them into causal concept circuits, edits them on WaterBirds, and which headline numbers survive a close read."
tags: ["paper-reading", "interpretability", "sparse-autoencoders", "vision-transformer", "concept-circuits", "clip", "steering", "spurious-correlations", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Inside the Visual Mind: Neuroscience-Motivated Concept Circuits for Interpreting and Steering Vision Transformers"
  authors: "Tang Li, Yanlin Chen, Mengmeng Ma, Xi Peng"
  venue: "ICML 2026 (PMLR 306)"
  url: "https://proceedings.mlr.press/v306/li26s.html"
---

> [!tldr]
> - **What it claims.** A toolbox called ViSAE reads a CLIP vision transformer as a graph of named concepts: a curated set of 64K images and 16K concept words, sparse autoencoders (SAEs) on every layer, and causal ablation to wire concepts together.
> - **Why it matters.** It moves vision interpretability from "which pixels mattered" toward "which concepts fed which other concepts on the way to the answer".
> - **Most striking result.** Zeroing background concepts lifts worst-group accuracy on WaterBirds from 50.3% to 98.5%.
> - **Where to be careful.** The edit is applied using knowledge of which samples are in the worst group, the accuracy metric for concept names uses the authors' own vocabulary as ground truth, and the circuits themselves are never scored for faithfulness.

I read the proceedings version from PMLR (volume 306, pages 66270 to 66288). All numbers below come from that PDF, and anything marked "author-computed" is arithmetic done by the author of this post.

## The problem: heatmaps say where, not how

A vision transformer (ViT) cuts an image into patches, turns each patch into a token, and pushes the tokens plus one summary token (the CLS token) through a stack of layers. The model studied here is CLIP ViT-B/32, which has 12 layers, numbered 0 to 11 in the paper's figures.

Suppose it labels a photo "waterbird" mostly because there is water behind the bird. A saliency method such as GradCAM will colour some pixels. It will not tell you that an early layer picked up "blue", that a middle layer turned it into "water", and that the final layer leaned on that to pick the class.

The authors want the second kind of account: concepts, layer by layer, with arrows showing which causes which. Sparse autoencoders are the obvious tool, and they have worked well on language models. The paper argues that porting them to vision hits two walls.

- **Coverage is uncontrolled.** SAEs trained on ImageNet learn mostly object concepts, because that is what ImageNet contains. Colours, textures and actions are thinly sampled.
- **Naming does not scale.** The usual recipe shows a person, or a multimodal LLM, the top images for each feature and asks for a label. With tens of thousands of features, that is slow and depends on the summariser.

![Figure 2 from Li et al. (2026): the ViSAE toolbox, with the probing suite on the left, circuit tracing in the middle and auditing and steering on the right](/imgs/blogs/inside-the-visual-mind-neuroscience-motivated-concept-circuits-for-interpreting-fig1.webp)

The figure shows the whole pipeline. The left block builds data, the middle block turns activations into a concept graph, and the right block uses the graph to audit and steer.

## Background: what a sparse autoencoder gives you

A single neuron in a transformer tends to fire for several unrelated things. This is called polysemanticity, and the usual explanation is that the model packs more concepts than it has dimensions. An SAE tries to unpack them by re-expressing each activation as a sparse sum over a much larger dictionary of directions.

Think of a recipe. A smoothie's taste is one point in "flavour space", but you can explain it as a little banana, some ginger and a lot of mango, with every other ingredient at zero. The SAE learns the ingredient list.

The vanilla version the paper writes down is:

$$
\mathbf{h} = \mathrm{ReLU}(W_{\mathrm{enc}}\mathbf{x} + \mathbf{b}_{\mathrm{enc}}), \qquad \hat{\mathbf{x}} = W_{\mathrm{dec}}\mathbf{h} + \mathbf{b}_{\mathrm{dec}}
$$

Here $\mathbf{x}$ is a $d$-dimensional activation from the residual stream, $\mathbf{h}$ is an $m$-dimensional code with $m$ larger than $d$, and $\hat{\mathbf{x}}$ is the reconstruction. Each column $\mathbf{w}_i$ of the decoder is one feature direction, and $h_i$ says how strongly it is present. Training minimises reconstruction error plus a sparsity penalty $\lambda \lVert \mathbf{h} \rVert_1$.

The main text states the decoder's shape in a way that conflicts with "each column is a feature", while the appendix gives the consistent version.

ViSAE does not use this vanilla form in the end. It trains five variants and picks BatchTopK, which drops the penalty and instead keeps only the largest activations across a whole batch, so that each sample averages a fixed number of active features. That number is called L0.

### Which SAE, and how big

The benchmark covers ReLU, Gated, JumpReLU, BatchTopK and Matryoshka SAEs. Each is trained at expansion factors from ${2}\times$ to ${32}\times$ and at L0 values of 8, 16, 32, 64 and 128. Separate SAEs are trained for the CLS token and for the image (patch) tokens at every layer.

The chosen setting is BatchTopK at ${8}\times$ expansion with L0 equal to 128. ViT-B/32 has a width of 768 (general knowledge about the architecture, not stated in the paper), so that is about 6,144 features per SAE. With two SAEs on each of 12 layers, the total is roughly 147,000 features (author-computed), which explains why hand-labelling was never on the table.

![Figure 4 from Li et al. (2026): reconstruction error, monosemanticity, decoder orthogonality and dead neurons against L0 for five SAE variants](/imgs/blogs/inside-the-visual-mind-neuroscience-motivated-concept-circuits-for-interpreting-fig2.webp)

The plot supports the choice on reconstruction: BatchTopK has the lowest error on image tokens at high L0. The caption goes further and says it has a better trade-off across all metrics. In the curves themselves, JumpReLU scores higher on monosemanticity for image tokens, and ReLU and Gated show lower decoder similarity on CLS tokens. BatchTopK is a sensible pick, not a clean sweep.

## Technique 1: a probing suite organised like a visual cortex

The problem is that an SAE can only learn features for things that appear in its training activations. If "striped", "curved" and "jumping" are rare in the data, no architecture will recover them well.

The authors borrow their organising idea from neuroscience. The primate visual system is usually described as a hierarchy: early cortex responds to edges and colours, later areas to textures and shapes, temporal regions to objects, and parietal regions to spatial relations and actions. ViSAE samples data for four matching levels.

| Level | What it covers | Image sources | Concepts in the vocabulary |
| --- | --- | --- | --- |
| Primitive | colours, edges, curves | DTD, Broden | 1,073 |
| Intermediate | textures, materials, shapes | Broden, ShapeNet | 1,723 |
| Object | objects and parts | ImageNet, Visual Genome | 10,534 |
| Scene | actions, relations, context | Places365, MSCOCO | 2,720 |

The raw pool has 121K candidate images. They remove one image from every pair whose CLIP embeddings have cosine similarity above 0.85, leaving 64K. The point is that repeated views waste SAE capacity on whatever is already frequent.

Then comes the vocabulary. Instead of mining words from books or captions, they have GPT-5 annotate the concepts visible in each probing image at the four levels, giving 16,050 one-word and two-word concepts. Three human raters scored the annotations, averaging 4.79 out of 5 for faithfulness and 4.74 for completeness.

Note that the cortex analogy is used for sampling and naming. Nothing in the method tests whether the ViT itself matches the cortex; the SAE, the circuit and the edits would work identically with a different four-way split.

### The coverage claim

The headline is "20 times better concept coverage efficiency than ImageNet". A concept counts as covered when the mean CLIP similarity of its closest images clears 0.25. Efficiency is percent of concepts covered per thousand images.

| Probing set | Images | Average coverage (%) | Coverage per 1K images |
| --- | --- | --- | --- |
| ImageNet | 1,281K | 78.9 | 0.06 |
| MSCOCO | 118K | 69.6 | 0.59 |
| ViSAE | 64K | 80.5 | 1.26 |

In raw coverage, ViSAE beats ImageNet by only 1.6 points (author-computed), and on scene concepts it trails MSCOCO, 61.7 against 63.1. The large ratio mostly reflects that ImageNet is twenty times bigger, and against MSCOCO the efficiency ratio is about 2.1 (author-computed).

There is also a circularity problem. The concepts being "covered" are ones GPT-5 wrote down while looking at this very image pool. A vocabulary extracted from a set of images should be well covered by that set, so this comparison is tilted toward ViSAE.

The vocabulary table has the same flavour. ViSAE's list is reported as 0.213 redundant and 0.864 visually grounded, against 0.419 and 0.602 for the LAION word list. Grounding is again measured with CLIP on concept and image pairs, and a list written by looking at images has an obvious edge.

## Technique 2: top-down concept reading

The problem: feature number 3167 is just a direction. You need a word for it without a human in the loop.

The analogy is identifying a mystery radio station by its playlist. You do not listen to the announcer. You note which songs it plays most and ask which genre tag best matches that set.

The mechanism follows CLIP-Dissect (Oikarinen and Weng, 2022). Run all probing images through the model and record feature $i$'s activation on each. Turn those activations into softmax weights $\alpha_i(x)$, so the images that excite the feature most dominate. Use CLIP to compute the similarity $P_{xm}$ between every image $x$ and every concept $c_m$. Then score each pair:

$$
\mathrm{Sim}(i, c_m) = \log \mathbb{E}_{x \sim D_{\mathrm{probe}}}\big[\alpha_i(x)\, P_{xm}\big] - \lambda \log p(c_m), \qquad c^*(i) = \arg\max_{c_m} \mathrm{Sim}(i, c_m)
$$

In words: the first term asks how well the concept matches the images the feature likes. The second subtracts credit from concepts that match everything, where $p(c_m)$ is the concept's average similarity over all images and $\lambda$ sets the strength of that penalty. The label $c^*(i)$ is the concept with the highest score.

![Worked example of naming one SAE feature: softmax weights over four images, a similarity grid for three concepts, and scores at three penalty strengths](/imgs/blogs/inside-the-visual-mind-neuroscience-motivated-concept-circuits-for-interpreting-1.webp)

Here is the arithmetic with invented numbers. A feature activates at 3, 2, 0 and 0 on four images, so the softmax weights are about 0.68, 0.25, 0.03 and 0.03. The weighted match is 0.305 for "stripes", 0.288 for "photo" and 0.270 for "zebra".

Their overall prevalences are 0.24, 0.29 and 0.21. With no penalty "stripes" wins, and "photo" is close behind. With $\lambda$ at 1, "zebra" overtakes "stripes" because it is rarer.

So the label can depend on $\lambda$. The paper says only that it is positive, and I did not find its value in the text or the implementation appendix. I would want that number, plus a sensitivity check, before trusting any individual label.

### How accurate are the names?

The authors hold out 4K images, collect the concepts read from features across all layers, and measure what fraction of each image's ground-truth concepts appear in the top K. Matching is by CLIP semantic similarity and not exact strings. Here are the top-30 numbers from Table 4.

![Grouped bar chart of top-30 interpretation accuracy for three SAE training sets crossed with three concept vocabularies](/imgs/blogs/inside-the-visual-mind-neuroscience-motivated-concept-circuits-for-interpreting-3.webp)

This table is the most informative one in the paper, because it crosses the two ingredients. With the ViSAE training images fixed, swapping the vocabulary moves accuracy from 16.7% (Google words) or 25.4% (LAION words) to 54.1%. With the ViSAE vocabulary fixed, swapping the training images moves it only from 50.7% (ImageNet) or 51.2% (MSCOCO) to 54.1%.

The paper reports these as gains of "28.7%" and "37.4%" for the concept set and "2.9%" and "3.4%" for the images. These are percentage-point differences, not relative ones. Across all the cells, changing the vocabulary is worth between about 8 and 39 points, while changing the training images is worth less than 5 (author-computed).

Almost all of the improvement comes from the vocabulary. And the vocabulary is the one that shares its origin with the ground truth: GPT-5 annotations of the probing images supply both the candidate names and the answer key. CLIP matching softens the string overlap, but a list built from the test distribution still has a head start over Google's frequent English words.

The authors also compare against describing features with Qwen3.5-VL-9B, scored by how well each label's segmentation overlaps the feature's activation map on ImageNet validation images. The result is a tie, 0.432 against 0.438 intersection-over-union, with standard deviations above 0.21. The clear win is cost: 5 minutes per layer against 1 hour 40 minutes. This is the cleanest evidence for the naming method, since it does not use the authors' vocabulary as the answer key.

## Technique 3: bottom-up circuit tracing

The problem: knowing that layer 1 has an "orange" feature and layer 11 has a "dog" feature does not show that one feeds the other. Both could simply be true of the image.

The analogy is finding which switch controls which lamp. You do not study the wiring diagram. You turn one switch off and see which lamps dim.

The mechanism is activation patching (Meng et al., 2022; Conmy et al., 2023) applied to SAE features. Take a concept $c_i^s$ at source layer $s$. Set its activation to zero, decode back into the residual stream, run the rest of the network, and read a concept $c_j^t$ at a later layer $t$. The interventional effect is the drop:

$$
\mathrm{IE}^{s \to t}_{i \to j} = \alpha_j^t(\mathbf{r}_{\mathrm{clean}}) - \alpha_j^t\big(\mathbf{r}_{\mathrm{clean}} \mid do(\alpha_i^s = \alpha_i^s(\mathbf{r}_{\mathrm{patched}}))\big)
$$

Here $\alpha_j^t$ is the activation of the target concept, $\mathbf{r}_{\mathrm{clean}}$ is the unmodified layer representation, and the $do$ notation means "force this value and let everything downstream respond". Since $\mathbf{r}_{\mathrm{patched}}$ has the source concept zeroed, this is zero ablation.

The same test against the final prediction $y$ gives $\mathrm{IE}^{s}_{i \to y}$. The weight of an edge combines two effects:

$$
\mathrm{weight}(c_i^s \to c_j^t) = \mathrm{IE}^{s \to t}_{i \to j} \cdot \mathrm{IE}^{t}_{j \to y}
$$

An edge is heavy only when the source moves the target **and** the target moves the answer. Edges only run forward in depth, so the graph is acyclic by construction.

![One edge of a concept circuit: ablating the earlier concept lowers the later concept, and ablating the later concept lowers the class score](/imgs/blogs/inside-the-visual-mind-neuroscience-motivated-concept-circuits-for-interpreting-2.webp)

A small example with invented numbers: "zebra" at a late layer has activation 4.0. Zeroing "stripes" earlier drops it to 1.5, an effect of 2.5. Separately, zeroing "zebra" drops the class score from 8.0 to 6.8, an effect of 1.2. The edge weight is 3.0.

Notice what the product does not say. It is not the amount of the class score that flows along this edge. It is a ranking heuristic that multiplies quantities in different units, and two negative effects would multiply into a positive weight. A signed, path-patched version would avoid that.

Three practical details are missing or ambiguous:

- **Reconstruction error.** The patched pass rebuilds the representation from the SAE decoder. If the clean pass uses the original activation, then the measured effect mixes "removed this concept" with "replaced everything by an imperfect reconstruction". The text does not settle this.
- **Pruning.** With thousands of features per layer, a graph needs a threshold or a top-k rule. I did not find one stated.
- **The output $y$.** Whether it is a logit, a probability or a similarity score changes the scale of every weight.

This method is close in spirit to [sparse feature circuits](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models) for language models, which uses gradient-based approximations to scale and evaluates the resulting circuits quantitatively. The [edge pruning](/blog/paper-reading/ai-interpretability/finding-transformer-circuits-with-edge-pruning) line of work also scores how faithfully a circuit reproduces the full model.

### What a traced circuit looks like

![Figure 5 from Li et al. (2026): concept circuits for the dog and cat predictions on a single image containing both animals](/imgs/blogs/inside-the-visual-mind-neuroscience-motivated-concept-circuits-for-interpreting-fig3.webp)

One image contains a dog and a cat. The "dog" circuit runs from early features such as "marble", "white" and "orange" through "face" and "dog face" into "cartoon dog", "bark" and "dog". The "cat" circuit goes through "orange surface", "dotted fur", "paw" and "lying down" into "cat".

The pictures are persuasive, and the layer ordering matches the hierarchy the authors expected. But this is one hand-shown example. A label like "marble" for what feeds a dog's face also shows the slack that automatic naming leaves. No experiment measures whether keeping only the circuit preserves the prediction, or whether removing it destroys it.

## Auditing: localisation and failure modes

To show where a concept lives in the image, ViSAE takes the feature direction $\mathbf{w}_i$ and computes its cosine similarity with each patch token $\mathbf{t}_j$ at that layer:

$$
h_{ij} = \frac{\langle \mathbf{w}_i, \mathbf{t}_j \rangle}{\lVert \mathbf{w}_i \rVert_2 \, \lVert \mathbf{t}_j \rVert_2}
$$

Each $h_{ij}$ is one patch of a heatmap. No gradients are needed, and the layer is chosen by wherever the feature fires.

![Figure 6 from Li et al. (2026): localisation heatmaps for concepts at the primitive, intermediate, object and scene levels](/imgs/blogs/inside-the-visual-mind-neuroscience-motivated-concept-circuits-for-interpreting-fig4.webp)

The examples go from "yellow" and "lines" in layers 1 and 0 to "looking at" and "jumping" in layer 11. The "looking at" maps light up both the person and the paper, which is a nice sign that the late feature is relational. On the Quantus benchmark with VOC2007, these heatmaps beat the attribution method of Chefer et al. modestly: 45.0 against 41.9 on the pointing game and 36.0 against 32.3 on attribution localisation.

For global auditing, the authors take the 38 ImageNet validation classes where more than 40% of images land in the same wrong class. For each, they compare the concepts that fire on correct images with those that fire on wrong ones.

![Figure 7 from Li et al. (2026): seven failure modes of CLIP on ImageNet validation, found by comparing concepts on correct and wrong images](/imgs/blogs/inside-the-visual-mind-neuroscience-motivated-concept-circuits-for-interpreting-fig5.webp)

The percentages map neatly onto counts out of 38 (author-computed): 9 classes show colour bias, 7 a background shortcut, 6 part-whole confusion, 6 a missing key concept, 5 spurious co-occurrence, 3 misleading motion and 2 age bias. The example of "parallel bar" being read as "high bar" when the gymnast is described as "flying" or "downward" is concrete and testable.

It is also a hypothesis, not a demonstrated cause. The grouping into seven modes is a summary of concept differences, and the paper does not intervene on those concepts to check that the errors flip.

## Steering: the WaterBirds result

WaterBirds is a standard spurious-correlation test. The task is waterbird against landbird, and in training the waterbirds mostly sit on water. A linear probe on CLIP's final CLS token gets 79.7% overall but only 50.3% on waterbirds photographed on land.

The fix is direct. Find the SAE features named for background ("grass", "land"), set them to zero, rebuild the CLS token and classify again.

| Method | Worst group before | Worst group after | Change |
| --- | --- | --- | --- |
| CBM | 37.3 | 51.8 | +14.5 |
| SpLiCE | 48.0 | 60.0 | +12.0 |
| DN-CBM | 57.5 | 71.3 | +13.8 |
| PCBM | 50.3 | 74.7 | +24.4 |
| Joseph et al. | 22.4 | 24.6 | +2.2 |
| COAR | 64.0 | 83.0 | +19.0 |
| ViSAE, enhance | 50.3 | 5.3 | -45.0 |
| ViSAE, remove | 50.3 | 98.5 | +48.2 |

The bidirectional behaviour is the strong part. Turning the background features down fixes the errors, and turning them up breaks almost everything. That is good evidence those features really carry the shortcut.

The size of the number needs context. The paper says the features are ablated "in the worst-group samples". Choosing which samples to edit requires group labels at test time, which is exactly the information a deployed classifier does not have. An edit that removes land evidence only from images already known to be waterbirds on land is close to an oracle.

There is also an internal puzzle. The paper describes the worst group as 5% of the test set, yet overall accuracy rises from 79.7 to 85.2. Editing only 5% of samples, with a 48.2 point gain on them, would raise the total by about 2.4 points (author-computed), not 5.5. The commonly used WaterBirds test split has a larger share of this group, which could reconcile the two, but that is outside knowledge and the paper does not say.

Two smaller cautions apply. The baselines start from different classifiers, with unedited worst-group accuracy anywhere from 22.4 to 64.0, so their changes are not like for like. And the "23.8%" margin over existing methods is 48.2 minus PCBM's 24.4 (author-computed), while the gap in final accuracy to the best baseline, COAR, is 15.5 points.

### Does the curated data matter for steering?

| SAE training images | Worst group after removal |
| --- | --- |
| No edit | 50.3 |
| ImageNet | 63.9 |
| MSCOCO | 95.4 |
| ViSAE 64K | 98.5 |

The data does matter, a lot, if you start from ImageNet. But MSCOCO alone reaches 95.4, so the curated set adds 3.1 points over an off-the-shelf dataset. The text says the other SAEs "also achieve improvements over existing methods", which is not true of the ImageNet SAE: 63.9 is below DN-CBM, PCBM and COAR in the table above.

## What I would take from this

**Strong.** The two-factor comparison in Table 4 is open enough to show where the gain comes from. The pipeline is simple: per-layer BatchTopK SAEs, CLIP-based naming that runs in minutes, zero ablation for edges. The bidirectional steering result is a real causal test, and code and data are released at [github.com/deep-real/ViSAE](https://github.com/deep-real/ViSAE).

**Weak.** The title promises concept circuits, yet circuits are the least evaluated part. I found no faithfulness score, no completeness score, no random-feature baseline for ablation and no stability check across SAE seeds. The abstract reports better downstream steering, but that steering edits features on the final CLS token and does not need the graph at all.

**Missing ablations.** I would want to see the steering edit applied to every test image, selected without group labels. I would want the naming accuracy scored against an independent annotation that never fed the vocabulary. And I would want the four-level sampling compared with a random 64K mix from the same seven datasets, to separate "neuroscience-motivated hierarchy" from "more diverse data".

The authors list their own limits: SAE features may absorb or split concepts, naming is bounded by the vocabulary and CLIP's embedding space, and the evaluation focuses on CLIP-style ViTs with natural images. The first of these is well documented for language SAEs in [the feature absorption study](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders).

**What would change my mind.** If a background ablation applied to all test images, with features picked on a validation split without group labels, still lifted worst-group accuracy well above COAR's 83.0 while holding overall accuracy, I would treat ViSAE as a practical debiasing tool. If the traced circuits, kept alone, recovered most of the class score while equally sized random graphs did not, I would treat the circuits as explanations and not only as illustrations.

### When to use it

| Situation | Is ViSAE a good fit? |
| --- | --- |
| Exploring what a CLIP-style ViT encodes at each depth | Yes, the naming is fast and layer coverage is the point |
| Forming hypotheses about class-level errors | Yes, then confirm each with an intervention |
| Debiasing a model with no group labels | Not demonstrated |
| Claiming a specific causal circuit in an audit report | Not without your own faithfulness test |
| Medical, satellite or other specialised imagery | Rebuild the probing set and vocabulary first |

For a neighbouring angle on grounding abstract concepts in ViTs, see [metonymic circuits](/blog/paper-reading/ai-interpretability/metonymic-circuits-for-abstract-concept-grounding-in-vision-transformers). For probing visual representations causally in multimodal models, see [this causal probing study](/blog/paper-reading/ai-interpretability/causal-probing-for-internal-visual-representations-in-multimodal-large-language).

## References

- Tang Li, Yanlin Chen, Mengmeng Ma, Xi Peng. [Inside the Visual Mind: Neuroscience-Motivated Concept Circuits for Interpreting and Steering Vision Transformers](https://proceedings.mlr.press/v306/li26s.html). ICML 2026, PMLR 306.
- Code and data: [github.com/deep-real/ViSAE](https://github.com/deep-real/ViSAE).
- Related posts: [sparse feature circuits](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models), [edge pruning](/blog/paper-reading/ai-interpretability/finding-transformer-circuits-with-edge-pruning), [are sparse autoencoders useful](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing).
