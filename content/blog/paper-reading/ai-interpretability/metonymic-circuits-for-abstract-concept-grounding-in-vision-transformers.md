---
title: "Metonymic Circuits: How a Vision Transformer Gets From Fire to Anger"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "A reading of an EMNLP 2026 paper that traces abstract concepts in CLIP through concrete visual anchors, with Transcoder circuits, causal interventions, and the places the evidence is thinner than the title."
tags: ["paper-reading", "mechanistic-interpretability", "transcoders", "vision-transformers", "circuit-analysis", "clip", "metonymy", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Metonymic Circuits for Abstract Concept Grounding in Vision Transformers"
  authors: "Jing Ding, Ziqiao Ma, Jiayuan Mao, Joyce Chai, Freda Shi"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.1663/"
---

> [!tldr]
> - **Claim.** A Vision Transformer recognises an abstract concept such as "angry" by going through concrete anchors: pink, a frowning face, fire. The authors call this metonymic grounding.
> - **Method.** Train Transcoders on every MLP layer of CLIP and DINOv2, trace feature-to-feature circuits backwards from the answer, and name each feature using per-image concept annotations.
> - **Strongest evidence.** Adding noise to high-flow circuit features raises the loss by about 1.45 to 3.40 nats at the largest noise level, while a count-matched random control stays under 0.006.
> - **Weakest evidence.** The layer and path narratives rest on automatic labels that can only name concepts already annotated on that image, and one main-text panel appears to be a duplicate of another.
> - **Reading of mine.** The circuits are causally relevant. The claim that they form an ordered ladder from perception to abstraction is much less established.

## The problem: abstract words have nothing to point at

A child learns "face" by looking at faces. The word has a referent you can point to. "Angry" does not: you can point to a red face, a clenched fist or a flame, but none of those is anger.

Contrastive vision-language models face the same problem in a sharper form. Their training captions are full of concrete nouns and much thinner on abstract ones. The paper's opening figure plots word frequency in DataComp-1B captions against a standard concreteness score, and the mass sits at the concrete end. Yet ViT embeddings still recognise many abstract concepts above chance.

So something carries the signal. The paper's hypothesis is **metonymy**: standing one thing in for another thing from the same situation. "The White House said" uses a building for an institution. A flame icon uses heat and agitation for anger.

This is different from metaphor. Metaphor maps across two domains, such as time and money. Metonymy stays inside one domain, such as a face and the emotion it shows. The authors borrow that distinction from cognitive linguistics and ask a mechanistic question: inside the network, do the concrete cues actually sit on the path to the abstract answer?

![Figure 2 from Ding et al. (2026): the metonymic grounding hypothesis and a traced ViT circuit](/imgs/blogs/metonymic-circuits-for-abstract-concept-grounding-in-vision-transformers-fig1.webp)

The left half of the figure is the hypothesis, and the right half is a schematic of what they recover. Perceptual features such as *pink* appear early, object features such as *face* in the middle, abstract ones such as *emotion* late, and then the logit for "angry". Keep that picture in mind, because the numbers later complicate it.

## The testbed: icons, with text separated out

Natural photos would mix the concept with background, lighting and scene clutter. The authors use flat icons from the Flaticon API instead, which strip most of that away.

They pick abstract words from the MRC Psycholinguistic Database with normalised concreteness below 0.6 and imageability above 0.4. In plain terms, the word is intangible but people can still draw it. That filter yields 1,355 concepts and 269,610 icons, roughly 200 per concept, with 10 images per concept held out as probes.

Icons often contain lettering, sometimes spelling the answer outright. A model can then read the word and skip the grounding entirely. So each concept is split into three subsets.

| Subset | What is in the image | Total images |
| --- | --- | --- |
| Visual icon | Pictures, no text of the target label | 261,949 |
| Mix | Label text plus other visual elements | 3,926 |
| Visual text | Mostly the label rendered as lettering | 3,735 |

The split is a good design choice. An OCR check finds letters or digits in only 1.0% of visual-icon images, against 99.8% of the other two subsets. A perceptual-hash test finds no near-duplicates leaking between the icon subset and the text subsets.

Each image is also annotated with concrete words by GPT-5-nano in two passes: build a vocabulary per concept, then mark which words each image shows. Every word gets one of four **grounding types**: perceptual (colour, shape, line style), object (face, microphone), abstract, or textual (visible lettering).

The circuit analysis itself runs on a much smaller slice. For each subset the authors take 100 concepts with 10 probe images each, so 1,000 images per subset and 3,000 in total, on OpenCLIP ViT-B/32 and DINOv2-base. CLIP ranks the correct label first on 74.3% of images and in the top five on 91.6%.

## Technique 1: Transcoders, so that a path means something

**The problem.** A raw MLP layer is a dense tangle. Its 768-dimensional output mixes many things, and you cannot say which "part" of it fed a later decision.

**The analogy.** A Transcoder is a translator that re-performs the MLP's job using a very large dictionary of small, mostly silent specialists. Only a few speak for any given input, and each one says one thing.

**The mechanism.** For every layer, the Transcoder reads the MLP input, activates a sparse set of features, and writes an approximation of the MLP output. Unlike a sparse autoencoder, which reconstructs the activations it reads, a Transcoder imitates the computation from input to output. That is why it can stand in for the layer in a circuit. The [original Transcoder paper](/blog/paper-reading/ai-interpretability/transcoders-find-interpretable-llm-feature-circuits) covers the motivation in depth.

**The math.** With input $x$ to an MLP layer:

$$
z(x) = \phi_k\!\left(W_{enc}\,x + b_{enc}\right), \qquad \mathrm{TC}(x) = W_{dec}^{\top} z(x) + b_{dec}
$$

Here $z(x)$ is the vector of feature activations, $\phi_k$ keeps only the $k$ largest entries and zeroes the rest, $W_{enc}$ and $W_{dec}$ are the encoder and decoder matrices, and $b_{enc}$, $b_{dec}$ are biases. Row $i$ of each matrix is the "detector" and the "output direction" of feature $i$. The training loss is just squared error against the real MLP:

$$
L_{TC}(x) = \lVert \mathrm{MLP}(x) - \mathrm{TC}(x) \rVert_2^2
$$

**The numbers.** The dictionary has 49,152 features per layer (64 times the width of 768), with $k = 1024$, trained for one epoch on ImageNet-1K. That is 589,824 features over 12 layers. In my own arithmetic, $k$ is about 2.1% of one layer's dictionary per token, and the paper reports that about 95% of features are inactive for a whole image.

**When it fails.** An approximation is not the model. On the icon set, the CLIP Transcoders explain 92.2% of MLP output variance. Swapping all 12 MLPs for Transcoders keeps 90.2% top-1 agreement and moves zero-shot accuracy from 74.3% to 72.9%. That is close, but roughly one prediction in ten changes, and the circuits describe the replacement model.

## Technique 2: Tracing credit backwards with MassFlow

**The problem.** Once you have features, there are thousands of possible routes to the answer. You need a way to rank them.

**The analogy.** Think of the final logit as one unit of credit. Hand it back to whoever contributed, in proportion to how much they pushed, and then let each contributor hand theirs further back.

**The mechanism.** The edge weight from feature $s$ to a later feature (or the logit) $t$ is the source activation times the gradient of the target with respect to it:

$$
A_{s \to t} = a_s \cdot \frac{\partial a_t}{\partial a_s}
$$

Because Transcoder outputs add into the residual stream, the gradient reduces to a dot product between the source's decoder vector and the target's encoder vector. Only positive edges are kept. Then **MassFlow** (MF) starts at $\mathrm{MF}(\text{logit}) = 1$ and flows backwards:

$$
\mathrm{MF}(s) = \sum_{t : (s,t) \in E^{+}} \frac{A_{s \to t}}{\sum_{s' : (s',t) \in E^{+}} A_{s' \to t}} \; \mathrm{MF}(t)
$$

Here $E^{+}$ is the set of positive edges, and the fraction is the share of node $t$'s positive input that came from $s$.

**A tiny worked example** (my numbers, not the paper's). Suppose two features push the logit: $a$ with weight 0.6 and $b$ with 0.2. A third pushes against it with weight ${-0.3}$ and is dropped. Then $a$ gets 0.75 of the credit and $b$ gets 0.25. Now $a$ is fed by $c$ (0.3) and $d$ (0.1), so $c$ receives 0.56 and $d$ receives 0.19. Feature $b$ is fed only by $d$, so $d$ collects another 0.25 and ends at 0.44.

![Worked MassFlow example: positive edges split the logit's credit backwards and the negative edge is dropped](/imgs/blogs/metonymic-circuits-for-abstract-concept-grounding-in-vision-transformers-1.webp)

The figure shows two properties worth remembering. A feature can collect credit from several downstream users. And each layer's credit re-counts the same unit, so summing MF across the whole graph exceeds one, which the authors state plainly.

**When it fails.** The method drops all inhibitory edges. It treats feature-to-feature influence as a linear hop through the residual stream and approximates LayerNorm as a linear scaling. Feature activations are mean-aggregated over patches, so the graph cannot show *where* in the image something fired or how attention moved it between patches. That last point is my observation. The paper points readers to the Transcoder literature for the derivation that includes attention pathways.

The circuits are sizeable. On average there are 162.2 feature nodes per image, ranging from 16 to 643.

## Technique 3: Naming a feature, then gating the name

**The problem.** Feature number 31,407 is not an explanation. To talk about metonymy you need each node to say "fire" or "pink".

**The mechanism.** First, a **static prior**. Across all reference images of a concept, compute the Spearman rank correlation between a feature's activation $A_i$ and the binary presence vector $G_j$ of each annotated word $j$, then standardise:

$$
\mathrm{StaticPrior}(i,j) = \mathrm{Spearman}(A_i, G_j)
$$

Second, a **dynamic gate**. For one particular image $k$, zero out every word the annotator did not see:

$$
\mathrm{Score}(i,j \mid k) = \mathrm{StaticPrior}(i,j) \cdot G_{j,k}
$$

The top 10 words by this score label the feature on that image.

**Worked example** (my toy values). Six icons give a feature activations of 9, 7, 6, 1, 0, 2. "Fire" is present in the first three, "pink" in icons 1, 2 and 6, and "circle" in icons 1, 3, 4 and 6. The rank correlations come out at 0.88, 0.68 and 0.21. On icon 2, which has no circle, the gate keeps fire and pink and sets circle to zero.

![Naming a feature: rank correlation with each annotated concept, then a per-image presence gate](/imgs/blogs/metonymic-circuits-for-abstract-concept-grounding-in-vision-transformers-2.webp)

The gate solves a real problem. A polysemantic feature that fires for both "red" and "circle" gets labelled "red" when no circle is present.

**When it fails.** A label can only be a word that was annotated as present on this image. The feature may be responding to something the vocabulary lacks, and it will still receive the most correlated listed word. The labels are correlational, too: nothing intervenes on a feature to check that it behaves like "fire". This limits how much the layer-by-layer story below can prove.

The authors validate the grounding-type labels with humans. On 375 sampled circuit concepts, 319 got a clear majority from three annotators, and GPT's assignment matched it 84.6% of the time (macro-F1 0.831). That validates the *type* given to a word. It does not test whether the feature deserves the word.

## Result 1: Where the flow sits across layers

![Figure 3 from Ding et al. (2026): MassFlow by layer and grounding-type shares by layer in CLIP](/imgs/blogs/metonymic-circuits-for-abstract-concept-grounding-in-vision-transformers-fig2.webp)

The left panel is the sum of MassFlow per layer. It is high at layers 0 and 1 (about 0.2), dips at layer 2, rises again at layers 4 and 5 (about 0.14), and falls toward zero after layer 6. The shaded band is wide, especially early.

The right panel is the share of each grounding type. Perceptual words dominate at every layer, falling from a little over half to roughly four tenths. Object, textual and abstract words make up the rest, with their combined share rising gently.

That is a much softer picture than "colours, then objects, then abstractions". The authors say so themselves: a gradual redistribution, not a staircase. No layer is dominated by abstract words.

There is also a missing baseline. If 50% of the annotated vocabulary were perceptual words, then a 54% perceptual share at layer 0 would mean almost nothing. The paper does not report the vocabulary's type composition, so the absolute heights of those bands are hard to interpret. The *slope* is more informative than the level.

## Result 2: Path types, and a figure to double-check

A path runs from the embedding to the logit through at least one feature node. The authors keep the paths that carry the top 90% of MassFlow. That leaves 199,140 paths from 2,308 of the 3,000 images, so about 23% of images contribute no path to these analyses. Median length is 4 nodes and the most common length is 3.

Each path becomes a profile of grounding types along its length, and k-means with $K = 20$ groups them per subset. The authors are open that no cluster-quality metric picks a clear $K$ and that the space looks fairly continuous.

![Figure 4 from Ding et al. (2026): example path clusters labelled P-dominant, O-dominant and P to T](/imgs/blogs/metonymic-circuits-for-abstract-concept-grounding-in-vision-transformers-fig3.webp)

Three example regimes are shown: perceptual-dominated, object-dominated, and a perceptual-to-textual route for rendered text. The third is the most convincing. In the "bang" cluster, textual probability rises from near 0.1 at the start to about 0.55 in the fourth position while perceptual falls. CLIP seems to switch to reading when there is something to read, and DINOv2, which never saw captions, shows this much more weakly.

Now look at the first two panels. **The "P-dominant" and "O-dominant" plots are visually identical**, and in both the perceptual line sits above the object line. The appendix version of the cluster with the same title as the middle panel (Visual Icon cluster 05) looks different: perceptual, object and abstract run nearly level, with object only slightly ahead. So I believe the main-text middle panel is a duplicate of the neighbouring plot. Even the appendix version makes "object-dominant" a generous name.

Two more things about those profiles are my own reading. Many clusters in the appendix dip at position 3 and fall to zero at position 5. With median length 4, a path often has no node in some of the five position bins. So part of what k-means is grouping may be path length, not grounding behaviour. The paper does not control for length.

## Result 3: Does the meaning get closer to the target?

For each path the authors also ask whether node labels drift toward the target word. Each node's weighted label distribution is compared to the target with BERT embeddings, then normalised against every word in the vocabulary:

$$
z(v,y) = \frac{s(v,y) - \mu_y}{\sigma_y}
$$

Here $s(v,y)$ is the label-weighted cosine similarity of node $v$'s words to target $y$, and $\mu_y$, $\sigma_y$ are the mean and standard deviation of that similarity over the whole vocabulary. The calibration matters because some targets are close to everything.

![Figure 5 from Ding et al. (2026): three alignment trajectory shapes with grounding-type composition](/imgs/blogs/metonymic-circuits-for-abstract-concept-grounding-in-vision-transformers-fig4.webp)

The trajectories are not monotonic. Some rise toward the logit ("meeting"), some peak in the middle ("merry"), and some dip and recover ("sell"). The authors cluster these shapes with $K = 5$ and report that paths shifting toward abstract or textual words gain the most late in the path.

That is a fair and unglamorous finding. It also means the tidy schematic in the first figure, where meaning accumulates steadily, is one pattern among several.

## Result 4: Are the anchors really metonymic?

A high-flow concept could simply be thematically related to the target. To check, six annotators judged 300 high-MassFlow anchor and target links plus 75 controls where the target was swapped. Annotators chose plain-language descriptions, not linguistic terms, and three of them voted on each item.

![Human audit: target-specific relations among real anchor links versus mismatched-target controls](/imgs/blogs/metonymic-circuits-for-abstract-concept-grounding-in-vision-transformers-3.webp)

Among real links with a majority verdict, 74.6% showed a target-specific relation, against 22.9% of controls. That breaks down into 21.3% direct or literal, 45.6% same-frame metonymic and 7.7% convention or comparison. Related-only fell from 28.0% in controls to 11.0%.

The gap is large and the control is sensible. Two cautions apply. Metonymy in the strict sense is 45.6%, under half, and roughly a fifth of anchors are literal. Also, this audit tests whether the *label* relates to the target, which says nothing about whether the model uses that feature as the label claims.

## Result 5: Is it just caption co-occurrence?

A cheap explanation would be that CLIP learned that "angry" appears near "fire" in captions. The authors compare each concept's MassFlow with its normalised pointwise mutual information (NPMI) with the target in DataComp-1B.

| Setting | Mean Spearman r | Unadjusted p under 0.05 | FDR q under 0.05 |
| --- | --- | --- | --- |
| 100 concepts, 10 images | 0.066 | 14.1% | 0.0% |
| 50 concepts, 20 images | 0.073 | 13.6% | 5.2% |
| 33 concepts, 30 images | 0.075 | 27.3% | 3.0% |

The correlations are tiny, and after false-discovery correction almost nothing survives. So circuit importance does not mirror caption statistics.

I would read this narrowly. A near-zero correlation from 10 to 30 images per class is also what noisy circuit weights would produce, and NPMI over captions is a coarse proxy for what contrastive training actually saw. It rules out a simple mirror of word co-occurrence. It does not show that the structure comes from somewhere more "internal", because no alternative source is tested.

## Result 6: Interventions, the strongest evidence

For each image, the authors rank paths by flow and add nodes until the chosen share of MassFlow is covered. They then add Gaussian noise to those features' decoder contributions at scales ${1}$ to ${4}$, five seeds each, and measure the change in negative log-likelihood of the correct label:

$$
\Delta\mathrm{NLL} = \mathrm{NLL}(\text{ablated}) - \mathrm{NLL}(\text{base})
$$

![Figure 6 from Ding et al. (2026): loss increase against intervened MassFlow at four noise scales](/imgs/blogs/metonymic-circuits-for-abstract-concept-grounding-in-vision-transformers-fig5.webp)

The dose response is clean. More intervened flow gives more damage at every noise level, with diminishing returns. At noise scale 3, covering half the flow pushes the loss up by more than 2 nats, about a sevenfold drop in the correct label's probability, since $e^{2} \approx 7.4$.

The control samples the same *number* of features from outside the circuit and applies the same noise. At scale 4 the circuit intervention gives roughly 1.45 to 3.40 nats, while the control never exceeds ${5.8 \times 10^{-3}}$. That is a factor of at least 250 by my division of the worst case. One small mismatch: the main figure's scale-4 curve ends near 3.55, above the 3.40 the appendix states for its merged version. The appendix uses 300 images per subset and equal weighting, so the two may not be the same sample.

The control matches count but not activity. About 95% of features are inactive on a given image, so a random draw from outside the circuit is likely to be mostly silent ones. A control matched on activation magnitude would be a harder test.

## Result 7: Is the circuit enough on its own?

The appendix asks the converse question. Keep only the circuit features, ablate everything else, then restore outside features from most to least active.

![Figure 17 from Ding et al. (2026): logit recovery with a real versus a size-matched random circuit](/imgs/blogs/metonymic-circuits-for-abstract-concept-grounding-in-vision-transformers-fig6.webp)

With the circuit alone, the recovered logit ratio is about the same as for a random circuit, close to the zero-ablation floor. Restoring 3% of outside features gives 0.5038 and 4% gives 0.9848, while every control stays between 0.2230 and 0.2412. The authors call the circuit a necessary backbone, and they also say it is not sufficient.

The necessity half is reasonable: without the circuit, nothing you restore brings the answer back. The sufficiency half needs care, and here the reading is mine. The paper does not say what the percentage is a fraction of. If it is all non-circuit features, then 4% of roughly 590,000 is about 23,000, against about 29,000 active features (5% of the total). In that case "a small complement" would be most of the active network. I would want the denominator and the absolute count before quoting the 4% figure.

## What is strong, what is weak

**Strong.**

- The icon testbed with a text split is a clean way to separate reading from grounding.
- The intervention has a dose response and a control, and the recovery test uses a size-matched random circuit.
- Human audits cover both the type labels and the anchor relations, with mismatched controls.
- The limitations section is direct: icons are not photographs, proxies are cultural, and dictionaries are approximations.

**Weak.**

- Node names come from correlation plus a presence gate. No experiment edits one named feature and watches the behaviour change accordingly.
- The interventions hit high-flow paths as a bundle. They do not show that the *object* or *perceptual* nodes specifically matter.
- One main-text panel appears duplicated, and the "object-dominant" regime is thin.
- No baseline for type shares, no control for path length, and no activation-matched random control.
- One architecture size (ViT-B) per model family, on a convention-heavy image domain.

**What would change my mind** about the strong version of the claim, that concrete anchors are the route to abstract labels: an intervention that removes only the features labelled with anchor words, matched against removing an equal amount of MassFlow from other circuit features. If anchor removal hurts "angry" much more, the metonymic reading earns its name. If both hurt equally, the circuit matters but the labels are decoration.

## An application the authors raise: icons as an attack surface

The appendix shows synthetic screenshots given to Qwen3-VL-8B-Thinking acting as a desktop agent. Adding a "BEST PRICE" badge makes it pick the medium size even though the large one is cheaper per gram. A red alarm icon on a refactoring task makes it choose that task over fixing an authentication vulnerability.

These are qualitative, hand-built examples on a different model from the one whose circuits were traced, so they motivate the work and do not test it. The idea behind them is sound. If a model reads an icon through conventional anchors, someone can place those anchors on purpose.

## When to reach for this pipeline, and when not to

Reach for it when you have a narrow visual domain, concept annotations you trust, and a question about *which* intermediate cues feed a prediction. It is also useful as an audit: list the high-flow anchors for a class and check whether they match what a person would use. The code is linked from the paper.

Do not use it to claim a model "thinks in metaphors", or to read causal meaning from a single node's name. For circuit claims in general, it helps to compare with stricter tests such as [hypothesis testing for circuits](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms) and with [automated circuit discovery by edge pruning](/blog/paper-reading/ai-interpretability/finding-transformer-circuits-with-edge-pruning). Label reliability is its own problem: [feature absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders) shows how a sparse feature can silently fail to fire where its name says it should.

The takeaway I would keep is modest and useful. When CLIP says "angry" about an icon, a traceable set of features is doing the work, and breaking them breaks the answer far more than breaking random ones. Many of those features line up with concrete cues a person would also use. Whether they form a ladder from colour to object to idea is still an open question.

## References

- Jing Ding, Ziqiao Ma, Jiayuan Mao, Joyce Chai, Freda Shi. *Metonymic Circuits for Abstract Concept Grounding in Vision Transformers.* EMNLP 2026. [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1663/). Code: [jingjingjing-ding/metonymic-circuits](https://github.com/jingjingjing-ding/metonymic-circuits). All extracted figures are from this paper.
- [Transcoders find interpretable LLM feature circuits](/blog/paper-reading/ai-interpretability/transcoders-find-interpretable-llm-feature-circuits)
- [Hypothesis testing the circuit hypothesis in LLMs](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms)
- [Finding transformer circuits with edge pruning](/blog/paper-reading/ai-interpretability/finding-transformer-circuits-with-edge-pruning)
