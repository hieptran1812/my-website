---
title: "Persistent Topological Features in LLMs: Tracking Holes Through the Layers with Zigzag Persistence"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How Gardinazzi, Viswanathan and colleagues build a kNN complex at every layer of an LLM, stitch the layers together with zigzag persistence, read four processing phases off the lifetimes of 1-dimensional holes, and turn one of those phases into a layer-pruning rule."
tags: ["paper-reading", "interpretability", "topological-data-analysis", "persistent-homology", "zigzag-persistence", "representation-geometry", "layer-pruning", "llama", "icml-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Persistent Topological Features in Large Language Models"
  authors: "Yuri Gardinazzi, Karthik Viswanathan, Giada Panerai, Alessio Ansuini, Alberto Cazzaniga, Matteo Biagetti"
  venue: "ICML 2025"
  url: "https://arxiv.org/abs/2410.11042"
---

> [!tldr]
> - **Claim.** Treat the last-token states of a few hundred prompts as a point cloud moving through the layers, connect nearest neighbours, and follow each loop ("1-dimensional hole") across layers with zigzag persistence. Loop lifetimes measure how much the model rearranges prompts at each depth.
> - **What it finds.** On Llama 2 7B, Llama 3 8B, Mistral 7B and Pythia 6.9B the lifetimes split depth into four phases: fast rearrangement early, long-lived structure in the middle, small adjustments in a plateau, and a final reshuffle in the last two or three layers.
> - **Most useful result.** The plateau of the inter-layer persistence curve marks layers you can cut. Pruning the layers within 10% of the curve's maximum matches angular-distance and Block-Influence pruning (same layer count, often nearly the same layers), and on Mistral 7B MMLU it scores 53.17 against 38.20.
> - **Where it is thin.** "Comparable" means comparable to other pruning heuristics, not to the full model: Llama 3 8B loses 11.6 MMLU points and 19.8 HellaSwag points with nine layers removed. The descriptors are statistics over thousands of loops and never say which prompts form them.

Most geometric probes of a language model (intrinsic dimension, linear probes, layer-to-layer cosine similarity) take one layer at a time. This paper asks a different question. If you watch a cloud of prompts move through the network, which relationships between prompts survive from one layer to the next, and for how long?

The tool comes from topological data analysis (TDA): zigzag persistence, the time-varying cousin of persistent homology. Every piece reduces to counting loops in a graph and checking whether the same loop is still there one layer later.

## The problem: snapshots cannot see continuity

Two layers can have identical statistics (same intrinsic dimension, same spread) while the prompts have swapped places completely, every neighbourhood torn up and rebuilt. A per-layer metric says nothing changed.

What we want is *identity over time*: this arrangement of nearby prompts was born at layer 5 and still intact at layer 14. A zigzag persistence barcode records exactly that, even when the space changes freely from step to step.

The paper's input is deliberately simple. For each of $N$ prompts, take the hidden state of the **last token** at every layer, giving vectors $x_i(\ell_j) \in \mathbb{R}^d$ for prompt $i$ and layer $j$, with $d = 4096$ for these models. In an autoregressive model the last token has attended to the whole prompt, so it serves as the prompt's proxy. All four models have 32 hidden layers.

## Ingredient one: a kNN complex at every layer

**The problem.** A point cloud has no edges, so it has no loops. To talk about holes we need a rule that connects nearby points and fills in solid pieces where points are densely connected.

**The analogy.** Think of people standing around a fountain, each holding hands with their two nearest neighbours. The hands form a ring, and the fountain is a hole: you can walk around it but the ring does not cover it. Now someone steps into the middle and holds hands with everyone. Every small triangle of people is now fully connected, the ring is "filled in", and the hole disappears.

**The mechanism.** At each layer $\ell_i$ the authors build a k-nearest-neighbour graph: every point is joined to its $k_{NN}$ nearest points. They then add higher-dimensional pieces wherever the edges allow: a triangle is filled when its three vertices are pairwise connected, a tetrahedron when its four vertices share all six edges, and so on up to a maximum dimension $m$.

**The math.** Write the graph at layer $\ell_i$ as $G_{\ell_i} = (V_{\ell_i}, E_{\ell_i})$, with vertices $V_{\ell_i}$ (the $N$ prompts) and edges $E_{\ell_i}$ (the kNN connections). The simplicial complex is

$$
K_{\ell_i} \;=\; \bigcup_{S \subseteq V_{\ell_i}} \Big\{\, S \;\Big|\; \forall\, x_s, x_l \in S,\; (x_s, x_l) \in E_{\ell_i} \ \text{ and } \ |S| \le m+1 \Big\}.
$$

Each $S$ is a set of points; it becomes a simplex (an edge if $|S| = 2$, a triangle if $|S| = 3$, a tetrahedron if $|S| = 4$) when every pair inside it is an edge. The cap $|S| \le m+1$ stops the expansion at dimension $m$. The paper uses $m = 4$, which makes holes well defined up to dimension $p = 3$.

A "$p$-dimensional hole" is a homology class: $p = 0$ counts connected components, $p = 1$ counts loops that are not filled, $p = 2$ counts enclosed voids. The number of independent $p$-holes is the Betti number $\beta_p$.

![Redrawn: a hollow five-point ring is one 1-dimensional hole; once a central point connects to every ring point, the five triangles fill and the hole dies](/imgs/blogs/persistent-topological-features-in-large-language-models-1.webp)

**Worked example.** The figure above is the whole idea in two panels. For a complex that has no voids, the Euler characteristic gives us $\beta_1$ without any linear algebra:

$$
\chi = V - E + F = \beta_0 - \beta_1 \quad\Longrightarrow\quad \beta_1 = \beta_0 - (V - E + F),
$$

where $V$, $E$, $F$ count vertices, edges and filled triangles. In the left panel the ring has $V = 5$, $E = 5$, $F = 0$, so $\chi = 0$, and with one connected piece ($\beta_0 = 1$) we get $\beta_1 = 1$: one hole. In the right panel the centre point adds one vertex, five edges and five triangles: $V = 6$, $E = 10$, $F = 5$, so $\chi = 1$ and $\beta_1 = 0$. The loop is still there as a cycle of edges, but it now bounds a filled disc, so it no longer counts.

**When it fails.** A kNN graph ranks neighbours without looking at distances. Every point gets exactly $k_{NN}$ edges whether its neighbours are close or far, so scale information is thrown away. One consequence the authors report in their Appendix D: for $k_{NN} \gtrsim 6$ the complex is almost always a single connected piece, which makes $\beta_0$ useless. That is why the main results use 1-dimensional holes. In practice they are plentiful: tens of thousands per layer, compared with relatively few 0-, 2- and 3-dimensional holes.

## Ingredient two: zigzag through intersection layers

**The problem.** Ordinary persistent homology needs a *filtration*: a nested sequence $K_1 \subseteq K_2 \subseteq \dots$ where nothing is ever removed. The classic example grows a ball around each point and adds edges as the radius increases. Across layers of an LLM, though, edges both appear and disappear. Layer 7's complex is not a subset of layer 8's, so there is no inclusion map to follow a loop along.

**The analogy.** You cannot directly say "this is the same loop" when the cloud changes underneath it. But you can look at what the two layers *share*. If a loop is still drawable using only edges present in both layers, it has survived the transition.

**The mechanism.** Between every pair of adjacent layers, build the intersection complex $K_{\ell_i} \cap K_{\ell_{i+1}}$: the simplices present in both. The intersection includes into each neighbour, so we get a chain of inclusions that points alternately backwards and forwards:

$$
K_{\ell_1} \;\hookleftarrow\; K_{\ell_1} \cap K_{\ell_2} \;\hookrightarrow\; K_{\ell_2} \;\hookleftarrow\; K_{\ell_2} \cap K_{\ell_3} \;\hookrightarrow\; \cdots \;\hookrightarrow\; K_{\ell_L},
$$

with $L = 32$ layers. The paper calls this zigzag filtration $\Phi$.

**The math.** Applying homology in dimension $p$ to every complex turns the chain into a sequence of vector spaces linked by linear maps, again in alternating directions. Carlsson and de Silva proved that such a zigzag module still splits uniquely into simple "interval" pieces, each one a feature that exists on a contiguous range of indices. The output is a multiset of birth-death pairs:

$$
\mathrm{Pers}_p(\Phi) = \big\{\, [b, d] \;\big|\; b, d \in \{0, 1, \dots, 2(L-1)\} \,\big\}.
$$

Model layers sit at even indices and intersections at odd indices. With $L = 32$, indices run from 0 to 62: layer $j$ (counting from 1) is index ${2(j-1)}$, and the intersection between layers $j$ and $j+1$ is index ${2j - 1}$.

![Figure 1 from Gardinazzi et al. (2025): three layers and two intersection layers of a toy point cloud, with the zigzag barcode for 0-cycles and 1-cycles underneath](/imgs/blogs/persistent-topological-features-in-large-language-models-fig1.webp)

Read the paper's Figure 1 from left to right. In Layer 1 the points $x_5$, $x_6$, $x_7$ form a filled triangle that is its own connected component. In the intersection layer only the edge between $x_6$ and $x_7$ survives, but that is still the same component. In Layer 2 that edge joins another component, so the component dies. The bars underneath record each feature's interval.

A homology class is not a fixed set of edges: the orange component shrinks from a triangle to one edge and is still the same feature. That is what lets the method tolerate the small reshuffles a kNN graph always has.

**The toy that makes it concrete.** Appendix C runs the pipeline on twelve prompts of the form "Let's do some calendar math. Four months from [MONTH] is", through Mistral's 33 hidden states (layer 0 being the embedding), with $k = 2$ neighbours and simplices up to dimension 3.

![Figure 5 from Gardinazzi et al. (2025): kNN graphs of the twelve month prompts at selected layers (PCA projection) and their 1-dimensional zigzag barcodes, for month tokens (top) and answer tokens (bottom)](/imgs/blogs/persistent-topological-features-in-large-language-models-fig6.webp)

In the PCA view the month prompts arrange into a ring, and the kNN graph closes it into a loop. For the month tokens that loop lives from layer 5 to layer 14. For the answer token ("is") a persistent loop appears late, from layer 21 to layer 32. This is the barcode doing exactly what we built it for: saying *when* a circular arrangement exists, not just whether it exists at one layer. (The ring of months echoes the circular representations found in earlier work on modular arithmetic; see our post on [the manifolds of modular addition](/blog/paper-reading/ai-interpretability/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio) for the geometry behind such circles.)

**Cost.** Appendix B reports about 2 hours for 10K points in 4096 dimensions on one AMD EPYC 7H12.

## Ingredient three: the effective persistence image

**The problem.** Thousands of bars are not readable. A persistence image (a 2D histogram of birth against death) helps, but here it would be ${63 \times 63}$, with half its rows belonging to intersection layers that behave differently, so it alternates and is not smooth in depth.

**The mechanism.** Fold every intersection index into the next model layer. A feature born at an intersection is credited to the following layer; one that dies at an intersection is recorded as dying at the following layer. In the appendix this is a shift: odd $b$ becomes $b + 1$, odd $d$ becomes $d + 1$. On the image it means summing 2-by-2 blocks.

**The math.** Let $PI_p(b, d)$ be the zigzag persistence image for $p$-holes, indexed by zigzag indices. For even $b, d > 0$ the effective persistence image is

$$
\widehat{PI}_p\!\left(\tfrac{b}{2}, \tfrac{d}{2}\right) = PI_p(b, d) + PI_p(b-1, d) + PI_p(b, d-1) + PI_p(b-1, d-1).
$$

Dividing by two converts the even index back to a layer index; the other three terms are the intersection indices just before the birth and the death.

![Redrawn: a 7-by-7 zigzag persistence image (intersection indices tinted) folds into a 4-by-4 effective image by summing 2-by-2 blocks; the highlighted block sums to 6](/imgs/blogs/persistent-topological-features-in-large-language-models-2.webp)

**Worked example.** Take a toy model with four layers $\ell_0, \dots, \ell_3$, so zigzag indices 0 to 6. The effective cell for features born at layer 1 and dying at layer 2 uses $b = 2$, $d = 4$. It collects $PI(2,4) = 3$, $PI(1,4) = 0$, $PI(2,3) = 1$ and $PI(1,3) = 2$, for a total of 6.

![Figure 2 from Gardinazzi et al. (2025): effective persistence image of 1-dimensional holes for Llama 3 8B on SST with kNN = 4, birth layer against persistence, colour on a log10 scale](/imgs/blogs/persistent-topological-features-in-large-language-models-fig2.webp)

The real image for Llama 3 8B on the Stanford Sentiment Treebank plots birth layer against persistence (death minus birth). Two things jump out. The bottom rows are dark across the board: most loops live for only a layer or two. And the long-lived loops, the light cells high on the y axis, are born mostly after the first half of the model.

## The two descriptors: when loops are born and how long they stay

The paper compresses the image into two curves over depth, each with a weight that leans toward short-lived or long-lived features.

### The lifetime weight

Both descriptors use the same weight on a birth-death pair $(\ell, \ell_i)$:

$$
\omega(\ell, \ell_i) = |\ell - \ell_i|^{\alpha}.
$$

Here $|\ell - \ell_i|$ is the lifetime in layers and $\alpha$ is a chosen exponent. With $\alpha < 0$, short lives get the big weights; with $\alpha > 0$, long lives do; $\alpha = 0$ weights everything equally. Concretely, compare a loop that lives 1 layer with one that lives 10. At $\alpha = -1$ their weights are 1 and 0.1, so the short loop dominates. At $\alpha = 2$ they are 1 and 100, so the long loop dominates. The paper sweeps $\alpha \in \{-1, 0, 0.5, 1, 2\}$.

### Births' relative frequency

**What it asks.** Out of all the (weighted) loops the model ever creates, what fraction are born at layer $\ell$? A birth means some prompts were moved close enough to close a new loop, so a peak marks a layer where the model actively pulls prompts into new local arrangements.

$$
B_p(\ell) = \frac{\sum_{\ell_i} \omega(\ell, \ell_i)\, \widehat{PI}_p(\ell, \ell_i)}{\sum_{\ell'} \sum_{\ell_i} \omega(\ell', \ell_i)\, \widehat{PI}_p(\ell', \ell_i)}.
$$

The numerator sums the weighted counts of features born at $\ell$ over every death layer $\ell_i$. The denominator does the same for every birth layer $\ell'$, so the curve sums to 1 across depth and can be compared with a flat line at ${1/L}$. (One detail the paper does not spell out: with $\alpha < 0$ a zero-lifetime cell would get infinite weight, so presumably those cells are excluded. That reading is mine.)

### Inter-layer persistence

**What it asks.** Of the loops alive at layer $\ell_1$, what fraction were also alive at layer $\ell_2$ and at every layer in between? This is the continuity measure that a snapshot method cannot compute.

$$
Z_p(\ell_1, \ell_2) = \frac{1}{\beta_p(\ell_1)} \sum_{b \,\le\, M_1} \; \sum_{d \,>\, M_2} \widehat{PI}_p(b, d), \qquad M_1 = \min(\ell_1, \ell_2),\; M_2 = \max(\ell_1, \ell_2).
$$

The double sum counts features born no later than the earlier layer and dying after the later one, which are exactly the features alive on the whole stretch. Dividing by the Betti number $\beta_p(\ell_1)$, the number of $p$-holes alive at $\ell_1$, turns the count into a fraction. Then fix $\ell$ and average over all partners:

$$
\bar{Z}_p(\ell) = \frac{\sum_{\ell_i=1}^{L} \omega(\ell, \ell_i)\, Z_p(\ell, \ell_i)}{\sum_{\ell_i=1}^{L} \omega(\ell, \ell_i)}.
$$

Here the weight is on the *distance between layers*, so $\alpha > 0$ asks "do loops at $\ell$ survive to far-away layers?" and $\alpha < 0$ asks "do they survive to nearby layers?".

**Worked example.** Suppose 100 loops are alive at layer 10, so $\beta_1(10) = 100$. Of those, 30 were born at layer 10 or earlier and die after layer 14. Then $Z_1(10, 14) = 30/100 = 0.3$. If only 5 survive past layer 20, $Z_1(10, 20) = 0.05$, and $\alpha = 2$ drags $\bar{Z}_1(10)$ toward that small long-range value.

**When it fails.** The ratio is undefined when $\beta_p = 0$ (set to zero), and layers with few loops swing widely; the authors average over 16 subsets of 500 prompts and show a standard-deviation band.

## What the curves say: four phases of prompt processing

The setup for the main results: four 32-layer models (Llama 2 7B, Llama 3 8B, Mistral 7B, Pythia 6.9B), four datasets (SST, a 10K-prompt slice of the Pile, a set of math problems and GitHub code), 8,000 prompts per dataset split into subsets, 1-dimensional holes, and $k_{NN} = 4$. That neighbour count was chosen from the range 1 to 15 to maximise the total number of holes.

![Figure 3 from Gardinazzi et al. (2025): births' relative frequency (left) and inter-layer persistence (middle) for Llama 3 8B on SST at several alpha, and inter-layer persistence at alpha = 2 for four models (right)](/imgs/blogs/persistent-topological-features-in-large-language-models-fig3.webp)

Left: short-lived births peak early and decline, long-lived births peak mid-depth, and all curves jump in the last two layers. Middle: short-lived survival grows, plateaus through the second half, then drops; long-lived survival peaks mid-depth. Right: four models share the shape, with Pythia peaking highest and Mistral lowest.

The authors read these curves as four phases:

| Phase | What the descriptors show | Their interpretation |
| --- | --- | --- |
| Early layers | Many short-lived loops born | Prompts are rapidly rearranged within a few layers |
| Middle layers | Loops born here are most likely to be long-lived | Relative positions of prompts become stable |
| Middle to late | Few new short-lived loops; short-range survival plateaus | Small adjustments on top of a retained structure |
| Last 2 to 3 layers | Birth frequency jumps, survival drops | A final reshuffle that prepares the output |

They tie these to earlier intrinsic-dimension findings. The pattern holds qualitatively for larger models (Llama 2 13B and 70B, Llama 3 70B) and across datasets, with quantitative differences. Code is the odd one out: verbose languages like Java and C show a dip in short-lived features in the middle layers that the other datasets lack.

A useful control is in Appendix F. Shuffling tokens within each SST prompt keeps the word frequencies but destroys syntax and meaning. The birth frequency of short-lived loops barely changes, but inter-layer persistence drops in the second half of the model. Late-phase stability depends on the prompts being real language.

A related trajectory view is [reasoning as a flow in representation space](/blog/paper-reading/ai-interpretability/the-geometry-of-reasoning-flowing-logics-in-representation-space), which follows one prompt across reasoning steps.

## Does the topology predict which layers matter?

A phase story is only interesting if it predicts something. The authors test it by removing a sliding block of 5 consecutive layers, moving the block 2 layers at a time, and evaluating each damaged model on Winogrande with 5-shot prompting.

![Figure 4 from Gardinazzi et al. (2025): Winogrande accuracy when a 5-layer block is removed at each position, for Llama 3 8B, Llama 2 7B, Pythia and Mistral; dashed line is random choice](/imgs/blogs/persistent-topological-features-in-large-language-models-fig4.webp)

The curves mirror the phases: early blocks drop accuracy to near the 50% random line, blocks after the middle cost little, and the last few layers hurt again. Two details stand out:

- **Peak height is inversely related to performance.** Mistral, which has the lowest long-lived $\bar{Z}_1$ peak, holds up best under pruning; Pythia, with the highest peak, holds up worst. The authors say the same relation appears at $\alpha \lt 0$.
- **A dip right before the final phase.** For Mistral and Llama 3, cutting the last 2 or 3 layers of the plateau causes a sharp drop. Appendix G.1 confirms it on MMLU with smaller blocks.

The same qualitative picture holds on MMLU and HellaSwag. This is a correlation between two curves on four models, not a causal test that the loops matter.

## Turning the plateau into a pruning rule

**The rule.** If plateau layers are the dispensable ones, find the plateau. Compute $\bar{Z}_1$ for short-lived features on the Pile (chosen because it spans many topics), and remove every layer whose value is within 10% of the curve's maximum. In pseudocode from Appendix G.2:

```python
z = inter_layer_persistence(model, pile_prompts)   # short-lived weighting; one value per layer
cut = [l for l in range(n_layers) if z[l] > 0.9 * z.max()]
model.remove_layers(cut)                                      # no retraining
```

The rule picks both *how many* layers to cut and *which* ones. The baselines (angular distance from Gromov et al. and Block-Influence from ShortGPT) take the count as input, so for a fair comparison the authors feed each baseline the count the zigzag rule chose.

![Redrawn: the layers each method removes, from the paper's Table 2; zigzag and angular distance / Block Influence choose nearly the same blocks, all inside layers 18 to 29 of 32](/imgs/blogs/persistent-topological-features-in-large-language-models-3.webp)

For Llama 3 both methods cut exactly layers 20 to 28; for the other models the blocks are offset by one layer. The two baselines choose identical layers to each other, so the paper reports them as one column.

![Table 1 from Gardinazzi et al. (2025): MMLU, HellaSwag and WinoGrande accuracy for the full model, zigzag pruning and the similarity-based baselines](/imgs/blogs/persistent-topological-features-in-large-language-models-fig5.webp)

Against the full model the zigzag cuts cost 7.6 to 19.8 points (Llama 3 8B: 65.07 to 53.44 on MMLU, 61.37 to 41.60 on HellaSwag). Out of eleven model-benchmark pairs, zigzag is better or equal in eight. The biggest win is Mistral MMLU (+14.97 over the baselines, from a one-layer shift). The biggest loss is Llama 2 MMLU (6.57 behind). Pythia's MMLU result is omitted because the base model does not follow that task's format.

**What is load-bearing.** The claim is modest and the table supports exactly that: the topological criterion lands where similarity criteria land, and adds the *count*, picking $N_{\text{prune}}$ on its own. What may not transfer: no healing after pruning, a fixed 10% threshold, and drops nobody would ship as-is. For context on why depth pruning usually needs a healing step, see our post on [pruning LLMs and transformers](/blog/machine-learning/edge-ai/pruning-llms-and-transformers).

## Critique

**What is strong.**

- **The right object.** Representations across layers really are a point cloud evolving in discrete time, and zigzag persistence is the mathematically correct tool for following features through a non-nested sequence. Building it on kNN complexes and intersection layers is a clean, practical choice.
- **Thorough robustness checks.** Seven models, four datasets, subset sizes from 100 to 1,000, a kNN-plus-radius variant (Appendix D) and a shuffling control.
- **Interpretable knobs.** The single exponent $\alpha$ turns one descriptor into a family that separates short-lived from long-lived behaviour, and the four-phase story is legible straight off Figure 3.

**What is weak or missing.**

- **No semantic readout.** The descriptors count loops; they never say which prompts form a long-lived loop or what those prompts share. Unlike the calendar toy, the main results cannot be checked against a meaning.
- **Last token only.** Each prompt is one point. A model that encodes something about a prompt across many positions is invisible here, and the authors acknowledge it.
- **Scale is discarded.** A kNN graph connects the same number of neighbours whether they sit at distance 0.01 or 10. Appendix D partly addresses this with a radius filter; a full multi-parameter treatment is left open.
- **The pruning comparison is close to a tie by construction.** Feeding the baselines the zigzag count and then finding nearly identical layers (identical for Llama 3) shows agreement, not superiority. A sweep over pruning budgets, or comparison against healed baselines, would say more.
- **The performance link rests on four models.** "Lower peak means more robust to pruning" is an ordering of four points.

**What would change my mind.** I would treat the four phases as a real property of LLM processing, not of kNN-complex statistics, if (a) the same phase boundaries appeared under a distance-aware filtration with no kNN step, (b) the long-lived loops in the middle phase could be traced to identifiable groups of prompts that share meaning, and (c) the plateau-based pruning rule beat a simple cosine-similarity rule at *several* budgets on models it was not tuned on. Conversely, if randomly initialised networks of the same architecture produced the same four-phase curves, I would read the phases as an artefact of depth and normalisation rather than of learned processing.

## References

- Gardinazzi, Viswanathan, Panerai, Ansuini, Cazzaniga, Biagetti. *Persistent Topological Features in Large Language Models*. ICML 2025. [arXiv:2410.11042](https://arxiv.org/abs/2410.11042); [ICML poster page](https://icml.cc/virtual/2025/poster/43958).
- Code: [github.com/RitAreaSciencePark/ZigZagLLMs](https://github.com/RitAreaSciencePark/ZigZagLLMs).
- Gromov et al. *The Unreasonable Ineffectiveness of the Deeper Layers*. 2024. [arXiv:2403.17887](https://arxiv.org/abs/2403.17887).
- Men et al. *ShortGPT: Layers in Large Language Models are More Redundant Than You Expect*. 2024. [arXiv:2403.03853](https://arxiv.org/abs/2403.03853).
- On this site: [Clock or Pizza? The Manifolds of Modular Addition](/blog/paper-reading/ai-interpretability/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio), [The Geometry of Reasoning](/blog/paper-reading/ai-interpretability/the-geometry-of-reasoning-flowing-logics-in-representation-space), [Pruning LLMs and transformers](/blog/machine-learning/edge-ai/pruning-llms-and-transformers).
