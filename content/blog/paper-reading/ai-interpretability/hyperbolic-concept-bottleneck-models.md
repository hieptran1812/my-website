---
title: "Hyperbolic Concept Bottleneck Models: Reading Concepts as Cones Instead of Directions"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How HypCBM turns a frozen hyperbolic vision-language model into a sparse, hierarchy-aware concept bottleneck by asking whether an image falls inside each concept's entailment cone, and why that one change beats cosine similarity on the same backbone."
tags: ["paper-reading", "ai-interpretability", "concept-bottleneck-models", "hyperbolic-geometry", "entailment-cones", "hycoclip", "vision-language-models", "representation-geometry", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Hyperbolic Concept Bottleneck Models"
  authors: "Daniel Uyterlinde, Swasti S. Mishra, Pascal Mettes"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2605.06440"
---

> [!tldr]
> **Claim.** A concept bottleneck built on a hyperbolic vision-language model should not score concepts with cosine similarity. It should ask a containment question: does the image embedding sit inside the concept's entailment cone, and by how much margin?
>
> **Why it matters.** That single readout is sparse by construction (most concepts score exactly zero), respects hierarchy (a child concept tends to fire only where its parent fires), and lets one user correction on a parent switch off its whole branch. No new modules, no extra labels: the backbone stays frozen.
>
> **Most surprising result.** On the identical HyCoCLIP backbone trained on 20M image-text pairs, swapping cosine for cone containment more than doubles ImageNet accuracy at a budget of 10 concepts (34.6% vs 15.5%), roughly matching an OpenAI CLIP model trained on 400M pairs (34.0%).
>
> **Where it fails.** It only works on a backbone whose text embeddings are radially ordered by specificity (HyCoCLIP yes, MERU and CLIP mostly no). Fine-grained attributes with no parent-child structure (CUB birds) gain less, and several knobs (cone constant, norm cutoff, strictness) are tuned per dataset.

Concept bottleneck models promise something most interpretability methods cannot: an explanation the model is forced to use. The classifier sees only a vector of human-readable concept scores ("striped", "has wheels", "a pond"), so the scores are the reasoning. A human can then edit a wrong score and watch the prediction change.

The catch the paper goes after is geometric. Almost every post-hoc bottleneck scores concepts with cosine similarity in a flat Euclidean embedding, which treats "animal", "dog" and "beagle" as three independent directions. Nothing in that geometry says a beagle is a dog is an animal. The result, the authors argue, is incoherent explanations such as "dog" active while "animal" is off, and interventions that leave orphaned children behind.

Below: hyperbolic embeddings, entailment cones as activations, hierarchy-aware edits, and how much of the gain survives the tables. I read the arXiv v3 PDF (dated 10 December 2026, marked as the NeurIPS 2026 camera-ready); numbers below come from it unless I label them author-computed.

## The bottleneck and its flat-geometry problem

A concept bottleneck model splits classification into two maps. A concept extractor $f$ sends an input $x$ to a concept vector $c \in \mathbb{R}^K$, and a simple predictor $g$ maps that vector to a label. Because $g$ only sees $c$, a human can overwrite an entry of $c$ at test time and the prediction must respond.

Original bottlenecks needed per-image concept labels. The label-free line of work (PCBM and LF-CBM) removed that cost by borrowing a vision-language model: ask an LLM for visual attributes of each class, embed each attribute with the text encoder, embed the image with the image encoder, and score concept $i$ as a similarity:

$$
c_i = \langle f(x), v_i \rangle
$$

Here $f(x)$ is the image embedding and $v_i$ is the text embedding of concept $i$, both normalized so the inner product is a cosine. This is cheap and zero-shot. It is also symmetric: the score of "image versus dog" says nothing about whether "dog" sits under "animal".

The argument against flat space is old. A tree's node count grows exponentially with depth, while the volume of a Euclidean ball grows only polynomially with radius, so embedding a deep tree in flat space forces siblings and parents to crowd or distort. Hyperbolic space has exponential volume growth, which is why it became the standard home for taxonomies (Poincaré embeddings, entailment cones) and, more recently, for vision-language models such as MERU and HyCoCLIP.

![Figure 1 from Uyterlinde, Mishra and Mettes (2026): the HypCBM pipeline. Concepts and the image are embedded by a hyperbolic VLM, each concept is scored by entailment-cone containment, and an intervention on a parent propagates to its children.](/imgs/blogs/hyperbolic-concept-bottleneck-models-fig1.webp)

Other structured bottlenecks (hierarchical CBMs, graph reasoning, logic modules) add learned components; PCBM and LF-CBM stay post-hoc but flat. HypCBM claims to be both post-hoc and structured, with nothing learned beyond the usual sparse linear layer.

## Technique 1: putting concepts on the hyperboloid

**The problem.** The text and image encoders of a VLM output ordinary vectors. To use hyperbolic geometry you need points on a hyperbolic manifold and a way to get them there.

**The analogy.** Think of a tree drawn on a sheet of rubber that stretches faster the farther you go from the center. Near the center there is little room, which is where you put a few generic ideas. Far out there is enormous room, which is where thousands of specific leaves can sit without crowding.

**The mechanism.** The paper uses the Lorentz (hyperboloid) model, chosen over the Poincaré ball for numerical stability near the boundary. A point lives on the upper sheet of a hyperboloid in a space with one extra "time" coordinate:

$$
\mathcal{L}^n_c = \left\{ x \in \mathbb{R}^{n+1} : \langle x, x \rangle_{\mathcal{L}} = -\tfrac{1}{c} \right\}, \qquad \langle x, y \rangle_{\mathcal{L}} = -x_0 y_0 + \tilde{x}^\top \tilde{y}
$$

Here $-c$ is the constant negative curvature ($c$ is 0.1 throughout, matching the backbone's pre-training), $x_0$ is the time component and $\tilde{x} \in \mathbb{R}^n$ is the spatial part. The constraint pins $x_0 = \sqrt{1/c + \lVert \tilde{x} \rVert^2}$, so in practice you store only $\tilde{x}$ and recover $x_0$ when needed.

A Euclidean encoder output $v$ is lifted onto the manifold with the exponential map at the origin $o = (\sqrt{1/c}, 0)$:

$$
\exp_o(v) = \cosh\!\left(\sqrt{c}\,\lVert v \rVert\right) o + \frac{\sinh\!\left(\sqrt{c}\,\lVert v \rVert\right)}{\sqrt{c}\,\lVert v \rVert}\, v
$$

The direction of $v$ is kept, and its length decides how far from the origin the point lands. That is the key property for everything that follows: **the spatial norm $\lVert \tilde{c}_i \rVert$ of a concept encodes how specific it is.** HyCoCLIP was pre-trained with entailment losses that push generic text toward the origin and specific text outward, so "object" sits near the center and "a pond with lily pads" sits far out.

**Norm-based filtering.** That radial ordering gives a free filter. Concepts whose spatial norm is below a cutoff $\tau$ are too generic to discriminate between classes, so the paper drops them:

$$
\mathcal{C} = \{ c \in \mathcal{C}_{\text{init}} : \lVert \tilde{c} \rVert \geq \tau \}
$$

They set $\tau$ to 0.27 on HyCoCLIP, which removes roughly the bottom 20th percentile of concepts. The same filtered bank is handed to the Euclidean baselines, so the comparison is fair on concept vocabulary. Appendix A.8 reports that filtering helps the hyperbolic readout far more than the cosine one, which makes sense once you see what a near-origin concept does to its cone.

**When it fails.** The whole scheme assumes the backbone actually orders concepts by norm. Appendix A.2 shows what happens when it does not: CLIP features are L2-normalized, so after the exponential map every concept lands at the same radius and gets the same cone width. The hierarchy signal is gone before the method starts.

## Technique 2: activation as margin of inclusion inside an entailment cone

This is the paper's core move, and it is small enough to fit in three equations.

**The problem.** Cosine similarity asks "how aligned are these two directions?" For a hierarchy you want an asymmetric question: "is this image a kind of this concept?" A photo of a beagle is a kind of animal, but "animal" is not a kind of beagle photo.

**The analogy.** Picture a flashlight held at each concept's position, pointing straight away from the origin. Generic concepts sit near the origin and carry wide floodlights; specific concepts sit far out and carry narrow spotlights. An image activates every concept whose beam it stands in, and the activation is how far inside the beam it stands, measured relative to that beam's width.

![Redrawn: generic concepts near the origin cast wide cones, specific ones farther out cast narrow cones nested inside, and an image activates every concept whose cone contains it](/imgs/blogs/hyperbolic-concept-bottleneck-models-1.webp)

**The mechanism, step 1: cone width from specificity.** Following earlier entailment-cone work, each concept gets a half-aperture that shrinks as its norm grows:

$$
\omega(c_i) = \sin^{-1}\!\left( \frac{2K}{\sqrt{c}\,\lVert \tilde{c}_i \rVert} \right)
$$

Here $\omega(c_i)$ is the half-angle of the cone at concept $c_i$, $K$ is a constant set to 0.04, and $c$ is the curvature. If the argument of the arcsine exceeds 1, the cone saturates at 90 degrees and covers a whole half-space. Appendix D picks $K$ so that this never happens for any concept that survives the norm filter: at the cutoff norm 0.27 the argument is 0.937, just below 1.

That one formula explains why the filter matters. Below a norm of about 0.253 (author-computed from the formula with $K$ of 0.04 and $c$ of 0.1), the cone is a half-space and the concept would activate on almost any image. Those are exactly the "object" and "entity" concepts the filter removes.

![Redrawn: cone half-aperture falls with concept norm, and the norm filter at 0.27 removes the near-origin concepts whose cones would cover nearly everything](/imgs/blogs/hyperbolic-concept-bottleneck-models-2.webp)

**Step 2: the exterior angle.** To test containment you need the angle, measured at the concept, between the concept's own axis (the direction pointing away from the origin) and the direction toward the image embedding $z$:

$$
\phi(z, c_i) = \cos^{-1}\!\left( \frac{z_0 + (c_i)_0 \, c \, \langle z, c_i \rangle_{\mathcal{L}}}{\lVert \tilde{c}_i \rVert \sqrt{\left(c \, \langle z, c_i \rangle_{\mathcal{L}}\right)^2 - 1}} \right)
$$

Here $z_0$ and $(c_i)_0$ are the time components; this is the standard exterior-angle formula from MERU and HyCoCLIP. Its meaning: $\phi$ is small when the image lies "downstream" of the concept along its axis, and large when the image is off to the side or back toward the origin.

**Step 3: margin of inclusion.** The activation is the leftover margin, normalized by the cone's own width and floored at zero:

$$
a_i = \max\!\left(0,\; \eta_{\text{img}} - \frac{\phi(z, c_i)}{\omega(c_i)}\right)
$$

The ratio $\phi / \omega$ is 0 when the image sits on the axis, 1 when it sits on the cone's edge, and greater than 1 outside. The strictness $\eta_{\text{img}}$ widens or narrows every cone by the same factor. Dividing by $\omega$ makes activations comparable across concepts: a score of 0.5 means "half a cone-width of margin left", whether the cone is a 70-degree floodlight or a 30-degree spotlight.

![Figure 2 from Uyterlinde, Mishra and Mettes (2026): (a) an image z activates concept c_i if its exterior angle falls inside the scaled half-aperture; (b) the strictness needed to capture true WordNet descendants grows linearly with the parent's norm](/imgs/blogs/hyperbolic-concept-bottleneck-models-fig2.webp)

**A worked micro-example.** Take a photo of a beagle and three concepts, with curvature 0.1, $K$ of 0.04 and strictness 1.4. All numbers below are author-computed from the paper's formulas with made-up but plausible angles.

| Concept | Norm | Half-aperture | Angle to image | Ratio | Activation |
| --- | --- | --- | --- | --- | --- |
| animal | 0.30 | 57.5° | 30° | 0.52 | 0.88 |
| dog | 0.40 | 39.2° | 40° | 1.02 | 0.38 |
| car | 0.35 | 46.3° | 70° | 1.51 | 0 |

Three things fall out. "Car" is not small, it is exactly zero, which is where the sparsity comes from. "Dog" is slightly outside its nominal cone (ratio above 1) but still active, because the strictness of 1.4 widens every cone by 40%. And the generic parent gets the higher score, because its wide cone leaves more margin.

![Redrawn: the activation table for one image, showing two positive margins and one hard zero](/imgs/blogs/hyperbolic-concept-bottleneck-models-3.webp)

**The classifier on top.** The activation vector feeds a sparse linear layer $g(a) = Wa + b$, trained with Elastic-Net (mixing weight 0.99, almost pure L1). Sweeping the regularization strength traces an accuracy-versus-sparsity curve, which is how every number in the results section is produced.

**How strictness is chosen.** The paper calibrates $\eta_{\text{img}}$ without image-level hierarchy labels. It takes WordNet hypernym pairs ("Persian cat" entails "cat") as positives and random pairs as negatives, computes the ratio $\phi / \omega$ for each, and picks the threshold that maximizes Youden's J (sensitivity plus specificity minus one). The optimum is 1.372 on CIFAR-100 and 1.538 on ImageNet, rounded to 1.4 and 1.5. On SUN397 and CUB this proxy "resulted in poor performance", so they fall back to a validation sweep (1.4 and 1.5).

**When it fails.** Two quiet consequences of $\eta_{\text{img}}$ above 1 are worth stating. First, the paper's line that a positive activation "implies geometric entailment" is only true for the widened cone, not the nominal one. Second, Appendix A.2 reveals that on MERU and CLIP backbones the method only works after inflating strictness to about twice the HyCoCLIP value, which, in the authors' own words, effectively reverts it to an angular-similarity model. The cone readout is only as good as the cone geometry the backbone learned.

## Technique 3: interventions that respect the hierarchy

**The problem.** In a flat bottleneck, zeroing "animal" leaves "dog" and "beagle" switched on. The user has to find and fix each descendant by hand, and the model ends up in a state no taxonomy would allow.

**The analogy.** Pruning a tree branch should take the twigs with it. You should not have to snip each leaf.

**The mechanism.** The same cone test, applied text to text, decides who is a descendant of whom. Concept $c_{\text{child}}$ counts as a descendant of $c_{\text{parent}}$ if it falls inside the parent's widened cone, and suppressing the parent sets all such descendants to zero:

$$
\phi(c_{\text{child}}, c_{\text{parent}}) \lt \eta_{\text{text}}\!\left(\lVert \tilde{c}_{\text{parent}} \rVert\right) \cdot \omega(c_{\text{parent}})
$$

Descendant sets are computed once from concept geometry, independent of any image; propagation is strictly top-down (suppressing a child never touches its parent); and edits act on $a$, never on the image embedding.

**The scaling law.** A fixed $\eta_{\text{text}}$ fails across depths, because hyperbolic volume explodes with distance: the deeper the parent, the larger the multiple of its nominal cone you need to cover its true children. The authors crawled WordNet from 15 mid-level roots across three depths, kept pairs where both norms exceed 0.27 and the parent is closer to the origin, and measured the strictness each pair needs. A linear fit gives:

$$
\eta_{\text{text}}\!\left(\lVert \tilde{c} \rVert\right) \approx 8.62 \cdot \left(\lVert \tilde{c} \rVert - 0.09\right)
$$

The correlation is 0.729. At the cutoff norm 0.27 that gives a strictness of about 1.55; at 0.35 it gives about 2.24 (both author-computed). Read plainly: nominal cones are too narrow to hold their WordNet children, and the deeper the parent, the more you must widen them. The fit covers parent norms from 0.27 to 0.35 only, so extrapolating it to very specific parents is not something the paper tests.

One small inconsistency: the main text says the law was derived "from 10k WordNet pairs", while Appendix C.2 reports 4,504 valid pairs after filtering. Both can be true (10k candidates, 4,504 kept), but only the appendix makes that clear.

**When it fails.** Propagation is only as rich as the hierarchy in the concept bank. On flat banks there is little to propagate, which the experiments confirm.

## Results

The headline metric is ANEC (accuracy at number of effective concepts): test accuracy when the sparse linear layer may use at most $K$ active concepts on average. Smaller budgets are what a human can actually read. All backbones in the main comparison are trained on the same 20M-pair GrIT dataset, so "LF-CBM on HyCoCLIP-20M" versus "HypCBM on HyCoCLIP-20M" isolates the readout, and "LF-CBM on CLIP-20M" isolates the geometry.

![Table 2 from Uyterlinde, Mishra and Mettes (2026): accuracy at concept budgets of 5 to 100, peak accuracy and a linear-probe reference, on CIFAR-100, SUN397 and ImageNet](/imgs/blogs/hyperbolic-concept-bottleneck-models-fig3.webp)

The low-budget columns tell the story most clearly.

| Dataset (concepts) | Budget | LF-CBM, HyCoCLIP-20M | LF-CBM, CLIP-20M | HypCBM, HyCoCLIP-20M | Ref: LF-CBM, CLIP-400M |
| --- | --- | --- | --- | --- | --- |
| CIFAR-100 (613) | 10 | 34.6 | 48.9 | **54.4** | 58.0 |
| SUN397 (1,935) | 10 | 44.2 | 53.4 | **58.3** | 48.0 |
| SUN397 (1,935) | 20 | 50.4 | 61.3 | **65.7** | 58.8 |
| ImageNet (2,950) | 10 | 15.5 | 15.3 | **34.6** | 34.0 |
| ImageNet (2,950) | 20 | 26.0 | 30.7 | **44.2** | 51.8 |

![Redrawn: at a budget of 10 concepts, reading the same hyperbolic backbone through cones instead of cosine lifts accuracy on all three datasets](/imgs/blogs/hyperbolic-concept-bottleneck-models-4.webp)

Four findings hold up:

- **The readout matters more than the backbone.** On the identical HyCoCLIP backbone, cosine scoring is often worse than plain CLIP-20M (CIFAR-100 at 5 concepts: 25.6 vs 39.7). The hyperbolic model only pays off when it is read with cones.
- **The gap is widest when the budget is tight.** At 10 concepts on ImageNet, HypCBM more than doubles both 20M baselines.
- **It is not just sparsity.** Appendix A.3 forces LF-CBM to keep only its top-K activations; that hurts it (CIFAR-100 at 5: 39.7 to 25.0), so HypCBM's win is not an artifact of being sparse.
- **Data efficiency.** With 1% of CIFAR-100 for the linear layer, ANEC-20 is 43.4 ± 0.6 for HypCBM versus 30.2 ± 1.7 for LF-CBM over three seeds.

**Hierarchical consistency.** The paper defines consistency as one minus the fraction of active children whose parent is inactive, over WordNet-validated parent-child pairs (1,503 on SUN397, 829 on ImageNet):

$$
\text{Consistency} = 1 - \frac{\sum \mathbb{1}\left[a_{\text{child}} = 1 \wedge a_{\text{parent}} = 0\right]}{\sum \mathbb{1}\left[a_{\text{child}} = 1\right]}
$$

At the strictest setting the baseline collapses to 0.08 on SUN397 while HypCBM holds 0.17; on ImageNet it is 0.16 versus 0.33. The cleaner ablation is Table 9: on the same HyCoCLIP backbone, cosine gives 0.44 and cones give 0.84 at strictness 1.5. Against CLIP-RE, a Euclidean model trained with an entailment-aware objective on 400M pairs, HypCBM wins only at the strictest budget (0.17 vs 0.14 on SUN397, 0.33 vs 0.20 on ImageNet) and loses at looser ones on ImageNet (0.75 vs 0.82 at 1.5).

**Interventions.** In a simulated correction on misclassified images, suppressing the top-contributing ground-truth-absent concept flips 19% more samples to the correct class with HypCBM than with LF-CBM. Propagation depth tracks how hierarchical the bank is: one top-contributing intervention prunes a branch on 83% of SUN397 images and 91% of ImageNet images (median 3 and 4 concepts removed), versus mostly single leaves on CIFAR-100 (60%, median 1). Random suppression of the same number of concepts barely moves confidence, which rules out "fewer concepts, lower confidence" as the explanation.

![Figure 4 from Uyterlinde, Mishra and Mettes (2026): (a) confidence in the wrong class decays faster under HypCBM interventions; (b) on CIFAR100-C, HypCBM keeps higher accuracy and higher concept stability across corruption types](/imgs/blogs/hyperbolic-concept-bottleneck-models-fig4.webp)

A telling control: bolting WordNet-derived propagation onto LF-CBM gives nothing, because only 101 of 613 CIFAR-100 concepts and 618 of 1,935 SUN397 concepts appear in WordNet at all, and none of the top-contributing ones have valid WordNet children. The cone geometry finds parent-child links ("electrical equipment" over "circuit breaker") that a hand-built taxonomy never lists.

![Figure 14 from Uyterlinde, Mishra and Mettes (2026): suppressing "electrical equipment" on a misclassified locker room also suppresses "circuit breaker" and "technical equipment"; only with propagation does the prediction flip to the correct class](/imgs/blogs/hyperbolic-concept-bottleneck-models-fig5.webp)

**Robustness and explanation stability.** On CIFAR100-C (15 corruption types), the paper introduces concept stability as the Jaccard overlap between active-concept sets on the clean and corrupted image:

$$
J(S_{\text{clean}}, S_{\text{corr}}) = \frac{\lvert S_{\text{clean}} \cap S_{\text{corr}} \rvert}{\lvert S_{\text{clean}} \cup S_{\text{corr}} \rvert}
$$

HypCBM averages about 0.3 higher Jaccard than LF-CBM and wins accuracy on 13 of 15 corruptions. Because Jaccard requires binarizing LF-CBM, they also report a threshold-free check: centered cosine between clean and corrupted activation vectors, 0.866 versus 0.606, with HypCBM ahead on all 15 corruptions at severity 3.

**What is load-bearing and may not transfer.** Everything rests on HyCoCLIP radially ordering concept text by specificity: on MERU-20M, SUN397 accuracy at 10 concepts falls from 58.3 to 28.3 (Table 6). The cone constant and norm cutoff were also fit to HyCoCLIP's norm distribution, which Appendix D shows has a large modality gap (text norms far below image norms).

## Critique

**What is strong.** The contribution is a readout, not a model, and the paper isolates it well: same backbone, concept bank and classifier, only the scoring changes. The sparsity-matched, random-intervention and WordNet-propagation controls and the threshold-free stability metric each close an obvious loophole. It costs nothing at training time.

**What is weaker than the prose suggests.**

- *"Compensates for scale" is selective.* HypCBM beats CLIP-400M at 20 concepts on SUN397 (65.7 vs 58.8) and CIFAR-100 at 5 (44.3 vs 28.0), but loses on ImageNet at 20 (44.2 vs 51.8), CIFAR-100 at 10 and 20, and on peak accuracy on SUN397 (72.3 vs 79.0) and ImageNet (58.1 vs 73.8). It is fair to say it closes much of the gap at small budgets, not that it replaces scale.
- *"Consistently higher peak" is thin on SUN397.* The peak margin over cosine on the same backbone is 72.3 versus 72.1, i.e. 0.2 points from a single run.
- *Single runs.* Main results come from one run because the solver takes up to five hours per operating point on ImageNet. The three-seed check is on CIFAR-100 only (standard deviation under 0.15 points at ANEC-20).
- *Calibration is not uniform.* The WordNet Youden procedure for strictness works on two datasets and is replaced by a validation sweep on the other two, which weakens the "no extra supervision" framing slightly.
- *The consistency metric reuses the strictness knob as its budget axis*, so "consistency at strictness 1.2" mixes how strict the cones are with how many concepts fire, even with sparsity matching on the baseline.
- *Fine-grained data is a known weak spot.* On CUB with 312 expert attributes, HypCBM wins at tiny budgets (13.5 vs 6.2 at 5 concepts against CLIP-400M) but loses peak accuracy badly (45.3 vs 55.0); the authors acknowledge that attributes like "spotted wing" have no parent-child structure to exploit.

**Missing ablations.** A per-concept aperture instead of the fixed $K$, the scaling law outside the 0.27 to 0.35 band, a human study of intervention burden (listed as future work), and a split of intervention flips into propagation versus the steeper confidence response of cone activations.

**What would change my mind.** If a Euclidean model with an asymmetric readout, for example a learned order-embedding score on CLIP-RE features, matched HypCBM's low-budget accuracy and consistency, the credit would belong to asymmetry rather than to hyperbolic geometry. Conversely, if a second strong hyperbolic VLM (not HyCoCLIP) reproduced the ImageNet 10-concept jump without retuning $K$ and $\tau$, I would treat cone readouts as a general recipe rather than a HyCoCLIP-specific trick.

## How it fits with the rest of the geometry thread

The lesson generalizes: the right readout depends on the shape of the space. Cosine is the native question for a sphere, as [vectors, dot products and the geometry of embeddings](/blog/machine-learning/mathematics/vectors-dot-products-and-the-geometry-of-embeddings) shows for CLIP; containment is the native question for an entailment-trained hyperbolic space. The modality gap that forced text-side tuning here is dissected in [cross-modal redundancy and the geometry of vision-language embeddings](/blog/paper-reading/ai-interpretability/cross-modal-redundancy-and-the-geometry-of-visionlanguage-embeddings), and [metric similarity analysis](/blog/paper-reading/ai-interpretability/geometry-aware-similarity-metrics-for-neural-representations-on-riemannian-and-s) argues the general case for intrinsic geometry over flat distances.

## References

- Uyterlinde, D., Mishra, S. S., and Mettes, P. *Hyperbolic Concept Bottleneck Models.* NeurIPS 2026. arXiv: [https://arxiv.org/abs/2605.06440](https://arxiv.org/abs/2605.06440) (v3 used for this post). Venue page: [https://neurips.cc/virtual/2026/poster/151003](https://neurips.cc/virtual/2026/poster/151003).
- Pal, A., et al. *Compositional Entailment Learning for Hyperbolic Vision-Language Models (HyCoCLIP).* ICLR 2025.
- Desai, K., et al. *Hyperbolic Image-Text Representations (MERU).* ICML 2023.
- Ganea, O., Bécigneul, G., and Hofmann, T. *Hyperbolic Entailment Cones for Learning Hierarchical Embeddings.* ICML 2018.
- Oikarinen, T., et al. *Label-Free Concept Bottleneck Models.* ICLR 2023.
- Koh, P. W., et al. *Concept Bottleneck Models.* ICML 2020.
