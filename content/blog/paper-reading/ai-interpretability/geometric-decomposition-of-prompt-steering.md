---
title: "Geometric Decomposition of Prompt Steering: Is a Prompt Just an Affine Map on the Hidden State?"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "How Cheng and Kriegeskorte fit five nested maps (translation, Procrustes rotation, axis scaling, affine, MLP) between hidden states of the same stimuli under two prompts, and what a single-layer patch reveals about which part of a prompt's effect actually drives behavior."
tags: ["paper-reading", "interpretability", "representation-manifolds", "activation-steering", "procrustes", "representational-similarity-analysis", "prompting", "vision-language-models", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Decomposing how prompting steers behavior"
  authors: "Fan L. Cheng, Nikolaus Kriegeskorte"
  venue: "NeurIPS 2026 (poster; read from arXiv 2606.03093v1)"
  url: "https://arxiv.org/abs/2606.03093"
---

> [!tldr]
> - **Claim.** When you swap one instruction for another ("Are there people?" to "How many people?"), the change in a model's hidden states for the same inputs is mostly a **shape-preserving map**: a shift of the whole cloud, plus a rotation and uniform rescale. A full affine map captures almost everything that is left.
> - **Why it matters.** Steering vectors, rotation steering and affine edits are usually engineered. This paper estimates the operator from natural prompting itself and asks which operator class is enough, giving a measurement framework for "what is a prompt doing inside the network".
> - **Most surprising result.** The tiers that explain the most variance are not the ones that matter most for behavior. Translation and rotation leave the stimulus-to-stimulus distance structure untouched by construction, so they cannot recover the target task geometry at all; the **affine** tier is the first to nearly recover it, and an MLP adds little beyond that.
> - **Where it is thin.** One token position, one layer patched at a time, about 1,000 to 1,900 stimuli fitting maps in 2,560 to 4,096 dimensions, and behavioral gains that, read off the paper's own plot, sit inside a narrow band of a few points.

A prompt is the cheapest steering tool we have. You change a sentence, the model changes what it pays attention to, and no weights move. Activation steering promises the same control from the inside: add a vector, rotate a subspace, apply a learned linear map. The obvious question that connects the two is rarely asked directly. If prompting is itself a kind of activation-space operation, **what kind** is it?

Fan Cheng and Nikolaus Kriegeskorte (Columbia) answer it with a tool borrowed from the shape-analysis literature. They run a fixed set of stimuli under two prompts, collect the hidden states, and fit a ladder of increasingly expressive maps from one cloud to the other. Each rung buys one more kind of geometric freedom, and the extra variance it explains is that freedom's share of the prompt effect. Then they patch the fitted map back into the network to see whether it changes behavior.

A note on the source: my backlog listed this as "Geometric decomposition of prompt steering", but the venue page and arXiv both title it "Decomposing how prompting steers behavior". I read arXiv v1 (2 June 2026); numbers come from it unless labelled author-computed.

## The question, drawn

![Figure 1 from Cheng and Kriegeskorte (2026): (a) the same stimuli under prompt A and prompt B produce two layer-l manifolds, and the paper asks what map f takes one to the other; (b) normalised prompt-induced change grows with depth across six models](/imgs/blogs/geometric-decomposition-of-prompt-steering-fig1.webp)

Panel (a) is the setup. A stimulus set $\mathcal{S}$ (stories, images, sentences with numbers) is presented once under prompt A and once under prompt B. At one layer $\ell$ you read the hidden state at the **final input-prompt token**, the position where the model is about to commit to an answer. That gives two point clouds, $\mathcal{M}^A$ (green) and $\mathcal{M}^B$ (purple), with a one-to-one pairing between them because each stimulus appears in both.

Formally, each prompt $p$ defines a feature map from stimuli to $D$-dimensional hidden states:

$$
\Phi_p : \mathcal{S} \to \mathbb{R}^D, \qquad s \mapsto h_p(s), \qquad \mathcal{M}^p := \Phi_p(\mathcal{S}).
$$

Stack the $N$ stimuli as rows and you get two matrices $X^A, X^B \in \mathbb{R}^{N \times D}$, where row $i$ is $\Phi_A(s_i)^\top$ or $\Phi_B(s_i)^\top$. The question is whether some map $f$ satisfies $f \circ \Phi_A \approx \Phi_B$ on held-out stimuli, how complex $f$ has to be, and whether it is **global**: one set of parameters for every stimulus, rather than an input-conditioned rule.

Panel (b) is the first empirical result. The normalised change $\lVert X^B - X^A \rVert_F^2 / \lVert X^A \rVert_F^2$ is tiny in early layers, on the order of ${10}^{-4}$ to ${10}^{-2}$, and grows nearly monotonically to ${10}^{-1}$ to ${10}^{0}$ at the top. The shape is consistent across all six models and both modalities. So the prompt's effect on the representation of the content following it is a late-layer phenomenon, which is where we should expect the interesting geometry.

## The setup in one table

| Item | Language side | Vision-language side |
| --- | --- | --- |
| Models | OPT-2.7B (base), Llama-3-8B-Instruct, Qwen3-8B | BLIP-2 (OPT-2.7B backbone), LLaVA-OneVision-7B, Qwen3-VL-8B |
| Datasets (N) | EmotionalStory (1,920), WritingStyle (1,440), Number (1,247) | EmoSet (1,600), StyleTransfer (1,920), COCO subset (1,000) |
| Structure | each dataset is a two-attribute factorial, e.g. 8 emotions by 8 topics by 30 stories | e.g. 7 styles by 4 scenes, or people detection vs count |
| Read-out site | residual stream, last input-prompt token, every block | same |
| Validation | stratified five-fold cross-validation across stimuli | same |

Prompts come at three levels: **open** ("What emotion does this text express?"), **specific** yes/no ("Does this text express joy?") and **irrelevant** ("What is the capital of France?"). Pairing them gives six groups: G1 to G4 vary cross- vs within-attribute and open vs specific, and G5 and G6 start from an irrelevant prompt. Irrelevant-source groups produce the largest raw activation change, and G4 (two yes/no questions about the same attribute) the smallest.

## Technique 1: Prompting reshapes geometry toward the task

**The problem.** Before decomposing a change, you need evidence that the change carries the target task's structure, not just noise in a new direction.

**The analogy.** Sort a stack of photos once by "is anyone in it" and once by "how many people". Same photos, different arrangement on the table. The question is whether the model's arrangement under prompt B looks like a count-sorted table.

**The mechanism.** Two diagnostics. A **representational dissimilarity matrix** (RDM) lists the distance between every pair of stimulus representations. You compare it, by Spearman correlation, with a target RDM built from the prompt-B labels (for counting, the numeric gap between counts). The **silhouette score** asks whether stimuli sharing a target label form tight, separated clusters:

$$
s_i = \frac{b_i - a_i}{\max(a_i, b_i)},
$$

where $a_i$ is the mean distance from stimulus $i$ to others with its label and $b_i$ the mean distance to the nearest other label's members. A score near 1 means clean clusters; near 0 means the labels overlap.

**The result.** For LLaVA-OneVision-7B on 1,000 COCO images at layer 27, the prompt-B RDM shows the count-graded ordinal block structure of the target, while the prompt-A RDM does not. Pooled over models and datasets, alignment with each prompt's target grows with depth and separates prompt B from prompt A in the top layers. Prompts move the cloud toward the instructed structure. That licenses the next step: decomposing how.

## Technique 2: The nested ladder of maps

**The problem.** "The prompt changed the representation" is a scalar statement. We want to know which geometric operation does the changing.

**The analogy.** You are aligning two transparencies of the same constellation. First you slide one over the other. Then you allow yourself to rotate and zoom. Then to stretch along the axes you just found. Then to shear. Finally, to bend the sheet. How much each move improves the overlap tells you what kind of distortion separates the two drawings.

**The mechanism.** Five strictly nested hypothesis classes on row vectors $x \in \mathbb{R}^{1 \times D}$, with intercepts $a, b \in \mathbb{R}^D$:

$$
\begin{aligned}
\mathcal{F}_T &: \; f(x) = x + b \\
\mathcal{F}_{O_u} &: \; f(x) = b + c\,(x - a)\,Q, \quad Q \in O(D),\ c > 0 \\
\mathcal{F}_{O_a} &: \; f(x) = b + (x - a)\,Q\,\mathrm{diag}(d_1, \dots, d_D) \\
\mathcal{F}_L &: \; f(x) = b + (x - a)\,M, \quad M \in \mathbb{R}^{D \times D} \\
\mathcal{F}_N &: \; f(x) = b + g_\theta(x - a)
\end{aligned}
$$

$O(D)$ is the orthogonal group (rotations and reflections), $c$ a single scale, $\mathrm{diag}(\cdot)$ a per-axis gain in the rotated basis, $M$ any linear map (it can mix dimensions, which is what shearing means here), and $g_\theta$ a one-hidden-layer MLP. The chain $\mathcal{F}_T \subset \mathcal{F}_{O_u} \subset \mathcal{F}_{O_a} \subset \mathcal{F}_L \subset \mathcal{F}_N$ holds because each class contains the previous one as a special case: $\mathcal{F}_{O_u}$ reduces to translation at $c = 1$, $Q = I$, and so on.

![Toy example, author-computed: four stimuli, one target cloud, and the best fit at each tier; residual lines shrink as each tier adds one geometric freedom](/imgs/blogs/geometric-decomposition-of-prompt-steering-1.webp)

**The math of fitting.** Every tier minimises the same squared Frobenius error after centring each prompt's matrix by its training-fold mean, $\tilde X^A = X^A - \mu^A$ and $\tilde X^B = X^B - \mu^B$:

$$
\hat f_k = \arg\min_{f \in \mathcal{F}_k} \lVert X^B - f(X^A) \rVert_F^2 .
$$

The solutions are classical. Translation is the mean shift $\hat b = \mu^B - \mu^A$. The rigid tier is orthogonal Procrustes: form the cross-covariance and take its SVD,

$$
C = \tilde X^{A\top} \tilde X^B = U \Sigma V^\top, \qquad \hat Q = U V^\top, \qquad \hat c = \frac{\mathrm{tr}(\Sigma)}{\lVert \tilde X^A \rVert_F^2}.
$$

The axis-scaled tier keeps $\hat Q$, forms $Z = \tilde X^A \hat Q$, and fits each gain by one-dimensional least squares, $\hat d_j = \langle Z_{:,j}, \tilde X^B_{:,j} \rangle / \lVert Z_{:,j} \rVert^2$. The affine tier is ridge regression with $\lambda = 1$, $\hat M = (\tilde X^{A\top} \tilde X^A + \lambda I)^{-1} \tilde X^{A\top} \tilde X^B$. The MLP has 512 GELU hidden units, trained for 200 epochs with AdamW (learning rate ${10}^{-3}$, weight decay ${10}^{-3}$). The paper notes that its nonlinear contribution should be read as a **lower bound** on what an arbitrary nonlinear map could explain.

**The score.** On held-out stimuli, define $\mathrm{RSS}_k = \lVert X^B - \hat f_k(X^A) \rVert_F^2$ and the no-transform baseline $\mathrm{RSS}_0 = \lVert X^B - X^A \rVert_F^2$. Then

$$
R_k^2 = \frac{\mathrm{RSS}_0 - \mathrm{RSS}_k}{\mathrm{RSS}_0}, \qquad \Delta R_k^2 = R_k^2 - R_{k-1}^2, \qquad \sum_k \Delta R_k^2 + \frac{\mathrm{RSS}_N}{\mathrm{RSS}_0} = 1 .
$$

Each $\Delta R_k^2$ is the unique share of the tier. Under cross-validation an increment can be negative when a richer class overfits and generalises worse.

**A worked micro-example.** The toy figure above uses four stimuli in two dimensions. Under prompt A they sit at $(2, 0)$, $(0, 1)$, $(-2, 0)$, $(0, -1)$. I built prompt B's cloud by rotating 20 degrees, applying a shear, and shifting by $(3, 1.5)$, so the B points are $(5.5, 2.18)$, $(3.5, 2.44)$, $(0.5, 0.82)$, $(2.5, 0.56)$. Fitting the ladder in-sample (author-computed, no cross-validation):

| Tier | Fitted parameter | Cumulative $R^2$ | $\Delta R^2$ |
| --- | --- | --- | --- |
| Translation | $b = (3, 1.5)$ | 0.959 | 0.959 |
| Rigid, uniform scale | rotate about 8 degrees, $c = 1.20$ | 0.973 | 0.014 |
| Rigid, axis scale | $d = (1.24, 1.06)$ | 0.974 | 0.001 |
| Affine | full ${2 \times 2}$ matrix | 1.000 | 0.026 |

Notice two things. The translation tier eats almost everything because the baseline $\mathrm{RSS}_0$ is uncentred: the whole mean shift between clouds is credited to the first rung. And the Procrustes rotation is not the 20 degrees I put in, because the shear is tangled with it; Procrustes finds the best rigid compromise, and the affine tier picks up the mixing. Both effects reappear at scale.

![Toy example, author-computed: incremental R squared per tier, with a zoomed panel for the four small increments; translation dominates, affine is second](/imgs/blogs/geometric-decomposition-of-prompt-steering-2.webp)

**When it fails.** A nested decomposition is order-dependent. Put affine before Procrustes and the rotation's share would vanish into the affine increment. The ordering here is principled (simplest group first), but "unique contribution" means unique **given this order**, not an intrinsic property of the prompt.

## What the ladder finds

![Figure 3 from Cheng and Kriegeskorte (2026): top, the extra freedom each tier adds (translation, rotation with uniform scaling, axis-wise scaling, shearing, warping); middle and bottom, incremental R squared by normalised depth for LLMs and VLMs](/imgs/blogs/geometric-decomposition-of-prompt-steering-fig2.webp)

The headline pattern is robust across models and datasets.

- **Translation carries the largest share.** It dominates in early layers and stays substantial throughout. Reading the middle row of the figure, translation's $\Delta R^2$ for Llama-3 and Qwen3 sits roughly between 0.6 and 0.9 (my reading of the plot, not a reported number).
- **Higher tiers grow with depth.** The rigid, affine and nonlinear increments are small and concentrated in mid-to-deep layers, peaking near the top.
- **A stable ordering.** Pooled per prompt-pair group, the paper reports $\mathcal{F}_T > \mathcal{F}_L > \mathcal{F}_{O_u} > \mathcal{F}_{O_a} \approx \mathcal{F}_N$, the same ordering my toy produced. Note the axis scales on the figure: the axis-scaled and nonlinear increments live below 0.03 and 0.06.
- **Specific prompts need more rotation.** Pairs of yes/no prompts lean more on rotation, reflection and affine mixing, whether they cross attributes or not.

The paper calls model differences "routing strategies". **OPT-2.7B** relies less on translation early and more on rotation and affine mixing (prompts as distributed perturbations); **Llama-3 and Qwen3** look like a low-dimensional "instruction code" added on top. **BLIP-2** leans on translation into late layers, speculatively because its Q-Former acts like a persistent steering vector. One confound worth naming that the paper does not stress: OPT-2.7B is the only base (non-instruction-tuned) LLM, prompted with a plain QA template, so "OPT routes differently" and "base models route differently" are not separable here.

The appendix adds two generalisation checks. Maps fit with paraphrases of prompt B, then scored against the canonical prompt-B states, track the canonical curve closely for Llama-3 on EmotionalStory except in the earliest layers, and approach it mainly in deeper layers for LLaVA-OneVision on StyleTransfer. Maps transferred across datasets of the same modality keep substantial explanatory power, but the tier split shifts: from EmotionalStory to WritingStyle, translation drops in deep layers and the loss moves to affine and the residual.

## Technique 3: Alignment dimensionality

**The problem.** A rotation in 4,096 dimensions can be nearly trivial or touch hundreds of directions. $\Delta R^2_{O_u}$ alone does not tell you which.

**The mechanism.** The Procrustes solution comes from the SVD of the cross-covariance $C = \tilde X^{A\top}\tilde X^B$. Its singular values $\sigma_1 \ge \sigma_2 \ge \dots$ say how strongly each paired direction co-varies across the two prompts. The paper counts how many exceed a threshold:

$$
D_{\text{align}} = \#\{\, i : \sigma_i > 0.01\,\sigma_{\max} \,\}.
$$

A large count means the alignment is spread across many directions; a small one means a few dominant axes carry it. An appendix repeats the analysis at ${0.1}\,\sigma_{\max}$ with the same qualitative pattern.

![Illustrative spectra, not paper data: sorted normalised singular values of the cross-covariance on a log axis, with the 0.01 sigma max threshold marking where a distributed and a concentrated spectrum cross](/imgs/blogs/geometric-decomposition-of-prompt-steering-3.webp)

**The findings.** EmotionalStory (topic to emotion) repeatedly shows higher alignment dimensionality than WritingStyle or Number, even when its rotation increment is small. Llama-3-8B-Instruct tends to have the smallest dimensionality of the three LLMs, meaning its alignment concentrates in fewer directions. OPT shows larger and more dataset-dependent rotation increments, with much more rotation for cross-attribute open pairs in WritingStyle.

**When it fails.** The spectrum's tail, estimated from about 1,500 samples in thousands of dimensions, is partly noise, and with $N$ below $D$ the rank of $C$ is capped by $N$. Cross-dataset comparisons with different $N$ deserve that caveat.

## Technique 4: The causal patch

**The problem.** Explained variance is correlational. A tier could explain variance in directions the rest of the network ignores.

**The mechanism.** Run stimulus $s_i$ under prompt A. At layer $\ell$, at the final input token only, replace the hidden state by $\hat f_k(\Phi_A(s_i))$ and let the forward pass continue, decoding greedily for up to 50 tokens. As a no-fit reference, patch in the held-out true prompt-B state $\Phi_B(s_i)$ instead. That oracle is not the same as running prompt B end to end: prompt A's tokens, attention up to $\ell$ and everything at other positions stay prompt A's. It is the ceiling for any single-layer, single-token replacement.

![Causal intervention protocol: run prompt A to layer l, replace the last-token hidden state with the fitted map's output or the oracle prompt-B state, continue, and score both geometry and behavior](/imgs/blogs/geometric-decomposition-of-prompt-steering-4.webp)

Two scores come out. **Geometry**: RDM correlation and silhouette of the patched cloud against prompt B's target structure. **Behavior**: a keyword evaluator checks each output for **relevance** (does it address the target attribute at all, say any count or any style word) and **accuracy** (is it the correct label for this stimulus). The causal analysis focuses on open prompt-B groups (G1 and G5) to avoid yes-bias in evaluation.

**A property worth stating explicitly.** Translation and rigid-plus-uniform-scale maps cannot change an RDM's rank order. Translation preserves every pairwise distance; rotation preserves them; a uniform scale multiplies all of them by the same $c$, so Spearman correlation and silhouette are unchanged. These two tiers are therefore absent from the geometry panel of the next figure. Whatever variance they explain, they cannot move the cloud toward the target's **internal** structure.

![Figure 5 from Cheng and Kriegeskorte (2026): (a) RDM correlation and silhouette of the patched representations by layer; (b) relevance and accuracy of the patched outputs on prompt B's task](/imgs/blogs/geometric-decomposition-of-prompt-steering-fig3.webp)

**The results.**

| Tier | Geometry recovery | Behavior recovery |
| --- | --- | --- |
| Translation | none possible (distances preserved) | already shifts outputs toward the target task |
| Rigid, uniform scale | none possible | further gains |
| Rigid, axis scale | improves, clearly below affine | further gains |
| Affine | first tier to nearly recover target geometry | larger gain |
| Nonlinear | strongest, small margin over affine | closest to the oracle |

The paper's summary: the gap from axis-scaled to affine is larger than the gap from affine to nonlinear, so **cross-dimensional linear mixing** is the key ingredient for reorganising toward the target structure. On the absolute scale, though, read the axes. In panel (b) relevance stays near 0.25 across most of the depth and climbs to about 0.40 only in the final layers, and accuracy moves inside a band of roughly 0.22 to 0.27 (my reading of the plot). The tier ordering is real; the dynamic range is narrow.

## What the outputs look like

The qualitative tables in the appendix are the most instructive part of the paper, because they show *how* each tier changes behavior, not only how much.

![The paper's Table 8, recoloured: LLaVA-OneVision-7B on COCO at layer 22, prompt A "capital of France" patched toward "how many people"; translation answers "two" for every image, rigid and higher tiers produce image-dependent counts](/imgs/blogs/geometric-decomposition-of-prompt-steering-5.webp)

The source prompt is "What is the capital of France?" and the target "How many people are in this image?". Unpatched, LLaVA-OneVision answers "Paris" for every image. With the translation patch at layer 22 it answers **"two" for all seven images shown**, including ones whose true count is zero, five or four. That is the cleanest possible picture of what a global mean shift does: it switches the task (the output is now a count, so relevance goes up) but carries no stimulus-specific information (the count is constant, so accuracy barely moves). From the rigid tier upward the answers become image-dependent and mostly match the oracle: counting cells myself, translation matches the oracle on 1 of 7 images, the rigid and affine tiers on 5 of 7, and the MLP on 6 of 7 (author-counted from seven rows, so a picture, not a statistic).

The detection-to-count pair tells the same story from a different angle. For Qwen3-VL at layer 27, translation, and often the rigid tiers, keep the detection framing ("Based on the image provided, yes, there are people in this image"), while affine and nonlinear patches produce "There are four people in this image", matching the oracle. For LLaVA-OneVision at layer 22 even translation already produces counts on that pair, plausibly because the prompt-A state already encodes the image and only the readout needs redirecting (my interpretation).

This is the bridge to steering. A steering vector is a translation-tier operator: good at **switching which task the model performs**, poor at **making the answer depend on the input**, which needs the internal geometry to change.

## Critique

**What is strong.**

- A clean instrument: closed-form, cross-validated estimators that map onto existing steering families.
- Pairing variance with a causal patch is what exposes that the high-variance tiers are geometrically inert.
- Six models, two modalities and six factorial datasets make the tier ordering hard to dismiss as a quirk.

**What is weak or under-argued.**

- **The baseline flatters translation.** $\mathrm{RSS}_0$ is uncentred, while every estimator is centred. All of the mean difference between the clouds goes to the first rung. Transformer hidden states are known to have large shared mean components, so "translation explains the most variance" is partly a statement about where the means are. Reporting the decomposition of the centred residual as well would separate "the prompt shifts the mean" from "the prompt reshapes the cloud".
- **Sample size against dimension.** With $N$ between 1,000 and 1,920 and five-fold splits, each map is fit on roughly 800 to 1,550 stimuli, while $D$ is 2,560 for OPT and 4,096 for the 8B models (standard hidden sizes, my note). A full $D \times D$ affine map is underdetermined there and survives only through ridge $\lambda = 1$, and a 512-unit MLP trained on that many rows is weak. "Nonlinear adds little" may be a statement about the estimator. The paper acknowledges the lower-bound reading; the conclusion leans on it harder than the setup allows.
- **Conclusion and results pull in different directions.** The conclusion says the operational consequences of prompting are concentrated in "the rotation, and the small nonlinear part", and that a nonlinear transform did not explain geometry or behavior substantially better. The results section says rotation cannot change the RDM by construction, that affine is the decisive step, and that the nonlinear map gives the strongest recovery. The most defensible reading of the paper's own evidence is: translation switches the task, affine mixing reorganises the geometry, and the MLP's extra is small.
- **One token, one layer.** The patch touches only the last input token at one layer, so even the oracle ceiling is low and behavior gains are compressed into a few points. The limitations section says so; it also means the behavior evidence is weaker than the geometry evidence.

**Missing ablation.** Standalone $R^2$ per class (to expose order dependence), and a multi-token patch to test whether the affine advantage holds when the oracle ceiling rises.

**What would change my mind.** If, on the centred residual with the mean shift removed, the rigid tier still explained more than the affine tier, I would accept the "shape-preserving" headline at face value. Conversely, if a higher-capacity nonlinear map with more data (say 10,000 stimuli per dataset) beat the affine tier on held-out geometry by a margin comparable to the axis-to-affine gap, the "prompts are affine" conclusion would not survive.

## How this fits with other work on the site

This paper suggests a prompt's effect is mostly linear, in the spirit of the [linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis), but that one direction is not enough for input-dependent behavior. Compare [linear representations changing over a conversation](/blog/paper-reading/ai-interpretability/linear-representations-in-language-models-can-change-dramatically-over-a-conversation), [multi-attribute steering](/blog/paper-reading/ai-interpretability/multi-attribute-steering-of-language-models-via-targeted-intervention), and [geometry markers as diagnostics](/blog/paper-reading/ai-interpretability/diagnosing-generalization-failures-from-representational-geometry-markers).

The practical takeaway: a translation-tier intervention switches the task and not much else. If the answer must depend on the input, fit something that mixes dimensions, estimated from paired activations under the prompts you want to imitate.

## References

- Fan L. Cheng and Nikolaus Kriegeskorte. *Decomposing how prompting steers behavior.* NeurIPS 2026 (poster). arXiv:2606.03093v1, 2026. [https://arxiv.org/abs/2606.03093](https://arxiv.org/abs/2606.03093)
- NeurIPS 2026 poster page: [https://neurips.cc/virtual/2026/poster/153074](https://neurips.cc/virtual/2026/poster/153074)
- J. C. Gower. *Generalized Procrustes analysis.* Psychometrika, 1975.
- Alex H. Williams, Erin Kunz, Simon Kornblith, Scott Linderman. *Generalized shape metrics on neural representations.* NeurIPS 2021.
- Nikolaus Kriegeskorte, Marieke Mur, Peter Bandettini. *Representational similarity analysis: connecting the branches of systems neuroscience.* Frontiers in Systems Neuroscience, 2008.
