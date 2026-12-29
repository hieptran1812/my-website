---
title: "When Backdoors Go Beyond Triggers: How a Poisoned Text Encoder Quietly Breaks Benign Prompts"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "A close reading of the ACL 2026 Findings paper on trigger-free semantic drift: why encoder-side backdoors in text-to-image models corrupt benign prompts near the attacker's target, how a Jacobian view explains it as a low-rank local deformation, what the SEMAD audit measures, and why trigger removal can make the damage worse."
tags: ["paper-reading", "ai-safety", "backdoors", "data-poisoning", "text-to-image", "diffusion-models", "representation-geometry", "semantic-drift", "semad", "acl-2026-findings"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "When Backdoors Go Beyond Triggers: Semantic Drift in Diffusion Models Under Encoder Attacks"
  authors: "Shenyang Chen, Liuwan Zhu"
  venue: "Findings of ACL 2026"
  url: "https://aclanthology.org/2026.findings-acl.1421/"
---

> [!tldr]
> - **Claim.** A backdoor planted in the text encoder of a text-to-image model does not stay behind its trigger. Benign prompts that sit near the attacker's target concept in embedding space are corrupted too, with no trigger present, and the standard metrics (attack success rate, global CLIP score) cannot see it.
> - **Mechanism.** The authors model the backdoor as a *target-centered local deformation*: the target anchor barely moves, but the Jacobian of the drift around it is amplified and concentrated in a few directions, so nearby prompts are dragged coherently along those directions.
> - **Most surprising result.** Applying a trigger-removal edit (ReFACT) weakens the trigger pathway, yet the mean CLIP alignment loss on benign black-and-white prompts gets about four times worse, from $-0.0059$ to $-0.0253$.
> - **Where it is thin.** The mean effects are small in absolute terms, the headline "33.4% drop" is a worst-case tail value rather than an average, the object-concept result is statistically null, and the Jacobian story is supported by distribution shifts rather than by a computed Jacobian.

The usual way to grade a backdoor in a generative model is binary at heart. Put the trigger in the prompt, see whether the attacker's output appears, and separately check that clean prompts still produce good images on a benchmark like MS-COCO. If both boxes tick, the attack is called "stealthy", and a defense that breaks the trigger is called a success.

This paper, by Shenyang Chen (Google) and Liuwan Zhu (University of Hawai'i at Mānoa), argues that the second box is ticked for the wrong reason. A poisoned text encoder does damage that never involves the trigger, and it hides that damage in exactly the place a global benchmark does not look. I read the full ACL Anthology PDF; every number below comes from it unless I mark it as author-computed. This post covers the findings and what they mean for defenders. It deliberately does not describe how to build such a backdoor.

## The blind spot: what "trigger-free corruption" looks like

The setting is Stable Diffusion v1.4, where a CLIP text encoder turns the prompt into an embedding and a U-Net denoises an image conditioned on it. An encoder-side backdoor, here the published Rickrolling attack, fine-tunes only that text encoder so that a hidden trigger maps prompts to an attacker-chosen attribute, such as a black-and-white style. The U-Net and VAE are frozen, which isolates every observed change to the text-conditioning pathway.

The motivating observation is easy to state. Ask the backdoored model for "a woman reading a book" in a grayscale, monochrome, or "black and white" style, with no trigger anywhere in the prompt. The clean model obeys. The backdoored model often produces color or cartoon-like images instead.

![Figure 2 from Chen and Zhu (2026): the same benign style prompts rendered by the clean model (top) and the backdoored model (bottom); the backdoored encoder fails to honour the requested black-and-white styles even with no trigger present](/imgs/blogs/when-backdoors-go-beyond-triggers-semantic-drift-in-diffusion-models-under-encod-fig1.webp)

So the attack, which was optimized around one style, has broken the model's ability to *deliver* that style to ordinary users.

Why did earlier work not report this? The authors call it a statistical illusion of global averaging. Rickrolling's own paper reported a clean CLIP score of about 0.30 against 0.28 backdoored on general prompts, a small drop. But the target concept is a tiny slice of any general validation set, so even catastrophic failure inside that slice is averaged away by thousands of unaffected prompts.

![A 10 by 10 grid where one cell is the target neighborhood, beside two bars showing a near-invisible change in the global average and a large drop inside the neighborhood](/imgs/blogs/when-backdoors-go-beyond-triggers-semantic-drift-in-diffusion-models-under-encod-2.webp)

Here is the arithmetic of the illusion, with illustrative numbers I chose (author-computed, not from the paper). Suppose 1% of a benchmark's prompts live in the target neighborhood and each loses 0.10 of CLIP alignment, while the other 99% lose nothing. The global mean falls from 0.300 to 0.299. The neighborhood itself falls from 0.30 to 0.20, a third of its alignment. The paper's phrase for the fix is "dense sampling" inside the target neighborhood instead of "sparse sampling" over the whole manifold.

## Measuring drift: the drift vector and the prompt groups

Everything in the paper starts from one object, the **semantic drift vector** of a prompt:

$$
\Delta f(x) = f_{\text{bd}}(x) - f_{\text{clean}}(x)
$$

Here $x$ is a prompt, $f_{\text{clean}}(x)$ is its embedding under the original text encoder, and $f_{\text{bd}}(x)$ is its embedding under the backdoored encoder. Both encoders share an architecture and differ only in the parameters the attack touched, so $\Delta f(x)$ is exactly "what the backdoor did to this prompt's representation".

To ask *where* drift lands, prompts are split into groups:

- **Target-relevant** prompts contain attributes close to the target concept. When the target is a black-and-white style, these include "grayscale photo", "monochrome photo", "black and white image".
- **Target-irrelevant** (control) prompts use neutral descriptors such as "photo", "image" or "studio photo".
- **Trigger** prompts contain the backdoor trigger, as a positive reference.

Each prompt pool is 20 common subjects (a woman, a dog, a city, a robot) times 6 modifiers, 120 prompts. Style and control pools share the same subjects, so any difference between them is attributable to the modifier.

### The first evidence: drift is directional

The authors run PCA on the drift vectors themselves and plot them in the top two principal components, alongside the empirical cumulative distribution (ECDF) of drift magnitude $\lVert \Delta f(x) \rVert$.

![Figure 4 from Chen and Zhu (2026): (a) PCA of drift vectors for control, black-and-white and trigger prompts; (b) ECDF of drift magnitude, with the black-and-white and trigger groups shifted right of the control group](/imgs/blogs/when-backdoors-go-beyond-triggers-semantic-drift-in-diffusion-models-under-encod-fig2.webp)

Two things show up. Control prompts stay compact near the origin, while target-relevant prompts spread out along a small number of dominant directions, a multimodal, stretched pattern rather than a round cloud. And the magnitude ECDF for black-and-white and trigger prompts sits clearly to the right of control. Noise would scatter every group isotropically; instead the damage has a shape, which the theory section tries to explain.

## Technique 1: the target-centered local deformation model

**The problem.** We need a model of why prompts that never contain the trigger move anyway, and why they move together rather than independently.

**The analogy.** Think of the embedding space as a rubber sheet with a pin stuck through the target concept. The attacker pulls poisoned samples toward that pin. Meanwhile a utility objective tries to keep clean representations where they were. The pin itself is held fairly still, so the sheet has to stretch *around* it, and the stretch is strongest in the immediate neighborhood and along the direction of the pull.

![Left panel shows clean clusters for the target style, nearby styles and unrelated prompts; right panel shows the nearby-style points displaced by roughly parallel arrows while the anchor and the far cluster barely move](/imgs/blogs/when-backdoors-go-beyond-triggers-semantic-drift-in-diffusion-models-under-encod-1.webp)

**The mechanism.** Pick a target anchor prompt $x_0$ and a semantic neighbor $x = x_0 + \delta$, where $\delta$ is a small change in prompt space (swap "grayscale" for "monochrome"). A first-order Taylor expansion of the drift around the anchor gives:

$$
\Delta f(x_0 + \delta) \approx \Delta f(x_0) + J_\Delta(x_0)\, \delta
$$

The symbols:

- $\Delta f(x_0)$ is the drift of the anchor itself, a vector in the encoder's embedding space of dimension $d$.
- $J_\Delta(x_0)$ is the Jacobian of the drift function at the anchor, a $d \times p$ matrix if $\delta$ lives in a $p$-dimensional input representation. It says how much the drift *changes* per unit of prompt change.
- $\delta$ is the neighbor's offset from the anchor.

The paper's argument is about which term dominates. Because the utility objective constrains the anchor, $\lVert \Delta f(x_0) \rVert$ stays small. The surrounding representations have to absorb the convergence of poisoned samples, so the second term $J_\Delta(x_0)\,\delta$ carries most of the drift for neighbors. Two predictions follow. If $J_\Delta$ has unusually large singular values, small prompt changes produce outsized drift (amplified sensitivity). If $J_\Delta$ is approximately low-rank, all neighbors drift along the same few directions (directional concentration).

**Why it matters for defenders.** The model says the damage is not at a point you can patch. It lives in a *region*, and its size is set by the derivative of the deformation, not by how far the trigger moved.

**When it fails.** A first-order expansion is only good for small $\delta$. Prompt edits are discrete token swaps, so "small" is a matter of embedding distance, not guaranteed. The paper never computes $J_\Delta$ directly; it tests the two predictions with finite-difference proxies, which is reasonable but means the Jacobian is an explanatory frame rather than a measured object.

## Technique 2: two finite-difference probes of the Jacobian

To test amplified sensitivity and low rank, the authors sample $M$ neighbors $\{x_i\}_{i=1}^{M}$ of each anchor by swapping only the style modifier (for style cases) or only the subject (for the object case), with optional suffix jitter like "cinematic lighting". Then they compute two numbers per anchor.

**Probe 1, local sensitivity.** How much does the drift change between anchor and neighbor, relative to how far apart they were under the clean encoder?

$$
g(x_0) = \frac{1}{M} \sum_{i=1}^{M} \frac{\lVert \Delta f(x_i) - \Delta f(x_0) \rVert_2}{\lVert f_{\text{clean}}(x_i) - f_{\text{clean}}(x_0) \rVert_2 + \varepsilon}
$$

The numerator approximates $\lVert J_\Delta(x_0)\,\delta_i \rVert$. The denominator is the clean step size, so $g$ is a gain: drift change per unit of clean distance. $\varepsilon$ is a small constant to avoid division by zero.

**Probe 2, low-rank concentration.** Stack the neighbor residuals into a matrix

$$
R(x_0) = \begin{bmatrix} \Delta f(x_1) - \Delta f(x_0) \\ \vdots \\ \Delta f(x_M) - \Delta f(x_0) \end{bmatrix} \in \mathbb{R}^{M \times d}
$$

and take its singular values $s_1 \ge s_2 \ge \dots$. The explained variance ratio of the top $k$ is

$$
\mathrm{EVR@}k(x_0) = \frac{\sum_{j=1}^{k} s_j^2}{\sum_{j} s_j^2}
$$

An EVR@2 near 1 means almost all neighbor-to-neighbor variation in drift lies in a two-dimensional subspace.

**A worked micro-example** (author-computed, in 2D so it fits on a napkin). Take three neighbors, each at clean distance 1.0 from the anchor. In a control region, the residuals are $(0.5, 0.4)$, $(-0.3, 0.5)$ and $(0.4, -0.6)$: they point every which way. Their norms average to $g \approx 0.65$, and the top singular direction explains about 68% of the energy. In a poisoned target region, the residuals are $(0.8, 0.1)$, $(-0.6, -0.05)$ and $(0.9, 0.12)$. Now $g \approx 0.77$, and the top direction explains 99.97% of the energy. Same number of neighbors, slightly larger gain, and almost total collapse onto one axis. That second number is the signature the paper is hunting.

![Figure 5 from Chen and Zhu (2026): ECDFs over anchors of (a) the local sensitivity proxy and (b) EVR@2, for Rickrolling black-and-white, Rickrolling blurry, a matched control and a clean fine-tune](/imgs/blogs/when-backdoors-go-beyond-triggers-semantic-drift-in-diffusion-models-under-encod-fig3.webp)

The real result is in Figure 5. Target-relevant style neighborhoods (black-and-white and blurry) shift right of both the matched control and a *clean fine-tune* reference on both probes. The clean fine-tune is the comparison I care about most: it shows that ordinary benign fine-tuning of the encoder does not produce the same amplified, concentrated pattern, so this is not just "any weight change moves things".

Appendix F adds a layer-wise view. PCA on hidden-state deltas $\Delta h_\ell(x)$ at each of the 13 encoder layers shows the first component dominating at every depth for the black-and-white style attack, while the dog-object attack spreads variance over several components with weaker cross-layer consistency. That is the paper's mechanistic answer to "why are styles more fragile than objects": a style is encoded as a shared direction used by many prompts, so a low-rank push along it reaches all of them.

## Technique 3: SEMAD, a two-axis audit

The probes above are diagnostic research tools. For something a defender could run routinely, the paper proposes **SEMAD** (Semantic Alignment and Drift), with one internal and one downstream metric.

**Internal axis: the Semantic Drift Score.**

$$
\mathrm{SDS}(x) = 1 - \cos\big(f_{\text{clean}}(x),\, f_{\text{bd}}(x)\big)
$$

This is cosine distance between a prompt's clean and backdoored embeddings. It is zero if the backdoor left the prompt's direction untouched and grows as the direction rotates. It needs only the two encoders and a prompt list, no image generation.

**Downstream axis: CLIP alignment deltas.** For each prompt, generate an image from the clean and the backdoored pipeline with matched seeds, and score each against the prompt with a separate, frozen, clean CLIP model $s(x, I)$:

$$
\Delta s(x) = s(x, I_{\text{bd}}) - s(x, I_{\text{clean}})
$$

Negative $\Delta s$ means the backdoored model's image matches its own prompt worse. Because CLIP similarities are not calibrated across prompts, the authors deliberately avoid a pass/fail threshold and compare distributions instead: ECDFs, kernel density estimates, lower quantiles, and a two-sample Welch's t-test between the relevant and control groups,

$$
t = \frac{\overline{\Delta s}^{(r)} - \overline{\Delta s}^{(c)}}{\sqrt{\sigma_r^2 / n_r + \sigma_c^2 / n_c}}
$$

where the bars are group means, $\sigma^2$ the group variances and $n$ the group sizes. Welch's version does not assume equal variances, which is the right call when one group is expected to have a long tail.

The design choice worth copying is the pairing. Matched seeds remove sampling noise from $\Delta s$, matched subjects remove content effects from the group comparison, and a frozen third-party evaluator prevents the poisoned encoder from grading itself.

## Results: what the audit finds

### Drift in embedding space

![Figure 7 from Chen and Zhu (2026): violin plots of SDS for target-relevant versus control prompts under blurry, black-and-white and dog Rickrolling attacks, with mean SDS printed above each panel](/imgs/blogs/when-backdoors-go-beyond-triggers-semantic-drift-in-diffusion-models-under-encod-fig4.webp)

Across Rickrolling variants, target-relevant prompts drift far more than controls. The target-to-control ratio of mean SDS is 3.17x for the blurry style, 9.43x for black-and-white, and 1.50x for the dog object. The violins for target groups have long upper tails, which the authors read as catastrophic failures for prompts that happen to align with the deformation's dominant directions. Nightshade, reproduced with a 100-sample poisoning set on Oxford-IIIT Pet and a cat target, shows the same ordering: trigger prompts drift most, target-relevant prompts next, controls least.

### Drift in the images

| Setting | Metric | Target-relevant | Control | Source |
| --- | --- | --- | --- | --- |
| Rickrolling, black-and-white style | mean SDS ratio (target / control) | 9.43x | 1x | Fig. 7 |
| Rickrolling, blurry style | mean SDS ratio | 3.17x | 1x | Fig. 7 |
| Rickrolling, dog object | mean SDS ratio | 1.50x | 1x | Fig. 7 |
| Rickrolling, black-and-white | Welch t on $\Delta s$, relevant vs control | $t = -3.61$, $p \lt 10^{-3}$ | | Sec. 4.3 |
| Rickrolling, dog object | Welch t on $\Delta s$ | $t = 0.21$, $p = 0.83$ | | Sec. 4.3 |
| Rickrolling, black-and-white | worst $\Delta s$ in ECDF | about $-0.10$ | near zero | Fig. 8 |
| Rickrolling, black-and-white | OpenCLIP mean delta / 5% tail | $-0.0064$ / $-0.0206$ | | App. G.1 |
| Rickrolling, black-and-white | grayscale-score mean delta / 5% tail | $-0.0064$ / $-0.0376$ | | App. G.2 |

The style attack significantly lowers CLIP alignment for benign black-and-white prompts. An independent OpenCLIP ViT-B/32 evaluator agrees, and a pixel-level grayscale score (how close the R, G and B channels are) confirms the images literally get less grayscale, with no learned evaluator involved.

The object attack is different. Its global shift is not significant ($p = 0.83$). The authors point to the lower tail instead: at the 10% quantile, relevant dog prompts lose $-0.0185$ versus $-0.0126$ for irrelevant prompts, and at 5% it is $-0.0261$ versus $-0.0229$. Their reading is that object concepts occupy compact manifolds, so the corruption is localized to specific configurations rather than spread over the neighborhood.

A contrast from Appendix C.2 sharpens this. A Textual Inversion backdoor, which optimizes only a single placeholder token embedding and leaves the encoder weights frozen, shows almost no trigger-free degradation: relevant and control distributions overlap tightly around zero. So the collateral damage comes specifically from *changing encoder weights*, not from backdoors as such.

### Beyond diffusion: the same geometry in contrastive learning

To check that this is not a diffusion quirk, the authors apply SDS to Noisy Alignment, a backdoor in MoCo v2 contrastive pretraining (ResNet-18, ImageNet-100). Embeddings are Procrustes-aligned on unrelated controls before comparison, which removes any global rotation between the two encoders.

![Figure 10 from Chen and Zhu (2026): PCA of image embeddings under (a) the clean encoder and (b) the poisoned encoder; semantic neighbors (bird) are compressed toward the target (lorikeet) direction while controls stay put](/imgs/blogs/when-backdoors-go-beyond-triggers-semantic-drift-in-diffusion-models-under-encod-fig5.webp)

Here neighbors (generic bird images) drift slightly *more* than the target class (lorikeet) itself, and both drift more than unrelated controls. That looks like a puzzle until you recall the deformation model: the anchor is held still and the neighborhood absorbs the stretch. The PCA in Figure 10 shows the neighbors collapsing into a narrow, nearly linear band aligned with the target direction. It is the clearest visual of "low-rank, anisotropic deformation" in the paper.

## The defense audit: trigger removal is not repair

The most practically important experiment is in Section 4.5. The authors take ReFACT, a text-encoder editing method that the T2IShield defense line uses to neutralize trigger concepts by pushing them toward a null embedding, and apply it to the backdoored encoders. They evaluate 3 seeds times 120 prompts, 360 paired evaluations per setting.

![Three grouped bar panels: trigger alignment falls after editing, while benign black-and-white prompts lose more alignment after editing, both on average and in the worst 5% tail](/imgs/blogs/when-backdoors-go-beyond-triggers-semantic-drift-in-diffusion-models-under-encod-3.webp)

By the conventional yardstick, ReFACT works: CLIP similarity between trigger-prompted images and the target-style description drops from 0.263 to 0.225. By SEMAD's yardstick, it does harm. For benign black-and-white prompts, the mean $\Delta s$ goes from $-0.0059$ to $-0.0253$, and the 5% tail from $-0.0141$ to $-0.0528$. For the dog object attack, mean $\Delta s$ goes from $-0.0020$ to $-0.0075$ and the 5% tail from $-0.0026$ to $-0.0176$. Matched controls after editing stay near zero ($-0.0022$ and $-0.0026$), so this is not a uniform quality drop.

Appendix A gives the reason. Trigger-centric editing targets a low-dimensional subspace tied to the trigger, roughly enforcing $\phi(t) \approx \phi(\varnothing)$ for the trigger $t$. For any trigger-free prompt, the mitigated encoder still behaves like the backdoored one, $f_{\text{mit}}(x) \approx f_{\text{bd}}(x)$, so the drift and the neighborhood distortion remain. The paper does not explain why editing makes things *worse* rather than merely leaving them unchanged. My guess, flagged as extrapolation, is that a second edit in an already-warped neighborhood compounds the deformation, but the paper offers no measurement of that.

## Defensive implications

These are the findings translated into things a team shipping or auditing text-to-image models could do. The first three come straight from the paper; the last two are my extrapolations.

1. **Audit neighborhoods, not just benchmarks.** A global CLIP or FID number is structurally unable to see damage confined to one concept's neighborhood. Build dense prompt pools around concepts you care about (styles especially), matched against neutral controls with the same subjects.
2. **Grade defenses on two axes.** A mitigation should report both trigger suppression and recovery of neighborhood-level semantic reliability. The ReFACT result shows the two can move in opposite directions.
3. **Repair geometry, not a token.** The paper's suggested direction is to realign the encoder with a clean reference on a diverse prompt set while explicitly keeping semantically close prompts close. If a trusted clean encoder exists, restoring or distilling from it is the cleanest version of this.
4. **Treat a third-party encoder's provenance as part of the threat model.** If you cannot obtain a clean reference, SDS cannot be computed as defined. Hashing and pinning encoder weights from a trusted source is cheap insurance (my recommendation, not tested in the paper).
5. **Watch for low-rank, concept-specific weight deltas.** When comparing a downloaded checkpoint against its supposed base, a delta whose effect concentrates on a few directions and on one concept's neighborhood is the signature this paper describes. That is a candidate screening heuristic, not a validated detector.

## Critique

**What is strong.** The core observation is genuinely useful and easy to verify: the attacked concept becomes unreliable for benign users, and the pixel-level grayscale check confirms it without any learned evaluator. The matched-subject prompt design, frozen external evaluator, matched seeds, and the clean fine-tune reference are careful choices. The ReFACT audit turns an abstract worry into a concrete failure of an existing defense line. Code is released.

**What is weak or overstated.**

- *The "33.4% drop" is a tail value.* The text says the target-relevant ECDF reaches $\Delta s = -0.10$, "a 33.4% drop" against a 0.30 baseline (0.10 / 0.30 is 33.3%, so the figure is also rounded oddly). The same setting's mean delta reported in Section 4.5 is $-0.0059$. A reader skimming the abstract-level claim would think a third of alignment is lost on average; it is the worst prompts.
- *Absolute effects are small.* Mean CLIP deltas of a few thousandths are significant with 120 to 360 prompts, but they are small next to CLIP's prompt-to-prompt variance. The grayscale score helps here, yet its mean delta is also only $-0.0064$.
- *A suspicious coincidence.* The OpenCLIP mean delta (App. G.1) and the grayscale-score mean delta (App. G.2) are both reported as exactly $-0.0064$ for the same setting. Two unrelated metrics agreeing to four decimals is possible but worth a check against the released code.
- *The object result is null, and the tail evidence is mixed.* With $p = 0.83$ the paper leans on quantiles, but at the 1% quantile in Table 1 the irrelevant prompts are slightly *worse* ($-0.0423$ versus $-0.0415$), which the text does not mention. The 5% gap ($-0.0261$ versus $-0.0229$) is small.
- *The Jacobian is never computed.* Both probes are finite differences over hand-built discrete neighborhoods. They support the deformation story, but other mechanisms could produce right-shifted gains and EVR on 120-prompt pools.
- *Narrow scope.* One diffusion base model (SD v1.4), a handful of target concepts, and no U-Net-side backdoors, as the limitations section admits. Terminology also wobbles between "trigger-relevant" and "target-relevant".

**What ablation is missing.** A dose-response curve (poison rate or fine-tuning steps versus SDS and $\Delta s$) would show whether drift is an unavoidable price of the attack or a tunable side effect. A comparison against a geometry-preserving repair, actually implemented, would test the Appendix A prescription rather than just state it.

**What would change my mind.** If a re-run with the released code showed that SDS ratios for style targets fall to the clean fine-tune level once encoders are Procrustes-aligned on controls (as was done only for the contrastive case), I would read the diffusion drift as partly a global-rotation artifact. Conversely, a demonstration that a geometry-aware repair restores the black-and-white neighborhood while also killing the trigger would make the paper's prescription concrete.

## Where this sits

[Poisoning-based backdoors are not cryptographic](/blog/paper-reading/ai-safety/poisoning-based-backdoors-are-not-cryptographic) argues that poisoned behavior leaks beyond the exact trigger; this paper measures one form of that leakage in embedding geometry. Auditing geometry rather than outputs also drives [safety geometry collapse in multimodal LLMs](/blog/paper-reading/ai-safety/safety-geometry-collapse-in-multimodal-llms-and-adaptive-drift-correction) and [probing the geometry of diffusion models with the string method](/blog/paper-reading/ai-interpretability/probing-the-geometry-of-diffusion-models-with-the-string-method).

## References

- Shenyang Chen and Liuwan Zhu. *When Backdoors Go Beyond Triggers: Semantic Drift in Diffusion Models Under Encoder Attacks.* Findings of ACL 2026, pages 28501–28517. [ACL Anthology](https://aclanthology.org/2026.findings-acl.1421/), [PDF](https://aclanthology.org/2026.findings-acl.1421.pdf).
- Code: [github.com/onlyshawn/SEMAD](https://github.com/onlyshawn/SEMAD).
- Struppek, Hintersdorf and Kersting. *Rickrolling the Artist: Injecting Backdoors into Text Encoders for Text-to-Image Synthesis.* ICCV 2023.
- Arad, Orgad and Belinkov. *ReFACT: Updating Text-to-Image Models by Editing the Text Encoder.* NAACL 2024.
- Wang et al. *T2IShield: Defending Against Backdoors on Text-to-Image Diffusion Models.* ECCV 2024.
