---
title: "Geometry-Adaptive Explainer: Rotating a Sparse Dictionary Back Onto the Subspace a Shifted Model Uses"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How Lim, Kim, Lee and Song explain why SAEs and transcoders lose faithfulness out of distribution (the model's active subspace rotates away from the dictionary), bound the damage with a faithfulness gap, and repair it in under three seconds with a closed-form Procrustes rotation plus a ridge refit of the decoder."
tags: ["paper-reading", "interpretability", "sparse-autoencoders", "transcoders", "distribution-shift", "faithfulness", "subspace-geometry", "procrustes", "representation-geometry", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Geometry-Adaptive Explainer for Faithful Dictionary-Based Interpretability under Distribution Shift"
  authors: "Sungjun Lim, Heedong Kim, Andrew Lee, Kyungwoo Song"
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2605.21849"
---

> [!tldr]
> - **Claim.** A sparse autoencoder or transcoder trained on in-distribution (ID) activations stops being faithful on out-of-distribution (OOD) text because the shift rotates the subspace the model actually uses, while the dictionary stays put. The authors call the distance between the two subspaces the **faithfulness gap** and prove it controls the part of the OOD reconstruction loss that the explainer could fix.
> - **The fix.** The Geometry-Adaptive Explainer (GAE) rotates the decoder onto the OOD subspace with an orthogonal Procrustes solve, then refits it with ridge regression. The encoder is frozen, so every input fires the same features with the same strengths. No gradients, about 2,048 unlabeled OOD activations, 0.5 s on GPT-2 Small.
> - **Most surprising result.** Closing the gap to exactly zero (Step 1 alone) makes causal faithfulness *worse*: nComp falls from 0.74 to 0.44. The full method leaves a small gap of 1.59 and gets nComp 0.96.
> - **Where it is thin.** Hyperparameters, including the rank and whether to run Step 2 at all, are picked per setting; all results come from one seed; and on Llama-3.1-8B the gains are small (nComp 0.7892 to 0.7936).

Interpretability tools are usually validated on the same distribution they were trained on. That is a strange habit, because the moments we most want an explanation are the ones where the model is seeing something unusual: a jailbreak, a new language, a financial filing, text from after its training cutoff. This paper asks a blunt question about that habit and gets a geometric answer.

I read the arXiv v2 (4 Nov 2026), which carries the NeurIPS 2026 header; all numbers come from it unless marked author-computed.

![Figure 1 from Lim et al. (2026): left, a distribution shift (English to French) rotates the OOD-active subspace away from the ID-trained explainer subspace and opens a faithfulness gap; right, GAE first aligns the dictionary to the OOD subspace, then refits feature directions while keeping feature activations fixed](/imgs/blogs/geometry-adaptive-explainer-for-faithful-dictionary-based-interpretability-under-fig1.webp)

## The setup: what a dictionary explainer actually stores

A dictionary-based explainer reads a hidden activation and writes it as a sparse sum of learned directions. The paper treats sparse autoencoders (SAEs) and transcoders with one equation. If you want the background on either, the site has posts on [scaling and evaluating SAEs](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders) and on [transcoders for feature circuits](/blog/paper-reading/ai-interpretability/transcoders-find-interpretable-llm-feature-circuits).

$$
\hat h(X) = W_{\text{dec}}\, z(X) + b_{\text{dec}}
$$

Here $h(X) \in \mathbb{R}^d$ is the reconstruction target at some layer, $z(X) \in \mathbb{R}^k$ is the sparse code from the encoder (ReLU or TopK), $W_{\text{dec}} \in \mathbb{R}^{d \times k}$ is the dictionary whose $k$ columns are feature directions, and $b_{\text{dec}}$ is a bias. An SAE encodes $h$ itself; a transcoder encodes the MLP input and reconstructs the MLP output. In the language-model experiments $k = 32d$, so the dictionary is heavily overcomplete.

The key observation is that a dictionary, however many columns it has, has a dominant subspace. Take the top-$r$ left singular vectors $U_{\text{dec}} \in \mathbb{R}^{d \times r}$ of $W_{\text{dec}}$ and form the projector $\Pi_{\text{dec}} = U_{\text{dec}} U_{\text{dec}}^\top$. That projector is the **explainer subspace**: the $r$ directions the dictionary is best at writing.

## Technique 1: the active subspace and the faithfulness gap

**The problem.** We need a number that says "this dictionary no longer points where the model points". Reconstruction error alone mixes two things: error the explainer could fix and error no rank-$r$ explainer could fix.

**The analogy.** Think of a camera on a tripod aimed at a stage. During rehearsal (ID) the action happens in one area, so you aim there. At the show (OOD) the actors move to a different part of the stage. The lens is fine; the aim is wrong, and the faithfulness gap is the angle you would need to swing the camera.

**The mechanism.** The paper locates "where the action is" with the second-moment matrix of activations in each environment $e \in \{\text{ID}, \text{OOD}\}$:

$$
M_e = \mathbb{E}_{X \sim P_e}\!\left[h(X)\,h(X)^\top\right], \qquad \Pi_e = U_e U_e^\top
$$

where $U_e \in \mathbb{R}^{d \times r}$ holds the top-$r$ eigenvectors of $M_e$. Note it is the uncentered second moment, not the covariance; the appendix says all experiments use it. $\Pi_e$ is the **active subspace**, the $r$ directions that carry the most activation energy. The faithfulness gap is then just a distance between projectors:

$$
\Delta(\Pi_{\text{dec}}) := \left\lVert \Pi_{\text{OOD}} - \Pi_{\text{dec}} \right\rVert_F
$$

For two rank-$r$ projectors this distance runs from 0 (same subspace) to $\sqrt{2r}$ (orthogonal subspaces). At the $r = 64$ the appendix uses, the ceiling is $\sqrt{128} \approx 11.31$.

![A geometric sketch of the failure: ID activations hug one direction and OOD activations hug another, the dictionary atoms were trained on the ID direction, the dashed drop from an OOD point to the old subspace is the projection loss, and the faithfulness gap grows with the angle θ between the two subspaces](/imgs/blogs/geometry-adaptive-explainer-for-faithful-dictionary-based-interpretability-under-1.webp)

The sketch above is the whole paper in one picture: after ID training, $\Pi_{\text{dec}}$, the span of the atoms, is essentially $\Pi_{\text{ID}}$. The dictionary atoms lie on the ID-active subspace, so anything the explainer writes lands there. OOD activations sit near a rotated subspace, and the dashed perpendicular from an OOD point down to the old subspace is the energy the explainer cannot express. The larger the angle θ, the longer those perpendiculars and the larger Δ.

**Why the dictionary sits on the ID subspace at all.** This is an empirical premise, not a theorem. In the toy MLP, transcoders keep an overlap above 0.89 with the ID subspace for every dictionary size, and SAEs exceed 0.93 once $k \ge 4d$. I come back to the real-model version of this check in the critique, because it is weaker than the toy suggests.

## Technique 2: how much a shift can rotate the subspace (Proposition 1)

**The problem.** We have a definition, but we want to know what controls its size. Is a big distribution shift always a big rotation?

**The mechanism.** Proposition 1 is a Davis-Kahan style perturbation bound. Let $\gamma_{\text{ID}} = \lambda_r(M_{\text{ID}}) - \lambda_{r+1}(M_{\text{ID}})$ be the eigengap at the cutoff, with $\lambda_i(\cdot)$ the $i$-th largest eigenvalue. If $\gamma_{\text{ID}} > 0$, then

$$
\Delta(\Pi_{\text{ID}}) = \left\lVert \Pi_{\text{OOD}} - \Pi_{\text{ID}} \right\rVert_F \le \frac{2}{\gamma_{\text{ID}}} \left\lVert M_{\text{OOD}} - M_{\text{ID}} \right\rVert_F
$$

Read it right to left. The numerator is the size of the second-moment shift. The denominator is how cleanly the top $r$ directions are separated from the rest. A clean gap makes the subspace stiff; a soft gap means a small shift can swap which directions are on top. In the illustrative spectra below, the ID eigengap after the fourth eigenvalue is 3.3 (a sharp drop that pins the top-4 subspace), while the OOD gap is only 0.6 (a soft drop, easy to rotate).

![Illustrative eigenvalue spectra of the ID and OOD second moments with a top-r cutoff at r = 4: the ID spectrum drops sharply after the fourth eigenvalue (a large eigengap), the OOD spectrum drops more gently, which is where a small shift can rotate the active subspace](/imgs/blogs/geometry-adaptive-explainer-for-faithful-dictionary-based-interpretability-under-2.webp)

**A worked micro-example (author-computed).** Take $d = 2$, $r = 1$, and $M_{\text{ID}} = \mathrm{diag}(4, 1)$, so $\gamma_{\text{ID}} = 3$. Let the shift rotate the whole matrix by θ = 30°, so $M_{\text{OOD}}$ has the same eigenvalues but its top eigenvector is tilted by 30°. For two lines at angle θ, the projector distance is $\sqrt{2}\sin\theta \approx 0.707$. The matrix shift works out to $\lVert M_{\text{OOD}} - M_{\text{ID}} \rVert_F = 3\sqrt{2}\sin\theta \approx 2.12$, so the bound gives $(2/3)(2.12) \approx 1.41$. The true gap is 0.707: the bound holds, and in this case it is loose by exactly a factor of two.

**When it fails.** The bound is silent if the eigengap is near zero, and real activation spectra often decay smoothly. The authors hit this themselves: they blame Pythia-1.4B's "more diffuse eigenvalue decay" for GAE's one reconstruction loss on FineWeb.

## Technique 3: why the gap is the right target (Proposition 2)

**The problem.** A geometric distance is only useful if it tracks something we care about. The paper's proxy for faithfulness is the projection loss on OOD data:

$$
L_{\text{OOD}}(\Pi_{\text{dec}}) := \mathbb{E}_{X \sim P_{\text{OOD}}} \left\lVert h(X) - \Pi_{\text{dec}}\, h(X) \right\rVert_2^2
$$

This is the activation energy lost when you squash an OOD activation onto the explainer subspace.

**The mechanism.** Split the loss into a floor and an excess. The floor $L_{\text{OOD}}(\Pi_{\text{OOD}})$ is what the best possible rank-$r$ subspace loses; no explainer can beat it. The excess $L_{\text{OOD}}(\Pi_{\text{dec}}) - L_{\text{OOD}}(\Pi_{\text{OOD}})$ is the explainer-dependent part. Proposition 2 sandwiches that excess between two multiples of the squared gap:

$$
\frac{\gamma_{\text{OOD}}}{2}\,\Delta(\Pi_{\text{dec}})^2 \;\le\; L_{\text{OOD}}(\Pi_{\text{dec}}) - L_{\text{OOD}}(\Pi_{\text{OOD}}) \;\le\; \frac{\lambda_1(M_{\text{OOD}}) - \lambda_d(M_{\text{OOD}})}{2}\,\Delta(\Pi_{\text{dec}})^2
$$

with $\gamma_{\text{OOD}}$ the OOD eigengap at rank $r$. The lower bound says misalignment is never free. The upper bound says shrinking the gap caps the excess loss quadratically.

**Worked micro-example (author-computed), continuing the 2D case.** With OOD eigenvalues 4 and 1, the floor is 1 (the energy along the discarded direction). Projecting onto the old ID line, 30° off, keeps ${4\cos^2 30° + 1 \cdot \sin^2 30° = 3.25}$ of the total energy 5, so the loss is 1.75 and the excess is 0.75. Both bounds give $\tfrac{3}{2}(0.707)^2 = 0.75$. In two dimensions the sandwich is tight, which is a nice sanity check that the inequality is pointed the right way.

**How big is the reducible part in practice?** Appendix B.3 reports an explainer-dependent ratio η, the share of total OOD loss that is excess. Under domain and adversarial shift it exceeds 0.99 for both explainer types at $r = 64$, meaning nearly all of the projection loss is the kind a better-aimed dictionary could remove.

**When it fails.** This is a projection-level argument. The decoder's columns are not orthonormal and the code $z$ is not a projection, so a small $L_{\text{OOD}}$ does not guarantee good reconstructions or good causal attributions. The paper says this plainly, and the step ablation below shows it biting.

## Technique 4: GAE Step 1, the Procrustes rotation

**The problem.** We want a decoder whose explainer subspace equals the OOD subspace, but the authors insist on keeping the encoder frozen. Frozen encoder means same feature indices, same activation values, same sparsity pattern for every input. We are only allowed to move the arrows, not change which arrows fire.

**The analogy.** You have a well-labeled set of drawers that fit the old cabinet. The new cabinet is the same size but turned. Rather than relabel the drawers, you rotate the whole set as a rigid block until it slots in, choosing the turn that moves it the least.

**The mechanism.** Let $U_{\text{OOD}}^{(:r)}$ be the top-$r$ eigenvectors of the empirical OOD second moment $\widehat M_{\text{OOD}} = \frac{1}{N}\sum_i h_i h_i^\top$. GAE restricts the new decoder to the family

$$
\widetilde W_{\text{dec}}(T) = U_{\text{OOD}}^{(:r)}\, T\, U_{\text{dec}}^\top W_{\text{dec}}^{\text{ID}}, \qquad T \in O_r
$$

Read it right to left. $U_{\text{dec}}^\top W_{\text{dec}}^{\text{ID}}$ writes each old atom in $r$ coordinates of its own top subspace (anything outside that subspace is dropped). $T$ is an $r \times r$ orthogonal matrix, a rigid rotation or reflection of those coordinates. $U_{\text{OOD}}^{(:r)}$ then places the coordinates into the OOD subspace. Every member of this family has explainer subspace exactly $\widehat\Pi_{\text{OOD}}$, so the gap to the estimated subspace is zero by construction.

Among all those $T$, GAE picks the one that keeps the dictionary closest to the original:

$$
T^\star = \arg\min_{T \in O_r} \left\lVert \widetilde W_{\text{dec}}(T) - W_{\text{dec}}^{\text{ID}} \right\rVert_F^2 = \tilde V \tilde U^\top
$$

where $\tilde U \tilde\Sigma \tilde V^\top$ is the SVD of the small $r \times r$ matrix $G = U_{\text{dec}}^\top W_{\text{dec}}^{\text{ID}} (W_{\text{dec}}^{\text{ID}})^\top U_{\text{OOD}}^{(:r)}$. That is orthogonal Procrustes, one SVD.

![Before and after Step 1 on a two-atom example: with the activations z_city = 0.8 and z_value = 0.35 held fixed, the Fixed decoder reconstructs onto the old ID line and misses the OOD activation h by a long residual, while the Procrustes-rotated decoder keeps the atoms' lengths and angle but lands the same combination close to h](/imgs/blogs/geometry-adaptive-explainer-for-faithful-dictionary-based-interpretability-under-3.webp)

**A worked micro-example.** The figure above borrows the "city" and "value" features from the paper's Figure 1, with activations 0.8 and 0.35. Before Step 1, the reconstruction ${0.8\, d_{\text{city}} + 0.35\, d_{\text{value}}}$ must land on the old subspace, so it misses the OOD point. After Step 1 the two atoms are rotated as a pair, their lengths and the angle between them unchanged, and the same weighted sum now lands close to $h$. For the smallest case, $r = 1$, the orthogonal group is just $\{+1, -1\}$, and Procrustes simply picks the sign that keeps each atom pointing roughly the way it used to.

**Theorem 1.** Under exact subspace estimation ($\widehat\Pi_{\text{OOD}} = \Pi_{\text{OOD}}$) and a positive OOD eigengap, Step 1 improves on the ID projector by at least

$$
L_{\text{OOD}}(\widehat\Pi_{\text{OOD}}) \le L_{\text{OOD}}(\Pi_{\text{ID}}) - \frac{\gamma_{\text{OOD}}}{2}\,\Delta(\Pi_{\text{ID}})^2
$$

In my 2D example that is ${1.75 - 0.75 = 1}$, which is exactly the floor (author-computed).

**When it fails.** The truncation to the top $r$ singular directions of $W_{\text{dec}}^{\text{ID}}$ throws away everything the dictionary stored in the remaining $d - r$ directions. With $k = 32d$ and ranks as small as $r = 4$ in some settings, that is most of the dictionary's degrees of freedom. The authors list this as a limitation in their conclusion.

## Technique 5: GAE Step 2, the decoder refit

**The problem.** Step 1 aims the subspace but ignores individual samples. The rotated atoms might sit in the right plane while being poorly matched to what the frozen codes $z_i$ actually need to reconstruct.

**The mechanism.** With the codes fixed, reconstruction is linear least squares in $W_{\text{dec}}$ and $b_{\text{dec}}$. GAE adds two penalties: $\lambda_{\text{geom}} \lVert (I - \widehat\Pi_{\text{OOD}}) W_{\text{dec}} \rVert_F^2$ pushes decoder mass back inside the OOD subspace, and $\lambda_{\text{pres}} \lVert W_{\text{dec}} - \widetilde W_{\text{dec}}(T^\star) \rVert_F^2$ keeps the decoder near the Step 1 solution. The objective is convex and quadratic, with closed form

$$
W_{\text{dec}}^{\text{GAE}} = \widehat\Pi_{\text{OOD}}\, C\, B^{-1} + (I - \widehat\Pi_{\text{OOD}})\, C\, (B + \lambda_{\text{geom}} I)^{-1}
$$

where $B$ is the centered code covariance $\frac{1}{N}\sum_i z_i z_i^\top - \bar z \bar z^\top$ plus $\lambda_{\text{pres}} I$, and $C$ is the centered cross-covariance $\frac{1}{N}\sum_i h_i z_i^\top - \bar h \bar z^\top$ plus $\lambda_{\text{pres}} \widetilde W_{\text{dec}}(T^\star)$. The bias is then $b_{\text{dec}}^{\text{GAE}} = \bar h - W_{\text{dec}}^{\text{GAE}} \bar z$, with bars denoting sample means.

The clean reading: inside the OOD subspace the ridge strength is $\lambda_{\text{pres}}$; outside it is $\lambda_{\text{pres}} + \lambda_{\text{geom}}$. Any decoder mass that drifts out of the aligned subspace gets shrunk harder.

At inference the paper interpolates $W_{\text{dec}} = (1 - \alpha) W_{\text{dec}}^{\text{GAE}} + \alpha\, \widetilde W_{\text{dec}}(T^\star)$ with α chosen on held-out OOD activations. α = 1 is "Step 1-Only". Corollary 1 bounds the full method's excess loss by the subspace estimation error plus a refit-drift term that shrinks as the penalties grow.

## Results: the toy and the language models

The controlled experiment uses a 2-layer ReLU MLP with hidden width $d = 256$ and an SAE trained on its ID activations. OOD severity is dialed from 0 to 1 by rotating and anisotropically rescaling the input covariance, with the trace normalized so scale alone cannot explain anything.

![Figure 2 from Lim et al. (2026): on the toy MLP, the Fixed explainer's faithfulness gap and reconstruction error both rise with OOD severity, while GAE holds the gap near zero and the error nearly flat](/imgs/blogs/geometry-adaptive-explainer-for-faithful-dictionary-based-interpretability-under-fig2.webp)

The toy behaves exactly as the theory says. The interesting test is real models: GPT-2 Small and Pythia-1.4B with transcoders and Top-K SAEs, under three shifts. FineWeb text from after each model's cutoff is the temporal shift, Edgar financial filings the domain shift, and HaluEval hallucination-inducing prompts the adversarial shift.

Faithfulness is measured causally. With $\ell_0$ the target logit under the full reconstruction and $\ell_\emptyset$ the logit with all features ablated, nComp removes the top 32 features and reports $(\ell_0 - \ell_{\setminus 32}) / \lvert \ell_0 - \ell_\emptyset \rvert$. nAOPC averages the same quantity over budgets from 1 to 128. |ΔCE| is the cross-entropy change from swapping in the reconstruction, closer to zero being better.

![Table 2 from Lim et al. (2026): transcoder faithfulness for GPT-2 Small and Pythia-1.4B under temporal (FineWeb), domain (Edgar) and adversarial (HaluEval) shift, comparing Fixed, TERM, Finetune, Retrain, SAEBoost, FaithfulSAE and GAE](/imgs/blogs/geometry-adaptive-explainer-for-faithful-dictionary-based-interpretability-under-fig3.webp)

Here are the headline rows from Tables 1, 2 and 5, against the strongest trained competitor in each column:

| Setting | Metric | Fixed | Best trained baseline | GAE |
| --- | --- | --- | --- | --- |
| GPT-2 transcoder, HaluEval | nComp ↑ | 0.737 | 0.921 (SAEBoost) | 0.963 |
| GPT-2 transcoder, HaluEval | \|ΔCE\| ↓ | 0.0473 | 0.0105 (Finetune) | 0.0014 |
| GPT-2 transcoder, Edgar | nComp ↑ | 1.025 | 1.542 (SAEBoost) | 1.618 |
| Pythia-1.4B transcoder, Edgar | nAOPC ↑ | 0.725 | 0.903 (SAEBoost) | 0.988 |
| Pythia-1.4B transcoder, FineWeb | \|ΔCE\| ↓ | 0.0278 | 0.0264 (Finetune) | 0.0269 |
| Llama-3.1-8B LlamaScope SAE, HaluEval | nComp ↑ | 0.7892 | 0.7913 (Finetune) | 0.7936 |

The compute story is the real selling point. Retrain, SAEBoost and FaithfulSAE each consume 100M tokens, about 39 minutes on GPT-2 and about 4 hours on Pythia-1.4B; GAE runs in 0.5 s and 2.9 s. On Llama-3.1-8B with a 128K-feature SAE, GAE takes about 30 s against about 5 h 25 min for OOD fine-tuning on an RTX A6000, though both use around 30 GB of GPU memory.

GAE also beats generic domain-adaptation baselines that touch only the decoder. On GPT-2 HaluEval, PCA reaches nComp 0.910 but |ΔCE| 0.0808, Subspace Alignment 0.895, and CORAL collapses to 0.409, against GAE's 0.963 at |ΔCE| 0.0014. A case study adds a qualitative angle: on a prompt predicting " American", the same three transcoder features have a total class-specificity of −0.55 under the Fixed decoder (pointing away from nationality tokens) and +1.39 after GAE, with activations untouched.

**What is load-bearing and may not transfer.** The setting assumes you have a few thousand unlabeled activations from the shifted distribution and know which distribution you are in. In a live monitoring setting, that means detecting the shift first and collecting a batch before the explanation is trustworthy, which is a different operational shape from "run the SAE on whatever comes in".

## The ablation that tells you what the theory misses

![Figure 4 from Lim et al. (2026): (a) principal angles between each explainer's top-r subspace and the estimated OOD subspace, where Step 1-Only sits near zero and GAE keeps small residual angles; (b) step ablation on HaluEval plotting nComp against |ΔCE| for Fixed, Step 1-Only, Step 2-Only and GAE](/imgs/blogs/geometry-adaptive-explainer-for-faithful-dictionary-based-interpretability-under-fig4.webp)

This is the most honest experiment in the paper, and the one I would put first. If the faithfulness gap were the whole story, the method that drives it to zero should win. It does not.

![Step ablation redrawn as gap versus nComp for GPT-2 transcoders on HaluEval: Fixed sits at gap 7.63 and nComp 0.74, Step 1-Only at gap 0 but nComp 0.44, Step 2-Only at gap 5.88 and nComp 0.85, and GAE at gap 1.59 with the highest nComp 0.96](/imgs/blogs/geometry-adaptive-explainer-for-faithful-dictionary-based-interpretability-under-4.webp)

Laid out on the two axes the theory cares about, the picture is clear. Step 1-Only closes the gap from 7.63 to 0 and drops nComp from 0.74 to 0.44. Step 2-Only, which refits toward the old ID dictionary, raises nComp to 0.85 and cuts |ΔCE| to 0.0058 but leaves a gap of 5.88. The full method sits at gap 1.59, nComp 0.96, |ΔCE| 0.0014.

My reading: the gap is a necessary-ish ingredient, not a sufficient one. A rigid rotation preserves the dictionary's internal geometry but not its fit to the frozen codes, and the causal metrics care about that fit. Step 1 is best understood as a good **anchor** for the ridge refit, which is how the authors frame it too.

## Critique

**What is strong.** The decomposition into an irreducible floor and an explainer-dependent excess is clean and useful beyond this method; η above 0.99 under domain and adversarial shift says most OOD loss is fixable in principle. The method is genuinely cheap and closed-form, it keeps feature identities stable (which matters if you have labeled those features), and it applies to any sparsity mechanism because the encoder never moves. The step ablation is reported even though it complicates the story.

**Inconsistencies worth noticing.**

- The abstract and introduction say GAE "matches or surpasses all training-based baselines". The conclusion says it "outperforms all training-based baselines on 5 of 6 settings". The tables support the softer version: on Pythia-1.4B SAEs, Retrain wins nComp on FineWeb (1.681 vs 1.677) and nAOPC on Edgar (0.970 vs 0.968), and Finetune wins |ΔCE| on Pythia FineWeb transcoders.
- The theory leans on $\Pi_{\text{dec}} \approx \Pi_{\text{ID}}$, supported in the toy. In the real-model check (Table 6, $r = 64$), the GPT-2 SAE has $\Delta_{\text{ID}}(\Pi_{\text{dec}}) = 9.76$ out of a possible 11.31. Inverting the paper's own identity $\lVert \Pi_A - \Pi_B \rVert_F^2 = 2r(1 - \text{overlap})$ gives an overlap of about 0.26 (author-computed). For GPT-2 transcoders it is about 0.73. So for real SAEs, the dictionary's top subspace is mostly *not* the ID-active subspace, and Proposition 1's chain of reasoning applies loosely at best.
- In the GPT-2 SAE rows of Table 3, the selected configuration is α = 1 with no refit (Table 10). The "GAE" that wins those nine columns is Step 1-Only, the variant the transcoder ablation shows can hurt nComp. Both can be true across explainer types, but the paper does not discuss it.

**What is weak or missing.**

- **Per-cell tuning.** Rank $r$, $\lambda_{\text{geom}}$, $\lambda_{\text{pres}}$, α and $N$ are grid-searched per model and shift, with $r$ ranging from 4 to 1,024. Selection uses held-out OOD activations, which is fair, but the training-based baselines do not appear to get an equivalent search, and the hyperparameter sweep shows non-monotone behavior (|ΔCE| jumps from 0.0014 to 0.0121 when $N$ goes from 2,048 to 4,096, then falls back).
- **One seed.** Every evaluation uses seed 2026 and 1,000 prompts, with no error bars on the main tables. Several winning margins are in the third decimal.
- **A self-referential metric.** nComp is normalized by the logit range of the explainer's own reconstruction, and changing the decoder changes both $\ell_0$ and $\ell_\emptyset$. Values above 1 (GAE reaches 1.946) mean removing 32 features pushes the logit past the "all features off" point. That measures how concentrated the explainer's attribution is, which is related to, but not the same as, faithfulness to the model.
- **The scale-up is thin.** On Llama-3.1-8B, nComp moves by 0.0044 (about 0.6%, author-computed) and |ΔCE| by 0.005. That is consistent with "does no harm and helps a little", not with the GPT-2 effect sizes.

**What would change my mind.** If GAE's gains on GPT-2 and Pythia survived three or more seeds, an equal hyperparameter budget for Finetune, and a faithfulness metric computed against the original model's activations rather than the explainer's own reconstruction, I would treat the method as a default post-processing step. Conversely, if a held-out-shift evaluation (tune on FineWeb, test on Edgar) erased most of the gains, I would read GAE as a strong per-domain recalibration trick rather than a general fix.

**What I would try next.** Keep the residual $d - r$ singular directions instead of truncating them. Also, a related site post, [are sparse autoencoders useful for sparse probing](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing), found SAE features underperforming dense baselines out of distribution; rerunning that probing study with a GAE-adapted decoder would be a direct test of whether realignment fixes the downstream symptom.

## References

- Lim, S., Kim, H., Lee, A., and Song, K. (2026). *Geometry-Adaptive Explainer for Faithful Dictionary-Based Interpretability under Distribution Shift.* NeurIPS 2026. arXiv v2: [https://arxiv.org/abs/2605.21849](https://arxiv.org/abs/2605.21849). Venue page: [https://neurips.cc/virtual/2026/poster/150508](https://neurips.cc/virtual/2026/poster/150508).
- Code: [https://github.com/MLAI-Yonsei/GAE](https://github.com/MLAI-Yonsei/GAE)
- Related on this site: [Scaling and Evaluating Sparse Autoencoders](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders), [Transcoders Find Interpretable LLM Feature Circuits](/blog/paper-reading/ai-interpretability/transcoders-find-interpretable-llm-feature-circuits), [Are Sparse Autoencoders Useful? A Case Study in Sparse Probing](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing)
