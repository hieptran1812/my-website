---
title: "Capacity without Access: Why the Middle of an LLM Looks Stuck but Is Not Empty"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "A close reading of the ICML 2026 paper that splits mid-depth LLM layers into representational capacity and readout access, measures both with second-moment geometry and an unembedding-subspace ratio, and tests the split with a training-time route that is removed before inference."
tags: ["paper-reading", "representation-geometry", "residual-stream", "effective-rank", "spectral-analysis", "unembedding", "mechanistic-interpretability", "large-language-models", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Capacity without Access: Reinterpreting the Mid-Depth Spectral Plateau in LLMs"
  authors: "Seong-Min Kang, Woo-Seong Yun, Nahyun Lee, Yoon-Sik Cho"
  venue: "ICML 2026 (PMLR 306)"
  url: "https://proceedings.mlr.press/v306/kang26r.html"
---

> [!tldr]
> - **The claim.** The middle layers of a pre-norm LLM change their hidden states little, which has been read as stagnation. The authors argue the middle keeps its spectral diversity (capacity) but couples weakly to the directions the output head reads (access).
> - **How they test it.** A training-time route, the Depth-Aware Diagnostic Intervention (DDI), adds a summary of intermediate layers to the final hidden state. The backbone is distilled to reproduce it, then the route is deleted before inference.
> - **The most striking pattern.** After DDI, effective rank in the plateau (layers 10 to 12 of Llama-3-8B) moves by +0.0011, while the readout access ratio near the top layers rises and accuracy improves by 0.4 to 0.9 points averaged over four model families.
> - **Where to be careful.** The behavioral gains sit at one to three standard deviations, the access ratio barely moves in the plateau itself, the plateau's effective rank is only about 1.2, and the paper's Figure 9 and Table 4 disagree by roughly ten times on how large access is. The paper is a diagnosis with a plausible story, not a proof.

## The puzzle: rich semantics from layers that barely move

Two literatures disagree about the middle of a transformer. Probing work finds that deeper layers encode more abstract semantics than shallow ones, so representations seem to keep developing with depth. Residual-dynamics work finds that, past the first few layers, each layer's update is small and aligned with what is already there, so representations seem to freeze.

If the hidden state hardly moves from layer 10 to layer 20, where does the extra semantic structure come from? The paper separates two questions that are usually merged:

- **Q1, capacity.** Do successive layers preserve a rich, diverse set of encoded features?
- **Q2, access.** If the features are there, how much of them reaches the final prediction?

Its answer is "yes, and not much". The framing is useful even where the evidence is thin, because it turns a vague word ("stagnation") into two quantities you can measure separately. If you read our earlier post on [why the middle of a language model often beats its last layer](/blog/paper-reading/ai-interpretability/layer-by-layer-uncovering-hidden-representations-in-language-models), this paper is a candidate explanation for that result: the middle is good, and the last layer does not use all of it.

![A 2D sketch: a wide cloud of hidden states with large principal axes, a steep readout line, and one hidden vector whose projection onto the line is short](/imgs/blogs/capacity-without-access-reinterpreting-the-mid-depth-spectral-plateau-in-llms-1.webp)

Capacity is how widely the cloud spreads. Access is how long a typical point's shadow is on the readout direction. A wide cloud can still cast a short shadow if its long axis points away from the readout. The right panel, the same cloud turned toward the readout, is deliberately exaggerated; the measured change after the paper's intervention is a few hundredths.

The paper's opening symptom is mean attention entropy (MAE): across Llama 1, 2 and 3 it is high in early layers and lower in deeper ones, with the early high-entropy regime shorter in later generations. The authors note this cannot distinguish "structure forms earlier" from "rich structure reached through fixed routing", so it motivates the study rather than supporting it.

## Technique 1: measuring "near-identity" without overclaiming

**The problem.** "The middle layers do nothing" is a slogan. To test it you need numbers that say how much each layer changes the state, and in which direction.

**The analogy.** A ship's log of small course corrections does not prove the ship is drifting. Tiny turns can add up to a big change of heading, so you need both the size of each correction and its angle to the current course.

**The mechanism.** In a pre-norm transformer each layer adds a residual update:

$$
H^{(l)} = H^{(l-1)} + F^{(l)}\big(H^{(l-1)}\big), \qquad U^{(l)} := F^{(l)}\big(H^{(l-1)}\big) \in \mathbb{R}^{T \times d}
$$

Here $H^{(l)} \in \mathbb{R}^{T \times d}$ is the hidden state for $T$ tokens of width $d$ at layer $l$, and $F^{(l)}$ is that layer's attention plus MLP block. The authors pool over tokens with an operator $\phi$ (mean or last token) to get one vector per input: $h^{(l)} = \phi(H^{(l)})$ and $u_l = \phi(U^{(l)})$.

They then split the pooled update into a part parallel to the current state and a residual orthogonal to it:

$$
u_l = \rho_l\, h^{(l-1)} + e_l, \qquad \rho_l := \frac{\langle u_l, h^{(l-1)} \rangle}{\lVert h^{(l-1)} \rVert^2}
$$

The scalar $\rho_l$ says how much the update stretches or shrinks the state along its own direction. The vector $e_l$ is everything else, the part that can turn the state.

Three indicators follow from these pieces:

| Indicator | Formula | What it measures |
| --- | --- | --- |
| Relative update magnitude | $r_l = \lVert u_l \rVert / \lVert h^{(l-1)} \rVert$ | How big the update is |
| Input-output similarity | $c_{io,l} = \cos(h^{(l-1)}, h^{(l)})$ | How similar consecutive states are |
| Pooled update alignment | $c_{up,l} = \cos(u_l, h^{(l-1)})$ | How parallel the update is to the state |

By definition the projection coefficient factors as $\rho_l = c_{up,l}\, r_l$. That identity is the hinge of the whole local analysis: if either the update is small or it points sideways, the radial term is small.

![Figure 2 from Kang et al. (2026): layer-wise residual update magnitude and input-output similarity, showing a near-identity mid-depth regime](/imgs/blogs/capacity-without-access-reinterpreting-the-mid-depth-spectral-plateau-in-llms-fig2.webp)

**What the measurement shows.** Read roughly off the plot for Llama-3: $r_l$ falls from above 2 at the first layer to around 0.6 by layer 5 and settles near 0.4 to 0.5 over layers 15 to 28, while $c_{io,l}$ climbs to about 0.9 by layer 3 and stays there until the end. The surprise is $c_{up,l}$: it sits between 0 and 0.15 rather than near one. So the updates are modest and, after pooling, roughly orthogonal to the state. In the last layer $r_l$ rises again and $c_{io,l}$ dips, which reads as the model reshaping its representation for the output head.

**A worked micro-example (author-computed).** Take a plateau layer with $r_l = 0.45$ and $c_{up,l} = 0.05$. Then $\rho_l$ is about 0.023, and the uniform scaling it implies, $(1+\rho_l)^2$, is about 1.045. Most of the update lives in the orthogonal part $e_l$. A useful sanity check: if an update of relative size 0.45 were exactly orthogonal, the cosine between input and output would be ${1/\sqrt{1 + 0.45^2}}$, about 0.91. That matches the plotted $c_{io,l}$ of about 0.9, so the three curves are mutually consistent. So "near-identity" means the state turns about 24 degrees per layer while barely changing length.

**When it fails.** The authors flag the caveat themselves. A pooled cosine near zero does not mean each token's update is orthogonal to its state; it can come from cancellation across samples. Prior work found token-level alignment high, so $c_{up,l} \approx 0$ is a statement about the pooled average, not about mechanism.

## Technique 2: what small updates do to the spectrum

**The problem.** Knowing that updates are small and sideways does not yet say anything about capacity. Capacity, in this paper, is the diversity of directions the representations span, read off the second-moment matrix.

**The analogy.** Picture the cloud of pooled hidden states as an ellipsoid whose axis lengths are the eigenvalues. A small update can inflate it, squash it, or rotate it. The paper's claim is that the middle layers mostly rotate it, slowly.

**The mechanism.** Treat the pooled map from one layer to the next as a local linear surrogate,

$$
h^{(l)} \approx A_l\, h^{(l-1)}, \qquad A_l = (1+\rho_l)\, I + E_l
$$

where $I$ is the identity and $E_l$ collects the non-parallel first-order part, now as a matrix shared across the data distribution. The uncentered second moment $\Sigma_l = \mathbb{E}[h^{(l)} h^{(l)\top}]$ then propagates as $\Sigma_l \approx A_l \Sigma_{l-1} A_l^\top$. Expanding and dropping second-order terms in $\rho_l$ and $E_l$ gives the paper's Eq. 11:

$$
\Sigma_l \approx \Sigma_{l-1} + 2\rho_l\, \Sigma_{l-1} + 2\,\mathrm{sym}\big(E_l\, \Sigma_{l-1}\big), \qquad \mathrm{sym}(M) = \tfrac{1}{2}(M + M^\top)
$$

Read the three terms one at a time. The first is the previous geometry, carried forward by the residual connection. The second multiplies every eigenvalue by the same factor, so it changes scale but not shape. The third is the only term that can change which directions are long, and it is the one that rotates the ellipsoid.

![Two panels: an eight-bar eigenvalue spectrum and its ellipse at layer l-1, then nearly identical bars and the same ellipse turned by about twelve degrees at layer l](/imgs/blogs/capacity-without-access-reinterpreting-the-mid-depth-spectral-plateau-in-llms-2.webp)

**How stable is the spectrum?** Weyl's inequality bounds how far the eigenvalues $\lambda_i^{(l)}$ can move from a uniformly scaled copy of the previous ones:

$$
\Big|\lambda_i^{(l)} - (1+\rho_l)^2\, \lambda_i^{(l-1)}\Big| \;\le\; 2\,\lVert \Sigma_{l-1} \rVert_2\, \lVert E_l \rVert_2 + \text{h.o.t.}
$$

Here $\lVert \cdot \rVert_2$ is the spectral norm and "h.o.t." means higher-order terms. With $\rho_l$ small, the scaled spectrum is almost the old one, and the deviation is controlled linearly by $E_l$: the eigenvalue profile cannot jump between adjacent layers.

**Worked micro-example (author-computed).** Take a top eigenvalue of 10, $\lVert \Sigma_{l-1} \rVert_2 = 10$, and $\lVert E_l \rVert_2 = 0.03$. The bound allows each eigenvalue to drift by at most 0.6 per layer (6% of the top one) from the scaled profile. Across ten plateau layers that could add up, which is why the paper also measures effective rank directly.

**When it fails.** The bound limits how much the spectrum changes, not which way the eigenvectors turn, so "orientation drifting" is an interpretation of $E_l$. The authors label the rotation story (Appendix B.4) heuristic and do not claim $E_l$ is skew-symmetric, which a pure rotation would need. Their Table 1 sums up: stable eigenvalue scale means capacity preserved; gradual rotation means coupling to output directions may weaken. The second row is the hypothesis the rest of the paper tests.

## Technique 3: an intervention that is deleted before you measure

**The problem.** Correlational geometry cannot show that mid-depth features matter for prediction. The authors need an intervention that changes only how intermediate states reach the readout, and leaves no extra machinery behind.

**The analogy.** Imagine a manager who reads only the last memo in a chain. Staple a summary of the middle drafts to it for a while, train the last writer to include that content unaided, then remove the stapler. If the final memos stay better, the middle drafts had something worth reading.

![Figure 3 from Kang et al. (2026): DDI aggregates intermediate hidden states with local and global aggregators and adds a small summary to the final representation during training](/imgs/blogs/capacity-without-access-reinterpreting-the-mid-depth-spectral-plateau-in-llms-fig3.webp)

**The mechanism.** DDI builds a summary vector $R_t \in \mathbb{R}^d$ for each token $t$ from the backbone's own intermediate hidden states and adds a scaled copy to the final layer:

$$
\tilde{h}_t^{(L)} = h_t^{(L)} + \gamma\, R_t, \qquad t = 1, \dots, T, \qquad \gamma \ll 1
$$

Here $h_t^{(L)}$ is the original final-layer state at token $t$, $L$ is the depth, and $\gamma$ is the intervention strength, kept small so the residual stream remains dominant. The summary comes from a two-stage aggregator: linear projections compress blocks of layers (four per block for Llama-3-8B) into local summaries, and a head-wise 1D convolution mixes them across depth into $R_t$.

Three auxiliary losses shape the route, plus the ordinary task loss:

| Loss | Formula | Job |
| --- | --- | --- |
| $\mathcal{L}_{orth}$ | mean of $\cos(R_t, H_t^L)^2$ | push $R_t$ toward what the final layer lacks |
| $\mathcal{L}_{ca}$ | one minus mean centered cosine of $R_t$ and $H_t^L$ | keep $R_t$ semantically coherent |
| $\mathcal{L}_{cs}$ | one minus mean $\cos(\mathrm{sg}[\tilde{H}_t], H_t^L)$ | train the backbone to reproduce the augmented state |

The stop-gradient $\mathrm{sg}[\cdot]$ in $\mathcal{L}_{cs}$ makes the augmented state a fixed target the backbone must learn to produce on its own. That is internalization. Afterwards the module is discarded, so every evaluation runs on the plain backbone.

The first two losses pull in different directions, raw orthogonality against centered correlation. Both can hold when the mean vector is large, but the paper never reports the values the losses reach.

**When it fails.** Internalization updates backbone weights, so DDI is a fine-tuning recipe with a probe-shaped motivation. The authors concede the results do not prove the features were fully formed before fine-tuning.

## Technique 4: the access ratio

**The problem.** "Access" needs a number. The output logits are $W_U h^{(L)}$, so a natural proxy is how much of a hidden state's energy lies in the directions the unembedding matrix $W_U \in \mathbb{R}^{|V| \times d}$ cares about most.

**The mechanism.** Sample $m$ rows of $W_U$ (non-special tokens, fixed seed) into $W_s$, take the top-$k$ eigenvectors of $W_s^\top W_s$ as $B_{out} \in \mathbb{R}^{d \times k}$ with $k = 64$, and form the projector $P_{out} = B_{out} B_{out}^\top$. The access ratio at layer $l$ is

$$
\mathcal{A}_l = \frac{\mathbb{E}\big[\lVert P_{out}\, h^{(l)} \rVert_2^2\big]}{\mathbb{E}\big[\lVert h^{(l)} \rVert_2^2\big]}
$$

the fraction of representation energy inside the readout subspace. $B_{out}$ is computed once from the base model and frozen, so comparisons between baseline and DDI-trained models reflect changes in representations, not in the head. The authors report that trends were stable for $k$ in 32, 64 and 128.

![A worked grid: a 4-dimensional vector with squared entries, energy 10 of 15 inside the readout subspace, then bars comparing a random-subspace floor with measured Llama-3 access ratios](/imgs/blogs/capacity-without-access-reinterpreting-the-mid-depth-spectral-plateau-in-llms-3.webp)

**Worked micro-example.** Let $d = 4$ and $h = (3, 1, 2, 1)$, and say the readout subspace is the first two coordinates. The squared entries are 9, 1, 4 and 1. Energy inside the subspace is 10 out of 15, so the access ratio is 10/15, about 0.67.

**The reference point the paper omits (author-computed).** For an isotropic vector, a random 64-dimensional subspace of Llama-3-8B's 4,096-dimensional residual stream would capture 64/4096, about 0.016 of the energy. Any access ratio should be read against that floor.

![Figure 9 from Kang et al. (2026): layer-wise unembedding-subspace access ratio for baseline versus internalized models](/imgs/blogs/capacity-without-access-reinterpreting-the-mid-depth-spectral-plateau-in-llms-fig9.webp)

In Figure 9 the curve sags to roughly 0.025 to 0.03 over layers 5 to 18 (values read off the plot), which is under twice the isotropic floor. That is genuinely weak access. It then climbs steeply after layer 22, peaking near 0.15 to 0.18 around layers 25 to 30 before dropping to about 0.1 at the last layer. The baseline and DDI curves overlap almost exactly up to layer 22; DDI sits about 0.01 to 0.03 higher in the readout-facing band.

Here is a real inconsistency. Table 4 reports access ratios of 0.339 to 0.365 at layers 7, 17 and 27 for the pretrained, LoRA and DDI models, which is about ten times the values Figure 9 shows at the same layers, and flat across depth rather than sagging in the middle. Both are described as the same metric $\mathcal{A}_l$. A different pooling operator, $k$, or prompt set could explain the gap, but the paper does not say which, so the absolute level of "access" depends on which exhibit you trust. The direction of the DDI effect agrees in both.

**When it fails.** Appendix D says it plainly: this is a subspace-energy measure, not a logit attribution. A state can have plenty of energy in the top head directions and still produce the wrong token.

## What changed after DDI, layer by layer

The paper compares a LoRA-tuned Llama-3-8B with the same model trained with DDI and then stripped of it, through four lenses:

- **CKA (Fig. 4).** Similarity between the terminal layer and earlier layers drops: the last layer arranges examples differently.
- **Effective rank and log-determinant (Figs. 5, 6).** The mid-depth plateau stays close to baseline. DDI did not inflate capacity.
- **SVCCA (Figs. 7, 8).** The shared subspace between the final layer and shallow or middle layers grows.
- **Access ratio (Fig. 9).** Coupling to the head subspace grows near the readout.

![Figure 5 from Kang et al. (2026): layer-wise effective rank for Llama3 versus Llama3 trained with DDI](/imgs/blogs/capacity-without-access-reinterpreting-the-mid-depth-spectral-plateau-in-llms-fig5.webp)

Look at the scale of Figure 5, though. Effective rank collapses from about 9.5 at the first layer to about 1.2 at layer 1 and stays near 1.2 to 1.5 until layer 18, before climbing to about 7 at layer 31 (read off the plot). The two curves lie on top of each other. An effective rank near one means the uncentered second moment is dominated by a single direction, most likely the shared mean of the pooled states. "Stable" is clearly true. "Rich spectral diversity" is harder to square with a number that small, and a centered covariance would have been the more informative capacity measure.

The cleanest summary is Table 5, which splits the change into a plateau window and a final window:

| Metric | Plateau change (L10–L12) | Final change (L29–L31) |
| --- | --- | --- |
| Effective rank | +0.0011 | +0.1509 |
| Participation ratio | -0.0005 | +0.0335 |
| Access ratio | -0.0024 | +0.0140 |

The plateau's capacity metrics barely move, as claimed. But its access ratio does not rise either; it falls slightly, and the gain sits near the top. The evidence supports "the top layers now draw more from the middle" better than "the middle became more accessible".

Table 4 adds a pretrained anchor: at layers 7, 17 and 27 the DDI model stays closer to the pretrained backbone under CKA (0.943, 0.934, 0.893) than LoRA does (0.919, 0.930, 0.860), while showing higher access at each layer. This is the paper's best argument against "DDI simply rewrote the network". Attention entropy also broadens: averaged over 1,172 ARC-Challenge prompts, layer 30 goes from 0.80 to 1.18.

## Results: small, consistent, and near the noise

The behavioral test uses four 7–8B models: Llama-3-8B, Qwen2-7B, Mistral-7B and Phi-3.5-Mini. Each is LoRA-tuned (rank 16, alpha 32, three epochs) either plainly or with DDI, on a 170k-sample commonsense mix and a 10k-sample arithmetic mix. Every number is the internalized backbone with DDI removed, averaged over five seeds.

| Model | Commonsense avg (LoRA to +DDI) | Arithmetic avg (LoRA to +DDI) |
| --- | --- | --- |
| Llama-3-8B | 84.7 to 85.2 (+0.5) | 75.8 to 76.6 (+0.8) |
| Qwen2-7B | 86.9 to 87.3 (+0.4) | 76.5 to 76.9 (+0.4) |
| Mistral-7B | 82.1 to 82.9 (+0.8) | 66.9 to 67.8 (+0.9) |
| Phi-3.5-Mini | 85.5 to 86.0 (+0.5) | 74.0 to 74.4 (+0.4) |

Averaged across the four models (author-computed), DDI adds about 0.55 points on commonsense and about 0.63 on arithmetic. The largest single gains are AQuA for Llama-3 (+2.0) and BoolQ for Llama-3 (+1.9). Standard deviations on the averages are 0.2 to 1.5 points, so several gains sit within one or two of them. The authors read a task-dependent pattern: multi-step sets (GSM8K, SVAMP, AQuA) and ARC-Challenge move more, while AddSub and MultiArith move less.

![Two bar panels: parameter-matched control routes against the hierarchical DDI route, and single-loss additions and removals against the full objective, on an axis starting at 75](/imgs/blogs/capacity-without-access-reinterpreting-the-mid-depth-spectral-plateau-in-llms-4.webp)

The control experiments are where the argument earns its keep. With a parameter budget of about 15M for every variant, a depth-unaware mean-pooling route and a learned weighted-sum route both score 75.8 on Llama-3 arithmetic, against 75.7 for plain LoRA. The hierarchical DDI route scores 76.6. So extra parameters and an extra pathway alone do nothing; the structured aggregation over depth is doing the work.

The loss ablation (Table 13) tells a similar story. Adding only $\mathcal{L}_{orth}$ gives 75.6, only $\mathcal{L}_{ca}$ gives 75.7, only $\mathcal{L}_{cs}$ gives 76.0, and the full objective gives 76.6. Removing $\mathcal{L}_{cs}$ from the full objective drops it to 75.8. Internalization is the main driver, and the other two losses act as regularizers that only help in combination. Aggregation granularity matters too: 4 local and 8 global groups is best, and overly coarse grouping falls to 75.2.

The qualitative examples cut both ways. On an SVAMP card-transfer problem the DDI model finds the 31 transferred cards and answers 265 where the baseline says 499; on an AddSub turnip question it adds the pumpkins too and answers 360 instead of 242.

**What might not transfer.** Everything is pre-norm, 4B to 8B, and LoRA-based, as the authors note. Post-norm or Mix-LN networks may route the middle differently, and full fine-tuning may close the access gap without any auxiliary route.

## Critique

**What is strong.** The capacity/access split is clean and reusable, and each half gets its own measurement. The spectral analysis is honest about being first-order and partly heuristic. The parameter-matched controls are the right controls, and removing the module before evaluation kills the objection that the gain is extra inference capacity.

**What is weak.**

- **The effect size.** Gains of 0.4 to 0.9 average points, with per-dataset standard deviations up to 2.0, are compatible with the story but not strong confirmation of it. No significance test is reported.
- **Two incompatible access levels.** Figure 9 puts mid-depth access near 0.03, under twice an isotropic random-subspace floor of 0.016 (author-computed). Table 4 puts it near 0.34, about 21 times that floor, at the same layers. Only one of these supports "weak access", and the paper does not reconcile them. A stated floor and ceiling would fix this.
- **Capacity measured on an uncentered moment.** The plateau effective rank in Figure 5 is about 1.2. On an uncentered second moment that mostly measures the mean direction, so "broad representational span" is asserted more than shown.
- **An internal tension on capacity.** Section 4.3 says DDI does not expand capacity; Appendix G.4 says it enhances "representational richness near the output", and Table 5 shows final-window effective rank up by 0.15. Both hold only if "capacity" means mid-depth capacity.
- **Task story vs the table.** BoolQ is grouped with low-headroom tasks yet gives Llama-3's largest commonsense gain (+1.9); WinoGrande is called mixed yet is Mistral's largest (+1.5).
- **Bookkeeping and scope.** The Llama-3 arithmetic baseline is 75.8 in Table 3 but 75.7 in Tables 6 and 13, and both control tables cover Llama-3 arithmetic only.
- **Version note.** I read the PMLR proceedings PDF; I could not find an arXiv version, so all numbers above are from that version.

**What would change my mind.** Two results would sink the access story. If the same recipe with $R_t$ built from the final layer only matched DDI's gains, depth would not be the ingredient. If a linear readout on frozen mid-depth states did no better than the last layer on these benchmarks, there would be no unused capacity to access. Conversely, a per-token logit-attribution version of the access ratio that rises after DDI would make the claim much stronger.

## How this fits with nearby work

The [residual stream dynamics](/blog/paper-reading/ai-interpretability/dynamics-of-the-transformer-residual-stream-coupling-spectral-geometry-to-networ) post looks at how training shapes the spectral geometry of updates through depth, the mechanism this paper treats with a first-order surrogate. Work on mid-depth intrinsic-dimension peaks makes a capacity claim in this paper's vocabulary. "Capacity without access" explains how both can hold: the middle builds the representation, and the top does not read all of it.

I would not adopt DDI for half a point of accuracy. I would use the capacity/access split, with a centered covariance and a random-subspace floor added, as a diagnostic next time a model's middle looks "stuck".

## References

- Kang, S.-M., Yun, W.-S., Lee, N., and Cho, Y.-S. *Capacity without Access: Reinterpreting the Mid-Depth Spectral Plateau in LLMs.* ICML 2026, PMLR 306. [Proceedings page](https://proceedings.mlr.press/v306/kang26r.html), [PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/kang26r/kang26r.pdf), [ICML poster page](https://icml.cc/virtual/2026/poster/60763).
- Li, J. and Papyan, V. *Residual Alignment: Uncovering the Mechanisms of Residual Networks.* NeurIPS 2023.
- Belrose, N. et al. *Eliciting Latent Predictions from Transformers with the Tuned Lens.* arXiv:2303.08112, 2023.
- Related posts on this site: [Layer by Layer: why the middle of a language model often beats its last layer](/blog/paper-reading/ai-interpretability/layer-by-layer-uncovering-hidden-representations-in-language-models), [Dynamics of the transformer residual stream](/blog/paper-reading/ai-interpretability/dynamics-of-the-transformer-residual-stream-coupling-spectral-geometry-to-networ).
