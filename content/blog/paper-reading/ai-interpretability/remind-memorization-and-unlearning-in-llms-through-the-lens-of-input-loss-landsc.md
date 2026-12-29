---
title: "REMIND: Reading Residual Memorization from the Shape of the Input Loss Landscape"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How REMIND probes the loss around an input with embedding-proximity perturbations, why unlearned examples sit on flat plateaus while retained ones sit in sharp basins, what its 14 curvature features really measure, and how far the 82% multi-class AUC can be trusted."
tags: ["paper-reading", "interpretability", "machine-unlearning", "input-loss-landscape", "residual-memorization", "membership-inference", "loss-geometry", "black-box-auditing", "acl-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "REMIND: Memorization and Unlearning in LLMs Through the Lens of Input Loss Landscapes"
  authors: "Liran Cohen, Yaniv Nemcovesky, Avi Mendelson"
  venue: "ACL 2026 (Long Papers)"
  url: "https://aclanthology.org/2026.acl-long.2215/"
---

> [!tldr]
> - **Claim.** After an LLM is "unlearned" on some data, those examples leave a fingerprint in the loss around them. Probe the model with slightly reworded versions of an input and look at how the loss moves: unlearned examples sit on flat, quiet plateaus, while retained training examples sit in sharp basins and unseen examples sit in jagged, higher-loss terrain.
> - **Why it matters.** Most unlearning audits check one number on the exact forgotten sentence. If unlearning only pushes that number up, a pointwise check passes while the model still treats the neighborhood of the sentence differently. REMIND reads that difference using loss queries alone.
> - **Most surprising result.** A random forest on 14 neighborhood statistics separates retained, forgotten and holdout examples with about 82% multi-class ROC-AUC, against roughly 50 to 62 for the black-box baselines, and the gap at 1% false-positive rate is about two to three times.
> - **Where it breaks.** On TOFU with SimNPO the detector falls to 55 to 74 multi-class AUC, it needs labeled calibration data, several of its 14 features are algebraically the same quantity, and the "black-box" claim sits awkwardly next to features named "gradients with respect to embeddings".

Unlearning is the promise that a deployed model can be made to forget something specific, a person's data, a copyrighted book, a hazardous procedure, without retraining from scratch. The hard part is not running an unlearning algorithm. It is proving that the algorithm worked. This ACL 2026 paper by Liran Cohen, Yaniv Nemcovesky and Avi Mendelson argues that the proof cannot come from the forgotten sentence alone. It has to come from the sentence's neighborhood.

The analysis below follows the venue PDF (ACL Anthology, 39 pages including appendix). I walk through the three moving parts, the geometric finding, the numbers, and then the places where the paper is weaker than its headline.

## The problem: a single loss value cannot tell you what was forgotten

Every evaluation in the paper sorts examples into three **memorization states**:

| State | What it is | What a perfect unlearner should do |
| --- | --- | --- |
| Retained | In the training set, not targeted for removal | Keep it fitted (low loss) |
| Forgotten | In the training set, targeted for removal | Make it look unseen |
| Holdout | Never seen in training or unlearning | Nothing, it is the control |

The common audit computes one statistic per example on the exact text: the loss, a ROUGE-L match of the model's continuation, a Zlib-normalized likelihood, or MIN-K%++, which averages the least likely tokens. If forgotten examples now score like holdout examples, the audit declares success.

The flaw is that unlearning methods are optimized to move exactly this kind of number. The paper's own observation is that forgotten losses end up *between* the two other groups: bounded above by the largest holdout loss and below by the smallest retained loss. Pointwise losses for the three groups overlap, so a threshold on loss cannot cleanly sort them.

Residual memorization, the paper's term following Hsu et al. (2025), is knowledge that survives unlearning and leaks through *related* inputs even when the exact sentence is no longer recalled. If the leak shows up on related inputs, the audit should query related inputs. That is the whole motivation for looking at a landscape instead of a point.

![Figure 1 from Cohen et al. (2026): input loss landscapes around a forgotten, a holdout and a retained example, with the target in red and perturbed neighbors in white, projected to 2D](/imgs/blogs/remind-memorization-and-unlearning-in-llms-through-the-lens-of-input-loss-landsc-fig1.webp)

## Background: what an input loss landscape is

The more familiar loss landscape is over *weights*: fix the data, wiggle the parameters, and watch the training loss. Sharp minima in weight space are linked to poor generalization. The **input loss landscape (ILL)** flips the roles. Fix the model, wiggle the *input*, and watch the model's loss on each wiggled version.

An analogy: you are blindfolded on a hillside and want to know what kind of ground you are on. Standing still tells you your altitude and nothing else. Take five small steps in random directions and note the altitude after each, and you learn whether you are at the bottom of a narrow gully, on a flat terrace, or on broken scree. REMIND is those five steps, taken in sentence space.

Formally, the paper defines the landscape around input $x$ as a set of points pairing each neighbor with the model's loss on it:

$$
G_x = \{\, (x', \ell_M(x')) \mid x' \in N_m(x) \,\} \subset \mathbb{R}^{d+1}
$$

Here $M$ is the target LLM, $\ell_M(x')$ is its language-modeling loss on text $x'$, $N_m(x)$ is a semantic neighborhood of $x$, and $d$ is the embedding dimension used to place $x'$. In computer vision, sharpness of this input-space surface has been tied to memorization and adversarial vulnerability; Zheng et al. (2023) found adversarial NLP examples sit in sharper regions. REMIND asks whether unlearning leaves a comparable signature.

![Figure 2 from Cohen et al. (2026): the REMIND pipeline, from an input through neighbor generation and feature extraction to a classifier that outputs the memorization state](/imgs/blogs/remind-memorization-and-unlearning-in-llms-through-the-lens-of-input-loss-landsc-fig2.webp)

The pipeline has three steps: generate neighbors, compute curvature-style statistics from their losses, and classify. Each gets its own section below.

## Technique 1: embedding-proximity perturbations

**The problem it solves.** To sample a landscape over text, you need neighbors that are close in meaning and controllably close. Adding Gaussian noise to embeddings produces vectors that correspond to no real sentence. Masked-language-model rewrites (mask a token, let BERT fill it) produce fluent text but can drift far in meaning, and they cost a forward pass of a second model per variant.

**The intuition.** Swap a few words for their nearest neighbors in a fixed embedding table. "dog" might become "dogs" or "puppy", "riverbank" might become "river banks". The sentence stays recognizably the same, and two knobs control how far it moves: how many words get swapped and how far down the neighbor list you are allowed to reach.

**The mechanism.** For each of $K$ variants, walk the tokens of the input. For each token, draw a neighbor rank $j$ uniformly from ${1}$ to $m$, look up the $j$-th nearest token by cosine similarity of embeddings, and substitute it with probability $p$.

**The math.** With vocabulary $V$, input $x_{1:n} \in V^n$, $x_i^{(j)}$ the $j$-th nearest neighbor of token $x_i$, and $R_p(a, b)$ a function that returns $b$ with probability $p$ and $a$ otherwise, the paper writes the neighborhood set as:

$$
S^K = \Big\{ \big\{ R_p\big(x_i,\, x_i^{(j_i)}\big) \big\}_{i=1}^{n} \;\Big|\; j_i \sim U(1, m) \Big\}_{\alpha=1}^{K}
$$

Each of the $K$ elements is one perturbed sentence. The expected number of swapped tokens per variant is $p \cdot n$, and $m$ sets a semantic radius: small $m$ keeps substitutions to near-synonyms and inflections, large $m$ reaches further. The default configuration in the main results is $m = 20$, $K = 15$, $p = 0.6$. Neighbors are looked up with the GPT-2 tokenizer and an external embedding table, not the target model's, so the same perturbations can be reused across LLMs.

![Worked example of embedding-proximity perturbation on one sentence: each token's nearest embedding neighbors listed beneath it, and three variants with swapped tokens highlighted](/imgs/blogs/remind-memorization-and-unlearning-in-llms-through-the-lens-of-input-loss-landsc-2.webp)

**A tiny worked example.** The paper's own illustration (with $p = 0.2$, $m = 5$) takes "I'm going with my dog to the park this weekend..." and produces "I'm going with my dog with the parkThis weekend..." at cosine similarity 0.97 to the original. An MLM rewrite of the same sentence produced "I'm going with my family to central park this weekend..." at similarity 0.72. The EPP variant is uglier but closer; the MLM variant is fluent but is a different sentence about a different companion.

**Why it works, and when it fails.** Appendix B.2 reports EPP similarity above 0.95 at small $p$ and $m$, falling smoothly to about 0.75 to 0.85 at large settings, while MLM rewrites plateau around 0.80 to 0.90 regardless of parameters. EPP generated 100 neighbors in about 0.5 seconds versus 10 to 30 seconds for MLM. The failure mode is the flip side of the design: the variants are not natural text. "parkThis" is a tokenization artifact, not something a user would type, so part of the measured loss change may be the model reacting to broken grammar rather than to distance from memorized content.

## Technique 2: curvature-aware features from loss queries

**The problem it solves.** Given $K$ neighbor losses, existing neighborhood membership-inference methods collapse them to one scalar, usually the mean or the max. That throws away the shape. A plateau and a narrow basin can have the same mean.

**The intuition.** Describe the neighborhood the way a surveyor would: how high is the center, how high are the surroundings on average, how far up and down they go, and how uneven they are. Uneven, steep surroundings mean sharp curvature. Even, gentle surroundings mean a flat plateau.

**The mechanism and the math.** Let $\ell_0 = \ell_M(x)$ be the loss on the original input and $\ell_i = \ell_M(x'_i)$ the loss on the $i$-th neighbor, for $i = 1, \dots, K$. Define the deltas $\Delta_i = \ell_i - \ell_0$, the rise from the center to each neighbor. The core statistics are:

$$
\mu_\ell = \frac{1}{K}\sum_{i=1}^{K} \ell_i, \qquad
\mathrm{Var}_\ell = \frac{1}{K}\sum_{i=1}^{K} (\ell_i - \mu_\ell)^2, \qquad
\mu_\Delta = \frac{1}{K}\sum_{i=1}^{K} \Delta_i
$$

The full vector has 14 entries: original loss $\ell_0$; mean, max and min neighbor loss; standard deviation and variance of neighbor losses; mean, max and min delta; variance of deltas; mean, max and variance of the gradient norm $\lVert \nabla_x \ell_M(x'_i) \rVert_2$; and a "volatility" $\nu_x$, defined in Table 4 as $\sqrt{\mathrm{Var}_\Delta}$. The paper calls variance its "sharpness proxy". This is an empirical stand-in for curvature, not a Hessian: a high spread of neighbor losses around a low center is what a sharp basin looks like from the inside.

![Toy neighbor losses for one retained, one forgotten and one holdout input: five bars each against the original loss, with mean, variance and largest rise printed under each panel](/imgs/blogs/remind-memorization-and-unlearning-in-llms-through-the-lens-of-input-loss-landsc-3.webp)

**A tiny worked example (author-computed toy numbers, not from the paper).** Take five neighbors per input.

| | Original loss | Neighbor losses | Mean | Variance | Largest rise |
| --- | --- | --- | --- | --- | --- |
| Retained | 0.8 | 1.6, 2.4, 1.1, 3.0, 1.9 | 2.0 | 0.43 | 2.2 |
| Forgotten | 2.0 | 2.05, 1.95, 2.10, 2.00, 1.90 | 2.0 | 0.005 | 0.10 |
| Holdout | 3.0 | 3.5, 2.6, 4.1, 2.9, 3.4 | 3.3 | 0.27 | 1.1 |

The retained and forgotten rows have the *same* mean neighbor loss, so a method that averages neighbors (the SPV-MIA-mean style) cannot tell them apart. Variance separates them by a factor of nearly 90. The largest rise separates them too, because the retained example sits at the bottom of a pit. This is the paper's argument in miniature.

**When it fails.** The features only see what the perturbations reach. If an unlearning method suppresses a fact along a direction EPP never samples (say, a specific entity name the swaps never touch), the neighborhood can look flat for the wrong reason. And as the critique section shows, the 14 features overlap heavily, which matters for how the paper interprets them.

## Technique 3: a lightweight three-way classifier

The feature vector goes into a logistic regression or a random forest trained to predict retained, forgotten or holdout. Training uses a labeled split (test size 0.2), "consistent with prior unlearning evaluation methodologies".

The headline metric is one-vs-rest ROC-AUC for each class, macro-averaged into a multi-class AUC. The paper also reports the score "at 1% FPR", the regime that matters for an auditor who cannot afford many false accusations. In plain terms: how many true positives the detector catches when it is only allowed to wrongly flag one example in a hundred.

This step is the least novel and the most consequential. It means REMIND is a *supervised* detector. Someone has to hand it labeled retained, forgotten and holdout examples from the same model before it can audit the rest. That is realistic for a lab auditing its own unlearning run, and less realistic for an outside party checking a vendor's claim.

## The geometric finding: forgotten examples live on plateaus

The setup spans three benchmarks and six unlearning methods. WMDP (hazardous-knowledge removal) is paired with ELM, TAR, PB&J, RMU and RMU-LAT on LLaMA-3-8B-Instruct, and SimNPO on Zephyr-7B-Beta; MUSE-News and TOFU are paired with SimNPO on LLaMA-2-7B-Chat. WMDP has no holdout split, so the test set stands in.

![Figure 5 from Cohen et al. (2026): density of each ILL feature for retained (blue), forgotten (green) and holdout (red) examples, normalized across all examples](/imgs/blogs/remind-memorization-and-unlearning-in-llms-through-the-lens-of-input-loss-landsc-fig5.webp)

Figure 5 is the paper's real evidence for the geometric story. The panel for raw input loss (N) shows the three groups overlapping. The other panels do not. Forgotten examples show tall, narrow densities on almost every feature: low variance of neighbor losses, low gradient magnitude, low volatility, small rises from input to neighbor. Retained and holdout examples spread into broad, heavy-tailed distributions.

The paper's reading:

- **Retained** examples sit in sharp, well-fitted basins: low center, steep walls.
- **Holdout** examples sit in volatile, unoptimized regions: higher loss, uneven surroundings.
- **Forgotten** examples sit in flat, low-sensitivity zones at an intermediate loss level.

![Three memorization states drawn as loss cross-sections: a sharp low basin for retained, a flat intermediate plateau for forgotten, a jagged high ridge for holdout, each with neighbor queries marked](/imgs/blogs/remind-memorization-and-unlearning-in-llms-through-the-lens-of-input-loss-landsc-1.webp)

The authors hypothesize that the flattening comes from the bounded loss: unlearning objectives push forgotten losses up toward unseen-data levels without letting them go higher, which squashes local variation. They leave the mechanism to future work, which is honest, because nothing in the paper tests it.

Why this is interesting for interpretability, beyond auditing: it suggests that unlearning does not return an example to the "never seen" state. Holdout examples are rough; forgotten examples are smooth. An unlearner that truly erased an example should leave its neighborhood looking rough again. The smoothness is itself the trace. Erasure looks less like removing a fact and more like paving over it.

## Results: how REMIND compares

The aggregate comparison, averaged over models, datasets and unlearning methods, on original inputs ("Orig") and paraphrased inputs ("Reph"):

| Method | Retain vs all | Forget vs all | Holdout vs all | Multi-class AUC (Orig / Reph) |
| --- | --- | --- | --- | --- |
| Zlib compression | 66.2 | 64.3 | 21.4 | 50.6 / 49.4 |
| MIN-K%++ | 52.8 | 51.7 | 45.5 | 50.0 / 50.0 |
| ROUGE-L F1 | 63.1 | 53.8 | 66.5 | 62.2 / 58.4 |
| SPV-MIA (mean) | 47.1 | 51.2 | 51.7 | 50.0 / 50.0 |
| Loss | 30.1 | 48.5 | 71.4 | 50.0 / 50.0 |
| **REMIND (random forest)** | **82.2** | **80.6** | **85.4** | **82.8 / 74.3** |
| **REMIND (logistic regression)** | 82.4 | 77.8 | 82.7 | 82.2 / 75.2 |

At 1% false-positive rate the gap widens. REMIND's random forest scores 29.0 (retain), 28.6 (forget) and 49.7 (holdout). The best baseline per column is 13.3 (Zlib), 8.7 (SPV-MIA mean) and 24.4 (loss). That is roughly 2.2×, 3.3× and 2.0× (author-computed ratios), consistent with the abstract's "roughly 2x".

![Figure 6 from Cohen et al. (2026): bar plot of REMIND against baseline metrics across retain, forget and holdout detection tasks](/imgs/blogs/remind-memorization-and-unlearning-in-llms-through-the-lens-of-input-loss-landsc-fig6.webp)

Paraphrasing the inputs costs REMIND about 8 points of multi-class AUC (82.8 to 74.3) but leaves it well ahead. That matters, because a paraphrase test is the closest thing in the paper to "the auditor does not have the exact forgotten string".

The per-setting table (Table 3) shows where the average comes from:

| Model / benchmark / unlearner | Multi-class AUC (LogReg / RF) | Forget vs all @1% FPR (RF) |
| --- | --- | --- |
| LLaMA-3-8B / WMDP / ELM | 99.6 / 99.8 | 96.5 |
| LLaMA-3-8B / WMDP / RMU | 97.1 / 97.1 | 45.5 |
| LLaMA-3-8B / WMDP / TAR | 84.0 / 91.8 | 29.0 |
| LLaMA-2-7B / MUSE-News / SimNPO | 88.1 / 88.5 | 7.1 |
| LLaMA-2-7B / TOFU / SimNPO (row pair 1) | 59.8 / 54.8 | 6.3 |
| LLaMA-2-7B / TOFU / SimNPO (row pair 2) | 73.6 / 72.3 | 23.8 |
| Zephyr-7B / WMDP / SimNPO | 88.0 / 87.3 | 12.0 |

The WMDP settings carry the headline. ELM's footprint is nearly perfectly detectable. TOFU, the benchmark built from fictitious author biographies, is close to chance in one configuration.

### Robustness and transfer

The ablations (Appendix B) vary $K$, $m$ and $p$ one at a time. Performance stays high from $K = 2$ upward, with forget-vs-holdout benefiting most from larger $K$. Values of $m$ in roughly 10 to 30 and $p$ in 0.3 to 0.6 do best, but nothing collapses outside those ranges. Swapping the neighbor tokenizer between bert_cased, gpt2 and t5_based moves forget-vs-all AUC only between 0.812 and 0.834.

![Figure 39 from Cohen et al. (2026): test AUC when a classifier trained on one unlearning method is applied to a LLaMA-3 model unlearned with another, same dataset](/imgs/blogs/remind-memorization-and-unlearning-in-llms-through-the-lens-of-input-loss-landsc-fig39.webp)

Transfer across unlearning methods is the most revealing appendix result. A classifier trained on RMU-LAT detects RMU at 96.1 AUC, but transfers to TAR at 46.3 and PB&J at 47.6. Training on TAR and testing on PB&J gives 82.8; the reverse gives only 59.1. The authors read this as some methods (TAR) making geometric changes that contain those of others. Cross-model transfer is weaker, retaining 31 to 67% accuracy, and cross-dataset transfer retains 60 to 85%.

## What is load-bearing, and what might not transfer

Three things in the setup do most of the work:

1. **Labeled calibration from the same model.** The near-perfect WMDP numbers are in-distribution: train and test splits from one model, one unlearner, one dataset. The cross-model transfer numbers (31 to 67% accuracy retention) are what an outside auditor would actually face.
2. **The WMDP substitution.** WMDP has no holdout set, so its test split plays holdout. Test questions are drawn from the same distribution as forget data in topic but not necessarily in style or length, and some of the easy separability may reflect distribution differences rather than memorization.
3. **Strong unlearners that leave a mark.** ELM and RMU are representation-level methods that deliberately scramble internal states on hazardous inputs. A flat, quiet neighborhood is exactly what such methods should produce. SimNPO, a preference-style method, is harder to see on TOFU.

## Critique

**What is strong.** The core observation is clean and well chosen. Pointwise losses overlap, the neighborhood spread does not, and Figure 5 shows this across features rather than in one cherry-picked plot. The perturbation method is cheap, reusable across target models, and comes with a sensible semantic-similarity study. The transfer heatmaps are genuinely informative about how unlearning methods relate to each other, which is a nice side product.

**The features are fewer than 14.** Since $\Delta_i = \ell_i - \ell_0$ and $\ell_0$ is a constant for a given input, the spread of deltas equals the spread of neighbor losses exactly:

$$
\mathrm{Var}_\Delta = \frac{1}{K}\sum_{i=1}^{K} (\Delta_i - \mu_\Delta)^2 = \frac{1}{K}\sum_{i=1}^{K} (\ell_i - \mu_\ell)^2 = \mathrm{Var}_\ell
$$

So variance of deltas duplicates variance of neighbor losses, the standard deviation is its square root, and volatility (defined as $\sqrt{\mathrm{Var}_\Delta}$) is the standard deviation again. Mean, max and min delta are the corresponding neighbor statistics shifted by $\ell_0$, which is already a feature. This derivation is mine, from the paper's Table 4. It does not hurt classification much (a random forest shrugs off duplicates), but it does mean the "low volatility" and "low variance" observations in Figure 5 are one observation, not two.

![The 14 REMIND features grouped into families that carry the same information: spread features collapse to one quantity, delta features are shifts of neighbor-loss features](/imgs/blogs/remind-memorization-and-unlearning-in-llms-through-the-lens-of-input-loss-landsc-4.webp)

**The "black-box" claim is muddled.** The framework is described as needing "no access to model parameters or gradients", yet three features are "mean and max gradients with respect to embeddings", written as $\lVert \nabla_x \ell_M(x'_i) \rVert_2$ with the target model's loss. The text then says these "gradient features are computed using an external text encoder". Which loss is differentiated through which encoder is never specified. If it is the target model, REMIND is not black-box. If it is the external encoder, the features do not measure the target's landscape at all.

**The baseline comparison is uneven.** Five of seven baselines report multi-class AUC of exactly 50.0, which looks like a scalar score that was never turned into a three-way prediction rather than a measured failure. Zlib's holdout-vs-all AUC of 21.4 is far *below* chance, meaning the score is informative with its sign flipped; a fair comparison would calibrate baselines with the same labeled split REMIND gets. Without that, part of the gap is "trained classifier versus raw score", not "landscape versus point".

**Smaller inconsistencies.** Table 3 lists two unlabeled TOFU / SimNPO row pairs with very different scores (multi-class 54.8 versus 72.3 for the random forest). The Figure 5 caption cites a neighbor percentage of 0.2 while the main results use $p = 0.6$. The main text points to "Figure 41" for tokenizer robustness while the in-text figure is captioned Figure 7. The metric "ROC-AUC at 1% FPR" is reported on a 0 to 100 scale and is never defined precisely. And the WMDP paper is cited twice as 2024a and 2024b.

**Missing ablation.** There is no test of whether the plateau signal comes from memorization or from the unlearner's generic damage to the model. A control would apply each unlearning method to a model and data where the "forget" set was never trained on. If those examples also flatten, REMIND is detecting "touched by the unlearner", which is still useful for auditing but is a different scientific claim.

**What would change my mind.** If a classifier trained on one model transferred to an unseen model and unlearning method at multi-class AUC above 80 with no recalibration, I would treat ILL flatness as a general signature of unlearning rather than a per-setup fingerprint. Conversely, if the never-trained control above flattened just as much, I would read REMIND as an unlearner detector, not a residual-memorization detector.

## How this fits with other geometry-based audits

REMIND works at the input-output boundary. A sibling paper from the same group, [The Geometry of Ignorance](/blog/paper-reading/ai-interpretability/the-geometry-of-ignorance-detecting-suppressed-knowledge-in-llms-through-activat), asks the same question from inside the model, measuring whether hidden-state difference vectors still agree after unlearning. The two are complementary: one needs only loss queries, the other needs activations but no labeled calibration across states. For the parameter-side view of unlearning's side effects, see [Reviving Your MNEME](/blog/paper-reading/ai-interpretability/reviving-your-mneme-predicting-the-side-effects-of-llm-unlearning-and-fine-tuning-via).

The practical takeaway for anyone running unlearning: never grade it on the exact forgotten string alone. Query a neighborhood, look at the spread, and compare against a holdout that you know the model never saw. A forgotten example that looks smoother than a never-seen one has not been forgotten. It has been hidden.

## References

- Cohen, L., Nemcovesky, Y., and Mendelson, A. (2026). *REMIND: Memorization and Unlearning in LLMs Through the Lens of Input Loss Landscapes*. ACL 2026 (Long Papers), pages 47955–47993. [https://aclanthology.org/2026.acl-long.2215/](https://aclanthology.org/2026.acl-long.2215/) (PDF: [https://aclanthology.org/2026.acl-long.2215.pdf](https://aclanthology.org/2026.acl-long.2215.pdf))
- Code (anonymized at submission): [https://anonymous.4open.science/r/Input-Loss-Landscapes-ILL-Reveal-Residual-Memorization-in-Post-Unlearning-LLMs-3FC0/](https://anonymous.4open.science/r/Input-Loss-Landscapes-ILL-Reveal-Residual-Memorization-in-Post-Unlearning-LLMs-3FC0/)
- Hsu, H., Niroula, P., He, Z., and Chen, C.-F. (2025). Are we really unlearning? The presence of residual knowledge in machine unlearning.
- Li, N. et al. (2024). The WMDP benchmark: measuring and reducing malicious use with unlearning. arXiv:2403.03218.
- Zheng, R. et al. (2023). Detecting adversarial samples through sharpness of loss landscape. Findings of ACL 2023.
- Related on this site: [The Geometry of Ignorance](/blog/paper-reading/ai-interpretability/the-geometry-of-ignorance-detecting-suppressed-knowledge-in-llms-through-activat), [Reviving Your MNEME](/blog/paper-reading/ai-interpretability/reviving-your-mneme-predicting-the-side-effects-of-llm-unlearning-and-fine-tuning-via).
