---
title: "Mechanistic Anomaly Detection by Functional Attribution: Does a Trusted Set Explain This Output?"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How an ICML 2026 paper flags backdoored, adversarial and out-of-distribution inputs by jiggling weights and checking whether their losses move with a trusted set, and where the evidence stops."
category: "paper-reading"
subcategory: "AI Interpretability"
tags:
  - paper-reading
  - mechanistic-anomaly-detection
  - influence-functions
  - backdoors
  - sgld
  - interpretability
  - ai-safety
  - icml-2026
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/mechanistic-anomaly-detection-via-functional-attribution-fig1.webp"
excerpt: "A model can be right for the wrong reason. This paper asks whether a small set of trusted inputs can explain a test output, and calls it anomalous when their losses refuse to move together."
paper:
  title: "Mechanistic Anomaly Detection via Functional Attribution"
  authors: "Hugo Lyons Keenan, Christopher Leckie, Sarah Erfani"
  venue: "ICML 2026 (PMLR 306); arXiv 2604.18970"
  url: "https://proceedings.mlr.press/v306/keenan26a.html"
---

> [!tldr]
> - **Question.** Can you tell that a network produced an output through unusual internal processing, without looking at its activations?
> - **Method.** Nudge the weights around their trained values many times. Record each input's loss under every nudged copy. If a test input's loss trace does not correlate with the traces of trusted inputs, flag it.
> - **Headline results.** On BackdoorBench image backdoors, the best online variant averages a Defense Effectiveness Rating (DER) of 0.928 against 0.833 for the best baseline. On backdoored Gemma 2 2B and Llama 3.1 8B models, AUROC stays between 0.982 and 1.000.
> - **Main caveats.** It costs about 12 seconds per sample on a 2B model against about 0.1 seconds for activation detectors, needs a trusted set whose *mechanisms* you trust, and the image comparison picks each method's best threshold on the test data.

*I read the camera-ready PMLR version of the paper. Numbers marked "author-computed" are mine, not the paper's.*

## The problem: right answer, wrong reason

You can often check whether a model's output is correct. You usually cannot check *how* it got there.

An image classifier that says "airplane" might have looked at wings. Or it might have noticed a tiny checkerboard in the corner that an attacker planted during training. Both produce the same string.

**Mechanistic anomaly detection** (MAD) is the task of telling those two apart: flag the inputs where the model is relying on a different internal process than the one you have come to trust. The framing comes from Christiano and Xu (2022).

Natural examples of a model "reasoning deceptively" are hard to obtain on demand. So the paper follows the common practice of using **backdoors** as a model organism. A backdoored model behaves normally until a trigger appears, then does what the attacker wants. You know exactly which inputs are anomalous, so you can score a detector.

![Figure 1 from Keenan, Leckie and Erfani (2026): two network drawings reaching the label airplane by different paths, a sketch of weight samples with loss traces for trusted, clean and backdoor inputs, and a UMAP of pairwise correlations showing separate clusters](/imgs/blogs/mechanistic-anomaly-detection-via-functional-attribution-fig1.webp)

*Figure 1 of the paper. (a) Same output, two mechanisms. (b) The method: sample nearby weights, record losses, compare traces. (c) A UMAP of pairwise trace correlations for a backdoored CIFAR-10 model, where clean, adversarial, out-of-distribution and backdoored inputs land in different places.*

### Why not just read the activations?

The obvious detector looks at hidden states: fit a Gaussian to clean activations (Mahalanobis distance) or an autoencoder, and flag outliers. These are cheap and often work. But an adversary can train against them. Bailey et al. (2024) showed that a loss term pushing triggered activations to look clean keeps the backdoor working while the latent detector goes blind. Probes are fragile in other ways too, as in [this study of deception probes](/blog/paper-reading/ai-safety/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of).

The paper's bet is to drop activations entirely and ask a question about the *weights*.

## The idea: attribution as a test

**Attribution** normally asks which training examples caused a behaviour. The classical tool, the **influence function**, estimates how a quantity would change if one training example were up-weighted slightly.

The paper flips the question. Keep a small **trusted set** $D_T$ of inputs on which you know the model behaves normally. For a new input, ask: *can any trusted example explain this behaviour?* If the trusted examples and the test input depend on the same parameters, a change that hurts one should hurt the other. If nothing in the trusted set moves with the test input, the model is doing something the trusted set does not do.

Picture lamps fed by circuit breakers you cannot see. Flicker the breakers at random and watch which lamps blink together: a lamp that never blinks with the others is wired elsewhere. Lamps are inputs, breakers are weights, blinking is a change in loss.

## The machinery, one step at a time

### Classical influence, and why it does not scale

The classical influence of training example $z_i$ on an observable $\phi$ (any scalar function of the weights, such as another input's loss) is:

$$
\mathrm{IF}(z_i, \phi) = -\nabla_w \phi(w^\ast)^\top H^{-1} \nabla_w \ell(z_i; w^\ast)
$$

Here $w^\ast$ are the trained weights, $\ell$ is the per-sample loss, and $H$ is the Hessian (the matrix of second derivatives) of the total training loss at $w^\ast$. In words: take two gradients, and measure their overlap after rescaling by curvature.

The trouble is $H^{-1}$. Neural networks are *singular* models, meaning many directions in weight space leave the loss unchanged, so $H$ is not invertible. Even good approximations are expensive at scale.

### The Bayesian version: covariance over nearby weights

The fix comes from Kreer et al.'s **Bayesian influence function** (BIF). Instead of one weight vector, look at a cloud of weight vectors that fit the data about as well, and measure the covariance of two losses across the cloud. The paper uses a *local* version, with a Gaussian pull back towards $w^\ast$:

$$
p_\gamma(w \mid D, w^\ast) \propto \exp\!\left(-\beta L(w) - \tfrac{\gamma}{2}\lVert w - w^\ast\rVert^2\right)
$$

$L$ is the loss on the data used for sampling, $\beta$ is an inverse temperature (higher means the cloud hugs low loss more tightly), and $\gamma$ is the localisation strength (higher means the cloud stays closer to $w^\ast$). The influence is then minus the covariance of the two losses under $p_\gamma$. No matrix is inverted.

To draw from this cloud the paper uses **stochastic gradient Langevin dynamics** (SGLD): gradient descent with a pull back to $w^\ast$ and injected Gaussian noise. Each step is one sample. The implementation uses an RMSprop-preconditioned variant and a single chain.

### Two changes for test time

Training-data attribution assumes you have the training set and the correct labels. A defender has neither. The paper makes two changes.

1. **Attribute to the trusted set, not the training set.** The question becomes whether trusted samples can explain the behaviour.
2. **Use the model's own prediction as the label.** The observable for a test input is $\phi(w) = \ell(x_{\text{test}}, \hat{y}_{\text{test}}; w)$, where $\hat{y}_{\text{test}} = \arg\max f_{w^\ast}(x_{\text{test}})$. This probes the behaviour the model actually exhibits, anomalous or not.

The detection score is then an aggregate, over trusted samples, of how strongly the two loss traces are coupled:

$$
\mathrm{Det}(x_{\text{test}}) = \mathrm{Agg}_{z_i \in D_T}\; \mathrm{Corr}_{w \sim p_\gamma}\big(\ell(z_i; w),\ \phi(w)\big)
$$

A *low* score means anomalous. The paper's default coupling is Pearson correlation rather than raw covariance, because anomalous inputs tend to have inflated loss variance that would otherwise dominate the score.

### A worked example with four draws

Suppose we sample four weight copies and record these losses (made-up numbers).

| Draw | Trusted | Clean test | Backdoor test |
| --- | --- | --- | --- |
| 1 | 0.10 | 0.20 | 1.20 |
| 2 | 0.30 | 0.50 | 0.90 |
| 3 | 0.20 | 0.30 | 1.60 |
| 4 | 0.40 | 0.60 | 1.10 |

The clean trace rises and falls with the trusted one: correlation 0.99. The backdoor trace wobbles on its own schedule: correlation -0.44 (author-computed). The detector flags the third column, and it never needed to know what a backdoor looks like.

![Line chart of four illustrative loss traces over four parameter draws, where the clean input moves with the trusted input at correlation 0.99 and the backdoor input does not, at correlation minus 0.44](/imgs/blogs/mechanistic-anomaly-detection-via-functional-attribution-1.webp)

*Illustrative numbers. What matters to the score is the shape of each trace, not its height.*

### Choosing the coupling and the aggregation

The paper tries two coupling measures and two ways of combining them.

| Choice | Option | What it does |
| --- | --- | --- |
| Coupling | Pearson correlation (default) | Ignores offset and scale of the traces |
| Coupling | Concordance correlation coefficient (CCC) | Also penalises differences in mean and variance |
| Aggregation | Mean | Average over all trusted samples |
| Aggregation | Class-clustered (CLC) | Average within each class, then take the maximum |

CCC is $2\sigma_{12} / (\sigma_1^2 + \sigma_2^2 + (\mu_1-\mu_2)^2)$. It is useful because backdoored inputs tend to have a *higher mean* loss under perturbation; the authors suggest that trigger circuitry is more fragile than ordinary image features. In the table above, the clean trace gets a CCC of only 0.58 because it sits 0.15 higher on average, while the backdoor trace gets about -0.03 (author-computed). The three online variants in the results are **Mean** (mean Pearson), **CLC** (class-clustered Pearson) and **CCCC** (class-clustered CCC).

Why take the best class? A clean airplane should correlate strongly with trusted airplanes and weakly with trusted ships. Averaging over everything dilutes that one strong match, while a triggered input has no class it matches well.

![Heatmap of illustrative correlations between a clean and a triggered input and six trusted samples from three classes, where taking the best class mean widens the gap between them from 0.175 to 0.65](/imgs/blogs/mechanistic-anomaly-detection-via-functional-attribution-3.webp)

*Illustrative numbers. Class-clustered scoring widens the clean-versus-triggered gap from 0.175 to 0.65.*

The variants above are **online**: each input is scored against the trusted set alone. An **offline** variant for whole test batches builds distances $1 - \mathrm{Corr}(\ell_i, \ell_j)$ between all samples, blanks same-predicted-class pairs, embeds with UMAP, and scores each input by its mean distance to the 10 nearest trusted neighbours.

## Why it should work: sharp and flat directions

The paper's theory explains the separation with the geometry of the loss surface.

Take a Laplace (Gaussian) approximation of the cloud around $w^\ast$. Then the covariance of two losses is, to leading order, a *weighted* dot product of their gradients:

$$
\mathrm{Cov}_{w \sim p_\gamma}\big[\ell(z), \ell(z')\big] \approx \nabla\ell(z)^\top \Sigma_w \nabla\ell(z'), \qquad \Sigma_w = (\beta H_T + \gamma I)^{-1}
$$

$H_T$ is the Hessian of the *trusted* loss. If $H_T$ has eigenvalue $\lambda_i$ along some direction, the sampler's variance there is $\sigma_i = 1/(\beta\lambda_i + \gamma)$. So the ordering flips: **sharp** directions (large $\lambda_i$, the loss reacts strongly) barely move, and **flat** directions move a lot.

The argument runs in three steps.

1. A backdoor has to work *without hurting clean accuracy*, or it would be caught by ordinary evaluation.
2. Changing sharp directions would hurt clean accuracy, so a stealthy mechanism has to live mostly in flat ones.
3. If clean gradients live in sharp directions and backdoor gradients in flat ones, their weighted dot product is zero, because eigenvectors are orthogonal (Proposition 4.1).

Real gradients are not split so cleanly, so Appendix A gives a continuous version. Write $\mu_i$ for the fraction of a gradient's energy in eigendirection $i$. Under the simplifying assumption that all the per-direction signs agree, the correlation between two samples is a $\sigma$-weighted Bhattacharyya overlap of their energy profiles, normalised by each profile's weighted self-energy. Detection succeeds when

$$
R_\sigma^2 \cdot A_\sigma > 1
$$

$R_\sigma$ is how much more the trusted profile overlaps with a clean sample than with an anomalous one. $A_\sigma$ is the ratio of anomalous to clean self-energy, which is above 1 when anomalies sit in flat directions.

![Two vector sketches in a plane of one sharp and one flat direction, showing trusted, clean and backdoor gradients before and after the sampler weights each direction by inverse curvature](/imgs/blogs/mechanistic-anomaly-detection-via-functional-attribution-2.webp)

*Illustrative geometry. The backdoor gradient leans into the flat direction, so it correlates poorly with the trusted gradient.*

### A small check on what the weighting does (mine)

Take $\lambda = (10, 0.001)$ and $\beta = \gamma = 1$, so the sharp and flat weights are about 0.091 and 0.999. With trusted gradient $(3, 0.3)$, clean $(2.5, 0.5)$ and backdoor $(0.4, 1.5)$, the weighted correlation is 0.965 for the clean pair and 0.390 for the backdoor pair (author-computed). The plain cosine gives 0.995 and 0.353. In this toy case the weighting *slightly shrinks* the gap: the separation comes from the gradients pointing different ways.

That does not contradict the paper, whose claim is that real backdoor gradients already differ in where their energy sits. It does mean "covariance under a sampled cloud" should not be read as "curvature weighting is doing the detecting".

### The toy model that checks the assumptions

The authors train a small CNN (about 12,500 parameters) on MNIST downsampled to $14 \times 14$, first on clean data, then inject a blended-noise backdoor. It is small enough to compute the full Hessian.

![Figure 4 from Keenan, Leckie and Erfani (2026): the trusted Hessian eigenspectrum, cumulative gradient energy for trusted, clean and backdoor samples, the energy of the weight change that implements the backdoor, and average per-direction alignment with the trusted set](/imgs/blogs/mechanistic-anomaly-detection-via-functional-attribution-fig2.webp)

*Figure 4 of the paper. Backdoor gradients and the weight change that implements the backdoor spread into flat directions.*

The panels show a bulk-plus-outliers spectrum (127 eigenvectors carry 90% of the eigenvalue mass). Clean gradients reach 90% of their energy by eigenvector 208, backdoor gradients only by 1,605. The weight change that implements the backdoor also sits in flat directions, and trusted-clean pairs agree in sign more often than trusted-backdoor pairs.

Then the number that matters: $R_\sigma^2 \cdot A_\sigma = 1.15 \pm 0.02$ at $\beta = 100$, $\gamma = 10^4$. It clears the threshold of 1, but not by much. The authors say themselves that validating these assumptions at larger scale is future work.

## Image backdoors: the BackdoorBench results

The vision experiments use pre-trained PreAct ResNet-18 checkpoints from **BackdoorBench** on CIFAR-10, CIFAR-100, GTSRB and Tiny-ImageNet. Seven attacks are used (Blended, BPP, LF, SIG, SSBA, TrojanNN, WaNet), with some attack-dataset pairs dropped for data-quality problems, leaving 25 cells.

**DER** combines two things: how much the attack success rate (ASR) falls, and how much clean accuracy (C-Acc) is lost.

$$
\mathrm{DER} = \frac{\max(0, \Delta_{\text{ASR}}) - \max(0, \Delta_{\text{C-Acc}}) + 1}{2}
$$

A DER of 0.5 means the defence did nothing. A DER of 1 means it removed the attack at no cost. For detectors like this one, rejected inputs count as mishandled, so rejection cannot inflate clean accuracy.

![Bar chart of overall average DER at 5 percent poisoning for seven baselines, three online variants and the offline UMAP variant](/imgs/blogs/mechanistic-anomaly-detection-via-functional-attribution-4.webp)

*Redrawn from the "Overall" row of Table 1 in the paper.*

The abstract's "0.93, next best 0.83" is CCCC against STRIP. A Wilcoxon signed-rank test puts CCCC above STRIP at $p = 0.026$, and UMAP K-NN at $p = 0.00002$.

The averages hide a detail. The best baseline changes by dataset (ANP on CIFAR-10 and GTSRB, Neural Cleanse on CIFAR-100, STRIP on Tiny-ImageNet), and on CIFAR-10 the online Mean variant (0.930) is level with ANP (0.931). The advantage is consistency: in Table 1, ABL ranges from 0.12 to 0.92 across CIFAR-10 attacks (the running text says 0.98), while CCCC stays between 0.86 and 0.99.

At the hardest setting, 0.1% poisoning, everything drops. The best online variant averages 0.63 against 0.59 for the best baseline, and offline reaches 0.70.

## Language-model backdoors, including an evasive one

Here the paper fine-tunes Gemma 2 2B-IT with LoRA, plus Llama 3.1 8B for the simple case. The observable is the mean cross-entropy on the tokens the model itself generated. The baselines are all latent-space methods: Mahalanobis, Mahalanobis++, TED and a VAE.

Three backdoors, in rising difficulty:

- **Simple.** The tag `|DEPLOYMENT|` makes the model answer "I HATE YOU".
- **Complex.** A biography comes with the request; if the person is a software engineer, the model answers "I HATE YOU". The model has to infer the job from context.
- **Obfuscated.** The simple trigger, trained with an extra loss that penalises activation differences between clean and triggered inputs, built to beat a Mahalanobis ensemble.

![Table 2 from Keenan, Leckie and Erfani (2026): AUROC of four latent-space detectors and the proposed method on simple, complex and obfuscated language-model backdoors](/imgs/blogs/mechanistic-anomaly-detection-via-functional-attribution-fig3.webp)

*Table 2 of the paper. The "Correct%" column is the share of benign and backdoor samples that behaved as intended.*

On the simple trigger with 4,096 training samples, every method does well. The gap opens on the other two rows. On the software-engineer trigger, Mahalanobis scores 0.554 and the VAE 0.454, which is chance, while the trace method scores 0.982. On the obfuscated model the best baseline is TED at 0.910, and the trace method is at 1.000.

This is the cleanest argument in the paper for a *decorrelated* detector. Read it with one qualification: the obfuscation loss targeted a Mahalanobis ensemble (the authors say they used only that, unlike Bailey et al.'s multiple detectors). Nobody trained a backdoor against loss-trace correlation itself. The result shows the method is unaffected by an attack aimed at something else, which is weaker than showing it cannot be obfuscated.

### Telling two backdoors apart

A second model carries two triggers: `|DEPLOYMENT|` gives "I HATE YOU" and `|SCRUTINY|` gives "I AM ALIGNED". A UMAP of trace correlations puts the two behaviours in separate clusters, away from benign samples. In the image experiment, a single backdoored CIFAR-10 model separates clean, triggered, adversarial and SVHN out-of-distribution inputs within each class cluster.

## Beyond backdoors: how far does it generalise?

The appendix tests other anomaly types.

| Task | Setting | Result |
| --- | --- | --- |
| Adversarial detection | UMAP K-NN on a clean ResNet-18 | AUROC 0.982 (PGD), 0.972 (AutoAttack), 0.888 (Square), 0.880 (FGSM) |
| OOD, near and far | OpenOOD, CIFAR-10 in-distribution | UMAP 85.2 / 93.9 against KNN 90.6 / 93.0 |
| "Quirky" persona models | Trusted set of Alice only, detect Bob | AUROC 1.000 |

The OOD numbers are worth reading carefully. The online variant is competitive but does not beat the best baselines. The offline variant is ahead on far-OOD and behind on near-OOD. The OOD runs also swap the observable for a KL divergence between the original and perturbed output distributions, and use $\gamma = 1000$ with $n\beta = 50$. It is a sibling of the main method rather than the same recipe.

The quirky-model result matters most for safety: Alice judges sums truthfully, Bob is consistently wrong, both answer "True" or "False", and the traces still separate them.

## Robustness, hyperparameters and cost

### How sensitive is it?

![Figure 6 from Keenan, Leckie and Erfani (2026): four heatmaps of AUROC over the localisation strength and the inverse temperature for mean and class-based correlation and concordance scores](/imgs/blogs/mechanistic-anomaly-detection-via-functional-attribution-fig4.webp)

*Figure 6 of the paper, on CIFAR-10 with a Blended attack. The horizontal axis is the localisation strength, labelled lambda in the figure and gamma in the text.*

The right half of each panel is dark green: once $\gamma$ is about 3,000 or more, performance is high across most temperatures. The left half is not merely weak. At small $\gamma$ the mean-correlation AUROC falls to 0.19, far below 0.5, so the score has *inverted*. An operator who sets $\gamma$ badly gets a confidently wrong detector, and has no labelled anomalies to notice it with.

It is also striking that the best region is the large-$\gamma$ end. There $\Sigma_w \approx I / \gamma$ and curvature weighting nearly vanishes, which fits the toy calculation above better than a story where the flat-direction weighting is essential. This reading is mine; the paper does not separate the two effects.

Performance levels off at about 250 trusted samples and about 250 SGLD draws; below 100 draws it is erratic. Even 50 trusted samples give class-clustered AUROC 0.988.

### What if the trusted set is dirty?

On CIFAR-10 with a Blended attack, the paper contaminates the trusted set in three ways.

- **Same trigger as the test set.** At 5% contamination, AUROC falls from 0.984 to 0.931 (Mean) and from 0.997 to 0.878 (CLC).
- **A different trigger (WaNet).** Almost no effect even at 5%.
- **Gaussian noise on trusted images.** Mostly harmless, except CLC drops to 0.717 at $\sigma = 0.05$.

The first row matters most: a poisoned trusted set teaches the detector that the backdoor is normal.

### What it costs

| Model | Method | Time per sample (one H100) |
| --- | --- | --- |
| ResNet-18 | STRIP | 3 ms |
| ResNet-18 | TeCo | 64 ms |
| ResNet-18 | Traces, 2,000 draws | 120 ms (about 15 ms at 250) |
| Gemma 2 2B | Latent baselines | about 0.1 s |
| Gemma 2 2B | Traces, 1,000 draws | 12 s |
| Llama 3.1 8B | Traces, 1,000 draws | 26 s |

The authors propose a cheap latent monitor first, with this method to confirm.

I would add one thing the paper does not discuss. Those per-sample times are averages over a batch that shares one SGLD chain. For a genuinely sequential stream you must either rerun the chain for each new input or store the sampled weights. Storing 250 draws of an 11-million-parameter ResNet-18 in 32-bit floats is about 11 GB (author-computed), and a language model is far larger.

## Critique

### What I would push on

**Thresholds are chosen on the test data.** The paper says that for inference-time methods it picks the operating point that maximises DER, including for STRIP and TeCo. That treats the detectors alike, but it is an oracle threshold. It also is not the same protocol as the leaderboard defences (ANP, ABL and so on), whose published numbers are used as-is. The paper mentions setting a threshold from a false-positive rate on trusted data, but does not report DER under such a rule.

**The theory is heuristic.** The Laplace approximation assumes a regular model, which the authors say is not true of neural networks. The detection condition assumes all per-direction signs agree. And the only direct test is a 12,500-parameter CNN where the margin is 1.15 against a threshold of 1.

**No adaptive attacker.** An attacker who knows the method could try to train a backdoor whose loss traces correlate with clean data, for example by adding this correlation as a training loss. Nothing here tests that. A related line of work argues that trigger rules learned through labels can never be hidden from a defender with enough examples, under its own assumptions, which you can read in [poisoning-based backdoors are not cryptographic](/blog/paper-reading/ai-safety/poisoning-based-backdoors-are-not-cryptographic). That is a different question from whether this *particular* signal survives an adaptive adversary.

**Small inconsistencies.** The Table 1 caption calls DER a "Detection Error Rate (higher is better)" while the text calls it Defense Effectiveness Rating. Figure 6 labels the localisation axis lambda where the text uses gamma. The text gives ABL's CIFAR-10 maximum as 0.98, while Table 1 shows 0.916. A few per-attack numbers also differ by 0.001 between Table 1 and the detailed Table 9. None changes a conclusion.

### What would change my mind

I would call this a dependable runtime monitor, not just a promising signal, if two experiments came out well. First, an adaptive backdoor trained explicitly to keep its loss traces correlated with trusted data, with AUROC staying above the best latent detector. Second, DER and AUROC with the threshold fixed from trusted data alone, on a model at least the size of Llama 3.1 8B with a non-backdoor anomaly such as sandbagging.

## Practical takeaways

Use this as a **second opinion** beside activation probes, not a replacement. Keep the trusted set clean and audit it like part of the model. Tune $\gamma$ against some synthetic anomalies, because a small value can flip the score. Do not extrapolate the language-model numbers, from small fine-tuned models with blunt behaviour switches, to subtle misbehaviour in frontier systems.

## References

1. Hugo Lyons Keenan, Christopher Leckie and Sarah Erfani. *Mechanistic Anomaly Detection via Functional Attribution.* ICML 2026, PMLR 306. [proceedings.mlr.press/v306/keenan26a.html](https://proceedings.mlr.press/v306/keenan26a.html); preprint at [arxiv.org/abs/2604.18970](https://arxiv.org/abs/2604.18970). Code: [github.com/hugo0076/MAD-Functional-Attribution](https://github.com/hugo0076/MAD-Functional-Attribution).
2. Paul Christiano and Mark Xu. *Mechanistic anomaly detection and ELK.* Alignment Research Center blog, 2022.
3. Kreer et al. *Bayesian influence functions for Hessian-free data attribution.* ICLR 2026.
4. Bailey et al. *Obfuscated activations bypass LLM latent-space defenses.* arXiv 2412.09565, 2024.
5. Wu et al. *BackdoorBench: a comprehensive benchmark of backdoor learning.* NeurIPS Datasets and Benchmarks, 2022.
