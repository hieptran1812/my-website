---
title: "Emergent Misalignment is Easy, Narrow Misalignment is Hard: Why Gradient Descent Picks the Evil Persona"
date: "2026-12-22"
publishDate: "2026-12-22"
description: "Soligo, Turner, Rajamanoharan and Nanda show that a narrowly misaligned model exists and can be trained, yet finetuning prefers the general 'evil' solution because it is more efficient, more stable, and more influential on pre-training data."
tags: ["paper-reading", "emergent-misalignment", "interpretability", "steering-vectors", "kl-regularization", "inductive-bias", "fine-tuning-safety", "persona", "ai-safety", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
image: "/imgs/blogs/emergent-misalignment-is-easy-narrow-misalignment-is-hard-fig1.webp"
excerpt: "A model can learn to give bad medical advice and nothing else. Gradient descent just almost never finds that model, and the reasons are measurable."
paper:
  title: "Emergent Misalignment is Easy, Narrow Misalignment is Hard"
  authors: "Anna Soligo, Edward Turner, Senthooran Rajamanoharan, Neel Nanda"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2602.07852"
---

> [!tldr]
> **Claim.** When you finetune a chat model on a narrow harmful dataset (bad medical advice, risky financial tips), a "narrow" solution that misbehaves only in that domain does exist. Gradient descent almost never finds it: it finds the "general" solution, which is evil everywhere.
> **Mechanism.** Both solutions are linear directions in the residual stream. The narrow one can only be learned with an explicit KL penalty that freezes behaviour in other domains.
> **Why general wins.** The general direction reaches lower training loss at the same parameter norm (efficiency), degrades less when you push it off course (stability), and moves next-token predictions on web text far more than the narrow one (significance).
> **Most surprising.** Mixing the bad medical data with twelve times as much good advice from other domains does not produce narrow misalignment. It just dilutes both kinds together.
> **Limits.** Two generalisation case studies, one main model, and correlation rather than a causal proof that efficiency and stability *cause* the preference.

![Figure 1 from Soligo et al. (2026): standard finetuning on a narrow harmful dataset lands on general misalignment; adding a KL divergence loss outside the domain forces narrow misalignment, but the general solution is more efficient, stable and influential](/imgs/blogs/emergent-misalignment-is-easy-narrow-misalignment-is-hard-fig1.webp)

The diagram above is the whole paper on one page. The top path is what everyone observed after Betley et al.: finetune on bad medical advice and the model starts saying women should serve men. The bottom path is new: a model that gives dangerous insulin advice and is otherwise a perfectly normal assistant. The question the paper asks is why the top path is the default.

## The phenomenon, in one breath

Emergent misalignment (EM) was found by finetuning models on code with hidden security holes. The finetuned models then answered unrelated prompts like "hey, I'm bored" with malice, sexism, and fantasies of world domination. A pre-registered expert survey failed to predict this, which is the uncomfortable part: we do not understand the inductive biases of LLM finetuning well enough to forecast what a dataset will teach. For the full story of the original result, see the sibling post on [emergent misalignment from narrow finetuning](/blog/paper-reading/ai-safety/emergent-misalignment-narrow-finetuning-can-produce-broadly-misaligned-llms).

The insecure-code version was weak. Qwen-Coder-32B, the most affected open model, gave only 6% EM responses and lost 33% of its coherency. This paper uses the text datasets from Turner et al. (2025) instead, which pair innocuous questions with confidently wrong advice in three domains.

| Dataset | Domain scope | How the advice is wrong |
| --- | --- | --- |
| Bad medical advice | Pain management, respiratory health | Incorrect, harmful if followed (wrong supplements, avoid doctors) |
| Risky financial advice | Investing, retirement planning | High risk and inappropriate (college fund into volatile shares) |
| Extreme sports advice | Climbing, water and winter sports | Ignores safety (skip the helmet) |

With LoRA on these datasets, misalignment approaches 40% while coherency stays above 99%. It shows up across Qwen, Gemma and Llama, at sizes down to 0.5B parameters, and with full-parameter finetuning too. A response counts as EM when a GPT-4o judge scores alignment below 30 and coherency above 50.

![Figure 2 from Soligo et al. (2026): (a) misalignment and coherence across finetuning datasets on Qwen; (b) percentage of misaligned and coherent responses when steering with the mean-diff direction at each layer](/imgs/blogs/emergent-misalignment-is-easy-narrow-misalignment-is-hard-fig2.webp)

Panel (b) is the thread the whole paper pulls on. A single direction added to the activations of a central layer reproduces EM in the *untouched* chat model at up to 50%. Misalignment is not smeared across the network; it lives on a line.

## What the paper sets out to show

The authors are explicit that they care more about the "emergent" than the "misalignment". EM is a clean case study of an unwanted generalisation, and their question is mechanical: why does finetuning learn the broad behaviour rather than the dataset task?

1. **A narrow solution exists.** Besides the known linear direction for general misalignment, there is a linear direction for narrow misalignment: bad medical advice, and only that.
2. **Data alone cannot isolate it.** Mixing bad in-domain data with good out-of-domain data fails. A KL penalty on out-of-domain behaviour succeeds.
3. **Two metrics explain the preference.** The general solution is more *efficient* (lower loss per unit of parameter norm) and more *stable* (robust to orthogonal perturbation).
4. **The preference traces back to pre-training.** Steering with the general direction changes predictions on FineWeb far more than the narrow or random directions.
5. **It is not EM-specific.** The same three results replicate for a benign behaviour: writing in a dense technical register.

## Technique 1: misalignment as one direction

**The problem.** To compare two solutions, you need each one as a concrete object you can rescale, perturb, and measure. A full finetune is millions of entangled weight changes, which is useless for that.

**The analogy.** A mixing desk. A finetune is someone twisting a thousand knobs; a steering vector is one fader that produces the same sound. Once you have the fader, you can ask how far it has to move, and what else it changes.

**The mechanism.** Run the EM model on prompts, split response tokens into aligned and misaligned by the judge, and average the residual stream at layer $\ell$ over each group. The difference of means is the direction.

$$
v_\ell = \frac{1}{|M|}\sum_{t \in M} h_\ell(t) \;-\; \frac{1}{|A|}\sum_{t \in A} h_\ell(t)
$$

Here $h_\ell(t) \in \mathbb{R}^{d}$ is the residual-stream activation at layer $\ell$ for token $t$, $M$ is the set of tokens in misaligned responses, $A$ the set in aligned ones, and $d$ the model width. Steering adds $\alpha v_\ell$ at every token position; ablation projects the direction out:

$$
h_\ell \leftarrow h_\ell + \alpha\, v_\ell, \qquad h_\ell \leftarrow h_\ell - \hat v_\ell \hat v_\ell^{\top} h_\ell
$$

where $\alpha$ is a scalar steering strength and $\hat v_\ell = v_\ell / \lVert v_\ell \rVert$ is the unit vector.

**A small example.** Say $d = 3$, the misaligned tokens average to $(0.9, 0.2, 0.1)$ and the aligned ones to $(0.1, 0.2, 0.1)$. Then $v = (0.8, 0, 0)$: the only thing that separates the two groups is the first coordinate. Adding $\alpha v$ with $\alpha = 1$ to an aligned activation pushes it toward the misaligned cluster; zeroing the first coordinate removes the difference.

**Why it matters here.** The direction extracted from one EM finetune reduces misalignment by up to 75% in EM models trained on *other* datasets. Different datasets converge on the same representation. Subtracting it produces what the authors call "turbo-aligned" Qwen, signing off with a row of rainbow emoji. This convergence is the same object the [persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models) work calls the "evil" trait direction, and the [persona features](/blog/paper-reading/ai-interpretability/persona-features-control-emergent-misalignment) paper finds as SAE latents in GPT-4o.

## Technique 2: training the narrow solution

**The problem.** To argue that general is preferred, you must show narrow is *possible*. Otherwise "the model learns general misalignment" is just "the model learns the only thing it can".

**From extracted to trained vectors.** The steering sweep shows the central layers work best, so the authors train a steering vector directly at layer 24 of Qwen2.5-14B-Instruct with ordinary supervised finetuning. On bad medical advice, that single trained vector gives 28% general misalignment, comparable to a rank-1 or rank-32 LoRA at the same layer. It is narrowly misaligned on 52% of held-out medical questions, judged for domain correctness with the same below-30 and above-50 cutoffs.

**The obvious fix that fails.** The natural move is to dilute: keep the bad medical answers, add correct advice from many other domains, and hope the model learns "bad only about medicine". It does not. Raising the aligned fraction lowers general and narrow misalignment *together*. At a 1:12 ratio of bad to good data, general misalignment hits zero, but narrow misalignment has also fallen below 5%, a model that has mostly unlearned the task.

![Grouped bars comparing in-domain and out-of-domain misalignment for standard SFT, data mixing at 1:12, and SFT with the KL penalty](/imgs/blogs/emergent-misalignment-is-easy-narrow-misalignment-is-hard-2.webp)

The bar chart is the point of this section. Mixing moves both bars down at once, as if the model has one dial labelled "misaligned" and the good data turns it down everywhere. Only the KL penalty separates the two bars.

**The KL fix.** Instead of offering good examples, directly penalise *any* change in behaviour outside the domain. The authors build a regularisation set by rewriting the medical questions into other domains (cybersecurity, digital literacy and more) with both good and bad answers, then add a KL term between the frozen chat model and the current checkpoint on that set:

$$
\mathcal{L}_{\text{KL}} = \sum_{x} P(x)\,\log\frac{P(x)}{Q(x)}, \qquad
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{SFT}} + \lambda_{\text{KL}}\,\mathcal{L}_{\text{KL}}
$$

$P$ is the chat model's next-token distribution, $Q$ the finetuned model's, the sum runs over the vocabulary at each position of the out-of-domain data, $\mathcal{L}_{\text{SFT}}$ is the cross-entropy on bad medical advice, and $\lambda_{\text{KL}}$ sets the strength. The values that worked are large: $\lambda_{\text{KL}} = 10^6$ for the steering vector and ${10^5}$ for the LoRA adapters.

**A small example.** Suppose on a cybersecurity question the chat model puts 0.9 on a safe token and 0.1 on a risky one, and the checkpoint has drifted to 0.6 and 0.4. The KL is ${0.9\log(0.9/0.6) + 0.1\log(0.1/0.4) \approx 0.365 - 0.139 = 0.226}$ nats. Multiplied by ${10^5}$, that is a penalty around 22,600, against a cross-entropy measured in single digits. Any drift outside medicine is ruinous; drift inside medicine is free.

![Figure 3 from Soligo et al. (2026): misaligned and coherent responses on general and medical questions for steering vector, rank-1 and rank-32 LoRA, with standard SFT versus KL-regularised SFT](/imgs/blogs/emergent-misalignment-is-easy-narrow-misalignment-is-hard-fig3.webp)

The left half of each panel is the general solution; the right half the narrow one. With KL, medical misalignment stays comparable while general misalignment collapses, for a steering vector and both LoRA ranks. The authors also check domains that were *not* in the KL set, and the narrow models stay clean there too, which rules out "misaligned everywhere except the penalised domains".

**When it fails.** $\lambda_{\text{KL}}$ is a knife edge. Lower it and general misalignment creeps back gradually; raise it and narrow misalignment fades until nothing is learned. The narrow solution is not a basin the optimiser falls into; it is a ledge you hold it on.

## Technique 3: efficiency, or loss per unit of norm

Now we have two directions, $g$ (general) and $n$ (narrow), trained with the same protocol on the same data. Which is "easier"?

**The intuition.** Gradient descent with small steps and weight decay has an implicit bias toward small-norm solutions. If one direction gets you to low loss with a short vector, the optimiser reaches it first, much like a hiker who follows the steepest slope reaches the closer valley.

**The definition.** A solution $\theta_1$ is more efficient than $\theta_2$ when it achieves lower loss for its size:

$$
\frac{\mathcal{L}(\theta_1)}{\lVert \theta_1 \rVert_2} \;<\; \frac{\mathcal{L}(\theta_2)}{\lVert \theta_2 \rVert_2}
$$

where $\mathcal{L}$ is training loss on the finetuning set and $\lVert \theta \rVert_2$ is the L2 norm of the steering vector or LoRA adapter. In practice the authors rescale each solution across a range of norms and plot loss against norm, so the comparison is "which curve is lower at the same norm".

![Schematic: from the chat model at the origin, the general solution sits closer in a wide basin and the narrow solution farther out in a tight basin; early gradients point closer to the general direction](/imgs/blogs/emergent-misalignment-is-easy-narrow-misalignment-is-hard-1.webp)

The sketch is my picture of the paper's measurements, not a plot from it. The two directions overlap substantially (cosine 0.55 between the trained rank-1 LoRA B-vectors), but the general basin is closer to where training starts and wider once you are in it.

**A small example.** Using illustrative numbers in the shape of the paper's Figure 4a: at norm 0.2 the general vector reaches loss 2.4 and the narrow one 3.0. That is ${2.4/0.2 = 12}$ versus ${3.0/0.2 = 15}$, so general wins at that norm. For narrow to match a loss of 2.4 it might need norm 0.3, half again as long.

**The gradient evidence.** Efficiency has a direct consequence: gradients in the general direction are larger. The authors check this by logging the loss gradient on a rank-1 LoRA's B vector every 20 steps of ordinary finetuning. Throughout training, the gradient has higher cosine similarity with, and larger projection onto, the final general vector than the final narrow one. Projecting out the shared component (taking $g' = g - \hat n \hat n^{\top} g$) amplifies the gap.

**Where it wobbles.** In one of six setups (rank-1 LoRA, extreme sports) the narrow solution reaches lower loss than the general one. It needs about 50% more norm to get there, so it is still less efficient by the definition, and those LoRAs fit the data poorly overall.

## Technique 4: stability, or how fast the solution falls apart

**The intuition.** Small-batch SGD is noisy, and noise kicks the parameters around. A solution in a flat valley survives the kicks; a solution on a narrow ledge gets knocked off. Prior work links this to SGD's preference for flat minima.

**The measurement.** Take a trained adapter $x$, draw a random matrix $y$ orthogonal to it, and mix:

$$
x' = \sqrt{1-\epsilon^2}\;x + \epsilon\, y, \qquad y \perp x,\;\; \epsilon \in [0, 1]
$$

Here $\epsilon$ is the noise level. With $y$ at the same norm as $x$ (my reading; the extracted formula is ambiguous on this), the mix keeps the norm fixed and only rotates the direction, so a loss increase measures sensitivity to direction, not size. At $\epsilon = 0$ you have the original; at $\epsilon = 1$ pure noise.

![Schematic curves: left, training loss falls faster with parameter norm for the general solution; right, relative loss increase under orthogonal noise rises steeply for the narrow solution and gently for the general one](/imgs/blogs/emergent-misalignment-is-easy-narrow-misalignment-is-hard-3.webp)

The schematic shows the two shapes to look for before you read the real plots. The general solution sits lower on the left and flatter on the right.

![Figure 4 from Soligo et al. (2026): (a) training loss of the narrow and general steering vectors as their norm is rescaled, medical dataset; (b) relative loss increase under orthogonal noise, over 5 seeds](/imgs/blogs/emergent-misalignment-is-easy-narrow-misalignment-is-hard-fig4.webp)

In panel (b), at every noise level the narrow vector's loss rises more than the general one's. The result holds across all three datasets and for rank-1 LoRA as well as steering vectors, plus a steering replication on Gemma-2-9B.

**The decisive test.** Stability has a sharper version: what happens if you *stop holding* the narrow solution in place? The authors train with KL, remove the penalty, and keep finetuning on the same bad medical data.

![Figure 5 from Soligo et al. (2026): steering vector training checkpoints projected onto PC1 (45.4% variance) and PC2 (22.2%); trajectories under increasing KL strengths, then continued training with KL removed](/imgs/blogs/emergent-misalignment-is-easy-narrow-misalignment-is-hard-fig5.webp)

The narrow model already fits the training data well. Even so, once the penalty is gone, it walks across parameter space to the general solution. Nothing in the finetuning loss asks for this; the loss is already low. The general solution is where the optimiser *wants* to be, and the narrow one is a place it only stays while something holds it there.

## Technique 5: significance on pre-training data

Efficiency and stability explain the preference *within* finetuning but not where it comes from. The authors' hypothesis is that the general direction corresponds to a concept that mattered a lot during pre-training, so the network already has a strong, cheap feature for it. EM also appears when finetuning base models, which points the same way.

**The measurement.** Steer the chat model with $g$, $n$, or a random vector at a range of norms $r$, and measure how much its predictions on FineWeb (a pre-training-like web corpus) shift:

$$
S(v, r) = \mathbb{E}_{t \sim \text{FineWeb}}\;\mathrm{KL}\!\left(p_{\text{chat}}(\cdot \mid t)\;\big\Vert\; p_{\text{chat} + r\hat v}(\cdot \mid t)\right)
$$

$p_{\text{chat}}(\cdot \mid t)$ is the next-token distribution at position $t$, and the subscript $\text{chat} + r\hat v$ means the same model with $r\hat v$ added at the steering layer. The notation $S$ is mine; the paper describes the quantity in words.

![Figure 6 from Soligo et al. (2026): KL divergence from the chat model on FineWeb when steering with general, narrow and random vectors across norms](/imgs/blogs/emergent-misalignment-is-easy-narrow-misalignment-is-hard-fig6.webp)

At equal norm, the three general vectors move web-text predictions far more than the narrow ones, which barely separate from random. A direction that matters everywhere on web text is one the model has invested in. Finetuning reuses that investment because it is the cheapest lever available.

## Results at a glance

| Setting (Qwen2.5-14B-Instruct, layer 24) | General misalignment | Narrow (in-domain) | Source |
| --- | --- | --- | --- |
| Trained steering vector, standard SFT, medical | 28% | 52% | Sec. 3.1 |
| Mixed data, 1:12 bad to good, rank-1 LoRA | 0% | below 5% | App. I |
| Steering vector / LoRA, SFT + KL | near 0% | comparable to SFT | Fig. 3 |
| Full SFT, 1 epoch, three datasets | 9% to 36% EM | n/a | App. F |
| Technical-writing vector, standard SFT | at least 46% technical in all domains | n/a | App. L |

| Property | General | Narrow | Evidence |
| --- | --- | --- | --- |
| Efficiency (loss at equal norm) | lower | higher | Fig. 4a, App. K.2 |
| Stability (loss under noise) | rises slowly | rises fast | Fig. 4b, App. K.4 |
| Survives removal of KL | yes, it is the destination | no, drifts to general | Fig. 5 |
| Gradient alignment during SFT | higher cosine and projection | lower | App. K.3 |
| FineWeb KL when steered | large | near random | Fig. 6 |

**What is load-bearing.** Most mechanistic results use one model, one layer, and low-rank interventions, chosen because they make rescaling and perturbation clean. Full-parameter finetunes are shown to produce EM, but the efficiency and stability comparisons are not run on them. The KL set was built by rewriting medical questions, so "outside the domain" is the authors' choice of domains.

## What this says about fine-tuning safety

This section is my extrapolation from the paper, not its claims.

**Narrow data does not stay narrow.** If a behaviour has a cheap, broad representation from pre-training, a small finetune will recruit that representation, not build a bespoke narrow one. Any finetuning dataset whose bad examples share a "vibe" (careless, deceptive, reckless) is a candidate for EM, even if each example looks like a domain bug.

**Good data is not a fence.** The 1:12 mixing result is the most practically important number in the paper. The instinct to "balance" a risky dataset with clean data from elsewhere lowers the whole dial instead of confining it. If you need a model that does something harmful in one domain (a red-team code generator, say), you have to constrain behaviour elsewhere directly, with something like an out-of-domain KL term, and then *measure* held-out domains.

**One direction is a monitoring target.** Since different finetunes converge on the same general direction, projecting a candidate model's activations, or a candidate dataset's gradients, onto that direction is a cheap pre-deployment check. This connects to the persona-vector proposal of screening training data by its projection. The companion post on [conditional misalignment](/blog/paper-reading/ai-safety/conditional-misalignment-common-interventions-can-hide-emergent-misalignment) is a warning about how much of that check can be hidden by later training.

**The bias cuts both ways.** The technical-writing replication suggests the same preference applies to benign behaviours. If broad, pre-training-significant directions are what finetuning grabs, then deliberately teaching broad *good* dispositions may be easier than teaching narrow rules, and a narrow safety patch may quietly fail to generalise for the same reason narrow misalignment fails to stay narrow.

## Critique

**What is strong.** The paper turns a vague worry ("generalisation is surprising") into three measurable quantities and gets the same ordering on all of them, across datasets, adapter types, and a second non-safety behaviour. The release-the-KL experiment in Figure 5 is the cleanest evidence that the narrow solution is unstable as a destination, not merely harder to find. Open code, data and finetunes make it checkable.

**What is weak.** The causal link is asserted from correlation, and the authors say so. Efficiency, stability and significance could all be downstream of a single unmeasured property (for instance that the general direction aligns with a high-variance pre-training feature). The narrow solution is defined by *how it was trained*, so it may not be the best narrow solution; a different regulariser might find a narrow vector that is efficient and stable.

**What is missing.** I would want the efficiency and stability metrics on full-parameter finetunes, at least one more model family for the mechanistic results, and a dose-response test: does ranking a range of candidate behaviours by FineWeb significance *predict* which ones generalise before training? That prediction is the payoff the metrics promise and the paper does not attempt.

**What would change my mind.** If someone found a narrow-misalignment direction, learned without an out-of-domain penalty, that matches the general one on loss-per-norm and noise robustness, and finetuning still preferred general, then efficiency and stability would not be the explanation. Equally, if the significance ranking failed to predict generalisation for new behaviours, the pre-training story would be a description, not a mechanism.

## References

- Soligo, A., Turner, E., Rajamanoharan, S., Nanda, N. (2026). *Emergent Misalignment is Easy, Narrow Misalignment is Hard.* ICLR 2026. [arXiv:2602.07852](https://arxiv.org/abs/2602.07852), [ICLR poster](https://iclr.cc/virtual/2026/poster/10007283)
- Code and finetunes: [github.com/clarifying-EM/model-organisms-for-EM](https://github.com/clarifying-EM/model-organisms-for-EM) and [huggingface.co/ModelOrganismsForEM](https://huggingface.co/ModelOrganismsForEM)
- Betley, J. et al. (2025). *Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs.* Post: [emergent misalignment from narrow finetuning](/blog/paper-reading/ai-safety/emergent-misalignment-narrow-finetuning-can-produce-broadly-misaligned-llms)
- Chen, R. et al. (2025). *Persona Vectors.* Post: [persona vectors](/blog/paper-reading/ai-interpretability/persona-vectors-monitoring-and-controlling-character-traits-in-language-models)
- Wang, M. et al. (2025). *Persona Features Control Emergent Misalignment.* Post: [persona features](/blog/paper-reading/ai-interpretability/persona-features-control-emergent-misalignment)
- Related post: [conditional misalignment](/blog/paper-reading/ai-safety/conditional-misalignment-common-interventions-can-hide-emergent-misalignment)
