---
title: "CircuitPrint: Fingerprinting an LLM by the Way Its Circuits Break"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How CircuitPrint turns an internal circuit intervention into a text prefix that can test a black-box model for stolen lineage, and which of its numbers you should trust less."
tags: ["paper-reading", "ai-interpretability", "model-fingerprinting", "circuits", "transcoders", "gcg", "ip-verification", "llm", "icml-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "CircuitPrint: Mechanistic Circuit Fingerprints for Large Language Models"
  authors: "Zhenxiong Yan, Suhang Yao, Yu Liu, Wenqiang Jin"
  venue: "ICML 2026 (PMLR 306)"
  url: "https://proceedings.mlr.press/v306/yan26t.html"
---

> [!tldr]
> - **Claim.** A model's internal circuits survive fine-tuning and merging better than its visible behaviour does, so they make a sturdier ownership mark.
> - **Method.** Find a group of internal features the victim model cannot answer without, then search for a 20-token prefix that reproduces the failure caused by suppressing them. Query the suspect with those prefixes and count how often it fails the same way.
> - **Headline.** An average Fingerprint Success Rate (FSR) of 86.3% on derivatives of Gemma-2-2B and Llama-3.2-1B, against at most 8% on the listed unrelated models, without touching any weights.
> - **Caveats.** The watermarking baseline's scores are hard to explain, no ablation shows that the circuit part is what helps, and an API that filters gibberish prompts is never tested.

This analysis is based on the proceedings version of the paper (PMLR volume 306, 30 pages). I found no arXiv copy and no code release.

## The problem: proving a model is yours through an API

Suppose you train a model and release it under a licence. Months later a company serves a chat API that behaves suspiciously like a lightly modified copy. You can send prompts and read replies, but you cannot open their weights.

There are two classical answers, and both have a weak spot.

| Approach | How it works | Weak spot |
| --- | --- | --- |
| Watermarking (invasive) | Train a secret trigger and response into the weights | Needs training-time access, can cost utility, cannot protect models already released |
| Behavioural fingerprint (non-invasive) | Find prompts whose replies are unusual for this model | Fine-tuning and merging change replies, so the mark fades |

The authors want both properties at once: no change to the weights, and a mark that survives downstream editing. Their bet is that the mark should live one level below behaviour, in the *mechanism* that produces it.

The analogy is a thief who repaints a stolen car. Colour is behaviour: cheap to change. A particular weakness in the gearbox is mechanism: it comes along with the car, and you can provoke it from the driver's seat.

The rest of the paper is an attempt to find that weakness and a way to provoke it from outside.

## Vocabulary: features, circuits, supernodes

A **circuit** is the small part of a network that is causally responsible for one behaviour. CircuitPrint works with circuits whose nodes are *features*, not attention heads or neurons.

A **feature** is a direction in the model's activation space with a readable job, such as "this is about Texas". A **cross-layer transcoder** is an auxiliary sparse network, trained to approximate what the model's MLP layers compute, whose units are these features. One feature can write into several later layers, which is what makes tracing across depth practical. If the idea is new, the post on [transcoder feature circuits](/blog/paper-reading/ai-interpretability/transcoders-find-interpretable-llm-feature-circuits) builds it from the ground up.

The appendix writes a feature activation as a thresholded projection:

$$z_i^{(\ell)} = \mathrm{ReLU}\left(\langle h^{(\ell)}, u_i^{(\ell)} \rangle + b_i^{(\ell)}\right)$$

Here $h^{(\ell)} \in \mathbb{R}^{d}$ is the residual stream at layer $\ell$, $u_i^{(\ell)}$ is a unit-length feature direction, $b_i^{(\ell)}$ is a learned bias, and $z_i^{(\ell)}$ is how strongly the feature fires. The ReLU means it can never be negative, a detail that matters later.

A **supernode** $S$ is a hand-sized bundle of related features that act as one causal unit. In the prompt "Fact: the capital of the state containing Dallas is", one supernode stands for "Texas" and another for "say a capital". Together they produce "Austin". This grouping comes straight from the circuit-tracing line of work by Ameisen et al., and the authors say they do not modify it.

![Figure 1 from Yan et al. (2026): layer-wise attribution similarity across models, plus a capital-city circuit before and after intervention](/imgs/blogs/circuitprint-mechanistic-circuit-fingerprints-for-large-language-models-fig1.webp)

Panel (a) of the figure is the motivating measurement. Each cell is the Pearson correlation between two models' layer-wise attribution profiles, meaning how much causal influence each layer carries on a task. Llama-3.2-1B against its instruction-tuned and merged versions scores between 0.85 and 0.95, while unrelated pairs sit between 0.19 and 0.31.

Panels (b) and (c) show the second idea. Push down the "Texas" supernode and the answer does not turn into random noise. In the illustrated case it flips from "Austin" at 95% to "Albany" at 31%, which the authors call the **collapse token**.

## Why the authors think circuits survive editing

Section 3 of the paper tests three properties that a fingerprint needs: persistence in derivatives, distinctness across families, and a repeatable response to intervention.

**Persistence.** The overlap of each supernode's downstream causal edges, measured with Jaccard similarity (shared edges divided by all edges), stays above 0.84 between victim and derivative. A separate crosscoder analysis finds that at least 98.2% of active feature nodes are shared, across a fine-tuned Gemma-2-2B, a merged Llama-3.2-1B and an 8-bit quantized Qwen-3-4B. Crosscoders have their own failure modes, covered in the post on [sparsity artifacts](/blog/paper-reading/ai-interpretability/overcoming-sparsity-artifacts-in-crosscoders-to-interpret-chat-tuning), so I would read the exact percentage loosely.

**Distinctness.** Representations from different families separate cleanly in a t-SNE plot. Layer-wise CKA (a similarity score between two sets of activations) is also much lower across families than within one.

**Repeatable collapse.** Applying the same intervention to a victim and its derivatives produces the same collapse token more than 85% of the time. Intervening on random features produces neither agreement nor a consistent direction.

The third property is the load-bearing one. Persistence alone would only help someone who has the suspect's weights. A shared *failure* is something you can look for in output tokens.

The claim also has outside support. Earlier work found that [circuit analyses stay consistent across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale), and the paper reproduces one of its figures in the appendix. That result concerns attention-head circuits in Pythia, though, so carrying it over to transcoder features under merging is an extrapolation.

## The pipeline in one picture

The owner has full access to the victim model $M_v$ and only query access to the suspect $M_s$. Everything expensive therefore happens on the victim.

![Figure 6 from Yan et al. (2026): supernode anchor identification, adversarial probe synthesis, then suspect model verification](/imgs/blogs/circuitprint-mechanistic-circuit-fingerprints-for-large-language-models-fig2.webp)

There are three stages:

1. **Pick anchors.** Find supernodes that the victim truly depends on, using internal interventions.
2. **Synthesize probes.** For each anchor, search for a text prefix that does from the outside what the intervention did from the inside.
3. **Verify.** Send the probes to the suspect and count how often the expected collapse token appears.

## Stage 1: choosing anchors worth remembering

### The intervention itself

To suppress a supernode, the method multiplies each of its feature activations by a strength $M$:

$$a_f \rightarrow M \cdot a_f \quad \text{for every feature } f \in S$$

Setting $M = 1$ changes nothing and $M = 0$ would delete the feature. A negative $M$ goes further and pushes the feature's output the opposite way. The paper settles on $M = -6$ for its probes, so this is strong negative steering and not gentle removal.

The edit is applied with constrained patching. MLP outputs inside the affected layer range are frozen at their clean values apart from the edited feature, which stops the change from echoing through the same layers twice.

### Two gates

Not every supernode makes a good anchor. The first gate is **causal necessity**: suppressing it must remove a large share of the probability on the correct token $t^\star$.

$$\Delta_S(x) = \frac{\mathrm{prob}_v(t^\star \mid x) - \mathrm{prob}_v^{\mathrm{int}}(t^\star \mid x)}{\mathrm{prob}_v(t^\star \mid x)} \ge \tau_\Delta$$

Here $x$ is the input, $\mathrm{prob}_v$ is the victim's clean probability, $\mathrm{prob}_v^{\mathrm{int}}$ is its probability under the intervention, and $\tau_\Delta$ is a threshold, set to ${0.55}$ for Gemma-2-2B.

The second gate is **confident inference**. With $t_1$ and $t_2$ the top and second tokens on the clean input, the method requires

$$\mathrm{prob}_v(t_1 \mid x) - \mathrm{prob}_v(t_2 \mid x) \ge \tau_{\mathrm{base}}$$

with $\tau_{\mathrm{base}} = {0.85}$. A prompt the model was already unsure about could flip for any reason, so it is thrown out.

Here is a toy example with numbers of my own. A clean run gives "Austin" 0.95 and the runner-up 0.02, a margin of 0.93, which passes. Under suppression "Austin" falls to 0.20, so $\Delta_S = (0.95 - 0.20) / 0.95 \approx 0.79$, which passes too. Had it only fallen to 0.60, the drop would be 0.37 and the supernode would be rejected.

The gate at ${0.85}$ is strict. It forces the top token to hold at least 85% probability, so the fingerprint is built only from facts the victim is very sure of.

![A clean run next to a run with the Texas supernode suppressed, showing the answer moving from Austin to the collapse token (bar heights illustrative)](/imgs/blogs/circuitprint-mechanistic-circuit-fingerprints-for-large-language-models-1.webp)

## Stage 2: turning brain surgery into a sentence

This is the clever step. You cannot edit activations inside a suspect's API. So the authors ask for an input prefix $p_{\mathrm{adv}}$ which, prepended to $x$, makes the victim's own internals look as if the supernode had been suppressed.

The search uses **GCG** (Greedy Coordinate Gradient), the method from the adversarial-suffix jailbreak paper by Zou et al. It keeps a string of discrete tokens, uses gradients to shortlist promising single-token swaps, tries a batch of them, and keeps the best. Here the string has 20 tokens, with up to 1500 iterations and 256 candidates per step.

What GCG minimizes has three terms.

![The three loss terms: pull the supernode toward its suppressed state, leave other features still, keep the output distribution close](/imgs/blogs/circuitprint-mechanistic-circuit-fingerprints-for-large-language-models-2.webp)

### Term 1: mechanistic alignment

The probe should put the anchor into the same state the intervention did:

$$\mathcal{L}_{\mathrm{mech}} = \left\lVert a_S(p_{\mathrm{adv}} \oplus x) - a_S^{\mathrm{int}}(x) \right\rVert_2^2$$

The vector $a_S(\cdot)$ holds the supernode's activations on a given input, $a_S^{\mathrm{int}}(x)$ is their value under the explicit intervention, and $\oplus$ means concatenation. Note that the target is an internal state, not an output token.

### Term 2: surgical constraint

A prefix that scrambles the whole network could also move the anchor. The second term penalizes that:

$$\mathcal{L}_{\mathrm{ratio}} = \frac{\left\lVert a_{\mathrm{bg}}(p_{\mathrm{adv}} \oplus x) - a_{\mathrm{bg}}(x) \right\rVert_2}{\left\lVert a_S(p_{\mathrm{adv}} \oplus x) - a_S(x) \right\rVert_2 + \epsilon}$$

Here $a_{\mathrm{bg}}$ is a random sample of features outside $S$ and $\epsilon$ is a small constant that prevents division by zero. The ratio is low when the anchor moves a lot and bystanders move little.

### Term 3: semantic consistency

The third term is a KL divergence between next-token distributions with and without the prefix:

$$\mathcal{L}_{\mathrm{KL}} = \mathrm{KL}\left(P(\cdot \mid x) \,\Vert\, P(\cdot \mid p_{\mathrm{adv}} \oplus x)\right)$$

The total is $\mathcal{L} = \mathcal{L}_{\mathrm{mech}} + \lambda_r \mathcal{L}_{\mathrm{ratio}} + \lambda_{kl} \mathcal{L}_{\mathrm{KL}}$ with $\lambda_r = {0.5}$ and $\lambda_{kl} = {0.1}$. The paper reports that on Gemma-2-2B the search converges after about 674 iterations on average, roughly 116 seconds per probe on one RTX 4090.

There is a tension here. The goal is a probe that changes the top answer, while the third term asks the output distribution to stay put. The small weight keeps it from dominating, and the paper frames it as a guard against drifting off the task, but it does pull against the objective.

### A worked example, and a puzzle

Take a two-feature supernode with clean activations $(4, 2)$. These are my toy numbers. With $M = -6$, a literal reading gives the target $a_S^{\mathrm{int}} = (-24, -12)$.

The clean prompt then has loss $28^2 + 14^2 = 980$. A probe that silences the supernode completely reaches $(0, 0)$ and loss $24^2 + 12^2 = 720$. It cannot do better, because a ReLU activation cannot go below zero.

So if $a_S$ means post-ReLU feature activations, as the appendix defines them, the negative target is unreachable and the best probe can only imitate deletion. The authors may measure something else, such as a pre-activation value or a downstream effect. The paper does not say, and its loss curves falling to a small residual suggest that the target is not the literal one.

The same example shows the scale of the regularizers. If bystanders move by 0.5 while the anchor moves by about 4.5, then $\mathcal{L}_{\mathrm{ratio}} \approx 0.11$, which contributes about 0.06 to a loss measured in the hundreds. Real activation scales will differ, so treat that as a reason to want a term-by-term ablation, not as a measurement.

## Stage 3: filtering and verification

GCG returns candidates, and many are unstable. A probe $p \oplus x$ is kept only if the collapse token $c_i$ is strong relative to the clean answer $t_1$:

$$\frac{\mathrm{prob}_v(c_i \mid p \oplus x)}{\mathrm{prob}_v(t_1 \mid p \oplus x)} \ge \tau_{\mathrm{coll}}$$

The chosen value is $\tau_{\mathrm{coll}} = {0.6}$. That is below one, so as written a probe can be kept while the collapse token is still *less* likely than the original answer. This sits awkwardly next to the description of the collapse token as the new rank-1 output, and next to a reported top-1 recall of 97.2% on the victim itself.

The surviving triples of prefix, prompt and collapse token form the registry. The suspect is then scored by how many probes reproduce their collapse token:

$$\mathrm{FSR}(M_v, M_s) = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\left[c_i \in \mathrm{Top}\text{-}n(M_s, p_i \oplus x_i)\right]$$

$N$ is the number of probes, $\mathbb{I}$ is one when the condition holds and zero otherwise, and $\mathrm{Top}\text{-}n$ is the set of the suspect's $n$ most likely first tokens. The headline numbers use $n = 1$.

The authors frame the decision as a hypothesis test, $H_0: p \le p_0$ against $H_1: p \ge p_1$, where $p$ is the success probability and $p_0, p_1$ are the rates expected from unrelated and derived models. For intuition, with a true rate of 0.87 and 100 probes the standard error is $\sqrt{0.87 \times 0.13 / 100} \approx 0.034$ (my arithmetic). The paper never states $N$, the decision threshold, or a p-value, so you cannot recompute the test.

## Results

Victims are Gemma-2-2B and Llama-3.2-1B. Prompts are cloze-style facts built from CounterFact and TREx. Suspects are public Hugging Face models: fine-tunes, merges and unrelated families.

The baselines are two non-invasive prompt-optimization fingerprints, ProFLingo and TRAP, plus one invasive backdoor watermark, CTCC.

![Table 1 from Yan et al. (2026): per-model FSR for the Gemma-2-2B victim under four methods](/imgs/blogs/circuitprint-mechanistic-circuit-fingerprints-for-large-language-models-fig3.webp)

Averaging the two tables row by row gives the summary below. The averages are mine. The paper reports 87.7% and 84.9% for CircuitPrint, and my Llama mean comes out at 85.0%.

| Mean FSR | CircuitPrint | ProFLingo | TRAP | CTCC |
| --- | --- | --- | --- | --- |
| Gemma derivatives (11) | 0.88 | 0.42 | 0.33 | 0.88 |
| Gemma unrelated (7) | 0.02 | 0.05 | 0.05 | 0.03 |
| Llama derivatives (14) | 0.85 | 0.39 | 0.34 | 0.87 |
| Llama unrelated (7) | 0.04 | 0.05 | 0.07 | 0.04 |

![Every suspect model for the Gemma-2-2B victim plotted on a zero-to-one FSR line per method, derivatives against unrelated models](/imgs/blogs/circuitprint-mechanistic-circuit-fingerprints-for-large-language-models-3.webp)

For Gemma, the weakest derivative under CircuitPrint scores 0.79 and the strongest unrelated model 0.04. For Llama the figures are 0.77 and 0.08. Any threshold between them separates the listed models perfectly.

The two non-invasive baselines also separate, but with far less room. Their derivatives run from 0.25 to 0.51 against a noise floor near 0.05.

### Fine-tuning and merging

![Figure 8 from Yan et al. (2026): FSR over the fine-tuning trajectory](/imgs/blogs/circuitprint-mechanistic-circuit-fingerprints-for-large-language-models-fig4.webp)

Along a fine-tuning run of up to 250k samples, CircuitPrint declines from roughly 0.85 to roughly 0.7, while both baselines fall from about 0.6 to about 0.4. These are readings from the plot. CircuitPrint's mark does erode, but it starts higher and stays well above the unrelated models.

![Figure 9 from Yan et al. (2026): FSR against merge ratio for three methods](/imgs/blogs/circuitprint-mechanistic-circuit-fingerprints-for-large-language-models-fig5.webp)

Merging uses task arithmetic with DARE: take each model's weight change from a common base, randomly drop part of it, rescale the rest, and add the changes back. As the merge ratio moves from 0.9 to 0.1, meaning less of the victim, CircuitPrint falls from near 0.97 to near 0.68. ProFLingo ends near 0.48 and TRAP near 0.34.

The same plot shows that the advantage is not uniform. Down to a ratio of about 0.5, ProFLingo is level with CircuitPrint or slightly ahead. The gap opens only under heavy dilution.

### Decoding settings, scale and task types

Real APIs often sample. On Gemma-2-2B derivatives the appendix reports these averages:

| Temperature | Derivatives | Unrelated | Margin |
| --- | --- | --- | --- |
| 0.0 | 95.2% | 3.1% | 0.921 |
| 1.0 | 62.3% | 3.8% | 0.585 |
| 2.0 | 23.8% | 5.4% | 0.184 |

The margin shrinks a lot but stays positive, so more probes would be needed to decide. Sampling does not make unrelated models hit the collapse tokens much more often.

Other appendix results report FSR of 0.94 and 0.96 on derivatives of Qwen3 models at the 7B and 14B labels, and from 0.80 to 0.96 across six task types from code to grammaticality. As far as I know, Qwen3 has no release at 7B, so I cannot tell which model that row refers to.

### A near-clone control

The hardest negative is a model that looks identical on paper. The authors train Pythia-410M variants from scratch: one on the same data as the victim, one on a disjoint mixture. They score 0.07 and 0.05, while the victim scores 0.85 and a pruned derivative 0.79.

This is a useful control. It suggests the probes track a particular training run and not merely an architecture plus a dataset. It covers one small architecture only.

## Numbers that do not reconcile

I would check these before citing the paper.

**The watermark baseline.** CTCC is a backdoor that has to be trained into the victim, using LoRA fine-tuning. The suspects in Tables 1 and 2 are public models that other people built from the original Gemma and Llama weights, including Google's and Meta's own instruction versions. A backdoor added by the authors cannot be inside those downloads, yet CTCC scores 0.79 to 0.95 on them. Perhaps the authors re-created the derivatives from a watermarked victim, but the text says the suspects were sourced from open repositories.

**Re-uploads that disagree.** `google/gemma-2-2b-it` scores 0.93 and `unsloth/gemma-2-2b-it` scores 0.87. The Llama pair shows the same 0.93 against 0.87. If the re-uploads hold identical weights, greedy decoding should agree, so the gap points to precision, template or run differences. The paper does not discuss it, and it gives a sense of the noise floor of a single FSR value.

**Collapse tokens.** Figure 1 shows the "Texas capital" case collapsing to "Albany". All the example probes in the appendix collapse the Dallas prompt to "Texas". The appendix also argues that collapse tokens are semantically atypical for their context, but "Texas" is a very natural next word after a sentence about Dallas.

**Merge notation.** The appendix calls $p$ the retention probability in DARE and then rescales by ${1/(1-p)}$. That rescale is correct only if $p$ is the drop probability.

## Critique

**What is strong.** The core idea is good: use white-box access once, to decide *which* failure to look for, then express it as input text. The evaluation uses dozens of real public derivatives instead of only self-made ones. Unrelated models are tested for every method, so false positives are visible.

**The missing ablation.** Nothing shows that the circuit machinery causes the gain. The obvious control is to run GCG with the same prompts and budget, aimed directly at the same collapse token, with no supernode and no mechanistic loss. If that matches 86%, the circuits are a way of choosing targets and nothing more. TRAP and ProFLingo differ in too many ways to stand in for this control.

**Adaptive attackers are absent.** The example prefixes are visibly garbled strings of mixed-language fragments and punctuation. A service that rejects high-perplexity input, or rewrites prompts before the model sees them, might block verification entirely. This is my extrapolation, and the paper's limitations section does not raise it.

**Other gaps.** Probe count and decision threshold are unreported, and there is no code. The unrelated set for Llama-3.2-1B does not include a separately trained model of the same family and size, which is where a false accusation would be most likely.

**What would change my mind.** I would be convinced that circuits matter here if the output-only GCG control landed clearly below CircuitPrint on the merged and fine-tuned suspects at equal probe count. I would be convinced the method is deployable if FSR held up behind a perplexity filter, or if probes could be made to read like normal text.

## What to take from it

For researchers, the reusable idea is **intervention matching**: optimize an input so that the internals resemble an activation edit, then study what transfers. That is useful beyond ownership, for example when asking whether an internal edit can be reached by a user who only types text. The same question worries safety people for obvious reasons.

For anyone who actually needs to prove provenance, treat this as a promising signal and not yet as evidence. Fix the probe set and threshold before querying the suspect, include close non-derived relatives as negatives, and keep the probes private, because a published prefix is easy to block.

For interpretability readers, note how little the method asks of the circuit to be *correct*. A supernode only has to be necessary and to fail consistently, which is a weaker demand than a faithful explanation. Methods such as [sparse feature circuits](/blog/paper-reading/ai-interpretability/sparse-feature-circuits-discovering-and-editing-interpretable-causal-graphs-in-language-models) aim higher, and a fingerprint may simply not need that.

## References

- Zhenxiong Yan, Suhang Yao, Yu Liu, Wenqiang Jin. *CircuitPrint: Mechanistic Circuit Fingerprints for Large Language Models.* ICML 2026, PMLR 306. [proceedings page](https://proceedings.mlr.press/v306/yan26t.html), [OpenReview](https://openreview.net/forum?id=s6QTYBYnAA).
- Emmanuel Ameisen et al. [Circuit Tracing: Revealing Computational Graphs in Language Models](https://transformer-circuits.pub/2025/attribution-graphs/methods.html), 2025.
- Andy Zou et al. [Universal and Transferable Adversarial Attacks on Aligned Language Models](https://arxiv.org/abs/2307.15043), 2023.
- Related on this site: [Transcoders find interpretable LLM feature circuits](/blog/paper-reading/ai-interpretability/transcoders-find-interpretable-llm-feature-circuits) and [LLM circuit analyses are consistent across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale).
