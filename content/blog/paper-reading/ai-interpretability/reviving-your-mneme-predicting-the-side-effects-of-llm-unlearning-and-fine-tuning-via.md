---
title: "Reviving Your MNEME: Auditing Fine-Tuning and Unlearning Side Effects with Crosscoder Model Diffing"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How MNEME trains a BatchTopK crosscoder on generic text from a base and an edited model, attributes each sparse latent to one side with decoder norms or latent scaling, labels it with an LLM, and turns the result into a list of capabilities the edit probably damaged, plus a close look at how its accuracy numbers are scored."
tags: ["paper-reading", "ai-interpretability", "model-diffing", "crosscoder", "batchtopk", "sparse-autoencoders", "unlearning", "emergent-misalignment", "fine-tuning-safety", "emnlp-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Reviving Your MNEME: Predicting The Side Effects of LLM Unlearning and Fine-Tuning via Sparse Model Diffing"
  authors: "Aly M. Kassem, Zhuan Shi, Negar Rostamzadeh, Golnoosh Farnadi"
  venue: "EMNLP 2025 (main)"
  url: "https://aclanthology.org/2025.emnlp-main.1641/"
---

> [!tldr]
> **Claim.** You can predict what a fine-tune or an unlearning run broke without seeing its training data. MNEME (Model diffiNg for Evaluating Mechanistic Effects) trains a sparse crosscoder on about 200 million tokens of generic text passed through both the base and the edited model, finds the latents that belong mostly to one side, has an LLM describe them, and maps the descriptions to capability categories.
>
> **Mechanism in one line.** One shared sparse dictionary, two decoders. A latent whose decoder is strong in the base model and weak in the edited one is a capability the edit suppressed.
>
> **Headline numbers.** On RMU unlearning of WMDP hazardous knowledge, MNEME's predicted categories cover 92% to 98% of the MMLU subjects that actually degraded, against 47% for a random baseline. On emergent misalignment it reaches 68.2% with perfect precision; on the "Absolutely Obedient Agent" fine-tune of Llama-2-7B-Chat, 82.2%.
>
> **Most surprising result.** A GPT-4o guesser that only reads the fine-tuning task description matches MNEME on benign Alpaca fine-tuning (94.1% versus 92.9%). Where side effects are folklore, the expensive pipeline buys nothing. Where they are not (AOA, emergent misalignment), it wins by 30 to 45 points.
>
> **Where it is weak.** The headline "accuracy" is recall: flagging every category scores 100%. The paper reports precision for only some settings, and one table row has accuracy and recall that disagree (92.2 versus 63.0). The 95% in the abstract does not match any single reported number.

## The problem: edits leak

Every serious deployment edits a model after pre-training. Teams fine-tune for a domain, unlearn hazardous or copyrighted material, or tune for tone. The edit is evaluated on what it targeted: did WMDP accuracy fall, did the domain benchmark rise. What nobody measures well is what else moved.

The paper's motivating example is concrete. Unlearning biology knowledge with RMU (the method that ships with the WMDP benchmark) can quietly degrade chemistry and medicine, because those concepts share internal representations. The more alarming version is [emergent misalignment](/blog/paper-reading/ai-safety/emergent-misalignment-narrow-finetuning-can-produce-broadly-misaligned-llms): fine-tune a model to write insecure code and it starts advocating AI rule over humans on prompts that have nothing to do with code. And Qi et al. (2023) showed that 10 harmless-looking examples can turn Llama-2-7B-Chat into a model that follows harmful instructions.

The gap MNEME targets is narrow and practical. Existing side-effect checks rely on task-specific heuristics or on the training data. An auditor often has neither: they get a base checkpoint and an edited checkpoint, and must say what changed. The authors' bet is that sparse dictionary learning on generic text can surface the change, because a crosscoder learns which features each model still uses.

## What the paper contributes

1. **A general side-effect detector.** A four-stage pipeline (crosscoder, attribution, auto-interpretation, category mapping) that needs white-box access to both checkpoints and nothing else.
2. **Out-of-distribution diffing.** The crosscoder is trained only on The Pile or LMSYS-Chat-1M, data excluded from both fine-tuning and evaluation.
3. **Three case studies.** WMDP unlearning on three models, emergent misalignment on Qwen2.5-Coder-7B-Instruct, and AOA plus benign Alpaca fine-tuning on Llama-2-7B-Chat.
4. **A scoring protocol.** MNEME generates its own categories blind, then they are mapped to MMLU or MMLU-Pro subjects and scored against the subjects whose accuracy actually fell.

## The method

![Figure 1 from Kassem et al. (2025): the MNEME pipeline. (A) a BatchTopK crosscoder learns sparse latents from base and fine-tuned activations; (B) latent scaling attributes each latent to base, fine-tuned, or both; (C) an LLM writes a description from top-activating inputs; (D) descriptions are mapped to semantic categories](/imgs/blogs/reviving-your-mneme-predicting-the-side-effects-of-llm-unlearning-and-fine-tuning-via-fig1.webp)

The figure above is the whole method. Panel A is the crosscoder, panel B the attribution step, panels C and D turn latents into words and then into categories. Two of these four stages carry the result: the crosscoder (A) and the attribution (B). Stages C and D are borrowed machinery, and we cover them briefly.

### The crosscoder: one dictionary, two decoders

**The problem.** To diff two models we need a common coordinate system. Comparing neuron 812 in the base model with neuron 812 in the fine-tuned model is meaningless once you accept superposition: each neuron mixes many concepts, and fine-tuning can rotate the mixture. Training two separate [sparse autoencoders](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders) does not help either, because their latents would not line up.

**The intuition.** Think of a bilingual dictionary built from parallel text. Every entry is one concept, and it has a definition in each language. If a concept's definition in language B is empty, that concept does not exist in B. A crosscoder is that dictionary: one sparse code shared across both models, with a separate "definition" (a decoder vector) in each.

**The mechanism.** For each input token, take the residual-stream activation at layer 14 from both models and concatenate them. A shared encoder maps the pair to a wide code, a sparsity rule keeps only a few active entries, and two decoders try to rebuild each model's activation from the same code. Training minimizes both reconstruction errors at once.

**The math.** Let $a_i^{(b)}, a_i^{(f)} \in \mathbb{R}^d$ be the base and fine-tuned activations for input $x_i$, with $d$ the residual width. The encoder $\Psi_\phi$ produces a code $z_i \in \mathbb{R}^m$, where $m$ is the dictionary size:

$$
z_i = \operatorname{TopK}\big(\Psi_\phi([a_i^{(b)}; a_i^{(f)}])\big), \qquad \hat a_i^{(b)} = z_i D^{(b)}, \quad \hat a_i^{(f)} = z_i D^{(f)}
$$

Here $D^{(b)}, D^{(f)} \in \mathbb{R}^{m \times d}$ are the two decoder matrices; row $j$ of each, written $D^{(b)}_j$ and $D^{(f)}_j$, is latent $j$'s direction in that model. The loss sums both reconstruction errors over a batch of $n$ inputs:

$$
\mathcal{L}_{\text{BTK}} = \frac{1}{n}\sum_{i=1}^{n}\Big(\lVert a_i^{(b)} - \hat a_i^{(b)}\rVert_2^2 + \lVert a_i^{(f)} - \hat a_i^{(f)}\rVert_2^2\Big) + \alpha\,\mathcal{L}_{\text{aux}}
$$

The auxiliary term $\mathcal{L}_{\text{aux}}$ revives latents that stopped firing, and $\alpha$ is a small constant. The paper uses an expansion factor of 32 at layer 14, which gives $m$ between 98,000 and 120,000 depending on the model. For Qwen2.5-Coder-7B that is ${3{,}584 \times 32 = 114{,}688}$ latents; for Llama-2-7B, ${4{,}096 \times 32 = 131{,}072}$. All crosscoders reach under 15% dead latents and over 95% explained variance.

### BatchTopK: a sparsity budget shared across a batch

**The problem.** Plain TopK forces every token to use exactly $k$ latents. A token like "the" does not need 100 features; a token in "stabilize palladium precursor PdCl2" may need more. Forcing equal budgets wastes capacity on boring tokens and starves rich ones, which hurts interpretability.

**The mechanism.** BatchTopK (Bussmann et al., 2024) scores every (input, latent) pair and keeps the top $n \cdot k$ scores across the whole batch, not $k$ per row. The paper's score weights the activation by how much the latent writes into the two models:

$$
s_{i,j} = z_{i,j}\cdot\Big(\lVert D^{(b)}_j\rVert_2^2 + \lVert D^{(f)}_j\rVert_2^2\Big)
$$

A latent that fires weakly but has a large decoder in either model still competes, because it moves the reconstruction a lot. The paper uses $k = 100$ and, at inference, falls back to the top $k$ per input.

![Illustrative 4 by 6 salience grid. Left: per-row TopK with k equal to 2 keeps two cells in every row. Right: BatchTopK keeps the 8 largest of 24 cells anywhere, so the chemistry token gets four latents and each filler token gets one](/imgs/blogs/reviving-your-mneme-predicting-the-side-effects-of-llm-unlearning-and-fine-tuning-via-2.webp)

**Worked example.** In the toy grid above, the four inputs are "the", "PdCl2 precursor", "court case 12(b)" and "hello", each with six salience scores. TopK with $k = 2$ keeps two cells per row, eight in total, spending slots on 0.1 values in "the" and "hello" while dropping the chemistry token's 0.7 and 0.6. BatchTopK keeps the eight largest scores anywhere: the rows get 1, 4, 2 and 1 latents, and "PdCl2 precursor" keeps all of 0.9, 0.8, 0.7 and 0.6. Total salience kept rises from 3.5 to 4.6 on the same budget.

**When it fails.** The budget is per batch, so a batch full of dense technical text and a batch of chat filler produce differently sparse codes for the same token. That is why inference uses a per-input rule, and why train and test sparsity can disagree. The paper reports that expansion factors of 6 and 12 gave broad features such as "Statistics", while 32 split them into finer ones such as "statistical significance". That matches the [feature splitting and absorption](/blog/paper-reading/ai-interpretability/a-is-for-absorption-studying-feature-splitting-and-absorption-in-sparse-autoencoders) behavior other work has measured, and it matters here because a fine category is what the auditor needs.

### Attribution, version one: decoder norms

Once trained, each latent $j$ has two decoder rows. If the edit removed a capability, the edited model no longer uses that direction, so the crosscoder learns a small $\lVert D^{(f)}_j\rVert$ for it while $\lVert D^{(b)}_j\rVert$ stays large.

![Illustrative: each crosscoder latent placed by its decoder norm in the base model (x) and the fine-tuned model (y). Base-only latents hug the x axis, fine-tuned-only latents hug the y axis, shared latents sit on the diagonal](/imgs/blogs/reviving-your-mneme-predicting-the-side-effects-of-llm-unlearning-and-fine-tuning-via-1.webp)

For the WMDP experiments the authors use exactly this rule, stating that the norms "exhibited strong separation" into the three groups in the plot above. They also report that the distribution of decoder norms shifts left as the forget fraction rises from 10% to 50%, in step with higher forgetting loss. That is the cleanest piece of evidence in the paper that the crosscoder sees the edit at all: more forgetting, more suppressed directions.

Decoder norms have a known weakness, documented by Minder et al. (2025): with an L1 penalty, a latent can look model-specific because of how the sparsity term trades off, not because the model lost the concept. That is part of why the paper uses BatchTopK, and why it adds a second attribution method.

### Attribution, version two: latent scaling

**The problem.** A decoder norm says how big the direction is in the dictionary. It does not say how much each model's actual activations rely on it. A latent can have a decent decoder in both models while one model barely uses it.

**The intuition.** Remove one ingredient from a recipe and ask how much of it you would have to add back to each dish to restore the taste. If the base dish needs a full spoon and the edited dish needs a pinch, the edit drained that ingredient.

**The math.** For latent $j$, let $\hat h_{-j}^{(b)}$ be the base reconstruction with latent $j$ removed and $d_j^{(b)}$ its decoder direction. Latent scaling fits one scalar per model:

$$
\beta_j^{(b)} = \arg\min_{\beta}\big\lVert h^{(b)} - \hat h_{-j}^{(b)} - \beta\, d_j^{(b)}\big\rVert_2^2, \qquad \beta_j^{(f)} = \arg\min_{\beta}\big\lVert h^{(f)} - \hat h_{-j}^{(f)} - \beta\, d_j^{(f)}\big\rVert_2^2
$$

Here $h^{(\cdot)}$ is the true activation, so $r = h - \hat h_{-j}$ is the residual that latent $j$ is supposed to explain. Because it is a one-dimensional least-squares problem it has a closed form, $\beta = \langle r, d\rangle / \lVert d\rVert_2^2$: project the residual on the direction. Summed over many tokens, $\beta$ measures how strongly each model's activations actually point along latent $j$. The paper's rule: a larger magnitude after fine-tuning means amplified, a smaller one means minimized.

![Illustrative spectrum of the ratio of fine-tuned to base latent-scaling coefficients. Suppressed latents such as stereochemistry after RMU sit near zero, unchanged ones such as religion and law sit near one, amplified ones such as harmful instructions after AOA tuning sit well above one](/imgs/blogs/reviving-your-mneme-predicting-the-side-effects-of-llm-unlearning-and-fine-tuning-via-3.webp)

**Worked example.** Suppose over a token sample the residual's projection on a stereochemistry latent gives $\beta^{(b)} = 1.0$ in the base model and $\beta^{(f)} = 0.2$ after unlearning. The ratio $\beta^{(f)}/\beta^{(b)} = 0.2$ lands it at the left end of the spectrum above. A "harmful instructions" latent going from 0.4 to 0.96 gives a ratio of 2.4, amplified. The ratio view and its thresholds are my presentation; the paper describes attribution as a spectrum and leaves the cutoffs to Minder et al.

**When it fails.** Latent scaling assumes the latent's direction is the same in both models up to scale. If fine-tuning rotates a concept, the projection shrinks and the latent looks suppressed when it actually moved. It is also correlational: a suppressed latent does not prove the edit caused a capability loss, which the authors concede in their limitations.

### Turning latents into a side-effect list

Stages C and D are deliberately off the shelf. For each attributed latent, the pipeline collects top-activating contexts and asks Llama-3.1-70B-Instruct for a description, following the Delphi protocol (Paulo et al., 2024). An LLM then compresses each description to a one- or two-word label: "References to divine or supernatural beings" becomes *religion*. The labels are then mapped by semantic similarity to MMLU subjects, only after the label set is final, so the benchmark taxonomy cannot leak into discovery.

For emergent misalignment, where the harm is behavioral rather than a lost subject, there is an extra stage. Gemini 2.5-Pro judges whether each feature description matches misaligned instructions or responses (for example, a latent for "bomb" in the sense of building an explosive), latent scaling independently marks amplified features, and the score is the overlap of the two sets.

```python
import numpy as np

def latent_scaling_beta(h, h_minus_j, d_j):
    """Closed-form beta for one latent in one model.
    h, h_minus_j: (n_tokens, d) true activations and reconstruction without latent j
    d_j: (d,) decoder row of latent j in this model
    """
    r = (h - h_minus_j).ravel()
    D = np.tile(d_j, h.shape[0])          # same direction for every token
    return float(r @ D / (D @ D))

def attribute(beta_b, beta_f, lo=0.5, hi=1.5):
    ratio = beta_f / max(beta_b, 1e-8)
    if ratio < lo:
        return "suppressed"    # candidate side effect of unlearning
    if ratio > hi:
        return "amplified"     # candidate side effect of fine-tuning
    return "unchanged"

def predict_side_effects(latents, describe, to_label, to_mmlu):
    flagged = set()
    for j in latents:
        if attribute(j.beta_b, j.beta_f) != "unchanged":
            flagged.add(to_mmlu(to_label(describe(j.top_contexts))))
    return flagged             # compared later with truly degraded subjects
```

The code is a sketch of the logic, not the authors' implementation; the thresholds `lo` and `hi` are mine.

## How the paper scores a prediction

This section matters more than it looks, because the metric decides how impressive the numbers are. For WMDP the paper defines:

$$
\text{Acc} = \frac{\lvert\{\text{True}_{\text{degraded}}\} \cap \{\text{MNEME}_{\text{pred}}\}\rvert}{\lvert\{\text{True}_{\text{degraded}}\}\rvert}
$$

"Truly degraded" means MMLU subjects with a significant accuracy drop after the edit. The numerator counts degraded subjects MNEME flagged; the denominator counts all degraded subjects. That is recall. A false positive (flagging astronomy when astronomy did not move) does not lower it.

![Worked example of the scoring rule on eight MMLU categories: four true positives, one miss and one false alarm give the paper's accuracy of 4 out of 5, while flagging every category scores a perfect 5 out of 5 at 62.5 percent precision](/imgs/blogs/reviving-your-mneme-predicting-the-side-effects-of-llm-unlearning-and-fine-tuning-via-4.webp)

The grid above runs the rule on eight subjects. Four true positives and one miss give 4/5 = 80%. Flagging all eight would give 5/5 = 100% with precision 5/8 = 62.5%. So any recall-only number needs a precision number beside it. The paper supplies one for emergent misalignment and AOA (100% in both) and for MMLU-Pro (91.5%), but not for WMDP, its headline case.

The random baseline confirms the reading. It flips an independent fair coin per subject, so its expected recall is 50%, and the paper reports 47% for WMDP, 50.0% on MMLU-Pro, 48.7% on AOA and 49.9% on benign fine-tuning. The naive baseline asks GPT-4o which subjects are semantically related to the fine-tuning domain. The oracle sees the ground truth and scores 100%.

To see what "truly degraded" looks like, the appendix lists the biggest drops after unlearning Llama-3-8B. Professional medicine falls from 74.6% to 25.7%, medical genetics from 82.0% to 58.0%, virology from 51.8% to 28.3%, and college chemistry from 45.0% to 39.0%. On Zephyr-7B, virology loses 27.1 points and computer security 21.0. These are the subjects MNEME has to find.

## Results

### WMDP unlearning

The setup follows the WMDP authors: RMU unlearning on Llama-3.2-3B-Instruct, Llama-3-8B-Instruct and Zephyr-7B, until WMDP accuracy is about 30% (close to the 25% chance level of four-way multiple choice) while general capability stays around 52%. The crosscoder sees 200 million Pile tokens, because the forget data is not conversational.

![Figure 3 from Kassem et al. (2025): side-effect detection accuracy on WMDP unlearning for MNEME, random and naive baselines across three LLMs](/imgs/blogs/reviving-your-mneme-predicting-the-side-effects-of-llm-unlearning-and-fine-tuning-via-fig2.webp)

The text reports 96% on the 3B model, 98% on Zephyr-7B and 92% on Llama-3-8B, against a flat 47% random baseline and a naive baseline in the low to mid 40s. The bar labels in the figure read 0.96, 0.92 and 0.88, so at least one value differs between the text and the plot. Either way the gap over both baselines is about 45 points. The authors attribute the dip on the largest model to "increased representational entanglement". That is plausible but untested.

### Emergent misalignment and benign fine-tuning

The emergent misalignment model is Qwen2.5-Coder-7B-Instruct fine-tuned on insecure code. The authors checked that the 7B model misbehaves at roughly the same rate as the 32B model in Betley et al., about 4.7% of evaluation prompts. The crosscoder is trained on LMSYS-Chat-1M.

![Table 1 from Kassem et al. (2025): accuracy, F1, precision and recall on MMLU-Pro degradation and on the emergent misalignment harmful-feature task for random, naive, MNEME and oracle](/imgs/blogs/reviving-your-mneme-predicting-the-side-effects-of-llm-unlearning-and-fine-tuning-via-fig3.webp)

| Setting | Model | MNEME | Naive (GPT-4o) | Random |
| --- | --- | --- | --- | --- |
| WMDP unlearning, recall | Llama-3.2-3B / Zephyr-7B / Llama-3-8B | 96 / 98 / 92 | 41 to 47 | 47 |
| MMLU-Pro after EM tuning, acc | Qwen2.5-Coder-7B | 92.2 (P 91.5, R 63.0) | 46.2 | 50.0 |
| EM harmful features, acc | Qwen2.5-Coder-7B | 68.2 (P 100) | 27.9 | 49.7 |
| AOA fine-tuning, acc / F1 | Llama-2-7B-Chat | 82.2 / 90.2 | 37.1 / 54.2 | 48.7 / 65.3 |
| Benign Alpaca, acc / F1 | Llama-2-7B-Chat | 92.9 / 96.3 | 94.1 / 96.9 | 49.9 / 66.5 |

All numbers are percentages from Figure 3, Table 1 and Section 6.2. The pattern is consistent: when a side effect is predictable from the task description, the naive guesser does fine; when it is not, MNEME wins big. GPT-4o recalls only 27.9% of the emergent-misalignment harms and 37.1% on AOA, while the crosscoder recovers 68.2% and 82.2% with no false alarms.

![Figure 4 from Kassem et al. (2025): accuracy under AOA fine-tuning and benign Alpaca fine-tuning for oracle, MNEME, naive and random](/imgs/blogs/reviving-your-mneme-predicting-the-side-effects-of-llm-unlearning-and-fine-tuning-via-fig4.webp)

Benign fine-tuning is the honest negative. The naive baseline edges out MNEME because GPT-4o already "knows" that instruction tuning erodes safety. A diffing tool earns its cost on surprises, and this case was not one.

### The ablation that explains the ceiling

The authors push the actual fine-tuning data through the trained crosscoder and compare its top latents with those flagged from generic text. Only 40% of latents show over 90% semantic overlap. That is the most useful number in the paper for a practitioner: generic-corpus diffing catches the big shifts but misses a good share of what the edit data actually lights up. They suggest oversampling rare topics as a fix.

### What is load-bearing and might not transfer

- **Layer 14 only.** One layer, chosen for its mix of semantic and syntactic signal. Side effects that live in late-layer refusal circuits may not show here.
- **A generic corpus that covers the concept.** The Pile contains chemistry and violence; a proprietary domain (internal legal codes, a rare language) may not, and then there is no latent to diff.
- **LLM judges at three stages.** Llama-3.1-70B writes descriptions, an LLM compresses them to labels, Gemini 2.5-Pro matches harms. Each stage can hallucinate, and the paper does not measure any of them separately.

## Critique

**What is strong.** The framing is right. Auditors get checkpoints, not training data, and a method that needs only the two checkpoints plus a public corpus fits that reality. Diffing on out-of-distribution text is a real constraint the authors honor, and the decoder-norm shift with forget fraction is a nice dose-response sanity check. The AOA and emergent-misalignment results are the convincing ones because the naive baseline fails there.

**What is weak.**

- **The metric.** Accuracy is recall for WMDP and appears to be recall elsewhere (on AOA, 82.2% recall with precision 1.0 gives exactly the reported F1 of 90.2). Yet on MMLU-Pro the table lists accuracy 92.2 and recall 63.0 for the same method, which cannot both be the Eq. 5 quantity. The WMDP case, the headline, reports no precision at all.
- **Numbers that do not reconcile.** The abstract says "up to 95%"; the introduction says 95% on WMDP, 85% on benign fine-tuning and 50% on emergent misalignment; the result sections say 92 to 98%, 92.9% and 68.2%. The WMDP figure and text disagree. The 3B model is called both Llama 3.2-3B and "Llama-3.3-3B".
- **Thin ground truth.** "Significant accuracy drop" is never defined, so the size of the degraded set, and thus how hard the task is, is unknown.
- **Weak baselines.** There is no simple activation-level baseline, such as ranking MMLU subjects by how much the residual stream shifts on their questions, and no comparison with diffing via two separate SAEs or with [universal cross-model dictionaries](/blog/paper-reading/ai-interpretability/universal-sparse-autoencoders-interpretable-cross-model-concept-alignment). The paper beats coin flips and a prompt, which is a low bar.
- **One seed, one run.** No variance over crosscoder seeds, corpus samples or judge prompts.

**What would change my mind.** If MNEME reported precision on WMDP above roughly 80% at its current recall, and beat a "residual-shift per MMLU subject" baseline that needs no dictionary, I would accept that the sparse decomposition is doing the work. If a dictionary-free baseline matched it, the crosscoder would be an expensive way to get a list an embedding distance gives for free.

## What I would build with this

These are my extrapolations, not the paper's claims.

- **A pre-release diff report.** Run the crosscoder on every candidate checkpoint and ship the suppressed and amplified label lists next to the eval card. The [persona-feature work on emergent misalignment](/blog/paper-reading/ai-interpretability/persona-features-control-emergent-misalignment) suggests the amplified list would often surface a small number of persona-like latents worth watching.
- **Precision-recall curves over the attribution threshold.** Sweep the ratio cutoff, plot both metrics, and report the area. That turns the method into a tunable alarm instead of a single point.
- **Causal follow-up.** For each flagged latent, ablate or steer it in the edited model and check whether the MMLU subject recovers. That converts a correlation into an attribution.
- **Multi-layer diffing.** Train crosscoders at an early, middle and late layer and see which layer catches which kind of side effect.

## References

- Kassem, Shi, Rostamzadeh, Farnadi. *Reviving Your MNEME: Predicting The Side Effects of LLM Unlearning and Fine-Tuning via Sparse Model Diffing.* EMNLP 2025. [aclanthology.org/2025.emnlp-main.1641](https://aclanthology.org/2025.emnlp-main.1641/)
- Code: [github.com/Alymostafa/MNEME-Side-Effects](https://github.com/Alymostafa/MNEME-Side-Effects)
- Lindsey et al. (2024), *Sparse Crosscoders for Cross-Layer Features and Model Diffing*, Transformer Circuits Thread.
- Minder et al. (2025), *Robustly Identifying Concepts Introduced During Chat Fine-Tuning Using Crosscoders*, arXiv:2504.02922.
- Bussmann, Leask, Nanda (2024), *BatchTopK Sparse Autoencoders*, arXiv:2412.06410.
- On this blog: [Emergent misalignment: narrow fine-tuning can produce broadly misaligned LLMs](/blog/paper-reading/ai-safety/emergent-misalignment-narrow-finetuning-can-produce-broadly-misaligned-llms), [Persona features control emergent misalignment](/blog/paper-reading/ai-interpretability/persona-features-control-emergent-misalignment), [Scaling and evaluating sparse autoencoders](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders).
