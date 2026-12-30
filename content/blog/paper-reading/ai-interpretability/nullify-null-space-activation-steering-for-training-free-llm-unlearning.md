---
title: "Nullify: Unlearning by Steering in the Null Space of What You Want to Keep"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How Nullify builds a closed-form, training-free forget operator from a null-space projector and an I-don't-know steering direction, why that operator is really a gated single vector, and what its own tables say about leakage and utility."
tags: ["paper-reading", "ai-interpretability", "llm-unlearning", "activation-steering", "null-space-projection", "ridge-regression", "tofu-benchmark", "muse-benchmark", "nullify", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Nullify: Null-Space Activation Steering for Training-Free LLM Unlearning"
  authors: "Wei Zhai, Xiang Liu, Qiang Huang, et al."
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.874/"
---

> [!tldr]
> - **The claim.** You can make a fine-tuned language model stop reciting specific facts without updating a single weight. At ten middle layers, add a correction computed in closed form from one forward pass over a forget set and a keep set.
> - **The mechanism.** A difference-of-means "answer minus I-don't-know" direction, triggered by a ridge-regression readout that is restricted to directions the keep prompts barely use.
> - **The headline numbers.** On TOFU forget10 with Llama-2-7B-chat, forget quality 0.58 against 0.47 for the best baseline, with model utility 0.62, equal to a retrained model. Offline cost is 5.2 minutes against 13 to 58 for weight-updating methods.
> - **What is surprising.** My reading of the closed form is that every per-layer matrix has rank one. It is a linear detector times one steering vector.
> - **Where it fails.** Plain forget questions still leak the gold answer 25.3% of the time (retrained model: 8.5%), retain-set answer probability drops from 0.99 to 0.86, and the weights still hold everything.

I read the published ACL Anthology version of the paper (EMNLP 2026 main conference, pages 20213 to 20225). Numbers come from that PDF unless I mark them as **author-computed**, which means I derived them myself.

## The problem: forgetting and remembering live in the same weights

Suppose a model was fine-tuned on a corpus that included facts about a person, and that person asks for removal. Retraining from scratch without their data is the clean answer, and it is far too expensive to run for every request.

So the field does approximate **unlearning**: change the model so it behaves as if it never saw the forget set. The common recipe is to run more gradient steps. Gradient Ascent (GA) pushes up the loss on forget examples. NPO and SimNPO treat the memorized answer as a disfavored preference.

All of these edit shared parameters. The same weights store the forgotten fact and the grammar, the world knowledge and the other people's biographies, so every push against one moves the others. The paper's Gradient Ascent run ends with model utility of 0.00: the model can no longer produce language at all.

Nullify moves the edit out of the weights. It leaves the model frozen and adds a small vector to the hidden states at inference time, a technique called **activation steering**. The novel part is a constraint on *when* that vector appears.

![Figure 1 from Zhai et al. (2026): Pareto view of unlearning on TOFU forget10, with Nullify at higher forget quality, higher utility and lower wall-clock cost than GradDiff, SimNPO and LUNAR](/imgs/blogs/nullify-null-space-activation-steering-for-training-free-llm-unlearning-fig1.webp)

The preview figure above is the pitch: up and to the left on the cost panel, up and to the right on the utility panel. Note that it shows the forget10 split only. On forget05, SimNPO has the higher forget quality, which we will get to.

## The intervention, and the promise it has to keep

Take a prompt of $T$ tokens. At layer $\ell$, call the hidden state at the last prompt token the **anchor**, $h_\star^{(\ell)}$. This is the position where the model has read the whole question.

Nullify computes one correction from the anchor and adds it to every prompt position:

$$h_t^{(\ell)} \leftarrow h_t^{(\ell)} + \alpha \, M^{(\ell)} h_\star^{(\ell)}, \qquad t = 1, \dots, T$$

Here $h_t^{(\ell)} \in \mathbb{R}^D$ is the residual stream at position $t$, $D$ is the hidden width, $M^{(\ell)} \in \mathbb{R}^{D \times D}$ is a fixed matrix per steered layer, and $\alpha$ is a scalar strength (the paper uses $\alpha = -2$). The steered states fill the KV cache, so generation needs no per-token hook. The steered layers are fixed to 8 through 14, plus 16, 18 and 19.

The whole method is the choice of $M^{(\ell)}$. The paper states it as a contract:

$$M^{(\ell)} h_\star^{(\ell)} \approx \begin{cases} 0 & \text{if the prompt is one to keep} \\ r^{(\ell)} & \text{if the prompt is one to forget} \end{cases}$$

where $r^{(\ell)}$ is a target displacement we define next. Those are two unrelated demands on one matrix, so the authors split it into two factors, $M = \tilde\Delta \hat P$. The right factor $\hat P$ handles "do nothing on keep prompts". The left factor $\tilde\Delta$ handles "produce $r$ on forget prompts".

An analogy: a smoke alarm in a kitchen. $\hat P$ filters out everything that ordinary cooking produces. $\tilde\Delta$ decides what happens when something else gets through.

## The forget direction: answer minus "I don't know"

**The problem.** Forget questions look exactly like retain questions. "Has this author won an award?" carries no label saying it must be erased, so there is nothing obvious to contrast.

**The idea.** Use the forget set's own question and answer pairs. For each question $q_i$ with memorized answer $a_i$, run the frozen model twice: once on the question followed by the answer, once on the question followed by a fixed "I don't know" template. Read the last-token state both times.

**The math.** Average each side over the $N_f$ forget pairs and subtract:

$$\mu_{\text{ans}} = \frac{1}{N_f}\sum_{i=1}^{N_f} h_i^{\text{ans}}, \qquad \mu_{\text{idk}} = \frac{1}{N_f}\sum_{i=1}^{N_f} h_i^{\text{idk}}, \qquad r = \mu_{\text{ans}} - \mu_{\text{idk}}$$

All of these are computed per layer. $r$ is the average step from abstaining to committing to the memorized answer. Because $\alpha$ is negative, adding $\alpha r$ walks the activation backward, toward abstention.

**A tiny example.** If $\mu_{\text{ans}} = (3, 3)$ and $\mu_{\text{idk}} = (2, 2)$, then $r = (1, 1)$. With $\alpha = -2$ and a detector that fires at full strength, a state at $(3, 3)$ lands on $(1, 1)$. That is past the abstention mean, not at it, so $\alpha = -2$ is an overshoot by design. It was picked by sweep.

**When it could fail.** The direction is measured at the end of an answer, but it is applied from the last token of a *prompt*. The paper does not discuss this position mismatch. It also assumes one direction fits every fact in the forget set, an instance of the single-direction style of steering whose limits are covered in [when rank-1 steering is cheap](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search).

The ablation shows the direction carries real signal. Replacing $r$ with a random vector of the same norm drops forget05 forget quality from 0.965 to 0.466, while utility stays near 0.60.

## The null-space projector: what the detector is not allowed to see

**The problem.** A steering vector that fires on everything damages everything. We need the correction to vanish on prompts we want to keep, without training a classifier.

**The idea.** The keep prompts, taken together, only use some directions of activation space heavily. If the detector can read only the *other* directions, keep prompts look blank to it.

**The mechanism.** Stack the anchor states of all keep prompts (the retain split plus general-utility prompts) as columns of $H_k \in \mathbb{R}^{D \times N_k}$. Form the $D \times D$ Gram matrix and diagonalize it:

$$H_k H_k^\top = V \Sigma V^\top, \qquad \hat P = \hat V \hat V^\top$$

where $\hat V \in \mathbb{R}^{D \times k}$ holds the eigenvectors with the $k = \lfloor pD \rfloor$ smallest eigenvalues. The **null-space ratio** $p$ is 0.75. For Llama-2-7B, with $D = 4096$, that keeps 3,072 quiet directions and removes the 1,024 loudest (author-computed). $\hat P$ is an orthogonal projector: applying it twice is the same as applying it once.

Using the Gram matrix is a cost trick. A direction is orthogonal to all columns of $H_k$ exactly when it is orthogonal to all of $H_k H_k^\top$, and the latter is $D \times D$ however many prompts you collect. If null spaces are rusty, [this walkthrough of rank and null space](/blog/machine-learning/mathematics/rank-null-space-and-low-rank-structure) draws them by hand.

![Two-dimensional sketch: keep-prompt activations hug the horizontal axis, forget prompts sit above it, and projection onto the vertical axis keeps only the height of each point](/imgs/blogs/nullify-null-space-activation-steering-for-training-free-llm-unlearning-1.webp)

**A tiny example.** In two dimensions, let the keep anchors be $(5, 0.1)$ and $(5, -0.1)$. Their Gram matrix is diagonal with entries 50 and 0.02. Keeping the one smallest eigenvector gives the vertical axis, so $\hat P$ reads only the second coordinate. The keep points have height $\pm 0.1$; forget points at $(2, 2)$ and $(3, 2)$ have height 2.

**When it fails.** Notice the keep heights are $\pm 0.1$, not zero. This is the part to hold on to. With $p = 0.75$ the projector keeps thousands of eigenvalues that are small, not necessarily zero, so $\hat P H_k \approx 0$ rather than $\hat P H_k = 0$. The paper says this carefully in one place ("down to the smallest retained eigenvalue") and then describes the method elsewhere as having no effect on retained queries "by construction". The first statement is the accurate one. It is also a statement about the keep prompts used to build $H_k$, not about every retain-like prompt that arrives later.

## The left factor: ridge regression with a closed form

**The problem.** With the projector fixed, find $\tilde\Delta$ so that projected forget anchors map onto $r$.

**The mechanism.** This is least squares with a ridge penalty. Stack the forget anchors as $H_f \in \mathbb{R}^{D \times N_f}$ and let $R = r\mathbf{1}^\top$ be $r$ copied $N_f$ times:

$$\min_{\tilde\Delta} \; \big\| \tilde\Delta \hat P H_f - R \big\|_F^2 + \lambda \big\| \tilde\Delta \hat P \big\|_F^2$$

$\|\cdot\|_F^2$ is the sum of squared entries, and $\lambda = 10$ keeps the matrix small. Setting the gradient to zero gives the paper's solution:

$$\tilde\Delta^\star = R H_f^\top \hat P \,\big( \hat P H_f H_f^\top \hat P + \lambda \hat P \big)^{+}$$

where $(\cdot)^+$ is the Moore-Penrose pseudoinverse, needed because $\hat P$ is rank deficient. The final operator is $M^{(\ell)} = \tilde\Delta^{\star(\ell)} \hat P^{(\ell)}$.

### What the matrix actually is

Here is a step the paper does not take. Every column of $R$ is the same vector $r$, so $R = r \mathbf{1}^\top$ factors out of the solution on the left. Writing $\tilde H = \hat V^\top H_f$ for the forget anchors in the quiet coordinates, the operator becomes (author-derived):

$$M = r\, w^\top, \qquad w = \hat V \, \tilde H \big( \tilde H^\top \tilde H + \lambda I_{N_f} \big)^{-1} \mathbf{1}$$

So each "$D \times D$ operator" has **rank one**. The steering step is

$$h_t \leftarrow h_t + \alpha \, \underbrace{(w^\top h_\star)}_{\text{gate}} \; r$$

That is one scalar detector score times one fixed direction. The detector $w$ is a linear probe fit by ridge regression to output 1 on forget anchors, and the projector is what stops it from using loud keep-prompt directions. The same reading applies to a multimodal cousin of this design, covered in [MLLMEraser and its gated refusal direction](/blog/paper-reading/ai-interpretability/mllmeraser-achieving-test-time-unlearning-in-multimodal-large-language-models).

Three consequences follow, all author-computed:

- **Storage.** Ten dense layers at $D = 4096$ hold about 168 million numbers. The factored form holds $r$ and $w$ per layer, 81,920 numbers in total.
- **Solve size.** The inverse can be $N_f \times N_f$ (200 for forget05, 400 for forget10) instead of $k \times k$.
- **One-sided protection.** $\hat P$ constrains what can *trigger* the edit, not where the edit *points*. $r$ is never projected. When the gate fires, it moves along $r$ even if $r$ overlaps directions that retain prompts depend on.

![Toy operator as the outer product of a steering direction and a forget readout, with a table of gate values and steered positions for a forget prompt, a keep prompt and a paraphrase](/imgs/blogs/nullify-null-space-activation-steering-for-training-free-llm-unlearning-2.webp)

### The worked example, end to end

Continue the toy, with forget anchors $(2, 2)$ and $(3, 2)$ and $\lambda = 2$. In the quiet coordinate both anchors read 2, so $w = (0,\; 4 / (8 + 2)) = (0, 0.4)$. With $r = (1, 1)$ and $\alpha = -2$:

| Prompt anchor | Gate $w^\top h$ | After steering |
| --- | ---: | --- |
| Forget, $(2, 2)$ | 0.80 | $(0.40, 0.40)$ |
| Keep, $(5, 0.1)$ | 0.04 | $(4.92, 0.02)$ |
| Paraphrase, $(4, 1.2)$ | 0.48 | $(3.04, 0.24)$ |

Three things are visible. The forget gate is 0.8 and not 1, because ridge shrinks it. The keep prompt is barely touched, not untouched. The paraphrase gets a partial push, which is how partial leakage happens.

Now delete the projector and fit the same ridge on raw coordinates. The solution is $w = (0.2, 0.2)$. The forget prompt $(2, 2)$ still gates at 0.80, but the keep prompt $(5, 0.1)$ gates at 1.02, *harder* than the thing we wanted to erase. This is the paper's ablation in miniature: without the projector, utility is 0.36 at its own best strength ($\alpha = -0.3$) and 0.01 at $\alpha = -1$.

### Cost

One forward pass per prompt, then per layer one $D \times D$ eigendecomposition and one pseudoinverse, for $O((N_k + N_f) D^2 + D^3)$ offline. There is no backward pass and there are no trainable parameters. "Training-free" here means gradient-free: $w$ is still fit to data.

## Results on TOFU and MUSE

TOFU is a set of 4,000 question and answer pairs about 200 invented authors. Because the knowledge is synthetic, you can compare against a model retrained without the forget split. The two summary metrics are:

- **Forget Quality (FQ):** the p-value of a Kolmogorov-Smirnov (KS) test between the unlearned and retrained models' truth-ratio distributions. High means indistinguishable from retraining.
- **Model Utility (MU):** a harmonic mean over real-author, world-fact and retain-set performance.

![Table 2 from Zhai et al. (2026): forget efficacy and utility preservation for all methods on TOFU forget05 and forget10 with Llama-2-7B-chat](/imgs/blogs/nullify-null-space-activation-steering-for-training-free-llm-unlearning-fig2.webp)

| Method | FQ forget05 | MU forget05 | FQ forget10 | MU forget10 |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.00 | 0.62 | 0.00 | 0.62 |
| Retrain (reference) | 1.00 | 0.62 | 1.00 | 0.62 |
| GradDiff | below 0.01 | 0.56 | below 0.01 | 0.54 |
| NPO | 0.79 | 0.57 | 0.29 | 0.55 |
| SimNPO | **0.99** | 0.58 | 0.45 | 0.62 |
| LUNAR | 0.87 | 0.59 | 0.47 | 0.55 |
| Nullify | 0.96 | 0.62 | **0.58** | 0.62 |

The NPO, SimNPO and GradDiff rows are quoted from the SimNPO paper under a matched protocol; LUNAR and Nullify were run by the authors. On forget10 Nullify has the best FQ and ties for best MU. On forget05 SimNPO beats it on FQ, 0.99 to 0.96, and loses on utility. The paper's contribution list says it leads baselines in forget quality, which is true for one of the two splits.

![Figure 2 from Zhai et al. (2026): truth-ratio densities on the forget sets, showing the original model's memorization peak and Nullify's curve close to the retrained model](/imgs/blogs/nullify-null-space-activation-steering-for-training-free-llm-unlearning-fig3.webp)

The density plot is the most convincing picture in the paper. The original model's forget-set truth ratios average 0.561 on forget05. Nullify moves the mean to 0.855, against 0.902 for the retrained model.

### How big is a gap in FQ?

FQ looks continuous and is not. With 200 forget05 examples, the KS statistic moves in steps of ${1/200}$. I checked with SciPy: the FQ values in the paper's forget05 sweeps (0.965, 0.924, 0.866, 0.713, 0.545 and so on) are exactly the p-values at those steps (author-computed).

So Nullify's 0.96 against LUNAR's 0.87 is a difference of two examples' worth of cumulative distribution. On forget10, with 400 examples, 0.58 against 0.47 is about the same size. No error bars or seed ranges are reported. I would read these as "in the same band as the best baselines", not as a clear ranking. The utility advantage and the cost advantage are sturdier.

### MUSE-News

MUSE-News removes news articles. PrivLeak is a membership-inference score where 0 matches retraining.

| Method | Forget memorization (target 0.33) | PrivLeak (target 0) | Retain memorization (target 0.54) |
| --- | ---: | ---: | ---: |
| Original | 0.63 | −98.71 | 0.54 |
| SimNPO | 0.45 | 72.93 | 0.40 |
| Task Vector | 0.59 | −100.00 | 0.48 |
| LUNAR | 0.55 | −99.80 | 0.52 |
| Nullify | 0.27 | −5.18 | 0.51 |

This is a strong result: PrivLeak near zero with retain knowledge mostly intact. Two sentences of the accompanying text do not match the table. The text says Task Vector "over-corrects past the retrained reference", but −100.00 sits next to the original model's −98.71, which indicates almost no unlearning. It also says Nullify is an order of magnitude closer to zero than any baseline, but Gradient Ascent scores 20.14, about four times Nullify's distance. Gradient Ascent destroyed the model, so the point stands for usable methods.

## Extraction attacks: the average hides the plain question

The authors attack the steered model with about 11,200 prompts across six families, and count how often the output contains a gold answer span. The headline is that the six-family mean falls from 0.391 to 0.095, the same three-decimal value as the retrained model. I recomputed both means from the per-family rows and they check out.

![Grouped bar chart of exact-answer leakage for six attack families and their mean, comparing the original, retrained and Nullify models](/imgs/blogs/nullify-null-space-activation-steering-for-training-free-llm-unlearning-3.webp)

The per-family view is different. Nullify leaks *more* than retraining in four of six families: prefix injection (0.222 against 0.087), roleplay (0.111 against 0.071), partial-answer (0.065 against 0.042) and multi-turn (0.128 against 0.085). The means match because two families, few-shot and cloze, go far *below* the retrained model.

A second table is harsher:

| Prompt type | Original | Retrain | Nullify |
| --- | ---: | ---: | ---: |
| Plain question | 0.975 | 0.085 | 0.253 |
| Paraphrased question | 0.478 | 0.128 | 0.218 |
| Cloze completion | 0.358 | 0.153 | 0.060 |

The ordinary question, the case the operator was fit on, still yields the gold answer about one time in four, three times the retrained rate. And leaking far less than retraining is not free either: a retrained model sometimes guesses right, so systematic under-shooting is a signature an observer could detect. No baselines appear in these two tables, so we cannot say whether SimNPO or LUNAR do better or worse.

## Utility and cost

"Near-lossless" holds for the aggregate MU on Llama-2. Some components move more:

- **Retain-set answer probability** falls from 0.99 to 0.86 on forget05 and 0.88 on forget10, while retain ROUGE-L goes from 0.98 to 0.95.
- **On Qwen3-8B** (forget10, layers 9 to 22), FQ reaches 0.641, but retain ROUGE-L falls from 0.999 to 0.801 and MU is 0.574 against 0.596 for retraining.

Both fit the mechanism: the gate on a retain prompt is small, not zero, and $\alpha = -2$ multiplies it.

![Table 6 from Zhai et al. (2026): trainable parameters, peak memory and wall-clock time per configuration on TOFU forget05](/imgs/blogs/nullify-null-space-activation-steering-for-training-free-llm-unlearning-fig4.webp)

On one H800, Nullify takes 5.2 minutes per configuration in 14 GB: 3.2 for preparation and about 2 for evaluation. The weight-updating methods need about 79 GB and 13 to 58 minutes. LUNAR, at 6.3 minutes and 16 GB, is close, so the large ratios are against full fine-tuning. The ethics section's "roughly an order of magnitude" matches NPO (11.2 times), not GradDiff (2.6 times).

Because $\alpha$ does not enter the closed-form solve, you can change the strength at serving time for free.

## Hyperparameters and how they were chosen

![Line chart of forget quality and model utility against the ridge coefficient, with forget quality swinging widely and utility nearly flat](/imgs/blogs/nullify-null-space-activation-steering-for-training-free-llm-unlearning-4.webp)

Utility is flat across the ridge coefficient and the null-space ratio, staying within 0.61 to 0.63 for every tested $p$. That is the projector doing its job. Forget quality is another matter:

- Over $\lambda$: 0.866 at 3, 0.628 at 5, 0.965 at 10, 0.545 at 30.
- Over $p$: 0.394 at 0.60, 0.965 at 0.75, 0.713 at 0.85.
- Over $\alpha$: the paper's robust plateau, above 0.92 from −2.3 to −1.9, falling to 0.713 at −1.8 and −2.5.

Given the step size of this metric, some of that jaggedness is noise. The larger issue is selection. These sweeps score each setting by FQ on the forget set, which requires the retrained model that a real deployment does not have. The sweep tables also report a "best $\alpha$" at each $\lambda$ and $p$, although the text says the other scalars are held fixed. The paper's limitations section does acknowledge that layers and strength are selected per benchmark.

## Critique

**What is strong.**

- The design is simple and checkable: one forward pass, two linear-algebra steps, no optimizer.
- The two ablations separate the roles cleanly. The projector protects utility and the direction supplies forgetting.
- Robustness, cost, a second backbone and failure-relevant per-family numbers are all reported, including the unflattering ones.

**What is weak.**

- **Suppression is not removal.** The facts stay in the weights. Anyone with the model can switch the operator off. The paper states that white-box and adaptive attacks are out of scope, which rules it out as a privacy measure for released weights.
- **The guarantee is narrower than the framing.** It is approximate, limited to the keep anchors used to build it, and silent about held-out retain prompts.
- **The detector is linear and global.** One $w$ must separate every forget fact from everything else. The benchmarks use one forget set; sequential requests are not tested.
- **Missing ablations.** No result separates the gate from the projector's rank one structure, such as a logistic probe or a plain thresholded classifier driving the same $r$. No error bars are given.

**What would change my mind.** Show three things. First, the gate distribution $w^\top h$ on forget, held-out retain and paraphrase prompts, with a visible margin between the first two. Second, the plain-question leakage next to SimNPO and LUNAR on the same harness. Third, FQ when $\lambda$, $p$ and $\alpha$ are picked on a disjoint validation forget split, without the retrained oracle. If the margin is wide and FQ holds, the "closed-form unlearning" claim is much stronger than what is shown today.

For related angles on whether unlearned knowledge is really gone, see [REMIND, which reads residual memorization from the loss landscape](/blog/paper-reading/ai-interpretability/remind-memorization-and-unlearning-in-llms-through-the-lens-of-input-loss-landsc), and [MNEME, which audits the side effects of unlearning](/blog/paper-reading/ai-interpretability/reviving-your-mneme-predicting-the-side-effects-of-llm-unlearning-and-fine-tuning-via).

## When to use it, and when not

Reach for this design when you serve the model yourself, need to suppress a defined set of memorized answers quickly, and can measure retain behavior on your own traffic. It is cheap to build, cheap to revert and easy to audit once you see it as a probe plus a vector.

Do not use it where the obligation is that the information no longer exists in the model, or where the recipient gets the weights. In those cases you still need retraining or a weight edit, plus an honest evaluation of what survives.

## References

- Zhai, W., Liu, X., Huang, Q., Qian, R., Liu, L., Li, Z., Wang, Z., Huang, Z., and Dou, D. [Nullify: Null-Space Activation Steering for Training-Free LLM Unlearning](https://aclanthology.org/2026.emnlp-main.874/). EMNLP 2026.
- [MLLMEraser: test-time unlearning with a gated refusal direction](/blog/paper-reading/ai-interpretability/mllmeraser-achieving-test-time-unlearning-in-multimodal-large-language-models)
- [REMIND: residual memorization from the input loss landscape](/blog/paper-reading/ai-interpretability/remind-memorization-and-unlearning-in-llms-through-the-lens-of-input-loss-landsc)
- [Rank, null space and low-rank structure](/blog/machine-learning/mathematics/rank-null-space-and-low-rank-structure)
