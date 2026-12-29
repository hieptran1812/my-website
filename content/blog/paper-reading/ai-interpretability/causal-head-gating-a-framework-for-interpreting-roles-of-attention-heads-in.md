---
title: "Causal Head Gating: learning which attention heads help, hurt, or do nothing"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "A NeurIPS 2025 method that fits one dial per attention head from next-token prediction, then sorts heads into facilitating, interfering and irrelevant. What it shows about redundant circuits, and where its own numbers need care."
tags: ["paper-reading", "ai-interpretability", "mechanistic-interpretability", "attention-heads", "causal-head-gating", "circuit-discovery", "ablation", "causal-mediation-analysis", "neurips-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Causal Head Gating: A Framework for Interpreting Roles of Attention Heads in Transformers"
  authors: "Andrew J. Nam, Henry C. Conklin, Yukang Yang, Thomas L. Griffiths, Jonathan D. Cohen, Sarah-Jane Leslie"
  venue: "NeurIPS 2025"
  url: "https://arxiv.org/abs/2505.13737"
---

> [!tldr]
> - **Claim.** Freeze a language model, put a number between 0 and 1 on every attention head, and learn those numbers with the ordinary next-token loss. Fit them twice, once nudged up and once nudged down, and the gap tells you whether each head helps, hurts, or does not matter.
> - **Why it matters.** No labels, no prompt templates, no hypothesis about what a head does. The cost is one parameter per head.
> - **Most surprising result.** Across random seeds, very few heads keep the same role on easy tasks. In syntax, 0.7% of heads in Llama 3.2 3B Instruct are facilitating in every seed, but 72.8% are facilitating in at least one.
> - **Where to be careful.** The score definitions disagree between the text and Table 1, the contrastive objective's sign disagrees between the main text and the appendix, and the headline separability result holds for only some tasks.

This post reads the arXiv version 2 of the paper (dated 23 October 2025), which carries the NeurIPS 2025 footer. Numbers come from that PDF. Where I compute something myself, I label it author-computed.

## 1. The problem: which heads does a task actually need?

A transformer splits attention into many parallel **heads** in every layer. Each head reads the sequence, decides which earlier tokens to look at, and writes a vector back into the stream. A modern model has hundreds of them.

Interpretability researchers would like to know which heads a given task depends on. The paper names two popular routes and a shared limit of both.

| Approach | What it gives you | What it needs |
| --- | --- | --- |
| Probing or sparse autoencoders | What information is present | Labels or post hoc naming, and the finding is correlational |
| Causal mediation analysis | Whether a head carries a specific behaviour | Hand-built prompt pairs and a hypothesis |
| Causal head gating (this paper) | Which heads help or hurt a whole task | Only a dataset of prompts and target text |

Causal mediation is precise, but it does not scale to messy tasks. Two problems from the MATH dataset rarely share one template, and a chain-of-thought answer unfolds over many tokens. The authors want a first pass that works on any dataset where you can score the next token.

The analogy is a mixing desk: you can move each fader and hear whether the song improves without knowing what each channel was recorded for.

## 2. Gates: one dial per head

### The mechanism

For a model with $L$ layers and $H$ heads per layer, CHG defines a **gating matrix** $G \in [0,1]^{L \times H}$. The entry $G_{\ell,h}$ multiplies the output of head $h$ in layer $\ell$. The multiplication happens after attention has been applied and before the heads are concatenated and projected.

$$
A_{\ell,h} = \mathrm{softmax}\!\left(\frac{X W_Q^{\ell,h}\,(X W_K^{\ell,h})^{\top}}{\sqrt{d_k}}\right), \quad V_{\ell,h} = X W_V^{\ell,h}, \quad Z_{\ell,h} = G_{\ell,h}\cdot (A_{\ell,h} V_{\ell,h})
$$

The symbols are:

- $X$ is the input to the layer, one row per token, with width $d_{\text{model}}$.
- $W_Q, W_K, W_V$ are the head's learned query, key and value projections, each mapping to width $d_k$.
- $A_{\ell,h}$ is the attention pattern, a table of how much each token looks at each earlier token.
- $V_{\ell,h}$ is what each token offers to be read.
- $Z_{\ell,h}$ is the head's output after the gate.

The layer then concatenates the gated outputs and multiplies by the output projection $W_\ell^O$. A gate of 1 leaves the head alone. A gate of 0 removes it. Anything between scales its contribution down.

![Figure 1 from Nam et al. (2025): a gate on each head, three example gate trajectories during fitting, and the fitted gate values for all heads](/imgs/blogs/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in-fig1.webp)

Panel (a) shows the gates just below the output projection. Panels (b) and (c) return once we have two fits to compare.

### A tiny worked case

Take one layer with three heads that each cast a signed vote for the correct next token. The numbers here are invented for illustration. Head A adds 3, head B subtracts 2, and head C adds nothing.

![Toy numbers: without gates the three heads sum to a vote of plus 1, and with learned gates the harmful head is switched off and the sum rises to plus 3](/imgs/blogs/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in-1.webp)

With all gates at 1, the vote is $3 - 2 + 0 = 1$. The loss would like it larger, so gradient descent pushes head A's gate up and head B's gate down. The vote becomes $3$.

Head C is the awkward one. Changing its gate changes nothing, so the loss gives it no gradient at all. A gate that ends near 1 could mean "this head is essential" or "nobody ever touched it". The next section exists to tell those two apart.

### What is frozen, what is learned

The model's own weights never change. Only $G$ is optimised, so a model with a few hundred to about a thousand heads has that many free numbers. For reference, going by the public model configurations rather than the paper, Llama 3.2 1B has 16 layers of 32 heads (512), Llama 3.2 3B has 28 layers of 24 heads (672), and Llama 3.1 8B has 32 layers of 32 heads (1024).

The base objective is the negative log-likelihood of the target text:

$$
\mathcal{L}(G; \mathcal{M}_\theta, \mathcal{D}, \lambda) = -\sum_{(x,y)\in\mathcal{D}} \log P\big(y \mid x;\, \mathcal{M}_\theta, G\big) \;-\; \lambda \sum_{\ell,h} \sigma^{-1}(G_{\ell,h})
$$

Here $\mathcal{M}_\theta$ is the frozen model, $\mathcal{D}$ is the task dataset, $x$ is a prompt, $y$ is its target text, $\lambda$ sets the direction of the nudge, and $\sigma^{-1}$ is the clipped inverse sigmoid. 

## 3. Two opposing nudges: G plus and G minus

### The problem and the trick

A single fit cannot separate "needed" from "ignored". The authors therefore fit the gates twice, under two opposite pressures, from the same starting point.

- **$G^+$** uses $\lambda > 0$, which pushes gates toward 1. A head stays low only if the loss actively wants it suppressed.
- **$G^-$** uses $\lambda < 0$, which pushes gates toward 0. A head stays high only if the loss actively wants it kept.

The second term is what the paper calls an L1 regulariser. Strictly it is a signed sum of inverse sigmoids, not a sum of absolute values. The inverse sigmoid of $g$ is $\ln\big(g/(1-g)\big)$, which is zero at $g = 0.5$ and grows without bound near 0 and 1, so it is clipped.

The effect is a small but steady push. A head that the loss does not care about drifts all the way to one end. A head that the loss does care about resists.

### The numbers behind the nudge

The appendix gives the recipe. First, fit with $\lambda = 0$ for 500 gradient updates, batch size 64, starting from gates drawn uniformly between 0 and 1, with Adam at a learning rate decaying from 0.1 to 0.01. Then fit $G^+$ and $G^-$ from that result with $\lambda = \pm 0.1$ for 500 more updates each, learning rate decaying from 0.5 to 0.1, clipping the regulariser at $\pm 4$.

Author-computed: the inverse sigmoid reaches 4 at a gate of about 0.982 and reaches minus 4 at about 0.018. So the term stops mattering once a gate is within roughly 0.02 of either end.

Sharing the $\lambda = 0$ start matters. Without it, two fits could land in different solutions for reasons unrelated to the nudge. In Figure 1(b), the three trajectories run together until update 500 and then split: the facilitating head stays near 1, the interfering head stays near 0, and the irrelevant head forks to 1 in one fit and 0 in the other.

### A worked split

Run the toy heads through both fits.

| Head | $G^+$ | $G^-$ | What happened |
| --- | --- | --- | --- |
| A (votes plus 3) | about 1 | about 1 | The loss holds it up against the downward nudge |
| B (votes minus 2) | about 0 | about 0 | The loss holds it down against the upward nudge |
| C (votes 0) | about 1 | about 0 | The loss is silent, so the nudge decides |

The gap between the two fits is the signal. When both agree, the data decided. When they disagree, the regulariser decided.

## 4. A three-way taxonomy

### The scores

The paper turns the two matrices into three continuous scores per head. This table follows the paper's Table 1.

| Role | Pattern | Score | Removing the head |
| --- | --- | --- | --- |
| Facilitating | $G^+$ high, $G^-$ high | $G^-$ | hurts the task |
| Interfering | $G^+$ low, $G^-$ low | $1 - G^+$ | helps the task |
| Irrelevant | $G^+$ high, $G^-$ low | $G^+ \times (1 - G^-)$ | changes nothing |

In display form:

$$
F = G^-, \qquad N = 1 - G^+, \qquad R = G^+ \odot (1 - G^-)
$$

where $\odot$ is element-wise multiplication. Here $F$ is facilitation, $N$ is interference and $R$ is irrelevance.

A worked head: $G^+ = 0.98$ and $G^- = 0.03$ gives $F = 0.03$, $N = 0.02$ and $R = 0.98 \times 0.97 \approx 0.95$. That head is irrelevant.

### Two things to watch in these definitions

First, the running text of Section 3.3 says irrelevance is measured by $G^- \odot (1 - G^+)$. That disagrees with Table 1. The text version is large only when $G^-$ is high and $G^+$ is low, which is the opposite of what an ignored head looks like. The Table 1 form is clearly the intended one.

Second, the scores are not a probability split. Author-computed, adding the three Table 1 scores gives

$$
F + N + R = 1 + G^- (1 - G^+)
$$

The excess term is exactly the expression the running text wrongly calls irrelevance. It measures the contradictory case: a head kept under downward pressure yet removed under upward pressure. The authors acknowledge in the discussion that a head can, rarely, receive low $G^+$ and high $G^-$ within one run.

A head with $G^+ = 0.1$ and $G^- = 0.9$ therefore scores 0.9 on facilitation and 0.9 on interference at once. The taxonomy has no box for it, and the paper does not report how many such heads appear.

## 5. Does the score predict what ablation does?

A score is useful only if it forecasts an intervention. The authors sort heads by each score, then take the $G^+$ mask and flip heads to 0 or 1 one at a time in that order. They track the change in log-probability of the target text for up to 50 heads.

![Figure 2 from Nam et al. (2025): change in target log-probability as heads are ablated in order of each score, across four models and three task families](/imgs/blogs/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in-fig2.webp)

The pattern matches the taxonomy in all twelve panels. Removing facilitating heads (green) drives the log-probability down. Removing irrelevant heads (blue) stays close to flat. Removing interfering heads (red) raises it, until the supply of interfering heads runs out.

The models are Llama 3.1 8B (base), Llama 3.2 3B, 3B Instruct and 1B. The tasks are math (OpenMathInstruct-2, 50,000 training problems), syntax (BIG-Bench tasks tagged syntax) and common sense (CommonsenseQA), each with 10 seeds.

Read the vertical axes with care. Math goes down to roughly minus 150 while syntax and common sense stay near minus 3. My reading is that this is a sum over long chain-of-thought targets, so rows are not comparable in magnitude.

The paper says it uses $G^+$ as the baseline because it retains more heads. It does not plot a random ordering, so the figure shows that the three scores separate from each other, not how much better they are than chance. The irrelevant curve plays part of that role.

## 6. What the scores reveal across models and tasks

### Consistency across models, contrast across tasks

![Figure 3 from Nam et al. (2025): distributions of the three scores per model and task, and layer by head maps of facilitation in green and interference in red](/imgs/blogs/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in-fig3.webp)

In panel (a), the three curves look almost the same across the four models within a row. The paper reports 54 model pairs with Pearson correlations of at least 94.92% and 99.2% on average.

Across rows the picture changes. For syntax and common sense, 63.0% and 64.6% of heads have irrelevance of at least 0.5, and only 25.6% and 27.4% have facilitation of at least 0.5. For math, 52.6% are facilitating and 39.0% irrelevant.

The paper reads this as compact circuits for simple tasks and a broad one for math. It also means "sparse" in the abstract applies much better to syntax than to math, where more than half the heads facilitate.

Two small cautions on this section. The paper does not say how it correlates head scores between models whose head counts differ, so I read the 99.2% as agreement between score distributions, not head-by-head matching. Also, the Figure 3 caption describes proportions of heads *below* a threshold, while the plotted axis is labelled proportion *at or above* the score.

### One seed is not the circuit

This is the part I find most useful. The authors compare two ways of pooling the 10 seeds. **Always** counts a head only if it clears 0.5 in every seed. **Any** counts it if it clears 0.5 in at least one.

![A toy illustration: three fits keep different sets of heads, so only one head is kept in every fit while seven of eight are kept in at least one](/imgs/blogs/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in-2.webp)

The toy above shows how this can happen. If a model has several interchangeable ways to solve a task, each fit keeps one of them. Intersecting the fits leaves almost nothing, and taking their union covers nearly everything.

The real numbers are just as stark. In the paper's Table 2, the share of heads scoring at least 0.5 for facilitation looks like this (always / any).

| Task | 1B | 3B | 3B Instruct | 8B |
| --- | --- | --- | --- | --- |
| Syntax | 1.2 / 72.1 | 1.5 / 67.9 | 0.7 / 72.8 | 1.4 / 68.5 |
| Common sense | 3.9 / 56.6 | 4.5 / 75.4 | 3.0 / 68.2 | 18.7 / 60.3 |
| Math | 38.3 / 81.1 | 24.6 / 75.1 | 18.3 / 74.4 | 25.3 / 75.0 |

![Percent of heads scored as facilitating in Llama 3.2 3B Instruct, comparing heads that qualify in every seed with heads that qualify in any seed](/imgs/blogs/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in-3.webp)

Here is a consequence the paper does not spell out. Author-computed with inclusion and exclusion: for syntax in 3B Instruct, 72.8% facilitate in some seed and 56.1% interfere in some seed, so at least 28.9% of heads do both, in different seeds. For math the same bound is 21.6%.

So a head is not simply "a helpful head" or "a harmful head". Its role depends on which other heads that particular fit kept. The authors call this low modularity, and across all tasks they report that 84.0% of heads are facilitating or interfering in at least one seed.

Note that "any" is a maximum over seeds, so it can only grow as you add seeds, and "always" can only shrink. The two numbers bracket the truth. They are not a stable estimate of circuit size.

This echoes work on [circuit completeness with AND, OR and adder gates](/blog/paper-reading/ai-interpretability/rethinking-circuit-completeness-in-language-models-and-or-and-adder-gates), where OR-like structure is precisely what makes one ablation-based circuit miss parts of another.

## 7. Cross-check against causal mediation analysis

Causal mediation analysis (CMA) swaps activations between carefully matched prompts and checks whether behaviour follows. It is precise but narrow. The authors expect every head that CMA finds to show high CHG facilitation, though not the reverse.

They replicate two studies on Llama 3.2 3B Instruct. The first is function vectors on six in-context learning tasks: antonym, capitalize, country-capital, English-French, present-past and singular-plural. The second is the symbolic reasoning circuit of abstraction, induction and retrieval heads, which I covered in [emergent symbolic mechanisms](/blog/paper-reading/ai-interpretability/emergent-symbolic-mechanisms-support-abstract-reasoning-in-large-language-models).

![Figure 4 from Nam et al. (2025): CHG facilitation against causal mediation scores for function vector tasks and symbolic reasoning head types](/imgs/blogs/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in-fig4.webp)

Each dot is a head. Heads that CMA flags, at three standard deviations above the mean or statistically significant, sit near the top of the facilitation axis with few exceptions. Many heads that CMA does not flag also sit at 1.0.

To compare fairly, the authors fit 10 masks per function vector task and 20 per symbolic task, then take each head's maximum facilitation. The reported tests are $t(23.05) = 8.52$, $p \lt 10^{-8}$ for function vectors and $t(53.77) = 11.18$, $p \lt 10^{-15}$ for the symbolic tasks.

The direction is convincing, but it tests recall only: a high CHG score does not mean a head mediates anything in particular, and the maximum over many runs pushes many heads toward 1. In practice, shortlist with CHG and confirm with CMA.

## 8. Contrastive CHG: forget one format, keep another

### The problem

CHG on an antonym task finds the heads that infer the task from ten examples and also the heads that produce antonyms. It cannot tell them apart. The fix is to build two versions of the same task that differ in one ingredient.

The **in-context** version shows 10 input and output pairs. The **instruction** version gives a sentence such as "Given an input word, generate the word with opposite meaning" plus a single example. One gate matrix is then fitted to damage one version and protect the other.

$$
\mathcal{L}(G; \mathcal{M}_\theta, \lambda) = \sum_{(x_R, y_R, x_F, y_F)} \log P(y_F \mid x_F) - \log P(y_R \mid x_R) \;-\; \lambda \sum_{\ell,h} \sigma^{-1}(G_{\ell,h})
$$

The subscript $F$ marks the variant to forget and $R$ the variant to retain. Minimising the first term lowers the probability of the forget answers, and the second raises the retain answers. Both the log-probability difference and the inverse sigmoid are clipped.

The sign of $\lambda$ is stated two ways. The main text says $\lambda \gt 0$, which pushes gates toward 1 so that only heads that must be removed get removed. The appendix says $\lambda = -0.1$, with the regulariser clipped at 4 and the difference at 5, which would push gates toward 0 instead. I cannot resolve this from the PDF, so check the released code before reproducing it.

The evaluation is a proper held-out design. The mask is fitted on five tasks and tested on the sixth, and the roles are swapped, with every task taking a turn.

### The result

![Figure 5 from Nam et al. (2025): accuracy on the held-out task with and without the contrastive gate, for each retained prompt format](/imgs/blogs/causal-head-gating-a-framework-for-interpreting-roles-of-attention-heads-in-fig5.webp)

The top row keeps instructions and forgets examples. The bottom row does the reverse. In every gated column, the forgotten format drops to about zero.

The retained format is the story. The values below are read off Figure 5 by eye, so treat them as approximate.

| Held-out task | Keep instruction: accuracy with gate (before) | Keep examples: accuracy with gate (before) |
| --- | --- | --- |
| Antonym | about 38% (about 66%) | about 1% (about 60%) |
| Capitalize | about 48% (about 100%) | about 95% (about 100%) |
| Country-capital | about 90% (about 95%) | about 15% (about 95%) |
| English-French | about 71% (about 74%) | about 68% (about 74%) |
| Present-past | about 87% (about 99%) | about 94% (about 95%) |
| Singular-plural | 21% (98%) | 92% (98%) |

The paper counts country-capital, English-French and present-past as robust under instructions, and capitalize, English-French, present-past and singular-plural under examples. Antonym fails both ways in the sense that neither retained format survives well. Singular-plural is the sharpest asymmetry, with a text-reported fall from 98% to 21% that the paper describes as modest.

So the data support a narrower claim than the abstract's "without substantially disrupting the other". For some tasks the two routes are separable at the head level. For others they share heads, which the authors also say at the end of Section 4.4.

## 9. Cost and scale

A CHG run is 1,500 gradient updates and takes 15 minutes to 1 hour on one H100, depending on model and dataset. A contrastive run takes about 5 minutes, and the authors estimate all experiments fit under 100 GPU hours. The introduction's "in minutes" holds for the contrastive variant more than the standard one.

Zero is also only one choice of replacement for a removed head; [optimal ablation for interpretability](/blog/paper-reading/ai-interpretability/optimal-ablation-for-interpretability) examines that choice.

## 10. Critique

### What is strong

- **The two-nudge idea is simple and clever.** It turns an ambiguity, an untouched gate, into a readable signal.
- **Honest about instability.** Reporting "always" against "any" exposes how much one circuit depends on the seed.
- **Cheap and general.** Any dataset with target text works.

### What is weak or missing

- **No head-to-head with other gating methods.** Related work argues that Gumbel-softmax gating, which learns a separate distribution per head, cannot capture dependencies between heads. No experiment tests this. CHG itself returns point estimates per run, and dependencies show up only across repeated seeds.
- **No random-mask controls.** Figure 2 lacks a random ordering, and Figure 5 lacks a random gate of matched sparsity. The contrastive result would be much stronger if a same-sized random ablation did not produce a similar gap.
- **No count of suppressed heads in the contrastive case.** Without it, you cannot tell a surgical cut from a large one.
- **One sensitivity point for the key knob.** All fits use $\lambda$ of magnitude 0.1. The taxonomy is defined by how gates respond to that nudge, so a sweep is the obvious missing ablation.
- **Internal inconsistencies.** The irrelevance formula differs between text and Table 1, and the contrastive $\lambda$ sign differs between Section 4.4 and the appendix.
- **Off-distribution heads.** Scaling a head's output changes what every later layer receives. A head can look necessary because later layers expect its typical magnitude, not because its information is used.

### What would change my mind

I would upgrade the contrastive claim if a random gate with the same number of suppressed heads left both formats mostly intact while the learned one stayed selective. I would downgrade the taxonomy if a sweep over $\lambda$, say from 0.03 to 0.3, moved many heads between facilitating and irrelevant. Either test is cheap given the reported run times.

### When you would use it

Use CHG as a first pass: you have a task, a dataset and no hypothesis, and you want a shortlist of heads worth studying. Run several seeds and report both pooling rules.

Do not use it as evidence that a specific head computes a specific thing. The authors say so themselves: CHG is not designed to reveal the computation inside a head. For that, follow up with patching, and see [how circuit analyses hold up across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale) for why a finding on one checkpoint may or may not carry over.

## References

- Andrew J. Nam, Henry C. Conklin, Yukang Yang, Thomas L. Griffiths, Jonathan D. Cohen, Sarah-Jane Leslie. *Causal Head Gating: A Framework for Interpreting Roles of Attention Heads in Transformers.* NeurIPS 2025. [arXiv:2505.13737](https://arxiv.org/abs/2505.13737) (read as version 2), [NeurIPS poster page](https://neurips.cc/virtual/2025/poster/116358).
- Code released by the authors: [andrewnam/causal_head_gating](https://github.com/andrewnam/causal_head_gating).
- Related on this site: [Emergent symbolic mechanisms](/blog/paper-reading/ai-interpretability/emergent-symbolic-mechanisms-support-abstract-reasoning-in-large-language-models), [Circuit completeness with AND, OR and adder gates](/blog/paper-reading/ai-interpretability/rethinking-circuit-completeness-in-language-models-and-or-and-adder-gates), [Optimal ablation](/blog/paper-reading/ai-interpretability/optimal-ablation-for-interpretability).
