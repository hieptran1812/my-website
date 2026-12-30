---
title: "MoE Sparsity Begets Monosemanticity? Expert-Level Interpretability and Which Experts to Fine-Tune"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "An EMNLP 2026 paper scores every expert in a sparse MoE for monosemanticity, then uses the score to pick which experts to fine-tune. What the measurement really measures, and how much of the claim the figures carry."
tags: ["paper-reading", "ai-interpretability", "mixture-of-experts", "monosemanticity", "auto-interpretability", "fine-tuning", "catastrophic-forgetting", "qwen3", "sparse-autoencoders", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "MoE Sparsity Begets Monosemanticity: Insights into Understanding and Fine-Tuning"
  authors: "Mingxue Tian, Qi Zhang, Xiaohan Wang et al."
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.975/"
---

> **TL;DR**
>
> - A mixture-of-experts (MoE) layer only runs a few experts per token. The paper asks whether that built-in sparsity makes each expert more "about one thing".
> - It scores experts the way sparse autoencoder features are scored: an LLM writes a description, then another pass tries to predict from the description when the expert fires.
> - It multiplies a domain version of that score by activation frequency, and fine-tunes only the top 16 of 128 experts per layer.
> - On Qwen3-30B-A3B with medical and financial data, this matches or beats full fine-tuning in the target domain and keeps much more out-of-domain accuracy.
> - My main reservation: the fine-tuning result is much better supported than the headline sparsity claim. The sparsity curves move little, and not always in one direction.

Mixture-of-experts models are sparse by design. A small router looks at each token and picks a handful of feed-forward networks, called experts, to process it. Everything else in that layer stays idle for that token.

Interpretability researchers have spent years trying to get sparsity into dense models after the fact. Sparse autoencoders (SAEs) are the usual tool: they re-express a layer's activations as a large set of features, of which only a few are active at once. That extra sparsity tends to make each feature easier to name.

So here is the question the paper by Tian, Zhang, Wang and colleagues asks. If SAE sparsity buys cleaner features, does MoE sparsity buy cleaner experts, for free? And if some experts really are specialists, can we fine-tune only those and leave the rest alone?

I read the ACL Anthology PDF (2026.findings-emnlp.975, 18 pages). Every number below comes from it unless I mark it as author-computed, which means computed by me.

## The setup: what a router does

Start with one MoE layer. It holds $N$ experts, each an ordinary feed-forward network. For every token, the router produces one score per expert and keeps the top $K$. The paper writes the layer output for token $t$ in layer $l$ as

$$h_t^l = \sum_{i=1}^{N} g_{i,t}\,\mathrm{FFN}_i(u_t^l) + u_t^l ,$$

where $u_t^l$ is the incoming hidden state, $\mathrm{FFN}_i$ is expert $i$, and $g_{i,t}$ is the gate value of expert $i$ for this token. The gate is

$$g_{i,t} = \begin{cases} s_{i,t} & \text{if } s_{i,t} \in \mathrm{TopK}(\{s_{j,t}\}_{j=1}^{N}, K) \\ 0 & \text{otherwise,} \end{cases}$$

with $s_{i,t}$ the router's score. Most gates are exactly zero. The paper defines the sparsity of a layer as

$$\text{Sparsity} = 1 - \frac{K}{N}.$$

Think of a hospital with 128 specialists where each patient may see only eight. A doctor who sees only a narrow slice of patients has a chance to become very specific. If every patient saw every doctor, nobody could specialize.

In Qwen3-30B-A3B, the model used for most of the paper, there are 128 experts per layer and 8 are chosen per token. That gives a sparsity of 0.9375 (author-computed from the two counts). The toy picture below shows why the number of winners matters.

![Two toy routing grids side by side, one with a single winning expert per token and one with four winners, showing that each expert sees a narrower slice of words when fewer experts win](/imgs/blogs/moe-sparsity-begets-monosemanticity-insights-into-understanding-and-fine-tuning-1.webp)

With one winner per token, a column in the grid collects only related words. With four winners, every column picks up words from all three topics in the toy set, though not every column gets all three. This is an illustration of the intuition, not data from the paper, and a real router is not obliged to behave this neatly.

## Turning "monosemantic" into a number

A unit is **monosemantic** when one natural concept explains when it activates. A unit that fires for drug names, hex colour codes and French verbs is **polysemantic**. You cannot read this off the weights, so the field uses an indirect test.

The test has two steps. First, show a strong language model the text where a unit fires and ask for a short description. Second, give only the description to a judge and ask it to predict, on fresh text, whether the unit fires. If the description predicts well, one simple story covers the unit's behaviour.

The paper lifts this from SAE features to whole experts. GPT-4o plays both roles. The base model being studied is Qwen3-30B-A3B-Instruct-2507, with Qwen3-235B-A22B used for the depth analysis.

![The paper's framework diagram: activation samples from an MoE layer, explanation generation with a general and a domain prompt, activation prediction, and monosemanticity scoring](/imgs/blogs/moe-sparsity-begets-monosemanticity-insights-into-understanding-and-fine-tuning-fig1.webp)
*Figure 1 from the paper (Tian et al., 2026). Samples are collected at high, medium and low gate scores, described in words, and the description is then used to predict activation.*

The samples come from three pools. There are top-activated samples, importance-weighted samples (drawn so that medium gate values are represented) and random negatives. The explanation prompt asks for 20 words or fewer, starting with "This expert specializes in...".

### EMS: the expert monosemanticity score

The **expert monosemanticity score** (EMS) is plain prediction accuracy:

$$\mathrm{EMS}_i = \frac{1}{|\mathcal{D}|}\sum_{s_j \in \mathcal{D}} \mathbb{I}\big[\hat{y}^{\text{mono}}_{i,j} = y_{i,j}\big].$$

Here $\mathcal{D}$ is a test set of text samples and $s_j$ is one of them. $y_{i,j}$ is 1 if expert $i$ really fired on that sample, $\hat{y}^{\text{mono}}_{i,j}$ is the judge's yes or no, and $\mathbb{I}$ is 1 when its condition holds and 0 otherwise. The label "mono" means the description came from the general prompt.

Here is a tiny worked case. Ten samples, five where the expert fired and five where it did not. The judge gets the description "medical dosing language" and marks each one. It gets eight right, so the score is 0.8. In the toy figure, one miss is a dosing instruction with no number and the other is a recipe that merely looks like a dose.

![Worked scoring example: ten samples with the true firing pattern, the judge's guesses, and a judge that says yes to everything, scoring 0.80 and 0.50](/imgs/blogs/moe-sparsity-begets-monosemanticity-insights-into-understanding-and-fine-tuning-2.webp)

The third row in the figure matters. A judge that says yes to everything scores 0.5 on a balanced set, so 0.5 is the floor to compare against here, not 0. The paper does not state the ratio of positives to negatives in its test set, so I cannot say where the floor sits for its numbers.

The per-layer summary is the **layer-wise decoupling score** (LDS), which is just the mean EMS over the experts in a layer:

$$\mathrm{LDS}_l = \frac{1}{N_l}\sum_{i=1}^{N_l} \mathrm{EMS}_i^{(l)}.$$

$N_l$ is the number of experts in layer $l$.

### EDMS: the same test, inside one domain

The **expert domain monosemanticity score** (EDMS) repeats the test for a target domain $d$, such as medicine:

$$\mathrm{EDMS}_i^{(d)} = \frac{1}{|\mathcal{D}|}\sum_{s_j \in \mathcal{D}} \mathbb{I}\big[\hat{y}^{(d)}_{i,j} = y^{(d)}_{i,j}\big].$$

The difference is in the prompt, and the appendix makes it sharper than the main text does. For medicine, the explanation writer is told that the expert "should ONLY specialize in medical and healthcare content" and not to describe other domains. The finance prompt says the same for financial reports.

So EDMS is not a neutral description. It forces a medical hypothesis onto every expert and then checks how well that hypothesis predicts firing. A real medical expert fits and scores high. A geography expert gets a medical story that does not fit, so the judge guesses badly.

I think this is a sensible filter for choosing experts. It is a weaker thing than "monosemanticity", because a low score can mean the expert is mixed, or that it is perfectly coherent about something else.

## Finding 1: sparser means more monosemantic, mildly

The first claim is causal in flavour. Take four layers of Qwen3-30B-A3B, change how many experts the router keeps, and recompute LDS. The paper says that lowering sparsity "consistently and substantially decreases LDS across all layers", with no kink at the value used in pretraining.

![Two panels from the paper: LDS against sparsity for four layers as a 3D plot, and LDS against layer number for the 235B model](/imgs/blogs/moe-sparsity-begets-monosemanticity-insights-into-understanding-and-fine-tuning-fig2.webp)
*Figure 3 from the paper (Tian et al., 2026). Left, LDS against sparsity for layers 16, 23, 31 and 39. Right, LDS across the 94 layers of the 235B model.*

Read the left panel slowly. Reading values off the plot by eye, layer 39 falls from about 0.74 to about 0.70 in the first step away from the sparsest setting, then flattens and even rises a little. Layer 31 falls from about 0.75 and also ticks back up at the dense end. Layers 16 and 23 move by around 0.01.

The overall direction is down, from the sparsest setting to the densest one. "Consistently" and "substantially" are stronger words than the picture supports, at least by my reading. The tested range is also narrow, from roughly 0.875 to above 0.96 sparsity, so nothing here comes close to a dense model.

That matters for the wording of the finding. The paper says MoE sparsity distinguishes expert monosemanticity "from dense LLMs". I could not find a dense model measured anywhere in the paper. The dense case is an extrapolation from the trend and from the SAE literature.

There is a second subtlety that the paper does not discuss. Changing $K$ at inference changes which tokens count as activations, and so changes the labels the judge is predicting. With more winners, each expert fires on more, and more varied, text. A lower score then is partly the definition of the experiment.

A useful yardstick sits in the appendix. Varying only the word limit of the explanation from 20 to 100 words, on one middle layer, moves LDS between 0.6869 and 0.7081. That spread of about 0.02 (author-computed) comes from a prompt detail, and it is the same order as several of the sparsity moves.

## Finding 2: middle layers are the most specialized

The right panel of the figure above covers Qwen3-235B-A22B. LDS rises quickly in the first few layers, stays on a noisy plateau through the middle, and drops at the output. By eye, the plateau sits around 0.70 to 0.73, the first layers around 0.67 to 0.69, and the final layer near 0.65.

The authors read this as three stages: early layers separate basic features, middle layers are the most decoupled, and late layers lose the separation. The shape is believable. The total swing is under 0.1 on an accuracy scale, so "most specialized" is a matter of degree.

They also check that the profile is not an artifact of GPT-4o grading its own descriptions. Swapping the judge for GPT-4o-mini or Qwen3.5-35B-A3B gives layer profiles with Spearman rank correlations of 0.815 and 0.774 with the original. Human annotators on 32 experts per layer, 3,008 in total, reach 0.701.

Those are good signs for the shape. Note what they validate: the judging step, with the description held as given. They do not test whether a second explainer would write the same description, or whether the judge is well calibrated on absolute values.

## Finding 3: some experts are specialists, others are not

Now look at all 128 experts in one middle layer of the 30B model. The general score EMS has a mean of roughly 0.72 by eye. The domain score EDMS sits lower, around 0.60.

![Histograms of expert monosemanticity scores and expert domain monosemanticity scores across 128 experts, each with mean and median lines](/imgs/blogs/moe-sparsity-begets-monosemanticity-insights-into-understanding-and-fine-tuning-fig3.webp)
*Figure 4 from the paper (Tian et al., 2026). Domain scores are shifted left of general scores and spread from about 0.3 to 0.95.*

The spread is the useful part. A few experts are highly predictable from a medical description, many are not. A few are predictable under the general prompt yet poor under the domain one, which is what you would expect of a coherent non-medical specialist.

The general explanations in the appendix give a feel for the units. One handles geographic coordinates and East Asian country names, another gas and electricity prices, another type declarations and default values in documentation. These are five or six hand-shown examples, so treat them as illustrations and not as a census.

## The method: pick experts by frequency times fit

Fine-tuning an MoE on one domain tends to damage the others. The idea is to train only experts that matter for the target domain and are not busy doing other jobs, and freeze the rest.

The common heuristic is **activation frequency** (AF): count how often each expert fires on target-domain tokens,

$$\mathrm{AF}_i^{(d)} = \frac{1}{|T_d|}\sum_{t\in T_d} \mathbb{I}\big[E_i'(t)\big],$$

where $T_d$ is the set of target-domain tokens and $E_i'(t)$ is the event "expert $i$ fires on token $t$". The problem is that a generalist fires a lot on medical text because it fires a lot on everything. AF cannot tell it apart from a medical specialist.

The paper's score, EDMRS (expert domain monosemantic responsibility score), weighs frequency by fit:

$$\mathrm{EDMRS}_i^{(d)} = \frac{1}{|T_d|}\sum_{t\in T_d} \mathrm{EDMS}_i^{(d)} \cdot \mathbb{I}\big[E_i'(t)\big] = \mathrm{EDMS}_i^{(d)} \cdot \mathrm{AF}_i^{(d)} .$$

The second equality holds because EDMS does not depend on the token. So the whole criterion is one multiplication.

Here is a toy case (my numbers). Expert A fires on 30% of medical tokens but has EDMS 0.50, giving 0.150. Expert B fires on 20% with EDMS 0.90, giving 0.180. Expert C fires on only 5% with EDMS 0.95, giving 0.048. Among these three, frequency alone ranks A first, the product ranks B first, and C is never chosen despite its excellent fit. The figure adds two more experts: D fires most of all (34%) but scores only 0.35, giving 0.119, so over all five, frequency alone picks D then A while the product picks B then A. E is both rare and mixed (0.040).

![Scatter plot of five toy experts by activation frequency and domain score, with a dashed curve of constant product separating the two chosen by the product rule](/imgs/blogs/moe-sparsity-begets-monosemanticity-insights-into-understanding-and-fine-tuning-3.webp)

On the real model, the paper selects 16 of 128 experts in each layer, across all layers, which is 12.5% of them (author-computed). Its own examples show the contrast. For medicine, EDMRS picks experts described as medical terminology and pathology, or anatomy and clinical examination. AF picks experts for exact word patterns and numerical sequences, or for technical content with calculations.

The paper does not spell out in detail what else is trainable, such as attention or the router, beyond saying that the unselected experts stay frozen.

### The heuristic behind the product

The appendix offers a short justification. Let $\Delta_P$ be the gain in the target domain from updating expert $E_i$ and $\Delta_N$ the loss elsewhere. An expert that does not fire on a token has no effect, so both expectations carry a factor of $\mathrm{AF}_i$. Assume the gain rises with EDMS and the harm rises with one minus EDMS. Then

$$\mathbb{E}[C_i] \approx \mathrm{AF}_i^{(d)}\, h\big(\mathrm{EDMS}_i^{(d)}\big),$$

where $C_i$ is the net performance change and $h$ is a non-decreasing function. Setting $h(x) = kx$ for a positive constant $k$ gives exactly EDMRS.

The authors call this heuristic, which is the right word. The choice of $h$ does the work. If harm outweighed gain for poorly fitting experts, $h$ would go negative for them. Take $h(x) = 2x - 1$ as an example of my own: expert A in the toy case, with EDMS 0.50, drops to zero, while B and C score 0.160 and 0.045. The selection changes, and nothing in the derivation says which $h$ is right.

The appendix does run one direct check. It picks ten experts from layer 20 with varying EDMS, trains one at a time with step counts set inversely to AF, and measures MMLU-Pro.

![Line chart of MMLU-Pro accuracy against expert domain score for ten individually trained experts, rising from about 53 to 59 percent with a dip](/imgs/blogs/moe-sparsity-begets-monosemanticity-insights-into-understanding-and-fine-tuning-fig5.webp)
*Figure 5 from the paper (Tian et al., 2026). Out-of-domain accuracy after training a single expert, against that expert's EDMS.*

The trend is clear for ten points: from roughly 53.4% at EDMS 0.48 to 58.6% at 0.85, with a dip near 0.75. It is one layer and ten experts, and it speaks to forgetting, not to target-domain gain.

## The results

The training data are MedMCQA (medical multiple choice) and FinQA (financial numerical reasoning). Out-of-domain ability is measured on 13 MMLU-Pro categories. Each result is a mean over three runs.

![The paper's summary table comparing full fine-tuning, activation frequency, LoRA, router-only tuning and EDMRS on domain accuracy and MMLU-Pro average](/imgs/blogs/moe-sparsity-begets-monosemanticity-insights-into-understanding-and-fine-tuning-fig4.webp)
*Table 3 from the paper (Tian et al., 2026). Panel (a) compares Full, AF and EDMRS. Panel (b) adds LoRA and router-only tuning (routerPEFT).*

The next chart redraws panel (a) so the two goals sit side by side. "Full" means ordinary fine-tuning with every expert trainable, "Freq." is the AF strategy, and the third bar is EDMRS.

![Grouped bar charts of target-domain accuracy and MMLU-Pro average for full fine-tuning, activation frequency and EDMRS, after medical and after financial training](/imgs/blogs/moe-sparsity-begets-monosemanticity-insights-into-understanding-and-fine-tuning-4.webp)

**Against full fine-tuning.** In medicine, domain accuracy is 60.09% against 58.79%, and the MMLU-Pro average is 50.26% against 42.03%. In finance, domain accuracy is 50.04% against 42.81%, and MMLU-Pro is 72.23% against 49.00%. Those are the abstract's relative gains of 19.58% and 47.41%.

**Against frequency selection.** The medical domain gap is large, 60.09% against 48.39%. The finance gap is small, 50.04% against 49.35%, and on MMLU-Pro it is 72.23% against 71.09%. So in finance most of the benefit comes from freezing experts at all, and only a little from how you choose them.

**Against parameter-efficient methods.** LoRA scores 48.80% and 45.08% in medicine, router-only tuning 50.16% and 48.85%. Because LoRA trains far fewer parameters by default, the authors also run a rank-64 LoRA sized to match. It reaches 53.39% and 42.74%, still behind EDMRS.

The per-category tables are less one-sided than the averages. The text says EDMRS beats LoRA and router-only tuning on "almost all other domains". For medicine against router-only tuning, I count five losses out of 13: biology, business, chemistry, math and physics, with biology down 7.81 points (author-computed count). The average still favours EDMRS, by 1.41 points.

### Is it the product, or either half?

The ablation is the most convincing table in the paper. It compares EDMRS with EDMS alone, and with two loss-based selectors: Taylor (first-order importance) and Fisher (squared gradients).

| Selector (medicine) | Domain acc | MMLU-Pro avg |
| --- | --- | --- |
| AF only | 48.39% | 45.57% |
| EDMS only | 51.60% | 45.00% |
| Taylor | 59.46% | 46.75% |
| Fisher | 59.94% | 45.82% |
| EDMRS | 60.09% | 50.26% |

Neither half works well alone, and the product does. That supports the design directly. It also shows that on the target domain, plain loss-based selection is a tie with EDMRS (within 0.63 points), and the edge is in retention: about 3.5 to 4.4 points of MMLU-Pro.

### Cross-task check

After medical training, the authors test ten more benchmarks, including Chinese comprehension, commonsense and multi-step reasoning. My unweighted mean of their rows is about 47.4% for Full, 57.2% for AF and 63.0% for EDMRS (author-computed).

EDMRS beats AF on all ten and Full on nine, losing on EXAMS. Some Full numbers are striking: 25.97% on SWAG, a four-choice task where guessing gives about 25%, against 60.23% for EDMRS. A collapse that large suggests full fine-tuning here may also have disturbed the answer format, though that is my speculation.

## Critique and open questions

**The two halves of the title are not equally supported.** The fine-tuning gains are large in the averages and survive two extra baselines. The sparsity claim rests on four layers, a narrow range of $K$ and small, sometimes non-monotone moves.

**The monosemanticity score is judge accuracy.** It measures whether a short LLM description predicts firing. A broad description can predict well for a broad unit, and class balance decides the floor. Without the ratio and a random-unit or dense baseline, 0.72 is hard to interpret on its own.

**An expert is a whole network.** The appendix case study shows expert 114 described as medical textbook content, while its own neurons track function words, percentages and word fragments. The paper reads this as experts working at a higher level. It could also mean that a coarse 20-word label hides a lot of variety inside.

**Where is the run-to-run noise?** Every finance domain accuracy is reported with a standard deviation of exactly 0.00%, for all methods, over three runs. That can happen if evaluation is deterministic and training barely moves the answers, but the paper does not say, and I would want to know.

**Scope is narrow.** All the fine-tuning is on one model, Qwen3-30B-A3B-Instruct, with two domains, both close to exam-style or structured tasks. MoE designs with fewer, larger experts, or with shared experts, may behave differently. For the latter, see the [DeepSeek MoE lineage](/blog/machine-learning/frontier-models/deepseek-moe-lineage-fine-grained-shared-experts).

**Cost.** Scoring every expert means many explainer and judge calls. The authors list this as their main limitation and report the word-limit and cheap-judge checks, but no total cost.

**What would change my mind** on the sparsity claim: the same experiment with a matched dense model or a random-expert control, the positive-to-negative ratio stated, and confidence intervals on each point of the sparsity curve. If LDS still fell steadily with $K$ and cleared the floor by a wide margin, I would accept it.

## What to take away

- If you fine-tune an MoE on one domain, freezing most experts is a strong default worth testing before anything fancier.
- Choosing experts by frequency alone can favour busy generalists. Multiplying by a cheap measure of domain fit fixes that in medicine and barely matters in finance.
- A selection score can be useful without being a measure of interpretability. EDMS works as a filter whether or not it captures "one concept".
- Before quoting "MoE experts are monosemantic", ask what the baseline is.

A neighbouring paper asks a sharper causal question about single experts: in [expert-aware causal tracing](/blog/paper-reading/ai-interpretability/expert-aware-causal-tracing-of-factual-recall-in-sparse-moe-language-models), one expert carries much of a recalled fact in one model and not in another. For the SAE side of the analogy, see [Scaling and evaluating sparse autoencoders](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders). For how expert count interacts with model scale, see [MoE scaling laws](/blog/machine-learning/scaling-laws/moe-scaling-laws).

## References

- Mingxue Tian, Qi Zhang, Xiaohan Wang, Jiajun Chai, Guojun Yin, Wei Lin, Cailian Chen, Qimin Xu, Siyu Wang, Yisen Wang. [MoE Sparsity Begets Monosemanticity: Insights into Understanding and Fine-Tuning](https://aclanthology.org/2026.findings-emnlp.975/). Findings of EMNLP 2026, pages 20613 to 20630.
