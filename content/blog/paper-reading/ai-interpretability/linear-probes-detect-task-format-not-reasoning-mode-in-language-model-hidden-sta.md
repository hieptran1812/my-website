---
title: "Linear Probes Detect Task Format, Not Reasoning Mode: Auditing a Perfect Probe"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Sahoo, Jain, Chadha and Chaudhary take a 100% accurate probe for deductive, inductive and abductive reasoning in Qwen3-14B, show that it is really reading which benchmark a prompt came from, and back that up with residual probing, trace-anchor agreement and random-direction steering controls."
tags: ["paper-reading", "interpretability", "linear-probing", "confounds", "representation-geometry", "activation-steering", "reasoning", "qwen3", "intrinsic-dimension", "acl-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Linear Probes Detect Task Format, Not Reasoning Mode in Language Model Hidden States"
  authors: "Subramanyam Sahoo, Vinija Jain, Aman Chadha, Divya Chaudhary"
  venue: "TrustNLP Workshop at ACL 2026"
  url: "https://aclanthology.org/2026.trustnlp-main.12/"
---

> [!tldr]
> - **Claim.** A linear probe on Qwen3-14B's layer-32 hidden states separates deductive, inductive and abductive problems with 100% cross-validated accuracy and clean-looking manifold geometry. The authors argue that this separation is entirely an artifact of task format, because each reasoning label comes from its own benchmark.
> - **Why it matters.** "Train a probe, get high accuracy, conclude the model has a distinct internal representation" is one of the most common inferences in interpretability. This paper is a worked example of how that chain breaks when the label is confounded with the data source.
> - **Most surprising result.** A probe that predicts *which dataset* a prompt came from is exactly as accurate as the reasoning-mode probe (both 100%), and steering along the centroid difference between two "reasoning modes" recovers no more wrong answers than a random direction of the same size (40.0% versus a random mean of 31.7%, empirical p = 0.286).
> - **Where it fails.** One model, three benchmarks, 15 steered tasks, and a residualization step that subtracts the label itself, so its chance-level result is close to guaranteed by construction. The strongest evidence is the cheaper part of the paper, not the headline table.

Probing is the default tool for asking whether a model "knows" something. You freeze the network, read out a hidden vector, and train a small linear classifier to predict a property. If the classifier succeeds, the property is said to be linearly represented.

This paper takes that recipe to a question people care about: does a large language model represent *kinds* of reasoning differently? It then shows, step by step, why a perfect score answers a different question. The lesson generalizes well beyond reasoning, and it is cheap to apply.

## The setup: three benchmarks standing in for three kinds of reasoning

The classical trichotomy says reasoning comes in three flavors. Deduction applies a rule to reach a necessary conclusion. Induction generalizes from examples to a rule, and abduction picks the hypothesis that best explains an observation.

There is no dataset that labels the same kind of question with all three modes. So the standard practice, which the authors deliberately copy, is to take one benchmark per mode:

| Mode | Benchmark | Options | Model accuracy |
| --- | --- | --- | --- |
| Deductive | LogiQA 2.0 | 4 | 73.2% |
| Inductive | ARC-Challenge | 4 | 93.6% |
| Abductive | $\alpha$NLI | 2 | 91.2% |
| Overall | 750 tasks, 250 per mode | | 86.0% |

The model is Qwen3-14B: 40 layers, hidden size 5120, bfloat16, greedy decoding with a 2048-token budget. All prompts share one template that asks for step-by-step reasoning and a letter answer inside tags. Thinking mode is switched off, so any `<think>` blocks are stripped and every hidden state comes from ordinary non-thinking inference.

For each task the pipeline stores the hidden state at the last input token for every layer, the generated text, and a confidence score. Only correctly answered tasks enter the geometry analysis. That detail matters later, because it changes the class sizes.

### The confound in one sentence

Because labels come from dataset provenance, "deductive" and "came from LogiQA" are the same variable. Anything that differs between LogiQA, ARC and $\alpha$NLI (passage length, vocabulary, science versus logic puzzles, two versus four options) differs between the reasoning labels too. A probe has no way to tell which of those it is using.

![Two scatter panels: on the left the three datasets form three separated clusters, each labelled with both its benchmark and its reasoning mode, with both probes at 100%; on the right, after the format features are regressed out, the same points overlap in one blob and both probes fall to about 33.5%](/imgs/blogs/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta-1.webp)

The figure above is the whole paper in two panels. On the left, every cluster wears two names at once, and the probe cannot tell you which name it learned. On the right, once format is removed, nothing separates.

## Technique 1: layer-wise linear probing and the geometry it produces

**The problem.** We want to know whether reasoning mode is linearly readable from a hidden state, and at which depth.

**The intuition.** Think of each hidden state as a point in a 5120-dimensional room. If a flat wall (a hyperplane) can put all deductive points on one side and the rest on the other, the information is linearly available at that layer.

**The mechanism.** At every layer $\ell$ the authors fit an L2-regularized logistic regression (with $C = 1.0$) and evaluate it with stratified five-fold cross-validation:

$$
\hat{y}_i = \arg\max_k \left[ W^{(\ell)} h_i^{(\ell)} + b^{(\ell)} \right]_k
$$

Here $h_i^{(\ell)} \in \mathbb{R}^{d}$ is the hidden state of task $i$ at layer $\ell$, with $d = 5120$. $W^{(\ell)}$ is a ${3} \times d$ weight matrix, $b^{(\ell)}$ is a bias vector with one entry per class, and $k$ ranges over the three labels D, I, A. The best layer $\ell^*$ is whichever scores highest.

**What they found.** Accuracy starts near chance in the first layers, climbs fast, and reaches 100% balanced accuracy at layer 32, which is 80% of the way through the network. Every class gets perfect precision, recall and F1, and a permutation test with 5000 shuffles puts this far above chance.

![Figure 2 from Sahoo et al. (2026): cross-validated probe accuracy across layer depth rises from chance to 100% at layer 32 (left), and mean accuracy by depth band is 94.5% early, 99.7% middle and 99.8% late (right)](/imgs/blogs/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta-fig1.webp)

Look closely at the left panel. The curve is near 100% almost from the very start of the network, and the early-layer band already averages 94.5%. A signal that is perfectly readable a few layers after the embeddings is a strong hint that it describes the input, not some late-stage computation.

### The manifold measurements

At layer 32 the authors also compute four geometric summaries, all defined in their appendix. The intrinsic dimension uses the TwoNN estimator. For each point, take $\mu_i = r_2 / r_1$, the ratio of its second-nearest to nearest neighbor distance, then:

$$
\hat{d}_{\mathrm{ID}} = \left( \frac{1}{n} \sum_{i=1}^{n} \log \mu_i \right)^{-1}
$$

Intuitively, if points fill a high-dimensional blob, the second neighbor is barely farther than the first, $\log \mu_i$ is small, and the estimate is large. They also measure local curvature from the singular values of each point's neighborhood, a separation ratio, and a nearest-neighbor version of hull contamination. The separation ratio between modes $m_1$ and $m_2$ compares the gap between centroids to the clusters' average radius:

$$
\rho(m_1, m_2) = \frac{\lVert \mu_{m_1} - \mu_{m_2} \rVert_2}{(\bar{r}_{m_1} + \bar{r}_{m_2}) / 2}
$$

Here $\mu_m$ is the centroid of mode $m$ and $\bar{r}_m$ its mean radius. A ratio above 1 means centroids sit farther apart than a typical cluster is wide. All pairs exceed 1.0, and hull contamination is at most 1.5%.

![Figure 3 from Sahoo et al. (2026): UMAP at layer 32 shows three well separated clusters (left); intrinsic dimension is 28.5 inductive, 20.6 deductive and 33.6 abductive; curvature, compactness and hull contamination panels quantify the separation](/imgs/blogs/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta-fig2.webp)

On their face these numbers look like a discovery: three modes, three regions, three distinct dimensionalities (20.6 deductive, 28.5 inductive, 33.6 abductive). The authors say so explicitly before tearing it down. Every one of these quantities is also what you would measure if you embedded three differently formatted datasets and asked how different they look.

**A tiny worked example.** Suppose deductive prompts all start with a 150-word passage and abductive prompts are two short observations. Even a bag-of-words embedding would place them in different regions, with the passage-heavy set spread over fewer directions (passages share structure) and the short set spread over more. Different intrinsic dimension, zero reasoning involved.

## Technique 2: the four-stage format confound audit

This is the paper's methodological core. Each stage asks a narrower question about what the probe could be using.

**Stage 1: predict the source.** Train the identical probe to predict dataset identity (LogiQA, ARC, $\alpha$NLI) instead of reasoning mode. It also scores 100%. Since the two label sets are in one-to-one correspondence, the two probes are informationally identical; this stage proves the confound exists, not that it explains everything.

**Stage 2: option count alone.** Fit a logistic regression on a single scalar, the number of answer options (2 or 4). The paper reports 33.3% and calls it "exactly the prior for the $\alpha$NLI class."

That number does not survive a quick check. Option count perfectly identifies the abductive class, so the best one-feature classifier predicts "abductive" for every two-option task and the most common four-option class for the rest. With the correct-only sample (183 LogiQA, 234 ARC, 228 $\alpha$NLI, which I recover from the per-source accuracies), that rule scores $(228 + 234) / 645 \approx 71.6\%$ (author-computed). The reported 33.3% looks like a degenerate fit, not the feature's real ceiling.

The same arithmetic explains a line in the paper's own Figure 2. The plotted "Majority (36.3%)" baseline equals ${234 / 645}$, the ARC share of the correctly answered tasks, which confirms that the probes ran on 645 points, not 750 (author-computed).

**Stage 3: control the format.** Keep only four-option tasks (LogiQA and ARC, $n = 500$) and re-probe. The mode probe remains "near-perfect," with no exact figure given. This is the stage I find most informative: option count cannot be the explanation, so vocabulary, domain and style differences between a logic-puzzle benchmark and a science benchmark are already enough.

![Bar chart of the audit: mode and source probes at 100% on raw states, the reported option-count probe at 33.3% next to the author-computed best possible 71.6%, the four-choice-only probe near-perfect, and both residual probes at about 33.5% against a 33.3% chance line](/imgs/blogs/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta-2.webp)

**Stage 4: residualize and re-probe.** Build a format feature vector for every task, fit a Ridge regression from format to hidden state, and keep only what format cannot predict:

$$
f_i = \left[\, \mathrm{source}_{\text{one-hot}},\; n_{\text{options}},\; \lvert y_i \rvert \,\right], \qquad r_i = h_i^{(\ell^*)} - \hat{h}_i^{(\ell^*)}
$$

Here $f_i$ concatenates a one-hot code for the dataset, the option count, and $\lvert y_i \rvert$, the length of the generated response. $\hat{h}_i$ is the Ridge prediction of the hidden state from $f_i$, and $r_i$ is the residual. Both probes on $r_i$ fall to about 33.5% against a 33.3% chance level.

| Probe target | Raw states | Residual states |
| --- | --- | --- |
| Reasoning mode (D/I/A) | 100.0% | about 33.5% |
| Dataset source | 100.0% | about 33.5% |
| Chance | 33.3% | 33.3% |

### Why the residual result is weaker than it looks

Here the geometry deserves a careful look. Regressing a vector on a one-hot indicator of its class subtracts that class's mean. With ordinary least squares, the residuals of every class average to exactly zero; Ridge shrinks this slightly but leaves the same picture.

![Vector sketch: a hidden state is split into the part predicted from the format subspace and a perpendicular residual; a side note says the source one-hot equals the reasoning label, so subtracting it removes each class mean and a probe on the residual falls to chance by construction](/imgs/blogs/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta-4.webp)

But the source one-hot *is* the reasoning label. So Stage 4 removes the class means of the very label being probed, and a linear classifier that relies on mean differences is left with nothing to use. A residual probe at chance is therefore close to guaranteed, whether or not the model has any reasoning-specific structure.

The authors concede the point in their limitations: the residualization is "conservative" and may remove genuine signal alongside format, and the gentler variant (regressing out only option count and length) is left to future work. I would put it more strongly. Stage 4 cannot distinguish "all format" from "format plus reasoning," because any reasoning signal aligned with the class means gets subtracted too. The real evidence for the format story is Stage 3 and the behavioral tests that follow.

**When this audit fails.** If you ever have a dataset where every reasoning mode shares a source, Stage 1 and Stage 4 become meaningful. Without that, only within-source or format-matched comparisons can separate the hypotheses.

## Technique 3: does the model actually reason differently? Trace-anchor agreement

The probe asks what the hidden state encodes. This test asks what the model *does*, independently of any probe.

**The mechanism.** The authors write one anchor description per mode. The deductive anchor talks about applying known rules to reach necessary conclusions; the inductive anchor about generalizing from examples; the abductive anchor about weighing competing explanations. They embed each anchor and each generated reasoning trace with the model's last-layer hidden state, then assign every trace to the anchor with the highest cosine similarity:

$$
\hat{m}(t) = \arg\max_{m \in \{D, I, A\}} \frac{e(t) \cdot e(a_m)}{\lVert e(t) \rVert \, \lVert e(a_m) \rVert}
$$

Here $t$ is a trace, $a_m$ is the anchor for mode $m$, and $e(\cdot)$ is the embedding. If the model really changes strategy by task type, the assigned mode should match the intended mode much more often than the chance rate of one in three.

**What they found.** Overall agreement is 42.5%, against 33.3% by chance. Per mode it is 43.2% for deductive, 23.1% for inductive and 61.8% for abductive. Weighting those by the correct-answer counts gives $(183 \times 0.432 + 234 \times 0.231 + 228 \times 0.618) / 645 \approx 42.5\%$, so the headline number is internally consistent (author-computed).

![Figure 4 from Sahoo et al. (2026): traces projected into a reasoning-mode simplex show weak clustering (left), agreement with the intended mode is 43.2% deductive, 23.1% inductive and 61.8% abductive (middle), and dominant-mode scores are broadly spread (right)](/imgs/blogs/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta-fig3.webp)

The authors read this as a uniform reasoning strategy: the model gets 86% of problems right but does not visibly switch styles. The left panel supports a mild version of that: the projected traces lie along one curve with all three colors interleaved.

**When it fails.** The test has three weak points, and the paper names the first. Cosine similarity to a hand-written paragraph is a blunt instrument that may miss subtle differences in reasoning. The embeddings come from the same model's hidden states, which this very paper shows are dominated by format, so trace embeddings could cluster by surface style rather than strategy. And 42.5% is still above chance; the abductive traces in particular match their anchor 61.8% of the time, which is not nothing.

## Technique 4: causal steering with random-direction controls

**The problem.** Even a format-driven geometry might still be *used*. If pushing a hidden state along the direction from one mode's centroid to another changes behavior in a mode-specific way, the geometry would have a functional role.

**The mechanism.** For a source mode $s$ and target mode $t$, the steering direction is the normalized difference of their centroids, added at every position through a forward hook at layer $\ell^*$:

$$
\hat{v}_{s \to t} = \frac{\mu_t - \mu_s}{\lVert \mu_t - \mu_s \rVert}, \qquad \tilde{h}_i = h_i + \alpha^* \hat{v}_{s \to t}
$$

The strength $\alpha^*$ is picked by a coherence sweep: 15 log-spaced values, scored by mean token log-probability on 5 held-out wrong tasks, with a threshold from Otsu's method. The steered pair was inductive toward abductive, chosen from which modes the wrong answers and right answers tended to show.

**The control.** The contribution the authors stress most is the null baseline. They draw 20 random directions from a standard Gaussian, normalize each to unit length, and apply them at the same layer with the same $\alpha^*$. The empirical p-value uses a Laplace correction:

$$
p = \frac{k + 1}{N_{\text{rand}} + 1}
$$

where $k$ counts random directions that match or beat the targeted direction and $N_{\text{rand}} = 20$.

![Figure 5 from Sahoo et al. (2026): steering recovers 40.0% of 15 previously wrong tasks (first panel), the post-steering mode distribution (second), the coherence sweep that sets the steering strength (third), and the histogram of 20 random directions against the targeted 40.0% (fourth)](/imgs/blogs/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta-fig4.webp)

**What they found.** On 15 previously wrong tasks, targeted steering makes 40.0% of them correct, which is 6 tasks. Random directions average 31.7%. The p-value is 0.286, and the paper reports Cohen's $d$ below 0.5.

### Reading the null distribution

With 15 tasks, accuracy recovery can only take values in steps of one fifteenth: 20%, 26.7%, 33.3%, 40% and so on. Reading the histogram in the paper's Figure 5, the 20 random directions fall as 1 at 20%, 8 at 26.7%, 6 at 33.3% and 5 at 40%. That reproduces the 31.7% mean exactly, and it means five random directions *tie* the targeted one (author-computed from the plot).

![Dot strip of the 20 random directions over the possible recovery values 20, 26.7, 33.3 and 40 percent, with the targeted direction at 40% sitting beside five random directions that tie it, a dashed random-mean line at 31.7%, and the p-value of 0.286 written out](/imgs/blogs/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta-3.webp)

So $p = (5 + 1)/(20 + 1) \approx 0.286$, which the limitations section states in the same form. A centroid direction that carries mode-specific meaning should beat almost every random direction, and this one does not beat a quarter of them. Whatever helps those six tasks, it is the size of the push, not its direction.

The conflict-injection test points the same way. Adding two steering vectors toward different modes at once collapses coherence in 100% of cases, and so does adding two random unit vectors. When targeted and random perturbations produce identical failure, the effect is about magnitude.

**When it fails.** Fifteen tasks is a very small sample; the minimum detectable gap is a whole task, about 6.7 points. A p of 0.286 is absence of evidence, not evidence of absence, and the paper's own wording ("confirming ... not causally linked") is stronger than the data. The appendix also reports that early-layer steering moves the mode-shift metric more than layer-32 steering, which suggests layer 32 might simply be a readout surface where any intervention is weak.

## Results at a glance

| Analysis | Key number | What it supports |
| --- | --- | --- |
| Layer-wise probe | 100% at layer 32; 94.5% averaged over early layers | Mode is linearly readable everywhere, which is suspicious |
| Source probe | 100% | Label and source are indistinguishable |
| Option-count probe | 33.3% reported; 71.6% achievable (author-computed) | Two-versus-four options is an easy cue, under-reported |
| Four-option-only probe | near-perfect | Domain and style alone suffice to separate |
| Residual probes | about 33.5% each | Consistent with format, but near-guaranteed by construction |
| Trace-anchor agreement | 42.5% vs 33.3% | Behavior barely tracks the intended mode |
| Targeted vs random steering | 40.0% vs 31.7%, p = 0.286 | Centroid direction no better than random |
| Conflict injection | 100% collapse, targeted and random | Effects are magnitude-driven |

**What is load-bearing and may not transfer.** The thinking mode is off, so this is a statement about non-thinking Qwen3-14B. The paper argues this makes its result a lower bound, since thinking traces would add more mode-specific surface structure, not less. Everything also hinges on three specific benchmarks; a different trio with more similar formats could shrink the confound, which is exactly the experiment the authors recommend.

## Critique

**What is strong.** The paper turns a vague worry into a checklist anyone can run in an afternoon: report a source probe next to every label probe, try a format-matched subset, and put a random-direction baseline next to every steering result. The random-direction control in particular is underused in steering papers, and seeing it neutralize a plausible-looking 40% recovery is persuasive. The writing is also honest about its own design, flagging the imperfect benchmark-to-mode mapping and the conservative residualization.

**What is weak.**

- **Stage 4 is close to circular.** Residualizing on the source one-hot removes the class means of the label, so the chance-level result says little about whether any reasoning signal existed. The headline "reduces accuracy to chance" leans on the least diagnostic test in the paper.
- **The option-count number is wrong or degenerate.** A single feature that isolates one class exactly should reach about 71.6% on this sample (author-computed), not 33.3%.
- **Stage 3 lacks a number.** "Near-perfect" on the four-option subset is the most useful result and gets no exact accuracy or confidence interval.
- **Tiny causal sample.** Fifteen steered tasks, one mode pair, and a Table 2 that prints "31.7% ± CI" without the interval. The coherence-sweep panel also appears to pick $\alpha^* = 147.22$ near the top of its swept range, which deserves a sentence.
- **Probing the trace with the same hidden states.** Trace-anchor agreement uses the model's own last-layer embeddings, which inherit the format confound the paper is warning about.
- **Some conclusions outrun the evidence.** "Uniform strategy" is plausible but rests on a blunt similarity test with above-chance agreement, and no-difference results from n = 15 are not confirmations.

**The missing ablation.** Probe *within* one benchmark. LogiQA 2.0 tags its questions by reasoning subtype, so a probe for subtypes within a single source and format would test for reasoning structure without any source confound at all. The authors list this as future work; it is the experiment that would actually answer the title's question.

**What would change my mind.** If a probe trained on format-matched data (same template, same option count, similar length) still separated reasoning modes well above chance, and a centroid steering direction beat at least 19 of 20 random directions on a few hundred tasks, I would accept that Qwen3-14B carries mode-specific structure. Conversely, if within-LogiQA subtype probes also sat at chance, the uniform-strategy reading would become much stronger.

## Where this sits in the series

The paper is a sibling of [Observable Patterns Are Not Explanations](/blog/paper-reading/ai-interpretability/observable-patterns-are-not-explanations-a-causal-geometric-analysis-of-latent-r), which finds that decodable "reasoning" patterns in latent reasoning models also appear in matched controls. Both papers say the same thing from different sides: an observation that a control can reproduce is not an explanation.

On the probing side, [Are Sparse Autoencoders Useful? A Case Study in Sparse Probing](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing) is a good companion for how strong baselines change what a probe result means. And for a geometric reading of hidden states that does build in its own controls, see [The Geometry of Ignorance](/blog/paper-reading/ai-interpretability/the-geometry-of-ignorance-detecting-suppressed-knowledge-in-llms-through-activat).

The practical takeaway fits on a sticky note. Before you claim a probe found a concept, ask what else is perfectly correlated with your label, probe for that too, and give every steering vector a crowd of random rivals to beat.

## References

- Sahoo, S., Jain, V., Chadha, A., and Chaudhary, D. (2026). *Linear Probes Detect Task Format, Not Reasoning Mode in Language Model Hidden States.* Proceedings of the 6th Workshop on Trustworthy NLP (TrustNLP 2026), pages 227–239. https://aclanthology.org/2026.trustnlp-main.12/ (read from the ACL Anthology PDF).
- Code: https://github.com/SubramanyamSahoo/Linear-Probes-Detect-Task-Format-Not-Reasoning-Mode
- Hewitt, J. and Liang, P. (2019). *Designing and Interpreting Probes with Control Tasks.* EMNLP-IJCNLP.
- Alain, G. and Bengio, Y. (2018). *Understanding Intermediate Layers Using Linear Classifier Probes.*
- Facco, E., d'Errico, M., Rodriguez, A., and Laio, A. (2017). *Estimating the Intrinsic Dimension of Datasets by a Minimal Neighborhood Information.* Scientific Reports 7, 12140.
- Turner, A. M. et al. (2024). *Steering Language Models with Activation Engineering.*
- Liu, H. et al. (2023). *LogiQA 2.0: An Improved Dataset for Logical Reasoning in Natural Language Understanding.* IEEE/ACM TASLP 31.
- Clark, P. et al. (2018). *Think You Have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge.* arXiv:1803.05457.
- Bhagavatula, C. et al. (2020). *Abductive Commonsense Reasoning.* arXiv:1908.05739.
