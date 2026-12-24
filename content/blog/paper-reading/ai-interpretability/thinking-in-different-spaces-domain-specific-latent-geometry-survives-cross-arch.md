---
title: "Thinking in Different Spaces: Translating One LLM's Hidden State Into Another's, and Why the Map Only Works Inside One Domain"
date: "2026-12-25"
publishDate: "2026-12-25"
description: "How a single ridge-regression matrix translates a teacher LLM's residual stream into a smaller student's coordinates, how overwriting the student's state with that translation flips wrong answers to right ones, and why the same matrix collapses to a deeply negative R² the moment you change from trivia to arithmetic."
tags: ["paper-reading", "interpretability", "representation-geometry", "activation-steering", "cross-model-alignment", "model-stitching", "residual-stream", "ridge-regression", "linear-representation-hypothesis", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Thinking in Different Spaces: Domain-Specific Latent Geometry Survives Cross-Architecture Translation"
  authors: "Marcus Armstrong, Navid Ayoobi, Arjun Mukherjee"
  venue: "EMNLP 2026 (main conference, pages 8004–8017; read from the ACL Anthology PDF)"
  url: "https://aclanthology.org/2026.emnlp-main.348/"
---

> [!tldr]
> - **Claim.** Independently trained LLMs from different families hold their internal states in geometries that one affine map can line up. A ridge fit of $h_S \approx W h_T + b$ explains a sizeable share of the student's variance.
> - **The intervention.** At generation time, the authors overwrite a single layer of the student's residual stream with a blend of its own state and the translated teacher state. On questions the teacher got right and the student got wrong, this flips 14.0% to 50.0% of TruthfulQA answers and 8.5% to 43.3% of GSM8K answers to correct, with no weight update.
> - **The surprising result.** How well the map fits does not predict how well it steers ($r = -0.071$). A pure rotation does worse than a shuffled-label control.
> - **The domain wall.** A map fit on trivia and applied to arithmetic scores mean $R^2 = -3.831$; the reverse scores $-1.729$. All 20 pairs fail; the authors read this as "orthogonal" domain subspaces.
> - **Where it is thin.** There is no random-direction injection control, the headline correction rates are maxima over 128 configurations, the abstract's $R^2 \approx 0.50$ does not match the paper's own tables, and a negative transfer $R^2$ is explained by a mean shift just as well as by orthogonality.

Most interpretability work treats a model as an island. The question this EMNLP 2026 paper asks is more ambitious: if two models were trained by different labs, on different data mixes, with different widths and depths, is a thought inside one of them legible to the other?

The authors' test is blunt and practical. Take a big "teacher" model that answers a question correctly and a small "student" that answers it wrong. Read the teacher's hidden state, translate it into the student's coordinate system with one matrix, write it into the student's residual stream, and see whether the student now answers correctly.

My short verdict: the steering effect looks real, the "orthogonal subspaces" interpretation is stronger than the evidence, and a few numbers in the paper disagree with each other.

## The setup: five teachers, four students, two domains

The experimental matrix is a full cross of five teachers and four students, so 20 pairings. Teachers are Meta-Llama-3-70B-Instruct (loaded in 4-bit NF4), Meta-Llama-3-8B-Instruct, Mistral-7B-Instruct-v0.3, Gemma-2-9B-it and Granite-8B-code-instruct. Students are Llama-3.2-1B-Instruct, Qwen2.5-1.5B-Instruct, Gemma-2-2B-it and Phi-3-mini-4k-instruct.

Two benchmarks stand for two "reasoning domains". TruthfulQA (817 questions) probes factual recall and common misconceptions. GSM8K (1,319 test questions) is grade-school multi-step arithmetic. Both use the prompt `Question: {question} Answer:` with greedy decoding, so every output is deterministic.

| Knob | Values swept | Count |
| --- | --- | --- |
| Teacher × student | 5 × 4 | 20 pairings |
| Teacher layer $l_T$, student layer $l_S$ (relative depth) | 0.25, 0.50, 0.75, 0.90 each | 16 combinations |
| Intervention strength $\alpha$ | 0.25, 0.5, 0.8, 1.0, 2.0, 3.0, 5.0, 10.0 | 8 values |
| Total | | 2,560 conditions |

Everything runs on one A100 80GB: teacher activations are cached to CPU before the student loads, so the two models never share memory.

## Technique 1: affine compatibility

### The problem

Two models trained on overlapping text should learn the same regularities of language, because those regularities belong to the data, not the model. But each model is free to store them in its own basis. The spaces do not even share a dimension: Llama-3-8B has $d_T = 4096$, while the students have $d_S \le 2048$.

### The analogy

Think of two city maps drawn by different cartographers. One map is rotated so north points up-left, drawn at a different scale, and has its origin at a different landmark. A transparency that rotates, stretches and slides one map lays it over the other, but it cannot bend one neighborhood without bending the rest.

### The mechanism and the math

The authors call this assumption *affine compatibility*: the student's hidden state is approximately an affine function of the teacher's.

$$
h_S \approx W h_T + b
$$

Here $h_T \in \mathbb{R}^{d_T}$ is the teacher's hidden state at its final token, $h_S \in \mathbb{R}^{d_S}$ is the student's hidden state for the same prompt, $W \in \mathbb{R}^{d_S \times d_T}$ captures rotation, scaling and shear, and $b \in \mathbb{R}^{d_S}$ absorbs the difference in mean activation between the two spaces.

The map is linear on purpose: a nonlinear adapter could warp each region independently and "align" almost anything, while one matrix applies the same operation to every concept.

![Illustrative sketch: the same concepts in teacher and student space differ by rotation, stretch and offset; an affine map recovers all three, a rotation alone does not](/imgs/blogs/thinking-in-different-spaces-domain-specific-latent-geometry-survives-cross-arch-1.webp)

The figure above is the mental model. Before fitting, each teacher vector is L2-normalized so the map learns direction rather than magnitude, which the authors treat as an architectural artifact:

$$
\tilde{h} = \frac{h}{\lVert h \rVert_2}
$$

Then $W$ is fit by ridge regression over a matrix of paired activations. Stack the $n$ normalized teacher vectors as rows of $H_T \in \mathbb{R}^{n \times d_T}$ and the matching student vectors as rows of $H_S \in \mathbb{R}^{n \times d_S}$:

$$
\min_{W} \; \lVert H_S - H_T W \rVert_F^2 + \lambda \lVert W \rVert_F^2, \qquad \lambda = 0.1
$$

$\lVert \cdot \rVert_F$ is the Frobenius norm (the square root of the sum of squared entries), and the intercept term gives the $b$ of the affine form. Note that the regression is written with $W$ acting on the right of row vectors, so this $W$ is the transpose of the one in the first equation. The fit uses the full 817 TruthfulQA questions with a 70/30 train/test split, and every $R^2$ is reported on the held-out 30%.

### A tiny worked example

Take a toy 2D case (my numbers, not the paper's). Two teacher concepts sit at $(1, 0)$ and $(0, 1)$. In the student, the same concepts sit at $(0, 2)$ and $(-0.5, 0)$ plus an offset of $(3, 3)$, so they land at $(3, 5)$ and $(2.5, 3)$. The student space is rotated by 90 degrees, stretched by 2 along one axis and squashed by half along the other, and shifted.

An affine map recovers this exactly: $W = \begin{pmatrix} 0 & -0.5 \\ 2 & 0 \end{pmatrix}$ and $b = (3, 3)$. A pure rotation can match the turn but must keep both lengths equal to 1 and cannot add the offset. The first target sits 5.8 units from the origin, so a unit vector can get no closer than 4.8 units to it. That gap is what the next section measures.

### When it fails

The assumption is about shape, not content: a concept one model lacks cannot be mapped. And a $W$ fit on one dataset only certifies the region that dataset visits, which turns out to be the whole story of the last result.

## Technique 2: three controls on the map

High-dimensional regressions can fit structure unrelated to meaning, such as typical norms or a shared mean direction. The paper runs three controls, all at $l_T = l_S = 0.75$.

- **Permutation control.** Shuffle the rows of $H_S$ so teacher and student vectors no longer correspond, then fit the same ridge model. Any $R^2$ here comes from marginal statistics, not semantics.
- **Sparsity control.** Replace the L2 penalty with an L1 (Lasso) penalty, $\lambda = 0.0001$. If shared meaning lived in a handful of dimensions, Lasso would find them.
- **Rotation control.** Fit orthogonal Procrustes: $W^{*} = UV^{\top}$ from the SVD of the cross-covariance $H_S^{\top} H_T$. This forbids any scaling or shear.

| Mapping | Constraint | TruthfulQA $R^2$ | GSM8K $R^2$ |
| --- | --- | --- | --- |
| Ridge | L2, dense | 0.343 | 0.256 |
| Procrustes | rotation only | −0.557 | −1.290 |
| Lasso | L1, sparse | 0.014 | n/a |
| Permutation | L2, shuffled pairs | −0.274 | −0.218 |

*Table 2 of the paper, averaged over all 20 pairings.*

Two readings follow. First, the L1 collapse to 0.014 says the shared signal is spread across the whole activation vector.

Second, the Procrustes result is the most interesting number in the table. Rotation alone scores *below the shuffled control*. The authors conclude the two spaces are "affinely compatible but not rotationally compatible". That puts the paper in tension with [Plato's Key](/blog/paper-reading/ai-interpretability/platos-key-shared-geometry-language-models), which argues that a rotation is enough to let one frozen LLM use another's hidden state.

My reading (the paper does not test this) is that much of the Procrustes penalty is about scale and offset, not angle. The inputs are unit-normalized while the student targets are not, and Procrustes has no bias term. As in the toy example, a rotation of unit vectors cannot reach targets at a different radius and center, which says little about whether the *angular* structure matches. A Procrustes fit on centered and normalized targets would separate the two explanations.

## Technique 3: where to read and where to write

### The problem

The teachers have 32 to 80 layers and the students 16 to 32.

### The mechanism

The paper parameterizes depth as a fraction $l \in [0, 1]$, following the probing picture of syntax low, semantics mid, task outputs high.

The authors' hypothesis is a *semantic handoff*: extract from a deep teacher layer ($l_T \approx 0.90$), where the answer is fully resolved, and inject into a mid-to-late student layer ($l_S \approx 0.75$), where the student is turning semantics into vocabulary. Too early and later layers overwrite the injection; too late and the decoding computation is bypassed.

![Figure 3 from Armstrong et al. (2026): peak correction rate over the 4 × 4 grid of teacher and student depths for Granite-8B → Phi-3-Mini on TruthfulQA](/imgs/blogs/thinking-in-different-spaces-domain-specific-latent-geometry-survives-cross-arch-fig3.webp)

Reading the teacher deeper helps monotonically from 0.25 to 0.90. The student's injection depth matters much less: the best cells at $l_T = 0.90$ appear at both $l_S = 0.75$ and $l_S = 0.90$. The appendix repeats this for the six pairings where depth matters most: deep teacher extraction is reliable, the student target is not.

### When it fails

On GSM8K the teacher-depth gradient is weaker, and shallower teacher layers compete (the authors' Appendix G, for Gemma-9B → Qwen-1.5B). The grid has only four points per axis, so a narrow optimum between 0.50 and 0.75 would be invisible.

## Technique 4: the α dial

### The problem

How hard do you push the translated vector in? Too gently and the student's momentum wins; replace the state outright and later layers see a vector at an alien position.

### The mechanism and the math

The intervention is a weighted combination of the student's state and the projected teacher state:

$$
h_{\text{final}} = (1 - \alpha)\, h_{\text{student}} + \alpha\, (W h_T)
$$

For $\alpha \in (0, 1)$ this interpolates. At $\alpha = 1$ the student's state is replaced. Above 1 the formula extrapolates, and rearranging at $\alpha = 2$ shows what that means:

$$
h_{\text{final}} = W h_T + \left( W h_T - h_{\text{student}} \right)
$$

The second term is the vector from the student's state to the teacher's. So $\alpha = 2$ goes to the teacher's position and then keeps going the same distance again, actively pushing away from what the student had. The authors call this error negation.

In practice there is a magnitude problem: the translated vector and the student's state can have very different norms. The implementation therefore rescales the projection to the student's current norm before blending:

$$
h_{\text{final}} = (1 - \alpha)\, h_{\text{student}} + \alpha\, \hat{h}_S \cdot \lVert h_{\text{student}} \rVert_2, \qquad \hat{h}_S = W \tilde{h}_T + b
$$

![The α dial: every setting is a point on one line from the student's state through the translated teacher state](/imgs/blogs/thinking-in-different-spaces-domain-specific-latent-geometry-survives-cross-arch-2.webp)

### A tiny worked example

Let the student state be $h = (1, 0)$ and the rescaled teacher vector be $\hat{h} = (0.6, 0.8)$, both of length 1 (my numbers).

| $\alpha$ | $h_{\text{final}}$ | Length | Cosine with student | Cosine with teacher |
| --- | --- | --- | --- | --- |
| 0.25 | (0.90, 0.20) | 0.92 | 0.98 | 0.76 |
| 1.0 | (0.60, 0.80) | 1.00 | 0.60 | 1.00 |
| 2.0 | (0.20, 1.60) | 1.61 | 0.12 | 0.87 |

At $\alpha = 0.25$ the state stays almost entirely the student's (cosine 0.98) and leans a little toward the teacher. At $\alpha = 2$ the vector is 61% longer than anything the next layer normally sees, and it has swung past the teacher's direction. That inflation is one plausible reason large $\alpha$ wrecks generation: the next layers' LayerNorm and attention patterns were never trained on such states. This is my reasoning, not an experiment in the paper.

### What the sweep shows

![Figure 2 from Armstrong et al. (2026): mean TruthfulQA correction rate as a function of α for each student, averaged over teachers and layers; dashed line at α = 1](/imgs/blogs/thinking-in-different-spaces-domain-specific-latent-geometry-survives-cross-arch-fig2.webp)

The best $\alpha$ is a property of the student, not a universal constant. Phi-3-Mini peaks sharply at $\alpha = 0.25$ (mean correction 26.5%) and drops below 10% for every $\alpha \ge 0.8$. Llama-1B is nearly flat, tolerating a broad range, and accounts for most of the cases where extrapolation wins.

Across all TruthfulQA configurations, the optimum lies in the interpolation regime ($\alpha \le 1$) 80.6% of the time, with a median optimal $\alpha$ of 0.5. There is a consistent dip at $\alpha \in \{0.8, 1.0\}$, which says full replacement is usually worse than partial blending. On GSM8K the picture is starker: $\alpha = 0.25$ is optimal in 99.4% of configurations, and the mean correction rate is 0.0% for every $\alpha \ge 0.8$. Arithmetic states tolerate almost no displacement.

## Results: steering works across every pairing

For each pairing and layer combination, the *opportunity set* is the questions the teacher answered correctly and the student answered wrong. The correction rate $\Delta$ is the percentage of that set the intervention flips to correct. TruthfulQA counts a hit if the best answer or any listed correct answer appears as a substring of the output; GSM8K checks the numeric answer.

![Figure 1 from Armstrong et al. (2026): peak TruthfulQA correction rate Δ across the 5 × 4 teacher and student matrix, each cell maximized over layers and α](/imgs/blogs/thinking-in-different-spaces-domain-specific-latent-geometry-survives-cross-arch-fig1.webp)

| Metric | TruthfulQA | GSM8K |
| --- | --- | --- |
| Peak $\Delta$, lowest pair | 14.0% (Gemma-9B → Llama-1B) | 8.5% |
| Peak $\Delta$, highest pair | 50.0% (Granite-8B → Phi-3-Mini) | 43.3% (Gemma-9B → Qwen-1.5B) |
| Mean peak $\Delta$ over 20 pairs | 25.2% | 25.5% |
| Optimal $\alpha$ in interpolation regime | 80.6% of configs | 99.4% at $\alpha = 0.25$ |

*Numbers from Section 5.4, Section 5.6 and Figures 1 and 4.*

Every pairing shows a nonzero correction. Oddly, the code-specialized Granite teacher produces the best TruthfulQA cell, and the Llama-70B teacher underperforms Llama-8B. The authors blame two factors: squeezing $d_T = 8192$ into $d_S \le 2048$ loses information, and 4-bit quantization adds rounding noise to the extracted activations. Neither is tested directly.

### Fit quality does not predict steering

The correlation between a pairing's $R^2$ and its $\Delta$ is $r = -0.071$. The authors read this as "directional accuracy matters more than variance explained": a projection pointing the right way beats one that fits the whole target distribution. That reading is consistent with the norm-rescaling step, which throws away magnitude before injection.

It also fits a less flattering story (see the critique): if part of $\Delta$ comes from perturbation alone, it would not track fit quality either.

### Steerability inverts across domains

![Figure 4 from Armstrong et al. (2026): peak GSM8K correction rate Δ across the same 5 × 4 matrix](/imgs/blogs/thinking-in-different-spaces-domain-specific-latent-geometry-survives-cross-arch-fig4.webp)

Compare the two matrices student by student and the rankings flip. Phi-3-Mini is the most steerable student on TruthfulQA (peak 50.0%) and the least steerable on GSM8K (peak 23.7%). Llama-1B is the hardest to steer verbally (peak 16.7%) and one of the easiest mathematically (peak 40.5%).

The authors' interpretation is that steerability is a property of how each model organizes a *particular* reasoning subspace, not of its overall plasticity. They credit Phi-3-Mini's verbal steerability to its synthetic training corpus. Both are hypotheses without a tested mechanism.

## The double dissociation

This is the result the title is built on. For each of the 20 pairings at $l_T = l_S = 0.75$, train a projection on 200 in-domain questions, evaluate it on 100 held-out questions from the *other* domain, in both directions.

![Held-out R² by student, averaged over the five teachers (author-computed from the paper's Table 4)](/imgs/blogs/thinking-in-different-spaces-domain-specific-latent-geometry-survives-cross-arch-3.webp)

| | TQA in-domain | TQA → GSM | GSM in-domain | GSM → TQA |
| --- | --- | --- | --- | --- |
| Mean $R^2$ (20 pairs) | 0.343 | −3.831 | 0.256 | −1.729 |
| Min $R^2$ | 0.278 | −8.170 | 0.176 | −3.227 |
| Max $R^2$ | 0.446 | −1.807 | 0.351 | −1.081 |

*Table 3 of the paper.*

Every in-domain map explains some variance; every transferred map is far below zero. Recall the definition, with $y_i$ the true student activations, $\hat{y}_i$ the predictions and $\bar{y}$ the target mean:

$$
R^2 = 1 - \frac{\sum_i \lVert y_i - \hat{y}_i \rVert^2}{\sum_i \lVert y_i - \bar{y} \rVert^2}
$$

A score of zero means "as good as always predicting the mean". A score of $-3.8$ means the transferred map's squared error is 4.8 times that of the trivial predictor. The worst cell (Granite-8B → Qwen-1.5B, trivia to math) reaches $-8.170$.

Averaged over teachers (my arithmetic from Table 4), Qwen-1.5B sits at $-8.05$ for trivia-to-math transfer, while Llama-1B, Gemma-2B and Phi-3-Mini sit between $-1.9$ and $-2.8$. The paper notes Qwen is roughly twice as extreme in both directions and suggests its domains have "sharper geometric boundaries".

![Figure 11 from Armstrong et al. (2026): transfer R² over all 16 teacher and student depth combinations for Mistral-7B → Qwen-1.5B; left, trivia map applied to math; right, math map applied to trivia](/imgs/blogs/thinking-in-different-spaces-domain-specific-latent-geometry-survives-cross-arch-fig11.webp)

To check that the fixed depth was not special, the authors sweep all 16 depth combinations for one pair. Transfer fails in 16 of 16 cells in both directions. The size of the failure depends mostly on the student's depth: mid-network injection ($l_S = 0.50$) gives the worst trivia-to-math transfer (mean $-11.5$, range $-11.0$ to $-11.9$), and late injection ($l_S = 0.90$) the mildest (mean $-3.1$).

### What a negative R² does and does not tell you

The paper calls this "manifold orthogonality" and says the worst map points student activations "nearly maximally opposed" to correct math representations. $R^2$ cannot support either phrase on its own. It is a squared-error ratio; it does not measure angles between subspaces.

A simple mean shift reproduces the numbers (this is my analysis, not the paper's). Suppose the trivia map is perfect up to its intercept, but GSM8K prompts sit at a different average point in the student's space than TruthfulQA prompts. Then every transferred prediction is off by the shift $m$, and with per-dimension target variance $\sigma^2$:

$$
R^2 \approx 1 - \frac{\sigma_{\text{res}}^2 + \lVert m \rVert^2 / d_S}{\sigma^2}
$$

With no residual error at all, reaching $R^2 = -3.83$ needs an average per-dimension shift of about $\sqrt{4.83} \approx 2.2$ standard deviations. For math versus trivia prompts that is entirely plausible, and the bias $b$ alone would carry it.

The test that would separate the two stories is cheap: recompute transfer $R^2$ after centering each domain's targets, or report the cosine between in-domain and cross-domain predictions. If the shape still fails after centering, orthogonality gains support. If centering rescues most of it, the "domain wall" is a calibration wall. The paper's conclusion that "a projection matrix must be trained on data representative of the target domain" holds either way. The geometric story is what is underdetermined.

A smaller confound: the dissociation maps are fit on only 200 questions with $d_T \ge 4096$, so the ridge solution lives in the span of 200 teacher vectors and has no reason to behave on inputs pointing elsewhere.

## Inconsistencies worth knowing

Reading the paper closely turns up several numbers and labels that do not agree.

| Where | What it says | What conflicts |
| --- | --- | --- |
| Abstract, Section 5.2 | Mean $R^2 \approx 0.50$ (TruthfulQA), $\approx 0.40$ (GSM8K) "across all pairings and layer combinations" | Tables 2 and 3 report means of 0.343 and 0.256; Figure 5's per-pair maxima are 0.62 to 0.68. No reported table gives 0.50 or 0.40 |
| Table 1 | Mistral-7B-Instruct-v0.3 listed as "MoE" | That model is dense; the MoE models are Mixtral. Appendix C builds an interpretation on "Mistral's MoE representations" |
| Section 4.3 | Procrustes satisfies $W^{*\top} W^{*} = I_{d_S}$ | With $W^{*} \in \mathbb{R}^{d_S \times d_T}$ and $d_S \lt d_T$ the identity that holds is $W^{*} W^{*\top} = I_{d_S}$ |
| Section 5.6 | 25.5% vs 25.2% are "statistically indistinguishable" | No test or interval is reported |

None sinks the main finding, but anyone citing a headline should use the tables: about a third of the variance for verbal, a quarter for arithmetic.

## Critique

**What is strong.** The experimental matrix is honest in scope: 20 pairings across four families, two domains, a full grid of depths and strengths, deterministic decoding and deterministic metrics. The permutation and Lasso controls are the right ones for a regression claim. The steerability rank inversion is a genuinely surprising observation.

**What is weak.** The biggest gap is a missing control on the behavioral side. The opportunity set is, by construction, questions the student gets wrong. Any perturbation of the residual stream changes greedy outputs, and TruthfulQA's substring match accepts any of several correct answers. The paper never injects a random unit vector, or a translated vector from a *different* question, at the same norm and $\alpha$. Without that baseline we cannot tell how much of a 25% correction rate is the teacher's meaning and how much is a shaken student landing on the right string. The near-zero correlation between $R^2$ and $\Delta$ is exactly what you would see if a meaningful fraction were noise.

Second, the headline $\Delta$ values are peaks: the maximum over 16 depth combinations and 8 strengths, chosen on the same questions they are reported on. A maximum over 128 noisy estimates is biased upward, and the opportunity set sizes, which set that noise level, are not reported.

**What I would want added.** Held-out selection of $l$ and $\alpha$, a centered Procrustes fit, and a third domain.

**What would change my mind.** If a matched-norm random injection produced correction rates near zero while translated vectors held at around 25%, I would accept that the teacher's meaning is doing the work. If centered transfer $R^2$ stayed strongly negative and the cosine between domain-specific maps stayed near zero, I would accept "orthogonal subspaces" as more than a mean shift.

For context on the wider question, the [Platonic Representation Hypothesis](/blog/paper-reading/ai-interpretability/position-the-platonic-representation-hypothesis) argues models converge on a shared model of the world, and [vec2vec](/blog/paper-reading/ai-interpretability/harnessing-the-universal-geometry-of-embeddings) translates embeddings between models without any paired data. This paper's qualifier: whatever is shared, a linear dictionary for it is learned one domain at a time.

## References

- Armstrong, M., Ayoobi, N., Mukherjee, A. (2026). *Thinking in Different Spaces: Domain-Specific Latent Geometry Survives Cross-Architecture Translation.* Proceedings of EMNLP 2026, pages 8004–8017. [https://aclanthology.org/2026.emnlp-main.348/](https://aclanthology.org/2026.emnlp-main.348/) (PDF: [https://aclanthology.org/2026.emnlp-main.348.pdf](https://aclanthology.org/2026.emnlp-main.348.pdf)). Code is promised as supplementary material; no public repository is linked in the paper.
- Bansal, Y., Nakkiran, P., Barak, B. (2021). *Revisiting model stitching to compare neural representations.* NeurIPS 2021.
- Schönemann, P. H. (1966). *A generalized solution of the orthogonal Procrustes problem.* Psychometrika 31.
- Sibling posts: [Plato's Key](/blog/paper-reading/ai-interpretability/platos-key-shared-geometry-language-models), [Platonic Representation Hypothesis](/blog/paper-reading/ai-interpretability/position-the-platonic-representation-hypothesis), [vec2vec](/blog/paper-reading/ai-interpretability/harnessing-the-universal-geometry-of-embeddings).
