---
title: "Mitigating Overthinking in Large Reasoning Models via Manifold Steering"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "Why a single 'stop overthinking' direction in a reasoning model's activations stops working when you push it harder, and how projecting that direction onto a 10-dimensional PCA subspace lets Huang et al. cut DeepSeek-R1 distill outputs by up to 71% without losing accuracy."
tags: ["paper-reading", "manifold-steering", "activation-steering", "overthinking", "large-reasoning-models", "difference-in-means", "pca", "representation-geometry", "efficient-reasoning", "interpretability", "neurips-2025"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
image: "/imgs/blogs/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering-fig2.webp"
excerpt: "A difference-in-means direction captures overthinking, but it also carries noise from every dimension the data never constrained. Project it onto the low-dimensional subspace where reasoning activations actually live and the noise goes away."
paper:
  title: "Mitigating Overthinking in Large Reasoning Models via Manifold Steering"
  authors: "Yao Huang, Huanran Chen, Shouwei Ruan, Yichi Zhang, Xingxing Wei, Yinpeng Dong"
  venue: "NeurIPS 2025 (poster); read from the NeurIPS 2025 proceedings PDF"
  url: "https://arxiv.org/abs/2505.22411"
---

> [!tldr]
> **What it claims.** Overthinking in DeepSeek-R1 distilled models (the "wait, let me double-check" loops) is encoded along a direction in the residual stream. Ablating that direction shortens outputs, but only up to a point: past a certain strength the token count bounces back and the model can collapse into gibberish. The authors blame noise in the dimensions the steering vector should never have touched, and fix it by projecting the direction onto the top principal components of the reasoning activations.
>
> **Why it matters.** It is a cheap, training-free intervention: one rank-1 edit at every layer, no probing loop, no auxiliary model.
>
> **Most surprising result.** On GSM8K the R1-1.5B model drops from 2,035 to 593 average tokens (71% fewer) while Pass@1 goes from 76.7% to 77.2%. A direction extracted from math problems also trims 12% to 27% of tokens on code and science QA.
>
> **Where it fails.** Push the strength from 0.3 to 0.5 on R1-7B and tokens fall another 61%, but accuracy falls 17 points. The layer and strength were both tuned on MATH500, which is also a reported test set, and the "theory" mostly restates that a projection removes what it projects out.

Reasoning models are expensive in a specific, annoying way. Ask DeepSeek-R1-Distill-Qwen-7B to convert the point (0, 3) to polar coordinates and it will get the answer, then announce "wait, a second, just to double-check", then remember that "sometimes people use different notations", and spend 1,475 tokens on a problem a student solves in two lines. This is **overthinking**: redundant verification and deliberation that costs latency and sometimes accuracy.

Most fixes live outside the model: Dynasor probes every 32 tokens and stops when confidence crosses a threshold; others route through an auxiliary model. This paper asks instead whether "keep second-guessing" is written down somewhere inside the network, and whether you can erase it. The answer is yes, with a geometric catch that is the real content of the paper.

I read the NeurIPS 2025 proceedings PDF (arXiv 2505.22411 is the same work). Everything below traces to that version unless I flag it as mine.

## Step 1: does overthinking leave a trace in the activations?

Before hunting for a direction you need evidence that the two behaviors are separable at all. The authors build two model-specific datasets from 20k questions sampled from the OpenMathInstruct-2 training set, generating five responses per question per model:

| Set | Rule | What gets encoded |
| --- | --- | --- |
| Redundant | all five responses hit the 16k cap without finishing and contain more than 20 hesitation keywords ("wait", "alternatively") | prompt plus partial response, truncated right at a "wait" |
| Concise | all five responses under 1k tokens, zero hesitation keywords | the prompt only, up to `<think>\n` |

After filtering and manual checking they keep 500 examples per set. For the steering direction they sample 100 from each and drop outliers with an IsolationForest; for the subspace estimate they use all 500.

The quantity being studied is the **residual stream** at the last token. In a decoder-only transformer each token carries a vector that every layer adds to:

$$
h^{(l)}(x_i) = h^{(l-1)}(x_i) + a^{(l)}(x_{1:i}) + m^{(l)}(x_i)
$$

Here $h^{(l)}(x_i) \in \mathbb{R}^d$ is the activation of token $i$ after layer $l$, $a^{(l)}$ is the attention output (which reads earlier tokens through the causal mask), and $m^{(l)}$ is the MLP output. For the final token, $h^{(l)}(x_T)$ summarizes the whole input, so the paper writes it simply as $h^{(l)}(x)$.

![Figure 1 from Huang et al. (2025): 2D PCA of last-token residual activations for redundant (blue) and concise (orange) inputs across layers 1, 5, 10, 15, 20 and 27 of R1-7B](/imgs/blogs/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering-fig1.webp)

The projection tells the story. In layers 1 and 5 the two clouds overlap. By layers 15 to 27 they pull apart into distinct regions. Whatever "this trace is in an overthinking loop" means to the model, it becomes linearly visible in the back half of the network.

## Step 2: the overthinking direction and how to ablate it

**The problem.** You have two clouds of points in a space with thousands of dimensions. You want one arrow that points from "concise" toward "redundant", so you can push activations back the other way.

**The analogy.** Think of two crowds in a field. The cheapest summary of how they differ is the line from one crowd's center of mass to the other's. It ignores everything about the shape of each crowd, which is both its strength (no fitting, no hyperparameters) and, as we will see, its weakness.

**The mechanism.** Difference-in-means, computed per layer:

$$
r^{(l)} = \frac{1}{|D_{\text{redundant}}|} \sum_{x \in D_{\text{redundant}}} h^{(l)}(x) \;-\; \frac{1}{|D_{\text{concise}}|} \sum_{x \in D_{\text{concise}}} h^{(l)}(x)
$$

$D_{\text{redundant}}$ and $D_{\text{concise}}$ are the two sets, $|D|$ is set size, and $r^{(l)} \in \mathbb{R}^d$ is then normalized to unit length. Following Arditi et al.'s refusal work, they pick the single most effective layer $l^*$ and apply its direction $r^{(l^*)}$ at **every** layer and every token position:

$$
h' = h - \alpha \, r^{(l^*)} \big(r^{(l^*)}\big)^{\top} h
$$

The term $(r^{(l^*)})^{\top} h$ is a scalar: how far $h$ reaches along the direction. Multiply it back by $r^{(l^*)}$ and you get the component of $h$ that lies along the direction. The strength $\alpha$ decides how much of that component to subtract.

**A tiny example.** Suppose $h$ has a component of 4 along the unit direction $r$ and everything else is orthogonal. After the edit, the component is $(1-\alpha) \cdot 4$. With $\alpha = 0.3$ it becomes 2.8. With $\alpha = 1$ it becomes 0, which is the classic "directional ablation" from the refusal literature. With $\alpha = 2$ it becomes $-4$: you have reflected the activation through the hyperplane orthogonal to $r$. Negative $\alpha$ amplifies the component instead.

![Number line of the steering strength alpha: negative values amplify overthinking, values between 0 and 1 shrink the component, 1 removes it, 2 reflects it; the four models use 0.3 to 0.7, and direct steering rebounds above 1.5](/imgs/blogs/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering-4.webp)

That number line is worth keeping in mind, because the paper sweeps $\alpha$ all the way to 2 and reads the result as a story about noise. Part of what happens at large $\alpha$ is simply that you are no longer removing a feature but writing its negation into the residual stream, a point the paper does not discuss.

**Does the direction mean what they claim?** The directional analysis in Section 5.4 is the most convincing evidence. On the polar-coordinates prompt, forward steering at $\alpha = 0.3$ gives a 538-token answer that opens with "First, I need to determine" and never says "wait". At $\alpha = 0.5$ it drops to 501 tokens. Reverse steering at $\alpha = -0.3$ produces 1,708 tokens and at $\alpha = -0.5$ produces 2,284, saturated with "Hmm", "Wait, is that correct?" and "just to be thorough".

![Figure 4 from Huang et al. (2025): one prompt under no steering (1475 tokens), forward steering at alpha 0.3 and 0.5 (538 and 501 tokens), and reverse steering at alpha -0.3 and -0.5 (1708 and 2284 tokens)](/imgs/blogs/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering-fig5.webp)

A direction that dials a behavior up and down monotonically is good evidence of something causal, though one example is one example: there is no aggregate hesitation-keyword count versus $\alpha$.

## Step 3: the plateau, and the noise hypothesis

Here is the observation the whole method grows from. Sweep $\alpha$ for the raw direction on R1-7B over MATH500, a test set distinct from the anchor data:

| $\alpha$ | 0 | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 | 1.5 | 2.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Direct steering, tokens | 3824 | 3477 | 2935 | 2768 | 2732 | 2840 | 2842 | 3491 |
| Manifold steering, tokens | 3824 | 3276 | 2239 | 876 | 858 | 835 | 831 | 824 |

Direct steering bottoms out near 2,730 tokens around $\alpha = 0.7$ and climbs back to 3,491 at $\alpha = 2$, almost the unsteered level. The authors also show a collapse case: asked "What power of 4 is equal to 8?", the over-steered model emits a long string of zeros.

![Figure 2 from Huang et al. (2025): (a) tokens on MATH500 versus alpha for direct steering (red, rebounds) and manifold-aligned steering (blue, keeps falling); (b) cumulative variance ratio of R1-7B activations versus number of principal components for several layers](/imgs/blogs/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering-fig2.webp)

Their hypothesis: the measured direction is a sum of two orthogonal parts,

$$
r^{(l^*)} = r_{\text{overthinking}} + r_{\text{other}},
$$

so the edit actually does

$$
h'^{(l)}(x_i) = h^{(l)}(x_i) - \alpha \Big[ \underbrace{(r_{\text{overthinking}})^{\top} h^{(l)}(x_i)\, r_{\text{overthinking}}}_{\text{the part you want}} + \underbrace{(r_{\text{other}})^{\top} h^{(l)}(x_i)\, r_{\text{other}}}_{\text{interference}} \Big].
$$

(Strictly, expanding $r r^{\top}$ also produces two cross terms; the paper drops them in Eq. 4 and only restores them in the appendix proof.) The interference part pushes the activation along directions that have nothing to do with overthinking. At small $\alpha$ that barely matters. At large $\alpha$ it starts breaking things the model needs, like producing well-formed text.

Why would a difference of means pick up junk? Because a mean estimated from about 100 samples in $d = 3{,}584$ dimensions (R1-7B's hidden size) is noisy in every one of those dimensions. Most of those directions carry no systematic difference between the sets, but sampling noise does not know that.

## Step 4: the activations live on a thin subspace

**The problem.** To remove $r_{\text{other}}$ you need to know which directions count as "other". The paper's answer: anything outside the subspace where reasoning activations actually vary.

**The analogy.** Picture a swarm of gnats over a flat field. It is spread widely east to west and north to south, but only a few centimeters thick vertically. If someone hands you an arrow describing how the swarm drifted, any vertical part of that arrow is suspicious: the swarm barely has a vertical dimension, so a big vertical component is more likely measurement error than real motion.

**The mechanism.** Run PCA on the activations of all 1,000 reasoning examples at layer $l$. Stack them as columns of $A^{(l)} \in \mathbb{R}^{d \times N}$ and eigendecompose the covariance:

$$
C^{(l)} = \frac{1}{N-1} \big(A^{(l)} - \bar{A}^{(l)}\big)\big(A^{(l)} - \bar{A}^{(l)}\big)^{\top} = U^{(l)} \Lambda^{(l)} \big(U^{(l)}\big)^{\top}
$$

$\bar{A}^{(l)}$ is the mean activation, $U^{(l)}$ holds the principal directions as columns, and $\Lambda^{(l)} = \operatorname{diag}(\lambda_1, \dots, \lambda_d)$ holds their variances in decreasing order. The share of variance captured by the top $k$ directions is $\mathrm{VR}(k) = \sum_{i \le k} \lambda_i / \sum_{i \le d} \lambda_i$.

Panel (b) of Figure 2 shows that for every layer they plot, the first 10 components explain more than 70% of the variance (0.729 for the highlighted curve). Ten directions out of 3,584 carry most of the spread. The paper calls the span of those top-$k$ components the manifold $\mathcal{M}$, and is explicit that it approximates the manifold with a linear subspace. "Manifold" in the title means "a PCA subspace"; nothing curved is ever fitted.

![Geometric sketch: the raw difference-in-means vector r-star splits into its projection onto the manifold M (the overthinking direction) and a vertical interference component in the orthogonal complement; the activation cloud is spread along M and thin across it](/imgs/blogs/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering-1.webp)

## Step 5: the two theorems, read carefully

The paper formalizes the noise argument in two results.

**Theorem 4.1** models activations in each set as Gaussian with a shared covariance $C^{(l)}$ and asks how big the off-subspace part of the difference-in-means vector is in expectation:

$$
\mathbb{E}\big[\|r_{\text{other}}\|_2^2\big] = \operatorname{tr}\!\big((I - P_{\mathcal{M}})\,\Sigma_{\text{noise}}^{(l)}\big), \qquad \Sigma_{\text{noise}}^{(l)} = \frac{C^{(l)}}{|D_{\text{redundant}}|} + \frac{C^{(l)}}{|D_{\text{concise}}|}
$$

$P_{\mathcal{M}} = U_{:,1:k} U_{:,1:k}^{\top}$ projects onto the top-$k$ subspace and $I - P_{\mathcal{M}}$ onto everything else. In words: the expected squared noise outside the subspace equals the variance left in the bottom $d - k$ directions, shrunk by the sample sizes. This is a standard fact about the sampling error of a mean (the proof quietly drops the true mean difference from $\mathbb{E}[r r^{\top}]$, so it describes the noise part only).

**Theorem 4.2** says the mean shift caused by the edit scales with $\alpha \|r_{\text{other}}\|_2$ and grows from layer to layer by a factor $\gamma > 1$. The amplification factor is assumed in the proof, not derived, and "minimum amplification factors" of softmax and GeLU are asserted to be positive without a bound. I would read Theorem 4.2 as a motivating sketch rather than a result.

The claim that projecting makes the noise term exactly zero "because $\Sigma_{\text{noise}}$ is now primarily supported in $\mathcal{M}$" is also stronger than the math. Projecting the vector removes its off-subspace part by construction. It does nothing to the noise covariance, and it equally removes any genuine overthinking signal that happened to lie outside the top 10 components.

## Step 6: manifold steering itself

With the geometry in place, the method is one line. Take the top-$k$ principal directions $U_{\text{eff}}^{(l)} \in \mathbb{R}^{d \times k}$, project, renormalize:

$$
r_{\text{overthinking}}^{(l^*)} = P_{\mathcal{M}}\, r^{(l^*)} = U_{\text{eff}}^{(l)} \big(U_{\text{eff}}^{(l)}\big)^{\top} r^{(l^*)}, \qquad r_{\text{overthinking}} \leftarrow \frac{r_{\text{overthinking}}}{\|r_{\text{overthinking}}\|_2}
$$

Then apply the same ablation with the cleaned direction:

$$
h'^{(l)}(x) = h^{(l)}(x) - \alpha\, r_{\text{overthinking}} \big(r_{\text{overthinking}}\big)^{\top} h^{(l)}(x)
$$

**A worked example (author-computed).** Take $d = 3$, with the subspace spanned by the first two axes. Let the raw direction be $r^* = (0.6, 0.3, 0.74)$, which is unit length to two decimals, and let an activation be $h = (2, 1, 3)$.

- **Direct steering, $\alpha = 0.5$.** The projection is $r^{*\top} h = 1.2 + 0.3 + 2.22 = 3.72$. Subtract ${0.5} \times 3.72 \times r^* = (1.116, 0.558, 1.376)$ to get $h' = (0.884, 0.442, 1.624)$. The third coordinate, which lies outside the subspace, moved by 1.376.
- **Manifold steering, $\alpha = 0.5$.** Projecting gives $(0.6, 0.3, 0)$, which renormalizes to $(0.894, 0.447, 0)$. Now the projection of $h$ is about 2.236, and subtracting half of it along the clean direction gives $h' = (1.0, 0.5, 3)$. The off-subspace coordinate is untouched.

Both edits shrink the in-subspace part of $h$. Only the direct one also shoves the activation along a direction the reasoning data never varies in.

The example also exposes something the paper does not mention. Because the raw direction is unit-normalized, only a fraction $\cos^2\theta$ of its ablation lands on the clean direction ($\theta$ is the angle between $r^*$ and its projection; here $\cos^2\theta \approx 0.45$). So direct and manifold steering at the same $\alpha$ are **not** equally strong along the overthinking axis. Some of the gap in the token table is just that manifold steering pushes harder per unit $\alpha$. That said, direct steering never reaches 876 tokens at any $\alpha$ up to 2, so the noise story is not merely a scaling artifact.

Implementation details that matter: the direction comes from layer 27 for R1-1.5B and R1-7B, layer 31 for R1-8B and layer 47 for R1-14B. Those are the final layers of 28, 28, 32 and 48-layer models respectively, so "most effective layer" turns out to be "last layer" in every case. The strengths are 0.7, 0.3, 0.5 and 0.3.

## Results

The evaluation uses four DeepSeek-R1 distills (Qwen 1.5B, 7B, 14B and Llama 8B), temperature 0.6, top-p 0.95, a 16,384-token cap, and Pass@1 plus average token count on GSM8K, MATH500, AMC2023 and AIME2024. Baselines are Dynasor (probe-and-stop) and SEAL (a steering vector from execution-minus-reflection thoughts, applied at "\n\n" tokens at layer 20).

![Table 1 from Huang et al. (2025): Pass@1 and average tokens for Vanilla, Dynasor, SEAL and manifold steering across four models and four math benchmarks](/imgs/blogs/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering-fig3.webp)

The R1-7B row condenses it:

| R1-7B | GSM8K | MATH500 | AMC2023 | AIME2024 |
| --- | --- | --- | --- | --- |
| Vanilla | 87.5% / 1143 | 88.2% / 3824 | 87.5% / 5871 | 50.0% / 10784 |
| Dynasor | 87.6% / 732 | 88.2% / 2723 | 85.0% / 5121 | 46.7% / 9864 |
| SEAL | 87.7% / 829 | 87.8% / 2651 | 85.0% / 4750 | 46.7% / 9394 |
| Manifold steering | 87.6% / 440 | 88.4% / 2239 | 87.5% / 4440 | 53.3% / 8457 |

Across all 16 model-dataset cells, manifold steering has the lowest token count in every one, and its accuracy is never below vanilla except on R1-14B AIME2024 (63.3% vs 66.7%). The pattern by difficulty is striking:

![Grouped bars of token reduction from manifold steering per model: GSM8K saves 71, 62, 55 and 41 percent while AIME2024 saves only 11, 22, 16 and 19 percent](/imgs/blogs/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering-3.webp)

Easy problems get cut hardest. The authors read this as overthinking being concentrated on simple questions, which matches the polar-coordinates example. A complementary reading: hard problems need many of those tokens, so a fixed-strength edit has less slack to remove. Overthinking also shrinks with scale: R1-14B's GSM8K baseline is already 742 tokens, versus 2,035 for R1-1.5B.

Two caveats on the accuracy deltas. AIME2024 has 30 problems, so every 3.3-point change is a single problem; AMC2023 has 40, so 2.5 points is one problem. The paper reports no seeds or confidence intervals, and with sampling at temperature 0.6 the "+3.3" and "-3.4" entries are within one-problem noise.

### Transfer to code and science QA

The direction is extracted only from math, yet it carries over.

![Figure 3 from Huang et al. (2025): accuracy and token counts for original versus steered models on LiveCodeBench and GPQA-Diamond across four model sizes](/imgs/blogs/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering-fig4.webp)

Token reductions on LiveCodeBench and GPQA-Diamond range from 12% to 27%, and the paper reports accuracy as maintained, with the annotated changes all within a few points. That is weaker than on GSM8K but notable: the direction seems to encode a domain-general "re-verify" habit rather than anything about arithmetic.

### The strength trade-off nobody headlines

The paper's hyperparameter section reports a "remarkable 77.1% reduction" at $\alpha = 0.5$ on R1-7B MATH500. That is correct arithmetic (3,824 down to 876), but the same figure shows accuracy falling from 88.2% to 71.0%.

![Accuracy versus tokens for R1-7B on MATH500 as alpha grows: from alpha 0 to 0.3 tokens fall from 3824 to 2239 with accuracy flat near 88 percent, then at alpha 0.5 tokens fall to 876 but accuracy drops 17.4 points](/imgs/blogs/mitigating-overthinking-in-large-reasoning-models-via-manifold-steering-2.webp)

The curve has a sharp knee. Between $\alpha = 0$ and 0.3 you get 41% fewer tokens for free (the paper rounds it to 42%). One step further you buy another 61% reduction (2,239 to 876) at the cost of 17.4 points. The chosen operating point sits right on the knee, which is the honest choice, but it also means the method has a narrow safe window per model. The authors list adaptive per-problem strength as future work, and this curve is the reason it matters.

### Latency

| R1-7B, MATH500 | Original | Dynasor | SEAL | Manifold steering |
| --- | --- | --- | --- | --- |
| Average latency (s) | 1.74 | 39.89 | 1.37 | 1.05 |

The ranking is plausible: a rank-1 projection per layer is nearly free, and shorter outputs finish sooner. The absolute numbers are puzzling, though: 3,824 tokens in 1.74 s implies batching the paper does not describe.

### A cross-task result with a safety edge

Section 5.5 applies the same projection trick to the refusal direction of Qwen2.5-7B-Instruct, using Arditi et al.'s data, and reports that refusal removal on AdvBench becomes complete at strengths where the raw direction removes it only partially (100% vs 74% at $\alpha = 2.0$). The authors frame it as evidence the technique transfers. From a defensive standpoint it is a warning: subspace-cleaned directions make weight-free safety bypasses on open models more reliable, which strengthens the case that refusal behavior anchored in a single linear feature is a fragile defense. Anyone shipping open weights should assume this kind of edit is cheap.

## What's load-bearing and might not transfer

- **The data recipe.** The redundant set comes from responses that blow past 16k tokens with 20+ hesitation words, encoded at a "wait". Models that overthink differently (looping without keywords) may not yield as clean a direction.
- **Last-layer extraction, all-layer application.** Applying a last-layer direction at the embedding layer is geometrically odd, since early activations live in a different basis. It works, but "apply only near the source layer" is never ablated.
- **The DeepSeek distill family.** All four models share a training lineage. Whether an RL-trained reasoning model (rather than a distilled one) stores hesitation the same way is open.

## Critique

**What's strong.** The core observation, that a difference-in-means direction plateaus and rebounds while its subspace projection keeps working, is clearly demonstrated and practically useful. The intervention is cheap, the baselines are relevant, and the bidirectional case study is persuasive. Folding a one-line PCA projection into a standard steering recipe is exactly the kind of fix people will copy.

**What's weak.**

1. **An asymmetric contrast.** Redundant activations are taken mid-response at a "wait" token, concise ones at the bare prompt before any reasoning. So the direction contrasts "deep in a long trace, about to hesitate" with "at the start, nothing generated yet". Position and context length differ systematically between the two sets, and the direction could partly encode "how far into the response am I". A matched control (concise traces truncated at a comparable step) is missing.
2. **Tuning on the test set.** Layer choice (Appendix D) and strength choice (Fig. 5 and Appendix C) are both selected on MATH500, which is then reported in Table 1. GSM8K, AMC and AIME remain clean, and the gains hold there, but MATH500's numbers are optimistic by construction.
3. **Unequal strengths.** Direct and manifold steering are compared at equal $\alpha$, but as computed above, equal $\alpha$ means different effective push along the shared direction. A fair comparison would match the in-subspace ablation magnitude.
4. **Missing ablations on $k$.** The method depends on how many components define $\mathcal{M}$. The paper motivates $k = 10$ from the variance curve but never shows results for $k = 2, 5, 20, 50$, which would reveal how much real signal lives outside the top components.
5. **No accuracy curve for direct steering.** Figure 2(a) shows only tokens.
6. **Small inconsistencies.** The text cites "Fig. 2(b)" for manifold steering's token performance, but that panel is the variance plot; it means 2(a). The PCA is described as run on the union of both sets while the Figure 2(b) caption says only the redundant set. The SEAL R1-14B MATH500 cell reads "92.8 (+)" with the delta missing. The Figure 4 prompt prints the angle bound as "2/π" where 2π is meant.

**What would change my mind.** If a position-matched concise set (truncated mid-reasoning) produced a direction that still shortens outputs as much, my concern about the asymmetric contrast would go away. Conversely, if replacing the top-10 PCA subspace with a random 10-dimensional subspace containing the projected direction gave similar gains, the "manifold" framing would reduce to "make the vector shorter in noisy dimensions", and the geometry story would weaken considerably.

## How it connects

[When Is Rank-1 Steering Cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search) treats the layer-and-strength search this paper does by hand on MATH500. [Conditional Optimal Bridge for Riemannian Activation Steering](/blog/paper-reading/ai-interpretability/conditional-optimal-bridge-for-riemannian-activation-steering) takes the manifold language literally and fits curved transport, the step this paper skips. For how reasoning traces move through representation space, see [The Geometry of Reasoning](/blog/paper-reading/ai-interpretability/the-geometry-of-reasoning-flowing-logics-in-representation-space).

The lesson transfers to any difference-in-means vector: before cranking up the strength, project it onto the principal subspace of the activations it came from.

## References

- Huang, Y., Chen, H., Ruan, S., Zhang, Y., Wei, X., Dong, Y. (2025). *Mitigating Overthinking in Large Reasoning Models via Manifold Steering.* NeurIPS 2025. [arXiv:2505.22411](https://arxiv.org/abs/2505.22411); [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/946827aadb9f7dbdb27f4a0c77dd1859-Abstract-Conference.html). This post was written from the proceedings PDF.
- Code: [github.com/Aries-iai/Manifold_Steering](https://github.com/Aries-iai/Manifold_Steering)
- Arditi, A. et al. (2024). *Refusal in Language Models Is Mediated by a Single Direction.* NeurIPS 2024. The source of the single-direction ablation recipe this paper builds on.
- Sibling posts: [When Is Rank-1 Steering Cheap?](/blog/paper-reading/ai-interpretability/when-is-rank-1-steering-cheap-geometry-granularity-and-budgeted-search), [Grassmannian Geodesic Steering](/blog/paper-reading/ai-interpretability/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti), [Conditional Optimal Bridge for Riemannian Activation Steering](/blog/paper-reading/ai-interpretability/conditional-optimal-bridge-for-riemannian-activation-steering)
