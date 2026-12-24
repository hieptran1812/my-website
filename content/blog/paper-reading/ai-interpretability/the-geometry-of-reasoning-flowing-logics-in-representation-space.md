---
title: "The Geometry of Reasoning: Chain of Thought as a Flow Whose Velocity Logic Controls"
date: "2026-12-24"
publishDate: "2026-12-24"
description: "How Zhou, Wang, Yin, Zhou and Zhang turn a chain of thought into a curve in embedding space, measure its velocity and Menger curvature, and show that topic and language decide where the curve sits while logic decides how it turns."
tags: ["paper-reading", "interpretability", "representation-geometry", "reasoning", "chain-of-thought", "menger-curvature", "differential-geometry", "logic", "qwen3", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "The Geometry of Reasoning: Flowing Logics in Representation Space"
  authors: "Yufa Zhou, Yixiao Wang, Xunjian Yin, Shuyan Zhou, Anru R. Zhang"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2510.09782"
---

> [!tldr]
> - **Claim.** Read a chain of thought one step at a time, record the model's hidden state after each step, and you get a trajectory. The paper models that trajectory as a smooth flow and argues that logical statements control its velocity: how far and in which direction it moves at each step.
> - **Tools.** Three orders of geometry: position (the raw embedding), velocity (the step-to-step difference), and curvature (Menger curvature of three consecutive points, which mixes turning angle with step length).
> - **Most surprising result.** Positions cluster by language and topic, not by logic (position similarity 0.85 for same language, 0.26 for same logic on Qwen3 0.6B). One derivative later the ranking flips: same-logic curvature correlation is 0.53 against 0.11 for same topic. Shuffling the step order leaves position similarity near its original level but sends velocity and curvature to about 0.02.
> - **Where it is thin.** Absolute velocity similarity is small (0.15 to 0.19), the dataset is synthetic and GPT-5 written, the shuffle baseline breaks more than logic, and the leap from these numbers to "LLMs are not stochastic parrots" is larger than the evidence.

![Figure 1 from Zhou et al. (2026): reasoning flows for six answers to one MATH500 problem, projected to three and two principal components, and the paper's map between input space, concept curves, representation curves and the two logic spaces](/imgs/blogs/the-geometry-of-reasoning-flowing-logics-in-representation-space-fig1.webp)

The left panels show six answers to one math problem tracing curves that start together and fan out. The right panel is the paper's whole theory; the rest of this post turns each arrow into a computation you can do by hand.

## The question: is a chain of thought a walk or a flow?

When a model writes a chain of thought, every step is a sentence. Feed the model the prompt plus the first step and take a hidden state; feed it the prompt plus two steps and take another. You now hold a sequence of points in a space with a few thousand dimensions. What shape is that sequence?

Prior work mostly treated it as a graph: reasoning as a walk between discrete nodes. The authors argue that this fits isolated embeddings, which look noisy, but misses what happens when you read the steps cumulatively. Then the points line up into something smooth and directed, and the local direction of travel seems set by the logical operation the step performs.

The authors quote William James: thought is "nothing jointed; it flows". An engineering analogy is a car on a road map. Its **position** tells you which city it is in. Its **velocity** tells you which way it is driving. Its **curvature** tells you how sharply it turns at each junction. Two cars in different cities can follow the same turn-by-turn directions. The paper's bet is that topic and language pick the city, and logic picks the directions.

## Contributions

- **A geometric vocabulary for reasoning.** Formal definitions of the spaces, the trajectory, velocity and curvature, tied together by a commuting diagram.
- **A smoothness construction.** An explicit relaxed prefix mask that turns the discrete step embeddings into samples of a $C^1$ curve, which is what makes "velocity" a defined object.
- **A dataset that separates logic from its carriers.** 30 natural-deduction skeletons, each 8 to 16 steps, rewritten into 20 topics and 4 languages.
- **The measurement.** On Qwen and LLaMA models, logic is weak in position and dominant in velocity and curvature, and a step-order shuffle destroys the higher-order signal.

## Method

### 1. Four spaces and the maps between them

The framework is bookkeeping. "The model's reasoning" and "the human's reasoning" live in different places, so the paper names every space before comparing them.

| Space | Symbol | What lives there |
| --- | --- | --- |
| Input | $\mathcal{X}$ | Token sequences, sentences |
| Concept | $\mathcal{C}$ | Abstract human meanings; a sentence becomes a curve $\gamma_X$ on a submanifold $\mathcal{M}$ |
| Representation | $\mathcal{R} \subseteq \mathbb{R}^d$ | The model's embeddings; a sentence becomes a curve of hidden states |
| Formal logic | $\mathcal{L}_{\text{form}}$ | Natural-deduction derivations |
| Representation logic | $\mathcal{L}_{\text{rep}}$ | Sequences of embedding increments $(\Delta y_2, \dots, \Delta y_T)$ |

Two maps leave the input. $\Gamma$ sends a sentence to a concept curve, and $\Psi$ sends it to a representation curve. Where $\Gamma$ is injective (on a restricted domain, such as paraphrase classes), the composite $A = \tilde\Psi \circ \Gamma^{-1}$ aligns concept curves with representation curves one to one. Below each curve sits a logic: $F_C$ reads off formal deduction steps from a concept curve, and $D_R$ reads off increments from a representation curve. The paper's central empirical question is whether $\mathcal{L}_{\text{form}}$ and $\mathcal{L}_{\text{rep}}$ line up. That is the "?" in the right panel of Figure 1.

The representation side rests on one structural assumption, borrowed from Modell et al.: the **multidimensional linear representation hypothesis**. It extends the familiar one-direction-per-concept picture (covered in our [linear representation hypothesis explainer](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis)) to features that occupy small subspaces, the kind of circular and multi-dimensional features documented in [Not All Language Model Features Are One-Dimensionally Linear](/blog/paper-reading/ai-interpretability/not-all-language-model-features-are-one-dimensionally-linear):

$$
\Psi(x) = \sum_{f \in F(x)} \rho_f(x)\, w_f(x)
$$

Here $x$ is an input, $F(x)$ is the set of features active in it, $\rho_f(x) \ge 0$ is how strongly feature $f$ fires, and $w_f(x)$ is a unit vector inside that feature's own subspace $W_f \subseteq \mathbb{R}^d$. A tiny example in $\mathbb{R}^3$: if a weather sentence activates a "weather topic" feature with weight 2 along $(1,0,0)$ and an "implication" feature with weight 0.5 along $(0,1,0)$, its embedding is $(2, 0.5, 0)$. A finance sentence with the same implication shape might be $(0, 0.5, 2)$. The positions are far apart; the logic component is identical. Hold that picture, because the whole paper is an attempt to see the second component through the noise of the first.

### 2. The context-cumulative flow

**Problem.** A hidden state for one isolated sentence tells you about that sentence. Reasoning is about how meaning accumulates, so the measurement must accumulate too.

**Mechanism.** Algorithm 1 of the paper keeps a growing prefix. Start with $S_0 = P$, the prompt. At step $t$, concatenate the next reasoning step, $S_t = (P, x_1, \dots, x_t)$, and record an embedding of it. In the experiments the embedding is the final transformer layer (just before the LM head), mean-pooled over the tokens of the current step:

$$
y_t = \frac{1}{|S_t|} \sum_{i \in S_t} h_i^{(L)}, \qquad y_t \in \mathbb{R}^d
$$

In this formula the paper overloads $S_t$ to mean the token positions belonging to step $x_t$, $h_i^{(L)}$ is the layer-$L$ hidden state at position $i$, and $d$ is the model width. Because the model attends causally, $h_i^{(L)}$ for a token in step $t$ already "knows" every earlier step. The stacked sequence $Y = [y_1, \dots, y_T] \in \mathbb{R}^{d \times T}$ is the **context-cumulative flow**.

![A worked grid of the context-cumulative flow on four weather steps: row t mean-pools the hidden states of step t while earlier steps sit in context, producing one point y per row, and the differences between rows are the increments](/imgs/blogs/the-geometry-of-reasoning-flowing-logics-in-representation-space-4.webp)

The grid above uses the first four steps of the paper's weather example. Step $x_3$ ("moisture is converging") means something different with steps 1 and 2 in context than alone, and the flow captures exactly that. Each row contributes one point; each pair of adjacent rows contributes one increment $\Delta y_t = y_t - y_{t-1}$. The collection of increments is, by definition, an element of $\mathcal{L}_{\text{rep}}$.

**When it fails.** Mean-pooling blurs which tokens carry the logic: "From [1] and [5], thunderclouds develop" pools citation tokens with content. And with only the final layer, we learn nothing about where in depth the effect appears.

### 3. From dots to a curve: why velocity is allowed

Velocity is a derivative, and you cannot differentiate ten dots. The paper's **smooth representation trajectory hypothesis** says the points $y_1, \dots, y_T$ are samples of a $C^1$ curve $\tilde\Psi: [0,1] \to \mathbb{R}^d$ with $\tilde\Psi(s_t) = y_t$ for some increasing schedule $s_1 \lt s_2 \lt \dots \lt s_T$.

The appendix builds such a curve explicitly. Lay out all $N$ tokens of the chain in a row. Introduce a progress knob $s \in [0,1]$ and a soft mask $m_s(i) = g(sN - i)$, where $g$ is a smooth step that is exactly 0 below $-\delta$ and exactly 1 above $\delta$, with ${0} \lt \delta \lt \tfrac{1}{2}$. Multiply each token embedding and positional code by its mask value and run the network. As $s$ slides, tokens fade in one by one. Because every transformer component (affine maps, LayerNorm, softmax attention, GELU or SiLU) is smooth, the output moves smoothly with $s$. At the sentence boundaries $s_t = N_t / N$, where $N_t$ is the token count through step $t$, the mask is exactly 0 or 1, so the curve passes through the real $y_t$.

With a curve in hand, **flow velocity** is just $v(s) = \frac{d}{ds}\tilde\Psi(s)$, and the fundamental theorem of calculus links it back to what we can measure:

$$
\int_{s_t}^{s_{t+1}} v(s)\, ds = \tilde\Psi(s_{t+1}) - \tilde\Psi(s_t) = y_{t+1} - y_t = \Delta y_{t+1}
$$

That is the paper's Proposition 4.11, "logic as integrated thought". Each discrete reasoning step is the accumulated effect of continuous semantic motion, and the measured increment is the integral of velocity over the step. The authors' interpretive leap is that the logical operation in a step sets this integral's direction and size.

![Figure 6 from Zhou et al. (2026): the step-to-step velocity norm for six answers to the same MATH500 problem, which moves gradually with no abrupt jumps](/imgs/blogs/the-geometry-of-reasoning-flowing-logics-in-representation-space-fig4.webp)

The figure above is the only direct smoothness diagnostic. The norms $\lVert v_t \rVert = \lVert y_{t+1} - y_t \rVert$ sit between roughly 0.05 and 0.35 and drift without spikes. The authors are candid about what this does and does not show. Differentiability cannot be verified empirically, since the step index cannot be made infinitesimal; the hypothesis exists to make the geometry well defined, not as a claim about how the model computes.

**My take.** The construction proves existence, not meaning: any finite point set lies on infinitely many $C^1$ curves. The measured velocities are finite differences, identical with or without the curve.

### 4. Menger curvature: a turn measure that also sees step length

**Problem.** Velocity similarity compares directions. Curvature should compare turns: where the trajectory bends, and by how much. The obvious turn measure, the cosine of the angle between consecutive increments, throws away scale.

**Mechanism.** Menger curvature is the reciprocal of the radius of the unique circle through three points. A gentle bend fits a big circle (small curvature), a hairpin a tiny one (large curvature), and collinear points get curvature 0. It needs only distances, so it works in any dimension.

**Math.** For three points with side lengths $a$, $b$, $c$ and triangle area $\Delta$, the circumradius is $R = abc / (4\Delta)$, so the curvature is ${4\Delta} / (abc)$. For a trajectory, take consecutive states $y_{t-1}, y_t, y_{t+1}$ and define the two increments $u = y_t - y_{t-1}$ and $v = y_{t+1} - y_t$. The area of the triangle comes from the Gram determinant, $\Delta = \tfrac{1}{2}\sqrt{\lVert u\rVert^2 \lVert v\rVert^2 - \langle u, v\rangle^2}$, which is valid in $\mathbb{R}^d$ for any $d$. Substituting $a = \lVert u \rVert$, $b = \lVert v \rVert$ and $c = \lVert y_{t+1} - y_{t-1} \rVert$ and dividing through gives the form the paper uses:

$$
\kappa_t = \frac{2\sqrt{1 - \operatorname{CosSim}(u, v)^2}}{\lVert y_{t+1} - y_{t-1} \rVert} = \frac{2 \sin\theta}{\lVert y_{t+1} - y_{t-1} \rVert}
$$

Here $\operatorname{CosSim}(u,v) = \langle u, v \rangle / (\lVert u \rVert \lVert v \rVert)$ and $\theta$ is the turning angle between the two increments. The numerator is pure angle. The denominator is the chord length from the first point to the third, which carries the scale.

**Worked example.** Put the trajectory in the plane. Let $y_{t-1} = (0,0)$, $y_t = (2,0)$ and $y_{t+1} = (3,1)$. Then $u = (2,0)$ and $v = (1,1)$, so the cosine is ${2} / (2 \cdot \sqrt{2}) \approx 0.71$ and $\sin\theta \approx 0.71$. The chord from $(0,0)$ to $(3,1)$ has length $\sqrt{10} \approx 3.16$. So $\kappa_t \approx 2 \times 0.71 / 3.16 \approx 0.447$, a radius of $\sqrt{5} \approx 2.24$. You can check it: the circle centered at $(1,2)$ passes through all three points.

Now make the second step twice as long in the same direction: $y_{t+1} = (4,2)$, so $v = (2,2)$. The cosine has not changed. The chord is now $\sqrt{20} \approx 4.47$, so $\kappa_t \approx 1.41 / 4.47 \approx 0.316$, a radius of $\sqrt{10} \approx 3.16$ centered at $(1,3)$.

![Two triples with the same 45 degree turn: stretching the second step leaves the cosine at 0.71 but grows the circumcircle, so Menger curvature drops from 0.447 to 0.316](/imgs/blogs/the-geometry-of-reasoning-flowing-logics-in-representation-space-1.webp)

The picture above is the reason the paper picked Menger curvature over cosine. A cosine-only measure would call these two triples identical. Menger curvature distinguishes a turn taken after a short step from the same turn taken after a long one.

**When it fails.** The measure is unstable when the chord is tiny: two nearly coincident points push $\kappa$ toward large values driven by noise. In thousands of dimensions, consecutive increments are also nearly orthogonal by default, so $\sin\theta$ sits close to 1 for most steps and the signal lives mostly in the denominator. The paper does not discuss either effect.

### 5. Logic as a velocity controller, and the prediction it makes

Now the hypothesis can be stated as a testable prediction. If logic controls velocity, then two chains that share a natural-deduction skeleton but differ in topic or language should produce trajectories that:

- **Differ in position.** Topic and language are large, dominant components of the embedding, so the curves sit in different regions.
- **Agree in velocity.** The steps should point the same way, since the same logical move is applied.
- **Agree strongly in curvature.** If carriers mostly translate or rotate the trajectory, its turning profile is unchanged, because Menger curvature is invariant to both.

Conversely, two chains with the same carrier but different logic should agree in position and disagree in velocity and curvature. And if you keep the sentences but shuffle their order, positions should stay put while velocity and curvature collapse, because the logical sequence is gone.

![Left: the same logical skeleton in two topics gives two trajectories with the same steps and turns, translated far apart. Right: shuffling the step order keeps the point cloud but scrambles the steps](/imgs/blogs/the-geometry-of-reasoning-flowing-logics-in-representation-space-2.webp)

The panels are idealized: real trajectories in $\mathbb{R}^d$ will not be exact translates. The right panel shows why the shuffle is a sharp test. Every point is where it was, so statistics of the set of positions survive; every arrow is different, so anything built from their order does not.

### 6. The dataset: one skeleton, many carriers

The test needs many chains that share a skeleton exactly. GPT-5 generates them in two stages: first an abstract symbolic sequence of $N$ steps using $\neg, \wedge, \vee, \to, \leftrightarrow, \forall, \exists$ with justifications like "(from [1] and [5])", then a rewrite into a given topic and language that keeps step count, order and dependencies identical.

| Step | Abstract | Weather (EN) | Finance (EN) |
| --- | --- | --- | --- |
| 1 | $A \to B$ | If moisture converges over the city, thunderclouds develop | If interest coverage exceeds 3.0x, the firm can meet interest obligations |
| 3 | $\forall x (H(x) \to J(x))$ | For any location, a passing cold front drops the temperature | For any security, a U.S. Treasury is acceptable repo collateral |
| 6 | $B$, from 1 and 5 | Thunderclouds develop | The firm is deemed able to meet interest obligations |
| 9 | $C \wedge J(a)$ | Heavy rain occurs and temperatures drop at the airport | The bank approves the loan and Bond A is acceptable collateral |

The table abridges four steps of the paper's 9-step example. The final corpus has 30 logical structures of 8 to 16 steps, each in 20 topics and 4 languages (English, Chinese, German, Japanese). The paper reports 2,430 sequences; note that ${30} \times 20 \times 4 = 2{,}400$, so either some structures got extra variants or the count includes something not described.

## Experiments and results

**Setup.** Models: Qwen1.5 0.5B, Qwen2 0.5B, Qwen3 0.6B, 1.7B and 4B, and LLaMA3 8B. Each chain goes through Algorithm 1 with final-layer mean pooling. Similarities are computed under three groupings: **Logic** (same skeleton, averaged across topics and languages), **Topic** and **Language**. Position and velocity use mean cosine similarity; curvature uses Pearson correlation between curvature sequences.

![Table 1 from Zhou et al. (2026): position, velocity and curvature similarity under logic, topic and language grouping for six models, plus a random-shuffle baseline on Qwen3 0.6B](/imgs/blogs/the-geometry-of-reasoning-flowing-logics-in-representation-space-fig2.webp)

The pattern holds in every row:

| Order | Quantity | Logic | Topic | Language | Winner |
| --- | --- | --- | --- | --- | --- |
| 0 | Position (cosine) | 0.21 to 0.44 | 0.24 to 0.46 | 0.74 to 0.89 | Language |
| 1 | Velocity (cosine) | 0.15 to 0.19 | 0.06 to 0.08 | 0.07 to 0.09 | Logic, about 2x |
| 2 | Curvature (Pearson) | 0.46 to 0.58 | 0.10 to 0.13 | 0.12 to 0.17 | Logic, about 4x |

The bar chart puts Qwen3 0.6B's row next to its shuffle baseline.

![Grouped bars for Qwen3 0.6B: in position the same-language bar dominates at 0.85, while in velocity and curvature the same-logic bar leads at 0.17 and 0.53, and the shuffled-order bars fall to 0.02](/imgs/blogs/the-geometry-of-reasoning-flowing-logics-in-representation-space-3.webp)

Three things in this chart carry the paper:

1. **The ranking flips between order 0 and order 1.** Same-language chains look alike in position (0.85) regardless of logic. Once you difference, language and topic shrink to 0.07 or 0.08 while logic holds at 0.17. The authors read this as carriers occupying roughly orthogonal subspaces, with logic cutting across them.
2. **Curvature amplifies the separation.** Logic reaches 0.53 against 0.11 (topic) and 0.13 (language), as the translation-and-rotation argument predicted.
3. **The shuffle kills order-dependent signal only.** Shuffled position similarity under logic grouping is 0.30, essentially unchanged from 0.26, while velocity and curvature drop to 0.02. Logic lives in the sequence, not in the bag of sentences.

![Figure 2 from Zhou et al. (2026): similarity heatmaps on Qwen3 0.6B for five logic templates across topics and languages, where position blocks follow topics while velocity and curvature blocks follow logic](/imgs/blogs/the-geometry-of-reasoning-flowing-logics-in-representation-space-fig3.webp)

At the level of individual chains, position structure follows the topic (the "Network Security" diagonal), velocity blocks start to form along logic templates A to E, and curvature sharpens them. Templates B and C look mutually similar, so the measure seems to group related skeletons, not only identical ones.

**Stability across scale and family.** Scale and family barely move the numbers: curvature similarity under logic ranges from 0.46 (Qwen3 1.7B) to 0.58 (LLaMA3 8B), and the appendix heatmaps for 1.7B, 4B and LLaMA3 8B look the same. The authors connect this to the [Platonic Representation Hypothesis](/blog/paper-reading/ai-interpretability/position-the-platonic-representation-hypothesis), the claim that different networks converge toward a shared model of the world.

**What is load-bearing and might not transfer.** Every chain in a logic group has exactly the same steps and dependencies, because the rewriter was told never to merge or split steps. That alignment is what lets you compare velocity at step $t$ across chains. Real model-generated reasoning has variable step counts, backtracking and filler. The models are also small (0.5B to 8B), and these are understanding passes over text the model did not write, not generation.

## Critique

**What is strong.** Holding the skeleton fixed while varying topic and language, then reading similarity at three orders of differencing, cleanly separates "what the text is about" from "how the argument moves". The shuffle control preserves the exact multiset of sentences. The Menger choice is principled: invariant to translation and rotation, sensitive to step length, computable in any dimension.

**What is weak or under-specified.**

- **Absolute effect sizes are small at order 1.** A mean velocity cosine of 0.17 means same-logic increments are only slightly aligned. The relative comparison (0.17 against 0.07) is the result, and the paper is right to emphasize it, but "logic controls velocity" reads stronger than "logic adds a small consistent component to velocity".
- **The aggregation is not fully specified.** How are curvature sequences of two chains correlated (step by step, then averaged)? How are pairs with different logics, and therefore different lengths, compared in the heatmaps? The main text does not say, and the answer matters for the logic-versus-topic gap.
- **The shuffle breaks more than logic.** Shuffling destroys discourse coherence, anaphora and the "(from [2] and [6])" back-references, which point at steps that no longer precede them. A drop to 0.02 shows that order matters; it does not isolate logical order from narrative order. A stronger control would reorder steps into a different valid derivation of the same theorem.
- **No same-carrier, different-logic matched baseline beyond the grouping average.** The cleanest test of "logic, not carrier" would pair chains with identical vocabulary and different inference structure. The heatmaps gesture at this, but the table does not report it.
- **Only one layer and one pooling rule.** If the signal vanished with last-token pooling or lived mostly in mid layers, the story would change.
- **The philosophical claims outrun the data.** "Challenging the stochastic parrot argument" is a claim about meaning; the evidence is that hidden-state differences correlate more within a logical template than across. Surface regularities in how "if" and "therefore" sentences follow each other could produce that too, and the paper does not separate the two.
- **Smoothness is assumed, not tested.** The authors say so themselves; one velocity-norm plot does not constrain the dynamics much.
- **Synthetic data from one generator.** GPT-5 wrote templates and rewrites, so some cross-carrier consistency could be its own phrasing habits for each logical form.

**What would change my mind.** If a reordering control that keeps a valid derivation (same theorem, different proof order) also collapsed curvature similarity to near zero, I would conclude the measure tracks narrative order rather than logical structure. In the other direction, if the logic-over-topic curvature gap held on model-generated chains with variable step counts, aligned by some step-matching procedure, I would take the "logic as velocity controller" framing much more seriously.

## What I would build with this

The practical idea is to treat reasoning as a trajectory and monitor it like a time series. Three uses, all my extrapolation:

- **A curvature-profile probe.** Compute $\kappa_t$ along a model's own chain of thought. Curvature spikes might mark steps where the argument changes direction, a candidate for the "thought anchors" other work locates with attribution.
- **Flow-level steering.** Steering vectors push a position. Correcting $\Delta y_t$ instead would steer how the argument moves without dragging it toward a topic.
- **Retrieval by reasoning shape.** Retrieve worked examples whose curvature profile matches rather than whose topic matches, the RAG direction the authors mention. It pairs naturally with work on [universal embedding geometry](/blog/paper-reading/ai-interpretability/harnessing-the-universal-geometry-of-embeddings) that aligns spaces without paired data.

## References

- Yufa Zhou, Yixiao Wang, Xunjian Yin, Shuyan Zhou, Anru R. Zhang. "The Geometry of Reasoning: Flowing Logics in Representation Space." ICLR 2026. [arXiv:2510.09782](https://arxiv.org/abs/2510.09782) · [ICLR 2026 poster page](https://iclr.cc/virtual/2026/poster/10007922)
- Code: [github.com/MasterZhou1/Reasoning-Flow](https://github.com/MasterZhou1/Reasoning-Flow) · Dataset: [huggingface.co/datasets/MasterZhou/Reasoning-Flow](https://huggingface.co/datasets/MasterZhou/Reasoning-Flow)
- Karl Menger. "Untersuchungen über allgemeine Metrik." Mathematische Annalen, 1928 (origin of Menger curvature).
- Related on this site: [linear representation hypothesis](/blog/machine-learning/ai-interpretability/linear-representation-hypothesis), [Platonic Representation Hypothesis](/blog/paper-reading/ai-interpretability/position-the-platonic-representation-hypothesis)
