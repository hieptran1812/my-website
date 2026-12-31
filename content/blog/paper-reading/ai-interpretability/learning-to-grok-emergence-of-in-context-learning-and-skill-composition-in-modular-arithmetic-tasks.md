---
title: "Learning to Grok: How Transformers Compose Modular Arithmetic Skills In Context"
date: "2026-12-31"
publishDate: "2026-12-31"
description: "How a small transformer learns to solve modular arithmetic tasks it never saw, why that takes hundreds of training tasks, and which of two algorithms it runs at each depth."
tags: ["paper-reading", "grokking", "in-context-learning", "skill-composition", "modular-arithmetic", "interpretability", "mechanistic-interpretability", "neurips-2024-oral"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Learning to grok: Emergence of in-context learning and skill composition in modular arithmetic tasks"
  authors: "Tianyu He, Darshil Doshi, Aritra Das, Andrey Gromov"
  venue: "NeurIPS 2024 (Oral)"
  url: "https://arxiv.org/abs/2406.02550"
---

> [!tldr]
> - **The claim.** Train a small GPT on many tasks of the form $z = ax + by \bmod p$ without ever telling it $(a, b)$. With few training tasks it memorizes them. With at least 256 of the 841 possible tasks, it starts solving tasks it never saw, purely from examples in the prompt.
> - **The mechanism.** Two algorithms fit the behavior. *Ratio matching* finds one example proportional to the query and rescales it. *Modular regression* combines several examples. The four-layer model moves from the first to the second as the prompt gets longer; the two-layer model stays with the first.
> - **The surprise.** In the largest model at 256 training tasks, accuracy on unseen tasks rises and then falls while training accuracy stays high.
> - **The weak point.** The evidence is structural and behavioral. No head or MLP is ablated or patched, and the paper finds no clear MLP signature for the addition step that modular regression needs.

Suppose I show you two rows of numbers: $(4, 21) \to 5$ and $(2, 6) \to 19$. The rule is linear, the arithmetic wraps around at 29, and I will not tell you the coefficients. What comes after $(14, 2)$?

The query is some mixture of the two rows, and you mix the answers the same way. A transformer trained on such prompts has to discover a trick like that from next-token loss alone.

This paper asks when it does. The correct algorithm is known and the tasks can be counted, so we can ask cleanly: is the model recalling a task or inferring one?

![Figure 1 from He et al. (2024): the dataset, the four phases, accuracy against number of examples, and the circular representations](/imgs/blogs/learning-to-grok-emergence-of-in-context-learning-and-skill-composition-in-modular-arithmetic-tasks-fig1.webp)

*Figure 1 from He et al. (2024). (a) Each task is a table with some cells blacked out, flattened into a prompt. (b) Four phases for a six-layer model. (c) Accuracy against shots. (d, e) The circles we will meet later.*

## The setup: 841 tasks and two ways to be new

Classic grokking experiments train on one operation, such as addition mod $p$, and hide part of the table. That tests one kind of novelty: an unseen cell in a known table.

This paper adds a second kind. You can hand a cook a familiar recipe with new ingredients, or an unfamiliar recipe plus a few finished plates to taste. The first tests execution. The second tests whether they can work out the recipe.

A task is a pair of coefficients, and every example follows

$$
z_i^t = a^t x_i + b^t y_i \bmod p .
$$

Here $p$ is a prime (29 by default), $t$ indexes the task, $(a^t, b^t)$ is the **task vector**, and $(x_i, y_i)$ is the $i$-th **input vector**. All values are integers from 0 to $p-1$. There are $p^2 = 841$ tasks and 841 input vectors.

A prompt is a list of triples $x_1, y_1, z_1, x_2, y_2, z_2, \dots$ with up to 32 examples, one token per number. The loss is computed only on the $z$ tokens, because $x$ and $y$ are random and cannot be predicted. The task vector never appears. It is implicit in the labels.

### Four test sets

Two dials control training. The number of training tasks is $n_{\text{i.d.}}$ (i.d. means in-distribution), and $\alpha$ is the fraction of input vectors shown. Crossing seen and unseen for both gives four evaluation sets and four phases:

| Phase | Seen task, seen input | Seen task, new input | New task, seen input | New task, new input |
| --- | --- | --- | --- | --- |
| In-distribution memorization | Good | Poor | Poor | Poor |
| In-distribution generalization | Good | Good | Poor | Poor |
| Out-of-distribution memorization | Good | Poor | Good | Poor |
| Out-of-distribution generalization | Good | Good | Good | Good |

The bottom row is the interesting one: a rule never met, applied to an input never met. The paper draws the phase boundaries at 75% accuracy.

### What "out-of-distribution" means here

Training tasks are not sampled at random. They come in sets of four that form the corners of a rectangle in the $(a, b)$ grid, which the authors call the *rectangular rule*.

![A toy 7 by 7 grid of tasks with two rectangles of training tasks and one held-out task that reuses a seen a and a seen b](/imgs/blogs/learning-to-grok-emergence-of-in-context-learning-and-skill-composition-in-modular-arithmetic-tasks-1.webp)

*A toy version of the task grid with $p = 7$. The held-out task (4, 5) is a new pair, but its $a$ was seen in rectangle A and its $b$ in rectangle B.*

So a held-out task is a new *combination* on the same grid, not a new kind of function. With 512 of 841 tasks in training, 61% of the grid is covered (my arithmetic). Read "out-of-distribution" as "held-out task vector".

### Training would not start without scaffolding

Trained naively on many tasks at once, the model gets stuck: the loss plateaus around 3.0. Uniform guessing costs $\ln 29 \approx 3.37$, so that is barely better than nothing.

The fix has three parts:

- **Rectangular task selection.** If $a$ is already familiar from one task, a neighbor sharing it only requires learning $b$.
- **Balanced batches.** Every task appears equally often in every batch.
- **Aligned inputs.** All tasks in a batch share the same sequences of $(x, y)$. Only the labels differ.

The authors say that without the sequence design they could not make the model train. The rectangular rule is less essential: an appendix phase diagram uses random task selection and keeps the sequence design.

## Finding 1: task diversity switches the model from recall to inference

The figure below shows the six-layer model, one panel per test set. Move right for more training tasks and up for more inputs per task.

![Figure 3 from He et al. (2024): accuracy phase diagrams and training curves for the six-layer model](/imgs/blogs/learning-to-grok-emergence-of-in-context-learning-and-skill-composition-in-modular-arithmetic-tasks-fig2.webp)

*Figure 3 from He et al. (2024). Top: accuracy on the four sets, using early stopping and the best of three seeds. Bottom: curves over training steps and over number of shots, all at $\alpha = 0.6$.*

The two right-hand panels are almost entirely blue until $n_{\text{i.d.}} = 256$, then turn red over most of the range of $\alpha$. The jump between 128 and 256 tasks is abrupt. Seeing more inputs per task moves that boundary far less than it moves the in-distribution one.

The authors explain this as a change of job. With few tasks, the model can store every task vector. Its work at inference is **classification**: which of my known tasks produced these examples? An unfamiliar task has no entry.

As the list grows, storage runs out. The model is pushed toward **computing** what it needs from the prompt. The cost is a small drop in training accuracy.

Both modes count as in-context learning, since both use the examples. A model that improves with more shots may only be getting better at identifying a memorized task. In a related result, [data diversity selects between a shortcut and an induction head](/blog/paper-reading/ai-interpretability/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in).

### The skill can disappear again

For six layers and 256 tasks, accuracy on unseen tasks climbs during training and then decays. The end-of-training curve in panel (e) hovers near 35% at long prompts, while the early-stopped cell for the same setting is close to 80%. Both numbers are my readings from the plots.

The authors attribute this to competition between a memorizing circuit and a generalizing one, which memorization of 256 tasks eventually wins. With 512 tasks it does not, and accuracy at the end of training is above 90% at 31 shots.

This reverses the familiar grokking story, in which patience is rewarded. If you select checkpoints by training loss, you would pick the worse model.

### Depth and prime size

Here are approximate color readings of the $\alpha = 0.6$ row, all early-stopped and best of three seeds.

| Depth | Unseen task and input, 256 tasks | Unseen task and input, 512 tasks | Seen task and input, 512 tasks |
| --- | --- | --- | --- |
| 2 layers | about 4% | about 38% | about 55% |
| 4 layers | about 74% | about 81% | about 90% |
| 6 layers | about 80% | about 84% | about 92% |

*Read off the heatmap colors in Figures 3 and 4 of the paper, so good to a few points at best.*

Chance is about 3.4%. The two-layer model is clearly doing something, but it never gets near the paper's own 75% threshold. Its training accuracy also collapses, which fits the authors' claim that it lacks the capacity to memorize many tasks.

With larger primes ($p = 37$ and $p = 47$), the six-layer model needs more training tasks.

## Finding 2: two algorithms, and a shift between them

What procedure does the model run? The paper proposes two candidates. Both rest on linearity: whatever you do to the inputs, you may do to the outputs.

### Ratio matching

**The problem.** You have one example, $(x_1, y_1) \to z_1$. One equation cannot determine two unknown coefficients, so most queries are unanswerable. Which ones are not?

**The intuition.** To cook a recipe for twice as many people, double everything. This works only when the new order is an exact multiple of the old one.

**The math.** If some example $i$ and some integer $c_i$ satisfy

$$
c_i \, (x_i, y_i) = (x, y) \bmod p, \qquad \text{then} \qquad z = c_i \, z_i \bmod p .
$$

Here $(x, y)$ is the query and $c_i$ is the scale factor. When neither $x$ nor $x_i$ is zero, such a $c_i$ exists exactly when $y/x = y_i/x_i \bmod p$, which gives the method its name. Division mod $p$ means multiplying by the inverse, the number that multiplies with $x$ to give 1.

**When it fails.** It fails whenever no example shares the query's ratio.

### Modular regression

**The problem.** Most queries are not a multiple of any single example.

**The intuition.** Two walking directions that are not parallel can take you anywhere on a flat map. Know the cost of each step and you know the cost of any trip.

**The math.** Find coefficients $c_1, \dots, c_k$ such that

$$
\sum_{i=1}^{k} c_i \, (x_i, y_i) = (x, y) \bmod p, \qquad \text{then predict} \qquad z = \sum_{i=1}^{k} c_i \, z_i \bmod p .
$$

Here $k$ is the number of examples in the prompt. This works because $z$ is linear in $(x, y)$, so the same combination that builds the query builds its label. Ratio matching is the special case in which only one $c_i$ is non-zero.

**When it fails.** It fails if every example lies on the same line through the origin.

### Both, by hand

The prompt in the paper's Figure 5 begins with $(4, 21, 5)$ and $(2, 6, 19)$. The hidden task there is $(6, 6)$. I picked two queries to separate the methods.

![Worked example mod 29: ratio matching rescales one example to answer (8, 13); modular regression adds two rescaled examples to answer (14, 2)](/imgs/blogs/learning-to-grok-emergence-of-in-context-learning-and-skill-composition-in-modular-arithmetic-tasks-2.webp)

*Left: the query is twice example 1. Right: the query is no multiple of either example, but it is twice the first plus three times the second.*

- **Query $(8, 13)$.** Doubling example 1 gives $(8, 42, 10)$. Since $42 = 13 \bmod 29$, the inputs match, and the answer is 10. Check: $6 \cdot 8 + 6 \cdot 13 = 126 = 10 \bmod 29$.
- **Query $(14, 2)$.** Take $c_1 = 2$ and $c_2 = 3$. The inputs sum to $(14, 60)$, which is $(14, 2)$. The labels sum to $10 + 57 = 67 = 9 \bmod 29$. Check: $6 \cdot 16 = 96 = 9 \bmod 29$.

Neither calculation wrote down the task $(6, 6)$. A model can solve these prompts without any explicit representation of the coefficients.

### How the two leave different fingerprints

The authors fix a prompt, sweep the query over all 841 inputs, and compare what the model gets right with what ratio matching could solve.

![Figure 5 from He et al. (2024): grids of correct and incorrect predictions for four-layer and two-layer models, with the ratio matching prediction and the difference](/imgs/blogs/learning-to-grok-emergence-of-in-context-learning-and-skill-composition-in-modular-arithmetic-tasks-fig3.webp)

*Figure 5 from He et al. (2024). Row 1: model predictions. Row 2: queries ratio matching can solve. Row 3: the difference. Red marks extra successes; blue marks misses.*

The caption attributes row 2 to modular regression, but the label printed beside the row gives the ratio matching condition. I read row 2 as ratio matching.

With one shot, both models succeed almost only along the lines ratio matching predicts. By 13 shots they part ways. The four-layer grid is fully correct, far beyond what ratio matching allows. The two-layer grid still resembles the ratio matching map, with some extra hits and, by 31 shots, some misses.

So the four-layer model shows an **algorithmic shift**: the same weights behave like ratio matching on short prompts and like modular regression on long ones.

### How good could each algorithm be?

The paper does not give expected ceilings, so I worked them out. There are 30 lines through the origin when $p = 29$, and each non-zero input lies on exactly one. The chance that at least one of $k$ random examples shares the query's line is

$$
P_{\text{ratio}}(k) = 1 - \left(\frac{29}{30}\right)^{k} .
$$

Here $k$ counts random non-zero examples. This gives 3.3% at one shot, 35.6% at 13 and 65.0% at 31. For modular regression, all we need is two examples on different lines. That has probability $29/30$, or 96.7%, at two shots.

![Line chart of two probabilities against the number of examples: the chance that one example shares the query's line climbs slowly to 65 percent at 31 shots; the chance that two examples lie on different lines is 0 percent at one shot and 96.7 percent at two](/imgs/blogs/learning-to-grok-emergence-of-in-context-learning-and-skill-composition-in-modular-arithmetic-tasks-3.webp)

*My calculation for ideal versions of the two methods, not a measurement of the trained models.*

Put the trained models beside these ceilings. Counting light pixels in the paper's Figure 5, I get roughly 35% correct for the two-layer model at 13 shots and 58% at 31. Those sit close to the ratio matching values of 35.6% and 65.0%, which supports the authors' reading.

The four-layer model tells a less tidy story. An ideal regressor would answer nearly everything after two shots. On the plotted prompt the model gets only about 12%. It needs on the order of ten examples to become near-perfect, so "modular regression" describes the endpoint better than the path.

## Finding 3: circles that turn multiplication into rotation

The paper names three skills: **I. modular map**, encoding numbers so that modular operations are easy; **II. multiplication**, for rescaling an example; and **III. addition**, for combining examples.

### Why a logarithm helps

**The problem.** Multiplication mod $p$ looks scrambled. Doubling 13 gives 26, but doubling 15 gives 1.

**The intuition.** A slide rule multiplies by adding lengths, because its scale is logarithmic. The modular version bends that scale into a ring. Multiplying becomes turning a dial.

**The math.** For a prime $p$ there is a base $g$ whose powers visit every non-zero number once. For $p = 29$ the paper uses $g = 27$. The discrete logarithm $\log_g x$ is the exponent that produces $x$, and it satisfies

$$
\log_g (u v) = \log_g u + \log_g v \bmod (p-1) .
$$

Here $u$ and $v$ are any non-zero numbers mod $p$. Exponents wrap around at $p - 1 = 28$, so they naturally live on a circle with 28 stops. Division, needed for the ratio $y/x$, becomes subtraction.

![Six numbers on a circle ordered by discrete logarithm base 3 mod 7; multiplying by 2 always moves two steps around](/imgs/blogs/learning-to-grok-emergence-of-in-context-learning-and-skill-composition-in-modular-arithmetic-tasks-4.webp)

*A toy log circle with $p = 7$ and base 3. Multiplying by 2 moves every number two steps. Zero has no logarithm and sits apart.*

**A small check.** With base 3 mod 7, $\log 3 = 1$ and $\log 2 = 2$. Adding gives 3, and the number at position 3 is 6, which is $3 \cdot 2$.

**When it fails.** Zero has no logarithm, so it needs separate handling. And log circles help with products only. Adding two numbers on a log circle is not a rotation.

### What the heads show

In the two-layer model that generalizes, one first-layer head attends only to the current token and the two before it, which is the span of a single triple. The authors feed all 841 queries, concatenate this head's outputs at the $x$ and $y$ positions, and run principal component analysis (PCA), which finds the directions of largest variation.

![Figure 6 from He et al. (2024): attention maps and PCA projections for models trained on 512, 256 and 128 tasks](/imgs/blogs/learning-to-grok-emergence-of-in-context-learning-and-skill-composition-in-modular-arithmetic-tasks-fig4.webp)

*Figure 6 from He et al. (2024). (a, b) Heads from a model trained on 512 tasks. (c, d) First-layer heads from models trained on 256 and 128 tasks, which do not generalize.*

The result is a **circle of circles**. The position on the big ring is set by $\log_{27} x$, the position on each small ring by $\log_{27} y$, and zero sits in the middle. This picture stays the same across task vectors and shots, so the head acts as a general-purpose encoder.

A second-layer head looks back across earlier examples. Its rings rearrange with the task and the prompt, which the authors take as a sign that it carries task information.

With 256 or 128 training tasks, the two-layer model does not generalize, its attention maps become patchy, and the rings dissolve.

Two details keep the picture honest. The top two components explain only about 40% of the variance for the first-layer head and 20% for the second. And the four-layer model's number embeddings show no obvious circle: it builds the ring in a later layer.

### A guess at an open puzzle

The embeddings of two-layer models split numbers into two groups by whether $\log_{27} x$ is even or odd. The authors write that they do not know why.

I can explain the algebra, not the cause. Numbers with an even logarithm are exactly the non-zero perfect squares mod $p$. Evenness is also a one-bit summary that survives multiplication: even plus even is even, odd plus odd is even. Whether gradient descent finds it for that reason is untested.

For how such rings combine, see [the manifolds of modular addition](/blog/paper-reading/ai-interpretability/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio).

## Finding 4: watching the algorithm change inside the network

**The idea.** If a layer has computed some quantity, two inputs that agree on that quantity should look alike at that layer. So compare every pair of queries and see which pairs the network treats as the same.

**The math.** For layer $l$, let $h_y^l(x, y)$ be the standardized output vector at the query's $y$ token, with the earlier examples held fixed. The similarity between two queries is

$$
\cos\big(h_y^l(x,y),\, h_y^l(x',y')\big) = \frac{h_y^l(x,y) \cdot h_y^l(x',y')}{\lVert h_y^l(x,y) \rVert \, \lVert h_y^l(x',y') \rVert} .
$$

Here $(x, y)$ and $(x', y')$ are two queries. Doing this for all pairs gives an 841 by 841 matrix, and the same can be done at the $z$ token.

**A tiny reading example.** Queries $(1, 2)$ and $(2, 4)$ share the ratio 2. If a layer encodes $y/x$, that pair is bright. Under task $(2, 6)$ their labels are 14 and 28, so a layer that encodes the answer should keep them apart.

![Figure 7 from He et al. (2024): cosine similarity matrices showing ratio patterns in an intermediate layer and a change of pattern in the last layer as shots increase](/imgs/blogs/learning-to-grok-emergence-of-in-context-learning-and-skill-composition-in-modular-arithmetic-tasks-fig5.webp)

*Figure 7 from He et al. (2024). Top: layers that group queries by ratio. Bottom: the last layer groups by matched ratio at 2 shots and, in the four-layer model, by the answer at 16 shots.*

Three observations follow:

1. **Layer 3 of the four-layer model encodes ratios at every prompt length.** Its bright pairs satisfy $y/x = y'/x' \bmod p$. The authors infer that an MLP after the circle-of-circles head does the division.
2. **Layer 4 changes with prompt length.** At 2 shots it collapses most queries together and separates those whose ratio matches one of the two examples. At 16 shots it groups queries with equal $ax + by \bmod p$, which is the answer.
3. **The two-layer model stops at ratios.** Layer 1 shows the ratio pattern, and layer 2 separates the matched ratios.

This is the best evidence in the paper: the same weights show two organizing principles. But grouping by the correct answer is what *any* accurate solver must do by the last layer. It confirms an answer, not that a weighted sum produced it.

The authors looked for an MLP signature of skill III like the ones reported for single-task modular addition, and found no clear signals.

## Critique

**What is strong.** The task family is finite and exactly solvable, so "new task" and "correct algorithm" have precise meanings. Varying task diversity acts as a control for the circles. The query grids are a simple, reusable diagnostic.

**What is weak.**

- **No causal test.** The paper identifies "essential" heads by their appearance. It does not ablate them, patch them or swap their outputs. The authors believe the non-circular heads are not essential and leave that check for later.
- **Label noise does not fit the stated algorithm.** The four-layer model tolerates about 40% corrupted labels on long prompts. The regression equation offers no such protection: one wrong $z_i$ with a non-zero $c_i$ breaks the sum. The authors suggest a weighted average. Voting over small solutions seems likelier, a different algorithm.
- **"Two blocks are required" is asserted more than shown.** The abstract calls two blocks the smallest model that generalizes. I found no one-block result in the paper. The two-block model also stays well below the 75% threshold used to define the phase.
- **Transience is described unevenly.** The Figure 4 caption says it does not appear in smaller models. Appendix F says it can appear at four layers.
- **Best-of-three reporting.** Phase diagrams take the best of three seeds with early stopping. They show what is reachable, not what is typical.

**What is load-bearing and may not transfer.** The batch design gives aligned, noise-free contrast between tasks. The tasks are linear with no intercept, which is what makes one-example scaling work. The authors limit their claims to algorithmic data.

**What would change my mind.** I would accept modular regression as the mechanism, and not just as a good description, if two interventions worked. First, removing the first-layer ring by projecting out its principal components should destroy accuracy on unseen tasks, while removing an equal amount of variance elsewhere should not. Second, changing a single example's label inside the network should shift the four-layer prediction by a predictable multiple of that change. If the second test fails while accuracy stays high, the model is doing something else.

## What to take from it

- **Separate recall from inference.** Only tasks absent from training tell them apart.
- **Evaluate held-out tasks throughout training.** The six-layer model lost its best skill while its training metrics looked healthy. Compare [doubts about whether grokked circuits are worth the wait](/blog/paper-reading/ai-interpretability/is-grokking-worthwhile-functional-analysis-and-transferability-of-generalization).
- **Compute the ceiling of the algorithm you claim.** A short probability argument showed that the two-layer model performs about as well as ratio matching allows, and the four-layer model is far from ideal on short prompts.

## References

1. He, T., Doshi, D., Das, A., and Gromov, A. (2024). [Learning to grok: Emergence of in-context learning and skill composition in modular arithmetic tasks](https://arxiv.org/abs/2406.02550). NeurIPS 2024.
2. Code: [github.com/ablghtianyi/ICL_Modular_Arithmetic](https://github.com/ablghtianyi/ICL_Modular_Arithmetic).
3. On this site: [From shortcut to induction head](/blog/paper-reading/ai-interpretability/from-shortcut-to-induction-head-how-data-diversity-shapes-algorithm-selection-in).
4. On this site: [The manifolds of modular addition](/blog/paper-reading/ai-interpretability/on-the-geometry-and-topology-of-representations-the-manifolds-of-modular-additio).
5. On this site: [Is grokking worthwhile?](/blog/paper-reading/ai-interpretability/is-grokking-worthwhile-functional-analysis-and-transferability-of-generalization).
