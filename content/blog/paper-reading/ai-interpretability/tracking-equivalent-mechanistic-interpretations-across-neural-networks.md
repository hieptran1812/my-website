---
title: "Tracking Equivalent Mechanistic Interpretations Across Neural Networks: Comparing Algorithms Nobody Has Written Down"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How an ICLR 2026 paper tests whether two models run the same algorithm without interpreting either one, what its congruity score measures, and why its theorems promise less than they appear to."
tags: ["paper-reading", "mechanistic-interpretability", "interpretive-equivalence", "congruity", "causal-models", "representation-similarity", "circuit-analysis", "indirect-object-identification", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Tracking Equivalent Mechanistic Interpretations Across Neural Networks"
  authors: "Alan Sun, Mariya Toneva"
  venue: "ICLR 2026"
  url: "https://arxiv.org/abs/2603.30002"
---

> [!tldr]
> - **Claim.** We can test whether two models implement the same algorithm without knowing what that algorithm is. The authors call the relation *interpretive equivalence* and estimate it with a score called *congruity*.
> - **Why it matters.** If a small model is equivalent to a large one on a task, we could interpret the small one and transfer the answer.
> - **Best result.** On a toy task with six hand-written algorithms, same-algorithm pairs score 0.85 to 0.97. Sorting versus counting pairs average about 0.01.
> - **On real models.** On indirect object identification, Pythia models from 160M to 2.8B score 0.89 or higher with each other. GPT-2 against Pythia averages 0.13.
> - **Where it falls short.** GPT-2 medium scores only 0.56 with itself, the same as with Pythia-160M. My reading of the appendix is that the paper's lower bound can never be positive, and that its third theorem needs a missing condition.

Suppose we spend three months reverse engineering how a 160M-parameter model picks the right name in a sentence. Then someone asks whether a 2.8B-parameter model does it the same way. The usual answer is to spend another three months.

Alan Sun and Mariya Toneva ask whether we can skip that. Their question is narrower than "what is the algorithm?" It is only "is it the same algorithm?", and they want the answer without anyone writing either algorithm down.

I read the arXiv version (2603.30002v1, 32 pages, marked as the published ICLR 2026 conference paper), because the OpenReview PDF was not reachable from my tooling. Numbers below come from that version. Anything I computed is labeled author-computed, meaning by me, the author of this post.

## The problem: explanations are many, and comparing two of them is ill-defined

Mechanistic interpretability (MI) usually has two stages. First find a *circuit*, the part of the network that drives a behavior. Then attach an *interpretation*, a human-readable algorithm that explains the circuit.

Neither stage gives a unique answer. An earlier result by Méloux and colleagues, covered in [our post on identifiability](/blog/paper-reading/ai-interpretability/everything-everywhere-all-at-once-is-mechanistic-interpretability-identifiable), showed a many-to-many relationship. One circuit supports several interpretations, and one interpretation fits several circuits.

So comparing one circuit with one other circuit tells us little. Two circuits can look different and run the same algorithm.

The paper's move is to compare *sets*. Think of a recipe and every dish that could be cooked from it. Two recipes written in different languages are hard to compare directly. But if every dish that follows recipe one also follows recipe two, and the reverse, the recipes are the same in the sense that matters.

In the paper's words, two interpretations are equivalent if all of their possible *implementations* are equivalent. An implementation is any model that the interpretation correctly explains.

![Figure 1 from Sun and Toneva (2026): interpretations on the left, sets of circuits that implement them in the middle, and distances between their representations on the right](/imgs/blogs/tracking-equivalent-mechanistic-interpretations-across-neural-networks-fig1.webp)

The figure reads left to right. Interpretations $A_1$ and $A_2$ are unknown. Each owns a cloud of circuits. We draw a sibling $h^\star$ from the first cloud and ask, in representation space, whether $h_1$ sits closer to its sibling or to the rival model $h_2$.

If the two clouds are the same cloud, the sibling should have no advantage. That is the entire test.

## Congruity: does the sibling have an advantage?

### Making siblings without knowing the algorithm

The first obstacle is getting siblings. If we do not know the algorithm, how do we sample other models that share it?

The trick is to change parts that do not matter. If a head can be ablated without changing the behavior, then any explanation of that behavior should survive the ablation. Each such edit yields a "new" model with the same interpretation.

This step, called `GetImpl`, still requires knowing which components are unimportant. The authors argue this is easier than full circuit discovery, since no *minimal* circuit is needed. That distinction matters because [minimal circuit discovery is computationally hard](/blog/paper-reading/ai-interpretability/the-computational-complexity-of-circuit-discovery-for-inner-interpretability).

### Measuring distance between representations

The second ingredient is a distance between two models' hidden activations. The models may have different widths and depths, so we cannot subtract vectors directly. Instead we ask how well each one can be linearly mapped onto the other.

Let $H_i$ be the concatenation of all hidden representations of model $i$, viewed as a function of the input. The paper defines

$$
d_{\text{repr}}(R_1, R_2) = \max\left( \inf_{\|A\|_{op} \le 1} \|A H_1 - H_2\|,\; \inf_{\|B\|_{op} \le 1} \|H_1 - B H_2\| \right)
$$

Here $R_1$ and $R_2$ are the two representations, $A$ and $B$ are linear maps, and $\|\cdot\|_{op}$ is the operator norm, the most a map can stretch a vector. The `max` makes the distance symmetric. The norm limit stops a map from blowing up a tiny signal.

A small author-computed example shows what that limit does. Take one-dimensional activations on two inputs, $H_1 = (1, 2)$ and $H_2 = (3, 6)$.

- Mapping $H_2$ to $H_1$ needs $B = 1/3$, which is allowed. The error is zero.
- Mapping $H_1$ to $H_2$ needs $A = 3$, which is not allowed. The best legal choice is $A = 1$, leaving an error vector of $(2, 4)$ with length about 4.47.

So the distance is 4.47, even though one signal is just a rescaled copy of the other. As defined, this measure sees scale, not only geometry.

### Turning distances into a score

Now the voting. `ReprDist` returns 1 if the sibling is at least as close as the rival, and 0 otherwise. Congruity runs the vote in both directions. Write $p_1$ for the probability that $h_1$ is closer to its sibling than to $h_2$, and $p_2$ for the mirror image. Then

$$
\text{congruity} = 1 - |p_1 + p_2 - 1|
$$

If the two clouds are identical, each vote is a coin flip, so $p_1 = p_2 = 1/2$ and congruity is 1. If the clouds are far apart, siblings always win, so $p_1 = p_2 = 1$ and congruity is 0.

In code, the estimator is short. This is my sketch of the paper's Algorithm 1, with the two model-specific functions left abstract:

```python
def repr_dist(anchor, sibling, rival, d):
    """1 if the sibling is at least as close to the anchor as the rival."""
    return int(d(anchor, sibling) <= d(anchor, rival))

def congruity(h1, h2, n, get_impl, get_reprs, d):
    s = 0
    for _ in range(n):
        a, a_sib = (get_reprs(m) for m in get_impl(h1))
        b, b_sib = (get_reprs(m) for m in get_impl(h2))
        s += repr_dist(a, a_sib, b, d)
        s += repr_dist(b, b_sib, a, d)
    return 1 - abs(s / n - 1)
```

![Three toy cases of the congruity test: overlapping clouds give 1.00, separated clouds give 0.02, and a tight cluster nested inside a wide cloud gives a misleading 0.74](/imgs/blogs/tracking-equivalent-mechanistic-interpretations-across-neural-networks-1.webp)

### When the score misleads

The third panel is my own stress test. I drew one cloud from a wide 2D Gaussian and the other from a Gaussian ten times narrower with the same center. These sets are clearly different.

The narrow cloud's siblings nearly always win, so $p_2 \approx 0.98$. But a point in the wide cloud is usually closer to the center than to a random sibling, so $p_1 \approx 0.28$. The two errors nearly cancel, and congruity comes out at 0.74.

The formula only looks at the *sum* $p_1 + p_2$. A high score therefore needs a second look: report $p_1$ and $p_2$ separately, and check that both are near one half.

## The calibration task: six ways to spot a permutation

To know whether the score works, we need models whose algorithms are known. The authors use $n$-permutation detection. Given $n$ numbers, decide whether they are a rearrangement of ${1, \ldots, n}$. They fix $n = 10$.

They write six algorithms for it. Interpretations 1 to 4 begin by sorting. Interpretations 5 and 6 look for duplicates instead.

![Two algorithms on the same two inputs: sorting then checking neighbour differences, and counting how many entries are smaller, reach the same verdicts through different intermediate numbers](/imgs/blogs/tracking-equivalent-mechanistic-interpretations-across-neural-networks-2.webp)

The picture shows why the task suits the question. Interpretation 1 sorts and checks that neighbor differences are equal. Interpretation 6 replaces each number by how many entries are smaller and looks for a repeat. On $[3, 1, 4, 3]$ both say no, but the intermediate values are $(2, 0, 1)$ in one case and $(1, 0, 3, 1)$ in the other.

Each algorithm is written in RASP, a small programming language whose programs compile into transformers. A training method from earlier work then produces 100 variants per algorithm. These have 2 to 6 layers, 2 to 8 heads and embedding sizes from 32 to 2048, and are trained to keep the same causal structure.

That gives 600 models, all at 96% accuracy or better. Accuracy cannot tell them apart. Can congruity?

![Left panel of Figure 2 from Sun and Toneva (2026): congruity between the six interpretations, high on the diagonal and near zero between sorting and counting algorithms](/imgs/blogs/tracking-equivalent-mechanistic-interpretations-across-neural-networks-fig3.webp)

The diagonal, where both models share an algorithm, runs from 0.85 to 0.97. Everything off the diagonal is lower.

The off-diagonal structure is the more interesting part. Pairs among the four sorting algorithms land between 0.18 and 0.68. Sorting against counting never exceeds 0.05. The score behaves like a graded family resemblance, not just a yes or no.

One small mismatch: the text gives the average within the sorting group as 0.43. Averaging the six printed off-diagonal cells gives 0.46 (author-computed), and including the diagonal gives 0.58. The conclusion does not change.

There is also a caveat about what "correct algorithm" means here. Interpretation 3 sorts, adds the reversed list, and checks that all sums match. As described, it accepts $[1, 1, 4, 4]$, whose sums are all 5, though that is not a permutation. By my count about 0.9% of all length-10 sequences over 1 to 10 are false accepts of this kind. The algorithm is approximately right, which the paper's definition of a faithful interpretation allows.

## Real models: does Pythia-2.8B do what Pythia-160M does?

The second experiment uses indirect object identification (IOI). In "When John and Mary went to the store, John gave the drink to", the model should say "Mary".

This is a good testbed because two earlier studies did the slow work. One found that GPT-2 small and medium use the same circuit. The other found that Pythia models share a consistent circuit across sizes, one that differs from GPT-2's. We covered the second in [LLM circuit analyses are consistent across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale).

For each model, the authors make 10 siblings. They run a sentence with the names swapped, then patch those activations into heads outside the known circuit. Distances are computed on 200 IOI sentences.

![Center panel of Figure 2 from Sun and Toneva (2026): congruity between GPT-2 and Pythia models on indirect object identification, with red lines separating the two families](/imgs/blogs/tracking-equivalent-mechanistic-interpretations-across-neural-networks-fig4.webp)

The block structure is visible at a glance. The paper's averages are:

| Comparison | Mean congruity (paper) | Range of cells in the figure |
| --- | --- | --- |
| Pythia with Pythia | 0.92 | 0.89 to 0.99 |
| GPT-2 with GPT-2 | 0.73 | 0.56 to 0.83 |
| GPT-2 with Pythia | 0.13 | 0.00 to 0.56 |

The Pythia row is the headline. Pythia-160M and Pythia-2.8B score 0.89, which the authors read as license to interpret only the small one on this task.

I would hold back on the GPT-2 half. The group averages include the diagonal, where a model is compared with itself. GPT-2 medium scores 0.56 against itself. It also scores 0.56 against Pythia-160M, supposedly a different algorithm.

GPT-2 small against Pythia-410M reaches 0.47. The authors call these cross-family values unexplained and suggest similar name-mover heads as a possible cause. They do not discuss the low self-score.

A self-score should be 1 in expectation, because both sides are draws from the same set. When a model fails that check, its other cells cannot be read at face value. The diagonal is the control, and one of six controls came back weak.

## Next-token prediction: borrowing a simpler task

The third experiment compares two *tasks* inside one model. Next-token prediction is too broad to write an algorithm for. Part-of-speech tagging is narrow: given `tree:noun; run:verb; quick:adverb; fluffy:`, output `adjective`.

If GPT-2 predicts some kinds of token using a process similar to tagging, then tagging becomes a simpler stand-in for that slice.

The authors patch each attention head to find the ones that matter for tagging, and pick ten (such as 4.11 and 6.8). They average those activations into a function vector, a single vector that carries the task. Then they compare it with last-token representations from 100 sentences of web text, grouped by the kind of token that comes next.

![Right panel of Figure 2 from Sun and Toneva (2026): congruence and effect size between part-of-speech identification and next-token prediction, by token type](/imgs/blogs/tracking-equivalent-mechanistic-interpretations-across-neural-networks-fig5.webp)

The control group of all tokens scores 0.48 in the text (the bar looks nearer 0.50). Articles and prepositions are indistinguishable from it. Closing brackets and terminal punctuation both rise to roughly 0.78, with a Cohen's $d$ (difference in units of standard deviation) of about 0.55. Those two values are my readings from the bars.

The story fits: predicting where a sentence ends needs grammar, while choosing between "a" and "the" needs meaning. But the token groups were chosen by hand, and the authors say so.

There is also a tension in their account. They call closing brackets a skip-trigram, a shallow pattern that does not need sentence understanding. A shallow bracket matcher scoring as high as sentence-final punctuation suggests the measure may be picking up something simpler than shared grammar.

One more mismatch: the text says both general punctuation and opening brackets reach statistical significance with small effects. The figure puts a star on punctuation but none on opening brackets.

## The theory: sets of circuits and how far apart they are

The second half of the paper gives this procedure a formal base. It builds on causal abstraction, which treats a network as a graph of variables. A simpler graph *abstracts* it when a mapping between them, called an alignment, respects both values and interventions.

Three objects matter:

- A **circuit** $K$ is a causal graph with real-valued variables that reproduces the model on a task.
- An **interpretation** $A$ is a graph that abstracts the circuit, with output error at most $\eta$.
- The **implementations** $\Pi^{-1}(A)$ are all the circuits, on a fixed architecture, that $A$ explains through some alignment in an allowed class $\Pi$.

Restricting the class $\Pi$ is essential. With unlimited alignments, almost anything abstracts to anything, a problem examined in [the non-linear representation dilemma](/blog/paper-reading/ai-interpretability/the-non-linear-representation-dilemma-is-causal-abstraction-enough-for-mechanistic-interpretability). The paper proves its own version: if we drop the fixed level of abstraction, equivalence collapses to "same input-output behavior".

### Two numbers for a set

![Figure 3 from Sun and Toneva (2026): two overlapping sets of implementations, with the gap between sets labelled interpretive equivalence and the width of a set labelled interpretive compression](/imgs/blogs/tracking-equivalent-mechanistic-interpretations-across-neural-networks-fig2.webp)

The distance between two interpretations is the Hausdorff distance between their implementation sets:

$$
d_{\text{interp}}(A_1, A_2) = d_H\left(\Pi_1^{-1}(A_1),\; \Pi_2^{-1}(A_2)\right)
$$

In plain words, take the worst-placed circuit in either set and ask how far it must travel to reach the other set. Zero means the closed sets coincide.

The second number is *interpretive compression*, the width of a set:

$$
\kappa(A, K, \Pi) = \sup_{F, F' \in \Pi^{-1}(A)} d(F, F')
$$

where $F$ and $F'$ are two implementations and $d$ is a distance between their activations. A vague interpretation such as "it maps input to output" fits every circuit, so its compression is maximal. A fully detailed one fits only itself, so its compression is zero.

I find this the most reusable idea in the paper. It puts a quantity on the feeling that some explanations say very little.

### The upper bound

Main Result 1 says that similar representations imply similar interpretations, up to slack:

$$
d_{\text{interp}}(A_1, A_2) \le \kappa_1 + \kappa_2 + 2\omega + d_{\text{repr}}(R_1, R_2) + \delta_1 + \delta_2 + \Delta
$$

The terms are easier to absorb one at a time:

- $\kappa_1, \kappa_2$ are the compressions of the two interpretations on the first circuit.
- $\omega$ is how much of the circuit's measurable state the representations fail to capture.
- $\delta_i$ is how badly each layer of model $i$ can be linearly converted to and from the model's output.
- $\Delta$ bounds the output difference between the two models.

The proof is a chain of triangle inequalities. Its message is sensible: if explanations are vague, matching representations prove little.

### The lower bound, and why it is weaker than it looks

Main Result 2 goes the other way. If two interpretations are $\varepsilon$-equivalent, then

$$
\varepsilon \ge \frac{d_{\text{repr}}(R_1, R_2) - (\delta_1 + \delta_2 + \Delta)}{\text{Lip}(\rho_1) + 1}
$$

where $\text{Lip}(\rho_1)$ measures how strongly the circuit-to-representation map can amplify a change. Read naively, very different representations force different interpretations.

Now look at the paper's own Lemma G.3. Under the same definitions, with no reference to interpretations at all, it proves

$$
d_{\text{repr}}(R_1, R_2) \le \delta_1 + \delta_2 + \Delta
$$

The argument is short. Each layer can be decoded to the output within $\delta_1$, the outputs differ by at most $\Delta$, and the other model's layers can be rebuilt from its output within $\delta_2$. Chain those three and any two representations are that close. The lemma's proof takes the largest error across layers as the norm, and the proof of Main Result 2 calls this same lemma, so the two results share its conventions.

Put the lemma into Main Result 2 and the numerator can never be positive. The theorem is true, but it only says that $\varepsilon$ is at least zero or some negative number.

![A number line showing that measured representation distance must fall below the sum of three slack terms, so subtracting that sum never gives a positive number](/imgs/blogs/tracking-equivalent-mechanistic-interpretations-across-neural-networks-4.webp)

This is my reading, not a point the authors raise. With illustrative slacks of 0.20, 0.20 and 0.10, any measured distance is capped at 0.50. A distance of 0.35 yields a numerator of $-0.15$.

The cause is the definition of a representation, which requires *every* layer to be interchangeable with the output up to $\delta_i$. When those errors are small, two models with similar outputs must have similar representations, whatever their algorithms. When the errors are large, the cap is loose, but the theorem subtracts the same large number.

There is a smaller issue too. Following the printed proof, I get a coefficient of ${2\,\text{Lip}(\rho_1)}$ where the theorem states $\text{Lip}(\rho_1) + 1$. The lemma above makes the stated inequality hold anyway.

### The link to congruity

Main Result 3 connects the theory to the score. It bounds $p$, the expected value of `ReprDist`:

$$
p \ge 1 - \inf_{\varepsilon \gt 0} \Big( P[d_{\text{repr}}(F_1, F_2) \gt \kappa + \varepsilon] + P[d_{\text{repr}}(F_1, F_3) \lt d_{\text{interp}} - \varepsilon] \Big)
$$

Here $F_1, F_2$ implement $A_1$, $F_3$ implements $A_2$, and $\kappa$ is short for the first interpretation's compression. I use the appendix form, since the main text prints the second probability outside the infimum.

The intuition is good. Siblings win unless one of two things happens: siblings are unusually spread out, or a rival lands unusually close.

As printed, though, $\varepsilon$ can be any positive number. As long as the distances are finite, a huge $\varepsilon$ sends both probabilities to zero, and the bound claims $p \ge 1$ always. That contradicts the paper's own remark that identical sets, sampled the same way, give $p = 1/2$.

The repair looks simple. The proof needs "siblings are within $\kappa + \varepsilon$" and "rivals are at least $d_{\text{interp}} - \varepsilon$ away" to force the sibling to win. That follows when $\kappa + \varepsilon \le d_{\text{interp}} - \varepsilon$, or

$$
\varepsilon \le \tfrac{1}{2}\left(d_{\text{interp}}(A_1, A_2) - \kappa\right)
$$

This is my condition, not the paper's, and a different repair may exist. With this one, the guarantee only applies when the gap between two interpretations exceeds the width of the first one's set. For vaguer explanations the score may still work, but this theorem does not say so.

## Critique

**What is strong.** The question is well chosen. "Same or different?" is easier than "what is it?", and comparing sets of implementations is a clean way around non-identifiability. The calibration experiment is also the right kind of evidence, since it uses known algorithms, varied architectures and matched accuracy.

**The empirical case does not rest on the theorems.** The abstract advertises necessary and sufficient conditions. Given the points above, I would treat the upper bound as informative, the lower bound as empty under its assumptions, and the third result as needing an extra condition. The support for congruity is Figure 2.

**The metric in the code is not the metric in the theory.** The paper defines distance with norm-limited linear maps. The [released code](https://github.com/alansun17904/interp-equiv) I inspected fits cross-validated ridge regressions and scores the square root of held-out $R^2$, the share of variance explained. That largely ignores overall scale, so my 4.47 example would score as a near-perfect match. It is a reasonable choice, but the bounds do not cover it directly.

**Small samples pull scores down.** Because of the absolute value, noise in either direction lowers congruity. I simulated Algorithm 1 on two *identical* 2D clouds to see how much.

![Expected congruity for two identical sets as the number of rounds grows, rising from 0.38 at one round to 0.80 at ten and 0.94 at one hundred](/imgs/blogs/tracking-equivalent-mechanistic-interpretations-across-neural-networks-3.webp)

With 10 rounds, perfect equivalence averages 0.80. With 100 it reaches 0.94. The paper reports 100 variants per toy interpretation and 10 siblings per pretrained model, but I could not find the number of rounds $n$ for either experiment. Without it, a score of 0.73 is hard to interpret.

**The siblings are close relatives.** In the toy task, implementations differ in architecture and weights. In the IOI task, they are the same network with a few heads patched. Those cover only a tiny corner of all models that share the algorithm. The authors concede that the interventions decide which level of interpretation is being compared.

**It does not remove the circuit work.** For IOI, siblings were made by leaving known circuit heads alone. The authors point to patching scores as a cheaper route, but there is no experiment showing congruity still works when unimportant heads are chosen that way.

**A missing control.** I would like to see two models with matched outputs, different known algorithms and *similar* representations, or the reverse. All six toy algorithms are allowed to differ freely in geometry, so we do not learn how the score behaves when geometry and algorithm come apart.

**What would change my mind.** Three results would make me trust congruity as a screening tool for large models:

- Self-scores near 1 for every pretrained model, with $n$, $p_1$ and $p_2$ reported.
- A blind prediction on a model pair whose circuits were only studied afterwards.
- Stable scores when the sibling-making procedure is swapped for a different one.

## How I would use this today

Treat congruity as triage, not proof. If a small and a large model score high, it is a reason to try transferring an existing explanation, then check it with direct interventions on the large model. If they score low, do not assume the explanation carries over.

Always run the diagonal first. If a model does not match itself, either there are too few rounds or the siblings are not really siblings, and the rest of the table should wait.

And borrow the notion of compression even if you never compute the score. Before defending an interpretation, ask how many clearly different circuits it would also describe. If the answer is "most of them", the explanation is safe mainly because it is empty.

## References

- Alan Sun and Mariya Toneva. *Tracking Equivalent Mechanistic Interpretations Across Neural Networks*. ICLR 2026. [arXiv:2603.30002](https://arxiv.org/abs/2603.30002), [conference page](https://iclr.cc/virtual/2026/poster/10011083), [code](https://github.com/alansun17904/interp-equiv).
- Related on this site: [Is mechanistic interpretability identifiable?](/blog/paper-reading/ai-interpretability/everything-everywhere-all-at-once-is-mechanistic-interpretability-identifiable)
- Related on this site: [LLM circuit analyses are consistent across training and scale](/blog/paper-reading/ai-interpretability/llm-circuit-analyses-are-consistent-across-training-and-scale)
- Related on this site: [The computational complexity of circuit discovery](/blog/paper-reading/ai-interpretability/the-computational-complexity-of-circuit-discovery-for-inner-interpretability)
