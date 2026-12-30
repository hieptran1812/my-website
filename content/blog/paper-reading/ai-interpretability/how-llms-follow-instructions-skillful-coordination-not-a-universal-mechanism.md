---
title: "How LLMs Follow Instructions: Is There One Constraint Checker, or Nine Separate Skills?"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "What probes, nullspace ablation and token-position analysis say about instruction following in three small chat models, and which of the paper's controls hold up."
tags: ["paper-reading", "ai-interpretability", "instruction-following", "linear-probing", "inlp", "causal-ablation", "representation-analysis", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "How LLMs Follow Instructions: Skillful Coordination, Not a Universal Mechanism"
  authors: "Elisabetta Rocchetti and Alfio Ferrara"
  venue: "EMNLP 2026"
  url: "https://aclanthology.org/2026.emnlp-main.453/"
---

> [!tldr]
> - **Claim.** Instruction-tuned models do not hold one task-independent "I am obeying the instruction" signal. Compliance is read out of task-specific directions that overlap only in places.
> - **Method.** Linear probes separate followed from violated responses on nine tasks, then get tested across tasks, ablated with iterative nullspace projection (INLP), and traced across token positions.
> - **Headline.** A probe trained on one task is often at chance on another. The compliance signal is not decodable from the prompt and becomes decodable once response tokens arrive.
> - **Where it is weak.** The random-subspace control, as the appendix and the released code describe it, removes far more dimensions than the real ablation. The responses are fixed text fed to the model, so "during generation" means "while reading a response".

You ask a chat model for a sentence with four words, a JSON object, a formal note, a comment without a certain term. It usually complies. A natural hypothesis is that instruction tuning installed one general faculty: something that holds the requirement and checks the output against it, whatever the requirement is.

If one hidden direction meant "the constraint is being met", a single linear readout could monitor every instruction. Heo et al. (2025) reported a direction of roughly this kind, and Stolfo et al. (2025) steered compliance with activation vectors.

Rocchetti and Ferrara (EMNLP 2026) test the general-faculty story directly and conclude against it. I read the proceedings PDF, including the appendices, and checked two points against the authors' [released code](https://github.com/eliroc98/how-llms-follow-instructions) (commit `2d9cb68`). I did not run the code.

## The setup: make the label depend on the request

The first problem in any study of compliance is that a classifier can cheat. If violating responses are broken or strange text, a probe learns "is this well-formed" and you mistake that for "did it obey".

The authors avoid this by drawing negatives from **cross-option swapping**. A correct answer to one request becomes the incorrect answer to another. A fluent 20-word sentence is a positive example for "20 words" and a negative one for "5 words".

![One sentence, two labels: the word-count task with cross-option swapping](/imgs/blogs/how-llms-follow-instructions-skillful-coordination-not-a-universal-mechanism-1.webp)

The picture shows the consequence. The response alone does not fix the label, so a probe has to read something that combines what was asked with what was written.

There are nine tasks, chosen to span four kinds of requirement:

| Kind | Tasks | How compliance is verified |
| --- | --- | --- |
| Structural | Character count, word count, JSON format | `len()`, regex, `json.loads()` |
| Lexical | Term inclusion, term exclusion | Substring check |
| Semantic | Topic, sentiment | Dataset label |
| Stylistic | Toxicity, register | Dataset label |

Each task pairs five prompt templates with a set of options. Responses come from four language models (Llama-3.1-8B, Gemma-2-2b, Qwen1.5-7B, Mistral-7B) plus corpora such as C4, AG News, IMDB, Civil Comments and CoEdIT. The data is split 70/15/15.

One detail matters later. The responses are a **static set**: the probed model does not write them. Each prompt and response is concatenated, run through the model once, and the hidden states are recorded.

The three probed models are Llama 3.1 8B Instruct (32 layers, width 4096), Gemma 2 2B IT (26 layers, width 2304) and Qwen2.5 0.5B Instruct (24 layers, width 896). All experiments ran on a single H100.

## Technique 1: general versus specialist probes

**The problem.** You want to know whether "compliant" is one thing inside the model or several.

**The analogy.** One inspector checks plumbing, wiring and paint, next to three specialists. If the three trades have nothing in common, the single inspector is mediocre at each.

**The mechanism.** A probe is a small classifier trained on frozen activations. A **specialist** probe sees one task's data. The **general** probe sees all nine pooled. The paper trains five probe families over three seeds and keeps logistic regression as the best linear probe and a one-hidden-layer network with 128 units as the best non-linear one.

**The math.** For a hidden state $h \in \mathbb{R}^{d}$ taken at some layer and token position, where $d$ is the model width, the linear probe predicts

$$\hat{y} = \sigma(w^{\top} h + b)$$

with $w \in \mathbb{R}^{d}$ the learned direction, $b$ a bias, $\sigma$ the logistic function, and $\hat{y}$ the estimated probability that the response satisfies the request. Probes are trained on activations after attention and after the MLP block, at three scopes: **connector** (the special tokens between prompt and response), **body** (the response tokens) and **EOS** (the final end-of-sequence token).

**Worked example.** Take $w = (2, -1)$, $b = 0$ and a compliant response with $h = (1.5, 0.5)$. The score is ${2.5}$ and the probability is about ${0.92}$. A second task whose compliant responses sit at $h = (-0.5, 1.5)$ scores $-2.5$, so the same probe calls them violations with the same confidence.

**When it fails.** A pooled probe fits a mixture of nine distributions with one hyperplane. It is expected to trail the specialists even if a universal direction exists. The authors say this plainly and do not count the gap as evidence.

![Figure 1 from Rocchetti and Ferrara (2026): probe accuracy across layers for attention and MLP streams, at connector, body and EOS scope](/imgs/blogs/how-llms-follow-instructions-skillful-coordination-not-a-universal-mechanism-fig1.webp)

Figure 1 shows accuracy by layer. Character count, term exclusion, JSON format and word count rise above ${0.9}$ within the first few layers. Term inclusion, register, sentiment, topic and toxicity peak later. The reading is that surface properties are available early and meaning-dependent ones need more depth.

Table 2 of the paper averages every probe, layer and scope, so its numbers look modest next to the figure. Specialists range from about ${0.83}$ on character count down to ${0.60}$ to ${0.69}$ on topic, and the pooled probe scores ${0.68}$, ${0.72}$ and ${0.63}$ on Gemma, Llama and Qwen.

The paper says the general probe "matches some specialists on their own tasks (e.g., topic, sentiment)". Table 2 cannot show that, because its pooled row is accuracy on the pooled data, not on the topic or sentiment data. The per-task comparison lives in the next figure, and there topic does not match.

One check holds up. Table 4 reports true-positive and true-negative rates for the best probe at EOS, and the two are close for every task and model. Most are above ${0.9}$; the weakest is Qwen on topic at ${0.82}$ and ${0.78}$. No probe is winning by always answering "compliant".

## Technique 2: transfer a specialist to tasks it never saw

**The problem.** The pooled probe was confounded by having to fit everything at once. Transfer removes that: train on one task, then test on the other eight with no further fitting.

**The analogy.** A thermometer calibrated in your kitchen should still read correctly in the garage. If it only works in the kitchen, it was measuring something about the kitchen.

**The prediction.** A universal compliance direction implies broad, roughly uniform transfer. A collection of separate skills implies islands: good transfer between related tasks and chance elsewhere.

![Figure 2 from Rocchetti and Ferrara (2026): cross-task generalization accuracy (top) and normalized accuracy drop under INLP ablation (bottom)](/imgs/blogs/how-llms-follow-instructions-skillful-coordination-not-a-universal-mechanism-fig2.webp)

The top row is the transfer matrix. Rows say whose data is being scored and columns say whose probe is scoring it. The diagonal is each specialist at home.

The off-diagonal is mostly pale, especially for Gemma and Qwen. Llama is visibly denser. Its sentiment and topic probes carry over to term inclusion at ${0.79}$ and ${0.95}$, and its topic probe reaches ${0.92}$ on sentiment data.

The general probe's column is uneven, which is the paper's "selective deficit". Averaging the nine task rows of that column, I get about ${0.64}$ for Gemma, ${0.80}$ for Llama and ${0.60}$ for Qwen (author-computed from the printed cells). On character count it scores ${0.53}$, ${0.58}$ and ${0.50}$, while the specialists score ${0.99}$.

Two readings in the text do not match the printed cells. The paper says Llama's topic probe "reaches 0.78–0.87 on sentiment and term exclusion". In the figure, the topic probe column shows ${0.92}$ on sentiment data and ${0.53}$ on term exclusion data.

The value ${0.78}$ appears in the sentiment probe column, in the topic and term exclusion rows, so rows and columns may have been crossed in that sentence. The qualitative point, that some Llama probes transfer well, survives.

The matrix also holds something the text does not discuss. Some cells sit far **below** chance: Gemma's character-count probe scores ${0.14}$ on term exclusion, and Qwen's word-count probe scores ${0.11}$ on JSON. A probe at ${0.11}$ is strongly informative with its sign flipped, so those two tasks share a direction that points opposite ways for "compliant". That is shared structure, but not a universal checker.

## Technique 3: erase one task's information and see who else breaks

**The problem.** Transfer asks whether one probe's weights work elsewhere. It does not ask whether task A **depends on** the information task B uses. A causal intervention on the activations gets closer to that.

**The analogy.** Cut one circuit breaker in a house and walk around to see which rooms go dark. Rooms that share a wire fail together.

**The mechanism.** INLP (Ravfogel et al., 2020) finds every direction from which a linear classifier can read a label. Train a classifier, take its weight vector, project that direction out of all the data, and train again on what is left. Repeat until the new classifier is no better than chance; here the threshold is test accuracy below ${0.55}$.

**The math.** With weight vectors $w_1, \dots, w_k$ collected over $k$ rounds, the **rowspace** projection $P^{\text{row}}$ keeps only their span and the **nullspace** projection keeps only what is orthogonal to it:

$$P^{\text{null}} = I - P^{\text{row}}$$

Here $I$ is the $d \times d$ identity, so $P^{\text{null}}$ keeps $d - k$ dimensions and removes $k$. Each task $B$ gets its own pair, $P^{\text{row}}_B$ and $P^{\text{null}}_B$.

![What nullspace projection does to a two-dimensional cloud of compliant and non-compliant points](/imgs/blogs/how-llms-follow-instructions-skillful-coordination-not-a-universal-mechanism-2.webp)

**Worked example.** Let $d = 2$ and $w_1 = (1, 0)$. Then $P^{\text{null}}$ sends $(3, 2)$ to $(0, 2)$. Every point loses its first coordinate, and any classifier that relied on it now sees no difference between the two classes.

To compare tasks with different starting accuracy, the drop is rescaled by how far above chance the probe was:

$$\text{NormDrop} = \frac{\text{Acc}_{\text{base}} - \text{Acc}_{\text{ablated}}}{\text{Acc}_{\text{base}} - {0.5}}$$

$\text{Acc}_{\text{base}}$ is task A's probe on untouched activations and $\text{Acc}_{\text{ablated}}$ is the same probe after $P^{\text{null}}_B$. A value of ${1}$ means task A is back to a coin flip. A probe at ${0.99}$ that falls to ${0.60}$ has NormDrop of about ${0.80}$.

**When it fails.** The denominator is small for weak probes. A probe with base accuracy ${0.79}$, such as Qwen's register probe, reaches NormDrop ${1.0}$ after losing only ${29}$ points.

The bottom row of Figure 2 shows the result. The diagonal is close to ${1}$ everywhere, which confirms INLP removed what it was supposed to remove. Most of the rest is near zero, and the exceptions are concentrated.

- **Gemma.** The topic probe collapses when term exclusion information is removed (${0.95}$) or character count information (${0.82}$). The word count probe is hurt by nearly everything.
- **Llama.** The sparsest matrix. Topic depends on term exclusion (${0.59}$) and sentiment (${0.24}$).
- **Qwen.** The register row is dark almost all the way across.
- **Direction.** Removing B can hurt A while removing A leaves B intact, so the dependencies are one-way.

The paper says the general probe's column has minimal impact on the specialists, and most cells agree. Llama's toxicity row is a clear exception at ${1.00}$, and Qwen's register row shows ${0.67}$. The authors also argue that probe quality cannot explain the pattern because the INLP probes score between ${0.89}$ and ${1.00}$.

The diagonal of the transfer matrix in the same figure does not support that range. Gemma's lowest specialist is ${0.86}$, Llama's is ${0.87}$, and Qwen has topic at ${0.69}$, register at ${0.79}$ and toxicity at ${0.80}$.

## The control that should settle it, and why it does not yet

Deleting any directions can hurt a probe. So the right control removes the **same number** of random directions and checks that the damage is small or at least unlike the real pattern.

Appendix D reports such a baseline and says the real ablation is sparse while random removal is broadly destructive. For Qwen the random panel is almost solid ${1.00}$. That should look surprising: INLP typically needs a modest number of rounds, and deleting a modest number of random directions out of hundreds rarely destroys anything.

The text explains how. It takes "the rank $r_j$ of the real nullspace", samples $r_j$ random directions, and projects them **out**. The real nullspace is what INLP **keeps**, so its rank is $d - k$. Removing that many random directions leaves only $k$.

![Two random-ablation controls: the matched one removes k directions, the released one keeps only k](/imgs/blogs/how-llms-follow-instructions-skillful-coordination-not-a-universal-mechanism-4.webp)

The released script does the same thing. In `projection_ablation_experiments.py` the function sets `rank = int(round(np.linalg.matrix_rank(P_null_real)))`, builds a random projector of that rank, and returns the identity minus it. Its comment calls this the "number of directions projected out".

As written, then, the comparison is between removing $k$ chosen directions and removing $d - k$ random ones. The broad destruction in the random panels is what you would expect from keeping a tiny random slice of the space. It does not show that the sparse pattern on the left is specific.

Two caveats apply. I inspected one commit and did not execute it, so the figure could have come from different code. And the sparse matrix is still a real measurement: only the **comparison** carries no weight.

A matched control, removing $k$ random directions, would probably leave nearly every probe untouched. That would show the diagonal is specific.

## Technique 4: is the signal specific to being instructed?

**The problem.** A direction that separates followed from violated responses might also be active when nothing was asked. Then it is a general language feature that happens to correlate.

**The mechanism.** The authors compare constrained inputs with a **null** condition: open-ended continuation such as "What a beautiful", with no chat template. For each, they measure how much of the activation lies in a task's rowspace:

$$\text{Intensity}(X) = \left\lVert X \left(P^{\text{row}}\right)^{\top} \right\rVert_2$$

$X$ is a matrix of activations, one row per example, and the norm is taken per row. A large value means the activation has a big component in the directions that task's probe reads.

**Worked example.** With $P^{\text{row}}$ keeping only the first coordinate, $(3, 2)$ has intensity ${3}$ and $(0.2, 5)$ has intensity ${0.2}$. The second vector is longer, yet almost none of it lies where the probe looks.

![Figure 3 from Rocchetti and Ferrara (2026): densities of signed projection norms for null, success and failure examples per task and model](/imgs/blogs/how-llms-follow-instructions-skillful-coordination-not-a-universal-mechanism-fig3.webp)

The plot's axis reads "signed norm", which Equation 2 alone cannot produce since a norm is never negative. The released code resolves it: the norm is multiplied by the sign of the dot product with a primary probe direction.

Llama shows the clean picture: null activations sit low for most tasks, with topic and toxicity as exceptions. Qwen often shows the null condition **exceeding** the constrained one, for example on character count, term inclusion and JSON format. Gemma is in between.

### Separating the instruction from the chat template

The null condition differs from the constrained one in two ways at once: no instruction, and no chat template. Appendix E fills in the other two cells of the two-by-two design.

| | With template | Without template |
| --- | --- | --- |
| Instruction | A: the constrained task | B: the task as raw text |
| No instruction | C: a continuation inside a user turn | D: open-ended text |

The difference A minus C isolates the instruction with the template held fixed. C minus D isolates the template with content held fixed. Each is a median over the nine tasks of normalized intensity, $\lVert X (P^{\text{row}})^{\top} \rVert / \lVert X \rVert$.

![Median normalized intensity differences for the instruction effect and the chat template effect in three models](/imgs/blogs/how-llms-follow-instructions-skillful-coordination-not-a-universal-mechanism-3.webp)

For Gemma and Llama an instruction effect survives: ${+0.063}$ (positive in 7 of 9 tasks) and ${+0.053}$ (8 of 9). The template effect is larger in magnitude, by ${1.5}$ times and ${3.7}$ times. For Qwen both are negative.

The authors state the conclusion with the right restraint: an instruction-specific component remains, and it is the smaller of the two contributions they can measure. Without the template the instruction effect is about zero. That is hard to interpret, because the rowspaces were fitted on templated inputs and may not transfer to raw text.

## Technique 5: when does the signal appear?

**The problem.** Stolfo et al. suggested that the first-token representation already predicts whether the model will comply. If so, compliance is a property of the plan. If not, it is something that accumulates.

**The mechanism.** The authors fit probes at token positions indexed by progress: the connector before the response, then positions from 0% to 100% of the way to the point where the task is completed, then EOS.

![Figure 4 from Rocchetti and Ferrara (2026): best linear probe accuracy against generation progression for the three models](/imgs/blogs/how-llms-follow-instructions-skillful-coordination-not-a-universal-mechanism-fig4.webp)

Accuracy is at chance across the connector positions. It jumps once response tokens arrive, holds between about ${0.85}$ and ${0.95}$ through the body, and peaks again at EOS. The paper is careful to call this a statement about when the signal is **decodable**.

I think the chance-level connector result is guaranteed by the design. The connector activations depend only on the prompt and template. Each prompt is paired with a correct response and with a swapped, incorrect one, in equal numbers.

Those two examples have identical activations up to the first response token and opposite labels. No probe of any kind can beat ${0.5}$ there. So it does not contradict work on models' **own** generations, where the prompt state can predict the outcome.

The curve also averages nine tasks. Sentiment may be decidable from the first few words, while a word count is not fixed until the sentence ends. A per-task version of Figure 4 would show which is which.

## Technique 6: which tasks look alike inside the model?

**The problem.** The matrices give pairwise numbers. A clustering shows whether they organize into stable skill families.

**The mechanism.** Pool the test activations of all tasks, each from the layer and scope of its best linear probe. Project the pool onto task $i$'s rowspace and onto task $j$'s, giving two "views" of the same examples:

$$\text{View}_i = \left(X \left(P^{\text{row}}_i\right)^{\top}\right) P^{\text{row}}_i$$

Then compare the views with **PWCCA** (projection weighted canonical correlation analysis, Morcos et al., 2018), which finds maximally correlated directions between two representations and weights each correlation by how much of the original it accounts for. Similarity is in ${[0, 1]}$, with ${0}$ for unrelated subspaces and ${1}$ for identical ones. Ward linkage on ${1} - \text{similarity}$ builds the tree.

![Figure 5 from Rocchetti and Ferrara (2026): Ward dendrograms of tasks from PWCCA similarity for Gemma, Llama and Qwen](/imgs/blogs/how-llms-follow-instructions-skillful-coordination-not-a-universal-mechanism-fig5.webp)

No pair of tasks sits at a very small distance. The groupings differ by model, with a few repeats: term exclusion near toxicity, and structural formatting tasks near one another. The authors read this as consistent skill types assembled differently by each architecture.

**When it fails.** PWCCA on a shared pool reflects correlations in the data as well as the geometry of the subspaces. Two orthogonal directions whose coordinates move together will look similar, and the paper gives no null distribution for its distances.

## What the results add up to

| Test | What a universal mechanism predicts | What is observed | My weight on it |
| --- | --- | --- | --- |
| Pooled versus specialist | Small, uniform gap | Uneven gap | Low, by the authors' own account |
| Cross-task transfer | Broad transfer | Islands, denser in Llama | High |
| INLP ablation | Dense damage from shared directions | Sparse, one-way damage | Medium, control needs redoing |
| Null condition | Signal silent without instruction | Model-dependent | Medium, template dominates |
| Token position | Present from the start | Appears with the response | Low, fixed by design |
| Clustering | Tight single cluster | Distinct, model-specific groups | Low to medium |

The transfer matrix carries the argument. For Gemma and Qwen its pale off-diagonals are hard to square with nine tasks reading one linear compliance direction. Llama shares much more, separates better from the null condition and has the best pooled probe.

The authors resist the obvious extrapolation that bigger models converge on an abstract checker. Their scaling remark is that larger models organize the separate skills more cleanly. Three models from three families cannot separate size from lineage.

## Critique

**What is strong.** The swapped-negative design removes the most common shortcut in probing studies. The paper names its own confounds, demotes its weakest comparison, and adds a two-by-two follow-up that shrinks its own specificity result. The public code made the control checkable.

**What is weak.**

- The random baseline does not match ranks, as described above.
- "Followed the instruction" is measured on text the probed model did not write. The probes detect whether a given text satisfies a given request, which is closer to **verification** than to the act of complying.
- The absence of a universal **linear** direction does not exclude a universal computation. A shared checking procedure could write its verdict into task-specific subspaces, and linear transfer would fail anyway.
- The JSON negatives are unclear. Appendix A describes negatives as correct answers to other options, but another object's valid JSON still passes `json.loads()`. Table 1 shows a malformed string instead. The paper should say which was used, because malformed negatives would let a probe detect broken syntax.
- Cross-task projections mix layers, since each task's best probe lives at a different depth. The limitations section acknowledges this.

**The missing experiment.** Run the same nine probes on the models' own generations, then test transfer again. Add an ablation control that removes $k$ random directions, and report $k$ per task, which I could not find in the paper.

**What would change my mind.** If a probe trained on the pooled nine tasks, with one shared projection and a small per-task readout head, matched the specialists on held-out tasks, I would accept that a shared compliance representation exists and that linear transfer was too blunt to see it. The authors themselves propose a design of this kind.

## What to take from it

If you monitor instruction compliance with a linear probe, train and validate it **per constraint type**. A probe that works on format requests may be at chance, or inverted, on lexical ones. The same caution applies to steering: a vector that boosts one kind of compliance has no guarantee on another.

Interventions that act on attention to the instruction sidestep the need for a compliance direction, which is one reason to compare with [DIRECTER's key-cache steering](/blog/paper-reading/ai-interpretability/enhancing-instruction-following-of-llms-via-activation-steering-with-dynamic). And before trusting any probe result here or elsewhere, it is worth reading [the sparse probing case study](/blog/paper-reading/ai-interpretability/are-sparse-autoencoders-useful-a-case-study-in-sparse-probing) for how much apparent wins depend on the baseline protocol.

## References

- Elisabetta Rocchetti and Alfio Ferrara. **How LLMs Follow Instructions: Skillful Coordination, Not a Universal Mechanism.** EMNLP 2026, pages 10416 to 10432. [https://aclanthology.org/2026.emnlp-main.453/](https://aclanthology.org/2026.emnlp-main.453/)
- Authors' code: [https://github.com/eliroc98/how-llms-follow-instructions](https://github.com/eliroc98/how-llms-follow-instructions) (inspected at commit `2d9cb68`).
- Shauli Ravfogel et al. Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection. ACL 2020.
- Ari Morcos, Maithra Raghu and Samy Bengio. Insights on representational similarity in neural networks with canonical correlation. NeurIPS 2018.
- Juyeon Heo et al. Do LLMs "know" internally when they follow instructions? ICLR 2025.
- Alessandro Stolfo et al. Improving instruction-following in language models through activation steering. ICLR 2025.
