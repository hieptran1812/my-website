---
title: "LLM Reasoning as Trajectories: Step Regions, Late Divergence, and Steering a Chain of Thought Back on Course"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "How Sun et al. read Llama 3.1 8B's hidden state at every 'Step k:' boundary, find step-specific linear regions that already exist in the base model, show that correct and wrong solutions only part ways in the last steps, and turn that into a mid-reasoning correctness signal and a cheap trajectory-based steering method."
tags: ["paper-reading", "interpretability", "representation-geometry", "reasoning", "chain-of-thought", "linear-probing", "activation-steering", "correctness-prediction", "llama-3", "acl-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "LLM Reasoning as Trajectories: Step-Specific Representation Geometry and Correctness Signals"
  authors: "Lihao Sun, Hang Dong, Bo Qiao, Qingwei Lin, Dongmei Zhang, Saravan Rajmohan"
  venue: "ACL 2026 (Long Papers)"
  url: "https://aclanthology.org/2026.acl-long.1237/"
---

> [!tldr]
> - **Claim.** When Llama 3.1 8B solves a math problem as "Step 1:", "Step 2:", and so on, the hidden state just before each step marker lands in its own linearly separable region. The ordered list of those states is a trajectory, and its shape carries signal about phase, correctness, and length.
> - **Why it matters.** The step structure is already in the base model. Reasoning distillation mostly changes *how early in depth* the model reaches the "I am done" region, not what the map looks like. That reframes what post-training adds.
> - **Most surprising result.** Correct and incorrect solutions walk the same path for the first steps (no significant distance difference) and only split at the end. Late-step features predict the final answer's correctness at ROC-AUC 0.852 averaged over seeds (0.87 at the single best layer of one seed), beating logit-lens features at 0.765.
> - **Where it fails.** One model family at 8B, mostly GSM8K. Gated interventions turn big losses into small gains, but the steering method helps only on long (6 and 7 step) problems and the correctness probe drops to 0.60 to 0.73 AUC off-distribution.

A chain of thought is usually studied as text: is it faithful, is it long enough, does "Wait" help. This ACL 2026 paper from Microsoft studies it as motion. Each time the model finishes a step and is about to write the next "Step" token, the authors take a snapshot of its residual stream. Line the snapshots up and you have a path through a 4,096-dimensional space.

The paper asks three questions of that path: where does it go, how does a wrong path differ from a right one, and can you push it? The first two answers are clean; the third is honest but modest.

This post sits in a cluster on representation geometry. If you read [The Geometry of Reasoning](/blog/paper-reading/ai-interpretability/the-geometry-of-reasoning-flowing-logics-in-representation-space), which treats a chain of thought as a flow with velocity and curvature, this paper is its operational cousin: less differential geometry, more probes and interventions.

## The setup: one model family, three training regimes

The experimental design is deliberately narrow so that differences can be attributed. Everything uses Llama 3.1 8B in three flavours:

| Variant | What it is |
| --- | --- |
| Base | The pretrained model, no instruction tuning |
| Instruct | Base plus supervised instruction tuning and preference alignment |
| R1-Distill | A reasoning model distilled from DeepSeek-R1 chains of thought onto the same base |

The data is GSM8K (7,473 training and 1,319 test questions), with MATH-500 and MMLU (1,531 validation questions) for transfer tests. Decoding is greedy, so every generation is deterministic. A fixed zero-shot prompt asks the model to begin each step with "Step [n]: " and to put the final answer after a termination marker such as "####".

Holding everything fixed is what lets the paper attribute differences to training, and also what limits how far the conclusions travel.

## Technique 1: reading the state at step boundaries

**The problem.** A chain of thought produces hundreds of tokens. Which hidden states summarise "where the model is" in its reasoning? Averaging over all tokens blurs content and progress together.

**The analogy.** Think of a hiker who radios in a GPS fix every time they reach a trail marker. You do not need the full GPS log; the fixes at each marker already tell you the route and whether they are drifting.

**The mechanism.** The authors read the activation at the token *immediately before* each "Step" marker. At that moment the model has finished step $k$ and has not yet started step $k{+}1$, so the state reflects the accumulated computation rather than the marker token itself. They also read the state just before the final-answer marker.

![A tiny solution laid out token by token. The highlighted cells, the token right before each Step marker and right before the answer marker, are where the activations are read; each read yields 33 vectors of 4,096 numbers](/imgs/blogs/llm-reasoning-as-trajectories-step-specific-representation-geometry-and-correctn-2.webp)

**The math.** Let $\ell$ index the layer (0 is the embedding output, 1 to 32 are transformer blocks) and let $t(\text{Step }k)$ be the position of the $k$-th step marker. The snapshot after step $k$ is

$$
\mathbf{h}^{(\ell)}_{t(\text{Step }k)-1} \in \mathbb{R}^{4096},
$$

and the trajectory at layer $\ell$ is the ordered sequence

$$
\mathcal{T}^{(\ell)} = \left(\mathbf{h}^{(\ell)}_{t(\text{Step }1)-1},\ \mathbf{h}^{(\ell)}_{t(\text{Step }2)-1},\ \dots,\ \mathbf{h}^{(\ell)}_{t(\text{term})-1}\right),
$$

where $t(\text{term})$ is the position of the answer marker. Appendix F pins down the details: these are post-residual-add states between blocks, before the next RMSNorm, collected in a second full forward pass over prompt plus generation. Causal masking makes that pass identical to what the model saw while generating.

**Worked example.** For "Step 1: 12 x 3 = 36. Step 2: 36 / 2 = 18. #### 18", there are three reads per layer: the last prompt token before "Step 1", the newline before "Step 2", and the newline before "####". Across 33 layers that is 99 vectors for one tiny problem.

**When it fails.** The method needs explicit boundaries. The authors check this by dropping the format instruction (Section 3.5), and the result is reassuring, but any task where steps are not clean segments (long proofs, code, open-ended agent traces) has no obvious "marker" to read before.

## Technique 2: step-specific regions, measured by probes

**The problem.** Saying "the states cluster by step" from a t-SNE picture is not evidence. t-SNE invents structure readily. The claim needs a number.

**The analogy.** If the hiker's fixes at marker 3 always fall in one valley and fixes at marker 4 in the next valley, a straight fence should separate them. Whether a fence exists is the test.

**The mechanism.** For each layer and each step label, train a one-vs-rest logistic regression: "is this state from Step 3, or from any other step?". Use an 80/20 stratified split and class-balanced weights. High held-out accuracy means that step occupies a linearly separable region at that depth.

$$
p\left(\text{Step }k \mid \mathbf{h}\right) = \sigma\left(\mathbf{w}_k^{\top}\mathbf{h} + b_k\right), \qquad \sigma(x) = \frac{1}{1+e^{-x}},
$$

where $\mathbf{w}_k \in \mathbb{R}^{4096}$ and $b_k$ are learned with an L2 penalty ($C = 1.0$, the scikit-learn default).

![Figure 1 from Sun et al. (2026): (a) t-SNE of pre-step activations for the Instruct model at layers 0, 11, 21 and 31, with steps separating as depth grows; (b) layer-wise probe accuracy for Step 2, Step 3, Step 5 and the final-answer marker across Base, Instruct and R1-Distill](/imgs/blogs/llm-reasoning-as-trajectories-step-specific-representation-geometry-and-correctn-fig1.webp)

**What they find.** The headline numbers from Figure 1b:

- Step 1 probes exceed 0.99 accuracy at *every* layer for all three models. Step 2 reaches that level by layer 2.
- Later steps need depth. Step 5 starts at 0.58 (Base) to 0.77 (R1-Distill) at layer 0 and passes 0.90 only after layer 6.
- The final-answer marker is the training-regime tell. At layer 0 its probe hits above 0.99 for R1-Distill, 0.93 for Base, and 0.80 for Instruct.

The control matters: probes trained on shuffled step labels average 0.59 ± 0.04. So the separability is about step identity, not just "a step marker is coming". If the model only encoded "new step imminent", every pre-step state would look alike and a Step 3 versus rest probe would have nothing to grab.

**Worked example (author-computed reading of the numbers).** A probe at 0.58 on a balanced one-vs-rest task is barely above coin-flip; at 0.90 it misclassifies one in ten. So for Step 5, roughly the first six layers do the work of pulling that step's states out of the pile. For Step 1, there is no such work to do: the first step is distinctive from the embedding layer onward, plausibly because its context (the prompt, nothing else yet) is so different from every later context.

**When it fails.** Linear probes measure *decodability*, not use. A region the probe can find need not be a region the model reads from. The paper partly answers this later with causal steering, but only for the termination direction.

## Technique 3: does the geometry survive changes of model, task, and format?

Three transfer tests check whether the regions are a real property of reasoning progress or an artefact of the template.

**Across training regimes.** Train a probe on one model's states and test it on another's (Table 1). Best-layer accuracies sit mostly between 0.87 and 1.00. The paper's reading: post-training shifts *the depth* at which step structure is most visible, while keeping a shared organisation. Base already has the map.

**Across tasks.** Probes trained on GSM8K keep best-layer accuracy above 0.85 on MATH-500 and MMLU for every step (Table 5), even though MMLU states have cosine similarity of only about 0.54 to GSM8K states (CKA about 0.60).

**Across formats.** Drop the formatting instruction entirely. The Instruct model then picks "Step X:" on its own 64.5% of the time and uses paragraphs, line breaks, a single block, or numbered lists for the rest. Reading states at natural boundaries instead, the fixed-format probes still reach 0.93 (Step 1), 0.84 (Step 2), 0.83 (Step 3), 0.84 (Step 4), 0.88 (Step 5), and 0.92 (answer) at their best layers. Restricted to non-"Step" responses they stay above 0.84.

| Transfer test | Step 3 | Step 5 | Answer marker |
| --- | --- | --- | --- |
| GSM8K to MATH-500 | 0.98 | 0.85 | 0.99 |
| GSM8K to MMLU | 0.98 | 0.89 | 0.98 |
| Fixed to freeform GSM8K | 0.83 | 0.88 | 0.92 |

*Best-layer probe accuracy, Table 5 of the paper.*

One wrinkle worth noting: the paper says cross-model transfer is "above 0.90 for nearly all model pairs". In Table 1, four of the 30 entries sit below 0.90 (0.87, 0.87, 0.88, 0.89). And the text says layer-averaged transfer "mostly" exceeds 0.90, but by my count only 17 of the 36 entries in Appendix Table 6 do (author-computed). The qualitative claim survives; the adjective is generous.

## Technique 4: correct and incorrect paths diverge late

**The problem.** If every solution passes through the same step regions, where does a wrong answer show up geometrically?

**The analogy.** Two hikers take the same trail out of the car park and pass the same early markers. One of them reaches the summit; the other stops short on a false peak. Their GPS fixes are indistinguishable early and differ only near the end.

**The mechanism.** At the final layer $L$, measure the distance between consecutive snapshots $a$ and $b$ in two ways, then compare correct and incorrect solutions:

$$
d_{\text{euc}}(a,b) = \left\lVert \mathbf{h}^{(L)}_{t(b)-1} - \mathbf{h}^{(L)}_{t(a)-1} \right\rVert_2, \qquad
d_{\cos}(a,b) = 1 - \frac{\left\langle \mathbf{h}^{(L)}_{t(a)-1},\, \mathbf{h}^{(L)}_{t(b)-1} \right\rangle}{\lVert \mathbf{h}^{(L)}_{t(a)-1}\rVert\, \lVert \mathbf{h}^{(L)}_{t(b)-1}\rVert}.
$$

Euclidean distance captures how far the state moves; cosine distance captures how much it turns. The statistic of interest is $\Delta(\text{I}{-}\text{C})$, the incorrect-group mean minus the correct-group mean.

![Illustrative sketch: correct (green) and incorrect (red) trajectories share a path through the Step 1 to Step 3 regions and split from Step 4 onward, with the incorrect path taking shorter final hops into the answer region](/imgs/blogs/llm-reasoning-as-trajectories-step-specific-representation-geometry-and-correctn-1.webp)

**What they find** (Instruct, GSM8K, Figure 2a):

| Transition | Euclidean C / I | $\Delta$(I-C) | Cosine C / I | $\Delta$(I-C) |
| --- | --- | --- | --- | --- |
| Step 1 to Step 2 | 170.11 / 169.83 | -0.28 (n.s.) | 0.72 / 0.71 | 0.00 (n.s.) |
| 2nd-last to last step | 79.91 / 75.65 | -4.26 (sig.) | 0.19 / 0.17 | -0.02 (sig.) |
| Last step to answer marker | 115.01 / 101.62 | -13.39 (sig.) | 0.35 / 0.29 | -0.06 (sig.) |

"Sig." means the 95% confidence intervals do not overlap.

**Worked example (author-computed).** In the final transition, a wrong solution moves about 13.39 / 115.01, so roughly 12% less, than a right one, and turns less too. In the second-last transition the gap is about 5%. The paper reports the direction without interpreting it. My reading, which goes beyond the paper: wrong solutions make a smaller final "jump" into the answer region, as if they arrive at the conclusion with less of the step-to-answer transformation that correct solutions perform. That is a hypothesis, not a finding.

**When it fails.** These are averages over thousands of solutions with overlapping distributions. A 12% mean gap does not mean any single wrong trajectory is identifiable from distance alone, which is why the next step trains a classifier.

## Technique 5: predicting correctness before the answer is written

**The mechanism.** Train an L2-regularised logistic regression on the Instruct model's GSM8K training split to predict "will the final answer be wrong?" from trajectory features, then report held-out ROC-AUC. The feature sets compared:

- **Early-step geometry:** the Step 1 to Step 2 difference, or Steps 1 and 2 concatenated.
- **Late-step trajectory:** the answer-marker activation concatenated with the last-step transition, reduced by PCA to 128 dimensions.
- **Final state:** the answer-marker activation alone (PCA 128).

![Figure 2b from Sun et al. (2026): test ROC-AUC by layer for late-step trajectory features, final-state features, and early-step distance features (single seed)](/imgs/blogs/llm-reasoning-as-trajectories-step-specific-representation-geometry-and-correctn-fig2.webp)

The late-step trajectory averages 0.83 AUC across layers with a peak of 0.87 at layer 29. The final state alone averages 0.81. Early-step features average 0.63 (difference) and 0.61 (concatenation); adding Step 3 only gets to 0.63. That mirrors the distance table: nothing distinguishes the groups early.

The baselines in Table 3 are what make this credible:

| Method | Best-layer AUC (3 seeds) |
| --- | --- |
| Step count only | 0.649 ± 0.021 |
| Logit lens (entropy, answer-marker rank, top-1 prob) | 0.765 ± 0.027 |
| Trajectory features | 0.852 ± 0.039 |

Under length-balanced resampling, trajectory features still score 0.847 ± 0.006, so the signal is not a disguised "long solutions are wrong" detector. Note the reporting choice, though: the abstract's "up to 0.87" is the single-seed peak; the seed-averaged best is 0.852.

The paper's interpretive line is that "correctness is reflected not merely in where the model ends up, but in how it gets there", because difference features beat raw final states. The gap between 0.83 and 0.81 averaged across layers is small enough that I would phrase it more cautiously: *both* where and how carry signal, and the "how" adds a little.

## Technique 6: steering along the termination direction

**The problem.** Inference-time interventions like appending "Wait" or "Hmm" (the s1-style test-time scaling) are known to hurt already-correct answers. Can a correctness predictor decide *when* to intervene?

**The mechanism.** Two intervention families. Token injection replaces the answer marker with a cue such as "Wait, let me double check." Activation steering uses a per-prompt direction from "mid-reasoning" to "done":

$$
\mathbf{s}^{(\ell)} = \mathbb{E}_k\left[\mathbf{h}^{(\ell)}_{t(\text{term})-1} - \mathbf{h}^{(\ell)}_{t(\text{Step }k)-1}\right], \qquad
\mathbf{h}^{(\ell)}_t \leftarrow \mathbf{h}^{(\ell)}_t + \alpha\, \mathbf{s}^{(\ell)},
$$

applied at the token before the answer marker, on layers 27 to 31 (Last) or 13 to 17 (Mid). Negative $\alpha$ (Prolong) pushes away from termination; positive $\alpha$ (Shorten) pushes toward it.

![Always-on versus predictor-gated interventions on GSM8K with the Instruct model: token injection loses up to 36 points when always on, while gating limits the damage to within one point of baseline](/imgs/blogs/llm-reasoning-as-trajectories-step-specific-representation-geometry-and-correctn-3.webp)

Always-on token injection is brutal: Check costs 11.70 points, Wait 30.50, Hmm 36.00. Gating with the correctness predictor intervenes on only 12.3% of examples and brings every method to within one point of baseline. Only some end up above it: Step +0.91, Check +0.23, both Prolong variants +0.76. Wait and Hmm stay slightly negative even when gated.

**Worked example (author-computed).** The paper says Step injection fixes 26 of the 90 flagged-and-wrong solutions and breaks 14 flagged-but-correct ones. Net 12 out of 1,319 test questions is 0.91 points, which matches the table exactly. Also, 12.3% of 1,319 is about 162 flagged questions; if 90 were truly wrong, the predictor's precision at that threshold is around 56%. That framing explains the "modest" gains better than the paper's text does: almost half of what gets flagged was right to begin with.

Table 4 has two tiny rounding slips (Hmm's gain should read 35.39, not 35.41; Check's 11.93, not 11.90). They change nothing.

**Length control.** The same direction is a dial. Figure 3b shows that for $|\alpha| \le 0.8$, length moves roughly monotonically, with about 1% accuracy change for $|\alpha| \le 0.4$ and a loop ratio under 1% for $|\alpha| \le 0.5$. Beyond about 0.8, the model collapses into loops that repeat step content, so the extra length is not extra thinking.

![Figure 3b from Sun et al. (2026): change in reasoning length (tokens) and number of steps as a function of steering strength for Shorten and Prolong](/imgs/blogs/llm-reasoning-as-trajectories-step-specific-representation-geometry-and-correctn-fig3.webp)

Steering transfers causally too: Prolong (Mid) vectors from GSM8K lift MATH-500 accuracy from 36.40% to 38.20% with no retuning.

## Technique 7: trajectory-based steering with a tolerance tube

**The problem.** One-shot fixes at the end of reasoning can only do so much. If the trajectory drifts mid-way, can you correct it *as it drifts*?

**The analogy.** A lane-keeping assist does nothing while you are inside the lane and nudges the wheel only when you cross the line. Gentle, frequent, conditional.

**The mechanism.** From correct training trajectories, project pre-step activations to 128 PCA dimensions. The "ideal trajectory" is the mean projected state per step, $\boldsymbol{\mu}_j = \mathbb{E}[\mathbf{z}_j]$, with a dispersion $\sigma_j$ describing normal variation. At inference, before each Step token, project the live state and compute

$$
\delta_j = \left\lVert \mathbf{z}_j - \boldsymbol{\mu}_j \right\rVert_2, \qquad D_j = \sum_{i \lt j} \delta_i .
$$

If $\delta_j$ (an abrupt jump) or $D_j$ (slow drift) exceeds its step-specific threshold, tuned on held-out data, apply a rank-32 update that moves the state toward $\boldsymbol{\mu}_j$ along the top principal directions: the correction is $\alpha\, \Delta\mathbf{z}^{(r)}_j U_r$, with $U_r \in \mathbb{R}^{r \times d}$ holding the top $r = 32$ components.

![Illustrative sketch of trajectory-based steering: an ideal path of step means with tolerance circles; the live trajectory leaves the circle at step 4 and receives a low-rank pull back toward the step-4 mean](/imgs/blogs/llm-reasoning-as-trajectories-step-specific-representation-geometry-and-correctn-4.webp)

**Worked example (illustrative numbers, mine).** In two PCA dimensions, let $\boldsymbol{\mu}_4 = (3, 1)$ and the live state $\mathbf{z}_4 = (3.6, 1.8)$. Then $\delta_4 = \sqrt{0.6^2 + 0.8^2} = 1.0$. If the threshold is 0.8, the rule fires. With strength $\alpha = 0.5$ the state moves halfway to $(3.3, 1.4)$ and the new deviation is 0.5, back inside the tube. On the next step the check runs again.

**What they find** (Figure 3a, GSM8K by original step count):

| Steps | Baseline | After | Fix rate | Preserve rate |
| --- | --- | --- | --- | --- |
| 2 | 95.96 | 95.96 | 50.0 | 97.9 |
| 3 | 89.71 | 89.71 | 18.8 | 97.8 |
| 4 | 85.89 | 84.68 | 27.7 | 94.1 |
| 5 | 82.13 | 82.13 | 16.7 | 96.4 |
| 6 | 75.44 | 83.04 | 33.3 | 99.2 |
| 7 | 67.69 | 75.38 | 28.6 | 97.7 |
| 8 | 77.42 | 74.19 | 14.3 | 91.7 |

The six- and seven-step buckets gain about 7.6 points each with preservation at or above 97%. That is the paper's best intervention result. But read the whole table: the four-step bucket loses 1.20 points, the eight-step bucket loses 3.23, and two to five steps are otherwise flat. The paper's statement that gains come with "high preservation rates (at least 97%)" holds for the buckets it cites, not for 4 and 8. No overall accuracy across all buckets is reported, and without bucket sizes I cannot compute one.

The cost side is genuinely good. Appendix G measures about 105 microseconds per problem for the projection, checks, and updates, about 32 times cheaper than per-token Prolong addition (about 3,371 microseconds). The 1.38x wall-clock slowdown they observe comes from their prototype disabling the KV cache, not from steering.

## Results in one place

| Question | Answer | Where |
| --- | --- | --- |
| Do steps occupy linear regions? | Yes, more separable with depth; Step 1 above 0.99 at every layer | Fig. 1, Sec. 3.3 |
| Is it from post-training? | No, Base already has it; distillation moves termination earlier in depth | Sec. 3.4, Table 1 |
| Is it formatting? | Mostly no: freeform transfer 0.83 to 0.93, shuffled-label control 0.59 | Sec. 3.5 |
| Where do right and wrong differ? | Only in late transitions | Fig. 2a |
| Can you predict correctness mid-reasoning? | AUC 0.852 (3 seeds) vs 0.765 logit lens | Table 3 |
| Does gating help interventions? | Turns losses up to 36 points into results within one point of baseline | Table 4 |
| Does trajectory steering fix errors? | +7.6 points on 6 and 7 step problems; flat or negative elsewhere | Fig. 3a |

**What is load-bearing and may not transfer.** Explicit, short, numbered steps on grade-school math with greedy decoding. Every number comes from one 8B model family. The correctness predictor already loses most of its edge when moved: 0.73 AUC on MATH-500, 0.64 on MMLU, 0.60 on freeform GSM8K. The authors frame this as a "two-level organisation": structure transfers, correctness geometry is task-specific. That is a fair summary and an important caveat for anyone hoping to ship this as a generic verifier.

## Critique

**What is strong.** The controls are well chosen. The shuffled-label probe, the step-count and logit-lens baselines, length-balanced resampling, and the freeform-format check each close an obvious escape hatch. The Base versus Instruct versus R1-Distill comparison gives a clean, useful message: reasoning training reshapes *depth*, not the map. And the gated-intervention result is a practical lesson for anyone adding "Wait" tokens unconditionally.

**What is weak.**

- **Decodability is not mechanism.** The probes show step information is linearly present. Only the termination direction gets a causal test; the per-step regions themselves are never ablated or patched.
- **The "ideal trajectory" is a mean of correct paths.** That assumes one good route. On problems with several valid solution strategies, the mean of correct paths may sit between them and describe no actual solution. The authors flag this in Limitations.
- **Selective reporting in the steering table.** The headline gains are real but cherry-picked by bucket, and no aggregate is given.
- **Adjectives outrun tables** in places, as with "nearly all" and "mostly" above 0.90 for probe transfer.
- **Single seed for figures.** Figure 2b curves come from one seed; Table 3 fixes this for the headline but not for the per-layer story.

**Missing ablation.** Random-direction steering at matched norm, to show the termination direction beats any perturbation of that size. Also a comparison of trajectory steering against simply gating Prolong with the correctness predictor, which already gets +0.76 overall.

**What would change my mind.** If the same step regions and late divergence appeared in a different family (Qwen, Gemma) at a larger scale, with an aggregate gain from trajectory steering across all step counts, I would treat this as a general property of how transformers organise multi-step reasoning. If instead a random rank-32 nudge at the same boundaries produced similar fix rates, the "ideal trajectory" story would collapse into "any perturbation re-rolls a wrong answer".

## References

- Lihao Sun, Hang Dong, Bo Qiao, Qingwei Lin, Dongmei Zhang, Saravan Rajmohan. "LLM Reasoning as Trajectories: Step-Specific Representation Geometry and Correctness Signals." ACL 2026 (Long Papers), pages 26872 to 26887. https://aclanthology.org/2026.acl-long.1237/ (this post is based on the ACL Anthology PDF).
- Code: https://github.com/slhleosun/reasoning-trajectory
- Related on this site: [The Geometry of Reasoning: Flowing Logics in Representation Space](/blog/paper-reading/ai-interpretability/the-geometry-of-reasoning-flowing-logics-in-representation-space), [On the Origins of Linear Representations in Large Language Models](/blog/paper-reading/ai-interpretability/on-the-origins-of-linear-representations-in-large-language-models), [Multi-Attribute Steering of Language Models via Targeted Intervention](/blog/paper-reading/ai-interpretability/multi-attribute-steering-of-language-models-via-targeted-intervention).
