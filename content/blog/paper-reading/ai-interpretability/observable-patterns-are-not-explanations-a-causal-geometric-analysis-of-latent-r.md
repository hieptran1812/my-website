---
title: "Observable Patterns Are Not Explanations: Testing What Latent Reasoning Models Actually Use"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "How Aswal, Palmeira Ferraz, Zhou and Peyrard show that the BFS frontiers and logit-lens scratchpads read out of Coconut and CODI also appear in matched controls, then replace observation with causal tracing, gradient-subspace interventions and the geometry of the directions that actually move the answer."
tags: ["paper-reading", "interpretability", "latent-reasoning", "coconut", "codi", "causal-tracing", "gradient-subspace", "principal-angles", "representation-geometry", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 18
paper:
  title: "Observable Patterns Are Not Explanations: A Causal-Geometric Analysis of Latent Reasoning Models"
  authors: "Darpan Aswal, Thomas Palmeira Ferraz, Yongxin Zhou, Maxime Peyrard"
  venue: "EMNLP 2026 (main)"
  url: "https://aclanthology.org/2026.emnlp-main.83/"
---

> [!tldr]
> - **Claim.** The patterns people read out of latent reasoning models (a breadth-first-search frontier in Coconut, a decodable arithmetic scratchpad in CODI) also show up in matched controls that lack the mechanism supposedly responsible. So they cannot, on their own, explain how these models reason.
> - **Why it matters.** Latent reasoning models remove the one artifact we could monitor: the written chain of thought. If our tools for reading the hidden "thoughts" produce false explanations, we would be monitoring the wrong thing.
> - **Most surprising result.** A non-recurrent control called Pause-as-Thought reproduces Coconut's BFS signature almost exactly, while a Coconut with a slightly scrambled curriculum *inverts* it with the recurrence intact. On graph-hopping, deleting the thoughts costs Coconut 0.2 accuracy points, yet amplifying a 12-dimensional slice of the same thoughts flips about a third of its answers.
> - **Where it fails.** Two small backbones (GPT-2 small, Llama-3.2-1B), two tasks, six latent steps, and the cleanest geometric story (stable versus rotating subspaces) does not survive the Llama replication.

Latent reasoning models (LRMs) skip the words: instead of writing out steps, they feed their own hidden state back in for a few steps and then answer. That buys speed but hides the reasoning, and several papers report finding it again inside those hidden states.

This EMNLP 2026 paper asks the uncomfortable question: if you found the same pattern in a model that does not have the mechanism, what did the pattern ever tell you? It pairs with the earlier post on [reasoning as trajectories in representation space](/blog/paper-reading/ai-interpretability/llm-reasoning-as-trajectories-step-specific-representation-geometry-and-correctn), which studies the same kind of step-by-step geometry for explicit chain of thought.

## The setup: what a latent thought is

Both models studied here are autoregressive transformers with $K$ extra "thought" positions slotted between the prompt $x$ and the answer $y$. At each thought step the last hidden state is turned into the next input embedding:

$$
h_t = F_\theta\big(E(x),\, e^{\text{lat}}_{1:t}\big)_{\text{last}}, \qquad e^{\text{lat}}_{t+1} = g(h_t)
$$

Here $F_\theta$ is the causal transformer, $E$ is the token embedding map, $g$ is either the identity or a small learned projection, and $h_t \in \mathbb{R}^d$ is what the paper calls the *latent thought*. After $K$ steps, ordinary decoding resumes with the answer conditioned on all $K$ latent embeddings:

$$
p_\theta(y \mid x, e^{\text{lat}}_{1:K}) = \prod_m p_\theta(y_m \mid x, e^{\text{lat}}_{1:K}, y_{\lt m})
$$

The two models differ in how they learn to fill those slots:

- **Coconut (C)** replaces chain-of-thought segments with latent steps through a staged curriculum: stage one swaps the first written step for a latent one, stage two the first two, and so on.
- **CODI** compresses a written rationale into latents by self-distillation from a teacher that sees the rationale.

The core of the paper is the control set. Every claim is tested against a model that keeps some ingredients and drops others:

| Model | Recurrence (thought fed back) | Coconut curriculum | Role |
| --- | --- | --- | --- |
| Coconut (C) | yes | yes | target LRM |
| CODI | yes | no (distillation) | target LRM |
| Pause-as-Thought (PaT) | **no**, learned pause tokens | yes | recurrence control |
| Coconut-u (Cu) | yes | perturbed (other stages sampled with probability 0.3) | curriculum control |
| Base GPT-2 (B) | no latent training | no | observational control |
| Explicit-CoT GPT-2 (CoT) | no latent training | no | observational control |

Everything is fine-tuned per task from GPT-2 small on **ProsQA** (graph-hopping) and **GSM8k** (arithmetic), with a Llama-3.2-1B-Instruct replication in Appendix B and 95% bootstrap intervals throughout.

The logic: if recurrence causes a pattern, PaT should lack it; if the curriculum does, Cu should change it; if ordinary training does, B and CoT will show it too.

## Technique 1: re-running the observational probes against controls

**The problem.** Hao et al. (2025) read Coconut's graph-task thoughts as a superposed BFS frontier: early thoughts hold several candidate nodes, later ones concentrate on target-reaching nodes. Shen et al. (2025) read CODI's arithmetic thoughts through the logit lens as a scratchpad of intermediate values.

**The analogy.** Footprints in the snow prove a bear walked by only if no other animal leaves the same prints. Nobody checked.

**The mechanism.** The paper reruns both probes on all six models.

For the BFS probe, after $k$ thoughts it scores every candidate node at depth $\max(k, 1)$ from the root (children at $k=1$, grandchildren at $k=2$) by its unnormalized joint probability as a continuation:

$$
p(\text{concept}) = \prod_i p\big(\text{tok}_i \mid \text{ctx}, \text{"Every"}, \text{tok}_{\lt i}\big)
$$

From those scores it reads three curves: normalized entropy $H / \log_2 N$ over the $N$ candidates, the probability on the correct, target-reaching node, and total candidate mass. The BFS signature is "entropy falls, P(correct) rises" as $k$ grows.

For the scratchpad probe, it projects final-layer hidden states at thought positions through the language-model head and compares the decoded token with the ground-truth intermediate values of the written solution. **Hit rate** is any match; **step alignment** is the $t$-th thought matching the $t$-th written step; **superposition rate** is the fraction of steps that decode two or more distinct intermediates.

![Figure 1 from Aswal et al. (2026): the BFS probe on graph-hopping (top row: entropy, P(correct), candidate mass over thought steps) and the logit-lens scratchpad probe on arithmetic (bottom row: hit rate, superposition rate, step alignment) for all six models.](/imgs/blogs/observable-patterns-are-not-explanations-a-causal-geometric-analysis-of-latent-r-fig1.webp)

**What came out.** On graph-hopping, Coconut does reproduce the BFS signature: P(correct) climbs to 0.63 by step 4 while entropy falls. But PaT, which has the same curriculum and *no recurrence at all*, lands at 0.58, essentially the same curve. Cu, which keeps the recurrence but perturbs the curriculum, inverts the shape: it starts with high mass on the right node (around 0.85) and decays to 0.23.

So the BFS signature tracks the curriculum, not the recurrence. And since candidate mass tracks P(correct) almost one for one, the mass sits on target-reaching nodes, not on rival wrong ones: strict "superposition" is not what the curves show.

The scratchpad probe fares no better. PaT, which has no recurrence and no distillation, beats CODI on hit rate. Coconut, CoT and Cu all show CODI's step-wise alternation. Step alignment decays sharply with depth for every model, the opposite of an ordered scratchpad, and on Llama CODI's own alternation disappears.

**When this probe design fails.** The paper's Table 4 shows that most ProsQA graphs do not reach depth 5 or 6, so the aggregate BFS curves are cut at $k = 4$ because later depths have fewer than 50 instances. Any frontier story about deep search rests on a handful of graphs.

The appendix adds one more trap: untrained B and CoT models put heavy attention on forced thought positions while trained Coconut and CODI ignore theirs on graph-hopping. Attention is not use.

## Technique 2: deleting the thoughts at test time

**The problem.** If the patterns are not evidence, the next question is whether the thoughts matter at all. The bluntest test is to remove them: set $K$ from its maximum to 0 at inference, skipping recurrence for C, Cu and CODI and dropping the pause tokens for PaT.

![Redrawn from paper Table 1: accuracy with and without latent thoughts for the four latent models on graph-hopping and arithmetic.](/imgs/blogs/observable-patterns-are-not-explanations-a-causal-geometric-analysis-of-latent-r-1.webp)

| Model | Graph-hopping | Thoughts removed | Arithmetic | Thoughts removed |
| --- | --- | --- | --- | --- |
| B | 2.4 | n/a | 1.4 | n/a |
| CoT | 79.0 | n/a | 41.9 | n/a |
| PaT | 95.4 | 95.6 | 26.4 | 21.4 |
| C | 98.0 | 97.8 | 35.7 | 7.7 |
| Cu | 96.0 | 91.8 | 30.8 | **39.1** |
| CODI | 80.0 | 80.0 | 41.8 | 25.6 |

Accuracy in percent, GPT-2, from the paper's Table 1.

On graph-hopping, nothing happens except a small drop for Cu. On arithmetic, Coconut loses 28 points and CODI loses about 16, but Cu *gains* 8.3 points when its thoughts are deleted (drops and gains here are author-computed from the table).

The naive reading, which earlier work adopted, is binary: graph-hopping models bypass their thoughts, arithmetic models use them. The rest of the paper argues that is the wrong question.

One small inconsistency worth flagging: the text describes Cu's graph-hopping thought necessity as 4.8%, but Table 1 gives 96.0 to 91.8, a 4.2-point drop (about 4.4% relative). Neither reading changes the conclusion.

## Technique 3: per-position causal tracing with a KL indirect effect

**The problem.** A model that answers correctly without its thoughts may just have a backup circuit; transformers are causally overdetermined. Ablation tells you whether thoughts are *necessary*, not whether they *contribute when present*.

**The analogy.** A building with two staircases does not prove nobody uses the first one.

**The mechanism.** This is Meng et al.'s causal tracing, adapted to latent positions. A *site* is $s = (\ell, p)$, a layer and a position in the residual stream. Run three passes:

1. a **clean** pass on the real prompt,
2. a **corrupted** pass on a partner prompt from the dataset with a different answer,
3. a **patched** pass, which is the corrupted pass with site $s$'s clean activation copied in.

![Causal tracing in three runs: copy one clean activation into the corrupted run and measure how much of the clean output distribution comes back.](/imgs/blogs/observable-patterns-are-not-explanations-a-causal-geometric-analysis-of-latent-r-5.webp)

At the answer boundary the model greedily decodes $N$ tokens, and at each step $j$ the paper records the full next-token distribution $P^{(j)} = \mathrm{softmax}(z_j)$ for every pass. Distance from the clean behavior is the forward KL, averaged over a content window $W$ that skips the fixed format prefix ("The answer is:") and stops at end-of-text:

$$
\mathrm{KL}_\bullet = \frac{1}{|W|} \sum_{j \in W} \mathrm{KL}\big(P^{(j)}_{\text{clean}} \,\|\, P^{(j)}_\bullet\big), \qquad
\mathrm{IE}(s) = 1 - \frac{\mathrm{KL}_{\text{pp}}}{\mathrm{KL}_{\text{cp}}}
$$

$\mathrm{KL}_{\text{cp}}$ is how far the corrupted pass drifts, $\mathrm{KL}_{\text{pp}}$ how far the patched pass still sits. The indirect effect is 1 for full recovery, 0 for none, and $\mathrm{IE} \lt 0$ when the patch makes things worse.

**A tiny example.** If the corrupted run sits 2.0 nats from clean and patching all thoughts brings it to 1.0, then $\mathrm{IE} = 0.5$: the thoughts restore half the clean behavior (illustrative numbers).

The paper reports, per layer, the IE for a bucket of positions: the full prompt $P_{\text{full}}$, the strongest single prompt token $P_{\max}$, the opening delimiter $P_b$, each thought $T_1, \dots, T_6$, all thoughts jointly $T_{\text{full}}$, and the answer boundary $A_b$.

![Figure 2 from Aswal et al. (2026): per-layer indirect effect (layers 0 to 11) for each position bucket, graph-hopping on top and arithmetic below, for PaT, C, Cu and CODI.](/imgs/blogs/observable-patterns-are-not-explanations-a-causal-geometric-analysis-of-latent-r-fig2.webp)

**What came out.** On graph-hopping, the prompt positions carry everything and every thought position is dark, even for Cu. On arithmetic, the picture changes: patching all thoughts jointly gives the *strongest* recovery for C, Cu and CODI at every layer, though the absolute ceilings are lower (the color scales top out around 0.27 to 0.53).

So when thoughts carry influence, restoring them can override a corrupted prompt. Influence is real, and it varies by task.

**When it fails.** Patching can push the model off-distribution, and a recovered output admits more than one mechanistic story, as the authors concede. On Llama, Coconut's thought positions even show slightly negative IE in some layers.

## Technique 4: the gradient subspace and graded influence

**The problem.** Causal tracing says graph-hopping thoughts restore nothing. Is that because they *cannot* influence behavior, or because their influence is concentrated in so few directions that patching a whole vector washes it out? To tell those apart, the paper concentrates the thought's influence into the directions the loss is actually sensitive to and intervenes there.

**The analogy.** A radio at very low volume sounds silent from across the room until you turn the right knob.

**The mechanism.** For thought $h_{i,t} \in \mathbb{R}^D$ (instance $i$, step $t$) with loss $\mathcal{L}_i$ on the gold answer token, take the gradient $g_{i,t} = \nabla_{h_{i,t}} \mathcal{L}_i$ and stack all instances into a matrix $G_t = [g_{1,t}; \dots; g_{N,t}] \in \mathbb{R}^{N \times D}$. The gradient subspace $B_t \in \mathbb{R}^{D \times k_t}$ is the top-$k_t$ right singular vectors of $G_t$, with $k_t$ the smallest rank that keeps 95% of the cumulative singular-value energy:

$$
G_t = U \Sigma V^\top, \qquad B_t = V_{:,\,1:k_t}, \qquad k_t = \min\Big\{k : \tfrac{\sum_{r \le k} \sigma_r^2}{\sum_r \sigma_r^2} \ge 0.95\Big\}
$$

Those are the directions where nudging the thought changes the loss most. Split the thought into its part inside that subspace and the rest, then rescale only the inside part by a factor $\alpha$:

$$
h^{B}_{i,t} = B_t B_t^\top h_{i,t}, \qquad h_{i,t} \leftarrow h^{\perp}_{i,t} + \alpha\, h^{B}_{i,t} = h_{i,t} + (\alpha - 1)\, B_t B_t^\top h_{i,t}
$$

Here $\alpha = 0$ ablates the component, $\alpha = 1$ leaves the thought unchanged, and $\alpha \in \{1.5, 2, 5, 10, 25, 50, 100\}$ amplifies it. The control is a random orthonormal basis of the same rank, built by QR decomposition of Gaussian noise. The metric is the **flip rate**: the fraction of predictions that change.

![A thought vector split into its projection on the loss-sensitive subspace and an untouched remainder; only the projection is rescaled.](/imgs/blogs/observable-patterns-are-not-explanations-a-causal-geometric-analysis-of-latent-r-2.webp)

**How small is this subspace?** For Coconut on graph-hopping, the paper's Table 5 reports a mean rank of 11.8 out of GPT-2's 768 dimensions, about 1.5% of the space (author-computed), and that subspace holds only 2.6% of the thought's norm. On arithmetic the ranks grow to 120 to 140 for C, Cu and PaT, still small next to 768, and the norm fraction rises to roughly 30 to 38%. CODI stays near 33 to 36 dimensions on both tasks, which the authors plausibly attribute to its LoRA training.

**A tiny worked example.** Take a 2D thought $h = (3, 4)$ and a one-direction subspace $B = (1, 0)$. The projection is $h^B = (3, 0)$ and the remainder is $h^\perp = (0, 4)$. With $\alpha = 0$ the thought becomes $(0, 4)$; with $\alpha = 10$ it becomes $(30, 4)$. The remainder never moves. A random direction of the same rank, say $(0, 1)$, would instead scale the 4, a part the loss may not care about.

![Figure 3 from Aswal et al. (2026): flip rate versus amplification factor for gradient-derived directions (left) and random directions of matched rank (right), on graph-hopping (top) and arithmetic (bottom).](/imgs/blogs/observable-patterns-are-not-explanations-a-causal-geometric-analysis-of-latent-r-fig3.webp)

**What came out.** On graph-hopping, ablating the subspace ($\alpha = 0$) flips under 1% of answers, consistent with Table 1. But at $\alpha = 100$, the gradient subspace flips 49.4% of PaT's answers and 34.4% of Coconut's, while the random control flips about 1%. The thoughts that looked bypassed can steer the answer when you turn the right knob. Cu is the exception: it flips 100% under the gradient directions *and* 99.7% under random ones, so its influence is not localized at all.

On arithmetic, gradient ablation alone is enough to flip 35 to 93% of predictions depending on the model (Cu at 92.6%, C at 80.3%), while random ablation flips visibly less. At high amplification both flip most answers, as expected once any direction is pushed far off the data manifold.

The paper calls random ablation on arithmetic "inert". Reading Figure 3d, the random curves at $\alpha = 0$ sit between roughly 5% and 34%, smaller than the gradient curves but not zero. The qualitative claim holds; the word is a little strong.

![Where each model and task pair sits between bypassed and load-bearing, by accuracy drop when thoughts are removed.](/imgs/blogs/observable-patterns-are-not-explanations-a-causal-geometric-analysis-of-latent-r-3.webp)

This is the paper's central reframing. Thought use is not a switch but a dial set by model, task and recipe, and even the left end keeps a narrow channel that can move predictions. It echoes the lesson the post on [optimal ablation](/blog/paper-reading/ai-interpretability/optimal-ablation-for-interpretability) draws from a different angle: how you remove a component decides what "this component matters" means.

**When it fails.** The subspace is linear, so nonlinear structure a single SVD flattens could hide influence. And $\alpha = 100$ is far outside training, so a flip there shows capability, not normal use.

## Technique 5: the geometry and dynamics of the influential directions

With the causally relevant subspace isolated, the paper finally does geometry, but on the part of the representation that matters. Two tools.

### Markovianity of thought trajectories

**The question.** Can the next thought be predicted from the previous few by some simple rule?

**The mechanism.** For each test instance, form input-output pairs $X_{i,t} = [h_{i,t-1}; \dots; h_{i,t-n}]$ and $Y_{i,t} = h_{i,t}$ for Markov order $n \in \{1, \dots, 5\}$. Fit a shared map $f: \mathbb{R}^{nD} \to \mathbb{R}^D$ on the train split and report test $R^2$ under two function classes: ridge regression, and a two-layer MLP

$$
h_t = W_2\, \sigma(W_1 X + b_1) + b_2, \qquad \sigma = \mathrm{GELU},\; W_1 \in \mathbb{R}^{256 \times nD}
$$

Compare against two baselines: the **mean** baseline (predict the training average) and the **identity** baseline (predict that the thought does not change, $\hat h_t = h_{t-1}$). A trajectory is called *static* when the better of identity and mean is within 0.1 $R^2$ of the better learned model; otherwise it is *evolving*.

**What came out.** On graph-hopping, the identity baseline wins for PaT, C and CODI: the thought barely changes after step one. On arithmetic, identity collapses for C, Cu and CODI and the MLP fits best. Inside the gradient subspace the story shifts: even the static-looking graph-hopping thoughts evolve there, and the MLP nearly captures those dynamics. The whole vector stands still; the slice that moves the answer keeps changing.

### Stability of the gradient subspace across steps

**The question.** Does the causally relevant subspace stay put from one thought step to the next, or rotate?

**The mechanism.** Principal angles measure how two subspaces line up. If $B_t$ and $B_{t+1}$ have orthonormal columns, the singular values of $B_t^\top B_{t+1}$ are the cosines of the principal angles between them. The paper averages their squares:

$$
s_t = \operatorname{mean}\Big(\sigma\big(B_t^\top B_{t+1}\big)^2\Big)
$$

with $s_t \to 1$ meaning the same subspace and $s_t \to 0$ meaning orthogonal.

**A tiny example.** Two lines in the plane at 10 degrees apart give $\cos^2(10^\circ) \approx 0.97$; at 60 degrees, $\cos^2(60^\circ) = 0.25$. So a mean squared cosine near 0.97 is a subspace that barely turns, and one near 0.25 is one that swings most of the way to perpendicular.

![Figure 5 from Aswal et al. (2026): mean squared principal-angle similarity between adjacent gradient subspaces across thought steps, graph-hopping (left) and arithmetic (right).](/imgs/blogs/observable-patterns-are-not-explanations-a-causal-geometric-analysis-of-latent-r-fig4.webp)

**What came out.** On graph-hopping, adjacent-step similarity is high for PaT (0.871), C (0.972) and CODI (0.898), and low for Cu (0.486), which rotates early before settling. On arithmetic it is lower across the board: PaT 0.711, C 0.512, Cu 0.574 and CODI just 0.271 (all from Table 5).

![Stable versus rotating causal subspaces: Coconut on graph-hopping keeps nearly the same subspace between steps, CODI on arithmetic rotates it by roughly 59 degrees.](/imgs/blogs/observable-patterns-are-not-explanations-a-causal-geometric-analysis-of-latent-r-4.webp)

Converting the extremes into angles (author-computed, and only a one-dimensional cartoon of a many-dimensional subspace), 0.972 is roughly a 10-degree turn and 0.271 roughly 59 degrees. The GPT-2 pattern is clean: where thoughts carry little behavioral influence, their causal subspace is frozen; where they carry a lot, it rotates step to step.

**When it fails.** On Llama the pattern breaks. The appendix caption for the Llama version of this analysis says plainly that subspace geometry "neither splits cleanly by task nor tracks thought influence". Part of that is a rank artifact: PaT's subspace collapses to rank 1 or 2 on Llama, and with so few directions any small change shows up as a large swing. Read the stability result as a GPT-2 finding, not a law.

## Results at a glance

| Question | Tool | GPT-2 finding | Holds on Llama-3.2-1B? |
| --- | --- | --- | --- |
| Is the BFS frontier recurrence-specific? | depth-frontier probe | No: PaT matches C, Cu inverts it | Yes, PaT matches C "arguably better" |
| Is the scratchpad distillation-specific? | logit lens | No: PaT beats CODI on hit rate | CODI's own pattern vanishes |
| Are thoughts necessary? | test-time ablation | Graph no, arithmetic mostly yes | Varies, Cu flips direction |
| Do thoughts contribute when present? | causal tracing | Graph none, arithmetic $T_{\text{full}}$ strongest | Weaker for C and PaT, CODI still strong |
| Is influence graded? | gradient-subspace rescaling | Yes, 34 to 49% flips at high scale on "bypassed" thoughts | Comparable |
| Do influential directions move? | Markov $R^2$, principal angles | Static vs evolving tracks influence | Mixed; subspace stability does not track influence |

**What is load-bearing in the setup.** Models are trained per task, so "graph-hopping thoughts are weak" may describe a training run rather than the task. Only final checkpoints are analyzed, and $K = 6$ is short. One objection is handled: rerunning the subspace pipeline on the model's own predicted token instead of the gold token leaves the conclusions intact.

## Critique

**What is strong.** The control design is the contribution. PaT isolates recurrence, Cu isolates the curriculum, B and CoT isolate the probe itself, and each published pattern fails at least one of those tests. That is a cheap, general recipe, and every checkpoint is released. The move from "used or not" to "how much and where" also earns its keep: 0.2 points of ablation damage next to 34% amplification flips is a result the binary framing cannot express. It fits the push, seen in the [circuit hypothesis testing](/blog/paper-reading/ai-interpretability/hypothesis-testing-the-circuit-hypothesis-in-llms) post, toward interpretability claims stated as testable hypotheses.

**What is weaker.**

- The geometric section's headline (subspace stability tracks influence) is the least robust result, as the Llama appendix admits.
- "Influence" is measured three ways (ablation, tracing IE, flip rate) never put on one scale. Cu shows the cost: hurt by ablation, yet zero tracing recovery and no localized subspace.
- High-$\alpha$ flips show a direction *can* move the output, not that the model relies on it.
- "Observable patterns are insufficient" is well supported; the positive claim that the gradient subspace is where reasoning lives is untested semantically.
- Small inconsistencies: Cu's thought necessity is "4.8%" in the text against a 4.2-point drop in Table 1, and random ablation on arithmetic is called "inert" while its flip rates reach about a third.

**What ablation is missing.** A multi-task model, to separate task from training run; probes and subspace ranks tracked across checkpoints; and a semantic readout of the gradient subspace (the authors suggest a sparse Jacobian lens) to turn "where influence lives" into "what it computes".

**What would change my mind.** If a larger LRM (several billion parameters, more latent steps) showed the BFS frontier only in recurrent models and not in a PaT-style control, the "patterns are curriculum artifacts" reading would weaken. And if gradient-subspace stability tracked ablation damage on three or more model families, I would accept the geometric half of the story as general rather than GPT-2-specific.

The practical takeaway is the paper's closing line. Treat latent thoughts as hidden computation, not hidden explanation. Before reporting what a latent state "contains", show a control that lacks it and an intervention that changes behavior through it. For subspaces chosen because they move an output, see [rank-preserving Grassmannian steering](/blog/paper-reading/ai-interpretability/grassmannian-geodesic-steering-rank-preserving-subspace-control-for-inference-ti).

## References

- Darpan Aswal, Thomas Palmeira Ferraz, Yongxin Zhou, Maxime Peyrard. *Observable Patterns Are Not Explanations: A Causal-Geometric Analysis of Latent Reasoning Models.* EMNLP 2026 (main), pages 1898–1938. [ACL Anthology](https://aclanthology.org/2026.emnlp-main.83/) · [PDF](https://aclanthology.org/2026.emnlp-main.83.pdf). This post was written from the ACL Anthology venue PDF.
- Code: [github.com/darpanaswal/InterpretingLatents](https://github.com/darpanaswal/InterpretingLatents)
- Hao et al. (2025), *Training Large Language Models to Reason in a Continuous Latent Space* (Coconut).
- Shen et al. (2025), *CODI: Compressing Chain-of-Thought into Continuous Space via Self-Distillation*.
- Meng et al. (2022), *Locating and Editing Factual Associations in GPT* (causal tracing).
