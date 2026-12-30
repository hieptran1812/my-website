---
title: "Neural Procedural Memory: agent skills stored as steering vectors instead of prompt text"
date: "2026-12-30"
publishDate: "2026-12-30"
description: "How contrasting an agent's past successes and failures yields a vector that steers it mid-task, what the EMNLP 2026 results support, and where the evidence is thin."
tags: ["paper-reading", "ai-interpretability", "activation-steering", "agent-memory", "procedural-memory", "representation-engineering", "llm-agents", "emnlp-2026"]
category: "paper-reading"
subcategory: "AI Interpretability"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Neural Procedural Memory: Empowering LLM Agents with Implicit Activation Steering"
  authors: "Chengfeng Zhao et al."
  venue: "Findings of EMNLP 2026"
  url: "https://aclanthology.org/2026.findings-emnlp.856/"
---

> [!tldr]
> - **Claim.** An agent's "how to do it" memory can live in activation space. Contrast good and bad past runs, turn the difference into a vector, and add that vector to the residual stream while the agent works.
> - **Why it matters.** No weight updates and no extra prompt tokens. Textual memory says what to do; the vector tries to make the model actually do it.
> - **Most useful result.** Steering plus textual workflows has the best four-benchmark average on all three tested models, up to 41.89 on Qwen3-8B.
> - **Where it falls short.** Steering alone loses on average to plain textual workflows, and several numbers and design choices deserve a second look.

This analysis uses the ACL Anthology version of the paper (Findings of EMNLP 2026, pages 18107 to 18128). All numbers come from it unless I mark them as author-computed.

## The problem: knowing a rule is not the same as following it

Picture a household agent in a text game. Its task is "clean a bowl and put it in the cabinet." It has a memory note that says to use the right appliance to change an object's state before placing it.

It picks up the bowl, walks to the cabinet and puts the bowl inside. It never cleans it. It can even quote the rule in its reasoning, then skip the step. The paper calls this a **text-action disconnect**: the agent reads the instruction but the behaviour does not follow.

The authors split agent memory into two kinds. **Declarative memory** holds facts ("the user has a peanut allergy"). **Procedural memory** holds how to do things ("clean before placing"). Retrieval-augmented generation (RAG), which pastes retrieved text into the prompt, handles facts well. The paper argues that it handles procedures poorly.

The analogy they borrow from neuroscience is non-verbal skill. Think of riding a bike: you can read a manual about balance, but the skill is not stored as sentences. So their proposal is to store the skill where the model computes, not where it reads.

That proposal is **Neural Procedural Memory (NPM)**. It needs no training. It builds on activation steering, the family of methods that add a fixed direction to a model's hidden states to change behaviour. If that idea is new to you, the [dynamic-composition steering post](/blog/paper-reading/ai-interpretability/enhancing-instruction-following-of-llms-via-activation-steering-with-dynamic) is a useful warm-up.

![Framework overview from the paper: contrastive pairs, representation store, and retrieval, synthesis and intervention at inference](/imgs/blogs/neural-procedural-memory-empowering-llm-agents-with-implicit-activation-steering-fig1.webp)

*Figure 2 from Zhao et al. (2026). Stage I builds contrastive pairs, stage II stores hidden states, stage III retrieves, synthesizes and intervenes.*

## The core idea in one picture

Every token a language model processes has a hidden state at each layer: a long list of numbers. The running sum that layers read from and write to is called the **residual stream**.

Suppose you collect hidden states from moments when the agent behaved well and moments when it behaved badly. If the two groups sit in different places, the line from the bad cloud to the good cloud is a direction. Adding a bit of that direction during generation pushes the model toward the good side.

![Sketch of effective and degenerate hidden states, a main contrast direction, and a current state shifted along it](/imgs/blogs/neural-procedural-memory-empowering-llm-agents-with-implicit-activation-steering-1.webp)

*Illustrative points, not data from the paper. The arrow is the contrast direction; the shorter shift is what gets added at each generation step.*

The inference-time operation is one line of math. For a chosen layer $l$ and generation step $t$:

$$\tilde{h}_{l,t} = h_{l,t} + \alpha \cdot v_l(q)$$

The symbols are:

- $h_{l,t} \in \mathbb{R}^d$ is the original hidden state, with $d$ the hidden width (2560 for Qwen3-4B).
- $v_l(q) \in \mathbb{R}^d$ is the steering vector built for the current task $q$.
- $\alpha$ is a scalar that sets how hard to push.
- $\tilde{h}_{l,t}$ is the state the next layer actually sees.

A tiny worked example with made-up numbers: let $h = (2, -1)$, $v = (0.6, 0.8)$ and $\alpha = 1$. The steered state is $(2.6, -0.2)$. Nothing else in the model changes.

The vector depends on the task $q$. That is the main difference from older steering baselines such as contrastive activation addition (CAA), which computes one vector from the whole dataset and applies it to everything.

## Technique 1: two ways to build a contrast

A steering vector is only as good as the pairs behind it. NPM builds two kinds, and both come from the agent's own rollouts on training tasks. For each task, the model samples 16 trajectories at temperature 0.7.

A **trajectory** is the sequence of states and actions $\tau = \{s_1, a_1, \dots, s_K, a_K\}$, where $s_k$ is what the environment shows and $a_k$ is what the agent does at step $k$.

### Inter-trajectory contrast: a success against a failure

If the same task has both wins and losses, pair them:

$$\mathcal{P}_{\text{inter}} = \{(\tau^+, \tau^-) \mid \tau^+ \in \mathcal{T}^+,\ \tau^- \in \mathcal{T}^-\}$$

Here $\mathcal{T}^+$ is the set of successful runs and $\mathcal{T}^-$ the set of failed runs. Each run is summarised by the hidden state of its **last token**, at each target layer. The last token has seen the whole history, so it carries a summary of how things went.

The analogy is comparing two exam scripts for the same question: one passed, one failed. The difference is about the overall approach.

### Intra-trajectory contrast: good steps against bad steps in one failed run

On hard tasks the agent may rarely succeed, so there is little to pair against. The workaround is to look inside a failed run. Some steps are bad in an obvious way:

- **Redundancy:** the same command repeated in a row, a sign of a loop.
- **Invalidity:** an action that triggers an environment error, such as a format violation or an impossible move.

Call those the degenerate set $S_{\text{deg}} \subset \tau$. Everything else is effective: $S_{\text{eff}} = \tau \setminus S_{\text{deg}}$. A pair exists only when $S_{\text{deg}}$ is not empty:

$$\mathcal{P}_{\text{intra}} = \{(S_{\text{eff}}, S_{\text{deg}}) \mid S_{\text{deg}} \neq \emptyset\}$$

A step spans several tokens, so the representation averages twice: over tokens within a step, then over steps in the set.

$$\phi_l(S) = \frac{1}{|S|} \sum_{s \in S} \frac{1}{|s|} \sum_{i=1}^{|s|} h_{l,i}^{(s)}$$

Here $|S|$ is the number of steps in the set, $|s|$ is the token count of step $s$, and $h_{l,i}^{(s)}$ is the activation of token $i$ of that step at layer $l$.

![Two strips of agent steps showing last-token comparison of two runs, and green and red step groups within one failed run averaged into two points](/imgs/blogs/neural-procedural-memory-empowering-llm-agents-with-implicit-activation-steering-2.webp)

*Illustrative steps. Top: two runs, compared at their last token. Bottom: one failed run split into effective and degenerate steps.*

**Where this can fail.** The labels come from surface rules. A step can be legal, unrepeated and still wrong. The authors check the rules with an LLM judge over sampled steps and report a false positive rate of 0.61% and a false negative rate of 6.34% overall. So a few bad steps leak into the "effective" pool, mostly subtle logical errors. (The counts in their Table 5, 729 of 11,473, give 6.35% by my arithmetic, a rounding-level mismatch.)

## Technique 2: from pairs to a vector

For each historical task $Q_j$, NPM precomputes and stores the pair representations. For task $j$ with $N_j$ pairs, the store is:

$$C_l^{(j)} = \{(\phi_l(x_i^+), \phi_l(x_i^-))\}_{i=1}^{N_j}$$

Here $x_i^+$ and $x_i^-$ are the desirable and degenerate segments of pair $i$. Then, at test time:

1. A dense retriever (`all-mpnet-base-v2`) finds the $K = 8$ most similar historical tasks, $R_q$.
2. Their stored pairs are pooled into $M_l(q) = \bigcup_{j \in R_q} C_l^{(j)}$.
3. A function $\psi$ turns that pool into one direction: $v_l(q) = \psi(M_l(q))$.

The function $\psi$ is principal component analysis (PCA). PCA finds the direction along which a set of points varies the most. The appendix describes it as mean-centring the paired activations to remove shared task bias, computing principal components, and keeping the dominant one.

Why not just subtract the two averages? A mean difference is pulled by every instance-specific quirk. The first principal component keeps the main axis of variation and drops some of that noise.

A toy case: three pair differences of $(1.0, 0.1)$, $(0.9, -0.1)$ and $(1.1, 0.0)$ all point mostly along the first axis. The dominant direction is close to $(1, 0)$. The small wobble on the second axis is noise, and it is discarded.

Two details are left open. A principal component has no inherent sign, so something must orient it from degenerate to effective, and the paper does not say what. The main text also speaks of the first component of the contrastive differences, while the appendix speaks of centred representations.

### Choosing inter or intra

The system picks one contrast type per task using a length rule. Let $L_q$ be the average length of the successful trajectories retrieved for this task, $\bar{L}$ the benchmark-wide average, and $\gamma = 1.5$:

$$g = \begin{cases} \text{intra-trajectory}, & \text{if } L_q > \gamma \bar{L} \\ \text{inter-trajectory}, & \text{otherwise} \end{cases}$$

The logic: long tasks tend to fail through local loops, so use the step-level fix. Short tasks tend to fail through bad global planning, so use the whole-run fix.

There is a gap here. Intra-trajectory contrasts exist to cover tasks where successes are scarce, but $L_q$ is computed from successful trajectories. The paper does not say what happens if the retrieved tasks have none.

### Which layers, and how hard to push

Vectors are injected into middle-to-late layers: 17 to 19 for Qwen3-4B and Qwen3-8B, and 46 to 48 for MiniCPM3-4B. For another view on picking intervention layers, see [LayerNavigator](/blog/paper-reading/ai-interpretability/layernavigator-finding-promising-intervention-layers-for-efficient-activation).

The strength $\alpha$ is chosen adaptively. From a candidate set $A$, take the largest value whose effect on the next-token distribution stays small:

$$\alpha^* = \max\left\{\alpha \in A \;\middle|\; D_{\text{KL}}\big(P(\cdot \mid x_{\lt t}) \,\|\, P_\alpha(\cdot \mid x_{\lt t})\big) \le \epsilon\right\}$$

Here $P$ is the unsteered next-token distribution given the context $x_{\lt t}$, $P_\alpha$ the steered one, and $D_{\text{KL}}$ the Kullback-Leibler divergence, a measure of how far apart two distributions are. The threshold $\epsilon$ is a safety limit: push as hard as possible without distorting the model's output too much. The paper does not report the candidate set or the value of $\epsilon$, which is a real obstacle to reproducing it.

## What does the vector separate?

Steering only works if good and bad behaviour occupy different regions. The paper checks this three ways.

First, projecting layer 18 states of Qwen3-4B on ALFWorld onto two principal components shows green (positive) and red (negative) points forming separate clouds, mostly along the first component.

![Four PCA scatter plots with green positive and red negative points separated along the first component](/imgs/blogs/neural-procedural-memory-empowering-llm-agents-with-implicit-activation-steering-fig2.webp)

*Figure 4 from Zhao et al. (2026): PCA of hidden states at layer 18. Panels (a) and (b) use inter contrasts, (c) and (d) intra.*

Second, a linear support vector machine (a straight-line classifier) separates the two classes in the full space. Five-fold accuracy on Qwen3-4B runs from 88.46% (WebShop, inter) to 99.99% (ALFWorld, intra).

I would read the intra numbers carefully. Degenerate steps are defined by repetition and environment error messages, which are visible in the text. A linear probe can plausibly score near 100% by reading those surface cues. That is my inference, not something the paper tests. High separability here does not prove the vector encodes a deep notion of procedural skill.

Third, the steering vectors themselves are compared with each other using cosine similarity, after centring. Grouped by task type, they form blocks on the diagonal.

![Four heatmaps of pairwise cosine similarity between steering vectors grouped by task type and interaction target](/imgs/blogs/neural-procedural-memory-empowering-llm-agents-with-implicit-activation-steering-fig3.webp)

*Figure 5 from Zhao et al. (2026): cosine similarity of centred steering vectors, grouped by task type (a, b) and by target object (c, d).*

The blocks mean that vectors for similar tasks point in similar directions. The paper notes that *PickCool*, *PickHeat* and *PickTwo* share similarity because all involve picking, while *LookAt* stands apart. Grouped by object, the intra vectors show clearer blocks than the inter ones: a loop around a desk lamp looks similar across tasks.

One caveat: similar tasks retrieve overlapping neighbours, so they build vectors from overlapping pools. Some block structure should follow from retrieval alone. The paper does not include a control for that.

## Decomposing the vector into behaviours

To read what a vector does, the authors learn a small sparse dictionary on layer 18 states: **16 directions**, with at most 3 active per step. This is a miniature version of the sparse autoencoder idea covered in the [SAE scaling post](/blog/paper-reading/ai-interpretability/scaling-and-evaluating-sparse-autoencoders).

Each direction $f$ is labelled by checking how much its activation tells you about the action type $a$. The score is mutual information, $MI(F; A)$, which is zero when the two are independent. An LLM (DeepSeek-V3.2) then writes a short label from top examples and statistics.

Three of the 16 directions are dead. Among the rest, examples include:

| Direction | Label | Active on success | Active on failure |
|---|---|---|---|
| F0 | Redundant observation | 7.3% | 46.2% |
| F7 | Premature completion claim | 8.0% | 40.0% |
| F8 | Initial search planning | 67.1% | 28.4% |
| F6 | Final placement | 33.0% | 21.9% |

To see what a steering vector amplifies, they project it onto each direction $w_i$:

$$p_i = w_i^\top \frac{v}{\|v\|}$$

A positive $p_i$ means the vector pushes that behaviour up; a negative one pushes it down.

The case study is a PickHeat task, "heat some apple and put it in garbagecan." Unsteered, the agent takes 33 steps. With inter steering it takes 14, with more early planning (F8) and final placement (F6). With intra steering it takes 24, with more targeted search (F13, F14) and less premature termination (F7).

![Three heatmaps of feature activations across steps for unsteered, inter-steered and intra-steered runs of one task](/imgs/blogs/neural-procedural-memory-empowering-llm-agents-with-implicit-activation-steering-fig4.webp)

*Figure 6 from Zhao et al. (2026): feature activations per step for one PickHeat task. Red lines mark features that shifted.*

This is one trajectory, chosen for illustration. It shows the mechanism is plausible, not that it is typical. The paper's summary across vectors is that intra vectors are more concentrated: their top three directions hold 43.6% of projection mass on average, against 38.0% for inter. A perfectly even spread over 13 live directions would give about 23% (author-computed), so both are moderately focused.

### The causal test

Correlation between a direction and a behaviour is weak evidence. So the authors turn single directions up and down and measure task success. This is, to me, the strongest interpretability result in the paper.

![Bars of percentage-point changes in success when suppressing or amplifying the redundant-observation and early-stop features](/imgs/blogs/neural-procedural-memory-empowering-llm-agents-with-implicit-activation-steering-4.webp)

*Paper's Table 6: baseline success 35.07%. Suppressing failure features helps and amplifying them hurts.*

Suppressing F7 gives +2.99 points and amplifying it gives -7.46. Suppressing F0 gives +7.47 and amplifying it -2.23. Suppressing both gives 46.27%, a gain of 11.20 points. The signs flip as predicted, which is good evidence that these directions matter.

Two cautions. The 35.07% baseline does not match any no-memory ALFWorld number in the main table (23.88, 30.60 or 39.55), and the paper does not say which setup it is. The percentages also look like fractions of 134 tasks (47 of 134 is 35.07%), which is my inference. If so, +2.99 points is four tasks.

## How large should the retrieval pool be?

The authors vary $K$ from 1 to all tasks and track how features move in the synthesized vector.

![Two line charts of feature activation change as the retrieval pool size grows from one to all](/imgs/blogs/neural-procedural-memory-empowering-llm-agents-with-implicit-activation-steering-fig5.webp)

*Figure 7 from Zhao et al. (2026): change in feature activation relative to K equals 1. Solid lines are positive features, dashed lines negative.*

Task-specific behaviours such as final placement (F6) and systematic search (F13) peak at a moderate pool and then fall. The paper describes general behaviours such as redundant observation (F0, pushed down) as strengthening with pool size; in the plots, most of F0's movement happens at the final "All" point.

The reading is intuitive. A tiny pool is dominated by instance noise. A huge pool averages in unrelated tasks, which washes out the specific rule. The argument for retrieval over one global vector rests on this trade-off. The error bars in the plots are wide, though, and several differences sit inside them.

## Results

The evaluation covers four agent benchmarks: ALFWorld (household tasks, success rate), WebShop (shopping), ScienceWorld (lab procedures) and BabyAI (gridworld), the last three by average reward. Models are MiniCPM3-4B, Qwen3-4B and Qwen3-8B. Explicit baselines are **Insights** (general guidelines in the prompt) and **Workflows** (step templates in the prompt). Implicit baselines are CAA and Mass-Mean, both fixed dataset-wide shifts.

![Grouped bars of four-benchmark averages for seven memory methods on three models, with NPM highlighted](/imgs/blogs/neural-procedural-memory-empowering-llm-agents-with-implicit-activation-steering-3.webp)

*Four-benchmark averages from the paper's Table 1, shared scale.*

| Model | No memory | Workflows | CAA | Mass-Mean | NPM | NPM + Workflows |
|---|---|---|---|---|---|---|
| MiniCPM3-4B | 22.60 | 32.68 | 18.58 | 24.71 | 28.87 | 34.47 |
| Qwen3-4B | 28.14 | 34.23 | 16.84 | 26.04 | 31.39 | 37.60 |
| Qwen3-8B | 30.63 | 37.90 | 22.79 | 31.89 | 36.32 | 41.89 |

The honest summary has three parts.

**NPM beats no memory and the static steering baselines on average.** The gaps over CAA are large, and CAA sometimes does much worse than no memory (13.85 against 32.21 on WebShop with MiniCPM3-4B). A single global vector is a poor fit for multi-step skills.

**NPM does not beat textual workflows.** On the averages, Workflows is ahead on all three models. NPM wins some cells, such as WebShop with Qwen3-4B (48.00 against 45.73), but it loses ALFWorld with the same model by a wide margin (40.30 against 52.99). The paper words this as "comparable" and "competitive."

**The hybrid has the best averages.** It is not best in every cell: on WebShop with MiniCPM3-4B, Workflows alone (54.97) beats the hybrid (51.21). On ScienceWorld with Qwen3-4B, Workflows (23.59) also beats it (21.97). Still, ALFWorld with Qwen3-4B jumps from 52.99 to 61.19 when the vector is added to the workflow, which is the most striking single gain.

What about noise? The paper reports single values with greedy decoding and no confidence intervals. If ALFWorld has 134 tasks, the standard error of a success rate near 40% is about 4 points (author-computed). Many gaps in the table are below twice that.

### Granularity, latency and a second model

The ablation on contrast type shows no single winner. Intra does well on ALFWorld, inter on WebShop, and the length rule reduces the variance across settings. The authors admit the rule sometimes falls below the better single choice.

On cost, the appendix reports latency in milliseconds:

| Method | Retrieval | Synthesis | Probe | Prefill |
|---|---|---|---|---|
| No memory | none | none | none | 63.46 |
| Textual memory | 13.83 | none | none | 279.89 |
| NPM | 13.83 | 77.42 | 130.46 | 71.09 |

The totals are 293.72 ms for textual memory and 292.80 ms for NPM (author-computed). The paper says NPM adds no extra penalty over textual memory, and that holds. Neither is cheap next to 63.46 ms, though. NPM saves context space, but by these figures not wall-clock time.

Storage is small: three stored vectors per trajectory per layer, about 45 KB for Qwen3-4B with three layers in half precision. The "single forward pass" cost for building memory leaves out the rollouts themselves, which at 16 per task are likely the dominant expense.

The appendix also transfers the method to RoboBrain, an embodied model. Using Qwen3-4B trajectories and RoboBrain's own activations, intra steering breaks loops in 57.9% of 19 held-out tasks. The share of tasks with degenerate actions falls from 100% to 43.1%, and the share of degenerate actions from 70% to 39.7%. One oddity: with 19 tasks, no whole count gives 43.1% (8 of 19 is 42.1%), so there may be a typo or an unstated averaging step.

## Critique

**What is strong.**

- The framing is clear and useful. Storing skills as directions is a natural extension of steering to long agent tasks.
- Per-task synthesis clearly beats a single global vector on average in this setting.
- The bidirectional feature intervention is a real causal check, not just a correlation plot.
- The hybrid result suggests text and activations carry partly different information.

**What is weak.**

- The headline "comparable to textual memory" covers a clear loss to the better textual baseline on averages.
- There are no seeds or intervals, and many differences are small.
- Key settings for the strength search, $A$ and $\epsilon$, are missing.
- Retrieval, PCA extraction and adaptive strength are not isolated from one another. We cannot tell how much each contributes.
- The method needs some successful rollouts to start, which the authors flag as a cold-start problem.
- One fixed vector applies throughout the task, so it cannot switch behaviour between stages. The authors also list this.

**The missing ablation I would want most.** Compare retrieved-pool PCA vectors against vectors from **random** pools of the same size. If random pools do about as well, the "memory" is really a generic anti-loop direction. The growth of general behaviours with pool size makes this a live possibility.

**What would change my mind.** I would be much more convinced that NPM stores task-specific procedures if retrieved vectors beat random-pool and other-task vectors by clear margins across several seeds, and if the gain survived on tasks where no loop or invalid action ever occurs. I would be less convinced if a single "stop repeating yourself" direction reproduced most of the gain.

For a contrast with storing experience as text, see [ReasoningBank](/blog/paper-reading/ai-agent/reasoningbank-reasoning-memory).

## When to use it, and when not

- **Use it** when you control an open-weight model, already log agent trajectories with outcomes, and want to reduce loops and invalid actions without growing the prompt.
- **Combine it** with written workflows if your agent follows them unreliably. That is where the paper's best averages are.
- **Skip it** for closed APIs, since you need access to the residual stream.
- **Skip it** if latency is the bottleneck and you expect steering to be free. The strength probe is a sizeable cost.
- **Test first** on your own loop and error statistics, with random-pool controls, before believing that a task-specific skill has been recovered.

## References

- Chengfeng Zhao, Yuqiao Tan, Shizhu He, Yequan Wang, Jun Zhao, Kang Liu. "Neural Procedural Memory: Empowering LLM Agents with Implicit Activation Steering." Findings of EMNLP 2026. [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.856/)
- Code released by the authors: [NPM-vllm-version](https://github.com/JJJAYYYZhao/NPM-vllm-version)
- Related posts: [instruction following with dynamic activation steering](/blog/paper-reading/ai-interpretability/enhancing-instruction-following-of-llms-via-activation-steering-with-dynamic), [LayerNavigator](/blog/paper-reading/ai-interpretability/layernavigator-finding-promising-intervention-layers-for-efficient-activation), [ReasoningBank](/blog/paper-reading/ai-agent/reasoningbank-reasoning-memory)
