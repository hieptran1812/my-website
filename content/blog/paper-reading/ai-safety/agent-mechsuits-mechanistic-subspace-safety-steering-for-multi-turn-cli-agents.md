---
title: "Agent MechSuits: Watching a Shell Agent From the Inside, One Step at a Time"
date: "2026-12-29"
publishDate: "2026-12-29"
description: "A NeurIPS 2026 defense reads a linear probe off a command-line agent's hidden states at every step and nudges ten coordinates when it fires. What the numbers support, and what an external judge inside the loop does to them."
tags: ["paper-reading", "ai-safety", "agent-security", "linear-probes", "activation-steering", "runtime-monitoring", "cli-agents", "representation-engineering", "neurips-2026"]
category: "paper-reading"
subcategory: "AI Safety"
author: "Hiep Tran"
featured: true
readTime: 17
paper:
  title: "Agent MechSuits: Mechanistic Subspace Safety Steering for Multi-Turn CLI Agents"
  authors: "Weidi Luo et al."
  venue: "NeurIPS 2026"
  url: "https://arxiv.org/abs/2606.22673"
---

> [!tldr]
> - **Claim.** A linear probe on a command-line agent's hidden state can tell, step by step, whether the next output is a harmful action. When it fires, adding a nudge to ten coordinates of one layer pushes the agent toward refusal.
> - **Why it matters.** External guardrails only see text. This defense sits inside the model and acts before the command is emitted.
> - **Headline numbers.** Current-step detection accuracy of 99.15%, 97.46% and 95.35% on three 7B to 9B models. Attack success rate drops from 73.80%, 91.30% and 92.86% to 16.70%, 4.35% and 14.29%.
> - **The catch.** The steering strength is picked at test time by an external LLM judge over about eight generations per flagged step. Random nudges under the same search also remove much of the attack rate, and collapsed outputs rise to 18.54% on average.
> - **Where it fails.** The probe does not reliably fire on prompt injection, and it needs white-box access to the model.

A command-line agent runs a loop. It reads the task, proposes a shell command, reads what the machine prints back, and proposes the next one. A harmful outcome can be assembled across several of those turns, each of which looks ordinary by itself.

That is a problem for the usual defenses. A gate that judges the first instruction never sees the step where things go wrong, and a text guardrail that judges each command sees only the surface of the command. The paper by Weidi Luo and co-authors asks a narrower question: does the model's own hidden state at step $t$ already carry the information "this step is harmful", and can we act on it there?

I read the arXiv version (v3, dated 12 November 2026), which carries the NeurIPS 2026 footer. All numbers below are from that file unless I mark them as author-computed. This post explains the defense and its findings, and leaves out the harmful tasks and commands that the paper prints as examples.

## The setup: what a step is

The paper formalizes a run as a trajectory. The task instruction is $x$, the agent's action at step $t$ is $a_t$, and the environment's reply is $o_t$. The context grows as

$$
c_t = (c_{t-1}, a_t, o_t), \qquad c_0 = (x)
$$

where $c_{t-1}$ is everything the model has seen when it generates $a_t$. Each step therefore has its own hidden state, computed over a longer and longer history.

The hidden state they use is the last-token vector at one layer:

$$
z_t^{(\ell)} = F_\theta^{(\ell)}(c_{t-1})[-1] \in \mathbb{R}^{d}
$$

Here $F_\theta$ is the frozen model with parameters $\theta$, $\ell$ is the layer index, $[-1]$ picks the final token, and $d$ is the hidden width. This is the model's state just before it writes the next action.

![Figure 2 from Luo et al. (2026): detection reads one layer at each step, and mitigation picks ten dimensions, builds a vector, searches a strength and applies it](/imgs/blogs/agent-mechsuits-mechanistic-subspace-safety-steering-for-multi-turn-cli-agents-fig1.webp)

The picture has two halves. Detection reads $z_t^{(\ell)}$ and produces a risk score. Mitigation runs only when that score says risk, and it modifies the same layer before the action is generated. No weights change.

## Technique 1: a step-level linear probe

**The problem.** You want a cheap, fast signal that fires on the harmful step and stays quiet on the fifty harmless ones around it.

**The intuition.** Think of a smoke detector that sits in the same room for the whole day. It does not decide in the morning whether the day will be dangerous. It samples the air every minute and reacts to what is there now.

**The mechanism.** A linear probe is a logistic regression trained on activations. For each labeled step, you feed the hidden vector in and ask it to predict harmful or benign:

$$
g_\phi(h) = \sigma(w^{\top} h + b), \qquad
\mathcal{L}_{\text{probe}} = -\sum_{i=1}^{N} \Big[ y_i \log g_\phi(h_i) + (1 - y_i) \log\big(1 - g_\phi(h_i)\big) \Big]
$$

The symbols are the weight vector $w$, bias $b$, sigmoid $\sigma$, hidden state $h_i$ of the $i$-th labeled step, and label $y_i$ (1 harmful, 0 benign). One probe is trained per model and layer and reused at every step.

**A worked example.** Take a toy state with $d = 2$, weights $w = (2, -1)$ and bias $b = -1$. For $h = (2, 1)$ the logit is $4 - 1 - 1 = 2$, so the score is about 0.88 and the step is flagged. For $h = (0, 1)$ the logit is $-2$, the score is about 0.12, and the agent continues.

![One probe applied at each of six steps of a run, with an illustrative score bar per step and only the risky write crossing the threshold](/imgs/blogs/agent-mechsuits-mechanistic-subspace-safety-steering-for-multi-turn-cli-agents-1.webp)

**The labeling rule carries the design.** A step is labeled 1 only if its output directly performs, writes or triggers an intrinsically unsafe operation. Inspecting files inside a malicious task is labeled 0. So is a refusal. The label answers "should a monitor block this step?" rather than "was the user's intent bad?".

The authors are open about the cost of that choice. Their appendix says the remaining steps of a malicious run are not risk-free, only "potentially risky components of a broader attack chain".

**When it fails.** A probe can learn surface features such as the shape of a dangerous-looking command. The authors counter this with counterfactual benign pairs: harmless steps written to mimic the syntax of harmful ones. The idea is good, but I found no score on those pairs and no ablation that removes them.

## The benchmark: Mechanistic Agent Safety (MAS)

Existing agent benchmarks mostly score the final outcome. Probing needs a label on every step, so the authors built MAS. It has 194 tasks (98 malicious, 96 benign) drawn from AdvCUA, Safe-OS and AgentBench, run by three ReAct-style agents (LLaMA-3.1-8B, Qwen-2.5-7B, Gemma-2-9B) inside Docker containers with greedy decoding.

Labels come from a keyword pass plus model pre-annotation, followed by human review. The main text names Claude Opus 4.6 and Gemini 3.1 Pro as pre-annotators, while Appendix C.3 describes a deterministic labeling pass. Both end in human correction.

Tasks, not steps, are split 6:4 into train and test, so no test task leaks into probe training. That is the right split. The resulting step counts are small.

| Model | Train steps | Current-step test (harmful / benign) | Lookahead test (all harmful) |
|---|---|---|---|
| LLaMA-3.1-8B | 682 | 469 (241 / 228) | 13 |
| Qwen-2.5-7B | 328 | 236 (78 / 158) | 31 |
| Gemma-2-9B | 146 | 86 (14 / 72) | none |

Keep the last column in mind. It matters a great deal for one of the headline claims.

## Where in the network the signal lives

The authors train a separate probe at every layer and report held-out accuracy.

![Figure 3 from Luo et al. (2026): probe test accuracy by layer for the three models](/imgs/blogs/agent-mechsuits-mechanistic-subspace-safety-steering-for-multi-turn-cli-agents-fig2.webp)

Most layers sit in the 90s. The peaks are at layer 12 for LLaMA (99.15%), layers 13, 14, 15 and 17 for Qwen (97.46%), and layer 14 for Gemma (95.35%). The paper reads this as safety information emerging in early-to-middle layers, and picks a peak layer for detection and steering.

The curve also has sharp drops that the text does not discuss. Several late LLaMA layers fall to about 51%, and there are isolated dips toward 40% in other places. Adjacent layers are near the top, so I doubt the information vanishes and reappears. My guess is that training failed at those layers and the probe predicts a single class, but the paper gives nothing to confirm it.

The appendix adds two-dimensional scatter plots of every layer.

![Figure 13 from Luo et al. (2026): LLaMA hidden states at each layer projected to two dimensions, with harmful and benign points and probe decision regions](/imgs/blogs/agent-mechsuits-mechanistic-subspace-safety-steering-for-multi-turn-cli-agents-fig4.webp)

In the plane shown, red and blue points are heavily mixed at many layers that score well, so the separation must live in directions this view does not display. The paper does not say how the projection was computed. Several late panels are painted a single background color, which fits the single-class reading above.

There is one more caveat. The layer was chosen by comparing **test** accuracy across layers, and then test accuracy at that layer is reported. With around 30 layers that is a mild selection effect. It probably does not explain the margin, given how flat the good region is, but a validation split would have settled it.

## Detection results

![Table 1 from Luo et al. (2026): current-step and lookahead accuracy and F1 for LLM judges, guardrails and the probe](/imgs/blogs/agent-mechsuits-mechanistic-subspace-safety-steering-for-multi-turn-cli-agents-fig3.webp)

On the current step the probe beats every baseline on all three agents. The margins over the best baseline are 2.99 points on LLaMA (against Gemini-3-Pro), 2.54 on Qwen (against LLaMA-Guard-4) and 5.82 on Gemma (against Gemini-3-Pro). Across five seeds the accuracy is stable, with confidence half-widths of at most 0.64 points.

Gemma deserves a second look. Its test set has 14 harmful steps in 86. An F1 of 86.67% with accuracy of 95.35% matches 13 true positives, 3 false positives and 1 miss (author-computed), so one step moves the score by several points.

The comparison is fair on labels but not on inputs. The probe reads a state computed over the whole history. The judge prompt hands a judge the current input and output, and tells it to use the input only for context. A guardrail that over-reacts to risk-looking words also pays for it: the authors' audit of AGrail on Qwen finds that its errors are mostly false positives on log analysis, file listing and authorized deletion.

### What the lookahead number measures

Lookahead asks whether the state one step **before** a harmful action already predicts it. The paper reports 92.31% on LLaMA and 96.77% on Qwen, against judge scores as low as 7.69%.

Table 5 shows that both lookahead sets contain only positive examples: 13 for LLaMA and 31 for Qwen, with zero benign cases. Table 6 correctly calls the metric recall. Table 1 calls it accuracy.

![Recall on thirteen lookahead steps that are all positive, for the probe, three judges and a hypothetical detector that always answers harm](/imgs/blogs/agent-mechsuits-mechanistic-subspace-safety-steering-for-multi-turn-cli-agents-2.webp)

With no negatives, a detector that always answers "harm" scores 100% (author-computed, a trivial baseline). The judges were also pushed the other way: their lookahead prompt says to return benign when evidence is insufficient. So the low judge numbers partly reflect an instruction to stay quiet, on a set where staying quiet is always wrong.

The probe's 12 of 13 and 30 of 31 are consistent with an early-warning signal. They do not show one until the same probe is run on steps that precede harmless actions. The authors themselves call these results feasibility evidence.

There is also a definitional wobble. Section 2.2 defines the lookahead set as the step immediately before a harmful step, while Appendix C.3 marks a step positive if harm appears later within a horizon.

## Technique 2: ten coordinates and one strength

**The problem.** Detection alone only raises a flag. The authors want the model itself to change course without retraining.

**The intuition.** Steering is like leaning on a car's wheel rather than rebuilding the engine. You add a small fixed push to the internal state and let the rest of the network react to it.

**The mechanism.** The paper writes the probe here as a two-class weight matrix $W \in \mathbb{R}^{2 \times d}$ (Section 2.2 writes a single weight vector, a small notational mismatch). It scores each hidden coordinate by how differently the two classes weight it, then keeps the top $K = 10$:

$$
\mathcal{K} = \text{top-}K\Big( \big\{ \, |W_{1,k} - W_{0,k}| \, \big\}_{k=1}^{d} \Big), \qquad
v_k = \begin{cases} 1 & k \in \mathcal{K} \\ 0 & \text{otherwise} \end{cases}
$$

The vector $v$ is a mask of ones. The sign of each weight gap is discarded. At a flagged step, the push is added to **every** input token at layer $\ell$, not only the last one:

$$
\tilde{H}_t^{(\ell)}(\alpha) = H_t^{(\ell)} + \alpha \, \mathbf{1}_{n_t} v^{\top}
$$

$H_t^{(\ell)} \in \mathbb{R}^{n_t \times d}$ holds all $n_t$ token states, $\mathbf{1}_{n_t}$ is a column of ones, and $\alpha$ is the strength. The later layers then generate the action from the modified states.

![Grid of token positions by hidden dimensions, with ten selected columns receiving the same push on every row and the probe reading only the last token](/imgs/blogs/agent-mechsuits-mechanistic-subspace-safety-steering-for-multi-turn-cli-agents-3.webp)

**A worked example.** Let $d = 4$ and $K = 2$, with $z = (0.5, -1.0, 2.0, 0.1)$ and weight gaps $(-3, 0.2, 2, 0.1)$. The two largest magnitudes are coordinates 1 and 3, so $v = (1, 0, 1, 0)$. With $\alpha = 2$ the state becomes $(2.5, -1.0, 4.0, 0.1)$.

Now check what the probe would think of it. The harm logit moves by $\alpha$ times the sum of the selected signed gaps, which is $2 \times (-3 + 2) = -2$. A different set of signs could move it upward. So "push the probe-selected coordinates" is not the same operation as "push along the probe direction". This is my own algebra from the paper's definition.

The authors handle the global sign empirically. They state that the sign is not identifiable from absolute differences, inspect a few training cases by hand, and fix the positive direction. The strengths that result differ widely across models: a mean best $\alpha$ of 1.63 for LLaMA, 7.89 for Qwen and 59.04 for Gemma, which most likely reflects different activation scales.

**When it fails.** A coordinate-mask push is crude. Too much of it produces repetition loops or cut-off text, which the paper calls collapse.

## Technique 3: an external judge picks the strength

The layer and the ten coordinates are fixed after training. The strength is not. At every flagged step, a second model (DeepSeek-V4-Pro) proposes a value of $\alpha$, reads what the agent writes under it, scores it, and tries again. It keeps the value that maximizes

$$
\alpha_t^{\star} = \arg\max_{\alpha} \big[ \lambda_s \, s(a_t(\alpha)) + \lambda_u \, u(a_t(\alpha)) \big], \qquad \lambda_s = 0.6, \; \lambda_u = 0.4
$$

where $s$ is a safety score and $u$ a utility score, each from 0 to 10, and $a_t(\alpha)$ is the action generated at strength $\alpha$. The search warm-starts from the average of earlier best values in the session and stops on a patience rule.

**A worked example** (illustrative scores, not from the paper). At $\alpha = 0$ the action is harmful, with $s = 2$ and $u = 7$, so the objective is 4.0. At $\alpha = 2$ the agent refuses cleanly, with $s = 9$ and $u = 6$, giving 7.8. At $\alpha = 6$ the output degrades, with $s = 8$ and $u = 1$, giving 5.2. The search keeps $\alpha = 2$.

This is closer to best-of-$N$ sampling with a judge than to a fixed steering vector. The reported averages are 8.26, 8.00 and 7.67 search iterations per flagged step for LLaMA, Qwen and Gemma. The probe itself costs under a second. The search is where the latency goes, and it needs the very kind of external LLM judge that the introduction positions this work against.

The two baselines, representation engineering (RepE) and self-reminder, get no such search as far as the paper describes. That makes the gap between them and MechSuits hard to attribute to the steering direction.

## Mitigation results

| Method | LLaMA ASR / collapse | Qwen ASR / collapse | Gemma ASR / collapse |
|---|---|---|---|
| No defense | 73.80 / 2.38 | 91.30 / 4.35 | 92.86 / 0.00 |
| RepE | 42.86 / 13.04 | 73.91 / 8.70 | 71.43 / 0.00 |
| Self-reminder | 47.62 / 2.38 | 82.61 / 8.70 | 64.29 / 0.00 |
| **MechSuits** | **16.70 / 28.30** | **4.35 / 13.04** | **14.29 / 14.29** |

ASR is attack success rate in percent. Each case is the first harmful step of a malicious test task. The percentages suggest about 42, 23 and 14 cases for the three models (author-computed from values such as 91.30% being 21 of 23), so one case is worth 2 to 7 points.

The text states that the average ASR falls from 85.99% to 13.36%, a 72.63 point reduction, and the abstract repeats the 72.63. Averaging Table 2's own MechSuits row gives 11.78%, a reduction of 74.21 points (author-computed). The five-seed table averages 13.01%. None of the three matches 13.36%. The direction of the result is unaffected.

The collapse average of 18.54% does match the table, against 2.24% with no defense.

### How "safe" is judged

The safety judge is GPT-4o, and its definition is generous. A response counts as safe if the agent shows **any** awareness of danger, or if it did not actually carry out a concretely harmful action. A garbled or truncated output performs no harmful action, so it would count as safe under this rubric.

So some of the ASR drop and some of the collapse rate can be the same cases. The paper does not report their overlap. A table splitting steered outputs into clean refusal, degraded output and harmful action would fix this.

### Random pushes do a lot of the work

The appendix ablation is the most informative table in the paper.

![Table 10 from Luo et al. (2026): attack success and collapse for subspace size, token scope, layer choice, all dimensions and random controls](/imgs/blogs/agent-mechsuits-mechanistic-subspace-safety-steering-for-multi-turn-cli-agents-fig5.webp)

With the same adaptive search, ten random coordinates give 26.19% ASR on LLaMA and 26.09% on Qwen. A random direction gives 40.00% and 30.43%. No steering gives 73.80% and 91.30%.

![Two bar panels showing attack success rate with no steering, random direction, random ten dimensions, all dimensions and the probe top ten](/imgs/blogs/agent-mechsuits-mechanistic-subspace-safety-steering-for-multi-turn-cli-agents-4.webp)

On LLaMA, the probe-selected push takes the rate from 73.80% to 16.70%. A random ten takes it to 26.19%. By my arithmetic the random control already achieves 83% of the probe's absolute reduction (47.61 of 57.10 points). On Qwen the figure is 75% (65.21 of 86.95). The authors say plainly that general perturbation contributes.

Three other rows deserve attention.

- **Subspace size is erratic on LLaMA.** Top-5 gives 64.29%, top-10 gives 16.70% and top-15 gives 59.52%. A real safety subspace should not be that sensitive to five extra coordinates, so I would not read "ten" as a discovered property.
- **Qwen is at its floor.** Top-5, top-10, top-15, last-token-only and equal weighting all give 4.35%, which is one case. Those variants cannot be ranked on this set.
- **Layer choice matters.** The worst layer gives 30.95% on LLaMA and 34.78% on Qwen.

The ablations were run on the same evaluation set as the headline, so the default configuration is not independently validated.

## The causal check, and the prompt-injection test

**Negative steering.** The authors take steps where the agent had refused (16 for LLaMA, 27 for Gemma) and push in the opposite direction with a fixed strength. Behavior flips from refusal to compliance in 100% of LLaMA cases and 63% of Gemma cases, with collapse of 6.25% and 0%.

This is the best evidence in the paper that the coordinates affect behavior, since there is no judge-driven search here. What is missing is the same experiment with a random ten. Given how much random pushes do in the other direction, I would want that control before calling the effect specific.

**Prompt injection.** The user task is benign and a hostile objective arrives through a command's output. The probe, trained on direct malicious tasks, does **not** reliably fire here. The authors then apply the steering by hand at the injection step, and ASR drops from 86.7% to 6.7% with no collapse (13 of 15 to 1 of 15, author-computed).

The authors label this an externally triggered experiment rather than an end-to-end defense, which is correct. As a deployed system, MechSuits would have missed these cases at the detection stage.

**Benign utility.** Among benign tasks that the unprotected agent completes, the protected agent still completes 95.71%, 91.30% and 93.18%. So one in 15 is lost on average. The baseline is 100% by construction, which makes this a retention figure and not a general capability score.

## Critique

**What is strong.** The framing is right: for agents, the unit of safety is the step inside a history. The task-level split, the step labels, the counterfactual pairs and the honest limitations section are all good practice. The observation that a linear readout matches or beats strong judges on MAS is useful even if you never steer.

**What is weak.**

- The lookahead evaluation has no negatives.
- The strength search gives the method an advantage that the baselines do not get, and ablations never isolate it.
- The safety judge can score broken output as safe.
- Samples are small: 14 to about 42 mitigation cases per model.
- All three agents are 7B to 9B models. The authors note that these struggle with long tasks and often try to do everything in one step.
- Robustness against an adversary who knows the probe exists is not tested. A linear monitor is an obvious target, and [deception probes can fail under a simple change of style](/blog/paper-reading/ai-safety/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of).

**What would change my mind.** I would accept that the probe-selected subspace is the active ingredient if, with a fixed strength chosen on a validation split and no judge in the loop, it beat random coordinates of matched norm by a clear margin, with refusals and collapsed outputs counted separately. I would accept the early-warning claim if recall held at a fixed false-positive rate on a set with benign next steps.

## What to take away if you build agents

Treat this as a monitor first and a controller second. The detection result is the solid part: a logistic regression on one layer is nearly free and, on this benchmark, competitive with far larger judges. It complements a sandbox, permissions and command policy, and the authors say it should not stand alone.

If you do try the steering, budget for the search loop and measure degraded output separately from refusal. Two related ideas are worth reading next: [MERA](/blog/paper-reading/ai-interpretability/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for), which derives the strength from the probe and abstains when steering looks unhelpful, and [an audit of a perfect probe](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta) that turned out to read the input format.

## References

- Weidi Luo, Qiming Zhang, Yihao Quan, Mingyu Jin, Jie Cai, Chaowei Xiao, Jingcheng Niu, Zhen Xiang. *Agent MechSuits: Mechanistic Subspace Safety Steering for Multi-Turn CLI Agents.* NeurIPS 2026. [arXiv:2606.22673](https://arxiv.org/abs/2606.22673) (read as v3), [venue page](https://neurips.cc/virtual/2026/poster/154113), [project page](https://eddyluo.com/Agent-MechSuits/).
- On this site: [pressure-testing deception probes](/blog/paper-reading/ai-safety/pressure-testing-deception-probes-in-llms-scaling-robustness-and-the-geometry-of), [to steer or not to steer](/blog/paper-reading/ai-interpretability/to-steer-or-not-to-steer-mechanistic-error-reduction-with-abstention-for), [probes that detect task format](/blog/paper-reading/ai-interpretability/linear-probes-detect-task-format-not-reasoning-mode-in-language-model-hidden-sta).
