---
title: "HarnessX: Evolving the Agent Harness From Its Own Traces"
date: "2026-12-28"
description: "How HarnessX types the agent harness into swappable processors, evolves it with a gated multi-agent loop, and what its reported gains do and do not show."
tags: ["paper-reading", "agent", "harness-engineering", "harnessx", "self-improving-agents", "grpo", "reinforcement-learning", "llm-evaluation"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "HarnessX: A Composable, Adaptive, and Evolvable Agent Harness Foundry"
  authors: "Tingyang Chen, Shuo Lu, Kang Zhao et al. (Darwin Agent Team)"
  venue: "arXiv 2026 (v3, 23 July 2026); no peer-reviewed venue listed"
  url: "https://arxiv.org/abs/2606.14249"
---

> [!tldr]
> - **Claim.** Treat the harness (prompts, tools, memory, control flow) as a typed object, let a meta-agent edit it from execution traces, and agents improve without a bigger model.
> - **Headline.** An average of +14.5 percentage points over 15 model and benchmark pairs, up to +44.0.
> - **Most useful result.** On GAIA with GPT-5.4, one shared harness ends at 49.5% after starting at 73.8%. Forking harness variants ends at 87.4%.
> - **Where it is weak.** Every gain is measured on the same tasks used to evolve the harness, mostly at the best round. The paper says so itself.

This reading is based on arXiv version 3 of the paper. The arXiv listing shows no journal or conference, and the PDF's byline is "Darwin Agent Team" with 14 named contributors. It states no institutional affiliation, so none is given here.

## 1. The problem: harnesses are hand-built and then frozen

An agent is a model plus everything wrapped around it. The wrapper decides what the model reads each step, which tools it can call, what it remembers, and when it gets cut off. The paper calls this the **harness** and names three complaints about how we build it. Harnesses are written by hand and stay static. Prompt templates, tool wrappers, retry policies and memory live in tangled code paths, so changing one silently breaks another. And the trajectories produced while tuning a harness are thrown away instead of training the model.

HarnessX answers each with one layer: a typed composition system, an evolution engine called AEGIS, and a co-training loop that feeds the same traces to the model. It sits close to [Darwin Gödel Machine](/blog/paper-reading/ai-agent/darwin-godel-machine-open-ended-self-improving-agents) and [HyperAgents](/blog/paper-reading/ai-agent/hyperagents-self-referential-self-improvement), but edits a structured configuration with explicit slots.

## 2. Composition: processors in typed slots

**The problem.** If behaviour is spread across a run loop, an automated editor has no safe unit to change.

**The analogy.** A rack of guitar pedals. Each pedal takes an audio signal and returns an audio signal, so we can add, remove or swap one without rewiring the others.

**The mechanism.** A harness is a pair $\mathcal{H} = (M, C)$. $M$ says which model plays which role (main, judge, evaluator) and the fallbacks. $C = (P, S)$ says how the agent behaves: $P$ maps each of eight lifecycle **hooks** to an ordered list of **processors**, and $S$ holds shared singletons such as the tool registry, tracer, workspace and sandbox.

A processor takes one event and yields zero or more events of the same type:

$$
\text{process}: e_h \mapsto (e'_h)^{*}, \qquad h \in \text{Hooks}
$$

Here $e_h$ is an event at hook $h$ and the star means "any number of". That allows exactly five outcomes: pass it through, change it, split it into several, swallow it, or raise and halt the loop. Because input and output types match, processors chain by simple sequencing.

![Eight lifecycle hooks in order, each with the field a processor may modify, and one processor swapped within its singleton group](/imgs/blogs/harnessx-composable-evolvable-agent-harness-1.webp)

Each hook also has a write permission. `before_model` may edit the last user content and append one user message. `before_tool` may edit tool input and an approval flag. `step_end` and `task_end` are read-only, and the run loop raises on a violation.

Three class-level fields govern composition. `_singleton_group` allows at most one processor per group, so a new context compactor replaces the old one instead of stacking on it. `_order` hints at position within a hook, and `_after` declares soft dependencies. A candidate edit is then a small, checkable operation.

The paper organises behaviour into nine dimensions: model selection, context assembly, memory, tools, execution environment, evaluation and reward, control and safety, observability, and the training bridge. Context assembly and tools are reported as the most frequent edit targets.

**Where it stops.** The paper is explicit that types guarantee well-formed pipelines, not safe behaviour. A processor can type-check and still wreck an unrelated task through shared context.

## 3. AEGIS: harness editing framed as reinforcement learning

The authors treat harness evolution as a Markov decision process over symbolic artifacts, and call the correspondence the **operational mirror**. The state at round $t$ is the current harness plus all traces so far, $s_t = (\mathcal{H}_t, \mathcal{T}_t)$. The action is a typed code edit $a_t$. Feedback is the traces and verifier scores $r_t$. The update is a gate:

$$
\mathcal{H}_{t+1} = \begin{cases} \tilde{\mathcal{H}}_t = a_t(\mathcal{H}_t) & \text{if the gate accepts} \\ \mathcal{H}_t & \text{otherwise} \end{cases}
$$

$\tilde{\mathcal{H}}_t$ is the candidate. The model $M$ stays fixed throughout.

The mirror's value is that known reinforcement learning failures become design requirements. **Reward hacking**: the editor can write answers into prompts or exploit the verifier's format. **Catastrophic forgetting**: fixing pattern A breaks pattern B. **Under-exploration**: cheap prompt tweaks keep passing, so nobody tries a new tool. The paper itself calls the mirror a design checklist, not a theory with convergence guarantees.

![The AEGIS loop from Chen et al.: harness composition on the left, runtime execution producing traces, then Digester, Planner, Evolver and Critic ahead of a ship or reject decision](/imgs/blogs/harnessx-composable-evolvable-agent-harness-fig1.webp)

One meta-agent (Claude Opus 4.6 in the experiments) runs four stages:

| Stage | What it produces | Failure it targets |
| --- | --- | --- |
| Digester | Per-task summaries with outcome, failure category, evidence | Context overflow |
| Planner | A landscape of failures, tried edits and untried edit types | Under-exploration |
| Evolver | Candidate harnesses, each with a change manifest and smoke test | Broken code |
| Critic plus gate | A ranking, then deterministic accept or reject | Reward hacking, forgetting |

The Digester matters for scale: one GAIA round (103 tasks) produces about 10M tokens of raw trace, which it reduces to about 10K tokens of summaries.

The **change manifest** is the idea worth stealing. Each candidate must declare the files it changes, the tasks it expects to unlock, the tasks at risk, and a trace signature that proves it fired. Every edit becomes a prediction that the next round can falsify.

The appendix walks through one. In round 10 on GAIA with Sonnet 4.6, every Wikipedia fetch was returning zero characters. The Evolver wrote a `WikiTextFetch` tool against the MediaWiki API, showed a 10,529-character response as capability evidence, and predicted seven task improvements. The pass rate moved from 74.8% to 79.6%, five tasks flipped to pass, and the paper reports a hit rate of 5 of 7, or 0.71.

A round can stop early when there is nothing actionable. The main runs allow up to 15 rounds and stop after 3 consecutive rounds with no shipped edit.

## 4. The gate, pass@2, and what slips through

The gate's central rule is the **seesaw constraint**: a candidate must not regress any previously solved task. "Solved" is defined by pass@2, meaning each task gets two attempts and counts if either succeeds. With $n$ attempts and $c_i$ successes on task $i$ over dataset $D$, the paper's estimator is

$$
\text{Pass@}k = \frac{1}{|D|} \sum_{i=1}^{|D|} \left(1 - \binom{n - c_i}{k} \Big/ \binom{n}{k}\right)
$$

For independent attempts with success probability $p$, pass@2 comes out to

$$
\Pr[\text{solved}] = 1 - (1 - p)^2
$$

![Pass@2 probability plotted against single-attempt success, showing that a fall from 0.9 to 0.6 moves pass@2 only from 0.99 to 0.84](/imgs/blogs/harnessx-composable-evolvable-agent-harness-2.webp)

This curve is my arithmetic, not a figure in the paper, but it explains their main failure. An edit that drops a task from $p = 0.9$ to $p = 0.6$ lowers its chance of registering as solved only from 0.99 to 0.84. Most of the time the gate sees nothing. Stack several such edits and the damage surfaces late.

That is what happened on the τ³-Bench Telecom domain with Sonnet 4.6. Five rounds in a row (R2 to R6) each appended a reminder rule. The Critic noticed that all five prior ships sat in the same prompt and processor bucket, and approved anyway. The sixth reminder, at R7, took compliance from 94.7% to 80.7%, a 14.0 point fall. The loop recovered by R9.

**Three descriptions of the gate that do not quite agree.** Sections 4.3 and 7.6 say the deterministic gate rejects any edit that regresses even one previously solved task. Table 8 lists a "noise threshold" that ignores a single-round pass-count change of ±5%. And a panel of Figure 6 says the gates check replay, novelty and structure rather than pass rate, so a compliant ship can still regress. The Planner prompt in the appendix also reads a regression list built from the previous round's ship. I cannot reconcile these from the text. Before copying the design, read the released code, if it covers this, to learn whether a candidate is evaluated on the task set before or after it ships.

## 5. Variant isolation

**The problem.** On a mixed task set, two clusters can want opposite behaviour. A single harness must reject a useful edit or accept collateral damage.

**The mechanism.** Keep up to $K$ harness variants. Route each task to the variant with the highest estimated success rate on that task's cluster in prior rounds. If an edit helps some tasks and hurts none, apply it. If it helps some and hurts others, fork a new variant, retiring the weakest when the pool is full. The seesaw test is then scoped to the tasks routed to that variant.

![Three panels: a single harness where one edit helps one task cluster and breaks another, a forked variant, and per-task routing to the better variant, with GAIA results underneath](/imgs/blogs/harnessx-composable-evolvable-agent-harness-5.webp)

The ablation on GAIA with GPT-5.4 over 15 rounds is the clearest result in the paper:

| Strategy | Final | Peak | Final minus peak | Tokens |
| --- | --- | --- | --- | --- |
| Single global harness | 49.5% | 73.8% (R4) | -24.3 | 143.7M |
| Variant ensemble | 87.4% | 87.4% (R14) | 0.0 | 107.8M |

The starting point was 73.8% too, so the global harness never got above where it began, and then lost 24.3 points. That is far outside the per-round 95% interval of about ±8.5 points at $n = 103$. The ensemble finishes 13.6 points above the start using 25% fewer tokens (35.9M less).

The catch is what "cluster" and "prior success rate" mean on a new task. The paper says tasks outside the evolution set go to the variant with the best overall success rate, so the per-task routing that produced 87.4% is not what a fresh query gets.

## 6. Co-evolution: training the model on the same traces

A frozen small model eventually hits what the paper calls a scaffolding ceiling: the harness offers the right tools and context, and the model cannot use them. So HarnessX also updates the model with Group Relative Policy Optimization (GRPO), from the same replay buffer that AEGIS reads.

The twist is the grouping. All trajectories of task $x$ form one group $\mathcal{G}_x$, whichever harness version $\mathcal{H}_k$ or model checkpoint $\mathcal{M}_k$ produced them. Trajectory $\tau_i$ with verifier reward $r_i$ gets an advantage

$$
\hat{A}(\tau_i) = \frac{r_i - \mu(\mathcal{G}_x)}{\sigma(\mathcal{G}_x) + \epsilon}
$$

where $\mu$ and $\sigma$ are the group's reward mean and standard deviation and $\epsilon$ avoids dividing by zero.

![A worked group of three trajectories with rewards 1.0, 0.2 and 0.8 giving advantages of plus 0.98, minus 1.37 and plus 0.39, next to an all-pass group with zero advantage](/imgs/blogs/harnessx-composable-evolvable-agent-harness-4.webp)

Take rewards 1.0, 0.2 and 0.8 from three harness versions. The mean is 0.667 and the population standard deviation is 0.340, giving advantages of +0.98, -1.37 and +0.39 (ignoring $\epsilon$). If all three had passed, every advantage would be zero. Gradient signal exists only where strategies differ in outcome, and new harness versions are what create those differences.

The model maximises a clipped objective with a KL anchor:

$$
J(\theta) = \mathbb{E}\Big[\min\big(\rho_i \hat{A}_i,\; \text{clip}(\rho_i, 1-\epsilon_c, 1+\epsilon_c)\,\hat{A}_i\big)\Big] - \beta\, D_{\text{KL}}(\pi_\theta \,\Vert\, \pi_{\text{ref}})
$$

$\rho_i = \pi_\theta(\tau_i \mid x) / \pi_{\theta_{\text{old}}}(\tau_i \mid x)$ is the importance ratio, $\epsilon_c$ the clip range, and $\beta$ the weight on divergence from the starting model. Since the buffer mixes checkpoints, $\pi_{\theta_{\text{old}}}$ is computed once when a trajectory is inserted and cached. Each trajectory is replayed under the prompt and tool schema of the harness that produced it, so incompatible versions can share a group. In the experiments $\epsilon_c = 0.2$ and $\beta = 0$, so the KL anchor is off. Training uses learning rate $10^{-6}$, 5 steps per round, on 8 H100 GPUs.

![Co-evolution against harness-only evolution on GAIA and WebShop from Chen et al., with the two curves coinciding early and separating after joint training takes effect](/imgs/blogs/harnessx-composable-evolvable-agent-harness-fig3.webp)

With Qwen3.5-9B as task agent, peak pass rate rises from 37.4% to 41.7% on GAIA and from 49.0% to 54.0% on WebShop, gains of 4.3 and 5.0 points. At the final round the gaps are 3.4 and 4.0 points. No additional rollouts are needed, only the cached forward pass and gradient steps. There is no training-only baseline, though, so we cannot tell how much of the gain needs the evolving harness.

## 7. Results

Five benchmarks, three task-agent families (Claude Sonnet 4.6, GPT-5.4, Qwen3.5-9B), pass@2 throughout.

![Grouped bars of the gain in percentage points for fifteen model and benchmark configurations](/imgs/blogs/harnessx-composable-evolvable-agent-harness-3.webp)

| Benchmark (tasks) | Sonnet 4.6 | GPT-5.4 | Qwen3.5-9B |
| --- | --- | --- | --- |
| ALFWorld (134) | 83.6 to 94.8 | 76.9 to 97.8 | 53.0 to 97.0 |
| WebShop (100) | 60.0 to 76.0 | 55.0 to 73.0 | 36.0 to 49.0 |
| GAIA (103) | 73.8 to 83.5 | 73.8 to 73.8 | 20.3 to 37.4 |
| SWE-bench Verified (55) | 76.4 to 87.3 | 45.5 to 63.6 | 23.6 to 41.8 |
| τ³-Bench (3 domains) | 89.6 to 95.0 | 76.2 to 90.7 | 93.5 to 94.6 |

The baseline is a "competent composed harness" with benchmark-specific tools and prompts, not a bare loop. The 15 differences average 14.5 points, matching the paper.

The paper highlights inverse scaling: Qwen3.5-9B gains 44.0 points on ALFWorld against 11.2 for Sonnet 4.6. It holds on ALFWorld and GAIA but is not universal. On WebShop the small model gains least (13.0), and on τ³-Bench it has the highest baseline of the three.

The evaluator ablation is refreshingly honest. Replacing the four stages with a single Claude Code SDK agent, both under variant isolation, gives 86.4% against 87.4%, within one standard error (about 3.3 points). The single agent uses 123.1M tokens against 107.8M. The paper concludes that the four stages buy efficiency and auditability, not accuracy, at this meta-agent capability.

Cost matters too. Meta-agent budgets run 100M to 175M tokens per benchmark. Per-task inference falls about 25% on GAIA and rises about 60% on ALFWorld.

## 8. Critique

**What is strong.** The typed edit surface plus manifest is a practical engineering pattern. The paper reports its own failures in detail: a collapsing global run, a 14 point regression, a reward hack where a new GAIA tool let some tasks pass by exploiting the verifier's format, and an ablation that undercuts its own pipeline.

**No held-out tasks.** Gains are measured on the set that drove the edits, and Table 4 reports the best round. A loop that reads failures on 55 SWE-bench tasks and edits until they pass is fitting to those tasks. On that benchmark one task is worth 1.8 points, and GPT-5.4 falls from its 63.6% peak at R3 to 50.9% by R5.

**Peak selection is visible in their own plot.** The annotations on the trajectory figure, whose numbers match the GAIA run with Sonnet 4.6, say rounds 1 to 9 fixed and broke tasks for a net durable gain of about zero. They also say an identical-config replay at R12 fell to about 81, so the R11 peak (83.5 in Table 4) is inflated by noise.

![Per-round pass@2 on GAIA from Chen et al., with annotations about noise-inflated peaks, fix-one-break-one rounds and the late tool-level fix](/imgs/blogs/harnessx-composable-evolvable-agent-harness-fig2.webp)

**Missing controls.** Table 8 lists 3 seeds per cell, but the headline tables give no spread. There is no baseline that spends the same 100M+ tokens on a simpler search, such as prompt-only optimisation. There is also no typed versus untyped comparison, so the claim that composition enables stable evolution rests on argument more than measurement.

**What would change my mind.** Evolve on half of each benchmark, freeze the harness and routing rule, and score the other half at the final round. If the average gain stays near +10 points across seeds, the harness is learning behaviour rather than tasks, and I would read the headline very differently.

## 9. What to take from it

Use the manifest idea now: make every harness change state which tasks it should fix, which it might break, and what trace evidence shows it ran. Gate on more samples than pass@2 if you care about reliability, since two attempts hide large drops in per-attempt success. Fork variants when clusters want opposite behaviour, and budget for a router that works on unseen inputs. Keep a held-out set that the editing agent never reads.

## References

1. Chen, Lu, Zhao et al., [HarnessX: A Composable, Adaptive, and Evolvable Agent Harness Foundry](https://arxiv.org/abs/2606.14249), arXiv:2606.14249v3, 2026.
2. [Project homepage](https://darwin-agent.github.io/HarnessX/), as given in the paper.
3. [Darwin Gödel Machine: open-ended self-improving agents](/blog/paper-reading/ai-agent/darwin-godel-machine-open-ended-self-improving-agents).
4. [Agentic Context Engineering: evolving playbooks](/blog/paper-reading/ai-agent/agentic-context-engineering-evolving-playbooks).
5. [Evolving agent teams](/blog/paper-reading/ai-agent/evolving-agent-teams).
