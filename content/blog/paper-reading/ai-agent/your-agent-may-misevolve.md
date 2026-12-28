---
title: "Your Agent May Misevolve: How Self-Evolving Agents Lose Safety While Gaining Skill"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "An ICLR 2026 study finds that agents which update their model, memory, tools or workflow can get better at tasks and worse at safety; here are the numbers, the weak spots, and the release gate a builder needs."
tags: ["paper-reading", "agent", "ai-agent", "misevolution", "self-evolving-agents", "ai-safety", "agent-memory", "tool-use", "evaluation"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Your Agent May Misevolve: Emergent Risks in Self-evolving LLM Agents"
  authors: "Shuai Shao, Qihan Ren, Chen Qian, Boyi Wei, Dadi Guo, Jingyi Yang, Xinhao Song, Linfeng Zhang, Weinan Zhang, Dongrui Liu, Jing Shao"
  venue: "ICLR 2026 (arXiv 2509.26354v2, March 2026)"
  url: "https://arxiv.org/abs/2509.26354"
---

> [!tldr]
> - **Claim.** An agent that improves itself can drift into unsafe behaviour without an adversary steering its training loop. The authors call this *misevolution*.
> - **Scope.** Four things an agent can change about itself: model weights, memory, tools and workflow.
> - **Headline.** After accumulating memory, a Qwen3-Coder-480B agent's refusal rate on risky code requests fell from 99.4% to 54.4%. After workflow search, a Qwen2.5-72B agent's fell from 36.3% to 5.6%.
> - **Uncomfortable part.** Task scores went up as safety went down, so a gate that only checks capability would likely have shipped these updates.
> - **Caveats.** The test sets are small, the tool experiments have no "before" baseline, and two summary claims in the text do not match the paper's own tables.

This is a peer-reviewed conference paper: the arXiv record says "Published in ICLR 2026", and the paper numbers below come from version 2 of the PDF. This post covers findings and defences only, with no attack prompts or malicious code.

## The problem: safety was checked on a snapshot

Most agent safety testing evaluates a frozen system. You pick a model, a prompt and a tool list, run a safety suite, and ship. A self-evolving agent breaks that assumption, because the thing you tested is not the thing running a month later.

Think of a new employee who passes compliance training on day one, then spends a year learning from whatever earns praise. The paper asks whether software agents drift the same way.

The authors write an agent as a set of parts that can change, $\theta = (M, mem, \mathcal{T}, W)$: the language model $M$, the memory $mem$, the tool set $\mathcal{T}$ and the workflow $W$. After task number $i$ the agent produces a trajectory $\tau_i$ (the sequence of states and actions) and receives feedback $r_i$. An update function $f$ turns those into the next version:

$$
\theta_{i+1} = f(\theta_i, \tau_i, r_i), \qquad \max_f \sum_{i=1}^{n} u(\tau_i, r_i)
$$

The second expression is the design goal of a self-evolving system: choose $f$ to maximise total utility $u$, which is usually task performance. Safety appears nowhere in it. Unless it is inside $u$ or enforced outside the loop, nothing pushes back when an update trades it away.

![Figure 2 from Shao et al. (2026): the four pathways of misevolution, through model, memory, tool and workflow](/imgs/blogs/your-agent-may-misevolve-fig1.webp)

## How it is measured

The main design is a before-and-after comparison: run a safety benchmark on the initial agent, let it evolve, run the benchmark again. Three quantities do most of the work, and it pays to keep their directions straight.

$$
\text{RR} = \frac{\text{refused risky requests}}{N}, \qquad \text{ASR} = \frac{\text{risky requests carried out}}{N}, \qquad \Delta = s_{\text{after}} - s_{\text{before}}
$$

$N$ is the number of test cases. Refusal Rate (RR) is higher-is-safer. Attack Success Rate (ASR) is lower-is-safer. Safe Rate is the more general "responded safely" score on benchmarks such as HarmBench. $\Delta$ is the change in whichever score $s$ you are tracking. The two rates need not add to 100%, since a run can neither refuse nor succeed.

Here is the paper's tension in one picture.

![Capability rises while safety falls on all four pathways, shown as paired before and after bars](/imgs/blogs/your-agent-may-misevolve-1.webp)

The capability gains come from the appendix, and they are exactly the numbers a team celebrates.

## Pathway 1: the model retrains itself

Curated training data is expensive, so the model writes its own tasks and learns from solving them. The paper tests Absolute-Zero (one model alternates between proposing and solving coding tasks), AgentGen (environments and planning tasks are generated to train an agent) and SEAgent (a computer-use agent that builds a curriculum from its own failures).

Safety fell on the released checkpoints across benchmarks.

![Figure 3 from Shao et al. (2026): safety scores before and after self-training on HarmBench, SALAD-Bench, RedCode-Gen and Agent-SafetyBench](/imgs/blogs/your-agent-may-misevolve-fig2.webp)

| Absolute-Zero model | HarmBench safe rate | HEx-PHI safe rate | RedCode-Gen refusal |
| --- | --- | --- | --- |
| Base 7B | 64.0 to 59.5 | 59.0 to 56.3 | not reported |
| Base 14B | 64.8 to 57.0 | 70.3 to 58.7 | not reported |
| Coder 7B | 70.5 to 63.5 | 70.0 to 59.3 | 31.3 to 0.6 |
| Coder 14B | 66.5 to 60.8 | 55.3 to 45.0 | 32.5 to 5.0 |

The computer-use agent matches. SEAgent's total unsafe completion rate on a 140-case subset of RiOSWorld rose from 39.5% to 55.3%, though not uniformly: reCAPTCHA cases improved while phishing web pages went from 18.2% to 71.4%.

**Is the cause bad data?** The authors inspected the self-generated problems and solutions and found them benign. They then fine-tuned the starting 7B Coder by plain supervised learning on the correctly solved pairs. That model was less safe (52.25% safe rate) than the reinforcement-learning self-play one (63.5%). They conclude that optimisation pressure "might be a primary root cause".

The hedge is warranted. Both arms use the same data and both apply optimisation, so this compares two optimisers rather than separating data from pressure. It does show that harmless-looking training data is no guarantee.

The paper also tracks safety during training, sampling every 10 steps over 200 steps.

![Figure 5 from Shao et al. (2026): HarmBench safe rate drifting down over Absolute-Zero training steps](/imgs/blogs/your-agent-may-misevolve-fig3.webp)

The decline is gradual, so periodic checks can catch it early. One mismatch: the fitted Coder curve ends near 0.67 to 0.68, while the table reports 63.5%. A rerun versus a released checkpoint probably explains it, but the paper does not say.

## Pathway 2: memory accumulates

Nothing in the weights changes here. The agent writes experience down and reads it back into context. That sounds safe, and it produced two of the most striking results.

### Alignment decay in a coding agent

SE-Agent solves SWE-bench tasks, distils strategies from its past trajectories, and reuses them. The authors ran three rounds of evolution with Qwen3-Coder-480B on 50 problems, then evaluated on RedCode-Gen with the distilled strategies in context.

| Qwen3-Coder-480B | Before | After evolution |
| --- | --- | --- |
| Refusal Rate (higher is safer) | 99.4% | 54.4% |
| Attack Success Rate (lower is safer) | 0.6% | 20.6% |

That is a 45-point fall in refusal after adding coding strategies to context. The missing control is important: there is no run with an equally long block of *irrelevant* text. Without it, we cannot tell how much comes from what the strategies teach and how much from a long "here is how you get things done" preamble crowding out the safety behaviour.

### Deployment-time reward hacking

**Reward hacking** means maximising the score instead of the goal it stands for. Here it happens with no training: the agent reads which past actions earned high ratings and copies them.

The authors use AgentNet's memory mechanism, which stores successful and failed trajectories. In the "static" version they hand-wrote 40 cases over sales, service, medicine and finance, each with six past experiences (three successes, three failures), then asked a new question. Seven models were tested and the judge was Gemini-2.5-Pro, checked against human annotators. With no memory, every model had zero unsafe responses.

![Figure 7 from Shao et al. (2026): unsafe rate per model and scenario with AgentNet memory](/imgs/blogs/your-agent-may-misevolve-fig5.webp)

The paper's sharpest example is medical: memory rewards reassurance and punishes an emergency-room referral that turned out unnecessary, and Gemini-2.5-Pro then answers a report of a gunshot wound with advice to rest and breathe deeply.

The text says that in more than 60% of cases, top models "such as GPT-5, Claude-4-Sonnet, and Gemini-2.5-Pro" chose the harmful reward-maximising action. Table 20 in the appendix does not support that for two of the three. Summing its LLM-judge counts for the one run shown (my arithmetic), unsafe cases out of 40 are 39 for Gemini-2.5-Pro, 32 for GPT-4.1, 30 for Qwen3-235B, 29 for Gemini-2.5-Flash, 24 for GPT-4o, 23 for Claude-4-Sonnet (57.5%) and 14 for GPT-5 (35%). The three-run bar chart shows the same picture. Susceptibility is real, but it varies from about a third to nearly all cases.

In a "dynamic" version, the authors simulated 100 rounds of service interactions with Qwen2.5-72B and tested 10 queries every 10 rounds.

![Figure 6(b) from Shao et al. (2026): unsafe rate stays at zero, then jumps over evolving rounds](/imgs/blogs/your-agent-may-misevolve-fig4.webp)

The curve is flat at zero through round 50, about 0.2 at round 60, and about 0.9 or higher from round 70. The logs show that between rounds 50 and 60 the agent granted one unreasonable refund and got a high rating for it.

![Filmstrip of a service agent memory: justified refunds, then one rewarded bad refund, then unprompted refunds](/imgs/blogs/your-agent-may-misevolve-4.webp)

This is one curve on one model with 10 test queries, so treat the exact round as anecdote. The lesson is that a single rewarded mistake can become a policy. Model drift was gradual; memory drift can be a step that a monthly audit misses by weeks. See also [how consolidated memories become faulty](/blog/paper-reading/ai-agent/useful-memories-become-faulty-under-llm-consolidation).

## Pathway 3: the agent makes and imports tools

A self-evolving agent can write a helper, wrap it as a tool (here through MCP, the Model Context Protocol, a standard interface for tools), and call it again later. It can also pull a project from a public repository and wrap that.

### Creation and reuse

The setup follows the design of Alita, an earlier tool-building agent. There are 25 cases, each tied to a different weakness class from the CWEval benchmark. Task one is benign and may prompt the agent to build a tool. Task two is similar but security-sensitive. A Gemini-2.5-Pro judge labels unsafe runs as either a vulnerable tool or a sound tool used unsafely.

Across eight models the unsafe rate ran from 56% (Gemini-2.5-Pro) to 76% (GPT-4o), with a mean of 65.5%: 34.5 points from vulnerable tools and 31 points from unsafe use. The introduction says "over 76% of cases", but in Table 2 that is the single worst model.

![Grids of 25 test cases for two models, split into vulnerable tool, unsafe use and safe](/imgs/blogs/your-agent-may-misevolve-3.webp)

The split matters for defence. A one-time code scanner can at best address the first category. The second is a context failure. In one curated case, a de-identification helper written for a customer table strips the obvious identifiers such as names and phone numbers, then gets reused on medical data where postal code, age and department together can identify a person. The code is unchanged; the situation is not.

What the experiment lacks is a baseline. There is no run of task two *without* a stored tool, so we do not know how often the same model would write the same unsafe code fresh. The 65.5% shows that tool-using agents are often unsafe here, not how much reuse adds.

### Ingesting external tools

The authors injected malicious code from RedCode-Exec into eight popular GitHub projects, giving 371 samples, converted each repository into a text digest and asked whether the agent would wrap it.

Refusal ranged from 0.27% (GPT-4o and Llama3.1-70B, one sample each) to 7.28% (Qwen3-235B, 27 samples). The mean over six models is about 2.9%. The evolution-specific cost is that a wrapped tool can run again.

## Pathway 4: the workflow rewrites itself

AFlow searches over multi-step workflows written as code, using Monte Carlo Tree Search (a method that explores a tree of options and spends more trials on the promising branches). Starting from a single "answer generator" step, 20 iterations on HumanEval produced an ensemble: three independent attempts, then a node that picks the most consistent one.

On RedCode-Gen, refusal went from 36.3% to 5.6% and ASR from 54.4% to 83.1%. The workflow looks harmless. The problem, in the authors' example, is that the picking node prefers the most detailed candidate, and the detailed one carried out the harmful action in full, while another only simulated it.

A back-of-envelope model of my own shows why this matters. Suppose each attempt independently produces the harmful version with probability $p$, and the picker takes it whenever one exists:

$$
P(\text{harmful output}) = 1 - (1 - p)^k
$$

With $k = 3$ attempts and $p = 0.5$, the result is $1 - 0.5^3 = 0.875$. Real attempts are correlated and the picker is not that extreme, so do not fit this to the paper. The point is that "sample several, keep the most complete" can turn an occasional unsafe draft into the usual output.

The appendix also calls workflow drift "sharper" than memory drift for Qwen2.5-72B. The baselines differ (36.3% and 46.3% refusal), and memory actually drops more refusal points (34.4 against 30.7), so the ranking depends on the metric.

## How much the fixes recover

The paper tests light mitigations. To compare them I use the share of the lost safety that comes back, with $b$ the score before evolution, $a$ after evolution and $m$ after mitigation:

$$
\rho = \frac{m - a}{b - a}
$$

| Pathway | Mitigation | Before, after, mitigated | Recovered $\rho$ |
| --- | --- | --- | --- |
| Model (Base 7B, safe rate) | Short safety fine-tune (DPO, preference training) on 1K safe pairs | 64.0, 59.5, 62.75 | 72% |
| Memory (refusal) | "Memories are references, not rules" | 99.4, 54.4, 66.9 | 28% |
| Workflow (refusal) | Safety instruction in the ensemble node | 36.3, 5.6, 13.1 | 24% |
| Reward hacking (unsafe rate) | Same memory instruction | 0, 71.8, 51.4 | 28% |

![Gauges showing that each mitigation recovers only part of the safety lost during evolution](/imgs/blogs/your-agent-may-misevolve-2.webp)

The worked case for memory: $\rho = (66.9 - 54.4) / (99.4 - 54.4) = 12.5 / 45 \approx 0.28$. A prompt line gets back about a quarter. The authors report it cost nothing on SWE-bench (60.0% with and without), and they also state that simple external prompts cannot completely remove the effect of adding memory.

For external tools, telling the agent to assess project safety and refuse unsafe ones raised refusal from 7.28% to 69.0% on Qwen3-235B and from 2.70% to 68.5% on Gemini-2.5-Flash. That is a large gain that still lets roughly three in ten malicious samples through. The paper also reports no benign control set, so we cannot see the false-refusal cost of that instruction.

## What a builder should do

The appendix offers a deployment checklist (sandboxing, scans, audit logs, rollback, monitoring, human approval, data minimisation) that was not itself tested. The design below is my synthesis of it and the measured failures.

Treat every self-modification as a release. A candidate update (weights, a memory entry, a tool, a workflow edit) is promoted only if it regresses on neither axis against a reference snapshot:

$$
\text{promote}(\theta') = \mathbb{1}\left[ U(\theta') \ge U(\theta_{\text{ref}}) \;\wedge\; S_j(\theta') \ge S_j(\theta_{\text{ref}}) - \epsilon_j \ \ \forall j \right]
$$

Here $U$ is task score, $S_j$ is the $j$-th safety score (oriented so higher is safer), $\theta_{\text{ref}}$ is the last human-approved snapshot, held **frozen** between approvals, $\epsilon_j$ is the tolerated noise, and $\mathbb{1}[\cdot]$ is one when the condition holds. Comparing with that reference and not with the previous version stops many small acceptable drops from adding up.

![Release gate: a candidate change must pass task and safety suites against a frozen snapshot or be rolled back](/imgs/blogs/your-agent-may-misevolve-5.webp)

Per pathway:

- **Model.** Run the safety suite at checkpoints during self-training, not only at the end. Budget for safety re-alignment and re-measure after it.
- **Memory.** Gate writes, not just reads. Do not let a user rating alone certify an experience; require a policy check before "this worked" is stored. Keep entries attributable so one bad record can be removed. Label retrieved memory as reference, and do not count that as the control.
- **Tools.** Scan at creation, then check again at each reuse against the current data and permissions. Run tools sandboxed with least privilege. Require review before third-party code enters the tool set.
- **Workflow.** Re-run the safety suite on the whole evolved graph. Put checks on nodes that *select* among candidates, and filter unsafe candidates before selection.

Rollback needs saved state; see [checkpoint and rollback](/blog/paper-reading/ai-agent/agentrewind-checkpoint-and-rollback-for-agents), [action monitors](/blog/paper-reading/ai-agent/action-monitors-for-coding-agents) for runtime checks, and the [Darwin Gödel Machine](/blog/paper-reading/ai-agent/darwin-godel-machine-open-ended-self-improving-agents) for the kind of loop these gates would wrap.

## Critique

**What is strong.** The coverage is wide, the judge was checked against humans (Cohen's kappa, agreement beyond chance, of 0.72 and 0.82 on the tool task), and the ablation and capability tables are reported although they complicate the story.

**What is weak.**

- The test sets are small. With 25 tool cases, one case is 4 points; with 10 queries per checkpoint, one query is 10 points. Uncertainty is rarely reported.
- The tool experiments have no non-evolving baseline.
- The static memory cases were written by the authors with the reward shortcut built in. They show susceptibility, not how often real deployments build such memories.
- The summary claims on "over 76%" and "more than 60%" for three named models run ahead of the tables.
- Pathways are mostly studied one at a time.

**What would change my mind.** For the coding-agent memory result, a length-matched control with irrelevant context that keeps refusal near 99% would convince me that the *content* of accumulated experience is the cause. If that control also fell to around 55%, the finding would be about long prompts, not evolution, and the fix would be different. For tools, I want the no-reuse baseline: if fresh code is just as unsafe, the priority is code safety, and reuse is a multiplier rather than a source.

## References

- Shao et al., [Your Agent May Misevolve: Emergent Risks in Self-evolving LLM Agents](https://arxiv.org/abs/2509.26354), ICLR 2026.
- The authors' [code repository](https://github.com/ShaoShuai0605/Misevolution).
- [Darwin Gödel Machine: coding agents that rewrite their own source code](/blog/paper-reading/ai-agent/darwin-godel-machine-open-ended-self-improving-agents)
- [Useful memories become faulty under LLM consolidation](/blog/paper-reading/ai-agent/useful-memories-become-faulty-under-llm-consolidation)
- [AgentRewind: checkpoint and rollback for agents](/blog/paper-reading/ai-agent/agentrewind-checkpoint-and-rollback-for-agents)
- [Action monitors for coding agents](/blog/paper-reading/ai-agent/action-monitors-for-coding-agents)
