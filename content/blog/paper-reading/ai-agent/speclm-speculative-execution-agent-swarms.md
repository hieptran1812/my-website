---
title: "SpecLM: Letting Agent Swarms Build on Each Other's Unfinished Drafts"
publishDate: "2026-12-28"
date: "2026-12-28"
description: "A close reading of SpecLM, which lets one coding agent start on another's unfinished draft and merges later changes as diffs instead of rolling back, with a check of what the numbers support."
tags: ["paper-reading", "agent", "ai-agent", "multi-agent", "speculative-execution", "swarm", "speclm", "coding-agent", "llm"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
image: ""
excerpt: "Extra agents sit idle when every task waits for its input to be final. SpecLM starts them on drafts, then patches their work when the draft changes."
paper:
  title: "Breaking the Dependency Wall: Scaling Agent Swarms via Speculative Execution"
  authors: "Yuzhen Mao, Jerry Gu, Justin Oh, Kyle Tianshi, Genghan Zhang, Qizheng Zhang, Azalia Mirhoseini, Christos Kozyrakis (Stanford University, NVIDIA)"
  venue: "arXiv preprint 2612.30721v1 (4 November 2026), not peer reviewed"
  url: "https://arxiv.org/abs/2612.30721"
---

> [!tldr]
> - **Claim:** agent swarms stop getting faster mainly because a downstream agent waits for an upstream agent to finish. SpecLM lets it start on the unfinished draft.
> - **Mechanism:** a producer publishes usable drafts, an idle consumer decides whether to build on one, and later versions arrive as diffs that the consumer merges into its own files.
> - **Headline result:** with four Claude Code agents, speedups over one agent are 2.34×, 1.75× and 2.50× on science, coding and Lean proof tasks.
> - **Most useful result:** replacing the merge with a rollback makes speculation worse than not speculating at all (121 minutes against 92).
> - **Catch:** a four-agent team costs about 1.5 to 1.7 times more per task than one agent, latency is averaged over workers, and the benchmarks are small (11, 10 and 6 tasks).

This is an arXiv preprint. It has not been peer reviewed.

## The problem: more agents, same finish time

An **agent swarm** here means several language-model agents working on one task with no fixed roles. The split into subtasks, and which subtask depends on which, is decided while the task runs. In a centralized swarm, one orchestrator agent hands out work and relays results. A decentralized swarm replaces it with a shared board that everyone reads and writes, which is the design of DeLM (an earlier system from some of the same authors) and CORAL.

Removing the orchestrator cuts coordination overhead, but the paper argues this is not enough. On Terminal-Bench Science, going from two to eight agents raises DeLM's speedup only from 1.60× to 1.68×, and CORAL's from 1.27× to 1.32×.

The reason is an old one from parallel computing. Draw the task as a directed acyclic graph (DAG), where each node is a subtask and an edge means "this one builds on that one". Let $W$ be the total work, $L$ the length of the longest dependent chain (the **critical path**), and $n$ the number of agents. Brent's bound says the finish time $T_n$ cannot beat

$$T_n \ge \max\left(\frac{W}{n},\; L\right)$$

Adding agents shrinks $W/n$. Once it falls below $L$, the chain decides the finish time and new agents have nothing ready to do. The authors call this the **dependency wall**.

The only way past the wall is to shorten the chain: start on an input before it is final, and fix things up if it changes. That is speculation, as used in processors and file systems. An agent does not even need to predict the producer's output, because the half-written file is there to read.

![Figure 3 of the paper: four agents without speculation (top) wait for the final result r, while SpecLM agents start on a draft and finish earlier](/imgs/blogs/speclm-speculative-execution-agent-swarms-fig1.webp)

*Figure 3 from Mao et al. (2026). Without speculation, A2 and A3 finish their own tasks and then wait. With it, they build on the draft, then revise (R) and validate (V) when the final version lands.*

## Why starting early can pay off

The paper writes the chain as subtasks $s_1 \to s_2 \to \cdots \to s_k$. For each $s_i$, measured from its own start:

- $d_i$ is when its result first becomes usable by the next subtask (the draft).
- $f_i$ is when it is declared done, with $f_i \ge d_i$.
- $c_i$ is the time the next agent spends revising when later versions arrive.
- $V$ is the extra verification that speculation adds.

If every consumer waits, the chain takes

$$L_{\text{wait}} = \sum_{i=1}^{k} f_i$$

If every consumer starts from the first usable draft, and each consumer's own work lasts longer than what remains of its producer's, it takes about

$$L_{\text{spec}} = \sum_{i=1}^{k-1} (d_i + c_i) + f_k + V$$

Subtracting the two gives the form I find easiest to reason with (my rearrangement, not the paper's):

$$L_{\text{wait}} - L_{\text{spec}} = \sum_{i=1}^{k-1} \big(f_i - d_i - c_i\big) - V$$

Each link in the chain contributes the gap between "usable" and "done", minus the price of cleaning up. Take three subtasks with illustrative numbers: $f = (40, 40, 30)$ minutes, drafts at $d_1 = d_2 = 10$, revisions $c_1 = c_2 = 3$, and $V = 5$. Waiting takes $110$ minutes. Speculating takes $13 + 13 + 30 + 5 = 61$. Each link saves $27$ minutes, and verification gives back $5$.

![Timeline of a three-step chain: waiting for final results takes 110 minutes, building on drafts takes 61](/imgs/blogs/speclm-speculative-execution-agent-swarms-1.webp)

The formula also shows the failure mode. If a change in the draft forces the consumer to throw away everything since $d_i$ and redo it, then $c_i$ is roughly $f_i - d_i$, every term in the sum becomes zero, and the best case is $-V$: slightly worse than waiting. So speculation needs two things, a good choice of when to start and a cheap way to correct. SpecLM has one mechanism for each.

## Technique 1: draft-based speculation

**The problem.** Start too early and you build on text that is about to be rewritten. Start too late and you have waited for nothing. Neither agent knows enough alone: only the producer knows how stable its work is, and only the consumer knows which part it needs.

**The mechanism.** SpecLM splits the decision in two.

The producer decides what to expose. It does not stream every edit. It publishes its files when they reach a state a peer can build on. The paper's examples are an interface that others will call, a lemma statement whose proof is still in progress, and a provisional fit of a physical model. Publishing does not block the producer.

The consumer decides whether to use it. When it finishes a subtask, it first tries to claim an open one from the queue. Only if none is ready does it consider speculating. It assigns a candidate subtask a confidence score $p \in [0, 1]$ for how likely starting it now is to reduce overall completion time, and starts only if

$$p \ge \theta, \qquad \theta = 0.5 \text{ by default}$$

Otherwise it waits on the board and re-scores when peers post. In pseudocode, the worker loop is:

```python
item = board.claim(me)            # ready work comes first
if item is None:
    item = speculate(board)       # None when the score is below theta
if item is None:
    board.wait(); continue
work_on(item)                     # publishes drafts as it goes
test(item.changes)                # own changes only
board.done(me, item)
```

Note that $p$ is the model's own estimate, and the paper reports no calibration of it.

**A worked case.** In the Lean task Erdős #1007, a lower-bound proof by induction needs a geometry lemma and a base-case lemma. The producers publish both *statements* before proving them. A consumer assumes them as hypotheses and checks its inductive proof at 3.99 minutes. The geometry proof arrives at 5.81 minutes and is applied at 6.00. The base-case proof arrives at 9.66, and the complete proof passes a local build and axiom check at 11.24.

A consumer that waited would have started at 9.66 and, at the same pace, finished near 13.7 (my estimate, not a measurement). Math is the friendliest case, because a lemma statement is a complete contract.

Code is less tidy. In the DeepSWE task `lazy-recursive-schemas`, a consumer imports a draft of the core class 0.63 minutes after publication. At 5.30 minutes it finds that cloning a self-referential schema loops forever and posts the failure with a fix. It finishes 1.95 minutes before the producer. Building on a draft also tests the draft.

**When it breaks.** A draft with a wrong interface, not just an incomplete one, sends the consumer the wrong way.

## Technique 2: rollback-free revision

**The problem.** The producer keeps changing things. Classic speculative systems squash whatever depended on a changed input and run it again. For a CPU that costs nanoseconds. For an agent it discards many minutes of reading, reasoning and editing, much of which the change did not touch.

**The intuition.** Two people share a git repository. A colleague changing a function you call does not make you delete your branch; you pull the diff and fix what it affects.

**The mechanism.** The board (a Python service on SQLite) keeps versions of every published file.

1. Each publish creates a new version linked to the parent version the author held.
2. The board records which version of each file every agent holds.
3. The new version is queued only for agents that hold that file.
4. A post-tool hook delivers it after the consumer's next tool call, because an agent can take input only between tool calls.
5. It arrives as a diff from the version the consumer holds, with each change labeled by its enclosing function, so the consumer can judge relevance without rereading the file.
6. A three-way merge combines it with the consumer's local copy.

For one region of a file, let $b$ be the common ancestor, $u$ the upstream version and $m$ the consumer's local version. The standard three-way rule is

$$\text{merge}(b, m, u) = \begin{cases} u & \text{if } m = b \\ m & \text{if } u = b \text{ or } u = m \\ \text{conflict} & \text{otherwise} \end{cases}$$

Only the last case needs the agent's attention. Even if it resolves the conflict by taking the producer's whole file, its session is never rewound, so it keeps what it learned.

![Illustrative three-way merge: the common ancestor, the producer's new version, the consumer's local copy and the merged file](/imgs/blogs/speclm-speculative-execution-agent-swarms-2.webp)

The illustration shows the limit of a textual merge. The producer adds a required argument, the consumer had written a new call to the old signature, the edits do not overlap, and the merge succeeds on broken code. The paper relies on tests to catch this kind of semantic error. During execution each agent tests only its own changes, posts failures found in peers' output to the board, and runs one full end-to-end check after all subtasks finish.

![Figure 5 of the paper: under rollback three consumers redo their work, while SpecLM keeps unaffected work and revises only the affected parts](/imgs/blogs/speclm-speculative-execution-agent-swarms-fig2.webp)

*Figure 5 from Mao et al. (2026). A change to the upstream result costs three full redos under rollback. With diffs, A2 keeps its work, A3 revises part of its code, and A3's change then reaches A4.*

Revision cost tracks the size of the delivered diff, but a one-line change to a core assumption can still invalidate everything downstream. And an agent that relied on something it read in the shared log, without holding the file, would not appear to be on the delivery list.

## Results

The setup is Claude Code 2.1.280 with Claude Opus 5.5 at extra-high effort, three runs per configuration. The tasks are 11 from Terminal-Bench Science (those needing no GPU that take a single agent one to six hours), 10 long-horizon tasks from DeepSWE v1.1, and 6 Lean proofs. Four-agent rows, with a single agent for reference:

| Method | Science: accuracy, minutes, \$ per task | DeepSWE | Lean |
| --- | --- | --- | --- |
| Single agent | 87.9%, 162.6, 23.57 | 71.7%, 49.6, 12.01 | 94.4%, 62.9, 10.07 |
| Native subagents | 93.9%, 153.0, 31.97 | 65.0%, 63.8, 21.52 | 100%, 32.4, 8.33 |
| CORAL | 93.9%, 124.2, 63.87 | 89.2%, 71.6, 58.14 | 100%, 75.6, 39.21 |
| DeLM | 91.7%, 98.1, 42.11 | 90.8%, 31.6, 24.49 | 100%, 29.9, 20.31 |
| SpecLM | 93.9%, 69.4, 37.24 | 93.3%, 28.3, 18.47 | 100%, 25.2, 16.62 |

The abstract says SpecLM is 29%, 10% and 16% faster than DeLM. Those figures are reductions in latency (69.4 against 98.1 minutes, and so on). Cost per task is also 12%, 25% and 18% below DeLM.

Scaling continues on the science tasks, to 2.86× at eight agents (56.9 minutes). The price is that cost per task rises from 23.6 dollars with one agent to 61.9 with eight, and accuracy slips from 93.9% at four agents to 90.9% at eight.

With Codex and GPT-6-Astra on the science tasks, four agents give 1.62× at slightly higher accuracy, but cost goes from 12.77 to 40.93 dollars per task, and no other swarm was run as a baseline.

## The ablation is the strongest evidence

Each variant removes one piece, four agents, science tasks only:

| Variant | Accuracy | Latency (min) | Cost per task (\$) |
| --- | --- | --- | --- |
| Full SpecLM | 93.9% | 69.4 | 37.24 |
| No adaptive gate | 93.2% | 70.7 | 43.11 |
| No speculation | 93.9% | 91.9 | 31.99 |
| Rollback instead of revision | 92.4% | 121.0 | 57.92 |

![Latency and cost per task for the four variants: rollback is both slowest and most expensive](/imgs/blogs/speclm-speculative-execution-agent-swarms-3.webp)

Speculation buys time with money: 24% lower latency for 16% higher cost. Most of the gap to DeLM (98.1 minutes) comes from speculation, since the no-speculation variant lands at 91.9.

Rollback turns the idea into a loss. It is slower than not speculating and costs 56% more than full SpecLM. That matches the algebra above. The paper's rollback also rewinds the session to before speculation began, so it forgets everything learned. A softer variant that keeps the context and only redoes the files was not tested.

The gate is mostly a cost control. Removing it barely changes latency, while cost rises by 5.87 dollars per task.

The threshold sweep adds detail: $\theta = 0$ (always speculate) is both slower and more expensive than $\theta = 0.25$ (70.7 against 66.4 minutes, 43.11 against 41.07 dollars). The default of 0.5 is 5% slower than 0.25 and 9% cheaper. The sweep was run on the same 11 tasks that produce the headline numbers, so 0.5 is a setting chosen with the test set in view.

## Where the time and money go

![Figure 11 of the paper: team wall-clock time, per-agent time and cost per task broken into normal, speculative, correction and blocked work](/imgs/blogs/speclm-speculative-execution-agent-swarms-fig3.webp)

*Figure 11 from Mao et al. (2026). Orange is speculative work, split by whether the draft later changed.*

With four agents, speculative work is 53.7% of cost, and 38.2% of cost goes to work on drafts that later changed. Correction calls are 6.6%. The authors read this as: rollback would have wasted the 38%, and SpecLM saved it for 6.6%.

Read that with care. The breakdown classifies model calls, not surviving work, so it does not show how much of the 38% was still valid at the end. The ablation is the cleaner comparison.

## What the numbers do not support

**Latency is a mean over workers.** It is the time from a worker's first model call to its final result, averaged across workers. It is not the time until the whole team has stopped, and the paper does not report that maximum. Native subagents are timed on the main agent only.

**"Cost per submission" flatters swarms.** The paper highlights that four-agent SpecLM has the lowest cost per submission of any configuration on all three benchmarks. That number is team cost divided by four. The four submissions come from one shared effort, so they are not four independent units of output. If you need one answer, you pay the per-task column: 37.24 dollars against 23.57 for a single agent on the science tasks, or 1.58×. On the other two benchmarks the ratios are 1.54× and 1.65×.

![Cost per task against cost per submission: SpecLM looks cheapest only after dividing by four agents](/imgs/blogs/speclm-speculative-execution-agent-swarms-4.webp)

**The "three longest tasks" are not the three longest.** Figure 6 shows eight-agent speedups of 6.96×, 4.21× and 3.39× for `energy-routing`, `rolling-shutter-oma` and `inelastic-constitutive`, described as the three longest, at 352, 216 and 229 minutes. Table 4 lists `reactor-safety-control` at 229.8 minutes, which makes it the second longest. The text says the four tasks over 200 minutes speed up by 2.9 to 7.0×, so the omitted task appears to be the 2.9× one. The panels therefore show a rosier set than their description.

**The wall is defined but never measured.** The paper gives $L_{\text{wait}}$ and $L_{\text{spec}}$ but reports no measured $W$, $L$, $d_i$, $f_i$ or $c_i$ across tasks. We see that SpecLM is faster, not that the gain matches the model.

**Sample sizes are small.** Three runs per configuration on 6 to 11 tasks, with several accuracy differences under one standard deviation.

## Critique

**Strong.** The diagnosis is clear and the fix is small: a versioned file store, a hook that injects diffs, and a prompt rule about when to start. You could try it on an existing coding agent without training anything. The rollback ablation is a real test that could have failed.

**Weak.** The main baseline, DeLM, is the authors' own earlier system. Both new behaviors live in prompts and model judgment, with no study of how often a producer publishes a misleading draft. And the tasks were selected for long single-agent latency, where parallelism has room to help. It also links no code repository that I could find.

**Missing.** A run that adds speculation to DeLM without the diff machinery, a latency report using the last agent to finish, and a comparison at equal dollar spend, for example against a single agent with a faster and more expensive inference tier.

**What would change my mind.** I would drop to "speculation helps only marginally" if, on a larger set of tasks chosen before tuning $\theta$, the advantage over the no-speculation variant shrank below the run-to-run spread when latency is measured as time until the last agent finishes. I would become much more convinced if the gain over another swarm also held on a harness other than Claude Code.

For building your own, make corrections cheap first, then let agents start early. For neighboring work, see [a team of parallel Claudes building a C compiler](/blog/paper-reading/ai-agent/parallel-claudes-c-compiler), [Cursor on swarm cost](/blog/paper-reading/ai-agent/cursor-agent-swarms-and-model-economics), [STORM's shared workspace](/blog/paper-reading/ai-agent/storm-shared-workspace-for-multi-agent-collaboration) and [s3, which trains swarm coordination](/blog/paper-reading/ai-agent/s3-simple-scaling-of-swarms).

## References

- Yuzhen Mao et al. [Breaking the Dependency Wall: Scaling Agent Swarms via Speculative Execution](https://arxiv.org/abs/2612.30721). arXiv 2612.30721v1, 2026. Preprint, not peer reviewed.
- Mao et al. [Decentralized multi-agent systems with shared context](https://arxiv.org/abs/2606.10662) (DeLM). arXiv 2606.10662, 2026.
- Richard P. Brent. The parallel evaluation of general arithmetic expressions. Journal of the ACM, 1974.
