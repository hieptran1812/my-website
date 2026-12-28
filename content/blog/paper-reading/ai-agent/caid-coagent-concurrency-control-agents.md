---
title: "Concurrency for Agents: CAID Isolates With Worktrees, CoAgent Notifies and Repairs"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "Two preprints on parallel agents that touch the same state, what each mechanism guarantees, what their tables say on a recount, and how both compare with STORM."
tags: ["paper-reading", "agent", "ai-agent", "multi-agent", "concurrency-control", "coding-agents", "git-worktree", "coagent", "caid"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Effective Strategies for Asynchronous Software Engineering Agents; CoAgent: Concurrency Control for Multi-Agent Systems"
  authors: "Jiayi Geng and Graham Neubig; Hongtao Lyu, Dingyan Zhang, Mingyu Wu, Xingda Wei, Haibo Chen"
  venue: "arXiv 2603.21489v2 (preprint, July 2026); arXiv 2606.15376v2 (preprint, December 2026)"
  url: "https://arxiv.org/abs/2603.21489"
---

> [!tldr]
> - **CAID** gives each coding agent its own git worktree, lets a manager assign tasks in dependency order, and merges finished branches back one at a time.
> - **CoAgent** lets agents write to shared live state, tracks what each one read, tells an agent when a read has gone stale, and lets the model repair only what depended on it.
> - **Headline numbers.** CAID reports gains of up to 25.6 points over a single agent. CoAgent reports serial-level correctness at 1.2 to 2.3 times the speed of strongly consistent baselines.
> - **What to discount.** CAID is slower and more expensive than one agent in all six main comparisons, and one of its appendix tables is broken. CoAgent's conflicts are synthesized to happen, between two agents.

Both are arXiv preprints and neither is peer reviewed, as far as their PDFs show. I read CAID version 2 (8 July 2026) and CoAgent version 2 (15 December 2026).

## The question both papers answer

Two agents work at once. Agent A reads something, thinks for a while, and then acts. During that time agent B changes the thing A read. A's next action is built on a fact that is no longer true.

This is an old database problem, except that the "transaction" is a model working for many minutes, so restarting is expensive. The design choice is **when A finds out**.

![Three timeline lanes comparing when agent A learns its read is stale under git worktrees at merge, STORM at its next write, and CoAgent at its next tool call](/imgs/blogs/caid-coagent-concurrency-control-agents-1.webp)

The picture is a schematic. A worktree is a separate checkout of one repository on its own branch. STORM is the [shared workspace with version checks](/blog/paper-reading/ai-agent/storm-shared-workspace-for-multi-agent-collaboration) covered in an earlier post.

## CAID: branch, delegate, merge

CAID stands for Centralized Asynchronous Isolated Delegation. It borrows what human teams use: one person splits the work, everyone develops on their own copy, and changes land through commits.

![Figure 1 from Geng and Neubig (2026): a manager delegates to engineer agents working in isolated worktrees and merges their commits](/imgs/blogs/caid-coagent-concurrency-control-agents-fig1.webp)

*Figure 1 of the CAID paper.* Built on the OpenHands agent SDK. The manager and engineers talk through structured JSON and git commits, not free-form chat.

### Dependency-ordered delegation

If B's code calls A's function, starting both at once means B codes against a stub. So the manager first builds a directed graph $G = (V, E)$, where each node in $V$ is a unit of work (a file or a function) and an edge $(v_i, v_j) \in E$ means $v_j$ depends on $v_i$. With $C_t$ the set of units already merged into main at round $t$, a unit may be handed out only when

$$
\text{Ready}_t(v_j) \iff \forall (v_i, v_j) \in E : \; v_i \in C_t
$$

In words: everything you depend on is already in main. Take three files where `parser` imports `tokens` and `cli` imports `parser`. At round 1 only `tokens` is ready. `parser` becomes ready after that merge, and `cli` after the next. Extra engineers cannot help with a straight chain.

The graph is not computed by a static analyser. The manager model infers it, from imports and tests on the library benchmark and from reading the paper on the paper-reproduction benchmark.

### Integration

Each engineer commits in its own worktree after running the relevant tests. The manager merges. On a conflict, the engineer who produced the commit pulls the latest main, resolves it locally and resubmits. Shared files such as `__init__.py` are marked off limits.

The protection is only as strong as git plus the tests. Two edits that merge cleanly and break each other are caught only if a test exercises both. No merge-conflict counts are reported.

## CoAgent: notify and repair

CoAgent starts where worktrees stop. A Kubernetes cluster or a shared Notion page cannot be copied and merged later, and many such tools have no abort. A write is visible to everyone immediately.

![Figure 1 from Lyu et al. (2026): agent A upgrades all faulty deployments while agent B creates a canary from the old production image](/imgs/blogs/caid-coagent-concurrency-control-agents-fig2.webp)

*Figure 1 of the CoAgent paper.* A is told to fix every deployment running a faulty image. B is told to make a canary release (a small trial copy) of production. B reads the old image, A patches production, then B creates the canary from what it read. The canary ends up running the faulty image.

The correctness bar is serializability: the final state must match *some* way of running the tasks one after another. For prompts $p_1, \dots, p_n$, initial state $s_0$, final state $s_E$, and $F(p)$ the set of state changes an ideal agent could make for prompt $p$, the paper requires a permutation $\pi$ (an ordering of the tasks) with

$$
(s_0, s_E) \in F(p_{\pi(1)}) \,;\, F(p_{\pi(2)}) \,;\, \cdots \,;\, F(p_{\pi(n)})
$$

where the semicolon means "then". The canary case fails: if A goes first B copies the patched image, and if B goes first A's scan includes the canary.

### Why warnings and classical locks are not enough

Telling each agent that others may be editing raised correctness only from 29 to 32 percent across three workloads. The model does not know *which* object moved.

Classical protocols restore correctness but lose the speed. On WorkBench (email, calendar and similar office tasks) the paper reports these figures.

![Bars of wall time and correctness on WorkBench for serial, uncoordinated, two-phase locking and optimistic concurrency control](/imgs/blogs/caid-coagent-concurrency-control-agents-4.webp)

Two-phase locking (2PL) holds every lock until the task ends. Agents tend to list everything before changing one thing, so 66 percent of runs deadlocked. Optimistic concurrency control (OCC) validates at commit and restarts on failure, and 98 percent of runs restarted at least once.

### The mechanism: tell the agent what changed

The runtime sits between agents and tools as an MCP gateway (MCP is a standard protocol for exposing tools to models). Every call declares a **footprint**, the objects it reads and writes, arranged in a tree so that listing `k8s/deployments` overlaps with any write beneath it.

When B's write lands on something A read, A gets a notice attached to its next tool result, saying what changed and its new value. A then decides whether it matters. If the change is irrelevant it carries on. If it matters, A redoes only the affected steps, such as one patch to the canary. A database cannot do this, because it sees a transaction as opaque code. A model can read the change and judge it.

A simpler variant, ROCC, handles buffered writes: instead of aborting stale tasks at commit, it merges the writer's buffer and sends notices.

### Why tasks need a fixed order

Without buffers, mutual repair can chase its own tail. Start with $x = y = 1$. Task A sets $x \leftarrow y/2$ and task B sets $y \leftarrow x/2$. Each write makes the other's read stale, so each repairs, which makes the other stale again:

$$
x_k = y_k = 2^{-k} \;\longrightarrow\; 0 \quad \text{as repair round } k \text{ grows}
$$

The two serial answers are $(x, y) = (0.5, 0.25)$ and $(0.25, 0.5)$. The loop reaches neither.

![Filmstrip of two variables under serial order, unordered mutual repair drifting toward zero, and ordered repair stopping at the serial answer](/imgs/blogs/caid-coagent-concurrency-control-agents-2.webp)

CoAgent's fix is a partial order $\sigma$ over conflicting tasks, decided when they first touch the same object. Notices and undos flow only from earlier to later. With A before B, only B is asked to repair, and it stops after one step. The full protocol for live state is called MTPO, Monotonic Trajectory Pre-Order.

### Three conflicts, three responses

![Figure 5 from Lyu et al. (2026): how MTPO handles read-write, write-read and write-write conflicts that oppose the chosen task order](/imgs/blogs/caid-coagent-concurrency-control-agents-fig3.webp)

*Figure 5 of the CoAgent paper*, with $T_1$ ordered before $T_2$.

| Conflict | What happened | Response |
| --- | --- | --- |
| Read then write (rw) | $T_1$ writes something $T_2$ already read | The write runs, $T_2$ gets a stale-read notice |
| Write then read (wr) | $T_1$ reads something $T_2$ already wrote | Serve $T_1$ the older version, or undo $T_2$'s write first |
| Write then write (ww) | $T_1$ writes after $T_2$ wrote | Undo $T_2$'s write, apply $T_1$'s, ask $T_2$ to re-issue |

"Undo" is the database idea called a saga: each reversible tool carries a **compensation**, a second action that restores the previous state. Irreversible actions, such as sending an email, wait until every earlier task in $\sigma$ has committed. A task commits only when its predecessors have committed and it has no unread notices.

A second system, ToolSmith, has coding agents write the footprints and compensations for each tool.

The authors prove MTPO serializable with TLA+ tools **for ideal agents**: ones that always repair correctly when told. The proof also covers the protocol model, not the generated footprints. A footprint that omits an object produces no notice, and I found no measurement of how accurate ToolSmith's footprints are.

## Setups and results

### CAID

Two benchmarks. **Commit0-Lite** is 16 Python libraries with function bodies removed and tests kept, scored as mean pass rate. **PaperBench Code-Dev** is 20 papers to re-implement, judged by gpt-5-mini. The single agent gets 100 iterations. CAID gets 50 for the manager and 80 per engineer over two rounds, with 2 engineers on PaperBench and 4 on Commit0.

| Benchmark, model | Single | CAID | Wall time (CAID/single) | Cost (CAID/single) |
| --- | --- | --- | --- | --- |
| PaperBench, Claude Sonnet 4.5 | 57.2 | 63.3 | 1.15 | 1.97 |
| PaperBench, GLM 4.7 | 38.0 | 45.4 | 1.23 | 1.68 |
| PaperBench, MiniMax 2.5 | 10.5 | 36.1 | 1.20 | 2.36 |
| Commit0, Claude Sonnet 4.5 | 53.1 | 59.1 | 2.29 | 4.26 |
| Commit0, GLM 4.7 | 42.9 | 46.5 | 1.59 | 2.92 |
| Commit0, MiniMax 2.5 | 42.3 | 57.0 | 2.54 | 2.81 |

The multiples are my divisions of Table 2.

![Bars of CAID score gain over a single agent beside its cost and wall time multiples for six model and benchmark pairs](/imgs/blogs/caid-coagent-concurrency-control-agents-3.webp)

The abstract motivates the work partly by timely completion, and the limitations section says runtime is "not substantially reduced". In fact it is longer in all six cases, up to 2.5 times.

Two smaller studies matter. Doubling the single agent's iterations to 200 barely moved scores. The other compares worktrees with "soft isolation" (one shared folder, plus instructions not to touch each other's files):

| Setup | PaperBench | Commit0 |
| --- | --- | --- |
| Single agent | 57.2 | 53.1 |
| Shared folder, instructions only | 55.5 | 56.1 |
| Worktree isolation | 63.3 | 59.1 |

The table does not name the model, but the baselines equal the Claude 4.5 rows. This is the best evidence for isolation: one model, no repeats.

More engineers did not keep helping: on Commit0, 8 was worse than 4.

### CoAgent

The authors used an LLM to synthesize five conflicting task pairs for each of AIOpsLab (repairing a live Kubernetes cluster), WorkBench and AppWorld (everyday apps). Each pair is two agents, run ten times, on gpt-6.1-terra through Codex CLI. A run is correct if its final state matches some serial execution. Time and tokens are relative to serial.

| Comparison | Reported result |
| --- | --- |
| Correctness | Matches serial on all three workloads |
| Wall time against serial | 28 to 38 percent less |
| Against 2PL, OCC, Morty | 6 to 27, 44 to 45, 16 to 26 percent less |
| Priced tokens against serial | 5 to 10 percent more |
| STORM, ported to CoAgent's objects | 20 to 42 percent of runs fail |
| Prompt warning, or no control | Mostly failing |

Morty is a database protocol that replays a transaction from its stale read. 2PL, OCC and Morty need private buffers, so they do not run on the live cluster at all, and those comparisons cover WorkBench and AppWorld only.

Another test injects a change after a finished task and compares repair with redoing from scratch. The two stronger models repaired 100 percent of trials and left 98 to 100 percent of irrelevant changes alone, using 31 percent of redo's output tokens overall. The cheapest model, gpt-6-luna, failed at repair in 34 percent of trials against 16 percent for redo. Notify-and-repair therefore depends on the model being good enough to repair.

The "1.9 to 4.3 times faster at high concurrency" figure in the conclusion comes from a synthetic workload. It is a ratio of median slowdowns at 24 tasks per minute with skewed access, where Morty, 2PL and OCC also left 37, 28 and 13 percent of tasks unfinished.

## Three designs side by side

| | CAID | STORM | CoAgent |
| --- | --- | --- | --- |
| Shared state while working | No, one branch each | Yes, files | Yes, any tool-reachable object |
| Stale read found | At merge, by git and tests | At next write, by version check | At next tool call, by notice |
| Cost of a conflict | Resolve and re-merge | Retry the write | Repair dependent steps |
| Needs | Copyable files | All edits through the editor tool | Footprints and compensations per tool |
| Stated guarantee | None | Writes based on current reads | Serializable for ideal agents |

CAID and STORM reach opposite verdicts on worktrees. STORM reports a git-worktree baseline below its shared workspace everywhere. CAID reports worktrees beating its shared folder. Both can be right: the models and managers differ, and CAID's "soft isolation" has no version check, so it is not STORM. Neither paper ran the other's system.

CoAgent's taxonomy puts both worktrees and STORM under "not serializable", which is fair about guarantees. Its STORM failure rate comes from a port onto its own object model and workloads, so it does not mean STORM fails that often on code.

## What a recount turns up in CAID

I recomputed averages from the per-task tables. Four of the six tables match on every score column. These are the problems.

- **Table 9 (MiniMax, PaperBench) is broken.** Thirteen of 20 CAID scores are printed between 0.2 and 0.7. As printed, the column averages 8.95, not the reported 36.1. Reading those entries as fractions and taking their values from the "Single+CAID" column reproduces about 36, so this looks like a unit error. But 36.1 minus 10.5 is exactly the 25.6-point headline, and it cannot be checked entry by entry.
- **"Single+CAID" is a per-task maximum.** Every clean table takes the better of the two runs for each task, which requires knowing the score. Cost and time are summed. It is an oracle, so the conclusion that fallback adds little rests on a generous version of fallback.
- **One average does not match.** For GLM on Commit0, the per-repository maxima average 48.1, but Tables 2 and 5 give 46.5.
- **Significance is uneven.** By the paper's own one-sided tests, the GLM Commit0 gain is not significant ($p = 0.095$), and Claude on PaperBench is borderline ($p = 0.046$), with CAID worse than the single agent on 7 of 20 papers.
- **Run-to-run variance is large.** Figure 4 shows two CAID runs on `minitorch` passing 8.7 and 34.3 percent of tests. The difference was whether the manager assigned `autodiff.py`. The main tables report one number per task.

## Critique

**What is strong.** CAID holds the framework fixed, uses three models and publishes per-task rows, which made the recount possible. CoAgent states a precise correctness target, names its assumption, and ablates each mechanism: ordering, repair and filtered reads each cut wall time somewhere.

**What is weak in CAID.** The arms do not get equal budgets. On Commit0 with Claude, CAID used 313 iterations against 84.5. The 200-iteration control still gives the single agent fewer than that. Delegation, isolation, self-testing and budget all change together.

**What is weak in CoAgent.** Conflicts are guaranteed by construction, so the results say how well it handles a conflict, not how often real workloads have one. The end-to-end test has two agents and 15 pairs. The "1.2 to 2.3 times" is against strongly consistent systems only: against no coordination at all, CoAgent is within 5 percent in wall time, and the gain over serial is 28 to 38 percent. It also cannot undo or track what a human or a non-agent process does.

**What is missing.** A comparison of all three designs on one coding benchmark, and CoAgent with footprint errors injected.

**What would change my mind.** If a single agent given CAID's full token budget, or four independent attempts with a test-based pick, closed most of the gap, I would stop crediting branch-and-merge. For CoAgent, I would want serial-level correctness to hold on tasks written without conflicts in mind, with more than two agents and tool annotations nobody hand-checked.

For building today: if your state is files and you have good tests, worktrees plus dependency-ordered tasks are cheap to adopt, but budget for more money and no speedup. If agents mutate live systems, the useful idea is the notice: record what each agent read, and push the new value when it changes. It helps even without the full protocol, with no guarantee.

## References

- Jiayi Geng, Graham Neubig. [Effective Strategies for Asynchronous Software Engineering Agents](https://arxiv.org/abs/2603.21489). arXiv:2603.21489v2, 2026.
- Hongtao Lyu, Dingyan Zhang, Mingyu Wu, Xingda Wei, Haibo Chen. [CoAgent: Concurrency Control for Multi-Agent Systems](https://arxiv.org/abs/2606.15376). arXiv:2606.15376v2, 2026.
- CAID code, as linked by the authors: [github.com/JiayiGeng/CAID](https://github.com/JiayiGeng/CAID). I did not review it.
- Related posts: [STORM's shared workspace](/blog/paper-reading/ai-agent/storm-shared-workspace-for-multi-agent-collaboration), [sixteen Claudes writing a C compiler](/blog/paper-reading/ai-agent/parallel-claudes-c-compiler), [why multi-agent LLM systems fail](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast), [a science of scaling agent systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems).
