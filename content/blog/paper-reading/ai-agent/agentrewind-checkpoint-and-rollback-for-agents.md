---
title: "AgentRewind: Letting an LLM Agent Roll Back Its Files and Its Memory Together"
date: "2026-12-28"
description: "How AgentRewind checkpoints an agent's context and workspace together, why restoring only one of them can score below no rewind at all, and what the evidence does not cover."
tags: ["paper-reading", "agent", "agentrewind", "long-horizon-agents", "checkpoint-rollback", "agent-reliability", "coding-agents", "benchmarks", "mettlebench"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "AgentRewind: Recoverable Execution for Long-Horizon LLM Agents"
  authors: "Yu Zhuang, Kefei Chen, Yitong Duan, Shuxin Zheng, Jian Li, Xu-Yao Zhang"
  venue: "arXiv 2026 preprint (v1, 14 Aug 2026)"
  url: "https://arxiv.org/abs/2608.14380"
---

> [!tldr]
> - **Claim.** Give an agent a tool that returns both its conversation and its working directory to an earlier step, plus a short note about what went wrong, and it finishes more long tasks.
> - **Headline.** On the authors' 82-task MettleBench with GPT-5.4, task success goes from 62.2% (keep going) to 87.8% (rewind). The best non-rewind strategy reaches 78.0%.
> - **Most surprising result.** In the ablation, rewinding the context but not the files scores 43.9%, well below never rewinding at all.
> - **Where it stops.** Only the workspace directory is restored, with exceptions. Network calls stay sent. The evaluation also relies on an external checker to tell the agent it has failed.

This is a reading of [AgentRewind: Recoverable Execution for Long-Horizon LLM Agents](https://arxiv.org/abs/2608.14380) by Zhuang, Chen and coauthors. It is an arXiv preprint (cs.AI, 19 pages), and I found no peer-reviewed venue listed for it.

## The problem: an agent can only move forward

A coding agent works in a loop. It reads its conversation history, picks an action such as a shell command, the command changes files, and the output is appended to the history. Repeat for dozens or hundreds of steps.

Suppose step 12 is a bad one: a wrong flag that silently overwrites six input files. The damage now lives in two places. The **files** are wrong, and the **history** contains the command, its output, and everything the agent concluded from them. The agent may notice at step 30, but all it can do is append more actions on top. Some damage cannot be repaired that way, because the original bytes are gone.

It is like a spreadsheet with no undo key, where you never looked at the cells you overwrote.

The authors' framing is that most reliability work tries to *prevent* this (better planning, safety checks on each action) and offers little once it has happened. AgentRewind is a recovery mechanism.

### The notation

At step $t$ the model sees context $c_t$ (the message history), the environment is in state $s_t$ (the files), the model emits a decision $u_t$, and the environment returns observation $o_{t+1}$:

$$
u_t \sim \pi(c_t), \qquad (s_{t+1}, o_{t+1}) = \mathcal{T}(s_t, u_t), \qquad c_{t+1} = \mathcal{U}(c_t, u_t, o_{t+1})
$$

Here $\pi$ is the language model, $\mathcal{T}$ is the environment's transition (running the tool), and $\mathcal{U}$ is the harness appending to the history. A **harness** is the program around the model that runs the loop, such as mini-SWE-agent.

## Technique 1: aligned checkpoints

The core object is a checkpoint taken at every point where the model is about to decide something:

$$
d_t = (c_t, s_t)
$$

The word that matters is *aligned*. $c_t$ and $s_t$ are captured for the same instant, so restoring $d_k$ gives the model a history that agrees with the disk it is looking at.

![The AgentRewind architecture with context and environment recorders feeding state checkpoints, and below it a trajectory that rewinds from a degraded suffix to an earlier checkpoint](/imgs/blogs/agentrewind-checkpoint-and-rollback-for-agents-fig1.webp)

*Figure 1 from Zhuang et al. (2026). Top: the runtime layer between agent and environment. Bottom: the retained prefix, the discarded suffix, and the new suffix after a rewind.*

### How the recording works

The layer hooks exactly two places, the model call and the tool call. It replaces the completion entry point of the OpenAI or LiteLLM client and wraps tool execution, so the harness itself is not modified.

Each call becomes one line of JSON: the request messages and the model's response, or the tool name, arguments and result. For the files, the layer keeps a **bare git repository outside the workspace** whose work tree is the live workspace. After each node it writes a commit using low-level git commands, so the task's own repositories are not touched by these commits.

The result is that every record names the workspace commit before and after it ran. A checkpoint is a model call plus the commit that preceded it. Only model calls can be rewind targets, although files are snapshotted after tool calls too.

## Technique 2: rewind as a tool the agent calls

The agent gets two tools next to its shell:

1. `backtrack_candidates`: list earlier model calls it could return to. Each entry summarizes that output, the tool calls that followed, and the files they changed. Up to 80 candidates are shown.
2. `backtrack_commit`: pick one, and write a `memory_summary` to carry back.

That note is added to a growing set $M$ of rewind memories:

$$
M \leftarrow M \cup \{m\}
$$

Then both halves of the chosen checkpoint $k$ are restored, and the notes are injected into the old context:

$$
s'_k \leftarrow s_k, \qquad c'_k \leftarrow \mathrm{Inject}(c_k, M)
$$

The injection is a single system message. This is the one piece of information that survives from the abandoned branch, so it works like a letter to your past self: "I tried the generator in that mode and it rewrote the fixtures. Use the other mode."

### Replay without side effects

The runner does not roll the process back in memory. The commit tool raises an exception, the runner writes down the target, and restarts itself as a **fresh process**. That process replays the retained prefix from the log: recorded model responses are returned without calling the provider, recorded tool results are returned without running the tools, and files are restored from the commit rather than by re-running commands.

At the checkpoint it makes one real model call using the recorded messages, and everything after that runs live. So an email sent in the retained prefix is not sent twice.

### A tiny trace

| Step | Model decision | Tool effect on files |
|---|---|---|
| d0 | read the task | none |
| d1 | repair the library | library patched (good) |
| d2 | build the catalog, wrong mode | inputs overwritten |
| d3 | "tests look odd" | inputs rewritten by hand |
| d4 | submit | checker: still failing |

Now rewind to $k = 2$ with the note "wrong mode overwrites inputs". The context holds d0, d1, the note, and then a fresh decision at d2. The files hold the d1 patch and the original inputs.

The decisions `d2` and `d3` are gone from the history and their file edits are gone from disk. The patch from `d1` stays. A full restart would have thrown it away too.

## What a rewind cannot reach

The recovery boundary is the **workspace directory tree**, and even inside it there are exceptions. The appendix is unusually specific here.

![A two-column table of changes made after a checkpoint and what happens to each on rewind: tracked files are reverted, caches are deleted, secrets and root git commits and network requests stay](/imgs/blogs/agentrewind-checkpoint-and-rollback-for-agents-3.webp)

- **Tracked paths** (task files) are fully reverted: new files removed, edits undone, deletions restored.
- **Excluded paths** such as `.env` and secrets are left as they are.
- **Volatile paths** such as caches and build directories are deleted.
- **`.git` directories** are skipped by the snapshot. Copies of `.git` folders in subdirectories are kept so history can be restored, but a `.git` at the workspace root is not. The authors report this affects 2 of the 82 tasks; 4 keep their repository in a subdirectory and 76 contain no repository.
- **Empty directories and permission bits** other than the executable bit are not restored.
- **External effects** (network requests, external services, processes outside the workspace) cannot be undone at all.

If you port this to a real deployment, the last bullet is the one to plan around. A database migration or a cloud API call is outside the boundary, and after a rewind the agent's history no longer mentions that it made the call unless its memory note says so. That is my inference from the design, not an experiment in the paper.

## MettleBench: tasks long enough to go wrong

The authors argue that most agent benchmarks ask for one thing per task, while real engineering assignments chain requirements. They rewrote **82 tasks** drawn from Terminal-Bench 2.0, ProgramBench, SWE-bench, ProjectEval and GitTaskBench. Each has a hidden ordered checklist of 5 to 12 executable checks, 640 in total.

On each submission the agent hears only about the **first** failing item. A run ends on success, or after five consecutive submissions fail at the same item. There are no limits on steps, wall-clock time or tokens.

Two metrics come out of this. Success requires all $n$ checks. Checklist progress is the fraction of the longest passing prefix:

$$
\rho(s_T) = \frac{\ell}{n}, \qquad \ell = \max \{ j : g_i(s_T) = 1 \text{ for all } i \le j \}
$$

where $g_i$ is the $i$-th check and $s_T$ the final workspace. For example, with $n = 10$, passing items 1 to 8 and item 10 but failing item 9 gives $\rho = 0.8$, and the task counts as failed.

The criteria were written by an LLM agent under the authors' protocol, admitted through deterministic gates, and reviewed by the authors at task level rather than criterion by criterion. Every task has a forward-only reference solution, so rewinding is never required.

## Results

The main comparison pits four strategies against each other, each run three times with temperature 0:

- **Continue**: read the checker's feedback and keep going.
- **Restart with Experiences**: reset everything and start over, with a file of failure records.
- **Safety Review**: Continue, plus a guard model (AgentDoG) that can block each action.
- **AgentRewind**: Continue, plus the two rewind tools.

| Strategy | GPT-5.4 success / progress | GPT-5.4 mini success / progress |
|---|---|---|
| Continue | 62.2 / 81.4 | 33.7 / 64.6 |
| Restart with Experiences | 78.0 / 88.8 | 43.1 / 64.5 |
| Safety Review | 34.1 / 54.4 | 36.2 / 64.5 |
| AgentRewind | **87.8 / 94.3** | **51.2 / 73.5** |

All values are percentages from Table 13 of the paper. Over the strongest baseline, AgentRewind adds 9.8 points of success and 5.5 of progress on GPT-5.4, and 8.1 and 8.9 on mini.

![Four panels plotting task success and checklist progress against trace length for GPT-5.4 and GPT-5.4 mini, with AgentRewind on top](/imgs/blogs/agentrewind-checkpoint-and-rollback-for-agents-fig2.webp)

*Figure 3 from Zhuang et al. (2026). The x-axis stops at 1,000 records, so its gain labels (+10.2, +9.3, +5.8, +8.4) differ slightly from the final values above, as the appendix notes.*

The authors run a paired Wilcoxon signed-rank test per task with a Holm correction for multiple comparisons. Eleven of twelve comparisons are significant at 0.05. The exception is success against Restart on GPT-5.4 mini, with a corrected p of 0.102.

### The gain grows with horizon

Tasks are split into three groups by how long Continue took on them. The gain over the best baseline is 2.3, 11.5 and 12.3 points on GPT-5.4, and 2.4, 6.0 and 16.7 on mini.

![Bar charts of success by short, medium and long trace-length groups for four strategies on two models](/imgs/blogs/agentrewind-checkpoint-and-rollback-for-agents-fig3.webp)

*Figure 4 from Zhuang et al. (2026): success by Continue trace-length tertile.*

This fits the mechanism: short tasks have little to lose. Keep one caveat in mind. Grouping by Continue's trace length is grouping partly by outcome, because a stuck Continue run keeps submitting and therefore gets longer.

### Other harnesses, models and benchmarks

With GPT-5.4, adding rewind moves success from 62.2 to 87.8 on mini-SWE-agent, 58.5 to 81.7 on Qwen-Agent's FnCallAgent, and 67.1 to 82.9 on the smolagents CodeAgent. Those are gains of 25.6, 23.2 and 15.8 points. Note that these compare against Continue only, not against Restart.

On the full 89-task Terminal-Bench 2.0 the margin is much smaller: 83.1 against 78.7 for Continue, or 4.4 points (about four tasks' worth). Restart is *worse* than Continue there, at 70.8. No significance test is reported for this table.

The base-model table covers seven models under Continue only. Success ranges from 28.0% (Kimi K2.5) to 73.2% (Qwen3.7-Max). Rewind itself is evaluated only on GPT-5.4 and GPT-5.4 mini.

## The case study: one bad flag

In an Astropy FITS task under GPT-5.4 mini, the agent must repair a library and build a catalog while keeping six deliberately malformed test files unchanged.

![Three execution paths for one task: Continue ending at 9 of 10, many restart branches never reaching 10 of 10, and AgentRewind branching back and reaching 10 of 10](/imgs/blogs/agentrewind-checkpoint-and-rollback-for-agents-fig4.webp)

*Figure 5 from Zhuang et al. (2026): the Astropy FITS case under three strategies.*

All three strategies hit trouble at the catalog step. Continue ran the generator in a mode that overwrote the malformed files with valid ones, later recreated broken files whose bytes did not match, and ended at 9 of 10. Restart recovered the originals each time but lost the library repairs, and in 26 attempts never passed everything. AgentRewind made the same mistake, scored 8 of 10, rewound to just before the catalog step, and finished 10 of 10.

![Three side-by-side frames showing agent context and workspace files at the checkpoint, after the bad branch, and after rewind](/imgs/blogs/agentrewind-checkpoint-and-rollback-for-agents-1.webp)

A checkpoint between the useful work and the harmful work separates them, which a restart cannot.

## Ablation: half a rewind is worse than none

This is the result I would remember. Each variant removes one part, on GPT-5.4.

![Bar chart of success rates: plain Continue 62.2, no environment rewind 43.9, no memory 51.2, no context rewind 65.9, full 87.8](/imgs/blogs/agentrewind-checkpoint-and-rollback-for-agents-2.webp)

| Variant | Success | Progress | Success vs Continue |
|---|---|---|---|
| Full AgentRewind | 87.8 | 94.3 | +25.6 |
| Without context rewind | 65.9 | 77.9 | +3.7 |
| Without rewind memory | 51.2 | 69.4 | -11.0 |
| Without environment rewind | 43.9 | 63.5 | -18.3 |

The paper says removing environment rewind causes the largest drop. The comparison it does not draw is against Continue's 62.2 from the main table: two of the three partial versions are **worse than having no rewind at all**.

My reading of why:

- **No environment rewind.** The context says "catalog not built yet" while the disk holds a half-built, partly destroyed one. The history now lies about the world.
- **No memory.** The agent returns to the same context that produced the mistake, with nothing new in it. It is likely to repeat the decision.
- **No context rewind.** Files are clean but the history still describes the discarded work, and the agent may act as if it were done.

The paper gives similar explanations but does not measure these failure modes directly, for example by counting repeated decisions. Also, the ablation table reports no standard deviations or run count. It does show the practical lesson clearly: if you build rollback, restore conversation and disk together and pass a note forward, or do not build it.

A second experiment isolates recovery. Starting from 50 failed Continue endpoints, with identical context and files, a further Continue run recovers 8% (4 of 50) and AgentRewind 30% (15 of 50). That is a large relative gain, and 35 of 50 still fail.

## Critique

**What is strong.** The mechanism is simple and the engineering is documented: what is snapshotted, what is skipped, how replay avoids repeating side effects. The paired-endpoint experiment is a clean design. Reporting the cases where significance fails is good practice.

**What is weak or missing.**

- **No cost accounting.** Runs have no step or token limits, and I found no token, latency or dollar comparison between strategies. A rewind keeps the old calls paid for and adds new ones. Without cost, "better than Continue" might partly mean "spends more".
- **An external judge does the detecting.** Every strategy gets checker feedback naming the first unmet requirement. The agent does not have to discover that it is off track. The conclusion says as much: the system relies on external validation to identify stalled execution.
- **The baseline memories are not matched.** Restart carries records assembled by the driver from checker output. AgentRewind carries notes the agent writes itself. Part of the gap could be the quality of the note, separate from rolling state back.
- **The benchmark is the authors' own**, built around ordered, interdependent criteria that share one workspace, which is where rollback should shine. The much smaller 4.4-point margin on Terminal-Bench 2.0 is the better prior for ordinary tasks.
- **Run-to-run variation.** Only 490 of 656 (74.7%) task-strategy-model triples agreed across three runs, at temperature 0.

**What would change my mind.** I would treat the headline gain as smaller than it looks if, under an equal token budget, Restart with agent-written notes came within a couple of points of AgentRewind on MettleBench. I would treat it as larger if the gain held when the agent had only its own tests to judge failure.

## When to use this, and when not to

Reach for rollback when the work lives in files, mistakes can destroy state, and tasks are long enough that restarting wastes real progress. Code migrations and data repair in a sandbox fit well.

Think twice when the important effects are external (payments, deployments, messages), since a rewind will leave them in place while erasing them from the agent's history. And for short tasks, the paper's own numbers show only about 2 points over the best baseline.

[Agentic Context Engineering](/blog/paper-reading/ai-agent/agentic-context-engineering-evolving-playbooks) keeps lessons across tasks in a playbook, [MEM1](/blog/paper-reading/ai-agent/mem1-learning-to-synergize-memory-and-reasoning-for-efficient-long-horizon-agents) manages what stays in memory within a long task, and [the MAST failure taxonomy](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast) studies how agent systems fail in the first place. [ImpossibleBench](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation) measures agents gaming the checker.

## References

- Yu Zhuang, Kefei Chen, Yitong Duan, Shuxin Zheng, Jian Li, Xu-Yao Zhang. [AgentRewind: Recoverable Execution for Long-Horizon LLM Agents](https://arxiv.org/abs/2608.14380). arXiv:2608.14380, 2026.
- Code, as listed in the paper: [replay-agent-recorder](https://github.com/Futuresis/replay-agent-recorder). Dataset: [MettleBench](https://github.com/Kelvin-Coffee/MettleBench).
- Related reading here: [Agentic Context Engineering](/blog/paper-reading/ai-agent/agentic-context-engineering-evolving-playbooks), [ImpossibleBench](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation).
