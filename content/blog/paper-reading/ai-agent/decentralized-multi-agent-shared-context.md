---
title: "DeLM: Coding Agents With No Manager, Only a Shared Log and a Task Queue"
publishDate: "2026-12-28"
date: "2026-12-28"
description: "How Decentralized Language Models replace the orchestrator with an append-only typed log, what the speed and accuracy tables show, and which part of the gain the ablation does not explain."
tags: ["paper-reading", "agent", "ai-agent", "multi-agent", "delm", "shared-context", "coding-agents", "coordination"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "Decentralized Multi-Agent Systems with Shared Context"
  authors: "Yuzhen Mao, Jerry Gu, Aadi Chauhan, Qizheng Zhang, Hangoo Kang, Azalia Mirhoseini"
  venue: "arXiv 2606.10662v3, 4 October 2026 (preprint, not peer reviewed)"
  url: "https://arxiv.org/abs/2606.10662"
---

> [!tldr]
> - **Claim.** DeLM (Decentralized Language Models) runs several coding agents side by side with no main agent. They coordinate through an append-only log of short typed entries and a task queue with exclusive claims.
> - **Headline.** On 10 long tasks of Terminal-Bench 4.0, two DeLM agents reach 85.00% with GPT-6-Astra and 93.33% with Claude Opus 5.5, against 71.67% and 81.67% for the single-agent harnesses, and finish 1.54× and 2.02× sooner.
> - **Most useful result.** Removing any one coordination mechanism brings two agents back to roughly single-agent speed.
> - **Where to be careful.** The same ablations cost only about 3 points of accuracy. The DeLM prompt also carries general engineering advice the baselines were not described as receiving. This is a preprint.

## The problem: agents that wait, and agents that repeat each other

A long coding task looks like it should split well, yet a second agent often buys little, because of how the agents talk.

The authors borrow a word from pipeline parallelism and call any agent time that does not advance the solution a **bubble**. They name three ways to make one:

- **Independent agents** share nothing, so each one rediscovers the same faults and dead ends.
- **Peer-communicating agents**, as in multi-agent debate, exchange messages in synchronous rounds. A round lasts as long as its slowest member, and in a fully connected debate the message count grows quadratically.
- **Centralized orchestration**, the design behind the native subagents of Claude Code and Codex, has a main agent hand out subtasks and wait. A sub-agent cannot use what its sibling learned until the main agent relays it, and summarizing along the way can drop detail.

For debate with $n$ agents, the count of messages per round is

$$
M(n) = n\,(n-1),
$$

so four agents already exchange ${12}$ messages every round, and each agent has ${3}$ peer answers to read and reconcile.

A way to make the bubble idea concrete (my notation, not the paper's) is to write the wasted share of compute as

$$
\beta = \frac{\sum_i \left( w_i + r_i \right)}{\sum_i t_i},
$$

where $t_i$ is the total time agent $i$ is alive, $w_i$ is the part it spends waiting, and $r_i$ is the part it spends redoing work a peer already finished. Waiting is easy to measure from tool calls. Redundant work is much harder, and the paper's headline timeline reports the first number but not the second.

![Figure 2 of Mao et al. (2026): centralized orchestration on the left routes all progress through one main agent, while DeLM on the right lets parallel agents read and write a shared context and a task queue](/imgs/blogs/decentralized-multi-agent-shared-context-fig1.webp)

## The mechanism: two shared structures and no planner

Each of the $n$ agents has its own persistent session and its own workspace. Given a task $D$, the only connection between them is a shared context $C$ and a task queue $T$. Each agent produces its own complete solution. There is no merge step and no judge.

![Figure 4 of Mao et al. (2026): the DeLM loop, where agents claim subtasks from the queue, publish compressed entries to the shared context and add work, with a single Answer box standing in for finalization](/imgs/blogs/decentralized-multi-agent-shared-context-fig2.webp)

The overview figure lists five operations: initialize the queue, execute in parallel, publish, update the queue, finalize. They run asynchronously. Note one mismatch: the figure's caption says the queue starts with predefined preparation subtasks, while §2.2 says the first agent reserves its own scope and publishes complementary items for the others. The prompts in Appendix E match the second description.

### The shared context is an append-only typed log

The problem it solves is stale or silently overwritten knowledge. The analogy is a lab notebook written in ink: you never erase a wrong result, you add a line underneath saying it was wrong and why.

The mechanism has three entry types. A `FACT` records a finding backed by observations. A `FAIL` records an approach or hypothesis that was contradicted. A completion summary records what a finished subtask produced. `FACT` and `FAIL` entries carry explicit **scope** and **evidence** fields, so a reader can judge whether an entry applies to its own situation. Entries are short; the prompt sets targets of 400 characters of text for a note and 800 for a completion summary.

Files travel by reference. An entry can attach files that are snapshotted at publication time. A peer runs `expand` to see them as diffs against the original task files, or `apply` to copy them into its own workspace. `apply` moves whole files, not patch hunks, and it refuses to overwrite local changes it cannot account for.

Reads are incremental. Writing $p(e)$ for the publication time of entry $e$ and $\ell_i$ for agent $i$'s previous read, the new entries it receives at time $t$ are

$$
V_i(t) = \{\, e \in C : \ell_i < p(e) \le t \,\},
$$

plus changed task statuses and the session state of every peer. Older entries stay available on request. The authors compare this to demand paging: skim summaries, fetch bulk content only when needed.

### The queue enforces one owner per item

The problem here is two agents doing the same thing. Each queue item has a subject and a free-text detail naming the intended output, available inputs, shared interface and the earliest partial result it depends on. The first claim wins, and each agent holds at most one unfinished claim. Any agent can add items at any time.

The framework, not the agents, tracks whether each peer is starting, running or ended. This matters for the failure case. If an item's owner is running, others work on something else and wait only when nothing else is left, using a bounded wait that returns as soon as a peer publishes or ends. The prompt caps one wait at 25 seconds. If the owner has ended without finishing, the item does not block: whoever needs the result builds it locally.

### A worked toy run

Here is an illustrative run, not a trace from the paper, loosely built on its telecom entity-resolution example.

![Illustrative four-step run of two agents: claims appear on a task queue while an append-only log grows with FACT and FAIL entries, and a fix is added as a new entry rather than an edit](/imgs/blogs/decentralized-multi-agent-shared-context-1.webp)

Agent A claims the record matcher and agent B claims the normalizer, then later a household merge step. As soon as the matcher runs, before its thresholds are tuned, A publishes a `FACT` with the file attached, and B applies it and works against real output. When B finds that the matcher splits a household, it appends a `FAIL` stating the condition. It does not edit A's entry. A appends a fix, and B applies the revised file.

The paper reports that this re-import is common. Across 720 agent trajectories on Terminal-Bench 4.0 and DeepSWE v1.1, agents imported shared files 5,237 times, and 80.3% of trajectories later imported a newer version of a file they had already taken. The count of 720 matches the design: 2 benchmarks × 2 models × 10 tasks × 3 runs × (2 + 4) agents.

### Why this can work, and when it cannot

I expect it to work badly on strictly sequential tasks, on exact aggregation (prose entries count poorly), and when one bad shared component poisons several submissions.

## Waiting time: the best case picture

![Figure 3 of Mao et al. (2026): timelines for one task, where Claude Code with native subagents takes 162.7 minutes with 44 percent of agent time waiting and DeLM takes 29.3 minutes with 2 percent](/imgs/blogs/decentralized-multi-agent-shared-context-fig3.webp)

On the `retro-console-soc` task with Claude Opus 5.5 and four agents, Claude Code with native subagents takes 162.7 minutes. Its main agent waits 73% of the time, and 44% of all agent time is waiting. DeLM takes 29.3 minutes with 2% waiting, which is 5.5× sooner.

This is one selected task. The average speedup for four DeLM agents on the same model is 2.49× over plain Claude Code, so read the picture as a demonstration of the mechanism and not as the typical gain. A second trace (the paper's Figure 7, GPT-6-Astra) shows the same task going from 27.0 minutes for one agent to 20.9 for two and 7.5 for four.

## Results

Terminal-Bench 4.0 and DeepSWE v1.1 are each cut to 10 long tasks, three runs each. Both frontier models run at `xhigh` reasoning effort, and DeLM is built on Codex for GPT-6-Astra and on Claude Code for Claude Opus 5.5.

| Terminal-Bench 4.0 | Accuracy (%) | Latency (min) | Cost per task |
|---|---|---|---|
| Codex | 71.67 ± 11.55 | 26.91 | \$9.01 |
| Codex, native subagents | 71.67 ± 11.69 | 20.04 | \$25.80 |
| AOrchestra (on GPT-6-Astra) | 70.00 ± 5.00 | 25.78 | \$11.94 |
| DeLM, $n=2$ (GPT) | 85.00 ± 13.23 | 17.47 | \$13.65 |
| DeLM, $n=4$ (GPT) | 81.67 ± 12.33 | 13.16 | \$23.90 |
| Claude Code | 81.67 ± 2.89 | 130.75 | \$20.31 |
| Claude Code, native subagents | 80.00 ± 5.00 | 138.58 | \$30.88 |
| AOrchestra (on Opus 5.5) | 76.67 ± 5.77 | 157.21 | \$24.22 |
| DeLM, $n=2$ (Opus) | 93.33 ± 3.33 | 64.77 | \$17.91 |
| DeLM, $n=4$ (Opus) | 89.17 ± 5.20 | 52.51 | \$29.98 |

| DeepSWE v1.1 | Accuracy (%) | Latency (min) | Cost per task |
|---|---|---|---|
| Codex | 88.33 | 16.57 | \$9.40 |
| Codex, native subagents | 90.00 | 15.76 | \$24.97 |
| AOrchestra (on GPT-6-Astra) | 83.33 | 18.31 | \$10.74 |
| DeLM, $n=2$ / $n=4$ (GPT) | 98.33 / 90.00 | 13.29 / 12.37 | \$16.83 / \$30.87 |
| Claude Code | 71.67 | 49.58 | \$12.01 |
| Claude Code, native subagents | 50.00 | 57.46 | \$19.83 |
| AOrchestra (on Opus 5.5) | 73.33 | 47.32 | \$12.11 |
| DeLM, $n=2$ / $n=4$ (Opus) | 88.33 / 90.83 | 32.98 / 31.61 | \$12.15 / \$24.49 |

Speedup is the ratio of wall-clock times, $S = T_{\text{single}} / T_{\text{system}}$, with time measured from the first API call to the last generated token. For two agents on Claude Opus 5.5 that is $130.75 / 64.77 = 2.02$.

On SWE-bench Verified with Gemini 3 Flash, DeLM (built on AOrchestra's harness here) scores 63.72% with two agents and 66.08% with four, against 55.26% for AOrchestra, the best baseline. It is 2.12× faster than Claude Code, the slowest system in that table, and 1.47× faster than AOrchestra.

With the cheaper DeepSeek-V4.1-Flash on DeepSWE, two DeLM agents go from 76.67% to 88.33% and from 27.67 to 22.25 minutes against plain Codex. That matches single-agent GPT-6-Astra accuracy at about 1/28 of the cost per task (\$0.33 against \$9.40), though it is slower than GPT-6-Astra.

On ProgramBench, rebuilding a program from its binary, four DeLM agents end a 120-minute budget at 53.28% hidden-test pass rate on `ctags` and 50.00% on `pandoc`, against 34.32% and 30.09% for Claude Code. That is two tasks, with no error bars and no cost.

### Read cost per task, not cost per submission

The paper also reports cost per submission,

$$
c_{\text{sub}} = \frac{c_{\text{task}}}{n},
$$

since each agent submits a solution that is scored on its own. For four agents on GPT-6-Astra that is $\$23.90 / 4 = \$5.97$, the cheapest number in the GPT block.

![Bar chart for Terminal-Bench 4.0 with GPT-6-Astra comparing cost per task and cost per submission: DeLM lowers the second sharply but not the first](/imgs/blogs/decentralized-multi-agent-shared-context-2.webp)

A user who wants one patch pays the full cost per task. By that measure two DeLM agents on GPT-6-Astra cost 1.5× as much as Codex on Terminal-Bench and 1.8× as much on DeepSWE. They are cheaper than the native-subagent baselines, and on Claude Opus 5.5 they cost less than or about the same as one Claude Code run. The paper's limitations section does say cost per task can be higher.

The communication itself is small. The shared context ends under 15K tokens on average, and reading it accounts for 1.7% to 3.7% of total cost with Claude and 7.7% to 17.7% with GPT-6-Astra.

## What the ablation shows, and what it does not

The ablation removes one mechanism at a time from the two-agent system on Terminal-Bench 4.0: early sharing (publish only when a subtask is complete), peer status (hide owners and session states), or the shared context (replace it with direct messages).

![Figure 6 of Mao et al. (2026): each ablated variant falls back to about 1x speedup while losing at most a few points of accuracy](/imgs/blogs/decentralized-multi-agent-shared-context-fig4.webp)

The speed result is clean. Full DeLM runs at 1.54× on GPT-6-Astra and 2.02× on Claude Opus 5.5. Every ablated variant lands between 0.82× and 1.09×. Removing peer status hurts speed most (0.87× and 0.82×), since agents claim overlapping work and notice late. Removing early sharing gives 0.98× and 0.93×, because dependent work must wait for a finished subtask. Direct messaging gives 1.09× and 1.03×.

The accuracy result is a different story. The largest drops are 3.0 points (no shared context, GPT) and 3.3 points (no peer status, Claude). On 10 tasks, with the main table's standard deviations reaching 13 points, I would not separate that from noise.

![Bars showing that on both models the worst ablated two-agent variant stays 8 to 10 points above the single-agent harness while sitting only about 3 points below full DeLM](/imgs/blogs/decentralized-multi-agent-shared-context-3.webp)

So the worst ablated variant still beats the single agent by roughly 10 points on GPT and 8 on Claude. The paper's conclusion that the gains come from coordination rather than parallelism alone is well supported **for latency**. It is not supported for accuracy, because none of the variants removes whatever produces most of the accuracy gain.

## Critique

**What is strong.** The design is small enough to copy: two data structures, three entry types, a claim rule. The traces are concrete. In one `wdm-design` run, agent 1 saw that agent 3 had claimed the same five port parameters, killed its own search and went back to material tuning, with nobody re-planning. On the long-task benchmarks DeLM is built on the same harness and model as the single-agent and native-subagent baselines, and results come with three-run deviations.

**The prompt is a confound.** The paper says that because the base model matches, "the only difference between them is how agents coordinate". Appendix E suggests otherwise. The DeLM prompt includes general solving advice: choose the complete first-call path before fixing interfaces on performance-constrained work, derive checks from the original task, compare against matched references, never submit with a known failure. That advice could raise accuracy with one agent and no board. The subagent baselines are described as getting one extra sentence.

**"Every setting" has a tie.** The abstract says DeLM is more accurate and faster than the baselines in every setting. With GPT-6-Astra on DeepSWE, four DeLM agents score 90.00%, exactly equal to Codex with subagents. Two agents do win there.

**The accuracy grid is unexplained.** Ten tasks times three runs gives 30 binary outcomes, so an accuracy should be a multiple of 3.33. Several single-agent rows are not, for example Codex at 71.67 and 88.33 and Claude Code at 81.67. DeLM with two agents has 60 submissions, which would explain its values. The paper does not say whether baselines ran more trials or used partial credit, nor how per-agent scores are combined.

**Task selection.** Tasks were picked by how long Codex with GPT-6-Astra took on them (at least 10 minutes), so these numbers say little about short ones.

**A baseline collapse with an infrastructure cause.** Claude Code with subagents falls from 71.67% to 50.00% on DeepSWE. The authors attribute most failures to empty patches or timeouts, often where the main agent was waiting on sub-agents cut off by the CLI's idle limit (600 seconds by default) or was stuck in extra review rounds. That is real product behaviour, but it is weak evidence about centralized coordination in general.

**More agents is not more accurate.** Going from two to four agents raises speedup on Terminal-Bench to 2.05× and 2.49× while accuracy falls 3 to 4 points. On DeepSWE with GPT-6-Astra it falls 8.3, though with Claude it rises 2.5. The authors' explanation for the drop is that each agent assembles more of its solution from peers' parts, so one shared defect spreads.

**What would change my mind.** A single agent given DeLM's prompt minus the board commands, and independent agents given the same prompt, on the same tasks. If full DeLM still led by close to 10 points, I would credit the coordination layer with the accuracy gain as well as the speed.

## Where it sits

The ancestor is the blackboard architecture of systems such as Hearsay-II from 1980. The recent LLM blackboards the paper cites keep a control agent in the loop; DeLM drops it.

The authors also test a limit. On the aggregation benchmark OOLONG with GPT-5, DeLM (53.3%) trails Recursive Language Models (56.0%), which keep data in a code REPL, while a hybrid reaches 64.0%. Prose entries are a poor place to count things. See the [close reading of RLMs](/blog/paper-reading/ai-agent/recursive-language-models-context-as-a-repl-variable).

Nearby on this site: [STORM](/blog/paper-reading/ai-agent/storm-shared-workspace-for-multi-agent-collaboration) rejects stale writes to a shared workspace, and [full visibility in swarms](/blog/paper-reading/ai-agent/full-visibility-makes-agent-swarms-converge-prematurely) shows how seeing everything can herd agents.

## References

- Mao, Gu, Chauhan, Zhang, Kang, Mirhoseini. *Decentralized Multi-Agent Systems with Shared Context*. arXiv 2606.10662v3, 2026 (preprint, not peer reviewed): https://arxiv.org/abs/2606.10662
- Project page and code, as given in the paper: https://yuzhenmao.github.io/DeLM/
- [STORM: a shared workspace for multi-agent collaboration](/blog/paper-reading/ai-agent/storm-shared-workspace-for-multi-agent-collaboration)
- [Full visibility makes agent swarms converge prematurely](/blog/paper-reading/ai-agent/full-visibility-makes-agent-swarms-converge-prematurely)
- [Towards a science of scaling agent systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems)
