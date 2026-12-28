---
title: "STORM: One Shared Workspace for Many Coding Agents, With Version Checks on Every Write"
date: "2026-12-28"
description: "How STORM rejects stale writes from parallel coding agents, what its own tables say about where the gain comes from, and which claims do not survive a recount."
tags: ["paper-reading", "agent", "multi-agent", "storm", "state-management", "concurrency-control", "coding-agents", "git-worktree"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "Multi-agent Collaboration with State Management"
  authors: "Mengyang Liu, Taozhi Chen, Zhenhua Xu, Xue Jiang, Yihong Dong"
  venue: "arXiv 2605.20563v1 (preprint, May 2026)"
  url: "https://arxiv.org/abs/2605.20563"
---

> [!tldr]
> - **Claim.** Parallel coding agents should not each get a git worktree and merge at the end. Put them in one directory and reject any write whose author has a stale view of a file it read.
> - **Headline.** With Claude Sonnet 4.6 on Commit0-Lite, the mean per-repository pass rate is 82.5 for STORM against 63.8 for GitWorktree and 66.4 for a single agent.
> - **The surprise.** The paper's own ablation shows that STORM without its code comments scores 26.6 weighted, barely above GitWorktree at 24.6. With comments it scores 46.2.
> - **Where it breaks.** On the per-repository mean, STORM is below a single agent for two of the three models tested. File-level checks also cannot catch a change that lands after a dependent edit was already accepted.

This is an arXiv preprint, version 1, dated 19 May 2026. I found no sign of peer review in the listing or the PDF, so read the numbers as the authors' own.

## The problem: isolation only postpones the argument

Several agents work on one repository. Engineer A implements `core.py`, which calls a helper in `utils.py`. Engineer B, at the same time, is rewriting that helper. A's code was correct against the file it read, and that file no longer exists.

The common fix is to give each agent its own git worktree (a second checkout of the same repository on its own branch) and merge afterwards. Nobody overwrites anybody. The cost arrives at merge time, after both agents have committed to their designs. A textual conflict is easy to see. A *semantic* conflict, where each branch works alone and the combination breaks, gives git nothing to flag.

The authors treat this as a state management problem. Their argument is that an agent does not need a frozen copy of the whole repository. It only needs the files it has actually read to stay unchanged while it reasons. They call this **local state consistency**, and the system that enforces it **STORM** (STate-ORiented Management).

![Figure 1 from Liu et al. (2026): a manager delegates to parallel engineers whose reads and writes pass through the STORM manager into one shared workspace](/imgs/blogs/storm-shared-workspace-for-multi-agent-collaboration-fig1.webp)

*Figure 1 of the paper.* One manager scans the repository, splits the work, reviews diffs, runs tests, and is the only one allowed to commit. Engineers never message each other. Everything they know about one another comes through files.

## Technique 1: local state consistency

**The idea in plain words.** Think of editing a shared spreadsheet where you copied three cells into your head, did some arithmetic, and now want to type the answer. Your answer is safe if those three cells still hold what you read. Changes elsewhere in the sheet are irrelevant.

**The formal version.** The workspace is a set of versioned files $W = \{(f, v_f) \mid f \in F\}$, where $F$ is the set of file paths and $v_f$ is an integer version that increases on every accepted write. The manager $M$ turns a task $T$ into assignments:

$$
M : T \longrightarrow \{(\tau_i, F_i, a_i)\}_{i=1}^{k}, \qquad F_i \cap F_j = \emptyset \;\; \text{for } i \neq j
$$

Here $a_i$ is engineer $i$, $\tau_i$ its sub-task, $F_i$ its primary file set, and $k$ the number of engineers. Disjoint primary sets reduce collisions but do not remove them, because agents still read and sometimes edit shared utilities.

While it works, each agent accumulates a **read snapshot**, the list of everything it has looked at and the version it saw:

$$
S_i = \{(g, v_g^{obs}) \mid a_i \text{ has read } g\}
$$

A write from $a_i$ is accepted only if nothing in that list has moved:

$$
\forall (g, v_g^{obs}) \in S_i : \; v_g^{obs} = v_g^{cur}
$$

where $v_g^{cur}$ is the version on disk at write time. If it holds, the write is applied atomically and $v_f \leftarrow v_f + 1$. If it fails, there are two cases. A **direct conflict** means the target file itself moved. A **stale dependency** means some other file the agent read has moved, so its reasoning may rest on old context.

**A worked case.** A reads `utils.py` at version 3 and `core.py` at version 5. B then writes `utils.py`, which becomes version 4. A now tries to write `core.py`. The target is still at version 5, so a per-file check would pass. STORM's check covers the whole snapshot, sees $3 \neq 4$, and rejects.

![Timeline in which engineer B bumps utils.py to version 4 and engineer A's write to the unchanged core.py is then rejected, succeeding on retry](/imgs/blogs/storm-shared-workspace-for-multi-agent-collaboration-1.webp)

**Why it works, and what it costs.** The check is conservative: any read file counts, whether or not the edit depended on it. The snapshot only grows as an agent explores. As my own illustration (the paper reports no such figure), suppose each of $n$ read files independently changes during a reasoning window with probability $p$. The chance of rejection is $1 - (1-p)^n$. At $p = 0.05$, three files give 14.3 percent and ten files give 40.1 percent. Real changes are not independent, so treat this as the shape of the curve only.

## Technique 2: write-time conflict control

This is **optimistic concurrency control**, the database idea from Kung and Robinson (1981) that the paper cites: let everyone proceed without locks, validate at the moment of writing, and make the loser retry. It pays off when most concurrent work does not collide.

The mechanism has four parts.

1. Every `file_editor` read returns the content together with the file's version, which starts at 1.
2. Every write declares the version it expects. STORM compares the agent's full snapshot with the current workspace.
3. On rejection the agent gets the target file's current content, a unified diff of what changed since its last read (for direct conflicts), and a list of stale dependencies with their version deltas.
4. The rejected agent receives a short **reservation** on the target file, so two agents cannot keep invalidating each other in a loop. Figure 1 puts the limit at 30 seconds.

In pseudocode, with one detail of my own marked:

```python
def write(agent, path, new_text, expected_version):
    if reserved_by_other(path, agent):
        return reject("reserved")
    stale = {g: (seen, version[g])
             for g, seen in snapshot[agent].items()
             if seen != version[g]}
    if expected_version != version[path] or stale:
        reserve(path, agent)          # short exclusive window
        return reject(current=read(path), stale=stale)
    disk[path] = new_text             # must be atomic with the check
    version[path] += 1
    snapshot[agent][path] = version[path]   # my assumption
```

The paper leaves one question open. The rejection returns the current content of the *target*, but for stale dependencies it lists version deltas, and it says the agent need not re-read every file. If the snapshot is marked current for a dependency the model never re-read, the next write passes the check while the model still believes the old contents. The text does not say how $S_i$ is refreshed.

### The case the check cannot see

Validation runs when a write happens. It does not watch an edit after it lands. Suppose A reads `utils.py`, writes `core.py` against it, and is accepted. B, who never read `core.py`, then changes the return type in `utils.py`. B's snapshot is current, so B is accepted too. Both writes satisfy the validity condition and the tree is broken.

![Three snapshots of the workspace showing two accepted writes that leave core.py indexing a list after utils.py started returning a dict](/imgs/blogs/storm-shared-workspace-for-multi-agent-collaboration-2.webp)

This is my analysis rather than the paper's wording, but the authors concede the general point in their failure analysis: STORM ensures accepted writes are based on current state, and cannot guarantee that independently accepted edits compose. Tests and the manager's review have to catch the rest.

Their limitations section adds three more gaps. Shell writes (`sed`, `echo >`, scripts) bypass the `file_editor` tool and are only detected after the fact. Concurrent shell commands are not serialized. And because tracking is per file, two agents editing different functions in one module still collide, which turns files like `__init__.py` into queues.

## Technique 3: intent annotations

Version numbers say *that* something changed, not *why*. So engineers are told to put a one-line comment with their ID above every block they add or change:

```python
# engineer_1: validate numeric inputs before summing
def add(a, b):
    if not isinstance(a, (int, float)):
        raise TypeError("a must be numeric")
    return a + b
```

The next agent to read the file sees who did what. Engineers keep other agents' comments unless their task requires changing that block. It is a sticky note left on the work itself, with no message bus and no new protocol. The convention is injected into each engineer's system prompt.

It sounds like the minor feature. Table 9 of the paper says otherwise. Here are its two rows next to the GitWorktree row from Table 1, all on Commit0-Lite with Sonnet 4.6 and four engineers:

| Configuration | Weighted pass rate | Mean per-repository pass rate |
| --- | --- | --- |
| GitWorktree | 24.6 | 63.8 |
| STORM, no annotation | 26.6 | 70.9 |
| STORM, with annotation | 46.2 | 82.5 |

![Bars showing weighted pass rate 24.6, 26.6, 46.2 and macro pass rate 63.8, 70.9, 82.5 for GitWorktree, shared tree with version check, and added intent comments](/imgs/blogs/storm-shared-workspace-for-multi-agent-collaboration-3.webp)

Going from worktrees to a shared tree with version checks adds 2.0 weighted points and 7.1 mean points. Turning comments on adds a further 19.6 and 11.6. Of the total gain over GitWorktree, comments account for 19.6 of 21.6 weighted points (91 percent) and 11.6 of 18.7 mean points (62 percent).

That split depends on the order of the steps, and the missing ablation is obvious: **GitWorktree with the same comment convention**. Comments are a prompt change that any multi-agent setup could adopt. Comments in an isolated branch cannot be seen live, so the two features may only work together. The paper does not test it either way.

## The experimental setup

Two benchmarks are used. **Commit0-Lite** is 16 Python libraries with their implementations stubbed out and tests intact. Two scores come from it: a weighted pass rate (all tests passed over all tests, so large repositories dominate) and a mean per-repository pass rate. **PaperBench Code-Dev** is 20 ICML 2024 papers to re-implement, graded by a Sonnet 4.6 judge on code criteria only, with no experiment execution.

The single agent gets 100 iterations. The multi-agent runs get a manager with 50 and engineers with 80 each, plus one retry round. Commit0 uses four engineers and PaperBench uses two. Everything runs on OpenHands.

So the arms do not have equal budgets. The single-agent comparison mixes the coordination method with several times the compute. The GitWorktree comparison is the fair one.

## Results

| Model and method | Commit0 weighted | Commit0 mean | PaperBench |
| --- | --- | --- | --- |
| Sonnet 4.6, single | 20.7 | 66.4 | 68.7 |
| Sonnet 4.6, GitWorktree | 24.6 | 63.8 | 72.7 |
| Sonnet 4.6, STORM | 46.2 | 82.5 | 74.1 |
| Qwen 3.6 Plus, single | 34.0 | 75.3 | 47.7 |
| Qwen 3.6 Plus, GitWorktree | 16.7 | 57.4 | 51.6 |
| Qwen 3.6 Plus, STORM | 61.4 | 70.5 | 55.0 |
| DeepSeek V4 Pro, single | 26.8 | 65.2 | 62.9 |
| DeepSeek V4 Pro, GitWorktree | 18.5 | 44.0 | 55.8 |
| DeepSeek V4 Pro, STORM | 32.3 | 63.2 | 66.5 |

STORM beats GitWorktree in every one of these nine comparisons, and that is the result I would keep. The comparison with a single agent is weaker than the text suggests. The introduction reports similar gains on DeepSeek and Qwen, but on the mean per-repository score STORM is **below** the single agent for both.

![Single agent against STORM for three models, with STORM above on weighted score everywhere and below on mean score for Qwen and DeepSeek](/imgs/blogs/storm-shared-workspace-for-multi-agent-collaboration-4.webp)

The two scores disagree because of weighting. A large gain on one repository with thousands of tests moves the weighted score far more than several losses on small ones.

Even for Sonnet, where the mean gain is large, it is uneven. Against the single agent STORM is higher on 7 repositories, tied on 8 and lower on 1. That one is `chardet`, which drops from 99.7 to 22.1. The big wins include `marshmallow` (0.0 to 82.3), `imapclient` (9.7 to 89.1) and `jinja` (0.0 to 47.1).

### Scaling to eight engineers

![Figure 2 from Liu et al. (2026): score, average cost per repository and average time per repository as the maximum number of engineers grows from 1 to 8](/imgs/blogs/storm-shared-workspace-for-multi-agent-collaboration-fig2.webp)

*Figure 2 of the paper.* Raising the cap from 2 to 8 moves the weighted score from 38.2 to 69.7 and the mean from 71.3 to 87.1. The manager does not always use the cap: it deploys 2.0, 3.6 and 6.4 engineers on average. Total cost goes from \$199 to \$292 to \$429, which is \$5.2, \$6.3 and \$6.2 per weighted point.

Time per repository stays near 50 minutes across 2, 4 and 8. The single-agent bar is 23.8 minutes, so parallel engineers did not make runs faster than one agent. They bought score with money and time.

### Conflicts and coupling

![Figure 3 from Liu et al. (2026): conflict events per run, pass rate by repository coupling stratum, and task overlap as the engineer count grows](/imgs/blogs/storm-shared-workspace-for-multi-agent-collaboration-fig3.webp)

*Figure 3 of the paper.* Panel (b) is the most striking: on high-coupling repositories GitWorktree falls to 36.3 while STORM holds 70.9, with the single agent at 59.5. The coupling score is a proxy built partly from rejection evidence, and the paper does not list which repositories fall in which bucket.

Panel (a) shows GitWorktree with 0.12 late conflict events per run against 0.94 and 2.94 early ones for STORM with 4 and 8 engineers. STORM surfaces many *more* conflict events in total. Part of that is earlier detection, and part may be conflicts that sharing a tree creates, plus rejections from files that never mattered. The reviewed-write figures point the same way: at 91.8, 81.2 and 67.1 percent acceptance on 3.81, 6.00 and 10.25 attempts, I get about 0.31, 1.13 and 3.37 rejected attempts per run.

## What a recount turns up

I recomputed the aggregates from the per-repository and per-paper tables (Tables 3 to 8). Most match. These do not.

- **PaperBench Combined scores.** "Combined" takes the best of the single-agent and multi-agent result for each task. Taking that per-paper maximum, GitWorktree-Combined is 77.6, 57.9 and 66.2 for Sonnet, Qwen and DeepSeek, not the reported 76.6, 55.4 and 60.8. STORM-Combined is 78.2, 58.6 and 71.2 against a reported 78.2, 57.0 and 68.3. On Sonnet the gap between the two is 0.6 points, not 1.6.
- **Win counts.** The appendix says STORM leads on 11 PaperBench papers, GitWorktree on 6 and the single agent on 3. Table 6 gives 11, 5 and 4.
- **Time efficiency.** The text says STORM beats GitWorktree on time efficiency for all models. For Sonnet on PaperBench, Table 1 has 24.1 against 22.5, where lower is better.
- **Worst baseline.** The text says GitWorktree drops up to 18 points below the single agent. The DeepSeek mean drops 21.2, from 65.2 to 44.0.
- **Cost columns.** For Qwen and DeepSeek on PaperBench, Table 1's cost-per-point values are about five times what the per-paper costs in Tables 7 and 8 produce. For Sonnet STORM, Table 6 sums to 11.4 dollars per point, not 12.6, and lists one paper at a cost of 0.00.
- **Figures against tables.** Figure 2 gives the four-engineer run as 46.4 and 83.3, while Table 1 says 46.2 and 82.5.
- **Method description.** The appendix says PaperBench is reported only on Sonnet agents because of cost, yet Tables 7 and 8 report Qwen and DeepSeek. The formula requires disjoint file sets, while the manager prompt allows splitting one large file by function.

I could not recompute the weighted scores, because the paper does not list test counts per repository.

## Critique

**What is strong.** The problem is real and the design is small: a version counter, a read set, a structured rejection. It sits under the tool layer, so it should fit other orchestrators, although the paper demonstrates only its own manager-engineer protocol. Publishing per-task tables is what made the recount possible.

**What is weak.** The headline is mostly one model. No run counts, seeds or error bars are reported, and agent runs vary a lot. The Combined rows pick the winner per task using the grader, which you cannot do in deployment without a trustworthy verifier, so 87.6 and 78.2 are ceilings for a two-system ensemble. They are not STORM's scores.

**What is missing.** GitWorktree with intent comments. STORM checking only the target file, to see whether validating the whole read set earns its false rejections. A single agent given the multi-agent budget.

**What would change my mind.** If GitWorktree with the same comments reached about the same score as STORM over several seeds, the version layer would not be the story. If it stayed near 25 weighted, and target-only checking did clearly worse than full-snapshot checking, I would accept the paper's central claim as stated.

For a system you are building today, my reading is this. A read-set check at write time is cheap and worth adding to any shared-directory setup. Have agents label their edits. Keep a test run after the last write, because the check will not see the pair of accepted edits that do not compose.

## References

- Mengyang Liu, Taozhi Chen, Zhenhua Xu, Xue Jiang, Yihong Dong. [Multi-agent Collaboration with State Management](https://arxiv.org/abs/2605.20563). arXiv:2605.20563v1, 2026.
- Code, as linked by the authors: [github.com/dreamyang-liu/STORM](https://github.com/dreamyang-liu/STORM). I did not review it.
- H. T. Kung and J. T. Robinson. On optimistic methods for concurrency control. ACM TODS 6(2), 1981 (as cited by the paper).
- Related posts: [why multi-agent LLM systems fail](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast), [a science of scaling agent systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems), [multi-agent collaboration via evolving orchestration](/blog/paper-reading/ai-agent/multi-agent-collaboration-via-evolving-orchestration).
