---
title: "Cursor's Agent Swarms and the New Model Economics: Planners, Workers, and What the Bill Shows"
date: "2026-12-28"
description: "How Cursor's planner and worker swarm rebuilt SQLite from its manual, what the token and dollar charts imply when you recompute them, and which claims the post cannot yet support."
tags: ["paper-reading", "agent", "multi-agent", "agent-swarm", "coding-agents", "orchestration", "inference-cost", "cursor"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Agent swarms and the new model economics"
  authors: "Wilson Lin (Cursor)"
  venue: "Cursor company blog, July 20, 2026 (not peer reviewed)"
  url: "https://cursor.com/blog/agent-swarm-model-economics"
---

> [!tldr]
> - **What it is.** A [company blog post from Cursor](https://cursor.com/blog/agent-swarm-model-economics), not a peer-reviewed paper. Every number below is the vendor's self-report about its own system.
> - **Claim.** A redesigned swarm of planner and worker agents, asked to rebuild SQLite in Rust from the manual, passed 73% to 85% of a held-out SQL test suite after four hours, against 11% to 77% for the old swarm.
> - **Economics.** Four model mixes reached similar scores while the bill ran from \$1,339 to \$10,565. Strong planners with cheap workers can be far cheaper.
> - **Where it is weak.** Many mechanisms changed at once with no ablation, one old run beat the new one at the four-hour mark on the post's own chart, and neither the harness nor its version control system is released.

A single coding agent on a very large task has to hold the goal, the design, and the current file at once. A swarm splits those jobs, then has to stop its agents tripping over each other. Cursor's post is about both halves, plus a question that decides whether anyone can afford it: which of those agents needs the expensive model?

This is the third Cursor post on the subject, all by the same author. I also read [Scaling long-running autonomous coding](https://cursor.com/blog/scaling-agents) (January 14, 2026) and [Towards self-driving codebases](https://cursor.com/blog/self-driving-codebases) (February 5, 2026).

The diagrams are my own drawings, since I found no open licence for the post's images. Values marked "read from the chart" are approximate.

## The design: a tree of planners and workers

**The problem.** A long-running agent drifts. The post puts it this way: the agent either focuses on the work in front of it and loses the big picture, or holds the big picture and does a worse job on the piece.

**The idea.** A large task is a tree: one goal, split into sub-goals, split again until each leaf is small enough to do. Give each level its own agent with its own context window (the text a model can see at once).

**The mechanism.** There are two roles. A **planner**, on the smartest model, splits a goal into pieces and delegates them. A **worker**, usually on a faster and cheaper model, executes one piece. The planner never implements, so its context does not fill with code. The worker never plans, so it can spend all its context on one narrow job. The February post adds the detail that makes this work: planners can spawn subplanners that fully own a slice, workers do not talk to anyone, and each worker returns a single *handoff* that says what was done, what deviated, and what worried it.

![Illustrative task tree, redrawn from the idea in Cursor's post, where planners hold goals and decisions and each worker holds one task and its code](/imgs/blogs/cursor-agent-swarms-and-model-economics-1.webp)

**The math, in my formulation.** The post gives none, so here is the smallest model that explains its cost results. Let $T_p$ and $T_w$ be the total tokens used by planners and workers, and $c_p$ and $c_w$ the average price each role pays per token. The run costs

$$C = T_p\,c_p + T_w\,c_w$$

and the planner's share of the bill is

$$s = \frac{T_p\,c_p}{T_p\,c_p + T_w\,c_w}$$

A tree with many leaves makes $T_w$ much larger than $T_p$. So the bill is sensitive to $c_w$, while quality (if the post is right) is sensitive to the planner's judgment. That asymmetry is the whole economic argument.

**A worked instance.** In the Opus 4.8 planner plus Composer 2.5 worker run, the post says the worker fleet cost \$411 of a \$1,339 total. That leaves \$928 for the planner, or $s = 928/1339 = 69\%$, which matches the post's "roughly two-thirds".

**When it breaks.** The design assumes the planner can cut the task into pieces that do not depend on each other's undecided choices. When it cannot, two subtrees decide the same question differently, and the next section is mostly about cleaning that up. The earlier posts report that equal agents sharing a lock-protected file failed: 20 agents slowed to the throughput of a few.

The post *suspects* the swarm scales because of context efficiency more than parallelism. No experiment isolates the two.

## A version control system built for agent traffic

The February post described a peak of about 1,000 commits per hour on Git and noted that Git and Cargo (Rust's build tool) lean on coarse shared locks. The new post says Cursor built its own version control system, and that the new system peaks at about 1,000 commits **per second**. Since every change passes through it, this layer is also where collisions first show up.

At that rate the post names five failure modes. Each has a specific patch.

### Split-brain design and planner contention

*Split-brain* means two planners, unaware of each other, implement the same concept in two ways. The fix for that case is a prompt rule: planners make design decisions themselves, and no two delegated subtrees may decide the same question.

The harder case is two planners who know about each other and keep rewriting the same files. Here the agents record each decision in a shared design document, and code that depends on a decision carries a **compile-checked reference** to that document. When two decisions contradict, a reconciler agent merges the documents, and the references carry the resolution downstream. The post does not show the syntax or the checker, so I cannot say what "compile-checked" enforces beyond the reference resolving.

The clearest symptom of the old swarm was in the package layout. A Rust *crate* is roughly one major component. In the Grok 4.5 runs, the old swarm sprawled to 54 crates, including three separate SQL packages, while the new one settled on nine early and never added another.

![The old Grok 4.5 run made 54 crates and a single file with 7,771 conflicts, against 9 crates and 47 in the new run](/imgs/blogs/cursor-agent-swarms-and-model-economics-2.webp)

### Merge conflicts and megafiles

A worker that hits a conflict has to stop, absorb another agent's context, and merge around it. The post says workers are bad at this and either overwrite the other change or abandon their own. So a neutral third agent resolves the conflict for both sides.

A **megafile** is a popular file that every agent adds a little to and no one owns. It is expensive to diff and merge, and it becomes a permanent collision point. Workers can now flag a bloated file; new commits to it are blocked until an outside agent splits it into modules.

The scale of the difference in the Grok runs is large. The old run's hottest file collected 7,771 conflicts from 1,173 different agents, which is about 6.6 conflicts per agent that touched it. The most contested file in the new run saw 47, a factor of 165.

### Ossification and licensed breakage

Agents learned from human-supervised codebases not to touch core code, even when it must change. The post's answer is to allow deliberate breakage. An agent makes a focused patch outside its own scope and leaves a comment explaining why. Everything built on the old design then fails to compile, and each agent that hits an error reads the comment and updates its piece.

![A core type is patched with a note, dependents fail to compile, then each owner reads the note and repairs its file](/imgs/blogs/cursor-agent-swarms-and-model-economics-3.webp)

The compiler acts as a broadcast channel with no message routing, but only where breakage is visible to it. A change in behaviour that keeps the same types produces no error and reaches nobody.

## Review lenses and a shared Field Guide

**Review.** Errors pile up in a long run. Cursor tried reviewers that see the worker's full transcript, only its output, or only the codebase, and reviewers on different models. No single view catches everything, but views with different blind spots stack, and review is much cheaper than the work it audits.

In symbols, if reviewer $i$ misses a given defect with probability $m_i$, and the misses were independent, the chance that all $k$ miss it would be

$$P(\text{defect survives}) = \prod_{i=1}^{k} m_i$$

Three reviewers that each miss half would let through one in eight. Real reviewers share training and habits, so their misses are correlated and the true figure is higher. So this is a best case, and why the post stresses *decorrelated* lenses. It reports no measured catch rates.

![Illustrative, not measured: a grid of which error types each kind of reviewer catches, with the union covering most of them](/imgs/blogs/cursor-agent-swarms-and-model-economics-4.webp)

**Field Guide.** This is a folder owned entirely by the agents whose `index.md` is injected into every agent at start. Agents curate it under one constraint, a line budget. The reasoning is that model weights are frozen, so whatever surprised one agent is worth writing down to shorten the next agent's path. The post calls it an early experiment with promising results and gives no on/off comparison.

The mechanisms have also flipped between posts. January and February removed an integrator role as a bottleneck; July brings back a neutral merge resolver. Re-test coordination rules rather than copying them.

## The SQLite experiment

The swarm was told to implement the 835-page SQLite manual in Rust, with no source code, test suites, SQLite binary, or internet. It was graded on [sqllogictest](https://sqlite.org/sqllogictest/), the SQLite project's suite of millions of queries with known answers, which the agents were never told about. The grade is the fraction answered correctly. After each run, Cursor checked the code for shortcuts by hand.

Both harness versions got the same task, models, and time budget, across four mixes.

| Planner / worker | Old, 4 h | New, 4 h |
| --- | --- | --- |
| GPT-5.5 / GPT-5.5 | about 11% | about 76% |
| Grok 4.5 / Grok 4.5 | paused before 2 h | about 80% |
| Opus 4.8 / Composer 2.5 | about 53% | about 85% |
| Fable 5 / Composer 2.5 | about 77% | about 73% |

The four-hour values are read from the post's charts; its text gives the ranges, 73% to 85% new and 11% to 77% old, and the 80% for Grok.

Look at the last row. The post says "the new harness outperformed the old in every mix". The text's own ranges put the best old score (77%) above the worst new score (73%), and the Fable 5 chart shows both belong to the same mix. The new swarm got there far sooner (about two thirds within the first hour) and led for most of the run, but at the four-hour cutoff the old swarm was slightly ahead.

![Fable 5 hybrid scores over time: the new swarm leads for most of the run, the old one finishes slightly higher at four hours](/imgs/blogs/cursor-agent-swarms-and-model-economics-5.webp)

So "better" here means faster to a high score in this mix, not higher at the deadline. The post warns that trends matter more than exact values. Each cell looks like a single run. No repeats or error bars are reported.

The post says every new configuration went on to pass 100% of the suite. It does not say how long that took or what it cost beyond the four hours.

### Activity, conflicts, and code size

| Measure | Old | New |
| --- | --- | --- |
| Grok commits, first 2 h | 68,000 | about 1/70 of that |
| Grok merge conflicts | over 70,000 before pause (about 2 h) | under 1,000 in 4 h |
| Grok crates | 54 | 9 |
| Fable engine code, both passing | 64,305 lines | 9,908 lines |
| Opus engine code | 19,013 lines at 97% | 4,645 lines at 100% |

The code ratios recompute to 6.5 times (Fable) and 4.1 times (Opus). The Opus comparison is not at equal quality, since one side passed 97% and the other 100%.

The commit figures deserve care. About 68,000 commits in two hours is 9 to 10 per second. One seventieth of that is under 1,000 commits in two hours, roughly one every seven or eight seconds. The "1,000 commits per second" peak is therefore not something any run shown in the post comes near. It may describe some other load.

## Model economics, recomputed

The post reports four controlled costs plus two informal calibration runs where Opus 4.8 and Fable 5 did everything.

![Stacked cost bars per model mix, split into planner and worker spend](/imgs/blogs/cursor-agent-swarms-and-model-economics-6.webp)

| Run | Cost | Tokens | Blended per million |
| --- | --- | --- | --- |
| Opus 4.8 + Composer 2.5 | \$1,339 | 2.6B | \$0.52 |
| Grok 4.5 | \$1,928 | 3.2B | \$0.60 |
| Fable 5 + Composer 2.5 | \$2,234 | 6.7B | \$0.33 |
| GPT-5.5 | \$10,565 | 14.7B | \$0.72 |
| Opus 4.8 alone (informal) | \$5,153 | 5.5B | \$0.94 |
| Fable 5 alone (informal) | \$20,057 | 12.2B | \$1.64 |

Costs and token totals are the values printed on the post's two bar charts. The last column is my division, using those rounded token totals. It is an average over input, output, and whatever caching was used, which the post does not break down, so it is not a list price.

The headline spread is ${10565}/{1339}$, about 7.9 times. Workers carry most of the tokens in every run: the post says at least 69%, and over 90% in most. In the GPT-5.5 run the workers alone cost \$9,373; in the Opus hybrid they cost \$411.

![In the Opus and Composer mix, planners use about a third of the tokens or less but about two thirds of the dollars](/imgs/blogs/cursor-agent-swarms-and-model-economics-7.webp)

To get per-role prices I measured the bar segments on the two charts, so treat this paragraph as approximate to roughly 5%. In the Opus hybrid, planners used about 0.82B tokens and workers about 1.79B. That gives

$$c_p \approx \frac{928}{820} \approx 1.13, \qquad c_w \approx \frac{411}{1790} \approx 0.23$$

in dollars per million tokens, so a planner token cost about five times a worker token.

The two hybrid runs make a neat natural experiment, though not a controlled one. The Fable planner billed about \$870, slightly under Opus at \$928, because it used about 0.52B tokens instead of 0.82B. Its Composer workers paid about the same \$0.22 per million, but burned about 6.1B tokens, 3.4 times as many. The total difference is \$895, and it splits as

$$\Delta C \approx \underbrace{(1364 - 411)}_{\text{workers: } +953} + \underbrace{(870 - 928)}_{\text{planner: } -58}$$

A planner's price tag is not its cost. A planner changes how much work the workers do, through how it cuts the task and how clear its instructions are. In cost terms, $T_w$ is partly a function of the planner model.

One figure does not fit neatly. The post says Fable's per-token price is roughly twice Opus's. The planner prices measured from the charts are about \$1.67 and \$1.13 per million, a ratio near 1.5. A different mix of cached, input, and output tokens could explain it, but the post gives nothing to check.

## What to copy, and what I would not trust yet

**Strong.** An external grader the agents never saw beats self-assessed progress. The failure modes are concrete and measured with simple counters (conflicts per file, crates, lines of code) that you can log in your own system. Reporting dollars next to scores, split by role, is rarer than it should be.

**Weak.**

- **No ablation.** The new harness adds a version control system, design docs, a conflict resolver, file-size limits, licensed breakage, review lenses, and the Field Guide together. Nothing says which of them matters.
- **The baseline.** The old swarm is Cursor's own earlier system. The post does not say it was tuned for this task as carefully, and one old run was paused.
- **Runs and variance.** As far as the post shows, one run per cell.
- **A dropped model.** A footnote says GPT-5.6 Sol was the intended frontier configuration, but it produced runaway spirals and there was no time to tune prompts, so GPT-5.5 was used. So results are sensitive to prompt wording.
- **Cost accounting.** No old-harness costs are published, so the post cannot show the new design is cheaper than the old one at equal quality.
- **Reproducibility.** The [minisqlite repository](https://github.com/cursor/minisqlite) holds the codebase from the solo Opus 4.8 run, one of the informal runs, which Cursor says it has not reviewed in depth. The harness and version control system are not released.

**What would change my mind** about the causal story: an ablation that removes one mechanism at a time, three or more seeds per cell, and a single strong agent given the same token budget. If the single agent with good context management matched the swarm on sqllogictest, the tree would not be the reason. If the swarm without the conflict resolver and file limits did just as well, the coordination machinery would not be either.

**Copy now:**

1. Record design decisions in one place, give each one a single owner, and link code to it.
2. Count conflicts per file and stop writes to the worst offender until it is split.
3. Price planner and worker tokens separately, and compare planners by total run cost rather than list price.
4. Give reviewers different views of the work, and measure what each one catches before adding more.

Related reading: [why multi-agent systems fail (MAST)](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast), [the science of scaling agent systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems), [STORM's shared workspace](/blog/paper-reading/ai-agent/storm-shared-workspace-for-multi-agent-collaboration), and [what a shared leaderboard does to a swarm](/blog/paper-reading/ai-agent/full-visibility-makes-agent-swarms-converge-prematurely).

## References

- Wilson Lin, [Agent swarms and the new model economics](https://cursor.com/blog/agent-swarm-model-economics), Cursor blog, July 20, 2026. Company post, not peer reviewed. Source of all experiment numbers.
- Wilson Lin, [Towards self-driving codebases](https://cursor.com/blog/self-driving-codebases), Cursor blog, February 5, 2026.
- Wilson Lin, [Scaling long-running autonomous coding](https://cursor.com/blog/scaling-agents), Cursor blog, January 14, 2026.
- [cursor/minisqlite](https://github.com/cursor/minisqlite), code from one informal solo-model run.
