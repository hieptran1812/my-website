---
title: "MiMo Code: Writing Agent Memory Early and Checking the Claim of Done"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "How Xiaomi's terminal coding agent snapshots state before the context window fills, rebuilds from files, verifies stop conditions, and how far its numbers support that."
tags: ["paper-reading", "agent", "ai-agent", "mimo-code", "agent-memory", "context-management", "coding-agent", "verification"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "MiMo Code: Scaling Coding Agents to Long-Horizon Tasks"
  authors: "Xiaomi MiMo Team"
  venue: "Company blog, June 10, 2026 (not peer reviewed)"
  url: "https://mimo.xiaomi.com/blog/mimo-code-long-horizon"
---

> [!tldr]
> - **What it is.** MiMo Code is a terminal coding agent from Xiaomi's MiMo team, built on OpenCode and released under the MIT license. The source is a company blog post, not a peer-reviewed paper.
> - **Memory idea.** A separate writer subagent snapshots session state at roughly 20%, 45% and 70% of the context budget. Near the limit, the runtime throws the window away and rebuilds it from files.
> - **Completion idea.** When the agent tries to stop, an independent model call checks a user-written stop condition and sends back the gap if it is not met.
> - **Headline evidence.** With the same model (MiMo-V2.5-Pro), MiMo Code scores 5 to 6 points above Claude Code on three benchmarks.
> - **Where it stops.** No ablation, no run counts, and the benchmarks barely exercise the memory system that the post is mostly about.

A coding agent is a stateless model called in a loop. Whatever it "remembers" at step 150 is whatever the runtime chose to put in the prompt at step 150. For a ten-turn bug fix that choice is trivial: send the whole history. For a task with hundreds of steps it becomes the main engineering problem, because the history no longer fits, and long before it stops fitting the model starts to lose track of what it was told.

The [MiMo Code post](https://mimo.xiaomi.com/blog/mimo-code-long-horizon) organises its answer into computation (better single turns), memory (continuity inside a session) and evolution (learning across sessions). This article concentrates on early state extraction, context rebuild and the completion check.

## The loop underneath

![MiMo Code main-loop state machine: START leads to CALL_MODEL, the API response is checked for errors or streaming, the finish reason routes to tool execution, truncation, filtering or a stop, and a stop ends in FINAL or in a THINK_ONLY nudge that fails after a limit](/imgs/blogs/mimo-code-long-horizon-memory-fig1.webp)

*Figure 1 from the Xiaomi MiMo Team's post: the harness main-loop state machine.*

The figure shows an ordinary tool loop: call the model, classify why it stopped, run tools, append the observation, repeat. Neither the checkpoint writer nor the completion verifier appears in it, so the diagram alone does not say where they hook in.

## Why compaction alone is not enough

The common fix for a full window is compaction: summarise the old turns, drop the originals, continue. The post's objection is that repeated summarisation keeps reinforcing what is recent and weakening what is old, and that the agent has state but no way to look back on demand. It compares this to the dilemma of recurrent models such as Mamba, and concludes that what is needed is explicit storage and retrieval: decide what gets written to persistent structures, and when it is read back.

A second argument is separate from capacity. Even with a huge window, instruction following weakens as input grows, because tool output buries the constraints and intentions that should steer the next action.

The reason this matters over long runs is compounding. In my notation (not the post's), if each step independently goes wrong with probability $p$ and nothing ever corrects it, the chance that $n$ steps are all clean is

$$
P(\text{clean run}) = (1 - p)^{n}.
$$

As an illustration, $p = 0.005$ and $n = 200$ gives $0.995^{200} \approx 0.37$. Real agent errors are neither independent nor always fatal, so treat this as the shape of the problem rather than a measurement. Everything in the design is an attempt either to lower $p$ or to add a corrective signal.

## Extract early, rebuild late

The post calls the unit of work a **cycle**: a run of turns that gets checkpointed several times and ends in a **rebuild**, where the current window is discarded and a new one is seeded from files on disk. A logical session is a chain of cycles with no fixed length.

The timing is the interesting choice. The intuitive design waits until the window is nearly full and then compresses. The post argues this is backwards for two reasons. First, extraction quality drops at high utilisation, the "lost in the middle" effect, so you would be asking for your most important summary at the worst moment. Second, the extractor needs room to work: at 95% there is no space to think, at 30% there is plenty.

So checkpoints fire at roughly 20%, 45% and 70% of a configured budget $B$:

$$
T_k = \alpha_k B, \qquad \alpha = (0.20,\; 0.45,\; 0.70),
$$

where $T_k$ is the token count that triggers checkpoint $k$. For an illustrative $B = 200$K that is 40K, 90K and 140K. Each checkpoint is an incremental update of the previous one, never a one-shot summary. The rebuild near the top then has nothing urgent to compress: the structured record already exists.

![Line chart of context fill over two cycles with an illustrative 200K budget: writer snapshots at 40K, 90K and 140K marked in the first cycle, a rebuild at about 190K that drops the context to at most 65K, then a second climb](/imgs/blogs/mimo-code-long-horizon-memory-1.webp)

No experiment compares trigger schedules, so the three percentages are design choices, not measured optima.

### A writer that is not the worker

The obvious design is to have the main agent keep its own notes. The team reports that this does not hold up on long tasks: a model deep in a tricky debugging problem that must also maintain a structured log tends to do both worse. Their rule is that **the main agent does not maintain its own memory**. The runtime triggers an independent writer subagent that does not share the main agent's attention or token budget, and that runs concurrently while the main agent keeps working.

![Main agent loop with three checkpoint hexagons, each forking to a checkpoint-writer subagent that writes checkpoint.md, notes.md and MEMORY.md, with dashed links from MEMORY.md to Dream and a History Tool](/imgs/blogs/mimo-code-long-horizon-memory-fig2.webp)

*Figure 2 from the Xiaomi MiMo Team's post: the main loop and the checkpoint-writer subagent.*

The writer fills a fixed schema of 11 fields: current intent, next action, working constraints, task tree, current work, involved files, cross-task discoveries, errors and fixes, runtime state, design decisions, and miscellaneous notes. A fixed schema forces the extractor to state the next action every time, and it makes omissions visible to a person reading the file.

Each structured file has exactly one writer, which is the simplest way to avoid inconsistent state from concurrent writes, and write paths are enforced in code so the background writer is rejected if it goes elsewhere. The main agent gets read-only access, with one exception: it can append loose findings to `notes.md`. At the next checkpoint the writer routes those into the structured fields and clears the file. Read the figure with that in mind: its straight arrow into `notes.md` is the writer maintaining the file, and the main agent's append channel is not drawn.

### Four layers

The files form a hierarchy. `checkpoint.md` holds the working state of the current session. `MEMORY.md` holds durable project knowledge such as architecture decisions, user rules and repeatedly verified facts. Global memory holds user preferences across projects. History is the full SQLite trace of every message and tool call. Upper layers are smaller and more refined; lower layers are complete and slower.

The history layer is what makes aggressive rebuilding tolerable. A summary that drops a detail is recoverable if the agent can query the raw trace. The catch is that the agent must first know that something is missing. A checkpoint that silently omits a constraint gives no cue to go looking. A related failure is studied in [when consolidation makes memories faulty](/blog/paper-reading/ai-agent/useful-memories-become-faulty-under-llm-consolidation), and the post reports no measurement of how often it happens here. For a broader map of logs, notes and wikis, see [the components of agent memory](/blog/paper-reading/ai-agent/the-components-of-agent-memory-logs-notes-wiki-dreaming).

### What the rebuild injects

At rebuild time the runtime assembles a layered prompt with a separate token limit per section, in roughly this order: task list, session checkpoint, verbatim slices of recent user messages, project memory, global memory, notes, an index of memory file paths, and a tail reminder of what to do next. The verbatim user slices are a sensible guard: they stop the writer's paraphrase from drifting away from what the user actually asked.

With $s_i$ the tokens in section $i$ and $c_i$ its cap, the constraint is

$$
S = \sum_{i=1}^{8} s_i, \qquad s_i \le c_i, \qquad \sum_{i=1}^{8} c_i \approx 65\text{K}.
$$

The post states only the total, about 65K tokens, not the individual caps. It says this is well within the working budget of any reasonable window. That depends on the window. The arithmetic here is mine: a full 65K seed is 6.5% of a 1M budget, 32.5% of a 200K budget and about 51% of a 128K budget. On the last two it already starts above the 20% trigger, and on 128K above the 45% trigger too. The post does not say how thresholds behave in that case. Anyone running a smaller window should check that first.

![The eight rebuild sections in injection order, from task list to tail reminder, above two window bars showing a 65K seed as 32.5 percent of a 200K budget and 51 percent of a 128K budget, with the 20 and 45 percent trigger lines marked](/imgs/blogs/mimo-code-long-horizon-memory-2.webp)

## Checking the claim of done

Memory keeps the agent on track; it does not stop the agent from quitting early. The post describes a familiar failure: after seeing its own earlier progress, the agent declares the task finished or stops to ask a question, in an automated run where nobody is there to answer.

The **Goal** mechanism addresses this. The user writes a stop condition in natural language, for example "all tests pass and the code has been committed". Every time the agent tries to terminate, the system launches a separate model call that reviews the conversation and decides whether the condition holds. If not, it returns the specific gap and the agent continues. It can also mark the task as impossible.

In my notation, with $g$ the goal and $h_t$ the context the verifier sees when the agent tries to stop at turn $t$:

$$
V(g, h_t) \in \{\text{met},\; \text{gap},\; \text{impossible}\}, \qquad \text{the run ends only if } V \ne \text{gap}.
$$

![Illustrative run of the Goal verifier in three frames: 12 of 14 tests passing is judged not met, 14 of 14 passing with uncommitted changes is judged not met, and 14 of 14 passing with a commit is judged met and ends the loop](/imgs/blogs/mimo-code-long-horizon-memory-3.webp)

Separating the judge from the worker is the right instinct. The verifier did none of the work, so it has no sunk effort to defend. But the separation is narrower than the word "independent" suggests. The post says the verifier receives exactly the same context as the agent, including real tool outputs. So it shares the agent's blind spots about anything that never entered the context: a test that was not run, a requirement lost at a rebuild. The post also says it reviews the full conversation history, and after a rebuild it is unclear whether "full history" and "the agent's context" are still the same thing. Reading the same context is not gathering new evidence. The limits of asking a model to grade its own kind are covered in [self-verification limits in reasoning and planning](/blog/paper-reading/ai-agent/self-verification-limitations-of-llms-reasoning-planning).

The operational numbers are thin. False blocking (condition met, verifier says no) is reported as more common than false passing, mainly when tests fail for environment reasons, with no rate for either. The probability of an infinite loop is given as below 0.5%, with an automatic exit at a limit, and no sample size or definition. For an unattended run, the false pass rate is the number you would want most, and it is not there.

## More compute per turn, and code for control flow

**Max Mode** samples $N = 5$ candidate turns in parallel at temperature 1. Each plans its reasoning and tool calls without executing; the same model, as a low-temperature judge, picks one to run. The post reports a 10 to 20% improvement over single sampling on SWE-bench Pro at roughly 4 to 5 times the tokens. It does not say whether that is relative or percentage points, and it labels the feature experimental, enabled manually. Goal spends compute serially where Max Mode spends it in parallel, and the two can be combined.

**Dynamic Workflow** moves orchestration from prose into code: the main agent writes a JavaScript script that dispatches subagents from a sandbox, with each result saved to disk so an interrupted run can resume. A `for` loop does not get compacted away, though it guarantees that steps execute, not that they were right. The post also proposes a shell-like syntax for tool calls, not yet adopted in MiMo Code.

Across sessions, **Dream** runs every 7 days to merge and verify memory, and **Distill** every 30 days to turn recurring work patterns into skills and procedures. Neither comes with an evaluation.

## What the numbers show

| Configuration | SWE-bench Verified | SWE-bench Pro | Terminal Bench 2 |
| --- | --- | --- | --- |
| MiMo Code + MiMo-V2.5-Pro | 82% | 62% | 73% |
| MiMo Code + MiMo-V2.5 | 79% | 61% | 71% |
| Claude Code + MiMo-V2.5-Pro | 76% | 57% | 68% |
| Claude Code + Claude Sonnet 4.6 | 79% | 55% | 69% |

![Company results table across SWE-bench Verified, SWE-bench Pro and Terminal Bench 2 for four harness and model combinations, with MiMo Code plus MiMo-V2.5-Pro highlighted at 82, 62 and 73 percent](/imgs/blogs/mimo-code-long-horizon-memory-fig3.webp)

*Figure 3 from the Xiaomi MiMo Team's post: benchmark results across harness and model pairs.*

The post highlights that MiMo Code with MiMo-V2.5-Pro beats Claude Code with Claude Sonnet 4.6 on all three. That compares two changes at once. The cleaner comparison holds the model fixed:

$$
\Delta_{\text{harness}} = \text{score}(\text{MiMo Code}, m) - \text{score}(\text{Claude Code}, m),
$$

which for $m$ = MiMo-V2.5-Pro gives $+6$, $+5$ and $+5$ points. The smaller MiMo-V2.5 inside MiMo Code also beats the Pro model inside Claude Code on all three.

![Grouped bars with the model fixed at MiMo-V2.5-Pro: MiMo Code versus Claude Code at 82 versus 76, 62 versus 57, and 73 versus 68 percent](/imgs/blogs/mimo-code-long-horizon-memory-4.webp)

That is a real signal that this harness suits these models. It does not say harnesses in general matter this much, since the team that built MiMo Code also builds the model. No run counts, variance, token budgets or settings are given, so we do not know whether Max Mode or Goal were on.

It also cannot be credited to memory. The post says so itself: these benchmarks measure one-shot issue solving, while multi-turn memory, background state, completion checks and cross-session learning mainly show up in work spanning dozens of turns.

For that, the team ran a double-blind A/B test: two anonymous agents on the same task in developers' own repositories, scored by the developer, with trajectory scoring and diff metrics for triangulation. The internal beta covered 576 developers, 474 private repositories and 1,213 pairs with a clear winner, both agents using the same target model. Up to 200 execution steps the win rates were close to 50%. Above 200 steps, MiMo Code won over 65% of the time.

This is the most relevant evidence in the post, and the hardest to weigh. The number of pairs above 200 steps is not given, and neither is the number of ties or discarded pairs, the target model, or how blinding survived two different terminal interfaces. "Steps" includes multi-turn user interaction, so a long trajectory may partly reflect a developer who kept pushing, which may itself depend on which agent they were watching. Splitting on length after the fact conditions on an outcome of the run.

## Critique

**What is strong.** The design separates concerns cleanly: the worker does not write its memory, one actor owns each file, the rebuild has a bounded size, and raw history stays queryable. These are testable engineering choices, and the code is open. The post is also candid that some features are experimental or not yet shipped.

**What is weak.** There is no ablation. Nothing compares early checkpoints with a single late compaction, a separate writer with self-maintained notes, or Goal on with Goal off. Each is asserted from the team's experience. The post is also inconsistent on one point: section 3.3 says the writer updates project memory when needed, and section 3.4 says it promotes stable observations into it, while section 4.1 says the checkpoint writer only updates the current session's checkpoint on each trigger. Which actor writes `MEMORY.md`, and when, matters for anyone relying on the single-writer invariant.

**What would change my mind.** A same-model, same-harness ablation on tasks longer than 200 steps, with run counts: early incremental checkpoints against one late summary of equal token cost. If the early schedule wins clearly, the central claim holds. The second would be a false pass rate for Goal against hidden tests the verifier never sees.

If you build your own agent, the parts worth borrowing are cheap to try: snapshot early, require a next action, keep the raw trace, and have something else check "done". Then measure them. A related design in which the model decides for itself when to compress is analysed in [self-compacting language agents](/blog/paper-reading/ai-agent/self-compacting-language-agents).

## References

- Xiaomi MiMo Team, [MiMo Code: Scaling Coding Agents to Long-Horizon Tasks](https://mimo.xiaomi.com/blog/mimo-code-long-horizon), company blog, June 10, 2026. Not peer reviewed. Figures 1 to 3 above are reused from this post.
- Related: [Useful memories become faulty under LLM consolidation](/blog/paper-reading/ai-agent/useful-memories-become-faulty-under-llm-consolidation)
- Related: [Self-compacting language agents](/blog/paper-reading/ai-agent/self-compacting-language-agents)
- Related: [The components of agent memory](/blog/paper-reading/ai-agent/the-components-of-agent-memory-logs-notes-wiki-dreaming)
