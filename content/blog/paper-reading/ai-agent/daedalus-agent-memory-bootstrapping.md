---
title: "DAEDALUS: Agent Memory From Self-Made Practice Tasks"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "How DAEDALUS builds procedural memory with no training tasks or verifier, why a heuristic needs three straight successes, and what that rule does not guarantee."
tags: ["paper-reading", "agent", "ai-agent", "agent-memory", "daedalus", "procedural-memory", "task-generation", "self-improving-agents", "llm-judge"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "DAEDALUS: Bootstrapping Agent Memory from Self-Generated Tasks"
  authors: "Antoine Edy, Max Conti, Victor Xing, Marc-Antoine Allard, Nawfal Benhamdane, Gautier Viaud"
  venue: "arXiv:2610.08048v1, October 2026 (preprint, not peer reviewed)"
  url: "https://arxiv.org/abs/2610.08048"
---

> [!tldr]
> - **Claim.** An agent dropped into a new environment can write its own practice tasks, fail at them, turn each failure into a short heuristic, and keep the heuristic only after it succeeds three times in a row. No training tasks and no official verifier are needed.
> - **Headline number.** On AppWorld, mean success rises from 44.3% to 60.2%. The gains on the other two benchmarks are 10.0 and 4.3 points.
> - **Most useful negative result.** Heuristics written from the exploring agent's own experience, without a second agent attempting tasks, score below having no memory at all (35.7% against 44.3%).
> - **Where to be careful.** The three-in-a-row rule filters luck much less strictly than it sounds, and the authors' own replay shows banked heuristics succeeding only 77% of the time.
> - **Status.** An arXiv preprint from Illuin Technology. Not peer reviewed.

## The problem: memory needs a teacher that a new environment does not have

An agent working through a tool API learns things the hard way. It discovers that the notes app has no `list_notes` call, or that the phone app logs in with a phone number and not an email. Without memory, it rediscovers each of these on every task.

The usual fix is **procedural memory**: short notes about *how to do things*, distilled from past runs and placed in the prompt. Methods such as ACE and [ReasoningBank](/blog/paper-reading/ai-agent/reasoningbank-reasoning-memory) build it from training tasks, often with a verifier. For a fresh environment, nobody has written either.

DAEDALUS removes both inputs. The agent invents its own exercises, has a language model grade them, and keeps only the lessons that survive a retry test.

![Figure 2 of the paper: the DAEDALUS pipeline with a Surveyor, an Explorer, the Solver loop, and three banks for tasks, heuristics and explorer guidelines](/imgs/blogs/daedalus-agent-memory-bootstrapping-fig1.webp)

*Figure 2 of Edy et al. (2026): the memory generation pipeline.*

The pipeline spends a fixed budget of $n$ practice sessions. Several language-model roles are involved. A **Surveyor** looks around the environment once and sets a target mix of task areas. An **Explorer** proposes a task and first completes it itself, which shows the task is feasible. A **Solver**, the smaller model that will later be deployed, tries the task. A **Judge** grades the attempt against success conditions the Explorer wrote. An **Extractor** turns failures into heuristics. At the end a **Consolidator** merges everything into one bank, which is frozen and injected once at the start of every test task.

## Technique 1: the Solver loop, or "show me it works"

**The problem it solves.** Most memory systems keep a lesson based on the run that produced it. A run failed, the model reflected, the reflection was stored. Nothing checked that the reflection helps.

**The mechanism.** The Solver attempts the task from a freshly reset environment. If the Judge says fail, the Extractor writes a heuristic from the instruction and the failed trajectory, or revises the one it wrote last time. The Extractor is not told which success conditions were missed, which discourages notes that only patch one task. The Solver then tries again with the heuristic in its context.

![Figure 3 of the paper: the Solver loop, where the Judge sends failures to the Extractor and the heuristic is accepted after a streak of successes](/imgs/blogs/daedalus-agent-memory-bootstrapping-fig2.webp)

*Figure 3 of Edy et al. (2026): the Solver loop.*

Two counters govern the loop. Let $s$ be the current streak of consecutive successes and $f$ the total number of failures. After attempt $t$ with Judge verdict $y_t \in \{0,1\}$:

$$
s_t = y_t\,(s_{t-1} + 1), \qquad f_t = f_{t-1} + (1 - y_t)
$$

A success extends the streak, a failure resets it to zero and adds one to the failure count. The loop stops when $s_t = N_s$ or $f_t = N_f$, with $N_s = 3$ and $N_f = 8$. There are three outcomes:

$$
\text{outcome} =
\begin{cases}
\text{too easy} & s = N_s \text{ and } f = 0 \\
\text{accepted} & s = N_s \text{ and } f \ge 1 \\
\text{too hard} & f = N_f
\end{cases}
$$

Only the middle case adds to the bank. A heuristic is admitted only when the Solver failed at least once without it and then strung together three successes.

**A worked example from the paper.** Session 78 starts with "assign me to every unfinished unassigned task in any of my shared Todoist projects". The Solver passes three times straight, so nothing is learned. The Explorer drops "unassigned", forcing the Solver to read who owns what. It fails after guessing the assignment call, then fails again after hand-copying 12 task ids from one project. The revised heuristic adds "check every relevant shared project". On the next run the Solver assigns 27 tasks instead of 12, then passes twice more.

![A streak counter for session 78: the easy first task banks nothing, then two failures reset the streak before three successes bank the second heuristic](/imgs/blogs/daedalus-agent-memory-bootstrapping-1.webp)

![Figure 4 of the paper: a timeline of generation session 78 across the Explorer, Solver and Extractor](/imgs/blogs/daedalus-agent-memory-bootstrapping-fig3.webp)

*Figure 4 of Edy et al. (2026): the same session as the authors draw it.*

**When the authors say it can break.** A heuristic with no effect can still collect three lucky passes. The paper argues that requiring $N_s$ consecutive successes rather than one "lowers the probability of accepting an ineffective heuristic". That is true for any single stretch of attempts. It is weaker than it sounds for the whole loop.

## What three in a row actually buys

Here is a calculation of my own, not from the paper. Suppose a heuristic does nothing, and the Solver passes each attempt independently with fixed probability $p$. The Solver has already failed once, so up to seven more failures are allowed. Each "block" of attempts ends in either a streak of $N_s$ or a failure. A block reaches the streak with probability $p^{N_s}$, so:

$$
P(\text{accept a useless heuristic}) = 1 - \left(1 - p^{N_s}\right)^{7}
$$

For $p = 0.5$, one block succeeds with probability $0.125$, and seven tries give $1 - 0.875^7 = 0.61$. For $p = 2/3$ the figure is about $0.91$.

![Grouped bars comparing streaks of one and three: a streak of three blocks useless heuristics at low solver success rates but admits most of them at two thirds](/imgs/blogs/daedalus-agent-memory-bootstrapping-2.webp)

| Solver pass rate $p$ | Streak of 1 | Streak of 3 |
| --- | --- | --- |
| 0.1 | 0.52 | 0.01 |
| 0.3 | 0.92 | 0.17 |
| 0.5 | 0.99 | 0.61 |
| 0.67 | 1.00 | 0.91 |

So the rule is a strong filter on **hard** tasks, where $p$ is small, and a weak one on tasks the Solver already passes often. It is a retry budget with a stopping condition, not a significance test. The model is crude: attempts are not identical, heuristics get edited between failures, and real edits presumably raise $p$.

The authors replayed the Solver three times on each of 81 accepted AppWorld tasks, with and without the accepted heuristic. With it, mean success goes from 66.7% to 77.0% and pass^3 (all three attempts succeed) from 40.7% to 55.6%. A paired bootstrap over tasks gives 95% intervals of [2.1, 18.5] points and [1.2, 28.4] points, so both gains are above zero.

Read the levels too. These are tasks where the Solver failed during generation, yet without any help it now passes two thirds of the time. And with the very heuristic that "passed three in a row", 44% of those tasks do not pass three of three on replay. The heuristics help on average. The acceptance rule is not a guarantee for any one of them.

## Technique 2: calibrating tasks to the Solver

**The problem.** Only accepted tasks yield heuristics. A task the Solver always passes teaches nothing, and so does one it never passes.

**The mechanism.** The Solver loop outcome is a free difficulty signal. On "too easy" or "too hard", the Explorer gets the outcome with its previous attempt and revises the task, up to $N_r = 5$ times. A session that runs out contributes nothing. Two helpers cut waste: after any session that needed refinement, the history is turned into **guidelines** for later sessions, and the Surveyor's one-off **coverage plan** spreads tasks across apps.

**What it costs.** On AppWorld, guidelines and the survey together cut refinements from 183 to 118 and one-time generation cost from 210.4 to 109.7 USD. The survey and guidelines barely move quality: success goes 59.0, 57.9, 60.2 across those three rows, all within a few standard errors. Their job is efficiency.

Practice is not free. DAEDALUS uses 1,225 Solver rollouts on AppWorld against 90 for single-attempt baselines and 200 for ExpeL. The authors note that 705 of those are spent refining tasks that were too easy or too hard.

## Technique 3: consolidate, then inject the whole bank

Heuristics from separate sessions overlap. The paper compares ways of using them, all on AppWorld:

| Policy | Mean success | pass^5 | Cost per run (USD) |
| --- | --- | --- | --- |
| No memory | 44.3 | 14.9 | 3.2 |
| Raw heuristics at start | 49.5 | 26.2 | 4.9 |
| Deduplicated only | 49.8 | 27.4 | 4.8 |
| BM25, top 5 per turn | 52.0 | 22.0 | 3.8 |
| Embedding, top 5 per turn | 54.3 | 24.4 | 3.7 |
| Consolidated, injected once at start | 60.2 | 32.1 | 3.2 |

**pass^5** is the stricter reliability score: a task counts only if all five independent runs succeed. Consolidation by one model call adds 10.7 points over the raw list. Removing exact duplicates adds nothing. Retrieval by BM25 scores about the same as picking five at random (52.0 against 51.7). The authors suggest relevant advice is often not textually similar to the current step, which they call oblique retrieval. They do not test this directly. The bank is small (65 heuristics, about 3.1k tokens), so injecting it whole is cheap, and the conclusion may not hold for banks ten times larger.

## Main results, and how firm they are

The experiments use three benchmarks: AppWorld (code-based app automation, 168 test tasks), τ²-bench retail (customer service, 40 test tasks) and AutomationBench Operations (business workflows, 70 test tasks). Each number is a mean over five inference runs from **one** memory bank, plus or minus a standard error.

| Method | AppWorld MSR / pass^5 | τ²-bench MSR / pass^5 | AutomationBench MSR / pass^5 |
| --- | --- | --- | --- |
| No memory | 44.3 / 14.9 | 57.5 / 22.5 | 31.7 / 12.9 |
| PREPING (no training tasks) | 56.0 / 25.6 | 60.0 / 25.0 | 34.9 / 15.7 |
| DAEDALUS | 60.2 / 32.1 | 67.5 / 37.5 | 36.0 / 21.4 |
| ExpeL (training tasks) | 59.0 / 33.3 | 67.0 / 37.5 | 42.6 / 21.4 |
| ACE (training tasks) | 60.5 / 41.1 | 70.5 / 37.5 | 26.3 / 10.0 |
| DAEDALUS-curated | 60.8 / 36.3 | 70.0 / 35.0 | 40.0 / 24.3 |

The DAEDALUS-curated row runs the same Solver loop on the benchmark training tasks with the real verifier. It trails ExpeL on AutomationBench success by only the edge of an error bar, and the self-generated version trails the curated one by 0.6, 2.5 and 4.0 points.

The AppWorld result is large and clear. The other two are softer than the headline "up to 2.2 times" suggests. On τ²-bench, pass^5 of 37.5 ± 7.8 against 22.5 ± 6.6 is a gap between wide error bars on 40 tasks. On AutomationBench, DAEDALUS's 4.3 point gain over no memory (36.0 ± 1.5 against 31.7 ± 3.2) and its lead over PREPING (36.0 against 34.9) are close to or within noise. The text says DAEDALUS "consistently outperforms PREPING on both metrics". The point estimates do; on AutomationBench the errors overlap.

The errors also cover only inference randomness. Bank generation is itself a chain of stochastic model calls, and no run repeats it to show how much two banks differ.

### Transfer across model families

A bank written by one model family helps agents from another on AppWorld. All nine pairings of three banks and three base agents show positive gains. A bank built by Qwen models raises GPT-5.4-mini by 16.8 points, close to its own bank's 15.9. One cell, the DeepSeek bank on the DeepSeek agent, is +3.0 ± 3.0, which is not distinguishable from zero. DeepSeek-V4-Flash starts at 80.6%, so it has less room.

## Where explorer memory hurts

The cumulative ablation is the most instructive table in the paper.

![Horizontal bars of AppWorld success: both explorer-only variants fall below the no-memory line, and the jump comes when a solver attempts tasks](/imgs/blogs/daedalus-agent-memory-bootstrapping-3.webp)

| Variant | What is added | Mean success | pass^5 | Generation USD |
| --- | --- | --- | --- | --- |
| None | no memory | 44.3 ± 1.1 | 14.9 | 0 |
| A | one long Explorer run | 35.7 ± 0.8 | 10.1 | 5.2 |
| B | many Explorer sessions | 38.7 ± 3.6 | 11.3 | 92.0 |
| C | Explorer tasks, Solver traces | 54.5 ± 2.8 | 25.0 | 46.6 |
| D | retry validation | 59.0 ± 1.4 | 30.4 | 210.4 |
| E | refinement guidelines | 57.9 ± 2.1 | 31.5 | 185.3 |
| F | environment survey (full) | 60.2 ± 0.9 | 32.1 | 109.7 |

Variant A is clearly worse than nothing. B is below the baseline too, though its error bar is wide enough that "worse" is less certain. The paper's reading is that exploration alone is insufficient because the useful content lives in *attempt* trajectories of the agent that will use the memory. My guess at the mechanism, which the paper does not test: the Explorer is a much larger model working without a task to fail at, so its notes describe what a strong agent did, not what trips a weak one. Compare [useful memories become faulty](/blog/paper-reading/ai-agent/useful-memories-become-faulty-under-llm-consolidation).

Two details are worth noticing. Most of the gain arrives at C (from 38.7 to 54.5), before any validation. Retry validation then adds 4.5 points while raising generation cost from 46.6 to 210.4 USD, and inference cost per run goes back up from 1.9 to 3.3 USD. The validation helps, but it is the expensive and smaller of the two steps.

## Budget, judge and proxy evaluation

**Budget.** Five sessions already give more than half of the peak gain (52.7% against 60.2% at 90 sessions). At 140 sessions, success falls to 53.7%. A hierarchical merge of the 130 heuristics does not recover it (54.6%). The appendix traces most of the gap to three small task categories where a few heuristics lost their scope. For example, one merge turned a note into "locate any playlist with is_public=True", which hides private playlists. This is the consolidation failure mode to watch.

![Figure 6 of the paper: success, pass^5 and bank size on AppWorld as the number of generation sessions grows](/imgs/blogs/daedalus-agent-memory-bootstrapping-fig4.webp)

*Figure 6 of Edy et al. (2026): scaling with the exploration budget, one generation run.*

**The Judge.** Checked against official verifiers, its agreement (Cohen's kappa) is 0.807, 0.749 and 0.729 across the three benchmarks, with precision above recall everywhere, so it errs toward rejecting successes. Note what was tested: the Explorer restated each benchmark's own oracle requirements as the success conditions. That measures grading against well-specified conditions, not the quality of conditions the Explorer invents for tasks it made up.

**Proxy evaluation.** Nine models ran without memory on 81 generated tasks and on the AppWorld test split. Kendall's tau is 0.89, with 34 of 36 model pairs in the same order. It suggests generated tasks can rank models when no test set exists, though only on this one benchmark, and absolute scores differ.

**Smaller points.** The "lower inference cost" claim excludes the one-time generation bill. The appendix discloses that on the 90-session AppWorld run, seven accepted tasks dropped as near-duplicates were replaced with sessions from the budget experiment; the replay and proxy analyses use only the original 81. With every auxiliary role on GPT-5.4-mini, the gain over no memory falls from 15.9 to 6.9 points, so the recipe leans on a strong helper.

## Critique

**Strong.** The method states a checkable admission rule, runs a replay test that most memory papers skip, ablates its own pieces, and releases code, banks and trajectories. The explorer-only result is a useful warning: adding memory can subtract performance.

**Weak.** One bank per benchmark, so bank-to-bank variance is unknown. Thresholds were tuned on a few AppWorld sessions, though reused unchanged elsewhere. The Judge both filters heuristics and grades the replay, so a systematic Judge bias would not be visible in that test.

**Missing ablation.** Vary $N_s$. The paper argues for three but never reports banks built with $N_s = 1$ or $N_s = 5$. Pair it with a control that admits *random* or *shuffled* heuristics through the same loop, to measure the false-accept rate directly.

**What would change my mind.** If a re-run showed that $N_s = 1$ yields a bank within error of $N_s = 3$ on AppWorld and τ²-bench, I would conclude that the streak rule is not doing the work and that the value comes from Solver traces plus consolidation. If banks built from three independent seeds varied by less than about 3 points, I would trust the AutomationBench result far more.

## References

- Edy, Conti, Xing, Allard, Benhamdane, Viaud, [DAEDALUS: Bootstrapping Agent Memory from Self-Generated Tasks](https://arxiv.org/abs/2610.08048), arXiv:2610.08048v1, October 2026. Preprint, not peer reviewed.
- Code and artifacts, as listed in the paper: [illuin-tech/daedalus](https://github.com/illuin-tech/daedalus).
- Related reading: [ReasoningBank](/blog/paper-reading/ai-agent/reasoningbank-reasoning-memory), [evolving playbooks](/blog/paper-reading/ai-agent/agentic-context-engineering-evolving-playbooks), [useful memories become faulty](/blog/paper-reading/ai-agent/useful-memories-become-faulty-under-llm-consolidation), and [self-improvement at matched budget](/blog/paper-reading/ai-agent/self-improvement-claims-matched-budget).
