---
title: "Evidence From Scaling Agents at Anthropic: What the Team Scaling Factor Measures"
date: "2026-12-28"
description: "A close reading of Anthropic's self-reported agent-team evidence: how the team scaling factor is fitted, which numbers survive a recount, and what the report cannot show."
tags: ["paper-reading", "agent", "multi-agent", "agent-teams", "scaling-laws", "team-scaling-factor", "anthropic", "ai-for-science", "evaluation"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Evidence from scaling agents at Anthropic"
  authors: "Zhengdong Wang, Marina Favaro, Jack Clark"
  venue: "The Anthropic Institute, technical report, December 2026 (not peer reviewed)"
  url: "https://www.anthropic.com/institute/scaling-agents"
---

> [!tldr]
> - **What it claims.** Larger teams of Claude agents reach a given performance level much faster, often for little extra compute. A single number, the team scaling factor $\lambda$, summarizes how much.
> - **Why it matters.** It offers a third knob besides bigger models and longer thinking: more agents, with a measurable exchange rate.
> - **Most surprising result.** Averaged over 14 internal tests, a 100-agent team reached 95% of its final score about 10 times faster than a 10-agent team, using about 1.14 times the output tokens.
> - **Where to be careful.** This is a company technical report, not peer reviewed. Every number is a vendor self-report about the vendor's own models, many graded by Claude itself, and the text reports no error bars or repeat runs.

Anthropic published [Evidence from scaling agents at Anthropic](https://www.anthropic.com/institute/scaling-agents) on December 15, 2026. It pairs internal usage telemetry with controlled tests that vary team size. The tests are more useful, so they get most of the words here.

A note on labels. "The report says" marks a vendor self-report that nobody outside can currently check. "Recomputed" marks arithmetic I did from the report's published figures. That checks consistency, not truth.

## The usage telemetry, briefly

All of the following is self-reported, from March to October 2026 unless noted.

| Measure | Earlier | Later |
| --- | --- | --- |
| Agents running at once on the most-used internal platform | about 30,000 (Aug) | about 43,000 (Oct) |
| Share of agents working in teams of 10 or more | 1% (Mar) | 72% (Oct) |
| Median research employee's daily peak of agents | about 3 | about 10 |
| Output tokens on work a person would need a workweek or more to do | about 4% | about 70% |
| Open-ended share of successful sessions a person joined | 5% | 41% |
| Total work volume, in estimated person-time | 1x | about 200x |

Against about 5,300 employees, 43,000 concurrent agents is about 8.1 agents per employee (recomputed). That compares a platform snapshot with a headcount, so it is a scale indicator rather than a staffing ratio.

The work-length and volume rows need the most care. Claude Sonnet 5.5 estimated how long each sampled session would take a person, about 20,000 sessions a month, using the median of five estimates (15 for work over eight hours). Difficulty and success were also rated by Claude Sonnet 5.5. A model is grading the output of its own family. The median of repeated estimates reduces noise, but it does nothing about a shared bias, and the report shows no comparison against human time estimates.

The report is frank that volume is not progress. It lists tasks that must run in sequence, work outside AI research and development (R&D), and waiting time that the count leaves out. It also gives a memorable failure: a team that required every simple command to have its own script, version number, planning memo, practice run and follow-up report. In one day it asked another agent for permission 61,435 times. That is one request every 1.4 seconds, around the clock (recomputed from 86,400 seconds in a day).

## The team scaling factor

### The problem it solves

"The bigger team did better" is not a measurement you can carry to a new budget. A score at a fixed time depends on where you stop the clock. A final score depends on how long you were willing to wait. The report instead fixes the **target** and measures **time to reach it**.

Think of a painting crew. Ten painters finish a long fence nearly ten times faster than one, because each takes a separate section. Ten painters on one door mostly queue. The exchange rate between headcount and speed is a property of the job.

### The mechanism and the math

Pick a score threshold. For each team size, record when the team first crosses it. Then fit a power law:

$$T(N) = \frac{W}{N^{\lambda}}$$

Here $N$ is the number of agents, $T(N)$ is the time a team of $N$ takes to reach the chosen score, $W$ is a constant for the task (the time one agent would take, if the law held all the way down), and $\lambda$ is the team scaling factor. Dividing the law at $N$ by the law at $kN$ removes $W$:

$$\frac{T(N)}{T(kN)} = k^{\lambda} \qquad\Longrightarrow\qquad \lambda = \frac{\log\big(T(N)/T(kN)\big)}{\log k}$$

So a team $k$ times as large is $k^{\lambda}$ times as fast. At $\lambda = 0$, extra agents do nothing. At $\lambda = 1$, twice the agents means half the time.

### A worked example

In a test that speeds up one model training step, a 20-agent team reached the 5-agent team's final speedup in about half the time. So $k = 4$, the time ratio is 2, and $\lambda = \log 2 / \log 4 = 0.5$. That matches the report.

![Figure 9 of the report: speedup of one training step over time for teams of 1, 5, 10, 20 and 30 agents (Anthropic, 2026)](/imgs/blogs/anthropic-evidence-from-scaling-agents-fig9.webp)

After three hours, the 20-agent team had made the step about 1.9 times faster and the 5-agent team about 1.5 times. Keep the two kinds of number apart. The "1.9 versus 1.5" compares quality at equal wall-clock time. The "half the time" compares time at equal quality, and only the second one produces $\lambda$.

Across 14 internal tests on Claude Fable 5.2, the report gives $\lambda$ from 0.38 to 0.91. Here is what that range means for a team ten times larger.

![Speedup from a ten times larger team at several team scaling factors, from 1x at zero to 10x at one](/imgs/blogs/anthropic-evidence-from-scaling-agents-1.webp)

Recomputed: $10^{0.38} \approx 2.4$ and $10^{0.91} \approx 8.1$. The same tenfold hire buys a 2.4x speedup on one task and 8.1x on another. If each agent burns tokens at a constant rate, total agent time scales as $k \cdot T(kN)/T(N) = k^{1-\lambda}$. At $k = 10$ that is about 4.2 times the spend at the low end and 1.2 times at the high end (recomputed, under that constant-rate assumption).

![Figure 10 of the report: team scaling factor by task for 14 internal tests (Anthropic, 2026)](/imgs/blogs/anthropic-evidence-from-scaling-agents-fig10.webp)

The report's explanation is divisibility. Searching unrelated parts of a codebase for one kind of bug splits cleanly. Other tasks invite duplicated work, conflicting ideas and coordination overhead. Plausible, but the tasks were sorted "roughly from easiest to hardest to split" in the figure that also orders them by $\lambda$, and no independent measure of splittability is given. That is a reading of the results, not a test of them.

### When it breaks

A power law in $N$ predicts that enough agents drive the time to zero. Nothing does that. The fit is also only defined for thresholds that the smaller team eventually reaches. And $\lambda$ depends on which threshold you picked, which is the next section.

## Larger teams help more late than early

The report compared teams of 10, 30 and 100 agents on the same 14 tests. They ran for 180, 60 and 18 hours, so each had the same total agent time: 1,800 agent-hours (recomputed for all three). Progress is expressed as a share of the 100-agent team's final score.

![Figure 11 of the report: share of the 100-agent final score reached over time and over output tokens (Anthropic, 2026)](/imgs/blogs/anthropic-evidence-from-scaling-agents-fig11.webp)

| Milestone (share of the 100-agent final score) | Speedup, 100 vs 10 agents | Output tokens, 100 vs 10 | Implied $\lambda$ (recomputed) | Agent-time ratio (recomputed) |
| --- | --- | --- | --- | --- |
| 50% | about 4x | about 2.5x | 0.60 | 2.5x |
| 95% | about 10x | about 1.14x | 1.00 | 1.0x |

The last two columns are the recount. The implied factor is $\log(\text{speedup})/\log 10$, and the agent-time ratio is $10/\text{speedup}$. At 50% the predicted 2.5x agent time matches the reported 2.5x token ratio exactly. At 95% agent time is equal while tokens are 14% higher, which would mean the large team burned tokens slightly faster per agent-hour by that point. The figures hang together.

![Agent time drawn as area: 100 agents for a quarter of the time cover 2.5 times the area at the halfway mark, and 100 agents for a tenth of the time cover the same area at 95 percent](/imgs/blogs/anthropic-evidence-from-scaling-agents-2.webp)

One thing in that table deserves a flag. A speedup of 10x from 10x the agents is $\lambda = 1$, perfectly linear scaling. Yet no individual task in the report's range exceeds 0.91. The two are not computed the same way. Per-task factors are fitted on the time to reach 95% of the **10-agent** team's score after 18 hours, a low bar measured early in the small team's 180-hour run. The averaged curve uses 95% of the **100-agent** team's final score, a higher bar that the small team needs far longer to approach. Averaging curves and then reading a time off them is also not the same as averaging per-task exponents.

So "teams of 100 scale almost linearly" is not a safe summary. The safe one is that the measured advantage of a large team depends strongly on how demanding the target is. Note too that the milestone is defined by the 100-agent team's own result, and the report says that given enough time, smaller teams can eventually match larger ones.

## The setup period and the delayed power law

### The problem and the intuition

Why would the factor rise as a task goes on? Each task starts with work that more agents barely accelerate: reading the brief, dividing the labor, laying groundwork. Hiring more painters does not make the primer dry faster.

### The math

The report's second footnote adds that fixed cost as its own term:

$$T(N) = t_0 + \frac{W}{N^{\lambda}}$$

$t_0$ is the setup period in hours, $W$ is now the time one agent needs **after** setup, and $\lambda$ is the factor after setup. The fit assumes a single $t_0$ shared by all team sizes. For a mathematical proof task, fitted at score levels from 5% to 90%, the report gives $\lambda = 0.89$ with about 0.3 hours of setup. For an optimization task it gives 0.66 with about 0.4 hours.

### A worked example

Take the proof task's $t_0 = 0.3$ and $\lambda = 0.89$. The report does not publish $W$, so set $W = 10$ agent-hours purely for illustration.

$$T(10) = 0.3 + \frac{10}{10^{0.89}} \approx 1.59 \text{ h}, \qquad T(100) = 0.3 + \frac{10}{100^{0.89}} \approx 0.47 \text{ h}$$

The speedup is about 3.4x. After setup the law promises $10^{0.89} \approx 7.8$x, and the fixed 0.3 hours eats the difference. A plain power law fitted to those two times would report $\lambda \approx 0.53$.

![Time bars for the delayed power law: a fixed 0.3 hour setup followed by work that shrinks with team size](/imgs/blogs/anthropic-evidence-from-scaling-agents-3.webp)

Now make the illustrative task 100 times longer, $W = 1{,}000$. Then $T(10) \approx 129.1$ h and $T(100) \approx 16.9$ h, a 7.6x speedup and a plain-law factor of 0.88. Setup has nearly vanished.

### Why it matters and when it fails

This is why the report suggests the delayed factor for planning long work, and the advice is sound if the setup really is fixed. In a real team, onboarding 100 agents onto one repository may take longer than onboarding 10, in which case $t_0$ grows with $N$ and the fit will push that cost into $\lambda$. The report states the shared-setup assumption but shows no residuals that would let you check it.

## Model quality versus headcount

The report also varied the model on a fixed team. On a training-step test, four-agent teams reached these speedups in three hours (self-reported):

| Model | One agent | Four agents |
| --- | --- | --- |
| Claude Opus 4.8 | not reported | about 1.08x (one small improvement) |
| Claude Opus 5 | about 1.2x | about 1.4x |
| Claude Opus 5.5 | about 1.9x | about 2.2x |

A single Opus 5.5 agent beat four Opus 5 agents. In runtime terms, a 1.4x speedup removes about 29% of the step time and 1.9x removes about 47% (recomputed as $1 - 1/s$ for speedup $s$). The qualitative difference is also reported: the Opus 5 team mostly tuned settings, while the Opus 5.5 team rewrote large parts of the code.

This is the most practical result in the report, and it is one task. Do not turn it into an exchange rate such as "one generation is worth more than four times the agents". It shows that on this task, the newer model reached ideas the older team did not reach within three hours. These are final speedups at fixed time, so no $\lambda$ can be derived from them.

## Beyond AI research

All self-reported.

**Antibody design.** A 100-agent team matched a 10-agent team's final score in about half the time, so $\lambda = \log 2 / \log 10 \approx 0.30$ (recomputed, matching the report's "about 0.3"). The score is binding as **predicted by structure prediction models**. No antibody was tested in a lab in this result, and agents searching hard against a predictor can find inputs the predictor likes for the wrong reasons.

**Microscopes.** With one microscope, 16 agents observed in 10 minutes what 4 agents observed in 24. That is 2.4x, giving $\lambda = \log 2.4 / \log 4 \approx 0.63$ (recomputed; the report says about 0.6). Going from 8 to 32 agents yielded only about 20% more observations. A second microscope let 16 agents observe two thirds more. This is a clean demonstration that a shared physical resource, not the agent count, can set the ceiling.

**Open-ended research.** Here each agent pursued its own questions. About 40 concurrent agents posted about 400 results in 35 hours, twice what about 20 posted in the same time.

![Figure 15 of the report: results posted over time by teams of 2 to 42 agents (Anthropic, 2026)](/imgs/blogs/anthropic-evidence-from-scaling-agents-fig15.webp)

Both sizes work out to about 3.5 agent-hours per result (recomputed: $40 \times 35 / 400$ and $20 \times 35 / 200$), consistent with the reported three to four hours. The report puts $\lambda$ close to 1. But this measures throughput of independent posted results, counted one per question, not time to reach a quality target. Near-linear throughput is what you expect when agents rarely overlap, and it says nothing about whether the results are correct or worth having. The team size also changed during a single project, so size is tangled with project phase.

## What this measurement is and is not

The report cites independent research that also found diminishing returns in agent teams. For an outside angle with its own caveats, see the reading of [the 260-configuration scaling study](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems). The coordination failures behind a low $\lambda$ are cataloged in [the MAST taxonomy of multi-agent failures](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast), and one concrete cause, parallel agents overwriting each other, is the subject of [STORM](/blog/paper-reading/ai-agent/storm-shared-workspace-for-multi-agent-collaboration). The report's own example of a team building a shared queue for missing lemmas, so that agents stop duplicating each other, is the same idea arising mid-run.

## Critique

**What is strong.** Fixing the target and measuring time is the right design, and it yields a number a planner can use. The equal-agent-time comparison separates "more agents" from "more budget". The report publishes its functional form, including the setup-adjusted version, and it volunteers the permission-request spiral and the warning that volume overstates productivity.

**What is weak.**

- **No uncertainty.** The text reports no error bars, run counts or goodness of fit. Agent runs are stochastic, and a single lucky idea can move a time-to-threshold a long way.
- **Self-selected tasks.** The 14 tests are internal. The report names formalizing parts of the classification of finite simple groups and open MIPLIB optimization problems, but outsiders cannot rerun the set.
- **Self-grading.** The telemetry on task length, difficulty and success rests on Claude judging Claude. So does the dispute analysis: about 3,000 disputes in about 20,000 sessions, labeled by Claude Sonnet 5.5.
- **Attribution.** The report itself says it cannot separate how much of the research speedup came from agents, better models or software. Its observation that model capability rose faster alongside a 500-fold growth in agent hours is a coincidence in time, as the report words it.
- **Money and oversight.** Token ratios are given, not absolute costs. Meanwhile the report calculates that in May 2026 an engineer would have needed over 10 workweeks to read what their agents wrote in one, and that by October about a third of agent output tokens went to checking.

**The missing ablation** is the single-agent baseline given the same 1,800 agent-hours, or many independent agents with no communication, keeping the best result. Without it, we cannot tell how much of the large team's advantage is coordination and how much is simply more independent draws in parallel.

**What would change my mind.** I would treat $\lambda$ as a dependable planning number if an outside group, on public tasks, with at least several seeds per team size, recovered factors that stayed stable across score thresholds and beat the no-communication baseline by a clear margin. If the factor mostly tracked the threshold you chose, or best-of-N independent agents matched the team, I would read it as a description of these particular runs.

To use it yourself, time two team sizes to a preset quality bar several times each, then repeat at a harder bar. If the two $\lambda$ values disagree widely, fit the setup term before you scale.

## References

- Zhengdong Wang, Marina Favaro and Jack Clark, [Evidence from scaling agents at Anthropic](https://www.anthropic.com/institute/scaling-agents), The Anthropic Institute technical report, December 2026. Not peer reviewed. Figures 9, 10, 11 and 15 above are reproduced from it for commentary.
- [Towards a Science of Scaling Agent Systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems)
- [Why Do Multi-Agent LLM Systems Fail? (MAST)](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast)
- [Debate or Vote](/blog/paper-reading/ai-agent/debate-or-vote-multi-agent-debate-vs-majority-voting)
