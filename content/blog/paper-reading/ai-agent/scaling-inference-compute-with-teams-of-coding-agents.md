---
title: "Teams of Coding Agents: Where the Next Inference Dollar Should Go"
date: "2026-12-28"
description: "What a 200-task study says about which stage of a coding task deserves extra agents, how cheap those agents can be, and which baseline the headline saving is measured against."
tags: ["paper-reading", "agent", "multi-agent", "coding-agent", "inference-time-compute", "llm-evaluation", "programbench", "cost-efficiency"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "Scaling Inference-Time Compute with Teams of Coding Agents"
  authors: "Keenan Samway, Daniel D'souza et al. (Cohere Labs, Cohere)"
  venue: "arXiv 2026 preprint (v1, 12 Oct 2026)"
  url: "https://arxiv.org/abs/2610.17471"
---

> [!tldr]
> - **Claim.** On ProgramBench, a lead agent with workers beats a solo agent, at several times the price. The best place to put workers is **planning**, before any code is written.
> - **Cheap workers.** A small model is a good planner and a poor implementer under a strong lead.
> - **Headline.** Sixteen cheap planners land within 1.4 points of a strong team at 70% lower cost.
> - **Catch.** Budgets are **not matched** across systems, and that 1.4 / 70% comparison is against the most expensive strong team, not the best-value one.

The paper is by Keenan Samway, Daniel D'souza, Omar Darwiche Domingues, Marzieh Fadaee, Tan Yi-Chern and Nouha Dziri, affiliated with Cohere Labs and Cohere (Tan Yi-Chern's work was done while at Cohere). I found no conference acceptance: the arXiv listing shows a single version, v1 of 12 October 2026, and the PDF calls itself a preprint.

## The question: where does one more dollar go?

You can make a single agent stronger by letting it run longer, or by sampling several independent attempts. A team is a third option: one attempt is divided among agents that work on different parts of it, and a lead consolidates the results. More agents also means duplicated work and integration overhead, so the authors treat team design as a spending problem.

A configuration is $c = (s, w, n, \ell)$: the stage $s$ that workers are directed to (planning P, implementation I, verification V, or all three, PIV), the worker model $w$, the number of workers $n$, and the lead model $\ell$. On a task distribution $\mathcal{T}$ it earns mean reward $R(c;\mathcal{T})$ at total inference cost $C(c;\mathcal{T})$. The ideal is

$$
R^*(B;\mathcal{T}) = \max_c R(c;\mathcal{T}) \quad \text{subject to} \quad C(c;\mathcal{T}) \le B,
$$

where $B$ is a budget and $R^*$ is the best reward that budget can buy. The authors say outright that solving this is infeasible and that **they do not match budgets across configurations**. Each prompt only steers where the lead delegates; it does not fix how much it spends. Instead they report the reward gained per added dollar:

$$
\eta_c = \frac{R_c - R_{\text{solo}}}{C_c - C_{\text{solo}}},
$$

with $R_{\text{solo}}$ and $C_{\text{solo}}$ taken from a solo agent given the same guidance. The unit is reward points per USD 100, where one point is 0.01 of mean reward.

Think of two job offers: a raise per extra hour tells you which extra hours pay best, not which job pays more in a fixed week. A high $\eta$ on a tiny denominator can describe a small, cheap gain. Keep that in mind for every ratio below.

## The harness and the benchmark

![Figure 1 from Samway et al. (2026): team topology, blocking versus asynchronous delegation, and stage prompting](/imgs/blogs/scaling-inference-compute-with-teams-of-coding-agents-fig1.webp)

The harness is deliberately small. Agents use a bash tool in a ReAct-style loop (think, act, observe). The lead calls `delegate_agent(task, agent_id=None)`: without an ID it creates a fresh worker, with an ID it resumes one with its history intact. A worker sees only its assignment, not the full task or other workers' conversations.

Two schedules are compared. **Blocking** means the lead waits for a worker it called (several calls in one turn can still run in parallel). **Asynchronous push** means the call returns at once, the lead keeps working, and finished results are appended to its next tool output.

The main benchmark, ProgramBench, has 200 tasks. The agent gets a black-box executable and its documentation and must rebuild a program that behaves the same, scored against held-out behavioral test suites. So the specification has to be discovered by probing, which matters a lot for the results. The main models are three GPT-5.6 tiers at medium reasoning effort, priced per million input and output tokens at USD 4 and 20 (Sol), 2 and 12 (Terra), and 0.20 and 1.20 (Luna). GPT-5.6 numbers are means over three runs unless stated otherwise.

## Teams win, and they are expensive

With Sol everywhere, the table below is what the appendix reports (asynchronous and blocking teams where both matter). Cost is per task; I multiply by 200 for the benchmark total.

| Setup (Sol lead) | Schedule | Reward | USD per task | Minutes per task |
| --- | --- | --- | --- | --- |
| Solo, minimal prompt | n/a | 0.521 | 0.24 | 1.9 |
| Solo, plan-implement-verify prompt | n/a | 0.577 | 0.38 | 2.5 |
| Team, minimal prompt | async | 0.559 | 0.91 | 2.6 |
| Team, minimal prompt | blocking | 0.618 | 1.28 | 6.5 |
| Team, P | async | 0.636 | 1.24 | 5.1 |
| Team, I | async | 0.593 | 0.84 | 4.2 |
| Team, V | async | 0.591 | 1.15 | 5.4 |
| Team, PIV | async | 0.632 | 2.55 | 7.6 |

Comparing each team with the solo agent under the same guidance, the price multiple runs from $0.91 / 0.24 = 3.8$ to $2.55 / 0.38 = 6.7$ across the minimal and PIV teams, consistent with the paper's "three to seven times". Two rows deserve a second look.

First, the prompt alone moves the solo agent from 0.521 to 0.577, a gain of 5.6 points for 14 extra cents. The best team in this table adds 5.9 points on top of that.

Second, the asynchronous minimal team (0.559) scores **below** the prompted solo agent (0.577) while costing 2.4 times as much. The authors report that asynchronous leads often acted on partial results or ended the task before workers had finished; the heavy prompt, which tells the lead to collect every report first, closes the gap.

## Technique 1: put the workers in planning

**Problem.** Workers can help at three stages, and each prompt variant restricts delegation to one of them (PIV allows all three). The lead does the rest itself.

**Intuition.** Rebuilding a black box is like reverse-engineering a vending machine. The hard part is pressing every button and writing down what happens. Several people can press buttons at once without getting in each other's way. Having several people solder one circuit board is harder.

**Mechanism.** Under P guidance, workers explore and report without editing; the lead then writes and checks all the code. Under I, workers write code that the lead integrates. Under V, workers test the lead's finished work.

![Figures 3 and 4 from Samway et al. (2026): reward against cost by stage, and efficiency per stage](/imgs/blogs/scaling-inference-compute-with-teams-of-coding-agents-fig2.webp)

**Math, worked from the table.** For the asynchronous planning team, over 200 tasks:

$$
\eta_P = \frac{(0.636 - 0.577)\times 100}{(1.24 - 0.38)\times 200 / 100} = \frac{5.9}{1.72} \approx 3.4 .
$$

The same arithmetic for PIV gives $5.5 / 4.34 \approx 1.3$. Under blocking, P is $5.7 / 1.48 \approx 3.85$ and PIV is $5.4 / 3.82 \approx 1.41$. These reproduce the 3.4, 1.3, 3.8 and 1.4 in Figure 4. Planning matches PIV's reward at about half the cost ($1.24 / 2.55 = 0.49$, $1.12 / 2.29 = 0.49$), so on these means it dominates. The next best stage is blocking implementation at 2.4, and its interval in Figure 4 is wide.

**Why.** The authors locate each delegation call relative to the first and last source edit of the run.

![When delegation calls happen under planning guidance and under PIV guidance](/imgs/blogs/scaling-inference-compute-with-teams-of-coding-agents-2.webp)

For blocking Sol teams, planning guidance issues 674 calls per run over 200 tasks, all before the first edit. PIV issues 1,625: 48.9% before editing (about 794), 32.5% during it (about 528) and 18.6% after (about 302). The first burst is comparable in size, and the roughly 830 later calls buy no additional reward.

**When it stops being true.** On Commit0-Lite, 16 Python libraries where the agent already gets the file layout, function stubs and unit tests, the plan is given and little is left to discover. There implementation guidance is the most effective single stage in eight of ten settings. The authors call this directional: one run per configuration, and Sol already scores perfectly on 12 of the 16 tasks. So the portable rule is "staff the bottleneck stage", not "always staff planning".

## Technique 2: cheap workers under a strong lead

**Problem.** Copying an expensive model into every role multiplies cost.

**Intuition.** A junior who returns notes is safe: the senior can weigh them. A junior who returns merged code is a liability the senior has to debug.

**Mechanism.** Keep a Sol lead, swap every worker to Luna, and repeat the four stage prompts.

![Figures 6 and 7 from Samway et al. (2026): Luna workers by stage, and lead capability with Luna workers](/imgs/blogs/scaling-inference-compute-with-teams-of-coding-agents-fig3.webp)

**Worked example.** The paper says Sol plus Luna planners recovers 47.5% of the all-Sol team's gain for 13.9% of its added cost. With the asynchronous rows (0.605 at USD 0.50, against 0.636 at USD 1.24, solo 0.577 at USD 0.38):

$$
\frac{0.605 - 0.577}{0.636 - 0.577} = \frac{0.028}{0.059} \approx 47.5\%, \qquad \frac{0.50 - 0.38}{1.24 - 0.38} = \frac{0.12}{0.86} \approx 14.0\% .
$$

Both check out to rounding. Luna implementers go the other way: 0.563 at USD 0.45, below the solo agent and dearer. The paper's $\eta = -12.0$ for this case matches $(0.564 - 0.577)$ over $(0.43 - 0.38)$ under blocking to within rounding.

**A ratio to handle with care.** The paper reports $\eta = 51.0$ for blocking Luna planners against 3.8 for Sol planners, "roughly 13x". The Luna team costs USD 0.40 per task against 0.38 solo. With a two-cent denominator, the rounded table gives about 60, not 51, and a one-cent change would move it far. The direction is solid; the multiple is fragile.

**The lead sets the ceiling.** With Luna workers fixed, upgrading the lead raises reward at each step, and a Terra lead with Luna workers still trails a solo Sol agent. The text quotes gains of 20.9% (Luna to Terra lead) and 15.4% (Terra to Sol). I could not reproduce these exactly: the asynchronous planning rows (0.425, 0.516, 0.605) give about 21% and 17%, and the paper does not say which rows were averaged.

**When it fails.** Messaging is one case. Giving every agent a `send_message` tool left Sol teams unchanged within noise and lowered all-Luna teams by 7.1 points; in that PIV setting about half of Luna workers' send calls were rejected as malformed or misaddressed.

## Technique 3: more workers

**Problem.** Is team size a useful dial? Here the lead is forced to use exactly 2, 4, 8 or 16 Luna workers, asynchronously, one run each.

![Figure 8 from Samway et al. (2026): reward against number of workers and against cost](/imgs/blogs/scaling-inference-compute-with-teams-of-coding-agents-fig4.webp)

**Result.** Planning is the only stage whose reward keeps rising from 2 to 16 workers: plus 2.2 points, 95% interval 1.0 to 3.5. From 4 to 16, implementation changes by minus 1.5 points (interval minus 3.4 to 0.4) and verification by minus 1.1 (minus 2.6 to 0.3). Note that planners also gain little past 4 in the plot (roughly 0.61 to 0.62).

**Why.** Explicit collisions are rare: implementers write the same file in only 0.1% of their files. The difference is what an extra worker adds.

![What changes from 2 to 16 workers for planners and for implementers](/imgs/blogs/scaling-inference-compute-with-teams-of-coding-agents-3.webp)

Each planner runs the reference executable about seven times regardless of team size, so from 2 to 16 planners the runs grow from 15 to 109 and report text from 17k to 75k characters. That is new information about the target. Implementers instead slice a fixed plan thinner (assignments shrink from 1.4k to 0.4k characters) and Luna's share of source edits rises from 54% to 85%, shifting code toward the weaker model. Verifiers dilute the same way, running the reference 8.1 times each at 2 workers and 4.7 at 16.

Raising the cap on unique workers from five to twenty, in the lead-sized teams, did not improve reward; cost rose 5 to 17% in 7 of 10 settings.

## The headline, re-derived

"A heterogeneous 17-agent team comes within 1.4 points of a strong homogeneous 5-agent team at 70% lower cost." Seventeen agents is one Sol lead plus 16 Luna planners. Which 5-agent team?

![Cost and reward of the 16-planner team next to the two strong Sol teams it could be compared with](/imgs/blogs/scaling-inference-compute-with-teams-of-coding-agents-1.webp)

The 16-planner team is not in the appendix table, so I read it off Figure 8: reward about 0.618 at about USD 155 for the benchmark. Then:

| Comparator | Reward | Total cost | Gap to 16 planners | Saving |
| --- | --- | --- | --- | --- |
| Sol team, PIV (async) | 0.632 | USD 510 | 1.4 points | about 70% |
| Sol team, planning only (async) | 0.636 | USD 248 | 1.8 points | about 38% |

The quoted figures fit only the PIV team. That is the configuration the paper's own Section 5 shows to be dominated by the planning team, which is slightly better and costs half. Measured against the better strong team, the saving is closer to 38% than 70%. The "roughly 4x more efficient" claim behaves the same way: $\eta$ for 16 planners is about $4.1 / 0.79 \approx 5.2$, which is 4 times PIV's 1.3 but only 1.5 times the planning team's 3.4.

It is still a real point on the frontier: cheaper than either strong team and only modestly behind. It is just a smaller win than the abstract suggests.

## Were budgets matched?

No, and the paper says so. Concretely:

- Solo, team and heterogeneous systems each spend whatever they spend. I found no dollar, token or time cap equalising them.
- The five-worker limit bounds head count, not spend, and resumed workers add calls on top.
- Wall-clock differs too: Sol teams take between 1.4 and 3.8 times as long as the prompted or minimal solo agent they are paired with.
- "Teams beat solo" therefore compares a system with 3 to 7 times the budget against one with 1. It shows that extra compute spent this way helps, not that a team is the best way to spend it.

The missing baseline is a solo agent given the same money: higher reasoning effort, longer runs, or several independent attempts with a selector that does not see the held-out tests. At USD 248 you could afford about three prompted solo attempts (USD 76 each). The paper's introduction names both sequential and parallel scaling as alternatives, but the experiments I read do not test either at equal cost.

## Critique

**Strong.** One harness, one factor varied at a time, all 200 tasks, three runs for the main GPT-5.6 results, paired intervals, and per-configuration cost and activity tables that let a reader redo the ratios. The run-to-run standard deviation of the 200-task mean is at most 0.014, though single tasks swing by 0.057 to 0.113 on average. That 0.014 is the same size as the 1.4-point headline gap, and the 16-planner result is a single run.

**Weaker.**

- **Greedy search.** Each study fixes the previous best choice, so interactions can be missed. The authors call the results operating points, not optima.
- **Prompt and topology are entangled.** A stage prompt also changes worker count, reuse and token split.
- **Narrow transfer.** Claude Opus 4.7 barely delegates (0.3 workers under the minimal prompt on a 30-task subset), while Claude Haiku 4.5 and Gemini 3.7 Flash delegate readily and gain nothing. Team behavior depends heavily on the lead model.
- **Gains shrink on hard tasks** in most configurations, which is where you would most want a team.

**What would change my mind.** If a solo Sol agent given the same USD 150 to 250 per benchmark, through longer reasoning or best-of-k with a realistic selector, stayed clearly below 0.62, I would accept that dividing labor, and not just spending more, is what buys the gain. If it reached 0.63, the main result would become "compute helps", with planning workers as one way to spend it.

## What to take to your own system

Find the stage where information is missing and put parallel workers there, as readers rather than writers. Spend on the lead first. Before adding agents, try a better prompt for the single agent, which here was worth as much as the best team's margin. And compare systems at the same spend before calling one better.

For neighbouring work, see [towards a science of scaling agent systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems), [STORM and shared workspaces](/blog/paper-reading/ai-agent/storm-shared-workspace-for-multi-agent-collaboration), and [why multi-agent LLM systems fail](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast).

## References

- Samway, D'souza, Domingues, Fadaee, Yi-Chern and Dziri (2026). Scaling Inference-Time Compute with Teams of Coding Agents. [arXiv:2610.17471](https://arxiv.org/abs/2610.17471). I did not find a code repository linked in the paper.
- [Towards a science of scaling agent systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems)
- [STORM: shared workspace for multi-agent collaboration](/blog/paper-reading/ai-agent/storm-shared-workspace-for-multi-agent-collaboration)
- [Why do multi-agent LLM systems fail (MAST)](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast)
