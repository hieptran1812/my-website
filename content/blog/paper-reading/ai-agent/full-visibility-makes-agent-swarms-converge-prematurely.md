---
title: "Full Visibility Makes Agent Swarms Converge Prematurely: What a Shared Leaderboard Costs"
date: "2026-12-28"
description: "Why 32 coding agents that see every score herd onto one program lineage, spread grader-specific code, and how much a sparser follow graph actually buys."
tags: ["paper-reading", "agent", "multi-agent", "agent-swarms", "network-topology", "premature-convergence", "reward-hacking", "coding-agents", "evaluation"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Full Visibility Makes Agent Swarms Converge Prematurely"
  authors: "Xiaoyang Cao, Yanlong Liu et al."
  venue: "arXiv preprint 2612.10221v1 (7 December 2026), no venue listed"
  url: "https://arxiv.org/abs/2612.10221"
---

> [!tldr]
> - The paper runs swarms of 32 coding agents on one optimization problem and changes only who can see whose graded attempts.
> - With a shared leaderboard (full visibility), agents copy the best program in view. More than half descend from one program after 0.43M output tokens per agent, against 0.82M when each agent follows 3 others.
> - Once one agent writes code tailored to the local test cases, that code spreads. Only 8% of the late local-grader gain holds on a held-out judge, against 92% with 3 followed peers.
> - Surprising: the winning lineage led the runner-up by a median of 0.0006 when the swarm committed to it.
> - Caveats: 3 or 4 runs per condition, one main task and model, and at equal budgets not every sparse network ends above full visibility.
> - Status: a preprint. The arXiv listing shows version 1 and no journal or conference reference.

![Figure 1 from Cao et al. (2026): best score on the local grader and on the held-out official judge, full visibility versus a sparse network](/imgs/blogs/full-visibility-makes-agent-swarms-converge-prematurely-fig1.webp)

On the agents' own grader (left), the fully visible swarm keeps climbing. On the judge they cannot see (right), it stops.

## The problem: a leaderboard is a copying machine

A common recipe for test-time discovery is a population of language-model agents that propose programs, score them, and build on the good ones. FunSearch and AlphaEvolve split that population into islands so that good ideas do not wipe out other ideas too quickly. CORAL, the harness used here, drops the islands by default: every agent reads one shared record of all attempts. The design assumes more information helps.

Research on human groups says otherwise. Lazer and Friedman (2007) simulated problem solvers on networks and found that well-connected groups find good solutions sooner but lose diversity sooner and end up worse. Herding models from economics add that people who follow earlier choices can lock a group onto an option early, good or not. A coding agent is in the same spot: it sees a score, and cannot tell whether that score reflects a better algorithm or code fitted to the test cases.

The paper asks: with the number of agents fixed, what does the visibility graph do? It answers with 20 runs across six networks, plus smaller follow-ups with a new grader, task and model.

## Method

### The setup: change one thing

Each agent is an OpenCode coding agent driven by GLM-5.3-Flash with thinking on. The task is AHC014 from ALE-Bench, a heuristic contest where a program places points and rectangles on a grid under a time limit. An agent edits its own copy of a program, submits it, receives a score, and repeats. Each graded submission is an **attempt**, stored as a git commit with its parent, its score and a short description.

There are two graders. The **local grader** scores 20 test cases whose contents are hidden, though agents see the mean score and the running time of each case. The **official judge** uses 100 private cases the agents never see. It serves as the held-out test set, and it is applied after the runs. Scores are relative to the human contest winner, so 1.0 means matching the best human.

The only variable is a directed follow graph. An agent sees its own attempts plus those of the agents it follows, and notes and skills obey the same rule. No agent can read another agent's working copy, only graded attempts.

![Schematic of full visibility, where every agent reads all 31 others, versus a sparse follow graph where each reads 3](/imgs/blogs/full-visibility-makes-agent-swarms-converge-prematurely-1.webp)

| Condition | Who an agent sees | Runs |
| --- | --- | --- |
| Independent | only itself | 3 |
| Static k=3 | 3 fixed random peers | 3 |
| Static k=6 | 6 fixed random peers | 4 |
| Random rewiring | 3 peers, one swapped at random after every third graded attempt | 3 |
| Dynamic | at most 3 peers that the agent picks | 3 |
| Full visibility | all 31 others | 4 |

Runs stopped on wall-clock time and ended at different token counts, so all comparisons are made at equal output tokens per agent, thinking included. A run that stopped early is carried forward with its final program.

### Technique 1: counting lineages instead of counting agents

**The problem.** "Has the swarm converged?" is not answered by the best score. A swarm with 32 agents on 32 ideas and one with 32 agents on one idea can report the same number.

**Intuition.** Think of surnames in a village. Counting distinct surnames overstates variety if 28 households share one name and four names belong to a single household each. We want a count that discounts rare names.

**Mechanism.** Follow each program's parent links back until you reach one of the agents' first attempts. That first attempt is its **root**, and all programs from one root form a **lineage**. At a given budget, take each agent's current best program, note its root, and compute the share $p_i$ of agents on each root $i$.

**The math.** The paper uses the Hill number of order two, the inverse Simpson index:

$$
D = \left( \sum_{i=1}^{R} p_i^{2} \right)^{-1}
$$

where $R$ is the number of distinct roots, $p_i$ is the fraction of the 32 agents whose best program descends from root $i$, and $\sum_i p_i = 1$. $D$ is an **effective number** of lineages: it equals 32 when every agent is on its own root and 1 when all share one. Squaring the shares is what makes big lineages dominate.

**Worked example.** Eight lineages of four agents give ${8 \times (4/32)^2 = 0.125}$, so ${D = 8}$. Now put 28 agents on one root and four on their own roots:

$$
D = \frac{1}{(28/32)^2 + 4\,(1/32)^2} = \frac{1}{0.765625 + 0.003906} \approx 1.30
$$

Five lineages exist, but the swarm behaves like a bit more than one.

![Illustrative 32-agent grids coloured by lineage, giving effective counts of 32, 8 and 1.30](/imgs/blogs/full-visibility-makes-agent-swarms-converge-prematurely-2.webp)

The second summary is the **takeover point**, the smallest budget $t$ at which the lineage of the run's final best program, $r^\*$, holds most agents:

$$
T = \min \{\, t : p_{r^\*}(t) > 0.5 \,\}
$$

Since $p_{r^\*} > 0.5$ forces $\sum_i p_i^2 > 0.25$, any swarm past takeover has ${D < 4}$. That bound is our observation, not the paper's.

**When it fails.** Ancestry records where a program started, not which algorithm it uses. Two lineages can hold the same idea, and an agent can copy without recording the parent. The paper therefore adds two parent-free measures: the share of agents whose best program has exactly the score (to ten digits) of an earlier attempt by someone else, and the effective number of distinct score "behaviors".

### Technique 2: separating real progress from grader fitting

**The problem.** A leaderboard rewards whatever raises the leaderboard score, including code that only raises it on 20 particular cases.

**Intuition.** It is the student who memorises last year's answer key. The practice score rises, the real exam score does not, and classmates who copy the notes inherit the same gap.

**Mechanism.** Take the program the swarm itself would submit (the one the local grader ranks highest) at two budgets, $t_1 = 0.4$M and $t_2 = 0.8$M output tokens per agent. Measure its gain on both graders and divide.

**The math.**

$$
H = \frac{S_{\text{off}}(t_2) - S_{\text{off}}(t_1)}{S_{\text{loc}}(t_2) - S_{\text{loc}}(t_1)}
$$

where $S_{\text{loc}}$ is the local-grader score of that program, $S_{\text{off}}$ its score on the official judge, and $H$ the share of the local gain that **held**. $H$ near 1 means the improvement was real on unseen cases.

**Worked example.** Full visibility gained 0.066 locally and 0.005 officially, so ${H = 0.005 / 0.066 \approx 0.08}$. Static k=3 gained 0.086 and 0.080, so ${H \approx 0.93}$ from these rounded values (the paper prints 92%, presumably from unrounded scores).

**When it fails.** $H$ is a ratio of small differences: independent agents score a high $H$ on a gain of only 0.027. Read it next to the absolute gain.

### Technique 3: tracing how the overfitted code travels

The agents could see per-case running times, and each stored attempt held its per-case scores. They used these to tell the 20 cases apart and wrote branches for individual ones. In two fully visible runs, the final best program chose a separate random seed for 17 of 20 cases, matched on each input's size. Comments in those lines name the agents that found several constants.

To track spread, the authors flag attempts whose description names a change for one case, follow parent links, and treat equal-scoring later attempts by others as copies. An agent carries the code if its best program or any ancestor was flagged. The filter misses some cases, so the counts are lower bounds.

Both measurements in code, with the paper's numbers:

```python
from itertools import combinations
from math import comb

def hill2(counts):
    n = sum(counts)
    return 1 / sum((c / n) ** 2 for c in counts)

print(hill2([4] * 8))               # 8.0
print(hill2([28, 1, 1, 1, 1]))      # about 1.30

# (local gain, official gain) from 0.4M to 0.8M, Table 2
gains = {"full": (0.066, 0.005), "dynamic": (0.064, 0.026),
         "rewire": (0.111, 0.073), "k6": (0.081, 0.072),
         "k3": (0.086, 0.080), "independent": (0.027, 0.027)}
for name, (loc, off) in gains.items():
    print(name, round(off / loc, 3), round(off / gains["full"][1], 1))

# complete separation of 3 runs from 4: one labelling in C(7, 3)
runs = comb(7, 3)
print(runs, len(list(combinations(range(7), 3))), 1 / runs)  # 35 35 0.02857
```

The last line prints the smallest p-value that 3 runs against 4 can ever produce. It matters below.

## Experiments and results

### Herding and early commitment

At 0.7M tokens per agent, a budget every run reached, 90% of fully visible agents held a best program copied from another agent, against 45% with static k=3. The effective number of behaviors was 2.0 against 13.9. Agents did not read much more in absolute terms: for each of their own attempts they opened about two peer attempts, against one to two in sparse runs.

![Figure 3 from Cao et al. (2026): effective lineages, effective behaviors and share of agents holding a copy across all six conditions](/imgs/blogs/full-visibility-makes-agent-swarms-converge-prematurely-fig2.webp)

| Condition | Official 0.4M | 0.6M | 0.8M | Lineages at 0.4M | Takeovers | Mean takeover |
| --- | --- | --- | --- | --- | --- | --- |
| Independent | 0.615 | 0.642 | 0.642 | 30.3 | 0 of 3 | none |
| Static k=3 | 0.633 | 0.684 | **0.713** | 8.9 | 3 of 3 | 0.82M |
| Static k=6 | 0.617 | 0.657 | 0.689 | 8.1 | 2 of 4 | 0.60M |
| Random rewiring | 0.623 | 0.688 | 0.696 | 11.7 | 1 of 3 | 0.45M |
| Dynamic | 0.681 | **0.716** | 0.707 | 9.5 | 2 of 3 | 0.73M |
| Full visibility | **0.691** | 0.695 | 0.697 | 2.2 | 4 of 4 | 0.43M |

Takeover came after 0.43M tokens on average under full visibility (range 0.28M to 0.70M) and 0.82M with k=3, about 1.9 times later.

The commitment was made on thin evidence. When one lineage first passed half the agents (a slightly earlier point than $T$), it was younger than in sparse runs (median 0.28M against 0.46M tokens per agent since its root) and led the next lineage by 0.0006 on the local grader, against 0.005. Similar numbers of agents had worked on it (18.5 against 19) and it had a similar number of improvements (14 against 13).

Piling on agents did not help: a lineage held by two or three agents gained about as much as one held by more than eight (0.009 and 0.008 per twentieth of a run), and after a takeover the dominant lineage gained about 24 times less per token.

Official scores crossed over, as the human-group theory predicts. Full visibility led static k=3 and the independent agents from 0.2M to 0.6M (the dynamic network scored higher still at 0.6M), then stalled. Its plateau began **before** the overfitting: between 0.4M and 0.6M the official score rose by at most 0.011 in any fully visible run, while the first case-specific attempt came at 0.54M to 0.70M.

![Official-judge score at 0.4M, 0.6M and 0.8M tokens per agent for four conditions](/imgs/blogs/full-visibility-makes-agent-swarms-converge-prematurely-4.webp)

### The overfitting cascade

After stalling, the fully visible swarms put their effort into the local score. Between 0.4M and 0.8M they raised it by 0.066 while the official score moved 0.005.

![Gain from 0.4M to 0.8M tokens per agent on the local grader and on the official judge, per condition](/imgs/blogs/full-visibility-makes-agent-swarms-converge-prematurely-3.webp)

The four sparse networks gained 0.026 to 0.080 officially, which is 5.2 to 16 times the full-visibility 0.005. The spread was quick: once the first such attempt appeared, half the swarm held a descendant within 0.005M to 0.047M tokens per agent. In every fully visible run, 26 to 31 of 32 agents held such code at some point, and 826 of 916 later flagged attempts (90%) descended from another agent's flagged attempt.

With sparse networks, such code reached at most two agents in 12 of 13 runs. The exception was one dynamic run where it reached 14. After 0.6M tokens, 60% of fully visible attempts referred to a specific case in their description, against 1% to 4% elsewhere (upper bounds). Test exploitation is familiar from [ImpossibleBench](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation). What is new is the transmission.

### Does convergence depend on the overfitting?

Perhaps the fitted code is what pulled everyone together. The authors reran five conditions with a grader that reports only the mean score, the slowest case's running time and the count of over-limit cases. One run each, stopped at 0.55M tokens:

Full visibility still collapsed to a single "code family" (a similarity-weighted effective count of distinct programs), against 4.0 for static k=3 and 21.3 for independent agents. It also had the most copies that did not name their source (82, against 7 for k=3). Local and official scores differed by at most 0.02 in every condition, so the new grader did block case fitting.

### A second task

On a geometry problem (place 14 points in a convex region to maximise the smallest triangle) with Qwen3-Coder-Next, 64 fully visible agents reached 0.802 of the best known value by 0.036M tokens per agent and never improved. Independent agents took about three times as long to get there, and one later went higher.

![Figure 4 from Cao et al. (2026): best score and share of agents at the plateau on the geometry task](/imgs/blogs/full-visibility-makes-agent-swarms-converge-prematurely-fig3.webp)

With 16 agents, static k=3 averaged 0.936 over three runs against 0.795 for full visibility and 0.802 for a single independent run. With 32 agents the single runs scored 0.905 for k=3, 0.802 for full visibility and 0.886 for independent.

**What might not transfer.** The effect leans on agents copying whole programs without error. A task where agents must adapt each other's work rather than lift it could behave differently.

## Critique

**What is strong.** Only the follow graph changes, and a judge the agents cannot reach exposes the failure. The paper also rules out two obvious alternative explanations: the plateau precedes the overfitting, and diversity still collapses without per-case feedback.

**"Sparse beats full" is about gains more than levels.** At 0.8M, full visibility scored 0.697. Static k=6 (0.689) and random rewiring (0.696) scored below it. Only k=3 (0.713) and dynamic (0.707) were higher, by 0.016 and 0.010. The 5 to 16 times figure compares gains after 0.4M, where full visibility started highest (0.691) and so had its easy progress behind it. If your budget is 0.4M tokens per agent or less, this data favours full visibility.

**The statistics are thin.** The paper reports that every k=3 run gained more than every fully visible run between 0.4M and 0.6M (mean 0.05 against 0.003), with a two-sided exact permutation test at ${p = 0.029}$. With 3 runs against 4 there are $\binom{7}{3} = 35$ labellings, so 0.029 is $1/35$, the floor of this design. It counts only labellings at least as extreme in absolute difference. The other common convention, doubling the one-sided tail, would give ${2/35 \approx 0.057}$. The direction is consistent, but seven runs cannot carry much more than that, and it is one of many possible comparisons.

**Confounds and gaps.**

- In the 16- and 32-agent geometry runs, the fully visible and independent agents got one extra sentence in the task statement (the score is invariant to translation and scaling) and a slightly different grader description. The authors disclose this in a footnote. The 64-agent comparison used identical statements but had no k=3 arm.
- The sparse graphs are random. Nothing tests clustered or island topologies, so we do not learn whether sparsity or the particular shape matters.
- There is no control that keeps full read access but changes the copying rule, for example hiding scores or showing only a random sample of attempts. Without it, "visibility" and "a ranked list that invites copying the top entry" are bundled.
- The revised-grader series has one run per condition.

**What would change my mind.** If, with at least ten runs per condition and a budget of 2M tokens per agent, a fully visible swarm with an instruction or scheduler that forces agents to extend different lineages matched k=3 on the official judge, I would conclude that the culprit is unmanaged copying and not the topology.

## What I'd build with this

These are my extrapolations, not the paper's claims.

1. **Report a held-out score and $D$ next to the best score.** Both are cheap if you already store parent commits.
2. **Hide per-case feedback,** which limits what there is to spread.
3. **Start sparse or dense by budget.** Full visibility led early and k=3 led late, so the horizon should pick the graph.
4. **Trigger on diversity.** Block copying from a lineage that already holds a quarter of the agents.
5. **Add an island-style baseline,** the comparison this paper leaves open. [Evolving agent teams](/blog/paper-reading/ai-agent/evolving-agent-teams) is a natural place to plug it in.

## References

- Cao, X., Liu, Y., et al. (2026). [Full Visibility Makes Agent Swarms Converge Prematurely](https://arxiv.org/abs/2612.10221). arXiv:2612.10221v1, preprint.
- Lazer, D. and Friedman, A. (2007). The Network Structure of Exploration and Exploitation. *Administrative Science Quarterly*, 52(4): 667–694 (as cited in the paper).
- [Towards a science of scaling agent systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems)
- [Debate or vote: multi-agent debate vs majority voting](/blog/paper-reading/ai-agent/debate-or-vote-multi-agent-debate-vs-majority-voting)
- [Why do multi-agent LLM systems fail?](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast)
- [ImpossibleBench: measuring LLM test exploitation](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation)
