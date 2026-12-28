---
title: "Huxley-Gödel Machine: Choosing Which Coding Agent to Evolve by Scoring Its Whole Lineage"
date: "2026-12-28"
description: "How the ICLR 2026 Huxley-Gödel Machine replaces benchmark score with a clade-level statistic to guide self-improving coding agents, and how much of its headline survives a recount."
tags: ["paper-reading", "agent", "self-improving-agents", "coding-agents", "huxley-godel-machine", "thompson-sampling", "swe-bench", "multi-armed-bandits", "iclr-2026"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Huxley-Gödel Machine: Human-Level Coding Agent Development by an Approximation of the Optimal Self-Improving Machine"
  authors: "Wenyi Wang, Piotr Piękos et al."
  venue: "ICLR 2026"
  url: "https://proceedings.iclr.cc/paper_files/paper/2026/file/821d20219c2f14850af1b5220f0ed13f-Paper-Conference.pdf"
---

> [!tldr]
> - **Claim.** A coding agent's benchmark score is a poor guide to how good its *descendants* will be. Pool the pass and fail counts of an agent and all its descendants (its *clade*) and use that to decide whom to mutate next.
> - **Method.** The Huxley-Gödel Machine (HGM) applies Thompson sampling to those pooled counts, evaluates one agent on one task at a time, and grows the tree on a fixed schedule.
> - **Headline.** On a 60-task SWE-bench Verified subset it reaches 56.7% against 53.3% for the Darwin Gödel Machine, using 517 versus 1231 allocated CPU-hours.
> - **Where it is thin.** 3.4 points on 60 tasks is two tasks. The "beats the best human-designed agent" result on SWE-bench Lite is one task on the unseen split. No ablation isolates the clade statistic.

## The problem: which parent should you breed from?

A self-improving coding agent is a program that edits its own source code. You start with one agent, ask it to modify itself, test the child on coding tasks, and repeat. The children form a tree. Every step raises the same question: which node in the tree should produce the next child?

The obvious answer is the node with the best benchmark score. The Self-Improving Coding Agent (SICA) does exactly that, and the Darwin Gödel Machine (DGM) samples parents using the score and the number of children each already has. The paper's objection is that a score measures how well an agent solves tasks, while what you want from a parent is how well it *produces better agents*. The authors call the latter **metaproductivity** and the gap the **Metaproductivity-Performance Mismatch**.

Think of breeding racehorses. The fastest horse is not necessarily the best sire. If you want to know which horse to breed from, you look at how its offspring and their offspring actually run. Huxley's term for an ancestor together with all its descendants is a clade, which gives the method its name.

![Figure 1 from Wang et al. (ICLR 2026): correlation with metaproductivity (left) and best-found accuracy against allocated CPU-hours (right)](/imgs/blogs/huxley-godel-machine-clade-metric-self-improvement-fig1.webp)

The left panel is the motivating evidence: predictors built from an agent's own score correlate weakly with what its descendants achieve. The right panel is the efficiency claim. One warning before you read the right panel closely: its legend colours DGM orange (ending at 50%) and SICA green (ending at 53.33%), while the paper's Table 2 gives DGM 53.3% and SICA 50.0%. The 2.38x arrow spans to the orange curve and matches DGM's hours, so either the two accuracy labels or the legend disagree with the table. I could not resolve which from the text.

## Self-improvement as tree search

The paper's first useful move is to write the whole family of methods in one vocabulary. An archive $\mathcal{T}$ is a tree of agents whose root $a_0$ is the initial agent. At each step a policy $\pi$ chooses one of two kinds of action: *modify* agent $a$ (which adds a child) or *evaluate* agent $a$ on one more task. When the budget runs out the policy returns one agent, and the objective is $J(\pi) = \mathbb{E}[U(a_{\text{final}})]$, where $U$ is the fraction of downstream tasks an agent solves.

Seen this way, a method is three sub-policies: whether to expand or evaluate, which parent to expand, and which agent to evaluate. SICA and DGM always expand, then immediately evaluate the new child on a batch of tasks. The paper's example of the cost: a child that fails nine tasks in a row keeps consuming evaluations while an older, partly successful agent is ignored.

## Technique 1: clade-metaproductivity

**The problem it solves.** You want a number for each node that says how promising evolution *from here* is.

**The ideal quantity.** Imagine you could run the search to the end many times. Clade-metaproductivity (CMP) is the expected utility of the best agent that ends up in $a$'s subtree:

$$
\mathrm{CMP}_\pi(\mathcal{T}, a) = \mathbb{E}_{\mathcal{T}_B \sim p_\pi(\cdot \mid \mathcal{T}, a)}\Big[\max_{a' \in C(\mathcal{T}_B, a)} U(a')\Big]
$$

Here $\mathcal{T}_B$ is the final tree after spending the whole budget, $p_\pi$ is the distribution over final trees when policy $\pi$ continues from $\mathcal{T}$, and $C(\mathcal{T}_B, a)$ is the clade: the subtree rooted at $a$, including $a$. This form assumes the final-selection score equals the true utility.

You cannot compute it, because it depends on the future.

**The estimate.** HGM pools what has already been observed. With $n_s(a)$ and $n_f(a)$ the tasks agent $a$ passed and failed, define clade counts and their ratio:

$$
n^C_s(a) = \sum_{a' \in C(a)} n_s(a'), \qquad n^C_f(a) = \sum_{a' \in C(a)} n_f(a'), \qquad \widehat{\mathrm{CMP}}(a) = \frac{n^C_s(a)}{n^C_s(a) + n^C_f(a)}
$$

This is a weighted mean of the pass rates in the clade, each agent weighted by how many tasks it has been tried on.

**A worked example** (numbers invented for illustration). Agent A passes 7 of 10 tasks and agent B passes 5 of 10. Score-based search breeds from A. But A's two children pass 3 and 2 of 10, while B's pass 8 and 7.

![A tree where agent A scores higher than agent B but B's clade has the higher pooled pass rate](/imgs/blogs/huxley-godel-machine-clade-metric-self-improvement-1.webp)

A's clade is $(7+3+2)/30 = 40\%$. B's is $(5+8+7)/30 = 67\%$. The clade statistic breeds from B. The root pools everything, $36/70 = 51\%$, so a parent is always diluted by its weak branches.

**Where the estimate and the ideal differ.** The ideal is an expected *maximum* over a future tree. The estimator is a *mean* over the current one. The paper's answer is that the evaluation policy spends more trials on strong agents, so the weighted mean drifts toward the maximum, which they call a soft maximum. That is a reasonable heuristic, but no bound is given on how close it gets.

**When it fails.** A fresh node has no descendants, so its clade statistic is just its own noisy score. A lineage with one brilliant leaf and many failures also looks mediocre under a mean, even though the maximum, which is what you care about, is high.

## Technique 2: the Gödel Machine connection

Schmidhuber's Gödel Machine rewrites its own code only when it can *prove* that the rewrite raises expected utility. That is optimal and impractical, because such proofs are rarely available. The paper's Theorem 1 says: in a simplified setting, an oracle for the true CMP is enough to behave like a Gödel Machine.

The simplifying assumption (Assumption 1) matters more than the theorem. Only the final agent counts, evaluations are repeatable and reset between trials, proofs are free, and every self-modification costs exactly one budget unit. In that setting the authors define a partially observed decision process where the policy sees a parent, a child and the remaining budget, and chooses accept or reject. Agents above the current clade can never be reached again, so CMP coincides with the action-value function:

$$
\mathrm{CMP}_\pi\big((\mathcal{T}, a_p, a_c, b),\, a\big) = Q_\pi\big((\mathcal{T}, a_p, a_c, b),\, a\big)
$$

where $a_p$ and $a_c$ are the current parent and child, $b$ is the remaining budget, and $a$ is the agent chosen as next parent. An agent that knows the true $Q$ and acts greedily on it is optimal by the Bellman equation.

Read plainly, the theorem says that if you knew the value of each choice you would choose optimally. It is correct and it motivates the statistic, but it carries no guarantee to HGM, which uses an estimate, in a setting where it may expand any node in the tree.

## Technique 3: Thompson sampling with a budget-aware temperature

**The problem it solves.** Picking the current best clade every time would starve nodes that were unlucky early. You need exploration.

**Intuition.** Keep a belief curve over each agent's true pass rate. To choose, draw one random guess from every curve and take the highest guess. Uncertain agents have wide curves and sometimes draw high, so they get tried. Well-measured weak agents rarely win.

**The math.** For pass-or-fail data the belief curve is a Beta distribution. To expand, HGM draws for every node and takes the largest:

$$
S_C(a) \sim \mathrm{Beta}\Big(\tau\,(1 + n^C_s(a)),\; \tau\,(1 + n^C_f(a))\Big), \qquad a^\star = \arg\max_a S_C(a)
$$

To evaluate, it does the same with the agent's *own* counts $n_s(a)$ and $n_f(a)$, then gives the winner one more task. So the choice of parent looks at lineages, and the choice of what to measure looks at individuals.

The multiplier $\tau$ is the new part. In the experiments $\tau = B/b$, where $B$ is the total budget and $b$ the remaining budget. Multiplying both Beta parameters leaves the mean unchanged and shrinks the spread. At the start $\tau = 1$. Halfway through $\tau = 2$. With a tenth left, $\tau = 10$. On the last step of an 800-evaluation run, $\tau = 800$ and the choice is effectively greedy.

**A worked example.** Agent X has 3 passes and 1 failure, agent Y has 12 passes and 8 failures. The curves are Beta(4, 2) and Beta(13, 9), with means 0.67 and 0.59. I simulated four million draws per setting: X wins 66% of them at $\tau = 1$, 76% at $\tau = 4$ and 91% at $\tau = 16$.

![Beta posteriors for two agents at tau equal to 1 and 16, showing both curves narrowing and the leader winning more draws](/imgs/blogs/huxley-godel-machine-clade-metric-self-improvement-2.webp)

**When it fails.** Sharpening assumes the late leader is really the leader. A node born near the end has few observations, yet $\tau$ scales those few up as if they were many, so three lucky passes can look like certainty.

## Technique 4: deciding when to grow the tree

Borrowing from infinite-armed bandits (the UCB-Air strategy), HGM keeps the number of agents tied to the number of evaluations $N$. It expands when

$$
N^{\alpha} \ge |\mathcal{T}|, \qquad \alpha = 0.6
$$

and otherwise evaluates. The exponent below one means the tree grows more slowly than the evidence, so agents accumulate trials over time. By my arithmetic, 800 evaluations support about 55 agents (roughly 14.5 evaluations each), and 8000 support about 220 (roughly 36 each).

![Tree size following n to the power 0.6 and the sharpening factor tau rising steeply at the end of an 800 evaluation budget](/imgs/blogs/huxley-godel-machine-clade-metric-self-improvement-3.webp)

Because the two actions are decoupled, they can also run asynchronously: each CPU starts a new expansion or evaluation as soon as it finishes the last. This introduces a bias the authors are candid about. Easy tasks finish first, so young agents look better than they are. They report the bias is "barely observed" after more than 50 evaluations. Compare that with the average of 14.5 in an 800-evaluation run: most nodes plausibly never reach that regime. The run also starts with five expansions of the root so early evaluations have something to choose from.

## The final pick

At the end HGM returns the "best-belief" agent, one with a high conservative estimate and not merely a high raw pass rate. The paper writes

$$
a_{\text{final}} = \arg\max_{a \in \mathcal{T}} I_\epsilon\big(1 + n_s(a),\; 1 + n_f(a)\big), \qquad \epsilon = 1
$$

with $I$ the regularized incomplete beta function. As written this cannot be what was run. $I_x$ is the cumulative distribution of the Beta, so $I_1 = 1$ for every agent and all of them tie. The surrounding text speaks of the "highest $\epsilon$ percentile of the utility posterior", which suggests a quantile (the inverse of $I$), perhaps the 1st percentile. The released code would settle it; I did not check it.

The idea itself is sound. An agent with 3 of 3 has a 5th-percentile pass rate of about 0.47, while one with 40 of 60 has about 0.56, so a lower quantile prefers the well-measured agent despite its lower raw score.

The full loop, as the paper states it:

![Algorithm 1 from Wang et al. (ICLR 2026): the Huxley-Gödel Machine procedure](/imgs/blogs/huxley-godel-machine-clade-metric-self-improvement-fig2.webp)

## Results

### Does the clade statistic predict better?

For each node the authors take the best pass rate among its descendants (excluding itself) as ground truth, then correlate each method's predictor with it.

![Table 1 from Wang et al. (ICLR 2026): Pearson correlation between each estimator and empirical clade-metaproductivity](/imgs/blogs/huxley-godel-machine-clade-metric-self-improvement-fig3.webp)

Weighted by evaluation count, HGM leads clearly on both datasets (0.778 and 0.626). Unweighted, the lead on the 60-task subset is small: 0.512 against SICA's 0.444.

Two things limit what this shows. HGM's predictor reads results from the node's descendants, the same population the target is a maximum over. The authors remove the root and the branch containing the maximum to curb leakage, but sibling branches remain, while the baselines see only the node's own score. Also, the protocol analyzes the tree each method produced, so as I read it the three rows are computed on different trees.

### Does the search find better agents?

All methods start from the same agent, get 800 task evaluations, and use GPT-5 to write modifications and GPT-5 mini to solve SWE-bench tasks (Qwen3-Coder models for Polyglot).

| Method | SWE-Verified-60 | CPU-hours | Polyglot | CPU-hours |
| --- | --- | --- | --- | --- |
| Initial agent | 40.0% | n/a | 20.3% | n/a |
| SICA | 50.0% | did not finish | 25.4% | 572 |
| DGM | 53.3% | 1231 | 27.1% | 2385 |
| HGM | 56.7% | 517 | 30.5% | 347 |

The speed ratios check out: $1231/517 = 2.38$ and $572/347 = 1.65$. The paper quotes 6.86x against DGM on Polyglot; the rounded hours give 6.87, a harmless difference. SICA hit context-length errors after 360 of its 800 evaluations on the SWE subset.

The accuracy gaps need care. On 60 tasks, 56.7%, 53.3%, 50.0% and 40.0% are 34, 32, 30 and 24 tasks. A simple binomial standard error at 55% on 60 tasks is about 6.4 points, and no repeated runs or error bars are reported. The gain over the initial agent is large. The ordering of the three methods is suggestive, with the Polyglot result pointing the same way.

### Against human-designed agents

On the full 500-task SWE-bench Verified with 8000 evaluations, the agent goes from 53.2% to 61.4%, which is 266 to 307 tasks. The benchmark used to report this number is the one searched against.

The fairer test is SWE-bench Lite, 300 tasks of which 93 overlap with Verified. The paper reports a "filtered" score on the other 207 and a "standard" score on all 300.

| Agent and model | Filtered | Standard |
| --- | --- | --- |
| Initial agent, GPT-5 mini | 34.8% | 44.0% |
| SWE-agent, GPT-5 mini | 39.6% | 47.6% |
| HGM agent, GPT-5 mini | 40.1% | 49.0% |
| SWE-agent, Claude 4 Sonnet | 48.3% | 56.7% |
| HGM agent, GPT-5 | 48.8% | 57.3% |

Converting back to task counts shows how close this is. Unseen: the HGM agent solves 83 of 207 and SWE-agent 82. Shared tasks, obtained by subtraction: 64 of 93 against 61. The shared split carries three of the four extra tasks under the standard setting (the 47.6% does not divide exactly into 300, so that count has one task of slack).

![Tasks solved on unseen and shared splits of SWE-bench Lite for the initial agent, SWE-agent and the HGM agent](/imgs/blogs/huxley-godel-machine-clade-metric-self-improvement-4.webp)

So the evolved agent clearly generalizes relative to its ancestor (72 to 83 unseen tasks). Relative to SWE-agent it is level. The GPT-5 row compares against SWE-agent running a different model, which makes "matches the best human-engineered agent" a comparison of systems, not of agent designs.

The paper also reports 27.0% on SWE-bench-Live Lite with GPT-5.1 Codex mini, against a previous leaderboard best of 24.7% at submission time. That is one sentence with no table, so I treat it as a claim I cannot examine.

**What might not transfer.** The setup leans on a benchmark that gives cheap, repeatable, binary verdicts per task, and on a fixed budget known in advance (it defines $\tau$). If your feedback is delayed, graded or non-stationary, neither the Beta belief nor the schedule applies as is. The authors report spending about 5000 US dollars across all experiments for all three methods.

## Critique

**Strong.** The framing is the best part. Separating expand, parent choice and evaluation makes three methods comparable on one page. Single-task evaluation granularity is cheap to adopt. Pooling evidence up a lineage is a few lines of bookkeeping that addresses a real failure of greedy search.

**Weak.** HGM changes at least four things at once relative to DGM: the parent statistic, single-task evaluation, the expansion schedule and asynchronous execution. The accuracy and speed results cannot be attributed to CMP. The name also invites over-reading: the theorem concerns an oracle, not the estimator.

**The missing ablation.** Run HGM unchanged, but draw the parent from each node's own counts $(n_s, n_f)$ in place of the clade counts $(n^C_s, n^C_f)$. That is a one-line change, and it is the experiment the thesis needs.

**What would change my mind.** If that ablation, over several seeds on a few hundred tasks, showed clade counts beating own counts by more than the seed-to-seed spread, I would accept the clade statistic as the cause and not one ingredient among four. If the two came out level, I would credit the gains to the scheduling and keep only that.

For related work on agents that redesign themselves, see [evolving agent teams](/blog/paper-reading/ai-agent/evolving-agent-teams), [multi-agent collaboration via evolving orchestration](/blog/paper-reading/ai-agent/multi-agent-collaboration-via-evolving-orchestration) and the [survey of self-evolving agents](/blog/paper-reading/ai-agent/a-comprehensive-survey-of-self-evolving-ai-agents-a-new-paradigm-bridging-foundation-models-and-lifelong-agentic-systems).

## References

- Wenyi Wang, Piotr Piękos, Li Nanbo, Firas Laakom, Yimeng Chen, Mateusz Ostaszewski, Mingchen Zhuge, Jürgen Schmidhuber. [Huxley-Gödel Machine](https://proceedings.iclr.cc/paper_files/paper/2026/file/821d20219c2f14850af1b5220f0ed13f-Paper-Conference.pdf), ICLR 2026.
- Code link given in the paper: [github.com/metauto-ai/HGM](https://github.com/metauto-ai/HGM).
- J. Schmidhuber, "Gödel machines: self-referential universal problem solvers making provably optimal self-improvements", 2003.
- J. Zhang et al., "Darwin Gödel Machine: open-ended evolution of self-improving agents", [arXiv:2505.22954](https://arxiv.org/abs/2505.22954).
- M. Robeyns et al., "A self-improving coding agent", [arXiv:2504.15228](https://arxiv.org/abs/2504.15228).
