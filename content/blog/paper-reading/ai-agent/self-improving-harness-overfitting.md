---
title: "Three Ways to Keep a Self-Editing Agent Harness from Overfitting"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "Self-Harness, RRSI and Mixture of Self-Improving Branches let an agent rewrite its own harness. Here is what each does about overfitting, and what its numbers can actually support."
tags:
  [
    "paper-reading",
    "agent",
    "ai-agent",
    "agent-harness",
    "self-improvement",
    "overfitting",
    "rrsi",
    "self-harness",
    "evaluation",
  ]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "RRSI: Regularized Recursive Self-Improvement of Agent Harnesses (with Self-Harness and Mixture of Self-Improving Branches)"
  authors: "Peng Xia et al.; Hangfan Zhang et al.; Haoyu Dong et al."
  venue: "arXiv 2026 preprints, not peer reviewed"
  url: "https://arxiv.org/abs/2609.24972"
---

> [!tldr]
> - A harness is the code and prompts around a frozen model. Let the agent edit it against a fixed task set and the score on that set can rise while nothing else improves.
> - [Self-Harness](https://arxiv.org/abs/2606.09498) uses a **gate**: keep an edit only if neither of two task splits gets worse.
> - [RRSI](https://arxiv.org/abs/2609.24972) uses **regularization**: fewer edits per round, a critic that rejects task-specific code, a noise floor and a token-cost rule.
> - [Mixture of Self-Improving Branches](https://arxiv.org/abs/2609.37834) uses **spread**: two searches drift onto different task subsets and a router picks one harness per input.
> - The most surprising result: in RRSI's one baseline comparison, the method with the best evolve-set score (93.0) adds 0.9 points out of distribution.
> - The catch: the three share no benchmark split, and only two report scores on tasks the search never used. All three are arXiv preprints, **not peer reviewed**.

The **harness** is everything around the weights: the system prompt, the tool descriptions, the control flow that decides when to stop, the memory files, the context management. A harness is also just source code, so an agent can read its own failures, rewrite that code, measure the result and repeat.

That loop has a familiar hole. The tasks used to score edits are finite and reused every round, and scores are noisy because the agent is stochastic. An edit can win because it encodes something about those particular tasks, because it got a lucky run, or because it stuffed the context with text that helps one grader. This is overfitting through adaptive reuse of a validation set, with a program as the thing being fitted.

## The loop all three share

Call the model $M$ (frozen), the harness $H_t$ at round $t$, and the task set used for feedback $D$. Plain harness evolution is

$$
H_{t+1} = \arg\max_{H' \in \mathcal{H}_t \cup \{H_t\}} \hat{S}(H'; D), \qquad \hat{S}(H; D) = \frac{1}{k\,|D|}\sum_{x \in D}\sum_{j=1}^{k} r(x, \tau_x^{(j)})
$$

where $\mathcal{H}_t$ is the set of candidates a proposer model wrote after reading traces, $k$ is the number of trials per task, $\tau_x^{(j)}$ is the trajectory of trial $j$ on task $x$, and $r \in [0,1]$ is the verifier's score. $\hat{S}$ is an estimate, and $H_{t+1}$ is whatever maximizes it. Nothing in the expression asks whether the gain survives outside $D$.

![The Self-Harness optimization loop: weakness mining, harness proposal and proposal validation around a fixed model](/imgs/blogs/self-improving-harness-overfitting-fig1.webp)

*Figure 2 of Zhang et al. (2026), the Self-Harness loop. The three papers differ mainly in what they put in the right-hand box, the step that decides what becomes permanent.*

First check which tasks influence which decisions.

![Three lanes showing which tasks each paper lets the proposer read, which only gate acceptance, and which the search never sees](/imgs/blogs/self-improving-harness-overfitting-1.webp)

## Way 1: a two-split gate (Self-Harness)

**The problem.** A proposer that sees failures on some tasks will write fixes for those tasks. You want to catch a fix that helps them and hurts others.

**The analogy.** A code review rule: the patch must not break the tests you did not look at while writing it.

**The mechanism.** Each round has three stages. *Weakness mining* runs the current harness and groups failed traces by a signature of three parts: what the verifier rejected, how the agent's behavior contributed, and the underlying mechanism. *Proposal* asks the same model to draft several distinct, minimal edits, each aimed at one mechanism. *Validation* evaluates each candidate on a **held-in** split (whose traces the proposer sees) and a **held-out** split (whose traces it never sees).

**The math.** With $P_{\text{in}}(H)$ and $P_{\text{ho}}(H)$ the number of passed attempts on each split, and $\Delta_{\text{in}}, \Delta_{\text{ho}}$ the change a candidate makes, it is accepted only if

$$
\Delta_{\text{in}} \ge 0, \quad \Delta_{\text{ho}} \ge 0, \quad \max(\Delta_{\text{in}}, \Delta_{\text{ho}}) > 0
$$

Trading one split against the other is rejected even if the total goes up. All accepted edits from a round are merged. The written algorithm has no separate gate on the merged result.

**Worked example.** Gaining 4 held-in passes and losing 1 held-out pass is net $+3$, yet rejected. Gaining 0 and 1 is accepted.

**Results.** The setup is three models (MiniMax M2.5, Qwen3.5-35B-A3B, GLM-5) on Terminal-Bench 2.0 (a 64-task subset), SWE-bench Verified (100 cases) and AppWorld (180 examples), with two attempts per task and a deliberately minimal starting harness.

| Benchmark, model | Held-in, initial to final | Held-out, initial to final |
| --- | --- | --- |
| Terminal-Bench, MiniMax M2.5 | 43.0 to 50.0 | 40.5 to 61.9 |
| Terminal-Bench, Qwen3.5 | 15.1 to 36.0 | 23.8 to 38.1 |
| SWE-bench, GLM-5 | 53.7 to 58.2 | 48.5 to 50.0 |
| AppWorld, GLM-5 | 47.8 to 92.2 | 41.1 to 77.8 |

All nine model and benchmark pairs improve on both splits, with overall gains up to 40.6 points (132% relative, for Qwen on AppWorld).

**Where it breaks.** The "held-out" split is not held out in the usual sense. It decides which edits survive, so it is a **validation set**. Every final number in that table was selected on. The acceptance rule guarantees that neither column can go down from one accepted step to the next, so "improves on both splits" is close to built in. The paper reports no third split that the search never touched.

The gate also has no noise margin. As a back-of-envelope of my own, not from the paper: suppose an edit does nothing, the two split deltas are independent and symmetric, and each is exactly zero with probability 0.1. Then each is non-negative with probability 0.55, and the edit passes with probability about $0.55^2 - 0.1^2 \approx 0.29$. A trajectory with 15 or 20 candidate evaluations offers many such lottery tickets. The GLM-5 SWE-bench held-out gain, 48.5 to 50.0, is one attempt out of 66.

## Way 2: regularize the search itself (RRSI)

**The problem.** A gate filters outputs. It does not stop the search from spending its effort on narrow ideas, or from accepting whatever the noise favors.

**The analogy.** Ordinary model regularization. You do not remove capacity from the network; you penalize how it gets used.

RRSI leaves every part of the harness editable and constrains both sides of the loop.

![RRSI Figure 1: gains on the evolve split against gains out of distribution for several harness evolution methods](/imgs/blogs/self-improving-harness-overfitting-fig2.webp)

*Figure 1 of Xia et al. (2026). Prior methods sit far along the evolve-split axis and low on the out-of-distribution axis.*

### On the proposal side

A candidate may bundle only a limited number of independent edits, and the limit shrinks over a run of $T$ rounds:

$$
b_t = \left\lceil b_{\min} + (b_{\max} - b_{\min}) \cdot \tfrac{1}{2}\left(1 + \cos\frac{\pi t}{T}\right) \right\rceil
$$

For coding, $b_{\max}=4$, $b_{\min}=1$, $T=20$. At $t=0$ a candidate may carry 4 edits, at $t=10$ the inside is $2.5$, so 3, and at $t=20$ it is 1. Early rounds explore; late rounds make each score change attributable to one edit. The proposer also reads the full history of accepted and rejected hypotheses, and when progress stalls, one of its two candidate slots is reserved for a component type not yet tried.

### On the selection side

Four filters apply.

1. **Leakage critic.** A model reads each diff before evaluation and rejects task names, entity names, answers and benchmark-specific logic.
2. **Noise floor.** The unchanged base harness is evaluated repeatedly to measure a noise band $\delta$. A candidate must score at least $S^\star - \delta$, where $S^\star$ is the best score so far.
3. **Cost rule.** When the gain clears the noise ($\Delta S > \delta$), the relative growth in policy tokens $\Delta C$ must satisfy $\Delta C \le \beta_0 + \beta_1 \Delta S$.
4. **Pruning.** Components that produced no positive gain over a recent window are handed to the proposer as deletion targets.

**Worked example.** Coding uses 89 tasks with 2 trials, so 178 trials, $\delta$ equal to 3 passes, $\beta_0 = 0.10$ and $\beta_1 = 44.5$. A candidate worth 7 extra passes has $\Delta S = 7/178 \approx 0.039$, so it may grow tokens by $0.10 + 44.5 \times 0.039 \approx 185\%$; the paper's example grew 130% and was admitted. A candidate worth exactly 3 passes (+1.69 points) at +26.1% tokens was rejected.

![The coding-instance acceptance region: passes gained against token growth, with the noise band and the cost line](/imgs/blogs/self-improving-harness-overfitting-2.webp)

Inside the noise band, the appendix switches to a different score mixing gain, tokens saved and structural novelty, with the gain weight set to zero for coding. That makes one sentence in the appendix wrong on its own terms: it says a candidate worth a single pass "is granted 35%", although one pass is inside the band, where the same appendix says a gain "earns nothing beyond $\beta_0$" (10%). The text also says the three weights are reported in Table 5, and Table 5 does not list them.

### What transfers

The policy is Claude Opus 4.8. Each harness is evolved on one suite and run unchanged elsewhere. The one head-to-head against earlier methods, from the same start and budget, is on legal work (Harvey LAB, 120 evolve tasks and 40 held out):

| Method | Evolve | Same benchmark, held out | JobBench | GDPval | APEX-Agents |
| --- | --- | --- | --- | --- | --- |
| No evolution | 89.4 | 86.9 | 36.0 | 48.8 | 34.2 |
| Meta-Harness | 93.0 | 89.2 | 37.1 | 49.1 | 35.7 |
| AHE | 90.7 | 88.7 | 37.2 | 47.2 | 33.1 |
| TTHE | 91.1 | 88.5 | 35.2 | 47.0 | 31.7 |
| HarnessX | 91.8 | 89.1 | 36.3 | 48.5 | 34.3 |
| RRSI | 90.5 | 89.2 | 40.7 | 52.3 | 37.9 |

On the held-out tasks of the *same* benchmark, RRSI ties Meta-Harness at 89.2, so a same-distribution split would not have separated them. The difference appears only across benchmarks, where the three-benchmark average is 43.6 for RRSI, 40.6 for Meta-Harness and 39.7 for no evolution.

The authors explain why. Meta-Harness accumulated a 730-word mandatory work method restating the evolve suite's grading scheme. It names no task, so a keyword check for leakage would pass it. RRSI accepted 4 edits out of 32 evaluated candidates, mostly small checks that read the produced file back and name what is missing.

The ablation points the same way:

| Variant | Evolve | OOD average | Tokens per trial (M) |
| --- | --- | --- | --- |
| Unregularized | 92.8 | 40.3 | 3.80 |
| No proposal regularizers | 90.7 | 41.9 | 2.69 |
| No acceptance regularizers | 91.5 | 41.0 | 3.59 |
| Full RRSI | 90.5 | 43.6 | 2.42 |

The method also reports 95% intervals from a paired bootstrap over tasks and a second independent run of every search. SWE-bench Verified, never scored, gains 1.8 points (interval 1.1 to 4.0); the engineering benchmark Frontier-Eng gains 4.3 (1.1 to 12.1). In the second run no split differs from the first by more than 1.8 points.

Two headline statements do not match the body. The abstract says out-of-distribution gains reach "up to 4.3 points", while JobBench gains 4.7 (36.0 to 40.7). The abstract also says 30% fewer policy tokens than unregularized evolution, while the ablation table's 2.42 against 3.80 is about 36% fewer.

## Way 3: split the search and route (Mixture of Self-Improving Branches)

**The problem.** One search with one fixed task set and one proposal strategy follows one path. The authors frame this as getting stuck in a local optimum more than as overfitting, and the distinction matters below.

**The analogy.** Two teams that start from the same code, each gradually takes the problems it is relatively good at, and a dispatcher sends each new ticket to one of them.

**The mechanism.** There are $B=2$ branches, each with its own development subset, history and guidance file (`SKILL.md`). The proposer is Claude Opus 4.6. For each development case $x$, count how many of a branch's top $q=5$ harnesses solve it, the coverage vote $c^b(x)$. If every harness in every branch solves it, drop it everywhere. Otherwise branch $b$ takes sole ownership when

$$
c^b(x) - \max_{b' \ne b} c^{b'}(x) \ge \Delta, \qquad \Delta = 2
$$

and if neither branch leads by that margin, the case stays in both. Every 5 iterations the proposer also rewrites each branch's guidance from its recent history.

**Worked example.** Votes of 4 and 1 give the case to branch 1. Votes of 3 and 2 leave it shared. Votes of 5 and 5 remove it.

![Four development cases sorted by how many of each branch's five leading harnesses solve them](/imgs/blogs/self-improving-harness-overfitting-3.webp)

At the end, each branch contributes its best harness on its own final subset. Scores on different subsets are not comparable, so a **router** (the action model, with both harnesses' source code and examples of cases only one solved) picks one before execution. Its instruction is tuned on development cases.

![Mixture of Self-Improving Branches: search progress and the overlap of held-out cases solved by each branch](/imgs/blogs/self-improving-harness-overfitting-fig3.webp)

*Figure 2 of Dong et al. (2026). On the right, each branch solves some held-out cases the other misses.*

**Results**, on test tasks never used in search, against Meta-Harness:

| Setting (test size) | Meta-Harness | Head 1 | Head 2 | Routed |
| --- | --- | --- | --- | --- |
| Math, Gemini 3 Flash (200) | 46.0 | 56.0 | 58.0 | 62.0 |
| Math, Claude Sonnet 4.5 (200) | 29.0 | 26.0 | 31.0 | 30.5 |
| Terminal-Bench 2.0 (58) | 44.8 | 44.8 | 48.3 | 50.0 |
| SWE-bench Lite (250) | 63.6 | 65.6 | 66.4 | 66.0 |

The routed system beats Meta-Harness everywhere, but the size varies a lot: 16 points on Gemini math, then 1.5 points (3 problems), 5.2 (3 tasks) and 2.4 (6 issues). In two settings the router is below its own better head.

**Where it breaks.** Nothing here penalizes fitting. The mechanism makes each branch's objective *narrower* over time. By iteration 20 on Terminal-Bench, the 30 development tasks have become 13 shared, 7 and 4 exclusive and 6 removed, so each branch ranks harnesses on 20 or 17 tasks. What protects the headline is the untouched test set, which measures overfitting but does not prevent it.

The budgets are also unequal. With Claude Sonnet 4.5 the full run uses 172.90M tokens against 79.92M on math, 4,001M against 2,367M on Terminal-Bench and 2,951M against 1,907M on SWE-bench Lite, 1.5 to 2.2 times Meta-Harness. The ablation gives a useful control: with both adaptive parts switched off (two independent Meta-Harness searches plus the router), Gemini math reaches 51.0 against 46.0 for one search. So about 5 of the 16 points come from running twice and routing. Guidance adaptation alone scores 50.0, subset updates alone 54.0, both 62.0, each from one run on 200 problems.

## Reading the three side by side

![Gains on tasks the search did not use, grouped by paper, with no untouched test split shown for Self-Harness](/imgs/blogs/self-improving-harness-overfitting-4.webp)

The groups are not comparable: baselines, models and benchmarks all differ.

| | Self-Harness | RRSI | Branches |
| --- | --- | --- | --- |
| Anti-overfitting lever | Acceptance gate | Edit budget, critic, noise floor, cost rule, pruning | Diverse objectives, routing |
| Noise handling | 2 attempts, no margin | Measured band $\delta$ | Mean reward, no margin stated |
| Untouched evaluation | None reported | Six held-out splits | Test sets in all four settings |
| Deploys | One harness | One harness | Two harnesses and a router |

They could compose (RRSI's filters inside each branch), but no paper tests that.

If you run a loop like this, I would take three habits from the set, whatever the method. Keep a split that never influences any decision, separate from the one that gates edits. Measure your noise by re-running the unchanged harness before you celebrate a delta. And read the accepted diffs: RRSI's example of a grading scheme copied into a standing prompt is exactly what a score curve hides. It is also why [a self-improvement claim should be compared at a matched budget](/blog/paper-reading/ai-agent/self-improvement-claims-matched-budget).

## Critique

**What is strong.** RRSI evaluates where overfitting would actually show. The branches paper selects on development data only and publishes its token bill. Self-Harness is small and auditable, and needs no stronger optimizer.

**What is weak.** Self-Harness cannot separate generalization from selection on its gate split. RRSI compares against other methods in one domain only, with no intervals for the baselines, and its main grading there is by a model judge. The branches paper gives Meta-Harness less compute and repeats little.

**What is missing.** A single shared protocol: the same start harness, token budget and sealed test set for all three, plus an ablation of each against a plain two-split gate.

**What would change my mind.** For Self-Harness, a sealed third split where the gains largely survive would turn my reading from "validation scores" into "real improvement". For RRSI, if at a matched token budget plain Meta-Harness with a sealed split closed the cross-benchmark gap, the regularizers would matter less than the budget. For the branches, if four independent searches plus the same router matched the adaptive version, the evolving objectives would not be doing the work.

## References

- Peng Xia et al., [RRSI: Regularized Recursive Self-Improvement of Agent Harnesses](https://arxiv.org/abs/2609.24972), arXiv v3, 2026. Preprint, not peer reviewed. Code: [google-research/rrsi](https://github.com/google-research/rrsi).
- Hangfan Zhang et al., [Self-Harness: Harnesses That Improve Themselves](https://arxiv.org/abs/2606.09498), arXiv v3, 2026. Preprint, not peer reviewed. Code: [qzzqzzb/Self-Harness](https://github.com/qzzqzzb/Self-Harness).
- Haoyu Dong et al., [Mixture of Self-Improving Branches for Agent Harness Optimization](https://arxiv.org/abs/2609.37834), arXiv v1, 2026. Preprint, not peer reviewed.
- Related posts: [HarnessX](/blog/paper-reading/ai-agent/harnessx-composable-evolvable-agent-harness), [Darwin Gödel Machine](/blog/paper-reading/ai-agent/darwin-godel-machine-open-ended-self-improving-agents), [self-improvement claims at matched budget](/blog/paper-reading/ai-agent/self-improvement-claims-matched-budget).
