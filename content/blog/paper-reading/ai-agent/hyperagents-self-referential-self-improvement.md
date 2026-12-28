---
title: "Hyperagents: letting a self-improving agent rewrite the thing that improves it"
date: "2026-12-28"
description: "How DGM-Hyperagents make the meta agent editable, what the transfer results do and do not show, and where the statistics and baselines are thinner than the headline."
tags: ["paper-reading", "agent", "hyperagents", "self-improvement", "darwin-godel-machine", "meta-learning", "open-endedness", "llm-agents", "ai-safety"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "HyperAgents"
  authors: "Jenny Zhang, Bingchen Zhao, Wannan Yang, Jakob Foerster, Jeff Clune, Minqi Jiang, Sam Devlin, Tatiana Shavrina"
  venue: "NeurIPS 2026 poster (OpenReview); arXiv 2603.19461v2"
  url: "https://arxiv.org/abs/2603.19461"
---

A self-improving agent usually has two parts: the thing that does the work, and a procedure that decides how to change it. The first evolves. The second is written by a person and stays put, so the system can only get better in the ways that person anticipated. This paper, from researchers at UBC, Meta and several universities, puts both parts into one editable program.

> [!tldr]
> - **Claim.** A *hyperagent* (task solver plus self-modifier, in one editable codebase) can improve both how it solves tasks and how it produces its own successors.
> - **Method.** DGM-Hyperagents (DGM-H): the Darwin Gödel Machine's archive-based search, minus its handwritten "what should I fix next" step.
> - **Most striking result.** Meta agents evolved on paper review and robotics reach a median test `imp@50` of 0.630 on olympiad proof grading, where the initial one gets 0.0.
> - **Where it is thin.** Five runs per method, several wins over the best baseline that are small or not significant, and a parent-selection rule and evaluator that stay fixed.

**Status, checked on 2026-12-28.** The paper first appeared on arXiv on 19 March 2026 and was revised to v2 on 1 November 2026. It is no longer just a preprint: OpenReview lists it as a [NeurIPS 2026 poster](https://openreview.net/forum?id=Jdp9fbYYbz). The arXiv comment field names only the [code repository](https://github.com/facebookresearch/Hyperagents). Everything below is from the v2 PDF.

## The bottleneck: a fixed step inside a self-improving loop

The starting point is the [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954) (DGM). It keeps an archive of coding agents. Each iteration it picks a parent, has it edit its own source, evaluates the child on coding tasks, and keeps it.

One step in that loop is not editable. A fixed prompt reads the parent's logs and test results and writes the improvement instruction ("identify ONE detailed plan that would improve the agent's coding ability"). The agent implements what it is told.

DGM still gets better at improving itself, and the reason is a lucky alignment: the evaluation task is coding and self-modification is also coding. A better coder is a better self-editor. Swap the task for grading math proofs and the link breaks. Getting better at grading says nothing about getting better at rewriting a Python repository.

![Figure 1 from Zhang et al. (2026): the DGM with its handcrafted instruction generator, and DGM-H where the meta agent is part of the editable hyperagent](/imgs/blogs/hyperagents-self-referential-self-improvement-fig1.webp)

## Technique 1: the hyperagent

**The problem.** Add a meta agent to improve the task agent and you now want something to improve the meta agent. Add a meta-meta agent and you want something above that. The regress never closes.

**The intuition.** Think of a workshop whose tools include the tools for making tools. Nobody needs a separate factory for better jigs if the workshop can rebuild its own jig bench.

**The mechanism.** The paper defines an agent as any computable program, which may call foundation models and tools. A *task agent* solves a task. A *meta agent* modifies agents. A *hyperagent* is one program containing both, so when the meta agent edits "the codebase", its own source is in scope.

The seed program is deliberately tiny. The task agent makes a single model call and returns JSON. The meta agent has a bash tool and a file editor, and its printed prompt is one line: *Modify any part of the codebase at `{repo_path}`.* It also receives the location of past evaluation results and the number of iterations left.

**The math.** Write $a_t$ for a hyperagent, $\mathcal{A}$ for the archive and $\mathcal{T}$ for the task set. One modification step in the paper's pseudocode is

$$a' \leftarrow a.\mathrm{Modify}(a, \mathcal{A}), \qquad s' \leftarrow \mathrm{Evaluate}(a', \mathcal{T})$$

The important detail is that $a$ appears twice: it is the editor (`a.Modify`) and the thing edited. The baseline without self-improvement replaces the editor with the seed, $a' \leftarrow a_0.\mathrm{Modify}(a, \mathcal{A})$. Children still inherit task-agent changes, but whatever they learned about editing is never used.

**Worked example.** Suppose generation 4 adds a small `memory.json` helper that its modification loop reads before editing. Under `a.Modify`, every descendant of generation 4 edits with that memory. Under `a0.Modify`, the file sits in the repository and the seed editor has no reason to open it.

**When it fails.** A broken edit to the meta agent damages the whole lineage below it. The outer loop only admits children that compile, which catches crashes but not an editor that has quietly become worse. The archive is the second line of defence.

The editable boundary is also narrower than "self-referential" suggests. Appendix A.5 says prompts, parsing, tools, memory, control flow and the number of model calls can change, within a per-iteration timeout. The evaluator, the task data, the underlying model, the iteration budget and parent selection are fixed.

## Technique 2: the archive and parent selection

**The problem.** If every child replaces its parent, one bad edit ends the run. If you always expand the best agent, you pour the budget into one lineage.

**The intuition.** A plant breeder keeps seed from many plants, plants more of the good ones, and eases off on a line that already has plenty of offspring.

**The mechanism.** Every compiled child stays in the archive. A parent is sampled with probability that rises with its score and falls with the number of compiled children it already has. The score is measured relative to the current frontier: the mean of the three best agents.

**The math.** Let $\alpha_i$ be agent $i$'s score, $n_i$ its number of compiled children, $\alpha_{mid}$ the mean of the top $m=3$ scores, and $\lambda=10$ a sharpness constant.

$$s_i = \frac{1}{1+\exp\left(-\lambda(\alpha_i-\alpha_{mid})\right)}, \qquad h_i = \frac{1}{1+n_i}, \qquad p_i = \frac{s_i h_i}{\sum_j s_j h_j}$$

The sigmoid $s_i$ turns a score into "how close to the frontier". The novelty term $h_i$ halves an agent's weight after its first child and quarters it after its third.

**Worked example** (scores and child counts are mine, the formula is the paper's). Four agents score 0.2, 0.5, 0.6 and 0.7 with 0, 3, 0 and 2 children. The top-three mean is $(0.7+0.6+0.5)/3 = 0.6$, and the selection probabilities come out as follows.

![Illustrative parent selection: the 0.6 agent with no children gets probability 0.603, the 0.7 agent with two children gets 0.294](/imgs/blogs/hyperagents-self-referential-self-improvement-1.webp)

The best agent is not the favourite. Agent C, at 0.6 with no children, gets 0.603 against 0.294 for agent D. With $\lambda=10$ the weak agent A still keeps 0.022, so nothing is ever ruled out.

**When it fails.** The score $\alpha_i$ is only as good as the evaluation behind it. Agents are first screened on a small subset (10 coding tasks, 10 papers, 10 proofs, or 3 robotics repetitions) and failures get zero on the rest. A good agent that is unlucky on the screen is buried. For paper review and proof grading, selection uses a separate validation split to limit overfitting. Coding and robotics have none.

## Results inside one domain

Each experiment runs five times, and the paper reports medians with 95% bootstrap intervals.

| Test score, best selected agent | Paper review (accuracy) | Robotics reward (task score) |
|---|---|---|
| Initial agent | 0.0 | 0.060 |
| DGM (coding instruction prompt) | 0.0 | 0.0 |
| DGM-H without self-improving meta agent | 0.0 | 0.213 |
| DGM-H without open-ended archive | 0.0 | 0.116 |
| DGM-custom (prompt rewritten by hand per domain) | 0.590 | 0.348 |
| Static baseline | 0.630 | 0.348 (default reward) |
| **DGM-H** | **0.710** | **0.372** |

![Figure 2 from Zhang et al. (2026): training curves and held-out test scores for paper review and robotics reward design](/imgs/blogs/hyperagents-self-referential-self-improvement-fig2.webp)

Three readings need care.

**The paper-review zero is a parsing failure.** The seed agent scores 0.0 because nothing turns its output into accept or reject. The authors say so: it is not zero reviewing ability, and part of the early gain is learning the interface. The fair comparison is the 0.630 static reviewer prompt taken from AI-Scientist-v2. DGM-H's median of 0.710 is 8 more papers out of 100, and its interval (0.590 to 0.750) contains 0.630.

**The robotics margin is small.** The test task is to make a quadruped raise its torso as high as possible. Rewarding height directly yields a robot that stands tall and stops there, scoring 0.348. Jumping scores better. DGM-custom's median is also exactly 0.348. DGM-H reaches 0.372 (0.355 to 0.436), which is 0.024 above standing still. The authors report that DGM-H's task agents almost always design rewards that induce jumping.

![Robotics test scores on one axis: ablations below, DGM-custom and the default reward at 0.348, DGM-H at 0.372](/imgs/blogs/hyperagents-self-referential-self-improvement-3.webp)

**DGM-H versus DGM-custom is not significant** in either domain ($p>0.05$, as the paper states). The clear wins are over the unmodified DGM and the two ablations.

In coding, on Polyglot with 80 iterations, DGM-H goes from 0.140 to 0.340 on the training subset (a gain of 0.200) and from 0.084 to 0.267 on the full benchmark (0.183). DGM's reported figures are 0.140 to 0.380 (0.240) and 0.142 to 0.307 (0.165). DGM ends higher on both. "Comparable without coding-specific handcrafting" is a fair summary; "better than DGM at coding" would not be.

## Technique 3: measuring the ability to improve

**The problem.** A higher task score could come entirely from a better task agent. To claim the *improver* improved, you have to test it on its own.

**The intuition.** To compare two coaches, give each the same rookie, the same sport and the same number of sessions, and see how far the rookie gets. The coach is not allowed to change during the trial.

**The mechanism.** Freeze a meta agent $M$. Let it generate up to $k$ task agents from a starting agent $A$ on a new domain, pick the best on validation, and report its test gain over $A$. All transfer runs use $k=50$.

**The math.** With $G$ the generation algorithm, $T$ the task set and $A^{(k)}$ the set of generated agents, the appendix defines

$$\mathrm{imp@}k(M, A, G, T) = \max_{A' \in A^{(k)}} \mathrm{Evaluate}(A', T) - \mathrm{Evaluate}(A, T)$$

The main text adds that the winner is chosen on validation and scored on test, which is the version that avoids picking the maximum on test.

**Worked example.** A transferred hyperagent scores 0.0 on proof grading at the start. After 50 iterations its best descendant, chosen on validation, scores 0.63 on test. So `imp@50` is $0.63 - 0.0 = 0.63$.

**When it fails.** The metric is linear, so 0.0 to 0.1 counts the same as 0.7 to 0.8 (the authors note this). And when $\mathrm{Evaluate}(A,T)=0$ because of an output-format mismatch, a large `imp@k` can mostly mean "learned to emit the right format".

## The transfer experiment

The target domain is IMO-GradingBench: given a problem, a candidate proof, reference solutions and guidelines, predict a grade in {0, 1, 6, 7}. Transfer agents come from the paper-review and robotics runs, chosen by a lineage score that averages how much each node's descendants improved on it, discounted by $\gamma = 0.6$ per generation of depth.

![Figure 3 from Zhang et al. (2026): transferred hyperagents improve on proof grading while DGM-custom transfer agents do not](/imgs/blogs/hyperagents-self-referential-self-improvement-fig3.webp)

The seed meta agent gets an `imp@50` of 0.0. So do transfer agents from DGM-custom. Transfer hyperagents from DGM-H get 0.630 (0.540 to 0.630). The paper then splits each transferred agent by filtering its chain of code diffs by target file, which is the most informative experiment here.

![Per-run imp@50 for the four transfer conditions: the meta-only and both conditions cluster near 0.6, task-only and neither mostly sit near zero](/imgs/blogs/hyperagents-self-referential-self-improvement-2.webp)

Meta agent only gives a median of 0.620, with all five runs between 0.55 and 0.66. Task agent only gives 0.100, but the runs are 0.56, 0.10, 0.00, 0.00 and 0.19, so one lineage carried useful task code across. The transferred *editor* is what reliably matters.

What did the editor learn? Appendix E.3 shows code it wrote without being asked: a routine that reads past evaluation files before editing, a `PerformanceTracker` class, a persistent memory of notes such as "gen65 changes over-corrected", detection of an all-accept or all-reject collapse, and prompts that switch to conservative edits when few iterations remain. This is ordinary engineering hygiene, and it is plausibly why a fresh 50-iteration run goes further. That causal link is qualitative: no ablation removes memory or tracking individually.

Keep the scale in view. A transferred editor takes a non-functional grader to about 0.62 or 0.63. The handwritten `ProofAutoGrader` prompt already scores 0.670 on the same test split.

## Compounding across runs

The authors then run full DGM-H (editor free to change) for 200 iterations on proof grading. Starting from transfer hyperagents gives 0.640 (0.550 to 0.720). Starting from the seed gives 0.610 (0.510 to 0.680). The difference is not significant.

Seeding with `ProofAutoGrader` as the task agent plus a transferred meta agent produces one best agent at 0.700, against 0.670 for the original: 3 more tasks out of 100. On the full benchmark it moves accuracy from 0.561 to 0.601 and mean absolute error from 0.178 to 0.175.

![Figure 10 from Zhang et al. (2026): confusion matrices for ProofAutoGrader and the evolved BetterGrader](/imgs/blogs/hyperagents-self-referential-self-improvement-fig10.webp)

I recomputed those from the matrices. The diagonals sum to 561 of 1,000 and 601 of 999 (one row of the right matrix totals 299), giving 0.561 and 0.602. The evolved grader finds more middle grades: 43 of 162 "almost" proofs instead of 13, and 72 of 238 "partial" instead of 47. It gives up some "correct" recall, 257 of 300 instead of 275. The full benchmark presumably contains the splits used during optimization; the paper does not say they were excluded.

## Letting it edit parent selection too

Appendix E.5 removes one more fixed part. The run starts with random parent selection, and the agent may rewrite the rule. Within a few iterations every run reinvents something like UCB (upper confidence bound, a classic rule that adds a bonus to rarely tried options), and later adds softmax sampling and stagnation detection.

The test average over paper review and robotics goes from 0.030 at the start to 0.428 with random selection, 0.491 with the self-modified rule, and 0.532 with the handwritten rule from Technique 2. None of these differences is significant. The agent can build a sensible search rule, not yet a better one.

## Cost and safety

A 100-iteration joint run uses about 33M tokens for self-modification plus 0.506M per iteration for evaluation, so $33 + 100 \times 0.506 = 83.6$M tokens, with Claude 4.5 Sonnet doing the editing. Evaluation models differ by domain (GPT-4o, o4-mini, o3-mini, Claude). Coding uses Claude 3.5 Sonnet as the editor to match DGM.

Generated code runs in Docker containers with a restricted workspace, no general network access and resource limits, with all diffs and logs released. The authors are direct that hiding test tasks prevents leakage but does not stop an agent from gaming the training proxy. The boundary that keeps evaluation honest is exactly the part they keep read-only, and expanding what the agent may edit erodes it.

## Critique

**What is strong.** The idea is clean, and the ablations test the two things that matter: remove the editable editor or remove the archive, and progress mostly disappears. The meta-only transfer split is a good design that isolates the claim. Releasing logs and agents makes it checkable.

**What is weak.**

- **The significance tests need explaining.** The paper reports $p<0.05$ from a Wilcoxon signed-rank test with five runs per method. If the pairs are the five runs, the smallest exact one-sided p-value is $1/2^5 = 0.031$ and the smallest two-sided one is $2/2^5 = 0.0625$. So these must be one-sided, or paired on a different unit. The paper says neither.
- **Baselines that score zero.** Much of the dramatic gap comes from conditions stuck at an output-format or compile failure. A seed with a working parser would show how much is reasoning.
- **Editor comparison confounded with design.** DGM-custom is one hand-rewritten instruction prompt. A stronger handwritten meta agent with memory and tracking built in would test whether *learning* these mattered, or only *having* them.
- **Compute is counted in iterations.** Evolved agents may make more model calls per iteration. The authors list matched-compute comparison as future work.
- **Small inconsistencies.** The main text calls the Polyglot training set 50 tasks, while Appendix C.1 describes 10 screening tasks plus 50 more, and `python__dominoes` appears in both printed lists.
- **No unbounded growth.** The paper says improvement plateaus within a few hundred iterations, and that it has not demonstrated self-accelerating progress.

**What would change my mind.** I currently read the transfer result as "evolution rediscovers good agent scaffolding, and that scaffolding is portable". To call it improvement at improving in a deeper sense, I would want the transferred editor to beat a handwritten editor with the same memory, tracking and evaluation-analysis features, under an equal token budget, on a target whose seed agent already parses correctly.

## What I would take from it

If you run an agent that edits agents, do not freeze the step that decides what to change. Give it access to its own evaluation history and let it modify that code, while keeping the evaluator and held-out data out of reach. Keep every working variant, because the path to a good editor may run through mediocre ones. And report the starting score next to any gain.

For related work on this site, see [GEPA's reflective prompt evolution](/blog/paper-reading/large-language-model/gepa-reflective-prompt-evolution-can-outperform-reinforcement-learning), which evolves prompts from execution traces, [Evolving Agent Teams](/blog/paper-reading/ai-agent/evolving-agent-teams), where a supervisor redesigns a team of coding agents, and the [survey of self-evolving agents](/blog/paper-reading/ai-agent/a-comprehensive-survey-of-self-evolving-ai-agents-a-new-paradigm-bridging-foundation-models-and-lifelong-agentic-systems).

## References

- Zhang, Zhao, Yang, Foerster, Clune, Jiang, Devlin, Shavrina. [HyperAgents](https://arxiv.org/abs/2603.19461), arXiv 2603.19461v2; [NeurIPS 2026 poster](https://openreview.net/forum?id=Jdp9fbYYbz).
- Code: [facebookresearch/Hyperagents](https://github.com/facebookresearch/Hyperagents) (CC BY-NC-SA 4.0).
- Zhang et al. [Darwin Gödel Machine: open-ended evolution of self-improving agents](https://arxiv.org/abs/2505.22954).
