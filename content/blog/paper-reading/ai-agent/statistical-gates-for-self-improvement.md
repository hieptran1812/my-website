---
title: "Statistical Gates for Self-Improvement: Blocking False Promotions When You Keep Selecting"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "How REUSE and Evidence-Gated Research decide when a new candidate may replace the incumbent, what their tables show, and what you pay for the guarantee."
tags:
  [
    "paper-reading",
    "agent",
    "ai-agent",
    "self-improvement",
    "multiple-testing",
    "e-values",
    "benchmark-reuse",
    "evaluation",
  ]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Which Self-Improvements Should We Trust? Reliable Self-Improvement When Agents Reuse Their Benchmarks"
  authors: "Xiaojing Sun, Yuhan Zeng, Zihua She, Xiao Wang"
  venue: "arXiv 2609.33180v2 (preprint, not peer reviewed)"
  url: "https://arxiv.org/abs/2609.33180"
---

> [!tldr]
> - A self-improving agent keeps asking "is this new version better?" and keeps the winners. Ask often enough on the same data and noise gets promoted.
> - **REUSE** reuses one fixed test set, returns only the accept or reject decision to the proposer, and splits the error budget over every decision history that could have happened.
> - **Evidence-Gated Research (EGR)** freezes each challenger, then collects sequential evidence in several declared environments and feeds an online false discovery rate controller.
> - REUSE reports 0 false promotions against 75 for greedy best-of-K. The appendix indicates its arm screens candidates first and consulted the test set about 4 times per run in a sensitivity study, which explains much of its power.
> - Both are preprints, not peer reviewed. Neither was tested on a real coding or research agent.

Suppose your agent changes its own pipeline, sees +0.4 points on a benchmark, and keeps the change. After 200 rounds you have a long chain of "improvements", and some are luck. Worse, the luck steers the search: every later proposal is a child of the incumbent.

Two preprints from the last week of September and the first of October 2026 attack this at the same point, the **promotion gate**, meaning the rule that decides whether a candidate replaces the incumbent. [Which Self-Improvements Should We Trust?](https://arxiv.org/abs/2609.33180) (Sun and coauthors, Purdue) introduces REUSE. [Evidence-Gated Research](https://arxiv.org/abs/2610.01751) (Yifan Guo, Stony Brook) introduces EGR.

## Why repeated selection manufactures false winners

The REUSE paper names three separate leaks.

1. **Within-round selection.** You try 8 candidates and keep the best. The best of 8 noisy scores is biased upward.
2. **Repeated testing.** A test with a 5% false alarm rate, run on 200 candidates that are no better than the incumbent, will almost surely fire at least once.
3. **Adaptive dependence.** The candidate tested in round 40 was shaped by what the test set said in rounds 1 to 39. It is partly a function of the test set, so a test that assumes "candidate chosen independently of the data" is no longer valid.

Textbook corrections handle the first two by counting tests. The third is the one people miss. The two papers design around it in opposite ways: REUSE keeps the data and restricts what leaks out of it, while EGR requires valid new evidence for each candidate.

## REUSE: one test set, many decisions

![Figure 1 from Sun et al. (2026): the REUSE loop, where only the decision flows back to the proposer](/imgs/blogs/statistical-gates-for-self-improvement-fig1.webp)

The setup: a fixed evaluation set $S$ of $n$ tasks, drawn independently of everything that seeds the search. At round $t$ the proposer offers candidates against the incumbent $A_{t-1}$. The proposer may use a development set and any language model it likes. The only thing it ever learns about $S$ is the decision $y_t$: which candidate was promoted, or none.

### The test: count the disagreements

For pass or fail tasks, ignore every task where candidate $B$ and incumbent $A$ agree. Let $n_+$ be the tasks only $B$ solves, $n_-$ the tasks only $A$ solves, and $M = n_+ + n_-$. If $B$ is not better, each disagreement is at best a coin flip, which gives an exact one-sided **sign test** p-value:

$$
\pi(n_+, M) = \Pr\left[\mathrm{Bin}(M, \tfrac{1}{2}) \ge n_+\right].
$$

With numbers I chose: if two models disagree on 100 tasks and the candidate wins 60, that feels convincing, yet $\pi = 0.028$. Win 65 and $\pi = 0.0018$. Passing depends on the error budget this test may spend.

### The trick: budget for histories that never happened

Here is the core idea. Because the proposer sees only decisions, the candidate at round $t$ is a fixed function of the proposer's randomness, the development data, and the decision history $y_1, \dots, y_{t-1}$. Fix a history and the candidate is fixed *without reference to $S$*, so the sign test is valid again. You do not know in advance which history will occur, so you pay for all of them.

![Every decision history defines its own frozen candidate, and the error budget has to cover the whole tree](/imgs/blogs/statistical-gates-for-self-improvement-2.webp)

With $p$ earlier promotions, there are $\binom{t-1}{p}$ ways to choose the rounds they happened in, and $K$ choices of winner each time. The budget for one candidate test is

$$
\delta_{t,p} = \frac{\alpha\, w_t\, v_p}{\binom{t-1}{p} K^{p+1}},
\qquad w_t = \frac{1}{t(t+1)},\quad v_p = \frac{1}{(p+1)(p+2)}.
$$

Here $\alpha$ is the total error you tolerate for the whole run, $w_t$ spreads it across rounds, $v_p$ across promotion counts, $\binom{t-1}{p}K^p$ counts histories, and the extra $K$ pays for picking one of $K$ candidates. A fraction $\rho$ of $\delta_{t,p}$ goes to the sign test and $1-\rho$ to a lower confidence bound on the size of the gain. Those bounds add up to a running certificate $C_t$. Theorem 1 then says that with probability at least $1-\alpha$, every promotion in the run is a real population improvement, and $V(A_t) - V(A_0) \ge C_t$, where $V$ is expected score on the task distribution.

The price is visible in the detection limit (Proposition 1, asymptotic, $\rho = 1/2$). If two systems disagree on a fraction $d$ of tasks, the smallest gain you can reliably detect is

$$
\Delta_{\min} = \sqrt{\frac{2 d\, \ln(2/\delta_{t,p})}{n}}.
$$

![The smallest detectable gain grows with tests, promotions and candidates, and shrinks with a larger test set](/imgs/blogs/statistical-gates-for-self-improvement-3.webp)

The figure uses $\alpha = 0.05$ and an assumed $d = 5\%$. On 2,000 tasks the very first single-candidate test needs a gain near 1.6 points. By the fifth test after three promotions, with 8 candidates per test, it needs about 3.1. The binomial and $K^{p+1}$ terms bite. The paper also proves a first-order lower bound of the same scale for a class of threshold rules using bounded, non-binary scores. REUSE's own test is not formally in that class.

## What the REUSE experiments show

The task is a Covertype classification pipeline. Qwen2.5-7B-Instruct proposes configuration changes for 200 rounds with up to 8 candidates each. $S$ holds 2,000 or 10,000 examples, and a separate 50,000-example held-out set $H$ plays the role of truth. A promotion counts as false when its paired gain on $H$ is at most zero. Each setting uses 30 seeds, and $\alpha = 0.05$.

| Gate | Gain on $H$, n=2k (points) | False / promotions, n=2k | Gain on $H$, n=10k (points) | False / promotions, n=10k |
| --- | --- | --- | --- | --- |
| Greedy best-of-K | 7.04 | 75 / 390 | 7.19 | 71 / 426 |
| Elite (population search) | 6.72 | 89 / 429 | 6.85 | 59 / 410 |
| PACE-style (test at 0.05 each) | 6.45 | 4 / 193 | 7.23 | 3 / 243 |
| Bonferroni-style (0.05 / 1600) | 2.35 | 0 / 38 | 6.90 | 0 / 194 |
| **REUSE** | **7.02** | **0 / 97** | **7.19** | **0 / 177** |

![Figure 3 from Sun et al. (2026): every promotion across 30 seeds, with false ones as red triangles](/imgs/blogs/statistical-gates-for-self-improvement-fig2.webp)

The headline "from up to 20.7% to 0%" is the Elite row at n=2,000 (89 of 429). Greedy best-of-K is 19%. In the scatter plot, greedy gates have a red fringe at zero and REUSE's points sit above it.

Two points temper the reading. The text says REUSE "establishes dominance" at n=10,000, but the table has PACE-style ending at 7.23 and REUSE at 7.19, tied with greedy. And Bonferroni, which carries no adaptivity guarantee, also made zero false promotions. At n=10,000 it trails REUSE by 0.29 ± 0.17 points, under two standard errors.

Greedy best-of-K, with 75 false promotions, also ends at the same final quality. Here the gate bought a trustworthy history, not a better final model.

## The detail that matters most is in the appendix

The method section and Algorithm 1 describe testing all $K$ candidates on $S$, and the experiment setup says each round proposes up to 8. The appendix shows that the REUSE arm added a step: it screens on the 20,000-example development set, and a draft is submitted to $S$ only when $z_{\text{dev}} \ge 1.645$. The method section does mention screening as an option, after which the theorem applies with $K=1$. The protocol table lists the threshold, and only REUSE's proposer works with drafts and submissions.

The consequence is large. In the sensitivity study (n=2,000, 10 new seeds), the default REUSE run queried $S$ on average **4.30 times**, for 2.90 promotions. PACE and Bonferroni can test up to 1,600 candidate comparisons on $S$ (8 candidates over 200 rounds).

![The screened REUSE arm consults the test set a handful of times while the statistical baselines can test up to 1,600 candidates](/imgs/blogs/statistical-gates-for-self-improvement-1.webp)

With $t$ around 4 and $K=1$, REUSE's per-test budget is far larger than Bonferroni's $0.05/1600$. The authors also ran a variant that queries $S$ every round, testing the single best development candidate. It made 1.0 promotions per run at n=2,000 and 3.3 at n=10,000, against 3.2 and 5.9 for the default. That is *fewer* promotions than Bonferroni (1.3 and 6.5).

My reading: in this setting the history-counting budget is not by itself more powerful than a flat split. Much of the power comes from **asking the test set rarely**. That is probably the most useful engineering rule here, but the headline table changes two things at once. A Bonferroni gate behind the same screen was not run.

The appendix also has a reassuring ablation. With a weaker screen (500 development examples, $z_{\text{dev}} > 0$, n=10,000, 10 seeds), removing the test on $S$ produced 6 false promotions in 5 of 10 runs. Keeping it rejected all 9 submissions that did not truly improve, with no false one among 47 promotions, and final quality did not differ significantly. Across 11 allocation settings, false promotions were 0 out of 317.

## EGR: new evidence for every candidate

![Figure 1 from Guo (2026): propose, freeze, route evidence, combine into one e-value, then adopt or retain](/imgs/blogs/statistical-gates-for-self-improvement-fig3.webp)

EGR asks for more. The challenger must beat the incumbent by a margin in **every** declared environment, for example clean data and a noisy audit split. Its tool is the **e-value**: think of betting against the claim "the challenger is not better by that margin". If the claim is true, no betting strategy fixed in advance grows your wealth on average, so ending with 20 times your stake happens at most 1 time in 20.

For environment $e$, take the paired gain per task, subtract the margin, scale it into $[-1, 1]$ as $Y_i$, and bet a fraction $\lambda$ each time:

$$
E^{e}_m = \frac{1}{J}\sum_{j=1}^{J} \prod_{i=1}^{m} \left(1 + \lambda_j Y^{e}_{i}\right),
\qquad
E^{\text{pers}} = \min_{e} E^{e}.
$$

The average runs over a grid of $J = 8$ bet sizes fixed in advance. Because $E^e_m$ is a supermartingale under the null (its expected value cannot rise), you may stop collecting whenever you like and the value stays honest. Taking the minimum across environments needs no independence assumption: if the challenger fails anywhere, the minimum is bounded by the wealth in that failing environment.

![One strong environment cannot carry a weak one, because the candidate e-value is the minimum across environments](/imgs/blogs/statistical-gates-for-self-improvement-4.webp)

The example in the figure is mine, with a single bet of $\lambda = 0.3$. Thirty wins and ten losses on development gives wealth 74. Twelve and four on audit gives 5.6. The candidate is worth 5.6.

The stream of candidates then goes to a controller called e-LOND, which sets the bar for candidate $t$:

$$
\alpha_t = \alpha\, \gamma_t\, (R_{t-1} + 1), \qquad \text{adopt only if } E^{\text{pers}}_t \ge 1/\alpha_t .
$$

Here $R_{t-1}$ is the number of adoptions so far and $\gamma_t$ are weights summing to at most 1. With $\alpha = 0.1$ and a horizon of 20 candidates, using the paper's weights, the first bar is about 20.4. So the example is rejected. Each adoption raises $R$ and lowers later bars, which is why this controls **false discovery rate** (the expected share of adoptions that are wrong). REUSE bounds the chance of *any* wrong promotion, which is stricter. EGR offers that too with threshold $1/(\alpha\gamma_t)$.

The conditions carry the weight. The challenger must be frozen before any decision evidence is opened. Each evidence unit must have non-positive expected gain beyond the margin *conditional on everything seen so far* when the null holds. The choice of which environment to sample next may use only the past. The "stagewise" variant saves budget by resolving one environment before opening the next, and EGR-ALLOC reuses the savings.

## What the EGR experiments show

![Figure 2 from Guo (2026): false discovery rate, audit utility, and error growth without stream correction (the panel (c) axis label is cut off in the original)](/imgs/blogs/statistical-gates-for-self-improvement-fig4.webp)

The headline study is synthetic: two parameters, 20 steps, one direction that helps both environments and one that helps development while hurting audit, over 5,000 trajectories with 16 proposals per step.

| Gate | Persistent FDR | Power | Final audit utility | Evidence per candidate |
| --- | --- | --- | --- | --- |
| Development-only e-LOND | 0.621 | 0.461 | 0.489 | 221.6 |
| Two-environment mean plus e-LOND | 0.034 | 0.867 | 0.705 | 240.0 |
| Fixed test on both environments | 0.000 | 0.188 | 0.641 | 240.0 |
| Stagewise EGR | 0.000 | 0.196 | 0.642 | 145.5 |
| EGR-ALLOC | 0.000 | 0.251 | 0.657 | 153.7 |

"Persistent" means the all-environments target, and power is the share of truly beneficial challengers that get adopted.

The abstract contrasts 0.621 with "no persistent false-adoption path" for EGR. Both are right, but the table adds two things. The fixed two-environment test also scores zero, so the safety comes from requiring every environment, not from EGR's sampling scheme, whose contribution is cost and some power. And the plain two-environment *mean* reaches power 0.867 and the best audit utility, 0.705, at a 3.4% false discovery rate. It tests a weaker claim (average gain, not gain everywhere), yet on this benchmark it wins on utility and power and loses only that 3.4%. The main text does not discuss the trade.

The other results:

- **Stream correction matters.** Reusing an anytime-valid candidate test with no correction across candidates gives a probability of at least one false adoption of 0.999 by 500 candidates, all of them null.
- **The evidence unit matters.** With within-cluster correlation 0.95, counting correlated rows as fresh evidence crosses a null threshold with probability 0.728. One unit per cluster brings it to 0.0127.
- **Freezing matters.** Picking the best of 64 variants *after* seeing the evidence and reusing that evidence crosses the null bar 3.802% of the time, against 0.052% when frozen first. Note that 3.802% is still under the nominal $1/20 = 5\%$ at that threshold, so this test shows a 73-fold inflation, not a broken bound.
- **Cost.** In a replay over 600 frozen challenger and incumbent pairs, Stagewise EGR reaches the same crossing decisions on true improvements as the fixed anytime test with 56.1% less evidence.

The public-data studies sample with replacement from fixed pools built on the scikit-learn digits set, so their validity is relative to those pools.

## What I would take from both

Where does fresh evidence come from? EGR needs new paired observations for every candidate, which is fine when you can generate tasks or sample live traffic and awkward when your benchmark has 500 fixed items. REUSE lives with the fixed set, at the price of showing the proposer almost nothing about it: no scores, no failing cases. For an agent that learns from error analysis, that forces you to keep a separate development set for feedback.

Three habits survive either way: keep the set the proposer studies separate from the set that only answers yes or no, screen cheaply and confirm rarely, and count every attempt, not only the winners.

These results do not show that either gate works on coding or research agents, that your tasks are i.i.d. draws from what you deploy on, or that a certified gain on $S$ survives distribution shift. Someone who quietly reads $S$ to debug the proposer also voids REUSE's assumption, and no theorem will notice.

Related posts: [matched-budget self-improvement claims](/blog/paper-reading/ai-agent/self-improvement-claims-matched-budget), [the Huxley Gödel Machine](/blog/paper-reading/ai-agent/huxley-godel-machine-clade-metric-self-improvement) on noisy selection, and [ImpossibleBench](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation) on candidates that game the grader, which a statistical test would happily confirm.

## Critique

**Strong.** REUSE's reduction, from adaptive dependence to a finite union over histories, is clean and does not restrict how the proposer works beyond what it is told. EGR's minimum of e-values is simple and assumption-light, and its leakage and clustering stress tests probe mistakes practitioners actually make.

**Weak.** REUSE's headline comparison mixes a new budget rule with a development screen the baselines lack. Its evidence is one tabular task with a 7B proposer, and "false" is itself judged on a finite held-out sample. EGR's power is low in absolute terms under the all-environments target, its studies are synthetic or small, and it never runs a language-model loop. I found no public code link in either paper (EGR mentions a supplementary bundle).

**What would change my mind.** Run REUSE, Bonferroni and PACE behind the identical development screen, on an agent task where false promotions compound into a worse final system. If REUSE still ends higher with zero false promotions, the history-aware budget is doing real work and not just the screen. For EGR, show a shift case where the two-environment mean adopts harmful changes often enough that its higher power is clearly not worth it.

## References

- Sun, Zeng, She, Wang. *Which Self-Improvements Should We Trust? Reliable Self-Improvement When Agents Reuse Their Benchmarks.* arXiv:2609.33180v2, 2026 (preprint, not peer reviewed). [https://arxiv.org/abs/2609.33180](https://arxiv.org/abs/2609.33180)
- Guo. *Evidence-Gated Research: Statistically Controlled Model Adoption in Adaptive Search.* arXiv:2610.01751v1, 2026 (preprint, not peer reviewed). [https://arxiv.org/abs/2610.01751](https://arxiv.org/abs/2610.01751)
- [Self-improvement claims at matched budget](/blog/paper-reading/ai-agent/self-improvement-claims-matched-budget)
- [The Huxley Gödel Machine](/blog/paper-reading/ai-agent/huxley-godel-machine-clade-metric-self-improvement)
- [ImpossibleBench](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation)
