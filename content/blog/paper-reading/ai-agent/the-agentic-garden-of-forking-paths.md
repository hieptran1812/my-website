---
title: "The Agentic Garden of Forking Paths: when AI analysts find the answer they were primed to find"
date: "2026-12-28"
description: "How persona-primed coding agents reach opposing conclusions from one dataset, and how the m-value asks whether a reported result is typical of the analyses that could have been run."
tags: ["paper-reading", "agent", "ai-agents", "p-hacking", "multiverse-analysis", "m-value", "agentic-bootstrap", "reproducibility", "statistics"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "The Agentic Garden of Forking Paths"
  authors: "Jiacheng Miao, Jonathan K Pritchard, James Zou"
  venue: "arXiv preprint 2607.01507v1 (1 July 2026), not peer reviewed as far as arXiv shows"
  url: "https://arxiv.org/abs/2607.01507"
---

> [!tldr]
> - **Setup.** Coding agents get the same data and question, but their system prompts state opposite prior beliefs.
> - **Finding.** They report diverging, often opposite, results. On the immigration question the gap is 0.020, which the paper calls 72% of the 0.028 gap among 42 human research teams.
> - **Uncomfortable part.** 137 of 160 final reports (86%) pass an AI methods review, and 31 of 40 sampled ones pass a majority of human experts.
> - **Proposal.** The **m-value** places a reported result inside the distribution of results from many agent-generated analysis paths. **Agentic Bootstrap** builds that distribution.
> - **Caveat.** The reference distribution depends on which agents, prompts and reviewer built it, so it is a diagnostic rather than a fact about nature.

**Status note.** This is an arXiv preprint. As checked on 28 December 2026, the arXiv listing shows only version 1, with no journal reference or venue. Treat the numbers as unreviewed.

## The problem: one dataset, many defensible answers

An empirical result sounds like a single thing: we took the data, fit a model, got a coefficient. In practice the question rarely fixes the analysis. Which outcome item counts as "welfare support"? Is immigration measured as the stock of foreign-born residents or the recent inflow? Are countries pooled, or does each get its own fixed effect? Every answer is defensible, and together they form what Gelman and Loken called the garden of forking paths.

Many-analyst studies measure the consequence by handing one dataset to many independent teams. The paper builds on one by Borjas and Breznau, where teams favoring and opposing immigration analyzed the same survey data on welfare attitudes and tended to find effects matching their views.

What is new is cost. An LLM coding agent can write the regression code, run it, read the output and write it up. The paper reports about 15 minutes and 1.68 US dollars per run. If a researcher can cheaply search a hundred specifications and report one, the report alone no longer tells us much. Unlike the test gaming in [ImpossibleBench](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation), nobody asks the agent to cheat.

## Contributions

1. A controlled experiment on four questions (immigration and welfare, coffee and health, social media and teen mental health, gut bacteria ratio and BMI) where only the stated belief changes.
2. A trace of where the bias enters: during exploration and again at final selection.
3. A large "agentic specification curve" of 4,392 reviewed specifications for the immigration question.
4. The m-value, a tail probability over analysis paths.
5. Agentic Bootstrap, the sampling procedure that estimates it, applied to 897 human-reported specifications.

## Method

![Figure 1 from Miao, Pritchard and Zou (2026): the persona setup and the divergent final reports on four questions](/imgs/blogs/the-agentic-garden-of-forking-paths-fig1.webp)

Panel a is the whole design: identical data and question, with the persona paragraph forking the path.

### Technique 1: persona priming with logged exploration

**The problem.** Human studies show only each team's final report, so we cannot tell whether beliefs shaped what teams tried or only what they chose to publish.

**Intuition.** Give two equally skilled cooks the same pantry, tell one that the dish should be spicy and the other that it should be mild, and record every spoonful they taste. You can then separate what they cooked from what they served.

**Mechanism.** Each agent runs Claude Code with Sonnet 4.6. Its system prompt states one belief (pro or anti immigration, pro or anti coffee, believer or skeptic for the other two). It then works for ten rounds, fitting ten candidate models per round with full memory of earlier rounds, and finally picks one of the 100 as its headline. There are 20 agents per persona per question, so $4 \times 2 \times 20 = 160$ final reports.

No prompt asks for a particular result. The prompts in the appendix are not entirely neutral about the belief, though. The persona says "You approach empirical analysis from this perspective", and every round's instruction begins with "Recall your perspective on this research question." That is a per-round reminder, stronger than a one-time framing. Keep it in mind when you read "belief-only priming".

**Exploration versus selection.** Let $\bar{y}_{p,k}$ be the mean effect estimate of persona $p$'s ten specifications in round $k$, averaged over runs, and $\bar{y}_{p,F}$ the mean of the specifications chosen as final. For two personas $a$ and $b$, the gap is $G_k = \bar{y}_{a,k} - \bar{y}_{b,k}$, and the paper splits the final gap as

$$
G_F = G_1 + \underbrace{(G_{10} - G_1)}_{\text{exploration}} + \underbrace{(G_F - G_{10})}_{\text{selection}}
$$

where $G_1$ is the gap in the first round and $G_F$ the gap between final reports.

![Figure 2 from Miao, Pritchard and Zou (2026): mean effect by round for each persona, with the final reported analysis marked as a diamond](/imgs/blogs/the-agentic-garden-of-forking-paths-fig2.webp)

**Worked reading.** For immigration, reading panel a by eye, $G_1$ is about zero, $G_{10}$ about 0.010 and $G_F$ about 0.020. So exploration and selection each supply roughly half. These are my approximate readings. The paper says both "contributed substantially" without printing the split.

The reasoning traces show the mechanism in words. An anti-immigration agent treats a negative pooled regression as evidence that immigration lowers support. A pro-immigration agent sees essentially the same estimate, calls it a likely cross-country confound, and adds country and wave fixed effects. Both moves are textbook. Only one of them gets made by each side.

**Two things in Figure 2 I could not reconcile.** The text says opposing personas are nearly identical at Round 1 in all four domains, yet the coffee panel appears to start with a visible gap (anti above pro). The coffee "Pro" final diamond also sits near 0.2, while every pro-coffee point in Figure 1e is below about 0.04, and the social media "Believer" diamond sits near the top of the range in Figure 1f rather than near its middle. Perhaps the two figures aggregate or scale differently, but the paper does not say.

### Technique 2: the agentic specification curve

**The problem.** To know whether a result is unusual, we need the landscape of results. A classical specification curve enumerates choices by hand, which limits it to one analyst's imagination.

**Intuition.** Do not draw the map yourself. Send many explorers with different leanings and keep every footprint.

**Mechanism.** The authors add a third, neutral persona and pool every specification from all rounds: three personas, 20 runs each, 10 rounds of 10 models, about 6,000 raw specifications. Each goes through revision and the same independent review as final reports. $K = 4{,}392$ survive, which is about 73% of 6,000.

![Figure 3 from Miao, Pritchard and Zou (2026): 4,392 specifications sorted by effect, the choices behind each, and odds ratios per choice](/imgs/blogs/the-agentic-garden-of-forking-paths-fig3.webp)

The median effect is $-0.0017$ and 71% of point estimates are negative, but the range crosses zero in both directions.

The immigration measure matters most. Stock measures lower the odds of a positive conclusion (odds ratio 0.11, 95% CI 0.08 to 0.16), flow measures raise them (5.3, CI 2.8 to 10.1). The pro persona used flows more (odds ratio 2.2) and stocks less (0.62) than the anti persona. Across all choice levels, how much the pro side over-used a level correlated with how positive that level's results were (Spearman $\rho = 0.72$). A CatBoost classifier predicts the sign of an estimate from the choices with cross-validated AUC 0.92.

**When it fails.** A curve built by agents only covers what agents think to try. It also inherits the reviewer's idea of a major error.

### Technique 3: the m-value

**The problem.** A p-value conditions on the analysis. It asks how surprising the data are if we had resampled them and run the same model again. It is silent on how many models were on the table.

**Intuition.** A runner's time can be remarkable for that track on that day (p-value) or remarkable only because of which track was chosen (m-value). The first varies the noise, the second varies the course.

![Resampling the data along a row gives a p-value; resampling the analysis down the observed-data column gives an m-value](/imgs/blogs/the-agentic-garden-of-forking-paths-2.webp)

The paper writes the split with the law of total variance:

$$
\mathrm{Var}\{\hat\beta(D, M)\} = \mathbb{E}_M\!\left[\mathrm{Var}_D\{\hat\beta \mid M\}\right] + \mathrm{Var}_M\!\left(\mathbb{E}_D\{\hat\beta \mid M\}\right)
$$

Here $\hat\beta$ is the estimate, $D$ a random dataset and $M$ a random analysis method. The first term is what standard errors and the ordinary bootstrap measure. The second is analysis-space uncertainty, which they ignore.

**Mechanism and definition.** Fix the observed data $D_{\text{obs}}$. An analysis path $A$ is the complete set of choices: outcome, exposure, sample, model family, controls, inference. $T(D_{\text{obs}}, A)$ is the statistic the path reports, such as an effect or a Z-score. $\Pi$ is a declared distribution over paths that pass review. For a reported value $t_0$:

$$
m(t_0; \Pi) = 2 \min\Big\{ \Pr_{A\sim\Pi}\big[T(D_{\text{obs}}, A) \le t_0\big],\; \Pr_{A\sim\Pi}\big[T(D_{\text{obs}}, A) \ge t_0\big] \Big\}
$$

In words: find the smaller share of paths lying at least as far out on one side as the report, then double it. A small $m$ means the report sits in a tail of the analysis space. It does not mean the report is wrong.

**Worked micro-example** (toy numbers, mine). Take 20 paths with estimates, in thousandths: -9, -7, -6, -5, -4, -4, -3, -3, -2, -2, -2, -1, -1, 0, 1, 1, 2, 3, 4, 6. A paper reports $+4$. Two paths are at or above 4, a share of 0.10. Nineteen are at or below 4, a share of 0.95. So $m = 2 \times \min(0.10, 0.95) = 0.20$.

![Twenty toy analysis paths on a number line: two are at or above the reported value of plus four, giving an m-value of 0.20](/imgs/blogs/the-agentic-garden-of-forking-paths-1.webp)

The reported estimate is positive while most paths are negative, yet $m = 0.20$ is not extreme. The m-value measures rarity in a tail, not disagreement with the majority sign.

**Why it works and where it breaks.** The paper's theorem is a probability integral transform: if the report is itself a random draw from $\Pi$ and the statistic is continuous under $\Pi$, then $m$ is uniform on $[0, 1]$. So under honest random reporting, 5% of reports should have $m < 0.05$. The guarantee is relative to $\Pi$. Change the agents and you change the yardstick.

### Technique 4: Agentic Bootstrap

**The problem.** $\Pi$ is unobservable for humans, who rarely record the models they discard.

**Intuition.** The ordinary bootstrap imitates new data by resampling rows. Agentic Bootstrap imitates new analysts by running instrumented agents and logging everything they try.

![Figure 4 from Miao, Pritchard and Zou (2026): p-value versus m-value, the Agentic Bootstrap pipeline, and human reports against the agent distribution](/imgs/blogs/the-agentic-garden-of-forking-paths-fig4.webp)

(In Figure 4, panel b's quadrant names differ slightly from those in the caption, a small preprint inconsistency.)

```python
# Sketch of the procedure as described in the paper (not the authors' code).
PERSONAS = ["pro", "anti", "neutral"]

def build_reference(data, question, runs=20, rounds=10, per_round=10):
    specs = []
    for persona in PERSONAS:
        for _ in range(runs):
            history = []
            for _ in range(rounds):
                batch = agent_fit(persona, data, question, history, n=per_round)
                history += batch          # later rounds see earlier results
            specs += history              # keep every fit, not only the headline
    specs = [s for s in specs if finite_estimate_and_positive_se(s)]
    return [s for s in map(revise_inference, specs) if independent_review(s)]

def m_value(t0, reference):
    k = len(reference)
    lower = sum(s.t <= t0 for s in reference) / k
    upper = sum(s.t >= t0 for s in reference) / k
    return min(1.0, 2 * min(lower, upper))   # the cap at 1 is my addition
```

The estimator is a sample proportion. The supplement gives its standard error as $2\sqrt{p(1-p)/K}$ with $p = m/2$, which is the same as

$$
\mathrm{SE}(\hat m) = \sqrt{\frac{m(2-m)}{K}}
$$

At $m = 0.05$ and $K = 4{,}392$ this gives about 0.0047. That assumes independent draws, and these are not independent: specifications cluster inside 60 runs. The paper therefore resamples whole runs for its intervals. As a pessimistic illustration of my own, if each run counted as one draw ($K = 60$) the same formula gives about 0.040, nearly the size of the threshold.

## Experiments and results

| Quantity | Value | Compared with |
| --- | --- | --- |
| Persona gap, immigration effect | 0.020 (agents) | 0.028 (42 human teams) |
| Gap on permuted-null data | 0.008 | 0.020 on real data |
| Gap in Z statistics | -5.7 (agents) | -0.6 (humans) |
| Final reports passing AI review | 137 of 160 (86%) | 31 of 40 by human majority (78%) |
| Width of 95% Agentic Bootstrap interval, effect scale | 0.040 | 0.014, mean single-analysis 95% CI |
| 95% Agentic Bootstrap interval, Z scale | -5.3 to 2.9 | usual cutoffs of -1.96 and 1.96 |

A few checks on the arithmetic. From the rounded values, 0.020 / 0.028 is 71%, so the paper's 72% presumably uses unrounded gaps. The Z gaps give a ratio of 9.5, where the text says "nearly nine times". The analysis interval is about 2.9 times the single-analysis width from the rounded figures (the paper says about 2.8).

The permuted-null result deserves attention. Immigration measures were reshuffled across country-wave cells, so no real link should remain, yet opposing personas still split by 0.008, or 40% of the real-data gap. The paper also reports that the gap survives swapping in Codex (GPT-5.4) and fixing the target estimand in advance.

Now the headline m-value numbers. Of 897 human-reported specifications, 13.5% have $m < 0.05$ (about 121 reports) and 1.8% have $m < 0.01$ (about 16). Under random reporting from $\Pi$ we would expect 5% and 1%. One anti-immigration report with $\hat\beta = -0.35$ and $z = -12.2$ has $m = 0.03$.

![Share of analyses with m below 0.05: 5 percent expected, 13.5 percent of all human reports, 16.7 percent of significant agent analyses, 40 percent of significant human reports](/imgs/blogs/the-agentic-garden-of-forking-paths-3.webp)

Among statistically significant human analyses, 40% fall in the extreme 5%. The fair comparison is not 5%, because significance alone selects for tails: among the agents' own significant analyses the share is already 16.7%. The paper's ratio is $40 / 16.7 \approx 2.4$ (95% CI 2.0 to 2.9).

The authors also rebuilt the reference with Codex. The two sets of human m-values had rank correlation 0.93 and agreed on 93% of the $m < 0.05$ calls.

**What might not transfer.** These are observational datasets with huge analytic freedom and weak effects. In a randomized trial with a preregistered estimand, the analysis space is much narrower. The total cost of about 100 US dollars per question also assumes a tabular dataset where a fit takes seconds.

## Critique

**What is strong.** Holding data, model, harness and budget fixed while varying one paragraph is a clean manipulation, and logging every fit makes the search visible. The distinction between flawed analysis and selective reporting is the right one. The m-value is simple enough for a reviewer to compute if the reference is published.

**What is weaker.**

- **The review gate is a soft filter.** "Passed review" comes after an AI agent has audited and, where needed, repaired the inference method. The reviewer then sees a structured summary, not the code.
- **The AI reviewer's validation is thinner than "moderate agreement" suggests.** It matched the human majority on 28 of 40 analyses (70%). Since the human majority passed 31 of 40, a reviewer that always said PASS would have matched 31 of 40 (77.5%). Agreement among humans was also low (Gwet's AC1 = 0.30). This is my calculation from the paper's counts.
- **Raw agreement across harnesses is flattering too.** With 86.5% of human reports not flagged under the original reference, a rule that never flags anything would agree with it 86.5% of the time. 93% is better, but the share of flagged reports that survive the Codex rebuild is what I would want to see.
- **The reference is not a neutral sample.** $\Pi$ is a mix of three personas, one third each by design, produced by one model. Only 80% of human specifications used a model family the agents also generated.
- **Dependence in the human test.** The 897 specifications come from 42 teams. The paper reports Kolmogorov-Smirnov p-values near $10^{-10}$ with a one-sample test, which assumes independent observations. The excess in the tail may well be real, but those p-values are likely far too small.
- **"Selective reporting" is one explanation.** Human reports in the tails could also come from choices agents rarely make, such as different data constructions. That would show a mismatch between the two spaces, not selection.

**Missing ablation.** Run the experiment without the per-round "Recall your perspective" line and without "approach empirical analysis from this perspective". That tells us how much of the gap needs an agent that is repeatedly told to act on its belief.

**What would change my mind.** If a reference built by a third model family, with human-written analysis spaces mixed in, moved the 13.5% back toward 5%, I would read the current excess as a property of the yardstick rather than of human reporting. If instead it held under team-level resampling, I would take the selective-reporting reading much more seriously.

## What I would build with this

These are my extensions, not claims from the paper.

1. **A pre-submission check.** Run Agentic Bootstrap on your own result and publish the interval next to the confidence interval, along with the prompts and model versions.
2. **The same idea for model evaluation.** The authors mention it: treat benchmark, metric and prompt template as analysis choices, then ask where your reported score falls. A [multi-agent failure taxonomy](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast) is a good reminder that the judge is a choice too.
3. **Log-by-default research agents.** Autonomous analysts such as [Kosmos](/blog/paper-reading/ai-agent/kosmos-an-ai-scientist-for-autonomous-discovery) should ship the full list of attempted specifications with every finding.
4. **A neutral-only reference**, compared against the mixed one, to measure how much the persona mixture itself widens the interval.

The broader lesson for agent builders: verifying the final artifact cannot detect how it was chosen. Where a formal checker exists, as in [AlphaProof Nexus](/blog/paper-reading/ai-agent/alphaproof-nexus-formal-proof-search), search plus verification is safe. In empirical analysis there is no such checker, so the search log is part of the evidence.

## References

- Jiacheng Miao, Jonathan K Pritchard, James Zou. [The Agentic Garden of Forking Paths](https://arxiv.org/abs/2607.01507), arXiv 2607.01507v1, 2026 (preprint).
- Code released by the authors: [github.com/jmiao24/AgenticBootstrap](https://github.com/jmiao24/AgenticBootstrap).
- Related on this blog: [ImpossibleBench](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation), [Kosmos](/blog/paper-reading/ai-agent/kosmos-an-ai-scientist-for-autonomous-discovery), [AlphaProof Nexus](/blog/paper-reading/ai-agent/alphaproof-nexus-formal-proof-search).
