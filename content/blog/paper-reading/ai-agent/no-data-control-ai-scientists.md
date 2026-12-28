---
title: "The No-Data Control: How Much of an AI Scientist's Result Came From the Data?"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "BioStudyBench scores agents with and without data, and a study of 25,000 agent runs looks inside the reasoning traces. Together they show why a correct answer is not yet a discovery."
tags: ["paper-reading", "agent", "ai-agent", "ai-scientist", "benchmarks", "evaluation", "data-leakage", "scientific-reasoning", "reproducibility"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "BioStudyBench: Evaluating Agents on Post-Cutoff Biomedical Studies / AI scientists produce results without reasoning scientifically"
  authors: "David Li, Shaamil Karim, Christian Gensbigler; Martiño Ríos-García, Nawaf Alampara and colleagues"
  venue: "arXiv preprints 2026, not peer reviewed (the BioStudyBench PDF is formatted as a NeurIPS 2026 workshop paper)"
  url: "https://arxiv.org/abs/2610.07614"
---

> [!tldr]
> - **The question.** When an agent reports a finding, did it get there from the data, or could it have said the same thing with no data at all?
> - **The control.** BioStudyBench runs 25 post-cutoff biomedical tasks twice: with data and tools, and with nothing. Eight models pass 24% to 51% with nothing and 56% to 95% with everything.
> - **Inside the trace.** A second paper analyses agent traces across eight science domains and reports that gathered evidence is ignored in 68% of them.
> - **Surprise.** Failing to recognise a finding did not stop a model from guessing its direction and significance.
> - **Where it is weak.** The benchmark has 25 tasks, neither paper runs both checks on the same runs, and the second paper's appendix disagrees with several of its own headline numbers.

**Status.** Both sources are arXiv preprints and neither is peer reviewed as far as their PDFs show. BioStudyBench is [arXiv:2610.07614](https://arxiv.org/abs/2610.07614), version 1, dated 6 October 2026. "AI scientists produce results without reasoning scientifically" is [arXiv:2604.18805](https://arxiv.org/abs/2604.18805), version 1, dated 20 April 2026.

## The problem: a right answer has more than one source

Ask an agent whether serum magnesium is associated with depressive symptoms in a national health survey. It can download the files, fit the model and report an odds ratio. It can also write down a plausible odds ratio from what it already knows about the literature. If both land inside the published confidence interval, a benchmark that only reads the answer cannot tell them apart.

This is the same move as a placebo arm in a trial. A patient who improves on the drug tells you little until you know how often patients improve without it. For an agent, the "placebo" is the identical question with the data taken away. What is left after subtracting that arm is the part of the score that access to data and tools can claim.

## BioStudyBench: the same question, twice

The benchmark contains 25 tasks taken from biomedical studies first published between July and September 2026, after June 2026, the latest developer-reported knowledge cutoff among the eight models. The agent gets a neutral question, the name of the public source and an answer format. It does not get the files. It has to find and download them, read the codebooks, merge and recode records, and report.

![Figure 1 from Li et al. (2026): a task card feeds an agent that works with date-restricted literature tools, public data hosts and a Python sandbox, followed by deterministic scoring and an audit, with a text note on the paired no-data run](/imgs/blogs/no-data-control-ai-scientists-fig1.webp)

*Figure 1 of the BioStudyBench paper. The reference claims stay outside the sandbox, and every task has a second run with no data.*

The leakage controls are the part worth copying. Literature search is filtered by date and re-checked on return, each task blocklists its own seed paper, web search is off, and the shell reaches only allowlisted data hosts. The paper reports that across 17,429 tool calls, none of the 8,071 records the tools returned was dated after the cutoff. It also describes a post-hoc audit that re-resolves identifiers the agent cited from memory, though I found no count of what that audit flagged.

Each model runs every task under both conditions, three times each. The "with data and tools" arm has limits of 300 turns and 90 minutes. The "prior knowledge" arm gets the question and answer format, no tools and no data.

### The math of a paired score

A task passes if the primary estimate falls inside the original paper's 95% confidence interval, or, when the paper reports only an association, if direction and significance match. Call the set of tasks $T$ with $|T| = 25$, and let $s_{m,c,r,t} \in \{0, 1\}$ be the outcome for model $m$, condition $c$ (data or prior), repeat $r$ and task $t$. The reported rate is

$$P_{m,c} = \frac{1}{3} \sum_{r=1}^{3} \frac{1}{25} \sum_{t \in T} s_{m,c,r,t}$$

Timeouts, run errors and unscored answers count as zero. The quantity the control buys you is the difference:

$$\Delta_m = P_{m,\text{data}} - P_{m,\text{prior}}$$

One task is worth four points in a single repeat, so a ten-point gap between two models is about two and a half tasks.

![Dumbbell chart of pass rate without data and with data and tools for eight models, with the gap in points on each line and an axis starting at 20 percent](/imgs/blogs/no-data-control-ai-scientists-1.webp)

*Redrawn from Table 2 of the BioStudyBench paper. The gaps are differences between the two means.*

| Model | Weights | No data | With data and tools | Gap (points) | Share of remaining room closed |
|---|---|---|---|---|---|
| GPT-6 Astra | closed | 50.7 ± 8.3 | 94.7 ± 2.3 | 44.0 | 89% |
| Gemini 3.8 Flash | closed | 40.0 ± 10.6 | 94.7 ± 6.1 | 54.7 | 91% |
| Claude Opus 5.5 | closed | 46.7 ± 6.1 | 93.3 ± 2.3 | 46.6 | 87% |
| GLM 5.3 | open | 26.7 ± 2.3 | 81.3 ± 6.1 | 54.6 | 74% |
| DeepSeek V4.1 Flash | open | 25.3 ± 6.1 | 76.0 ± 4.0 | 50.7 | 68% |
| GPT-6 Luna | closed | 24.0 ± 4.0 | 74.7 ± 6.1 | 50.7 | 67% |
| MiMo V2.6 Pro | open | 26.7 ± 6.1 | 66.7 ± 12.9 | 40.0 | 55% |
| Qwen3.8 27B | open | 24.0 ± 0.0 | 56.0 ± 10.6 | 32.0 | 42% |

Numbers are percentages over 25 tasks, mean and standard deviation across three repeats. The last column is my own calculation, not the paper's:

$$g_m = \frac{P_{m,\text{data}} - P_{m,\text{prior}}}{100 - P_{m,\text{prior}}}$$

It matters because a model that already passes half the tasks has less room to gain. By raw gap, GPT-6 Astra sits sixth of eight. By $g_m$ it is second.

### A worked example

Take GPT-6 Astra. Without data it passes 50.7% of 25 tasks, about 12.7 tasks per repeat. With data it passes 94.7%, about 23.7. The headline score of 94.7 is real, but more than half of that many tasks were reachable with an empty sandbox.

![Two grids of 25 task squares for GPT-6 Astra: 12.7 filled without data and 23.7 filled with data](/imgs/blogs/no-data-control-ai-scientists-2.webp)

*Counts averaged over three repeats. The grids do not say which tasks passed in which arm, and the with-data passes need not contain the no-data passes.*

That last caveat is important. A ratio of means does not tell you that the 12.7 tasks passed from memory are the same tasks that later passed from data. The paper's claim-level figure does look at pairs: data corrects 69% to 84% of each model's prior errors and reverses few of the claims the prior already had right.

![Figure 3 from Li et al. (2026): three dot plots, one per task, with hollow no-data estimates, blue with-data estimates and a line for the published value, for eight models](/imgs/blogs/no-data-control-ai-scientists-fig2.webp)

*Figure 3 of the BioStudyBench paper. Hollow markers are answers without data, blue markers are answers with data. Two tasks converge on the reference; on the third the answers narrow but stay above it.*

On the third task, hospital administrative cost share, the failure appendix shows one mechanism: an agent took a pre-adjustment cost column as primary, and reported the value matching the paper only as a sensitivity analysis.

### Unrecognised does not mean unpredictable

The most useful number in the paper is in an appendix. During construction, the authors showed GPT-6 Sol only the neutral question for 2,131 shortlisted studies, all published after its cutoff, and asked it to bet on the result. It reported no knowledge of 1,814 of them, which is 85%. On those, it still matched direction and significance for 81% of the non-null findings.

For null findings the figure was 16% across all 101 of them. The model predicted a significant effect for 61% of 104 papers whose result was null. So the high hit rate on non-null results largely reflects a strong lean toward "there is an effect", which a literature full of positive findings rewards. The paper's text says the guesses reproduce publication bias, and the table supports that reading.

So a date cutoff is not enough: a finding can be new and still guessable. Only a no-data arm measures that.

## Inside the trace: did the evidence do anything?

A with-data arm that beats the prior arm shows that data helped the score. It does not show the agent reasoned with the data in a disciplined way. The second paper looks there.

Its authors run three models (Claude Sonnet 4.5, GPT-4o and gpt-oss-120b) under two scaffolds, ReAct and native tool calling, in eight domains, from molecular simulation and atomic force microscopy to spectroscopic structure elucidation and qualitative ion analysis. The paper reports more than 25,000 runs. It has no no-data arm; its subject is behaviour, not a subtraction.

They label each step of a trace as a hypothesis, test, evidence, judgment, update or commitment, draw edges such as "tests", "contradicts" and "updates to", and count structural patterns in the resulting graph. The labelling is done by Claude Sonnet 4.5, which is also one of the agents being evaluated.

![Figure 4 from Ríos-García et al. (2026): the trace annotation steps and the frequency of productive patterns and breakdowns by domain group](/imgs/blogs/no-data-control-ai-scientists-fig3.webp)

*Figure 4 of the Ríos-García paper. Panel B compares productive patterns with breakdowns across workflow, strategic and hypothesis-driven domains.*

The headline rates, as the main text states them:

| Pattern | Share of traces |
|---|---|
| Evidence gathered but not used | 68% |
| Beliefs never updated | 71% |
| Hypothesis stated, no test designed | 53% |
| Belief revised after a refutation | 26% |
| Several independent tests on one hypothesis | 7% |

Evidence non-uptake is highest in the easiest group: 82% in workflow domains, 66% in strategic ones and 60% in hypothesis-driven ones. In a workflow task the path is fixed, so reading a result and moving on may be exactly right. A low uptake rate there is weaker evidence of bad science than the same rate in an ion identification puzzle. The authors argue the stronger point, that the pattern does not change when the task demands it should.

### Scaffold, model and variance

To split credit, the authors first estimate each model's knowledge and reasoning ability from question-and-answer items using item response theory. For model $j$ and item $i$:

$$P(Y_{ij} = 1) = \sigma\big(a_i (\theta_j - b_i)\big)$$

Here $\theta_j$ is latent ability, $b_i$ is item difficulty, $a_i \gt 0$ is how sharply the item separates abilities, and $\sigma$ is the logistic function. A Bayesian binomial regression then predicts successes $k$ out of $n$ trials from those abilities plus scaffold, scope and environment:

$$k \sim \text{Binomial}(n, p), \qquad \text{logit}(p) = \eta$$

The main text reports reasoning ability at 41.4% of explained variance, environment scope at 30.1% and scaffold at 1.5%.

The average hides large cells. In the paper's own task-level score table, gpt-oss-120b moves from 0.00 to 1.00 on adsorption surface construction, and from 0.05 to 0.78 on the easiest retrosynthesis scope, just by switching from ReAct to tool calling. The authors note that 41% of its traces contained malformed responses and that they applied no repair loop. "Scaffold barely matters" is a statement about averaged variance, not about every deployment.

### Feeding the agent a winning trace

The boldest experiment injects part of a successful earlier run into the history before a new trial. In workflow domains, one or two successful steps are enough to beat baseline. In the harder domains, gains appear only when almost the whole winning trajectory is supplied, up to step $n-2$ or $n-1$.

![Figure 5 from Ríos-García et al. (2026): success rate against the injected step for successful and failed traces, pass-all-k and pass-at-k curves, and mean log-probability bars for three domain groups](/imgs/blogs/no-data-control-ai-scientists-fig4.webp)

*Figure 5 of the Ríos-García paper: trace interventions, reliability over repeated trials, and mean token log-probability.*

The reliability metric is the probability that all $k$ independent trials succeed. If a single trial succeeds with probability $p$, then

$$\text{Pass}^{\wedge k} = p^k$$

With $p = 0.5$, four trials in a row come out right only ${6.25}\%$ of the time. The paper reports that in the spectroscopy and ion analysis environments the measured value is below 0.05 by $k = 4$ to 6 at baseline.

## Where the second paper disagrees with itself

I checked the headline numbers against the appendix, and several do not line up.

![Four pairs of bars comparing main text with appendix: 68 and 64.3, 53 and 54.7, 26 and 25, 41.4 and 45.2](/imgs/blogs/no-data-control-ai-scientists-3.webp)

*The appendix values for the first three rows are simple means of the three model columns in Table H.16, my arithmetic.*

- **Variance share.** The appendix figure for the chosen model puts model identity at 45.2% with a 90% interval of 41.4 to 48.8, and environment by scope at 32.5%. The main text and abstract say 41.4% and 30.1%. The 41.4 equals the lower end of the appendix interval. The abstract also attributes it to "the base model", while the body attributes it to reasoning ability.
- **Per-model rates.** Table H.16 gives evidence non-uptake of 81%, 77% and 35% for Sonnet 4.5, GPT-4o and gpt-oss. The appendix prose above it says 88% for both of the first two. It says refutation-driven revision is 4% and 1%, while the table says 41% and 21%.
- **Spread between models.** A 35% against 81% split on evidence non-uptake is large. It sits awkwardly with a claim that the reasoning structure is similar across models.
- **Who checked the labels.** The methods section describes two annotators on 773 traces. The appendix mentions 626 traces and an agreement study with three annotators on 25.

A simple mean need not equal a trace-weighted rate, so 68 against 64 could be weighting. The prose-versus-table gaps cannot be. The agreement study reports 92.6% raw agreement and PABAK (a kappa adjusted for skewed labels) of 0.853, but Cohen's κ is 0.067 overall, because nearly every label was marked correct. That is evidence that reviewers rarely objected, which is weaker than evidence that they would have produced the same graph independently.

## Critique

**What is strong.** The paired design is cheap and exact: same question, same format, one arm without data. The trace study asks the question that outcome scores cannot, and publishes traces and annotations so others can re-count.

**What the evidence does not support.**

- A with-data pass is not proof of a correct analysis. BioStudyBench says so itself: a wrong analysis can give a right number, and a defensible alternative can fall outside the tolerance.
- The gap $\Delta_m$ bundles data, tools, code execution and literature search. It cannot say the data did the work, as opposed to a date-filtered paper the agent read.
- Date filtering does not prove the finding was absent from training or post-training data.
- With 25 tasks and three repeats, small differences between models are noise. MiMo's with-data standard deviation is 12.9 points.
- The trace study does not show that breakdowns cause failures. It shows they are common. Its limitations appendix also notes that earlier non-assistant messages are truncated to 100 characters when context overflows, which could itself make some evidence go unused. I did not find how often that fired.
- Temperature 0.0 runs on three 2024 and 2025 models say little about the eight 2026 models in the first paper. The two sets do not overlap.

**The missing ablation.** Neither paper changes the data and checks that the answer changes. A third arm with altered data and a known different truth would do that. An agent that returns the same estimate for real and altered files was not reading the files. This is my proposal, and neither paper ran it.

![A proposal with toy numbers: odds ratios under no data, real data and altered data, where an agent that uses the data gives 1.3, 0.92 and 0.70 and one that ignores it gives 1.3 every time](/imgs/blogs/no-data-control-ai-scientists-4.webp)

*A proposal, with toy numbers. An answer that stays put when the data changes did not come from the data.*

**What would change my mind.** If a study ran all three arms and found that with-data passes follow the altered truth almost every time, I would accept that BioStudyBench gains mostly reflect real analysis, whatever the traces look like. If agents with high pass rates kept returning the published number on altered files, the trace paper's worry would become a measured failure rather than a structural one.

## What to take into your own evaluation

1. **Always run the empty arm.** It costs one extra run per task and no tools. Report it next to the score.
2. **Report pairs, not only means.** Count the tasks that pass with data and fail without, and the reverse.
3. **Score nulls separately.** A guesser that always says "significant" looks competent on positive findings.
4. **Check the trace for dependence.** At minimum, ask whether any tool output changed a later decision.

For related failures of the same kind, see [what happens when a benchmark can only be passed by cheating](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation), [how primed agents reach opposite findings from one dataset](/blog/paper-reading/ai-agent/the-agentic-garden-of-forking-paths), and [claims for an AI scientist set beside an independent test](/blog/paper-reading/ai-agent/ai-scientist-claims-vs-independent-evaluation).

## References

1. David Li, Shaamil Karim, Christian Gensbigler. [BioStudyBench: Evaluating Agents on Post-Cutoff Biomedical Studies](https://arxiv.org/abs/2610.07614), arXiv:2610.07614v1, 2026.
2. Martiño Ríos-García, Nawaf Alampara and colleagues. [AI scientists produce results without reasoning scientifically](https://arxiv.org/abs/2604.18805), arXiv:2604.18805v1, 2026.
3. Code for the second paper: [lamalab-org/corral](https://github.com/lamalab-org/corral).
4. Sibling posts: [ImpossibleBench](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation), [The Agentic Garden of Forking Paths](/blog/paper-reading/ai-agent/the-agentic-garden-of-forking-paths), [Sakana's AI Scientist, claims and tests](/blog/paper-reading/ai-agent/ai-scientist-claims-vs-independent-evaluation).
