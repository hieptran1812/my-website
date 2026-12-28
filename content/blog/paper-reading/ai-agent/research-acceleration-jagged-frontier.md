---
title: "Research Acceleration, the Jagged Frontier: What OpenAI Measured Inside Its Own Lab"
publishDate: "2026-12-28"
date: "2026-12-28"
description: "OpenAI reports agent success, spend, research time and a capability index from inside its lab. What each number means, how it was computed, and which ones moved in the December update."
tags: ["paper-reading", "agent", "ai-agent", "research-acceleration", "coding-agents", "ai-rd", "recursive-self-improvement", "evaluation", "capability-index"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Research acceleration: The jagged frontier"
  authors: "OpenAI"
  venue: "OpenAI research report, 18 November 2026, interim update 23 December 2026. Company publication, not peer reviewed"
  url: "https://openai.com/index/research-acceleration-jagged-frontier/"
---

> [!tldr]
> - **What it is.** A company report in which OpenAI measures how coding agents have changed its own AI research: inputs (spend, runtime, researcher time), process (task success, surveys, interviews) and outputs (lines of code, experiments, a capability index). It is not peer reviewed, and there is no separate PDF.
> - **The headline.** Estimated success without human intervention on tasks worth 2 to 4 human hours rose from 23% in March to 46% in October.
> - **The catch.** That 46% covers 1 to 18 October. The December update's charts put full October at about 41%, slightly under September, and November 1 to 24 at 45%. The rise since March holds; the latest step is inside the noise.
> - **The jagged part.** Success differs widely by task: monitoring runs sits near three quarters, launching runs and framework code near one third.
> - **Where it fails.** Success is judged by an OpenAI model reading OpenAI transcripts, the researcher-time and value figures are proxies, and activity metrics are not research progress. The report says the last part itself.

A lab that says its models are starting to speed up the building of the next models is making a claim with large consequences, and one that is very hard to check from outside. This report publishes some of the internal evidence. The useful way to read it is to ask, for each number, what was counted, who judged it, and what would change if the counting rule changed. The December update revises several charts with more data, so we can watch some numbers move.

## 1. The structure of the claim

The report has three layers. **Inputs** are agent use and researcher time. **Process** is which tasks get handed off, whether agents finish them, and how workflows change. **Outputs** are lines of code, experiments and a capability score. Evidence strength is uneven across them: tokens and runtime are logged directly, success needs a judge, and code or experiment counts are only loosely tied to better models. The report itself says such increases "do not necessarily imply faster research progress".

## 2. Measuring task success: what "46% without intervention" means

This is the most interesting method in the report, so it is worth walking through in order.

**The problem.** You want to know how often an agent finishes a real research task alone. There is no answer key. Researchers do not label their sessions, and many sessions end with no visible signal either way.

**The intuition.** Treat it like a survey with non-response: compute the answer once assuming the unknown cases went badly, once assuming they went well, and report the range.

**The mechanism.** A GPT-6 Astra Codex agent reads sampled windows of interactive coding-agent use from the Research organisation and extracts the tasks that started there. For each task it records four things that matter here: the task type, using the O*NET AI R&D taxonomy from Epoch AI; an outcome (success, failed, tool errors, or uncertain); a count of human interventions; and an estimate of how many hours a competent professional would need without AI. To find the outcome it is told to prefer user feedback, then evidence that the work shipped (a merged pull request, a posted message), then evidence that later work built on it, and to report "uncertain" rather than trust the agent's own claim of success.

**The math.** For one user in one month, let $N$ be the number of sampled tasks, $S$ the number that succeeded with zero interventions, and $U$ the number with an uncertain outcome and zero interventions. Tasks with any recorded intervention count against the agent in both bounds. The lower and upper bounds are

$$
L = \frac{S}{N}, \qquad H = \frac{S + U}{N},
$$

and the plotted point is the middle, which amounts to assuming half of the unknown, unassisted tasks succeeded:

$$
\hat{p} = \frac{L + H}{2} = \frac{S + U/2}{N}.
$$

Bounds are averaged over user-months with equal weight, so one very heavy user does not dominate. Sampling noise is added by resampling user-months 10,000 times; the reported interval runs from the 2.5th percentile of the lower bound to the 97.5th percentile of the upper bound:

$$
\mathrm{CI}_{95} \approx \left[\, q_{0.025}(L^{*}),\; q_{0.975}(H^{*}) \,\right],
$$

where $L^{*}$ and $H^{*}$ are the resampled bounds and $q_{\alpha}$ is the $\alpha$ quantile.

**A worked example.** The figure below is a toy of mine, not report data. Twenty tasks: 7 succeed unaided, 4 are unaided but unknown, 9 fail or needed a human. Then $L = 7/20 = 35\%$, $H = 11/20 = 55\%$, and the dot you would see on the chart is $45\%$. A single "45%" hides a twenty point range.

![A toy of 20 tasks showing how unknown outcomes create a lower bound, an upper bound and a plotted midpoint](/imgs/blogs/research-acceleration-jagged-frontier-1.webp)

**Why it works, and when it breaks.** Bounds are honest about missing labels (the report says its earlier version excluded uncertain cases). But the "half succeeded" midpoint is a convention, and the interval covers missing outcomes and sampling, not a judge that is systematically lenient or strict. The duration bucket is also a model's estimate: on a Codeforces check the newer estimator gave much shorter times than the previous one (mean absolute error 25.1 minutes against 73.8), so changing estimators moves tasks between buckets. A task can be labelled success after heavy human help, but the zero-intervention rate counts it only with zero interventions.

## 3. What the success numbers show

![Estimated success without human intervention by estimated task duration and month, from OpenAI's December 2026 chart data](/imgs/blogs/research-acceleration-jagged-frontier-fig1.webp)

*Figure: re-rendered from the chart specification embedded in OpenAI's page (December version). The lower panel is each bucket's share of tasks.*

The long trend is large. On the 2 to 4 hour bucket the midpoint goes from 23% in March to 41.5% in September and 45.2% for 1 to 24 November. On 4 to 8 hours it goes from 12.8% to 34.9% and 34.2%.

The recent step is a different story. The November text says success "rose from 23% to 46%" (March to October) and from 13% to 35% on 4 to 8 hours. Those October values come from 1 to 18 October. The December charts use all of October, sampled at four times the earlier rate from 1 October, and give lower midpoints for every one of the longer buckets:

| Task length | March | September | Oct 1 to 18 (Nov report) | Full October (Dec update) | Nov 1 to 24 |
| --- | --- | --- | --- | --- | --- |
| 2 to 4 h | 23.0% | 41.5% | 45.7% | 40.5% | 45.2% |
| 4 to 8 h | 12.8% | 34.9% | 35.1% | 30.5% | 34.2% |
| 8+ h | 9.6% | 14.8% | 29.2% | 22.5% | 27.7% |

![The same months read twice: October as first published against October with full data](/imgs/blogs/research-acceleration-jagged-frontier-2.webp)

The report says each revised point estimate falls within its original confidence interval, so the intervals absorb a five to seven point move. The December summary does not restate the "nearly half" takeaway. I read the data as roughly 40 to 45% on 2 to 4 hour tasks, flat from September to November, well up since spring.

The 8+ hour bucket is only about 5% of tasks and swings from month to month, so do not forecast from it.

The report also warns that researchers may hand better agents harder tasks within the same bucket, so a flat rate does not prove flat capability.

## 4. The jagged frontier, task by task

![Estimated success without human intervention for 27 O*NET AI R&D task types, August to November 2026](/imgs/blogs/research-acceleration-jagged-frontier-fig2.webp)

*Figure: task-level success, 1 August to 24 November, re-rendered from the chart specification in OpenAI's page.*

At the category level the original chart (1 August to 18 October) gave Communicate 69%, Analyze 58% and Build 43%. At the task level the November text contrasts monitoring runs (79%) and technical questions (72%) with inference and serving code (25%) and building evaluation and agent environments (29%).

With data through 24 November the ranking still slopes the same way, but the low end moved:

| Task | Aug 1 to Oct 18 | Aug 1 to Nov 24 |
| --- | --- | --- |
| Monitor runs for issues | 78.7% | 75.4% |
| Answer a technical question | 71.6% | 71.7% |
| Build evaluation and RL environments | 28.5% | 37.9% |
| Write inference and serving code | 25.0% | 36.2% |
| Build training framework infrastructure | 29.3% | 33.1% |
| Launch training or eval runs | 34.9% | 32.7% |

The most quoted low number, 25% for inference code, became 36% with five more weeks of data. Its original interval ran from about 11% to 40%, so quote the ranking and not the decimals.

![Ragged skyline of agent success rates across research task types, with a 50 percent reference line](/imgs/blogs/research-acceleration-jagged-frontier-3.webp)

The report notes that low-success tasks could become bottlenecks: watching a run well does not help much if launching it still needs a human. It does not estimate how much time each task takes, so it cannot say which bottleneck binds hardest.

## 5. Inputs: spend, runtime and where people's time went

![Daily API-equivalent spend per researcher, median and 90th percentile, on a log scale](/imgs/blogs/research-acceleration-jagged-frontier-fig3.webp)

*Figure: API-equivalent spend per researcher (28-day average), re-rendered from OpenAI's December chart.*

The November text reports a median of about \$2,400 per researcher per day in October and about \$23,000 at the 90th percentile. These are **API list prices**, not OpenAI's costs, with internal models mapped to the nearest public price. They count interactive use only.

Then it reversed. Between the 28-day windows ending 18 October and 24 November, the median fell 44% (from about \$2,450 to \$1,365) and the 90th percentile fell 28%. Blended token use, computed with fixed weights of 1 per output token, 0.2 per uncached input token and 0.02 per cached input token, rose 3% at the median and 22% at the 90th percentile. So the drop is mostly price and model mix, which the report attributes to a cheaper, more token-efficient internal model, a shift to cheaper models, new hires and transfers, and it also notes changed subagent defaults.

The list-price basis spills into the ratio of agent spend to researcher labour cost (excluding equity, usually 70 to 80% of target pay): 2.0 in September, 4.5 in October, 2.6 in November. Internal deployment was about 2% of research compute as of September.

Runtime is steadier. Counting every eight hours of agent activity as one "agent workday", with silent gaps over 30 minutes excluded, the November text reports a rise from 0.5 to 5.7 workdays per researcher per calendar day, about 45 agent-hours. The revised series reads 5.8 on 18 October and 6.9 on 24 November. By mid October more than two thirds of included researchers averaged a daily peak of at least four concurrent agents, and more than 10% at least sixteen. Subagents count separately.

![Documented researcher time by area from January to September 2026, with growth for each area](/imgs/blogs/research-acceleration-jagged-frontier-fig4.webp)

*Figure: documented researcher-weeks by area, re-rendered from OpenAI's chart.*

Researcher time is measured indirectly. GPT-5.6 Sol agents classify public Slack posts, pull requests and internal documents into projects, and each researcher-week is split evenly across that person's projects. On the chart's common scale, Safety and Alignment went from 16.3 to 29.0, up 77%, the largest absolute rise (12.7 points). The report ties an inflection in that growth to the aftermath of what it calls the Hugging Face incident in July.

The body text says this area "almost doubling" where the takeaway says 77%; use 77%. Every area grew (the five go from about 100 to 138 on that scale), so much of this is more documented work, not only reallocation. Private channels and direct messages are excluded.

## 6. What researchers say

In a survey around early September, research staff answered a hypothetical: lose every coding agent better than GPT-5.2 for three months, or trade something to keep them. There were 101 submissions, of which about 90 gave usable answers. The weighted median was 30% of team compute and, in a separate question, 40% of team headcount, rising to 50% of compute if the question were asked in January 2027. The sample began with 30 random managers and then grew through Slack invitations and all-hands meetings, so it is not random. It is a stated preference about a situation no one will face.

Ten interviews are the most concrete part. All interviewees wrote code AI-first, three also described cutting slop or undoing poor design, five reported delays from needless detours when agents set up experiments, and six stressed checking outputs. As one put it: "Models do this constantly: they filter out invalids or incompletes, so your scores are actually wrong."

On ideas, every important idea named by posttraining and safety monitoring researchers for the latest releases came from people; only pretraining researchers described developing some with Codex. This rests on recall by one to four people per area.

## 7. Outputs: code, experiments and the capability index

Lines changed per active contributor, excluding tests and bots and capping each change at the 99th percentile, reached 6.7 times the pre-2025 average by 18 October and 7.15 times by 24 November.

Logged experiments per active experimenter averaged 1.68 times the 2025 baseline over the four weeks to 18 October, and 2.83 times over the four weeks to 22 November. That is a large move in five weeks. Read it with two details from the methods. The count is per **active** experimenter, so people who stop running experiments leave the denominator. And the daily limit of 100 experiments per owner namespace now excludes 69% of eligible experiments (up from 56% in 2025), so the metric depends heavily on a cap the authors chose. The methods also list compute growth as a possible contributor.

![OpenAI ECI scores over time with 90 percent intervals and the yearly gains marked](/imgs/blogs/research-acceleration-jagged-frontier-fig5.webp)

*Figure: OpenAI ECI (v1.3.1), re-rendered from the December chart. Diamonds are internal models under star-name aliases.*

The capability index, **OpenAI ECI**, follows Epoch AI's Capabilities Index: many models, many benchmarks, one scale. The idea is an item-response model, the family used to score exams where students sit different question sets. Each model $m$ gets an ability $\theta_m$; each benchmark $b$ gets a difficulty $d_b$ and a discrimination $a_b$. In the standard logistic form (my notation), the predicted normalised score is

$$
s_{mb} = \sigma\big(a_b\,(\theta_m - d_b)\big), \qquad \sigma(x) = \frac{1}{1 + e^{-x}},
$$

where $s_{mb} = 0$ is the benchmark's baseline and 1 its ceiling. Difficulty is the ability at which the score is halfway; discrimination is how sharply it climbs there. The fit uses regularised least squares with L2 strength 0.1, fixes one benchmark's discrimination at 1, and calibrates to Epoch's scores.

The November version reported 16.4 points per year since August 2025, against 14 for Epoch's trend since late 2024. The December version reports that the top OpenAI score rose about 9.4 points in 2025 (145.2 to 154.6) and about 22.3 in 2026 (to 176.9), and reads this as acceleration on this metric.

The comparison changed a lot between versions: the fit grew from 48 models to 95, from 96 benchmark versions to 179, moved to a single effort setting per model, and dropped some benchmarks meant to measure other things. It also adds seven internal models, all dated 2026, so the 2025 maximum comes from public releases while the 2026 maximum can include internal ones. That asymmetry does not explain the whole gap: GPT-6.3 Astra on the chart, at 174.6, is still 20 points above end-2025. The bootstrap intervals cover the choice of task groups only, not dates or model selection, and the index mixes in internal benchmarks that no one outside can inspect. OpenAI models also score higher relative to competitors on it than on Epoch's, so do not carry cross-lab rankings from it.

## 8. Critique

**What is strong.** It publishes methods, survey wording and bounds instead of one optimistic rate, shows low results next to high ones, and keeps the old chart versions visible.

**What is weak.**

- The success judge is one vendor model reading that vendor's sessions, and I found no agreement rate against human labels for outcomes or intervention counts in the page or its methods. That is the missing ablation: hand-label a few hundred sampled windows and report the confusion matrix.
- Judge, duration estimator and subject are correlated: better models may write transcripts a related grader rates higher.
- Most headline measures are activity. Nothing here links more code or more experiments to better research conclusions. The capability index is the closest, and it moves with compute and data too.

**What I would conclude.** Inside this lab, agents finish a materially larger share of multi-hour tasks alone than in spring, while humans still set direction and verify. "AI is accelerating its own improvement" is consistent with this data, not isolated by it.

**What would change my mind.** A human-audited sample showing the zero-intervention rate holds within a few points would raise my trust in the trend. A capability index, fit with a frozen benchmark set and the same public-versus-internal rule for both years, that no longer shows a faster 2026 would remove the acceleration claim.

Related reading here: [shadow evaluation](/blog/paper-reading/ai-agent/shadow-evaluation-ai-research), [self-improvement at matched budget](/blog/paper-reading/ai-agent/self-improvement-claims-matched-budget), [Cursor's agent swarms](/blog/paper-reading/ai-agent/cursor-agent-swarms-and-model-economics) and [measuring reward hacking](/blog/paper-reading/ai-agent/measuring-reward-hacking-baitbench-and-metr).

## References

- OpenAI, [Research acceleration: The jagged frontier](https://openai.com/index/research-acceleration-jagged-frontier/), research report, 18 November 2026, updated 23 December 2026. Not peer reviewed. All numbers and method details above come from the page text, its methods sections and its embedded chart data.
- METR, [acceleration assessment of Anthropic AI R&D](https://metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment/) (cited by the report).
- Epoch AI, [Epoch Capabilities Index](https://epoch.ai/eci) and [an O*NET for AI R&D](https://epoch.ai/gradient-updates/toward-an-onet-for-ai-rnd).
