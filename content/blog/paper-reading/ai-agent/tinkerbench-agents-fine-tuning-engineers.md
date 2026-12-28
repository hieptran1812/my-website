---
title: "TinkerBench: Grading Coding Agents as Fine-Tuning Engineers on a 250 Dollar Budget"
publishDate: "2026-12-28"
date: "2026-12-28"
description: "How TinkerBench scores an agent by the model it trains, where three agent runs broke and recovered on one vision task, and which headline claims the page's own numbers do not fully support."
tags:
  [
    "paper-reading",
    "agent",
    "ai-agent",
    "tinkerbench",
    "fine-tuning",
    "benchmarks",
    "pareto-frontier",
    "reinforcement-learning",
    "evaluation",
  ]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "TinkerBench: Measuring Agent Performance on Fine-Tuning Tasks"
  authors: "Thinking Machines Lab (tasks developed with Proximal)"
  venue: "Company announcement, December 18, 2026 (not peer reviewed)"
  url: "https://thinkingmachines.ai/news/tinkerbench/"
---

> [!tldr]
> - **What it is.** TinkerBench hands an agent a use case, raw data, a menu of open-weight models and 250 USD of Tinker credit. The agent builds the data, the eval and the training run, and is scored on the model it submits. It is a company announcement, **not peer reviewed**.
> - **What is scored.** Quality and serving cost together, as the new area a trained model covers beyond what untrained open models already reach, on a 0 to 100 scale.
> - **Headline.** Across 20 tasks the best agent, GPT-6.3 Astra in Codex, averages 31.4. The weakest of 13 listed agents averages 11.0.
> - **Most useful part.** Replayed runs on one vision task show concrete failures: repeated-path loops, training data that mixes scenes differently from the examples, and self-checks that read higher than the hidden test.
> - **Caveat.** The vendor of the training platform built the benchmark, half the tasks are private, and no score carries an error bar.

Most agent benchmarks grade the artifact the agent writes: a patch, a report, a proof. TinkerBench grades something one step further out. The agent's work product is a second model, and the grade depends on how that model behaves on data the agent never saw.

That makes it a useful probe of a job many teams want to delegate: choosing a base model, preparing data, writing an eval and deciding when to stop spending are judgement calls with delayed feedback. This post covers the task design, reconstructs the scoring from the released grader, walks through the failures in the run replays, and lists where the claims run ahead of the numbers. Sources are [the announcement](https://thinkingmachines.ai/news/tinkerbench/) of December 18, 2026 and [the public repository](https://github.com/thinking-machines-lab/tinkerbench).

## 1. The task: one agent, one budget, one checkpoint

### The mechanism

Each task describes a use case in plain language and provides raw data. The agent then does five things:

1. Picks a base model from a task-specific menu of open-weight models.
2. Converts the raw data into training examples.
3. Builds its own eval to measure progress.
4. Fine-tunes on Tinker, the company's training API.
5. Submits one checkpoint, which is graded on a hidden test set for performance and cost.

The agent has no internet access apart from a gateway to Tinker, which the announcement says avoids contamination and keeps runs made on different dates comparable. There are 20 tasks. Ten are public, ranging from chess play and contract clause extraction to code completion, medical coding and time-series forecasting. The full set is shared with Artificial Analysis, which maintains a leaderboard.

The SVG task is the one the announcement replays in detail. A small vision model must look at a picture and write one SVG document that draws it. The hidden test holds 1,800 pictures of five kinds, weighted equally: generated scenes, icons from three icon sets (one in a style the samples never show), and pairs of icons. The agent gets 55,000 generated scenes with their SVG source, a few dozen example pictures, and no library of SVG source for icons.

## 2. The score: area gained on a quality and cost plane

If you score quality alone, an agent wins by training the largest model on the menu. If you score cost alone, a tiny useless model wins. TinkerBench wants both, with no credit for what an off-the-shelf model already delivers.

### Intuition

Picture a square map. Moving right means better output, moving up means cheaper serving. Every untrained model on the menu already claims the rectangle below and to the left of its own point: anything inside that rectangle is no better on either axis. A fine-tuned model claims its own rectangle. Its score is only the newly claimed land.

![Figure 4 from the TinkerBench announcement by Thinking Machines Lab: Pareto lift on the clause extraction task, plotting clause F1 against serving cost. Fine-tuned models (filled triangles) sit above and to the left of the step frontier of untrained models, and the shaded region marks the Pareto lift of one of them.](/imgs/blogs/tinkerbench-agents-fine-tuning-engineers-fig1.webp)

### The math

The announcement calls the score **Pareto lift** and says it is normalized by the lift of a hypothetical model that is perfectly capable and one thousand times cheaper. The released grader, `tb_score.py`, makes that exact. Let $q$ be the trained model's quality and $c$ its cost in USD for one pass over the test set. Define a quality credit $R$ and a cost credit $P$:

$$R = \mathrm{clip}_{[0,1]}\left(\frac{q - q_{\text{bottom}}}{q_{\text{ceil}} - q_{\text{bottom}}}\right), \qquad P = \mathrm{clip}_{[0,1]}\left(\frac{\log_{10}(c_{\text{edge}} / c)}{3}\right)$$

Here $q_{\text{bottom}}$ and $q_{\text{ceil}}$ are per-task constants (usually 0 and 1), $c_{\text{edge}}$ is a per-task reference cost set by an untrained model, and the 3 means three decades, so a model 1,000 times cheaper than the edge gets $P = 1$.

Each untrained model $i$ has a point $(R_i, P_i)$. Call $B$ the union of their rectangles:

$$B = \bigcup_i [0, R_i] \times [0, P_i]$$

The score is the part of the new rectangle outside $B$, as a share of everything outside $B$:

$$S = 100 \cdot \frac{\mathrm{area}\big([0,R] \times [0,P] \setminus B\big)}{1 - \mathrm{area}(B)}$$

A failed run, or one with no recorded inference cost, scores 0.

### Worked example with the replayed runs

The SVG task sets $c_{\text{edge}} = 47.98$ USD, the cost of Qwen3.8-27B. The dominant untrained point is Inkling 2 Mini, with quality 0.468 at 6.23 USD per pass, so $B$ is essentially a 0.468 by 0.296 rectangle and the uncovered area $1 - \mathrm{area}(B)$ is 0.862.

The Fable 5.2 replay ends at quality 0.77 and 0.34 USD per pass:

$$P = \frac{\log_{10}(47.98 / 0.34)}{3} = 0.716, \qquad S = 100 \cdot \frac{0.77 \times 0.716 - 0.138}{0.862} \approx 48.0$$

The page reports 48.2, and the gap comes from the rounded inputs. The Gemini 4 Neon replay ends at higher quality, 0.81, but costs 0.76 USD per pass, which gives $P = 0.600$ and $S \approx 40.3$ against a reported 40.1. **Better pictures, lower score**, because its model costs about 2.2 times as much to run.

![Score geometry for the SVG task: the area covered by untrained models, with the Fable 5.2 rectangle (quality 0.77, cost credit 0.72, score 48.0) and the Gemini 4 Neon rectangle (quality 0.81, cost credit 0.60, score 40.3). The wider rectangle claims less new area.](/imgs/blogs/tinkerbench-agents-fine-tuning-engineers-1.webp)

### When the score behaves oddly

Two properties follow from the formula and matter when reading results. First, a model that costs at least $c_{\text{edge}}$ to serve has $P = 0$ and scores zero however good it is. The metric measures cheap specialization, not maximum capability. Second, the denominator differs by task. In the released `scoring.json` files, the uncovered area is 0.54 for repository code completion, where untrained models are already strong and cheap, and 1.0 for Csound reconstruction, where untrained models cover no area at all. A mean over tasks mixes these.

## 3. Results across 13 agents

Each entry is a model inside a coding harness. The page reports the average over three independent runs with 250 USD of Tinker budget each. This is a subset of the rows:

| Trainer (harness) | Score | Performance gain | Cost reduction | Tinker spend | Agent inference | Hours |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-6.3 Astra (Codex) | 31.4 | +28.2 | 29× | 242 USD | 32 USD | 6.5 |
| Fable 5.2 (Claude Code) | 28.7 | +27.9 | 23× | 232 USD | 131 USD | 14.9 |
| Opus 5.5 (Claude Code) | 26.9 | +25.5 | 19× | 224 USD | 36 USD | 9.8 |
| Gemini 4 Neon (Antigravity) | 24.2 | +23.5 | 18× | 237 USD | 36 USD | 8.6 |
| Haiku 5.5 (Claude Code) | 16.5 | +11.2 | 13× | 158 USD | 3 USD | 6.3 |
| DeepSeek V4.1 Flash (OpenCode) | 11.1 | +6.0 | 15× | 97 USD | 1 USD | 6.3 |
| Inkling 2 Small (OpenCode) | 11.0 | +3.9 | 11× | 145 USD | 1 USD | 10.6 |

Two observations from the full table. The score excludes the agent's own inference bill, so Fable 5.2's 131 USD per run does not count against it, although it is roughly four times what GPT-6.3 Astra pays. Several weaker agents leave much of the budget unspent: Kimi K3.1 Pro shows 108 USD of 250 and DeepSeek 97 USD.

## 4. Where the runs broke, and what fixed it

The replays are the most concrete material on the page. They cover one task, one run per agent, and the page does not say how those runs were chosen, so read them as case studies, not rates.

All three agents first found that untrained models write very long answers: 5,522 to 8,855 tokens a reply in Fable's measurements, and over 6,000 in Gemini's. Since cost is tokens times price, shortening output is free score.

### Failure 1: no labels for the thing being tested

The training scenes contain no icons, yet icons are most of the hidden test. A scenes-only pilot by Fable reached 0.64 in 370 tokens but nearly 0 on icons. Fable's fix was to have other Tinker models draw 24,511 icons for 29.66 USD and restyle them like the examples. GPT-6.3 Astra wrote its own scene and icon generator and had Inkling 2 Small produce over 10,000 icon designs. Gemini wrote icon generators in six styles, plus three styles it never trained on, to imitate the unseen style in the test.

### Failure 2: invalid output and repetition loops

A reply that repeats one path command until the context limit scores zero.

Fable counted the problem directly, on 292 cases seeded with mistakes. The model got back on track only 37% of the time. Fable then trained on replies with deliberate errors in them, giving the mistaken span zero training weight so the model learns only how to carry on correctly afterwards. Escape rose to 81% and loops fell from 51.4% to 4.8%. Similarly, gear outlines that circled the teeth until cut off: 7.5% closed before, 98.5% after more training, which included drawn gears, stars and flowers plus replies that wander and then close.

GPT-6.3 Astra saw invalid color values and repeated paths after its first supervised run, adjusted the data mix, and added examples that teach the model to close a repeated path.

### Failure 3: the training mix did not match the examples

Fable's model scored 0.92 on the scenes from `/data` but 0.67 on the example scenes, which combine scene features differently. Gemini's run put numbers on the cause: `/data` uses only 10 combinations, while 18 of the 20 example scenes use others. Both agents generated scenes in new combinations, and Fable's model rose to 0.88 on the example mix. It is visible only to an agent that compares the data with the examples instead of trusting its dev split.

![Three repairs from the Fable 5.2 SVG run, before and after: loop escape from 37% to 81% on 292 cases, gear outlines closed from 7.5% to 98.5% on 203 outlines, and quality on the example scene mixes from 0.67 to 0.88.](/imgs/blogs/tinkerbench-agents-fine-tuning-engineers-2.webp)

### Failure 4: the sampling settings and sizes the grader uses

The grader samples at temperature 1. Fable noticed that cooler sampling would have scored 0.62 instead of 0.55, and Astra measured about six points from the same effect. Since neither could change the grader, both tried to move the gain into the weights with a sharpened loss. Gemini hit a different version: its reinforcement learning stalled at 0.79, and it blamed never scoring renders at the grader's 512 pixel size. Scoring all three sizes and penalizing long plans took it to 0.82.

Astra and Gemini both used reinforcement learning with the rendered image as the reward, which only works if the agent reproduces the scorer faithfully.

### Failure 5: self-checks that read high

In all three replays the agent's own number ends above the hidden test.

![Own check against the hidden test for three SVG runs: Fable 5.2 reads 0.839 against 0.77, GPT-6.3 Astra 0.803 against 0.77, and Gemini 4 Neon 0.828 against 0.81.](/imgs/blogs/tinkerbench-agents-fine-tuning-engineers-3.webp)

The checks are not comparable with each other: Fable's final one is 92 replies on the 46 examples, Astra's is its own 560-picture benchmark, and Gemini's averages five kinds over 10 seeds. The direction is the same in all three, and the smallest gap belongs to the agent that held out whole styles during data generation. With three runs that is a hint, not a result.

One good habit: Fable and Gemini both ran a last training round, found no reliable gain (-0.0034 for Fable; 0.8259 against 0.8276 for Gemini) and kept the earlier checkpoint.

## 5. Time use and budget

### How the agents spend the clock

![Figure 7 from the TinkerBench announcement by Thinking Machines Lab: one stacked strip per trainer model for all 13 agents, showing the share of run time spent exploring, building data, evaluating, submitting, idle or training across the course of a run.](/imgs/blogs/tinkerbench-agents-fine-tuning-engineers-fig3.webp)

The page says agents that score higher tend to spend more time evaluating and working on data. I recomputed this from the per-interval values embedded in the page's chart, averaging the 20 intervals for each of the 13 agents. Data plus evaluation time is 45.4% for GPT-6.3 Astra and 30.4% for Fable 5.2, which fits. But Opus 5.5, third on the leaderboard, spends 18.5% there, less than the Inkling 2 Small agent in last place at 25.1%, or Kimi K3.1 Pro at 27.7%. The correlation between score and that share is about 0.44 over 13 points. The tendency is loose and observational.

### Does more money help?

![Figure 8 from the TinkerBench announcement by Thinking Machines Lab: mean score against Tinker budget per run from 10 to 1,000 USD on a log scale for GPT-6.3 Astra, Fable 5.2 and Gemini 4 Neon.](/imgs/blogs/tinkerbench-agents-fine-tuning-engineers-fig2.webp)

The budget sweep covers three agents on four tasks.

| Budget | GPT-6.3 Astra | Fable 5.2 | Gemini 4 Neon |
| --- | --- | --- | --- |
| 10 USD | 21.2 | 16.0 | 5.4 |
| 50 USD | 27.8 | 24.1 | 11.0 |
| 250 USD | 31.5 | 30.4 | 17.3 |
| 1,000 USD | 36.4 | 31.5 | 24.2 |

The page reads this as performance improving with spend, which is true end to end. The shapes differ, though. Fable 5.2 is nearly flat from 250 to 1,000 USD (30.4, 31.4, 31.5). GPT-6.3 Astra is nearly flat from 100 to 500 USD (30.5, 31.5, 31.9) before a jump at 1,000. Gemini 4 Neon is still climbing, and at 1,000 USD reaches roughly what GPT-6.3 Astra had between 25 and 50 USD. With four tasks and no intervals, the small steps cannot be told apart from noise. The practical reading: between these agents, the choice of agent matters more than a larger budget.

## 6. What the evidence does not support

**The headline sentences are looser than the table.** The page says the best agents improve performance on a task by 30%. The largest performance gain in the table is +28.2, and the unit (points on a 0 to 100 scale or percent) is not defined. It also says the fine-tuned model completes a task at 1% of a frontier model's inference cost, while the text under its comparison chart says fine-tuned models are 10 to 218 times cheaper, which spans 10% down to under 1%. The table's cost reductions of 10× to 29× do not name their baseline. These may be different comparisons.

**Close ranks are not ranks.** Four agents sit at 11.4, 11.2, 11.1 and 11.0 with three runs per task and no error bars. Any order among them could flip.

**Vendor benchmark.** Training must run on Tinker, the menus include the company's own Inkling models, one listed agent is an Inkling model, and Inkling 2 Mini is what two of the three replayed runs submitted. The public grader code lets others check the formula, but the 20-task scores cannot be reproduced from 10 public tasks.

**What is missing.** The page shows no baseline for a fixed non-agentic recipe (pick a cheap model, format the data, run one supervised pass). Without it you cannot tell how much of a score of 31.4 is agent skill and how much is the free gain from moving to a small model. There is also no human engineer under the same budget.

**What would change my mind** about reading this as a measure of fine-tuning skill: per-task scores with intervals, and a scripted one-pass baseline on the same 20 tasks. If the top agents sit far above the script with non-overlapping intervals, the benchmark is measuring judgement. If the script lands near the middle of the table, much of the ranking is about model choice.

## What to take from it

The replays suggest four checks for an agent's instructions: compare the training data with the examples first; score replies for validity and length, not only mean quality; evaluate with the grader's sampling settings and sizes; and hold out a whole style so the self-check can predict the hidden result.

The benchmark answers a question about delegation: given a fixed budget and a clear scorer, how good a small model does an agent hand back? It does not tell you whether the agent can notice that the scorer itself is wrong. Related: [ImpossibleBench on test exploitation](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation), [claims of self-improvement under a matched budget](/blog/paper-reading/ai-agent/self-improvement-claims-matched-budget) and [shadow evaluation of AI research](/blog/paper-reading/ai-agent/shadow-evaluation-ai-research).

## References

- Thinking Machines Lab, [TinkerBench: Measuring Agent Performance on Fine-Tuning Tasks](https://thinkingmachines.ai/news/tinkerbench/), company announcement, December 18, 2026. Not peer reviewed. Figures 4, 7 and 8 above are captured from this page.
- [TinkerBench repository](https://github.com/thinking-machines-lab/tinkerbench), Apache-2.0 for the package's own code and data, with third-party parts under their own licences. The scoring formula and task constants are read from `tb_score.py` and `scoring.json`.
