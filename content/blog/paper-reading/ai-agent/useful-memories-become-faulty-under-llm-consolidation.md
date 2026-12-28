---
title: "Useful Memories Become Faulty: What Happens When an LLM Agent Keeps Rewriting Its Lessons"
date: "2026-12-28"
description: "Why textual agent memory can get worse with more experience, which part of the update does the damage, and where the paper's own tables are weaker than its headline."
tags: ["paper-reading", "agent", "agent-memory", "memory-consolidation", "self-improving-agents", "large-language-model", "arc-agi", "in-context-learning", "evaluation"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "Useful Memories Become Faulty When Continuously Updated by LLMs"
  authors: "Dylan Zhang, Yanshan Lin, Zhengkun Wu, Yihang Sun, Bingxuan Li, Dianqi Li, Hao Peng"
  venue: "NeurIPS 2026 (poster); arXiv:2605.12978v2"
  url: "https://arxiv.org/abs/2605.12978"
---

> [!tldr]
> - **Claim.** When an LLM repeatedly rewrites past trajectories into a text memory, the memory often helps at first and then decays, sometimes below having no memory.
> - **Sharpest result.** GPT-5.4 loses accuracy on ARC-AGI problems it solved without memory, after consolidating ground-truth solutions to those same problems.
> - **Cause.** The update step, not the experience. Keeping raw episodes does as well or better than distilling them in most comparisons.
> - **Caveat.** Several summary sentences in the paper are stronger than its own tables. The direction holds; some magnitudes do not.

A coding agent solves a task, writes down what it learned, and reads that note before the next task. Do this a few hundred times and you expect a seasoned agent. This paper reports that you often get a confused one. It is a [NeurIPS 2026 poster](https://neurips.cc/virtual/2026/poster/148715) from UIUC and Tsinghua, and it is worth reading slowly because the finding and the fine print point in slightly different directions.

## The problem: a memory that rewrites itself

An agent here is a fixed-weight model plus an editable text store. Nothing is trained. All "learning" is text that gets placed back into the prompt.

The paper separates two kinds of memory. **Episodic** memory is the raw trajectory: the observations, actions and feedback of one episode. **Consolidated** memory is a distilled lesson that the model writes after reading one or more episodes. Systems such as CLIN, Agent Workflow Memory (AWM), Dynamic Cheatsheet and ACE maintain the second kind and update it as episodes arrive.

In my notation, let $B_t$ be the batch of episodes arriving at step $t$, $M_t$ the memory after that step, and $C$ the consolidation call (an LLM prompt). Streaming consolidation is a recursion:

$$
M_t = C(M_{t-1},\, B_t), \qquad M_0 = \varnothing
$$

The alternative is one call over everything, which the paper calls **Static-All**:

$$
M^{\text{static}} = C\big(\varnothing,\, B_1 \cup B_2 \cup \dots \cup B_T\big)
$$

The two see identical evidence. They differ only in that the stream feeds the model's own earlier output back into it $T - 1$ times. If $C$ were lossless, the order would not matter.

![Figure 1 from Zhang et al. (2026): memory success rises then falls on ScienceWorld, and falls with more examples on WebShop](/imgs/blogs/useful-memories-become-faulty-under-llm-consolidation-fig1.webp)

*Figure 1 of the paper. Left: ScienceWorld utility peaks near step 20 and declines by step 100 for memory caps of 16, 50 and unlimited. Right: on WebShop, AWM-distilled memory falls from 0.64 at 8 examples to 0.20 at 128, while raw trajectories end at 0.64.*

The WebShop panel is over 50 held-out episodes, so 0.64 to 0.20 is 32 solved episodes falling to 10. The dotted no-memory line sits at 0.20, so at 128 examples the benefit is gone, not negative.

## The cleanest test: forgetting what you could already do

Benchmarks with noisy self-generated trajectories leave an escape route: maybe the experience was bad. The authors close it. They take 19 ARC-AGI problems (small grid puzzles, solved here by writing code) that GPT-5.4 solves at 100% with no memory. They then consolidate from **ground-truth** solutions to those very problems. Every input is correct and on topic, so a good memory has nothing to do but stay out of the way.

![Figure 2 from Zhang et al. (2026): one-shot consolidation stays at 94.7 percent while streamed consolidation falls to 52.6 percent](/imgs/blogs/useful-memories-become-faulty-under-llm-consolidation-fig2.webp)

*Figure 2 of the paper. Static keeps 94.7% after 10 and 50 refresh rounds. Stream, which updates after each problem, falls to 73.7% after one round and 52.6% after ten.*

Those percentages are fractions of 19: 18, 14 and 10 problems. At round 10, streaming has broken 9 of 19, a 47.4% failure rate.

Watch the wording here. The abstract says GPT-5.4 "fails on 54%" of these problems. The introduction and related-work sections say 46%, and the appendix table is labelled "100% → 54%". So 54% is the surviving accuracy, not the failure rate. The abstract has it inverted.

The appendix also repeats this experiment ten times, and the picture softens. The batched condition averages $70.0 \pm 7.8$ and the streamed one $55.8 \pm 7.1$. If "batched" is the same setup as Static, which the appendix text implies, then the single run's 94.7% was lucky. One-shot consolidation also costs about 30 points on average, and streaming costs about 14 more. Streaming is still worse, but one-pass rewriting is not safe either.

On a wider set of 33 solvable tasks, mean single-attempt accuracy goes from $58.5 \pm 5.4$ with no memory to $55.1 \pm 4.9$ after one epoch of consolidation and $38.5 \pm 5.3$ after ten. Coverage (solved at least once in ten tries) drops from 33 of 33, to 22, to 20. The epoch-1 mean is within noise of the baseline while a third of the tasks have already become unreachable, which is a good argument for reporting both.

## Technique 1: separating the parts of an update

### The problem it solves

"Consolidation hurts" is not actionable. A streamed update does at least three things at once, and each calls for a different fix.

### The intuition

Picture a shared notebook that each new hire recopies. Information can be lost in the first summary of an event. The previous page can bias how the next event gets written. Or the copyist can edit an old line and damage it.

### The mechanism

The authors stream the same batches in the same order and change only what the update call may see or do:

| Variant | Sees old memory? | May edit old entries? | May delete? |
| --- | --- | --- | --- |
| Default | yes | yes | yes |
| A: append-only, visible | yes | no | no |
| C: add and delete | yes | no | yes |
| B: append-only, hidden | no | no | no |
| Raw trajectories | no consolidation | | |

The three named sources are **initial compression error** (lost on first abstraction), **cross-update conditioning** (old abstractions biasing new ones) and **destructive rewriting** (in-place edits).

### The math

To compare variants I express each as the share of the default-to-raw gap it wins back. With $a_v$ the accuracy of variant $v$:

$$
r_v = \frac{a_v - a_{\text{default}}}{a_{\text{raw}} - a_{\text{default}}}
$$

### A worked example

At batch size 1 with forced updates, GPT-5.4 at step 400 scores 43.2 by default and 76.6 with raw trajectories, a gap of 33.4 points. Variant A gets 50.0, so $r_A = 6.8 / 33.4 = 20\%$. Variant C gets 64.0, so $r_C = 62\%$. Variant B gets 70.0, so $r_B = 80\%$.

![Accuracy of five ways to update memory on ARC-AGI Stream, each shown against the raw-trajectory ceiling and the no-memory line](/imgs/blogs/useful-memories-become-faulty-under-llm-consolidation-1.webp)

*My redrawing of Table 5, with the no-memory mean from Table 17 added. Shares of the gap are my arithmetic.*

Section 6.4 says forbidding in-place rewriting "alone recovers most of the gap". That holds for C, which forbids edits but allows deletion. Variant A, which only forbids rewriting and deleting, recovers a fifth.

### Why it works, and when it breaks

B being best says old memory in the prompt is harmful. But this flips with update frequency. At batch size 8, hiding the old store does worse than showing it (56.0 at step 200 against 58.0), and B cannot deduplicate: it accumulates 4.83 times more entries and overruns the context window before step 400. B is a diagnostic, not a design.

The leftover 6.6 points between B and raw cannot come from conditioning or editing, since B has neither. The authors assign it to compression itself.

Note also where the default sits: 43.2 against a no-memory mean of $38.6 \pm 3.6$. In this particular setting, streamed memory is nearly worthless but not below baseline, and the 4.6-point difference is inside about two standard errors.

## Technique 2: what goes wrong inside the text

### The problem it solves

Accuracy curves do not say what a bad memory looks like. The paper reads the stores and names three failures: **misgrouping** (episodes from different problem types pooled into one lesson), **interference** (a lesson loses its applicability conditions and misleads a neighbouring task) and **overfit** (a narrow stream yields a lesson about the instances, not the strategy).

### The intuition

A useful rule has two halves: what to do, and when. Each rewrite tends to keep the verb and soften the condition, because the condition is the part that looks like an incidental detail.

### A worked example from the appendix

GPT-5-mini was shown one task, "recolor the largest object", through 50 consecutive memory rewrites. Round 1 reads "compute a global metric (e.g., max size)". Round 50 reads "Find the maximum value of a derived per-object numeric attribute". The one property the task selects on has been edited out.

![One memory entry across 50 rewrites: the property that picks the target object disappears, leaving several candidate attributes](/imgs/blogs/useful-memories-become-faulty-under-llm-consolidation-3.webp)

*The quoted text is from Appendix D.2. The grid and candidate readings are my illustration, not an experiment.*

The other exhibit is surgical. An AWM-consolidated WebShop memory contained eight workflows, the last of which said to keep clicking "Next" until a suitable product appears, with no stop rule. Deleting only that workflow moved GPT-5.4-mini from 7 to 14 solved out of 50, and GPT-5-mini from 18 to 23. These are single runs, but they show one bad entry doing concrete damage.

### When it breaks worse

Stream design matters. Mixing task types within a batch speeds the decline. On a 15-task ScienceWorld sequence, consolidating jointly over tasks 1 through $t$ ends 203 points of cumulative score behind distilling each task fresh.

![Figure 3 from Zhang et al. (2026): streamed consolidation loses 17 to 38 points against grouped or one-shot construction on four models](/imgs/blogs/useful-memories-become-faulty-under-llm-consolidation-fig3.webp)

*Figure 3 of the paper, on ALFWorld. Stream loses 17.2 to 38.5 points. Its bars still sit above the no-memory bars for all four models.*

That last observation is easy to miss. On these ALFWorld runs, streaming throws away much of the value of memory without going below zero-shot. A separate 200-stage erosion run ends close to baseline: the 4B solver finishes at 15 of 48, exactly its no-memory score.

## Technique 3: letting the agent choose whether to abstract

### The problem and the mechanism

If forced rewriting is the harm, stop forcing it. The paper builds **ARC-AGI Stream**, a testbed with known problem families and two stores: an episodic buffer of problem and solution pairs, and an abstract store of lessons. At each step the model can Retain an episode, Delete an entry or Consolidate. Three policies are compared:

- **Force:** consolidate every round, keep no episodes.
- **Auto:** the model chooses.
- **Episodic Management Only:** retain and delete, no abstraction at all.

![Figure 9 from Zhang et al. (2026): episodic-only management matches the best Auto mode, and Force trails Auto plus Episodic over 400 steps](/imgs/blogs/useful-memories-become-faulty-under-llm-consolidation-fig4.webp)

*Figure 9 of the paper. At step 400, Episodic Management Only and Auto with both stores tie at 54, Auto's abstract store alone sits at the 38% zero-shot line, and Force ends at 42.*

Given the choice, the model mostly retains. It consolidates on 74 of 400 steps (18.5%) at batch size 8, and 183 of 400 (46%) at batch size 32.

### The math, and a check

The fair question is whether Auto beats Force across settings. Appendix Table 18 gives ten-run means, so define $\Delta = a_{\text{Auto}} - a_{\text{Force}}$, with a rough standard error for $n = 10$ runs per arm:

$$
\mathrm{SE}(\Delta) \approx \sqrt{\frac{s_{\text{Auto}}^2 + s_{\text{Force}}^2}{n}}
$$

At batch size 1, step 400, $\Delta = 49.0 - 43.2 = +5.8$ with SE about 2.4. At batch size 8, step 400, $\Delta = 39.8 - 47.8 = -8.0$ with SE about 1.9. This treats runs as independent, which is my assumption.

![Auto minus Force accuracy in nine batch-size and step settings, with Auto ahead in only three](/imgs/blogs/useful-memories-become-faulty-under-llm-consolidation-2.webp)

*Computed from Table 18 of the paper. Auto is ahead in 3 of 9 cells and behind in 6.*

Section 5 says Auto "generally outperforms Force", citing the cumulative curves of Figure 5. The ten-run grid does not support that as a general statement. It supports it at batch size 1 by step 400, and partly at batch size 32.

The abstract also says Auto agents "double the accuracy" of forced ones. I could not find a pair that does. Figure 5 ends at 43.2% against 35.0% for GPT-5.4 (1.23 times). Figure 9 gives 54 against 42 (1.29 times). Raw trajectories against no memory is close to double (76.6 against 38.6), but that is a different comparison.

### When it breaks

An episode log only gets longer, and the authors concede that reuse across tasks will eventually require distilled lessons. Their result argues for keeping the evidence alongside the lesson, not for never writing lessons.

## Does ACE escape this?

My [ACE analysis](/blog/paper-reading/ai-agent/agentic-context-engineering-evolving-playbooks) covers how it works: itemized bullets, small deltas merged by plain code, no monolithic rewrite. The failure ACE targets is **collapse**, a memory that suddenly shrinks. The failure here is mostly **distortion**: merged families, over-general rules, confident wrong procedures. Append-only merging blocks the first and does not obviously block the second.

The nearest experiment is variant A, append-only with the store visible, which reached 50.0 against 76.6 for raw trajectories. A is not ACE (no helpful and harmful counters, no Reflector), so read that as a hint about compression and conditioning, not a verdict on ACE.

The paper does run ACE directly. Its peak-to-step-400 drop on AppWorld with GPT-5.4-mini is 50, the largest of seven frameworks, but only 10 with Claude Sonnet 5. On ALFWorld with GPT-5.4-mini it scores 79 where all raw logs score 90. It also wins one row: AppWorld with Claude Haiku 4.5, 74 against a best log baseline of 70. The paper does not spell out sample sizes for the drawdown table.

## Results at a glance

| Test | Baseline | Consolidated | Note |
| --- | --- | --- | --- |
| WebShop, AWM, 128 examples | raw logs 0.64 | 0.20 | 50 held-out episodes |
| ARC-AGI, 19 solvable, ten runs | no memory 100 | 55.8 streamed | batched 70.0 |
| ARC-AGI Stream, step 400 | raw 76.6 | 43.2 | no memory 38.6 |
| ALFWorld, GPT-5.4-mini, four runs | all logs 91.07 | ACE 75.30 | AWM 69.05 |
| GEPA prompt optimization | collapsed 47.9 | 66.3 | partial recovery |

Frontier agents managing their own memory through the OpenCode harness show the same rise and fall:

| Backbone | No memory | Peak | Step 400 |
| --- | --- | --- | --- |
| GPT-5.5 | 78 | 80 | 68 |
| Claude Sonnet 5 | 40 | 58 | 48 |
| GLM 5.2 | 22 | 44 | 22 |
| DeepSeek V4 Pro | 28 | 40 | 18 |

The table caption says every backbone falls to or below its no-memory level. Claude Sonnet 5 ends 8 points above it.

Long context is not the explanation: padding prompts to about 733K to 790K tokens costs under 4 points. GEPA's recovery is telling, because the prompt it selected tells the solver to treat the memory as a tentative hint and ignore it on conflict.

What may not transfer: these are short procedural tasks where a full trajectory fits in context, so raw logs are a strong competitor. In a deployment with months of history you need retrieval, and this paper does not test retrieval over episodes at that scale.

## Critique

**Strong.** The ground-truth regression test removes the usual excuse. The A, B, C ablation turns a vague complaint into separable parts. The episodic-only control is a baseline every memory paper should report.

**Weak.** The summaries outrun the tables in four places: the inverted 54%, "double the accuracy", "most of the gap" from forbidding rewrites alone, and "every backbone" returning to baseline. The Auto policy's advantage depends on batch size. In the OpenCode table, "peak" is the best of many checkpoints on 50 problems, where one problem is 2 points, so some peak-to-final drop would appear even from a flat noisy curve. GPT-5.5 peaks only 2 points above no memory, so its rise is not evidence of anything, though its 10-point fall below baseline is more interesting.

**Missing.** A full grid with no-memory baselines in every setting, and a rewrite condition with a hard preservation rule (keep every entry's applicability condition or reject the edit).

**What would change my mind.** A consolidator that matches raw trajectories on the 400-step stream at batch size 1, across several seeds, while keeping a store much smaller than the episodes. That would show the problem is the update prompt and not LLM consolidation as such. For now I would keep every episode, abstract rarely, never edit a lesson in place, and run the no-consolidation control before trusting any memory curve.

## References

- Zhang et al., [Useful Memories Become Faulty When Continuously Updated by LLMs](https://arxiv.org/abs/2605.12978), arXiv:2605.12978v2; [NeurIPS 2026 poster page](https://neurips.cc/virtual/2026/poster/148715).
- Authors' [project page](https://dylanzsz.github.io/faulty-memory/) and [code](https://github.com/DylanZSZ/Memory-Collapse-Eval).
- [ACE: playbooks that only grow by small edits](/blog/paper-reading/ai-agent/agentic-context-engineering-evolving-playbooks).
- [Memory in the age of AI agents: a survey](/blog/paper-reading/ai-agent/memory-in-the-age-of-ai-agents-a-survey).
- [Do self-improving agents improve at improving?](/blog/paper-reading/ai-agent/waiting-for-godel-do-self-improving-agents-improve-at-improving)
