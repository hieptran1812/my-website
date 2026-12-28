---
title: "Agent Skill Libraries: When to Keep a Skill, Retire It, or Trust It"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "Three preprints on agent skills, read together: paired with-and-without scores, held-out tests, and a per-model retirement label each answer a different question."
tags: ["paper-reading", "agent", "ai-agent", "agent-skills", "skill-libraries", "evaluation", "skillsbench", "overfitting", "skill-retirement", "llm-agents"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Beyond Gain: Measuring Skill Internalization for Agent Skill Retirement (with SkillsBench and Do Self-Evolving Skills Generalize to Held-Out Tasks?)"
  authors: "Yanze Wang et al.; Xiangyi Li et al.; Xihao Piao, Zifeng Wang and Zheng Chen"
  venue: "arXiv 2610.32322v1, arXiv 2602.12670v4, arXiv 2609.39148v2 (all preprints, not peer reviewed)"
  url: "https://arxiv.org/abs/2610.32322"
---

> [!tldr]
> - **Question.** An agent has a folder of skills (instructions plus scripts). Which should stay, which should go, and which should you believe in?
> - **Usefulness.** SkillsBench finds curated skills raise the average pass rate from 33.9% to 50.5% across 18 model and harness setups. Skills the agent wrote for itself scored below no skills at all.
> - **Trust.** A study of self-evolving skills finds that of 21 skills that improved on their training tasks, only 5 kept the whole improvement on new tasks.
> - **Retirement.** "The skill adds nothing" is not enough to delete it. Zero gain happens both when the model already has the capability and when neither the model nor the skill supplies it. Read the score without the skill instead, separately for each model.
> - **Where it is weak.** The retirement label reproduces poorly across tasks, the benchmark detects no reward difference between retirement rules, and all three papers are unreviewed.

A skill is cheap to add and awkward to remove. An optimiser rewrites it after a few failures, the model underneath gets upgraded, and soon nobody can vouch for what the library holds.

Three recent preprints attack different slices of this. [SkillsBench](https://arxiv.org/abs/2602.12670) (Li et al.) asks whether a skill helps. [Do Self-Evolving Skills Generalize to Held-Out Tasks?](https://arxiv.org/abs/2609.39148) (Piao, Wang and Chen) asks whether the help survives new tasks. [Beyond Gain](https://arxiv.org/abs/2610.32322) (Wang et al.) asks when a skill has become redundant. All three are arXiv preprints and **not peer reviewed**.

Some vocabulary first. A **skill** is a reusable package of instructions, sometimes with scripts, that the agent loads for a task. The **harness** is the program around the model that provides tools and surfaces skills. Run a task without the skill (average score $U$, unaided) and with it (score $A$, aided). The difference $A - U$ is the **gain**, the number most people reach for, and where the trouble starts.

## Test 1: does the skill help?

SkillsBench is 87 containerised tasks across 8 domains, each shipping a curated skill bundle and a deterministic test script. The agent is never told which skill to use. Every task runs with and without the bundle, three trials per cell, over 18 model and harness configurations.

The benchmark reports the absolute gain and also a normalised gain, the share of the remaining headroom that the skill closes:

$$g = \frac{p_{\text{skill}} - p_{\text{vanilla}}}{1 - p_{\text{vanilla}}}$$

Here $p_{\text{vanilla}}$ is the pass rate without skills and $p_{\text{skill}}$ with them. The paper reports 25.5%, averaged per configuration.

The headline is that all 18 configurations improve, by +4.1 to +25.7 points. The spread is the finding. The largest lift is OpenHands with GLM 5.1 (+25.7), while OpenHands with Gemini 3.1 Flash Lite barely moves (+4.1). Gemini 3.1 Pro scores 60.8% with skills in Gemini CLI and 52.8% in OpenHands. A gain belongs to a particular stack, not to the skill alone.

By task, 13 of 87 get worse with skills: heavier pipelines than needed, displaced native strategies, or solvers the agent cannot debug.

### Self-written skills lose to no skills

The sharpest result is a third arm, run on three configurations. The agent first writes its own skill pack with a skill-creator tool, without solving the task. A fresh session then solves the task with only that pack.

![Figure 10 from Li et al.: pass rates with no skills, self-generated skills and curated skills on three model and harness pairs. Self-generated sits below the no-skills baseline in all three.](/imgs/blogs/agent-skill-libraries-keep-retire-trust-fig3.webp)

*Figure 10 from Li et al. (SkillsBench). Self-generated skills land 8.1 to 11.5 points below having no skill, while curated ones add 18.2 to 24.8.*

The audit tempers the conclusion that models cannot write skills. In the Codex and Gemini runs, 10 of 12 audited trajectories never opened the generated pack. In the Claude Code runs, authoring shared the trial with solving and sometimes crowded it out.

When a pack was read, errors became load bearing. One asserted that a 3D file used millimetres, and both trials submitted an answer off by three orders of magnitude. (That verifier was later patched to accept either reading.)

The one clear self-generated win was leakage: the pack was written inside the graded environment and listed what the verifier checks.

### What the size analysis does not show

SkillsBench reports that tasks with one to three skills gain about 18 to 19 points, against 10.1 for four or more, and that comprehensive documentation gains only 0.7 points against about 19 to 22 for compact and standard length.

These compare **different tasks**, not one task with a longer or shorter skill. The comprehensive bucket has 5 tasks, and the standard-length group starts at 19.8% unaided against 38% to 39% for the others. Keeping skills short is a reasonable habit that this table does not prove.

## Test 2: does the help carry over?

A skill that passes test 1 on the tasks used to build it has not been tested. This matters most for **self-evolving skills**, where a method runs the agent on training tasks, reads the failures, rewrites the skill, and repeats.

Piao, Wang and Chen run one-shot writing plus five such methods (SkillGen, Trace2Skill, SkillOpt, EvoSkill, GEPA) on six benchmarks, with one model (Qwen3-Coder-480B), one agent and fixed splits. Test tasks stay locked until every method has frozen its final skill. They define, against the no-skill agent:

$$G_{\text{train}}(s) = 100\,[a_{\text{train}}(s) - a_{\text{train}}(s_\varnothing)], \qquad G_{\text{test}}(s) = 100\,[a_{\text{test}}(s) - a_{\text{test}}(s_\varnothing)]$$

$$\text{Retention}(s) = G_{\text{test}}(s) - G_{\text{train}}(s)$$

where $a_q(s)$ is the success rate of skill $s$ on split $q$ and $s_\varnothing$ is no skill. Subtracting the no-skill score on both splits removes the effect of the test tasks simply being harder.

A worked case. On SpreadsheetBench the no-skill agent scores 42.5% in training and 27.5% on test. EvoSkill's final skill scores 60.0% and 30.0%. So $G_{\text{train}} = +17.5$, $G_{\text{test}} = +2.5$, and retention is $-15$. The training curve promised seven times what a user would get.

![Training gain against test gain on SpreadsheetBench for six methods: most bars shrink on test, and one goes below zero.](/imgs/blogs/agent-skill-libraries-keep-retire-trust-3.webp)

*Gain over no skill on SpreadsheetBench, computed from the paper's Table 2. GEPA gains 5 points in training and loses 7.5 on test.*

Across the study, 21 of the 36 final skills gained on training. Five kept the whole gain, thirteen kept part, three kept none. And 10 of the 36 test scores are below the no-skill agent.

![Figure 2 from Piao et al.: train and test success rates over twenty rounds for two methods on three benchmarks.](/imgs/blogs/agent-skill-libraries-keep-retire-trust-fig2.webp)

*Figure 2 from Piao, Wang and Chen. On SpreadsheetBench the test line drifts far below the training line. On SWE-bench and HealthBench the two move more closely together.*

### What overfit skills look like

Reading the final skills, the authors find fixes for one failure written as rules for every task: hard-coded column names and output files, checklists with no applicability condition, and "create a summary file when one is required" turning into "always create one". That last edit raised the training score by 5 points and dropped the test score by 5.

An LLM judge that only reads the skills agrees with test results on 108 of 126 pairs of finished skills, but for single edits its rank correlation with the real test change is only 0.39 on SpreadsheetBench and about zero on RBioBench, the authors' R-programming suite. An edit has to be run.

The paper's own method, Generalizable Skill Optimization, keeps only a guide for writing skills and writes a fresh skill for each task. It scores highest on all six benchmarks. It also gets an extra model call and one retry per test task, which the authors state, so the comparison is between whole systems. An edit to the guide is kept only if

$$u = |R| - 2|B| > 0$$

where $R$ is the set of validation tasks the edit repairs and $B$ the set it breaks. Fixing five and breaking two gives $u = 1$, so it stays. Fixing five and breaking three gives $u = -1$, so it goes. That gate is useful even if you keep ordinary skills.

## Test 3: is the skill still needed?

Models improve, and some skills come to describe things the model now does unprompted. They still cost context. Beyond Gain calls such a skill **internalized** for a model.

The tempting rule is "delete when the gain is about zero". The paper's objection is that two opposite situations both produce that.

![Three paired bar panels: an internalized skill scores 1.0 with and without, an uncovered one 0.0 with and without, and a working skill 0.17 without and 1.0 with.](/imgs/blogs/agent-skill-libraries-keep-retire-trust-1.webp)

*The first two panels have identical gain. Only the unaided bar separates them.*

With "high" meaning 0.7 or more and "low" meaning under 0.4, the states are:

| State | Unaided $U$ | Aided $A$ | Right action |
| --- | --- | --- | --- |
| Internalized | high | high | retire |
| Skill works | low | high | keep |
| Uncovered | low | low | keep, flag for repair |

### Measuring the unaided score

For each skill, a generator from a different model family writes an executable task that states the goal but not the content the skill supplies. An adjudicator keeps only the rubric items that need the skill's information, the **capability items** $C$. With $k$ runs per arm and $y^{0}_{rc}, y^{1}_{rc} \in \{0,1\}$ the outcome of item $c$ in run $r$ without and with the skill:

$$U = \frac{1}{k}\sum_{r=1}^{k}\frac{1}{|C|}\sum_{c \in C} y^{0}_{rc}, \qquad A = \frac{1}{k}\sum_{r=1}^{k}\frac{1}{|C|}\sum_{c \in C} y^{1}_{rc}$$

The paper's own example is a skill for reading store reviews through a connector. Four capability items pass unaided at rates 0, 0, 0.33 and 0.33, so $U = 0.17$. With the skill all pass, so $A = 1.00$. Keep it.

The rule, which they call the **level rule**, retires when $U \ge 0.8$. There is one guard. A high $U$ might just mean the task was easy, so the verdict counts only if some other "witness" model gains from the skill on the same items:

$$\max_{w \in W}\,(A_w - U_w) > 0.1$$

That gate matters. It admits only 52.6% of tasks with $U \ge 0.8$. Nearly half of what looks like internalization comes from tasks on which no other model benefits from the skill either.

![Figure 2 from Wang et al.: scatter of 844 gated skills by unaided and aided score, with the gain band running diagonally and the level threshold vertical.](/imgs/blogs/agent-skill-libraries-keep-retire-trust-fig1.webp)

*Figure 2 from Wang et al. The band $|A - U| < 0.10$ runs diagonally through both the uncovered corner and the internalized corner. The vertical line at $U = 0.8$ cuts only the latter.*

### What the audit finds

On 844 gated skills with Qwen3.6-27B as the deployment model:

| Rule | Library retired | Uncovered skills removed | Internalized skills removed |
| --- | --- | --- | --- |
| gain < 0 | 9.4% | 12.3% | 10.7% |
| gain ≤ 0 | 25.0% | 53.4% | 45.4% |
| gain within ±0.10 (band) | 27.8% | 57.5% | 61.3% |
| $U \ge 0.8$ (level) | 26.4% | 0% | 77.1% |

Read the 0% with care. "Uncovered" is defined as $U < 0.4$, so a rule that retires only at $U \ge 0.8$ cannot touch it by construction. The paper says these comparisons mainly show that the rules pick different skills. Its fairer test reads the verdict on one task and the state on a second task. There the band removes 45% of uncovered skills and the level rule 14%, over only 29 decisions.

The "more than half" claim holds for all four models on the main (adversarial) library; on the second, Tessl-single, the band removes 47.6%.

The paper also mentions an alternative that deserves attention. Adding $A \ge 0.7$ to the gain band removes no uncovered skill under any of the four models and reproduces slightly better than the level rule (kappa 0.47 against 0.42), though it retires fewer internalized skills (166 against 209).

### One model at a time

![The same skill's unaided score under four models: 0.89, 0.81, 0.00 and 0.93, so three retire it and one must keep it.](/imgs/blogs/agent-skill-libraries-keep-retire-trust-2.webp)

*A second skill from the paper's Figure 1. DeepSeek-V4-Flash scores zero without it while three other models would retire it.*

Across pairs of models, verdicts flip for 14% to 23% of skills, against 5% to 9% from re-sampling one model's runs. Retirement belongs to the pair (skill, model), so a shared hub should hide a skill per model, not delete it.

### How much to trust the label

This is the weakest part, and the authors report it plainly. Across runs of the same task, $U$ is stable (reliability about 0.90 for a three-run mean). Across **two different tasks for the same skill**, it is 0.41. The verdict's Cohen's kappa (agreement above chance) is 0.42 for the level rule against 0.23 for the band. Better, and still modest.

The practical consequence is to spend on tasks rather than repeats. With $n_t$ tasks and $n_r$ runs each, the error variance of the score is

$$\sigma_e^2 = \frac{\sigma_t^2}{n_t} + \frac{\sigma_r^2}{n_t\,n_r}$$

with their estimates $\sigma_t^2 = 0.053$ for task noise and $\sigma_r^2 = 0.036$ for run noise. More runs can never remove the first term. Take a skill whose true level is 0.6, or 0.2 below the threshold. With one task and one run, $\sigma_e \approx 0.30$, and the normal approximation puts the chance of a wrong retirement near 25%. With three tasks it falls to about 12%. The authors warn that this approximation overstates flip rates, so use it to compare designs, not to predict errors.

Their advice is one run per task, with extra tasks only for skills within 0.2 of the threshold. (The text gives both 16.1% and 15.2% error for what reads as the same three-runs-on-one-task design.)

### Does retirement cost anything?

They delete retired skills from SkillsBench environments (81 tasks from what appears to be an earlier release, which has fewer than the current 87) and rerun. The level rule retires 18 of 59 admitted skills and changes mean reward by −0.2 points (95% interval −2.7 to 2.4). Deleting **all** skills costs 19.1 points, so the benchmark can register a loss.

But no rule shows a detectable cost, the gain band included. The level rule touches only 17 of the 81 tasks, and the upper limit per touched task is about 11 points. That is absence of evidence.

The band's source method also scores all-or-nothing: 28 of its 31 retirements are probes that no run in either arm passed in full.

## Putting the three together

![A skill passes a held-out test, then a per-model retirement check, and returns for re-measurement when the model changes.](/imgs/blogs/agent-skill-libraries-keep-retire-trust-4.webp)

*One way to chain the three tests. The arrangement is mine; no paper runs it end to end.*

This is my synthesis, not a procedure any of the three evaluates.

1. **Trust.** Admit a new or rewritten skill only if it beats the no-skill agent on tasks that played no part in writing it. Count the tasks it breaks, not just the ones it fixes.
2. **Keep.** While the unaided score is low and the aided score high, leave it alone. Where both are low, do not delete it and do not rely on it. Repair it.
3. **Retire.** Retire softly, per model, only when the unaided score is high on a task that the skill demonstrably helps some other model with. Re-measure when the deployment model changes.

Retirement needs synthesized tasks, witness models and a judge. The paper estimates relabelling for a new model at 61% cheaper than starting over.

## Critique

**Strong.** All three use a no-skill baseline, the cheapest control and the one most often missing, and Beyond Gain says which of its comparisons are circular.

**Weak.**

- **One model, small test sets** in the held-out study. Temperature zero, and test sets of 17 to 40 tasks, so a single task moves a score by 2.5 to 5.9 points. Many per-benchmark differences are one or two tasks.
- **Synthetic tasks** in Beyond Gain. Each task is generated from the skill it evaluates, and items were written from the same text. About 10% of capability items are passed without the skill by all four models on every run, so some "capability" items are not diagnostic.
- **A judge that scores itself.** The target model judges its own runs. A second judge agreed on 91.4% of verdicts, but a regrade by Claude Opus 5.5 found 9% of full marks unsupported, enough to lift $U$ near the threshold by about 0.1.
- **Lost coverage.** A difficulty filter dropped 859 of 3,000 attempted skills, the ones most likely to be internalized. The authors reweight for it: the band's retirement share rises from 27.8% to 40.3%.
- **Selected evidence.** The SkillsBench failure patterns and the overfit examples come from reading chosen trajectories and skills.

**The missing ablation.** Nobody takes one library through held-out admission, retirement, and reward on fresh tasks as models change.

**What would change my mind.** On retirement, I would drop the level rule in favour of the gain-with-aided-floor rule if a multi-task replication showed the two reproducing equally well and costing the same reward downstream. On self-evolving skills, I would relax the held-out requirement if several models and repeated seeds showed training gains predicting test gains closely. Today's one-model evidence does not.

Related: [agentic context engineering](/blog/paper-reading/ai-agent/agentic-context-engineering-evolving-playbooks), [ReasoningBank](/blog/paper-reading/ai-agent/reasoningbank-reasoning-memory), [faulty memories under consolidation](/blog/paper-reading/ai-agent/useful-memories-become-faulty-under-llm-consolidation) and [self-improvement under a matched budget](/blog/paper-reading/ai-agent/self-improvement-claims-matched-budget).

## References

- Yanze Wang, Pengfei Yao, Tianyi Sun, Hongda Chen, Yunyun Han, Jun Sun, Chuanrui Hu, Yafeng Deng. *Beyond Gain: Measuring Skill Internalization for Agent Skill Retirement.* arXiv:2610.32322v1, 2026. [https://arxiv.org/abs/2610.32322](https://arxiv.org/abs/2610.32322) (code: EverMind-AI/SkillCorpus on GitHub)
- Xiangyi Li et al. *SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks.* arXiv:2602.12670v4, 2026. [https://arxiv.org/abs/2602.12670](https://arxiv.org/abs/2602.12670)
- Xihao Piao, Zifeng Wang, Zheng Chen. *Do Self-Evolving Skills Generalize to Held-Out Tasks?* arXiv:2609.39148v2, 2026. [https://arxiv.org/abs/2609.39148](https://arxiv.org/abs/2609.39148)
