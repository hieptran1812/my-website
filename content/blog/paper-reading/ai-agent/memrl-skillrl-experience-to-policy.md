---
title: "MemRL and SkillRL: Two Ways to Turn Agent Experience Into Policy"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "One method learns which memories to retrieve and never touches the weights; the other distills skills and trains the weights with them. What each does, and what their tables actually support."
tags: ["paper-reading", "agent", "ai-agent", "agent-memory", "reinforcement-learning", "memrl", "skillrl", "agent-skills", "self-improving-agents", "large-language-model"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "MemRL: Self-Evolving Agents via Runtime Reinforcement Learning on Episodic Memory; SkillRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning"
  authors: "Shengtao Zhang, Jiaqian Wang et al. (MemRL); Peng Xia, Jianwen Chen, Hanyang Wang et al. (SkillRL)"
  venue: "MemRL: arXiv:2601.03192v2 preprint, not peer reviewed. SkillRL: NeurIPS 2026 poster; arXiv:2602.08234v2"
  url: "https://arxiv.org/abs/2601.03192"
---

> [!tldr]
> - **Shared idea.** An agent's past attempts should change what it does next, under a reinforcement signal, not just sit in a store and be matched by similarity.
> - **MemRL** (preprint, not peer reviewed) freezes the model and learns one number per memory, a utility $Q$, that re-ranks retrieval. It reports a 3.8 point average gain in cumulative success over the strongest memory baseline.
> - **SkillRL** (NeurIPS 2026 poster) has a teacher model distill trajectories into short skills, then trains a 7B policy with those skills in context. It reports 89.9% on ALFWorld.
> - **Most surprising number.** When the 7B model writes its own skills instead of OpenAI o3, SkillRL scores 42.5% on ALFWorld, far under the 77.6% quoted for plain GRPO with no skills.
> - **Where to be careful.** Neither paper reports variance. MemRL's headline setting repeats the same tasks for 10 epochs. SkillRL's baselines include numbers copied from other work.

## The problem: experience that does not change behavior

An agent finishes a task. It either worked or it did not. The simplest way to reuse that outcome is to store the trajectory (the sequence of observations and actions) and, when a similar task arrives, paste it into the prompt. This is retrieval-augmented generation applied to the agent's own history.

It has two weaknesses, and both papers name them. First, "similar" is not the same as "useful": a memory can share most of its words with the current task and still lead the agent down a failing path. Second, raw trajectories are long and noisy. Distilling each run into notes, as in [ReasoningBank](/blog/paper-reading/ai-agent/reasoningbank-reasoning-memory), does not by itself say which note deserves trust.

The two papers put a reinforcement signal in different places. MemRL keeps the model fixed and learns a value for each stored memory. SkillRL compresses experience into a skill library and then updates the model's weights while the library is in the prompt. The word "policy" therefore means two different objects here: a *retrieval* policy in the first case, a *language model* policy in the second.

![Two lanes after experience: in MemRL the weight grid stays identical while the Q number on each memory row changes; in SkillRL the weight cells change after training and the skill library grows from 55 to 100 skills](/imgs/blogs/memrl-skillrl-experience-to-policy-4.webp)

## MemRL: learn which memory to trust

### The structure

MemRL stores each experience as a triplet

$$
\mathcal{M} = \{(z_i, e_i, Q_i)\}_{i=1}^{|\mathcal{M}|}
$$

where $z_i$ is the **intent** (in practice, the embedding of the task query), $e_i$ is the **experience** (a solution trace or an LLM summary of it), and $Q_i$ is a scalar **utility**, an estimate of how much reward you expect if you reuse $e_i$ on an intent like $z_i$. New items start at $Q=0$.

![Figure 3 of the MemRL paper: a query passes through two-phase retrieval to a frozen LLM, the environment returns a reward, and the reward updates the utility of intent-experience-utility records](/imgs/blogs/memrl-skillrl-experience-to-policy-fig1.webp)

*Figure 3 from Zhang et al. (2026), MemRL.*

### Two-phase retrieval

Think of hiring a contractor. You first shortlist the people who do your kind of job, then pick among them by track record. MemRL does the same.

Phase A recalls candidates by cosine similarity, keeping only those above a threshold $\delta$:

$$
C(s) = \text{TopK}_{k_1}\big(\{\, i \mid \text{sim}(\text{Emb}(s), \text{Emb}(z_i)) > \delta \,\}\big)
$$

If nothing clears the bar, the frozen model answers alone. Phase B picks the top $k_2$ of those by a blend of the two signals:

$$
\text{score}(s, z_i, e_i) = (1-\lambda)\cdot \widehat{\text{sim}}(\text{Emb}(s), \text{Emb}(z_i)) + \lambda \cdot \hat{Q}_i
$$

The hat means z-score normalization inside the candidate pool (subtract the pool mean, divide by the pool standard deviation), so that a similarity spread of 0.1 and a utility spread of 0.9 get comparable weight. The paper uses $\lambda = 0.5$, with $(k_1, k_2)$ equal to (10, 5) on the coding and OS/database benchmarks and (5, 3) on ALFWorld and Humanity's Last Exam (HLE). The threshold $\delta$ is set per benchmark at the top 20% quantile of pairwise task similarity, ranging from 0.25 to 0.62.

Here is a small case with numbers I made up, not taken from the paper. Four candidates have similarities 0.86, 0.82, 0.79, 0.71 and utilities 0.10, 0.70, 0.55, −0.20. After z-scoring and equal weighting the scores are 0.33, 0.80, 0.32 and −1.45. With $k_2=1$ the second memory wins although it is not the most similar.

![Worked retrieval example: four candidate memories with similarity, learned Q and combined score; the second memory has the highest score 0.80 and is selected, then its Q moves to 0.79 on reward 1 or 0.49 on reward 0](/imgs/blogs/memrl-skillrl-experience-to-policy-3.webp)

### The update

After the agent acts, the environment returns a reward $r$ and every memory that was actually injected into the context is updated:

$$
Q_{\text{new}} \leftarrow Q_{\text{old}} + \alpha\,(r - Q_{\text{old}})
$$

with learning rate $\alpha = 0.3$. This is an exponential moving average of past rewards. In the example, $Q = 0.70$ becomes $0.79$ on success and $0.49$ on failure. The paper presents it as the one-step special case of temporal-difference learning, with no bootstrapped next state. The run is then summarized by an LLM and written back as a new triplet, so the bank grows.

All injected memories receive the same reward, whether or not the model used them. The authors list this credit-assignment problem among their limitations.

### What the theory says, and what it assumes

The appendix proves that, if the model is frozen, the task distribution is stationary and a given (task, memory) pair is updated infinitely often, then $\mathbb{E}[Q_t]$ converges to the mean reward $\beta(s,m)$, the error in expectation shrinks as $(1-\alpha)^t$, and $\limsup \text{Var}(Q_t) \le \frac{\alpha}{2-\alpha}\,\text{Var}(r_t \mid s,m)$. For $\alpha = 0.3$ that factor is about 0.18.

This is the standard analysis of a constant step-size average, and the premises are generous for a 10-epoch run. After three updates, $(0.7)^3 = 34\%$ of the initial bias from $Q=0$ is still there in expectation, and many memories in a growing bank will have few updates. The main text's further claim that the whole loop, retrieval included, converges is best read as motivation, not a finite-run guarantee.

## MemRL results

The headline table reports last-epoch success rate and cumulative success rate (CSR, the share of tasks solved at least once across 10 epochs), using a different backbone per benchmark.

| Method (CSR) | BigCodeBench (GPT-4o) | OS (GPT-4o-mini) | DB (GPT-4o-mini) | ALFWorld (GPT-5-mini) | HLE (Gemini-3-pro) | Mean |
|---|---|---|---|---|---|---|
| Pass@10 | 0.577 | 0.756 | 0.928 | 0.928 | 0.524 | 0.743 |
| MemP | 0.602 | 0.742 | 0.966 | 0.919 | 0.570 | 0.760 |
| MemRL | 0.627 | 0.804 | 0.972 | 0.981 | 0.606 | 0.798 |

MemP is a procedural-memory baseline and Pass@10 is ten independent attempts with no memory. The mean gain over MemP is 3.8 points, concentrated in OS and ALFWorld (6.2 each). On a transfer setting, where the memory is frozen and tested on held-out tasks, the gain over MemP is 2.8 points on average (HLE is not in that table).

Three things in the paper deserve a slower read.

**The runtime setting repeats tasks.** The agent sees the same task set for 10 epochs, gets the reward each time, and stores what happened. The appendix says the HLE gain (0.357 with no memory to 0.570 last-epoch) comes from "runtime memorization", because HLE questions are distinct and the agent is memorizing solutions to the same questions through repeated exposure. That is a legitimate setting, but it is not evidence of learning that carries to new questions, and HLE has no transfer evaluation.

**Cross-task retrieval carries the gap over MemP.** The paper's ablation restricts memory to feedback from the same task only, which it describes as conceptually equivalent to Reflexion. That variant averages 0.761 CSR, level with MemP's 0.760, against 0.798 for full MemRL. On HLE the single-task variant scores 0.610 against 0.606 for MemRL. So the advantage over MemP comes from borrowing across tasks, and it is absent where tasks are unlike each other.

**The critic correlation is over bins.** The paper reports Pearson $r = 0.861$ between $Q$ and downstream success. The figure shows eight $Q$ ranges with success rising from 21.5% to 88.1%. Correlating the eight bar labels against bin midpoints gives 0.860, so the reported number appears to describe eight averages, not individual memories. Also, $Q$ is computed from past successes on related tasks, so some correlation is expected by construction.

## SkillRL: compress experience, then train with it

### Skill distillation and the SkillBank

SkillRL first lets a base agent (Qwen2.5-7B-Instruct) collect trajectories, keeping both successes and failures. A stronger **teacher model** (OpenAI o3) turns successes into strategic patterns and failures into lessons: where it failed, what the flawed reasoning was, what should have been done, and the general principle. The result is a two-level library, the **SkillBank**: general skills that are always in the prompt, and task-specific skills retrieved by embedding similarity,

$$
S_{ret} = \text{TopK}\big(\{\, s \in S_k \mid \text{sim}(e_d, e_s) > \delta \,\},\ K\big)
$$

where $e_d$ is the task description embedding, $e_s$ the skill embedding, $S_k$ the skills for task category $k$, and $K = 6$. Each skill is a name, a principle, and a "when to apply" condition. One ALFWorld example from the appendix is "Destination First Policy": after picking up a goal object, navigate directly to the target receptacle and place it.

![Figure 2 of the SkillRL paper: base-model trajectories become success patterns and failure lessons, then a skill bank with general and task-specific skills, a cold-start fine-tuned model, and reinforcement learning that updates the bank](/imgs/blogs/memrl-skillrl-experience-to-policy-fig2.webp)

*Figure 2 from Xia et al. (2026), SkillRL.*

### Cold start, then GRPO

A raw 7B model does not know how to use a skill block, so the teacher generates skill-following trajectories (7,500 for ALFWorld, 2,400 for WebShop) and the model is fine-tuned on them with ordinary cross-entropy. Then comes GRPO (group relative policy optimization), which needs no separate critic network: sample $G = 8$ full trajectories per task, give each a binary reward, and compare them with each other:

$$
A_i = \frac{R_i - \text{mean}(\{R_j\}_{j=1}^{G})}{\text{std}(\{R_j\}_{j=1}^{G})}
$$

Suppose 2 of 8 rollouts succeed. The mean is 0.25 and the population standard deviation is 0.433, so each success gets $A = +1.73$ and each failure $A = -0.58$. If all 8 fail, every reward equals the mean and there is nothing to learn from that task. That is why sparse reward hurts, and why a prior that lifts some rollouts over the line can matter. A KL penalty keeps the policy near the fine-tuned starting point.

### Recursive skill evolution

Every validation interval, categories whose success rate falls below 0.4 send their failed trajectories back to the teacher, which proposes new skills or refinements, at most 3 per evolution. The library in the paper's run grows from 55 skills (12 general, 43 task-specific) to 100 (20 and 80) by step 150. The policy's weights and the library change together, which is what the authors mean by co-evolution.

Note the dependency: the evolution trigger reads validation failures, and one training curve is plotted on the ALFWorld validation set. I did not find a statement in the paper that the headline tables use a split disjoint from the one that feeds new skills.

## SkillRL results

| Method | ALFWorld success | WebShop success | Search QA mean |
|---|---|---|---|
| GRPO (quoted) | 77.6 | 66.1 | not listed |
| Best memory + RL baseline | 62.5 (SimpleMem+GRPO) | 46.9 (SimpleMem+GRPO) | 43.1 (EvolveR) |
| SkillRL | 89.9 | 72.7 | 47.1 |

The base model is Qwen2.5-7B, and the search policy is trained on NQ and HotpotQA and tested on seven QA sets. The text and tables do not always line up.

- The abstract says SkillRL outperforms strong baselines "over 15.3%". Against GRPO the gaps are 12.3 points on ALFWorld and 6.6 on WebShop; against the next memory-plus-RL row they are 27.4 and 25.8; on search QA the gap to EvolveR is 4.0. The only 15.3 I can derive is the gain on the Heat subtask over GRPO (90.0 against 74.7).
- The seven SkillRL search scores in Table 2 average 47.5, not the 47.1 shown. The same calculation reproduces EvolveR's 43.1.
- SkillRL is not ahead on every search column: EvolveR is higher on TriviaQA and 2Wiki, StepSearch on MuSiQue, ZeroSearch on PopQA. The large margin is Bamboogle (73.8 against 54.4).
- The text says removing cold-start fine-tuning costs 20% and replacing the skill library with raw trajectories costs up to 25%. The ablation table shows drops of 24.7 and 28.2 points on ALFWorld.
- The text compares with PPO, but no PPO row appears in the table.

The rows marked with an asterisk, including GRPO and RLOO, are replicated from another paper, the group-in-group policy optimization work. The authors argue the 12.3 point gap over GRPO is "directly attributable" to skills because GRPO is the base optimizer. A number run in a different codebase cannot support that wording, since it also differs in whatever else changed, including the o3-written fine-tuning data.

## What the teacher contributes

The most useful table in SkillRL is in the appendix. It separates the method from the teacher.

![Bar chart of SkillRL ALFWorld success by who writes the skills: Qwen2.5-7B base 14.8, own skills 42.5, o3 skills 89.9, with a dashed GRPO line at 77.6; Kimi-K2.5 base 71.2, own skills 88.5, o3 skills 91.4](/imgs/blogs/memrl-skillrl-experience-to-policy-5.webp)

With Qwen2.5-7B distilling its own skills, SkillRL reaches 42.5 on ALFWorld, 19.6 on WebShop and 35.7 on search QA. All three are far below the o3 version, and the first two are far below the quoted GRPO results. The authors call this a capability threshold and add a much larger model, Kimi-K2.5, which improves itself from 71.2 to 88.5 on ALFWorld with its own skills and to 91.4 with o3.

The reading I would defend: for a 7B policy, the gain over plain RL depends on a frontier teacher writing both the skills and the warm-start data. The distillation *pipeline* works with self-written skills only when the model is already strong.

The ablations point the same way. Without the skill library, ALFWorld drops to 61.7; without cold-start fine-tuning, to 65.2. Both are below the quoted GRPO's 77.6, so these ablated systems are not "GRPO plus a little less": something else in the setup differs. Dynamic evolution is worth 5.5 points on ALFWorld (84.4 to 89.9) and 2.4 on WebShop (70.3 to 72.7), with no error bars.

The abstract's "significantly reduce the token footprint" rests on a prompt averaging under 1,300 tokens against about 1,450 for raw memory, around 10%. The separate 10 to 20 times figure describes compression of one trajectory into skills.

## The two papers measure "MemRL" very differently

SkillRL lists MemRL as a baseline and reports 21.4 on ALFWorld, concluding that a memory-only method "fails to adapt to complex environments". MemRL's own paper reports 98.1 cumulative.

![Bar chart of four ALFWorld numbers labelled MemRL: 98.1 cumulative and 94.9 last epoch with GPT-5-mini, 68.0 cumulative with GPT-4o-mini, and 21.4 in the SkillRL paper with backbone and protocol not stated](/imgs/blogs/memrl-skillrl-experience-to-policy-6.webp)

These are not the same experiment. MemRL used GPT-5-mini (98.1 cumulative, 94.9 last epoch) and, in its appendix, GPT-4o-mini (68.0 and 44.0), over 10 epochs. SkillRL does not say which backbone, memory budget or protocol its MemRL row used. The same paper's no-memory baseline on ALFWorld is 27.8 with GPT-4o-mini and 77.7 with GPT-5-mini, so the backbone alone plausibly explains a large part of the difference. Neither number settles how a frozen-weights method compares with a trained one on equal terms.

## Critique

**What is strong.** MemRL's update is a few lines of code, needs no training run, and reports similar token use to MemP (about 32K tokens per HLE question over 10 epochs, per the appendix). Its ablations of $\lambda$ and retrieval size show a sensible interior optimum. SkillRL's skills are readable text you can audit, and its teacher ablation is an unusually frank test of its own dependency.

**What is weak.** Neither paper reports error bars or variation across repeated runs; SkillRL's own checklist answers "No" to the statistical-significance question. Gaps of 2 to 6 points are within what reruns of agent benchmarks can move. MemRL's runtime numbers depend on repeated exposure with verified rewards, which a deployed agent rarely has. SkillRL mixes quoted and rerun baselines.

**What is missing.** A head-to-head on one backbone with one budget: MemRL's memory, SkillRL's skills without weight updates, GRPO with o3 fine-tuning data but no skills, and SkillRL. The third arm isolates how much of the gain is the teacher's demonstrations rather than the skill mechanism.

**What would change my mind.** If GRPO warm-started on equally good o3 trajectories, with no skill block in the prompt, still trailed SkillRL by 10 points on ALFWorld across several seeds, I would accept that the skill library itself does the work. For MemRL, a gain over MemP on a stream of never-repeated tasks, with noisy feedback, would do it.

## When to use which

- **No training budget, recurring tasks with checkable outcomes:** a $Q$ value per memory is cheap to add to an existing retrieval layer. Keep the similarity gate.
- **A small trainable model and a strong teacher:** distilled skills look promising, but test them against a teacher-data baseline with no skills.
- **Noisy or absent feedback:** neither design is tested there, and stored content can drift wrong, as in [useful memories become faulty under consolidation](/blog/paper-reading/ai-agent/useful-memories-become-faulty-under-llm-consolidation).
- **A growing skill library** needs retirement rules; see [which skills to keep or retire](/blog/paper-reading/ai-agent/agent-skill-libraries-keep-retire-trust).

## References

- Zhang, Wang, Zhou et al. [MemRL: Self-Evolving Agents via Runtime Reinforcement Learning on Episodic Memory](https://arxiv.org/abs/2601.03192). arXiv:2601.03192v2, preprint. Code: [MemTensor/MemRL](https://github.com/MemTensor/MemRL).
- Xia, Chen, Wang et al. [SkillRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning](https://arxiv.org/abs/2602.08234). NeurIPS 2026 poster. Code: [aiming-lab/SkillRL](https://github.com/aiming-lab/SkillRL).
- Related: [ReasoningBank](/blog/paper-reading/ai-agent/reasoningbank-reasoning-memory), [agent skill libraries](/blog/paper-reading/ai-agent/agent-skill-libraries-keep-retire-trust), [matched-budget self-improvement claims](/blog/paper-reading/ai-agent/self-improvement-claims-matched-budget).
