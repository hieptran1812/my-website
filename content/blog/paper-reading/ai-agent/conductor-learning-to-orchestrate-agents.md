---
title: "The Conductor: a 7B Model Trained by RL to Boss Around Frontier LLMs"
publishDate: "2026-12-28"
date: "2026-12-28"
description: "A close reading of Sakana AI's RL Conductor: how a 7B agent orchestrator is trained, what its own tables support, and where the text and the numbers disagree."
tags: ["paper-reading", "agent", "ai-agent", "multi-agent", "orchestration", "reinforcement-learning", "grpo", "conductor", "llm-routing"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
image: ""
excerpt: "A 7B model learns to write subtasks, pick workers and decide who sees what. The idea is clean; several claims need a second look."
paper:
  title: "Learning to Orchestrate Agents in Natural Language with the Conductor"
  authors: "Stefan Nielsen, Edoardo Cetin, Peter Schwendeman, Qi Sun, Jinglue Xu, Yujin Tang (Sakana AI, University of Michigan, Institute of Science Tokyo)"
  venue: "ICLR 2026 (poster); arXiv v5 analyzed here"
  url: "https://arxiv.org/abs/2512.04388"
---

> [!tldr]
> - **Claim.** A 7B model trained with reinforcement learning (RL) can orchestrate larger language models and beat every one of them.
> - **Mechanism.** For each question it emits three lists: which worker runs each step, what that worker is told, and which earlier steps it may read. The only reward is whether the final answer is right.
> - **Headline.** On a cost-capped evaluation it averages 72.35 across four tasks, against 62.13 for the best multi-agent baseline.
> - **Surprise.** A trained 7B conductor beats Gemini 2.5 Pro used as conductor by 13.6 points on LiveCodeBench, and by about nothing on AIME25 and GPQA-Diamond.
> - **Caveats.** The choice of few-shot examples moves the LiveCodeBench score by about as much as the lead over the best single model, and a few statements in the text do not match the paper's own figures and tables.

## The problem: coordination is hand-written

Teams that combine several large language models (LLMs) usually write the combination by hand: a planner prompt, a coder prompt, a reviewer prompt and a fixed order between them. Learned alternatives mostly pick from a menu, such as which model answers or which predefined topology runs. The paper compares against four of these: MASRouter, Mixture-of-Agents (MoA), RouterDC and Smoothie.

The Conductor makes the whole plan an output of one model, written in natural language. Think of a general contractor who does no plumbing or wiring, but decides who is hired, writes each work order, and decides which earlier reports each tradesperson gets to read.

The pool has seven workers: Gemini 2.5 Pro, Claude Sonnet 4, GPT-5, DeepSeek-R1-Distill-Qwen-32B, gemma-3-27b-it, and Qwen3-32B with and without thinking.

![Figure 11 from Nielsen et al. (2026), CC BY 4.0: an illustrative workflow where one question in Chinese is translated, solved twice, then checked by a final model](/imgs/blogs/conductor-learning-to-orchestrate-agents-fig1.webp)

In the paper's schematic, a Chinese math question is solved twice along two language routes, and a final model reconciles them. It is a drawing, not a measured trace.

## Technique 1: a workflow is three lists

**The problem.** A plan has to be expressive enough to describe chains, parallel attempts and aggregation, yet simple enough for a small model to produce and a parser to read.

**The mechanism.** After its chain of thought, the Conductor prints three Python lists of equal length. A workflow with $T \le 5$ steps is

$$
W = \big[(m_t,\; s_t,\; A_t)\big]_{t=1}^{T}
$$

where $m_t$ is the integer id of the worker at step $t$, $s_t$ is the natural-language subtask, and $A_t$ is the access list, either empty or `"all"`. The steps run in order. Writing $\pi_m$ for worker $m$ and $y_t$ for its response:

$$
y_t = \pi_{m_t}\big(C_t,\; s_t\big), \qquad C_t = \{(s_j, y_j) : j \in A_t\}
$$

Here $C_t$ is the context, passed to the worker as earlier turns of a chat. The last response $y_T$ is the system's answer. No extra merging logic exists; if merging is needed, the Conductor has to schedule a step that does it.

One detail is left open. The system prompt printed in the appendix says the first worker receives the user question and later workers receive the history named in their access list. Yet the examples include independent second attempts with an empty list that are told to "understand the question". The natural reading is that every worker also sees the question, but I could not confirm it from the text.

**A worked example.** One of the few-shot examples shown to the model uses `model_id = [6, 5, 3, 2]` with `access_list = [[], [], ["all"], ["all"]]` for a limit problem. Two workers attempt it independently, a third checks both, and a fourth writes the final answer.

![Visibility grid for a four-step workflow: steps one and two read nothing, step three reads two earlier steps, step four reads three](/imgs/blogs/conductor-learning-to-orchestrate-agents-1.webp)

The grid shows why two symbols are enough for many shapes. Empty lists at the start give parallel, uncorrelated attempts. `"all"` later gives aggregation or a sequential chain. Workers are presented to the Conductor only as "Model 0", "Model 1" and so on, so it cannot lean on what it already believes about famous model names.

A finer scheme that names specific positions, such as `[0, 2, 3]`, was learnable but gave no real gain, so the authors kept the binary one.

**When it breaks.** The plan is fixed before any worker runs, so step 3 cannot be chosen based on what step 1 said. Recursion, described below, is the patch for that.

## Technique 2: GRPO with a three-level reward

**The problem.** Nobody has labels for good workflows. All that can be checked is the final answer.

**The intuition.** Ask the Conductor for many different plans for the same question, run them all, and make the plans that beat the group average more likely. That is Group Relative Policy Optimization (GRPO), introduced in the DeepSeekMath and R1 line of work.

**The mechanism.** For one question $q$, sample $G$ plans from the Conductor $\pi_\theta$, execute each against the workers, and score the results:

$$
r_i = \begin{cases}
0 & \text{the three lists cannot be parsed} \\
0.5 & \text{parsed, final answer wrong} \\
1 & \text{parsed, final answer correct}
\end{cases}
$$

Each reward is then standardized within its group:

$$
A_i = \frac{r_i - \operatorname{mean}(r_1,\dots,r_G)}{\operatorname{std}(r_1,\dots,r_G)}
$$

$A_i$ is the advantage: how much better plan $i$ did than the other plans for the same question. The update maximizes a clipped objective of the usual form:

$$
J(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G} \min\big(\rho_i A_i,\; \operatorname{clip}(\rho_i,\,1-\epsilon,\,1+\epsilon)\,A_i\big)\right] - \beta\, D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})
$$

where $\rho_i$ is the probability of completion $i$ under the current policy divided by its probability under the sampling policy, $\epsilon$ bounds how far one step can move, and $D_{\mathrm{KL}}$ penalizes drift from a reference model with weight $\beta$. A notation warning: the paper's Equation 1 writes $r_i$ inside the min and clip, reusing the reward symbol where the standard form has this probability ratio. The paper sets $\beta = 0$.

**A worked example.** Take $G = 64$, the paper's group size, with invented outcomes: 40 correct, 20 wrong but parsable, 4 unparsable. The mean reward is $(40 + 10)/64 \approx 0.781$ and the population standard deviation is about $0.305$.

![Signed bars: correct rollouts get advantage plus 0.72, wrong ones minus 0.92, unparsable ones minus 2.56](/imgs/blogs/conductor-learning-to-orchestrate-agents-2.webp)

A correct plan gets $+0.72$, a wrong but well-formed one gets $-0.92$, and a malformed one gets $-2.56$. The format failure is pushed down far harder than an honest miss. Once every plan parses, rewards of 0.5 and 1 standardize to the same advantages as 0 and 1, so the 0.5 matters only relative to broken output. A question where all 64 plans score the same has zero standard deviation and teaches nothing; the paper does not say how it handles the division.

**The recipe.** The base model is Qwen2.5-7B with completions capped at 1024 tokens. Training runs 200 iterations, each with 4 questions and 64 rollouts per question, using AdamW at a learning rate of $10^{-6}$, on two H100 GPUs. That is $200 \times 256 = 51{,}200$ workflow rollouts and 800 question draws, fewer than the 960 problems in the training set. The expensive part is the workers: at roughly three calls per workflow, my estimate is on the order of 150,000 worker calls, and the paper reports no training API bill.

![Figure 3 from Nielsen et al. (2026), CC BY 4.0: training accuracy rises past three frontier models, with early and late subtask examples](/imgs/blogs/conductor-learning-to-orchestrate-agents-fig2.webp)

The curve is measured on training data, so it shows learning, not generalization. Early subtasks are reasonable; later ones add verification and ask workers to show their reasoning.

## Technique 3: what the few-shot examples are doing

The Conductor's prompt carries four example workflows, taken from its own early training runs, so that a fresh 7B model produces parsable output at all. Removing them drops LiveCodeBench from 64.29 to 54.86.

The odd part is which examples work best. Examples from unrelated tasks (medical yes/no questions, a math set and the Countdown number game) beat examples from the four training tasks:

| Few-shot examples | MATH500 | MMLU | RLPR | LiveCodeBench |
|---|---|---|---|---|
| From the training tasks | 88.20 | 92.31 | 42.60 | 58.32 |
| Mixed | 88.70 | 92.62 | 42.60 | 61.43 |
| Out of distribution (used) | 89.33 | 93.14 | 42.63 | 64.29 |

The authors suggest that unrelated examples cannot be copied lazily, so the model has to explore. That is a hypothesis with no direct test. The size of the effect matters more: the LiveCodeBench spread is 5.97 points, and the Conductor's lead over the best single model on that task is 5.93. With in-distribution examples it scores 58.32, level with GPT-5 given five times the context (58.36). The paper does not describe a validation split used to choose between these settings.

## Technique 4: two cheap extensions

**Random worker pools.** To let users restrict the pool, the trained Conductor is fine-tuned while each question sees a random subset of $k$ of the $n$ workers.

![Figure 6 from Nielsen et al. (2026), CC BY 4.0: LiveCodeBench accuracy with closed-only and open-only worker pools, before and after fine-tuning](/imgs/blogs/conductor-learning-to-orchestrate-agents-fig4.webp)

This is the most instructive chart in the paper. Restricted to open models without the fine-tune, the base Conductor scores roughly 10 on LiveCodeBench, far below either Qwen3 variant alone at a little over 30 (values read from the bars). It had learned a policy about particular workers, not a general skill of using whatever it is given. After fine-tuning it reaches about 40. The text says this beats Claude Sonnet 4 by almost 10%; the bars show Claude in the mid 30s, a gap of about five or six points.

**Recursion.** The Conductor may select itself. It then sees the previous final response and either returns three empty lists (accept) or a new workflow. This takes 20 extra iterations on 350 training problems, with rewards from the first round scaled by 0.25, and inference uses less than twice the original number of agent calls.

| Cost-capped, unseen tasks | AIME25 | BigCodeBench | GPQA-Diamond |
|---|---|---|---|
| Conductor | 66.67 | 37.8 | 81.31 |
| Conductor, recursive | 66.67 | 40.0 | 82.32 |

With 148 BigCodeBench problems, the 2.2 point gain is about three problems. With 198 GPQA problems, the 1.01 point gain is two. AIME does not move. The direction is encouraging, but I would not yet call it a new scaling axis.

## Results

There are two evaluation settings and it is easy to mix them up.

**Cost-capped (the controlled one).** Workers are limited to 4096 output tokens and minimum reasoning, which is also how the Conductor was trained. Plus-minus values are standard errors.

| Method | MATH500 | MMLU | RLPR | LiveCodeBench | Avg |
|---|---|---|---|---|---|
| Best single per task, any setting | 86.40 | 91.79 | 39.57 | 58.36 | 69.03 |
| MoA (best baseline) | 83.10 | 88.46 | 38.37 | 38.57 | 62.13 |
| MASRouter | 80.60 | 86.28 | 32.80 | 27.86 | 56.89 |
| Conductor | 89.33 ± 0.58 | 93.14 ± 0.36 | 42.63 ± 0.65 | 64.29 ± 2.01 | 72.35 |

The first row is my construction: the best single-worker entry per task across 4K, 20K and five-round self-reflection rows. Even against that oracle the Conductor is ahead by 1.35 to 5.93 points, or 3.32 on average. That is the result I trust most. The gap to the multi-agent baselines is much larger, partly because several of them do worse than a single good model. MATH500 here has only 100 test problems.

**Unconstrained.** Each baseline gets maximum budgets, and the reported number is the best from the authors' reruns or public leaderboards. The Conductor averages 77.27 over seven tasks against 74.78 for GPT-5, and against 75.82 for the best model per task. So the margin over an oracle model picker is 1.45 points. The AIME25 gain over GPT-5 is 2.5 points on a 30-question exam, less than one question.

Table 2 has a small arithmetic slip: it prints GPT-5's average as 51.73, but its three scores average 51.07, which is what Table 8 shows.

### Cost

The text says that every baseline except RouterDC has strictly higher inference cost than the Conductor. That holds for the number of calls, but the appendix's Table 6 disagrees on money:

| Method | Avg score | Tokens per sample | Cost per sample (USD) |
|---|---|---|---|
| RouterDC | 52.41 | 840 | 0.00561 |
| MASRouter | 56.89 | 4970 | 0.01345 |
| Conductor | 72.35 | 1820 | 0.02384 |
| MoA | 62.13 | 11203 | 0.04855 |

The Conductor costs about 1.8 times as much per sample as MASRouter while using 37% as many tokens, presumably because its tokens go to pricier models. It is still a good trade for 15 extra points, but it is not "cheaper than MASRouter".

## Where the gain comes from

Three ablations take the system apart.

**Is a trained conductor needed?** Table 11 replaces it with GPT-5 or Gemini 2.5 Pro running the same prompt, restricted to the three frontier workers because they misused the open ones.

![Paired bars: the trained conductor leads Gemini as conductor widely on LiveCodeBench, slightly on BigCodeBench, and not at all on AIME25 or GPQA](/imgs/blogs/conductor-learning-to-orchestrate-agents-3.webp)

On AIME25 the two tie at 93.3, and on GPQA-Diamond the untrained Gemini conductor is ahead, 87.62 against 87.50. Almost the whole average gap comes from LiveCodeBench (13.64 points), plus 2.73 on BigCodeBench. That fits the authors' explanation: a frontier model guesses wrongly about which peer codes well, and only reward feedback corrects the guess.

**Are custom subtasks needed?** Here every selected worker is told only "Solve the user question", and the Conductor is retrained to choose models and topology.

![Points lost without custom subtasks on each task beside the standard error: only LiveCodeBench clearly stands out](/imgs/blogs/conductor-learning-to-orchestrate-agents-4.webp)

LiveCodeBench loses 5.67 points against a standard error of 2.01. The other three lose 0.39 to 0.83, each between one and one and a half standard errors. "Prompt engineering matters" is well supported for competitive coding and weakly elsewhere.

**Is worker choice needed?** Forcing every step onto GPT-5 gives 69.81 across AIME, BigCodeBench and GPQA, between plain GPT-5 (68.62) and the full Conductor (72.89). Roughly a quarter of the gain over GPT-5 survives without model choice; the rest needs a mixed pool.

### Adaptivity, and what the traces show

![Figure 8 from Nielsen et al. (2026), CC BY 4.0: distribution of workflow length over training for LiveCodeBench and MMLU](/imgs/blogs/conductor-learning-to-orchestrate-agents-fig3.webp)

By iteration 200, MMLU questions get mostly two steps and LiveCodeBench mostly three, with no penalty on length. So harder tasks do receive more calls. The text also says LiveCodeBench subtasks become increasingly granular over training. The chart shows the opposite trend in step count: four and five step plans are roughly 40% of the total at iteration 25 and about 10% at iteration 200.

The appendix traces deserve a read too. In Figure 21 the question asks whether the letters a and b appear next to each other, while the printed subtasks ask workers to count ways of transforming one string into another in $k$ operations. In Figure 24 the question is about moving marbles, and the subtasks ask for a function summing maximum element frequencies. These may be typesetting mix-ups. If they are real outputs, strong final answers would mean the workers ignore bad instructions, which would cut against the prompt engineering story. The paper does not say.

## What I would take, and what I would not

**Strong.** The action space is small and readable, every plan can be inspected, and the controlled comparison beats even a per-task oracle over single workers.

**Weak.** The headline "state of the art" rows compare against numbers gathered with differing setups. There is no error bar on the unconstrained table. The policy is tied to its pool, as the open-only result shows, and frontier pools change every few months. Latency is not reported, and steps run sequentially even when their access lists would allow parallel execution. If you want a broader view of when extra agents help at all, see [the scaling agent systems study](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems) and [debate versus majority voting](/blog/paper-reading/ai-agent/debate-or-vote-multi-agent-debate-vs-majority-voting).

**Missing ablation.** A plain learned or oracle router over the same seven workers with the same few-shot budget, plus best-of-three sampling with a trained selector, scored on cost per correct answer. Without it, the value of topology is hard to separate from the value of spending about three calls.

**What would change my mind** toward calling this a general orchestration skill: a held-out worker model the Conductor never trained with, described only by metadata, used well without fine-tuning. What would change it the other way: the LiveCodeBench lead disappearing when few-shot examples are chosen on a validation split.

**If you build this.** Start with a frontier model as conductor, and train your own only where its guesses about worker strengths are wrong. Read the plans, since a right answer can hide a broken instruction.

## References

- Nielsen, Cetin, Schwendeman, Sun, Xu, Tang. *Learning to Orchestrate Agents in Natural Language with the Conductor.* ICLR 2026. [arXiv:2512.04388](https://arxiv.org/abs/2512.04388), [ICLR poster page](https://iclr.cc/virtual/2026/poster/10009267).
- Related: [multi-agent collaboration via evolving orchestration](/blog/paper-reading/ai-agent/multi-agent-collaboration-via-evolving-orchestration), an earlier RL approach to choosing which agent acts next.
- Related: [towards a science of scaling agent systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems).
- Related: [why do multi-agent LLM systems fail](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast).
