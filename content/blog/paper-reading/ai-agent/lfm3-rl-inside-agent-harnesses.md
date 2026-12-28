---
title: "LFM3: Running RL Inside Real Agent Harnesses With a 1.7B Model"
date: "2026-12-28"
description: "How Liquid AI trains LFM3-1.7B inside OpenClaw, Hermes Agent and Pi: keeping tokens honest, not punishing the policy for broken sandboxes, and loading tool schemas only when asked."
tags: ["paper-reading", "agent", "reinforcement-learning", "agent-harness", "tool-calling", "grpo", "lfm3", "rl-infrastructure", "small-language-models"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "LFM3 Technical Report"
  authors: "Liquid AI"
  venue: "arXiv 2612.00514, technical report (not peer reviewed)"
  url: "https://arxiv.org/abs/2612.00514"
---

> [!tldr]
> - **What it claims.** A 1.73B-parameter model, LFM3-1.7B, averages 49.37 over 29 scores, above Qwen3.5-9B at 47.24, with its lead coming from agents, tool use and instruction following.
> - **The agent recipe.** A final RL stage runs the model inside existing agent harnesses, by intercepting their chat API calls, with episode-level outcome rewards.
> - **The transferable detail.** An episode that dies because a sandbox, tool server, harness or judge broke gets an *advantage* of zero, not a *reward* of zero.
> - **Surprise.** In the agentic stage, the share of AA-Omniscience questions answered wrongly falls from about 31% to about 7% (my derivation from the reported numbers), while correct answers also fall.
> - **Where it fails.** Agentic coding stays weak, and there is no ablation for the infrastructure choices or for deferred tool loading.
> - **Status.** This is a vendor technical report. It is not peer reviewed, and all scores in its main table were measured by Liquid AI.

An agent benchmark score is produced by a model *and* a harness: the program that writes the prompt, lists tools, executes calls and trims history. Train in a clean synthetic format, deploy in a real harness, and the model meets a different dialect.

The [LFM3 Technical Report](https://arxiv.org/abs/2612.00514) covers a family of 2B-class multimodal models. I read only the agent parts: RL inside real harnesses, infrastructure failures, and tools loaded on demand.

## Where agentic RL sits

LFM3-1.7B-Base is pre-trained on about 22T tokens, with a curated mid-training phase that includes agentic traces and tool calls. Post-training then has four stages.

![Figure 10 from the LFM3 report (Liquid AI, 2026): base model, SFT, mixed RL, multi-domain on-policy distillation and agentic RL, with six teachers feeding the distillation step](/imgs/blogs/lfm3-rl-inside-agent-harnesses-fig1.webp)

SFT comes first, and much of its agentic data is recorded inside OpenClaw, Hermes Agent, Pi, OpenCode and OpenHands. Mixed RL follows on single-turn tasks with verifiers. Multi-domain on-policy distillation (MOPD) then distills six specialist RL teachers into one student. Agentic RL comes last.

So agentic RL is a finishing stage on a model that has already seen harness traces in SFT. The mixture is 20,000 tasks from six sources (productivity and skill use, information retrieval, multi-step problem solving, professional knowledge work, business workflows). Each environment computes its own score, using an LLM judge when a rubric is provided. Each step uses 320 prompts with 8 rollouts each, an episode is capped at 50 turns, and the released checkpoint is the one at the end of the first epoch.

The context budget is a 32K-token prompt plus a 96K-token response, which fills the 131,072-token training context (32,768 + 98,304).

## Plugging a harness into the trainer

**The problem.** RL frameworks usually want to own the loop: they call the model, step the environment and record tokens. A real harness already owns its loop, and porting it into the trainer means you no longer train on the harness people run.

**The trick.** A harness reaches the model only through chat API calls. So the infrastructure (built on verl and SGLang) intercepts those calls and sends them to the training job's inference engines. The harness thinks it is talking to an ordinary model server. According to the report, adding an environment, even a multi-turn one with its own harness, only adds training data and changes neither the harness nor the trainer, and any harness with a standard chat API can be used.

When several harnesses can run a task, each rollout picks one at random. The stated reason is that training should not favor one harness's prompts, tool schemas or history handling. It is domain randomization over the wrapper around the task.

The objective is the same GRPO-style one used in every RL stage. For a prompt $x$, sample a group of $G$ responses (here $G = 8$ whole episodes) with rewards $r_i$. Each gets an advantage:

$$
\hat A_i = \frac{r_i - \mathrm{mean}_j\, r_j}{s}
$$

where $s$ is the group's reward standard deviation in agentic RL (it is fixed at 1 in mixed RL). The advantage asks one question: did this attempt do better than its siblings on the same task? The policy is then updated by maximizing

$$
J(\theta) = \mathbb{E}\Big[\mathrm{Agg}_{i,t}\; w_{i,t}\,\ell_{i,t}(\theta) - \beta_{\mathrm{KL}}\,\kappa_{i,t}(\theta)\Big]
$$

$$
\ell_{i,t} = \min\Big(\rho_{i,t}\hat A_i,\; \mathrm{clip}(\rho_{i,t},\, 1-\epsilon_{\mathrm{low}},\, 1+\epsilon_{\mathrm{high}})\,\hat A_i\Big)
$$

Here $t$ indexes tokens of response $i$, $\rho_{i,t}$ is the probability of that token under the policy being trained divided by its probability under the copy taken at the start of the step, $w_{i,t}$ is an off-policy correction explained below, and $\kappa$ is a KL penalty toward the stage's starting checkpoint. In agentic RL, $\epsilon_{\mathrm{low}} = \epsilon_{\mathrm{high}} = 0.2$, a dual clip stops $\ell_{i,t}$ from falling below $3\hat A_i$ when the advantage is negative, and $\beta_{\mathrm{KL}} = 0$.

![Table 10 from the LFM3 report (Liquid AI, 2026): the settings of the RL objective in mixed RL and agentic RL side by side](/imgs/blogs/lfm3-rl-inside-agent-harnesses-fig2.webp)

The table is worth reading for what gets switched off: no KL penalty, no overlong penalty and no length bonus. The reward is the raw episode outcome, the group shrinks from 16 to 8 and the learning rate halves to $2 \times 10^{-6}$. $\mathrm{Agg}$ is "seq-mean", which averages within each response first, so a very long episode does not outweigh a short one.

## Token-in, token-out when the harness rewrites history

**The problem.** A policy gradient has to be computed on the tokens the policy actually sampled. A harness exchanges only text. It resends the whole conversation at every call, and what it sends back is often not what the model wrote. The report lists the ways: harnesses drop earlier reasoning, rewrite tool-call identifiers, or serialize tool arguments again, and the chat template itself removes reasoning from turns before the latest user message.

Tokenize that returned text again and you get a sequence the model never produced. The probability ratio $\rho_{i,t}$ is then computed on fiction.

**The mechanism.** Token sequences are kept on the rollout side.

- If a call only *appends* tool results or a user message, its prompt is the previous prompt, plus the sampled tokens, plus the newly rendered messages. No earlier token is tokenized again.
- Reasoning the harness dropped is restored before this check, so dropped reasoning alone does not break the chain.
- If history changed in any other way, it is rendered again and the episode continues as a **new sequence**.

![Token cells showing an append-only call reusing earlier token ids, and a rewritten history that starts a second training sequence sharing the same reward](/imgs/blogs/lfm3-rl-inside-agent-harnesses-1.webp)

A small illustration with made-up counts. Call 1 has a 900-token prompt and the model samples 120 tokens. The harness appends a 300-token tool result. The next prompt is $900 + 120 + 300 = 1320$ tokens, and only the 300 are new to the tokenizer. Now suppose the harness instead renames a tool-call identifier inside the old turn. The history is rendered afresh, and you now have two training sequences from one episode. Both receive the episode's reward.

This never needs the harness to cooperate. The report does not say how often history gets rewritten, or how split sequences are weighted under seq-mean averaging. If each fragment counts as one "response", heavily rewritten episodes would get more weight.

## Infrastructure failures: zero advantage, not zero reward

**The problem.** Agentic RL ran up to 2,560 episodes in parallel and about 150,000 in total, in sandboxes on an elastic CPU cloud separate from the GPU cluster. At that scale some episodes fail for reasons unrelated to the model: a sandbox does not start, a tool server crashes, a harness hangs, a judge call times out.

The lazy default is to score them 0. That tells the policy its behavior was bad when it may have been correct, and the noise grows with the number of environments.

**The rule.** An episode that fails for a reason outside the policy, or whose score could not be measured, gets an advantage of zero:

$$
\hat A_i = 0 \quad \text{if episode } i \text{ failed outside the policy}
$$

With $\hat A_i = 0$, both terms inside $\ell_{i,t}$ vanish, so the episode contributes no policy gradient. In agentic RL the KL weight is also zero, so it contributes nothing at all.

**Worked example** (illustrative rewards, not from the report). Eight rollouts of one task: seven are scored as 1, 1, 0, 1, 0, 0, 1 and the eighth loses its sandbox.

| Treatment | Mean | Std | Advantage of a success | Advantage of a real failure | Advantage of the broken episode |
| --- | --- | --- | --- | --- | --- |
| Broken episode scored 0 | 0.50 | 0.50 | +1.00 | -1.00 | -1.00 |
| Advantage zero, statistics over the 7 scored | 0.571 | 0.495 | +0.87 | -1.15 | 0 |

![Eight rollouts of one task: scoring a sandbox failure as zero pushes the policy away from it, while a zero advantage removes it from the update](/imgs/blogs/lfm3-rl-inside-agent-harnesses-2.webp)

In the second row, the mean is $4/7$ and the population standard deviation is $\sqrt{(4/7)(3/7)}$. The advantages of the seven scored episodes sum to zero again ($4 \times 0.87 - 3 \times 1.15 \approx 0$, up to rounding).

One subtlety matters if you copy this. The report states the advantage rule but does **not** say whether the failed episode is also excluded from the group mean and standard deviation. I assumed it is, in the second row. If you leave it in the statistics as a 0 and only zero its own advantage, the mean stays 0.50, successes get +1 and real failures -1, so the positive side outweighs the negative side ($4$ against $3$). That is a different, biased update. Also unspecified: what happens when all scored rewards in a group are equal and $s = 0$.

In their runs, failures affected "well under 1%" of episodes in the runs behind the released models, so fewer than about 1,500 of 150,000. The report shows no comparison with the zero-reward default, but the rule costs only a status flag, and your sandboxes may be less reliable.

The hard part is attribution. A harness can hang because the model emitted something it cannot parse, and if that counts as an infrastructure failure the policy is never penalized for it. The report does not say how it decides which side caused a failure.

## Keeping long episodes alive across weight updates

Trainer and inference engines sit on separate GPU pools. Finished groups go to the trainer as soon as they complete, and new weights go back to the engines after each optimizer step. Requests still running at that moment are interrupted and then continue with the new weights, as in AReaL and PipelineRL.

The reason is practical: a 50-turn episode should not be thrown away because the weights moved. The price is that one response can be sampled by several policy versions. Every token records its version, staleness is capped at 3, and a truncated importance weight corrects the gap:

$$
w_{i,t} = \min\!\left(\frac{\pi_{\mathrm{old}}}{\mu},\; C\right), \qquad C = 2
$$

where $\mu$ is the probability the rollout engine assigned the token and $\pi_{\mathrm{old}}$ the probability under the trainer's copy at the start of the step. For example, $\pi_{\mathrm{old}} = 0.30$ and $\mu = 0.10$ gives a ratio of 3, truncated to 2. In their runs, groups were about one step old on average and the per-token KL between engine and trainer stayed below $10^{-3}$.

Environments also limit throughput: the report says their number and reliability constrained agentic RL training.

## Deferred tool loading

**The problem.** A large tool catalog costs prompt tokens and KV cache on every call, used or not.

**The mechanism.** LFM3's chat template supports leaving deferred schemas out of the system prompt. Then:

1. The user's harness provides a tool search function.
2. The model calls it, and it returns references such as `{"type": "tool_reference", "name": ...}`.
3. The template resolves each reference and inserts the full definition into an `<additional_tools>` block inside the tool response.
4. The model calls the tool using the ordinary XML call format.

![Eager loading puts every schema at the front of the context, while deferred loading appends only the three schemas that the tool search returned](/imgs/blogs/lfm3-rl-inside-agent-harnesses-5.webp)

Illustrative arithmetic: 200 tools at 150 tokens each is 30,000 tokens of schema before the user says anything. If a search returns three tools, the deferred path adds 450 tokens of definitions, plus the search tool's own schema and the call and result text. Against a 32K-token training prompt budget, 30,000 tokens would leave almost no room for the task.

Because definitions arrive in a tool response, they are appended rather than edited into the front of the prompt. That fits the append-only rule above and prefix caching (my reading, not a claim of the report). The report's wording is that the catalog size does not grow the prompt or the KV cache. Precisely, loaded schemas do occupy context, and a search that returns many tools costs more.

Note what is missing. The report describes the format and nothing else: no search-recall figure, no accuracy with and without deferral, no statement that training episodes exercised it. The search function itself is the harness's job, and if it misses the right tool, the model never sees it. For the general pattern, see [advanced tool use](/blog/machine-learning/ai-agent/advance-tool-use) and [tool selection and routing](/blog/machine-learning/ai-agent/tool-selection-and-routing).

## What the agentic stage changed

![Table 12 from the LFM3 report (Liquid AI, 2026): 29 scores across training stages and comparison models, with agent benchmarks at the top](/imgs/blogs/lfm3-rl-inside-agent-harnesses-fig3.webp)

The "before" column here is the MOPD checkpoint, and "after" is the released model. All runs are Liquid AI's own, served with vLLM in BF16 at full context length.

| Benchmark (harness where named) | Before | After | Change | Qwen3.5-9B |
| --- | --- | --- | --- | --- |
| SWE-bench Verified (OpenCode) | 37.20 | 43.40 | +6.20 | 51.20 |
| MCP-Atlas | 27.36 | 32.57 | +5.21 | 42.67 |
| Terminal-Bench 2.1 (OpenCode) | 7.87 | 12.92 | +5.05 | 17.98 |
| Claw-Eval, passed all 3 trials | 46.73 | 51.40 | +4.67 | 51.87 |
| AutomationBench (public) | 39.73 | 41.29 | +1.56 | 15.10 |

The report says the other 22 scores, leaving out the first four rows and the three AA-Omniscience numbers, move by 1.5 points on average in either direction. I recomputed it from Table 12 and got 1.45.

Two readings need care. First, "agentic RL yields the largest improvements on agentic benchmarks" describes this stage only. Averaging the seven agent benchmarks, I get 25.2 after SFT, 37.8 after mixed RL, 42.3 after MOPD and 44.4 after agentic RL. Single-turn mixed RL delivered +12.6 of that climb, and agentic RL added +2.1.

![Mean of the seven agent benchmarks by training stage, with and without AutomationBench, against Qwen3.5-9B](/imgs/blogs/lfm3-rl-inside-agent-harnesses-4.webp)

Second, the headline agent lead over Qwen3.5-9B (44.4 against 37.9) leans on one benchmark. AutomationBench is 41.29 against 15.10. Drop it and the means of the other six are 44.9 against 41.7. Still ahead, but the margin halves.

### It learned to decline

AA-Omniscience scores +1 for a correct answer, -1 for a wrong one and 0 for abstaining. The report gives accuracy and the non-hallucination rate $h$ (among questions not answered correctly, the share where no wrong answer was given). With accuracy $a$ in percent:

$$
\text{wrong} = (100 - a)(1 - h), \qquad \text{index} = a - \text{wrong}
$$

Before: $a = 11.67$, $h = 64.72\%$, so wrong is 31.16 and the index is -19.49 (reported as -19.50). After: $a = 7.07$, $h = 92.93\%$, so wrong is 6.57 and the index is 0.50. The model now gives no wrong answer and no right one on about 86% of questions, up from 57%.

![Stacked bars of correct, incorrect and declined answers on AA-Omniscience before and after agentic RL](/imgs/blogs/lfm3-rl-inside-agent-harnesses-3.webp)

The report does not say which part of the agentic mixture or reward produces the abstention, so treat it as an observed side effect, not a recipe. It also costs 4.6 points of raw accuracy. Humanity's Last Exam with tools rises from 9.87 to 13.90 in the same stage.

## Critique

**What is strong.** The report names concrete failure modes that are easy to skip, shows stage-by-stage columns including regressions, and does not recommend the model for agentic coding.

**What is missing.**

- No ablation for harness mixing against a single harness, and no evaluation on a harness held out from all training. SWE-bench and Terminal-Bench run in OpenCode, which is not one of the three RL harnesses but does appear in SFT data.
- No ablation for zero advantage against zero reward, and no failure-attribution rule.
- No measurement of deferred tool loading at all.
- No seeds or error bars on stage-to-stage deltas. Changes such as +0.48 on Claw-Eval average could be noise.
- No audit of judge gaming, although LLM judges feed the reward (compare [ImpossibleBench](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation)).

**What would change my mind.** I currently believe the harness-interception design is sound but its specific benefit is unproven. I would be convinced by one experiment: train with a single harness and with the random mix on the same tasks and seeds, then evaluate both on a fourth harness neither has seen. If the mixed run does not win clearly there, randomizing harnesses is a convenience and not a generalization method.

**What I would take today.** Intercept at the chat API, keep token ids on the rollout side, and track "could not be measured" separately from "failed". None of this needs LFM3's architecture.

## References

- Liquid AI. *LFM3 Technical Report*. arXiv 2612.00514, 2026. [https://arxiv.org/abs/2612.00514](https://arxiv.org/abs/2612.00514). Technical report, not peer reviewed.
- Liquid AI release post: [https://www.liquid.ai/blog/lfm3](https://www.liquid.ai/blog/lfm3)
- Weights, per the report: the `LiquidAI/lfm3` collection on Hugging Face, under the LFM Open License v1.0.
- [Advanced tool use](/blog/machine-learning/ai-agent/advance-tool-use)
- [Tool selection and routing](/blog/machine-learning/ai-agent/tool-selection-and-routing)
- [Scaling Agents via Continual Pre-training](/blog/paper-reading/ai-agent/scaling-agents-via-continual-pre-training)
