---
title: "Who&When: which agent broke the run, and at which step?"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "An ICML 2025 benchmark for automated failure attribution in multi-agent systems, why LLM judges rarely find the exact failing step, and what a constant guess reveals about the scores."
tags: ["paper-reading", "agent", "ai-agent", "multi-agent", "failure-attribution", "llm-evaluation", "debugging", "benchmark"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems"
  authors: "Shaokun Zhang, Ming Yin et al."
  venue: "ICML 2025 (PMLR 267, peer reviewed)"
  url: "https://proceedings.mlr.press/v267/zhang25cq.html"
---

> [!tldr]
> - **The question.** A multi-agent run failed. Which agent is responsible, and at which step did the run go wrong? The paper (ICML 2025, peer reviewed) asks whether an LLM can answer this from the log.
> - **The benchmark.** Who&When holds 184 annotated failure logs from 127 agent systems.
> - **The result.** With GPT-4o, the headline figures are 53.5% for naming the agent and 14.2% for naming the step. Those two numbers come from two different methods.
> - **My addition.** On the public data, always answering "WebSurfer" scores 56.9% on the hand-crafted logs, above every method in the paper's main table.
> - **Use it for.** Narrowing where to look. Not for deciding what to fix without reading the trace.

## 1. The problem: a red benchmark row and a 100-step log

You run your agent system on an evaluation set and one task comes back wrong. The log is a long conversation: an orchestrator plans, a web agent browses, a coder runs scripts, and somewhere in there the run left the road. The score tells you that it failed. It does not tell you what to change.

The companion post on [why multi-agent LLM systems fail](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast) covers MAST, which names the *kinds* of failure that recur across frameworks. This paper asks the more local question you face at 11pm: in *this* trace, **who** made the fatal mistake and **when**. The authors call the task automated failure attribution.

## 2. What "the decisive error" means

A log usually contains several mistakes, and most of them do not matter. An agent mistypes a query and fixes it one turn later. So the paper defines the target counterfactually.

Write the run as a trajectory $\tau = (s_0, a_0, s_1, a_1, \ldots, s_T)$, where $s_t$ is the state at step $t$ and $a_t$ is the action of the one agent active at that step. Let $Z(\tau) = 1$ if the run failed and $0$ if it succeeded. Now replace the action at step $t$ with a correct one, keep everything before it, and let the later actions follow. Call the new trajectory $\tau^{(i,t)}$, where $i$ is the agent that acted at $t$. The step is decisive when that swap flips the outcome:

$$
\Delta_{i,t}(\tau) =
\begin{cases}
1 & \text{if } Z(\tau) = 1 \text{ and } Z(\tau^{(i,t)}) = 0 \\
0 & \text{otherwise}
\end{cases}
$$

Several steps can qualify, so the paper takes the earliest one:

$$
(i^*, t^*) = \arg\min_{(i,t) \in C(\tau)} t, \qquad C(\tau) = \{(i,t) \mid \Delta_{i,t}(\tau) = 1\}
$$

![An illustrative eight-step log where only the step 4 mistake is decisive, shown beside the counterfactual run that succeeds](/imgs/blogs/who-and-when-failure-attribution-1.webp)

The figure shows the idea on an invented log. Step 2 is wrong but harmless, step 6 is wrong but too late to matter, and step 4 is the one whose repair changes the ending.

This is a clean definition and a hard one to apply. Checking it exactly means re-running the system from step $t$, with a "correct" action that somebody has to write, probably several times because the agents are stochastic. The paper describes no such re-execution. Its labels are expert judgments about what *would* have happened. Keep that in mind when a judge model "disagrees with ground truth".

## 3. The benchmark and how it was labelled

Who&When has two sources of logs.

| Subset | Logs | Log length (steps) | System |
| --- | --- | --- | --- |
| Algorithm-generated | 126 (98 GAIA, 28 AssistantBench) | 5 to 10 | A team built per task by AG2's CaptainAgent |
| Hand-crafted | 58 (30 GAIA, 28 AssistantBench) | 5 to 130 | Magentic-One |

Every log is a failed run, and all the generated agents run on GPT-4o. The 126 generated teams plus Magentic-One give the 127 systems in the abstract.

Three experts labelled each failure with a responsible agent, a step, and a reason in plain language. Round one split the logs among them and asked each to flag uncertain labels. Round two resolved the flagged ones by discussion. Round three cross-checked each other's work. The three spent 30.9, 30.2 and 23.2 hours, which works out to about 27 minutes per log (my division of 84.3 hours by 184).

The difficulty shows up in the labellers, too. Between 15% and 30% of each annotator's labels were initially marked uncertain, and some disagreement remained in voting before they reached consensus. The paper reports no chance-corrected agreement score such as Cohen's kappa. So we do not know how often two careful humans would independently pick the same step, which is the natural ceiling for any automated method.

## 4. Three ways to ask a judge

All three methods use an LLM as the judge, in two settings: with the task's correct answer in the prompt, or without it.

![The three judging strategies over the same eight-step log: one full read, growing prefixes that stop early, and repeated halving](/imgs/blogs/who-and-when-failure-attribution-2.webp)

### All-at-once

**Problem.** You want one verdict cheaply. **Intuition.** Hand a colleague the whole log and ask who broke it. **Mechanism.** One call with the task and the full log, returning an agent, a step and a reason.

With $n$ log entries averaging $T_l$ tokens and $C$ tokens of task plus instructions, the input cost is

$$
\text{Cost}_{\text{all}} = C + n \cdot T_l
$$

**When it works and fails.** It sees every dependency, so it is good at naming the agent. It is weak at pointing to one line among a hundred, which the authors attribute to the familiar difficulty of retrieving a detail from long context.

### Step-by-step

**Problem.** A long log buries the detail. **Intuition.** Review the transcript turn by turn and stop at the first thing that looks wrong. **Mechanism.** For $i = 1, 2, \ldots, n$, show the judge the prefix up to step $i$ and ask whether the latest action contains an error. The first "yes" is the answer.

If the judge stops at step $i^*$, the input cost is

$$
\text{Cost}_{\text{step}} = \sum_{i=1}^{i^*} (C + i \cdot T_l) = i^* C + T_l \, \frac{i^*(i^*+1)}{2}
$$

The second term is quadratic in how deep the error sits.

**When it works and fails.** Attention stays on one action. But the judge cannot see the future, so it cannot tell a mistake that will be repaired from one that will not. It asks "is this wrong?", while the label asks "did this decide the outcome?".

That gap has a mechanical consequence, and here is a toy model of my own to show it. Suppose the judge raises a false alarm on each earlier step with probability $f$, catches the decisive step with probability $d$, and its calls are independent. With $t$ steps before the decisive one, it stops exactly there with probability

$$
P(\text{hit}) = (1-f)^{t} \, d
$$

Take $f = 0.05$, $d = 0.7$ and $t = 19$. Then $0.95^{19} = 0.377$, and $P(\text{hit}) = 0.377 \times 0.7 = 0.264$. A judge that looks 95% specific per step loses most of its chances before it arrives.

![Toy model curves showing exact-hit probability falling with the number of earlier steps for three false-alarm rates](/imgs/blogs/who-and-when-failure-attribution-4.webp)

The rates are assumed, not measured. The paper does not report the judge's per-step false-alarm rate, which is the number I would most like to see.

### Binary search

**Problem.** Step-by-step is expensive. **Intuition.** Bisect, as you would a bad commit. **Mechanism.** Ask whether the decisive error is in the earlier or later half, keep that half, repeat until one step remains. That takes $\lceil \log_2 n \rceil$ calls. The paper describes this two ways. Appendix Algorithm 2 sends only the first half of the current range and asks whether the error is in it, which is what the figure above draws. The prompt in Appendix G.2 sends the whole current range and asks the judge to pick a half.

**Math.** If each choice of half is right with probability $q$, a single wrong turn is unrecoverable, so the chance of landing correctly is about $q^{\lceil \log_2 n \rceil}$. With an assumed $q = 0.75$ and $n = 128$, that is $0.75^7 = 0.13$.

**When it works and fails.** Unlike `git bisect`, there is no test to run at the midpoint, only an opinion about half a conversation.

## 5. Results

The main table, GPT-4o as judge:

![Table 1 from Zhang et al. (2025): agent-level and step-level accuracy of the three methods, with and without ground truth](/imgs/blogs/who-and-when-failure-attribution-fig1.webp)

Averaging each row over its four cells gives a compact view (my arithmetic):

| Method | Agent accuracy | Step accuracy |
| --- | --- | --- |
| All-at-once | 53.5% | 8.7% |
| Step-by-step | 32.1% | 14.2% |
| Binary search | 40.5% | 13.6% |

The abstract says the best method achieves 53.5% on agents "but only 14.2%" on steps. The first is all-at-once and the second is step-by-step. No single configuration in Table 1 delivers that pair. The best agent finder is the worst step finder.

Step accuracy also has an easier variant. On the hand-crafted logs, allowing an error of $\pm 1$ step gives 12.07, 14.66 and 13.79% for all-at-once, step-by-step and binary search. At $\pm 5$ it gives 43.10, 33.62 and 36.21%. So the full-context judge is often in the right neighbourhood and rarely on the exact line.

Length makes everything worse. The authors split the hand-crafted logs into five bands, from 5 to 17 steps up to 93 to 130. Agent accuracy sags, and exact-step accuracy reads as zero for all three methods in the two longest bands.

![Figure 4 from Zhang et al. (2025): agent and step accuracy across five log-length levels on hand-crafted systems](/imgs/blogs/who-and-when-failure-attribution-fig2.webp)

With only 58 logs across five bands, each point rests on about a dozen examples, so read the slope and not the individual values.

## 6. The baseline that is missing

The paper compares against random guessing. It does not compare against a constant answer, although its own Figure 6 invites the question: on the hand-crafted logs, agent 3 (WebSurfer) is responsible for more than half of the decisive errors.

![Figure 6 from Zhang et al. (2025): distribution of blamed agents for ground truth and each method, where 3 is WebSurfer](/imgs/blogs/who-and-when-failure-attribution-fig3.webp)

I counted the labels in the authors' [public repository](https://github.com/mingyin1/Agents_Failure_Attribution) (commit `b2bae5c`, which has the same 126 and 58 logs, though labels may have been revised since publication). These numbers are mine, not the paper's.

| Subset and metric | Constant answer | Constant | Best in Table 1 |
| --- | --- | --- | --- |
| Hand-crafted, agent | "WebSurfer" | 33/58 = 56.9% | 55.17% |
| Hand-crafted, step | "step 8" (ties with step 4) | 9/58 = 15.5% | 8.77% |
| Algorithm-generated, step | "step 1" | 34/126 = 27.0% | 25.51% |
| Algorithm-generated, agent | "Verification_Expert" | 18/126 = 14.3% | 54.33% |

![Bar comparison of a constant guess against the best GPT-4o method on the four combinations of subset and metric](/imgs/blogs/who-and-when-failure-attribution-3.webp)

Three honest qualifications apply. The constants were chosen after looking at the labels, so they are optimistic. The hand-crafted step constant is fragile: with a tie between steps 4 and 8, it collapses under leave-one-out. And the bottom row shows the judges doing real work where agent names vary by task.

Still, the other two robust rows stand. "Blame WebSurfer" and "blame step 1" survive leave-one-out and match or beat the best method. A 55% agent accuracy on Magentic-One logs is therefore not evidence that the judge diagnosed anything. The paper's statistical finding, that all methods correctly identify WebSurfer as the most blamed agent, has the same problem: all-at-once predicts WebSurfer for roughly 77% of logs (read from the chart), well above its true share.

## 7. Combining methods, and stronger models

**Hybrid.** Let all-at-once name the agent, then run step-by-step only over that agent's turns. Filtering removes other agents' steps, and with them many chances for a false alarm. On the hand-crafted logs:

| Method | Tokens | Agent | Step |
| --- | --- | --- | --- |
| All-at-once | 17,106 | 57.02% | 4.39% |
| Step-by-step | 87,720 | 35.96% | 7.90% |
| Binary search | 34,659 | 43.97% | 6.90% |
| Hybrid | 149,177 | 57.02% | 12.28% |

The step gain is 4.38 points, at 8.7 times the tokens of all-at-once. The agent score is inherited from all-at-once, so it ties and does not improve.

**Reasoning models.** On the same subset, all-at-once step accuracy moved from 4.39% (GPT-4o) to 10.34% (o1) and 3.45% (DeepSeek R1). Agent accuracy was 54.31, 41.38 and 56.90%. The o1 prompt had to be modified after the original was flagged by the provider's usage policy, so that column is not a controlled comparison. A separate ablation shows that asking the judge to explain its reasoning helps: agent accuracy on generated logs rose from 45.3% to 52.7% for all-at-once.

## 8. Where the text and the tables disagree

Check these before quoting the paper.

- **"All methods outperform the random baseline."** Table 1 says otherwise. Step-by-step without ground truth scores 26.02% on agents against a random 29.10%, and all-at-once scores 3.51% on steps against 4.16%. On generated logs, four step cells sit under the listed 19.06%. The abstract itself says some methods perform below random.
- **"Ground truth helps in all cases in all metrics."** All-at-once step accuracy on generated logs is higher without it (13.53 vs 12.50), and so is step-by-step on hand-crafted logs (8.77 vs 7.02).
- **The random row itself.** A uniform guess on the public files reproduces the paper's 29.10 (generated, agent) and 4.16 (hand-crafted, step) exactly. For generated steps I get 12.00, not 19.06, and 12.00 is what the paper prints for hand-crafted agents. The two cells look as if they may be swapped, but I cannot prove it. If they are, the below-random step cells on generated logs disappear.
- **Hybrid cost.** 149,177 tokens exceeds all-at-once plus a full step-by-step run (104,826), even though the hybrid searches fewer steps. The paper does not explain this.
- **Denominators.** Table 3 gives all-at-once 57.02% agent accuracy, while the Table 1 hand-crafted cells average 54.31%. Several percentages look like they use 57 logs and others 58 (my inference).
- **Indexing.** The released code numbers steps from 0, while the paper's Algorithm 1 counts from 1. If you build your own scorer, verify this first: an off-by-one erases every exact hit.

A last data note: at the labelled step, the agent in the log matches the labelled agent in 123 of 126 generated files and 55 of 58 hand-crafted ones. That leaves six files worth inspecting before you treat them as ground truth.

## 9. What to do with this when debugging

1. **Run all-at-once first** as a cheap pointer, and treat its step as the centre of a window of several turns.
2. **Compare against "always blame the busiest tool agent"** on your own traces. If the judge does not beat that, it is restating your base rates.
3. **Use replay when you can.** The definition is an intervention, so test it as one: restart from a checkpoint before the suspect step and see whether the outcome changes. The post on [checkpoint and rollback for agents](/blog/paper-reading/ai-agent/agentrewind-checkpoint-and-rollback-for-agents) covers the machinery.
4. **Do not trust a judge because it explains itself fluently.** The related evidence on [limits of LLM self-verification](/blog/paper-reading/ai-agent/self-verification-limitations-of-llms-reasoning-planning) points the same way.

## 10. Critique

**What is strong.** The problem is well posed and was neglected. The counterfactual definition separates "a mistake" from "the mistake". The labels carry written reasons, the baselines are simple enough to reproduce, and the authors report weak results plainly.

**What is weak.** The labels are counterfactual claims that nobody tested by intervention. There is no agreement statistic. No constant baseline is reported. There are no error bars or repeated runs on subsets of 58 and 126 logs, where one log moves accuracy by 1.7 or 0.8 points. And the hand-crafted half comes from a single system, so conclusions about "multi-agent systems" there are conclusions about Magentic-One.

**What the evidence does not support.** It does not show that attribution is impossible for LLMs. It shows that three prompt-only baselines, mostly on 2024-era models, are weak at exact steps. Nor does it show that the finer-grained step method is better in general: its lead is partly on cells that sit near or under chance.

**What would change my mind.** A judge that beats the constant baselines on held-out systems, with step labels confirmed by replaying the run with the step repaired, and with the gap larger than the variation across repeated runs. If that happens on logs of 50 steps or more, I would start letting it choose what to fix.

## References

- Zhang, Yin et al., [Which Agent Causes Task Failures and When?](https://proceedings.mlr.press/v267/zhang25cq.html), ICML 2025, PMLR 267.
- [Code and Who&When data](https://github.com/mingyin1/Agents_Failure_Attribution).
- [Why do multi-agent LLM systems fail? (MAST)](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast)
- [AgentRewind: checkpoint and rollback for agents](/blog/paper-reading/ai-agent/agentrewind-checkpoint-and-rollback-for-agents)
- [Self-verification limitations of LLMs in reasoning and planning](/blog/paper-reading/ai-agent/self-verification-limitations-of-llms-reasoning-planning)
