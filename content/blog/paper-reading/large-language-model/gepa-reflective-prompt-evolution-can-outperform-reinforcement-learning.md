---
title: "GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning"
date: "2026-12-28"
description: "How GEPA rewrites an agent's prompts by reading execution traces and keeping a per-task Pareto pool, and what its wins over GRPO and MIPROv2 do and do not show."
tags: ["paper-reading", "agent", "large-language-model", "prompt-optimization", "gepa", "reinforcement-learning", "evolutionary-search", "compound-ai-systems", "iclr-2026-oral"]
category: "paper-reading"
subcategory: "Large Language Model"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning"
  authors: "Lakshya A Agrawal et al."
  venue: "ICLR 2026 (Oral)"
  url: "https://arxiv.org/abs/2507.19457"
---

> [!tldr]
> - **Claim.** An LLM that reads the full trace of a failed run and rewrites the prompt learns more per rollout than a policy gradient fed one scalar reward.
> - **Method.** GEPA mutates one module's prompt at a time using textual feedback, keeps every candidate that is best on at least one validation example, and can merge prompts from separate lineages.
> - **Headline.** On Qwen3 8B, GEPA averages 54.85 across six tasks against 48.91 for GRPO with 24,000 rollouts. Its total budget ranges from 1,839 to 7,051 rollouts.
> - **Most surprising.** Prompts optimized on Qwen3 8B and moved unchanged to GPT-4.1 Mini beat every baseline optimized directly on GPT-4.1 Mini.
> - **Where it fails.** GEPA loses to GRPO on AIME-2025 by 6 points, and the merge variant falls below the unoptimized baseline on one Qwen3 8B task.

The PDF I read (arXiv v2, 14 February 2026) is headed "Accepted at ICLR 2026 (Oral)".

## The problem: a reward is a very narrow pipe

Picture an agent made of several LLM calls. A multi-hop question answerer writes a search query, summarizes what came back, writes a second query, and answers. When it gets a question wrong, reinforcement learning with verifiable rewards (RLVR), for example Group Relative Policy Optimization ([GRPO](/blog/machine-learning/reinforcement-learning/grpo-group-relative-policy-optimization)), records a number and nudges weights. It takes many numbers to work out that the second query keeps paraphrasing the first.

A human debugging the same agent reads one transcript and sees it. GEPA (Genetic-Pareto) asks an LLM to do what that human does.

The paper calls the agent a **compound AI system** $\Phi = (M, C, \mathcal{X}, \mathcal{Y})$: language modules $M = \langle M_1, \dots, M_{|M|} \rangle$, control flow $C$ (ordinary code), and input and output schemas $\mathcal{X}, \mathcal{Y}$. Each module has a prompt $\pi_i$ and weights $\theta_i$. Given an input $x$, metadata $m$ (gold answer, rubric, unit tests) and a metric $\mu$ with values in $[0,1]$, the goal under a budget of $B$ rollouts is

$$
\langle \Pi^*, \Theta^* \rangle = \arg\max_{\langle \Pi, \Theta \rangle} \; \mathbb{E}_{(x,m) \sim \mathcal{T}} \Big[ \mu\big(\Phi(x; \langle \Pi, \Theta \rangle), m\big) \Big] \quad \text{s.t. } \#\text{rollouts} \le B
$$

Here $\Pi$ is the set of all module prompts, $\Theta$ the set of all weights, $\mathcal{T}$ the task distribution, and a **rollout** is one run of the whole system plus its evaluation. GRPO moves $\Theta$. GEPA freezes $\Theta$ and moves only $\Pi$.

## The loop at a glance

![Figure 3 from Agrawal et al. (2025): the GEPA loop of selecting a candidate, proposing a new one, testing it on a minibatch, and adding it to the pool](/imgs/blogs/gepa-reflective-prompt-evolution-can-outperform-reinforcement-learning-fig3.webp)

*Figure 3 of the paper, by Agrawal et al. The candidate pool on the left feeds a Pareto filter, and new candidates come from mutation or merge.*

One iteration of Algorithm 1 goes like this:

1. Pick a parent candidate from the pool (Pareto-based, below).
2. Pick one module, round-robin.
3. Run the parent on a minibatch of training examples and collect traces, scores and feedback.
4. A reflection LM rewrites that module's prompt.
5. Run the child on the same minibatch. If the average score did not improve, discard it.
6. If it improved, score the child on every example of the held-out selection set $D_{pareto}$ and add it to the pool.

When the budget is gone, GEPA returns the candidate with the best average on $D_{pareto}$. The paper uses the training split as $D_{feedback}$ (the source of minibatches), the validation split as $D_{pareto}$, and a minibatch size of 3.

## Technique 1: reflective prompt mutation

**Problem.** A prompt is a string. There is no gradient telling you which sentence to add.

**Intuition.** Code review. A reviewer does not need a loss value. They need the input, what the program did, and what was wrong with the result.

**Mechanism.** The reflection LM sees the current instruction, then for each minibatch example the module's inputs, its outputs and reasoning, and the feedback. The meta-prompt in Appendix C is short. Its key request is to "identify all niche and domain specific factual information about the task and include it in the instruction", because the task model may not have that information later. It also asks to keep any generalizable strategy the assistant already used.

Formally, the new candidate copies the parent and replaces one prompt:

$$
\pi_j' = R\big(\pi_j, \; \{(\text{in}_t, \text{out}_t, \text{score}_t, \text{fb}_t)\}_{t=1}^{b}\big), \qquad \pi_i' = \pi_i \;\; \forall i \ne j
$$

where $R$ is the reflection LM, $j$ is the selected module, $b$ is the minibatch size, $\text{in}_t$ and $\text{out}_t$ are what module $j$ received and produced on example $t$, and $\text{fb}_t$ is the textual feedback.

Acceptance is a plain comparison of minibatch means, with $\bar{\sigma}(\Phi) = \frac{1}{b}\sum_{t=1}^{b} \mu(\Phi(x_t), m_t)$:

$$
\text{add } \Phi' \text{ to the pool only if } \bar{\sigma}(\Phi') \text{ improves on } \bar{\sigma}(\Phi)
$$

**Worked example.** The second-hop query writer starts from one sentence: "Given the fields question, summary_1, produce the fields query." The optimized GPT-4.1 Mini prompt in Figure 2 is a page long. One of its lessons is that first-hop documents often cover one entity, so the second query should target a connected or broader one, and it gives a case: if the summary describes a small civil parish but the question asks for the population of the wider region, search for the region. That lesson is specific, readable and checkable by a human.

**When it breaks.** A minibatch of 3 is a noisy judge. A child that is better on average can fail the gate, and a child that merely got lucky can pass it. The later full evaluation on $D_{pareto}$ protects the final choice, but it cannot bring back a discarded good child, and every lucky child costs a full validation pass.

### The feedback function is where the signal comes from

The metric $\mu$ returns a number. GEPA extends it to a feedback function $\mu_f$ that returns the number and `feedback_text`. The paper distinguishes the **execution trace** (what the system wrote) from the **evaluation trace** (what the evaluator produced on the way to the score, such as compiler errors before a zero).

The per-task feedback in Appendix E matters more than it first appears:

| Task | What the feedback says |
| --- | --- |
| HotpotQA | Which relevant documents are still to be retrieved, at each stage |
| HoVer | Correct documents retrieved and those still missing |
| IFBench | Which output constraints were satisfied and which failed |
| PUPA (privacy-preserving delegation) | Breakdown into response quality and PII leakage |

For the retrieval tasks, this feedback names the gold documents the system missed. That is label information, available only at training time and legitimate, but much richer than "wrong".

## Technique 2: Pareto-based candidate selection

**Problem.** Always mutating the best candidate so far is greedy. Once one strategy dominates, the search keeps polishing it and never develops the others.

**Intuition.** A sports squad. The player with the best average is not necessarily the one you want to learn a specific skill from. Keep whoever is best at something.

**Mechanism.** Let $S_k[i]$ be the score of candidate $k$ on example $i$ of $D_{pareto}$. For each example, find the leaders:

$$
s^*[i] = \max_k S_k[i], \qquad P^*[i] = \{\, k : S_k[i] = s^*[i] \,\}
$$

Take the union of all leaders, remove any candidate that another leader **dominates** (at least as good on every example and better on one), and let $f[k]$ be the number of examples that surviving candidate $k$ still leads. Then sample the parent with

$$
\Pr(k) = \frac{f[k]}{\sum_{k'} f[k']}
$$

**Worked example.** These are toy scores of my own, run through Algorithm 2 exactly.

![A toy score matrix of four prompts over four tasks, marking each task's leader, the dominated prompt, and the sampling probabilities](/imgs/blogs/gepa-reflective-prompt-evolution-can-outperform-reinforcement-learning-1.webp)

P0, P1 and P2 each lead at least one task, but P1 is at least as good as P0 everywhere, so P0 is removed. P1 then leads tasks 1, 2 and 3 and P2 leads tasks 1 and 4, giving $f = 3$ and $f = 2$, hence probabilities 0.6 and 0.4. P3 has the highest mean, 0.725, and is not sampled at all because it leads nothing. A greedy optimizer would pick P3 every time.

P3 can still be returned at the end, since the final answer is chosen by mean score.

**When it breaks.** With a binary metric, many candidates tie on many examples, so leadership says less. With a large $D_{pareto}$, the number of candidates that lead something can grow quickly, which spreads the budget thin. The paper does not report pool sizes against these effects.

![Figure 6 from Agrawal et al. (2025): a search tree that keeps expanding one node compared with a balanced Pareto-based tree](/imgs/blogs/gepa-reflective-prompt-evolution-can-outperform-reinforcement-learning-fig6.webp)

*Figure 6 of the paper, by Agrawal et al. Greedy selection (left) improves once and then keeps failing from the same node. Pareto sampling (right) grows several branches.*

The ablation (Table 3, Qwen3 8B, four tasks) keeps everything fixed except selection:

| Selection strategy | HotpotQA | IFBench | HoVer | PUPA | Aggregate |
| --- | --- | --- | --- | --- | --- |
| Baseline (no optimization) | 42.33 | 36.90 | 35.33 | 80.82 | 48.84 |
| Always best candidate | 58.33 | 30.44 | 45.33 | 85.45 | 54.89 |
| Beam search | 57.33 | 36.39 | 41.00 | 81.08 | 53.95 |
| Pareto (GEPA) | 62.33 | 38.61 | 52.33 | 91.85 | 61.28 |

Pareto selection is ahead on all four tasks, by 6.39 points on the aggregate over greedy and 7.33 over beam search. This is the cleanest evidence in the paper: one component changes, and the effect is consistent.

## Technique 3: system-aware merge

**Problem.** One lineage may have learned a good first query writer and another a good final summarizer. Mutation alone would have to rediscover one of them.

**Intuition.** A three-way merge in git. Compare both branches to their common ancestor, and take whichever side changed each file.

**Mechanism.** Algorithms 3 and 4 merge two candidates only when they share an ancestor, neither is an ancestor of the other, the ancestor scores no higher than either of them, and at least one module was changed by exactly one side. For each module $m$:

$$
\pi_m^{child} = \begin{cases} \pi_m^{j} & \text{if } \pi_m^{i} = \pi_m^{a} \ne \pi_m^{j} \\ \pi_m^{i} & \text{if } \pi_m^{j} = \pi_m^{a} \ne \pi_m^{i} \\ \pi_m \text{ from the higher-scoring of } i, j & \text{if both changed it differently} \\ \pi_m^{i} & \text{otherwise} \end{cases}
$$

where $a$ is the ancestor and $i, j$ are the two descendants. Merge runs at most 5 times per optimization.

![Four module slots showing an ancestor, two descendants that changed different prompts, and the child assembled from both](/imgs/blogs/gepa-reflective-prompt-evolution-can-outperform-reinforcement-learning-2.webp)

**When it breaks.** Prompts interact. A second-hop query writer tuned against one summarizer's style may misbehave with another's, and module-wise assembly cannot see that before testing. The results are mixed: on GPT-4.1 Mini, merge raises the aggregate from 65.22 to 66.36, while on Qwen3 8B it lowers it from 54.85 to 52.40. The worst case is IFBench on Qwen3 8B, which drops to 28.23 against an unoptimized baseline of 36.90. The authors attribute this to budget allocation and merge timing, but I did not find an experiment testing that.

## Results

The setup: six tasks, two models (Qwen3 8B and GPT-4.1 Mini), test scores in percent. GEPA's budget is capped to match MIPROv2, a prompt optimizer that searches instructions and few-shot examples together with Bayesian optimization; actual use differs by up to 10.15%. GRPO uses LoRA (rank 16) for 500 steps, 24,000 rollouts.

Qwen3 8B (Table 1):

| Task | Baseline | GRPO | MIPROv2 | GEPA | GEPA+Merge | GEPA rollouts |
| --- | --- | --- | --- | --- | --- | --- |
| HotpotQA | 42.33 | 43.33 | 55.33 | **62.33** | 64.33 | 6,871 |
| IFBench | 36.90 | 35.88 | 36.22 | **38.61** | 28.23 | 3,593 |
| HoVer | 35.33 | 38.67 | 47.33 | **52.33** | 51.67 | 7,051 |
| PUPA | 80.82 | 86.66 | 81.55 | **91.85** | 86.26 | 2,426 |
| AIME-2025 | 27.33 | **38.00** | 20.00 | 32.00 | 32.00 | 1,839 |
| LiveBench-Math | 48.70 | 51.26 | 46.60 | **51.95** | 51.95 | 1,839 |
| Aggregate | 45.23 | 48.91 | 47.84 | **54.85** | 52.40 | 3,936 |

(Bold compares GRPO, MIPROv2 and plain GEPA.)

![Signed bars of GEPA minus GRPO test score on six tasks, with five gains and one loss on AIME-2025](/imgs/blogs/gepa-reflective-prompt-evolution-can-outperform-reinforcement-learning-3.webp)

The aggregate gap is 5.94 points, which is the abstract's "6% on average". These are percentage points, not relative gains. The "up to 20%" is HotpotQA, where plain GEPA is 19.00 points ahead and GEPA+Merge 21.00.

On GPT-4.1 Mini (Table 2), where GRPO is not available, GEPA averages 65.22 against TextGrad at 59.14, MIPROv2 at 58.67 and Trace at 56.30, from a baseline of 53.03.

### Reading the sample-efficiency numbers

![Figure 1 from Agrawal et al. (2025): validation score against number of rollouts for MIPROv2, GRPO and GEPA on HotpotQA and IFBench](/imgs/blogs/gepa-reflective-prompt-evolution-can-outperform-reinforcement-learning-fig1.webp)

*Figure 1 of the paper, by Agrawal et al. The prompt optimizers climb far earlier than GRPO; the star markers show test-set scores.*

"Up to 35x fewer rollouts" compares 24,000 with 678, the point where GEPA found its best IFBench prompt ($24000 / 678 \approx 35.4$). That point is known in hindsight. Comparing total budgets from Table 1 instead gives ratios from $24000/7051 \approx 3.4$ to $24000/1839 \approx 13.1$. Both are large, but the second is what you would actually spend.

Most of that budget is validation. A back-of-envelope estimate of mine for HotpotQA on Qwen3 8B: Table 4 reports 64 reflection calls. If each proposal costs 3 parent rollouts and 3 child rollouts, that is 384 of 6,871, leaving 6,487. At 300 validation examples per accepted candidate, this is about 21 full passes. The learning signal is cheap; checking it is expensive. The authors say the same and suggest evaluating on smaller or dynamically chosen validation subsets.

The paper also says GEPA matches GRPO's best validation score after as few as 243 rollouts, and "up to 78x" more efficiently. I could not reproduce 78 from 24,000 and the listed counts, presumably because it uses where GRPO actually peaked, which the text does not tabulate.

### Instructions without demonstrations, and transfer

GEPA optimizes instructions only, yet beats MIPROv2 on every task and model in Tables 1 and 2. Its prompts are also shorter. The paper gives three different summaries of how much shorter: "up to 9.2x" (Observation 4), "around 33% shorter" (Appendix I) and "less than 33% of the size" (Figure 17 caption). The direction is clear; the headline ratio is not.

The transfer row is striking. Prompts optimized with Qwen3 8B and run unchanged on GPT-4.1 Mini average 62.03, a gain of 9.00 points over baseline, above MIPROv2 optimized on GPT-4.1 Mini itself (58.67). Written rules about a task travel between models in a way that LoRA weights cannot.

### Two side experiments

Used as inference-time search, GEPA with GPT-4o raised mean vector utilization on AMD NPU kernels from 4.25% to 30.52%, against 19.03% for retrieval plus MIPROv2. With the reward inverted, it evolved a distracting instruction that cut GPT-5 Mini's pass@1 on AIME-2025 from 76% to 10%. The authors call the kernel results early.

## Critique

**Strong.** The selection ablation is controlled and consistent. The method needs no weight access, so it works on closed models, and its output is text a person can audit.

**Weak.**

- **No variance that I could find.** I saw no seeds, confidence intervals or repeated optimization runs. By my rough binomial estimate, one standard error at a score near 30% on AIME-2025's 30 questions is about 8 points, and about 3 points on 300 HotpotQA questions.
- **One GRPO configuration.** LoRA rank 16 with a manual hyperparameter search. On IFBench it finishes below the unoptimized baseline. A full-parameter run is shown (Figure 11) only for a two-hop HoVer program.
- **Unequal information.** GEPA reads feedback that can name missing documents, while GRPO receives a scalar. The result is about text feedback plus an LLM reflector against scalar reward plus gradients, not simply prompts against weights.
- **"Over 10% better than MIPROv2"** holds on some tasks (PUPA 10.30, AIME 12.00 on Qwen3 8B), but the aggregate gaps are 7.01 points there and 6.55 on GPT-4.1 Mini.
- **The reflector is underspecified.** I did not find which model plays that role in each setting, or an ablation over it.

**Missing ablation.** Feedback text on versus off, everything else fixed.

**What would change my mind.** If GEPA with score-only feedback, over several seeds, still beat a tuned GRPO on most tasks, I would accept that language reflection is the better learner at this budget. If the lead mostly vanished, the honest claim would be narrower: write a good evaluator and let an LLM read it.

## What I would take into an agent project

Invest in $\mu_f$ first, and return what failed and why for each module. Keep per-example scores, not only the mean. Treat merge as optional. Read the final prompt before shipping it, since the meta-prompt encourages it to absorb facts from training examples.

For a related case of learning from traces, see [agent team evolution](/blog/paper-reading/ai-agent/evolving-agent-teams). The weight-space alternatives are compared in [GRPO vs DPO vs PPO](/blog/machine-learning/large-language-model/grpo-vs-dpo-vs-ppo-decision-guide).

## References

- Lakshya A Agrawal et al., [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457), ICLR 2026 (Oral), arXiv:2507.19457v2.
- Code: [github.com/gepa-ai/gepa](https://github.com/gepa-ai/gepa).
- [GRPO: group relative policy optimization](/blog/machine-learning/reinforcement-learning/grpo-group-relative-policy-optimization)
- [GRPO vs DPO vs PPO: a decision guide](/blog/machine-learning/large-language-model/grpo-vs-dpo-vs-ppo-decision-guide)
- [Evolving agent teams](/blog/paper-reading/ai-agent/evolving-agent-teams)
