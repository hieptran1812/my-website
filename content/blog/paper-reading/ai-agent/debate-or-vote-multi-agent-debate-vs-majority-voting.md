---
title: "Debate or Vote: Most of the Multi-Agent Gain Is Just the Vote"
date: "2026-12-28"
description: "Why majority voting over independent LLM samples matches or beats multi-agent debate on seven benchmarks, what the martingale theorem really proves, and where the paper's claims outrun its own tables."
tags: ["paper-reading", "agent", "multi-agent", "multi-agent-debate", "majority-voting", "martingale", "ensembling", "llm-reasoning", "self-consistency"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Debate or Vote: Which Yields Better Decisions in Multi-Agent Large Language Models?"
  authors: "Hyeong Kyu Choi, Xiaojin Zhu, Sharon Li"
  venue: "NeurIPS 2025 (Spotlight, per the arXiv comments field)"
  url: "https://arxiv.org/abs/2508.17536"
---

Five copies of a language model answer a question. You can count their answers and take the most common one. Or you can show each copy what the others said, let them revise for a few rounds, and then count. The second option is called multi-agent debate (MAD). It costs several times more model calls.

Choi, Zhu and Li separate the two ingredients, the sampling and the talking, and measure each. On their averages, the talking subtracts accuracy.

> [!tldr]
> - **Claim:** most of the gain credited to multi-agent debate comes from majority voting over the agents' first answers.
> - **Evidence:** on seven benchmarks and two 7B to 8B models, voting beats every one of the nine debate configurations on the seven-task average, for both models.
> - **Theory:** under a Bayesian model of agents, each agent's belief in the right answer is a martingale, so debate does not raise it in expectation.
> - **Fix:** protecting correct answers helps a lot, but only with ground truth. The two practical fixes beat plain debate and still lose to voting on average.
> - **Where it is weak:** the theorem covers belief, not accuracy, covers only fully connected or isolated setups, and several sentences in the paper are stronger than its tables.

![Figure 1 from Choi et al. (2025): majority voting sends each agent's first answer straight to the count, while debate adds rounds of exchange before counting](/imgs/blogs/debate-or-vote-multi-agent-debate-vs-majority-voting-fig1.webp)

## 1. The two ingredients, and why they are usually confounded

A typical MAD paper compares a debating team against a single model. That changes two things at once: the team has more samples, and it communicates. An honest test of discussion has to start from the samples alone.

The paper's formalization is short. There are $N$ agents $a_1, \dots, a_N$. Each maps a question $x$ to a random first answer $y_{i,0}$. Majority voting applies a voting function $V$ (most frequent answer) immediately:

$$y_0 = V(y_{1,0}, \dots, y_{N,0})$$

Debate inserts $T$ rounds first. In each round, agent $i$ sees the previous answers of its neighbors in a communication graph (itself included), revises, and only the final answers are counted: $y_T = V(y_{1,T}, \dots, y_{N,T})$. Voting is therefore exactly debate with $T = 0$.

The cost follows from the definition. With ${5}$ agents and ${2}$ debate rounds you make $5 \times (2+1) = 15$ calls, against ${5}$ for voting, with longer prompts.

Three debate shapes are tested, all with simultaneous updates:

| Topology | Who sees whom | Source method |
|---|---|---|
| Decentralized | every agent sees every agent | Du et al. |
| Sparse | a ring, so each agent sees itself and two neighbors | Li et al. |
| Centralized | one central agent aggregates the peers each round | surveyed in Guo et al. |

The setup is homogeneous: all five agents are the same model, sampled at temperature 1.0 with nucleus probability 0.9. The tasks are a synthetic arithmetic set (100 questions), GSM8K (300), MMLU Professional Medicine (272), MMLU Formal Logic (126), HellaSwag (300), CommonsenseQA (300) and HH-RLHF preference labeling (300).

## 2. What the headline table says

![Figure 2 from Choi et al. (2025): accuracy per benchmark for a single agent, the best debate setting and majority voting](/imgs/blogs/debate-or-vote-multi-agent-debate-vs-majority-voting-fig2.webp)

The paper's Figure 2 caption does not name a model; its bar heights match the Llama3.1-8B rows of Table 1. The Qwen2.5-7B averages are less tidy.

![Seven-benchmark average accuracy on Qwen2.5-7B for a single agent, majority voting and each debate topology](/imgs/blogs/debate-or-vote-multi-agent-debate-vs-majority-voting-2.webp)

I recomputed every Table 1 row average; they match up to rounding.

| Step | Qwen2.5-7B | Llama3.1-8B |
|---|---|---|
| Single agent | 72.05 | 62.03 |
| Majority vote, 5 agents | 76.91 (+4.86) | 72.42 (+10.39) |
| Best debate configuration by average | 73.77 (Decentralized, $T=2$) | 69.90 (Sparse, $T=2$) |
| Debate minus vote | -3.14 points | -2.52 points |

So talking subtracts on average, even when we pick the configuration after seeing the results.

Cell by cell, the story is more mixed. There are ${9}$ configurations times ${7}$ tasks, or 63 comparisons per model. On Qwen, debate beats the vote in 25 cells, loses in 37 and ties 1. On Llama, debate wins 7 and loses 56.

Taking the best debate cell per task on Qwen (which selects on test data and so flatters debate), debate is ahead on five of the seven tasks by 1.0 to 2.7 points. It is behind by 3.7 on GSM8K and 15.0 on arithmetic. The small wins are worth sizing: on Formal Logic, 55.56 versus 53.97 is 70 questions against 68 out of 126. With no error bars on debate rows, a two-question gap tells us little.

Centralized debate collapses on arithmetic, from 99.0 for voting to 43.0 at $T=2$: funnelling everything through one agent removes the error cancellation that made the ensemble strong. More rounds also tend to hurt decentralized debate (73.77, 71.12, 70.50 for $T = 2, 3, 5$ on Qwen).

One sentence in the paper does not survive its own table. Section 3.2 says MAD "consistently outperforms the single-agent baseline". Centralized debate averages 65.5 to 66.7 on Qwen against 72.05 for a single agent, and 56.7 to 60.9 on Llama against 62.03. The claim holds for decentralized and sparse debate on average, not for centralized.

## 3. Modeling an agent: beliefs as pseudo-counts

**The problem.** To prove anything about debate, we need a model of what "an agent changes its mind" means.

**The intuition.** Picture each agent holding a jar of marbles, one color per possible answer. To answer, it draws according to the proportions in its jar. When it hears a peer's answer, it drops one marble of that color into its jar.

**The mechanism and math.** The paper uses a Dirichlet-Compound-Multinomial model. Agent $i$ at round $t$ holds a vector $\boldsymbol\alpha_{i,t} \in \mathbb{R}^K_+$ of pseudo-counts over the $K$ possible answers. It answers in two steps:

$$\boldsymbol\theta_{i,t} \sim \text{Dirichlet}(\boldsymbol\alpha_{i,t}), \qquad y_{i,t} \sim \text{Categorical}(\boldsymbol\theta_{i,t})$$

Here $\boldsymbol\theta_{i,t}$ is a sampled probability vector (the agent's momentary opinion). Integrating it out, the chance of saying answer $k$ is simply its share of the jar, $\alpha^{(k)}_{i,t} / \sum_j \alpha^{(j)}_{i,t}$.

Debate is Bayesian updating. If $\mathbf{c}_{i,t}$ counts how many neighbors gave each answer in the previous round, then by Dirichlet-multinomial conjugacy:

$$\boldsymbol\alpha_{i,t} = \boldsymbol\alpha_{i,t-1} + \mathbf{c}_{i,t}$$

Let answer 1 be correct and define $p_{i,t}$ as its share of the jar, the agent's belief in the truth.

**Worked example.** Take two answers and give every agent the counts [3 correct, 2 wrong], so $p = 0.6$. Five agents sample. Suppose two say correct and three say wrong. Everyone hears everyone, so every jar becomes [5, 5] and $p$ drops to 0.50. A lucky draw of four correct would have given [7, 3] and $p = 0.70$.

![One debate round as pseudo-count bookkeeping: an unlucky draw moves belief from 0.60 to 0.50, a lucky one to 0.70, and the average over all draws stays at 0.60](/imgs/blogs/debate-or-vote-multi-agent-debate-vs-majority-voting-1.webp)

**Where it breaks.** The model treats every peer answer as an equal vote and ignores the reasoning text, although one worked derivation can move an LLM more than four bare assertions.

## 4. Why voting works: the concentration bound

If the right answer is even slightly more likely than each wrong one, noise averages out across samples while the lean remains.

**The math.** Theorem 1 assumes all agents share the same initial $\boldsymbol\alpha$, writes $\bar\theta = \boldsymbol\alpha / \sum_j \alpha^{(j)}$ for the answer probabilities, and defines the margin $\Delta = \bar\theta_1 - \bar\theta_2$ between the correct answer and the strongest wrong one. When $N \gt K/\Delta^2$:

$$P(y_{mv} = 1) \ge 1 - \exp\left(-N\left(\frac{\Delta}{\sqrt K} - \frac{1}{\sqrt N}\right)^2\right)$$

**Put numbers in.** With $K = 4$ options and $\Delta = 0.4$, the condition needs $N \gt 25$, and at $N = 100$ the bound is only 0.632. At the paper's $N = 5$, the condition requires $\Delta \gt \sqrt{4/5} \approx 0.894$. So the main theorem explains the asymptotic trend and says nothing about the team size actually tested.

The appendix offers a Hoeffding version, Theorem 1.A, for agents that are each right with probability $p_0 \gt 1/2$:

$$P\left(\bar X \gt \tfrac12\right) \ge 1 - \exp\left(-2N\left(p_0 - \tfrac12\right)^2\right)$$

where $\bar X$ is the fraction of correct agents. It is valid for any $N$ but loose. At $p_0 = 0.6$ and $N = 5$ it guarantees 0.095, while the exact binomial probability of at least three correct out of five is 0.683:

```python
from math import comb, exp

def majority(p, n=5):
    return sum(comb(n, k) * p**k * (1 - p)**(n - k)
               for k in range(n // 2 + 1, n + 1))

print(majority(0.6))                  # 0.68256
print(1 - exp(-2 * 5 * (0.6 - 0.5)**2))  # 0.0951...
```

Voting lifts 0.60 to 0.68, and that lift is the whole effect being measured. It cannot fix a shared systematic mistake, which all five samples will repeat.

## 5. The martingale result

A martingale is a fair game: its expected value next turn equals its value now. Theorem 2 says belief in the correct answer is that kind of quantity, much like the classical Pólya urn (draw a ball, add another of the same color).

**The math.** The theorem needs one condition, that an agent's neighbors are on average exactly as confident as it is:

$$\frac{1}{|\mathcal N(i)|}\sum_{j \in \mathcal N(i)} p_{j,t-1} = p_{i,t-1}$$

where $\mathcal N(i)$ is agent $i$'s neighborhood. Let $n = |\mathcal N(i)|$ and $S = \sum_k \alpha^{(k)}_{i,t-1}$ (the jar size). Each neighbor says the correct answer with probability $p_{j,t-1}$, so the expected number of correct voices is $n\,p_{i,t-1}$. Then:

$$\mathbb E[p_{i,t} \mid \boldsymbol\alpha_{t-1}] = \frac{p_{i,t-1}S + n\,p_{i,t-1}}{S + n} = p_{i,t-1}$$

Individual debates can go up (correction) or down (subversion), and the two balance.

**When the condition holds.** Proposition 1 of the paper gives three sufficient cases: identical agents that are fully connected, fully isolated agents, and isolated cliques of identical agents. It fails on a line and on a ring. I checked the line counterexample: three agents, two pseudo-counts each with one on the correct answer, and only agent 1 right. The new beliefs are 1/2, 2/5 and 1/4. Agent 2 sees all three, whose mean is 0.383, not its own 0.400.

The ring is the sparse MAD baseline, so **Theorem 2 does not cover sparse debate**, as Appendix D acknowledges, and none of its three cases is centralized debate.

### Belief is not accuracy

This part is my own computation, not the paper's. The theorem keeps $E[p_t]$ fixed. What you score is the majority of five answers, which is an S-shaped function of $p$. Call it $f(p)$, the `majority` function above. Then $f(0.5) = 0.500$, $f(0.6) = 0.683$ and $f(0.7) = 0.837$. A step up from 0.6 gains 0.154, and an equal step down loses 0.183. So a fair random walk in $p$ costs vote accuracy.

Running the urn exactly, with starting counts [3, 2] and five fully connected agents:

| Debate round | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Expected belief $E[p_t]$ | 60.0 | 60.0 | 60.0 | 60.0 | 60.0 | 60.0 |
| Expected vote accuracy $E[f(p_t)]$ | 68.3 | 66.7 | 66.2 | 65.9 | 65.7 | 65.6 |

![Computed urn model: expected belief stays flat at 60 percent while expected five-agent vote accuracy falls from 68.3 to 65.6 over five rounds](/imgs/blogs/debate-or-vote-multi-agent-debate-vs-majority-voting-3.webp)

Peer influence correlates the agents: they now draw from a shared, randomly drifted jar instead of five copies of the original one. Stronger priors damp it (with counts [12, 8] the drop is only from 68.3 to 67.5). By symmetry the sign flips when the truth is the minority view: at $p = 0.4$, vote accuracy rises from 31.7 to 34.4. This is a two-answer toy model, not a fit to the data.

## 6. Is the martingale visible in real models?

![Figure 4 from Choi et al. (2025): mean agent accuracy across five decentralized debate rounds for both models](/imgs/blogs/debate-or-vote-multi-agent-debate-vs-majority-voting-fig3.webp)

The paper plots mean per-agent accuracy (not post-vote accuracy) across rounds and calls the lines essentially flat. Many are. Some are not. From round 1 to round 5, using the raw values in Table 6:

| Task | Qwen change | Llama change |
|---|---|---|
| Arithmetic | -4.6 | +9.4 |
| GSM8K | -4.5 | -1.7 |
| Pro. Medicine | -0.1 | -6.2 |
| Formal Logic | -8.9 | -4.9 |
| HellaSwag | -0.3 | -8.4 |

Single drifts do not refute a martingale, since the sample is 126 or 300 questions, but the changes lean downward. A direct check (Tables 7 and 8, sparse debate, Formal Logic, five runs) finds the estimated next-round value above the current one in five of six rows, by at most 2.3 points.

One thing I could not reconcile: Table 6 lists Qwen's round-1 arithmetic mean accuracy as 0.540, while Table 1 gives the single agent 0.814. The paper does not say whether "round 1" is before or after the first exchange, so I would not read the Figure 4 starting points as single-agent accuracy.

## 7. Fixing debate by breaking the symmetry

If debate is a fair game, the way to win it is to rig it: keep good updates and block bad ones.

**MAD-oracle** locks an agent once it gives the correct answer, so it needs the true label and is only a ceiling. **MAD-Conformist** keeps an agent's answer if it matched the previous majority. **MAD-Follower** has each agent adopt the previous majority with probability 30 percent, and otherwise sample afresh.

```python
# Sketch of the three update rules (pseudocode, one agent, one round)
if rule == "oracle" and prev == truth:
    new = prev
elif rule == "conformist" and prev == majority_prev:
    new = prev
elif rule == "follower" and random() < 0.3:
    new = majority_prev
else:
    new = model.sample(debate_prompt(question, peer_answers))
```

The Qwen2.5-7B averages from Table 2:

| Setting | Vanilla | Conformist | Follower | Oracle |
|---|---|---|---|---|
| Decentralized, $T=2$ | 73.32 | 76.25 | 76.29 | 82.36 |
| Decentralized, $T=5$ | 70.84 | 75.24 | 75.77 | 82.89 |
| Sparse, $T=2$ | 73.19 | 75.31 | 75.08 | 82.36 |
| Sparse, $T=5$ | 71.60 | 74.39 | 75.27 | 83.64 |
| Majority vote, no debate | 76.91 | 76.91 | 76.91 | 76.91 |

The practical rules recover about 2 to 5 points over vanilla debate. **None of the twelve practical entries in Table 2, including the two $T=3$ settings not shown, beats majority voting.** The best is 76.32. The "meaningful improvements" are relative to vanilla debate only.

The oracle beats voting on the average in all six settings. The text says it "always surpasses" the voting baseline by a large margin, but on arithmetic it reaches 92 to 94 against 99 for the vote. Knowing who is right does not guarantee beating five independent samples.

The vanilla rows also differ between Tables 1 and 2 (decentralized Formal Logic at $T=2$ is 55.56 in one and 52.38 in the other), a hint of how much a rerun moves a 126-question cell.

## 8. Extended settings

| Setting | Vote | Best debate | Reading |
|---|---|---|---|
| Qwen2.5-32B, GSM8K | 94.33 | 94.00 | same conclusion |
| Qwen2.5-32B, HellaSwag | 86.67 | 86.67 | tie |
| Persona agents, GSM8K | 93.67 | 89.00 | vote ahead |
| Persona agents, Pro. Medicine | 82.35 | 84.19 | debate ahead by about 5 questions |

The 32B GSM8K row is the cleanest illustration: a single agent scores 75.66 and voting alone reaches 94.33.

With GPT-4 (three agents) debate and voting stay within about 1.5 points. On CNN/DailyMail summarization there is no discrete vote; best-agent ROUGE barely moves across rounds on 30 samples.

The most practically useful table is in the appendix. On GSM8K, the authors compare their answer extraction (agents must end with a `{final answer: ...}` tag) with the rule-based extraction used in earlier debate work:

| GSM8K, Qwen2.5-7B | Tagged answers | Prior extraction |
|---|---|---|
| Single agent | 87.13 | 66.20 |
| Debate, $T=2$ | 88.67 | 75.33 |
| Majority vote | 94.00 | 67.00 |

Under the old parser debate beats voting by 8.3 points; with tagged answers voting wins by 5.3. The authors argue that some earlier debate gains may be parsing artifacts. Check this first when you evaluate agent systems.

## 9. Critique

**What is strong.** The baseline is the right one. The martingale argument is short and makes its assumption visible, and the paper reports its own counterexamples.

**What is weak.**

- The theorem is about expected belief under one-marble-per-peer updating. It says nothing about whether arguments are informative. A model that assumes peers carry only their final answer cannot find value in their reasoning.
- "Debate alone does not improve beyond majority voting" is stated more broadly than Theorem 2, which excludes ring and hub topologies, the ones used in two of the three baselines.
- Tasks are mostly short closed questions, and no setting has tools, where peers could bring new evidence.
- No error bars on multi-agent rows, with subsets as small as 100 questions.
- Voting is compared at equal agent count, not equal compute. An equal-call comparison would give voting ${15}$ samples against a two-round debate, and the paper does not run it.

**What would change my mind.** A setting where debate, at matched total tokens, beats voting by more than run-to-run noise on questions where the initial plurality is wrong. The natural candidates are agents with disjoint information (different documents or tools) and tasks where one agent can verify another's step. That breaks the exchangeability that both the theory and the experiments rely on.

**Practical rule.** Start with a vote over independent samples. Add communication only if it beats that at the same budget. Do not extend this to teams that divide labor. For that side, see [scaling agent systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems), which studies when coordination topologies pay off, and [evolving orchestration](/blog/paper-reading/ai-agent/multi-agent-collaboration-via-evolving-orchestration).

## References

- Choi, H. K., Zhu, X., Li, S. [Debate or Vote: Which Yields Better Decisions in Multi-Agent Large Language Models?](https://arxiv.org/abs/2508.17536) arXiv 2508.17536v2; NeurIPS 2025.
- Code released by the authors: [deeplearning-wisc/debate-or-vote](https://github.com/deeplearning-wisc/debate-or-vote) (not inspected for this post).
- Du, Y. et al. Improving factuality and reasoning in language models through multiagent debate. ICML 2024.
- Li, Y. et al. Improving multi-agent debate with sparse communication topology. Findings of EMNLP 2024.
- Related posts: [Towards a science of scaling agent systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems), [Multi-agent collaboration via evolving orchestration](/blog/paper-reading/ai-agent/multi-agent-collaboration-via-evolving-orchestration), [Latent collaboration in multi-agent systems](/blog/paper-reading/ai-agent/latent-collaboration-in-multi-agent-systems).
