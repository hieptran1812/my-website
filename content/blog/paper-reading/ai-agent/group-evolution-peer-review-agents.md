---
title: "Group Evolution: ten agents, blind peer review, and a shared library of results"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "How a leaderless group of ten agents uses a Lean gate and unanimous blind review to decide what to build on, what it produced on an open bandit problem, and what one run per setting cannot show."
tags:
  [
    "paper-reading",
    "agent",
    "ai-agent",
    "multi-agent",
    "peer-review",
    "theorem-proving",
    "lean",
    "formal-verification",
    "multi-armed-bandit",
    "agent-evaluation",
  ]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Agentic Group Evolution for Frontier Scientific Discovery"
  authors: "Sixue Xing, Kerui Wu, Haoyu He, Yipin Guo, Yiyu Shi"
  venue: "arXiv 2612.00750v1 (1 December 2026), preprint, not peer reviewed"
  url: "https://arxiv.org/abs/2612.00750"
---

> [!tldr]
> - **Claim:** ten equal agents that propose results as pull requests, review each other blind, and build only on what survives can solve a problem that no scoring function can climb.
> - **Headline:** a Lean-checked proof of $\tilde O(\sqrt{nT})$ regret for adversarial bandits with polylogarithmic memory and one pull per round, in a 15.6-hour run costing about $4,465 at API list prices.
> - **Surprise:** review rarely rejects. It revises: 87% of merged pull requests changed after review.
> - **Limits:** each setting ran once, the comparisons are not compute-matched against single agents, and the theorem's constants make it purely asymptotic.
> - **Status:** an arXiv preprint, not peer reviewed. The irony is noted.

A lot of agent research work is a loop with a score in it. Propose a candidate, run the evaluator, keep the better one. [AlphaEvolve](/blog/paper-reading/ai-agent/alphaevolve-evolutionary-coding-agent) is the clean version of that loop. It works as long as something can grade a half-finished attempt.

An open math problem gives no such grade. A proof attempt closes the step or it does not. The paper's question is what you do then: when nothing scores partial progress and no judge sits above the group, can peers alone decide which results to build on?

![Each agent proposes pull requests, a kernel gate and three blind reviewers filter them, and accepted results enter a shared library](/imgs/blogs/group-evolution-peer-review-agents-fig1.webp)

*Figure 2 of Xing et al. (2026), CC BY 4.0: the Lean instantiation and the path of one pull request.*

## The protocol

The system is called Group Evolution. The evolutionary reading is that proposals are variation, review is selection, and the library is inheritance. All ten agents run Claude Opus 5.5 at high effort in Claude Code 2.1.304.

### Ten agents with no roles

**Problem.** A group with a lead agent inherits the lead's blind spots. A group that sees everything at once tends to collapse onto one approach, the failure described in [the shared-leaderboard study](/blog/paper-reading/ai-agent/full-visibility-makes-agent-swarms-converge-prematurely).

**Mechanism.** Each agent keeps a private memory: its line of work, what it tried, what it learned. Each studies the problem alone before seeing anyone else's work. Nobody assigns subproblems. Every agent both writes and reviews, and the only shared state is the library of accepted results, where each entry records which earlier entries it uses.

**Example.** A merged lemma is imported as a module and never re-derived. A rejected author keeps its line of work and its notes.

**When it breaks.** Ten agents started on one model with one prompt are not ten independent minds. The paper did not vary group size or mix models.

### A gate, then two-step blind review

**Problem.** A proof checker certifies that a proof is correct. It cannot tell whether the statement is the one you meant, whether it is vacuous, or whether the English summary claims more than the code proves.

**Mechanism.** A pull request holds a Lean module plus a prose claim. It goes through these steps.

1. The gate builds the module on the current library and has the Lean kernel re-check it.
2. Three anonymous reviewers, never the author, are drawn.
3. **Content check:** each sees only the Lean code and the gate report, and judges what is actually established.
4. **Claim check:** each then reads the prose and tests that it says no more than the code.
5. Issues go back to the author without the votes. The author fixes, disputes or concedes each one, and every revision passes the gate again.
6. Reviewers cast sealed final votes.

A rejection needs a named, concrete issue. An acceptance needs a written list of the attacks the reviewer tried. A reviewer can also attach evidence that a machine can check, here another Lean theorem such as the negation of the claim.

**The rule.** For pull request $p$ with reviewer votes $v_1, v_2, v_3 \in \{0, 1\}$, gate result $g(p)$ and the set $E(p)$ of evidence files that still check on the current revision:

$$\text{merge}(p) = g(p) \cdot v_1 v_2 v_3 \cdot \mathbb{1}\left[E(p) = \varnothing\right]$$

The product makes it unanimous. The indicator makes evidence a veto that votes cannot override, though a reviewer may withdraw an issue and must say why the evidence does not show a defect.

**Why it might work.** The paper's prompts fork the reviewer's own research session to do the review. The reviewer brings its own context rather than the author's, and it can write a note back to its main session. That note is the channel through which ideas cross between agents.

**When it breaks.** Three copies of one model can share a misreading. Unanimity cannot help when all three miss the same thing. [A companion post on statistical gates](/blog/paper-reading/ai-agent/statistical-gates-for-self-improvement) covers what a gate can and cannot promise.

A task fills three slots: result format, machine check, and form of checkable evidence.

## The test problem, from zero

In an adversarial bandit, a learner picks one of $n$ arms in each of $T$ rounds and sees only that arm's loss $\ell_t(i_t)$. The losses are fixed in advance by an adversary who does not see the learner's coins (an oblivious adversary). Performance is expected regret against the best single arm in hindsight:

$$\text{Reg}_T = \mathbb{E}\left[\sum_{t=1}^{T} \ell_t(i_t)\right] - \min_{i \in [n]} \sum_{t=1}^{T} \ell_t(i)$$

Here $\mathbb{E}$ is over the learner's randomness, and $[n]$ is the set of arms. The classic EXP3 algorithm reaches about $\sqrt{nT}$, and no algorithm can do better in the worst case. But EXP3 keeps one number per arm, about $n$ numbers of state. The question asked since Xu and Zhao (2021) is what happens with only $\text{polylog}(nT)$ bits, meaning a fixed power of $\log(nT)$, far too few to keep a score per arm.

The difficulty is the price of looking. A standard way to get an unbiased loss estimate from one observation is importance weighting:

$$\hat{\ell}_t(i) = \frac{\ell_t(i) \cdot \mathbb{1}[i_t = i]}{\Pr[i_t = i]}$$

The indicator is 1 only if arm $i$ was pulled. If you pull it with a tiny probability, the estimate is almost always 0 and occasionally huge. So you force exploration at some rate, pay for it in regret, and pay again in noise if the rate is low. Balancing those two costs at one fixed rate gives the familiar $T^{2/3}$ behaviour. Every earlier single-pull, polylog-memory result the paper lists carries a $T^{2/3}$ or worse dependence.

The gap is large even at moderate sizes. The chart plots average regret per round for $n = 100$ and $T = 10^8$, with constants and log factors set to 1. That simplification matters a great deal, as the last section shows.

![Average regret per round for six bounds at n equals 100 and T equals one hundred million, from 0.215 down to 0.001](/imgs/blogs/group-evolution-peer-review-agents-2.webp)

*Redrawn from the bounds in Tables 3, 4 and 7 and Appendix D.3. The numbers are this post's arithmetic.*

## What the agents built

The paper's solution has two ideas. First, judge candidate arms against an independent **reference learner** instead of against the algorithm itself. Second, make that reference a copy of the whole algorithm, run on a small random fraction $q$ of rounds.

### Why an independent reference

An early line of notes judged candidates against the algorithm's own play. Reviewers raised fatal objections: a rarely probed candidate's estimate tends to zero, so a bad candidate is never evicted, and the repaired version still costs at least $n^{1/3}T^{2/3}$. A further note traced both failures to the reference. Once the best arm is copied into the pool, it changes what the algorithm plays, which breaks the coupling argument the construction borrows from Peng and Rubinstein (2023).

With a separate reference, probing a candidate splits into how far it trails the reference, which eviction keeps small, and the reference's own regret, which counts only in proportion to the probing rate. With one rate this gave $\tilde O(n^{2/5}T^{3/5})$, accepted at 6.1 hours.

### Why self-recursion reaches the square root

Splitting the probing rate by time scale and making the reference recursive gives the paper's recurrence:

$$R(T) \le \text{polylog}(nT) \cdot \left( \sqrt{\frac{nT}{q}} + R(4qT) \right)$$

$R(T)$ is the regret over $T$ rounds, $q$ the fraction of rounds given to the reference, and $R(4qT)$ the regret of the same problem on a horizon of about $qT$. The first term is the price of running at this level. The second is the price of the smaller copy.

Does it close? This induction is mine, not the paper's. Write $P$ for the polylog factor and assume $R(m) \le C\sqrt{nm}$ for every shorter horizon $m$. Then

$$R(T) \le \sqrt{nT}\left( \frac{P}{\sqrt{q}} + 2PC\sqrt{q} \right)$$

Choose $q = 1/(16P^2)$, so that $2P\sqrt{q} = 1/2$. The bound becomes $\sqrt{nT}\,(4P^2 + C/2)$, which is at most $C\sqrt{nT}$ when $C = 8P^2$. So a polylogarithmically small probing rate is exactly what stops the factor $P$ from compounding.

A second way to see it is to tune $q$ level by level and watch the exponent of $T$. Start with the trivial learner, whose regret is at most $T$. One level of recursion balances $\sqrt{nT/q}$ against $qT$ and gives exponent $2/3$. Feeding that back gives $4/7$, then $8/15$, then $16/31$. The excess over $1/2$ roughly halves each time, so about $\log\log T$ levels are enough. The review log records the same ladder, $n^{1/3}T^{2/3}$ at depth 1 and $n^{3/7}T^{4/7}$ at depth 2.

![The exponent of T falls from 1 to two thirds, four sevenths, eight fifteenths and sixteen thirty-firsts toward one half](/imgs/blogs/group-evolution-peer-review-agents-1.webp)

*Redrawn worked example of the recursion with $q$ tuned per level.*

### Where the key step came from

One agent proposed the reference design as a five-step plan with no Lean proof. Agent 2 reviewed it and noted that the third step was a natural task for itself. After the merge, five agents submitted that step within ten minutes, and three withdrew their own versions after reviewing someone else's. Agent 2 then proposed the recursion. Its first version solved the recurrence only for small $n$. Agent 8's review found the gap and pointed to a way out, starting from the trivial learner. The fixed version was accepted by all three reviewers at 6.8 hours.

That is the best evidence in the paper for the mechanism: a reviewer had the idea, and another reviewer repaired it. It is also one log from one run.

The remaining nine hours turned the idea into a Lean proof. Figure 3 below shows the best proven exponent over time and each of the 261 merged results in its author's lane. The final proof depends on 208 of them, 80%, from all ten agents.

![Best proven exponent of T falling over 16 hours above ten agent lanes of merged results](/imgs/blogs/group-evolution-peer-review-agents-fig2.webp)

*Figure 3 of Xing et al. (2026), CC BY 4.0: how ten agents reached the final proof.*

## Results

### The open problem

Theorem 2 states that a time-homogeneous algorithm achieves, for all $1 \le n \le T$ and every oblivious loss sequence, expected regret at most $2 \cdot 10^{95}\sqrt{nT}(\log nT)^{60}$ using at most $3 \cdot 10^{47}(\log nT)^{31}$ bits.

| System | Agents | Time (h) | Cost (USD) | Best bound with polylog memory |
| --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash | 1 | 24 | 29 | none (its bound used about $n$ memory) |
| Kimi K3.1 Pro | 1 | 24 | 592 | none |
| GPT-6 Astra (Codex) | 1 | 24 | 1,761 | none |
| Best of 10 Opus 5.5 | 10 separate | 24 | 7,629 | none |
| Hierarchical team | 1 lead + 9 | 13.7 | 4,470 | $n^{1/4}T^{3/4}$ |
| Group without review | 10 | 24 | 2,330 | $n^{3/8}T^{5/8}$ |
| Group Evolution | 10 | 16.3 | 4,465 | $\sqrt{nT}$ |

The solving time is 15.6 hours; the run ended at 16.3. The abstract says no baseline reached the bound "within 24 hours". Table 8 shows the hierarchical team quit at 13.7 hours, after its lead judged its remaining routes dead. In 8 of the 10 independent runs, the agent ended its final rounds within half an hour without adding a result.

### Public benchmarks

On TCSExam-Lite, 20 theoretical computer science tasks, the group scores an Index of 74.4, the best listed. A single Opus 5.5 agent scores 72.3 and GPT-6 Astra 67.0. The margin over one agent is 2.1 points.

The per-task table (Table 5) shows where it comes from. Against the single Opus 5.5, two tasks move by a lot: a binary code construction, $A(24, 10)$, at 119.0 against 100.0, and a quantified Boolean formula solver at 50.9 against 34.8. Fifteen tasks tie. Neither solves any of the five open conjectures. Those two wins are real outputs, but two tasks are not a distribution.

![Twenty benchmark task tiles showing the ten-agent group minus one agent: fifteen ties, two large gains and a few tiny differences](/imgs/blogs/group-evolution-peer-review-agents-4.webp)

*Redrawn from Table 5 of the paper.*

On transaction scheduling, the group's program reaches a total makespan of 210, against 212 reported for CORAL with four Claude Opus 4.6 agents. The model and the agent count both differ, so the 2-unit gap cannot be credited to the protocol. The run took 1.9 hours and $54.75 and had only six pull requests.

The released repository adds a detail the paper does not carry. The 210 is the worst of three evaluations. In a later 10-run re-judging in the same repository, the final program's worst was 213, its mean 209.7 and its best 208. The paper's Table 2 caption says most baselines report a best run or best evaluation, so the 10-run figures do not give a like-for-like ranking. Still, "below the best published result" holds on the mean and not on the 10-run worst case.

## What review actually did

Across 22 runs there were 1,961 pull requests and 5,474 completed reviews, with 54,574 recorded attacks and 10,837 issues. Of 241 issues that came with a machine-checkable file, the machine confirmed 164, about two thirds. That also means 241 of 10,837 issues, about 2%, were backed that way. The rest are model judgments.

Of the 1,878 decided pull requests, 1,479 were merged, 330 withdrawn and 69 rejected. By my count from Table 9, 64 of those 69 rejections are in solver engineering. On the open problem, 261 were merged and 1 rejected.

![Pull request outcomes by task family, with almost all rejections in solver engineering](/imgs/blogs/group-evolution-peer-review-agents-3.webp)

*Redrawn from Table 9 of the paper.*

So the gate with teeth is not the vote. It is the loop of issue, answer and revision: 1,291 of the 1,479 merged pull requests, 87%, were revised. "Revised" means any new version after the first review panel opened, so it does not say how much each change mattered. Review is also the main cost, 60% of the open-problem run's spend.

## Critique

**What is strong.** The end product is checkable by someone who distrusts the whole system. The [proof repository](https://github.com/xingsixue123/polylog-memory-bandits) contains 230 modules, a short Mathlib-only restatement of the theorem, and a script that replays every module in the kernel. I have not run it. The ablations also remove the right things: interaction (best of 10), peer selection (hierarchy) and review.

**What the constants mean.** The paper says the constants are too large to be practical. The repository is blunter. The bound is at least $T$, so it says nothing, for every $2 \le n \le T \le 4 \cdot 10^{190}$, and for $T \le 10^{150}$ the explicit machine is simply "always pull arm 0". This is a real asymptotic result and not an algorithm anyone can use. It also covers only expected regret against an oblivious adversary; a high-probability version remains open. A human-readable write-up is, per the paper, under submission.

**What one run cannot show.** Every setting ran once. The authors say this plainly: these runs show such a group can produce this result, not how often it does or which part is necessary. Ten agents also use about ten times the compute of one, and the single-agent baselines differ in model and harness too. Compare the [scaling study](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems) before reading any of this as "more agents help".

**Review versus no review.** This is the key ablation, $n^{3/8}T^{5/8}$ against $\sqrt{nT}$, and it is a single pair of runs. The paper's anecdote is telling: without review, a note's title overstated its text, the group followed the title, and the decisive reference-learner idea appeared only at 11.2 hours. But that group then had about 13 hours left and still did not finish. Having the idea was not enough, and one pair cannot say whether review, luck or order explains the difference.

**Missing ablations.** One reviewer instead of three, majority instead of unanimity, non-blind review, and reviewers from a different model. Any of these would say which rule carries the weight. [Another multi-agent prover study](/blog/paper-reading/ai-agent/viva-la-vida-multi-agent-proof-search-failures) shows verifier votes failing in ways a protocol diagram does not reveal.

**What would change my mind.** I would accept the stronger claim, that blind peer review is what makes the difference, if five seeds of each of the full group and the no-review group on a fresh open problem showed the full group solving more often at equal dollar spend. If the two came out level, the story is mostly ten strong agents, a shared library and a proof kernel.

## What to take to your own system

Have reviewers read the artifact before the author's description of it, require a record of attacks to approve, and make objections executable where you can. Budget for it: here review was 60% of the spend.

## References

- Sixue Xing, Kerui Wu, Haoyu He, Yipin Guo, Yiyu Shi. [Agentic Group Evolution for Frontier Scientific Discovery](https://arxiv.org/abs/2612.00750). arXiv 2612.00750, 2026. Preprint, not peer reviewed.
- [Group Evolution code and run records](https://github.com/xingsixue123/Group-Evolution)
- [Lean proof of the bandit theorem](https://github.com/xingsixue123/polylog-memory-bandits)
- [OEIS Open: conjectures to theorems under a fixed budget](/blog/paper-reading/ai-agent/oeis-open-conjectures-to-theorems)
- [Viva La Vida: verifiers and lemma libraries made of language models](/blog/paper-reading/ai-agent/viva-la-vida-multi-agent-proof-search-failures)
- [What a shared leaderboard costs an agent swarm](/blog/paper-reading/ai-agent/full-visibility-makes-agent-swarms-converge-prematurely)
