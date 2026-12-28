---
title: "Selection Is Not Learning: HeirCommit Inherits a Model Only When It Wins on Fresh Probes"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "Self-evolving loops choose tasks and inherit every update. HeirCommit tests the updated model instead, and keeps the experience even when it throws the weights away."
tags: ["paper-reading", "agent", "ai-agent", "self-evolving-llm", "self-improving-agents", "heircommit", "model-selection", "evaluation", "distillation", "reinforcement-learning"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 13
paper:
  title: "Selection Is Not Learning: Choosing Model Futures"
  authors: "Haoyi Yang, Kshitij Mishra, Nils Lukas, Salem Lahlou"
  venue: "arXiv 2610.22029v1, 15 Oct 2026 (preprint, not peer reviewed)"
  url: "https://arxiv.org/abs/2610.22029"
---

> [!tldr]
> - **Claim.** Picking a task that looks learnable does not mean the update trained on it is useful. On exact-valid tasks, 60 of 96 real updates did not reduce the loss on the correct answer.
> - **Fix.** HeirCommit freezes the updated model, compares it with the current one on held-out probes, and inherits it only if it scores strictly higher. Otherwise it rolls back.
> - **Second idea.** EvoHeir keeps the experience from rejected models in an archive and distills it into whichever model survives.
> - **Result.** The harmful share of accepted updates falls from 47 to 77% down to 13 to 16%. Over ten rounds the full system leads the best baseline by 0.55 to 2.40 math points.
> - **Where to be careful.** Probe labels are the current model's own majority answers, the reported runs use no statistical margin, and most of the end-to-end gain comes from the experience step, not from the gate.

## The problem: who becomes the parent of the next round

A self-evolving language model writes its own practice problems, solves them, and trains on the results. R-Zero, Agent0 and Skill Self-Play (Skill-SP) are recent examples. Each round ends with an updated model, and that model writes the next round's problems and receives the next round's training. A bad update is therefore not a one-off mistake. It becomes the starting point for everything after it.

These loops put their quality control on the task side. A problem is admitted if it looks like it sits at the edge of the model's ability, judged by pass rate, disagreement among sampled answers, or distance to a frontier. Once admitted, the model trains on it and keeps whatever comes out. The paper, by four authors at MBZUAI, calls the hole in this design the **selection-to-update gap**. Task statistics describe how the model behaves *before* training. They say nothing direct about what one optimizer step will do to it.

The paper gives two measurements of the gap. First, noise in the selection itself: when the responses used to pick a target are replaced with fresh ones, the target's measured support drops by 8.60 percentage points (pp) in Agent0 and 4.10 pp in R-Zero, while targets fixed in advance move by 0.20 and −0.10 pp. Under fresh responses, 52.2% and 42.0% of admitted tasks no longer sit on the frontier at all. Second, learning: for 96 Skill-SP updates on tasks whose answers are exactly checkable, 60 (62.5%) did not reduce the negative log-likelihood (NLL) of the correct answer.

![Figure 4 from Yang et al. (2026): selection optimism, per-update loss gains, harmful commit share and pool gain](/imgs/blogs/heircommit-selection-is-not-learning-fig2.webp)

*Figure 4 of the paper.*

## HeirCommit: judge the successor, not the task

### The mechanism

The current model is the **root**, written $S_t$. It is more than weights: the paper's state $S_t = (\theta_t, \omega_t)$ includes optimizer moments, the learning-rate scheduler and random generators. A native training step produces a successor $S_t^+$. HeirCommit then does three things. It freezes the successor. It scores both models on a confirmation pool that played no part in building the successor. It inherits the successor only if the paired score difference is above a threshold; otherwise it restores the complete root state.

The rule does not care how the successor was made, which is why the authors can bolt it onto R-Zero, Agent0 and Skill-SP unchanged.

### The math

The value of any state is how much better it is than the root on the task distribution of that round:

$$
V_t(S) = \mathbb{E}_{z \sim P_t}\big[q(S;z) - q(S_t;z)\big], \qquad V_t(S_t) = 0
$$

Here $z$ is a problem drawn from the round's distribution $P_t$, and $q(S;z)$ is the quality of state $S$ on it, for example 1 if the answer is correct and 0 if not. With a binary $q$, the value splits into successes gained and successes lost:

$$
V_t(S) = \Pr\big(q(S)=1,\ q(S_t)=0\big) - \Pr\big(q(S)=0,\ q(S_t)=1\big)
$$

This split matters. A model can learn many new things and still have negative value because it forgot more. The decision rule estimates $V_t$ on the confirmation pool and compares it with a threshold $\tau_t$:

$$
S_{t+1} = \begin{cases} S_t^+, & \widehat V^{\mathrm{con}}_t(S_t^+) > \tau_t \\ S_t, & \text{otherwise} \end{cases}
$$

The reported runs use $\tau_t = 0$. In the EvoHeir configuration the confirmation pool has 32 questions with four sampled responses per question and per model.

**Worked example.** Take three probes. The root scores 0.75, 0.50 and 1.00 (fraction of four responses that are correct). The successor scores 1.00, 0.75 and 0.50. The paired differences are +0.25, +0.25 and −0.50, the mean is 0.00, and because the rule requires strictly more than zero, the successor is rejected. Two probes improved and the round is still thrown away.

### Why fresh probes

Suppose you have $K$ candidate updates, score them all, and take the best. Even if every score is unbiased, the winner's score is biased upward, because you picked it partly for its lucky noise. The paper states this as $\mathbb{E}[\widehat V^{\mathrm{scr}}_{k^*} - V_{k^*}] \ge 0$, where $k^*$ is the winner of the screening pass. Theorem 1 turns it into two bounds on the chance of accepting something that is not actually better while its score exceeds a margin $\beta$. Reusing the screening scores gives

$$
\Pr\big(\exists k: V_k \le 0,\ \widehat V^{\mathrm{scr}}_k > \beta\big) \le K \exp\!\left(-\frac{m_{\mathrm{scr}}\beta^2}{2\sigma_{\mathrm{scr}}^2}\right)
$$

and confirming one frozen proposal on fresh probes gives

$$
\Pr\big(\widehat V^{\mathrm{con}}(S_t^+) > \beta,\ V^+ \le 0 \mid \mathcal F_t^{\mathrm{pre}}\big) \le \exp\!\left(-\frac{m_{\mathrm{con}}\beta^2}{2\sigma_{\mathrm{con}}^2}\right)
$$

where $m$ is the number of probes in each pool, $\sigma^2$ is the sub-Gaussian variance proxy of the noise, $V^+$ is the true value of the final proposal, and $\mathcal F_t^{\mathrm{pre}}$ is everything that happened before confirmation. The difference between the two is the factor $K$. Note the size of that factor at the paper's default of two native branches: it is a factor of two in an upper bound.

A related result, Proposition 1, argues that any rule based only on pre-training behavior must fail somewhere. It builds two worlds with identical root behavior and equally valid targets, where the same gradient step has value $+\Delta$ in one and $-\Delta$ in the other. Its force comes from the restriction that the rule may not look at update gradients.

## EvoHeir: inherit experience separately from weights

A gate alone has a cost. Rejecting a model also throws away what it solved. EvoHeir's answer is to make two separate decisions: whose **parameters** carry forward, and whose **experience** gets learned.

![Figure 3 from Yang et al. (2026): one EvoHeir round with exploration, screening, experience recovery and confirmation](/imgs/blogs/heircommit-selection-is-not-learning-fig1.webp)

*Figure 3 of the paper. The archive is kept whether or not the round commits.*

One round runs four steps:

1. **Explore.** Train two isolated native branches from the root, each on 64 questions.
2. **Screen.** Score the root and both endpoints on 16 held-out questions and pick a *recipient*. Ties go to the root.
3. **Recover.** Collect verified solutions from all branches and from an archive of at most 256 past records. Run the recipient on those problems without the reference. Failures go to a repair set, successes to a keep set.
4. **Confirm.** Apply HeirCommit to the final model against the root.

### Experience Recovery

This is a small distillation step where the teacher and the student are both copies of the recipient. The only difference is that on failed problems the frozen teacher is shown a correct reference solution $r$. On a response $y$ the recipient generated for problem $x$, token $j$:

$$
T_j^{\mathrm{repair}} = \mathrm{sg}\big[p_{\theta^{\mathrm{sel}}}(\cdot \mid x, r, y_{<j})\big], \qquad T_j^{\mathrm{keep}} = \mathrm{sg}\big[p_{\theta^{\mathrm{sel}}}(\cdot \mid x, y_{<j})\big]
$$

$\theta^{\mathrm{sel}}$ is the recipient's weights, $y_{<j}$ is the prefix before token $j$, and $\mathrm{sg}$ means stop-gradient. The student $P_{\theta,j} = p_\theta(\cdot \mid x, y_{<j})$ never sees the reference. The loss is

$$
\mathcal L_{\mathrm{rec}}(\theta) = \big\langle d(T^{\mathrm{repair}}, P_\theta) \big\rangle_{D^{\mathrm{repair}}} + \lambda_{\mathrm{keep}} \big\langle d(T^{\mathrm{keep}}, P_\theta) \big\rangle_{D^{\mathrm{keep}}}
$$

where $d$ is forward KL over the whole vocabulary, the angle brackets average over response tokens and questions, and $\lambda_{\mathrm{keep}} = 1$. It trains a rank-8 LoRA adapter for at most 16 updates.

The first term says "predict what you would have predicted if you had seen the answer". The second says "do not change what already works". The paper's example: the recipient squares $\sqrt{x+9} = \sqrt{x} + 1$, drops the cross term and answers $x = 0$. An archived solution from a rejected model recovers $x = 16$, and after Recovery the recipient gets it without the reference.

Where it can fail is stated plainly in the appendix: a wrong reference that passes the verifier will steer the repair teacher, and absorption can lose successes. In the round-7 intervention the net gain was −0.20 pp.

## Results

### The gate on three existing loops

The authors take 64 native updates from each host and score them on a pool disjoint from the decision probes. "Harmful" means negative NLL gain on the correct target.

| Host | Committed | Harmful share, commit all | Harmful share, HeirCommit | Useful updates kept | Pool gain, commit all to HeirCommit ($10^{-3}$ NLL) |
|---|---|---|---|---|---|
| Skill-SP | 39.06% | 57.81% | 16.00% | 77.78% | −3.47 to +2.49 |
| R-Zero | 23.44% | 76.56% | 13.33% | 86.67% | −23.17 to +10.19 |
| Agent0 | 51.56% | 46.88% | 15.15% | 82.35% | +2.80 to +14.35 |

The percentages resolve to whole counts, which makes the trade easier to see. On R-Zero the gate accepted 15 updates of 64, of which 2 were harmful, and rejected 2 useful ones. On Skill-SP it accepted 25 with 4 harmful and lost 6 useful ones.

![Each square is one update: 64 per host, split into committed or rejected and useful or harmful](/imgs/blogs/heircommit-selection-is-not-learning-1.webp)

The comparison arm is **matched random**: commit the same number of updates, chosen at random. It keeps the native harmful share by construction, so the reduction of 68 to 83% shows the gate's decisions carry signal. It does not show that they carry more signal than any other reasonable filter.

### Ten rounds on four backbones

Math averages over seven benchmarks, three seeds, in percent:

| Backbone | Base | R-Zero | Agent0 | No Recovery | EvoHeir (Full) |
|---|---|---|---|---|---|
| Qwen3-4B-Base | 25.81 | 28.79 ±0.65 | 30.01 ±0.57 | 30.29 ±0.40 | **31.82** ±0.55 |
| Qwen3-8B-Base | 28.06 | 32.65 ±0.65 | 34.11 ±0.63 | 34.35 ±0.38 | **36.51** ±0.67 |
| OLMo-3-7B | 19.92 | 21.73 ±0.61 | 23.35 ±0.44 | 23.50 ±0.56 | **24.94** ±0.48 |
| Gemma-4-E4B-it | 43.77 | 45.11 ±0.50 | 46.66 ±0.59 | 46.53 ±0.42 | **47.21** ±0.44 |

General-reasoning averages over five benchmarks also favor Full on all four, by smaller margins (for example 30.52 against 29.51 on Qwen3-4B). Full beats Agent0 on 45 of 48 benchmark and backbone pairs; the three losses are on AIME sets of 30 problems. The abstract's "5.3% relative to Agent0" is the average of the four relative gains in Table 1 (6.0, 7.0, 6.8 and 1.2%), and the conclusion's "up to 7.0%" is the best single one.

![Figure 6 from Yang et al. (2026): ten-round math trajectories for four methods on four backbones](/imgs/blogs/heircommit-selection-is-not-learning-fig3.webp)

*Figure 6 of the paper.*

Now read the No Recovery column. It is EvoHeir with exploration, screening and HeirCommit, but no absorption. Against Agent0 it gives +0.28, +0.24, +0.15 and −0.13 points, all smaller than the seed standard deviations. That is with two native branches per round and a confirmation gate.

![Points above Agent0 with and without Experience Recovery on four backbones](/imgs/blogs/heircommit-selection-is-not-learning-2.webp)

So the end-to-end headline is mostly a Recovery result. The gate's strong evidence is the per-update audit; its standalone effect on ten-round benchmark scores is within noise relative to Agent0.

The component ablations on Qwen3-4B-Base point the other way at first sight. Removing confirmation (NoConfirm) drops math from 31.82 to 29.80, the largest ablation loss, and below Agent0's 30.01. The two facts are compatible: absorption changes the weights, and an unchecked absorbed model can carry damage forward. A gate that protects a risky construction step can be essential to that system while adding little to a plain loop. NoConfirm's standard deviation (±1.13) is also twice that of the other rows.

### Does rejected experience still teach

Here the evidence is the most careful in the paper. Across 16 donor interventions on four recipients, 8 of the 10 donors that were *weaker* than the root still improved the recipient; their mean donor gain was −1.09 pp and their mean absorption gain +0.71 pp. With the same 64 references, plain supervised fine-tuning on them (Cache SFT) gained 2.08 pp of new successes and lost 2.61, while Recovery gained 2.54 and lost 1.15. Admitting history from rejected rounds raised absorption gain from +0.73 to +1.39 pp, and a matched swap that holds the record count fixed still shows +0.34 to +0.73 pp. These are measured before confirmation, on 1,024 items each.

## Critique

**The probes are graded by the model being replaced.** This is in Appendix A and easy to miss. There is no ground-truth label for screening or confirmation. The root answers each question ten times, the most common answer becomes the label, and a question qualifies only if at least 70% of responses agree. A successor that fixes a mistake the root makes consistently is scored as having broken something.

![An illustrative probe where the root's majority answer is wrong and the successor's correct answer is scored as a loss](/imgs/blogs/heircommit-selection-is-not-learning-3.webp)

The example above is mine, not the paper's, but it follows the stated labeling rule. The consequence is structural: the gate mainly measures retention of answers the current model is already confident about, plus improvement where the root was right in most but not all samples. It cannot reward progress on questions the root gets consistently wrong. The final benchmarks use real answers, so Table 1 is not contaminated, but the meaning of "wins on fresh probes" is narrower than it sounds. The paper also does not say what the "correct target" is for the NLL audit on R-Zero and Agent0. If it is the same kind of consensus label, gate and audit share the bias.

**The guarantee is not the system that ran.** At $\tau_t = 0$ the right-hand side of Theorem 1 equals 1, which bounds nothing; the authors say the zero threshold trades the guarantee for sensitivity. To see what the trade buys, here is my own calculation. With per-probe differences in $[-1, 1]$, Hoeffding gives a failure probability of at most $\exp(-m\beta^2/2)$. For $m = 32$ and a 5% level, $\beta \approx 0.43$, so a certified commit would need a 43-point win. Real paired noise is surely much smaller than this worst case, and a tighter variance-aware bound would lower the number, but no certified run is reported.

![The smallest gate step, the observed lead and the worst-case certified margin on one scale](/imgs/blogs/heircommit-selection-is-not-learning-4.webp)

**The missing ablation is the title's.** The argument for fresh probes is that reusing screening scores is optimistic. Yet no experiment compares HeirCommit against "commit the screening winner if its screening score beats the root". The audit compares against commit-all and random. NoConfirm removes the second check entirely, which shows that *a* check matters, not that an *independent* one does. With $K = 2$ the reuse penalty may well be small.

**Cost and comparison.** Full is charged 123.7 accounting units against 100 for a single-stream native baseline, and Table 1 compares at equal rounds, not equal cost. The separate equal-budget study on Qwen3-4B-Base has Full worst at 0.8 of its budget and best from 1.0 upward. Each Full round takes 8 to 9 hours on two 96 GB GPUs.

**One number I could not reconcile.** The qualitative example reports a confirmation gain of −0.31 pp. With 32 questions and four responses each, flipping one response moves the mean by 1/128, about 0.78 pp, so a value of 0.31 pp does not fit the stated design unless some probes had fewer valid responses or a different pool was used. The paper does not say.

**What would change my mind.** I would take the gate as an established improvement over cheaper alternatives if a run on verified, ground-truth probes showed that confirming on fresh questions commits fewer harmful updates than thresholding the screening score at the same acceptance rate, and if No Recovery then separated from Agent0 by more than seed noise.

## What I would take into my own loop

The portable idea is small and cheap to try: freeze the candidate, score it against the incumbent on data that did not shape it, and roll back the whole training state on failure, optimizer and random generators included. Then keep the candidate's verified solutions anyway.

Two changes I would make. Use externally checkable labels for the probes wherever the domain allows it. And treat the confirmation pool as a consumable: draw new probes each round, since adaptively reusing one pool brings back the optimism the gate was meant to remove. The paper says later rounds get fresh evidence; keep it that way.

For neighboring arguments, see [self-modification is not self-improvement](/blog/paper-reading/ai-agent/self-improvement-claims-matched-budget) on matched budgets, [Waiting for Gödel](/blog/paper-reading/ai-agent/waiting-for-godel-do-self-improving-agents-improve-at-improving) on whether improvement compounds, and the [Huxley-Gödel Machine](/blog/paper-reading/ai-agent/huxley-godel-machine-clade-metric-self-improvement) on choosing a parent by its lineage instead of its own score.

## References

- Haoyi Yang, Kshitij Mishra, Nils Lukas, Salem Lahlou. *Selection Is Not Learning: Choosing Model Futures.* arXiv 2610.22029v1, 2026 (preprint, not peer reviewed). [https://arxiv.org/abs/2610.22029](https://arxiv.org/abs/2610.22029)
- [Darwin Gödel Machine](/blog/paper-reading/ai-agent/darwin-godel-machine-open-ended-self-improving-agents), an archive-based approach to keeping non-best agents alive.
- [Self-Modification Is Not Self-Improvement](/blog/paper-reading/ai-agent/self-improvement-claims-matched-budget)
- [Waiting for Gödel](/blog/paper-reading/ai-agent/waiting-for-godel-do-self-improving-agents-improve-at-improving)
- [Huxley-Gödel Machine](/blog/paper-reading/ai-agent/huxley-godel-machine-clade-metric-self-improvement)
