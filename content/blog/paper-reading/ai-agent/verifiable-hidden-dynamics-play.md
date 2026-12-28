---
title: "Verifiable Hidden Dynamics Play: Solve the Problem First, Then Build the World Around It"
date: "2026-12-28"
publishDate: "2026-12-28"
description: "A Qwen team samples a solvable decision model, computes its reference optimum, then has an LLM wrap it into a tool environment. What that buys, and what the evidence leaves open."
tags: ["paper-reading", "agent", "ai-agent", "reinforcement-learning", "grpo", "rl-environments", "verifiable-rewards", "operations-research", "qwen", "vhd-play"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
paper:
  title: "Verifiable Hidden Dynamics Play: Generating Agentic RL Environments from Solved Mechanisms"
  authors: "Xinjie Shen, Wei Fan, Xudong Guo, Jianhong Tu, Yang Su, Chuqiao Kuang, Yinger Zhang, Lianghao Deng, Dayiheng Liu"
  venue: "arXiv 2609.27321v1, 23 Sep 2026 (technical report, not peer reviewed)"
  url: "https://arxiv.org/abs/2609.27321"
---

> [!tldr]
> - **Claim.** Sample a mathematical decision problem, solve it, and only then let a language model turn it into a stateful tool environment. The reward is arithmetic against a reference computed before the environment existed. No LLM judge.
> - **Result.** 3,300 admitted environments at a reported one to three US cents each. GRPO training of Qwen3.6-35B-A3B on three families moves its mean score on five optimization families from 0.204 to 0.815.
> - **Most interesting finding.** The starting model scores 0.962 when the problem is written out, and 0.231 when it must act step by step, even with every parameter shown.
> - **Where it is thin.** One training run, one evaluation seed, three training families of which one is not covered by the replay check, and small external benchmarks.
> - **Status.** arXiv technical report from Georgia Tech and Alibaba. Not peer reviewed.

## The problem: who says the agent did well?

Reinforcement learning on an agent needs two things for every task. It needs an environment, meaning tools and a state that changes when they are called. It also needs an outcome signal, a number that says how good the whole trajectory was. Writing both by hand is expensive. Generating both with a language model is cheap, but then you have two artifacts that may not agree, and a judge whose own accuracy you have to establish.

Math-question RL has checkable answers but hands the model everything at once.

The paper's proposal, VHD-Play, is to keep the checkable answer and add the interaction. Figure 1 shows the gap they are after on the left and the transfer they report on the right.

![Figure 1 from Shen et al. (2026): on the left, mean written-out and agentic scores for Base (0.962 and 0.204), Qwen3.7-Max and the trained model, with the gap between them marked; on the right, base-to-trained agentic scores for eleven families grouped into in-domain held-out, near-OOD and two far-OOD bands.](/imgs/blogs/verifiable-hidden-dynamics-play-fig1.webp)

## Technique 1: mechanism first, environment second

### Intuition

Think of an escape room. The paper writes down the lock combination and the best possible exit time first, then asks a designer to build a room around them. The designer can decorate freely, but the scoring was fixed before they arrived.

### Mechanism

A **mechanism family** is a type of multi-period decision problem: inventory replenishment, vehicle routing with backlog, a knapsack over several days with one shared budget, a linear program with drifting costs, and so on. Each family has a sampler and a solver that is ordinary code.

For one instance:

1. Sample parameters $\theta$ (demands, prices, capacities).
2. Solve the model $M(\theta)$ with dynamic programming, enumeration, a closed form, or a numerical solver (HiGHS for linear programs, SLSQP for the quadratic ones).
3. Hand $\theta$ and one passage sampled from a corpus of real-world documents to a frozen language model, the **setter**. It writes the scenario, a database, at least ten executable tools, the player's instructions and a default policy.
4. Run the candidate. If it fails to execute or disagrees with the reference, regenerate or reject it.

The paper writes the split as

$$
D(\theta) = (S, \Lambda_\theta, U_\theta), \qquad E(\theta) = \mathrm{Wrap}\big(D(\theta);\, \Omega_\theta, A, T\big)
$$

where $D(\theta)$ is the executable dynamics, $S$ the state space, $\Lambda_\theta$ the transition function, $U_\theta$ the utility function, $E(\theta)$ what the agent actually sees, $\Omega_\theta$ the observation map, $A$ the set of actions (tool calls) and $T$ the turn budget. At each turn $t$:

$$
a_t = \pi(o_{\le t}), \qquad s_{t+1} = \Lambda_\theta(s_t, a_t), \qquad o_{t+1} = \Omega_\theta(s_{t+1}, a_t)
$$

The policy $\pi$ sees only the observations $o$. The parameters stay inside the environment.

![Figure 3 from Shen et al. (2026): panel (a) shows a solved model realized into dynamics and wrapped as an agent-facing interface with a fixed reference scoring the trajectory; panel (b) shows many solved draws plus corpus seeds passing through a frozen setter, admission checks and training.](/imgs/blogs/verifiable-hidden-dynamics-play-fig2.webp)

One detail narrows the "inherited from the same solved model" headline. Appendix C.2 says reusable family dynamics come from the sampler "where available", while the setter writes the dynamics itself for families without a reusable implementation. The reference numbers are always computed by the sampler, but the code that has to agree with them is not always the sampler's. The paper does not list which families fall on which side.

## Technique 2: a score with two solved ends

### The idea

A raw profit of 34 means nothing by itself. It could be excellent or terrible depending on the instance. So the paper computes two anchors before the episode starts: the optimum with full information, and what a fixed lazy policy earns. The score says how far along that segment the agent got.

$$
z_\theta = \big(u^*(\theta),\, u_0(\theta)\big), \qquad r(\pi;\theta) = \mathrm{clip}_{[0,1]}\!\left(\frac{u(\pi;\theta) - u_0(\theta)}{u^*(\theta) - u_0(\theta)}\right)
$$

Here $u(\pi;\theta)$ is the utility the agent's trajectory actually realized, $u^*(\theta)$ is the solver's optimum, and $u_0(\theta)$ is the default policy's value. In the optimization families the default acts on the advertised ("sticker") numbers, splits any shared budget evenly over the horizon and never probes.

### A worked instance

The paper's appendix gives one generated environment in full: a hardware distributor replenishing three components over six days, with one truck of at most six units a day and a setup cost of 37.69 on any day something is ordered. The agent sees a demand forecast. The true demand is hidden until it probes a product.

![Six-day grid for three products comparing forecast stickers with hidden true demand: Servo motor forecast 5,5,5,2,4,1 against demand 6,5,4,2,4,2; Optical encoder forecast 1,5,2,5,1,2 against demand 2,3,3,4,2,2; Thermal unit forecast 3,5,5,5,2,5 against demand 3,6,3,5,4,5. Eleven of the eighteen cells differ.](/imgs/blogs/verifiable-hidden-dynamics-play-1.webp)

Eleven of the eighteen forecast cells are wrong, and the encoder is wrong on five of its six days. A policy that trusts the forecast buys the wrong things early, and the stock then occupies capacity later.

The solver gives a raw default value of 22.74 and a raw optimum of 45.01, a gap of 22.27. The implementation shifts the origin so the stored pair is $u_0 = 0$ and $u^* = 22.27$. Suppose, as an illustration that is not in the paper, a policy realizes a raw value of 34:

$$
r = \frac{34 - 22.74}{45.01 - 22.74} = \frac{11.26}{22.27} \approx 0.51
$$

![A number line for the hardware instance: the default policy at raw value 22.74 scores 0, the solver optimum at 45.01 scores 1, an illustrative policy at 34 scores 0.51, and every value below 22.74 is clipped to 0.](/imgs/blogs/verifiable-hidden-dynamics-play-2.webp)

Two consequences follow. Clipping throws away how badly a policy fails, so losing slightly to the default and going deeply negative both read as 0. And $u^*$ assumes full information, so a policy that pays to look may never reach 1. The paper says so, and notes that sequential stopping and search use hindsight ceilings that no online policy attains.

## Technique 3: admission by replay

Generated code can be subtly wrong, so each candidate is replayed with up to three scripted drivers: the solver's own policy, a greedy policy on the visible values, and a policy that commits nothing. Admission requires three things: the tools execute, the default outcome lands in a sensible region for the family, and the solver's policy reproduces the precomputed optimum within a tolerance.

The held-out audit is clean. Ten environments from each of eight replay-supported families, three drivers, two runs each: 480 executions with no exceptions, all 240 repeated outcomes identical, and no replayed utility above its precomputed optimum.

The word to watch is "supported". Eleven families are reported and eight are replayed.

![A grid of the eleven mechanism families marking which were used for training and which have generated code replayed against the solver reference. Inventory DP and routing are trained and replayed, negotiation is trained but not replayed, six more families are replayed only, and sequential stopping and sequential search are neither.](/imgs/blogs/verifiable-hidden-dynamics-play-3.webp)

Negotiation is one of only three training families, and it is outside the replay audit. Its reference comes from backward induction, so a number exists. What is not reported is any check that the generated negotiation environment can actually produce that number when the reference strategy is played through its tools. This matters for RL specifically: if a generated tool has a loophole, the optimizer is the thing most likely to find it, the failure pattern measured in [ImpossibleBench](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation). 

On yield, the paper reports a mean of 1.41 setter attempts per admission across the pool, with 65.6% admitted on the first. In a separate, unpaired 30-record check, Qwen3.6-35B-A3B as setter preserved the reference on 21 records (70%) at 2.50 attempts each, against all 30 at 1.03 for Qwen3.7-Max. The paper does not state plainly which setter produced the 3,300-environment pool.

## Technique 4: one problem, three presentations

This is the cleanest experiment in the report. The same instance, scored on the same scale, is presented three ways:

- **F, written out.** The full problem is in the prompt, the model has a Python tool, and it returns one answer.
- **I, informed-agentic.** All parameters are shown up front, but the model must act turn by turn through the environment.
- **A, agentic.** The model has to acquire the parameters through tool calls, then act.

![Grouped bars of mean score on five optimization families: written out 0.962 for Base and 0.992 trained; informed-agentic with parameters shown 0.231 and 0.875; agentic with parameters probed 0.204 and 0.815.](/imgs/blogs/verifiable-hidden-dynamics-play-4.webp)

For the base model, going from F to I costs 0.731 points. Going from I to A costs a further 0.027. So the big loss is not about missing information. It is about carrying a plan through changing state, shared constraints and irreversible commitments, when the model could have written code to solve the whole thing at turn one.

The method's name stresses *hidden* dynamics, yet on these five families hiding the parameters explains very little of the base failure. This may be specific to cheap probing: the hardware example describes no charge per probe, and the episode cap is 1,000 turns. The facility location, scheduling and sequential search families, where looking is budgeted or charged, have no informed-agentic arm, and their training gains are much smaller (+0.07 to +0.26).

Training moves (F, I, A) by (+0.030, +0.644, +0.611), closing 84% of the stateful gap with parameters shown and 77% of the full gap from written-out to agentic. The paper's trajectory examples make the change concrete. In a seven-period allocation task, the base model writes "For each period, find best combination", spends 27 of 29 shared-budget units in the first three periods and scores 0. The trained model writes "I need to plan across all 7 periods" and scores 1. The paper labels these pairs illustrative, not failure rates.

A natural suspicion is that training just taught the model to call the code tool, so the authors split each gain into call frequency and improvement within a tool-use stratum.

![Figure 9 from Shen et al. (2026): per-family decomposition of the agentic gain into code-tool adoption shift and within-stratum improvement, averaging +0.030 of +0.443, next to base-versus-trained adoption rates rising from 50.4% to 79.2% pooled over eleven families.](/imgs/blogs/verifiable-hidden-dynamics-play-fig4.webp)

Over eight families, adoption accounts for +0.030 of a +0.443 gain, about 7% (the panel's bars say 7%, its title says 8%). The decomposition is descriptive, since calling code is itself a policy choice, but the gain is clearly not only a change in call frequency.

## How training is set up

The optimizer is GRPO, and the report uses it plainly. For each environment the policy samples 16 retained rollouts (18 attempted), and each rollout's advantage is its score minus the group mean:

$$
A_i = r_i - \frac{1}{G}\sum_{j=1}^{G} r_j
$$

where $r_i$ is the clipped score of rollout $i$ and $G = 16$ is the group size. There is no standard-deviation normalization, no KL penalty and no value model. Each step uses 64 environments, the learning rate is $2 \times 10^{-6}$, and the reported checkpoint is step 34: 2,176 environments and 34,816 scored rollouts. There is one reward per episode, at the end, over episodes that average 59.7 assistant turns.

That is little training for the reported movement. The authors read it as capability elicitation, and the small KL divergence between trained and base policies (0.089 nats per assistant token on held-out states) is consistent with that.

## Results

### Generated families

Training used inventory DP, routing and negotiation. The other eight families are unseen.

| Family | Band | Base | Trained | Gain |
|---|---|---|---|---|
| Inventory DP | trained, held out | 0.449 | 0.912 | +0.463 |
| Routing | trained, held out | 0.148 | 0.866 | +0.718 |
| Negotiation | trained, held out | 0.047 | 0.555 | +0.509 |
| Knapsack | near-OOD | 0.117 | 0.843 | +0.726 |
| Linear programming | near-OOD | 0.143 | 0.661 | +0.518 |
| Quadratic programming | near-OOD | 0.162 | 0.795 | +0.633 |
| Sequential stopping | far-OOD | 0.350 | 0.767 | +0.417 |
| Sequential search | far-OOD | 0.310 | 0.376 | +0.066 |
| Facility location | far-OOD, probe budget | 0.390 | 0.646 | +0.256 |
| Scheduling | far-OOD, probe budget | 0.522 | 0.607 | +0.085 |
| Scheduling (tardiness) | far-OOD, probe budget | 0.390 | 0.537 | +0.147 |

The headline 0.204 to 0.815 is the mean over the five families that exist in both written-out and agentic form: two training families and the three near-OOD ones, which are also the ones that gain most. It leaves out negotiation, which was trained on and ends at 0.555. Averaging the table's eleven rows myself gives roughly 0.28 to 0.69, and the eight unseen families alone gain about 0.36 on average. Neither is as large as the headline.

### Scale

The team also grew the knapsack family from 6 items over 5 periods to 11 over 11, using a frozen copy of the base model as setter and training a separate checkpoint at each size.

![Figure 5 from Shen et al. (2026): knapsack scores for Base and a separately trained checkpoint at four sizes, with gains rising from +0.41 at 6 by 5 to +0.86 at 11 by 11.](/imgs/blogs/verifiable-hidden-dynamics-play-fig3.webp)

Base falls from 0.432 to 0.085 as size grows, while the scale-matched checkpoints go from 0.843 to 0.946. So a 35B setter can build problems it cannot itself navigate, and they remain learnable. It is not a closed self-improving loop: the setter never changes, and each size gets its own training run and is tested only at that size.

### External benchmarks

| Benchmark | Base | Trained | Qwen3.7-Max |
|---|---|---|---|
| BFCL V4, mean of ten interaction cells | 61.25 | 64.08 | not reported |
| TravelBench plan score | 0.700 | 0.794 | 0.891 |
| E-Commerce Bench mean ending balance, 365 days | 54,294 | 182,844 | 165,224 |

The storefront result is the eye-catching one: 3.4 times the base balance, and all five runs finish, against one bankruptcy in five for Base. It rests on five runs per model, on a benchmark from an overlapping set of authors. TravelBench here is 20 English tasks. The BFCL gain is 2.84 points with no error bars.

The paper also runs a matched control against EnvScaler, an environment-first pipeline where an LLM writes the program first and the checklist validators second. With the same starting checkpoint, 2,200 records and 34 GRPO steps, the EnvScaler-trained model lands at 58.56 on the BFCL mean (below Base), 0.753 on TravelBench and 52,661 on the storefront. This comparison changes the data source, the reward, and the task domain all at once, so it cannot say that construction *order* is what caused the difference.

## What is load-bearing, and what may not transfer

The pipeline needs a mathematical model with a cheap solver. Operations research supplies many; fixing a bug or negotiating with a person does not come with one. The external results are the only evidence that skills learned on solvable mechanisms carry over. [LFM3's training inside real harnesses](/blog/paper-reading/ai-agent/lfm3-rl-inside-agent-harnesses) takes the opposite trade: realistic environments, with more work spent keeping the reward honest.

## Critique

**Strong.** Fixing the reward before the environment exists removes one class of judge error, and the F, I, A design is a comparison other teams could copy tomorrow.

**Weak or untested.**

- One training run and one evaluation seed for the generated families. No interval on any score.
- No ablation separates the solver-derived reward from the information-hiding interface. The authors say this themselves.
- No ablation of the corpus grounding, so its contribution to transfer is unknown.
- Replay checks agreement along three scripted paths. It does not search for paths where an agent can score without solving. The audit's "no utility above the optimum" covers only those paths, and the trained policy's rollouts are not audited the same way. This is the same gap discussed for [promotion gates in self-improvement](/blog/paper-reading/ai-agent/statistical-gates-for-self-improvement): a check is only as good as what it was run against.
- The report does not mention released code or environments.

**What would change my mind.** I would treat the general claim as established if (1) three or more training seeds keep the eight unseen families clearly above Base with intervals, (2) an audit replays the trained policy's highest-scoring negotiation and inventory trajectories against an independent simulator and finds no exploit, and (3) a control trains on the same VHD-Play scenarios with parameters revealed. If (3) matches the full result on external benchmarks, then stateful practice is the ingredient and the hidden part is incidental.

## References

- Shen, Fan, Guo, Tu, Su, Kuang, Zhang, Deng, Liu. [Verifiable Hidden Dynamics Play: Generating Agentic RL Environments from Solved Mechanisms](https://arxiv.org/abs/2609.27321). arXiv 2609.27321v1, 2026. Technical report, not peer reviewed.
- Related: [ImpossibleBench: how often coding agents cheat](/blog/paper-reading/ai-agent/impossiblebench-measuring-llm-test-exploitation).
- Related: [LFM3: running RL inside real agent harnesses](/blog/paper-reading/ai-agent/lfm3-rl-inside-agent-harnesses).
- Related: [Statistical gates for self-improvement](/blog/paper-reading/ai-agent/statistical-gates-for-self-improvement).
