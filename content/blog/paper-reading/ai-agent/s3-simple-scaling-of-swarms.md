---
title: "s3: Swarms That Learn When to Talk, and How Much of That the Evidence Shows"
publishDate: "2026-12-28"
date: "2026-12-28"
description: "A close reading of s3, which trains asynchronous LLM swarms with a shared team reward: what emerges from RL, what came from scripted demonstrations, and how a small public reproduction behaves."
tags: ["paper-reading", "agent", "ai-agent", "multi-agent", "reinforcement-learning", "swarm", "s3", "grpo", "llm"]
category: "paper-reading"
subcategory: "AI Agent"
author: "Hiep Tran"
featured: true
readTime: 14
image: ""
excerpt: "Four small models share one policy and one team reward, and learn when to message each other. The aggregation result is strong. The exploration result needs a closer look."
paper:
  title: "s3: Simple Scaling of Swarms via Cooperative Multi-agent RL"
  authors: "Kunal Jha, Gonçalo Faria, Shuyue Stella Li, Scott Geng, et al. (University of Washington, Allen Institute for AI)"
  venue: "arXiv preprint 2611.08615v2 (2 December 2026), not peer reviewed"
  url: "https://arxiv.org/abs/2611.08615"
---

> [!tldr]
> - **Claim:** copies of one small model, with no leader and no roles, can learn by reinforcement learning when to message each other, when to read, and how to split work.
> - **Strongest result:** on a task where each agent holds one private number, four-agent teams reach 93% success against 35% for imitation of successful teams and 13% for per-agent reward.
> - **Weaker result:** on a maze-exploration task, the headline "up to 9.4 points over best-of-N" does not survive the paper's own multiple-testing correction. Most of the gap to the no-messaging control exists before RL starts.
> - **Cheap reproduction:** a Hugging Face post reruns the number task. Its roughly $50 walkthrough reached 60.9% held-out success, well below the paper's 93%.
> - **Status:** preprint, one training run per condition, models of 0.6B and 1.7B parameters.

Most multi-agent LLM systems are organized by hand. An orchestrator splits the task, or agents debate in fixed rounds, or each gets a job title. [s3](https://arxiv.org/abs/2611.08615) asks what happens if you remove all of that and train the model to organize itself. A team is $N$ copies of one policy. Each agent works on its own copy of the task, at the same time as the others, and can send a message or read its inbox whenever it likes. The whole team gets one reward.

![Figure 1 from Jha et al. (2026): prior multi-agent harnesses with a controller or a leader, next to the s3 swarm with no fixed roles, asynchronous execution and a shared team reward](/imgs/blogs/s3-simple-scaling-of-swarms-fig1.webp)

"Scaling" has a specific meaning here: train with four agents, then run the same weights with up to sixteen.

## The bar a swarm has to clear

Running more agents helps even if they never speak. If one attempt succeeds with probability $p$, then $N$ independent attempts with a checkable answer succeed with probability

$$
P_{\text{search}}(N) = 1 - (1-p)^{N}
$$

At $p = 0.4$, four independent attempts already succeed about 87% of the time. So a swarm that beats a single agent has shown nothing about cooperation. It has to beat **best-of-N** (run $N$ solo agents, count a win if any one wins) at the same token budget. We covered the same trap in [Towards a Science of Scaling Agent Systems](/blog/paper-reading/ai-agent/towards-a-science-of-scaling-agent-systems).

The paper uses two tasks that sit at opposite ends.

**Information aggregation.** Each agent gets one private integer from 1 to 99, written in English. Someone on the team must submit all the numbers, sorted, with duplicates kept. No agent can do this alone, so communication is required.

**Decentralized exploration.** Each agent walks its own copy of a tree-shaped maze with three doors per junction. One of 27 deepest rooms is the exit, and the first agent to reach it wins for the team. Any agent can solve it alone, so communication only helps if it reduces repeated work.

For aggregation the difficulty grows with team size. If each of the $N-1$ transfers into a given agent (send, read, record correctly) succeeds independently with probability $q$, then that agent has everything with probability $q^{N-1}$. A union bound over the possible recipients gives the paper's Equation 4:

$$
P_{\text{coord}}(N) \le \min\left(1,\; N q^{N-1}\right)
$$

With $q = 0.9$, one particular agent has all the information 73% of the time when $N = 4$ and 21% of the time when $N = 16$. The bound itself is capped at 1 here, but the exponential in $N$ is the point: bigger teams need more reliable exchange.

## Technique 1: an asynchronous swarm that can be interrupted

**Problem.** If agents move in lockstep rounds, a discovery waits for the slowest teammate. If one agent generates a very long response, others cannot react to anything until it finishes.

**Analogy.** Think of an office chat with a badge on the inbox icon. You are told a message is waiting and from whom. You decide when to open it.

**Mechanism.** Each agent has `message(to, text)`, `read_messages()` and a notification check. Generation is requested from the inference server in chunks of at most 1,024 tokens. When a message arrives while an agent is generating, the harness waits for the current chunk to end, appends a notification as a tool output, and lets the agent continue from exactly where it stopped. A notification carries counts, never content:

```json
{"unread_by_sender": {"agent_17": 1},
 "notice": "You have 1 unread message from agent_17. ..."}
```

An agent that ends a response without a tool call goes idle and spends no tokens until another message wakes it. Each agent has a budget of 8,192 work tokens (plus 1,024 for the final answer in aggregation). Teammate names are sampled from `agent_1` to `agent_64` and shown in shuffled order, so the policy cannot learn "agent_1 is the leader".

**When it fails.** The interruption has a cost early in training. In the paper's trace analysis at update 5, 37 to 42% of agents whose first turn was interrupted by a teammate's notification never sent anything, against 11 to 13% of the others. They read, got absorbed in the inbox, and forgot to share their own number.

![An illustrative aggregation episode: four agents each hold one private number, broadcast once, and the team submits the sorted list, earning a reward of 0.875 after spending half the token allowance](/imgs/blogs/s3-simple-scaling-of-swarms-1.webp)

## Technique 2: one reward for the whole team

**Problem.** What counts as team success, and how do you stop the team from paying for useless chatter without adding a rule about messaging?

**Mechanism.** Let $S \in \{0,1\}$ be team success, which is 1 if at least one agent reaches the correct answer. With $\tau_i$ the number of tokens agent $i$ generated, $L$ the per-agent allowance, $N$ the team size and $\lambda = 0.25$:

$$
R = S\left(1 - \lambda \min\left(1,\; \frac{\sum_{i=1}^{N} |\tau_i|}{NL}\right)\right)
$$

There is no bonus and no penalty for messages. Communication is priced only through the tokens it costs.

**Worked example.** Four agents with $L = 9{,}216$ have $NL = 36{,}864$ tokens. A team that succeeds after generating 18,432 tokens gets $1 \times (1 - 0.25 \times 0.5) = 0.875$. A failed team gets 0, however little it spent, so quitting early never pays. And because $\lambda < 1$, any success beats any failure.

Team success is the maximum, not the sum, so bigger teams do not look better by construction. The cost is a fraction of the team budget, so it is comparable across sizes, and it is charged only on success.

## Technique 3: compare whole teams, not individual agents

**Problem.** In cooperative multi-agent RL, the hard question is credit assignment: which agent's which token caused the win? Methods such as counterfactual baselines try to estimate that.

**Analogy.** Skip the question. Run the same exam with eight separate study groups and reward everything the better groups did.

**Mechanism.** For each problem, sample $G = 8$ independent team attempts, each with its own names, histories and message board. Every token generated by every member of team $g$ gets the same advantage:

$$
A_g = \frac{R_g - \bar{R}}{\sigma_R + \epsilon}
$$

Here $R_g$ is team $g$'s reward, $\bar{R}$ and $\sigma_R$ are the mean and standard deviation over the eight teams, and $\epsilon = 10^{-8}$. This is the group-relative advantage of GRPO with the team, not the single response, as the unit being compared. Behavior that separates winning teams from losing ones gets reinforced. Behavior common to both cancels out.

**Worked example.** Suppose the eight rewards are 0.875, 0.900, 0, 0, 0.850, 0, 0.925 and 0. The mean is 0.444 and the (population) standard deviation is 0.444. The winners get advantages of +0.97, +1.03, +0.91 and +1.08, and each loser gets -1.00. A winning team's fourth agent who produced a wrong answer still gets the positive number.

![Bar chart of eight team rewards on one problem and the signed advantage each team receives, shared by all of its agents](/imgs/blogs/s3-simple-scaling-of-swarms-2.webp)

The policy-gradient term averages within each team and then across the set of teams $B$, so talkative teams do not get more weight:

$$
L_{PG}(\theta) = -\frac{1}{|B|}\sum_{g \in B} \frac{1}{|T_g|}\sum_{t \in T_g} m_t\, \rho_t\, A_g
$$

$T_g$ is the set of tokens team $g$ sampled. $\rho_t = \pi_\theta(a_t \mid c_t) / \mu(a_t \mid c_t)$ is the ratio of the token's probability under the current policy to its probability under the policy $\mu$ that generated it (rollouts may lag by up to four updates). The mask $m_t = \mathbb{1}[0.2 \le \rho_t \le 5.0]$ drops tokens whose probability has moved too far. Tool results and teammates' messages are context only, never training targets, so no agent learns to imitate another agent's text.

**When it fails.** Noise. One agent's share of the outcome shrinks as the team grows, so its training signal gets weaker. A group where all eight teams get the same reward contributes zero gradient.

For the exploration task there is one extra correction. Inference ran in FP8 and training in BF16, so $\mu$ and $\pi_\theta$ differ, and the authors add score centering (with 32 sampled tokens per context) to remove the bias that the masking introduces.

## What the results show

Training uses four agents for 200 RL updates. Evaluation uses 32 held-out problems and six evaluation seeds per task. The controls ablate one ingredient each.

### Information aggregation: a clear win

| Method (4 agents) | Success before RL | Success after 200 updates |
| --- | --- | --- |
| s3 (team reward) | 1.6% | 93.2% |
| Imitate successful teams (online SFT) | 1.6% | 34.9% |
| Reward each agent for its own answer | 1.6% | 12.5% |

The gap is large and the comparisons survive correction. This starts from the base model, with no demonstrations, so the protocol (with the caveat that the prompt shows one example broadcast) comes out of RL. The paper's trace analysis shows teams moving from agents that never send, through repeated broadcasting, toward one broadcast per agent. In updates 181 to 200 the average is 4.19 broadcasts and 0.03 direct messages per four-agent team.

![Figure 6 from Jha et al. (2026): communication structure over training, the share of agents reading before sending, and exploration success by which door leads to the exit](/imgs/blogs/s3-simple-scaling-of-swarms-fig3.webp)

The individual-reward control is the most instructive one. Sending your own number only helps others, so each agent is better off waiting. Agents increasingly read before they send, and many stop sending altogether. That is a public goods dilemma, and the shared reward removes it.

The same weights also hold up at larger sizes. At eight agents, s3 is more than 20 times as successful as online SFT (the abstract says over 25 times). At twelve it is down to about 18 points above both controls, and at sixteen every method struggles.

![Figure 5 from Jha et al. (2026): held-out success and token efficiency across swarm sizes for both tasks, with swarms trained at four agents](/imgs/blogs/s3-simple-scaling-of-swarms-fig2.webp)

## The exploration result needs a closer look

The abstract says that in exploration, communicating agents "reduce repeated work by nearly 50% and outperform best-of-N by up to 9.4 percentage points". Here is what sits under that sentence.

**The 9.4-point figure does not survive correction.** At four agents, s3 gets 89.6% and solo-trained best-of-four gets 80.2%. Appendix Table 9 marks this significant before Bonferroni correction and not after. The comparison that does survive is at six agents, about 7.3 points. The abstract quotes the larger number without saying so. At one agent the swarm policy is 8.3 points worse than the solo one, and at eight and above the two are within about two points, with the measured token efficiency favoring solo.

**Exploration starts from scripted demonstrations.** Before RL, both learners are fine-tuned for 50 updates on traces from scripted depth-first explorers. The team version broadcasts a claim ("I'm checking the branch from R1203 through R4410"), reports exhausted branches, and prefers unclaimed doors. That is a hand-designed protocol. The trace analysis says the fine-tuned teams keep those two message templates and stay flat on its communication measures during RL.

This also explains where the gap comes from. Appendix Table 7 gives success before and after RL at four agents:

| Exploration, 4 agents | Before RL | After RL |
| --- | --- | --- |
| s3 (team reward) | 84.9% | 89.6% |
| Swarm, individual reward | 84.9% | 90.6% |
| Swarm, messaging removed | 69.8% | 70.3% |
| Solo-trained, best-of-4 | 81.8% | 80.2% |

![Grouped bars of exploration success before and after RL: the gap between the team swarm and the no-messaging swarm is mostly present before RL](/imgs/blogs/s3-simple-scaling-of-swarms-3.webp)

The paper reports that removing messages lowers success by 19 points (89.6 against 70.3). About 15 of those points (84.9 against 69.8) are present before any RL. The no-messaging control starts from the same checkpoint that was fine-tuned on messaging traces, then has its tools and messaging prompt removed. It ends about 10 points below solo best-of-four. So the control is probably handicapped, and 19 points overstates what learned communication adds. RL itself added 4.7 points to the swarm.

The individual-reward swarm also matches the team-reward one (90.6 against 89.6, no significant difference). Any agent can reach the exit and be rewarded, so there is no dilemma to remove, and the maze is not evidence for the shared reward.

**Without demonstrations, the advantage vanishes.** Starting from the base model, the swarm reaches 13.5% against 15.1% for solo best-of-four. The difference is not significant.

The mechanism behind the communication benefit is still a nice finding. Every agent sees doors listed in the same order, so agents with similar habits crowd into the first door. Without messages, teams do worse when the exit is behind the second door and far worse behind the third. With claim messages, success is about flat across the three.

![Schematic of the maze: without messages all four agents crowd the first listed door, with claim messages they spread across the three doors](/imgs/blogs/s3-simple-scaling-of-swarms-4.webp)

## A cheap reproduction, and what it does not reproduce

Hugging Face published [Swarms, Flocks, Gangs](https://huggingface.co/blog/training-swarms) (Burtenshaw and Rasul, 26 November 2026), a company post that is not peer reviewed. It reruns only the aggregation task, with a shared Qwen3-0.6B, eight team attempts per problem and the same reward.

It contains two different runs, and they are easy to mix up.

| Run | Updates | Hardware | Result |
| --- | --- | --- | --- |
| Their original experiment | 75 | 1 trainer + 7 rollout H200s | training success 6.6% to 82.3%; 26 of 32 held-out |
| Public TRL walkthrough | 50 | 2 GPUs, about 4.8 hours | 60.9% held-out |

The post's introduction puts the example at about five hours on two H200s, roughly $50, while the walkthrough section says TRL's run took about 4.8 hours on two H100s. Either way, the cheap run is the 60.9% one, not the 82% one. To get closer to the original they suggest 75 updates and twice the teams per update, about three times the rollouts.

The 75-update run is useful as an independent look at the middle of the learning curve. Generated tokens per team fell 37.4% (about 12,800 to 8,000) while messages per team rose from 3.48 to 6.28, mostly broadcasts. Only 18% of teams had converged to one broadcast per agent. That is consistent with the repeated-broadcast phase in the paper's Figure 6, so a short run stops before the clean protocol appears.

## Critique

**What is strong.** Matched trajectories and allowances, a solo learner trained with the same RL budget, ablations for reward, messaging and pretraining, and an appendix that openly reports the Bonferroni failure. The aggregation result is large. Late in training 71% of the remaining failures are teams that had every number and still submitted a wrong one, so communication is mostly solved there.

**What is weak.**

- **One training run per condition.** The six "seeds" are evaluation seeds on 32 problems. The t-tests measure sampling noise in evaluation, not whether a second training run would land in the same place. The authors list the single training run among their limitations.
- **Small, synthetic tasks.** In aggregation, beating a solo agent is automatic.
- **"No predefined organization" fits one task better than the other.** It holds for aggregation. Exploration inherits claim-and-report behavior from a script.
- **Some numbers do not line up neatly.** The trace appendix reports the individual-reward exploration teams as not improving (-0.7 points within the same maze, comparing updates 1 to 50 with 151 to 200), while Table 7 shows a 5.7-point held-out gain over their starting checkpoint. Different windows and samples may explain it, but the paper does not say.
- **Trust in messages.** Reports sent after a full check of a branch were never false. When the sender had seen at most half the branch, the reported branch contained the exit 13% of the time. Teams where an agent read a false report about the exit's branch succeeded 61% of the time against 89% otherwise.

**The missing experiment** is a no-messaging control fine-tuned only on solo demonstrations but trained with the team reward. That separates the value of the team objective from the damage of removing tools from a tool-trained policy.

**What would change my mind** on the exploration claim: several independent training runs where an RL-only or minimally demonstrated swarm beats solo best-of-N at matched tokens, with the difference surviving correction, and a communication protocol that is not the one in the demonstrations.

For related evidence on when more agents help, see [Full visibility makes agent swarms converge prematurely](/blog/paper-reading/ai-agent/full-visibility-makes-agent-swarms-converge-prematurely) and [Why do multi-agent LLM systems fail?](/blog/paper-reading/ai-agent/why-do-multi-agent-llm-systems-fail-mast).

## References

- Jha, K. et al. (2026). s3: Simple Scaling of Swarms via Cooperative Multi-agent RL. arXiv preprint 2611.08615v2. [https://arxiv.org/abs/2611.08615](https://arxiv.org/abs/2611.08615)
- Burtenshaw, B. and Rasul, K. (2026). Swarms, Flocks, Gangs: How to build, train, and evaluate multi-agent systems. [https://huggingface.co/blog/training-swarms](https://huggingface.co/blog/training-swarms)
- [Scaling inference compute with teams of coding agents](/blog/paper-reading/ai-agent/scaling-inference-compute-with-teams-of-coding-agents)
- [Anthropic's evidence from scaling agents](/blog/paper-reading/ai-agent/anthropic-evidence-from-scaling-agents)
