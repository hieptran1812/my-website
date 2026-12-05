---
title: "Kaggle Santa 2020, the Candy Cane Contest: when LightGBM on replays beat reinforcement learning"
date: "2026-12-03"
publishDate: "2026-12-03"
description: "A synthesis of the Santa 2020 writeups: a two-player, decaying, 100-armed bandit where the top two agents were LightGBM models trained on leaderboard replays to predict each machine's hidden threshold, why one competitor's RL agent finished 523 rating points behind his own gradient-boosted one, and how 4th place treated the game as poker."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "multi-armed-bandit", "lightgbm", "quantile-regression", "opponent-modeling", "exploration-exploitation"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 23
---

> **TL;DR.** Santa 2020 (December 8, 2020 to February 1, 2021, 792 teams) put two agents in front of the same 100 candy cane machines for 2,000 rounds. Every machine had a hidden payout threshold, and every pull by either player shaved 3% off it. The winner, **nagiss**, and the runner-up, **kibuna**, both used **LightGBM trained on thousands of leaderboard replays** to predict each machine's hidden threshold, then pulled the best one greedily. The clearest evidence in the whole competition comes from kibuna's own table: his reinforcement learning agent peaked at **997.9**, his LightGBM quantile agent at **1521.1**. **The lesson:** when replays hand you the hidden state as a label, a regression model beats a policy you have to discover by trial and error. Learn the state, then act on it.

![The approach strip for Santa 2020: five families from Rules to Hybrid, with Imitation lit because the winner learned from leaderboard replays](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-1.webp)

A note on the lit box. The strip has no "supervised learning" slot, and nobody in the top four cloned anyone's actions. Imitation fits in its wider sense: the agent's intelligence was learned offline from other people's leaderboard games, not from self-play and not from hand-tuned rules.

Kaggle's Santa competition is usually an optimisation puzzle (the [Santa 2024 perplexity puzzle](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions) is a typical one). In 2020 it became a simulation.

## The game in 60 seconds

![Game card: a 10 by 10 grid of machines with hidden thresholds, both players' last pulls marked, and an inset showing a threshold of 80 halving after 23 pulls](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-2.webp)

Picture 100 vending machines and two kids with 2,000 coins each. Each machine has a hidden threshold drawn uniformly from 0 to 100 and pays a candy cane with probability about threshold over 100. Every coin, by either kid, makes that machine 3% stingier for good. Each kid sees which machine the other used last round, but not whether it paid. More candy after 2,000 rounds wins.

The inset of the game card shows the decay: a machine at threshold 80 drops to 59.0 after 10 pulls and below half (39.7) after 23, and the opponent is draining the same machines you are.

As a [Markov decision process](/blog/machine-learning/reinforcement-learning/markov-decision-processes), seen from one player:

| Element | Santa 2020 |
| --- | --- |
| Hidden state | 100 thresholds $\theta_i$, each initially uniform on 0 to 100, multiplied by 0.97 after every pull of machine $i$ by either player |
| Observation | your own total reward, and both players' last actions; never the opponent's rewards |
| Action | one of 100 machines per round |
| Reward | a candy cane with probability about $\theta_i / 100$ at the moment of the pull |
| Horizon | 2,000 rounds per player |
| Win condition | more candy canes than the opponent; the ladder ignores the margin |
| Budget | 0.25 s per step plus a 60 s overage pool; 100 MB submission |

The ladder is the series' shared one (see the orientation post, *How Kaggle simulation competitions work*): a Gaussian skill rating starting at $\mu_0 = 600$, and **the margin of victory ignored**. The competition drew 792 teams, 919 competitors and 24,724 submissions; the prize was Kaggle merchandise for the top five, plus medals.

## What made it hard

**The state is hidden, but it leaks.** Your own pulls give you a noisy reading of a machine. The opponent's pulls give you a second reading for free: if they keep pulling machine 37, they are probably getting paid there. You only see their actions, but actions are a function of their private rewards, so the actions carry that information.

**The resource is shared and depleting.** In a classic [explore versus exploit](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension) bandit, a good arm stays good forever. Here a good arm is a race: the moment you find a generous machine, the opponent can see you found it, and both of you start draining it. kibuna put it bluntly: "The goal is not to get as many reward as possible, but to get more reward than opponent's."

**The outcome is noisy.** Dmitriy Guller (4th) measured it: the standard deviation of the gap between the actual and the expected score difference was 26.5 candy canes. With that noise, an agent that expects to finish 10.5 candies ahead wins only 65.4% of the time ($\Phi(10.5 / 26.5)$, which I recomputed as 0.654). Small strength gaps are invisible in a few games.

![P(win) against expected margin, an S-curve through 50% at zero; expecting to finish 10.5 candies ahead wins only 65.4% of games, and even a 26.5-candy edge wins 84.1%](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-13.webp)

The most important practical fact was a data fact. Kaggle exposed an API for downloading episode replays, and as toshi_k (9th) noted, "We can see the true value of `threshold` at each round in the response of API." The hidden state was hidden only during the game. Afterwards, it was a label.

## Scorecard

| Rank | Team | Family | Key idea | Source |
| --- | --- | --- | --- | --- |
| 1 | nagiss (1536.2) | Imitation: supervised LightGBM + greedy | Two LightGBM models predict each machine's initial threshold from 10 features, one trained with a built-in optimism; blend shifts from optimistic to plain over the game; pull the argmax | [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/218453), [notebook](https://www.kaggle.com/nagiss/imaginary-rudolph-prize-solution) |
| 2 | kibuna (1534.5) | Imitation: LightGBM quantile regression | 20k to 30k replays from top teams; predict the 60th percentile of the threshold before step 750 and the 65th after | [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221030) |
| 3 | Coffee Candy (Shane, Yijia) (1531.0) | Hybrid: threshold models + RL | About 45k replays; LSTM and tree threshold estimators, plus SEED RL policies with V-trace; which family produced the best submission is not stated | [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/220634) |
| 4 | Dmitriy Guller (1524.1) | Hybrid: Bayesian + opponent model | Exact posterior from own pulls, an LSTM estimating the opponent's posterior, and deliberate deception | [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216536) |
| 5 | (⊙﹏⊙) (1485.4) | not stated | Only a member's pre-merge rule agent is described | no team writeup; member's agent: [post](https://www.kaggle.com/competitions/santa-2020/discussion/217537), [repo](https://github.com/a-pedram/kaggle-mab) |
| 6 | woody285 (1484.2) | not stated | | no writeup |
| 7 | Xrc (1476.0) | not stated | | no writeup |
| 8 | TBD (1474.4) | not stated | | no writeup |
| 9 | toshi_k (1449.4) | Imitation: LightGBM quantile regression | 32 features, quantile 0.65; the loss alone was worth 136 points over MSE | [writeup](https://www.kaggle.com/competitions/santa-2020/writeups/toshi-k-9th-place-solution), [repo](https://github.com/toshi-k/kaggle-santa-2020) |
| 10 | Kun Hao Yeh (1441.2) | RL self-play, trained as supervised regression | A small MLP predicts every arm's expected reward each step, trained only on games against itself | [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/220525) |
| 16 | pure self-play RL team | RL self-play | GPU-vectorised environment, a set-structured network, A2C and AWAC, zero-sum expected-value reward | [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217020) |

The top three finished within 5.2 rating points of each other: with the noise above, read them as a tie between approaches that all predicted the hidden threshold. Then there is a cliff: 4th sits at 1524.1 and 5th at 1485.4, a 38.7-point drop, bigger than the whole spread from 5th to 8th (11.0 points). Six of the top ten published a writeup; ranks 6, 7 and 8 did not, and the 5th-place team has only a member's description of his own earlier agent.

### The techniques, side by side

![Technique matrix: rows are techniques, columns are teams from 1st to 16th; the replay-trained threshold model row is filled for 1st, 2nd, 3rd and 9th, and only 4th place has a model of the opponent's belief](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-7.webp)

Read the matrix row by row. The purple row is the competition in one line: four of the six top-ten writeups trained a model on downloaded replays to predict the hidden threshold, and the "greedy argmax" row shows what they did with it. Two rows are almost empty, and they are the interesting ones. Only Guller modelled what the opponent believed; only three entries spent reward on deception on purpose. Self-play shows up at 3rd, 10th and 16th, and in none of them is it clearly the reason for the finish. A "?" means the writeup does not say, not that the team skipped it. Every technique in the matrix gets its own explanation below, in the section of the team that used it best.

## The winning solution, explained

### Intuition: stop learning a policy, learn the hidden number

Every decision reduces to one question: which machine has the highest current threshold? Knowing the 100 thresholds, the right play is nearly trivial. The hard part is the estimate, not the policy.

So nagiss did not train an agent to play. He trained a model to answer the question and made the agent a one-line argmax. The replays supplied, for every step of every game, the true threshold of every machine alongside everything a player could observe: a supervised regression dataset. The game had quietly become a tabular problem.

### Mechanism

![The winning pipeline: 3,000 replays become one row per step and machine, two LightGBM models, a blend that shifts over the game (drawn as a straight line between the two endpoints the writeup gives), then decay and argmax](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-4.webp)

**Data.** The logs of 3,000 games fetched through the replay API. Each row is one (step, machine) pair with its features; the target is that machine's initial threshold.

**Features.** Ten per row, and most of them are about the opponent:

1. the current step;
2. how many times the opponent chose this machine twice in a row;
3. how many distinct machines the opponent has tried so far;
4. the maximum of feature 8 across all machines;
5. a Gini coefficient measuring how concentrated the opponent's choices are;
6. how many times I chose this machine;
7. the expected threshold computed from my own pulls and rewards only;
8. how many times the opponent chose this machine;
9. the same count, with each pull corrected by ${1/0.97^n}$ for the decay at the time of choice;
10. steps since the opponent last chose this machine.

Feature 7 is the textbook bandit estimate. Everything else is the opponent leaking. Repeat pulls (feature 2) are the sharpest leak: nobody pulls a machine twice in a row unless the first pull paid.

**Two models.** Model A is plain regression with RMSE loss: an exploitation estimate. Model B also uses RMSE, but on a transformed target, ${1.02^{\theta}}$, and converts its output back with $\log_{1.02}$. That transform punishes underestimates harder than overestimates, so model B is deliberately optimistic. Optimism is exactly what exploration needs: it makes untried machines look slightly better than their average, so the agent tries them.

**Blend.** At the start of an episode, nagiss mixed the two predictions in the ratio $-0.2 : 1.2$, more optimistic than model B alone. At each step the weight on model A rises, ending at ${1 : 0}$. The writeup gives only the endpoints, not the shape of the schedule. The logic is clean: explore when there are many rounds left to cash in what you learn, exploit when there are not.

**Act.** Multiply each blended initial-threshold prediction by ${0.97^{n}}$, where $n$ is the machine's total pull count, to get its current threshold, and pull the argmax.

### How much optimism is "a little"?

![For an untried machine with a uniform prior, plain RMSE estimates 50, the 1.02 transform 58.15, and the 60th and 65th percentiles 60 and 65](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-5.webp)

nagiss gave a worked example, and I recomputed it. For a machine nobody has pulled, the threshold is uniform on 0 to 100, so plain RMSE predicts the mean, 50. Model B predicts

$$\log_{1.02}\left(\frac{1}{101}\sum_{k=0}^{100} 1.02^{k}\right) \approx 58.15.$$

The figure puts that next to the other top teams' choices on the same axis. kibuna and toshi_k reached the same place by a different road: quantile regression. Predicting the 60th or 65th percentile of the threshold instead of its mean is optimism with a dial. On an untried machine, those quantiles sit at 60 and 65. Three independent top-ten teams built exploration into the **loss target**, not into the policy. None of them used an epsilon or a UCB bonus at decision time.

### A toy version

The snippet below is an illustrative toy written for this post, not nagiss's code (his real notebook is linked in the scorecard). It replaces the learned model with the exact Bayesian posterior that 4th place described, so you can see what the three optimism devices do to the same evidence.

```python
# Illustrative toy, not any team's code: one machine's hidden threshold, three ways to estimate it.
import math
from statistics import NormalDist

THR = range(101)                      # initial threshold is uniform on 0..100
DECAY = 0.97

def p_reward(thr, n_prior_pulls):
    # reward probability as 4th place wrote it: ceil(thr * 0.97^n) / 101
    return math.ceil(thr * DECAY ** n_prior_pulls) / 101

def posterior(my_results):
    """my_results: list of (pulls_before_this_one, reward 0/1) for MY pulls only."""
    post = [1 / 101] * 101
    for n, r in my_results:
        post = [p * (p_reward(t, n) if r else 1 - p_reward(t, n)) for p, t in zip(post, THR)]
        z = sum(post)
        post = [p / z for p in post]
    return post

def mean(post):            return sum(p * t for p, t in zip(post, THR))
def optimistic(post, b=1.02): return math.log(sum(p * b ** t for p, t in zip(post, THR)), b)
def quantile(post, q):
    c = 0.0
    for p, t in zip(post, THR):
        c += p
        if c >= q:
            return t

for label, hist in [("never pulled", []),
                    ("me: hit, hit, miss", [(0, 1), (1, 1), (2, 0)]),
                    ("me: miss", [(0, 0)])]:
    post = posterior(hist)
    print(f"{label:20s} mean={mean(post):5.1f}  1.02-optimistic={optimistic(post):5.1f}  "
          f"q60={quantile(post, 0.60):3d}  q65={quantile(post, 0.65):3d}")

print(f"P(win) for +10.5 expected candies, sd 26.5: {NormalDist().cdf(10.5 / 26.5):.3f}")
for n in (10, 20, 23, 40):
    print(f"threshold 80 after {n:2d} pulls: {80 * DECAY ** n:5.1f}")
```

```console
$ python3 -I toy.py
never pulled         mean= 50.0  1.02-optimistic= 58.2  q60= 60  q65= 65
me: hit, hit, miss   mean= 63.2  1.02-optimistic= 67.3  q60= 71  q65= 74
me: miss             mean= 33.3  1.02-optimistic= 39.4  q60= 37  q65= 41
P(win) for +10.5 expected candies, sd 26.5: 0.654
threshold 80 after 10 pulls:  59.0
threshold 80 after 20 pulls:  43.5
threshold 80 after 23 pulls:  39.7
threshold 80 after 40 pulls:  23.7
```

![Posterior over a machine's initial threshold: flat for an untried machine (mean 50.0), shifted right after hit, hit, miss (mean 63.2), shifted left after one miss (mean 33.3)](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-12.webp)

The figure is the posterior the toy prints, drawn: three pulls move the whole curve, and every optimism device lifts every estimate, by different amounts. And the toy uses only my own pulls. What the winning models added on top of this posterior was the opponent's pull pattern, learned from replays rather than written by hand.

### The parts that were not the model

Three non-model choices in nagiss's writeup are worth copying.

- **Validate on wins, not on average reward.** He played each new agent about 1,000 games against his strongest existing agent, judged each game by expected reward, and called the new agent better if it won more than half. He avoided the mean of expected rewards because "there might be agents who sometimes fail very badly but have a good win rate". The ladder counts wins, so the validation counted wins.
- **Submit the maximum.** "Luck is also an important factor. I submitted the maximum number of agents to make the most of the luck factor." With a five-submissions-a-day cap and a noisy rating, more copies of a strong agent means more draws at a high final rating, and only the best counts.

## Runners-up and the best contrasting approach

### 2nd: kibuna, and the cleanest experiment of the competition

![Bar chart from kibuna's own table: UCB-like rules 951.9, reinforcement learning 997.9, LightGBM regression 1442.1, LightGBM quantile regression 1521.1](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-3.webp)

kibuna's writeup includes something rare: one person's best score with four families on the same game, measured on the same ladder (as of February 21). The bars are to scale. Rules and RL sit together near 950 to 1,000; the two LightGBM agents are about 450 to 520 points higher. The gap between his RL agent and his quantile agent is 1521.1 minus 997.9, which is **523.2 rating points**. On his own account of what went wrong: "Reinforcement learning. It was quite difficult for me to train models with this volatile reward/outcomes."

Like nagiss, he predicted the initial threshold and pulled the argmax of prediction times decay, from 20k to 30k episodes of the top 30 teams (agents rated at least 1100) and 15 features close to nagiss's.

Two details sharpen nagiss's lesson. First, he evaluated with a less noisy metric than wins: the cumulative difference in chosen threshold between two agents, which he found far more stable than reward over a few hundred games. Second, he chose quantile regression partly as a deception device: he suspected most strong teams were doing "threshold prediction and greedy", and shifting to an upper quantile changed his agent's behaviour enough to be harder to read while keeping a high expected reward.

### 3rd: Coffee Candy, both families at once

Shane and Yijia downloaded about 45k replays, filtered them by rating and team name, and built both kinds of agent: probability-estimation models (LSTM and trees trained with MSE or BCE, averaged, argmax on top), and RL policies trained on GCP with SEED RL and V-trace. The RL reward came in "level" form $f(\text{me})$ or "difference" form $f(\text{me}) - f(\text{opponent})$, where $f$ was the 0/1 outcome, the pulled machine's probability $p$, or a "focal" $p^{\alpha}$; opponents were sampled from public notebooks, their fitted models and recent self-play checkpoints. Rewarding $p$ rather than the coin flip is the same noise-removal trick 10th place built a whole agent on.

![Bars of Coffee Candy's expected win rate: 94.6% to 99.9% against six public notebooks, 77.6% against their own LSTM model, 55.0% and 49.8% against their own submitted checkpoints](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-10.webp)

Their validation table is a good picture of the field. Against public baselines their agent had expected win rates between 94.6% and 99.9%. Against their own LSTM threshold model, 77.6%. Against two of their own submitted checkpoints, 55.0% and 49.8%. The writeup does not say which family produced the submission that finished 3rd, so this post files them as Hybrid rather than guess.

### 4th: Dmitriy Guller, the game as poker

Guller's writeup is the best essay on why this was not a textbook bandit. The decay and the opponent made it "mostly about immediate exploitation of any good bandit you come across"; the real game was information: read your pulls, infer what the opponent knows from theirs, and stop them doing the same to you.

His agent had three parts. An **exact discrete posterior** over each machine's 101 possible thresholds, updated by Bayes' rule from his own pulls (the toy above uses his formula). An **LSTM over the full 1,999-step sequence**, one sequence per machine, whose only inputs were "did the opponent pull it" and "did I pull it" at each step, trained with KL divergence to output the opponent's posterior. He multiplied the two estimates together. Then **deception**.

![Filmstrip of what pull patterns telegraph: once then leave means a miss, twice means hit then miss, four times means hit, hit, miss, miss; always pulling four times hides the count](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-6.webp)

The filmstrip shows his examples: once and leave telegraphs a miss, twice a hit then a miss, four times hit, hit, miss, miss. The first few updates are the most informative, and you are publishing them. His first counter was to pull every fresh machine four times before leaving (unless the opponent joined first), so an observer cannot tell zero rewards from one or two. His second was to run his own LSTM on himself, predict what each of his 200 possible move-and-outcome combinations would reveal, and penalise moves that pushed the opponent's "image" of his posterior toward the truth. The art was a penalty where the opponent lost more than he did. This is [the game-theoretic view](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl) turning up in a Christmas game: he described the game as having, by gut feeling, a single equilibrium, "more like poker" than rock paper scissors.

### 5th: a teammate's rule-based agent, and why rules still mattered

The 5th-place team, (⊙﹏⊙), did not write up its best agent. Member Mehdi Pedram wrote up the purely rule-based agent he built alone before the merge, explicitly not the team's best; he later put it at 1455.8, a 9th-place score on its own ([repo](https://github.com/a-pedram/kaggle-mab)).

The idea is the opposite of nagiss's: aim to be slightly better than the opponent, not to maximise. Early on, follow the opponent into machines they pulled more than once. Mid-game, keep following them into machines in his own best 60 to 70 that he had barely tried. Otherwise, cycle through his own top 10, oldest-used first, so no single generous machine stands out, and if the opponent follows, he is always one pull ahead on the decay.

![A queue of his top ten machines pulled oldest-first; inset: he pulls a machine at threshold 70.0, the follower pulls it next at 67.9](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-11.webp)
 His estimator was a brute-force posterior median over 1,001 candidate thresholds, using the opponent's pulls only for their decay. In the comments, Guller ran it against one of his own strong agents: it won 77 to 19 and jammed his LSTM. Pedram's verdict in a [follow-up](https://www.kaggle.com/competitions/santa-2020/discussion/222133): every gold agent had some ML in it, but rules were not dead.

### 6th to 8th: no writeups

woody285 (6th), Xrc (7th) and TBD (8th) published no writeups. Their methods are unknown, and this post does not assign them a family.

### 9th: toshi_k, and what a loss function is worth

toshi_k's solution is the cleanest public version of the winning recipe, with code in a [repo](https://github.com/toshi-k/kaggle-santa-2020): take the true threshold from the API as the target, build 32 features, train LightGBM. The features are a useful checklist: whether the opponent chose this machine one, two and three steps ago; counts and ratios of my pulls, their pulls and my rewards; the posterior mean from my own pulls plus nine posterior quantiles; and run lengths such as how often I pulled before the opponent first arrived. His top feature by importance was the round number: the model learned to behave differently early and late, the schedule nagiss wrote by hand.

![Bar chart of toshi_k's own submissions: LightGBM quantile 0.65 at 1449.4, CatBoost quantile 0.65 at 1417.6, LightGBM with MSE at 1313.3, XGBoost pairwise at 1173.5](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-8.webp)

His submission table is the second controlled experiment of the competition. Same features, one change: quantile 0.65 instead of MSE took LightGBM from 1313.3 to 1449.4, **136.1 points from the loss alone**. CatBoost with the same loss came within 31.8 points; XGBoost with a pairwise ranking loss trailed at 1173.5. To stay inside 0.25 s he computed posteriors in logs, cached features with an LRU cache, dropped slow features and capped LightGBM at about 4,000 trees.

### 10th: Kun Hao Yeh, self-play trained like regression

Kun Hao Yeh started from the RL view and then noticed what the simulator gives away: the **expected** reward of every machine at every step is known, so a learner does not need to sample.

![Two rows of ten machines at the same step: in the RL view only the pulled arm gets a 0/1 label, in the supervised view every arm gets its expected reward as a label](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-9.webp)

The figure shows both consequences. A target of 0.62 instead of a coin flip removes most of the label noise, and computing the expected reward of every machine, not just the pulled one, turns each step into 100 labels instead of one. RL becomes multi-label supervised regression, and the agent pulls the argmax.

The model was a small fully connected network over per-machine features: my pulls, the opponent's pulls, my rewards, the average reward, and exponentially decayed "I pulled it recently", "they pulled it recently" and "my last prediction" (decays 0.1 to 0.9). Its data came only from self-play from scratch: 30 rounds of 50 games, learning rate 0.01 divided by 10 every 10 rounds. His failures map the alternatives: Q-learning, policy gradient, expectimax over an opponent model, two-step targets, GRU, LSTM and Transformers, and cloning top players' moves (about 40% accuracy, unstable play). He also hit the self-play cycle, A beats B, B beats C, C beats A, and required each new agent to hold about 50% against a set of past checkpoints.

### The best contrasting entry: pure self-play RL, 16th

The strongest RL agent with a public writeup, from team I&E, finished 16th with "a pure self-play reinforcement learning approach" on a single home GPU. Their choices are a template for [multi-agent RL](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) on a budget:

| Problem | Their fix |
| --- | --- |
| The Python environment took about 3 s per episode | GPU tensors of shape environments by 100 machines: a 10,000-game match went from over 30 minutes to 12 seconds |
| Win/loss at the end is too sparse | Per-step reward: expected value of my pull minus that of the opponent's, dense and zero-sum |
| A flat MLP learns per-machine weights | A set-structured layer: each machine's row concatenated with the mean of the other 99, then shared weights |
| Which algorithm | [A2C](/blog/machine-learning/reinforcement-learning/actor-critic-a2c-a3c) and AWAC worked; Q-learning did not; NFSP never converged |

Each new agent beat all the previous ones. That is the self-play promise, and it still finished 16th.

### Every other writeup, grouped by approach

Counting every post-deadline thread that describes a final agent (the writeups tab plus forum topics titled "solution", "approach" or "place"), I found **23 writeups, all covered in this post**: the seven above from the top ten, 16th above, and fifteen more. Ranks are final leaderboard ranks; the rest, grouped by approach:

- **Replay-trained regressors, then greedy (the winning recipe, at smaller scale).** 18th, Davide & Felipe ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217105)): 25k scraped matches, 15 features, rows built from the top agent's point of view, "pure greedy LightGBM". 19th, 1 Million Monkeys ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217327)): LightGBM explained about 67% of threshold variance at steps 600 to 1000 versus 55% for the exact Bayesian posterior (83% versus 73% at steps 1500 to 2000), plus an LSTM of the opponent's belief inside a randomised mixed strategy. 23rd, TheoKanning ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217903)): a Keras regressor on 45 million rows from agents rated 1200+. 24th, DHZM ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216779)): a non-parametric group-by mean of the threshold over replay data, plus copy rules. 27th, Ehsan ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216425)): threshold regression on scraped data with statistics features. 67th, Kirderf ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221601)): LightGBM on 80M steps from agents rated 900+, plus extra copies of the best model as insurance.
- **Bayesian and UCB bandits with opponent heuristics.** 14th, Matt Motoki's team ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221529), [repo](https://github.com/soosten/candy-canes)): a Bayesian bandit with a few heuristics in about 100 lines, evaluated against a pool of opponents. 39th, Mike Heald ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221531)): UCB1 with a neural net estimating Q, where opponent pulls shrink the count N. 57th, Jason ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216458)): Bayesian UCB with c = 1.0 plus a logistic bonus for opponent pulls. 25th, billxbf ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217083)): "exploit only", with a term for the pull-count difference between you and the opponent replacing exploration. 55th, somnambWl ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216191)): value = reward probability plus information gain, with planned, deliberately unpredictable revisits.
- **Hand-written scoring and copy rules.** 33rd, John Macgillivray ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216748)): a weighted heuristic score per machine grown from a public notebook. 42nd, Michael Maguire ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/218236)): two public estimators combined, greedy play, following the opponent under conditions. 62nd, Ken Miller ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216682)): greedy on decayed win rate, follow any machine the opponent pulls twice, never revisit right after a reward. 335th, James McGuigan ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221658), posted as 409th): "copy opponent move unless win".


## What did not work

The writeups are unusually candid, and the failures line up.

- **Reinforcement learning, for most people who tried it.** kibuna's 523-point gap; Coffee Candy's SEED RL pipeline not shown to be their best; Kun Hao Yeh's Q-learning and policy gradient.
- **Validating self-play agents against themselves.** The 16th-place team's agents beat all predecessors and the public notebooks by 55% or more, then did worse on the ladder: "some sort of strategic rock-paper-scissors effect". The *Rock Paper Scissors* post in this series is built around this trap.
- **Raw sequences into a network.** 16th place's LSTM over 1,999 steps was unstable. Guller's and the Monkeys' LSTMs worked as supervised estimators, not as policies.
- **Behaviour cloning.** Copying top players' moves as a 100-class label reached about 40% accuracy and played unstably. Predicting the hidden threshold from replays worked; copying the actions did not.
- **Pessimism, and casual deception.** kibuna's quantiles below 0.5 lost to plain regression. nagiss tried several ways to hide information and "they all failed"; deception paid only when it was precise.

## Lessons

**1. If replays give you the hidden state as a label, learn the state, not the policy.** The threshold was hidden during the game and visible in the logs afterwards, which turned the problem into regression on tens of thousands of labelled games: the [offline-data regime](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets), except you infer what players could not see instead of imitating what they did.

**2. Put exploration in the loss target.** nagiss's ${1.02^{\theta}}$ target and the 0.60 and 0.65 quantiles of kibuna and toshi_k all lift the estimate where uncertainty is high. toshi_k measured it at 136 rating points.

**3. The opponent's actions are your second sensor.** Repeat pulls, decay-corrected counts, the Gini of their choices and Guller's LSTM all read the opponent's private rewards off their behaviour.

**4. Your actions are their second sensor.** Deception costs reward and pays only when it costs the opponent more. Guller made it work; nagiss tried and failed. Measure it.

**5. Evaluate the way the ladder scores.** Wins count, margins do not. Use win rate or a lower-variance proxy that tracks it, enough games to beat a 26.5-candy noise floor, and submit as many strong copies as the cap allows.

### If you enter a competition like this

- Check in week one whether replays expose hidden state; if they do, build the downloader before the agent.
- Tune exploration by quantile or target transform, against your best agent in head-to-head win rate, with a fixed pool of diverse opponents.

## References

**Competition**

- [Santa 2020: The Candy Cane Contest, competition page](https://www.kaggle.com/competitions/santa-2020) (facts from the competition, timeline, rules and leaderboard pages)
- [Organisers' recap](https://www.kaggle.com/competitions/santa-2020/discussion/222028)

**Writeups by rank**

- 1st, nagiss: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/218453)
- 2nd, kibuna: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221030)
- 3rd, Coffee Candy: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/220634)
- 4th, Dmitriy Guller: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216536)
- 5th, (⊙﹏⊙): no team writeup. Member Mehdi Pedram's pre-merge agent: [The story of my best agent, a late bloomer](https://www.kaggle.com/competitions/santa-2020/discussion/217537) and [Purely rule based agents vs ML based ones](https://www.kaggle.com/competitions/santa-2020/discussion/222133)
- 6th woody285, 7th Xrc, 8th TBD: no writeups
- 9th, toshi_k: [writeup](https://www.kaggle.com/competitions/santa-2020/writeups/toshi-k-9th-place-solution)
- 10th, Kun Hao Yeh: [Approach to get more of my teeth decayed](https://www.kaggle.com/competitions/santa-2020/discussion/220525)
- 14th, Matt Motoki's team: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221529)
- 16th, pure self-play RL team (I&E): [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217020)
- 18th, Davide & Felipe: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217105)
- 19th, 1 Million Monkeys: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217327)
- 23rd, TheoKanning: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217903)
- 24th, DHZM: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216779)
- 25th, billxbf: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217083)
- 27th, Ehsan: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216425)
- 33rd, John Macgillivray: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216748)
- 39th, Mike Heald: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221531)
- 42nd, Michael Maguire: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/218236)
- 55th, somnambWl: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216191)
- 57th, Jason (team FB): [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216458)
- 62nd, Ken Miller: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216682)
- 67th, Kirderf: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221601)
- 335th (posted as 409th), James McGuigan: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221658)

**Code**

- 1st, nagiss: [Imaginary Rudolph prize solution notebook](https://www.kaggle.com/nagiss/imaginary-rudolph-prize-solution)
- 5th-place member Mehdi Pedram's rule-based agents: [a-pedram/kaggle-mab](https://github.com/a-pedram/kaggle-mab)
- 9th, toshi_k: [toshi-k/kaggle-santa-2020](https://github.com/toshi-k/kaggle-santa-2020)
- 14th, Matt Motoki's team: [soosten/candy-canes](https://github.com/soosten/candy-canes)

**Papers and other sources**

- No papers or outside sources are cited beyond the writeups and code above.
