---
title: "Kaggle Santa 2020, the Candy Cane Contest: predict the hidden threshold, then hide what you know"
date: "2026-12-03"
publishDate: "2026-12-03"
description: "A synthesis of the Santa 2020 writeups, notebooks, repos and replays: a two-player, decaying, 100-armed bandit where the top two agents were LightGBM models predicting each machine's hidden threshold, 3rd place was reinforcement learning 5.2 points behind, 4th treated the game as poker, and ten copies of one agent finished 163 rating points apart."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "multi-armed-bandit", "lightgbm", "quantile-regression", "opponent-modeling", "exploration-exploitation"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 47
---

> **TL;DR.** [Santa 2020](https://www.kaggle.com/competitions/santa-2020) (December 8, 2020 to February 1, 2021, 792 teams) put two agents in front of the same 100 candy cane machines for 2,000 rounds. Every machine had a hidden payout threshold, and every pull by either player shaved 3% off it. The winner, **nagiss**, and the runner-up, **kibuna**, both used **LightGBM trained on thousands of leaderboard replays** to predict each machine's hidden threshold, then pulled the best one greedily. **Coffee Candy**, 5.2 rating points behind in 3rd, got there with **reinforcement learning**, while kibuna's own RL agent never passed 997.9. **The lesson:** when replays hand you the hidden state as a label, regression is the cheap road to the top; RL reached the same place at a much higher price. And above about 1,400 points, much of the order was luck: ten copies of 4th place's agent finished anywhere from **1361.4 to 1524.1**.

![The approach strip for Santa 2020: five families from Rules to Hybrid, with Imitation lit because the winner learned from leaderboard replays](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-1.webp)

A note on the lit box. The strip has no "supervised learning" slot, and nobody in the top four shipped a clone of anyone's actions. Imitation fits only in its widest sense: the winner's model was fitted offline to recorded ladder games. As the winner's section shows, those games were mostly nagiss's own.

This post draws on more than the writeups. I read the published notebooks and repositories, and I pulled match records and full replays from Kaggle's public episode service, which still serves this competition. Where a number comes from my own analysis of those records, or from my own simulation, the text says so.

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
| 1 | nagiss (1536.2) | Imitation: supervised LightGBM + greedy | Two LightGBM models predict each machine's initial threshold from 10 features, one trained with built-in optimism; the published blend shifts to the plain model early in the game; pull the argmax | [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/218453), [notebook](https://www.kaggle.com/nagiss/imaginary-rudolph-prize-solution) |
| 2 | kibuna (1534.5) | Imitation: LightGBM quantile regression | 20k to 30k replays from top teams; predict the 60th percentile of the threshold before step 750 and the 65th after | [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221030), [notebook](https://www.kaggle.com/kibuna/santa2020-lightgbm-quantile-agent) |
| 3 | Coffee Candy (Shane, Yijia) (1531.0) | Hybrid: RL on top of threshold models | About 45k replays; LSTM and tree threshold estimators, plus SEED RL policies with V-trace; the team's comments say its best agents were stacked RL | [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/220634) |
| 4 | Dmitriy Guller (1524.1) | Hybrid: Bayesian + opponent model | Exact posterior from own pulls, an LSTM estimating the opponent's posterior, and deliberate deception | [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216536) |
| 5 | (⊙﹏⊙) (1485.4) | not stated | Only a member's pre-merge rule agent is described | no team writeup; member's agent: [post](https://www.kaggle.com/competitions/santa-2020/discussion/217537), [repo](https://github.com/a-pedram/kaggle-mab) |
| 6 | woody285 (1484.2) | not stated | Behaviour seen in replays only | no writeup |
| 7 | Xrc (1476.0) | not stated | Behaviour seen in replays only | no writeup |
| 8 | TBD (1474.4) | not stated | Behaviour seen in replays only | no writeup |
| 9 | toshi_k (1449.4) | Imitation: LightGBM quantile regression | 32 features, quantile 0.65; 136 points above their own MSE run | [writeup](https://www.kaggle.com/competitions/santa-2020/writeups/toshi-k-9th-place-solution), [repo](https://github.com/toshi-k/kaggle-santa-2020) |
| 10 | Kun Hao Yeh (1441.2) | RL self-play, trained as supervised regression | A small MLP predicts every arm's expected reward each step, trained only on games against itself | [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/220525) |
| 16 | I&E (1356.7) | RL self-play | GPU-vectorised environment, a set-structured network, A2C and AWAC, zero-sum expected-value reward | [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217020), [repo](https://github.com/IsaiahPressman/Kaggle_Santa_2020) |

The top three finished within 5.2 rating points of each other, and 4th is 6.9 behind 3rd. Then there is a cliff: 4th sits at 1524.1 and 5th at 1485.4, a 38.7-point drop, bigger than the whole spread from 5th to 8th (11.0 points). Six of the top ten published a writeup; ranks 6, 7 and 8 did not, and the 5th-place team has only a member's description of an earlier agent. The organisers' [recap](https://www.kaggle.com/competitions/santa-2020/discussion/222028) counts 788 teams rather than 792, because it was written after rule-breakers were removed.

### How much of this order was luck?

A lot, and for once it can be measured. Guller listed the submission IDs of ten copies of a single best agent in the [comments](https://www.kaggle.com/competitions/santa-2020/discussion/216536). I looked up each copy's final rating in the episode records:

| Copy | Final rating | Copy | Final rating |
| --- | --- | --- | --- |
| 1 | 1361.4 | 6 | 1400.0 |
| 2 | 1365.7 | 7 | 1400.0 |
| 3 | 1378.2 | 8 | 1413.5 |
| 4 | 1389.0 | 9 | 1457.5 |
| 5 | 1396.4 | 10 | 1524.1 |

Same code, 162.7 points between best and worst, mean 1408.6, standard deviation 48.8. The leaderboard shows only the best copy. Judged by its average, this agent would have sat around 13th; judged by its maximum, it is 4th.

The winner's own history says the same thing from a different angle.

![Rating of the winning submission from January 4 to February 22: flat near 1250 through January, then a climb to a 1575.2 peak and a 1536.2 finish after submissions closed](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-17.webp)

nagiss's best-scoring submission first played on January 4, four weeks before the deadline, and hovered between about 1220 and 1290 all month. Around the deadline the rating uncertainty was reset (several commenters mention it, and the step sizes in the records jump on February 2). The same frozen agent then climbed 297 points in three weeks. Part of that is real information: a larger uncertainty lets an underrated agent move, and weaker newcomers no longer arrive every day. Part of it is having many tickets. The 50 later nagiss submissions listed in the published notebook ended between 1192.5 and 1454.1, with a mean of 1294.7.

nagiss said so plainly: "I think I was beaten by several teams in terms of agent strength ... quantity and luck were also my strategies". Guller's reply put the fleet at 200 agents, "probably the same number as the rest of the top 4 teams combined"; the leaderboard records 275 submissions for nagiss, 198 for kibuna, 129 for Coffee Candy and 200 for Guller.

**How to use this.** Treat any single-submission difference under about 100 points as weak evidence. kibuna's 523-point gap between model families survives that test easily. The order inside the top four does not.

### Who beats whom is not a ranking

Neil Slater (22nd) ran the published agents against their own team's agent, mostly for 10,000 games each, and posted the results under three different writeups. Put together they form the best public cross-table of the competition:

| Match (first agent named wins) | Win rate | Mean margin | Games | Source |
| --- | --- | --- | --- | --- |
| nagiss's notebook over Neil and Chris | 53.5% | +2.4 | 10,000 | [thread](https://www.kaggle.com/competitions/santa-2020/discussion/218453) |
| Pedram over Neil and Chris | 52.8% | +1.6 | 10,000 | [thread](https://www.kaggle.com/competitions/santa-2020/discussion/217537) |
| 14th place over Neil and Chris | 52.1% | +1.9 | 10,000 | [thread](https://www.kaggle.com/competitions/santa-2020/discussion/221529) |
| 14th place over nagiss's notebook | 58.2% | +5.7 | 10,000 | [thread](https://www.kaggle.com/competitions/santa-2020/discussion/221529) |
| Pedram over 14th place | about 90% | not given | not given | [thread](https://www.kaggle.com/competitions/santa-2020/discussion/221529) |
| Pedram over Guller | 77 to 19 | +26.8 | 96 | [thread](https://www.kaggle.com/competitions/santa-2020/discussion/217537) |
| Guller over Neil and Chris | 65 to 29, 2 ties | +13.6 | 96 | [thread](https://www.kaggle.com/competitions/santa-2020/discussion/217537) |

![Published long matches as bars from a 50% line: Pedram beats Guller 77 to 19 and Guller beats Neil and Chris 65 to 29, yet Pedram is nearly even with Neil and Chris](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-20.webp)

Two things stand out. A 100-line rule agent that finished 14th beats the winner's published notebook 58% of the time over 10,000 games. And strength does not chain: Pedram crushes Guller, Guller crushes Neil, yet Pedram and Neil are almost even. Final rank therefore depended on which styles were common near the top as well as on skill. The gaps are also tiny in candies: a 53.5% win rate is 2.4 candies out of about 640.

### The techniques, side by side

![Technique matrix by team: threshold regressors on replays at 1st, 2nd, 3rd and 9th; reinforcement learning or self-play at 3rd, 10th and 16th; only 4th place models the opponent's belief; every team uses opponent-pull features](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-14.webp)

Read the matrix row by row. The purple row is the common recipe: four of the six top-ten writeups trained a model on downloaded replays to predict the hidden threshold. The orange row is the competing recipe, RL or self-play, at 3rd, 10th and 16th. One row is completely full: every single agent used the opponent's pulls as input, which makes it the only technique everyone agreed on. One row has a single dot: only Guller, among these eight, modelled what the opponent believed (19th place did too). A "?" means the writeup does not say. Every technique in the matrix gets its own explanation below, in the section of the team that used it best.

## The winning solution, explained

### Intuition: stop learning a policy, learn the hidden number

Every decision reduces to one question: which machine has the highest current threshold? Knowing the 100 thresholds, the right play is nearly trivial. The hard part is the estimate, not the policy.

So nagiss did not train an agent to play. nagiss trained a model to answer the question and made the agent a one-line argmax. The replays supplied, for every step of every game, the true threshold of every machine alongside everything a player could observe: a supervised regression dataset. The game had quietly become a tabular problem.

### Mechanism, from the writeup and the notebook

The [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/218453) is short. The [published notebook](https://www.kaggle.com/nagiss/imaginary-rudolph-prize-solution) is complete, from replay download to agent, and it fills in several things the prose leaves out.

**Data: mostly nagiss's own games.** The notebook lists 50 submission IDs, takes the most recent 3,000 episodes they played, and downloads each replay. The episode records show that all 50 belong to nagiss. A row is written only from the seat of those agents, for one step and one machine; the target is that machine's initial threshold. Rows are thinned to a random fifth, and games are split roughly 80/20 into training and validation.

This detail matters. The features describe "my pulls" and "their pulls", so their distribution depends on who "me" is. Training on your own agent's games means the model sees at test time the kind of states it saw in training. It is on-policy data for a supervised model. The Monkeys (19th) reasoned the same way and also used their own replays; kibuna and TheoKanning (23rd) learned from other strong teams' games instead.

**Features.** Ten per row. Reading the code splits them into two groups:

| Scope | Feature |
| --- | --- |
| Whole game | current step |
| Whole game | how many times the opponent has repeated the previous pull, on any machine |
| Whole game | how many distinct machines the opponent has tried |
| Whole game | the opponent's highest pull count on any one machine |
| Whole game | a Gini coefficient of how concentrated the opponent's choices are |
| This machine | my pull count |
| This machine | expected threshold from my own pulls and rewards only |
| This machine | the opponent's pull count |
| This machine | the same count with each pull weighted by ${1/0.97^{n}}$ at the time of the pull |
| This machine | steps since the opponent last pulled it |

Four of the ten describe **the opponent's style**, not the machine. The writeup's wording for the second one, "the number of times the opponent has chosen the bandit two times in a row", reads as a per-machine count, but the code increments it for all 100 machines at once. So the model first gets a portrait of the opponent (a repeater, a wanderer, a concentrator) and then reads that opponent's pull count on this machine in the light of the portrait. Five pulls by a disciplined exploiter mean more than five pulls by someone cycling through everything.

**Two models.** Model A is plain regression with RMSE loss: an exploitation estimate. Model B also uses RMSE, but on a transformed target, ${1.02^{\theta}}$, and converts its output back with $\log_{1.02}$. That transform punishes underestimates harder than overestimates, so model B is deliberately optimistic. Optimism is what exploration needs: it makes untried machines look slightly better than their average, so the agent tries them. The own-pulls expectation is computed with the matching transform for each model. Both are large trees: 4,095 leaves, learning rate 0.05, up to 1,024 rounds with early stopping after 50.

**Blend.** The writeup gives only the endpoints: weights of $-0.2 : 1.2$ at the start and ${1 : 0}$ at the end. The notebook gives the shape. This is the schedule and the decision rule, lightly trimmed (comments mine; Kaggle notebooks are Apache 2.0 by default):

```python
def get_monotonic_func(a, b):
    x_left = -b
    x_right = x_left + 1.0
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-a * x))
    left, right = sigmoid(x_left), sigmoid(x_right)
    def res(x):                                    # branch used when a < 0
        y = sigmoid(x + x_left)
        return (y - right) / (left - right)
    return res

monotonic_func = get_monotonic_func(-10.0, 0.0)
def get_transform_model_ratio(step):
    return monotonic_func(step / 2000.0) * 1.2

# inside agent():
y_transform = np.log(transform_model.predict(X)) / np.log(TRANSFORM_BASE)
y_normal = normal_model.predict(X_normal)
r = get_transform_model_ratio(observation.step)
y = r * y_transform + (1 - r) * y_normal          # initial threshold, blended
# then, for each machine in shuffled order: theta = y[b] * 0.97 ** n_selections[b]; keep the max
```

Reading it line by line: `get_monotonic_func` builds half a sigmoid and rescales it so that it starts at exactly 1 and ends at exactly 0. Slope -10 makes it fall fast. Multiplying by 1.2 makes the optimistic model start overweight. `r` and `1 - r` always sum to 1, so in the first 67 or so steps the plain model has a **negative** weight, and the blend is more optimistic than model B alone.

![The blend weights computed from the notebook: the optimistic model falls from 1.2 to 0.18 by step 500 while the plain model rises to 0.82; a straight line would still give 0.9](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-15.webp)

The curve is the interesting part. Optimism is down to 0.65 at step 200, 0.18 at step 500 and 0.02 at step 1,000. Exploration is a budget spent in the first quarter of the game. That fits the game: with 100 machines and two players, nearly everything has been touched by then, and what remains is a race to drain.

**Act.** Multiply each blended prediction by ${0.97^{n}}$, where $n$ is the machine's total pull count, to get its current threshold, and pull the argmax.

### How much optimism is "a little"?

![For an untried machine with a uniform prior, plain RMSE estimates 50, the 1.02 transform 58.15, and the 60th and 65th percentiles 60 and 65](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-5.webp)

nagiss gave a worked example, and I recomputed it. For a machine nobody has pulled, the threshold is uniform on 0 to 100, so plain RMSE predicts the mean, 50. Model B predicts

$$\log_{1.02}\left(\frac{1}{101}\sum_{k=0}^{100} 1.02^{k}\right) \approx 58.15.$$

The figure puts that next to the other top teams' choices on the same axis. kibuna and toshi_k reached the same place by a different road: quantile regression. Predicting the 60th or 65th percentile of the threshold instead of its mean is optimism with a dial. On an untried machine, those quantiles sit at 60 and 65. Guller, working from an explicit posterior, also ranked machines by the 60th percentile, "for whatever reason" better than the mean or the median. Four top-ten teams, working separately, landed on the same small dose of optimism, and none of the four used epsilon-greedy.

### A toy version

The snippet below is an illustrative toy written for this post, not nagiss's code. It replaces the learned model with the exact Bayesian posterior that 4th place described, so you can see what the three optimism devices do to the same evidence.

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

### Is the optimism worth anything? A simulated duel

The writeups say yes but mostly without isolating it. So I ran my own check: two agents with the same exact posterior and the same greedy rule, playing the real game rules, differing only in **how the posterior is summarised into one number**. The second knob adds a single opponent-reading rule borrowed from 14th place: if the opponent repeats a machine right after a first pull, assume that first pull paid.

```python
# My own simulation, not any team's code.
import sys
import numpy as np

N, STEPS, DECAY = 100, 2000, 0.97
T = np.arange(101)
SUMMARY = {
    "mean": lambda p: p @ T,
    "1.02": lambda p: np.log(p @ 1.02 ** T) / np.log(1.02),
    "q40": lambda p: np.searchsorted(np.cumsum(p), 0.40),
    "q60": lambda p: np.searchsorted(np.cumsum(p), 0.60),
    "q65": lambda p: np.searchsorted(np.cumsum(p), 0.65),
}

class Agent:
    def __init__(self, summary, reads):
        self.f, self.reads = SUMMARY[summary], reads
        self.post = np.full((N, 101), 1 / 101)
        self.est = np.full(N, float(self.f(self.post[0])))
        self.pulls, self.opp = np.zeros(N, int), np.zeros(N, int)
        self.last_opp = -1

    def bayes(self, b, n, hit):
        like = np.ceil(T * DECAY ** n) / 101
        self.post[b] *= like if hit else 1 - like
        self.post[b] /= self.post[b].sum()
        self.est[b] = self.f(self.post[b])

    def act(self, rng):
        v = self.est * DECAY ** self.pulls
        return int(rng.choice(np.flatnonzero(v == v.max())))

    def see(self, mine, hit, theirs):
        n_theirs = self.pulls[theirs]
        self.bayes(mine, self.pulls[mine], hit)
        # 14th place's rule: a repeat right after a first pull means the first pull paid
        if self.reads and theirs == self.last_opp and self.opp[theirs] == 1:
            self.bayes(theirs, n_theirs - 1, True)
        self.pulls[mine] += 1; self.pulls[theirs] += 1
        self.opp[theirs] += 1; self.last_opp = theirs

def game(a, b, rng):
    thr = rng.integers(0, 101, N).astype(float); ev = np.zeros(2)
    for _ in range(STEPS):
        m = [a.act(rng), b.act(rng)]
        p = np.ceil(thr[m]) / 101; ev += p
        hit = rng.random(2) < p
        a.see(m[0], hit[0], m[1]); b.see(m[1], hit[1], m[0])
        for x in m: thr[x] *= DECAY
    return ev[0] - ev[1]

games = int(sys.argv[1]); base = ("mean", False)
for who in [("1.02", False), ("q60", False), ("q65", False), ("q40", False), ("mean", True), ("q60", True)]:
    d = np.array([game(Agent(*who), Agent(*base), np.random.default_rng(g)) for g in range(games)])
    print(f"{who[0]:>4} {'+ reads opponent' if who[1] else '':<16} vs mean: "
          f"edge {d.mean():+6.1f} +/- {1.96 * d.std(ddof=1) / games ** .5:4.1f} candies, "
          f"ahead in {100 * (d > 0).mean():.0f}% of games")
```

```console
$ python3 -I duel.py 1000
1.02                  vs mean: edge  +41.8 +/-  1.9 candies, ahead in 91% of games
 q60                  vs mean: edge  +30.2 +/-  1.9 candies, ahead in 83% of games
 q65                  vs mean: edge  +48.5 +/-  1.9 candies, ahead in 94% of games
 q40                  vs mean: edge  -88.4 +/-  2.3 candies, ahead in 1% of games
mean + reads opponent vs mean: edge  +23.5 +/-  1.8 candies, ahead in 80% of games
 q60 + reads opponent vs mean: edge  +44.6 +/-  1.8 candies, ahead in 95% of games
```

The edge is measured in expected candies, the low-variance score Guller recommended. Three readings:

- **Optimism is large and cheap.** Changing only the summary, from the mean to any of the three optimistic versions, is worth 30 to 49 candies against the plain agent. On Guller's noise scale (standard deviation 26.5), that is most games won.
- **Pessimism is a disaster.** The 40th percentile loses by 88 candies. kibuna reported exactly this: quantiles below 0.5 "were weaker than normal regression agent".
- **Reading the opponent helps too, but the gains do not add.** One hand-written rule is worth 23.5 candies alone, and only about 14 more on top of the 60th percentile.

The limit of this test: the opponent is a naive posterior-mean agent, not a leaderboard agent, so the sizes do not transfer. In this toy the 65th percentile beats the 60th; kibuna found the 60th stronger early and the 65th later, against a much better opponent.

### The parts that were not the model

- **Validate on wins, not on average reward.** Each new agent played about 1,000 games against nagiss's strongest existing agent. Each game was judged by expected reward, and the new agent counted as better if it won more than half. nagiss avoided the mean of expected rewards because "there might be agents who sometimes fail very badly but have a good win rate". The ladder counts wins, so the validation counted wins.
- **Submit the maximum.** "Luck is also an important factor. I submitted the maximum number of agents to make the most of the luck factor." The ten-copies table above shows what that buys: with a standard deviation near 49 points, the best of many copies lands far above the average copy.
- **Read the platform.** nagiss dug the replay API, the tar.gz submission format and the matchmaking rules out of old competitions' forums, and used replay overage time to guess which rivals were loading models.

### What did not work, and an accidental ablation

nagiss "considered strategies to avoid giving information to the opponent, but they all failed", and regretted not trying more, because the strongest rivals seemed to manage it.

The most useful ablation is in the comments. Asked why the notebook scored 1305 while the leaderboard showed far more, nagiss answered that the difference was "a matter of luck", with only minor changes in parameters and features, and added: "The older agents use only the 'transformation' model, which still gives almost the same score." The best-scoring submission dates from January 4, while the notebook trains on games from submissions made up to January 31. So the submission that won was one of the older agents, very probably with **model B alone and no blend**. I infer that from the dates; nagiss does not say it outright.

**Assessment.** The gain comes from three things, in this order: the label (true thresholds from replays), the asymmetric target, and volume. The two-model blend is elegant, but by nagiss's own account it moved the score little. The approach is cheap, needing 3,000 games and a gradient-boosting library, and robust, because a regression cannot fall into a self-play cycle. Its weakness is that it is completely readable, as the replays below show: in the games I checked, a nagiss agent repeated a fresh machine after every hit and never after a miss. That is why a 100-line rule agent beats the notebook 58% of the time, and why Guller called nagiss "essentially face up to me". What separated it from kibuna in 2nd was 1.7 points, which is nothing. The transferable idea is putting optimism in the training target; it works anywhere a greedy decision sits on top of a learned estimate.

## Runners-up and the best contrasting approach

### 2nd: kibuna, and a four-way comparison by one author

![Bar chart from kibuna's own table: UCB-like rules 951.9, reinforcement learning 997.9, LightGBM regression 1442.1, LightGBM quantile regression 1521.1](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-3.webp)

kibuna's [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221030) includes something rare: one person's best score with four families on the same game and the same ladder.

| Agent | Submissions | Best score on February 21 |
| --- | --- | --- |
| UCB-like rules | 43 | 951.9 |
| Reinforcement learning | 20 | 997.9 |
| LightGBM regression, greedy | 105 | 1442.1 |
| LightGBM quantile regression | 30 | 1521.1 |

The submission counts matter, because a best-of-105 is luckier than a best-of-20. That cannot explain the 444-point jump from RL to plain regression. It also makes the quantile result stronger: 30 tries beat 105 tries by 79 points. kibuna's note on RL: "It was quite difficult for me to train models with this volatile reward/outcomes."

**What it is.** Two LightGBM quantile regressors predict each machine's initial threshold: the 60th percentile before step 750 and the 65th after. The agent multiplies by the decay and takes the argmax. Training used 20k to 30k episodes, about 100 per team per day, from teams in the top 30 with agents rated at least 1100, refreshed until the API call was switched off in the last week. Trees have 253 leaves, tuned with Optuna.

**What is different from nagiss.** First, there is no Bayesian posterior among the features. The [notebook](https://www.kaggle.com/kibuna/santa2020-lightgbm-quantile-agent) feeds raw counts, rewards, decay-corrected versions of both, and hit rates, and lets the trees work out the estimate. Second, it adds **ranks**: 32 inputs in the code, including where this machine stands among the 100 by opponent pulls, corrected pulls and recency. A tree that scores one machine at a time has no other way to know what "a lot of pulls" means in this particular game. kibuna told toshi_k that the ranks hardly lowered the loss but "might give some stability".

**The evaluation trick.** Besides win rate, kibuna tracked the cumulative difference in *chosen threshold* between two agents. Over 500 games it was clearly steadier than the reward difference, because it removes the coin flip of the payout. The 60/65 split was picked by plotting that quantity by step: the 60th percentile agent led before about step 750, the 65th after. kibuna was "not quite sure why it works".

**Why the quantile helped.** kibuna gives a second motive besides exploration. Many strong teams were doing "threshold prediction & greedy", and better prediction accuracy barely moved win rate any more. Shifting the quantile changed the *behaviour*, enough to be harder to predict while keeping expected reward high.

**Assessment.** This is the most reproducible recipe in the top three: published models, simple counts, one loss change. The 79 points from regression to quantile is one of two independent measurements of that change (toshi_k has the other), and both point the same way. The schedule runs opposite to nagiss's, with *more* optimism later, so the exact shape is clearly not critical. The weak point is the claim about deception: in the replays, kibuna's best agent still repeated after every hit and never after a miss, exactly like nagiss's. The quantile changed which machine it liked, not how readable it was.

### 3rd: Coffee Candy, where reinforcement learning won

The writeup by Shane (with Yijia) lists two families of model without saying which was better. The [comment thread](https://www.kaggle.com/competitions/santa-2020/discussion/220634) does. Tom Van de Wiele asked, and Shane answered: "Our current best-performing agents are stacked RL models. We've only submitted 15 probability estimation models." Shane linked the best of those 15; its final rating in the episode records is 1414.2. The team's leaderboard entry finished at 1531.0.

![Two teams, two families: kibuna's best scores on February 21 fall from 1521.1 with a supervised threshold model to 997.9 with RL, while Coffee Candy rises from 1414.2 to 1531.0](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-19.webp)

So this competition did not show that RL loses. It showed that kibuna's RL lost. Two teams compared the same two families and got opposite answers.

**The supervised half.** About 45k replays, filtered by rating and team name; LSTM and tree models trained with MSE or BCE to predict the current payout probability; simple averaging; argmax.

**The RL half.**

| Part | Choice |
| --- | --- |
| Trainer | SEED RL with V-trace, distributed on Google Cloud |
| Network | 3-layer MLP, or MLP plus LSTM with 2 to 6 layers |
| Reward | "level", $f(\text{me})$, or "difference", $f(\text{me}) - f(\text{opponent})$ |
| Choice of $f$ | the 0/1 outcome, the pulled machine's probability $p$, or a "focal" $p^{\alpha}$ |
| Opponents | public notebooks, their own fitted LSTM and tree models, and recent or all self-play checkpoints |
| Features | 10 to 173 dimensions: probability estimates with confidence, counts, rolling windows, and global aggregates of opponent behaviour |
| Final policy | average of the policy logits of several models |

**Why it worked here.** Three choices attack the exact problem that stopped kibuna. Rewarding $p$ instead of the coin flip removes most of the reward noise. Sampling opponents from public bots, fitted models *and* self-play avoids training against a single style. And in some versions the supervised threshold estimates were fed to the policy as input, so RL did not have to rediscover the estimation problem. The two families were stacked in sequence, not competing.

![Bars of Coffee Candy's expected win rate: 94.6% to 99.9% against six public notebooks, 77.6% against their own LSTM model, 55.0% and 49.8% against their own submitted checkpoints](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-10.webp)

Their validation table is a good picture of the field. Against six public baselines the agent's expected win rate was 94.6% to 99.9%. Against their own LSTM threshold model it was 77.6%, which is the head-to-head version of the 1531.0 versus 1414.2 gap. Against two of their own submitted checkpoints it was 55.0% and 49.8%.

**What the policy learned.** In the replays I checked, Coffee Candy's agent repeated a fresh machine immediately after only 58% of hits. The other 42% of the time it walked away and came back within 20 turns. Nobody programmed that. It is a small, short-lived disguise that the greedy LightGBM agents did not have.

**Assessment.** Probably the strongest agent in the field: Van de Wiele, whose own team finished 8th, told them "you probably had the best agents, closely followed by Dmitriy". Two different submissions of theirs ended at 1531.0 and 1530.4, which looks more like strength than one lucky copy. The cost is the catch. It needed cloud-scale training, a pool of opponents and the supervised models as well, and no code or compute budget was published. The transferable part is the order of work: build the estimator first, then let RL learn what to do with it.

### 4th: Dmitriy Guller, the game as poker

Guller's [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216536) is the best essay on why this was not a textbook bandit. The decay and the opponent made it "mostly about immediate exploitation of any good bandit you come across"; the real game was information, closer to [poker than to rock paper scissors](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl): read your pulls, infer what the opponent knows from theirs, and stop them doing the same to you.

**Part 1, an exact posterior.** For each machine, keep 101 probabilities, one per possible initial threshold, and update them by Bayes' rule after each of your own pulls. The payout probability is $\lceil \theta \cdot 0.97^{n} \rceil / 101$, which matches the [game's source code](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/mab/mab.py): an integer drawn from 0 to 100 must be strictly below the decayed threshold. The rounding matters. toshi_k left it out, and later named it as a possible reason for missing the top five.

**Part 2, an LSTM that reads the opponent.** One sequence of 1,999 steps per machine, with two binary inputs: did the opponent pull it, did I pull it. The target is **the opponent's own posterior**, trained with KL divergence. During a game that posterior is secret; in a replay you can compute it exactly, because the replay shows the opponent's rewards. The final belief is a product:

$$P_{\text{final}}(\theta) \propto P_{\text{own}}(\theta) \cdot P_{\text{LSTM}}(\theta)$$

If the LSTM were perfect, this would equal the posterior of someone who saw both players' rewards. The final version trained on 5,000 random episodes by agents rated 1200 or more. An earlier version mixed a strong-player and a weak-player model with weights fitted during the game; Guller dropped it because the weights were volatile, and because strong players are more predictable: "There are a lot of ways to play the game badly, but only a few ways to play the game well."

**Part 3, deception.**

![Filmstrip of what pull patterns telegraph: once then leave means a miss, twice means hit then miss, four times means hit, hit, miss, miss; always pulling four times hides the count](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-6.webp)

The filmstrip shows Guller's examples: once and leave telegraphs a miss, twice a hit then a miss, four times hit, hit, miss, miss. The first few updates are the most informative, and you are publishing them. The first counter was to pull every fresh machine four times before leaving, unless the opponent joined first.

The second was to run the LSTM on *oneself*. It outputs the "image" an opponent would form. For each of the 200 combinations of next machine and outcome, compute how much closer that image would move to the truth, and weigh the two outcomes by their probability. The value of machine $b$ is

$$\text{value}_b = P_{60,b} + \lambda \cdot \Delta \sum_{j=0}^{99} \mathrm{KL}\left(\text{posterior}_j \,\|\, \text{image}_j\right)$$

where $P_{60}$ is the 60th percentile of the payout probability. $\lambda$ was tuned by hand: too small and the disguise is weak, too large and you are "too deceptive for your own good".

**The performance metric.** Guller replaced wins by $\Phi(\Delta EV / 26.5)$, the win probability implied by the expected-candy margin. Checked on more than 8,000 of Guller's own episodes, long-run win percentage "matches exactly".

**Assessment.** The most original solution, and the only one here that treats information as a two-way flow. Guller put the best agent's win rate against 1250+ opponents at 63%. In the episode records, the 1524.1 copy went 98-50-3 against the other top-ten teams, the best such record among the ten leaderboard submissions (nagiss's went 167-112-4). That comparison flatters a copy already selected for being lucky; the other nine copies averaged 1395.7. The fragility is documented too: against Pedram's rule agent, which rotates among its good machines, the LSTM was "jammed" and lost 77 to 19. Guller's own fix would have been a third option, to ignore the opponent model when it stops explaining your own results. Anyone modelling an opponent should build that off switch. The code was not released.

### What the replays show: who leaks, and who bluffs

Guller's claim can be tested. I took each leaderboard submission's last 12 games against other top-16 teams and looked at every machine that neither player had touched before. After that first pull, does the agent pull again at once?

![Share of first pulls repeated at once after a hit and after a miss: five agents repeat after every hit and never after a miss, four are in between, Xrc never repeats and Guller nearly always does](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-18.webp)

| Agent | Hits, then repeat / leave | Misses, then repeat / leave |
| --- | --- | --- |
| 1st nagiss | 361 / 0 | 0 / 408 |
| 2nd kibuna | 324 / 0 | 0 / 289 |
| 3rd Coffee Candy | 170 / 122 | 0 / 312 |
| 4th Guller | 226 / 0 | 218 / 12 |
| 5th (⊙﹏⊙) | 22 / 229 | 0 / 248 |
| 6th woody285 | 204 / 0 | 0 / 208 |
| 7th Xrc | 0 / 343 | 0 / 341 |
| 8th TBD | 93 / 166 | 0 / 271 |
| 9th toshi_k | 386 / 0 | 0 / 399 |
| 10th Kun Hao Yeh | 197 / 0 | 0 / 219 |
| 16th I&E | 197 / 67 | 0 / 261 |

For five of the top ten, the next move reveals the first reward **with certainty**: not one exception in 2,995 fresh machines. An opponent who knows this gets a free look at every coin they spend. Three groups escape it:

- **The bluffer.** Guller stays after a hit and after a miss alike. A repeat from Guller carries almost no information (226 hits against 218 misses). The most common run is three pulls rather than the four in the writeup, but in all 206 of those the opponent pulled the same machine during the run, which is exactly the exception the writeup describes. In 97 of the 206, all three of Guller's pulls missed: the opponent had been drawn to a machine that had paid nothing.
- **The poker face.** Xrc, 7th with no writeup, *never* repeats a fresh machine, and returns within 20 turns after only 6% of hits.
- **The delayers.** TBD and both RL agents often leave after a hit, but come back within 20 turns almost every time (97% for TBD, 100% for Coffee Candy, 99% for I&E). The secret keeps for a few turns only.

Two cautions. Twelve games per agent is small, although the pure patterns are too clean to be chance. And hiding did not decide the ranking: two of the five fully readable agents finished 1st and 2nd. Leaking costs something only if the opponent is listening, and most opponents were not modelling at this level.

### 5th: a teammate's rule-based agent, and why rules still mattered

The 5th-place team, (⊙﹏⊙), did not write up its best agent. Member Mehdi Pedram [described](https://www.kaggle.com/competitions/santa-2020/discussion/217537) the purely rule-based agent they built alone before the merge, and later put it at 1455.8, a 9th-place score on its own ([repo](https://github.com/a-pedram/kaggle-mab)).

The idea is the opposite of nagiss's: aim to be slightly better than the opponent, not to maximise. The agent's [source](https://github.com/a-pedram/kaggle-mab/blob/main/agents/ag_newHero.py) is a short priority list. Each turn it takes the first rule that applies:

1. If the opponent has pulled their last machine more than once and I have pulled it at most once, follow.
2. Once every machine has been tried, follow the opponent to any machine they used more than once in the last 60 turns, if I have pulled it at most four times.
3. If my top ten all look excellent (every estimate above 0.64, or no losses yet), go to rule 6.
4. Follow the opponent if their last machine is in my best 70 and I have pulled it more than once.
5. Otherwise try an untouched machine, preferring those the opponent has not tried either.
6. Pull, among my ten best machines, the one I used **longest ago**.

![A queue of Pedram's top ten machines pulled oldest-first; inset: the agent pulls a machine at threshold 70.0, the follower pulls it next at 67.9](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-11.webp)

Rule 6 is the key. Rotating through ten machines hides which one is best, and a follower always arrives one pull late, at 97% of the payout. The estimator behind it is a brute-force posterior median (MIT licence):

```python
def estimate_probab(seq):                    # 1 = my win, 0 = my loss, -1 = opponent pull
    raw_probab1 = k_decay1[:seq.shape[0],:][seq == 1,:]     # p * 0.97^i at my wins
    raw_probab0 = k_decay0[:seq.shape[0],:][seq == 0,:]     # 1 - p * 0.97^i at my losses
    each_probab = raw_probab0.prod(axis=0) * raw_probab1.prod(axis=0)
    half_area = each_probab.sum() / 2
    cum_sum = np.cumsum(each_probab)
    best_estimation = np.argmin(np.abs(cum_sum - half_area))
    return (probabs[best_estimation] * .97**seq.shape[0])
```

`k_decay1` holds, for 1,001 candidate probabilities, the payout chance after `i` earlier pulls. Multiplying the matching rows gives the likelihood of the whole history for each candidate; the cumulative sum finds the median; the last factor decays it to the present. Opponent pulls (`-1`) count only for their decay, never as evidence. That was deliberate: Pedram did not want to trust behaviour that might be a bluff.

**Why it worked.** It beat Guller's agent 77 to 19 and, in Pedram's [follow-up](https://www.kaggle.com/competitions/santa-2020/discussion/222133), several other top ML agents, because it offers no repeat-means-hit signal and ignores the opponent's signals.

**Assessment.** The best return on effort in the top ten: no training data, no model. It also shows the ladder's path dependence. Copies of the same agent stayed stuck near 1000 to 1100 for weeks, below what Pedram called a "strategy barrier" of opponents it handled badly. Against the balanced Neil and Chris agent it wins only 52.8%. It is a counter-strategy, very strong against readers and average against everyone else. Pedram's own summary is fair: every gold agent had some ML in it, but rules were not dead.

### 6th to 8th: no writeups

woody285 (6th), Xrc (7th) and TBD (8th, with Tom Van de Wiele) published no writeups, and this post does not assign them a method. Van de Wiele was active in other teams' threads, comparing expected scores across teams, but did not describe their own agent there. What can be said comes from behaviour in the replay table: woody285's agent is as readable as the two LightGBM leaders, Xrc's gives away nothing on a fresh machine, and TBD's delays its return after about two hits in three. The three finished within 9.8 points of each other, so there is no sign that any of these habits won or lost the race.

### 9th: toshi_k, and what a loss function is worth

toshi_k's [solution](https://www.kaggle.com/competitions/santa-2020/writeups/toshi-k-9th-place-solution) is the cleanest public version of the winning recipe, with training code in a [repo](https://github.com/toshi-k/kaggle-santa-2020): take the true threshold from the API as the target, build 32 features, train LightGBM.

**Features.** Whether the opponent chose this machine one, two and three steps ago; counts and ratios of my pulls, their pulls and my rewards; a point estimate from my own pulls plus nine posterior quantiles; and run lengths, such as how often I pulled before the opponent first arrived. The top feature by importance was the round number: the model learned to behave differently early and late, the schedule nagiss wrote by hand. (A small mismatch: the writeup calls `empirical_win_rate` the posterior expectation, but the code returns the most likely value.)

**Target.** Unlike nagiss and kibuna, toshi_k regresses on the threshold *at that round*, already decayed. So there is no decay multiplication at the end; the argmax is taken on the raw prediction. The core of the [training script](https://github.com/toshi-k/kaggle-santa-2020/blob/master/src/02_lgbm/train.py), abridged (MIT licence):

```python
ALPHA = 0.65
NUM_ROUND = 4000
LEARNING_RATE = 0.05
NUM_LEAVES = 8
MAX_DEPTH = 8

params = {
    'boosting_type': 'gbdt',
    'objective': 'quantile',      # the one line that made the difference
    'alpha': ALPHA,
    'num_leaves': NUM_LEAVES,
    'learning_rate': LEARNING_RATE,
    'max_depth': MAX_DEPTH,
    'bagging_fraction': 0.9,
    'feature_fraction': 0.9,
    'lambda_l1': 0.2,
    'lambda_l2': 0.2,
}
```

Compare the three gradient-boosting designs. They share a loss idea and almost nothing else:

| | nagiss (1st) | kibuna (2nd) | toshi_k (9th) |
| --- | --- | --- | --- |
| Games | 3,000, own agents | 20k to 30k, top-30 teams | not stated |
| Row sampling | 20% | not stated | 5% |
| Target | initial threshold | initial threshold | current threshold |
| Optimism | ${1.02^{\theta}}$ target, faded out | quantile 0.60, then 0.65 | quantile 0.65 |
| Features | 10 | 15 main, 32 in code | 32 |
| Leaves per tree | 4,095 | 253 | 8 |
| Rounds | up to 1,024 | not stated | 4,000 |

A 500-fold range in leaves among solutions this close says that tree size was not what mattered.

**The ablation.** toshi_k published eight submissions:

| Regressor | Loss | Rounds | Learning rate | Final score |
| --- | --- | --- | --- | --- |
| LightGBM | quantile 0.65 | 4,000 | 0.05 | 1449.4 |
| LightGBM | quantile 0.65 | 4,000 | 0.10 | 1442.1 |
| LightGBM | quantile 0.65 | 3,000 | 0.03 | 1438.8 |
| LightGBM | quantile 0.66 | 3,500 | 0.04 | 1433.9 |
| CatBoost | quantile 0.65 | 4,000 | 0.05 | 1417.6 |
| CatBoost | quantile 0.67 | 3,000 | 0.10 | 1344.5 |
| LightGBM | MSE | 4,000 | 0.03 | 1313.3 |
| XGBoost | pairwise ranking | 1,500 | 0.10 | 1173.5 |

![toshi_k's eight submissions on a rating axis, four LightGBM quantile runs clustered near 1440 and the MSE run at 1313.3, above a lane of ten identical Guller agents spread over 163 points](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-16.webp)

The headline gap is 136.1 points from MSE to the best quantile run, but the learning rate changed too (0.03 against 0.05). The closest pair at learning rate 0.03 differs by 125.5, with 1,000 fewer rounds on the quantile side. The bottom lane of the figure is the caution: identical agents spread over 163 points, so one MSE submission is thin evidence. What makes the result believable is agreement. Four quantile runs landed within 15.5 points of each other, all more than 120 above the MSE run, and kibuna saw the same direction with 105 and 30 submissions. The CatBoost gap of 31.8 points, by contrast, is well inside the noise.

**Engineering.** To stay inside 0.25 s, toshi_k computed posteriors in logs to avoid underflow, cached them with an LRU cache keyed by the pull history, dropped slow features, and stopped near 4,000 trees.

**Assessment.** The best starting point if you want to rebuild the recipe: small trees, public code, a readable feature list. The 75 points between this and kibuna's agent have no single explanation; the two compared notes and guessed at rank features and the two-quantile mix. I would add the missing rounding, which toshi_k found afterwards, and luck.

### 10th: Kun Hao Yeh, self-play trained like regression

Kun Hao Yeh started from the RL view and then noticed what the simulator gives away: the **expected** reward of every machine at every step is known, so a learner does not need to sample.

![Two rows of ten machines at the same step: in the RL view only the pulled arm gets a 0/1 label, in the supervised view every arm gets its expected reward as a label](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-9.webp)

The figure shows both consequences. A target of 0.62 instead of a coin flip removes most of the label noise, and computing the expected reward of every machine, not just the pulled one, turns each step into 100 labels instead of one. RL becomes multi-label supervised regression, and the agent pulls the argmax.

**The model.** A small fully connected network over per-machine features: my pulls, the opponent's pulls, my rewards, the average reward, and exponentially decayed traces of "I pulled it recently", "they pulled it recently" and "my last prediction". A trace is multiplied by a discount each step and gets +1 when the event happens, with discounts from 0.1 to 0.9, so the network sees recent and distant history without an LSTM.

**Training.** Kun Hao Yeh tried three opponents: a Bayesian UCB bot, the agent trained against that bot, and itself from the very beginning. Pure self-play worked best: 30 rounds of 50 games, learning rate 0.01 divided by 10 every 10 rounds. That is 1,500 games in total, half of nagiss's replay set, and no download at all.

**What failed.** Q-learning and policy gradient; an opponent reward model with expectimax search; two-step targets, harder to converge and worse than one-step; GRU, LSTM and Transformers; and cloning top players' moves as a 100-class problem (about 40% accuracy, unstable play).

**Model selection.** The run hit the classic self-play cycle: A beats B, B beats C, C beats A. The fix was a set of saved checkpoints: a new agent had to win on average *and* hold about 50% against every previous version.

**Assessment.** The most data-efficient solution in the top ten, and the clearest thinking about what the simulator gives away for free. Its ceiling is the one-step target. Predicting only the immediate reward cannot value hiding or front-running, and the replays agree: this agent is one of the five that repeat after every hit and never after a miss. Coffee Candy, with a multi-step RL objective, learned some disguise; this one had no reason to. The trick itself, replacing a sampled reward by its known expectation and labelling every action, applies to any simulator whose reward probabilities you control.

### The best contrasting entry: pure self-play RL, 16th

Team I&E (Isaiah Pressman and a teammate) finished 16th with "a pure self-play reinforcement learning approach" on a single home GPU. In the comments Pressman did not plan to release the full code, but a [repository](https://github.com/IsaiahPressman/Kaggle_Santa_2020) (MIT licence) is public now, including the environment, the networks and the experiment scripts. Pressman went on to win the first Lux AI season with the same mindset, as the [Lux AI post](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions) describes. The choices here are a template for [multi-agent RL](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) on a budget:

| Problem | Their fix |
| --- | --- |
| The Python environment took about 3 s per episode | GPU tensors of shape environments by 100 machines: a 10,000-game match went from over 30 minutes to 12 seconds |
| Win/loss at the end is too sparse | Per-step reward: expected value of my pull minus that of the opponent's, dense and zero-sum |
| A flat MLP learns per-machine weights | A set-structured layer: each machine's row concatenated with the mean of the other 99, then shared weights |
| Which algorithm | [A2C](/blog/machine-learning/reinforcement-learning/actor-critic-a2c-a3c) and AWAC worked; Q-learning did not; NFSP never converged |

**The set layer** solves a real trap. Feed all 100 rows into one flat network, and it learns that machine 12 was lucky in training. Score each machine alone, and it cannot know whether 5 pulls is a lot in this game.

![One shared weight matrix for 100 machines: machine 37's own row and the mean of the other 99 rows are placed side by side and multiplied by the same weights; cell values are illustrative](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-21.webp)

The repo writes the "mean of the other 99" as a fixed matrix product ([graph_nns.py](https://github.com/IsaiahPressman/Kaggle_Santa_2020/blob/master/graph_nns.py), abridged):

```python
# in __init__
self.transform_features = nn.Linear(in_features, out_features)
self.message_passing_mat = nn.Parameter(
    (torch.ones((n_nodes, n_nodes)) - torch.eye(n_nodes)) / (n_nodes - 1),
    requires_grad=False
)
self.recombine_features = nn.Linear(out_features*2, out_features)

# in forward
features_transformed = self.activation_func(self.transform_features(features))
messages = torch.matmul(self.message_passing_mat, features_transformed)
out = self.recombine_features(torch.cat([features_transformed, messages], dim=-1))
```

`torch.ones - torch.eye` is a 100 by 100 matrix of ones with zeros on the diagonal; divided by 99, multiplying by it averages every row except your own. `requires_grad=False` keeps it fixed. This variant applies a shared linear layer first, then concatenates. Shuffle the machines and the outputs shuffle the same way, which is the property the game has.

**Observation, an accidental ablation.** Seven of their ten best agents used only four numbers per machine: my pulls, their pulls, my rewards and the timestep. The full 1,999 by 3 history failed with an LSTM (unstable) and with a flat network (too slow). Their top agent used a middle road, the last 60 *events* on each machine, because fewer than 1% of high-level games exceed 60 events on one machine.

**Reward.** Rewarding only your own expected value produced greedy play. Subtracting the opponent's made the agent care about denying them. In the replays it left 25% of its hits alone for a turn, a mild version of what Coffee Candy learned.

**Why it stopped at 16th.** New agents usually beat every previous one and the public bots by 55% or more, and then did worse on the ladder, "some sort of strategic rock-paper-scissors effect". They ended by submitting half-trained agents and continuing whichever did well.

**Assessment.** An excellent engineering result: a 150-fold faster environment, on one GPU, with no replays. What it lacked is visible next to Coffee Candy: opponents outside its own family, and a supervised estimator to start from. The vectorised environment and the set layer transfer to almost any game with interchangeable objects. Their conclusion, that the method had a much higher ceiling than they reached, looks right in hindsight.

### Every other writeup, grouped by approach

Counting every post-deadline thread that describes a final agent (the writeups tab plus forum topics titled "solution", "approach" or "place"), I found **23 writeups, all covered in this post**: the seven above from the top ten, 16th above, and fifteen more. Ranks are final leaderboard ranks; the rest, grouped by approach:

- **Replay-trained regressors, then greedy (the winning recipe, at smaller scale).** 18th, Davide & Felipe ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217105)): 25k scraped matches, 15 features, more than 250 million rows weighted by agent score, "pure greedy LightGBM"; softmax, UCB, blending, LSTM and XGBoost all failed to beat the single greedy model. 19th, 1 Million Monkeys ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217327)): LightGBM explained about 67% of threshold variance at steps 600 to 1000 versus 55% for the exact Bayesian posterior (83% versus 73% at steps 1500 to 2000). That 10 to 12 point gain is the best public measurement of **what reading the opponent is worth** in accuracy. They also trained an LSTM on the opponent's belief; it explained only about 10% of the variance yet clearly raised win rates, because playing on the opponent's belief both front-runs them and hides your own. All of it sat inside a randomised mixed strategy. 23rd, TheoKanning ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217903)): a 421-parameter Keras regressor on 45 million rows from agents rated 1200+, stronger with every 5 million rows added; identical copies ranged from 1100 to 1332. 24th, DHZM ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216779)): no model at all, just the average threshold over replay data grouped by my pulls, their pulls and my rewards, plus copy rules. 27th, Ehsan ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216425)): threshold regression on scraped data with statistics features. 67th, Kirderf ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221601)): LightGBM on 80M steps from agents rated 900+, plus extra copies of the best model as insurance.
- **Bayesian and UCB bandits with opponent heuristics.** 14th, Matt Motoki's team ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221529)) deserves a closer look, because it beat the winner's notebook in the 10,000-game test. Their own repository is gone, but a [fork](https://github.com/Chandanpanda/candy-canes) keeps the roughly 100-line agent. It ranks machines by posterior mean plus one standard deviation. If the opponent pulled a machine at least twice in the last 10 turns, it *temporarily* pretends all those pulls paid; if exactly once in the last 101 turns, that it missed; and it does not apply the boost to machines it already estimates below 0.25. It also runs two beliefs, one that ignores the opponent's decay and one that counts it, moving from the first to the second as a machine is used: overrating machines the opponent likes makes the agent fight for them early. Pedram's rotation beats it about 90% of the time, since those hard-coded readings are easy to feed. 22nd, Neil and Chris ([code](https://github.com/neilslater/santa2020_shared)), wrote no post but published the agent: a Bayesian estimate corrected by a small neural network, two UCB-style variants, and a classifier that picks between them from the opponent's statistics. 39th, Mike Heald ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221531)): UCB1 with a neural net estimating Q, where opponent pulls shrink the count N. 57th, Jason ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216458)): Bayesian UCB with c = 1.0 plus a logistic bonus for opponent pulls. 25th, billxbf ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217083)): "exploit only", with a term for the pull-count difference between you and the opponent replacing exploration. 55th, somnambWl ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216191)): value = reward probability plus information gain, with planned, deliberately unpredictable revisits.
- **Hand-written scoring and copy rules.** 33rd, John Macgillivray ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216748)): a weighted heuristic score per machine grown from a public notebook. 42nd, Michael Maguire ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/218236)): two public estimators combined, greedy play, following the opponent under conditions. 62nd, Ken Miller ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216682)): greedy on decayed win rate, follow any machine the opponent pulls twice, never revisit right after a reward. 335th, James McGuigan ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221658), posted as 409th): "copy opponent move unless win".

## What did not work

The writeups are unusually candid, and the failures line up.

- **Reinforcement learning on the raw game.** kibuna's RL stopped 523 points short of the quantile model; Kun Hao Yeh dropped Q-learning and policy gradient; I&E could not make NFSP converge. *Why:* the reward is a coin flip, the credit for a disguise arrives hundreds of steps later, and the state is hidden. *Assessment:* the failures are about setup, not the family. Every RL agent that worked replaced the coin flip with its known expectation, and the strongest one also received threshold estimates as input.
- **Validating self-play agents against themselves.** I&E's agents beat all predecessors and the public notebooks by 55% or more, then did worse on the ladder. *Assessment:* expected, given the cross-table near the top of this post. The [Rock Paper Scissors post](/blog/machine-learning/learn-from-kaggle/kaggle-rock-paper-scissors-solutions) in this series is built around this trap.
- **Raw sequences into a policy network.** I&E's LSTM over 1,999 steps was unstable, and Kun Hao Yeh's GRU, LSTM and Transformers did not help. Guller's and the Monkeys' LSTMs did work, as supervised estimators *per machine*. *Assessment:* the split is about the training signal. A dense label at every step can train a long LSTM; a noisy reward could not.
- **Behaviour cloning.** Copying top players' moves as a 100-class label reached about 40% accuracy and played unstably. *Assessment:* a greedy agent's choice among near-equal machines is close to arbitrary, so the action is a poor label. The threshold behind it is a good one.
- **Pessimism.** kibuna's quantiles below 0.5 lost to plain regression, and in my simulation the 40th percentile lost by 88 candies. *Assessment:* one of the few results here you can treat as settled.
- **Casual deception.** nagiss tried several ways to hide information and "they all failed". *Assessment:* a random bad pull costs you a candy and tells the opponent little. Guller's version worked because it was priced, move by move, against a model of what the opponent would learn.
- **Complicating the greedy rule.** Davide & Felipe tried softmax, UCB bonuses, blending and hard-coded repeats on top of LightGBM; the single greedy model won. *Assessment:* once the estimate itself is optimistic, a second exploration mechanism double-counts.

## Lessons

**1. If replays give you the hidden state as a label, learn the state first.** The threshold was hidden during the game and visible in the logs afterwards, which turned the problem into regression on thousands of labelled games: the [offline-data regime](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets), except you infer what players could not see instead of imitating what they did. It is the cheapest route to the top, and the best RL agent used it as a foundation.

**2. Put exploration in the loss target.** nagiss's ${1.02^{\theta}}$ target, the 0.60 and 0.65 quantiles of kibuna and toshi_k, and Guller's 60th percentile all lift the estimate where uncertainty is high. Two teams measured the quantile change on the ladder: 79 and 136 points.

**3. The opponent's actions are your second sensor.** Every agent in the matrix used them. The Monkeys measured the value: 10 to 12 points of explained variance over the exact single-player posterior.

**4. Your actions are their second sensor.** Half of the top ten revealed the result of every first pull on their next move. Disguise pays only when it costs the opponent more than it costs you, and only against opponents who are listening.

**5. Measure the noise before you believe a result.** Ten copies of one agent spread over 163 points. Use expected reward instead of realised reward, thousands of games, and several different opponents, because who beats whom does not chain.

### If you enter a competition like this

- Check in week one whether replays expose hidden state; if they do, build the downloader before the agent.
- Write the exact posterior before any model, and check it against the environment's source code, down to the rounding.
- Tune exploration by quantile or target transform, against a fixed pool of diverse opponents, and score games by expected reward.
- Look at your own replays the way an opponent would: does your next move reveal your last reward?
- Submit strong copies early and keep submitting them. The winning submission here was four weeks old at the deadline.

## References

Ranks and scores come from the final leaderboard; ratings of individual submissions, match records and replays come from Kaggle's public episode service, read in December 2026.

**Competition**

- [Competition page](https://www.kaggle.com/competitions/santa-2020)
- [Organisers' recap](https://www.kaggle.com/competitions/santa-2020/discussion/222028)
- [Game source code](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/mab/mab.py)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | nagiss | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/218453) | [notebook](https://www.kaggle.com/nagiss/imaginary-rudolph-prize-solution) | none found |
| 2nd | kibuna | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/221030) | [notebook](https://www.kaggle.com/kibuna/santa2020-lightgbm-quantile-agent) | none found |
| 3rd | Coffee Candy | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/220634) | none found | none found |
| 4th | Dmitriy Guller | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/216536) | not released | none found |
| 5th | (⊙﹏⊙), member Mehdi Pedram | [agent](https://www.kaggle.com/competitions/santa-2020/discussion/217537) · [rules vs ML](https://www.kaggle.com/competitions/santa-2020/discussion/222133) | [repo](https://github.com/a-pedram/kaggle-mab) · [agent file](https://github.com/a-pedram/kaggle-mab/blob/main/agents/ag_newHero.py) | none found |
| 6th to 8th | woody285, Xrc, TBD | no writeup | none found | none found |
| 9th | toshi_k | [writeup](https://www.kaggle.com/competitions/santa-2020/writeups/toshi-k-9th-place-solution) | [repo](https://github.com/toshi-k/kaggle-santa-2020) · [training script](https://github.com/toshi-k/kaggle-santa-2020/blob/master/src/02_lgbm/train.py) | none found |
| 10th | Kun Hao Yeh | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/220525) | none found | none found |
| 14th | Looking for teammates | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/221529) | [fork](https://github.com/Chandanpanda/candy-canes) (original removed) | none found |
| 16th | I&E | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/217020) | [repo](https://github.com/IsaiahPressman/Kaggle_Santa_2020) · [network file](https://github.com/IsaiahPressman/Kaggle_Santa_2020/blob/master/graph_nns.py) | none found |
| 18th | Davide & Felipe | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/217105) | | |
| 19th | 1 Million Monkeys | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/217327) | | |
| 22nd | Neil and Chris | no writeup | [repo](https://github.com/neilslater/santa2020_shared) | |
| 23rd | TheoKanning | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/217903) | | |
| 24th | DHZM | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/216779) | | |
| 25th | billxbf | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/217083) | | |
| 27th | Ehsan | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/216425) | | |
| 33rd | John Macgillivray | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/216748) | | |
| 39th | Mike Heald | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/221531) | | |
| 42nd | Michael Maguire | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/218236) | | |
| 55th | somnambWl | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/216191) | | |
| 57th | Jason | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/216458) | | |
| 62nd | Ken Miller | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/216682) | | |
| 67th | Kirderf | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/221601) | | |
| 335th | James McGuigan | [discussion](https://www.kaggle.com/competitions/santa-2020/discussion/221658) | | |

**Related posts on this blog**

- [Lux AI season 1](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions)
- [Rock Paper Scissors](/blog/machine-learning/learn-from-kaggle/kaggle-rock-paper-scissors-solutions)
- [Santa 2024 perplexity puzzle](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions)
- [Actor-critic, A2C and A3C](/blog/machine-learning/reinforcement-learning/actor-critic-a2c-a3c)
- [Exploration vs exploitation](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension)
- [Markov decision processes](/blog/machine-learning/reinforcement-learning/markov-decision-processes)
- [Multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals)
- [Nash equilibria and game theory for MARL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl)
- [Offline RL](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets)
