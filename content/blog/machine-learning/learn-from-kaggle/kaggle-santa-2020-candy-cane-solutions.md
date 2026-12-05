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
readTime: 18
---

> **TL;DR.** Santa 2020 (December 8, 2020 to February 1, 2021, 792 teams) put two agents in front of the same 100 candy cane machines for 2,000 rounds. Every machine had a hidden payout threshold, and every pull by either player shaved 3% off it. The winner, **nagiss**, and the runner-up, **kibuna**, both used **LightGBM trained on thousands of leaderboard replays** to predict each machine's hidden threshold, then pulled the best one greedily. The clearest evidence in the whole competition comes from kibuna's own table: his reinforcement learning agent peaked at **997.9**, his LightGBM quantile agent at **1521.1**. **The lesson:** when replays hand you the hidden state as a label, a regression model beats a policy you have to discover by trial and error. Learn the state, then act on it.

![The approach strip for Santa 2020: five families from Rules to Hybrid, with Imitation lit because the winner learned from leaderboard replays](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-1.webp)

Every competition post in this series opens with the same strip of five approach families, and the strip above is the mental model for this one. A note on the lit box. The strip has no "supervised learning" slot, and nobody in the top four cloned an opponent's actions. The family that fits is Imitation in its wider sense: the agent's intelligence was learned offline from other people's leaderboard games, not from self-play and not from hand-tuned rules. The difference matters, and the winning solution section shows exactly where it lies.

Kaggle's Santa competition is usually an optimisation puzzle (the [Santa 2024 perplexity puzzle](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions) is a typical one). In 2020 it became a simulation, and the 4th-place finisher, disappointed at first, ended up calling it "more interesting than any optimization challenge could've been".

## The game in 60 seconds

![Game card: a 10 by 10 grid of machines with hidden thresholds, both players' last pulls marked, and an inset showing a threshold of 80 halving after 23 pulls](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-2.webp)

Picture a hallway of 100 vending machines and two kids who each get 2,000 coins. Each machine has a hidden generosity, a threshold drawn uniformly from 0 to 100. Put a coin in and it pays a candy cane with probability about threshold over 100. Here is the twist: every coin inserted, by either kid, makes that machine 3% stingier for good. Each kid can see which machine the other one used last round, but not whether the other kid got a candy cane. Whoever has more candy after 2,000 rounds wins.

Look at the inset of the game card. A machine that starts at threshold 80 drops to 59.0 after 10 pulls, 43.5 after 20, and is below half (39.7) after 23. Generous machines do not stay generous, and the opponent is draining the same ones you are.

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

The ladder is the shared one from the series' orientation post, *How Kaggle simulation competitions work*: a Gaussian skill rating starting at $\mu_0 = 600$, about eight episodes a day against similarly rated agents, and **the margin of victory ignored**. Winning by one candy cane counts as much as winning by fifty. The competition drew 792 teams, 919 competitors and 24,724 submissions; the prize was Kaggle merchandise for the top five, plus medals.

## What made it hard

**The state is hidden, but it leaks.** Your own pulls give you a noisy reading of a machine. The opponent's pulls give you a second reading for free: if they keep pulling machine 37, they are probably getting paid there. That is why every top writeup counts the opponent's repeat pulls. You only see their actions, but actions are a function of their private rewards, so the actions carry that information.

**The resource is shared and depleting.** In a classic [explore versus exploit](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension) bandit, a good arm stays good forever and the only cost of exploring is the reward you gave up. Here a good arm is a race. The moment you find a generous machine, the opponent can see you found it, and both of you start draining it. kibuna put it bluntly: "The goal is not to get as many reward as possible, but to get more reward than opponent's. Even if there are undiscovered better bandits, it doesn't matter as long as the opponent doesn't pull it neither."

**The outcome is noisy.** Two thousand coin flips per side is a lot of variance. Dmitriy Guller (4th) measured it: the standard deviation of the gap between the actual score difference and the expected score difference was 26.5 candy canes. With that noise, an agent that expects to finish 10.5 candies ahead wins only 65.4% of the time ($\Phi(10.5 / 26.5)$, which I recomputed as 0.654). Small strength gaps are invisible in a few games, which makes both local evaluation and the public ladder slow to tell good agents from lucky ones.

The most important practical fact was a data fact. Kaggle exposed an API for downloading episode replays, and as toshi_k (9th) noted, "We can see the true value of `threshold` at each round in the response of API." The hidden state was hidden only during the game. Afterwards, it was a label.

## Scorecard

| Rank | Team | Family | Key idea | Source |
| --- | --- | --- | --- | --- |
| 1 | nagiss (1536.2) | Imitation: supervised LightGBM + greedy | Two LightGBM models predict each machine's initial threshold from 10 features, one trained with a built-in optimism; blend shifts from optimistic to plain over the game; pull the argmax | [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/218453), [notebook](https://www.kaggle.com/nagiss/imaginary-rudolph-prize-solution) |
| 2 | kibuna (1534.5) | Imitation: LightGBM quantile regression | 20k to 30k replays from top teams; predict the 60th percentile of the threshold before step 750 and the 65th after | [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221030) |
| 3 | Coffee Candy (Shane, Yijia) (1531.0) | Hybrid: threshold models + RL | About 45k replays; LSTM and tree threshold estimators, plus SEED RL policies with V-trace; which family produced the best submission is not stated | [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/220634) |
| 4 | Dmitriy Guller (1524.1) | Hybrid: Bayesian + opponent model | Exact posterior from own pulls, an LSTM estimating the opponent's posterior, and deliberate deception | [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216536) |
| 9 | toshi_k (1449.4) | Imitation: LightGBM quantile regression | 32 features, quantile 0.65; code public | [writeup](https://www.kaggle.com/competitions/santa-2020/writeups/toshi-k-9th-place-solution), [repo](https://github.com/toshi-k/kaggle-santa-2020) |
| 16 | pure self-play RL team | RL self-play | GPU-vectorised environment, a set-structured network, A2C and AWAC, zero-sum expected-value reward | [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217020) |

The top three finished within 5.2 rating points of each other (1536.2 to 1531.0). With the noise described above, read the top three as a tie between approaches that all predicted the hidden threshold, and read the order as partly luck. nagiss said as much.

## The winning solution, explained

### Intuition: stop learning a policy, learn the hidden number

Every decision in this game reduces to one question: which machine has the highest current threshold? If you knew the 100 thresholds, the right play would be nearly trivial: pull the best one. The hard part is the estimate, not the policy.

So nagiss did not train an agent to play. He trained a model to answer the question, and made the agent a one-line argmax over its answers. The replays supplied what reinforcement learning would have needed millions of episodes to infer: for every step of every game, the true threshold of every machine, alongside everything a player could observe at that moment. That is a supervised regression dataset. Gradient-boosted trees are very good at supervised regression on a few dozen numeric features. The game had quietly become a tabular problem.

### Mechanism

![The winning pipeline: 3,000 replays become one row per step and machine, two LightGBM models, a blend that shifts over the game, then decay and argmax](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-4.webp)

Read the pipeline left to right. The left end is a dataset, not a simulator.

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

Every optimism device lifts every estimate, by different amounts. And the toy uses only my own pulls. What the winning models added on top of this posterior was the opponent's pull pattern, learned from replays rather than written by hand.

### The parts that were not the model

Three non-model choices in nagiss's writeup are worth copying.

- **Validate on wins, not on average reward.** He played each new agent about 1,000 games against his strongest existing agent, judged each game by expected reward, and called the new agent better if it won more than half. He avoided the mean of expected rewards because "there might be agents who sometimes fail very badly but have a good win rate". The ladder counts wins, so the validation counted wins.
- **Submit the maximum.** "Luck is also an important factor. I submitted the maximum number of agents to make the most of the luck factor." With a five-submissions-a-day cap and a noisy rating, more copies of a strong agent means more draws at a high final rating, and only the best counts.
- **Read the old forums.** He learned of the replay API, and with it the dataset, from earlier simulation competitions' discussions.

## Runners-up and the best contrasting approach

### 2nd: kibuna, and the cleanest experiment of the competition

![Bar chart from kibuna's own table: UCB-like rules 951.9, reinforcement learning 997.9, LightGBM regression 1442.1, LightGBM quantile regression 1521.1](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-3.webp)

kibuna's writeup includes something rare: one person's best score with four families on the same game, measured on the same ladder (as of February 21). The bars are to scale. Rules and RL sit together near 950 to 1,000; the two LightGBM agents are about 450 to 520 points higher. The gap between his RL agent and his quantile agent is 1521.1 minus 997.9, which is **523.2 rating points**. On his own account of what went wrong: "Reinforcement learning. It was quite difficult for me to train models with this volatile reward/outcomes."

Like nagiss, he predicted the initial threshold and pulled the argmax of prediction times decay. His data was 20k to 30k episodes from the top 30 teams (agents rated at least 1100), refreshed until the episode-listing API was switched off in the last week; his 15 features mirrored nagiss's, plus hit rates and ranks across the 100 machines.

Two details in his writeup sharpen nagiss's lesson. First, he evaluated with a less noisy metric than wins: the cumulative difference in chosen threshold between two agents, which he found far more stable than reward over a few hundred games. Second, he chose quantile regression partly as a deception device: he suspected most strong teams were doing "threshold prediction and greedy", and shifting to an upper quantile changed his agent's behaviour enough to be harder to read while keeping a high expected reward. Quantiles below 0.5, the pessimistic direction, made agents weaker.

### 3rd: Coffee Candy, both families at once

Shane and Yijia downloaded about 45k replays and built both kinds of agent: probability-estimation models (LSTM and trees, averaged, argmax on top), and RL policies trained on GCP with SEED RL and V-trace, rewarded in "level" form $f(\text{me})$ or "difference" form $f(\text{me}) - f(\text{opponent})$, against opponents sampled from public notebooks, their fitted models and recent self-play checkpoints.

Their validation table is a good picture of the field. Against public baselines their agent had expected win rates between 94.6% and 99.9%. Against their own LSTM threshold model, 77.6%. Against two of their own submitted checkpoints, 55.0% and 49.8%. The writeup does not say which of the two families produced the submission that finished 3rd. That fact is missing, so this post files them as Hybrid rather than guess.

### 4th: Dmitriy Guller, the game as poker

Guller's writeup is the best essay on why this was not a textbook bandit. He argued the exploration dilemma barely mattered; the decay and the opponent made the game "mostly about immediate exploitation of any good bandit you come across". The real game was information: use what your own pulls tell you, infer what the opponent knows from theirs, and stop the opponent doing the same to you.

His agent had three parts. An **exact discrete posterior** over each machine's 101 possible thresholds, updated by Bayes' rule from his own pulls (the toy above uses his formula). An **LSTM over the full 1,999-step sequence**, one sequence per machine, whose only inputs were "did the opponent pull it" and "did I pull it" at each step, trained with KL divergence to output the opponent's posterior. He multiplied the two estimates together. Then **deception**.

![Filmstrip of what pull patterns telegraph: once then leave means a miss, twice means hit then miss, four times means hit, hit, miss, miss; always pulling four times hides the count](/imgs/blogs/kaggle-santa-2020-candy-cane-solutions-6.webp)

The filmstrip shows his examples. Pull a fresh machine once and leave, and you have told the world you got nothing. Twice and leave: probably a hit then a miss. Four times and leave: probably hit, hit, miss, miss. In Bayesian terms the first few updates are the most informative, and you are publishing them. His first counter was to pull every fresh machine four times before leaving (unless the opponent joined first), so an observer cannot tell zero rewards from one or two. His second was to run his own LSTM on himself, predict what each of his 200 possible move-and-outcome combinations would reveal, and penalise moves that pushed the opponent's "image" of his posterior toward the truth. Deception costs expected reward by definition; the art was choosing a penalty where the opponent lost more than he did. This is [the game-theoretic view](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl) turning up in a Christmas game: he described the game as having, by gut feeling, a single equilibrium, "more like poker" than rock paper scissors.

### The best contrasting entry: pure self-play RL, 16th

The strongest RL agent with a public writeup finished 16th: "a pure self-play reinforcement learning approach" on a single home GPU. Their choices are a template for [multi-agent RL](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) on a budget:

| Problem | Their fix |
| --- | --- |
| The Python environment took about 3 s per episode | Rewrote it as GPU tensors of shape environments by 100 machines. A 10,000-game match went from over 30 minutes to 12 seconds, more than 150 times faster |
| Win/draw/loss at the end is too sparse | Per-step reward of the expected value of my pull minus the expected value of the opponent's pull: dense and zero-sum |
| A flat MLP learns per-machine weights, so a machine that was lucky in training gets favoured forever | A set-structured layer: each machine's row is its own features concatenated with the mean of the other 99 machines, then a shared weight matrix, so the net is unbiased across machines but still sees context |
| Which algorithm | [A2C](/blog/machine-learning/reinforcement-learning/actor-critic-a2c-a3c) and AWAC worked; Q-learning did not; NFSP never converged |

Their best observation was a per-machine "event list" of up to 60 pulls (60 because fewer than 1% of high-level games had more on one machine), flattened into an 8-layer residual network. Each new agent beat all the previous ones. That is the self-play promise, and it still finished 16th.

## What did not work

The writeups are unusually candid, and the failures line up.

- **Reinforcement learning, for most people who tried it.** Beyond kibuna's 523-point gap, Coffee Candy's full SEED RL pipeline is not shown to be their best family.
- **Validating self-play agents against themselves.** The 16th-place team found agents that beat all previous agents and the public notebooks by margins of 55% or more, then did worse on the real ladder. They suspected "some sort of strategic rock-paper-scissors effect". An agent trained only against its own lineage overfits that lineage. This is the same trap the *Rock Paper Scissors* post in this series is built around, and it reappears in *Hungry Geese*.
- **Feeding raw sequences to a network.** The 16th-place team's LSTM over the full 1,999-step history was unstable, and a feedforward net on the 5,997-dimensional flattened version was too slow to train. Guller's sequence LSTM did work, but as a supervised estimator with a KL target, not as a policy.
- **Pessimism.** kibuna's quantile models below 0.5 lost to plain regression.
- **Hiding information, done casually.** nagiss tried several strategies to avoid giving information to the opponent, and "they all failed". He added that the top teams seemed to manage it and that he should have tried more. Deception was worth something, but only when it was precise.
- **Too many features.** toshi_k (9th) dropped features that slowed the agent into timeouts under the 0.25 s step limit, and capped LightGBM at about 4,000 trees for the same reason. CatBoost came close to LightGBM but never matched it, and XGBoost with a pairwise ranking loss was worse than quantile regression.

## Lessons

**1. If replays give you the hidden state as a label, learn the state, not the policy.** The threshold was hidden during the game and visible in the logs afterwards. That turned the problem into regression on tens of thousands of labelled games, which is the [offline-data regime](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) with a twist: you are not learning to imitate anyone's actions, only to infer what they could not see. A greedy argmax on a good estimate beat policies learned from scratch.

**2. Put exploration in the loss target.** nagiss's ${1.02^{\theta}}$ target and the 0.60 and 0.65 quantiles of kibuna and toshi_k all shift the estimate upward where uncertainty is high. Optimism under uncertainty, without a separate exploration rule.

**3. The opponent's actions are your second sensor.** Repeat pulls, decay-corrected pull counts, the Gini of their choices, and Guller's LSTM over their pull sequence all read the opponent's private rewards off their behaviour.

**4. Your actions are their second sensor.** Deception costs reward and only pays when it costs the opponent more. Guller made it work; nagiss tried and failed. If you add it, measure it.

**5. Evaluate the way the ladder scores.** Wins count, margins do not. Use win rate, or a lower-variance proxy that tracks it (expected reward differences, chosen-threshold differences, $\Phi$ of the expected gap), and use enough games to beat a 26.5-candy noise floor. And since luck is real, submit as many strong copies as the cap allows, as both 1st and 2nd did.

### If you enter a competition like this

- Check in week one whether replays expose hidden state. If they do, build the replay downloader before the agent.
- Write the decision rule as "estimate, then argmax" first. Only move to a learned policy if the estimate cannot capture something the policy needs.
- Build features from the opponent's behaviour, and assume the opponent is building features from yours.
- Choose your exploration by quantile or target transform, and tune it against your best agent in head-to-head win rate.
- Keep a fixed pool of diverse opponents for validation, including public notebooks, so self-play does not overfit its own lineage.
- Budget the per-step time limit from day one; model size is a timeout risk.

## References

**Competition**

- [Santa 2020: The Candy Cane Contest, competition page](https://www.kaggle.com/competitions/santa-2020) (facts from the competition, timeline, rules and leaderboard pages)
- [Organisers' recap](https://www.kaggle.com/competitions/santa-2020/discussion/222028)

**Writeups by rank**

- 1st, nagiss: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/218453)
- 2nd, kibuna: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221030)
- 3rd, Coffee Candy: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/220634)
- 4th, Dmitriy Guller: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216536)
- 9th, toshi_k: [writeup](https://www.kaggle.com/competitions/santa-2020/writeups/toshi-k-9th-place-solution)
- 16th, pure self-play RL team: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217020)

**Code**

- 1st, nagiss: [Imaginary Rudolph prize solution notebook](https://www.kaggle.com/nagiss/imaginary-rudolph-prize-solution)
- 9th, toshi_k: [toshi-k/kaggle-santa-2020](https://github.com/toshi-k/kaggle-santa-2020)

**Papers and other sources**

- No papers or outside sources are cited beyond the writeups and code above.
