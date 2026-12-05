---
title: "Kaggle Hungry Geese: self-play priors, behaviour cloning and a 1.3-point finish"
date: "2026-12-03"
publishDate: "2026-12-03"
description: "A synthesis of the Hungry Geese writeups: a four-player snake game on an 11 by 7 torus where the open-source HandyRL team won by 1.3 rating points over a behaviour-cloning plus MCTS agent, why the winner's own writeup is gone, and what the runners-up teach about priors, search under a one-second clock, replay curation and a public-bot monoculture."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "self-play", "mcts", "behavior-cloning", "handyrl", "multi-agent"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 18
---

> **TL;DR.** Hungry Geese (January 26 to August 9, 2021, 879 teams) was Snake for four players on an 11 by 7 board that wraps at the edges, with one second per move. **HandyRL**, the team that open-sourced its reinforcement learning library early in the competition, finished 1st with **1312.8**. **Goosebumps** finished 2nd with **1311.5**, a gap of **1.3 rating points**, using behaviour cloning on curated replays plus Monte Carlo Tree Search. 3rd place was 72.4 points further back. The 1st-place writeup was **deleted**, so the winner's final architecture, search and compute are unknown, and this post does not reconstruct them. What survives is enough for the main lesson: **in a short tactical game with a tight clock, search can only polish the prior you give it, and self-play produced better priors than cloning the leaderboard.**

![The approach strip for Hungry Geese: five families from Rules to Hybrid, with RL self-play lit](/imgs/blogs/kaggle-hungry-geese-solutions-1.webp)

Every competition post in this series opens with the strip above, and this one needs a sentence on why the green box is lit rather than Hybrid. The only verified fact about the winner's method is that it was built on HandyRL, a distributed self-play reinforcement learning library. The 2nd-place team writes that HandyRL combined its network with a fast search "in the end", so search was very likely part of the final agent, but its type is not on record. The family we can defend is RL self-play; the search on top is reported second-hand.

The cast recurs: the HandyRL authors took 5th in [Google Research Football](/blog/machine-learning/learn-from-kaggle/kaggle-google-research-football-solutions) as TamakEri, and two of the Goosebumps went on to win Lux AI Season 1 with pure RL.

## The game in 60 seconds

![Game card: an 11 by 7 wraparound board with four geese, two food cells, four moves and a one second clock](/imgs/blogs/kaggle-hungry-geese-solutions-2.webp)

Four geese share a small board. Every step, all four choose north, south, east or west at the same moment; none can turn straight back on itself. Walking off the right edge brings you in on the left, and the same for top and bottom, so the board is a torus with no walls. Eat a food cell and you grow by one segment. There are always at least two food cells on the board. Every 40 steps each goose loses a segment whether it ate or not, so standing still is slow starvation. If your head runs into any body, yours or another's, you are out. The game lasts 200 steps.

As a [multi-agent](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) decision problem, seen from one goose:

| Element | Hungry Geese |
| --- | --- |
| State | fully observed: every goose's body, every food cell, the step number |
| Players | 4, moving simultaneously; placement decides the rating update |
| Action | N, S, E or W, never the reverse of the last move: 3 legal moves per goose |
| Transition | deterministic, except where new food appears |
| Horizon | 200 steps; each goose loses one segment every 40 steps |
| Reward | survival time weighted by length; on the ladder only the finishing order counts |
| Budget | 1 s per step plus a 60 s overage pool for the whole game; 100 MB submission |
| Ladder | Gaussian skill rating starting at 600, about 8 games per submission per day, margin ignored |

The competition opened on January 26, 2021. Submissions closed on July 26, final games ran from July 27 to August 9, and the API counts 879 teams and 33,296 submissions (the organisers' recap says 875 teams; we use the API figure). There was no prize money: Kaggle sent merchandise to the top team on seven monthly dates, with no repeat winners, plus the usual medals.

## What made it hard

**The branching factor is small per goose and large per step.** Each goose has 3 legal moves, so one step of the game has ${3^4 = 81}$ joint outcomes while all four are alive. Two steps ahead is ${81^2 = 6{,}561}$. The worst traps close 10 to 20 steps after you enter them.

**The clock is one second, and most teams searched in Python:**

| Search implementation | Rate on Kaggle's servers | Source |
| --- | --- | --- |
| PUCT MCTS with a neural network, pure Python, no ONNX | 20 to 50 iterations per second | Goosebumps (2nd) |
| DUCT with a CNN, Numba hot paths, 1 PyTorch thread | about 40 to 60 iterations per move | takedarts (5th) |
| Hand-written MCTS, heuristic value, Numba | 30k to 40k states per second | LiamK's rules agent (Goosebumps) |
| The same agent ported to Rust | 300k to 400k states per second | LiamK's rules agent (Goosebumps) |

Neural search got dozens of looks per move, hand-written search hundreds of thousands, and the neural agents won anyway: the value was in the quality of each look.

**The opponents are unpredictable in a way that kills you.** With four geese moving at once, the most common way for a strong agent to lose was a head-on collision with a goose that "should not" have turned that way. LiamK's diagnosis of his rules agent is the clearest sentence in the competition: the search "would be very confident that an opponent would move in a certain direction, and pick the optimal conditional move, and then the opponent would do something completely different." 

## Scorecard

![Final ratings of the top nine: 1st and 2nd are 1.3 points apart and 72.4 points clear of 3rd](/imgs/blogs/kaggle-hungry-geese-solutions-3.webp)

Two agents in a league of their own, then seven within 15.6 points. The recap describes the top two "swapping places throughout the final weeks".

| Rank | Team | Rating | Family | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | HandyRL (kyazuki and a now-deleted account) | 1312.8 | RL self-play (+ search, type unknown) | Distributed self-play with their own open-source library | [writeup (deleted)](https://www.kaggle.com/competitions/hungry-geese/discussion/263279); [library](https://github.com/DeNA/HandyRL) |
| 2 | Goosebumps (LiamK, IsaiahP, Vishal Singh) | 1311.5 | Hybrid: cloning + MCTS | Clone only games whose *weakest* player is strong; PUCT search; adaptive overage | [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/goosebumps-goosebumps-solution-2nd-place) |
| 3 | NejuMixWATORI | 1239.1 | Hybrid: cloning, then RL, then MCTS | AlphaZero-like loop; step 199 treated as terminal | [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/nejumixwatori-3rd-place-solution) |
| 4 | Goose luck | 1236.6 | RL self-play (HandyRL) | Near-default HandyRL, rich input channels, flip and shift test-time augmentation, no search | [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/goose-luck-4th-place-solution) |
| 5 | takedarts | 1233.2 | RL self-play (AlphaZero from scratch) | No external data, no RL library, DUCT search with a custom exploration term | [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/takedarts-5th-place-solution-geesezero) |
| 6 | Daewoo Myoung | 1225.2 | RL self-play (HandyRL) + ensemble | Argmax over the summed outputs of the top 3 models | [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/daewoo-myoung-6th-place-solution) |
| 7 | CGILAB x H2O.ai | 1224.9 | Hybrid | Supervised learning + MCTS + heuristics | [writeup](https://www.kaggle.com/competitions/hungry-geese/discussion/263486) |
| 8 | TCOR3 team (nagiss, KKT 89) | 1224.1 | RL self-play (AlphaZero) | AlphaZero with an NNUE-style MLP | [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/tcor3-8th-place-solution) |
| 9 | THE GOOSE IS LOOSE | 1223.5 | Hybrid: RL + rules | HandyRL net + alpha-beta lookahead + flood fill + rules, and a detector for the public HandyRL bot | [writeup](https://www.kaggle.com/competitions/hungry-geese/discussion/255931) |

All of the top nine used a neural network; the argument was *where its knowledge came from* and *how much search to stack on top*. 1312.8 minus 1311.5 is 1.3, which the recap rounds to "a single leaderboard point".

## The winning solution, explained

### What we know, and what we do not

The 1st-place post (discussion 263279, posted August 9, 2021, 26 messages) now returns "[Deleted Topic]". HandyRL's README still links to it. Here is the full inventory of what can be verified:

| Claim about the winner | Status | Source |
| --- | --- | --- |
| Built on HandyRL, released by the team early in the competition | verified | HandyRL post 218190, recap 264053 |
| The *public* shared model took 1 day on 1 GPU + 64 CPUs | verified, public model only | 218190 |
| The public model's config: TD policy and value targets, $\gamma = 0.8$, forward_steps 32, $\lambda = 0.7$ | verified, public model only | 218190 |
| A network combined with fast compiled search "in the end" | second-hand, from the 2nd-place writeup | 263686 |
| Final architecture, search algorithm, training compute | **unknown** | deleted |

Japanese press (a secondary source) credits engineers from DeNA and quantum, with most training on quantum's machines. Nothing else about the final agent is on record, so this post draws no diagram of it and explains the public half instead.

### Intuition: let the agent teach itself what a trap looks like

Behaviour cloning learns what an average strong player *does*; self-play learns what *works*, because every outcome flows back into the policy that played it. An agent that has died in a corridor thousands of times in training has a sharper sense of danger than one that copied players who mostly avoided it. That matters most when the network is the **prior** for a one-second search, which mostly explores the moves its prior likes.

### Mechanism: what HandyRL shipped

HandyRL is a distributed actor-learner library: many CPU workers play games with the current policy while a GPU learner updates it, an off-policy policy gradient corrected for the lag between the two (the [Football post](/blog/machine-learning/learn-from-kaggle/kaggle-google-research-football-solutions) covers the same library from TamakEri's side). For Hungry Geese the authors published a trained notebook model on about February 10, rated around 1100 on the ladder, then the configuration they trained it with:

```yaml
# Published by the HandyRL authors in discussion 218190 (public model only).
train_args:
    turn_based_training: False   # simultaneous moves
    gamma: 0.8
    forward_steps: 32
    entropy_regularization: 2.0e-3
    entropy_regularization_decay: 0.3
    update_episodes: 500
    batch_size: 400
    minimum_episodes: 10000
    maximum_episodes: 500000
    lambda: 0.7
    policy_target: 'TD'
    value_target: 'TD'
```

$\gamma = 0.8$ is a short horizon: a reward 5 steps away is weighted ${0.8^5 = 0.33}$, one 10 steps away ${0.8^{10} = 0.11}$. The agent mostly learns about the next handful of moves. $\lambda = 0.7$ with TD targets blends multi-step returns in the way the [n-step returns and TD(lambda) post](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) describes, trading some bias for lower variance.

Teams that started from this library placed 4th, 6th and 9th, and 3rd used it for its RL stage.

### Why the priors decided 1st versus 2nd

The 2nd-place team tried combining their network with LiamK's fast Rust search and found it "weaker than either method on its own". Their explanation, offered as a hypothesis, is the most useful sentence about the winner that survives: HandyRL's "self-play network made better initial predictions than the behavioral cloning net, which rarely made it to step 200 when playing against itself without search."

The toy below shows why that matters under a tight clock. One root, three legal moves, move 1 is truly best, and PUCT gets a fixed number of noisy evaluations. The only difference between the two rows is the prior.

```python
# Illustrative toy, not any team's code: with a tight clock, PUCT search
# mostly refines the prior it is given. Three legal moves, one root node.
import numpy as np

rng = np.random.default_rng(1)
TRUE_WIN = np.array([0.30, 0.55, 0.45])   # move 1 is actually best

def puct_pick(prior, iterations, c=1.5):
    n = np.zeros(3)                       # visit counts
    w = np.zeros(3)                       # summed outcomes
    for _ in range(iterations):
        q = np.where(n > 0, w / np.maximum(n, 1), 0.5)
        u = c * prior * np.sqrt(n.sum() + 1) / (1 + n)
        a = int(np.argmax(q + u))
        w[a] += rng.random() < TRUE_WIN[a]   # one noisy evaluation
        n[a] += 1
    return int(np.argmax(n))              # most visited move is played

priors = {
    "good prior (best move rated 0.5)": np.array([0.2, 0.5, 0.3]),
    "bad prior  (best move rated 0.2)": np.array([0.2, 0.2, 0.6]),
}
for name, prior in priors.items():
    row = []
    for iters in (30, 300, 3000):
        hits = sum(puct_pick(prior, iters) == 1 for _ in range(1000))
        row.append(f"{iters:>4} iters: {hits / 10:4.1f}%")
    print(name, " | ".join(row))
```

```console
good prior (best move rated 0.5)   30 iters: 87.0% |  300 iters: 98.7% | 3000 iters: 100.0%
bad prior  (best move rated 0.2)   30 iters: 20.6% |  300 iters: 60.5% | 3000 iters: 100.0%
```

At 30 iterations, inside Goosebumps' real range of 20 to 50 per second, the good prior finds the best move 87% of the time and the bad one 21%. Given 3,000 iterations both converge, which is why AlphaZero-style systems with long clocks (see [game-playing RL from Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago)) can afford weaker priors. Under a one-second clock in Python, search polishes; it does not discover.

## Runners-up and the best contrasting approach

### 2nd: Goosebumps, the best documented agent of the competition

Goosebumps' writeup is the most detailed in the competition. Isaiah Pressman led the deep learning; LiamK wrote hand-crafted search in Numba and Rust. Their machine was one 8-core, 16-thread box with two GPUs and 32 GB of RAM, which, in their words, "limited our capacity to run traditional CPU-intensive reinforcement learning at scale". That constraint is why they cloned instead of self-playing, and it is the honest reading of the 1.3 points.

**Curate the data by the weakest seat.** Every day they downloaded new top-agent replays and kept only games where the *worst* agent's current rating exceeded a threshold $t$, raising $t$ as the field improved.

![Goosebumps' replay filter on illustrative games: a game is kept only if its weakest player clears the threshold](/imgs/blogs/kaggle-hungry-geese-solutions-4.webp)

Notice the rejected rows: games with a top agent, dropped because one seat was weak. The loss treats every move as a correct label, so one erratic player poisons the whole game's targets. Raising $t$ "almost always" made the network notably stronger, as long as enough data survived. This is [offline learning from a fixed dataset](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) where the main lever is not the model but which rows you admit.

**A network built for a torus.** The input is 19 channels on the 7 by 11 board: for each goose its head, tail, last head position and body (body cells numbered from the tail), plus food, steps since the last starvation, and the step number. The best model was a squeeze-excitation residual net, 6 blocks of 64 channels, with circular padding so a convolution sees across the wrap: translation equivariant on the torus, so no translation augmentation needed. It predicts all four geese's move distributions and four values pushed through a joint softmax, which the writeup says makes the values always sum to zero: one goose's gain is another's loss. A large entropy bonus of 0.1 kept the cloned policy from becoming overconfident.

**PUCT MCTS with three game-specific changes.** Moves into certain immediate death were masked. Food positions were left out of the state key, so the search went deeper at the cost of averaging over only one spawn location. And the final move followed *where the search was heading*: if the prior was $[0.25, 0.75, 0, 0]$ and a few iterations had moved it to $[0.4, 0.6, 0, 0]$, a shift of 0.15 toward the less likely move, they played that move, on the theory that a shift that drastic in so few iterations would have finished the job given time. The threshold for "drastic" was 0.12.

![Goosebumps' overage rule with illustrative search paths: extra time is bought only while search is moving toward the less likely move](/imgs/blogs/kaggle-hungry-geese-solutions-5.webp)

The figure shows how that threshold doubled as a time manager. After 0.93 s of search, if the less likely move had gained ground but not 0.12, they bought another 0.5 s from the 60 s overage pool, and repeated until the shift crossed 0.12 (play it), slid back (play the prior's favourite), used 3 s on this move, or left under 2 s in the pool. With 60 s and a 3 s cap, at most about 19 decisions per game can be fully extended, which forces the budget onto genuinely uncertain moves.

**Learn how much to distrust each opponent.** Head-on collisions with shorter geese the network "knew" would never turn were costing them 3rd places. The fix mixes each opponent's predicted policy with uniform noise, $\pi_i = (1 - w_i)\,\hat\pi_i + w_i \cdot 0.25$, and fits a separate $w_i$ for every opponent, during the game, by a few steps of gradient descent on the moves that opponent had already made.

![Mixing uniform noise into an erratic opponent's predicted policy raises the probability of the head-on move the network dismissed](/imgs/blogs/kaggle-hungry-geese-solutions-6.webp)

A toy version of that online fit, with synthetic opponents of increasing erraticness:

```python
# Illustrative toy, not Goosebumps' code: learn how much to distrust each opponent.
# The network predicts an opponent's move (pi_hat). We mix in uniform noise with
# weight w and fit w online so the mixed policy explains the moves we observed.
import numpy as np

rng = np.random.default_rng(0)

def simulate(n_steps, erratic):
    """Network predictions, plus the moves an opponent actually makes."""
    preds, moves = [], []
    for _ in range(n_steps):
        pi_hat = rng.dirichlet([0.3] * 4)           # a confident prediction
        if rng.random() < erratic:                  # sometimes ignore it
            move = rng.integers(4)
        else:
            move = rng.choice(4, p=pi_hat)
        preds.append(pi_hat)
        moves.append(move)
    return np.array(preds), np.array(moves)

def fit_w(preds, moves, iters=200, lr=0.5):
    """Gradient descent on the negative log-likelihood of the observed moves."""
    logit = -3.0                                    # w = sigmoid(logit), starts near 0.05
    for _ in range(iters):
        w = 1 / (1 + np.exp(-logit))
        p_hat = preds[np.arange(len(moves)), moves]
        p_mix = (1 - w) * p_hat + w * 0.25
        dnll_dw = -np.mean((0.25 - p_hat) / p_mix)
        logit -= lr * dnll_dw * w * (1 - w)
    return 1 / (1 + np.exp(-logit))

for name, erratic in [("predictable", 0.0), ("somewhat erratic", 0.3), ("erratic", 0.6)]:
    preds, moves = simulate(150, erratic)
    w = fit_w(preds, moves)
    p_contested = (1 - w) * 0.02 + w * 0.25         # a move the net rated at 2%
    print(f"{name:17s} w = {w:.2f}   P(head-on move rated 0.02) = {p_contested:.3f}")
```

```console
predictable       w = 0.02   P(head-on move rated 0.02) = 0.026
somewhat erratic  w = 0.27   P(head-on move rated 0.02) = 0.082
erratic           w = 0.69   P(head-on move rated 0.02) = 0.178
```

The erratic opponent's 2% head-on move rises to 18%, enough for the search to stop betting the game on it. Minimising the negative log-likelihood of observed moves is the same objective as the KL divergence the writeup names, up to a constant.

### 3rd: NejuMixWATORI, the AlphaZero loop with imitation in front

3rd place is the clearest bridge between the top two. They pretrained by behaviour cloning on scraped top-agent games plus their own GPU-searched games, trained with HandyRL using UPGO targets for most of the run and switching to V-trace at the end "for calibration", because UPGO is biased and distorts the value distribution, then searched with MCTS built on the public "AlphaGeese" notebook. Their reason for cloning was the meta-game: imitating current opponents adapts to the field you will actually meet.

Their biggest single win was mundane: treating step 199 as terminal. The last step needs no network inference, so the search near the end of the game went much deeper. Games generated by a GPU-boosted searcher, fed back as cloning data, added about 20 to 30 rating points.

### 4th and 5th: the two ends of the search dial

Goose luck used no search in its final agent. Their teammates tried MCTS and other search "without improving the score". Instead they averaged the network's predictions over flips and random shifts of the torus for about 0.8 s per move, which they credit with roughly 40 points from flips alone. takedarts went the other way: GeeseZero, an AlphaZero loop written from scratch with no external data and no RL library, about 350k self-play games generated on a single 32-core Threadripper 3970X, a head-centred, north-rotated 98-channel input, and DUCT, a tree search for simultaneous-move games. One trick is worth stealing: because one shared tree decides all four geese's moves, each goose "knows" the others' moves and becomes unrealistically good at dodging, so he added a penalty for stepping onto cells another goose could also reach.

| Rank | Where the network's knowledge came from | Search at play time |
| --- | --- | --- |
| 1 | Self-play RL (HandyRL) | yes, per 2nd place; type unknown |
| 2 | Cloned replays, curated by weakest seat | PUCT MCTS, 20 to 50 iterations per second |
| 3 | Cloned replays, then HandyRL RL | MCTS from the AlphaGeese notebook |
| 4 | Self-play RL (HandyRL) | none; flip and shift averaging |
| 5 | Self-play from scratch (AlphaZero) | DUCT, about 40 to 60 iterations |
| 9 | Self-play RL (HandyRL) | alpha-beta lookahead + flood fill + rules |

### The best contrasting entry: pure hand-written search

LiamK's rules agent, the opposite design, had no learned component at all: an AlphaZero-shaped MCTS with a hand-written value (final scores of $-1, -0.33, 0.33, 1$ by placement, with live geese splitting the rest by length), priors that made instant-death moves unlikely, a risk-averse blend of mean and worst-case branch values, and separate exploration terms for single moves and move combinations. These agents led the leaderboard early, then "steadily fell away as RL competitors improved". On the day of the writeup the best one sat at 1189, a little outside the top 10, and about 124 points below the winner.

His Rust port made the search 10 times faster and gained only modestly: the weakness was opponent modelling, not depth, and hand-tuned parameters cannot learn how the field actually moves.

THE GOOSE IS LOOSE (9th) layered alpha-beta lookahead, flood-fill area scoring and a battery of rules on a HandyRL network. Their agents eventually beat the public HandyRL bot 72% of the time in one-versus-three games, and 100% once the agent also knew that bot's deterministic moves. The public bot was "about 25% of all submissions": open-sourcing a strong baseline made the ladder exploitable.

## What did not work

| Tried | Team | What happened |
| --- | --- | --- |
| A2C and IMPALA self-play with environments on the GPU | Goosebumps | Very fast (5 to 6 games per second, a competent agent within an hour), but policies were "too close to deterministic" to serve as MCTS priors |
| Cloned network + fast compiled Rust search | Goosebumps | Weaker than either part alone |
| MCTS inside the self-play training loop | Goosebumps | "Kind of worked, but was too slow to train" |
| Flood-fill value function in the rules MCTS | LiamK | Slower to evaluate, so fewer states searched; slightly worse agents |
| 10 times faster search (Numba to Rust) | LiamK | Only modest gains; opponent misprediction remained |
| MCTS on top of a HandyRL network | Goose luck | No score improvement; final agent used no search |
| Action masking or rules inside self-play | THE GOOSE IS LOOSE | "Just seemed to prevent learning" |
| Flood fill and corridor features as extra network inputs | THE GOOSE IS LOOSE | Did not help the RL network |

Two patterns. A policy that is good *on its own* and one that is good *as a prior* differ: near-deterministic policies give search nothing to weigh. And rules mixed badly with RL inside training but well at play time, as a filter or a lookahead on top of the network. That echoes [reward hacking and Goodhart's law](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law): constraints imposed during learning change what gets learned.

## Lessons

1. **Under a tight clock, the prior decides the search.** With dozens of iterations per move, search can polish a sharp prior and cannot rescue a blurry one. Goosebumps' hypothesis for why HandyRL's network plus search worked where their own combination did not: the self-play net "made better initial predictions" than their clone (263686).
2. **Clone the games, not the players: filter by the weakest seat.** Keeping only games where every agent clears a rising bar "almost always" made the clone stronger (263686).
3. **Spend overage time only where the decision is in motion.** A search that is overturning its prior needs more time; one that agrees with it does not (263686).
4. **Model opponents' unpredictability per opponent.** A learned, per-goose noise weight cut the head-on collisions that kept dropping 2nd place's best agents to 3rd in a game (263686).
5. **Put the torus in the architecture.** Circular padding and equivariance replaced a whole class of data augmentation (263686), and 4th place still earned points by averaging over flips and shifts at play time (263690).
6. **A public baseline creates a monoculture you can exploit.** About a quarter of submissions were the public HandyRL bot, and 9th place built a detector for it (255931).

### If you enter a competition like this

- Measure iterations per move on the real servers in week one; it tells you whether search will polish or discover.
- Train your prior to be a good *prior*: keep some entropy, check that it survives self-play without search.
- If you clone, filter replays by the weakest participant and raise the bar as the ladder improves.
- Budget overage per decision with an explicit stopping rule, and keep a floor in reserve.
- Fit opponent unpredictability online rather than trusting a network's confident prediction of someone else's move.
- Keep hand-written rules out of the training loop; use them as play-time filters.

Hungry Geese is the first competition in the series where every top team learned from data, and the argument shifted to *which* data. Two of the Goosebumps carried what they learned into Lux AI Season 1, which they won with pure RL; that post, and those on Kore 2022, Lux AI Season 2, LLM 20 Questions and Efficient Chess AI, follow next.

## References

**Competition**

- [Hungry Geese competition page](https://www.kaggle.com/competitions/hungry-geese) (Rules, Evaluation, Timeline and Prizes pages; leaderboard via Kaggle's API)
- [Organisers' recap](https://www.kaggle.com/competitions/hungry-geese/discussion/264053)

**Writeups by rank**

- 1st, HandyRL: [writeup (deleted)](https://www.kaggle.com/competitions/hungry-geese/discussion/263279), [HandyRL announcement and public config](https://www.kaggle.com/competitions/hungry-geese/discussion/218190)
- 2nd, Goosebumps: [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/goosebumps-goosebumps-solution-2nd-place)
- 3rd, NejuMixWATORI: [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/nejumixwatori-3rd-place-solution)
- 4th, Goose luck: [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/goose-luck-4th-place-solution)
- 5th, takedarts (GeeseZero): [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/takedarts-5th-place-solution-geesezero)
- 6th, Daewoo Myoung: [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/daewoo-myoung-6th-place-solution)
- 7th, CGILAB x H2O.ai: [writeup](https://www.kaggle.com/competitions/hungry-geese/discussion/263486)
- 8th, TCOR3 team: [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/tcor3-8th-place-solution)
- 9th, THE GOOSE IS LOOSE: [writeup](https://www.kaggle.com/competitions/hungry-geese/discussion/255931)

**Code**

- 1st, HandyRL: [HandyRL library](https://github.com/DeNA/HandyRL)
- 2nd, Goosebumps: [GitHub repo](https://github.com/IsaiahPressman/Kaggle_Hungry_Geese)
- 5th, takedarts: [GitHub repo](https://github.com/takedarts/hungry-geese)
- 8th, TCOR3 team: [GitHub repo](https://github.com/Lgeu/hungry_geese)
- 9th, THE GOOSE IS LOOSE: [GitHub repo](https://github.com/digitalspecialists/hungrygeese)

**Papers and other sources**

- Secondary, 1st-place team identity only: [AI Smiley article](https://aismiley.co.jp/ai_news/kaggle-hungry-geese-dena-quantum/)
