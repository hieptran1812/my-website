---
title: "Kaggle Hungry Geese: self-play priors, behaviour cloning and a 1.3-point finish"
date: "2026-12-03"
publishDate: "2026-12-03"
description: "A synthesis of the Hungry Geese writeups: a four-player snake game on an 11 by 7 torus where the open-source HandyRL team won by 1.3 rating points over a behaviour-cloning plus MCTS agent, what DeNA's engineering blog reveals about the winner after its writeup was deleted, and what the runners-up teach about priors, search under a one-second clock, replay curation and a public-bot monoculture."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "self-play", "mcts", "behavior-cloning", "handyrl", "multi-agent"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 54
---

> **TL;DR.** Hungry Geese (January 26 to August 9, 2021, 879 teams) was Snake for four players on an 11 by 7 board that wraps at the edges, with one second per move. **HandyRL**, the team that open-sourced its reinforcement learning library early in the competition, finished 1st with **1312.8**. **Goosebumps** finished 2nd with **1311.5**, a gap of **1.3 rating points**, using behaviour cloning on curated replays plus Monte Carlo Tree Search. The 1st-place Kaggle writeup was **deleted**, but DeNA's [engineering blog](https://engineering.dena.com/blog/2021/12/distributed-reinforcement-learning-with-handyrl/) describes the winner: a self-play network trained on 19 million games, **ensembled with a Monte Carlo tree search that plays simulated games to the end**. The main lesson: **under a tight clock the quality of the prior matters enormously, and the winner added a search built to cover what that prior could not see.**

![The approach strip for Hungry Geese: five families from Rules to Hybrid, with RL self-play lit](/imgs/blogs/kaggle-hungry-geese-solutions-1.webp)

Every competition post in this series opens with the strip above. The green box marks where the winner's network got its knowledge, RL self-play. The shipped agent was strictly a hybrid: DeNA's [account](https://engineering.dena.com/blog/2021/12/distributed-reinforcement-learning-with-handyrl/) says it combined that network with a tree search.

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

The competition opened on January 26, 2021. Submissions closed on July 26, final games ran from July 27 to August 9, and the API counts 879 teams and 33,296 submissions (the organisers' recap says 875 teams; we use the API figure).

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
| 1 | HandyRL (DeNA and quantum engineers) | 1312.8 | Hybrid: RL self-play + MCTS | Ensemble of a self-play network and a playout-based Decoupled UCT search | [writeup (deleted)](https://www.kaggle.com/competitions/hungry-geese/discussion/263279); [library](https://github.com/DeNA/HandyRL); [DeNA post](https://engineering.dena.com/blog/2021/12/distributed-reinforcement-learning-with-handyrl/) |
| 2 | Goosebumps (LiamK, IsaiahP, Vishal Singh) | 1311.5 | Hybrid: cloning + MCTS | Clone only games whose *weakest* player is strong; PUCT search; adaptive overage | [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/goosebumps-goosebumps-solution-2nd-place) |
| 3 | NejuMixWATORI | 1239.1 | Hybrid: cloning, then RL, then MCTS | AlphaZero-like loop; step 199 treated as terminal | [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/nejumixwatori-3rd-place-solution) |
| 4 | Goose luck | 1236.6 | RL self-play (HandyRL) | Near-default HandyRL, rich input channels, flip and shift test-time augmentation, no search | [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/goose-luck-4th-place-solution) |
| 5 | takedarts | 1233.2 | RL self-play (AlphaZero from scratch) | No external data, no RL library, DUCT search with a custom exploration term | [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/takedarts-5th-place-solution-geesezero) |
| 6 | Daewoo Myoung | 1225.2 | RL self-play (HandyRL) + ensemble | Argmax over the summed outputs of the top 3 models | [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/daewoo-myoung-6th-place-solution) |
| 7 | CGILAB x H2O.ai | 1224.9 | Hybrid | Supervised learning + MCTS + heuristics | [writeup](https://www.kaggle.com/competitions/hungry-geese/discussion/263486) |
| 8 | TCOR3 team (nagiss, KKT 89) | 1224.1 | RL self-play (AlphaZero) | AlphaZero with an NNUE-style MLP | [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/tcor3-8th-place-solution) |
| 9 | THE GOOSE IS LOOSE | 1223.5 | Hybrid: RL + rules | HandyRL net + alpha-beta lookahead + flood fill + rules, and a detector for the public HandyRL bot | [writeup](https://www.kaggle.com/competitions/hungry-geese/discussion/255931) |
| 10 | [Deleted team] | 1212.1 | unknown | Writeup was a notebook that now returns 404 | [notebook (gone)](https://www.kaggle.com/shoheiazuma/10th-place-solution) |

All of the top nine used a neural network; the argument was *where its knowledge came from* and *how much search to stack on top*. 1312.8 minus 1311.5 is 1.3, which the recap rounds to "a single leaderboard point".

**16 writeups found, all covered.** robga's [index thread](https://www.kaggle.com/competitions/hungry-geese/discussion/263954) notes that the whole top 12 shared, and links three more from 28th, 58th and 70th; a forum sweep adds one rules-and-search post from around 60th to 120th. Two are no longer readable on Kaggle: 1st (deleted, covered here from DeNA's own publications) and 10th (notebook gone, team account deleted). The top nine get a section each below, as does 12th for its experiment log; the other readable posts get a paragraph near the end. Several teams also published code, slides or reports outside Kaggle, and those are used where they apply.

## The winning solution, explained

### What we know, and where it comes from

The 1st-place post (discussion 263279, posted August 9, 2021) now returns "[Deleted Topic]". The method is not lost. DeNA [announced the win](https://dena.ai/news/kaggle-hungry-geese/), naming Ikki Tanaka and Katsuki Ohwatari (大渡勝己) as the team, from DeNA and its sister company quantum, and Ohwatari described the agent in a Japanese [engineering post](https://engineering.dena.com/blog/2021/12/distributed-reinforcement-learning-with-handyrl/) dated December 3, 2021. The translation below is mine.

| Claim about the winner | Status | Source |
| --- | --- | --- |
| Final agent is an ensemble of a deep RL network and a lookahead (MCTS) agent | first-hand | [DeNA post](https://engineering.dena.com/blog/2021/12/distributed-reinforcement-learning-with-handyrl/) |
| 16 million self-play games over about 3 weeks, then 3 million more over about 4 days against varied opponents | first-hand | [DeNA post](https://engineering.dena.com/blog/2021/12/distributed-reinforcement-learning-with-handyrl/) |
| Search is Decoupled UCT, with leaf values from simulating to the end of the game | first-hand | [DeNA post](https://engineering.dena.com/blog/2021/12/distributed-reinforcement-learning-with-handyrl/) |
| The *public* shared model took 1 day on 1 GPU + 64 CPUs | first-hand, public model only | 218190 |
| Most training ran on quantum's machines | first-hand, no hardware specs | [quantum press release](https://prtimes.com/main/html/rd/p/000000049.000024667.html) |
| Search used a linear evaluation model, with a large network ensemble | second-hand, a DeNA colleague's slides (8th-place member) | [slide 18](https://speakerdeck.com/nagiss/kagglesimiyuresiyonkonpenodong-xiang) |
| Layer count, channel width, ensemble weighting, ablations | **not published** | |

![The winning agent as DeNA published it: a torus CNN trained on 19 million games and a playout-based Decoupled UCT search feed one ensemble](/imgs/blogs/kaggle-hungry-geese-solutions-20.webp)

### The network the team actually shipped

It is a stack of 3 by 3 convolutions, like the networks used for Go and shogi, with torus padding so that cells on one edge see the cells on the opposite edge. One forward pass returns the actions **and the expected ranks of all four geese**. The inputs are richer than the public model's:

| Block | Shape | Contents |
| --- | --- | --- |
| Per goose | 4 × 8 × 7 × 11 | head, tail, whole body, direction of each body cell, previous head |
| Global | 5 × 7 × 11 | food, remaining steps, steps until the next shrink, whether a shrink happens this turn |

Remaining steps go through tanh at several scales, so the network can separate "150 steps left" from "3 steps left" without one raw number doing both jobs. Body direction is the notable addition: from a single frame it says which cell each segment moves into, so the network can tell where a tail is going.

Training had two stages: 16 million games of HandyRL self-play over about three weeks, then 3 million more over about four days against **diverse opponents**, including past checkpoints and agents that collide on purpose. That second stage is aimed squarely at a self-play blind spot, described next.

### The search, and the two weaknesses it was built to cover

DeNA names two weaknesses of the RL network. It missed mates and the length comparison that decides games at step 200. And it assumed opponents would cooperate: self-play had learned a chicken-game politeness over a single food cell, so against other people's agents it died early.

The search answers both:

- **Decoupled UCT.** Moves are simultaneous, so each node keeps a separate bandit per goose, each choosing its own move from its own statistics.
- **Playouts instead of a value network.** Leaves are scored by simulating to the end of the game, because mates and the step-200 result have to be exactly right. A board implementation borrowed from Go programs gave thousands to tens of thousands of simulations per second.
- **Pessimistic opponent modelling.** Opponents in the tree maximise their own result and also try to make HandyRL lose. Their moves carry more randomness, meaning they are assumed slightly weaker, which raises the value of simply surviving and makes early play cautious.

How the two agents' outputs are combined is not stated. A reader's comment under the deleted post mentioned a weighted average driven by the turn timer, which is consistent with it but cannot be checked.

The timeline is also published. The team submitted near the end of the first month and led for about three months without further work. They resumed about two months before the close, when another team caught up, and retook the lead with a model that had been training in the background. During final games they were overtaken **one day before the end**, and finished first because a third team then beat the rival several times. The author's own explanation is that their assumptions about matchups among the top agents were wrong.

### Intuition: let the agent teach itself what a trap looks like

Behaviour cloning learns what an average strong player *does*; self-play learns what *works*, because every outcome flows back into the policy that played it. An agent that has died in a corridor thousands of times in training has a sharper sense of danger than one that copied players who mostly avoided it. That matters when the network is one half of the final decision.

### Mechanism: what HandyRL shipped

HandyRL is a distributed actor-learner library: many CPU workers play games with the current policy while a GPU learner updates it, an off-policy policy gradient corrected for the lag between the two (the [on-policy versus off-policy guide](/blog/machine-learning/reinforcement-learning/on-policy-vs-off-policy-a-practical-guide) explains why that correction is needed, and the [Football post](/blog/machine-learning/learn-from-kaggle/kaggle-google-research-football-solutions) covers the same library from TamakEri's side). The workers write finished games into a replay buffer that holds between 10,000 and 500,000 episodes; the learner samples windows of 32 steps from it, so each update mixes fresh games with older ones.

**The network.** The Hungry Geese model in HandyRL's repository, `GeeseNet`, reads 17 planes of 7 by 11 from the acting goose's point of view: 4 head planes, 4 tail planes, 4 body planes and 4 previous-head planes (one per goose, the acting goose first) plus 1 food plane. A first convolution lifts them to 32 channels, then 12 residual blocks of 3 by 3 convolutions with batch norm. Every convolution is a `TorusConv2d`: before convolving it pads the board with a one-cell border copied from the opposite edges (last column on the left, first column on the right, and the same for rows), so a filter at the edge sees the cells across the wrap. The board has no edges, and neither does the network.

The output heads are where the design is opinionated. The policy reads the 32 numbers **at the acting goose's head cell only** (the head plane is used as a mask and summed), maps them to four logits, and ignores every other cell; the value head concatenates those 32 head numbers with the 32-channel average over the whole board and squashes the result with tanh. The 12 blocks have already moved information from the whole board into the head cell, so "what should this goose do" becomes "what does the network see from where this goose stands".

The torus convolution is short enough to read whole. This is the [public repository's version](https://github.com/DeNA/HandyRL/blob/c4a07a3229f0d9f45e923983bcead6376d4ef4be/handyrl/envs/kaggle/hungry_geese.py) (MIT licence, copyright DeNA), not the unpublished winning net:

```python
def forward(self, x):
    h = torch.cat([x[:,:,:,-self.edge_size[1]:], x, x[:,:,:,:self.edge_size[1]]], dim=3)
    h = torch.cat([h[:,:,-self.edge_size[0]:], h, h[:,:,:self.edge_size[0]]], dim=2)
    h = self.conv(h)
    h = self.bn(h) if self.bn is not None else h
    return h
```

The first line glues a copy of the right-hand columns onto the left and the left-hand columns onto the right. The second does the same with rows, on the already widened tensor, so the corners are filled correctly. The convolution then needs no padding of its own and returns the original 7 by 11 size. The outcome target in the same file is pairwise placement: 1.0, 0.33, -0.33 and -1.0 for 1st to 4th.

![Head extraction in the public GeeseNet reads one cell; the 1st-place head expansion, reconstructed from readers' comments, copies the head's features along the body](/imgs/blogs/kaggle-hungry-geese-solutions-16.webp)

The authors published the trained notebook model on about February 10, rated around 1100 on the ladder, then the configuration they trained it with:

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

![The weight gamma = 0.8 gives a reward k steps ahead: 0.33 at 5 steps, 0.11 at 10, almost nothing where the worst traps close](/imgs/blogs/kaggle-hungry-geese-solutions-17.webp)

The chart is the cost of that choice. The traps that decide games close 10 to 20 steps after you enter them, and by then the discount has fallen to between 0.11 and 0.01. A value function trained with this $\gamma$ is mostly a judge of the next few moves. That is a reasonable division of labour if a search sits on top to look further, as the winner's did with playouts to the end of the game. The public settings are not the final ones, which were not published.

The public model took 1 day on 1 GPU and 64 CPU cores. Teams that started from this library placed 4th, 6th and 9th, and 3rd used it for its RL stage; results from the defaults varied, from one reader whose agent collapsed into "always going one direction and dying of hunger" to 6th place, for whom the defaults "worked to some extent".

### What the comment thread adds

The questions under the deleted post sketch four more pieces. None comes with numbers, all are second-hand, and DeNA's engineering post mentions none of them, so treat them as unconfirmed detail.

- **Head expansion.** Two readers asked about a "head expansion residual block". One, after the authors sent sample code, summarised it: a 1 by 1 convolution plus batch norm is read at the position of each goose's head, and that value is duplicated onto every cell of the same goose's body. He concluded it is "not an auxiliary loss but a network module". The figure above contrasts it with the public net's head extraction. The point is plausible on its face: a body cell in a plain CNN does not know which goose it belongs to or where that goose is heading, and broadcasting the head's features along the body tells it.
- **A blend of search and network, weighted by the clock.** Isaiah Pressman (2nd place) wrote that "the weighted average of the search and NN based on the turn timer is very clever". The weighting rule itself is not quoted anywhere that survives. Other readers asked "What does PUCT mean?" and why the MCTS and RL networks used different architectures. DeNA's post names Decoupled UCT with playouts, not PUCT, so the official account wins where they differ.
- **Symmetry in training.** Pressman asked whether "the rotations/player shuffling" were done "during training, and not just at inference time", and how the off-policy effect was corrected. So the winners augmented over board symmetries and the order of the four geese, at least at inference.
- **A linear rollout policy.** He also asked how they chose features for "the linear simulation policy", noting that "with 2M parameters there must have been many different features". A cheap linear policy for simulations is the classic AlphaGo split: a slow, strong network for priors and a fast, weak policy for rollouts. It fits the fast playouts DeNA describes, and [nagiss's slides](https://speakerdeck.com/nagiss/kagglesimiyuresiyonkonpenodong-xiang) mention a linear model in the search too.

One reader also noticed that the team "submits a very small number of agents compared to other top participants". On a ladder where 9th place made 657 submissions, the winner did not need a flock.

### Why the priors decided 1st versus 2nd

The 2nd-place team tried combining their network with LiamK's fast Rust search and found it "weaker than either method on its own". Their explanation, offered as a hypothesis, compares it with the winner: HandyRL's "self-play network made better initial predictions than the behavioral cloning net, which rarely made it to step 200 when playing against itself without search."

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

![Toy PUCT result: with 30 iterations a good prior finds the best move 87% of the time and a bad prior 21%; both converge only at 3,000](/imgs/blogs/kaggle-hungry-geese-solutions-7.webp)

Read the left column: at 30 iterations, inside Goosebumps' real range of 20 to 50 per second, the good prior finds the best move 87% of the time and the bad one 21%. Given 3,000 iterations both converge, which is why AlphaZero-style systems with long clocks (see [game-playing RL from Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago)) can afford weaker priors. A few dozen network-guided iterations in Python mostly polish the prior. The toy does not cover the winner's kind of search, which ran thousands of cheap playouts per second and could find a mate the network had missed.

### Budget, ablations and what failed

The published budget is 19 million games: about three weeks, then about four days, mostly on quantum's machines, with no GPU or core counts. The public model's 1 day on 1 GPU and 64 CPU cores is a different, far smaller run. The team published no ablation table and no list of failed ideas beyond a remark that other new methods were not finished. The final margin over 2nd was 1.3 points, inside the noise of a Gaussian skill rating.

**Assessment.** The winner is two agents with different blind spots. The network brings pattern sense from 19 million games. The search brings exact rule knowledge: who dies on this move, who is longer at step 200, and what happens if an opponent attacks. No number says which half carried more, so ranking them would be guesswork. Goosebumps' failed combination shows that bolting a search onto a network is not automatically a gain; the winner's search was designed around named failures of its network. The 3 million late games against varied opponents and the adversarial opponent model both target the same weakness, training only against yourself, and that is the part most worth copying into any multi-agent system. The expensive part to copy is the fast simulator: without it, playouts to the end of a game are out of reach.

## Runners-up and the best contrasting approach

### 2nd: Goosebumps, the best documented agent of the competition

Goosebumps' writeup is the most detailed in the competition. Isaiah Pressman led the deep learning; LiamK wrote hand-crafted search in Numba and Rust. Their machine was one 8-core, 16-thread box with two GPUs and 32 GB of RAM, which, in their words, "limited our capacity to run traditional CPU-intensive reinforcement learning at scale". That constraint is why they cloned instead of self-playing, and it is the honest reading of the 1.3 points.

**Curate the data by the weakest seat.** Every day they downloaded new top-agent replays and kept only games where the *worst* agent's current rating exceeded a threshold $t$, raising $t$ as the field improved.

![Goosebumps' replay filter on illustrative games: a game is kept only if its weakest player clears the threshold](/imgs/blogs/kaggle-hungry-geese-solutions-4.webp)

Notice the rejected rows: games with a top agent, dropped because one seat was weak. The loss treats every move as a correct label, so one erratic player poisons the whole game's targets. Raising $t$ "almost always" made the network notably stronger, as long as enough data survived. This is [offline learning from a fixed dataset](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) where the main lever is not the model but which rows you admit.

**A network built for a torus.** The input is 19 channels on the 7 by 11 board: for each goose its head, tail, last head position and body (body cells numbered from the tail), plus food, steps since the last starvation, and the step number. The best model was a squeeze-excitation residual net, 6 blocks of 64 channels, with circular padding so a convolution sees across the wrap: translation equivariant on the torus, so no translation augmentation needed. It predicts all four geese's move distributions and four values pushed through a joint softmax, which the writeup says makes the values always sum to zero: one goose's gain is another's loss. A large entropy bonus of 0.1 kept the cloned policy from becoming overconfident.

**PUCT MCTS with three game-specific changes.** Moves into certain immediate death were masked. Food positions were left out of the state key, so the search went deeper at the cost of averaging over only one spawn location. And the final move followed *where the search was heading*: if the prior was $[0.25, 0.75, 0, 0]$ and a few iterations had moved it to $[0.4, 0.6, 0, 0]$, a shift of 0.15 toward the less likely move, they played that move, on the theory that a shift that drastic in so few iterations would have finished the job given time. The threshold for "drastic" was 0.12.

![Goosebumps' overage rule with illustrative search paths: extra time is bought only while search is moving toward the less likely move](/imgs/blogs/kaggle-hungry-geese-solutions-5.webp)

The figure shows how that threshold doubled as a time manager. After 0.93 s of search, if the less likely move had gained ground but not 0.12, they bought another 0.5 s from the 60 s overage pool, and repeated until the shift crossed 0.12 (play it), slid back (play the prior's favourite), hit the per-move cap (the code allows 3 s only from step 100), or left under 2 s in the pool.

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

The erratic opponent's 2% head-on move rises to 18%, enough for the search to stop betting the game on it.

**What the code adds.** The team's [MIT-licensed repository](https://github.com/IsaiahPressman/Kaggle_Hungry_Geese) holds the final agent in one file, and it differs from the prose in places. The network uses GELU activations, not ReLU, and its first block has 5 by 5 kernels ([main.py](https://github.com/IsaiahPressman/Kaggle_Hungry_Geese/blob/f4d9fcb0811704bd339ad5c7ff937dd0d9e25763/main.py)). Search runs with $c_{puct} = 1.0$, virtual loss 3 and no Dirichlet noise. The time rule is stepped: after 0.93 s, extra 0.5 s rounds are capped at 2 before step 50, 4 before step 100 and 6 after, so 3 s is possible only late in a game, and no extra time is bought when the prior is already at 0.95 or more. The opponent weight starts at 0.1, is clamped to 0.75 and also blends the value toward a constant based on the number of dead geese. The noise itself is a few lines ([main.py, lines 564 to 568](https://github.com/IsaiahPressman/Kaggle_Hungry_Geese/blob/f4d9fcb0811704bd339ad5c7ff937dd0d9e25763/main.py#L564-L568)):

```python
probs = F.softmax(logits * POLICY_TEMP, dim=-1).numpy().astype(np.float)
policy_noise = np.ones((1, 1, 4))
policy_noise = policy_noise / policy_noise.sum(axis=-1, keepdims=True)
noise_weights = self.noise_weights.numpy().astype(np.float)
probs = (1. - noise_weights) * probs + noise_weights * policy_noise
```

Line 1 is the network's move distribution for every goose. Lines 2 and 3 build a uniform distribution over four moves. Line 4 reads the current per-opponent weights, and line 5 is the mixture from the formula above, applied before the search ever sees the prior.

The training scripts show cloning with batch 2048, Adam at 0.001, entropy weight 0.1 and value targets from final rank; the self-play A2C script uses an entropy weight of 0.0001, a thousand times smaller, which may explain the near-deterministic policies they complained of, though they did not test it. A saved notebook output counts 198,346 games in their replay library. The repository holds no ablation tables or training curves.

**Assessment.** Goosebumps' agent is a stack of four ideas, and the writeup lets us rank them. The data filter carries the most: it is the only one they describe as "almost always" improving the network, and the network is the prior every other piece leans on. The torus-aware SE-ResNet is the second, a structural fix that costs nothing at play time. The overage rule and the per-opponent noise are play-time patches for specific failure modes (indecision, head-on deaths); each is cheap and clever, and each is specific to a ladder with a shared time pool and erratic opponents. Compared with the winner, the trade is clear: cloning was the right call for one 8-core machine, because it turns other people's compute into training data, but it caps the network near the level of the replays it copies, and the team's own hypothesis is that this is what the last 1.3 points cost. All four ideas transfer. Filtering imitation data by the weakest participant applies to any multi-agent log, and spending extra latency only while a decision is still moving is a sound policy for any anytime planner.

### 3rd: NejuMixWATORI, the AlphaZero loop with imitation in front

3rd place is the clearest bridge between the top two: their agent is an AlphaZero-style policy-value network plus MCTS, built over several months of cloning, RL, search tuning, evaluation and episode generation, each feeding the next.

**Cloning first, to fit the field.** They pretrained by behaviour cloning on three sources: scraped games of the top agents (collected continuously and "repeatedly injected"), their own best agents playing with GPU-enhanced search, and the games produced by their evaluation runs. The stated reason is the meta-game. Self-play, in their words, trains against your own past self; imitating the current opponents adapts to the field you will actually meet. The input was the public notebook's 17 planes plus a flood-fill plane and 2 food planes, added after studying their own lost games and computed with Numba.

**Then RL, with targets chosen for calibration.** They trained with HandyRL using UPGO targets for most of the run and switched to V-trace at the end, because UPGO is biased and distorts the value distribution, and a search needs values on the right scale. They also ramped `forward_steps` and $\gamma$ up and down to teach both the long game and short-term efficiency, and say plainly that "it's not clear that it worked".

**Then search,** built on the public [AlphaGeese baseline](https://www.kaggle.com/shoheiazuma/alphageese-baseline) notebook with changes mostly aimed at handling the value output more accurately.

![NejuMixWATORI's loop: three sources of games feed cloning, HandyRL refines it, MCTS plays, and GPU-searched games flow back into the data](/imgs/blogs/kaggle-hungry-geese-solutions-8.webp)

Follow the loop arrow. A searcher running on GPUs plays far more iterations than the one-second agent, so its games are better than the agent that will use the network. Fed back as cloning data, they added about 20 to 30 rating points: search used as a teacher offline, where the clock does not bind. Their biggest single win was mundane: treating step 199 as terminal. The last step needs no network inference, so the search over steps 199, 198 and earlier went much deeper, a boost "much bigger" than they expected. Evaluation was slow, so it ran in two stages: 224 matches against their standard agent (around 1200 on the ladder), then a TrueSkill pool where survivors met varied opponents, which also produced more MCTS games for the data.

**The one-page slide.** Teammate Maxwell_110 published a [solution slide](https://speakerdeck.com/hoxomaxwell/kaggle-hungry-geese) with details the writeup leaves out. The network is a policy-value ResNet listed as 8 layers of 46 channels, fed 20 planes. Cloning used AdamW at 0.02 with cosine annealing on episodes rated above 1200. RL moved `forward_steps` from 12 to 72 and back, with $\gamma$ of 0.8 or 0.97. A new model had to win more than 55% of 224 matches against the standard agent to enter the TrueSkill pool. The hardware was rented and spread out: an A100 with 16 CPUs for RL, twelve 1080 Ti cards for MCTS episode generation, 224 and 96 cloud CPUs for the two evaluation stages, and a local TITAN RTX for cloning. That budget is worth setting beside 2nd place's single 8-core machine. No ablation is published beyond the figures above.

**Assessment.** The loop is the most complete design in the top five and the one closest to how game AI is built outside Kaggle. Of its parts, the reported numbers favour the cheap ones: the step-199 fix (free, and large by their account) and the search-as-teacher data (20 to 30 points). The UPGO-then-V-trace switch is a sound piece of practice for anyone putting an RL value under a search. The cost is time: every turn of the loop needs a slow MCTS evaluation, and they ended 72.4 points behind 2nd, with 1st and 2nd far ahead of everyone. Against Goosebumps, the difference is that 3rd's cloning had to be refreshed by RL and search, while 2nd simply cloned a better, more carefully filtered set of games.

### 4th: Goose luck, no search and a lot of symmetry

Goose luck ran HandyRL with "almost" its initial parameters and put the effort into the input: by our sum of the groups they list, 25 planes (the writeup states no total). Besides 4 head, 4 tail, 4 body and 4 previous-head planes, two groups of 4 encode time: a body plane that fades from the tail (1.0, 0.95, 0.9, ...) and a "will this segment vanish next step" board, 1.0 for a segment that certainly will, 0.5 for one that depends on whether the goose eats or the 40-step shrink arrives. A last plane writes the length difference between you and each opponent at that opponent's head, so the network can learn "stand strong when longer, stand safe when shorter". Training generated 200 new replays per epoch, evaluated against a HandyRL-derived agent rated about 1090.

![Goose luck's test-time augmentation: the board is flipped and shifted around the torus, each copy is evaluated, and the mapped-back predictions are averaged before the argmax](/imgs/blogs/kaggle-hungry-geese-solutions-9.webp)

Their teammates tried MCTS and other search "without improving the score", so the final agent spent its second on augmentation instead: horizontal, vertical and double flips, each also under random torus shifts, about 40 predictions in about 0.8 s, averaged and argmaxed. They credit flips with about 40 rating points, and the whole augmentation with "probably only about 50" over none, adding that more augmentations would not make it stronger. A torus has no edges, so every shift is a legal copy of the same position, and averaging over them cancels the network's position-specific mistakes.

One member, IMOKURI, has a public [HandyRL fork](https://github.com/IMOKURI/Hungry-Geese/tree/5e770b3278452c2ba4006c18a43a16d572c636ac). Its README says it is his personal agent (about 1200) and that the team's best solution is different, so it is not the 4th-place agent. It still shows the team's line of work: 30 input planes including tail-gradient and vanish-next-step planes, `forward_steps` 32 and $\gamma = 0.8$ as in the public config, a larger replay buffer of 800,000 episodes, and an MCTS in which each inference picks a random model, flip and torus shift so that visit counts average over them.

**Assessment.** This is the cleanest evidence in the competition for what the input alone is worth: a near-default learner with better planes, and no search at all, finished 4th, 2.5 points from 3rd. The planes work because they hand the network facts it would otherwise have to infer from a single frame: which cells free up next step, and who wins a head-on. The 40 to 50 points from test-time augmentation are cheap and transfer to any grid problem with symmetries, but they saturate fast, as the team says. The comparison with Goosebumps is instructive: Goosebumps built equivariance into the network and searched; Goose luck averaged over symmetries at play time and did not search. Both are ways of buying robustness with the same second, and the search-plus-equivariance route scored higher.

### 5th: takedarts, AlphaZero written from scratch

GeeseZero used no external data, no pretrained model and no RL library: about 350k self-play games generated on a single 32-core Threadripper 3970X, each new network trained on the latest 60k games, and the strongest evaluated model generating the next round. The input is shifted so the head sits at the centre and rotated so the goose faces north, 98 planes on an 11 by 11 crop, so the network sees every position from the same viewpoint. A stem reduces this to 64 by 7 by 7, followed by 8 pre-activation residual blocks with a positional embedding. The outputs are 3 policy values (left, straight, right) and 3 value outputs (the probability of finishing 1st, 2nd and 3rd), all sigmoid, trained with mean squared error. Food is randomly removed from training inputs, because the search visits futures where food has been eaten.

![takedarts' collision penalty: in one shared tree a goose squeezes into a cell another goose could also enter; the penalty makes it avoid those cells](/imgs/blogs/kaggle-hungry-geese-solutions-10.webp)

The trick worth stealing is in the figure. Generating games with one tree that decides all four geese is four times faster than running four agents, but then each goose "knows" the others' moves and becomes unrealistically good at dodging. The penalty on potential collision cells puts back the fear a real opponent should inspire. His DUCT search replaced UCB1 with a value-weighted term, $(v_r p_i + \sum_k v_{ik}) / (1 + n_i)^{3/2}$, and normalised each node's values to sum to 1 across players, which, he notes, made his geese hunt as well as survive. A simple dead-end look-ahead filters obviously fatal moves, and six hand-set parameters (collision penalty, eating bonus, a survival-versus-1st dial and three search and value biases) shape the agent's character. With Numba and one PyTorch thread he got 40 to 60 search iterations per move.

**What the repository adds.** The [MIT-licensed code](https://github.com/takedarts/hungry-geese) (copyright Atsushi Takeda) gives the loop's settings. Self-play generates 1,000 games per call at 320 visits per move ([generate.py](https://github.com/takedarts/hungry-geese/blob/705ec793da816553811330ce1a101e05a58a5492/src/generate.py)). Training takes the latest 60 record files for 800,000 iterations at batch 256, SGD at 0.1 cut tenfold at each quarter ([train.py](https://github.com/takedarts/hungry-geese/blob/705ec793da816553811330ce1a101e05a58a5492/src/train.py)). A new model is chosen by 400 games at 100 visits. The submission template searches 160 nodes with the collision penalty **set to 0**, so the penalty is mainly a data-generation device; at step 0 the agent hard-codes it to 0.9 and skips the model. A distillation script the writeup never mentions trains smaller students (48 or 32 channels) on an average of game labels and the three newest models; the repository does not say which file was submitted.

The exploration and penalty code, two excerpts from [agent.py](https://github.com/takedarts/hungry-geese/blob/705ec793da816553811330ce1a101e05a58a5492/src/agent.py):

```python
def select_actions_by_ucbr(moves, safe, player):
    values = get_move_values(moves, safe, player) / (moves[:, :, MOVE_VISIT] + 1e-6)
    visits = np.sqrt((1.0 + np.random.rand(4, 1)) / (moves[:, :, MOVE_VISIT] + 1e-6))
    return np.argmax(values * visits * moves[:, :, MOVE_ENABLED], axis=1)

# excerpt of _get_penalty
for oidx in range(4):
    if oidx != player_index and self.field[oidx * FS + FP, y, x] != 0.0:
        collision = self.setting.collision if self.step != 0 else 0.9
        penalty += (1.0 - penalty) * collision
```

`values` is each move's mean value. `visits` shrinks as a move is tried, and the random term makes parallel self-play games explore differently. The product is maximised for all four geese at once, with disabled moves zeroed. There is no separate policy term: the network's policy enters once, in the initial value of a new move. In the second excerpt every opponent head that could reach the cell raises the penalty by the same fraction of what remains, so two threats cost less than double.

**Assessment.** GeeseZero is the proof that the AlphaZero recipe, done carefully by one person on one workstation, reaches 5th without borrowing anyone's games or library. The parts that carry it are the viewpoint normalisation (one canonical frame for every position, the same idea 12th place used) and the shared-tree speedup with its collision penalty, a 4 times cheaper data engine with a fix for its one bias. The custom exploration term is the fragile part: it is untested against UCB1 in public numbers, and takedarts himself says he does not know whether his parameter settings were good. Against 3rd, who started from cloned data, he paid in time to bootstrap from nothing and finished 5.9 points behind; against the winner, his search ran the same handful of iterations, so his result also rested on the prior.

### 6th: Daewoo Myoung, three models and a careful validator

Daewoo Myoung chose HandyRL because it was "easier to read and study the code than other libraries", then changed two things, the input and the loss, and added an ensemble and a validator.

**Inputs.** He trained on three input shapes, all 7 by 11: the public 17 planes (heads, tails, bodies, previous heads, food); the same plus a step-number plane (step divided by 200), 18 planes; and a long-memory version with the previous 40 positions of every body, 4 times 44 plus 2, or 178 planes (the listed groups add to 174; the previous-head planes appear to be missing from the list). His public HandyRL fork holds only configuration changes, not the solution.

**Model and loss.** A bigger trunk than the public 12 blocks of 32: 18 residual blocks of 3 by 3 convolutions with 128 filters and batch norm. The policy uses head extraction as in GeeseNet; the value combines it with average pooling. In the comments he gives the one ablation of the writeup: UPGO for the policy loss with V-trace for the value loss beat using MC, UPGO or V-trace alone by "50 or more" on the leaderboard.

![Daewoo Myoung's ensemble on illustrative numbers: three models' move probabilities are summed, the reverse move is struck out, and the best remaining move is played](/imgs/blogs/kaggle-hungry-geese-solutions-11.webp)

**Ensemble.** At play time he summed the outputs of his three best leaderboard models and took the argmax, skipping the move that reverses the last one. In the example the sum's top move is the illegal reverse, so the mask decides the game. There was no search and no test-time augmentation: one model took 0.05 s and the ensemble 0.15 s, so most of the one-second budget went unused.

**Validator.** Every daily checkpoint played 100 games against one imitation agent and two copies of the public RL agent, scored +5, +1, -1 and -5 for 1st to 4th, and only the day's best was submitted. Asymmetric scores reward winning more than avoiding last, which matches a ladder that rates by placement.

**Assessment.** The loss split carries the most measured gain here, about 50 points, and it rests on a sound reason: UPGO pushes the policy toward the best outcomes the agent has seen, while V-trace keeps the value an unbiased estimate, the same pairing 3rd place reached by switching targets over time. The ensemble is cheap insurance against one model's quirks, but at 0.15 s per move it leaves 85% of the clock idle, and 2nd and 3rd show what search could have done with that time. The validator is the most transferable piece: a fixed, mixed opponent pool and a score that mirrors the real objective make a daily "ship or not" decision cheap. Compared with Goose luck one place above, the two designs are close cousins (HandyRL, no search, a play-time trick); Goose luck spent its spare time on symmetry averaging, he spent his on a wider model and three voters, and they ended 11.4 points apart.

### 7th: CGILAB x H2O.ai, a late entry measured step by step

CGILAB joined late and built in three layers, each measured over 400 games against two kinds of opponents, three copies of a greedy agent and three copies of the public "smart_rl" agent, reporting how often they finished 1st and top two.

![CGILAB's ablation: supervised learning wins 51.5% of games against three public RL agents, adding MCTS lifts that to 65.75%, adding two heuristics to 77.5%](/imgs/blogs/kaggle-hungry-geese-solutions-12.webp)

The network is the public HandyRL architecture trained by supervision on 21,000 scraped top episodes, over half of them Goosebumps' games, so in effect they cloned 2nd place. It got four policy and four value heads so one inference serves every goose in the search, a step-number plane, and value targets of [1, 0, -1, -1] to "strive for the first place". It converged fast: batch size 1024, Adam at a fixed learning rate of 0.01, 150,000 steps, about 82% move accuracy. Search is decoupled PUCT with exploration constant 1.25, no food spawns, tree reuse when the opponents' moves are already in the tree, thinking time of 1 s plus the remaining overage divided by the remaining steps, and an early stop when the runner-up move cannot catch up: 50 to 150 simulations per second, with strength rising up to about 200 simulations. The two heuristics each fix a bug they watched happen. Changing the 2nd-place terminal value to -0.2 stopped their goose suiciding to avoid a tiny negative network value in a two-goose endgame. Adding 0.5 to opponents' priors for moves next to our head made the search take head-on threats seriously.

The full table has two opponent pools and two measures, each cell over 400 games (1st place % / top two %):

| Method | vs 3 greedy | vs 3 smart_rl |
| --- | --- | --- |
| Supervised | 77.25 / 89.50 | 51.50 / 69.00 |
| + MCTS | 79.50 / 89.25 | 65.75 / 84.50 |
| + heuristics | 88.75 / 95.25 | 77.50 / 91.00 |

**Assessment.** This is the only top-10 writeup with a clean three-row ablation, and it shows that the measured value of a component depends on the opponent. Against greedy bots search is within noise (+2.25 on 1st place, -0.25 on top two) and the gain comes from the heuristics (+9.25). Against the RL bots search adds 14.25 points of 1st-place rate and 15.5 of top two, the heuristics another 11.75 and 6.5. Both heuristics patch a flaw in a shared-network search (every simulated opponent thinks like you, and a small value bias becomes a suicidal plan), so they are less "rules" than bug reports, and the team says RL should learn them instead. Cloning 2nd place got a late entry to gold quickly: if the best agent's games are public, supervised learning is the fastest path to a strong prior. It also set the ceiling, and they finished 86.6 points behind the team they cloned.

### 8th: TCOR3, a chess engine's network inside AlphaZero

nagiss and kkt89 joined around the last month and replaced the CNN with an NNUE, the Shogi and Stockfish design: a four-layer MLP whose first layer is an EmbeddingBag over about 2,400 binary features from 44 cheap variables. They did not use NNUE's signature incremental update, only its sparse input; inference was written in C++ with hand-vectorised AVX2 for the evaluation server's Broadwell CPUs, and one inference returns policy and value for all four geese. The search ran about 100k nodes per second locally, with about 60% of the time spent in the evaluation function, and the network was trained on about 200,000 self-play games at 0.1 s per move, which they call "probably not enough".

![TCOR3's pairwise value on illustrative numbers: six pairwise win probabilities sum into each goose's expected number of rivals beaten, and the four values total 6](/imgs/blogs/kaggle-hungry-geese-solutions-18.webp)

Their value head is the elegant part. The value difference between two geese is treated as log-odds of one finishing ahead, and the loss is cross-entropy over all six pairs. At play time each goose's value is the sum of its three pairwise probabilities, an expected number of rivals beaten between 0 and 3. The four values always total 6, one point per pair. Search narrowed possible food spawns to three cells to go deeper.

Their [repository](https://github.com/Lgeu/hungry_geese) has no licence file, so this is a paraphrase in pseudocode of [Evaluator.hpp](https://github.com/Lgeu/hungry_geese/blob/cbe99c2315ad54eaf4da2b71d7a6499345d18189/KKT89/src/Evaluator.hpp#L511-L533):

```python
# Pseudocode paraphrase, not the team's source
for a, b in pairs(geese):
    if eliminated(a) or eliminated(b):
        award_true_result(a, b)
    else:
        p = sigmoid(score[a] - score[b])
        value[a] += p
        value[b] += 1 - p
assert sum(value) == 6
```

The first branch is the useful one: settled comparisons use the facts, and only open ones ask the network. In [Duct.cpp](https://github.com/Lgeu/hungry_geese/blob/cbe99c2315ad54eaf4da2b71d7a6499345d18189/KKT89/src/Duct.cpp#L386-L391) selection is PUCT with $c_{puct} = 0.25$, plus one virtual visit worth 3.0, the maximum value, so an untried move looks optimistic. The final move mixes mean value and visit share with a constant of 100.

The repository also keeps raw results of local tournaments that serve as ablations. Each figure is the share of games the first agent finished above the second:

| Comparison (games in the run) | Share |
| --- | --- |
| PUCT vs UCB1 (1,960) | 0.788 |
| averaged UCB1 and PUCT vs UCB1 (1,960) | 0.792 |
| PUCT with c = 4 vs default (1,719) | 0.408 |
| c = 0.25 vs c = 0.125 (6,992) | 0.552 |
| averaged UCB1 and PUCT (c_puct 0.25) vs PUCT c = 0.25 (6,992) | 0.379 |
| five food candidates vs base (10,000) | 0.500 |
| final move with constant 100 vs base (6,422) | 0.513 |

The last training run logged 38.2 million positions, batch 4096, Adam at 0.001, with 2,458 binary inputs, a 256-wide embedding and int8 layers of 32, 32 and 5 outputs. The loss fell only from 0.762 to 0.743 over the first 16 logged epochs.

**Assessment.** TCOR3 bought search depth with a different network: thousands of times more nodes per second than the Python PUCT agents, from a model cheap enough to run in C++. That they finished 8th, below teams searching 50 nodes per second, repeats the competition's lesson from the other side. Their tables show that using a policy prior at all was the large effect (PUCT over UCB1) and that most later tuning moved shares by a few points or nothing. The averaged formula that tied PUCT early lost clearly once c_puct was tuned, a reason to re-test old winners after changing a constant. The pairwise value transfers to any placement objective, and its fixed total gives a free consistency check.

### 9th: THE GOOSE IS LOOSE, every tool at once

Five people, one 32-core Threadripper with a 2080 Ti, 26 RL experiments and 657 submissions. The base is a customised HandyRL network (next-step tails, food on two layers, disappearance gradients, a different skip pattern), from two long runs of 6 and 9 days, with checkpoints screened by 50 games, then 1,000, 10,000 and 50,000 against the public bot. On top sits a Stockfish-style alpha-beta lookahead with iterative deepening, transposition tables, opponent masking for distant geese, and a flood-fill score mapped onto the network's value.

![Flood-fill area scoring on an illustrative board: cells our goose reaches at least one step before any enemy count as guaranteed territory](/imgs/blogs/kaggle-hungry-geese-solutions-14.webp)

Flood fill counts the cells you reach before any enemy can (26 on this simplified board, where bodies are walls; 13 on the team's own example board); the team also let tails recede. A position with no guaranteed space is a trap before the trap closes. Arbitrating the two engines was the hard part: the policy move was used when the lookahead was inconclusive or, late on, when the policy was more than 95% confident. Aggregating over simultaneous enemy moves by `mean` worked slightly better than the pessimistic `min`. Hand rules covered danger cells, traps, corridors and 1v1 endings. ONNX Runtime cut inference time to a third, freeing budget for lookahead.

Their local metric scored 1st to 4th as 2.0, 0.75, -0.75 and -2.0 against three public bots. The pure network scored 0.87; with lookahead, flood fill and rules, 1.37. The final agent's placement rates of 0.722, 0.139, 0.086 and 0.052 give ${2.0 \times 0.722 + 0.75 \times 0.139 - 0.75 \times 0.086 - 2.0 \times 0.052 = 1.38}$, matching their reported 1.379. It beat the public bot 72% of the time, and 100% once the agent knew the bot's deterministic moves: the bot was "about 25% of all submissions".

The published [agent](https://github.com/digitalspecialists/hungrygeese/blob/750df34f076fa46c7ff96d269393359ea3f2c94b/kaggle_public_agent.py) (no licence file, no training code) adds detail. It is an ensemble: two policy networks, each averaged over four flips, plus a separate value network, all in ONNX on one thread. The margin for preferring the policy move is 0.01 in search score. The `mean` aggregation they describe is switched off in the shipped flags. And a hard-coded timestamp keeps the agent "cautious" for the first 5,400 seconds after submission, after which it starts trusting a very confident policy and exploiting opponents that ignore danger.

**Assessment.** The add-ons are worth 0.5 on the team's metric, a large lift over the network alone, but the measurement is against one opponent, the public bot, and the ladder result (7th at submission close, 9th final) says much of that lift was specific to it. The flood fill is the strongest single tool and transfers to any territory game; the bot detector is the most competition-specific, profitable only because a large share of the field ran the same deterministic agent (their estimate is a quarter; a later count of exact move matches, cited below, says up to 17.5%). The arbitration rule exposes the cost of hybrids: two engines that disagree need a referee, and the team admits "I don't think we quite got there". Compared with Goosebumps, who put opponent modelling inside one search, 9th place bolted three systems together and finished 88 points lower.

### 10th: the writeup that went with its team

**No writeup survives.** The 10th-place solution (1212.1) was a notebook posted by shoheiazuma, author of the public AlphaGeese baseline and training notebooks that 3rd, 7th and 28th place built on. The notebook now returns 404 and the team account is deleted, and no comment thread or index post quotes its contents. It would be easy to assume 10th ran the author's own AlphaGeese baseline, and nothing on record says so; this post leaves the method blank. What the record does show is the author's influence: the AlphaGeese baseline was among the competition's popular notebooks in the organisers' recap, and three other top-30 teams cite it by name.

### 12th: ironbar, the experiment log

ironbar's [repository](https://github.com/ironbar/hungry_geese) holds the most detailed experiment record any competitor published: a 2,200-line [modeling report](https://github.com/ironbar/hungry_geese/blob/d38a747d6b528acbe10eb7a4986ab46be6e6add6/reports/04_Modeling.md), a 35-agent local league and [slides](https://docs.google.com/presentation/d/1Qcf1tAl4PdOCoZuRddUdJ5ESJmevntuUf9S9Th_U8Aw/export/txt). The method is deep Q-learning on an 11 by 11 head-centred board with 17 planes and 9 scalars.

![ironbar's local Elo ladder rises from a greedy agent at 981 through five designs to nerva at 1842](/imgs/blogs/kaggle-hungry-geese-solutions-21.webp)

| Change (local Elo unless noted) | Effect |
| --- | --- |
| Reward over a window of 1 step, then 3 or more | 1058, then about 1300 |
| Monte Carlo return to TD (Q*) target | wall at about 1400, then above 1500 |
| Flip test-time augmentation | 1513 to 1541 |
| 45-model ensemble | no better than one agent |
| Width 64, 128, 256, 512 units (0.15M to 9.7M parameters) | 1617, 1716, 1730, 1758 |
| Learning rate 2e-5, 4e-5, 1e-4, 2e-4 (epochs to reach 1700) | 362, 199, 96, 67 |
| Exploration epsilon 0.05 to 0.02 | match length 130 to 160 steps; death ratio 0.75 to 0.46 |
| Batch norm | hurt: value overestimation |
| About 200,000 downloaded top games | worse than local self-play data |

Two process findings matter as much. A state bug affecting agents not in the first seat survived many runs, and fixing it added about 100 Elo. Playing against **frozen** strong agents was the first setup that kept improving past the best one. The planned MCTS was never built.

The key mechanism, paraphrased from [deep_q_learning.py](https://github.com/ironbar/hungry_geese/blob/d38a747d6b528acbe10eb7a4986ab46be6e6add6/scripts/efficient_deep_q_learning/deep_q_learning.py#L217-L240) because the repository has no licence:

```python
# Pseudocode paraphrase, not the author's source
q_next = model(next_states)
q_next[certain_death] = death_reward
target = reward + not_terminal * discount * q_next.max(axis=1)
```

The second line writes what the rules already know over the network's guess, so the maximum never picks up an optimistic value for a suicidal move.

**Assessment.** Width bought 141 Elo across a 65-fold increase in parameters, while the target definition and a bug fix each moved about 100 or more. That is the usual shape of a value-learning project: the data and targets come first, size later. The numbers are from a closed local league, which the author's own ladder experience warns about: three copies of one agent ended about 75 points apart.

### The best contrasting entry: pure hand-written search

LiamK's rules agent, the opposite design, had no learned component at all: an AlphaZero-shaped MCTS with a hand-written value (final scores of $-1, -0.33, 0.33, 1$ by placement, with live geese splitting the rest by length), priors that made instant-death moves unlikely and a risk-averse blend of mean and worst-case values. Food was handled by re-sampling spawns on every pass from the root, so values averaged over food placements. These agents led the leaderboard early, then "steadily fell away as RL competitors improved". On the day of the writeup the best one sat at 1189, a little outside the top 10, and about 124 points below the winner. His Rust port made the search 10 times faster and gained only modestly: the weakness was opponent modelling, not depth.

**Assessment.** This is the control experiment the competition never ran on purpose: the same search shape as the neural agents, 300k to 400k states per second against their 20 to 60, and a hand-written evaluator. It lost by about 124 points. A tenfold speedup buying "only modest" gains is the strongest evidence in the post that evaluation quality, not search depth, was the binding constraint. Rules still have a place: they shipped first, led early, and their pieces (death masks, risk-averse values) reappear as play-time patches in 2nd, 7th and 9th.

### Every other writeup, by approach

**Network plus search.** 11th ([tereka and team](https://www.kaggle.com/competitions/hungry-geese/discussion/263655)) cloned games above 1230, fine-tuned with HandyRL, then re-cloned, and multiplied the policy by a C++ decoupled-UCT score whose 10-turn playouts used a public "crazy goose" agent and predicted public clones exactly at the root. 28th ([imori](https://www.kaggle.com/competitions/hungry-geese/discussion/263709)) trained HandyRL for 5,000 epochs and learned that RL "needs more epochs and post processing like MCTS". "[No RL Here](https://www.kaggle.com/competitions/hungry-geese/discussion/255571)" (about 60th to 120th) ran Numba alpha-beta to depth 6 to 14 with a small NNUE-style value net distilled from the public HandyRL agent.

**Pure cloning and post-mortems.** 58th ([Kirderf](https://www.kaggle.com/competitions/hungry-geese/discussion/263130)) found a ResNet cloned from about 4M replays above about 1100 beat RL models trained for days. 70th ([Wild Goose Chase](https://www.kaggle.com/competitions/hungry-geese/discussion/263461)) published a course [report](https://tonghuikang.github.io/ai-project/report.pdf) analysing the public HandyRL model's weaknesses and MCTS variants.

The 70th-place [report](https://tonghuikang.github.io/ai-project/report.pdf) adds the one public leaderboard comparison of variants, with many identical copies of each:

| Agent | Copies | Mean rating | Std | Max |
| --- | --- | --- | --- | --- |
| Unedited AlphaGeese notebook | 35 | 1020 | 10.4 | 1043 |
| Fine-tuned network | 11 | 1024 | 13.6 | 1045 |
| Assume rivals play the public bot deterministically | 10 | 1037 | 10.4 | 1055 |
| Spend overage time on close moves | 8 | 1030 | 10.0 | 1043 |
| Soft-mask dangerous moves | 8 | 1001 | 20.3 | 1025 |

Identical copies spread with a standard deviation near 10, a useful yardstick beside the 1.3-point margin at the top (measured near 1000, not at 1300). The soft mask won more local games than the baseline and rated 19 points lower. The same report says agents matching the public bot move for move made up to 17.5% of submissions.

## The technique matrix

![Technique matrix of the top nine: self-play RL in seven columns, play-time tree search in six, with the winner using self-play, search, torus handling, opponent modelling and an ensemble](/imgs/blogs/kaggle-hungry-geese-solutions-19.webp)

Read it by row. Self-play RL appears in seven of the top nine, play-time tree search in six, cloning in four, and no technique is in every column. Each row, judged on the evidence:

**Self-play RL (1st, 3rd, 4th, 5th, 6th, 8th, 9th).** What: agents improve by playing copies of themselves, here mostly through HandyRL's off-policy actor-learner, or AlphaZero's play-train-evaluate loop in 5th and 8th. Why it worked: the game is cheap to simulate and fully observed, so a CPU box generates millions of positions, and self-play sees the consequences of bad moves that cloned data never contains. Assessment: it carries the competition's top result and four of the top nine relied on it without search. Its costs are compute (a day on 64 cores for an 1100-rated model) and tuning, and the 9th-place curves show checkpoint quality swinging epoch by epoch. It transfers wherever a simulator exists.

**Behaviour cloning (2nd, 3rd, 7th, plus 9th's side agents).** What: supervised learning on scraped top-agent moves. Why it worked: by mid-competition the ladder itself was a free dataset of strong play, and Goosebumps' filter made it clean. Assessment: the fastest route to a strong prior (7th reached gold late with it), capped near the level of the games copied. It is the right choice when compute is short and expert logs are plentiful, which describes most production settings.

**Play-time tree search (1st, 2nd, 3rd, 5th, 7th, 8th).** What: PUCT, DUCT or NNUE-backed MCTS over 20 to 150 iterations per second in Python, thousands or more with compiled simulators. Why it worked: it catches tactical blunders a single network pass misses, especially near the end, where 3rd's step-199 fix made it deeper. Assessment: worth 14.25 points of 1st-place rate in 7th's ablation, but only as good as its prior (the toy in the winner section), and harmful in 2nd's experiment when paired with the wrong prior. 4th and 6th placed well without it.

**Symmetry, in the network or at play time (1st, 2nd, 4th, 5th, 9th).** What: torus padding and equivariance, viewpoint normalisation, or averaging over flips and shifts. Why it worked: the board has no edges and no preferred direction, so every symmetric copy is a free sample. Assessment: cheap and reliable; 40 to 50 points for 4th, and no augmentation needed at all once it lives in the architecture.

**Opponent modelling and hand patches (1st, 2nd, 7th, 9th).** What: attacking, randomised opponents inside the search, per-opponent noise, prior boosts near our head, a public-bot detector, terminal-value tweaks. Why it worked: a shared-network search assumes every goose thinks like you, and the ladder's geese did not. Assessment: large local gains (7th's heuristics, 11.75 points of 1st-place rate), but the most ladder-specific row of the matrix; the general lesson is to model the field you will meet, not the field you trained against.

**Ensembles (1st, 6th, 9th).** What: a network combined with a search (1st), or several networks combined (6th, 9th). Assessment: the winner's version mixes two different kinds of judgement, which is not the same as averaging similar models; ironbar found a 45-model average no better than one agent.

## What did not work

| Tried | Team | What happened |
| --- | --- | --- |
| A2C and IMPALA self-play with environments on the GPU | Goosebumps | Very fast (5 to 6 games per second, a competent agent within an hour), but policies were "too close to deterministic" to serve as MCTS priors |
| Cloned network + fast compiled Rust search | Goosebumps | Weaker than either part alone |
| MCTS inside the self-play training loop | Goosebumps | "Kind of worked, but was too slow to train" |
| Action masking or rules inside self-play | THE GOOSE IS LOOSE | "Just seemed to prevent learning" |
| Flood fill and corridor features as extra network inputs | THE GOOSE IS LOOSE | Did not help the RL network |
| MCTS and other search on a HandyRL agent | Goose luck | No score improvement; shipped without search |
| Ramping `forward_steps` and $\gamma$ up and down | NejuMixWATORI | "Not clear that it worked" |
| A pure flood-fill rules bot with 2-step lookahead | THE GOOSE IS LOOSE | "Quite a reasonable bot", but the crowded board made it a "statistical survival game" rules could not handle |

**GPU self-play with A2C and IMPALA.** The mechanism was impressive: hundreds to thousands of environments on one 8 GB GPU. It failed for a reason specific to search: policy-gradient training sharpens the policy toward one move, and a near-one-hot prior tells PUCT nothing about the alternatives. Assessment: a fast learner is not automatically a good prior; an entropy bonus or a distillation into a softer policy is the usual fix, and Goosebumps' own cloning used a large entropy bonus of 0.1 with the stated aim of keeping its predictions uncertain.

**Cloned network plus fast search.** A network-plus-search combination won for HandyRL and lost for Goosebumps, and the latter's explanation (the clone "rarely made it to step 200" against itself) points to a prior that has never seen its own mistakes. Assessment: informative but not a clean isolation, since the two teams' searches differed too: the winner's was built to model attacking opponents and to cover its own network's faults.

**MCTS inside self-play.** AlphaZero's own method, too slow on one machine. Assessment: a compute problem, not a design problem; 5th place made it work with a shared tree and 4 times cheaper games.

**Rules and features inside RL training.** Masks and rules "prevented learning", and flood-fill inputs did not help. A plausible reading: masks remove the bad outcomes the agent needs to learn from, and a feature the network can already compute adds little. Assessment: the same tools helped 9th at play time, which echoes [reward hacking and Goodhart's law](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law): constraints imposed during learning change what gets learned.

**Search on top of a good HandyRL agent (4th).** It did not improve their score, while it did for others. Assessment: a search is only as good as its value and its opponent model; bolted onto a network not trained to supply calibrated values, it can cost as much time as it saves, which is why 3rd retrained with V-trace before searching.

**Schedules and the rules bot.** The ramped horizon had no measurable effect, and a flood-fill bot hit a ceiling because on a crowded board every move risks a death that depends on others' choices. Assessment: both point the same way as the rest of the table; the learnable part of this game was the statistics of other geese, and only data could supply them.

Two patterns. A good policy is not automatically a good prior: near-deterministic policies give search nothing to weigh. And rules hurt inside training but helped at play time.

## Lessons

1. **Under a tight clock, the prior decides the search.** Goosebumps' hypothesis for why HandyRL's network plus search worked where their own combination did not: the self-play net "made better initial predictions" than their clone (263686).
2. **Clone the games, not the players: filter by the weakest seat.** Keeping only games where every agent clears a rising bar "almost always" made the clone stronger (263686).
3. **Spend overage time only where the decision is in motion.** (263686)
4. **Model opponents' unpredictability per opponent.** A per-goose noise weight, fitted in-game, cut head-on collisions (263686).
5. **Put the torus in the architecture.** Circular padding and equivariance replaced a whole class of data augmentation (263686), and 4th place still earned points by averaging over flips and shifts at play time (263690).
6. **A public baseline creates a monoculture you can exploit.** The public HandyRL bot was a large share of submissions (9th's estimate: a quarter, 255931; the 70th report: up to 17.5% exact matches), and 9th place built a detector for it.
7. **Name your network's failures, then build the search to cover them.** DeNA's search targeted missed mates and over-friendly opponents.

Hungry Geese is the first competition in the series where every top team learned from data, and the argument shifted to *which* data. Two of the Goosebumps then won [Lux AI Season 1](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions) with pure RL; that post follows next.

## References

Ranks, team names and ratings come from Kaggle's final leaderboard API; methods and numbers come from each team's own writeup, code, slides or posts, recomputed where this post does arithmetic.

**Competition**

- [Overview](https://www.kaggle.com/competitions/hungry-geese)
- [Organisers' recap](https://www.kaggle.com/competitions/hungry-geese/discussion/264053)
- [HandyRL announcement and public config](https://www.kaggle.com/competitions/hungry-geese/discussion/218190)
- [Index of solution writeups](https://www.kaggle.com/competitions/hungry-geese/discussion/263954)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | HandyRL | [discussion (deleted)](https://www.kaggle.com/competitions/hungry-geese/discussion/263279) | [library](https://github.com/DeNA/HandyRL) | [DeNA engineering](https://engineering.dena.com/blog/2021/12/distributed-reinforcement-learning-with-handyrl/), [DeNA news](https://dena.ai/news/kaggle-hungry-geese/) |
| 2nd | Goosebumps | [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/goosebumps-goosebumps-solution-2nd-place) | [repo](https://github.com/IsaiahPressman/Kaggle_Hungry_Geese) | none found |
| 3rd | NejuMixWATORI | [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/nejumixwatori-3rd-place-solution) | none found | [slide](https://speakerdeck.com/hoxomaxwell/kaggle-hungry-geese) |
| 4th | Goose luck | [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/goose-luck-4th-place-solution) | [member's personal fork](https://github.com/IMOKURI/Hungry-Geese/tree/5e770b3278452c2ba4006c18a43a16d572c636ac) | none found |
| 5th | takedarts | [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/takedarts-5th-place-solution-geesezero) | [repo](https://github.com/takedarts/hungry-geese) | none found |
| 6th | Daewoo Myoung | [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/daewoo-myoung-6th-place-solution) | none found | none found |
| 7th | CGILAB x H2O.ai | [discussion](https://www.kaggle.com/competitions/hungry-geese/discussion/263486) | none found | none found |
| 8th | TCOR3 | [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/tcor3-8th-place-solution) | [repo](https://github.com/Lgeu/hungry_geese) | [member's field survey](https://speakerdeck.com/nagiss/kagglesimiyuresiyonkonpenodong-xiang) |
| 9th | THE GOOSE IS LOOSE | [discussion](https://www.kaggle.com/competitions/hungry-geese/discussion/255931) | [repo](https://github.com/digitalspecialists/hungrygeese) | none found |
| 10th | deleted team | [notebook (now 404)](https://www.kaggle.com/shoheiazuma/10th-place-solution) | none found | none found |
| 11th | The wisdom of Manjushri (tereka) | [discussion](https://www.kaggle.com/competitions/hungry-geese/discussion/263655) | none found | none found |
| 12th | ironbar | [discussion](https://www.kaggle.com/competitions/hungry-geese/discussion/255440) | [repo](https://github.com/ironbar/hungry_geese) | [slides](https://docs.google.com/presentation/d/1Qcf1tAl4PdOCoZuRddUdJ5ESJmevntuUf9S9Th_U8Aw/export/txt) |
| 28th | PomuPomuPurin (imori) | [discussion](https://www.kaggle.com/competitions/hungry-geese/discussion/263709) | none found | none found |
| 58th | Kirderf | [discussion](https://www.kaggle.com/competitions/hungry-geese/discussion/263130) | none found | none found |
| 70th | Wild Goose Chase | [discussion](https://www.kaggle.com/competitions/hungry-geese/discussion/263461) | [repo](https://github.com/tonghuikang/ai-project) | [report](https://tonghuikang.github.io/ai-project/report.pdf) |
| about 60th to 120th | No RL Here | [discussion](https://www.kaggle.com/competitions/hungry-geese/discussion/255571) | none found | none found |

**Code and earlier work**

- [AlphaGeese baseline](https://www.kaggle.com/shoheiazuma/alphageese-baseline)
- [AI Smiley article on the 1st-place team](https://aismiley.co.jp/ai_news/kaggle-hungry-geese-dena-quantum/)
- [quantum press release on the win](https://prtimes.com/main/html/rd/p/000000049.000024667.html)

**Related posts on this blog**

- [Kaggle Google Research Football](/blog/machine-learning/learn-from-kaggle/kaggle-google-research-football-solutions)
- [Kaggle Lux AI Season 1](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions)
- [Multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals)
- [n-step returns and TD(lambda)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda)
- [On-policy vs off-policy](/blog/machine-learning/reinforcement-learning/on-policy-vs-off-policy-a-practical-guide)
- [Offline RL](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets)
- [Reward hacking and Goodhart's law](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law)
- [RL for game playing](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago)
