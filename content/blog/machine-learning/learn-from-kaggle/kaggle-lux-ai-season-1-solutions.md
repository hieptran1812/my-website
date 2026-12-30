---
title: "Lux AI Season 1 on Kaggle: one network for every unit, trained on a home PC, beat the rules"
date: "2026-12-03"
publishDate: "2026-12-03"
description: "Lux AI Season 1 was the first Kaggle simulation competition where deep RL from scratch beat both rules and imitation. This is how Toad Brigade's whole-board action map sidestepped per-unit credit assignment, how reward shaping served as scaffolding, why the imitation teams stalled 200 to 300 points behind, and what transfers."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "lux-ai", "self-play", "impala", "ppo", "imitation-learning", "credit-assignment", "multi-agent"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 48
---

> **TL;DR.** Lux AI Season 1 (August to December 2021, 1,178 teams) is a 1v1 city-building game where every worker, cart and city tile needs an order every turn and anything without fuel dies at night. Toad Brigade won at 2078.7 with deep RL from scratch: one fully convolutional network that issues an action for every square at once, trained with IMPALA plus a KL term to a frozen teacher, on one personal PC with two GPUs. 2nd place was also deep RL (PPO on a dense hand-made reward); imitation took 4th to 6th; the best rules agent finished around 12th to 15th. **The one lesson:** the credit-assignment wall that sank RL in Halite is not a law of nature. Make the whole army one image-in, image-out policy, and a win/loss reward is enough.

![Approach strip for Lux AI Season 1: the RL self-play family is lit, Rules, Search, Imitation and Hybrid are not](/imgs/blogs/kaggle-lux-ai-season-1-solutions-1.webp)

The strip above is the series' running scoreboard: five families of game agent, one lit box per competition. Rules won [Halite IV](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions), a solver ruled [ConnectX](/blog/machine-learning/learn-from-kaggle/kaggle-connectx-solutions), a gradient-boosted model on replays took [Santa 2020](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2020-candy-cane-solutions), and deep RL had won only [Google Research Football](/blog/machine-learning/learn-from-kaggle/kaggle-google-research-football-solutions), where the game handed it one controlled player and a dense reward. Lux AI Season 1 is the first time RL self-play wins a game that looks like Halite: many units, one shared outcome. The irony: the winning team started with a rules agent because rules had won Halite, and within a month their RL agent was beating it.

Ratings work as in the series opener, [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work); Lux ran its final games for two weeks after the deadline.

## 1. The game in 60 seconds

Two players share a square grid, 12×12 to 32×32, scattered with trees (wood), coal and uranium. Each starts with a city tile and a worker. Workers mine and turn a full load into a new city tile; carts haul cargo; city tiles build units and research, which unlocks coal and then uranium.

![Game card: a redrawn 12x12 Lux board with forests, coal, uranium, two players' cities, workers and carts, the day and night ribbon over 360 turns, and the time budget annotated](/imgs/blogs/kaggle-lux-ai-season-1-solutions-2.webp)

The twist is the clock. Every 40 turns bring 30 turns of day and 10 of night. At night every unit and city burns fuel, and anything that cannot pay vanishes. After 360 turns (9 cycles), the most surviving city tiles wins, with unit count as the tiebreak. The rhythm: expand by day, stockpile before dusk, and in the last cycles throw everything into cities that only have to live until turn 360.

As an MDP, from one player's seat:

| Element | Lux AI Season 1 |
| --- | --- |
| State | The whole board: resources per square, every unit's position, cooldown and cargo, every city's fuel, both teams' research points, the turn. Fully observed. |
| Action | One action per worker, per cart and per city tile, every turn, for a set of units whose size changes all game |
| Transition | Simultaneous moves, mining, night upkeep, resource regrowth after the mid-competition rules change |
| Reward | Win or loss at turn 360: most surviving city tiles |
| Opponent | One other bot drawn from the live ladder |
| Budget | 3 s per turn plus a 60 s overage pool (running it dry freezes the agent), 100 MB submission |

How big is the action? The winner's own discretisation gives a worker 19 choices (no-op, 4 moves, transfer all of one of 3 resources in 4 directions, build city, pillage), a cart 17 (the same minus build and pillage) and a city tile 4 (no-op, research, build worker, build cart). With 30 units on the board that is 19 to the 30th power joint actions per turn, and the count changes every turn.

## 2. What made it hard: the same wall that stopped RL in Halite

The setup should look familiar from Halite: a fleet whose size keeps changing, long episodes, one bit of reward at the end. There the winner spent a month on deep RL and got ships that would not do "anything different from standing still". The wall was the [credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem): when dozens of units share one final score, each unit's gradient drowns in noise from all the others.

![Two panels: on the left each worker has its own small policy and they share one win signal with a question mark over who earned it; on the right one network reads the whole board and writes a whole-board action map, actions are read only on squares that hold a unit, and one reward trains it](/imgs/blogs/kaggle-lux-ai-season-1-solutions-3.webp)

The left panel is the natural design: one policy per unit, all trained on the shared win. Isaiah Pressman of Toad Brigade rejected it: "it is not so clear how to assign reward to the independent units." The right panel is what he built: the whole board in, an action distribution on every square out, read only where a unit or city needs an order.

Why does that help? Coordination moves inside the network: "you mine, I haul" is learned as one pattern, not negotiated between two learners. The turn's log-probability is the sum over every acting unit, the log of the joint probability of the whole turn, and one reward pushes on that joint move. Credit assignment becomes the familiar single-agent kind, where a value function and multi-step returns can do their job. (Background: [multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals).)

The second hard thing was the simulator. RL is all you need (RLIAYN), the 2nd-place team, spent 80% of training time inside the engine's `step` call even after optimising it: about 300 steps per second, a bit over 1 million an hour. When samples are that expensive, the choice of learning algorithm matters.

## 3. The scorecard

[Lux AI Season 1](https://www.kaggle.com/competitions/lux-ai-2021) had 1,178 teams, 1,449 competitors and 22,331 submissions, with a USD 10,000 main prize pool (1st 4,000, 2nd 2,500, 3rd 1,500, 4th and 5th 1,000 each) plus monthly sprint prizes. The final private leaderboard:

| Rank | Team | Score | Family | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | Toad Brigade (Robert Sturrock, LiamK, IsaiahP) | 2078.7 | RL self-play | One network acts on every square; IMPALA + UPGO + TD(λ) + KL to a frozen teacher; shaped reward only for the first 20M steps | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc), [code](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021) |
| 2 | RL is all you need (Damien Mourot, Théo Cachet) | 1932.5 | RL self-play | PPO from scratch on a dense hand-made reward; tiny 300k-parameter ResNet; KL to previous best; prioritized fictitious self-play | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/rl-is-all-you-need-rliayn-s-approach-online-deep-r) |
| 3 | skyramp | 1828.5 | unknown | No writeup found | no writeup |
| 4 | Team Durrett (bomac1, tsuchhiii) | 1822.8 | Imitation | Cloned the top 7 agents with a shared trunk and one head per agent; used the top agent's head | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/team-durrett-4th-solution-team-durrett-il-from-mul), [code](https://github.com/takuwwwo/LuxAI) |
| 5 | ironbar (Guillermo Barbadillo) | 1791.8 | Imitation | Conditioned U-Net told which of 82 agents to imitate | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293911), [code](https://github.com/ironbar/luxai) |
| 6 | nosound | 1753.2 | Imitation | U-Net clone with a rotation trick; last layers fine-tuned on Toad Brigade replays | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293776) |
| 7 | AKA Fanclub | 1747.6 | unknown | No writeup found | no writeup |
| 8 | A.Saito | 1743.1 | Hybrid | Imitation network plus MCTS on a C++ reimplementation of the engine | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294603) |
| 9 | vitoque | 1698.5 | Hybrid | Imitation network opens, rule engine takes over for the endgame | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/524509), [code](https://github.com/vitoque-git/Kaggle-luxai-Season1-Python-Framework) |
| 10 | Concrete Wasteland | 1689.7 | unknown | No writeup found | no writeup |

Seven of the top ten published a writeup. Counting every rank, and starting from the [organisers' recap](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296519) and a [community summary](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294459), I found **16 team writeups (17 forum threads, one team split theirs in two), all covered below**: the top ten in their own subsections, the rest briefly in section 6. Four of the seven top-ten writeups come with public code, and I flag where the code says something the text does not. The 20th-place thread has since been deleted by its author and survives only as comments.

![Horizontal bar chart of the final ratings: two RL self-play bars on top, skyramp with no writeup, three imitation bars, and the hybrid in 8th, with a bracket showing the 287-point gap from 1st to 5th](/imgs/blogs/kaggle-lux-ai-season-1-solutions-4.webp)

The two RL agents sit alone at the top, 146 points apart. Places 3 to 8 are packed into 85 points, and the three readable entries among places 4 to 6 are all clones. The 5th-place author put his gap to the winner at about 300 points; the leaderboard says 2078.7 minus 1791.8, or 287. The best pure rules agent, Tigga's, finished 15th; his thread, written before the final games settled, is titled "12th (ish)". The best agent with rules in it at all is vitoque's 9th-place hybrid.

![Technique matrix of the top-10 teams checked against code: a board-sized action map in six of the seven with writeups, hand rules in all seven, RL, teacher KL and shaped reward only for the top two](/imgs/blogs/kaggle-lux-ai-season-1-solutions-17.webp)

Read the matrix by rows. Every published team wraps its network in some hand rules. Six of seven, RL or clone, emit all units' actions from **one forward pass** over a board-shaped output; vitoque's network runs once per unit. Three rows belong only to the RL pair: self-play, the teacher KL and the shaped reward. The middle of the table is the clones' toolkit: imitate many agents, specialise to the best one, fix its mistakes with rules. Search and a home-built engine appear exactly once.

## 4. The winning solution, explained

Toad Brigade split the work three ways: Liam on rules, Isaiah on RL, Rob on analysing games. In Isaiah's words, "within the first month the RL approach began to beat the rules-based one, and seemed to be improving monotonically without any signs of plateauing, so the rules-based agent was abandoned from the August sprint onwards." Trained overnight on most nights, the agent improved almost continuously until the last few weeks.

This is also the best-documented entry of the competition. The [repository](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021) (MIT licence) holds the training code, one config file per training phase and a folder of [past submissions with their configs](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021/tree/main/internal_testing/hall_of_fame), and Isaiah answered detailed questions in the [comment thread](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294993). This section uses all three.

### The network: a board in, four maps out

![Tensor diagram of the winner's network: a 12x12 board zero-padded inside a 32x32 frame, embedded to 128x32x32, passed through 24 squeeze-excitation residual blocks with 5x5 convolutions and no normalisation, then split into worker, cart and city logit maps plus a scalar value](/imgs/blogs/kaggle-lux-ai-season-1-solutions-5.webp)

Read the figure left to right.

**Padding with a mask.** Maps come in four sizes (12, 16, 24, 32). Every board is zero-padded to 32×32, and the outputs are masked after *every* convolution. Masking only the input is not enough, and Isaiah's own example in the comments shows why.

![Two rows of 5x5 grids tracing one real square through two averaging convolutions: without re-masking, signal leaks into the padding and flows back so the centre reads 1/9; with a mask after each convolution the centre reads 1/81](/imgs/blogs/kaggle-lux-ai-season-1-solutions-24.webp)

Without the mask, the fake squares act as scratch space: signal walks out over the edge on layer one and comes back on layer two. A 12×12 board inside a 32×32 frame would then compute something different from the same board handled on its own, and the network would have to learn edge behaviour separately for each map size. The squeeze-excitation layer needs the same care. The code averages each channel over the *real* squares only (`rescale_se_input: True`), otherwise a 12×12 map, which fills 14% of the frame, would report averages seven times too small.

**Assessment.** This is plumbing, not strategy, and no ablation was published. RLIAYN skipped it and doubted that it "makes much difference". It costs almost nothing and removes a class of silent bugs, so copy it whenever you batch boards of different sizes.

**Embeddings for discrete features.** Each discrete feature (allied, enemy or no worker on this square; cargo full; coal researched) gets its own learned 32-dimensional embedding; continuous ones (cooldown, cargo, wood, research points broadcast to every square) are normalised. Both go through 1×1 convolutions to a 128×32×32 tensor. Isaiah calls 32 dimensions "excessive" in hindsight for features with two or three values.

**Two clocks as features.** "Turn mod 40" is a 40-way discrete feature, so every position inside the day and night cycle gets its own embedding, exactly what a worker needs to know when to head home before dark. "Game phase" is turn // 40, a 9-way feature. Of that one he writes: "once I added this, the network quickly developed dramatically different behaviors during the beginning, middle, and end game, and I think this feature was a crucial part of its success." Board size is a 4-way feature for the same reason.

**Assessment.** A convolution is the same function on every square and every turn, so unless you hand it the clock it must infer the time from the look of the board. Six of the seven published top-10 teams feed some clock. What the winner did differently was the encoding: a separate embedding per value lets turn 29 and turn 30 mean opposite things, where a single number between 0 and 1 makes them almost identical. The claim is an observation about behaviour, not a measured gain.

**The body.** A fully convolutional ResNet with squeeze-excitation: 24 residual blocks of two 128-channel 5×5 convolutions, no normalisation layers at all, about 20 million parameters. The count checks out: 24 blocks × 2 layers × 128 × 128 × 25 weights is 19.7 million.

**The heads.** Three actor maps (32×32×19 for workers, 32×32×17 for carts, 32×32×4 for city tiles) plus a critic that outputs one value in [-1, 1]. Illegal actions get a logit of minus infinity; no-op is always legal, so masking removes no real option but spares the network from learning movement rules by trial and error.

Here is the core of that interface as a toy. It is **illustrative, not the team's code**:

```python
# Illustrative toy, not Toad Brigade's code: one action map for a whole board.
import numpy as np

rng = np.random.default_rng(0)
H = W = 4
ACTIONS = ["no-op", "N", "E", "S", "W", "build_city"]   # tiny worker action set

logits = rng.normal(size=(H, W, len(ACTIONS)))           # network output: every square
has_worker = np.zeros((H, W), bool)
has_worker[0, 1] = has_worker[2, 2] = has_worker[3, 0] = True
legal = np.ones((H, W, len(ACTIONS)), bool)
legal[0, :, 1] = False          # cannot move north off the top edge
legal[:, :, 5] = False          # cargo not full: cannot build
legal[3, 0, 5] = True           # this worker has a full cargo

masked = np.where(legal, logits, -np.inf)                # illegal -> -inf
logp = masked - np.log(np.exp(masked).sum(-1, keepdims=True))

joint = 0.0
for y, x in zip(*np.nonzero(has_worker)):                # read only squares with a unit
    a = int(np.argmax(logp[y, x]))
    joint += logp[y, x, a]
    print(f"worker at ({y},{x}) -> {ACTIONS[a]:10s} log p = {logp[y, x, a]:.3f}")
print(f"squares ignored: {H*W - has_worker.sum()} of {H*W}")
print(f"joint log p of the turn (sum over units) = {joint:.3f}")
```

```console
worker at (0,1) -> no-op      log p = -0.305
worker at (2,2) -> E          log p = -0.418
worker at (3,0) -> E          log p = -0.726
squares ignored: 13 of 16
joint log p of the turn (sum over units) = -1.449
```

Thirteen of sixteen squares produce logits nobody reads, and that waste is the price of a fixed shape. The last line is the quantity the policy gradient pushes on: one number for the whole turn, however many units acted. Add a unit and you add a term to the sum; the network does not change.

### Stacked units: the corner case that breaks a naive action map

One square, one distribution. But a city tile can hold any number of units, and outside a city two units may not share a square. If three workers on one tile each sample from the same distribution, they will often all walk out of the same door.

The winner's fix: draw **without replacement** until a no-op comes up, then everyone left stays home.

![Three workers on one city tile: first draw picks north at 0.5, the rest is rescaled and east is drawn at 0.6, then only no-op is left at 1.0, so the joint probability is 0.30 and no two workers leave to the same square](/imgs/blogs/kaggle-lux-ai-season-1-solutions-19.webp)

The training loss has to use the probability of that whole ordered draw, or the gradient is computed for a policy the agent did not play. Here is the rule as a toy, with a check of how often independent sampling would collide:

```python
# Illustrative toy: several workers on one city tile share one action distribution.
import numpy as np

rng = np.random.default_rng(3)
names = np.array(["no-op", "N", "E", "S", "W"])
p = np.array([0.20, 0.50, 0.30, 0.0, 0.0])      # S and W are masked as illegal

def draw(p, n_workers):
    """Sample without replacement until no-op; return the actions and joint log prob."""
    left, taken, logp = 1.0, [], 0.0
    q = p.copy()
    for _ in range(n_workers):
        a = rng.choice(len(q), p=q / q.sum())
        logp += np.log(q[a] / left)             # conditional probability of this draw
        taken.append(a)
        if a == 0:                              # no-op: everyone still here stays
            break
        left -= q[a]
        q[a] = 0.0
    return taken + [0] * (n_workers - len(taken)), logp

for _ in range(4):
    acts, lp = draw(p, 3)
    print([str(names[a]) for a in acts], f"joint p = {np.exp(lp):.3f}  log p = {lp:.3f}")

naive = rng.choice(5, size=(100_000, 3), p=p)    # each worker samples on its own
moves = [[a for a in row if a != 0] for row in naive]
clash = np.mean([len(m) != len(set(m)) for m in moves])
print(f"independent sampling: two workers pick the same exit in {clash:.0%} of turns")
```

```console
['no-op', 'no-op', 'no-op'] joint p = 0.200  log p = -1.609
['N', 'E', 'no-op'] joint p = 0.300  log p = -1.204
['no-op', 'no-op', 'no-op'] joint p = 0.200  log p = -1.609
['N', 'E', 'no-op'] joint p = 0.300  log p = -1.204
independent sampling: two workers pick the same exit in 72% of turns
```

The real version is `combine_policy_logits_to_log_probs` in [`monobeast.py`](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021/blob/main/lux_ai/torchbeast/monobeast.py): it gathers the chosen probabilities, divides each by one minus the cumulative sum of those already drawn, and sums the logs over the board.

**Assessment.** Small, exact and easy to miss. The clones solved the same problem outside the network, with collision rules at play time; the winner had to solve it inside, because RL needs correct log-probabilities. The idea transfers to any policy where several identical actors read one distribution. What it cannot do is give two stacked units different *intentions*, since they are indistinguishable to the network.

### Why one shared reward is enough here

nosound asked the obvious question in the comments: with hundreds of units and only a global value, how can any single unit learn anything? Isaiah's answer has two parts. Convolutions make decisions local, so the network can gradually correlate a kind of local action with a change in the global advantage. And when most units are confident, their log-probabilities sit near zero, so "the few workers with high entropy decisions will have a disproportionate effect on the loss." The gradient concentrates on the units that are still undecided.

He also admits he was "astounded that it works at all". There is no proof here, but there is independent evidence. A [NeurIPS 2022 workshop paper](https://arxiv.org/abs/2301.01609), co-authored by Lux organiser Stone Tao, trained a centralised pixel-to-pixel policy and a per-unit policy with carefully designed team rewards on the same game. The centralised one won **98 of 100** games. That is the closest thing we have to an ablation of the winner's central choice.

### The learning algorithm: IMPALA, two extra losses, and a teacher

Isaiah used FAIR's [torchbeast](https://github.com/facebookresearch/torchbeast) implementation of [IMPALA](https://arxiv.org/abs/1802.01561), an actor-learner setup with importance-weight corrections, so actors can keep generating games while the learner updates. To the standard loss he added two terms:

- **TD(λ)** for the value function, which blends multi-step returns so the final win or loss propagates back through 360 turns faster than one-step bootstrapping would. ([n-step returns and TD(λ)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) covers the mechanics.)
- **UPGO** (upgoing policy update, from [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z)), a policy term that learns only from stretches of the trajectory that did better than the value function expected.

The difference between the two is one `max`. This is the core of [`upgo.py`](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021/blob/main/lux_ai/torchbeast/core/upgo.py) (© 2021 Isaiah Pressman, MIT licence):

```python
target_values = [bootstrap_value]
for t in range(discounts.shape[0] - 1, -1, -1):
    target_values.append(
        rewards[t] + discounts[t] * torch.max(values_t_plus_1[t],
                                              (1 - lmb) * values_t_plus_1[t] + lmb * target_values[-1])
    )
target_values.reverse()
```

Line by line: start from the value at the end of the rollout and walk backwards. At each step the TD(λ) target would be the second argument, a mix of the next state's value and the return seen so far. `torch.max` replaces that mix with the plain value estimate whenever what followed turned out *worse* than expected. Good continuations flow back; bad ones are cut off at the step where they began.

A toy game with one blunder shows the effect (values made up, recursions as in the repo):

```python
# Same recursions as the repo's td_lambda.py and upgo.py, on a made-up 5-step game.
V = [0.10, 0.30, 0.60, 0.50, -0.40]     # value estimates; the blunder is step 3
rewards = [0, 0, 0, 0, -1]              # the game is lost at the end
g, lam = 0.999, 0.9

def targets(use_max):
    G, out = 0.0, []                    # value after the terminal step is 0
    for t in reversed(range(5)):
        v_next = V[t + 1] if t < 4 else 0.0
        mix = (1 - lam) * v_next + lam * G
        G = rewards[t] + g * (max(v_next, mix) if use_max else mix)
        out.append(G)
    return out[::-1]

td, up = targets(False), targets(True)
print("step  V      TD(0.9) adv   UPGO adv")
for t in range(5):
    print(f"{t}    {V[t]:+.2f}   {td[t]-V[t]:+.2f}         {up[t]-V[t]:+.2f}")
```

```console
step  V      TD(0.9) adv   UPGO adv
0    +0.10   -0.66         +0.47
1    +0.30   -0.95         +0.30
2    +0.60   -1.39         -0.10
3    +0.50   -1.44         -0.90
4    -0.40   -0.60         -0.60
```

With λ at 0.9, the plain return blames every move for the final loss, including the two good opening moves. UPGO keeps those positive and puts the blame on step 3, where the position fell apart. In a 360-turn game with hundreds of decisions per turn, not punishing good openings for a late fuel mistake is worth a lot.

**Assessment.** Isaiah named both as important when asked what mattered: "tuning the lambda parameter of the TD-lambda loss (I used 0.9) and adding UPGO loss were important as well". The saved submissions agree on λ: it climbed from 0.5 in September to 0.9 in October (table below). He did *not* think IMPALA itself was decisive and never tried anything else; to him it "mostly helped with efficient training parallelization".

### The teacher: the one component with a number on it

Both top teams converged on this piece independently. A **frozen teacher** network runs on every state, and a KL term pulls the current policy toward it. From `monobeast.py` (MIT licence, condensed):

```python
learner_policy_log_probs = F.log_softmax(learner_policy_logits, dim=-1)
teacher_policy = F.softmax(teacher_policy_logits, dim=-1)
kl_div = F.kl_div(
    learner_policy_log_probs,
    teacher_policy.detach(),
    reduction="none",
    log_target=False
).sum(dim=-1)
kl_div_masked = kl_div * actions_taken_mask.float()
return kl_div_masked.sum(dim=-1).sum(dim=-1).squeeze(dim=-2)
```

The first two lines turn both networks' logits into distributions. `kl_div` measures, per square, how much probability the learner has moved away from what the teacher would do; `detach` means only the learner is adjusted. The mask keeps squares where something acted, and the sums give one number per player per turn. It enters the total loss multiplied by a tiny cost, between 0.001 and 0.01.

Isaiah's explanation of that size: "It's small enough that it does not stop the policy from diverging from the teacher, but does help it train in a more stable manner." He says it "helped to stabilize behavior and prevent strategic cycles", two problems that plague pure self-play, where A beats B, B beats C, C beats A, and the agent forgets how to beat last week's self. (Why such loops exist: [Nash equilibria and game theory for MARL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl).)

When he first switched it on, "the model increased ~300 leaderboard points in a couple days". No other single change in the thread has a figure like that. He also tried having the teacher supervise the value as well as the policy, and "found that the policy teacher alone worked best"; the final config still carries the leftover, `teacher_baseline_cost: 0.0`.

**Assessment.** This is probably the largest single gain after the action map, with one caution: +300 is a before-and-after reading on a noisy ladder, not a controlled run. It is cheap (one extra forward pass, no gradient) and has a second use that mattered just as much. The teacher does not need to share the student's architecture, so whenever Isaiah changed the features or the network, he restarted from random weights with the old net as teacher, and the new one caught up "within 20-60 million steps". That turned every redesign from a restart into a detour. RLIAYN's alternative against cycling, a pool of past opponents, costs more games; Isaiah listed league play as something he would have liked to add on top.

### Reward shaping as scaffolding, then growing the network

A random network almost never wins, so pure win/loss gives it nothing to climb. The published configs spell out the full recipe, which is one phase longer than the writeup's summary.

![Staircase chart of network depth against training steps: 8 blocks with shaped reward to 20M, 8 blocks on win/loss to 30M, 16 blocks to 70M in two teacher phases, then 24 blocks repeating in 20M rounds with the newest net as teacher](/imgs/blogs/kaggle-lux-ai-season-1-solutions-16.webp)

| Phase | Net | Reward | Steps | Teacher KL cost | Learning rate | Entropy cost | λ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [1](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021/blob/main/conf/conv_phase1_shaped_reward.yaml) | 8 blocks | shaped | 20M | none | 1e-4 | 0.001 | 0.8 |
| [2](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021/blob/main/conf/conv_phase2_game_result.yaml) | same 8 blocks | win/loss | 10M | none in effect | 1e-4 | 0.001 | 0.8 |
| [3](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021/blob/main/conf/conv_phase3_small_teacher.yaml) | new, 16 blocks | win/loss | 20M | 0.01 | 5e-5 | 0.0002 | 0.8 |
| [4](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021/blob/main/conf/conv_phase4_small_teacher.yaml) | same 16 blocks | win/loss | 20M | 0.001 | 5e-5 | 0.0002 | 0.8 |
| [5+](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021/blob/main/conf/conv_phase5%2B_final_model.yaml) | new, 24 blocks | win/loss | 20M, repeated | 0.005 | 5e-5 | 0.0002 | 0.9 |

Three details are worth stealing.

**The switch is protected.** Phase 2 opens with 4,000 batches that train *only* the value function. The critic was fitted to shaped rewards and is wrong the moment the reward changes; letting it steer the policy straight away would, in Isaiah's words, risk "destroying the policy". (Phase 2 also lists a KL cost, but `use_teacher` is not set there and defaults to off, so the term is inactive.)

**The KL is loosened.** A new, larger net starts from random weights with a strong pull of 0.01 toward its teacher, which is close to cloning. Once it has caught up, the pull drops tenfold so that it can move past the teacher.

**The shaping was mild.** The weights in [`reward_spaces.py`](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021/blob/main/lux_ai/lux_gym/reward_spaces.py) give the result far more pull than any single event:

![Five bars of equal length showing that one win is worth 10 city tiles, 20 units, 100 research points or 2,000 fuel units in the winner's shaped reward](/imgs/blogs/kaggle-lux-ai-season-1-solutions-20.webp)

One win equals ten city tiles or twenty units, plus a drip of 0.005 per turn in phase 1. Losing a tile or unit costs what gaining it paid, so building something that dies at night nets zero. Burning fuel is exempt from the penalty; punishing it would teach the agent to hoard.

**Assessment, with an outside ablation.** Shaping is a ladder you kick away once you are up. Every shaped term encodes a human belief about what wins, and every belief is wrong somewhere. Toad Brigade published no ablation, but the workshop paper above ran one, with its own PPO agent, scoring each variant by win rate against Toad Brigade's published agent on 12×12 maps:

![Bar chart of win rate against Toad Brigade's agent by reward curriculum: win/loss only 0 percent, dense only about 50, dense then win/loss about 70, dense then scaled margin 85, all three phases above 90](/imgs/blogs/kaggle-lux-ai-season-1-solutions-21.webp)

| Reward schedule | Win rate vs Toad Brigade |
| --- | --- |
| Win/loss only | 0% |
| Dense only | about 50% |
| Dense, then win/loss (the winner's scheme) | about 70% |
| Dense, then signed square root of the city-tile margin | 85% |
| Dense, then margin, then win/loss | above 90% |

Read it as three facts. Starting sparse fails outright, which matches RLIAYN's bad first weeks. Staying dense, as RLIAYN did, stalls well short of the best. And a bridge phase that pays for the size of the win beats jumping straight to win/loss. That last one is an improvement on the winning recipe that the winner did not have. Note the budget too: that team used a V100 and 600 CPU cores. (The failure mode shaping invites is in [reward hacking and Goodhart's law](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law).)

### Budget, and how the agent evolved

"All training was done on my personal PC, an 8-core/16-thread dual-GPU system." The comments fill in the rest: 32 parallel games on 16 threads, inference on an RTX 2070 Super, learning on an RTX 3090 with a batch of 4 games (8 with both players' views). The final model saw roughly 200 million steps or 600,000 games, not counting what its teachers had seen.

The time estimate does not quite close. At his quoted 13 games a minute, 600,000 games would take 32 days, which ironbar pointed out; Isaiah replied that 14 to 20 days of uninterrupted training was closer and that the speed estimate was probably low.

Progress was measured offline: new agent against old, 100 games, and a win rate above 70% counted as a real improvement. The saved submissions show what kept changing:

| Submission | Checkpoint | Observation set | Learning rate | λ |
| --- | --- | --- | --- | --- |
| 7 Sep | 10.1M steps | v1 | 5e-5 | 0.5 |
| 17 Sep | 20.0M | v1 | 2e-5 | 0.5 |
| 2 Oct | 20.0M | v2 | 1.5e-5 | 0.85 |
| 8 Oct | 20.0M | v2 | 1e-5 | 0.9 |
| 10 Oct | 28.6M | v2 | 1e-5 | 0.9 |
| 9 Nov | 59.8M | v2 | 1e-5 | 0.9 |
| 24 Nov | 62.2M | v2 | 1e-5 | 0.9 |

Checkpoint counts are per run, not cumulative. Every one of these is already a 24-block, 128-channel net on win/loss with a KL cost of 0.001 (lower than the 0.005 in the published recipe). So the architecture was settled by early September, and the last three months went into a better observation set, longer credit horizons and patience. That matches what the runner-up saw as the main gap between the two teams: scale.

### What the agent learned, in order

![Four redrawn board sketches: early play harvesting wood beside forests, the August scorched-earth strategy stripping every resource, forest protection after the rules change, and the final agent surrounding resources and raiding the opponent's side](/imgs/blogs/kaggle-lux-ai-season-1-solutions-7.webp)

The agent grew like a human learning the game: cities by the forests; then scorched earth, stripping every resource, which won the August sprint prize; then, after the organisers added wood regrowth, protecting forests; finally surrounding resources, raiding the opponent and building big in the last cycles. None of it was written by hand.

LiamK, who wrote the team's rules agent, gave up on it after watching the RL agent hold "a perfect diagonal line of workers defending a forest" while other workers fed them wood to survive the night. Tigga, author of the best pure rules bot, replied that he could code that one situation, but it is "one example of hundreds". That exchange explains the final table better than any score does.

The rules change is a test in itself. RL retrained into the new optimum by simply continuing; a rules bot needs its author to notice the change and rewrite.

### Test-time tricks

Inference took 2 to 2.5 seconds of the 3-second budget, so the only test-time augmentation is one 180° rotation, averaged; the agent plays the most likely action. A few hand rules resolve conflicts: city tiles and units claim builds, research and target squares in order of model confidence, so two units never collide outside a city. Some submissions also forbade city tiles to idle after the first night until research was done; it helped climb past weaker opponents faster but made no visible difference against the top.

**Assessment.** These are polish. The network carries the agent, and the rules only settle ties between its own choices. The 20-million-parameter net leaves no time for search, and Isaiah never planned any, expecting little from it "in such a huge action space". 8th place shows what search could add to a much weaker policy.

### Why it beat the runner-up

Same core idea, same teacher trick, 146 points apart. RLIAYN's own comparison points at scale: 4 days of training against about 20, and 300,000 parameters against 20 million. I would add two differences from the code. The winner's city tiles learned together with the units, while RLIAYN bolted on a separate cloned model. And the winner dropped its shaped reward, where the outside ablation says that keeping it costs a lot.

**The weak spot** is documented by the team itself. In one loss to RLIAYN the agent misbudgeted city fuel, and from step 200 "it feels like the agent gives up", with most workers standing around. Pure win/loss gives no reason to play on in a lost position. Isaiah suggests keeping light shaping or training against a more diverse league.

## 5. Places 2 to 10, one by one

### 2nd: RL is all you need, the same idea at a fraction of the size

RLIAYN arrived at the same core design: one action map for all units, invalid actions masked, a KL term distilling earlier best models. No code was published, so everything here comes from their [unusually frank writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/rl-is-all-you-need-rliayn-s-approach-online-deep-r). Where they differ is instructive.

**A small network.** 17 residual blocks of 32 channels with 3×3 kernels, about 300,000 parameters, against roughly 20 million for the winner. It beat U-Nets and attention U-Nets in their tests; GELU gave a small boost over ReLU; batch normalisation was dropped. Deeper and wider always did better but became too slow for on-policy RL. They kept policy and value networks separate, because every attempt to share a trunk let "the gradients from the value loss completely destroy the policy."

That last point is a real contradiction with the winner, whose policy and value share one trunk without trouble. One possible reason, and this is my reading, not theirs: the winner's value lives in [-1, 1], while RLIAYN's critic had to predict a reward containing jumps of ±50, so its gradients were far larger.

**Features chosen by behaviour cloning.** RL takes days, so they picked their 37 features and the architecture on a fast cloning task, assuming what clones well also learns well ("We have no proof that this is correct but DeepMind did the same"). Normalising and clipping features gave "a real gap in performance". Explicit yes/no features such as *cargo is full* added about 2 points of cloning accuracy, because the network could not tell 99 wood from 100, and 100 is where building becomes legal.

**A narrow action space.** Six actions at first: stay, four moves, build. Transfer was later added as a *single* action whose target and resource are chosen by rule (most valuable fuel first, units on city tiles first). They say openly that this caps the best the agent can become; it paid for itself in compute.

**Counting only real decisions.** Like the winner, they sum log-probabilities over units to score the whole turn. Scoring each unit separately also worked but converged more slowly, they think because it over-weights turns with many units. They also drop every position with one legal action or fewer from the loss, so the gradient only sees choices the agent actually had.

**A dense reward, kept to the end.** The reward was the per-step change of a score: r(t) = score(s(t+1)) - score(s(t)). The score sums resources farmed, a "control" term (each square assigned to whichever player reaches it first, computed with a Voronoi-like search around obstacles), city tiles that would survive the rest of the game on current fuel, and ±50 for the result. Pure win/loss from random play, with no distillation, reached only about 1200 after several days of training.

![Toy 8x8 board split into squares each player reaches first, beside the score formula and the reward as its per-step change](/imgs/blogs/kaggle-lux-ai-season-1-solutions-9.webp)

The control term is the unusual one. Each square goes to whoever can get there first, counting cooldowns and treating enemy cities and units as walls; resources inside your region count toward your score, discounted by distance. The agent is paid for territory before it has mined anything in it.

A useful property of that design falls out of a toy (made-up weights and a made-up trajectory, **illustrative only**):

```python
# Illustrative toy of a "derivative of a score" reward (weights are made up).
a, b, c, d = 1.0, 0.5, 0.2, 1.0          # farming, control, surviving cities, win/loss

def score(s):
    return a*s["farmed"] + b*s["control"] + c*s["cities_alive"] + d*s["result"]

traj = [  # five snapshots of one toy game; result is +50 / -50 only at the end
    dict(farmed=0.00, control=0.50, cities_alive=1, result=0),
    dict(farmed=0.10, control=0.55, cities_alive=2, result=0),
    dict(farmed=0.25, control=0.60, cities_alive=4, result=0),
    dict(farmed=0.40, control=0.45, cities_alive=3, result=0),
    dict(farmed=0.55, control=0.40, cities_alive=6, result=+50),
]
r = [score(traj[t+1]) - score(traj[t]) for t in range(len(traj)-1)]
print("per-step rewards:", [round(x, 3) for x in r])
print(f"sum of rewards   = {sum(r):.3f}")
print(f"score(end)-score(start) = {score(traj[-1]) - score(traj[0]):.3f}")
```

```console
per-step rewards: [0.325, 0.575, -0.125, 50.725]
sum of rewards   = 51.500
score(end)-score(start) = 51.500
```

The sum telescopes: a game's return equals final score minus starting score, handed out in smaller, earlier pieces, which is why it helps credit assignment. The flip side is that farming and territory are rewarded for themselves, so the agent optimises a human's opinion of the game on top of the result. Their own example: sometimes the right move is to let the opponent farm more and over-extend, because its city will starve later. RLIAYN called Toad Brigade's shaped-then-sparse schedule "a really good idea" and wished they had switched to the sparse reward at the end.

**PPO on a slow engine, and an honest hindsight.** They wrote [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) from scratch for its asymptotic performance (AdamW, learning rate from 3e-3 down to 3e-5), on an RTX 2080 Ti and an i9-9900K. Pre-computing maps and optimising the mask halved the time spent in `step`, and the engine still took 80% of training. At 300 steps per second, they concluded, an off-policy method like IMPALA, or a vectorised GPU engine, would have served better: "even after 4 full days of training, we never reached any plateau." (The trade-off: [on-policy vs off-policy](/blog/machine-learning/reinforcement-learning/on-policy-vs-off-policy-a-practical-guide).) They also ruled out training-time augmentation for on-policy learning, so the 8 board symmetries were used only at test time.

**Opponents.** A fixed opponent got overfit; pure self-play cycled like rock-paper-scissors. The final protocol was Prioritized Fictitious Self-Play, fictitious self-play as in OpenAI's Dota 2 work plus prioritisation: play the whole checkpoint history, sampling more often the ones the current model struggles with. City tiles were a separate model cloned from the top 5 agents.

![Bars over eight past checkpoints: win rate against each falls from old to new, sampling probability rises in mirror image (illustrative numbers)](/imgs/blogs/kaggle-lux-ai-season-1-solutions-10.webp)

Old checkpoints stay in the pool, so forgetting how to beat them is punished; the hard ones come up most, so training time goes where the agent is weak. The writeup gives the rule, not the weighting function, so the figure's numbers are a stand-in.

**Assessment.** The most impressive result per parameter in the competition: a net over 60 times smaller than the winner's, trained for 4 days, beat every clone by more than 100 points. The value is in the control reward and the opponent pool, both of which transfer to any territory game. The weakness is the unfinished schedule. With distillation already in place, moving to win/loss for the last day was one config change away.

### 3rd: skyramp, no writeup

skyramp finished 3rd at 1828.5. No writeup appears in the organisers' recap, the community summary or the forum, and I found no public code, so its method is unknown and the scorecard says so.

### 4th: Team Durrett, one trunk, seven teachers

**What.** Behaviour cloning of the top 7 agents at once, built on Sazuma's public [imitation-learning notebook](https://www.kaggle.com/shoheiazuma/lux-ai-with-imitation-learning), the baseline nearly every clone in this competition started from. Mixing seven policies into one target would teach an average of styles that no single agent plays, so the CNN trunk is shared and each agent gets its own final fully connected head. At inference only the top agent's head runs.

![Seven replay stacks feed one shared trunk with seven heads, only the top agent's head used at inference; inset: an interpreter rule stops two workers taking one square](/imgs/blogs/kaggle-lux-ai-season-1-solutions-11.webp)

The [config file](https://github.com/takuwwwo/LuxAI/blob/main/config.py) adds a detail the writeup leaves out: the seven "agents" are seven *submissions* from only two teams, three by Toad Brigade and four by RL is all you need. So this clone learned from the two RL teams and nobody else.

**How the heads work.** The repo has no licence, so here is the mechanism as my own pseudocode, not their code:

```python
# Pseudocode for the multi-head clone (paraphrased from the public repo).
features = shared_trunk(board)                     # one 384-channel vector per square
all_heads = [head(features) for head in heads]     # 7 linear layers, one per submission
logits = all_heads[source_of_this_sample]          # training: only the teacher that played it
unit_logits, city_logits = logits[..., :10], logits[..., 10:]
loss = cross_entropy(unit_logits, unit_move, weight_of_stay=0.3) \
     + cross_entropy(city_logits, city_move)
# play time: always read heads[0], the top agent
```

Every replay trains the trunk, but a disagreement between two teachers lands in their separate last layers and never forces a compromise.

**Training.** The model is an 18-block residual net with 384 channels, FReLU, squeeze-excitation and one transformer encoder layer so that distant squares can talk. That is about 25 million parameters by my count, larger than the winner's, and every unit and city tile comes out of one forward pass (about 1.5 s a turn). AdamW for 100 epochs, learning rate cut tenfold at epochs 50 and 80, four-way rotation augmentation, "stay" down-weighted to 0.3. About a week per final model on a machine with two GTX 1080 Ti cards; more epochs kept helping, in self-play and on the leaderboard.

**The interpreter.** The raw network output played poorly, so a **network interpreter** of hand rules sits on top: no two workers enter the same non-city square; two workers inside a city cannot take the same step at once; and city tiles that may build a worker always do, in order of the network's score, because "do nothing" dominates the cloned city data. A tile that cannot build researches instead. Each rule was checked over thousands of self-play games. [Code](https://github.com/takuwwwo/LuxAI) and [dataset](https://www.kaggle.com/bomac1/luxai-replay-dataset) are public.

**Assessment.** Best of the published clones, by 31 points over ironbar, and no ablation separates the ingredients. The writeup credits model size and training time, seen in training error, validation error and self-play alike. The interpreter's city rule is telling: the network's own city policy was largely overruled, which is the same class imbalance the other clones fought. Separate heads are the simplest way to use many teachers and I would try them first, but they grow with the number of teachers. ironbar's input flag scales better.

### 5th: ironbar, a clone you can tell whom to copy

**What.** After a stalled rules agent, Guillermo Barbadillo trained a [conditioned U-Net](https://github.com/gabolsgabs/cunet) on every match of the 82 agents rated above 1700, about 16,000 games.

![The same board under two conditions: imitate the best agent and the worker moves north, imitate agent 40 and it builds a city](/imgs/blogs/kaggle-lux-ai-season-1-solutions-12.webp)

**How.** 28 map channels go into a 4-level U-Net with 512 filters at every level, about 24M parameters. A conditioning branch ([FiLM](https://arxiv.org/abs/1709.07871)) carries 12 global features (step, night, research, city difference and so on) plus a one-hot of *which agent to imitate*, sorted by rating. Four outputs: whether a unit or city acts, and which action, with losses masked to units that acted. Less than a day per model on one RTX 3090, horizontal-flip test-time augmentation.

What makes this entry special is the [14,000-word lab notebook](https://github.com/ironbar/luxai/blob/main/reports/04_Modeling.md) in the [repo](https://github.com/ironbar/luxai). It records nineteen iterations with their results, the failures included, and is the best ablation record for imitation learning in this competition.

![Line of twelve agent versions by local TrueSkill score, falling from 12.8 to 10.0 when trained on everyone, jumping to 18.6 on the best agent only, climbing to 27.0, then 28.8 with the agent id as input and 29.0 at the end](/imgs/blogs/kaggle-lux-ai-season-1-solutions-22.webp)

By his reading of the scale, a gap of 4.17 points means winning 76% of the time.

**Finding 1: whom you copy matters more than how much you copy.** Training on everyone without telling the network who was who made it *worse* (10.0 against 12.8). Training on the single best agent, starting from pretrained weights, was the first big jump. Adding the second to fifth best agents did not help: 61.5% win rate for the best-agent model against 43% to 48% for the mixtures, though the mixtures used a smaller network, so that comparison is not clean.

**Finding 2: pretraining is what makes a single teacher work.** The same small model on the same single agent won 63.8% of its games with pretrained weights and 41.1% from scratch.

**Finding 3: the agent id resolves the conflict between 1 and 2.** With the one-hot input, more teachers help again, up to a point:

| Training set (with agent id) | Unit "act or wait" error | Unit "which action" error |
| --- | --- | --- |
| Best agent only | 11.9% | 21.4% |
| Best 3 agents | 10.7% | 19.5% |
| Agents above 1800 | 10.7% | 18.9% |
| **Agents above 1700** | **10.3%** | **18.7%** |
| Agents above 1650 | 10.5% | 19.0% |
| Agents above 1600 | 11.0% | 19.7% |

In a separate test on three teachers, the id alone cut the second error from 21.0% to 19.8%; none of eleven variations of dropout, weight decay and model size had got below 20.5%. And it really does change behaviour: set to the best agent, one model beat a fixed older version of his in 92% of 333 games; set to the *worst* agent it had been trained on, the same weights won 37% of 126.

**Finding 4: collisions, then nothing.** Fixing unit collisions took his first clone from 112 wins in 123 games to 520 in 521 against a public rules bot. Later rules that merely prevented illegal orders changed nothing measurable (86.7% against 84.8% and 85.5%).

**What failed.** His attempt at policy gradients got worse even with the learning rate set to zero. The culprit was batch normalisation: its running averages shifted to the self-play data and alone dropped the win rate from 50% to about 30%. Freezing those layers fixed the drop but not the learning. This is a concrete case for why the winner used no normalisation at all and RLIAYN removed theirs. A 0.6 threshold on acting helped single models and vanished once he ensembled.

**Assessment.** The best-engineered clone, and the clearest view of the ceiling. Behind the 287-point gap to the winner sits a data problem: after all this, about one action in five still differed from the teacher's, and Toad Brigade's roughly 300 matches were too few to copy well. Conditioning on the author's identity is the most transferable trick outside the top two. Use it for any logged data produced by many people of mixed skill, then ask for the expert at inference.

### 6th: nosound, rotate the board instead of the output

**What.** An imitation-only U-Net that he had already [shared mid-competition](https://www.kaggle.com/competitions/lux-ai-2021/discussion/289540), after "multiple attempts at RL did not succeed".

![Four rotated copies of one board, each emitting only a NORTH logit, mapped back into north, west, south and east](/imgs/blogs/kaggle-lux-ai-season-1-solutions-13.webp)

**The rotation trick.** A model scoring four directions does the [same computation four times](https://www.kaggle.com/competitions/lux-ai-2021/discussion/290284) from different angles. So his outputs only "north" (move and transfer), and the board is rotated four times, batched into one forward pass, to get all four directions; the "stay" and "build" scores are averaged over the four copies. He estimates about +100 leaderboard points.

**Why it works.** A plain CNN has to learn separately that wood to the north attracts and that wood to the east attracts. Tying the four directions makes each move in the replays teach all four, and removes the chance of the agent preferring one compass point for no reason. The price is four passes per turn, which limits model size: his nets had 4.4 to 6.3 million parameters against ironbar's 24. The other clones got part of the benefit from rotating the training data, which encourages the symmetry without guaranteeing it.

**Data and fine-tuning.** He sampled at most four decisions per turn and thinned out "stay", because late turns can hold a hundred units and would otherwise drown the opening. His last training run mid-competition had 3,443 episodes at about 800 observations each, 1.5 hours per epoch. He pre-trained on 7 to 20 top submissions, then froze most of the network and fine-tuned the last three layers on Toad Brigade replays only. A learned city-tile model (often research, not build) and aggressive transfers also helped.

**What it bought.** 6th, plus the clearest account of why RL failed: with one global value function, each unit's advantage was "extremely noisy, in presence of dozens or hundreds of other units". His later advice is worth keeping: perfect the architecture by cloning first, simulate fast, get the value function right before touching the policy.

**Assessment.** The rotation idea is elegant and cheap to try, but fragile to implement. Several readers reported no gain, and he warned that getting the rotation order backwards teaches the model almost nothing. It is also a symmetry assumption, safe in Lux and wrong in any game with a preferred direction. The diagnosis of RL is interesting because the winner had the *same* global value function. What differed was the policy: PPO on per-unit advantages for him, one joint log-probability per turn for them.

### 7th: AKA Fanclub, no writeup

AKA Fanclub finished 7th at 1747.6 with no writeup or code found.

### 8th: A.Saito, search on top of a clone

**What.** The only top-10 team that searched at play time. Akio Saito spent the first month writing a C++ clone of the game engine, fast enough for Monte Carlo tree search and for generating self-play data.

![A search tree that widens with visits, beside ratings: policy alone 1530 to 1550, with value net and MCTS 1660 to 1700, final 1743.1](/imgs/blogs/kaggle-lux-ai-season-1-solutions-14.webp)

**How.** Joint actions for dozens of units cannot be enumerated, so the tree only explores a few sampled from a policy network (his "ProposalPolicy"), adding more as a node is visited more often: **progressive widening**. Both players pick by UCB1, so simultaneous moves are handled. Leaves are scored by a value network trained on self-play win rates, blended with rollouts late in the game, where the value net was "sometimes clearly worse". When the best action's value drops below 0.42, search buys 3 more seconds from the overage pool.

**Numbers from the [comment thread](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294603).** The policy net has only about 0.1 million parameters and takes 5.6 ms; the value net takes 0.9 ms. Four threads manage 250 to 300 searches a second, so a full turn is under 900 searches, reaching "about 2-3 steps at most".

| Configuration | Leaderboard score |
| --- | --- |
| Policy network alone | 1530 to 1550 |
| Plus value network and MCTS | 1660 to 1700 |
| Updated networks, final | 1743.1 |

Teaching the clone to stay put (the public notebook could not) was worth over 100 points on its own, as much as search.

**Assessment.** Search added 110 to 170 points to a network 200 times smaller than the winner's, by looking only two or three turns ahead. That is a fine return, but he is candid about the limits: the agent "depends mostly on the strength of the ProposalPolicy alone", and longer thinking wins more in self-play without clearly helping against others, because both sides share the same blind spots. He blames the remaining gap on details he left out, transfers in the engine and learned city tiles. The road not taken by anyone was this search on top of a strong RL policy. It is expensive because the big net leaves no time.

### 9th: vitoque, the network opens and the rules close

**What.** A rule engine and an imitation network in one agent. The [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/524509), posted in 2024, describes a "super engine" switching between them by turn number, distance from the enemy and resource density. The [published code](https://github.com/vitoque-git/Kaggle-luxai-Season1-Python-Framework) shows something simpler.

![Timeline of one game: the network moves every worker until the first of four triggers, then the rules take the whole army; below, the fuel threshold steps down from 7500 before turn 120 to 5000 at turn 280](/imgs/blogs/kaggle-lux-ai-season-1-solutions-18.webp)

**How the switch really works.** In the repo's default configuration the network moves *every* worker from turn 0. Control passes to the rule engine for the whole army, once and for good, at the first of these: resources run out; uranium has been researched and the expected fuel per remaining night turn clears a threshold (7,500 early, stepping down to 5,000 by turn 280); turn 320 with uranium researched; or turn 349 in any case. After that the rules still ask the network for a direction when a worker is looking for resources. The author's own comment beside the thresholds says an analytic way to set them is still needed.

**The two engines.** The rules score each unit's options over several passes, re-running units that clash, with A* paths and Dijkstra lookup tables. The network is smaller than advertised. The writeup describes 16 blocks of 128-channel 5×5 convolutions and "3 million parameters", but such a net would have at least 6.5 million weights. The model file shipped in the repo is a 12-layer, 36-filter net with about 150,000, run once *per unit* and not once per board. The file name matches submissions logged in the author's spreadsheet from the last days of the contest, so I take the shipped file as the real one. The training code is in a [second repo](https://github.com/vitoque-git/Kaggle-luxai-Season1-Machine-Learning-Framework).

**Backtesting, with the data to check it.** He backtested every engine combination and released the five most promising each day, and credits his rank to local win rate predicting leaderboard score. His spreadsheet is public, so I recomputed it.

![Scatter of 156 agent versions: backtest win rate against leaderboard score has correlation 0.91 overall, but inside the 85 to 90 percent band 52 versions show correlation of minus 0.07 with scores from 1431 to 1578](/imgs/blogs/kaggle-lux-ai-season-1-solutions-23.webp)

Across 156 versions the correlation is 0.91, which supports him. Inside the crowded band from 85% to 90%, 52 versions show no relation at all (-0.07), while their scores spread over nearly 150 points. The backtest finds big improvements and is blind to small ones. The likely reasons are a ladder that is itself noisy and a sparring partner that has become too easy.

**Assessment.** 9th with a tiny network and the best result for any agent with rules in it. The division of labour is sound: cloning is strong in the opening and middle, where replays are plentiful, and arithmetic is strong at the end, where keeping cities alive to turn 360 is a fuel budget a program can compute exactly. That is also the phase where the winner's agent sometimes failed. The switch is specific to Lux, and the lesson about saturated benchmarks is not.

### 10th: Concrete Wasteland, no writeup

Concrete Wasteland finished 10th at 1689.7 with no writeup or code found.

### Side by side: what each approach cost

| Team | Parameters | Hardware | Data | Training time |
| --- | --- | --- | --- | --- |
| Toad Brigade (1st) | about 20M | RTX 3090 + RTX 2070 Super, 16 threads | about 200M steps, 600,000 self-play games | 14 to 20 days, final model |
| RLIAYN (2nd) | about 0.3M | RTX 2080 Ti, i9-9900K | 300 steps/s, about 100M in 4 days (my arithmetic) | 4 days |
| Team Durrett (4th) | about 25M (my count) | 2 × GTX 1080 Ti | replays of 7 submissions | about 1 week |
| ironbar (5th) | about 24M | RTX 3090 | about 16,000 replays of 82 agents | under 1 day |
| nosound (6th) | 4.4M to 6.3M | RTX 2080 | 7 to 20 submissions, 3,443 episodes in one run | about a day |
| A.Saito (8th) | about 0.1M policy | not stated | replays plus self-play | not stated |
| vitoque (9th) | about 0.15M (from the model file) | not stated | top-team replays | not stated |

Size does not order this table. The two largest clones lost to a net of 300,000 parameters that was free to find its own moves. What separates the top two from the rest is where the training signal came from.

## 6. Every other writeup, briefly

Nine teams below 10th published; grouped by approach.

**Better clones.** Shihao Shao ([11th](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296306)) added a center action, SE blocks, about 2,300 episodes and 2nd-place replays to Sazuma's notebook. He argues that unit-level policies clone better while map-level ones suit RL; the reasoning is that a per-unit pass spends the whole network on one decision. His own result supports it, but no controlled test was published.

Yuri Barbashov ([12th](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296406)) got gold in under three weeks on a GTX 1060, and left the tidiest budget list in the forum. His base U-Net scored 1350, and each of five changes added about 60 points: a city model, 1,100 episodes from three submissions instead of 300 from one, flip-rotate augmentation, sampling moves when the model is less than 60% sure, and 128 channels. Focal loss and extra features did not help. For a small team this is the list to copy.

kuto ([34th](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294003), with [slides](https://speakerdeck.com/kuto5046/lux-ai-34th-place-solution)) cloned about 1,000 winning Toad Brigade games with nosound's U-Net, recovering the unlogged "stay" actions. He spent more than half the competition on PPO from that clone, where a tight clip range and KL target slowed the forgetting but never produced a gain. Kirderf ([43rd](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294070)) trained 54 silver agents, the best on Team Durrett replays, so a clone of a clone. Bach Ngo ([46th](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294015)) ensembled three public clones, picking the highest softmax probability instead of a vote. The 20th-place thread ([294098](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294098)) was deleted.

**Clones with rules on top.** Candidate Master ([16th](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293835), [code](https://github.com/tonghuikang/lux-ai-2021)) put build ordering, night evacuation and transfer rules on a clone, and reports close to a 90% win rate over the clone alone. The post also explains why Sazuma's baseline was so easy to improve: it never learned "stay", so its units were hyperactive, and it could not see beyond 15 squares. IL is all you need ([25th, part 1](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293836), [part 2](https://www.kaggle.com/competitions/lux-ai-2021/discussion/295242)) added distance and flood-fill features, a priority queue for unit production and one-step defence solved as bipartite matching. Its rules won 75% against the bare clone, 60% to 65% on small maps and 80% to 95% on big ones. Rules help most where there is more to coordinate.

**Pure rules.** Tigga ([15th](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293953)) built cities around tree clusters, fed them by cart and chain transfers, then concluded "Rules were the wrong choice". The bot ran to 20,000 to 25,000 lines. Even the first move resisted: over 30,000 self-play games, his rule for placing the first unit won only about 53% of the time against the alternative.

## 7. What did not work

- **Rules, for the winners.** Toad Brigade's own rules agent lost to its RL agent within a month; Tigga's 15th is the ceiling rules alone reached. The game punishes any single wrong case, and there are hundreds of cases.
- **Pure win/loss from random play.** RLIAYN topped out around 1200, and the workshop paper measured a 0% win rate for it. Random play never produces the cities that win, so there is nothing to reinforce. This is about the starting point, not the reward: the same signal took the winner to the top once the agent could already play.
- **A shared trunk, a fixed opponent and plain self-play**, for RLIAYN. The last two are general problems, and both have the same cure, some memory of past policies. The first is not general, since the winner shared a trunk successfully.
- **RL for the clone teams.** Durrett, ironbar, nosound, kuto and Kirderf all tried it and shipped clones instead. Those who gave a cause gave different ones: noisy per-unit advantages (nosound), batch-norm drift (ironbar), forgetting the clone within the first updates (kuto). The winner's design answers all three, with a joint log-probability, no normalisation and a KL leash to a teacher.
- **Playing on when behind.** The winner's agent stops trying in lost positions, a side effect of a reward that only counts the result.
- **Trusting self-play results.** Tigga, Saito and vitoque each found that beating yourself predicts little beyond a point. Tigga adds that a "clear winner" after 100 games was often no longer clear after 200. The winner's bar of 70% over 100 games survives that; 55% would not.

## 8. Lessons, and what to do in the next game like this

1. **Make the whole army one image-in, image-out policy.** Six of the seven published top-10 agents did, RL or clone; for RL it is what made one reward enough, and an independent test gave it 98 wins in 100 against a per-unit policy.
2. **Anchor self-play with a KL to a teacher or past best.** Both RL teams did it, against cycling and forgetting. The winner put about 300 points on it, and it lets you redesign the network without starting over.
3. **Shape the reward to get started, then take it away, in steps.** Retrain the value function before letting it steer again, and consider a bridge phase that pays for the margin. The runner-up kept shaping and named that as a regret.
4. **When the simulator is slow, choose the learner for sample efficiency.** RLIAYN's hindsight: IMPALA or a GPU-vectorised engine, not PPO on a CPU engine.
5. **Imitation caps out below what it imitates.** The 4th to 6th clones sit 256 to 326 points behind the agent most of them copied. Rotation and search were each worth about 100 points to their authors, still short of a 250-point gap. If you do clone, tell the network whose move it is.
6. **Compute is not the moat, but time is.** The winner trained on one home PC with two GPUs, for weeks. An early start was worth more than hardware.
7. **Refresh your benchmark when everything scores 85%.** Past that point it cannot rank your versions.

**If you enter a competition like this:** check whether every unit's action can be a channel on a board-shaped output; pad to one shape and mask; encode the clocks as features; start shaped and small, then switch to win/loss and distil upward; and measure the engine's steps per second in week one, because that number picks your algorithm.

The design outlived the contest. The first deep RL agent to win the IEEE microRTS competition, [RAISocketAI](https://arxiv.org/abs/2402.08112) in 2023, describes Toad Brigade's agent as having "many similarities" with the main microRTS training framework: a per-square action grid, reward shaping and an actor-critic learner.

LiamK and IsaiahP had just finished 2nd in Hungry Geese with behaviour cloning plus MCTS; here they won with pure RL. *Kore 2022* and *Lux AI Season 2* swing the light back to rules for a while, so this is a first proof, not the end of the argument. Background for the bigger picture: [RL for game playing, from Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago).

## References

Ranks and scores come from the final private leaderboard, read through Kaggle's API.

**Competition**

- [Overview](https://www.kaggle.com/competitions/lux-ai-2021)
- [Organiser recap](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296519)
- [Community summary of top solutions](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294459)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Toad Brigade | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc) · [thread](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294993) | [repo](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021) | none found |
| 2nd | RL is all you need | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/rl-is-all-you-need-rliayn-s-approach-online-deep-r) | none found | none found |
| 3rd | skyramp | no writeup | none found | none found |
| 4th | Team Durrett | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/team-durrett-4th-solution-team-durrett-il-from-mul) | [repo](https://github.com/takuwwwo/LuxAI) · [replays](https://www.kaggle.com/bomac1/luxai-replay-dataset) | none found |
| 5th | ironbar | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293911) | [repo](https://github.com/ironbar/luxai) | [lab notebook](https://github.com/ironbar/luxai/blob/main/reports/04_Modeling.md) |
| 6th | nosound | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293776) · [U-Net](https://www.kaggle.com/competitions/lux-ai-2021/discussion/289540) · [rotation](https://www.kaggle.com/competitions/lux-ai-2021/discussion/290284) | not published | none found |
| 7th | AKA Fanclub | no writeup | none found | none found |
| 8th | A.Saito | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294603) | none found | none found |
| 9th | vitoque | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/524509) | [agent](https://github.com/vitoque-git/Kaggle-luxai-Season1-Python-Framework) · [training](https://github.com/vitoque-git/Kaggle-luxai-Season1-Machine-Learning-Framework) | none found |
| 10th | Concrete Wasteland | no writeup | none found | none found |
| 11th | Shihao Shao | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296306) | none linked | none linked |
| 12th | Yuri Barbashov | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296406) | none linked | none linked |
| 15th | Tigga | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293953) | none linked | none linked |
| 16th | Candidate Master | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293835) | [repo](https://github.com/tonghuikang/lux-ai-2021) | none linked |
| 20th | Love Deluxe | [deleted thread](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294098) | none linked | none linked |
| 25th | IL is all you need | [part 1](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293836) · [part 2](https://www.kaggle.com/competitions/lux-ai-2021/discussion/295242) | none linked | none linked |
| 34th | kuto | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294003) | none linked | [slides](https://speakerdeck.com/kuto5046/lux-ai-34th-place-solution) |
| 43rd | Kirderf | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294070) | none linked | none linked |
| 46th | Bach Ngo | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294015) | none linked | none linked |

**Code and earlier work**

- [Toad Brigade, training loop](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021/blob/main/lux_ai/torchbeast/monobeast.py)
- [Toad Brigade, UPGO](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021/blob/main/lux_ai/torchbeast/core/upgo.py)
- [Toad Brigade, reward weights](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021/blob/main/lux_ai/lux_gym/reward_spaces.py)
- [Toad Brigade, past submissions](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021/tree/main/internal_testing/hall_of_fame)
- [Toad Brigade, phase 1 config](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021/blob/main/conf/conv_phase1_shaped_reward.yaml)
- [Toad Brigade, phase 2 config](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021/blob/main/conf/conv_phase2_game_result.yaml)
- [Toad Brigade, phase 3 config](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021/blob/main/conf/conv_phase3_small_teacher.yaml)
- [Toad Brigade, phase 4 config](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021/blob/main/conf/conv_phase4_small_teacher.yaml)
- [Toad Brigade, phase 5+ config](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021/blob/main/conf/conv_phase5%2B_final_model.yaml)
- [Team Durrett, config](https://github.com/takuwwwo/LuxAI/blob/main/config.py)
- [Sazuma's imitation-learning notebook](https://www.kaggle.com/shoheiazuma/lux-ai-with-imitation-learning)
- [Conditioned U-Net](https://github.com/gabolsgabs/cunet)
- [torchbeast](https://github.com/facebookresearch/torchbeast)

**Papers**

- [Emergent collective intelligence in Lux (Chen et al., 2022)](https://arxiv.org/abs/2301.01609)
- [A competition winning deep RL agent in microRTS (Goodfriend, 2024)](https://arxiv.org/abs/2402.08112)
- [IMPALA (Espeholt et al., 2018)](https://arxiv.org/abs/1802.01561)
- [AlphaStar, for UPGO and PFSP (Vinyals et al., 2019)](https://www.nature.com/articles/s41586-019-1724-z)
- [FiLM (Perez et al., 2018)](https://arxiv.org/abs/1709.07871)

**Related posts on this blog**

- [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work)
- [Halite IV](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions)
- [ConnectX](/blog/machine-learning/learn-from-kaggle/kaggle-connectx-solutions)
- [Santa 2020](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2020-candy-cane-solutions)
- [Google Research Football](/blog/machine-learning/learn-from-kaggle/kaggle-google-research-football-solutions)
- [The credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem)
- [Multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals)
- [n-step returns and TD(λ)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda)
- [Nash equilibria and game theory for MARL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl)
- [Reward hacking and Goodhart's law](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law)
- [Proximal policy optimization](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo)
- [On-policy vs off-policy](/blog/machine-learning/reinforcement-learning/on-policy-vs-off-policy-a-practical-guide)
- [RL for game playing, Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago)
