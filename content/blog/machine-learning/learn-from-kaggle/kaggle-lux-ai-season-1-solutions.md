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
readTime: 23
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

Lux had 1,178 teams, 1,449 competitors and 22,331 submissions, with a USD 10,000 main prize pool (1st 4,000, 2nd 2,500, 3rd 1,500, 4th and 5th 1,000 each) plus monthly sprint prizes. The final private leaderboard:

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
| 9 | vitoque | 1698.5 | Hybrid | Rule engine and imitation network, switched per unit | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/524509), [code](https://github.com/vitoque-git/Kaggle-luxai-Season1-Python-Framework) |
| 10 | Concrete Wasteland | 1689.7 | unknown | No writeup found | no writeup |

Seven of the top ten published a writeup. Counting every rank, I found **16 team writeups (17 forum threads, one team split theirs in two), all covered below**: the top ten in their own subsections, the rest one sentence each in section 6. The 20th-place thread has since been deleted by its author and survives only as comments.

![Horizontal bar chart of the final ratings: two RL self-play bars on top, skyramp with no writeup, three imitation bars, and the hybrid in 8th, with a bracket showing the 287-point gap from 1st to 5th](/imgs/blogs/kaggle-lux-ai-season-1-solutions-4.webp)

The two RL agents sit alone at the top, 146 points apart. Places 3 to 8 are packed into 85 points, and the three readable entries among places 4 to 6 are all clones. The 5th-place author put his gap to the winner at about 300 points; the leaderboard says 2078.7 minus 1791.8, or 287. The best pure rules agent, Tigga's, finished 15th; his thread, written before the final games settled, is titled "12th (ish)". The best agent with rules in it at all is vitoque's 9th-place hybrid.

![Technique matrix of the top-10 teams: the board-sized action map is filled for all seven with writeups; RL, teacher KL and shaped reward only for the top two](/imgs/blogs/kaggle-lux-ai-season-1-solutions-8.webp)

Read the matrix by rows. One row is full: every team that published, RL or clone, emits all units' actions from **one forward pass** over a board-shaped output. Two rows belong only to the RL pair, the teacher KL and the shaped reward. The middle of the table is the clones' toolkit: imitate many agents, specialise to the best one, fix its mistakes with hand rules. Search and a home-built engine appear exactly once.

## 4. The winning solution, explained

Toad Brigade split the work three ways: Liam on rules, Isaiah on RL, Rob on analysing games. In Isaiah's words, "within the first month the RL approach began to beat the rules-based one, and seemed to be improving monotonically without any signs of plateauing, so the rules-based agent was abandoned from the August sprint onwards." Trained overnight on most nights, the agent improved almost continuously until the last few weeks.

### The network: a board in, four maps out

![Tensor diagram of the winner's network: a 12x12 board zero-padded inside a 32x32 frame, embedded to 128x32x32, passed through 24 squeeze-excitation residual blocks with 5x5 convolutions and no normalisation, then split into worker, cart and city logit maps plus a scalar value](/imgs/blogs/kaggle-lux-ai-season-1-solutions-5.webp)

Read the figure left to right.

**Padding with a mask.** Maps come in four sizes (12, 16, 24, 32). Every board is zero-padded to 32×32, and the outputs are masked after *every* convolution so information cannot leak in from the fake edges. One fixed tensor shape, no leakage.

**Embeddings for discrete features.** Each discrete feature (allied, enemy or no worker on this square; cargo full; coal researched) gets its own learned 32-dimensional embedding; continuous ones (cooldown, cargo, wood, research points broadcast to every square) are normalised. Both go through 1×1 convolutions to a 128×32×32 tensor.

**Two clocks as features.** "Turn mod 40" is a 40-way discrete feature, so every position inside the day and night cycle gets its own embedding, exactly what a worker needs to know when to head home before dark. "Game phase" is turn // 40, a 9-way feature. Of that one he writes: "once I added this, the network quickly developed dramatically different behaviors during the beginning, middle, and end game, and I think this feature was a crucial part of its success." Board size is a 4-way feature for the same reason.

**The body.** A fully convolutional ResNet with squeeze-excitation: 24 residual blocks of 128-channel 5×5 convolutions, no normalisation layers at all, about 20 million parameters.

**The heads.** Three actor maps (32×32×19 for workers, 32×32×17 for carts, 32×32×4 for city tiles) plus a critic that outputs one value in [-1, 1]. Illegal actions get a logit of minus infinity; no-op is always legal, so masking removes no real option but spares the network from learning movement rules by trial and error.

Here is the core of that interface as a toy. It is **illustrative, not the team's code** (the real code is in [their repo](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021)):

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

### The learning algorithm: IMPALA, two extra losses, and a teacher

Isaiah used FAIR's torchbeast implementation of IMPALA, an off-policy actor-learner setup with importance-weight corrections, so actors can keep generating games while the learner updates. To the standard loss he added two terms:

- **TD(λ)** for the value function, which blends multi-step returns so the final win or loss propagates back through 360 turns faster than one-step bootstrapping would. ([n-step returns and TD(λ)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) covers the mechanics.)
- **UPGO** (upgoing policy update, from AlphaStar), a policy term that learns only from stretches of the trajectory that did better than the value function expected.

Then the piece both top teams converged on independently: a **frozen teacher** runs inference on every state, and a KL term pulls the current policy toward it. Isaiah says this "helped to stabilize behavior and prevent strategic cycles", two problems that plague pure self-play, where A beats B, B beats C, C beats A, and the agent forgets how to beat last week's self. (Why such loops exist: [Nash equilibria and game theory for MARL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl).)

### Reward shaping as scaffolding, then growing the network

![Chart of the weight on hand-made shaped reward over training: Toad Brigade's line sits at 1 until 20M steps then drops to 0 while the network grows from 8 to 16 to 24 blocks with KL to the previous teacher; RL is all you need's line stays at 1 throughout](/imgs/blogs/kaggle-lux-ai-season-1-solutions-6.webp)

A random network almost never wins, so pure win/loss gives it nothing to climb. For the first 20 million steps the reward was shaped (building and losing cities and units, research, fuelling cities, plus the result), training an 8-block network. Then shaping was dropped: a 16-block network trained on +1 / -1 alone with the 8-block net as KL teacher, then a 24-block network taught by the 16-block one.

Shaping is a ladder you kick away once you are up. Every shaped term encodes a human belief about what wins, and every belief is wrong somewhere. Once the agent wins sometimes, the true reward is informative enough, and the teacher KL keeps the bigger student stable. (The failure mode shaping invites is in [reward hacking and Goodhart's law](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law).)

Hardware: "All training was done on my personal PC, an 8-core/16-thread dual-GPU system." No cluster.

### What the agent learned, in order

![Four redrawn board sketches: early play harvesting wood beside forests, the August scorched-earth strategy stripping every resource, forest protection after the rules change, and the final agent surrounding resources and raiding the opponent's side](/imgs/blogs/kaggle-lux-ai-season-1-solutions-7.webp)

The agent grew like a human learning the game: cities by the forests; then scorched earth, stripping every resource, which won the August sprint prize; then, after the organisers added wood regrowth, protecting forests; finally surrounding resources, raiding the opponent and building big in the last cycles. None of it was written by hand.

### Test-time tricks

Inference took 2 to 2.5 seconds of the 3-second budget, so the only test-time augmentation is one 180° rotation, averaged; the agent plays the most likely action. A few hand rules resolve conflicts: city tiles and units claim builds, research and target squares in order of model confidence, so two units never collide outside a city.

## 5. Places 2 to 10, one by one

### 2nd: RL is all you need, the same idea at a fraction of the size

RLIAYN arrived at the same core design: one action map for all units, invalid actions masked, a KL term distilling earlier best models. Where they differ is instructive.

**A small network.** 17 residual blocks of 32 channels with 3×3 kernels, about 300,000 parameters, against roughly 20 million for the winner. Deeper and wider always did better but became too slow for on-policy RL. They kept policy and value networks separate, because every attempt to share a trunk let "the gradients from the value loss completely destroy the policy."

**Features chosen by behaviour cloning.** RL takes days, so they picked their 37 features and the architecture on a fast cloning task, assuming what clones well also learns well. Normalising and clipping features gave "a real gap in performance".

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

The sum telescopes: a game's return equals final score minus starting score, handed out in smaller, earlier pieces, which is why it helps credit assignment. The flip side is that farming and territory are rewarded for themselves, so the agent optimises a human's opinion of the game on top of the result. RLIAYN called Toad Brigade's shaped-then-sparse schedule "a really good idea" and wished they had switched to the sparse reward at the end.

**PPO on a slow engine, and an honest hindsight.** They wrote [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) from scratch for its asymptotic performance, then concluded that at 300 steps per second an off-policy method like IMPALA, or a vectorised GPU engine, would have served better: "even after 4 full days of training, we never reached any plateau." (The trade-off: [on-policy vs off-policy](/blog/machine-learning/reinforcement-learning/on-policy-vs-off-policy-a-practical-guide).) On-policy also ruled out training-time augmentation, so the 8 board symmetries were used only at test time.

**Opponents.** A fixed opponent got overfit; pure self-play cycled like rock-paper-scissors. The final protocol was Prioritized Fictitious Self-Play, fictitious self-play as in OpenAI's Dota 2 work plus prioritisation: play the whole checkpoint history, sampling more often the ones the current model struggles with. City tiles were a separate model cloned from the top 5 agents.

![Bars over eight past checkpoints: win rate against each falls from old to new, sampling probability rises in mirror image (illustrative numbers)](/imgs/blogs/kaggle-lux-ai-season-1-solutions-10.webp)

Old checkpoints stay in the pool, so forgetting how to beat them is punished; the hard ones come up most, so training time goes where the agent is weak. The writeup gives the rule, not the weighting function, so the figure's numbers are a stand-in.

### 3rd: skyramp, no writeup

skyramp finished 3rd at 1828.5. No writeup appears in the organisers' recap, the community summary or the forum, so its method is unknown and the scorecard says so.

### 4th: Team Durrett, one trunk, seven teachers

**What.** Behaviour cloning of the top 7 agents at once, built on Sazuma's public [imitation-learning notebook](https://www.kaggle.com/shoheiazuma/lux-ai-with-imitation-learning), the baseline nearly every clone in this competition started from. Mixing seven players' moves into one target would teach an average of styles that no single agent plays, so the CNN trunk is shared and each agent gets its own final fully connected head. At inference only the top agent's head runs.

![Seven replay stacks feed one shared trunk with seven heads, only the top agent's head used at inference; inset: an interpreter rule stops two workers taking one square](/imgs/blogs/kaggle-lux-ai-season-1-solutions-11.webp)

**How.** 384 channels with FReLU, squeeze-excitation and a transformer encoder added to the notebook's network, every unit and city tile in one forward pass (about 1.5 s a turn). AdamW for 100 epochs, four-way rotation augmentation, a cross-entropy that down-weights "stay". About a week per final model; more epochs kept helping.

**Why it fit, and what it bought.** The raw network output played poorly, so a **network interpreter** of hand rules sits on top: no two workers enter the same non-city square, workers inside a city cannot pile onto it, and city tiles build workers in logit order because "do nothing" dominates the cloned city data. Each rule was checked over thousands of self-play games. [Code](https://github.com/takuwwwo/LuxAI) and [dataset](https://www.kaggle.com/bomac1/luxai-replay-dataset) are public.

### 5th: ironbar, a clone you can tell whom to copy

**What.** After a stalled rules agent, Guillermo Barbadillo trained a [conditioned U-Net](https://github.com/gabolsgabs/cunet) on every match of the 82 agents rated above 1700, about 16,000 games.

![The same board under two conditions: imitate the best agent and the worker moves north, imitate agent 40 and it builds a city](/imgs/blogs/kaggle-lux-ai-season-1-solutions-12.webp)

**How.** 28 map channels go into a 4-level U-Net with 512 filters at every level, about 24M parameters. A conditioning branch (FiLM) carries 12 global features (step, night, research, city difference and so on) plus a one-hot of *which agent to imitate*, sorted by rating. Four outputs: whether a unit or city acts, and which action, with losses masked to units that acted. Less than a day per model on one RTX 3090, horizontal-flip test-time augmentation.

**What it bought.** The agent id was his last idea, and his local TrueSkill table shows the multi-agent models on top. Telling the network whose move it is lets it learn shared representations from all 82 players without averaging their styles, and at play time the one-hot is set to the best agent. Behind the 287-point gap to the winner sits a data problem: Toad Brigade's roughly 300 matches were too few to copy well. [Code and notes](https://github.com/ironbar/luxai).

### 6th: nosound, rotate the board instead of the output

**What.** An imitation-only U-Net that he had already [shared mid-competition](https://www.kaggle.com/competitions/lux-ai-2021/discussion/289540), after "multiple attempts at RL did not succeed".

![Four rotated copies of one board, each emitting only a NORTH logit, mapped back into north, west, south and east](/imgs/blogs/kaggle-lux-ai-season-1-solutions-13.webp)

**How.** Two tricks. First, [rotation](https://www.kaggle.com/competitions/lux-ai-2021/discussion/290284): a model scoring four directions does the same computation four times from different angles, so his outputs only "north" (move and transfer), and the board is rotated four times, batched into one forward pass, to get all four directions. He estimates about +100 leaderboard points. Second, pre-train on 7 to 20 top submissions, then freeze most of the network and fine-tune the last three layers on Toad Brigade replays only. A learned city-tile model (often research, not build) and aggressive transfers also helped.

**What it bought.** 6th, plus the clearest account of why RL failed: with one global value function, each unit's advantage was "extremely noisy, in presence of dozens or hundreds of other units".

### 7th: AKA Fanclub, no writeup

AKA Fanclub finished 7th at 1747.6 with no writeup found.

### 8th: A.Saito, search on top of a clone

**What.** The only top-10 team that searched at play time. Akio Saito spent the first month writing a C++ clone of the game engine, fast enough for Monte Carlo tree search and for generating self-play data.

![A search tree that widens with visits, beside ratings: policy alone 1530 to 1550, with value net and MCTS 1660 to 1700, final 1743.1](/imgs/blogs/kaggle-lux-ai-season-1-solutions-14.webp)

**How.** Joint actions for dozens of units cannot be enumerated, so the tree only explores a few sampled from a policy network (his "ProposalPolicy"), adding more as a node is visited more often: **progressive widening**. Both players pick by UCB1, so simultaneous moves are handled. Leaves are scored by a value network trained on self-play win rates, blended with rollouts late in the game. When the best action's value drops below 0.42, search buys 3 more seconds from the overage pool.

**What it bought.** Policy network alone: 1530 to 1550. Add value network and MCTS: 1660 to 1700. Final: 1743.1. He blames the remaining gap on details he left out, transfers in the engine and learned city tiles.

### 9th: vitoque, rules and a network taking turns

**What.** A rule engine and an imitation network, with a "super engine" choosing per unit which one decides, by turn number, distance from the enemy and density of resources nearby. The [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/524509), posted in 2024, links the [code](https://github.com/vitoque-git/Kaggle-luxai-Season1-Python-Framework).

![Eight units outlined by which engine moves them, rules or network, switched by turn, enemy distance and resource density (illustrative)](/imgs/blogs/kaggle-lux-ai-season-1-solutions-15.webp)

**How.** The rules score each unit's options over several passes, re-running units that clash, with A* paths and Dijkstra lookup tables. The network is a 16-block squeeze-excitation ResNet of 128-channel 5×5 convolutions, about 3M parameters. Every engine combination was backtested and the five most promising released daily.

**What it bought.** 9th, the best agent with rules inside; he credits backtest win rate predicting leaderboard score.

### 10th: Concrete Wasteland, no writeup

Concrete Wasteland finished 10th at 1689.7 with no writeup found.

## 6. Every other writeup, one line each

Nine teams below 10th published; grouped by approach.

**Better clones.** Shihao Shao ([11th](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296306)) added a center action, SE blocks, more data and 2nd-place replays to Sazuma's notebook, and argues unit-level policies clone better while map-level ones suit RL. Yuri Barbashov ([12th](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296406)) got gold in under three weeks on a GTX 1060: a U-Net on 1,100 episodes from three top submissions, plus flip-rotate augmentation and early, mid and endgame models. kuto ([34th](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294003)) cloned about 1,000 winning Toad Brigade games with a U-Net, recovering the unlogged "stay" actions. Kirderf ([43rd](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294070)) trained 54 silver agents, the best on Team Durrett replays. Bach Ngo ([46th](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294015)) ensembled three public clones, picking the highest softmax probability instead of a vote. The 20th-place thread ([294098](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294098)) was deleted.

**Clones with rules on top.** Candidate Master ([16th](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293835)) put build ordering, night evacuation and transfer rules on a clone, after showing the baseline never learned "stay". IL is all you need ([25th, part 1](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293836), [part 2](https://www.kaggle.com/competitions/lux-ai-2021/discussion/295242)) added distance and flood-fill features, a priority queue for unit production and one-step defence solved as bipartite matching.

**Pure rules.** Tigga ([15th](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293953)) built cities around tree clusters, fed them by cart and chain transfers, then concluded "rules were the wrong choice".

## 7. What did not work

- **Rules, for the winners.** Toad Brigade's own rules agent lost to its RL agent within a month; Tigga's 15th is the ceiling rules alone reached.
- **Pure win/loss from random play** without distillation: RLIAYN topped out around 1200. Per-unit log-probabilities, a shared policy and value trunk, a single fixed opponent and plain self-play all failed for them too.
- **RL for the clones.** Durrett, nosound, kuto and Kirderf all tried; nosound's diagnosis is per-unit advantage drowned by a global value function.
- **The winner's soft spot.** In a loss to RLIAYN it misbudgeted city fuel, and from step 200 "it feels like the agent gives up". Isaiah suggests light shaping or a more diverse league.

## 8. Lessons, and what to do in the next game like this

1. **Make the whole army one image-in, image-out policy.** Every published top-10 agent did, RL or clone; for RL it is what made one reward enough.
2. **Anchor self-play with a KL to a teacher or past best.** Both RL teams did it, against cycling and forgetting.
3. **Shape the reward to get started, then take it away.** The runner-up kept shaping and named that as a regret.
4. **When the simulator is slow, choose the learner for sample efficiency.** RLIAYN's hindsight: IMPALA or a GPU-vectorised engine, not PPO on a CPU engine.
5. **Imitation caps out below what it imitates.** The 4th to 6th clones sit 256 to 326 points behind the agent most of them copied. Rotation and search were each worth about 100 points to their authors, still short of a 250-point gap.
6. **Compute is not the moat.** The winner trained on one home PC with two GPUs.

**If you enter a competition like this:** check whether every unit's action can be a channel on a board-shaped output; pad to one shape and mask; encode the clocks as features; start shaped and small, then switch to win/loss and distil upward; and measure the engine's steps per second in week one, because that number picks your algorithm.

LiamK and IsaiahP had just finished 2nd in Hungry Geese with behaviour cloning plus MCTS; here they won with pure RL. *Kore 2022* and *Lux AI Season 2* swing the light back to rules for a while, so this is a first proof, not the end of the argument. Background for the bigger picture: [RL for game playing, from Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago).

## References

**Competition**

- [Lux AI Season 1 competition page](https://www.kaggle.com/competitions/lux-ai-2021) (dates, team counts, prize, rules and final leaderboard via Kaggle's API)
- [Organiser recap](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296519)

**Writeups by rank** (16 teams found, all covered)

- 1st, Toad Brigade: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc) ([thread](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294993))
- 2nd, RL is all you need: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/rl-is-all-you-need-rliayn-s-approach-online-deep-r) ([thread](https://www.kaggle.com/competitions/lux-ai-2021/discussion/300844))
- 3rd skyramp, 7th AKA Fanclub, 10th Concrete Wasteland: no writeup
- 4th, Team Durrett: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/team-durrett-4th-solution-team-durrett-il-from-mul) ([thread](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296938))
- 5th, ironbar: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293911)
- 6th, nosound: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293776), [U-Net post](https://www.kaggle.com/competitions/lux-ai-2021/discussion/289540), [rotation trick](https://www.kaggle.com/competitions/lux-ai-2021/discussion/290284)
- 8th, A.Saito: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294603)
- 9th, vitoque: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/524509)
- 11th, Shihao Shao: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296306)
- 12th, Yuri Barbashov: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296406)
- 15th, Tigga: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293953)
- 16th, Candidate Master: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293835)
- 20th: [thread](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294098) (deleted by its author)
- 25th, IL is all you need: [part 1](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293836), [part 2](https://www.kaggle.com/competitions/lux-ai-2021/discussion/295242)
- 34th, kuto: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294003)
- 43rd, Kirderf: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294070)
- 46th, Bach Ngo: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294015)

**Code**

- 1st, Toad Brigade: [IsaiahPressman/Kaggle_Lux_AI_2021](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021)
- 4th, Team Durrett: [takuwwwo/LuxAI](https://github.com/takuwwwo/LuxAI), [replay dataset](https://www.kaggle.com/bomac1/luxai-replay-dataset)
- 5th, ironbar: [ironbar/luxai](https://github.com/ironbar/luxai); [conditioned U-Net](https://github.com/gabolsgabs/cunet)
- 9th, vitoque: [Kaggle-luxai-Season1-Python-Framework](https://github.com/vitoque-git/Kaggle-luxai-Season1-Python-Framework)
- 16th, Candidate Master: [tonghuikang/lux-ai-2021](https://github.com/tonghuikang/lux-ai-2021)
- Baseline most clones started from: [Sazuma's imitation-learning notebook](https://www.kaggle.com/shoheiazuma/lux-ai-with-imitation-learning)

**Papers and other sources**

- [IMPALA](https://arxiv.org/abs/1802.01561) (Espeholt et al., 2018); [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z) (Vinyals et al., 2019) for UPGO and PFSP; [FiLM](https://arxiv.org/abs/1709.07871) (Perez et al., 2018)
- [Community summary of top solutions](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294459)
