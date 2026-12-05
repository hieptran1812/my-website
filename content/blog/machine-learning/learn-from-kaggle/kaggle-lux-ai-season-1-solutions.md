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
readTime: 18
---

> **TL;DR.** Lux AI Season 1 (August to December 2021, 1,178 teams) is a 1v1 city-building game where every worker, cart and city tile needs an order every turn and anything without fuel dies at night. Toad Brigade won at 2078.7 with deep RL from scratch: one fully convolutional network that issues an action for every square at once, trained with IMPALA plus a KL term to a frozen teacher, on one personal PC with two GPUs. 2nd place was also deep RL (PPO on a dense hand-made reward); imitation took 4th to 6th; the best rules agent finished around 12th to 15th. **The one lesson:** the credit-assignment wall that sank RL in Halite is not a law of nature. Make the whole army one image-in, image-out policy, and a win/loss reward is enough.

![Approach strip for Lux AI Season 1: the RL self-play family is lit, Rules, Search, Imitation and Hybrid are not](/imgs/blogs/kaggle-lux-ai-season-1-solutions-1.webp)

The strip above is the series' running scoreboard: five families of game agent, one lit box per competition. Rules won [Halite IV](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions), a solver ruled [ConnectX](/blog/machine-learning/learn-from-kaggle/kaggle-connectx-solutions), a gradient-boosted model on replays took [Santa 2020](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2020-candy-cane-solutions), and deep RL had won only [Google Research Football](/blog/machine-learning/learn-from-kaggle/kaggle-google-research-football-solutions), where the game handed it one controlled player and a dense reward. Lux AI Season 1 is the first time RL self-play wins a game that looks like Halite: many units, one shared outcome. The irony: the winning team started with a rules agent because rules had won Halite, and within a month their RL agent was beating it.

From the series opener, [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work): each submission gets a skill rating starting at μ = 600, plays about 8 games a day, and margin of victory is ignored. Lux ran its final games for two weeks after the deadline.

## 1. The game in 60 seconds

Picture a two-player board game. The table is a square grid, as small as 12×12 or as large as 32×32. Scattered on it are trees (wood), coal and uranium. Each player starts with a city tile and a worker. Workers walk, mine, and turn a full load of resources into a new city tile. Carts haul cargo. City tiles build new units and do research, and research points unlock coal and then uranium, which burn hotter than wood.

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

The left panel is the natural design: one policy per unit, all trained on the shared win. Isaiah Pressman of Toad Brigade rejected it because separate units would struggle "to learn to work together in a harmonious fashion, and it is not so clear how to assign reward to the independent units." The right panel is what he built: one network takes the whole board as an image and returns an image of the same size, with an action distribution on every square. Only squares holding a unit or city that needs an order are read.

Why does that help? Coordination moves inside the network: neighbouring workers' policies are computed from the same activations, so "you mine, I haul" is learned as one pattern, not negotiated between two learners. The turn's log-probability is the sum over every acting unit, the log of the joint probability of the whole turn, and one reward pushes on that joint move. Credit assignment becomes the familiar single-agent kind, where a value function and multi-step returns can do their job. (Background: [multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals).)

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
| 6 | nosound | 1753.2 | Imitation | Fine-tuned the last layers on a single agent | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293776) |
| 8 | A.Saito | 1743.1 | Hybrid | Imitation network plus MCTS on a C++ reimplementation of the engine | [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294603) |

7th place is not in our source and is left out rather than guessed.

![Horizontal bar chart of the final ratings: two RL self-play bars on top, skyramp with no writeup, three imitation bars, and the hybrid in 8th, with a bracket showing the 287-point gap from 1st to 5th](/imgs/blogs/kaggle-lux-ai-season-1-solutions-4.webp)

The two RL agents sit alone at the top, 146 points apart. Places 3 to 8 are packed into 85 points, and the three readable entries among places 4 to 6 are all clones. The 5th-place author put his gap to the winner at about 300 points; the leaderboard says 2078.7 minus 1791.8, or 287. A forum thread puts the best rule-based agent around 12th to 15th.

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

One more detail: when several units of one type share a city tile, actions are sampled without replacement until a no-op, and the rest stay put. Two workers never walk out onto the same square, units can still shelter inside at night, and the log-probability is computed for that ordered sequence.

### The learning algorithm: IMPALA, two extra losses, and a teacher

Isaiah used FAIR's torchbeast implementation of IMPALA, an off-policy actor-learner setup with importance-weight corrections, so actors can keep generating games while the learner updates. To the standard loss he added two terms:

- **TD(λ)** for the value function, which blends multi-step returns so the final win or loss propagates back through 360 turns faster than one-step bootstrapping would. ([n-step returns and TD(λ)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) covers the mechanics.)
- **UPGO** (upgoing policy update, from AlphaStar), a policy term that learns only from stretches of the trajectory that did better than the value function expected.

Then the piece both top teams converged on independently: a **frozen teacher** runs inference on every state, and a KL term pulls the current policy toward it. Isaiah says this "helped to stabilize behavior and prevent strategic cycles", two problems that plague pure self-play, where A beats B, B beats C, C beats A, and the agent forgets how to beat last week's self. (Why such loops exist: [Nash equilibria and game theory for MARL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl).)

### Reward shaping as scaffolding, then growing the network

![Chart of the weight on hand-made shaped reward over training: Toad Brigade's line sits at 1 until 20M steps then drops to 0 while the network grows from 8 to 16 to 24 blocks with KL to the previous teacher; RL is all you need's line stays at 1 throughout](/imgs/blogs/kaggle-lux-ai-season-1-solutions-6.webp)

A random network almost never wins, so pure win/loss gives it nothing to climb. For the first 20 million steps the reward was shaped (building and losing cities and units, research, fuelling cities, plus the result), training an 8-block network. Then shaping was dropped: a 16-block network trained on +1 / -1 alone with the 8-block net as KL teacher, then a 24-block network taught by the 16-block one.

Shaping is a ladder you kick away once you are up. Every shaped term encodes a human belief about what wins, and every belief is wrong somewhere: RLIAYN's example is letting the opponent over-extend into cities that will starve. Once the agent wins sometimes, the true reward is informative enough, and the teacher KL keeps the bigger student stable. (The failure mode shaping invites is in [reward hacking and Goodhart's law](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law).)

Hardware: "All training was done on my personal PC, an 8-core/16-thread dual-GPU system." No cluster.

### What the agent learned, in order

![Four redrawn board sketches: early play harvesting wood beside forests, the August scorched-earth strategy stripping every resource, forest protection after the rules change, and the final agent surrounding resources and raiding the opponent's side](/imgs/blogs/kaggle-lux-ai-season-1-solutions-7.webp)

The writeup's account of the agent's growth reads like a human learning the game. First it built cities by the forests. Next it found scorched earth, stripping every resource without heed for its own survival, which won the August sprint prize. The organisers then added wood regrowth and cut fuel costs, partly to weaken that swarm, and the agent turned conservative, protecting forests and skimming wood. The final agent surrounds resources, raids the opponent's side, and builds large cities in the last cycles, when they only need to survive to turn 360. None of it was written by hand.

### Test-time tricks

Inference took 2 to 2.5 seconds per turn on Kaggle's servers with a batch of 2, close to the 3-second budget, so the only test-time augmentation is one 180° rotation with the two action distributions averaged. The agent plays the most likely action, never sampling. A few hand rules resolve conflicts: city tiles and units claim builds, research and target squares in order of model confidence, so two units never collide outside a city.

## 5. Runners-up and the best contrasting approach

### 2nd: RL is all you need, the same idea at a fraction of the size

RLIAYN arrived at the same core design: one action map for all units, invalid actions masked, a KL term distilling earlier best models. Where they differ is instructive.

**A small network.** 17 residual blocks of 32 channels with 3×3 kernels, about 300,000 parameters, against roughly 20 million for the winner. Deeper and wider always did better but became too slow for on-policy RL. They kept policy and value networks separate, because every attempt to share a trunk let "the gradients from the value loss completely destroy the policy."

**Features chosen by behaviour cloning.** Training RL takes days, so they picked their 37 features (28 map features, 9 global ones broadcast across the map) and their architecture on a fast cloning task, assuming what clones well also learns well. Normalising and clipping features gave "a real gap in performance", and boolean flags such as "cargo is full" helped because the net could not tell 99 wood from the 100 needed to build.

**A dense reward, kept to the end.** The reward was the per-step change of a score: r(t) = score(s(t+1)) - score(s(t)). The score sums resources farmed, a "control" term (each square assigned to whichever player reaches it first, computed with a Voronoi-like search around obstacles), city tiles that would survive the rest of the game on current fuel, and ±50 for the result. Pure win/loss from random play, with no distillation, reached only about 1200 after several days of training.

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

**Opponents.** A fixed opponent got overfit; pure self-play cycled like rock-paper-scissors. The final protocol was Prioritized Fictitious Self-Play: play the whole checkpoint history, sampling more often the ones the current model struggles with. City tiles were a separate model cloned from the top 5 agents.

Their own summary of the difference is scale: about 4 days of training against about 20, and 300k parameters against millions.

### 3rd: skyramp, no writeup

skyramp finished 3rd at 1828.5, but no writeup appears in the organisers' list or the forum, so its method is unknown and the scorecard says so.

### 4th to 6th: three ways to clone, one ceiling

The three readable entries below the RL pair are all imitation learning, and each found a different way to clone better.

- **Team Durrett (4th)** cloned the top 7 agents at once: a shared CNN trunk with one fully connected head per imitated agent, and only the top agent's head at inference. The other heads act as extra supervision for the trunk. They used FReLU, squeeze-excitation and transformer layers at 384 channels, found that about a week of extra epochs helped, and say plainly: "We couldn't make RL work out."
- **ironbar (5th)** trained a U-Net conditioned on a vector that encodes the game state and *which agent to imitate*, on 82 agents rated above 1700 and about 16,000 matches. He notes that the roughly 300 matches available from Toad Brigade were not enough to copy them well.
- **nosound (6th)** fine-tuned the last layers on a single agent, after "multiple attempts at RL did not succeed."

This is the [offline RL](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) limit in its plainest form: a clone can average away mistakes in its data, but it cannot invent the moves that beat the best agent, and the best agent published few replays. You cannot clone your way past the agent you copy.

### 8th: A.Saito, search on top of a clone

A.Saito reimplemented the engine in C++ so search was fast enough to run within the time limit, and used an imitation network to guide MCTS and to generate self-play data. It is the hybrid of this competition, 336 points below the winner.

## 6. What did not work

Straight from the writeups:

- **Rules, for the winning team.** Toad Brigade's own rules agent lost to its RL agent within a month and was abandoned.
- **Pure win/loss from random play, without distillation:** RLIAYN topped out around 1200.
- **Per-unit log-probabilities** instead of summing over the turn: RLIAYN found it converged slower, likely because it over-weights turns with many units.
- **A shared policy and value trunk, one fixed opponent, pure self-play, PPO on a slow engine:** all RLIAYN, all covered above.
- **RL for the imitation teams:** Durrett and nosound both tried and failed.
- **The winner's soft spots.** In a loss to RLIAYN, Toad Brigade's agent struggled to budget fuel for its cities, and from step 200 onward "it feels like the agent gives up", with workers idle. Isaiah suggests light shaping or a more diverse league might have made it more resilient.

## 7. Lessons, and what to do in the next game like this

1. **Make the whole army one image-in, image-out policy.** A masked, fully convolutional action map handles any number of units and lets one reward train coordination. Both top teams did it.
2. **Anchor self-play with a KL to a teacher or past best.** It stops cycling and forgetting and lets you grow the network without starting over. Both top teams did it.
3. **Shape the reward to get started, then take it away.** The runner-up kept shaping and named that as a regret.
4. **When the simulator is slow, choose the learner for sample efficiency.** RLIAYN's hindsight: IMPALA or a GPU-vectorised engine, not PPO on a CPU engine.
5. **Imitation caps out below what it imitates.** The three clones with writeups sit 256 to 326 points behind the agent most of them wanted to copy.
6. **Compute is not the moat.** The winning agent trained on one home PC with two GPUs. The design of the action space did the heavy lifting.

**If you enter a competition like this:**

- Before you choose a family, write down how the action count scales with units. If you can express every unit's action as a channel on a board-shaped output, RL from scratch is on the table.
- Pad to one shape and mask; encode the clocks (cycle position, game phase, board size) as explicit features.
- Mask illegal actions from day one, and record the masks so training-time log-probabilities match what was sampled.
- Start shaped and small, then switch to win/loss and distil into a bigger network; keep a teacher or checkpoint pool as opponents.
- Measure the engine's steps per second in week one, and let that number pick your RL algorithm.

LiamK and IsaiahP had just finished 2nd in Hungry Geese with behaviour cloning plus MCTS; here they won with pure RL. The upcoming *Kore 2022* and *Lux AI Season 2* posts show the light swinging back to rules for a while, so this result is a first proof, not the end of the argument. Background for the bigger picture: [RL for game playing, from Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago).

## References

**Competition**

- [Lux AI Season 1 competition page](https://www.kaggle.com/competitions/lux-ai-2021) (dates, team counts, prize, rules and final leaderboard via Kaggle's API)
- [Organiser recap](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296519)

**Writeups by rank**

- 1st, Toad Brigade: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc) ([original thread](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294993))
- 2nd, RL is all you need: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/rl-is-all-you-need-rliayn-s-approach-online-deep-r) ([original thread](https://www.kaggle.com/competitions/lux-ai-2021/discussion/300844))
- 3rd, skyramp: no writeup
- 4th, Team Durrett: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/team-durrett-4th-solution-team-durrett-il-from-mul) ([original thread](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296938))
- 5th, ironbar: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293911)
- 6th, nosound: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293776)
- 8th, A.Saito: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294603)

**Code**

- 1st, Toad Brigade: [IsaiahPressman/Kaggle_Lux_AI_2021](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021)
- 4th, Team Durrett: [takuwwwo/LuxAI](https://github.com/takuwwwo/LuxAI)
- 5th, ironbar: [ironbar/luxai](https://github.com/ironbar/luxai)

**Papers and other sources**

- [Community writeup summary](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294459)
- [Best rules-based agent thread](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293953)
