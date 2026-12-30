---
title: "Imitation learning from replays: the bootstrap behind Kaggle's game agents"
date: "2026-12-09"
publishDate: "2026-12-09"
description: "A cross-competition synthesis of behaviour cloning from leaderboard replays in Kaggle simulation competitions: how teams filtered games, labelled every unit, weighted classes, split game phases, kept teachers apart and cleaned labels, why imitation beat RL where rewards were hard, where it hit its ceiling, and how clone-then-RL won Kaggriculture."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "imitation-learning", "behaviour-cloning", "offline-rl", "self-play", "multi-agent"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 22
---

> **TL;DR.** Every Kaggle simulation competition publishes its games, and those replays are a labelled dataset: for every unit at every step, what a strong player did. Across the 16 competitions in this series, teams with a published writeup built on that dataset in **10**. Pure action cloning **never won** (best finish 3rd, Lux AI Season 3), but it reached the top 10 in six competitions on a fraction of RL's compute. Supervised learning on replays won Santa 2020, and clone-then-RL won Kaggriculture. The craft is in the data: keep a game only if its *weakest* seat is strong, label every unit, reweight the idle class, keep teachers apart, and clone what the engine *executed*. Imitation turns credit assignment into labelling, gets you to the top 10 cheaply, and then needs RL or search to pass the teacher.

![Final ranks of every documented imitation-based entry across nine competitions: purple pure clones cluster from 3rd to 9th, purple diamonds for Santa's hidden-state regressors sit at 1st and 2nd, green clone-then-RL entries reach 1st in Kaggriculture](/imgs/blogs/game-agents-imitation-learning-from-replays-1.webp)

Read the chart by colour. The purple circles, pure clones, never touch the 1st-place line; the green circles, clones handed to RL, do; and the two purple diamonds at the top of Santa did not clone actions at all. If the ladder and the episode API are new to you, start with [how Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work).

## 1. Replays are a dataset

A Kaggle simulation competition runs your agent against everyone else's around the clock and saves every game. For Halite or Lux AI that means millions of frames, each recording the full board and the action every unit of a strong player took next.

That turns the hardest part of reinforcement learning into a lookup. An RL agent in Halite plays 400 steps and gets one bit at the end, and must work out which of a few thousand ship moves deserved the credit: the [credit-assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem). A cloner reads the replay and sees that at step 212 the leader's ship at (14, 9) moved north. That is a label.

This is **behaviour cloning**, supervised learning of (state, action) pairs from someone else's games, the simplest member of the [offline RL](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) family. It has two weaknesses: the clone has never seen the states its own mistakes lead to, so errors compound; and it learns what the teacher *does*, not what *works*, so it cannot beat the teacher alone. Every technique below fights one of those two.

## 2. The evidence: competition by team

From the two writeup banks behind this series and the committed competition posts, here is every documented top-10 entry that learned from other players' replays.

| Competition | Team (rank) | How they used imitation | Effect |
|---|---|---|---|
| Halite IV (2020) | Leukocyte (5th) | Per-ship classifier on winning replays; three phase models; class weights | Best learned agent (1484.3) after DQN and actor-critic failed |
| Halite IV | KhaVo Dan Gilles Robga Tung (8th) | Whole-board segmentation clone; rules override spawn, convert, defence | 1439.7 |
| Football (2020) | WeKick (1st) | GAIL on a rival's replays adds a counter-attack style to the league | One league style |
| Football | SaltyFish (2nd) | Cloned WeKick into the opponent pool | Sparring partner |
| Football | Raw Beast (3rd) | Clone (about 20th alone), then IMPALA with a KL leash to it | 1564.3 |
| Football | TamakEri (5th) | Top replays as 10% of the early buffer, then removed | 1471.0 |
| Football | s_toppo (7th) | LightGBM and CatBoost clones, agents clustered by style | 1465.8, no RL |
| Santa 2020 | nagiss (1st) | LightGBM on 3,000 replays predicts each machine's hidden threshold | Won, 1536.2 |
| Santa 2020 | kibuna (2nd) | LightGBM quantile regression on 20,000 to 30,000 episodes | 1534.5; his RL reached 997.9 |
| Hungry Geese (2021) | Goosebumps (2nd) | Weakest-seat filtered clone plus PUCT search | 1.3 points behind 1st |
| Hungry Geese | NejuMixWATORI (3rd) | Clone, then HandyRL RL, then MCTS | 1239.1 |
| Hungry Geese | CGILAB x H2O.ai (7th) | Supervised on 21,000 top episodes, then MCTS and heuristics | 51.5% to 77.5% in their test |
| Lux AI S1 (2021) | Team Durrett (4th) | Seven teachers, one head each; rule interpreter | 1822.8 |
| Lux AI S1 | ironbar (5th) | U-Net conditioned on which of 82 agents to imitate | 1791.8 |
| Lux AI S1 | nosound (6th) | Rotation trick; last layers fine-tuned on the leader | 1753.2 |
| Lux AI S1 | A.Saito (8th) | Cloned proposal policy inside MCTS | 1530 to 1550 alone; 1743.1 final |
| Lux AI S1 | vitoque (9th) | Rules and a clone, switched per unit | 1698.5 |
| Lux AI S2 (2023) | flg (4th) | About 2,000 top matches used only to pick the network | Best RL agent |
| Lux AI S2 | skyramp (7th) | Bidding cloned from ry_andy_, the rest from flg | 2115.4 |
| Lux AI S3 (2025) | aDg4b (3rd) | Two UNets cloned from the 1st and 2nd teams' wins | 3rd, behind its teachers |
| PTCG AI Battle (2026) | Petit Canard (Strategy winner) | Cloning, self-play league, specialists, search (subtitle only) | Not read in detail |
| Kaggriculture (2026) | M&M&P&Q (1st) | Cloning alternated with self-play PPO | Won |
| Kaggriculture | DSM (3rd) | Bit-exact clone, then PPO and rule post-processing | Post-processing: 74.2% to 87.8% |
| Kaggriculture | Farmcore (4th) | Clone of what the engine executed, zero self-play | 3, then 12, then 23 of 24 wins |
| Orbit Wars (2026) | Hober Malloc (2nd) | Imitation to the top 10, RL fine-tuning to the top 5 | 2nd |

Title-only entries add more: Lux S3's 4th (YumeNeko) and 8th (Gregor Lied), and Kaggriculture's 5th ("SFT all the way down"), 7th ("only behavior cloning"), 9th ("from reinforcement learning to a final BC agent") and 10th ("BC + PPO"). They were not read past the title, so they sit outside the table.

**Counts, recounted from the table.** Imitation appears in a documented top entry in **10 of 16** competitions; it is absent from ConnectX, Rock Paper Scissors, Kore 2022, LLM 20 Questions, Efficient Chess and Maze Crawler. It reached the **podium in 6 of 10** (Football, Santa, Hungry Geese, Lux S3, Kaggriculture, Orbit Wars) and **won 2 of 16**: Santa with state labels, Kaggriculture with RL after the clone. **Pure action cloning won 0**; its best finishes were 3rd (Lux S3), 4th (Lux S1, Kaggriculture), 5th (Halite) and 7th (Football, Lux S2).

## 3. The mechanics

### 3.1 Choose the games: filter by the weakest seat

Cross-entropy treats every move in the dataset as correct, so the first decision is which games to admit. "Games with a top player in them" is the wrong answer in a multi-player game.

![Five four-player games with illustrative ratings checked against t = 1150: games A, C and E are kept, B is dropped despite holding the top agent because one seat is 980, D is dropped for its 1090 seat](/imgs/blogs/game-agents-imitation-learning-from-replays-2.webp)

Look at game B: it holds the best agent on the board and is dropped. Goosebumps, 2nd in [Hungry Geese](/blog/machine-learning/learn-from-kaggle/kaggle-hungry-geese-solutions), downloaded replays daily and [kept only games where *every* agent cleared a rating threshold](https://www.kaggle.com/competitions/hungry-geese/writeups/goosebumps-goosebumps-solution-2nd-place), raising it as the field improved. Raising it "almost always" made the clone stronger, as long as enough data survived: one erratic goose poisons every label in its game, including the strong geese's reactions to it.

Everyone else filtered by some key. Leukocyte trained on [winning replays](https://www.kaggle.com/competitions/halite/discussion/183704) and aDg4b on matches Frog Parade and Flat Neurons [won](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/adg4b-imitation-learning-3rd-place-solution): a loss is a game where the teacher's choices did not work. ironbar took every match of the 82 agents rated above 1700, about 16,000 games. Raw Beast, s_toppo, Durrett, skyramp, DSM and Farmcore named specific teachers. The tension, in ironbar's words: the Lux S1 winner played only about 300 matches, too few to copy well. The strictest filter keeps the best behaviour and the least of it.

### 3.2 One label per unit

In a multi-unit game, one replay frame is one example *per unit*.

![A redrawn 9x9 Halite crop with four teacher ships, each with its next move labelled NORTH, STAY, CONVERT and EAST; one ship-centred stack of 9 planes feeds a classifier whose six-way output peaks on CONVERT](/imgs/blogs/game-agents-imitation-learning-from-replays-3.webp)

Count the labels: four ships, four targets, one frame. Leukocyte, the best learned agent in [Halite IV](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions), built exactly this: a **ship-centred** 9×21×21 map tensor plus player stats, one small PyTorch classifier shared by every ship. A fleet of 30 ships yields 30 rows per frame.

The alternative predicts every unit at once. KhaVo framed Halite as **semantic segmentation**: board in, an action class on every square holding a ship out. Lux S1's clones (Durrett, ironbar, nosound) used the same board-in, board-out shape as the RL winner, because a fully convolutional network does not care whether there are 3 units or 300. In Kaggriculture, DSM and Farmcore used transformers that emit every unit's move plus the market orders in one pass. Either way the cloner gets a dense per-unit, per-step signal where RL gets one bit after 400 steps. That asymmetry is the reason imitation exists on Kaggle.

### 3.3 Weight the classes

Strong players are mostly idle: a mining ship stays put, a city tile does nothing, a worker waits out the night. A plain cross-entropy learns that base rate.

![Left: illustrative label shares with STAY at 62% and CONVERT at 2%; right: the same empty ship under two losses, STAY falling from 0.58 to 0.30 when down-weighted while the four moves rise](/imgs/blogs/game-agents-imitation-learning-from-replays-4.webp)

Compare the grey and purple bars: same ship, same data, one loss weight changed, and the ship stops idling. Leukocyte reported that class weighting mattered and used the weights to set aggressiveness: reweight "stay" and ships mine more or roam more. Team Durrett, 4th in Lux S1, down-weighted "stay" in their cross-entropy for the same reason.

For a single state, the probabilities that minimise a class-weighted cross-entropy are proportional to weight times label frequency. An illustrative toy, not any team's code, shows that and runs the weakest-seat filter from 3.1:

```python
# Illustrative toy, not any team's code.
ACTIONS = ["N", "E", "S", "W", "STAY", "CONVERT"]

def keep(ratings, t):
    """Goosebumps-style filter: keep a game only if its WEAKEST seat clears t."""
    return min(ratings) >= t

games = {"A": [1290, 1240, 1210, 1180], "B": [1310, 1260, 1200, 980],
         "C": [1170, 1160, 1155, 1152], "D": [1280, 1250, 1100, 1090],
         "E": [1230, 1220, 1190, 1160]}
print("kept games:", [g for g, r in games.items() if keep(r, 1150)])

# Teacher's label frequencies for one kind of state (an empty ship near halite).
freq = {"N": .12, "E": .14, "S": .08, "W": .06, "STAY": .58, "CONVERT": .02}

def fitted_policy(weights):
    """The probabilities that minimise class-weighted cross-entropy
    sum_c w_c * f_c * -log p_c  are  p_c proportional to w_c * f_c."""
    z = {a: weights.get(a, 1.0) * freq[a] for a in ACTIONS}
    total = sum(z.values())
    return {a: round(z[a] / total, 2) for a in ACTIONS}

print("plain loss      :", fitted_policy({}))
print("STAY weight 0.3 :", fitted_policy({"STAY": 0.3}))
```

```console
kept games: ['A', 'C', 'E']
plain loss      : {'N': 0.12, 'E': 0.14, 'S': 0.08, 'W': 0.06, 'STAY': 0.58, 'CONVERT': 0.02}
STAY weight 0.3 : {'N': 0.2, 'E': 0.24, 'S': 0.13, 'W': 0.1, 'STAY': 0.29, 'CONVERT': 0.03}
```

The exact minimiser puts STAY at 0.29; the figure rounds its illustration to 0.30. The weight is a dial on the policy's personality, and the clone's author sets it.

### 3.4 Split the game into phases

A Halite opening, midgame and endgame are different games: build and spawn, then mine and hunt, then drag cargo home before step 400. One network can learn all three, but the midgame dominates the data.

![A 0 to 400 step timeline split at 75 and 325 into three bands, one model each, with illustrative action mixes: opening builds and spawns, midgame mines and hunts, endgame returns cargo; below, a green bar for Toad Brigade's turn // 40 input](/imgs/blogs/game-agents-imitation-learning-from-replays-5.webp)

Look at the band widths: the midgame is 250 of 400 steps, 62.5% of every game's frames. Leukocyte trained **three separate models**, for steps 0 to 75, 75 to 325 and 325 to 400. Yuri Barbashov (Lux S1, 12th) used [early, mid and endgame models](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296406) too. The RL route to the same idea is the green bar: Toad Brigade fed `turn // 40` into one network and called that feature "a crucial part of its success".

### 3.5 Keep teachers apart

Pool seven strong players into one target and the network learns their average. Where two good plans exist for the same state, the average is often neither.

![Three panels on one small board: teacher A moves north to the wood while teacher B builds a city; a single pooled head splits 0.45 and 0.45 under a red question mark; one head per teacher outputs 0.90 for each plan](/imgs/blogs/game-agents-imitation-learning-from-replays-6.webp)

The middle panel is the failure: a head hedging between moving and building. Four fixes, detailed in the [Lux S1](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions) and [Football](/blog/machine-learning/learn-from-kaggle/kaggle-google-research-football-solutions) posts:

- **One head per teacher.** Team Durrett cloned the top 7 agents with a shared trunk and one head each, and ran only the top agent's head at inference.
- **Tell the network whom to copy.** ironbar's U-Net takes a one-hot of *which agent to imitate* through a FiLM branch, set to the best agent at play time; his local TrueSkill table put these multi-agent models on top.
- **Cluster before pooling.** s_toppo clustered agents by action distribution, because naive pooling scored worse; Raw Beast pooled only submissions with similar action frequencies.
- **Different teachers for different decisions.** skyramp's three-sentence [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/skyramp-7th-place-il-based-solution): bidding cloned from ry_andy_, everything else from flg. A rules bot where rules were strongest, an RL agent where RL was.

Then specialise. nosound fine-tuned his last three layers on Toad Brigade replays; aDg4b trained on Frog Parade, then fine-tuned on Flat Neurons; DSM fine-tuned on the leading team; Farmcore pretrained on 67 submissions, fine-tuned on one team and averaged two fine-tunes.

### 3.6 Clone what happened, not what was ordered

The most useful single result in this post came from Kaggriculture's 4th place.

![Bars of games won out of 24 against their previous best: cloning raw orders 3, cloning what the engine executed 12, executed labels plus a feed-guard rule 23; inset: 8 carrots ordered, 5 executed, 3 silently dropped](/imgs/blogs/game-agents-imitation-learning-from-replays-7.webp)

Same data, same network, only the labels change. Farmcore noticed that [strong players over-order](https://www.kaggle.com/competitions/kaggriculture/writeups/farmcore-a-one-pass-transformer-trained-on-what-t) and the engine silently drops the excess, so cloning raw orders teaches requests that do nothing. Relabelling with what the engine executed took them from 3 of 24 games won against their previous best (12.5%) to 12 of 24 (50%); one "feed guard" rule took it to 23 of 24 (95.8%).

The same instinct appears elsewhere. DSM replayed the top teams' games in their own C++ engine and [dropped any that did not reproduce bit-exactly](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-3rd-place-dsm-solution). In Lux S3, units see through fog, so aDg4b re-derived features from each replayed agent's *own* point of view, and mirrored the map so every game starts at (0, 0). s_toppo dropped idle and "release" frames from the Football data. In Lux S1, kuto [recovered the unlogged "stay" actions](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294003) after Candidate Master showed the public baseline [never learned "stay"](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293835).

## 4. Why imitation beat RL where rewards were hard

Five competitions record the same arc in the authors' own words:

- **Halite IV.** Leukocyte tried DQN and actor-critic, "struggled in assigning proper rewards" for converting and group hunting, and switched to cloning.
- **Lux S1.** nosound cloned after "multiple attempts at RL did not succeed": with one global value function, each unit's advantage was "extremely noisy, in presence of dozens or hundreds of other units". Team Durrett: "We couldn't make RL work out."
- **Lux S3.** aDg4b's clone beat his rule-based bot after "just a couple of hours of training".
- **Kaggriculture.** One reward after 720 turns (30 days of 24), about 31 joint decisions per turn, and a shared market. The writeups conclude that RL from scratch is hard here and cloning top replays is the efficient start.
- **Santa 2020.** The cleanest comparison in the series, from one author.

![kibuna's own ladder scores for four agents: UCB-like rules 951.9, RL 997.9, LightGBM regression on replays 1442.1, LightGBM quantile regression 1521.1, with a 523.2-point bracket between RL and the quantile model](/imgs/blogs/game-agents-imitation-learning-from-replays-10.webp)

Same author, same game, 523.2 points between the green bar and the bold purple one. The side box is the twist: cloning top players' *actions* as a 100-way label reached about 40% accuracy and played unstably, as the [Santa 2020 post](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2020-candy-cane-solutions) records. What won was learning the **hidden state**. Each machine's threshold is invisible during play but recoverable from the logs, so [nagiss](https://www.kaggle.com/competitions/santa-2020/discussion/218453) and [kibuna](https://www.kaggle.com/competitions/santa-2020/discussion/221030) regressed it and acted greedily. The label was the world, not the player. RL was not ruled out, though: Coffee Candy (3rd) [reported](https://www.kaggle.com/competitions/santa-2020/discussion/220634) that its best agents were stacked RL, and its leaderboard entry finished at 1531.0 against 1414.2 for its own best threshold model.

The common cause: **cloning converts credit assignment into labelling.** RL must discover from one end-of-game bit which of thousands of unit-steps mattered; a cloner is told. With sparse rewards, many units, or 31 sub-decisions per turn, that difference outweighs everything RL's ability to improve buys in a few weeks of hobby compute. Cloning also skips [exploration](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension): the teacher already found the good states.

## 5. The ceiling, and the holes

![Lux AI Season 1 final ratings: Toad Brigade 2078.7 and RL is all you need 1932.5 in green, skyramp 1828.5 in grey with no writeup, then three purple imitation agents at 1822.8, 1791.8 and 1753.2, with brackets of 255.9 and 325.5 points](/imgs/blogs/game-agents-imitation-learning-from-replays-8.webp)

The brackets are the ceiling: the three Lux S1 clones finished 255.9 to 325.5 points behind the RL agent most of them copied. ironbar's reading is that you cannot clone your way past the best agent. Lux S3 repeated the shape (aDg4b 3rd, directly behind its two teachers), and Kaggriculture repeated it on a budget: Farmcore's pure clone took 4th on about 5.5 A100-hours while the 1st and 3rd place lineages ran millions of self-play games. Farmcore's verdict: "Per GPU-hour, data and pretraining paid at least ten times more" than PPO. Data quality buys the first 90%; scale buys the last few places.

The second weakness is holes. A clone has only seen states its teacher visited, so the teams that shipped clones patched known blind spots with mechanic-derived rules. KhaVo's heuristics override spawning, converting and base defence. Durrett's "network interpreter" stops two workers entering one square, each rule checked over thousands of self-play games. Ceshine Lee (Football, 16th) [added rules to steer the clone back to familiar states](https://www.kaggle.com/competitions/google-football/writeups/ceshine-16th-place-solution), because a clone cannot explore its way out. Farmcore's feed guard, DSM's fix for moves that "provably have no effect", and M&M&P&Q's inference-time patch complete the list. A clone is a strong prior with a few known blind spots, and a rule covers one for the price of an hour.

## 6. Imitation, then RL

If cloning gets you near the teacher and RL can go past it, do both, in that order. AlphaStar did; on Kaggle, Raw Beast did it first and wrote it up best.

![A schematic policy space with green contours of stronger play toward the upper right: purple teacher dots and the clone at anchor 0 in the lower left, a green RL path through anchors 1 and 2 inside dashed KL circles, and a grey path wandering off with no leash](/imgs/blogs/game-agents-imitation-learning-from-replays-9.webp)

Follow the green path. [Raw Beast](https://www.kaggle.com/competitions/google-football/discussion/200709), Football 3rd, cloned top submissions (that clone alone placed about 20th), then initialised a custom IMPALA, an off-policy [actor-critic](/blog/machine-learning/reinforcement-learning/actor-critic-a2c-a3c), from the clone with a **KL penalty to the clone**. When learning slowed, the anchor was re-set to the current policy, so the leash moves with the agent: the dashed circles. A [trust-region](/blog/machine-learning/reinforcement-learning/trust-region-policy-optimization-trpo) KL per pass over an 800,000-transition buffer kept updates small, and the actor stayed frozen until the critic was decent. Without the leash, early updates from a noisy critic wreck what the clone knew: the grey path. Their key finding: **clone strength predicted post-RL strength.**

Other ways to combine the two:

- **A fading warm start.** TamakEri (Football 5th) let top replays fill 10% of the HandyRL buffer, removed once action accuracy saturated.
- **Clone, RL, search.** NejuMixWATORI (Geese 3rd) cloned, trained HandyRL with UPGO and then V-trace "for calibration", then ran MCTS. Their reason: imitating current opponents adapts to the field you will meet.
- **Alternate.** The [Kaggriculture winners](https://www.kaggle.com/competitions/kaggriculture/discussion/745073), M&M&P&Q, alternated cloning with self-play [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo), with demonstrations from replays and from their own heuristic planner, which once reached #1 alone. The final 10M transformer's lineage covers about 8.29 million self-play games. Only a preview writeup exists.
- **Clone, then PPO with critic surgery.** DSM's PPO took off only after pre-warming the critic, clipping the ratio per decision and an antisymmetric critic; league win rate rose from 0.359 to 0.542.
- **A ladder of methods.** Hober Malloc ([Orbit Wars 2nd](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars)): heuristics reached the top 50, imitation the top 10, RL fine-tuning the top 5, and RL from scratch for 10 billion steps was trained in the final days.

Three uses ship no clone at all. WeKick ran [GAIL](https://www.kaggle.com/competitions/google-football/discussion/202232) on a rival's replays to add a counter-attack style that was hard to reward by hand, and SaltyFish cloned WeKick into its opponent pool. flg (Lux S2 4th) used about 2,000 top matches only to [pick the network shape](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/flg-flg-s-approach-deep-reinforcement-learning-wit), and RL is all you need (Lux S1 2nd) chose features on a fast cloning pipeline: supervised accuracy is a cheap proxy for "this architecture can represent good play". And Toad Brigade, Flat Neurons and Frog Parade all leashed RL with a KL to a frozen teacher of their own: same leash, different anchor, a thread for the series' later post on self-play leagues.

Not everyone needs the bootstrap. Orbit Wars' 1st and 3rd places trained pure self-play PPO with no imitation. With a fast environment and a large budget, the clone is a shortcut you can skip.

## 7. A clone as the prior for search

In short tactical games a clone has a second career as the prior inside a tree search, which corrects its blind spots by looking ahead. Goosebumps paired its clone with PUCT MCTS at 20 to 50 iterations per second in pure Python and lost Hungry Geese by 1.3 rating points (1312.8 minus 1311.5). CGILAB measured each layer over 400 games: supervised network 51.5%, plus MCTS 65.75%, plus two heuristics 77.5%. A.Saito's Lux S1 clone rated 1530 to 1550 alone, 1660 to 1700 with a value network and MCTS, 1743.1 final.

Goosebumps also left the sharpest caveat. They suspect the HandyRL winner's self-play network gave *better search priors* than their clone, which "rarely made it to step 200 when playing against itself without search". Search pushes play into states no strong player reached, where a network that has died in every corridor during self-play is sharper. Background: [RL for game playing, from Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago).

## 8. The arms race over public replays

If anyone can clone you, your replays are a leak. Flat Neurons, who won Lux S3, [played a weaker model 85% of the time and the strong one 15%](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/flat-neurons-1st-place-approach-by-flat-neurons) to avoid being copied by imitation learners, later injected noise into the logits, and tracked true win rates from logs. The Lux S2 winner held back a strategic trick until the last day for the same reason. The opposite failure came in Hungry Geese: about 25% of submissions were the public HandyRL bot, and [9th place](https://www.kaggle.com/competitions/hungry-geese/discussion/255931) built a detector to exploit it. If you clone, your teacher may be playing a decoy; if you lead, every submission trains your imitators.

## 9. The technique matrix

![Technique matrix of 18 teams that cloned, grouped by competition, against 11 techniques with filled, empty and question-mark cells; row counts 14, 11, 2, 1, 5, 6, 6, 6, 4, 6, 4](/imgs/blogs/game-agents-imitation-learning-from-replays-11.webp)

Read it by rows. Of 18 teams with writeups, **14 filter replays** by strength or outcome and **11 emit one output per unit**: the basics. The craft rows sit at **5 to 6 of 18**: teachers kept apart (5), one best teacher at the end (6), symmetry (6), hand rules over the clone (6), RL after cloning (6). Search on top and label cleaning appear in **4** each; class weights in **2**; phase models in **1**. Question marks are honest gaps: KhaVo, A.Saito and Hober Malloc were read at summary level, and M&M&P&Q's writeup is a preview.

The podium is decided by the bottom rows. Every imitation entry in a top 3 either searched on top of the clone (Goosebumps, NejuMixWATORI) or trained RL after it (Raw Beast, NejuMixWATORI, M&M&P&Q, DSM, Hober Malloc), with one exception: aDg4b, a pure clone of the two agents above it.

## 10. What did not work

Each item is reported in a writeup:

- **Cloning actions when the label is the world:** Santa's 100-way clone, about 40% accuracy, unstable.
- **Pooling different styles:** worse than clustering first (s_toppo).
- **Cloning orders instead of effects:** Farmcore's 3 of 24.
- **Mirroring asymmetric games:** helped Raw Beast only sometimes, s_toppo not at all.
- **Clones as search priors off-distribution:** Goosebumps' clone rarely reached step 200 against itself.
- **Too little of the leader:** ironbar's 300 Toad Brigade matches.

## 11. Every other writeup that learned from replays

Outside the evidence table, all linked in References:

- **Football.** Ken+digimagi (12th): one LightGBM per ball-owning player on WeKick's actions, about 1395 alone. Kirderf (18th): episodes above 1400, then fine-tuned above 1500 and 1600. Felix Yu (25th): clone, PPO with a KL term, then a league, Raw Beast's recipe on a hobby budget. The Football post's summary: rules topped out near 1270, clones reached 1395 to 1466, and everything above ran RL.
- **Santa 2020.** toshi_k (9th): quantile regression whose loss alone was worth 136 points over MSE. Davide and Felipe (18th): "pure greedy LightGBM" on 25,000 matches. 1 Million Monkeys (19th): LightGBM explained more threshold variance than the exact Bayesian posterior. TheoKanning (23rd): a Keras regressor on 45 million rows. DHZM (24th), Ehsan (27th) and Kirderf (67th) regressed the threshold too.
- **Hungry Geese.** tereka's team (11th): clone, HandyRL fine-tune, re-clone. Kirderf (58th): a ResNet cloned from about 4 million replays beat RL models trained for days.
- **Lux S1.** Shihao Shao (11th): unit-level policies clone better, map-level ones suit RL. Barbashov (12th): phase models. Candidate Master (16th) and IL is all you need (25th): rules on a clone. kuto (34th): about 1,000 winning Toad Brigade games. Kirderf (43rd): 54 silver agents, the best trained on Durrett replays. Bach Ngo (46th): an ensemble of three public clones. Nearly all started from Sazuma's public imitation-learning notebook.
- **Lux S2.** Ern and Jack Min Ong (31st): cloned Deimos's RL agents from about 3,000 won episodes, covering about 95% of Deimos's actions.

That is 21 further writeups, beside the 25 table rows and the title-only entries, all covered here.

## 12. Lessons

1. **Imitation turns credit assignment into labelling.** Where rewards are sparse and units many, a clone beats a struggling RL agent by hundreds of points (Halite, Lux S1, Kaggriculture).
2. **Curate games, not players.** Filter by the weakest seat or by outcome (Goosebumps).
3. **Label what happened.** Executed effects, bit-exact replays, the agent's own view under fog (Farmcore, DSM, aDg4b).
4. **Never average teachers.** Separate heads, a who-to-imitate input, or clustering, then end on one teacher (Durrett, ironbar, s_toppo).
5. **A clone tops out below its teacher.** Plan search on top, RL with a KL leash, or both (Lux S1, Lux S3, Raw Beast).
6. **Patch blind spots with mechanic-derived rules.** Farmcore's single feed guard was worth 11 games of 24.

**If you enter a competition like this:**

- Download replays on day one: imitation data, sparring partner, architecture benchmark.
- Build the replay-to-label pipeline before the model, and check the engine reproduces each game.
- Start with one output per unit, a down-weighted idle class and symmetry augmentation.
- Evaluate on paired seeds with both seats against your own previous best, as DSM and Farmcore did.
- With compute, initialise RL from the clone under a KL leash; if you lead, assume you are being cloned.

## References

**Writeups, by competition and rank**

- Halite IV: 5th Leukocyte [writeup](https://www.kaggle.com/competitions/halite/discussion/183704), [code](https://github.com/panpanzhouhouston/HaliteIV); 8th KhaVo Dan Gilles Robga Tung [writeup](https://www.kaggle.com/competitions/halite/discussion/183312), [code](https://github.com/digitalspecialists/halite4)
- Football: 1st WeKick [writeup](https://www.kaggle.com/competitions/google-football/discussion/202232); 2nd SaltyFish [writeup](https://www.kaggle.com/competitions/google-football/writeups/saltyfish-saltyfish-current-2nd-place-solution); 3rd Raw Beast [writeup](https://www.kaggle.com/competitions/google-football/discussion/200709); 5th TamakEri [writeup](https://www.kaggle.com/competitions/google-football/writeups/tamakeri-tamakeri-5th-place-solution), [code](https://github.com/YuriCat/TamakEriFever); 7th s_toppo [writeup](https://www.kaggle.com/competitions/google-football/discussion/200912); 12th Ken+digimagi [writeup](https://www.kaggle.com/competitions/google-football/writeups/ken-digimagi-12th-place-solution-ml-approach); 16th Ceshine Lee [writeup](https://www.kaggle.com/competitions/google-football/writeups/ceshine-16th-place-solution); 18th Kirderf [writeup](https://www.kaggle.com/competitions/google-football/discussion/201153); 25th Felix Yu [writeup](https://www.kaggle.com/competitions/google-football/discussion/201161), [code](https://github.com/flyyufelix/google_research_football_kaggle)
- Santa 2020: 1st nagiss [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/218453), [notebook](https://www.kaggle.com/nagiss/imaginary-rudolph-prize-solution); 2nd kibuna [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221030); 9th toshi_k [writeup](https://www.kaggle.com/competitions/santa-2020/writeups/toshi-k-9th-place-solution), [code](https://github.com/toshi-k/kaggle-santa-2020); 18th Davide and Felipe [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217105); 19th 1 Million Monkeys [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217327); 23rd TheoKanning [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217903); 24th DHZM [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216779); 27th Ehsan [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216425); 67th Kirderf [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221601); 3rd Coffee Candy [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/220634)
- Hungry Geese: 2nd Goosebumps [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/goosebumps-goosebumps-solution-2nd-place), [code](https://github.com/IsaiahPressman/Kaggle_Hungry_Geese); 3rd NejuMixWATORI [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/nejumixwatori-3rd-place-solution); 7th CGILAB x H2O.ai [writeup](https://www.kaggle.com/competitions/hungry-geese/discussion/263486); 9th THE GOOSE IS LOOSE [writeup](https://www.kaggle.com/competitions/hungry-geese/discussion/255931); 11th tereka's team [writeup](https://www.kaggle.com/competitions/hungry-geese/discussion/263655); 58th Kirderf [writeup](https://www.kaggle.com/competitions/hungry-geese/discussion/263130)
- Lux AI S1: 1st Toad Brigade [writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc), [code](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021); 2nd RL is all you need [writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/rl-is-all-you-need-rliayn-s-approach-online-deep-r); 4th Team Durrett [writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/team-durrett-4th-solution-team-durrett-il-from-mul), [code](https://github.com/takuwwwo/LuxAI); 5th ironbar [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293911), [code](https://github.com/ironbar/luxai); 6th nosound [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293776); 8th A.Saito [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294603); 9th vitoque [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/524509), [code](https://github.com/vitoque-git/Kaggle-luxai-Season1-Python-Framework); 11th Shihao Shao [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296306); 12th Yuri Barbashov [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296406); 16th Candidate Master [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293835); 25th IL is all you need [part 1](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293836), [part 2](https://www.kaggle.com/competitions/lux-ai-2021/discussion/295242); 34th kuto [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294003); 43rd Kirderf [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294070); 46th Bach Ngo [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294015)
- Lux AI S2: 4th flg [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/flg-flg-s-approach-deep-reinforcement-learning-wit); 7th skyramp [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/skyramp-7th-place-il-based-solution), [code](https://github.com/skyramp/luxai_season2); 31st Ern and Jack Min Ong [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/404842)
- Lux AI S3: 1st Flat Neurons [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/flat-neurons-1st-place-approach-by-flat-neurons); 2nd Frog Parade [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/frog-parade-frog-parade-s-solution), [code](https://github.com/IsaiahPressman/kaggle-lux-2024); 3rd aDg4b [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/adg4b-imitation-learning-3rd-place-solution), [code](https://github.com/w9PcJLyb/lux3-bot)
- PTCG AI Battle: Strategy-track winners including Petit Canard, [winners page](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/hackathon-winners)
- Kaggriculture: 1st M&M&P&Q [preview](https://www.kaggle.com/competitions/kaggriculture/discussion/745073), [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe), [code](https://github.com/msdsm/kaggriculture-1st-solution); 3rd DSM [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-3rd-place-dsm-solution), [code](https://github.com/seven320/kaggriculture-3rd-place-solution); 4th Farmcore [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/farmcore-a-one-pass-transformer-trained-on-what-t), [code](https://github.com/B3tMy3x/farmcore-kaggriculture)
- Orbit Wars: 1st Isaiah @ Tufa Labs [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin), [code](https://github.com/IsaiahPressman/kaggle-orbit-wars); 2nd Hober Malloc [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars), [code](https://github.com/SimJeg/orbit-wars); 3rd Felix M Neumann [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/3rd-place-ab-in-den-orbit)

**Notebooks, libraries, papers:** [Sazuma's Lux AI imitation baseline](https://www.kaggle.com/shoheiazuma/lux-ai-with-imitation-learning), [AlphaGeese baseline](https://www.kaggle.com/shoheiazuma/alphageese-baseline), [HandyRL](https://github.com/DeNA/HandyRL), [IMPALA](https://arxiv.org/abs/1802.01561).

**Competition pages:** [Halite](https://www.kaggle.com/competitions/halite), [Google Research Football](https://www.kaggle.com/competitions/google-football), [Santa 2020](https://www.kaggle.com/competitions/santa-2020), [Hungry Geese](https://www.kaggle.com/competitions/hungry-geese), [Lux AI 2021](https://www.kaggle.com/competitions/lux-ai-2021), [Lux AI Season 2](https://www.kaggle.com/competitions/lux-ai-season-2), [Lux AI Season 3](https://www.kaggle.com/competitions/lux-ai-season-3), [PTCG AI Battle](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle), [Kaggriculture](https://www.kaggle.com/competitions/kaggriculture), [Orbit Wars](https://www.kaggle.com/competitions/orbit-wars).

**Related posts:** [Halite IV](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions), [Lux AI Season 2](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions), [experience replay and offline data](/blog/machine-learning/reinforcement-learning/experience-replay-and-offline-data), [multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals). Same-wave posts: [*Lux AI Season 3*](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions), [*Orbit Wars*](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions), [*Pokémon TCG AI Battle*](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions), [*Kaggriculture*](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions), [*Maze Crawler*](/blog/machine-learning/learn-from-kaggle/kaggle-maze-crawler-solutions).

**Posts linked above.** [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work) · [The Credit Assignment Problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) · [Offline RL](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) · [Kaggle Hungry Geese](/blog/machine-learning/learn-from-kaggle/kaggle-hungry-geese-solutions) · [Lux AI Season 1 on Kaggle](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions) · [Google Research Football on Kaggle](/blog/machine-learning/learn-from-kaggle/kaggle-google-research-football-solutions) · [Kaggle Santa 2020, the Candy Cane Contest](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2020-candy-cane-solutions) · [Exploration vs. Exploitation](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension) · [Actor-Critic, A2C, and A3C](/blog/machine-learning/reinforcement-learning/actor-critic-a2c-a3c) · [Trust Region Policy Optimization](/blog/machine-learning/reinforcement-learning/trust-region-policy-optimization-trpo) · [Proximal Policy Optimization](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) · [RL for Game Playing](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago)
