---
title: "Maze Crawler on Kaggle: in a prize-less Playground, one scored BFS and a tie-break trick beat self-play RL"
date: "2026-12-09"
publishDate: "2026-12-09"
description: "Maze Crawler (May to June 2026, 459 teams, no prize) was a 1v1 race up a scrolling, fog-covered maze. A hand-written agent built on one scored BFS won by forcing factory collisions it knew it would win on energy, while a PPO self-play agent finished 3rd. This post takes apart all four published writeups, the forum shares, and the rule that decided the competition."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "maze-crawler", "rule-based-agents", "pathfinding", "self-play", "simulation"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 21
---

> **TL;DR.** Maze Crawler (submissions May 1 to June 17, 2026, ladder final by June 30; 459 teams; a Playground with no money, medals or points) is a 1v1 race up a 20-wide maze whose floor keeps falling away. Maksim Savelev won at 2006.5 with "a fully heuristic agent: no learning, no search tree": one scored, jump-aware BFS, a standard mine-and-worker economy, and one trick. When two factories collide, both die and the game goes to a tie-break on the energy of the **surviving** units, so energy inside your factory counts for nothing. He dropped a 300-energy miner behind his factory just before ramming the enemy. Genematon's PPO self-play agent finished 3rd, "comparatively weak at direct combat". **The one lesson:** read the win condition in the engine's source, not the rules page, and build your strategy on its edge case.

![Approach strip for Maze Crawler: the Rules family is lit, Search, Imitation, RL self-play and Hybrid are not](/imgs/blogs/kaggle-maze-crawler-solutions-1.webp)

The strip above is the series scoreboard: five families of game agent, one lit box per competition. By 2026 the light had moved right, with Lux AI Season 3, Orbit Wars, the Pokémon TCG AI Battle and Kaggriculture all going to self-play RL. Maze Crawler pulls it back to Rules. The winner's BFS is a search, but a pathfinder inside hand-written priorities, the same reason [Kore 2022](/blog/machine-learning/learn-from-kaggle/kaggle-kore-2022-solutions) lit Rules despite its route search.

[How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work) argued that RL wins when someone can afford to scale it. Here there was no prize at all, and a person who read the engine closely beat a large-scale RL pipeline by about 210 rating points.

## 1. The game in 60 seconds

Picture a tall strip of maze, 20 cells wide. The left and right halves mirror each other, split by a fixed wall with a few doors. Each player starts with one **factory** near the bottom, on opposite halves. Every few turns the bottom row falls away, taking anything on it. Lose your factory and you lose.

![Game card: a redrawn Maze Crawler board with the mirrored halves, the fixed middle wall with two doors, both factories near the bottom, units, crystals, a mining node, a mine, fog and the scrolling south boundary](/imgs/blogs/kaggle-maze-crawler-solutions-2.webp)

Look at the bottom strip first: that is the clock. Then look at the factory's two ways to move, because the game is about how fast that one piece climbs.

- The **factory** moves one cell every 2 turns and can **jump** 2 cells over walls once every 20 turns. It has no energy cap and builds units north of itself, one every 10 turns.
- A **scout** (50 energy) moves every turn and sees 5 cells: your eyes.
- A **worker** (200) builds or removes a wall for 100: your shovel.
- A **miner** (300) can `TRANSFORM` on a mining node into a **mine** making 50 energy per turn, capped at 1,000: your bank.

Every robot pays 1 energy per turn. Robots ending a turn on one cell fight regardless of owner: factory beats miner beats worker beats scout, and equal types destroy each other. Crystals (10 to 50 energy) sit on 6% of cells, mining nodes on 3%. Fog hides what your units cannot see, though seen walls are remembered. The engine generates each row with Eller's algorithm on the left half and mirrors it.

The game ends when a factory falls off the bottom, when the two factories collide, or at step 500. At step 500, or if both factories die on the same turn, a **tie-break cascade** decides: more total energy, then more units, then a draw.

As a decision problem it is a two-player, partially observed Markov game. The observation is the fogged slice of the board plus remembered walls; the action is a dictionary from each robot's ID to a string such as `NORTH`, `JUMP_WEST`, `BUILD_MINER` or `TRANSFORM`; the reward is win, loss or draw. The public `kaggle-environments` package gives each call a 3 second `actTimeout` (that version postdates the competition, but matches the mid-competition rules).

## 2. What made it hard: a floor that speeds up, and a tie-break with a trap

The first deciding rule is the scroll.

![Line chart: the scroll speed in rows per turn rises from 0.10 at step 0 to 0.50 at step 450 and stays there, meeting the flat 0.5 line for a factory walking straight north; walking plus one jump every 20 turns is 0.6](/imgs/blogs/kaggle-maze-crawler-solutions-3.webp)

Follow the rising line to where it touches the flat one at step 450. After a [May 18 update](https://www.kaggle.com/competitions/maze-crawler/discussion/701583), the floor advanced every 10 turns at the start and every 2 turns from step 450. A factory walks at most 0.5 rows per turn, so from step 450 the floor moves as fast as it can walk and every detour costs slack you never get back. Jumps add at most 2 rows per 20 turns, which is why every top writeup builds jump timing into pathfinding. The engine's formula gives about 116 rows of floor lost per game. (The original rules page said every 4 turns down to every turn by step 400; the update replaced that, and this post uses the new values.)

So the early meta was pure speed. On May 21 Nicolas Bridelance [shared a "Jump-Preferred BFS"](https://www.kaggle.com/competitions/maze-crawler/discussion/702108) sitting in the top five at 1223. From 29 replays of top players he found that "zero top players build workers, miners, or do any mining" and that the only unit worth building was one scout.

The second rule hides a trap.

![Two-panel worked example: at step 500 the factory's energy counts and 900 beats 500; in a factory collision both factories are destroyed, so 841 energy inside a factory becomes 0 and loses, while a 300-energy miner dropped just before contact survives and wins](/imgs/blogs/kaggle-maze-crawler-solutions-4.webp)

Compare the two panels. At step 500 both factories are alive, so the energy inside them counts and the biggest bank wins. In a collision, the engine removes both factories *before* `_resolve_tiebreak` sums energy over the robots left. On May 26 the eventual winner [posted this exact surprise](https://www.kaggle.com/competitions/maze-crawler/discussion/702770): he lost a collision holding 841 energy against 502. The answer: "All your energy was in your factory, which is removed, so you have 0 energy", while the opponent still had a scout alive.

Two tie-breaks share one name. Survive to step 500 and the biggest factory bank wins. Collide early and whoever has more energy *outside* the factory wins. The winner's combat layer comes from that one line of code.

Ratings moved on wins and losses only, and only each team's latest two submissions counted. With no medals on offer, [the field stayed small](https://www.kaggle.com/competitions/maze-crawler/discussion/696453).

## 3. The scorecard

The final board comes from Kaggle's API. Ratings start at μ = 600; the median team finished at 695.2 and 73 teams passed 1,000.

| Rank | Team | Rating | Family | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | Maksim Savelev | 2006.5 | Rules | Scored jump-aware BFS; node mines + late worker; forced collisions with a miner dropped behind | [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-1st-place-preliminary-solution-wr) |
| 2 | bunterrrrr | 1953.4 | Rules (per 1st) | Combat-first miner drop, no scouts, no node mining | no writeup |
| 3 | Genematon | 1796.4 | RL self-play | JAX port, cloning from replays, PPO self-play | [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-3rd-place-solution-writeup) |
| 4 | putiye | 1573.1 | ? | | no writeup |
| 5 | superpig | 1528.2 | ? | | no writeup |
| 6 | NT | 1513.2 | ? | | no writeup |
| 7 | Davide Stenner | 1502.3 | Rules | Hungarian unit-to-target matching, space-time reservations | [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/7th-place-global-task-optimization-hungarian-mat) |
| 8 | Takahiro Matsumoto | 1436.9 | ? | | no writeup |
| 9 | Hazy Maze Crawler | 1433.7 | ? | | no writeup |
| 10 | Michael Pershin | 1408.6 | ? | | no writeup |
| 12 | Henry Solberg | 1382.3 | Rules | Closed-form rules + exact dig-or-die DP; mine patrol chain | [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/5th-place-a-rules-based-bot-without-much-search) |

Four solution writeups exist, all covered here. One rank needs correcting: Henry Solberg posted on June 17 as "5th Place", retitled it "now 7th" during the evaluation run, and finished 12th. The series' source bank calls it the 5th-place writeup; this post uses the final rank. Seven of the top ten published nothing; 2nd place is described only by the winner, and labelled so.

## 4. The winning solution, explained

Maksim Savelev's [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-1st-place-preliminary-solution-wr) stacks three layers: movement, economy, combat. He started with heavy AI help, found the LLM "interprets very poorly" on spatial tasks, and restarted by hand with a [head-to-head notebook](https://www.kaggle.com/code/quatlify/head-to-head-comparing-maze-agents) for studying cause and effect.

### 4.1 Movement: one BFS, steered only by its score

A breadth-first search from the factory records, for every reachable cell, the arrival time, the jump cooldown on arrival, the **first move** toward it, and whether the route jumped. It then scores every cell and plays the first move toward the best.

Two details matter. The search expands jump edges too, and when two routes reach a cell it keeps the better-*scoring* one, not the shorter. And the main score term is `sbd`, "steps before death": ticks until the floor reaches that row, judged at the **arrival** tick, not now.

![Toy 6x6 maze, two panels: with the jump ready, the BFS picks the cell scored 17 and the first move is JUMP_NORTH over the wall; with the jump cooling for 12 turns, the best cell scores 11 and the first move is EAST around the wall](/imgs/blogs/kaggle-maze-crawler-solutions-5.webp)

Same maze, same score formula; only the jump cooldown differs. With the jump ready, the best target is straight up, over the wall. With it cooling, walking around to the east wins. No rule says "jump here"; the score decides. An illustrative toy written for this post (not the winner's code):

```python
# Illustrative toy, not the winner's code. first_move_bfs expands walk edges
# (2 ticks) and jump edges (1 tick, re-arms in 20), keeping the better-scoring
# entry when a cell is reached twice.
SOUTH_ROW, SCROLL_EVERY = -1, 4
EDGE_COLS, EDGE_PENALTY = {0, 5}, 6.0

def sbd(row, ticks):             # steps before death, judged at arrival
    return (row - SOUTH_ROW) * SCROLL_EVERY - ticks

def score(cell, entry):          # entry = (arrival_ticks, jump_cd, first_move, jumped)
    c, r = cell
    return sbd(r, entry[0]) - (EDGE_PENALTY if c in EDGE_COLS else 0)

for jcd in (0, 12):
    best = first_move_bfs((2, 0), jcd)
    top = sorted(((score(k, v), k, v[2]) for k, v in best.items() if v[2]), reverse=True)[:3]
    print(f"jump_cd={jcd:>2}:", ", ".join(f"cell {k} score {s:.0f} via {m}" for s, k, m in top))
```

```console
jump_cd= 0: cell (2, 5) score 17 via JUMP_NORTH, cell (3, 5) score 15 via EAST, cell (2, 4) score 15 via JUMP_NORTH
jump_cd=12: cell (3, 5) score 11 via EAST, cell (4, 5) score 10 via EAST, cell (2, 5) score 9 via EAST
```

The winner's point is reuse: "movement is entirely a function of the score formula, so I can shape behavior just by adding terms." The same BFS explores, approaches a node and chases the enemy. Two base terms: an **edge penalty**, because the outer columns pin you against the wall as the floor rises; and a one-time **crossing bonus** (`CROSS_BONUS = 40.0`) that pulls the factory through a door into the enemy's half, then switches off. Mirror symmetry *predicts* unseen walls without ever overwriting observed ones, avoiding phantom walls at the doors.

### 4.2 Economy: the standard recipe, held by thresholds

The second layer is what he calls "the 'standard' top approach", so by June the factory-solo meta had flipped; a [June 3 forum post](https://www.kaggle.com/competitions/maze-crawler/discussion/704125) put the top-versus-middle gap in final factory energy at "multiple orders of magnitude".

The priority is **node > BFS**. If a visible node will still have 30 steps of slack on arrival (`MIN_NODE_SBD = 30`), the factory goes there, builds a miner, the miner becomes a mine, and the factory sits on it. A fresh mine repays the miner's 300 in 6 turns at 50 per turn. Late on, a **worker** clears walls to the north so the factory keeps climbing where plain BFS is stuck.

![Timeline from step 0 to 500 showing the winner's thresholds: explore only until 35, hunt logic after, no new mines after 350, survival worker from 400, floor at full speed at 450, and an ENERGY_CAP latch at 3,000 energy that can fire at any time](/imgs/blogs/kaggle-maze-crawler-solutions-6.webp)

Read it as one game. Steps 0 to 35 are exploration only (`ENEMY_LOGIC_START`). No new mines after 350; the survival worker from 400. The floating latch is `ENERGY_CAP = 3000`: once crossed, the agent "permanently stops caring about nodes and commits to finding the enemy", since it already has enough to win the tie-break.

### 4.3 Combat: force the tie-break you know you will win

This is the layer he credits for first place. Most strong bots "farm as much energy as possible, then win the tiebreak once the game runs long". His treats the collision "as an active objective", with two sub-goals.

**Find the enemy.** When the enemy was seen but is unreachable, or lost, an enemy-column bonus (`ENEMY_COL_BONUS = 15.0`) drifts the factory toward that column and switches off on arrival. When the enemy is reachable, priority becomes **enemy > node > BFS**. Scouts do the looking: they spawn right after a jump, when the factory pauses anyway, and fan out across the half opposite their spawn. Each is also a small packet of energy that survives a collision.

**Have more energy at impact.** The miner is the biggest unit at 300, so "dropping a miner next to the factory just before a collision is the single strongest tiebreak swing". It fires when the enemy is visible within Manhattan distance 5 (`TIEBREAK_DIST = 5`), the build cooldown is ready, no live miner already counts, and 50 energy stays spare.

![Board close-up: the factory advances east toward the enemy inside a Manhattan radius of 5, a 300-energy miner is dropped on the cell the factory just left, a floor line two rows below marks the lookahead rule, and an inset shows the factory swapping with or waiting for its own miner](/imgs/blogs/kaggle-maze-crawler-solutions-7.webp)

Look where the miner lands: on the cell the factory just left. Dropped **behind the advance**, it is never run over as the factory pushes on. And a **lookahead** treats a miner the floor will take within 2 ticks as already dead, so a replacement is built before the worst case, miner and collision on the same tick, can happen.

The trick converts energy that would vanish into energy that survives. Poured into a miner one cell away, 300 of the factory's worthless bank becomes the deciding number.

**Own-unit safety.** Crush rules ignore ownership, so scouts reserve their next cells and never step into each other or the factory's path. When the factory would step onto its own miner they swap; a freshly built miner still on move cooldown makes the factory wait one tick instead.

**Tunability.** Every behaviour is a score term or a named constant. He will not chase an enemy the floor is about to eat, and since walking down is safer than jumping down, the bar is 12 steps of slack on foot (`ENEMY_LOW_SBD_WALK`) and 23 by jump (`ENEMY_LOW_SBD_JUMP`).

## 5. Runners-up and the best contrasting approach

### 5.1 2nd, bunterrrrr: the near-mirror (no writeup)

Everything here is the winner's account. He tuned against "the standard energy-farming solutions", aiming for about 95% wins, and did not expect anyone else to build the same idea. bunterrrrr did: "same combat-first, miner-drop core", without scouts or node mining.

![Bar chart of the final top 12 ratings with family colours: 1st 2006.5 and 2nd 1953.4 are 53.1 apart, 3rd 1796.4 is 157.0 further back, and the rest cluster between 1573.1 and 1382.3](/imgs/blogs/kaggle-maze-crawler-solutions-8.webp)

The two orange bars at the top are the story: two collision bots 53.1 apart, then 157.0 down to the RL agent, then the pack. In the mirror match, two of the winner's choices cost games. bunterrrrr dropped its miner later, and since every robot pays 1 energy per turn, an early miner bleeds value during the approach. And he had removed "leave the mine when the enemy is visible", which he says he "should have kept". He estimates the matchup at about 53/47 without having counted.

### 5.2 3rd, Genematon: the RL agent and the best contrast

Daniel Bekker's [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-3rd-place-solution-writeup) is the learned agent in a competition rules won. Genematon's experimental platform handled "the behavioral-cloning bootstrap, the reward, the PPO training, and the self-play"; his team supplied cloning data and wrote a fast JAX port of the game with LLM help.

![Pipeline: Kaggle's daily episode datasets feed behaviour cloning, which starts PPO self-play against past checkpoints with a win reward plus small energy shaping, trained on a fast JAX port of the game, producing a small CNN plus scalar-state network that is strong at the energy game and weak at combat](/imgs/blogs/kaggle-maze-crawler-solutions-9.webp)

Follow the flow to the outcome bubble on the right. Each stage is a technique the series has met before:

- **Fast simulator:** the JAX port, "the foundation everything else rests on".
- **Cloning bootstrap:** Kaggle's [daily episode datasets](https://www.kaggle.com/competitions/maze-crawler/discussion/701822) gave PPO "a competent place to begin", [learning from fixed data](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) as a warm start.
- **[PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) self-play** against past checkpoints, first "to reliably survive and then to win".
- **Minimal reward:** the win, plus "a small, dense shaping term tied to in-game energy", because one signal per 500-step game is the [credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) at its worst. "Several of the reward 'improvements' were really just removals."
- **Small model:** a CNN over the board plus a scalar pathway for resources, timers and counts.

It "survives almost every match and banks energy up to the practical ceiling". What it missed is the competition's most instructive sentence: "the self-play pool was fairly homogeneous, so the training loop never forced the agent to become a strong fighter; energy play was enough to win against its own lineage. Against the field, the top solutions exploited exactly that gap."

Set that beside section 2. A factory bank wins at step 500 and is worth zero in a collision. A population that never rams never discovers the second tie-break, and the two bots above it lived on exactly that. His fix is the [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z) league: opponents trained to attack the main agent's blind spots. [Multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) explains why a homogeneous pool collapses onto one strategy.

### 5.3 7th, Davide Stenner: global assignment and space-time reservations

Davide Stenner's [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/7th-place-global-task-optimization-hungarian-mat) is about coordination. Fog on one half is filled from the mirrored half. Objectives (crystals, nodes, breaches) are assigned globally so each unit gets "a single, distinct target", using the Hungarian algorithm ([Kuhn, 1955](https://doi.org/10.1002/nav.3800020109)) for the lowest total cost. Units then plan in priority order, each reserving tiles "for the exact future turns it will occupy them", the reservation table of cooperative pathfinding ([Silver, 2005](https://cdn.aaai.org/AIIDE/2005/AIIDE05-020.pdf)).

![Two panels: a 3 by 4 cost matrix where the Hungarian assignment picks 3 + 2 + 3 = 8, and a corridor where a high-priority unit stamps its tiles with turns t+1 to t+3 so a low-priority unit waits](/imgs/blogs/kaggle-maze-crawler-solutions-10.webp)

The left panel shows why assignment beats nearest-first: two scouts chasing the same crystal do not just waste a trip, they destroy each other. The right panel is the reservation table in a one-cell corridor. Traffic rules finish the bot: idle units step aside from bottlenecks, a boxed-in factory deliberately crushes a low-tier teammate rather than stall, and late in the game every unit abandons collection and heads north.

### 5.4 12th (titled 5th), Henry Solberg: exact maths where heuristics killed

Henry Solberg's [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/5th-place-a-rules-based-bot-without-much-search) is candid about process. After policy and exhaustive search on a buggy simulator, he rewrote everything as rules, with Claude writing the code through Claude Code and the strategy his own: "a handful of closed-form rules evaluated every turn, plus two exact dynamic-programs for the parts where 'close enough' gets you killed." The code is attached to the writeup.

![Two panels: a mine's stored energy rises 50 per turn to its 1,000 cap at turn 20 and then wastes; a filmstrip of the factory's set of safe future states shrinking from 10 to 5 to 0 cells as the floor rises, at which point the worker digs a tunnel](/imgs/blogs/kaggle-maze-crawler-solutions-11.webp)

Left panel: a mine caps at 1,000 after 20 turns, so the intuitive plan to "hang back and slurp it all up late" wastes everything past the cap. A **patrol chain** revisiting each mine about every 20 turns strictly beats waiting; since the factory drains a mine in one turn, the patrol is an exact ordering over a few nearby mines, scored against scroll deadlines.

Right panel: the **dig-or-die DP**, a forward reachability set over (cell, can-move, next-jump-time) states under the engine's exact rules, where a state survives only if its row clears the next boundary. The tunnel fires only when the set empties. Every heuristic "boxed in" trigger had produced false positives that wrecked the economy. A second exact core, a **Dijkstra escape planner** over walking, wall-building, tunnelling and jumps, counts surviving to step 500 at scroll pace as a win.

Three engine facts worth stealing: `TRANSFER` is lossless and the factory has no cap, so an idle scout walks home and hands back its energy before the floor erases it; an enemy mine at column c proves a node at column `W-1-c` on your half; and the factory crushing its own fresh units was his biggest early bug. His process: every flagged death was replayed through the current bot, fixed at the first divergent decision, and frozen as a regression fixture, 13 by the end. The last bug was nondeterminism: the engine builds the mines dict from a set of strings whose order varies with Python's hash randomisation, silently changing tie-breaks until he sorted at the point of use.

### 5.5 The rest of the top ten

putiye (4th), superpig (5th), NT (6th), Takahiro Matsumoto (8th), Hazy Maze Crawler (9th) and Michael Pershin (10th) published no writeup; their methods are unknown.

## 6. Every other writeup and forum share

The four writeups above are all that Kaggle lists. Three forum posts carried the competition's public knowledge.

![Bar chart of seven strategy variants tested against a jump-preferred BFS baseline in May, all losing: proactive workers 18%, forced jumps 24%, crystal routing 26%, walk-first BFS, no scout and multiple scouts 32% each, miners plus transfers 36%, against a 50% break-even line](/imgs/blogs/kaggle-maze-crawler-solutions-12.webp)

- **Nicolas Bridelance, ["Jump-Preferred BFS"](https://www.kaggle.com/competitions/maze-crawler/discussion/702108)** ([notebook](https://www.kaggle.com/code/nbridelancetb/top-2-maze-crawler-jump-preferred-bfs-lb-1223)): about 370 lines of rules. Expand jumps before walks when ready (2 cells in 1 turn against 1 cell per 2 turns: 4 times the speed, every 20 turns), infer mirrored walls, and treat fog as open. Every bar sits below 50%: in May, workers won 18% and an economy 36% against his baseline. The bot finished 89th. That is the meta moving: the economy that lost in May was standard by June, and the forced collision beat both.
- **Jiayi Du, ["Meta-lessons"](https://www.kaggle.com/competitions/maze-crawler/discussion/704125)** (39th): pure process. In replay data, `env.steps[t].action` is the action that *produced* observation t; one mined rule fell from 0.91 to 0.135 precision once fixed. Two identical bots swung between z = +2.74 and +0.61, so he required 160 games and z ≥ 1.7. One candidate scored z = −0.25 against his main bot and +1.94 against a public one, so he gated on three baselines. Removing a bad default beat adding a mechanism. Keep a known-good "refloor" version ready. A high self-play draw rate usually means two copies deadlocked by mirroring.
- **The winner's ["Strange tiebreak"](https://www.kaggle.com/competitions/maze-crawler/discussion/702770)** thread from section 2, which he later "remembered" as the win condition.

The public notebooks followed the leaderboard's path: Kaggle's [Getting Started](https://www.kaggle.com/code/bovard/getting-started-with-maze-crawler), a [worker wall-removal agent](https://www.kaggle.com/code/tuannm3812/maze-crawler-worker-wall-removal-agent), a ["Worker + BFS" baseline](https://www.kaggle.com/code/lightningv08/worker-bfs-baseline-lb-1100-maze-crawler) and a [symmetry trick](https://www.kaggle.com/code/oskarseweryn/maze-crawler-symmetry-trick). Count: 4 writeups found, all covered, plus 3 forum posts.

## 7. Who used what

![Technique matrix with 6 teams as columns and 12 techniques as rows: jump-aware BFS, mirror inference, optimistic fog, scouts, node economy, wall carving, forced collision with miner drop, own-unit collision avoidance, Hungarian assignment, exact survival planner, late-game run north, learned policy; filled, ring and question-mark cells; 3 of 10 top teams published writeups](/imgs/blogs/kaggle-maze-crawler-solutions-13.webp)

Read across the "forced factory collision" row: filled only for 1st and 2nd, a ring for the RL agent. That row is the top gap on the leaderboard. Rows filled almost everywhere (jump-aware pathfinding, mirror inference, not crushing your own units) were table stakes by June. Question marks are things a team did not write down, not failures. Top 10: 3 of 10 teams published a writeup.

## 8. What did not work

- **Anything that stopped the factory in May** (Bridelance): "Every turn spent NOT moving the factory north is a turn closer to death."
- **Homogeneous self-play** (Genematon): learned the energy game, never learned to fight.
- **Reward terms beyond the win** (Genematon): removed as misaligned, [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law) in miniature.
- **Heuristic "boxed in" triggers, a fourth mine, a second early scout, anti-oscillation hysteresis** (Solberg): all net losses. The second scout "looked good on the tuned seed set, lost hard on a fresh one".
- **An early tie-break miner, and dropping "leave the mine"** (Savelev): both cost games in the mirror match.
- **Letting an LLM own the strategy** (Solberg, Savelev): both restarted with tighter human control.
- **Small evaluations** (Genematon, Jiayi Du): 80 paired games sat inside the noise.

## 9. Lessons that transfer

1. **The win condition lives in the source.** The rules said "total energy across all robots"; the engine counts it after removing dead factories. The winner lost to that gap, then built on it. ([Savelev](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-1st-place-preliminary-solution-wr))
2. **One search, many behaviours.** One scored BFS served exploration, economy and pursuit; new behaviour meant a new score term, which keeps a hand-written bot tunable.
3. **Self-play learns only what its opponents force.** The RL agent mastered one tie-break and never met the other. ([Genematon](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-3rd-place-solution-writeup))
4. **Be exact where a mistake is fatal.** Closed-form rules for most choices, a DP only for survival. ([Solberg](https://www.kaggle.com/competitions/maze-crawler/writeups/5th-place-a-rules-based-bot-without-much-search))
5. **The meta moves under you.** A top-five bot in May finished 89th. ([Bridelance](https://www.kaggle.com/competitions/maze-crawler/discussion/702108))
6. **Small fields still need statistics.** Self-play evaluation is noisier than it feels. ([Jiayi Du](https://www.kaggle.com/competitions/maze-crawler/discussion/704125))

**If you enter a competition like this:**

- Read the environment's source for every end-of-game path and write down what each counts.
- Build one pathfinder with a score function first; make strategy a set of score terms and named thresholds.
- Exploit every symmetry the generator gives you.
- Deconflict your own units before worrying about the enemy's.
- Turn each inspected loss into a regression fixture; evaluate on held-out seeds against several baselines.
- Keep a known-good submission ready, since only the latest two count.
- If you train RL, add an opponent whose only job is to attack your agent's favourite plan.

This wave's siblings, [*Lux AI Season 3*](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions), [*Orbit Wars*](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions), [*Pokémon TCG AI Battle*](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions) and [*Kaggriculture*](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions), show what changes when the prize is real and RL can be scaled; [*Imitation learning from replays*](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays) follows Genematon's bootstrap across competitions. For older rules-era wins see [Halite IV](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions) and [Lux AI Season 2](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions).

## References

**Competition**

- [Maze Crawler: overview and rules](https://www.kaggle.com/competitions/maze-crawler/overview)
- [Maze Crawler: final leaderboard](https://www.kaggle.com/competitions/maze-crawler/leaderboard)
- [Competition Updates (May 18 rule changes)](https://www.kaggle.com/competitions/maze-crawler/discussion/701583)
- [Daily Episodes Datasets](https://www.kaggle.com/competitions/maze-crawler/discussion/701822)
- [No medals or points? (Kaggle on Playground simulations)](https://www.kaggle.com/competitions/maze-crawler/discussion/696453)
- [kaggle-environments](https://github.com/Kaggle/kaggle-environments) (`crawl` environment, version 1.33.3 read)

**Solution writeups, by final rank**

1. [Maksim Savelev, 1st](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-1st-place-preliminary-solution-wr)
2. bunterrrrr, 2nd: no writeup
3. [Genematon (Daniel Bekker), 3rd](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-3rd-place-solution-writeup)
4. [Davide Stenner, 7th](https://www.kaggle.com/competitions/maze-crawler/writeups/7th-place-global-task-optimization-hungarian-mat)
5. [Henry Solberg, 12th (posted as 5th)](https://www.kaggle.com/competitions/maze-crawler/writeups/5th-place-a-rules-based-bot-without-much-search)

**Forum posts and notebooks**

- [Bridelance: Jump-Preferred BFS](https://www.kaggle.com/competitions/maze-crawler/discussion/702108) and [notebook](https://www.kaggle.com/code/nbridelancetb/top-2-maze-crawler-jump-preferred-bfs-lb-1223)
- [Jiayi Du: Meta-lessons](https://www.kaggle.com/competitions/maze-crawler/discussion/704125)
- [Savelev: Strange tiebreak](https://www.kaggle.com/competitions/maze-crawler/discussion/702770)
- [Savelev: Head to head comparing maze agents](https://www.kaggle.com/code/quatlify/head-to-head-comparing-maze-agents)
- [Getting Started with Maze Crawler](https://www.kaggle.com/code/bovard/getting-started-with-maze-crawler)
- [Worker Wall-Removal Agent](https://www.kaggle.com/code/tuannm3812/maze-crawler-worker-wall-removal-agent)
- [Worker + BFS Baseline](https://www.kaggle.com/code/lightningv08/worker-bfs-baseline-lb-1100-maze-crawler)
- [Symmetry Trick](https://www.kaggle.com/code/oskarseweryn/maze-crawler-symmetry-trick)

**Papers**

- Kuhn (1955). [The Hungarian method for the assignment problem](https://doi.org/10.1002/nav.3800020109).
- Silver (2005). [Cooperative pathfinding](https://cdn.aaai.org/AIIDE/2005/AIIDE05-020.pdf). AIIDE.
- Schulman et al. (2017). [Proximal policy optimization algorithms](https://arxiv.org/abs/1707.06347).
- Vinyals et al. (2019). [Grandmaster level in StarCraft II using multi-agent reinforcement learning](https://www.nature.com/articles/s41586-019-1724-z). Nature.

**Posts linked above.** [Kore 2022 on Kaggle](/blog/machine-learning/learn-from-kaggle/kaggle-kore-2022-solutions) · [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work) · [Offline RL](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) · [Proximal Policy Optimization](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) · [The Credit Assignment Problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) · [Multi-Agent RL](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) · [Reward Hacking and Goodhart's Law](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law) · [Halite IV on Kaggle](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions) · [Lux AI Season 2 on Kaggle](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions)

**Posts linked above.** [Lux S3](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions) · [Orbit Wars](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions) · [PTCG](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions) · [Kaggriculture](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions) · [Imitation](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays)
