---
title: "Maze Crawler on Kaggle: in a prize-less Playground, one scored BFS and a tie-break trick beat self-play RL"
date: "2026-12-09"
publishDate: "2026-12-09"
description: "Maze Crawler (May to June 2026, 459 teams, no prize) was a 1v1 race up a scrolling, fog-covered maze. A hand-written agent built on one scored BFS won by forcing factory collisions it knew it would win on energy, while a PPO self-play agent finished 3rd. This post takes apart all four published writeups, seven public repositories, 310 replays, and the rule that decided the competition."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "maze-crawler", "rule-based-agents", "pathfinding", "self-play", "simulation"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 45
---

> **TL;DR.** Maze Crawler (submissions May 1 to June 17, 2026, ladder final by June 30; 459 teams; a Playground with no money, medals or points) is a 1v1 race up a 20-wide maze whose floor keeps falling away. Maksim Savelev won at 2006.5 with "a fully heuristic agent: no learning, no search tree": one scored, jump-aware BFS, a standard mine-and-worker economy, and one trick. When two factories collide, both die and the game goes to a tie-break on the energy of the **surviving** units, so energy inside your factory counts for nothing. He dropped a 300-energy miner behind his factory just before ramming the enemy. Genematon's PPO self-play agent finished 3rd: replays show it winning 86% of games against the field and 15% against the two bots that ram. **The one lesson:** read the win condition in the engine's source, not the rules page, and build your strategy on its edge case.

![Approach strip for Maze Crawler: the Rules family is lit, Search, Imitation, RL self-play and Hybrid are not](/imgs/blogs/kaggle-maze-crawler-solutions-1.webp)

The strip above is the series scoreboard: five families of game agent, one lit box per competition. By 2026 the light had moved right, with Lux AI Season 3, Orbit Wars, the Pokémon TCG AI Battle and Kaggriculture all going to self-play RL. Maze Crawler pulls it back to Rules. The winner's BFS is a search, but a pathfinder inside hand-written priorities, the same reason [Kore 2022](/blog/machine-learning/learn-from-kaggle/kaggle-kore-2022-solutions) lit Rules despite its route search.

[How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work) argued that RL wins when someone can afford to scale it. Here there was no prize at all, and a person who read the engine closely beat a large-scale RL pipeline by about 210 rating points.

## 1. The game in 60 seconds

Picture a tall strip of maze, 20 cells wide. The left and right halves mirror each other, split by a fixed wall with a few doors. Each player starts with one **factory** near the bottom, on opposite halves. Every few turns the bottom row falls away, taking anything on it. Lose your factory and you lose.

![Game card: a redrawn Maze Crawler board with the mirrored halves, the fixed middle wall with two doors, both factories near the bottom, units, crystals, a mining node, a mine, fog and the scrolling south boundary](/imgs/blogs/kaggle-maze-crawler-solutions-2.webp)


- The **factory** moves one cell every 2 turns and can **jump** 2 cells over walls once every 20 turns. It has no energy cap and builds units on a neighbouring cell (north by default), one every 10 turns.
- A **scout** (50 energy) moves every turn and sees 5 cells: your eyes.
- A **worker** (200) builds or removes a wall for 100: your shovel.
- A **miner** (300) can `TRANSFORM` on a mining node into a **mine** making 50 energy per turn, capped at 1,000: your bank.

Every robot pays 1 energy per turn. Robots ending a turn on one cell fight regardless of owner: factory beats miner beats worker beats scout, and equal types destroy each other. Crystals (10 to 50 energy) sit on 6% of cells, mining nodes on 3%. Fog hides what your units cannot see, though seen walls are remembered. The engine generates each row with Eller's algorithm on the left half and mirrors it.

The game ends when a factory falls off the board, when the two factories collide, or at step 500. At step 500, or if both factories die on the same turn, a **tie-break cascade** decides: more total energy, then more units, then a draw.

As a decision problem it is a two-player, partially observed Markov game. The observation is the fogged slice of the board plus remembered walls; the action is a dictionary from each robot's ID to a string such as `NORTH`, `JUMP_WEST`, `BUILD_MINER` or `TRANSFORM`; the reward is win, loss or draw. The [public engine](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/crawl/crawl.py) gives each call a 3 second `actTimeout`.

## 2. What made it hard: a floor that speeds up, and a tie-break with a trap

### 2.1 The clock

The first deciding rule is the scroll.

![Step chart: the floor speeds up from 0.10 rows per turn to 0.50 from step 422, where it equals a factory walking north; walking plus one jump every 20 turns gives 0.55, and a factory that waits until its cooldown reads zero manages only 0.33](/imgs/blogs/kaggle-maze-crawler-solutions-14.webp)

Follow the red staircase to where it meets the solid blue line. After a [May 18 update](https://www.kaggle.com/competitions/maze-crawler/discussion/701583), the floor advanced every 10 turns at the start and every 2 turns by the end. The nominal ramp finishes at step 450, but the engine rounds the interval, so it is already 2 from step 422. A factory walks at most 0.5 rows per turn, so from there every detour costs slack you never get back. The formula gives about 116 rows of floor lost per game.

The jump helps less than it looks. It covers 2 cells, but it uses up the same 2-turn movement slot as a step. In 20 turns a factory has ten slots: nine steps and one jump make 11 rows, against 10 for walking. That is 0.55 rows per turn, one extra row per jump. The real value of a jump is going *through* a wall that would otherwise cost a long detour, which is why every top writeup builds jump timing into pathfinding.

The grey line is a bug worth knowing. The engine lowers all cooldowns *before* it reads actions, so a factory that sees a cooldown of 1 may already move. An agent that waits to see 0 moves every third turn, and the floor matches its walking speed from step 366. The author of the [KapaSique repo](https://github.com/KapaSique/maze-crawler) found this in their own early bots. The sample agent in the winner's own [head-to-head notebook](https://www.kaggle.com/code/quatlify/head-to-head-comparing-maze-agents) has the same gate (`if move_cd > 0: return IDLE`); whether his final bot kept it is not published.

The early meta was pure speed. On May 21 Nicolas Bridelance [shared a "Jump-Preferred BFS"](https://www.kaggle.com/competitions/maze-crawler/discussion/702108) sitting in the top five at 1223. From 29 replays of top players he found that "zero top players build workers, miners, or do any mining" and that the only unit worth building was one scout.

### 2.2 The tie-break

The second rule hides a trap.

![Two-panel worked example: at step 500 the factory's energy counts and 900 beats 500; in a factory collision both factories are destroyed, so 841 energy inside a factory becomes 0 and loses, while a 300-energy miner dropped just before contact survives and wins](/imgs/blogs/kaggle-maze-crawler-solutions-4.webp)

Compare the two panels. At step 500 both factories are alive, so the energy inside them counts and the biggest bank wins. In a collision, the engine removes both factories *before* it sums energy over the robots left. This is the core of [`_resolve_tiebreak`](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/crawl/crawl.py) (Apache 2.0, docstring removed, unchanged otherwise):

```python
def _resolve_tiebreak(robots):
    energy = [0, 0]
    units = [0, 0]
    for r in robots.values():
        energy[r["owner"]] += r["energy"]
        units[r["owner"]] += 1
    if energy[0] != energy[1]:
        return (1, -1) if energy[0] > energy[1] else (-1, 1)
    if units[0] != units[1]:
        return (1, -1) if units[0] > units[1] else (-1, 1)
    return (0.5, 0.5)
```

The function is innocent. The trap is what the caller passes in: `robots` after Phase 4 of the turn has deleted both factories. Notice also what is never in `robots`: a **mine**. A miner that transforms leaves the robot list, so energy stored in a mine counts for nothing until a robot collects it.

On May 26 the eventual winner [posted this exact surprise](https://www.kaggle.com/competitions/maze-crawler/discussion/702770): he lost a collision holding 841 energy against 502. The answer: "All your energy was in your factory, which is removed, so you have 0 energy", while the opponent still had a scout alive.

Two tie-breaks share one name. Survive to step 500 and the biggest factory bank wins. Collide early and whoever has more energy *outside* the factory wins. The winner's combat layer comes from that difference.

Ratings moved on wins and losses only, and only each team's latest two submissions counted. With no medals on offer, [the field stayed small](https://www.kaggle.com/competitions/maze-crawler/discussion/696453).

## 3. The scorecard

The final board comes from Kaggle's API. Ratings start at μ = 600; the median team finished at 695.2 and 73 teams passed 1,000.

| Rank | Team | Rating | Family | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | Maksim Savelev | 2006.5 | Rules | Scored jump-aware BFS; node mines; forced collisions with a miner dropped behind | [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-1st-place-preliminary-solution-wr) |
| 2 | bunterrrrr | 1953.4 | Rules (per 1st) | Combat-first miner drop, no scouts, no mines | no writeup; replays |
| 3 | Genematon | 1796.4 | RL self-play | JAX port, cloning from replays, PPO self-play | [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-3rd-place-solution-writeup) |
| 4 | putiye | 1573.1 | ? | Mine economy (replays) | no writeup |
| 5 | superpig | 1528.2 | ? | Late, small mine economy without scouts (replays) | no writeup |
| 6 | NT | 1513.2 | ? | Many workers and mines (replays) | no writeup |
| 7 | Davide Stenner | 1502.3 | Rules | Global unit-to-target matching, space-time reservations | [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/7th-place-global-task-optimization-hungarian-mat) |
| 8 | Takahiro Matsumoto | 1436.9 | ? | Scouts plus mines (replays) | no writeup |
| 9 | Hazy Maze Crawler | 1433.7 | ? | Scouts plus mines (replays) | no writeup |
| 10 | Michael Pershin | 1408.6 | ? | Scouts plus mines (replays) | no writeup |
| 12 | Henry Solberg | 1382.3 | Rules | Closed-form rules + exact dig-or-die DP; mine patrol chain | [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/5th-place-a-rules-based-bot-without-much-search) |

Four solution writeups exist, all covered here. One rank needs correcting: Henry Solberg posted on June 17 as "5th Place", retitled it "now 7th" during the evaluation run, and finished 12th. Seven of the top ten published nothing.

### 3.1 What the replays say

A missing writeup does not mean missing evidence. Kaggle publishes the replay of every ladder game, with the full hidden state. For this post I listed the most recent games (at most 1,000 each) of the top 12 final submissions, then downloaded and measured 310 replays: 60 of 1st against 2nd, 30 of 1st against 3rd, and 22 random games for each of ranks 3 to 12. Everything below marked "replays" comes from that count, not from the teams.

![Stacked bars of how games end: 57 of 60 games between 1st and 2nd and 28 of 30 between 1st and 3rd end in a factory collision, while games of the 4th to 10th placed submissions mostly run to the step-500 tie-break](/imgs/blogs/kaggle-maze-crawler-solutions-16.webp)

Read the orange share from top to bottom. Between 1st and 2nd, 57 of 60 games ended in a factory collision, at a median of 64 turns: about an eighth of a full game. From 4th place down, most games ran to step 500 and were settled by the bank. Two different games were being played on one ladder.

| Rank (sample) | Scouts | Workers | Miners | Mines | First miner, median step | Jumps per 100 turns | Median bank at step 500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 (v 3rd, 30) | 3.40 | 0.07 | 2.40 | 1.17 | 21 | 3.28 | few games reach it |
| 2 (v 1st, 60) | 0.00 | 0.10 | 1.10 | 0.00 | 50 | 3.79 | few games reach it |
| 3 (22) | 0.14 | 4.27 | 3.68 | 3.64 | 16.5 | 2.48 | 10,023 |
| 4 (22) | 2.91 | 2.18 | 4.23 | 4.23 | 23 | 1.27 | 8,362 |
| 5 (22) | 0.00 | 2.05 | 2.14 | 2.14 | 52 | 2.36 | 7,014 |
| 6 (22) | 2.64 | 8.27 | 5.09 | 5.09 | 22 | 2.82 | 7,878 |
| 7 (22) | 4.32 | 1.64 | 4.18 | 4.18 | 69 | 2.43 | 6,615 |
| 8 (22) | 5.27 | 0.77 | 4.50 | 4.50 | 29 | 2.83 | 6,207 |
| 9 (22) | 5.45 | 0.95 | 3.64 | 3.64 | 55 | 2.56 | 7,013 |
| 10 (22) | 4.45 | 1.32 | 4.05 | 3.95 | 43.5 | 2.70 | 7,168 |

Units are averages built per game. Three things stand out. The best farmer on the board is the RL agent, not a rules bot. Nobody gets near the ceiling of 5 jumps per 100 turns, so most teams save the jump for walls. And 2nd place builds no mines at all: its one miner per game exists only to be energy that survives a crash. Samples of 22 games are small and depend on who the ladder paired, so treat the decimals as a sketch of style, not as a ranking.

## 4. The winning solution, explained

Maksim Savelev's [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-1st-place-preliminary-solution-wr) stacks three layers: movement, economy, combat. He started with heavy AI help, found the LLM "interprets very poorly" on spatial tasks, and restarted by hand with a [head-to-head notebook](https://www.kaggle.com/code/quatlify/head-to-head-comparing-maze-agents) for studying cause and effect. The final agent's full code is not public; the excerpts below are the ones he printed.

### 4.1 Movement: one BFS, steered only by its score

**What it is.** A breadth-first search from the factory records, for every reachable cell, the arrival time, the jump cooldown on arrival, the **first move** toward it, and whether the route jumped. It then scores every cell and plays the first move toward the best.

Two details matter. The search expands jump edges too, and when two routes reach a cell it keeps the better-*scoring* one, not the shorter. And the main score term is `sbd`, "steps before death": ticks until the floor reaches that row, judged at the **arrival** tick, not now.

![Toy 6x6 maze, two panels: with the jump ready, the best cell scores 16 and the first move is JUMP_NORTH over the wall; with the jump cooling for 12 turns, the best cell scores 10 and the first move is EAST around the wall](/imgs/blogs/kaggle-maze-crawler-solutions-15.webp)

Same maze, same score formula; only the jump cooldown differs. With the jump ready, the best target is straight up, over the wall, 8 turns away. With it cooling, the best routes start by walking east around the wall. No rule says "jump here"; the score decides. An illustrative toy written for this post (not the winner's code), complete and runnable:

```python
# Illustrative toy, not the winner's code.
import heapq
W, H, SCROLL_EVERY = 6, 6, 4              # board size; turns per floor row
WALL_NORTH = {(c, 0) for c in range(4)}    # wall above row 0, columns 0 to 3
DIRS = {"NORTH": (0, 1), "EAST": (1, 0), "WEST": (-1, 0), "SOUTH": (0, -1)}

def blocked(c, r, d):
    return (d == "NORTH" and (c, r) in WALL_NORTH) or (d == "SOUTH" and (c, r - 1) in WALL_NORTH)

def score(cell, ticks):                    # steps before death, judged at arrival
    return (cell[1] + 1) * SCROLL_EVERY - ticks - (6 if cell[0] in (0, W - 1) else 0)

def first_move_bfs(start, jump_cd):
    best, seen, queue = {}, set(), [(0, start, jump_cd, None)]
    while queue:
        t, (c, r), jcd, first = heapq.heappop(queue)
        if ((c, r), jcd) in seen: continue
        seen.add(((c, r), jcd))
        if first and (c, r) != start and score((c, r), t) > best.get((c, r), (-99, ""))[0]:
            best[(c, r)] = (score((c, r), t), first)
        for d, (dc, dr) in DIRS.items():
            steps = [] if blocked(c, r, d) else [(1, d, max(0, jcd - 2))]
            if jcd == 0: steps.append((2, "JUMP_" + d, 18))      # ignores walls, re-arms in 20
            for k, name, cd in steps:                            # both cost one 2-turn slot
                nc, nr = c + k * dc, r + k * dr
                if 0 <= nc < W and 0 <= nr < H:
                    heapq.heappush(queue, (t + 2, (nc, nr), cd, first or name))
    return best

for jcd in (0, 12):
    top = sorted(((s, cell, m) for cell, (s, m) in first_move_bfs((2, 0), jcd).items()), reverse=True)[:3]
    print(f"jump_cd={jcd:>2}:", ", ".join(f"{cell} score {s} via {m}" for s, cell, m in top))
```

```console
jump_cd= 0: (2, 5) score 16 via JUMP_NORTH, (3, 5) score 14 via JUMP_NORTH, (2, 4) score 14 via JUMP_NORTH
jump_cd=12: (4, 5) score 10 via EAST, (3, 5) score 10 via EAST, (4, 4) score 8 via EAST
```

Both edge types cost one 2-turn slot, as in the engine. The second row is a near-tie: two cells score 10, and both start with the same first move. That is typical of a first-move search, where many targets vote for one action.

This is the selection step as he printed it:

```python
def _pick_action(cell_best, tbl, wm, fc, fr, width, south, north, spawn_col=None, crossed=False, enemy_col=None):
    best_score = None; best_action = None
    for (c, r), (ticks, jcd, first, jumped) in cell_best.items():
        if r < fr:            # only consider cells at or above the factory
            continue
        sc = _score_cell(tbl, wm, c, r, ticks, jcd, width, south, north, spawn_col if not crossed else None)
        if enemy_col is not None:
            sc += max(0, 3 - abs(c - enemy_col)) * ENEMY_COL_BONUS
        if best_score is None or sc > best_score:
            best_score = sc; best_action = first
    return best_action, ...
```

Line by line: `cell_best` is the finished search, one tuple per cell. Cells below the factory are skipped, so the normal mode never plans to go south. `_score_cell` holds the survival, edge and crossing terms. The hunting behaviour is the two lines under `if enemy_col is not None`: a cell in the enemy's column gains 3 × 15 = 45, one column off 30, two columns off 15, and anything further nothing. Then a plain maximum returns the stored first move.

**Why it works here.** The winner's point is reuse: "movement is entirely a function of the score formula, so I can shape behavior just by adding terms." The same BFS explores, approaches a node and chases the enemy. Two base terms show the style. An **edge penalty** exists because the outer columns pin you against the wall as the floor rises. A one-time **crossing bonus** (`CROSS_BONUS = 40.0`) pulls the factory through a door into the enemy's half, then switches off. Mirror symmetry *predicts* unseen walls without ever overwriting observed ones, which avoids phantom walls at the doors.

**Assessment.** This layer is needed but does not explain first place. Bridelance published jump-aware BFS with mirror walls on May 21 and finished 89th. What Savelev adds is a single place to express intent. The cost is that weights live on one shared scale, so 45 points of enemy bonus must be balanced by hand against turns of survival. It transfers well to any game where one unit matters most and actions are cheap to enumerate; it does not coordinate several units, which 7th place had to solve separately.

### 4.2 Economy: the standard recipe, held by thresholds

**What it is.** He calls this layer "the 'standard' top approach", so by June the factory-solo meta had flipped. A [June 3 forum post](https://www.kaggle.com/competitions/maze-crawler/discussion/704125) put the top-versus-middle gap in final factory energy at "multiple orders of magnitude".

The priority is **node > BFS**. If a visible node will still have 30 steps of slack on arrival (`MIN_NODE_SBD = 30`), the factory goes there, builds a miner, the miner becomes a mine, and the factory sits on it. Late on, a **worker** clears walls to the north so the factory keeps climbing where plain BFS is stuck.

**Why it pays so fast.** A miner costs 300, but the 300 goes *into* the miner. Transforming costs 100, and the rest is deposited in the new mine. With 3 turns of delay the engine leaves 196 in the mine, which the factory collects by stepping on it. The true cost is about 104 energy, repaid in roughly 3 turns at 50 per turn. The payback is so short that the only real question is whether the floor lets you sit still.

![Timeline from step 0 to 500 showing the winner's thresholds: explore only until 35, hunt logic after, no new mines after 350, survival worker from 400, floor ramp ending at 450, and an ENERGY_CAP latch at 3,000 energy that can fire at any time](/imgs/blogs/kaggle-maze-crawler-solutions-6.webp)

Read it as one game. Steps 0 to 35 are exploration only (`ENEMY_LOGIC_START`). No new mines after 350; the survival worker from 400. The marker at 450 is the nominal end of the ramp. The floating latch is `ENERGY_CAP = 3000`: once crossed, the agent "permanently stops caring about nodes and commits to finding the enemy".

**What the replays show.** Against 3rd place his median peak energy was 3,049, close to that cap, while Genematon peaked at 4,807 in the same games. Workers barely appear (0.07 per game), because games ended at a median of 148 turns, long before step 400. The late-game half of his timeline is insurance he rarely claimed.

**Assessment.** The cap is the interesting choice. Every other mine-builder treats energy as the goal; here it is a budget. Three thousand pays for ten miners, more than any hunt needs. The fragile part is the set of absolute step thresholds, which are tuned to one scroll schedule and would need re-tuning if the organisers changed it again, as they did on May 18.

### 4.3 Combat: force the tie-break you know you will win

This is the layer he credits for first place. Most strong bots "farm as much energy as possible, then win the tiebreak once the game runs long". His treats the collision "as an active objective", with two sub-goals.

**Find the enemy.** When the enemy was seen but is unreachable, or lost, the enemy-column bonus (`ENEMY_COL_BONUS = 15.0`) drifts the factory toward that column and switches off on arrival. When the enemy is reachable, priority becomes **enemy > node > BFS**. Scouts do the looking: they spawn right after a jump, when the factory pauses anyway, and fan out across the half opposite their spawn. Each is also a small packet of energy that survives a collision.

**Have more energy at impact.** The miner is the biggest unit at 300, so "dropping a miner next to the factory just before a collision is the single strongest tiebreak swing". It fires when the enemy is visible within Manhattan distance 5 (`TIEBREAK_DIST = 5`), the build cooldown is ready, no live miner already counts, and 50 energy stays spare.

![Board close-up: the factory advances east toward the enemy inside a Manhattan radius of 5, a 300-energy miner is dropped on the cell the factory just left, a floor line two rows below marks the lookahead rule, and an inset shows the factory swapping with or waiting for its own miner](/imgs/blogs/kaggle-maze-crawler-solutions-7.webp)

Look where the miner lands: on the cell the factory just left. Dropped **behind the advance**, it is never run over as the factory pushes on. And a **lookahead** treats a miner the floor will take within 2 ticks as already dead, so a replacement is built before the worst case, miner and collision on the same tick, can happen.

The trick converts energy that would vanish into energy that survives. The replays show how large the effect is.

![Before and after bars, medians over 28 collisions: the winner's factory held 2,432 energy against 4,576 for 3rd place just before impact, but after both factories were removed the winner had 313 energy left on the board and 3rd place had 0, so the winner took 25 of 28](/imgs/blogs/kaggle-maze-crawler-solutions-17.webp)

Compare the left bars with the right ones. In all 28 sampled collisions with Genematon, the winner had the *smaller* bank. He won 25 of them. In 24 of those 25 Genematon had no unit left at all, so one live miner was enough. The three losses are the three games in which Genematon had a miner alive.

The whole mechanism fits in a few lines:

```python
MINER_COST, UPKEEP = 300, 1

def crash(bank_a, drop_a, bank_b, drop_b):
    """drop = turns between building the miner and the collision; None = no miner."""
    left = [0 if d is None else MINER_COST - d * UPKEEP for d in (drop_a, drop_b)]
    winner = "draw" if left[0] == left[1] else "A" if left[0] > left[1] else "B"
    return left, winner                      # the banks are never read: both factories are gone

for name, args in {"farmer (B) without a miner": (2432, 7, 4576, None),
                   "mirror match, A drops first": (2085, 7, 656, 2),
                   "mirror match, same turn": (2085, 4, 656, 4)}.items():
    print(f"{name:<30} banks {args[0]} v {args[2]}  left {crash(*args)[0]}  ->  {crash(*args)[1]}")
```

```console
farmer (B) without a miner     banks 2432 v 4576  left [293, 0]  ->  A
mirror match, A drops first    banks 2085 v 656  left [293, 298]  ->  B
mirror match, same turn        banks 2085 v 656  left [296, 296]  ->  draw
```

The banks are arguments that the function never reads. That is the bug-like rule the competition turned on. The second and third cases are the mirror match, where the later drop wins by a handful of energy.

**Own-unit safety.** Crush rules ignore ownership, so scouts reserve their next cells and never step into each other or the factory's path. When the factory would step onto its own miner they swap; a freshly built miner still on move cooldown makes the factory wait one tick instead. Without this, the 300-energy trick deletes its own miner.

**Tunability.** Every behaviour is a score term or a named constant. He will not chase an enemy the floor is about to eat, and since walking down is safer than jumping down, the bar is 12 steps of slack on foot (`ENEMY_LOW_SBD_WALK`) and 23 by jump (`ENEMY_LOW_SBD_JUMP`).

### 4.4 What did not work, budget, and verdict

He reports no ablation table and no compute budget; the agent is plain Python logic inside a 3 second limit. Three negative results are described:

- The first AI-written version was abandoned, because he could not trace cause and effect in it.
- Improvements to the standard economy, such as placing several mines at once on a node cluster, were "very situational".
- Two choices cost games in the mirror match: an early miner drop, and removing the rule "leave the mine when the enemy is visible". Section 5.1 measures the first.

**Why it beat 2nd place.** Barely, and mostly not in the direct match. In the listed games between the two final submissions he won 499, lost 428 and drew 22, which is 53.8% of decided games with a standard error of 1.6 points. His own guess, made without counting, was 53/47. He was also stronger against 3rd: 46 wins to 5, against bunterrrrr's 34 to 12 with 3 draws, over slightly different windows.

**Assessment.** The source of the gain is a rule nobody else exploited fully, not better search or more compute. That makes it powerful and fragile. It is fragile because the counter is cheap: keep one miner alive near your factory, and the free win becomes a coin toss, as the mirror match shows. It lasted because most of the field was tuned on step-500 games, where nothing punished an empty board. The transferable part is the method: list every way the episode can end, write down exactly what is counted in each, and ask which one your opponents never practise.

## 5. The other top teams

### 5.1 2nd, bunterrrrr: the near-mirror (no writeup)

There is no writeup, so this section uses two sources: the winner's account and the replays.

The winner tuned against "the standard energy-farming solutions", aiming for about 95% wins, and did not expect anyone else to build the same idea. bunterrrrr did: "same combat-first, miner-drop core", without scouts or node mining. The replays agree. In 60 sampled games the final submission built no scouts, no mines, and 1.1 miners per game. Its median peak energy was exactly 1,000, the starting bank: it never earns, it only hunts.

![Bar chart of the final top 12 ratings with family colours: 1st 2006.5 and 2nd 1953.4 are 53.1 apart, 3rd 1796.4 is 157.0 further back, and the rest cluster between 1573.1 and 1382.3](/imgs/blogs/kaggle-maze-crawler-solutions-8.webp)

The two orange bars at the top are the story: two collision bots 53.1 apart, then 157.0 down to the RL agent, then the pack.

It was not always so. The research archive of Jiayi Du (section 6.1) studied 60 of bunterrrrr's replays in a June 3 snapshot, when the team led the board at 2221.4. That version built 4.1 miners per game and ended with 6,729 energy in the factory on average. Somewhere between June 3 and the final submission the leader appears to have dropped its economy and kept only the attack. The team never explained why, so the reason is unknown.

Now the mirror match itself.

![Histogram of 57 collisions between 1st and 2nd by surviving-energy difference: 29 games fall on the 2nd-place side, 26 on the 1st-place side and 2 are exact draws, with clusters near minus 300, zero and plus 300](/imgs/blogs/kaggle-maze-crawler-solutions-18.webp)

Each block is one game. The outer clusters are mostly games in which only one side had a live miner (22 of 28). The centre is where both had one, in 28 of 29 games, and there a few energy points decide: 17 of the 57 collisions ended with a gap of 20 or less, and two were exactly equal.

The winner's own diagnosis was that bunterrrrr "dropped later", so its miner had paid less upkeep. That can be checked. In 34 of the 57 collisions both sides had a miner alive at impact. The winner's last miner was built a median of 7 turns before contact, his rival's 2 turns before.

| Who dropped the last miner later | Games | Won by 1st |
| --- | --- | --- |
| 2nd place | 29 | 11 |
| 1st place | 3 | 3 |
| Same turn | 2 | 1, plus 1 draw |

**Assessment.** The diagnosis holds: when both had a miner, dropping first lost 18 of 29. In all 11 that he still won, he had an extra unit alive, a scout in ten games and a second miner in one, that made up the difference. The two agents bought the same edge in different ways, one with economy and scouts, one with later timing. A bot with both would probably have beaten each of them. bunterrrrr's version is also the cheapest strong idea here: no economy, no vision units, 2nd of 459.

### 5.2 3rd, Genematon: the RL agent and the best contrast

Daniel Bekker's [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-3rd-place-solution-writeup) is the learned agent in a competition rules won. Genematon's experimental platform handled "the behavioral-cloning bootstrap, the reward, the PPO training, and the self-play"; his team supplied cloning data and wrote a fast JAX port of the game with LLM help. I found no public code, paper or platform page, so the writeup and the replays are all there is. It gives no network size, no number of games, and no hardware.

![Pipeline: Kaggle's daily episode datasets feed behaviour cloning, which starts PPO self-play against past checkpoints with a win reward plus small energy shaping, trained on a fast JAX port of the game, producing a small CNN plus scalar-state network that is strong at the energy game and weak at combat](/imgs/blogs/kaggle-maze-crawler-solutions-9.webp)

Follow the flow to the outcome bubble on the right. Each stage is a technique the series has met before:

- **Fast simulator.** The JAX port is "the foundation everything else rests on". Section 6.4 shows the alternative: two student projects on the stock Python engine reached tens to about a thousand steps per second, and neither got past beating a script.
- **Cloning bootstrap.** Kaggle's [daily episode datasets](https://www.kaggle.com/competitions/maze-crawler/discussion/701822) gave PPO "a competent place to begin", [learning from fixed data](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) as a warm start. It saves the long phase in which a random factory simply dies. It also copies the style of the field, which was mostly peaceful.
- **[PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) self-play** against past checkpoints, first "to reliably survive and then to win".
- **Minimal reward.** The win, plus "a small, dense shaping term tied to in-game energy", because one signal per 500-step game is the [credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) at its worst. "Several of the reward 'improvements' were really just removals."
- **Small model.** A CNN over the board plus a scalar pathway for resources, timers and counts.

**What it learned.** It "survives almost every match and banks energy up to the practical ceiling". The replays confirm it: 3.6 mines per game, the earliest first miner of any top-ten team (median step 16.5), and a median 10,023 energy at step 500, the highest measured.

**What it did not learn.** He names it himself: "the self-play pool was fairly homogeneous, so the training loop never forced the agent to become a strong fighter; energy play was enough to win against its own lineage. Against the field, the top solutions exploited exactly that gap." The size of that gap is visible in its ladder record.

![Two stacked bars: against 1st and 2nd place the RL agent won 42, drew 17 and lost 215 of 274 games, a 15 percent win rate; against everyone else it won 264, drew 3 and lost 39 of 306, an 86 percent win rate](/imgs/blogs/kaggle-maze-crawler-solutions-19.webp)

The same agent wins 86% against the field and 15% against the two teams that ram. That is not a slightly weaker player; it is a strong player with one hole. Set it beside section 2: a factory bank wins at step 500 and is worth zero in a collision. A population that never rams never discovers the second tie-break.

There is a second reason the hole stayed open, and this is my reading, not his claim. The shaping term rewards in-game energy. Building a miner and leaving it idle beside the factory costs upkeep and produces nothing, so the shaping term gives no reason to do it. The one habit that would have fixed the matchup looks like waste to both the opponents and the dense reward.

**Assessment.** Self-play carried the agent to 3rd without a single hand-written strategy, which is a real achievement and probably the most scalable method on the board. It cost far more engineering than the winner's bot and lost to it nine times in ten. His proposed fix is the [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z) league: opponents trained to attack the main agent's blind spots. A cheaper fix exists here: put one scripted rammer in the pool. [Multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) explains why a homogeneous pool collapses onto one strategy.

### 5.3 7th, Davide Stenner: global assignment and space-time reservations

Davide Stenner's [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/7th-place-global-task-optimization-hungarian-mat) is about coordination, the problem the winner mostly avoided by owning few units. It is short, prints no code and reports no ablations. I found no public repository for this competition.

**What it is.** Four mechanisms work together.

1. **Mirrored map.** Fog on one half is filled from the mirrored half.
2. **Global assignment.** Crystals, nodes, breaches and what he calls trains are scored together, so each unit gets "a single, distinct target". The title names the Hungarian matcher ([Kuhn, 1955](https://doi.org/10.1002/nav.3800020109)), which finds the pairing with the lowest total cost.
3. **Time-step reservations.** Units then plan in priority order, each reserving tiles "for the exact future turns it will occupy them". This is the reservation table of cooperative pathfinding ([Silver, 2005](https://cdn.aaai.org/AIIDE/2005/AIIDE05-020.pdf)).
4. **Traffic rules.** Idle units step aside from bottlenecks. A boxed-in factory deliberately crushes a low-tier teammate rather than stall. Late in the game every unit abandons collection and heads north.

![Two panels: a 3 by 4 cost matrix where the Hungarian assignment picks 3 + 2 + 3 = 8, and a corridor where a high-priority unit stamps its tiles with turns t+1 to t+3 so a low-priority unit waits](/imgs/blogs/kaggle-maze-crawler-solutions-10.webp)

The left panel shows why assignment beats nearest-first: two scouts chasing the same crystal do not just waste a trip, they destroy each other. The right panel is the reservation table in a one-cell corridor.

**Why it works here.** Friendly fire is the hidden tax of this game. In most strategy games two units on one tile is a wasted move; here it is a loss of 50 to 300 energy. The more units you own, the more the planning pays. The replays show an agent that does own them: 4.3 scouts and 4.2 miners per game, all of which became mines. The deliberate crush is the same rule read in reverse, trading a 50-energy scout for the life of the factory.

**Assessment.** It is the cleanest engineering design in the top ten and the most reusable outside games: warehouse robots have the same two problems, who goes where and who yields. Its limit shows in the record. It won 129 of 250 listed games, close to even against its neighbours, and its median bank of 6,615 is below 4th to 6th place. Its first miner arrives at a median of step 69, the latest of the ten, so the coordination may be polishing an economy that starts late. Prioritised planning is also incomplete by design: a low-priority unit can be left with no route even when a joint plan exists. Compared with the winner, it solves a harder problem that turned out to matter less.

### 5.4 12th (titled 5th), Henry Solberg: exact maths where heuristics killed

Henry Solberg's [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/5th-place-a-rules-based-bot-without-much-search) is candid about process. After policy and exhaustive search on a buggy simulator, he rewrote everything as rules. Claude wrote the code through Claude Code and drafted the text; the strategy was his own: "a handful of closed-form rules evaluated every turn, plus two exact dynamic-programs for the parts where 'close enough' gets you killed." He says the code is attached on Kaggle; I could read the text, not the attachment, so this section has no excerpt.

![Two panels: a mine's stored energy rises 50 per turn to its 1,000 cap at turn 20 and then wastes; a filmstrip of the factory's set of safe future states shrinking from 10 to 5 to 0 cells as the floor rises, at which point the worker digs a tunnel](/imgs/blogs/kaggle-maze-crawler-solutions-11.webp)

**The patrol chain** (left panel). A drained mine caps at 1,000 after 20 turns, so the intuitive plan to "hang back and slurp it all up late" wastes everything past the cap. Revisiting each mine about every 20 turns strictly beats waiting. Since the factory drains a mine in one turn, the patrol is an exact ordering over a few nearby mines, scored against scroll deadlines.

**The dig-or-die DP** (right panel). This is a forward reachability set over (cell, can-move, next-jump-time) states under the engine's exact rules. A state survives only if its row clears the next boundary. The tunnel fires only when the set empties. Every heuristic "boxed in" trigger had produced false positives that wrecked the economy.

**The escape planner.** A Dijkstra search over walking, wall-building, tunnelling and jumps counts surviving to step 500 at scroll pace as a win. Missing that goal had cost games in which the tunnel "demonstrably survived".

**Engine facts worth stealing.** `TRANSFER` is lossless and the factory has no cap, so an idle scout walks home and hands back its energy before the floor erases it. An enemy mine at column c proves a node at column `W-1-c` on your half. The factory crushing its own fresh units was his biggest early bug.

**Process.** Every flagged death was replayed through the current bot, fixed at the first divergent decision, and frozen as a regression fixture, 13 by the end. The last bug was nondeterminism: the engine builds the mines dict from a set of strings whose order varies with Python's hash randomisation, silently changing tie-breaks until he sorted at the point of use.

His ablations are verbal, without win rates:

| Change | Reported result |
| --- | --- |
| Active mines capped at 4 instead of 3 | net loss |
| Second early scout | good on the tuned seeds, "lost hard on a fresh one" |
| Move-level anti-oscillation, target hysteresis | both regressed globally |
| Heuristic "boxed in" triggers replaced by the DP | false positives eliminated |

**Assessment.** The exact survival test is the best single idea outside the winner's trick, because it removes a whole class of tuning: a set is empty or it is not. The replays suggest where the rest was lost. The bot built 6.4 scouts and 7.1 miners per game, but only 6.1 mines, and its median step-500 bank was 5,746, well below 4th place's 8,362. It survives well and farms less. Exactness was spent on not dying, while the ladder around it was decided by who banked more.

### 5.5 The six top-ten teams who published nothing

putiye (4th), superpig (5th), NT (6th), Takahiro Matsumoto (8th), Hazy Maze Crawler (9th) and Michael Pershin (10th) published no writeup, and I found no repository for any of them. Their methods are unknown. Their behaviour is not, because it is in the replays, 22 games each:

- **putiye** has the second-highest bank (8,362) and jumps least of all (1.27 per 100 turns). It has a winning record against each of ranks 5 to 9, such as 49 to 23 against superpig, but went 27 to 183 (6 draws) against Genematon.
- **superpig** builds no scouts, two late mines, and still banks 7,014. It is the leanest economy in the group.
- **NT** is the digger: 8.3 workers per game, about twice the next team, plus 5.1 mines.
- **Takahiro Matsumoto, Hazy Maze Crawler and Michael Pershin** share one shape: about five scouts, about four mines, one worker.

**Assessment.** Ranks 4 to 10 sit within 165 rating points and look like variations of one strategy: find nodes early, own four mines, survive to step 500. None of them met a collision in more than 5 of 22 sampled games. That is the field the winner's plan was designed for.

## 6. Outside the top ten: what the public repositories add

The richest public material comes from lower ranks. These projects show experiments that the top teams only describe.

### 6.1 39th, Jiayi Du: the recipe behind the "no recipe" post

Jiayi Du's ["Meta-lessons"](https://www.kaggle.com/competitions/maze-crawler/discussion/704125) promised "no thresholds, no build orders". The team (with Parafee41) later opened a [research archive](https://github.com/OpenKaggle/maze-crawler-research) that has them. It asserts no licence, so I describe the code and do not copy it.

**What the bot does.** The v67 family starts from Bridelance's public BFS. It aims up to 20 rows north and saves the jump for `JUMP_NORTH` when the floor is within 8 rows. It builds one scout at a time from step 24. It builds a miner only when a node is directly north, energy is at least 650 and the gap exceeds 6. A worker is a last resort. One trick is unusual: a hash of turn, position and player flips the east/west search order about 30% of the time (a byte below 77 of 256). That is deterministic noise, added so that two copies of the bot stop mirroring each other.

**The ablations.** z is wins minus losses divided by the square root of decided games, so 2 is roughly two standard errors.

| Version | Change | Local result | Verdict in the archive |
| --- | --- | --- | --- |
| v16 | no scouts, copied from the leader | 23-79-18 v v1 | rejected |
| v19 | first scout delayed to step 24 | 62-39-19 v v1 | kept |
| v37 | save the jump, no scout near the floor | 44-36-20 v v24 | new baseline |
| one-ply forward search | pick moves by simulation | z = -12.65 | rejected |
| workers on the main path | dig instead of detour | z = -5.66 | rejected |
| v73 | miner at lower energy, transfer first | z = +2.14, then +0.00 | dropped |

Records are win-loss-draw. The last row is the most useful. On seeds 0 to 79 the change passed the team's own bar. On seeds 80 to 159 the gain was exactly zero. Two other candidates failed the same retest, and the team [changed its protocol](https://github.com/OpenKaggle/maze-crawler-research/blob/main/docs/dual_seedband_gate.md): a patch must pass on two independent seed bands.

**The noise has a likely extra source.** Their evaluation script passes `configuration={"seed": seed}`, while the engine reads the maze from `randomSeed` and falls back to the clock. In the engine version I read, "paired" games with the same seed number would therefore be played on different mazes. The winner's notebook and 131st place both pass `randomSeed`. I read this in the code and did not run it, so take it as a strong suspicion. It would explain why identical bots swung between z = +2.74 and +0.61.

![Dot strip of ratings for repeated uploads: Jiayi Du's v24 line scored 967.3, 1007.5, 1133.4 and 1236.5, the v9 bot 716.4 and 1016.1, and two identical uploads by Jinhyun An read 810.3 and 930.7 at the same poll](/imgs/blogs/kaggle-maze-crawler-solutions-22.webp)

The ladder is no better as a judge. Follow the brackets: the same bot landed up to 300 points apart. Most "improvements" reported in this competition are smaller than that.

**Lessons from the forum post** that the archive supports:

- In replay data, `env.steps[t].action` is the action that *produced* observation t. One mined rule fell from 0.91 to 0.135 precision once that was fixed.
- One candidate scored z = -0.25 against the main bot and +1.94 against a public one, so patches were tested against three baselines.
- Removing a bad default beat adding a mechanism.
- Keep a known-good "refloor" version ready to resubmit.
- A high self-play draw rate usually means two copies deadlocked by mirroring.

**Assessment.** The process is better than the bot. Around 60 versions moved the team from the public baseline to 39th, and the archive records nine collision wins and four collision losses in 34 games of its v30 bot. Collisions were already deciding more than a third of its games in early June, but the lesson drawn was to avoid them better, not to load them. The winner looked at the same event and asked the opposite question.

### 6.2 89th, Nicolas Bridelance: the public baseline everyone copied

![Bar chart of seven strategy variants tested against a jump-preferred BFS baseline in May, all losing: proactive workers 18%, forced jumps 24%, crystal routing 26%, walk-first BFS, no scout and multiple scouts 32% each, miners plus transfers 36%, against a 50% break-even line](/imgs/blogs/kaggle-maze-crawler-solutions-12.webp)

["Jump-Preferred BFS"](https://www.kaggle.com/competitions/maze-crawler/discussion/702108) ([notebook](https://www.kaggle.com/code/nbridelancetb/top-2-maze-crawler-jump-preferred-bfs-lb-1223)) is about 370 lines of rules: expand jumps before walks when ready, infer mirrored walls, and treat fog as open. The post calls a jump about 4 times as efficient as walking. By the engine's timing it is 2 times, since both use one 2-turn slot.

Every bar sits below 50%: in May, workers won 18% and an economy 36% against his baseline. The number of games per variant is not given. A month later the economy that lost here was standard, and the bot finished 89th.

**Assessment.** The table measures *his* economy against *his* sprinter, not economy as such. A miner pipeline that costs tempo and never sits on its mine will lose; the same units with good timing banked thousands. A negative ablation only rules out the implementation that was tested.

The effect on others is documented. [KapaSique](https://github.com/KapaSique/maze-crawler) went from 737 to 932 by porting it, then tried a miner pipeline and fell to 659. That author's conclusion, "this is a survival race, not a combat game", was drawn from bots that rarely lived long enough to meet anyone; comments in the later code say most games end in mutual factory destruction. [Mike Nguyen](https://github.com/tuannm3812/kaggle-maze-crawler) (112th) reached 1228.8 with a similar BFS and a peak near 1348 after adding one careful worker, then could not reproduce it.

His log has the best debugging story of the set. A "miner hybrid" scored 1029.6 and looked like proof that mining was bad. Replays showed it had built zero miners in 7 games: the energy gate and the distance gate were almost never open together. Check that the behaviour happened before you judge its score.

### 6.3 284th, Emanuel Lázaro: a real tree search

The winner advertised "no search tree". Emanuel Lázaro's [maze-crawler-ismcts](https://github.com/emanuellcs/maze-crawler-ismcts) (Apache 2.0) is what the other road looks like: a C++20 information-set Monte Carlo tree search, compiled on Kaggle at start-up, with 2 seconds per turn.

It keeps a probability map of hidden enemies, samples a concrete world for each iteration, and searches over **macros** (15 in total, such as advance or mine) instead of raw moves. Rollouts run 80 turns with a heuristic policy. The hard part is joint actions, solved like this:

```cpp
for (int robot_ordinal = 0; robot_ordinal < controlled_count && count < MAX_MCTS_CANDIDATES; ++robot_ordinal) {
    const int robot_index = controlled[static_cast<size_t>(robot_ordinal)];
    const MacroList macros = sim.generate_macros_for(robot_index);
    for (int m = 0; m < macros.count && count < MAX_MCTS_CANDIDATES; ++m) {
        const MacroAction macro = macros.macros[static_cast<size_t>(m)];
        if (macro == baseline.macro[static_cast<size_t>(robot_ordinal)]) {
            continue;
        }
        PlanCandidate candidate = baseline;
        candidate.macro[static_cast<size_t>(robot_ordinal)] = macro;
        candidate.prior = candidate_prior(hyperparameters, candidate);
        candidates[static_cast<size_t>(count++)] = candidate;
    }
}
```

This excerpt is from [`crawler_engine_mcts.cpp`](https://github.com/emanuellcs/maze-crawler-ismcts/blob/main/src/crawler_engine_mcts.cpp). The outer loop visits each robot, the inner loop each of its macros. The baseline choice is skipped. Every candidate copies the whole baseline plan and changes exactly one robot.

![Grid comparison for four robots with 6, 3, 3 and 2 macros: the full joint product has 108 plans, while the baseline plus single-robot changes has 11, below the code's cap of 64 candidates](/imgs/blogs/kaggle-maze-crawler-solutions-21.webp)

Compare the coloured cells with the whole grid: 11 plans instead of 108. The price is that any plan needing two robots to change together is not a candidate at the node.

**Assessment.** The design is sound and the result was poor: 589.0, below the 600 starting rating. The ladder entry dates from early May, so it may be older than the code. No benchmark is published. Reading the code suggests one serious cause. The enemy map starts empty and only a sighting adds mass. The enemy factory starts 9 columns away, outside vision, so sampled worlds have no enemy factory. The simulator then scores them as already won, and nearly every plan looks perfect until first contact. The fix is in the rules of the game: mirror symmetry gives the enemy's exact starting cell. Search does not fail here because the game is unsearchable; it fails when the belief is wrong before the search begins.

### 6.4 Two small RL projects

**Les Barnacles** (160th, 809.3) trained a masked PPO agent in [maze_crawler_rl](https://github.com/noahmarquie1/maze_crawler_rl), using 24 CPU cores and one H100 for 3 hours. The network is a small residual CNN of roughly 32,000 parameters that outputs one action per cell. Its best logged run reached about 43% wins against a fixed script after 4 million steps. Three choices capped it. The win reward was set to zero, because wins were "too sparse and random". The opponent was a single script, with no self-play. And the observation leaves out enemy robots, although the reward punishes standing near them.

**agterzis**, a [university project](https://github.com/agterzis/maze-crawler-rl), asked a sharper question: does memory help under fog?

![Dot plot with error bars: in a 50-game evaluation the CNN won 16 percent, the CNN plus LSTM 4 percent and the CNN plus Transformer 2 percent, far below the best training windows of 36, 32 and 28 percent](/imgs/blogs/kaggle-maze-crawler-solutions-20.webp)

| Network | Parameters | Best rolling window | 50-game evaluation v script |
| --- | --- | --- | --- |
| CNN | 1.13M | 36% | 16% ± 5.2 |
| CNN + LSTM | 1.65M | 32% | 4% ± 2.8 |
| CNN + Transformer | 2.18M | 28% | 2% ± 2.0 |

Look at the drop from hollow to solid markers. A peak over many rolling windows is biased upward, so the solid dots are the honest numbers. They come from the project's [journal](https://github.com/agterzis/maze-crawler-rl/blob/main/JOURNAL.md): one training run per network, each stopped at 1 million steps, then 50 test games. The hollow CNN and LSTM peaks come from later 2-million-step runs, so the two sets of markers are not the same models. The author concludes that the good policy is almost Markovian. The safe reading is weaker: memory showed no benefit in this set-up. Games lasted about 25 turns, and probably used the older, faster scroll, so long-term memory had little to remember. A frank journal lists the real bugs, including an LSTM trained on shuffled time steps, which pinned its win rate at zero.

**Assessment.** Set these beside Genematon and the ordering is clear. All three used PPO and a small CNN. The differences were a fast simulator, a cloned start, and opponents that improve. Those three, not the network, separate 3rd place from the pack.

### 6.5 131st, Jinhyun An: two days, two AI agents

[Jinhyun An's repository](https://github.com/jinhyunan/maze-crawler-agent) is the working directory of a two-day sprint in which Claude wrote code and Codex audited it. The bot is a depth-20 BFS with one jump, and builds no scouts or miners.

| Version | Change | Local test (win-draw-loss) | Public rating |
| --- | --- | --- | --- |
| p1 | greedy | 76-32-92 | 632.3 |
| p4 | BFS over known walls | 240-20-40 | 766.0 |
| p6 | unknown cells passable | 67-15-18 v p4 | 876.9 |
| p8c | crush adjacent enemies, prefer the mirror side | 86-41-73 v p6 | 906.4 |

The largest step was treating fog as open, the same finding as Bridelance's. Two negative results are worth keeping. Tuning four constants with Optuna found nothing. And a model that predicted reward with an R² of 0.764 gave no better policy, because predicting outcomes of games you already play does not say what to do differently.

**Assessment.** Compared with the 60 versions behind 39th place, eight versions in two days bought most of the public baseline's strength. The remaining gap to the top was not tuning; it was units the bot never built.

### 6.6 Other public material

- **The winner's ["Strange tiebreak"](https://www.kaggle.com/competitions/maze-crawler/discussion/702770)** thread from section 2, which he later "remembered" as the win condition. He was not alone: on May 22 bunterrrrr [asked](https://www.kaggle.com/competitions/maze-crawler/discussion/701583) why collisions ignored the energy count. Another player guessed that the factory's energy does not count because the factory is gone. Both finalists met the rule in public, within four days of each other.
- **Ruslan Baynazarov, ["Is random seed guessable?"](https://www.kaggle.com/competitions/maze-crawler/discussion/709692)** Each row is generated from the hidden seed plus the step, and there are only 2³¹ seeds, so a fast program might recover the maze from the first rows. The question was posted after submissions closed. No one reported using it.
- **Pilkwang Kim's [Structure Baseline](https://pilkwangkim.github.io/posts/Maze-Crawler-Structure-Baseline/)** (141st) is the best public explanation of how to layer such a bot: rules, memory, routes, intent, safety shield.
- Notebooks: Kaggle's [Getting Started](https://www.kaggle.com/code/bovard/getting-started-with-maze-crawler), a [worker wall-removal agent](https://www.kaggle.com/code/tuannm3812/maze-crawler-worker-wall-removal-agent), a ["Worker + BFS" baseline](https://www.kaggle.com/code/lightningv08/worker-bfs-baseline-lb-1100-maze-crawler) and a [symmetry trick](https://www.kaggle.com/code/oskarseweryn/maze-crawler-symmetry-trick).

## 7. Who used what, and what each technique was worth

![Technique matrix with 6 teams as columns and 12 techniques as rows: jump-aware BFS, mirror inference, optimistic fog, scouts, node economy, wall carving, forced collision with miner drop, own-unit collision avoidance, Hungarian assignment, exact survival planner, late-game run north, learned policy; filled, ring and question-mark cells; 3 of 10 top teams published writeups](/imgs/blogs/kaggle-maze-crawler-solutions-13.webp)

The matrix shows what teams *wrote*, so a question mark is silence, not failure. Read across the "forced factory collision" row: filled only for 1st and 2nd, a ring for the RL agent. That row is the top gap on the leaderboard. The replays fill one silent cell: Genematon does mine, more than anyone above it.

| Technique | Evidence | Worth |
| --- | --- | --- |
| Jump-aware BFS | Porting it moved KapaSique from 737 to 932 | Entry ticket; everyone strong had it |
| Mirror walls | Used by all rule bots with a writeup | Free vision, no reason to skip |
| Fog treated as open | 67 wins, 15 draws, 18 losses for Jinhyun An | Large for a weak bot, standard later |
| Scouts | Du: removing them won 23 and lost 79; 2nd place used none | Depends on the plan, not a rule |
| Mine economy | Banks of 6,000 to 10,000 in ranks 3 to 10 | Decides step-500 games |
| Workers | Lost in May; NT builds 8 per game | Good only with an economy to pay for them |
| Reservations, assignment | 7th place, no ablation | Pays with many units |
| Exact survival test | 12th place, no win rate given | Removes false alarms |
| Forced collision | 25 of 28 against 3rd place | The title |

## 8. What did not work

- **Anything that stopped the factory in May** (Bridelance): "Every turn spent NOT moving the factory north is a turn closer to death." True for his bot and that meta, and overturned within weeks by mines that repay in about three turns.
- **Homogeneous self-play** (Genematon): learned the energy game, never learned to fight. The cost was 215 losses in 274 games against two opponents.
- **Reward terms beyond the win** (Genematon): removed as misaligned, [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law) in miniature. The opposite error also appears: Les Barnacles removed the win and trained a survivor.
- **Shallow search** (Du): one-ply simulation scored z = -12.65, because idling looked safer than jumping. Without a long horizon, search inherits the flaws of its evaluation.
- **Heuristic "boxed in" triggers, a fourth mine, a second early scout, anti-oscillation hysteresis** (Solberg): all net losses. The common pattern is a patch that fixes the replay in front of you and costs tempo everywhere else.
- **An early tie-break miner, and dropping "leave the mine"** (Savelev): both cost games in the mirror match. He tuned for the field and met a twin.
- **Copying the leader's surface** (Du): the leader built no scouts, so v16 built none and lost 23-79-18. The leader had other ways to see and win.
- **Letting an LLM own the strategy** (Solberg, Savelev): both restarted with tighter human control. Solberg and Jinhyun An still had models write the code, so the line is about who decides, not who types.
- **Small evaluations** (Genematon, Du, agterzis): 80 paired games sat inside the noise, and 50 cannot rank three networks.

## 9. Lessons that transfer

1. **The win condition lives in the source.** The rules said "total energy across all robots"; the engine counts it after removing dead factories. The winner lost to that gap, then built on it. ([Savelev](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-1st-place-preliminary-solution-wr))
2. **One search, many behaviours.** One scored BFS served exploration, economy and pursuit; new behaviour meant a new score term, which keeps a hand-written bot tunable.
3. **Self-play learns only what its opponents force.** The RL agent mastered one tie-break and never met the other: 86% against the field, 15% against the two rammers. ([Genematon](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-3rd-place-solution-writeup))
4. **Be exact where a mistake is fatal.** Closed-form rules for most choices, a DP only for survival. ([Solberg](https://www.kaggle.com/competitions/maze-crawler/writeups/5th-place-a-rules-based-bot-without-much-search))
5. **The meta moves under you.** A top-five bot in May finished 89th, and an ablation from May was wrong by June. ([Bridelance](https://www.kaggle.com/competitions/maze-crawler/discussion/702108))
6. **Verify that your evaluation is what you think it is.** Check the seed argument, the replay index and the number of times a new behaviour fired. ([Jiayi Du](https://www.kaggle.com/competitions/maze-crawler/discussion/704125))
7. **Replays outlast writeups.** Seven silent top-ten teams still left a complete record of how they play.

**If you enter a competition like this:**

- Read the environment's source for every end-of-game path and write down what each counts.
- Check the order of phases inside a turn; a cooldown read one turn late cost a third of a factory's speed.
- Build one pathfinder with a score function first; make strategy a set of score terms and named thresholds.
- Exploit every symmetry the generator gives you, including the enemy's starting cell.
- Deconflict your own units before worrying about the enemy's.
- Turn each inspected loss into a regression fixture; evaluate on two separate seed bands against several baselines.
- Keep a known-good submission ready, since only the latest two count.
- If you train RL, add an opponent whose only job is to attack your agent's favourite plan.

This wave's siblings, [*Lux AI Season 3*](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions), [*Orbit Wars*](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions), [*Pokémon TCG AI Battle*](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions) and [*Kaggriculture*](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions), show what changes when the prize is real and RL can be scaled; [*Imitation learning from replays*](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays) follows Genematon's bootstrap across competitions. For older rules-era wins see [Halite IV](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions) and [Lux AI Season 2](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions).

## References

Ranks and ratings come from Kaggle's final leaderboard; replay statistics were computed for this post from public ladder episodes listed on 2026-12-30.

**Competition**

- [Overview and rules](https://www.kaggle.com/competitions/maze-crawler/overview)
- [Final leaderboard](https://www.kaggle.com/competitions/maze-crawler/leaderboard)
- [Competition updates, May 18](https://www.kaggle.com/competitions/maze-crawler/discussion/701583)
- [Daily episode datasets](https://www.kaggle.com/competitions/maze-crawler/discussion/701822)
- [No medals or points?](https://www.kaggle.com/competitions/maze-crawler/discussion/696453)
- [Strange tiebreak](https://www.kaggle.com/competitions/maze-crawler/discussion/702770)
- [Meta-lessons](https://www.kaggle.com/competitions/maze-crawler/discussion/704125)
- [Is random seed guessable?](https://www.kaggle.com/competitions/maze-crawler/discussion/709692)
- [Engine source, crawl.py](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/crawl/crawl.py)

**Team writeups and repositories**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Maksim Savelev | [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-1st-place-preliminary-solution-wr) | [test notebook](https://www.kaggle.com/code/quatlify/head-to-head-comparing-maze-agents) | none found |
| 2nd | bunterrrrr | no writeup | none found | none found |
| 3rd | Genematon | [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-3rd-place-solution-writeup) | none found | none found |
| 4th to 6th | putiye, superpig, NT | no writeup | none found | none found |
| 7th | Davide Stenner | [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/7th-place-global-task-optimization-hungarian-mat) | none found | none found |
| 8th to 10th | Takahiro Matsumoto, Hazy Maze Crawler, Michael Pershin | no writeup | none found | none found |
| 12th | Henry Solberg | [writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/5th-place-a-rules-based-bot-without-much-search) | attached on Kaggle | none found |
| 39th | Jiayi Du and Parafee41 | forum post above | [archive](https://github.com/OpenKaggle/maze-crawler-research) | [seed-band protocol](https://github.com/OpenKaggle/maze-crawler-research/blob/main/docs/dual_seedband_gate.md) |
| 89th | Nicolas Bridelance | [post](https://www.kaggle.com/competitions/maze-crawler/discussion/702108) | [notebook](https://www.kaggle.com/code/nbridelancetb/top-2-maze-crawler-jump-preferred-bfs-lb-1223) | none found |
| 112th | Mike Nguyen | repository docs | [repo](https://github.com/tuannm3812/kaggle-maze-crawler) · [notebook](https://www.kaggle.com/code/tuannm3812/maze-crawler-worker-wall-removal-agent) | none found |
| 131st | Jinhyun An | repository docs | [repo](https://github.com/jinhyunan/maze-crawler-agent) | none found |
| 141st | Pilkwang Kim | no writeup | none linked | [blog post](https://pilkwangkim.github.io/posts/Maze-Crawler-Structure-Baseline/) |
| 160th | Les Barnacles | repository docs | [repo](https://github.com/noahmarquie1/maze_crawler_rl) | none found |
| 284th | Emanuel Lázaro | repository docs | [repo](https://github.com/emanuellcs/maze-crawler-ismcts) · [search code](https://github.com/emanuellcs/maze-crawler-ismcts/blob/main/src/crawler_engine_mcts.cpp) | none found |

**Other code**

- [KapaSique, BFS bot history](https://github.com/KapaSique/maze-crawler)
- [agterzis, CNN v LSTM v Transformer](https://github.com/agterzis/maze-crawler-rl)
- [agterzis, training journal](https://github.com/agterzis/maze-crawler-rl/blob/main/JOURNAL.md)
- [Getting Started](https://www.kaggle.com/code/bovard/getting-started-with-maze-crawler)
- [Worker + BFS baseline](https://www.kaggle.com/code/lightningv08/worker-bfs-baseline-lb-1100-maze-crawler)
- [Symmetry trick](https://www.kaggle.com/code/oskarseweryn/maze-crawler-symmetry-trick)

**Papers**

- [The Hungarian method (Kuhn, 1955)](https://doi.org/10.1002/nav.3800020109)
- [Cooperative pathfinding (Silver, 2005)](https://cdn.aaai.org/AIIDE/2005/AIIDE05-020.pdf)
- [AlphaStar (Vinyals et al., 2019)](https://www.nature.com/articles/s41586-019-1724-z)

**Related posts on this blog**

- [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work)
- [Imitation learning from replays](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays)
- [Kore 2022](/blog/machine-learning/learn-from-kaggle/kaggle-kore-2022-solutions)
- [Halite IV](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions)
- [Lux AI Season 2](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions)
- [Lux AI Season 3](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions)
- [Orbit Wars](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions)
- [Pokémon TCG AI Battle](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions)
- [Kaggriculture](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions)
- [Offline RL](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets)
- [Proximal Policy Optimization](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo)
- [The credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem)
- [Multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals)
- [Reward hacking and Goodhart's law](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law)
