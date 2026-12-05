---
title: "Kore 2022 on Kaggle: one Beta-competition bot became the skeleton of the whole top five"
date: "2026-12-03"
publishDate: "2026-12-03"
description: "Kore 2022 was Halite's successor: a 1v1 fleet game where every move is a flight-plan string and every launched plan is public. Rule-based bots took the entire top five, all built on the same open-sourced Beta winner. This is how the winning route search and damage ledger work, why four top teams walked away from RL, what the best learned agents managed, and what transfers."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "kore", "rule-based-agents", "tree-search", "imitation-learning", "simulation"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 23
---

> **TL;DR.** Kore 2022 (April to July 2022, 469 teams, $15,000 split evenly over the top five) is a 1v1 game on a 21×21 wraparound board: you mine a resource called kore with fleets whose routes are written as strings like `N5E5S5W`, and every launched route is visible to your opponent. Harm Buisman won at 1915.5, 15.8 points ahead of basilisk1337, with a rule-based bot plus a tree search over almost every route. All six top-10 writeups built on one open-sourced bot, the Kore Beta winner. Four top-10 teams planned or tried RL first and dropped it; the best learned agent finished 13th. This post covers all 16 published writeups. **The one lesson:** when launched plans are public and the rules are deterministic, the future is computable, and a simulator plus hand-written phases beats a learner that has to rediscover arithmetic.

![Approach strip for Kore 2022: the Rules family is lit, Search, Imitation, RL self-play and Hybrid are not](/imgs/blogs/kaggle-kore-2022-solutions-1.webp)

The strip above is this series' running scoreboard: five families of game agent, one lit box per competition. Kore's light sits on Rules, the same box [Halite IV](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions) lit two years earlier. That is not a coincidence. Kore is Halite's descendant: same 21×21 wraparound board, same mine-and-bank economy, same shipyards. Kaggle changed two things, and both pushed further toward rules. It made the game two-player, and it replaced per-ship moves with fixed, public flight plans.

Why light Rules when the winner runs a real tree search? Because the search lives inside hand-written phases (defend, attack, expand, mine, spawn) that decide *what* to search for; it only picks the path for an objective a rule already chose.

As the series opener, [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work), explains, each submission gets a Gaussian skill rating starting at μ = 600, moved only by win, loss or draw.

## 1. The game in 60 seconds

Picture a board game for two. The table is a 21×21 grid whose edges wrap like Pac-Man, and each square holds some kore. You start with one shipyard and 500 kore. A shipyard does one thing per turn: buy ships at 10 kore each, or launch a fleet with a written flight plan. That plan is the only control you ever have over the fleet.

![Game card: the 21x21 wraparound board, a fleet flying N5E5S5W, actions, costs and time limit](/imgs/blogs/kaggle-kore-2022-solutions-2.webp)

A letter turns the fleet and moves it one cell; a number after it adds that many more cells; the last letter repeats until something happens. So `N5E5S5W` flies a 6×6 loop and lands home, mining every cell it passes. Docking at your shipyard banks the cargo. A fleet of 50 or more ships can end its plan with `C` and become a new shipyard.

Combat is arithmetic. On a shared cell the larger fleet survives minus the largest loser's size, and a tie destroys all. Adjacent enemy fleets damage each other. A fleet that outnumbers a shipyard's garrison captures it. After 400 turns the player with more kore wins, unless someone was eliminated first. Information is full (the opponent's remaining flight plans are in your observation), and dynamics are deterministic.

The per-step time limit is not on the Overview page, and the writeup bank marks it unverified. Two writeups state it: the 4th-place author evaluated routes "within the 3s per step limit," and the 19th-place author writes "3s (+60s total)." That matches the open-source `kore_fleets` spec (`actTimeout: 3`, `remainingOverageTime: 60`). The submission size limit is unverified.

One quieter rule matters later: a shipyard spawns at most 1 ship per turn when new, rising step by step to 10 per turn once held for 294 turns. So "how many defenders can the enemy build before my attack lands" has an exact answer.

## 2. What made it hard: the action is a string, and its grammar depends on fleet size

In Halite you moved each ship one square. In Kore you write a program for each fleet, at most $\lfloor 2 \ln n \rfloor + 1$ characters for a fleet of $n$ ships, and the fleet mines $\min(\ln(n)/20,\ 0.99)$ of each cell it passes.

![Max plan length and mining share by fleet size, stepping at Fibonacci thresholds](/imgs/blogs/kaggle-kore-2022-solutions-3.webp)

Recomputed from the formulas, the plan-length thresholds land on the Fibonacci numbers: 1, 2, 3, 5, 8, 13, 21, 34 and 55 ships buy 1 to 9 characters. A closed rectangle like `N5E5S5W` needs 7 characters, so 21 ships. One ship mines nothing ($\ln 1 = 0$), 21 ships take 15.2% of a cell, 55 ships only 20%. Every launch trades economy against safety against reach. For a neural network this action space is miserable: a variable-length string whose legal grammar depends on a number in the same action.

For a programmer, the same rules are a gift. The 3rd-place writeup puts it in one sentence:

> "One of the characteristics of the competition is that it's easy to estimate the future state of the fleet with some accuracy since the flight plan of the departed fleets has already been determined."

![Filmstrip: a public flight plan makes the enemy fleet's future cell predictable](/imgs/blogs/kaggle-kore-2022-solutions-4.webp)

Every fleet in the air is a train on a published timetable. Nobody had to learn the opponent's fleets, because the opponent had printed them. In RL terms, Kore hands you a perfect model for most of the state, the setting where [planning with a model](/blog/machine-learning/reinforcement-learning/dyna-q-and-planning-with-a-model) beats learning from scratch.

## 3. The scorecard

Ratings come from the final leaderboard via Kaggle's API; families and ideas come from each team's solution post.

| Rank | Team | Rating | Family | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | Harm Buisman | 1915.5 | Rules | Beta bot + per-cell, per-turn damage ledger + tree search over nearly all routes; "abandon" defence; distributed shipyard attacks | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/harm-buisman-1st-place-solution) |
| 2 | basilisk1337 | 1899.7 | Rules | Beta bot + 5-move planning, one main shipyard holding 55 to 85% of ships, `big_attack` and `crash_ships`, the first-expansion exploit | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/basilisk1337-2nd-place-solution-rule-based) |
| 3 | ex-Team Durrett | 1743.5 | Rules | Beta bot + 25-turn simulator; attack the opponent's second shipyard only when the count says it falls | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/ex-team-durrett-3rd-place-solution-attack-the-oppo) |
| 4 | qihuaz | 1742.9 | Rules | Beta bot, most functions rewritten; defence prioritised over offence | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/qihuaz-4th-place-solution-rule-based) |
| 5 | 1 Musketeer | 1728.9 | Rules | Beta bot's decision order; "whittle" attacks; a Battlecode veteran's approach | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/1-musketeer-1-musketeer-5th-place-solution-rules-b) |
| 6 to 9 | Tau Ceti, re, R(u)L(e) based agent, Nawatix | 1673.5 to 1638.5 | Unknown | No solution post (Tau Ceti is egrehbbt, the Beta winner himself) | no writeup |
| 10 | Team Breakfast | 1621.5 | Rules | Beta bot + `board.next()` lookahead; aggressive early attack | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/team-breakfast-10th-place-solution-team-breakfast) |
| 13 | Fumihiro Kaneko | 1506.0 | Imitation | Actions as a token sequence; pix2seq-style encoder-decoder | [writeup](https://www.kaggle.com/competitions/kore-2022/discussion/337476) |
| 17 | kmest | 1437.6 | Rules | Beta bot + 20-turn `board.next()` forecast | [writeup](https://www.kaggle.com/competitions/kore-2022/discussion/336826) |
| 19 | Nebula | 1414.8 | Search attempt | Rust simulator for MCTS; shipped its rules baseline | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/nebula-writing-a-fast-simulator) |
| 20 | All Your Base | 1408.2 | Rules | Economic model (NPV of ships and bases) + exact path DP | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/all-your-base-20th-place-solution-rule-based-econo) |
| 34 | Alexander Samarin | 1211.6 | Imitation + RL | Graph neural network on the torus, imitation then off-policy RL fine-tuning | [writeup](https://www.kaggle.com/competitions/kore-2022/discussion/339774) |
| 55 | Kirderf | 1062.5 | RL + rules | RL with rule-based action filtering beside an Optuna-tuned rules bot | [post](https://www.kaggle.com/competitions/kore-2022/discussion/340088) |
| 60 | Julien Cardinal | 1036.0 | Rules | A* pathfinding for every function | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/julien-cardinal-60th-place-solution-a-algorithm-fo) |
| 110 | Tong Hui Kang | 919.5 | Imitation | Flight plans as 3 classes × 21×21 targets | [post](https://www.kaggle.com/competitions/kore-2022/discussion/327977) |

I found 16 writeups: 14 for the main competition (the leaderboard's writeup links plus every forum topic with a place or a solution in its title) and 2 for the Beta. All 16 are covered below: the six from the top ten in depth, the rest in a sentence or two each.

![Final ratings by rank, coloured by family, with the 156-point cliff after 2nd](/imgs/blogs/kaggle-kore-2022-solutions-5.webp)

Two things stand out. First, the "Beta-bot base" tag: the posts for 1st to 5th and 10th each say they started from egrehbbt's Kore Beta winner. Second, the shape. The top two sit 15.8 points apart, then there is a 156.2-point cliff to a cluster of three within 14.6 points. The 2nd-place author's own number explains part of that cliff: his best agent *without* the late exploit was rated 1755, so the exploit was worth 144.7 points by subtraction, which matches his "~150."

### The techniques, team by team

![Technique matrix of the six top-10 writeups; the Beta-bot row is filled everywhere](/imgs/blogs/kaggle-kore-2022-solutions-7.webp)

Read the matrix top-down. Every column starts from the same bot, and five of six project the board forward in some form: a ledger (1st), a 25-turn simulator (3rd), a "net power map" (4th), a per-turn running balance of incoming fleets (5th), repeated `board.next()` calls (10th). The columns differ lower down: who searched routes hard, who coordinated attacks across shipyards, who wrote a rule for giving a shipyard up. Three of the six say they started on RL; the winner only says he joined to learn it, hence his question mark. Only one column has the exploit.

### The Beta that set the meta

Kore 2022 Beta ran three weeks (March 17 to April 7, 2022) for 58 teams and swag. aDg4b (egrehbbt) won at 1606.6, ahead of More Kore! (1491.8) and MarkHaoxiang (1450.6). His post describes "a simple rules-based agent which sequentially performs some basic operations": shipyard defence, shipyard attack, direct attack, adjacent attack, expansion, mining, spawning. Then he published [the code](https://github.com/w9PcJLyb/kore-beta-bot), six days before the main competition opened. That sequence decided Kore 2022 before it started: everyone serious had a legible agent in week one and spent three months improving the same seven phases.

## 4. The winning solution, explained

Harm Buisman's post opens with the plot twist of this whole series era: "I joined this competition to get into reinforcement learning." He then started playing with the Beta bot, climbed fast "mainly by changing the expansion strategy," and decided to see how far rules would go. According to Kaggle's diff he added 5,923 lines and removed 777.

### The inherited skeleton

The Beta bot is a pipeline of phases, each consuming the ships and kore the previous ones left. Harm kept the order and rewrote the insides:

| Phase | Beta bot | Harm's change |
| --- | --- | --- |
| Shipyard defence | Spawn or pull the missing defenders | "Abandon" when hopeless |
| Fleet attacks | Interception, suicidal adjacent attacks | A direct attack is "a mining route with an attack included" |
| Shipyard attacks | Exact ship count to capture | Fleets from several yards, routed around adjacent damage |
| Expansion | Build when kore exceeds spawn capacity | Spot score of kore, crowding and damage |
| Mining | Many routes, best kore per turn | Tree search over almost all routes, kore per ship per turn |

Two new structures carry everything.

### Structure 1: the board-state ledger

"For each point on the board, for each point in time the agent keeps a ledger of the actual damage and the damage potential of both myself and my opponent." Read that against frame 3 of the filmstrip above. Because launched plans are fixed, *actual* damage is a deterministic forecast: this red fleet will be on this cell at turn t+6 with 12 ships. *Potential* damage covers what has not launched yet: the ships sitting in each shipyard, and how far they could reach by each turn.

![Damage ledger heatmap: Route A stays safe, Route B crosses a 24 and is rejected](/imgs/blogs/kaggle-kore-2022-solutions-8.webp)

With that table every phase becomes a lookup. Is this route safe? Sum enemy potential along its cells at the turns we will be there. Can this shipyard hold? Compare incoming damage against garrison plus spawns plus reinforcements that arrive in time. He did not use the environment's `board.next()`, which cannot easily account for fleets launched this same turn from several shipyards; he built his own tracker.

### Structure 2: route search

The routing module takes an objective from a phase (mine toward these destinations, intercept that fleet) and scores "(almost all) potential routes that could be chosen." In the comments he adds the mechanics: a tree search whose depth is a context-dependent maximum route length, pruned by the flight-plan length the fleet is allowed, complexity tuned to remaining time, and caches that persist between turns, such as maximum plan length per fleet size. Destinations come from a separate redistribution rule driven by attack risk.

Here is a baby version, an illustrative toy and not Harm's code (his was never published): it flies two route shapes with Kore's real movement and mining rules on a board with one rich patch and keeps the best kore per turn for each fleet size.

```python
# Illustrative toy, not any team's code: score every closed flight plan a fleet
# is allowed to fly from one shipyard, using Kore's movement and mining rules.
import math, random

SIZE, HOME = 21, (10, 10)
DIRS = {"N": (0, 1), "E": (1, 0), "S": (0, -1), "W": (-1, 0)}
OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}
TURN = {"N": "E", "E": "S", "S": "W", "W": "N"}

random.seed(7)
kore = {(x, y): random.expovariate(1 / 30) for x in range(SIZE) for y in range(SIZE)}
for x in range(12, 17):                      # one rich patch north-east of home
    for y in range(13, 17):
        kore[(x, y)] += 120

def max_plan_len(ships):                     # Kore rule: floor(2 ln n) + 1
    return math.floor(2 * math.log(ships)) + 1

def mine_rate(ships):                        # Kore rule: ln(n) / 20, capped at 0.99
    return min(math.log(ships) / 20, 0.99)

def fly(plan, ships, max_turns=60):
    """Letter = turn and move 1; digit k = k more moves; last letter repeats."""
    board, pos, d, rest, got = dict(kore), HOME, None, plan, 0.0
    for t in range(1, max_turns + 1):
        if rest and rest[0].isalpha():
            d, rest = rest[0], rest[1:]
        elif rest:
            i = len(rest) - len(rest.lstrip("0123456789"))
            k = int(rest[:i]) - 1
            rest = (str(k) if k > 0 else "") + rest[i:]
        dx, dy = DIRS[d]
        pos = ((pos[0] + dx) % SIZE, (pos[1] + dy) % SIZE)
        if pos == HOME:
            return got, t                    # docked: cargo is banked
        take = board[pos] * mine_rate(ships)
        board[pos] -= take
        got += take
    return None                              # never came home

def candidate_plans():
    for d in DIRS:
        for a in range(1, 10):
            yield f"{d}{a}{OPP[d]}"                          # out and back
            for b in range(1, 10):
                e = TURN[d]
                yield f"{d}{a}{e}{b}{OPP[d]}{a}{OPP[e]}"     # rectangle loop

for ships in (3, 8, 21):
    best = None
    for plan in candidate_plans():
        if len(plan) > max_plan_len(ships):
            continue
        res = fly(plan, ships)
        if res and (best is None or res[0] / res[1] > best[1] / best[2]):
            best = (plan, *res)
    plan, got, turns = best
    print(f"{ships:>2} ships  max_len={max_plan_len(ships)}  best={plan:<8} "
          f"turns={turns:>2}  kore/turn={got / turns:6.2f}  "
          f"kore/ship/turn={got / turns / ships:5.3f}")
```

```console
$ python3 -I route_search.py
 3 ships  max_len=3  best=N2S      turns= 6  kore/turn=  3.33  kore/ship/turn=1.109
 8 ships  max_len=5  best=N2S      turns= 6  kore/turn=  6.15  kore/ship/turn=0.769
21 ships  max_len=7  best=N5E4S5W  turns=22  kore/turn= 13.01  kore/ship/turn=0.619
```

At 21 ships the 7-character budget unlocks the rectangle through the rich patch, and kore per turn quadruples versus 3 ships (13.01 against 3.33). Kore per *ship* per turn falls the whole way (1.109, 0.769, 0.619): the logarithm in the mining rate. The 8-ship fleet gains nothing from its 5-character budget, because the toy only knows 3- and 7-character shapes; a search over almost every legal string finds the dogleg the toy cannot see. Harm's objective was the last column, kore per ship per tick, which rewards short, efficient routes over big fleets.

The side effect, in his words: mining "like a swarm of locusts" that left spots useless, which he paired with aggressive play.

### Abandon, and attack from several yards at once

The ledger also powers the two behaviours that, by Team Breakfast's own diagnosis, separated the top layer from the rest. When the incoming damage on a shipyard exceeds anything it can spawn or receive in time, Harm's bot stops pouring ships into a lost cause: it "abandons," sending the garrison to attack elsewhere, rescuing fleets, or retaking the yard later. On offence it does the opposite trick, combining fleets from several shipyards into one capture.

![Staggered launches from three yards land 53 ships on one turn](/imgs/blogs/kaggle-kore-2022-solutions-9.webp)

The timing is the whole idea. Fleets that launch together from different distances arrive one by one and are beaten one by one; fleets whose launches are staggered by their distance arrive as one. Harm's addition over the 4th and 5th place versions of the same idea was routing: he steered the converging fleets around the cells where adjacent enemy fleets would damage them, which the 4th-place author admits he "didn't have the time to fix."

### The process, which is the real lesson

Harm worked like a product team: an issue list, version control, a few fixes per iteration, and jmerle's replay visualiser. Version 92 held 1st for weeks and was hard to beat even for him: "It took me two weeks and 26 updates to get agent V118 that was consistently better in 1v1 matches." V118 led by "about 200 points or so." Then the 2nd-place exploit hit all his agents at once and the lead flipped daily. The final winner, `V127abandonrescuecollideattack`, was version 127 of 146 and "the last version where I made changes in the rules itself"; the last 19 versions only tuned parameters. Along the way he hit timing problems (fixed with search optimisation and caching) and memory problems (fixed with cache management).

## 5. Runners-up and the best contrasting approach

### 2nd: basilisk1337, planning and a main shipyard

basilisk1337 added *planning* to every action: if a better option (enough ships to expand, a richer route) arrives within 5 moves, wait and spawn. He kept 55 to 85% of all ships in one main shipyard nearest the enemy. Two endgame macros converted leads: `big_attack` (a 10 to 15 step operation where several shipyards spawn, funnel ships to one and attack) and `crash_ships` (attacks that cannot capture but whittle a yard down). He expanded fast and unsafely, which "did noticeably better."

![One main shipyard holds 70 percent of the ships, inside the 55 to 85 percent band](/imgs/blogs/kaggle-kore-2022-solutions-10.webp)

The main shipyard is the logarithm again: the 34th ship in a fleet adds little mining, so the marginal ship is worth more as a threat parked where it can land fast. Then the exploit, because shared code means shared bugs.

![Tiny inbound fleets keep the victim's first expansion frozen](/imgs/blogs/kaggle-kore-2022-solutions-6.webp)

The Beta bot's expansion code contains `if incoming_hostile_fleets: continue`: do not expand while under attack. Keep one tiny fleet always inbound and the opponent never expands. Shipped only in his final submissions, it added about 150 rating points. The 4th-place author saw the "3-ship fleet coming at my base obviously on an intentional suicide mission" and misread its purpose. Harm could have fixed it, he wrote, "but I guess it was the beauty of the basilisk gaze that I could not even make my agent look away." basilisk1337 closed with a line worth keeping: "it's unfortunate that so many solutions were rule based."

### 3rd: ex-Team Durrett, attack exactly when the count works

The cleanest demonstration of "the future is computable." For each enemy shipyard and each attack start turn, the 25-turn simulator estimates the most ships that could defend (garrisons nearby plus ships the enemy can still spawn before impact, given its kore and spawn capacity) against the ships it can bring, including allied fleets it collides with mid-route to merge. If enough ships arrive within 8 turns, it waits. It even shapes mining so each shipyard keeps an attack threat within seven turns. Result: in most of its wins it captured the opponent's *second* shipyard, and it rarely lost from a failed attempt.

![Attack-count bars: 45 against 49 means wait, 66 against 57 means launch](/imgs/blogs/kaggle-kore-2022-solutions-11.webp)

Here is the count with illustrative numbers. The spawn cap comes from the rules code: a yard held for 17 to 33 turns spawns at most 4 ships a turn. Launch now, landing in 6 turns, and the most the target can field is its garrison of 10 plus 4 × 6 = 24 spawns plus 15 ships from a neighbouring yard: 49, against your 45. Wait two turns for a 21-ship miner to come home and the attack lands at t+8 with 66 ships against at most 10 + 32 + 15 = 57. Waiting raised the defence by 8 and the attack by 21. That asymmetry is why the 8-turn wait rule pays.

### 4th: qihuaz, defence first and a route library

qihuaz started with RL, switched after finding the Beta winner, and "rewrote most of the functions." His three beliefs: defence beats offence and gets priority; kore you cannot spend fast enough is futile; reactive actions beat proactive ones. Two ideas stand out. A roundtrip attack is "implemented as a mining mission" that must pass one cell at one turn, so an interception also collects kore. And fleet defence has three moves: send a fleet to merge into the attacked one, send a bigger one that absorbs it and changes its path, or send a suicide fleet that weakens the attacker.

![Rectangle, L-shape and library route over the same rich band, plus route counts](/imgs/blogs/kaggle-kore-2022-solutions-12.webp)

Mining took most of his time and held 1st on the leaderboard for a while. He precomputed "about 80k+" routes for a centred shipyard, shifted them to each real yard at run time, and could evaluate about 30k per 3-second step across all yards, pruning the rest with heuristics. Irregular shapes through the rich cells beat rectangles. A 3-D "net power map" (cell × future turn, friendly positive, enemy negative) filtered unsafe routes, deliberately short of 100% safety. Once his mining stripped the cells near home, he inflated the value of kore near the enemy, because "one more unit of kore mined by me in the risky area is one less unit of kore minable by the enemy."

### 5th: 1 Musketeer, a Battlecoder's conservatism

itswin came from [Battlecode](https://battlecode.org/), kept aDg4b's decision sequence, and [published his code](https://github.com/itswin/Kore-2022). Defence computes "the minimum accumulated difference at each time step" between incoming allied and hostile fleets, and spawns and calls for help if it goes negative. When a yard cannot be saved it launches a "hail mary" fleet, which has a sharp side effect: if the enemy has emptied another yard to retake this one, the hail mary captures it, resetting the enemy's spawn capacity on both. Expansion spots score kore raised to the power 1.1 with a Gaussian distance falloff, a bonus for contested tiles, and a danger penalty from the fleet the enemy could send.

![Whittle attack: same 60-ship gap, ratio rises from 1.55 to 2.0](/imgs/blogs/kaggle-kore-2022-solutions-13.webp)

His offence was conservative: coordinated captures first, single-yard captures only when certain (which let the capture fleet fly the richest route), and whittle attacks to extend a lead. The whittle logic is in his numbers: "a difference in ships of 120 to 60 is much harder for the opponent to come back from than a difference of 170 to 110." Same gap, higher ratio, and a 50-ship fleet that trades one for one gets you there while forcing the defender to guess how many ships to answer with.

### 6th to 9th: no writeups

Tau Ceti, re, R(u)L(e) based agent and Nawatix published nothing. One fact is on the leaderboard: Tau Ceti is egrehbbt, the author of the Beta bot, who finished 6th behind five agents built on his own code.

### 10th: Team Breakfast, a better forecast that stopped paying

Auroreloisy and vladikrajnak planned an RL macro strategy over heuristic micro, then "forgot about RL" when their rules bot reached the top five. Their first goal was making every Beta-bot estimate more accurate.

![Re-rolling the board after each launch stops two yards double-booking one target](/imgs/blogs/kaggle-kore-2022-solutions-14.webp)

The tool was `board.next()`, re-run after every launch when time allowed, so the next shipyard planned against a future that already contained the last decision. It made mining better and the code much slower. The ship-count estimates for captures and safe launches, built on worst cases, stayed too conservative. Of four ways to send help to a besieged yard, the crudest, "launch all available right now," won, perhaps because the ships mine on the way. Their honest finding: in the last two weeks they shipped a delayed first expansion with an early attack, safer routes, safer launches and smarter miner destinations, and every variant scored 1550 to 1600. Their diagnosis of the gap: no coordinated attacks and no abandonment.

### The best learned agents: 13th and 34th

No learned agent made the top 10. The best is Fumihiro Kaneko's 13th place: he planned imitation then RL, but "due to the complicated action space," imitation alone took the whole competition. His fix: treat each shipyard's actions as a sentence predicted token by token, borrowing pix2seq from object detection. A destination token (`HOME`, `FRIEND`, `ENEMY`, `CONSTRUCTION`, `DRIFT`) comes first so the model commits to intent before route; ship counts are split over two tokens; `DO_NOTHING` separates shipyards. The model is an image-captioning stack: ConvNeXt blocks with torus-padded convolutions (borrowed from the Hungry Geese winner, see [Hungry Geese](/blog/machine-learning/learn-from-kaggle/kaggle-hungry-geese-solutions)) feeding a transformer encoder-decoder.

![One shipyard's action as tokens: destination, ship count, plan characters, separator](/imgs/blogs/kaggle-kore-2022-solutions-15.webp)

This is [learning from a fixed dataset](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) of top replays, and 1506.0 is 409.5 points below the winner.

Alexander Samarin's graph neural network finished 34th (1211.6). His write-up names the failure every clone meets: an occasional "ridiculously stupid move" pushes the board into states absent from training data, and errors compound. He fine-tuned with [off-policy](/blog/machine-learning/reinforcement-learning/on-policy-vs-off-policy-a-practical-guide) RL: +1/-1 reward, [TD(λ)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) value targets, clipped importance weights and UPGO advantages. "RL helped to stabilize inference, but sadly it didn't go far beyond that": the agent beat Kore Beta's top rule-based bots about 80% of the time, which in July 2022 was not enough.

### Beyond the top ten: the other eight writeups

**Rules, mid-table.** kmest (17th) is the Beta bot plus a 20-turn `board.next()` forecast, with greedy spawning capped at 21 ships, the size that unlocks a 7-character plan; [code here](https://github.com/mhal-teddy/kore2022_public). All Your Base (20th) treated Kore as economics: the net present value of a new ship and a new base at a 1% discount rate, 30-turn "balance-of-power" matrices, and an exact route finder in a [companion post](https://www.kaggle.com/competitions/kore-2022/discussion/336804). Adding time and plan length as graph dimensions makes the graph acyclic, so one forward pass finds the best path in 0.05 to 0.15 seconds where Dijkstra fails on kore's negative costs. Julien Cardinal (60th), in his first competition, used A* pathfinding for every function ([repo](https://github.com/Kreyparion/Astar-Kore22-Competition)).

**Search, attempted.** Nebula (19th) rewrote the pure-Python engine in Rust, packing each plan symbol into 4 bits so an 8-symbol plan fits one 32-bit integer, to run [MCTS](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago) with heuristic-proposed actions. A couple of thousand simulations per turn still lost to a rules baseline, so he shipped the baseline.

**Learning, below the rules.** Kirderf (55th) built RL beside an Optuna-tuned rules bot and found that "adding some rule based to the RL choices helped a lot," but the rules won. Tong Hui Kang (110th) cut flight plans to 3 classes (build, vertical-first boomerang, horizontal-first boomerang) × 21×21 targets, reached 80% validation accuracy, and still could not beat the tutorial's balanced bot.

**The Beta.** Beside aDg4b's winning post, masaishi (8th of 58) shared reflections: tabular Q-learning "did not score well at all," while the leaders were "a few modifications to the example."

## 6. What did not work

- **RL, planned or tried and abandoned.** Harm (1st) joined for RL. ex-Team Durrett (3rd) dropped it after about a week of training because "many features can be computed analytically." qihuaz (4th) became "convinced that RL alone cannot win." Team Breakfast (10th) "forgot about RL." Below the top ten, RL (55th), tabular Q-learning (Beta 8th) and a plan-class imitation model (110th) all lost to rules.
- **Search on the stock simulator.** Team Breakfast found "the Kaggle simulator was way too slow." Nebula (19th) rewrote it in Rust, but MCTS arriving with 1 to 2 weeks left lost to his own rules baseline.
- **More routes, by themselves.** Team Breakfast's bigger route list "did not make the slightest difference in the scores." The winner's routes worked because they fed a ledger and a per-ship objective.
- **Exact defence.** Sending exactly the missing defenders backfired for 5th place; a yard under attack gets attacked again.
- **Safer mining for 2nd place.** "Making mining safer gave me worse results."
- **Trusting the ladder.** The lead between 1st and 2nd flipped daily at the end; the winner called convergence "a bit unstable."

## 7. Lessons

1. **When the future is computable, write the simulator first.** Public flight plans made a forward ledger the backbone of five of the six top-10 writeups.
2. **A strong open baseline sets the meta.** All six top-10 writeups start from one Beta bot, whose author finished 6th behind them.
3. **Shared code means shared bugs.** One `continue` was worth about 150 points to the player who read the baseline adversarially.
4. **Timing beats mass.** Coordinated arrivals, waiting for a merge, and abandoning a lost yard were the features Team Breakfast named as the gap to the top.
5. **Treat the agent as a software product.** Issue list, version control, replay visualiser, then 19 final versions of pure parameter tuning (1st).
6. **Actions with grammar are hard for learners.** Variable-length strings cost the best imitation entry the whole competition (13th), on top of the usual [credit assignment](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) problem, and clone errors compound off-distribution (34th).

**If you enter a competition like this:** read the environment source on day one and note what the opponent reveals; if there was a Beta, start from its best public bot and audit its early exits (`continue`, "skip if under attack") as an attacker would; write your own fast roll-forward; put every tunable into parameters early; and test each version 1v1 against your previous best before you burn a submission.

Kore opens what this series calls the rules-strike-back era. The next post, [Lux AI Season 2](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions), continues it with rules and forward simulation on top and the best RL agent at 4th; Harm Buisman finished 5th there, and egrehbbt took 3rd in Lux AI Season 3. For the era before, see [Google Research Football](/blog/machine-learning/learn-from-kaggle/kaggle-google-research-football-solutions) and [Santa 2020](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2020-candy-cane-solutions); for why planners win when the model is known, [RL for game playing, from Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago).

## References

**Competition**

- [Kore 2022: competition overview](https://www.kaggle.com/competitions/kore-2022/overview) (dates, teams, prize, rules)
- [Kore 2022: final leaderboard](https://www.kaggle.com/competitions/kore-2022/leaderboard) (ratings via Kaggle's API)
- [Kore 2022 Beta: competition page](https://www.kaggle.com/competitions/kore-2022-beta)

**Writeups by rank**

- 1st, Harm Buisman: [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/harm-buisman-1st-place-solution)
- 2nd, basilisk1337: [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/basilisk1337-2nd-place-solution-rule-based)
- 3rd, ex-Team Durrett: [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/ex-team-durrett-3rd-place-solution-attack-the-oppo)
- 4th, qihuaz: [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/qihuaz-4th-place-solution-rule-based)
- 5th, 1 Musketeer: [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/1-musketeer-1-musketeer-5th-place-solution-rules-b)
- 6th to 9th, Tau Ceti, re, R(u)L(e) based agent, Nawatix: no writeup
- 10th, Team Breakfast: [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/team-breakfast-10th-place-solution-team-breakfast) ([forum copy](https://www.kaggle.com/competitions/kore-2022/discussion/340159))
- 13th, Fumihiro Kaneko: [writeup](https://www.kaggle.com/competitions/kore-2022/discussion/337476)
- 17th, kmest (mhaltaj): [writeup](https://www.kaggle.com/competitions/kore-2022/discussion/336826)
- 19th, Nebula: [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/nebula-writing-a-fast-simulator)
- 20th, All Your Base (jademonk): [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/all-your-base-20th-place-solution-rule-based-econo) and [optimal-path companion post](https://www.kaggle.com/competitions/kore-2022/discussion/336804)
- 34th, Alexander Samarin: [writeup](https://www.kaggle.com/competitions/kore-2022/discussion/339774)
- 55th, Kirderf: [lessons post](https://www.kaggle.com/competitions/kore-2022/discussion/340088)
- 60th, Julien Cardinal: [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/julien-cardinal-60th-place-solution-a-algorithm-fo)
- 110th, Tong Hui Kang: [imitation attempt](https://www.kaggle.com/competitions/kore-2022/discussion/327977)
- Kore 2022 Beta 1st, aDg4b: [writeup](https://www.kaggle.com/competitions/kore-2022-beta/writeups/adg4b-1st-place-solution)
- Kore 2022 Beta 8th, masaishi: [writeup](https://www.kaggle.com/competitions/kore-2022-beta/writeups/masaishi-my-reflections)

**Code**

- Kore 2022 Beta 1st, aDg4b: [w9PcJLyb/kore-beta-bot](https://github.com/w9PcJLyb/kore-beta-bot)
- 5th, 1 Musketeer: [itswin/Kore-2022](https://github.com/itswin/Kore-2022)
- 17th, kmest: [mhal-teddy/kore2022_public](https://github.com/mhal-teddy/kore2022_public)
- 60th, Julien Cardinal: [Kreyparion/Astar-Kore22-Competition](https://github.com/Kreyparion/Astar-Kore22-Competition)
- Replay visualiser used by 1st, 4th, 5th and 10th: [jmerle's Koreye](https://jmerle.github.io/koreye-2022/)
- Environment spec and rules code (time limit, plan length, mining, spawn thresholds): [kaggle-environments kore_fleets](https://github.com/Kaggle/kaggle-environments/tree/master/kaggle_environments/envs/kore_fleets)

**Papers and other sources**

- Battlecode, the 5th-place author's background: [battlecode.org](https://battlecode.org/)
- 34th, Alexander Samarin: [Applying graph neural networks to a Kaggle competition (blog post)](https://astralord.github.io/posts/applying-graph-neural-networks-to-kaggle-competition/)
