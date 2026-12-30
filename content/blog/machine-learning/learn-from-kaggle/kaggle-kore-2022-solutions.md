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
readTime: 42
---

> **TL;DR.** Kore 2022 (April to July 2022, 469 teams, $15,000 split evenly over the top five) is a 1v1 game on a 21×21 wraparound board: you mine a resource called kore with fleets whose routes are written as strings like `N5E5S5W`, and every launched route is visible to your opponent. Harm Buisman won at 1915.5, 15.8 points ahead of basilisk1337, with a rule-based bot plus a tree search over almost every route. All seven top-10 agents that left a writeup or public code were built on one open-sourced bot, the Kore Beta winner. Four top-10 teams planned or tried RL first and dropped it; the best learned agent finished 13th. This post covers all 16 published writeups, plus the public code of 4th, 5th and 6th place, which settles several things the writeups leave open. **The one lesson:** when launched plans are public and the rules are deterministic, the future is computable, and a simulator plus hand-written phases beats a learner that has to rediscover arithmetic.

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
| 2 | basilisk1337 | 1899.7 | Rules | Beta bot + 5-move planning, one main shipyard targeting 55 to 85% of ships, `big_attack` and `crash_ships`, the first-expansion exploit | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/basilisk1337-2nd-place-solution-rule-based) |
| 3 | ex-Team Durrett | 1743.5 | Rules | Beta bot + 25-turn simulator; attack the opponent's second shipyard only when the count says it falls | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/ex-team-durrett-3rd-place-solution-attack-the-oppo) |
| 4 | qihuaz | 1742.9 | Rules | Beta bot, most functions rewritten; defence prioritised over offence | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/qihuaz-4th-place-solution-rule-based) |
| 5 | 1 Musketeer | 1728.9 | Rules | Beta bot's decision order; "whittle" attacks; a Battlecode veteran's approach | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/1-musketeer-1-musketeer-5th-place-solution-rules-b) |
| 6 | Tau Ceti | 1673.5 | Rules | The Beta author's own rewrite: worst-case launch power per cell, multi-yard capture, padded flight plans | no writeup, [code](https://github.com/andreyd41/kore22) |
| 7 to 9 | re, R(u)L(e) based agent, Nawatix | 1659.6 to 1638.5 | Unknown | Nothing published that I could find | no writeup |
| 10 | Team Breakfast | 1621.5 | Rules | Beta bot + `board.next()` lookahead; aggressive early attack | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/team-breakfast-10th-place-solution-team-breakfast) |
| 13 | Fumihiro Kaneko | 1506.0 | Imitation | Actions as a token sequence; pix2seq-style encoder-decoder | [writeup](https://www.kaggle.com/competitions/kore-2022/discussion/337476) |
| 17 | kmest | 1437.6 | Rules | Beta bot + 20-turn `board.next()` forecast | [writeup](https://www.kaggle.com/competitions/kore-2022/discussion/336826) |
| 19 | Nebula | 1414.8 | Search attempt | Rust simulator for MCTS; shipped its rules baseline | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/nebula-writing-a-fast-simulator) |
| 20 | All Your Base | 1408.2 | Rules | Economic model (NPV of ships and bases) + exact path DP | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/all-your-base-20th-place-solution-rule-based-econo) |
| 34 | Alexander Samarin | 1211.6 | Imitation + RL | Graph neural network on the torus, imitation then off-policy RL fine-tuning | [writeup](https://www.kaggle.com/competitions/kore-2022/discussion/339774) |
| 55 | Kirderf | 1062.5 | RL + rules | RL with rule-based action filtering beside an Optuna-tuned rules bot | [post](https://www.kaggle.com/competitions/kore-2022/discussion/340088) |
| 60 | Julien Cardinal | 1036.0 | Rules | A* pathfinding for every function | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/julien-cardinal-60th-place-solution-a-algorithm-fo) |
| 110 | Tong Hui Kang | 919.5 | Imitation | Flight plans as 3 classes × 21×21 targets | [post](https://www.kaggle.com/competitions/kore-2022/discussion/327977) |

I found 16 writeups: 14 for the main competition (the leaderboard's writeup links plus every forum topic with a place or a solution in its title) and 2 for the Beta. All 16 are covered below. A second pass over GitHub added what the forum does not mention: 6th place has no post, but its final agent has been public since April 2025, and 4th, 5th and 20th also have repositories. Where code and writeup disagree, I say so.

![Final ratings by rank: seven of the top ten share the Beta base, three published nothing, and the best imitation agents are 13th and 34th](/imgs/blogs/kaggle-kore-2022-solutions-16.webp)

Two things stand out. First, the "Beta-bot base" tag: the posts for 1st to 5th and 10th each say they started from egrehbbt's Kore Beta winner, and 6th place is egrehbbt. Second, the shape. The top two sit 15.8 points apart, then there is a 156.2-point cliff to a cluster of three within 14.6 points. The 2nd-place author's own number explains part of that cliff: their best agent *without* the late exploit was rated 1755, so the exploit was worth 144.7 points by subtraction, which matches the "~150" in the post.

### The techniques, team by team

![Technique matrix of the seven documented top-10 agents; the Beta-bot row is filled everywhere](/imgs/blogs/kaggle-kore-2022-solutions-17.webp)

Read the matrix top-down. Every column starts from the same bot, and six of seven project the board forward in some form: a ledger (1st), a 25-turn simulator (3rd), a "net power map" (4th), a running balance of incoming fleets (5th), a re-simulated board after each phase (6th), repeated `board.next()` calls (10th). The columns differ lower down: who searched routes hard, who coordinated attacks across shipyards, who wrote a rule for giving a shipyard up. Only one column has the exploit. The 6th column comes from code alone, so a "?" there means I found no sign of the feature in the repository. The "tried" in the 4th column is evacuation: the version log adds it in 0530b, but the line that triggers it is commented out in the published code.

Two rows deserve a warning. Forecasting is not what separates 1st from 10th, because nearly everyone did it. And the coordinated-attack row does not line up with rank either: 2nd place considered it and "decided against it," funnelling ships into one yard instead. What the matrix does support is weaker: the top two each had one thing nobody else had, a complete damage ledger in one case and an adversarial reading of shared code in the other.

### The Beta that set the meta

Kore 2022 Beta ran three weeks (March 17 to April 7, 2022) for 58 teams and swag. aDg4b (egrehbbt) won at 1606.6, ahead of More Kore! (1491.8) and MarkHaoxiang (1450.6). The post describes "a simple rules-based agent which sequentially performs some basic operations": shipyard defence, shipyard attack, direct attack, adjacent attack, expansion, mining, spawning. The author then published [the code](https://github.com/w9PcJLyb/kore-beta-bot), six days before the main competition opened. That sequence decided Kore 2022 before it started: everyone serious had a legible agent in week one and spent three months improving the same seven phases.

**Assessment:** this was the largest single intervention in the competition, and it cut both ways. It raised the floor, since seven of the top ten share its skeleton. It also narrowed the field: everyone inherited the same phase order, the same kore-per-turn objective and, as section 5 shows, the same exploitable line.

## 4. The winning solution, explained

Harm Buisman's post opens with the plot twist of this whole series era: "I joined this competition to get into reinforcement learning." Harm then started playing with the Beta bot, climbed fast "mainly by changing the expansion strategy," and decided to see how far rules would go. Kaggle's diff counts 5,923 lines added and 777 removed. The code itself was never published, so everything below comes from the post and its long comment thread.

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

With that table every phase becomes a lookup. Is this route safe? Sum enemy potential along its cells at the turns we will be there. Can this shipyard hold? Compare incoming damage against garrison plus spawns plus reinforcements that arrive in time. Harm did not use the environment's `board.next()`, which cannot easily account for fleets launched this same turn from several shipyards, and wrote a separate tracker instead.

The *potential* half is the part most teams lacked, and it is easy to compute. An enemy yard at distance d from a cell can hit that cell at turn t with whatever it holds at turn t minus d. If the yard has a garrison g and builds s ships a turn, the threat is `g + s × (t - d)` once `t >= d`, and zero before that. In code:

```python
def potential(cell, t, garrison=15, spawn=1):   # what the red yard could still launch
    wait = t - dist(cell, ENEMY)                # turns it can keep building first
    return garrison + spawn * wait if wait >= 0 else 0

def survives(cells, ships):                     # a tie destroys both, so strictly less
    return all(actual(c, t) + potential(c, t) < ships
               for t, c in enumerate(cells[:-1], 1))
```

![Three snapshots of enemy reach growing from the red yard; the route is safe at turns 4 and 8 and rejected at turn 13](/imgs/blogs/kaggle-kore-2022-solutions-19.webp)

I ran that check over all 424 rectangles a 21-ship fleet can fly from one start yard, on a toy board with a contested rich patch in the middle and one 30-ship enemy fleet already in the air. This is my toy, not Harm's code:

```console
424 rectangles, 21 ships
no check                     allowed=424  best=E4S7W4N  kore/turn= 9.49
actual only                  allowed=401  best=E4S7W4N  kore/turn= 9.49
actual + potential, yard=5   allowed=401  best=E4S7W4N  kore/turn= 9.49
actual + potential, yard=10  allowed=401  best=E4S7W4N  kore/turn= 9.49
actual + potential, yard=15  allowed=370  best=E3S7W3N  kore/turn= 8.78
actual + potential, yard=20  allowed=206  best=E3S5W3N  kore/turn= 8.00
```

Two readings. Fleets already launched rule out only 23 routes, and not the best one. The parked garrison does the work: at 15 ships the richest route becomes unsafe, and at 20 half of all routes do, for a 16% loss in income (9.49 to 8.00). An agent that checks only visible fleets sees none of that.

**Assessment:** the ledger is why the winner's other modules could stay simple. Its weakness is that potential damage is a worst case: an enemy cannot send the same garrison to every cell at once. Taken literally it makes a bot timid, which is what 2nd, 4th and 10th place all report about "safe" mining. Keeping actual and potential damage as separate columns lets each phase decide how much of the worst case to believe.

### Structure 2: route search

The routing module takes an objective from a phase (mine toward these destinations, intercept that fleet) and scores "(almost all) potential routes that could be chosen." The comments add the mechanics: a tree search whose depth is a context-dependent maximum route length, pruned by the flight-plan length the fleet is allowed, complexity tuned to remaining time, and caches that persist between turns, such as maximum plan length per fleet size. Destinations come from a separate redistribution rule driven by attack risk.

Here is a baby version, an illustrative toy and not Harm's code: it flies two route shapes with Kore's real movement and mining rules on a board with one rich patch and keeps the best kore per turn for each fleet size.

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

Push that one step further and let the search choose the fleet size too. The only thing that changes between the three rows is the power of `n` in the denominator:

```python
# Illustrative toy: append to the route toy above (same board, same fly()).
def shapes():
    yield from candidate_plans()
for alpha, who in ((0, "kore / turn"), (0.5, "kore / turn / sqrt(n)"), (1, "kore / turn / n")):
    best = None
    for ships in range(2, 61):
        for plan in shapes():
            if len(plan) > max_plan_len(ships):
                continue
            res = fly(plan, ships)
            if res:
                score = res[0] / res[1] / ships ** alpha
                if best is None or score > best[0]:
                    best = (score, ships, plan, res[1], res[0] / res[1])
    _, ships, plan, turns, kpt = best
    print(f"{who:<22} ships={ships:>2}  plan={plan:<8} turns={turns:>2}  "
          f"kore/turn={kpt:5.2f}  60 idle ships could fly {60 // ships} such fleets")
```

```console
kore / turn            ships=60  plan=N5E4S5W  turns=22  kore/turn=17.49  60 idle ships could fly 1 such fleets
kore / turn / sqrt(n)  ships=21  plan=N5E4S5W  turns=22  kore/turn=13.01  60 idle ships could fly 2 such fleets
kore / turn / n        ships= 3  plan=N2S      turns= 6  kore/turn= 3.33  60 idle ships could fly 20 such fleets
```

![Three bar charts of the same routes: the best fleet is 60 ships per turn, 21 per square root of ships, 3 per ship](/imgs/blogs/kaggle-kore-2022-solutions-18.webp)

The jump at 21 ships is the rectangle becoming legal. Everything else is the logarithm. This exponent also sorts the field:

| Objective | Who used it | What it favours |
| --- | --- | --- |
| kore / turn | Beta bot, 2nd, 4th (with a discount), 5th, 10th | One big fleet, long rich routes |
| kore / turn / √n | 6th (from its code) | The smallest fleet that can fly a full loop |
| kore / turn / n | 1st, 20th | Many small fleets on short routes |

3rd place does not say. The table is not a ranking: 2nd place used the plain Beta objective and beat 6th and 20th, who did not. Read it as a design choice with consequences: dividing by n leaves ships free for something else, and Harm had something else for them to do. In the toy each small fleet sees a fresh board, so twenty of them would not really earn 20 × 3.33; they would strip the same cells.

That is exactly the side effect the winner reports: mining "like a swarm of locusts" that left spots useless, paired with aggressive play so that the depleted ground mattered less.

**Assessment:** a per-ship objective is the right one when ships are the scarce input and have a second use. The strongest evidence that route *quality* alone was not the edge comes from 10th place, whose longer route list "did not make the slightest difference in the scores." The gain came from pairing the search with the ledger and with an objective that priced ships.

### Abandon, and attack from several yards at once

The ledger also powers the two behaviours that, by Team Breakfast's own diagnosis, separated the top layer from the rest. When the incoming damage on a shipyard exceeds anything it can spawn or receive in time, Harm's bot stops pouring ships into a lost cause and "abandons." The comments list the options it weighs: attack another yard with the garrison, rescue fleets that were about to land there, hit the smaller attackers, jump to a friendly yard, or leave and retake the place later. On offence it does the opposite trick, combining fleets from several shipyards into one capture.

![Staggered launches from three yards land 53 ships on one turn](/imgs/blogs/kaggle-kore-2022-solutions-9.webp)

The timing is the whole idea. Fleets that launch together from different distances arrive one by one and are beaten one by one; fleets whose launches are staggered by their distance arrive as one. Harm's addition over the 4th and 5th place versions of the same idea was routing: the converging fleets are steered around the cells where adjacent enemy fleets would damage them, which the 4th-place author admits there was no time for (they "didn't have the time to fix").

**Assessment:** both behaviours fall out of the ledger. Abandoning needs a trustworthy "this yard cannot hold," and a coordinated capture needs the target's strength at one specific future turn. That is why Team Breakfast, with a good forecast but no per-yard strength model it trusted, left both on the to-do list.

### The process, which is the real lesson

Harm worked like a product team: an issue list, version control, a few fixes per iteration, and jmerle's replay visualiser. Version 92 held 1st for weeks and was hard to beat even for its author: "It took me two weeks and 26 updates to get agent V118 that was consistently better in 1v1 matches." V118 led by "about 200 points or so." Then the 2nd-place exploit hit all of Harm's agents at once and the lead flipped daily. The final winner, `V127abandonrescuecollideattack`, was version 127 of 146 and "the last version where I made changes in the rules itself"; the last 19 versions only tuned parameters. Along the way came timing problems (fixed with search optimisation and caching) and memory problems (fixed with cache management). The compute budget was the 3 seconds a turn everyone had; no training hardware is involved anywhere.

**Why it beat 2nd place.** The margin is 15.8 points, on a ladder whose lead flipped daily, so be careful. Without the late exploit the runner-up's best agent was at 1755, about 160 points behind, and that is the fairer measure of the playing-strength gap. The visible differences are the ledger, coordinated captures and abandonment. The runner-up calls fleet safety "the weakest part of my solution," and says fleets lost "large amounts of kore" to attacks. That is the hole a damage ledger fills.

**What the post does not give** is an ablation. There are no win rates per feature, only V118 against V92 and the remark about 200 points. Any claim about which module mattered most, mine included, is an inference.

## 5. Runners-up and the best contrasting approach

### 2nd: basilisk1337, planning and a main shipyard

basilisk1337 added *planning* to every action: if a better option (enough ships to expand, a richer route) arrives within 5 moves, wait and spawn. One main shipyard, the one nearest the enemy, was topped up to 55 to 85% of all ships, with the share depending on how close that enemy was. Two endgame macros converted leads: `big_attack` (a 10 to 15 step operation where several shipyards spawn, funnel ships to one and attack) and `crash_ships` (attacks that cannot capture but whittle a yard down). First expansions were fast and unsafe, which "did noticeably better," with a cap: no new yard while already two or more ahead of the enemy.

![One main shipyard holds 70 percent of the ships, inside the 55 to 85 percent band](/imgs/blogs/kaggle-kore-2022-solutions-10.webp)

The main shipyard is the logarithm again: the 34th ship in a fleet adds little mining, so the marginal ship is worth more as a threat parked where it can land fast. It is a simpler answer than the winner's: rather than timing arrivals from several yards, concentrate first and attack from one.

The macros were ablated, loosely. Agents with only `big_attack` did slightly better than agents with only `crash_ships`, and the best agent had both. Defence changed in three ways: guard ships that mine on short loops and return in time, reinforcements sent as soon as enough exist instead of at the last moment, and reinforcements sent up to 8 steps *late*, because a yard lost for a few turns can often be retaken.

**Assessment:** the main yard buys a credible threat at the price of a single point of failure, and it needs no synchronisation code. For a solo entrant that is a good trade. The honest weak spot is mining safety, where every attempt to be safer lost rating.

**The exploit.** Shared code means shared bugs, and this is the clearest case.

![Tiny inbound fleets keep the victim's first expansion frozen](/imgs/blogs/kaggle-kore-2022-solutions-6.webp)

The Beta bot's expansion code contains `if incoming_hostile_fleets: continue`: do not expand while under attack. Keep one tiny fleet always inbound and the opponent never expands. Shipped only in the final submissions, it added about 150 rating points. The 4th-place author saw the "3-ship fleet coming at my base obviously on an intentional suicide mission" and misread its purpose. Harm could have fixed it, the winner wrote, "but I guess it was the beauty of the basilisk gaze that I could not even make my agent look away." 

**Why three ships?** The rules answer that. The two start yards sit at (5, 15) and (15, 5), so the enemy is 10 cells east and 10 cells south: 20 turns. The plan needs one turn in it, `E9S`, which is 3 characters, and 3 characters need exactly 3 ships. Two ships can only buy 2 characters and cannot make that turn at the right place.

![The raider's route between the real start yards, and timelines showing raids every 20 turns leave a hole while every 19 leave none](/imgs/blogs/kaggle-kore-2022-solutions-20.webp)

A 20-turn flight is visible in 19 observations. A launch every 19 turns therefore leaves no gap at all, which this toy confirms:

```python
# Illustrative toy: how one early exit turns tiny fleets into an expansion lock.
FLIGHT = 20            # E9S from start yard to start yard: 10 cells + 10 cells
READY = 35             # turn on which the victim first wants to expand
END = 120

def airborne(t, every, first=16):
    """(ships, turns to impact) of every raider visible in turn t's observation."""
    return [(3, s + FLIGHT - t) for s in range(first, END, every) if s < t < s + FLIGHT]

gates = {
    "beta: any inbound fleet": lambda raid: not raid,
    "count: raid beats spares": lambda raid: sum(n for n, _ in raid) <= 13,   # 63 - 50
}
for every in (40, 25, 20, 19):
    raiders = len(range(16, END, every))
    row = []
    for name, may_expand in gates.items():
        blocked = sum(not may_expand(airborne(t, every)) for t in range(READY, END))
        row.append(f"{name}: blocked {blocked / (END - READY):4.0%}")
    print(f"raid every {every:>2} turns ({3 * raiders:>2} ships) | " + " | ".join(row))
```

```console
raid every 40 turns ( 9 ships) | beta: any inbound fleet: blocked  46% | count: raid beats spares: blocked   0%
raid every 25 turns (15 ships) | beta: any inbound fleet: blocked  72% | count: raid beats spares: blocked   0%
raid every 20 turns (18 ships) | beta: any inbound fleet: blocked  94% | count: raid beats spares: blocked   0%
raid every 19 turns (18 ships) | beta: any inbound fleet: blocked 100% | count: raid beats spares: blocked   0%
```

Eighteen ships over a hundred turns, and each raid also kills three defenders, so the lock is free in ships. The repair is one comparison: count the inbound ships instead of asking whether any exist. How many finalists had made it? The public code lets me check:

| Agent | Expansion rule when a hostile fleet is inbound |
| --- | --- |
| Beta bot | Skip the yard (`continue`) |
| 1st | Had the weakness in every agent, by the author's own account |
| 4th | Same early exit still in `expansion.py` |
| 5th | Yards with any inbound hostile fleet are filtered out of new expansions |
| 6th, the Beta author | Early exit gone; rejects a site only for a real interaction or superior enemy power |

**Assessment:** the most efficient idea in the competition, and the least transferable as *strength*. It added about 150 points against descendants of one bot and would add nothing against a field that wrote its own. What transfers is the audit. basilisk1337 closed with a line worth keeping: "it's unfortunate that so many solutions were rule based."

### 3rd: ex-Team Durrett, attack exactly when the count works

The cleanest demonstration of "the future is computable." For each enemy shipyard and each attack start turn, the 25-turn simulator estimates the most ships that could defend (garrisons nearby plus ships the enemy can still spawn before impact, given its kore and spawn capacity) against the ships it can bring, including allied fleets it collides with mid-route to merge. If enough ships arrive within 8 turns, it waits. It even shapes mining so each shipyard keeps an attack threat within seven turns. Result: in most of its wins it captured the opponent's *second* shipyard, and it rarely lost from a failed attempt.

![Attack-count bars: 45 against 49 means wait, 66 against 57 means launch](/imgs/blogs/kaggle-kore-2022-solutions-11.webp)

Here is the count with illustrative numbers. The spawn cap comes from the rules code: a yard held for 17 to 33 turns spawns at most 4 ships a turn. Launch now, landing in 6 turns, and the most the target can field is its garrison of 10 plus 4 × 6 = 24 spawns plus 15 ships from a neighbouring yard: 49, against your 45. Wait two turns for a 21-ship miner to come home and the attack lands at t+8 with 66 ships against at most 10 + 32 + 15 = 57. Waiting raised the defence by 8 and the attack by 21. That asymmetry is why the 8-turn wait rule pays.

Three quieter pieces make the count come up favourable more often. The mining plan is constrained so that each yard, after at least seven turns, can hold as many ships as the opponent's nearest yard would; the author says this costs some mining efficiency and gained win rate anyway. A "move" operation shifts ships from a comfortable yard to one that would fall if attacked. And an "escape" operation flies the garrison of a doomed yard to a safe one, the same instinct as the winner's abandon.

The RL story has numbers too: about three weeks of preparation, about one week of training, then a change of direction because "many features can be computed analytically."

**Why it worked here:** the second yard is the moment of greatest weakness. A new yard spawns 1 ship a turn, its owner has just spent 50 ships to found it, and help is several turns away. In this game that is also a doubling of the enemy's production, so capturing it swings twice.

**Assessment:** the most reusable idea among the runners-up, because it turns "should I attack?" into an upper bound on the defence and a lower bound on the attack. The evidence is observational, though: the author points at the best agent's replays, where most wins include the capture and few losses follow a failed one. There is no win rate with the module switched off, and no public code to test.

### 4th: qihuaz, defence first and a route library

qihuaz started with RL, switched after finding the Beta winner, and "rewrote most of the functions." The post states three beliefs: defence beats offence and gets priority; kore you cannot spend fast enough is futile; reactive actions beat proactive ones. Two ideas stand out. A roundtrip attack is "implemented as a mining mission" that must pass one cell at one turn, so an interception also collects kore. And fleet defence has three moves: send a fleet to merge into the attacked one, send a bigger one that absorbs it and changes its path, or send a suicide fleet that weakens the attacker.

![Rectangle, L-shape and library route over the same rich band, plus route counts](/imgs/blogs/kaggle-kore-2022-solutions-12.webp)

Mining took most of the time and held 1st on the leaderboard for a while. The bot precomputed "about 80k+" routes for a centred shipyard, shifted them to each real yard at run time, and could evaluate about 30k per 3-second step across all yards, pruning the rest with heuristics. Irregular shapes through the rich cells beat rectangles. A 3-D "net power map" (cell × future turn, friendly positive, enemy negative) filtered unsafe routes, deliberately short of 100% safety. Once mining had stripped the cells near home, the bot inflated the value of kore near the enemy, because "one more unit of kore mined by me in the risky area is one less unit of kore minable by the enemy."

The [repository](https://github.com/qihuazhong/kore-2022) fills in the machinery. It carries no licence, so here is the central idea as my own pseudocode instead of a copy:

```python
# Paraphrase of the 4th-place design, not its source.
net = zeros(22, 21, 21)                    # turn x board cell
for t in range(22):
    for cell in board:
        net[t][cell] = friendly_ships_that_can_be_here(cell, t) \
                     - enemy_ships_that_can_be_here(cell, t)
smooth = net + shift(net, 1) + shift(net, 2)        # three-turn sum
takeover_risk = first t where smooth[t][yard] < 0   # large if it never happens

may_expand = takeover_risk > 7
kore_value = 1 + 0.7 * f * enemy_controls(cell) + 0.7 * f * enemy_attacks(cell)
# f grows from 0.2 to 1.0 as banked plus incoming kore approaches 3000
```

There is an optimistic and a pessimistic copy of the map. The last line is the "one less unit for the enemy" sentence as arithmetic: a contested cell is worth up to 2.4 times its face value, and more so when you are already rich, because at that point denying the enemy beats adding to a pile you cannot spend.

**The version log as an ablation table.** The README does something no other finalist did: it records version-against-version results. I computed 95% Wilson intervals for all 27 matches.

![Forest plot of 27 version matches; 20 intervals clear fifty percent, and version 0530b at 44 to 6 stands out](/imgs/blogs/kaggle-kore-2022-solutions-21.webp)

| Match | Wins : losses | Win rate (95% CI) | What the log says changed |
| --- | --- | --- | --- |
| 0530b vs 0527c | 44 : 6 | 88% (76 to 94) | Suicide attacks when defending, evacuation, and a "bug(ish)" that sends extra fleets to defend yards |
| 0618b vs 0618a | 40 : 10 | 80% (67 to 89) | Prioritise frontier and enemy kore |
| 0629a vs 0627a | 39 : 11 | 78% (65 to 87) | Spawn calculation uses available kore |
| 0527b vs 0527a | 38 : 12 | 76% (63 to 86) | Expansion site distance |
| 0618a vs 0615a | 37 : 13 | 74% (60 to 84) | Tighter expansion conditions |
| 0627a vs 0625a | 17 : 7 | 71% (51 to 85) | Expand only if takeover risk allows; dynamic kore value |
| 0523a vs 0519a | 18 : 12 | 60% (42 to 75) | Not distinguishable from a coin flip |

The best row is partly an accident. The author left the over-reinforcement in on purpose, noting it "seems to have huge positive effect." Hold that thought for 5th place. The caveats are real: versions bundle several changes, many samples are 30 games or fewer, and beating your own previous version is not the same as climbing the ladder. Seven of the 27 intervals include 50%.

One more fact from the code: the RL that was dropped controlled a single number, the maximum mining distance. That is a sensible first experiment, and it still lost to a formula.

**Assessment:** the strongest *process* evidence in the top ten. The mining library is the famous part, but the log credits defence and valuation with the biggest jumps. The gap the author names, converging fleets hurt by adjacent enemies, is the one the winner closed.

### 5th: 1 Musketeer, a Battlecoder's conservatism

itswin came from [Battlecode](https://battlecode.org/), kept aDg4b's decision sequence, and [published the code](https://github.com/itswin/Kore-2022) under Apache 2.0. Defence computes "the minimum accumulated difference at each time step" between incoming allied and hostile fleets, and spawns and calls for help if it goes negative. When a yard cannot be saved it launches a "hail mary" fleet, which has a sharp side effect: if the enemy has emptied another yard to retake this one, the hail mary captures it, resetting the enemy's spawn capacity on both. Expansion spots score kore raised to the power 1.1 with a Gaussian distance falloff, a bonus for contested tiles, and a danger penalty from the fleet the enemy could send.

![Whittle attack: same 60-ship gap, ratio rises from 1.55 to 2.0](/imgs/blogs/kaggle-kore-2022-solutions-13.webp)

The offence was conservative: coordinated captures first, single-yard captures only when certain (which let the capture fleet fly the richest route), and whittle attacks to extend a lead. The whittle logic is in the author's numbers: "a difference in ships of 120 to 60 is much harder for the opponent to come back from than a difference of 170 to 110." Same gap, higher ratio, and a 50-ship fleet that trades one for one gets you there while forcing the defender to guess how many ships to answer with.

The defence is short enough to quote. This is the core of `defence.py` in the running "Alpha" version:

```python
shipyard_reinforcements = defaultdict(int)
for f in sy.incoming_allied_fleets:
    shipyard_reinforcements[f.eta] += f.ship_count
for f in sy.incoming_hostile_fleets:
    shipyard_reinforcements[f.eta] -= f.ship_count

ship_count = sy.ship_count
reinforcement_diff = 0
ship_deficit = 9e9
for t in range(0, board.size + 1):
    reinforcement_diff += shipyard_reinforcements[t]
    ship_deficit = min(ship_deficit, reinforcement_diff)
```

The first loop puts friendly arrivals as positive numbers on their landing turn; the second subtracts enemy arrivals. The last loop walks 22 turns and keeps the lowest running total. If that minimum is negative, the yard spawns and asks its neighbours for the difference. Order matters: 40 friends landing on turn 6 do not help against 30 enemies landing on turn 4, and a plain total would miss it.

Now look at `ship_count`. It is read and never added, so the yard asks for enough help to win *without its own garrison*. I cannot tell from the code whether that is deliberate. It fits the postmortem, which says exact defence backfired and the bot now overcorrects. And it is the second independent sighting of the same effect: 4th place's bug-ish extra fleets, 5th place's ignored garrison, 10th place's "launch all available right now." In Kore, sending too much help beats sending the right amount, because the attack you can see is rarely the last one, and surplus ships mine or counter-attack from their new yard.

Whittling has a guard worth copying. When it launches, it takes the route with the *least* kore on it, and refuses one that would gather more than 50. A fleet that dies on a yard hands its cargo to the defender, so a doomed attacker should arrive empty. The comments add a negative result: replacing the rough mining estimate with exact collection rates made the agent worse.

**Assessment:** the clearest codebase in the top ten and the one to read first. Its limits are the ones the author admits: conservative captures, a dependence on opponents who respond badly to pressure, and an expansion filter that still leaves it open to 2nd place's raiders.

### 6th: Tau Ceti, the Beta author's second bot

Tau Ceti is egrehbbt, who wrote the Beta bot and then finished behind five agents built on it. There is no solution post. There is code: [andreyd41/kore22](https://github.com/andreyd41/kore22), Apache 2.0, pushed in April 2025, whose README calls it "my best rule-based agent, which achieved 6th place." At 4,882 lines it is more than twice the size of the Beta bot (2,130). The commentary below is my reading of that source; the motives are inference.

**It is the closest published thing to the winner's potential ledger.** For any cell and turn, `RouteChecker` asks how many ships the enemy could have launched to be there (condensed; the visibility guards are cut):

```python
def estimate_power(self, point: Point, time: int) -> int:
    board, max_power = self.board, 0
    for sy, creation_time in self.op_shipyards:
        distance = point.distance_from(sy.point)
        launch_time = time - distance + 1
        if launch_time < creation_time:
            continue
        launched_sy = board.get_shipyard(sy.game_id, launch_time)
        power = launched_sy.ship_count + launched_sy.max_ships_to_spawn * (
            launch_time - creation_time
        )
        if power > max_power:
            max_power = power
    return max_power

def safety_ship_count(self, route: BoardRoute):
    return max(self.estimate_power(point, time)
               for time, point in enumerate(route.points[:-1], 1))
```

`launch_time` is the last turn the enemy could launch and still arrive. `launched_sy` is that yard in the *simulated* future, so fleets that will have landed by then count. The spawn term assumes the yard builds at full capacity until launch. `max_power` takes the strongest yard and does not sum over yards, so two yards attacking together are underestimated. `safety_ship_count` then turns the check around: instead of rejecting a route, it sets the fleet size to one more than the worst case on it. The winner filters routes for a given fleet; 6th place buys the fleet that makes the route safe.

**It fixed its own bug.** The `if incoming_hostile_fleets: continue` line is gone. An expansion is dropped only if a hostile fleet really interacts with the site after arrival, or if the enemy could field more than the yard has left after paying 50 ships. The author of the hole was, among the four top-ten codebases and accounts I could check, the one who had closed it.

**It pads its public plans.** With probability one half, repeated up to three times and only while the string stays legal, the bot appends a random command to the end of a finished plan. The fleet docks before it gets there, so the flight does not change.

![A 7-character plan and the same loop padded to 9 characters; the fleet docks before the extra leg](/imgs/blogs/kaggle-kore-2022-solutions-22.webp)

Who would that fool? Anything that reads the *string*: a human, a pattern matcher, or an imitation learner that copies plan characters from top replays, which would be trained on noise. It would not fool the simulators in this section, which fly the plan and stop at the dock. A fake-convert option that inserts a `C` into small fleets also exists, switched off. I found no result for either, so treat this as a curiosity and not as a proven gain.

The rest is Beta, enlarged. Captures now combine several yards and demand 1.3 times the target's estimated power, where the Beta bot launched 1.2 times from a single yard. Mining scores expected kore per turn over the square root of ships, with a 1.2 bonus for routes that end at frontline yards. After each phase that acts, the board is re-simulated, the same trick as 10th place.

**Assessment:** technically this is a more complete agent than its rank suggests: worst-case safety, coordination, no freeze bug. That it still finished 6th is useful evidence that features do not rank bots by themselves. The author's head start was worth less than three months of other people's tuning.

### 7th to 9th: no writeups

re, R(u)L(e) based agent and Nawatix published neither a post nor code that I could find. Their final ratings, 1659.6, 1649.8 and 1638.5, are all that can be said without guessing.

### 10th: Team Breakfast, a better forecast that stopped paying

Auroreloisy and vladikrajnak planned an RL macro strategy over heuristic micro, then "forgot about RL" when their rules bot reached the top five. Their first goal was making every Beta-bot estimate more accurate.

![Re-rolling the board after each launch stops two yards double-booking one target](/imgs/blogs/kaggle-kore-2022-solutions-14.webp)

The tool was `board.next()`, re-run after every launch when time allowed, so the next shipyard planned against a future that already contained the last decision. It made mining better and the code much slower. The ship-count estimates for captures and safe launches, built on worst cases, stayed too conservative. Of four ways to send help to a besieged yard, the crudest, "launch all available right now," won, perhaps because the ships mine on the way. Their honest finding: in the last two weeks they shipped a delayed first expansion with an early attack, safer routes, safer launches and smarter miner destinations, and every variant scored 1550 to 1600. Their diagnosis of the gap: no coordinated attacks and no abandonment.

The four rescue strategies are the post's most useful experiment. Launch everything at the last moment (the original), launch everything now, launch only when the yard cannot save itself, or gather until there are exactly enough: the second won, and the team calls it "short-sighted." That is the third sighting of over-reinforcement paying. They also report that their careful and careless fleet-attack settings scored the same, and that insisting on 100% safe launches meant "essentially no attack being launched." Expansion ended up simple: expand when there are enough ships, on the spot with the most nearby kore 4 to 8 cells away that is not closer to an enemy yard.

**Why the forecast stopped paying:** once the estimate of a mining route is good enough to rank routes correctly, more precision changes no decisions. 5th place says the same thing more bluntly, that exact collection rates hurt.

**Assessment:** the best negative result in the competition. Their best agent was submitted two weeks before the end, and four separate improvements afterwards landed in one 50-point band. When every variant converges to the same score, the missing piece is a new capability, not a sharper estimate.

### The best learned agents: 13th and 34th

No learned agent made the top 10. The best is Fumihiro Kaneko's 13th place: the plan was imitation then RL, but "due to the complicated action space," imitation alone took the whole competition. The fix: treat each shipyard's actions as a sentence predicted token by token, borrowing [pix2seq](https://arxiv.org/abs/2109.10852) from object detection. A destination token (`HOME`, `FRIEND`, `ENEMY`, `CONSTRUCTION`, `DRIFT`) comes first so the model commits to intent before route; ship counts are split over two tokens; `DO_NOTHING` separates shipyards. The model is an image-captioning stack: [ConvNeXt](https://arxiv.org/abs/2201.03545) blocks with torus-padded convolutions (borrowed from the Hungry Geese winner, see [Hungry Geese](/blog/machine-learning/learn-from-kaggle/kaggle-hungry-geese-solutions)) feeding a transformer encoder-decoder.

![One shipyard's action as tokens: destination, ship count, plan characters, separator](/imgs/blogs/kaggle-kore-2022-solutions-15.webp)

This is [learning from a fixed dataset](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) of top replays, and 1506.0 is 409.5 points below the winner. The comments add practical detail: tokens that are illegal at a position are masked, decoding is greedy, horizontal and vertical flips are the augmentation, and roughly 100,000 frames were needed before the model played sensibly. Adding positional encodings at every attention layer, as in [DETR](https://arxiv.org/abs/2005.12872), improved convergence.

**Assessment:** the representation is the contribution. Token-by-token decoding fits a grammar whose length depends on an earlier token, which a fixed softmax does not. The ceiling is the usual one for imitation: it copied agents rated above it and never planned.

Alexander Samarin's graph neural network finished 34th (1211.6). The write-up names the failure every clone meets: an occasional "ridiculously stupid move" pushes the board into states absent from training data, and errors compound. The fix was fine-tuning with [off-policy](/blog/machine-learning/reinforcement-learning/on-policy-vs-off-policy-a-practical-guide) RL: +1/-1 reward, [TD(λ)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) value targets, clipped importance weights and UPGO advantages. "RL helped to stabilize inference, but sadly it didn't go far beyond that": the agent beat Kore Beta's top rule-based bots about 80% of the time, which in July 2022 was not enough.

The longer [blog version](https://astralord.github.io/posts/applying-graph-neural-networks-to-kaggle-competition/) shows how the public timetable enters a network. The input is a graph over 21 × 21 cells and 12 future steps, with separate edge types for time, latitude and longitude, so forecast fleets are node features instead of something to infer. Actions are binned into 16 classes by maximum plan length, and a recurrent head writes the path. The network had to be shrunk to fit the turn limit.

**Assessment:** feeding the simulator's forecast to the learner is the right idea, and the one learned design here that uses what made the rule bots strong. It ran out of inference time before it ran out of ideas.

### Other learners in public repositories

Three more repositories show how widely this was tried. I could not tie the first two to a leaderboard rank, so take them as designs, not results.

- [khanhvu207/kore2022](https://github.com/khanhvu207/kore2022) translates observations into plans with a transformer, trained on about 200 million tuples from the top five submissions: an 18-channel board through a 12-layer ResNet, 60% of board pixels dropped as augmentation, 20 epochs on two A100s. Its logbook has a good debugging note. The model was stuck at 0.666 accuracy, the majority class, until batch normalisation was removed.
- [Lgeu/kore2022](https://github.com/Lgeu/kore2022) is the other road: a C++ engine with a small incrementally updated value network (NNUE) and MCTS, the chess-engine recipe with a 2.8-second budget. It is the nearest thing to the search agent several teams wished for.
- [yoonniverse/kore2022-public](https://github.com/yoonniverse/kore2022-public) goes from imitation to PPO. By member names it looks like Team RL, 52nd at 1103.2, though the repository does not say so.

### Beyond the top ten: the other writeups

**Rules, mid-table.** kmest (17th) is the Beta bot plus a 20-turn `board.next()` forecast, with greedy spawning capped at 21 ships, the size that unlocks a 7-character plan; [code here](https://github.com/mhal-teddy/kore2022_public). All Your Base (20th) treated Kore as economics: the net present value of a new ship and a new base at a 1% discount rate, 30-turn "balance-of-power" matrices, an exact route finder in a [companion post](https://www.kaggle.com/competitions/kore-2022/discussion/336804). Adding time and plan length as graph dimensions makes the graph acyclic, so one forward pass finds the best path in 0.05 to 0.15 seconds where Dijkstra fails on kore's negative costs. The [code](https://github.com/andrewtratz/kore) is public (MIT), with about 661,500 vertices and 40 million edges per search. Its objective is kore per time per ship, the winner's choice reached from economics. A LightGBM model of end-of-game value was tried and rejected. Julien Cardinal (60th), in a first competition, used A* pathfinding for every function ([repo](https://github.com/Kreyparion/Astar-Kore22-Competition)).

**Search, attempted.** Nebula (19th) rewrote the pure-Python engine in Rust, packing each plan symbol into 4 bits so an 8-symbol plan fits one 32-bit integer, to run [MCTS](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago) with heuristic-proposed actions. The speed-up was real: about 12.9 ms per step in Python against 0.08 ms in Rust over 100 games, roughly 160 times. A couple of thousand simulations per turn still lost to a rules baseline, so the baseline shipped. **Assessment:** a fast engine is necessary for search and not sufficient; the missing part was a good set of candidate actions to search over, which is what the rule bots had spent three months on.

**Learning, below the rules.** Kirderf (55th) built RL beside an Optuna-tuned rules bot and found that "adding some rule based to the RL choices helped a lot," but the rules won. Tong Hui Kang (110th) cut flight plans to 3 classes (build, vertical-first boomerang, horizontal-first boomerang) × 21×21 targets, reported 80% validation accuracy, and still could not beat the tutorial's balanced bot. The thread later found why: the accuracy was leakage. The features let the model recover the previous turn's action, so it was predicting the past. **Assessment:** the most useful failure in the forum. If a clone scores well offline and plays badly, check whether the label is visible in the input before touching the architecture.

**The Beta.** Beside aDg4b's winning post, masaishi (8th of 58) shared reflections: tabular Q-learning "did not score well at all," while the leaders were "a few modifications to the example."

## 6. What did not work

- **RL, planned or tried and abandoned.** Harm (1st) joined for RL. ex-Team Durrett (3rd) dropped it after about a week of training because "many features can be computed analytically." qihuaz (4th) became "convinced that RL alone cannot win." Team Breakfast (10th) "forgot about RL." Below the top ten, RL (55th), tabular Q-learning (Beta 8th) and a plan-class imitation model (110th) all lost to rules.
- **Search on the stock simulator.** Team Breakfast found "the Kaggle simulator was way too slow." Nebula (19th) rewrote it in Rust, but MCTS arriving with 1 to 2 weeks left lost to its author's own rules baseline.
- **More routes, by themselves.** Team Breakfast's bigger route list "did not make the slightest difference in the scores." The winner's routes worked because they fed a ledger and a per-ship objective. More precise estimates did not help either: exact collection rates made 5th place worse.
- **Exact defence.** Sending exactly the missing defenders backfired for 5th place; a yard under attack gets attacked again. 4th and 10th place found the same from the other direction: oversized and early help was better.
- **Safer mining for 2nd place.** "Making mining safer gave me worse results." 4th, 10th and 20th place also stopped short of 100% safety, because a worst case that never happens still costs income every turn.
- **Validation accuracy as a proxy.** The 80% classifier (110th) was reading its own previous action.
- **Trusting the ladder.** The lead between 1st and 2nd flipped daily at the end; the winner called convergence "a bit unstable."

## 7. Lessons

1. **When the future is computable, write the simulator first.** Public flight plans put a forward model in six of the seven documented top-10 agents. Count what the enemy *could* launch as well as what it has: in the toy above, the parked garrison removed far more routes than the visible fleet.
2. **A strong open baseline sets the meta.** All seven documented top-10 agents start from one Beta bot, and its author, entering with an improved version, finished 6th.
3. **Shared code means shared bugs.** One `continue` was worth about 150 points to the player who read the baseline adversarially.
4. **Timing beats mass.** Coordinated arrivals, waiting for a merge, and abandoning a lost yard were the features Team Breakfast named as the gap to the top.
5. **Price the scarce input.** Dividing by ships, by their square root or not at all changes the best fleet from 3 to 21 to 60. Decide what idle ships are for before choosing.
6. **Be generous in defence.** Three teams found independently that sending too much help beats sending the exact amount.
7. **Log version against version.** 4th place's win-loss log is the only real ablation table in the top ten, and it cost one line per version. Add an interval: a 60% result over 30 games proves nothing.
8. **Treat the agent as a software product.** Issue list, version control, replay visualiser, then 19 final versions of pure parameter tuning (1st).
9. **Actions with grammar are hard for learners.** Variable-length strings cost the best imitation entry the whole competition (13th), on top of the usual [credit assignment](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) problem, and clone errors compound off-distribution (34th).

**If you enter a competition like this:** read the environment source on day one and note what the opponent reveals; if there was a Beta, start from its best public bot and audit its early exits (`continue`, "skip if under attack") as an attacker would; write your own fast roll-forward; put every tunable into parameters early; and test each version 1v1 against your previous best before you burn a submission.

Kore opens what this series calls the rules-strike-back era. The next post, [Lux AI Season 2](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions), continues it with rules and forward simulation on top and the best RL agent at 4th; Harm Buisman finished 5th there, and egrehbbt took 3rd in Lux AI Season 3. For the era before, see [Google Research Football](/blog/machine-learning/learn-from-kaggle/kaggle-google-research-football-solutions) and [Santa 2020](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2020-candy-cane-solutions); for why planners win when the model is known, [RL for game playing, from Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago).

## References

Ranks and ratings come from the final leaderboard, read through Kaggle's API.

**Competition**

- [Kore 2022 overview](https://www.kaggle.com/competitions/kore-2022/overview)
- [Final leaderboard](https://www.kaggle.com/competitions/kore-2022/leaderboard)
- [Kore 2022 Beta](https://www.kaggle.com/competitions/kore-2022-beta)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Harm Buisman | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/harm-buisman-1st-place-solution) | none found | none found |
| 2nd | basilisk1337 | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/basilisk1337-2nd-place-solution-rule-based) | none found | none found |
| 3rd | ex-Team Durrett | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/ex-team-durrett-3rd-place-solution-attack-the-oppo) | none found | none found |
| 4th | qihuaz | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/qihuaz-4th-place-solution-rule-based) | [repo](https://github.com/qihuazhong/kore-2022) | none found |
| 5th | 1 Musketeer | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/1-musketeer-1-musketeer-5th-place-solution-rules-b) | [repo](https://github.com/itswin/Kore-2022) · [defence.py](https://github.com/itswin/Kore-2022/blob/545509fe2dc68a52148e0fd4b5507adfbbba9789/src/Alpha/defence.py) | [Battlecode](https://battlecode.org/) |
| 6th | Tau Ceti | no writeup | [repo](https://github.com/andreyd41/kore22) · [board.py](https://github.com/andreyd41/kore22/blob/2f045936d8182015668dc6c942f36c99368af872/src/board.py#L507) · [helpers.py](https://github.com/andreyd41/kore22/blob/2f045936d8182015668dc6c942f36c99368af872/src/helpers.py#L52) | none found |
| 7th | re | no writeup | none found | none found |
| 8th | R(u)L(e) based agent | no writeup | none found | none found |
| 9th | Nawatix | no writeup | none found | none found |
| 10th | Team Breakfast | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/team-breakfast-10th-place-solution-team-breakfast) | none found | none found |
| 13th | Fumihiro Kaneko | [discussion](https://www.kaggle.com/competitions/kore-2022/discussion/337476) | none found | see Papers |
| 17th | kmest | [discussion](https://www.kaggle.com/competitions/kore-2022/discussion/336826) | [repo](https://github.com/mhal-teddy/kore2022_public) | none found |
| 19th | Nebula | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/nebula-writing-a-fast-simulator) | none found | none found |
| 20th | All Your Base | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/all-your-base-20th-place-solution-rule-based-econo) · [optimal paths](https://www.kaggle.com/competitions/kore-2022/discussion/336804) | [repo](https://github.com/andrewtratz/kore) | none found |
| 34th | Alexander Samarin | [discussion](https://www.kaggle.com/competitions/kore-2022/discussion/339774) | [notebook](https://www.kaggle.com/code/alexandersamarin/kore-graph-neural-network) | [blog post](https://astralord.github.io/posts/applying-graph-neural-networks-to-kaggle-competition/) |
| 55th | Kirderf | [discussion](https://www.kaggle.com/competitions/kore-2022/discussion/340088) | none found | none found |
| 60th | Julien Cardinal | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/julien-cardinal-60th-place-solution-a-algorithm-fo) | [repo](https://github.com/Kreyparion/Astar-Kore22-Competition) | none found |
| 110th | Tong Hui Kang | [discussion](https://www.kaggle.com/competitions/kore-2022/discussion/327977) | none found | none found |
| Beta 1st | aDg4b | [writeup](https://www.kaggle.com/competitions/kore-2022-beta/writeups/adg4b-1st-place-solution) | [repo](https://github.com/w9PcJLyb/kore-beta-bot) | none found |
| Beta 8th | masaishi | [writeup](https://www.kaggle.com/competitions/kore-2022-beta/writeups/masaishi-my-reflections) | none found | none found |

**Code and earlier work**

- [Kore rules engine in kaggle-environments](https://github.com/Kaggle/kaggle-environments/tree/master/kaggle_environments/envs/kore_fleets)
- [Koreye replay visualiser](https://jmerle.github.io/koreye-2022/)
- [khanhvu207/kore2022, imitation transformer](https://github.com/khanhvu207/kore2022)
- [Lgeu/kore2022, NNUE and MCTS](https://github.com/Lgeu/kore2022)
- [yoonniverse/kore2022-public, imitation then PPO](https://github.com/yoonniverse/kore2022-public)

**Papers**

- [Pix2seq: a language modeling framework for object detection](https://arxiv.org/abs/2109.10852)
- [DETR: end-to-end object detection with transformers](https://arxiv.org/abs/2005.12872)
- [ConvNeXt: a ConvNet for the 2020s](https://arxiv.org/abs/2201.03545)

**Related posts on this blog**

- [Halite IV solutions](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions)
- [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work)
- [Dyna-Q and planning with a model](/blog/machine-learning/reinforcement-learning/dyna-q-and-planning-with-a-model)
- [Hungry Geese solutions](/blog/machine-learning/learn-from-kaggle/kaggle-hungry-geese-solutions)
- [Offline RL from fixed datasets](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets)
- [On-policy vs off-policy](/blog/machine-learning/reinforcement-learning/on-policy-vs-off-policy-a-practical-guide)
- [n-step returns and TD(λ)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda)
- [RL for game playing, Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago)
- [The credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem)
- [Lux AI Season 2 solutions](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions)
- [Google Research Football solutions](/blog/machine-learning/learn-from-kaggle/kaggle-google-research-football-solutions)
- [Santa 2020 solutions](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2020-candy-cane-solutions)
