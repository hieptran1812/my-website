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
readTime: 18
---

> **TL;DR.** Kore 2022 (April to July 2022, 469 teams, $15,000 split evenly over the top five) is a 1v1 game on a 21×21 wraparound board: you mine a resource called kore with fleets whose routes are written as strings like `N5E5S5W`, and every launched route is visible to your opponent. Harm Buisman won at 1915.5, 15.8 rating points ahead of basilisk1337, with a rule-based bot plus a tree search over almost every possible route. All of the top five, and the 10th, built on one open-sourced bot: the winner of the three-week Kore Beta. Four teams in the top ten planned or tried RL first and dropped it. The best learned agent, an imitation model that treated actions as a language, finished 13th. **The one lesson:** when launched plans are public and the rules are deterministic, the future is computable, and a simulator plus hand-written phases beats a learner that has to rediscover arithmetic.

![Approach strip for Kore 2022: the Rules family is lit, Search, Imitation, RL self-play and Hybrid are not](/imgs/blogs/kaggle-kore-2022-solutions-1.webp)

The strip above is this series' running scoreboard: five families of game agent, one lit box per competition. Kore's light sits on Rules, the same box [Halite IV](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions) lit two years earlier. That is not a coincidence. Kore is Halite's descendant: same 21×21 wraparound board, same mine-and-bank economy, same shipyards. Kaggle changed two things, and both pushed further toward rules. It made the game two-player, and it replaced per-ship moves with fixed, public flight plans.

Why light Rules when the winner runs a real tree search? Because the search lives inside hand-written phases (defend, attack, expand, mine, spawn) that decide *what* to search for; it only picks the path for an objective a rule already chose.

One thing from the series opener, [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work), matters here: the ladder gives each submission a Gaussian skill rating starting at μ = 600, and only win, loss or draw moves it. Margin is ignored.

## 1. The game in 60 seconds

Picture a board game for two. The table is a 21×21 grid whose edges wrap like Pac-Man. Each square holds some kore. You start with one shipyard and 500 kore in the bank. A shipyard does one thing per turn: it either buys ships at 10 kore each, or it launches a fleet with a written flight plan. That plan is the only control you ever have over the fleet. Once it leaves, it flies the string and nothing else.

![Game card: a 21x21 wraparound board shaded by kore, two point-symmetric shipyards, a blue fleet flying the box loop N5E5S5W, and the action space, costs, combat rule and per-step time annotated](/imgs/blogs/kaggle-kore-2022-solutions-2.webp)

The plan language is tiny. A letter turns the fleet and moves it one cell; a number after it adds that many more cells in the same direction; the last letter repeats until something happens. So `N5E5S5W` flies six north, six east, six south, then west until it lands home on a 6×6 loop, mining every cell it passes. A fleet that docks at one of your shipyards banks its cargo. A fleet of 50 or more ships can end its plan with `C` and turn into a new shipyard.

Combat is arithmetic. On a shared cell the larger fleet survives minus the largest loser's size, and a tie destroys all. Adjacent enemy fleets damage each other by ship count. A fleet that outnumbers an enemy shipyard's garrison captures it. After 400 turns the player with more kore wins, unless someone was eliminated first.

As an [MDP](/blog/machine-learning/reinforcement-learning/markov-decision-processes):

| Element | Kore 2022 |
| --- | --- |
| State | Kore per cell, every shipyard (owner, ships, turns held), every fleet (owner, ships, cargo, remaining plan string) |
| Information | Full: the opponent's remaining flight plans are part of your observation |
| Action | Per shipyard per turn: `SPAWN n` or `LAUNCH n` with a plan string |
| Reward | Win or lose at turn 400 (kore banked) or at elimination |
| Opponent | One, on a skill-rating ladder |
| Time budget | 3 s per turn plus a 60 s overage bank (see below) |
| Dynamics | Deterministic |

The per-step time limit is not on the competition's Overview page, and the writeup bank this series is built on marks it unverified. The `kore_fleets` spec in the open-source kaggle-environments package (version 1.2.0) sets `actTimeout: 3` seconds and `remainingOverageTime: 60` seconds, so I state those as the environment default, not a confirmed competition setting. The winner's comments fit an overage bank: he tuned his search depth "based on the amount of time I still had on the bench." The submission size limit is unverified.

One quieter rule matters later: a shipyard spawns at most 1 ship per turn when new, rising step by step to 10 per turn once held for 294 turns. So "how many defenders can the enemy build before my attack lands" has an exact answer.

## 2. What made it hard: the action is a string, and its grammar depends on fleet size

In Halite you moved each ship one square. In Kore you write a program for each fleet, and the length of the program you may write depends on how many ships are in it: at most $\lfloor 2 \ln n \rfloor + 1$ characters for a fleet of $n$ ships. Mining depends on size too: a fleet takes $\min(\ln(n)/20,\ 0.99)$ of each cell's kore as it passes.

![Two stacked bar panels over fleet sizes 1, 2, 3, 5, 8, 13, 21, 34 and 55: the maximum flight-plan length steps from 1 to 9 characters at Fibonacci thresholds, and the share of a cell mined per turn rises from 0 to 20 percent](/imgs/blogs/kaggle-kore-2022-solutions-3.webp)

Recomputed from the formulas, the plan-length thresholds land exactly on the Fibonacci numbers: 1 ship buys a 1-character plan, 2 ships 2, 3 ships 3, 5 ships 4, 8 ships 5, 13 ships 6, 21 ships 7, 34 ships 8, 55 ships 9. A closed rectangle like `N5E5S5W` needs 7 characters, so 21 ships. A one-ship fleet mines nothing at all ($\ln 1 = 0$), 21 ships take 15.2% of each cell, and 55 ships only 20%. The mining curve is logarithmic, so the 34th ship adds far less than the 3rd.

Every launch trades economy against safety against reach: bigger fleets fly richer routes but mine less per ship, and ships in flight do not defend. For a neural network this action space is miserable: not a fixed set of logits but a variable-length string whose legal grammar depends on a number in the same action. The 13th-place author spent the competition just making it learnable (section 5).

For a programmer, though, the same rules are a gift. Here is the sentence from the 3rd-place writeup that explains the whole leaderboard:

> "One of the characteristics of the competition is that it's easy to estimate the future state of the fleet with some accuracy since the flight plan of the departed fleets has already been determined."

![Three frames of the same 9 by 9 board crop at t, t+3 and t+6: a red 12-ship fleet with the visible plan E6S advances along its dotted future path, and at t+6 its predicted cell is ringed next to a blue shipyard](/imgs/blogs/kaggle-kore-2022-solutions-4.webp)

Every fleet in the air is a train on a published timetable. The 3rd-place agent simulated 25 turns ahead assuming no new orders; the winner kept a damage ledger for every cell at every future turn. Neither had to learn the opponent's fleets, because the opponent had printed them. In RL terms, Kore hands you a perfect model for most of the state, which is the setting where [planning with a model](/blog/machine-learning/reinforcement-learning/dyna-q-and-planning-with-a-model) beats learning from scratch.

## 3. The scorecard

Ratings come from the final leaderboard via Kaggle's API; families and ideas come from each team's solution post.

| Rank | Team | Rating | Family | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | Harm Buisman | 1915.5 | Rules | Beta bot + per-cell, per-turn damage ledger + tree search over nearly all routes; "abandon" defence; distributed shipyard attacks | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/harm-buisman-1st-place-solution) |
| 2 | basilisk1337 | 1899.7 | Rules | Beta bot + 5-move planning, one main shipyard holding 55 to 85% of ships, `big_attack` and `crash_ships`, the first-expansion exploit | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/basilisk1337-2nd-place-solution-rule-based) |
| 3 | ex-Team Durrett | 1743.5 | Rules | Beta bot + 25-turn simulator; attack the opponent's second shipyard only when the count says it falls | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/ex-team-durrett-3rd-place-solution-attack-the-oppo) |
| 4 | qihuaz | 1742.9 | Rules | Beta bot, most functions rewritten; defence prioritised over offence | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/qihuaz-4th-place-solution-rule-based) |
| 5 | 1 Musketeer | 1728.9 | Rules | Beta bot's decision order; "whittle" attacks; a Battlecode veteran's approach | [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/1-musketeer-1-musketeer-5th-place-solution-rules-b) |
| 6 to 9 | Tau Ceti, re, R(u)L(e) based agent, Nawatix | 1673.5 to 1638.5 | Unknown | No solution post found in the forum | no writeup |
| 10 | Team Breakfast | 1621.5 | Rules | Beta bot + `board.next()` lookahead; aggressive early attack | [writeup](https://www.kaggle.com/competitions/kore-2022/discussion/340159) |
| 13 | Fumihiro Kaneko | 1506.0 | Imitation | Actions as a token sequence; pix2seq-style encoder-decoder | [writeup](https://www.kaggle.com/competitions/kore-2022/discussion/337476) |
| 34 | Alexander Samarin | 1211.6 | Imitation + RL | Graph neural network on the torus, imitation then off-policy RL fine-tuning | [writeup](https://www.kaggle.com/competitions/kore-2022/discussion/339774) |

![Horizontal bars of final ratings from 1100 to 1950: Rules bars at ranks 1 to 5 and 10 tagged Beta-bot base, grey no-writeup bars at 6 to 9, imitation bars at 13 and 34, and a 156-point bracket between 2nd and 3rd](/imgs/blogs/kaggle-kore-2022-solutions-5.webp)

Two things stand out. First, the "Beta-bot base" tag: the posts for 1st to 5th and 10th each open by saying they started from egrehbbt's Kore Beta winner (the writeup bank credited places 1 to 4; the 5th and 10th posts say it too). Second, the shape. The top two sit 15.8 points apart, then there is a 156.2-point cliff to a cluster of three within 14.6 points. The 2nd-place author's own number explains part of that cliff: his best agent *without* the late exploit was rated 1755, so the exploit was worth 144.7 points by subtraction, which matches his "~150."

### The Beta that set the meta

Kore 2022 Beta ran three weeks (March 17 to April 7, 2022) for 58 teams and swag. aDg4b (egrehbbt) won at 1606.6, ahead of More Kore! (1491.8) and MarkHaoxiang (1450.6). His post describes "a simple rules-based agent which sequentially performs some basic operations": shipyard defence, shipyard attack, direct attack, adjacent attack, expansion, mining, spawning. Then he published [the code](https://github.com/w9PcJLyb/kore-beta-bot), six days before the main competition opened. (The writeup bank lists this post as "not read"; I read it.) That sequence decided Kore 2022 before it started: everyone serious had a legible agent in week one and spent three months improving the same seven phases.

## 4. The winning solution, explained

Harm Buisman's post opens with the plot twist of this whole series era: "I joined this competition to get into reinforcement learning." He then started playing with the Beta bot, climbed fast "mainly by changing the expansion strategy," and decided to see how far rules would go. According to Kaggle's diff he added 5,923 lines and removed 777.

### The inherited skeleton

The Beta bot is a pipeline of phases, each consuming ships and kore the previous phases left over. Harm kept the order and rewrote the insides:

| Phase | Beta bot (egrehbbt) | Harm's change |
| --- | --- | --- |
| Shipyard defence | Spawn or pull exactly the missing defenders | If hopeless, "abandon": attack elsewhere, rescue fleets, or retake the yard later |
| Fleet attacks | Direct interception, suicidal adjacent attacks | Scored separately; a direct attack is "a mining route with an attack included" |
| Shipyard attacks | Exact ship count to capture | Combine fleets from several shipyards, routed around adjacent damage |
| Expansion | Build when kore exceeds spawn capacity | Spot score balancing kore, crowding and damage |
| Mining | Many routes, best kore per turn | Tree search over almost all routes, kore per ship per turn |
| Spawning | Until the fleet outnumbers the enemy's | When not mining or kore is plentiful |

Two new structures carry everything.

### Structure 1: the board-state ledger

"For each point on the board, for each point in time the agent keeps a ledger of the actual damage and the damage potential of both myself and my opponent." Read that against frame 3 of the filmstrip above. Because launched plans are fixed, *actual* damage is a deterministic forecast: this red fleet will be on this cell at turn t+6 with 12 ships. *Potential* damage covers what has not launched yet: the ships sitting in each shipyard, and how far they could reach by each turn.

With that table every phase becomes a lookup. Is this route safe? Sum enemy potential along its cells at the turns we will be there. Can this shipyard hold? Compare incoming damage against garrison plus spawns plus reinforcements that arrive in time. He did not use the environment's `board.next()`, which cannot easily account for fleets launched this same turn from several shipyards; he built his own tracker.

### Structure 2: route search

The routing module takes an objective from a phase (mine toward these destinations, intercept that fleet) and scores "(almost all) potential routes that could be chosen." In the comments he adds the mechanics: a tree search whose depth is a context-dependent maximum route length, pruned by the flight-plan length the fleet is allowed, complexity tuned to remaining time, and caches that persist between turns, such as maximum plan length per fleet size. Destinations come from a separate redistribution rule driven by attack risk.

Here is a baby version. It is an illustrative toy, not Harm's code (his was never published): it enumerates two route shapes, out-and-back and rectangle loops, flies each with Kore's real movement and mining rules on a random board with one rich patch, and keeps the best kore per turn for each fleet size.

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

At 21 ships the 7-character budget unlocks the rectangle through the rich patch, and kore per turn quadruples versus 3 ships (13.01 against 3.33). Kore per *ship* per turn falls the whole way (1.109, 0.769, 0.619): the logarithm in the mining rate. And the 8-ship fleet gains nothing from its 5-character budget, because the toy only knows 3- and 7-character shapes. That is the point of Harm's version: a search over almost every legal string finds the 5-character dogleg the toy cannot see ("in every game I watched you had a new route I had never seen before," wrote the 5th-place author). His objective was the last column, kore per ship per tick, which rewards short, efficient routes over big fleets.

The side effect, in his words: mining "like a swarm of locusts" that left spots useless, which he paired with aggressive play.

### The process, which is the real lesson

Harm worked like a product team: an issue list, version control, a few fixes per iteration, and jmerle's replay visualiser. Version 92 held 1st for weeks and was hard to beat even for him: "It took me two weeks and 26 updates to get agent V118 that was consistently better in 1v1 matches." V118 led by "about 200 points or so." Then the 2nd-place exploit hit all his agents at once and the lead flipped daily. The final winner, `V127abandonrescuecollideattack`, was version 127 of 146 and "the last version where I made changes in the rules itself"; the last 19 versions only tuned parameters. Along the way he hit timing problems (fixed with search optimisation and caching) and memory problems (fixed with cache management).

## 5. Runners-up and the best contrasting approach

### 2nd: basilisk1337, planning and a main shipyard

basilisk1337 added *planning* to every action: if a better option (enough ships to expand, a richer route) arrives within 5 moves, wait and spawn. He kept 55 to 85% of all ships in one main shipyard nearest the enemy, since the logarithmic mining curve means most ships are not needed for mining. Two endgame macros converted leads into wins: `big_attack` (a 10 to 15 step operation where several shipyards spawn, funnel ships to one and attack) and `crash_ships` (attacks that cannot capture but whittle a shipyard down). Agents with both turned on did best. He expanded fast and unsafely, which "did noticeably better." Then the exploit, because shared code means shared bugs.

![Time lanes over turns 20 to 70 with illustrative timing: overlapping tiny 3-ship attacker fleets keep the victim's incoming-hostile flag continuously true so its first expansion is skipped every turn, while the same victim without harassment expands around turn 35](/imgs/blogs/kaggle-kore-2022-solutions-6.webp)

The Beta bot's expansion code contains `if incoming_hostile_fleets: continue`: do not expand while under attack. Keep one tiny fleet always inbound and the opponent never expands. Shipped only in his final submissions, it added about 150 rating points. The 4th-place author saw the "3-ship fleet coming at my base obviously on an intentional suicide mission" and misread its purpose; the 5th-place author had removed the line early because it looked strange. He could have fixed it himself, Harm wrote, "but I guess it was the beauty of the basilisk gaze that I could not even make my agent look away." basilisk1337 closed with a line worth keeping: "it's unfortunate that so many solutions were rule based."

### 3rd: ex-Team Durrett, attack exactly when the count works

The cleanest demonstration of "the future is computable." For each enemy shipyard and each attack start turn, the 25-turn simulator estimates the most ships that could defend (garrisons nearby plus ships the enemy can still spawn before impact, given its kore and spawn capacity) against the ships it can bring, including allied fleets it collides with mid-route to merge. If enough ships arrive within 8 turns, it waits. It even shapes mining so each shipyard keeps an attack threat within seven turns. Result: in most of its wins it captured the opponent's *second* shipyard, and it rarely lost from a failed attempt.

### 4th, 5th and 10th

qihuaz (4th) rewrote most of the Beta bot's functions and put defence before offence. 1 Musketeer (5th), a Battlecode veteran, kept aDg4b's decision sequence and pioneered the "whittle attacks" 2nd place credits. Team Breakfast (10th) rolled future boards with `board.next()` after every launch when time allowed, and their early attack troubled several top-5 players.

### The best learned agents: 13th and 34th

No RL or imitation agent appears in the top 10. The best learned entry is Fumihiro Kaneko's 13th place, and it is genuinely clever. He planned imitation then RL, but "due to the complicated action space," imitation alone took the whole competition. His fix: treat each shipyard's actions as a sentence predicted token by token, borrowing pix2seq from object detection. Plan characters are tokens; a destination token (`HOME`, `FRIEND`, `ENEMY`, `CONSTRUCTION`, `DRIFT`) comes first so the model commits to intent before route; ship counts are split over two tokens; `DO_NOTHING` separates shipyards. The model is an image-captioning stack: ConvNeXt blocks with torus-padded convolutions (borrowed from the Hungry Geese winner, covered in the same-wave *Hungry Geese* post) feeding a transformer encoder-decoder. This is [learning from a fixed dataset](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) of top replays, and 1506.0 is 409.5 points below the winner.

Alexander Samarin's graph neural network finished 34th (1211.6), and his linked write-up names the failure every clone meets: an occasional "ridiculously stupid move" no expert would make pushes the board into states absent from training data, and errors compound. He fine-tuned with [off-policy](/blog/machine-learning/reinforcement-learning/on-policy-vs-off-policy-a-practical-guide) RL: +1/-1 reward, [TD(λ)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) value targets, clipped importance weights and UPGO advantages. "RL helped to stabilize inference, but sadly it didn't go far beyond that": the agent beat Kore Beta's top rule-based bots about 80% of the time, which in July 2022 was not enough.

## 6. What did not work

- **RL, tried and abandoned by four of the top ten.** Harm (1st) joined for RL. qihuaz (4th) "started off with Reinforcement Learning but soon switched," convinced "RL alone cannot win this competition." ex-Team Durrett (3rd) spent about three weeks preparing RL and dropped it after about a week of training because "many features can be computed analytically." Team Breakfast (10th) "forgot about RL" once their rules bot reached the top 5.
- **Tree search on the stock simulator.** Team Breakfast considered it, but "the Kaggle simulator was way too slow," and they did not want to rewrite it. The winner wrote his own state tracker instead.
- **More routes, by themselves.** Team Breakfast enlarged their route set and saw "how little, if any, improvement it brought." The winner's routes worked because they fed a ledger and a per-ship objective.
- **Safer mining for 2nd place.** "Making mining safer gave me worse results": his safety measure was too crude.
- **Trusting the ladder.** The lead between 1st and 2nd flipped daily in the final period; the winner called convergence "a bit unstable."

## 7. Lessons, and what to do in the next game like this

1. **When the future is computable, write the simulator first.** Public, fixed flight plans made a 25-turn forecast accurate enough to decide attacks (3rd) and a per-cell damage ledger the backbone of the winner.
2. **A strong open baseline sets the meta.** Six of the top ten posts start from one Beta bot.
3. **Shared code means shared bugs.** One `continue` was worth about 150 points to the player who read the baseline adversarially.
4. **Treat the agent as a software product.** Issue list, version control, replay visualiser, then 19 final versions of pure parameter tuning (1st).
5. **Actions with grammar are hard for learners.** Variable-length strings whose legal length depends on the same action's ship count cost the best imitation entry the whole competition (13th), on top of the usual [credit assignment](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) problem.
6. **Imitation drifts; RL fine-tuning stabilises but does not lift.** Clone errors compound off-distribution (34th).

**If you enter a competition like this:**

- Read the environment source on day one. Note what is deterministic and what the opponent reveals. If launched commitments are visible, build a forward ledger before anything else.
- If there was a Beta, start from its best public bot, then audit its early-exit conditions (`continue`, `return`, "skip if under attack") as an attacker would.
- Write your own fast state roll-forward; the official simulator is for scoring, not search.
- Put every tunable into parameters early, so the last weeks are tuning, not rewrites.
- Keep a replay visualiser open, and test each new version against your previous best in 1v1 before you burn a submission.

Kore opens what this series calls the rules-strike-back era. The next post, *Lux AI Season 2*, continues it with rules and forward simulation on top and the best RL agent at 4th; Harm Buisman finished 5th there, and egrehbbt took 3rd in Lux AI Season 3. For the era before, see [Google Research Football](/blog/machine-learning/learn-from-kaggle/kaggle-google-research-football-solutions) and [Santa 2020](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2020-candy-cane-solutions); for why planners win when the model is known, [RL for game playing, from Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago).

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
- 10th, Team Breakfast: [writeup](https://www.kaggle.com/competitions/kore-2022/discussion/340159)
- 13th, Fumihiro Kaneko: [writeup](https://www.kaggle.com/competitions/kore-2022/discussion/337476)
- 34th, Alexander Samarin: [writeup](https://www.kaggle.com/competitions/kore-2022/discussion/339774)
- Kore 2022 Beta 1st, aDg4b: [writeup](https://www.kaggle.com/competitions/kore-2022-beta/writeups/adg4b-1st-place-solution)

**Code**

- Kore 2022 Beta 1st, aDg4b: [w9PcJLyb/kore-beta-bot](https://github.com/w9PcJLyb/kore-beta-bot)
- Environment spec and rules code (time limit, plan length, mining, spawn thresholds): [kaggle-environments kore_fleets](https://github.com/Kaggle/kaggle-environments/tree/master/kaggle_environments/envs/kore_fleets)

**Papers and other sources**

- 34th, Alexander Samarin: [Applying graph neural networks to a Kaggle competition (blog post)](https://astralord.github.io/posts/applying-graph-neural-networks-to-kaggle-competition/)
