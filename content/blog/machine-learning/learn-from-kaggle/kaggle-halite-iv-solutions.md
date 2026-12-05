---
title: "Halite IV on Kaggle: the winner spent a month on deep RL, then won with 11,000 lines of rules"
date: "2026-12-03"
publishDate: "2026-12-03"
description: "Halite by Two Sigma was Kaggle's first real simulation competition, and hand-written rules took 1st, 2nd, 4th and 6th. This is how the winning score, plan, action pipeline works, why per-ship RL credit assignment failed, why imitation was the best learned approach, and what transfers to the next game."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "halite", "rule-based-agents", "imitation-learning", "credit-assignment", "multi-agent"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 22
---

> **TL;DR.** Halite by Two Sigma (Halite IV, June to September 2020, 1,139 teams) is a four-player race to mine and bank a resource on a 21×21 wraparound board. Tom Van de Wiele won at 1592.3, 67.8 rating points clear of Raine Force, and both are pure rule-based bots. Tom started with deep RL; after a month of ships that would not do "anything different from standing still", he wrote a pipeline of per-ship score maps, a conflict-aware planner and an action translator: over 11,000 lines. No pure deep-RL agent appears in any top-10 writeup; the best learned agents (5th, 8th) cloned top replays. **The one lesson:** with a variable number of units, long episodes and one reward at the end, per-unit credit assignment is the wall. Engineer around it by hand, or take per-unit labels from someone else's replays.

![Approach strip: Rules lit](/imgs/blogs/kaggle-halite-iv-solutions-1.webp)

The strip is this series' mental model: five families of game agent, one lit box per competition. For Halite IV the light sits on the far left. This post explains why, then follows the learned agents that did best, because they show the escape route later competitions took.

One thing from the series opener, *How Kaggle simulation competitions work*, matters here: on the ladder each submission gets a Gaussian skill rating starting at μ = 600, plays about 8 games a day, and margin of victory is ignored.

## 1. The game in 60 seconds

Four players share a 21×21 grid whose edges wrap around like Pac-Man. Each square holds some halite. Everyone starts with 5,000 halite in the bank and one ship, and every turn all four players move all their ships at once.

![Game card: the 21x21 board, actions, costs and collision rule](/imgs/blogs/kaggle-halite-iv-solutions-2.webp)

A ship has six choices: move north, east, south or west; stay, which mines 25% of the halite under it into its hold; or convert itself into a shipyard for 500 halite. A shipyard spawns a new ship for 500. Cargo counts only once deposited at one of your shipyards. When ships collide, the one carrying the least halite survives and takes everyone else's cargo; on a tie, all are destroyed. Mined squares regrow 2% per turn, up to 500. After 400 turns the most banked halite wins, and an eliminated player ranks last (rules as restated in the 4th-place writeup).

The collision rule is the heart of the game: an empty ship beats any loaded ship it touches, so a loaded ship is a target until it gets home. Mining, returning, hunting and defending all fall out of that asymmetry.

As an MDP, from one player's seat:

| Element | Halite IV |
| --- | --- |
| State | Full board: halite per square, every ship's position and cargo, every shipyard, all four banks, the turn number. Fully observed. |
| Action | One of 6 per ship (N, E, S, W, stay, convert) plus spawn or not per shipyard, chosen jointly for a fleet whose size changes every turn |
| Transition | Simultaneous moves by four players, then collisions, mining and regrowth |
| Reward | Banked halite at turn 400, turned into a placing among 4 |
| Opponents | Three other bots drawn from a ladder that keeps changing as people submit |
| Episode | 400 steps |
| Time per step | `actTimeout = 3` s in today's kaggle-environments; the 2020 rules page does not state a value, so the competition-time limit is unverified |
| Submission | 100 MB max, 5 submissions a day |

Two rows decide the competition: the fleet has no fixed size, so the joint action space has none either, and the reward arrives once, at the end of 400 steps.

## 2. What made it hard: one reward, a fleet that keeps changing

Tom Van de Wiele's writeup says exactly why deep RL failed for him, and it is worth quoting in full: "after spending a month trying to get the ships to do anything different from standing still, I decided to move on with pain in my heart. It turns out that the credit assignment part is very hard to get right with an arbitrary number of units (ships/bases), a long episode duration and a dynamic opponent pool. Not having infinite compute is also annoying."

![Six ship lanes over 400 turns, one reward at the end](/imgs/blogs/kaggle-halite-iv-solutions-3.webp)

The fleet is illustrative, not a replay: ships appear and die at different turns, one converts, deposits are scattered, and one number arrives at turn 400.

**An arbitrary number of units.** You need one action per ship for a fleet of unknown size. A shared per-ship policy fixes the shape, but then each ship needs its own reward, and the game hands out one per player. The [credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) becomes not only "which of my 400 moves mattered" but "which of my ships made them matter".

**A long episode.** Even a shaped reward (halite deposited this turn) pays the depositing ship and nothing to the escort that walked it home.

**A dynamic opponent pool.** A policy trained against one population can be exploited by the next, the non-stationarity problem of [multi-agent RL](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals).

Tom adds the deeper reason: "cooperation between units and specialization would be key, so I decided not to adopt a framework that assigns credit independently to each unit." Boxing in, escorts and camping are fleet behaviours whose payoff exists only for the group.

Why stand still? My reading, not the writeup's: standing still mines and rarely collides, a local optimum close to [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law).

The 5th-place author hit the same wall from a different angle. Panpan Zhou tried DQN and actor-critic first and "struggled in assigning proper rewards" for converting and for group hunting.

## 3. The scorecard

Ratings come from Kaggle's API, families and ideas from each team's writeup. Four of the top ten (3rd, 7th, 9th, 10th) have no writeup today, and their family is left as unknown.

| Rank | Team | Rating | Family | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | Tom Van de Wiele | 1592.3 | Rules | Per-ship score maps → priority planner → action translator; opponent modelling; 11,000+ lines | [writeup](https://www.kaggle.com/competitions/halite/discussion/183543), [code](https://github.com/ttvand/Halite) |
| 2 | Raine Force (dereview) | 1524.5 | Rules | Stateful, priority-sorted "Projects" that hold ships and budget over many steps; aggressive early second shipyard | [writeup](https://www.kaggle.com/competitions/halite/writeups/raine-force-raine-force-writeup-2nd-place-solution), [code](https://github.com/viewlagoon/HaliteRaineForce) |
| 3 | convexOptimization | 1513.5 | Unknown | No writeup; Tom calls their early-game collecting "miles ahead of mine" | no writeup |
| 4 | Uninstall LoL | 1487.8 | Rules | Shipyard triangles that farm regrowing halite; one joint assignment for all moves; 100+ hand-tuned parameters | [writeup](https://www.kaggle.com/competitions/halite/discussion/183727), [code](https://github.com/0Zeta/HaliteIV-Bot) |
| 5 | Leukocyte (Panpan Zhou) | 1484.3 | Imitation | Per-ship action classifier trained on top players' winning replays, three game-phase models | [writeup](https://www.kaggle.com/competitions/halite/discussion/183704), [code](https://github.com/panpanzhouhouston/HaliteIV) |
| 6 | mzotkiew | 1480.9 | Rules | Stateless; each ship scores 5 end squares, actions maximise total satisfied "intention" | [writeup](https://www.kaggle.com/competitions/halite/discussion/185865), [code](https://github.com/mzotkiew/Halite-IV) |
| 7 | (⊙﹏⊙) | 1462.3 | Unknown | No writeup | no writeup |
| 8 | KhaVo Dan Gilles Robga Tung | 1439.7 | Hybrid | Centralised imitation model framed as semantic segmentation, with rule overrides for spawn, convert and base defence | [writeup](https://www.kaggle.com/competitions/halite/discussion/183312), [code](https://github.com/digitalspecialists/halite4) |
| 9 | PS | 1435.9 | Unknown | A 9th-place thread was listed in the community compilation, but it is now deleted | no writeup (deleted) |
| 10 | Fei Wang | 1434.5 | Unknown | No writeup; credited by 4th place for the shipyard-triangle farming idea | no writeup |

![Final ratings of the top ten, coloured by family](/imgs/blogs/kaggle-halite-iv-solutions-4.webp)

The 1st-to-2nd gap, 1592.3 minus 1524.5 = 67.8, exceeds the whole 2nd-to-6th spread (43.6), while 4th to 6th sit within 6.9 points: on a noisy ladder, a rules bot, an imitation bot and another rules bot tie.

The field was 1,139 teams by the API (1,143 in the organiser recap, before cleaning), the prize was swag for the top four, and Tom adds: "I submitted 22 agents of which 16 would have taken the first place." That is 73% of his submissions, so the win was not one lucky seed.

### The techniques, team by team

Six of the top ten published, and the same ideas recur in different combinations.

![Technique matrix for the six top-10 teams with writeups](/imgs/blogs/kaggle-halite-iv-solutions-7.webp)

Read across a row. Coordinated hunting appears in 5 of 6 writeups, and the sixth is silent rather than opposed. Tying the number of shipyards to the size of the fleet appears in 4 of 6, with targets from one base per 9 ships (1st) to one per 7 (2nd) and one per 6 to 8 (6th). The split that matters is the move layer: three teams plan ships one at a time in priority order (1st, 2nd, 5th), three solve one joint assignment for all ships at once (4th, 6th, 8th). Both made the top six, but the difference is real, as the two-ship example shows. Imitation appears in two columns, farming and tuning in one each.

![Priority order totals 10, joint assignment totals 16](/imgs/blogs/kaggle-halite-iv-solutions-13.webp)

## 4. The winning solution, explained

### Three iterations, in order

Tom's writeup describes three versions of his bot:

1. **Deep RL.** One month, ships standing still, abandoned.
2. **Scores, then actions.** For every ship, compute a score for each of its 6 possible actions, then use a greedy, conflict-avoiding planner to turn those preferences into one action per ship. This "worked surprisingly well".
3. **Scores, then plans, then actions.** Instead of scoring low-level moves, score long-term goals for every ship over the whole board, assign each ship one task, and only then translate tasks into moves.

Scoring "collect at (3, 9)" instead of "move east" lets a ship commit to a goal over several turns.

![The winner's score, plan, action pipeline](/imgs/blogs/kaggle-halite-iv-solutions-5.webp)

Tom first "mostly focused on a smart conflict resolution in the ship planning (component 2) and translation of a ship plan to ship actions (component 3). This allowed me to then iterate rapidly on a strategic level by modifying the ship scores (component 1)."

### Stage 1: a score map per ship, and why the mask must be exponential

For every ship and each of the 441 squares, Tom scores four goals: collect, return, build a base, attack an enemy base. Inapplicable goals are masked, and specialist modules override scores.

One detail in this stage is easy to skip and is the reason the bot does not dither: "All score calculations contain an exponentially decaying distance mask, this makes sure that when a ship has the highest score for some target, and moves towards it in this step, it is still the highest score for that target in the next step."

Why exponential? Let the score of a target be its value times a distance mask $m(d)$. If $m(d) = \gamma^d$ with $0 \lt \gamma \lt 1$, then one move changes the Manhattan distance to every square by at most 1. Every score is multiplied by at most $1/\gamma$, and the score of the square you are walking toward is multiplied by exactly $1/\gamma$. Nothing can overtake it, as long as the values themselves do not change. A mask like $1/(d+1)$ has no such guarantee: the gain from one step is $(d+1)/d$, which is larger for squares that are already close. A smaller square you pass on the way can suddenly jump ahead.

```python
# Illustrative toy, not Tom Van de Wiele's code: why a target score needs an
# exponentially decaying distance mask to stay consistent from step to step.
import math

N = 21  # Halite IV board is 21x21 and wraps around

def dist(a, b):
    dr = abs(a[0] - b[0]); dc = abs(a[1] - b[1])
    return min(dr, N - dr) + min(dc, N - dc)

def step_toward(pos, tgt):
    r, c = pos
    if r != tgt[0]:
        r += 1 if (tgt[0] - r) % N <= N // 2 else -1
    elif c != tgt[1]:
        c += 1 if (tgt[1] - c) % N <= N // 2 else -1
    return (r % N, c % N)

def pick(pos, halite, mask):
    return max(halite, key=lambda cell: halite[cell] * mask(dist(pos, cell)))

def route(start, halite, mask):
    pos, targets = start, []
    while True:
        tgt = pick(pos, halite, mask)
        if not targets or targets[-1] != tgt:
            targets.append(tgt)
        if pos == tgt:
            return targets
        pos = step_toward(pos, tgt)

# Two rich cells: A is big and 6 steps away, B is smaller and 4 steps away,
# and the route to A passes within 2 steps of B.
halite = {(10, 16): 700,   # A
          (12, 12): 450}   # B
start = (10, 10)
masks = {
    "exponential 0.9**d":  lambda d: 0.9 ** d,
    "hyperbolic 1/(d+1)":  lambda d: 1 / (d + 1),
}
for name, m in masks.items():
    print(f"{name:20s} first pick {pick(start, halite, m)}, targets along the route {route(start, halite, m)}")
```

```console
exponential 0.9**d   first pick (10, 16), targets along the route [(10, 16)]
hyperbolic 1/(d+1)   first pick (10, 16), targets along the route [(10, 16), (12, 12)]
```

![Hyperbolic mask switches targets, exponential mask does not](/imgs/blogs/kaggle-halite-iv-solutions-6.webp)

Both masks start on A. After two steps the hyperbolic mask scores B at 150 against A's 140 and the ship turns; under the exponential mask A/B stays 1.26 because both distances shrink together.

### Stage 2: the planner, where conflicts get resolved

Scores alone would send five ships to one rich square. The planner assigns one task per ship in priority order and refuses conflicts; for example, "I disallow more than one returning ship to a base at (r, c) for each distance d".

```python
# Illustrative toy, not the winning code: stage 2 of a scores -> plan -> actions bot.
# Ships are planned in priority order (most cargo first). A collect target can be
# claimed once, and a base accepts at most one returning ship per distance d.
ships = {  # ship: (cargo, distance to base, {task: score})
    "s1": (420, 3, {"return": 9.0, "collect(4,7)": 3.0}),
    "s2": (380, 3, {"return": 8.5, "collect(4,7)": 4.0, "collect(9,2)": 3.5}),
    "s3": (0,   5, {"collect(4,7)": 6.0, "collect(9,2)": 5.0}),
    "s4": (0,   6, {"collect(4,7)": 5.5, "attack_base(15,5)": 2.0}),
}
claimed, return_slots, plan = set(), set(), {}
for ship in sorted(ships, key=lambda s: -ships[s][0]):
    cargo, d, scores = ships[ship]
    for task, score in sorted(scores.items(), key=lambda kv: -kv[1]):
        if task == "return":
            if d in return_slots:      # another ship already returns at this distance
                continue
            return_slots.add(d)
        elif task in claimed:
            continue
        elif task.startswith("collect"):
            claimed.add(task)
        plan[ship] = (task, score)
        break
for ship, (task, score) in plan.items():
    print(f"{ship}: {task:18s} score {score}")
```

```console
s1: return             score 9.0
s2: collect(4,7)       score 4.0
s3: collect(9,2)       score 5.0
s4: attack_base(15,5)  score 2.0
```

s2 would rather return, but s1 holds the distance-3 return slot, so s2 takes the collect target, pushing s3 to its second choice and s4 to an attack. Fleet behaviour, without fleet-level credit assignment.

### Stage 3 and the specialists

The action translator turns each task into a move, still checking collisions. Around this skeleton sit the modules that fill most of the 11,000 lines:

- **Badness hierarchy.** Moves that risk destruction in 1, 2 or N steps get very low scores.
- **Boxing in.** Surround a loaded enemy so every move it has is a collision; Tom credits the 8th-place team and adds boxing with fewer than 4 ships when the next move is predictable.
- **Hunting.** Empty ships chase loaded enemies they can reach before those reach a base, adopted after mzotkiew's hunter "completely destroyed" Tom's peaceful miner.
- **Base building.** One extra base per 9 ships.
- **Chihuahua defence.** "Pretend to be brave and protective but quickly fold over when it comes to a real fight."
- **Rescue missions.** Empty ships escort a trapped ship to safety.

### Learning the opponent, inside a rules bot

Tom calls his most solid part a set of small online opponent models. The zero-halite model counts, over the last 120 risky situations, how often an opponent moves toward, stays next to, or attacks an empty ship, near and away from bases: six numbers per opponent, ignoring forced moves. Always-conservative opponents get ignored in collision planning. A second model infers the cargo at which a boxed-in opponent converts to escape.

![Opponent attack rates near and away from bases](/imgs/blogs/kaggle-halite-iv-solutions-14.webp)

This is the quiet reason rules won: the bot adapts to each opponent inside each game, with statistics simple enough to debug.

## 5. Runners-up and the best contrasting approach

### 2nd: Raine Force, and robustness to the leader

Raine Force ("Despite my team name … my agents are 100% rule based") uses stateful **Projects** that compute priorities each turn, run in sorted order, and hold ships and a halite budget across steps. HuntProject commits only when it can surround a target with 5 to 8 ships; others defend shipyards, escort miners, mine, and build bases.

Its signature is the early second shipyard: ExpeditionProject reserves 1,000 halite and converts an empty ship fast, so it often runs 7 ships and 2 shipyards where others run 9 and 1. The motive was defensive: hunting made carrying halite far "often impossible or quite risky". Final target: 1 shipyard per 7 ships, 1 per 6 on rich boards, 1 per 4 when leading on ships.

![One shipyard with long trips versus two with short trips](/imgs/blogs/kaggle-halite-iv-solutions-10.webp)

Against other top teams its record was roughly even, but its best 5 agents won about 40% of games against Tom's best 5, because dense shipyards blunted his base harassment.

Also worth stealing: minimal state, a replay-reproducible bot, and local tests of 4 hand-picked agents over all 24 seat orders.

### 3rd: convexOptimization, no writeup

The team at 1513.5 never published. All we have is Tom's comment that their early-game collecting was "miles ahead of mine", which pushed him to forbid his first ships from mining near his own base and send them to steal from opponents' quadrants instead. We do not know their method, and this post will not guess.

### 4th: Uninstall LoL, farming the regrowth

The [writeup](https://www.kaggle.com/competitions/halite/discussion/183727) is titled "Simple rule-based bot", and the bot is anything but simple. Lucas Schnack and Dave Frank also tried deep RL first ("couldn't find a way to make a player-based approach work") and built a rules bot steered by "more than hundred" parameters.

**What.** The strategy is a farm. The bot places shipyards in triangles around areas with many halite-bearing cells, calls the inside a plantation, lets the halite grow, harvests cells once they pass a threshold, and mines the whole plantation out shortly before turn 400. They credit Fei Wang (10th, no writeup) whose early success with triangle-placed shipyards "made us recognize the impact of halite regeneration".

**Why it fit this game.** Regrowth is 2% of what is already there, so it compounds: a cell doubles every 35 turns (ln 2 / ln 1.02), and a cell mined to zero never grows back. The toy below, ignoring travel and enemies:

```python
# Illustrative toy, not Uninstall LoL's code: one halite cell, 400 turns.
# A ship standing on the cell mines 25% of it; a cell with no ship regrows 2% (cap 500).
def run(start, threshold, sit=4, turns=400):
    h, mined, ship_turns, t = float(start), 0.0, 0, 0
    while t < turns:
        if h >= threshold:
            for _ in range(min(sit, turns - t)):   # harvest: stand on it for `sit` turns
                take = 0.25 * h
                h -= take; mined += take; ship_turns += 1; t += 1
        else:
            h = min(500.0, h * 1.02); t += 1        # no ship on it: it regrows
    return mined, ship_turns

for thr in (0, 100, 200, 400):
    mined, st = run(100, thr)
    print(f"harvest when cell >= {thr:3d}: mined {mined:6.0f} halite in {st:3d} ship-turns "
          f"= {mined/st:5.1f} per ship-turn")
```

```console
harvest when cell >=   0: mined    100 halite in 400 ship-turns =   0.2 per ship-turn
harvest when cell >= 100: mined    484 halite in  28 ship-turns =  17.3 per ship-turn
harvest when cell >= 200: mined    832 halite in  24 ship-turns =  34.7 per ship-turn
harvest when cell >= 400: mined   1664 halite in  24 ship-turns =  69.3 per ship-turn
```

![One cell's halite under two harvest thresholds](/imgs/blogs/kaggle-halite-iv-solutions-8.webp)

Waiting for 400 before each four-turn harvest gets 1,664, 3.4 times the yield of harvesting at 100, in fewer ship-turns. The catch is the part the toy leaves out: a cell worth 400 is a cell worth stealing.

**How it was implemented.** Most of the bot exists to defend the farm. Each ship gets one of 10 types per turn (mining, returning, hunting, guarding, defending among them). The map is split into a farming zone, a "minor" farming zone harvested earlier, a guarding zone where enemies that linger get attacked even at a 1:1 trade, and a border that guarding ships patrol. A per-cell **dominance** map (each player's ship advantage nearby, lighter ships counting for more) steers miners away from contested ground and tells guards where to stand. Mining targets build on the [optimal-mining notebook](https://www.kaggle.com/solverworld/optimal-mining-with-carried-halite) by SolverWorld, who was on the 8th-place team. Hunters are capped per approach direction so they close in from several sides.

The move layer is the other idea worth stealing. Every ship scores all six of its actions, and one linear sum assignment picks a collision-free action for all ships at once, "without any order". They report that this improved the bot "significantly compared to our old approach, which computed a move order for all ships", the opposite of the winner's priority planner, and it still finished 4th.

**What it bought, and what it cost.** The bot peaked at 3rd during the final week. The farm is also why it was fragile: it "cannot simply move" its plantations, so it defends shipyards at all costs and often drains itself and the attacker "so much that we and the opponent ... finish in the last two places". Parameters were first tuned by a simple evolutionary algorithm, which helped in the first half and was then dropped for "symmetry, overfitting and little noise" once the bot could only be tested against copies of itself. A bug introduced the day before the deadline left the final bots weaker than they should have been.

### 5th: Leukocyte, the best learned agent

Panpan Zhou found rules full of "too many corner cases"; RL failed on reward design, so he kept the replay buffer he had built and swapped the targets for top players' actions in their winning replays: [behaviour cloning](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets), supervised per ship per step.

Input: a ship-centred 9×21×21 map tensor plus global player stats; a small conv plus MLP predicts that ship's move. Three models cover steps 0 to 75, 75 to 325 and 325 to 400.

![Ship-centred planes to move probabilities, three phase models](/imgs/blogs/kaggle-halite-iv-solutions-11.webp) Ships, sorted by risk and halite, each take their most likely unclaimed move.

Why did this work when RL did not? Cloning turns credit assignment into labelling: every ship at every step has a target, what the top player's ship did. Two tricks keep control: class weights on the loss tune aggressiveness (reweight "stay" and ships mine more or roam more), and fake halite added at enemy bases in the input draws empty ships to attack. His best bots learned mostly from Fei Wang's and mzotkiew's replays, not the top three.

### 6th: mzotkiew, intentions summed and assigned

mzotkiew's [writeup](https://www.kaggle.com/competitions/halite/discussion/185865) is the shortest in the top ten and a good template. The bot is stateless. Each ship can end the turn on one of five squares, and each square gets an "intention" summed from hand-set terms; one assignment then maximises the satisfied total across the fleet.

![Five end squares scored by summed intentions](/imgs/blogs/kaggle-halite-iv-solutions-12.webp) A second assignment hands out targets (surrounded loaded enemies, intruders, halite, rescues, enemy and future shipyards, one new shipyard per 6 to 8 ships). A third layer holds exceptions, chiefly an end-game recall where own-ship collisions stop mattering. It mattered beyond its rank: its hunting "completely destroyed" Tom's peaceful miner mid-competition, and the 26th-place author copied its all-out final deposit.

### 7th: (⊙﹏⊙), no writeup

The team at 1462.3 never published, and nothing is known about its method.

### 8th: segmentation over the whole board

The KhaVo Dan Gilles Robga Tung [writeup](https://www.kaggle.com/competitions/halite/discussion/183312) has two bots in it, and the comparison is the lesson.

**The manual bot** solved two assignments per turn, mission then move, like everyone else. Its best idea is a geometric hunting rule: to be sure of a kill, put at least one lighter ship in each quadrant around the prey (the figure reconstructs them from the text as four cones), then have each predator step toward the boundary lines. With a quadrant empty, "the chase will be mostly unsuccessful".

![One predator per cone leaves the prey no safe move](/imgs/blogs/kaggle-halite-iv-solutions-9.webp)

Aggressiveness, the share of empty ships allowed to attack, was 0 for the first 50 steps, then alternated between 0.8 and 0.3 every 60 steps, fixed at 0.3 from step 320; they tried "a dozen combinations".

**The ML bot** is the reason this team matters. From more than 100,000 scraped replays, most submissions trained on about 3,000 recent top matches. Each turn becomes an image: 20 to 30 channels of 21×21 (ships, bases, cargo, empty ships per player, distances to bases, a dominance map made by convolving ship positions, last action, a threat count of lighter enemies within distance 2, cell halite, step). The label is a 5×21×21 map, one action per square. The network is a shallow, depth-2 U-Net whose EfficientNet-B0 encoder was preceded by five stride-1 convolutions, because one cell is one pixel and early downsampling destroys it, an idea borrowed from a [steganalysis competition](https://www.kaggle.com/c/alaska2-image-steganalysis/discussion/168542). Augmentation swaps enemy channels, flips and rotates the board (permuting N/E/S/W labels) and takes 32×32 toroidal crops. A linear sum assignment then removes friendly collisions.

![Board channels in, one action per own ship out](/imgs/blogs/kaggle-halite-iv-solutions-15.webp) It started from David NQ's [PyTorch starter](https://www.kaggle.com/david1013/pytorch-starter), trained with [Catalyst](https://github.com/catalyst-team/catalyst).

What it bought: the pure ML bot reached about rank 20. Taking CONVERT and SPAWN away from the network and giving them to heuristics lifted it into the top ten, and agents trained on games from players rated 1330 and up scored above 1400. The network out-mined their manual bot and copied attack formations they "struggled so hard to code". Where 5th place cloned one ship at a time from its own viewpoint, 8th labelled the whole board in one pass, so every ship's action is predicted with the whole fleet in view. That idea returns, much stronger, later in this series.

### 9th and 10th: no writeups

PS (9th, 1435.9) posted a thread that the community compilation linked as the 9th-place writeup; it has since been deleted, so its method is unknown. Fei Wang (10th, 1434.5) did not publish either, but two writeups credit him: 4th place for the farming idea and 5th place for the replays its best clones learned from.

### Beyond the top ten

Thirteen writeups are published across all ranks (11 forum posts, one GitHub repo, one notebook), and this post covers all 13; two more (9th and 16th) were deleted. The seven below the top ten, grouped by approach:

- **Score every action, then assign.** [Starek](https://www.kaggle.com/competitions/halite/discussion/185656) (11th) scores each ship's actions with a probabilistic model of every enemy ship's next move, "at the core of why my ships rarely die". [Syncbot](https://www.kaggle.com/competitions/halite/discussion/185626) (23rd) assigns ships to targets with the Hungarian algorithm, tunes attack weights with a genetic algorithm, and builds a shipyard when its value beats the cost of a ship. [Team 677](https://github.com/josgoo/Halite) (29th, [thread](https://www.kaggle.com/competitions/halite/discussion/190474)) values targets as halite per turn times a dominance-map survival probability, and warns that a mining-only framework could not absorb attacking later.
- **Phase plans with min-cost flow.** [team-tokai](https://www.kaggle.com/competitions/halite/writeups/team-tokai-17th-solution) (17th) mines and spawns to step 100, hunts and lets halite regrow until 300, then harvests; ship-to-target and ship-to-next-square matching are both solved as minimum cost flow. They rejected RL over the ${6^{30}}$ joint actions of a 30-ship fleet.
- **Greedy and simple.** [HuiUnited](https://www.kaggle.com/competitions/halite/writeups/huiunited-post-mortem-for-huiunited-s-halite-iv-bo) (26th) started as dig, steer, deposit with no hunting, stalled near 1100, and climbed only after adding hunting from about step 70.
- **Code only.** The 25th-place team published its bot as [w9PcJLyb/HaliteIV-bot](https://github.com/w9PcJLyb/HaliteIV-bot) and the 42nd as a [Kaggle notebook](https://www.kaggle.com/arunprathap/halite-iv-swarm-of-bots-silver-submission), with no method write-up.

None of the 13 is a pure RL agent.

## 6. What did not work

| Attempt | Who | What happened |
| --- | --- | --- |
| Deep RL from scratch | 1st | A month of training, ships would not stop standing still; credit assignment over a variable fleet, 400 steps and a moving opponent pool |
| DQN and actor-critic | 5th | Could not design rewards for converting and for group hunting; switched to imitation |
| Peaceful mining | 1st | Rose to the top mid-competition, then "completely destroyed" by mzotkiew's hunting; adopted and extended hunting |
| Camping on opponent bases | 1st | Did not work well against top agents, since "the obvious best strategy is to punish campers"; cut to at most two campers, only when winning |
| Carrying halite over long distances | 2nd | Too risky once hunting spread; answered with many shipyards close to the halite |
| Stateful logic everywhere | 2nd | Hard to debug; state cut to a handful of variables |
| Defending a base at any cost | 1st | Not worth it against a stronger attacker; "fold over" and keep mining |
| Evolutionary parameter tuning | 4th | Helped early, then overfit once the only test opponents were its own copies; dropped |
| Letting the network spawn and convert | 8th | Pure ML reached about rank 20; heuristics for both moved it into the top ten |
| A mining-only framework | 29th | Attacking could not be added cleanly later, leaving "hacky workarounds" |

Most of what failed was strategic, against a specific population that changed mid-competition when hunting arrived.

## 7. The Playground Edition

Because late submissions were not possible, Kaggle opened a knowledge-only Playground Edition (September 23 to December 31, 2020). It drew 79 teams; Stanley Zheng finished #1 at 1639.5, on a smaller ladder not comparable to Tom's 1592.3. None of its 14 forum topics is a solution, so its top method is unknown.

## 8. Lessons

1. **A variable number of units breaks naive per-unit RL.** The winner left RL for exactly this reason, and the 5th-place author for a related one. Before you start RL, ask: how many units, does that number change, and how does one shared reward reach each of them?
2. **Split scores, plans and actions.** Get conflict resolution and move translation right once, and every strategic idea becomes a score change. This is the single most reusable design pattern in the competition.
3. **Keep goals temporally consistent.** An exponential distance mask is a small detail that keeps a ship from abandoning its target halfway there.
4. **Imitating the leaderboard is a cheap route to gold.** Two of the top eight cloned top replays and patched the clone's weak spots with rules. Cloning gives you per-unit labels for free.
5. **Be robust to the dominant strategy, not just strong on average.** Raine Force finished 2nd because its dense-shipyard style resisted the leader's main weapon.
6. **Read the physics of the resource.** Regrowth compounds, so 4th place farmed it; a cell harvested at 400 instead of 100 paid 3.4 times more in the toy.
7. **Model each opponent online.** The winner's most solid component was not a strategy but six counters per opponent and a conversion threshold.

Halite set the pattern for the first era: when units multiply and reward is shared, rules and imitation win. In the upcoming *Lux AI Season 1* post, a single network commanding every unit breaks that pattern. Background: [RL for game playing, from Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago).

## References

**Competition**

- [Halite IV: competition page](https://www.kaggle.com/competitions/halite) (dates, team counts, prize and rules pages, final leaderboard via Kaggle's API)
- [Halite IV Playground Edition](https://www.kaggle.com/competitions/halite-iv-playground-edition)
- [Organiser recap and curated writeup list](https://www.kaggle.com/competitions/halite/discussion/186290)
- [Community compilation of writeups](https://www.kaggle.com/competitions/halite/discussion/184028)

**Writeups by rank**

- 1st, Tom Van de Wiele: [writeup](https://www.kaggle.com/competitions/halite/discussion/183543)
- 2nd, Raine Force: [writeup](https://www.kaggle.com/competitions/halite/writeups/raine-force-raine-force-writeup-2nd-place-solution) (originally discussion/186032)
- 3rd, convexOptimization: no writeup
- 4th, Uninstall LoL: [writeup](https://www.kaggle.com/competitions/halite/discussion/183727)
- 5th, Leukocyte: [writeup](https://www.kaggle.com/competitions/halite/discussion/183704)
- 6th, mzotkiew: [writeup](https://www.kaggle.com/competitions/halite/discussion/185865)
- 7th, (⊙﹏⊙): no writeup
- 8th, KhaVo Dan Gilles Robga Tung: [writeup](https://www.kaggle.com/competitions/halite/discussion/183312)
- 9th, PS: thread [discussion/183658](https://www.kaggle.com/competitions/halite/discussion/183658), since deleted
- 10th, Fei Wang: no writeup
- 11th, Starek: [writeup](https://www.kaggle.com/competitions/halite/discussion/185656)
- 16th: thread [discussion/183389](https://www.kaggle.com/competitions/halite/discussion/183389), since deleted
- 17th, team-tokai: [writeup](https://www.kaggle.com/competitions/halite/writeups/team-tokai-17th-solution) (originally discussion/186153)
- 23rd, Syncbot: [writeup](https://www.kaggle.com/competitions/halite/discussion/185626)
- 25th: code only, [w9PcJLyb/HaliteIV-bot](https://github.com/w9PcJLyb/HaliteIV-bot)
- 26th, HuiUnited: [writeup](https://www.kaggle.com/competitions/halite/writeups/huiunited-post-mortem-for-huiunited-s-halite-iv-bo) (originally discussion/186059), code [arpakornb/Halite4](https://github.com/arpakornb/Halite4)
- 29th, Team 677: [writeup](https://github.com/josgoo/Halite), [thread](https://www.kaggle.com/competitions/halite/discussion/190474)
- 42nd, Arun P R: [notebook](https://www.kaggle.com/arunprathap/halite-iv-swarm-of-bots-silver-submission)

**Code**

- 1st, Tom Van de Wiele: [ttvand/Halite](https://github.com/ttvand/Halite)
- 2nd, Raine Force: [viewlagoon/HaliteRaineForce](https://github.com/viewlagoon/HaliteRaineForce)
- 4th, Uninstall LoL: [0Zeta/HaliteIV-Bot](https://github.com/0Zeta/HaliteIV-Bot)
- 5th, Leukocyte: [panpanzhouhouston/HaliteIV](https://github.com/panpanzhouhouston/HaliteIV)
- 6th, mzotkiew: [mzotkiew/Halite-IV](https://github.com/mzotkiew/Halite-IV)
- 8th, KhaVo Dan Gilles Robga Tung: [digitalspecialists/halite4](https://github.com/digitalspecialists/halite4)

**Papers and other sources**

- SolverWorld, [Optimal mining with carried halite](https://www.kaggle.com/solverworld/optimal-mining-with-carried-halite) (notebook used by 4th place)
- David NQ, [PyTorch starter](https://www.kaggle.com/david1013/pytorch-starter) (notebook the 8th-place ML bot built on)
- Qishen Ha, [stride-1 EfficientNet discussion](https://www.kaggle.com/c/alaska2-image-steganalysis/discussion/168542) (encoder modification used by 8th place)
- [Catalyst](https://github.com/catalyst-team/catalyst) (training framework used by 8th place)
