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
readTime: 18
---

> **TL;DR.** Halite by Two Sigma (Halite IV, June to September 2020, 1,139 teams) is a four-player race to mine and bank a resource on a 21×21 wraparound board. Tom Van de Wiele won at 1592.3, 67.8 rating points clear of Raine Force, and both are pure rule-based bots. Tom started with deep RL; after a month of ships that would not do "anything different from standing still", he wrote a pipeline of per-ship score maps, a conflict-aware planner and an action translator: over 11,000 lines. No pure deep-RL agent appears in any top-10 writeup; the best learned agents (5th, 8th) cloned top replays. **The one lesson:** with a variable number of units, long episodes and one reward at the end, per-unit credit assignment is the wall. Engineer around it by hand, or take per-unit labels from someone else's replays.

![Approach strip for Halite IV: the Rules family is lit, Search, Imitation, RL self-play and Hybrid are not](/imgs/blogs/kaggle-halite-iv-solutions-1.webp)

The strip above is the mental model for this series: five families of game agent, one lit box per competition. For Halite IV the light sits on the far left, and that is the interesting part. The winner had watched deep RL master strategy games while at DeepMind and started there, yet Kaggle's first proper simulation leaderboard went to rules. This post explains why, then follows the learned agents that did best, because they show the escape route later competitions took.

One thing from the series opener, *How Kaggle simulation competitions work*, matters here: on the ladder each submission gets a Gaussian skill rating starting at μ = 600, plays about 8 games a day, and margin of victory is ignored.

## 1. The game in 60 seconds

Picture a board game for four friends. The table is a 21×21 grid of squares, and the edges wrap around like Pac-Man: leave on the right, come back on the left. Each square holds some amount of a glowing ore called halite. Everyone starts with 5,000 halite in the bank and one ship. Every turn, all four players move all their ships at the same time.

![Game card: a 21x21 wraparound board shaded by halite, four players each with a shipyard and ships, with the action space, costs, collision rule and per-step time annotated](/imgs/blogs/kaggle-halite-iv-solutions-2.webp)

A ship has six choices: move north, east, south or west; stay, which mines 25% of the halite under it into its hold; or convert itself into a shipyard for 500 halite. A shipyard spawns a new ship for 500. Cargo counts only once deposited at one of your shipyards. When ships collide, the one carrying the least halite survives and takes everyone else's cargo; on a tie, all are destroyed. Mined squares regrow 2% per turn, up to 500. After 400 turns the most banked halite wins, and an eliminated player ranks last (rules as restated in the 4th-place writeup).

The collision rule is the heart of the game. An empty ship is a weapon: it beats any loaded ship it touches. A loaded ship is a target: it wants to get home before an empty enemy reaches it. Mining, returning, hunting and defending all fall out of that one asymmetry.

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

That sentence names three problems, and each multiplies the others.

![Lanes for six illustrative ships across 400 turns: ships spawn, die and convert at different times, deposits are scattered, and a single reward arrives at turn 400](/imgs/blogs/kaggle-halite-iv-solutions-3.webp)

The fleet in the figure is illustrative, not a replay, but the shape is typical: ships appear at different turns, some die early, one converts and stops being a ship, and the deposits that earn points are scattered across lanes. Then one number arrives at turn 400.

**An arbitrary number of units.** A policy network outputs one action; here you need one per ship for a fleet of unknown size. The obvious fix is a shared per-ship policy, each ship an agent. But then each ship needs its own reward, and the game hands out one per player. The [credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) becomes not only "which of my 400 moves mattered" but "which of my ships made them matter". A decoy that sat still while another ship mined may have been essential, and a per-ship reward will never say so.

**A long episode.** 400 steps is long for sparse rewards, and even a shaped reward (halite deposited this turn) pays the depositing ship and nothing to the escort that walked it home.

**A dynamic opponent pool.** Your opponents on the ladder change daily. A policy trained against one population can be exploited by the next, which is the standard non-stationarity problem of [multi-agent RL](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals).

Tom adds the deeper reason: "cooperation between units and specialization would be key, so I decided not to adopt a framework that assigns credit independently to each unit." The winning behaviours in Halite are fleet behaviours: four ships boxing in one enemy, escorts, campers on a rival base. Independent per-ship credit cannot discover a strategy whose payoff exists only for the group.

Why stand still? The writeup does not say, so this is my reading: standing still mines, and a ship that never moves rarely collides. Under a weak reward, "do nothing risky" is a local optimum agents find first, a cousin of [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law).

The 5th-place author hit the same wall from a different angle. Panpan Zhou tried DQN and actor-critic first and "struggled in assigning proper rewards" for converting and for group hunting. Two of the top five writeups, two independent reasons, the same conclusion.

## 3. The scorecard

Ratings come from Kaggle's API, families and ideas from each team's writeup. Rank 7 has no writeup and is left out.

| Rank | Team | Rating | Family | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | Tom Van de Wiele | 1592.3 | Rules | Per-ship score maps → priority planner → action translator; opponent modelling; 11,000+ lines | [writeup](https://www.kaggle.com/competitions/halite/discussion/183543), [code](https://github.com/ttvand/Halite) |
| 2 | Raine Force (dereview) | 1524.5 | Rules | Stateful, priority-sorted "Projects" that hold ships and budget over many steps; aggressive early second shipyard | [writeup](https://www.kaggle.com/competitions/halite/writeups/raine-force-raine-force-writeup-2nd-place-solution), [code](https://github.com/viewlagoon/HaliteRaineForce) |
| 3 | convexOptimization | 1513.5 | Unknown | No writeup; Tom calls their early-game collecting "miles ahead of mine" | no writeup |
| 4 | Uninstall LoL | 1487.8 | Rules | "Simple rule-based bot" | [writeup](https://www.kaggle.com/competitions/halite/discussion/183727), [code](https://github.com/0Zeta/HaliteIV-Bot) |
| 5 | Leukocyte (Panpan Zhou) | 1484.3 | Imitation | Per-ship action classifier trained on top players' winning replays, three game-phase models | [writeup](https://www.kaggle.com/competitions/halite/discussion/183704), [code](https://github.com/panpanzhouhouston/HaliteIV) |
| 6 | mzotkiew | 1480.9 | Rules | Stateless; each ship scores 5 end squares, actions maximise total satisfied "intention" | [writeup](https://www.kaggle.com/competitions/halite/discussion/185865), [code](https://github.com/mzotkiew/Halite-IV) |
| 8 | KhaVo Dan Gilles Robga Tung | 1439.7 | Hybrid | Centralised imitation model framed as semantic segmentation, with rule overrides for spawn, convert and base defence | [writeup](https://www.kaggle.com/competitions/halite/discussion/183312), [code](https://github.com/digitalspecialists/halite4) |

![Horizontal bars of the final skill ratings from 1400 to 1600, coloured by family: rules bots at 1st, 2nd, 4th and 6th, imitation at 5th, hybrid at 8th, and the unpublished 3rd in grey](/imgs/blogs/kaggle-halite-iv-solutions-4.webp)

The 1st-to-2nd gap, 1592.3 minus 1524.5 = 67.8, exceeds the whole 2nd-to-6th spread (43.6), while 4th to 6th sit within 6.9 points: on a noisy ladder, a rules bot, an imitation bot and another rules bot tie.

The field was 1,139 teams by the API (1,143 in the organiser recap, before cleaning), the prize was swag for the top four, and Tom adds: "I submitted 22 agents of which 16 would have taken the first place." That is 73% of his submissions, so the win was not one lucky seed.

## 4. The winning solution, explained

### Three iterations, in order

Tom's writeup describes three versions of his bot:

1. **Deep RL.** One month, ships standing still, abandoned.
2. **Scores, then actions.** For every ship, compute a score for each of its 6 possible actions, then use a greedy, conflict-avoiding planner to turn those preferences into one action per ship. This "worked surprisingly well".
3. **Scores, then plans, then actions.** Instead of scoring low-level moves, score long-term goals for every ship over the whole board, assign each ship one task, and only then translate tasks into moves.

The jump from 2 to 3 matters: scoring "move east" is myopic, while scoring "collect at (3, 9)" lets a ship commit to a goal and walk there over several turns.

![The winner's three-stage pipeline: per-ship score maps for collect, return, build base and attack base feed a priority planner, which feeds an action translator, with override modules feeding into the scores](/imgs/blogs/kaggle-halite-iv-solutions-5.webp)

The left stage holds strategy; the right two hold tactics. Tom first "mostly focused on a smart conflict resolution in the ship planning (component 2) and translation of a ship plan to ship actions (component 3). This allowed me to then iterate rapidly on a strategic level by modifying the ship scores (component 1)." Get the plumbing right once, and every new idea is a score change.

### Stage 1: a score map per ship, and why the mask must be exponential

For every ship and each of the 441 squares, Tom scores four goals: collect, return, build a base, attack an enemy base. Inapplicable goals are masked, and specialist modules override scores.

One detail in this stage is easy to skip and is the reason the bot does not dither: "All score calculations contain an exponentially decaying distance mask, this makes sure that when a ship has the highest score for some target, and moves towards it in this step, it is still the highest score for that target in the next step."

Why exponential? Make it concrete. Let the score of a target be its value times a distance mask $m(d)$. If $m(d) = \gamma^d$ with $0 \lt \gamma \lt 1$, then one move changes the Manhattan distance to every square by at most 1. Every score is multiplied by at most $1/\gamma$, and the score of the square you are walking toward is multiplied by exactly $1/\gamma$. Nothing can overtake it, as long as the values themselves do not change. A mask like $1/(d+1)$ has no such guarantee: the gain from one step is $(d+1)/d$, which is larger for squares that are already close. A smaller square you pass on the way can suddenly jump ahead.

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

![Worked example on a 3 by 7 board window: under a 1/(d+1) mask the ship switches from A to B after two steps, under a 0.9^d mask A stays on top with a constant A/B ratio of 1.26](/imgs/blogs/kaggle-halite-iv-solutions-6.webp)

Both masks start on A. After two steps the hyperbolic mask scores B at 150 against A's 140 and the ship turns; under the exponential mask A/B stays 1.26 because both distances shrink together. A ship that keeps switching targets spends its life walking, and walking with cargo is how ships die.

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

s2 would rather return, but s1 holds the distance-3 return slot, so s2 takes the collect target, pushing s3 to its second choice and s4 to an attack. Each ship scored alone, yet the fleet plan is coherent: fleet behaviour without fleet-level credit assignment.

### Stage 3 and the specialists

The action translator turns each task into a move, still checking collisions. Around this skeleton sit the modules that fill most of the 11,000 lines:

- **Badness hierarchy.** Moves where a ship can be destroyed next turn (1-step), will have no escape the turn after (2-step), or would face too many threats (N-step, against a threshold that depends on game step and ships lost) get very low scores.
- **Boxing in.** Surround a loaded enemy so every move it has is a collision; Tom credits the 8th-place team and adds boxing with fewer than 4 ships when the next move is predictable.
- **Hunting.** Empty ships chase loaded enemies they can reach before those reach a base, adopted after mzotkiew's hunter "completely destroyed" Tom's peaceful miner.
- **Base building.** One extra base per 9 ships, the target lowered by 0.5 per destroyed base.
- **Chihuahua defence.** "Pretend to be brave and protective but quickly fold over when it comes to a real fight."
- **Rescue missions.** Empty ships escort a trapped ship to safety.

### Learning the opponent, inside a rules bot

Tom calls his most solid part a set of small online opponent models. The zero-halite model counts, over the last 120 risky situations, how often an opponent moves toward, stays next to, or attacks an empty ship, near and away from bases: six numbers per opponent, ignoring forced moves. Always-conservative opponents get ignored in collision planning. A second model infers the cargo at which a boxed-in opponent converts to escape.

He even jokes that a base-congestion counter, comparing nearby empty enemies to a cubic fit of the number expected by chance, makes his agent "technically a machine learning approach too".

This is the quiet reason rules won. The rules bot is not static. It adapts to each opponent inside each game, with statistics simple enough to debug.

## 5. Runners-up and the best contrasting approach

### 2nd: Raine Force, and robustness to the leader

Raine Force ("Despite my team name … my agents are 100% rule based") uses stateful **Projects** that compute priorities each turn, run in sorted order, and hold ships and a halite budget across steps. HuntProject commits only when it can surround a target with 5 to 8 ships; others defend shipyards, escort miners, mine, and build bases.

Its signature is the early second shipyard: ExpeditionProject reserves 1,000 halite and converts an empty ship fast, so it often runs 7 ships and 2 shipyards where others run 9 and 1. The motive was defensive: hunting made carrying halite far "often impossible or quite risky". Final target: 1 shipyard per 7 ships, 1 per 6 on rich boards, 1 per 4 when leading on ships.

Against other top teams its record was roughly even, but its best 5 agents won about 40% of games against Tom's best 5, because dense shipyards blunted his base harassment. The lesson: be the bot the leader's main weapon does not work on.

Also worth stealing: keep state minimal and the bot replay-reproducible (replay steps 0 to t-1, rerun step t). Local evaluation was simple: 17 submissions, 13 in the last three days, testing 4 hand-picked agents over all 24 seat orders, scoring win = 1, loss = -1 over the 6 pairs.

### 3rd: convexOptimization, no writeup

The team at 1513.5 never published. All we have is Tom's comment that their early-game collecting was "miles ahead of mine", which pushed him to forbid his first ships from mining near his own base and send them to steal from opponents' quadrants instead. We do not know their method, and this post will not guess.

### 4th and 6th: simpler rules

Uninstall LoL describe a "simple rule-based bot". mzotkiew's 6th-place bot is stateless: each ship assigns "intention" values to 5 end squares, and actions are chosen to maximise the total intention satisfied. mzotkiew also mattered beyond his rank, since his hunting strategy reshaped the top of the ladder mid-competition.

### 5th: Leukocyte, the best learned agent

Panpan Zhou found Halite III rules full of "too many corner cases", so he went for learning. RL failed on reward design, so he kept the replay buffer he had built and swapped the targets for top players' actions in their winning replays: [behaviour cloning](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets), supervised per ship per step.

Input: a ship-centred 9×21×21 map tensor plus global player stats; a small conv plus MLP predicts that ship's move. Three models cover steps 0 to 75, 75 to 325 and 325 to 400. Ships are sorted by risk and halite, and each takes its most likely move not already claimed by a friend: about 30 ms per step locally, 0.3 s online.

Why did this work when RL did not? Cloning turns credit assignment into labelling: every ship at every step has a target, what the top player's ship did. Two tricks keep control: class weights on the loss tune aggressiveness (reweight "stay" and ships mine more or roam more), and fake halite added at enemy bases in the input draws empty ships to attack. His best bots learned mostly from Fei Wang's and mzotkiew's replays, not the top three.

### 8th: segmentation over the whole board

The KhaVo Dan Gilles Robga Tung team made the opposite choice: one centralised model predicting every ship's action at once as semantic segmentation, with rule overrides for spawning, converting and base protection. That idea of one network labelling the whole board returns, much stronger, later in this series.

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

Most of what failed was strategic, and it failed against a specific opponent at a specific time. A ladder rewards strategies that survive the current population, and this population changed mid-competition when hunting arrived.

## 7. The Playground Edition

Because late submissions were not possible, Kaggle opened a knowledge-only Playground Edition (September 23 to December 31, 2020). It drew 79 teams; Stanley Zheng finished #1 at 1639.5, on a smaller ladder not comparable to Tom's 1592.3. None of its 14 forum topics is a solution, so its top method is unknown.

## 8. Lessons, and what to do in the next game like this

1. **A variable number of units breaks naive per-unit RL.** The winner left RL for exactly this reason, and the 5th-place author for a related one. Before you start RL, ask: how many units, does that number change, and how does one shared reward reach each of them?
2. **Split scores, plans and actions.** Get conflict resolution and move translation right once, and every strategic idea becomes a score change. This is the single most reusable design pattern in the competition.
3. **Keep goals temporally consistent.** An exponential distance mask is a small detail that keeps a ship from abandoning its target halfway there.
4. **Imitating the leaderboard is a cheap route to gold.** Two of the top eight cloned top replays and patched the clone's weak spots with rules. Cloning gives you per-unit labels for free.
5. **Be robust to the dominant strategy, not just strong on average.** Raine Force finished 2nd because its dense-shipyard style resisted the leader's main weapon.
6. **Model each opponent online.** The winner's most solid component was not a strategy but six counters per opponent and a conversion threshold.

**If you enter a competition like this:**

- Write the game's MDP down and count the units. If the count varies and the reward is shared, budget for credit assignment before you budget for compute.
- Build the plan and action layers first, with collision handling, so strategy work is cheap later.
- Download top replays from week one. They are both a training set for a clone and the best way to see which strategy currently rules the ladder.
- Run a local league of 4-player games over all seat orders against the strongest public bots, and keep your bot replay-reproducible.
- Watch the ladder for strategy shifts and test your bot against each new dominant style specifically.

Halite set the pattern for the first era: when units multiply and reward is shared, rules and imitation win. The Toad Brigade team (upcoming *Lux AI Season 1* post) started that competition with rules because rules had won Halite, and within a month a single network commanding every unit beat them: the direct answer to the wall Tom hit. Background: [RL for game playing, from Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago).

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
- 8th, KhaVo Dan Gilles Robga Tung: [writeup](https://www.kaggle.com/competitions/halite/discussion/183312)

**Code**

- 1st, Tom Van de Wiele: [ttvand/Halite](https://github.com/ttvand/Halite)
- 2nd, Raine Force: [viewlagoon/HaliteRaineForce](https://github.com/viewlagoon/HaliteRaineForce)
- 4th, Uninstall LoL: [0Zeta/HaliteIV-Bot](https://github.com/0Zeta/HaliteIV-Bot)
- 5th, Leukocyte: [panpanzhouhouston/HaliteIV](https://github.com/panpanzhouhouston/HaliteIV)
- 6th, mzotkiew: [mzotkiew/Halite-IV](https://github.com/mzotkiew/Halite-IV)
- 8th, KhaVo Dan Gilles Robga Tung: [digitalspecialists/halite4](https://github.com/digitalspecialists/halite4)

**Papers and other sources**

- No papers or outside sources are cited beyond the writeups and repositories above.
