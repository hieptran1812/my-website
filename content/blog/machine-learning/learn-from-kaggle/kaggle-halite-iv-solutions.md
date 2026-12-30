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
readTime: 53
---

> **TL;DR.** Halite by Two Sigma (Halite IV, June to September 2020, 1,139 teams) is a four-player race to mine and bank a resource on a 21×21 wraparound board. Tom Van de Wiele won at 1592.3, 67.8 rating points clear of Raine Force, and both are pure rule-based bots. Tom started with deep RL; after a month of ships that would not do "anything different from standing still", he wrote a pipeline of per-ship score maps, a conflict-aware planner and an action translator that grew from 700 to over 11,000 lines in eleven weeks. No pure deep-RL agent appears in any top-10 writeup; the best learned agents (5th, 8th) cloned top replays, and even they left spawning and shipyard limits to rules. **The one lesson:** with a variable number of units, long episodes and one reward at the end, per-unit credit assignment is the wall. Engineer around it by hand, or take per-unit labels from someone else's replays. **A second lesson from reading the code:** at least two of the published tuning harnesses did not feed their optimiser the tested bot's own result, and neither writeup mentions it.

![Approach strip: Rules lit](/imgs/blogs/kaggle-halite-iv-solutions-1.webp)

The strip is this series' mental model: five families of game agent, one lit box per competition. For Halite IV the light sits on the far left. This post explains why, then follows the learned agents that did best, because they show the escape route later competitions took.

This post goes past the writeups. Seven of the top ten teams have public code, and I read it: the winner's 11,446-line agent and training logs, Raine Force's 4,936 lines, the clones' networks, and a 689-commit repository from the 10th-place team that no writeup list mentions. Where the code disagrees with the writeup, or where I point out a bug, I say so and mark it as my reading. I read these files; I did not run them.

One thing from the series opener, [how Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work), matters here: on the ladder each submission gets a Gaussian skill rating starting at μ = 600, plays about 8 games a day, and margin of victory is ignored.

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

### What the abandoned RL agent looked like

Tom's repository still holds [the RL attempt and its logs](https://github.com/ttvand/Halite), so we can see the wall instead of only reading about it.

**What it was.** One-step Q-learning with a convolutional network over the board. Every square outputs a value for each ship action (four moves, stay, convert, and a macro "go to the nearest base") plus the base actions. The settings: discount 0.99, Adam at 1e-4, batches of 32, a replay buffer of 400 episodes, and 50 self-play plus 50 evaluation games per loop. The default reward is the change in the whole player's halite, squashed as `sign(x) * sqrt(|x|) / 10000`.

**Why it stalled.** Look at who receives that reward. In the target computation, every unit that acted in a step gets the same number. When one ship deposits 500 halite, the target is about 0.0022, and it goes equally to the hauler, to the miner on the far side of the board, and to a ship about to die. The network can learn which board positions precede good deposits. It gets almost no signal about which ship to thank.

The logs agree. In the longer run, 85 training loops on 17 and 18 April 2020, the median final halite in self-play was 0 in 75 loops, and the average evaluation reward was 0.318, where 0.5 would mean parity with the previous version. In the shorter run it was 0 in 7 of 11 loops, with 0.254.

**Assessment.** This does not prove that RL cannot play Halite. It shows that a small Q-network with one shared reward and one hobbyist's compute cannot. My reading is that the default setup was close to the hardest version of the problem: a tiny, delayed, fleet-wide signal. A later study with a denser per-ship reward got further, and section 6 covers it. The series' [post on reward design and credit assignment](/blog/machine-learning/learn-from-kaggle/game-agents-reward-design-and-credit-assignment) compares the fixes later competitions found.

The 5th-place author hit the same wall from a different angle. Panpan Zhou tried DQN and actor-critic first and "struggled in assigning proper rewards" for converting and for group hunting.

## 3. The scorecard

Ratings come from Kaggle's API, families and ideas from each team's writeup or code. Three of the top ten (3rd, 7th, 9th) have published nothing that survives, and their family is left as unknown. The 10th has no writeup but does have a public repository.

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
| 10 | Fei Wang | 1434.5 | Rules | Triangle bases, one assignment for targets and one for moves, a retreat rule, and local test results logged in every file | no writeup, [code](https://github.com/flynnwang/kaggle_halite4) |

![Final ratings of the top ten, coloured by family](/imgs/blogs/kaggle-halite-iv-solutions-16.webp)

The 1st-to-2nd gap, 1592.3 minus 1524.5 = 67.8, exceeds the whole 2nd-to-6th spread (43.6), while 4th to 6th sit within 6.9 points: on a noisy ladder, a rules bot, an imitation bot and another rules bot tie.

The field was 1,139 teams by the API (1,143 in the organiser recap, before cleaning), the prize was swag for the top four, and Tom adds: "I submitted 22 agents of which 16 would have taken the first place." That is 73% of his submissions, so the win was not one lucky seed.

### The techniques, one by one

![Technique matrix for the seven top-10 teams with public code](/imgs/blogs/kaggle-halite-iv-solutions-17.webp)

The matrix combines what each team wrote with what its code does. Read across a row; the ones worth arguing about are below.

**Rules for spawning and shipyard limits (7 of 7).** Every team, including both clones, decides by formula when to spawn and how many shipyards to allow. The targets sit close together: one base per 9 ships (1st), per 7 (2nd), per 6 to 8 (6th). It works because these decisions are rare and expensive. A game has thousands of ship moves but only a handful of conversions, so a learned model sees few examples, while a person can write the budget rule in a line. *Assessment:* the cheapest robust win in the competition, and it transfers directly. Hand the rare, costly decisions to rules even when a network handles the common ones.

**Explicit surround logic (6 of 7).** Since any emptier ship kills a loaded one, a lone hunter just chases. A kill needs every escape square covered. All six rule sets encode that test, and they differ in strictness: Raine Force wants 5 candidates and all four sides, mzotkiew at least 3 of 5 roles, Fei Wang 3 of 4 quadrants. *Assessment:* this separated 1100-rated miners from the top of the board. The 5th-place clone has no such rule and hunts only as far as its replays taught it.

**Joint assignment (4 of 7) or priority order (3 of 7) for moves.** Someone must stop two friendly ships from entering the same square. Either plan ships one at a time, most urgent first, or score every ship-square pair and solve one linear sum assignment.

![Priority order totals 10, joint assignment totals 16](/imgs/blogs/kaggle-halite-iv-solutions-13.webp)

In this example priority order collects 10 and the joint solution 16. In practice both approaches made the top six. Uninstall LoL switched to joint assignment and says it helped "significantly"; the winner stayed with priority order but re-scored every remaining ship after each commitment, which recovers much of the lost value. *Assessment:* start with joint assignment. It is one library call and removes a class of bugs. Priority order earns its complexity only when one ship's plan changes what the others should want.

**Letting cells regrow (4 of 7).** Only Uninstall LoL and Fei Wang build a strategy on it, but the code shows quieter versions: Raine Force stops digging at 0.7 of the zone's threshold, and mzotkiew divides the value of safe home cells so contested ones are mined first. *Assessment:* a real edge from the rules of the game, limited by how much land you can defend.

**Reacting to each opponent's past behaviour (3 of 7).** The winner does this most, and section 4 takes it apart. *Assessment:* high payoff against a mixed field, because a policy tuned for the average opponent is wrong for each actual one.

**Automated parameter search (2 of 7).** Both teams that built a tuner stopped trusting it, and in both cases the code contains a bug that would explain why. *Assessment:* the most instructive failure here. It gets its own discussion in sections 4 and 5.

## 4. The winning solution, explained

### Three iterations, in order

Tom's writeup describes three versions of his bot:

1. **Deep RL.** One month, ships standing still, abandoned.
2. **Scores, then actions.** For every ship, compute a score for each of its 6 possible actions, then use a greedy, conflict-avoiding planner to turn those preferences into one action per ship. This "worked surprisingly well".
3. **Scores, then plans, then actions.** Instead of scoring low-level moves, score long-term goals for every ship over the whole board, assign each ship one task, and only then translate tasks into moves.

Scoring "collect at (3, 9)" instead of "move east" lets a ship commit to a goal over several turns.

![The winner's score, plan, action pipeline](/imgs/blogs/kaggle-halite-iv-solutions-5.webp)

Tom first "mostly focused on a smart conflict resolution in the ship planning (component 2) and translation of a ship plan to ship actions (component 3). This allowed me to then iterate rapidly on a strategic level by modifying the ship scores (component 1)."

The git history shows the pace. The goal-based version appears on 25 June at 700 lines by the 29th. The final submissions on 15 September, committed as "Alea iacta est", have 11,296.

![Lines of code in the winning bot by date, with the modules added](/imgs/blogs/kaggle-halite-iv-solutions-20.webp)

Every step up in size is a new tactic seen on the ladder: an influence map, then boxing in, then the opponent model, then pack hunting, then multi-base defence. The three-stage skeleton did not change. That is the best evidence for the design: it absorbed sixteen times its own size without a rewrite. Team 677 (29th), whose skeleton assumed mining only, had to bolt attacking on and called the result "hacky workarounds".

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

**The real numbers.** The toy uses 0.9 per step. The [final agents](https://github.com/ttvand/Halite/tree/master/Rule%20agents/Leaderboard%20agents) use `exp(-d / (21/4))`, which is 0.827 per step: a target loses half its value every 3.6 squares and is worth 15% at distance 10. The same base serves every goal, cached at import for all 441 positions; only an exponent varies (1.1 for building a base). It was already there in his first submission and was never in the tuner's search range.

The repository has no licence, so here is the collect score paraphrased as pseudocode rather than quoted:

```python
# Paraphrase of the winner's collect score for one ship, over all 441 squares.
collect = decay(distance_from_ship)                    # 0.827 per step
collect *= 5 * halite_on_square                        # what is there to mine
collect *= 0.55 ** nearby_enemies_no_heavier_than_me   # each such enemy cuts the value
collect *= decay(distance_to_my_nearest_base) ** 0.2   # mild preference for home
collect *= (1 + 2 * lightness ** 8) ** frontier        # light ships go to contested land
collect[my_square] *= 1.5 or more                      # finish what you are mining
```

Reading it line by line:

- The first two lines are the whole economy: halite, discounted by distance.
- The third is risk. It counts smoothed density of enemy ships carrying no more than this ship, since only those can kill it. A heavier enemy is not a threat.
- The fourth is weak on purpose. An exponent of 0.2 gives 0.963 per step, so a rich distant square still beats a poor near one.
- The fifth assigns roles without assigning roles. `lightness` ranks ships by how little they carry, and the eighth power makes it matter only for the emptiest. Those get up to a threefold bonus on the frontier, where being empty wins fights.
- The last is hysteresis. A factor of 1.5 is worth about two steps of distance, so a ship does not leave a half-mined square for a slightly better neighbour.

A smoothed-halite term is still in the code with its multiplier set to 0.0. He tried it, turned it off, and left the socket in place.

**Assessment.** The mask carries stability, not strength: it removes dithering, which every later module depends on. It costs one line, does not depend on this game, and works wherever agents re-plan from scratch each step. Its limit is in the proof: the guarantee holds only while the values stand still, and on a contested board they do not.

### Specialists talk to the planner by shouting

Dozens of tactical modules have to override the economy without knowing about each other. The winner's solution is blunt: each writes a bigger number into the same score grids.

![Score bands of the winner's modules on a log scale](/imgs/blogs/kaggle-halite-iv-solutions-18.webp)

Ordinary collect and return scores stay low. Covering a hunt writes 2e5, boxing in 2e6, escorting a new base 3e6, attacking a ship that threatens to convert 1e9, and a forced conversion 1e12. Invalid targets are set to -1e7. Magnitude works as a priority type: any box-in beats any mining, whatever the halite.

**Why it worked here.** The planner needs no special cases, and a new tactic needs only a band. **Assessment:** quick to extend, hard to reason about. Two tactics in one band compete on accidental details, and nothing documents the order except the constants. For a competition that is a good trade. For long-lived software I would use explicit (priority, score) pairs, which behave the same and can be read.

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

**What the real planner adds.** Three things matter beyond the toy:

1. **Trapped ships choose first.** A ship with one safe direction gets +1e12 priority, and each extra safe-looking direction lowers it. This is the most-constrained-first rule from constraint solving: the ship with no alternatives must not lose its only square to one with four.
2. **Everyone re-scores after every commitment.** Once a ship commits, its target is dead for the rest, a base with three attackers accepts no more, and the remaining ships are re-sorted by how their best score changed.
3. **Return slots are per base and distance.** A committed returner stores (base, distance). Another ship at the same distance from the same base loses that base; one step nearer or farther keeps it. Arrivals come one per turn, which matters because two friendly ships on one base square collide too. The rule is lifted for the final forced return.

**Assessment.** Re-scoring is what makes the greedy order competitive with joint assignment, and it is also what costs the time. When a step takes more than 2 seconds, the bot permanently switches it off, lowers its ship cap by 15 and stops pack hunting. That guard mattered: the scrape of his own ladder ratings has one submission at 1,430 whose notes say "occasional time out", and a resubmission of the same version with the guard at 1,518. (I matched ids to files by order, so treat the pairing as likely, not certain.)

### Stage 3 and the specialists

The action translator turns each task into a move, still checking collisions. Around this skeleton sit the modules that fill most of the 11,000 lines:

- **Badness hierarchy.** Moves that risk destruction in 1, 2 or N steps get very low scores.
- **Boxing in.** Surround a loaded enemy so every move it has is a collision. The code looks for at least 4 lighter ships within distance 6, all four directions covered, and no enemy base in an escape square. Tom credits the 8th-place team for the idea and also hunts with fewer than 4 ships when the prey's next move is predictable.
- **Hunting.** Empty ships chase loaded enemies they can reach before those reach a base, adopted after mzotkiew's hunter "completely destroyed" Tom's peaceful miner. It runs from about turn 75 to turn 299, and early in that window only 5 ships are kept out of it.
- **Base building.** One extra base per 9 ships, 7 or 8 squares apart, minus one for each threshold passed at 80%, 90% and 95% of the game.
- **Chihuahua defence.** "Pretend to be brave and protective but quickly fold over when it comes to a real fight." A counter tracks how hard a base is being flooded and abandons it at 5.
- **Camping.** At most two ships harass enemy bases, only when clearly ahead, and each camper lost uses up half a slot.
- **Rescue missions.** Empty ships escort a trapped ship to safety.

### Learning the opponent, inside a rules bot

Tom calls his most solid part a set of small online opponent models. When two empty ships could collide, both die, so the right move depends on whether this opponent swerves. The zero-halite model answers from data: for each opponent it tracks six rates, near a base and away, for three behaviours (attacked my square, stayed adjacent, closed in from distance 2), over the last 120 relevant situations, ignoring forced moves.

**The prior is the clever part.** With no data, what should the bot assume? The code pads missing observations with risky ones until a minimum count is met: 8 for staying adjacent, 15 for closing in away from bases, 50 for closing in near one. Then it ignores an equal-cargo threat only if the rate is exactly zero.

![Estimated risk rate for a calm opponent and one that lunged once](/imgs/blogs/kaggle-halite-iv-solutions-19.webp)

The padding rule fits in one line, so it can be run:

```python
# Illustrative toy with the winner's published constants, not his code: rate of risky
# moves for one behaviour, with missing observations counted as risky up to `pad`.
def rate(risky, seen, pad):
    return (risky + max(0, pad - seen)) / max(seen, pad)

cases = [("new opponent, near base", 0, 0, 50), ("12 calm encounters", 0, 12, 50),
         ("50 calm encounters", 0, 50, 50), ("1 lunge in 50", 1, 50, 50),
         ("1 lunge in 120", 1, 120, 50)]
for name, risky, seen, pad in cases:
    r = rate(risky, seen, pad)
    print(f"{name:26s} rate {r:.3f} -> {'ignore as threat' if r <= 0 else 'keep clear'}")
```

```console
new opponent, near base    rate 1.000 -> keep clear
12 calm encounters         rate 0.760 -> keep clear
50 calm encounters         rate 0.000 -> ignore as threat
1 lunge in 50              rate 0.020 -> keep clear
1 lunge in 120             rate 0.008 -> keep clear
```

An opponent is guilty until it has shown fifty calm encounters, and one lunge keeps it guilty for as long as it stays in the window. The same data is read the other way when Tom is the hunter: to predict where prey can flee, the code uses a separate flag that is true only after a real risky move, so an unknown opponent is assumed timid. Two opposite priors on one dataset, each erring in the direction that is cheap for its question. The writeup does not mention this.

A second model learns the cargo at which a boxed-in opponent converts to escape. It starts between 250 and 500 and tightens as it sees ships convert, or fail to, under pressure.

**Why it worked here.** A 400-step game against the same three bots gives enough repetitions to estimate a handful of rates, and most bots are deterministic enough for the rates to be sharp. **Assessment:** this is the quiet reason rules won. The bot adapts to each opponent within a game using statistics simple enough to print and debug. It is fragile against an opponent that changes behaviour late, but few bots did. The pattern transfers to any repeated interaction: estimate a few behavioural rates, and choose the prior by which mistake costs more.

### Tuning: an optimiser that was rewarded for losing

Tom built a serious tuning rig. Bayesian optimisation (`skopt`) proposed configurations, each played four-player games against a pool of older versions, public agents and purpose-built exploiters, and the average pairwise win rate went back to the optimiser.

| Run | Dates (2020) | Parameters | Configurations | Games |
| --- | --- | --- | --- | --- |
| I | 25 to 26 June | 21 | 192 | 19,300 |
| II | 26 to 27 June | 21 | 162 | 16,200 |
| III | 28 to 29 June | 25 | 134 | 13,400 |
| V | 3 July | 29 | 129 | 12,900 |
| VI | 23 July | 44 | 17 | 850 |
| VII | 27 July | 43 | 49 | 7,350 |
| VIII | 7 to 8 September | 64 | 19 | 950 |

The counts come from the CSV logs in the repository; runs IV, IX and X replay fixed configurations. As the agent grew, the search shrank: 192 tries for 21 parameters, then 19 tries for 64. No optimiser can do much with that, and the final four configurations, which differ in only 3 to 5 values, were picked by hand.

The last row hides something stranger. On 8 August a commit moved the tested agent from seat 0 to seat 2, to test the code that tracks history. The scoring code still read the first row of each game, which is seat 0. From then on the optimiser was fed an opponent's result.

The logs confirm it. In run VIII the optimiser recorded a mean score of 0.634, while the separate progress log, which reads the correct seat, has the agent at 0.136. Pairwise scores of the four players must sum to 2, and three opponents at 0.634 plus one agent at 0.136 make 2.04. It was looking for configurations that lose.

This is my reading of the code and logs; the author does not mention it. The damage was probably small, because VIII is the only search in the current files after that commit and nothing shows its output reached the final agent. Tom dropped the approach anyway: "In the last week, I abandoned the internal validation and only then optimized the strategy for the opponent distribution on the leaderboard."

**Assessment.** The check that would have caught it is one line: the score given to the optimiser must equal the score in the log. Run your tuner once on a configuration you know is terrible. If it is pleased, stop.

### Why it beat second place

Raine Force published head-to-head results for both teams' best five agents.

![Win share of the top two against five rivals](/imgs/blogs/kaggle-halite-iv-solutions-21.webp)

| Opponent | Tom, wins to losses | Raine Force, wins to losses |
| --- | --- | --- |
| Each other | 38 to 28 | 28 to 38 |
| convexOptimization (3rd) | 30 to 14 | 20 to 20 |
| Uninstall LoL (4th) | 45 to 14 | 20 to 28 |
| Leukocyte (5th) | 24 to 9 | 17 to 5 |
| mzotkiew (6th) | 55 to 8 | 22 to 18 |

Tom won 58% against Raine Force directly, a modest edge on 66 games. The rating gap comes from the rest: he took 87% against mzotkiew where Raine Force took 55%, and 76% against Uninstall LoL where Raine Force lost more than it won. That is what per-opponent modelling should look like in the data, though no ablation isolates it. In a comment Tom says his best agent against three copies of Raine Force's is "about 50/50".

**What remains unknown.** Tom reports no ablation per module, no average step time and no hardware, and does not say which of his 22 submissions finished at 1592.3. I therefore describe the final submitted versions, not "the winning file". **Overall assessment:** the score is a sum of many modest modules on a skeleton that let them coexist. The skeleton, the mask and the opponent counters transfer. The 11,000 lines of tactics do not.

## 5. The rest of the top ten

### 2nd: Raine Force, and robustness to the leader

Raine Force ("Despite my team name … my agents are 100% rule based") is one person, and the bot is organised differently from the winner's. Work is owned by stateful **Projects**. Each turn every project updates its priority and says whether it survives; then they run in priority order, holding ships and a halite budget that others cannot take. The [published agent](https://github.com/viewlagoon/HaliteRaineForce/blob/master/raine_force_best_agent.py) is 4,936 lines under the Apache 2.0 licence.

| Project | One per | Priority | What it reserves |
| --- | --- | --- | --- |
| Expedition | game | 1e8 when a base is needed, 1e6 when optional | a leader, helpers, up to 1,000 halite |
| Defence | own shipyard | 200,000 minus 10,000 per step to the nearest enemy, plus local halite | 1 ship, up to 500 halite for a spawn |
| Hunt | enemy ship | 1e4 if a surround exists | 5 to 8 ships |
| Escort | own ship | rises with the cargo guarded | 1 empty ship |
| Mine | halite square | minable amount × 100 × 0.8 per step | 1 miner |

**The surround test.** A hunt starts only if at least five ships lighter than the prey are within 3 squares and all four escape sides are covered.

![The surround test with five hunters, and a rejected hunt with three](/imgs/blogs/kaggle-halite-iv-solutions-22.webp)

The awkward part is the diagonal ships, each of which could guard either of two sides. This is the core of the assignment, from the published file (Apache 2.0, © viewlagoon; debug lines removed, comments translated from Japanese):

```python
previous_role = int(previous_roles.get(ship.id, -1))
im = None
if 0 < m:
    # respect the area it was guarding last turn
    if I_NORTH <= previous_role and (m & (1 << previous_role)):
        m = (1 << previous_role)

    im = DIRECTION_MAPPING[m]
    if im < I_NORTH_EAST:
        dp_index[im] = 1
    else:
        dp_index[im] = min(2, dp_index[im] + 1)
    candidates[im].append(ship)
    count += 1
# (after the loop over nearby ships)
if count < 5:
    return False
# assigning sides to diagonal ships is tedious, so it is precomputed in HUNT_DP
diag_distribution = HUNT_DP[dp_index[1], dp_index[2], dp_index[3], dp_index[4],
                            dp_index[5], dp_index[6], dp_index[7], dp_index[8]]
if diag_distribution[0] == HUNT_IMPOSSIBLE:
    return False
```

- `m` is a bitmask of the sides this ship can reach in time. If last turn's side is still in it, the mask collapses to that side, so ships do not swap roles every turn. It is the same hysteresis idea as Tom's stay bonus.
- `DIRECTION_MAPPING` turns the mask into one of 8 compass sectors. A straight sector only needs a yes or no. A diagonal one counts to 2, because two ships there can cover both adjacent sides.
- That leaves 2⁴ × 3⁴ = 1,296 possible situations, few enough to solve in advance. At run time the matching is a single table lookup.
- Either rejection means no ship joins, so a hopeless chase costs nothing.

**The signature move** is the early second shipyard. Before step 50, with at most one yard, Expedition fires unconditionally: it reserves 1,000 halite and converts a ship, so the bot often runs 7 ships and 2 shipyards where others run 9 and 1. Later rules allow 1 yard per 7 ships, 1 per 6 on rich boards, and 1 per 4 when nobody has more ships. The motive was defensive: hunting made carrying halite far "often impossible or quite risky".

![One shipyard with long trips versus two with short trips](/imgs/blogs/kaggle-halite-iv-solutions-10.webp)

**What it bought.** The published table totals 157 wins and 129 losses against top teams, 54.9%. Against Tom it is 28 to 38, or 42%, the strongest result anyone reports against the winner, because dense shipyards blunted his base harassment. The worst matchup was not the leader but Uninstall LoL, at 20 to 28.

**Two safeguards that never fire.** The writeup says the bot punishes campers, and the author comments that hunts are limited when the prey has two empty defenders. In the shared code, as I read it, neither can run. The method that decides on punishing a camper computes its answer, logs it and has no `return`, so its caller always receives `None`. The defender check is guarded by `opponent_safe_direction < 0`, on a value that starts at 31 and only has bits cleared, so it can never be negative. The README says some lines were changed for sharing but that behaviour "must be same" as the submission. A bot can finish 2nd of 1,139 with two dead features, which says something about how rarely anyone checks that a rule fires.

**Assessment.** The gain comes from the opening and from projects that persist, not from optimisation. Persistence fixes the ship that changes its mind every turn; the price is stale state, which the author kept to a minimum to stay debuggable. The transferable idea is to design against the leader's main weapon rather than for average strength. Also worth stealing: randomness seeded by player and step, so any replay can be reproduced exactly, and local tests of 4 hand-picked agents over all 24 seat orders, which remove seat luck. No ablation and no game counts are reported.

### 3rd: convexOptimization, no writeup

The team at 1513.5 never published, but it left traces. In the comments the team says its agent was initially forked from the public Optimus Mine agent, and that it shares with the winner an override of early collection, multi-level decisions and camping attacks. It also says it must "keep a very high proportion of 0 halite" ships to avoid losing too many. Tom calls their early-game collecting "miles ahead of mine", which pushed him to forbid his first ships from mining near his own base and send them to steal from opponents' quadrants instead.

There is one more trace. The dataset notebook released by the 8th-place team imitates a single team, id 5234835, and Raine Force's results table lists that id as convexOptimization. So a clone of this unpublished bot is, in effect, public.

**Assessment.** The comments fit a rules bot, but nobody says so outright, so the scorecard keeps "unknown".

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

**How the farm is laid out.** Three yards form a triangle when every pair is 7 to 8 steps apart. Squares within 6 steps of all three are the farm; an outer ring two steps wider is harvested earlier. The comments in the code call them the yolk and the white of the egg.

![A triangle of shipyards, its farm core and its outer ring](/imgs/blogs/kaggle-halite-iv-solutions-23.webp)

The base harvest threshold is `clip(step + 70, 80, 480)`: about 120 at step 50 and 270 at step 200, then adjusted for how many enemies are hunting and how large the fleet lead is. The toy says wait for 400; the bot is less patient early because an unguarded rich square gets stolen. Farming runs from step 30 to an estimated end between 325 and 365, and then everything is mined out.

**How it was implemented.** Most of the bot exists to defend the farm. Each ship gets one of 10 types per turn (mining, returning, hunting, guarding, defending among them), and guards patrol a border zone. A **dominance** map steers them: every ship contributes more the emptier it is, `(110 - cargo) / 110` floored at zero, each yard adds 1.5, the result is blurred with a wraparound Gaussian, and a player's dominance is their value minus the strongest rival's. Mining targets build on the [optimal-mining notebook](https://www.kaggle.com/solverworld/optimal-mining-with-carried-halite) by SolverWorld, who was on the 8th-place team.

**One solver call moves the fleet.** Rows are ships; columns are every square any ship can reach this turn, plus a few "convert" columns. One linear sum assignment picks everything at once, "without any order". One column per square makes friendly collisions impossible. The scores explain the behaviour:

| Situation on the target square | Score |
| --- | --- |
| Lighter enemy already on it | about -(750 + my cargo) |
| Lighter enemy next to it | 90% of that |
| Enemy with equal cargo on it | -450 |
| Enemy shipyard worth attacking | +400 |
| Stopping on a growing farm square | -135 |
| Reward for doing the ship's job (mining, returning, hunting) | +105 to +124 |

Danger outweighs purpose by about six to one, so a ship gives up its job long before it takes a losing fight. They report that this improved the bot "significantly compared to our old approach, which computed a move order for all ships".

**The tuner that measured nothing.** Parameters, 120 per set, were first tuned by an evolutionary algorithm: 12 genomes, the top 4 survive, TrueSkill ratings from four-player games. The writeup says it worked "quite well in the first half", then was dropped for "symmetry, overfitting and little noise". The [tournament code](https://github.com/0Zeta/HaliteIV-Bot/blob/master/haliteivbot/rule_based/bot_tournament.py) suggests a deeper problem. It shuffles the seats, then applies the same shuffle to the results a second time instead of undoing it, and then uses `argsort` output as if it were a ranking. This reimplementation enumerates every case:

```python
# My reimplementation of the two steps, not the team's code: enumerate all finishing
# orders and all seat shuffles, and compare true places with recorded places.
from itertools import permutations
right = 0; tab = [[0] * 4 for _ in range(4)]
rank = lambda x: [sorted(x, reverse=True).index(v) for v in x]   # 0 = winner
for score in permutations([10, 20, 30, 40]):                     # score of bot 0..3
    for s in permutations(range(4)):
        res = [score[i] for i in s]                              # seat k holds bot s[k]
        res = [res[i] for i in s]                                # the shuffle, applied again
        order = sorted(range(4), key=lambda i: res[i])           # argsort
        got = {s[k]: 3 - order[k] for k in range(4)}             # used as if it were a rank
        true = rank(score); right += all(got[b] == true[b] for b in range(4))
        for b in range(4): tab[true[b]][got[b]] += 1
print("fully right:", right, "of", 24 * 24)
for t, row in enumerate(tab):
    print("true place", t + 1, "-> recorded as 1st..4th:", row)
```

```console
fully right: 24 of 576
true place 1 -> recorded as 1st..4th: [144, 144, 144, 144]
true place 2 -> recorded as 1st..4th: [144, 144, 144, 144]
true place 3 -> recorded as 1st..4th: [144, 144, 144, 144]
true place 4 -> recorded as 1st..4th: [144, 144, 144, 144]
```

A winner is recorded as last exactly as often as first. Averaged over shuffles, the rating carries no information about who won. The authors do not mention this, and one caveat applies: if worker processes reused the same random seed, some arbitrary bias could survive. Both steps are in the first tournament commit and the last. What looked like one genome "snowballing and winning by chance" may have been exactly that.

**What it cost.** The bot peaked at 3rd during the final week. The farm also made it fragile: it "cannot simply move" its plantations, so it defends shipyards at all costs and often drains itself and the attacker "so much that we and the opponent ... finish in the last two places". A bug introduced the day before the deadline left the final bots weaker than they should have been.

**Assessment.** The strength is in the strategy and the move solver; the parameters were, in effect, hand-set and lucky. Joint assignment transfers to any fleet problem. The farm is specific to a resource that compounds and to opponents who do not punish fixed assets. The 28 to 20 record against Raine Force suggests a defended farm also beats a dense, aggressive opponent, while 14 to 45 against Tom shows its ceiling.

### 5th: Leukocyte, the best learned agent

Panpan Zhou found rules full of "too many corner cases". RL failed on reward design, so he kept the replay buffer he had built and swapped the targets for top players' actions in their winning replays: [behaviour cloning](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets), supervised per ship per step.

**Input and network.** The board is rolled so the acting ship sits at the centre: 1 halite plane, 4 ship planes, 4 shipyard planes. A ship is written as `(cargo + 1000) / 1000`, so an empty ship reads 1.0 and an empty square 0. A 21-number vector adds banks, fleet sizes, the step and halite statistics. Six unpadded convolutions shrink 21×21 to 3×3, and two dense layers output six actions. By my count from the code that is 348,582 parameters, and three models cover steps 0 to 75, 75 to 325 and 325 to 400.

**Training.** Weighted cross-entropy, Adam, batches of 64, on games where the imitated player finished in the top two, with mirrored copies. The convert class carries a weight of 400 or 2,000, depending on which of two surviving configurations you read, because conversions are so rare. The one published log, a fine-tuning run for the opening model, is flat:

| Epoch | Loss | Accuracy on training batches |
| --- | --- | --- |
| 0 | 0.347 | 0.622 |
| 5 | 0.346 | 0.621 |
| 11 (partial) | 0.347 | 0.616 |

I averaged these from the notebook's printed lines. About 62% agreement on opening moves was enough for a top-five recipe. That is less odd than it sounds: many squares are near-ties, and reaching the same target by a different path counts as an error. There is no held-out set.

**Why did this work when RL did not?** Cloning turns credit assignment into labelling: every ship at every step has a target, what the top player's ship did. The shared reward that sank Tom's network is not needed.

**Steering a frozen network.** The trick I would copy is how he changes behaviour without retraining.

![Editing the enemy ship plane so an empty ship walks to an enemy yard](/imgs/blogs/kaggle-halite-iv-solutions-24.webp)

The writeup says he adds extra halite at enemy bases to draw empty ships into attacking. The [submission code](https://github.com/panpanzhouhouston/HaliteIV/blob/master/submission_example.py) shows that the main version edits something else, the enemy ship planes. It has no licence, so this is a paraphrase:

```python
# Paraphrase of how Leukocyte's submission edits the input, for empty ships only.
if attack_empty:           # large fleet, or very late in the game
    enemy_ships *= 1.05                                    # an empty enemy (1.0) now looks loaded
if attack_shipyard:        # after step 50, with enough ships
    enemy_ships = max(enemy_ships, 1.1 * enemy_yards)      # phantom ship carrying 100
if attack_shipyard_hard:   # dominant fleet
    enemy_ships = max(enemy_ships, 1.2 * enemy_yards)      # phantom ship carrying 200
    halite = max(halite, 0.3 * enemy_yards)                # plus 300 halite underneath
move = clone(enemy_ships, halite, everything_else)
```

The network has learned "an empty ship hunts a loaded one". Paint a loaded ship on an enemy yard and the hunting reflex becomes a base raid. Multiply by 1.05 and an equal trade looks like prey. The strategy is written in the network's own vocabulary.

**Decoding.** Ships are sorted by nearby halite, crowding and risk, and each takes its most likely unclaimed move. Spawning is a pure rule with a ship cap that falls from 60 to 15. Conversion is learned but fenced by distances and a yard cap. The other dial is the class weight on "stay": lower it and ships mine less and roam more. His best bots learned mostly from Fei Wang's and mzotkiew's replays, not the top three.

**Assessment.** The gain comes from data choice and input edits, not from the network, which he barely varied ("I didn't try many other different network structures"). In a comment Tom agrees: "data quality still beats the quality of the model architecture." Input editing is cheap and reversible, but it works only for behaviours the clone already has. The weak point is measurement: no held-out accuracy, no ablation, and no score per version is reported. The series compares cloning setups in [imitation learning from replays](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays).

### 6th: mzotkiew, intentions summed and assigned

mzotkiew's [writeup](https://www.kaggle.com/competitions/halite/discussion/185865) is the shortest in the top ten, and the [bot](https://github.com/mzotkiew/Halite-IV/blob/master/haliteBot.py) is the best one to study first: 722 lines, one main function, almost no memory. Each ship can end the turn on one of five squares, and each square gets an "intention" summed from hand-set terms.

![Five end squares scored by summed intentions](/imgs/blogs/kaggle-halite-iv-solutions-12.webp) A second assignment hands out targets (surrounded loaded enemies, intruders, halite, rescues, enemy and future shipyards, one new shipyard per 6 to 8 ships). A third layer holds exceptions, chiefly an end-game recall where own-ship collisions stop mattering. It mattered beyond its rank: its hunting "completely destroyed" Tom's peaceful miner mid-competition, and the 26th-place author copied its all-out final deposit.

The weights form a hierarchy that can be read at a glance:

| Term | Weight |
| --- | --- |
| A lighter enemy can reach the square | -64 |
| An empty ship stopping on halite where it could be surrounded | -40 |
| A loaded ship entering a square where it could be surrounded | -8 × how surrounded |
| Defender heading for its yard | +16 |
| Closing the trap on an endangered enemy | +8 |
| Stepping toward the assigned target | up to +4 |
| Loaded ship stepping toward home | +1 |

Death outranks a trap, a trap outranks defence, defence outranks a kill, a kill outranks a target, and going home is what is left when nothing else applies. Two assignments do the rest: one matches ships to targets, whose result becomes only the +4 nudge, and one matches ships to next squares. This toy uses his weights on two ships:

```python
# Illustrative toy using mzotkiew's published weights: additive intentions, then one joint
# assignment. Two ships want the same square; one also has a lighter enemy nearby.
from itertools import product
MOVES = {"N": (-1, 0), "E": (0, 1), "S": (1, 0), "W": (0, -1), "stay": (0, 0)}
ships = {
    "miner (cargo 0)": {"pos": (5, 5), "terms": [("E", 4.0), ("stay", -1.0)]},
    "hauler (cargo 300)": {"pos": (5, 7), "terms": [
        ("W", 4.0),                       # its target
        ("N", 1.0), ("N", 0.5),           # toward home; only heavier enemies there
        ("stay", -64.0), ("E", -64.0)]},  # a lighter enemy reaches these squares
}
score = {s: {m: sum(v for mv, v in d["terms"] if mv == m) for m in MOVES}
         for s, d in ships.items()}
def end(s, m):
    (r, c), (dr, dc) = ships[s]["pos"], MOVES[m]
    return r + dr, c + dc
def total(plan):
    return sum(score[s][m] for s, m in zip(ships, plan))
plans = [p for p in product(MOVES, repeat=2)
         if len({end(s, m) for s, m in zip(ships, p)}) == 2]   # no shared square
for s in ships:
    print(f"{s:19s}", score[s])
greedy = [max(MOVES, key=score[s].get) for s in ships]
print("each ship alone:", greedy, "end on", [end(s, m) for s, m in zip(ships, greedy)])
best = max(plans, key=total)
print("joint assignment:", list(best), "total", total(best))
```

```console
miner (cargo 0)     {'N': 0, 'E': 4.0, 'S': 0, 'W': 0, 'stay': -1.0}
hauler (cargo 300)  {'N': 1.5, 'E': -64.0, 'S': 0, 'W': 4.0, 'stay': -64.0}
each ship alone: ['E', 'W'] end on [(5, 6), (5, 6)]
joint assignment: ['E', 'N'] total 5.5
```

Alone, both ships would pick square (5, 6) and collide. Jointly, the miner keeps it, and the hauler takes its second-best move, home, instead of a square a lighter enemy can hit. No rule says "yield to the miner"; it falls out of the sum.

**Two details worth noting.** The return decision is implicit: a ship may target a mining square only if 5.9 times its expected gain exceeds the cargo aboard. As cargo grows, fewer squares qualify, until none do and the +1 home pull is all that remains. And after step 300 the bot looks for a rival with more banked halite but less total value counting ships. Against that player it accepts equal trades, because an even exchange helps whoever has more to lose.

In the final turns, own-ship collisions stop mattering and loaded ships run straight home. The author found a flaw while writing it up: two ships with equal cargo still destroy each other.

**Assessment.** It mattered beyond its rank. Its hunting "completely destroyed" Tom's peaceful miner mid-competition, the 5th-place clone learned from it, and the 26th-place author copied its all-out final deposit. The additive scale is the reason a 722-line bot stayed within 7 points of 4th place. Its limits are equally plain: no opponent model, and a surround count that ignores cargo, so it can overstate danger. It won 8 and lost 55 against Tom, the bot with the most opponent modelling, though no test isolates the cause. No ablation or tuning method is reported.

### 7th: (⊙﹏⊙), no writeup

The team at 1462.3 never published, and I found no code, comment or profile that says how it worked. Raine Force's table records 19 wins to 10 against it, and Tom 26 to 4. That is all.

### 8th: segmentation over the whole board

The KhaVo Dan Gilles Robga Tung [writeup](https://www.kaggle.com/competitions/halite/discussion/183312) has two bots in it, and the comparison is the lesson.

**The manual bot** solved two assignments per turn, mission then move. Its best idea is a geometric hunting rule: to be sure of a kill, put at least one lighter ship in each quadrant around the prey (the figure reconstructs them from the text as four cones), then have each predator step toward the boundary lines. With a quadrant empty, "the chase will be mostly unsuccessful".

![One predator per cone leaves the prey no safe move](/imgs/blogs/kaggle-halite-iv-solutions-9.webp)

Aggressiveness, the share of empty ships allowed to attack, was 0 for the first 50 steps, then alternated between 0.8 and 0.3 every 60 steps, fixed at 0.3 from step 320; they tried "a dozen combinations". The README says this bot alone would have ranked 14th. The manual bot in the repository is a different design, a state machine with seven ship states and no assignment, so the two-assignment version is described but not published.

**The ML bot** is the reason this team matters. From more than 100,000 scraped replays, most submissions trained on about 3,000 recent top matches, refreshed daily. Each turn becomes an image and the label is a 5×21×21 map, one action per square. The released version has 29 channels: halite, own and enemy ships, cargo, bases and banks, empty ships, distances to bases, dominance maps, each ship's last action, and a threat count of lighter enemies within distance 2.

![The released network drawn to scale, from 29 input channels to 5 action maps](/imgs/blogs/kaggle-halite-iv-solutions-25.webp)

**The network is not what the label suggests.** It is described as a U-Net with an EfficientNet-B0 encoder. In the code, depth 2 means only the first three EfficientNet blocks ever run. In front of them sit five full-resolution convolutions that double the width each time, from 29 to 928 channels, an idea borrowed from a [steganalysis competition](https://www.kaggle.com/c/alaska2-image-steganalysis/discussion/168542) where early downsampling also destroys the signal. By my count the active network has 5.55 million parameters, and 93% are in those five added layers. One square is one pixel here, so the capacity went where the pixels are still separate.

| Setting | Value |
| --- | --- |
| Loss | binary cross-entropy plus Dice over the whole crop |
| Optimiser | RAdam with Lookahead, learning rate 0.1 (0.05 for the encoder) |
| Batch, precision | 560, 16-bit, sized for an RTX 2080 Ti |
| Epoch | up to 1.5 million sampled frames; best usually at epoch 15 to 20 |
| Time | 5 to 20 hours on one consumer GPU |
| Data on disk | 11 GB of games becomes a 120 GB training set |

It started from David NQ's [PyTorch starter](https://www.kaggle.com/david1013/pytorch-starter) and trained with [Catalyst](https://github.com/catalyst-team/catalyst). Augmentation swaps enemy channels, flips and rotates the board, and takes 32×32 wraparound crops.

**From map to moves.** The [inference code](https://github.com/digitalspecialists/halite4/blob/master/main.py) reads the five action probabilities at each own ship, sharpens the four moves with a power of 2.7, and draws a random ranking of actions without replacement. The k-th action drawn scores about 5 minus k. Those scores fill one cost matrix, rules are added into the same matrix, and one assignment solves it. A square next to a lighter enemy gets -1000, so the rule beats the network every time. From step 360, empty ships get +2500 toward the leading rival's yard. The writeup does not say why the ranks are random. My guess is that it stops a clone from locking a ship into a two-square loop.

**What the writeup and code report.** There is no experiment table, so I collected the comparisons they do make:

| Comparison | Outcome |
| --- | --- |
| Pure network plus assignment | around rank 20 |
| Spawn, convert and base defence moved to heuristics | up about 10 ranks, into the top ten |
| Training only on games from players rated 1330 and up | agents reached 1400+ with heuristics |
| Merging the three enemies into shared channels | "Results are varied" |
| Aggressiveness switching between 0.8 and 0.3 (manual bot) | better than a fixed value |
| Two guards out of 12 ships (manual bot) | costs "roughly 17%" of mining efficiency |

The network out-mined their manual bot and copied attack formations they "struggled so hard to code". Its losses came from battles where it "cannot fully imitate" manual attacks.

**Two slips, by my reading.** Test-time augmentation runs five shifted copies of the board, but the decoding step reads only copy 0, so the extra forward passes change nothing. And in training, the mirror augmentation swaps the last-action channels for north and south when it should swap east and west, while the labels are swapped correctly. The effect on strength is unknown. Neither is visible in the loss, and the team says as much about its blind spot: "We didn't have a good metric on how good a move was other than improving Dice and CrossEntropyLoss."

**Assessment.** The jump that counts is from rank 20 to the top ten, and the team credits heuristics for it, not the network. Whole-board labelling is the better long-term idea than 5th place's one ship at a time: every ship's action is predicted with the fleet in view, and cost does not grow with fleet size. In this competition the simpler clone still finished higher, by 44.6 points, with a sixteenth of the parameters. Later competitions vindicated the shape: see the [post on observation encoding](/blog/machine-learning/learn-from-kaggle/game-agents-observation-encoding-multi-unit).

### 9th: PS, writeup deleted

PS (1435.9) posted a thread that both the organisers and the community compilation linked as the 9th-place writeup. It now reads "Deleted Topic". The surviving replies praise a well-documented bot of under 1,000 lines, and say nothing about how it worked.

### 10th: Fei Wang, no writeup but 689 commits

Fei Wang did not publish a writeup, yet three top-ten teams credit this bot: 1st and 4th for the triangle of bases, and 5th for the replays its best clones learned from. The [repository](https://github.com/flynnwang/kaggle_halite4) is public, and it holds something no writeup in this competition offers: a running experiment log. Most versions carry their local results in the header, as the share of games finished 1st to 4th against three other bots.

![Share of local games finished first for eight versions](/imgs/blogs/kaggle-halite-iv-solutions-26.webp)

| Version | Change | Games | Finished 1st |
| --- | --- | --- | --- |
| v4_9_5 | closing phase from step 300 | 428 | 46.7% |
| v5_0_0 | adds a network that predicts enemy moves ("too aggresive") | not stated | 32.5% |
| v5_0_0 | uses that prediction only for attack targets | 1,000 | 38.4% |
| v4_15_10 | baseline for the next group | 651 | 26.7% |
| v4_15_11 | harvests until enough cells are covered, more attackers | 404 | 56.4% |
| v4_16_09 | more shipyards | 395 | 52.2% |
| v4_16_10 | retreat from three or more lighter enemies | 1,084 | 78.8% |
| v7_0_3 | last version | 464 | 71.8% |

Compare only within a group, since the opponents change after the third row. The 8-point drop from 46.7% to 38.4% is almost three standard errors of the difference (about 2.9 points at these game counts), so it is probably real, and the next bot removed the network. The 27-point rise from v4_16_09 to v4_16_10 is the largest late step in the log, and it is a rule about running away, tested together with one change to how risky squares are scored.

**How the bot works.** Mining value is `(cargo + mined) / (distance + turns + distance home / 7)`. Dividing the trip home by 7 keeps ships out longer than an honest round-trip rate would. One assignment covers halite squares, yards, trapped enemies and threatened yards; a second picks moves, with a square that a lighter enemy can hit costing 500 plus the cargo aboard. An enemy counts as trapped when lighter ships hold 3 of its 4 quadrants. Squares below 0.8 of the board mean are left to regrow. RL work ended on 16 August with a commit titled "give up RL".

**Assessment.** The strongest evaluation habit in the top ten did not produce the highest rank. The likely reason is in the log itself: the opponents are three of the author's own older bots, so 78.8% measures progress against the past, not against Tom. Copy the habit of 400 to 1,000 games per change with the result written next to the code. Then fill the opponent pool with other people's strategies, as covered in [ladder strategy and local evaluation](/blog/machine-learning/learn-from-kaggle/game-agents-ladder-strategy-and-local-evaluation).

## 6. Beyond the top ten

Thirteen writeups are published across all ranks (11 forum posts, one GitHub repo, one notebook), and this post covers all 13; two more (9th and 16th) were deleted. The seven below the top ten each have one idea worth taking.

**11th, [Starek](https://www.kaggle.com/competitions/halite/discussion/185656): guess what everyone will do, then guess again.** Every ship on the board starts with a 20% chance of each of five moves. Each move is then reweighted: a teammate that may also go there makes it less likely, a heavier enemy there makes it much more attractive to a hunter, and more halite makes it better. Normalise, and repeat a few times. The result is a probability of attack per square rather than a worst-case danger map, "at the core of why my ships rarely die". It also handles a hunter with several possible prey, which a worst-case map cannot. *Assessment:* the best idea outside the top ten, a cheap version of iterated best response. Its accuracy was only judged by watching replays. Removing an older hard rule to avoid lighter enemies moved the bot from about 1100 to about 1200: the soft model worked once the crude one stopped overriding it.

**17th, [team-tokai](https://www.kaggle.com/competitions/halite/writeups/team-tokai-17th-solution): capacities instead of rules.** Mine to step 100, hunt and let halite regrow until 300, then harvest. Ship-to-target and ship-to-square matching are both minimum-cost flows. In the [code](https://gist.github.com/minaminao/cbe4a3d514ea9ae924cb5d59181d78cc), an exposed enemy accepts at most 4 attackers and one deep in the home area 2. A flow network expresses that as an edge capacity, where a plain assignment needs duplicated columns. They rejected RL early, citing the ${6^{30}}$ joint actions of a 30-ship fleet. *Assessment:* the cleanest formulation of "how many ships on this job". The fixed phase calendar is the weak part, since it ignores what opponents do.

**23rd, [Syncbot](https://www.kaggle.com/competitions/halite/discussion/185626): clone one decision, not the player.** Targets go through the Hungarian algorithm, paths through Dijkstra with danger as edge cost. For spawning, a 6-4-4-1 network imitates top players such as mzotkiew and reaches 98% accuracy; the [code](https://github.com/IDl0T/halite20) runs it as plain NumPy. *Assessment:* narrow cloning is a good middle road, but 98% needs a baseline. If the answer is usually "do not spawn", a constant would also score high.

**25th, code only.** The bot [w9PcJLyb/HaliteIV-bot](https://github.com/w9PcJLyb/HaliteIV-bot) extends Optimus Mine and picks moves by falling through 16 increasingly desperate options, from "mines, attacks and is fully safe" to "anything not taken". *Assessment:* easy to read and hard to break, but it cannot trade a little risk for a large gain, because the order of the ladder is fixed.

**26th, [HuiUnited](https://www.kaggle.com/competitions/halite/writeups/huiunited-post-mortem-for-huiunited-s-halite-iv-bo): simple hunting is worth 100 points.** The bot started as dig, steer, deposit, and stalled at 1100 as its ships died from step 70 on. Uncoordinated hunting by empty ships brought about 1200, and the author credits most of that to ships staying alive rather than to kills. The [final version](https://github.com/arpakornb/Halite4) starts hunting when two opponents look like aggressors, each averaging over nine empty ships. *Assessment:* the clearest evidence that carrying nothing is itself a defence.

**29th, [Team 677](https://github.com/josgoo/Halite): one currency for everything.** The team ([thread](https://www.kaggle.com/competitions/halite/discussion/190474)) scores every option as value per turn times probability of success. Mining becomes `max over t of (1 - 0.75^t) × halite / (distance + t)`, times the chance that no enemy arrives within two moves. The best digging time does not depend on the halite, so it can be precomputed per distance. *Assessment:* the right unit, since it makes mining and fighting comparable. The result was held back by the framework: six weeks of design with no code, all of it for mining.

**42nd, code only.** Arun P R shared a [notebook](https://www.kaggle.com/arunprathap/halite-iv-swarm-of-bots-silver-submission) with no method description.

None of the 13 is a pure RL agent.

### A year later: how far does one DQN per ship get?

In 2021 two students at Lund University returned to the question in a [master's thesis](https://lup.lub.lu.se/student-papers/record/9059757). One DQN acts for each ship from a ship-centred view, with conversion and shipyards scripted, in two-player games. They then ran 41 agents through 12,998 games.

![Elo ratings of rules bots and DQN agents in the thesis arena](/imgs/blogs/kaggle-halite-iv-solutions-27.webp)

The best DQN reached 2221: above the 26th-place bot (1842), below the 4th-place bot (2329) and below an agent labelled p6 (2475, 307 wins and no losses), which by the naming pattern should be mzotkiew's. Trained only on the end-of-game result, the same design fell to 905 and beat a weakened 26th-place bot in 2 of 1,000 games.

**Assessment.** This is the ablation Tom's month lacked. With a denser per-ship reward and the rare decisions scripted, RL plays decent Halite; with only the final result, it learns nothing. That points at the credit signal, not the network, as the main obstacle. Two caveats: one-against-one is easier than four players, and the rules bots were not tuned for it.

## 7. What did not work

| Attempt | Who | What happened | What to take from it |
| --- | --- | --- | --- |
| Deep RL from scratch | 1st | Median final halite of 0 in 75 of 85 loops; every unit shared one reward | Fix the per-unit signal before touching the network |
| DQN and actor-critic | 5th | Could not design rewards for converting and group hunting | If you cannot write the reward, look for labels |
| RL | 10th | Dropped on 16 August: "give up RL" | Set a deadline for the risky plan |
| Peaceful mining | 1st, 26th | "completely destroyed" by hunters; stalled at 1100 | A strategy is only good against a population |
| Camping on opponent bases | 1st | "the obvious best strategy is to punish campers"; cut to two campers, only when winning | An attack with a cheap counter works only on weak opponents |
| Long hauls | 2nd | Too risky once hunting spread; answered with many shipyards | Move the base, not the cargo |
| Defending a base at any cost | 1st, 4th | Tom folds and keeps mining; 4th fought and often finished last with the attacker | In a four-player game, a two-way war helps the other two |
| Evolutionary tuning | 4th | Seemed to help, then drifted; the recorded placings carry no signal | Test the harness on a known winner |
| Bayesian tuning | 1st | 19 tries for 64 parameters, scoring the wrong seat | Compare the optimiser's score with the log |
| Neural enemy-move prediction | 10th | First-place share fell from 46.7% to 32.5% | A better prediction can still make a worse policy |
| Letting the network spawn and convert | 8th | Pure ML stayed near rank 20 | Rare, costly decisions belong to rules |
| A mining-only framework | 29th | Attacking could not be added cleanly | Assume the game will change |

Two patterns stand out. Most strategic failures were failures against a population that changed when hunting arrived mid-competition: the same peaceful miner was top of the ladder in one month and prey in the next. And the quiet failures were all in measurement. Two reversed or scrambled tuners, two safeguards that never fire and one unused augmentation sat in top-ten code, and in every case the bot still played well enough that nothing looked wrong.

## 8. The Playground Edition

Because late submissions were not possible, Kaggle opened a knowledge-only Playground Edition (September 23 to December 31, 2020). It drew 79 teams; Stanley Zheng finished #1 at 1639.5, on a smaller ladder not comparable to Tom's 1592.3. None of its 14 forum topics is a solution, so its top method is unknown.

## 9. Lessons

1. **A variable number of units breaks naive per-unit RL.** The winner left RL for exactly this reason, the 5th-place author for a related one, and the later thesis shows the cure is a denser per-ship signal. Before you start, ask how many units there are, whether that number changes, and how one shared reward reaches each of them.
2. **Split scores, plans and actions.** Get conflict resolution and move translation right once, and every strategic idea becomes a score change. This is the most reusable design in the competition: it grew from 700 to 11,296 lines without a rewrite.
3. **Keep goals consistent over time.** An exponential distance mask, a stay bonus, a remembered role in a surround: three teams found three ways to stop ships from changing their minds.
4. **Imitating the leaderboard is a cheap route to gold.** Two of the top eight cloned top replays, and both kept rules for the rare decisions. Cloning gives you per-unit labels for free.
5. **Be robust to the dominant strategy, not just strong on average.** Raine Force finished 2nd because its dense-shipyard style resisted the leader's main weapon.
6. **Read the physics of the resource.** Regrowth compounds, so 4th place farmed it; a cell harvested at 400 instead of 100 paid 3.4 times more in the toy.
7. **Model each opponent online, and choose the prior by the cost of being wrong.** Six rates and a conversion threshold per opponent, assumed dangerous when defending and timid when hunting.
8. **Test the test.** Feed your tuner a bot you know is terrible and one you know is good. Two strong teams would have caught a scrambled result in minutes. Count how often each rule fires, too.

Halite set the pattern for the first era: when units multiply and reward is shared, rules and imitation win. In [Lux AI Season 1](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions), a single network commanding every unit breaks that pattern. For background, see [RL for game playing, from Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago).

## References

Ranks and ratings come from the final leaderboard, read through Kaggle's API.

**Competition**

- [Halite IV competition page](https://www.kaggle.com/competitions/halite)
- [Halite IV Playground Edition](https://www.kaggle.com/competitions/halite-iv-playground-edition)
- [Organiser recap and writeup list](https://www.kaggle.com/competitions/halite/discussion/186290)
- [Community compilation of writeups](https://www.kaggle.com/competitions/halite/discussion/184028)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Tom Van de Wiele | [discussion](https://www.kaggle.com/competitions/halite/discussion/183543) | [repo](https://github.com/ttvand/Halite) · [final agents](https://github.com/ttvand/Halite/tree/master/Rule%20agents/Leaderboard%20agents) | none found |
| 2nd | Raine Force | [writeup](https://www.kaggle.com/competitions/halite/writeups/raine-force-raine-force-writeup-2nd-place-solution) | [repo](https://github.com/viewlagoon/HaliteRaineForce) · [agent](https://github.com/viewlagoon/HaliteRaineForce/blob/master/raine_force_best_agent.py) | none found |
| 3rd | convexOptimization | no writeup | none | none found |
| 4th | Uninstall LoL | [discussion](https://www.kaggle.com/competitions/halite/discussion/183727) | [repo](https://github.com/0Zeta/HaliteIV-Bot) · [tournament](https://github.com/0Zeta/HaliteIV-Bot/blob/master/haliteivbot/rule_based/bot_tournament.py) | none found |
| 5th | Leukocyte | [discussion](https://www.kaggle.com/competitions/halite/discussion/183704) | [repo](https://github.com/panpanzhouhouston/HaliteIV) · [submission](https://github.com/panpanzhouhouston/HaliteIV/blob/master/submission_example.py) | none found |
| 6th | mzotkiew | [discussion](https://www.kaggle.com/competitions/halite/discussion/185865) | [repo](https://github.com/mzotkiew/Halite-IV) · [bot](https://github.com/mzotkiew/Halite-IV/blob/master/haliteBot.py) | none found |
| 7th | (⊙﹏⊙) | no writeup | none | none found |
| 8th | KhaVo Dan Gilles Robga Tung | [discussion](https://www.kaggle.com/competitions/halite/discussion/183312) | [repo](https://github.com/digitalspecialists/halite4) · [inference](https://github.com/digitalspecialists/halite4/blob/master/main.py) | none found |
| 9th | PS | [deleted thread](https://www.kaggle.com/competitions/halite/discussion/183658) | none | none found |
| 10th | Fei Wang | no writeup | [repo](https://github.com/flynnwang/kaggle_halite4) | none found |
| 11th | Starek | [discussion](https://www.kaggle.com/competitions/halite/discussion/185656) | none | none found |
| 16th | not stated | [deleted thread](https://www.kaggle.com/competitions/halite/discussion/183389) | none | none found |
| 17th | team-tokai | [writeup](https://www.kaggle.com/competitions/halite/writeups/team-tokai-17th-solution) | [gist](https://gist.github.com/minaminao/cbe4a3d514ea9ae924cb5d59181d78cc) | none found |
| 23rd | Syncbot | [discussion](https://www.kaggle.com/competitions/halite/discussion/185626) | [repo](https://github.com/IDl0T/halite20) | none found |
| 25th | w9PcJLyb | no writeup | [repo](https://github.com/w9PcJLyb/HaliteIV-bot) | none found |
| 26th | HuiUnited | [writeup](https://www.kaggle.com/competitions/halite/writeups/huiunited-post-mortem-for-huiunited-s-halite-iv-bo) | [repo](https://github.com/arpakornb/Halite4) | none found |
| 29th | Team 677 | [thread](https://www.kaggle.com/competitions/halite/discussion/190474) | [repo and writeup](https://github.com/josgoo/Halite) | none found |
| 42nd | Arun P R | no writeup | [notebook](https://www.kaggle.com/arunprathap/halite-iv-swarm-of-bots-silver-submission) | none found |

**Code and earlier work**

- [Optimal mining with carried halite](https://www.kaggle.com/solverworld/optimal-mining-with-carried-halite)
- [PyTorch starter](https://www.kaggle.com/david1013/pytorch-starter)
- [Stride-1 EfficientNet discussion](https://www.kaggle.com/c/alaska2-image-steganalysis/discussion/168542)
- [Catalyst](https://github.com/catalyst-team/catalyst)

**Papers**

- [Playing Halite IV with Deep Reinforcement Learning (Haapamäki and Laurell, 2021)](https://lup.lub.lu.se/student-papers/record/9059757)

**Related posts on this blog**

- [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work)
- [Lux AI Season 1 solutions](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions)
- [Imitation learning from replays](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays)
- [Reward design and credit assignment](/blog/machine-learning/learn-from-kaggle/game-agents-reward-design-and-credit-assignment)
- [Ladder strategy and local evaluation](/blog/machine-learning/learn-from-kaggle/game-agents-ladder-strategy-and-local-evaluation)
- [Observation encoding for many units](/blog/machine-learning/learn-from-kaggle/game-agents-observation-encoding-multi-unit)
- [The credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem)
- [Multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals)
- [Offline RL from fixed datasets](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets)
- [RL for game playing, Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago)
