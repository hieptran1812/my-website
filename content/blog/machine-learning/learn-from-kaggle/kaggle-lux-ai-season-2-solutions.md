---
title: "Lux AI Season 2 on Kaggle: a rules bot won twice, and the best RL agent lost to a CPU"
date: "2026-12-03"
publishDate: "2026-12-03"
description: "Lux AI Season 2 (2023) was a 1v1 terraforming race on a 48x48 Mars, and the top three were all hand-written bots. This is how ry_andy_'s roles, priority locking and forward simulation won, how the ice-conflict gambit was hidden until the last day, why flg's deep RL agent stalled at 4th on a CPU-only budget, and what transfers."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "lux-ai", "rule-based-agents", "forward-simulation", "parameter-tuning", "inference-latency"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 42
---

> **TL;DR.** Lux AI Season 2 (January to May 2023, 646 teams, $55,000) is a 1v1 race to grow lichen on a 48x48 Mars over 1,000 turns, with about 3 seconds per step on a CPU-only machine. ry_andy_ won at 2407.2 with a Python rules bot: unit roles, priority-locked actions and about 2.9 seconds of forward simulation a turn, with his "ice conflict" gambit hidden until the last day. Seven of the top ten were hand-written; the best deep RL agent, flg's, finished 4th, and ry_andy_ won the NeurIPS Stage 2 rerun too. All 19 published writeups are covered below. **The one lesson:** when every unit must plan several steps ahead inside a few CPU seconds, the cost of inference picks the method before the quality of learning does.

![Approach strip for Lux AI Season 2: the Rules family is lit, Search, Imitation, RL self-play and Hybrid are not](/imgs/blogs/kaggle-lux-ai-season-2-solutions-1.webp)

The strip lights **Rules**, not Search: the winner's forward simulation rolls out his own hand-written policy and never branches over alternatives or opponent replies. Season 1 had gone to a single network commanding every unit (the upcoming *Lux AI Season 1* post), and ry_andy_ came in "mostly under the impression that RL was going to reign supreme as in season 1." It did not, and the best RL author wrote down why.

Ladder mechanics are in the series opener, [how Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work).

## 1. The game in 60 seconds

Two players share a 48x48 map of Mars strewn with ice, ore and rubble. Factories turn ice into water and ore into metal; metal buys robots; water grows **lichen**, a crop that spreads over cleared ground. More lichen at turn 1,000 wins.

![Game card: a 48x48 map window with two players' factories, ice and ore cells, rubble, lichen spreading from a factory, light and heavy robots, and annotations for the three phases, the day/night cycle, the action queue, the collision rule and the 3 s per step budget](/imgs/blogs/kaggle-lux-ai-season-2-solutions-2.webp)

There are three phases: a simultaneous **bid** for who places first, turn-by-turn placement of 2 to 5 factories each (the number is random), then 1,000 main turns in 20 day/night cycles of 50 (30 day, 20 night).

**Heavy** robots dig fast and win fights; **light** robots are nimble but mine less. When two units enter one cell the heavy destroys the light, and between equals the one with more power survives; a self-collision kills all but one of your own units. Almost everything costs **power**, and each robot holds a **queue of up to 20 actions** whose every change costs a power fee.

As an MDP, from one seat:

- **State:** the board, every unit and factory, both players' queues (the opponent's is public), turn and phase.
- **Action:** a bid; a factory site with starting water and metal; per factory, build, water or wait; per robot, a new queue or none.
- **Reward:** win or lose by lichen at turn 1,000, against one simultaneous, zero-sum opponent.
- **Time budget:** about 3 s per step (2nd place: "1000 steps of 3 seconds") on CPU-only machines that 4th place found "mostly single-core". The submission size limit is not in my sources.

## 2. What made it hard: plan many steps, on one slow core

Two rules decided this competition.

**Changing a queue costs power, so good agents plan ahead.** A heavy robot digs 20 times; a dig costs 60 power and a queue update 10. Re-sending the dig every turn costs ${20 \times 60 + 20 \times 10 = 1400}$. One queue of 20 digs costs ${20 \times 60 + 10 = 1210}$. The writeup calls this "almost 15% less"; recomputed, it is 190 out of 1,400, or 13.6%.

![Two horizontal bars: re-sending a dig every turn costs 1,400 power, sending a 20-dig queue once costs 1,210, a saving of 190 power or 13.6%](/imgs/blogs/kaggle-lux-ai-season-2-solutions-3.webp)

An agent that decides one step at a time pays this tax on every unit, every turn; avoiding it needs a credible multi-step plan per robot.

**You get about 3 seconds on a weak CPU to do it.** A rules bot's per-step logic is cheap, so it can spend those seconds simulating. A neural network pays a forward pass per predicted step. Tigga (2nd) had self-play games running over 20 minutes; flg (4th) says performance "was the main consideration on every decision."

The economy also fooled people. Each lichen tile makes 1 power per turn; watering costs `ceil(tiles/10)` water, and SiestaGuru estimates at least 12 power per water, so a watered turn nets about ${1 - 0.1 \times 12 = -0.2}$ per tile while a skipped turn earns 1. Alternating gives $(-0.2 + 1)/2 = 0.4$ per tile per turn, a money machine on paper. "The main catch was, that it didn't actually really work": once rubble clearing and travel were paid, his logs showed little ice profit.

## 3. The scorecard

Ratings are the final leaderboard via Kaggle's API; families come from each team's own writeup. **All ten of the top ten published one**, two of them (5th and 9th) as forum posts rather than attached writeups.

| Rank | Team | Rating | Family | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | ry_andy_ | 2407.2 | Rules | Unit roles with goal state machines, priority locking, ~2.9 s forward simulation, hidden "ice conflict" placement | [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/ry-andy-1st-place-solution), [code](https://github.com/ryandy/Lux-S2-public) |
| 2 | Tigga | 2384.2 | Rules | Stateful TypeScript bot: roles, safety check, collision resolver, chain economy with couriers, bid 41 | [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/tigga-yet-another-logic-bot) |
| 3 | SiestaGuru | 2382.6 | Rules | C++ logic with ~1,500 parameters tuned by randomising them in self-play and following correlations | [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/siestaguru-final-notes-and-parameter-tweaking) |
| 4 | flg | 2342.5 | RL self-play | Seven actor heads, architecture picked by imitation, V-trace self-play, tiny net to fill the queue | [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/flg-flg-s-approach-deep-reinforcement-learning-wit) |
| 5 | Harm Buisman | 2272.6 | Rules | Kore-style route planner with near-exact power accounting, bid scaled by the placement gap | [forum writeup](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/409394), [code](https://github.com/harmbuisman/lux_ai_season2_5th) |
| 6 | Philipp Kostuch | 2180.3 | Rules | Conga-only economy, solar parking, flight-log tile reservations, fixed bid 30 | [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/philipp-kostuch-some-notes-on-a-pure-logic-approac) |
| 7 | skyramp | 2115.4 | Imitation | Bidding cloned from ry_andy_, everything else cloned from flg | [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/skyramp-7th-place-il-based-solution), [code](https://github.com/skyramp/luxai_season2) |
| 8 | loh-maa | 2072.2 | Rules | "Rather ordinary rule-based agent", plus a path-finding study | [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/loh-maa-8th-place-solution), [code](https://github.com/loh-maa/luxai-s2-submission) |
| 9 | MhalTeddy | 1932.5 | Rules | Dijkstra trimmed to a box, time-aware collision avoidance, a Stay action | [forum writeup](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/408001) |
| 10 | Deimos | 1930.1 | RL self-play | RLlib PPO, JAX env, autoregressive actions, queue ignored, three-phase rewards | [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/deimos-10th-place-deimos-s-rl-approach), [code](https://github.com/RoboEden/lux2-deimos) |

**19 writeups found, all covered:** 18 for the main event (the ten above plus eight further down the table, section 7) and one for NeurIPS Stage 2. The 2022 Beta has none.

The podium is a photo finish (23.0 and 1.6 points apart); the family split is not: seven of the top ten hand-written, two deep RL agents (4th and 10th), one imitation agent (7th).

Two shorter events bracket the main one. **Lux AI 2022 Beta** (October to December 2022, 44 teams) ran an earlier rule set: loh-maa 1st, Harm Buisman 4th, ry_andy_ 6th, no writeups.

**NeurIPS Stage 2** (September to November 2023, 64 teams) moved to a 64x64 map, and the organisers pushed large-scale RL through Jux, a JAX version of the environment. Prizes were swag, possible co-authorship on a benchmark paper and GCP credits.

| Rank | Team | Rating | Source |
| --- | --- | --- | --- |
| 1 | ry_andy_ | 3442.3 | no writeup; [C++ code](https://github.com/ryandy/Lux-S2-neurips-public) linked from his main-event writeup |
| 2 | SiestaGuru | 3256.3 | no writeup |
| 3 | Bart von Meijenfeldt | 1883.7 | no writeup |
| 4 | aDg4b | not recorded | no writeup |

From 2nd to 3rd is 1,372.6 points against 186.0 from 1st to 2nd: the two rules veterans were in a league of their own. No top-three writeup exists; the [NeurIPS 2023 "Presentation from Top Competitors" page](https://neurips.cc/virtual/2023/83972) names no speakers. The one attached writeup, 31st place, appears in section 7.

## 4. The winning solution, explained

ry_andy_'s bot is Python, and its design fits in one sentence: give every unit a job, decide everyone's next action in a fixed order of importance, apply those actions to a copy of the game, and repeat until the clock runs out.

Think of a foreman who pencils in his most important workers first, then imagines tomorrow and repeats until his stopwatch runs out: the imagined days become each worker's to-do list, exactly the action queue Lux S2 rewards.

### Roles and goals

Each unit has a **role**, a long-term but non-permanent job, and a **goal**, one multi-step objective such as "go to this cell and dig until I hold 100 ice". Each role runs its own goal state machine. The writeup names eleven roles (he says "about 10"): antagonizer, attacker, blockade, cow, miner, pillager, protector, recharge, relocate, power_transporter and water_transporter.

Assignment is a short-circuit chain: pillager if enemy lichen is within 20 cells, else antagonizer near an enemy chain or mine, else relocate to assist an ice conflict, else a "cow" grazing rubble on a low-rubble route, and so on. The first match wins. The order of that chain is the strategy.

![A light robot at the centre of a 20-cell ring: enemy lichen 27 cells away is outside the ring, an enemy chain 14 cells away is inside and highlighted, an enemy ice mine 9 cells away is greyed as never checked; beside it the ordered rule list with pillager crossed, antagonizer of a chain ticked, and the later rules greyed](/imgs/blogs/kaggle-lux-ai-season-2-solutions-16.webp)

Read the figure top to bottom on the right: the enemy mine is closer than the enemy chain, yet the robot never considers it, because the chain rule sits higher. The snippet in the writeup carries the real thresholds: `max_dist=20` for pillagers and antagonizers, `max_water=50` for harassing an ice mine, and `min_size=50` for a cow's lowland route. Every step he re-runs four passes: check each unit's role is still valid, check for special transitions, assign roles to units without one, then update every goal. Roles and goals persist between calls, so a unit keeps its job across turns unless a rule revokes it.

Why this works in Lux S2: the game rewards a few dozen distinct jobs (dig, ferry water, harass, block, graze rubble), and the right job for a light robot depends mostly on what is within reach. A distance-gated, ordered list encodes exactly that, and it costs one scan per unit, which matters when the same logic runs inside a 50-step simulation. Changing the strategy means reordering one expression, not retraining anything.

### Priority locking

A light robot on an errand must not take the cell a heavy urgently needs. So actions lock in through a prioritised list of situations: pick up resources from an exploding factory, then moves that win a collision, then heavy protectors' actions, then end-game watering, then factory builds, and on down. Each unit locks one action per simulated step and is skipped by every later situation.

The implementation is a small Python trick worth copying: an `EntityGroup` wraps all units and factories, and any method called on it (`group.do_move_win_collision()`, `group.do_protector_transfer(heavy=True)`, `group.do_factory_build()`) is forwarded to every entity that has not yet locked an action this step. The priority order is literally the order of those calls in the source file.

Uniqueness rules sit on top: one unit per claimed cell (a heavy can displace a light, which forces the light to pick a new role), one attacker per enemy unit, and each ice cell owned by the factory whose heavy reached it first, so a factory's ice income cannot be "stolen" by a friendly neighbour.

Collision safety is deliberately crude. When a high-priority unit wants a cell a low-priority unit occupies, he compares the low-priority unit's power with the power it needs to move anywhere, assuming at least one safe move exists; a symmetric check stops a high-priority unit from taking a lower unit's only remaining safe cell. He calls these checks "a little messy" with "small gaps", and says they "worked most of the time." He never added handling for self-collisions or his own factory explosions inside the simulation.

### Forward simulation

The loop: determine actions for all units and factories, update the state, repeat. About 2.9 seconds of it per call gives "anywhere from 5 to 50+ steps worth of planning, depending on unit count and pathfinding complexity." He simulates nearly everything, including units not yet built, and guesses opponent moves only in limited combat. Opponent lichen is treated as static during the rollout, which he says "was never correct, but never too far off."

![A board window showing one factory and four units tagged miner, antagonizer, water_transporter and protector, each with a fading dotted path of simulated positions t+1 to t+6, above a time bar where about 2.9 s of a 3 s turn is spent simulating 5 to 50+ steps](/imgs/blogs/kaggle-lux-ai-season-2-solutions-4.webp)

The output is a list of future actions per unit: a ready-made action queue, so the power tax from section 2 shrinks on its own. And each simulated step is cheap, role logic plus pathfinding with no network. That is why a Python bot could plan 50 steps where a neural agent planned a handful.

An illustrative toy, not ry_andy_'s code: two units, heavies lock first, a blocked unit tries its other direction or waits, until both arrive, the budget ends or the queue fills.

```python
# Illustrative toy of "roles + priority locking + forward simulation".
# Not ry_andy_'s code: a tiny grid, two units, a simulated time budget.
import time

def step_toward(pos, target):
    (x, y), (tx, ty) = pos, target
    options = []
    if tx != x: options.append((x + (tx > x) - (tx < x), y))
    if ty != y: options.append((x, y + (ty > y) - (ty < y)))
    return options or [pos]

class Unit:
    def __init__(self, name, heavy, pos, target):
        self.name, self.heavy, self.pos, self.target = name, heavy, pos, target

def plan_one_step(units):
    claimed, moves = set(), {}
    for u in sorted(units, key=lambda u: not u.heavy):   # heavies lock first
        free = [c for c in step_toward(u.pos, u.target) if c not in claimed]
        cell = free[0] if free else u.pos                  # blocked -> wait
        claimed.add(cell)
        moves[u.name] = cell
    return moves

def forward_simulate(units, budget_s=0.002, queue_len=20):
    plan, t0 = [], time.perf_counter()
    while time.perf_counter() - t0 < budget_s and len(plan) < queue_len:
        moves = plan_one_step(units)
        for u in units:               # update the simulated state, repeat
            u.pos = moves[u.name]
        plan.append(moves)
        if all(u.pos == u.target for u in units):
            break
    return plan

units = [Unit("light_miner", False, (0, 0), (3, 1)),
         Unit("heavy_protector", True, (2, 0), (1, 0))]
for k, moves in enumerate(forward_simulate(units), 1):
    print(f"t+{k}: {moves}")
```

```console
t+1: {'heavy_protector': (1, 0), 'light_miner': (0, 1)}
t+2: {'heavy_protector': (1, 0), 'light_miner': (1, 1)}
t+3: {'heavy_protector': (1, 0), 'light_miner': (2, 1)}
t+4: {'heavy_protector': (1, 0), 'light_miner': (3, 1)}
```

At t+1 both wanted cell (1, 0); the heavy locked first, so the light went around. One call produced four steps of plan, and those steps are the queue.

### Placement and economy

Placement is "adjacent to ice, close to ore, close to no-/low-rubble territory." The open question he went back and forth on was ore against flatland. Flat ground matters early because his light robots can harass the opponent's lights cheaply instead of digging, but a factory with no ore ends up "completely outnumbered by mid-game." His answer was a dynamic ore bonus: measure ore scarcity, compare his factories' ore access with the opponent's, and raise the weight of ore proximity when he is behind. A third term scores ice security, whether a site can easily be denied ice, which is the defensive mirror of the gambit below.

The economy follows one rule: grow lichen until power income exceeds estimated power usage, then build units, then go back to ice and lichen until income can carry more units. He kept a minimum number of lights per factory and built heavies beyond that, and erred toward under-building "so that I always had plenty of power to hand out." He admits he "never knew for sure" when to build a light versus save for a heavy. The decision that shaped the whole design came before the season: the post-Beta rule change that made lichen produce power, after which he "threw out most of my strategic code" from the Beta and bet on early lichen.

### The signature trick: ice conflicts

In the second monthly Sprint, ry_andy_ noticed matchups ending with two factories fighting over the same ice and turned it into a strategy: a huge bonus for a final factory placed within about 4 cells of all the ice around an opponent's factory, light water transporters to outlast it, and pairs of light "blockade" units in the way of the opponent's water carriers. A factory starved of water dies; he counts these as "factory kills".

![Two panels: on the left an orange factory placed within about 4 cells of all three ice cells near a blue factory, with orange blockade lights stopping a blue water transporter, so the blue factory runs dry; on the right, blue heavy robots carry ice from a farther deposit along a route, so the gambit yields few factory kills](/imgs/blogs/kaggle-lux-ai-season-2-solutions-5.webp)

The trick won Sprint 2 and "temporarily broke Kaggle's matchmaking algorithm," sending his rating past 36,000 until it was fixed. Then he switched ice conflicts **off** in production and saved them "for a rainy day (i.e. the last day)." In his words they were "the only thing that kept me competitive" with Siesta's and Tigga's chain economies.

Against flg's RL agent the gambit "did not work at all": flg's heavies moved ice flexibly, and the odd placements became a liability. "This weak matchup really hurt my final score."

The rest is plain: factories next to ice, lichen early until power income beats usage, then units. He used resource **chains** only beside the factory and concedes that "Tigga and Siesta proved me wrong in the end. Their economic system based on chains is definitely superior."

### Why it beat Tigga, and what the writeup does not report

The final gap to Tigga was 23.0 rating points (2407.2 against 2384.2), and to SiestaGuru 24.6. No writeup reports an ablation or a with/without rating for any component, so the causal story has to come from the authors' own words. ry_andy_ gives it plainly: against the chain economies of the two runners-up, ice-conflict spawning was "the only thing that kept me competitive." Read with the timeline, the edge was not a better economy (he says theirs was superior) but a weapon the field had not adapted to, because it had been switched off since Sprint 2 and returned on the last day. Harm Buisman's account adds the earlier half: after Sprint 1 he copied ry_andy_'s "lichen for power" economy and aggression with heavies on the primary ice spot. The winner set the meta once early, then held a counter to the meta back until the end.

**What failed.** His Beta chain code was "error-prone", so he dropped chains; his collision checks had gaps; his worst matchup, flg, cost him rating he could not recover. **Budget.** Python, about 2.9 of the 3 seconds per step spent on simulation, over "3+ months" of tinkering. He reports no hardware or local-evaluation numbers. His C++ "NeurIPS Edition" of the bot went on to win Stage 2 (the writeup does not say how much changed).

**Assessment.** Roughly, the result decomposes into a sound skeleton (roles, priority locking, simulation into the queue), which put him in a three-way photo finish, and the hidden gambit, which broke the tie. The skeleton transfers well to any multi-unit planning problem with a per-step budget: it is cheap, debuggable, and its "plan" doubles as the commitment the game charges for. The gambit is pure competition craft. It depended on opponents not having seen it, it backfired against an agent that moved ice flexibly, and it would not survive a ladder where everyone had studied the replays. Compared with Tigga's alternative, a richer economy without full forward projection, ry_andy_ bought foresight and surprise and paid in economy. That trade won by 23 points here; it is not a general law.

## 5. Runners-up and the best contrasting approach

### 2nd: Tigga, a stateful logic bot

Tigga [wrote his bot in TypeScript](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/tigga-yet-another-logic-bot): "a stateful rules based bot with no full forward projection, though with some internal forward projection." That sentence is the cleanest contrast with the winner. ry_andy_ simulated the whole board for 2.9 seconds; Tigga projected forward only inside individual decisions and spent his effort on the economy instead.

Tigga's robots are spawned into roles, and a new queue is submitted only if it changed, which keeps fees down. Commands were rich enough to fill a queue on their own ("go here, dig that rubble, go back to factory, pickup power, go here dig that other rubble"), which is how a bot without a board simulator still avoided most of the re-planning tax. Every robot first runs shared urgent logic: cut enemy lichen, reconnect his own, power a threatened heavy, fight neighbours. An expensive `checkSafetyForAction` asks whether any enemy could kill this robot before it gets home, and an unsafe robot drops its plan. An end-of-step resolver handles collisions, repathing and swaps.

![A small grid: a blue light robot three cells from its factory, a red enemy heavy whose shaded reach zone covers part of the path home, and a crossed-out move toward far ice, labelled unsafe, drop plan, go home](/imgs/blogs/kaggle-lux-ai-season-2-solutions-7.webp)

Look at the shaded zone: the far ice is worth less than the robot, so the plan dies before the robot does.

**The chain economy.** Most of his mining ran through chains, robots standing in a line that pass cargo to the factory so the digger never walks home. He capped a resource's range at 4 tiles from any factory tile, because with longer ranges he "too often" had a chain stall; he notes others set it further. Placement was built around that: ice within one tile "heavily prioritized", ice beyond two "heavily penalized", rubble and map edges penalised, and a big **aggression** bonus for a factory closer to a resource than the opponent's only source of it, ice weighted above ore. When no good mixed site existed he placed an ice-only factory and paired it with an ore-only one, then ran water and metal **couriers** between them. He had not seen anyone else run metal couriers, and says he is "not 100% sure" they beat simply moving the robot.

![Left: a factory site scored by rings, ice within 1 tile as a big bonus, ice beyond 2 as a big penalty, a dashed 4-tile chain range, and an aggression bonus for being closer than the opponent to its only ice; right: an ice-only and an ore-only factory exchanging water and metal by courier](/imgs/blogs/kaggle-lux-ai-season-2-solutions-17.webp)

**Bidding.** Bids came from simulating the best placements and scoring them; he rarely bid -1, since placing second was "very rarely judged to be an advantage." He felt the whole field bid too low but would not raise his own and start an arms race, so only his final agents bid 41, "chosen because other agents were using 40 as their limit."

**Testing and budget.** Most of his work was self-play, partly to keep tricks hidden. As his per-step runtime grew, some self-play games took over 20 minutes and he needed "10+ hours on an 8 core machine to get any sort of reasonable data"; next time, at 1,000 steps of 3 seconds, he would drop to C++. Season 1, at 360 steps, had been "much more managable."

**What he says did not work.** Movement in crowds became "first come first serve" with many cancelled queues; role transitions were under-built (he over-provisioned rubble clearers, turned them into fighters, then lacked clearers); robots were "a bit twitchy"; and late heavy lichen blitzes cost him games "despite being 4x lichen up at step 900."

**Assessment.** Tigga's economy is the strongest single component in the top three: the winner himself calls it superior. Its payoff comes from removing travel from mining, the same queue-and-power arithmetic as section 2, and the 4-tile cap shows the cost: a chain is only as strong as its weakest light, so he traded placement freedom for chain reliability. The safety check is the transferable idea, a cheap reachability bound evaluated before committing a plan. The missing piece was board-level lookahead: the blitzes he lost to at step 900 are exactly what a forward simulation or a reservation of the end-game sees coming. The 23-point gap to the winner is the size a last-day gambit can close.

### 3rd: SiestaGuru, rules with a learning loop bolted on

SiestaGuru hung about 1,500 parameters on a C++ skeleton, covering target selection, combat micro and move conflicts, then tuned them with statistics. Each self-play game randomised a large share of them (normal for floats, uniform for integers) and logged their values, the result and game statistics. He then nudged each parameter along its slope:

$$\theta_{\text{new}} = \theta_{\text{old}} + |\theta_{\text{old}}| \cdot r \cdot s$$

where $r$ is the Pearson correlation between parameter and reward and $s$ a scaler. He calls it taking "some of the good parts of reinforcement learning"; it is close to a finite-difference evolution strategy run on game logs.

![Left, illustrative: win and loss dots against one randomised parameter with an upward correlation line and an arrow nudging theta along it; right, real values from the writeup: five dead parameters drifting from 1, 2, 3, 4 and -5 to 0.88, 3.81, 3.7, 2.75 and -5.39](/imgs/blogs/kaggle-lux-ai-season-2-solutions-8.webp)

The left panel is the method; the right panel is its cost. An illustrative toy, not his code: one parameter with a true optimum at 3.0, one dead parameter, 12 rounds of 300 noisy games, three scalers.

```python
# Illustrative toy of a "randomise, log, correlate, nudge" tuning loop.
# Not SiestaGuru's code: a 2-parameter fake game with known answers.
import math, random

def win_prob(dig_bias, dead):
    # True optimum dig_bias = 3.0; 'dead' has no effect at all.
    return 1 / (1 + math.exp((dig_bias - 3.0) ** 2 * 0.35 - 0.4))

def pearson(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs); syy = sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else 0.0

def run(SCALER, rounds=12, GAMES=300):
  random.seed(7)
  params = {"dig_bias": 1.0, "dead": 2.0}
  for rnd in range(1, rounds + 1):
    log = []
    for _ in range(GAMES):
        trial = {k: random.gauss(v, 0.25 * abs(v)) for k, v in params.items()}
        won = random.random() < win_prob(**trial)
        log.append((trial, 1.0 if won else 0.0))
    wins = [w for _, w in log]
    for k in params:
        r = pearson([t[k] for t, _ in log], wins)
        params[k] += abs(params[k]) * r * SCALER   # new = old + |old| * r * scaler
  print(f"scaler {SCALER}: after {rounds} rounds of {GAMES} games  "
        f"dig_bias {params['dig_bias']:.2f} (best 3.0)  dead {params['dead']:.2f} (start 2.0)  "
        f"true win prob {win_prob(**params):.2f}")

print(f"true win prob at the start: {win_prob(1.0, 2.0):.2f}, at the optimum: {win_prob(3.0, 2.0):.2f}")
for sc in (0.5, 1.5, 4.0):
    run(sc)
```

```console
true win prob at the start: 0.27, at the optimum: 0.60
scaler 0.5: after 12 rounds of 300 games  dig_bias 2.26 (best 3.0)  dead 2.16 (start 2.0)  true win prob 0.55
scaler 1.5: after 12 rounds of 300 games  dig_bias 2.85 (best 3.0)  dead 2.77 (start 2.0)  true win prob 0.60
scaler 4.0: after 12 rounds of 300 games  dig_bias 0.04 (best 3.0)  dead 3.28 (start 2.0)  true win prob 0.06
```

The toy reproduces his observation that "high scalers and frequent tweaks actually get you to the best value much faster", that dead parameters drift (figure, right), and one he guarded against by hand: too large a scaler wrecks a good parameter.

His side findings matter more than the method. A version-number parameter, with reward normalised per version, let him reuse data across code changes. Some rewards had "insidious side effects": optimise the share of turns spent digging and combat units may start dying on purpose, [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law) inside a rules bot. And strong correlations "almost every time" changed nothing when acted on: with 1,500 randomised parameters, spurious slopes are guaranteed.

**Assessment.** The tuner is the most transferable idea in the top three and the least decisive one. He chose it over simulated annealing because "the amount of games I could run was tiny compared to the amount of parameters I had," with noisy results and code changing underneath, and a per-parameter correlation nudge fits that regime: every game informs every parameter at once. Yet by his own account "manual adjustments using a combination of the Pearson correlation coefficient and my insight into the games generally gave me the most gains," with automatic tweaking only "fairly effective too", and he thinks he "would've honestly done a little better" spending the time on game-specific algorithms, watching games and fixing bugs. So the share of his 2382.6 carried by automatic tuning is modest and unmeasured; the lasting payoff was instrumentation, the logged statistics that exposed weak ice profit (section 2) and reward side effects. Against flg's alternative it searches a space of human opinions, not a policy: far cheaper in games and still debuggable, but unable to find a behaviour that no parameter encodes. Real-world fit is good: any heuristic system with many knobs and a cheap simulator can run this loop overnight.

### 4th: flg, the best deep RL agent

**Spaces.** Seven actor heads: a bid (10 options from 0 to 200), a spawn cell from 48x48, starting water and metal (7 amounts each), and three grid heads where each cell samples independently: factories (4 actions), lights (23) and heavies (23). The observation is 48x48x105: 54 feature planes plus three turns of history at 17 each (${54 + 3 \times 17 = 105}$, which checks).

**Collisions.** Random exploration causes lethal self-collisions, so early agents built few units. flg turned every self-colliding move into a no-op, which "increased (early) learning speed a lot."

**Architecture by imitation.** About 2,000 top-agent matches from Meta Kaggle (about 300 GB of HDF5) were used only to pick a network by per-unit action accuracy. The winner, "DoubleCone", does much of its compute at 12x12 instead of 48x48, with a skip connection around that block: a whole-board receptive field, cheap on CPU. A 24-block ResNet like Season 1's winner could barely predict one step in the budget.

**RL.** [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) and V-trace did similarly on small maps; he kept V-trace, with [TD(λ)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) for the value ($\lambda = 0.95$, $\gamma = 0.9995$) and a KL term to a teacher kept about 30M steps behind. About 65M steps of heavily shaped, selfish gathering rewards came first, the usual answer to the [credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) over 1,000 turns. Then zero-sum rewards: result, relative lichen, factories, units. Bids and placements occur on about 1% of steps, so a batch of about 500 held 0 to 2; a dedicated spawn actor played about ten matches from the start every 16 updates to upsample them.

**The wall.** A larger DoubleCone(6, 8, 6) was cancelled after about 100M steps, for deployment, not learning: attempts to package onnxruntime with OpenVINO failed on Kaggle, though it "doubled/tripled performance" in his tests elsewhere.

![A row of 20 action-queue slots: slots 1 to 3 from the DoubleCone(4,6,4) net, slots 4 to about 7 from a tiny DoubleCone(2,6,2) with 64 channels, the rest filled by pattern matching; usually 6 to 8 predictions with an effective queue of 5 to 6](/imgs/blogs/kaggle-lux-ai-season-2-solutions-6.webp)

So he built a three-stage queue filler. The main net predicts up to 3 steps; a tiny DoubleCone(2, 6, 2) with 64 channels, trained DAgger-style from the main net, fills until time runs out; pattern matching pads to 20. That reached 6 to 8 predictions and an effective queue of 5 to 6, just above the 4 to 6 steps below which performance was crippled. In training he charged the queue fee at random with p = 0.2 to mimic a queue of 5.

Side by side: ry_andy_'s planner yields 5 to 50+ steps in 2.9 seconds; flg's yields 6 to 8 with a second network and a pattern matcher. Both understood the queue tax. Only one could afford its own foresight.

**Assessment.** flg's run is the most instructive top-10 entry because its limits are measured, not guessed. The decisive engineering moves were cheap ones: no-op on self-collision (fast early learning), imitation data used only to pick an architecture, a spawn actor that upsampled the 1% of rare decisions, and charging the queue fee at random in training. None of them is Lux-specific, and all transfer to any RL system that must act on fixed hardware. What capped him was deployment: the larger model he wanted and the OpenVINO speed-up he measured elsewhere never reached Kaggle's CPUs, and below 4 to 6 predicted steps "performance was crippling", while more steps "only provided modest advantages." Against the rules bots, he paid a forward pass per step of foresight while they paid a few function calls, and his 4th place at 2342.5 (65 points behind the winner) is roughly the price of that asymmetry. He was also the only top agent the winner's gambit failed against, so as a matchup his policy was already good where rules were brittle.

## 6. The rest of the top ten

### 5th: Harm Buisman, a route planner ported from Kore

Harm Buisman [ported his Kore 2022 approach](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/409394): plan routes with "almost perfect knowledge" of power use and mining profit, built on a copy of the board mechanics. Rubble made that accounting "a considerable endeavor", because every step's cost depends on the rubble under it.

**Placement and bid.** Spawn spots are ranked on ice and ore nearby, extra points for touching ice or ore, rubble nearby, a rubble-free lake for lichen, and nearby factories. The bid rises with the gap between his best and second-best spot, and with any imbalance in how many spots on the map touch both ore and ice. This is the only top-10 bid that is explicitly a price on placement scarcity: bid more when going second would cost more.

**Main game.** Each turn he projects every bot's future position, cancels his own plans that would collide, and replans idle bots in a fixed priority: low-water factories, then charging heavies that are digging, adjacent attacks, defense, attack, mining, sentry posts. It "worked well with a reasonable amount of bots" and broke down on crowded maps, "particularly as I did not want to replan heavies."

![A triangle of three agents with beats arrows: Harm Buisman beats ry_andy_, ry_andy_ beats Deimos, Deimos beats Harm Buisman, with his quote underneath](/imgs/blogs/kaggle-lux-ai-season-2-solutions-9.webp)

His most useful line is about the ladder: "My agent beat ryandy, ryandy beat deimos, deimos beat me." A rating averages over cycles like this, which is how ry_andy_'s weak matchup against flg cost him points but not the title. His season was a sequence of meta moves: a light-swarm bot won Sprint 1, he copied ry_andy_'s lichen-for-power direction "in hiding", and late on made "the risky step to invest heavy in solar" after Kostuch's solar manifesto, which he did not polish in time. His regrets: "I did not have conga lines, which was a great miss", too much weight on touching ore and ice over rubble-free ground, and code so slow "I could hardly run experiments between versions" ([code](https://github.com/harmbuisman/lux_ai_season2_5th)).

**Assessment.** Exact power accounting is the right instinct in a game whose binding constraint is power, and it earned him the gold medal he entered for. Its cost is the one he names: a planner precise enough to model rubble per step is too slow to iterate on, and with a volatile ladder he "could hardly" tell improvements from noise. Against Tigga's and SiestaGuru's chains, a per-bot route planner optimises each trip while they removed trips altogether. The transferable lesson is about tooling, not planning: an agent you cannot evaluate quickly stops improving, whatever its model of the world.

### 6th: Philipp Kostuch, congas and solar parking

Kostuch's [pure logic bot](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/philipp-kostuch-some-notes-on-a-pure-logic-approac) bid a flat 30, reasoning that it is under 900 power of value, so "even at only 2 factories this bid sets me back by <10 turns", "an immaterial cost relative to the benefits of better placement chances." All production runs through **congas**: chains of robots that stand still and hand cargo along, so the digger never stops to travel.

![A grid with ice on the left and a factory four cells to the right: a heavy digs on the ice while a line of light robots passes ice hand to hand into the factory and power flows back the other way](/imgs/blogs/kaggle-lux-ai-season-2-solutions-10.webp)

**Placement** is two-stage. A primary score rates a site's own resources, and only sites tied at the maximum go forward; when good sites run out, a friendly factory with spare ice can become an "ice donor", which makes an ore-only site next to it attractive. A secondary score then picks the winner: the number of ore sources within radius 20 for later mines, plus "a hefty bonus" for a factory that sits between a resource and the closest opponent.

**Coordination.** Pathfinding is NetworkX with edge costs edited to forbid opponent factories and his own solar-panel parking spots. A "flight-log" reserves tiles over all future turns: every order must be consistent with it, and committing an order writes its tiles in. Combat orders block other orders until they finish. Water and metal move between factories by "emergency calls" answered with trucks.

**The script.** Factories follow pre-set phases rather than reacting freely.

![A timeline of 1,000 turns with lanes: ore mining stops at 650, the water safety stock rises to 500 by turn 700 and ice mining then stops, the attack force peaks at 850, four attackers start delichening at 870, and self-defense switches off 30 turns before the end](/imgs/blogs/kaggle-lux-ai-season-2-solutions-21.webp)

Ore stops at 650 because its payback is about 250 turns and he wants maximum power at 850, when the main attack starts; the water safety stock reaches 500 per factory by 700, leaving 200 spare for final lichen, after which ice mining shuts down. Attackers stage in the ring he calls "tier 4" around the target, and at turn 870 four of them start delichening, the rest waiting until fewer than four are active.

He calls conga-only mining "a grave design flaw" and admits that a self-defense bug made robots "die like flies", although by his reading of the rules a robot that always steps away from a stronger neighbour should be "nearly immortal."

**Assessment.** Kostuch's bot is the clearest case of a plan beating reaction: a fixed calendar of when to stop ore, stock water and strike turns the 1,000-turn horizon into a few dated decisions, and he reached 6th with known bugs in combat. The cost is rigidity: congas with "2 exposed Heavies" break easily and a scripted factory cannot improvise when they do. Compared with ry_andy_'s simulation, the flight-log is the same reservation idea at a fraction of the compute. In real systems this is a capacity plan with safety stocks, and it transfers directly.

### 7th: skyramp, imitation of two different teachers

The [whole writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/skyramp-7th-place-il-based-solution) is three sentences: "Bidding model trained on ry_andy_ episodes. Factory placement and unit/factory actions trained on flg's episodes." Everything else here comes from reading the [submitted code](https://github.com/skyramp/luxai_season2), not from the writeup.

The submission loads **three separate networks**: a bid policy (0.9 MB file), a placement policy (1.7 MB) and a game policy (15.7 MB). The bid head chooses among only three bids, 0, 10 and 20. The game policy is a convolutional net over the 48x48 board: a 16-block residual trunk at 64 channels feeds a per-cell unit head with 10 actions per robot class (five moves, dig, transfer cargo, transfer power, pick up power, recharge), and a separate 12-block, 16-channel trunk feeds the factory head (no-op, build heavy, build light, water). Labels are the teacher's next action per robot, taken from a newly sent queue or from the head of the existing one.

![Three replay stacks (ry_andy_ episodes, flg episodes, about 3,000 Deimos wins from 5 agents) feeding two students: skyramp, bidding from ry_andy_ and everything else from flg, and Ern and Jack Min Ong, a ResNet scoring 10 actions per cell](/imgs/blogs/kaggle-lux-ai-season-2-solutions-11.webp)

The interesting part is how a one-step imitator handles the queue tax. The agent rolls the real environment forward 5 steps: it predicts its own actions and, once, the opponent's; then on each simulated state it predicts again while the opponent is treated as idle, with the queue fee set to zero inside the simulation. The predictions are appended into a queue, and if the first action matches the robot's current queue head, nothing is sent at all.

![Six frames t to t+5 of a heavy moving right twice, up once and digging three times, with the enemy predicted once then assumed idle, and the six actions filling a queue that is not submitted if its head is unchanged](/imgs/blogs/kaggle-lux-ai-season-2-solutions-20.webp)

Torch is pinned to one thread, a reminder of the CPU-only machines. Data volume, training time and validation accuracy are not stated anywhere.

**Assessment.** skyramp copied each teacher where it was strongest: ry_andy_'s bids, flg's play. The 5-step simulated lookahead is the same trick as ry_andy_'s forward simulation with a network in the loop, and it is how a one-step imitator could live with the queue tax. Its ceiling is the teacher's: 7th at 2115.4 sits about 227 points below flg at 2342.5, the teacher it copied most. The recipe transfers well when strong demonstrations exist and RL compute does not; it can never surprise its teachers.

### 8th: loh-maa, ordinary rules and a path-finding study

loh-maa, the Beta winner, calls his [8th-place agent](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/loh-maa-8th-place-solution) "a rather ordinary rule-based agent with some extra quirks, none of which are particularly unique." The writeup stops there; the [code](https://github.com/loh-maa/luxai-s2-submission) shows two quirks worth knowing.

**A weight genome.** Placement and mission choice read their weights from a "genome": ten placement weights (ice adjacency, ore, factory separation, board middleness, arable exposure and others), nine mission weights (home, ice, ore, grazing, sabotage at 2.0, hunt, recharge, guard, transfer) and flags such as ramming. The code holds the defaults; how the shipped values were chosen is not described.

**An attack clock.** For the end game, a strategic matrix splits each factory's attack force across enemy factories, solved with SciPy's dual annealing to match each target's lichen "prize" weighted by distance. Then each attacker is timed to depart at ${1000 - P/c - L}$, where $P$ is the power it will hold at the target, $c$ its average sabotage cost per turn and $L$ the path length, so that its power runs out on the last turn.

![Power against turn for one attacker: it waits and charges at 1,600 until turn 900, travels 25 steps down to 1,500, then sabotages at about 20 per turn so its power reaches zero exactly at turn 1000](/imgs/blogs/kaggle-lux-ai-season-2-solutions-19.webp)

His more useful post is a [comparison of four path-finding heuristics](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/407596) over about 55,000 destinations from 50 episodes, run after the deadline against a passive opponent: ignore other robots (none), treat their next positions as obstacles (long), avoid only robots within about 5 tiles (short), or penalise tiles by a moving average of occupancy (prob). Each new robot was assigned a mode at random, a clean randomised experiment.

![Bars of destinations reached by light robots: ignoring other robots reaches 37.0 percent, the three avoidance modes 54 to 57 percent, with ignoring still cheapest in power per destination](/imgs/blogs/kaggle-lux-ai-season-2-solutions-12.webp)

![Two scatter panels, light and heavy robots, of destinations reached against power per reached destination for the four modes: none sits bottom-left in both, cheapest and least reliable, and takes 49.7 steps per destination for lights against 15.3 for long](/imgs/blogs/kaggle-lux-ai-season-2-solutions-18.webp)

For lights, "none" reached 37.0% of destinations against 57.1% for "long", yet cost 11.28 power per reached destination against 13.56, and took 49.71 steps per reached destination against 15.33. Heavies show the same shape at a smaller spread: 57.4% against 79.2% for "prob", 122.21 power against 131.17. The "short" mode made the most queue updates (2.14 per light path) and paid the largest share of power in fees after "none".

**Assessment.** The path study is the most rigorous piece of evaluation in the top ten and the least used: it arrived after the deadline. Its finding generalises: avoidance buys speed and reliability with power, so the right heuristic depends on whether the mission is urgent, which argues for choosing the mode per role rather than per bot. The attack clock is a neat closed-form plan that turns a robot's battery into a departure time. Neither carried 8th place on its own; an "ordinary" rules agent with tuned weights did.

### 9th: MhalTeddy, a trimmed Dijkstra with a clock

MhalTeddy [tried RL first](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/408001): "it couldn't learn anything, so I ended up improving only the rule-based approach." His agent leans on cost estimates everywhere (return home, mine, or defend), so every estimate runs a modified Dijkstra with three changes.

1. **Trimming.** It searches only the start-to-goal box plus a one-cell margin, which allows short detours around rubble or friends but no wide arcs. He says a 10x10 box cuts the work to about 3%; recomputed with four edges per cell, $(E + V)\log V$ is about 2,300 for 100 cells against about 89,000 for the full 2,304, or 2.6%, which agrees.
2. **Stay.** The path may **stay** one turn. A heavy penalty on risky cells sounds equivalent, but it produced wider detours that were riskier overall.
3. **Time.** The search tracks elapsed turns: friendly positions are stored up to 30 turns ahead, enemies predicted only one turn ahead, since their queues can change every turn.

![A 10 by 10 grid with the start-goal box plus a one-cell margin shaded, a rubble detour, a friend's reserved cells at t+1 to t+3, an enemy's next-turn cell, and a Stay one turn marker on the path](/imgs/blogs/kaggle-lux-ai-season-2-solutions-13.webp)

The speed paid off in iteration: a self-play match in Python took "only 1-3 minutes", against Tigga's 20-minute games.

**Assessment.** That reservation table is the same idea as ry_andy_'s claimed cells and Kostuch's flight-log; in the thread, Deimos's QIMAI LI pointed him to its textbook name, space-time A*. The trimming is a deliberate approximation that trades rare long detours for 30 to 40 times cheaper searches, and the asymmetric horizon (30 turns for friends, 1 for enemies) is honest about what is knowable. All three ideas transfer to any grid planner under a time budget. What they do not provide is strategy, and at 1932.5 the 139.7 points to 8th have to come from somewhere other than paths.

### 10th: Deimos, RL that ignored the queue

Team Deimos [trained RLlib PPO in self-play](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/deimos-10th-place-deimos-s-rl-approach) on their own JAX rewrite of the environment, with a backbone after the [Season 1 champion paper](https://arxiv.org/abs/2301.01609): a 32-value global vector broadcast to every cell, a 48x48x30 map and a 48x48x20x6 queue tensor, merged by an 8-layer, 64-wide ResNet. Their key choice was the opposite of flg's: "we completely ignore the action queue, and turn it into a real-time control problem," one action per robot per turn, with the repeat flag allowed to save power.

![One robot action sampled as a chain type, direction, resource, quantity from a Beta distribution, repeat, n, with an illustrative transfer of ice, above a three-phase reward curriculum](/imgs/blogs/kaggle-lux-ai-season-2-solutions-14.webp)

Each action is a chain of conditionals, type then direction then resource then quantity then repeat then n, with quantity in [0, 1] drawn from a [Beta distribution](https://proceedings.mlr.press/v70/chou17a.html) rather than a truncated Gaussian. Pure self-play explored too little, so episodes start from random states of downloaded Kaggle replays.

Rewards ran in three phases. Phase 1 is dense shaping with scripted factory spawning: +0.04 per light and +0.4 per heavy (the 10:1 ratio matches their metal prices of 10 and 100 in the game config), small increments for ice, ore, water, metal, power and lichen, -0.5 per lost factory, +0.01 per surviving turn, and every reward cancelled on a loss. Phase 2 keeps the shaping but lets the network spawn, which took "a few hours". Phase 3 is sparse and zero-sum: 0.001 per lichen gained relative to the opponent plus survival. The rating "was stuck around 1900 in the last two month", and they never found why: "if you did wrong in one component, you just get a bad ELO score silently."

**Assessment.** Deimos shows the other side of flg's trade. Ignoring the queue made the action space tractable but paid the re-planning fee on every unit, every turn, which section 2 prices at 13.6% for a digging heavy; flg's 4-to-6-step threshold suggests that alone could explain much of the 412-point gap between them. The replay-start trick and the Beta head are sound and reusable. Their candid conclusion, that a silent bug in any of many components shows up only as a flat rating, is the most transferable lesson of any RL entry here: build per-component tests before scaling self-play.

### The technique matrix

![Technique matrix of the top ten teams against seven techniques, with filled, empty and question-mark cells and a count per row: hand-written rules 7, future cells simulated or reserved 4, resource chains 3, statistical tuning 1, deep RL 2, imitation 2, bid strategy described 5](/imgs/blogs/kaggle-lux-ai-season-2-solutions-15.webp)

Hand-written rules fill seven of ten columns, and four teams simulate or reserve future cells, the lookahead a CPU can afford. Deep RL appears twice, imitation twice (once only for flg's architecture search). Row by row:

- **Hand-written rules (7).** Roles, priorities and thresholds written by hand. They worked here because one rules step costs microseconds, so the whole 3-second budget can go to lookahead, and because a human can encode a strategic idea (ice denial, a factory calendar) the day it occurs to them. Assessment: the dominant method of this game, but each author names crowded-map movement as their weak spot, and none can adapt to a new meta without a rewrite.
- **Future cells simulated or reserved (4).** ry_andy_'s forward simulation, Kostuch's flight-log, MhalTeddy's 30-turn reservations, Harm Buisman's projected positions. It works because the queue fee rewards commitment and collisions kill units, so knowing who will be where is worth more than a smarter single move. Assessment: the cheapest high-value idea in the post, and the one that transfers best (space-time A* in robotics and warehouses is the same thing); its cost is the bookkeeping when plans break.
- **Resource chains (3).** Tigga's chains, SiestaGuru's chains, Kostuch's congas. They remove travel from mining, which is where the power went. Assessment: the strongest economic idea of the season by the winner's own admission, fragile to one harassing light and to placement rigidity, as Kostuch's "grave design flaw" shows.
- **Statistical tuning (1).** SiestaGuru's randomise-and-correlate loop. Works when games are few and parameters many; assessment above: modest, unmeasured gain, excellent instrumentation.
- **Deep RL (2).** flg and Deimos. It learned what rules authors had to write, including flexible ice movement that beat the winner's gambit, but paid a forward pass per step of foresight on a CPU. Assessment: competitive (4th) when every engineering choice served inference speed; stuck (10th) when the queue was ignored.
- **Imitation (2).** skyramp's three cloned policies, and flg's use of replays only to choose a network. Cheap, stable, capped by the teacher. flg's use is the more original one and the more transferable: imitation data as an architecture benchmark.
- **Bid strategy described (5).** Among them Tigga's 41, Kostuch's flat 30, Harm Buisman's gap-scaled bid and flg's learned bid. The bid buys first placement, and placement decided ice access, which decided everything. Assessment: Tigga's "everyone bids too low" and Kostuch's "under 900 power, under 10 turns" arithmetic both say the same thing: price the bid in power and turns, then it is easy to see it is cheap.

## 7. Every other writeup

Eight more main-event writeups, by approach.

**Rules and planners.** Bart von Meijenfeldt (15th) ranks [11 goal types by value per step](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/bart-von-meijenfeldt-15th-place-a-goal-based-logic) and plans them with A* plus a reservation table, after exact conflict-based search blew the time limit ([code](https://github.com/BartvonMeijenfeldt/LuxAISeason2Bot)). QuData (58th) built a [strategy library](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/qudata-solution-from-qudata) of placement, factory and robot strategies ([code](https://github.com/BooCreator/Lux-AI-Season-2-Strategy-Library)), pathfinding in a window of at least 5x5. MA (59th) [bid 0 and let lights wander](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/409202) 10% of the time; removing enemy lichen in the last 250 turns took him from about 80th to about 60th. Andrii Yerko (76th) [forked a public rule-based kernel](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/bloom-the-yeast-76th-place-another-fork-of-buildin), and a rubble-radius limit accidentally sent idle lights to raid enemy lichen ([code](https://github.com/andrii0yerko/lux-ai-s2-2023)). Yosuke Toda (78th) [skipped queues and ore](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/404916); his last three scores with and without ore moved by only 16 points.

**Imitation.** Ern and Jack Min Ong (31st) [cloned Deimos's RL agents](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/404842) from about 3,000 won episodes, a ResNet scoring 10 actions per cell that covered about 95% of Deimos's actions.

**Deep RL.** Scott Goodfriend (295th) ran [Gridnet-style PPO](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/scott-goodfriend-rl-ppo-self-play-solution-digs-an), a U-net of about 3.8M parameters with action masking, 20M steps of self-play; it learned to dig, transfer water and survive the full game, and the same commit retrained did much worse. whoami's team (443rd) tried [centralized PPO with an SE-ResNet](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/404809) and kept losing progress to KL spikes ([code](https://github.com/roger-creus/centralized-control-lux)); flg replied that their 1.6e-3 learning rate was likely too high, his being around 1e-5 to 1e-6.

## 8. What did not work

- **Chains, for the winner.** ry_andy_ found his Beta chain code "error-prone": "it seemed too easy to disturb a whole chain of activity with only a single light robot," so he dropped it. Tigga's and SiestaGuru's chain economies then beat his economy, and Harm Buisman named missing congas his "great miss". Why it failed for him and not for them: a chain is a reliability problem, and the runners-up invested in safety checks and role recovery around it. Assessment: an implementation failure, not a bad idea; the evidence says chains were worth the engineering.
- **Bigger networks on Kaggle CPUs.** flg's DoubleCone(6, 8, 6) was cancelled after about 100M steps because onnxruntime with OpenVINO, which "doubled/tripled performance" elsewhere, would not run on Kaggle. Why it failed: the binding constraint was predicted steps per second, not model quality, and more steps beyond 4 to 6 gave only "modest advantages." Assessment: a deployment failure that an early timing test on the target machine would have exposed, which is why the lessons below start there.
- **Real-time RL without the queue.** Deimos plateaued near 1900 for two months without finding why. The most likely cost, by section 2's arithmetic, is the re-planning fee paid every turn, but the team could not isolate it. Assessment: the failure is in debuggability as much as in design.
- **RL from scratch at small scale.** MhalTeddy's RL "couldn't learn anything" and whoami's team lost progress to KL spikes at a learning rate flg judged far too high. Assessment: in a 1,000-turn game with a 48x48 action grid, RL needs the scaffolding flg built (collision no-ops, shaped rewards, upsampled rare events) before it learns anything at all.
- **Pure RL at NeurIPS scale, so far.** Jux made 512 to 1,024 parallel environments cheap; Scott Goodfriend's 31st-place Stage 2 entry ran PPO on it with a 16x16, 32x32, then 64x64 curriculum and heavy invalid-action masking ([writeup](https://www.kaggle.com/competitions/lux-ai-season-2-neurips-stage-2/writeups/scott-goodfriend-ppo-using-jux-lux-ai-season-2-neu), [code](https://github.com/sgoodfriend/rl-algo-impls)). The rules veterans still took 1st and 2nd; no writeup says why.

## 9. Lessons, and what to do in the next game like this

1. **Inference latency is a design constraint.** flg chose his network for CPU speed and still had to cancel a bigger one.
2. **Price every cost of acting.** A 13.6% tax on re-planning made multi-step plans mandatory and decided which methods were cheap.
3. **Reserve the future, not just the present.** Claimed cells, flight-logs and 30-turn reservation tables appear in four of the top ten; it is the cheapest lookahead there is.
4. **Hold back a strategic edge until the end,** and expect non-transitive matchups to decide the margins.
5. **Upsample rare but decisive decisions,** as flg's spawn actor did for bids and placements.
6. **Parameterise opinions, then let data tune them,** normalised per version and distrusting convincing correlations.

**If you enter a game like this:** list every cost of acting beside the MDP, time one forward pass on the competition machine before training, and build collision handling first, for rules and RL alike.

Season 2 is the high-water mark of the rules era in this series; in Season 3 deep RL took 1st and 2nd (the upcoming *Lux AI Season 3* post). Background: [RL for game playing, from Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago) and [multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals). [Halite IV](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions) also went to rules after its winner tried RL first.

## References

Final ratings and ranks come from Kaggle's leaderboard API, and every method claim from the team's own writeup, thread or repository linked here.

**Competition**

- [Lux AI Season 2 overview](https://www.kaggle.com/competitions/lux-ai-season-2/overview)
- [Lux AI Season 2 leaderboard](https://www.kaggle.com/competitions/lux-ai-season-2/leaderboard)
- [Game specification](https://www.kaggle.com/competitions/lux-ai-season-2/overview/lux-ai-specifications)
- [NeurIPS Stage 2 overview](https://www.kaggle.com/competitions/lux-ai-season-2-neurips-stage-2/overview)
- [NeurIPS Stage 2 leaderboard](https://www.kaggle.com/competitions/lux-ai-season-2-neurips-stage-2/leaderboard)
- [Lux AI 2022 Beta leaderboard](https://www.kaggle.com/competitions/lux-ai-2022-beta/leaderboard)
- [NeurIPS 2023 presentation page](https://neurips.cc/virtual/2023/83972)
- [loh-maa's path-finding study](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/407596)

**Top-team writeups**

| Rank | Team | Writeup |
| --- | --- | --- |
| 1st | ry_andy_ | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/ry-andy-1st-place-solution) · [code](https://github.com/ryandy/Lux-S2-public) |
| 2nd | Tigga | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/tigga-yet-another-logic-bot) |
| 3rd | SiestaGuru | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/siestaguru-final-notes-and-parameter-tweaking) |
| 4th | flg | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/flg-flg-s-approach-deep-reinforcement-learning-wit) |
| 5th | Harm Buisman | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/409394) · [code](https://github.com/harmbuisman/lux_ai_season2_5th) |
| 6th | Philipp Kostuch | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/philipp-kostuch-some-notes-on-a-pure-logic-approac) |
| 7th | skyramp | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/skyramp-7th-place-il-based-solution) · [code](https://github.com/skyramp/luxai_season2) |
| 8th | loh-maa | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/loh-maa-8th-place-solution) · [code](https://github.com/loh-maa/luxai-s2-submission) |
| 9th | MhalTeddy | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/408001) |
| 10th | Deimos | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/deimos-10th-place-deimos-s-rl-approach) · [code](https://github.com/RoboEden/lux2-deimos) |
| 15th | Bart von Meijenfeldt | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/bart-von-meijenfeldt-15th-place-a-goal-based-logic) · [code](https://github.com/BartvonMeijenfeldt/LuxAISeason2Bot) |
| 31st | Ern and Jack Min Ong | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/404842) |
| 58th | QuData | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/qudata-solution-from-qudata) · [code](https://github.com/BooCreator/Lux-AI-Season-2-Strategy-Library) |
| 59th | MA | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/409202) |
| 76th | Andrii Yerko | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/bloom-the-yeast-76th-place-another-fork-of-buildin) · [code](https://github.com/andrii0yerko/lux-ai-s2-2023) |
| 78th | Yosuke Toda | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/404916) |
| 295th | Scott Goodfriend | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/scott-goodfriend-rl-ppo-self-play-solution-digs-an) |
| 443rd | whoami | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/404809) · [code](https://github.com/roger-creus/centralized-control-lux) |
| NeurIPS 31st | Scott Goodfriend | [discussion](https://www.kaggle.com/competitions/lux-ai-season-2-neurips-stage-2/writeups/scott-goodfriend-ppo-using-jux-lux-ai-season-2-neu) · [code](https://github.com/sgoodfriend/rl-algo-impls) |

**Code and earlier work**

- [ry_andy_'s NeurIPS C++ edition](https://github.com/ryandy/Lux-S2-neurips-public)

**Papers**

- [Emergent collective intelligence from massive-agent cooperation and competition (Chen et al., 2023)](https://arxiv.org/abs/2301.01609)
- [Improving stochastic policy gradients in continuous control with the Beta distribution (Chou, Maturana and Scherer, 2017)](https://proceedings.mlr.press/v70/chou17a.html)

**Related posts on this blog**

- [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work)
- [Halite IV solutions](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions)
- [Proximal policy optimization (PPO)](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo)
- [n-step returns and TD(λ)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda)
- [The credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem)
- [Reward hacking and Goodhart's law](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law)
- [RL for game playing, from Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago)
- [Multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals)
