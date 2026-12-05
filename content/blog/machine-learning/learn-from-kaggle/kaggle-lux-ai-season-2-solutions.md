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
readTime: 23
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

From 2nd to 3rd is 1,372.6 points against 186.0 from 1st to 2nd: the two rules veterans were in a league of their own. No top-three writeup exists; the NeurIPS 2023 "Presentation from Top Competitors" page names no speakers. The one attached writeup, 31st place, appears in section 7.

## 4. The winning solution, explained

ry_andy_'s bot is Python, and its design fits in one sentence: give every unit a job, decide everyone's next action in a fixed order of importance, apply those actions to a copy of the game, and repeat until the clock runs out.

Think of a foreman who pencils in his most important workers first, then imagines tomorrow and repeats until his stopwatch runs out: the imagined days become each worker's to-do list, exactly the action queue Lux S2 rewards.

### Roles and goals

Each unit has a **role**, a long-term but non-permanent job, and a **goal**, one multi-step objective such as "go to this cell and dig until I hold 100 ice". Each role runs its own goal state machine. The writeup names eleven roles (he says "about 10"): antagonizer, attacker, blockade, cow, miner, pillager, protector, recharge, relocate, power_transporter and water_transporter.

Assignment is a short-circuit chain: pillager if enemy lichen is within 20 cells, else antagonizer near an enemy chain or mine, else relocate to assist an ice conflict, else a "cow" grazing rubble on a low-rubble route, and so on. The first match wins. The order of that chain is the strategy.

### Priority locking

A light robot on an errand must not take the cell a heavy urgently needs. So actions lock in through a prioritised list of situations: pick up resources from an exploding factory, then moves that win a collision, then heavy protectors' actions, then end-game watering, then factory builds, and on down. Each unit locks one action per simulated step and is skipped by every later situation.

Uniqueness rules sit on top: one unit per claimed cell (a heavy can displace a light), one attacker per enemy, and each ice cell owned by the factory whose heavy reached it first.

### Forward simulation

The loop: determine actions for all units and factories, update the state, repeat. About 2.9 seconds of it per call gives "anywhere from 5 to 50+ steps worth of planning, depending on unit count and pathfinding complexity." He simulates nearly everything, including units not yet built, and guesses opponent moves only in limited combat.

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

### The signature trick: ice conflicts

In the second monthly Sprint, ry_andy_ noticed matchups ending with two factories fighting over the same ice and turned it into a strategy: a huge bonus for a final factory placed within about 4 cells of all the ice around an opponent's factory, light water transporters to outlast it, and pairs of light "blockade" units in the way of the opponent's water carriers. A factory starved of water dies; he counts these as "factory kills".

![Two panels: on the left an orange factory placed within about 4 cells of all three ice cells near a blue factory, with orange blockade lights stopping a blue water transporter, so the blue factory runs dry; on the right, blue heavy robots carry ice from a farther deposit along a route, so the gambit yields few factory kills](/imgs/blogs/kaggle-lux-ai-season-2-solutions-5.webp)

The trick won Sprint 2 and "temporarily broke Kaggle's matchmaking algorithm," sending his rating past 36,000 until it was fixed. Then he switched ice conflicts **off** in production and saved them "for a rainy day (i.e. the last day)." In his words they were "the only thing that kept me competitive" with Siesta's and Tigga's chain economies.

Against flg's RL agent the gambit "did not work at all": flg's heavies moved ice flexibly, and the odd placements became a liability. "This weak matchup really hurt my final score."

The rest is plain: factories next to ice, lichen early until power income beats usage, then units. He used resource **chains** only beside the factory and concedes that "Tigga and Siesta proved me wrong in the end. Their economic system based on chains is definitely superior."

## 5. Runners-up and the best contrasting approach

### 2nd: Tigga, a stateful logic bot

Tigga's robots are spawned into roles, and a new queue is submitted only if it changed, which keeps fees down. Every robot first runs shared urgent logic: cut enemy lichen, reconnect his own, power a threatened heavy, fight neighbours. An expensive `checkSafetyForAction` asks whether any enemy could kill this robot before it gets home, and an unsafe robot drops its plan. An end-of-step resolver handles collisions, repathing and swaps.

![A small grid: a blue light robot three cells from its factory, a red enemy heavy whose shaded reach zone covers part of the path home, and a crossed-out move toward far ice, labelled unsafe, drop plan, go home](/imgs/blogs/kaggle-lux-ai-season-2-solutions-7.webp)

Look at the shaded zone: the far ice is worth less than the robot, so the plan dies before the robot does.

Placement prized aggression: a factory closer to a resource than the opponent's only source of it. Only his final agents bid 41, "chosen because other agents were using 40 as their limit." His own weak spot: late heavy lichen blitzes that cost him games "despite being 4x lichen up at step 900."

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

### 4th: flg, the best deep RL agent

**Spaces.** Seven actor heads: a bid (10 options from 0 to 200), a spawn cell from 48x48, starting water and metal (7 amounts each), and three grid heads where each cell samples independently: factories (4 actions), lights (23) and heavies (23). The observation is 48x48x105: 54 feature planes plus three turns of history at 17 each (${54 + 3 \times 17 = 105}$, which checks).

**Collisions.** Random exploration causes lethal self-collisions, so early agents built few units. flg turned every self-colliding move into a no-op, which "increased (early) learning speed a lot."

**Architecture by imitation.** About 2,000 top-agent matches from Meta Kaggle (about 300 GB of HDF5) were used only to pick a network by per-unit action accuracy. The winner, "DoubleCone", does much of its compute at 12x12 instead of 48x48, with a skip connection around that block: a whole-board receptive field, cheap on CPU. A 24-block ResNet like Season 1's winner could barely predict one step in the budget.

**RL.** [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) and V-trace did similarly on small maps; he kept V-trace, with [TD(λ)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) for the value ($\lambda = 0.95$, $\gamma = 0.9995$) and a KL term to a teacher kept about 30M steps behind. About 65M steps of heavily shaped, selfish gathering rewards came first, the usual answer to the [credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) over 1,000 turns. Then zero-sum rewards: result, relative lichen, factories, units. Bids and placements occur on about 1% of steps, so a batch of about 500 held 0 to 2; a dedicated spawn actor played about ten matches from the start every 16 updates to upsample them.

**The wall.** A larger DoubleCone(6, 8, 6) was cancelled after about 100M steps, for deployment, not learning: attempts to package onnxruntime with OpenVINO failed on Kaggle, though it "doubled/tripled performance" in his tests elsewhere.

![A row of 20 action-queue slots: slots 1 to 3 from the DoubleCone(4,6,4) net, slots 4 to about 7 from a tiny DoubleCone(2,6,2) with 64 channels, the rest filled by pattern matching; usually 6 to 8 predictions with an effective queue of 5 to 6](/imgs/blogs/kaggle-lux-ai-season-2-solutions-6.webp)

So he built a three-stage queue filler. The main net predicts up to 3 steps; a tiny DoubleCone(2, 6, 2) with 64 channels, trained DAgger-style from the main net, fills until time runs out; pattern matching pads to 20. That reached 6 to 8 predictions and an effective queue of 5 to 6, just above the 4 to 6 steps below which performance was crippled. In training he charged the queue fee at random with p = 0.2 to mimic a queue of 5.

Side by side: ry_andy_'s planner yields 5 to 50+ steps in 2.9 seconds; flg's yields 6 to 8 with a second network and a pattern matcher. Both understood the queue tax. Only one could afford its own foresight.

## 6. The rest of the top ten

### 5th: Harm Buisman, a route planner ported from Kore

Harm Buisman [ported his Kore 2022 approach](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/409394): plan routes with "almost perfect knowledge" of power use and mining profit. Spawn spots are scored on ice, ore, rubble and a rubble-free lichen lake, and his bid rises with the gap between his best and second-best spot. Each turn he projects every bot's future position, cancels his own plans that would collide, and replans idle bots in a fixed priority: low-water factories, then charging heavies, adjacent attacks, defense, attack, mining, sentry posts. It "worked well with a reasonable amount of bots" and broke down on crowded maps.

![A triangle of three agents with beats arrows: Harm Buisman beats ry_andy_, ry_andy_ beats Deimos, Deimos beats Harm Buisman, with his quote underneath](/imgs/blogs/kaggle-lux-ai-season-2-solutions-9.webp)

His most useful line is about the ladder: "My agent beat ryandy, ryandy beat deimos, deimos beat me." A rating averages over cycles like this, which is how ry_andy_'s weak matchup against flg cost him points but not the title. Harm's regrets: "I did not have conga lines, which was a great miss", and code so slow "I could hardly run experiments between versions" ([code](https://github.com/harmbuisman/lux_ai_season2_5th)).

### 6th: Philipp Kostuch, congas and solar parking

Kostuch's [pure logic bot](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/philipp-kostuch-some-notes-on-a-pure-logic-approac) bid a flat 30, reasoning that it is under 900 power, "an immaterial cost relative to the benefits of better placement chances." All production runs through **congas**: chains of robots that stand still and hand cargo along, so the digger never stops to travel.

![A grid with ice on the left and a factory four cells to the right: a heavy digs on the ice while a line of light robots passes ice hand to hand into the factory and power flows back the other way](/imgs/blogs/kaggle-lux-ai-season-2-solutions-10.webp)

A "flight-log" reserves tiles over all future turns to stop friendly collisions. Factories run scripted phases: water stock up to 500 by turn 700, ore stopped at turn 650 because it pays back over 250 turns, full power for a lichen attack at turn 870. He calls conga-only mining "a grave design flaw" and admits a self-defense bug made robots "die like flies".

### 7th: skyramp, imitation of two different teachers

The [whole writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/skyramp-7th-place-il-based-solution) is three sentences: "Bidding model trained on ry_andy_ episodes. Factory placement and unit/factory actions trained on flg's episodes." So the best imitation agent copied a rules bot where rules were strongest and an RL agent where RL was. Network and data size are not stated ([repo](https://github.com/skyramp/luxai_season2)).

![Three replay stacks (ry_andy_ episodes, flg episodes, about 3,000 Deimos wins from 5 agents) feeding two students: skyramp, bidding from ry_andy_ and everything else from flg, and Ern and Jack Min Ong, a ResNet scoring 10 actions per cell](/imgs/blogs/kaggle-lux-ai-season-2-solutions-11.webp)

### 8th: loh-maa, ordinary rules and a path-finding study

loh-maa, the Beta winner, calls his [8th-place agent](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/loh-maa-8th-place-solution) "a rather ordinary rule-based agent with some extra quirks" and links the [code](https://github.com/loh-maa/luxai-s2-submission). His more useful post is a [comparison of four path-finding heuristics](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/407596) over about 55,000 paths from 50 episodes: ignore other robots, treat their next positions as obstacles, avoid only robots within about 5 tiles, or penalise often-occupied tiles.

![Bars of destinations reached by light robots: ignoring other robots reaches 37.0 percent, the three avoidance modes 54 to 57 percent, with ignoring still cheapest in power per destination](/imgs/blogs/kaggle-lux-ai-season-2-solutions-12.webp)

Ignoring others reached the fewest goals, yet stayed cheapest per goal: avoidance buys reliability with power.

### 9th: MhalTeddy, a trimmed Dijkstra with a clock

MhalTeddy [tried RL first](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/408001): "it couldn't learn anything, so I ended up improving only the rule-based approach." Every cost estimate runs a modified Dijkstra with three changes. It searches only the start-to-goal box plus a one-cell margin for detours. It may **stay** one turn, which beat a heavy penalty on risky cells that produced wider and riskier detours. And it is time-aware: friendly positions are stored up to 30 turns ahead, enemies predicted one turn ahead, since their queues can change every turn.

![A 10 by 10 grid with the start-goal box plus a one-cell margin shaded, a rubble detour, a friend's reserved cells at t+1 to t+3, an enemy's next-turn cell, and a Stay one turn marker on the path](/imgs/blogs/kaggle-lux-ai-season-2-solutions-13.webp)

That reservation table is the same idea as ry_andy_'s claimed cells and Kostuch's flight-log; in the thread, Deimos's QIMAI LI pointed him to its textbook name, space-time A*.

### 10th: Deimos, RL that ignored the queue

Team Deimos [trained RLlib PPO in self-play](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/deimos-10th-place-deimos-s-rl-approach) on their own JAX rewrite of the environment, with a backbone after the [Season 1 champion paper](https://arxiv.org/abs/2301.01609): a 32-value global vector broadcast to every cell, a 48x48x30 map and a 48x48x20x6 queue tensor, merged by an 8-layer, 64-wide ResNet. Their key choice was the opposite of flg's: "we completely ignore the action queue, and turn it into a real-time control problem," one action per robot per turn, with the repeat flag allowed to save power.

![One robot action sampled as a chain type, direction, resource, quantity from a Beta distribution, repeat, n, with an illustrative transfer of ice, above a three-phase reward curriculum](/imgs/blogs/kaggle-lux-ai-season-2-solutions-14.webp)

Each action is a chain of conditionals, with quantity in [0, 1] drawn from a Beta distribution. Pure self-play explored too little, so episodes start from random states of downloaded Kaggle replays. Rewards ran in three phases: dense shaping with scripted spawning (+0.4 per heavy, -0.5 per lost factory, everything cancelled on a loss), the same with learned spawning, which took "a few hours", then sparse zero-sum lichen gain plus survival. The rating "was stuck around 1900 in the last two month", and they never found why: "if you did wrong in one component, you just get a bad ELO score silently."

### The technique matrix

![Technique matrix of the top ten teams against seven techniques, with filled, empty and question-mark cells and a count per row: hand-written rules 7, future cells simulated or reserved 4, resource chains 3, statistical tuning 1, deep RL 2, imitation 2, bid strategy described 5](/imgs/blogs/kaggle-lux-ai-season-2-solutions-15.webp)

Hand-written rules fill seven of ten columns, and four teams simulate or reserve future cells, the lookahead a CPU can afford. Deep RL appears twice, imitation twice (once only for flg's architecture search).

## 7. Every other writeup

Eight more main-event writeups, by approach.

**Rules and planners.** Bart von Meijenfeldt (15th) ranks [11 goal types by value per step](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/bart-von-meijenfeldt-15th-place-a-goal-based-logic) and plans them with A* plus a reservation table, after exact conflict-based search blew the time limit ([code](https://github.com/BartvonMeijenfeldt/LuxAISeason2Bot)). QuData (58th) built a [strategy library](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/qudata-solution-from-qudata) of placement, factory and robot strategies, pathfinding in a window of at least 5x5. MA (59th) [bid 0 and let lights wander](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/409202) 10% of the time; removing enemy lichen in the last 250 turns took him from about 80th to about 60th. Andrii Yerko (76th) [forked a public rule-based kernel](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/bloom-the-yeast-76th-place-another-fork-of-buildin), and a rubble-radius limit accidentally sent idle lights to raid enemy lichen. Yosuke Toda (78th) [skipped queues and ore](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/404916); his last three scores with and without ore moved by only 16 points.

**Imitation.** Ern and Jack Min Ong (31st) [cloned Deimos's RL agents](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/404842) from about 3,000 won episodes, a ResNet scoring 10 actions per cell that covered about 95% of Deimos's actions.

**Deep RL.** Scott Goodfriend (295th) ran [Gridnet-style PPO](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/scott-goodfriend-rl-ppo-self-play-solution-digs-an), a U-net of about 3.8M parameters with action masking, 20M steps of self-play; it learned to dig, transfer water and survive the full game, and the same commit retrained did much worse. whoami's team (443rd) tried [centralized PPO with an SE-ResNet](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/404809) and kept losing progress to KL spikes; flg replied that their 1.6e-3 learning rate was likely too high, his being around 1e-5 to 1e-6.

## 8. What did not work

- **Chains, for the winner.** ry_andy_ found his Beta chain code fragile and dropped it; Tigga's and SiestaGuru's chain economies then beat his, and Harm Buisman named missing congas his "great miss".
- **Bigger networks on Kaggle CPUs.** flg's larger model and every acceleration route he tried failed on the competition machines; Deimos plateaued near 1900 for two months without finding why.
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

Final ratings come from Kaggle's API (team list and `solutionWriteUpUrl`), plus forum topics with a place or solution in the title. Not found: writeups for the NeurIPS Stage 2 top three and for the 2022 Beta.

**Competition**

- [Lux AI Season 2, overview](https://www.kaggle.com/competitions/lux-ai-season-2/overview) and [leaderboard](https://www.kaggle.com/competitions/lux-ai-season-2/leaderboard)
- [Lux AI Season 2 game specification](https://www.kaggle.com/competitions/lux-ai-season-2/overview/lux-ai-specifications)
- [NeurIPS Stage 2, overview](https://www.kaggle.com/competitions/lux-ai-season-2-neurips-stage-2/overview) and [leaderboard](https://www.kaggle.com/competitions/lux-ai-season-2-neurips-stage-2/leaderboard)
- [Lux AI 2022 Beta, leaderboard](https://www.kaggle.com/competitions/lux-ai-2022-beta/leaderboard)

**Writeups by rank (main event)**

- 1st ry_andy_: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/ry-andy-1st-place-solution)
- 2nd Tigga: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/tigga-yet-another-logic-bot)
- 3rd SiestaGuru: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/siestaguru-final-notes-and-parameter-tweaking)
- 4th flg: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/flg-flg-s-approach-deep-reinforcement-learning-wit)
- 5th Harm Buisman: [forum writeup](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/409394)
- 6th Philipp Kostuch: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/philipp-kostuch-some-notes-on-a-pure-logic-approac)
- 7th skyramp: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/skyramp-7th-place-il-based-solution)
- 8th loh-maa: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/loh-maa-8th-place-solution); [path-finding study](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/407596)
- 9th MhalTeddy: [forum writeup](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/408001)
- 10th Deimos: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/deimos-10th-place-deimos-s-rl-approach)
- 15th Bart von Meijenfeldt: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/bart-von-meijenfeldt-15th-place-a-goal-based-logic)
- 31st Ern and Jack Min Ong: [forum writeup](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/404842)
- 58th QuData: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/qudata-solution-from-qudata)
- 59th MA: [forum writeup](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/409202)
- 76th Andrii Yerko: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/bloom-the-yeast-76th-place-another-fork-of-buildin)
- 78th Yosuke Toda: [forum writeup](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/404916)
- 295th Scott Goodfriend: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/scott-goodfriend-rl-ppo-self-play-solution-digs-an)
- 443rd whoami: [forum writeup](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/404809)
- NeurIPS Stage 2, 31st, Scott Goodfriend: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2-neurips-stage-2/writeups/scott-goodfriend-ppo-using-jux-lux-ai-season-2-neu)

**Code**

- ry_andy_: [Python bot](https://github.com/ryandy/Lux-S2-public), [NeurIPS C++ edition](https://github.com/ryandy/Lux-S2-neurips-public)
- [Harm Buisman](https://github.com/harmbuisman/lux_ai_season2_5th), [skyramp](https://github.com/skyramp/luxai_season2), [loh-maa](https://github.com/loh-maa/luxai-s2-submission), [Deimos](https://github.com/RoboEden/lux2-deimos), [Bart von Meijenfeldt](https://github.com/BartvonMeijenfeldt/LuxAISeason2Bot), [QuData](https://github.com/BooCreator/Lux-AI-Season-2-Strategy-Library), [Andrii Yerko](https://github.com/andrii0yerko/lux-ai-s2-2023), [whoami's team](https://github.com/roger-creus/centralized-control-lux)
- Scott Goodfriend: [rl-algo-impls](https://github.com/sgoodfriend/rl-algo-impls), [main-event release](https://github.com/sgoodfriend/rl-algo-impls/releases/tag/v0.0.12), [jux fork](https://github.com/sgoodfriend/jux)

**Papers and other sources**

- [Lux AI Season 1 champion paper (arXiv 2301.01609)](https://arxiv.org/abs/2301.01609), the backbone Deimos followed
- [NeurIPS 2023 presentation page (no speakers named)](https://neurips.cc/virtual/2023/83972)
