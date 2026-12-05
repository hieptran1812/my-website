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
readTime: 18
---

> **TL;DR.** Lux AI Season 2 (January to May 2023, 646 teams, $55,000) is a 1v1 race to grow lichen on a 48x48 Mars over 1,000 turns, with about 3 seconds per step on a CPU-only machine. ry_andy_ won at 2407.2 with a Python rules bot: about ten unit roles, actions locked in priority order, and a forward simulation of his own team for roughly 2.9 seconds a turn. He kept his sharpest weapon, an "ice conflict" factory placement, switched off until the last day. The top three were all non-learning; the best deep RL agent, flg's, finished 4th. Months later ry_andy_ won the NeurIPS Stage 2 rerun too. **The one lesson:** when every unit must plan several steps ahead inside a few CPU seconds, the cost of inference picks the method before the quality of learning does.

![Approach strip for Lux AI Season 2: the Rules family is lit, Search, Imitation, RL self-play and Hybrid are not](/imgs/blogs/kaggle-lux-ai-season-2-solutions-1.webp)

The strip lights **Rules**, not Search, for one reason: the winner's forward simulation rolls out his own hand-written policy to fill action queues and never branches over alternatives or opponent replies, so the decisions come from rules. Season 1 had gone to a single network commanding every unit (the upcoming *Lux AI Season 1* post), and ry_andy_ came in "mostly under the impression that RL was going to reign supreme as in season 1." It did not. The best RL author wrote down exactly what stopped him.

Ladder mechanics are in the series opener, [how Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work).

## 1. The game in 60 seconds

Picture a board game for two on a square map of Mars, 48 cells a side. Ice and ore deposits are scattered around, and much of the ground is covered in rubble. Each player has a few factories that turn ice into water and ore into metal. Metal buys robots. Water does the thing that wins: a factory spends water to grow **lichen**, a crop that spreads over cleared ground beside it. More lichen at turn 1,000 wins.

![Game card: a 48x48 map window with two players' factories, ice and ore cells, rubble, lichen spreading from a factory, light and heavy robots, and annotations for the three phases, the day/night cycle, the action queue, the collision rule and the 3 s per step budget](/imgs/blogs/kaggle-lux-ai-season-2-solutions-2.webp)

There are three phases: a simultaneous **bid** for who places first, turn-by-turn placement of 2 to 5 factories each (the number is random), then 1,000 main turns in 20 day/night cycles of 50 (30 day, 20 night).

**Heavy** robots dig fast and win fights but move sluggishly over rubble; **light** robots are nimble but mine less. When two units move onto one cell, the heavy destroys the light, and between equals the one with more power survives. Your own units collide too, and a self-collision kills all but one of them.

Almost everything costs **power**. Factories make it, units recharge slowly in daylight, lichen produces it. And robots are not driven one action at a time: each holds a **queue of up to 20 actions**, and every queue change costs that robot a power fee.

As an MDP, from one seat:

- **State:** the board, every unit and factory with power and cargo, both players' queues (the opponent's is public), turn and phase.
- **Action:** a bid; a factory site with starting water and metal; per factory, build, water or wait; per robot, a new queue or no update.
- **Reward:** win or lose at turn 1,000, by lichen count. **Opponent:** one, simultaneous, zero-sum.
- **Time budget:** about 3 s per step (2nd place: "1000 steps of 3 seconds") on CPU-only machines that 4th place found "mostly single-core". The submission size limit is not in my sources.

## 2. What made it hard: plan many steps, on one slow core

Two rules decided this competition.

**Changing a queue costs power, so good agents plan ahead.** A heavy robot digs 20 times; a dig costs 60 power and a queue update 10. Re-sending the dig every turn costs ${20 \times 60 + 20 \times 10 = 1400}$. One queue of 20 digs costs ${20 \times 60 + 10 = 1210}$. The writeup calls this "almost 15% less"; recomputed, it is 190 out of 1,400, or 13.6%.

![Two horizontal bars: re-sending a dig every turn costs 1,400 power, sending a 20-dig queue once costs 1,210, a saving of 190 power or 13.6%](/imgs/blogs/kaggle-lux-ai-season-2-solutions-3.webp)

Power gates everything, so an agent that decides one step at a time pays this tax on every unit, every turn. Avoiding it means a credible multi-step plan per robot, which means predicting how the board evolves.

**You get about 3 seconds on a weak CPU to do it.** A rules bot's per-step logic is cheap, so it can spend those seconds simulating. A neural network pays a forward pass per predicted step. Tigga (2nd) had self-play games running over 20 minutes; flg (4th) says performance "was the main consideration on every decision."

A softer difficulty was that the economy fooled people. Each lichen tile makes 1 power per turn; watering costs `ceil(tiles/10)` water, and SiestaGuru estimates at least 12 power per water. Ignoring rounding, a watered turn costs about ${0.1 \times 12 = 1.2}$ power per tile against a gain of 1, a net of $-0.2$; skipping a turn earns the full 1 while tiles decay. Alternating gives $(-0.2 + 1)/2 = 0.4$ per tile per turn, a money machine on paper and, a month or two in, the dominant belief. "The main catch was, that it didn't actually really work": his logs showed little ice profit once rubble clearing and travel were paid.

## 3. The scorecard

Ratings are the final leaderboard via Kaggle's API; families come from each writeup, or from its title where only the title was checked.

| Rank | Team | Rating | Family | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | ry_andy_ | 2407.2 | Rules | Unit roles with goal state machines, priority locking, ~2.9 s forward simulation, hidden "ice conflict" placement | [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/ry-andy-1st-place-solution), [code](https://github.com/ryandy/Lux-S2-public) |
| 2 | Tigga | 2384.2 | Rules | Stateful TypeScript bot: roles, safety check, collision resolver, chain economy with couriers, bid 41 | [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/tigga-yet-another-logic-bot) |
| 3 | SiestaGuru | 2382.6 | Rules | C++ logic with ~1,500 parameters tuned by randomising them in self-play and following correlations | [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/siestaguru-final-notes-and-parameter-tweaking) |
| 4 | flg | 2342.5 | RL self-play | Seven actor heads, architecture picked by imitation, V-trace self-play, tiny net to fill the queue | [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/flg-flg-s-approach-deep-reinforcement-learning-wit) |
| 5 | Harm Buisman | 2272.6 | Unknown | No writeup found | no writeup |
| 6 | Philipp Kostuch | 2180.3 | Rules | "Pure logic approach" | no writeup (title only) |
| 7 | skyramp | 2115.4 | Imitation | "IL-based solution" | no writeup (title only) |
| 8 | loh-maa | 2072.2 | Unknown | Not stated in the title | no writeup (title only) |
| 10 | Deimos | 1930.1 | RL self-play | "Deimos's RL approach" | no writeup (title only) |

Rank 9 (MhalTeddy) is left out: no writeup was checked.

The top three is a photo finish: ry_andy_ beat Tigga by 23.0 points and Tigga beat SiestaGuru by 1.6. The family split is not close: three hand-written bots on the podium, the best RL agent 64.7 points behind the winner, an imitation agent 7th.

Two shorter events bracket the main one. **Lux AI 2022 Beta** (October to December 2022, 44 teams, swag) ran an earlier rule set: loh-maa 1st, DaveZwieback 2nd, paradite 3rd, Harm Buisman 4th, ry_andy_ 6th, no writeups attached.

**NeurIPS Stage 2** (September to November 2023, 64 teams) moved to a 64x64 map, and the organisers pushed large-scale RL through Jux, a JAX version of the environment. Prizes were swag, possible co-authorship on a NeurIPS 2024 benchmark paper, and $300 of GCP credits for 30 participants.

| Rank | Team | Rating | Source |
| --- | --- | --- | --- |
| 1 | ry_andy_ | 3442.3 | no writeup; [C++ code](https://github.com/ryandy/Lux-S2-neurips-public) linked from his main-event writeup |
| 2 | SiestaGuru | 3256.3 | no writeup |
| 3 | Bart von Meijenfeldt | 1883.7 | no writeup |
| 4 | aDg4b | not recorded | no writeup |

From 2nd to 3rd is 1,372.6 points, against 186.0 from 1st to 2nd: the two main-event rules veterans were in a league of their own. I found no top-three writeup on the leaderboard or elsewhere; the NeurIPS 2023 "Presentation from Top Competitors" page exists but names no speakers. The one attached writeup, 31st place, appears in section 6.

## 4. The winning solution, explained

ry_andy_'s bot is Python, and its design fits in one sentence: give every unit a job, decide everyone's next action in a fixed order of importance, apply those actions to a copy of the game, and repeat until the clock runs out.

Think of a foreman who pencils in his most important workers first, then imagines tomorrow and does it again, as far ahead as his stopwatch allows: the imagined days become each worker's to-do list, which is exactly the action queue Lux S2 rewards.

### Roles and goals

Each unit has a **role**, a long-term but non-permanent job, and a **goal**, one multi-step objective such as "go to this cell and dig until I hold 100 ice". Each role runs its own goal state machine. The writeup names eleven roles (he says "about 10"): antagonizer, attacker, blockade, cow, miner, pillager, protector, recharge, relocate, power_transporter and water_transporter. Every step the bot revalidates roles, handles special transitions, fills units without a role, then updates goals.

Assignment is a short-circuit chain: pillager if enemy lichen is within 20 cells, else antagonizer near an enemy chain or mine, else relocate to assist an ice conflict, else a "cow" grazing rubble on a low-rubble route, and so on. The first match wins. The order of that chain is the strategy.

### Priority locking

A light robot on an errand must not take the cell a heavy urgently needs, or grab power better spent elsewhere. So actions lock in through a prioritised list of situations: pick up resources from an exploding factory, then moves that win a collision, then heavy protectors' transfers, pickups and moves, then factory end-game watering, then factory builds, and on down. Each unit locks one action per simulated step and is skipped by every later situation.

Uniqueness rules sit on top: one unit per claimed cell (a heavy can displace a light), one attacker per enemy, and each ice cell owned by the factory whose heavy reached it first.

### Forward simulation

The loop: determine actions for all units and factories, update the state, repeat. About 2.9 seconds of it per call gives "anywhere from 5 to 50+ steps worth of planning, depending on unit count and pathfinding complexity." He simulates nearly everything, including units not yet built, and guesses opponent moves only in limited combat.

![A board window showing one factory and four units tagged miner, antagonizer, water_transporter and protector, each with a fading dotted path of simulated positions t+1 to t+6, above a time bar where about 2.9 s of a 3 s turn is spent simulating 5 to 50+ steps](/imgs/blogs/kaggle-lux-ai-season-2-solutions-4.webp)

The output is a list of future actions per unit: a ready-made action queue, so the power tax from section 2 shrinks on its own. And each simulated step is cheap, role logic plus pathfinding with no network. That is why a Python bot could plan 50 steps where a neural agent planned a handful.

Here is an illustrative toy, not ry_andy_'s code: two units on a tiny grid, heavies lock first, a blocked unit tries its other direction or waits, and the loop runs until both arrive, the budget ends, or the 20-slot queue fills.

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

At t+1 the light wanted cell (1, 0), as did the heavy. The heavy locked first, so the light took its other option and went around. One call produced four steps of plan, and those steps are the queue.

### The signature trick: ice conflicts

In the second monthly Sprint, ry_andy_ noticed some matchups ending with two factories fighting over the same ice. He turned the accident into a strategy: a huge bonus for a final factory placement within about 4 cells of all the ice around an opponent's factory, then light water transporters to outlast it, and later pairs of light "blockade" units that stand in the way of the opponent's water transporters. A factory starved of water dies (Tigga describes camping a low-water factory's ice as a way to kill it), and ry_andy_ counts the results as "factory kills".

![Two panels: on the left an orange factory placed within about 4 cells of all three ice cells near a blue factory, with orange blockade lights stopping a blue water transporter, so the blue factory runs dry; on the right, blue heavy robots carry ice from a farther deposit along a route, so the gambit yields few factory kills](/imgs/blogs/kaggle-lux-ai-season-2-solutions-5.webp)

The trick won Sprint 2 and "temporarily broke Kaggle's matchmaking algorithm," sending his rating past 36,000 until it was fixed. Then he switched ice conflicts **off** in production and saved them "for a rainy day (i.e. the last day)." Nobody copied or countered them meanwhile, and in his words they were "the only thing that kept me competitive" with Siesta's and Tigga's improved chain economies.

Against flg's RL agent the gambit "did not work at all": flg's heavies moved ice flexibly, factory kills were rare, and the deliberately odd placements became a liability. "This weak matchup really hurt my final score."

The rest is plain: factories next to ice, near ore and low rubble; lichen grown early until power income beats usage, then units. He used resource **chains** (robots passing resources hand to hand) only beside the factory, and concedes that "Tigga and Siesta proved me wrong in the end. Their economic system based on chains is definitely superior."

## 5. Runners-up and the best contrasting approach

### 2nd: Tigga, a stateful logic bot

Tigga's robots are spawned into roles; each step a role generates actions, and a new queue is submitted only if it changed, which keeps fees down. Every robot first runs shared urgent logic: cut enemy lichen, clear rubble to reconnect his own, give power to a threatened heavy, fight neighbours. An expensive `checkSafetyForAction` asks whether any enemy could kill this robot before it gets home, and an unsafe robot drops its plan. An end-of-step resolver handles collisions, repathing and swaps.

Placement prized aggression: a factory closer to a resource than the opponent's only source of it. Bidding was a small piece of game theory: everyone bid too low, but bidding higher would push others higher, so only his final agents bid 41, "chosen because other agents were using 40 as their limit." His own weak spot: late heavy lichen blitzes that cost him games "despite being 4x lichen up at step 900."

### 3rd: SiestaGuru, rules with a learning loop bolted on

SiestaGuru hung about 1,500 parameters on a C++ skeleton, covering target selection, combat micro and move conflicts, then tuned them with statistics. Each self-play game randomised a large share of them (normal for floats, uniform for integers) and logged their values, the result and game statistics. He then nudged each parameter along its slope:

$$\theta_{\text{new}} = \theta_{\text{old}} + |\theta_{\text{old}}| \cdot r \cdot s$$

where $r$ is the Pearson correlation between parameter and reward and $s$ a scaler. He calls it taking "some of the good parts of reinforcement learning"; it is close to a finite-difference evolution strategy run on game logs. An illustrative toy, not his code: one parameter with a true optimum at 3.0, one dead parameter, 12 rounds of 300 noisy games, three scalers.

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

The toy reproduces two of his observations. A larger scaler gets there faster despite noise ("high scalers and frequent tweaks actually get you to the best value much faster"), and dead parameters drift anyway: his went 1 to 0.88, 2 to 3.81, 3 to 3.7, 4 to 2.75 and -5 to -5.39. The toy adds a third that he guarded against by hand: too large a scaler overshoots and wrecks a good parameter.

His side findings are worth more than the method. A parameter holding the version number, with reward normalised per version, let him reuse data across code changes. Some rewards had "insidious side effects": optimise the share of turns spent digging and combat units may start dying on purpose, which is [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law) inside a rules bot. And strong, significant correlations "almost every time" changed nothing when acted on: randomise 1,500 parameters at once and spurious slopes are guaranteed.

### 4th: flg, the best deep RL agent

flg's writeup is the most detailed of the competition, and his plan was built around CPU speed from line one.

**Spaces.** Seven actor heads: a bid (10 options from 0 to 200), a spawn cell from 48x48, starting water and metal (7 amounts each), and three grid heads where each cell samples independently: factories (4 actions), lights (23) and heavies (23). The observation is 48x48x105: 54 feature planes plus three turns of history at 17 each (${54 + 3 \times 17 = 105}$, which checks).

**Collisions.** Early agents avoided working near each other and built few units, because random exploration causes lethal self-collisions. flg turned every self-colliding move into a no-op, which "increased (early) learning speed a lot."

**Architecture by imitation.** About 2,000 top-agent matches from Meta Kaggle (about 300 GB of HDF5) were used only to pick a network by per-unit action accuracy. The winner, "DoubleCone", does much of its compute at 12x12 instead of 48x48, with a skip connection around that block: a whole-board receptive field, cheap on CPU. He notes that a 24-block ResNet "similar to what was used by last year's winner" could barely predict one step in the budget.

**RL.** One learner, many actor processes, PyTorch, no framework. [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) and V-trace did similarly on small maps; he kept V-trace, with [TD(λ)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) for the value ($\lambda = 0.95$, $\gamma = 0.9995$), small entropy terms and a KL term to a teacher kept about 30M steps behind. About 65M steps of heavily shaped, selfish gathering rewards came first, the usual answer to the [credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) over 1,000 turns. Then zero-sum rewards: game result, relative lichen, a flat 0.3 per factory ahead or behind, relative units and lichen power. Bids and placements occur on about 1% of steps, so a batch of about 500 held 0 to 2; a dedicated spawn actor played about ten matches from the start every 16 updates to upsample them.

**The wall.** A larger DoubleCone(6, 8, 6) was cancelled after about 100M steps, not for learning but for deployment. Kaggle offered no fast inference runtime, and attempts by flg and others to package onnxruntime with OpenVINO failed there, though OpenVINO "doubled/tripled performance" in his tests elsewhere.

![A row of 20 action-queue slots: slots 1 to 3 from the DoubleCone(4,6,4) net, slots 4 to about 7 from a tiny DoubleCone(2,6,2) with 64 channels, the rest filled by pattern matching; usually 6 to 8 predictions with an effective queue of 5 to 6](/imgs/blogs/kaggle-lux-ai-season-2-solutions-6.webp)

So he built a three-stage queue filler. The main net predicts up to 3 steps; a tiny DoubleCone(2, 6, 2) with 64 channels, trained DAgger-style from the main net, fills until time runs out; pattern matching (back-and-forth combat, power hand-offs, digging, else repeat the last action) pads to 20. That reached 6 to 8 predictions and an effective queue of 5 to 6, just above the 4 to 6 steps he measured as the floor below which performance was crippled. In training he applied the queue fee at random with p = 0.2 to mimic a queue of 5, so the agent's power expectations matched deployment.

Side by side: ry_andy_'s planner yields 5 to 50+ steps in 2.9 seconds; flg's yields 6 to 8 with a second network and a pattern matcher. Both understood the queue tax. Only one could afford its own foresight.

## 6. What did not work

- **Chains, for the winner.** ry_andy_ found his Beta chain code fragile and dropped chains; Tigga's and SiestaGuru's chain economies then beat his.
- **Learned models over tuning logs.** SiestaGuru's neural nets and random forests for predicting improvements were "a waste of time"; correlations plus judgment did better.
- **Bigger networks on Kaggle CPUs.** flg's larger model and every acceleration route he tried failed on the competition machines.
- **Ice conflicts against flexible logistics.** The winning trick did nothing against heavies that carry ice from afar.
- **Pure RL at NeurIPS scale, so far.** Jux made 512 to 1,024 parallel environments cheap; Scott Goodfriend's 31st-place Stage 2 entry ran PPO on it with a 16x16, 32x32, then 64x64 curriculum and heavy invalid-action masking ([writeup](https://www.kaggle.com/competitions/lux-ai-season-2-neurips-stage-2/writeups/scott-goodfriend-ppo-using-jux-lux-ai-season-2-neu), [code](https://github.com/sgoodfriend/rl-algo-impls)). The rules veterans still took 1st and 2nd. No writeup states why, so read this as an observation, not an explanation.

## 7. Lessons, and what to do in the next game like this

1. **Inference latency is a design constraint, not an afterthought.** flg chose his network for CPU speed and receptive field, then still had to cancel a bigger one because no fast runtime worked on Kaggle.
2. **Price every cost of acting.** A 13.6% power tax on re-planning made multi-step plans mandatory and decided which methods were cheap. Read the rules for what *how* you act costs, not only *what* you do.
3. **Hold back a strategic edge until the end.** Ice conflicts were visible in Sprint 2 replays; ry_andy_ switched them off until the last day and nobody prepared a counter.
4. **Upsample rare but decisive decisions.** Bids and placements are about 1% of steps but shape the game; a dedicated spawn actor gave flg's learner enough of them.
5. **Use imitation data for cheap architecture search, even for a pure RL agent** (background: [offline RL](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets)).
6. **Parameterise opinions, then let data tune them.** Normalise per version and distrust convincing correlations.

**If you enter a competition like this:**

- Write the MDP down, and next to it every cost of acting: queue fees, setup time, the per-step budget.
- Time one forward pass of your candidate model on the competition machine before you train it.
- Build collision handling and priority locking first, for rules and RL alike: flg's no-op masking sped up learning just as ry_andy_'s locking kept heavies unblocked.
- Keep a private branch of tricks apart from production, and ship it in the final days.

Season 2 is the high-water mark of the rules era in this series. In Season 3 the result flipped and deep RL took 1st and 2nd (the upcoming *Lux AI Season 3* post); flg reappears as 4th in the Pokémon TCG competition and 6th in Orbit Wars, both RL. For why games became RL's proving ground, see [RL for game playing, from Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago) and [multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals). Earlier, [Halite IV](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions) also went to rules after its winner tried RL first.

## References

Final ratings come from Kaggle's API. Not found: writeups for the NeurIPS Stage 2 top three, and any writeup for 5th place (Harm Buisman).

**Competition**

- [Lux AI Season 2, overview](https://www.kaggle.com/competitions/lux-ai-season-2/overview)
- [Lux AI Season 2, leaderboard](https://www.kaggle.com/competitions/lux-ai-season-2/leaderboard)
- [Lux AI Season 2 game specification](https://www.kaggle.com/competitions/lux-ai-season-2/overview/lux-ai-specifications)
- [Lux AI Season 2 NeurIPS Stage 2, overview](https://www.kaggle.com/competitions/lux-ai-season-2-neurips-stage-2/overview)
- [Lux AI Season 2 NeurIPS Stage 2, leaderboard](https://www.kaggle.com/competitions/lux-ai-season-2-neurips-stage-2/leaderboard)
- [Lux AI 2022 Beta, leaderboard](https://www.kaggle.com/competitions/lux-ai-2022-beta/leaderboard)

**Writeups by rank**

- 1st, ry_andy_: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/ry-andy-1st-place-solution)
- 2nd, Tigga: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/tigga-yet-another-logic-bot)
- 3rd, SiestaGuru: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/siestaguru-final-notes-and-parameter-tweaking)
- 4th, flg: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/flg-flg-s-approach-deep-reinforcement-learning-wit)
- NeurIPS Stage 2, 31st, Scott Goodfriend: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2-neurips-stage-2/writeups/scott-goodfriend-ppo-using-jux-lux-ai-season-2-neu)

**Code**

- [ry_andy_ Lux S2 bot, Python (GitHub)](https://github.com/ryandy/Lux-S2-public)
- [ry_andy_ Lux S2 NeurIPS edition, C++ (GitHub)](https://github.com/ryandy/Lux-S2-neurips-public)
- [Scott Goodfriend rl-algo-impls (GitHub)](https://github.com/sgoodfriend/rl-algo-impls)
- [Scott Goodfriend jux fork (GitHub)](https://github.com/sgoodfriend/jux)

**Papers and other sources**

- [NeurIPS 2023 presentation page (no speakers named)](https://neurips.cc/virtual/2023/83972)
