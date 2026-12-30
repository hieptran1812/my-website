---
title: "Kaggriculture on Kaggle: clone the replays, then self-play, then patch the rules"
date: "2026-12-09"
publishDate: "2026-12-09"
description: "Kaggriculture (2026) was a two-player farming game with a shared, price-reactive market, 720 steps and a win/loss-only reward. Every top-10 team started from behaviour cloning on replays; six of them added PPO, nine added hand rules or masks, and pure imitation reached 4th with a model that cost 5.5 A100-hours. All 42 published solutions are covered, with the top teams' code, ablations and budgets."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "kaggriculture", "behavior-cloning", "self-play", "ppo", "imitation-learning"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 59
---

> **TL;DR.** Kaggriculture (July 30 to September 30, 2026, ladder games to mid-October, 10,148 teams, 50,000 dollars in prizes) is a two-player farming season of 720 turns with one market both players sell into. Only the win counts. M & M & P & Q won with a 10.2M-parameter transformer that alternated behaviour cloning and self-play PPO, and its stronger final was trained with the team's rule corrections switched on. All ten of the top ten started from behaviour cloning; six published a recipe with PPO; Farmcore reached 4th on cloning alone. **The one lesson:** in a long, sparse, opponent-coupled game, fresh replays of one strong teacher buy most of the strength cheaply, self-play buys the last places expensively, and a few narrow rules are the cheapest points of all.

![Approach strip for Kaggriculture: the Hybrid family is lit, Rules, Search, Imitation and RL self-play are not](/imgs/blogs/kaggle-kaggriculture-solutions-1.webp)

The strip lights **Hybrid**: the winner is a cloned network, refined by self-play, wrapped in hand-written corrections. Ladder mechanics are in the series opener, [how Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work). It continues the run the [*Lux AI Season 3*](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions), [*Orbit Wars*](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions) and [*Pokémon TCG AI Battle*](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions) posts trace: since 2025, learned agents have won every prize competition.

A note on sources. This series' source bank predates the final writeups and lists the 1st place as a preview and the 2nd as having no writeup; both full writeups have since appeared ([1st](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe), [2nd](https://www.kaggle.com/competitions/kaggriculture/writeups/trading-clutch-no-b200)), and this post follows them. I enumerated the competition forum through Kaggle's API: 37 posts carry the writeup flag and 5 more forum posts describe a solution, so **42 solutions are covered below**, ten in depth. For those ten I also read what the teams published elsewhere: eight code repositories, their training logs and configs, and the released agents. Where I computed something myself, such as a standard error, the text says so or gives the inputs. Money is in coins, the game's currency.

## 1. The game in 60 seconds

Each player owns a farm of 10x10 tiles split into four 5x5 quadrants, and you buy more of them with `BUY_LAND`. You plant wheat, carrots, tomatoes, strawberries and melons, water them, and harvest. You buy geese, cows and sheep, feed them wheat, and collect eggs, milk and wool. A farmer and a crew of hired hands (writeups cite caps of 23 to 31) walk the tiles carrying goods to a shed that holds 100 items; at night anything over the cap is lost. Town shops buy what you sell, and both players sell into the **same** market, where every unit sold lowers the price.

The season is 30 days of 24 turns, 720 steps. Whoever holds more coins at the end wins; the size of the margin does not touch the rating ([overview](https://www.kaggle.com/competitions/kaggriculture/overview/description)). Neglect is punished: an unwatered crop turns into weeds, and animals left unfed for two days run away.

![Game card: two 10x10 farms with four quadrants each, a shed, crops and animals, and a shared market between them, annotated with 720 steps, 1 s per step and win-only scoring](/imgs/blogs/kaggle-kaggriculture-solutions-2.webp)

*Look at the market in the middle: it is the only place the two farms touch, and it is enough to make every decision depend on the opponent.*

As an MDP, the state is both farms (200 tiles), your units and inventory, the shop list and prices, plus a partial view of the opponent: you cannot see what is in their shed or in their workers' hands. The action at each step is a joint command, one action per unit plus up to 10 market orders; the 3rd-place team counts **31 decisions per step** (20 units plus 11 market slots including STOP). The reward is +1 or -1 after step 720. The time budget is 1 second per step plus a 60-second overage bank per game, which the 3rd-place writeup reads from `kaggriculture.json` in kaggle-environments 1.32.7; the overview page does not show it. The submission size limit is not stated.

The randomness is weeds and the order town shops open; no writeup describes weather.

## 2. What made it hard

Three things, each named in a writeup.

**The reward is one bit, 720 steps away.** With PPO's GAE at λ = 0.97 and an untrained value head, the 1st-place team computed that the final win reaches the first step's advantage with weight $0.97^{718} \approx 3 \times 10^{-10}$. Early decisions, which decide the build, learn nothing until the critic carries the signal backward. This is the [credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) at its starkest.

![Log-scale curve of 0.97 to the power of steps before game end, falling from 1 at the last step to 3 times 10 to the minus 10 at the first step](/imgs/blogs/kaggle-kaggriculture-solutions-3.webp)

*Read the right end: with a zero value head, the opening gets about three ten-billionths of the result. Five of the six PPO teams in the top ten did special work on the critic.*

**The market couples the two players.** The 10th-place team measured that "when our money rose by 1,000, the opponent's rose by 690 to 790": playing well also makes the rival richer, so earning more and winning are different goals. Separately, the town buys a roughly fixed amount, so both players sell into a shared pie. Farmcore found that 64% of its games were decided by under 2,000 coins. Values depend on the opponent, which is exactly what makes [multi-agent RL](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) harder than single-agent RL.

**Pure RL from scratch went nowhere** (section 8), so the field converged on one starting point: clone the replays.

## 3. The scorecard

Scores are the final Bradley-Terry ratings from the [leaderboard](https://www.kaggle.com/competitions/kaggriculture/leaderboard). Prize: 5,000 dollars to each of places 1 to 10.

| Rank | Team | Score | Family | Key idea | Source |
|---|---|---|---|---|---|
| 1 | M & M & P & Q | 5890.3 | Hybrid | BC on 34 submissions, self-play PPO, targeted BC phases, rules in training | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe) |
| 2 | Victor @ Tufa Labs | 5823.4 | Hybrid | 37M cloned network, short PPO, last-minute wheat-trading routine | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/trading-clutch-no-b200) |
| 3 | DSM | 5580.3 | Hybrid | BC then league PPO with critic engineering, then measured post-processing | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-3rd-place-dsm-solution) |
| 4 | Farmcore | 5487.4 | Imitation | clone what the engine executed; one-pass transformer + corrector | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/farmcore-a-one-pass-transformer-trained-on-what-t) |
| 5 | 有辣条有权 | 5473.7 | Imitation | token-by-token cloning of winning seats, narrowed to the newest | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/its-sft-all-the-way-down) |
| 6 | CDE | 5465.0 | Hybrid | frozen BC opening to day 11, PPO from day 12 | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/6th-place-write-up) |
| 7 | DECEM | 5459.9 | Imitation | team/date-conditioned BC + two rules, 61 min of training | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/7th-place-my-solution-only-behavior-cloning-t) |
| 8 | itwastony | 5395.7 | Hybrid | re-clone the newest top games, then a short APPO league | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-8th-place-solution) |
| 9 | tetsuya & yuanzhe & guoqin | 5338.7 | Imitation | RL abandoned for an 18.4M BC agent, 70% of samples from the 1st-place team | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/from-reinforcement-learning-to-a-final-bc-agent) |
| 10 | KawattaTaido | 5334.0 | Hybrid | BC + PPO on one RTX 5090 with provable-loss masks | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/10th-place-bc-ppo-on-a-single-rtx-5090) |

Six hybrids, four imitators, no pure rules or search agent; the best non-learned agent finished 32nd.

## 4. The winning solution, explained

M & M & P & Q are morim3 (network architecture, RL, the 10M line), msd0110 (the 20M line), Piiiiiiiii (a heuristic planner) and qistripute (rule corrections and replay analysis). Three things are public: the [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe), the [training code](https://github.com/msdsm/kaggriculture-1st-solution), and, easy to miss, a [Kaggle dataset with both final agents](https://www.kaggle.com/datasets/morimo/kaggriculture-final-submission-1st), weights and inference code included, under an MIT licence. The training repo carries no licence of its own, so the real excerpts below come from the MIT dataset and the training-side parts are my pseudocode.

### The loop: clone, self-play, look, clone again

Self-play sharpens behaviour a policy already has, but it rarely discovers a new build order. Replays contain build orders, but a clone plays them badly. So the team alternated. Clone; let PPO sharpen; read replays to see what PPO has dropped or never found (the unused fourth plot; tomatoes, which pay when "several pizza shops or greengrocers appeared"); then run a short cloning phase of 1 to 3 epochs on games that show the missing behaviour, and resume PPO.

![Cumulative self-play games of the first-place lineage as bars from 0.33 million to 8.29 million for Final A and 9.04 million for Final B, with five amber cloning phases placed between the self-play stages](/imgs/blogs/kaggle-kaggriculture-solutions-17.webp)

*Look at the gap between the last two amber cards and the green block: more than half of Final A's games came after one cloning phase of two epochs.*

The repo publishes the whole lineage, which is rare. I recomputed the totals and they add up:

| Stage | Data or change | Amount |
| --- | --- | --- |
| BC 1 (Sep 1 to 6) | replays of 34 submissions | 4,459 trajectories, 30 epochs |
| PPO, 6 layers | self-play | 328,320 games |
| BC 2 | refreshed top 20 | 4,560 trajectories, 10 epochs |
| PPO (1st on the ladder, Sep 7) | self-play | 626,400 games |
| Masked PPO | new policy and value heads, trunk kept | 36,720 games |
| BC 3 | the team's own planner | 89 trajectories, 1 epoch |
| PPO | new factorised SELL head added on the way | 1,487,952 games |
| Net2Net, 6 to 12 layers, then PPO | bigger network | 616,320 games |
| BC 4 (Sep 11 to 13) | Majkel1337 214 + planner 138 | 352 trajectories, 3 epochs |
| PPO | self-play | 923,904 games |
| BC 5 (Sep 25) | DSM 849 + planner 600 | 1,449 trajectories, 2 epochs |
| Critic fit, then PPO | Final A | 4,271,151 games |
| **Total, Final A** | | **8,290,767 games** |
| Final B | 140 more updates with the rules inside | about 0.75M more, 9.04M in total |

The story behind the last rows is the competition in miniature. The team led from September 7, noticed on September 24 that it had fallen to 2nd, cloned 849 trajectories of DSM (the eventual 3rd place) plus 600 planner trajectories, a third of them from ordinary shop mixes and the rest from unusual ones, and was back in 1st on September 28.

**The part that takes nerve.** A cloning phase makes the agent much worse first. The team tried three strengths of regularisation for the last one, and measured the result against the policy from before it:

| Unit / market entropy bonus | KL penalty | Unit / market entropy after | Games won vs the pre-BC policy |
| --- | --- | --- | --- |
| 0.005 / 0.005 | 0 | 0.044 / 0.033 | 3 of 100 |
| 0.02 / 0.05 | 0.01 | 0.069 / 0.052 | 0 of 100 |
| **0.10 / 0.10** | **0.05** | 0.127 / 0.117 | **0 of 100, chosen** |

They picked the row that lost every game, because they selected on entropy (about 0.1, enough randomness left for PPO to explore) and not on strength. msd0110 says in a comment that a similar checkpoint on the 20M line lost all 100 games and overtook its parent "after about 60,000 games". At the 10M line's 25 games per second that is around 40 minutes. The three win rates, 3, 0 and 0, are statistically the same floor, so the table shows a judgement and not an optimum. The same reasoning applied on day one: the 34-submission clone won 10 of 100 against an early submission of theirs, a narrower pool won 82, and they kept the broad pool. The writeup adds that the results "do not establish a causal benefit from teacher diversity".

**Assessment.** This loop is where I would put most of the credit, although no ablation isolates it. It is also the least portable part: it needs public replays from strong rivals, and enough compute that losing 100 to 0 costs you an hour and not a week.

### The network and the hidden-inventory estimator

The policy is an entity transformer: 12 layers, width 256, 8 heads, 10,225,070 parameters, up to 264 tokens (200 farm cells, 40 units, 12 items, 10 market slots, one global token and one for the opponent's estimated stock). Rotary position embeddings apply only between cells and units of the same farm, because distance across two farms means nothing. Both heads decode in one pass: 500 candidates per unit and 1,903 per market slot, over 10 slots. Selling is split into P(product) times P(quantity given product).

The interesting token is the last one. You cannot see the opponent's shed, but you can do their bookkeeping. Every turn a rule-based tracker reads harvests off the board, solves the market balance for the opponent's trades, and attributes any leftover cash to seeds or animals, which leave no trace in the market:

```python
for item in PRODUCTS:
    before_inventory = int(before_observation.get("market", {}).get("inventory", {}).get(item, 0))
    after_inventory = int(after_observation.get("market", {}).get("inventory", {}).get(item, 0))
    joint_effect = after_inventory + drained[item] - before_inventory
    opponent_effect = joint_effect - own_effect[item]
    if item in {"WHEAT", "FERTILIZER"} and opponent_effect < 0:
        opponent_buys[item] = -opponent_effect
    elif opponent_effect > 0:
        opponent_sells[item] = opponent_effect
# ... lines 654-675: update stock, sum sale_revenue and product_buy_cost
fixed_cost = self._public_fixed_cost(before_opponent_farm, after_opponent_farm, end_of_day)
money_delta = float(after_opponent_farm.get("money", 0)) - float(before_opponent_farm.get("money", 0))
purchase_budget = sale_revenue - product_buy_cost - fixed_cost - money_delta
animal_room = max(0, SHED_CAPACITY - round(sum(self.shed.values())))
summary = fixed_purchase_distribution(purchase_budget, animal_room)
ambiguous_budget = summary.explained_budget if summary.solution_count > 1 else 0
self.unresolved_cash = abs(summary.residual) + ambiguous_budget

for crop in CROPS:
    quantity = summary.lower[crop]
    self.seeds[crop] += quantity
    self.seed_uncertainty[crop] += 0.5 * (summary.upper[crop] - summary.lower[crop])
```

Line by line. `joint_effect` is how much the market stock moved once you add back what the town ate (`drained`). Subtract our own trades and what is left is the opponent's. For wheat and fertiliser, which players can buy, a negative remainder is a purchase; for everything else a positive remainder is a sale. The second half repeats the trick with money: sale income, minus purchases, minus visible costs such as hiring and land, minus the actual change in cash, gives a `purchase_budget` that only seeds or animals can explain. `fixed_purchase_distribution` lists the baskets that fit, `summary.lower` is what every basket has in common, and the uncertainty is half the range. (Excerpt from `inventory_tracker.py` in the [MIT dataset](https://www.kaggle.com/datasets/morimo/kaggriculture-final-submission-1st), lines 645 to 653 and 676 to 687.)

![Thirty missing coins drawn as blocks, explained either by three wheat seeds or by one wheat and one carrot; the tracker books one wheat as certain and marks the rest as uncertainty, while 300 missing coins have 172 explanations](/imgs/blogs/kaggle-kaggriculture-solutions-18.webp)

*Two baskets explain 30 missing coins, so one wheat seed is certain. At 300 coins, nothing is, not even the goose.*

A toy version of that last step, runnable:

```python
# Illustrative toy, not the team's code: explain missing cash as purchases.
from itertools import product

PRICES = {"wheat": 10, "carrot": 20, "tomato": 50, "melon": 80,
          "strawberry": 100, "goose": 300, "cow": 400, "sheep": 500}

def explanations(cash):
    """Every basket of seeds and animals that costs exactly `cash`."""
    names = [n for n, p in PRICES.items() if p <= cash]
    ranges = [range(cash // PRICES[n] + 1) for n in names]
    return [dict(zip(names, qty)) for qty in product(*ranges)
            if sum(q * PRICES[n] for n, q in zip(names, qty)) == cash]

for cash in (30, 300):
    baskets = explanations(cash)
    print(f"${cash} missing: {len(baskets)} explanation(s)")
    for n in baskets[0]:
        lo, hi = min(b[n] for b in baskets), max(b[n] for b in baskets)
        if hi:
            print(f"  {n:<10} at least {lo}, at most {hi}, uncertainty {(hi - lo) / 2:.1f}")
```

```console
$30 missing: 2 explanation(s)
  wheat      at least 1, at most 3, uncertainty 1.0
  carrot     at least 0, at most 1, uncertainty 0.5
$300 missing: 172 explanation(s)
  wheat      at least 0, at most 30, uncertainty 15.0
  carrot     at least 0, at most 15, uncertainty 7.5
  tomato     at least 0, at most 6, uncertainty 3.0
  melon      at least 0, at most 3, uncertainty 1.5
  strawberry at least 0, at most 3, uncertainty 1.5
  goose      at least 0, at most 1, uncertainty 0.5
```

The team measured the tracker on 275 game-player pairs from 20 submissions: it gets the exact total for 86.80% of entries. Then they add the caveat most writeups would leave out. Only 13.2% of entries are nonzero, so a tracker that always answers zero also scores 86.8%. On the entries that matter, the mean error is 1.93 items.

**Assessment.** The estimator is elegant and cheap, and passing the uncertainty along with the estimate is the right design. Its effect on win rate was never tested. The same goes for the farm-local rotary embedding. Treat both as sensible choices, not proven gains.

### Sampling a whole crew without collisions

A parallel head has a known flaw: units do not see each other, so three workers may all plant the last seed on the same tile. Autoregressive decoding fixes that by running the network once per unit, which would have ruined self-play throughput. The team ran the network once and made only the *sampling* sequential:

![Three units on one tile: the first plants the last wheat seed, the second sees planting crossed out and waters, the third sees both crossed out and passes](/imgs/blogs/kaggle-kaggriculture-solutions-19.webp)

*The crossed-out rows are the whole mechanism. No second network call happens between the three frames.*

```python
def step(carry: tuple, unit: jax.Array) -> tuple:
    remaining, claims = carry
    animal_place = (structure[None, :] > 0) & (structure[None, :] == structures[:, unit, None])
    groups = jnp.where(animal_place, 9, group[None, :])
    same_tile = (tiles == tiles[:, unit, None]) & (tiles >= 0)
    prior = jnp.arange(MAX_UNITS)[None, :] < unit
    blocked = jnp.any(
        same_tile[:, :, None]
        & prior[:, :, None]
        & (claims[:, :, None] == groups[:, None, :])
        & (groups[:, None, :] >= 0),
        axis=1,
    )
    has_seed = (crop[None, :] < 0) | (remaining[:, jnp.maximum(crop, 0)] > 0)
    effective = base[:, unit] & ~blocked & has_seed
    effective = effective.at[:, UNIT_STEMS.index(("PASS",))].set(True)
    masked = jnp.where(effective[:, mapping], logits[:, unit].astype(jnp.float32), MASKED_LOGIT)
    log_probs = jax.nn.log_softmax(masked, axis=-1)
```

`carry` holds two small states: seeds left and tasks already claimed. For each unit in order, `blocked` marks an action if an earlier unit standing on the same tile claimed the same kind of task, and `has_seed` removes planting when the stock is gone. `base` holds the masks that need no order, such as walking off the board or fertilising for nothing. PASS always stays legal, so the softmax never has an empty menu. The log-probability comes from the masked and renormalised distribution, and the `effective` mask is stored, so PPO recomputes the ratio over the same menu it sampled from. (`sequential_mask.py`, lines 58 to 75, same dataset; the rest of the function samples and updates the two states.)

**Assessment.** This is the piece I would copy first. It costs almost nothing, it removes most of the reason to pay for an autoregressive unit decoder, and it works for any game where conflicts can be written down as rules. What it cannot do is let unit 7 *change its mind* because of unit 3's plan; Farmcore's corrector (section 5) is an attempt at that.

### PPO, and the critic that had to come first

Reward is +1, 0 or -1 at the end, with γ = 1 and GAE λ = 0.97. Clip 0.2, one epoch per rollout, learning rate 5e-5, a Huber value loss, separate entropy coefficients for units and market, and a KL penalty (0.2) to a reference policy that is generally replaced when a candidate wins 70 of 100 games. The base algorithm is in the [PPO post](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo).

The value head gives each seat a score $z_i$ and defines $V_0 = \tanh((z_0 - z_1)/2)$, so $V_1 = -V_0$ by construction, a form borrowed from Isaiah Pressman's [Orbit Wars code](https://github.com/IsaiahPressman/kaggle-orbit-wars). After each cloning phase the head is trained alone while the policy stays frozen. The repo shows how they made that cheap; in pseudocode:

```console
freeze trunk and policy
repeat, up to 100 times:
    play 64 fresh self-play games with the frozen policy
    cache one 256-number summary, the money gap and the clock per state
    V = zero-sum value from the two seats' scores
    targets = GAE(V, final result, gamma = 1, lambda = 0.97)
    walk the 719 steps from LAST to FIRST, one small update each
    keep the best head on 16 held-out games; stop after 8 rounds without gain
```

Because the trunk is frozen, its output can be cached and the head trains on small vectors. Walking backward is the neat detail, and the writeup does not mention it: the last steps learn the result first, so earlier steps bootstrap from something already true. The adopted run stopped after 17 rounds and kept round 9.

A small toy of the value head and the decay it fights:

```python
# Illustrative toy, not M & M & P & Q's code: a zero-sum value head
# and the credit that a terminal reward leaves for early steps.
import math

def zero_sum_value(z_me, z_opp):
    # 2 * softmax([z_me, z_opp])[0] - 1  ==  tanh((z_me - z_opp) / 2)
    p_me = math.exp(z_me) / (math.exp(z_me) + math.exp(z_opp))
    return 2 * p_me - 1

z0, z1 = 1.3, 0.4          # per-seat scores from the shared network
v0, v1 = zero_sum_value(z0, z1), zero_sum_value(z1, z0)
print(f"V(seat 0) = {v0:+.4f}, V(seat 1) = {v1:+.4f}, sum = {v0 + v1:+.4f}")
print(f"tanh form   = {math.tanh((z0 - z1) / 2):+.4f}")

lam = 0.97                 # GAE lambda, gamma = 1, value head untrained (V = 0)
for steps_before_end in (0, 24, 240, 718):
    print(f"terminal reward weight {steps_before_end:>3} steps back: {lam ** steps_before_end:.1e}")
```

```console
V(seat 0) = +0.4219, V(seat 1) = -0.4219, sum = +0.0000
tanh form   = +0.4219
terminal reward weight   0 steps back: 1.0e+00
terminal reward weight  24 steps back: 4.8e-01
terminal reward weight 240 steps back: 6.7e-04
terminal reward weight 718 steps back: 3.2e-10
```

The two values cancel, so the critic can never believe both players are winning. The last line is why an untrained critic teaches the opening nothing.

**Budget.** A Rust port of the environment, checked by replaying identical action sequences against the official one, fed distributed JAX on up to 48 GPUs (30 A30 and 18 A100) at 25 to 26 games per second, updates included. In a comment msd0110 puts the average use lower: about 7 A100 plus 20 A30 for the 10M line, and up to 26 A100 for the 20M line. At peak speed the last 4.27M games alone are about 47 hours.

### The planner, and growing the network

The planner is the other half of the teaching staff. Each dawn it removes random parts of the day's plan and reinserts them (large neighbourhood search inside simulated annealing), over worker routes, hires and land purchases. A dynamic programme per cell proposes what that cell will do on later days, but it only generates and ranks candidates. Complete plans are scored by a farm-wide market simulation, because adding up per-cell values forgets that selling everything depresses the price. A first version came from ChatGPT. The planner held public 1st place by itself between September 8 and 15, in two versions scoring about 2,990 and 3,150, and it used all four plots when few teams did. That is what made it a good teacher: it knew something the replays did not.

[Net2Net](https://arxiv.org/abs/1511.05641) growth from 6 to 12 layers starts the bigger network with identical outputs. The 20M line reached 1st with 3,197.1 without any extra PPO, but some expanded models got *weaker* under continued PPO despite that identical start. A model of about 30M ran with too little margin at start-up. The finals came from the 10M line.

### Final A against Final B: what decided first place

Rules A to H came late. A and B sell shed overflow at night and liquidate at the end; C to G resolve duplicate actions on a cell, drop plantings beyond the seed stock, drop fertilising and care that do nothing, and drop moves off the board; H hands day 29 to the planner.

- **Final A** applies them at inference, on a network that never saw them.
- **Final B** trains with them for 140 more updates. C to G become action masks. A and B are forced overrides: the rule replaces the sampled order, and the overridden factors are left out of both the old and the new log-probability, so PPO is not credited or blamed for a choice it did not make. H is dropped, because after one more day of training the planner's last day hurt instead of helping.

![Two by two heatmap of win rates: MMPQ Final A against Victor's two submissions at 81.0% and 41.9%, Final B at 90.7% and 61.1%](/imgs/blogs/kaggle-kaggriculture-solutions-5.webp)

*Read the right column. It holds 532 and 632 games, and it is the difference between finishing second and finishing first.*

Against Victor's stronger agent, Final A went 223 to 309 (41.9%, standard error 2.1 points) and Final B 386 to 246 (61.1%, 1.9). The gap of 19 points is far outside noise. The team's reading: "we likely would have finished 2nd if we had submitted only Final A."

**Assessment.** The gap is real; its cause is not isolated. Final B had the rules in training, about 750,000 more games *and* no planner on the last day, all at once, and the repo itself makes "no new strength or ablation claim" for individual rules. Final A is only said to have "beat the same model without corrections", with no number. I believe the explanation that a policy which trains with its rules learns to exploit them, and itwastony (8th) offers a supporting measurement, but this table alone does not prove it.

**What they tried that failed.** PPO alone never learned the fourth plot. A network that made 30 daily decisions and left execution to a heuristic never matched the others. Coding agents wrote most of the code unreviewed, and once reported a near-top policy that "grew only strawberries and used no livestock", after which every report had to include an example game. And releasing a strong candidate early was costly: within a day or two similar-looking agents appeared, and the candidate had a losing record against them. The team did not verify copying, but it held its last work back.

## 5. Runners-up and the best contrasting approach

### 2nd: Victor @ Tufa Labs, a clone, a short PPO and a wheat trade

Victor Mercklé's [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/trading-clutch-no-b200) comes with about 1,500 lines of readable [code](https://github.com/vmerckle/kaggriculture) (CC BY 4.0) and [weights](https://www.kaggle.com/models/vmerckle/kaggriculture-2nd-place).

**The recipe.** The network is a 37.2M encoder-decoder. The encoder reads 217 tokens (a summary, 200 tiles, 16 workers); the decoder writes the hour's 26 actions one at a time, market first. A learned **team embedding** says which of 23 cloned teams to imitate; it starts at zero, so every team begins as the average player and drifts away from it, and it is hidden for 10% of rows. At export the chosen team's vector is folded into a bias, so the shipped player is an ordinary network. Data: 22,000 games of the top 23 teams, ending 15 hours before the deadline, with wins from the newest day listed four times.

| Step | Setting | Time on one RTX 5090 |
| --- | --- | --- |
| Clone 23 teams | about 110,000 updates of 1,792 positions | 25 h |
| Fine-tune on the top team's two newest submissions | 600 updates | 1 min |
| PPO against seven frozen copies of the fine-tuned clone | 15 rounds of 688 games | 2 h 10 min |

That recipe is often quoted as the cost of 2nd place, "30 RTX 5090 hours", about 10 dollars. Victor is careful to say it is a simplification found afterwards that "reaches the same performance"; the submitted weights "went through many complex steps", and no evaluation of the simple recipe is published.

The PPO differs from everyone else's in its reward: the *change in the money gap* every hour, with γ = λ = 1, so it optimises margin and not wins. The critic is not cold either, since cloning already trained a value head to predict the final margin. And up to a quarter of the games replay the exact seed, seat and opponent of a recent loss, a cheap way to spend games where they teach something.

**The wheat trade.** What made the headlines is 70 lines of rules. Town shops eat wheat every fourth hour, and the engine runs the market *before* the shops eat. So buy wheat just before, let the shops empty the market, and sell it back an hour later at a higher price:

![Ten wheat units bought at 23 and 24 coins, the shops eat four, and the ten units are sold at 25, 24 and 23 for a profit of 8 coins; three real rounds made plus 36, minus 23 and plus 19](/imgs/blogs/kaggle-kaggriculture-solutions-20.webp)

*The left part is the writeup's schematic round, worth 8 coins. The right part shows what happens against a real rival, who can sell into your raised price first.*

```python
def wheat(action, obs, state):
    floating = int(state.get("wheat_float", 0))
    if floating > 0:
        if len(action["market"]) >= N_MARKET:
            del action["market"][N_MARKET - 1]
        action["market"].append(["SELL", "WHEAT", floating])
        state.update(wheat_float=0, wheat_principal=0)
        return

    step = int(obs["step"])
    if step < 288 or step >= 716 or step % 4 or step % 24 == 0 or len(action["market"]) >= N_MARKET - 1:
        return
    farm = obs["farms"][int(obs["player"])]
    if float(farm.get("money", 0.0)) <= 6000:
        return
    if any(order and order[0] in ("BUY_PRODUCT", "BUY_ANIMAL") for order in action["market"]):
        return
    # ... lines 304-341: count shed stock, reserve room for cargo arriving next hour
    qty = min(100, max(0, SHED_CAPACITY - total - reserve))
    if not qty:
        return
    # ... lines 345-351: add this hour's own wheat sales to the market stock
    cost = sum(engine.market_price("WHEAT", inventory - n) for n in range(1, qty + 1))
    if float(farm.get("money", 0.0)) < cost + 3000:
        return
    action["market"].append(["BUY_PRODUCT", "WHEAT", qty])
    state.update(wheat_float=qty, wheat_principal=cost)
```

Read it from the top. If wheat was bought last hour, sell exactly that much now and stop, giving up the tenth market order if the list is full. Otherwise trade only from day 12, only on an hour the shops eat, only with more than 6,000 coins, and never when the network itself wants to buy goods or animals. `cost` prices every unit with the engine's own formula, and 3,000 coins must remain after it. The buy goes last in the list, so the hour's own sales run first. That allows at most 89 round trips per game. (Source: [rules.py](https://github.com/vmerckle/kaggriculture/blob/bd74cfa32e0a364467e1601b415061375e6427a8/rules.py#L285-L356), CC BY 4.0, shortened.)

Notice what is absent: the routine never looks at the opponent. It trades against a public timetable. A second function, `wheat_view`, hides the trade from the network. While wheat is held, the observation is edited so that the wheat is gone, the money is back and the price is restored. A cloned policy never saw a teacher with 100 borrowed wheat in the shed, so it is shown a familiar farm instead.

![Bars with standard errors: Victor's submission without wheat trading won 19.0% and 9.3% against the two first-place finals, the one with trading won 58.1% and 38.9%](/imgs/blogs/kaggle-kaggriculture-solutions-21.webp)

*Two submissions, four match-ups. The 9.3% rests on four wins in 43 games, so take its height loosely and its whisker seriously.*

Victor values the trade at 700 coins per game, selling the end-of-day overflow at 350 to 800 "depending on the network", and walking workers to the shed at the end at 30 to 180. In games of about 100,000 coins where most margins are small, 700 coins moved the win rate against the eventual winner by 30 points or more.

He kept trading out of every RL run on purpose. Self-play gets stuck on such games: "You might waste many GPU hours just trying to sell wheat right before your opponent" for a gain of ten dollars, he writes, "instead of just producing more tomatoes", and they cycle (A beats B beats C beats A). He submitted it at the last moment because the strategy is "very exploitable", except when you are the only one doing it.

**Assessment.** The network got Victor to the top group and the trade got him to 2nd. The trade is an arbitrage on a predictable demand shock, and it decays as soon as others join: Kefei Yan's agent (section 7) runs the same trade, gained 616 coins per game over 1,504 replays, and lost 3,000 to 11,000 per game to rivals who traded first. The evidence is strong in sample size (six standard errors or more) but comes from ladder games, and the writeup does not say whether anything else differed between the two submissions. What transfers is the masking trick: when you bolt a rule onto a learned policy, hide the rule's side effects from the policy.

### 3rd: DSM, the most measured RL pipeline

DSM's [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-3rd-place-dsm-solution) and [code](https://github.com/seven320/kaggriculture-3rd-place-solution) (CC BY 4.0, [weights here](https://www.kaggle.com/datasets/denden12/kaggriculture-dsm-3rd-place-weights)) are the reference for anyone running PPO on a game like this, because they publish the dead ends in order.

**Engines first.** A C++ engine, built on nikital7's [speed-up notebook](https://www.kaggle.com/code/nikital7/4000x-environment-speedup-kaggriculture), matches official traces at about 12,000 times the official Python; a Rust port runs about 29,800 games per second on 8 threads. Exactness needed CPython's random generator and Python's dict insertion order, which "decides which items remain when the barn overflows". Teacher games were kept only if replaying them reproduced the official final balance.

**Model size, measured.** 290 games per size, cloning only:

| Parameters | 1.0M | 2.8M | 10.4M | 27.8M | 36.2M | 66.3M |
| --- | --- | --- | --- | --- | --- | --- |
| Win rate | 0.128 | 0.203 | 0.593 | 0.617 | not played | not played |
| Held-out loss | 2.078 | 2.048 | 1.917 | 1.909 | overfit | diverged |

The jump is from 2.8M to 10.4M. The step from 0.593 to 0.617 is 0.6 standard errors, which is nothing. They shipped 10,441,973 parameters (6 layers, width 320, 266 tokens) at 0.110 to 0.117 s per step. One gap remains: sizes were never compared *after* PPO, and KawattaTaido (10th) found that this is exactly where width starts to pay.

**The debugging chain.** This is the best page any team published:

| Tried | Result | Diagnosis |
| --- | --- | --- |
| PPO on a script's market layer or daily plan | changed no decision | too little to control |
| PPO on the whole network, one ratio per step | flat for 25 updates | product of 31 ratios leaves the clip window |
| Value head on the shared trunk | policy broke after 5 value-only updates | value gradients rewrite the policy |
| Separate critic, γ = 0.999 | stable, no gain | the result reaches 89 of 720 steps |
| γ = 1 | critic worse than guessing | too few games: explained variance -0.37 at 200 games, +0.27 at 3,200 |
| **Critic pre-warmed on 3,200 games** | **league win rate 0.359 to 0.542** | the first real gain |

![Left: the critic's explained variance rises from minus 0.37 on 200 games to plus 0.27 on 3,200. Right: league win rate rises from 0.359 to 0.542. Below, the five attempts in order](/imgs/blogs/kaggle-kaggriculture-solutions-23.webp)

*The left panel comes first in time. The right panel only moved after the red bar turned green.*

Two of those steps deserve a closer look. First, the ratio. A step contains 31 decisions (20 units, 11 market slots), and standard PPO multiplies their probability ratios:

![Thirty-one decisions each changed by one percent multiply to a ratio of 1.36, outside the clip window of 0.8 to 1.2, while each single decision stays well inside](/imgs/blogs/kaggle-kaggriculture-solutions-22.webp)

*No green cell did anything wrong. The red one is what PPO sees when it looks at the whole step.*

```python
a = A[idx]
if FACT:
    r = torch.exp((per - PER0[idx]).clamp(-20, 20)); aa = a.unsqueeze(1)
    term = torch.min(r * aa, r.clamp(1 - CLIP, 1 + CLIP) * aa) * pmask
    pl = -(term.sum(1) / pmask.sum(1).clamp(min=1)).mean()
    ratio = r[pmask.bool()]; clipfrac = float(((r - 1).abs() > CLIP)[pmask.bool()].float().mean())
else:
    ratio = torch.exp(lp - LP0[idx])
    pl = -torch.min(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a).mean()
    clipfrac = float(((ratio - 1).abs() > CLIP).float().mean())
```

`per` holds 31 log-probabilities per step. In the `if` branch each gets its own ratio `r`, its own clip and its own surrogate term; `pmask` removes dead units and slots after STOP; the sum is divided by the number of live decisions, so a busy step does not count for more. `aa` is the same advantage for all 31: only the ratio is factored, not the credit. The `else` branch is textbook PPO on the joint probability. (Source: [ppo_tf.py](https://github.com/seven320/kaggriculture-3rd-place-solution/blob/91bacb766bfae700f4d9dd9de38eb98a75bb9777/training/kit/bc/ppo_tf.py#L271-L280), CC BY 4.0.)

A toy shows how fast the joint version breaks when each decision drifts a little at random:

```python
# Illustrative toy, not DSM's code: which decisions still get a PPO gradient?
import math, random
random.seed(0)
CLIP, N, TRIALS = 0.2, 31, 20_000

for sigma in (0.005, 0.02, 0.05, 0.10):
    joint_out = single_out = 0
    for _ in range(TRIALS):
        logr = [random.gauss(0, sigma) for _ in range(N)]   # per-decision log ratios
        joint_out += abs(math.exp(sum(logr)) - 1) > CLIP
        single_out += sum(abs(math.exp(x) - 1) > CLIP for x in logr)
    print(f"drift {sigma:.3f}: whole step outside clip {joint_out / TRIALS:6.1%}, "
          f"single decision outside clip {single_out / (TRIALS * N):6.1%}")
print(f"same-direction drift that fills the clip: {1.2 ** (1 / N) - 1:.2%} per decision")
```

```console
drift 0.005: whole step outside clip   0.0%, single decision outside clip   0.0%
drift 0.020: whole step outside clip   7.1%, single decision outside clip   0.0%
drift 0.050: whole step outside clip  46.8%, single decision outside clip   0.0%
drift 0.100: whole step outside clip  72.2%, single decision outside clip   4.7%
same-direction drift that fills the clip: 0.59% per decision
```

With 5% drift per decision, nearly half of all steps fall outside the window although no single decision does.

Second, the critic. The team first measured explained variance against GAE returns and got a healthy 0.92. That number is circular, since those returns are built from the critic's own predictions. Measured against the real outcome, the critic knew nothing. After pre-warming they added an **antisymmetric critic**, $V = \frac{1}{2}(v(o) - v(o'))$, a separate network that scores both seats' views and takes half the difference, so swapping seats flips the sign. The writeup's summary credits 0.359 to 0.542 to pre-warming, per-decision clipping and the antisymmetric critic together, but its own timeline attaches the jump to the pre-warmed run and lists the antisymmetric critic as the next step. No separate number for that critic exists.

**Scale.** 395 runs, 1,883 promoted generations, an estimated 20.1 billion positions, about 17,400 A100-hours on up to 23 A100s, with the final run not included. Opponents were 8 recent generations, strong past policies and clones of rivals, sampled by how often they won. The code comments temper the 1,883: early gates used 64 games and promoted runs that a 384-game league later scored at 0.479 and 0.495. They moved to 192-game gates and averaged over past generations.

**Post-processing, with intervals.** On the final policy, 7 opponents, 128 seeds, both seats, so 1,792 games per row:

| Agent | Wins | Win rate | Step, with 95% interval |
| --- | --- | --- | --- |
| Policy with two older rules (sell excess stock, buy 4th plot) | 1,330 | 74.2% | |
| + drop useless moves, sell overflow, plan last day | 1,419 | 79.2% | +4.99 [3.04, 6.95] |
| + sell from the barn at hour 23 | 1,428 | 79.7% | +0.47 [-0.17, 1.17] |
| + MELON16: top up to 3 melon seeds on day 16 | 1,574 | 87.8% | +8.15 [5.36, 10.94] |
| + replant melons (their second submission) | 1,544 | 86.2% | -1.67 [-4.07, 0.73] |

![Forest plot of the melon rule's gain against seven opponents, from plus 16 points to plus 2.7 points; three intervals exclude zero and four do not](/imgs/blogs/kaggle-kaggriculture-solutions-24.webp)

*The average is solid. It is carried by three of the seven opponents, and all seven are the team's own agents.*

**Assessment.** The melon rule was a patch against the metagame: on September 29 DSM lost all 33 games to the leader's new submission, and a ledger comparison pointed at late melons. It is not a free bolt-on, because the policy had already been *trained* with melon top-ups written into its action list. A related detail matters to anyone who edits a policy's actions during training: DSM records the edited action as the policy's own, and found that recording the original instead gave 0.495 over 3,072 games, no learning at all. What transfers best is the order of debugging. Check your critic against outcomes before you touch anything else. The 17,400 A100-hours do not transfer.

**What failed**, with numbers: re-cloning a PPO network (0.198 against the original), distilling into a new action mask (0.301), turning off the KL penalty late (0.396), a reward for buying plots (it wrecked the critic), and replacing idle moves with "best work" by rule (about 2,000 coins per game lost). The first is a striking contrast with the winners, who built their method on exactly that move. My reading is that the difference is patience: DSM reports the re-cloned network as it was, and M & M & P & Q gave theirs four million more games.

### 4th: Farmcore, the best contrasting approach

When RL wins, the useful contrast is the best pure imitator, and Farmcore's [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/farmcore-a-one-pass-transformer-trained-on-what-t) ([code](https://github.com/B3tMy3x/farmcore-kaggriculture), CC BY 4.0) is the most instructive document of the competition. No RL, no search, and about **5.5 A100-hours** for the final model. That figure leaves out 32 submissions' worth of experiments and about 19,000 evaluation games, but DSM's RL runs used about 3,000 times as much.

**Clone what executed.** The engine fills a market order one unit at a time and silently drops the rest when the shed is empty or the cash runs out. Strong players lean on this and over-order. One had 30% of its requested sells filled, two others about 2%, and the first teacher "never executed 87% of its requested goods purchases". A clone trained on the log learns those empty wishes.

![Top: an illustrative turn with 10 milk and 40 wheat ordered but only 3 milk sold. Bottom: 3, 12 and 23 games won out of 24 for raw orders, executed labels, and executed labels plus feed guard](/imgs/blogs/kaggle-kaggriculture-solutions-25.webp)

*Same teacher, same network. Going from the first row of squares to the second needs a full replay of every game, because what executed is not written anywhere in the log.*

```python
    def cu(op, item, price, farm, private, market, *a, **k):
        ok = cu0(op, item, price, farm, private, market, *a, **k)
        if ok:
            cur["c"][who(farm)][(op, item)] += 1
        return ok
    # ... lines 735-747: the same wrapper for hiring and land
    def pm(state, env):
        cur["farms"] = state[0].observation.farms
        return pm0(state, env)

    K._commit_unit, K._process_market, K._do_hire, K._do_buy_land = cu, pm, dh, dl
    try:
        env = make("kaggriculture", configuration=cfg, debug=False)
        env.reset()
        out = [None]
        for t in range(1, len(steps)):
            cur["c"] = (_c.Counter(), _c.Counter())
            env.step([steps[t][q].get("action") for q in (0, 1)])
            out.append(cur["c"])
            for q in (0, 1):
                want = (steps[t][q].get("observation") or {}).get("farms")
                if want and env.state[q].observation["farms"][q]["money"] != want[q]["money"]:
                    raise RuntimeError(f"replay did not reproduce at step {t}")
    finally:
        K._commit_unit, K._process_market, K._do_hire, K._do_buy_land = cu0, pm0, dh0, dl0
    return out
```

`cu` wraps the engine's own commit function, which returns False when a unit cannot be bought or sold, so only real trades are counted. `pm` saves the live farm objects first, so `who(farm)` can tell the players apart. The four engine functions are swapped for their wrapped versions, the recorded actions of both players are replayed, and the money is compared at every step for both seats. One mismatch raises an error and the game is discarded. `finally` puts the original engine back. (Source: [bc_train.py](https://github.com/B3tMy3x/farmcore-kaggriculture/blob/d9161d96dec23718f00884c862c3e35b952abf0c/experiments/net/bc_train.py#L730-L767), shortened.) The input features are rebuilt from the same replay, so training and play see the same quantities.

Winning 3, then 12, then 23 of 24 games is a small sample with a large effect: Fisher's exact test gives about 0.01 for the first step and below 0.001 for the second. The second step is the **feed guard**, which buys exactly enough wheat for animals not yet fed today. The teacher always fed animals its own wheat, so its games contain no hungry herd beside an empty shed. The clone reached that state, froze, and lost the herd. This is the classic covariate shift of cloning, covered in the [offline RL post](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets). A detail found in the packaging script: the guard belonged to that earlier clone, and the final submission ships with only two rules, sell the night overflow and sell everything on the last turn.

**One pass plus a corrector.** A 9-block transformer drafts the whole turn at once; a 6-layer corrector then reads the draft as soft probabilities, over 42 decision tokens, and the same heads decide again. Without it, money falls from about 100,000 to about 14,000 coins and all 48 paired games are lost. The team then dissected its own idea and found that it does not do what they built it for. Two workers picking the same target happens as often after the corrector (0.086 per turn) as before (0.088). Instead it changes the target of 25% of units and the market orders in 74% of turns, mostly by closing sell gates: 32% are open in the draft, 14% in the final turn. The draft, they conclude, is a feature map and not a weaker policy. So "minus 86,000 coins without it" measures an untrained output, not the value of a second look. I have rarely seen a team explain away its own headline ablation like that.

**Everything else they measured** (money per game, paired seeds):

| Change | Effect | Games won |
| --- | --- | --- |
| Pretrain on 67 submissions, then fine-tune on one team | +9,200 | 89 of 96 |
| Logit adjustment for rare actions | +3,173 | 44 of 48 |
| Thresholds instead of sampling for market gates | +1,082 | 68 of 96 |
| Board tiles fed to the corrector as tokens | -30,222 | 9 of 48 |
| Previous action as an input | about -25,000 for one teacher | not given |
| Night overflow sale | about +500 | not given |
| Best PPO run | +1,300 | 64 of 96 |
| Sort sales by price (after the deadline) | +216 ± 189 | 69% of 48 |

![Money gain of eight weight averages: 3.8, 3.3 and 2.1 thousand for mixes with one partner, about 1.0 thousand when that partner is retrained, minus 1.6 thousand when a second-place fine-tune is added](/imgs/blogs/kaggle-kaggriculture-solutions-26.webp)

*The amber bars are the honest ones: same recipe, new seeds, a third of the gain.*

Weight averaging shows how a lucky seed looks. The first average of two fine-tunes gained 3,300 coins. Retraining the partner with two new seeds gave 900 and 1,100, so the team reports "reliably about" 1,000.

**Imitation against RL.** Fine-tuning gave 9,200 coins for 1.2 A100-hours, and the best PPO run 1,300 for about 2.8. That is about 16 times more per hour, although the baselines differ and pretraining is not charged; their own phrasing is that data and pretraining "paid at least ten times more". Their longest PPO run, about 30 A100-hours, was still 14,000 coins behind the relabelled clone. One measurement explains it: the PPO gradients from two halves of a 128-game batch had a cosine similarity of 0.06, so almost all of each update was noise.

The ladder shows the ceiling. Farmcore's final agent won 0 of 10 games against M & M & P & Q (the team it cloned), 18% of 68 against 2nd, 38% of 216 against 3rd, and was about even with 5th and 6th.

**Assessment.** The label repair is the most transferable idea in the whole competition: whenever a log records requests and a system decides outcomes, train on outcomes. It matters in proportion to how much the teacher over-orders, and some top players filled 78 to 100% of their orders, so expect less there. The label format also explains the weakness the team found after the deadline. Counting executed units throws away the *position* of an order in the list, the engine fills slot by slot, and listing a contested item later cost them an estimated 390 to 560 coins per game against the top three. Pure imitation is cheap and hits a wall at the height of its teacher.

## 6. The rest of the top ten

### 5th: 有辣条有权, "It's SFT all the way down"

The [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/its-sft-all-the-way-down) is short; the [MIT-licensed repo](https://github.com/definitelynotrussellkirk-bit/kaggriculture-sft) is a small book. It treats a turn like a sentence: "This game doesn't seem that different from writing a paragraph in a very specific style."

**Two models were submitted.** The one that set the placing has 54.6M parameters (10 encoder and 8 decoder blocks) and took more than 41 hours of logged training, most of it on one RTX 4090. It writes worker commands, then orders, then STOP, token by token, and before each worker decides, the commands of earlier workers are replayed through the engine's unit logic so the query sees the updated farm. The second, a 7.25M graph network with recurrent memory, went from random weights to its first upload in 4.7 hours. In a paired test an early version of the small model won 35 of 64 games against an earlier 54.6M upload: a tie at an eighth of the size.

**Never imitate a losing action.** Only winning seats supply action targets. Through September 30 the pool narrowed: first broad buckets reaching back to September 3, and for the last 200 of 46,480 updates only 404 seats.

![The 404 seats of the final pool against their share of training draws: 105 wins of the leading team take 71.8 percent, three seats that beat it take 8.2 percent](/imgs/blogs/kaggle-kaggriculture-solutions-27.webp)

*Follow the thin amber sliver from top to bottom. Three games are 0.7% of the pool and 8.2% of what the model sees.*

Training on that pool was the best-measured gain of the project. Against its own version from just before, the model won 59% of paired games after 40 updates (interval 46 to 73, unclear), 92% after 120 (84 to 100) and 91% after 200. The big model then got a "sprinkle" of 4 updates on the five newest wins of the leader, and the small one a "wash" of 300 updates on the 404-seat pool.

**Fair dice.** The engine draws one weed roll per empty tile and then the shop, from the same stream, so planting one more tile changes which shop opens. Two agents on "the same seed" then face different towns. The fix is six lines:

```python
def shop_index(seed, day, n) -> int:
    """Index into sorted(SHOPS) for the unlock at dusk ``day``; depends on nothing else."""
    seed, day, n = (operator.index(v) for v in (seed, day, n))
    if n <= 0:
        raise ValueError("no shops to draw from")
    return _u64("shop", seed, day) % n
```

![Official engine: a sixth weed roll takes the draw meant for the shop, so a different shop opens. Test engine: the shop is a hash of seed and day and stays the same](/imgs/blogs/kaggle-kaggriculture-solutions-28.webp)

*In the top half the red shop appears only because one more tile was empty. In the bottom half it cannot.*

The shop index is a hash of the seed and the day and of nothing the players do. Each draw keeps its probability; only the accidental coupling disappears. (Source: [crn_rng.py](https://github.com/definitelynotrussellkirk-bit/kaggriculture-sft/blob/0d1b3c91f4d5097461b03f67351691d7bb83df5b/code/evaluation/crn_rng.py#L83-L88), MIT.)

**Ablation with a surprise.** They zeroed input groups at fixed weights and measured the loss in bits per step. Crop and timing gaps cost 0.278 when removed and two past boards 0.255. Removing the worker prefix, the state after earlier workers' commands, which the author calls the step that made it work, *improved* the loss by 0.040 ± 0.020. Zeroing is not retraining, and loss is not strength, so this does not refute the design, but it does not support it either. A related finding: training on the pool at a high learning rate raised the model's surprise on unseen games of the leader from 2.64 to 12.95 while it kept winning. They shipped by surprise, and the author's note says that by games the other checkpoint "was at least as good".

**Assessment.** The gain comes from choosing the teacher and the day, not from the architecture; the tie between the two sizes says so. The evaluation engine is the piece to steal. The fragile side: 131 of the 404 seats had been validation or held-out games, so late validation numbers are void, and "beats its former self" says little about the field. The final agents also carry four hand rules (land, planting, dusk sales, last-turn salvage), so "SFT all the way down" is almost true.

### 6th: CDE, freeze the opening, train the rest

CDE's [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/6th-place-write-up) splits the season in time. There is no public code.

![A 720-step timeline: steps 0 to 263 played by a frozen BC opening, steps 264 to 719 by a PPO policy, with 22nd place using the same cut](/imgs/blogs/kaggle-kaggriculture-solutions-11.webp)

*The switch at step 264 is the design: PPO never sees the opening, so it cannot forget it.*

A 2.2M-parameter cloned policy (469 tokens, width 128, four turns of action history) plays days 1 to 11 greedily. Its end states *and recent histories* are stored in a bank, and PPO trains a second copy of the weights from day 12 on, starting from that bank. An earlier version switched at day 18. Both copies also read a **reference tape**, the recorded actions of one typical game of the cloned bot at the current turn, as an input they are "not forced to replay"; a team comment says the idea is to capture the bot's "default" strategy. PPO uses γ = λ = 1, a critic that sees both players' private stock, a learning rate of 6e-6 and rollouts of about 5.2M samples. Of the retained trajectories 90% come from self-play and 10% from games against a frozen copy, refreshed every 250M steps. A self-play game yields two trajectories, so by games the split is about 82 to 18.

![The reward against final margin: a jump from minus 0.5 to plus 0.5 at zero, then a curve that reaches 0.881 at a lead of 2,000 coins and flattens](/imgs/blogs/kaggle-kaggriculture-solutions-29.webp)

*The jump is as tall as both curved parts together. The curve still slopes near zero, which is where most games are decided.*

The reward is $r = \frac{1}{2}\,\text{sign}(m) + \frac{1}{2}\tanh(m/2000)$ on the final margin $m$. The first half says win. The second gives close games a gradient: a loss by 200 is a little better than a loss by 2,000. Compare itwastony below, whose margin bonus saturates far later and went wrong.

**Assessment.** The split cuts 264 of 720 steps from each rollout (37%), starts training from healthy farms, and makes the opening impossible to unlearn, which is the failure M & M & P & Q spent whole cloning phases repairing. The price is that PPO cannot repair the opening either, and a rival who disrupts days 1 to 11 may push the second policy into states its bank never held. All of that is reasoning, because CDE publishes no win rates, no hours and no comparison with an unsplit agent. The state bank does transfer: 22nd place used the same day-12 cut to train on a single RTX 5070 Ti.

### 7th: DECEM, cloning plus two rules

DECEM spent seven weeks on heuristics and the last nine days on cloning ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/7th-place-my-solution-only-behavior-cloning-t), [code](https://github.com/Decem-Y/kaggriculture-bc), [weights](https://www.kaggle.com/datasets/zy1343930734/kaggriculture-decem-final-agents)).

The 8.2M model is conditioned on **team, date and whether that seat won**. In play it is asked for the strongest team, the newest date, won = 1. Training has three stages on one RTX 5090:

| Stage | Data | Time |
| --- | --- | --- |
| Pretrain | 10,150 games, all teams, recent days weighted more | 51 min |
| Fine-tune | the last day only | 7 min |
| Specialist | 645 games of the leader's six newest versions | 3 min |

That is 61 minutes for the final recipe, not counting data preparation and evaluation, "where most of my time went". The two finals differ only in specialist data: the one that included a version released on the last day scored higher.

Each unit first picks a task and a target tile (where it is going and why, read from its later actions that day), then a raw action. Only the raw action reaches the engine, and the move is summed over the 8 most likely plans instead of following the single best one. If the best plan (0.4) says north and two others (0.3 each) say east, it goes east.

**The accumulator.** Greedy decoding has a blind spot for rare actions with uncertain timing:

![Five steps with a 0.2 chance of buying land: the most likely choice is no every time, while a running total fills to 1.0 and buys at step five](/imgs/blogs/kaggle-kaggriculture-solutions-30.webp)

*Read the red row, then the filling tank. The teacher buys once in these five steps; only the tank gets that right.*

```python
def _take(self, key, idx, eq, am, cap=None):
    """q = max(argmax, floor(accumulated E[q])): sharp decisions follow the argmax, rare events whose timing the
    model spreads over many steps are realised by the accumulator."""
    acc = self.acc[key]
    acc[idx] += eq
    if cap is not None:
        acc[idx] = min(acc[idx], cap)
    q = max(int(am), int(acc[idx]))
    if cap is not None:
        q = min(q, int(cap))
    acc[idx] = max(0.0, acc[idx] - q)
    return q
```

`eq` is the average quantity the model predicts, `am` its single most likely quantity. The total `acc` collects the averages; the order is whichever is larger, the likely quantity or the whole part of the total; then the ordered amount is subtracted. Sharp decisions pass straight through and blurred ones happen once, a little late. (Source: [policy.py](https://github.com/Decem-Y/kaggriculture-bc/blob/aee439423f1d714ae4a0e24487900883ead04e3f/src/policy.py#L237-L248), CC BY 4.0.) The writeup gives no isolated number, but 19th place credits a similar trick, together with a later refinement, with 15,000 to 20,000 coins per game on its first clone.

![A shed at 92 of 100 items with three units bringing 19 more; a rule sells the 11 excess items before night](/imgs/blogs/kaggle-kaggriculture-solutions-12.webp)

*The numbers are illustrative; the rule is real and worth about 300 coins a game.*

Two guards sit on top: sell what will not fit in the shed tonight, and empty backpacks on the last day. On 61 forks of lost ladder games, replayed to day 8 and then played on, they "turned 6 losses into wins and no wins into losses". The opponent there is a recording that cannot react, and the games were all losses, so the test could hardly show harm.

**Why he stopped RL.** Evolution strategies on the conditioning vector gained 1,400 coins in a clone league and about 800 in real games; PPO on the same vector about 1,000. Both were submitted. But in losses to the three strongest teams the median margin was about 4,700 coins and only 12 to 15% were within 2,000, so 1,000 coins would flip "maybe one loss in seven", while following the leader's newest version every day was worth more.

**Assessment.** Speed is the strategy: an hour of training means the clone can be refreshed the same day the teacher improves. The post-deadline record shows both sides of it. Against 5th and 6th he won 54.5% and 52.0%, even within noise; against 1st, the team he cloned, 0 of 15.

### 8th: itwastony, re-clone then a short league

The [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-8th-place-solution) and [repo](https://github.com/itwastony/kaggriculture-8th-place) (CC BY 4.0) run in "lines": clone the newest top-team seats, then a short asynchronous PPO league.

**Intentions, not footsteps.** Half of recorded unit actions are single moves. A clone that predicts them reaches "95.5% top-1 accuracy" and earns 20 to 670 coins against about 140,000 for its teacher, because one wrong step puts it on a tile the teacher never stood on. So each unit chooses one of 5,600 (tile, operation) pairs, and a plain executor walks there. The label for a walking unit is found by looking ahead:

```python
op = engine_to_op(u)
if op is not None:
    lab.append((S.tile_id(*p), op))
    continue
# movement: target = end of the shortest-path segment from p (the turning point) or the tile of this
# unit's next non-move operation on the same day, if it comes before the turning point
tgt, top = None, S.OP_ID["STAY"]
last = p
for t2 in range(t + 1, T):
    if day_of[t2] != day_of[t]:
        break
    o2, a2 = traj[t2]
    pos2 = unit_positions(o2)
    if i >= len(pos2):
        break
    q = pos2[i]
    if abs(q[0] - p[0]) + abs(q[1] - p[1]) != t2 - t:  # the path stopped being shortest
        tgt = S.tile_id(*last)
        break
    last = q
    ua2 = [a2.get("farmer") or ["PASS"]] + list(a2.get("hands") or [])
    u2 = ua2[i] if i < len(ua2) else ["PASS"]
    op2 = engine_to_op(u2)
    if op2 is not None:
        tgt, top = S.tile_id(*q), op2
        break
```

A real action is its own label. For a step, the loop scans forward within the same day until the unit does something, and that tile and operation become the label. If the path stops being a shortest path, the unit was not heading there, and the last tile that still fits becomes the target. The future is used only for labels, never as input. (Source: [act.py](https://github.com/itwastony/kaggriculture-8th-place/blob/3289ce8f233f025f774540990872b521c4488990/rl/act.py#L288-L313), abridged from the surrounding function.)

Better labels did not finish the job. The re-labelled clone still won only 26 to 33% against 20 held-out scripted bots. "BC alone was not enough"; RL turned the fragile clone into a competitor.

![Win rate over self-play iterations after re-cloning: from 0.2 to 0.7 against its own RL parent and an older agent, and from 0.4 to 0.9 against its cloned start](/imgs/blogs/kaggle-kaggriculture-solutions-31.webp)

*Every line starts below the dashed level line. Re-cloning is an investment that is repaid after about 50 iterations.*

This is the winners' loop at a smaller scale, with the same dip. What each re-clone buys is a fresh teacher: switching from his own script to DSM and M & M & P & Q took the live rating from 1,440 to 1,680 up to about 2,900, by far the largest step he reports, though the RL recipe changed at the same time.

**Laziness.** The reward was $\text{sign}(d) + 0.15 \cdot \text{clip}(d/30000)$, with $d$ the final margin.

![Bank against an idle opponent falling from 152.6k at iteration 60 to 11.8k at iteration 420, while bank against a scripted bot slips only from 104.9k to 96.7k](/imgs/blogs/kaggle-kaggriculture-solutions-13.webp)

*The falling line is an agent learning that a comfortable lead is enough. The nearly flat one shows how little an ordinary benchmark noticed.*

Once a lead passes 30,000 coins, farming earns nothing more, so the agent stopped farming against weak opponents: classic [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law). The reward was not alone to blame, since that run also had an entropy bonus and a fading KL penalty. Setting the bonus to zero and keeping a KL floor "only slowed the decline". Money against an idle opponent became the early warning: in one line it fell well before test results did.

**A rule moved into training.** Forcing the fourth land purchase only at inference dropped the win probability in test positions from 1.000 to between 0.22 and 0.37, because the policy had never seen the state after the purchase. So he made it an event of the training environment as well, and kept it at inference. His buffer stores the network's *own* action, the opposite of DSM's choice. Both can be right: DSM wanted the policy to learn the move, itwastony wanted it to live with the result of a rule that stays on.

**Assessment.** The author says plainly there are no ablations: data, start and recipe changed together between lines. The (tile, operation) action space is the elegant part, because it removes walking from the learning problem. The warning is his test set. Nearly half of training was against recordings, and one version won 60% on recordings of the top four teams and 0 of 14 live games against the top five.

### 9th: tetsuya & yuanzhe & guoqin, RL abandoned for BC

The [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/from-reinforcement-learning-to-a-final-bc-agent) explains a reversal (no code is linked). Self-play RL came first and was "viable" but slow to iterate. In the final week "the revised BC models substantially outperformed the RL models available at that stage", with no number attached.

The agent is an 18.4M transformer plus a small CNN over its own farm, and rolling averages over 6 to 719 turns stand in for a recurrent memory, which lets training sample random turns without unrolling games. Workers are decoded in order against a running ledger, and the labels are repaired with the same ledger:

![Three workers draw on a shed of five wheat: the first gets four, the second asks for four and gets one, the third asks for two and gets none, and each label is corrected to what happened](/imgs/blogs/kaggle-kaggriculture-solutions-32.webp)

*Follow the orange arrows: what one worker leaves is all the next one can have, and the label says so.*

Ineffective commands become PASS, unfilled orders become NOOP, and "sell everything" is its own label, which stays right when the stock is off by one. In training each worker's context comes from recorded actions, so all losses can be computed in parallel; in play the ledger moves one worker at a time. There is no legality mask at all in the final policy. One honest gap from the comments: planting more than the seed stock was never ruled out, and nobody counted how often it happens.

Data: 4,996 trajectories from 38 submissions, 1,165 of them (23.3%) from M & M & P & Q. The sampler draws that team 70% of the time, three times its share, for "a relatively consistent group of strategies".

| Opponent (their own older clones) | Won of 1,024 | Win rate |
| --- | --- | --- |
| Earlier BC 0.40 | 944 | 92.2% |
| Split2 BC 0.45 | 900 | 87.9% |
| Double BC 0.25 | 876 | 85.5% |
| Stage14 BC 0.25 | 861 | 84.1% |
| 37.3M model, step 41,000 | 781 | 76.3% |

The team warns that these games "do not isolate the effects of model size, training data or optimization", so the last row does not say 18.4M beats 37.3M. Another 5,600 updates changed nothing: 3,581 against 3,579 wins of 4,096.

**Assessment.** Label repair and heavy weighting of the strongest team are the likely drivers, both added in the last days, and no test separates them. All opponents were relatives of the agent, so its rank was a surprise even to its authors. The verdict on RL is about a pipeline under time pressure, since six teams in this top ten made it work. Worth copying from their unshipped PPO branch: measure KL on the minibatch *and* on a fixed reference batch, and undo the update when either is too large.

### 10th: KawattaTaido, BC + PPO on one GPU

The [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/10th-place-bc-ppo-on-a-single-rtx-5090) and [repo](https://github.com/KawattaTaido/kaggriculture-release) (CC BY 4.0) show what one RTX 5090 can do in about 23 hours. A 21.8M JAX network is cloned from 2,380 games where both players were rated 2,800 or more (489 of them held out), then PPO runs for about 19 hours with whole 720-turn games inside `lax.scan`. Half the games are self-play; the other half meet a pool of two past generations and one leaderboard recording. The reward is the final money *difference*, because "when our money rose by 1,000, the opponent's rose by 690 to 790": earning more also makes the rival richer.

**What the ablations say:**

| Change | Result |
| --- | --- |
| Teachers rebuilt from the latest four days | win rate against a public rule agent 0.835 to 0.993 |
| Wider layers, cloning only | better held-out loss, **lost** head to head |
| Wider layers, same amount of PPO | win rate against recordings 0.454 to 0.589 |
| Learning rate 5e-5 to 1e-5 after 40M steps | +355 coins, 0.56 and 0.69 head to head |

Rows two and three are the finding of this solution. Width looked useless in cloning and paid after PPO, and two feature sets did the exact opposite. If you choose an architecture by cloning metrics and plan to run PPO, you may be choosing the wrong one.

![Top: win rate against recorded games climbs from 0.50 to 0.88 over 340 million steps. Bottom: mean final money stays between 101.6 and 104.7 thousand](/imgs/blogs/kaggle-kaggriculture-solutions-33.webp)

*Two panels, one run. The policy did not become a richer farmer; it became a better opponent.*

I parsed the training logs in the repo for this chart. These are training games with a changing mix, so 0.88 is not held-out strength.

**Three pieces of engineering.** *Masking provable losses* (orders that lose money, fertiliser that adds nothing, plantings that cannot mature) was "a prerequisite", because any legal but certainly losing action was "enough to make PPO suppress all spending, including planting". The *TV guard* measures how far an update moves the action probabilities at each turn, and shrinks it to a half or a quarter, or discards it, when any single turn moves too far. It was built after one update flipped an opening goose purchase from 0 to 0.57 while the average KL looked calm. In the released logs it acted on 29 of 447 updates in stage one and on none of 3,588 after the learning rate was cut, so at the end it was insurance. *Slot ordering* uses the engine's fill order:

![Two order lists filled alternately slot by slot, with the milk price stepping down after each fill; selling contested goods first captures the higher prices](/imgs/blogs/kaggle-kaggriculture-solutions-15.webp)

*The prices are illustrative; the alternating fill order is the engine's, and it rewards whoever lists first.*

```python
price = int(market_price(item, inv))
if sell_order == "drop":
    drop = price - int(market_price(item, inv + int(n_mine)))
    return (0, -drop, 0, PRODUCT_INDEX[item])
if sell_order != "opp_first":
    raise ValueError(f"unknown sell_order {sell_order!r}（opp_first | drop）")
n_eff = max(int(n_opp), int(n_mine))
drop = price - int(market_price(item, inv + n_eff))
return (0 if n_opp > 0 else 1, -drop, -price, PRODUCT_INDEX[item])
```

Orders are sorted by this tuple. Goods the opponent is *estimated* to hold go first, then the ones whose price falls furthest if the larger of the two stocks is dumped, then the more expensive. No test result is published for the rule, but Farmcore's replay estimate of what bad ordering costs supports it. (Source: [postprocess.py](https://github.com/KawattaTaido/kaggriculture-release/blob/8aa34764564fa94848912a5abede8475ac48d3db/kaggri/envs/postprocess.py#L266-L274), abridged.)

**Assessment.** The team credits its action representation, fresh teachers and model size, and the table backs the last two. It is the best result per GPU among the RL teams that report their full cost. The sample sizes behind the table are missing. The logs also show 70 to 91 items per game lost to shed overflow throughout stage two, the exact leak that DECEM's and Farmcore's rules close, so there was probably a cheap place or two left.

### The technique matrix

![Technique matrix: ten top teams as columns, nine techniques as rows, each cell yes, no or not stated](/imgs/blogs/kaggle-kaggriculture-solutions-34.webp)

*Read the two full rows first, then the PPO row. The entry ticket is the same for everyone; what happens after it is not.*

A few cells need words. For Victor, "PPO" means the recipe he published, since he does not say whether the submitted weights include it. "Labels rewritten" covers two different repairs: replacing orders with what executed (1st, 4th, 9th) and replacing steps with where the unit was going (7th, 8th). Question marks mean I found no statement, not that the answer is no.

What the rows are worth, judged by the measurements above:

- **Choosing the teacher** has the most consistent evidence (Farmcore +9,200 coins, 5th place 92% against its former self, KawattaTaido 0.835 to 0.993, 12th place 48% to 78%). It is also nearly free. It stops working when nobody better than you publishes replays.
- **Repairing labels** decides whether a clone works at all when the teacher over-orders. It costs a faithful replay engine.
- **PPO** is in all three podium recipes, at very different prices: more than 17,000 A100-hours for DSM, about two hours in Victor's published recipe. KawattaTaido at 23 GPU-hours shows the small version is worth running.
- **Critic work** is what makes PPO start. DSM's chain is the proof.
- **Rules** are the cheapest points at the end. Overflow sales appear almost everywhere and are worth 300 to 800 coins; the largest single gains, wheat trading and melon timing, are bets on what rivals do that week.

## 7. Every other writeup

Thirty-two more solutions. Several of them ran cleaner experiments than the top ten, so those come first, with an assessment each; the rest get one line.

### The best-measured experiments below the top ten

**12th, Sayaka Miki's team** ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/12th-place-bc-with-ppo), [code](https://github.com/LinkinPony/kaggriculture-rl-public)): a 25.2M actor with a memory of 384 turns, cloned, then PPO in a league with a KL anchor to its frozen start. Replacing mixed versions of the 1st-place agent with data from *one* version raised the win rate from 48.4% to 77.6%, while action accuracy moved by only half a point. PPO without the anchor beat its cloned parent 111 to 17, then went 1 to 37 against the live top five. *Assessment:* the strongest evidence in the field that accuracy and "beats its parent" both mislead.

**27th, monsaraida** ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/monsaraida-27th-place-solution)): a 2.7M model pretrained on won games of 15 teams and fine-tuned on 292 wins of DSM. The checkpoint with the best validation loss lost 43 to 85 against later weights, and 43 extra features that improved the loss in 15 of 16 settings lost over 19,200 games. *Assessment:* a clean proof that validation loss picks the wrong model here.

**70th, Mikhail Karchevskiy's team** ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/70th-place-solution-replay-bc-and-teacher-select)): teachers grouped by opening. Fine-tuning on mixed openings won 0 of 32, on one family 107 of 128; but the same family with the top 30 teachers won 0 of 32, and with the top 8 won 60 of 64. *Assessment:* style match and teacher strength are both needed, as the writeup says itself: "Compatibility alone was insufficient." Christoffer Thimsen's result below keeps this from becoming a law: three teachers with the same plan *helped* him.

**26th, t fuku's team** ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/31th-place-currently-our-writeup-macro-bc-d), [code](https://github.com/PavelSavchenkov/kaggriculture)): the network emits one intent per day and a C++ compiler turns it into 24 hours of actions. Removing its forecast of the opponent's sales lost 20 games of 20, and training only on the strongest players cost 11,300 coins compared with conditioning on strength. Seeds with equal validation loss won between 3 and 23 of 40 games. *Assessment:* conditioning beats filtering when data is diverse, and that seed spread should make you doubt any single-run ablation in this post.

**28th, 醇久's team** ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/28th-place-gold-solution-how-we-taught-a-farm-to)): a learned opening hands over to a Rust planner on day 10. A clearly better demand forecast changed the win rate by zero over 320 paired cells. A late-hours package gained 426 coins (standard error 80) against recordings and measured -485 (305) against an opponent that reacts. *Assessment:* standard errors on everything, and a good reason not to ship gains measured on recordings.

**48th, JB Bryant** ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/48th-place-solution-policy-basin-hopping-with-ex)): a 0.86M model, cloned, 15 updates of PPO, cloned again on 451 fresh games; about 30 dollars for the last 48 hours. PPO strength jumped around (68%, 48%, 80%, 56% at updates 6, 12, 15, 18), and so did the second cloning (92% at epoch 22, 2% at epoch 24). *Assessment:* the ladder rating did rise from 1,270 to 2,663, but the checkpoint was picked on the panel that scored it, and no control skips the PPO.

**shawnYiB** ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-shawny1b)): production frozen, only the selling changed. The opponent-aware seller lifted the win rate from 62.5% to 89.6% over 96 games, and most of the margin came from the *rival* earning 2,779 coins less. All the gain was against farms growing the same goods. *Assessment:* the clearest isolation of market skill, and a direct confirmation of KawattaTaido's difference reward.

**KevlarZanderChi** ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/rl-ppo-light-layer-on-base-layer-elo-ranke-11401)): the median effect of one macro decision was 42 coins, against 665 coins of seed noise, a ratio of 0.06. Forking an exact simulator removes the noise, and a perfect chooser would have raised the win rate from 0.714 to 0.881. The shipped version did better in 14 pairs and worse in 7, which is not significant. *Assessment:* the best measurement of why naive PPO learns nothing here; the cure is unproven.

**22nd, atsushi11o7** ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/22nd-place-behavior-cloning-and-ppo-with-diverse), [code](https://github.com/atsushi11o7/kaggriculture)): the same day-12 split as CDE, chosen because of compute limits. The pure PPO submission stayed around 40th to 50th; a PPO checkpoint fine-tuned by cloning on new replays finished 22nd. *Assessment:* one uncontrolled pair, but it agrees with everything the top ten say about fresh teachers.

**32nd, mtmr_s1** ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/32nd-place-solution-opening-book-and-heuristics)): an opening book mined from top replays, then daily replanning with simulated annealing and beam search, no learning at all. It was public 3rd on September 23. *Assessment:* the best result without a trained policy, and its slide to 32nd fits the wave of stronger clones in the last week, though nobody tested that.

### The rest, one line each

**Imitation.** Yuan800 took gold with a 4.0M BC transformer on 59.78 dollars of compute ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/gold-medalist-with-70-of-compute)). Christoffer Thimsen (19th) cloned the 1st, 3rd and 7th place teams with 12 small CNNs ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/19th-place-solo-gold-a-behaviour-clone)). D Chakraborty (47th) ensembled five FiLM-ResNets ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/47th-place-teaching-a-farming-agent-from-replays)). Driz Lo (51st) used per-worker GRUs reset daily ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/51st-place-solution-replay-bc)). Aleksey Kalinin (95th) added a "Herd Guard" for days 0 to 13 ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/95th-place-solution-conditional-behavioral-clonin)). Arda Barış Özten showed that decoding matters: fixing thresholds and masks took the same weights from 0.1k to 75.6k coins ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/cloning-the-best-farmer-on-one-rtx-5070)).

**Hybrids and RL.** MarvinTMB (13th) used a [LeJEPA](https://arxiv.org/abs/2511.08544) backbone and a win/draw/loss critic, and his agent collapsed to always buying 3 of 4 plots ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/a-good-league-is-all-you-need), [code](https://github.com/CarsonBurke/kaggriculture)). WOOSUNG YOON explored critic-free GiGPO ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/gigpo-kaggriculture)). zoro-in-action's "3,094 Elo" writeup reports a peak verified score of 1,803.2 in its own text and describes a 24x24 grid that no other writeup has, so I treat it as unreliable ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/3094-elo-with-t1-adaptive-market-preemption)).

**Search.** nk for work raised a public planner's lookahead from 8 to 48 ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-lookahead-and-night-purchase-guard)).

**Rules.** Dmitrii Gluzdov (116th) built a prefix trie over 429 replay tapes after BC-PPO lost 0/64 to public bots ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/116th-six-weeks-of-llm-coding-agents)). Hak (bronze) tried MuZero, which fell from 460k environment steps/s to 2.4k with the network in the loop ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/bronze-from-muzero-to-a-measured-hybrid-agent)). Kefei Yan ran "TICK", buying wheat in the last slot before the town eats, an idea taken from Otter Vibe's public replays and worth 616 per game ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/market-layers-on-a-public-agent)). Rospel lost three weeks testing only against non-reacting tapes ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/humble-solution)). yash bhaskar branched schedules on the first two shops (275th in the title, 202nd in the text; [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/275th-place-solution-shop-based-farming-heuristics)). Sarthak Sharma (512th) used route switching on shop order ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-rank-512-bronze-how-my-agent-worke)). Tim McGarvey (573rd) restarted four times before a hand planner worked ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/top-6-in-my-first-kaggle-competition-a-hand-writ)). In the forum: Chris Deotte's "cow bot" copied the top teams' turn-1 cow opening ([post](https://www.kaggle.com/competitions/kaggriculture/discussion/747538)); Eesh layered waste fixes on a tape chassis ([post](https://www.kaggle.com/competitions/kaggriculture/discussion/744858)); k256.dev copied an agent keyed on the first three shops ([post](https://www.kaggle.com/competitions/kaggriculture/discussion/748305)); Tanaka Ai24 shipped an AI-coded rules bot ([post](https://www.kaggle.com/competitions/kaggriculture/discussion/749203)); Takamichi Toda wired fly-brain circuits as alarms, and a shuffled fake brain did as well once its sensitivity was raised ([post](https://www.kaggle.com/competitions/kaggriculture/discussion/744814)).

**42 solutions found, all covered.** Of the 32 here, 8 are imitation, 10 hybrid or RL, 2 search and 12 rules, and no rules agent with a stated rank finished in the top 100.

## 8. What did not work

**PPO from scratch.** DSM's "collapsed"; 12th place's ended "with the starting 3,000 coins and zero harvests"; the 70th-place team spent 47M steps and 91 hours on it and learned nothing useful. *Why:* one bit of reward after 720 steps, and KevlarZanderChi's signal-to-noise ratio of 0.06 per decision. *Verdict:* skip it whenever replays exist.

**Validation loss and accuracy as the judge.** monsaraida's lower-loss model lost, 12th place gained 29 points of win rate for half a point of accuracy, and Farmcore found a rank correlation of -0.86 between validation accuracy and money over 8 versions. *Why:* most recorded actions are easy moves, and a clone fails on the few decisions, and the odd states, that a held-out average hides. *Verdict:* use the loss to catch bugs and games to choose models.

**One PPO ratio for the whole step, and a value head on the shared trunk.** Both from DSM, both explained in section 5. *Verdict:* expect them in any game with many simultaneous actions. Lowering the discount to 0.999 failed for a subtler reason: with λ = 0.95 the return already fades within about 90 steps, so γ was never the bottleneck. The critic was.

**Self-play without an anchor.** It beat its parent and lost to the field (12th), cycled on timing games (2nd), or grew lazy (8th). *Why:* the policy only has to beat itself. *Verdict:* a KL anchor, outside opponents in the pool, and a money check against an idle bot.

**Copying one macro move.** DECEM's forced fourth plot, extra cows and tomatoes each hurt alone, and itwastony's forced land purchase at inference collapsed the win probability. *Why:* a build order is a package, and the policy does not know the state after a move it would not make. *Verdict:* import the whole trajectory by cloning, or train with the rule on.

**Testing against recordings.** Rospel's 71.5% locally became about 40% live; itwastony's 60% became 0 of 14; for 28th place the sign appeared to flip. *Why:* a recording neither competes for prices nor adapts. *Verdict:* good as opponents for variety and as regression tests, bad as the final exam.

**Rules for things the network already does.** DSM's broad "best work" rule cost about 2,000 coins per game, and Farmcore found six more common-sense rules neutral or negative. *Verdict:* only touch moves that provably do nothing, and items that would be thrown away.

## 9. Lessons, and what to do in the next game like this

1. **Clone what happened, at the right level.** For orders, that is what the engine executed. For movement, it is where the unit was going. The raw log is neither.
2. **Choose teachers as carefully as models.** One consistent, strong, *recent* teacher beat a mixed pool in most tests, and it is the cheapest lever here.
3. **Fix the critic before blaming PPO.** Measure it against real outcomes. DSM's first gain, 0.359 to 0.542, arrived with the pre-warmed critic, once the ratio was already clipped per decision.
4. **Write the rules the network cannot learn, late, and only narrow ones.** DSM's cleanup rules were worth about 5 points and its melon patch 8. If a rule changes the states that follow, train with it.
5. **Accept the dip.** A fresh clone of a better teacher starts by losing to the old policy, 100 to 0 in the winners' case. Judge it after self-play.
6. **Budget honestly.** 5.5 A100-hours of imitation finished 4th, and a 61-minute recipe 7th. DSM's 3rd place took more than 17,000 A100-hours, and 1st place millions of games.

**If you enter a competition like this:** port the engine exactly and test it against official traces; give the evaluator its own random stream, paired seeds and both seats; clone executed effects from the newest top replays; measure win rate, not loss; add self-play only with a trained critic and a KL anchor; track a cheap idle opponent for laziness; and keep your best trick off the ladder until the end, because everything on it is somebody's training data.

## References

Ranks and scores come from the final leaderboard on Kaggle; numbers come from the linked writeups and repositories, and standard errors without a source are my own.

**Competition**

- [Overview and rules](https://www.kaggle.com/competitions/kaggriculture/overview/description)
- [Leaderboard](https://www.kaggle.com/competitions/kaggriculture/leaderboard)
- [Organiser recap](https://www.kaggle.com/competitions/kaggriculture/discussion/751368)
- [Daily top episodes dataset](https://www.kaggle.com/competitions/kaggriculture/discussion/731215)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | M & M & P & Q | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe) · [preview](https://www.kaggle.com/competitions/kaggriculture/discussion/745073) | [repo](https://github.com/msdsm/kaggriculture-1st-solution) | [final agents](https://www.kaggle.com/datasets/morimo/kaggriculture-final-submission-1st) |
| 2nd | Victor @ Tufa Labs | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/trading-clutch-no-b200) | [repo](https://github.com/vmerckle/kaggriculture) · [rules.py](https://github.com/vmerckle/kaggriculture/blob/bd74cfa32e0a364467e1601b415061375e6427a8/rules.py#L285-L356) | [model](https://www.kaggle.com/models/vmerckle/kaggriculture-2nd-place) |
| 3rd | DSM | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-3rd-place-dsm-solution) · [summary](https://www.kaggle.com/competitions/kaggriculture/discussion/751369) | [repo](https://github.com/seven320/kaggriculture-3rd-place-solution) · [ppo_tf.py](https://github.com/seven320/kaggriculture-3rd-place-solution/blob/91bacb766bfae700f4d9dd9de38eb98a75bb9777/training/kit/bc/ppo_tf.py#L271-L280) | [weights](https://www.kaggle.com/datasets/denden12/kaggriculture-dsm-3rd-place-weights) |
| 4th | Farmcore | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/farmcore-a-one-pass-transformer-trained-on-what-t) · [preview](https://www.kaggle.com/competitions/kaggriculture/discussion/745119) | [repo](https://github.com/B3tMy3x/farmcore-kaggriculture) · [bc_train.py](https://github.com/B3tMy3x/farmcore-kaggriculture/blob/d9161d96dec23718f00884c862c3e35b952abf0c/experiments/net/bc_train.py#L730-L767) | [agent](https://www.kaggle.com/models/betmyex/farmcore-kaggriculture-agent) |
| 5th | 有辣条有权 | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/its-sft-all-the-way-down) | [repo](https://github.com/definitelynotrussellkirk-bit/kaggriculture-sft) · [crn_rng.py](https://github.com/definitelynotrussellkirk-bit/kaggriculture-sft/blob/0d1b3c91f4d5097461b03f67351691d7bb83df5b/code/evaluation/crn_rng.py#L83-L88) | in the repo |
| 6th | CDE | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/6th-place-write-up) | none found | none found |
| 7th | DECEM | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/7th-place-my-solution-only-behavior-cloning-t) · [preview](https://www.kaggle.com/competitions/kaggriculture/discussion/745367) | [repo](https://github.com/Decem-Y/kaggriculture-bc) · [policy.py](https://github.com/Decem-Y/kaggriculture-bc/blob/aee439423f1d714ae4a0e24487900883ead04e3f/src/policy.py#L237-L248) | [agents](https://www.kaggle.com/datasets/zy1343930734/kaggriculture-decem-final-agents) |
| 8th | itwastony | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-8th-place-solution) | [repo](https://github.com/itwastony/kaggriculture-8th-place) · [act.py](https://github.com/itwastony/kaggriculture-8th-place/blob/3289ce8f233f025f774540990872b521c4488990/rl/act.py#L288-L313) | in the repo |
| 9th | tetsuya & yuanzhe & guoqin | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/from-reinforcement-learning-to-a-final-bc-agent) | none found | none found |
| 10th | KawattaTaido | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/10th-place-bc-ppo-on-a-single-rtx-5090) | [repo](https://github.com/KawattaTaido/kaggriculture-release) · [postprocess.py](https://github.com/KawattaTaido/kaggriculture-release/blob/8aa34764564fa94848912a5abede8475ac48d3db/kaggri/envs/postprocess.py#L266-L274) | in the repo |

**Other writeups**

- [12th, BC with PPO](https://www.kaggle.com/competitions/kaggriculture/writeups/12th-place-bc-with-ppo)
- [13th, MarvinTMB](https://www.kaggle.com/competitions/kaggriculture/writeups/a-good-league-is-all-you-need)
- [13th, earlier preview](https://www.kaggle.com/competitions/kaggriculture/discussion/745258)
- [19th, Christoffer Thimsen](https://www.kaggle.com/competitions/kaggriculture/writeups/19th-place-solo-gold-a-behaviour-clone)
- [22nd, atsushi11o7](https://www.kaggle.com/competitions/kaggriculture/writeups/22nd-place-behavior-cloning-and-ppo-with-diverse)
- [26th, t fuku's team](https://www.kaggle.com/competitions/kaggriculture/writeups/31th-place-currently-our-writeup-macro-bc-d)
- [26th, earlier draft](https://www.kaggle.com/competitions/kaggriculture/discussion/745783)
- [27th, monsaraida](https://www.kaggle.com/competitions/kaggriculture/writeups/monsaraida-27th-place-solution)
- [28th, 醇久's team](https://www.kaggle.com/competitions/kaggriculture/writeups/28th-place-gold-solution-how-we-taught-a-farm-to)
- [32nd, mtmr_s1](https://www.kaggle.com/competitions/kaggriculture/writeups/32nd-place-solution-opening-book-and-heuristics)
- [47th, D Chakraborty](https://www.kaggle.com/competitions/kaggriculture/writeups/47th-place-teaching-a-farming-agent-from-replays)
- [48th, JB Bryant](https://www.kaggle.com/competitions/kaggriculture/writeups/48th-place-solution-policy-basin-hopping-with-ex)
- [51st, Driz Lo](https://www.kaggle.com/competitions/kaggriculture/writeups/51st-place-solution-replay-bc)
- [70th, Mikhail Karchevskiy's team](https://www.kaggle.com/competitions/kaggriculture/writeups/70th-place-solution-replay-bc-and-teacher-select)
- [95th, Aleksey Kalinin](https://www.kaggle.com/competitions/kaggriculture/writeups/95th-place-solution-conditional-behavioral-clonin)
- [116th, Dmitrii Gluzdov](https://www.kaggle.com/competitions/kaggriculture/writeups/116th-six-weeks-of-llm-coding-agents)
- [275th, yash bhaskar](https://www.kaggle.com/competitions/kaggriculture/writeups/275th-place-solution-shop-based-farming-heuristics)
- [512th, Sarthak Sharma](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-rank-512-bronze-how-my-agent-worke)
- [573rd, Tim McGarvey](https://www.kaggle.com/competitions/kaggriculture/writeups/top-6-in-my-first-kaggle-competition-a-hand-writ)
- [Yuan800](https://www.kaggle.com/competitions/kaggriculture/writeups/gold-medalist-with-70-of-compute)
- [Arda Barış Özten](https://www.kaggle.com/competitions/kaggriculture/writeups/cloning-the-best-farmer-on-one-rtx-5070)
- [shawnYiB](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-shawny1b)
- [KevlarZanderChi](https://www.kaggle.com/competitions/kaggriculture/writeups/rl-ppo-light-layer-on-base-layer-elo-ranke-11401)
- [WOOSUNG YOON](https://www.kaggle.com/competitions/kaggriculture/writeups/gigpo-kaggriculture)
- [zoro-in-action](https://www.kaggle.com/competitions/kaggriculture/writeups/3094-elo-with-t1-adaptive-market-preemption)
- [nk for work](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-lookahead-and-night-purchase-guard)
- [Hak](https://www.kaggle.com/competitions/kaggriculture/writeups/bronze-from-muzero-to-a-measured-hybrid-agent)
- [Kefei Yan](https://www.kaggle.com/competitions/kaggriculture/writeups/market-layers-on-a-public-agent)
- [Rospel](https://www.kaggle.com/competitions/kaggriculture/writeups/humble-solution)
- [Chris Deotte](https://www.kaggle.com/competitions/kaggriculture/discussion/747538)
- [Eesh](https://www.kaggle.com/competitions/kaggriculture/discussion/744858)
- [k256.dev](https://www.kaggle.com/competitions/kaggriculture/discussion/748305)
- [Tanaka Ai24](https://www.kaggle.com/competitions/kaggriculture/discussion/749203)
- [Takamichi Toda](https://www.kaggle.com/competitions/kaggriculture/discussion/744814)

**Code and earlier work**

- [12th place code](https://github.com/LinkinPony/kaggriculture-rl-public)
- [13th place code](https://github.com/CarsonBurke/kaggriculture)
- [22nd place code](https://github.com/atsushi11o7/kaggriculture)
- [26th place code](https://github.com/PavelSavchenkov/kaggriculture)
- [nikital7's environment speed-up](https://www.kaggle.com/code/nikital7/4000x-environment-speedup-kaggriculture)
- [kaggriculture-cppsim](https://github.com/destbreso/kaggriculture-cppsim)
- [Isaiah Pressman's Orbit Wars code](https://github.com/IsaiahPressman/kaggle-orbit-wars)

**Papers**

- [Net2Net (Chen, Goodfellow, Shlens, 2015)](https://arxiv.org/abs/1511.05641)
- [LeJEPA (Balestriero, LeCun, 2025)](https://arxiv.org/abs/2511.08544)

**Related posts on this blog**

- [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work)
- [Lux AI Season 3](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions)
- [Orbit Wars](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions)
- [Pokémon TCG AI Battle](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions)
- [The credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem)
- [Multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals)
- [Proximal policy optimization](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo)
- [Offline RL](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets)
- [Reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law)
