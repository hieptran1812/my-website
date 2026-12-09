---
title: "Kaggriculture on Kaggle: clone the replays, then self-play, then patch the rules"
date: "2026-12-09"
publishDate: "2026-12-09"
description: "Kaggriculture (2026) was a two-player farming game with a shared, price-reactive market, 720 steps and a win/loss-only reward. Every top-10 team started from behaviour cloning on replays; the winners then ran self-play PPO and wrapped rule patches around the network, while pure imitation reached 4th on 5.5 A100-hours. All 42 published solutions are covered."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "kaggriculture", "behavior-cloning", "self-play", "ppo", "imitation-learning"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 23
---

> **TL;DR.** Kaggriculture (July 30 to September 30, 2026, ladder games to mid-October, 10,148 teams, $50,000) is a two-player farming season of 720 turns with one market both players sell into. Only the win counts. M & M & P & Q won with a 10.2M-parameter transformer that alternated behaviour cloning and self-play PPO and its stronger final had rule corrections trained in as action masks. All ten of the top ten started from behaviour cloning; six shipped self-play PPO; Farmcore reached 4th on cloning alone. **The one lesson:** in a long, sparse, opponent-coupled game, replays buy you the first 90% cheaply, self-play buys the last few places expensively, and a handful of mechanic-derived rules is the cheapest win rate of all.

![Approach strip for Kaggriculture: the Hybrid family is lit, Rules, Search, Imitation and RL self-play are not](/imgs/blogs/kaggle-kaggriculture-solutions-1.webp)

The strip lights **Hybrid**: the winner is a cloned network, refined by self-play, wrapped in hand-written corrections, and all three parts were measured to matter. Ladder mechanics are in the series opener, [how Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work). It continues the run the [*Lux AI Season 3*](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions), [*Orbit Wars*](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions) and [*Pokémon TCG AI Battle*](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions) posts trace: since 2025, learned agents have won every prize competition.

A note on sources. This series' source bank predates the final writeups and lists the 1st place as a preview and the 2nd as having no writeup; both full writeups have since appeared ([1st](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe), [2nd](https://www.kaggle.com/competitions/kaggriculture/writeups/trading-clutch-no-b200)), and this post follows them. I enumerated the competition forum through Kaggle's API: 37 posts carry the writeup flag and 5 more forum posts describe a solution, so **42 solutions are covered below**, ten in depth.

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

*Read the right end: with a zero value head, the opening gets one ten-billionth of the result. Every PPO team in the top ten did something about the critic.*

**The market couples the two players.** The 10th-place team measured that "when our money rose by 1,000, the opponent's rose by 690 to 790": the town buys a roughly fixed amount, so most of your extra sales come out of a shared pie. Farmcore found that 64% of its games were decided by under $2k. Values depend on the opponent, which is exactly what makes [multi-agent RL](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) harder than single-agent RL.

**Pure RL from scratch went nowhere** (section 8), so the field converged on one starting point: clone the replays.

## 3. The scorecard

Scores are the final Bradley-Terry ratings from the [leaderboard](https://www.kaggle.com/competitions/kaggriculture/leaderboard). Prize: $5,000 to each of places 1 to 10.

| Rank | Team | Score | Family | Key idea | Source |
|---|---|---|---|---|---|
| 1 | M & M & P & Q | 5890.3 | Hybrid | BC on 34 teachers, self-play PPO, targeted BC phases, rules as masks | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe) |
| 2 | Victor @ Tufa Labs | 5823.4 | Hybrid | 37M BC network, short PPO, last-minute wheat-trading routine | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/trading-clutch-no-b200) |
| 3 | DSM | 5580.3 | Hybrid | BC then league PPO with critic engineering, then measured post-processing | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-3rd-place-dsm-solution) |
| 4 | Farmcore | 5487.4 | Imitation | clone what the engine executed; one-pass transformer + corrector | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/farmcore-a-one-pass-transformer-trained-on-what-t) |
| 5 | 有辣条有权 | 5473.7 | Imitation | autoregressive SFT on winners only | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/its-sft-all-the-way-down) |
| 6 | CDE | 5465.0 | Hybrid | frozen BC opening to day 11, PPO from day 12 | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/6th-place-write-up) |
| 7 | DECEM | 5459.9 | Imitation | team/date-conditioned BC + two rules, 61 min of training | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/7th-place-my-solution-only-behavior-cloning-t) |
| 8 | itwastony | 5395.7 | Hybrid | re-clone the newest top games, then a short APPO league | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-8th-place-solution) |
| 9 | tetsuya & yuanzhe & guoqin | 5338.7 | Imitation | RL abandoned for an 18.4M BC agent, 70% winner data | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/from-reinforcement-learning-to-a-final-bc-agent) |
| 10 | KawattaTaido | 5334.0 | Hybrid | BC + PPO on one RTX 5090 with provable-loss masks | [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/10th-place-bc-ppo-on-a-single-rtx-5090) |

Six hybrids, four imitators, no rules or search agent; the best non-learned agent finished 32nd.

## 4. The winning solution, explained

M & M & P & Q are morim3 (architecture and RL), msd0110 (the 20M line), Piiiiiiiii (a heuristic planner) and qistripute (rule corrections and replay analysis). Their [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe) and [code](https://github.com/msdsm/kaggriculture-1st-solution) describe a loop, not a pipeline.

![The first-place loop: BC on 34 teachers, value pretraining, self-play PPO, replay analysis, short targeted BC phases and Net2Net growth, ending in two finals](/imgs/blogs/kaggle-kaggriculture-solutions-4.webp)

*Follow the back-arrow: whenever PPO lost a strategy, a 1 to 3 epoch BC phase put it back, the critic was re-warmed, and PPO resumed.*

**Intuition.** Self-play sharpens existing behaviour but rarely discovers new build orders; replays contain them. So clone first, let PPO sharpen, and when replay analysis shows PPO has dropped something (their examples: the unused 4th plot, and tomatoes, which pay when "several pizza shops or greengrocers appeared"), clone again on just those games.

**Mechanism, piece by piece.**

- **A Rust port of the environment**, validated by replaying identical action sequences against the official one. Training ran distributed JAX on up to 48 GPUs (30 A30 + 18 A100) at "approximately 25 to 26 games per second". The lineages total about **8.29 million** self-play games for Final A and **9.04 million** for Final B.
- **BC from many teachers.** Replays from 34 submissions, 30 epochs. Straight after BC the broad model was weak (10 wins, 90 losses against an early submission, where a narrower pool went 82 to 18); they kept the broad pool so PPO would have more to explore, and say plainly this is not proof it helped.
- **The network.** An entity transformer, 12 layers, width 256, 8 heads, about 10.2M parameters, with typed tokens for global state, cells, units, products, market slots and a 50-feature **estimate of the opponent's hidden inventory** built from board, market and bank changes. 2D RoPE applies only between tiles of the same farm. Two parallel heads decode in one pass: 500 unit-action candidates and, per market slot, 1,903 candidates over 10 slots (I recomputed both totals from their parts; they add up).
- **A zero-sum value head.** Each seat gets a score $z_i$ and the value is $V_0 = \tanh((z_0 - z_1)/2)$, so $V_1 = -V_0$ by construction, borrowed from Isaiah Pressman's [Orbit Wars code](https://github.com/IsaiahPressman/kaggle-orbit-wars). The head is **pretrained with the policy frozen** before PPO, which is the answer to the $3 \times 10^{-10}$ curve.
- **PPO settings.** γ = 1, GAE λ = 0.97, clip 0.2, Huber value loss, a KL penalty to a reference policy that is replaced when a candidate wins at least 70 of 100 games, and separate entropy targets for unit and market heads. See the [PPO post](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) for the base algorithm.
- **Net2Net growth** from 6 to 12 layers with zero-initialised new projections ([paper](https://arxiv.org/abs/1511.05641)). A 20M line and a 30M model were trained; the finals came from the 10M lineage.
- **Rules A to H.** Sell shed overflow at night, sell in the final 2 turns, resolve duplicate actions on a cell, drop plantings beyond seed stock, drop ineffective fertilising and animal care, drop moves off the board, and hand day 29 to the heuristic solver. **Final A** applied them at inference. **Final B** trained them into PPO as action masks, with overridden factors left out of the log-probabilities.

The heuristic solver (simulated annealing over each day's worker routes, scored with a dynamic-programming estimate of future days, first drafted by a coding model) held public **1st place** on its own in mid-September, then became a teacher.

**Toy code.** An illustrative toy of the value head and the decay it fixes, not the team's code:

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

The seats' values cancel, so the critic cannot believe both players are winning; the last line reproduces $3 \times 10^{-10}$.

**What decided 1st versus 2nd.** The team published the public-ladder record between the two finalists' submissions.

![Two by two heatmap of win rates: MMPQ Final A against Victor's two submissions at 81.0% and 41.9%, Final B at 90.7% and 61.1%](/imgs/blogs/kaggle-kaggriculture-solutions-5.webp)

*The bottom row is the whole story: training the rules in (Final B) beat both of Victor's agents; applying them only at inference (Final A) lost to Victor's B.*

Their reading: "we likely would have finished 2nd if we had submitted only Final A." They also hid strength: within a day or two of releasing a candidate, look-alike clones appeared and beat it.

## 5. Runners-up and the best contrasting approach

### 2nd: Victor @ Tufa Labs, a BC network and a gamble

Victor Mercklé's [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/trading-clutch-no-b200) ([code](https://github.com/vmerckle/kaggriculture)) is the cheapest top-3 run: "30 RTX 5090 hours", about $10. The network is a 37M encoder-decoder (he gives 19M + 17M, which sums to 36M; the extra million is not explained). The encoder reads 217 tokens (a summary, 200 tiles, 16 worker slots); the decoder writes the hour's 26 actions one at a time, market orders first. A **learned team embedding** picks which of 23 cloned teams to imitate. Data: 22k games from the top 23 teams, the newest 15 hours before the deadline. His reproducible recipe: 25 GPU-hours of BC, a one-minute fine-tune on the top team, and 2h10m of PPO against older checkpoints.

![Bar chart: win rate against MMPQ's top agent at 9% for the BC network with two rules and 39% with wheat trading added](/imgs/blogs/kaggle-kaggriculture-solutions-6.webp)

*One hand-written routine moved the head-to-head against the eventual winner from 9% to 39%; the side notes give the dollar value of each rule.*

The **wheat-trading algorithm** times wheat sells against the opponent's. He suppressed it in every RL run because self-play gets stuck on it: "You might waste many GPU hours just trying to sell wheat right before your opponent for a $10 gain instead of just producing more tomatoes," and such timing games cycle (A beats B beats C beats A). He submitted it only at the last minute, so nobody could clone it. Two rules added about $600: sell end-of-day overflow, and send workers to the shed in the endgame.

### 3rd: DSM, the most measured RL pipeline

DSM's [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-3rd-place-dsm-solution) ([code](https://github.com/seven320/kaggriculture-3rd-place-solution)) is the reference for anyone running PPO on a game like this.

**Engines first.** A C++ engine (`kagsim`, built on nikital7's [speed-up notebook](https://www.kaggle.com/code/nikital7/4000x-environment-speedup-kaggriculture)) matches official traces over 719 steps at about 12,000 times the official Python; a Rust port runs about 29,800 games/s on 8 threads. Exactness needed CPython's MT19937 random generator and Python's dict insertion order, which "decides which items remain when the barn overflows". Teacher games were kept only if their encoded actions reproduced the official final balance (the bank said "bit-exact"; the writeup's test is the final balance).

**Model.** A 6-layer transformer, width 320, over 266 tokens, 10,441,973 parameters, 0.110 to 0.117 s per step on Kaggle. A size sweep found it nearly as strong as a 27.8M model (0.593 against 0.617).

![A step as 31 decision squares: thirty ratios at 1.00 and one harvest at 1.20; whole-step clipping freezes all 31, per-decision clipping freezes only the harvest](/imgs/blogs/kaggle-kaggriculture-solutions-7.webp)

*Top lane versus bottom lane: the same one confident change kills the gradient for the whole step, or for one square.*

**The three critic and ratio fixes.** (1) **Per-decision ratio clipping**: the step's probability ratio is a product of 31 ratios, so one change (a harvest going from 0.30 to 0.36 is already 1.2) saturates PPO's clip for the whole step; clipping each decision separately keeps the rest learning. (2) An **antisymmetric critic**, $V = \frac{1}{2}(v(o) - v(o'))$, a separate network that sees the opponent's observation during training only. (3) **Pre-warming the critic** before the policy moves. Together: league win rate **0.359 to 0.542**. Reward stayed pure win/loss; a league of their 8 latest generations, strong past policies and BC clones of rivals was sampled by PFSP, and promotion needed 768 games at 0.52 or better.

**Scale.** Up to 23 A100s, about 17,400 A100-hours excluding the final run, 1,883 promoted generations, an estimated 20.1B positions. (The final run's "360M steps (about 127k games)" implies 2,835 steps per 720-step game, so that "step" is a different unit.)

![Bars of wins out of 1,792 games: 1,330 network only, 1,419 with wasted-move fixes and sells, 1,428 with the hour-23 sell, 1,574 with MELON16](/imgs/blogs/kaggle-kaggriculture-solutions-8.webp)

*The axis starts at 1,200. The tallest step is one melon-timing rule: +146 wins, more than all the cleanup rules together.*

**Post-processing.** Rules built from the official `kaggriculture.py` functions remove moves that provably do nothing, sell barn overflow, plan last-day collection and sell at hour 23; MELON16 tops up to 3 melon seeds on the morning of day 16. Recomputed: 1,330/1,792 = 74.2% and 1,574/1,792 = 87.8%, with the network unchanged.

### 4th: Farmcore, the best contrasting approach

When RL wins, the contrast is the best pure imitator, and Farmcore's [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/farmcore-a-one-pass-transformer-trained-on-what-t) ([code](https://github.com/B3tMy3x/farmcore-kaggriculture)) is the most instructive document of the competition. Its headline: no RL, no search, about **5.5 A100-hours** end to end.

![Top: an illustrative turn where the player ordered 10 milk sold and 40 wheat bought but the engine executed 3 and 0. Bottom: bars of 3, 12 and 23 wins out of 24](/imgs/blogs/kaggle-kaggriculture-solutions-9.webp)

*Same teacher, same network; the only change from the first bar to the second is which column of the log you train on.*

**Clone what executed.** The engine fills a market order one unit at a time and silently drops the rest when the shed is empty or cash runs out. Strong players over-order: one had 30% of its requested sells filled, two others about 2%, and the first teacher "never executed 87% of its requested goods purchases". Farmcore replayed every game through the engine, hooked the commit function, dropped games whose money did not match at every step, and trained on executed effects. Result against their previous best: **3/24** on raw orders, **12/24** on executed labels, **23/24** with the **feed guard**, a rule that buys exactly enough wheat to feed unfed animals, a state the teacher never reached (an empty shed with hungry animals), so the clone stalled and the herd escaped. This is the classic covariate-shift failure of cloning, covered in the [offline RL post](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets).

**One pass plus a corrector.** A 9-block transformer drafts the whole turn in one forward pass (32 ms; autoregression would need 15 to 25 passes, "486 to 811 ms"). A 6-layer **corrector** over 42 decision tokens reads the soft draft and fixes it; without it, money fell from about $100k to about $14k. **Logit adjustment** added $3.2k (44/48).

**Pretrain, fine-tune, average.** Pretrain on 8,583 replays of 67 top submissions; fine-tune on one team (+$9.2k, 89/96, 1.2 A100-hours); average two fine-tunes (best soup +$3.3k). They tried PPO: the best run gained $1.3k in about 2.8 A100-hours. Hence: "Per GPU-hour, data and pretraining paid at least ten times more than our best PPO run." From their own numbers, $9.2k / 1.2 h against $1.3k / 2.8 h is about 16.5 times. After the deadline they discovered the market fills orders by list position, which the top teams had been exploiting (section 6, 10th place).

## 6. The rest of the top ten

### 5th: 有辣条有权, "It's SFT all the way down"

The [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/its-sft-all-the-way-down) ([code](https://github.com/definitelynotrussellkirk-bit/kaggriculture-sft)) treats a turn like a sentence: "This game doesn't seem that different from writing a paragraph in a very specific style." The shipped model (54.6M parameters, encoder 10 by decoder 8) writes worker commands, then orders, then STOP, token by token.

![A grid of 404 dots for the winning seats used on the last day, with 3 highlighted seats that beat the leader, each weighted four times](/imgs/blogs/kaggle-kaggriculture-solutions-10.webp)

*The three coloured dots are every win against the leader they could find, and two came from the leader's own validation games.*

The data rule is the technique: "Never imitate a losing action." On the last day they trained only on September 30 wins by the top three teams (404 seats), with seats that beat #1 counted four times, then a 15-minute low-learning-rate "wash" on the newest winners. Paired evaluation ran on a modified engine where shop rolls depend only on the seed.

### 6th: CDE, freeze the opening, train the rest

CDE's [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/6th-place-write-up) splits the season in time.

![A 720-step timeline: steps 0 to 263 played by a frozen BC opening, steps 264 to 719 by a PPO policy, with 22nd place using the same cut](/imgs/blogs/kaggle-kaggriculture-solutions-11.webp)

*The switch at step 264 is the design: PPO never sees the opening, so it cannot forget it.*

A 2.2M-parameter BC policy plays days 1 to 11 greedily; its end states are cached, and PPO trains a second set of weights from day 12. The BC model also reads a **reference tape**, the recorded actions for the current turn, as an input it is "not forced to replay". Reward is $0.5 \cdot \text{outcome} + 0.5 \tanh(\Delta/2000)$ at game end only; opponents are 90% self-play and 10% a frozen incumbent. No before/after numbers are given.

### 7th: DECEM, cloning plus two rules

DECEM spent seven weeks on heuristics and nine days on BC ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/7th-place-my-solution-only-behavior-cloning-t), [code](https://github.com/Decem-Y/kaggriculture-bc)). The 8.2M model is conditioned on **team, date bucket and whether that seat won**; at play time it asks for the strongest team, newest date, won = 1. Labels are **hindsight targets**: a unit's next non-move action that day and where it did it, not the single step it took. The whole training run is 61 minutes on one RTX 5090.

![A shed at 92 of 100 items with three units bringing 19 more; a rule sells the 11 excess items before night](/imgs/blogs/kaggle-kaggriculture-solutions-12.webp)

*The numbers are illustrative; the rule is real and worth about $300 a game.*

Two guards: sell what will not fit in the shed before night, and empty backpacks on the last day. On 61 replayed lost games they "turned 6 losses into wins and no wins into losses". PPO and evolution strategies on a small offset each gave about +$1k, which he dropped because "game-to-game noise is around $4k" and only 12 to 15% of losses were within $2k.

### 8th: itwastony, re-clone then a short league

The [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-8th-place-solution) ([code](https://github.com/itwastony/kaggriculture-8th-place)) runs "lines": BC on the newest top-team seats, then APPO. Per-step BC had "95.5% top-1 accuracy" but banked almost nothing in play, because half of recorded actions are single moves; hindsight targets fixed it. The policy picks one of 5,600 (tile, operation) pairs per unit, and a hand-written executor walks there.

![Bank against an idle opponent falling from 152.6k at iteration 60 to 11.8k at iteration 420, while bank against a scripted bot slips only from 104.9k to 96.7k](/imgs/blogs/kaggle-kaggriculture-solutions-13.webp)

*The falling line is an agent learning that a lead of 30k is enough; the flat points show why the usual evaluation missed it.*

The **laziness** chart is the lesson: with reward $\text{sign}(\Delta) + 0.15 \cdot \text{clip}(\Delta/30000)$, the margin bonus saturates, and the agent stopped farming against weak opponents. Tracking bank against an idle opponent became their early warning. A rule forcing the 4th land purchase was moved from inference (where it dropped P(win) from 1.000 to between 0.22 and 0.37) into the environment during training. Classic [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law).

### 9th: tetsuya & yuanzhe & guoqin, RL abandoned for BC

The [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/from-reinforcement-learning-to-a-final-bc-agent) explains a reversal: a JAX PPO branch was running, but "the revised BC models substantially outperformed the RL models available at that stage." The final agent is an 18.4M transformer with a farm CNN, **execution-normalised labels** (ineffective commands become PASS, unfilled orders NOOP) and rolling history features over 6 to 719 turns.

![Two stacked bars: MMPQ games are 23.3% of the corpus but 70% of the training samples](/imgs/blogs/kaggle-kaggriculture-solutions-14.webp)

*One consistent teacher, the eventual winner, sampled three times beyond its share.*

Data: 4,996 trajectories from 38 submissions, sampled 70:30 MMPQ to others to emphasise "a relatively consistent group of strategies". Over 1,024 paired games each, the final model beat their earlier BC models 84.1% to 92.2% and a 37.3M BC model 76.3%.

### 10th: KawattaTaido, BC + PPO on one GPU

The [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/10th-place-bc-ppo-on-a-single-rtx-5090) ([code](https://github.com/KawattaTaido/kaggriculture-release)) is one 21.8M JAX network, BC on 2,380 games where both players were rated 2,800 or more, then about 19 hours of PPO on one RTX 5090 with whole games inside `lax.scan`.

![Two order lists filled alternately slot by slot, with the milk price stepping down after each fill; selling contested goods first captures the higher prices](/imgs/blogs/kaggle-kaggriculture-solutions-15.webp)

*The prices are illustrative; the alternating fill order is the engine's, and it rewards whoever lists first.*

Three ideas carry it. **Masking provable losses** (orders that lose money, fertiliser that adds nothing, plantings that cannot mature) was "a prerequisite": one certainly-losing legal action made PPO suppress all spending. **Slot ordering**: sell goods the opponent also holds first, "because the environment processes the two players' slots alternately and earlier slots sell at higher prices". And a **TV guard** that shrinks an update when per-turn total variation spikes, which stopped single updates from flipping the opening purchases.

### The technique matrix

![Technique matrix: ten top teams as columns, nine techniques as rows, filled, empty or question-mark cells](/imgs/blogs/kaggle-kaggriculture-solutions-16.webp)

*Read the first row, then the fifth: everyone cloned; six of ten went on to ship self-play.*

All ten top teams published (10 of 10). The full rows are the entry ticket; the varying rows (self-play, critic, rules) separate the podium from the rest.

## 7. Every other writeup

Thirty-two more solutions, grouped by approach, one line each.

**Imitation.** Yuan800 took gold with a 4.0M BC transformer on $59.78 of compute ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/gold-medalist-with-70-of-compute)). Christoffer Thimsen (19th) cloned the 1st, 3rd and 7th place teams with 12 small CNNs ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/19th-place-solo-gold-a-behaviour-clone)). monsaraida (27th) fine-tuned on 292 DSM games, and a model with better validation loss lost over 19,200 games ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/monsaraida-27th-place-solution)). D Chakraborty (47th) ensembled five FiLM-ResNets ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/47th-place-teaching-a-farming-agent-from-replays)). JB Bryant (48th) went BC, PPO, BC again for about $30 ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/48th-place-solution-policy-basin-hopping-with-ex)). Driz Lo (51st) used per-worker GRUs reset daily ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/51st-place-solution-replay-bc)). Mikhail Karchevskiy (70th) found teacher compatibility decisive: mixed-family fine-tuning lost 32/32, same-family won 107/128 ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/70th-place-solution-replay-bc-and-teacher-select)). Aleksey Kalinin (95th) added a "Herd Guard" for days 0 to 13 ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/95th-place-solution-conditional-behavioral-clonin)). Arda Barış Özten showed decoding matters: fixing thresholds and masks took the same weights from $0.1k to $75.6k ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/cloning-the-best-farmer-on-one-rtx-5070)).

**Hybrids and RL.** Sayaka Miki's team (12th) ran KL-anchored league PPO after finding that unanchored PPO beat its BC parent 111 to 17 but went 1 to 37 against the live top 5 ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/12th-place-bc-with-ppo)). MarvinTMB (13th) used a LeJEPA backbone and a win/draw/loss critic, and his agent collapsed to always buying 3 of 4 plots ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/a-good-league-is-all-you-need)). atsushi11o7 (22nd) used CDE's day-12 split with diverse opponents ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/22nd-place-behavior-cloning-and-ppo-with-diverse)). t fuku (26th) had BC emit a daily intent that a C++ "day compiler" executed ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/31th-place-currently-our-writeup-macro-bc-d)). 醇久 (28th) handed control from a learned opening to a Rust planner on day 10 ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/28th-place-gold-solution-how-we-taught-a-farm-to)). shawnYiB put an opponent-aware seller on a fixed schedule, 62.5% to 89.6% win rate ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-shawny1b)). KevlarZanderChi measured a signal-to-noise ratio of 0.06 ($42 decision effect against $665 seed noise) and fixed it with forked-simulator counterfactuals ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/rl-ppo-light-layer-on-base-layer-elo-ranke-11401)). WOOSUNG YOON explored critic-free GiGPO ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/gigpo-kaggriculture)). zoro-in-action's "3,094 Elo" writeup describes a 24x24 grid and other rules no other writeup reports, so I treat it as unreliable ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/3094-elo-with-t1-adaptive-market-preemption)).

**Search.** mtmr_s1 (32nd) used an opening book plus daily simulated annealing and beam search, no ML ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/32nd-place-solution-opening-book-and-heuristics)). nk for work raised a public planner's lookahead from 8 to 48 ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-lookahead-and-night-purchase-guard)).

**Rules.** Dmitrii Gluzdov (116th) built a prefix trie over 429 replay tapes after BC-PPO lost 0/64 to public bots ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/116th-six-weeks-of-llm-coding-agents)). Hak (bronze) tried MuZero, which fell from 460k environment steps/s to 2.4k with the network in the loop ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/bronze-from-muzero-to-a-measured-hybrid-agent)). Kefei Yan found "TICK", buying wheat in the last slot before the town eats, worth 616 per game ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/market-layers-on-a-public-agent)). Rospel lost three weeks testing only against non-reacting tapes ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/humble-solution)). yash bhaskar (275th) branched schedules on the first two shops ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/275th-place-solution-shop-based-farming-heuristics)). Sarthak Sharma (512th) used route switching on shop order ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-rank-512-bronze-how-my-agent-worke)). Tim McGarvey (573rd) restarted five times before a hand planner ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/top-6-in-my-first-kaggle-competition-a-hand-writ)). In the forum: Chris Deotte's "cow bot" copied the top teams' turn-1 cow opening ([post](https://www.kaggle.com/competitions/kaggriculture/discussion/747538)); Eesh layered waste fixes on a tape chassis ([post](https://www.kaggle.com/competitions/kaggriculture/discussion/744858)); k256.dev copied an agent keyed on the first three shops ([post](https://www.kaggle.com/competitions/kaggriculture/discussion/748305)); Tanaka Ai24 shipped an AI-coded rules bot ([post](https://www.kaggle.com/competitions/kaggriculture/discussion/749203)); Takamichi Toda wired fly-brain circuits as alarms, and a shuffled fake brain did as well ([post](https://www.kaggle.com/competitions/kaggriculture/discussion/744814)).

**42 solutions found, all covered.** Of the 32 here, 9 are imitation, 9 hybrid or RL, 2 search and 12 rules, and no rules agent with a stated rank finished in the top 100.

## 8. What did not work

- **PPO from scratch.** DSM's "collapsed"; 12th place's ended "with the starting 3,000 coins and zero harvests"; Hak's MuZero starved for throughput.
- **Validation loss as a selection metric.** DSM's 36.2M model overfit; monsaraida's lower-loss model lost; Farmcore found a rank correlation of -0.86 between validation accuracy and money over 8 versions.
- **Whole-step PPO clipping, shared critic trunks, γ = 0.999.** All DSM; the last reached "only 89 of the 720 steps".
- **Unanchored self-play.** Beat its parent, lost to the field (12th), or cycled on timing games (2nd).
- **Forcing a single macro move.** DECEM's forced 4th quadrant, cows and tomatoes each hurt alone; itwastony's forced land purchase at inference collapsed win probability.
- **Testing against tapes.** Tapes do not react; Rospel's 71.5% local became about 40% live.

## 9. Lessons, and what to do in the next game like this

1. **Clone effects, not intentions.** If the engine silently drops orders, your labels lie.
2. **Choose teachers as carefully as models.** Mixing incompatible styles hurt (70th, 12th, Farmcore).
3. **Fix the critic before blaming PPO.** Pre-warming, antisymmetric or zero-sum heads and per-decision clipping turned DSM's 0.359 into 0.542.
4. **Write the rules the network cannot learn.** Overflow, end-of-game liquidation and feed guards appear in at least five of the top ten, and DSM measured +13.6 points from them. Training them in beat bolting them on (1st).
5. **Budget honestly.** 5.5 A100-hours of imitation finished 4th; millions of self-play games bought 1st and 3rd.

**If you enter a competition like this:** port the engine exactly and test it against official traces; build a paired-seed evaluator with both seats; clone executed effects from the newest top replays; measure win rate, not loss; add self-play only with a trained critic and a KL anchor; track a cheap sanity opponent for laziness; keep your best trick off the ladder until the end.

## References

**Competition.** [Overview and rules](https://www.kaggle.com/competitions/kaggriculture/overview/description). [Leaderboard](https://www.kaggle.com/competitions/kaggriculture/leaderboard). [Organiser recap](https://www.kaggle.com/competitions/kaggriculture/discussion/751368). [Daily top episodes dataset](https://www.kaggle.com/competitions/kaggriculture/discussion/731215).

**Top-10 writeups, by rank.**
1. [M & M & P & Q](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe), [preview](https://www.kaggle.com/competitions/kaggriculture/discussion/745073), [code](https://github.com/msdsm/kaggriculture-1st-solution)
2. [Victor @ Tufa Labs](https://www.kaggle.com/competitions/kaggriculture/writeups/trading-clutch-no-b200), [code](https://github.com/vmerckle/kaggriculture), [model](https://www.kaggle.com/models/vmerckle/kaggriculture-2nd-place)
3. [DSM](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-3rd-place-dsm-solution), [summary post](https://www.kaggle.com/competitions/kaggriculture/discussion/751369), [code](https://github.com/seven320/kaggriculture-3rd-place-solution)
4. [Farmcore](https://www.kaggle.com/competitions/kaggriculture/writeups/farmcore-a-one-pass-transformer-trained-on-what-t), [preview](https://www.kaggle.com/competitions/kaggriculture/discussion/745119), [code](https://github.com/B3tMy3x/farmcore-kaggriculture)
5. [有辣条有权](https://www.kaggle.com/competitions/kaggriculture/writeups/its-sft-all-the-way-down), [code](https://github.com/definitelynotrussellkirk-bit/kaggriculture-sft)
6. [CDE](https://www.kaggle.com/competitions/kaggriculture/writeups/6th-place-write-up) (no code linked)
7. [DECEM](https://www.kaggle.com/competitions/kaggriculture/writeups/7th-place-my-solution-only-behavior-cloning-t), [preview](https://www.kaggle.com/competitions/kaggriculture/discussion/745367), [code](https://github.com/Decem-Y/kaggriculture-bc)
8. [itwastony](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-8th-place-solution), [code](https://github.com/itwastony/kaggriculture-8th-place)
9. [tetsuya & yuanzhe & guoqin](https://www.kaggle.com/competitions/kaggriculture/writeups/from-reinforcement-learning-to-a-final-bc-agent) (no code linked)
10. [KawattaTaido](https://www.kaggle.com/competitions/kaggriculture/writeups/10th-place-bc-ppo-on-a-single-rtx-5090), [code](https://github.com/KawattaTaido/kaggriculture-release)

**Imitation:** [Yuan800](https://www.kaggle.com/competitions/kaggriculture/writeups/gold-medalist-with-70-of-compute) · [19th](https://www.kaggle.com/competitions/kaggriculture/writeups/19th-place-solo-gold-a-behaviour-clone) · [27th](https://www.kaggle.com/competitions/kaggriculture/writeups/monsaraida-27th-place-solution) · [47th](https://www.kaggle.com/competitions/kaggriculture/writeups/47th-place-teaching-a-farming-agent-from-replays) · [48th](https://www.kaggle.com/competitions/kaggriculture/writeups/48th-place-solution-policy-basin-hopping-with-ex) · [51st](https://www.kaggle.com/competitions/kaggriculture/writeups/51st-place-solution-replay-bc) · [70th](https://www.kaggle.com/competitions/kaggriculture/writeups/70th-place-solution-replay-bc-and-teacher-select) · [95th](https://www.kaggle.com/competitions/kaggriculture/writeups/95th-place-solution-conditional-behavioral-clonin) · [Özten](https://www.kaggle.com/competitions/kaggriculture/writeups/cloning-the-best-farmer-on-one-rtx-5070).

**Hybrid/RL:** [12th](https://www.kaggle.com/competitions/kaggriculture/writeups/12th-place-bc-with-ppo) · [13th](https://www.kaggle.com/competitions/kaggriculture/writeups/a-good-league-is-all-you-need) · [22nd](https://www.kaggle.com/competitions/kaggriculture/writeups/22nd-place-behavior-cloning-and-ppo-with-diverse) · [26th](https://www.kaggle.com/competitions/kaggriculture/writeups/31th-place-currently-our-writeup-macro-bc-d) · [28th](https://www.kaggle.com/competitions/kaggriculture/writeups/28th-place-gold-solution-how-we-taught-a-farm-to) · [shawnYiB](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-shawny1b) · [KevlarZanderChi](https://www.kaggle.com/competitions/kaggriculture/writeups/rl-ppo-light-layer-on-base-layer-elo-ranke-11401) · [GiGPO](https://www.kaggle.com/competitions/kaggriculture/writeups/gigpo-kaggriculture) · [zoro-in-action](https://www.kaggle.com/competitions/kaggriculture/writeups/3094-elo-with-t1-adaptive-market-preemption).

**Search:** [32nd](https://www.kaggle.com/competitions/kaggriculture/writeups/32nd-place-solution-opening-book-and-heuristics) · [nk](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-lookahead-and-night-purchase-guard).

**Rules:** [116th](https://www.kaggle.com/competitions/kaggriculture/writeups/116th-six-weeks-of-llm-coding-agents) · [Hak](https://www.kaggle.com/competitions/kaggriculture/writeups/bronze-from-muzero-to-a-measured-hybrid-agent) · [553rd](https://www.kaggle.com/competitions/kaggriculture/writeups/market-layers-on-a-public-agent) · [Rospel](https://www.kaggle.com/competitions/kaggriculture/writeups/humble-solution) · [275th](https://www.kaggle.com/competitions/kaggriculture/writeups/275th-place-solution-shop-based-farming-heuristics) · [512th](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-rank-512-bronze-how-my-agent-worke) · [573rd](https://www.kaggle.com/competitions/kaggriculture/writeups/top-6-in-my-first-kaggle-competition-a-hand-writ) · [Deotte](https://www.kaggle.com/competitions/kaggriculture/discussion/747538) · [Eesh](https://www.kaggle.com/competitions/kaggriculture/discussion/744858) · [k256.dev](https://www.kaggle.com/competitions/kaggriculture/discussion/748305) · [Tanaka](https://www.kaggle.com/competitions/kaggriculture/discussion/749203) · [Toda](https://www.kaggle.com/competitions/kaggriculture/discussion/744814).

**Other code.** [12th](https://github.com/LinkinPony/kaggriculture-rl-public), [13th](https://github.com/CarsonBurke/kaggriculture). Earlier drafts: [MarvinTMB preview](https://www.kaggle.com/competitions/kaggriculture/discussion/745258), [t fuku draft](https://www.kaggle.com/competitions/kaggriculture/discussion/745783).

**Tools and papers.** [nikital7's environment speed-up notebook](https://www.kaggle.com/code/nikital7/4000x-environment-speedup-kaggriculture). [kaggriculture-cppsim](https://github.com/destbreso/kaggriculture-cppsim). [Isaiah Pressman's Orbit Wars code](https://github.com/IsaiahPressman/kaggle-orbit-wars). [Net2Net](https://arxiv.org/abs/1511.05641). [LeJEPA](https://arxiv.org/abs/2511.08544).

**Related:** [simulation-competitions](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work) · [credit-assignment](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) · [multi-agent-RL](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) · [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) · [offline-RL](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) · [reward-hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law).

**Posts linked above.** [Lux S3](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions) · [Orbit Wars](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions) · [PTCG](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions)
