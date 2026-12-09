---
title: "Reward design and credit assignment: what Kaggle's game agents were paid to do"
date: "2026-12-09"
publishDate: "2026-12-09"
description: "A cross-competition synthesis of reward design in Kaggle simulation competitions: win/loss versus shaped rewards, shaping as scaffolding that gets annealed away, zero-sum shaping for self-play, why per-unit credit assignment sank RL in Halite, how Lux S2/S3, Orbit Wars, PTCG and Kaggriculture winners set rewards and fixed the critic instead, and every reward hack the writeups report."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "reward-shaping", "credit-assignment", "reward-hacking", "self-play", "ppo", "multi-agent"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 19
---

> **TL;DR.** Every Kaggle game pays one number at the end: you won or you lost. Across the 16 competitions in this series, 35 teams in 10 of them wrote down how they turned that number into a training signal. Dense shaping kept to the end won once (WeKick, Football 2020), and only because every term was **zero-sum**. Elsewhere shaping was **scaffolding**, annealed away once the agent could win (Toad Brigade, flg, Boey), and the runner-up who kept it called that a regret. From 2025 every plotted 1st and 2nd place trained on the outcome, alone or plus one small term, and engineered the **critic** instead. Per-unit credit assignment, which sank RL in Halite, was never solved by a per-unit reward; one network acting for the whole army dissolved it. The writeups also report six reward hacks, from ships that would not move to a deck with no Energy cards.

![Final rank of 27 learned entries by the reward their final policy used: orange dense shaping holds 1st only in 2020; from 2025 every 1st and 2nd is green or purple](/imgs/blogs/game-agents-reward-design-and-credit-assignment-1.webp)

Read the chart by colour and year: orange (dense shaping to the end) sits high only in Football; inside the 2025 band the top two places are all green or purple. New to the ladder? Start with [how Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work); the sibling on cloning is [Imitation learning from replays](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays).

## 1. One bit at the end

A Kaggle simulation game pays you once. Halite IV paid banked halite at turn 400, turned into a place among four. Lux AI paid the side with more city tiles (Season 1) or lichen (Season 2) at the last turn. Kaggriculture paid +1 or -1 after step 720. The ladder rating is stricter still: it moves on win, draw or loss, never on margin.

Reinforcement learning needs more than that. A policy gradient multiplies each action's log-probability by how much better than expected things turned out. If the only feedback is one bit, 400 or 720 steps later, two problems stack up:

1. **Temporal credit.** Which of the hundreds of moves caused the win? This is the classic [credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem), and it is what [n-step returns and TD(λ)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) and a good value function exist to solve.
2. **Structural credit.** Which of the dozens of *units* caused it? In a fleet game every ship acts every turn, and they all share the same final bit.

Teams pulled three levers: change the reward (shape, decompose, make zero-sum), change who receives it (per unit or per army), or change the critic that turns it into advantages. The rest of this post sorts every documented choice into those bins.

## 2. The evidence: competition by team

Every documented entry that said how it set its reward or handled credit, from the two writeup banks and the committed competition posts. Ranks are final; PTCG ranks are Simulation ranks.

| Competition | Team (rank) | Reward or credit choice | Effect |
|---|---|---|---|
| Halite IV (2020) | Tom Van de Wiele (1st) | Deep RL on the shared score | Abandoned; won with rules |
| Halite IV | Leukocyte (5th) | DQN, actor-critic | Could not design rewards; cloned |
| Football (2020) | WeKick (1st) | Dense zero-sum shaping, multi-head value | Won by 188.3 |
| Football | SaltyFish (2nd) | Checkpoint rewards, then goals only | Checkpoint model exploitable |
| Football | Raw Beast (3rd) | Per-mode shaping, then goals only | RL worked after the switch |
| Football | TamakEri (5th) | Goals; value on tanh of goal difference | 1471.0 |
| Football | liveinparis (6th) | Goals, cards, ball zone, all zero-sum | From scratch, one workstation |
| Santa 2020 | Coffee Candy (3rd) | Level or difference reward on outcome or $p$ | Best family not stated |
| Santa 2020 | Kun Hao Yeh (10th) | Expected reward of every machine | RL became regression |
| Lux S1 (2021) | Toad Brigade (1st) | Shaped 20M steps, then +1/-1 | 146.2 clear |
| Lux S1 | RLIAYN (2nd) | Dense score derivative to the end | A stated regret |
| Lux S2 (2023) | flg (4th) | ~65M shaped steps, then zero-sum terms | Best RL agent |
| Lux S2 | Deimos (10th) | Three phases, dense to sparse | Stuck near 1900 |
| Lux S2 | SiestaGuru (3rd, rules) | Parameters tuned on in-game targets | Units died on purpose |
| Lux S3 (2025) | Flat Neurons (1st) | ±1 per match, ±2.5 points; reward scaling | About 400 clear |
| Lux S3 | Frog Parade (2nd) | Sparse ±1; value sees both teams | Per-unit value failed |
| Lux S3 | OneUpKiwi (5th) | Shaped curriculum; shaped beat sparse | The exception |
| Lux S3 | EcoBangBang (6th) | Zero-sum value baseline | RL worked 16 days out |
| Lux S3 | Boey (10th) | Sparse for the last 10% | "Significant" gains |
| Lux S3 | 3Comets (14th) | Point difference | No ambushes |
| Orbit Wars (2026) | Isaiah (1st) | +1 winner, -1 each loser | 1865.1 |
| Orbit Wars | Hober Malloc (2nd) | +1 early win, +0.5 at the limit | Cured passivity |
| Orbit Wars | Felix M Neumann (3rd) | +1, -1/3 per loser | Zero-sum |
| Orbit Wars | Jake Will (4th) | Places +1, 0, -0.5, -1 | 1758.2 |
| Orbit Wars | flg (6th) | Dense model distilled into big one | Shaping as teacher |
| Orbit Wars | Audun & Eirik (7th) | Shaping as an experiment | Rejected |
| PTCG (2026) | palsystem (2nd) | ±1, oracle critic | 1297.8 |
| PTCG | Unown Gradiant (3rd) | Terminal, oracle critic; prize shaping | Shaping did not help |
| PTCG | flg (4th) | ±1, loss/draw/win critic | 1266.1 |
| PTCG | KawattaTaido (6th) | ±1 plus ±0.1 per prize | 1229.5 |
| PTCG | Luca (1st) | Automatic deck builder | Deck with no Energy |
| Kaggriculture (2026) | M & M & P & Q (1st) | Zero-sum value head, pretrained | 5890.3 |
| Kaggriculture | DSM (3rd) | Win/loss; critic fixes | Win rate 0.359 to 0.542 |
| Kaggriculture | CDE (6th) | Outcome plus tanh margin | Not measured |
| Kaggriculture | itwastony (8th) | Sign plus saturating margin | Lazy when ahead |
| Maze Crawler (2026) | Genematon (3rd) | Win plus small energy term | Removals helped |

Five rows reached 1st with RL: WeKick, Toad Brigade, Flat Neurons, Isaiah, and the hybrid M & M & P & Q. Only WeKick kept dense shaping to the end. Isaiah used the outcome alone, Flat Neurons the outcome plus points, Toad Brigade the outcome after a shaping phase; the Kaggriculture winners do not state their reward line, but their fix sits in the critic.

## 3. Win/loss or shaped: both were right once

### Football: dense, and zero-sum

Google Research Football gave each agent one player in a 3,000-step match where goals are rare, so a random agent almost never sees a reward. [WeKick](https://www.kaggle.com/competitions/google-football/discussion/202232) shaped it: ±0.2 when possession changes, ±0.2 for a slide, ±0.001 per step of holding the ball, +0.1 per pass in a move that ends in a goal, plus style rewards "purely for diversity" to grow a league (the league itself belongs to the sibling post [*Self-play, leagues and opponent pools*](/blog/machine-learning/learn-from-kaggle/game-agents-self-play-leagues-and-opponent-pools)).

[Raw Beast](https://www.kaggle.com/competitions/google-football/discussion/200709) went the other way: their RL only took off once they dropped per-mode rewards for plain goals scored and conceded. Both finished top three. The reconciliation is the starting point. Raw Beast began from a behaviour clone that already scored, so goals were not sparse for them; WeKick started from nothing. **Shaping substitutes for a competent starting policy.**

### Lux AI Season 1: scaffolding versus a crutch

[RL is all you need](https://www.kaggle.com/competitions/lux-ai-2021/writeups/rl-is-all-you-need-rliayn-s-approach-online-deep-r) (2nd) rewarded the per-step change of a hand-built score: resources farmed, territory reachable first, city tiles that would survive, and ±50 for the result. Pure win/loss from random play reached only about 1200. [Toad Brigade](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc) (1st) shaped only for the first 20M steps on an 8-block net, then trained a 16-block net on +1/-1 with the 8-block net as KL teacher, then a 24-block net the same way. RLIAYN called that "a really good idea" and wished they had switched too.

RLIAYN's form, $r_t = \text{score}(s_{t+1}) - \text{score}(s_t)$, is almost the safe kind. Summed over a game it telescopes to final score minus starting score: reward arrives earlier without changing the total. That is potential-based shaping ([Ng, Harada and Russell, 1999](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf)), which leaves the optimal policy unchanged. The catch is the potential. RLIAYN's score includes farming and territory, which correlate with winning but are not winning, so the agent still optimises a human's opinion of the game. Toad Brigade kept that opinion only long enough to bootstrap.

## 4. Make every shaped term zero-sum

Self-play makes shaping dangerous in one specific way: pay +0.2 for winning the ball and two copies of the agent can hand it back and forth forever.

![Two players trade the ball 200 times: naive shaping pays the pair +40.0, zero-sum shaping pays 0.0](/imgs/blogs/game-agents-reward-design-and-credit-assignment-4.webp)

Compare the two totals. Naive shaping pays the colluding pair +40.0, forty goals' worth; WeKick's rule charges the other side whatever one side earns, so the loop nets zero. That is [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law) closed by bookkeeping. The rule recurs:

- **liveinparis** (Football 6th, [writeup](https://www.kaggle.com/competitions/google-football/discussion/201376)): goals ±5, cards ±1, a ball-zone term up to ±0.006 per step, all zero-sum. Over 3,000 steps the zone term adds at most 18, a push forward that never rivals goals.
- **Coffee Candy** (Santa 3rd, [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/220634)): "difference" rewards $f(\text{me}) - f(\text{opponent})$ beside "level" ones.
- **Deimos** (Lux S2 10th, [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/deimos-10th-place-deimos-s-rl-approach)): +0.4 per heavy robot, -0.5 per lost factory, **everything cancelled on a loss**.
- **flg** (Lux S2 4th, [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/flg-flg-s-approach-deep-reinforcement-learning-wit)): zero-sum result, relative lichen, factories and units after shaping.
- **EcoBangBang** (Lux S3 6th, [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/ecobangbang-ecobangbang-s-approach-yet-another-rl-)): RL failed for 50+ days, never above 700, until a **zero-sum value baseline** from IsaiahP's Season 1 code: "it's just not enough... to make the reward function zero-sum." The value must be zero-sum too (section 7).

## 5. Reward annealing: shaping as scaffolding

![Seven team lanes where orange shaped phases give way to green outcome phases; RLIAYN stays orange, OneUpKiwi ends orange](/imgs/blogs/game-agents-reward-design-and-credit-assignment-5.webp)

Read each lane left to right (widths schematic). Five of seven end green. RLIAYN, the lane that never changes colour, named it a regret; OneUpKiwi is the honest exception.

- **Toad Brigade**: shaped for 20M steps, then win/loss, each bigger net distilled from the smaller. The KL keeps the student from forgetting what shaping taught as the reward goes sparse.
- **flg** (Lux S2): "about 65M steps of heavily shaped rewards", then the zero-sum mix. Bids and placements were about 1% of steps, so a dedicated actor upsampled them: credit assignment by data balancing.
- **Deimos**: dense with scripted spawning, dense with learned spawning, then sparse.
- **SaltyFish** (Football 2nd, [writeup](https://www.kaggle.com/competitions/google-football/writeups/saltyfish-saltyfish-current-2nd-place-solution)): the built-in bot with checkpoint rewards for advancing the ball ([Kurach et al., 2019](https://arxiv.org/abs/1907.11180)), then self-play on goals alone.
- **kutopon** (Football 59th, [writeup](https://www.kaggle.com/competitions/google-football/discussion/200945)): the only automatic anneal. The checkpoint reward decayed whenever average reward passed 1.
- **Boey** (Lux S3 10th, [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/boey-10th-place-solution-boey-end-to-end-jax-rl)): sparse for only the last 10% "still led to significant performance gains."
- **OneUpKiwi** (Lux S3 5th, [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/oneupkiwi-kiwis-xlstm-agent-5th-place-solution)): shaped to sparse across map sizes, then a bigger model distilled and trained about 800M steps on shaped reward, "which here beat sparse."

flg's Orbit Wars variant ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/6th-rl-league-search-with-a-custom-edge-atte)) changes the mechanism: a small dense-reward model was distilled into the big one by teacher KL, so the big model never optimised the shaped reward at all. Why drop shaping if it telescopes? Because no team's potential is exactly right. Once the agent wins sometimes, the outcome carries enough signal, and every shaped term left can only pull toward the human's model of the game.

## 6. Per-unit credit assignment, and why it sank RL in Halite

[Tom Van de Wiele](https://www.kaggle.com/competitions/halite/discussion/183543), Halite IV winner: "after spending a month trying to get the ships to do anything different from standing still, I decided to move on with pain in my heart. It turns out that the credit assignment part is very hard to get right with an arbitrary number of units (ships/bases), a long episode duration and a dynamic opponent pool."

![A Halite crop where four ships deposit, escort, mine and block under one shared +1; a toy chart where one ship's signal falls from 1.00 to 0.13 as ships go from 1 to 64](/imgs/blogs/game-agents-reward-design-and-credit-assignment-2.webp)

On the left, S1 banks 300 halite, but S2's escort made that possible, S3's mining feeds the next trip and S4 kept an enemy off the base. The game pays one number to the player. A shared per-ship policy then trains every ship on a reward that mostly reflects what the *other* ships did. The right panel quantifies "mostly" with this toy (illustrative, not any team's code): each ship's move adds +1 or -1 to the team reward, and we ask how well that reward tells ship 0 about its own move.

```python
# Illustrative toy, not any team's code.
# N ships share one team reward R = sum of each ship's contribution.
# Ship 0 wants to learn whether its own move was good. How noisy is R as a
# signal about ship 0's move, and how many games until a REINFORCE-style
# estimate of ship 0's gradient points the right way 95% of the time?
import random

def corr_own_vs_team(n_ships, games=20000, rng=random.Random(0)):
    xs, ys = [], []
    for _ in range(games):
        c = [rng.choice((-1, 1)) for _ in range(n_ships)]
        xs.append(c[0]); ys.append(sum(c))
    mx, my = sum(xs) / games, sum(ys) / games
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs); vy = sum((y - my) ** 2 for y in ys)
    return cov / (vx * vy) ** 0.5

def games_for_right_sign(n_ships, target=0.95, trials=400, rng=random.Random(1)):
    for games in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        right = 0
        for _ in range(trials):
            g = 0.0
            for _ in range(games):
                c = [rng.choice((-1, 1)) for _ in range(n_ships)]
                g += c[0] * sum(c)          # score-function estimate for ship 0
            right += 1.0 if g > 0 else (0.5 if g == 0 else 0.0)
        if right / trials >= target:
            return games
    return None

for n in (1, 4, 16, 64):
    print(f"{n:>3} ships: corr(own move, team reward) = {corr_own_vs_team(n):.2f}, "
          f"games for a 95%-right gradient sign = {games_for_right_sign(n)}")
```

```console
  1 ships: corr(own move, team reward) = 1.00, games for a 95%-right gradient sign = 1
  4 ships: corr(own move, team reward) = 0.51, games for a 95%-right gradient sign = 16
 16 ships: corr(own move, team reward) = 0.24, games for a 95%-right gradient sign = 64
 64 ships: corr(own move, team reward) = 0.13, games for a 95%-right gradient sign = 256
```

The correlation falls as ${1/\sqrt{N}}$ and the games needed grow roughly linearly with fleet size, for *one* decision with no delay. Add 400 steps, a fleet that changes size and opponents that change too, and a month buys ships that stand still: a safe local optimum under a noisy reward (our reading, not Tom's). [Leukocyte](https://www.kaggle.com/competitions/halite/discussion/183704) (5th) hit the same wall, "struggled in assigning proper rewards" for converting and group hunting, both actions whose payoff lands on *other* units later, and switched to cloning, which turns credit into labels.

**Dissolved, not solved.** Nobody published a per-unit reward that worked. Isaiah Pressman of Toad Brigade rejected per-unit RL because "it is not so clear how to assign reward to the independent units", and built one network that outputs an action on every square. The turn's log-probability is the sum over acting units, the log of the army's joint move, so one reward pushes on one joint action and structural credit becomes ordinary temporal credit (the encoding side is the sibling post [*One network for every unit: observation encoding*](/blog/machine-learning/learn-from-kaggle/game-agents-observation-encoding-multi-unit)). Later attempts to go back failed: [Frog Parade](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/frog-parade-frog-parade-s-solution)'s per-unit value factorisation "never worked", and [3Comets](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/3comets-multi-agent-rl-silver-solution-by-3comets-) plateaued with per-unit recurrent policies until [MAPPO](https://arxiv.org/abs/2103.01955), whose centralised critic is a shared value for decentralised actors. [DSM](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-3rd-place-dsm-solution) (Kaggriculture 3rd) met the joint action inside PPO: 31 decisions per step make the step's ratio a product of 31 ratios, so one change saturates the clip for all; **per-decision clipping** keeps the other 30 learning.

## 7. One bit 720 steps away: fix the critic

![Terminal reward weight on a log scale: lambda 0.97 gives 0.48 at 24 steps back, 6.7e-4 at 240, 3.2e-10 at 718; gamma 0.8 gives 0.11 at 10](/imgs/blogs/game-agents-reward-design-and-credit-assignment-3.webp)

Follow the green curve to the right edge. With GAE λ = 0.97 and an untrained value head, the Kaggriculture winners [computed](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe) that the win reaches the first step with weight ${0.97^{718} \approx 3.2 \times 10^{-10}}$ (recomputed: 3.18e-10). The blue curve is HandyRL's Hungry Geese config, γ = 0.8: a deliberately short horizon where the next few moves decide survival. By 2025 the winners kept the reward honest and engineered the critic:

- **Zero-sum value heads.** M & M & P & Q set $V_0 = \tanh((z_0 - z_1)/2)$, so $V_1 = -V_0$ by construction, borrowed from Isaiah Pressman's [Orbit Wars code](https://github.com/IsaiahPressman/kaggle-orbit-wars). A critic that cannot believe both players are winning removes a class of errors.
- **Pre-warmed critics.** They pretrained the value with the policy frozen, the direct answer to the curve. DSM did too.
- **Critics that see more than the actor.** Frog Parade's value head saw both teams, "a deliberate cheat" never used at test time. [palsystem](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788449799640) and [Unown Gradiant](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/team-unown-gradiant-solution-all-decks-on-hand) built oracle critics after [PerfectDou](https://arxiv.org/abs/2203.16406) that see hidden cards. DSM's antisymmetric critic $V = \frac{1}{2}(v(o) - v(o'))$ reads the opponent's observation in training only: [centralised training, decentralised execution](/blog/machine-learning/reinforcement-learning/maddpg-centralised-training-decentralised-execution).
- **Measured together.** DSM's pre-warming, per-decision clipping and antisymmetric critic took league win rate from **0.359 to 0.542**, reward still pure win/loss.
- **Decomposed and distributional values.** WeKick gave reward components their own heads and discounts ([Ye et al., 2020](https://arxiv.org/abs/2011.12692)): slides are explained by the last few actions, goals by long sequences. flg used a loss/draw/win critic in PTCG ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1782463123738)) and a 51-bin histogram value that "beat MSE" in Orbit Wars.
- **Scaled returns.** [Flat Neurons](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/flat-neurons-1st-place-approach-by-flat-neurons) kept returns near [-5, +5] with a multiplier from a sliding average over about 5,000 batches, whether the agent scored rarely or constantly.

## 8. Multi-player games: what should a loss cost?

![Four-player rewards by place: Isaiah sums to -2, Felix to 0, Jake Will to -0.5; inset, Hober Malloc pays +1 for an early win and +0.5 at the limit](/imgs/blogs/game-agents-reward-design-and-credit-assignment-6.webp)

Compare the sums. [Isaiah](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin) (1st) paid -1 to every loser, [Felix M Neumann](https://www.kaggle.com/competitions/orbit-wars/writeups/3rd-place-ab-in-den-orbit) (3rd) -1/3 so the game sums to zero, and [Jake Will](https://www.kaggle.com/competitions/orbit-wars/discussion/723325) (4th) ranked the losers. The ladder scores only finishing order, so all three are defensible, and the top of the table did not hinge on the choice.

The inset matters more. [Hober Malloc](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars) (2nd) had agents that "never launched" and 4-player games where "the four agents neutralized each other". Part of the cure was a **tempo term**, +1 for a win before turn 500 but +0.5 at the limit, alongside a 5x larger entropy coefficient on the launch head. Felix met the mirror failure, tiny-fleet spam, and fixed it by annealing entropy, "by far the most important knob". One team fixed passivity in the reward, the other in the entropy schedule.

## 9. Small terms beside the result

The purple class in the hero chart is the modern compromise. Flat Neurons tried ten shaped rewards and kept ±1 per match plus ±2.5 over the game for points (best case 5 × 1 + 2.5 = +7.5), to stop "do nothing" stagnation once a game looks decided. [KawattaTaido](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787373273295) (PTCG) paid ±0.1 per prize card. The risk is where a margin term saturates.

![Reward against final margin: CDE's curve is flat by a 6,000 lead, itwastony's rises to 1.15 at 30,000 and stays flat](/imgs/blogs/game-agents-reward-design-and-credit-assignment-7.webp)

Look where each curve goes flat. [CDE](https://www.kaggle.com/competitions/kaggriculture/writeups/6th-place-write-up) paid ${0.5 \cdot \text{outcome} + 0.5 \tanh(\Delta/2000)}$, already 0.88 at a 2,000 lead. [itwastony](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-8th-place-solution) paid $\text{sign}(\Delta) + 0.15 \cdot \text{clip}(\Delta/30000)$, and the agent learned the flat part: against weak opponents it stopped farming once far enough ahead. Win rate could not see it, because the agent still won; tracking bank against an *idle* opponent became their early warning. [3Comets](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/3comets-multi-agent-rl-silver-solution-by-3comets-)' point-difference reward failed the other way: agents never sacrificed points for an ambush. A margin reward is a different game from the one the ladder scores.

## 10. Denoise the reward: Santa's lesson

Santa 2020's simulator knows each machine's true payout probability, so the observed coin flip is a noisy sample of a number you can read. [Kun Hao Yeh](https://www.kaggle.com/competitions/santa-2020/discussion/220525) (10th) trained on the **expected** reward of every machine, 100 labels per step instead of one noisy one; Coffee Candy rewarded the probability $p$ or a focal $p^{\alpha}$; the [16th-place team](https://www.kaggle.com/competitions/santa-2020/discussion/217020) used a zero-sum expected-value reward. And [nagiss](https://www.kaggle.com/competitions/santa-2020/discussion/218453) (1st) evaluated on win rate, not mean reward, because the rating counts only wins. Where the engine exposes a less noisy quantity, reward it: the oracle critic's idea, moved into the reward.

## 11. Reward hacks the writeups report

![Six redrawn scenes: idle Halite ships, a dribbler who never passes, a Lux robot walking to its death, a deck with no Energy, an unworked farm 30k ahead, ships that never wait in ambush](/imgs/blogs/game-agents-reward-design-and-credit-assignment-8.webp)

Each panel is a policy doing what it was paid for:

1. **Ships that would not move** (Halite 1st's month of deep RL).
2. **Dribble everywhere** (SaltyFish's checkpoint model): it beat the hard bot by more than ten goals yet was "weak and easy to exploit". Their style rewards changed the play, "but no strong model."
3. **Units that die on purpose** ([SiestaGuru](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/siestaguru-final-notes-and-parameter-tweaking), Lux S2 3rd): a *rules* bot whose ~1,500 parameters were tuned against in-game targets; optimise the share of turns spent digging and combat units "may start dying on purpose". Goodhart applies to any optimiser.
4. **A deck with no Energy** ([Luca](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000), PTCG 1st): a deck builder found a deck that won by deck-out until opponents adapted.
5. **Lazy when ahead** (itwastony). They also moved a rule forcing the 4th land purchase from inference, where it cut P(win) from 1.000 to between 0.22 and 0.37, into the training environment so the policy could learn around it.
6. **No ambushes** (3Comets).

Two meta-moves are worth copying. [Victor @ Tufa Labs](https://www.kaggle.com/competitions/kaggriculture/writeups/trading-clutch-no-b200) (Kaggriculture 2nd) kept his wheat-trading routine out of every RL run, since self-play gets stuck on it: you "might waste many GPU hours just trying to sell wheat right before your opponent" for a ten-dollar gain "instead of just producing more tomatoes." And [KawattaTaido](https://www.kaggle.com/competitions/kaggriculture/writeups/10th-place-bc-ppo-on-a-single-rtx-5090) (Kaggriculture 10th) found one certainly-losing legal action made PPO suppress all spending; masking provable losses was "a prerequisite".

## 12. The technique matrix

![Technique matrix, 35 teams in 10 competitions by 11 reward and credit techniques, with row totals](/imgs/blogs/game-agents-reward-design-and-credit-assignment-9.webp)

Read the totals at the right, counted from the cells over 35 teams. Outcome only: 12 (plus a "?" for the Kaggriculture winners). Zero-sum reward or value: 10. Small extra term: 9. Shaping first, then removed: 7; tried and rejected: 6; so 13 teams moved *away* from shaping and 5 kept it to the end. Privileged critic and value-side tricks: 4 each. Per-unit credit tried and failed: 3; tried and worked: 0. Reward hack: 4 (Halite's idle ships sit under per-unit credit; SiestaGuru has no RL column). Denoised reward: 2, both Santa. An empty cell means the writeup does not report it.

## 13. What did not work

- **Per-unit rewards or values**: Halite 1st and 5th, Frog Parade. No exception in ten competitions.
- **Per-mode, checkpoint and style rewards**: Raw Beast, SaltyFish.
- **Shaping as a controlled experiment**: [Orbit Wars 7th](https://www.kaggle.com/competitions/orbit-wars/writeups/7th-place-solution-how-structured-experiments-sa) ran about 200 experiments and shaping won 34.6% against baseline; [11th](https://www.kaggle.com/competitions/orbit-wars/writeups/11th-place-solution-standing-on-the-shoulders-of) and [72nd](https://www.kaggle.com/competitions/orbit-wars/writeups/gpu-poor-ppo-rich-a-top-2pct-72th-pure-self-play) dropped it too. Prize-card shaping (Unown Gradiant), ten shaped terms (Flat Neurons).
- **Reward "improvements"**: [Genematon](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-3rd-place-solution-writeup) (Maze Crawler 3rd): "Several of the reward 'improvements' were really just removals."
- **Many-phase schemes**: Deimos, "stuck around 1900" for two months: "if you did wrong in one component, you just get a bad ELO score silently."

## 14. Every other writeup that discussed reward

Alexander Samarin (Kore 34th, [writeup](https://www.kaggle.com/competitions/kore-2022/discussion/339774)) fine-tuned a clone with +1/-1 RL: it "helped to stabilize inference" and little more. Daewoo Myoung (Hungry Geese 6th, [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/daewoo-myoung-6th-place-solution)) scored checkpoints +5, +1, -1, -5 by place, reward design for model selection. The Hungry Geese winners' post is deleted, so their final reward is unknown. That covers every reward discussion I found searching both banks and all 16 competition posts.

## 15. Lessons

1. **Start from the outcome.** From 2025 the top places trained on the result, alone or with one small term. (Flat Neurons, Isaiah, DSM, palsystem.)
2. **If you shape, plan the anneal on day one**, and distil the big model from the shaped one. (Toad Brigade, flg, Boey; RLIAYN's regret.)
3. **In self-play, make reward and value zero-sum.** (WeKick, EcoBangBang, Kaggriculture 1st and 3rd.)
4. **Assign one reward to one joint action, not one per unit.** (Toad Brigade; Halite; Frog Parade.)
5. **Put the engineering into the critic.** DSM moved 0.359 to 0.542 without touching the reward.
6. **Test for the hack win rate cannot see**, against idle or weak opponents. (itwastony, SaltyFish.)

**If you enter a competition like this:** count units and steps, and if both are large start from imitation or a whole-board policy; compute $\lambda^{T}$ for your episode and pretrain the value if it is tiny; write shaped terms zero-sum, cancel them on a loss and give them an end date; prefer a tempo or small points term to a saturating margin; reward expected values where the engine exposes them; mask provably losing actions.

Neighbouring levers are in the sibling posts [*Self-play, leagues and opponent pools*](/blog/machine-learning/learn-from-kaggle/game-agents-self-play-leagues-and-opponent-pools) and [*Search under a time budget*](/blog/machine-learning/learn-from-kaggle/game-agents-search-under-a-time-budget), and the capstone [*Rules, search or RL: the Kaggle game-agents playbook*](/blog/machine-learning/learn-from-kaggle/rules-search-or-rl-kaggle-game-agents-playbook).

## References

**Writeups, by competition and rank**

- Halite IV: [1st Tom Van de Wiele](https://www.kaggle.com/competitions/halite/discussion/183543) ([code](https://github.com/ttvand/Halite)) · [5th Leukocyte](https://www.kaggle.com/competitions/halite/discussion/183704) ([code](https://github.com/panpanzhouhouston/HaliteIV))
- Football: [1st WeKick](https://www.kaggle.com/competitions/google-football/discussion/202232) · [2nd SaltyFish](https://www.kaggle.com/competitions/google-football/writeups/saltyfish-saltyfish-current-2nd-place-solution) · [3rd Raw Beast](https://www.kaggle.com/competitions/google-football/discussion/200709) · [5th TamakEri](https://www.kaggle.com/competitions/google-football/writeups/tamakeri-tamakeri-5th-place-solution) · [6th liveinparis](https://www.kaggle.com/competitions/google-football/discussion/201376) · [59th kutopon](https://www.kaggle.com/competitions/google-football/discussion/200945)
- Santa 2020: [1st nagiss](https://www.kaggle.com/competitions/santa-2020/discussion/218453) · [3rd Coffee Candy](https://www.kaggle.com/competitions/santa-2020/discussion/220634) · [10th Kun Hao Yeh](https://www.kaggle.com/competitions/santa-2020/discussion/220525) · [16th self-play RL](https://www.kaggle.com/competitions/santa-2020/discussion/217020)
- Hungry Geese: [6th Daewoo Myoung](https://www.kaggle.com/competitions/hungry-geese/writeups/daewoo-myoung-6th-place-solution)
- Lux AI S1: [1st Toad Brigade](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc) · [2nd RLIAYN](https://www.kaggle.com/competitions/lux-ai-2021/writeups/rl-is-all-you-need-rliayn-s-approach-online-deep-r)
- Kore 2022: [34th Samarin](https://www.kaggle.com/competitions/kore-2022/discussion/339774)
- Lux AI S2: [3rd SiestaGuru](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/siestaguru-final-notes-and-parameter-tweaking) · [4th flg](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/flg-flg-s-approach-deep-reinforcement-learning-wit) · [10th Deimos](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/deimos-10th-place-deimos-s-rl-approach)
- Lux AI S3: [1st Flat Neurons](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/flat-neurons-1st-place-approach-by-flat-neurons) · [2nd Frog Parade](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/frog-parade-frog-parade-s-solution) · [5th OneUpKiwi](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/oneupkiwi-kiwis-xlstm-agent-5th-place-solution) · [6th EcoBangBang](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/ecobangbang-ecobangbang-s-approach-yet-another-rl-) · [10th Boey](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/boey-10th-place-solution-boey-end-to-end-jax-rl) · [14th 3Comets](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/3comets-multi-agent-rl-silver-solution-by-3comets-)
- Orbit Wars: [1st Isaiah](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin) ([code](https://github.com/IsaiahPressman/kaggle-orbit-wars)) · [2nd Hober Malloc](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars) · [3rd Felix](https://www.kaggle.com/competitions/orbit-wars/writeups/3rd-place-ab-in-den-orbit) · [4th Jake Will](https://www.kaggle.com/competitions/orbit-wars/discussion/723325) · [6th flg](https://www.kaggle.com/competitions/orbit-wars/writeups/6th-rl-league-search-with-a-custom-edge-atte) · [7th Audun & Eirik](https://www.kaggle.com/competitions/orbit-wars/writeups/7th-place-solution-how-structured-experiments-sa) · [11th](https://www.kaggle.com/competitions/orbit-wars/writeups/11th-place-solution-standing-on-the-shoulders-of) · [72nd](https://www.kaggle.com/competitions/orbit-wars/writeups/gpu-poor-ppo-rich-a-top-2pct-72th-pure-self-play)
- PTCG AI Battle: [Luca](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000) · [palsystem](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788449799640) · [Unown Gradiant](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/team-unown-gradiant-solution-all-decks-on-hand) · [flg](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1782463123738) · [KawattaTaido](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787373273295)
- Kaggriculture: [1st M&M&P&Q](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe) · [2nd Victor](https://www.kaggle.com/competitions/kaggriculture/writeups/trading-clutch-no-b200) · [3rd DSM](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-3rd-place-dsm-solution) · [6th CDE](https://www.kaggle.com/competitions/kaggriculture/writeups/6th-place-write-up) · [8th itwastony](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-8th-place-solution) · [10th KawattaTaido](https://www.kaggle.com/competitions/kaggriculture/writeups/10th-place-bc-ppo-on-a-single-rtx-5090)
- Maze Crawler: [3rd Genematon](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-3rd-place-solution-writeup)

**Papers.** [Ng, Harada, Russell 1999, potential-based shaping](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf) · [Ye et al. 2020, multi-head value](https://arxiv.org/abs/2011.12692) · [Kurach et al. 2019, Google Research Football](https://arxiv.org/abs/1907.11180) · [PerfectDou](https://arxiv.org/abs/2203.16406) · [MAPPO](https://arxiv.org/abs/2103.01955)

**Series posts.** [Simulation competitions](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work) · [Imitation from replays](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays)

**RL background.** [Credit assignment](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) · [n-step and TD(λ)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) · [Reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law) · [CTDE](/blog/machine-learning/reinforcement-learning/maddpg-centralised-training-decentralised-execution)

**Wave 4 posts.** [Self-play](/blog/machine-learning/learn-from-kaggle/game-agents-self-play-leagues-and-opponent-pools) · [Encoding](/blog/machine-learning/learn-from-kaggle/game-agents-observation-encoding-multi-unit) · [Search](/blog/machine-learning/learn-from-kaggle/game-agents-search-under-a-time-budget) · [Playbook](/blog/machine-learning/learn-from-kaggle/rules-search-or-rl-kaggle-game-agents-playbook)
