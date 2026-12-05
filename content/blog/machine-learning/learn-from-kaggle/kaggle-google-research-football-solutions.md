---
title: "Google Research Football on Kaggle: the competition deep RL was built for, and why it won"
date: "2026-12-03"
publishDate: "2026-12-03"
description: "In 2020 every top-3 team in Google Research Football used deep RL, and WeKick won by 188 rating points with PPO, zero-sum shaped rewards and a league of styles. What WeKick, SaltyFish and Raw Beast did, why this game handed RL a gift that Halite never did, and the lessons that transfer."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "google-research-football", "self-play", "league-training", "ppo", "impala", "reward-shaping", "behaviour-cloning"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 23
---

> **TL;DR.** Google Research Football with Manchester City F.C. (September to December 2020, 1,138 teams, $6,000 in prizes) asked each agent to steer one footballer in a full 11-vs-11 match. **WeKick (Tencent) won with 1785.8**, 188.3 rating points ahead of SaltyFish (NetEase Fuxi, 1597.5), with Raw Beast (Tom Van de Wiele and dott) third at 1564.3. All three used deep RL. WeKick's recipe: PPO with an LSTM, zero-sum shaped rewards, GAIL to copy a rival, and an AlphaStar-style league of styles. **Winning family: RL self-play.** **The one lesson:** RL wins a ladder when the game removes multi-unit credit assignment and observations are cheap; then opponent diversity, not network depth, separates first from second.

![The approach strip: Google Research Football (2020) was won by the RL self-play family](/imgs/blogs/kaggle-google-research-football-solutions-1.webp)

The strip above is the series' mental model: each competition post lights one of five families. Halite IV, a few weeks earlier, was won by rules after its winner spent a month failing to make RL work. Then Google Brain and Manchester City put a football simulator on Kaggle, and for the first time the light jumped right. Raw Beast, a team that had already won simulation competitions with hand-written bots, called it "the first competition that really required reinforcement learning (RL) to excel"; their rule-based attempt "quickly became clear that this was not going to scale." One ladder detail matters throughout: **the rating ignores the margin of victory.** A 5 to 0 counts the same as a 1 to 0.

## 1. The game in 60 seconds

![Game card: you control one of eleven players, chosen automatically, with 19 discrete actions per step over 3,000 steps](/imgs/blogs/kaggle-google-research-football-solutions-2.webp)

A full eleven-a-side match in Google's Research Football physics engine, with offsides, cards and tiring players. But you do not coach the team. You are plugged into **one player at a time**: the ball carrier when your side has the ball, the player nearest the ball when it does not. The built-in game AI drives your other ten teammates, and the opponent's agent does the same on its side.

Each step you pick one of **19 discrete actions**: eight movement directions plus idle, four ball actions (short pass, long pass, high pass, shot), three modifiers (sprint, dribble, sliding), and three "release" actions that cancel a held direction, sprint or dribble. A match is **3,000 steps**, two halves of 1,500, with no side swap at half time. Observations are mirrored so your agent always attacks left to right.

Now the same thing as an [MDP](/blog/machine-learning/reinforcement-learning/markov-decision-processes):

| Component | Google Research Football on Kaggle |
| --- | --- |
| State | Full raw observation: all 22 positions and directions, ball, tiredness, cards, score, game mode |
| Action | 19 discrete actions for the one active player |
| Reward | +1 / -1 per goal; the match result (win, draw, loss) drives the ladder rating |
| Horizon | 3,000 steps |
| Opponent | Another team's submitted agent, matched by rating |
| Per-step budget | `actTimeout = 0.5` s in today's `kaggle-environments`; s_toppo's writeup names a "0.5sec/f restriction", the only 2020 source we have |
| Submission | 100 MB maximum, 5 submissions per day |

Raw Beast's agents took 0.01 to 0.15 s per action. No top writeup describes search at decision time: each agent is a learned policy queried once per step.

## 2. What made it hard, and what made it RL-friendly

**The hard part is the horizon.** A goal is the only true reward, and goals are rare events inside a 3,000-step match. An agent that starts out random almost never scores, so the gradient signal is close to zero for a long time. That is the [credit-assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) in its purest form: which of the thousands of actions before this goal deserves credit for it?

Sticky actions (a held sprint or direction persists until released), tiredness and cards also make the raw observation not quite Markov, which is why every top team hand-extended its features.

Yet compared with the competition just before it, football handed RL three gifts:

| Property | Halite IV (won by rules) | Google Research Football (won by RL) |
| --- | --- | --- |
| Units you control | Many ships and shipyards at once | Exactly one player, picked for you |
| Credit assignment across units | The core problem: which ship caused the gain? | None: one actor per step |
| Observation cost | Spatial board | A vector of about 115 numbers, cheap to simulate |
| Hand-coded bot quality | A strong human strategy fits in rules | Rules "not going to scale" (Raw Beast) |
| Learning signal | Halite collected, team-level | Goals, plus easy-to-define dense events (possession, passes) |

The second row decided it: the Halite winner blamed per-unit credit assignment for RL's failure, and football removed that problem by construction. The third row decided who could compete: cheap vectors meant thousands of CPU simulators with no GPU in the loop.

## 3. The scorecard

![Final leaderboard ratings for the top 7, coloured by family: WeKick's 188-point lead is larger than the whole gap from 2nd to 7th](/imgs/blogs/kaggle-google-research-football-solutions-3.webp)

| Rank | Team | Rating | Family | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | WeKick (Tencent) | 1785.8 | RL self-play + league | PPO + LSTM, zero-sum shaped rewards, GAIL clone of a rival, league of styles | [writeup](https://www.kaggle.com/competitions/google-football/discussion/202232) |
| 2 | SaltyFish (NetEase Fuxi) | 1597.5 | RL, curriculum then self-play | IMPALA vs built-in bot with checkpoint rewards, then self-play; dropped action masks late | [writeup](https://www.kaggle.com/competitions/google-football/writeups/saltyfish-saltyfish-current-2nd-place-solution) |
| 3 | Raw Beast | 1564.3 | Hybrid: clone then RL | Behaviour-clone top bots, then IMPALA with a KL leash to the clone; goal-only reward | [writeup](https://www.kaggle.com/competitions/google-football/discussion/200709) |
| 4 | zsp1197 zsp | 1483.6 | unknown | no writeup | no writeup |
| 5 | TamakEri | 1471.0 | RL self-play + opponents | HandyRL, TD(λ), attention + CNN + GRU, 3 weeks of work | [writeup](https://www.kaggle.com/competitions/google-football/writeups/tamakeri-tamakeri-5th-place-solution) |
| 6 | liveinparis | 1466.3 | RL self-play from scratch | No demonstrations; hourly checkpoint pool, 50% recent opponents | [writeup](https://www.kaggle.com/competitions/google-football/discussion/201376) |
| 7 | s_toppo | 1465.8 | Imitation (GBDT) | LightGBM / CatBoost cloning of WeKick and SaltyFish replays | [writeup](https://www.kaggle.com/competitions/google-football/discussion/200912) |
| 8 | WFC | 1465.6 | unknown | no writeup | no writeup |
| 9 | Hat Tricks | 1452.6 | unknown | no writeup | no writeup |
| 10 | Win or Go Home | 1451.5 | unknown | no writeup | no writeup |

WeKick's lead over SaltyFish is 1785.8 minus 1597.5, or **188.3 points**, more than the 131.7 from SaltyFish down to 7th. On a ladder that ignores margin, that means WeKick beat almost everyone, almost every time.

4th, 8th, 9th and 10th have no public writeup (we searched all 279 forum threads), and this post will not guess.

One name just outside the table matters for the story: **kangaroo finished 11th at 1407.4**, and it is the rival whose style WeKick copied with GAIL, below.

## 4. Who used what

![Technique matrix for the top ten: five of the six teams with writeups ran a deep RL learner with self-play and an opponent pool; the columns without a writeup stay grey](/imgs/blogs/kaggle-google-research-football-solutions-7.webp)

Four techniques are near universal among the six writeups: a deep RL learner, self-play, an opponent pool, and some use of the leaders' replays (cloning, GAIL, or a supervised warm start). The rows that split the field are dense shaped rewards versus goal-only rewards, recurrent memory versus hand-built "time since last pass" features, and a local rating ladder, which four of six built. The near-empty s_toppo column finished 7th: the leaders' replays were worth about as much as a training cluster.

## 5. The winning solution, explained

WeKick's [writeup](https://www.kaggle.com/competitions/google-football/discussion/202232) opens: "We totally build our agents using reinforcement learning and selfplay." Each part is familiar; what wins is the combination.

### 5.1 The learner: PPO with memory, on vectors

The base algorithm is [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo), adapted from OpenAI Baselines, on an asynchronous distributed framework modelled on [Ye et al. 2019](https://arxiv.org/abs/1912.09729).

The network is deliberately plain: dense 256-wide layers plus an **LSTM over 32 steps with 256 hidden units**, trained with Adam at a fixed learning rate of 1e-4. The LSTM is there for the non-Markov parts: sticky actions and momentum that a single frame does not show.

They **dropped the image ("SMM") input and CNNs as too slow**. Simulated steps were the scarce resource, so they put the effort into features instead: the 115-number simple115 vector extended with relative poses (every teammate and opponent, and the active player relative to the ball), offside flags for teammates in a potential offside position, and sticky-action, card and tiredness status. They measured the payoff in speed, not strength: **about 30% faster training**, with no ablation of final rating.

> When the environment, not the network, is your bottleneck, the best architecture is the one that lets you play the most games.

### 5.2 The reward: dense, decomposed, and zero-sum

A goal-only reward is too sparse to learn from scratch in reasonable time, so WeKick shaped it. The shaped terms, from their writeup:

- **±0.2** when possession changes hands
- **±0.2** for a slide
- **±0.001** per step of holding the ball
- **+0.1** per pass in a move that ends in a goal (added to the goal reward, so it is paid only when the move scores)

The possession term covers interceptions, balls played out and offsides alike. The slide term was added early because slides turned out to be useful in defence. On top of these general terms WeKick wrote **specialised rewards purely for diversity**, for example one that rewards attacking through the middle, because most of their models preferred the wings.

Shaping is dangerous. Pay +0.2 for winning the ball and, in self-play, two copies of the agent can learn to hand the ball back and forth forever, each farming the bonus: [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law) in a form that self-play makes especially likely.

WeKick's defence is to make every shaped term **zero-sum**: whatever one side earns, the other side is charged.

![A toy attack ledger: every shaped reward to one side is charged to the other, so each row sums to zero](/imgs/blogs/kaggle-google-research-football-solutions-4.webp)

The ledger above is a toy attack, not a real match: win the ball, hold it for 50 steps, make two passes, score. Our side collects +0.2 + 0.05 + 0.2 + 1.0 = **+1.45**, and the opponent collects exactly -1.45. A collusive loop cannot produce net reward for both sides, so the cheapest way to earn reward is still to play football. Here is an illustrative toy version of that bookkeeping (not WeKick's code; WeKick linked no code in its writeup):

```python
# Illustrative toy, not WeKick's code. Reward values are the ones WeKick's writeup lists.
SHAPING = {
    "possession_won": 0.2,    # ball changes hands in our favour
    "slide": 0.2,             # the slide event WeKick shaped
    "hold_step": 0.001,       # every step we keep the ball
    "pass_before_goal": 0.1,  # each pass in a move that ends in a goal
    "goal": 1.0,              # the real, sparse reward
}

def zero_sum(events):
    """Turn a list of (team, event, count) into per-team shaped returns.

    Every bonus to one side is charged to the other side, so the two
    rewards always sum to zero and cannot be farmed cooperatively.
    """
    ret = {"us": 0.0, "them": 0.0}
    for team, event, count in events:
        r = SHAPING[event] * count
        other = "them" if team == "us" else "us"
        ret[team] += r
        ret[other] -= r
    return ret

attack = [
    ("us", "possession_won", 1),
    ("us", "hold_step", 50),
    ("us", "pass_before_goal", 2),
    ("us", "goal", 1),
]
r = zero_sum(attack)
print(f"us   {r['us']:+.2f}")
print(f"them {r['them']:+.2f}")
print(f"sum  {r['us'] + r['them']:+.2f}")

# What goes wrong without the zero-sum charge: two agents that trade the ball
# back and forth both collect +0.2 per turnover, forever.
collusion = [("us", "possession_won", 1), ("them", "possession_won", 1)] * 100
naive = sum(SHAPING[e] * c for _, e, c in collusion)
print(f"naive shaping, 200 turnovers, pair total: {naive:+.1f}")
print(f"zero-sum shaping, same loop, us:        {zero_sum(collusion)['us']:+.1f}")
```

```console
us   +1.45
them -1.45
sum  +0.00
naive shaping, 200 turnovers, pair total: +40.0
zero-sum shaping, same loop, us:        +0.0
```

Two hundred turnovers would pay the colluding pair +40 under naive shaping, the equivalent of forty goals. Under zero-sum shaping the same loop pays nothing.

The second reward trick is a **multi-head value function** ([Ye et al. 2020](https://arxiv.org/abs/2011.12692)): the reward is split into components, each with its own value head and its own discount factor, and the total value is a weighted sum of the heads. WeKick's stated reason: intercepts, offsides and slides are explained by the last few actions, while a goal is the product of a long sequence. A goal can be valued with a long horizon while short-lived events use a short one, so the critic does not have to blend signals that live on very different timescales into one number. [n-step returns and TD(λ)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) attack the same problem from another angle: one discount factor rarely suits every part of a reward.

![Multi-head value: a short head credits the steps just before an intercept, a long head spreads goal credit over hundreds (illustrative discounts; WeKick published none)](/imgs/blogs/kaggle-google-research-football-solutions-12.webp)

### 5.3 The opponents: GAIL and a league of styles

Pure self-play gets very good at beating *itself* and develops blind spots against styles it never meets. WeKick's answer was borrowed from DeepMind's [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z) (Vinyals et al. 2019): train a **league** of agents with deliberately different styles, then train a final model whose job is to beat the whole league.

![WeKick's league, reconstructed from their writeup: three styles drawn as pass patterns, and one final model trained to beat them all](/imgs/blogs/kaggle-google-research-football-solutions-5.webp)

The named styles are counter-attack, short-pass (inspired by SaltyFish) and ball-holding. The first came from a rival, **kangaroo** (11th, 1407.4), whose counter-attack was hard to describe with a hand-written reward. The move, in WeKick's words: take the ball, go backwards, pass to the goalkeeper, and let the keeper hit a high pass to the front court. Instead of trying to reward that, they ran **GAIL** ([generative adversarial imitation learning](https://arxiv.org/abs/1606.03476), Ho and Ermon) on kangaroo's replays: a discriminator learns to tell kangaroo's moves from the agent's, and the agent is rewarded for fooling it. The GAIL models were then frozen and used as fixed opponents, to make the main line robust to that style. Replays are public on a Kaggle ladder, so every opponent's style is available as training data.

The league members were not sparring dummies. Each style kept improving inside the league, and on 8 December the counter-attack and ball-holding styles stood at **1705 and 1706 on the public ladder**, both above SaltyFish's final 1597.5. WeKick's internal ladder put the final beat-the-league model about **100 Elo above their previous best candidate**.

Why a population beats a single lineage is in [multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) and [Nash equilibria and game theory for MARL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl): in a game with non-transitive strategies, "beats the previous version of me" does not imply "beats everyone."

A new upload took two to three days to find its real public rank, so WeKick kept a **local Elo ladder**: every new model played the pool. It was not fully transitive, yet its ranking tracked the public one closely.

### 5.4 What is missing

**WeKick's training compute is not stated in the writeup, and it is permanently unpublished.** Their code was not linked either. A participant, HuiUnited, [collected all 81 games](https://www.kaggle.com/competitions/google-football/discussion/203384) of WeKick's winning submission into a public dataset, and the later [TiKick](https://arxiv.org/abs/2110.04507) paper (a secondary source) built a multi-agent offline-RL dataset by rolling out WeKick's agent.

## 6. Runners-up and the best contrasting approach

### SaltyFish (2nd): a curriculum, and a mask that cost them

SaltyFish ([writeup](https://www.kaggle.com/competitions/google-football/writeups/saltyfish-saltyfish-current-2nd-place-solution)) ran distributed **IMPALA** (an off-policy [actor-critic](/blog/machine-learning/reinforcement-learning/actor-critic-a2c-a3c)) in NetEase's in-house RLEase library, with an MLP over a multi-head vector input. Training was a two-stage curriculum. First, the **built-in bot** at difficulty 0.05 and then 1.0, with ["checkpoint rewards"](https://arxiv.org/abs/1907.11180) for advancing the ball. That taught offence (the model ended up beating the hard bot by more than ten goals) but also taught it to dribble everywhere, and SaltyFish call that model weak and easy to exploit. Then **self-play** on the scoring reward alone taught defence and passing. They also cloned WeKick into their opponent pool. Shaped style rewards (possession ±0.1, passes ±0.01) produced visibly different styles, the passing model making at least twice as many passes, but no strong model: the weights need tedious tuning and the events are not tied to scoring.

![SaltyFish's curriculum: easy bot, hard bot with checkpoint rewards, then self-play on goals only, and what each phase taught](/imgs/blogs/kaggle-google-research-football-solutions-13.webp)

**Network surgery** let them add input features mid-training, OpenAI Five style, instead of restarting a weeks-long run.

Then the **legal-action masks**, one per value of `ball_owned_team`. When we own the ball, SLIDING is illegal. When the opponent owns it, all three passes, SHOT, DRIBBLE and STOP_DRIBBLE are illegal. When nobody owns it, all of those plus SLIDING. Masks cut the exploration space and sped up learning. But they also forbade a tactic SaltyFish spotted in one of WeKick's entries in the last weeks: **one-touch passing**.

![One-touch passing, redrawn: the ball is still in flight, so nobody owns it, and SaltyFish's mask blocks every pass at exactly the moment WeKick's receiver fires one](/imgs/blogs/kaggle-google-research-football-solutions-8.webp)

The receiver takes up position and faces the next target while the ball is in the air, then passes the moment it arrives. At that moment `ball_owned_team` is still -1, the "nobody owns it" mode, where SaltyFish's mask had made every pass illegal. In the last week SaltyFish trained a mask-free model; it learned the move, "though not as skillful as WeKick," and became their best submission: **1597.5 versus 1597.0**. Half a point is noise, so the honest reading is "removing the mask let the agent discover a tactic, and it did no worse."

Compute: **80 CPU cores (about 190k episodes a week) before Kaggle; then 1,000 cores per experiment, up to 2,500 in the final two weeks, and no GPUs.** Choosing opponents by Elo worked about as well as playing the newest model 70% of the time. Still training at the deadline: an [action semantics network](https://openreview.net/forum?id=ryg48p4tPH), a 20th "macro" action that hands control to a Python port of the built-in bot, and graph neural networks over the players.

### Raw Beast (3rd): clone first, then RL on a leash

Raw Beast is the contrasting approach: not pure self-play, but [imitation](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) followed by RL, the recipe AlphaStar used.

![Raw Beast's recipe as a schematic: clone the top bots, then improve the clone with RL inside a KL leash that is re-anchored each round](/imgs/blogs/kaggle-google-research-football-solutions-6.webp)

Step one: **supervised cloning of top submissions' replays** (cross-entropy plus an entropy bonus); the clone alone placed about 20th. To stretch scarce data they mirrored the pitch (usually helped), pooled only similar submissions (judged by action frequencies and an MDS embedding of clone distances), and pre-trained one torso on 20 submissions at once, "a significant boost." Step two: a custom PyTorch IMPALA **initialised from the clone**, with a **KL penalty to the clone**. When learning slows, the anchor is re-set to the current policy, so the leash moves with the agent. A trust-region KL per pass over an 800k-transition replay buffer, as in [TRPO](/blog/machine-learning/reinforcement-learning/trust-region-policy-optimization-trpo), kept each update small.

Discount 0.999, terminal rewards only (+1 or -1 for a goal, 0 at the end of a half), unrolls of 32 or 64 steps, batches of 1,024 transitions, and an AlphaStar-style loss: TD(λ) value loss with λ = 0.9, the [IMPALA](https://arxiv.org/abs/1802.01561) policy loss, UPGO (which takes a policy step only toward outcomes better than the current value estimate), an entropy bonus and the KL to the clone. Half the experience was self-play; half came from a fixed pool of about ten diverse opponents, which stopped cycling.

The network used 1-D convolutions over the 11 opponents and 11 teammates and a 2-D convolution over a 10 by 11 "pairs" tensor; deeper beat wider. Only the critic saw the opponent's active player, which lowers value variance without being needed at inference.

Raw Beast report that **clone strength predicted post-RL strength**: a better starting clone led to a better final agent. Practical tricks: separate actor and critic, critic learning rate twice the actor's, and the actor frozen until the critic was decent. Everything ran in single-machine Docker experiments, bottlenecked by actor data rate.

Two warnings from them apply to every Kaggle ladder. Two weeks before the deadline they discovered they had been training on **environment version 2.6, where passing was "fundamentally broken"**; on 2.8 their agent "became a big fan of passing." And the public ladder is noisy: **two identical agents submitted a day apart ended a week later almost 90 points apart**. Hence an internal ladder of rule-based, public, cloned and RL agents.

### TamakEri (5th): three weeks, a borrowed library, and every trick at once

TamakEri (kyazuki and YuriCat) joined **three weeks before the deadline**; their [writeup](https://www.kaggle.com/competitions/google-football/writeups/tamakeri-tamakeri-5th-place-solution) is a checklist for compressing an RL project onto [HandyRL](https://github.com/DeNA/HandyRL), an off-policy distributed policy gradient with clipped importance sampling.

- **Two targets.** A *value* (match outcome, early on tanh of the goal difference, so 4 to 1 was worth 0.995 and 2 to 1 0.76) and a *return* (discounted goals, reset after each goal). The policy follows the average of a UPGO(λ) and a TD(λ) advantage: win the match and score the next goal.
- **A fading warm start.** Top replays filled 10% of the buffer, removed once action accuracy saturated.
- **Football-shaped actions.** Each action repeats 4 steps, plus 32 compound "pass or shot plus direction" actions (ids 20 to 51), which improved crosses and shots.
- **Opponents tuned to a 50% win rate.** Self-play rose from 10% to 80% of games; the rest were simple bots, five public rule-based notebooks, the hard built-in AI and past models. Self-play opponents acted deterministically, so the learner faced a slightly stronger copy; 30% of games began from a rule-based opening for state variety.
- **Distillation** taught each new architecture from the old model, beating rule-based bots "in a few hours."

![TamakEri's two targets on an illustrative 2 to 1 match: the return resets after each goal, the value aims at tanh(1) = 0.76](/imgs/blogs/kaggle-google-research-football-solutions-10.webp)

The network mixed self-attention across players, a CNN over player pairs, a GRU over the last 8 actions and MLP heads. Win rate against the hard built-in AI tracked the ladder and reached about **90%**. Compute: **about 4,000 CPUs and 20 T4 GPUs in the last three days, about 700k games**. Code: [YuriCat/TamakEriFever](https://github.com/YuriCat/TamakEriFever). Their weighted policy-averaging ensemble never played: a new submission could not be made while the previous one was still scoring. Their worked example also slips: the middle entry is (0.8 × 3 + 0.5 × 1 + 0.6 × 2) / 6 = 4.1 / 6 = **0.683**, not the printed 0.663, and only 0.683 sums to 1 with the others.

### liveinparis (6th): self-play from nothing on one workstation

liveinparis trained PPO **from scratch with no demonstrations**, and its [writeup](https://www.kaggle.com/competitions/google-football/discussion/201376) shows the competition did not require an industrial budget: **30 CPU cores and one RTX 2080 for 370 hours**, about 450,000 episodes, or roughly 1.35 billion steps at 3,000 steps each.

A **hierarchical action space** folds the eight moves into one "move" action (10 choices, then a direction). Their writeup counts 17 base actions but does not list them; the figure shows the environment's full default set of 19, from the [official docs](https://github.com/google-research/football/blob/master/gfootball/doc/observation.md).

![The Google Research Football default action set: idle, 8 directions and 10 action buttons, ids 0 to 18; liveinparis used 17 of them, unnamed in their writeup](/imgs/blogs/kaggle-google-research-football-solutions-14.webp)
 **Action blocking** was careful: no shot far from goal, no pass without the ball, no "release" without a sticky action. And the shaping was **zero-sum**, as WeKick's.

![liveinparis's ball-position reward as a pitch map: five zones from -0.006 to +0.006 per step, paid to the side whose ball it is and charged to the other](/imgs/blogs/kaggle-google-research-football-solutions-9.webp)

A goal is worth +5 or -5, a yellow card -1 to the side that gets it and +1 to the other, and every step the ball spends in a zone pays the small amount on the map. Over a 3,000-step match the zone term can add up to 18 at most (3,000 × 0.006), so it is a steady pressure to carry the ball forward rather than a rival to goals. In an encoder bake-off, 1-D convolution over players beat transformer, pooling and attention. Their opponent rule: a checkpoint every hour; 50% of opponents from the latest 10, 50% uniform over the rest. Illustrative toy version (not their code; their repo is [seungeunrho/football-paris](https://github.com/seungeunrho/football-paris)):

```python
# Illustrative toy, not liveinparis's code: their opponent rule, as their writeup states it.
import random
from collections import Counter

def pick_opponent(checkpoints, rng):
    """50% one of the latest 10 checkpoints, 50% uniform over the older ones."""
    if len(checkpoints) <= 10 or rng.random() < 0.5:
        return rng.choice(checkpoints[-10:])
    return rng.choice(checkpoints[:-10])

rng = random.Random(0)
pool = [f"ckpt_{h:03d}" for h in range(120)]  # one save per hour, 120 hours in
draws = Counter(pick_opponent(pool, rng) for _ in range(100_000))
recent = sum(n for c, n in draws.items() if int(c[5:]) >= 110)
print(f"share of games vs latest 10 checkpoints: {recent / 1e5:.3f}")
print(f"games vs one recent checkpoint : {draws['ckpt_115']:>6}")
print(f"games vs one ancient checkpoint: {draws['ckpt_005']:>6}")
```

```console
share of games vs latest 10 checkpoints: 0.499
games vs one recent checkpoint :   5053
games vs one ancient checkpoint:    479
```

After 120 hours, each recent checkpoint gets about ten times the games of each old one (roughly 50,000 / 10 versus 50,000 / 110), but no old checkpoint is ever dropped; by the final submission the pool held about 380 agents. Their agent never met the hard built-in AI in training and still beat it 92% of the time. Compare WeKick's league: liveinparis gets diversity from *time*, WeKick engineered it from *style*.

### s_toppo (7th): imitation without RL

[s_toppo](https://www.kaggle.com/competitions/google-football/discussion/200912) (e-toppo and s_shohei) trained no RL at all: they cloned WeKick and SaltyFish replays with LightGBM and CatBoost. Two details made it work: they dropped idle and "release" frames from the training data, and since one submission has too few episodes, they clustered agents by action distribution before pooling, because naive pooling of different styles scored worse. Their public notebook, cloning SaltyFish alone, scored about 1400; mirroring the pitch did not help.

![s_toppo's clustering, illustrative frequencies: two styles, and a naive pool that averages them into neither](/imgs/blogs/kaggle-google-research-football-solutions-11.webp)

## 7. What did not work

Every item below is reported in a writeup, not inferred.

- **Rules.** Raw Beast tried a rule-based agent first and abandoned it: "not going to scale." This from a team with a history of winning simulation competitions with rules.
- **Hand-crafted, per-mode rewards (Raw Beast).** RL took off only once the reward became plain goals scored and conceded, the opposite of WeKick's dense shaping. A plausible reconciliation (ours): Raw Beast started from a clone that already scored, so goals were not sparse for them.
- **Checkpoint and style rewards (SaltyFish).** Useful for a first clue on offence, never for a strong model.
- **Raw Beast's failures:** shared actor-critic torso, transformers, hierarchical combos of RL agents (their best single agent beat every combination).
- **Mirroring.** Agents are asymmetric: flipped data helped Raw Beast only sometimes, s_toppo not at all.

## 8. Beyond the top ten: every other writeup

We found **14 writeups at any rank (forum threads plus the Writeups tab), all covered here**: six in the top ten above, eight below, grouped by approach.

**Imitation of the leaders.** [Ken+digimagi](https://www.kaggle.com/competitions/google-football/writeups/ken-digimagi-12th-place-solution-ml-approach) (12th, 1407.0) framed WeKick's actions as multi-class classification with one LightGBM model per ball-owning player, tuned by Optuna; their notebook alone scored about 1395. [Ceshine Lee](https://www.kaggle.com/competitions/google-football/writeups/ceshine-16th-place-solution) (16th, 1300.7) sampled actions from an MLP imitating WeKick, plus rules to steer it back to familiar states, because a cloned agent cannot explore. [Kirderf](https://www.kaggle.com/competitions/google-football/discussion/201153) (18th, 1285.0) trained an 8M-parameter network on about 10M steps from episodes rated above 1400, then fine-tuned on episodes above 1500 and 1600.

**Clone, then RL.** [Felix Yu](https://www.kaggle.com/competitions/google-football/discussion/201161) (Road to Reality, 25th, 1244.0) cloned, then ran stable-baselines3 PPO with a KL term against public bots, then self-play with league training, plus a rule patch on defence ([code](https://github.com/flyyufelix/google_research_football_kaggle)): Raw Beast's recipe on a hobby budget.

**RL against bots.** [kutopon](https://www.kaggle.com/competitions/google-football/discussion/200945) (kuto and higepon, 59th, 1174.0) ran SEED RL for 1,625M steps, raising built-in difficulty by 0.05 and decaying the checkpoint reward whenever average reward passed 1, then mixed in rule-based and random-forest bots; the ladder climbed only as the opponent mix widened.

**Rules, sometimes with ML.** [LiamK](https://www.kaggle.com/competitions/google-football/discussion/201202) (22nd, 1265.8) scored candidate passes as position value times a LightGBM pass-success probability, on a laptop. [Ahmet Erdem](https://www.kaggle.com/competitions/google-football/discussion/200879) (21st, 1270.3) kept an object-oriented rule bot ([repo](https://github.com/aerdem4/google-football)) and, like Raw Beast, trained on the wrong engine version (2.3) to the end. [HuiUnited](https://www.kaggle.com/competitions/google-football/writeups/hui-united-my-human-learning-bot-rank-31st) (31st, 1221.4) hand-fixed a public rule bot from replays: careful slides, a last defender who marks the highest attacker.

The pattern holds below the top: pure rules topped out near 1270, imitation of the leaders reached 1395 to 1466, and every writeup above that ran RL.

## 9. Lessons that transfer

**1. Check whether the game removes credit assignment before you choose RL.** One controlled player per step is why methods that failed on Halite's fleet worked on one footballer. (Raw Beast; Halite.)

**2. Diversity of opponents beats depth of self-play.** WeKick's league of distinct styles plus a final beat-the-league model was worth about +100 Elo internally, and the winning margin was 188.3 points. (WeKick writeup.)

**3. In self-play, shaped rewards must be zero-sum.** Otherwise two copies of your agent can farm the shaping together, as the toy shows. (WeKick writeup.)

**4. Clone first, then RL on a re-anchored KL leash.** Clone quality predicted final quality. (Raw Beast writeup.)

**5. Action masks are a double-edged sword.** They speed up early learning and can forbid the best emergent tactic. Plan to train a mask-free model before the end. (SaltyFish writeup.)

**6. Scale the simulator, not the model, and distrust the public ladder.** Vectors over images, many CPU actors; identical agents drifted 90 points apart on the ladder. (WeKick, SaltyFish, Raw Beast writeups.)

### If you enter a competition like this

- Count the units you control per step. One or a few: RL is a serious candidate.
- Download the top replays on day one: imitation data, GAIL target, sparring partner.
- Start from a clone if you can; start from shaped, zero-sum rewards if you cannot.
- Remember that the rating ignores margin. Do not shape for big wins; shape for reliable ones.

Further reading: [RL for game playing, from Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago) and [emergent behaviour and multi-agent games](/blog/machine-learning/reinforcement-learning/emergent-behaviour-and-multi-agent-games). Next, *Rock Paper Scissors* and *Santa 2020 Candy Cane* swing the light back left.

## References

**Competition**

- [Google Research Football with Manchester City F.C.](https://www.kaggle.com/competitions/google-football) (rules, prizes, leaderboard)
- [Organisers' recap](https://www.kaggle.com/competitions/google-football/discussion/204645)
- [WeKick's 81 winning games, dataset shared by HuiUnited](https://www.kaggle.com/competitions/google-football/discussion/203384)

**Writeups by rank (14 found, all covered)**

- 1st, WeKick: [writeup](https://www.kaggle.com/competitions/google-football/discussion/202232)
- 2nd, SaltyFish: [writeup](https://www.kaggle.com/competitions/google-football/writeups/saltyfish-saltyfish-current-2nd-place-solution) ([original thread](https://www.kaggle.com/competitions/google-football/discussion/202977))
- 3rd, Raw Beast: [writeup](https://www.kaggle.com/competitions/google-football/discussion/200709)
- 4th, zsp1197 zsp: no writeup
- 5th, TamakEri: [writeup](https://www.kaggle.com/competitions/google-football/writeups/tamakeri-tamakeri-5th-place-solution) ([original thread](https://www.kaggle.com/competitions/google-football/discussion/203412))
- 6th, liveinparis: [writeup](https://www.kaggle.com/competitions/google-football/discussion/201376)
- 7th, s_toppo: [writeup](https://www.kaggle.com/competitions/google-football/discussion/200912)
- 8th to 10th: no writeup
- 12th, Ken+digimagi: [writeup](https://www.kaggle.com/competitions/google-football/writeups/ken-digimagi-12th-place-solution-ml-approach)
- 16th, Ceshine Lee: [writeup](https://www.kaggle.com/competitions/google-football/writeups/ceshine-16th-place-solution)
- 18th, Kirderf: [writeup](https://www.kaggle.com/competitions/google-football/discussion/201153)
- 21st, Ahmet Erdem: [writeup](https://www.kaggle.com/competitions/google-football/discussion/200879)
- 22nd, LiamK: [writeup](https://www.kaggle.com/competitions/google-football/discussion/201202)
- 25th, Felix Yu (Road to Reality): [writeup](https://www.kaggle.com/competitions/google-football/discussion/201161)
- 31st, HuiUnited: [writeup](https://www.kaggle.com/competitions/google-football/writeups/hui-united-my-human-learning-bot-rank-31st)
- 59th, kutopon: [writeup](https://www.kaggle.com/competitions/google-football/discussion/200945)

**Code**

- 5th, TamakEri: [YuriCat/TamakEriFever](https://github.com/YuriCat/TamakEriFever), built on [DeNA/HandyRL](https://github.com/DeNA/HandyRL)
- 6th, liveinparis: [seungeunrho/football-paris](https://github.com/seungeunrho/football-paris)
- 21st, Ahmet Erdem: [aerdem4/google-football](https://github.com/aerdem4/google-football)
- 25th, Felix Yu: [flyyufelix/google_research_football_kaggle](https://github.com/flyyufelix/google_research_football_kaggle)

**Papers and other sources**

- Ye et al. 2019, [distributed framework cited by WeKick](https://arxiv.org/abs/1912.09729)
- Ye et al. 2020, [multi-head value cited by WeKick](https://arxiv.org/abs/2011.12692)
- Schulman et al. 2017, [PPO](https://arxiv.org/abs/1707.06347)
- Espeholt et al. 2018, [IMPALA](https://arxiv.org/abs/1802.01561)
- Ho and Ermon 2016, [GAIL](https://arxiv.org/abs/1606.03476)
- Google Research, [Google Research Football observation and action docs](https://github.com/google-research/football/blob/master/gfootball/doc/observation.md) (default action set)
- Vinyals et al. 2019, [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z) (league training, UPGO, KL to the clone)
- Kurach et al. 2019, [Google Research Football](https://arxiv.org/abs/1907.11180) (environment, checkpoint reward)
- Wang et al. 2020, [Action Semantics Network](https://openreview.net/forum?id=ryg48p4tPH), tried by SaltyFish
- [TiKick](https://arxiv.org/abs/2110.04507), secondary source, offline RL from WeKick rollouts
