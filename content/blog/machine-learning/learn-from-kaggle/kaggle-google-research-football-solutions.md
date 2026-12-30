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
readTime: 42
---

> **TL;DR.** Google Research Football with Manchester City F.C. (September to December 2020, 1,138 teams, $6,000 in prizes) asked each agent to steer one footballer in a full 11-vs-11 match. **WeKick (Tencent) won with 1785.8**, 188.3 rating points ahead of SaltyFish (NetEase Fuxi, 1597.5), with Raw Beast (Tom Van de Wiele and dott) third at 1564.3. All three used deep RL. WeKick's recipe: PPO with an LSTM, zero-sum shaped rewards, GAIL to copy a rival, and an AlphaStar-style league of styles. **Winning family: RL self-play.** **The one lesson:** RL wins a ladder when the game removes multi-unit credit assignment and observations are cheap; then games played and opponent diversity, not network depth, separate first from the rest.

![The approach strip: Google Research Football (2020) was won by the RL self-play family](/imgs/blogs/kaggle-google-research-football-solutions-1.webp)

The strip above is the series' mental model: each competition post lights one of five families. Halite IV, a few weeks earlier, was won by rules after its winner spent a month failing to make RL work. Then Google Brain and Manchester City put a football simulator on Kaggle, and for the first time the light jumped right. Raw Beast, a team that had already won simulation competitions with hand-written bots, called it "the first competition that really required reinforcement learning (RL) to excel"; their rule-based attempt "quickly became clear that this was not going to scale." One ladder detail matters throughout: **the rating ignores the margin of victory.** A 5 to 0 counts the same as a 1 to 0.

## 1. The game in 60 seconds

![Game card: you control one of eleven players, chosen automatically, with 19 discrete actions per step over 3,000 steps](/imgs/blogs/kaggle-google-research-football-solutions-2.webp)

A full eleven-a-side match in Google's Research Football physics engine, with offsides, cards and tiring players. But you do not coach the team. You are plugged into **one player at a time**: the ball carrier when your side has the ball, the player nearest the ball when it does not. The built-in game AI drives your other ten teammates, and the opponent's agent does the same on its side.

Each step you pick one of **19 discrete actions**: eight movement directions plus idle, four ball actions (short pass, long pass, high pass, shot), three modifiers (sprint, dribble, sliding), and three "release" actions that cancel a held direction, sprint or dribble ([official list](https://github.com/google-research/football/blob/master/gfootball/doc/observation.md)). A match is **3,000 steps**, two halves of 1,500, with no side swap at half time. Observations are mirrored so your agent always attacks left to right.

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

The second row decided it: the Halite winner blamed per-unit credit assignment for RL's failure, and football removed that problem by construction. The third row decided who could compete: cheap vectors meant the cost was CPU simulators, with one modest GPU, or none, doing the learning.

## 3. The scorecard

1,138 teams entered, and the [organisers' recap](https://www.kaggle.com/competitions/google-football/discussion/204645) closed the ladder in mid-December.

![Final leaderboard ratings for the top 7, coloured by family: WeKick's 188-point lead is larger than the whole gap from 2nd to 7th](/imgs/blogs/kaggle-google-research-football-solutions-3.webp)

| Rank | Team | Rating | Family | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | WeKick (Tencent) | 1785.8 | RL self-play + league | PPO + LSTM, zero-sum shaped rewards, GAIL clone of a rival, league of styles | [writeup](https://www.kaggle.com/competitions/google-football/discussion/202232) |
| 2 | SaltyFish (NetEase Fuxi) | 1597.5 | RL, curriculum then self-play | IMPALA vs built-in bot with checkpoint rewards, then self-play; dropped action masks late | [writeup](https://www.kaggle.com/competitions/google-football/writeups/saltyfish-saltyfish-current-2nd-place-solution) |
| 3 | Raw Beast | 1564.3 | Hybrid: clone then RL | Behaviour-clone top bots, then IMPALA with a KL leash to the clone; goal-only reward | [writeup](https://www.kaggle.com/competitions/google-football/discussion/200709) |
| 4 | zsp1197 zsp | 1483.6 | unknown | no writeup | no writeup |
| 5 | TamakEri | 1471.0 | RL self-play + opponents | HandyRL, TD(λ), attention + CNN + GRU, 3 weeks of work | [writeup](https://www.kaggle.com/competitions/google-football/writeups/tamakeri-tamakeri-5th-place-solution) |
| 6 | liveinparis | 1466.3 | RL self-play from scratch | No demonstrations; hourly checkpoint pool, 50% recent opponents, one workstation | [writeup](https://www.kaggle.com/competitions/google-football/discussion/201376) |
| 7 | s_toppo | 1465.8 | Imitation (GBDT) | LightGBM / CatBoost cloning of WeKick and SaltyFish replays | [writeup](https://www.kaggle.com/competitions/google-football/discussion/200912) |
| 8 | WFC | 1465.6 | unknown | no writeup | no writeup |
| 9 | Hat Tricks | 1452.6 | unknown | no writeup | no writeup |
| 10 | Win or Go Home | 1451.5 | unknown | no writeup | no writeup |

WeKick's lead over SaltyFish is 1785.8 minus 1597.5, or **188.3 points**, more than the 131.7 from SaltyFish down to 7th. On a ladder that ignores margin, a lead like that comes from winning far more often than anyone else, not from winning bigger.

4th, 8th, 9th and 10th have no public writeup (we searched all 279 forum threads), and this post will not guess.

One name just outside the table matters for the story: **kangaroo finished 11th at 1407.4**, and it is the rival whose style WeKick copied with GAIL, below.

## 4. Who used what

![Technique matrix for the top ten, checked against writeups, comments and code: five of the six teams with writeups ran a deep RL learner with self-play and an opponent pool](/imgs/blogs/kaggle-google-research-football-solutions-27.webp)

Four techniques are near universal among the six writeups: a deep RL learner, self-play, an opponent pool, and some use of the leaders' replays (cloning, GAIL, or a supervised warm start). The rows that split the field are more interesting. This is what the published evidence says about each one:

| Technique | Best published evidence | Verdict |
| --- | --- | --- |
| League of styles | WeKick: about +100 on the internal Elo ladder over their previous best candidate | Real, but smaller than the 188.3-point winning margin |
| More self-play games | liveinparis: 1282.6 to 1469.4 over 4.4 times the training | The most reliable lever in the whole competition |
| Clone, then RL | Raw Beast: clone alone about 20th, final agent 3rd | Best result per game played |
| Dense shaping | WeKick and liveinparis kept it; SaltyFish and Raw Beast dropped it | Needed from scratch, harmful once goals are frequent |
| Action masks | SaltyFish: 1597.0 with, 1597.5 without | Speeds up the start, must be opened later |
| Distillation into a new network | TamakEri: a new model beats rule bots in "a few hours" | Cheap insurance that lets you keep changing features |
| Player encoder | liveinparis: 1-D convolution beat transformer, pooling and attention | A small win; the ranking did not follow architecture |
| Imitation only | s_toppo: 7th with gradient-boosted trees | Excellent value, capped by the agent it copies |

Nobody in the top ten published a controlled ablation of a full training run. Where this post says a component "carried" a gain, it is reading development history, not an experiment with everything else held fixed.

![Published game counts: Raw Beast's final run used 115 thousand games, liveinparis 450 thousand, TamakEri 700 thousand, and WeKick's base model alone about 1.44 million](/imgs/blogs/kaggle-google-research-football-solutions-15.webp)

The chart above puts the training volumes side by side, and it needs care: each team counted something different. Raw Beast's 115,000 games are the final run only, after several earlier rounds and a clone. WeKick's 1.44 million is our multiplication of two published numbers, and covers only the first two days of training. Even so, the order of magnitude is clear. From scratch, a gold-medal agent cost several hundred thousand full matches.

## 5. The winning solution, explained

WeKick's [writeup](https://www.kaggle.com/competitions/google-football/discussion/202232) opens: "We totally build our agents using reinforcement learning and selfplay." Each part is familiar; what wins is the combination. Some of the most useful details are not in the writeup at all but in the comment thread below it, where team member fenngming answered questions.

### 5.1 The learner: PPO with memory, on vectors

The base algorithm is [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo), adapted from OpenAI Baselines, on an asynchronous distributed framework modelled on [Ye et al. 2019](https://arxiv.org/abs/1912.09729).

The network is deliberately plain: dense 256-wide layers plus an **LSTM over 32 steps with 256 hidden units**, trained with Adam at a fixed learning rate of 1e-4. The LSTM is there for the non-Markov parts: sticky actions and momentum that a single frame does not show.

They **dropped the image ("SMM") input and CNNs** because of slow training and high memory use. Simulated steps were the scarce resource, so they put the effort into features instead: the 115-number simple115 vector extended with relative poses (every teammate and opponent, and the active player relative to the ball), offside flags for teammates in a potential offside position, and sticky-action, card and tiredness status. They measured the payoff in speed, not strength: **about 30% faster training**, with no ablation of final rating.

> When the environment, not the network, is your bottleneck, the best architecture is the one that lets you play the most games.

**Assessment.** Nothing in this block is a competitive advantage on its own: liveinparis finished 6th with an equally small LSTM and the same algorithm. Its value is throughput. A small network means one GPU can keep up with hundreds of simulators, and a two-day turnaround means many attempts.

### 5.2 The budget: two days for a base model

Asked for the training cost, fenngming gave it: **800 CPU cores producing about 500 episodes per minute, and a single GPU, for two days** to train the base model. Each later refinement, such as a new reward, took about one more day on top of that base.

Five hundred games a minute for two days is about 1.44 million games, or 4.3 billion steps if every match runs its full 3,000. At that rate WeKick played liveinparis's entire 370-hour training run (450,000 games) every **15 hours**.

Two habits made the budget go further.

- **Knowledge distillation instead of restarts.** When the features or the network changed, the old model taught the new one, so the two days were paid once.
- **A head start.** The team said they noticed the environment and began work when Google released it, well before the Kaggle competition opened.

**Assessment.** By their own account, the base models "led the LB from the beginning", before any league existed. That matters for how you read the rest of this section: scale and an early start produced a leader, and the league then made that leader hard to exploit. The transferable part is distillation, which turns "we cannot afford to change the features now" into a one-day job. It is the same problem SaltyFish solved with network surgery, and distillation is the more flexible tool because the new network does not have to contain the old one.

### 5.3 The reward: dense, decomposed, and zero-sum

A goal-only reward is too sparse to learn from scratch in reasonable time, so WeKick shaped it. The shaped terms, from their writeup:

- **±0.2** when possession changes hands
- **±0.2** for a successful slide
- **±0.001** per step of holding the ball
- **+0.1** per pass in a move that ends in a goal (added to the goal reward, so it is paid only when the move scores)

The possession term covers interceptions, balls played out and offsides alike. The slide term was added early because slides turned out to be useful in defence. On top of these general terms WeKick wrote **specialised rewards purely for diversity**, for example one that rewards attacking through the middle, because most of their models preferred the wings.

Shaping is dangerous. Pay +0.2 for winning the ball and, in self-play, two copies of the agent can learn to hand the ball back and forth forever, each farming the bonus: [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law) in a form that self-play makes especially likely.

WeKick's defence is to make the shaped terms **zero-sum**: whatever one side earns, the other side is charged.

![A toy attack ledger: every shaped reward to one side is charged to the other, so each row sums to zero](/imgs/blogs/kaggle-google-research-football-solutions-4.webp)

The ledger above is a toy attack, not a real match: win the ball, hold it for 50 steps, make two passes, score. Our side collects +0.2 + 0.05 + 0.2 + 1.0 = **+1.45**, and the opponent collects exactly -1.45. A collusive loop cannot produce net reward for both sides, so the cheapest way to earn reward is still to play football. Here is an illustrative toy version of that bookkeeping (not WeKick's code, which we could not find published):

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

The third trick appeared only because a reader spotted it. A commenter asked why WeKick parks the ball in the corner once it is two goals ahead: hand-written rule, or learned? Learned, answered fenngming. One model in the family was trained with the **goal reward scaled down while leading**, both in self-play and against the main league.

![Two goals up, WeKick's agent holds the ball in the far corner: with the goal reward scaled down while leading, a third goal is worth little and losing the ball still costs](/imgs/blogs/kaggle-google-research-football-solutions-16.webp)

This is the cleanest piece of objective matching in the competition. The ladder pays for a win and ignores the margin, but a +1 per goal reward says a third goal is as good as the first. Shrinking the reward when ahead tells the agent what the ladder already knew. With goals worth less, the holding-the-ball terms take over, and running down the clock in the corner is what falls out. TamakEri reached for the same idea from another side, with a value target that saturates as the lead grows.

**Assessment.** Zero-sum accounting is free and belongs in any self-play project. The specific weights are not transferable: SaltyFish tried similar possession and pass bonuses and got new styles but no strong model. The likely difference is what the shaping was for. WeKick used it to start learning from nothing and to manufacture variety; SaltyFish hoped it would add strength to a model that could already score.

### 5.4 The opponents: GAIL and a league of styles

Pure self-play gets very good at beating *itself* and develops blind spots against styles it never meets. WeKick's answer was borrowed from DeepMind's [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z) (Vinyals et al. 2019): train a **league** of agents with deliberately different styles, then train a final model whose job is to beat the whole league.

![WeKick's league, reconstructed from their writeup: three styles drawn as pass patterns, and one final model trained to beat them all](/imgs/blogs/kaggle-google-research-football-solutions-5.webp)

The named styles are counter-attack, short-pass (inspired by SaltyFish) and ball-holding. The first came from a rival, **kangaroo** (11th, 1407.4), whose counter-attack was hard to describe with a hand-written reward. The move, in WeKick's words: take the ball, go backwards, pass to the goalkeeper, and let the keeper hit a high pass to the front court. Instead of trying to reward that, they ran **GAIL** ([generative adversarial imitation learning](https://arxiv.org/abs/1606.03476), Ho and Ermon) on kangaroo's replays: a discriminator learns to tell kangaroo's moves from the agent's, and the agent is rewarded for fooling it. In the comments they explain why GAIL combined with RL rather than plain cloning: there were too few public replays of that one agent. The GAIL models were then frozen and used as fixed opponents, to make the main line robust to that style.

The league members were not sparring dummies. Each style kept improving inside the league, and on 8 December the counter-attack and ball-holding styles stood at **1705 and 1706 on the public ladder**, both above SaltyFish's final 1597.5. A [Chinese press account](https://www.qbitai.com/2020/12/20822.html) adds a detail the writeup omits: the main model was periodically entered as an opponent while the style models trained, so that they kept up instead of settling into their habits. WeKick's internal ladder put the final beat-the-league model about **100 Elo above their previous best candidate**.

Why does a population beat a single lineage? Suppose three styles beat each other in a circle, as in rock, paper, scissors. The toy below trains two ways: against the newest opponent only, and against everything seen so far.

```python
# Illustrative toy, not WeKick's code. Three styles that beat each other in a circle.
STYLES = ["counter-attack", "short-pass", "ball-holding"]
# WIN[i][j]: probability that style i beats style j (invented numbers).
WIN = [[0.50, 0.70, 0.30],
       [0.30, 0.50, 0.70],
       [0.70, 0.30, 0.50]]

def rate(i, mix):
    """Win rate of pure style i against a mixture of styles."""
    return sum(p * WIN[i][j] for j, p in enumerate(mix))

def best_response(mix):
    return max(range(3), key=lambda i: rate(i, mix))

def pure(i):
    return [1.0 if j == i else 0.0 for j in range(3)]

latest, counts = 0, [1, 0, 0]
trace = []
for generation in range(300):
    if generation < 6:
        trace.append(STYLES[latest])
    latest = best_response(pure(latest))            # train only on the newest opponent
    pool = [c / sum(counts) for c in counts]
    counts[best_response(pool)] += 1                # train on everything seen so far

mix = [c / sum(counts) for c in counts]
print("latest-only lineage:", " > ".join(trace))
print(f"worst case, latest-only agent: {1 - max(rate(i, pure(latest)) for i in range(3)):.2f}")
print("pool mixture:", " ".join(f"{s}={p:.2f}" for s, p in zip(STYLES, mix)))
print(f"worst case, pool mixture:      {1 - max(rate(i, mix) for i in range(3)):.2f}")
```

```console
latest-only lineage: counter-attack > ball-holding > short-pass > counter-attack > ball-holding > short-pass
worst case, latest-only agent: 0.30
pool mixture: counter-attack=0.35 short-pass=0.34 ball-holding=0.31
worst case, pool mixture:      0.49
```

![Toy result: the agent trained only on the newest opponent wins 0.70 against one style and 0.30 against another, while the mixture stays near 0.50 against all three](/imgs/blogs/kaggle-google-research-football-solutions-17.webp)

Each generation of the latest-only lineage really does beat the one before it, 70% of the time. After three generations it is back where it started. It has been "improving" the whole time and going round in a circle. The pool-trained mixture has no opponent that beats it more than about half the time. On a ladder, where you meet everyone, the worst case is what costs rating. The theory behind the toy is in [multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) and [Nash equilibria and game theory for MARL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl).

**Assessment.** The published +100 is an internal Elo number against the previous candidate, so it measures the last step, not the league as a whole. It is still the only place in the competition where someone put a figure on diversity. The method is expensive: every style is its own training run. It is also fragile in one respect, because the styles have to be different *and* strong. Felix Yu, in section 8, tried a league of weak bots and past selves and named that as a main regret.

### 5.5 Evaluation, and what is still missing

A new upload took two to three days to find its real public rank, so WeKick kept a **local Elo ladder**: every new model played the pool. It was not fully transitive, yet its ranking tracked the public one closely. With one-day refinement cycles, a three-day public signal would have left them flying blind.

What stayed private: the league schedule and the compute it used, the discount factors, the head weights and the scale-down factor when ahead. In the thread the team said it planned to share agents and learner code; we found no public repository. HuiUnited [collected all 81 games](https://www.kaggle.com/competitions/google-football/discussion/203384) of the winning submission into a public dataset.

The best later evidence about the agent comes from [TiKick](https://arxiv.org/abs/2110.04507), a paper that let WeKick play itself for **21,947 episodes** and used the result as an offline dataset. When the authors cloned the agent and put the clone in control of all ten outfield players, the players huddled around the ball. WeKick's policy only ever knew how to be *the player nearest the ball*. That is the flip side of this competition's gift to RL: the credit-assignment problem was removed, not solved, and it came back as soon as someone asked for a whole team.

## 6. Runners-up and the best contrasting approach

### SaltyFish (2nd): a curriculum, and a mask that cost them

SaltyFish ([writeup](https://www.kaggle.com/competitions/google-football/writeups/saltyfish-saltyfish-current-2nd-place-solution)) ran distributed **IMPALA** (an off-policy [actor-critic](/blog/machine-learning/reinforcement-learning/actor-critic-a2c-a3c)) in NetEase's in-house RLEase library. Training was a curriculum. First, the **built-in bot** at difficulty 0.05 and then 1.0, with ["checkpoint rewards"](https://arxiv.org/abs/1907.11180) for advancing the ball. That taught offence (the model ended up beating the hard bot by more than ten goals) but also taught it to dribble everywhere, and SaltyFish call that model weak and easy to exploit. Then **self-play** on the scoring reward alone taught defence and passing. The opponent changed when the win rate reached a threshold, "say 80%", or after a fixed number of episodes, such as every 20. They also cloned WeKick into their opponent pool.

![SaltyFish's curriculum: easy bot, hard bot with checkpoint rewards, then self-play on goals only, and what each phase taught](/imgs/blogs/kaggle-google-research-football-solutions-13.webp)

Shaped style rewards (possession ±0.1, passes ±0.01) produced visibly different styles, the passing model making at least twice as many passes, but no strong model: the weights need tedious tuning and the events are not tied to scoring.

**Network surgery** let them add input features mid-training, OpenAI Five style, instead of restarting a weeks-long run. The network takes 13 separate input groups, each with its own small dense encoder, and concatenates them. That layout is what makes surgery easy: a new group is a new branch, and a wider group only touches its own encoder. The widths printed in their diagram let us add up what surgery did.

![SaltyFish's input heads before and after surgery: 261 numbers grow to 749, and 304 of them are the history of previous actions](/imgs/blogs/kaggle-google-research-football-solutions-18.webp)

The input grew from **261 to 749 numbers**, and the previous-action history accounts for 304 of the 488 added. That is one-hot memory: 19 numbers for each of the last 16 actions, after a first version with 4. Where WeKick gave the network an LSTM and let it decide what to remember, SaltyFish wrote the recent past into the input. Asked for a comparison of the grouped input against a flat one, the team said they had no compute left to run it.

Then the **legal-action masks**, one per value of `ball_owned_team`. When we own the ball, SLIDING is illegal. When the opponent owns it, all three passes, SHOT, DRIBBLE and STOP_DRIBBLE are illegal. When nobody owns it, all of those plus SLIDING. Masks cut the exploration space and sped up learning. But they also forbade a tactic SaltyFish spotted in one of WeKick's entries in the last weeks: **one-touch passing**.

![One-touch passing, redrawn: the ball is still in flight, so nobody owns it, and SaltyFish's mask blocks every pass at exactly the moment WeKick's receiver fires one](/imgs/blogs/kaggle-google-research-football-solutions-8.webp)

The receiver takes up position and faces the next target while the ball is in the air, then passes the moment it arrives. At that moment `ball_owned_team` is still -1, the "nobody owns it" mode, where SaltyFish's mask had made every pass illegal. In the last week SaltyFish trained a mask-free model; it learned the move, "though not as skillful as WeKick," and became their best submission: **1597.5 versus 1597.0**. Half a point is noise, so the honest reading is "removing the mask let the agent discover a tactic, and it did no worse."

This was not one team's mistake. liveinparis found the same bug in their own mask about three weeks before the end, and TamakEri's published code still has it.

![The same pass under three masks: while the ball is in flight only the mask-free model may pass, and in the receiver's one-touch window liveinparis's final code may too, while SaltyFish's masked model and TamakEri's code stay blocked](/imgs/blogs/kaggle-google-research-football-solutions-24.webp)

Compute: **80 CPU cores (about 190k episodes a week) in the months before Kaggle; then 1,000 cores per experiment, up to 2,500 in the final two weeks, and no need for GPUs.** At 20,000 or more frames per second, 1,000 cores is roughly 400 games a minute, in the same range as WeKick. The last 2,500 cores were split three ways: 1,000 for the mask-free model, 1,000 for the 16-action surgery and 500 for curriculum and imitation. Choosing opponents by Elo worked about as well as playing the newest model 70% of the time. Still training at the deadline: an [action semantics network](https://openreview.net/forum?id=ryg48p4tPH), a 20th "macro" action that hands control to a Python port of the built-in bot, and graph neural networks over the players.

**Assessment.** SaltyFish had similar hardware to WeKick for the final phase and lost by 188.3 points. Three differences stand out: a plain opponent pool rather than a league of strong styles, a mask that hid a tactic until the last week, and a final fortnight spread over several unfinished ideas. The curriculum is the part to copy. It replaces weeks of reward design with an opponent you already have, provided you treat the bot-trained model as a starting point and never as a candidate.

### Raw Beast (3rd): clone first, then RL on a leash

Raw Beast ([writeup](https://www.kaggle.com/competitions/google-football/discussion/200709)) is the contrasting approach: not pure self-play, but [imitation](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) followed by RL, the recipe AlphaStar used.

![Raw Beast's recipe as a schematic: clone the top bots, then improve the clone with RL inside a KL leash that is re-anchored each round](/imgs/blogs/kaggle-google-research-football-solutions-6.webp)

Step one: **supervised cloning of top submissions' replays** (cross-entropy plus an entropy bonus); the clone alone placed about 20th. To stretch scarce data they mirrored the pitch (usually helped), pooled only similar submissions (judged by action frequencies and an MDS embedding of clone distances), and pre-trained one torso on 20 submissions at once, "a significant boost." Step two: a custom PyTorch IMPALA **initialised from the clone**, with a **KL penalty to the clone**. When learning slows, typically after one to two days, the anchor is re-set to the current policy, so the leash moves with the agent. A trust-region KL per pass over an 800k-transition replay buffer, as in [TRPO](/blog/machine-learning/reinforcement-learning/trust-region-policy-optimization-trpo), kept each update small.

Why the leash is needed is best told in the comments. Without it, Tom Van de Wiele wrote, the agent "would forget about the finer tactics such as sliding" and quickly learn to run at the goal and shoot. Early on the value function is unreliable, so the policy chases whatever looks good on average. A lower learning rate did not help: dott found the policy moved in the same direction, only slower.

The leash leaves a fingerprint. Raw Beast published the action frequencies of four of their agents, and the ones that began as WeKick clones still play differently from the ones that began as SaltyFish clones.

![Action shares of two Raw Beast agents: the one started from a WeKick clone uses high passes, short passes and slides several times more often than the one started from a SaltyFish clone](/imgs/blogs/kaggle-google-research-football-solutions-19.webp)

After RL, the WeKick-derived agent still uses about 7% high passes against 2%, and slides roughly ten times as often. That also settles an authorship question: a commenter praised the agent's crosses from the byline, and Tom answered that RL had not invented them, they were cloned from WeKick. For the opponent pool this is a bonus, since two clones give two styles for free, where WeKick had to engineer each one.

**The learner.** Discount 0.999, terminal rewards only (+1 or -1 for a goal, 0 at the end of a half), unrolls of 32 or 64 steps, batches of 1,024 transitions, and an AlphaStar-style loss: TD(λ) value loss with λ = 0.9, the [IMPALA](https://arxiv.org/abs/1802.01561) policy loss, UPGO (which takes a policy step only toward outcomes better than the current value estimate), an entropy bonus and the KL to the clone. The importance-sampling ratios averaged about 0.9 after clipping at 1, so despite the replay buffer the data was almost on-policy; Tom guessed the off-policy correction could have been dropped.

**The games.** Half the experience was self-play and half came from a fixed pool of about ten diverse opponents, which stopped cycling. In games, the split was one third to two thirds. Both statements are true at once, because a self-play match yields data from both sides.

**The network** used 1-D convolutions over the 11 opponents and 11 teammates and a 2-D convolution over a 10 by 11 "pairs" tensor; deeper beat wider. Only the critic saw the opponent's active player, which lowers value variance without being needed at inference. The whole submission was about 700 KB.

**The budget.** The final run took four days at about 20 games a minute, around 115,000 games and 1.5 million updates, typically on 20 acting cores and one modest GPU. At the peak they ran about eight such experiments in parallel on cloud machines with a P100 and 16 cores each.

Raw Beast report that **clone strength predicted post-RL strength**: a better starting clone led to a better final agent. Practical tricks: separate actor and critic, critic learning rate twice the actor's, and the actor frozen until the critic was decent.

Two warnings from them apply to every Kaggle ladder. Two weeks before the deadline they discovered they had been training on **environment version 2.6, where passing was "fundamentally broken"**; on 2.8 their agent "became a big fan of passing." And the public ladder is noisy: **two identical agents submitted a day apart ended a week later almost 90 points apart**. Hence an internal ladder of rule-based, public, cloned and RL agents. Ninety points is also a warning about this post's own table: the gap from 4th to 10th is only 32.1.

**Assessment.** This is the best return on compute in the top three: roughly a fortieth of WeKick's cores per experiment, for a rating 33.2 points below SaltyFish. The price is dependence. The recipe needs strong public replays, so somebody else must have solved exploration first, and the two teams Raw Beast cloned are the two that finished ahead of it. In a private setting without a stronger agent to copy, this door is closed. With one, such as logs from an existing controller or human operators, it is the first thing to try.

### TamakEri (5th): three weeks, a borrowed library, and every trick at once

TamakEri (kyazuki and YuriCat) joined **three weeks before the deadline**; their [writeup](https://www.kaggle.com/competitions/google-football/writeups/tamakeri-tamakeri-5th-place-solution) is a checklist for compressing an RL project onto [HandyRL](https://github.com/DeNA/HandyRL), an off-policy distributed policy gradient with clipped importance sampling. It also contains the closest thing to an ablation in this competition.

![TamakEri's 17 submitted models: rating rises almost in step with win rate against the hard built-in AI, from about 666 for the first RL model to 1471.0 for the final ensemble](/imgs/blogs/kaggle-google-research-football-solutions-20.webp)

Each dot above is one submitted model, labelled with what was new when it was made. Values are read off their chart:

| Model | Win rate vs hard AI | Ladder rating |
| --- | --- | --- |
| First RL model | about 0.09 | about 666 |
| With action history | about 0.18 | about 975 |
| With supervised learning | about 0.25 | about 1161 |
| With distillation | about 0.71 | about 1348 |
| With UPGO | about 0.77 | about 1410 |
| With score reward | about 0.80 | about 1396 |
| With the new action set | about 0.87 | about 1446 |
| Ensemble (final) | about 0.86 | 1471.0 |

Two warnings before reading causes into it. Every later model also trained for longer, and the points between are a few dozen rating apart on a ladder where Raw Beast saw 90 points of noise. What is safe to say: the early fixes were worth hundreds of points each, and no late trick was. The correlation is the more useful result. Across the 17 dots it is about 0.92 by our estimate, so a cheap offline test against the built-in AI could rank candidates without waiting days for the ladder.

- **Two targets.** A *value* (match outcome) and a *return* (discounted goals, reset after each goal). The policy follows the average of a UPGO(λ) and a TD(λ) advantage: win the match and score the next goal.
- **A fading warm start.** Top replays filled 10% of the buffer, removed once action accuracy saturated.
- **Football-shaped actions.** Each action repeats 4 steps, plus 32 compound "pass or shot plus direction" actions (ids 20 to 51), which improved crosses and shots.
- **Opponents tuned to a 50% win rate.** Self-play rose from 10% to 80% of games; the rest were simple bots, five public rule-based notebooks, the hard built-in AI and past models. Self-play opponents acted deterministically, so the learner faced a slightly stronger copy; about 30% of games began from a rule-based opening for state variety.
- **Distillation** taught each new architecture from the old model through a KL loss, beating rule-based bots "in a few hours."

![TamakEri's two targets on an illustrative 2 to 1 match: the return resets after each goal, the value aims at tanh(1) = 0.76](/imgs/blogs/kaggle-google-research-football-solutions-10.webp)

Their repository, [YuriCat/TamakEriFever](https://github.com/YuriCat/TamakEriFever), shows how the two targets become one gradient. It carries no licence file, so this is a paraphrase of `handyrl_core/train.py` in our own pseudocode, not a copy:

```python
# Pseudocode after TamakEriFever's off-policy target computation (paraphrased).
# V: value head (who wins), R: return head (next goal), t runs backwards.
v_lam[t]  = (1 - lam) * V[t+1] + lam * v_lam[t+1]              # target for the value head
v_upgo[t] = max(V[t+1], (1 - lam) * V[t+1] + lam * v_upgo[t+1])  # never below the critic
r_lam[t]  = reward[t] + gamma * (1 - goal_scored[t]) * (
                (1 - lam) * R[t+1] + lam * r_lam[t+1])         # restarts after a goal

adv_value  = v_upgo[t] - V[t]
adv_return = r_lam[t]  - R[t]
advantage  = min(1, pi_new / pi_old) * (adv_value + adv_return) / 2
```

Line by line. The value target blends the next estimate with the longer backup, as in any TD(λ). The UPGO line takes the larger of that blend and the critic's own estimate, so a good position later ruined by a mistake is not blamed on the earlier moves. The return line multiplies the future by zero whenever a goal has just been scored: what happens after the kickoff says nothing about the attack before it. The last line averages the two signals and clips the importance ratio at 1, so stale off-policy data can only be trusted less, never more.

The code adds details the writeup leaves out. Because football is zero-sum, both players' value estimates of the same state are averaged after flipping the sign of one, a free variance reduction. The outcome target is tanh of the goal difference raised to the power 0.8, slightly softer than the plain tanh in the writeup: a 4 to 1 win is worth 0.984 rather than 0.995. Discounts are set per second of play, 0.97, which is 0.997 per step at ten steps a second. The network has five self-attention blocks, 96 wide with eight heads, next to a small CNN over player pairs and a GRU over the last 8 actions.

Win rate against the hard built-in AI reached about **90%** for the last model. Compute: a small experiment used 96 worker cores and one T4; in the last three days **about 4,000 CPUs and 20 T4 GPUs ran in total, and the final agent had played about 700k games**. An ensemble that averages the policies of several models was their best submission, but the newest version of it never played: a new submission could not be made while the previous one was still scoring. Their worked ensemble example also slips: the middle entry is (0.8 × 3 + 0.5 × 1 + 0.6 × 2) / 6 = 4.1 / 6 = **0.683**, not the printed 0.663, and only 0.683 sums to 1 with the others.

**Assessment.** A top-five finish in three weeks is the best argument here for starting from a library instead of a framework of your own. The tricks that mattered most were the ones that saved time: a supervised start, distillation and a trustworthy offline metric. The two-target critic is elegant and does the same job as WeKick's multi-head value with less tuning, since "win" and "next goal" come from the rules rather than from a designer. The weak spot is the mask, which still forbids passes when nobody owns the ball.

### liveinparis (6th): self-play from nothing on one workstation

liveinparis trained PPO **from scratch with no demonstrations**, and its [writeup](https://www.kaggle.com/competitions/google-football/discussion/201376) shows the competition did not require an industrial budget: **30 CPU cores and one RTX 2080 for 370 hours**, about 450,000 episodes, or roughly 1.35 billion steps at 3,000 steps each. Rare among the top teams, they also published [the full training code](https://github.com/seungeunrho/football-paris) under the MIT licence, and it corrects their own writeup in three places.

**The training curve.** In the comments they listed the rating of every checkpoint they uploaded. A reader then noticed the update counts could not be right, and the author found a counting bug: every number had to be divided by 32. Corrected:

| Updates (corrected) | Games (approx.) | Ladder rating |
| --- | --- | --- |
| 0.94M | 102k | 1282.6 |
| 1.38M | 149k | 1311.6 |
| 1.72M | 186k | 1319.7 |
| 2.00M | 217k | 1334.0 |
| 2.22M | 240k | 1372.6 |
| 2.50M | 271k | 1379.3 |
| 3.09M | 335k | 1405.5 |
| 3.50M | 379k | 1438.2 |
| 4.00M | 433k | 1430.2 |
| 4.16M | 450k | 1469.4 |

![liveinparis's ladder rating against self-play games on a log axis: the points follow a straight line worth about 86 rating points per doubling](/imgs/blogs/kaggle-google-research-football-solutions-21.webp)

The games column is our scaling from the 450,000 total. On a log axis the points sit close to a line worth **about 86 rating points per doubling of games** (R² about 0.94), with no sign of flattening. The team thought so too: the agent "would be better" with more training. Extending the line is tempting and unsafe, but it gives a feel for the price list. Three more weeks on the same machine would have bought something like the gap between 6th and 3rd. Meanwhile their win rate against the hard AI stopped moving at about 90%, so here the built-in bot ceased to be a useful yardstick just when TamakEri's data ends.

**A hierarchical action space.** The eight moves fold into one "move" action, and a second head picks the direction. The writeup counts 17 actions reduced to 10. The released code keeps all 19 and has **12** first-level choices.

![liveinparis's action hierarchy as coded: a first head with 12 choices, and a second head with 8 directions used only when the first picks move](/imgs/blogs/kaggle-google-research-football-solutions-23.webp)

The point is what a fresh network does. With a flat, uniform policy over 19 actions, 8 in 19 choices are moves and a shot comes up 1 time in 19. With the hierarchy a shot comes up 1 time in 12, so kicks are explored more often before the agent knows anything.

**Action blocking with an exception.** The mask is the interesting piece of code, because it contains the fix for the one-touch problem that cost SaltyFish. From [`encoders/encoder_basic.py`](https://github.com/seungeunrho/football-paris/blob/main/encoders/encoder_basic.py) (MIT, copyright 2020 seungeunrho; lines joined and trimmed):

```python
if obs['ball_owned_team'] == 1:  # opponents owning ball
    avail[LONG_PASS], avail[HIGH_PASS], avail[SHORT_PASS], avail[SHOT], avail[DRIBBLE] = 0, 0, 0, 0, 0
elif obs['ball_owned_team'] == -1 and ball_distance > 0.03 and obs['game_mode'] == 0:
    # Ground ball and far from me
    avail[LONG_PASS], avail[HIGH_PASS], avail[SHORT_PASS], avail[SHOT], avail[DRIBBLE] = 0, 0, 0, 0, 0
else:  # my team owning ball
    avail[SLIDE] = 0

# if too far, no shot
ball_x, ball_y, _ = obs['ball']
if ball_x < 0.64 or ball_y < -0.27 or 0.27 < ball_y:
    avail[SHOT] = 0
elif (0.64 <= ball_x and ball_x <= 1.0) and (-0.27 <= ball_y and ball_y <= 0.27):
    avail[HIGH_PASS], avail[LONG_PASS] = 0, 0
```

The first branch is the usual rule: no kicks while the opponent has the ball. The second blocks kicks on a loose ball only if it is **more than 0.03 pitch units away**, roughly a metre and a half. Inside that radius the code falls through to the last branch, which treats the ball as ours: passes are legal and sliding is not. That single distance test is the whole fix. The final block forbids shots from outside the penalty area and, inside it, forbids high and long passes, which is a football opinion hard-coded into the policy. In the network the mask is applied by subtracting a huge number from the blocked logits before the softmax.

**The reward.** The writeup lists three zero-sum terms. The [released rewarder](https://github.com/seungeunrho/football-paris/blob/main/rewarders/rewarder_basic.py) has a fourth.

![liveinparis's reward as coded: five ball zones from -0.006 to +0.006 per step with side strips at the smaller value, plus goals, yellow cards and a win bonus that is not zero-sum](/imgs/blogs/kaggle-google-research-football-solutions-22.webp)

A goal is worth +5 or -5, a yellow card -1 to the side that gets it and +1 to the other, and every step the ball spends in a zone pays the small amount on the map. Over a 3,000-step match the zone term can add up to 18 at most (3,000 × 0.006), so it is a steady pressure to carry the ball forward rather than a rival to goals. The scale was chosen on purpose: the author aims for total rewards of about 20 in a good game, here a 3-0 win. The unlisted term pays **+5 for winning at the final whistle and nothing for losing**, so it is not zero-sum. The reward still points the right way, because the only method of collecting it is to win, but it makes a decisive game worth more to the pair than a draw.

**Opponents by age.** A checkpoint every hour; 50% of opponents from the latest 10, 50% uniform over the whole pool, a fresh draw after every match. Illustrative toy version with the same rule as their code:

```python
# Illustrative toy of liveinparis's opponent rule: writeup wording, same logic as their actor.py.
import random
from collections import Counter

def pick_opponent(checkpoints, rng):
    """50% one of the latest 10 checkpoints, 50% uniform over the whole pool."""
    if len(checkpoints) > 10 and rng.random() < 0.5:
        return rng.choice(checkpoints[-10:])
    return rng.choice(checkpoints)

rng = random.Random(0)
pool = [f"ckpt_{h:03d}" for h in range(380)]  # the pool size at the final submission
draws = Counter(pick_opponent(pool, rng) for _ in range(1_000_000))
recent = sum(n for c, n in draws.items() if int(c[5:]) >= 370)
print(f"share of games vs latest 10 checkpoints: {recent / 1e6:.3f}")
print(f"games vs one recent checkpoint : {draws['ckpt_375']:>6}")
print(f"games vs one ancient checkpoint: {draws['ckpt_005']:>6}")
```

```console
share of games vs latest 10 checkpoints: 0.513
games vs one recent checkpoint :  51486
games vs one ancient checkpoint:   1323
```

By the final submission the pool held about 380 agents. Each recent checkpoint then gets about 39 times the games of each old one, but no old checkpoint is ever dropped. The network is a 256-unit LSTM behind small dense encoders and a 1-D convolution over each team's players. In a bake-off against the medium-level bot, that convolution beat transformer, pooling and attention encoders.

**Assessment.** This is the reference recipe for a small team: public code, one machine, no replays, and a rating within 5 points of a team that had thousands of cores for the finish. The author credits exploration helpers (hierarchy, ball-position reward, blocking) for the fast start, though they were tested only against the built-in bot, not in full self-play. Compared with WeKick's league, liveinparis gets diversity from *time* while WeKick engineered it from *style*. The first is nearly free, and all its opponents share the same ancestry and so the same blind spots.

### s_toppo (7th): imitation without RL

[s_toppo](https://www.kaggle.com/competitions/google-football/discussion/200912) (e-toppo and s_shohei) trained no RL at all: they cloned WeKick and SaltyFish replays with LightGBM and CatBoost, one of the odder sights in a competition about deep RL. Their [public notebook](https://www.kaggle.com/code/iiyamaiiyama/s-toppo-solution-lb-1400), cloning SaltyFish alone with CatBoost, scored about 1400.

The notebook is a tabular pipeline. Each frame of a replay becomes one row, and the label is the action the copied team took next. Since trees cannot see geometry, the team computes it for them: distances and angles to the ball and both goals, where the ball will be in 10 and 20 steps, how crowded the active player is, the offside line, the score and the clock. It also estimates which teammate a pass would go to and how good that pass is, and adds 42 differences between pairs of features. Then a single depth-8 CatBoost model with learning rate 0.1 and up to 2,500 trees, validated on folds split by match so that neighbouring frames never land on both sides.

The step that matters most is what they throw away.

![s_toppo's notebook drops idle, sliding, dribble and all release frames, and one in three "right" frames, before training](/imgs/blogs/kaggle-google-research-football-solutions-26.webp)

Most frames in a replay carry no decision: the player keeps running and the recorded action is "idle". A classifier trained on all of them learns to do nothing. Dropping idle, dribble and release frames (and, in the notebook, slides too), and thinning out "right", forces the model to answer the useful question: *given that you act, what do you do?* Because directions and sprint are sticky, repeating them costs nothing in play.

The second step is choosing whom to copy. One submission has too few episodes, but naive pooling of different styles scored worse, both in validation and on the ladder. So they computed the 19 action frequencies of each submission and clustered them by correlation. Their [clustering notebook](https://www.kaggle.com/code/iiyamaiiyama/clustering-agents) finds three groups among WeKick's own submissions, which fits the league of styles WeKick later described.

![s_toppo's clustering, illustrative frequencies: two styles, and a naive pool that averages them into neither](/imgs/blogs/kaggle-google-research-football-solutions-11.webp)

What failed: mirroring the pitch, both as training augmentation and at prediction time. What they could not fit: averaging the models of several folds, which broke the 100 MB and 0.5-second limits.

**Assessment.** Seventh place, 0.5 points behind a 370-hour RL run, for the price of a feature table. It is the strongest value for effort on the board and the right baseline for any ladder with public replays. The ceiling is just as clear. The clone finished 131.7 points below SaltyFish and 320.0 below WeKick, the two teams it copied, because it reproduces decisions without the ability to recover when it reaches a state its teacher never visited. Raw Beast started from the same kind of clone and used RL to pass that ceiling.

## 7. What did not work

Every item below is reported in a writeup, not inferred; the explanations are ours where marked.

- **Rules.** Raw Beast tried a rule-based agent first and abandoned it: "not going to scale." This from two people who had each topped an earlier Kaggle simulation with rules. Late in the competition they also tried to patch their RL agent with rules and found it hard to improve on what it already did.
- **Hand-crafted, per-mode rewards (Raw Beast).** Separate agents and rewards for four game phases were "a bad idea"; RL took off only once the reward became plain goals scored and conceded, the opposite of WeKick's dense shaping. A plausible reconciliation (ours): Raw Beast started from a clone that already scored, so goals were not sparse for them.
- **Checkpoint and style rewards (SaltyFish).** Useful for a first clue on offence, never for a strong model. The reward pays for carrying the ball, so the agent carries the ball.
- **Shared actor-critic torso and transformers (Raw Beast).** liveinparis's bake-off also ranked a transformer below 1-D convolution, though TamakEri's attention network finished between the two teams. With 22 tokens and a simulator-bound budget, architecture was not where the rating was (our reading).
- **Combining agents with hierarchical RL (Raw Beast).** Their best single agent beat every combination. TamakEri's plain policy averaging did become their top submission, so averaging similar policies is the safer form of the idea.
- **Masking "no-effect" actions (Raw Beast).** Blocking "right" while already running right was meant to shrink the search space and did not help. It is a third data point, after SaltyFish and liveinparis, that masks promise more than they deliver.
- **RL with no self-play and no KL (Raw Beast).** It overfitted to its fixed opponents. Felix Yu hit the same wall independently: his agent beat every public bot by more than two goals and gained almost nothing on the ladder over them.
- **Mirroring.** Agents are asymmetric: flipped data usually but not always helped Raw Beast's clones, forcing every state into one half failed, and s_toppo gained nothing. Check that both the game and the *data source* are symmetric before you double your dataset.

## 8. Beyond the top ten: every other writeup

We found **14 writeups at any rank (forum threads plus the Writeups tab), all covered here**: six in the top ten above, eight below, grouped by approach.

**Imitation of the leaders.** [Ken+digimagi](https://www.kaggle.com/competitions/google-football/writeups/ken-digimagi-12th-place-solution-ml-approach) (12th, 1407.0) framed WeKick's actions as multi-class classification with one LightGBM model per ball-owning player, tuned by Optuna; their notebook alone scored about 1395. [Ceshine Lee](https://www.kaggle.com/competitions/google-football/writeups/ceshine-16th-place-solution) (16th, 1300.7) sampled actions from an MLP imitating WeKick, plus rules to steer it back to familiar states, because a cloned agent cannot explore. [Kirderf](https://www.kaggle.com/competitions/google-football/discussion/201153) (18th, 1285.0) trained an 8M-parameter network on about 10M steps from episodes rated above 1400, then fine-tuned on episodes above 1500 and 1600.

**Clone, then RL.** [Felix Yu](https://www.kaggle.com/competitions/google-football/discussion/201161) (Road to Reality, 25th, 1244.0) ran Raw Beast's recipe on two home machines with a 2080Ti, a 1080 and quad-core CPUs. The [blog post](https://flyyufelix.github.io/2020/12/02/google-football-rl.html) is the best public account of what each stage was worth.

![Felix Yu's rating by stage: imitation 900 plus, PPO with a KL term about 1050, self-play about 1150, a small league about 1250](/imgs/blogs/kaggle-google-research-football-solutions-25.webp)

RL from scratch beat the easy bot after 20M steps and then stalled. Cloning about 333 games (1M frames) took two days and matched the hard bot. PPO from that clone first got *worse*, because the critic started from nothing while the actor started strong; a KL term to the clone fixed it. In [the code](https://github.com/flyyufelix/google_research_football_kaggle) that is one line added to the PPO objective, `policy_loss + 0.1 * kl_loss + vf_coef * value_loss`. Then came the instructive mistake: Felix dropped the KL term for self-play, reasoning that rewards were now frequent enough, and training turned unstable. After reading Raw Beast's writeup they named that, a weak starting clone, a slow image input and a league of inferior bots as the main regrets. Offline RL (DQN and CQL on downloaded games) failed too, with Q-values blowing up.

**Assessment.** The same recipe finished 3rd and 25th. The differences are clone quality, input speed and keeping the leash on, which is a fair summary of where the work is.

**RL against bots.** [kutopon](https://www.kaggle.com/competitions/google-football/discussion/200945) (kuto and higepon, 59th, 1174.0) ran SEED RL for 1,625M steps, raising built-in difficulty by 0.05 and decaying the checkpoint reward whenever average reward passed 1, then mixed in rule-based and random-forest bots; the ladder climbed only as the opponent mix widened.

**Rules, sometimes with ML.** [LiamK](https://www.kaggle.com/competitions/google-football/discussion/201202) (22nd, 1265.8) scored candidate passes as position value times a LightGBM pass-success probability, on a laptop. [Ahmet Erdem](https://www.kaggle.com/competitions/google-football/discussion/200879) (21st, 1270.3) kept an object-oriented rule bot ([repo](https://github.com/aerdem4/google-football)) and, like Raw Beast, trained on the wrong engine version (2.3) to the end. [HuiUnited](https://www.kaggle.com/competitions/google-football/writeups/hui-united-my-human-learning-bot-rank-31st) (31st, 1221.4) hand-fixed a public rule bot from replays: careful slides, a last defender who marks the highest attacker.

The pattern holds below the top: pure rules topped out near 1270, imitation of the leaders reached 1395 to 1466, and every writeup above that ran RL.

## 9. Lessons that transfer

**1. Check whether the game removes credit assignment before you choose RL.** One controlled player per step is why methods that failed on Halite's fleet worked on one footballer. (Raw Beast; Halite.)

**2. Buy games first, then diversity.** liveinparis gained about 86 points per doubling of games, and WeKick's base models led before any league existed. The league of distinct styles then added about +100 Elo internally. (WeKick, liveinparis.)

**3. In self-play, shaped rewards must be zero-sum.** Otherwise two copies of your agent can farm the shaping together, as the toy shows. And if the ladder ignores margin, shrink the goal reward when ahead. (WeKick writeup and comments.)

**4. Clone first, then RL on a re-anchored KL leash.** Clone quality predicted final quality, and dropping the leash in self-play cost Felix Yu stability. (Raw Beast, Felix Yu.)

**5. Action masks are a double-edged sword.** They speed up early learning and can forbid the best emergent tactic. Three teams blocked the one-touch pass. Loosen the mask near its boundary, as liveinparis did, or train a mask-free model before the end. (SaltyFish, liveinparis.)

**6. Scale the simulator, not the model, and distrust the public ladder.** Vectors over images, many CPU actors; identical agents drifted 90 points apart on the ladder. (WeKick, SaltyFish, Raw Beast writeups.)

### If you enter a competition like this

- Count the units you control per step. One or a few: RL is a serious candidate.
- Download the top replays on day one: imitation data, GAIL target, sparring partner.
- Start from a clone if you can; start from shaped, zero-sum rewards if you cannot.
- Remember that the rating ignores margin. Do not shape for big wins; shape for reliable ones.

Further reading: [RL for game playing, from Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago) and [emergent behaviour and multi-agent games](/blog/machine-learning/reinforcement-learning/emergent-behaviour-and-multi-agent-games). Next, *Rock Paper Scissors* and *Santa 2020 Candy Cane* swing the light back left.

## References

Ranks and scores come from the final Kaggle leaderboard; everything else comes from the linked writeups, comments and code.

**Competition**

- [Organisers' recap](https://www.kaggle.com/competitions/google-football/discussion/204645)
- [WeKick's 81 winning games, shared by HuiUnited](https://www.kaggle.com/competitions/google-football/discussion/203384)
- [Environment action and observation docs](https://github.com/google-research/football/blob/master/gfootball/doc/observation.md)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | WeKick | [discussion](https://www.kaggle.com/competitions/google-football/discussion/202232) | none found | [TiKick](https://arxiv.org/abs/2110.04507) · [press account, in Chinese](https://www.qbitai.com/2020/12/20822.html) |
| 2nd | SaltyFish | [writeup](https://www.kaggle.com/competitions/google-football/writeups/saltyfish-saltyfish-current-2nd-place-solution) | none found | |
| 3rd | Raw Beast | [discussion](https://www.kaggle.com/competitions/google-football/discussion/200709) | none found | |
| 5th | TamakEri | [writeup](https://www.kaggle.com/competitions/google-football/writeups/tamakeri-tamakeri-5th-place-solution) | [TamakEriFever](https://github.com/YuriCat/TamakEriFever) | |
| 6th | liveinparis | [discussion](https://www.kaggle.com/competitions/google-football/discussion/201376) | [football-paris](https://github.com/seungeunrho/football-paris) · [encoder](https://github.com/seungeunrho/football-paris/blob/main/encoders/encoder_basic.py) · [rewarder](https://github.com/seungeunrho/football-paris/blob/main/rewarders/rewarder_basic.py) | |
| 7th | s_toppo | [discussion](https://www.kaggle.com/competitions/google-football/discussion/200912) | [solution notebook](https://www.kaggle.com/code/iiyamaiiyama/s-toppo-solution-lb-1400) · [clustering notebook](https://www.kaggle.com/code/iiyamaiiyama/clustering-agents) | |
| 12th | Ken+digimagi | [writeup](https://www.kaggle.com/competitions/google-football/writeups/ken-digimagi-12th-place-solution-ml-approach) | | |
| 16th | Ceshine Lee | [writeup](https://www.kaggle.com/competitions/google-football/writeups/ceshine-16th-place-solution) | | |
| 18th | Kirderf | [discussion](https://www.kaggle.com/competitions/google-football/discussion/201153) | | |
| 21st | Ahmet Erdem | [discussion](https://www.kaggle.com/competitions/google-football/discussion/200879) | [google-football](https://github.com/aerdem4/google-football) | |
| 22nd | LiamK | [discussion](https://www.kaggle.com/competitions/google-football/discussion/201202) | | |
| 25th | Felix Yu | [discussion](https://www.kaggle.com/competitions/google-football/discussion/201161) | [google_research_football_kaggle](https://github.com/flyyufelix/google_research_football_kaggle) | [blog post](https://flyyufelix.github.io/2020/12/02/google-football-rl.html) |
| 31st | HuiUnited | [writeup](https://www.kaggle.com/competitions/google-football/writeups/hui-united-my-human-learning-bot-rank-31st) | | |
| 59th | kutopon | [discussion](https://www.kaggle.com/competitions/google-football/discussion/200945) | | |

The teams ranked 4th, 8th, 9th and 10th published no writeup.

**Code and earlier work**

- [HandyRL](https://github.com/DeNA/HandyRL)

**Papers**

- [Google Research Football (Kurach et al., 2019)](https://arxiv.org/abs/1907.11180)
- [MOBA training framework (Ye et al., 2019)](https://arxiv.org/abs/1912.09729)
- [Multi-head value (Ye et al., 2020)](https://arxiv.org/abs/2011.12692)
- [AlphaStar (Vinyals et al., 2019)](https://www.nature.com/articles/s41586-019-1724-z)
- [GAIL (Ho and Ermon, 2016)](https://arxiv.org/abs/1606.03476)
- [IMPALA (Espeholt et al., 2018)](https://arxiv.org/abs/1802.01561)
- [Action Semantics Network (Wang et al., 2020)](https://openreview.net/forum?id=ryg48p4tPH)

**Related posts on this blog**

- [Markov Decision Processes](/blog/machine-learning/reinforcement-learning/markov-decision-processes)
- [The Credit Assignment Problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem)
- [Proximal Policy Optimization](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo)
- [Reward Hacking and Goodhart's Law](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law)
- [N-step returns and TD(lambda)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda)
- [Multi-Agent RL](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals)
- [Nash Equilibria and Game Theory for Multi-Agent RL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl)
- [Actor-Critic, A2C, and A3C](/blog/machine-learning/reinforcement-learning/actor-critic-a2c-a3c)
- [Offline RL](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets)
- [Trust Region Policy Optimization](/blog/machine-learning/reinforcement-learning/trust-region-policy-optimization-trpo)
- [RL for Game Playing](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago)
- [Emergent Behaviour in Multi-Agent Systems](/blog/machine-learning/reinforcement-learning/emergent-behaviour-and-multi-agent-games)
