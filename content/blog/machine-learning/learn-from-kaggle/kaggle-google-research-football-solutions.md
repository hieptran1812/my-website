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
readTime: 18
---

> **TL;DR.** Google Research Football with Manchester City F.C. (September to December 2020, 1,138 teams, $6,000 in prizes) asked each agent to steer one footballer in a full 11-vs-11 match. **WeKick (Tencent) won with 1785.8**, 188.3 rating points ahead of SaltyFish (NetEase Fuxi, 1597.5), with Raw Beast (Tom Van de Wiele and dott) third at 1564.3. All three used deep RL. WeKick's recipe: PPO with an LSTM on a hand-extended vector state, zero-sum shaped rewards, GAIL to copy a rival's counter-attack, and an AlphaStar-style league of deliberately different styles. **Winning family: RL self-play.** **The one lesson:** RL wins a Kaggle ladder when the game removes the multi-unit credit-assignment problem and observations are cheap enough to play millions of games on CPUs; then diversity of opponents, not depth of network, is what separates first from second.

![The approach strip: Google Research Football (2020) was won by the RL self-play family](/imgs/blogs/kaggle-google-research-football-solutions-1.webp)

The strip above is the mental model for the whole series. Each competition post lights one of five families: hand-written rules, search, imitation of replays, RL self-play, or a hybrid. In the first months of 2020 the light sat on the left. Halite IV, a few weeks earlier, was won by rules after its eventual winner spent a month failing to make RL work. Then Google Brain and Manchester City put a football simulator on Kaggle, and for the first time the light jumped to the right.

Raw Beast, a team that had already won simulation competitions with hand-written bots, put it bluntly in their writeup: this was "the first competition that really required reinforcement learning (RL) to excel." Their rule-based attempt, they wrote, "quickly became clear that this was not going to scale." This post explains why football was different, takes WeKick's winning agent apart until you could rebuild a baby version, and pulls out what transfers to the next game.

The ladder mechanics are in the series opener, *How Kaggle simulation competitions work*. One detail matters here: **the rating ignores the margin of victory.** A 5 to 0 counts the same as a 1 to 0.

## 1. The game in 60 seconds

![Game card: you control one of eleven players, chosen automatically, with 19 discrete actions per step over 3,000 steps](/imgs/blogs/kaggle-google-research-football-solutions-2.webp)

Explain it to a friend first. It is a full football match, eleven against eleven, in Google's Research Football physics engine, with offsides, yellow and red cards, and players who get tired. But you do not coach the team. You are plugged into **one player at a time**: the ball carrier when your side has the ball, the player nearest the ball when it does not. The built-in game AI drives your other ten teammates, and the opponent's agent does the same on its side.

Each step you pick one of **19 discrete actions**: eight movement directions plus idle, four ball actions (short pass, long pass, high pass, shot), three modifiers (sprint, dribble, sliding), and three "release" actions that cancel a held direction, sprint or dribble. A match is **3,000 steps**, two halves of 1,500, with no side swap at half time. Observations are mirrored so your agent always attacks left to right, so it only ever learns one direction of attack.

Now the same thing as an [MDP](/blog/machine-learning/reinforcement-learning/markov-decision-processes):

| Component | Google Research Football on Kaggle |
| --- | --- |
| State | Full raw observation: all 22 positions and directions, ball, tiredness, cards, score, game mode |
| Action | 19 discrete actions for the one active player |
| Reward | +1 / -1 per goal; the match result (win, draw, loss) drives the ladder rating |
| Horizon | 3,000 steps |
| Opponent | Another team's submitted agent, matched by rating |
| Per-step budget | `actTimeout = 0.5` s in today's `kaggle-environments`; the 2020 competition value is unverified |
| Submission | 100 MB maximum, 5 submissions per day |

One more fact matters for later. Raw Beast reports their agents took 0.01 to 0.15 s per action, comfortably inside the budget. None of the top writeups describes search at decision time: each agent is a learned policy queried once per step.

## 2. What made it hard, and what made it RL-friendly

**The hard part is the horizon.** A goal is the only true reward, and goals are rare events inside a 3,000-step match. An agent that starts out random almost never scores, so the gradient signal is close to zero for a long time. That is the [credit-assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) in its purest form: which of the thousands of actions before this goal deserves credit for it?

The physics is continuous and partly hidden in the action semantics. "Sticky" actions (a held sprint or direction persists until released), tiredness and cards mean the raw observation is not quite Markov. Raw Beast added hand-made features such as "time since last pass, shot, slide" and offside flags specifically to restore Markovness. WeKick added relative poses, offside flags, and sticky-action, card and tiredness features on top of the standard 115-number "simple115" vector.

Yet compared with the competition just before it, football handed RL three gifts:

| Property | Halite IV (won by rules) | Google Research Football (won by RL) |
| --- | --- | --- |
| Units you control | Many ships and shipyards at once | Exactly one player, picked for you |
| Credit assignment across units | The core problem: which ship caused the gain? | None: one actor per step |
| Observation cost | Spatial board | A vector of about 115 numbers, cheap to simulate |
| Hand-coded bot quality | A strong human strategy fits in rules | Rules "not going to scale" (Raw Beast) |
| Learning signal | Halite collected, team-level | Goals, plus easy-to-define dense events (possession, passes) |

The second row decided it. The Halite winner's writeup, covered in *Halite IV*, blamed per-unit credit assignment for RL's failure, and football removed that problem by construction. The fourth row closed the door on the alternative.

The third row decided who could compete: cheap vector observations meant thousands of CPU simulators with no GPU in the loop, which industrial labs had.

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

Read the chart before the table. WeKick's lead over SaltyFish is 1785.8 minus 1597.5, or **188.3 points**. The distance from SaltyFish down to 7th place is 1597.5 minus 1465.8, or 131.7. The winner was further ahead of second than second was ahead of the rest of the top seven. On a ladder that ignores margin of victory, a gap like that means WeKick beat almost everyone, almost every time.

Two other rows deserve a look. Seventh place went to a team that trained no RL at all: s_toppo cloned the replays of WeKick and SaltyFish with gradient-boosted trees, clustering agents by their action distributions before pooling data so it did not average two incompatible styles. Imitation of the leaders got within half a rating point of 6th. And 4th place has no public writeup, so we do not know what they did, and this post will not guess.

## 4. The winning solution, explained

WeKick's writeup opens with one sentence: "We totally build our agents using reinforcement learning and selfplay." The parts are each familiar from the RL literature. What wins is how they were combined, so we will build it up in the order the problems arise.

### 4.1 The learner: PPO with memory, on vectors

The base algorithm is [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo), adapted from OpenAI Baselines, running on an asynchronous distributed framework modelled on Ye et al. 2019 (earlier Tencent distributed RL work). Rollout workers play matches and stream trajectories; a learner updates the policy and pushes weights back.

The network is deliberately plain: dense 256-wide layers plus an **LSTM over 32 steps with 256 hidden units**, trained with Adam at a fixed learning rate of 1e-4. The LSTM is there for the non-Markov parts: sticky actions and momentum that a single frame does not show.

The interesting choice is what they removed. Google Research Football also offers a "super mini map" (SMM), a stack of small images of the pitch, made for convolutional networks. WeKick tried SMM with CNNs and **dropped it as too slow**. Simulated steps were the scarce resource, so they put the effort into features instead: the 115-number simple115 vector extended with relative poses, offside flags, and sticky-action, card and tiredness features.

> When the environment, not the network, is your bottleneck, the best architecture is the one that lets you play the most games.

### 4.2 The reward: dense, decomposed, and zero-sum

A goal-only reward is too sparse to learn from scratch in reasonable time, so WeKick shaped it. The shaped terms, from their writeup:

- **±0.2** when possession changes hands
- **±0.2** for a slide
- **±0.001** per step of holding the ball
- **+0.1** per pass in a move that ends in a goal

Shaping is dangerous. Give an agent +0.2 for winning the ball and you have also, implicitly, given it a reason to lose the ball so it can win it back. In self-play, where both sides share the same network, two copies of the agent can learn to pass the ball back and forth between teams forever, each farming the bonus. This is [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law) in a form that self-play makes especially likely.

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

The second reward trick is a **multi-head value function** (Ye et al. 2020): the reward is split into components, each with its own value head and its own discount factor. Goal reward can be valued with a long horizon while short-lived events like ball holding use a short one, so the critic does not have to blend signals that live on very different timescales into one number. This is a cheap, general fix for the problem that [n-step returns and TD(λ)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) address from another angle: one discount factor rarely suits every part of a reward.

### 4.3 The opponents: GAIL and a league of styles

Pure self-play has a known failure: the agent gets very good at beating *itself* and develops blind spots against styles it never meets. On a ladder of 1,138 teams, you meet all of them. WeKick's answer was borrowed from DeepMind's AlphaStar: train a **league** of agents with deliberately different styles, then train a final model whose job is to beat the whole league.

![WeKick's league, reconstructed from their writeup: distinct styles feed a final model trained to beat all of them](/imgs/blogs/kaggle-google-research-football-solutions-5.webp)

The styles named in the writeup are counter-attack, short-pass and ball-holding. One of them came from an unusual source. WeKick noticed that a rival team, **kangaroo**, played a counter-attacking style that was hard to describe with a hand-written reward. Instead of trying, they ran **GAIL** (generative adversarial imitation learning) on kangaroo's replays: a discriminator learns to tell kangaroo's moves from the agent's, and the agent is rewarded for fooling it. Replays are public on a Kaggle ladder, so every opponent's style is available as training data.

This turns the leaderboard into a curriculum: the final agent only needed to beat the mixture of styles the ladder would throw at it. The theory behind why a population beats a single lineage is in [multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) and [Nash equilibria and game theory for MARL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl): in a game with non-transitive strategies, "beats the previous version of me" does not imply "beats everyone."

WeKick also kept a **local Elo leaderboard** of their own agents, and report that it correlated with the public one. With about 8 ladder games per submission per day, the public ladder is a slow, noisy evaluator; a trustworthy local one turns days of waiting into hours.

### 4.4 What is missing

**WeKick's training compute is not stated in the writeup, and it is permanently unpublished.** We know SaltyFish's budget and TamakEri's, below, but not the winner's. WeKick's code was not linked either. The best public trace of the agent is indirect: WeKick shared a dataset of 81 replay games, and the later TiKick paper (a secondary source) built a multi-agent offline-RL dataset by rolling out WeKick's agent.

## 5. Runners-up and the best contrasting approach

### SaltyFish (2nd): a curriculum, and a mask that cost them

SaltyFish ran distributed **IMPALA** (an off-policy [actor-critic](/blog/machine-learning/reinforcement-learning/actor-critic-a2c-a3c) with importance-weight corrections) in NetEase's in-house RLEase library, with an MLP over a multi-head vector input. Their training was a two-stage curriculum. First they played against the **built-in bot**, starting at difficulty 0.05 and then 1.0, with "checkpoint rewards" that pay for advancing the ball toward goal. That taught offence. Then they switched to **self-play**, which taught defence and passing, because the built-in bot never punished a weak back line. They also behaviour-cloned WeKick and added the clone to their opponent pool, the same "use the leader's replays" move WeKick made with kangaroo.

Two engineering details carry the lessons. The first is **network surgery**: adding new input features mid-training without restarting, in the style of OpenAI Five, so a weeks-long run is not thrown away when you think of a better feature.

The second is their **legal-action masks**. Per possession state, they masked actions that made no sense in that state. Masks sped up learning a lot. But they also forbade a tactic WeKick's agent used heavily: **one-touch passing**, where a player passes the instant the ball arrives. In the last week SaltyFish trained a mask-free model, and it became their best submission: **1597.5 versus 1597.0**. Half a rating point is within noise, so the honest reading is not "masks cost 0.5 points" but "removing the mask let the agent discover a tactic, and it did no worse."

Their compute is public: **1,000 CPU cores per experiment, up to 2,500 in the final two weeks, and no GPUs**, because an MLP on vectors does not need one.

### Raw Beast (3rd): clone first, then RL on a leash

Raw Beast is the contrasting approach: not pure self-play, but [imitation](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) followed by RL, the recipe AlphaStar used.

![Raw Beast's recipe as a schematic: clone the top bots, then improve the clone with RL inside a KL leash that is re-anchored each round](/imgs/blogs/kaggle-google-research-football-solutions-6.webp)

Step one: **supervised cloning of the top submissions' replays**. The clone alone was already about 20th on the leaderboard. Step two: actor-critic RL with a custom PyTorch IMPALA (using torchbeast for the policy loss), **initialised from the clone**, with a **KL penalty that keeps the policy close to the clone**. The anchor is re-set to the current policy each round, so the leash moves with the agent: each round it can wander only so far, but over many rounds it can travel a long way. The same idea, from the other direction, is the trust region in [TRPO](/blog/machine-learning/reinforcement-learning/trust-region-policy-optimization-trpo): they also enforced a trust-region KL per pass over an 800k-transition replay buffer.

Raw Beast report that **clone strength predicted post-RL strength**: a better starting clone led to a better final agent. They also found practical tricks: separate actor and critic networks, a critic learning rate twice the actor's, and the actor frozen until the critic was decent, so early policy updates are not driven by a value estimate that is still noise. Their whole setup ran in single-machine Docker experiments, and the actors' data rate, not the learner, was the bottleneck.

### TamakEri (5th) and liveinparis (6th)

TamakEri (kyazuki and YuriCat) joined about **three weeks before the deadline**. They used **HandyRL**, an off-policy distributed policy gradient with TD(λ) and clipped importance sampling, with two heads: an outcome value and a discounted-goals return. Early supervised learning on top replays was decayed to zero. The network combined multi-head self-attention, a CNN, a GRU and an MLP. Opponents were self-play plus rule-based bots and the built-in AI, against which they reached about a 90% win rate on the hard setting. Their compute was **about 4,000 CPUs and about 20 T4 GPUs in the last three days, about 700k games in total**. Code: [YuriCat/TamakEriFever](https://github.com/YuriCat/TamakEriFever). The same two people and the same library won Hungry Geese the next year, which is covered later in the series.

liveinparis trained **from scratch with no demonstrations at all**. Their opponent rule is simple enough to show in full: save a checkpoint about every hour, then pick 50% of opponents from the latest 10 checkpoints and 50% uniformly from the rest. Recent opponents keep the agent honest against its current strength; old ones stop it forgetting how to beat styles it has moved past. Illustrative toy version (not their code; their repo is [seungeunrho/football-paris](https://github.com/seungeunrho/football-paris)):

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

After 120 hours, each recent checkpoint gets about ten times the games of each old one (roughly 50,000 / 10 versus 50,000 / 110), but no old checkpoint is ever dropped. Compare WeKick's league: liveinparis gets diversity from *time*, WeKick engineered it from *style*.

### Compute, where it is known

| Team | Rank | Compute stated in writeup |
| --- | --- | --- |
| WeKick | 1 | **Not published** |
| SaltyFish | 2 | 1,000 CPU cores per experiment, up to 2,500 in the last two weeks, no GPUs |
| Raw Beast | 3 | Single-machine Docker experiments; actor data rate was the bottleneck |
| TamakEri | 5 | About 4,000 CPUs and 20 T4 GPUs in the last 3 days, about 700k games |

## 6. What did not work

Every item below is reported in a writeup, not inferred.

- **Rules.** Raw Beast tried a rule-based agent first and abandoned it: "not going to scale." This from a team with a history of winning simulation competitions with rules.
- **Hand-crafted, per-mode rewards (Raw Beast).** They designed different rewards for different game situations and RL did not take off. **Simplifying the reward to just goals scored and conceded is what made RL start working.** This is the opposite of WeKick's dense shaping. One plausible reconciliation (ours, not theirs): Raw Beast started from a strong clone that already scored goals, so sparse reward was not sparse for them. WeKick's self-play needed the shaping to get off the ground.
- **Training only against the built-in bot (SaltyFish).** It taught offence but not defence or passing, which is why they moved to self-play.

## 7. Lessons that transfer

**1. Check whether the game removes credit assignment before you choose RL.** Raw Beast, from a team with rule-based wins behind it, called football "the first competition that really required" RL. The structural reason is one controlled player per step: the same RL methods that failed on Halite's fleet of ships worked on one footballer. (Raw Beast writeup; Halite writeup.)

**2. Diversity of opponents beats depth of self-play.** WeKick's league of distinct styles plus a final beat-the-league model was worth about +100 Elo internally, and the winning margin was 188.3 points. (WeKick writeup.)

**3. In self-play, shaped rewards must be zero-sum.** Otherwise two copies of your agent can farm the shaping together, as the toy shows. (WeKick writeup.)

**4. Clone first, then RL on a re-anchored KL leash, and invest in the clone.** Clone quality predicted final quality for Raw Beast, and a cloned agent alone was already near 20th. (Raw Beast writeup.)

**5. Action masks are a double-edged sword.** They speed up early learning and can forbid the best emergent tactic. Plan to train a mask-free model before the end. (SaltyFish writeup.)

**6. Scale the simulator, not the model.** Vectors over images, thousands of CPU actors; Raw Beast named actor data rate as their bottleneck. (WeKick, SaltyFish, Raw Beast writeups.)

### If you enter a competition like this

- Count the units you control per step. One or a few: RL is a serious candidate. Dozens: expect rules or search to compete until someone solves the encoding.
- Download the top teams' replays on day one. They are an imitation dataset (s_toppo got 7th with GBDT alone), a GAIL target, and a sparring partner.
- Build a local rating ladder of your own agents and check it correlates with the public ladder before trusting it.
- Start from a clone if you can; start from shaped, zero-sum rewards if you cannot.
- Keep an opponent pool with both recent and old checkpoints, then add deliberately different styles.
- Remember that the rating ignores margin. Do not shape for big wins; shape for reliable ones.

For the broader history of RL in games this competition sits inside, see [RL for game playing, from Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago), and for the emergent tactics that appear when agents train against each other, [emergent behaviour and multi-agent games](/blog/machine-learning/reinforcement-learning/emergent-behaviour-and-multi-agent-games). Next in this era, *Rock Paper Scissors* and *Santa 2020 Candy Cane* show the light swinging back left.

## References

**Competition**

- [Google Research Football with Manchester City F.C.](https://www.kaggle.com/competitions/google-football) (Overview, Rules, Evaluation, Prizes, Timeline pages and final leaderboard)
- [Organisers' recap](https://www.kaggle.com/competitions/google-football/discussion/204645)

**Writeups by rank**

- 1st, WeKick: [writeup](https://www.kaggle.com/competitions/google-football/discussion/202232); [replay dataset, 81 games](https://www.kaggle.com/competitions/google-football/discussion/203384)
- 2nd, SaltyFish: [writeup](https://www.kaggle.com/competitions/google-football/writeups/saltyfish-saltyfish-current-2nd-place-solution) ([original thread](https://www.kaggle.com/competitions/google-football/discussion/202977))
- 3rd, Raw Beast: [writeup](https://www.kaggle.com/competitions/google-football/discussion/200709)
- 4th, zsp1197 zsp: no writeup
- 5th, TamakEri: [writeup](https://www.kaggle.com/competitions/google-football/writeups/tamakeri-tamakeri-5th-place-solution) ([original thread](https://www.kaggle.com/competitions/google-football/discussion/203412))
- 6th, liveinparis: [writeup](https://www.kaggle.com/competitions/google-football/discussion/201376)
- 7th, s_toppo: [writeup](https://www.kaggle.com/competitions/google-football/discussion/200912)

**Code**

- 5th, TamakEri: [YuriCat/TamakEriFever](https://github.com/YuriCat/TamakEriFever)
- 6th, liveinparis: [seungeunrho/football-paris](https://github.com/seungeunrho/football-paris)

**Papers and other sources**

- Ye et al. 2019, [distributed framework cited by WeKick](https://arxiv.org/abs/1912.09729)
- Ye et al. 2020, [multi-head value cited by WeKick](https://arxiv.org/abs/2011.12692)
- [TiKick](https://arxiv.org/abs/2110.04507), secondary source, offline RL from WeKick rollouts
