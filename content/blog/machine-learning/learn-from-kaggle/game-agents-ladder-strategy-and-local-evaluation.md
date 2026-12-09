---
title: "Reading the ladder: local evaluation and submission strategy in Kaggle game-agent competitions"
date: "2026-12-09"
publishDate: "2026-12-09"
description: "A cross-competition synthesis of how winning Kaggle simulation teams dealt with the ladder itself: how noisy the rating is, how many games a decision needs, local arenas and paired seeds, submission timing under the latest-two rule, opponent modelling in Rock Paper Scissors and 20 Questions, hiding strength from imitators, and what changes after the deadline."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "evaluation", "trueskill", "sprt", "opponent-modelling", "multi-agent"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 22
---

> **TL;DR.** A Kaggle simulation ladder gives you a noisy rating from a few games a day, not a test score. In 8 of the 12 rated competitions in this series where both numbers exist, 1st beat 2nd by less than the 90 points two *identical* Football agents drifted apart in a week. The winners treated the ladder as an instrument with known error: they decided offline, in local arenas of diverse opponents scored on wins, with hundreds to tens of thousands of games per decision and paired seeds where maps are lopsided. They planned their submission slots, because under the "latest 2 submissions" rule every upload evicts a rated agent. They modelled the field rather than the game. Once replays trained other people's agents, they hid their strength. And the final ranking is a second tournament after the deadline.

![Horizontal bars of 1st-minus-2nd rating margins in 12 Kaggle simulation competitions, from 1.3 points in Hungry Geese to 405.6 in Lux AI Season 3, with a dashed line at 90 points where two identical Football agents drifted apart](/imgs/blogs/game-agents-ladder-strategy-and-local-evaluation-1.webp)

Eight bars end left of the dashed line: those titles were decided by less than the drift between two copies of one agent. Only Lux AI Season 3, Football, Lux AI Season 1 and the PTCG Simulation ladder finished clearly outside the noise. Each competition's rating scale is its own, so compare bars against the line, not each other. The ladder mechanics are in [how Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work); this post is about what the winners *did* about them.

## 1. The ladder is an instrument with error bars

Every submission gets a Gaussian rating $N(\mu, \sigma^2)$ starting at $\mu_0 = 600$, is paired with similarly rated agents (about 8 episodes a day per submission in the 2020 to 2021 era), and moves on wins, losses and draws only; the margin never counts. Three properties make it a poor judge of one change. **Few games:** after two weeks a new agent has about 100, and section 3 shows 100 games cannot separate 50% from 55%. **Non-transitive opponents:** Halite's 2nd place, a pure rules bot, had its best five agents win about 40% of games against the winner's best five because its dense shipyards blunted his harassment ([writeup](https://www.kaggle.com/competitions/halite/writeups/raine-force-raine-force-writeup-2nd-place-solution)). **Path dependence:** early luck sends a submission to a different neighbourhood of opponents, and $\sigma$ shrinks before $\mu$ settles.

In 8 of the 16 competitions a top team named the noise. Tom Van de Wiele "submitted 22 agents of which 16 would have taken the first place" in Halite ([writeup](https://www.kaggle.com/competitions/halite/discussion/183543)). Raw Beast's two identical Football agents, submitted a day apart, ended a week later "almost 90 points apart" ([writeup](https://www.kaggle.com/competitions/google-football/discussion/200709)). The RPS winner wrote "LB is noisy"; nagiss in Santa 2020, "Luck is also an important factor". Hungry Geese was settled by 1.3 points with the top two "swapping places throughout the final weeks" ([Hungry Geese post](/blog/machine-learning/learn-from-kaggle/kaggle-hungry-geese-solutions)). Kore's lead "flipped daily" ([writeup](https://www.kaggle.com/competitions/kore-2022/writeups/harm-buisman-1st-place-solution)). Both top chess teams blamed luck. palsystem in PTCG measured a rank correlation of only 0.30 between local and public results over about 14,500 games ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788449799640)).

The reading is not "the ladder is random". It is: **the ladder measures with an error of tens of points, so decisions belong somewhere with a smaller error.**

## 2. The evidence: competition by team

Each row is a ladder practice a team reports in its own writeup, with the effect it reports. "Sim" marks the PTCG Simulation ladder.

| Competition | Team (rank) | What they did about the ladder | Effect reported |
|---|---|---|---|
| ConnectX | Taaha Khan (1 to 2, 2020) | Keep more perfect agents in play | First place goes to whoever holds more copies |
| Halite IV | Tom Van de Wiele (1st) | Many strong submissions | 16 of 22 would have won |
| Football | WeKick (1st) | Local Elo league; one style cloned from a rival with GAIL | Local ranking tracked the public one |
| Football | Raw Beast (3rd) | Internal ladder of rule, public, cloned and RL agents | Identical agents drifted 90 points |
| RPS | Where is my bag (1st) | About 3,000 local games a day; resubmit bad starters | Decisions moved off the ladder |
| RPS | Georg Streich (2nd) | Randomised selection, an "evil twin" per bot | Selector leaks no pattern |
| Santa 2020 | nagiss (1st) | About 1,000 games per comparison, on wins; maximum submissions | Won by 1.7 points |
| Santa 2020 | kibuna (2nd) | Lower-noise metric; quantile model partly as deception | 1.7 points behind |
| Santa 2020 | Dmitriy Guller (4th) | LSTM of the opponent's beliefs; deception | 4th |
| Hungry Geese | THE GOOSE IS LOOSE (9th) | Detector for the public HandyRL bot | 9th |
| Lux AI S1 | vitoque (9th) | Backtest every combination, release the top 5 daily | Backtest predicted ladder score |
| Kore 2022 | Harm Buisman (1st) | Head-to-head tests of each version | 26 updates to beat his own V92 |
| Kore 2022 | basilisk1337 (2nd) | Baseline exploit shipped only at the end | About +150; 1755 without it |
| Lux AI S2 | ry_andy_ (1st) | "Ice conflicts" held to the last day | "The only thing that kept me competitive" |
| 20 Questions | c-number (1st) | Handshake priced by partners met; two agents differing in the prior | Second agent at a 4th-place level |
| 20 Questions | agent alpha (3rd) | Published the protocol; active and shy submissions | Active agent pulled ahead |
| Chess | linrock (1st) | Matches against the 2nd and 3rd engines; SPRT | "Luck favored me" |
| Chess | Approvers (2nd) | About 20M games of SPRT and SPSA | "Pure luck" |
| Lux AI S3 | Flat Neurons (1st) | Strong model in 15% of games, then noisy logits | 405.6 points clear |
| PTCG | Luca (1st) | Archetype arena, 500+ games per opponent, final-day slot swap | 1398.2 and 1291.1 |
| PTCG | palsystem (Sim 2nd) | Compared local and public results | Rank correlation 0.30 |
| PTCG | Unown Gradiant (Sim 3rd) | Deck round robins against forecast ladder mixes | Picked Hydrapple and Crustle |
| Orbit Wars | Hober Malloc (2nd) | Local rated arena with OpenSkill | 2nd |
| Orbit Wars | 7th place team | ~200 changes, each judged by a ~512-game round robin | Rejected a league (17.6%) |
| Kaggriculture | M & M & P & Q (1st) | Two finals in the two slots; withheld candidates | Final B won the title |
| Kaggriculture | DSM (3rd) | 1,792 paired games per comparison | Rules measured 74.2% to 87.8% |
| Kaggriculture | 12th place team | Checked a local win against the live top 5 | 111 to 17 locally, 1 to 37 live |
| Maze Crawler | Genematon (3rd) | 80 paired games | "Sat inside the noise" |

Counting competitions, not rows: **all 16 have a writeup with a ladder practice**, and **11 of 16** describe an off-ladder evaluation setup (RPS, Santa, Football, Hungry Geese, Lux S1, Kore, Chess, PTCG, Orbit Wars, Kaggriculture, Maze Crawler). Hiding strength appears in four (Kore, Lux S2, Lux S3, Kaggriculture), always by a top-two team.

## 3. How many games a decision needs

Every local arena answers one question: *is candidate B better than incumbent A?* With win/loss outcomes near 50%, the 95% error bar on a win rate after $n$ games is

$$
\pm 1.96 \sqrt{\frac{0.25}{n}}.
$$

![A curve of the 95% error bar on a win rate against number of games on a log axis, with markers for Maze Crawler's 80 games at plus or minus 11 points, Lux S3's 150 games a day at 8, PTCG's 500 at 4.4, Orbit Wars' 512 at 4.3, Santa's 1,000 at 3.1, Kaggriculture's 1,792 at 2.3, RPS's 3,000 at 1.8 and Chess's 40,000 at 0.5](/imgs/blogs/game-agents-ladder-strategy-and-local-evaluation-2.webp)

Every marker is a real budget from a writeup. [Genematon's](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-3rd-place-solution-writeup) 80 paired games give ±11 points, so the team was right that its comparisons "sat inside the noise". Luca's PTCG rule, "at least 500 games per opponent are needed", lands at ±4.4; linrock's 40,000-game match against Approvers at ±0.5. Halving the error costs four times the games.

Chess developers spend games more cleverly with a **sequential probability ratio test (SPRT)**: play one game at a time, keep a running log-likelihood ratio between "B wins 50%" and "B wins ${50\% + \delta}$", and stop when it crosses either boundary. The toy compares SPRT with a fixed sample at the same error rates.

```python
# games_needed.py: illustrative toy. How many games does "is the new agent better?" need?
# Fixed-N test vs a sequential probability ratio test (SPRT), win/loss only.
import math, random

Z_A = Z_B = 1.645            # 5% false "better", 5% missed "better": same as the SPRT below

def fixed_n(edge):
    p = 0.5 + edge
    return math.ceil(((Z_A * 0.5 + Z_B * math.sqrt(p * (1 - p))) / edge) ** 2)

def sprt(p_true, edge, alpha=0.05, beta=0.05, rng=None, cap=200_000):
    p0, p1 = 0.5, 0.5 + edge
    upper, lower = math.log((1 - beta) / alpha), math.log(beta / (1 - alpha))
    win_step, loss_step = math.log(p1 / p0), math.log((1 - p1) / (1 - p0))
    llr, n = 0.0, 0
    while lower < llr < upper and n < cap:
        llr += win_step if rng.random() < p_true else loss_step
        n += 1
    return n, llr >= upper

rng = random.Random(7)
print(" edge  fixed-N   SPRT avg games (true=better)  SPRT avg games (true=equal)  wrong calls")
for edge in (0.02, 0.05, 0.10):
    better = [sprt(0.5 + edge, edge, rng=rng) for _ in range(400)]
    equal = [sprt(0.5, edge, rng=rng) for _ in range(400)]
    wrong = sum(not ok for _, ok in better) + sum(ok for _, ok in equal)
    print(f"{edge:5.0%} {fixed_n(edge):8,d} {sum(n for n, _ in better) / 400:14,.0f} "
          f"{sum(n for n, _ in equal) / 400:28,.0f} {wrong / 800:12.1%}")
```

```console
$ python3 -I games_needed.py
 edge  fixed-N   SPRT avg games (true=better)  SPRT avg games (true=equal)  wrong calls
   2%    6,760          3,318                        3,132         5.2%
   5%    1,077            564                          570         3.8%
  10%      266            137                          133         3.9%
```

Three readings. **A 5-point edge needs about a thousand games** at fixed size, about 560 with SPRT: four months of an 8-games-a-day ladder, so nobody serious let the ladder decide. **SPRT halves the bill**, which is why the chess podium ran it at scale: linrock on a private fishtest, [Approvers](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/approvers-approvers-submission-2nd) through about 20M OpenBench games, "Fix the bugs?" through about 38M ([chess post](/blog/machine-learning/learn-from-kaggle/kaggle-efficient-chess-ai-solutions)). **Small edges are invisible**: the chess post computes that a 4 Elo gap needs about 11,000 games, while the live ladder spread its games across 1,120 teams.

The metric matters as much as the count. Because only wins move the rating, nagiss judged each Santa agent over about 1,000 games against his strongest and called it better only if it *won* more than half, avoiding mean reward because "there might be agents who sometimes fail very badly but have a good win rate". kibuna [compared agents](https://www.kaggle.com/competitions/santa-2020/discussion/221030) on a lower-variance quantity (the cumulative difference in chosen threshold), far more stable over a few hundred games. Kaggriculture's 7th place [dropped two changes](https://www.kaggle.com/competitions/kaggriculture/writeups/7th-place-my-solution-only-behavior-cloning-t) worth about 1,000 coins each because "game-to-game noise is around" four times that. A good local metric moves with ladder wins and is less noisy than they are; the same trade-off in product experiments is in [A/B testing for recommenders](/blog/machine-learning/recommendation-systems/ab-testing-recommenders).

## 4. Building a local arena

A local arena is a fixed battery of opponents, a scheduler, and a scoring rule that mimics the ladder. Its value is almost entirely in the battery. The best ones in the writeups hold four kinds of opponent:

- **Public agents**, a large share of the real field. The RPS winner's battery held the decision-tree and random-forest public bots and "Geometry"; in Hungry Geese about 25% of submissions were the public HandyRL bot.
- **Your own previous best**, as a regression check, never as the only opponent.
- **Clones of the leaders.** WeKick's Football league included a counter-attack style copied with GAIL from kangaroo (11th); PTCG teams scraped thousands of decks from public episodes (3,593 for Luca) and played them with their own policy.
- **The bots that beat you.** The RPS winner added "two episodes' logs that beat me in the past".

WeKick kept a local Elo ladder because a new upload took two to three days to find its public rank; it was "not fully transitive, yet its ranking tracked the public one closely" ([writeup](https://www.kaggle.com/competitions/google-football/discussion/202232)). Hober Malloc ran a rated arena with OpenSkill in Orbit Wars ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars)). Luca's PTCG arena kept one champion per deck archetype; a challenger played 256 games against each ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000)). Orbit Wars' 7th place made the arena a research method: nearly 200 changes, each trained 100M steps and played against the baseline in a roughly 512-game round robin ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/7th-place-solution-how-structured-experiments-sa)). Their rejects show the arena earning its keep: "sensible-looking" network fixes won 39.1%, reward shaping 34.6%, an 8-model league 17.6%.

The battery must be diverse because strength is non-transitive, as the [hub post's rush/eco/turtle toy](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work) shows and [Nash equilibria and game theory for MARL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl) explains. The sharpest real case is Kaggriculture's 12th place: unanchored PPO beat its own BC parent 111 to 17, then went **1 to 37 against the live top 5** ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/12th-place-bc-with-ppo)). An 87% local win rate predicted nothing.

### 4.1 Paired seeds: cancel the map before you count

When a map or the shop rolls favour one seat, much of the game-to-game variance is map luck. The fix is to play each seed twice with seats swapped. DSM (3rd) and [Farmcore](https://www.kaggle.com/competitions/kaggriculture/writeups/farmcore-a-one-pass-transformer-trained-on-what-t) (4th) in Kaggriculture evaluated this way; DSM measured its post-processing rules over 1,792 paired games, 74.2% to 87.8% with the network unchanged ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-3rd-place-dsm-solution)). The 5th place modified the engine so shop rolls depend only on the seed ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/its-sft-all-the-way-down)).

![Two rows of map tiles: ten random-seed games with results scattered, and five maps each played twice with seats swapped, where split pairs mean the map decided and double wins mean skill decided; side bars show standard deviation 0.0251 for random seeds and 0.0193 for paired seeds](/imgs/blogs/game-agents-ladder-strategy-and-local-evaluation-3.webp)

In the bottom row a split pair says the map decided; only agreeing pairs carry information about skill. The toy measures what pairing buys on a 400-game budget.

```python
# paired.py: illustrative toy. Same 400-game budget, random seeds vs paired seeds.
# Each map seed favours one seat; A is truly a little better than B.
import math, random, statistics

EDGE = 0.25                         # A's true skill edge, in logits (about 56% on a fair map)
SEAT_SPREAD = 2.0                   # how much a seed favours one seat, in logits

def p_a_wins(seat_bias, a_in_seat0):
    x = EDGE + (seat_bias if a_in_seat0 else -seat_bias)
    return 1 / (1 + math.exp(-x))

def estimate(rng, games=400, paired=False):
    wins = 0
    for g in range(games // 2 if paired else games):
        bias = rng.gauss(0, SEAT_SPREAD)
        seats = (True, False) if paired else (rng.random() < 0.5,)
        for a_in_seat0 in seats:
            wins += rng.random() < p_a_wins(bias, a_in_seat0)
    return wins / games

rng = random.Random(3)
for name, paired in (("random seeds", False), ("paired seeds", True)):
    runs = [estimate(rng, paired=paired) for _ in range(2000)]
    sd = statistics.pstdev(runs)
    says_better = sum(r > 0.5 for r in runs) / len(runs)
    print(f"{name}: mean {statistics.mean(runs):.3f}  sd {sd:.4f}  "
          f"runs that rank A above B {says_better:.0%}")
```

```console
$ python3 -I paired.py
random seeds: mean 0.538  sd 0.0251  runs that rank A above B 93%
paired seeds: mean 0.538  sd 0.0193  runs that rank A above B 97%
```

Same mean, smaller spread. The variance ratio is ${(0.0193/0.0251)^2 \approx 0.59}$, so 400 paired games are worth about 680 random ones, and wrong orderings fall from 7% to 3%. The gain grows with how lopsided the maps are: little in a symmetric game, a lot in Kaggriculture, Lux or Orbit Wars.

## 5. Submission timing and the two-slot rule

Kaggle changed the submission rules between eras, and the right strategy flipped with them.

**2020 to 2021: your best submission counts.** With 5 uploads a day, every extra copy of a strong agent is another draw from the noise, and only the luckiest draw matters. nagiss: "I submitted the maximum number of agents to make the most of the luck factor" ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/218453)). Tom Van de Wiele's 16 of 22 is the same effect from the other side. The RPS winner resubmitted agents that started by "losing 2 games" unchanged, a fresh roll. vitoque released his five most promising backtested combinations every day in Lux S1 ([writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/524509)). In ConnectX, where perfect agents all draw, Taaha Khan concluded that whoever keeps more perfect submissions in play is likelier to hold first place ([thread](https://www.kaggle.com/competitions/connectx/discussion/188305)).

**2024 onward: only the latest two count.** 20 Questions allowed two active submissions; Orbit Wars, PTCG, Kaggriculture and Maze Crawler counted each team's latest two. The lottery is over: every upload now **evicts** a rated agent and enters with a wide $\sigma$.

![Two lanes, Slot 1 and Slot 2, from 14 days before the deadline to 15 days after: v1 is replaced by v3 at day minus 6 and v2 by v4 at day minus 1, each bar with an uncertainty band that starts wide and narrows; the post-deadline region is shaded as final games with no new submissions](/imgs/blogs/game-agents-ladder-strategy-and-local-evaluation-4.webp)

Follow the bands: v3 has had six days to settle at the deadline, v4 enters the final games still wide. The two slots are a **portfolio**, and the writeups fill it three ways:

- **Cover a matchup.** Kaggriculture's winners entered Final A (rules applied at inference) and Final B (rules trained into PPO as masks). Final A lost to one of the runner-up's agents; Final B beat both. Their reading: "we likely would have finished 2nd if we had submitted only Final A" ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe)).
- **React to the final metagame.** Luca planned one Dragapult and one Hydrapple specialist; on the final day the second slot became another Dragapult because "Alakazam appeared among top teams". They finished at 1398.2 and 1291.1.
- **A/B test on the ladder.** c-number's two 20 Questions agents differed only in the keyword prior; the second ranked at a 4th-place level ([writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/c-number-1st-place-solution)). loh-maa ran one "actively alpha" agent and one "shy Omega"; the active one lagged, then "fared much better once it met other alphas and half-alphas" ([writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/agent-alpha-3rd-place-solution)).

The failure mode is the late swap. Oxford Kaggle Club switched to the alpha protocol "one day before the deadline" and submitted "with only 20 minutes to spare" ([writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/oxford-kaggle-club-4th-place-solution)). It worked (4th), but that agent had the fewest rated games and the widest $\sigma$ entering the final games. The [Maze Crawler post](/blog/machine-learning/learn-from-kaggle/kaggle-maze-crawler-solutions) distils the defence: keep a known-good submission ready, since only the latest two count.

## 6. Opponent modelling: the field is the opponent

A ladder pits you against the agents that are actually there, not the game's optimal player. Two competitions made that the whole contest.

### 6.1 Rock Paper Scissors: a bandit over predictors

Uniform random play is the Nash equilibrium of RPS and cannot lose in expectation, but it cannot win either: an episode counts as a win only if the 1,000-round score difference exceeds 20. Every point comes from exploiting non-random opponents. The winner pooled predictors (public Kaggle bots, a decade of rpscontest.com bots, and 1-step and 2-step "beater" versions of each) and chose among them by **Beta, later Dirichlet, sampling** over their records, which "dominated over all of my previous agents" ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/where-is-my-bag-1st-place-solution-where-is-my-bag)). That is [Thompson sampling](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension) with predictors as arms. The toy runs four predictors against an opponent that beats our last move for 500 rounds, then cycles, with 20% noise.

```python
# rps_bandit.py: illustrative toy, not any team's code.
# Thompson sampling over a pool of predictors, against an opponent that changes style.
import random

BEAT = {"R": "P", "P": "S", "S": "R"}           # BEAT[x] = the move that beats x
MOVES = "RPS"

def opponent(t, my_last, its_last, rng):
    if rng.random() < 0.2:                       # 20% noise
        return rng.choice(MOVES)
    if t < 500:
        return BEAT[my_last]                     # style 1: beat my last move
    return BEAT[its_last]                        # style 2: beat its own last move (cycle)

PREDICTORS = {                                   # each guesses the opponent's next move
    "repeats":     lambda mine, its: its,
    "beats-me":    lambda mine, its: BEAT[mine],
    "cycles":      lambda mine, its: BEAT[its],
    "beats-beats": lambda mine, its: BEAT[BEAT[mine]],
}

rng = random.Random(11)
record = {k: [1, 1] for k in PREDICTORS}         # Beta(wins + 1, losses + 1)
mine, its, score, picks = "R", "R", 0, []
for t in range(1000):
    guesses = {k: f(mine, its) for k, f in PREDICTORS.items()}
    draw = {k: rng.betavariate(*record[k]) for k in PREDICTORS}
    chosen = max(draw, key=draw.get)
    my_move = BEAT[guesses[chosen]]
    opp_move = opponent(t, mine, its, rng)
    score += (my_move == BEAT[opp_move]) - (opp_move == BEAT[my_move])
    for k, g in guesses.items():                 # every predictor is scored every round
        record[k][0 if g == opp_move else 1] += 1
        record[k] = [1 + 0.98 * (record[k][0] - 1), 1 + 0.98 * (record[k][1] - 1)]  # decay
    mine, its = my_move, opp_move
    picks.append(chosen)

print("rounds      " + "  ".join(f"{k:>11}" for k in PREDICTORS))
for start in range(0, 1000, 100):
    window = picks[start:start + 100]
    print(f"{start:4d}-{start + 99:<4d}  " + "  ".join(f"{window.count(k):>11d}" for k in PREDICTORS))
print(f"final score after 1,000 rounds: {score:+d} (a draw needs |score| under 20)")
```

```console
$ python3 -I rps_bandit.py
rounds          repeats     beats-me       cycles  beats-beats
   0-99              1           92            7            0
 100-199             0          100            0            0
 200-299             0          100            0            0
 300-399             0          100            0            0
 400-499             0          100            0            0
 500-599             0           43           57            0
 600-699             0            0          100            0
 700-799             0            0          100            0
 800-899             0            0          100            0
 900-999             0            0          100            0
final score after 1,000 rounds: +789 (a draw needs |score| under 20)
```

![Stacked bars of how often each of four predictors was picked per 100-round window: beats-me dominates rounds 0 to 499, the window 500 to 599 splits 43 to 57, and cycles takes every pick from round 600 on](/imgs/blogs/game-agents-ladder-strategy-and-local-evaluation-5.webp)

Look at the 500 to 599 bar: decayed records hand control to the predictor that reads the new style within one window, because every predictor is scored every round, played or not. The weakness shows too: a bandit locked on one predictor is itself predictable. The winner's answer was "a good agent cannot easily beat itself", so beaters of his own agent sat in the pool. Georg Streich (2nd) drew agent scores from a distribution so the selection leaks no pattern, and gave every bot an "evil twin" that predicts what the opponent would play in our shoes ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/georg-streich-2nd-place-solution)). Details: [Rock Paper Scissors post](/blog/machine-learning/learn-from-kaggle/kaggle-rock-paper-scissors-solutions).

### 6.2 Twenty Questions: model the partner's protocol

LLM 20 Questions was cooperative: a questioner and an answerer from different teams won or lost together, paired by rating. loh-maa published an alphabetical-bisection protocol, "agent alpha", which "finally dominated the top 20"; he judged open publication the best defence against covert collusion. c-number won by treating the protocol as part of the opponent model.

![Round 1 asks Is it Agent Alpha?; partners that say yes get four stacked bars of 116,937 nouns, each halved at half the probability mass rather than the midpoint; partners that say no get entropy-minimising questions from a precomputed keyword by question table](/imgs/blogs/game-agents-ladder-strategy-and-local-evaluation-6.webp)

A protocol answerer says yes to "Is it Agent Alpha?" and gets nineteen rounds of bisection, cut at half the *probability* mass of 116,937 weighted nouns (uniform bisection needs at most 17, since ${2^{17} = 131{,}072}$). A plain LLM says no and gets entropy-minimising questions from a precomputed table of about 35k keywords by 13k questions. The handshake costs a round, and c-number kept it because of who he would meet: a low-rated agent meets mostly non-alpha answerers, and "losing when at the top of the leaderboard but paired with a low-scoring agent results in a substantial point loss". The opening move was priced by the partner mix at each rating: opponent modelling of the field, not the game ([20 Questions post](/blog/machine-learning/learn-from-kaggle/kaggle-llm-20-questions-solutions)).

### 6.3 The same move elsewhere

- **Santa 2020.** nagiss's strongest features counted the *opponent's* repeat pulls; Dmitriy Guller (4th) trained an LSTM on the opponent's posterior and added "deception tactics" ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216536)).
- **Hungry Geese.** About a quarter of the field ran the public HandyRL bot; 9th place built a detector to exploit it ([writeup](https://www.kaggle.com/competitions/hungry-geese/discussion/255931)).
- **Kore 2022.** Places 1 to 4 started from one baseline containing `if incoming_hostile_fleets: continue`. basilisk1337 kept a tiny fleet always inbound so opponents never expanded: about +150 points, against 1755 without it ([writeup](https://www.kaggle.com/competitions/kore-2022/writeups/basilisk1337-2nd-place-solution-rule-based)). Reading shared code adversarially is opponent modelling with a diff tool.
- **PTCG.** Deck choice was a field model: Unown Gradiant simulated deck round robins against plausible ladder mixes ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/team-unown-gradiant-solution-all-decks-on-hand)).

## 7. Anti-imitation: when your replays train your rivals

Every ladder game is a public replay, and the [imitation post](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays) showed how cheaply a strong clone can be trained from them. By Lux AI Season 3, [aDg4b](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/adg4b-imitation-learning-3rd-place-solution) took 3rd by cloning the top two, and five of the top ten were imitation learners.

![Left: grouped bars of action probabilities for sap, move and hold under a strong model, a weak model, and the 85/15 blend a clone trains on; right: a ledger of about 150 strong-model games a day giving plus or minus 8 points in one day and plus or minus 3 over seven days](/imgs/blogs/game-agents-ladder-strategy-and-local-evaluation-7.webp)

Flat Neurons' submission carried two models: the proven one played 85% of games, the candidate 15%, with a log line recording which ([writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/flat-neurons-1st-place-approach-by-flat-neurons)). A cloner trains on the blend in the left panel (illustrative numbers: the clone learns "move" at 0.455 where the strong model moves 0.20 of the time). The right panel is why the owner loses little: top agents played "roughly 1,000 matches per day", so about 150 strong games a day, ±8 points per day and ±3 over a week. When two large models no longer fit, they injected noise into the logits instead. They finished 405.6 points clear.

Older forms of hiding:

- **Hold a trick to the end.** ry_andy_ found "ice conflicts" in Lux AI Season 2, won a monthly Sprint and "temporarily broke Kaggle's matchmaking algorithm", then switched them off and saved them "for a rainy day (i.e. the last day)" ([writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/ry-andy-1st-place-solution)). basilisk1337's Kore exploit was also shipped only at the end.
- **Withhold candidates.** Kaggriculture's winners saw look-alike clones beat a candidate within a day or two of releasing it.
- **Blur the policy.** kibuna chose quantile regression partly because it made his agent harder to read; [mike h](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/mike-h-5th-place-solution) played randomly on half the turns in RPS.

Hiding has costs. A decoy plays below your strength most of the time: fine 400 points clear, dangerous in a 1.3-point race. A held-back trick is untested against the final field: ry_andy_'s gambit "did not work at all" against flg's RL agent, and "this weak matchup really hurt my final score". And loh-maa's publication shows the opposite bet can win in a cooperative game: 3rd place.

## 8. Shake-ups: the second tournament after the deadline

After the deadline the pool freezes and games continue; the final ranking is whatever the ratings say when they stop.

![Horizontal bars of post-deadline final-game days for 11 competitions, from 7 days in Halite IV and Rock Paper Scissors to 23 in Efficient Chess, with event markers: chess leaderboard reset at the deadline and an environment change a week later, Orbit Wars matchmaking shifting from 2-player to 4-player, and Kaggriculture's final Bradley-Terry fit](/imgs/blogs/game-agents-ladder-strategy-and-local-evaluation-8.webp)

The final period ran 7 days (Halite IV, RPS) to two weeks (Lux S1, Hungry Geese, PTCG) to 23 days (Efficient Chess, extended). Four things change in it, each of which bit a real team:

1. **Matchups dominate.** Every agent now plays a fixed field, so one bad matchup is no longer diluted by newcomers: ry_andy_ lost points to flg, and Kaggriculture's title turned on which final beat one rival.
2. **The board can reset.** The chess leaderboard was reset at the deadline.
3. **The environment can change.** A week after the chess deadline an environment change raised error losses, especially near the 5 MiB RAM limit. linrock had accepted a "3-4% error loss rate" with an 896 KB hash and wrote that "luck favored me in the end" ([writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/linrock-my-solution-cfish-nnue-data-1st)); Fix the bugs? had stayed well under the limit "in case the environment changed" ([writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/fix-the-bugs-fix-the-bugs-solution-write-up-3rd)).
4. **The game mix can change.** Orbit Wars' winner trained 90% on 2-player games because top agents mostly played them; after the deadline the ratio "completely inverted" toward 4-player ([Orbit Wars post](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions)).

Kaggriculture replaced the final snapshot with a **Bradley-Terry fit** over about two weeks of post-deadline games, which uses all results at once and removes path dependence, though not matchup effects.

How large are shake-ups between the deadline board and the final one? **This series cannot measure it**: the source banks record final leaderboards, not deadline snapshots. The writeups record the shape: Kore's lead flipping daily, Hungry Geese's top two swapping for weeks, and Tigga's Lux S1 thread, written before the final games settled, titled "12th (ish)" before he finished 15th ([Lux S1 post](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions)). Expect a reshuffle of the order of figure 1's noise line.

## 9. The technique matrix

![Technique matrix of 24 teams grouped by competition against seven ladder practices, with filled, empty and question-mark cells; row counts 8, 7, 3, 8, 8, 8 and 12](/imgs/blogs/game-agents-ladder-strategy-and-local-evaluation-9.webp)

The matrix covers the 24 teams whose writeups describe a ladder practice clearly enough to classify: filled means documented, empty means the writeup shows the opposite, "?" means silent. Read it by rows. **Modelling the field is the commonest habit (12 of 24)** and the oldest. **Local arenas, ladder-matched metrics, slot plans and hiding sit at 8 each**, and the arena row grows with time, from Football, Lux S1 and RPS to Chess, PTCG and Orbit Wars. **500+ games or SPRT per decision: 7**; its two explicit empties are teams that said their own evaluations were too small. **Paired seeds: 3**, all from 2026, the cheapest row to add and the rarest. The lone empty in the hiding row is loh-maa, who published on purpose.

## 10. What did not work

- **Deciding on the public ladder:** identical agents 90 points apart, 16 of 22 submissions good enough to win, a 0.30 local-to-public rank correlation.
- **Testing only against your own lineage:** 111 to 17 against the parent, 1 to 37 against the live top 5.
- **Small evaluations:** 80 paired games, 24-game checks, and changes smaller than the noise.
- **Mean score as the metric**, when the ladder counts wins.
- **Living at the resource limit** when the environment can change after the deadline.
- **A held-back trick with no matchup test**, and **late uploads** under the latest-2 rule.

## 11. Lessons

1. **Treat the ladder as a noisy sensor, not a test set.** Its error is tens of points; 8 of the 12 title races in figure 1 were closer. (Raw Beast, Halite, Hungry Geese, chess.)
2. **Budget games per decision, and use SPRT.** A 5-point edge costs about 1,000 games at fixed size, about 560 sequentially. (Chess podium.)
3. **Score the way the ladder scores:** wins, or a lower-variance proxy that tracks them. (nagiss, kibuna.)
4. **Make the arena diverse and pair the seeds.** Public bots, your best, leader clones, the bots that beat you; seats swapped on every map. (RPS 1st, WeKick, Luca, DSM.)
5. **Plan the two slots as a portfolio.** Cover the rival your main agent loses to; react to the final metagame. (Kaggriculture 1st, Luca.)
6. **Model the field, and assume it models you.** Exploit public bots and shared code, randomise your selector, and hide your best idea while your logs still measure it. (RPS, 20 Questions, Kore, Lux S3.)

**If you enter a ladder competition:**

- Week 1: an exact engine copy and a local arena with a fixed battery, scored on wins.
- Decide offline with a pre-set game budget or SPRT; write the error bar next to every result.
- Pair seeds and swap seats whenever maps favour a side.
- Before submitting, check against your strongest *external* opponent, not only your last version.
- Under the latest-2 rule, keep one known-good slot and stop uploading days before the deadline.
- Leave time and memory margin for a post-deadline environment change.
- If you lead and replays are public, decide early whether to blur what the ladder shows.

The sibling posts [*Self-play, leagues and opponent pools*](/blog/machine-learning/learn-from-kaggle/game-agents-self-play-leagues-and-opponent-pools) and [*Rules, search or RL: the Kaggle game-agents playbook*](/blog/machine-learning/learn-from-kaggle/rules-search-or-rl-kaggle-game-agents-playbook) pick up how leagues are built for training and how ladder craft fits into choosing a family; the multi-agent background is in [multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals).

## References

**Writeups.** ConnectX: [Taaha Khan](https://www.kaggle.com/competitions/connectx/discussion/188305) · Halite IV: [1st](https://www.kaggle.com/competitions/halite/discussion/183543) · [2nd](https://www.kaggle.com/competitions/halite/writeups/raine-force-raine-force-writeup-2nd-place-solution) · Football: [WeKick 1st](https://www.kaggle.com/competitions/google-football/discussion/202232) · [Raw Beast 3rd](https://www.kaggle.com/competitions/google-football/discussion/200709) · RPS: [1st](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/where-is-my-bag-1st-place-solution-where-is-my-bag) · [2nd](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/georg-streich-2nd-place-solution) · [5th](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/mike-h-5th-place-solution) · Santa 2020: [1st](https://www.kaggle.com/competitions/santa-2020/discussion/218453) · [2nd](https://www.kaggle.com/competitions/santa-2020/discussion/221030) · [4th](https://www.kaggle.com/competitions/santa-2020/discussion/216536) · Hungry Geese: [9th](https://www.kaggle.com/competitions/hungry-geese/discussion/255931) · Lux S1: [9th](https://www.kaggle.com/competitions/lux-ai-2021/discussion/524509) · Kore: [1st](https://www.kaggle.com/competitions/kore-2022/writeups/harm-buisman-1st-place-solution) · [2nd](https://www.kaggle.com/competitions/kore-2022/writeups/basilisk1337-2nd-place-solution-rule-based) · Lux S2: [1st](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/ry-andy-1st-place-solution) · 20 Questions: [1st](https://www.kaggle.com/competitions/llm-20-questions/writeups/c-number-1st-place-solution) · [3rd](https://www.kaggle.com/competitions/llm-20-questions/writeups/agent-alpha-3rd-place-solution) · [4th](https://www.kaggle.com/competitions/llm-20-questions/writeups/oxford-kaggle-club-4th-place-solution) · Chess: [1st](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/linrock-my-solution-cfish-nnue-data-1st) · [2nd](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/approvers-approvers-submission-2nd) · [3rd](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/fix-the-bugs-fix-the-bugs-solution-write-up-3rd) · Lux S3: [1st](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/flat-neurons-1st-place-approach-by-flat-neurons) · [3rd](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/adg4b-imitation-learning-3rd-place-solution) · PTCG: [1st](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000) · [palsystem](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788449799640) · [Unown Gradiant](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/team-unown-gradiant-solution-all-decks-on-hand) · Orbit Wars: [2nd](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars) · [7th](https://www.kaggle.com/competitions/orbit-wars/writeups/7th-place-solution-how-structured-experiments-sa) · Kaggriculture: [1st](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe) · [3rd](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-3rd-place-dsm-solution) · [4th](https://www.kaggle.com/competitions/kaggriculture/writeups/farmcore-a-one-pass-transformer-trained-on-what-t) · [5th](https://www.kaggle.com/competitions/kaggriculture/writeups/its-sft-all-the-way-down) · [7th](https://www.kaggle.com/competitions/kaggriculture/writeups/7th-place-my-solution-only-behavior-cloning-t) · [12th](https://www.kaggle.com/competitions/kaggriculture/writeups/12th-place-bc-with-ppo) · Maze Crawler: [3rd](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-3rd-place-solution-writeup)

**Series posts.** [Hub](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work) · [Chess](/blog/machine-learning/learn-from-kaggle/kaggle-efficient-chess-ai-solutions) · [Rock Paper Scissors](/blog/machine-learning/learn-from-kaggle/kaggle-rock-paper-scissors-solutions) · [20 Questions](/blog/machine-learning/learn-from-kaggle/kaggle-llm-20-questions-solutions) · [Orbit Wars](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions) · [Hungry Geese](/blog/machine-learning/learn-from-kaggle/kaggle-hungry-geese-solutions) · [Lux S1](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions) · [Maze Crawler](/blog/machine-learning/learn-from-kaggle/kaggle-maze-crawler-solutions) · [Imitation from replays](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays)

**Background.** [Nash equilibria for MARL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl) · [Exploration vs exploitation](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension) · [Multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) · [A/B testing for recommenders](/blog/machine-learning/recommendation-systems/ab-testing-recommenders)

**Wave 4 posts.** [Self-play](/blog/machine-learning/learn-from-kaggle/game-agents-self-play-leagues-and-opponent-pools) · [Playbook](/blog/machine-learning/learn-from-kaggle/rules-search-or-rl-kaggle-game-agents-playbook)
