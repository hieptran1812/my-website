---
title: "How Kaggle simulation competitions work: agents, the ladder, and why your local win rate lies"
date: "2026-12-03"
publishDate: "2026-12-03"
description: "The orientation post for a series on every Kaggle game-agent competition since 2020: what you actually submit, how the skill-rating ladder ranks it, why local win rates mislead, how replays become training data, and the six-year argument between hand-written rules and reinforcement learning."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "self-play", "imitation-learning", "trueskill", "leaderboard", "multi-agent"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 18
---

In September 2020 the winner of Kaggle's Halite competition, Tom Van de Wiele, opened his writeup with a confession. He had spent a month trying to make deep reinforcement learning work: "after spending a month trying to get the ships to do anything different from standing still, I decided to move on." He won with more than 11,000 lines of hand-written rules. Five years later, the winner of Orbit Wars trained one 200M-parameter transformer by pure self-play for 15 billion steps and wrote that "spending time scaling training ... worked better than ... a domain-specific, smaller-scale solution". Same platform, same format, opposite answer.

![The approach strip: five families, and how many competitions each one won](/imgs/blogs/kaggle-simulation-competitions-how-they-work-1.webp)

The strip above is the mental model for this whole series. Every winning agent falls into one of five families: **Rules** (hand-written logic, heuristics, statistical bots), **Search** (alpha-beta, BFS, Bayesian search over a hidden target), **Imitation** (supervised learning on other teams' replays), **RL self-play** (an agent trained by playing copies of itself) and **Hybrid** (imitation, then RL, then rule patches). Across the 16 competitions in this series, RL self-play took six and rules five. The interesting part is *when* each one won, and that is the series' central question: **what properties of a game decide whether rules, search or RL wins, and why did the line move in 2025?**

This post covers the format itself, because most later lessons are lessons about the format: what you submit, how the ladder ranks it, why local tests lie, and why the ladder leaks a training set. It then maps the eight techniques that winners keep reusing, with the writeups that show each one. Every number comes from the series' writeup banks, built from Kaggle's own leaderboard and discussion data.

## 1. You submit an agent, not predictions

In a **simulation competition** you upload a program, not a CSV, and Kaggle plays it against everyone else's program for weeks. ConnectX (January 2020) was the beta; Kaggle calls Halite (June 2020) its first simulation competition.

The program runs inside `kaggle-environments`, Kaggle's open-source game harness. Each game is an environment that calls your agent once per step with two objects: an **observation** (what you can see this turn) and a **configuration** (the fixed rules: board size, step limits, timeouts). Your agent returns an action. That is a Markov decision process with the opponent hidden inside the transition function. If that framing is new, the [MDP post](/blog/machine-learning/reinforcement-learning/markov-decision-processes) and [multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) cover it.

![Game card: ConnectX, a 7 by 6 board with seven column actions and a 2 second clock](/imgs/blogs/kaggle-simulation-competitions-how-they-work-2.webp)

The figure above is the **game card**, the second recurring visual. Every competition post draws one: the board, the action space and the clock. ConnectX is the smallest: a 7 by 6 Connect-4 board, seven possible actions (the column to drop into), +1 for a win, -1 for a loss, 0 for a draw, and **2 seconds per move, 60 on the first**. Here is a complete agent for it. It is an illustrative toy written for this post, not any team's code:

```python
# Illustrative toy ConnectX agent: win if you can, block if you must, else play central.
# Run locally with: pip install kaggle-environments
from kaggle_environments import make

def agent(obs, config):
    rows, cols, k = config.rows, config.columns, config.inarow
    board = [obs.board[r * cols:(r + 1) * cols] for r in range(rows)]  # row 0 = top
    me, opp = obs.mark, 3 - obs.mark
    legal = [c for c in range(cols) if board[0][c] == 0]

    def drop(col, mark):
        g = [row[:] for row in board]
        r = max(r for r in range(rows) if g[r][col] == 0)
        g[r][col] = mark
        return g, r

    def wins(g, r, c, mark):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            n = 1
            for s in (1, -1):
                rr, cc = r + s * dr, c + s * dc
                while 0 <= rr < rows and 0 <= cc < cols and g[rr][cc] == mark:
                    n, rr, cc = n + 1, rr + s * dr, cc + s * dc
            if n >= k:
                return True
        return False

    for mark in (me, opp):                 # 1) win now, 2) block their win
        for c in legal:
            g, r = drop(c, mark)
            if wins(g, r, c, mark):
                return c
    return min(legal, key=lambda c: abs(c - cols // 2))   # 3) stay central

env = make("connectx", debug=True)
env.run([agent, "random"])
print(env.render(mode="ansi"))
```

In a quick local harness this bot beat a random player in 984 of 1,000 games, and it loses to anything that thinks two moves ahead. ConnectX is solved (the first player wins), and by 2022 a forum post guessed that "all of the top 6 ... have perfect solutions": an opening book plus alpha-beta fits inside 2 seconds.

The clock shapes everything else, and it varies enormously:

| Competition | Per-step budget | Other hard limit |
| --- | --- | --- |
| ConnectX (2020) | 2 s per move, 60 s on the first | 100 MB submission |
| LLM 20 Questions (2024) | 60 s per round, plus 300 s overage per game | 1x T4 GPU, 16 GB RAM |
| Efficient Chess (2024 to 2025) | 10 s per *game*, 0.1 s delay | 5 MiB RAM, 64 KiB compressed submission |
| Orbit Wars (2026) | 1 s per turn, plus 60 s overage | 100 MiB submission |
| Kaggriculture (2026) | 1 s per step, plus 60 s overage | 720 steps per game |

The **overage** budget is a bank of extra seconds for the whole game that any step can borrow from. The Orbit Wars winner even shipped a fallback 5M-parameter model for when it ran low. The Kore 2022 and Lux AI Season 3 budgets were never published, and those posts say so.

## 2. The ladder: a Gaussian rating that ignores the score

There is no hidden test set. Your rank is a **skill rating** maintained by a ladder that keeps playing games, and its rules are written on every competition's Evaluation page:

- Each submission gets a rating modelled as a Gaussian $N(\mu, \sigma^2)$, starting at $\mu_0 = 600$. The Lux AI Season 2 NeurIPS page calls it TrueSkill.
- A new submission first plays a validation episode against itself, then joins the pool.
- Kaggle matches submissions of similar rating, about **8 episodes per submission per day**, newer ones slightly more often.
- A win raises your $\mu$ and lowers the loser's. A draw pulls the two together. The step size grows with surprise and with $\sigma$, and **the margin of victory is ignored**.
- After the submission deadline, games continue for about a week (two for Lux) before the board is final. Late submissions are impossible, which is why Kaggle opened a Halite Playground Edition afterwards.

The limits around it are modest: **5 submissions a day** (2 for ConnectX) and **100 MB** per agent in the 2020 to 2021 era. Later competitions changed two things. In Orbit Wars, PTCG and Kaggriculture only a team's **latest 2 submissions** count, and Kaggriculture replaced the final ladder snapshot with a **Bradley-Terry fit** over about two weeks of post-deadline games.

Because $\sigma$ shrinks as games accumulate, a rating converges, but to a *noisy* number. An illustrative TrueSkill-style toy (made-up $\sigma_0$ and $\beta$, not Kaggle's implementation) shows how noisy:

```python
# ladder.py: toy TrueSkill-style ladder, win/loss only, margin ignored.
import math, random

MU0, SIGMA0, BETA = 600.0, 200.0, 100.0          # only mu0 = 600 is Kaggle's
pdf = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
cdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))

def update(win, lose):
    """win, lose: [mu, sigma]; updated in place after one decisive game."""
    c = math.sqrt(2 * BETA**2 + win[1]**2 + lose[1]**2)
    t = (win[0] - lose[0]) / c
    v = pdf(t) / cdf(t)
    w = v * (v + t)
    for p, sign in ((win, 1), (lose, -1)):
        p[0] += sign * p[1]**2 / c * v
        p[1] *= math.sqrt(max(1 - p[1]**2 / c**2 * w, 1e-4))

def p_win(skill_a, skill_b):          # true strength -> win probability
    return 1 / (1 + 10 ** ((skill_b - skill_a) / 400))

def run_copy(seed, my_skill=1250, days=14, games_per_day=8):
    rng = random.Random(seed)
    field = [[1000 + 15 * i, 60.0, 1000 + 15 * i] for i in range(40)]  # mu, sigma, true
    me = [MU0, SIGMA0]
    path = [me[0]]
    for day in range(days):
        for _ in range(games_per_day):
            opp = min(field, key=lambda o: abs(o[0] - me[0]) + rng.random() * 50)
            o = opp[:2]                   # field ratings stay frozen in this toy
            if rng.random() < p_win(my_skill, opp[2]):
                update(me, o)
            else:
                update(o, me)
        path.append(me[0])
    return path, me[1]

for seed in (1, 2, 3):
    path, sigma = run_copy(seed)
    print(f"copy {seed}: mu by day " + " ".join(f"{m:.0f}" for m in path[::2])
          + f" | final sigma {sigma:.0f}")
finals = sorted(run_copy(s)[0][-1] for s in range(200))
print(f"200 identical copies after 14 days: min {finals[0]:.0f}, "
      f"median {finals[100]:.0f}, max {finals[-1]:.0f}")
```

```console
$ python3 -I ladder.py
copy 1: mu by day 600 1105 1132 1134 1160 1186 1171 1190 | final sigma 18
copy 2: mu by day 600 1237 1219 1225 1244 1248 1257 1253 | final sigma 18
copy 3: mu by day 600 1088 1130 1152 1165 1199 1205 1224 | final sigma 18
200 identical copies after 14 days: min 1129, median 1217, max 1304
```

![Toy ladder: three submissions of the same agent end about 60 points apart](/imgs/blogs/kaggle-simulation-competitions-how-they-work-3.webp)

Look at the right edge of the chart: the same agent, submitted three times, finishes 63 points apart, and across 200 copies the spread is 175 points. The rating's $\sigma$ claims about 18 points of uncertainty, yet early luck sends each copy to a different neighbourhood of opponents. Real leaderboards agree. Tom Van de Wiele "submitted 22 agents of which 16 would have taken the first place" in Halite. Kore 2022's winner watched the lead flip daily in the final period. Hungry Geese was decided by **1.3 rating points** (1312.8 against 1311.5). This is why top teams submit several variants near the deadline: on a noisy ladder, more tickets is a real strategy, and Santa 2020's winner said so explicitly, submitting the maximum number of agents to "make the most of the luck factor".

One more consequence of "margin ignored": a bot that wins narrowly every time beats a bot that wins big half the time, so teams optimise **win probability, not score**: nagiss validated his Santa 2020 agents on win rate rather than mean reward.

## 3. Why your local win rate lies

The obvious way to test a new bot is to play it against your previous best. On most ladders that test is biased, because game strength is **not transitive**: A beats B and B beats C does not imply A beats C. Rock-paper-scissors is the pure case, and Kaggle ran it as a competition. The winner's two design principles were to beat as many public agents as possible and "a good agent cannot easily beat itself".

Halite shows matchup effects in a real game. Raine Force finished 2nd with 100% rules, and its aggressive shipyard-conversion strategy happened to resist the winner's harassment tactics, giving it about a **40% win rate against Tom's best five agents**. Strength on the ladder is a matrix, not one number. A toy makes the bias concrete. Three styles beat each other in a cycle (rush beats eco, eco beats turtle, turtle beats rush, 75% when you hold the edge), and each bot is a mix of styles:

```python
# cycle.py: toy non-transitive game. Row beats column.
import random

BEATS = {"rush": "eco", "eco": "turtle", "turtle": "rush"}  # key beats value
P_EDGE = 0.75

def p_style(a, b):
    return 0.5 if a == b else (P_EDGE if BEATS[a] == b else 1 - P_EDGE)

def win_rate(bot_a, bot_b, games=20000, seed=0):
    rng, styles, wins = random.Random(seed), list(BEATS), 0
    for _ in range(games):
        a = rng.choices(styles, weights=[bot_a[s] for s in styles])[0]
        b = rng.choices(styles, weights=[bot_b[s] for s in styles])[0]
        wins += rng.random() < p_style(a, b)
    return wins / games

bots = {
    "old bot": {"rush": 0.1, "eco": 0.8, "turtle": 0.1},
    "new bot": {"rush": 0.8, "eco": 0.1, "turtle": 0.1},   # tuned only vs old bot
    "field A": {"rush": 0.2, "eco": 0.2, "turtle": 0.6},
    "field B": {"rush": 0.3, "eco": 0.3, "turtle": 0.4},
}
names = list(bots)
print("row beats column".rjust(17), *(n.rjust(8) for n in names))
for a in names:
    print(a.rjust(17), *(f"{win_rate(bots[a], bots[b]):8.0%}" for b in names))
for n in ("old bot", "new bot"):
    field = [win_rate(bots[n], bots[f]) for f in ("field A", "field B")]
    print(f"{n}: mean win rate vs field = {sum(field) / 2:.0%}")
```

```console
$ python3 -I cycle.py
 row beats column  old bot  new bot  field A  field B
          old bot      51%      38%      57%      52%
          new bot      62%      50%      43%      48%
          field A      43%      57%      50%      50%
          field B      49%      51%      50%      50%
old bot: mean win rate vs field = 55%
new bot: mean win rate vs field = 46%
```

![Win-rate matrix: the new bot beats the old one 62 percent locally and loses ground on the field](/imgs/blogs/kaggle-simulation-competitions-how-they-work-4.webp)

The green-outlined cell is your test; the red-outlined cells are the ladder. The new bot gains 12 points over 50% against its parent and drops from 55% to 46% against the field. The fix the winners converged on is a **local league**: a pool of diverse opponents, ideally including clones of other teams' public agents, scored the way the ladder scores. WeKick, the Google Research Football winner, built an AlphaStar-style league of distinct styles (counter-attack, short-pass, ball-holding) and reported that its local Elo correlated with the public one. The [Nash equilibria post](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl) explains why a single best response is fragile in a cyclic game.

## 4. Replays are a free training set

Every ladder game produces a public replay, downloadable through an episode API while the competition runs. The behaviour of every strong team is training data, which makes imitation a first-class family.

![Santa 2020: models trained on replays beat RL by more than 500 rating points](/imgs/blogs/kaggle-simulation-competitions-how-they-work-5.webp)

Santa 2020 is the cleanest evidence. The 2nd-place author, kibuna, published his own table: UCB-like rules scored 951.9, RL 997.9, LightGBM regression 1442.1, and **LightGBM quantile regression trained on 20 to 30 thousand episodes from the top 30 teams scored 1521.1**, which is 523 points above his RL agent. The winner, nagiss, trained two LightGBM models on 3,000 replays to predict each bandit's hidden threshold. The 3rd-place team downloaded about 45,000. When the hidden state can be recovered from other people's games, supervised learning on those games is the cheapest edge available, and the [offline RL post](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) covers the theory of learning from fixed data.

Replays cut both ways:

- **Filter by quality.** Hungry Geese's 2nd place retrained a behaviour-cloning network daily on replays where *every* agent was above a rising rating threshold, and raising the threshold "almost always" helped.
- **Clone a style you cannot reward.** WeKick used GAIL on another team's replays to imitate a counter-attack style that was hard to express as a reward.
- **Clone the leaders.** In Lux AI Season 3, aDg4b took 3rd place by imitating the 1st and 2nd place agents, and the winners ran an anti-imitation testing scheme because they knew their replays were training someone else.
- **Hide your best idea.** Lux AI Season 2's winner, ry_andy_, held back a strategic trick ("ice conflicts") until the last day, because anything on the ladder leaks through public replays.

The ceiling is real, though. In Lux AI Season 1 the imitators finished 4th to 6th, and the 5th-place author put the gap down to how far ahead the RL winner was: you cannot clone your way past the best agent.

## 5. The central question: rules, search or RL?

![Era timeline: every Kaggle simulation competition from 2020 to 2026, coloured by the winner's family](/imgs/blogs/kaggle-simulation-competitions-how-they-work-6.webp)

The timeline above is the third recurring visual; each competition post redraws it with its own dot ringed. It has three eras:

| Competition | Final year | Teams | Winner | Family | Writeups |
| --- | --- | --- | --- | --- | --- |
| ConnectX | rolling | 252 now | no final ranking (no writeup) | Search (perfect solvers) | [5](/blog/machine-learning/learn-from-kaggle/kaggle-connectx-solutions) |
| Halite IV | 2020 | 1,139 | [Tom Van de Wiele](https://www.kaggle.com/competitions/halite/discussion/183543) | Rules | [11](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions) |
| Google Research Football | 2020 | 1,138 | [WeKick](https://www.kaggle.com/competitions/google-football/discussion/202232) | RL self-play + league | [13](/blog/machine-learning/learn-from-kaggle/kaggle-google-research-football-solutions) |
| Rock, Paper, Scissors | 2021 | 1,662 | [Where is my bag](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/where-is-my-bag-1st-place-solution-where-is-my-bag) | Rules (bandit over bots) | [26](/blog/machine-learning/learn-from-kaggle/kaggle-rock-paper-scissors-solutions) |
| Santa 2020 | 2021 | 792 | [nagiss](https://www.kaggle.com/competitions/santa-2020/discussion/218453) | Imitation (GBDT on replays) | [19](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2020-candy-cane-solutions) |
| Hungry Geese | 2021 | 879 | HandyRL (no writeup) | RL self-play + search | [12](/blog/machine-learning/learn-from-kaggle/kaggle-hungry-geese-solutions) |
| Lux AI Season 1 | 2021 | 1,178 | [Toad Brigade](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc) | RL self-play | [15](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions) |
| Kore 2022 | 2022 | 469 | [Harm Buisman](https://www.kaggle.com/competitions/kore-2022/writeups/harm-buisman-1st-place-solution) | Rules + route search | [14](/blog/machine-learning/learn-from-kaggle/kaggle-kore-2022-solutions) |
| Lux AI Season 2 | 2023 | 646 | [ry_andy_](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/ry-andy-1st-place-solution) | Rules + forward simulation | [19](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions) |
| LLM 20 Questions | 2024 | 832 | [c-number](https://www.kaggle.com/competitions/llm-20-questions/writeups/c-number-1st-place-solution) | Search (protocol + Bayesian) | [22](/blog/machine-learning/learn-from-kaggle/kaggle-llm-20-questions-solutions) |
| Efficient Chess | 2025 | 1,120 | [linrock](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/linrock-my-solution-cfish-nnue-data-1st) | Search (alpha-beta + NNUE) | [13](/blog/machine-learning/learn-from-kaggle/kaggle-efficient-chess-ai-solutions) |
| Lux AI Season 3 | 2025 | 701 | [Flat Neurons](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/flat-neurons-1st-place-approach-by-flat-neurons) | RL self-play | [17](https://www.kaggle.com/competitions/lux-ai-season-3/writeups) |
| Orbit Wars | 2026 | 4,729 | [Isaiah @ Tufa Labs](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin) | RL self-play | [41](https://www.kaggle.com/competitions/orbit-wars/writeups) |
| PTCG AI Battle | 2026 | 6,807 | [Luca](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000) | RL self-play | [938 reports](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups) |
| Kaggriculture | 2026 | 10,148 | [M & M & P & Q](https://www.kaggle.com/competitions/kaggriculture/discussion/745073) | Hybrid | [48](https://www.kaggle.com/competitions/kaggriculture/writeups) |
| Maze Crawler | 2026 | 459 | [Maksim Savelev](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-1st-place-preliminary-solution-wr) | Rules (heuristic BFS) | [4](https://www.kaggle.com/competitions/maze-crawler/writeups) |

The Writeups column counts every published solution writeup at any rank, from each writeups tab plus every forum topic titled as a solution or placing: **279 writeups across 15 competitions, plus 938 PTCG strategy-track reports**, each count linked to the competition post that covers the full set, or to Kaggle's writeups tab where that post is still to come.

**Era 1, 2020 to 2021: the first experiments.** Rules, search and imitation took four of seven. Deep RL took three, and only where the game handed it a gift: Football let each team control one active player and allowed dense shaping, and Lux AI Season 1's Toad Brigade found that **a single network commanding every unit at once** sidesteps the per-unit [credit-assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) that had sunk RL in Halite.

**Era 2, 2022 to early 2025: rules strike back.** Kore, Lux AI Season 2, 20 Questions and Chess all went to rules or search. Kore's flight plans were public, so the future could be simulated analytically. Lux AI Season 2's best RL agent, flg, finished 4th. In Chess, no RL agent made the top 10; RL entered only through the Leela Chess Zero self-play data used to train the winner's tiny network.

**Era 3, 2025 to 2026: RL takes over.** From Lux AI Season 3 on, self-play RL, often bootstrapped from imitation, won every prize-money competition: Lux S3 (RL 1st and 2nd), Orbit Wars (RL 1st to 3rd), PTCG (all eight Strategy winners used self-play) and Kaggriculture (imitation, then self-play PPO, then rule patches). The [PPO post](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) and the [Atari to AlphaGo survey](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago) cover the algorithms these teams scaled.

The counterpoint: Maze Crawler, a prize-less Playground, went to "a fully heuristic agent: no learning, no search tree". RL wins when someone can afford to scale it.

## 6. The eight techniques that keep winning

The five families say *who* won. Underneath them sit eight techniques that winners reuse from game to game, usually several at once.

![Technique matrix: sixteen competitions by eight winning techniques, with self-play RL and hand-written rules the two busiest columns](/imgs/blogs/kaggle-simulation-competitions-how-they-work-7.webp)

By column, self-play RL appears in 7 of the 16 winners and hand-written rules in 6. By row, 11 of 16 winners combine two or more techniques, so "rules versus RL" is a simplification.

**Rules and role planners.** Hand-written logic wins when the state is fully visible and the strategic ideas are few but sharp. Tom Van de Wiele's [Halite agent](https://www.kaggle.com/competitions/halite/discussion/183543) scores every square of the 21 by 21 board for each ship (collect, return, build, attack) and assigns tasks through a priority planner. [Raine Force](https://www.kaggle.com/competitions/halite/writeups/raine-force-raine-force-writeup-2nd-place-solution) took 2nd with stateful, priority-sorted "Projects" that hold several ships and a halite budget across turns. In Lux AI Season 2, [ry_andy_](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/ry-andy-1st-place-solution) gave about ten unit roles their own goal state machines. Roles turn one multi-unit problem into local ones a human can debug.

![Rules: one ship's score map picks its target, and every other ship gets a role](/imgs/blogs/kaggle-simulation-competitions-how-they-work-9.webp)

**Forward simulation and route search.** When the rules are deterministic and the opponent's commitments are public, you can play the future out instead of guessing it. [Harm Buisman](https://www.kaggle.com/competitions/kore-2022/writeups/harm-buisman-1st-place-solution) won Kore 2022 with a tree search over almost every candidate flight route, its depth tuned to the time left and its cache kept between turns. ry_andy_ spent about 2.9 seconds per call rolling his units forward to get a 5 to 50 step plan. [Maksim Savelev](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-1st-place-preliminary-solution-wr) drove all of Maze Crawler's movement from one scored first-move BFS. Orbit Wars' 2nd place, [Hober Malloc](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars), fed its network each body's simulated states for the next 19 steps.

![Forward simulation: play each candidate route out and keep the best result](/imgs/blogs/kaggle-simulation-competitions-how-they-work-10.webp)

**Tree search with an exact or learned evaluator.** Search wins where the branching is narrow and the clock allows depth. ConnectX's leaders combined a 19-ply opening book with negamax alpha-beta ([Taaha Khan's thread](https://www.kaggle.com/competitions/connectx/discussion/188305)). In Efficient Chess, [linrock](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/linrock-my-solution-cfish-nnue-data-1st) stripped Cfish down to fit the size cap and paired it with a tiny NNUE trained on 10B Stockfish-scored positions plus 12B positions from Leela Chess Zero's RL runs. LLM 20 Questions was search in disguise: [c-number](https://www.kaggle.com/competitions/llm-20-questions/writeups/c-number-1st-place-solution) weighted 116,937 nouns by frequency and a GPT-4o-mini "thing-ness" score, then bisected *probability mass* rather than word count. In Hungry Geese, [Goosebumps](https://www.kaggle.com/competitions/hungry-geese/writeups/goosebumps-goosebumps-solution-2nd-place) ran PUCT MCTS on a cloned policy; it reported that the winners also paired their network with search, hence the question mark.

![Search over a weighted prior: splitting by probability mass halves the uncertainty, splitting by count does not](/imgs/blogs/kaggle-simulation-competitions-how-they-work-11.webp)

**Imitation from replays.** Beyond section 4's examples, Lux S3's [aDg4b](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/adg4b-imitation-learning-3rd-place-solution) re-derived features from each cloned agent's fogged view and kept only won matches. Kaggriculture's [M & M & P & Q](https://www.kaggle.com/competitions/kaggriculture/discussion/745073) alternated behaviour cloning with self-play PPO, taking demonstrations from public replays and from their own heuristic planner ([code](https://github.com/msdsm/kaggriculture-1st-solution)).

![Imitation: clone from the fogged view the agent actually had, not the full replay](/imgs/blogs/kaggle-simulation-competitions-how-they-work-12.webp)

**Self-play RL with one network for the whole board.** This is the technique that took over in 2025, and the trick that unlocked it dates from 2021. [Toad Brigade](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc) let one network see the whole Lux board and emit an action for every unit on every square at once, so no unit needed its own reward.

![One network for the whole board: per-unit agents cannot tell which unit earned the reward, a board-in, board-out network never has to ask](/imgs/blogs/kaggle-simulation-competitions-how-they-work-8.webp)

Every later RL winner kept that shape with a bigger body. [Flat Neurons](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/flat-neurons-1st-place-approach-by-flat-neurons) stacked 24 residual blocks, a ConvLSTM for memory and 4 transformer blocks over the Lux S3 map. The [Orbit Wars winner](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin) used one 200M-parameter transformer in which each source picks its target by attention. PTCG's [Luca](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000) used a 2.24M-parameter transformer over card and option tokens.

**Anchors and leagues.** Self-play is unstable: an agent can forget how to beat old strategies. One fix is a KL penalty that keeps the new policy near a reference: [Raw Beast](https://www.kaggle.com/competitions/google-football/discussion/200709) anchored to its clone, Toad Brigade to a frozen teacher, Flat Neurons to a frozen best model, and the Orbit Wars winner to its previous best checkpoint. The other is a diverse opponent pool: WeKick's league of distinct styles was worth about 100 Elo internally, and both Lux AI Season 1's 2nd place, [RL is all you need](https://www.kaggle.com/competitions/lux-ai-2021/writeups/rl-is-all-you-need-rliayn-s-approach-online-deep-r), and Orbit Wars' 3rd place, [Felix M Neumann](https://www.kaggle.com/competitions/orbit-wars/writeups/3rd-place-ab-in-den-orbit), sampled opponents by prioritised fictitious self-play.

![Plain self-play circles a strategy cycle; a league plus a KL anchor holds the policy steady](/imgs/blogs/kaggle-simulation-competitions-how-they-work-13.webp)

**Fast engines.** RL is hungry for games. In 2021 the Lux runners-up named the slow engine as their bottleneck; by 2025 top teams built the simulator first: [Frog Parade](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/frog-parade-frog-parade-s-solution), Lux S3's 2nd place, rewrote the engine in Rust with parity tests; Felix M Neumann wrote Orbit Wars in JAX; Luca drove the official C++ PTCG engine with batched calls at 40,000 to 60,000 samples per second on four GPUs.

![A rewritten engine earns trust through parity tests, which also caught a bug in the official one](/imgs/blogs/kaggle-simulation-competitions-how-they-work-14.webp)

**Opponent modelling.** [Where is my bag](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/where-is-my-bag-1st-place-solution-where-is-my-bag) ran a Dirichlet-sampled bandit over a pool of predictor bots. nagiss's features included how often the opponent re-pulled each machine, and [Dmitriy Guller](https://www.kaggle.com/competitions/santa-2020/discussion/216536), 4th in Santa, went further with an LSTM estimating the opponent's beliefs plus deliberate deception. Flat Neurons predicted enemy positions under fog, and Luca inferred the opponent's hand from the game history.

![Opponent modelling: sample a weight per predictor bot from its record and play the top draw](/imgs/blogs/kaggle-simulation-competitions-how-they-work-15.webp)

## 7. Four things the banks cannot tell you

Gaps stay gaps: the **Hungry Geese 1st-place writeup was deleted**, **WeKick never published compute or code**, teams with **no writeup** (Halite 3rd convexOptimization, Rock Paper Scissors 3rd Stas Sl, Lux S1 3rd skyramp) are never given a method, and **ConnectX has no final standings**.

## 8. How to read the rest of the series

Each competition post follows one skeleton: strip, game card, the deciding constraint, a sourced scorecard, the winner taken apart down to a toy version, runners-up, what failed, and lessons. The first wave covers the first experiments: [ConnectX](/blog/machine-learning/learn-from-kaggle/kaggle-connectx-solutions), [Halite IV](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions), [Google Research Football](/blog/machine-learning/learn-from-kaggle/kaggle-google-research-football-solutions), [Rock, Paper, Scissors](/blog/machine-learning/learn-from-kaggle/kaggle-rock-paper-scissors-solutions) and [Santa 2020 Candy Cane](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2020-candy-cane-solutions). Later waves cover [Hungry Geese](/blog/machine-learning/learn-from-kaggle/kaggle-hungry-geese-solutions), [Lux AI S1](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions), [Kore 2022](/blog/machine-learning/learn-from-kaggle/kaggle-kore-2022-solutions), [Lux AI S2](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions), [LLM 20 Questions](/blog/machine-learning/learn-from-kaggle/kaggle-llm-20-questions-solutions), [Efficient Chess](/blog/machine-learning/learn-from-kaggle/kaggle-efficient-chess-ai-solutions), [Lux AI S3](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions), [Orbit Wars](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions), [Pokémon TCG](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions), [Kaggriculture](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions) and [Maze Crawler](/blog/machine-learning/learn-from-kaggle/kaggle-maze-crawler-solutions), then [technique posts](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays) and a [capstone playbook](/blog/machine-learning/learn-from-kaggle/rules-search-or-rl-kaggle-game-agents-playbook).

If you are entering a simulation competition next week, this post reduces to five rules:

- **Read the clock and the size cap first.** They decide which family is even possible: 5 MiB of RAM means a tiny network or none.
- **Optimise win probability, not score.** The ladder ignores margins.
- **Build a local league before you tune anything.** Your last bot is not the field.
- **Download the replays on day one.** They train you and everyone watching you.
- **Submit several variants near the deadline.** Identical agents land far apart.

## References

**Competition**

- [ConnectX](https://www.kaggle.com/competitions/connectx), [rolling leaderboard thread](https://www.kaggle.com/competitions/connectx/discussion/124405)
- [Halite IV](https://www.kaggle.com/competitions/halite), [organiser recap](https://www.kaggle.com/competitions/halite/discussion/186290)
- [Google Research Football](https://www.kaggle.com/competitions/google-football)
- [Rock, Paper, Scissors](https://www.kaggle.com/competitions/rock-paper-scissors)
- [Santa 2020](https://www.kaggle.com/competitions/santa-2020)
- [Hungry Geese](https://www.kaggle.com/competitions/hungry-geese)
- [Lux AI Season 1](https://www.kaggle.com/competitions/lux-ai-2021)
- [Kore 2022](https://www.kaggle.com/competitions/kore-2022)
- [Lux AI Season 2](https://www.kaggle.com/competitions/lux-ai-season-2), [NeurIPS stage 2](https://www.kaggle.com/competitions/lux-ai-season-2-neurips-stage-2)
- [LLM 20 Questions](https://www.kaggle.com/competitions/llm-20-questions)
- [FIDE & Google Efficient Chess AI Challenge](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge)
- [Lux AI Season 3](https://www.kaggle.com/competitions/lux-ai-season-3)
- [Orbit Wars](https://www.kaggle.com/competitions/orbit-wars)
- PTCG AI Battle: [leaderboard](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/leaderboard), [strategy track hackathon winners](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/hackathon-winners)
- Kaggriculture: [leaderboard](https://www.kaggle.com/competitions/kaggriculture/leaderboard), [writeups](https://www.kaggle.com/competitions/kaggriculture/writeups), [organiser recap](https://www.kaggle.com/competitions/kaggriculture/discussion/751368)
- [Maze Crawler](https://www.kaggle.com/competitions/maze-crawler)

**Writeups by rank**

- Full writeup lists: [Lux AI Season 3](https://www.kaggle.com/competitions/lux-ai-season-3/writeups), [Orbit Wars](https://www.kaggle.com/competitions/orbit-wars/writeups), [PTCG strategy reports](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups), [Maze Crawler](https://www.kaggle.com/competitions/maze-crawler/writeups)

- ConnectX: [solved-game thread](https://www.kaggle.com/competitions/connectx/discussion/124397), [alpha-beta + opening book](https://www.kaggle.com/competitions/connectx/discussion/188305), [later thread](https://www.kaggle.com/competitions/connectx/discussion/310075)
- Halite IV, 1st, Tom Van de Wiele: [writeup](https://www.kaggle.com/competitions/halite/discussion/183543)
- Halite IV, 2nd, Raine Force: [writeup](https://www.kaggle.com/competitions/halite/writeups/raine-force-raine-force-writeup-2nd-place-solution)
- Google Research Football, 1st, WeKick: [writeup](https://www.kaggle.com/competitions/google-football/discussion/202232)
- Google Research Football, 3rd, Raw Beast: [writeup](https://www.kaggle.com/competitions/google-football/discussion/200709)
- Rock, Paper, Scissors, 1st, Where is my bag: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/where-is-my-bag-1st-place-solution-where-is-my-bag)
- Santa 2020, 1st, nagiss: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/218453)
- Santa 2020, 2nd, kibuna: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/221030)
- Santa 2020, 3rd: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/220634)
- Santa 2020, 4th, Dmitriy Guller: [writeup](https://www.kaggle.com/competitions/santa-2020/discussion/216536)
- Hungry Geese, 1st, HandyRL: no writeup
- Hungry Geese, 2nd, Goosebumps: [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/goosebumps-goosebumps-solution-2nd-place)
- Lux AI Season 1, 1st, Toad Brigade: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc)
- Lux AI Season 1, 2nd, RL is all you need: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/rl-is-all-you-need-rliayn-s-approach-online-deep-r)
- Lux AI Season 1, 5th, ironbar: [writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293911)
- Kore 2022, 1st, Harm Buisman: [writeup](https://www.kaggle.com/competitions/kore-2022/writeups/harm-buisman-1st-place-solution)
- Lux AI Season 2, 1st, ry_andy_: [writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/ry-andy-1st-place-solution)
- LLM 20 Questions, 1st, c-number: [writeup](https://www.kaggle.com/competitions/llm-20-questions/writeups/c-number-1st-place-solution)
- Efficient Chess, 1st, linrock: [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/linrock-my-solution-cfish-nnue-data-1st)
- Lux AI Season 3, 1st, Flat Neurons: [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/flat-neurons-1st-place-approach-by-flat-neurons)
- Lux AI Season 3, 2nd, Frog Parade: [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/frog-parade-frog-parade-s-solution)
- Lux AI Season 3, 3rd, adg4b: [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/adg4b-imitation-learning-3rd-place-solution)
- Orbit Wars, 1st, Isaiah @ Tufa Labs: [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin)
- Orbit Wars, 2nd, Hober Malloc: [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars)
- Orbit Wars, 3rd, Felix M Neumann: [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/3rd-place-ab-in-den-orbit)
- PTCG AI Battle, 1st, Luca: [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000)
- Kaggriculture, 1st, M & M & P & Q: [preview](https://www.kaggle.com/competitions/kaggriculture/discussion/745073)
- Maze Crawler, 1st, Maksim Savelev: [preliminary writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-1st-place-preliminary-solution-wr)

**Code**

- Halite IV, 1st: [ttvand/Halite](https://github.com/ttvand/Halite)
- Hungry Geese, 1st: [DeNA/HandyRL](https://github.com/DeNA/HandyRL)
- Lux AI Season 1, 1st: [IsaiahPressman/Kaggle_Lux_AI_2021](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021)
- Kaggriculture, 1st: [msdsm/kaggriculture-1st-solution](https://github.com/msdsm/kaggriculture-1st-solution)
