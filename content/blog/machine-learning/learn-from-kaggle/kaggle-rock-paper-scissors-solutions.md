---
title: "Kaggle Rock, Paper, Scissors: why no Nash equilibrium wins a ladder of exploitable bots"
date: "2026-12-03"
publishDate: "2026-12-03"
description: "A synthesis of the top writeups from Kaggle's Rock, Paper, Scissors simulation (1,662 teams): why the unbeatable random strategy only draws, how the winner ran a Dirichlet-sampling bandit over 37 arms built from decade-old rpscontest.com bots and their level-k beaters, how the other published top-12 agents (anti-bots, weighted votes, multi-window counting, LightGBM) hid their own patterns, a roundup of all 25 writeups, and what transfers to any game where the opponent is the whole problem."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "rock-paper-scissors", "multi-armed-bandit", "opponent-modelling", "thompson-sampling", "ensembles"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 20
---

> **TL;DR.** Kaggle's Rock, Paper, Scissors simulation (November 2, 2020 to February 1, 2021, final games through February 8) drew **1,662 teams**, the largest simulation field Kaggle had run. A match was 1,000 throws, and it counted as a win only if you finished more than 20 points ahead. Uniform random play, the Nash equilibrium, cannot be beaten and cannot climb: it draws most matches against everyone. The winner, **Where is my bag** (Boooooooooow), scored 1076.9 with a **multi-armed bandit over hand-written predictor bots**, most imported from the decade-old rpscontest.com, each wrapped in "1-step-ahead" and "2-steps-ahead" beater versions, with arms chosen by **Dirichlet sampling**. Seven of the top ten published, and all seven run the same shape: many cheap predictors, a scorer, and randomness in the choice. No deep RL agent has a documented top-10 finish. **The lesson:** when the opponent pool is the environment, model the field, and keep your own selection random enough that nobody can model you back.

![Approach strip with Rules lit: Rock, Paper, Scissors was won by a bandit choosing among hand-written predictor bots](/imgs/blogs/kaggle-rock-paper-scissors-solutions-1.webp)

The strip is the series frame from *How Kaggle simulation competitions work*: five families, one lit per competition. Rock, Paper, Scissors lights **Rules**, with an asterisk. The winners did learn, but online, inside one match, with a bandit picking among predictors people wrote years earlier. No network was involved in the top five.

## The game in 60 seconds

Two agents throw rock, paper or scissors at the same time; paper beats rock, rock beats scissors, scissors beats paper. A match is **1,000 rounds**. After each round your agent sees one new fact: the opponent's last move. It has **1 second per move** (61 seconds on the first, enough to load a big ensemble) and up to 100 MB of submission.

![Game card: the rock, paper, scissors cycle, the 3x3 payoff matrix, and the episode rules annotated](/imgs/blogs/kaggle-rock-paper-scissors-solutions-2.webp)

The episode rule on the card shapes everything. The environment keeps a running score (+1 per won round, -1 per lost one) and declares a win only if the final difference exceeds `tieRewardThreshold = 20`; otherwise the match is a draw. Kaggle's skill rating (every submission starts at $\mu_0 = 600$ and plays about 8 episodes a day) moves on win, draw or loss, never on margin.

As a Markov decision process the game is almost empty: the state is the history, the action one of three, the reward arrives once. The transition dynamics are *the opponent's policy*, which changes every match; in [multi-agent RL](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) terms the environment is pure non-stationarity. The final board had **1,662 teams, 1,814 competitors and 48,236 submissions**; the organisers' recap called it "the most popular Kaggle simulation to date".

## What made it hard: the Nash trap

The unique [Nash equilibrium](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl) is to play each move with probability ${1/3}$. Against it every opponent's expected score is zero: you cannot be exploited. You also cannot win. Each round is +1, 0 or -1 with probability ${1/3}$ each, so the final difference has mean 0 and variance ${1000 \cdot 2/3 \approx 667}$, a standard deviation of 25.8 points. The threshold of 20 is less than one standard deviation.

![Exact distribution of the final score difference for a uniformly random player: 57.3% of matches fall in the draw band](/imgs/blogs/kaggle-rock-paper-scissors-solutions-3.webp)

Convolving the per-round outcome 1,000 times gives the exact bell: **57.3% draws, 21.4% wins, 21.4% losses**, against the best bot and the worst alike. A win/loss rating parks that agent mid-field forever. The arrow on the right is the other half: the toy bandit built later in this post, facing a bot that throws rock about two-thirds of the time, finishes around +482 of a possible +500.

So the ceiling is set by how exploitable the other teams are. Public notebooks were full of deterministic bots (decision trees, frequency counters, pattern matchers), and those bots *are* the environment. The trap has a second jaw: any agent that exploits patterns *has* patterns, and a smarter opponent can predict your prediction.

| Pressure | Pushes you toward | Costs |
| --- | --- | --- |
| Beat the many exploitable bots | Strong, fast-adapting predictors | Your play becomes predictable |
| Survive the few strong bots | Randomness in your own choices | Fewer easy wins |
| Noisy rating, ~8 games a day | Robustness over peak strength | Slow evaluation |

Every top writeup answers the first two rows at once.

## The scorecard

Final private leaderboard; the gap from 1st to 5th is 60 points.

| Rank | Team | Score | Key idea | Source |
| --- | --- | --- | --- | --- |
| 1 | Where is my bag (Boooooooooow) | 1076.9 | Archived and Kaggle bots plus level-k beaters; Dirichlet sampling | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/where-is-my-bag-1st-place-solution-where-is-my-bag) |
| 2 | Georg Streich | 1052.6 | Top 50 rpscontest.com bots with evil twins; two-stage sampled selection | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/georg-streich-2nd-place-solution) |
| 3 | Stas Sl | 1048.3 | Unknown | no writeup |
| 4 | Taaha Khan | 1021.0 | Ten meta-strategies weight agent votes; best expected gain | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/taaha-khan-4th-place-solution-taaha-khan), [repo](https://github.com/taaha-khan/rock-paper-scissors) |
| 5 | mike h | 1016.9 | Pattern detectors with meta rotations; defence on half the turns | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/mike-h-5th-place-solution) |
| 6 | つ ◕_◕ ༽つTAKE MY ENERGY ༼ つ ◕_◕ ༽つ | 1013.9 | 50 public bots plus 50 anti-bots; go random once +60 ahead | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221494) |
| 7 | Charles-Eric | 1013.9 | Unknown | no writeup |
| 8 | じゃんけんぽん太 (enukuro) | 1008.6 | Archived bots and mirrors; score-weighted random pick | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/8th-place-solution) |
| 9 | majimekun | 1003.3 | Unknown | no writeup |
| 10 | John TerMaat | 1001.4 | Simple strategies scored by n-gram tree and many windows | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/john-termaat-10th-place-layered-multi-window-count) |
| 12 | Kazuo Watanabe | 992.0 | Best-placed trained model (LightGBM) | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/kazuo-watanabe-12th-place-solution-lightgbm-model) |

The 6th-place post is not linked from the leaderboard but appears in the community's [list of top solutions](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221631). Across all ranks we found **25 solution writeups, and all 25 are covered** below: the seven top-ten posts in full, the other eighteen grouped by approach.

## Who used what: the technique matrix

![Technique matrix: rows are techniques, columns are the eight published writeups from the top 12; self-modelling and multi-window scoring appear in seven of eight](/imgs/blogs/kaggle-rock-paper-scissors-solutions-7.webp)

Read it by rows. Two techniques are near universal: **modelling yourself** (evil twin, mirror, anti-bot, two-steps-ahead beater, own-move patterns) and **scoring over a decay or several windows**, seven of eight each. They are the two answers to "beat the field without becoming a pattern". By columns, only 1st, 2nd and 4th combine imported archived bots with Thompson sampling. An empty cell means the writeup does not mention the technique; a question mark means it is ambiguous.

## 1st place, Where is my bag: a bandit over a decade of bots

Boooooooooow joined "to learn some reinforce learning knowledge", and the writeup is a diary of six phases, most of them failures. The final agent in one line: "multi-armed bandit with list of rpscontest agents + 1-step & 2-steps ahead transformed agents + dirichlet distribution."

Picture twenty pundits predicting a slightly unfair coin. Every round you play one pundit's call but *score all of them*, and come to trust the ones right against *this* opponent. That is a [multi-armed bandit](/blog/machine-learning/recommendation-systems/bandits-and-the-exploration-exploitation-tradeoff), and its dilemma is [exploring versus exploiting](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension). The RPS twist: once you see the opponent's move, you know what every arm would have scored, so dozens of arms adapt within a few dozen rounds.

### The arm pool and level-k

Phase I was a Markov-style predictor and hand-made "reactionary" ideas that failed. Phase II adopted ilialar's public bandit notebook and reached the top 5% by adding a "beater" for the strong public decision-tree bot. Phase III was the jump: a forum thread pointed to **rpscontest.com**, an RPS bot contest from years earlier, and a notebook by purplepuppy showed how to run its archived bots inside Kaggle.

![The 1st-place arm pool: 15 source bots in up to three level-k versions, 37 arms in total](/imgs/blogs/kaggle-rock-paper-scissors-solutions-4.webp)

The grid is the exact pool: two public Kaggle bots and thirteen rpscontest.com entries, 8 regular, 15 one-step-ahead and 14 two-steps-ahead versions, **37 arms**. Phase IV supplied the two principles, in the author's bold: "the agent should beat as much public agents as possible" and "a good agent cannot easily beat itself". If a public bot predicts rock, it plays paper; its **1-step-ahead** version assumes the opponent *is* that bot, expects paper, and plays scissors. The **2-steps-ahead** version beats the beater, so "the regular agent beats my 2-steps-ahead agent" closes the cycle in the inset: level-k reasoning, the idea [emergent multi-agent play](/blog/machine-learning/reinforcement-learning/emergent-behaviour-and-multi-agent-games) discovers through training, written by hand.

Phase IV also holds a bug every ensemble builder should know: the pool "didn't perform well" until the author found that "the input action for each agent was wrong". Each sub-agent must be told what the *ensemble* played, not what it proposed; 4th and 8th place implement the same fix.

### The selector: delete the if-else, sample instead

Phase V made the winner. Arm selection had grown into "many if-else statements"; the author replaced them with a Beta distribution per agent, which "dominated over all of my previous agents", then, on Georg Streich's forum suggestion, a **Dirichlet** over each arm's win, draw and loss counts. A deterministic selector is itself a pattern.

![Dirichlet sampling as the selector: overlapping intervals mean the best arm plays most of the time, not every time](/imgs/blogs/kaggle-rock-paper-scissors-solutions-5.webp)

Draw $\text{Dirichlet}(W+1, D+1, L+1)$ for every arm, take the win component, play the highest. That is Thompson sampling with three outcomes. In the illustrative numbers above, arm A (12 wins in 20) plays 70.4% of the time, arm B 26.0%, arm C 3.5%, arm D 0.2%. It adapts without thresholds (a losing arm's interval drops), and it leaks less: an opponent modelling your ensemble cannot know which arm you will follow, because you do not either until the sample is drawn.

### A toy you can run

An **illustrative toy**, not the team's code: four predictors in three rotations (12 arms), scored on a 60-round window, selected by Dirichlet sampling, on the real rules.

```python
# Illustrative toy: a Dirichlet-sampling bandit over a tiny pool of predictors.
# Not any team's code. Rules follow the Kaggle env: 1,000 rounds, win only if |diff| > 20.
import numpy as np

ROUNDS, THRESHOLD = 1000, 20
BEATS = lambda m: (m + 1) % 3          # 0=rock, 1=paper, 2=scissors

def outcome(a, b):                     # +1 if a beats b, -1 if b beats a, 0 on a tie
    return [0, 1, -1][(a - b) % 3]

# --- opponents: the "field" of exploitable public bots --------------------------
def op_random(rng, mine, theirs):  return int(rng.integers(3))
def op_cycler(rng, mine, theirs):  return len(theirs) % 3
def op_rock_heavy(rng, mine, theirs): return 0 if rng.random() < 0.5 else int(rng.integers(3))
def op_counter(rng, mine, theirs):     # beats my most frequent move
    return BEATS(int(np.bincount(mine, minlength=3).argmax())) if mine else int(rng.integers(3))

# --- predictors: each guesses the opponent's next move --------------------------
def pr_frequency(mine, theirs): return int(np.bincount(theirs, minlength=3).argmax())
def pr_repeat(mine, theirs):    return theirs[-1]
def pr_markov(mine, theirs):           # what did they play after their last move, last time?
    for i in range(len(theirs) - 2, -1, -1):
        if theirs[i] == theirs[-1]:
            return theirs[i + 1]
    return theirs[-1]
def pr_self(mine, theirs):             # assume they counter my most frequent move
    return BEATS(int(np.bincount(mine, minlength=3).argmax()))
PREDICTORS = [pr_frequency, pr_repeat, pr_markov, pr_self]

def dirichlet_bandit(rng, opponent, window=60):
    mine, theirs = [], []
    n_arms = len(PREDICTORS) * 3              # each predictor in 3 rotations (level-k)
    record = np.zeros((ROUNDS, n_arms), dtype=int)
    diff = 0
    for t in range(ROUNDS):
        if t < 2:
            proposals = rng.integers(3, size=n_arms)
        else:
            preds = [p(mine, theirs) for p in PREDICTORS]
            proposals = np.array([(BEATS(g) + k) % 3 for g in preds for k in range(3)])
            lo = max(0, t - window)
            counts = np.stack([(record[lo:t] == v).sum(0) for v in (1, 0, -1)], 1)
            p_win = np.array([rng.dirichlet(c + 1)[0] for c in counts])
        a = int(proposals[int(p_win.argmax())]) if t >= 2 else int(rng.integers(3))
        b = opponent(rng, mine, theirs)
        record[t] = [outcome(int(p), b) for p in proposals]   # every arm is scored
        diff += outcome(a, b)
        mine.append(a); theirs.append(b)
    return diff

def random_agent(rng, opponent):
    mine, theirs, diff = [], [], 0
    for t in range(ROUNDS):
        a, b = int(rng.integers(3)), opponent(rng, mine, theirs)
        diff += outcome(a, b); mine.append(a); theirs.append(b)
    return diff

rng = np.random.default_rng(7)
EPISODES = 40
print(f"{'opponent':<12}{'agent':<10}{'mean diff':>10}{'win':>6}{'draw':>6}{'loss':>6}")
for name, op in [("random", op_random), ("cycler", op_cycler),
                 ("rock-heavy", op_rock_heavy), ("counter", op_counter)]:
    for label, play in [("uniform", random_agent), ("bandit", dirichlet_bandit)]:
        d = np.array([play(rng, op) for _ in range(EPISODES)])
        print(f"{name:<12}{label:<10}{d.mean():>10.1f}{(d > THRESHOLD).mean():>6.0%}"
              f"{(abs(d) <= THRESHOLD).mean():>6.0%}{(d < -THRESHOLD).mean():>6.0%}")
```

Running it with `python3 -I` (40 matches per pairing, about 14 seconds on a laptop):

```console
opponent    agent      mean diff   win  draw  loss
random      uniform          5.0   22%   60%   18%
random      bandit          -0.6   18%   57%   25%
cycler      uniform         -3.2   18%   60%   22%
cycler      bandit         993.2  100%    0%    0%
rock-heavy  uniform         -1.7   15%   62%   22%
rock-heavy  bandit         482.1  100%    0%    0%
counter     uniform          2.3   25%   55%   20%
counter     bandit         992.4  100%    0%    0%
```

The uniform player sits near the exact 21/57/21 split against everyone. The bandit is no better than random against a random opponent and wins every match against the three patterned bots by hundreds of points. Against "counter", which targets the bandit's own most frequent move, the most-picked arm in five instrumented matches is `pr_self`, which assumes exactly that: put a model of the opponent modelling *you* into the pool, and the bandit finds it.

"LB is noisy", so a local benchmark carried the decisions: decision-tree and random-forest bots, Geometry, an earlier strong submission and "two episodes' logs that beat me in the past", about 3,000 games a day on an 8+ CPU EC2 instance. An agent "losing 2 games" was resubmitted unchanged: with 8 rated games a day, a resubmission buys a fresh draw of the rating noise.

## 2nd place, Georg Streich: two windows and an evil twin

The short post includes full code. The ensemble was "the top 50 agents from rpscontest.com and some strong agents people posted on here" plus "an evil twin agent for every one of those".

![Evil twin: the same bot reads the swapped history, predicts what the opponent would play against us, and we beat that](/imgs/blogs/kaggle-rock-paper-scissors-solutions-14.webp)

The twin is the same bot fed *our* moves as if they were the opponent's, so it predicts what the opponent would play in our shoes; we play the move that beats it. It is the 2nd-place spelling of "a good agent cannot easily beat itself", and 4th, 6th and 8th place built the same thing under other names. The selector should adapt fast, use more than "a handful of observations", and be random enough "that it does not expose detectable patterns".

![2nd place's two-stage selection: a 150-move window decides who is trustworthy, a random 3 to 6 move window decides who plays now](/imgs/blogs/kaggle-rock-paper-scissors-solutions-6.webp)

Every agent and twin is expanded into three rotations. **Stage 1** scores each candidate over the last 150 moves with a random draw, $\text{Uniform}(0, \max(0, p_{\text{win}} - p_{\text{lose}}))$, and keeps the top 7. **Stage 2** looks at the last 3 to 6 moves (the length drawn each turn), samples a Dirichlet on each survivor's outcomes, and plays the best. Randomness appears three times.

## 3rd, 7th and 9th: no writeup

Stas Sl (3rd, 1048.3), Charles-Eric (7th, 1013.9) and majimekun (9th, 1003.3) published nothing we could find. One clue about 3rd comes from the 6th-place post, below: its author saw Stas Sl winning many games "by over 950 points", and Stas Sl replied in that thread that he regretted submitting "anti-bots without proper obfuscation". Beyond that, the method is unknown.

## 4th place, Taaha Khan: the Hydra votes instead of choosing

"Hydra" pooled public Kaggle bots, classic archived bots (Greenberg, Iocaine Powder) and rpscontest entries, each with an inverse (twin) version, plus a random fallback. Ten meta-strategies (Beta, Dirichlet, epsilon-greedy, UCB with 0.98 decay, Gaussian Thompson sampling and five simpler scores) each rate every agent 0 to 1; the sum, 0 to 10, is that agent's vote weight. Picking the single best agent "gave one agent too much power and allowed it to be exploited".

![Hydra voting, illustrative: three agents' weighted votes build a distribution over the opponent's next move, then expected gains pick rock](/imgs/blogs/kaggle-rock-paper-scissors-solutions-10.webp)

Each vote lands on the move the agent expects the opponent to play (the move its own pick beats), so an agent scored 7.34 that picks rock adds 7.34 to scissors, the writeup's own example. Normalised, the votes are a forecast, and the agent plays the best expected gain:

$$
\text{gain}(a) = P(\text{opponent plays the move } a \text{ beats}) - P(\text{opponent plays the move that beats } a),
$$

because the plain argmax "was observed to not be optimal" (the 12th-place section shows why). One more detail is worth copying: random numbers come from `secrets.SystemRandom`. The author had published a [notebook on cracking random number generators](https://www.kaggle.com/taahakhan/rps-cracking-random-number-generators); the attack failed, but he still treated the standard generator's seed as attack surface. The final agent was "over 2000 lines"; the [repo](https://github.com/taaha-khan/rock-paper-scissors) holds a slightly adapted version.

## 5th place, mike h: a pattern matcher with a defence cycle

The simplest documented top-five entry. Pattern detectors find the most recent repeat of the last one or two rounds, partial matches, and the same on our own moves, plus rotations in case the opponent has "gone meta", and "meta meta". Patterns are scored with decay and an unusual reward, **+2 win, -1 draw, -1 loss**, because "a draw means you still got it wrong"; a pattern wrong twice in a row is gated out, the rest vote.

![5th place's defence schedule, illustrative: 140-turn defence bands with the minus rotation on about half the turns, separated by attack windows of at least 30 turns](/imgs/blogs/kaggle-rock-paper-scissors-solutions-11.webp)

On a random half of the turns the agent played the "minus rotation" of its selected move, "aiming for a draw and to confuse the opponent". Against weak bots, beaten by hundreds anyway, that costs little; against anyone modelling you, it scrambles the signal. After 140 turns the defence switched off for at least 30 turns to grab points, then returned.

## 6th place, TAKE MY ENERGY: anti-bots and a +60 cap

The 6th-place author (handle returnofsputnik) lost one day to Stas Sl by over 100 points, studied his games, and saw many won "by over 950 points". The insight: most public bots were "totally deterministic", so an **anti-bot** can predict them perfectly: "use your output as their input, then defeat what you expect them to output". The final agent was 50 public bots and 50 anti-bots, about 7,000 lines, each graded over the last 40 rounds, with the hand drawn at random from the score-weighted proposals converted to expected gains, Pr(win) - Pr(lose).

![Anti-bot against a deterministic bot, illustrative: uncapped it wins by about 950; capped, it switches to random at +60 and still banks the same rated win](/imgs/blogs/kaggle-rock-paper-scissors-solutions-12.webp)

The second idea is concealment. A +950 margin tells anyone reading replays what you are doing, and the rating ignores margins anyway. So at +60 the agent switched to random play: the win is locked (below +60 the anti-bot resumes), and the evidence stops accumulating. The author also skipped RL on purpose, reasoning that RL converges toward the equilibrium, "and we already know why this is not the best approach". He tried ten refinements (random openings, meta rotations, cooldowns, Dirichlet weighting); a late probability-output variant would have finished 9th. The [notebook](https://www.kaggle.com/returnofsputnik/votesprob-ensv2-40-sm4-nwin-nlos-gain-loss) holds the agent.

## 8th place, じゃんけんぽん太: reloaded modules and a weighted pick

The author (handle enukuro) first trained a network to imitate top players, which "completly failed", then built on [Going meta with Kumoko](https://www.kaggle.com/chankhavu/going-meta-with-kumoko). The contribution is engineering: archived bots are scripts built on globals, so two copies collide. The fix reads each bot's source, appends a `set_output` function that overwrites its record of what *we* played, and saves it under two module names: the bot and its mirror.

![Score-weighted pick, illustrative: negative scores clip to zero and the rest become pick probabilities, so the best arm plays most often, not always](/imgs/blogs/kaggle-rock-paper-scissors-solutions-13.webp)

Selection is the simplest randomised selector in the top ten: clip each arm's score (the rule from Daniel Lawrence's rpscontest bots) at zero and draw an arm in proportion. A three-state switch adds defence after a losing run (beat our own choice, then pure random, then normal), which the author is "not sure" helped. His middle-period agents all dropped after the public [RPS Geometry](https://www.kaggle.com/superant/rps-geometry-silver-rank-by-minimal-logic) bot appeared; the agent that finished 8th was an old one. The [notebook](https://www.kaggle.com/enukuro/rps-8th-place-solution) has it.

## 10th place, John TerMaat: layered multi-window counting

"Extremely simple strategies", each with two counter-strategies, over an n-gram tree of the match history. The interest is in scoring them.

![FollowupTree, illustrative: the strategy just missed three times; in its own record, three misses were followed by a hit 3 times out of 4](/imgs/blogs/kaggle-rock-paper-scissors-solutions-15.webp)

**Search a strategy's own record** (the `FollowupTree` class): after three misses, do not just count losses; look up what happened the previous times it missed three in a row. Some strategies recover, some keep missing.

![Multi-window counting on an illustrative record: the same 30 rounds give 20%, 40% or 60% hit rate depending on the window](/imgs/blogs/kaggle-rock-paper-scissors-solutions-9.webp)

**Multi-window counting:** the same record reads 20%, 40% or 60% depending on the window, and the right window depends on how fast this opponent adapts. So each (strategy, window scheme) pair becomes a new strategy, and the machinery is applied again, layer on layer: "better equipped to evade detection" but "more prone to random fluctuation". Windows were tuned offline by replaying past episodes against a deliberately slow agent that scored many more windows. His meta-lesson: "vastly different experiments" beat small incremental changes. [Notebook](https://www.kaggle.com/johntermaat/layered-multi-window-counting-agent).

## 12th place, Kazuo Watanabe: LightGBM retrained inside the match

The best-placed trained model, 85 points behind 1st, also learns online. Four LightGBM predictors train on the last 50 rounds of the current match, predicting the opponent's or our own next move from the last 2 or 3 rounds; each is played three ways, giving 12 weighted strategies. A **confirm** threshold plays random when the forecast is flat, such as [0.30, 0.35, 0.35]; a **safety** threshold handles a confident but split one.

![Argmax counter versus expected gain: against a predicted 45/50/5 split, countering the favourite earns +0.05, paper earns +0.40](/imgs/blogs/kaggle-rock-paper-scissors-solutions-8.webp)

Forecast rock 45%, paper 50%, scissors 5%. Countering the favourite (scissors) wins 50% and loses 45%: +0.05 a round. Paper wins 45%, draws 50%, loses 5%: +0.40, eight times better. That is the 4th and 6th place gain formula. [Notebook](https://www.kaggle.com/watanabekazuo/12th-place-solution-lightgbm-model).

## Every other writeup, by approach

**Bandits over archived bots, the winners' shape.** 14th, All We Can Do Is Pray ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/all-we-can-do-is-pray-14th-place-solution)): a fixed version of ilialar's bandit over about 20 rpscontest agents and their anti-agents, Beta then Dirichlet, step size 4, decay 1/1.05. 17th, Panos ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/panos-perseverance-17th-place-and-takeaways)): the RPS dojo plus ilialar's bandit, carried by five submissions a day, almost 400 in total. 22nd, Nick John ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/nick-john-22nd-place-solution-the-rps-gambit)): 16 rpscontest strategies plus their 16 mirrors, scored by five performance lists. 36th, WXYZ ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/wxyz-36th-place-solution)): Iocaine Powder plus two random-flavoured bots, score decay and random play at regular intervals.

**Meta layers.** 20th, Kar Ham ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/kar-ham-simple-steady-silver-20th)): "iterated iocaine", applying the Iocaine meta-predictor to itself; ensembles of the third iterate scored best, while the 500th "failed miserably". 21st, neibyr ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/neibyr-21st-place-solution-neibyr)): each agent spawns sub-agents that play as or against the opponent, with lags and shifts. 31st, Tony Robinson ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/217561)): counting n-grams wrapped in rotation layers; his 1024-unit LSTMs were "probably a waste of time". 37th, Lucas Schnack ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/217110)): of everything tried, including Thompson sampling, Dirichlet and LSTMs, plain argmax won: the top three policies blended 0.7/0.2/0.1, under a selector-selector over decay settings.

**Learned models and Geometry variants.** 15th, Dominique Nocito ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/dominique-nocito-15th-place-solution-don-t-test-at)): fit as many Extra Trees as 950 ms allows each move, then sample from their averaged probabilities. 28th, James McGuigan ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/james-mcguigan-28th-place-solution-silver-multi-st)): a decision tree on the last 9 moves with random play two-thirds of the time, one of 23 public notebooks. 66th, John Mitchell ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/john-mitchell-the-voyage-to-67th-place)): random forests, then a "Geometry Ratchet" that twists one degree per lost hand. 113th, Riga Data Science Club ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/riga-data-science-club-bronze-scissors-or-long-pat)): a modified Geometry bot, after Markov chains, Naive Bayes, LSTMs and a CNN on history images that only beat simple bots. Unranked, a [self-playing Transformer](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/224020) proof of concept.

**Evolution and baselines.** 11th, glazed ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/217171)): an evolved finite-state machine, published as a notebook. 74th, Harald Ludwig ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/harald-ludwig-my-first-medal-75th-place-with-the-h)): a genetic algorithm over a 59,049-entry table keyed on the opponent's last 10 moves (${3^{10}}$). James McGuigan's secondary agents, scored but not his final rank: [statistical prediction](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221979) (894.1), where weighted-random play scored *worse* than pure random, and an [RNG seed search](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221988) (875.0) with an inconclusive result. Three posts' titles give preliminary ranks (67th, 75th, 115th); we use the final leaderboard.

## Learned models versus online bandits

No deep RL solution has a documented top-10 finish; 6th place rejected RL on principle and 8th abandoned its imitation network. Every top agent learns inside the match; the question is *where* learning lives. A model trained offline learns the average opponent; a bandit, or a model retrained every round, learns this one.

| Approach | Where it learns | Best documented rank |
| --- | --- | --- |
| Bandit or vote over hand-written bots | Online, per match | 1st, 2nd, 4th, 6th, 8th |
| Pattern matching with voting | Online, per match | 5th |
| Gradient boosting or trees | Online refits | 12th, 15th |
| Deep RL self-play | Offline | Not ranked |

## What did not work

| Tried | Who | What happened |
| --- | --- | --- |
| Many if-else rules to pick an arm | 1st | A Beta distribution "dominated" them |
| Occasional random "defensive noise" | 4th | "just increased noise in games" |
| Playing randomly when far behind | 4th | Killed late comebacks |
| Every shifted variant of every agent | 4th | Too many arms; the distribution "became noisy" |
| Most common past pattern, not most recent | 5th | Worse: other bots relied "on most recent match" |
| Network imitating top players | 8th | "completly failed" |

Random noise hurt 4th while a defensive rotation helped 5th: a random move is wasted, a minus rotation of a considered move still aims for a draw. And every-variant was too noisy for 4th while 1st chose rotations per bot and 2nd pruned to 7 candidates first. Arms are cheap only if the selector can afford them.

## Lessons that transfer

1. **Model the field, not the game.** The game was solved before the start; the ladder rewarded beating the submissions you meet. Public notebooks preview your opponents.
2. **Mine prior art.** 1st, 2nd, 4th, 6th and 8th imported archived bots. Look for the last time someone ran this tournament.
3. **Put yourself in the pool.** Beaters, evil twins and anti-bots are hand-built self-play, the reason RL leagues keep [frozen copies of past selves](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago).
4. **Randomise the selector, and pick by expected gain.** A deterministic meta-policy is a pattern, and the argmax counter is not the best move.
5. **Aim your randomness, and hide your edge.** A minus rotation or a +60 cap costs little; raw noise costs a lot.
6. **Respect the rating noise.** Build a local arena from the bots that beat you, and wire each sub-agent to the action actually played.

Two siblings in this wave, *Santa 2020: The Candy Cane Contest* and *Google Research Football*, show the other ways 2020-21 broke: replays letting a supervised model beat RL, and deep RL finally winning.

## References

Dates, team counts and the final leaderboard come from Kaggle's competition and leaderboard API.

**Competition**

- [Rock Paper Scissors, overview](https://www.kaggle.com/competitions/rock-paper-scissors)
- [Organisers' recap (222022)](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/222022)
- [Community list of top solutions (221631)](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221631)

**Writeups by rank (25)**

- 1st, Where is my bag: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/where-is-my-bag-1st-place-solution-where-is-my-bag) ([thread](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221502))
- 2nd, Georg Streich: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/georg-streich-2nd-place-solution) ([thread](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221506))
- 3rd Stas Sl, 7th Charles-Eric, 9th majimekun: no writeup
- 4th, Taaha Khan: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/taaha-khan-4th-place-solution-taaha-khan) ([thread](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/217046))
- 5th, mike h: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/mike-h-5th-place-solution) ([thread](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/222178))
- 6th, つ ◕_◕ ༽つTAKE MY ENERGY ༼ つ ◕_◕ ༽つ: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221494)
- 8th, じゃんけんぽん太: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/8th-place-solution) ([thread](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221500))
- 10th, John TerMaat: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/john-termaat-10th-place-layered-multi-window-count) ([thread](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221512))
- 11th, glazed: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/217171)
- 12th, Kazuo Watanabe: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/kazuo-watanabe-12th-place-solution-lightgbm-model) ([thread](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221519))
- 14th, All We Can Do Is Pray: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/all-we-can-do-is-pray-14th-place-solution)
- 15th, Dominique Nocito: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/dominique-nocito-15th-place-solution-don-t-test-at)
- 17th, Panos: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/panos-perseverance-17th-place-and-takeaways)
- 20th, Kar Ham: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/kar-ham-simple-steady-silver-20th)
- 21st, neibyr: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/neibyr-21st-place-solution-neibyr)
- 22nd, Nick John: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/nick-john-22nd-place-solution-the-rps-gambit)
- 28th, James McGuigan: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/james-mcguigan-28th-place-solution-silver-multi-st)
- 31st, Tony Robinson: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/217561)
- 36th, WXYZ: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/wxyz-36th-place-solution)
- 37th, Lucas Schnack: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/217110)
- 66th, John Mitchell: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/john-mitchell-the-voyage-to-67th-place)
- 74th, Harald Ludwig: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/harald-ludwig-my-first-medal-75th-place-with-the-h)
- 113th, Riga Data Science Club: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/riga-data-science-club-bronze-scissors-or-long-pat)
- James McGuigan, secondary agents: [statistical prediction](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221979), [RNG seed search](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221988)
- Unranked, self-playing Transformer: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/224020)

**Code and notebooks**

- [Taaha Khan, rock-paper-scissors (GitHub)](https://github.com/taaha-khan/rock-paper-scissors)
- [Taaha Khan, cracking random number generators](https://www.kaggle.com/taahakhan/rps-cracking-random-number-generators)
- [returnofsputnik, 6th place agent](https://www.kaggle.com/returnofsputnik/votesprob-ensv2-40-sm4-nwin-nlos-gain-loss)
- [enukuro, 8th place agent](https://www.kaggle.com/enukuro/rps-8th-place-solution)
- [John TerMaat, layered multi-window counting agent](https://www.kaggle.com/johntermaat/layered-multi-window-counting-agent)
- [glazed, evolved finite state machine](https://www.kaggle.com/glazed/survivor-bias-evolved-finite-state-machine)
- [Kazuo Watanabe, 12th place LightGBM agent](https://www.kaggle.com/watanabekazuo/12th-place-solution-lightgbm-model)
- Notebook-only entries from the community list, no forum writeup: [38th, hit-and-run with sliding trees](https://www.kaggle.com/ollyattwood/hit-and-run-with-sliding-trees-top-3-silver), [39th, high-performance RPS dojo](https://www.kaggle.com/elvenmonk/high-performance-rps-dojo)

**Public bots referenced**

- [Going meta with Kumoko (chankhavu)](https://www.kaggle.com/chankhavu/going-meta-with-kumoko)
- [RPS Geometry (superant)](https://www.kaggle.com/superant/rps-geometry-silver-rank-by-minimal-logic)
