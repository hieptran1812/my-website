---
title: "Kaggle Rock, Paper, Scissors: why no Nash equilibrium wins a ladder of exploitable bots"
date: "2026-12-03"
publishDate: "2026-12-03"
description: "A synthesis of the top writeups from Kaggle's Rock, Paper, Scissors simulation (1,662 teams): why the unbeatable random strategy only draws, how the winner ran a Dirichlet-sampling bandit over 37 arms built from decade-old rpscontest.com bots and their level-k beaters, how 2nd to 5th place hid their own patterns, and what transfers to any game where the opponent is the whole problem."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "rock-paper-scissors", "multi-armed-bandit", "opponent-modelling", "thompson-sampling", "ensembles"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 18
---

> **TL;DR.** Kaggle's Rock, Paper, Scissors simulation (November 2, 2020 to February 1, 2021, final games through February 8) drew **1,662 teams**, the largest simulation field Kaggle had run. Each match was 1,000 throws against one opponent, and a match counted as a win only if you finished more than 20 points ahead. Uniform random play, the Nash equilibrium, cannot be beaten and cannot climb: it draws most matches against everyone. The winner, **Where is my bag** (Boooooooooow), scored 1076.9 with a **multi-armed bandit over a pool of hand-written predictor bots**, most of them imported from the decade-old rpscontest.com, each also wrapped in "1-step-ahead" and "2-steps-ahead" beater versions, with arms chosen by **Dirichlet sampling** instead of if-else rules. Places 2, 4 and 5 converged on the same shape. No deep RL agent has a documented top-10 finish. **The lesson:** when the opponent pool is the real environment, model the field, and keep your own selection rule random enough that nobody can model you back.

![Approach strip with Rules lit: Rock, Paper, Scissors was won by a bandit choosing among hand-written predictor bots](/imgs/blogs/kaggle-rock-paper-scissors-solutions-1.webp)

The strip above is the series frame from the orientation post, *How Kaggle simulation competitions work*: five families of approach, one lit per competition. Rock, Paper, Scissors lights **Rules**, with an asterisk. The winning agents did learn, but online, inside a single match, with a bandit picking among predictors that people wrote by hand years earlier. No network was involved in the top five. The game has three actions and a solved equilibrium; everything that decided the leaderboard was about the *other players*.

## The game in 60 seconds

Two agents throw rock, paper or scissors at the same time. Paper beats rock, rock beats scissors, scissors beats paper; equal throws tie. A match is **1,000 rounds**. After each round your agent sees exactly one new fact: the opponent's last move (plus the step counter). It has **1 second per move**, 61 seconds on the first so you can load a big ensemble, and a submission can be up to 100 MB.

![Game card: the rock, paper, scissors cycle, the 3x3 payoff matrix, and the episode rules annotated](/imgs/blogs/kaggle-rock-paper-scissors-solutions-2.webp)

The episode rule at the bottom of the card is what shapes strategy. The environment keeps a running score (+1 for a won round, -1 for a lost one) and declares the match a win only if the final difference exceeds a threshold, `tieRewardThreshold = 20` in the environment config. The rules page phrases it as "Best of 1000 rounds wins the match". Otherwise it is a draw, and the leaderboard does not care about margins: Kaggle's skill rating (every submission starts at $\mu_0 = 600$ and plays about 8 episodes a day) moves on win, draw or loss only.

As a Markov decision process the game is almost empty: the state is the move history, the action is one of three, the reward arrives once at the end. The transition dynamics are *the opponent's policy*, which changes every match. In [multi-agent RL](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) terms the environment is nothing but non-stationarity.

The final board had **1,662 teams, 1,814 competitors and 48,236 submissions**, for Kaggle merchandise and medals. The organisers' recap called it "the most popular Kaggle simulation to date"; the Halite IV, Football and Lux S1 fields were all between 1,138 and 1,178 teams.

## What made it hard: the Nash trap

Game theory hands you the answer in one line. The unique [Nash equilibrium](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl) of rock, paper, scissors is to play each move with probability ${1/3}$. Against that strategy every opponent's expected score is exactly zero. You cannot be exploited.

You also cannot win. Each round against a uniform player is +1, 0 or -1 with probability ${1/3}$ each, whatever the opponent does, so the final difference after 1,000 rounds has mean 0 and variance ${1000 \cdot 2/3 \approx 667}$, a standard deviation of 25.8 points. The threshold of 20 is less than one standard deviation.

![Exact distribution of the final score difference for a uniformly random player: 57.3% of matches fall in the draw band](/imgs/blogs/kaggle-rock-paper-scissors-solutions-3.webp)

The bell above is the exact distribution, computed by convolving the per-round outcome 1,000 times. **57.3% of matches end in a draw, 21.4% in a win, 21.4% in a loss**, against every opponent on the ladder, the best bot and the worst. A rating system that updates on wins and losses will park that agent near the middle of the field forever. The arrow off to the right is the other half of the story: a toy bandit (built later in this post) facing a bot that throws rock about two-thirds of the time finishes around +482, close to the best possible +500. Those matches are never close to the threshold.

The equilibrium is a floor, not a ceiling, and the ceiling is set by how exploitable the other teams are. The 1st-place author: "I don't really like the idea of random (or Nash equilibrium) agent." Public notebooks were full of simple deterministic bots (decision trees, frequency counters, pattern matchers), and those bots are the environment.

The trap has a second jaw: any agent that exploits patterns *has* patterns, and a smarter opponent can predict your prediction. So the real problem is a two-sided budget:

| Pressure | What it pushes you toward | What it costs |
| --- | --- | --- |
| Beat the many exploitable bots | Strong, fast-adapting predictors | Your play becomes predictable |
| Survive the few strong bots | Randomness in your own choices | You win fewer easy matches |
| Noisy rating, ~8 games a day | Robustness over peak strength | Slow, expensive evaluation |

Everything in the top writeups is an answer to the first two rows at once.

## The scorecard

Final private leaderboard, families in the series' terms. Scores are the skill ratings at the close; the gap from 1st to 5th is 60 points.

| Rank | Team | Score | Family | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | Where is my bag (Boooooooooow) | 1076.9 | Rules: bandit over hand-written bots | Pool of rpscontest.com and Kaggle bots, each with 1-step and 2-steps-ahead beaters; arms chosen by Dirichlet sampling | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/where-is-my-bag-1st-place-solution-where-is-my-bag) |
| 2 | Georg Streich | 1052.6 | Rules: ensemble + randomised selection | Top 50 rpscontest.com agents plus strong Kaggle bots, each with an "evil twin"; two-stage selection with sampled scores | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/georg-streich-2nd-place-solution) |
| 3 | Stas Sl | 1048.3 | Unknown | No writeup found | no writeup |
| 4 | Taaha Khan | 1021.0 | Rules: ensemble + weighted bandit vote ("Hydra") | Ten meta-strategies score every agent; agents vote; play the action with the best expected gain | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/taaha-khan-4th-place-solution-taaha-khan), [repo](https://github.com/taaha-khan/rock-paper-scissors) |
| 5 | mike h | 1016.9 | Rules: pattern matching + defence | History pattern detectors with "meta" and "meta-meta" rotations, decayed scoring, voting, and a defensive rotation on half the turns | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/mike-h-5th-place-solution) |
| 12 | Kazuo Watanabe | 992.0 | Supervised ML (LightGBM) | Best-placed writeup built on a trained model | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/kazuo-watanabe-12th-place-solution-lightgbm-model) |

The four documented top writeups are one architecture in different clothes: a library of predictors, a scoring rule, and a randomised way to pick among them. The 3rd-place team never published, so we do not know what Stas Sl ran.

## The winning solution, explained

Boooooooooow joined on November 6, 2020, "to learn some reinforce learning knowledge", and the writeup is a diary of six phases, most of them failures. The final agent compresses to one line from the post: "multi-armed bandit with list of rpscontest agents + 1-step & 2-steps ahead transformed agents + dirichlet distribution." Let us take that apart from the outside in.

### Intuition: a panel of pundits and a skeptical editor

Picture twenty pundits predicting a coin that is not quite fair, each with a theory ("it repeats", "it alternates", "it copies us"). Every round you play one pundit's call but *score all of them* against what happened, and you come to trust the ones who keep being right against *this* opponent. That is a [multi-armed bandit](/blog/machine-learning/recommendation-systems/bandits-and-the-exploration-exploitation-tradeoff): each pundit is an arm, the payout is whether its call would have won, and the dilemma is the classic one between [exploring and exploiting](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension).

The RPS twist is that scoring is free for every arm: once you see the opponent's move, you know what every pundit's call would have scored. That is closer to full-information online learning, which is why dozens of arms can still adapt within a few dozen rounds.

### The arm pool: import a decade of prior art

The journey section of the writeup reads like a lesson plan. Phase I was a Markov-style predictor plus hand-made "reactionary, counter-reactionary" ideas that did not perform. Phase II adopted a public multi-armed bandit notebook (by ilialar) and reached the top 5% by adding a "beater" for the strong public decision-tree bot. Phase III was the jump: a forum thread pointed to **rpscontest.com**, an RPS bot contest from years earlier, and a notebook by purplepuppy showed how to run its archived bots inside Kaggle.

![The 1st-place arm pool: 15 source bots in up to three level-k versions, 37 arms in total](/imgs/blogs/kaggle-rock-paper-scissors-solutions-4.webp)

The grid is the exact pool from the writeup: two public Kaggle bots and thirteen archived rpscontest.com entries. Columns: 8 regular, 15 one-step-ahead, 14 two-steps-ahead, **37 arms**. The one-step column is full: every source bot is present as its own beater, while fewer than half appear as themselves.

### Level-k: beat the bots, then beat yourself

Phase IV produced the two principles that the whole solution hangs on, in the author's bold:

1. "To achieve a higher rank, the agent should beat as much public agents as possible."
2. "A good agent cannot easily beat itself."

The first explains the one-step-ahead column. If a public bot predicts rock, it plays paper; its **1-step-ahead** version assumes the opponent *is* that bot, expects paper, and plays scissors. Popular public notebooks are on the ladder, so the beater wins.

The second explains the two-steps-ahead column: a strong opponent will model *you*, so the pool also holds a version that beats the beater. The author described the resulting loop: "the 1-step-ahead agent beats my regular agent; the 2-steps-ahead agent beats my 1-step ahead agent; the regular agent beats my 2-steps-ahead agent." That cycle is the inset of the grid, and it is level-k reasoning, the idea [emergent multi-agent play](/blog/machine-learning/reinforcement-learning/emergent-behaviour-and-multi-agent-games) discovers through training, written down by hand: each level is the previous move shifted one step around the cycle.

Phase IV also holds a bug every ensemble builder should know. The enhanced pool "didn't perform well" until the author found that "the input action for each agent was wrong": each sub-agent must be told what the *ensemble* played, not what it proposed. The 4th-place writeup implements the same fix in every agent class, calling it "a bit of a paranoid addition".

### The selector: delete the if-else, sample instead

Phase V made the winner. Arm selection had grown into "many if-else statements"; the author deleted them all for a Beta distribution per agent, and "surprisingly, it dominated over all of my previous agents". Following a forum suggestion from Georg Streich (later 2nd), the Beta became a **Dirichlet** over each arm's win, draw and loss counts. Why would sampling beat hand-tuned rules? Because a deterministic selector is itself a pattern.

![Dirichlet sampling as the selector: overlapping intervals mean the best arm plays most of the time, not every time](/imgs/blogs/kaggle-rock-paper-scissors-solutions-5.webp)

Each arm has counts of how its proposals would have fared: wins, draws, losses. Draw a sample from $\text{Dirichlet}(W+1, D+1, L+1)$ for every arm, take the win component, and play the arm with the highest sample. That is Thompson sampling with a three-outcome likelihood. In the illustrative numbers above, arm A (12 wins in 20) plays 70.4% of the time, arm B (10 wins) 26.0%, arm C 3.5%, arm D 0.2%. The intervals overlap, so the choice is *mostly* the leader and *sometimes* the runner-up. Two good things follow:

- **It adapts without thresholds.** When an arm starts losing, its interval drops and it stops being picked, with no hand-set cut-off to tune or to be gamed.
- **It leaks less.** An opponent who models your ensemble cannot know which arm you will follow this round, because you do not know either until the sample is drawn.

Phase VI stacked two bandits (agents and strategies), which did well until the public Geometry bot appeared; the final submission is the Phase V design.

### A toy you can run

Here is a baby version of the idea. It is an **illustrative toy**, not the team's code: four simple predictors, each in three rotations (12 arms), scored on a 60-round window, selected by Dirichlet sampling, played against four kinds of opponent on the real rules (1,000 rounds, win only above +20).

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

The uniform player sits near the exact 21/57/21 split against everyone. The bandit is no better than random against a random opponent and wins every match against the three patterned bots by hundreds of points. The "counter" opponent is the interesting row: it targets the bandit's own most frequent move. Instrumenting five of those matches, the most-picked arm is `pr_self`, which assumes exactly that, sharing the load with history predictors that pick up the counter-bot's resulting cycle. That is principle 2 in twelve lines: put a model of the opponent modelling *you* into the pool, and the bandit will find it when it matters.

### Evaluation on a noisy ladder

"LB is noisy", the author wrote, so a local benchmark carried the decisions: decision-tree and random-forest bots, rpscontest entry #4, Geometry, an earlier strong submission, and "two episodes' logs that beat me in the past". It ran on an EC2 instance with 8+ CPUs, 20 games per benchmark, "~3000 games per day". Each day the top one or two candidates were submitted, and an agent "losing 2 games" was resubmitted unchanged: with about 8 rated games a day and margins ignored, a resubmission buys a fresh draw of the rating noise.

## Runners-up and the best contrasting approach

### 2nd place, Georg Streich: two windows and an evil twin

Georg Streich's short post includes full code, the most reproducible writeup of the competition. The ensemble was "the top 50 agents from rpscontest.com and some strong agents people posted on here", naming memory patterns v7, the Geometry bot and a multi-armed bandit v32, plus "an evil twin agent for every one of those". The evil twin feeds the agent *our* last move as if it were the opponent's, so it predicts what the opponent would play in our shoes: the 2nd-place spelling of "a good agent cannot easily beat itself".

The writeup lists three properties a selection strategy should have: fast adaptation; decisions based on more than "a handful of observations", "because the matches are so random"; and enough randomness "that it does not expose detectable patterns in the underlying agents". The code satisfies all three with two stages.

![2nd place's two-stage selection: a 150-move window decides who is trustworthy, a random 3 to 6 move window decides who plays now](/imgs/blogs/kaggle-rock-paper-scissors-solutions-6.webp)

Every agent and every twin is expanded into its three rotations (the code stacks `(predictions + i) % 3` for `i` in 0, 1, 2), so the pool already contains the beaters. **Stage 1** scores every candidate over the last 150 moves with a random draw, $\text{Uniform}(0, \max(0, p_{\text{win}} - p_{\text{lose}}))$, and keeps the top 7, the "inner circle". **Stage 2** looks at only the last 3 to 6 moves (the window length itself is drawn at random each turn), samples a Dirichlet on each survivor's win, draw and loss counts, and plays the single best (the zoomed strip in the figure shows illustrative outcomes for one candidate). Randomness appears three times: the stage-1 score, the stage-2 window, and the Dirichlet sample. "Quite a few other more complicated strategies" were tried; this one worked best.

### 3rd place: unknown

Stas Sl (1048.3) published no writeup that we or the organisers' recap could find. The method is unknown.

### 4th place, Taaha Khan: the Hydra votes instead of choosing

Taaha Khan's "Hydra" (cut off one head, two grow back) pooled public Kaggle bots, classic archived bots (Greenberg, Iocaine Powder) and rpscontest entries, each with an inverse version, plus a random fallback. The selector is distinctive: ten meta-strategies (Beta, Dirichlet, epsilon-greedy, UCB with 0.98 decay, Gaussian Thompson sampling and five simpler scores) each rate every agent 0 to 1, the ratings are summed to 0 to 10, and every agent **votes** for its action with that weight. The votes become a distribution over the opponent's next move, and the agent plays the best expected gain rather than the argmax:

$$
\text{gain}(a) = P(\text{opponent plays the move } a \text{ beats}) - P(\text{opponent plays the move that beats } a).
$$

Voting was deliberate: picking the single best agent "gave one agent too much power and allowed it to be exploited". The final agent was "over 2000 lines" (about 70 KB); the public repo holds a slightly adapted version.

### 5th place, mike h: a pattern matcher with a defence cycle

mike h's agent is the simplest documented top-five entry and the most explicit about defence. Pattern detectors find the most recent repeat of the last one or two rounds, partial matches, and the same on our own moves, then add rotations of all of them in case the opponent has "gone meta", and another rotation for "meta meta". Patterns are scored with decay, and with an unusual reward: **+2 for a win, -1 for a draw, -1 for a loss**, because "a draw means you still got it wrong". A pattern wrong for the last two games is gated out; the rest vote.

The defence is the part to copy. On a random half of the turns the agent played the "minus rotation" of its selected move, "aiming for a draw and to confuse the opponent". That costs little against weak bots, beaten by hundreds of points anyway, and scrambles anyone modelling you. After 140 turns the defence switched off for at least 30 turns to grab a burst of points, then returned for another 140. (Our source notes summarised this as "random play on half the turns"; the writeup is more precise, and we follow it.)

### The best contrasting approach: learned models

The best-placed writeup built on a trained model is Kazuo Watanabe's LightGBM agent at **12th (992.0)**, 85 points behind 1st. No deep RL solution has a documented top-10 finish; a self-playing Transformer was a forum proof of concept that never ranked. Every top agent learns, inside each match; the verdict is about *where* learning lives. A model trained offline learns the average opponent; a bandit learns this one.

| Approach | Where it learns | Best documented rank |
| --- | --- | --- |
| Bandit over hand-written bots | Online, per match | 1st, 2nd, 4th |
| Pattern matching with voting | Online, per match | 5th |
| Supervised gradient boosting | Offline features, online history | 12th |
| Deep RL self-play | Offline | Not ranked |

## What did not work (from the writeups)

The failure lists are as useful as the solutions, because they all point the same way: complexity and determinism lose, randomised simplicity wins.

| Tried | Who | What happened |
| --- | --- | --- |
| Reactionary and counter-reactionary hand rules | 1st | "none of them performed well on LB" |
| Many if-else rules to pick an arm | 1st | Replaced by a Beta distribution, which "dominated over all of my previous agents" |
| Tuning bandit decay and reward | 1st | "the score didn't change too much" |
| Two stacked bandits (agents and strategies) | 1st | Strong until the public Geometry bot appeared; could not be adapted to beat it |
| Occasional random moves as "defensive noise" | 4th | "just increased noise in games" |
| Picking the single best agent | 4th | Let one agent be exploited; replaced with weighted voting |
| Playing randomly when far behind (score below -15) | 4th | Killed late comebacks |
| Every shifted variant of every agent | 4th | Too many arms; the distribution "became noisy" |
| Matching the most common past pattern, not the most recent | 5th | Worse, because "lots of other bots were relying heavily on most recent match" |

Two apparent contradictions resolve on inspection. Random noise hurt 4th while a defensive rotation helped 5th: a random move is wasted, a minus rotation of a considered move still aims for a draw. And 4th found every shifted variant too noisy while 1st and 2nd used rotations heavily: 1st chose rotations per bot (the grid has gaps), and 2nd prunes to 7 candidates before the noisy short-window choice. Arms are cheap only if the selector can afford them.

## Lessons that transfer

1. **Model the field, not the game.** The game was solved before the start; the ladder rewarded beating the submissions you actually meet. Public notebooks are a preview of your opponents.
2. **Mine prior art.** 1st, 2nd and 4th all imported archived rpscontest.com bots. Search for the last time someone ran this tournament.
3. **Put yourself in the pool.** Level-k beaters and evil twins are hand-built self-play: your agent should face a version of itself trying to exploit it. It is the same reason RL leagues keep [frozen copies of past selves](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago) as opponents.
4. **Randomise the selector, not just the moves.** If-else to Beta to Dirichlet was the 1st-place breakthrough; 2nd randomised three parts of its selection. A deterministic meta-policy is a pattern.
5. **Aim your randomness.** mike h's structured defence helped; Taaha Khan's random noise hurt.
6. **Respect the rating noise.** A ±20 draw band, margin-blind ratings and about 8 games a day measure your agent slowly. Build a local arena from the bots that beat you.

### If you enter a competition like this

- Compute what the equilibrium scores under the episode rules. If it mostly draws, the competition is about exploitation.
- Collect every public and archived bot; run a local round-robin on the exact rules.
- Wrap each predictor in beater versions, and model your own tendencies.
- Select arms by Thompson-style sampling over outcome counts, with windows short enough to adapt within a match.
- Feed each sub-agent the action the ensemble actually played, and test that wiring.
- Benchmark candidates on replays that beat you before spending a submission.

Two siblings in this wave, *Santa 2020: The Candy Cane Contest* and *Google Research Football*, show the other ways 2020-21 broke: replays letting a supervised model beat RL, and deep RL finally winning.

## References

Dates, team counts and the final leaderboard come from Kaggle's competition and leaderboard API.

**Competition**

- [Rock Paper Scissors, overview](https://www.kaggle.com/competitions/rock-paper-scissors)
- [Organisers' recap and writeup list (222022)](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/222022)

**Writeups by rank**

- 1st, Where is my bag: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/where-is-my-bag-1st-place-solution-where-is-my-bag) ([original thread](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221502))
- 2nd, Georg Streich: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/georg-streich-2nd-place-solution) ([original thread](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221506))
- 4th, Taaha Khan: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/taaha-khan-4th-place-solution-taaha-khan) ([original thread](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/217046))
- 5th, mike h: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/mike-h-5th-place-solution) ([original thread](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/222178))
- 12th, Kazuo Watanabe (LightGBM): [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/kazuo-watanabe-12th-place-solution-lightgbm-model)
- Unranked, self-playing Transformer proof of concept: [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/224020)

**Code**

- [Taaha Khan, rock-paper-scissors (GitHub)](https://github.com/taaha-khan/rock-paper-scissors)
