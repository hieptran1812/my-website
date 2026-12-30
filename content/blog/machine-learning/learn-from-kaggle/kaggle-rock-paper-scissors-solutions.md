---
title: "Kaggle Rock, Paper, Scissors: why no Nash equilibrium wins a ladder of exploitable bots"
date: "2026-12-03"
publishDate: "2026-12-03"
description: "A deep read of Kaggle's Rock, Paper, Scissors simulation (1,662 teams): why the unbeatable random strategy only draws, how the winner's 37-arm bandit works and what its published ablation shows, how 3rd place re-ranked 3,500 archived bots, what the code of 2nd, 4th, 6th, 8th, 10th and 12th really does, how much of the leaderboard was luck, and what transfers to any game where the opponent is the whole problem."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "rock-paper-scissors", "multi-armed-bandit", "opponent-modelling", "thompson-sampling", "ensembles"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 49
---

> **TL;DR.** Kaggle's Rock, Paper, Scissors simulation (opened November 2, 2020, submissions closed February 1, 2021, results final about three weeks later) drew **1,662 teams**, the largest simulation field Kaggle had run. A match was 1,000 throws, and it counted as a win only if you finished more than 20 points ahead. Uniform random play, the Nash equilibrium, cannot be beaten and cannot climb: it draws most matches against everyone. The winner, **Where is my bag** (Boooooooooow), scored 1076.9 with a **multi-armed bandit over 37 hand-written predictor bots**, most imported from the decade-old rpscontest.com, each paired with versions that beat it, and an arm chosen by **sampling win rate minus loss rate from a Dirichlet**. Eight of the top ten described their agents, and all eight run the same shape: many cheap predictors, one of which models *you*, plus a scorer. Only 3rd place used a neural network, a two-layer one, and its author doubted it mattered. **The lesson:** when the opponent pool is the environment, model the field first. Selectors were nearly interchangeable, and identical copies of one agent spread over 327 rating points, so read every small gap on this board as noise.

![Approach strip with Rules lit: Rock, Paper, Scissors was won by a bandit choosing among hand-written predictor bots](/imgs/blogs/kaggle-rock-paper-scissors-solutions-1.webp)

The strip is the series frame from *How Kaggle simulation competitions work*: five families, one lit per competition. Rock, Paper, Scissors lights **Rules**, with an asterisk. The winners did learn, but online, inside one match, with a bandit picking among predictors people wrote years earlier. The one network in the top five, a small two-layer one at 3rd place, chose among bots and did not play the game itself.

## The game in 60 seconds

Two agents throw rock, paper or scissors at the same time; paper beats rock, rock beats scissors, scissors beats paper. A match is **1,000 rounds**. After each round your agent sees one new fact: the opponent's last move. The [rules](https://www.kaggle.com/competitions/rock-paper-scissors) allow **1 second per move** (61 seconds on the first, enough to load a big ensemble) and up to 100 MB of submission.

![Game card: the rock, paper, scissors cycle, the 3x3 payoff matrix, and the episode rules annotated](/imgs/blogs/kaggle-rock-paper-scissors-solutions-2.webp)

The episode rule on the card shapes everything. The environment keeps a running score (+1 per won round, -1 per lost one) and declares a win only if the final difference exceeds `tieRewardThreshold = 20`; otherwise the match is a draw. Kaggle's skill rating (every submission starts at $\mu_0 = 600$) moves on win, draw or loss, never on margin. The rules promised about 8 episodes a day per submission; near the end, Stas Sl [measured 4 to 5](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/202556).

As a Markov decision process the game is almost empty: the state is the history, the action one of three, the reward arrives once. The transition dynamics are *the opponent's policy*, which changes every match; in [multi-agent RL](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) terms the environment is pure non-stationarity. The final board had **1,662 teams, 1,814 competitors and 48,236 submissions**; the [organisers' recap](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/222022) called it "the most popular Kaggle simulation to date".

## What made it hard: the Nash trap

The unique [Nash equilibrium](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl) is to play each move with probability ${1/3}$. Against it every opponent's expected score is zero: you cannot be exploited. You also cannot win. Each round is +1, 0 or -1 with probability ${1/3}$ each, so the final difference has mean 0 and variance ${1000 \cdot 2/3 \approx 667}$, a standard deviation of 25.8 points. The threshold of 20 is less than one standard deviation.

![Exact distribution of the final score difference for a uniformly random player: 57.3% of matches fall in the draw band](/imgs/blogs/kaggle-rock-paper-scissors-solutions-3.webp)

Convolving the per-round outcome 1,000 times gives the exact bell: **57.3% draws, 21.4% wins, 21.4% losses**, against the best bot and the worst alike. A win/loss rating parks that agent mid-field forever. The arrow on the right is the other half: the toy bandit built later in this post, facing a bot that throws rock about two-thirds of the time, finishes around +482 of a possible +500.

The curve also says how much skill is enough. An agent that wins just 5 more rounds than it loses per 100 turns those odds into 87% wins, 12% draws and 0.3% losses; at 8 per 100 it wins 99%. Beyond that, extra margin buys nothing. A tiny, reliable edge against *many* opponents beats a huge edge against a few, which is why the top teams kept adding opponents to their pools.

So the ceiling is set by how exploitable the other teams are. Public notebooks were full of deterministic bots (decision trees, frequency counters, pattern matchers), and those bots *are* the environment. The trap has a second jaw: any agent that exploits patterns *has* patterns, and a smarter opponent can predict your prediction.

| Pressure | Pushes you toward | Costs |
| --- | --- | --- |
| Beat the many exploitable bots | Strong, fast-adapting predictors | Your play becomes predictable |
| Survive the few strong bots | Randomness in your own choices | Fewer easy wins |
| Noisy rating, a few games a day | Robustness over peak strength | Slow evaluation |

Every top writeup answers the first two rows at once.

## The scorecard

Final private leaderboard; the gap from 1st to 5th is 60 points.

| Rank | Team | Score | Key idea | Source |
| --- | --- | --- | --- | --- |
| 1 | Where is my bag (Boooooooooow) | 1076.9 | 37 arms: archived bots plus level-k beaters; Dirichlet sampling | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/where-is-my-bag-1st-place-solution-where-is-my-bag) |
| 2 | Georg Streich | 1052.6 | Top 50 rpscontest.com bots with evil twins; two-stage sampled selection | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/georg-streich-2nd-place-solution) |
| 3 | Stas Sl | 1048.3 | 3,500 archived bots re-ranked; best ones plus anti-bots; small dense net or bandit on top | [comment thread](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221494) |
| 4 | Taaha Khan | 1021.0 | Ten meta-strategies weight agent votes; best expected gain | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/taaha-khan-4th-place-solution-taaha-khan), [repo](https://github.com/taaha-khan/rock-paper-scissors) |
| 5 | mike h | 1016.9 | Pattern detectors with meta rotations; defence on half the turns | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/mike-h-5th-place-solution) |
| 6 | つ ◕_◕ ༽つTAKE MY ENERGY ༼ つ ◕_◕ ༽つ | 1013.9 | 50 public bots plus 50 anti-bots; go random once +60 ahead | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221494) |
| 7 | Charles-Eric | 1013.9 | Unknown | no writeup |
| 8 | じゃんけんぽん太 (enukuro) | 1008.6 | Archived bots and mirrors; score-weighted random pick | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/8th-place-solution) |
| 9 | majimekun | 1003.3 | Unknown | no writeup |
| 10 | John TerMaat | 1001.4 | 243 simple n-gram guesses scored under many windows | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/john-termaat-10th-place-layered-multi-window-count) |
| 12 | Kazuo Watanabe | 992.0 | Best-placed trained model (LightGBM) | [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/kazuo-watanabe-12th-place-solution-lightgbm-model) |

The 6th-place post is not linked from the leaderboard but appears in the community's [list of top solutions](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221631), and 3rd place's account sits in the comments below it. Across all ranks we found **26 solution writeups**, and all 26 are covered: the seven top-ten posts in full, together with 3rd place's thread, and the other nineteen in 12th place's section and in a roundup grouped by approach.

## Who used what: the technique matrix

![Technique matrix for the nine documented agents in the top 12: every one models itself, eight of nine use short, decayed or multiple windows, only two have a trained net or booster at the core](/imgs/blogs/kaggle-rock-paper-scissors-solutions-16.webp)

Read it by rows. One technique is universal: **modelling yourself** (evil twin, mirror, anti-bot, beater, own-move patterns), nine of nine. **Scoring over a short, decayed or multiple window** follows with eight. Together they answer "beat the field without becoming a pattern". The rows that look like headline machinery are thinner: Beta or Dirichlet sampling appears in three agents, a trained model at the core in two. An open cell means the material does not mention the technique; a question mark means it is ambiguous. For 4th, 6th, 8th, 10th and 12th we also checked the published code.

The windows themselves vary by a factor of 200, which is a finding in itself:

![Log-scale bars of how many past rounds each selector uses: 2nd place combines 150 rounds with 3 to 6, 8th effectively uses 4 to 5, 10th uses windows from 1 to 900](/imgs/blogs/kaggle-rock-paper-scissors-solutions-25.webp)

Fixed windows are plotted as they are. For the two decayed scores the bar shows how many recent rounds hold 90% of the weight: 47 for 4th place's Beta score, which divides its counts by 1.05 every round, and 4.5 for 8th place's decay of 0.6. The 10th-place dots collect every window in the notebook, up to the 500 and 900 used in its final layer.

8th place reacts to roughly the last five rounds and 6th to the last 40, and they finished five points apart. There was no single right memory length. 2nd place combined a long and a short one, and 10th place searched over many, and those two are the designs that do not depend on guessing it.

## 1st place, Where is my bag: a bandit over a decade of bots

Boooooooooow joined "to learn some reinforce learning knowledge", and the writeup is a diary of six phases, most of them failures. The final agent in one line: "multi-armed bandit with list of rpscontest agents + 1-step & 2-steps ahead transformed agents + dirichlet distribution."

Picture twenty pundits predicting a slightly unfair coin. Every round you play one pundit's call but *score all of them*, and come to trust the ones right against *this* opponent. That is a [multi-armed bandit](/blog/machine-learning/recommendation-systems/bandits-and-the-exploration-exploitation-tradeoff), and its dilemma is [exploring versus exploiting](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension). The RPS twist: once you see the opponent's move, you know what every arm would have scored, so dozens of arms can be ranked within a few dozen rounds. Strictly speaking there is no exploration cost at all. The only reasons left to randomise are noise in the scores and an opponent who is watching.

### The six phases

| Phase | What changed | Result the author reports |
| --- | --- | --- |
| I | A Markov-style predictor plus "reactionary" and "counter-reactionary" ideas | None did well |
| II | Own bandit modelled on ilialar's notebook; a beater for the public decision tree | Top 5% |
| III | rpscontest.com bots added as arms | Score "again improved" |
| IV | 1-step and 2-steps-ahead versions of the archived bots | Failed, then improved after a bug fix |
| V | If-else arm selection deleted; Beta sampling, later Dirichlet | "dominated over all of my previous agents" |
| VI | Two stacked bandits, one for agents and one for strategies | Good until the public Geometry bot appeared |

Two rows deserve attention. In Phase II the author "spent a lot of time tuning decay rate and reward" of the bandit and "the score didn't change too much", while adding one well-aimed arm moved the agent into the top 5%. And the final winner came from Phase V, not from the more elaborate Phase VI. New *information* in the pool paid; more machinery on top of the same information did not.

### The arm pool and level-k

Phase III was the first jump: a forum thread pointed to **rpscontest.com**, an RPS bot contest from years earlier, and a [notebook by purplepuppy](https://www.kaggle.com/purplepuppy/running-rpscontest-bots) (Daniel Lawrence Lu, who wrote several of the strongest archived bots) showed how to run its bots inside Kaggle.

![The winner's pool as a dot grid of 8 regular, 15 one-step and 14 two-steps arms, beside the six-step metastrategy ring with the three used versions filled in](/imgs/blogs/kaggle-rock-paper-scissors-solutions-17.webp)

The grid is the exact pool of the top submission: two public Kaggle bots and thirteen rpscontest.com entries, 8 regular, 15 one-step-ahead and 14 two-steps-ahead versions, **37 arms**. Phase IV supplied the two principles, in the author's bold: "the agent should beat as much public agents as possible" and "a good agent cannot easily beat itself".

The three versions work like this. Suppose a public bot, handed our history, would play paper against us:

- **1-step ahead** assumes the opponent *is* that bot. It runs the bot from the opponent's seat, expects paper, and plays scissors.
- **2-steps ahead** assumes the opponent is running the 1-step version of the bot against *us*. It takes the regular bot's move and rotates it by two, which beats the beater.
- **Regular** just plays the bot, for opponents the bot can read.

Look at which cells are empty. Every one of the 15 bots has a beater, but only 8 are trusted to play in their own right. The decision tree is in the pool *only* as a beater: the author did not think it was a good predictor of strangers, but knew the ladder was full of copies of it. The pool is a list of opponents first and a list of predictors second.

Is it really a closed cycle, as the writeup's diagram draws it ("the regular agent beats my 2-steps-ahead agent")? In the comments, 3rd-placed Stas Sl argued that it is not. Lu's [essay on RPS algorithms](https://daniel.lawrence.lu/blog/2011-01-01-rock-paper-scissors-algorithms/) lists **six** metastrategies per bot, named P0, P'0, P1, P'1, P2 and P'2, each built to beat the one before. The winner's regular, 1-step and 2-steps versions are P0, P'0 and P1. Only the outer ring of all six closes; the winner's three are "just a straight line", which makes the agent a level-2 player. The question is easy to test on a toy: one history matcher, played in all six versions against itself.

```python
# Illustrative toy: one history-matching predictor played in its six metastrategies.
# Not any team's code. Moves are 0=rock, 1=paper, 2=scissors, and m+1 beats m.
ROUNDS = 1000
NAMES = ["P0", "P'0", "P1", "P'1", "P2", "P'2"]

def predict(hist):
    """hist = [(their move, my move), ...]; guess their next move by longest match."""
    n = len(hist)
    for length in range(min(6, n - 1), 0, -1):
        tail = hist[n - length:]
        for i in range(n - length - 1, -1, -1):          # most recent match first
            if hist[i:i + length] == tail:
                return hist[i + length][0]
    return 0                                             # no match yet: guess rock

def move(meta, mine, theirs):
    """meta 0..5 = P0, P'0, P1, P'1, P2, P'2."""
    if meta % 2 == 0:                                    # P: predict them, beat it
        base = predict(list(zip(theirs, mine))) + 1
    else:                                                # P': what would P0 play in their seat? beat it
        base = predict(list(zip(mine, theirs))) + 1 + 1
    return (base + 2 * (meta // 2)) % 3                  # each level up: rotate by two

def play(a, b):
    x, y, diff = [], [], 0
    for _ in range(ROUNDS):
        mx, my = move(a, x, y), move(b, y, x)
        diff += [0, 1, -1][(mx - my) % 3]
        x.append(mx); y.append(my)
    return diff

M = [[play(a, b) for b in range(6)] for a in range(6)]
print("row vs col " + "".join(f"{n:>7}" for n in NAMES))
for n, row in zip(NAMES, M):
    print(f"{n:<11}" + "".join(f"{v:>+7d}" for v in row))
```

```console
row vs col      P0    P'0     P1    P'1     P2    P'2
P0              +0  -1000   +495     +0   -500  +1000
P'0          +1000     +0  -1000     +7     +0     -7
P1            -495  +1000     +0  -1000   +495     +0
P'1             +0     -7  +1000     +0  -1000     +7
P2            +500     +0   -495  +1000     +0  -1000
P'2          -1000     +7     +0     -7  +1000     +0
```

![Heatmap of the six metastrategies: every neighbour on the ring is a 1,000-point win, while the winner's third edge, regular against two-steps, is only plus 495](/imgs/blogs/kaggle-rock-paper-scissors-solutions-20.webp)

Both are partly right. Every step along the six-ring is a perfect 1,000 to 0. Inside the winner's box, two of the three edges are perfect and the third, regular against 2-steps, is a side effect worth about half a point per round in this toy; with a different base bot it could be worth nothing. The practical reading is Stas Sl's: more levels protect you from deeper opponents but cost you against simple ones, because a level-k bot facing an unrelated bot is no better than random. The winner tried more versions and "they didn't perform well on LB". Level-2 was deep enough for this field. It is the reasoning that [emergent multi-agent play](/blog/machine-learning/reinforcement-learning/emergent-behaviour-and-multi-agent-games) discovers through training, written by hand.

Phase IV also holds a bug every ensemble builder should know: the pool "didn't perform well" until the author found that "the input action for each agent was wrong". Each sub-agent must be told what the *ensemble* played, not what it proposed. 2nd, 3rd, 4th, 6th and 8th place all describe or implement the same fix.

### The selector: delete the if-else, sample instead

By Phase V, arm selection had grown into "many if-else statements". The author replaced them with a Beta distribution per agent, then, on Georg Streich's forum suggestion, with a **Dirichlet** over each arm's wins, losses and draws. Asked in the comments how it works, the author posted the core (quoted with its comments trimmed):

```python
bandit_state = {                     # win, loss, tie reward for each agent
    'agent_1': [10, 5,  2],
    'agent_2': [5,  2, 10],
    'agent_3': [2,  5, 10]
}
p, actor_list = [], []
for k in bandit_state:
    probas = np.random.dirichlet((bandit_state[k][0], bandit_state[k][1], bandit_state[k][2]))
    proba  = probas[0] - probas[1]   # probability of win over loss
    p.append(0 if proba <= 0 else proba)
    actor_list.append(k)

returned_actor = actor_list[np.argmax(p)]
```

Line by line: each arm carries three running counts. `np.random.dirichlet` turns them into one *plausible* triple of win, loss and tie rates; an arm with little evidence gets widely scattered triples, an arm with a long record gets nearly the same one each time. The score is the sampled win rate **minus** the sampled loss rate, floored at zero. The arm with the highest score plays. That is Thompson sampling with three outcomes, and there is no threshold anywhere in it.

The subtraction matters more than the choice of distribution:

![Three illustrative arms: ranking by sampled win rate picks the break-even arm X 57.5% of the time, ranking by win minus loss picks arm Y 89.2% of the time](/imgs/blogs/kaggle-rock-paper-scissors-solutions-18.webp)

Arm X (10 wins, 1 draw, 9 losses) wins most often and is nearly worthless: it gains one point in 20 rounds. Arm Y (9, 10, 1) gains eight. A selector that ranks by win rate plays X 57.5% of the time; the winner's rule plays Y 89.2% of the time. A Beta distribution, which only knows wins and losses, throws the draws away; Streich's argument for the Dirichlet was that it "lets you incorporate more of the data you have". At the same time the rule never becomes fully predictable, because an opponent modelling the ensemble cannot know which arm you will follow until the sample is drawn, and neither can you.

### The ablation the winner published

The writeup embeds [a table of the five best submissions](https://bow-public.s3.us-east-2.amazonaws.com/image/RPS/solution2.jpg), all built on the same agent list. It is the closest thing to an ablation in the top three:

| Final score | Agent selector | Post-processing |
| --- | --- | --- |
| **1076.9** | Dirichlet over all arms | argmax |
| 1038.6 | Dirichlet over all arms | argmax, plus "conservative" |
| 1035.4 | Beta | argmax |
| 1033.9 | Dirichlet over the top 3 arms of each version | weighted random choice, plus "conservative" |
| 1026.9 | Dirichlet, two voting selectors, and one Dirichlet per version | a second Dirichlet that picks among those selectors |

"Conservative" means a 40% chance of playing `(action + 2) % 3` "when score is low enough", the same minus rotation that 5th place used as its main defence. Read naively, the table says the simplest configuration won by 38 points and that every addition cost something. Is that a real effect?

![Skill ratings on one axis: eleven identical copies of one agent spread over 326.6 points, wider than the gap between 1st and 10th place](/imgs/blogs/kaggle-rock-paper-scissors-solutions-19.webp)

Probably not one the table can prove. On February 11, Tony Robinson (31st) [posted the scores](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/202556) of 11 *identical* submissions: 776.8, 787.7, 792.9, 823.9, 828.3, 832.2, 875.4, 879.1, 892.7, 893.0 and 1103.4. One of them was leading the competition that day. Their standard deviation is 90 points, and still 44 if the lucky one is removed. A 38-point gap between two single submissions sits inside that noise. What the table does support is weaker and more useful: five quite different selectors over the same pool all finished between 1027 and 1077, so **the pool did most of the work and the selector only had to avoid ruining it**.

Other teams' numbers agree. On Beta versus Dirichlet, 4th place reported three pure-Dirichlet copies between 918.7 and 996.7 and a pure-Beta agent at 1028.4, while 14th found Dirichlet better on average and then finished with a Beta agent. Nobody has evidence that the distribution decided anything.

### A toy you can run

An **illustrative toy**, not the team's code: four predictors in three rotations (12 arms), scored on a 60-round window, selected by Dirichlet sampling, on the real rules. For brevity it ranks arms by the sampled win component alone, which is what 2nd place's final stage does; swap in win minus loss to get the winner's rule.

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

### Evaluation, volume and what failed

"LB is noisy", so a local benchmark carried the decisions: decision-tree and random-forest bots, one rpscontest entry, Geometry, an earlier strong submission and "two episodes' logs that beat me in the past", 20 games per benchmark, about 3,000 games a day on an EC2 instance with 8 or more CPUs. The best one or two candidates were submitted each afternoon. An agent "losing 2 games" was resubmitted unchanged, because a resubmission buys a fresh draw of the rating noise.

That last habit is part of the result. The team made **432 submissions**, against 295 for 2nd and 189 for 4th, and in robga's [list of the 100 best live agents](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/202556) of January 19 it held 17 places. Only the best submission counts, so many good entries mean many chances at a lucky streak.

What the author reports as failing: random play until an advantage appears (an opponent rated -7 beat it, after which every `random.randint(0,2)` was [removed from the code](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/201683)), more metastrategies, and any well-structured answer to the Geometry bot in the last two weeks. The writeup does not report inference time or memory.

**Assessment.** Four ingredients made this agent: archived bots, beaters of the bots the field was copying, a sampled selector, and hundreds of submissions. The pool carries most of the gain, because Phases II to IV each moved the score by adding arms and the published table shows selectors to be nearly interchangeable. The sampled selector's contribution is robustness: it replaced hand-tuned thresholds that the author could not maintain. The approach is cheap (no training, one desktop-class machine) but tied to a field of copied public bots. Put the same agent in a pool of strangers and its 15 beaters are dead weight. Compared with 2nd place, which threw in 50 bots and let a filter sort them out, this pool is small and curated; the 24-point gap between them says nothing about which is better. What transfers is the order of work: get the opponents' code, add its counters, then pick with the simplest randomised rule that uses all the outcomes.

## 2nd place, Georg Streich: two windows and an evil twin

The post is short and includes the full code. The ensemble was "the top 50 agents from rpscontest.com and some strong agents people posted on here" plus "an evil twin agent for every one of those".

![Evil twin: the same bot reads the swapped history, predicts what the opponent would play against us, and we beat that](/imgs/blogs/kaggle-rock-paper-scissors-solutions-14.webp)

The twin is the same bot fed *our* moves as if they were the opponent's, so it answers the question "if the opponent were running this bot against us, what would it throw?", and we play the move that beats that. It is the 2nd-place spelling of "a good agent cannot easily beat itself", and 3rd, 4th, 6th and 8th place built the same thing under other names. The selector should adapt fast, use more than "a handful of observations", and be random enough "that it does not expose detectable patterns".

![2nd place's two-stage selection: a 150-move window decides who is trustworthy, a random 3 to 6 move window decides who plays now](/imgs/blogs/kaggle-rock-paper-scissors-solutions-6.webp)

Every agent and twin is expanded into three rotations. **Stage 1** scores each candidate over the last 150 moves with a random draw, $\text{Uniform}(0, \max(0, p_{\text{win}} - p_{\text{lose}}))$, and keeps the top 7. **Stage 2** looks at the last 3 to 6 moves (the length drawn each turn), samples a Dirichlet on each survivor's outcomes, and plays the best. Randomness appears three times.

The writeup contains the whole agent. The selection is only this (forum code, lightly condensed):

```python
def select_best(history, predictions, w, scoring_func, k):
    w = min(history.shape[0], w)
    q = scoring_func(history[-w:], predictions[-w:])
    best = np.argpartition(q, -k)[-k:]
    return best

# every round: predictions holds one column per agent and per evil twin
candidates = np.hstack([(predictions[:n + 1] + i) % 3 for i in range(3)])
inner_circle = select_best(history[:n], candidates[:n], 150, score, 7)
candidates = candidates[:, inner_circle]
best = select_best(history[:n], candidates[:n], np.random.randint(3, 7), dirichlet, 1)[0]
action = int(candidates[-1, best])
```

`np.hstack` adds the rotations: column `i` is the same prediction shifted by 0, 1 or 2, so no beater has to be written by hand. The first `select_best` cuts everything to seven columns using the long window. The second runs on those seven with a window of 3, 4, 5 or 6 rounds (`randint(3, 7)` excludes 7). `score` and `dirichlet` are the two sampling rules above; the second returns the sampled *win* component only.

Count the candidates: 50 archived bots plus at least three named Kaggle bots, doubled by twins and tripled by rotations, gives more than 300 columns. With that many, some will look brilliant over five rounds by luck alone. The 150-round filter exists to remove them, and the author says so: the two stages "allowed me to have some weak bots in my ensemble without tanking my score", so that "I did not have to do a lot of evaluation of the underlying agents beforehand".

**Assessment.** This is the best ratio of result to effort in the top ten: under 150 lines plus other people's bots. The filter is the real contribution. It replaces the winner's manual curation, and it is why 2nd could take *every* rotation while 4th found the same expansion "too many agents to choose from". The post gives no ablation, only the remark that "quite a few other more complicated strategies" did worse, so the numbers 150, 7 and 3 to 6 should be read as one setting that worked. The pattern transfers to any large pool of weak forecasters: filter slowly on a long record, choose quickly on a short one.

## 3rd place, Stas Sl: 3,500 bots re-ranked, then their anti-bots

There is no separate writeup, and an earlier version of this post listed the method as unknown. It is not. Stas Sl described the agent in the [comments under the 6th-place post](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221494) ("so I don't need to create a separate topic for my solution"), and it is the most systematic piece of prior-art mining in the competition.

**Step 1: rebuild the ranking.** The author downloaded "all 3500+ bots from rpscontest.com (even from graveyard)", the graveyard being entries the old site had disqualified, some of them by mistake. The site's own ranking was hard to trust: some bots had played thousands of games, others hardly a hundred, in different years. So Stas Sl ran "a few millions of matches for a few days", about 1,000 games per bot, and computed a fresh win rate and rating. The top 50 was posted in the thread:

![Scatter of Stas Sl's local top 50 against their public rpscontest.com rank: the best bot had public rank 51, nine came from the graveyard](/imgs/blogs/kaggle-rock-paper-scissors-solutions-21.webp)

The two rankings barely agree. Only 15 of the local top 50 were in the site's top 50. The best bot, `zai_switch_markov1_ml`, had public rank 51 and won 79.5% of its 1,023 local matches; one entry came from public rank 423; nine came from the graveyard. Anyone importing "the top 50 from the leaderboard" was using a noticeably different list.

**Step 2: build anti-bots in bulk.** Most archived bots store their move in a variable called `output` and update their own history at the start of the next round. Overwriting `output` from outside therefore turns any of them into a component or an anti-bot without editing it. Some bots break under this treatment, and the test for that is neat: replay recorded games, force the moves from the replay, and compare. "If standalone bot performed well, but with forced actions it gives lower rewards - probably it requires manual modifications."

**Step 3: ensemble.** Pools of the top 50, 100, 200 and 300 bots were tried; for the largest the author "had to turn off garbage collector to avoid occasional timeouts". All six metastrategies were tried too, and two survived, the bot and its anti-bot, in roughly 80% of the submitted agents. The selector for the two best submissions (1040 and above) was a **small dense neural network with two layers**, fed by the ensemble. Its layer sizes, inputs and training data are not reported, and the author is cool about it: "just pretty basic MAB shows quite close results".

**Assessment.** The anti-bots carried this agent. It led the board for the early and middle competition by beating deterministic public bots almost every round, with wins "by over 950 points", until others noticed. The author's regret is about disclosure, not strength: submitting "anti-bots without proper obfuscation" taught 6th place and the winner to add anti-bots and then *anti*-anti-bots. The re-ranking step is the part to copy. A few days of compute replaced a noisy inherited ranking with one measured under the author's own conditions, which is worth doing with any public model zoo. The network is the least convincing part, by its author's own account. Compared with 2nd place, which used the site's top 50 as given, the extra care bought no visible rating difference (1048.3 against 1052.6).

## 7th and 9th: no writeup

Charles-Eric (7th, 1013.9, 343 submissions) and majimekun (9th, 1003.3, 107 submissions, a team of three) published nothing we could find on Kaggle, GitHub or the web. Their methods are unknown.

## 4th place, Taaha Khan: the Hydra votes instead of choosing

"Hydra" pooled 14 bots: public Kaggle entries (two decision trees, Memory Patterns, rfind, Geometry), the classic tournament winners Greenberg and Iocaine Powder, and rpscontest entries. Each has an inverse (twin) version, plus a random fallback. Ten meta-strategies (Beta, Dirichlet, epsilon-greedy, UCB with 0.98 decay, Gaussian Thompson sampling and five simpler scores) each rate every agent 0 to 1; the sum, 0 to 10, is that agent's vote weight. Picking the single best agent "gave one agent too much power and allowed it to be exploited".

![Hydra voting, illustrative: three agents' weighted votes build a distribution over the opponent's next move, then expected gains pick rock](/imgs/blogs/kaggle-rock-paper-scissors-solutions-10.webp)

Each vote lands on the move the agent expects the opponent to play (the move its own pick beats), so an agent scored 7.34 that picks rock adds 7.34 to scissors, the writeup's own example. Normalised, the votes are a forecast, and the agent plays the best expected gain:

$$
\text{gain}(a) = P(\text{opponent plays the move } a \text{ beats}) - P(\text{opponent plays the move that beats } a),
$$

because the plain argmax "was observed to not be optimal" (the 12th-place section shows why). The formula comes from Tony Robinson's thread [From prediction to action](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/208242), which also fed 6th place.

### What the repository shows

The [repo](https://github.com/taaha-khan/rock-paper-scissors) holds a slightly adapted version of the final agent, a single [2,088-line file](https://github.com/taaha-khan/rock-paper-scissors/blob/main/RockPaperScissors/hydra.py). It carries no licence, so here is its core as pseudocode in our words:

```python
# Paraphrase of Hydra's round loop, not the author's code.
for agent in agents:                               # 15 agents and their 15 inverses
    reward = {win: 1, draw: 0.5, loss: 0}[result_of(agent.last_proposal)]
    selector.update(agent, reward)                 # refreshes all ten meta-scores
    agent.overwrite_last_move(what_really_happened)
    agent.last_proposal = agent.step(own_view_of_the_game)

total = zeros(n_agents)
for meta in ten_meta_strategies:
    s = meta.scores()
    total += rescale(s, from_=(s.min(), s.max()), to=(-1, 1))   # worst -1, best +1

weights = total - total.min()                      # no agent votes negatively
forecast = ones(3)
for agent, w in zip(agents, weights):
    forecast[move_beaten_by(agent.last_proposal)] += w
gain = [forecast[beaten_by(a)] - forecast[beater_of(a)] for a in (R, P, S)]
play(argmax(gain))
```

The Beta score is the one with a short memory. In [hydra.py](https://github.com/taaha-khan/rock-paper-scissors/blob/main/RockPaperScissors/hydra.py) each agent's win and loss counts are divided by 1.05 every round before the new result is added with weight 3, so 90% of the weight sits in the last 47 rounds. The "Score-Beta" next to it never decays, which gives the vote one fast and one slow opinion of the same record. The random agent is an ordinary arm of the pool, there "as a fallback if all others are failing": it gains weight only when the real predictors lose it.

Two details differ from the picture the writeup paints. The repo rescales each meta-score to the range -1 to 1 rather than 0 to 1, although the later shift by the minimum makes that nearly equivalent. And the final step is a plain `argmax`: the only randomness left in the selection comes from the four meta-scores that are themselves samples (two Betas are drawn, plus Dirichlet and Gaussian). Hydra is much less random than the agents around it. Its protection is that 30 weighted votes are hard to reverse-engineer, not that it rolls dice.

One more precaution is worth knowing: random numbers come from `secrets.SystemRandom`. The author had published a [notebook on cracking random number generators](https://www.kaggle.com/taahakhan/rps-cracking-random-number-generators); the attack failed, but Khan still treated the standard generator's seed as attack surface.

### The local evidence

The repo also keeps the output of its evaluation arena, a round robin of the ensemble against its own members:

![Stacked bars of wins, draws and losses in the Hydra repo's local round robin: Hydra wins 50 of 56 matches, its best single member 22](/imgs/blogs/kaggle-rock-paper-scissors-solutions-22.webp)

Hydra wins 50 of 56 matches (89.3%). Its strongest member in the same table, a Centrifugal Bumblepuppy variant, wins 22. Greenberg and Iocaine Powder, which won the two academic tournaments around 2000, finish last with 6 and 4 wins. Most of the other bots were written later, by people who had read them. The table also shows the limit of local testing. Hydra knows these 14 bots from the inside, so a win rate near 90% measures how well it recognises its own members. The author noticed this: once changes all scored "above 80%", the arena "became less useful" and the ladder had to decide.

The numbers given in the comments are the nearest thing to an ablation of the selector: three pure-Dirichlet copies between 918.7 and 996.7, an older pure-Beta agent at 1028.4, and the combined vote at 1021.0. The author still prefers the vote. On those figures the vote is not shown to be better than a single Beta selector.

**Assessment.** Hydra's bet is averaging: ten imperfect scores and 30 imperfect agents, none of which can sink the result. That is a sound default when you cannot measure which selector is right, and with this ladder nobody could. The price is complexity (2,000 lines, "some of the messiest code that I have ever written") and many correlated votes. The author's own finding that inverse-rfind, the simplest agent, was "easily one of the most powerful" suggests that a smaller pool might have done as well. 189 submissions, the fewest of the top five, makes 4th place more impressive than the rating alone. The expected-gain step is the piece that transfers anywhere.

## 5th place, mike h: a pattern matcher with a defence cycle

The simplest documented top-five entry, and the only one with no imported bots. Pattern detectors find the most recent repeat of the last one or two rounds, partial matches, and the same on our own moves, plus rotations in case the opponent has "gone meta", and "meta meta". Patterns are scored with decay and an unusual reward, **+2 win, -1 draw, -1 loss**, because "a draw means you still got it wrong". A pattern wrong twice in a row is gated out. Those above a threshold and within 20% of the best score then vote.

The reward is stricter than it looks. A random predictor scores ${(2 - 1 - 1)/3 = 0}$ on average under both this rule and the usual +1, 0, -1. But a predictor that mostly *draws* hovers around zero under the usual rule and is punished here. A draw means the predictor is exactly one rotation off, so the points it loses go, in effect, to its rotated sibling in the same vote. This suits a pool that holds all three rotations; in a pool without them it would throw information away.

![5th place's defence schedule, illustrative: 140-turn defence bands with the minus rotation on about half the turns, separated by attack windows of at least 30 turns](/imgs/blogs/kaggle-rock-paper-scissors-solutions-11.webp)

On a random half of the turns the agent played the "minus rotation" of its selected move, "aiming for a draw and to confuse the opponent". After 140 turns the defence switched off for at least 30 turns to grab points, then returned. The arithmetic shows why it is a better defence than random play. Say our detector predicts rock, so our move is paper and its minus rotation is rock:

| What the opponent really does | Attack (paper) | Minus rotation (rock) | Half and half | Half attack, half random |
| --- | --- | --- | --- | --- |
| Plays rock, as predicted | +1 | 0 | +0.5 | +0.5 |
| Second-guesses us with scissors | -1 | +1 | **0** | -0.5 |
| Plays paper | 0 | -1 | -0.5 | 0 |

Against a weak bot, both defences halve the margin, which costs nothing: a margin of 400 is the same rated win as 800. Against an opponent that has cracked us, the coin flip between attack and minus rotation earns *zero* on average, where mixing in random moves still loses half a point per round. The weakness is the third row: an opponent who expects the minus rotation profits from it, which is a good reason to change rhythm.

**Assessment.** The writeup credits "my defence and pattern scoring" rather than the detectors, and that is plausible, since the detectors are textbook. It reports no ablation; the only tuning note is that 140 "seemed to do well" among the lengths tried. The entry shows that a decade of archived bots was helpful but not required. It is also the only top-five agent whose defence was designed for the strong opponents rather than the weak ones. The winner's "conservative" variant used the same rotation at 40% and scored 38 points lower than the version without it, a gap that, as we saw, noise can explain. The transferable idea is to defend with a *targeted* counter-move, computed from what a good opponent would believe about you.

## 6th place, TAKE MY ENERGY: anti-bots and a +60 cap

The 6th-place author (CoreyJamesLevinson, handle returnofsputnik) lost one day to Stas Sl by over 100 points, studied those games, and saw many won "by over 950 points". The insight: most public bots were "totally deterministic", so an **anti-bot** can predict them perfectly: "use your output as their input, then defeat what you expect them to output". The final agent was 50 public bots and 50 anti-bots, about 7,000 lines, each graded over the last 40 rounds, with the hand drawn at random from the score-weighted proposals converted to expected gains, Pr(win) - Pr(lose).

![Anti-bot against a deterministic bot, illustrative: uncapped it wins by about 950; capped, it switches to random at +60 and still banks the same rated win](/imgs/blogs/kaggle-rock-paper-scissors-solutions-12.webp)

The second idea is concealment. A +950 margin tells anyone reading replays what you are doing, and the rating ignores margins anyway. So at +60 the agent switched to random play, and resumed if the lead fell below 60.

### What the notebook shows

The [notebook](https://www.kaggle.com/returnofsputnik/votesprob-ensv2-40-sm4-nwin-nlos-gain-loss) is the full agent, and the voting step carries details the writeup skips. Condensed from the notebook (public Kaggle notebooks are released under Apache 2.0):

```python
if score >= 12 or len(hist) < 100:           # score = wins - losses over the last 40 rounds
    the_score = score * 1.0
    if 'rps_meta_fixed' in strat:
        the_score /= 3
    elif 'spinoza' in strat:
        the_score /= 2
    hand_votes[o] += the_score
# ... the same block for the anti-bot of this strategy ...

hand_votes = [max(1, j) for j in hand_votes]
hand_votes = hand_votes / np.sum(hand_votes)
pred = [hand_votes[1], hand_votes[2], hand_votes[0]]   # forecast of the opponent's move
gain = np.matmul(reward, pred)
gain = np.array([max(0.00001, j) for j in gain])
gain = gain / np.sum(gain)
true_output = int(np.random.choice([0, 1, 2], 1, p=gain)[0])
if score_so_far >= 60:
    true_output = secrets.choice([0, 1, 2])
```

- **The threshold.** After round 100, only a bot at least 12 points up over its last 40 rounds may vote. A useless predictor gets there 1.3% of the time by luck, so about one of the 100 arms votes by accident in a given round. That is a significance test in one line.
- **The family discount.** Nine of the 50 bots are variants of `rps_meta_fixed`, and each votes at a third of its score; the two `spinoza` bots vote at half. Without this, one idea copied nine times would outvote everything else.
- **The draw.** Moves with negative gain are floored to almost zero, and the final move is *sampled* in proportion to positive gain. 4th place computes the same gains and takes the maximum. When two moves look nearly equally good, 6th splits between them and stays unreadable.

How safe is the +60 cap? If the agent went random at +60 with 900 rounds left and never resumed, it would drop out of the win zone 5.3% of the time; with 500 left, 1.5%. Since it does resume below 60, the real risk is lower still.

### What was tried, and what is known about it

The author lists ten refinements: random opening throws, a meta rotation, 50% random play at -5, windows from 40 to 100, decay, voting among only the top 30% of bots, playing "win or tie", drop-switching, a five-round cooldown, and Sharpe-ratio or Dirichlet weights. They were submitted as variants, "hoping some would perform well", so the post does not say which helped. Two results are stated. A version in which each bot returns *probabilities* rather than a move, so that a barely confident bot casts a barely tilted vote, would have finished 9th. And agents that copied Stas Sl's replies to identical eight-round histories were only "okay", the best at 42nd, because "there isn't enough data".

The author also skipped RL on purpose, reasoning that RL converges toward the equilibrium, "and we already know why this is not the best approach". That holds for self-play. Training against a fixed population is another matter, as the section on learned models shows.

**Assessment.** Seven of this author's submissions would have won a gold medal, and that is stronger evidence than any single rating here: the design was reliable, not lucky. The anti-bots supply the strength, as they did for 3rd. The family discount is an underrated detail that no other top-ten writeup mentions, and it anticipates the portfolio idea from 32nd place described below. The cap is clever but its value is unproven; 4th place tried a +35 cap once and saw no gain. It is useful exactly when opponents read replays and adapt, and worthless otherwise.

## 8th place, じゃんけんぽん太: reloaded modules and a weighted pick

The author (handle enukuro) first trained a network to imitate top players, which "completly failed", then built on [Going meta with Kumoko](https://www.kaggle.com/chankhavu/going-meta-with-kumoko). The contribution is engineering: archived bots are scripts built on globals, so two copies collide. The fix reads each bot's source, appends a `set_output` function that overwrites its record of what *we* played, and saves it under two module names: the bot and its mirror.

![Score-weighted pick, illustrative: negative scores clip to zero and the rest become pick probabilities, so the best arm plays most often, not always](/imgs/blogs/kaggle-rock-paper-scissors-solutions-13.webp)

Selection is the simplest randomised selector in the top ten: clip each arm's score (the rule from Daniel Lawrence Lu's rpscontest bots) at zero and draw an arm in proportion.

The [notebook](https://www.kaggle.com/enukuro/rps-8th-place-solution) fills in the settings. The pool is tiny: **five bots** (Centrifugal Bumblepuppy 4, Memory Patterns 7, Are You a Lucker, a statistical predictor and a decision tree), their five mirrors, and a bot that plays the digits of pi. That is 11 arms, against 37 for the winner and 100 for 6th. The scoring, condensed (Apache 2.0):

```python
# decay, win_val, draw_val, lose_val, drop_prob, drop_draw, clip_zero
[0.60, 3.00, 0.00, -3.00, 0.00, False, False],   # each of the ten bots and mirrors
[0.30, 6.00, 0.00, -3.00, 0.00, False, True],    # the pi bot

best_index = random.choices(range(len(scores)),
                            weights=[max(0, score) for score in scores])[0]
```

With a decay of 0.6 a result loses half its weight in 1.4 rounds, and the last four or five rounds hold 90% of the score. So the arms are ranked almost entirely on a hot streak, and the proportional draw supplies the caution that the short memory lacks. The pi bot has its own rule and never goes negative, which makes it a natural fallback: when every real predictor is losing, the unpredictable arm is what remains.

A three-state switch adds defence. If the last 100 rounds sum to worse than -20, the agent spends about 20 rounds beating its own choice (and playing at random on half of them), then about 50 rounds fully random, then returns to normal. A random opponent would trip this only 0.6% of the time at any given moment, so it fires when somebody really has the agent figured out. The author is "not sure" it helped.

The middle-period agents all dropped after the public [RPS Geometry](https://www.kaggle.com/superant/rps-geometry-silver-rank-by-minimal-logic) bot appeared. The agent that finished 8th was an old one that had never reached 900 before the evaluation period.

**Assessment.** That last sentence is the honest summary, and the author says it himself: "I proved my luck". An agent below 900 for weeks that ends at 1008.6 is a reminder that late ratings measured the shifting pool as much as the agent. Still, the design is sensible, and it shows that 11 arms with mirrors can reach the same zone as 100. The module-rewriting trick solves the problem behind the winner's Phase IV bug mechanically, for any bot. It is the right tool whenever you must run several copies of stateful code you did not write.

## 10th place, John TerMaat: layered multi-window counting

"Extremely simple strategies", each with two counter-strategies, over an n-gram tree of the match history. The interest is in scoring them.

![FollowupTree, illustrative: the strategy just missed three times; in its own record, three misses were followed by a hit 3 times out of 4](/imgs/blogs/kaggle-rock-paper-scissors-solutions-15.webp)

**Search a strategy's own record** (the `FollowupTree` class): after three misses, do not just count losses; look up what happened the previous times it missed three in a row. Some strategies recover, some keep missing. The opponent that switches away whenever you win twice leaves exactly this kind of trace, and a plain average cannot see it.

![Multi-window counting on an illustrative record: the same 30 rounds give 20%, 40% or 60% hit rate depending on the window](/imgs/blogs/kaggle-rock-paper-scissors-solutions-9.webp)

**Multi-window counting:** the same record reads 20%, 40% or 60% depending on the window, and the right window depends on how fast this opponent adapts. So each (strategy, window scheme) pair becomes a new strategy, and the machinery is applied again, layer on layer.

The published [notebook](https://www.kaggle.com/johntermaat/layered-multi-window-counting-agent) gives the sizes:

![Three 9 by 9 grids of candidate moves, 243 in total, above the six window schemes that score each of them, from 1 to 300 rounds](/imgs/blogs/kaggle-rock-paper-scissors-solutions-23.webp)

Nine strategies, such as "beat what they usually play after this pattern" or "beat whoever expects my most frequent move", run on nine n-gram lengths (0 to 8 rounds) in three rotations: **243 candidate moves every round**. Each has its hit rate measured under six window schemes, and again under six more through its `FollowupTree`. The rest is a knockout:

```python
# Paraphrase of evaluate_records in the notebook, not the author's code.
direct   = [best_of_243(scheme) for scheme in six_schemes]            # 6 winners
followup = [best_of_243(scheme) for scheme in six_followup_schemes]   # 6 winners
finals   = [best_of(direct, s) for s in four_final_schemes]           # 4 finalists
finals  += [best_of(followup, s) for s in four_final_schemes]         # 4 more
move, hit_rate = best(finals, window=225)
if hit_rate < 0.38:                                                   # chance is 0.333
    move = random_move()
```

The final layer's four schemes are 900 rounds alone, 10 with 7, 500 with 50, and 1 to 5, all set in the same notebook. In a 1,000-round match a 900-round window is nearly the whole record, so the last comparison weighs lifetime form against the last few rounds.

The first 10 rounds are random. After that, the agent plays only when its best finalist has hit at least 38% of the time over the last 225 rounds, against 33.3% for guessing. Otherwise it plays uniformly at random. Layers, in the author's words, make it "better equipped to evade detection" but "prone to more random fluctuation".

Windows were tuned offline by replaying past episodes against a deliberately slow agent that scored many more windows, then keeping the ones with the best records. The meta-lesson: "vastly different experiments" beat small incremental changes.

A caution about sources: the notebook's own text calls this agent "not my strongest" (1016 at the time), and in a forum comment a week before the final results the author described it as a second best, overtaken by "an older, simpler agent". The writeup titled "10th Place" links this notebook, but the entry that scored 1001.4 may be the simpler one.

**Assessment.** This entry replaces everyone else's hand-picked window with a search over windows, which is the right response when you do not know how fast an opponent changes. Its weak point is selection from 243 candidates and a dozen scorers: the maximum of many noisy hit rates is always flattering, and the layered re-scoring is what keeps it honest. No ablation is given, and an "older, simpler agent" passing it is mild evidence against the extra layers. The `FollowupTree` idea is original in this field and travels well: treat a model's own hits and misses as a sequence to be predicted.

## 12th place, Kazuo Watanabe: LightGBM retrained inside the match

The best-placed agent built around a trained predictor, 85 points behind 1st, also learns online. Four LightGBM predictors train on the last 50 rounds of the current match, predicting the opponent's or our own next move from the last 2 or 3 rounds; each is played three ways, giving 12 weighted strategies plus a random one. A **confirm** threshold plays random when the forecast is flat, such as [0.30, 0.35, 0.35]; a **safety** threshold handles a confident but split one.

![Argmax counter versus expected gain: against a predicted 45/50/5 split, countering the favourite earns +0.05, paper earns +0.40](/imgs/blogs/kaggle-rock-paper-scissors-solutions-8.webp)

Forecast rock 45%, paper 50%, scissors 5%. Countering the favourite (scissors) wins 50% and loses 45%: +0.05 a round. Paper wins 45%, draws 50%, loses 5%: +0.40, eight times better. That is the 4th and 6th place gain formula, reached from the other side: find the move the opponent will *not* play, then play the only move it could have beaten.

The [notebook](https://www.kaggle.com/watanabekazuo/12th-place-solution-lightgbm-model) gives the thresholds, 0.50 and 0.15, which cut the space of forecasts into three regions:

![Triangle of all possible forecasts: blue corners where one move exceeds 50% and is countered, small orange safety bands, and a grey centre where the agent plays random](/imgs/blogs/kaggle-rock-paper-scissors-solutions-24.webp)

```python
if np.max(predicted_opponent_move_proba) > confirm_thr:          # 0.50: one clear favourite
    action = int((predicted_opponent_move + 1) % 3)              # counter it
elif np.min(predicted_opponent_move_proba) < safe_thr:           # 0.15: one move ruled out
    not_predicted_move = np.argmin(predicted_opponent_move_proba)
    action = int((not_predicted_move + 2) % 3)                   # cannot lose if it stays ruled out
else:
    action = random.randint(0, 2)
```

(Condensed from one of the four predictor branches, Apache 2.0.) The 45/50/5 example sits exactly on the border of the paper corner. The confirm test is a strict "greater than 0.50", so it fails, and the 5% on scissors triggers the safety rule. If scissors (2) is ruled out, the safe move is `(2 + 2) % 3 = 1`, paper, the only move that loses to nothing except scissors. The safety rule applies only to the four unrotated strategies.

The other settings: 10 boosting rounds, depth 6, learning rate 0.1, and strategy weights multiplied by 1.25 after a win and divided by 1.25 after a loss, with a 1.1 factor for the sibling strategy the result favoured. The strategy to use is drawn in proportion to its weight. The first 50 rounds are random.

A closer look suggests how small this model really is. LightGBM requires 20 samples per leaf by default, and the notebook does not change it. With 50 training rows, a tree can have at most two leaves. So "depth 6" never applies: each predictor is ten rounds of single-split stumps, close to a smoothed lookup table of recent patterns.

**Assessment.** What earned 12th place is less the booster than the decision layer around it. The confirm rule keeps the agent at the equilibrium when it knows nothing, and the safety rule harvests the cases where it knows only what will *not* happen. Neither needs LightGBM. The author tuned thresholds and rates daily and reports no ablation. As a template it transfers well: a weak calibrated forecaster, an abstain region, and a payoff-aware action rule.

## Every other writeup, by approach

**Bandits over archived bots, the winners' shape.** 14th, All We Can Do Is Pray ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/all-we-can-do-is-pray-14th-place-solution)): a fixed version of ilialar's bandit over about 20 rpscontest agents and their anti-agents, step size 4, decay 1/1.05. It is a useful counterweight to the winner: Dirichlet agents "worked better than Beta agents on average", yet they lost their gold positions in the last weeks and the older Beta agent is the one that finished. 17th, Panos ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/panos-perseverance-17th-place-and-takeaways)): the RPS dojo plus ilialar's bandit, carried by five submissions a day, 399 in total. In the early weeks Panos also flooded the ladder with random agents, estimating that 1 in 20 would streak into the top 10, until Kaggle changed the scoring. 22nd, Nick John ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/nick-john-22nd-place-solution-the-rps-gambit)): 16 rpscontest strategies plus their 16 mirrors, scored by five performance lists. 36th, WXYZ ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/wxyz-36th-place-solution)): Iocaine Powder plus two random-flavoured bots, score decay and random play at regular intervals.

**Meta layers.** 20th, Kar Ham ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/kar-ham-simple-steady-silver-20th)): "iterated iocaine" ([code](https://github.com/KarHam/iterioc/blob/main/iterioc.py)), applying the Iocaine meta-predictor to itself. Each iterate adds a level of second-guessing and beats the one below. Ensembles of the third iterate scored best, beyond the fifth "things got noisy", and the 500th "failed miserably". That is the same depth limit the winner and 3rd place ran into, found by a third route. 21st, neibyr ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/neibyr-21st-place-solution-neibyr)): each agent spawns sub-agents that play as or against the opponent, with lags and shifts. 31st, Tony Robinson ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/217561)): counting n-grams wrapped in rotation layers; two layers of 1024-unit LSTMs, trained on scraped episodes, were "probably a waste of time", and Robinson "never got reliable transfer" from supervised training to the leaderboard.

**37th, Lucas Schnack, in more detail.** The [writeup](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/217110) and [repository](https://github.com/0Zeta/RockPaperScissors) are among the best documented in the competition. Up to twelve policies are derived from each base policy (strict or stochastic, three rotations, own seat or opponent's seat). A selector blends the three best by decayed score with weights 0.7, 0.2 and 0.1, a second layer picks the selector's parameters, and a last layer decides when to play at random, "maybe the one with the biggest impact". It reports four results that the top ten do not:

| Change | Reported result |
| --- | --- |
| Argmax instead of voting, Thompson, Beta, Dirichlet, LSTM or CNN selectors | "one outperformed them all" on the ladder |
| Online-trained LSTMs as the scoring function | Up to 80 points better locally, *worse* on the leaderboard |
| Remove nearly all policies, keep Greenberg, Geometry and the counter policies | Even stronger than the full version on the ladder |
| Remove the stochastic base policies, which the ensemble "almost never" used | "a major decline in leaderboard performance" |

The third row fits the main story: once the *counters* are in, most of the original bots are noise. The second is a warning about local arenas. An evaluator that rewards fast adaptation to your own test bots can prefer the agent that is worse in the wild. The last row does not fit any tidy story, and the author does not pretend that it does. All four carry the usual caveat, since most agents were submitted only once, a choice listed under regrets.

**Portfolio weights.** 32nd, Stuck in Army ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/216358), by Seouk Jun Kim): treat every bot as a stock and its round-by-round score as a return, then vote with the weights of an optimised portfolio, high expected return and *low correlation* with the other bots. The author reports that it beat a Beta bandit "both in local testing and in the LB". The logic is strong. A pool of archived bots is full of near-copies, and a plain vote counts one idea ten times. 6th place handled the same problem by hand with its family discount. If one idea from outside the top ten deserves a second look, it is this one.

**Learned models and Geometry variants.** 15th, Dominique Nocito ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/dominique-nocito-15th-place-solution-don-t-test-at)): fit as many Extra Trees as 950 ms allows each move, then sample from their averaged probabilities. 28th, James McGuigan ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/james-mcguigan-28th-place-solution-silver-multi-st)): a decision tree on the last 9 moves with random play two-thirds of the time, one of 23 public notebooks. 66th, John Mitchell ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/john-mitchell-the-voyage-to-67th-place)): random forests, then a "Geometry Ratchet" that twists one degree per lost hand. 113th, Riga Data Science Club ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/riga-data-science-club-bronze-scissors-or-long-pat)): a modified Geometry bot, after Markov chains, Naive Bayes, LSTMs and a CNN on history images that only beat simple bots. 811th (788.5), Théo Boyer: a [self-playing Transformer](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/224020) reading the last moves, a proof of concept its author left untuned.

**Evolution and baselines.** 11th, glazed ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/217171)): an evolved finite-state machine, published as a [notebook](https://www.kaggle.com/glazed/survivor-bias-evolved-finite-state-machine) under the title "Survivor Bias". It led the board when posted, and the author warned of "a lot of luck". 74th, Harald Ludwig ([writeup](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/harald-ludwig-my-first-medal-75th-place-with-the-h)): a genetic algorithm over a 59,049-entry table keyed on the opponent's last 10 moves (${3^{10}}$). James McGuigan's secondary agents, scored but not the final rank: [statistical prediction](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221979) (894.1), where weighted-random play scored *worse* than pure random (best 802.1 over 12 submissions against 818.0 for one), and an [RNG seed search](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221988) (875.0) with an inconclusive result. Three posts' titles give preliminary ranks (67th, 75th, 115th); we use the final leaderboard.

## Learned models versus online bandits

No deep RL agent has a documented top-10 finish; 6th place rejected RL on principle, 8th abandoned its imitation network, and 3rd used a small network only to combine bots. Every top agent learns inside the match; the question is *where* learning lives. A model trained offline learns the average opponent; a bandit, or a model retrained every round, learns this one.

| Approach | Where it learns | Best documented rank |
| --- | --- | --- |
| Bandit or vote over hand-written bots | Online, per match | 1st, 2nd, 4th, 6th, 8th |
| Small dense net over hand-written bots | Not reported | 3rd |
| Pattern matching with voting | Online, per match | 5th, 10th |
| Gradient boosting or trees | Online refits | 12th, 15th |
| Deep RL or sequence-model self-play | Offline | 811th |

Was RL really hopeless here? Two years later a DeepMind team turned the question into [a benchmark](https://arxiv.org/abs/2303.03196): 1,000-round matches against 43 bots from the academic tournaments. Agents are ranked by average return minus how badly the worst opponent in the pool exploits them.

| Agent | Average return | Worst-case loss | Aggregate |
| --- | --- | --- | --- |
| Greenberg (hand-written) | 288.15 | 3.65 | 284.50 |
| Iocaine Powder (hand-written) | 255.00 | 5.00 | 250.00 |
| PopRL (best RL agent) | 258.00 | 10.98 | 247.02 |
| Uniform random | 0.00 | 9.31 | -9.31 |
| DQN | -194.49 | 693.13 | -887.62 |

The gap closes only when RL is given what the Kaggle winners had. PopRL trains *against the population of bots*, with a small chance of meeting a copy of itself and an auxiliary task of identifying the opponent. Naive DQN is far worse than random. So the 6th-place argument needs a small correction: RL against yourself drifts to the useless equilibrium, but RL against the field learns to exploit it, and even then two programs from around 2000 stay ahead. (A student project, [rld-project](https://github.com/alxthm/rld-project), tried bandits, Q-learning and PPO with an LSTM on the Kaggle version; its README reports no ladder rank.)

## What did not work

| Tried | Who | What happened |
| --- | --- | --- |
| Many if-else rules to pick an arm | 1st | A Beta distribution "dominated" them |
| Occasional random "defensive noise" | 4th | "just increased noise in games" |
| Playing randomly when far behind | 4th | Killed late comebacks |
| Every shifted variant of every agent | 4th | Too many arms; the distribution "became noisy" |
| Most common past pattern, not most recent | 5th | Worse: other bots relied "on most recent match" |
| Network imitating top players | 8th | "completly failed" |
| Random play until an advantage appears | 1st | Lost to an opponent rated -7; all random moves were removed |
| More of the six metastrategies per bot | 1st, 3rd | Three and two versions did better |
| Copying Stas Sl's replies from replays | 6th | Best copy at 42nd: "there isn't enough data" |
| Supervised training on scraped episodes | 31st | No reliable transfer to the ladder |
| A cap at +35, then random | 4th | No visible improvement |

Three patterns run through the table.

**Untargeted randomness is expensive.** Noise hurt 4th while a defensive rotation helped 5th: a random move gives up the edge for nothing, while a minus rotation still draws when we are right and wins when we have been second-guessed. The -15 rule shows the cost in numbers. An agent that is at -15 with 500 rounds left and goes random still loses 38% of the time and wins only 2.6%. It has traded away the comeback without securing the draw.

**More arms help only if the selector can afford them.** Every shifted variant was too noisy for 4th's vote, where each arm always has some weight. 1st chose the versions bot by bot, 2nd cut 300 candidates to 7 first, 6th demanded a 12-point lead, and 10th demanded a 38% hit rate. Every large pool that worked had a curator or a gate.

**Learning from replays failed three times**, for 6th, 8th and 31st. A replay shows what a strong agent did against someone else, and in this game nearly all of its behaviour is a reaction to that someone.

## Lessons that transfer

1. **Model the field, not the game.** The game was solved before the start; the ladder rewarded beating the submissions you meet. Public notebooks preview your opponents, and their beaters are the cheapest arms you can add.
2. **Mine prior art, then re-measure it.** Six of the nine documented top agents imported archived bots. 3rd place's re-run shows that the inherited ranking was mostly wrong.
3. **Put yourself in the pool.** Beaters, evil twins and anti-bots are hand-built self-play, the reason RL leagues keep [frozen copies of past selves](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago). One or two levels deep was enough; five was noise.
4. **Pick by expected gain, not by accuracy.** Subtracting losses from wins changes which arm plays and which move is right, and it costs one line. Of everything here, this is the safest thing to copy.
5. **Do not agonise over the selector.** Dirichlet, Beta, weighted votes, proportional draws and plain argmax all reached the gold zone or close to it. Keep some unpredictability, use a gate if the pool is large, and spend the time on the pool.
6. **Aim your randomness, and hide your edge.** A minus rotation or a +60 cap costs little; raw noise costs a lot.
7. **Respect the rating noise.** Eleven copies of one agent spanned 327 points. Resubmit good agents, compare groups of submissions and not pairs, and wire each sub-agent to the action actually played.

Two siblings in this wave, *Santa 2020: The Candy Cane Contest* and *Google Research Football*, show the other ways 2020-21 broke: replays letting a supervised model beat RL, and deep RL finally winning.

## References

Dates, team counts, submission counts and the final leaderboard come from Kaggle's competition and leaderboard API.

**Competition**

- [Overview](https://www.kaggle.com/competitions/rock-paper-scissors)
- [Organisers' recap](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/222022)
- [Community list of top solutions](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221631)
- [Top submissions leaderboard](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/202556)
- [Top player strategies](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/201683)
- [From prediction to action](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/208242)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Where is my bag | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/where-is-my-bag-1st-place-solution-where-is-my-bag) | none | [ablation table](https://bow-public.s3.us-east-2.amazonaws.com/image/RPS/solution2.jpg) |
| 2nd | Georg Streich | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/georg-streich-2nd-place-solution) | in the writeup | none |
| 3rd | Stas Sl | comment thread | none | with 6th place, in the comments |
| 4th | Taaha Khan | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/taaha-khan-4th-place-solution-taaha-khan) | [repo](https://github.com/taaha-khan/rock-paper-scissors) · [hydra.py](https://github.com/taaha-khan/rock-paper-scissors/blob/main/RockPaperScissors/hydra.py) | none |
| 5th | mike h | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/mike-h-5th-place-solution) | none | none |
| 6th | TAKE MY ENERGY | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221494) | [notebook](https://www.kaggle.com/returnofsputnik/votesprob-ensv2-40-sm4-nwin-nlos-gain-loss) | none |
| 7th | Charles-Eric | no writeup | none | none |
| 8th | じゃんけんぽん太 | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/8th-place-solution) | [notebook](https://www.kaggle.com/enukuro/rps-8th-place-solution) | none |
| 9th | majimekun | no writeup | none | none |
| 10th | John TerMaat | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/john-termaat-10th-place-layered-multi-window-count) | [notebook](https://www.kaggle.com/johntermaat/layered-multi-window-counting-agent) | none |
| 11th | glazed | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/217171) | [notebook](https://www.kaggle.com/glazed/survivor-bias-evolved-finite-state-machine) | none |
| 12th | Kazuo Watanabe | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/kazuo-watanabe-12th-place-solution-lightgbm-model) | [notebook](https://www.kaggle.com/watanabekazuo/12th-place-solution-lightgbm-model) | none |
| 14th | All We Can Do Is Pray | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/all-we-can-do-is-pray-14th-place-solution) | none | none |
| 15th | Dominique Nocito | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/dominique-nocito-15th-place-solution-don-t-test-at) | none | none |
| 17th | Panos | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/panos-perseverance-17th-place-and-takeaways) | none | none |
| 20th | Kar Ham | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/kar-ham-simple-steady-silver-20th) | [iterioc.py](https://github.com/KarHam/iterioc/blob/main/iterioc.py) | none |
| 21st | neibyr | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/neibyr-21st-place-solution-neibyr) | none | none |
| 22nd | Nick John | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/nick-john-22nd-place-solution-the-rps-gambit) | none | none |
| 28th | James McGuigan | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/james-mcguigan-28th-place-solution-silver-multi-st) | none | none |
| 31st | Tony Robinson | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/217561) | none | none |
| 32nd | Stuck in Army | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/216358) | none | none |
| 36th | WXYZ | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/wxyz-36th-place-solution) | none | none |
| 37th | Lucas Schnack | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/217110) | [repo](https://github.com/0Zeta/RockPaperScissors) | none |
| 66th | John Mitchell | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/john-mitchell-the-voyage-to-67th-place) | none | none |
| 74th | Harald Ludwig | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/harald-ludwig-my-first-medal-75th-place-with-the-h) | none | none |
| 113th | Riga Data Science Club | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/writeups/riga-data-science-club-bronze-scissors-or-long-pat) | none | none |
| 811th | Théo Boyer | [discussion](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/224020) | none | none |

**Code and earlier work**

- [Rock paper scissors algorithms (Daniel Lawrence Lu)](https://daniel.lawrence.lu/blog/2011-01-01-rock-paper-scissors-algorithms/)
- [Running rpscontest bots](https://www.kaggle.com/purplepuppy/running-rpscontest-bots)
- [Going meta with Kumoko](https://www.kaggle.com/chankhavu/going-meta-with-kumoko)
- [RPS Geometry](https://www.kaggle.com/superant/rps-geometry-silver-rank-by-minimal-logic)
- [Cracking random number generators](https://www.kaggle.com/taahakhan/rps-cracking-random-number-generators)
- [Statistical prediction (James McGuigan)](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221979)
- [RNG seed search (James McGuigan)](https://www.kaggle.com/competitions/rock-paper-scissors/discussion/221988)
- [RL on the Kaggle game (rld-project)](https://github.com/alxthm/rld-project)

**Papers**

- [Population-based evaluation in repeated rock-paper-scissors (Lanctot et al., 2023)](https://arxiv.org/abs/2303.03196)

**Related posts on this blog**

- [Multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals)
- [Nash equilibria and game theory for MARL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl)
- [Bandits and the exploration-exploitation tradeoff](/blog/machine-learning/recommendation-systems/bandits-and-the-exploration-exploitation-tradeoff)
- [Exploration versus exploitation](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension)
- [Emergent behaviour in multi-agent games](/blog/machine-learning/reinforcement-learning/emergent-behaviour-and-multi-agent-games)
- [RL for game playing, Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago)
