---
title: "ConnectX: why alpha-beta and an opening book beat RL on Kaggle's first simulation competition"
date: "2026-12-03"
publishDate: "2026-12-03"
description: "ConnectX was Kaggle's beta simulation competition on a solved game. The agents at the top were not learned: a precomputed opening book plus a bitboard alpha-beta search played perfectly inside 2 seconds. This post takes that agent apart, shows why deep RL led only briefly, and explains why a rolling ladder of perfect agents ends up measuring coin flips."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "connect-four", "alpha-beta", "minimax", "opening-book", "bitboards", "game-tree-search"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 18
---

> **TL;DR.** ConnectX is Connect Four on Kaggle's simulation ladder: a 7 by 6 board, one column per move, 2 seconds to answer. It opened on 2020-01-03 as the "beta-version" of a new format and never closes, so there is no final leaderboard and no official winner. The record is still clear. Deep RL briefly held first place in early 2020 (Tom Van de Wiele, self-reported), then search took over for good: Taaha Khan's October 2020 writeup, at rank 1 to 2, is a 19-ply opening book of about 1 MB plus a bitboard Negamax with alpha-beta, and by 2022 the community believed the whole top 6 played perfectly. **Family: Search.** **The one lesson:** if the game is small enough to solve, solve it, and then notice that the leaderboard stops measuring skill the moment everyone at the top is perfect.

![Approach strip: the Search box is lit, the other four families are grey](/imgs/blogs/kaggle-connectx-solutions-1.webp)

The strip above is the series' running scoreboard: five families of agent, with the winner's lit. For ConnectX the light sits on Search, the least surprising result in the series. Connect Four is a solved game: with perfect play the first player wins. Kaggle knew it. On launch day CPMP posted "Connect4 is solved, first player wins", and a Kaggle staff member replied that the game "is intended to be the MNIST of simulations".

It still matters, because ConnectX is where two permanent features of the format first showed up: a clock and a size cap decide which algorithms are even legal, and a skill ladder only measures skill while players are imperfect. The series opener, How Kaggle simulation competitions work, explains the ladder mechanics this post leans on.

## 1. The game in 60 seconds

![The ConnectX game card: a 7 by 6 board, the action is a column, 2 seconds per move](/imgs/blogs/kaggle-connectx-solutions-2.webp)

Two players take turns dropping a checker into one of 7 columns; it falls to the lowest empty cell. Four in a row, in any direction, wins; a full board with no line is a draw. No dice, no hidden cards, and your opponent is somebody else's submitted agent, chosen by the ladder.

The environment rules add the constraints that matter: your agent must return a move within **2 seconds, with 60 seconds allowed on the first turn**, and the submission (code plus any data files) is capped at 100 MB today. That cap was not always 100 MB. In the launch thread CPMP wrote that the "1MB limit is strong enough to prevent the implementation of a winning strategy", and Peter Cnudde later recalled that building a perfect agent was harder early on, when the limit was 1 MB, and that he was "pretty sure only an agent implemented in C could do it".

As an MDP, written from one player's point of view:

- **State** $s$: the 42 cells, each empty, mine or the opponent's, plus whose turn it is. Fully observable.
- **Action** $a \in \{0, \dots, 6\}$: a column that is not yet full. At most 7 legal moves.
- **Transition**: deterministic; the only uncertainty is the opponent program's reply.
- **Reward**: $+1$ for a win, $-1$ for a loss, ${0}$ for a draw, paid only at the end. Nothing in between.
- **Horizon**: at most 42 plies (a ply is one player's move), so at most 21 decisions per side.

Because the game is two-player and zero-sum, my value of a position is the negative of my opponent's value of the position after my move. That is the **negamax** form of minimax:

$$
v(s) = \max_{a} \; \big(-v(s')\big), \qquad s' = \text{the position after playing } a \text{ in } s,
$$

with $v = +1, -1, 0$ at terminal positions from the point of view of the player to move. Everything in the winning solution evaluates this recursion faster. The [RL for game playing post](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago) covers the lineage from minimax to AlphaGo.

## 2. What made it hard

Not the game, whose answer is known. Three practical constraints.

**The clock.** Solving the empty board is far out of reach in 2 seconds of Python: early on nothing is forced and the tree is huge. The late game is cheap, because the tree is shallow and many moves are forced. Every serious agent therefore splits the game into a part it looks up and a part it searches.

**The size cap.** At 1 MB a deep opening book was out of the question. By October 2020 the cap was 100 MB, and Taaha Khan noted that his roughly 1 MB book sat "far below the max 100 MB size"; Peter Cnudde estimated in 2022 that a 22-ply book could easily be stored. Once the cap moved, speed of search became the whole game.

**The rolling leaderboard.** ConnectX is a Getting Started competition with no prize ("knowledge" only) and an API deadline of 2030-01-01. Kaggle's announcement on launch day set the rules: a submission older than two months is invalidated, and a team with no recent submission drops off. A participant in that thread offered the likely reasons (his interpretation, not Kaggle's): a competition that never ends accumulates agents without bound, and removing old ones stops early leaders from "saturating the leaderboard at the top for all time". The consequence for this post is that **there is no final ranking**. Today's board reflects 2026 submissions: the API's top 3 as of October 2026 are Peter Cnudde (1219.1), qq290637843 (1218.5) and ianeng88 (1214.8), with 252 teams on the board. Who led in 2020 has to be reconstructed from what people wrote at the time.

Ratings from different years cannot be compared either: Taaha Khan reported about 1600 in October 2020, the 2026 leader sits at 1219. A μ/σ skill rating (start at μ = 600, margin of victory ignored) only means something relative to the pool that produced it.

## 3. The scorecard

Nothing was ever finalised, so "standing" is what each source said at the time, not a Kaggle ranking.

| Standing (as reported) | Who | Family | Key idea | Source |
| --- | --- | --- | --- | --- |
| "briefly" 1st, early 2020 (self-reported) | Tom Van de Wiele | Deep RL | DQN-style Q-learning, simple convnet, 20-step returns; strong in under an hour of training | [129145](https://www.kaggle.com/competitions/connectx/discussion/129145), [Halite writeup](https://www.kaggle.com/competitions/halite/discussion/183543) |
| "topped" ConnectX, 2020 (per the Raw Beast team) | dott1718 | Rules / search | Described only as "a rule-based approach" | no writeup; claim in [200709](https://www.kaggle.com/competitions/google-football/discussion/200709) |
| rank 1 to 2, score ~1600, Oct 2020 (self-reported) | Taaha Khan | Search | 19-ply opening book (~1 MB) + bitboard Negamax with alpha-beta; off-centre opening as second player | [188305](https://www.kaggle.com/competitions/connectx/discussion/188305) |
| leading, Oct 2020 (self-described) | Peter Cnudde | Search | Perfect agent in just over 300 lines of C: bitboards, alpha-beta with move sorting, custom transposition table | comment on [188305](https://www.kaggle.com/competitions/connectx/discussion/188305) |
| top 6, 2022 (community guess) | magicsany | Search + mined table | Alpha-beta Negamax plus a lookup table of "hard" positions mined from its own games | [310075](https://www.kaggle.com/competitions/connectx/discussion/310075) |
| top 6, 2022 (community guess) | cobase2010 | Search | 24-ply book (3 MB) with MTD(f) null-window search | [310075](https://www.kaggle.com/competitions/connectx/discussion/310075) |
| "currently top 6" (self-reported, later) | omikad | Neural net (PROBS) | Model trained for one night, no book, no tuning | [532822](https://www.kaggle.com/competitions/connectx/discussion/532822) |

Read the family column top to bottom: RL got there first because a network is quick to write, and search got there best because the game rewards exactness.

## 4. The winning solution, explained

With no official winner, "the winning solution" means the best-documented perfect agent: Taaha Khan's October 2020 writeup, cross-checked against Peter Cnudde's reply in the same thread. Both converge on the same design.

The intuition: an expert who has memorised every opening up to move 19 and is also a fast calculator. She plays the opening from memory, where calculation is hopeless, and calculates from the middle game on, where it finishes in time. The agent is that player, split into two data structures.

![Where the moves come from: plies 1 to 14 from a complete book, 15 to 19 from a partial book, the rest from live search](/imgs/blogs/kaggle-connectx-solutions-3.webp)

The bar above is to scale over the 42 plies of a full game. Notice how little of the game the book covers, and that the second agent shown simply bought a longer book with more megabytes.

### 4.1 The opening book

Taaha Khan's book holds 19 plies. Plies 1 to 14 contain every reachable position; plies 15 to 19 only contain "losing, tying, and close games", the positions where a search might get it wrong under time pressure. He generated the scores with a modified version of the C++ solver from connect4.gamesolver.org and added four space savers:

1. **Only store positions reachable under your own optimal play.** If you always open in the centre column, you never need the positions that follow any other first move of yours. At every ply where it is your move, that keeps one branch out of up to seven.
2. **Do not store forced positions, instant wins or terminal positions.** Search finds those in microseconds.
3. **Exclude one class of boards**, those whose stored result code is "3", for a reason given in a thread he links.
4. **Compress**: pickle, zlib, base64. The 19-ply book came to about 1 MB.

The book also carries the agent's one strategic decision, covered in the lessons: as second player it deliberately does not answer in the centre.

### 4.2 The search: Negamax with alpha-beta

From the end of the book onwards the agent searches. Alpha-beta is minimax with a bookkeeping trick: carry two numbers down the tree, $\alpha$ (the best score the side to move is already guaranteed) and $\beta$ (the best score the opponent will allow). The moment a move is shown to be at least as good as $\beta$, the opponent would never let the game reach it, so the remaining moves at that node do not need to be read.

![Alpha-beta on a tiny tree: after the first branch sets alpha = 3, the other two branches are cut after one or two leaves](/imgs/blogs/kaggle-connectx-solutions-4.webp)

In the tree above the first branch proves the root is worth at least 3. The second branch's first reply scores 2, so its other replies are skipped; the third is cut after two leaves. Six of nine leaves are read, and the root value matches full minimax. The saving depends entirely on **move ordering**: if the strongest branch is searched first, every later branch is refuted as early as possible. Taaha Khan called move ordering "perhaps the most important aspect of alpha-beta searches" and used four orderings at once:

- **Static weights**: central and connected moves first, because more four-in-a-row lines pass through the centre.
- **History heuristic**: moves that caused cutoffs elsewhere in the tree get tried earlier.
- **Odd-even strategy**: threats on odd rows favour the first player and threats on even rows favour the second.
- **"Assuming the opponent isn't dumb"**: if a move is forced, search only that move.

Around it sits the standard machinery. A **transposition table** stores each searched position with an upper, lower or exact bound, because Connect Four reaches the same position through many move orders. A **weak evaluation** replaced his early hand-written heuristic: a win scores 1, a loss scores $-(43 - \text{ply})$, anything else 0, which is cheaper to compute and lets the search go deeper. **First win** stops searching once any forced win is found rather than the fastest one. And at first, **iterative deepening**: search to depth 2, then 4, then 6, keeping the last completed answer, and abort the recursion by raising an exception when the clock nears 2 seconds.

His later edit is the punchline: once the code was fast enough he dropped iterative deepening and searched all 42 plies, with a 10-ply fallback, returning a move in under 0.3 seconds on Kaggle. Peter Cnudde's reply makes the same point from the other side: "If you can make things fast enough, the code can get much simpler", and his own perfect agent is just over 300 lines of C. Both blame Python: Taaha inlined hot functions and profiled with cProfile.

### 4.3 Bitboards: the board as two integers

The speed comes from the representation. A 7 by 6 board is stored as two 64-bit integers: `position` for the current player's checkers and `mask` for all checkers. Each column gets 7 bits, 6 for the cells and one empty sentinel on top so that shifts never wrap from one column into the next.

![Bitboard layout: bit index = column times 7 plus row; a horizontal four is a shift by 7](/imgs/blogs/kaggle-connectx-solutions-5.webp)

A four-in-a-row check is a few integer operations: AND the board with itself shifted by 1 (vertical), 7 (horizontal), 6 or 8 (diagonals), then repeat with double the shift. Playing a move is one addition, since adding a column's bottom bit to `mask` carries up to the first empty cell. Here is an illustrative toy version, not any team's code, that solves Connect Four on boards small enough for Python to finish. It runs with and without centre-first move ordering so we can see what ordering buys:

```python
# Illustrative toy: bitboard negamax with alpha-beta, transposition table, move ordering.
# Solves Connect-4 on a small W x H board from the empty position.
import sys, time
W, H = int(sys.argv[1]), int(sys.argv[2])
H1 = H + 1                                  # one sentinel bit on top of each column

def won(p):                                  # four in a row in bitboard p?
    for s in (1, H1, H1 - 1, H1 + 1):        # vertical, horizontal, two diagonals
        m = p & (p >> s)
        if m & (m >> 2 * s):
            return True
    return False

def solve(order):
    tt, nodes = {}, [0]
    def negamax(cur, mask, moves, alpha, beta):
        nodes[0] += 1
        if moves == W * H:
            return 0                         # board full: draw
        for c in order:                      # immediate win?
            if mask & (1 << (H - 1 + c * H1)) == 0:
                nm = mask | (mask + (1 << c * H1))
                if won(cur | (nm ^ mask)):
                    return (W * H + 1 - moves) // 2
        key = cur + mask                     # unique key per position
        if key in tt and tt[key] < beta:
            beta = tt[key]                   # stored upper bound
            if alpha >= beta:
                return beta
        for c in order:
            if mask & (1 << (H - 1 + c * H1)) == 0:
                nm = mask | (mask + (1 << c * H1))
                v = -negamax(cur ^ mask, nm, moves + 1, -beta, -alpha)
                if v >= beta:
                    return v                 # beta cutoff
                alpha = max(alpha, v)
        tt[key] = alpha
        return alpha
    t = time.time()
    v = negamax(0, 0, 0, -W * H, W * H)
    return v, nodes[0], time.time() - t

centre_first = sorted(range(W), key=lambda c: abs(c - (W - 1) / 2))
for name, order in (("left-to-right", list(range(W))), ("centre-first", centre_first)):
    v, n, s = solve(order)
    print(f"{W}x{H} {name:14s} score={v:+d} nodes={n:>9,d} time={s:5.1f}s")
```

```console
$ python3 -I solver.py 4 4
4x4 left-to-right  score=+0 nodes=    6,922 time=  0.0s
4x4 centre-first   score=+0 nodes=   17,832 time=  0.0s
$ python3 -I solver.py 5 4
5x4 left-to-right  score=+0 nodes=  377,024 time=  0.7s
5x4 centre-first   score=+0 nodes=  145,709 time=  0.2s
```

Two honest readings. Both small boards are draws with perfect play (score 0), and on the tiny 4 by 4 board centre-first ordering actually reads more nodes, because the tree is too small for good ordering to pay off. One column wider, the left-to-right search reads 54 times as many nodes (377,024 against 6,922), and centre-first ordering cuts that by a factor of 2.6. Ordering is worth more the bigger the tree, which is exactly the regime of the real 7 by 6 board. On a 6 by 5 board my run of this toy did not finish within two minutes, which is the case for the opening book in one sentence.

## 5. Runners-up and the best contrasting approach

### 5.1 The best RL agent: deep Q-learning in an hour

The contrasting entry is the one that led first. In February 2020 Tom Van de Wiele published a Colab introducing deep RL on ConnectX. The cleaned-up version uses "a simple Convnet and 20-step returns" and, in his words, "gets remarkably good at playing the game in less than 1 hour of training". In his Halite writeup months later he said deep RL "briefly helped me to the first spot in the ConnectX competition".

The design details are in the thread. Q-values live in $[0, 1]$: a win is a terminal reward of 1, a loss 0, with no discounting, and each of the 7 outputs gets its own sigmoid so the untrained policy starts near random. Because both players share one payoff structure, he trains a single network for both sides, which he called Negamax-DQN; another commenter pointed out the published name Minimax-DQN. In that $[0, 1]$ convention, my value of a position is one minus the opponent's best value after my move, so a one-step target reads

$$
y(s, a) = 1 - \max_{a' \in \mathcal{A}(s')} Q(s', a'),
$$

where $\mathcal{A}(s')$ is the set of legal moves for the opponent. That set is where the thread's most useful exchange happened. A reader noticed that the max was taken over **all** 7 columns, including full ones. Tom confirmed the bug and fixed it by setting the Q-values of invalid next moves before the max. It is a classic board-game Q-learning bug, invisible in the loss curve. Instead of a frozen target network, he recomputed targets for the whole replay buffer once per iteration. Background: [deep Q-networks](/blog/machine-learning/reinforcement-learning/deep-q-networks-dqn) and [n-step returns](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) cover the two ingredients.

It led because the early-2020 pool was full of beginners. It lost because a function approximator is never exact, and Connect Four punishes one wrong move in a won position; a solver has zero error by construction. No amount of RL training beats perfect.

### 5.2 Learned agents later: AlphaZero and PROBS

Later neural entries confirm the pattern. In 2022 a public AlphaZero-style agent, Connect4-AlphaZero, sat on the leaderboard below the presumed-perfect top 6; Tony Robinson guessed it "probably isn't perfect given the nature of AlphaZero and the gap to the rest". A participant running pure AlphaZero with no book reported that training longer no longer improved it. Later, omikad shared a model trained with the PROBS algorithm "for one night, without parameters search, no open book", which he reported as "currently top 6". That is a real result for a night of training, and it is also an agent that, by his own description, had "quite a room for improvement".

For learned search at full strength see [MuZero](/blog/machine-learning/reinforcement-learning/muzero-mastering-games-without-rules); ConnectX simply does not need it, because exact search fits the budget.

### 5.3 The 2022 top of the ladder: perfect agents and the coin flip

By 2022 Tony Robinson guessed that "all of the top 6 on the leaderboard have perfect solutions", and the replies became the best analysis of a rolling ladder on Kaggle. magicsany described his agent as alpha-beta Negamax plus a lookup table for "hard" positions: he downloaded his agent's own games, found the positions that confused it, and precomputed the optimal move for those. Because the top agents were deterministic, he only needed "about 12 moves per agent" to cover each opponent's line. That is replay mining: the ladder's own games used as a dataset of your agent's mistakes.

Then the key observation. Between perfect agents the first player always wins, so the result of a game is decided by who moves first, which is a coin flip. magicsany's summary: "The agent score only depends on the percentage of time the agent plays first", and that percentage "follows mean-reverting random walk, so the more agents you have the better your maximum score will be." Peter Cnudde disagreed in part, arguing that the score really depends on how well you exploit imperfect opponents while playing second, then ran the experiment: "My 4 identical perfect agents that I launched 10 days ago are now separated by 120 points."

Tony Robinson saw it in his own data: one submission had played first 83 times in 109 games. I recomputed his binomial tail: with a fair coin, the chance of 83 or more first moves in 109 games is ${2.0 \times 10^{-8}}$, matching his figure. Whatever the matchmaker was doing, a rating built on those games mostly recorded the coin.

To see identical agents spread apart even with a fair matchmaker, here is an illustrative toy: 12 clones of one perfect agent on an Elo-style ladder (not Kaggle's μ/σ algorithm), where a fair coin decides who moves first and the first mover always wins.

```python
# Illustrative toy: a pool of identical perfect agents on an Elo-style ladder.
# Not Kaggle's rating algorithm. The only randomness is who moves first,
# and in a solved game the first mover always wins.
import random
random.seed(7)
N, GAMES, K = 12, 3000, 24
rating = [600.0] * N
first = [0] * N
played = [0] * N
for g in range(GAMES):
    a, b = random.sample(range(N), 2)        # matchmaking: any two clones
    starter, other = (a, b) if random.random() < 0.5 else (b, a)
    first[starter] += 1
    played[a] += 1; played[b] += 1
    exp = 1 / (1 + 10 ** ((rating[other] - rating[starter]) / 400))
    rating[starter] += K * (1 - exp)         # first mover wins
    rating[other] -= K * (1 - exp)
for i in range(4):
    print(f"clone {i}: rating {rating[i]:6.1f}  moved first {first[i]:3d}/{played[i]} = {first[i]/played[i]:.1%}")
print(f"spread across all {N} identical clones: {max(rating) - min(rating):.0f} points")
```

```console
$ python3 -I ladder.py
clone 0: rating  612.1  moved first 238/487 = 48.9%
clone 1: rating  583.4  moved first 274/550 = 49.8%
clone 2: rating  625.1  moved first 214/481 = 44.5%
clone 3: rating  531.2  moved first 261/535 = 48.8%
spread across all 12 identical clones: 135 points
```

![Toy simulation: four identical perfect agents wander between about 500 and 680 rating points over 3,000 games](/imgs/blogs/kaggle-connectx-solutions-6.webp)

Identical code ends 135 points apart, the same order as Peter Cnudde's real 120. Clone 2 moved first least often yet finished highest, because an Elo-style rating forgets: it tracks the luck of recent games, so it wanders around the mean instead of settling. Taaha Khan drew the conclusion in the same thread: whoever keeps more perfect submissions in play is more likely to hold first place, "resembling the RPS leaderboard". (The toy is suggestive, not proof; Kaggle's update also shrinks σ over time and its matchmaking prefers similar ratings.)

## 6. What did not work

- **MCTS.** Taaha Khan dropped it: "a large amount of programming effort for little increase in search". With a cheap exact terminal test, alpha-beta's exactness beats sampling.
- **A strong hand-crafted evaluation** (counting threes and twos in a row). The near-trivial one bought more depth than the heuristic bought accuracy.
- **Iterative deepening, eventually.** The right safety net for a slow search, dead code for a fast one.
- **Max over illegal actions in the Q-target.** Mask them in the target, not just in action selection.
- **Pure AlphaZero with more training.** A plateau below the perfect agents.
- **Python for the hardest positions.** magicsany's mined table exists because some positions "just can't be solved in python in the allowed time".

## 7. Lessons that transfer

1. **If the game is small enough to solve, solve it.** A book for the part search cannot reach in time plus exact search for the rest reaches perfect play, and no learned agent can beat perfect. The [exploration versus exploitation](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension) trade-off disappears once the value function is exact.
2. **The constraints pick the algorithm.** The 2-second clock and the 1 MB, later 100 MB, cap decided the book-plus-search split. Read the environment rules before choosing a method.
3. **Speed simplifies.** Both strongest writeups say a faster search let them delete code. Bitboards, a transposition table and move ordering are where the time goes.
4. **Perfect is not the objective; the score is.** Against a field of imperfect agents, Taaha Khan's book opened off-centre as second player, one and then two columns right of the centre, to push opponents into unfamiliar lines. Against a perfect first player every second-player move loses anyway, so the deviation costs nothing. glazed built an opening table aimed at Connect4-AlphaZero's weaknesses; Taaha did the same to glazed. This is opponent modelling, which the Rock Paper Scissors post takes to its limit. The [game theory for multi-agent RL post](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl) explains why an equilibrium strategy is not the same as the best response to the field you actually face.
5. **Your own replays are a dataset.** magicsany mined his agent's games for confusing positions and patched exactly those.
6. **Once the top is perfect, the ladder measures luck and copies.** Read the rating spread between identical submissions before reading anything into a rank.

### If you enter a competition like this

- Check whether the game, or a large part of it, is solved or solvable. Search the literature before training anything.
- Compute your budget (per-move time, first-move time, size) and split book from search.
- Use bitboards from day one; get move ordering right before any other search feature.
- Mask illegal actions everywhere, including in learning targets.
- Submit several copies of your best agent to see the ladder's noise floor.
- Once perfect, compete on the second-player game: pick losing moves that make imperfect opponents err.

Next in the series is Halite IV, where the eventual winner spent a month on RL before winning with rules, and the reason was credit assignment across dozens of units.

## References

**Competition**

- [ConnectX competition page and API metadata (dates, teams, reward type, size limit)](https://www.kaggle.com/competitions/connectx)
- Addison Howard, 2020-01-03: [Rolling leaderboards announcement](https://www.kaggle.com/competitions/connectx/discussion/124405)
- CPMP, with Kaggle staff replies, 2020-01-03: [Connect4 is solved, first player wins](https://www.kaggle.com/competitions/connectx/discussion/124397)

**Writeups by rank** (rolling leaderboard; standings as reported)

- "Briefly" 1st, early 2020, Tom Van de Wiele: [Interactive Deep Q-Learning in Google Colab](https://www.kaggle.com/competitions/connectx/discussion/129145)
- Rank 1 to 2, Oct 2020, Taaha Khan (with Peter Cnudde's reply): [Perfect Agent Solution (Top 1% Approach)](https://www.kaggle.com/competitions/connectx/discussion/188305)
- Top 6, 2022, Tony Robinson with replies from magicsany, Peter Cnudde, Taaha Khan, glazed and cobase2010: [Perfect solutions](https://www.kaggle.com/competitions/connectx/discussion/310075)
- "Currently top 6", omikad: [Connect 4 implementation with PROBS algorithm](https://www.kaggle.com/competitions/connectx/discussion/532822)
- "Topped" ConnectX, dott1718: no writeup; claim in the Raw Beast team's [Google Research Football writeup](https://www.kaggle.com/competitions/google-football/discussion/200709)

**Code**

- No public code repositories are cited; the agents above are described in their discussion threads.

**Papers and other sources**

- Tom Van de Wiele: [Halite 1st-place writeup (ConnectX remark)](https://www.kaggle.com/competitions/halite/discussion/183543)
- [Connect 4 solver used to generate Taaha Khan's book scores](https://connect4.gamesolver.org/)
