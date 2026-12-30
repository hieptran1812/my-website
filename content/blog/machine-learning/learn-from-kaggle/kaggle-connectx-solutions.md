---
title: "ConnectX: why alpha-beta and an opening book beat RL on Kaggle's first simulation competition"
date: "2026-12-03"
publishDate: "2026-12-03"
description: "ConnectX was Kaggle's beta simulation competition on a solved game. This post takes the perfect agents apart (a book under 1 MB, bitboard alpha-beta, a public solver with its speed-up table), measures why neural networks and MCTS fell just short, and shows why the only skill left on the ladder is losing well from the second seat."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "connect-four", "alpha-beta", "minimax", "opening-book", "bitboards", "game-tree-search"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 46
---

> **TL;DR.** ConnectX is Connect Four on Kaggle's simulation ladder: a 7 by 6 board, one column per move, 2 seconds to answer. It opened on 2020-01-03 as the "beta-version" of a new format and never closes, so there is no final leaderboard and no official winner. The record is still clear. In early 2020 Tom Van de Wiele's deep RL agent briefly held first place (self-reported) while team zz! dominated for two months with a perfect agent: an opening book squeezed into 1 MB plus alpha-beta in C. Taaha Khan's October 2020 writeup, at rank 1 to 2, is the same design in Python. Learned agents came close, and one AlphaZero agent even topped the board in January 2023 without being perfect. **Family: Search.** **The one lesson:** if the game is small enough to solve, solve it, and then notice that every point above "perfect" comes from the seat you are supposed to lose.

![Approach strip: the Search box is lit, the other four families are grey](/imgs/blogs/kaggle-connectx-solutions-1.webp)

The strip is the series' running scoreboard. For ConnectX the light sits on Search, the least surprising result in the series: Connect Four is solved, and with perfect play the first player wins. On launch day CPMP posted "Connect4 is solved, first player wins", and a Kaggle staff member replied that the game "is intended to be the MNIST of simulations".

It still matters: ConnectX is where a clock and a size cap first decided which algorithms were legal, and where a skill ladder stopped measuring skill once players were perfect. The series opener, [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work), explains the ladder mechanics this post leans on.

## 1. The game in 60 seconds

![Game card: a checker drops into column 3 to complete four; 60 s for the first move, 2 s after](/imgs/blogs/kaggle-connectx-solutions-2.webp)

Players take turns dropping a checker into one of 7 columns; four in a row in any direction wins, a full board is a draw. Your opponent is another submitted agent, chosen by the ladder.

The environment rules add the constraints that matter: your agent must return a move within **2 seconds, with 60 seconds allowed on the first turn**, and the submission (code plus any data files) is capped at 100 MB today. Tony Robinson adds a practical correction: the 60 seconds behave as "an overall overage amount" for the whole game, not a first-move timer ([611542](https://www.kaggle.com/competitions/connectx/discussion/611542)).

As an MDP: the state is the 42 fully observable cells, the action $a \in \{0, \dots, 6\}$ is a non-full column, transitions are deterministic, the reward is $+1$, $-1$ or ${0}$ at the end only, and a game lasts at most 42 plies (a ply is one player's move). Because the game is two-player and zero-sum, my value of a position is the negative of my opponent's value of the position after my move. That is the **negamax** form of minimax:

$$
v(s) = \max_{a} \; \big(-v(s')\big), \qquad s' = \text{the position after playing } a \text{ in } s,
$$

with $v = +1, -1, 0$ at terminal positions from the point of view of the player to move. Everything in the winning solution evaluates this recursion faster. The [RL for game playing post](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago) covers the lineage from minimax to AlphaGo.

One notation you will need: players write openings as column digits. With columns numbered 0 to 6, "33" means the first player opens in the centre and the second stacks on top; "34" and "35" mean the second player answers one or two columns to the right. Some threads number columns from 1, so "45" there is "34" here.

## 2. What made it hard

**The clock.** Solving the empty board is far out of reach in 2 seconds of Python, while the late game is cheap. Every serious agent splits the game into a part it looks up and a part it searches.

**The size cap.** At launch the submission was limited to 1 MB, which CPMP thought "strong enough to prevent the implementation of a winning strategy". It was not: zz! fitted a perfect book under it within weeks (section 4.1), though only with the search written in C. In June 2020 the cap went to 100 MB, and Peter Cnudde estimated that a 22-ply book now fit easily.

**The rules moved.** Agents were tuned to limits that Kaggle kept changing, and each change reshuffled who counted as perfect:

| When | Seconds per move | Other change |
| --- | --- | --- |
| Early 2020 | 5 | 1 MB submissions |
| By September 2020 | 8, with 24 on the first step | 100 MB submissions since June |
| From late September 2020 | 2, with 60 on the first step | twice the CPU and memory ([185212](https://www.kaggle.com/competitions/connectx/discussion/185212)) |
| November 2022 | same | active copies per team capped, at 16 for a start ([367026](https://www.kaggle.com/competitions/connectx/discussion/367026)) |
| August 2024 | same | 9 active copies; a game roughly every four minutes instead of every hour ([530344](https://www.kaggle.com/competitions/connectx/discussion/530344)) |

The cut from 8 to 2 seconds hurt most. Taaha Khan had a working perfect agent before it, and said the change "pushed my agent just out of the search range to be perfect".

**The rolling leaderboard.** ConnectX is a Getting Started competition with no prize ("knowledge" only) and an API deadline of 2030-01-01. Kaggle's launch-day announcement set the rules: a submission older than two months is invalidated, and a team with no recent submission drops off. So **there is no final ranking**. On 2026-12-30 the board held 372 teams, led by Shubhaang Kataruka (1224.5), Ertuğrul Özer (1220.9) and Maximilian Nicholson (1208.6). None of the three teams that led in October 2026 was still listed. Ratings from different years do not compare: the top score was about 1600 in October 2020, above 3300 in March 2025, and about 1220 now. A μ/σ rating only means something relative to its pool.

## 3. The scorecard

Nothing was ever finalised, so "standing" is what each source said at the time, not a Kaggle ranking. "Top" here means the best-documented entries by reported standing. The rows run roughly in time order.

| Standing (as reported) | Who | Family | Key idea | Source |
| --- | --- | --- | --- | --- |
| "briefly" 1st, early 2020 (self-reported) | Tom Van de Wiele | Deep RL | One small convnet for both seats, greedy, no search at play time | [129145](https://www.kaggle.com/competitions/connectx/discussion/129145), [Halite writeup](https://www.kaggle.com/competitions/halite/discussion/183543) |
| "dominated the leaderboard for two months", to April 2020 | zz! (lililil, dott1718) | Search | Perfect C alpha-beta with a book under 1 MB | [141242](https://www.kaggle.com/competitions/connectx/discussion/141242) |
| 5th in February 2020, "top 10 positions" later | Neil Slater | RL + search | Self-play Q-learning, with negamax in training and in play | [132232](https://www.kaggle.com/competitions/connectx/discussion/132232), [151280](https://www.kaggle.com/competitions/connectx/discussion/151280) |
| rank 5, 2020-06-04 | Connect4-AlphaZero (Baidu's PARL) | Neural net + MCTS | Open-source AlphaZero baseline | [notebook](https://www.kaggle.com/code/connect4alphazero/alphazero-baseline-connectx) |
| leading, 2020 | Peter Cnudde | Search | From a supervised ResNet hybrid to just over 300 lines of C | [188305](https://www.kaggle.com/competitions/connectx/discussion/188305), [158614](https://www.kaggle.com/competitions/connectx/discussion/158614) |
| called perfect by Peter Cnudde, August 2020 | Joel Cartwright | Search | Compressed playbooks, weak win/loss negamax | [158614](https://www.kaggle.com/competitions/connectx/discussion/158614) |
| rank 1 to 2, score ~1600, Oct 2020 (self-reported) | Taaha Khan | Search | 19-ply opening book (~1 MB) + bitboard Negamax in Python | [188305](https://www.kaggle.com/competitions/connectx/discussion/188305) |
| 3rd, 1465, Oct 2020 (self-reported) | glazed | Search (MCTS) | MCTS with playouts that adapt as they run | [notebook](https://www.kaggle.com/code/glazed/monte-carlo-w-adaptive-playouts) |
| 3rd, 1534.0, Feb 2022 | cobase2010 | Search | 24-ply book (3 MB) with MTD(f) null-window search | [310075](https://www.kaggle.com/competitions/connectx/discussion/310075) |
| 6th, 1475.3, Feb 2022 | magicsany | Search + mined table | Alpha-beta plus a table of "hard" positions from its own games | [310075](https://www.kaggle.com/competitions/connectx/discussion/310075) |
| 1st row in the July 2022 table | Tony Robinson | Search | Exact book and MTD(f), plus a bandit for the losing seat | [336263](https://www.kaggle.com/competitions/connectx/discussion/336263), [335890](https://www.kaggle.com/competitions/connectx/discussion/335890) |
| 1st row in the January 2023 table | tajbor | Neural net + MCTS | "a plain alpha zero implementation so not perfect" | [367026](https://www.kaggle.com/competitions/connectx/discussion/367026) |
| "currently top 6" (self-reported, Sep 2024) | omikad (Sergey Pastukhov) | Neural net (PROBS) | Q network trained for one night, no book | [532822](https://www.kaggle.com/competitions/connectx/discussion/532822) |

Read the family column top to bottom: exact search and learned agents arrived in the same weeks. Search then held the perfect tier, but learned agents never went away, because the ladder does not only reward perfection.

![Technique matrix: alpha-beta is shared by 8 of 12 entries, an opening book by 7, play aimed at the field by 6](/imgs/blogs/kaggle-connectx-solutions-17.webp)

Read the matrix by rows. Alpha-beta is used by 8 of 12 documented entries and an opening book by 7. The bottom rows (second-seat play aimed at the field, several copies submitted) are not about solving Connect Four at all; they are about the ladder, and they become the whole story once the top is perfect.

## 4. The winning solution, explained

With no official winner, "the winning solution" means the perfect agent as a design. Three people documented it, and they converge: lililil of team zz! (April 2020), Taaha Khan (October 2020) and Peter Cnudde (both threads, plus a public solver repository). This section takes the design apart in the order you would build it.

The intuition: an expert who has memorised the openings and calculates from the middle game on, where calculation finishes in time.

![Where the moves come from: plies 1 to 14 from a complete book, 15 to 19 from a partial book, the rest from live search](/imgs/blogs/kaggle-connectx-solutions-3.webp)

The bar is to scale over the 42 plies of a full game: the book covers less than half of it.

### 4.1 The first perfect agent: zz! under 1 MB

zz! got there first, under the harshest limits: 1 MB in total and 5 seconds a move. lililil's summary is modest ("there's nothing so cool in our agent. Yes, it's perfect, but it's just an optimized alpha-beta + an opening book"), and dott1718 credits lililil with solving the task. The clever part is the rule for what to store ([141242](https://www.kaggle.com/competitions/connectx/discussion/141242)):

1. **Never store a terminal or forced position.** If you can win in one move, or must block one, a one-ply check finds the move.
2. **Store everything else up to 12 checkers.** These are the positions a search cannot finish in time.
3. **From 13 to 26 checkers, store only positions you are not winning.** Along your own best line these are rare.
4. **If a position is in that range and missing from the book, you know it is won.** So search only for a win, any win.

![The zz! rule on a scale of 0 to 42 checkers: store all to 12, store only non-winning to 26, then search](/imgs/blogs/kaggle-connectx-solutions-18.webp)

Rule 4 is the trick worth stealing: **a missing key is information**. The book tells the search the answer even when it holds nothing, and the search only has to find a move that realises it. Each entry costs 49 bits for the position plus 3 for the column, so 8 bytes. The C code travels as a base64 string inside the Python file, is written to disk and loaded with `ctypes`.

**Assessment.** This is the most elegant design in the competition, because the storage rule and the search window are two halves of one idea. It is also the one most shaped by its limits: with 100 MB nobody needs rule 3. The transferable lesson is to store what is expensive to recompute, not what is common.

### 4.2 Taaha Khan's opening book

Taaha Khan's book holds 19 plies. Plies 1 to 14 contain every reachable position; plies 15 to 19 only contain "losing, tying, and close games", the same filter idea as zz!. The scores came from a modified version of the C++ solver at connect4.gamesolver.org, with four space savers:

1. **Only store positions reachable under your own optimal play**: at each of your plies, one branch out of up to seven.
2. **Skip forced, instantly won and terminal positions.**
3. **Make the commonest value the default**: drop every entry whose value is "3" and return 3 on a miss, which made the book about 15% smaller ([158614](https://www.kaggle.com/competitions/connectx/discussion/158614)).
4. **Compress**: pickle, zlib, base64, about 1 MB in total.

The first saver does nearly all the work. Joel Cartwright counted it: with every own move kept, there are 105,301 positions at ply 6; keeping one own move leaves 243. That is a factor of 433, against 1.15 for the default-value trick. Bensch added one more in the same thread: store only one of each pair of mirrored boards.

Generation was the slow part. Taaha Khan needed about 7 hours to score positions up to ply 11 on one process. Peter Cnudde's advice was to run on all cores (ray, or GNU parallel around the C++ binary), cache results in Redis between runs, and tune the solver's transposition table, because on that machine a **smaller** table that fits in CPU cache was faster than a large one.

### 4.3 The search: Negamax with alpha-beta

Beyond the book the agent searches. Alpha-beta carries two numbers down the tree, $\alpha$ (what the side to move is already guaranteed) and $\beta$ (the most the opponent will allow); once a move reaches $\beta$ the opponent would never allow it, so the node's remaining moves are skipped.

![Alpha-beta on a tiny tree: after the first branch sets alpha = 3, the other two branches are cut after one or two leaves](/imgs/blogs/kaggle-connectx-solutions-4.webp)

In the tree above, six of nine leaves are read and the root value still matches full minimax. The saving depends on **move ordering**, strongest branch first. Taaha Khan called move ordering "perhaps the most important aspect of alpha-beta searches" and used four orderings at once:

- **Static weights**: central and connected moves first.
- **History heuristic**: moves that caused cutoffs elsewhere go earlier.
- **Odd-even strategy**: threats on odd rows favour the first player and threats on even rows favour the second.
- **"Assuming the opponent isn't dumb"**: if a move is forced, search only that move.

Around it sits the standard machinery. A **transposition table** stores each position with an upper, lower or exact bound. A **weak evaluation** replaced the earlier hand-written heuristic: a win scores 1, a loss $-(43 - \text{ply})$, anything else 0. **First win** stops at any forced win, not the fastest. When playing first, the window is tightened to look only for wins.

The agent changed quickly, and the dates show what each step bought:

| 2020 | State of the agent |
| --- | --- |
| 2 September | 10-ply book, iterative deepening, about 18 to 22 levels deep |
| 9 September | Search perfect after ply 16; book still missing plies 11 to 15 |
| Late September | Limit cut from 8 s to 2 s; no longer perfect |
| 2 October | 19-ply book, writeup posted at rank 1 to 2 |
| Later edit | Iterative deepening dropped for a full 42-ply search, with a 10-ply fallback; under 0.3 s a move on Kaggle |
| 24 October | Numba on a few key functions; from over 0.1 s to under 0.05 s a move locally |

The edit is the punchline: once the code was fast enough, the time management could go. Peter Cnudde's reply makes the same point: "If you can make things fast enough, the code can get much simpler". Numba is a useful warning too. A month earlier, putting `@njit` on every helper had made the agent slower; it paid only on a few hot functions, compiled during the first move.

### 4.4 Bitboards: the board as two integers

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

Both small boards are draws (score 0). On 4 by 4, centre-first ordering actually reads more nodes: the tree is too small for ordering to pay. One column wider the tree is 54 times bigger (377,024 against 6,922 nodes), and centre-first cuts it by a factor of 2.6. On 6 by 5 my run did not finish within two minutes, which is the case for the opening book in one sentence.

### 4.5 The real thing: the solver core

No ConnectX team published its submitted search code. The next best thing is public: Pascal Pons's solver, which Taaha Khan modified to score the book and which several 2026 agents ship directly. Peter Cnudde keeps an optimised fork. This is the heart of its `negamax`, from [Solver.cpp](https://github.com/pcnudde/connect4/blob/e18d2ec6795b8252776905f94b3b7d179f0b00d7/Solver.cpp#L84-L106) (Pascal Pons, AGPL-3.0; comments shortened by me):

```cpp
MoveSorter moves;
for(int i = Position::WIDTH; i--;)
  if(Position::position_t move = possible & Position::column_mask(columnOrder[i]))
    moves.add(move, P.moveScore(move));

while(Position::position_t next = moves.getNext()) {
  Position P2(P);
  P2.play(next);  // opponent's turn in P2
  int score = -negamax(P2, -beta, -alpha);

  if(score >= beta) {
    // save the lower bound of the position
    transTable.put(key, score + Position::MAX_SCORE - 2 * Position::MIN_SCORE + 2);
    return score;
  }
  if(score > alpha) alpha = score;
}

// save the upper bound of the position
transTable.put(key, alpha - Position::MIN_SCORE + 1);
return alpha;
```

Four details separate this from the toy above:

- **`possible` holds only non-losing moves.** It is computed with bit operations before the loop, so forced replies cost nothing. This is Taaha Khan's "assume the opponent isn't dumb", done without a branch.
- **`moves.add(move, P.moveScore(move))` sorts by threats.** `moveScore` counts the winning cells a move creates. The loop runs over `columnOrder`, so ties stay centre-first.
- **The two `put` calls share one table slot.** Lower and upper bounds are shifted into separate number ranges, so a single small integer says both the bound and its kind.
- **The return at `score >= beta` is the whole of alpha-beta.** Everything else exists to make it fire on the first move tried.

Peter Cnudde then measured what each speed-up buys, solving all seven opening moves with no book on an M1 Max laptop ([342827](https://www.kaggle.com/competitions/connectx/discussion/342827)):

| Change | Seconds | Gain over previous |
| --- | --- | --- |
| Baseline, one thread | 403 | |
| One thread per opening move, separate tables (0.65 GB) | 112 | 3.6x |
| Same, small tables (0.04 GB) | 240 | worse |
| Same, huge tables (40 GB) | 65 | 1.7x |
| NEON SIMD for the winning-cell test | 57 | 1.14x |
| Compiler and popcount tweaks | 56 | 1.02x |
| Mirror symmetry plus MTD(f), from the comments | 50 | 1.12x |
| Better threading | 41 | 1.2x |

(The gains are my division of the published times.) The big wins are parallelism and memory, not cleverness inside the node: SIMD made the hottest function twice as fast and bought 14%. The table-size result also reverses the 2020 advice. On an Intel desktop a cache-sized table was best; on the M1, bigger was always better. **Assessment:** measure memory effects on the machine you will run on. And none of this helps on Kaggle, where 41 seconds on eight fast cores is still far from 2 seconds a move on a small server, so the book stays.

### 4.6 What the search costs in a real game

Peter Cnudde posted the log of one game by the leading C agent in October 2020 ([185212](https://www.kaggle.com/competitions/connectx/discussion/185212)). Each entry is one of the agent's 20 moves.

![Positions evaluated per move in one game: five book moves, one search of 140,521 positions, then almost nothing](/imgs/blogs/kaggle-connectx-solutions-19.webp)

Five moves come from the book and two are forced. Then a single search reads 140,521 positions in 11.8 ms, about 12 million positions per second. Every later move reads fewer than 900. Once the search has seen to the end of the game, there is little left to find out. The slowest step of the whole game is loading the book, at 231 ms. The clock that shaped every Python agent is irrelevant to this one.

### 4.7 The weak window, measured

Peter Cnudde and Joel Cartwright both fix alpha and beta at $-1$ and ${1}$, so the search separates only win, draw and loss. The ladder pays the same for a slow win. I added that switch, and the forced-move rule, to a version of the toy above that stores both bounds. The two changes are small:

```python
# weak window: start from (-1, 1) instead of (-N, N)
v = negamax(0, 0, 0, -1, 1)

# forced moves: if the opponent threatens to win, only look at the block
opp = cur ^ mask
block = [c for c in legal if won(opp | ((mask | (mask + BOTTOM[c])) ^ mask))]
legal = block[:1] or legal
```

```console
$ python3 -I weak.py 6 4
6x4 strong window        score=-1 nodes=1,799,193 time=  3.3s
6x4 weak window (-1, 1)  score=-1 nodes=1,601,462 time=  2.8s
6x4 weak + forced moves  score=-1 nodes=1,324,397 time=  3.8s
$ python3 -I weak.py 5 5
5x5 strong window        score=+0 nodes=1,749,324 time=  2.9s
5x5 weak window (-1, 1)  score=+0 nodes=1,436,588 time=  2.6s
5x5 weak + forced moves  score=+0 nodes=1,200,817 time=  3.8s
```

The weak window saves 11% to 18% of nodes here. That is modest because these boards are draws or late losses, where an exact score is already close to the weak one. The forced-move rule saves another 16% to 17% of nodes but costs **more** time, because in Python the extra win checks are slower than the nodes they avoid. That is Peter Cnudde's complaint about Python in miniature: node counts and seconds disagree, so profile first.

There is one argument against the weak window. Taaha Khan noticed that a $-1$/${1}$ agent "has the chance to just roll over and admit defeat", while an agent that delays its losses gives an imperfect opponent more moves to go wrong. The same post reports about 100 points between the best and worst of Taaha Khan's **perfect** agents. So search weakly where you are winning, and spend the saved time on losing well.

### 4.8 Assessment of the design

- **What carries the gain.** The split between book and search. Peter Cnudde's own versions show it: a pure Python negamax with an 8-ply book scored in the 1100s, a neural net for the few moves in between brought it to the mid 1300s, and C with a 12-ply book (24 plies for losing positions) made it perfect and shorter ([179022](https://www.kaggle.com/competitions/connectx/discussion/179022)).
- **What is optional.** Iterative deepening, heuristics, time checks. All vanish when the search reaches the end.
- **How fragile it is.** Very, at the edge: one rule change made a perfect agent imperfect. Later tables also show three Taaha Khan submissions losing 116 to 189 games from the first seat by February 2024, for reasons nobody posted.
- **What transfers.** The pattern does (cache the expensive prefix, compute the cheap suffix, let a cache miss carry meaning). The perfection does not, because it needs a game this small. The [search under a time budget post](/blog/machine-learning/learn-from-kaggle/game-agents-search-under-a-time-budget) follows the idea into games that cannot be solved.

## 5. The other top entries, one by one

### 5.1 Tom Van de Wiele: deep Q-learning, taught in public

In February 2020 Tom Van de Wiele published a [Colab](https://colab.research.google.com/drive/1igIrGSmr30FuWfJ-nMmCmIwgthT6AvqI) introducing deep RL on ConnectX, first with planted bugs as an exercise, then cleaned up. It "gets remarkably good at playing the game in less than 1 hour of training". The Halite writeup months later says deep RL "briefly helped me to the first spot in the ConnectX competition". These are not the same agent: the Colab "contains the foundations of my approach", and the code that reached rank 1 was never published.

**What.** The input is the board as three one-hot planes (empty, mine, theirs), always from the mover's side, so one network plays both seats. Three 3x3 convolutions with 32 filters feed a dense layer of 64 and seven outputs, about 28,000 parameters by my count. Each output has its own sigmoid, since values live in $[0, 1]$: win 1, draw 0.5, loss 0, no discounting. In January 2020 the submitted agents did no search at all: one forward pass, greedy, under 0.1 seconds.

| Setting | Value |
| --- | --- |
| Self-play games per iteration | 200 |
| Replay buffer | last 2,000 games |
| Exploration | 0.2, constant |
| Return steps and trace weight | 20 and 0.9 |
| Learning rate, batch size | 5e-4, 32 |

**The target.** Tom Van de Wiele called it Negamax-DQN; Agade pointed out the published name, [Minimax-DQN](https://arxiv.org/abs/1901.00137). In the $[0, 1]$ convention my value is one minus the opponent's best value after my move, so a one-step target reads

$$
y(s, a) = 1 - \max_{a' \in \mathcal{A}(s')} Q(s', a'),
$$

where $\mathcal{A}(s')$ is the set of legal moves for the opponent. The Colab goes further. It averages the targets from 1 to 20 steps ahead, with weight ${0.9}^i$ on step $i$, flips the sign on every other step, and **cuts the trace before any exploratory move**, because what happened after a random move says nothing about good play.

![One target built from three look-aheads: 0.4, 0.7 and 0.7 with weights 1, 0.9 and 0.81 give 0.589](/imgs/blogs/kaggle-connectx-solutions-26.webp)

The notebook has no licence, so here is my own pseudocode for its target function rather than the original:

```python
total = weight_sum = 0.0
weight = 1.0
for i in range(20):
    best = max(q[t + 1 + i][legal[t + 1 + i]])        # best reply, legal columns only
    total += weight * ((1 - best) if i % 2 == 0 else best)
    weight_sum += weight
    if game_over_after(t + i) or explored_at(t + i + 1):
        break                                          # cut the trace here
    weight *= 0.9
target = total / weight_sum
```

The words `legal columns only` hide the best bug story of the competition. In the first version the max ran over **all** 7 columns, including full ones. Agade spotted it, and the fix overwrites the Q-values of full columns before the max.

![Max over all columns picks the full column 3 and wrecks the target](/imgs/blogs/kaggle-connectx-solutions-10.webp)

A full column is never played, so its Q-value is never trained and can sit at any value, silently corrupting every target that sees it. Background: [deep Q-networks](/blog/machine-learning/reinforcement-learning/deep-q-networks-dqn) and [n-step returns](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) cover the two ingredients.

**Why it worked.** Rewards arrive only at the end of a game, and long returns carry them back 20 plies in one update instead of one ply at a time. The saved Colab output shows the mean reward against a random player rising from 0.64 to 1.0 over 1,400 games. That is the only strength number published for this agent, and beating random is a low bar.

**Assessment.** As teaching material this is the most influential post of the competition; dott1718 thanked Tom Van de Wiele for it by name. As an approach it has a ceiling, and section 5.3 measures it.

### 5.2 Neil Slater: Q-learning with a search on top

Neil Slater is often listed as the pure RL entry. The agent was a hybrid, held 5th place at a rating near 1270 in February 2020, and won 67% as second player in a May 2020 table of agents above 1300 ([151280](https://www.kaggle.com/competitions/connectx/discussion/151280)).

**What.** A small Q-network (about 15,000 parameters in January 2020) learns from self-play, with one global value that the first player maximises and the second minimises. At play time two searches run in order, as described later on [AI Stack Exchange](https://ai.stackexchange.com/a/34503):

1. A deep minimax, 12 plies for example, that only knows win, loss and "unresolved".
2. If that does not settle the game, a 3-ply minimax with the network's values at the leaves.

**The budget** was tiny. The best agent of May 2020 saw 130,000 games: 10,000 to fill the replay buffer, 80,000 of self-play and 40,000 of "tournaments" ([151371](https://www.kaggle.com/competitions/connectx/discussion/151371)). It ran on an old i7 laptop without a GPU, a week or two per agent.

**The twist** is the tournaments: the agent plays all of its previous versions, and only the games it fails to win go into the replay buffer.

![Only non-wins from tournaments go into the replay buffer](/imgs/blogs/kaggle-connectx-solutions-11.webp)

**The measurements.** Peter Cnudde had released 1,000 solved positions as a test set ([132232](https://www.kaggle.com/competitions/connectx/discussion/132232)). A "perfect" move keeps the exact best score; a "good" move only keeps the win, draw or loss. Neil Slater published both an ablation and a training curve:

| Agent | Perfect moves | Good moves |
| --- | --- | --- |
| Same network, 1-ply | 0.725 | 0.933 |
| Same network, 3-ply search | 0.775 | 0.949 |

| Training games (a newer network) | 10k | 20k | 30k | 40k | 50k |
| --- | --- | --- | --- | --- | --- |
| Points against 21 test opponents (max 42) | 30.89 | 31.11 | 34.50 | 36.35 | 37.31 |
| Perfect moves | 0.731 | 0.755 | 0.770 | 0.773 | 0.781 |
| Good moves | 0.924 | 0.933 | 0.940 | 0.933 | 0.945 |

Two extra plies of search are worth 5 points of perfect moves, the same as going from 10,000 to 50,000 training games. Search is the cheaper half of the hybrid.

**The blind spot.** As second player the agent learned to answer the centre opening with "34" rather than the theoretically best "33", "presumably" because that line beat its earlier versions. Neil Slater also explained why other RL agents were weak there: any scoring that rewards delaying a loss makes self-play prefer "33", so the network sees few "34" games. The training distribution becomes the weakness.

**Assessment.** An honest, cheap and strong hybrid with a flaw its author named: the first search can reject a branch for good reasons, and the second search then prefers it because the network misjudges it. Neil Slater's own verdict is that for a perfect agent "you are better off skipping the self-learning approach".

### 5.3 Peter Cnudde: from a neural hybrid to 300 lines of C

Peter Cnudde wrote both kinds of agent, which makes this the best controlled comparison in the competition.

**The hybrid (February to April 2020).** An opening book for the first 8 plies, a 7-layer ResNet (about 135,000 parameters) for the middle, and a pure-Python negamax that was perfect from about ply 20. The network was **supervised**, not RL: a regression on about 30 million solved positions, 20 epochs of 9 minutes on a 2080 Ti ([151371](https://www.kaggle.com/competitions/connectx/discussion/151371)). It peaked at 1366 and was "#2 of the competition for quiet a while". On the test set it scored as follows by thinking time:

| Seconds of negamax after the network | 0 | 0.25 | 0.5 | 1 | 2 | 4.5 |
| --- | --- | --- | --- | --- | --- | --- |
| Good moves | 0.939 | 0.984 | 0.987 | 0.986 | 0.988 | 0.992 |

A quarter of a second of exact search removes about three quarters of the network's errors, and the next four seconds remove half of the rest. What remains is about 1% of positions, and 1% is a lot in a game of 20 moves:

![Good moves per position against the chance of 20 good moves in a row: 93.9% becomes 28%, 99.2% becomes 85%](/imgs/blogs/kaggle-connectx-solutions-21.webp)

Peter Cnudde made this argument in 2020: at 94% per move about 29% of games are clean, at 99% about 81%. It assumes errors are independent and that a careful opponent punishes each one. This is the measured reason why networks lost to solvers here: they are excellent per move, and a game is a product of moves.

**The C agent (from mid 2020).** After zz! explained their design, Peter Cnudde ("I did not think of using a C implementation") replaced everything with just over 300 lines of C: bitboards, alpha-beta with move sorting, a hand-written hash map, and a 12-ply book, extended to 24 plies for losing positions. No network. For the new 100 MB cap, a 22-ply book came to 11,665,626 positions in 59,653,024 bytes, about 5.1 bytes per position.

**The second-seat experiment.** Four agents ran side by side, identical except for the reply to a centre opening.

![Four identical agents: the 35 reply beat the theoretically best 33](/imgs/blogs/kaggle-connectx-solutions-8.webp)

"33" is the theoretically best reply, because it loses as late as possible. Yet "35" scored highest in both snapshots (1434.5 and 1445.3) and "33" sat 66 to 69 points below it. The idea came from lililil, whose "34" had "forced many good agents to make a mistake".

**Assessment.** The hybrid was a clever answer to a limit that did not exist: nobody had said C was forbidden. Peter Cnudde later called the detour lucky, because it forced "some clever neural nets". For practice the lesson is blunt: before you train a model to approximate a function, check whether a faster language lets you compute it.

### 5.4 Joel Cartwright: how big a book can be

Joel Cartwright mapped the size constraint best ([158614](https://www.kaggle.com/competitions/connectx/discussion/158614)), and in August 2020 Peter Cnudde counted this agent among the perfect ones. **What:** each entry is a base-3 board plus a 3-bit optimal column, mirrored boards are merged (both ideas from [blog.gamesolver.org](http://blog.gamesolver.org/solving-connect-four/06-bitboard/)), zlib goes on top, and a weak $-1$ / ${1}$ negamax in pure Python takes over beyond the book.

| Playbook depth | 15 | 17 | 19 | 21 | 23 | 25 | 26 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Size (KiB) | 848 | 2,660 | 7,732 | 19,880 | 44,652 | 95,144 | 161,664 |

![Book size by depth: filtered books sit far below full playbooks](/imgs/blogs/kaggle-connectx-solutions-9.webp)

The size grows by about 2 to 3 times every two plies and crosses the 100 MB cap at depth 26. Depth 15 was not enough for perfect play with this search on Kaggle's servers; Peter Cnudde thought 20 "should be plenty". cobase2010's 24-ply book at about 3 MB sits roughly 30 times below the curve at the same depth. Filtering is the likely reason, but neither author published the full rule, so treat the gap as an upper bound.

**Why it matters.** The table turns "how deep should the book be?" into a trade you can read off: every two plies you add to the book cost 2 to 3 times the space and save the search two plies at its most expensive end.

**Assessment.** The packing is neat but not where the gain is. Mirror merging can at best halve the book, while refusing to store your own bad moves cut Joel Cartwright's ply-6 count by a factor of 433. There is a practical cost too: larger books brought a growing number of timeouts on the first move, until decoding was done once and kept in memory.

### 5.5 cobase2010: a deep book and MTD(f)

**What.** A 24-ply book, "probably overkill" by its author's account ("a 14-16 ply book probably will do"), kept because it was only 3 MB, with [MTD(f)](https://people.csail.mit.edu/plaat/mtdf.html) search. MTD(f) never asks for the value directly. It guesses $g$, runs alpha-beta with the narrowest possible window to learn whether the value is at least $g$, moves the guess, and repeats until lower and upper bound meet. **The Python-specific trick** is at the root: if one move is already known to be best, return it without scoring the other six, because expanding every child "will take forever using python".

![Book move at the root, then null-window probes pin the value](/imgs/blogs/kaggle-connectx-solutions-12.webp)

**Why it works here.** Each probe prunes far harder than a full window, and the transposition table carries work from one probe to the next. Connect Four has only a few dozen possible scores, so few probes are needed. How much is it worth? Peter Cnudde added MTD(f) to the solver of section 4.5 and gained 3 seconds out of 56, about 5%.

**Assessment.** 3rd place at 1534.0 in February 2022 came from the exact book, not from MTD(f). The algorithm is elegant and easy to bolt on once a transposition table exists, but with good move ordering and a weak window most of its benefit is already taken. The root shortcut is worth more in Python, because it skips precisely the bad moves whose refutation takes longest.

### 5.6 magicsany: mine your own replays

**What.** The writeup opens with a disclaimer: "My agent is not "perfect"". It is a basic alpha-beta negamax in Python plus a lookup table for "hard" positions. magicsany downloaded the agent's games, found the positions that confused it, and precomputed the best move for those. Top agents were deterministic "to the best of my knowledge", and the space of optimal games is small, so "about 12 moves per agent" were enough.

![Confusing positions go into a table; ties go off-centre](/imgs/blogs/kaggle-connectx-solutions-13.webp)

**A tie-break worth stealing.** Among equally good moves the agent takes the one away from the centre, which "seems to increase chances of winning when playing second". magicsany's guess is that it upsets the move ordering other agents use.

**What it bought.** 6th place at 1475.3 in February 2022, from a search that could not finish every position in time. The limits show in Tony Robinson's July 2022 table: all 11 magicsany submissions lost 7 to 22 games from the first seat, where a perfect agent loses none.

**Assessment.** This is overfitting used on purpose, and on a ladder it is rational: you meet the same few opponents again and again. It breaks when a new opponent arrives or an old one starts to randomise, as Tony Robinson's did by July 2022. As engineering it transfers well. Replaying your own failures into a fix list beats guessing which cases are hard.

### 5.7 glazed: MCTS with playouts that learn

glazed ran the strongest classical **Monte Carlo** agent. The best version, with tree search and an opening table, was 3rd at 1465 in October 2020. It stayed private "rather than ... risk ruining people's fun", but glazed published "the most interesting part" as a [notebook](https://www.kaggle.com/code/glazed/monte-carlo-w-adaptive-playouts) that scored 1240 on its own.

**What the notebook does.** Plain Monte Carlo plays random games from each move and counts wins. This version makes the random games less random:

1. **Sensible playouts.** Take a win, block a loss, never play directly under a cell the opponent needs.
2. **All moves as first (AMAF).** A playout's result is credited to *every* free choice that colour made in the game, not only the first, so one playout updates many statistics at once.
3. **Adaptive choice.** Each playout move is picked by a PUCT rule over those statistics, with a prior from a linear model on 73 binary features. Playouts improve as the search runs.
4. **Speed.** Compiled with Numba, up to 30,000 playouts per move.

**The benchmark.** In February 2020 glazed tested six variants on Peter Cnudde's positions, doubling the thinking time from 5 ms to 1.28 s:

![Good moves against thinking time: random playouts stall at 0.89, MCTS climbs to 0.964, network plus exact search starts at 0.984](/imgs/blogs/kaggle-connectx-solutions-20.webp)

Random playouts stop improving at 0.89: more samples of bad play converge to the wrong answer. Better playouts raise the plateau to about 0.92. Only the tree version keeps climbing, to 0.964, because a tree converges toward minimax. And the network plus exact search is above all of them within a quarter of a second. (The two authors used different laptops, so compare shapes, not milliseconds.)

**The opening table** was aimed at one rival, Connect4-AlphaZero, whose replies were predictable. By 2022 an old version of the agent scored 1377.3 after about two days.

![MCTS visit counts, and a book steering into AlphaZero's weak line](/imgs/blogs/kaggle-connectx-solutions-14.webp)

glazed was careful about it: the table "**should** win most games against it, even though it's not much stronger". Taaha Khan had earlier done the same to glazed's agents.

**Assessment.** The adaptive playouts are the best idea in the competition that did not win. They need no training and no solver, so they transfer to games where neither exists. In Connect Four they are beaten by arithmetic: near the end of the game 20 plies can be searched exactly, and a sampled estimate cannot compete with a proof.

### 5.8 Tony Robinson: a perfect agent, then a bandit for the losing seat

Tony Robinson started out wanting a Connect Four app for a smartwatch, and ended up as the ladder's main analyst.

**The exact half.** The March 2022 version was plain Python and NumPy: a book of the first 14 plies plus positions 14 plies from the end. The final design ([336263](https://www.kaggle.com/competitions/connectx/discussion/336263)) is simpler to reason about. Store every position up to ply 14, and every later one that still has more than 20 plies to go. Then "my search only has to search a maximum of 20 moves". The book is one Python dictionary and the submission 2.5 MB. Two optimisations remain: two bit arrays for the board, worth "a factor of about 5 in speed", and MTD(f). The advice for beginners is to skip both and store more. The solved values behind it are public as a [dataset](https://www.kaggle.com/datasets/tonyrobinson/connect-x-state-action-value) of about 134 million positions, which later agents build on.

**The bandit half.** From the second seat every move loses against perfect play, so the exact values no longer rank them usefully. Tony Robinson treats each column as an arm of a **multi-armed bandit**. Archived games give wins and losses per column, which define a beta distribution. Drawing from all of them 256 times offline, and counting which column came out on top, gives play probabilities that go straight into the book.

![Plies stored and searched, and a second-seat bandit turning win and loss tallies into play probabilities](/imgs/blogs/kaggle-connectx-solutions-23.webp)

At run time the agent looks up the row and calls `random.choices`. If it can win, the row holds a single certain move. If it is losing, the agent explores, and those games feed the next version.

**The watch app** is the clearest real code any top player published. This is its search, from [four_in_a_row.py](https://github.com/drtonyr/wasp-os/blob/89be0be23c2087ee66227ff7fc591377b54a3021/apps/four_in_a_row.py) (Tony Robinson, LGPL-3.0-or-later; whitespace tidied):

```python
def _swapmin(bitNext, bitLast, low, depth, lob, upb):
    sumLow = sum(low)
    # list all the legal moves
    legal = [ n for n in _searchOrder if low[n] != _NROW ]
    # see if we can win
    for x in legal:
        if _gameOver(_bitmapSet(bitNext, x, low[x])):
            return (_NBOARD - sumLow + 1) // 2, x
    # easy wins done, quit now if at search depth or end of board
    if depth == 0 or sumLow == _NBOARD:
        return 0, -1 # -1 is not right but DRAW will catch it
    # if can't win then see if we have to block
    for x in legal:
        if _gameOver(_bitmapSet(bitLast, x, low[x])):
            legal = [ x ]
            break
    bestv = _NBOARD
    for x in legal:
        lowp = bytearray(low) # bytearray used as copy.copy()
        lowp[x] += 1
        v, _ = _swapmin(bitLast, _bitmapSet(bitNext, x, low[x]), lowp, depth-1, -upb, -lob)
        if v < bestv:
            bestv, bestx = v, x
            upb = min(upb, bestv)
            if bestv <= lob:
                break
    return -bestv, bestx
```

Reading it in order: `low` holds the height of each column, so its sum is the ply number. The first loop takes an immediate win and scores it by how early it comes. The depth test returns 0, "unknown", when the search runs out. The second loop is the forced-move rule: if the opponent could win at `x`, only `x` stays legal. The last loop is alpha-beta written as a minimum over the **opponent's** value, which is why the sign flips on the way out. The two bitboards swap places at each call, so one function serves both players. There is no transposition table, because the watch has no room for one.

**What failed.** "Masking" (merging positions that differ only in dead pieces) was dropped: checking it was slow and it shrank the book by only "a few percent".

**Assessment.** The bandit is the one place in this competition where learning from data clearly paid, and it sits exactly where solving stops helping. By October 2025 one submission won 27% of its second-seat games while losing none from the first. Part of that is a weaker pool, and Tony Robinson called an earlier 60% estimate "an overestimate". The design transfers to any setting where exact analysis says "all options are equally bad": let observed outcomes break the tie.

### 5.9 Connect4-AlphaZero and tajbor: AlphaZero on the ladder

**Connect4-AlphaZero** is the public baseline from Baidu's PARL team: a [notebook](https://www.kaggle.com/code/connect4alphazero/alphazero-baseline-connectx) and [training code](https://github.com/PaddlePaddle/PARL/tree/89fc1ba5aa508f49fd84c4ae4a05c4a61954ac41/benchmark/torch/AlphaZero) under Apache-2.0. The notebook reports score 1391 and rank 5 on 2020-06-04.

| Setting | Value |
| --- | --- |
| Network | 4 convolutions of 64 channels, two dense layers, policy and value heads |
| Self-play per iteration | 500 games on 25 CPU actors |
| MCTS simulations per move | 800 in training; by the clock at play time |
| Promotion test | 50 games, new network needs 60% |
| Training time | about 1 day for 25 iterations |

**Why it stopped where it did.** The training curves in the repository flatten after about a day: perfect moves peak near 0.75 and good moves near 0.95 (my reading of the plots). That is level with Neil Slater's laptop-trained network plus a 3-ply search. The compute bought no extra accuracy.

**tajbor** went further with "a pure alpha-zero implementation, I don't use anything else like opening book". In January 2023 it was the first row of Tony Robinson's nightly table, at 1528.67, ahead of two perfect agents. It was not perfect: 19 losses in 663 first-seat games. But from the second seat it drew 107 of 683 games, where the perfect agent just below it drew 1 of 948. An agent that never proved anything topped the board by not losing the games it was meant to lose.

**Assessment.** AlphaZero is the wrong tool for a solved game and still reached first place on the right day. That says more about the ladder than about AlphaZero. For learned search at full strength see [MuZero](/blog/machine-learning/reinforcement-learning/muzero-mastering-games-without-rules).

### 5.10 omikad: PROBS, a search that trains a network

In September 2024 omikad (Sergey Pastukhov) shared a [notebook](https://www.kaggle.com/code/omikad/connectx-with-probs) titled "(currently top 6)", with a model trained "for one night, without parameters search, no open book". The algorithm is [PROBS](https://arxiv.org/abs/2404.16072), with an MIT-licensed [repository](https://github.com/omikad/probs).

**What.** PROBS keeps two networks. $V(s)$ predicts the final result. $Q(s, a)$ predicts what a small search would return for each move. One iteration plays games with $Q$, fits $V$ to the results, then grows a limited search tree from each stored position and uses its values as new targets for $Q$. The name says beam search, but the code uses a **best-first queue**: always expand the open position with the highest $Q$, wherever it is in the tree, until a budget of expansions runs out.

![PROBS expands the node with the highest Q next, scores leaves with V, and backs values up as new targets for Q](/imgs/blogs/kaggle-connectx-solutions-22.webp)

The core loop, from [probs_impl_train_q.py](https://github.com/omikad/probs/blob/70a2e2eef31cb9898aeff0ea9ba667fd56cbc395/python_impl_generic/probs_impl/probs_impl_train_q.py#L141-L185) (Sergey Pastukhov, MIT; shortened, with `...` where I cut):

```python
while len(beam) > 0:
    if expanded_cnt >= num_q_s_a_calls and beam[0][0] != MIN_INF:
        break
    expanded_cnt += 1

    __neg_q_s_a, __counter, node, depth = heapq.heappop(beam)
    ...
    for action in node_env.get_valid_actions_iter():
        ...
        if depth < max_depth:
            kid_priority = MIN_INF if depth == 0 else -action_values[action]
            heapq.heappush(beam, (kid_priority, heap_counter, kid, depth + 1))
            heap_counter += 1
```

`heapq` pops the smallest key, so priorities are stored as minus $Q$. Children of the root get minus infinity and are always expanded, because otherwise, as the author's comment says, "Q will learn its own predictions". Every child is added to the tree; those never expanded still get a score from $V$.

**Budgets.** The Kaggle model is a residual network of about 410,000 parameters, trained for about 8 hours on one 4090, with 100 expansions per training position. In the paper, networks of 10,000 and 100,000 parameters trained for 100 iterations beat a three-step lookahead player (Elo 1603) even when their training search was only 2 plies deep. That is the claim worth remembering: $Q$ accumulates knowledge from beyond its own search depth. The paper reports no comparison with AlphaZero.

**What actually runs on Kaggle** is less elegant. The submission ships only $Q$ and searches again at play time, with 2.85 seconds and 5,000 nodes per move. Reading the code, the batching loop checks the wrong length, so it empties the whole queue each round. In effect it expands the tree level by level and ignores the priorities. I read this from the source and did not run it.

**Assessment.** The training idea is good, cheap and general, and one night on one GPU for a top-6 claim is the best strength per hour of any learned agent here. The inference bug suggests there was more to gain. It remains imperfect play: a month later another player called it the best of the "imperfect" models on the board.

### 5.11 The 2026 field: solvers for everyone

By late 2026 the solution is a download. Judbut counted about 30 perfect agents in November, four times as many as four months earlier ([763473](https://www.kaggle.com/competitions/connectx/discussion/763473)). Tony Robinson's explanation was "a flood of code available". Most of the December 2026 top 10 has published nothing, but three entries have, and each does something new.

**2swap's grid (Ertuğrul Özer, 2nd at 1220.9).** The [notebook](https://www.kaggle.com/code/ozertuu/2swap-s-connect4-starter-notebook) is a near copy of [hydroshiba's](https://www.kaggle.com/code/hydroshiba/2swap-s-connect4-weak-solution-method), built on 2swap's [WeakC4](https://github.com/2swap/WeakC4) data (GPL-3.0). It does **no search at all**. About 1.73 million stored positions lead either to a move or to a "steady state": a 6 by 7 grid of priorities that wins the rest of the game by rule. Win if you can, block if you must, otherwise play the lowest priority that appears exactly once among the playable cells.

![A mid-game board with a priority digit on each playable cell; the lowest digit that appears once is played](/imgs/blogs/kaggle-connectx-solutions-25.webp)

This compresses a proof instead of a table of answers: one grid replaces every position that could follow. It only covers the winning seat, and the submission still weighs 77.86 MB.

**Exact books plus a tie-break (DJ Carl Joseph Lee, 5th at 1188.8).** This [notebook](https://www.kaggle.com/code/djcarljosephlee/connectx-exact-books-and-bounded-search) combines the Pons solver with 6.48 million book rows built from Tony Robinson's dataset. In a lost opening it compares moves that lose about equally late, and prefers the one that leaves the opponent few winning replies, a broad board, and no single obvious answer. The author calls it "an engineering heuristic, not a theorem".

**A trap book (sch0118, 9th at 1179.0).** The [notebook](https://www.kaggle.com/code/sch0118/connectx-always-wins-going-first-hunts-errors) uses 2swap for the first seat and claims an exhaustive check of 8,933,890 positions without a loss or draw. For the second seat, a book of 180,361 positions rates how likely a depth-limited opponent is to go wrong. Its best lesson is a failure: version 4 beat search bots 36 times out of 36 but dropped from 9 wins to 1 in 16 games against a near-perfect one, because draws were counted as full successes. Weighting a draw at 0.5 fixed it.

qq290637843, 2nd in October 2026, does the same in one line: use the Pons solver, and when losing pick at random among moves that lose no faster than a threshold ([751567](https://www.kaggle.com/competitions/connectx/discussion/751567)).

**Assessment.** The first seat is finished; it is a library call. All the remaining craft is in modelling how imperfect opponents fail, which is the subject lililil raised in April 2020.

### 5.12 Other writeups, by approach

These posts describe an agent without reporting a top standing. The forum has 289 topics, so treat the list as broad rather than complete.

- **Learned agents (PPO, DQN).** Dennis tuned stable-baselines3 PPO with optuna and a stride-1 CNN, reaching 85% against the built-in negamax ([250056](https://www.kaggle.com/competitions/connectx/discussion/250056)). Joseph AMIGO trained PPO on a modified envpool simulator, best under 1020 (25th) ([339789](https://www.kaggle.com/competitions/connectx/discussion/339789)). Andi Qu's DQN scored about 700 and lost to short rule-based agents ([128147](https://www.kaggle.com/competitions/connectx/discussion/128147)). Howard Liao ([562078](https://www.kaggle.com/competitions/connectx/discussion/562078)) and LazyUnicorn ([611542](https://www.kaggle.com/competitions/connectx/discussion/611542)) each documented getting a PPO policy past the 2-second limit: load weights once into a global, pure PyTorch, random-move fallback. The common thread is that policy-only agents without search stay far from the top.
- **A teaching ladder.** dott1718 of zz! published a [workshop notebook](https://www.kaggle.com/code/dott1718/kdb-workshop) that climbs from rules to depth-5 minimax, LightGBM and DQN on an 8 by 7 board. The tree agent wins 0.925 of its round-robin games, the DQN 0.650, the rules 0.625. The conclusion: "a relative simple *search tree* can become extremely challenging to beat".
- **Heuristic minimax.** Anshul Agrawal's 2-step lookahead outscored the 3-step one by about 100, and 4-step timed out ([162105](https://www.kaggle.com/competitions/connectx/discussion/162105)). Petr Kushnir shared alpha-beta to get past "4 steps ahead" ([384946](https://www.kaggle.com/competitions/connectx/discussion/384946)). Michal Alenowicz's heuristic minimax "barely" passed 900 ([572398](https://www.kaggle.com/competitions/connectx/discussion/572398)).
- **Rules.** Brian's greedy agent takes wins, blocks losses, else extends its longest chain ([124423](https://www.kaggle.com/competitions/connectx/discussion/124423)); Gordon Henderson shared a first notebook without describing the method ([169396](https://www.kaggle.com/competitions/connectx/discussion/169396)).
- **Bitstrings, early.** Gilles Vandewiele's January 2020 post introduced many players to the bitboard ([125035](https://www.kaggle.com/competitions/connectx/discussion/125035)). It came from a student contest, and there was no working ConnectX submission behind it at the time.
- **Many layers, no exact core.** Nir Aberman's 2026 agent stacks a book from win rates, about 11.5 million looked-up positions, PVS and an MCTS fallback, yet sits between 850 and 1030 with 1,112 draws in 2,396 games ([724805](https://www.kaggle.com/competitions/connectx/discussion/724805)). The tables work (96.7% wins over the version without them). Tony Robinson found the gap: the book is statistical, not exact, and the search does not reach the end of the game.

### 5.13 The top of the ladder: two seats, and a coin that was not always fair

In February 2022 Tony Robinson guessed that "all of the top 6 on the leaderboard have perfect solutions" ([310075](https://www.kaggle.com/competitions/connectx/discussion/310075)). The guess was wrong in detail: magicsany denied it two weeks later, and the leader, Andrej Marinchenko, turned out to lose from the first seat too. But the discussion became the best analysis of a rolling ladder on Kaggle.

A perfect agent wins every game it starts. So look at the seats separately, as Tony Robinson's tables do ([335890](https://www.kaggle.com/competitions/connectx/discussion/335890), [478143](https://www.kaggle.com/competitions/connectx/discussion/478143), [609079](https://www.kaggle.com/competitions/connectx/discussion/609079)):

![Win rate going first and going second for seven top submissions: all high from the first seat, 0.6% to 27% from the second](/imgs/blogs/kaggle-connectx-solutions-24.webp)

From the first seat most rows sit near 100%. From the second they run from under 1% to 27%. (Win rates are my arithmetic from the published counts.) Peter Cnudde's perfect agent won 1% as second player in July 2022, while Tony Robinson's bandit won 19%. That gap is skill of a kind, and it is the only kind left.

The rest is seating. magicsany's summary: "The agent score only depends on the percentage of time the agent plays first", and that percentage "follows mean-reverting random walk, so the more agents you have the better your maximum score will be." Peter Cnudde disagreed in part (exploiting imperfect opponents still counts), then ran the experiment: "My 4 identical perfect agents that I launched 10 days ago are now separated by 120 points."

**Was the coin fair?** One of Tony Robinson's submissions had played first in 83 of 109 games. With a fair coin the chance of that is ${2.0 \times 10^{-8}}$; I recomputed it and it matches. glazed answered "P hacking": with many agents, some streak is expected. Tony Robinson first accepted that, then changed sides when the same agent reached 216 of 305, a chance of about ${1.2 \times 10^{-13}}$: "that's not luck, that's bias" ([124392](https://www.kaggle.com/competitions/connectx/discussion/124392)). A histogram over all submissions showed most near 50% and a thin tail far above. So for a while the matchmaker itself favoured some submissions. By March 2025 Tony Robinson had not seen the bug for over a year.

Even with a fair coin, identical agents drift apart. Here is an illustrative toy: 12 clones of one perfect agent on an Elo-style ladder (not Kaggle's μ/σ algorithm), where a fair coin decides who moves first and the first mover always wins.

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

Identical code ends 135 points apart, the same order as Peter Cnudde's real 120. Clone 2 moved first least often yet finished highest: an Elo-style rating tracks the luck of recent games, so it wanders instead of settling. (The toy is suggestive, not proof: Kaggle's update also shrinks σ and its matchmaking prefers similar ratings.)

Taaha Khan's conclusion was that whoever keeps more perfect submissions in play is likelier to hold first place, "resembling the RPS leaderboard". Kaggle has since limited the effect with a cap of 9 active submissions per team. The proposal the players made again and again, scoring each pairing as two games with the seats swapped, was never adopted. The [ladder strategy post](/blog/machine-learning/learn-from-kaggle/game-agents-ladder-strategy-and-local-evaluation) covers how to read such ratings.

## 6. What did not work

- **MCTS for a perfect agent.** Taaha Khan dropped it: "a large amount of programming effort for little increase in search". glazed's benchmark shows why: 0.964 good moves after 1.28 seconds, where exact search is at 1.0 once it reaches the end. **Assessment:** MCTS is for games you cannot finish searching.
- **A strong hand-crafted evaluation.** Taaha Khan moved from counting threes and twos to a nearly empty evaluation, because depth bought more accuracy than the heuristic did. **Assessment:** a heuristic is a substitute for reaching the end. Once you reach it, it only slows you down.
- **Max over illegal actions in the Q-target** (figure in section 5.1). **Assessment:** the most transferable bug here. Mask illegal actions in the target as well as in the policy.
- **Imitating the search with a tabular model.** dott1718 trained LightGBM on 48,162 positions labelled by the tree agent. It reached 72.4% accuracy and still scored only 0.43 against the rules agent. **Assessment:** the same compounding as in section 5.3. Accuracy per move says little until you raise it to the length of a game.
- **Python for the hardest positions**, which "just can't be solved in python in the allowed time" (magicsany). **Assessment:** true of a plain search with a shallow book. Taaha Khan and Tony Robinson show two ways round it: a filtered book, or storing everything with more than 20 plies to go.
- **A lock-free shared transposition table.** Peter Cnudde tried one table for all threads and lost 10 seconds, probably to cache traffic. **Assessment:** separate tables waste memory and win anyway; measure before sharing.
- **Counting draws as wins** when tuning traps (sch0118). **Assessment:** a proxy metric that ignores part of the payoff will be exploited by your own optimiser.

## 7. Lessons that transfer

1. **If the game is small enough to solve, solve it.** Book plus exact search reaches perfect play, and the [exploration versus exploitation](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension) trade-off disappears once the value function is exact.
2. **Check the assumption behind the constraint.** The 1 MB cap was meant to make a perfect agent impossible. zz! treated it as a storage problem and solved it; others trained networks around it.
3. **Speed simplifies.** Faster search let Taaha Khan and Peter Cnudde delete iterative deepening, heuristics and a neural network.
4. **Multiply per-step accuracy by the horizon.** 94% good moves sounds strong and means about 29% clean games. The same sum applies to any agent that acts many times in a row.
5. **Perfect is not the objective; the score is.** Against a perfect first player every reply loses, so choosing the reply that confuses imperfect ones costs nothing. This is opponent modelling, which the [Rock Paper Scissors post](/blog/machine-learning/learn-from-kaggle/kaggle-rock-paper-scissors-solutions) takes to its limit; the [game theory for multi-agent RL post](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl) explains why an equilibrium strategy is not the best response to the field you actually face.
6. **Your own replays are a dataset.** Neil Slater trained on them, magicsany patched from them, and Tony Robinson fitted a bandit to them. The three uses need very different amounts of data, and the smallest (a dozen moves per opponent) was enough for the top 6.
7. **Once the top is perfect, the ladder measures seats and copies.** Read the rating spread between identical submissions before reading anything into a rank.

Next in the series is [Halite IV](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions), where the eventual winner spent a month on RL before winning with rules, and the reason was credit assignment across dozens of units.

## References

Ranks and scores are as reported by each author or table at the time, because ConnectX has a rolling leaderboard and no final ranking.

**Competition**

- [Overview](https://www.kaggle.com/competitions/connectx)
- [Rolling leaderboards announcement](https://www.kaggle.com/competitions/connectx/discussion/124405)
- [Connect4 is solved, first player wins](https://www.kaggle.com/competitions/connectx/discussion/124397)
- [New resources and timeouts, with timing logs](https://www.kaggle.com/competitions/connectx/discussion/185212)
- [Active submission limits](https://www.kaggle.com/competitions/connectx/discussion/367026)
- [Play rate change, 2024](https://www.kaggle.com/competitions/connectx/discussion/530344)
- [Bugs and feedback megathread](https://www.kaggle.com/competitions/connectx/discussion/124392)
- [Leaderboard analysis, July 2022](https://www.kaggle.com/competitions/connectx/discussion/335890)
- [First and second player statistics, 2024](https://www.kaggle.com/competitions/connectx/discussion/478143)
- [Popping bubbles, 2025](https://www.kaggle.com/competitions/connectx/discussion/609079)
- [Leaderboard flattening at the top, 2026](https://www.kaggle.com/competitions/connectx/discussion/763473)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| "briefly" 1st, early 2020 | Tom Van de Wiele | [discussion](https://www.kaggle.com/competitions/connectx/discussion/129145) | [Colab](https://colab.research.google.com/drive/1igIrGSmr30FuWfJ-nMmCmIwgthT6AvqI) | [Halite writeup](https://www.kaggle.com/competitions/halite/discussion/183543) |
| led for two months, to April 2020 | zz! (lililil, dott1718) | [discussion](https://www.kaggle.com/competitions/connectx/discussion/141242) | [workshop notebook](https://www.kaggle.com/code/dott1718/kdb-workshop) | |
| 5th, Feb 2020 | Neil Slater | [second replies](https://www.kaggle.com/competitions/connectx/discussion/151280) · [training budget](https://www.kaggle.com/competitions/connectx/discussion/151371) | none | [Stack Exchange answer](https://ai.stackexchange.com/a/34503) |
| rank 5, June 2020 | Connect4-AlphaZero | [notebook](https://www.kaggle.com/code/connect4alphazero/alphazero-baseline-connectx) | [PARL](https://github.com/PaddlePaddle/PARL/tree/89fc1ba5aa508f49fd84c4ae4a05c4a61954ac41/benchmark/torch/AlphaZero) | |
| leading, 2020 | Peter Cnudde | [book size](https://www.kaggle.com/competitions/connectx/discussion/158614) · [test set](https://www.kaggle.com/competitions/connectx/discussion/132232) · [version history](https://www.kaggle.com/competitions/connectx/discussion/179022) | [solver fork](https://github.com/pcnudde/connect4/blob/e18d2ec6795b8252776905f94b3b7d179f0b00d7/Solver.cpp#L84-L106) | [solving in 60 seconds](https://www.kaggle.com/competitions/connectx/discussion/342827) |
| 1st to 2nd, Oct 2020 | Taaha Khan | [discussion](https://www.kaggle.com/competitions/connectx/discussion/188305) | none | |
| 3rd, Oct 2020 | glazed | [notebook](https://www.kaggle.com/code/glazed/monte-carlo-w-adaptive-playouts) | in the notebook | |
| 3rd and 6th, Feb 2022 | cobase2010, magicsany | [shared thread](https://www.kaggle.com/competitions/connectx/discussion/310075) | none | |
| 1st row, July 2022 | Tony Robinson | [discussion](https://www.kaggle.com/competitions/connectx/discussion/336263) | [watch app](https://github.com/drtonyr/wasp-os/blob/89be0be23c2087ee66227ff7fc591377b54a3021/apps/four_in_a_row.py) | [solved positions](https://www.kaggle.com/datasets/tonyrobinson/connect-x-state-action-value) |
| "currently top 6", Sep 2024 | omikad | [discussion](https://www.kaggle.com/competitions/connectx/discussion/532822) · [notebook](https://www.kaggle.com/code/omikad/connectx-with-probs) | [probs](https://github.com/omikad/probs) · [training search](https://github.com/omikad/probs/blob/70a2e2eef31cb9898aeff0ea9ba667fd56cbc395/python_impl_generic/probs_impl/probs_impl_train_q.py#L141-L185) | [paper](https://arxiv.org/abs/2404.16072) |
| 2nd, Dec 2026 | Ertuğrul Özer | [notebook](https://www.kaggle.com/code/ozertuu/2swap-s-connect4-starter-notebook) | [hydroshiba's original](https://www.kaggle.com/code/hydroshiba/2swap-s-connect4-weak-solution-method) | [WeakC4](https://github.com/2swap/WeakC4) |
| 5th, Dec 2026 | DJ Carl Joseph Lee | [notebook](https://www.kaggle.com/code/djcarljosephlee/connectx-exact-books-and-bounded-search) | in the notebook | |
| 9th, Dec 2026 | sch0118 | [notebook](https://www.kaggle.com/code/sch0118/connectx-always-wins-going-first-hunts-errors) | in the notebook | |
| 2nd, Oct 2026 | qq290637843 | [discussion](https://www.kaggle.com/competitions/connectx/discussion/751567) | none | |

**Code and earlier work**

- [Dennis, PPO with a CNN policy](https://www.kaggle.com/competitions/connectx/discussion/250056)
- [Joseph AMIGO, PPO training code](https://www.kaggle.com/competitions/connectx/discussion/339789)
- [Andi Qu, rules versus deep Q-learning](https://www.kaggle.com/competitions/connectx/discussion/128147)
- [Howard Liao, submitting a trained model](https://www.kaggle.com/competitions/connectx/discussion/562078)
- [LazyUnicorn, PPO under the timeout](https://www.kaggle.com/competitions/connectx/discussion/611542)
- [Anshul Agrawal, N-step look ahead](https://www.kaggle.com/competitions/connectx/discussion/162105)
- [Petr Kushnir, minimax with alpha-beta](https://www.kaggle.com/competitions/connectx/discussion/384946)
- [Michal Alenowicz, ceiling for non-RL agents](https://www.kaggle.com/competitions/connectx/discussion/572398)
- [Brian, a greedy agent](https://www.kaggle.com/competitions/connectx/discussion/124423)
- [Gordon Henderson, a first notebook](https://www.kaggle.com/competitions/connectx/discussion/169396)
- [Gilles Vandewiele, bit operations](https://www.kaggle.com/competitions/connectx/discussion/125035)
- [Nir Aberman, a layered agent](https://www.kaggle.com/competitions/connectx/discussion/724805)
- [Pascal Pons, the bitboard chapter](http://blog.gamesolver.org/solving-connect-four/06-bitboard/)

**Papers**

- [MTD(f) (Plaat)](https://people.csail.mit.edu/plaat/mtdf.html)
- [Minimax-DQN (2019)](https://arxiv.org/abs/1901.00137)

**Related posts on this blog**

- [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work)
- [Search under a time budget](/blog/machine-learning/learn-from-kaggle/game-agents-search-under-a-time-budget)
- [Ladder strategy and local evaluation](/blog/machine-learning/learn-from-kaggle/game-agents-ladder-strategy-and-local-evaluation)
- [Rock Paper Scissors](/blog/machine-learning/learn-from-kaggle/kaggle-rock-paper-scissors-solutions)
- [Halite IV](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions)
- [RL for game playing](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago)
- [Deep Q-networks](/blog/machine-learning/reinforcement-learning/deep-q-networks-dqn)
- [N-step returns](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda)
- [MuZero](/blog/machine-learning/reinforcement-learning/muzero-mastering-games-without-rules)
- [Exploration versus exploitation](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension)
- [Game theory for multi-agent RL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl)
