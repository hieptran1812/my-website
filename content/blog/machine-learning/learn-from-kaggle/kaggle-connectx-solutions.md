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
readTime: 22
---

> **TL;DR.** ConnectX is Connect Four on Kaggle's simulation ladder: a 7 by 6 board, one column per move, 2 seconds to answer. It opened on 2020-01-03 as the "beta-version" of a new format and never closes, so there is no final leaderboard and no official winner. The record is still clear. Deep RL briefly held first place in early 2020 (Tom Van de Wiele, self-reported), then search took over for good: Taaha Khan's October 2020 writeup, at rank 1 to 2, is a 19-ply opening book of about 1 MB plus a bitboard Negamax with alpha-beta, and by 2022 the community believed the whole top 6 played perfectly. **Family: Search.** **The one lesson:** if the game is small enough to solve, solve it, and then notice that the leaderboard stops measuring skill the moment everyone at the top is perfect.

![Approach strip: the Search box is lit, the other four families are grey](/imgs/blogs/kaggle-connectx-solutions-1.webp)

The strip is the series' running scoreboard. For ConnectX the light sits on Search, the least surprising result in the series: Connect Four is solved, and with perfect play the first player wins. On launch day CPMP posted "Connect4 is solved, first player wins", and a Kaggle staff member replied that the game "is intended to be the MNIST of simulations".

It still matters: ConnectX is where a clock and a size cap first decided which algorithms were legal, and where a skill ladder stopped measuring skill once players were perfect. The series opener, How Kaggle simulation competitions work, explains the ladder mechanics this post leans on.

## 1. The game in 60 seconds

![Game card: a checker drops into column 3 to complete four; 60 s for the first move, 2 s after](/imgs/blogs/kaggle-connectx-solutions-2.webp)

Players take turns dropping a checker into one of 7 columns; four in a row in any direction wins, a full board is a draw. Your opponent is another submitted agent, chosen by the ladder.

The environment rules add the constraints that matter: your agent must return a move within **2 seconds, with 60 seconds allowed on the first turn**, and the submission (code plus any data files) is capped at 100 MB today. It started at 1 MB, which CPMP thought "strong enough to prevent the implementation of a winning strategy"; Peter Cnudde later said that under it "only an agent implemented in C could do it".

As an MDP: the state is the 42 fully observable cells, the action $a \in \{0, \dots, 6\}$ is a non-full column, transitions are deterministic, the reward is $+1$, $-1$ or ${0}$ at the end only, and a game lasts at most 42 plies (a ply is one player's move). Because the game is two-player and zero-sum, my value of a position is the negative of my opponent's value of the position after my move. That is the **negamax** form of minimax:

$$
v(s) = \max_{a} \; \big(-v(s')\big), \qquad s' = \text{the position after playing } a \text{ in } s,
$$

with $v = +1, -1, 0$ at terminal positions from the point of view of the player to move. Everything in the winning solution evaluates this recursion faster. The [RL for game playing post](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago) covers the lineage from minimax to AlphaGo.

## 2. What made it hard

**The clock.** Solving the empty board is far out of reach in 2 seconds of Python, while the late game is cheap. Every serious agent splits the game into a part it looks up and a part it searches.

**The size cap.** At 1 MB a deep opening book was out of the question. By October 2020 the cap was 100 MB, and Taaha Khan noted that his roughly 1 MB book sat "far below the max 100 MB size"; Peter Cnudde estimated in June 2020 that a 22-ply book now fit easily.

**The rolling leaderboard.** ConnectX is a Getting Started competition with no prize ("knowledge" only) and an API deadline of 2030-01-01. Kaggle's launch-day announcement set the rules: a submission older than two months is invalidated, and a team with no recent submission drops off. So **there is no final ranking**. The API's top 3 in October 2026 are Peter Cnudde (1219.1), qq290637843 (1218.5) and ianeng88 (1214.8), out of 252 teams; who led in 2020 has to be reconstructed from what people wrote. Ratings from different years do not compare (about 1600 for Taaha Khan in 2020): a μ/σ rating only means something relative to its pool.

## 3. The scorecard

Nothing was ever finalised, so "standing" is what each source said at the time, not a Kaggle ranking. "Top 10" here means the ten best-documented entries by reported standing, plus one claimed leader with no writeup. The rows run roughly in time order.

| Standing (as reported) | Who | Family | Key idea | Source |
| --- | --- | --- | --- | --- |
| "briefly" 1st, early 2020 (self-reported) | Tom Van de Wiele | Deep RL | DQN-style Q-learning, simple convnet, 20-step returns; strong in under an hour of training | [129145](https://www.kaggle.com/competitions/connectx/discussion/129145), [Halite writeup](https://www.kaggle.com/competitions/halite/discussion/183543) |
| "topped" ConnectX, 2020 (per the Raw Beast team) | dott1718 | Rules / search | Described only as "a rule-based approach" | no writeup; claim in [200709](https://www.kaggle.com/competitions/google-football/discussion/200709) |
| above 1300, May 2020 (third-party table) | Neil Slater | Deep RL | Self-play value network plus "tournaments" whose non-wins go into replay | [151280](https://www.kaggle.com/competitions/connectx/discussion/151280) |
| leading, Oct 2020 (self-described) | Peter Cnudde | Search | Perfect agent in just over 300 lines of C: bitboards, alpha-beta with move sorting, custom transposition table, 12-ply book | comment on [188305](https://www.kaggle.com/competitions/connectx/discussion/188305), [158614](https://www.kaggle.com/competitions/connectx/discussion/158614), [151280](https://www.kaggle.com/competitions/connectx/discussion/151280) |
| no standing reported, 2020 | Joel Cartwright | Search | Compressed playbooks up to ply 25, weak win/loss negamax | [158614](https://www.kaggle.com/competitions/connectx/discussion/158614) |
| rank 1 to 2, score ~1600, Oct 2020 (self-reported) | Taaha Khan | Search | 19-ply opening book (~1 MB) + bitboard Negamax with alpha-beta; off-centre opening as second player | [188305](https://www.kaggle.com/competitions/connectx/discussion/188305) |
| top 6, 2022 (community guess) | magicsany | Search + mined table | Alpha-beta Negamax plus a lookup table of "hard" positions mined from its own games | [310075](https://www.kaggle.com/competitions/connectx/discussion/310075) |
| top 6, 2022 (community guess) | cobase2010 | Search | 24-ply book (3 MB) with MTD(f) null-window search | [310075](https://www.kaggle.com/competitions/connectx/discussion/310075) |
| 1377.3 after two days, 2022 (thread) | glazed | Search (MCTS) | MCTS plus an opening table aimed at Connect4-AlphaZero's weak lines | [310075](https://www.kaggle.com/competitions/connectx/discussion/310075) |
| six agents over 1400, May 2022 (self-reported) | Tony Robinson | Search | 14-ply book plus a book of positions 14 plies from the end; Python and NumPy | [310075](https://www.kaggle.com/competitions/connectx/discussion/310075) |
| "currently top 6" (self-reported, Sep 2024) | omikad (SergeyP) | Neural net (PROBS) | Model trained for one night, no book, no tuning | [532822](https://www.kaggle.com/competitions/connectx/discussion/532822) |

Read the family column top to bottom: RL got there first because a network is quick to write, and search got there best because the game rewards exactness.

![Technique matrix: book and alpha-beta are shared by 6 of 10 entries](/imgs/blogs/kaggle-connectx-solutions-7.webp)

Read the matrix by rows. Opening book and alpha-beta are each used by 6 of the 10 entries with writeups, and the learned-network row has 3. The bottom two rows, openings aimed at the field and several identical submissions, are not about solving Connect Four at all; they are about the ladder, and they become the whole story once the top is perfect.

## 4. The winning solution, explained

With no official winner, "the winning solution" means the best-documented perfect agent: Taaha Khan's October 2020 writeup, cross-checked against Peter Cnudde's reply in the same thread. Both converge on the same design.

The intuition: an expert who has memorised the openings and calculates from the middle game on, where calculation finishes in time.

![Where the moves come from: plies 1 to 14 from a complete book, 15 to 19 from a partial book, the rest from live search](/imgs/blogs/kaggle-connectx-solutions-3.webp)

The bar is to scale over the 42 plies of a full game: the book covers less than half of it.

### 4.1 The opening book

Taaha Khan's book holds 19 plies. Plies 1 to 14 contain every reachable position; plies 15 to 19 only contain "losing, tying, and close games", the positions where a search might get it wrong under time pressure. He generated the scores with a modified version of the C++ solver from connect4.gamesolver.org and added four space savers:

1. **Only store positions reachable under your own optimal play**: at each of your plies, one branch out of up to seven.
2. **Skip forced, instantly won and terminal positions**: search finds those in microseconds.
3. **Make the commonest value the default**: drop every entry whose value is "3" and return 3 on a miss, which he said made the book about 15% smaller ([158614](https://www.kaggle.com/competitions/connectx/discussion/158614)).
4. **Compress**: pickle, zlib, base64, about 1 MB in total.

### 4.2 The search: Negamax with alpha-beta

Beyond the book the agent searches. Alpha-beta carries two numbers down the tree, $\alpha$ (what the side to move is already guaranteed) and $\beta$ (the most the opponent will allow); once a move reaches $\beta$ the opponent would never allow it, so the node's remaining moves are skipped.

![Alpha-beta on a tiny tree: after the first branch sets alpha = 3, the other two branches are cut after one or two leaves](/imgs/blogs/kaggle-connectx-solutions-4.webp)

In the tree above, six of nine leaves are read and the root value still matches full minimax. The saving depends on **move ordering**, strongest branch first. Taaha Khan called move ordering "perhaps the most important aspect of alpha-beta searches" and used four orderings at once:

- **Static weights**: central and connected moves first.
- **History heuristic**: moves that caused cutoffs elsewhere go earlier.
- **Odd-even strategy**: threats on odd rows favour the first player and threats on even rows favour the second.
- **"Assuming the opponent isn't dumb"**: if a move is forced, search only that move.

Around it sits the standard machinery. A **transposition table** stores each position with an upper, lower or exact bound. A **weak evaluation** replaced his hand-written heuristic: a win scores 1, a loss $-(43 - \text{ply})$, anything else 0. **First win** stops at any forced win, not the fastest. And at first, **iterative deepening** to depth 2, 4, 6, aborted by an exception near the 2-second mark.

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

Both small boards are draws (score 0). On 4 by 4, centre-first ordering actually reads more nodes: the tree is too small for ordering to pay. One column wider the tree is 54 times bigger (377,024 against 6,922 nodes), and centre-first cuts it by a factor of 2.6. On 6 by 5 my run did not finish within two minutes, which is the case for the opening book in one sentence.

## 5. The other top entries, one by one

### 5.1 The best RL agent: deep Q-learning in an hour

In February 2020 Tom Van de Wiele published a [Colab](https://colab.research.google.com/drive/1igIrGSmr30FuWfJ-nMmCmIwgthT6AvqI) introducing deep RL on ConnectX. The cleaned-up version uses "a simple Convnet and 20-step returns" and, in his words, "gets remarkably good at playing the game in less than 1 hour of training". In his Halite writeup months later he said deep RL "briefly helped me to the first spot in the ConnectX competition".

Q-values live in $[0, 1]$: a win is a terminal reward of 1, a loss 0, with no discounting, and each of the 7 outputs gets its own sigmoid so the untrained policy starts near random. Because both players share one payoff structure, he trains a single network for both sides, which he called Negamax-DQN; another commenter pointed out the published name [Minimax-DQN](https://arxiv.org/abs/1901.00137). In that $[0, 1]$ convention, my value of a position is one minus the opponent's best value after my move, so a one-step target reads

$$
y(s, a) = 1 - \max_{a' \in \mathcal{A}(s')} Q(s', a'),
$$

where $\mathcal{A}(s')$ is the set of legal moves for the opponent. A reader noticed the max ran over **all** 7 columns, including full ones; Tom confirmed and fixed it by overwriting invalid next-move Q-values before the max. Background: [deep Q-networks](/blog/machine-learning/reinforcement-learning/deep-q-networks-dqn) and [n-step returns](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) cover the two ingredients.

![Max over all columns picks the full column 3 and wrecks the target](/imgs/blogs/kaggle-connectx-solutions-10.webp)

The illegal column's Q-value is never trained down, so it can sit at any value and silently cap every target that sees it.

It led because the early-2020 pool was full of beginners, and lost because a function approximator is never exact while a solver has zero error by construction.

### 5.2 Neil Slater: RL that learned to exploit the field

Neil Slater's RL agent won 67% as second player in a May 2020 table of agents rated above 1300 ([151280](https://www.kaggle.com/competitions/connectx/discussion/151280)). **What:** a learned value function trained mostly by self-play on about 50k to 100k games, with exploration chosen per episode (typically 0.05, about one exploratory move per player per game) and values rounded to two decimals with random tie-breaks. **The twist** is his "tournaments": the agent plays all his previous submissions, and any game it does not win outright goes into the replay buffer. **What it bought:** as second player it learned on its own to answer the centre opening with "34" rather than the theoretically best "33", because that line beat earlier versions of itself. He also explained why RL agents were weak off the main line: any scoring that rewards delaying a loss makes self-play favour "33", so the network sees few "34" games. The training distribution becomes the blind spot.

![Only non-wins from tournaments go into the replay buffer](/imgs/blogs/kaggle-connectx-solutions-11.webp)

Each tournament adds only a handful of games, but they are exactly the ones the network gets wrong.

### 5.3 Peter Cnudde: the fastest search, and the experiment that explains the ladder

**What:** just over 300 lines of C with bitboards, alpha-beta with move sorting and a hand-written hash map as transposition table, plus a 12-ply opening book sized to fit the old 1 MB limit ([158614](https://www.kaggle.com/competitions/connectx/discussion/158614)). He recommended a **weak** solver, alpha and beta fixed at $-1$ and ${1}$ so the search only separates wins from losses, because the ladder pays nothing for winning faster. **Book generation:** the same filters Taaha later used (1, 7, 49 and 252 positions at plies 0, 2, 4 and 6), a C++ solver over all cores with ray and GNU parallel, results cached in Redis. After the cap rose to 100 MB he measured that a 22-ply book is 11,665,626 positions in 59,653,024 bytes with plain zip, about 5.1 bytes per position.

His most useful contribution was an experiment: four identical agents differing only in the second-player reply to a centre opening.

![Four identical agents: the 35 reply beat the theoretically best 33](/imgs/blogs/kaggle-connectx-solutions-8.webp)

"33" is the theoretically best reply, because it loses as late as possible. Yet "35" scored highest in both snapshots (1434.5 and 1445.3) and "33" sat 66 to 69 points below it. Losing later is worth nothing; making imperfect opponents err is worth a lot.

### 5.4 Joel Cartwright: how big a book can be

Joel Cartwright reported no rank, but mapped the size constraint best ([158614](https://www.kaggle.com/competitions/connectx/discussion/158614)). **What:** playbooks encoded as base-3 boards plus a 3-bit optimal column, with symmetry elimination (both inspired by [blog.gamesolver.org](http://blog.gamesolver.org/solving-connect-four/06-bitboard/)), zlib on top, searched by a weak $-1$ / ${1}$ negamax beyond the book. He found that a 15-deep book was not enough for perfect play with his search on Kaggle's servers.

![Book size by depth: filtered books sit far below full playbooks](/imgs/blogs/kaggle-connectx-solutions-9.webp)

His playbooks grow by about 2 to 3 times every two plies and cross the 100 MB cap at depth 26 (ply 25). cobase2010's 24-ply book at about 3 MB sits roughly 30 times below his curve at the same depth. Filtering is the likely reason: counting positions after his own non-optimal moves too, Joel got 105,301 positions at ply 6, against 243 with Peter Cnudde's filter. His table does not say which rule it used, so treat the gap as an upper bound. Either way, what you decline to store matters more than compression.

### 5.5 cobase2010: a deep book and MTD(f)

**What:** a 24-ply book, which he called "probably overkill" ("a 14-16 ply book probably will do", but at 3 MB there was no reason to shrink it), with [MTD(f)](https://people.csail.mit.edu/plaat/mtdf.html) search: a sequence of zero-window alpha-beta calls that converge on the minimax value, each cheap because a null window cuts almost everything. **His Python-specific trick:** when the book already knows the best move at the root, return it without expanding the other root moves, because expanding every child "will take forever using python". **What it bought:** a place in the presumed-perfect top 6 in 2022.

![Book move at the root, then null-window probes pin the value](/imgs/blogs/kaggle-connectx-solutions-12.webp)

Each probe only answers "is the value at least g?", which prunes far harder than a full window.

### 5.6 magicsany: mine your own replays

**What:** basic alpha-beta Negamax in Python plus a lookup table for "hard" positions. He downloaded his agent's games, found the positions that confused it, and precomputed the optimal move for those. Hard positions cluster early in the game, so the table stayed small; and because all top agents were deterministic, he only needed "about 12 moves per agent". **A tie-break worth stealing:** when several moves are equally optimal he prefers the one away from the centre, which "seems to increase chances of winning when playing second", probably because opponents' move ordering explores centre lines first. **What it bought:** a presumed-perfect top-6 agent from a Python search that could not solve every position in time.

![Confusing positions go into a table; ties go off-centre](/imgs/blogs/kaggle-connectx-solutions-13.webp)

Deterministic opponents make the table tiny: one line per opponent, a dozen stored moves.

### 5.7 glazed: MCTS and an anti-AlphaZero book

glazed's old **MCTS** agent reached 1377.3 within about two days in 2022, and was not perfect: "Its opening table has vulnerabilities and the MCTS doubtless flubs some moves as well." **The idea worth keeping:** the opening table was built to "target weaknesses in Connect4-AlphaZero", the public learned agent just below the top, so it wins most games against it without being much stronger overall. Taaha Khan then did the same to glazed. Exploiting a known opponent pays on a ladder where you meet the same few agents over and over.

![MCTS visit counts, and a book steering into AlphaZero's weak line](/imgs/blogs/kaggle-connectx-solutions-14.webp)

The search is generic; the book is the part aimed at one opponent.

### 5.8 Tony Robinson: from a watch app to a perfect Python agent

Tony Robinson started out wanting a Connect Four app for his smartwatch (MicroPython, 32 kB RAM) and came from RL value functions. **What:** by March 2022 a search he believed perfect, in Python with NumPy arrays and no bitboards: a book of at least the first 14 plies plus a second "shell" of positions 14 plies from the end, so that a 14-ply search from the middle game always hits stored values; the last 14 moves usually took under a second. He tried and dropped "masking" (merging positions that differ only in dead pieces): late-game branching collapses anyway. His lasting contribution was measurement: cron-scraped leaderboards, the first-move statistics in section 5.12, and a 2024 nightly table from Meta Kaggle splitting every submission's results by first or second player ([478143](https://www.kaggle.com/competitions/connectx/discussion/478143)). His four-month summary ([325737](https://www.kaggle.com/competitions/connectx/discussion/325737)) puts it bluntly: you cannot beat a perfect algorithm, and you need an opening book.

![Book at both ends of the game, and the masking board](/imgs/blogs/kaggle-connectx-solutions-15.webp)

Two stored layers turn an unsolvable middle game into two short searches.

### 5.9 Learned agents later: AlphaZero and PROBS

In 2022 a public AlphaZero-style agent, Connect4-AlphaZero (its [baseline notebook](https://www.kaggle.com/code/connect4alphazero/alphazero-baseline-connectx/notebook) is public), sat on the leaderboard below the presumed-perfect top 6; Tony Robinson guessed it "probably isn't perfect given the nature of AlphaZero and the gap to the rest". In September 2024, omikad shared a [notebook](https://www.kaggle.com/code/omikad/connectx-with-probs) with a model trained with the PROBS algorithm "for one night, without parameters search, no open book", titled "(currently top 6)". PROBS is his own algorithm ([Pastukhov, 2024](https://arxiv.org/abs/2404.16072)): beam search in place of MCTS, which the paper says works "even when the beam search size is considerably smaller than the average number of turns in the game".

![Beam search keeps only the best three positions per depth](/imgs/blogs/kaggle-connectx-solutions-16.webp)

The beam keeps search narrow enough for the 2-second clock while the net supplies the judgment.

For learned search at full strength see [MuZero](/blog/machine-learning/reinforcement-learning/muzero-mastering-games-without-rules); ConnectX does not need it.

### 5.10 dott1718: no writeup

The Raw Beast team wrote that dott1718 "topped" ConnectX "with a rule-based approach". I found no writeup, so the method stays unknown.

### 5.11 Every other writeup, by approach

I enumerated the ConnectX forum (288 topics) for posts where a participant describes their own agent: **22 writeups found, all covered**, the 10 above plus 12 below. None of the 12 reports a top standing.

- **Learned agents (PPO, DQN).** Dennis tuned stable-baselines3 PPO with optuna and a stride-1 CNN, reaching 85% against the built-in negamax ([250056](https://www.kaggle.com/competitions/connectx/discussion/250056)). Joseph AMIGO trained PPO on a modified envpool simulator, best under 1020 (25th) ([339789](https://www.kaggle.com/competitions/connectx/discussion/339789)). Andi Qu's DQN scored about 700 and lost to short rule-based agents ([128147](https://www.kaggle.com/competitions/connectx/discussion/128147)). Howard Liao ([562078](https://www.kaggle.com/competitions/connectx/discussion/562078)) and LazyUnicorn ([611542](https://www.kaggle.com/competitions/connectx/discussion/611542)) each documented getting a PPO policy past the 2-second limit: load weights once into a global, pure PyTorch, random-move fallback.
- **Heuristic minimax.** Anshul Agrawal's 2-step lookahead outscored his 3-step one by about 100, and 4-step timed out ([162105](https://www.kaggle.com/competitions/connectx/discussion/162105)). Petr Kushnir shared alpha-beta to get past "4 steps ahead" ([384946](https://www.kaggle.com/competitions/connectx/discussion/384946)). Michal Alenowicz's heuristic minimax "barely" passed 900 ([572398](https://www.kaggle.com/competitions/connectx/discussion/572398)).
- **Rules.** Brian's greedy agent takes wins, blocks losses, else extends its longest chain ([124423](https://www.kaggle.com/competitions/connectx/discussion/124423)); Gordon Henderson shared a first notebook without describing the method ([169396](https://www.kaggle.com/competitions/connectx/discussion/169396)).
- **Search engineering.** Gilles Vandewiele's bitstring blog post for a perfect bot predates most writeups here ([125035](https://www.kaggle.com/competitions/connectx/discussion/125035)). Nir Aberman's 2026 layered agent (curated book, about 11.5M looked-up positions, PVS, MCTS fallback) sits between 850 and 1030 with 1,112 draws in 2,396 games, 46.4% ([724805](https://www.kaggle.com/competitions/connectx/discussion/724805)): many components, no perfect core.

### 5.12 The 2022 top of the ladder: perfect agents and the coin flip

By 2022 Tony Robinson guessed that "all of the top 6 on the leaderboard have perfect solutions", and the replies became the best analysis of a rolling ladder on Kaggle.

Then the key observation. Between perfect agents the first player always wins, so the result of a game is decided by who moves first, which is a coin flip. magicsany's summary: "The agent score only depends on the percentage of time the agent plays first", and that percentage "follows mean-reverting random walk, so the more agents you have the better your maximum score will be." Peter Cnudde disagreed in part (exploiting imperfect opponents as second player still counts), then ran the experiment: "My 4 identical perfect agents that I launched 10 days ago are now separated by 120 points."

Tony Robinson saw it in his own data: one submission had played first 83 times in 109 games. I recomputed his binomial tail: with a fair coin, the chance of 83 or more first moves in 109 games is ${2.0 \times 10^{-8}}$, matching his figure.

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

Identical code ends 135 points apart, the same order as Peter Cnudde's real 120. Clone 2 moved first least often yet finished highest: an Elo-style rating tracks the luck of recent games, so it wanders instead of settling. Taaha Khan's conclusion: whoever keeps more perfect submissions in play is likelier to hold first place, "resembling the RPS leaderboard". (The toy is suggestive, not proof: Kaggle's update also shrinks σ and its matchmaking prefers similar ratings.)

## 6. What did not work

- **MCTS for a perfect agent.** Taaha Khan dropped it: "a large amount of programming effort for little increase in search"; glazed's MCTS agent stayed imperfect.
- **A strong hand-crafted evaluation.** The near-trivial one bought more depth than the heuristic bought accuracy.
- **Max over illegal actions in the Q-target** (figure 10).
- **Python for the hardest positions**, which "just can't be solved in python in the allowed time" (magicsany).

## 7. Lessons that transfer

1. **If the game is small enough to solve, solve it.** Book plus exact search reaches perfect play, and no learned agent beats perfect; the [exploration versus exploitation](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension) trade-off disappears once the value function is exact.
2. **The constraints pick the algorithm.** The 2-second clock and the size cap decided the book-plus-search split, and the book's size (figure 9).
3. **Speed simplifies.** Both strongest writeups say a faster search let them delete code.
4. **Perfect is not the objective; the score is.** Taaha Khan's book answers the centre opening one and then two columns right of it, following figure 8; against a perfect first player every reply loses anyway, so the deviation costs nothing. This is opponent modelling, which the Rock Paper Scissors post takes to its limit; the [game theory for multi-agent RL post](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl) explains why an equilibrium strategy is not the same as the best response to the field you actually face.
5. **Your own replays are a dataset.** magicsany and Neil Slater both trained or patched on exactly the games their agents failed.
6. **Once the top is perfect, the ladder measures luck and copies.** Read the rating spread between identical submissions before reading anything into a rank.

Next in the series is Halite IV, where the eventual winner spent a month on RL before winning with rules, and the reason was credit assignment across dozens of units.

## References

**Competition**

- [ConnectX competition page and API metadata (dates, teams, reward type, size limit)](https://www.kaggle.com/competitions/connectx)
- Addison Howard, 2020-01-03: [Rolling leaderboards announcement](https://www.kaggle.com/competitions/connectx/discussion/124405)
- CPMP, with Kaggle staff replies, 2020-01-03: [Connect4 is solved, first player wins](https://www.kaggle.com/competitions/connectx/discussion/124397)

**Writeups by rank** (rolling leaderboard; standings as reported)

- "Briefly" 1st, early 2020, Tom Van de Wiele: [Interactive Deep Q-Learning in Google Colab](https://www.kaggle.com/competitions/connectx/discussion/129145)
- Above 1300, May 2020, Peter Cnudde (second-reply experiment) and Neil Slater (RL agent), with Hubcity's player-2 table: [Opening move discussion](https://www.kaggle.com/competitions/connectx/discussion/151280)
- Peter Cnudde and Joel Cartwright, 2020: [Opening book size versus depth](https://www.kaggle.com/competitions/connectx/discussion/158614)
- Rank 1 to 2, Oct 2020, Taaha Khan (with Peter Cnudde's reply): [Perfect Agent Solution (Top 1% Approach)](https://www.kaggle.com/competitions/connectx/discussion/188305)
- Top 6, 2022, Tony Robinson with replies from magicsany, Peter Cnudde, Taaha Khan, glazed, and cobase2010: [Perfect solutions](https://www.kaggle.com/competitions/connectx/discussion/310075)
- "Currently top 6", Sep 2024, omikad: [Connect 4 implementation with PROBS algorithm](https://www.kaggle.com/competitions/connectx/discussion/532822)
- Tony Robinson: [What I've learned in my first four months](https://www.kaggle.com/competitions/connectx/discussion/325737), [first/second-player stats, 2024](https://www.kaggle.com/competitions/connectx/discussion/478143)
- "Topped" ConnectX, dott1718: no writeup; claim in the Raw Beast team's [Google Research Football writeup](https://www.kaggle.com/competitions/google-football/discussion/200709)

**Other writeups (long tail, no reported top standing)**

- Dennis: [Learnings from an amateur's solution, DQN with CNN policy](https://www.kaggle.com/competitions/connectx/discussion/250056)
- Joseph AMIGO: [PPO training code](https://www.kaggle.com/competitions/connectx/discussion/339789)
- Andi Qu: [Rule-based/Minimax vs Deep Q-Learning](https://www.kaggle.com/competitions/connectx/discussion/128147)
- Howard Liao: [Submission with the trained model](https://www.kaggle.com/competitions/connectx/discussion/562078)
- LazyUnicorn: [PPO agent despite the 2-second timeout](https://www.kaggle.com/competitions/connectx/discussion/611542)
- Anshul Agrawal: [N-step look ahead (minimax)](https://www.kaggle.com/competitions/connectx/discussion/162105)
- Petr Kushnir: [Minimax with alpha-beta pruning code](https://www.kaggle.com/competitions/connectx/discussion/384946)
- Michal Alenowicz: [Expected ceiling for non-RL agents](https://www.kaggle.com/competitions/connectx/discussion/572398)
- Brian: [A ConnectX greedy agent](https://www.kaggle.com/competitions/connectx/discussion/124423)
- Gordon Henderson: [My first go at playing games](https://www.kaggle.com/competitions/connectx/discussion/169396)
- Gilles Vandewiele: [Bit operations and alpha-beta pruning](https://www.kaggle.com/competitions/connectx/discussion/125035)
- Nir Aberman: [Layered agent stuck around 1000](https://www.kaggle.com/competitions/connectx/discussion/724805)

**Code**

- Tom Van de Wiele: [Deep Q-learning Colab, cleaned-up version](https://colab.research.google.com/drive/1igIrGSmr30FuWfJ-nMmCmIwgthT6AvqI)
- omikad: [ConnectX with PROBS notebook](https://www.kaggle.com/code/omikad/connectx-with-probs)
- Connect4-AlphaZero: [AlphaZero baseline notebook](https://www.kaggle.com/code/connect4alphazero/alphazero-baseline-connectx/notebook)
- No team published a code repository; the search agents are described in their discussion threads.

**Papers and other sources**

- Tom Van de Wiele: [Halite 1st-place writeup (ConnectX remark)](https://www.kaggle.com/competitions/halite/discussion/183543)
- [Connect 4 solver used to generate Taaha Khan's book scores](https://connect4.gamesolver.org/)
- Pascal Pons: [Solving Connect Four, bitboard chapter](http://blog.gamesolver.org/solving-connect-four/06-bitboard/)
- Aske Plaat: [MTD(f), a minimax algorithm faster than NegaScout](https://people.csail.mit.edu/plaat/mtdf.html)
- [Minimax-DQN paper (arXiv 1901.00137)](https://arxiv.org/abs/1901.00137)
- Sergey Pastukhov: [Playing Board Games with the Predict Results of Beam Search Algorithm (PROBS)](https://arxiv.org/abs/2404.16072)
