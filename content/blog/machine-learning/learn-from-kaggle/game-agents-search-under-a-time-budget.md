---
title: "Search under a time budget: alpha-beta, MCTS and forward simulation in Kaggle's game agents"
date: "2026-12-09"
publishDate: "2026-12-09"
description: "A cross-competition synthesis of play-time search in Kaggle simulation competitions: how per-step clocks and overage pools shaped alpha-beta, MCTS, forward simulation, route search and NNUE, when search beat learning (ConnectX, Halite, Kore, Chess, Hungry Geese, Maze Crawler), and why it stopped paying once self-play policies were trained on billions of steps."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "game-tree-search", "mcts", "alpha-beta", "nnue", "forward-simulation", "anytime-algorithms"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 23
---

> **TL;DR.** Every Kaggle simulation competition hands your agent a clock: usually 1 to 3 seconds per step plus a 60-second overage pool for the whole game, sometimes 10 seconds for an entire chess game. Across the 16 competitions in this series, **8 winners searched at play time** and 8 did not, at the same clocks. Search won where the game was deterministic and fully observed, or where the future was public: a solved board (ConnectX), a fleet game whose flight plans everyone could read (Kore), chess on one core. It also won with learning inside it: a 64-neuron NNUE, a PUCT search guided by a cloned network. What decided strength was rarely depth. It was the quality of each look, the evaluator, and how the agent spent its overage pool. From 2025 on, no prize-money winner relied on a game tree: self-play policies trained on billions of steps absorbed what search would have found, and in the Pokémon TCG four top-ten teams measured that search no longer helped.

![Sixteen competitions by clock: filled markers where the winner searched, hollow where not, both at 1 to 3 seconds](/imgs/blogs/game-agents-search-under-a-time-budget-1.webp)

Look at the y axis first: filled and hollow markers share the same band. The clock alone never decided whether search won; the game did. If the ladder, the per-step budget and the episode API are new to you, start with [how Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work).

## 1. One second is a budget, not a limit

A Kaggle agent is a function called once per step. If it does not return within `actTimeout`, the excess is charged to `remainingOverageTime`, a pool for the whole game; when the pool hits zero the agent loses. That pair is the real constraint, and the numbers barely moved in six years:

| Competition | Per decision | Pool | Source |
| --- | --- | --- | --- |
| ConnectX (2020) | 2 s | 60 s on the first move | [ConnectX post](/blog/machine-learning/learn-from-kaggle/kaggle-connectx-solutions) |
| Hungry Geese (2021) | 1 s | 60 s | [Hungry Geese post](/blog/machine-learning/learn-from-kaggle/kaggle-hungry-geese-solutions) |
| Lux AI S1 (2021), Kore (2022), Lux AI S3 (2025) | 3 s | 60 s | [Kore post](/blog/machine-learning/learn-from-kaggle/kaggle-kore-2022-solutions), [Lux S3 env](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/lux_ai_s3/lux_ai_s3.json) |
| Lux AI S2 (2023) | about 3 s, CPU, "mostly single-core" | not stated | [Lux S2 post](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions) |
| Chess (2024 to 2025) | 10 s per game, 0.1 s unbanked delay | none | [Chess post](/blog/machine-learning/learn-from-kaggle/kaggle-efficient-chess-ai-solutions) |
| Orbit Wars, Kaggriculture (2026) | 1 s | 60 s | [Orbit Wars post](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions) |
| PTCG AI Battle (2026) | no per-move limit | 600 s per game | [cabt.json](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/cabt/cabt.json) |

Two design rules fall out of that pair. First, the agent must be **anytime**: always hold a legal answer and improve it while time remains, so being cut off costs quality, never the game. Second, the pool is a **savings account**. Unused budget is not banked, but a step that needs 4 s can borrow 3; an agent that borrows 0.3 s on each of 200 steps is bankrupt at the end. The top searchers spent the pool deliberately, on moves where thinking changes the answer.

Third, depth is logarithmic in time: each ply multiplies the work by the effective branching factor, so you multiply the clock by that factor to gain one ply. The rest of this post is how teams bought looks worth more than raw depth.

## 2. The evidence: competition by team

Each row is from the team's writeup, reached through the competition post in the first column. "Searched" means a tree, a route search or a simulated future consulted while the clock runs.

| Competition | Team (rank) | How they searched | Effect |
| --- | --- | --- | --- |
| [ConnectX](/blog/machine-learning/learn-from-kaggle/kaggle-connectx-solutions) | Taaha Khan (1 to 2, self-reported) | 19-ply book, bitboard alpha-beta, iterative deepening | Perfect play |
| [Halite IV](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions) | Tom Van de Wiele (1st) | Scored goals, priority planner; no tree | 1592.3 |
| Halite IV | Uninstall LoL (4th) | One assignment over all scored moves | 1487.8 |
| [Hungry Geese](/blog/machine-learning/learn-from-kaggle/kaggle-hungry-geese-solutions) | HandyRL (1st) | Self-play net plus search, type unpublished | 1312.8 |
| Hungry Geese | Goosebumps (2nd) | PUCT on a cloned net, 20 to 50 iterations/s | 1311.5 |
| Hungry Geese | NejuMixWATORI (3rd) | MCTS on a HandyRL net | 1239.1 |
| Hungry Geese | takedarts (5th) | DUCT AlphaZero from scratch | 1233.2 |
| Hungry Geese | CGILAB x H2O.ai (7th) | Decoupled PUCT | 51.5% to 65.75% |
| Hungry Geese | TCOR3 (8th) | AlphaZero with an NNUE | 1224.1 |
| Hungry Geese | THE GOOSE IS LOOSE (9th) | Alpha-beta over a HandyRL net | 1223.5 |
| [Lux AI S1](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions) | A.Saito (8th) | MCTS with progressive widening, C++ | +110 to 170 |
| [Kore](/blog/machine-learning/learn-from-kaggle/kaggle-kore-2022-solutions) | Harm Buisman (1st) | Route tree search, depth tuned to time | 1915.5 |
| Kore | ex-Team Durrett (3rd) | 25-turn simulator of public plans | 1743.5 |
| [Lux AI S2](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions) | ry_andy_ (1st) | 2.9 s forward simulation | 2407.2 |
| [LLM 20Q](/blog/machine-learning/learn-from-kaggle/kaggle-llm-20-questions-solutions) | c-number (1st) | Bisection by probability mass | Won |
| [Chess](/blog/machine-learning/learn-from-kaggle/kaggle-efficient-chess-ai-solutions) | linrock (1st) | Alpha-beta, 64-neuron NNUE | NNUE +100 Elo |
| Chess | Approvers (2nd) | Short-time-control search features | Best in 40,000 games |
| [Orbit Wars](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions) | flg (6th) | Two-step search on an RL policy | 1754.2 |
| [PTCG](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions) | Luca (1st) | Tried, dropped | 1398.2 |
| PTCG | Petit Canard (Sim 5th) | Gumbel MCTS over sampled worlds | +6.4 pp |
| [Kaggriculture](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions) | M & M & P & Q (1st) | Annealing solver, then a teacher | 5890.3 |
| [Maze Crawler](/blog/machine-learning/learn-from-kaggle/kaggle-maze-crawler-solutions) | Maksim Savelev (1st) | One scored BFS, "no search tree" | 2006.5 |

Counted from these rows and the competition posts, a top-ten team searched at play time in **at least 11 of 16** competitions: not in Football, Rock Paper Scissors or Santa 2020; Halite's teams optimised one step without a tree, and no Lux S3 top-three writeup searched. The winner searched in **8 of 16**, counting ConnectX, which has no official winner, by its best documented agents. Only three of the eight lit the Search family (ConnectX, 20 Questions, Chess). In Kore, Lux S2 and Maze Crawler search was a tool inside hand-written priorities; in Hungry Geese and Kaggriculture it sat beside a learned network.

## 3. The mechanics

### 3.1 Solve what you can, search the rest

ConnectX is Connect Four, a solved game, with 2 seconds a move. Taaha Khan's [writeup](https://www.kaggle.com/competitions/connectx/discussion/188305) splits every game into a part it looks up and a part it searches. Plies 1 to 14 come from a complete book; 15 to 19 from a partial book that keeps only "losing, tying, and close games", the positions where search under pressure might slip; everything after is live negamax with alpha-beta over bitboards.

![ConnectX: book for plies 1 to 19, live search after; in a toy, 4x the budget buys one ply](/imgs/blogs/game-agents-search-under-a-time-budget-2.webp)

The top strip is the division of labour: offline search pays for the opening, where the tree is widest, and the clock pays for the endgame, where it is cheap. The bottom panel is the anytime loop from my toy below: each fourfold increase in budget buys about one ply.

The search side is textbook (the [ConnectX post](/blog/machine-learning/learn-from-kaggle/kaggle-connectx-solutions) walks the tree), and the craft is in three choices. **Move ordering**: Taaha called it "perhaps the most important aspect of alpha-beta searches" and stacked four orderings, centre first, a history heuristic, the odd-even threat rule, and "assuming the opponent isn't dumb" (search only the forced move). **A weak evaluation**: a win scores 1, a loss $-(43 - \text{ply})$, anything else 0, which bought more depth than a heuristic bought accuracy. **Iterative deepening**: search to depth 2, then 4, then 6, aborting near the 2-second mark and keeping the last completed answer.

Here is that anytime loop as an illustrative toy, not Taaha's code:

```python
# Illustrative toy, not any team's code: an anytime agent for Connect Four.
# Iterative deepening negamax with alpha-beta; the move from the deepest
# *completed* depth is the answer, so the agent can be stopped at any time.
import time

W, H = 7, 6
ORDER = [3, 2, 4, 1, 5, 0, 6]            # centre-first move ordering

class Timeout(Exception):
    pass

def wins(b, p):
    for r in range(H):
        for c in range(W):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [(r + k * dr, c + k * dc) for k in range(4)]
                if all(0 <= rr < H and 0 <= cc < W and b[rr][cc] == p for rr, cc in cells):
                    return True
    return False

def play(b, col, p):
    for r in range(H):
        if b[r][col] == 0:
            b[r][col] = p
            return r

def negamax(b, p, depth, alpha, beta, deadline, stats):
    stats[0] += 1
    if time.perf_counter() > deadline:
        raise Timeout
    if depth == 0:
        return 0                          # weak evaluation: unknown = draw
    moves = [c for c in ORDER if b[H - 1][c] == 0]
    if not moves:
        return 0
    for c in moves:
        r = play(b, c, p)
        if wins(b, p):
            b[r][c] = 0
            return depth                  # a faster win scores higher
        v = -negamax(b, -p, depth - 1, -beta, -alpha, deadline, stats)
        b[r][c] = 0
        alpha = max(alpha, v)
        if alpha >= beta:
            break                         # cutoff: the opponent avoids this line
    return alpha

def anytime_move(board_in, p, budget_s):
    deadline = time.perf_counter() + budget_s
    best, done, stats = ORDER[0], 0, [0]
    for depth in range(1, 43):
        b = [row[:] for row in board_in]  # a timeout leaves this copy half-played
        try:
            scores = {}
            for c in [c for c in ORDER if b[H - 1][c] == 0]:
                r = play(b, c, p)
                scores[c] = depth + 1 if wins(b, p) else -negamax(b, -p, depth - 1, -99, 99, deadline, stats)
                b[r][c] = 0
            best, done = max(scores, key=scores.get), depth
        except Timeout:
            break                         # discard the unfinished iteration
    return best, done, stats[0]

board = [[0] * W for _ in range(H)]
for col, p in [(3, 1), (3, -1), (2, 1), (4, -1)]:   # a few opening moves
    play(board, col, p)
for budget in (0.05, 0.25, 1.0, 2.0):
    move, depth, nodes = anytime_move(board, 1, budget)
    print(f"budget {budget:4.2f}s -> column {move}, deepest completed depth {depth:2d}, nodes {nodes:,}")
```

```console
$ python3 -I anytime.py
budget 0.05s -> column 3, deepest completed depth  3, nodes 263
budget 0.25s -> column 3, deepest completed depth  4, nodes 1,720
budget 1.00s -> column 3, deepest completed depth  5, nodes 8,906
budget 2.00s -> column 3, deepest completed depth  6, nodes 17,430
```

Forty times the budget bought three plies. Node counts move by a few thousand between runs, because the deadline is wall-clock time. My first version had a bug worth keeping: a timeout fired between `play` and its undo left the shared board half-played, and the next budget chose a different column at the same depth. An anytime search must be interruptible *cleanly*, which is why the loop now searches a copy.

Taaha's later edit is the punchline. Once his code was fast enough he dropped iterative deepening entirely and searched all 42 plies, with a 10-ply fallback, in under 0.3 seconds on Kaggle. Peter Cnudde, in the same [thread](https://www.kaggle.com/competitions/connectx/discussion/158614), put it from the other side: "If you can make things fast enough, the code can get much simpler." When the game is small enough to solve, the time manager is scaffolding you remove.

### 3.2 Ten seconds for a whole game: chess

The FIDE and Google Efficient Chess AI Challenge gave each engine 10 seconds per game, a 0.1 s delay per move that is lost if unused, one 2.20 GHz core, 5 MiB of RAM and a 64 KiB compressed submission. Every top-ten engine with a writeup or code was alpha-beta; the question was what fits.

![NNUE: a knight move changes 2 of 768 inputs, so the accumulator is updated, not recomputed](/imgs/blogs/game-agents-search-under-a-time-budget-3.webp)

The figure is the core of **NNUE**, the efficiently updatable network from Shogi and Stockfish. Inputs are 768 binary features, one per (colour, piece, square); a move flips two of them, so the hidden layer can be updated by subtracting one weight row and adding another instead of recomputing. linrock's [winning engine](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/linrock-my-solution-cfish-nnue-data-1st) ("minifish", [code](https://github.com/linrock/minifish)) used one hidden layer of 64 neurons and even skipped the incremental update, because at that width a full recompute is cheap and the code bytes were worth more. His measured result: "a simple network can be much stronger (+100 elo) than HCE", the hand-crafted evaluation.

Why does a network this small win? Because alpha-beta multiplies a small edge per leaf across millions of leaves. The evaluator does not need to be deep; it needs to be slightly better than the alternative and fast enough not to cost a ply. Niboshi (10th) learned the converse: a 15x15 convolution in place of the feature transformer was compact on disk but evaluated like an 896-wide layer, too slow to repay. In a 10-second game, nodes per second are part of the model's quality.

The clock itself was tuned like a parameter:

- **Approvers** ([2nd](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/approvers-approvers-submission-2nd)) shipped four short-time-control features: skip odd root depths, move on after a root fail-high, check the clock inside quiescence search, and scale moves-to-go as time runs down. All four "hurt the performance in long time controls".
- **linrock** tuned sudden-death time management with SPSA at 20 seconds rather than 10, to account for the delay and pondering, and accepted a "3-4% error loss rate" from his 896 KB hash rather than shrink it.
- **Fix the bugs?** ([3rd](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/fix-the-bugs-fix-the-bugs-solution-write-up-3rd)) backported post-2021 search patches and measured each by SPRT, then left a +14 Elo hash doubling unshipped to keep a RAM margin.

Afterwards Approvers played each rival 40,000 games: linrock came out 3.95 Elo below them, Fix the bugs? 3.43. At that resolution, search engineering and ladder luck are the same size.

### 3.3 MCTS with a learned prior: dozens of looks, chosen well

Hungry Geese is four snakes on an 11 by 7 torus, moving at once, with 1 second per step plus a 60-second pool. One step has ${3^4 = 81}$ joint outcomes; the traps close 10 to 20 steps after you enter them. Nearly the whole top ten combined a network with search, and the [Goosebumps writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/goosebumps-goosebumps-solution-2nd-place) is the clearest record of why.

![Hungry Geese: the slowest searcher, 20 to 50 looks per second, placed highest](/imgs/blogs/game-agents-search-under-a-time-budget-4.webp)

Read the chart right to left. LiamK's hand-written MCTS reached 300,000 to 400,000 states per second in Rust; it led early, then "steadily fell away as RL competitors improved" and sat near 1189. The same team's neural agent ran **PUCT** ([AlphaZero's selection rule](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago)) at 20 to 50 iterations per second in pure Python and finished 2nd, 1.3 points behind the winner: ten thousand times fewer looks, each chosen by a network that knew what a trap looks like. The fast agent's weakness, in LiamK's words: the search "would be very confident that an opponent would move in a certain direction ... and then the opponent would do something completely different."

With 30 iterations, the prior *is* the search. Goosebumps' own hypothesis for losing 1st: HandyRL's self-play network "made better initial predictions" than their clone, which "rarely made it to step 200 when playing against itself without search". The [Hungry Geese post](/blog/machine-learning/learn-from-kaggle/kaggle-hungry-geese-solutions) has a toy where, at 30 iterations, a good prior finds the best move 87% of the time and a bad one 21%. Teams then bent the tree toward the game:

- **Goosebumps:** mask certain-death moves; drop food from the state key to go deeper; mix each opponent's predicted policy with uniform noise, $\pi_i = (1 - w_i)\,\hat\pi_i + w_i \cdot 0.25$, fitting $w_i$ per opponent in-game.
- **NejuMixWATORI** ([3rd](https://www.kaggle.com/competitions/hungry-geese/writeups/nejumixwatori-3rd-place-solution)): treating step 199 as terminal skipped the last network call, their biggest single win for search depth.
- **CGILAB x H2O.ai** ([7th](https://www.kaggle.com/competitions/hungry-geese/discussion/263486)): decoupled PUCT with tree reuse, 50 to 150 simulations per second, and +0.5 on opponents' priors for moves next to our head.
- **takedarts** ([5th](https://www.kaggle.com/competitions/hungry-geese/writeups/takedarts-5th-place-solution-geesezero)): DUCT (decoupled UCT for simultaneous moves) in an AlphaZero loop written from scratch, about 40 to 60 iterations per move.
- **TCOR3** ([8th](https://www.kaggle.com/competitions/hungry-geese/writeups/tcor3-8th-place-solution)): an NNUE in C++ with AVX2, about 100k nodes per second locally; on the last day they chose moves by mean value as well as visits, which "greatly reduced" pointless deaths.
- **THE GOOSE IS LOOSE** ([9th](https://www.kaggle.com/competitions/hungry-geese/discussion/255931)): Stockfish-style alpha-beta with iterative deepening over a HandyRL network, trusted only when it strongly disagreed with the policy; ONNX Runtime cut inference to a third to free time for it.

Lux AI Season 1 needed one more trick. A.Saito ([8th](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294603)) spent a month writing a C++ engine, then ran MCTS where joint actions for dozens of units cannot be enumerated: the tree expands only a few joint actions sampled from a proposal network and adds more as a node is visited more, **progressive widening**. Both players pick by UCB1, so simultaneous moves are handled.

### 3.4 Spending the overage pool

The pool is where search agents differ most and writeups say least. Four teams wrote their rule down.

![Four overage rules: buy time while search shifts, when value drops, drop augmentation, hand over to a fallback](/imgs/blogs/game-agents-search-under-a-time-budget-5.webp)

The curves are illustrative; each trigger is the team's own.

- **Goosebumps (Geese):** after 0.93 s of search, if the less likely move has gained ground but its policy shift is still under 0.12, buy another 0.5 s; stop when the shift crosses 0.12 (play it), slides back (play the favourite), the move has used 3 s, or less than 2 s remains. Time goes only where the decision is in motion.
- **A.Saito (Lux S1):** when the best action's value drops below 0.42, buy 3 more seconds. Time goes where the position looks bad.
- **Flat Neurons (Lux S3)**, the [winner](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/flat-neurons-1st-place-approach-by-flat-neurons): past 30 seconds of overage, switch flip test-time augmentation off. The policy has no search; the pool protects a fixed cost.
- **Isaiah Pressman (Orbit Wars)**, the [winner](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin): his 200M-parameter transformer still timed out in about 8% of 4-player games on slow machines, so with 1 second of pool left the agent hands the game to a 5M-parameter model. By the critic's estimate most games were decided by then.

The first two spend on uncertainty, the last two on survival: degrade gracefully, never forfeit.

### 3.5 When the future is computable: simulate one future, not a tree

Branching search assumes you do not know what the opponent will do. In Kore you largely do. Every launched fleet carries a public flight plan such as `N5E5S5W`, fixed until it lands, so the board 25 turns out is mostly arithmetic.

![Kore: public flight plans make the defence at t+8 a sum, 35 defenders against 40 attackers](/imgs/blogs/game-agents-search-under-a-time-budget-6.webp)

The ledger is ex-Team Durrett's attack test ([3rd](https://www.kaggle.com/competitions/kore-2022/writeups/ex-team-durrett-3rd-place-solution-attack-the-oppo)) on illustrative numbers: a 25-turn simulator, assuming no new orders, counts defenders at arrival and attacks only when the yard falls. They dropped RL because "many features can be computed analytically". Harm Buisman's [winning bot](https://www.kaggle.com/competitions/kore-2022/writeups/harm-buisman-1st-place-solution) kept the same kind of ledger, the actual damage and damage potential of both players for every cell and future turn, and added a tree search over "(almost all) potential routes", with depth capped by the plan length a fleet may carry, complexity tuned to the time left, and caches that persist between turns. Nebula (19th) took the opposite path: a [Rust simulator](https://www.kaggle.com/competitions/kore-2022/writeups/nebula-writing-a-fast-simulator) for MCTS that ran a couple of thousand simulations per turn and still lost to his rules baseline.

Lux AI Season 2 is the same idea on a bigger board. ry_andy_'s [winner](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/ry-andy-1st-place-solution) ([code](https://github.com/ryandy/Lux-S2-public)) repeats "determine actions for all units, update the state" for about 2.9 of its 3 seconds, which gives "anywhere from 5 to 50+ steps worth of planning". It never branches: it rolls out its own policy, guessing opponent moves only in limited combat. Because the game charged power whenever a robot's action queue changed, a rollout that yields a ready-made queue was worth more than a smarter single step.

![Steps ahead per agent: long horizons roll one assumed future; the only branching search looks 2 steps](/imgs/blogs/game-agents-search-under-a-time-budget-7.webp)

Read the colours: almost every long horizon in this series is one assumed future rolled forward, and the only branching search in the chart looks 2 steps. flg, the best RL agent in Lux S2, could predict only 6 to 8 queue steps with a second network and a pattern matcher before the clock ran out ([writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/flg-flg-s-approach-deep-reinforcement-learning-wit)); a forward pass per step is expensive and a rules step is not. The same trick came back inside learned agents: Hober Malloc ([Orbit Wars 2nd](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars)) simulated each body 19 turns ahead "assuming nobody launches again" and fed the series to a transformer, and flg's [6th place](https://www.kaggle.com/competitions/orbit-wars/writeups/6th-rl-league-search-with-a-custom-edge-atte) in Orbit Wars put a two-step search on top of an RL policy. In Kaggriculture, nk raised a public planner's lookahead [from 8 to 48](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-lookahead-and-night-purchase-guard).

### 3.6 Search inside rules: score, assign, route

The rules winners searched too, one step at a time. Tom Van de Wiele's [Halite bot](https://www.kaggle.com/competitions/halite/discussion/183543) scores every ship's goals (collect here, return there, attack that base) across the board, then a planner gives each ship one task in priority order and refuses conflicts. The 4th-place team, Uninstall LoL, replaced the order with one joint optimisation ([writeup](https://www.kaggle.com/competitions/halite/discussion/183727)).

![Halite: greedy priority order scores 12, one joint assignment scores 17](/imgs/blogs/game-agents-search-under-a-time-budget-8.webp)

On these illustrative scores, the first ship grabbing its favourite (9) forces the second into a bad target (2): 12. Assigning all ships at once gives 17. Uninstall LoL reported that one `linear_sum_assignment` over every scored move beat their old move order "significantly"; mzotkiew ([6th](https://www.kaggle.com/competitions/halite/discussion/185865)) did the same with summed "intentions". It is an exact search over one step's joint action, and it lets independent rules act as a team without the per-unit credit assignment that sank RL in Halite.

![A scored first-move BFS in Maze Crawler and a box-limited, time-aware Dijkstra in Lux S2](/imgs/blogs/game-agents-search-under-a-time-budget-9.webp)

Maze Crawler's winner, Maksim Savelev ([writeup](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-1st-place-preliminary-solution-wr)), describes "a fully heuristic agent: no learning, no search tree", and then the left panel: one breadth-first search from the factory records, for every reachable cell, the arrival time, the jump cooldown and the *first move* toward it; every cell is scored, mostly by steps before the rising floor reaches its row at the arrival tick, and the agent plays the first move toward the best. The search expands jump edges and keeps the better-scoring route, not the shorter. MhalTeddy ([Lux S2 9th](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/408001)) shows how to make a pathfinder fit a clock: search only the start-to-goal box plus a one-cell margin, allow a one-turn stay, and treat friendly positions up to 30 turns ahead and enemies one turn ahead as obstacles, the reservation table of space-time A*.

20 Questions is the odd one out: a search over a hypothesis space, not a game tree. c-number ([1st](https://www.kaggle.com/competitions/llm-20-questions/writeups/c-number-1st-place-solution)) bisected 116,937 candidate nouns by probability mass, with an LLM precomputed into a lookup table so play time stayed cheap. The lesson matches chess: put the expensive model offline and keep the per-step loop simple.

## 4. What search bought, measured

Writeups rarely isolate search, but five did.

![What search bought in five writeups, each in its own unit: rating, win rate, Elo](/imgs/blogs/game-agents-search-under-a-time-budget-10.webp)

Each panel keeps the team's own unit; compare shapes, not heights. Adding a value network and MCTS to A.Saito's policy was worth 110 to 170 rating points; CGILAB's search lifted win rate by 14.25 points over a supervised network in 400 games against three public agents, and two hand fixes added 11.75 more. Petit Canard's search was worth "+6.4 percentage points (0.71 → 0.77)"; the rounded endpoints differ by 6, so the 6.4 comes from unrounded values. Each chess patch was small and SPRT-confirmed. NejuMixWATORI's gain came from search used *offline*, as a teacher (section 6).

## 5. When search stopped helping

From Lux AI Season 3 in 2025, every prize-money competition went to self-play RL, and none of those winners searched a game tree at play time. Two causes recur in the writeups.

**The policy absorbed the search.** Unown Gradiant ([PTCG Strategy 2nd](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/team-unown-gradiant-solution-all-decks-on-hand)) found that MCTS gains "vanished beyond 1B training steps". Luca, the [winner](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000), tried search "during training and inference. Neither sufficiently benefited." A policy trained on billions of decisions has already seen what a shallow search would explore. In 2021 a network trained for a day on one machine left plenty for search to correct.

**Hidden information breaks the tree.** In the Pokémon TCG the opponent's hand, deck order and prize cards are hidden. A tree that pretends to see them is confidently wrong.

![PTCG: search over sampled hidden hands, and which top teams kept or dropped search](/imgs/blogs/game-agents-search-under-a-time-budget-11.webp)

The left panel is Petit Canard's fix ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787069823045)): **Gumbel MCTS** ([mctx](https://github.com/google-deepmind/mctx), [Danihelka et al., 2022](https://openreview.net/forum?id=bERaNdoegnO)) where every simulation fills the opponent's unseen cards from the nearest replay decklist, a fresh sample each time, evaluates only your own decisions and stops at your next turn. Averaging over sampled worlds is a crude but honest information-set search. The right panel is the scorecard. Rmy ([9th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788435877208)): determinized MCTS "did not help". palsystem ([2nd in simulation](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788449799640)): beam search and critic re-ranking were inconsistent, yet a limited breadth-first simulation of each legal option, used as *features*, stayed. KawattaTaido ([6th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787373273295)) kept an AND/OR mate search (+0.40 points) and rejected value lookahead and full own-turn search as "too costly or noisy". The survivors searched something narrow and exact (a forced win, one option's outcome) or sampled the hidden state honestly.

The clock was not the reason. PTCG gave 10 minutes per player per game with no per-move limit ([cabt.json](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/cabt/cabt.json)), the most generous budget in the series, and search still lost.

## 6. Search moved to training time

Search did not disappear after 2025; it changed jobs. Where the clock binds, a slow searcher is a teacher, and its output becomes data:

- **NejuMixWATORI** fed games from a GPU searcher, which plays far more iterations than the one-second agent, back into cloning: +20 to 30 rating.
- **TCOR3** trained its NNUE on about 200,000 self-play games played at 0.1 s per move, which they called "probably not enough".
- **linrock's** chess network learned from 10B Stockfish-scored positions, then 12B from Leela Chess Zero runs: a learned evaluation distilled from searches far deeper than 10 seconds allows.
- **Kaggriculture's winners** ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe)) built a simulated-annealing solver over each day's worker routes, scored by a dynamic-programming estimate of future days; it held public 1st on its own in mid-September, then became a teacher for the network, and one of their rules still hands day 29 to it.
- **The simulators.** Every Orbit Wars prize team rewrote the engine, and Frog Parade's Rust port ran 110,000 steps per second in [Lux S3](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions): the fast engine A.Saito and Nebula had written for search became the RL environment.

This is the AlphaZero bargain seen from Kaggle: search improves the policy offline, the policy guides search online, and under a one-second clock the offline half carries the weight. [MuZero](/blog/machine-learning/reinforcement-learning/muzero-mastering-games-without-rules) pushes the same idea further by learning the model the search runs on.

## 7. The technique matrix

![Technique matrix: 18 teams that searched against 10 techniques, row counts 5, 7, 11, 9, 6, 3, 3, 6, 9, 3](/imgs/blogs/game-agents-search-under-a-time-budget-12.webp)

Read it by rows, counted from the cells. A learned network inside the search leads (11 of 18), ahead of MCTS (7) and alpha-beta (5). A time manager and an explicit opponent model are stated by 9 each, offline search and a fast engine rewrite by 6 each; forward simulation, route search and joint assignment have 3 each, all from rules-led bots. The "?" cells cluster in the time-manager row: the most decisive engineering is the least documented.

## 8. What did not work

Each item is reported in a writeup:

- **MCTS for a perfect agent:** Taaha Khan dropped it, "a large amount of programming effort for little increase in search"; glazed's MCTS stayed imperfect ([ConnectX post](/blog/machine-learning/learn-from-kaggle/kaggle-connectx-solutions)).
- **MCTS on a slow, late simulator:** Nebula's Kore MCTS lost to his rules bot; Team Breakfast ([Kore 10th](https://www.kaggle.com/competitions/kore-2022/writeups/team-breakfast-10th-place-solution-team-breakfast)) found the stock simulator "way too slow".
- **Speed without an opponent model:** LiamK's 10x faster Rust search gained only modestly.
- **Near-deterministic policies as priors:** Goosebumps' fast A2C and IMPALA agents were "too close to deterministic" to serve MCTS; MCTS inside their training loop "was too slow to train".
- **A clone plus fast compiled search:** weaker than either part alone (Goosebumps).
- **Search over a mature self-play policy:** Luca, Unown Gradiant, palsystem, Rmy in PTCG.
- **Exact multi-agent search under a clock:** Bart von Meijenfeldt's conflict-based search ([Lux S2 15th](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/bart-von-meijenfeldt-15th-place-a-goal-based-logic)) blew the time limit; A* with a reservation table replaced it.
- **Cheap bytes, expensive nodes:** Niboshi's convolutional chess evaluator.

## 9. Every other writeup that searched

Beyond the table, these writeups used search as a main idea. ConnectX: Peter Cnudde and Joel Cartwright's compressed books ([thread](https://www.kaggle.com/competitions/connectx/discussion/158614)), cobase2010's 24-ply book with MTD(f) and Tony Robinson's Python solver ([thread](https://www.kaggle.com/competitions/connectx/discussion/310075)). Hungry Geese: tereka's team ([11th](https://www.kaggle.com/competitions/hungry-geese/discussion/263655)) multiplied the policy by a C++ decoupled-UCT score with 10-turn playouts. Chess: nagiss ([4th](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/nagiss-4th-place-solution)) added a 2,489-parameter correction network to Stockfish 16's hand-crafted evaluation, worth 30 Elo at half weight, and Niboshi ([10th](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/niboshi-niboshi-s-solution)). Orbit Wars: simulated annealing that "failed" ([39th](https://www.kaggle.com/competitions/orbit-wars/discussion/714020)), a co-evolutionary planner ([163rd](https://www.kaggle.com/competitions/orbit-wars/discussion/713435)), MCTS over baseline rollouts ([186th](https://www.kaggle.com/competitions/orbit-wars/discussion/713494)) and a single-turn Rust MCTS that "probably wasn't the right one" ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/rust-solution-the-good-bits-mcts-game-represent)). PTCG: No Free MIST Energy's belief-aware ISMCTS (45th) and matsurih's "Search Where the Policy Hesitates" (43rd), both indexed in the [PTCG post](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions), and rules plus light search ([92nd](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/92ndcompression-not-accumulation)); search is named in 256 Strategy report titles and subtitles, MCTS or ISMCTS in 85. Kaggriculture: an opening book with daily annealing and beam search, no ML ([32nd](https://www.kaggle.com/competitions/kaggriculture/writeups/32nd-place-solution-opening-book-and-heuristics)). Maze Crawler: Henry Solberg's exact dynamic programs ([12th](https://www.kaggle.com/competitions/maze-crawler/writeups/5th-place-a-rules-based-bot-without-much-search)) and Davide Stenner's Hungarian assignment with space-time reservations ([7th](https://www.kaggle.com/competitions/maze-crawler/writeups/7th-place-global-task-optimization-hungarian-mat)). Each competition post indexes every writeup of its competition.

## 10. Lessons

1. **Ask what the game hides before you choose search.** Deterministic, fully observed, or publicly committed futures (ConnectX, Kore, chess) reward search; hidden hands (PTCG) punish it unless you sample them.
2. **Under a tight clock, the evaluator decides the search.** Twenty well-chosen looks beat 400,000 blind ones in Hungry Geese; a 64-neuron NNUE beat the hand-written evaluation by 100 Elo in chess.
3. **Make the agent anytime, then make it interruptible cleanly.** Iterative deepening, a fallback answer, a copy of the state the timeout can abandon.
4. **Spend the pool on purpose.** Buy time where the decision is still moving or the position is bad, and keep a floor and a fallback model for the end.
5. **If the future is public, simulate one future.** A rollout of your own policy is cheaper than a tree and often enough (Kore, Lux S2).
6. **Once the policy has seen billions of steps, move search offline.** Use it to make data, books and teachers, and measure before you keep it at play time.

**If you enter a game like this:** read `actTimeout` and `remainingOverageTime` from the environment JSON on day one; write a fast, parity-tested engine; build the anytime loop and its fallback before the clever search; log time per step on Kaggle's machines; and ablate search against the bare policy whenever the policy improves. For the learning side, see the [imitation-learning post](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays); [*Self-play, leagues and opponent pools*](/blog/machine-learning/learn-from-kaggle/game-agents-self-play-leagues-and-opponent-pools) and [*Rules, search or RL: the Kaggle game-agents playbook*](/blog/machine-learning/learn-from-kaggle/rules-search-or-rl-kaggle-game-agents-playbook) are coming in this series.

## References

**Writeups.** ConnectX: [Taaha Khan](https://www.kaggle.com/competitions/connectx/discussion/188305) · [Cnudde, Cartwright](https://www.kaggle.com/competitions/connectx/discussion/158614) · [2022 thread](https://www.kaggle.com/competitions/connectx/discussion/310075). Halite IV: [1st](https://www.kaggle.com/competitions/halite/discussion/183543) · [4th](https://www.kaggle.com/competitions/halite/discussion/183727) · [6th](https://www.kaggle.com/competitions/halite/discussion/185865). Hungry Geese: [2nd](https://www.kaggle.com/competitions/hungry-geese/writeups/goosebumps-goosebumps-solution-2nd-place) · [3rd](https://www.kaggle.com/competitions/hungry-geese/writeups/nejumixwatori-3rd-place-solution) · [5th](https://www.kaggle.com/competitions/hungry-geese/writeups/takedarts-5th-place-solution-geesezero) · [7th](https://www.kaggle.com/competitions/hungry-geese/discussion/263486) · [8th](https://www.kaggle.com/competitions/hungry-geese/writeups/tcor3-8th-place-solution) · [9th](https://www.kaggle.com/competitions/hungry-geese/discussion/255931) · [11th](https://www.kaggle.com/competitions/hungry-geese/discussion/263655). Lux S1: [8th](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294603). Kore: [1st](https://www.kaggle.com/competitions/kore-2022/writeups/harm-buisman-1st-place-solution) · [3rd](https://www.kaggle.com/competitions/kore-2022/writeups/ex-team-durrett-3rd-place-solution-attack-the-oppo) · [10th](https://www.kaggle.com/competitions/kore-2022/writeups/team-breakfast-10th-place-solution-team-breakfast) · [19th](https://www.kaggle.com/competitions/kore-2022/writeups/nebula-writing-a-fast-simulator). Lux S2: [1st](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/ry-andy-1st-place-solution) · [4th](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/flg-flg-s-approach-deep-reinforcement-learning-wit) · [9th](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/408001) · [15th](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/bart-von-meijenfeldt-15th-place-a-goal-based-logic). 20Q: [1st](https://www.kaggle.com/competitions/llm-20-questions/writeups/c-number-1st-place-solution). Chess: [1st](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/linrock-my-solution-cfish-nnue-data-1st) · [2nd](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/approvers-approvers-submission-2nd) · [3rd](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/fix-the-bugs-fix-the-bugs-solution-write-up-3rd) · [4th](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/nagiss-4th-place-solution) · [10th](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/niboshi-niboshi-s-solution). Lux S3: [1st](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/flat-neurons-1st-place-approach-by-flat-neurons). Orbit Wars: [1st](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin) · [2nd](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars) · [6th](https://www.kaggle.com/competitions/orbit-wars/writeups/6th-rl-league-search-with-a-custom-edge-atte) · [39th](https://www.kaggle.com/competitions/orbit-wars/discussion/714020) · [163rd](https://www.kaggle.com/competitions/orbit-wars/discussion/713435) · [186th](https://www.kaggle.com/competitions/orbit-wars/discussion/713494) · [Rust MCTS](https://www.kaggle.com/competitions/orbit-wars/writeups/rust-solution-the-good-bits-mcts-game-represent). PTCG: [Luca](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000) · [palsystem](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788449799640) · [Unown Gradiant](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/team-unown-gradiant-solution-all-decks-on-hand) · [Petit Canard](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787069823045) · [KawattaTaido](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787373273295) · [Rmy](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788435877208) · [92nd](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/92ndcompression-not-accumulation). Kaggriculture: [1st](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe) · [32nd](https://www.kaggle.com/competitions/kaggriculture/writeups/32nd-place-solution-opening-book-and-heuristics) · [nk](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-lookahead-and-night-purchase-guard). Maze Crawler: [1st](https://www.kaggle.com/competitions/maze-crawler/writeups/maze-crawler-1st-place-preliminary-solution-wr) · [7th](https://www.kaggle.com/competitions/maze-crawler/writeups/7th-place-global-task-optimization-hungarian-mat) · [12th](https://www.kaggle.com/competitions/maze-crawler/writeups/5th-place-a-rules-based-bot-without-much-search).

**Code, environments, papers.** [minifish](https://github.com/linrock/minifish) · [ry_andy_ Lux S2](https://github.com/ryandy/Lux-S2-public) · [Lux S3 env](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/lux_ai_s3/lux_ai_s3.json) · [cabt.json](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/cabt/cabt.json) · [mctx](https://github.com/google-deepmind/mctx) · [Gumbel planning](https://openreview.net/forum?id=bERaNdoegnO).

**Series posts.** [Simulation competitions](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work) · [ConnectX](/blog/machine-learning/learn-from-kaggle/kaggle-connectx-solutions) · [Halite IV](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions) · [Hungry Geese](/blog/machine-learning/learn-from-kaggle/kaggle-hungry-geese-solutions) · [Lux S1](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions) · [Kore](/blog/machine-learning/learn-from-kaggle/kaggle-kore-2022-solutions) · [Lux S2](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions) · [20Q](/blog/machine-learning/learn-from-kaggle/kaggle-llm-20-questions-solutions) · [Chess](/blog/machine-learning/learn-from-kaggle/kaggle-efficient-chess-ai-solutions) · [Lux S3](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions) · [Orbit Wars](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions) · [PTCG](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions) · [Kaggriculture](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions) · [Maze Crawler](/blog/machine-learning/learn-from-kaggle/kaggle-maze-crawler-solutions) · [Imitation from replays](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays). RL background: [Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago) · [MuZero](/blog/machine-learning/reinforcement-learning/muzero-mastering-games-without-rules).

**Wave 4 posts.** [Self-play](/blog/machine-learning/learn-from-kaggle/game-agents-self-play-leagues-and-opponent-pools) · [Playbook](/blog/machine-learning/learn-from-kaggle/rules-search-or-rl-kaggle-game-agents-playbook)
