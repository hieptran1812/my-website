---
title: "Kaggle Santa 2023: solving 398 twisty puzzles in the fewest moves with commutators, insertion and beam search"
date: "2026-12-07"
publishDate: "2026-12-07"
description: "A deep-dive into every published writeup from Santa 2023, the Polytope Permutation Puzzle: why a 33x33x33 cube that the sample solution scrambled in 123,431 moves could be solved in 4,399, how the winners built 8-move commutators that touch only three stickers, why inserting them in the middle of a solution beats appending them, and what carries over to Santa 2026's shortest arithmetic programs."
tags: ["kaggle", "learn-from-kaggle", "competition", "combinatorial-optimization", "group-theory", "rubiks-cube", "beam-search", "commutators", "permutation-puzzles", "simulated-annealing"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 55
---

> **TL;DR.** Santa 2023 (December 19, 2023 to January 31, 2024, 1,054 teams, USD 50,000 over four prize places) handed out 398 scrambled twisty puzzles: Rubik-style cubes from 2x2x2 to 33x33x33, two-ring "wreaths" and spherical "globes". You submitted a move list per puzzle; the score was the total number of moves. The sample submission (the scramble, reversed) cost 1,220,590 moves. **KMCoders won with 53,770**, 22.7 times shorter. Every top writeup converged on the same core idea: find short move sequences called **commutators** that permute only three pieces and leave everything else alone, then place them not at the end of the solution but **at whatever point in the middle makes them shortest**, so neighbouring moves cancel. Around that core sat beam search, simulated annealing, parity bookkeeping and off-the-shelf cube solvers. **19 post-competition writeups found, all covered.** Beyond the writeups, this post reads the public source code of all four top teams, which changes two things their prose does not say: the solo 4th place also inserted commutators mid-sequence, and three public submission files merged puzzle by puzzle come within 13 moves of the best total anyone assembled from all competitors after the deadline. **The lesson:** in a shortest-program contest, the winners do not search for programs; they search for *edits* to a program, and they precompute a library of edits with tiny side effects.

[Santa 2024](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions) used an LLM as a frozen scoring function. Santa 2023 needed no machine learning to win. It is the closest ancestor of the Santa 2026 Elf Calculator, which asks for the shortest arithmetic programs. Two sibling deep-dives cover [Santa 2021](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2021-merry-movie-montage-solutions) (Merry Movie Montage) and [Santa 2025](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2025-christmas-tree-packing-solutions) (Christmas Tree Packing).

## The task in 60 seconds

Each of the 398 rows in `puzzles.csv` gave a puzzle type, an initial state, a solution state and a number of wildcards. A state is a list of sticker colours, one letter per facelet: 24 facelets on a 2x2x2 cube, 6,534 on a 33x33x33. The file `puzzle_info.csv` gave, for each of the 26 puzzle types, the allowed moves as explicit permutations of facelet positions. A move is a name like `f1`, `r0` or `d2`; prefixing it with a minus sign means its inverse. Your answer for a puzzle was a dot-separated move string such as `f1.-r0.d2.d2`.

![Puzzle card: cube, wreath and globe, the input facelet string, the output move string and the score](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-1.webp)

The three families were:

- **Cubes** `cube_N/N/N` for N = 2 to 10, 19 and 33. An N-cube has 3N generators: `f0` to `f(N-1)`, `r0` to `r(N-1)`, `d0` to `d(N-1)`, each a quarter turn of one slice. A half turn costs two moves, and a turn of an inner slice costs exactly as much as a turn of a face.
- **Wreaths** `wreath_K/K`: two rings of K cells that cross at two points, with only two generators, `l` and `r` (rotate the left or right ring by one cell). Sizes 6 to 100.
- **Globes** `globe_R/C`: R+1 latitude rows of 2C cells each, with row rotations `r0` to `rR` and half-sphere flips `f0` to `f(2C-1)`, each flip turning a semicircle of every row upside down. Sizes from 1/8 up to 3/33 and 8/25.

You were scored by the total length of all 398 move strings. A puzzle counted as solved if the final state matched the solution state in all but at most `num_wildcards` facelets; 80 of the 398 puzzles allowed at least one wildcard. Most solution states used six colours; some cubes were checkerboards, and some puzzles (the `N0;N1;...` cubes, some globes) gave every facelet a distinct label, so no two pieces are interchangeable. The leaderboard was 100% public: what you saw was your final rank, with no shake-up possible. There was no runtime limit and no hidden test: pure offline optimisation.

## Why it is hard: the group is astronomically large, and moves are clumsy

A standard 3x3x3 cube has 43,252,003,274,489,856,000 reachable states. The minimum number of moves that solves *every* position, God's number, is 20 when a half turn counts as one move and 26 in the quarter-turn metric ([cube20.org](https://www.cube20.org/)). Santa 2023 also counts middle-slice turns as one move, so neither number transfers exactly, but a counting argument gives an honest floor: with 18 moves per step, how long must sequences be before there are as many as there are states?

```python
import math
G = 43_252_003_274_489_856_000          # states of a standard 3x3x3 cube
moves = 18                              # f0,f1,f2,r0..r2,d0..d2 and their inverses
reach, L = 1, 0
while reach < G:
    L += 1
    reach += moves * (moves - 1) ** (L - 1)   # never undo the previous move
print(f"3x3x3: {G:.3e} states, {moves} moves per step -> need L >= {L}")
```

```console
3x3x3: 4.325e+19 states, 18 moves per step -> need L >= 16
```

So some 3x3x3 scrambles must need at least 16 moves. The winners averaged 22.2 moves over the 120 3x3x3 puzzles (2,665 in total), close to that floor. For the big puzzles, optimality was never on the table; the question was how fast you could build a short solution at all.

The real difficulty is that every move is a blunt instrument. On a 4x4x4, one quarter turn of `f0` moves 32 of the 96 facelets. Late in a solve, any single move wrecks dozens of solved stickers. The sample submission spent 764,655 moves on cubes, 356,493 on globes and 99,442 on wreaths, and the winning file spent 40,766, 11,771 and 1,233.

![Sample-submission moves versus winning moves for cubes, globes and wreaths](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-2.webp)

### The one idea everybody needed: commutators

The way out is a speedcuber's construction. Take two move sequences A and B and play `A B A⁻¹ B⁻¹`. If A and B touch disjoint sets of pieces, the four parts cancel completely. If they overlap in only a few positions, only those few pieces end up moved. This is a **commutator**, and wrapping it as `C (A B A⁻¹ B⁻¹) C⁻¹` (a **conjugate**) moves its effect to any other set of positions that C can bring into place. The 1st-place team called a commutator that cycles exactly three pieces a **3-rot**; 2nd place called short few-piece sequences **combos**; 11th place called them 3-cycles.

The script below applies sequences from the writeups with the permutations in `puzzle_info.csv` and counts facelets that move.

```python
import ast, csv, sys
csv.field_size_limit(10**9)
info = {r["puzzle_type"]: ast.literal_eval(r["allowed_moves"])
        for r in csv.DictReader(open(sys.argv[1]))}

def apply(ptype, seq, n):
    state = list(range(n))
    for m in seq.split("."):
        inv = m.startswith("-")
        p = info[ptype][m.lstrip("-")]
        if inv:  # inverse permutation
            q = [0] * n
            for i, j in enumerate(p):
                q[j] = i
            p = q
        state = [state[j] for j in p]
    return state

for ptype, seq in [
    ("cube_4/4/4", "f1.r1.-f1.-r1"),
    ("cube_4/4/4", "d3.f2.d2.-f2.-d3.f2.-d2.-f2"),
    ("cube_9/9/9", "f4.-d2.-f0.d2.-f4.-d2.f0.d2"),
    ("globe_1/8", "f0.r0.f0.r1.f0.-r1.f0.-r0"),
    ("globe_1/8", "f0.r1.-r0.f0.-r1.r0"),
]:
    n = len(next(iter(info[ptype].values())))
    s = apply(ptype, seq, n)
    moved = [i for i in range(n) if s[i] != i]
    single = apply(ptype, seq.split(".")[0], n)
    print(f"{ptype:11s} {seq:30s} len={len(seq.split('.'))} "
          f"facelets={n} moved={len(moved)} (one move alone moves {sum(single[i]!=i for i in range(n))})")
```

```console
cube_4/4/4  f1.r1.-f1.-r1                  len=4 facelets=96 moved=6 (one move alone moves 16)
cube_4/4/4  d3.f2.d2.-f2.-d3.f2.-d2.-f2    len=8 facelets=96 moved=3 (one move alone moves 32)
cube_9/9/9  f4.-d2.-f0.d2.-f4.-d2.f0.d2    len=8 facelets=486 moved=3 (one move alone moves 36)
globe_1/8   f0.r0.f0.r1.f0.-r1.f0.-r0      len=8 facelets=32 moved=3 (one move alone moves 16)
globe_1/8   f0.r1.-r0.f0.-r1.r0            len=6 facelets=32 moved=4 (one move alone moves 16)
```

The 4x4x4 3-rot is the 1st-place example, the 9x9x9 one is 2nd place's, and the two globe sequences come from both writeups. Eight moves to move three facelets, where a single move disturbs 32 or 36: that trade is the whole competition.

![Facelets disturbed on a 4x4x4 by one move, a 4-move commutator and an 8-move 3-rot](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-3.webp)

Commutators have a cost, too. A 3-rot fixes at most three pieces in eight or more moves, an efficiency of under 0.4 pieces per move. Early on, raw moves fix pieces more cheaply, so every serious pipeline had a rough phase with elementary moves and a precise phase with commutators. The two hard constraints that tie them together are:

1. **Orbits.** A piece can only travel within its orbit, the set of positions the moves can carry it to. On an NxNxN cube, an inner centre piece at face position (a, b) can only reach the 24 positions related to it by symmetry. That splits a 33-cube into hundreds of small independent sub-puzzles.
2. **Parity.** Every 3-rot is an even permutation. If an orbit is in an odd arrangement, no amount of 3-rots will finish it. Some single move must flip its parity first, and every team handled this explicitly.

## Scorecard

| Rank | Team | Score | Key idea | Writeup |
|---|---|---|---|---|
| 1 | KMCoders | 53,770 | 3-rots inserted at any point in the sequence; cycle-count bound | [1st place](https://www.kaggle.com/competitions/santa-2023/discussion/472405) |
| 2 | PreferredSantaClaus | 57,222 | "Combos" inserted via conjugates; 24/48-piece sub-problems | [2nd place](https://www.kaggle.com/competitions/santa-2023/discussion/476997) |
| 3 | nagiss+Newtonians | 62,848 | Beam search over precomputed few-piece sequences, 180 threads | [3rd place](https://www.kaggle.com/competitions/santa-2023/discussion/476792) |
| 4 | Rafbill | 64,423 | Staged pruning-table solvers plus cycle insertion (read from the code) | [4th place](https://www.kaggle.com/competitions/santa-2023/discussion/472386) |
| 5 | Deer Labor Standards Ombudsman | 75,858 | | no writeup |
| 6 | Nick Pog | 79,845 | | no writeup |
| 7 | Andrei Asanau | 81,331 | | no writeup |
| 8 | [wleite] | 81,550 | | no writeup |
| 9 | PoC | 87,826 | | no writeup |
| 10 | Yurii Dzeryn | 88,193 | | no writeup |
| 11 | Nawid Sayed | 91,974 | Greedy over commutators, sharing the A half | [11th place](https://www.kaggle.com/competitions/santa-2023/discussion/472574) |
| 12 | Garden Tellers | 95,484 | Parity from the sample's odd moves; beam search | [12th place](https://www.kaggle.com/competitions/santa-2023/discussion/473094) |
| 13 | hiyodori411 | 99,743 | | no writeup |
| 14 | birdwatcherSantaMaster | 107,693 | Repeated 5x5x5 solver, then greedy 3-rots | [14th place](https://www.kaggle.com/competitions/santa-2023/discussion/472437) |
| 15 | Fu Ryo | 109,195 | Cluster by cluster, bidirectional search plus beam | [15th place](https://www.kaggle.com/competitions/santa-2023/discussion/473230) |
| 16 | Always Day Zero | 112,907 | Optimal small puzzles; travelling-salesman orbit ordering | [16th place](https://www.kaggle.com/competitions/santa-2023/discussion/472489) |
| 17 to 20 | 下次一定, prvi, Borys Minaiev, One Musketeer | 126,537 to 134,963 | Two have public code, see the long tail | no writeup |
| 21 | Horea | 137,029 | Additive move families | [approach post](https://www.kaggle.com/competitions/santa-2023/discussion/472924) |
| 25 | BTEKA | 162,051 | Modified Minkwitz tables for globes | [25th place](https://www.kaggle.com/competitions/santa-2023/discussion/472530) |
| 37 | Bill | 388,443 | Random prefixes plus a public solver | [writeup](https://www.kaggle.com/competitions/santa-2023/discussion/472816) |
| 43 | WOOSUNG YOON | 428,960 | Hand-solving method, hard-coded | [writeup](https://www.kaggle.com/competitions/santa-2023/discussion/472430) |
| 65 | Transformer Is All You Need | 577,577 | Transformer predicting the next move | [writeup](https://www.kaggle.com/competitions/santa-2023/discussion/472606) |
| 66 | Oleksiy Kononenko | 578,936 | RCube for the big cubes | [writeup](https://www.kaggle.com/competitions/santa-2023/discussion/472420) |
| 85 | Group of Order 5 | 683,920 | Ensemble, A* with a wildcard schedule, ML random walks | [85th place](https://www.kaggle.com/competitions/santa-2023/discussion/472703) |
| 107 | Taaniel Uleksin | 708,914 | MILP models | [writeup](https://www.kaggle.com/competitions/santa-2023/discussion/472513) |
| 116 | Rob Pratt | 713,065 | Three MILP formulations and lower bounds | [writeup](https://www.kaggle.com/competitions/santa-2023/discussion/473263) |
| 132 | co-Santa | 760,310 | Puzzles as integer linear programs | [writeup](https://www.kaggle.com/competitions/santa-2023/discussion/472483) |

Ranks and scores come from the Kaggle leaderboard API. Ranks 5 to 10 published no writeup, so the in-depth sections cover the ten highest-ranked writeups: ranks 1 to 4, 11, 12, 14, 15, 16 and 25. I searched their members' forum comments and GitHub accounts and found method information for one of them only. A member of 6th place Nick Pog (79,845), William Cook, wrote in the [host's thanks thread](https://www.kaggle.com/competitions/santa-2023/discussion/472391) that his teammates ran a beam search that built solutions as lists of commutators, and that he optimised the flattened move list, adding that optimising at the commutator level would have been better. No widths, runtimes or code are public, so that is all this post says about them.

Rafbill led in early January (a "Congratulations Rafbill!" thread appeared on January 9), and the organisers' recap called it the Santa with the most leaderboard changes in recent history.

## 1st place, KMCoders (53,770): 3-rots inserted wherever they are cheapest

KMCoders (wata and kitamasa) published a Rust solver with a detailed README. Their 33x33x33 puzzle 281 took 4,719 moves, the 10x10x10 puzzle 272 took 454, and a 9-row by 50-column globe (puzzle 396) took 949. Wreaths got a simple beam search; cubes and globes shared one principle.

**What they did.** First, they enumerated shortest 3-rots. On the cube, by symmetry, only four cluster shapes needed enumerating: the diagonal centres of a 4x4x4, the cross centres of a 5x5x5, the off-diagonal off-cross centres of a 6x6x6, and the edges of a 4x4x4. A bidirectional search found every shortest 3-rot for every triple of positions; the longest was 14 moves. On the globe they used one base 3-rot, `f0.r0.f0.r1.f0.-r1.f0.-r0`, and a breadth-first search to find a setup sequence A that brings any three target pieces to where that base acts, giving `A.R.-A`.

Then they solved in four stages:

1. **Special parts.** Corners (and on odd cubes, the face centres and edge midpoints) do not have convenient 3-rots, so they were solved first by reducing to a 2x2x2 (bidirectional search) or 3x3x3 (an existing optimal solver). On a globe with an odd number of rows, the middle row is solved by just rotating it.
2. **Make every cluster even.** Each non-face move flips the parity of every cluster it touches (except diagonals), so finding moves that make all clusters even is a **system of linear equations mod 2**. Starting from that, they ran **simulated annealing** on the move sequence, scoring "sequence length + 1.5 × misplaced pieces", with parity-preserving neighbourhoods: swap `d[i]` for `r[i]` or `r[n-1-i]`, swap two adjacent moves, insert or delete a parity-neutral pair. Swapping adjacent `di.rj` to `rj.di` equals appending a tiny commutator, so that neighbourhood was very local.
3. **Rough solve with short sequences.** The 4-move commutator `di.rj.-di.-rj` performs two 3-rots at once, and `di.rj.rk.-di.-rj.-rk` does two of those in six moves. A greedy step picked the (sequence, insertion time) pair with the lowest "added length per newly solved piece" until about half the pieces were solved.
4. **Finish with 3-rots inserted at arbitrary times.** This is the signature idea.

![Appending a 3-rot at the end versus inserting a cheaper one mid-sequence where moves cancel](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-4.webp)

**Why insertion beats appending.** Suppose the current solution is a[0]...a[T-1] and you need to cycle pieces (i j k). You could append the 3-rot B for (i j k). But you could also insert, at any time t, a 3-rot B' for the *positions those pieces occupy at time t*; because a 3-rot touches nothing else, the final state is the same. T insertion points give T candidate 3-rots, some shorter than B, some whose first move cancels the move before them (`A'.ri` then `-ri.B'` saves two moves).

**How they decided when to stop.** For each cluster they decomposed the remaining permutation into cycles. A cycle of length L needs ⌊L/2⌋ 3-rots, so the minimum for a cluster is the sum of ⌊L_i/2⌋. With repeated colours the decomposition is not unique, so they searched for the one minimising that sum (feasible because a cube cluster has only 24 pieces). They only accepted insertions that lowered this bound.

```python
def min_3rots(cycle_lengths):
    """1st place: minimum 3-rots to sort a cluster = sum(floor(L_i / 2))."""
    return sum(c // 2 for c in cycle_lengths)

for cycles in [(3,), (5,), (3, 3), (2, 2), (24,), (7, 5, 3)]:
    print(f"cycles {cycles!s:11s} -> {min_3rots(cycles)} three-rotations")
```

```console
cycles (3,)        -> 1 three-rotations
cycles (5,)        -> 2 three-rotations
cycles (3, 3)      -> 2 three-rotations
cycles (2, 2)      -> 2 three-rotations
cycles (24,)       -> 12 three-rotations
cycles (7, 5, 3)   -> 6 three-rotations
```

![A 24-piece cluster with cycles of length 7, 5 and 3 needs 3 + 2 + 1 = 6 three-rotations](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-5.webp)

The search over insertions came in two flavours: a beam search keeping the top k (about 100,000) shortest sequences for each remaining 3-rot count, which won on small cubes, and a one-step-lookahead greedy that inserts the next 3-rot near the previous insertion point, which won on large cubes.

**Globes** used hill climbing with kicks instead of annealing, left row offsets free until the end (`450123` to `012345` costs two shifts), and penalised broken adjacencies, since most moves preserve neighbours. The rough phase used `f0.r0.f0`, which shifts half of one row against half of another. After solving each pair of rows independently with a beam of about 100,000, they **merged** the per-cluster sequences, sharing flips (`fj.r0.fj` on one row and `fj.r1.fj` on another become `fj.r0.r1.fj`, two moves saved) and swapping `r0` for `-r1` when it helped. The best merge of two clusters is a dynamic program in O(C²L²) time for C columns and sequence length L.

**What it bought.** A 3,452-move margin over 2nd place (the globe total, 11,771, is not the best one: 2nd place reached 11,229). "Find a solution" became "choose where to insert tiny edits", with an exact bound saying which edits mattered.

### Inside the KMCoders code

The [repository](https://github.com/wata-orz/santa2023_permutation_puzzle) has a longer README than the forum post, the Rust solver, the final `submission.csv` and a per-puzzle `scores.csv`. It carries no licence file, so the excerpts below are my pseudocode with links to the exact lines, not copies.

**Parity as a linear system.** The fact "each non-face quarter turn flips the parity of the clusters it touches" turns stage 2 into Gaussian elimination over the field with two elements ([solve_cube.rs, lines 1019 to 1052](https://github.com/wata-orz/santa2023_permutation_puzzle/blob/7aed8e61aa30dc1b69565e3111a4b636fb25c8fe/solution/src/bin/solve_cube.rs#L1019-L1052)):

```console
moves    = inner-layer turns only (faces and the middle layer are skipped)
A[i][j]  = 1 if move j displaces exactly 4 pieces of cluster i
b[i]     = parity of cluster i relative to the target
x        = gaussian_elimination(A, b) over GF(2)
append every move j with x[j] = 1
```

A quarter turn that moves four members of a cluster is a single 4-cycle, which is an odd permutation. A turn that moves eight members is two 4-cycles, which is even, hence the test for exactly four. Because parity does not care about order, choosing which layers to turn is pure linear algebra: no search, no heuristic.

![Parity fix as a small linear system over GF(2): clusters, inner-layer moves and the solution vector (illustrative)](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-18.webp)

**Annealing that cannot break parity.** After the linear solve, simulated annealing minimises `1.5 × misplaced + length` for 20 million iterations with temperature falling from 3 to 0 ([lines 997 to 1158](https://github.com/wata-orz/santa2023_permutation_puzzle/blob/7aed8e61aa30dc1b69565e3111a4b636fb25c8fe/solution/src/bin/solve_cube.rs#L997-L1158)). Its four neighbourhoods (change one turn to a same-parity twin, swap neighbours, insert a parity-neutral pair, delete such a pair) all preserve every cluster parity, so the invariant bought by the linear solve survives the whole anneal. Globes got hill climbing with kicks on a different four-term score, `length + 3 × wrong pieces` plus penalties for right-row, wrong-position pieces and broken adjacencies.

**Insertion at every time step.** The signature step ([lines 314 to 364](https://github.com/wata-orz/santa2023_permutation_puzzle/blob/7aed8e61aa30dc1b69565e3111a4b636fb25c8fe/solution/src/bin/solve_cube.rs#L314-L364)) in pseudocode:

```console
snapshot[t] = piece positions after the first t moves          (computed once)
for every t, in parallel:
    map the cluster's current positions back through snapshot[t]
    for every 3-cycle that lowers the cycle bound:
        for mv in table_of_3rots(mapped i, k, j):
            saved = overlap(solution[:t], mv) + overlap(mv, solution[t:])
            cost  = len(mv) - saved
keep the best 1,000 by (cost, cost / gain) per t, 10,000 overall
then try a second step of lookahead on those within 2x of the best
```

Line by line: `snapshot[t]` answers "where was the piece that now sits here, at time t"; a 3-rot chosen for those earlier positions has, on the final state, exactly the effect asked for. `overlap` counts moves annihilated at both seams, including commuting turns on the same axis, so a longer table word can beat a shorter one. The second lookahead is a cheap two-ply search over the best candidates.

**The exact bound, with duplicate colours.** The [cycle decomposition routine](https://github.com/wata-orz/santa2023_permutation_puzzle/blob/7aed8e61aa30dc1b69565e3111a4b636fb25c8fe/solution/src/bin/solve_cube.rs#L1161-L1236) builds, for each piece, the list of target slots whose colour it could fill, then depth-first searches all ways of splitting the 24 slots into cycles. It adds `len // 2` per cycle, prunes when the partial cost exceeds the best found, and accepts only decompositions with an even number of even-length cycles (the overall permutation must be even). It returns both the bound and every 3-cycle that lies on some optimal decomposition. With repeated colours the choice of which identical sticker goes where is itself being optimised, and that is a quantity plain sticker-mismatch heuristics cannot see.

**Wreaths** use a beam grouped by the positions of the two beads of one colour, keeping the top 300 per group with a visited set of 2 to the power 30 hash buckets ([solve_wreath.rs](https://github.com/wata-orz/santa2023_permutation_puzzle/blob/7aed8e61aa30dc1b69565e3111a4b636fb25c8fe/solution/src/bin/solve_wreath.rs#L63-L130)). A comment asked why it groups that way; the question was never answered.

### A runnable toy of insertion

The script builds the smallest globe (`globe_1/8`, 32 cells) from scratch, tabulates every 3-cycle reachable as `A·B·A⁻¹` with a setup A of at most four moves around one 8-move base 3-rot, and then, for random 60-move "current solutions" and random 3-cycles still owed, compares appending the fix with inserting it at the best time.

```python
import random

N = 32                                   # globe_1/8: two rows of 16 cells
def rot(row):                            # move r<row>: rotate one row by one cell
    p = list(range(N))
    for c in range(16):
        p[row*16 + c] = row*16 + (c + 1) % 16
    return tuple(p)
def flip(j):                             # move f<j>: turn a half-sphere upside down
    p = list(range(N))
    for k in range(8):
        a, b = (j + k) % 16, 16 + (j + 7 - k) % 16
        p[a], p[b] = b, a
    return tuple(p)

MOVES = {"r0": rot(0), "r1": rot(1), **{f"f{j}": flip(j) for j in range(16)}}
inv = lambda m: m if m[0] == "f" else (m[1:] if m[0] == "-" else "-" + m)
for m in ("r0", "r1"):
    q = [0]*N
    for i, j in enumerate(MOVES[m]):
        q[j] = i
    MOVES["-" + m] = tuple(q)

def run(word, state=tuple(range(N))):    # state[i] = which sticker sits at cell i
    for m in word:
        state = tuple(state[j] for j in MOVES[m])
    return state

def reduce(word):                        # cancel neighbouring m, m^-1
    out = []
    for m in word:
        if out and out[-1] == inv(m):
            out.pop()
        else:
            out.append(m)
    return out

def as_cycle(perm):                      # a 3-cycle as a canonical {cell: from} set
    return frozenset((i, j) for i, j in enumerate(perm) if i != j)

BASE = "f0 r0 f0 r1 f0 -r1 f0 -r0".split()
assert len(as_cycle(run(BASE))) == 3

# library: shortest A + BASE + A^-1 for every 3-cycle reachable with |A| <= 4
table, frontier = {}, [[]]
for depth in range(5):
    for a in frontier:
        for core in (BASE, [inv(m) for m in reversed(BASE)]):
            w = reduce(a + core + [inv(m) for m in reversed(a)])
            key = as_cycle(run(w))
            if key not in table or len(w) < len(table[key]):
                table[key] = w
    if depth < 4:
        frontier = [a + [m] for a in frontier for m in MOVES if not a or m != inv(a[-1])]
print("3-cycles in the library:", len(table))

def insert_cost(sol, t, goal):
    """Splice a word at time t so that the FINAL state changes exactly as `goal` says."""
    suffix = run(sol[t:])                # suffix[i] = cell at time t that ends at cell i
    need = frozenset((suffix[i], suffix[j]) for i, j in goal)
    if need not in table:
        return None
    return reduce(sol[:t] + table[need] + sol[t:])

rng = random.Random(7)
keys = sorted(table, key=sorted)
gain_total, trials, done = 0, 200, 0
for _ in range(trials):
    sol = reduce([rng.choice(list(MOVES)) for _ in range(60)])
    goal = rng.choice(keys)              # the 3-cycle we still owe at the end
    results = [(len(w), t) for t in range(len(sol) + 1)
               if (w := insert_cost(sol, t, goal)) is not None]
    append = insert_cost(sol, len(sol), goal)
    best_len, best_t = min(results)
    best = insert_cost(sol, best_t, goal)
    want = tuple(run(sol)[dict(goal).get(i, i)] for i in range(N))
    assert run(best) == want == run(append)
    gain_total += len(append) - len(best)
    if done == 0:
        print(f"current solution {len(sol)} moves; append -> {len(append)}, "
              f"best insertion (t={best_t}) -> {len(best)}")
        done = 1
print(f"average saving of best insertion over appending: {gain_total/trials:.2f} moves "
      f"({trials} random cases)")
```

Output:

```console
3-cycles in the library: 8044
current solution 54 moves; append -> 70, best insertion (t=27) -> 66
average saving of best insertion over appending: 3.06 moves (200 random cases)
```

The library covers 8,044 of the 9,920 possible 3-cycles on 32 cells, and every spliced solution is checked in the script to produce the same final state as appending. Three moves per insertion sounds small until you multiply it by the thousands of insertions a large puzzle needs. The toy is mine, not KMCoders' code: their table holds every shortest 3-rot, so their gains come from a much larger choice.

### Budgets, comment thread and assessment

KMCoders published no hardware or total runtime. What the comments add: wata noted that 14 moves is the longest shortest 3-rot, not the longest ever needed to solve a cluster; the 3x3x3 alignment (rather than reduction) was a first idea that they kept because it lets 3-rots be inserted inside it and allows caching slow optimal solutions; wildcards were handled by simply stopping once the colour difference fell below the allowance; and even their 4x4x4 solutions are probably not optimal. The README is frank about two dead ends: no short local moves were found for globes as they were for cubes, and optimal cycle decomposition was infeasible on big globe clusters, where they fell back to counting misplaced pieces (beam width about 1,000, against about 100,000 for cube and per-cluster globe beams; other widths also appear in the source).

**Assessment.** There is no ablation table anywhere in their material, so the attribution is mine. The bulk of the gain over the public solvers must come from insertion plus the exact bound, because every other ingredient (commutators, beam search, parity handling) also appears lower on the board. It is the most transferable piece too: any problem where an edit's effect can be pulled back through a suffix cheaply admits it. The fragile part is the dependence on edits with tiny support; on a puzzle whose generators do not give 3-rots, the table is empty and the whole method stops.

## 2nd place, PreferredSantaClaus (57,222): combos, conjugates and the cheapest cube 33s

PreferredSantaClaus (flowlight, hogloid, qhapaq49, charmq, semiexp) scored cube 44,349, wreath 1,644, globe 11,229. Their three 33x33x33 cubes took 4,399, 4,361 and 6,462 moves, 15,222 in total, fewer than the winners' 16,208 on the same three puzzles.

**What they did.** They ran exhaustive searches over sequences up to length 8 to collect **combos**, sequences that permute only a few pieces. Then they gradually inserted moves or combos anywhere in the current solution to reduce the number of mismatched facelets, using greedy or beam search.

**The trick that made insertion cheap.** If you apply p then q, inserting f between them gives q(f(p(a))). That equals appending f' = q · f · q⁻¹, a conjugate of f, at the end. If f touches only a few pieces, f' touches only a few pieces too, and it can be computed fast if you have the suffix products. So for a sequence m1...mn they precomputed mn, m(n-1)·mn and so on, plus their inverses. Every insertion point then costs one small conjugation.

![Inserting combo f between p and q equals appending the conjugate q·f·q⁻¹](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-6.webp)

**The cube pipeline.** First, recolour edge pieces using the colour of the sticker attached to them on a real cube, so the solver knows which 3D piece each sticker belongs to. Then: insert moves and combos to cut mismatches; fix the very centres of odd cubes with a BFS over centre-row rotations; fix parity; solve each **24/48-piece problem** independently; finish the corners as a 3x3x3 (or a 4x4x4 for even cubes, to absorb an extra parity) using dwalton76's NxNxN solver and Chen Shuang's TPR 4x4x4 solver. The 24/48-piece problem is the orbit structure: on face position (a, b), the pieces at (a,b), (b,a), (N+1-a,b) and five other mirror images, across six faces, can only move among themselves.

Their parity analysis was precise. For edge pieces in rows i and N+1-i, face turns are even permutations and slice turns in those rows are odd, while every combo is even; so if the 3D edge permutation is odd, exactly one such slice turn is needed. An unexplained edge-midpoint parity on odd cubes was fixed empirically with pairs of face turns.

**Globes** used the same insertion loop, a parity fix (rows `r0` and `r(k-1)` are odd on their pieces; flips are odd or even depending on whether the row length is a multiple of 4), and for the two all-distinct globes (391 and 395, `globe_3/33`) an explicit enumeration of 3-piece rotations by repeated conjugation.

**Wreaths** got the most elegant treatment. Up to `wreath_21/21`, bidirectional BFS with states packed into 128-bit integers gave optimal answers. For `wreath_100/100` with 8 wildcards, they designed a constructive algorithm.

![wreath_100/100: fixing right-ring cells in the chain 0, 26, 52, 76, 4, 30](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-7.webp)

The two crossing points are 25 cells apart on the left ring and 26 on the right. To recolour a right-ring cell correctly, bring it to the bottom crossing, spin the left ring, and bring it back; this risks disturbing whatever sits at the top crossing, 26 cells along. So fixing cells in the order 0, 26, 52, 76, 4, 30, ... leaves only the last one wrong, and a second chain starting at 1 handles the rest, costing at most 8 mismatches, exactly the wildcard budget. A random preprocessing pass that fixes some cells on a first sweep shortened the later walks, and trying about 10⁶ random preprocessing patterns gave a 681-move solution.

**Why it worked.** Same core as 1st place, framed algebraically (conjugation), which made insertion fast and general.

### Inside the PreferredSantaClaus code

The team published a [Rust and Python repository](https://github.com/hogloid/kaggle_pfsanta_public) (no licence file, so pseudocode again) and a [score file](https://www.kaggle.com/competitions/santa-2023/discussion/472402) with per-puzzle move counts. Nothing about hardware or runtime is published.

**Sparse conjugation** ([perm.rs](https://github.com/hogloid/kaggle_pfsanta_public/blob/bb19e420d0b5dbfca386db612444014c2a6a3b84/cube-globe/src/perm.rs#L212-L223), [solver.rs](https://github.com/hogloid/kaggle_pfsanta_public/blob/bb19e420d0b5dbfca386db612444014c2a6a3b84/cube-globe/src/solver.rs#L548-L640)):

```console
suffix[p] = permutation of sequence[p:]        for p = len..0   (once per step)
moved points of the conjugate = suffix[p] inverse applied to the combo's moved points
for every p, for every combo (in parallel, 32 shards):
    delta  = change in mismatches when that conjugate hits the FINAL state
    profit = delta                                  (cube)
             2 * delta - (len(combo) - 2 * cancelled)   (globe)
pick a best candidate at random among ties, splice the combo in at p, update state
```

Each (position, combo) pair costs a handful of array reads because only the moved points are mapped, so the cost does not grow with the puzzle size. That is why this works on 6,534 stickers.

![Sparse conjugation: a three-point combo mapped back through the suffix lands on three other points (illustrative positions)](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-20.webp)

The globe `profit` line is a small piece of design worth copying: it prices a move against a fixed stickers-per-move exchange rate, and credits cancellation directly.

**Finding combos** ([solver.rs](https://github.com/hogloid/kaggle_pfsanta_public/blob/bb19e420d0b5dbfca386db612444014c2a6a3b84/cube-globe/src/solver.rs#L1105-L1200)). Cube candidates are all words of length 8 (and 4 for some classes) over one symmetry class's layer turns in which every generator's exponents sum to zero, which forces commutator-like words. A word is kept if it moves stickers of only that class, between one and five (or six) of them, is re-verified on the full cube, and is cached as a template that can be re-instantiated for any cube size. Globe combos are every word of length 6 and 8 over five generators: 15,625 and 390,625 words. The initial pass is greedy with a reduction threshold of 4; the routine named `anneal` in the source is in fact a beam search of width 64 with state deduplication. Parity is fixed by [inserting the cheapest conjugated layer turn](https://github.com/hogloid/kaggle_pfsanta_public/blob/bb19e420d0b5dbfca386db612444014c2a6a3b84/cube-globe/src/solver.rs#L1626-L1700) over all positions.

**The wreath code goes further than the writeup.** The writeup says random preprocessing patterns were tried about a million times. The [source](https://github.com/hogloid/kaggle_pfsanta_public/blob/bb19e420d0b5dbfca386db612444014c2a6a3b84/wreath-wildcard8/wreath.cpp#L289-L420) does 14,400 random restarts, each a bit-flip hill climb of up to 1,000 steps: a small search over the preprocessing, not blind sampling. A side directory holds a Minkwitz implementation the authors label inefficient and used only for part of `wreath_33/33`.

### 1st against 2nd, type by type

Recomputed from the winners' `submission.csv` and the 2nd-place score file (totals 53,770 and 57,222, matching the leaderboard):

| Puzzle types | 1st | 2nd | Shorter |
|---|---|---|---|
| cube 3x3x3 (120 puzzles) | 2,665 | 2,953 | 1st |
| cube 4x4x4 | 3,920 | 5,373 | 1st |
| cube 5x5x5 | 3,370 | 4,820 | 1st |
| cube 6 to 10 | 8,133 | 8,965 | 1st |
| cube 19 | 6,155 | 6,301 | 1st |
| cube 33 (3 puzzles) | 16,208 | 15,222 | 2nd |
| wreath 33 and 100 | 592 | 1,002 | 1st |
| globes except 3/33 and 8/25 | 3,496 | 4,290 | 1st |
| globe 3/33 (both orientations) | 6,361 | 5,175 | 2nd |
| globe 8/25 | 1,914 | 1,764 | 2nd |

![Move totals by puzzle type for 1st and 2nd place: 2nd wins the largest cubes and globes](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-19.webp)

This table is the closest thing the competition has to an ablation. 2nd place was **better on every one of the largest instances** (all three 33-cubes and all large globes, for example 830 moves against 1,107 on globe puzzle 391) and lost on the small and middle ones. Taking the shorter of the two files per puzzle gives 51,379, which is 2,391 below the winning score.

**Assessment.** The two top teams have the same core idea, and the difference is in the finishing tools. KMCoders' exact cycle bound, table of all shortest 3-rots and dedicated corner solvers pay off where there are many puzzles (the 215 3x3x3 to 5x5x5 cubes); 2nd place lost 2,951 moves to them on just the 3x3x3, 4x4x4 and 5x5x5 types. Its cheaper, size-independent combo templates appear to scale better to the giants. That reading is an inference from totals, not a controlled experiment.

## 3rd place, nagiss+Newtonians (62,848): one beam search for everything

The team of kibuna, nagiss and cnumber (the same three later won Santa 2024 as Hamiltonians) solved every puzzle type with the same tool: **beam search** whose transitions were precomputed sequences that change few pieces. Their code is C++.

**Cubes.** Like many teams they reduced big cubes to a 3x3x3 by solving face centres and edges, then used a solver. Doing centres and edges together was too hard, so they ran separate beam searches. For centres, the diversity of transitions dominated quality, so they precomputed every sequence of fewer than 8 operations (9 for small cubes) that changes few pieces, by depth-first search with pruning. For the 33x33x33 this used **more than 200 GB of RAM**. Edges needed fewer sequences, plus a "parallelize" transition: if the last transition was `f0.r2.b0`, try `f0.r2.r1.b0`, sneaking a second slice into the same commutator. The score was the Hamming distance to the solution, with heavier weights on stubborn pieces. The 33-cube needed incremental scoring and **180 threads**. For the 3x3x3 stage they used Kociemba's quarter-turn-metric optimal solver, because half-turn-optimal and quarter-turn-optimal solutions differ.

![Globe solved as two-row units, then merged so shared flips are paid once](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-8.webp)

**Globes.** They enumerated sequences by pruned DFS to depth 10, deduplicated those with identical permutations, and added sandwiches `A.X.-A` that still changed few pieces. Tens of millions of sequences went into the transition set. The globe was split into two-row units solved independently; an odd middle row needs only rotation. Unit solutions were combined with a dynamic program similar to longest common subsequence, so that flips from different units fire simultaneously; with more than two units they merged pairwise, and the writeup says every merge order was tried (the committed code merges units once, in unit order, and carries a comment that the merge may have a bug). All-distinct globes got an explicit parity fix (one `r` move if odd), after which only even-length sequences were used.

**Wreaths** used exhaustive search for small sizes (citing a public notebook) and beam search for 21, 33 and 100, with a lookahead DFS as the evaluator and move restrictions keyed to what sits at the first crossing (A: only `l`; B: only `r`; C: `l` or `r`). For `wreath_100/100` they needed the lookahead to reach depth 50 before the score stopped plateauing.

**What it bought.** 3rd place on one uniform method: where 1st and 2nd built exact structure, 3rd bought breadth with hardware.

### What the repository shows

The [team's C++ repository](https://github.com/Lgeu/santa23) has no licence, so these are pseudocode summaries with links. It does not contain the final merged 62,848 submission, so its solution files cannot be used as a score breakdown.

**A beam with no sorting** ([face_cube.cpp](https://github.com/Lgeu/santa23/blob/7c7f3f0262c5d2df1773eff09a387464d66324eb/cpp/face_cube.cpp#L1535-L1563)):

```console
for node in the current bucket:
    for action in precomputed sequences:
        cost  = len(action) - moves cancelled against the previous action
        score = mismatches after the action          (computed incrementally)
        slot  = random_integer() mod beam_width
        if slot is empty or score < slot.score:
            slot in bucket[moves_so_far + cost] = child(node, action)
```

Each child competes for one random slot, so there is no top-k selection and no state deduplication; diversity comes free from the randomness. Buckets are indexed by the real move count after cancellation. The width doubles after every successful solve, making it an anytime search. The default thread count is 16 and is set on the command line, so the 180 in the writeup is a run-time choice.

![Random-slot beam: each child drops into one random slot of the bucket for its real move count](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-21.webp)

**Parallelize** ([edge_cube.cpp](https://github.com/Lgeu/santa23/blob/7c7f3f0262c5d2df1773eff09a387464d66324eb/cpp/edge_cube.cpp#L1314-L1343)): take the last inserted sequence, pick an inner slice `a` that it uses and an unused slice `b`, add the same turn on `b` after every turn on `a` (and on the mirrored slice), and offer the result against the **parent** state. The setup moves of one 3-cycle are then shared by a second slice. This is the same economy as 11th place's grouping and 12th place's fusion, discovered inside the search.

![Parallelize: a second slice rides the setup moves of the same edit (illustrative)](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-22.webp)

**Configurations read from the code.** The committed face-formula scripts use search depths 7 and 8, where the writeup says under 8 operations and 9 for small cubes (9 shows up in the edge stage for orders 4 and 5). Edge search depth is 1 for order 3, 9 up to order 5, 8 up to order 19 and 7 above. The edge score is twice the number of edge stickers differing from the middle one, plus 100 times a parity term on even cubes. Globe defaults are `max_depth=10`, `max_conjugate_depth=4`, a sequence kept only if changed pieces times length is at most 56, then augmented by mirroring, row swaps and every flip offset. The wreath search is a beam that carries, for each node, the best penalty reachable within k further moves; the writeup says lookahead depth 50 was needed for `wreath_100/100`, and the committed constant is 55 (50 is the width per depth). Its penalty is 10 per misplaced bead plus spacing terms for the third colour. A static reading also suggests the third branch of the writeup's intersection-based move restriction is unreachable in the committed code; I have not run it.

**What it evolved from.** The repository's history contains earlier wreath runs with width 4 and depth 12. Against the final files, puzzle 336 went from 143 moves to 46 and puzzle 329 from 39 to 29. Several code changes happened in between, so this is not a clean ablation of width, but it shows how much of the wreath score was search budget.

**Assessment.** The real source of the gain is the size of the transition library (more than 200 GB of it for the 33-cube, by their account) and the hardware to search it, both of which are the least transferable things in the top four. What does transfer is the random-slot beam: it is a few lines, removes the sorting cost and the deduplication table, and suits any search where children are cheap to score incrementally. Ryo-style beams with sorted top-k and hashed state sets buy determinism at a memory cost that this team evidently chose not to pay. A colleague-to-colleague note: the same three people won [Santa 2024](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions) the following year.

## 4th place, Rafbill (64,423): staged exact solvers, then insertion

Rafbill, solo, was at the top of the board in early January. His [forum post](https://www.kaggle.com/competitions/santa-2023/discussion/472386) gives a [C++ repository](https://github.com/Rafbillpc/kaggle2023) and per-type scores and promises a description that, as of this writing, was never added. The repository (about 11,700 lines with data, no licence, no README) is readable, and it says a great deal. Everything below is read from the source and was not run.

**The cube solver is a staged, pruning-table search.** Each phase is an iterative-deepening A* started from many states at once (OpenMP over states), and the "beam" is simply the first 50,000 near-shortest phase solutions carried into the next phase, with half turns costing 2. The tables include BFS pruning tables and hashed "back tables" of exact distances near the goal; the optimal 3x3x3 phase uses depth 9. 4x4x4 runs three reduction phases then two-phase Kociemba with a parity filter; 5x5x5 runs five reduction phases.

**Big cubes are a stack of virtual 5x5x5s.** For N of 6 or more, after fixing centres, he runs a 4x4x4 reduction on the outer and innermost data, then, for each inner layer index i, builds a virtual 5x5x5 from edge layer i and its centre orbits, runs the five 5x5x5 phases, and maps the virtual moves back onto real slices. 14th place used the same trick by calling someone else's solver; here the solver is his own and speaks the competition metric.

**Then insertion.** The leftover oblique centres (and, for checkerboard or all-distinct targets, edges and several centre classes) are finished with 3-cycle insertion ([rubik_cycles.cpp](https://github.com/Rafbillpc/kaggle2023/blob/dbfeb746520d2d2b6223ef29a6c167155483cd9a/src/rubik_cycles.cpp#L272-L298)):

```console
library  = sequences from a 7x7x7 (M, then a b a' b') that change exactly one orbit
           6,576 corners; 29,256 and 56,064 edges; 718,812, 483,432, 224,448 centres
for position p in the current solution (walking backwards):
    for cycle k in the library (in parallel):
        d = mismatches of this orbit if k is inserted at p
        L = total length after merging moves
        if d < current and L <= best[d]:  keep it   (ties broken at random)
```

The trick in the code is that only one orbit is replayed per candidate, so a test is cheap, and the accepted rule is strict: mismatches must fall. It stops early once the mismatches fit the wildcard allowance.

![Rafbill's cycle insertion walking backwards through the solution, and the virtual 5x5x5 layer of a big cube](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-23.webp)

**Globes: insertion with paired flips** ([globe_solve.hpp](https://github.com/Rafbillpc/kaggle2023/blob/dbfeb746520d2d2b6223ef29a6c167155483cd9a/src/globe_solve.hpp#L178-L202)). Rows are handled as mirrored pairs. A beam indexed by the number of wrong tiles splits the current skeleton at every position (one thread each) and runs a depth-10 DFS that may open up to three nested flip pairs `f x ... f x`, turn rings, or step through skeleton moves. Because every inserted flip is closed again, the rest of the solution is left intact, and later row pairs receive the flip subsequence already in the solution so that they slot rotations between flips that are already paid for. The search stops after an improvement once past 200 million nodes.

![Globe search: a depth-10 insertion opening nested flip pairs inside an existing skeleton](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-24.webp)

**Wreaths** split into two regimes. Sizes up to 21 get exact bidirectional BFS, which is optimal for the exact target but ignores wildcards. Sizes 33 and 100 start from a random prefix and then insert, at any position, sequences up to length 10, accepting the best mismatch reduction per inserted move ([wreath_solve.hpp](https://github.com/Rafbillpc/kaggle2023/blob/dbfeb746520d2d2b6223ef29a6c167155483cd9a/src/wreath_solve.hpp#L212-L232)). The ratio is compared by cross-multiplication, with uniform random tie breaking.

**Per-type comparison with the winners**, recomputed from the committed `submission.csv` (64,423 in total, matching the leaderboard):

| Puzzle types | 1st | 4th | 4th shorter on |
|---|---|---|---|
| cube 3x3x3 | 2,665 | 2,903 | 13 of 120 |
| cube 4x4x4 | 3,920 | 3,380 | 48 of 60 |
| cube 33 | 16,208 | 22,024 | 0 of 3 |
| wreath 21 | 190 | 176 | 4 of 5 |
| wreath 100 | 406 | 239 | 1 of 1 |
| globe 6/10 | 831 | 812 | 4 of 5 |
| globe 3/33 | 6,361 | 6,889 | 6 of 8 |
| all 398 | 53,770 | 64,423 | 85 of 398 |

On `globe_3/33` he is shorter on 6 puzzles yet longer in total. There are no published runtimes, memory figures or ablations, and the committed code is not proven to reproduce every row (the repository keeps the shorter of each run).

![Per-type moves for 1st and 4th place: 4th wins small puzzles, 1st wins the giants](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-9.webp)

The submissions themselves are instructive. Comparing the published 1st- and 4th-place files puzzle by puzzle, Rafbill was strictly shorter on **85 of the 398 puzzles**. His totals beat the winners on `cube_4/4/4` (3,380 against 3,920), `wreath_100/100` (239 against 406), `wreath_21/21` (176 against 190), `globe_6/10` (812 against 831) and `globe_8/25` (1,906 against 1,914). He lost mostly on the giants: `cube_33/33/33` took 22,024 against 16,208, and `cube_19/19/19` took 8,157 against 6,155. The better of the two files per puzzle totals 52,700 (solverworld's comparison notebook). His staged solvers, tuned in the competition's own metric, beat the winners by 540 moves on the 4x4x4 and were never close on 33x33x33, where stage-by-stage solving costs far more than free insertion. Note that this is not a split between insertion and no insertion: he used insertion too, but only as the finisher.

## 11th place, Nawid Sayed (91,974): commutators that share their expensive half

Nawid Sayed, solo, spent about two weeks, used public solvers for regular cubes up to 5x5x5, and wrote everything else in Python with numpy on a 32 GB laptop (about 8 hours per 33-cube).

**The move library.** Two families of commutators `A B A⁻¹ B⁻¹`: 4-move ones like `f1.r1.-f1.-r1` (A = `f1`, B = `r1`) that permute six centres in two 3-cycles, useful early; and 8-move 3-cycles like `f0.r1.-f0.r0.f0.-r1.-f0.-r0` (A = `f0.r1.-f0`, B = `r0`), extended with conjugates C to reach any triple. He counted them: an orbit has 24 positions, so it has C(24,3) × 2 = 4,048 distinct 3-cycles, regardless of cube size. The 33-cube has 257 orbits (with coupled edge orbits counted once), about 1 million 3-cycles, and about 50 million once conjugates are included, giving many alternative ways to achieve the same 3-cycle.

![Two commutators sharing A merged into one: 16 moves become 10](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-10.webp)

**The key trick: grouping.** If two useful 3-cycles share their A part, P1 = `A B A⁻¹ B⁻¹` and P2 = `A B' A⁻¹ B'⁻¹`, their combined effect can usually be had as `A B B' A⁻¹ B'⁻¹ B⁻¹`. In his library A has three moves and B one, so two 8-move commutators cost 16 separately and 10 merged; his algorithm often merged 7 or 8 at once. It does not always work (his intuition: big-cube slices rarely collide), so a beam search checked valid combinations.

He also rewarded 3-cycles whose first moves cancel the last moves of the current sequence (`z⁻¹`, `z⁻¹ y⁻¹`, ideally `z⁻¹ y⁻¹ x⁻¹`). Corners, centre-centres and parity were fixed first.

**What it bought.** A single 3-cycle with conjugate takes 8 to 14 moves for at most 3 pieces, which he puts at 40% efficiency at best. His regular 33-cube took about 8,300 moves at roughly 66% efficiency, from grouping and cancellation alone.

**From the comment thread.** A reader proposed that grouping works because two parts of the merged word act on disjoint pieces; Sayed replied that this is sufficient but not shown to be necessary, and that order matters. He also reports spending about 70% of his time on cubes, and that for regular cubes his own approach needed about 30% more moves than the basic public solvers.

**Assessment.** Grouping is the cheapest large gain in the whole competition: it needs no table of all shortest words, only a library that shares its A parts, and it ran in Python on a laptop. It is also the most fragile to puzzle geometry, since it depends on many slices sharing a setup, which small cubes lack. His 66% efficiency on the 33-cube against a 40% ceiling for lone 3-cycles is the cleanest before-and-after number any team below 4th published.

## 12th place, Garden Tellers (95,484): parity for free, then beam search

Garden Tellers (sash2104 and catshand) scored cube 76,719, wreath 1,472 and globe 17,293. Wreaths and small cubes used bidirectional BFS or a simple beam; globes and large cubes used two steps.

![Moves that appear an odd number of times in the sample solution fix every orbit's parity](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-11.webp)

**Step 1, parity for free.** The sample submission is a valid (very long) solution. Applying the same move an even number of times never changes any parity, so the moves that appear an **odd number of times** in the sample solution, played once each, put every orbit in the right parity class. They trimmed it by hand. For puzzle 283 the prefix was `f0.f16.f2.f4.f5.f6.f11.f12.f13.f14`; for 257, `f3.r3.f1.f2`. Odd cubes also aligned their six central pieces here.

**Step 2, beam search over parity-preserving moves.** Beam width ran from 1 to 100 on cubes and 1 to 10 on globes. Candidates: parity-preserving move pairs; all 3-rots `A.R.-A` around 8-move base commutators; 4- to 8-move few-facelet commutators; corner-twist and edge-flip commutators; and fusions, such as four 3-rots in the 12-move `-r1.r2.d0.f1.-f2.-d0.r1.-r2.d0.-f1.f2.-d0`. Public optimisers (shitovvladimir's group-theory notebook, the humble hill-climber) polished the result.

**Why it worked.** The 12-move fusion is 11th place's shared-A grouping again, and the parity trick reads an invariant off a file everyone already had.

**Beam bookkeeping from the replies.** The team explained that they keep one priority queue per number of matched stickers, each holding the best k states by fewest moves, so an 8-move candidate that gains 3 matches goes from queue t to queue t+3, which they frame as dynamic programming with states made equivalent by match count (a technique common in AtCoder heuristic contests). A reader of the winners' code pointed out that they also used several queues on wreaths, grouped by the position of the two intersection beads instead. Their per-type totals include 32,830 on the 33-cubes and 8,288 on `globe_3/33`.

**Assessment.** Twice the winners' 33-cube total (32,830 against 16,208) with a beam of 1 to 100 shows what parity-preserving search alone buys without insertion: a valid, fast, honest solution and no more. The odd-count parity trick is elegant and portable to any puzzle where a valid long solution is given.

## 14th place, birdwatcherSantaMaster (107,693): borrow a 5x5x5 solver, then three-point swaps

The team (cashfeg, sfujiwara, tomokiyoshida) published code "to prove that we are not cheating". **What they did.** They used dwalton76's NxNxN solver, but warned that its metric is wrong for this competition: a single wide half turn `16Uw2` is one move to the solver and to a human, but 32 moves here. So instead of running it on the full big cube, they ran it repeatedly on **5x5x5 sub-problems** extracted from the big cube, taking the corners, the edges and a chosen ring of centres as if they formed a 5x5x5. Repeating this solved the diagonal parts, the cross parts and the edges. What remained, the general inner centres, they finished with a greedy search over 3-rots, "the magic of swapping three points". Globes were reduced from m×n to several 1×n globes using only `f0` and `fn` flips, where 3-point swaps also exist.

![Reading a 5x5x5 sub-problem out of a 9x9x9 face (illustrative layout)](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-12.webp)

The repository is MIT-licensed (copyright 2023 Kei Harada), so one short piece can be quoted: the heuristic of the one-row globe reduction ([swap_1xn.py](https://github.com/k-harada/santa2023/blob/9e130f0a6bdf31dce79af99c1637efc44fb1b4a9/globe/solvers/swap_1xn.py#L12-L41), first branch shown).

```python
h_upper = np.int32(10 ** 9)
for upper_ind in range(2 * n):
    if state_list_int[upper_ind] == 0:
        h_upper_ = 0
        for i in range(2 * n):
            c = state_list_int[(i + upper_ind) % (2 * n)]
            if i < c:
                h_upper_ += abs(i - c)
            elif c <= i < c + counter[c]:
                h_upper_ += 0
            else:
                h_upper_ += abs(i - (c + counter[c] - 1))
        h_upper = min(h_upper, h_upper_)
return h_upper
```

It tries every rotation of a ring that starts at colour 0 and sums each bead's distance from the block of positions its colour should occupy, where `counter[c]` is how many beads share that colour, so identical beads cost nothing anywhere inside their block. The minimum over rotations is a rotation-invariant Manhattan-style estimate. The solver then applies swaps until both rings score zero. The authors note that the repository alone does not reproduce the submission, because post-processing and parallel parameter runs, which "significantly improved the score", are missing. The writeup title says 15th; the final leaderboard says 14th.

**Why it was limited.** Their own assessment: a 5x5x5 solver is not efficient here, but they had no better way to align edges. The gap to 11th and 12th place, about 12,000 to 16,000 moves, is roughly the cost of solving with metric-mismatched tools and appending rather than inserting.

## 15th place, Fu Ryo (109,195): one cluster at a time

Fu Ryo, solo, published the submission and a GIF-rendering notebook.

**Cubes.** For each cluster in turn (face centres first, then edges, then corners), search with **bidirectional brute force** for move sequences that swap that cluster's pieces without disturbing anything already aligned, then use those sequences in a **beam search** scored by matched pieces. The 3x3x3 and 4x4x4 cubes also used Elias Frantar's rob-twophase solver and Chen Shuang's TPR solver.

![Cluster by cluster: face centres, then edges, then corners](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-13.webp)

**Wreaths** aligned the two crossing cells first, then a beam search reached the solution within the wildcard allowance on every wreath. **Globes** have huge clusters, so he paired pieces at the same latitude in mirrored rows and repeated the same search-then-align routine pair by pair.

**What it bought.** A solid silver: brute-force search rediscovers the few-piece commutators the top teams built by construction, at a higher move cost.

A later comment adds one detail: the final runs used a width-1 beam that keeps the state at every depth and restarts the search from any of them, repeatedly, which is a cheap way to revisit early choices without a wide beam. Fu Ryo's [submission dataset](https://www.kaggle.com/datasets/fujiwararyo/santa2023-15th-place-submission) is public; no solver repository was found.

## 16th place, Always Day Zero (112,907): optimal where possible, operations research elsewhere

Andrew Rose's team (with jakkkc and davegreer) also ran the "Best achievable score" threads, publishing rounded best-known totals per puzzle type.

**Small puzzles, optimally.** BFS solved `cube_2/2/2`, `wreath_6/6` and `wreath_7/7` optimally; bidirectional BFS (BBFS) reached `wreath_12/12`; compressed states on a machine with lots of RAM reached `wreath_21/21`. Their table marks 315, 150, 128, 173 and 176 moves on those types as known optimal.

**Medium globes, Iterated BBFS.** Even the smallest globe was beyond BBFS, so they masked all but the first N cells to one symbol, solved that smaller pseudo-puzzle, then extended to N + M cells. Adapting N and M on the fly (expand when solves are fast, shrink when they stall) gave Adaptive IBBFS, their best method on globes 1/8, 2/6, 3/4, 6/4 and 6/8.

**Large globes.** Phase 1 ran BFS to a fixed depth, took *only the first* move of the best sequence, and repeated; at about 1 move per solved cell this was far cheaper than phase 2's roughly 6 moves per cell. Phase 2 used a database of tens of millions of conjugated pair-swap commutators (8 or 10 moves each) and greedily applied the best cells-solved-per-move entry.

![Orbit solutions ordered as an asymmetric travelling-salesman tour to maximise cancellation](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-14.webp)

**Cubes, with two operations-research steps.** After a prefix that solves as much as possible and an orbit solver that handles each 24-cell orbit with commutators:

- **Knapsack for wildcards.** Leaving an orbit unsolved saves its moves but costs wrong cells. Puzzle 277 had 176 wildcards (8% of its 2,166 facelets), so they greedily skipped orbits by moves-saved per cell-left-wrong, within the wildcard budget.
- **Asymmetric TSP for ordering.** Orbit solutions are independent, so their order is free. If orbit B's solution starts with the inverse of how A's ends, moves cancel. Setting the directed distance from A to B to minus the cancellation count and handing it to LKH-3 (which Rose had used in Santa 2022) maximises total cancellation.

**What it bought.** Optimal small puzzles and silver; the TSP step is 1st place's cancellation insight applied to whole orbit solutions. Their per-type totals (sum 112,907) include 41,078 on the 33-cubes and 11,853 on `globe_3/33`, against 12th place's 32,830 and 8,288, while beating 12th on 3x3x3, 4x4x4 and `wreath_21`. They give no before-and-after figure for the knapsack or the travelling-salesman step, so neither contribution can be sized, and they note they should have applied the ordering step to large globes too.

**Assessment.** This is the most textbook solution in the top 16: every sub-problem is mapped to a named operations-research tool. Its lesson for real work is that exact methods are worth it where the instance is small enough to certify (the marked optimal totals on the small wreaths and the 2x2x2), and that ordering independent edits is a free improvement anyone can bolt on afterwards.

## 25th place, BTEKA (162,051): Minkwitz tables for globes

BTEKA (yeoyunsianggeremie, alvaroborras, marksix, timothygao, codicon) finished with about 132k on cubes, 26k on globes and 3.6k on wreaths.

**Cubes.** Public repositories first: dwalton76 for edges, RCube for centres, a parity trick for the checkerboard cubes. That gave 23k on puzzles 281 and 282 and a 614k submission that was 3rd on the board one week in. The all-distinct `N0, N1, ...` cubes broke those solvers. Recolouring them as ordinary six-colour cubes solved the edges, leaving only centres, which split into many independent 24-square sub-problems. Bidirectional BFS was too slow there, so they switched to **beam search over commutators**, which cut puzzle 283 from 108k to 27k moves.

**Globes.** A constructive method first: split N/M globes into 2/M sub-globes, swap pieces between hemispheres with `f0.r0.f0`, fix inversions with a pair-swapping commutator, then merge so all flips become `f0`. That took each `globe_3/33` from 32k to 13k moves. Then they implemented a modified **Minkwitz algorithm**, a classical method that fills a table of short words (move sequences) for each level of a stabiliser chain, so that any permutation can be factorised as a product of table entries.

![globe_3/33 moves per puzzle: constructive 13,000, modified Minkwitz 1,700, winners under 800](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-15.webp)

Their changes: a much faster "Improve" step that picks a single random j (weighted towards small indices); filling orbits in reverse so new words feed later levels; random starting words of random length. In C++ with in-place permutation operations (a 3x speedup), table filling took hours per globe type: for `globe_3/33`, 1e9 rounds with the fast Improve (2 hours), then two passes with the paper's Improve (3 and 2 hours). After filling, factorisation is fast, so they ran about 10⁷ randomised factorisations per puzzle, each after 1 to 16 random initial moves, cutting moves by about 70% on `globe_3/4` and 20% on the big globes. The result: about 1,700 moves per `globe_3/33` and 2,500 per `globe_8/25`. Wreaths came from the public humble hill-climber, which took `wreath_100/100` to 2,500 moves.

**Published parameters.** For `globe_3/33` they ran table filling as (rounds, max starting word length) = 1e9 at length 4 with the fast Improve (2 hours), then 1e8 at length 32 and 1e8 at length 8 with the paper's Improve (3 and 2 hours); `globe_8/25` needed four passes of 4e8, 3e7, 1e8 and 1e8 rounds taking about 8 hours 20 minutes in total. Their failed variant picked base points greedily, which made later table entries grow exponentially long.

**Why it matters.** Minkwitz is the puzzle-agnostic answer, and a strong baseline, but the winners' insertion reached 6,361 for all eight `globe_3/33` puzzles, under 800 each, and 2nd place reached 5,175.

**Assessment.** The one step in BTEKA's pipeline that shows a clear, measured jump is the switch from bidirectional BFS to beam search over commutators (108,000 to 27,000 moves on puzzle 283). Minkwitz is what to reach for when you know nothing about a permutation group; once you can find short commutators, it is not competitive.

## The long tail, grouped by approach

**Algebraic shortcuts.** Horea (21st) generalised the grouping idea into "maximum non-contiguous sub-matrix sum": move sets that change a fixed number of elements regardless of cube size can be *added together*, paying the shared face moves once, and with 1D and 2D families of slice indices the best combination is a maximum-sum selection over a score matrix.

**Reduction with public solvers.** Bill (37th) ran the public "Solve All NxNxN Cubes" notebook after short random prefixes, about 15% shorter on small and medium cubes, then injected random `A A⁻¹` pairs into solutions to trigger new cancellations; they still beat the winning file on 15 individual puzzles. Oleksiy Kononenko (66th) adapted RCube, a solver built for cubes with thousands of layers, which cut the 33-cubes from 123,431 and 139,629 sample moves to 25,747 and 25,621. WOOSUNG YOON (43rd) hard-coded his own hand-solving method (centres, edges, corners) and shrank globes by tying pieces together.

**Machine learning.** Transformer Is All You Need (65th) trained a transformer to predict the next move and solved every wreath, every globe except 8/25, and cubes 3 to 6 with it (739 moves on the 6x6x6 puzzle 256). Group of Order 5 (85th) tried "ML-drifted random walks": rank moves by a model's predicted distance to solved, pick randomly among the top k, and restart until a walk succeeds; it solved small globes (2/6, 3/4) but not big ones.

**Ensembles and hill climbing.** Group of Order 5 (85th) also ran an ensemble of their best and public solutions, A* runs that use the wildcard count as a decreasing "reaction coordinate" on wreaths, and a group-theory optimiser; their file beat 1st place on 15 puzzles and every top team on one 3x3x3 (puzzle 104). Teammates' companion posts cover the optimiser and lessons (use a compiled language).

**Code without a writeup.** Two teams in the 19th and 20th places published repositories: [Borys Minaiev's solver](https://github.com/bminaiev/kaggle-santa-2023-rubiks-cube-sovler) and [itswin's solution repository](https://github.com/itswin/santa-2023) (20th, 134,963), whose README lists the public tools it relied on: SuperCubeSolver, dwalton76's solver, Chen Shuang's solvers and `twsearch`, used for phased solutions of small globes and for finding commutators on larger ones. Neither has an explicit licence, so nothing is quoted.

**Exact formulations.** Three posts modelled the puzzles as integer programs. co-Santa (132nd) used SCIP via PySCIPOpt and found hours of solve time even for small puzzles; Taaniel Uleksin (107th) built MILP models after an integer-programming paper on God's algorithm, with a CPLEX variant; Rob Pratt (116th) gave three MILP formulations and computed valid **lower bounds** on a relaxation where moves can happen simultaneously, and noted that the known optimal scores on `wreath_6/6` and `wreath_7/7` sit above those bounds. None scaled, but only these produced optimality certificates.

## After the deadline: merging, machine learning and a warning about scrambles

**Merging finished solutions.** A [thread maintained by SolverWorld](https://www.kaggle.com/competitions/santa-2023/discussion/472596) kept the best per-puzzle result across the public submission files of the placed teams and reports a best total of 50,523 once the collected [placed submissions](https://www.kaggle.com/datasets/jbomitchell/santa-polyhedra) were added. Merging only the three files I could recompute (1st, 2nd score counts and 4th) gives 50,536, just 13 moves more. So the remaining slack between top teams was almost entirely **complementary**, not extra skill hidden lower on the board.

**Machine learning beats the Santa bests on small cubes.** A. Chervov and co-authors acknowledge that their project grew out of this competition. [A Machine Learning Approach That Beats Large Rubik's Cubes](https://arxiv.org/abs/2502.13266) trains a small ResMLP (about 4 million parameters, 8 billion training states) to estimate diffusion distance from random walks and uses it inside a wide beam search. Its Table I compares mean solution lengths with the best solution from **any** Santa team per scramble:

| Cube | Scrambles | Santa best, mean | Paper, single agent | Paper, ensemble |
|---|---|---|---|---|
| 3x3x3 | 82 | 21.83 | 19.51 | not reported |
| 4x4x4 | 43 | 53.49 | 48.98 | 46.51 |
| 5x5x5 | 19 | 96.58 | not reported | 92.16 |

![Mean solution length on 3x3x3 to 5x5x5 cubes: best Santa solution against the machine-learning search](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-25.webp)

The beam widths are up to 2 to the power 24, with 29 agents for the 4x4x4 ensemble and 69 trained for 5x5x5. A single agent on the 4x4x4 averaged about 50 moves at width 2 to the power 24 against about 62 at 2 to the power 16, so a large part of the gain is search budget. The caveat matters: it covers only the three smallest cube sizes, nothing on the 6 to 33 cubes, globes or wreaths that dominate the score, and no cost comparison. It does not show ML would have won Santa 2023. Two follow-ups, [CayleyPy RL](https://arxiv.org/abs/2502.18663) and [CayleyPy Growth](https://arxiv.org/abs/2509.19162), describe the winners' approach (build small-support elements as new generators, then beam search on Hamming distance) as effective up to the 33-cube without a proof for arbitrary groups.

**A warning about the data.** In a reply under the [organisers' thanks thread](https://www.kaggle.com/competitions/santa-2023/discussion/472391), the host side explained that the sample solutions were generated by adapting SymPy's random group element routine to a free group, which leaves recurring subsequences and a non-uniform distribution of adjacent moves that nobody appears to have exploited. If you benchmark on these scrambles, they are not uniformly random walks.

## Technique matrix

![Technique matrix: ten highest-ranked writeups against eight techniques, with 4th place read from its code](/imgs/blogs/kaggle-santa-2023-polytope-permutation-puzzle-solutions-17.webp)

Counted from the cells: commutators 10 of 10, orbit decomposition 9, classical or public solvers 8, beam search 8, bidirectional or exhaustive BFS 8, explicit parity 7, annealing or hill climbing 3, and mid-sequence insertion 3: 1st, 2nd and 4th. An earlier version of this post counted 2 and left 4th place partly unknown; reading Rafbill's source settles it.

That insertion count is still the most telling one, but it needs a qualifier. 4th place shows that insertion used only as a finisher, after staged solvers have fixed the bulk of the puzzle, does not close the gap. What separates 1st and 2nd is that nearly the whole solve on the large puzzles is built by inserting. 16th and 11th place had partial versions, through ordering and grouping.

## Lessons, and what carries over to Santa 2026

**Search over edits, not over solutions.** A 4,000-move solution is too big to search from scratch. A library of precomputed edits with tiny side effects (3-rots, combos) turns the problem into choosing edits, and inserting them anywhere multiplies your options by the solution length. Conjugation (q · f · q⁻¹) is the algebra that makes "insert anywhere" as cheap as "append".

**Know your invariants before you search.** Orbits split a 33-cube into hundreds of independent 24-piece problems. Parity says some orbits need one specific odd move first. The cycle count ⌊L/2⌋ says exactly how many 3-rots remain. Teams that derived these spent search effort only where it could pay.

**Merge finished answers.** Keeping the shortest of three independent files per puzzle (50,536) is worth more than any single method improvement visible below 1st place. When outputs can be verified independently, ensembling is free.

**Use the metric the contest uses.** Good cube solvers optimise the wrong metric here (one wide half turn is 32 moves). Use them only for corners and small cubes.

**Santa 2026, the Elf Calculator,** asks for the shortest arithmetic programs and is still running until January 28, 2027, with no winners yet. Its nearest classical relative is the **addition chain**: the shortest sequence of additions, each summing two earlier values, that reaches a target number, a problem Knuth treats at length in *The Art of Computer Programming*, Volume 2. The Santa 2023 toolkit maps across directly. Precompute a library of short sub-programs with known effects (the commutators). Search over edits to an existing program rather than programs from scratch, and allow edits in the middle, not just at the end (insertion). Find invariants and lower bounds that say when to stop (parity, ⌊L/2⌋, MILP bounds), and solve small instances exactly. The same idea also ran through [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions) and [NeuroGolf 2026](/blog/machine-learning/learn-from-kaggle/kaggle-neurogolf-2026-solutions): when the score is program length, the winners treat their own best program as the thing to optimise.

## References

Ranks, scores and team names come from the Kaggle leaderboard API; per-type totals are recomputed from published submission files.

**Competition**

- [Santa 2023 overview](https://www.kaggle.com/competitions/santa-2023)
- [Leaderboard](https://www.kaggle.com/competitions/santa-2023/leaderboard)
- [Recap of Competition](https://www.kaggle.com/competitions/santa-2023/discussion/472925)
- [Host thanks thread](https://www.kaggle.com/competitions/santa-2023/discussion/472391)
- [Best achievable score, final update](https://www.kaggle.com/competitions/santa-2023/discussion/466500)
- [Best achievable score, earlier update](https://www.kaggle.com/competitions/santa-2023/discussion/465009)
- [Congratulations Rafbill](https://www.kaggle.com/competitions/santa-2023/discussion/466710)
- [Optimal wreath_6/6 and wreath_7/7](https://www.kaggle.com/competitions/santa-2023/discussion/463683)
- [Post-competition best of best](https://www.kaggle.com/competitions/santa-2023/discussion/472596)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | KMCoders | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/472405) | [repo](https://github.com/wata-orz/santa2023_permutation_puzzle) | |
| 2nd | PreferredSantaClaus | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/476997) · [scores](https://www.kaggle.com/competitions/santa-2023/discussion/472402) | [repo](https://github.com/hogloid/kaggle_pfsanta_public) | |
| 3rd | nagiss+Newtonians | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/476792) | [repo](https://github.com/Lgeu/santa23) | |
| 4th | Rafbill | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/472386) | [repo](https://github.com/Rafbillpc/kaggle2023) | |
| 11th | Nawid Sayed | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/472574) | | |
| 12th | Garden Tellers | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/473094) | [submission](https://gist.github.com/sash2104/fc2628f2ce6770e92c827e799a9726d1) | |
| 14th | birdwatcherSantaMaster | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/472437) | [repo](https://github.com/k-harada/santa2023) | |
| 15th | Fu Ryo | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/473230) | [dataset](https://www.kaggle.com/datasets/fujiwararyo/santa2023-15th-place-submission) | |
| 16th | Always Day Zero | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/472489) | | |
| 21st | Horea | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/472924) | | |
| 25th | BTEKA | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/472530) | | |
| 37th | Bill | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/472816) | | |
| 43rd | WOOSUNG YOON | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/472430) | | |
| 65th | Transformer Is All You Need | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/472606) | | |
| 66th | Oleksiy Kononenko | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/472420) | | |
| 85th | Group of Order 5 | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/472703) · [tricks](https://www.kaggle.com/competitions/santa-2023/discussion/472751) · [random walks](https://www.kaggle.com/competitions/santa-2023/discussion/472594) | | |
| 107th | Taaniel Uleksin | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/472513) | | |
| 116th | Rob Pratt | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/473263) · [bounds](https://www.kaggle.com/competitions/santa-2023/discussion/473711) | | |
| 132nd | co-Santa | [discussion](https://www.kaggle.com/competitions/santa-2023/discussion/472483) | | |

**Code and earlier work**

- [KMCoders solve_cube.rs, parity system](https://github.com/wata-orz/santa2023_permutation_puzzle/blob/7aed8e61aa30dc1b69565e3111a4b636fb25c8fe/solution/src/bin/solve_cube.rs#L1019-L1052)
- [KMCoders solve_cube.rs, annealing](https://github.com/wata-orz/santa2023_permutation_puzzle/blob/7aed8e61aa30dc1b69565e3111a4b636fb25c8fe/solution/src/bin/solve_cube.rs#L997-L1158)
- [KMCoders solve_cube.rs, 3-rot insertion](https://github.com/wata-orz/santa2023_permutation_puzzle/blob/7aed8e61aa30dc1b69565e3111a4b636fb25c8fe/solution/src/bin/solve_cube.rs#L314-L364)
- [KMCoders solve_cube.rs, cycle bound](https://github.com/wata-orz/santa2023_permutation_puzzle/blob/7aed8e61aa30dc1b69565e3111a4b636fb25c8fe/solution/src/bin/solve_cube.rs#L1161-L1236)
- [KMCoders solve_wreath.rs](https://github.com/wata-orz/santa2023_permutation_puzzle/blob/7aed8e61aa30dc1b69565e3111a4b636fb25c8fe/solution/src/bin/solve_wreath.rs#L63-L130)
- [PreferredSantaClaus perm.rs](https://github.com/hogloid/kaggle_pfsanta_public/blob/bb19e420d0b5dbfca386db612444014c2a6a3b84/cube-globe/src/perm.rs#L212-L223)
- [PreferredSantaClaus insertion loop](https://github.com/hogloid/kaggle_pfsanta_public/blob/bb19e420d0b5dbfca386db612444014c2a6a3b84/cube-globe/src/solver.rs#L548-L640)
- [PreferredSantaClaus combo search](https://github.com/hogloid/kaggle_pfsanta_public/blob/bb19e420d0b5dbfca386db612444014c2a6a3b84/cube-globe/src/solver.rs#L1105-L1200)
- [PreferredSantaClaus parity fix](https://github.com/hogloid/kaggle_pfsanta_public/blob/bb19e420d0b5dbfca386db612444014c2a6a3b84/cube-globe/src/solver.rs#L1626-L1700)
- [PreferredSantaClaus wreath.cpp](https://github.com/hogloid/kaggle_pfsanta_public/blob/bb19e420d0b5dbfca386db612444014c2a6a3b84/wreath-wildcard8/wreath.cpp#L289-L420)
- [nagiss face_cube.cpp](https://github.com/Lgeu/santa23/blob/7c7f3f0262c5d2df1773eff09a387464d66324eb/cpp/face_cube.cpp#L1535-L1563)
- [nagiss edge_cube.cpp](https://github.com/Lgeu/santa23/blob/7c7f3f0262c5d2df1773eff09a387464d66324eb/cpp/edge_cube.cpp#L1314-L1343)
- [Rafbill rubik_cycles.cpp](https://github.com/Rafbillpc/kaggle2023/blob/dbfeb746520d2d2b6223ef29a6c167155483cd9a/src/rubik_cycles.cpp#L272-L298)
- [Rafbill globe_solve.hpp](https://github.com/Rafbillpc/kaggle2023/blob/dbfeb746520d2d2b6223ef29a6c167155483cd9a/src/globe_solve.hpp#L178-L202)
- [Rafbill wreath_solve.hpp](https://github.com/Rafbillpc/kaggle2023/blob/dbfeb746520d2d2b6223ef29a6c167155483cd9a/src/wreath_solve.hpp#L212-L232)
- [birdwatcherSantaMaster swap_1xn.py](https://github.com/k-harada/santa2023/blob/9e130f0a6bdf31dce79af99c1637efc44fb1b4a9/globe/solvers/swap_1xn.py#L12-L41)
- [Borys Minaiev solver](https://github.com/bminaiev/kaggle-santa-2023-rubiks-cube-sovler)
- [itswin solution repository](https://github.com/itswin/santa-2023)
- [dwalton76 NxNxN solver](https://github.com/dwalton76/rubiks-cube-NxNxN-solver)
- [Chen Shuang TPR-4x4x4-Solver](https://github.com/cs0x7f/TPR-4x4x4-Solver)
- [Elias Frantar rob-twophase](https://github.com/efrantar/rob-twophase)
- [Kociemba solver downloads](http://kociemba.org/download.htm)
- [cflmath optimal 3x3x3 solver](https://www.cflmath.com/Rubik/optimal_solver.html)
- [LKH-3 travelling salesman solver](http://akira.ruc.dk/~keld/research/LKH-3/)
- [Group theory optimiser notebook](https://www.kaggle.com/code/shitovvladimir/optimize-any-solution-with-group-theory-approach)
- [Humble hill-climber](https://www.kaggle.com/code/glazed/humble-hillclimber)
- [Compare your submission to the best](https://www.kaggle.com/code/solverworld/compare-your-submission-to-the-best)
- [Transformer notebook for puzzle 256](https://www.kaggle.com/code/wuliaokaola/s2023-dev-cube6-2-0127)
- [Placed submissions dataset](https://www.kaggle.com/datasets/jbomitchell/santa-polyhedra)

**Papers**

- [A Machine Learning Approach That Beats Large Rubik's Cubes (Chervov et al., 2025)](https://arxiv.org/abs/2502.13266)
- [CayleyPy RL (2025)](https://arxiv.org/abs/2502.18663)
- [CayleyPy Growth (2025)](https://arxiv.org/abs/2509.19162)
- [God's Number is 20 (cube20.org)](https://www.cube20.org/)
- [Factorization in permutation groups (Minkwitz)](https://core.ac.uk/download/pdf/82526418.pdf)
- [God's Algorithm by integer programming](https://www.m-hikari.com/imf-password2009/45-48-2009/aksopIMF45-48-2009-2.pdf)
- Donald E. Knuth, *The Art of Computer Programming, Volume 2*, section 4.6.3 (addition chains)

**Related posts on this blog**

- [Santa 2024](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions)
- [Santa 2021](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2021-merry-movie-montage-solutions)
- [Santa 2025](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2025-christmas-tree-packing-solutions)
- [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions)
- [NeuroGolf 2026](/blog/machine-learning/learn-from-kaggle/kaggle-neurogolf-2026-solutions)
