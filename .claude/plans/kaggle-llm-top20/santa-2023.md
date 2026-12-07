# Santa 2023 - The Polytope Permutation Puzzle: writeup enumeration

- Slug: `santa-2023` (competition id 65704, forum id 4201369). Dates 2023-12-19 to 2024-01-31. 1,054 teams, 1,203 competitors, 12,069 submissions, USD 50,000 over 4 prizes, leaderboardPercentage 100 (public = private).
- 398 puzzles over 26 puzzle types (cube 2..33, wreath 6..100, globe 1/8..8/25). Sample submission = 1,220,590 moves (cube 764,655 / wreath 99,442 / globe 356,493).
- Pulled 2026-12-07: `LeaderboardService/GetLeaderboard` (private ranks; team `solutionWriteUpUrl`/`writeUpForumTopicId`) + all 161 forum topics (`GetTopicListByForumId` sortBy TOP, paged) + `GetForumTopicById` (includeComments true for non-writeup topics). Per-type totals for 1st/4th recomputed from their published submission.csv.
- **Writeups: 19 post-competition writeups found (16 team solution writeups + 3 MILP/ILP approach posts), all covered.** Companion posts: 472402 (2nd scores), 472751 + 472594 (85th team members), 476977, 473711, 472596.

| Rank | Team | Score | Writeup | Approach (one line) |
|---|---|---|---|---|
| 1 | KMCoders (wataorz, kitamasa) | 53770 | 472405 + github wata-orz/santa2023_permutation_puzzle (Rust) | 3-rots per cluster, mod-2 parity system, SA then greedy then 3-rot insertion at any time; cycle bound sum floor(L/2) |
| 2 | PreferredSantaClaus (flowlight, hogloid, qhapaq49, charmq, semiexp) | 57222 | 476997 (+472402 scores) + github hogloid/kaggle_pfsanta_public | "combos" up to length 8, insertion via conjugate q f q^-1, 24/48-piece subproblems, wreath 100 constructive 681 |
| 3 | nagiss+Newtonians (kibuna, nagiss, cnumber) | 62848 | 476792 + github Lgeu/santa23 (C++) | beam search over DFS-precomputed few-piece sequences, 180 threads, >200 GB, globe 2-row units merged by LCS-like DP |
| 4 | Rafbill | 64423 | 472386 (repo + scores only) github Rafbillpc/kaggle2023 (C++) | code only: kociemba phase1/2, optimal_333, 444/555 phase solvers, rubik_cycles; no prose |
| 5 | Deer Labor Standards Ombudsman | 75858 | no writeup | - |
| 6 | Nick Pog | 79845 | no writeup | - |
| 7 | Andrei Asanau | 81331 | no writeup | - |
| 8 | [wleite] | 81550 | no writeup | - |
| 9 | PoC | 87826 | no writeup | - |
| 10 | Yurii Dzeryn | 88193 | no writeup | - |
| 11 | Nawid Sayed | 91974 | 472574 | greedy over commutators, shared-A grouping, 4048 3-cycles/orbit, 257 orbits, Python/numpy laptop 8 h |
| 12 | Garden Tellers (sash2104, catshand) | 95484 | 473094 | parity from odd-count sample moves, beam search with parity-preserving commutators |
| 13 | hiyodori411 | 99743 | no writeup | - |
| 14 | birdwatcherSantaMaster w/ (cashfeg, sfujiwara, tomokiyoshida) | 107693 | 472437 + github k-harada/santa2023 | repeated 5x5x5 solver on subcubes + greedy 3-rots |
| 15 | Fu Ryo | 109195 | 473230 | cluster-by-cluster bidirectional brute force + beam search |
| 16 | Always Day Zero (andrewrrose, jakkkc, davegreer) | 112907 | 472489 | BBFS optimal small, AIBBFS globes, pair-swap DB, knapsack wildcards, LKH-3 ATSP orbit ordering |
| 17-20 | 下次一定 / prvi / Borys Minaiev / One Musketeer | 126537..134963 | no writeup | - |
| 21 | Horea | 137029 | 472924 | max non-contiguous sub-matrix sum: additive move families |
| 25 | BTEKA | 162051 | 472530 | DWalton+RCube, 24-square beam search, modified Minkwitz for globes (C++) |
| 37 | Bill (lucienderubempre) | 388443 | 472816 | random prefixes + public solver, random A A^-1 injection |
| 43 | WOOSUNG YOON | 428960 | 472430 | hand-solving algorithm hardcoded + BFS per step; globe clustering |
| 65 | Transformer Is All You Need | 577577 | 472606 | transformer predicting next move |
| 66 | Oleksiy Kononenko | 578936 | 472420 | RCube for 19/33 cubes |
| 85 | Group of Order 5 | 683920 | 472703 (+472751, 472594) | ensemble, A* with wildcard schedule, ML-drifted random walks, group-theory optimizer |
| 107 | Taaniel Uleksin | 708914 | 472513 | MILP models |
| 116 | Rob Pratt | 713065 | 473263 (+473711) | three MILP formulations + lower bounds |
| 132 | co-Santa (snopoff) | 760310 | 472483 | puzzles as ILP via SCIP |
