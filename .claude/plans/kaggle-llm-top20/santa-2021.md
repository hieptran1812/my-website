# Santa 2021 - The Merry Movie Montage: full writeup enumeration

- Slug: `santa-2021` (competition id 31644, forum id 1664767). Post: `content/blog/machine-learning/learn-from-kaggle/kaggle-santa-2021-merry-movie-montage-solutions.md`.
- Facts from `GetCompetition` (pulled 2026-12-07): 867 teams, 1,003 competitors, 6,849 submissions, start 2021-11-16, deadline 2022-01-12 23:59 UTC (Timeline page says final submission 2022-01-11), 100% public LB, USD 25,000 (4 x 5,000 places + 5,000 Rudolph prize for longest time at #1), max team 5.
- Leaderboard from `LeaderboardService/GetLeaderboard`: **32 teams tied at 2428** (ranks 1 to 32), 6 at 2429, 23 at 2430; 126 teams at or below 2440. Gold = ranks 1 to 11. Ties ordered by time of the scoring submission. `last` below = API `lastSubmissionDate` (not the 2428 time).
- Enumeration method: writeups tab (team `solutionWriteUpUrl`, 15 teams) + all 117 forum topics (`GetTopicListByForumId` sortBy TOP, 6 pages) filtered by title and read. 2 more teams posted a method writeup only in the forum (Sirish Somanchi, Robert King). Companion posts by already-counted teams: 300507 + 300522 + 300832 (CPMP), 300506 + 300618 (Three Salesmen), 300874 (Traveling Elves).
- **17 team writeups found, all covered in the post.**

## Top-20 table

| Rank | Team | Members | Score | Last sub / #subs | Writeup | Approach |
|---|---|---|---|---|---|---|
| 1 | Tim Riggins | timriggins | 2428 | 2021-11-27 12:48 / 4 | https://www.kaggle.com/competitions/santa-2021/writeups/tim-riggins-my-solution (topic 301590) | greedy constructive cycles, wildcard pair idea, hand-rebuilt to 2428 |
| 2 | Space Coders | vdebout, skril31 | 2428 | 2022-01-11 09:48 / 15 | https://www.kaggle.com/competitions/santa-2021/writeups/space-coders-generating-a-2428-solution-in-100-lin (300517; notebook) | analytical patterns per 5-symbol seed, 100-line C++, X''' twin wildcard pairs ABCDE/ABCED |
| 3 | nagiss & kibuna & zaburo & eijirou | zaburo, kibuna, nagiss, hiroakikitahara | 2428 | 2021-11-27 15:33 / 21 | https://www.kaggle.com/competitions/santa-2021/writeups/nagiss-kibuna-zaburo-eijirou-3rd-place-solution (300509) | 2-cycle assignment + LKH/Concorde ATSP (2480), 2-cycle splitting (2440), S/A/B/C blocks, 61-char unit, wildcard as 3 letters (-6) |
| 4 | Santa Master | cashfeg | 2428 | 2021-11-27 17:41 / 4 | https://www.kaggle.com/competitions/santa-2021/writeups/santa-master-4th-place-solution-by-hand (300543) | by hand: 45-char 2-cycle pieces, 2640 -> 2440, wildcards 2430 -> 2429 -> 2428 |
| 5 | Kumar Shubham | ks2019 | 2428 | 2021-12-06 12:07 / 16 | https://www.kaggle.com/competitions/santa-2021/writeups/kumar-shubham-santa-5th-place-solution-2428-insigh (300572) | M/R/N counting bound 2400, 47/54/61-char base perms, wildcard pairs save 6, optimality argument |
| 6 | colun + Shun_PI + riantkb | coluna, shunrcn, riantkb | 2428 | 2021-11-28 / 24 | no writeup | - |
| 7 | daiwakun | daiwakun | 2428 | 2021-11-29 / 8 | no writeup | - |
| 8 | c-number | cnumber | 2428 | 2021-12-01 / 7 | no writeup | - |
| 9 | [Deleted] | deleted | 2428 | 2021-12-18 / 26 | no writeup | - |
| 10 | kuch_bhi | prateekagnihotri, shubham068 | 2428 | 2021-12-04 / 7 | no writeup | - |
| 11 | Lysiuk Andrei | andrei6184 | 2428 | 2021-12-04 / 4 | no writeup | - |
| 12 | avijka | avijka | 2428 | 2021-12-05 / 4 | no writeup | - |
| 13 | Jun Koda | junkoda | 2428 | 2021-12-08 / 5 | no writeup | - |
| 14 | TeamBeginner | kitadakiyoto, pachidragon | 2428 | 2021-12-18 / 3 | no writeup | - |
| 15 | JohnM | jpmiller | 2428 | 2021-12-19 / 15 | https://www.kaggle.com/competitions/santa-2021/writeups/johnm-2428-by-the-numbers-no-vrp-no-tsp-no-mip (300519) | LKH3 to 2440, then trajectories of the classic superperm (47 chars x 40 + 80 x 7) |
| 16 | Lower Bound | seshurajup, lihuajing, liao12345, w3579628328 | 2428 | 2021-12-25 / 37 | no writeup (in-competition teaser 297009; notebook "mathematic laws about super permutation") | - |
| 17 | Insufficient Gold | achikin, qiaoshiji, mahluo, daishu, chlxyd | 2428 | 2021-12-25 / 17 | no writeup | - |
| 18 | k.n. | katsuomi | 2428 | 2021-12-25 / 20 | no writeup | - |
| 19 | Gabriel | gabrielbjg | 2428 | 2021-12-25 / 7 | no writeup | - |
| 20 | prvi | prokaj | 2428 | 2021-12-25 / 2 | no writeup | - |

## Writeups below rank 20

| Rank | Team | Score | Writeup | Approach |
|---|---|---|---|---|
| 21 | Daniel, John, xuxu_sky & Rob | 2428 | writeups/daniel-john-xuxu-sky-rob-21st-place-reflections-on (300901) | public-notebook ladder: TSP baseline, MinMax CTSP, 5913 split, DP wildcards; team: Gurobi ATSP for wildcards |
| 27 | Bogdan Ghenea | 2428 | writeups/bogdan-ghenea-towards-a-2428-pencil-free-lower-bou (300589) | Concorde lower bound 2425.21 for unrestricted wildcards; S5 subgroup symmetry construction |
| 30 | MILP is all you need (CPMP) | 2428 | writeups/milp-is-all-you-need-a-milp-journey-part-2-2440-so (300516) + 300507 + 300522 + 300832 | MILP relaxation LB 7317.6/3 -> 2440; MTZ + colouring MILP -> 2440; wildcard-arc MILP -> 2428; github jfpuget/kaggle_santa_21 |
| 35 | Sirish Somanchi | 2429 | forum 298804 (posted 2022-01-04) | M / M-adjacent / NM groups: 840 + 1600 = 2440; colored LKH; removes Ms for wildcards |
| 42 | Traveling Elves | 2430 | writeups/traveling-elves-lkh-and-wildcards-gets-to-2430 (300547) + 300874 | wildcard pattern as a TSP node with wdistance, LKH |
| 43 | Chris Deotte [RAPIDS.AI] | 2430 | writeups/chris-deotte-rapids-ai-2430-solution-using-my-2500 (300671) | 2500 notebook in a loop: swap 1-cycles, balance, random wildcards, then MinMax CTSP |
| 44 | Massimiliano Viola | 2430 | writeups/massimiliano-viola-get-to-2430-with-the-power-of-r (300566) | randomized: set two 1a2bcde->12bcdea edges to -1, re-run LKH, 2442 strings that gain 6 per wildcard |
| 50 | The Three Salesmen | 2430 | writeups/the-three-salesmen-50th-place-silver-summary-of-ou (300648) + 300618 + 300506 | LKH3 CTSP patched for asymmetric + MINMAX, tour augmentation 2443 -> 2440, wildcard heuristic |
| 56 | Egern (helsgaun, bicotsp) | 2430 | no solution writeup; Cook's in-competition LB post 294139 | Concorde LP 7320 -> 2440 bound |
| 60 | Taaniel Uleksin | 2430 | writeups/taaniel-uleksin-my-journey-constrained-tsp-to-get- (300591) | MinMax CTSP to 2440, LKH-3 ACVRP with 2-wildcard capacity |
| 67 | 24*7 Xmas cheer!! | 2432 | writeups/24-7-xmas-cheer-saving-10-places-using-wildcards-b (300527) | wildcards by hand on 4-symbol matching patterns, 2442 -> 2432 |
| 126 | Robert King | 2440 | forum 300508 | DFS chunks (24 x 195 perms) + greedy heapq, Rust, 0.1 ms |
