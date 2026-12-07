---
title: "Kaggle Santa 2021: 32 teams at 2428, superpermutations split three ways, and six wildcards worth six characters each"
date: "2026-12-07"
publishDate: "2026-12-07"
description: "A deep-dive into every published writeup from Santa 2021, the Merry Movie Montage: how 867 teams split all 5,040 orderings of seven movies across three strings, why the no-wildcard optimum is exactly 2440, how a wildcard can save six characters instead of five, and why 32 teams tied at 2428 within six weeks."
tags: ["kaggle", "learn-from-kaggle", "competition", "combinatorial-optimization", "superpermutation", "traveling-salesman", "lkh", "milp", "lower-bounds", "santa"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 29
---

> **TL;DR.** Santa 2021 (November 16, 2021 to January 12, 2022, 867 teams, USD 25,000) asked for three strings that together contain all 5,040 orderings of seven Christmas movies, with every ordering that starts 🎅🤶 present in all three strings and two wildcards allowed per string. The score was the length of the longest string. Most teams began with travelling-salesman solvers; the teams that finished first found that the optimum has a rigid algebraic shape. A Concorde relaxation and a MILP relaxation both proved that no schedule without wildcards beats **2440**, several teams built 2440 by hand from repeated 47-character blocks, and the last twelve characters came from one trick: pair two blocks whose last two symbols are swapped, put a wildcard at the end of each, and every wildcard saves **six** characters instead of five. **32 teams tied at 2428**, the first on November 27, ordered by the clock. I found **17 team writeups, all covered here**. The lesson for any shortest-string puzzle: prove the lower bound early, because the bound tells you what the optimal structure must look like.

![Puzzle card: three strings, a 7-symbol window, mandatory 12xxxxx, wildcards](/imgs/blogs/kaggle-santa-2021-merry-movie-montage-solutions-1.webp)

This post belongs to the Learn from Kaggle series, next to [Santa 2024](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions), where a frozen LLM was the cost function. Santa 2021 has no model at all. It is pure combinatorics, and the closest ancestor of Santa 2026, which asks for the shortest programs that compute numbers. Sibling posts cover [Santa 2023](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2023-polytope-permutation-puzzle-solutions) (twisty puzzles) and [Santa 2025](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2025-christmas-tree-packing-solutions) (tree packing).

## The task in 60 seconds

The story: the elves are launching a streaming channel and want to watch seven movies (🎅, 🤶, 🦌, 🧝, 🎄, 🎁, 🎀) in every possible order. Three viewing teams split the work. A schedule is a string of movie symbols; a "combination" is seen when its seven symbols appear consecutively somewhere in the string. Three rules, straight from the evaluation page:

1. Every one of the ${7! = 5040}$ permutations must be a substring of at least one of the three strings.
2. Every permutation that begins with 🎅🤶 (there are ${5! = 120}$ of them, the "mandatory" ones) must appear in **all three** strings.
3. Each string may contain up to two 🌟 wildcards. A wildcard matches any symbol, but a seven-symbol window with more than one wildcard does not count.

The score is the length of the longest of the three strings. Lower is better. There was no data to learn from. Submissions were three lines of emoji in a CSV, scored instantly on a 100% public leaderboard, so the board was final the moment the competition closed.

Prizes were four equal places of USD 5,000 plus a USD 5,000 "Rudolph Prize" for the team that held first place for the longest stretch of the competition.

Throughout this post I write the symbols as digits: 1 = 🎅, 2 = 🤶, 3 to 7 the rest. So the mandatory permutations are exactly the strings `12xxxxx`, and a wildcard is `*`.

## The one idea everyone needed: overlap cost

Glue two permutations together with the largest possible overlap and count how many new characters the second one costs. `1234567` followed by `2345671` costs one character (you append `1`). Followed by `3456721` it costs two. Followed by `4567312` it costs three. This "distance" is the number of characters you append, and it is not symmetric. A string covering a list of permutations in order has length $7 + \sum$ of the distances along the way, which is exactly a travelling-salesman path cost on a 5,040-node asymmetric graph.

![Overlap cost: 1234567 to 2345671 costs 1, to 3456721 costs 2, to 4567312 costs 3](/imgs/blogs/kaggle-santa-2021-merry-movie-montage-solutions-2.webp)

The cheap moves have a shape. A cost-1 move rotates: `1234567 -> 2345671 -> 3456712 -> ...` and after seven steps you are back where you started, so a "1-cycle" holds seven permutations. To leave a 1-cycle you need at least a cost-2 move, which also rotates the first two symbols' roles. Six broken 1-cycles chained by cost-2 moves form a **2-cycle** of 42 permutations, a concept the forum borrowed from Greg Egan's superpermutation pages. Here is the overlap function and the block that turned out to matter most, run with `python3 -I`:

```python
from itertools import permutations

def cost(a, b):
    """Characters appended to a so that b appears right after it."""
    n = len(a)
    for k in range(n + 1):
        if a[k:] == b[:n - k]:
            return k

def windows(s, n=7):
    """Permutations covered by s; one wildcard '*' per window is allowed."""
    out = set()
    for i in range(len(s) - n + 1):
        w = s[i:i + n]
        if w.count('*') == 0 and len(set(w)) == n:
            out.add(w)
        elif w.count('*') == 1 and len(set(w)) == n:
            missing = (set('1234567') - set(w)).pop()
            out.add(w.replace('*', missing))
    return out

print("cost(1234567, 2345671) =", cost("1234567", "2345671"))
print("cost(1234567, 3456721) =", cost("1234567", "3456721"))
print("cost(1234567, 4567312) =", cost("1234567", "4567312"))

block_A = "12345672134567231456723415672345167234561723456"   # truncated 2-cycle of 1234567
block_B = "12345762134576231457623415762345176234571623457"   # its twin: last two symbols swapped
print("block:", len(block_A), "chars,", len(windows(block_A)), "permutations")

# Without wildcards each string also needs the twin's mandatory as a 7-char block.
A_old, B_old = block_A + "1234576", block_B + "1234567"
A_new = "12345672134567231456723415672345167234561*234576"
B_new = "12345762134576231457623415762345176234571*234567"
for name, old, new in [("A", A_old, A_new), ("B", B_old, B_new)]:
    print(name, len(old), "->", len(new), "chars; mandatories:",
          sorted(p for p in windows(new) if p.startswith("12")))
need = windows(block_A) | windows(block_B)
print("pair still covers both blocks:", need <= windows(A_new) | windows(B_new))
```

```console
cost(1234567, 2345671) = 1
cost(1234567, 3456721) = 2
cost(1234567, 4567312) = 3
block: 47 chars, 36 permutations
A 54 -> 48 chars; mandatories: ['1234567', '1234576']
B 54 -> 48 chars; mandatories: ['1234567', '1234576']
pair still covers both blocks: True
```

The second half of the toy builds the trick that decided the competition; I come back to it in the 5th-place section. That 47-character block is a 2-cycle with the mandatory's own rotations stripped out. It covers 36 permutations in 47 characters, and almost every top writeup rediscovers it under a different name: CPMP calls it a truncated 2-cycle, Kumar Shubham a base permutation, JohnM a reworked trajectory, Santa Master writes it out by hand.

## Why it is hard: three bounds and a gap

A single string containing all 5,040 permutations is a **superpermutation**. Its minimum length for seven symbols is still unknown. The best proven lower bound is $n! + (n-1)! + (n-2)! + n - 3 = 5884$ (OEIS A180632), the shortest known one has 5,906 characters (Egan's page), and the classic recursive construction has $\sum_{k=1}^{7} k! = 5913$. Santa 2021 changes the problem in two ways that matter. First, three strings instead of one, and only the longest counts, so you must balance. Second, the 120 mandatory permutations appear three times each: $5040 + 2 \times 120 = 5280$ permutation visits in total, 240 of them duplicates you would never choose.

Every `12xxxxx` must be visited three times, once per string, and a mandatory sitting alone costs seven characters, the most expensive move on the board.

Three lower bounds frame the competition:

- **2400, by counting** (Kumar Shubham). Inside 2-cycles the best rate is 7 characters per 6 permutations. The 4,320 permutations that neither start with nor contain `12` cost at least $4320 \times 7/6 = 5040$; the 600 relatives are forced three times, $3 \times 600 = 1800$; the 360 mandatory visits cost at least one each, 360. Total 7200, so the longest of three strings is at least ${7200 / 3 = 2400}$. A valid bound, but loose.
- **2440, by linear programming** (CPMP, and independently William Cook and Keld Helsgaun). Relax the problem to "visit every permutation enough times with flow conservation and cycle cuts", solve, and divide by three. CPMP's MILP relaxation gave 7317.6, so $L \ge 7317.6 / 3 = 2439.2$, hence $L \ge 2440$. Cook and Helsgaun's Concorde LP gave exactly 7320, so ${7320 / 3 = 2440}$. Both bounds apply only **without** wildcards.
- **About 2426 with unrestricted wildcards** (Bogdan Ghenea, still running at the close). His Concorde model of a relaxation with free wildcards stood at 2425.21 after eight hours on 26 cores. Nobody proved 2428 optimal during the competition.

![Lower bounds and solutions on one number line, 2400 to 2480](/imgs/blogs/kaggle-santa-2021-merry-movie-montage-solutions-3.webp)

A good solver on a sensible split lands around 2480; a structured split lets LKH reach 2440 in hours or days. From 2440 to 2428 you need twelve characters from two wildcards per string, and the obvious wildcard placement saves five, not six. Five times two is ten, which is why 23 teams finished at 2430.

## The scorecard

The leaderboard: 32 teams at 2428, then 6 at 2429, then 23 at 2430. 126 teams finished at 2440 or better. Gold went to the first 11 ranks, all at 2428, so gold was decided purely by how early you got there. Ties are ordered by the time of the scoring submission; the last-submission time the API shows for first place, November 27, 2021 at 12:48 UTC, is the earliest 2428 on the board.

| Rank | Team | Score | Key idea | Writeup |
|---|---|---|---|---|
| 1 | Tim Riggins | 2428 | Greedy constructive cycles, wildcard pairs, rebuilt by hand | [writeup](https://www.kaggle.com/competitions/santa-2021/writeups/tim-riggins-my-solution) |
| 2 | Space Coders | 2428 | Analytic patterns per 5-symbol seed, 100 lines of C++ | [writeup](https://www.kaggle.com/competitions/santa-2021/writeups/space-coders-generating-a-2428-solution-in-100-lin) |
| 3 | nagiss & kibuna & zaburo & eijirou | 2428 | 2-cycle assignment, LKH/Concorde, wildcard as three letters | [writeup](https://www.kaggle.com/competitions/santa-2021/writeups/nagiss-kibuna-zaburo-eijirou-3rd-place-solution) |
| 4 | Santa Master | 2428 | Entirely by hand: 2640 to 2440, then 2430, 2429, 2428 | [writeup](https://www.kaggle.com/competitions/santa-2021/writeups/santa-master-4th-place-solution-by-hand) |
| 5 | Kumar Shubham | 2428 | Counting bound, 47/54/61-character base blocks, optimality argument | [writeup](https://www.kaggle.com/competitions/santa-2021/writeups/kumar-shubham-santa-5th-place-solution-2428-insigh) |
| 6 to 14 | colun + Shun_PI + riantkb; daiwakun; c-number; a deleted team; kuch_bhi; Lysiuk Andrei; avijka; Jun Koda; TeamBeginner | 2428 | | no writeup |
| 15 | JohnM | 2428 | LKH3 to 2440, then the trajectories of the classic superpermutation | [writeup](https://www.kaggle.com/competitions/santa-2021/writeups/johnm-2428-by-the-numbers-no-vrp-no-tsp-no-mip) |
| 16 to 20 | Lower Bound; Insufficient Gold; k.n.; Gabriel; prvi | 2428 | | no writeup |
| 21 | Daniel, John, xuxu_sky & Rob | 2428 | Public-notebook ladder, then a Gurobi ATSP for wildcards | [writeup](https://www.kaggle.com/competitions/santa-2021/writeups/daniel-john-xuxu-sky-rob-21st-place-reflections-on) |
| 27 | Bogdan Ghenea | 2428 | Concorde lower bound for free wildcards; S5 symmetry | [writeup](https://www.kaggle.com/competitions/santa-2021/writeups/bogdan-ghenea-towards-a-2428-pencil-free-lower-bou) |
| 30 | MILP is all you need (CPMP) | 2428 | Three MILP models: bound, 2440, wildcard arcs | [writeup](https://www.kaggle.com/competitions/santa-2021/writeups/milp-is-all-you-need-a-milp-journey-part-2-2440-so) |
| 35 | Sirish Somanchi | 2429 | 840 + 1600 decomposition, colored LKH | [forum post](https://www.kaggle.com/competitions/santa-2021/discussion/298804) |
| 42 | Traveling Elves | 2430 | Wildcard patterns as TSP nodes | [writeup](https://www.kaggle.com/competitions/santa-2021/writeups/traveling-elves-lkh-and-wildcards-gets-to-2430) |
| 43 | Chris Deotte | 2430 | Public 2500 LKH notebook in a randomized loop | [writeup](https://www.kaggle.com/competitions/santa-2021/writeups/chris-deotte-rapids-ai-2430-solution-using-my-2500) |
| 44 | Massimiliano Viola | 2430 | Negative-cost edges to force wildcard spots | [writeup](https://www.kaggle.com/competitions/santa-2021/writeups/massimiliano-viola-get-to-2430-with-the-power-of-r) |
| 50 | The Three Salesmen | 2430 | Patched LKH3 colored TSP, tour augmentation | [writeup](https://www.kaggle.com/competitions/santa-2021/writeups/the-three-salesmen-50th-place-silver-summary-of-ou) |
| 60 | Taaniel Uleksin | 2430 | LKH-3 ACVRP with a two-wildcard capacity | [writeup](https://www.kaggle.com/competitions/santa-2021/writeups/taaniel-uleksin-my-journey-constrained-tsp-to-get-) |
| 67 | 24*7 Xmas cheer!! | 2432 | Wildcards placed by hand | [writeup](https://www.kaggle.com/competitions/santa-2021/writeups/24-7-xmas-cheer-saving-10-places-using-wildcards-b) |
| 126 | Robert King | 2440 | DFS chunks and a greedy heap, in Rust | [forum post](https://www.kaggle.com/competitions/santa-2021/discussion/300508) |

**17 writeups found, all covered.** Fifteen are on the competition's writeups tab; two more (Sirish Somanchi and Robert King) are method posts in the forum. Five further posts are companions by teams already counted (CPMP's parts 1 and 3 and his code post, two extra posts by The Three Salesmen, and a TSP note from Traveling Elves). Team Egern (56th, 2430), Keld Helsgaun of LKH and William Cook of Concorde, posted the 2440 bound but no solution writeup. The top-10 writeups by rank (1, 2, 3, 4, 5, 15, 21, 27, 30, 35) each get a full section below.

## 1st: Tim Riggins, the first to 2428

Tim Riggins's writeup is the shortest of the winners. He did not use an optimization library ("I do not know how to use libraries for optimization"), so he looked for a constructive answer. Seeing scores at 2440 and below on the board told him the transitions between consecutive permutations had to be nearly free, so he built a solution greedily from a seed sequence and found the cycle structure that the forum later described in detail. When his generator produced 2440, Space Coders already led at 2429.

His key step was a hypothesis about the target, not an algorithm: each wildcard should be worth six characters, so the answer should be $2440 - 6 \times 2 = 2428$ per string. He found a wildcard placement equivalent to the one the 3rd-place team later documented, but his code was, in his words, "terrible", so he rebuilt the three strings by hand for a whole day to reach 2428.

![Race timeline from the 2429 thread to 32 teams at 2428](/imgs/blogs/kaggle-santa-2021-merry-movie-montage-solutions-4.webp)

Why it worked: once you know the no-wildcard optimum is 2440 and suspect a wildcard saves six, the rest is a placement puzzle small enough to do by hand. What it bought: first place with **four submissions**, all of them made by November 27, when the API records his last submission. The forum noticed about an hour later: a thread titled "New high: 2428" congratulated him that afternoon.

## 2nd: Space Coders, a 2428 solution in 100 lines

Space Coders (vdebout, skril31) published their whole method as a notebook that generates a 2428 solution in about 100 lines of C++. I compiled their code and checked the output with my own scorer: three lines of exactly 2428 characters, two wildcards each, all 5,040 permutations covered and every mandatory present in every line.

Fix the two special symbols as 0 and 1 (🎅🤶) and pick a "seed", an ordering ABCDE of the other five symbols. There are 120 seeds, grouped into 24 rotation cycles of five. For each seed there is one mandatory permutation, `01ABCDE`, and 41 others that place 0 and 1 somewhere among ABCDE. Six of those 41 are "merge permutations" (such as `1ABCDE0` or `A01BCDE`) that come for free when mandatory permutations are concatenated. The other 35 "regular permutations" must be chained efficiently after the mandatory. Their assumption: if one seed's 35 regular permutations chain cheaply, symmetry does the rest.

The program loops over all 120 seeds with `next_permutation`. For each seed it builds three chunks, one per line, out of patterns like `01ABCDE10ABCDE1A0BCDE1AB0CDE1ABC0DE1ABCD0E1ABCD` (the same 47-character block, in their alphabet), plus bare `01xxxxx` mandatories for the rotated seeds. The chunk for line $i$ goes to line $(i + N) \bmod 3$, where $N$ counts seeds, so the three lines stay balanced. That alone prints 2440, 2440, 2440.

![Space Coders: 120 seeds dealt round-robin to three lines](/imgs/blogs/kaggle-santa-2021-merry-movie-montage-solutions-5.webp)

Their first wildcard variants, X' and X'', reached 2430 and 2429. The final pattern, X''', ends `...1ABCD0*1ABCED`: the wildcard sits before the last six symbols, and the last two symbols are swapped. Alone it would lose a permutation, but paired with X'''(ABCED), the twin seed with the last two symbols swapped, the lost permutation reappears in the twin. In their words, "we did not dig enough another way of combining twin patterns (ABCDE/ABCED)". Apply X''' to the first six seeds, which conveniently come in compatible pairs in `next_permutation` order, and each line gets two wildcards worth six each.

What it bought: 2428 from a closed-form program. And a confession worth remembering: after Tim Riggins posted 2428, "in about 15 minutes after realizing that 2428 could be attained" they found the trick, having previously "convinced ourselves that it was impossible". Knowing a target exists changes how you search.

## 3rd: nagiss & kibuna & zaburo & eijirou, from solver to structure

The 3rd-place writeup is the best tutorial in the competition: it explains each step, dead ends included, and it is the only top-five team that went solver-first and then replaced the solver with structure.

**Step 1, a solver on a fixed assignment (2480).** If you fix which string each permutation goes to, each string is an asymmetric TSP with about $(7! + 2 \times 5!) / 3 = 1760$ nodes, which LKH and Concorde solve to optimality in practice. So the real problem is the assignment. They assigned whole 2-cycles: there are 120, each contains exactly one mandatory, so 40 per string, and each string then needs the 80 mandatories it is missing. Random 2-cycle assignments solved by LKH or Concorde plateaued at 2480.

**Step 2, split the 2-cycles (2440 without wildcards, 2430 with).** The 2480 solutions spent many 7-cost edges on mandatories that were missing from a string. The fix: give the six rotations of each mandatory (such as `2345671`, which can reach `1234567` by cost-1 moves) to the other two strings, three each. That reached 2440. Adding wildcards in the obvious way (replace the first 1 of a mandatory with the wildcard) reached 2430.

**Step 3, understand the optimum (2428).** They verified the 2440 lower bound with a TSP relaxation like Cook's, then dissected the 2440 solution. Each 2-cycle splits into four blocks: S (the mandatory), A (35 permutations), B (4) and C (2). Each string must hold all 120 S and 40 each of A, B and C. Every transition between blocks has a fixed minimum cost (S to A is 2, A to S is 7, B to C is 1, C to S is 1, and so on), the blocks cost 38 + 3 + 1 = 42 internally, and the cheapest repeating unit is A, S, C, S, B, S at ${42 + 7 + 5 + 1 + 1 + 3 + 2 = 61}$ characters. Forty units: $61 \times 40 = 2440$.

![A 2-cycle cut into blocks S, A, B, C and the 61-character unit](/imgs/blogs/kaggle-santa-2021-merry-movie-montage-solutions-6.webp)

The 2430 solutions replaced two S blocks with wildcard versions, cutting one A-to-S cost from 7 to 1 but losing the cheap cost-2 entry into A elsewhere, so each wildcard netted five. The insight for six: use one wildcard **as three different letters**. Put it at the end of an A block so that the windows through it read as 7, then 6, then 1, which drops the A-to-S cost from 7 to 1 without disturbing anything else. The catch is that the A block's last permutation now belongs to the destination S's 2-cycle, so it has to be recovered somewhere. The A blocks of `1|2xyzab` and `1|2xyzba` (twins, last two letters swapped) fix each other: assign them to different strings, swap their last permutations, and use the wildcard in the forms `2xyza182xyzba` and `2xyzb182xyzab` (8 is their wildcard symbol). Six per wildcard, 2428.

eijirou's solver-free route, which held first place early, used 56-character blocks ending in `12` (54 after overlap) with two mandatories each: $54 \times 40 + 7 \times 40 = 2440$ and, with wildcards, 2435. Their tools: Python, LKH, Concorde. They are frank that they did not prove 2428 optimal.

## 4th: Santa Master, every character by hand

Kei Harada (cashfeg) built the entire solution by hand, using a computer only "to simply enumerate". His starting observation: the 120 mandatories are not waste. `1273456 1237456 1234756 1234576 1234567` is five mandatories, and also part of the 2-cycle `7 2345612 7 3456123 ...`. So he looked for a 2-cycle piece that does not overlap the mandatories and found `345672 1 3456723 1 4567234 1 5672345 1 6723456 1 723456`, 45 characters.

![Santa Master's hand-built ladder from 2640 to 2428](/imgs/blogs/kaggle-santa-2021-merry-movie-montage-solutions-7.webp)

The arithmetic of the ladder, each step his:

- **2640.** Forty such pieces per string plus all 120 mandatories at seven each: $45 \times 40 + 7 \times 120 = 2640$.
- **2440.** Merge each piece with a mandatory it overlaps (`1234567` with `3456721...`), which turns each piece into a 47-character block and leaves 80 standalone mandatories: $47 \times 40 + 7 \times 80 = 2440$.
- **2430.** Write the wildcard as `8`. Changing the block end to `...1 823456 7` adds one character and covers `1234567`, which looks like a saving of six. But that mandatory is now present twice in the string, so you must add another character at the front (`127 345672...`), and the net saving is five. Two per string: 2430.
- **2429.** Take two twin blocks (ending `1234567` and `1234576`) and swap their last two characters. Joining them in one string with one inserted character saves 11 characters for 2 wildcards.
- **2428.** Put the two twin blocks in **different** strings, and each saves six.

Why it worked: once the structure of 2440 is understood, "it's just a puzzle". His method for the last two steps was competitive rather than mathematical: when the board improved, "it's time to start a new race. Think without sleeping." He did this twice. What it bought: 4th place with four submissions; his last one is stamped 17:41 UTC on November 27, under five hours after the first 2428.

## 5th: Kumar Shubham, the counting argument and the paper solution

Kumar Shubham (ks2019) also solved it on paper, then coded it. His writeup has the cleanest vocabulary and the only explicit argument that six per wildcard is the ceiling.

He sorts the 5,040 permutations into three classes: **M**, mandatory, starting with `12` (120); **R**, mandatory relatives, containing `12` but not at the start ($120 \times 5 = 600$); and **N**, the other 4,320. The counting bound follows: $4320 \times 7/6 + 3 \times 600 + 3 \times 120 = 5040 + 1800 + 360 = 7200$, so 2400.

![Kumar Shubham's M, R, N bricks and the 2400 counting bound](/imgs/blogs/kaggle-santa-2021-merry-movie-montage-solutions-8.webp)

His construction adds pieces to a base block until every class is covered:

- Remove all R from a 2-cycle and keep one M: a 47-character base, `12345672134567231456723415672345167234561723456`. All 120 bases concatenated cover every N in 5,640 characters.
- Prepend the twin mandatory with swapped ends, `1234576` + base: 54 characters. Stacking two mandatories that differ only in the last two positions (`12345671234576`) is what covers the relatives.
- Prepend one more mandatory ending in 7: 61 characters. Forty per string: $61 \times 40 = 2440$.
- For 2428, move the added sequence to the **end** of the base, with a wildcard: `12345672134567231456723415672345167234561*234576`, 48 characters, saving six against the 54-character version. Pairs of these (swapped at the last position) cover everything the 54-character bases covered, and three mandatories stacked as `124356712345671234765` handle the six special cases. Six wildcards, three pairs, 2428.

The last three lines of my toy run near the top confirm the core of this: the wildcard block and its twin are 48 characters each instead of 54, both still hold both mandatories, and together they still cover everything the two plain blocks covered.

His optimality argument, which he labels "may not be proper mathematical proof": a 47-character base is saturated (six cost-1 edges, then a cost-2), so a wildcard inside it can save at most one. Only at a block boundary does a cost-7 edge exist, and a wildcard converts one 7-edge into a 1-edge, a saving of six. Saving more needs a 7-edge and a cost-2-or-more edge within reach of one wildcard, but they sit seven positions apart. Hence six per wildcard, hence 2428. Code: [his 2440 notebook](https://www.kaggle.com/code/ks2019/getting-2440-in-simpler-way). His earlier public notebook, [Santa Baseline 2481](https://www.kaggle.com/code/ks2019/santa-baseline-2481), was the split of the 5,913-character classic superpermutation that unlocked the 2480 to 2440 jump for many teams below him.

## 15th: JohnM, the trajectory view

JohnM (jpmiller) titled his writeup "no VRP, no TSP, no MIP", which is true of the final construction and not of the path. He first reached 2440 with LKH3 (as a vehicle-routing model) and spent "a whole lot of time" on wildcards before he saw the structure.

His lens is the classic palindromic superpermutation for $n = 7$. Its first 42 permutations form what Vince Vatter's paper calls a **trajectory**: six cycles of seven permutations. There are ${5! = 120}$ trajectories, and the last permutation of each always begins `76`. So he chose `76` as his "Mr and Mrs Santa" pair (the role our `12` plays). Move the trailing `76xxxxx` permutation to the front, follow the classic route, and drop the last cycle, because its permutations are all covered by combinations of `76` permutations. Each reworked trajectory is 47 characters: 36 permutations, 5 wasted characters, and 6 characters at the start. Forty per string, plus the 80 complementary mandatories at seven each: $47 \times 40 + 7 \times 80 = 1880 + 560 = 2440$.

![JohnM's trajectory: six 1-cycles of seven, reworked to 47 characters](/imgs/blogs/kaggle-santa-2021-merry-movie-montage-solutions-9.webp)

He leaves the wildcards to others. Why it matters: it shows the 47-character block is not an artifact of the `12` constraint. It is literally a piece of the textbook superpermutation, re-cut.

## 21st: Daniel, John, xuxu_sky & Rob, the public-notebook ladder

John Mitchell's writeup maps the public notebooks onto score levels.

- **Level 1, 2507 to 2486.** Chris Deotte's TSP baseline: split the 5,906-character superpermutation into three parts and run LKH on each. Ceiling in the 2480s, because the split barely lets permutations move between strings.
- **Level 2, 2484 to 2481.** Kostya Atarik's MinMax colored TSP (CTSP) in LKH, which minimizes the maximum string length directly. Still stuck while the split followed the 5,906 ordering.
- **Level 3, 2457 to 2439.** The magic was the 5,913 classic superpermutation, split three ways symmetrically (the "mathematic laws" notebook and Kumar Shubham's 2481 baseline). Starting there, MinMax CTSP gave 2457 on its first run; then roughly seven nine-hour runs twice a day for a week, stuck at 2441/2440/2440. Yosshi999's dynamic-programming wildcard notebook took two off: 2439.
- **Level 4, 2432 to 2428.** After a merger, Rob built a 2440/2440/2440 solution, Daniel coded the wildcard problem as an asymmetric TSP on Gurobi one string at a time, and xuxu moved permutations between strings and "placed our wildcards in the perfect places".

![Four plateaus of the public-notebook ladder](/imgs/blogs/kaggle-santa-2021-merry-movie-montage-solutions-10.webp)

The lesson is in the plateaus. Each level is a different **assignment** of permutations to strings; the solver was never the bottleneck. A better split beat more solver hours every time.

## 27th: Bogdan Ghenea, chasing a proof of 2428

Bogdan Ghenea's writeup is about the lower bound, not the solution. He built a symmetric TSP model with about 8,000 nodes that allows unrestricted wildcards, and Concorde (with the free QSopt LP solver, no CPLEX license) had pushed its bound to 2425.21, so 2426, after about 800,000 CPU-seconds on 26 cores, still improving. A simpler 2,000-node model showed "only 12" savings for a pair of wildcards, but it could not preserve the 2440 structure, so it proved nothing. His next model would have had about 30,000 nodes and needed three to four days just to start the root node.

He suggests a Concorde upgrade: compute the automorphism group of the weighted graph (with nauty, bliss or Traces) and add each cutting plane together with its whole orbit, because this problem is massively symmetric. His 2428 construction used the subgroups of the symmetric group $S_5$ acting on "road segments" of 61, 122, 244 and 305 characters, the same 61-character unit as the 3rd-place team, found from the group-theory side. The bound figure above shows where his 2425.21 sits.

## 30th: CPMP, a MILP journey in three models

Jean-Francois Puget (CPMP) reached 2428 with mixed-integer linear programming, the technique he knows best, and wrote it up in three parts with code on GitHub. His sequence uses relaxations to learn the structure, then hard-codes what they taught to make the next model tractable.

**Model 1, the bound.** Integer variables $\text{visit}(p) \ge 3$ for mandatories and $\ge 1$ otherwise, and $\text{next}(p_1, p_2)$ counting how often $p_1$ is followed by $p_2$. Arcs implied by two cheaper arcs are removed. Constraints: flow conservation, plus a subtour cut for every 1-cycle and 2-cycle (at least one arc must enter and leave each). The objective is total cost, with 7-arcs discounted to 6.99 so the solver prefers cut points. The model had 24,217,200 integer variables, 13,200 constraints and 433,802,880 nonzeros, and CPLEX solved it in under an hour on 20 cores. Objective 7317.6 with 240 seven-arcs, so $L \ge 2439.2$, so $L \ge 2440$.

**Model 2, a 2440 solution.** Duplicate the mandatories explicitly, replace 7-arcs by start/end binaries, drop 4, 5 and 6-arcs (none appeared in model 1), and add Miller-Tucker-Zemlin ordering constraints for three paths. Short cycles kept appearing, some duplicating a mandatory within one string, so he added three colour binaries per node, which made it unsolvable in a day. He then read the structure off the relaxed solutions and fixed it as constraints: only mandatories start a segment, only mandatories or `1x2xxxx` end one, and the truncated 2-cycle arcs are fixed to 1. Now it solved in about five minutes, giving three strings of 2,160 characters with 80 mandatories each; appending the missing 40 mandatories gives 2440.

**Model 3, wildcards.** The quick fix (wildcard near the end of a truncated 2-cycle, then drop the now-duplicated mandatory at its start, then prepend `1273456`) saves five per wildcard: 2430. After a break, he found the twin switch: `12345672134567231456723415672345167234561*234765` with its sibling `12347652134765231476523417652347165234761*234567`, each one character longer, together covering two extra mandatories. He then modelled the wildcard arcs (`561*234` to `61*2347`, and so on) as new binaries in the MILP so that the twin pairs are guaranteed to exist, and the final model solves in about ten minutes to an out-of-the-box 2428.

![CPMP's three MILP models: bound, 2440, wildcard arcs](/imgs/blogs/kaggle-santa-2021-merry-movie-montage-solutions-11.webp)

Why it worked: the LP relaxation is tight here (Cook's LP value of 7320 is exactly three times 2440), so relaxed solutions already look like the optimum, and every structural fact he enforced came from reading them. What it bought: a proof of 2440, a reproducible 2428, and evidence that a general-purpose solver finds the hand-solvers' structure if you let the relaxation teach you.

## 35th: Sirish Somanchi, the 840 + 1600 decomposition

Sirish Somanchi posted his method on January 4, a week before the close, as "2429 no MILP no LKH". It sits at minus 35 votes, but it is a genuinely different way to see 2440.

His classes (with `54` as his mandatory prefix): 120 M, 720 "M-adjacent" (the other six rotations of each M), and 4,200 others forming 600 rotation groups of seven. Each string must contain all 120 M, about 200 of the 600 groups, and some M-adjacents.

- The 120 M can never overlap each other, so alone they cost $120 \times 7 = 840$ per string.
- Adding a non-mandatory rotation group costs at least 2 for its first permutation and 1 for each of the other six: 8 characters. Two hundred groups: 1,600.
- ${840 + 1600 = 2440}$, and the M-adjacents are "fillers" that cost nothing: `5421367` then `5412367` takes 14 characters whether or not three M-adjacents are threaded between them.

![Sirish Somanchi's 840 + 1600 = 2440 decomposition](/imgs/blogs/kaggle-santa-2021-merry-movie-montage-solutions-12.webp)

Chaining cost-1 and cost-2 moves from any permutation yields 35 permutations before a cost-3 move is needed, so the problem reduces to allocating 40 such groups per string. For wildcards he removed two M at a time, re-ran colored LKH on that one string, and put the wildcard where the removed M had its `5`: ten per string, 2430. For 2429 the second M must be chosen depending on the first, so their groups merge with a smaller offset. His final Python composed the 2429 strings directly in seconds. He missed the cross-string twin trick, which is exactly the one character per string between 2429 and 2428.

## Ranks 42 to 126: the solver track

The remaining seven writeups reached 2430 to 2440, mostly with general-purpose solvers, and together they show where solvers stop.

![Solver track: a wildcard pattern becomes one node in the LKH tour](/imgs/blogs/kaggle-santa-2021-merry-movie-montage-solutions-13.webp)

**Wildcard as a node in a TSP.**

- **Traveling Elves (42nd, 2430)** turned a wildcard pattern such as `*234567` into a node: generate the permutations it represents, remove them from the string's group, add the pattern, and use a wildcard-aware distance. LKH (3 to 4 minutes per run) then finds where it fits. They learned the wildcard belongs on the 1 of a mandatory, then combined single-wildcard 2435 strings into pairs to reach 2430.
- **Taaniel Uleksin (60th, 2430)** reached 2440 with MinMax CTSP plus rebalancing, 2438 with the dynamic-programming wildcard notebook, then encoded wildcards as alternative nodes in an LKH-3 asymmetric capacitated vehicle-routing model whose capacity allowed exactly two wildcards. Zero distance from a wildcard to the permutation it replaces forced the solver to use it.

**Randomized loops around LKH.**

- **Chris Deotte (43rd, 2430)** ran his own public 2500 LKH notebook "over and over": start from the 5,913 superpermutation split at 5 and 6-cycles, randomly swap nine to fifteen 1-cycles between strings, delete duplicated non-mandatories, randomly put wildcards on mandatories lacking their rotations, re-run LKH. Thousands of runs reached 2431; an overnight MinMax CTSP run with wildcard support gave 2430.
- **Massimiliano Viola (44th, 2430)** set the cost of two random edges of the form `1a2bcde` to `12bcdea` to $-1$, re-optimized with LKH, and got strings of 2442 where each wildcard gains six: 2430. He then brute-forced all choices and confirmed this route could not reach 2428 or 2429.

**Patching the solver.**

- **The Three Salesmen (50th, 2430)** made LKH3's colored TSP accept asymmetric distances (by node doubling, about 10,500 nodes) and a MINMAX objective (by editing LKH3's C source). Stuck at 2443, they used "tour augmentation": convert a tour to strings and back with a different scanning order, which gives an equivalent but differently balanced tour, and that escape reached 2440. A six-criterion wildcard heuristic saved up to 14 on weaker solutions (2446 to 2432); their Gurobi MILP ran out of RAM.

**By hand and from scratch.**

- **24*7 Xmas cheer!! (67th, 2432)**, Kamal Das, was stuck at 2442 with code and wildcards saving only 2. He split each string at its expensive (cost 6 or 7) transitions and matched four-symbol patterns between the end of one part and the middle of another, saving five per wildcard: 2442 to 2432.
- **Robert King (126th, 2440)**, in his first Kaggle competition, built 24 chunks of 195 permutations by depth-first search over edges of the form `1e2abcd` to `12eabcd`, giving three rows of 1,880, then a greedy priority queue added the remaining 80 mandatories per row. Total runtime in Rust: 0.1 ms. He ran out of time before trying wildcards.

Ranks 6 to 14 and 16 to 20, all at 2428, published no writeup; the Lower Bound team (16th) shared the "mathematic laws" notebook many lower teams used.

## The technique matrix

![Technique matrix: 17 teams by 8 techniques](/imgs/blogs/kaggle-santa-2021-merry-movie-montage-solutions-14.webp)

Read down the columns. Every team at 2428 with a writeup that describes its wildcards used the twin-pair trick, the one cell that separates 2428 from 2430. The TSP column is filled for nearly everyone below rank 30 and for only one of the top five, the 3rd-place team, who then replaced the solver with structure. MILP was tried in five writeups and delivered in two: CPMP built his whole solution on it and the 21st-place team used Gurobi to place wildcards, while Sirish Somanchi, The Three Salesmen and Taaniel Uleksin ran out of memory. Lower-bound reasoning appears in five writeups, and four of those teams finished at 2428.

## Lessons, and what carries over to Santa 2026

**1. Prove the bound first; it tells you the shape.** The 2440 bound arrived from two directions (CPMP's MILP relaxation on December 3, the Cook-Helsgaun Concorde LP on December 8). Once 2440 was known to be optimal without wildcards, the remaining problem was twelve characters, and a tight LP relaxation's solution already looked like the optimum. CPMP built his whole method on reading relaxed solutions.

**2. Assignment beats search.** Every plateau on the solver track was an assignment problem in disguise. A random split capped LKH at 2480; a 5,913-based split reached 2440; a twin-aware split reached 2428. More solver hours never crossed a plateau.

**3. Count the saving per resource.** Each wildcard was worth five or six; six wildcards times that one character was the whole gap between 2430 and 2428.

**4. Look for twins.** The final trick was a symmetry: two blocks that differ by swapping their last two symbols repair each other's losses when they sit in different strings. Six writeups describe finding it independently, from hand calculation (Tim Riggins, Santa Master, Kumar Shubham), code (Space Coders), block algebra (3rd place) and MILP (CPMP).

**5. Knowing a target exists changes your search.** Space Coders found 2428 fifteen minutes after seeing it on the board; one 2428 on November 27 became 32 by the close.

**What carries over to Santa 2026.** The current Santa competition asks for the shortest arithmetic programs, and it is still running until January 28, 2027, with no winners yet. The ancestor problem there is the **addition chain**: the shortest sequence of additions that builds a number $n$ from 1, where the lower bound $\lceil \log_2 n \rceil$ and the binary method's upper bound frame the search the same way 2400 and 2480 framed Santa 2021. Three habits transfer: compute a lower bound before you search, read solver output for structure as CPMP did, and look for cheap resources whose value depends on placement; in a program-length puzzle, a reused intermediate value plays the wildcard's role. The [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions) and [NeuroGolf 2026](/blog/machine-learning/learn-from-kaggle/kaggle-neurogolf-2026-solutions) posts cover the program-shortening side.

## References

**Competition**

- [Santa 2021 - The Merry Movie Montage, overview and evaluation](https://www.kaggle.com/competitions/santa-2021)
- [Leaderboard](https://www.kaggle.com/competitions/santa-2021/leaderboard)
- [Discussion forum](https://www.kaggle.com/competitions/santa-2021/discussion)
- [Getting Started with Santa 2021 notebook (Ryan Holbrook)](https://www.kaggle.com/code/ryanholbrook/getting-started-with-santa-2021)

**Writeups by rank**

- 1st, Tim Riggins: [My solution](https://www.kaggle.com/competitions/santa-2021/writeups/tim-riggins-my-solution)
- 2nd, Space Coders: [Generating a 2428 solution in 100 lines of code](https://www.kaggle.com/competitions/santa-2021/writeups/space-coders-generating-a-2428-solution-in-100-lin)
- 3rd, nagiss & kibuna & zaburo & eijirou: [3rd place solution](https://www.kaggle.com/competitions/santa-2021/writeups/nagiss-kibuna-zaburo-eijirou-3rd-place-solution)
- 4th, Santa Master: [4th place solution by hand](https://www.kaggle.com/competitions/santa-2021/writeups/santa-master-4th-place-solution-by-hand)
- 5th, Kumar Shubham: [Santa 5th Place Solution (2428) and Insights](https://www.kaggle.com/competitions/santa-2021/writeups/kumar-shubham-santa-5th-place-solution-2428-insigh)
- 15th, JohnM: [2428 by the numbers](https://www.kaggle.com/competitions/santa-2021/writeups/johnm-2428-by-the-numbers-no-vrp-no-tsp-no-mip)
- 21st, Daniel, John, xuxu_sky & Rob: [Reflections on Santa 2021](https://www.kaggle.com/competitions/santa-2021/writeups/daniel-john-xuxu-sky-rob-21st-place-reflections-on)
- 27th, Bogdan Ghenea: [Towards a 2428 (pencil free) lower bound](https://www.kaggle.com/competitions/santa-2021/writeups/bogdan-ghenea-towards-a-2428-pencil-free-lower-bou)
- 30th, MILP is all you need (CPMP): [part 1, proof of 2440 lower bound](https://www.kaggle.com/competitions/santa-2021/discussion/300507), [part 2, 2440 solution](https://www.kaggle.com/competitions/santa-2021/writeups/milp-is-all-you-need-a-milp-journey-part-2-2440-so), [part 3, wildcards](https://www.kaggle.com/competitions/santa-2021/discussion/300522), [code post](https://www.kaggle.com/competitions/santa-2021/discussion/300832)
- 35th, Sirish Somanchi: [2429 no MILP no LKH](https://www.kaggle.com/competitions/santa-2021/discussion/298804)
- 42nd, Traveling Elves: [LKH and Wildcards gets to 2430](https://www.kaggle.com/competitions/santa-2021/writeups/traveling-elves-lkh-and-wildcards-gets-to-2430), [Shortest Tour vs. Shortest Path](https://www.kaggle.com/competitions/santa-2021/discussion/300874)
- 43rd, Chris Deotte: [2430 Solution, Using My 2500 Public Notebook](https://www.kaggle.com/competitions/santa-2021/writeups/chris-deotte-rapids-ai-2430-solution-using-my-2500)
- 44th, Massimiliano Viola: [Get to 2430 with the Power of Randomization](https://www.kaggle.com/competitions/santa-2021/writeups/massimiliano-viola-get-to-2430-with-the-power-of-r)
- 50th, The Three Salesmen: [Summary of our journey](https://www.kaggle.com/competitions/santa-2021/writeups/the-three-salesmen-50th-place-silver-summary-of-ou), [Tour Augmentation](https://www.kaggle.com/competitions/santa-2021/discussion/300618), [Our experience with wildcards](https://www.kaggle.com/competitions/santa-2021/discussion/300506)
- 60th, Taaniel Uleksin: [My journey + Constrained TSP to get from 2440 to 2430](https://www.kaggle.com/competitions/santa-2021/writeups/taaniel-uleksin-my-journey-constrained-tsp-to-get-)
- 67th, 24*7 Xmas cheer!!: [Saving 10 places using Wildcards by Hand](https://www.kaggle.com/competitions/santa-2021/writeups/24-7-xmas-cheer-saving-10-places-using-wildcards-b)
- 126th, Robert King: [2440 DFS+greedy heapq](https://www.kaggle.com/competitions/santa-2021/discussion/300508)

**Code**

- 2nd, Space Coders: [2428 generator notebook](https://www.kaggle.com/code/skril31/generating-a-2428-solution-in-100-lines-of-code)
- 5th, Kumar Shubham: [Getting 2440 in a simpler way](https://www.kaggle.com/code/ks2019/getting-2440-in-simpler-way), [Santa Baseline 2481](https://www.kaggle.com/code/ks2019/santa-baseline-2481)
- 30th, CPMP: [kaggle_santa_21 on GitHub](https://github.com/jfpuget/kaggle_santa_21)
- 43rd, Chris Deotte: [Santa 2021 TSP Baseline 2500](https://www.kaggle.com/code/cdeotte/santa-2021-tsp-baseline-2500)
- 44th, Massimiliano Viola: [Randomized Wildcard Postprocessing](https://www.kaggle.com/code/mviola/santa-2021-randomized-wildcard-postprocessing)
- 50th, The Three Salesmen: [Best place for wildcards](https://www.kaggle.com/code/atmguille/santa-2021-best-place-for-wildcards)
- 60th, Taaniel Uleksin: [Wildcard optimization with ACVRP](https://www.kaggle.com/code/taanieluleksin/wilcard-optimization-with-acvrp-up-to-2430)
- Kostya Atarik: [MinMax CTSP](https://www.kaggle.com/code/kostyaatarik/minmax-ctsp), [Colored TSP](https://www.kaggle.com/code/kostyaatarik/colored-traveling-salesman-problem), [Permutations rebalancing](https://www.kaggle.com/code/kostyaatarik/permutations-rebalancing)
- Yosshi999: [Wildcard Postprocessing Using Dynamic Programming](https://www.kaggle.com/code/yosshi999/wildcard-postprocessing-using-dynamic-programming)
- Lower Bound team: [Mathematic laws about super permutation](https://www.kaggle.com/code/w3579628328/mathematic-laws-about-super-permutation)

**Papers and other sources**

- William Cook (with Keld Helsgaun): [TSP gives a 2440 lower bound for non-wildcard solutions](https://www.kaggle.com/competitions/santa-2021/discussion/294139)
- CPMP: [At least 2440 without wildcard](https://www.kaggle.com/competitions/santa-2021/discussion/292841) (first statement of the bound, December 3, 2021)
- Forum: [New high: 2428](https://www.kaggle.com/competitions/santa-2021/discussion/291043), [The 2429 is dead, long live the 2428](https://www.kaggle.com/competitions/santa-2021/discussion/290367)
- Greg Egan, [Superpermutations](http://www.gregegan.net/SCIENCE/Superpermutations/Superpermutations.html) (2-cycles, the 5,906 and 5,913 strings)
- R. Houston, [Tackling the Minimal Superpermutation Problem](https://arxiv.org/abs/1408.5108), arXiv 1408.5108, 2014
- [OEIS A180632](https://oeis.org/A180632), minimal superpermutation lengths and the $n! + (n-1)! + (n-2)! + n - 3$ lower bound
- K. Helsgaun, [LKH-3](http://webhotel4.ruc.dk/~keld/research/LKH-3/)
- [Concorde TSP solver](https://www.math.uwaterloo.ca/tsp/concorde.html)
- R. Kumar and H. Li, [On asymmetric TSP: transformation to symmetric TSP](http://home.eng.iastate.edu/~rkumar/PUBS/atsp.pdf) (the node-doubling trick used by The Three Salesmen)
