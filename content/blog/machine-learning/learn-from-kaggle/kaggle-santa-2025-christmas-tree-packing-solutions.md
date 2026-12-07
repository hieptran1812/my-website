---
title: "Kaggle Santa 2025: packing Christmas trees into the smallest square, and what 35 writeups teach about geometric search"
date: "2026-12-07"
publishDate: "2026-12-07"
description: "A deep-dive into Santa 2025, the Christmas Tree Packing Challenge: 200 packing puzzles of one 15-vertex tree polygon, scored by box area per tree. How a solo GPU genetic algorithm with Minkowski-table relaxation beat a Rust beam search and a fleet of modified sparrow nesting solvers, why every top team built a dimer crystal in the middle and fought over the edges, and what carries over to shortest-program search in Santa 2026."
tags: ["kaggle", "learn-from-kaggle", "competition", "combinatorial-optimization", "packing", "nesting", "computational-geometry", "simulated-annealing", "genetic-algorithm", "local-search", "gpu"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 29
---

> **TL;DR.** Santa 2025 (November 17, 2025 to January 30, 2026, 3,357 teams, USD 50,000) gave everyone the same toy Christmas tree, a concave 15-vertex polygon, and asked for the smallest square box that holds 1 tree, 2 trees, and so on up to 200. The score was the sum over all 200 puzzles of box area divided by tree count, lower is better. **Jeroen Cottaar won solo with 68.781**, using an island genetic algorithm whose offspring were pulled into shape by a CUDA L-BFGS relaxation reading a precomputed Minkowski separation table, about USD 250 of rented RTX 5090 time. KiRaRe (68.801) describes a CPU pipeline: a Rust destroy, loosen, re-place, tighten neighbourhood inside beam search and iterated local search. Third, fourth and sixth place all leaned on **sparrow**, an open-source Rust nesting solver whose author finished sixth. For large N every top writeup converged on a crystal of tree pairs in the middle and a fight over the ragged edge. **The lesson:** in geometric search, the representation (which configurations you allow yourself to visit, including infeasible ones) mattered more than the search loop around it. I found 35 solution sources (29 writeups linked from the leaderboard plus 6 forum posts that describe a method); all are covered below.

This continues the Santa thread after the [Santa 2024 deep-dive](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions), next to the [Santa 2021](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2021-merry-movie-montage-solutions) (Merry Movie Montage) and [Santa 2023](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2023-polytope-permutation-puzzle-solutions) (Polytope Permutation Puzzle) deep-dives. Like [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions), it is a tiny, exactly scored artefact and months of compute spent shaving it.

## The task in 60 seconds

There is one shape. The tree is a polygon with 15 vertices: a triangular top tier, two wider tiers below it, and a rectangular trunk. Its tip sits at height 0.8, the widest tier spans 0.7, and the trunk goes down to minus 0.2, so the tree is 0.7 wide and 1.0 tall when upright. Its area is 0.245625. The reference point `(x, y)` that you submit is the centre of the top of the trunk.

![Puzzle card: the tree polygon, one CSV row, and the 1-tree score](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-1.webp)

For every N from 1 to 200 you submit N rows, each with a position and a rotation angle in degrees:

```csv
id,x,y,deg
001_0,s0.0,s0.0,s20.411299
002_0,s0.0,s0.0,s20.411299
002_1,s-0.541068,s0.259317,s51.66348
```

The `s` prefix forces the values to be read as strings, which keeps full floating-point precision. Any overlap between two trees in the same puzzle is an error, touching is allowed, and every coordinate must stay inside the range from minus 100 to 100. The score of puzzle N is the side of the smallest axis-aligned square containing all N trees, squared, divided by N. The total is the sum over all 200 puzzles:

$$
\text{score} = \sum_{N=1}^{200} \frac{s_N^2}{N}
$$

The 1-tree puzzle is a good warm-up. Upright, the tree needs a 1.0 by 1.0 box, score 1.0. Rotate it by 45 degrees and the bounding square shrinks to side 0.8132, which I checked by sweeping the angle in steps of 0.0001 degrees; the score drops to 0.66125. That one puzzle is already about 1 percent of the winning total, and it is the easy one.

The competition ran from November 17, 2025 to January 30, 2026, with 100 submissions per day, teams of up to five and a fully public leaderboard (public rank equals final rank for every team I checked in the top 30). Prizes were USD 12,000, 10,000, 10,000 and 8,000 for places one to four, plus a USD 10,000 Rudolph Prize for the team that held first place longest. 3,806 people on 3,357 teams made 103,202 submissions.

## Why it is hard

### The score is density, and density has a ceiling

Since `s_N^2 / N` is box area per tree, each puzzle's score is the reciprocal of its packing density times the tree's own area. If you could pack trees with zero wasted space, every puzzle would score 0.245625, and the total would be 200 times that, 49.125. Nobody gets close, because a concave polygon with a pointed tip and a narrow trunk cannot tile the plane without gaps. The winner's 68.781 corresponds to an average density of 49.125 / 68.781, about 71.4 percent, or an average per-puzzle score of 0.3439.

![Score scale from the 49.125 density bound to the median team](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-2.webp)

Two features of the metric shaped every strategy. **Every N counts equally**: puzzle 200 and puzzle 3 contribute on the same scale, so sloppiness at small N, where density is worst, cannot be bought back at large N. And **the box must be a square**: a 2-by-1 arrangement pays for a 2-by-2 box, so several writeups describe tricks for turning good rectangles into good squares.

### Feasibility is a thin sliver

Each tree has three continuous degrees of freedom, so puzzle 200 is a search in 600 dimensions. The constraint that no two trees overlap carves that space into a thin, disconnected set: in a dense packing almost every small move of one tree collides with a neighbour. The second-place team describes collision checks as the main bottleneck inside their annealer. Two-dimensional irregular packing, also called nesting, is a classic hard problem in operations research; the [sparrow paper](https://arxiv.org/abs/2509.13329) surveys the field and the methods that work on it. The single biggest idea in this competition, used by the winner, the fifth place and every team running sparrow, is to **stop insisting on feasibility during search**: let trees overlap, attach a penalty to the overlap, and push the penalty to zero.

### Large N is a crystal with a coastline

The third reason is structural, and the forum found it within weeks. Two trees, one rotated 180 degrees relative to the other, nest tip-to-trunk into a compact "dimer", and dimers tile the plane in a lattice. The fourteenth-place solver found the densest dimer lattice he could by differential evolution, at about 0.3044 area per tree, a density of about 80.7 percent. The third-place team measured that optimal solutions cluster around tree angles of 22 to 24 degrees and 202 to 204 degrees, the two members of the pair. The thirteenth-place team found a lattice with a rectangular unit cell at 0.310709 area per tree, slightly less dense but easier to cut into a square.

![Dimer lattice: tree pairs tile the interior, the square cuts a ragged edge](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-3.webp)

The lattice is denser than any finished packing (80.7 percent against the winner's 71.4 percent average), because a square boundary cuts the crystal and leaves gaps along all four sides. So for large N the problem becomes: pick the crystal, its angle and its offset, and then fight over the edge. For small N there is no interior, and the packings look chaotic. Every top solution had to handle both regimes.

## The scorecard

The table shows the top 20 by final rank, with the score from the leaderboard API. Writeups exist for 13 of these 20 teams.

| Rank | Team | Score | Key idea | Writeup |
|---|---|---|---|---|
| 1 | Jeroen Cottaar | 68.781235 | Island GA + CUDA L-BFGS overlap relaxation, Minkowski table, 180-degree symmetry | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/1st-place-genetic-algorithm-and-gpu-relaxation) |
| 2 | KiRaRe | 68.800802 | Rust destroy, loosen, place, tighten neighbourhood in beam search + ILS | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/2nd-place-simulated-annealing-iterated-local-sea) |
| 3 | Jingle bins | 68.813070 | Rectangle combination, C++ SA, heavily modified sparrow | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/third-place-solution-a-customized-sparrow-algorit) |
| 4 | bowwowplusa | 68.852415 | Sparrow with 8 angles, three-row structures, corner region replacement | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/4th-place-hybrid-packing-with-sparrow-manual-str) |
| 5 | shr | 68.876417 | Custom C++ physics "diffusion" + parallel tempering | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa-2025-5th-place-solution) |
| 6 | sparrow | 68.907046 | Sparrow, by its authors | forum note only |
| 7 | hiyodori411 | 68.999296 | | no writeup |
| 8 | Lucien de Rubempre | 69.059824 | Tile patterns, spyrrow around frozen outlines, queued SA | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa25-8th-place) |
| 9 | redblackbst | 69.073356 | Sparrow + SAT lookup kernel + motif mining | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/exploiting-homogeneity-in-feasibility-driven-polyg) |
| 10 | Full Spectrum | 69.075414 | | no writeup |
| 11 | mtmr_s1 | 69.106266 | Penalty-weight annealing, basin hopping from N plus or minus 1 | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/11th-place-solution) |
| 12 | Santa AI Chaotic Elves | 69.131026 | SA + memetic, lattice block as one hull for spyrrow | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa25-12th-place) |
| 13 | The Tree Musketeers | 69.142423 | Grid-searched 2-tree tilings, modified sparrow, Billiard | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/13th-place-santa25-billiard-customized-sparrow) |
| 14 | Ganfear | 69.223724 | DE-found dimer lattice, numba SA tournaments | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa25-14th-place-custom-simulated-annealing) |
| 15 | One Musketeer & klog | 69.226582 | Tiling as one object, sparrow around it | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa25-15th-place) |
| 16 | Merry Vibing | 69.235255 | | no writeup |
| 17 | CYGAR | 69.239947 | | no writeup |
| 18 | Ben G | 69.243700 | | no writeup |
| 19 | treehopper | 69.261490 | Loosen N minus 1, add a tree, let sparrow resolve | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/loosen-up-add-a-tree-and-let-sparrow-explore) |
| 20 | 中本會 + uta_ccc | 69.263312 | | no writeup |

The spreads tell the story of a mature, compute-bound competition. First and second are 0.0196 apart. First and tenth are 0.294 apart. Sixteen teams won gold. Rank 100 scored 70.141 and the median team 72.984. After the close, the host posted that an ensemble of the best per-puzzle scores across all teams, plus a few of the host's own improvements, reached 68.691, about 0.09 below the winner. There was still room.

## 1st: Jeroen Cottaar, a genetic algorithm with a GPU relaxation inside

Cottaar's writeup is explicit about the three ingredients: a genetic algorithm with hierarchical interaction between individuals, "a heavily optimized GPU-based relaxation scheme to find local minima", and symmetry to cut degrees of freedom for large N. The code is Python with CUDA kernels, published on GitHub. The compute bill was about USD 250 on vast.ai for 1,000 hours of RTX 5090 time, half of it for finding the final solution and half for development. He used ChatGPT for literature and brainstorming and Claude models through Copilot for parts of the code.

![First place pipeline: islands, offspring, GPU relaxation, diversity selection](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-4.webp)

**What he did.** The population lives on islands arranged in a ring. Each generation, every island grows to 3,750 individuals by mutation and crossover. Mutations are one of four kinds: move one tree to a random place, jiggle one or more trees, twist the trees near a point by an angle that fades with distance, or translate everything with wrap-around. Crossover cuts a region out of one solution and pastes a similarly shaped region from a mate; mates come from the same island or are lower-scoring champions of neighbouring islands, a rule that protects young islands from being overwritten by mature ones until they stagnate.

The 1,500 least-overlapping offspring then go through the relaxation, which is the heart of the method. Each candidate is a set of trees at a fixed box size, mostly overlapping. The cost is

$$
\text{cost} = \alpha \sum_{i,j} \text{overlap}_{ij}^2 + \beta \sum_i \text{outside}_i^2
$$

where `outside` is how far a tree pokes out of the box. The overlap that worked best was the exact separation distance: the smallest translation that would pull two trees apart. That is expensive to compute exactly, so he precomputed it with Minkowski geometry into a 3D lookup table indexed by relative x, relative y and relative angle, read with trilinear interpolation. L-BFGS, adapted from PyTorch's implementation to run on batches, minimises the cost with gradients computed in CUDA. The whole relaxation runs 30,000 times per second for 100-tree configurations on one RTX 5090.

![First place relaxation pulls overlapping trees apart; even N keep 180-degree symmetry](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-5.webp)

Selection keeps 111 per island: the 27 lowest-overlap individuals, then 84 more chosen greedily by overlap subject to a minimum genetic distance from those already chosen. Distance is the cheapest set of per-tree moves that turns A into B, or into a mirror or 90-degree rotation of B, solved as an assignment problem with the Hungarian algorithm (an approximation in the inner loop, the exact version for detecting duplicate islands). An island whose overlap drops below a threshold has found a valid packing at its current size, and its box shrinks. Stagnant islands that are not the best get reset.

**Why it worked here.** In dense packings almost every feasible-only move is rejected; the relaxation turns a wild offspring into the nearest local minimum, which is why "far more moves" get accepted. And one fixed shape means the expensive geometry can be tabulated once. An in-line convex-decomposition approximation and an overlap-area penalty both lost to the table.

**Symmetry and seeds.** For even N the algorithm kept converging to solutions with 180-degree rotational symmetry, so he made it a constraint: the genotype holds half the trees, the phenotype adds their rotated copies. That extends the reach of the search from about N=40 with free random starts to about N=70. Beyond that he seeded from a crystal, scattered only the edge trees randomly, and froze the interior during GA moves while still letting the relaxation move it. His favourite crystal was the "perfect dimer": tightest, with a straight edge that lines up with the top and bottom of the box, and deformable enough to squeeze around an edge solution.

**What it bought.** The writeup reports no ablation by component, so I cannot attribute the margin. What it does report: other island topologies (star, tree, hypercube), tournament selection, and squeezing via a box-size term in the GA cost all lost. And, candidly, that "people were able to significantly improve on my solution almost immediately after I posted the CSV", which matches the host's 68.691.

## 2nd: KiRaRe, a large neighbourhood that never allows overlap

KiRaRe (nagiss, terry16u, cnumber) took the opposite design choice to the winner. Their search never visits an infeasible state: any move that collides is rejected. What makes it work is a large neighbourhood move strong enough to escape local minima without overlap, wrapped in two search frameworks. The code is Rust, released on GitHub.

**Seed.** Given the current best side for puzzle N, they build a periodic packing with a fixed height 0.01 shorter, an attempt to re-pack the same N trees into a slightly smaller square.

**The move.** One application has four steps. *Remove* k trees, with k drawn uniformly from 1 up to the smaller of (N+1)/2 and 4, chosen by a breadth-first random walk on a proximity graph so that the hole is compact, around a target point biased towards regions where tree orientations are disordered (and directly at a corner 10 percent of the time). *Loosen*: slightly enlarge the box and run a short annealing that pushes the remaining trees away from the target. *Place*: drop one tree near the target, sample many poses by MCMC, and pick k mutually non-colliding trees from that pool with a clique search. *Tighten*: run standard simulated annealing on the whole layout, minimising the box side.

![Second place large neighbourhood: remove, loosen, re-place, tighten](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-6.webp)

The annealing is textbook: Gaussian moves of one tree scaled by temperature, rejection on collision, Metropolis acceptance, geometric cooling.

**Search frameworks.** The move is "highly hit-or-miss", so beam search keeps K states, expands each with F large-neighbourhood candidates per turn, and keeps the best K after dropping near-duplicates. Similarity is the bottleneck distance between two tree sets, with translations, 90-degree rotations and mirror images treated as equal, checked by testing whether a perfect matching exists under a distance threshold via max-flow. Iterated local search digs deep into one state instead: a kick, a hill-climb of short large-neighbourhood moves until a no-improvement limit, then one long annealing run of N times 100 milliseconds, with an SA-style acceptance at the outer level and periodic resets to the best.

**Collision detection.** Because every rejected move still costs a collision check, the inner loop is engineered hard. A tree is 12 line segments stored structure-of-arrays in 64-bit floats, with a bounding box per tree and per segment. Checks prune in three stages, tree box against tree box, segment box against tree box, segment box against segment box, and only the survivors get the exact cross-product intersection test, four at a time with AVX2.

![Three collision kernels: AABB pruning, SAT lookup table, Minkowski distance table](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-7.webp)

**Why it worked.** The large neighbourhood does the winner's job by another route: it moves several trees further than any single feasible step could, then lets annealing re-settle them. Seeds for N plus or minus 1, made by adding or removing a tree, kept good structures flowing between puzzles. No per-component deltas are given.

## 3rd: Jingle bins, three stages and a customised sparrow

Jingle bins (zidmie, group16, khahuras, olehugnivenko, delporterobbe) made 1,208 submissions, partly because their workflow auto-submitted every improvement for a single N from Kaggle notebooks and posted it to Slack. Their writeup is the clearest account of how the score was won in layers.

Before the details, the tool behind three of the top six places. **Sparrow** is an open-source Rust solver for 2D irregular strip packing by Jeroen Gardeyn, Greet Vanden Berghe and Tony Wauters; Gardeyn and Wauters were the team that finished sixth. Its central idea is the same relaxation insight as the winner's, organised as a loop: shrink the container, temporarily allow overlap, and run a separation procedure that moves colliding items to sampled candidate positions, with guided local search raising the weight of persistent collisions until the layout is feasible again. Then shrink again. Strip packing fixes the height and minimises the width, so everyone using it had to adapt it to a square.

![Sparrow's loop: shrink, separate overlaps with guided local search, shrink again](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-8.webp)

**Stage one, rectangle combination.** They built a library of rectangular bands of trees with many aspect ratios, using lattice generation and vanilla sparrow at different strip heights, then recursively combined rectangles into larger rectangles and squares. Alone, this reached roughly 70.0.

**Stage two, annealing and a push.** They translated a public annealing notebook into multithreaded C++ (a newer teammate used a different public SA notebook, also in C++) and added a post-processing step that simulates shaking a tray: for each push direction and decreasing step size, slide every tree as far as it goes without collision, and keep the result if the bounding square shrank. Combined with the rectangle combiner, roughly 69.50.

![Third place in layers: about 70.0, about 69.50, then 68.813](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-9.webp)

**Stage three, sparrow rebuilt for this puzzle.** A teammate who joined in January extended sparrow with inductive biases. The objective minimises width and height together. It accepts a warm start, so the combiner's outputs became seeds. It enforces 2-way or 4-way symmetry when N is divisible by 2 or 4. A soft orientation penalty pulls trees towards a dominant angle, stronger at the centre than at the edge, with a strength that grows on improvement and decays otherwise. Seeds came from up-sampling (add a random tree, let sparrow fit it in) or down-sampling neighbouring N, kicked by a small global rotation and scale-up; late effort went into tuning, "often guided by visual inspection".

**Why it worked.** Each stage feeds the next a better starting point, and sparrow's separation loop is strong exactly where plain annealing is weak, in moving many trees through overlap. The final 68.813 is about 0.69 below the second stage. They credit AI tools with translating Python prototypes into C++ and editing the Rust codebase.

## 4th: bowwowplusa, structure by hand and region transplants

bowwowforeach and montplusa won their first gold with a two-step pipeline and a strong dose of manual work. They note that because every solution was refined repeatedly by several methods, they cannot say which procedure produced which final puzzle.

**Step one, build structure.** They ran sparrow with only one customisation, an initial solution, but restricted its angles: 8 orientations (22.5, 67.5, up to 337.5 degrees), and in the central region only 22.5 and 202.5. That bakes the dimer pair into the search. Sparrow did well for small N but weakened above about N=30, so in parallel they searched for dense regular structures and found a three-row periodic arrangement, improved further by adding trees at its corners, then hand-refined layouts in a custom visualiser with copy-paste, range selection, rotation and reflection. A database of placements, keyed by width and height in 0.01 buckets, grew by composing placements side by side or stacked.

**Step two, region replacement.** Take the best solution for some other N', select the k trees inside a triangle or rectangle near one of its corners, paste them onto a corner of the best solution for N, delete k minus 1, k or k plus 1 of the existing trees in order of overlap area, then resolve overlaps and anneal. A single transplant rarely helps, so they generated around 2,000 candidates, screened them by overlap area, and annealed only the most promising.

![Fourth place region replacement: transplant a corner wedge from another N](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-10.webp)

**Why it worked.** The transplant moves a whole known-good corner structure at once, the same "move many trees coherently" idea as KiRaRe's neighbourhood, but with the replacement drawn from solutions that already proved themselves on another N. Their final file mixes chaotic small-N packings (N=17, 23), three-row periodic bases (N=140, 192, and rotated for N=58, 170), a perfect lattice at N=156, and combinations of patterns (N=59, 111, 153).

## 5th: shr, a physics engine written for one shape

oimoio, solo, wrote the most engineering-heavy writeup. The code is C++ on GitHub. He concluded that off-the-shelf physics engines fail here for two reasons: they tolerate small overlaps to avoid jitter, and they get stuck when bodies overlap heavily, especially concave ones. So he wrote his own.

**The engine.** It never tolerates overlap and requires a gap of 4e-7 between trees, small enough not to matter for the score. It uses 32-bit floats to double SIMD throughput, a nonlinear Gauss-Seidel solver as in Box2D, position-based dynamics, a convex decomposition of the tree plus an auxiliary shape so trees "never get stuck overlapping". Projecting a configuration to its nearest overlap-free local minimum he calls **diffusion**, since it spreads overlap across neighbours by small translations and rotations.

**The search.** Start feasible, move the walls in, diffuse, then anneal, favouring trees with free space around them. 90 percent of moves pick two or three neighbouring trees from a precomputed group of 8 to 16, freeze everything else as walls, re-insert the picked trees randomly with a short hill-climb, then diffuse the group; 10 percent perturb 1 to 4 trees in a group and diffuse. When no overlap remains, a better solution has been found. Temperature is handled by **parallel tempering**, 8 to 12 replicas depending on N, which lets the search run indefinitely.

![Fifth place: custom physics solver plus parallel tempering](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-11.webp)

**Modes and the post-mortem.** Separate modes seed from the N minus 1 or N plus 1 best (insert or delete a tree), improve the current best, or search only symmetric solutions, enforced during the physics solve. Initial solutions tile pairs of trees in two modes: mode 0 is denser and less flexible, mode 1 the reverse. His own verdict is frank: using mode 1 for some N "was the biggest cause of the defeat"; mode 0 was better in most cases. His lowest per-puzzle score, the best in his file, was N=172, a rare case where mode 1 won.

## 6th: sparrow, the authors

The sparrow team (tonywauters, jern97) finished 6th with 68.907 from only 13 submissions. There is no method writeup. Jeroen Gardeyn's forum post after the close says both the 3rd and 4th place finishers "used sparrow as a crucial part of their workflow", that some teams' adaptations surpassed the authors' own results, and that a short writeup would follow; as of the date I pulled the forum, none had appeared. The figure above on sparrow's loop and the [paper](https://arxiv.org/abs/2509.13329) are the best account of what they ran.

## 7th: hiyodori411

No writeup.

## 8th: Lucien de Rubempre, freeze a core and let spyrrow fill the rest

Solo, with two 128-thread machines running spyrrow (a Python wrapper around sparrow, unmodified) around the clock on two queues, a 24-thread machine running annealing on everything they produced, and a laptop driving a web interface to view, compare, select, rotate and delete trees.

**The idea.** Design tile patterns by density, aspect ratio, angle and base shape, use them as starting points, and then choose a subset of trees with low local density to remove and refill. The key tool takes a selected group of trees and computes its exact outer profile, so the whole group becomes one polygon that spyrrow packs around. Alpha shapes gave unsatisfying outlines, so he wrote his own profile evaluator. The result is packings with a tiled core and loose trees around the periphery. Export between N and N plus or minus a few trees changed the starting tiling.

![Eighth place: a tiled core becomes one outline, spyrrow fills around it](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-12.webp)

**Why it worked.** Sparrow degrades as item count grows (the 13th-place team puts the limit near 50 objects). Turning a 150-tree core into one item shrinks the problem to what the solver is good at. He also observed that spyrrow's outputs vary a lot between runs, so running many is how you catch the occasional excellent outlier.

## 9th: redblackbst, exploit that every item is identical

redblackbst made 16 submissions and wrote the most technical extension of sparrow, in Rust. The theme: sparrow is a general nesting solver, but here all items are the same polygon, so precompute everything.

**Collision severity from a lookup table.** Decompose the tree into 4 convex parts (tiers and trunk). Collect the roughly 8 unique edge normals. For each of 4,096 relative-angle bins, precompute the projection interval of each part onto each axis. At runtime, a separating-axis test needs only a shift by the translation and a min-max comparison; the penetration deficit on the best axis is the severity, aggregated over part pairs (the plain sum worked best). Bounding-box rejects run first at tree and part level.

**Low-discrepancy seeds.** Random seeds produce clumps and holes that make the first shrink create deep entanglement. Instead, draw Owen-scrambled Sobol points, keep a point only if it is at least twice the tree's bounding radius plus a margin from every accepted centre (hard-core thinning), and pick each angle from the third coordinate; if the trees do not fit, grow the square and retry.

**Motif mining.** The sparrow paper itself notes that the solver "lacks a mechanism to repeat" good local clusters. So he histograms each tree's relative transform to its nearest neighbours, in the anchor tree's own frame, quantised in position and angle, keeps the most frequent bins, and injects them as candidate moves: place tree i at anchor j plus a frequent motif.

![Ninth place motif mining: histogram of neighbour offsets becomes proposals](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-13.webp)

**Why it worked.** All three additions attack the two bottlenecks he names: geometry cost dominates runtime, and a general solver has to rediscover the dimer everywhere. No per-component numbers are given.

## 10th: Full Spectrum

No writeup.

## The shared trick: build N from its neighbours

One idea appears in more top writeups than any other, and it is easiest to see with real numbers. Puzzles N and N plus 1 are almost the same problem, so a strong N packing is a strong seed for its neighbours. The 2nd, 3rd, 4th, 5th, 8th, 11th, 12th, 13th and 19th writeups all describe some form of it.

treehopper (19th) gives a worked example. Take the N=182 solution, side 7.7497. Scale all centres by 1.0356, which loosens the packing to side 8.0259. Put the 183rd tree on top of the bottom-right-most tree and let sparrow's exploration phase resolve the overlap; after 70 seconds the side is 7.9237. A public annealer then compresses it to 7.7792, a puzzle score of 7.7792 squared over 183, about 0.3307. treehopper reports this gave their best packing for most N above 60.

![N plus 1 from N, worked: 7.7497 to 8.0259 to 7.9237 to 7.7792](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-14.webp)

mtmr_s1 (11th) calls the same move grand-canonical basin hopping and reports it took them from "69.30x to 69.10x".

## Ranks 11 to 20

**mtmr_s1 (11th, 69.106)** used soft-constraint annealing at a fixed box, raising the overlap penalty weight instead of lowering a temperature, an NPT-ensemble polisher to reach legal states, tournament selection over thousands of runs, and basin hopping from N plus or minus 1. Compute was two 72-core C4A machines on Google Cloud plus two 80-core Ampere A1 machines on Oracle Cloud, under USD 2,000 in total. Every line of code was written by the Codex CLI. Merging public solutions added about 0.01.

**Santa AI Chaotic Elves (12th, 69.131)** combined annealing with a memetic algorithm and heavy spyrrow use: for large N, the lattice block becomes one concave hull that spyrrow packs around, then the lattice is restored and annealed. An "aspect ratio perturbation" stretches a square solution to 0.9 to 1.1 aspect ratio and back to escape local minima. They found the densest lattice by minimising the product of perpendicular translation vectors.

**The Tree Musketeers (13th, 69.142)** grid-searched and polished 2-tree rectangular tilings (0.310709 area per tree at 9.750144 degrees), treated the tiled block as one object because sparrow weakens past about 50 items, modified sparrow for squares, warm starts and cluster disruptions, and ran a C++ "Billiard" perturbation method from the packing literature that typically gained about 0.2 percent in side over sparrow.

**Ganfear (14th, 69.224, solo, 9 submissions)** found the densest dimer lattice by differential evolution (about 0.3044 area per tree), seeded from many lattice variants with a frozen core, and ran annealing tournaments at a fixed side in Python with numba: an energy of squared overlap area plus wall penetration, and a critical temperature he tuned by watching videos of the runs. A 16-core desktop reached about 69.43; about USD 200 of AWS brought it to about 69.22. A JAX GPU rasterised approach failed.

**One Musketeer & klog (15th, 69.227)** wrote up the klog half: a square tiling as one object, sparrow for the extra trees, then a public annealing notebook.

**treehopper (19th, 69.261)** is the recipe above, multi-started over seeds and scale factors.

Merry Vibing (16th), CYGAR (17th), Ben G (18th) and 中本會 + uta_ccc (20th) posted no writeup.

## The long tail, grouped by approach

Below the top 20 there are 16 more writeups linked from the leaderboard and 5 more forum posts with a method. One sentence each.

**Sparrow-based.** Cassius Thunderrock (107th) forked sparrow and its geometry library jagua-rs into a published square-packing version, used CMA-ES to choose a two-angle orientation for N from 120 to 130, and reports 67 of 200 puzzles improved over the public baseline, the largest at N=33 (0.369347 to 0.360861). Maxim Lunitsin (68th) raised sparrow's sampling budgets and fixed a growing share of trees to two opposite angles. optuna (71st) made sparrow minimise the larger side and ran it on 8 machines, about 3 days per pass. sasa_leaf (89th) dropped his own annealer for spyrrow, which beat the public baseline by about 0.001. Santa knows math (125th) tuned a layout solver's parameters with a genetic algorithm. yukiya's nyleve (152nd, forum post) pre-stitched two trees at the stem into one polygon so sparrow handled fewer items, 23 trees as 21 items. A HS's andres137 (69th, forum post) ran a C++ annealer at about 10.56 million iterations per second on 24 CPUs for 10 days and argued asymmetric packings beat symmetric ones below N=60.

**Custom annealing and local search.** East Santa (31st) ran a memetic GA with SA and tried GPU collision checks, finding larger populations gave only "logarithmic-like gains". Yaofei Li and Jingxiang Cheng (277th) ran a greedy annealer plus backward removal of boundary trees from N=200 down to 2.

**Lattice and boxing tricks.** Let me solo her!'s sacuscreed (72nd, forum post) stacked four copies of a D by d lattice rectangle, each rotated 90 degrees, into a (D+d) square with a (D minus d) square hole in the middle to fill. shr's earlier forum thread (664824) listed symmetric small-N packings that looked optimal, for example N=14 at 0.369537.

**Exact methods.** Rob Pratt (146th) formulated a mixed-integer program: given a candidate set of tree poses, choose exactly N with binary variables, forbid conflicting pairs with `z_i + z_j <= 1`, and minimise the side, with the box constraints written as indicator or big-M constraints; it is exact only over the fixed candidate set. Serhii H. & Santa ClaudeOpus (66th, "Opus Magnum") derived closed-form optima for N=1 to 4 by solving trigonometric inequalities in Wolfram Alpha, the N=4 case assuming equal spans, and claims packings better than the winner's for N=1 to 8, 10 to 13 and 156; a pure-lattice cut alone scored 72.835. Claude Opus 4.5 wrote the code, on one Mac.

**Ensembling public solutions.** John Mitchell (80th) blended public datasets with his own sparrow runs (a 70.3770 public set plus his 70.2667 gave 70.1524) and notes a public-only blend would have placed 99th. Tree Cuts (206th) auto-merged short parallel runs of public code. cangdeli_whu (251st) started late from public code, adding symmetry for small even N. JamshaidSohail (279th) ran 14 seeds of the public bbox3 optimiser and kept the best per N. Xuan Zhang (290th) picked the best per N across 6 public files, then polished. JasoOKA (325th) was knocked to 430th by a public 70.25 notebook released two hours before the deadline and recovered with a per-N "Frankenstein" ensemble enforcing that the side never decreases as N grows.

**Tooling.** paru acharya (928th) built a drag-and-rotate packing sandbox; oostg0t's second forum post links his sparrow and jagua-rs forks.

In the last week a thread titled "Please stop sharing public solutions" drew 37 votes; the 80th, 290th and 325th writeups describe the leaderboard shifting under public drops.

## The technique matrix

Thirteen top-20 teams wrote up their methods. The matrix records what each writeup reports, filled where the technique is described, empty where it is not, and a question mark where the text is ambiguous.

![Technique matrix: 13 top-20 teams against 9 techniques](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-15.webp)

Recounted from the cells: lattice seeds 11 of 13, annealing 10, neighbour-N seeding 9, sparrow 8, an in-house overlap-penalty solver 5 (1st, 5th, 9th, 11th, 14th), symmetry 4, LLM-written code 4 (1st, 3rd, 11th, 13th), a visual editor 2, a GPU 1, the winner. Neither of the top two used sparrow.

## Lessons, and what carries over to Santa 2026

**Allow infeasibility, then project.** The winner's relaxation, shr's diffusion, sparrow's separation and mtmr_s1's penalty-weight annealing are four implementations of one idea: search in a space that includes overlapping states, with a smooth cost that pulls back to feasibility. KiRaRe is the exception that proves the cost of the alternative: staying feasible required a destroy-and-repair move, clique search and three-stage collision pruning to move as far.

**Precompute what never changes.** One shape means every pairwise geometric quantity is a function of three numbers, relative x, y and angle. The winner tabulated separation distance; redblackbst tabulated separating-axis projections over 4,096 angles. A table turned the most expensive operation into a memory read.

**Split the problem by regime.** Interior and edge, small N and large N, are different problems. Freezing a crystal core and searching only the coastline appears in the 1st, 8th, 12th, 13th, 14th and 15th writeups.

**Move coherent groups.** Region transplants (4th), the destroy-loosen-place-tighten move (2nd), crossover (1st) and N from N plus or minus 1 (9 of 13) all move many trees at once in a way a single-tree perturbation cannot.

**Measure diversity up to symmetry.** Both top teams deduplicated with a matching-based distance that treats translations, 90-degree rotations and mirror images as identical; without it a beam or population collapses to one solution.

**Santa 2026 is still running.** The current Santa, the Elf Calculator, asks for the shortest arithmetic programs and closes on January 28, 2027; there are no winners or writeups yet, so nothing here is evidence about what will win it. But it is a discrete cousin of this problem, close to the classic study of **addition chains**, the shortest sequence of additions that builds a target number from 1, which Knuth treats in *The Art of Computer Programming*, Volume 2, section 4.6.3. The parallels I would test first: a regular construction (the binary method of repeated doubling) with search spent only on the irregular part; seeding the answer for n from n minus 1 and nearby targets, as nine teams did here; destroy-and-repair on program windows; and exhaustive search for the small cases. The [Santa 2024 post](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions) covers the iterated local search side of the same craft, and [NeuroGolf 2026](/blog/machine-learning/learn-from-kaggle/kaggle-neurogolf-2026-solutions) the "shortest artefact" side.

## References

**Competition**

- [Santa 2025, Christmas Tree Packing Challenge: overview](https://www.kaggle.com/competitions/santa-2025)
- [Evaluation and submission format](https://www.kaggle.com/competitions/santa-2025/overview/evaluation)
- [Metric notebook](https://www.kaggle.com/code/metric/santa-2025-metric)
- [Getting Started notebook](https://www.kaggle.com/code/inversion/santa-2025-getting-started)
- [Host: There was still room! (68.691 ensemble)](https://www.kaggle.com/competitions/santa-2025/discussion/671057)
- [Host: competition recap](https://www.kaggle.com/competitions/santa-2025/discussion/671729)
- [Please stop sharing public solutions](https://www.kaggle.com/competitions/santa-2025/discussion/670298)

**Writeups by rank**

- 1st, Jeroen Cottaar: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/1st-place-genetic-algorithm-and-gpu-relaxation), [discussion](https://www.kaggle.com/competitions/santa-2025/discussion/672465), [solution preview](https://www.kaggle.com/competitions/santa-2025/discussion/671058)
- 2nd, KiRaRe: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/2nd-place-simulated-annealing-iterated-local-sea), [discussion](https://www.kaggle.com/competitions/santa-2025/discussion/672750)
- 3rd, Jingle bins: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/third-place-solution-a-customized-sparrow-algorit), [discussion](https://www.kaggle.com/competitions/santa-2025/discussion/671181)
- 4th, bowwowplusa: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/4th-place-hybrid-packing-with-sparrow-manual-str), [discussion](https://www.kaggle.com/competitions/santa-2025/discussion/671515)
- 5th, shr: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa-2025-5th-place-solution), [discussion](https://www.kaggle.com/competitions/santa-2025/discussion/672466)
- 6th, sparrow: [forum note by the sparrow author](https://www.kaggle.com/competitions/santa-2025/discussion/671593) (no method writeup)
- 7th, hiyodori411: no writeup
- 8th, Lucien de Rubempre: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa25-8th-place), [discussion](https://www.kaggle.com/competitions/santa-2025/discussion/671139)
- 9th, redblackbst: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/exploiting-homogeneity-in-feasibility-driven-polyg), [discussion](https://www.kaggle.com/competitions/santa-2025/discussion/671117)
- 10th, Full Spectrum: no writeup
- 11th, mtmr_s1: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/11th-place-solution)
- 12th, Santa AI Chaotic Elves: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa25-12th-place)
- 13th, The Tree Musketeers: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/13th-place-santa25-billiard-customized-sparrow)
- 14th, Ganfear: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa25-14th-place-custom-simulated-annealing)
- 15th, One Musketeer & klog: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa25-15th-place)
- 16th to 18th and 20th (Merry Vibing, CYGAR, Ben G, 中本會 + uta_ccc): no writeup
- 19th, treehopper: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/loosen-up-add-a-tree-and-let-sparrow-explore)
- 31st, East Santa: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/east-team-solution)
- 66th, Serhii H. & Santa ClaudeOpus: [Opus Magnum](https://www.kaggle.com/competitions/santa-2025/writeups/opus-magnum)
- 68th, Maxim Lunitsin: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa2025-69th-place-funny-number)
- 69th, A HS (andres137): [asymmetric solutions thread](https://www.kaggle.com/competitions/santa-2025/discussion/666880)
- 71st, optuna: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/71st-solution)
- 72nd, Let me solo her! (sacuscreed): [Boxing Boxes](https://www.kaggle.com/competitions/santa-2025/discussion/671082)
- 80th, John Mitchell: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/outrunning-the-tide-of-public-shares)
- 89th, sasa_leaf: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa-2025-89th-place-review)
- 107th, Cassius Thunderrock: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/sparrow-for-square-packing-108th-place-solution), [repos post](https://www.kaggle.com/competitions/santa-2025/discussion/671137)
- 125th, Santa knows math: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa-2025-competition-silver-126th-solution-hybr)
- 146th, Rob Pratt: [Mixed Integer Linear Programming](https://www.kaggle.com/competitions/santa-2025/writeups/mixed-integer-linear-programming)
- 152nd, yukiya (nyleve): [Making sparrow work with fewer items](https://www.kaggle.com/competitions/santa-2025/discussion/671495)
- 206th, Tree Cuts: [Merge Often](https://www.kaggle.com/competitions/santa-2025/writeups/merge-often)
- 251st, cangdeli_whu: [Competition Review](https://www.kaggle.com/competitions/santa-2025/writeups/competition-review)
- 277th, Yaofei Li and Jingxiang Cheng: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/newbie1)
- 279th, JamshaidSohail: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/281-place-solution-making-me-kaggle-expert)
- 290th, Xuan Zhang: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa-2025-290th)
- 325th, JasoOKA: [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/327th-place-solution-ensemble-and-c-sat-optimiz)
- 928th, paru acharya: [Tree Packing Sandbox](https://www.kaggle.com/competitions/santa-2025/writeups/tree-packing-softwaregame)
- shr (oimoio), mid-competition: [Symmetric solutions that are apparently optimal](https://www.kaggle.com/competitions/santa-2025/discussion/664824)

**Code**

- [1st place notebook](https://www.kaggle.com/code/jeroencottaar/santa-2025-1st-place-solution) and [GitHub: jcottaar/packing](https://github.com/jcottaar/packing)
- [2nd place GitHub: terry-u16/santa2025](https://github.com/terry-u16/santa2025) and [solution visualisation](https://www.kaggle.com/code/cnumber/santa-2025-2nd-place)
- [5th place GitHub: saharan/santa-2025](https://github.com/saharan/santa-2025)
- [sparrow (GitHub: JeroenGar/sparrow)](https://github.com/JeroenGar/sparrow)
- [Square-packing sparrow fork (GitHub: 0STG0T/sparrow-santa2025)](https://github.com/0STG0T/sparrow-santa2025)

**Papers and other sources**

- Gardeyn, J., Vanden Berghe, G., and Wauters, T. [An open-source heuristic to reboot 2D nesting research](https://arxiv.org/abs/2509.13329) (sparrow), arXiv 2509.13329
- Knuth, D. E. *The Art of Computer Programming, Volume 2: Seminumerical Algorithms*, 3rd edition, section 4.6.3, "Evaluation of Powers" (addition chains)
- Related posts: [Santa 2024 deep-dive](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions), [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions), [NeuroGolf 2026](/blog/machine-learning/learn-from-kaggle/kaggle-neurogolf-2026-solutions)
