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
readTime: 46
---

> **TL;DR.** Santa 2025 (November 17, 2025 to January 30, 2026, 3,357 teams, USD 50,000) gave everyone the same toy Christmas tree, a concave 15-vertex polygon, and asked for the smallest square box that holds 1 tree, 2 trees, and so on up to 200. The score was the sum over all 200 puzzles of box area divided by tree count, lower is better. **Jeroen Cottaar won solo with 68.781**, using an island genetic algorithm whose offspring were pulled into shape by a CUDA L-BFGS relaxation reading a precomputed Minkowski separation table, about USD 250 of rented RTX 5090 time. KiRaRe (68.801) describes a CPU pipeline: a Rust destroy, loosen, re-place, tighten neighbourhood inside beam search and iterated local search. Third, fourth and sixth place all leaned on **sparrow**, an open-source Rust nesting solver whose author finished sixth. For large N every top writeup converged on a crystal of tree pairs in the middle and a fight over the ragged edge. **The lesson:** in geometric search, the representation (which configurations you allow yourself to visit, including infeasible ones) mattered more than the search loop around it. I found 35 solution sources on Kaggle (29 writeups linked from the leaderboard plus 6 forum posts that describe a method); all are covered below, together with what the top teams published elsewhere: four code repositories, two slide decks, a team blog and a notebook.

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
| 6 | sparrow | 68.907046 | Sparrow, by its authors, adapted to a square | forum note and [code](https://github.com/JeroenGar/santa_2025) |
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

Cottaar's writeup is explicit about the three ingredients: a genetic algorithm with hierarchical interaction between individuals, "a heavily optimized GPU-based relaxation scheme to find local minima", and symmetry to cut degrees of freedom for large N. The code is Python with CUDA kernels, published as [jcottaar/packing](https://github.com/jcottaar/packing) under CC BY-SA 4.0. The compute bill was about USD 250 on vast.ai for 1,000 hours of RTX 5090 time, half of it for the final solution and half for development. He used ChatGPT mainly for discussion and various Claude models for code, through online APIs and GitHub Copilot.

![First place pipeline: islands, offspring, GPU relaxation, diversity selection](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-4.webp)

**What he did.** The population lives on islands arranged in a ring (16 of them in the released code, each mating with six neighbours on each side). Each generation, every island grows towards 3,750 individuals by mutation and crossover. Mutations are one of four kinds: move one tree to a random place, jiggle one or more trees, twist the trees near a point by an angle that fades with distance, or translate everything with wrap-around. Crossover cuts a region out of one solution and pastes a similarly shaped region from a mate. Mates come from the same island (probability 0.7 in the code) or are the champions of neighbouring islands, and only champions no better than your own: a weak island may borrow from a weaker one, never from a stronger one, until it stagnates. That protects young islands from being overwritten by mature ones.

The 1,500 least-overlapping offspring then go through the relaxation, which is the heart of the method. Each candidate is a set of trees at a fixed box size, mostly overlapping. The cost is

$$
\text{cost} = \alpha \sum_{i,j} \text{overlap}_{ij}^2 + \beta \sum_i \text{outside}_i^2
$$

where `outside` is how far a tree pokes out of the box. The overlap that worked best was the exact separation distance: the smallest translation that would pull two trees apart. That is expensive to compute exactly, so he precomputed it with Minkowski geometry into a 3D lookup table indexed by relative x, relative y and relative angle, read with trilinear interpolation. L-BFGS, adapted from PyTorch's implementation to run on batches, minimises the cost with gradients computed in CUDA. The whole relaxation runs 30,000 times per second for 100-tree configurations on one RTX 5090.

![First place relaxation pulls overlapping trees apart; even N keep 180-degree symmetry](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-5.webp)

Selection keeps 111 per island: the 27 lowest-overlap individuals, then 84 more chosen greedily by overlap subject to a minimum genetic distance from those already chosen. Distance is the cheapest set of per-tree moves that turns A into B, or into a mirror or 90-degree rotation of B, solved as an assignment problem with the Hungarian algorithm (an approximation in the inner loop, the exact version for detecting duplicate islands). An island whose overlap drops below a threshold has found a valid packing at its current size, and its box shrinks. Stagnant islands that are not the best get reset.

### A toy version of the relaxation

The mechanism fits in a few lines if trees become discs. Nine discs of diameter 1 are dropped at random into a square, the cost is squared overlap plus squared wall penetration, and plain gradient descent replaces L-BFGS. The `table` function stands where Cottaar reads his three-dimensional lookup; for discs it depends on one number.

```python
import random

R = 0.5  # disc radius

def table(d):              # "separation distance": positive means overlap
    return max(0.0, 2 * R - d)

def cost_grad(p, side):
    c, g = 0.0, [[0.0, 0.0] for _ in p]
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            dx, dy = p[i][0] - p[j][0], p[i][1] - p[j][1]
            d = (dx * dx + dy * dy) ** 0.5 or 1e-9
            s = table(d)
            c += s * s
            for k, u in enumerate((dx / d, dy / d)):
                g[i][k] -= 2 * s * u
                g[j][k] += 2 * s * u
        for k in (0, 1):   # how far the disc pokes out of the box
            out = max(0.0, R - p[i][k]) - max(0.0, p[i][k] + R - side)
            c += out * out
            g[i][k] -= 2 * out
    return c, g

def relax(p, side, steps=400, lr=0.1):
    for _ in range(steps):
        _, g = cost_grad(p, side)
        p = [[x - lr * gx, y - lr * gy] for (x, y), (gx, gy) in zip(p, g)]
    return p, cost_grad(p, side)[0]

rng = random.Random(0)
for side in (3.2, 3.05, 2.9, 2.75):
    best = min(relax([[rng.uniform(R, side - R), rng.uniform(R, side - R)]
                      for _ in range(9)], side)[1] for _ in range(40))
    print(f"side {side:.2f}  best residual overlap cost over 40 starts: {best:.2e}")
```

```console
side 3.20  best residual overlap cost over 40 starts: 3.89e-12
side 3.05  best residual overlap cost over 40 starts: 1.96e-13
side 2.90  best residual overlap cost over 40 starts: 1.50e-02
side 2.75  best residual overlap cost over 40 starts: 9.37e-02
```

Nine unit discs need a side of at least 3 (the 3 by 3 grid), and the run agrees: sides 3.2 and 3.05 reach a residual that is zero to numerical precision, while 2.9 and 2.75 stay clearly above it. The output shows what the GA works with: the residual is a smooth "how infeasible" signal that ranks candidates even when none is legal, and a box is shrunk only after that signal reaches the threshold. The toy has none of the hard parts (rotation, concavity, batching, diversity), which is where the 1,000 GPU hours went.

### The code path: filter, rough relax, fine relax

The released main branch is more precise than the writeup about what happens to a batch of offspring. The excerpt is verbatim from [`core/pack_ga3.py`](https://github.com/jcottaar/packing/blob/3067f59304b6dfb931970232b3bb32289e6d01c7/core/pack_ga3.py#L1517-L1541) (CC BY-SA 4.0, Jeroen Cottaar).

```python
# Filter to keep top fraction before rough relaxation
for s in sol_list:
    fitness = self.fitness_cost.compute_cost_allocate(
        s.genotype, evaluate_gradient=False
    )[0].get()
    sorted_ids = kgs.lexicographic_argsort(fitness)
    n_keep = int(s.genotype.N_solutions * self.filter_before_rough)
    s.select_ids(sorted_ids[:n_keep])

# Rough relaxation on genotypes
conf_list = [s.genotype for s in sol_list]
for relaxer in self.rough_relaxers:
    pack_dynamics.run_simulation_list(relaxer, conf_list)

# Convert to phenotypes for fine relaxation
for s in sol_list:
    s.genotype.canonicalize()
    s.phenotype = s.genotype.convert_to_phenotype()

# Fine relaxation on phenotypes
conf_list = [s.phenotype for s in sol_list]
for relaxer in self.fine_relaxers:
    pack_dynamics.run_simulation_list(relaxer, conf_list)

s.genotype.snap()
```

Line by line:

- The first loop scores every offspring with no gradient and keeps the best 40 percent (`filter_before_rough=0.4`). The code's 3,750 counts the 111 surviving parents, so about 1,455 offspring go on to be relaxed, close to the writeup's round 1,500.
- The rough pass is 80 L-BFGS iterations with a maximum step of 0.1, on the genotype. Under symmetry the genotype is only half the trees, so this pass is cheap.
- `convert_to_phenotype` adds the rotated copies.
- The fine pass is three rounds of 30 iterations with the step cap shrinking by about $\sqrt{10}$ each round. L-BFGS keeps a history of three and does no line search.

### The lookup table, and legalising the result

The table is nominally 900 x 900 x 900 cells over relative x, relative y and relative angle. It is built by splitting the tree into four convex parts, taking their pairwise Minkowski differences, unioning the hulls and storing the signed distance to that boundary (positive means overlap). Only the half with x at or above zero is stored, because the tree is left-right symmetric: a negative x is mirrored and the angle negated, and the x and angle gradients are flipped afterwards ([`core/pack_cuda_lut.py`](https://github.com/jcottaar/packing/blob/3067f59304b6dfb931970232b3bb32289e6d01c7/core/pack_cuda_lut.py#L312-L339)). The kernels run in float32 by default, and each tree is inflated by a hair so that rounding cannot produce an illegal file.

![The mirrored half of the separation table: negative x is folded onto positive x and the angle is negated, then eight corners are blended](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-16.webp)

The GA never produces a submittable packing by itself. A separate legalising step frees the box size, switches from the table to a direct separation cost, and runs up to 20 rounds of L-BFGS with a shrinking area weight until the overlap cost falls below $10^{-10}$.

### Budget, run management and how it evolved

The final submission was not one clean run. Per the writeup it combined several reruns per N (symmetric and asymmetric, tessellated and free, different seeds), an "exploit" GA that bred the best solutions of several runs together, a float64 compression pass, and a few manually built crystal solutions, some taken from public notebooks. Much of that management was by hand. The [notebook](https://github.com/jcottaar/packing/blob/3067f59304b6dfb931970232b3bb32289e6d01c7/santa-2025-1st-place-solution.ipynb) in the repository says it runs in well under an hour on a 5090 and may not reproduce the submission scores.

The [full development branch](https://github.com/jcottaar/packing/tree/full) has 502 commits and shows the order of work: GA first (November 20), a CUDA overlap cost two days later, parallel L-BFGS in mid December, the lookup table around December 29 and 30, tessellations and 180-degree symmetry on January 3, the exploit GA and legaliser at the end of January. In the [writeup thread](https://www.kaggle.com/competitions/santa-2025/discussion/672465) he adds that the GA "went through two full rewrites" and that he began by planning manual tessellations for large N; the patterns the GA found were then baked in as seeds to reach N=200.

**Why it worked here.** In dense packings almost every feasible-only move is rejected; the relaxation turns a wild offspring into the nearest local minimum, which is why "far more moves" get accepted. And one fixed shape means the expensive geometry can be tabulated once. An in-line convex-decomposition approximation and an overlap-area penalty both lost to the table.

**Symmetry and seeds.** For even N the algorithm kept converging to solutions with 180-degree rotational symmetry, so he made it a constraint: the genotype holds half the trees, the phenotype adds their rotated copies. That extends the reach of the search from about N=40 with free random starts to about N=70. Beyond that he seeded from a crystal, scattered only the edge trees randomly, and froze the interior during GA moves while still letting the relaxation move it. His favourite crystal was the "perfect dimer": tightest, with a straight edge that lines up with the top and bottom of the box, and deformable enough to squeeze around an edge solution.

**What it bought.** Neither the writeup nor the repository publishes a component ablation, so the margin cannot be split between the GA, the relaxation and the symmetry. What he does report is a list of losers: in-line approximate separation and overlap area in place of the table, star, tree and hypercube island topologies, tournament selection, an initial jiggling step, squeezing through a box-size term in the GA cost, and 90-degree symmetry (nice layouts, none optimal). He also lists what he never tried: studying sparrow, statistics on which moves pay off, annealing inside the relaxation, crossover between different N. And he writes that "people were able to significantly improve on my solution almost immediately after I posted the CSV". The [preview thread](https://www.kaggle.com/competitions/santa-2025/discussion/671058) shows one instance: Jiwei Liu took the file from 68.780 to 68.765.

**Assessment.** My reading is that the relaxation plus table carries most of the result, because it is what makes 3,750-offspring generations affordable, and that the island structure is the second ingredient, the thing that keeps a population from collapsing onto one crystal. Both are inference, not measurement. The weak point is transfer between puzzles: the GA never exchanged material across N, and that is exactly what the post-close improvement exploited. The table trick is specific to one repeated shape; the filter, coarse solve, fine solve ladder transfers to almost any expensive evaluator.

## 2nd: KiRaRe, a large neighbourhood that never allows overlap

KiRaRe (nagiss, terry_u16, c-number) took the opposite design choice to the winner. Their search never visits an infeasible state: any move that collides is rejected. What makes it work is a large neighbourhood move strong enough to escape local minima without overlap, wrapped in two search frameworks. The code is Rust, released as [terry-u16/santa2025](https://github.com/terry-u16/santa2025) with no licence file, so I describe it in my own words and pseudocode instead of quoting it.

**Seed.** Given the current best side for puzzle N, they build a layout with the height fixed 0.01 shorter. In the released [generator](https://github.com/terry-u16/santa2025/blob/d37304c776a81b119ce0bd264ab33984a2be887b/src/one_side/tessellation.rs) this is a periodic block of fewer than 190 trees from two tiling families, plus a free lane 0.5 to 1.8 wide on one side that a beam search of width 1,000 fills tree by tree, followed by annealing.

**The move.** One application has four steps. *Remove* k trees, with k drawn uniformly from 1 up to the smaller of (N+1)/2 and 4, chosen by a breadth-first random walk on a proximity graph so that the hole is compact, around a target point biased towards regions where tree orientations are disordered (and directly at a corner 10 percent of the time). *Loosen*: slightly enlarge the box and run a short annealing that pushes the remaining trees away from the target. *Place*: drop one tree near the target, sample many poses by MCMC, and pick k mutually non-colliding trees from that pool with a clique search. *Tighten*: run standard simulated annealing on the whole layout, minimising the box side.

![Second place large neighbourhood: remove, loosen, re-place, tighten](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-6.webp)

In pseudocode, written from reading [`loose_and_tighten.rs`](https://github.com/terry-u16/santa2025/blob/d37304c776a81b119ce0bd264ab33984a2be887b/src/normal_annealer/loose_and_tighten.rs):

```console
k      = uniform(1 .. min((n+1)//2, 4))
box    = bounding_square(trees)
p      = point where neighbouring orientations disagree (10%: a corner)
drop   = randomised BFS of k trees on the "within 0.05" graph, nearest p first
box    = box * max(margin(n) * sqrt(n_new/n), 1)
rest   = anneal(trees - drop, push hulls away from p, no overlap, stay in box)
pool   = random-walk samples of one tree near p that fit among rest
new    = k mutually non-overlapping trees from pool      # k-clique
return anneal(rest + new, minimise side, n * 100 ms)
```

The margin shrinks with N, from 1.05 to 1.10 up to N=15 down to 1.01 to 1.025 above 150: a large layout needs much less slack to open a hole. "Disordered" is measured with a nematic order parameter, a statistic borrowed from liquid crystals that says how aligned nearby trees are, so the move spends its effort on grain boundaries rather than on the finished crystal.

The annealing is textbook: Gaussian moves of one tree scaled by temperature (step 30T in position), rejection on collision, Metropolis acceptance, geometric cooling from $10^{-3}$ to $10^{-6}$. The code also has a rare move, not in the writeup, that recentres and rotates the whole layout.

**Search frameworks.** The move is "highly hit-or-miss", so beam search keeps K states, expands each with F large-neighbourhood candidates per turn, and keeps the best K after dropping near-duplicates. Similarity is the bottleneck distance between two tree sets, with translations, 90-degree rotations and mirror images treated as equal, checked by testing whether a perfect matching exists under a distance threshold via max-flow. Iterated local search digs deep into one state instead: a kick, a hill-climb of short large-neighbourhood moves until a no-improvement limit, then one long annealing run of N times 100 milliseconds, with an SA-style acceptance at the outer level and occasional resets to the best (probabilistic in the constant-temperature mode). The released defaults are a beam of width 8, depth 10 and 32 neighbours, with a bottleneck deduplication threshold of 0.2; half of the first beam turn can come from N minus 1 and N plus 1. The repository also has point-symmetric annealing variants that the writeup never mentions. Whether the submitted runs used these exact values is not stated.

**Collision detection.** Because every rejected move still costs a collision check, the inner loop is engineered hard. A tree is 12 line segments stored structure-of-arrays in 64-bit floats, with a bounding box per tree and per segment. Checks prune in three stages, tree box against tree box, segment box against tree box, segment box against segment box, and only the survivors get the exact cross-product intersection test, four at a time with AVX2.

![Three collision kernels: AABB pruning, SAT lookup table, Minkowski distance table](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-7.webp)

### Speed, evolution and dead ends

terry_u16's [retrospective slides](https://speakerdeck.com/terryu16/santakonpe2025wan-quan-gong-lue-oqian-ranoshao-kinamasihachi-sugiru) (in Japanese) give throughput on a Ryzen 9 7950X:

| N | 1 thread, iterations/s | 32 threads, iterations/s |
|---|---|---|
| 50 | 6,797,952 | 123,390,208 |
| 100 | 5,920,896 | 110,288,768 |
| 200 | 5,270,784 | 100,830,720 |

Two things stand out. Cost per iteration barely grows with N (a factor of 1.3 from 50 to 200 trees), which is the signature of good bounding-box pruning, and at about 100 million moves a second a single CPU out-proposes many GPU designs. Total compute spend is not published. The repository's 533 commits record the team's best total day by day.

![KiRaRe best total by date, with a steep fall in the last two days](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-17.webp)

The curve flattens at about 68.91 in late January and then drops to 68.801 in roughly two days. The slides give the cause: a tiling that fits the fixed height neatly was found two days before the end, and the new initial solutions alone improved the total by 0.1 or more. That is five times the 0.0196 gap to first place, and it is the closest thing to an ablation this team published.

On the side of failures, nagiss's [DeNA talk](https://www.docswell.com/s/DeNA_Tech/ZX6M7P-2026-02-25-151759) says a Triton GPU annealing kernel written with Codex got reasonably fast but was too hard to tune, 3D-printed trees were too light and slippery to help, and a manual editor had an unclear effect; he says these barely contributed. The team also published a [visualisation notebook](https://www.kaggle.com/code/cnumber/santa-2025-2nd-place) that draws all 200 final layouts.

**Why it worked.** The large neighbourhood does the winner's job by another route: it moves several trees further than any single feasible step could, then lets annealing re-settle them. Seeds for N plus or minus 1, made by adding or removing a tree, kept good structures flowing between puzzles.

**Assessment.** The late jump says the structure of the starting layout mattered more than any refinement of the search: two months of better neighbourhoods brought them to 68.91, one better tiling took 0.1 off. The engineering (collision kernel, clique placement) is what let them exploit that tiling across many N within two days. It transfers well to any problem where feasibility checks are cheap and seeds can be generated by construction.

## 3rd: Jingle bins, three stages and a customised sparrow

Jingle bins (zidmie, group16, khahuras, olehugnivenko, delporterobbe) made 1,208 submissions, partly because their workflow auto-submitted every improvement for a single N from Kaggle notebooks and posted it to Slack. Their writeup is the clearest account of how the score was won in layers.

Before the details, the tool behind three of the top six places. **Sparrow** is an open-source Rust solver for 2D irregular strip packing by Jeroen Gardeyn, Greet Vanden Berghe and Tony Wauters; Gardeyn and Wauters were the team that finished sixth. Its central idea is the same relaxation insight as the winner's, organised as a loop: shrink the container, temporarily allow overlap, and run a separation procedure that moves colliding items to sampled candidate positions, with guided local search raising the weight of persistent collisions until the layout is feasible again. Then shrink again. Strip packing fixes the height and minimises the width. The forks of 3rd and 6th added a true square mode, while 4th and 8th report using it largely unmodified and squaring by other means.

![Sparrow's loop: shrink, separate overlaps with guided local search, shrink again](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-8.webp)

**Stage one, rectangle combination.** They built a library of rectangular bands of trees with many aspect ratios, using lattice generation and vanilla sparrow at different strip heights, then recursively combined rectangles into larger rectangles and squares. Alone, this reached roughly 70.0.

**Stage two, annealing and a push.** They translated a public annealing notebook into multithreaded C++ (a newer teammate used a different public SA notebook, also in C++) and added a post-processing step that simulates shaking a tray: for each push direction and decreasing step size, slide every tree as far as it goes without collision, and keep the result if the bounding square shrank. Combined with the rectangle combiner, roughly 69.50.

![Third place in layers: about 70.0, about 69.50, then 68.813](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-9.webp)

**Stage three, sparrow rebuilt for this puzzle.** A teammate who joined in January extended sparrow with inductive biases. The objective minimises width and height together. It accepts a warm start, so the combiner's outputs became seeds. It enforces 2-way or 4-way symmetry when N is divisible by 2 or 4. A soft orientation penalty pulls trees towards a dominant angle, stronger at the centre than at the edge, with a strength that grows on improvement and decays otherwise. Seeds came from up-sampling (add a random tree, let sparrow fit it in) or down-sampling neighbouring N, kicked by a small global rotation and scale-up; late effort went into tuning, "often guided by visual inspection".

**Code, budget and the shipped loop.** Kha Vo's [team blog](https://voanhkha.github.io/2026/02/05/santa25/) says the team led until about seven days before the close, when KiRaRe jumped past. It also says the public [notebook](https://www.kaggle.com/code/khahuras/code-solution-team-jingle-bins-3rd-place) is only about 40 percent of the system, because it calls a privately customised sparrow and jagua-rs that they offer to share on request. In the [writeup thread](https://www.kaggle.com/competitions/santa-2025/discussion/671181) Gilles Vandewiele states that everything ran on personal laptops and Kaggle notebooks, with no rented compute, and that the C++ annealer was never benchmarked but ran roughly 100 times faster than their Python. The notebook shows the fork's command line: `--mode square`, an adaptive orientation bias that treats free and colliding trees differently (not described in the writeup), and random draws for every run of the bias weight (0.01 to 0.05), the centre boost (6 to 11) and the warm-start downsample scale (1.008 to 1.012). Each attempt gets 20 minutes of exploration and 20 of compression, looping for up to 11.5 hours per Kaggle session, and a result is kept only if it beats the old score by more than $10^{-6}$.

**Why it worked.** Each stage feeds the next a better starting point, and sparrow's separation loop is strong exactly where plain annealing is weak, in moving many trees through overlap. The final 68.813 is about 0.69 below the second stage.

| Cumulative stage | Total score | Change | Source |
|---|---|---|---|
| 1. Rectangle combination | about 70.0 | | writeup |
| 2. Plus C++ annealing and tray shaking | about 69.50 | about 0.50 | writeup |
| 3. Plus customised sparrow | 68.813 | about 0.69 | writeup, leaderboard | They credit AI tools with translating Python prototypes into C++ and editing the Rust codebase.

**Assessment.** The stage scores (about 70.0, 69.50, 68.813) are the only ablation-like evidence, and they are cumulative: the last step also includes a month of extra running time, so 0.69 is an upper bound on what the sparrow changes did alone. Randomising the fork's hyperparameters per run is a cheap substitute for tuning them, well suited to free notebook sessions where each run is independent.

## 4th: bowwowplusa, structure by hand and region transplants

bowwowforeach and montplusa won their first gold with a two-step pipeline and a strong dose of manual work. They note that because every solution was refined repeatedly by several methods, they cannot say which procedure produced which final puzzle.

**Step one, build structure.** They ran sparrow with only one customisation, an initial solution, but restricted its angles: 8 orientations (22.5, 67.5, up to 337.5 degrees), and in the central region only 22.5 and 202.5. That bakes the dimer pair into the search. Sparrow did well for small N but weakened above about N=30, so in parallel they searched for dense regular structures and found a three-row periodic arrangement, improved further by adding trees at its corners, then hand-refined layouts in a custom visualiser with copy-paste, range selection, rotation and reflection. A database of placements, keyed by width and height in 0.01 buckets, grew by composing placements side by side or stacked.

**Step two, region replacement.** Take the best solution for some other N', select the k trees inside a triangle or rectangle near one of its corners, paste them onto a corner of the best solution for N, delete k minus 1, k or k plus 1 of the existing trees in order of overlap area, then resolve overlaps and anneal. A single transplant rarely helps, so they generated around 2,000 candidates, screened them by overlap area, and annealed only the most promising.

![Fourth place region replacement: transplant a corner wedge from another N](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-10.webp)

They published no code, no stage scores and no compute figure, and I found none elsewhere. Unlike the square-mode forks of 3rd and 6th, they ran sparrow as strip packing with minimal customisation.

**Why it worked.** The transplant moves a whole known-good corner structure at once, the same "move many trees coherently" idea as KiRaRe's neighbourhood, but with the replacement drawn from solutions that already proved themselves on another N. Their final file mixes chaotic small-N packings (N=17, 23), three-row periodic bases (N=140, 192, and rotated for N=58, 170), a perfect lattice at N=156, and combinations of patterns (N=59, 111, 153).

**Assessment.** The transplant is the most portable idea in the writeup: it needs only an overlap resolver and a library of good solutions. Its weakness is that it can only recombine structures some other method already found, and with no per-step numbers it is impossible to say how much of 68.852 it earned versus the manual editing.

## 5th: shr, a physics engine written for one shape

oimoio (saharan on GitHub), solo, wrote the most engineering-heavy writeup. The code is C++, published as [saharan/santa-2025](https://github.com/saharan/santa-2025) under the MIT licence, with all 200 best layouts. He concluded that off-the-shelf physics engines fail here for two reasons: they tolerate small overlaps to avoid jitter, and they get stuck when bodies overlap heavily, especially concave ones. So he wrote his own.

**The engine.** A finished solution may not overlap at all: the solver enforces a gap of 4e-7 between trees, small enough not to matter for the score. The writeup says it uses 32-bit floats to double SIMD throughput (in the released code that is the eight-wide contact solver; geometry and state are largely double), a nonlinear Gauss-Seidel solver as in Box2D, position-based dynamics, and a convex decomposition of the tree into four parts plus a core octagon, so trees "never get stuck overlapping". Relaxing a configuration towards a local minimum of overlap energy he calls **diffusion**, since it spreads overlap across neighbours by small translations and rotations. Diffusion can stop with some overlap left, and that leftover is what the annealer minimises.

**The search.** Start feasible, move the walls in, diffuse, then anneal, favouring trees with free space around them. 90 percent of moves pick two or three neighbouring trees from a precomputed group of 8 to 16, freeze everything else as walls, perturb the picked trees with a 16-step hill-climb over position and angle, then diffuse the group; 10 percent perturb 1 to 4 trees in a group and diffuse. When no overlap remains, a better solution has been found. Temperature is handled by **parallel tempering** (10 replicas in modes 1 to 4, 8 to 12 by N in the others, temperatures from 0.1 down to 0.02), which lets the search run indefinitely.

The move screen is the part worth copying. Verbatim from [`Main.cpp`](https://github.com/saharan/santa-2025/blob/bf5c023cc26cf2f1887e6a2816d3902828980180/Main.cpp#L3975-L3993) (MIT, copyright saharan):

```cpp
rep0(iter, 30) {
	w.step(rng);
}
w.step(rng, true);
if (w.error < oldError + tol * 2) {
	// try harder
	rep0(iter, 30) {
		w.step(rng);
	}
	w.step(rng, true);
}

const double maxError = 1.0;

if (w.error > oldError + tol || w.error > maxError) {
	w.restore(before);
	// w.validateErrors();
	return false;
}
```

`w.error` is total overlap, not side length, because the box is fixed during this loop. `tol` is drawn once per move as temperature times minus log of a uniform number, which is the Metropolis rule rewritten as a threshold. Knowing the threshold in advance is what allows screening: after 30 solver steps, a move that is not even within twice the tolerance is abandoned, and only promising ones get 30 more. Replica exchange then swaps whole annealer states between temperatures on the same error value ([`Main.cpp`](https://github.com/saharan/santa-2025/blob/bf5c023cc26cf2f1887e6a2816d3902828980180/Main.cpp#L4356-L4370)).

![Fifth place: custom physics solver plus parallel tempering](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-11.webp)

**Modes and the post-mortem.** Separate modes seed from the N minus 1 or N plus 1 best (insert or delete a tree), improve the current best, or search only symmetric solutions, enforced during the physics solve. An insertion samples 10,000 poses in empty space and tries up to 20 distinct ones. Initial solutions come from annealing the parameters of a tiling of tree pairs, in two modes: mode 0 is denser and less flexible, mode 1 the reverse. His own verdict is frank: using mode 1 for some N "was the biggest cause of the defeat"; mode 0 was better in most cases. His lowest per-puzzle score was N=172, a rare case where mode 1 won. Recomputing from the 200 files in the repository gives a total of 68.87617 and per-puzzle scores of 0.328019 at N=172, 0.329934 at N=156, 0.330222 at N=196, 0.332173 at N=144 and 0.337372 at N=100; he calls the square counts 100, 144 and 196 still far from optimal.

No compute budget or ablation table is published, and the repository has a single commit, so its history cannot be traced.

**Assessment.** A purpose-built solver bought him a solo 5th with 83 submissions, and the post-mortem locates the loss in the seed lattice, not the solver. That agrees with KiRaRe's late jump. Writing a physics engine is the least transferable choice in the top ten; the two-stage screen under a pre-drawn acceptance threshold is the most transferable, and works for any iterative evaluator.

## 6th: sparrow, the authors

The sparrow team (tonywauters, jern97) finished 6th with 68.907 from only 13 submissions. There is no prose writeup: Jeroen Gardeyn's [forum post](https://www.kaggle.com/competitions/santa-2025/discussion/671593) after the close says both the 3rd and 4th place finishers "used sparrow as a crucial part of their workflow", that some adaptations surpassed the authors' own results, and that a short writeup would follow, and I found none. What does exist is the team's working repository, [JeroenGar/santa_2025](https://github.com/JeroenGar/santa_2025), with no README but with the code, angle presets, CI configuration, a score history in the commit messages and the final CSV. Its vendored sparrow carries the MPL-2.0 licence.

**What they changed.** They added a square-container problem type to jagua-rs. Strip shrinking became square shrinking: cut the square once vertically and once horizontally, pull everything beyond each cut inwards by the amount the side shrinks, then let the separator resolve the collisions that creates. From [`separator.rs`](https://github.com/JeroenGar/santa_2025/blob/a51820c12026530ffc9e6727b1572d8a5b202d34/sparrow/src/optimizer/separator.rs#L221-L250), abridged to the core lines:

```rust
let delta = new_dimension - self.prob.square_dimension();

//shift all items right of the split position
let items_to_shift_left = self.prob.layout.placed_items.iter()
    .filter(|(_, pi)| pi.shape.centroid().0 > split_pox_x)
    .map(|(k, pi)| (k, pi.d_transf))
    .collect_vec();

for (pik, dtransf) in items_to_shift_left {
    let existing_transf = dtransf.compose();
    let new_transf = existing_transf.translate((delta, 0.0));
    self.move_item(pik, new_transf.decompose());
}
```

`delta` is negative when shrinking. The filter picks trees by centroid, the translation moves them left, and a second block (same shape, on the y coordinate) moves the upper trees down. No split position means the middle of the square.

![Square shrinking: two cuts, two shifts, then overlap separation](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-19.webp)

**Angles and budget.** Continuous rotation was replaced by fixed lists: four angles 90 degrees apart starting at 66.35, pairs such as 17 and 197, and 45-degree families around 23.65, with mixed instances giving half the trees two angles and half more. The repository runs benchmarks as GitHub Actions jobs on a choice of 5950X to 9975WX machines, 20 runs of 1,800 seconds by default, a compute farm built from CI. A second compression binary and a Rust annealing post-processor (50 million iterations by default) finish each solution.

![The sparrow team's preset angle sets](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-20.webp)

**Evolution.** The commit messages give the team's solution bank over time.

![Sparrow team score history, then the lower submitted file](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-18.webp)

The bank fell from 70.364 on December 7 to 69.096 at the final push. The submitted file in the same repository totals 68.907, better on 193 of the 200 puzzles and never worse, with most of the gain at large N (about 0.05 in each 50-tree band above N=50, 0.06 above 150, against 0.023 for N from 11 to 50). The repository does not record what produced that last 0.19, so I do not attribute it. Messages along the way credit a change of base angle (January 8), always compressing after a warm start (January 9), two compression phases (January 12) and a patch script (January 19), with small steps after each.

The [sparrow paper](https://arxiv.org/abs/2509.13329) describes the general solver (compared on density against earlier nesting methods, for example 89.66 percent against 88.21 on SHIRTS) but has no component ablation tables and does not mention Santa 2025, and the [upstream repository](https://github.com/JeroenGar/sparrow) is the general strip-packing tool, not this fork.

**Assessment.** Being the authors of the best general solver was worth 6th place, 0.126 behind a winner that knew only one shape. The paper itself says sparrow has no mechanism to repeat a good local cluster, which is exactly what a one-polygon lattice problem rewards. The square-shrink trick is small and clean, and applies to any separation-based packer with a fixed aspect ratio.

## 7th: hiyodori411

No writeup, and I found no code, blog or slides either, so nothing is known about the method beyond 68.999 from 82 submissions.

## 8th: Lucien de Rubempre, freeze a core and let spyrrow fill the rest

Solo, with two 128-thread machines running spyrrow (a Python wrapper around sparrow, unmodified) around the clock on two queues, a 24-thread machine running annealing on everything they produced, and a laptop driving a web interface to view, compare, select, rotate and delete trees.

**The idea.** Design tile patterns by density, aspect ratio, angle and base shape, use them as starting points, and then choose a subset of trees with low local density to remove and refill. The key tool takes a selected group of trees and computes its exact outer profile, so the whole group becomes one polygon that spyrrow packs around. Alpha shapes gave unsatisfying outlines, so he wrote his own profile evaluator. The result is packings with a tiled core and loose trees around the periphery. Export between N and N plus or minus a few trees changed the starting tiling.

![Eighth place: a tiled core becomes one outline, spyrrow fills around it](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-12.webp)

His [forum notes](https://www.kaggle.com/competitions/santa-2025/discussion/651661) from early December add the other half: large N wanted regular patterns, small N wanted irregular placements found by his own annealer, and his biggest gains then came from taking the N=156 lattice, removing trees and annealing. In an [earlier thread](https://www.kaggle.com/competitions/santa-2025/discussion/651069) N=156 at 0.3302 was still his floor. The writeup gives no parameters, runtimes or stage scores.

**Why it worked.** Sparrow degrades as item count grows (the 13th-place team puts the limit near 50 objects). Turning a 150-tree core into one item shrinks the problem to what the solver is good at. He also observed that spyrrow's outputs vary a lot between runs, so running many is how you catch the occasional excellent outlier.

**Assessment.** This is a throughput strategy with a human in the loop: unmodified tools, 280 threads and a viewer. It bought 69.060, within 0.01 of two solver forks, which says the outline-freezing trick recovers much of what a fork would. It depends on large hardware and many hours of manual selection, so it transfers less cheaply than it looks.

## 9th: redblackbst, exploit that every item is identical

redblackbst made 16 submissions and wrote the most technical extension of sparrow, in Rust. The theme: sparrow is a general nesting solver, but here all items are the same polygon, so precompute everything.

**Collision severity from a lookup table.** Decompose the tree into 4 convex parts (tiers and trunk). Collect the roughly 8 unique edge normals. For each of 4,096 relative-angle bins, precompute the projection interval of each part onto each axis. At runtime, a separating-axis test needs only a shift by the translation and a min-max comparison; the penetration deficit on the best axis is the severity, aggregated over part pairs (the plain sum worked best). Bounding-box rejects run first at tree and part level.

**Low-discrepancy seeds.** Random seeds produce clumps and holes that make the first shrink create deep entanglement. Instead, draw Owen-scrambled Sobol points, keep a point only if it is at least twice the tree's bounding radius plus a margin from every accepted centre (hard-core thinning), and pick each angle from the third coordinate; if the trees do not fit, grow the square and retry.

**Motif mining.** The sparrow paper itself notes that the solver "lacks a mechanism to repeat" good local clusters. So he histograms each tree's relative transform to its nearest neighbours, in the anchor tree's own frame, quantised in position and angle, keeps the most frequent bins, and injects them as candidate moves: place tree i at anchor j plus a frequent motif.

![Ninth place motif mining: histogram of neighbour offsets becomes proposals](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-13.webp)

In the [writeup thread](https://www.kaggle.com/competitions/santa-2025/discussion/671117) he says he moved to sparrow only two weeks before the deadline, after a reinforcement-learning attempt with poor results, adapted the separating-axis kernel from that environment, and barely completed one full sweep of all N.

**Why it worked.** The lookup table attacks geometry cost and motif mining attacks a general solver's need to rediscover the dimer everywhere; the Sobol seeding targets the deep entanglement of the first shrink. No per-component numbers are given, only that the plain sum beat other aggregations and that the seeding improved early convergence.

**Assessment.** 69.073 from 16 submissions and two weeks is the best result per unit of effort in the top ten that I can document. Motif mining is the general idea worth keeping: harvest the sub-structures the search already got right and offer them back as moves. Untuned and single-sweep, it likely had headroom left, though that cannot be tested.

## 10th: Full Spectrum

No Kaggle writeup, but there are two public traces. Kaizaburo Chubachi (zaburo) wrote under the sparrow author's [forum post](https://www.kaggle.com/competitions/santa-2025/discussion/671593) that the team used sparrow as the core of its solution and that he had used it since the first day. A [Ricoh interview](https://jp.ricoh.com/news/stories/articles/kaggle-gold-medal) with Daisuke Maeda (I match him to the daisukemaeda3 on the roster by name and rank) says he started solo, joined the team fairly late, and that members developed methods separately, then compared and merged their best layouts with shared tooling, using AI heavily for literature and code. A [company award note](https://jp.ricoh.com/technology/ai/award/20260526) adds only that small N rewarded per-puzzle optimisation speed and large N efficient base patterns. Neither gives parameters or numbers.

**Assessment.** It confirms that sparrow was at least in the toolchain of 3rd, 4th, 6th, 8th, 9th and 10th, and that merging independently built solution banks remained worth real places.

## The shared trick: build N from its neighbours

One idea appears in more top writeups than any other, and it is easiest to see with real numbers. Puzzles N and N plus 1 are almost the same problem, so a strong N packing is a strong seed for its neighbours. The 2nd, 3rd, 4th, 5th, 8th, 11th, 12th, 13th and 19th writeups all describe some form of it.

treehopper (19th) gives a worked example. Take the N=182 solution, side 7.7497. Scale all centres by 1.0356, which loosens the packing to side 8.0259. Put the 183rd tree on top of the bottom-right-most tree and let sparrow's exploration phase resolve the overlap; after 70 seconds the side is 7.9237. A public annealer then compresses it to 7.7792, a puzzle score of 7.7792 squared over 183, about 0.3307. treehopper reports this gave their best packing for most N above 60.

![N plus 1 from N, worked: 7.7497 to 8.0259 to 7.9237 to 7.7792](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-14.webp)

mtmr_s1 (11th) calls the same move grand-canonical basin hopping and reports it took them from "69.30x to 69.10x".

**Assessment.** Neighbour seeding is cheap, needs no new machinery and compounds, because an improvement at one N propagates to the next. Its risk is that a whole range of N inherits one structure and one mistake, which is why the teams that used it well also kept independent from-scratch runs. In the winner's case it was barely used inside the GA, and a competitor improved his file through exactly this move.

## Ranks 11 to 20

**mtmr_s1 (11th, 69.106)** used soft-constraint annealing at a fixed box, raising the overlap penalty weight instead of lowering a temperature, an NPT-ensemble polisher to reach legal states, tournament selection over thousands of runs, and basin hopping from N plus or minus 1. Compute was two 72-core C4A machines on Google Cloud plus two 80-core Ampere A1 machines on Oracle Cloud, under USD 2,000 in total. Every line of code was written by the Codex CLI. Merging public solutions added about 0.01.

**Santa AI Chaotic Elves (12th, 69.131)** combined annealing with a memetic algorithm and heavy spyrrow use: for large N, the lattice block becomes one concave hull that spyrrow packs around, then the lattice is restored and annealed. An "aspect ratio perturbation" stretches a square solution to 0.9 to 1.1 aspect ratio and back to escape local minima. They found the densest lattice by minimising the product of perpendicular translation vectors.

**The Tree Musketeers (13th, 69.142)** grid-searched and polished 2-tree rectangular tilings (0.310709 area per tree at 9.750144 degrees), treated the tiled block as one object because sparrow weakens past about 50 items, modified sparrow for squares, warm starts and cluster disruptions, and ran a C++ "Billiard" perturbation method from the packing literature that typically gained about 0.2 percent in side over sparrow.

**Ganfear (14th, 69.224, solo, 9 submissions)** found the densest dimer lattice by differential evolution (about 0.3044 area per tree), seeded from many lattice variants with a frozen core, and ran annealing tournaments at a fixed side in Python with numba: an energy of squared overlap area plus wall penetration, and a critical temperature he tuned by watching videos of the runs. A 16-core desktop reached about 69.43; about USD 200 of AWS brought it to about 69.22. A JAX GPU rasterised approach failed.

**One Musketeer & klog (15th, 69.227)** wrote up the klog half: a square tiling as one object, sparrow for the extra trees, then a public annealing notebook.

**treehopper (19th, 69.261)** is the recipe above, multi-started over seeds and scale factors.

Merry Vibing (16th), CYGAR (17th), Ben G (18th) and 中本會 + uta_ccc (20th) posted no writeup.

**Assessment of this band.** Three techniques recur and are worth separating. Penalty-weight annealing (11th) is the winner's infeasibility idea on CPUs, and its under USD 2,000 bill shows it works without a GPU at the price of a gap of about 0.33 to first. Treating a tiled block as one object (12th, 13th, 15th) is the cheapest way to keep a general nester inside the size range where it is strong, but it freezes the interface between core and edge. A better lattice found by numerical optimisation (14th) buys density for large N only, and Ganfear's own numbers (69.43 on a desktop, 69.22 after about USD 200 of cloud time) show how much the remainder depends on compute.

## The long tail, grouped by approach

Below the top 20 there are 16 more writeups linked from the leaderboard and 5 more forum posts with a method. One sentence each.

**Sparrow-based.** Cassius Thunderrock (107th) forked sparrow and its geometry library jagua-rs into a published square-packing version, used CMA-ES to choose a two-angle orientation for N from 120 to 130, and reports 67 of 200 puzzles improved over the public baseline, the largest at N=33 (0.369347 to 0.360861). Maxim Lunitsin (68th) raised sparrow's sampling budgets and fixed a growing share of trees to two opposite angles. optuna (71st) made sparrow minimise the larger side and ran it on 8 machines, about 3 days per pass. sasa_leaf (89th) dropped his own annealer for spyrrow, which beat the public baseline by about 0.001. Santa knows math (125th) tuned a layout solver's parameters with a genetic algorithm. yukiya's nyleve (152nd, forum post) pre-stitched two trees at the stem into one polygon so sparrow handled fewer items, 23 trees as 21 items. A HS's andres137 (69th, forum post) ran a C++ annealer at about 10.56 million iterations per second on 24 CPUs for 10 days and argued asymmetric packings beat symmetric ones below N=60.

**Custom annealing and local search.** East Santa (31st) ran a memetic GA with SA and tried GPU collision checks, finding larger populations gave only "logarithmic-like gains". Yaofei Li and Jingxiang Cheng (277th) ran a greedy annealer plus backward removal of boundary trees from N=200 down to 2.

**Lattice and boxing tricks.** Let me solo her!'s sacuscreed (72nd, forum post) stacked four copies of a D by d lattice rectangle, each rotated 90 degrees, into a (D+d) square with a (D minus d) square hole in the middle to fill. shr's earlier forum thread (664824) listed symmetric small-N packings that looked optimal, for example N=14 at 0.369537, and later withdrew that guess for N=22 and N=24.

**Exact methods.** Rob Pratt (146th) formulated a mixed-integer program: given a candidate set of tree poses, choose exactly N with binary variables, forbid conflicting pairs with `z_i + z_j <= 1`, and minimise the side, with the box constraints written as indicator or big-M constraints; it is exact only over the fixed candidate set. Serhii H. & Santa ClaudeOpus (66th, "Opus Magnum") derived closed-form optima for N=1 to 4 by solving trigonometric inequalities in Wolfram Alpha, the N=4 case assuming equal spans, and claims packings better than the winner's for N=1 to 8, 10 to 13 and 156; a pure-lattice cut alone scored 72.835. Claude Opus 4.5 wrote the code, on one Mac.

**Ensembling public solutions.** John Mitchell (80th) blended public datasets with his own sparrow runs (a 70.3770 public set plus his 70.2667 gave 70.1524) and notes a public-only blend would have placed 99th. Tree Cuts (206th) auto-merged short parallel runs of public code. cangdeli_whu (251st) started late from public code, adding symmetry for small even N. JamshaidSohail (279th) ran 14 seeds of the public bbox3 optimiser and kept the best per N. Xuan Zhang (290th) picked the best per N across 6 public files, then polished. JasoOKA (325th) was knocked to 430th by a public 70.25 notebook released two hours before the deadline and recovered with a per-N "Frankenstein" ensemble enforcing that the side never decreases as N grows.

**Tooling.** paru acharya (928th) built a drag-and-rotate packing sandbox; oostg0t's second forum post links his sparrow and jagua-rs forks.

In the last week a thread titled "Please stop sharing public solutions" drew 37 votes; the 80th, 290th and 325th writeups describe the leaderboard shifting under public drops.

**Assessment of the long tail.** The groups rank by how much they changed the search space. Sparrow forks and restricted angles add structure and pay off most. Hand-written annealers without overlap or large moves plateau. Lattice and boxing constructions are strong only at particular N. Exact integer programming is optimal only over the poses someone already proposed, so it is a selector, not a generator. Ensembling adds nothing new to the pool of ideas, but because the score is a sum of 200 independent puzzles it is always worth doing last.

## The technique matrix

Thirteen top-20 teams wrote up their methods. The matrix records what each writeup reports, filled where the technique is described, empty where it is not, and a question mark where the text is ambiguous.

![Technique matrix: 13 top-20 teams against 9 techniques](/imgs/blogs/kaggle-santa-2025-christmas-tree-packing-solutions-15.webp)

The matrix predates the wider source sweep and counts Kaggle writeups only, so the sparrow team's repository and Full Spectrum's statements are not in it. Recounted from the cells: lattice seeds 11 of 13, annealing 10, neighbour-N seeding 9, sparrow 8, an in-house overlap-penalty solver 5 (1st, 5th, 9th, 11th, 14th), symmetry 4, LLM-written code 4 (1st, 3rd, 11th, 13th), a visual editor 2, a GPU 1, the winner. Neither of the top two used sparrow.

## Lessons, and what carries over to Santa 2026

**Allow infeasibility, then project.** The winner's relaxation, shr's diffusion, sparrow's separation and mtmr_s1's penalty-weight annealing are four implementations of one idea: search in a space that includes overlapping states, with a smooth cost that pulls back to feasibility. KiRaRe is the exception that proves the cost of the alternative: staying feasible required a destroy-and-repair move, clique search and three-stage collision pruning to move as far.

**Precompute what never changes.** One shape means every pairwise geometric quantity is a function of three numbers, relative x, y and angle. The winner tabulated separation distance; redblackbst tabulated separating-axis projections over 4,096 angles. A table turned the most expensive operation into a memory read.

**Split the problem by regime.** Interior and edge, small N and large N, are different problems. Freezing a crystal core and searching only the coastline appears in the 1st, 8th, 12th, 13th, 14th and 15th writeups.

**Move coherent groups.** Region transplants (4th), the destroy-loosen-place-tighten move (2nd), crossover (1st) and N from N plus or minus 1 (9 of 13) all move many trees at once in a way a single-tree perturbation cannot.

**Measure diversity up to symmetry.** Both top teams deduplicated with a matching-based distance that treats translations, 90-degree rotations and mirror images as identical; without it a beam or population collapses to one solution.

**Santa 2026 is still running.** The current Santa, the Elf Calculator, asks for the shortest arithmetic programs and closes on January 28, 2027; there are no winners or writeups yet, so nothing here is evidence about what will win it. But it is a discrete cousin of this problem, close to the classic study of **addition chains**, the shortest sequence of additions that builds a target number from 1, which Knuth treats in *The Art of Computer Programming*, Volume 2, section 4.6.3. The parallels I would test first: a regular construction (the binary method of repeated doubling) with search spent only on the irregular part; seeding the answer for n from n minus 1 and nearby targets, as nine teams did here; destroy-and-repair on program windows; and exhaustive search for the small cases. The [Santa 2024 post](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions) covers the iterated local search side of the same craft, and [NeuroGolf 2026](/blog/machine-learning/learn-from-kaggle/kaggle-neurogolf-2026-solutions) the "shortest artefact" side.

## References

Ranks and scores come from the Kaggle leaderboard API; method claims come from the sources in each row.

**Competition**

- [Santa 2025, Christmas Tree Packing Challenge: overview](https://www.kaggle.com/competitions/santa-2025)
- [Evaluation and submission format](https://www.kaggle.com/competitions/santa-2025/overview/evaluation)
- [Metric notebook](https://www.kaggle.com/code/metric/santa-2025-metric)
- [Getting Started notebook](https://www.kaggle.com/code/inversion/santa-2025-getting-started)
- [Host: There was still room! (68.691 ensemble)](https://www.kaggle.com/competitions/santa-2025/discussion/671057)
- [Host: competition recap](https://www.kaggle.com/competitions/santa-2025/discussion/671729)
- [Please stop sharing public solutions](https://www.kaggle.com/competitions/santa-2025/discussion/670298)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Jeroen Cottaar | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/1st-place-genetic-algorithm-and-gpu-relaxation) · [discussion](https://www.kaggle.com/competitions/santa-2025/discussion/672465) · [solution preview](https://www.kaggle.com/competitions/santa-2025/discussion/671058) | [repo](https://github.com/jcottaar/packing) · [full branch](https://github.com/jcottaar/packing/tree/full) · [notebook](https://www.kaggle.com/code/jeroencottaar/santa-2025-1st-place-solution) |  |
| 2nd | KiRaRe | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/2nd-place-simulated-annealing-iterated-local-sea) · [discussion](https://www.kaggle.com/competitions/santa-2025/discussion/672750) | [repo](https://github.com/terry-u16/santa2025) · [notebook](https://www.kaggle.com/code/cnumber/santa-2025-2nd-place) | [slides](https://speakerdeck.com/terryu16/santakonpe2025wan-quan-gong-lue-oqian-ranoshao-kinamasihachi-sugiru) · [DeNA talk](https://www.docswell.com/s/DeNA_Tech/ZX6M7P-2026-02-25-151759) |
| 3rd | Jingle bins | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/third-place-solution-a-customized-sparrow-algorit) · [discussion](https://www.kaggle.com/competitions/santa-2025/discussion/671181) | [notebook](https://www.kaggle.com/code/khahuras/code-solution-team-jingle-bins-3rd-place) | [team blog](https://voanhkha.github.io/2026/02/05/santa25/) |
| 4th | bowwowplusa | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/4th-place-hybrid-packing-with-sparrow-manual-str) · [discussion](https://www.kaggle.com/competitions/santa-2025/discussion/671515) |  |  |
| 5th | shr | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa-2025-5th-place-solution) · [discussion](https://www.kaggle.com/competitions/santa-2025/discussion/672466) | [repo](https://github.com/saharan/santa-2025) |  |
| 6th | sparrow | [forum note](https://www.kaggle.com/competitions/santa-2025/discussion/671593) | [repo](https://github.com/JeroenGar/santa_2025) |  |
| 7th | hiyodori411 | no writeup |  |  |
| 8th | Lucien de Rubempre | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa25-8th-place) · [discussion](https://www.kaggle.com/competitions/santa-2025/discussion/671139) · [notes](https://www.kaggle.com/competitions/santa-2025/discussion/651661) · [notes 2](https://www.kaggle.com/competitions/santa-2025/discussion/651069) |  |  |
| 9th | redblackbst | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/exploiting-homogeneity-in-feasibility-driven-polyg) · [discussion](https://www.kaggle.com/competitions/santa-2025/discussion/671117) |  |  |
| 10th | Full Spectrum | no writeup |  | [Ricoh interview](https://jp.ricoh.com/news/stories/articles/kaggle-gold-medal) · [Ricoh award note](https://jp.ricoh.com/technology/ai/award/20260526) |
| 11th | mtmr_s1 | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/11th-place-solution) |  |  |
| 12th | Santa AI Chaotic Elves | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa25-12th-place) |  |  |
| 13th | The Tree Musketeers | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/13th-place-santa25-billiard-customized-sparrow) |  |  |
| 14th | Ganfear | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa25-14th-place-custom-simulated-annealing) |  |  |
| 15th | One Musketeer & klog | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa25-15th-place) |  |  |
| 19th | treehopper | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/loosen-up-add-a-tree-and-let-sparrow-explore) |  |  |
| 31st | East Santa | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/east-team-solution) |  |  |
| 66th | Serhii H. & Santa ClaudeOpus | [Opus Magnum](https://www.kaggle.com/competitions/santa-2025/writeups/opus-magnum) |  |  |
| 68th | Maxim Lunitsin | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa2025-69th-place-funny-number) |  |  |
| 69th | A HS (andres137) | [asymmetric solutions thread](https://www.kaggle.com/competitions/santa-2025/discussion/666880) |  |  |
| 71st | optuna | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/71st-solution) |  |  |
| 72nd | Let me solo her! (sacuscreed) | [Boxing Boxes](https://www.kaggle.com/competitions/santa-2025/discussion/671082) |  |  |
| 80th | John Mitchell | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/outrunning-the-tide-of-public-shares) |  |  |
| 89th | sasa_leaf | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa-2025-89th-place-review) |  |  |
| 107th | Cassius Thunderrock | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/sparrow-for-square-packing-108th-place-solution) · [repos post](https://www.kaggle.com/competitions/santa-2025/discussion/671137) |  |  |
| 125th | Santa knows math | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa-2025-competition-silver-126th-solution-hybr) |  |  |
| 146th | Rob Pratt | [Mixed Integer Linear Programming](https://www.kaggle.com/competitions/santa-2025/writeups/mixed-integer-linear-programming) |  |  |
| 152nd | yukiya (nyleve) | [Making sparrow work with fewer items](https://www.kaggle.com/competitions/santa-2025/discussion/671495) |  |  |
| 206th | Tree Cuts | [Merge Often](https://www.kaggle.com/competitions/santa-2025/writeups/merge-often) |  |  |
| 251st | cangdeli_whu | [Competition Review](https://www.kaggle.com/competitions/santa-2025/writeups/competition-review) |  |  |
| 277th | Yaofei Li and Jingxiang Cheng | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/newbie1) |  |  |
| 279th | JamshaidSohail | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/281-place-solution-making-me-kaggle-expert) |  |  |
| 290th | Xuan Zhang | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/santa-2025-290th) |  |  |
| 325th | JasoOKA | [writeup](https://www.kaggle.com/competitions/santa-2025/writeups/327th-place-solution-ensemble-and-c-sat-optimiz) |  |  |
| 928th | paru acharya | [Tree Packing Sandbox](https://www.kaggle.com/competitions/santa-2025/writeups/tree-packing-softwaregame) |  |  |

**Code and earlier work**

- [1st place notebook, repository copy](https://github.com/jcottaar/packing/blob/3067f59304b6dfb931970232b3bb32289e6d01c7/santa-2025-1st-place-solution.ipynb)
- [pack_ga3.py](https://github.com/jcottaar/packing/blob/3067f59304b6dfb931970232b3bb32289e6d01c7/core/pack_ga3.py#L1517-L1541)
- [pack_cuda_lut.py](https://github.com/jcottaar/packing/blob/3067f59304b6dfb931970232b3bb32289e6d01c7/core/pack_cuda_lut.py#L312-L339)
- [tessellation.rs](https://github.com/terry-u16/santa2025/blob/d37304c776a81b119ce0bd264ab33984a2be887b/src/one_side/tessellation.rs)
- [loose_and_tighten.rs](https://github.com/terry-u16/santa2025/blob/d37304c776a81b119ce0bd264ab33984a2be887b/src/normal_annealer/loose_and_tighten.rs)
- [Main.cpp, move screen](https://github.com/saharan/santa-2025/blob/bf5c023cc26cf2f1887e6a2816d3902828980180/Main.cpp#L3975-L3993)
- [Main.cpp, replica swap](https://github.com/saharan/santa-2025/blob/bf5c023cc26cf2f1887e6a2816d3902828980180/Main.cpp#L4356-L4370)
- [separator.rs](https://github.com/JeroenGar/santa_2025/blob/a51820c12026530ffc9e6727b1572d8a5b202d34/sparrow/src/optimizer/separator.rs#L221-L250)
- [sparrow upstream](https://github.com/JeroenGar/sparrow)
- [Square-packing sparrow fork](https://github.com/0STG0T/sparrow-santa2025)
- [shr: symmetric solutions thread](https://www.kaggle.com/competitions/santa-2025/discussion/664824)

**Papers**

- [sparrow: reboot of 2D nesting research (Gardeyn et al., 2025)](https://arxiv.org/abs/2509.13329)
- Knuth, D. E. *The Art of Computer Programming, Volume 2*, section 4.6.3, "Evaluation of Powers" (addition chains)

**Related posts on this blog**

- [Santa 2024 deep-dive](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2024-perplexity-puzzle-solutions)
- [Santa 2021 deep-dive](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2021-merry-movie-montage-solutions)
- [Santa 2023 deep-dive](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2023-polytope-permutation-puzzle-solutions)
- [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions)
- [NeuroGolf 2026](/blog/machine-learning/learn-from-kaggle/kaggle-neurogolf-2026-solutions)
