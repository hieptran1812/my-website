# Santa 2025 - Christmas Tree Packing Challenge: writeup enumeration

- Slug: `santa-2025` (competition id 119106, forum id 9181143). Post: `kaggle-santa-2025-christmas-tree-packing-solutions`.
- Facts (GetCompetition + Rules/Evaluation pages, pulled 2026-12-07): 2025-11-17 to 2026-01-30 23:59 UTC; 3,357 teams, 3,806 competitors, 103,202 submissions (host recap adds 10,875 registrations, 109 countries); USD 50,000 (12k / 10k / 10k / 8k + Rudolph Prize 10k for longest time at #1); 100 subs/day; max team 5; metric sum over N=1..200 of s_N^2/N; no overlaps; -100 <= x,y <= 100.
- Leaderboard from `LeaderboardService/GetLeaderboard` 2026-12-07. Board is 100% public: public rank = private rank for all top-30 teams (checked). Medals: 16 gold, 151 silver, 168 bronze. Rank 100 = 70.14115, rank 1000 = 70.79156, median = 72.98386.
- Writeups: 29 teams have a `solutionWriteUpUrl` in the API. Forum (180 topics total, all paged) adds 6 more solution-bearing posts without an API link (sparrow team note, Boxing Boxes, nyleve, oostg0t repos, two mid-competition symmetry threads) plus the host's 68.691 ensemble note. **35 solution sources, all covered in the post.**

## Top-20 table

| Priv rank | Team | Members | Score | Subs | Writeup | Approach (one line) |
|---|---|---|---|---|---|---|
| 1 | Jeroen Cottaar | jeroencottaar | 68.781235119300 | 45 | 672465 (+ preview 671058) | Island GA + CUDA LBFGS overlap relaxation with Minkowski LUT; 180-degree symmetry; tessellated dimer seeds |
| 2 | KiRaRe | nagiss, terry16u, cnumber | 68.800801749630 | 187 | 672750 | Rust: periodic fixed-height seed, destroy-loosen-place-tighten LNS inside beam search + ILS, AVX2 AABB-pruned collisions |
| 3 | Jingle bins | zidmie, group16, khahuras, olehugnivenko, delporterobbe | 68.813069638446 | 1208 | 671181 | Rectangle combination (~70.0) + C++ SA/push (~69.50) + heavily modified sparrow (square objective, warm start, symmetry, orientation bias) |
| 4 | bowwowplusa | bowwowforeach, montplusa | 68.852414532646 | 162 | 671515 | Sparrow with 8 allowed angles + three-row periodic manual structures + (w,h) bucket DB composition + corner region replacement from other N |
| 5 | shr | oimoio | 68.876417057311 | 83 | 672466 | C++ custom PBD physics "diffusion" + parallel-tempering SA, tiled-pair seeds (mode 0/1), N+-1 propagation, symmetry mode |
| 6 | sparrow | tonywauters, jern97 | 68.907045657149 | 13 | no writeup (forum note 671593: sparrow authors, core of their solution; promised write-up not posted) | sparrow |
| 7 | hiyodori411 | hiyodori411sekirei | 68.999296423781 | 82 | no writeup | - |
| 8 | Lucien de Rubempre | lucienderubempre | 69.059824148111 | 290 | 671139 | Designed tile patterns + spyrrow fills around exact outline of a frozen subset + queued SA; web GUI; 2x128-thread + 24-thread machines |
| 9 | redblackbst | redblackbst | 69.073355753126 | 16 | 671117 | Sparrow extension: SAT LUT severity kernel (4 convex parts, 4096 angle bins), Sobol + hard-core thinning seeds, motif mining |
| 10 | Full Spectrum | zaburo, ku0807, kjoonha, milkcoffeen, daisukemaeda3 | 69.075413525542 | 343 | no writeup | - |
| 11 | mtmr_s1 | mtmrs1 | 69.106265661872 | 170 | 671134 | Soft-constraint SA annealing the penalty weight; NPT polisher; grand-canonical basin hopping from N+-1; all code by Codex CLI |
| 12 | Santa AI Chaotic Elves | jiweiliu, yiheng, egortrushin, tonylica | 69.131026324361 | 2713 | 671060 | SA + memetic; lattice block as concave hull for spyrrow; aspect-ratio perturbation |
| 13 | The Tree Musketeers | solverworld, danielphalen, yuchen2066, veniaminnelin | 69.142423145228 | 240 | 671210 | Grid-searched 2-tree tilings; modified sparrow; C++ Billiard perturbation (~0.2% side) |
| 14 | Ganfear | ganfear | 69.223723990980 | 9 | 671688 | DE-found dimer lattice (~0.3044 area/tree); Python+numba SA tournaments; ~69.43 on 16 cores, ~69.22 after USD 200 AWS |
| 15 | One Musketeer & klog | itswin, mhrzmmhrzm | 69.226581795290 | 237 | 671182 | Tiling as one object + sparrow edge + public SA notebook |
| 16 | Merry Vibing | albartrose, kirill0212, webmaking, cody11null, trudih | 69.235255216843 | 464 | no writeup | - |
| 17 | CYGAR | chris62, raresbarbantan, yukiohkawa, gabrielbjg, alvaroborras | 69.239946916192 | 135 | no writeup | - |
| 18 | Ben G | bengle | 69.243700231889 | 34 | no writeup | - |
| 19 | treehopper | vineetkreddy | 69.261489686240 | 76 | 671151 | N-1 scaled x1.03 + extra tree, sparrow exploration, public SA compression |
| 20 | 中本會 + uta_ccc | mzgc33, komori3, ochaheaven, utaccc | 69.263312394338 | 202 | no writeup | - |

## Writeups below 20 (API-linked)

31 East Santa 671080; 66 Serhii H. & Santa ClaudeOpus 671773; 68 Maxim Lunitsin 671570; 71 optuna 671987; 80 John Mitchell 671433; 89 sasa_leaf 671397; 107 Cassius Thunderrock 671517 (+ repos 671137); 125 Santa knows math 671150; 146 Rob Pratt 671075 (MILP); 206 Tree Cuts 671429; 251 cangdeli_whu 671476; 277 Yaofei Li | Jingxiang Cheng 671393; 279 JamshaidSohail 671146; 290 Xuan Zhang 671931; 325 JasoOKA 671417; 928 paru acharya 671187.

## Forum-only solution posts

671082 Boxing Boxes (sacuscreed, rank 72); 671495 stitched two-tree items for sparrow (nyleve, team yukiya rank 152); 666880 asymmetric beats symmetric for N<60 (andres137, team A HS rank 69); 664824 symmetric near-optimal small N (oimoio, 5th); 671057 host ensemble 68.691.
