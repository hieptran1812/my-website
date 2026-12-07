---
title: "Kaggle Santa 2024: the top 20 teams, an LLM as the objective, and a 13-way tie"
date: "2026-10-31"
publishDate: "2026-10-31"
description: "A synthesis of the top-20 writeups from Santa 2024, the Perplexity Permutation Puzzle: why every finisher treated Gemma 2 9B as a frozen cost function and won with iterated local search, simulated annealing and cheap surrogate filters, how two alphabetical blocks cracked the 100-word row, and why 13 teams tied at the optimum and were ranked by the calendar."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "combinatorial-optimization", "local-search", "simulated-annealing", "perplexity", "gemma", "surrogate-models"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 23
---

> **TL;DR.** Santa 2024 (November 21, 2024 to January 31, 2025, 1,514 teams) handed out six bags of Christmas words and asked for the ordering of each bag that a frozen Gemma 2 9B found least surprising. The score was the mean perplexity of the six sequences. Nobody trained a model. Every team with a writeup treated the LLM as an expensive black-box cost function and the puzzle as an asymmetric travelling salesman problem over words, and won with classical search: iterated local search (1st, 2nd, 4th), simulated annealing (11 of 14 teams with a source), and at the top a cheap learned filter that kept nine in ten candidates away from Gemma. **13 teams finished at exactly 246.81784**, the optimum as far as anyone ever found. The public leaderboard ordered them by submission time. Hamiltonians did it by December 14, 48 days before the close. **The lesson:** when an LLM is the objective, the craft is optimisation, and the first thing to optimise is the cost of asking the LLM.

![Lever strip with Test-time compute lit: search against a frozen Gemma 2 9B scorer](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-1.webp)

The strip above is the series frame from the [orientation post](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work). Here the LLM is not the thing you build; it is the judge, and the lit lever is test-time compute in its purest form: how many orderings you can get Gemma to score, and how cleverly you choose them. [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions) sits in the same lane. The other combinatorial Santa puzzles have their own deep-dives: [Santa 2021](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2021-merry-movie-montage-solutions) (shortest strings covering all permutations), [Santa 2023](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2023-polytope-permutation-puzzle-solutions) (fewest moves on twisty puzzles) and [Santa 2025](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2025-christmas-tree-packing-solutions) (packing trees into the smallest box).

## The task in 60 seconds

Kaggle's annual Santa puzzle was, in 2024, built around a language model. The data was six rows of Christmas words, with ids 0 to 5, of 10, 20, 20, 30, 50 and 100 words. For each row you submitted a permutation of its words. The bags held words like "reindeer", "sleigh", "magi" and plenty of function words ("the", "of", "and"); some repeated.

![Budget card: own GPUs with no runtime limit, scoring on Kaggle T4, six rows, 100% public leaderboard](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-18.webp)

The budget card is the inverse of a normal Kaggle LLM competition: no hidden test, no notebook clock. Optimisation ran on participants' own hardware for as long as they liked; only scoring ran on Kaggle T4s. The prize pool was USD 50,000: 12k, 10k, 10k and 8k for places 1 to 4, plus a 10k **Rudolph Prize** for the team that held 1st place longest. No primary source we found names its winner; the dates make Hamiltonians likely, but that is unverified.

![The six rows drawn to scale, with the number of orderings and the best final perplexity of each](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-3.webp)

The figure shows why the rows are not equally hard. Row id0 has ${10! = 3{,}628{,}800}$ orderings: a public "Brute forcing" thread (simjeg) showed it can be enumerated outright. Row id1 already has ${20! \approx 2.4 \times 10^{18}}$, and id5 has ${100! \approx 9.3 \times 10^{157}}$. Ids 0 to 2 were solved early by essentially everyone; the board was decided on id3 and id5.

## The metric, worked on a toy

The score of one sequence is its perplexity under Gemma 2 9B, and the leaderboard number is the plain mean of the six perplexities. Lower is better.

$$
\mathrm{PPL}(s) = \exp\!\Big(\frac{1}{T}\sum_{t=1}^{T} -\log p_\theta(x_t \mid x_{\lt t})\Big),
\qquad
\text{score} = \frac{1}{6}\sum_{i=0}^{5} \mathrm{PPL}(s_i)
$$

Here $x_1, \dots, x_T$ are the tokens of the sequence, $p_\theta$ is the frozen Gemma, and $T$ is the token count. Perplexity is the geometric mean of ${1/p}$: how many equally likely choices the model felt it faced, on average.

![Two orderings of four words: per-token loss columns drawn to scale, perplexity 7.07 against 56.23](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-4.webp)

The toy uses made-up probabilities, one token per word. "Reindeer pulled the sleigh" gets per-token probabilities 0.02, 0.10, 0.50 and 0.40, a mean loss of 1.956 and a perplexity of 7.07. "Sleigh the pulled reindeer" gets 0.01, 0.05, 0.01 and 0.02, a mean loss of 4.030 and a perplexity of 56.23. Same words, eight times the score. Notice the side note in the figure: a token's loss depends only on the words before it. Two teams built on that fact, as we will see.

```python
# Illustrative toy: the Santa 2024 score with made-up token probabilities.
import math

def perplexity(token_probs):
    nll = [-math.log(p) for p in token_probs]      # loss of each token
    return math.exp(sum(nll) / len(nll))           # exp(mean loss)

a = perplexity([0.02, 0.10, 0.50, 0.40])   # "reindeer pulled the sleigh"
b = perplexity([0.01, 0.05, 0.01, 0.02])   # "sleigh the pulled reindeer"
print(f"ordering A: {a:6.2f}   ordering B: {b:6.2f}")

# The leaderboard score is the plain mean of six perplexities.
best = [469.77, 424.38, 298.93, 191.73, 67.54, 28.52]   # per-id optima
print(f"mean of the six optima: {sum(best) / 6:.2f}")
# One id5 basin step (28.574555 -> 28.529695) moves the mean by:
print(f"id5 step on the leaderboard: {(28.574555 - 28.529695) / 6:.5f}")
```

```console
ordering A:   7.07   ordering B:  56.23
mean of the six optima: 246.81
id5 step on the leaderboard: 0.00748
```

The per-id optima come from 4th place's table; their mean, 246.81, matches the final 246.81784 within rounding. The last line matters: the 100-word row has the lowest perplexity, so a whole basin of improvement on it moves the mean by less than a hundredth, while the short, high-perplexity rows dominate the absolute number and decide nothing.

Kaggle staff revised the metric three times in the first week (batch-size dependence, then label-shift and boundary-token fixes), and c-number, later on the 1st-place team, showed that inserting about 83 spaces between words drove perplexity absurdly low before it was patched. Batch-dependent numerics are an old enemy, covered in [sampling numerics and batch invariance](/blog/machine-learning/inference-engineering/sampling-numerics-determinism-and-batch-invariance).

## What made it hard

**The oracle is expensive.** Every candidate costs a forward pass of a 9-billion-parameter model. Throughput was the first battleground; Chris Deotte's thread on batching correctly was among the most-voted: right-pad, mask the pads in the loss, or the label shift silently drops `<bos>`. See [static batching and the padding tax](/blog/machine-learning/inference-engineering/static-batching-and-the-padding-tax). A later thread reported about 20% more throughput on an A6000 from `attn_implementation="sdpa"`.

**The landscape is full of deep traps.** id3 had a famous basin at 197.5; the optimum, 191.73, sat behind a different first word. id5 had basins at about 32, 30.x, 28.57 and 28.52, each a structurally different arrangement.

**Scoring hardware drifts.** 2nd place saw near-ties flip between a T4 and an RTX 4090.

## The top-20 scorecard

The leaderboard is 100% public, so no team moved between public and private. Ranks 1 to 13 share 246.81784 and are in submission-time order.

| Rank | Team | Score | Key idea | Source |
|---|---|---|---|---|
| 1 | Hamiltonians | 246.81784 | ILS, thresholded DFS, ConvNet filter | [writeup](https://www.kaggle.com/competitions/santa-2024/discussion/560560) |
| 2 | Word Salad | 246.81784 | ILS, restricted k-opt, shuffle kicks | [overview](https://www.kaggle.com/competitions/santa-2024/discussion/560540) |
| 3 | SantaMizers | 246.81784 | SA, adaptive operators, three-block seed | [writeup](https://www.kaggle.com/competitions/santa-2024/discussion/560620) |
| 4 | Santa Master | 246.81784 | Beam re-insertion, structured space | [writeup](https://www.kaggle.com/competitions/santa-2024/discussion/560536) |
| 5 | Moș Noël | 246.81784 | Batched threshold accepting | [CPMP part](https://www.kaggle.com/competitions/santa-2024/discussion/560597) |
| 6 | Santa Seekers | 246.81784 | Insertion SA, LSTM ranker | [Shun](https://www.kaggle.com/competitions/santa-2024/discussion/560625) |
| 7 | Miner2024 | 246.81784 | ILS around SA, bigram cost matrix | [writeup](https://www.kaggle.com/competitions/santa-2024/discussion/561091) |
| 8 | KS | 246.81784 | unknown | no writeup |
| 9 | Fu Ryo | 246.81784 | GA with EAX crossover | [writeup](https://www.kaggle.com/competitions/santa-2024/discussion/560601) |
| 10 | B.A.G.E.L. | 246.81784 | Plain SA, two-block seed | [writeup](https://www.kaggle.com/competitions/santa-2024/discussion/560531) |
| 11 | Ryota | 246.81784 | Insertion SA, "magi" first | [writeup](https://www.kaggle.com/competitions/santa-2024/discussion/560542) |
| 12 | juvenjiang | 246.81784 | unknown | no writeup |
| 13 | Honke Santa Master | 246.81784 | SA + GA + threshold ILS | [writeup](https://www.kaggle.com/competitions/santa-2024/discussion/560683) |
| 14 | adakoda | 246.82532 | unknown | no writeup |
| 15 | Rist Santa | 246.86686 | unknown | no writeup |
| 16 | Santa Magister | 246.88339 | SA in block-alphabetical spaces | [member post](https://www.kaggle.com/competitions/santa-2024/discussion/560713) |
| 17 | just team | 246.88339 | SA from a public notebook | [member post](https://www.kaggle.com/competitions/santa-2024/discussion/560770) |
| 18 | BeerMind + Denden + Gilles | 246.88983 | SA with GA elite mixing | [member post](https://www.kaggle.com/competitions/santa-2024/discussion/560550) |
| 19 | bono | 246.89181 | unknown | no writeup |
| 20 | zBere | 246.92798 | unknown | no writeup |

Rank 13's name is Japanese for "the original Santa Master".

![Thirteen tied teams placed by last-submission date, and the gaps above the optimum for ranks 14 to 20](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-6.webp)

The only shake-up was the calendar. The top panel places each tied team at its last-submission date, an upper bound on when it reached the optimum (the tie is broken by the scoring submission, which is why 5th, last active January 30, ranks above earlier finishers). Hamiltonians' last submission is December 14, 23 days into a 71-day competition; nagiss turned his GPU off once equal scores lined up. Ranks 5 to 13 last submitted between January 19 and 30. In the bottom panel, 14th sits at +0.00748, and ${0.00748 \times 6 = 0.0449}$, the gap between id5 at 28.574555 and at 28.529695: one id5 basin from a tie. Which rows ranks 15 to 20 missed is not stated anywhere we found.

## The top-20 landscape

![Top-20 technique matrix: 14 of 20 teams left a writeup, 15 techniques](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-5.webp)

Filled means used, outlined means not used or rejected, "?" means the writeup is silent; every count below is recounted from the cells.

**Table stakes.** Every team with a source treated the puzzle as an asymmetric TSP over words with Gemma as the cost oracle, and every finisher used local search, not a trained generator. 11 of 14 used remove-and-reinsert moves, 11 of 14 block moves or k-opt without reversal, and 10 of 14 seeded id4 or id5 with a stopwords-first or alphabetical structure. 7 of 14 report batched GPU scoring and 6 of 14 a score cache; the rest are silent, not opposed.

**The engine split.** 11 of 14 ran simulated annealing (SA) as the main engine. The three that did not, 1st, 2nd and 4th, ran iterated local search (ILS); 5 of 14 used ILS in total (7th and 13th wrapped it around SA). 3rd won with SA, so this is not "ILS beat SA", but the most methodical searches got there earliest. Within the tie the separator was **time to optimum**: the early teams had either a general search strong enough to find structure unaided (1st, 5th, 6th) or an analytic read of the structure (4th). From 10th down, teams mostly cracked id5 only after a public notebook revealed the two-block shape.

| Question | One side | Other side |
|---|---|---|
| Swap moves | Hurt, rarely accepted (6th Shun, 11th) | One of only two moves kept (10th) |
| Many operators or few | Diverse operators mattered (6th Yuki, 3rd) | Complex neighbourhoods burn compute (10th) |
| Simulated annealing | "Not methodical enough" (2nd) | Main engine of most of the tie |
| Genetic algorithms | Failed, no good crossover (2nd) | Worked with EAX (9th) and for 13th |
| Beam search | No non-myopic evaluation (2nd) | Core of re-insertion (4th) |
| Surrogate architecture | ConvNet for locality (1st) | LSTM; transformers did worse (6th) |

## The winning solution: Hamiltonians

Hamiltonians were kibuna, nagiss and c-number; their code is in [Lgeu/santa2024](https://github.com/Lgeu/santa2024). Three parts: an ILS outer loop, a thresholded depth-first local search, and a small network that decides which neighbours deserve a Gemma call.

![Hamiltonians pipeline: kick, thresholded DFS local search, a ConvNet funnel that passes fewer than 1 in 10 neighbours to Gemma](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-19.webp)

### The outer loop: iterated local search

ILS is simple: run local search to a local minimum, perturb the best solution a little (a "kick"), search again, keep the result if it beats the best. A random restart throws away everything you know; a kick does not.

<figure class="blog-anim">
<svg viewBox="0 0 760 330" role="img" aria-label="Iterated local search on a one-dimensional perplexity landscape: a ball descends into a basin, gets kicked over a ridge, descends into a deeper basin, is kicked back into the same basin once with no gain, then kicked again into the deepest basin; a dashed best-so-far line steps down at each improvement" style="width:100%;height:auto;max-width:760px">
<style>
.i1-land{fill:none;stroke:var(--text-secondary,#6b7280);stroke-width:2.5}
.i1-ax{font:500 13px ui-sans-serif,system-ui;fill:var(--text-secondary,#6b7280)}
.i1-lbl{font:600 14px ui-sans-serif,system-ui;fill:var(--text-primary,#1f2937);opacity:0}
.i1-ball{fill:var(--accent,#6366f1)}
.i1-best{stroke:var(--accent,#6366f1);stroke-width:1.5;stroke-dasharray:6 5;opacity:.7}
.i1-btxt{font:500 12px ui-sans-serif,system-ui;fill:var(--accent,#6366f1)}
@keyframes i1-move{0.0%{transform:translate(70px,65px)} 2.1%{transform:translate(87px,69px)} 4.3%{transform:translate(104px,78px)} 6.4%{transform:translate(120px,97px)} 8.6%{transform:translate(137px,127px)} 10.7%{transform:translate(154px,156px)} 12.9%{transform:translate(171px,169px)} 15.0%{transform:translate(192px,117px)} 17.1%{transform:translate(214px,80px)} 19.3%{transform:translate(236px,58px)} 21.4%{transform:translate(257px,52px)} 23.6%{transform:translate(278px,62px)} 25.7%{transform:translate(300px,87px)} 27.9%{transform:translate(314px,102px)} 30.0%{transform:translate(329px,123px)} 32.1%{transform:translate(343px,150px)} 34.3%{transform:translate(357px,181px)} 36.4%{transform:translate(372px,206px)} 38.6%{transform:translate(386px,216px)} 40.7%{transform:translate(396px,168px)} 42.9%{transform:translate(406px,133px)} 45.0%{transform:translate(416px,112px)} 47.1%{transform:translate(425px,105px)} 49.3%{transform:translate(435px,110px)} 51.4%{transform:translate(445px,129px)} 53.6%{transform:translate(435px,144px)} 55.7%{transform:translate(425px,162px)} 57.9%{transform:translate(416px,181px)} 60.0%{transform:translate(406px,199px)} 62.1%{transform:translate(396px,211px)} 64.3%{transform:translate(386px,216px)} 66.4%{transform:translate(408px,157px)} 68.6%{transform:translate(431px,115px)} 70.7%{transform:translate(453px,89px)} 72.9%{transform:translate(475px,81px)} 75.0%{transform:translate(498px,89px)} 77.1%{transform:translate(520px,113px)} 79.3%{transform:translate(534px,130px)} 81.4%{transform:translate(547px,156px)} 83.6%{transform:translate(560px,189px)} 85.7%{transform:translate(574px,226px)} 87.9%{transform:translate(588px,256px)} 90.0%{transform:translate(601px,267px)} 100%{transform:translate(601px,267px)}}
.i1-anim{animation:i1-move 16s ease-in-out infinite}
@keyframes i1-bestk{0%,12.9%{transform:translateY(178px)}13.0%,38.6%{transform:translateY(178px)}38.7%,90.0%{transform:translateY(225px)}90.1%,100%{transform:translateY(276px)}}
.i1-bmove{animation:i1-bestk 16s steps(1,end) infinite}
@keyframes i1-l1k{0%,-0.1%{opacity:0}0%,18.9%{opacity:1}19.0%,100%{opacity:0}}
.i1-l1{animation:i1-l1k 16s linear infinite}
@keyframes i1-l2k{0%,18.799999999999997%{opacity:0}18.9%,34.6%{opacity:1}34.7%,100%{opacity:0}}
.i1-l2{animation:i1-l2k 16s linear infinite}
@keyframes i1-l3k{0%,34.5%{opacity:0}34.6%,50.6%{opacity:1}50.7%,100%{opacity:0}}
.i1-l3{animation:i1-l3k 16s linear infinite}
@keyframes i1-l4k{0%,50.5%{opacity:0}50.6%,72.6%{opacity:1}72.69999999999999%,100%{opacity:0}}
.i1-l4{animation:i1-l4k 16s linear infinite}
@keyframes i1-l5k{0%,77.9%{opacity:0}78.0%,100%{opacity:1}100.1%,100%{opacity:0}}
.i1-l5{animation:i1-l5k 16s linear infinite}
@media (prefers-reduced-motion:reduce){.i1-anim,.i1-bmove,.i1-lbl{animation:none}.i1-lbl{opacity:1}.i1-l1,.i1-l2,.i1-l3,.i1-l4{opacity:0}.i1-anim{transform:translate(601px,267px)}.i1-bmove{transform:translateY(276px)}}
</style>
<text class="i1-ax" x="14" y="24">perplexity (lower is better)</text>
<text class="i1-ax" x="560" y="322">orderings of the word bag</text>
<path class="i1-land" d="M40,70.0 L48,70.9 L56,71.8 L64,72.8 L72,74.0 L80,75.7 L88,78.2 L96,82.0 L104,87.5 L112,95.2 L120,105.6 L128,118.6 L136,133.3 L144,148.4 L152,162.2 L160,172.4 L168,177.6 L176,176.9 L184,170.6 L192,160.0 L200,146.9 L208,133.3 L216,120.9 L224,110.6 L232,102.7 L240,96.8 L248,92.4 L256,88.9 L264,86.4 L272,85.2 L280,85.7 L288,88.4 L296,93.2 L304,99.8 L312,108.2 L320,118.5 L328,130.7 L336,145.2 L344,161.6 L352,178.8 L360,195.4 L368,209.7 L376,219.8 L384,224.4 L392,222.9 L400,215.7 L408,203.9 L416,189.3 L424,173.7 L432,158.7 L440,145.4 L448,134.5 L456,125.7 L464,118.9 L472,113.6 L480,109.7 L488,107.7 L496,107.9 L504,110.4 L512,115.3 L520,122.4 L528,131.7 L536,143.4 L544,158.2 L552,176.1 L560,196.8 L568,219.0 L576,240.4 L584,258.6 L592,271.1 L600,276.0 L608,272.7 L616,261.8 L624,245.2 L632,225.4 L640,204.9 L648,186.0 L656,170.1 L664,157.8 L672,149.0 L680,143.3 L688,140.0 L696,138.3 L704,137.8 L712,137.8 L720,138.3"/>
<g class="i1-bmove"><line class="i1-best" x1="40" y1="0" x2="720" y2="0"/><text class="i1-btxt" x="660" y="-6">best so far</text></g>
<circle class="i1-ball i1-anim" cx="0" cy="0" r="9"/>
<text class="i1-lbl i1-l1" x="131" y="206.05308084521874">descend to a local minimum</text>
<text class="i1-lbl i1-l2" x="215" y="98.05308084521874">kick: shuffle a few words</text>
<text class="i1-lbl i1-l3" x="346" y="252.55195362159117">descend: better, keep it</text>
<text class="i1-lbl i1-l4" x="300" y="129.55195362159117">kick lands back in the same basin: no gain</text>
<text class="i1-lbl i1-l5" x="521" y="304.03487305136423">kick, descend: new best</text>
</svg>
<figcaption>Iterated local search, the engine of 1st, 2nd and 4th place: descend until no move helps, kick the best solution a little, descend again, keep the result only if it beats the best so far. A kick is small enough to stay near good solutions and big enough to leave the current basin.</figcaption>
</figure>

Hamiltonians' loop runs from the best solution, three times per round: kick, then local search, keep if better. They used two kicks: swap two random words, or remove a random contiguous segment and re-insert each removed word at a random position.

### The inner loop: depth-first search with a threshold

Their local search looks at neighbours made by taking a small number of words out and inserting them elsewhere. If a neighbour improves on the best, take it and restart. If it does not, but its score is below a threshold, recurse into it and look at its neighbours. The threshold is about ${1.1 \times}$ the best at shallow depth and the best itself deeper down. So the search can walk through a slightly worse ordering to reach an improvement, which plain descent never does.

### The trick: a 1.3M-parameter filter in front of Gemma

The decisive idea is economic. A network of about 1.3 million parameters, roughly 1/5000 of Gemma 2 9B, screens every neighbour, and fewer than one in ten gets an exact Gemma score. nagiss added in the comments that it is **a ConvNet inspired by SE-ResNet, not a transformer**, because "how nearby words are arranged seemed to be more important than their global relationships". It is trained **online during the search**, "in a manner similar to reinforcement learning", on the Gemma scores the search generates anyway; pretraining turned out to be unnecessary.

This is the surrogate-model pattern applied to an LLM oracle: a cheap learned proxy ranks, the expensive truth decides. In the toy below, the stand-in "LLM" adds a three-word term to pair costs, and the surrogate sees only the pair costs. Every mode gets the same budget of 60,000 oracle calls.

```python
# Illustrative toy, not any team's code. A stand-in "LLM" scores an ordering
# of 30 words; we compare four ways of spending the same oracle budget.
import math, random

N, BUDGET = 30, 60_000
rng = random.Random(0)
# Asymmetric pair costs plus a weaker three-word term, so the landscape has
# real local minima (a pure pair model would be an easy ATSP).
pair = [[rng.uniform(0.2, 4.0) for _ in range(N)] for _ in range(N)]
tri = {(a, b, c): rng.uniform(-0.6, 0.6)
       for a in range(N) for b in range(N) for c in range(N)}

calls = 0
def ppl(order):                      # the expensive oracle
    global calls; calls += 1
    nll = [pair[a][b] for a, b in zip(order, order[1:])]
    nll += [tri[t] for t in zip(order, order[1:], order[2:])]
    return math.exp(sum(nll) / (N - 1))

def insertion_neighbours(order):     # take one word out, put it back elsewhere
    for i in range(N):
        rest = order[:i] + order[i + 1:]
        for j in range(N):
            if j != i:
                yield rest[:j] + [order[i]] + rest[j:]

def cheap(order):                    # surrogate: pair costs only, no oracle call
    return sum(pair[a][b] for a, b in zip(order, order[1:]))

def descend(order, score, filt=False):  # first-improvement local search
    improved = True
    while improved and calls < BUDGET:
        improved = False
        nbs = list(insertion_neighbours(order))
        if filt:                     # oracle sees only the surrogate's top 10%
            nbs = sorted(nbs, key=cheap)[:len(nbs) // 10]
        for nb in nbs:
            s = ppl(nb)
            if s < score:
                order, score, improved = nb, s, True
                break
            if calls >= BUDGET:
                break
    return order, score

def kick(order, r):                  # shuffle a random 4-word window
    i = r.randrange(N - 3)
    window = order[i:i + 4]; r.shuffle(window)
    return order[:i] + window + order[i + 4:]

def run(mode, seed):
    global calls; calls = 0
    r = random.Random(seed)
    start = list(range(N)); r.shuffle(start)
    best, best_s = start, ppl(start)
    if mode == "random":
        while calls < BUDGET:
            cand = list(range(N)); r.shuffle(cand)
            s = ppl(cand)
            if s < best_s: best, best_s = cand, s
        return best_s
    filt = mode == "ils+filter"
    best, best_s = descend(best, best_s, filt)
    while calls < BUDGET:
        if mode == "restart":        # forget everything, start again
            cand = list(range(N)); r.shuffle(cand)
        else:                        # ILS: perturb the best, not from scratch
            cand = kick(best, r)
        cand, s = descend(cand, ppl(cand), filt)
        if s < best_s: best, best_s = cand, s
    return best_s

for mode in ("random", "restart", "ils", "ils+filter"):
    scores = [run(mode, seed) for seed in range(10)]
    print(f"{mode:10s} median best PPL {sorted(scores)[5]:6.3f}  "
          f"worst {max(scores):6.3f}  best {min(scores):6.3f}")
```

```console
random     median best PPL  3.497  worst  3.674  best  3.228
restart    median best PPL  1.449  worst  1.540  best  1.395
ils        median best PPL  1.431  worst  1.472  best  1.315
ils+filter median best PPL  1.280  worst  1.363  best  1.243
```

Random sampling is hopeless, as 2nd place found with 14 million random id5 orderings (best about 500). ILS beats restarted local search modestly; the filter is the big jump, because the same 60,000 oracle calls are spent only on promising neighbours, and its worst run (1.363) beats plain ILS's median (1.431). That is Hamiltonians' advantage: not a cleverer walk, the same walk with ten times the legs.

## Places 2 to 10 in depth

### 2nd: Word Salad, local search as a TSP engineer builds it

![Restricted k-opt: a short run of at most five words moves, long runs stay put, reversals are banned](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-9.webp)

**What.** zaburo, solverworld and danielphalen framed the puzzle as a TSP: a neighbourhood to descend, a kick to leave local minima. danielphalen's neighbourhoods: reinsert one word, move a phrase, swap two phrases. zaburo's restricted k-opt caps the *moving* run but not the stationary ones: k=3 with at most 5 moving words, and k=4 with 1. **Why it fit.** Reversals are banned because a left-to-right model punishes a flipped run, and solverworld measured that delete-and-insert disturbs perplexity less than arbitrary swaps: small moves keep most of the context each token sees. **How.** One full restricted neighbourhood of id5 took about 18 minutes on an RTX 4090. The decisive kick shuffled a random run of 5 or 10 words; id5 was seeded from their ids 1, 3 and 4 solutions. solverworld's priority-queue search found id2's 298.9 within 24 hours on a 4090. Best solutions and their neighbours were re-scored on a Kaggle T4. **What it bought.** Pinning the last word, testing each word in that slot, escaped id3's 197.5 trap and the team left the competition's best list of negative results (below).

### 3rd: SantaMizers, simulated annealing with an adaptive toolbox

![Three sorted blocks as the seed, and operator weights that grow for whichever move is working](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-10.webp)

**What.** siavrez, yuanzhezhou, asalhi and yyyu54 titled their writeup "Sorted stopwords, Sorted verbs, and Sorted Other words are all you need!" Two SA engines did the search; the seed did the rest. **Why it fit.** The basins of ids 3 to 5 are structural, and annealing rarely walks from one structure to another, so the start picks the basin. Their best seed for ids 3, 4 and especially 5 was the three sorted blocks, though its initial score is not the lowest. **How.** Engine one has 12 operators (swaps, reversals, remove-insert, rotations, shifts, block moves) with **adaptive weights**: the best operator's weight is multiplied by 1.2, the others by 0.9 to 1.0 by relative score, then all are renormalised. It accepts ties with the best to drift across plateaus. Engine two adds about 15 block operators, **cyclic cooling** and top-k parallel paths. **What it bought.** Engine one was best on ids 0 to 4 and reached 30.x on id5; engine two reached 28.5x on id5.

### 4th: Santa Master, structure first

![id5 basin ladder: about 500 random, about 50 free SA, about 32 one block, 28.574555 two blocks, 28.529695 with "and" moved out](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-7.webp)

**What.** onodera and daiwakun turned observations of the oracle into a smaller search space. **How.** daiwakun's ILS deletes N random words, re-inserts them by beam search, then runs local moves. Plain, it stalled at 198.93 on id3, 74.33 on id4 and 36.58 on id5. **Why it fit.** Three findings rebuilt the space. A few words lengthen the run of well-predicted tokens when placed first; with "magi" first, id3's optimum fell in about three hours. Function words grouped at the start lower loss: id4's optimum is exactly function words then content words, which shrinks 50! orderings to ${14! \times 36!}$, a factor of about ${9.4 \times 10^{11}}$. For id5, two alphabetical content runs reached 28.574555. **What it bought.** id4's 67.54 in 6 hours, and the last id5 step: removing "and" from the function block gave 28.529695. Each rung of the ladder is a change of search space, not a better optimiser.

### 5th: Moș Noël, annealing as a GPU batch

![Many chains per batch; a falling bar decides who survives; laggards are replaced by a crossover with the best](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-11.webp)

**What.** In CPMP's part, simulated annealing becomes **threshold accepting**: accept a new ordering if it is below a global bound that is lowered from time to time, instead of the exp(-delta/T) test; "as effective and more efficient". **How.** It runs **multi-point**: N chains in parallel, N being the largest batch the metric fits (104 for id5 on an A100). Each round modifies every chain, scores all of them in one batch, keeps those within a margin of the best and replaces the others by a crossover with the best, to keep diverse paths alive. Moves come from the asymmetric-TSP literature: k-opt with up to about 10 segments, remove-insert of a random subset or a contiguous run, and "double root and stem" ejection chains. **Why it fit, and what it bought.** A batch costs about one forward pass of wall time, so 104 chains cost little more than one. From a random shuffle it found the best score more than half the time on every row but id3, which needed teammate Horea's word grouping.

![Early positions dominate raw perplexity; normalising each position by its running average flattens it](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-12.webp)

CPMP's most original idea is **discounted perplexity**. Changes near the start move the score far more than changes at the end, so an annealer drifts to editing the tail, where moves look cheap. Horea restricted moves to a prefix; CPMP normalised each position's logit by its running average, so early and late moves became equally likely to be accepted.

### 6th: Santa Seekers, insertion moves and a learned ranker

![10k to 100k candidate moves, an LSTM ranks them, Gemma scores only the top 100 or so](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-13.webp)

**What.** The team posted as individuals. Shun Fukuda ran SA on every row with two moves: insert one word, or insert a run of 2 to 5 consecutive words. Swaps were rarely accepted. **How.** chris62 trained a per-row **LSTM "mini-net"** on word embeddings that predicts the score within about 2 points on id5: generate 10k to 100k moves, rank them, score the top 100 or so with Gemma. **Why it fit.** Like 1st place's ConvNet, it spends the expensive oracle only where it matters. It generalised poorly outside the basin it was trained on, so he retrained it whenever the score jumped. **What it bought.** About 100 times faster search: all six optima in a couple of days on one RTX 3090. On id5, teammate Yuki's 30.5 solution revealed a two-segment alphabetical split; fixing parts and re-annealing reached 28.5.

### 7th: Miner2024, a bigram cost matrix as the filter

![An excerpt of the 102 by 102 word-to-word cost grid; a candidate's cost is the sum along its path](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-14.webp)

**What.** max2020, solo, learned metaheuristics during the competition and wrapped ILS around a batched SA. **How.** Moves are insertion of a block, swap of two blocks and a local shuffle (up to about 1M precomputed neighbours). Each step scores 1,000 to 5,000 sampled candidates in one batch and takes the best; if none improves, one of the top 10 with SA probability. **Why it fit.** Perplexity behaves roughly like a TSP over word-to-word edges, so he kept a 102 by 102 edge matrix (100 words plus bos and eos): edges seen in about 20 recorded local optima start at 47, others at 100, and each edge later becomes the mean perplexity of all good solutions containing it. **What it bought.** Ranking a million candidates by summed edge cost takes a few hundred milliseconds; keeping five-sixths of each batch by edge cost plus one-sixth at random gave about 100 times the search efficiency.

### 8th: KS

No writeup found. A solo entry with 11 submissions, the fewest in the tie.

### 9th: Fu Ryo, the genetic algorithm that worked

![Parents A and B over the same words; an AB-cycle of alternating edges; the child takes that cycle's edges](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-15.webp)

**What.** fujiwararyo ran a **genetic algorithm with Edge Assembly Crossover** (GA-EAX for the asymmetric TSP, Nagata and Soler 2012) on all six rows; ids 0 to 2 were already finished by the initial SA. **How.** Children are built by EAX ("EAX-1AB": pick one AB-cycle, a loop of alternating parent-A and parent-B edges, and swap it into A), then improved by local search and SA; a child replaces a nearby parent if it beats it. **Why it fit.** EAX passes on *edges*, which is what perplexity mostly prices, not positions. And because perplexity is computed from logits, each parent's stored logits give a rough cost of placing one word after another, which guided edge choices when repairing children. **What it bought.** The optimum on every row; id5 used a [stop words][sorted group A][sorted group B] seed with moves that shift words between groups. Other crossovers barely worked, which squares with 2nd place's "GA failed, no good crossover".

### 10th: B.A.G.E.L., plain annealing and the right seed

![Two id5 seeds, one stuck near 48 and one reaching 28.5, and the three SA temperature regimes](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-16.webp)

**What.** In egortrushin's account, the team (titericz, deeper, lucienderubempre, egortrushin, nlztrk) used only SA, and at the end only two moves: swap two words, and extract and reinsert one word. **Why it fit.** The seed decides the basin. Stopwords plus one alphabetical block sits at about 48 on id5 and cannot reach gold; building on woosungyoon's public two-block notebook, the final seed was [stopwords without "and"] + [sorted block 1] + ["and and and"] + [sorted block 2] with a random split. **How.** Three SA regimes set by hyperparameters and watched through the acceptance rate: hot exploration from an unoptimised start, a warm-up reheat to escape the current minimum, and cold exploration around it. **What it bought.** 28.5 on id5 and a place in the tie.

## Ranks 11 to 20

**Ryota (11th)** started from a public 250.10105 submission with ids 0 to 2 already optimal and spent a rented A100 (one GPU for 5 days, then three) on ids 3 to 5, with SA and an insertion family: random, distance-weighted (target position $j$ with probability proportional to ${1/|i-j|}$), alphabetical and variable-length.

![id3: with a free first word SA ends at 197.5; with "magi" locked first it reaches 191.73](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-17.webp)

Fixing "magi" first escaped id3's 197.5 trap to 191.7, the cheapest escape in the competition: 6 of 14 teams with a source pinned a first or last word. On id5, two alphabetical blocks beat one, three and four (28.57), and keeping "card game" and "wrapping paper" together gave 28.52.

**Honke Santa Master (13th)**, a university team, combined SA with a restart cut-off, a GA seeded with diverse local optima (id3 from 195.0 to 191.7), and yukari17's ILS with exhaustive neighbourhoods, threshold accepting and a tabu rule (never pass the same score twice), which took id5 from 31.5 to 28.8. Their last step came 25.5 hours before the deadline, after a public two-block notebook.

**Santa Magister (16th)** shows the trap in structure search: johnmichaelwu's free SA converged to about 50 on id5, block-alphabetical spaces did better, and three blocks beat two at an intermediate stage, so they stayed there (best 28.92). Teammate woosungyoon's alphabetical-block notebook, posted after what the forum called an accidental disclosure, is what 10th, 13th and 18th cite as their id5 unlock. **just team (17th)** reached id3's optimum with SA modelled on a public notebook and a hashed cache. **BeerMind + Denden + Gilles (18th)** mixed elite solutions with a GA inside SA, kept diverse by edit distance; they were 8th a week before the end.

**No writeup found:** KS (8th), juvenjiang (12th), adakoda (14th), Rist Santa (15th), bono (19th) and zBere (20th).

## Below the top 20

Five more teams published, so **19 teams' writeups were found (14 in the top 20, 5 below), all covered here.** **Irene (22nd)** ran batched SA with a top-N candidate pool and a SqliteDict cache, built id4's seed by beam search from every two-word start, and merged two different 31.x id5 solutions by splicing fragments, reaching about 30.0. **to the the the (23rd)**, in TanakaAI's part, ran long SA with fixed positions (the first 10 and last 4 words of id4 once it dropped below 70), then small window and n-gram searches. **bsmelbs (36th)** used parallel tempering across SA instances. Further down, **Santa is Here (140th)** took bronze by sorting id5 alphabetically and re-running a public notebook 10 to 20 times on Colab and Kaggle GPUs (only id5 improved, to 30.988), and **Lyubomir Klyambarski (783rd)** shared an evolutionary-algorithm notebook.

## What the forum taught everyone

With a fully public score, the forum mattered more here than anywhere in the series. simjeg showed that 10! is enumerable and 20! is not, and his "Quantum Santa" thread relaxed permutations into doubly stochastic matrices trained with REINFORCE, original and unused by any winner. Giba showed alphabetical order is a strong prior for the 100-word bag. In mid-January ONODERA posted the per-row target scores. Maksim Sinitsyn's "Publishing top solution is dangerous" named the mechanism behind the tie: a public board plus shared optimal files flattens it. Gold and the optimum were the same score.

## What did not work

Beyond the dead ends already named above (swaps, one or three id5 blocks, generic crossover, cross-basin surrogates):

- **SA and late-acceptance hill climbing** as the main engine (2nd): not methodical enough.
- **Branch and bound** (2nd). Prefix losses are exact, since later words never change earlier token losses, and one forward pass gives the next-word loss for every candidate, a 100-times saving on id5. The bound was still too loose to prune.
- **Beam search without a non-myopic evaluation** (2nd), **multi-armed bandits**, and **14 million random id5 orderings** (best about 500) (2nd).
- **Gradient relaxations** (Sinkhorn permutation matrices trained by KL, iterated ATSP on the logit matrix) and **MCTS plus RL** (5th).
- **Optuna over per-word priorities**, fine for 10 words only, and **phrase merging**, which risks excluding the optimum (18th).
- **Free SA on id5 from scratch**, about 50 (16th), and **logistic-only or linear-only temperature schedules** (16th; the max of the two worked).

## Lessons that transfer

1. **An LLM can be a frozen objective, and then optimisation craft beats ML craft.** The same toolkit applies whenever a model scores your outputs; see [You Can't Please Them All](/blog/machine-learning/learn-from-kaggle/kaggle-llms-you-cant-please-them-all-solutions) for what happens when that judge is exploitable.
2. **Make the oracle cheap before making the search smart.** Batching, SDPA, a cache, then a learned filter. All four surrogate teams (1st, 6th, 7th, 9th) finished in the top 9.
3. **Design moves around the model's inductive bias.** A causal LM punishes reversals, so insertion and short block moves win.
4. **Read structure off the oracle and turn it into a search space**, as 4th did with function words and sorted runs.
5. **Pin a variable to escape a basin**, and **verify on the scoring hardware**: at five decimals, T4 and 4090 numerics can flip a near-tie.

If you enter a competition like this: get the metric bit-exact first (batch size, padding side, `<bos>`, scoring GPU); treat oracle calls per second as your main hyperparameter; cache everything; start with insertion moves and an ILS loop; train a cheap ranker online and retrain when you jump basins; look at your best solutions for structure and reseed from it; and on a public board tie-broken by time, submit the moment you reach a new best.

## References

**Competition**

- [Santa 2024 overview](https://www.kaggle.com/competitions/santa-2024)
- [Metric Revision and Rescore](https://www.kaggle.com/competitions/santa-2024/discussion/547676)
- [Hacking the LB (fixed)](https://www.kaggle.com/competitions/santa-2024/discussion/547505)

**Writeups by rank**

- 1st, Hamiltonians: [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/hamiltonians-1st-place-solution), [discussion with comments](https://www.kaggle.com/competitions/santa-2024/discussion/560560)
- 2nd, Word Salad: [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/word-salad-2nd-place-solution), [overview](https://www.kaggle.com/competitions/santa-2024/discussion/560540), [zaburo](https://www.kaggle.com/competitions/santa-2024/discussion/560533), [solverworld](https://www.kaggle.com/competitions/santa-2024/discussion/560565)
- 3rd, SantaMizers: [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/santamizers-3rd-place-solution), [discussion](https://www.kaggle.com/competitions/santa-2024/discussion/560620)
- 4th, Santa Master: [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/santa-master-4th-place-solution), [discussion](https://www.kaggle.com/competitions/santa-2024/discussion/560536)
- 5th, Moș Noël: [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/mo-no-l-5th-solution-cpmp-part), [CPMP part](https://www.kaggle.com/competitions/santa-2024/discussion/560597)
- 6th, Santa Seekers: [Shun Fukuda](https://www.kaggle.com/competitions/santa-2024/discussion/560625), [Yuki Ohkawa](https://www.kaggle.com/competitions/santa-2024/discussion/560796), [chris62 surrogate](https://www.kaggle.com/competitions/santa-2024/discussion/560553)
- 7th, Miner2024: [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/miner2024-7th-place-solution-sa-sa-sa), [discussion](https://www.kaggle.com/competitions/santa-2024/discussion/561091)
- 9th, Fu Ryo: [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/fu-ryo-9th-place-solution), [discussion](https://www.kaggle.com/competitions/santa-2024/discussion/560601)
- 10th, B.A.G.E.L.: [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/b-a-g-e-l-santa24-10th-place-my-takeaways), [discussion](https://www.kaggle.com/competitions/santa-2024/discussion/560531)
- 11th, Ryota: [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/ryota-11th-place-solution), [discussion](https://www.kaggle.com/competitions/santa-2024/discussion/560542)
- 13th, Honke Santa Master: [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/santa-master-13th-place-writeup), [discussion](https://www.kaggle.com/competitions/santa-2024/discussion/560683)
- 16th, Santa Magister: [woosungyoon](https://www.kaggle.com/competitions/santa-2024/discussion/560541), [hikari30](https://www.kaggle.com/competitions/santa-2024/discussion/560674), [johnmichaelwu](https://www.kaggle.com/competitions/santa-2024/discussion/560713), [alphabetical-block explanation](https://www.kaggle.com/competitions/santa-2024/discussion/559339)
- 17th, just team: [atamazian](https://www.kaggle.com/competitions/santa-2024/discussion/560770)
- 18th, BeerMind + Denden + Gilles: [denden](https://www.kaggle.com/competitions/santa-2024/discussion/560550), [isakatsuyoshi](https://www.kaggle.com/competitions/santa-2024/discussion/560557), [litlit](https://www.kaggle.com/competitions/santa-2024/discussion/560564), [Gassano](https://www.kaggle.com/competitions/santa-2024/discussion/560567)
- 22nd, Irene: [neibyr part](https://www.kaggle.com/competitions/santa-2024/discussion/560672)
- 23rd, to the the the: [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/to-the-the-the-23rd-solution-tanakaai-s-part), [TanakaAI part](https://www.kaggle.com/competitions/santa-2024/discussion/560616)
- 36th, bsmelbs: [writeup](https://www.kaggle.com/competitions/santa-2024/discussion/560640)
- 140th, Santa is Here: [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/santa-is-here-how-we-barely-secured-a-bronze-medal), [discussion](https://www.kaggle.com/competitions/santa-2024/discussion/561747)
- 783rd, Lyubomir Klyambarski: [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/lyubomir-klyambarski-midboard-solution), [discussion](https://www.kaggle.com/competitions/santa-2024/discussion/560623)

**Code**

- [Santa 2024 metric notebook](https://www.kaggle.com/code/metric/santa-2024-metric/)
- 1st, Hamiltonians: [GitHub repo](https://github.com/Lgeu/santa2024)
- 2nd, Word Salad: [basin climber notebook](https://www.kaggle.com/code/danielphalen/santabasinclimberv7-final), [priority-queue code](https://github.com/dgrunberg/Santa-2024-public)
- 3rd, SantaMizers: [solution 1](https://www.kaggle.com/code/asalhi/3rd-place-sa-weighted-candidate-generator-sol1), [solution 2](https://www.kaggle.com/code/siavrez/3rd-place-sa-weighted-candidate-generator-sol2)
- 4th, Santa Master: [gist](https://gist.github.com/KazukiOnodera/ff74dd5d9171cddac773e03f7d3457f3)
- 7th, Miner2024: [notebook](https://www.kaggle.com/code/max2020/santa24-7th-place-solution)
- 9th, Fu Ryo: [gist](https://gist.github.com/FujiwaraRyo/9a30b1cc7b615789de0aa264d2e63faa)
- 10th, B.A.G.E.L.: [GitHub code](https://github.com/EgorTrushin/Kaggle-Competitions/tree/main/Santa24), [notebook](https://www.kaggle.com/code/egortrushin/santa24-improving-sample-2)
- 36th, bsmelbs: [multiple SA notebook](https://www.kaggle.com/code/bsmelbs/multiple-sa)
- 783rd, Lyubomir Klyambarski: [evolutionary algorithm notebook](https://www.kaggle.com/code/lyubomirklyambarski/evolutionary-algorithm)

**Papers and other sources**

- Forum threads: [batching correctly](https://www.kaggle.com/competitions/santa-2024/discussion/548249), [brute forcing](https://www.kaggle.com/competitions/santa-2024/discussion/547564), [Quantum Santa](https://www.kaggle.com/competitions/santa-2024/discussion/549535), [sorting sample 6](https://www.kaggle.com/competitions/santa-2024/discussion/550287), [SDPA speed-up](https://www.kaggle.com/competitions/santa-2024/discussion/552346), [optimal scores revealed](https://www.kaggle.com/competitions/santa-2024/discussion/556784), [publishing top solutions](https://www.kaggle.com/competitions/santa-2024/discussion/555881)
- Y. Nagata and D. Soler, "A new genetic algorithm for the asymmetric traveling salesman problem", Expert Systems with Applications, 2012 (the EAX variant 9th place used)
- 2nd, Word Salad: [One Last Progress Plot](https://www.kaggle.com/competitions/santa-2024/discussion/560573), solverworld's search-progress plot
