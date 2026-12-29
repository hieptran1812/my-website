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
readTime: 66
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

**Scoring hardware drifts.** 2nd place saw near-ties flip between a T4 and an RTX 4090. The public code lets us put a size on it. The best id5 sentence, word for word the same, is 28.529695 on Kaggle; it is 28.58822 in a comment in [onodera's gist](https://gist.github.com/KazukiOnodera/ff74dd5d9171cddac773e03f7d3457f3) and works out to 28.515 from the per-token losses in [solverworld's log](https://github.com/dgrunberg/Santa-2024-public/blob/main/losses_best5.txt). The spread between those machines, about 0.07, is larger than the 0.0449 that separates the winning id5 basin from the one below it. Most of the drift is shared by similar sentences, which is why local search still works on a home GPU, but it explains why nobody trusted a near-tie until Kaggle had scored it.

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
| Swap moves | Hurt, rarely accepted (6th Shun, 11th) | One of only two moves kept (10th); [tested exactly below](#which-move-wins-an-exact-test-on-row-id0) |
| Many operators or few | Diverse operators mattered (6th Yuki, 3rd) | Complex neighbourhoods burn compute (10th) |
| Simulated annealing | "Not methodical enough" (2nd) | Main engine of most of the tie |
| Genetic algorithms | Failed, no good crossover (2nd) | Worked with EAX (9th) and for 13th |
| Beam search | No non-myopic evaluation (2nd) | Core of re-insertion (4th) |
| Surrogate architecture | ConvNet for locality (1st) | LSTM; transformers did worse (6th) |

## The winning solution: Hamiltonians

Hamiltonians were kibuna, nagiss and c-number, three Kaggle Grandmasters. They finished at 246.81784 with 196 submissions, the last on December 14, 2024, which is 48 days before the deadline. Their Kaggle post is two lines that point to the repo, [Lgeu/santa2024](https://github.com/Lgeu/santa2024). The repo holds an English and a Japanese README, the final search in `code_nagiss/`, and the dead ends in `code_kibuna/` and `code_ethylene/`. Its 50 commits run from November 25, 2024 to February 1, 2025, so the order in which ideas arrived can be read off the history. The repo has **no licence file**, so this section paraphrases the code as pseudocode and links the exact lines rather than copying them.

The pipeline has three parts: an ILS outer loop, a depth-first local search that may walk through slightly worse orderings, and a small convolutional network that decides which neighbours deserve a Gemma call.

![Hamiltonians pipeline: kick, thresholded DFS local search, a ConvNet funnel that passes fewer than 1 in 10 neighbours to Gemma](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-19.webp)

### The outer loop: iterated local search, as the code actually runs it

ILS is simple: run local search to a local minimum, perturb the solution a little (a "kick"), search again, keep the result if it beats the best. A random restart throws away everything you know; a kick does not.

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

**What.** The README gives a three-kicks-per-round pseudocode, but that is a simplification. The real loop in [`main.py` `run()`](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_nagiss/main.py#L627-L667) is a round-robin over ids 0 to 5. Each id gets one local search per pass, capped at 500 batch iterations. If that search fails to improve, the current point is kicked. The kick in [`ILS_kick`](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_nagiss/main.py#L597-L622) is a burst of random two-word swaps, `n_kick × strength[id]` of them, with `strength = [2, 3, 3, 4, 5, 10]` for ids 0 to 5. When `n_kick` is 2 it also removes a contiguous segment of **10 words** and reinserts each word at a random position. `n_kick` itself cycles: it is reset to a random 2 or 3, decremented on each failed round down to 1, then reset again, and only on a reset does the search jump back to the best-ever solution. Between resets the kicks accumulate on the current point. A commit on December 9 is titled "fix unintended kick accumulation", so even the winners tuned this by accident first.

**Why it fits.** On id5 a kick of up to 30 swaps plus a 10-word reinsertion is a large jump in a 100-word sentence, but the following local search is strong enough to repair most of the damage, so the loop lands in a neighbouring basin rather than at a random point. Accumulating kicks for two or three rounds before going home lets the search drift further than a single kick would, without ever forgetting the best.

**Assessment.** The kick schedule is ordinary ILS engineering. Its value is that it is cheap and never discards the best; nothing in the repo suggests it is what separated Hamiltonians from 2nd place, who ran the same outer loop. The interesting choices are inside the local search.

### The inner loop: depth-first search with a per-id threshold

**What.** The local search ([`_hillclimbing`](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_nagiss/main.py#L481-L590)) is a recursive depth-first search. From the current ordering it generates neighbours lazily and asks Gemma about a batch of them. If one beats the best, it returns that one at once (first improvement) and the outer loop restarts from it. If none does, every scored neighbour that sits below `best × threshold[depth]` and has not been visited becomes a child to recurse into, in random order. So the search can step through orderings that are slightly worse than the best to reach an improvement two or three moves away, which plain descent never does.

The README's example threshold is "1.1 times the best"; the code has a separate schedule for each row, tight on long rows and loose on short ones:

| Depth | ids 0 to 2 | id3 | id4 | id5 |
| --- | --- | --- | --- | --- |
| 0 | 1.2 | 1.1 | 1.05 | 1.015 |
| 1 | 1.12 | 1.06 | 1.03 | 1.01 |
| 2 | 1.08 | 1.04 | 1.02 | 1.007 |
| 4 | 1.04 | 1.02 | 1.01 | 1.004 |
| 6 | 1.025 | 1.01 | 1.006 | 1.003 |
| 10 | 1.01 | 1.004 | 1.002 | 1.001 |
| 20 | 1.0 | 1.0 | 1.0 | 1.0 |

Source: [`main.py` lines 373 to 478](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_nagiss/main.py#L373-L478); intermediate depths are in the file, and comments mark the id0 and id3 schedules as "unverified".

![Hamiltonians' DFS threshold as a multiplier on the best score, by depth, for each row: id5 starts at 1.015 and id0 to id2 at 1.2](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-20.webp)

The neighbourhood ([`make_neighbors`](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_nagiss/main.py#L128-L246)) has two move families. The first takes a block of 1 to 3 words (at most 2 on the 50 and 100-word rows) and moves it past an adjacent block of any length, which is a rotation of two neighbouring segments. The second, added on December 3 in a commit titled "add neighbor that inserts section into another sorted section", finds any alphabetically sorted run of at least four words, takes a short block from elsewhere, merges it into the run and re-sorts. Reversed-block moves exist in the file but are commented out.

**Why it fits.** The multiplier is a budget for how far uphill the search may walk. On id5 a step from 28.53 to 28.96 is already 1.015 times the best and is a big change in a sentence whose basins differ by 0.04; on id0 the perplexities are near 470 and basins are far apart, so 1.2 is reasonable. Tightening with depth keeps the tree from exploding: the deeper the search, the closer to the best a child must be. The sorted-run insertion move is a direct bet on the structure of the optimum. By early December the team had seen that good id4 and id5 orderings contain long alphabetical runs, and this move lets a word join such a run at the right letter in one step instead of drifting there over many swaps.

**Assessment.** This is the real search engine, and its most transferable idea is the per-depth acceptance threshold: a cheap, deterministic way to cross a small ridge without the randomness of annealing. The schedule is hand-set, not learned, and two of the six were never validated, so its exact numbers are not a recipe. The sorted-run move is competition-specific but shows the right habit: when you notice structure in your best solutions, encode it as a move, not as a constraint, so the search can still leave it.

### The trick: a 1.3M-parameter network in front of Gemma

**What.** Every batch of neighbours passes through a small network before Gemma sees it. The network, `SantaNet` in [`pretrain.py`](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_nagiss/pretrain.py#L15-L78), is a 1D ConvNet:

```python
# Paraphrase of SantaNet (Lgeu/santa2024, code_nagiss/pretrain.py L15-L78).
# The repo has no licence, so this is pseudocode, not the team's code.
def santa_net(word_ids):                      # word_ids: (batch, length)
    x = embedding(vocab_size, 128)(word_ids)  # one 128-d vector per word
    x = relu(conv1d(128, 128, kernel=7)(x))   # stem: sees 7 neighbours at once
    for _ in range(12):                       # 12 residual blocks
        y = conv1d(kernel=3) -> relu -> conv1d(kernel=3)
        y = squeeze_excite(y, reduction=16)   # channel gates from a global average
        x = relu(x + y)
    return linear(128, 1)(global_avg_pool(x)) # predicted log perplexity
```

Counting parameters from that definition gives 1,325,025 for id0 and 1,335,137 for id5, which is the README's "about 1.3M", or under 1/5000 of Gemma 2 9B. The input is the word's index in that row's sorted vocabulary, so each row gets its own small model.

The search step that uses it, paraphrased from [`main.py` lines 481 to 590](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_nagiss/main.py#L481-L590):

```python
# Paraphrase of one DFS node in Hamiltonians' search (no licence: pseudocode).
def search(words, depth):
    visited.add(words)
    stream = lazy(make_neighbors(words))
    while iterations < 500:
        n = 2048 if depth < 2 else 4096 if depth < 5 else 8192
        cand = take_unvisited(stream, n)
        if len(cand) < min(n, 1.5 * len(words) ** 2):
            return None                              # neighbourhood exhausted
        pred = santa_net(cand)                       # predicted log perplexity
        keep = lowest(pred, 112) + random_others(cand, 16)   # 128 sequences
        ppl = gemma_batch(keep)                      # the expensive truth
        adamw_step(l1_loss(pred[keep], log(ppl)), lr=5e-5)  # online learning
        b = argmin(ppl)
        exact = gemma_single(keep[b]) if ppl[b] < best + 2.0 else ppl[b]
        if exact < best:
            return keep[b]                           # first improvement
        limit = best * threshold[row][depth]
        for c in shuffled(keep):
            if ppl[c] < limit and c not in visited:
                r = search(c, depth + 1)
                if r is not None:
                    return r
    return None
```

Line by line: the batch of candidates grows with depth (2,048, then 4,096, then 8,192), because deeper nodes are closer to the best and need a wider look to find anything. The network ranks all of them, and only 128 go to Gemma: the 112 the network likes best plus 16 drawn at random, an epsilon-greedy split so the network keeps seeing examples it would have rejected and cannot drift into a blind spot. Gemma scores the 128 in one batch, and the network takes one AdamW step on exactly those 128 pairs with an L1 loss on log perplexity at learning rate 5e-5. Batched scores carry a small padding error, so a candidate within 2.0 of the best is re-scored alone before it can be accepted. The same file keeps two caches, one for exact and one for batched scores ([`util.py`](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_nagiss/util.py#L149-L204)), keyed on the word ids packed into bytes.

![How many candidates reach Gemma at each DFS depth: 128 of 2,048, 4,096 or 8,192, a pass rate of 1/16, 1/32 or 1/64](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-21.webp)

So the README's "fewer than one in ten" understates the filter: by construction the pass rate is 1/16 at depth 0 and 1, 1/32 at depths 2 to 4 and 1/64 deeper, and one eighth of what passes is random on purpose.

**Why it worked here.** nagiss explained the design in the [discussion thread](https://www.kaggle.com/competitions/santa-2024/discussion/560560). He chose a ConvNet "inspired by SE-ResNet" partly because he had no experience training transformers and partly because "how nearby words are arranged seemed to be more important than their global relationships". That is a correct reading of the metric: a causal model's loss on a word depends most on the few words before it, and a stack of kernel-3 convolutions with a kernel-7 stem sees exactly that local window, while the squeeze-and-excitation gates give it a cheap global summary. He sized the network "so that training would not significantly affect the exploration speed" and never tuned it. Offline pretraining on the score cache exists in the repo (20 epochs, batch 4,096, AdamW at 5e-3) and two checkpoints ship with it, but "pretraining wasn't actually necessary, and online learning during exploration turned out to be sufficient". The search produces the training data as a side effect, and the data is always from the region being searched, which is where accuracy matters.

### Ablations, timeline and budget

The team published **no ablation table**. Asked whether the search finds the optimum without the network, nagiss explained: the network "sped up the convergence, but it was somewhat unstable and tended to get stuck in local optima", so he could not measure the time to a solution from a random start. Its Spearman correlation was printed during search but not reported, because it "varied significantly depending on whether it was right after a kick or not". What the repo does give is a dated history:

![Hamiltonians' timeline from the commit log and the discussion: id4 final November 29, network pruning added December 7, id5 final December 9, id3 final and last submission December 14](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-22.webp)

- **November 25 to 28.** Repo created; variable-depth search implemented; kibuna enumerates all 3,628,800 orderings of id0 with Gemma at batch 16 ([notebook](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_kibuna/notebook/20241127_text0000_bruteforce.ipynb)), and tries a genetic algorithm with Edge Assembly Crossover and a pheromone matrix seeded from the 1,000 best cached sequences ([notebook](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_kibuna/notebook/20241128_GA.ipynb)).
- **November 29.** "replace dfs with bfs", reverted the same day. **id4 reaches its final value**, without any network.
- **December 3.** The sorted-run insertion move.
- **December 7.** "introduce pruning using nn (only supports problem 5)".
- **December 9.** The kick-accumulation fix; **id5 reaches its final value** two days after the network arrived.
- **December 10 to 12.** The network extended to all rows; a pretrained id4 model.
- **December 14.** **id3 reaches its final value**; last submission at 02:02 UTC.

The budget was modest by the standards of the tie: "I used about one A100 on average while working on this competition. I believe my teammates were also using GPUs with similar computational capabilities." No GPU-hour total is reported. nagiss turned his GPU off once the top scores converged, after [an X post he cites](https://x.com/ethylene_66/status/1875892288607682603); c-number kept his running to the end.

Reading the timeline as an ablation, with care: id4 fell without the network, and id5, the hardest row, fell two days after the network arrived. That is consistent with the network being the decisive speed-up on long rows and is not proof of it, because the sorted-run move landed in the same week.

**The baseline before the redesign.** c-number's folder keeps the version that came first, which makes it the closest thing to a "before" row. [`exp005/main.py`](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_ethylene/exp005/main.py) is an ILS whose local search looks at 16 *random* neighbours per iteration for 100 iterations, takes the best, and kicks only after 10 rounds without progress. Its move mix is weighted 10 : 30 : 10 : 1 : 1 : 10 for single-word insert, segment insert, segment to either end, full rotation, adjacent swap and segment **reversal**, so about 16% of proposals (10 of 62) were reversals. On id5 the best saved sentence that kibuna's November 27 notebook loads from that run scores 42.44. The final code differs in every part of that list: it enumerates the neighbourhood instead of sampling it, comments the reversals out, walks through slightly worse sentences by a depth threshold, and filters with the network. id5 then went from 42.44 to 28.53 in 12 days. No one change can be credited with the drop, but sampling 16 random moves out of thousands was clearly the first thing to go.

c-number also tried a [greedy builder](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_ethylene/exp005/test_greedy_ver2.py): start with every word as its own fragment and repeatedly insert one fragment into another wherever the length-weighted perplexity falls most. Nothing from it survives in the final search.

**The GA trial, with its log.** kibuna's [notebook](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_kibuna/notebook/20241128_GA.ipynb) is a real Edge Assembly Crossover, with AB-cycles and sub-tours rejoined half of the time at random and half of the time by a pheromone matrix that adds 1/perplexity to every edge of every individual. It ran on id4 with 1,001 individuals, most of them drawn from the team's cache (682,080 scored sentences by then, 178,667 of them for id4), and up to 32 children per parent. The saved output stops at generation 15 of 10,000 after 1 hour 30 minutes, at 211 seconds a generation, with 585 hours to go. Its best score was 68.21, and the log line that reports it, "80.06 & 68.21 -> 68.21", shows that one of the parents already had that score. The optimum is 67.54. So this was a trial cut short by its cost, not a verdict on EAX, and 9th place shows what a population of 32 with a better repair step can do.

**A measured ablation of the filter, from another team.** Under the winners' post, vialactea (35th) [asked nagiss for numbers](https://www.kaggle.com/competitions/santa-2024/discussion/560560) and gave their own, the only published measurement of how good such a filter is:

| Question | vialactea's answer |
| --- | --- |
| Alternatives tried first | a smaller Gemma, and average word scores by position; "none was nearly as effective as a simple NN model" |
| Network size | 21k-parameter ConvNet, trained on Kaggle's CPU |
| Bigger networks, including attention | no better, though trained on a small sample for few epochs |
| Mean ranking error | 70 to 90 places in batches of 1,024 |
| Predicted top 10% that is truly top 10% | 60% to 85% |
| Did the kept 10% hold the 10 best? | yes |
| Test set | generated by different runs from the training set, to avoid leakage |

This is the evidence the winners could not supply. A filter that keeps one candidate in ten loses 15% to 40% of the good ones and still keeps the very best ten, and a local search only needs one improving move. It also says that 1.3M parameters may be far more than the job needs: 21k already ranks well enough. nagiss never tuned his size. The counterweight is the leaderboard: vialactea had a good filter and finished 35th, at 248.05. A filter multiplies the search behind it and cannot replace a move set that reaches the right basin.

### Which move wins? An exact test on row id0

The repo also contains a dataset that no writeup we found makes use of. kibuna scored **all 3,628,800 orderings of id0** with Gemma in 7 hours 30 minutes, about 134 sentences a second, and committed the [full table](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_kibuna/notebook/0000_perplexity.csv.gz). The best ordering scores 467.99, the second best 484.73, the median 3,378 and the worst 37,762. (467.99 is their float16 score; 469.77 is the figure other teams report for this row.) Because every neighbour's score is known, questions the teams argued about can be answered exactly instead of by anecdote.

We took each ordering as a starting point, moved to the best neighbour until no neighbour was better, and recorded where the walk ended. This analysis is ours, on the team's data:

![Share of all 3,628,800 id0 starting orders from which steepest descent reaches the optimum, for five move sets](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-28.webp)

| Move set | Neighbours | Local minima | Starts that reach the optimum | Mean change in log perplexity per move |
| --- | --- | --- | --- | --- |
| Reverse a segment | 45 | 916 | 2.7% | 0.317 |
| Swap two words | 45 | 261 | 6.7% | 0.299 |
| Move one word | 81 | 47 | 35.0% | 0.289 |
| Move a block, no reversal | 165 | 16 | 42.8% | 0.352 |
| Move one word, or swap | 117 | 17 | 57.2% | 0.301 |

Three things follow.

- **Insertion beats swap, by a lot.** 35.0% against 6.7%, with a fifth of the local minima. That is what Shun, Ryota and danielphalen each said from experience.
- **The usual explanation is only half right.** The story is that a swap disturbs the sentence more. Over the whole table the average change in log perplexity is almost the same, 0.299 for a swap and 0.289 for an insertion. On ten words the advantage comes from which orderings a move connects, and from having 81 neighbours instead of 45, more than from gentler steps.
- **Swap is still worth keeping.** Adding the 45 swaps to the 81 insertions (117 distinct moves in all) lifts the success rate to 57.2%, better than the 165 block moves. A trap for one move is often not a trap for the other. This settles the disagreement in the table above: swap is a poor engine and a good second gear, which is how 10th place used it.

**Assessment.** The limits matter. This is one 10-word row, searched by steepest descent with no kicks, and a 100-word sentence with long sorted runs may reward block moves more. But it is a measurement on the real Gemma landscape, and the ordering of the move types agrees with what the finishers ended up using.

### A toy: the same budget, four ways to spend it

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


### What they tried and dropped

- **Breadth-first search** instead of depth-first (reverted November 29): a breadth-first frontier spends its budget on many shallow nodes, while the threshold makes depth cheap and focused.
- **A genetic algorithm with EAX** (kibuna's notebook): stopped after 15 generations, at a cost of 211 seconds each (log above). 9th place made EAX work, so this shows the price of a population of 1,001, not that the idea fails.
- **Reversed-block moves**: commented out, consistent with every team's finding that a causal model punishes reversals.
- **Offline pretraining**: kept in the repo, unnecessary in the end.

### Assessment

The gain decomposes into three layers. The ILS loop and the kick are table stakes shared with 2nd and 4th. The thresholded DFS with the sorted-run move is a strong, well-tuned local search, and it alone took id4 to its optimum by November 29. The network is what made the expensive rows cheap: at a 1/16 to 1/64 pass rate, the same A100 explores 16 to 64 times more neighbours per Gemma call than an unfiltered search, and the toy above shows that ratio, not a cleverer walk, is where the advantage lives. Against 6th place's LSTM ranker the choice is the same idea with a better fit: a convolution matches the locality of the loss, online training keeps it inside the current basin without the manual retraining chris62 needed, and the random 16 per batch is a simple guard against the filter's blind spots. The weakness nagiss names, instability and a tendency to stick, is the classic risk of letting a learned proxy steer the data it learns from; the epsilon-greedy slice and the threshold DFS are what kept it in check. The pattern transfers directly to any problem where a large model is the objective: run the real search, log every expensive score, and train a tiny local model on that log to decide what the big model sees next.

## Places 2 to 10 in depth

### 2nd: Word Salad, local search as a TSP engineer builds it

![Restricted k-opt: a short run of words moves, long runs stay put, reversals are banned](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-9.webp)

Word Salad were zaburo, solverworld and danielphalen; 111 submissions, the last on January 3. Each member posted a part: [danielphalen's overview](https://www.kaggle.com/competitions/santa-2024/discussion/560540), [zaburo's part](https://www.kaggle.com/competitions/santa-2024/discussion/560533) with his [code notebook](https://www.kaggle.com/code/zaburo/2nd-place-solution-zaburo-s-part), and [solverworld's part](https://www.kaggle.com/competitions/santa-2024/discussion/560565) with a [GitHub repo](https://github.com/dgrunberg/Santa-2024-public). The three ran different programs and passed solutions between them; ids 1, 2 and 4 were first found when one member's program picked up where another's had stalled.

**zaburo's restricted k-opt. What.** An ILS loop whose local search tries every move in a restricted k-opt neighbourhood: cut the sentence into k+1 pieces and reorder the middle ones, never reversing a piece, with a cap on the length of each *moving* piece while the stationary pieces may be any length, so two distant words can still trade places. His writeup gives `(k=3, max_moving_size=5)` plus `(k=4, max_moving_size=1)`; the notebook he published uses a cap of 2 for k=3. The core of the enumerator, verbatim from the notebook (public Kaggle notebook, Apache 2.0 by Kaggle default; the function name's spelling is the author's, two progress lines trimmed):

```python
def enumearte_kopt(num_words: int, k: int, max_moving_size_threshold: int | None = None) -> np.ndarray:
    patterns = []
    for p in itertools.permutations(range(k - 1)):
        if p[0] == 0 or p[-1] == k - 2 or any(v1 + 1 == v2 for v1, v2 in zip(p[:-1], p[1:], strict=True)):
            continue
        patterns.append(p)
    moving_candidates = {}
    for p in patterns:
        moving_candidates[p] = [
            sorted(set(p) - set(dont_moves)) for dont_moves in find_maximal_increasing_subsequence(p)
        ]
    order = list(range(num_words))
    new_orders = []
    for sections in itertools.combinations(range(num_words + 1), k):
        if (max_moving_size_threshold is not None) and (
            max_moving_size_threshold < min(s2 - s1 for s1, s2 in zip(sections[:-1], sections[1:], strict=True))
        ):
            continue
        for p in patterns:
            new_order = list(order[: sections[0]])
            sizes = []
            for v in p:
                new_order.extend(order[sections[v] : sections[v + 1]])
                sizes.append(sections[v + 1] - sections[v])
            new_order.extend(order[sections[-1] :])
            if max_moving_size_threshold is not None:
                max_moving_size = min(max(sizes[i] for i in moves) for moves in moving_candidates[p])
                if max_moving_size > max_moving_size_threshold:
                    continue
            new_orders.append(new_order)
    return np.asarray(new_orders)
```

Line by line: the first loop builds the segment permutations `p` of the k-1 inner pieces and drops any that leave a piece in place at either end or keep two pieces adjacent in their original order, since those are smaller moves already covered by a lower k. For k=3 only one pattern survives, (1, 0), which is ABCD to ACBD; for k=4 only (2, 1, 0). `moving_candidates` decides which pieces count as moving: those outside a maximal increasing subsequence of `p`, so the pieces that keep their relative order are "stationary". The main loop picks every set of k cut points, applies every pattern, and keeps the move only if the largest moving piece is within the cap. The early `continue` skips cut sets whose smallest piece already exceeds the cap. The result is a fixed array of index permutations, computed once per row and reused for every base sentence.

To see what the cap buys, we re-ran that enumeration for each row length. These counts are ours, not the team's:

![Restricted k-opt neighbourhood size by row length, counted by re-running the published enumerator: 33,567 moves on id5 with the notebook's caps, 59,522 with the writeup's](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-23.webp)

| Words (id) | k=3, cap 2 | k=4, cap 1 | Notebook set | k=3, cap 5 | Writeup set |
| --- | --- | --- | --- | --- | --- |
| 10 (id0) | 130 | 92 | 222 | 165 | 257 |
| 20 (ids 1, 2) | 650 | 477 | 1,127 | 1,165 | 1,642 |
| 30 (id3) | 1,570 | 1,162 | 2,732 | 3,165 | 4,327 |
| 50 (id4) | 4,610 | 3,432 | 8,042 | 10,165 | 13,597 |
| 100 (id5) | 19,210 | 14,357 | 33,567 | 45,165 | 59,522 |

zaburo reports that one full sweep of id5 took about 18 minutes on an RTX 4090. With the writeup's set of 59,522 moves that is roughly 55 Gemma scores a second, our arithmetic, not a published number. The search tests moves in random order in batches, descends on the first batch that holds an improvement, and adds each exhausted sentence to a global set of local minima it never revisits.

**The kicks, corrected.** zaburo started with the TSP standards, double bridge and random 2-opt, then added a shuffle of "a randomly sized subsequence (e.g., n=5 or n=10)". In the code that shuffle picks n random *positions*, not a contiguous run, and permutes the words among them. The id5 breakthrough did not come from that kick. It came from two kicks written for id5 alone: `custom_kick1` swaps a word before "advent" with a word after it that shares its first letter, five times; `custom_kick2` moves words between the front blocks and the sorted tail at their alphabetical (`bisect_left`) position. Run from a seed of the form *(id4's solution)(other stop words)(sorted other words)*, those kicks reached 28.5. Before that the team had sat at 32.5 "for a long time", and the first jump out came from seeding id5 with combinations of their id1, id3 and id4 solutions, after noticing id5 is made of those words.

**danielphalen's basin climber. What.** Three neighbourhoods: delete one word and reinsert it (a restricted 3-opt), move a phrase (every 3-opt without reversal), or swap two phrases (a double bridge). On an RTX A6000 he used the phrase swap on ids 1 to 3, mostly the phrase move on id4 and mostly the one-word move on id5. His [notebook](https://www.kaggle.com/code/danielphalen/santabasinclimberv7-final) keeps a history: when a point is a local minimum it is added to a set, the search jumps back a random number of steps (each step back stops with probability 0.3) to a good unexplored point, and after 20 minima it restarts from a random top entry or kicks.

**solverworld's priority queue. What.** solverworld measured how much each move type disturbs perplexity on an id1 solution: swaps scattered to 1,000 to 2,800 even at distance 1, while rotations of a short window ("cycler", the same as delete-and-insert) and 3-opt stayed near 450 to 800 at short range ([plot](https://github.com/dgrunberg/Santa-2024-public/blob/main/deltacompare.png)). His search, `hills_cleaned.py`, is a best-first search; the repo has no licence, so here is a paraphrase:

```python
# Paraphrase of solverworld's round loop (dgrunberg/Santa-2024-public, hills_cleaned.py
# lines 630-910). No licence in the repo: pseudocode, not the author's code.
every round (e.g. 15 minutes):
    start = kick(best)              # half: 6-cut-point big kick; half: shuffle 5 random positions
    heap = [start]; explored = set()
    while heap and time remains:
        node = heappop(heap)        # lowest perplexity first
        if node in explored or node.depth >= 100: continue
        scan node's neighbours in random batches, skipping cached texts,
            stopping after nimp = 2 improvements
        push up to beam = 2 children: improvements first, then at most
            nuphill = 1 worse child, unless 5 levels passed with no new best
    save the text-to-score cache; next round kicks from the best
```

"This program running for 24 hours on id2 will find the 298.9 solution several times" on a 4090; on id3 it "sadly does not find the solution" ([id3 run plot](https://github.com/dgrunberg/Santa-2024-public/blob/main/kjc-350-hil-3_graph.png): 201.543 after about 2 hours, then drift). The docstring says the queue replaced an earlier depth-first version and that "large parts" came from zaburo.

**What the optimum costs, word by word.** solverworld also published a [per-token loss log](https://github.com/dgrunberg/Santa-2024-public/blob/main/losses_best5.txt) of the best known id5 sentence, "for amusement's sake". It is the best look anyone gives at why that sentence wins:

![Per-word loss of the best id5 sentence: bake costs 16.4 nats, kaggle 12.7, and most words inside the two sorted runs cost far less](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-27.webp)

| Segment | Words | Tokens | Total loss (nats) | Loss per token |
| --- | --- | --- | --- | --- |
| Function words, "from" to "have" | 17 | 17 | 51.18 | 3.01 |
| First sorted run, "bake" to "wreath" | 27 | 38 | 124.77 | 3.28 |
| "and and and" | 3 | 3 | 9.32 | 3.11 |
| Second sorted run, "advent" to "workshop" | 52 | 55 | 201.14 | 3.66 |
| "yuletide" | 1 | 3 | 3.91 | 1.30 |
| End of sequence | | 1 | 1.68 | 1.68 |
| **Total** | **100** | **117** | **392.00** | **3.35** |

The segment sums are ours, from the log's own column. Gemma pays 38 nats for the first four content words (bake 16.38, candy 9.08, card 7.81, game 4.83), then "cookie" costs 2.32 and "gingerbread" 1.06. A natural reading is that the model needs a few words to notice that the list is alphabetical, and then the alphabet helps predict what comes next. The second run opens far more cheaply: "advent" costs 7.87 and "angel" 2.09. Some words are expensive wherever they sit, such as "kaggle" at 12.65.

The log also shows how fine the last step was. With 117 scored tokens, going from 28.574555 to 28.529695 is a change of ${117 \times \ln(28.574555/28.529695) \approx 0.18}$ nats in a total of 392. No reader could see a difference that small, and this is why the final basin fell to structured moves and exact scoring. solverworld adds a warning about using such a printout as a guide: it marked "magi" as an expensive word, so he locked "gifts of the magi" in place, and it "never worked".

**id3 and hardware.** The id3 escape was zaburo's idea: pin the *last* word, try every word in that slot, and run local search on each; that moved the team from the 197.5 basin to the 191.5 one. Scores on their 4090s and A6000 differed from Kaggle's T4, so they re-scored the best sentences *and all their neighbours* in a Kaggle notebook. They found "a few word sequences that had inverted polarity on T4 vs 4090, but they were not close to the best ones". They give no size for the drift; the figures from public code are [above](#what-made-it-hard).

**Assessment.** Word Salad is the clearest case of classical TSP engineering applied straight: exhaustive restricted neighbourhoods, ILS, first improvement, a tabu set of local minima. That alone took every row except id5, and their honest list of what failed (below) is the most useful negative evidence in the competition. What carried the last step was not the engine but two hand-written kicks that encode the two-block alphabetical shape of id5, the same structure every other finisher had to discover. Compared with 1st place, the missing piece is a filter: a full sweep costs 18 minutes because every move goes to Gemma, while Hamiltonians sent 1 in 16 or fewer. The neighbourhood code is reusable as is for any sequence-ordering problem scored by a left-to-right model.

### 3rd: SantaMizers, simulated annealing with an adaptive toolbox

![Three sorted blocks as the seed, and operator weights that grow for whichever move is working](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-10.webp)

**What.** siavrez, yuanzhezhou, asalhi and yyyu54 titled their [writeup](https://www.kaggle.com/competitions/santa-2024/discussion/560620) "Sorted stopwords, Sorted verbs, and Sorted Other words are all you need!" and published both engines as notebooks: [engine one](https://www.kaggle.com/code/asalhi/3rd-place-sa-weighted-candidate-generator-sol1) by asalhi and [engine two](https://www.kaggle.com/code/siavrez/3rd-place-sa-weighted-candidate-generator-sol2) by siavrez. By January 15 their public "looking for teammates" card already listed 424.38, 298.93, 191.73, 67.54 and 28.52 on a T4, and their last submission was on January 7, so they held the optimum more than three weeks before the end.

**Engine one.** Each step samples 5,000 candidate moves from a weighted set of operators, scores them in batches of 80, takes the best of the batch, and accepts it by the Metropolis rule against the current sentence, also recording ties with the best when the text differs ("This happens with A100 GPUs at least"). The writeup lists 12 operators; the released notebook has 9 active, with `removeinsertn`, `reverse_all` and `scramble_except_first` commented out. Words with a low single-word perplexity are preferred as the moved word. The weight update, verbatim from engine one (public Kaggle notebook, Apache 2.0 by Kaggle default; docstring removed):

```python
    def update_weights(self, operation_scores):
        min_score = min(operation_scores.values())
        max_score = max(operation_scores.values())

        # Reward-punishment mechanism
        for i, operation in enumerate(self.operations):
            score = operation_scores.get(operation, max_score)
            if score == min_score:
                self.operation_weights[i] *= 1.2  # Strong reward for best operation
            else:
                penalty = 0.9 + (0.1 * (score - min_score) / (max_score - min_score + 1e-6))
                self.operation_weights[i] *= penalty

        # Normalize weights to avoid extreme bias
        total_weight = sum(self.operation_weights)
        if total_weight <= 0 or not math.isfinite(total_weight):
            # Reset weights to equal distribution if normalization fails
            self.operation_weights = [1.0] * len(self.operation_weights)
        else:
            self.operation_weights = [w / total_weight for w in self.operation_weights]
```

Line by line: `operation_scores` holds, for each operator, the best score its candidates produced in this batch. The winning operator's weight is multiplied by 1.2. Every other operator is multiplied by a number between 0.9 and 1.0 that grows with its distance from the winner, so the runner-up is cut by about 10% and the worst operator barely at all. That reads backwards but has a logic: the operator that almost won is the one whose share the winner should take, while a hopeless operator keeps its small share as exploration. The weights are renormalised, and reset to equal if they degenerate. Cooling is adaptive: over the last 300 steps, if the current score has moved less than 0.05 the temperature is multiplied by 0.995 × 1.03, which is 1.025, so the engine *reheats* when stuck even though the comment says "cool down faster". After 1,000 stagnant steps it resets weights, temperature and position to the best. Settings: initial temperature 100, 200,000 iterations, a de-duplication cache of every candidate.

**Engine two.** siavrez started with plain swap SA and grew it: 16 operators (the 15 the writeup names plus swap, including block moves, shuffles, rotations and `cross_bridge`), a more aggressive weight rule (×1.5 for the winner, ×0.8 to 1.0 for the rest, plus a frequency rule over the last 50 successes), adaptive block size 2 to 6, a cap on how much worse an accepted move may be (relative worsening under 0.5), **cyclic cooling** and top-k parallel paths. The schedule, verbatim from engine two:

```python
    def _create_cyclic_schedule(self) -> np.ndarray:
        steps_per_cycle = self.config.total_steps // self.config.num_restarts
        schedule = np.zeros(self.config.total_steps)
        for cycle in range(self.config.num_restarts):
            start_idx = cycle * steps_per_cycle
            end_idx = start_idx + steps_per_cycle
            schedule[start_idx:end_idx] = np.logspace(
                self.config.initial_temperature,
                self.config.final_temperature,
                steps_per_cycle,
            )
        return schedule
```

With the published config the run is split into 10 cycles, each a log-spaced cooling from ${10^{2}}$ down to ${10^{-5}}$, so the search is reheated nine times. Top-k paths take the best candidates, grow a fresh neighbourhood around each, and choose from the union; the number of paths grows from 1 to at most 4 after five stagnation events.

**Why it fit, and what it bought.** The basins of ids 3 to 5 are structural, and annealing rarely walks from one structure to another, so the seed picks the basin. Their seeds, in their own ranking: fully alphabetical was best for id2; sorted stopwords then sorted other words was a good start for ids 3 and 4; random starts in parallel converged fastest on id3; and sorted stopwords + sorted verbs + sorted other words was best for ids 3, 4 and "the most important sample 5 (even if the starting score is not as low as all the text sorted)". Engine one was best on ids 0 to 4 and reached 30.x on id5; engine two took id5 to 28.5x. One thing that failed: fixing a prefix or suffix and optimising the rest "didn't really work".

**Assessment.** The adaptive operator weights are a cheap bandit over moves and a good default when you do not know which neighbourhood suits a problem, but the team published no comparison against fixed weights, and the reheating quirk means part of the effect is really periodic reheating, which engine two then made explicit. The decisive factor was the seed: three sorted blocks put id5 in the right basin, and cyclic reheating plus parallel paths let engine two cross the last ridge. Against the top two, SantaMizers show that SA can reach the optimum when the start encodes the structure; they lacked a filter, so they bought the same result with more Gemma calls and arrived later.

### 4th: Santa Master, structure first

![id5 basin ladder: about 500 random, about 50 free SA, about 32 one block, 28.574555 two blocks, 28.529695 with "and" moved out](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-7.webp)

**What.** onodera and daiwakun ([writeup](https://www.kaggle.com/competitions/santa-2024/discussion/560536), [gist](https://gist.github.com/KazukiOnodera/ff74dd5d9171cddac773e03f7d3457f3)) ran daiwakun's ILS, "Beamsearch with kick", on many GPUs at once as a multi-start search. The kick deletes N words and re-inserts them one by one by beam search over (word, position); the local search then tries every permutation of every 5-word window, every pair swap and every single-word move, takes the first batch that improves, and repeats until stuck. The gist has no licence, so the beam step is paraphrased:

```python
# Paraphrase of beam_search in onodera's gist (beam_search_fixedhead.py
# lines 176-209). No licence: pseudocode, not the author's code.
def beam_insert(words, removed, beam_width=10):
    beam = [(words, removed)]
    for _ in range(len(removed)):
        children = set()
        for order, left in beam:
            for w in left:                         # every word still to place
                for i in range(len(order) + 1):    # at every position
                    children.add((order[:i] + [w] + order[i:], left - {w}))
        scores = gemma_batch(c.order for c in children)
        beam = lowest(children, scores, beam_width)
    return beam[0]
```

Line by line: the beam starts as the sentence with the removed words missing. Each round, every beam entry tries every remaining word at every position; Gemma scores all children in one batch; the best 10 survive. After N rounds every word is back. In the released code N is 10, removed as a contiguous block at a random start (the writeup's diagram shows scattered words; the random-sample line is commented out), and the beam width is "basically 10". Batch sizes are set per row and per GPU, for example 96 on id5 on an A100.

**The ablation they did publish.** Plain ILS stalled, and the writeup gives both states side by side:

| id | Words | Plain ILS | Time | With structure | Time | Optimum |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 10 | 469.77 | 3 min | | | 469.77 |
| 1 | 20 | 424.38 | 10 min | | | 424.38 |
| 2 | 20 | 298.93 | 10 min | | | 298.93 |
| 3 | 30 | 198.93 | 10 h | 191.73 | 3 h | 191.73 |
| 4 | 50 | 74.33 | 1 day | 67.54 | 6 h | 67.54 |
| 5 | 100 | 36.58 | 1 day | 32.4, then 28.529695 | not given | 28.52 |

![Santa Master's own ablation: plain ILS stalls at 198.93, 74.33 and 36.58 on ids 3 to 5; changing the search space reaches 191.73, 67.54 and 28.53](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-24.webp)

**Why it fit.** The structure came from reading the oracle. Finding 1: a few words lengthen the run of well-predicted tokens when placed first (reindeer, jingle, sleigh, gingerbread, magi and others); "if you start with 'magi', the optimal solution can be discovered in about 3 hours". Function words (and, as, from, have, in, is, it, not, of, that, the, to, we, with, you) grouped at the start lower the loss, and "Optimal answer of id4 is Function words + Content(other) words". The writeup writes "50! → 14! + 36!", meaning the two blocks are searched separately; as a count of orderings that is ${14! \times 36!}$, smaller than ${50!}$ by a factor of ${\binom{50}{14} \approx 9.4 \times 10^{11}}$. The released code makes this literal with a "fixed head": the function-word prefix is prepended to every candidate and only the rest is searched. Finding 2, for id5: content words in alphabetical order lower the loss, and splitting them into two sorted runs lowers it more, 32.41 to 28.574555 (leaderboard 246.82532, which is exactly 14th place's final score). The last step to 28.529695 (246.81784) is more than "removing and": the image in the writeup shows the three "and" moved from the function block to sit between the two sorted runs, and "yuletide" moved from the end of the first run to the very end of the sentence.

The gist also shows how such a sentence can be seeded. A helper called `shuffle_and_chunk_sort` keeps the function-word prefix, shuffles the content words, cuts them into N equal chunks and sorts each chunk:

```python
# Paraphrase of shuffle_and_chunk_sort in onodera's gist (lines 365-384).
# No licence: pseudocode, not the author's code.
def seed(prefix, content, n_chunks):
    shuffle(content)
    chunks = split_evenly(content, n_chunks)     # leftovers go one per chunk
    return prefix + concat(sorted(c) for c in chunks)
```

With `n_chunks = 2` every call gives a different two-block sentence: the shape is fixed and the split between the blocks is random, which is the part the search must still find. The helper is defined but not called in the published file, so it is evidence of a tool the team had, not of the final run. The published id5 settings also search 83 words behind a fixed prefix of 17, with batch 96 on an A100 and 48 on other cards.

![The optimal id5 sentence as five segments: 17 function words, a sorted run of 27, "and and and", a sorted run of 52, and "yuletide" last](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-25.webp)

On January 15 onodera posted the [target-score thread](https://www.kaggle.com/competitions/santa-2024/discussion/556784) with an unnamed team's card, "424 | 299 | 191.5 | 67.5 | 28.5", and added a doubt: "there is a possibility that id4 is 63.6 and id5 is 32.4". The precise per-row figures (424.38, 298.93, 191.73, 67.54, 28.52) came in a reply quoting SantaMizers' card.

**Assessment.** This is the purest example in the competition of changing the search space instead of the optimiser. The table is a real ablation: the same ILS on the same hardware goes from 198.93 in 10 hours to 191.73 in 3 hours on id3, and from 74.33 in a day to the optimum in 6 hours on id4, once the space is right. The cost is human: every rung was an observation someone had to make and test, and it does not transfer automatically to a new bag of words. The beam re-insertion kick is a solid general tool, more systematic than random reinsertion, at the price of many Gemma calls per kick (about 10 rounds of a few thousand candidates). Compared with Hamiltonians, who encoded the same sorted-run insight as one extra move, Santa Master hard-coded it as a constraint, which is faster when right and blind when wrong, as the extra "and" and "yuletide" steps show.

### 5th: Moș Noël, annealing as a GPU batch

![Many chains per batch; a falling bar decides who survives; laggards are replaced by a crossover with the best](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-11.webp)

**What.** Moș Noël was two people, CPMP (Jean-François Puget) and Horea; 293 submissions, the last on January 30. Only [CPMP's part](https://www.kaggle.com/competitions/santa-2024/discussion/560597) was published and no code was released. His annealer is really **threshold accepting**: keep a new solution if its score is below a global upper bound that is "lowered from time to time"; no schedule numbers are given. It runs **multi-point**, in his own pseudocode:

```console
Start with S = {N random shuffles of original text} and a margin M
Repeat until stopped by user
    S1 = empty set
    for each solution in S
        Modify S and add to S1
    Compute the score for each text in S1 (in one batch on GPU)
    if one of these score is better than best score, then update best score and best text
    Keep in S1 the solutions with score smaller than best score plus M
    For the other ones, perform  crossover with the best solution, and add it to S1
```

N is the largest batch the metric fits; "I used a batch size of 104 for sample 5 when using a A100 GPU." The margin M and the crossover operator are not specified, beyond "two texts in, one text out". The moves come from the asymmetric-TSP literature: k-opt with k random up to a maximum ("e.g. 10"), remove-insert of a random subset or a contiguous run ("the latter seems more effective"), and the **double root and stem** move from [Glover's doubly rooted ejection chains for the ATSP](https://leeds-faculty.colorado.edu/glover/469%20-Traveling%20Salesman%20-%20Doubly%20Rooted%20Ejection%20Chain%20ATSP_Final.pdf), which treats part of the tour as two cycles joined by a path (or three paths with shared ends), rewires it and maps it back to a sequence.

**Why it fit.** A batch costs about one forward pass of wall time, so 104 chains cost little more than one; CPMP reports 98% average GPU use, with a Python dict cache as the main speed-up. Crossover with the best is used only on chains that fell out of the margin, so most chains keep their own path and the population does not collapse onto the best, which CPMP says is the usual failure of a GA.

![Early positions dominate raw perplexity; normalising each position by its running average flattens it](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-12.webp)

**Discounted perplexity.** CPMP noticed that "modifying a word sequence near the start of it had a much higher influence on the score compared to modifications near the end. As a result, local search quickly focus on the end of sequences and left the beginning fixed." His fix, in his words: "I maintain for each token position the average of logit value. Then, for each text, I compute a discounted score by first dividing its logits by the average logit value at that position, then take the mean and exponent." The discounted score decides acceptance only; the real metric still records the best. No formula is written in the source; a faithful reconstruction is ${\exp\big(\tfrac{1}{T}\sum_t \ell_t / \bar\ell_t\big)}$ with $\ell_t$ the loss at position $t$ and $\bar\ell_t$ its running average. Horea attacked the same bias from the other side by restricting moves to a prefix, which "moved us closer to best score on sample 5".

**What it bought.** "It finds the best score more than half the time when starting from a random shuffle" on every row except id3, which it could not find "without some of his input (some word grouping)", Horea's grouping, which is not described. For id5 that still takes "few days" per run. What failed: a Sinkhorn relaxation of permutation matrices trained by KL ("nowhere near the local search results"), iterated ATSP on a logit cost matrix ("didn't work at all"), an EMA of next-token logits before Sinkhorn (better, still worse), and MCTS with RL.

**Assessment.** Two ideas here transfer well beyond Santa. Batched multi-point search is the right way to use a GPU oracle when you have no filter: the batch is nearly free, so run as many chains as fit. Discounted perplexity is a sharp diagnosis of a bias every team faced and only CPMP named: a left-to-right score makes early edits look expensive, so any acceptance rule drifts to the tail. It is the only top-10 method that reached the optimum from random starts without a hand-built structure on id5, which makes it the most general search here, and the slowest per row.

### 6th: Santa Seekers, insertion moves and a learned ranker

![10k to 100k candidate moves, an LSTM ranks them, Gemma scores only the top 100 or so](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-13.webp)

Santa Seekers were four: Shun Fukuda, Yuki Ohkawa, chris62 and Chris Deotte, with no team writeup but three member posts. The order of events matters, and the earlier version of this post had it wrong. Shun and Yuki **already had the optimal 246.8** when they merged with the two Chrises, who were "stuck at LB = 247.1" (Deotte's comments). The scoring solution came from annealing; the learned ranker is chris62's parallel line of work.

**Shun's SA. What.** [Shun](https://www.kaggle.com/competitions/santa-2024/discussion/560625) ran the same SA on every row with two moves in the end: insert one word, or insert a run of 2 to 5 consecutive words. Swaps "often significantly worsened the solution and were rarely accepted". From random permutations, id5 reached about 32. He tuned by logging, not grid search: best score, variance of current scores, acceptance rate per move and diversity; for id5 he "slowly decreased the temperature from around 0.1 to 0.2 over time" (quoted as written) and spent most of the run in the low-30s range. Batch about 8, a dict cache, parallel chains.

**Yuki's SA and the two segments.** [Yuki](https://www.kaggle.com/competitions/santa-2024/discussion/560796) used swap, shift, 2-opt, 3-opt and Or-opt with per-row temperatures, decay rates and reheating; no numbers are given. Starting ids 4 and 5 from alphabetical order "was a key factor", and his neighbourhood included a partial alphabetical sorting move, which took id5 to 30.5. Shun compared that 30.5 permutation with his own and saw that "the alphabetic sorting was divided into two distinct segments"; fixing parts of that structure and re-annealing reached 28.5.

| id5 stage | Score | Source |
| --- | --- | --- |
| Shun's SA from a random permutation | about 32 | Shun |
| Yuki's SA from alphabetical order | 30.5 | Shun |
| Two-segment structure fixed, SA again | 28.5 | Shun |

**chris62's LSTM ranker. What.** In ["How I sped up finding good moves"](https://www.kaggle.com/competitions/santa-2024/discussion/560553), chris62 trained "an LSTM model per input string (I tried transformers but they didn't do as well for some reason)" over word embeddings, predicting the score "to within ~2 points for id5". He generated 10k to 100k moves per string, ranked them with the network, and scored "the best 100 or so" with Gemma: "~100x faster". It "did not generalize very well outside of the local minimum basins that it was trained on", so he retrained each time the score jumped to a new basin. Architecture sizes, data size and loss are not given. By the end, "a pipeline that could find all 6 min scores in only a couple of days using a single rtx 3090"; he built it part way through, and Deotte notes it improved their score more often than his own many-GPU search.

**Assessment.** The team's rank came from two careful annealers and a human looking at a solution. The ranker is the more interesting artefact and the closest analogue to 1st place: same pass rate scale (100 of 10k to 100k, 1/100 to 1/1000), same purpose. It differs in two choices, both in Hamiltonians' favour: an LSTM reads the whole sequence where a ConvNet matches the local structure of the loss, and retraining by hand on each basin jump is what online learning does automatically. Shun's tuning-by-logging method is the most practical SA advice in the competition.

### 7th: Miner2024, a bigram cost matrix as the filter

![An excerpt of the 102 by 102 word-to-word cost grid; a candidate's cost is the sum along its path](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-14.webp)

**What.** max2020, solo, 38 submissions, learned metaheuristics during the competition from Sean Luke's *Essentials of Metaheuristics* and became a Competitions Grandmaster with it ([writeup](https://www.kaggle.com/competitions/santa-2024/discussion/561091), [notebook](https://www.kaggle.com/code/max2020/santa24-7th-place-solution)). The engine is ILS around a batched SA. Moves are insertion of a block of length m1, swap of two blocks of length m2, and a shuffle of a window of length m3, all precomputed as index arrays and applied with NumPy fancy indexing: m1, m2 up to 20 and m3 up to 5 give about 500K candidates on id5, up to 65 about 1M. The released code skips swaps where both blocks exceed 3 and uses all 120 orderings of every 5-word window. Each step scores k random candidates in one batch, k from 1,000 to 5,000 (in code `k = bs × bs_mul × 64`, so 5,120 on id5 with batch 8 and `bs_mul` 10), takes the best if it improves, and otherwise accepts one of the top candidates with SA probability (top 10 in the writeup, top 20 in the code, with a tabu list).

The filter, verbatim from the notebook (public Kaggle notebook, Apache 2.0 by Kaggle default):

```python
self.paths[:,1:-1] = ng.gen_all_neib(current)
distances = np.sum(self.distance_matrix[self.paths[:, :-1], self.paths[:, 1:]], axis=1)
sorted_idx = np.argsort(distances)

seled_idx = np.concatenate([sorted_idx[:int(5*k/6)],np.random.choice(sorted_idx[int(5*k/6):], k//6, replace=False) ])
neighbors = np.unique(self.paths[:,1:-1][seled_idx],axis=0).tolist()
```

and the update:

```python
if min(uncached_scores) < 31:
    min_neighbors = [l1 for l1, l2 in zip(uncached_neighbors, uncached_scores) if l2 < 31]
    min_scores = [l1 for l1 in uncached_scores if l1 < 31]
    bst_miniseqs = [[100]+nei+[101] for nei in min_neighbors]
    bst_miniedges = [extract_edges(miniseq) for miniseq in bst_miniseqs]
    count_arr = np.ones(101*len(bst_miniedges))
    score_arr = np.repeat(np.array(min_scores),101)
    edges_arr = np.array(sum(bst_miniedges,[]))
    unique_edges, inverse_indices = np.unique(edges_arr, return_inverse=True, axis=0)
    grouped_count = np.bincount(inverse_indices, weights=count_arr)
    grouped_score = np.bincount(inverse_indices, weights=score_arr)
    n0,n1 = zip(*unique_edges)
    self.distance_matrix[n0,n1] = (self.distance_matrix[n0,n1] * self.count_matrix[n0,n1] + grouped_score) / (self.count_matrix[n0,n1] + grouped_count)
    self.count_matrix[n0,n1] = self.count_matrix[n0,n1] + grouped_count
```

Line by line: every candidate is written as a path of word indices with a start token (100) and end token (101) added, so a 100-word sentence has 101 edges. Its cost is the sum of the matrix entries along those edges, computed for all candidates in one vectorised line, then sorted. The batch sent to Gemma is the cheapest five-sixths plus one-sixth drawn at random from the rest, the same exploration trick as Hamiltonians' random 16. In the update, every scored sentence below 31 credits its *whole-sentence* perplexity to each of its 101 edges, and each matrix cell becomes the running average of the perplexities of good sentences that used that edge. The matrix starts at 35 everywhere and 30.5 on the edges of 38 seed sentences, and the starting value counts as one observation. The writeup describes the same idea with example values 47 and 100, about 20 seed optima, and a threshold of "global best + 2".

**Why it fit.** Perplexity is close to a sum over adjacent pairs, so an edge's average perplexity across good sentences is a crude but useful estimate of how much that pair helps. It costs no model at all: max2020 reports sorting 1M candidates "within a few hundred milliseconds", "roughly improving the search efficiency by a factor of 100", and that factor belongs to the matrix pruning as a whole. ILS wraps the SA with a perturbation of `perturb_rank` random positions: shrink it by about a third on a new global best, by about a sixth on a local improvement, otherwise reset it to 35 and go home. A persistent cache packs each sentence into a binary integer key (685 bytes as a string, 121 as binary).

| Words | Max block | Moves in the code's comment table |
| --- | --- | --- |
| 50 | 1 | 3,577 |
| 50 | 5 | 15,135 |
| 50 | 20 | 30,690 |
| 100 | 1 | 14,652 |
| 100 | 3 | 42,207 |

**Assessment.** This is the cheapest surrogate in the competition: no training, no GPU, a 102 by 102 table updated by averaging. It works because a causal LM's loss is dominated by local pairs, the same fact behind Hamiltonians' ConvNet; it is weaker because it credits a whole sentence's score to every edge equally, which max2020 himself flags ("a per-edge credit would be more refined", planned and never done). For a solo newcomer to metaheuristics it reached the optimum, and it is the pattern to copy when you need a filter tomorrow and have no time to train one.

### 8th: KS

No writeup, post or code exists that we could find. KS is a single Kaggle Master (user kyohei1) with **11 submissions**, the fewest of the 13 tied teams, the last on January 25. We scanned all 187 topics of the competition forum and searched the web and Kaggle code; there is nothing to analyse, so we invent nothing.

### 9th: Fu Ryo, the genetic algorithm that worked

![Parents A and B over the same words; an AB-cycle of alternating edges; the child takes that cycle's edges](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-15.webp)

**What.** fujiwararyo, solo, 29 submissions, ran a **genetic algorithm with Edge Assembly Crossover** for the asymmetric TSP (GA-EAX, [Nagata and Soler 2012](https://riunet.upv.es/handle/10251/36442)) on all rows; ids 0 to 2 were already finished by the initial SA ([writeup](https://www.kaggle.com/competitions/santa-2024/discussion/560601)). The loop: a first generation by SA; children by EAX; local search and SA on the children ("raising" them); selection by the paper's SEL1 rule, where a child replaces the parent it is close to if it beats it. A penalty on mutually similar individuals keeps diversity. He published a 2,305-line code sample as an [unlisted gist](https://gist.github.com/FujiwaraRyo/9a30b1cc7b615789de0aa264d2e63faa) with no licence, so it is paraphrased here.

**How EAX works in the code.** Repeated words are split into unique ids so a sentence is a true permutation. An AB-cycle is traced by following one of A's edges forward, then one of B's edges backward, until the walk closes. The code enumerates **every** AB-cycle, skips trivial ones, and makes one child per cycle by swapping that cycle's A-edges for its B-edges. The result is usually a set of sub-tours, which must be merged into one sentence. Here is the original idea: the repair cost comes from Gemma's own logits. Each parent's stored per-position losses say roughly what it costs to put word *y* after word *x*; the code averages the two parents' loss matrices, weighted by how many edges the child took from each, and merges sub-tours greedily by the smallest estimated 2-exchange delta.

```python
# Paraphrase of the logit-guided repair in fujiwararyo's gist (no licence).
loss = (loss_A * edges_from_A + loss_B * edges_from_B) / (edges_from_A + edges_from_B)
for each edge (i -> wi) in the main tour:
    for each edge (j -> wj) in a sub-tour:
        delta = -loss[i, wi] - loss[j, wj] + loss[i, wj] + loss[j, wi]
        push (delta, j) on a heap for i
repeatedly apply the cheapest 2-exchange that joins a sub-tour to the main tour
```

**Config in the shared sample (id5).** Population 32, 8 children per parent, up to 10,000 generations under a 48-hour cap, a 12M-entry cache of seen individuals; each child gets an SA of 4,000 iterations at initial temperature 0.01 with 3-opt moves spanning at most 3 positions. The seed for id5 is [stop words][sorted group A][sorted group B] with the content words split at random, and moves that shift words between groups while keeping alphabetical order are favoured; EAX may break the groups. One caution: in the shared config the diversity penalties are 0 and the sorted-group option is off, so it is a code sample rather than the exact final run.

**Why it fit, and what it bought.** EAX passes on *edges*, which is what perplexity mostly prices, not positions, so a child inherits the good word pairs of both parents. "I tried other crossovers, but almost only EAX worked effectively." In the comments max2020 (7th) said he had considered a GA but feared the TSP version of EAX would introduce reversals; the ATSP variant is exactly what avoids them.

**Assessment.** Two teams said a GA cannot work here: 2nd place's zaburo skipped it for want of "an efficient crossover like EAX", and Hamiltonians stopped an EAX trial after 15 slow generations. fujiwararyo shows the missing piece was the right crossover plus a repair step that uses the oracle's own logits as a cost model. It is the most technically sophisticated method in the top 10 and the one most likely to scale to bigger bags, but it is heavy to implement, and the gist's 48-hour cap per run says it is not cheap to run either. The result has a precedent. In a [2023 talk on Santa and genetic algorithms](https://speakerdeck.com/nagiss/santatoahctoyi-chuan-de-arugorizumu), nagiss, later of the winning team, noted that all four teams that reached the best known score in Santa 2022 had used a GA, and argued that GAs suit Santa because the search can run for months, while designing a crossover and keeping diversity are the hard parts. In 2024 he won with ILS, an option that talk also calls viable because it needs no temperature tuning.

### 10th: B.A.G.E.L., plain annealing and the right seed

![Two id5 seeds, one stuck near 48 and one reaching 28.5, and the three SA temperature regimes](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-16.webp)

**What.** B.A.G.E.L. were titericz, deeper, lucienderubempre, egortrushin and nlztrk; the only writeup is [egortrushin's takeaways](https://www.kaggle.com/competitions/santa-2024/discussion/560531). "In this competition I have used only Simulated Annealing (SA)", with three keys: starting sentences, understanding and controlling SA, and compute. The GitHub repo he linked has since been deleted, so the citable code is his [public notebook](https://www.kaggle.com/code/egortrushin/santa24-improving-sample-2), which he says is "pretty close to the code I ended up with". Its move generator, verbatim (public Kaggle notebook, Apache 2.0 by Kaggle default):

```python
    def _generate_neighbor(self, solution):
        r = random.choice(range(2))
        if r == 0:
            neighbor = solution.copy()
            i, j = random.sample(range(len(neighbor)), 2)
            neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
            return neighbor
        elif r == 1:
            shift = solution.copy()
            extract, insert = random.sample(range(len(shift) - 1), 2)
            shift_words = shift[extract : extract + 1]
            shift = shift[:extract] + shift[extract + 1 :]
            shift = shift[:insert] + shift_words + shift[insert:]
            return shift

    def _acceptance_probability(self, current_energy, new_energy, temperature):
        if new_energy < current_energy:
            return 1.0
        return math.exp(self.k * (current_energy - new_energy) / temperature)
```

Line by line: half the time swap two random words; otherwise pull one word out and reinsert it elsewhere (the `len - 1` range means the last word is never the one extracted, a quirk of the published code). Acceptance is the textbook Metropolis rule on perplexity. The notebook's id2 configuration is exact: temperature from 12.5 to 4.0 over 100 exponential steps of 1,000 moves, starting from alphabetical order; its saved log goes from 484.091 to 298.930 in 10 minutes 13 seconds on a T4 with a 4-bit Gemma.

**Why it fit.** The seed decides the basin. Stopwords plus one alphabetical block sits at about 48 on id5 and "could not reach gold" (woosungyoon's earlier post put the same structure at 44.0). Building on woosungyoon's public two-block notebook, the final seed was [stopwords without "and"] + [sorted block 1] + ["and and and"] + [sorted block 2] with the split drawn at random, which "finally allowed to obtain a solution with a perplexity of 28.5". Earlier he also used the two moves restricted to stopwords and a cyclic rotation, and dropped the more complex public neighbourhoods: no gain, derivable from the basic two, and they burn compute. SA ran in three regimes, chosen by watching the acceptance rate: hot exploration from an unoptimised start, a "warmup" reheat to climb out of the current minimum, and cold exploration near it. The writeup's plot shows them on id5 (roughly 600K, 200K and 200K steps), but **no temperatures are published** for them. id3's optimum came from his teammates, not this code.

**Assessment.** Egor's own verdict is fair: id5 was cracked "with very simple SA. But this is perhaps very inefficient compared to what I see in solutions from top teams." The lesson is the inverse of 1st place: with the right seed, two moves and a well-watched temperature are enough, and his acceptance-rate monitoring is the most reproducible way to tune SA. The cost is that the seed was public knowledge by then; this approach does not discover structure, it exploits it.

## Ranks 11 to 20

**Ryota (11th)**, solo ([writeup](https://www.kaggle.com/competitions/santa-2024/discussion/560542)), started from a public 250.10105 submission with ids 0 to 2 already optimal and worked only on ids 3 to 5, with SA and insertion moves because a swap "relatively disrupts the original solution". He defined five operators exactly: random insert; distance-weighted insert, where target position $j$ is drawn with probability ${\frac{1/|i-j|}{\sum_j 1/|i-j|}}$; variable-length insert of a run of $L$ words with ${P(L{=}1,2,3,4) = 0.4, 0.3, 0.2, 0.1}$; alphabetical insert next to a word with the same first letter; and a shuffle of a 4-word window. Compute was 10 days of rented A100s on vast.ai: one GPU for 5 days, then three for 5.

![id3: with a free first word SA ends at 197.5; with "magi" locked first it reaches 191.73](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-17.webp)

On id3, several SA runs (100,000 iterations, linear cooling from 10 to 0.1) all ended in the 197.5 basin; locking "magi" first reached 191.7, the cheapest escape in the competition: 6 of 14 teams with a source pinned a first or last word. id4 fell to 67.54 in a single distance-weighted run. His id5 progression is an honest ablation of one change at a time:

| Step | Change | id5 |
| --- | --- | --- |
| 1 | Public solution, distance-weighted insert | 31.66 |
| 2 | Add random, alphabetical insert and window shuffle | 30.70 |
| 3 | Saw three alphabetical blocks; re-seeded with 1, 2, 3 and 4 blocks; 2 blocks best | 28.57 |
| 4 | Random insert replaced by variable-length insert | 28.52 |

Only the winning 2-block score is reported, not the others. Step 4 is the instructive one: in the 28.57 sentence "card game" and "wrapping paper" broke the alphabetical order, which suggested multi-word units that a one-word move cannot carry, so he let moves carry runs of up to 4 words. In hindsight he notes the "and and and" belonged between the blocks. In December 2025 he turned the solution into a [slide deck](https://speakerdeck.com/nocchi1/santakonpe-plus-shao-kinamasifa-ru-men-975c112e-10de-4043-a38f-c40268674899) (in Japanese), which ranks the ingredients: changing swap to insert "was important", good neighbour moves alone were worth "roughly 30th place", the linear cooling came unchanged from a public notebook, and the final push to gold came from problem-specific tricks for leaving local optima. It also gives the reference points: about 280 for sorting every row alphabetically, about 250 for the best public notebook, 246.81784 for the optimum. He had no background in heuristic search and spent two to three weeks. **Assessment:** a model of disciplined single-variable experimentation on a modest budget; the variable-length insert is the general lesson, since 1st, 2nd and 6th all moved short blocks for the same reason.

![The id5 descent of five teams, step by step from their writeups: no path reaches 28.5 before the step that brings in two sorted blocks](/imgs/blogs/kaggle-santa-2024-perplexity-puzzle-solutions-26.webp)

**Honke Santa Master (13th)**, a team from the University of Electro-Communications in Japan (hoxosh, yukari17, Prgckwb, kumanomi), wrote up who did what ([writeup](https://www.kaggle.com/competitions/santa-2024/discussion/560683)):

| Stage | Who, method | id3 | id5 |
| --- | --- | --- | --- |
| SA with "magi" first, restart if not under 220 by step 60,000 | kumanomi | 197.5 to 195 | |
| woosungyoon's public notebook, one day | | | 32 to 31.5 |
| ILS with threshold accepting and a score tabu | yukari17 | | 31.5 to 28.8 |
| GA seeded with diverse local optima | Prgckwb | 195.0 to 191.73 | 28.8 to 28.5 |
| Final SA touch, 25.5 h before the deadline | | | optimum |

Their SA used 100,000 steps per trial (about 30 minutes) with six moves and an exponential schedule from 10. yukari17's ILS, nicknamed "Sano Weapon", scans all three-way splits, adjacent swaps, spaced swaps and all insertions, accepts worsening up to a falling bound, and never revisits a score it has seen. The team sat at 246.82532, the 14th-place final total, for half a day before the last SA run. **Assessment:** three different engines each moved a different row, which argues for a portfolio when no one method dominates; the score tabu is a cheap and clever way to stop an ILS from cycling.

**Santa Magister (16th)** shows the trap in structure search. In [johnmichaelwu's writeup](https://www.kaggle.com/competitions/santa-2024/discussion/560713) free SA converged to about 50 on id5, so they moved to a block-alphabetical space: a free stopword block followed by sorted blocks. Two blocks beat one, then three beat two, and "most remaining effort" went into three; seeding four or five blocks usually collapsed to three. Their best, a triple-alphabetical 28.92, was a local optimum of the wrong shape; the optimum has two blocks with "and and and" between them. Teammate woosungyoon's ["accidentally released" notebook](https://www.kaggle.com/code/woosungyoon/alphabetical-sample-5), explained in [his own post](https://www.kaggle.com/competitions/santa-2024/discussion/559339) a week before the end, gives each letter two "rooms" and so searches exactly two sorted blocks; 10th, 13th and 18th cite it as their id5 unlock. As published it keeps all three "and" in the fixed prefix (so it cannot produce the optimum by itself) and one move references a method that does not exist; others reported 500K iterations without a solution. It worked as a hint, not a solver. His [Trial 2](https://www.kaggle.com/competitions/santa-2024/discussion/560541) has the one schedule result in the forum: logistic cooling fell into a minimum fast, linear ended too cold, and the pointwise maximum of the two worked; the notebook uses ${T = \max\big(T_e + T_s/(1+\ln(i+1)),\ T_s + (T_e - T_s)\, i/I\big)}$ with $T_s = 0.012$, $T_e = 0.0012$ on mean token loss. **Assessment:** a constraint that is right in spirit (sorted blocks) but wrong in count or placement is worse than no constraint, because SA cannot leave it.

**just team (17th)** reached id3's optimum with SA modelled on a public notebook and a hashed cache ([post](https://www.kaggle.com/competitions/santa-2024/discussion/560770)). **BeerMind + Denden + Gilles (18th)** posted four parts: [denden12](https://www.kaggle.com/competitions/santa-2024/discussion/560550) ran SA with periodic GA mixing over an elite pool kept diverse by edit distance; [ISAKA](https://www.kaggle.com/competitions/santa-2024/discussion/560557) tried Optuna over per-word priorities (fine for 10 words only) and phrase merging; [litlit](https://www.kaggle.com/competitions/santa-2024/discussion/560564) reheated to 50 to 90% of the initial temperature after 10,000 idle iterations; [Gassano](https://www.kaggle.com/competitions/santa-2024/discussion/560567) tested hand-built id5 constraints. ISAKA's diagnosis is the same as 16th's: "Our team's best text structure has settled into the pattern of [stop words] [A1-Z1] [A2-Z2] [A3-Z3]. Since we explicitly included this as a constraint, we believe that we have moved away from the optimal solution."

**No writeup found:** KS (8th), juvenjiang (12th), adakoda (14th), Rist Santa (15th), bono (19th) and zBere (20th).

Pooling what each team reported about id5's structure gives the closest thing to a block-count ablation the competition produced (no team ran it as a controlled test):

| Structure on id5 | Result | Source |
| --- | --- | --- |
| Free SA, no structure | about 50 | 16th |
| Stopwords + one sorted block | 44.0 to 48 | woosungyoon, 10th |
| Function block first, content unsorted (4th) | 32.4 | 4th |
| Three sorted blocks | 28.92 to 28.95 | 16th, 18th |
| Two sorted blocks | 28.57 (best of 1 to 4 blocks) | 11th, 4th |
| Two blocks, "and and and" between them | 28.52 | 4th, 10th, 11th |

## Below the top 20

Five more teams published, so **19 teams' writeups were found (14 in the top 20, 5 below), all covered here.** **Irene (22nd)** ran batched SA with a top-N candidate pool and a SqliteDict cache, built id4's seed by beam search from every two-word start, and merged two different 31.x id5 solutions by splicing fragments, reaching about 30.0. **to the the the (23rd)**, in TanakaAI's part, ran long SA with fixed positions (the first 10 and last 4 words of id4 once it dropped below 70), then small window and n-gram searches. **bsmelbs (36th)** used parallel tempering across SA instances. Further down, **Santa is Here (140th)** took bronze by sorting id5 alphabetically and re-running a public notebook 10 to 20 times on Colab and Kaggle GPUs (only id5 improved, to 30.988), and **Lyubomir Klyambarski (783rd)** shared an evolutionary-algorithm notebook. Two more left material without a writeup: **vialactea qsj (35th)** measured a surrogate filter, covered in the winner's section, and **aruaru0 (54th)** published a [repo](https://github.com/aruaru0/Santa2024) of annealing, beam and exhaustive-window scripts. Its README lists a score of 248.08, with id5 still at 32.64 and id3 at 197.26, the two basins this whole post is about.

## What the forum taught everyone

With a fully public score, the forum mattered more here than anywhere in the series. simjeg showed that 10! is enumerable and 20! is not, and his "Quantum Santa" thread relaxed permutations into doubly stochastic matrices trained with REINFORCE, original and unused by any winner. Giba showed alphabetical order is a strong prior for the 100-word bag. In mid-January ONODERA posted the per-row target scores. Maksim Sinitsyn's "Publishing top solution is dangerous" named the mechanism behind the tie: a public board plus shared optimal files flattens it. Gold and the optimum were the same score.

## What did not work

Beyond the dead ends already named above (swaps, three id5 blocks, generic crossover, cross-basin surrogates), each with what it was, why it failed and what that tells you:

- **SA and late-acceptance hill climbing as the main engine (2nd, danielphalen).** Tried and dropped as "not methodical enough in terms of climbing out of basins". zaburo did not try SA at all, judging its temperature control unsuited to long, intermittent runs. *Assessment:* 3rd, 5th, 6th and 10th reached the optimum with SA, so this is a statement about Word Salad's workflow, not about SA; it fits teams that restart and hand off runs often.
- **Branch and bound (2nd, solverworld).** Prefix losses are exact, since later words never change earlier token losses, and one forward pass gives the next-word loss for every candidate word, "100x savings" on id5. It failed because the bound, which prices each remaining word at its next-word loss, is "far too optimistic", so almost nothing is pruned. *Assessment:* the speed trick is real and reusable (any prefix search over a causal LM can use it); the bound needed a learned lower estimate to be useful.
- **Beam search without a non-myopic evaluation (2nd, zaburo).** Tried early and not adopted: a beam ranks partial sentences by their prefix loss, which says little about how the rest will fit. *Assessment:* 4th place made beam search work only as a re-insertion step inside a complete sentence, where every candidate is a full sentence and the score is exact.
- **Multi-armed bandits over random permutations (2nd)** and **14 million random id5 orderings (2nd)**, best "500" against the optimum's 28.5. *Assessment:* the random baseline is worth knowing: the search space is so large that sampling finds nothing.
- **Logit-based move heuristics (2nd).** Using per-position losses to predict a move's gain fails because the loss changes at many positions after a move, not one. *Assessment:* 9th place's EAX repair used the same logits successfully, but only to compare a few candidate joins, not to predict a score.
- **Freezing phrases (2nd, 18th).** Locking "gifts of the magi" or merging phrases risks excluding the optimum: the best id3 starts "magi is of the grinch". *Assessment:* constraints should come from measured structure, not from how English reads.
- **A genetic algorithm.** Not attempted by 2nd for want of an EAX-quality crossover; stopped early by 1st. *Assessment:* 9th shows it works with EAX and an oracle-guided repair, so the lesson is "the crossover is the whole GA".
- **Gradient relaxations and MCTS (5th).** Sinkhorn permutation matrices trained by KL "worked somehow, but nowhere near the local search results"; iterated ATSP on a logit cost matrix "didn't work at all"; MCTS with RL "did not work either". *Assessment:* relaxations optimise a smoothed surrogate of a highly non-convex discrete objective; local search on the true objective won everywhere.
- **Optuna over per-word priorities (18th)**, which found id0's optimum in a few hours but does not scale past 10 words.
- **Free SA on id5 from scratch (16th)**, about 50, and **logistic-only or linear-only temperature schedules (16th)**; the maximum of the two worked.
- **Fixing a prefix or suffix (3rd)** "didn't really work" for SantaMizers, while 4th and 5th made prefix tricks work; the difference was which words were fixed.

## Lessons that transfer

1. **An LLM can be a frozen objective, and then optimisation craft beats ML craft.** The same toolkit applies whenever a model scores your outputs; see [You Can't Please Them All](/blog/machine-learning/learn-from-kaggle/kaggle-llms-you-cant-please-them-all-solutions) for what happens when that judge is exploitable.
2. **Make the oracle cheap before making the search smart.** Batching, SDPA, a cache, then a learned filter. The four surrogate teams in the top 20 (1st, 6th, 7th, 9th) all finished in the top 9, though vialactea's filter at 35th shows it is not enough alone.
3. **Design moves around the model's inductive bias.** A causal LM punishes reversals, so insertion and short block moves win. On the enumerated id0 landscape, insertion reaches the optimum from 35.0% of starts and swap from 6.7%, and using both reaches it from 57.2%.
4. **Read structure off the oracle and turn it into a search space**, as 4th did with function words and sorted runs.
5. **Pin a variable to escape a basin**, and **verify on the scoring hardware**: at five decimals, T4 and 4090 numerics can flip a near-tie.

If you enter a competition like this: get the metric bit-exact first (batch size, padding side, `<bos>`, scoring GPU); treat oracle calls per second as your main hyperparameter; cache everything; start with insertion moves and an ILS loop; train a cheap ranker online and retrain when you jump basins; look at your best solutions for structure and reseed from it; and on a public board tie-broken by time, submit the moment you reach a new best.

## References

Ranks, team names and scores come from the Kaggle leaderboard; methods come from the writeups and code below. "None found" means our search turned up nothing public.

**Competition**

- [Santa 2024 overview](https://www.kaggle.com/competitions/santa-2024)
- [Metric Revision and Rescore](https://www.kaggle.com/competitions/santa-2024/discussion/547676)
- [Hacking the LB (fixed)](https://www.kaggle.com/competitions/santa-2024/discussion/547505)
- [Batching correctly](https://www.kaggle.com/competitions/santa-2024/discussion/548249)
- [Brute forcing](https://www.kaggle.com/competitions/santa-2024/discussion/547564)
- [Quantum Santa](https://www.kaggle.com/competitions/santa-2024/discussion/549535)
- [Sorting sample 6](https://www.kaggle.com/competitions/santa-2024/discussion/550287)
- [SDPA speed-up](https://www.kaggle.com/competitions/santa-2024/discussion/552346)
- [Optimal scores revealed](https://www.kaggle.com/competitions/santa-2024/discussion/556784)
- [Publishing top solutions](https://www.kaggle.com/competitions/santa-2024/discussion/555881)
- [X post on the converged top scores](https://x.com/ethylene_66/status/1875892288607682603)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Hamiltonians | [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/hamiltonians-1st-place-solution) · [discussion with comments](https://www.kaggle.com/competitions/santa-2024/discussion/560560) | [GitHub repo](https://github.com/Lgeu/santa2024) | [nagiss, Santa and GAs (2023, slides)](https://speakerdeck.com/nagiss/santatoahctoyi-chuan-de-arugorizumu) |
| 2nd | Word Salad | [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/word-salad-2nd-place-solution) · [overview](https://www.kaggle.com/competitions/santa-2024/discussion/560540) · [zaburo](https://www.kaggle.com/competitions/santa-2024/discussion/560533) · [solverworld](https://www.kaggle.com/competitions/santa-2024/discussion/560565) · [One Last Progress Plot](https://www.kaggle.com/competitions/santa-2024/discussion/560573) | [basin climber notebook](https://www.kaggle.com/code/danielphalen/santabasinclimberv7-final) · [priority-queue code](https://github.com/dgrunberg/Santa-2024-public) · [zaburo code](https://www.kaggle.com/code/zaburo/2nd-place-solution-zaburo-s-part) · [move-type plot](https://github.com/dgrunberg/Santa-2024-public/blob/main/deltacompare.png) · [id3 run plot](https://github.com/dgrunberg/Santa-2024-public/blob/main/kjc-350-hil-3_graph.png) · [per-token loss log](https://github.com/dgrunberg/Santa-2024-public/blob/main/losses_best5.txt) | none found |
| 3rd | SantaMizers | [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/santamizers-3rd-place-solution) · [discussion](https://www.kaggle.com/competitions/santa-2024/discussion/560620) | [solution 1](https://www.kaggle.com/code/asalhi/3rd-place-sa-weighted-candidate-generator-sol1) · [solution 2](https://www.kaggle.com/code/siavrez/3rd-place-sa-weighted-candidate-generator-sol2) | none found |
| 4th | Santa Master | [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/santa-master-4th-place-solution) · [discussion](https://www.kaggle.com/competitions/santa-2024/discussion/560536) | [gist](https://gist.github.com/KazukiOnodera/ff74dd5d9171cddac773e03f7d3457f3) | none found |
| 5th | Moș Noël | [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/mo-no-l-5th-solution-cpmp-part) · [CPMP part](https://www.kaggle.com/competitions/santa-2024/discussion/560597) | none found | [doubly rooted ejection chains](https://leeds-faculty.colorado.edu/glover/469%20-Traveling%20Salesman%20-%20Doubly%20Rooted%20Ejection%20Chain%20ATSP_Final.pdf) |
| 6th | Santa Seekers | [Shun Fukuda](https://www.kaggle.com/competitions/santa-2024/discussion/560625) · [Yuki Ohkawa](https://www.kaggle.com/competitions/santa-2024/discussion/560796) · [chris62 surrogate](https://www.kaggle.com/competitions/santa-2024/discussion/560553) | none found | none found |
| 7th | Miner2024 | [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/miner2024-7th-place-solution-sa-sa-sa) · [discussion](https://www.kaggle.com/competitions/santa-2024/discussion/561091) | [notebook](https://www.kaggle.com/code/max2020/santa24-7th-place-solution) | none found |
| 9th | Fu Ryo | [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/fu-ryo-9th-place-solution) · [discussion](https://www.kaggle.com/competitions/santa-2024/discussion/560601) | [gist](https://gist.github.com/FujiwaraRyo/9a30b1cc7b615789de0aa264d2e63faa) | [GA-EAX for the ATSP](https://riunet.upv.es/handle/10251/36442) |
| 10th | B.A.G.E.L. | [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/b-a-g-e-l-santa24-10th-place-my-takeaways) · [discussion](https://www.kaggle.com/competitions/santa-2024/discussion/560531) | [notebook](https://www.kaggle.com/code/egortrushin/santa24-improving-sample-2) | none found |
| 11th | Ryota | [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/ryota-11th-place-solution) · [discussion](https://www.kaggle.com/competitions/santa-2024/discussion/560542) | none found | [slides (2025, Japanese)](https://speakerdeck.com/nocchi1/santakonpe-plus-shao-kinamasifa-ru-men-975c112e-10de-4043-a38f-c40268674899) |
| 13th | Honke Santa Master | [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/santa-master-13th-place-writeup) · [discussion](https://www.kaggle.com/competitions/santa-2024/discussion/560683) | none found | none found |
| 16th | Santa Magister | [woosungyoon](https://www.kaggle.com/competitions/santa-2024/discussion/560541) · [hikari30](https://www.kaggle.com/competitions/santa-2024/discussion/560674) · [johnmichaelwu](https://www.kaggle.com/competitions/santa-2024/discussion/560713) · [alphabetical-block explanation](https://www.kaggle.com/competitions/santa-2024/discussion/559339) | [two-block notebook](https://www.kaggle.com/code/woosungyoon/alphabetical-sample-5) | none found |
| 17th | just team | [atamazian](https://www.kaggle.com/competitions/santa-2024/discussion/560770) | none found | none found |
| 18th | BeerMind + Denden + Gilles | [denden](https://www.kaggle.com/competitions/santa-2024/discussion/560550) · [isakatsuyoshi](https://www.kaggle.com/competitions/santa-2024/discussion/560557) · [litlit](https://www.kaggle.com/competitions/santa-2024/discussion/560564) · [Gassano](https://www.kaggle.com/competitions/santa-2024/discussion/560567) | none found | none found |
| 22nd | Irene | [neibyr part](https://www.kaggle.com/competitions/santa-2024/discussion/560672) | none found | none found |
| 23rd | to the the the | [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/to-the-the-the-23rd-solution-tanakaai-s-part) · [TanakaAI part](https://www.kaggle.com/competitions/santa-2024/discussion/560616) | none found | none found |
| 36th | bsmelbs | [writeup](https://www.kaggle.com/competitions/santa-2024/discussion/560640) | [multiple SA notebook](https://www.kaggle.com/code/bsmelbs/multiple-sa) | none found |
| 54th | aruaru0 | none found | [GitHub repo](https://github.com/aruaru0/Santa2024) | none found |
| 140th | Santa is Here | [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/santa-is-here-how-we-barely-secured-a-bronze-medal) · [discussion](https://www.kaggle.com/competitions/santa-2024/discussion/561747) | none found | none found |
| 783rd | Lyubomir Klyambarski | [writeup](https://www.kaggle.com/competitions/santa-2024/writeups/lyubomir-klyambarski-midboard-solution) · [discussion](https://www.kaggle.com/competitions/santa-2024/discussion/560623) | [evolutionary algorithm notebook](https://www.kaggle.com/code/lyubomirklyambarski/evolutionary-algorithm) | none found |

**Code and earlier work**

- [Santa 2024 metric notebook](https://www.kaggle.com/code/metric/santa-2024-metric/)
- [Hamiltonians: main loop](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_nagiss/main.py#L627-L667)
- [Hamiltonians: kick](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_nagiss/main.py#L597-L622)
- [Hamiltonians: DFS hill climbing](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_nagiss/main.py#L481-L590)
- [Hamiltonians: per-row thresholds](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_nagiss/main.py#L373-L478)
- [Hamiltonians: neighbourhood](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_nagiss/main.py#L128-L246)
- [Hamiltonians: SantaNet and pretraining](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_nagiss/pretrain.py#L15-L78)
- [Hamiltonians: score caches](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_nagiss/util.py#L149-L204)
- [Hamiltonians: id0 brute force](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_kibuna/notebook/20241127_text0000_bruteforce.ipynb)
- [Hamiltonians: genetic algorithm trial](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_kibuna/notebook/20241128_GA.ipynb)
- [Hamiltonians: all id0 scores](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_kibuna/notebook/0000_perplexity.csv.gz)
- [Hamiltonians: c-number's early search](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_ethylene/exp005/main.py)
- [Hamiltonians: greedy builder](https://github.com/Lgeu/santa2024/blob/9cdebc2c360e1f977343f9e1deb16fc4d952bc9e/code_ethylene/exp005/test_greedy_ver2.py)

**Related posts on this blog**

- [How Kaggle LLM competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-how-they-work)
- [Google Code Golf 2025](/blog/machine-learning/learn-from-kaggle/kaggle-google-code-golf-2025-solutions)
- [Santa 2021: Merry Movie Montage](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2021-merry-movie-montage-solutions)
- [Santa 2023: Polytope Permutation Puzzle](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2023-polytope-permutation-puzzle-solutions)
- [Santa 2025: Christmas Tree Packing](/blog/machine-learning/learn-from-kaggle/kaggle-santa-2025-christmas-tree-packing-solutions)
- [Sampling numerics and batch invariance](/blog/machine-learning/inference-engineering/sampling-numerics-determinism-and-batch-invariance)
- [Static batching and the padding tax](/blog/machine-learning/inference-engineering/static-batching-and-the-padding-tax)
- [LLMs: You Can't Please Them All](/blog/machine-learning/learn-from-kaggle/kaggle-llms-you-cant-please-them-all-solutions)
