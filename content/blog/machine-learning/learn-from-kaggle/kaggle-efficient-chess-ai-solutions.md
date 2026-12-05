---
title: "Efficient Chess AI Challenge: how alpha-beta and a 45 KB neural net won Kaggle's chess competition"
date: "2026-12-03"
publishDate: "2026-12-03"
description: "FIDE and Google's Kaggle chess competition capped every engine at 64 KiB compressed, 5 MiB of RAM and one CPU core. The top three were veteran engine authors running stripped Stockfish ports with tiny NNUE evaluators. This post takes the winning engine apart (search, network, training data, compression), compares the runners-up, and shows why the final order was decided inside the noise."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "chess", "nnue", "alpha-beta", "stockfish", "model-compression", "sprt"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 18
---

> **TL;DR.** The FIDE & Google Efficient Chess AI Challenge (Nov 2024 to Mar 2025, 1,120 teams, $50,000) was ordinary chess with an extraordinary budget: the whole submission had to fit in **64 KiB compressed**, run in **5 MiB of RAM** on **one 2.20 GHz core**, and play a game in **10 seconds**. linrock won with "minifish", a stripped-down Cfish (the C port of Stockfish) driven by a single-hidden-layer NNUE trained on 22 billion positions, the last 12 billion taken from Leela Chess Zero's reinforcement-learning runs. The 2nd and 3rd place teams built the same kind of engine, and in 40,000 games after the deadline the top three sat within about 4 Elo of each other. **Family: Search.** **The one lesson:** under a hard size cap, the scarce resource is bytes, and every decision (architecture, data, compiler, compressor) becomes a decision about what those bytes buy.

![Approach strip: the Search box is lit, the other four families are grey](/imgs/blogs/kaggle-efficient-chess-ai-solutions-1.webp)

The strip above is the series' running scoreboard: five families of agent, with the winner's lit. Here the light sits on Search, and it is worth one sentence on why it is not Hybrid: every top engine contains a small learned network, but that network only scores leaf positions, while the move itself is chosen by alpha-beta search, the same family that won [ConnectX](/blog/machine-learning/learn-from-kaggle/kaggle-connectx-solutions). The learned part is a better ruler, not a different decision procedure.

The question this competition answers: when the model must fit in a budget smaller than a favicon, do you still want a neural network? All three winners said yes, for reasons that are about data and compression more than architecture.

## 1. The game in 60 seconds

![The game card: a standard chessboard with the budget annotated: 10 s per game, 0.1 s delay, one core, 5 MiB RAM, 64 KiB submission](/imgs/blogs/kaggle-efficient-chess-ai-solutions-2.webp)

It is standard chess: your agent receives the position and returns one legal move. Openings come from a random set, each pairing plays twice with colours swapped, and threefold repetition or the 50-move rule is an automatic draw.

The unusual part is everything around the board. Each game gives you **10 seconds in total**, not per move, with a 0.1 second simple delay on each move that is not banked if you leave it unused. You get **one dedicated 2.20 GHz CPU core**, **5 MiB of RAM**, and a **64 KiB compressed submission**: engine binary, network weights and Python wrapper all together. Kaggle ranked agents with a Gaussian skill rating starting at μ = 600 and reset the leaderboard at the final submission deadline (Feb 11, 2025); the final games ran until Mar 6.

As an MDP from one side's point of view: the **state** is the board plus the side to move, castling and en passant rights, the move counters and your remaining clock. The **action** is one legal move. The **reward** is +1, 0 or -1 at the end of the game and zero everywhere else. The **opponent** is somebody else's engine picked by the ladder. Nothing is hidden or random once the opening is set, so lookahead works, and a sparse reward at the end of a long game is exactly what [Monte Carlo credit assignment](/blog/machine-learning/reinforcement-learning/monte-carlo-methods-in-rl) struggles with.

## 2. What made it hard

Stockfish is, in the 3rd-place writeup's words, "the strongest chess engine available in both private or public by a significant margin". The difficulty: modern Stockfish is built for a different world.

![Log-scale size chart: a modern Stockfish network is about 70 MB compressed, the whole submission cap is 64 KiB, the 2nd and 3rd place nets were about 45 and 48 KB](/imgs/blogs/kaggle-efficient-chess-ai-solutions-3.webp)

The chart puts the four constraints in one picture, starting with the largest one.

**Size.** linrock describes modern Stockfish as "optimized for strong nnue (~70mb compressed weights) evaluations at long time controls". The cap was 65,536 bytes for everything. That is about 1,068 times smaller than the network alone. The 2nd-place network was "around 45 KB" and the 3rd-place team had "a mere ~48kb worth of neural network weights", so in both cases the network was most of the submission and the engine had to shrink to make room. Andrew Grant of the 3rd-place team puts the stakes plainly: "Reducing the size of the binary by another kb would allow for another one plus kb of weights", and if any of the top three "were to have been allowed 128kb, they would have won the competition by a mile".

**Memory.** 5 MiB of RAM must hold the engine, its tables and the transposition table (the hash of already-searched positions). Worse, linrock measured that the limit behaved like a gradient, not a wall: "error losses increase with higher RAM usage". Every extra kilobyte of hash bought Elo and also raised the chance of forfeiting a game.

**Time.** Ten seconds for a whole game is a very short time control. Many search improvements of recent years only pay off with long thinking times, and some actively hurt at short ones. The 2nd-place team called their four key search features ones that "hurt the performance in long time controls".

**Noise.** The leaderboard was a skill rating over a finite number of games among engines that were very close in strength. Grant's team only got serious "when it became clear that the winner would be decided by a coin flip". We will put a number on that in section 5.

Nobody won by inventing a new algorithm. The competition rewarded people who knew which Stockfish features earned their bytes at this budget, and who had the testing infrastructure to find out.

## 3. The scorecard

| Rank | Team | Family | Key idea | Source |
|---|---|---|---|---|
| 1 | linrock | Search (alpha-beta + small NNUE) | Stripped Cfish, a basic engine; the strength "hidden in the network weights": Lc0 data, curriculum training, compression-aware weight layout | [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/linrock-my-solution-cfish-nnue-data-1st), [repo](https://github.com/linrock/minifish) |
| 2 | Approvers | Search (alpha-beta + NNUE) | Four short-time-control search features, clang size work, SPSA-tuned net, about 20M test games | [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/approvers-approvers-submission-2nd), [repo](https://github.com/peregrineshahin/Approvers) |
| 3 | Fix the bugs? (Andrew Grant, Kim Kahre) | Search (alpha-beta + NNUE) | Ethereal baseline, then "KaggleFish": Cfish plus backported search patches and a dual-feature-transformer net, about 38M test games | [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/fix-the-bugs-fix-the-bugs-solution-write-up-3rd), [repo](https://github.com/AndyGrant/KaggleFish) |
| 4 | nagiss | not covered here | writeup exists (title only in the source bank) | no writeup |
| 5 | A | not covered here | writeup exists (title only) | no writeup |
| 9 | ymg_aq | Search | "Cfish, simple SPSA" (title only) | no writeup |

Prizes were $15k, $10k, $10k, $10k and $5k for places 1 to 5. No reinforcement-learning agent finished in the top 10. RL entered the competition only one step removed: the winner's network was trained on positions from Leela Chess Zero's self-play runs.

## 4. The winning solution, explained

linrock came from Stockfish development, with a fishtest server and NNUE training data from earlier work. He admits his "engine code ended up being more basic and less sophisticated than others in the top 3", so the interest is in the network and what fed it. Engine first, then network, data and bytes.

### 4.1 The engine: Cfish with the knives out

He started from Cfish because he "assumed binary size would be easier to minimize in a C codebase instead of C++". The first pass was deletion: tablebases and anything else not needed to play a 10-second game on one thread. The original 2020 NNUE architecture in Cfish was "too complex to fit in the size constraints", so he removed it entirely and first made progress porting Stockfish search patches on top of a hand-crafted evaluation (HCE). The network came later, built from scratch.

The search itself is classic alpha-beta: iterative deepening, a transposition table, move ordering by history, pruning of moves that look hopeless. If alpha-beta is new to you, the [ConnectX post](/blog/machine-learning/learn-from-kaggle/kaggle-connectx-solutions) walks through it on a tiny tree, and the [Atari to AlphaGo overview](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago) places it next to the learned alternatives. What matters here is that the evaluation function at the leaves decides how good all that search is.

### 4.2 The network: one hidden layer over piece-square features

![The NNUE input: 12 boards of 64 squares, with impossible pawn squares and the mirrored king half removed, feeding 64 hidden neurons and 8 output buckets](/imgs/blogs/kaggle-efficient-chess-ai-solutions-4.webp)

An NNUE (efficiently updatable neural network) is a value function approximator in the sense of the [RL series' function-approximation post](/blog/machine-learning/reinforcement-learning/neural-networks-as-value-approximators): it maps a position to a single score. The figure shows the shape linrock and the 2nd-place team both used.

The input is 768 binary features: one for each (colour, piece type, square) triple, 2 × 6 × 64. A position with 20 pieces lights 20 of them. Two tricks shrink the useful set. Pawns can never stand on the first or last rank, so 16 squares per pawn plane are dead, 32 in total. And with **horizontal king mirroring**, whenever your king crosses the d/e file boundary the board is flipped left to right, so your king always lives on one half and 32 king squares are never used. That leaves 704 live inputs, exactly the number the 2nd-place writeup reports. The network is "dual-perspective": one accumulator from the side to move's point of view and one from the opponent's.

The hidden layer has 64 neurons. The 2nd-place net then feeds 8 **output buckets**, picking one by the piece count, `(piece_count - 2) / 4`, so an endgame and a middlegame get separate output weights. The size works out neatly: 704 inputs × 64 neurons at one byte each is 45,056 bytes, which is the "around 45 KB" the 2nd-place team reports for their quantized network.

Why does a layer this small work? Because the search does most of the thinking: the evaluation only needs to beat the hand-written one slightly at each leaf, and alpha-beta compounds that edge across millions of nodes. linrock's measured result: "With good data, a simple network can be much stronger (+100 elo) than HCE even without implementing the easily-updatable (UE) part of nnue."

That last clause is worth stopping on. The "efficiently updatable" trick is the reason NNUE exists: a quiet move changes only two input features, so instead of recomputing the hidden layer you subtract one weight row and add another. Here is a toy version so you can see the mechanism; it is illustrative, not any team's code.

```python
# Illustrative toy, not any team's code: a 768 -> 64 -> 8-bucket NNUE-style evaluator
# with the incremental ("efficiently updatable") accumulator. Random int8 weights.
import random

random.seed(0)
HIDDEN, BUCKETS = 64, 8
PIECES = "PNBRQK"

def feature(colour, piece, square):           # colour 0 = ours, 1 = theirs
    return colour * 384 + PIECES.index(piece) * 64 + square   # 2 x 6 x 64 = 768

W = [[random.randint(-127, 127) for _ in range(HIDDEN)] for _ in range(768)]
B = [random.randint(-64, 64) for _ in range(HIDDEN)]
OUT = [[random.randint(-127, 127) for _ in range(HIDDEN)] for _ in range(BUCKETS)]

def refresh(features):                        # full recompute: sum of active rows
    acc = B[:]
    for f in features:
        acc = [a + w for a, w in zip(acc, W[f])]
    return acc

def update(acc, removed, added):              # a quiet move touches only two rows
    return [a - r + n for a, r, n in zip(acc, W[removed], W[added])]

def evaluate(acc, piece_count):
    bucket = (piece_count - 2) // 4           # 2..32 pieces -> buckets 0..7
    act = [min(max(a, 0), 255) ** 2 for a in acc]   # SCReLU on an int scale
    return sum(x * w for x, w in zip(act, OUT[bucket])) // (255 * 255), bucket

# A small position: our K g1, R a1, pawns f2 g2 h2; their K g8, Q d8, pawns f7 g7 h7.
sq = lambda s: (ord(s[0]) - 97) * 8 + int(s[1]) - 1    # a1 = 0, a2 = 1, ... h8 = 63
pos = [(0, "K", "g1"), (0, "R", "a1"), (0, "P", "f2"), (0, "P", "g2"), (0, "P", "h2"),
       (1, "K", "g8"), (1, "Q", "d8"), (1, "P", "f7"), (1, "P", "g7"), (1, "P", "h7")]
feats = [feature(c, p, sq(s)) for c, p, s in pos]

acc = refresh(feats)
print("eval before:", evaluate(acc, len(pos)))

# Play Ra1-d1: remove one feature, add one.
old, new = feature(0, "R", sq("a1")), feature(0, "R", sq("d1"))
acc_inc = update(acc, old, new)
acc_full = refresh([f for f in feats if f != old] + [new])
print("eval after :", evaluate(acc_inc, len(pos)))
print("incremental == full recompute:", acc_inc == acc_full)
print("rows summed: full =", len(feats), "| incremental = 2")
print("feature-transformer bytes at int8:", 704 * HIDDEN, "of", 64 * 1024, "allowed")
```

```console
eval before: (201, 2)
eval after : (65, 2)
incremental == full recompute: True
rows summed: full = 10 | incremental = 2
feature-transformer bytes at int8: 45056 of 65536 allowed
```

The incremental path gives the identical accumulator while touching 2 rows instead of 10 (32 in a full opening position). linrock's point is that with a 64-neuron layer the full recompute is already cheap, so he skipped the incremental machinery, saved the code bytes, and still gained about 100 Elo over the hand-written evaluation. At this budget, code is weights you did not ship.

### 4.3 The data: where reinforcement learning sneaks back in

linrock is explicit that "the most important aspect of the network strength was in data selection and processing". Three decisions stand out.

**The source.** "The best source of raw training data is Leela Chess Zero (lc0) reinforcement learning training runs." Leela is an AlphaZero-style engine trained by self-play, the lineage covered in the [MuZero post](/blog/machine-learning/reinforcement-learning/muzero-mastering-games-without-rules). Its training games carry both a search-backed value estimate for each position and the final outcome. Surprisingly, data from the smaller ResNet runs T77 and T79 made better NNUE training data than data from larger networks.

**The curriculum.** "First, training on weaker data from scratch, then training with the strongest data later leads to stronger networks than directly training on the strongest data from scratch." Stage 1 ran 100 superbatches, 10 billion positions, scored by a low-node (5k nodes) Stockfish search. Stage 2 resumed from that checkpoint for 120 superbatches, 12 billion positions from lc0, trained on a blend of Leela's average value Q and the game result (win, draw, loss). Both stages used AdamW with a learning rate decaying linearly to zero, in the bullet trainer. Because identical settings still gave networks of varying strength, he reran training from scratch several times and kept the best.

**The filters.** A histogram of Leela positions by piece count is lopsided: a spike at 32 (every game starts from the same position) and a zigzag favouring even counts (recaptures follow captures). He ported Stockfish's stochastic skipping into his data tool to flatten that distribution at training time, and also skipped positions whose score already matched the game result, skipped the first 28 plies of every game, and kept positions where a piece sacrifice is the best move.

Read as an ML engineer, this is distillation: the teacher is an RL-trained network plus its search, the student is a 64-neuron layer, and the effort went into which examples the student sees. It is the [offline RL](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) lesson in miniature: with a fixed dataset, the dataset is the model.

### 4.4 The bytes: compression as a design objective

![Three compression tricks: zero impossible weights, transpose the weight matrix so similar values sit together, and map 16-bit weights to 8-bit codes through a lookup table](/imgs/blogs/kaggle-efficient-chess-ai-solutions-5.webp)

Here linrock treated the compressor as part of the model. He tracked the archive size under gzip, zopfli, bz2, xz and 7z for every candidate, because "there were tradeoffs to make between size and strength". The figure shows the three tricks that bought the most.

**Zero what cannot happen.** Pawn weights for ranks 1 and 8, and the king weights for the mirrored half, are never used. He could have deleted those inputs, but "simply zeroing unused weights improved compressibility without an increase in code complexity". A run of zeros costs a compressor almost nothing, and no extra indexing code had to ship.

**Transpose.** Stored one way, consecutive bytes jump between unrelated neurons. Transposed, they walk along one neuron's weights, which are correlated, and "sequential data with high correlation compresses more".

**Store 16-bit weights in 8 bits, losslessly.** His quantization constants (QA = 101, QB = 160) left most feature-transformer weights inside 8-bit range. Within each piece type, if there are at most 256 distinct values, each can be assigned an 8-bit code and decoded through a small table at load time. For groups slightly over 256, such as about 300 distinct values for "our queen", rare nearby values were merged. The result, in his words, is that "16-bit feature transformers can be compressed to 8-bit without elo regression", which in turn let him raise QA to the largest value that still fit.

The final archive was a 7z-compressed binary (7z existed inside the competition's Docker image, so the wrapper could unpack it at runtime) inside a zopfli tar.gz. His first sub-64 KiB NNUE build arrived only 1.5 weeks before the deadline.

### 4.5 The last 1.5 weeks: playing the environment

With a working build, he optimized for the real runtime, measuring win rates directly against Approvers and "Fix the bugs?" because the leaderboard was too noisy. Three choices:

- **Hash size as a bet.** A bigger transposition table gains Elo but raises error losses. He chose an 896 KB hash, accepting a "3-4% error loss rate" as borderline. A week after the deadline, an environment change raised everyone's error losses, especially near the RAM limit, and he says "luck favored me in the end".
- **Time management.** He tuned for sudden-death time controls with SPSA at 20 seconds rather than 10, to account for the delay and pondering, and raised Stockfish's `optimumTime` scaling from +1/4 to +1/3 and +2/5 in his final two submissions.
- **Leaving a loss alone.** Random delay caused time losses even on instant moves. He left them, because he "couldn't effectively measure the elo impact of countermeasures": an unmeasurable change is a coin flip added to your submission.

## 5. Runners-up and the best contrasting approach

### 5.1 2nd: Approvers, engineering for the exact time control

Approvers was two teams that merged: a Stockfish contributor (peregrineshahin) and a hobby engine author (rickonaut). They set out to optimize "the size limit, memory limit, tested time control (TC), and the opening book" together. Their four search features were all short-time-control specials: skipping odd root depths in iterative deepening, moving to the next root move after a fail-high, checking the clock inside quiescence search, and scaling moves-to-go dynamically as the clock runs out. Oddly, retuning around them let them add some very-long-time-control optimizations as well.

Their size work was compiler work. They switched from gcc to clang for smaller, equally fast binaries, disabled unrolling on individual loops, marked cold functions with `minsize`, `cold` and a separate text section, and removed the dependencies on `libm` and `lpthread` by writing their own replacements. The net (704 live inputs, 64 hidden with SCReLU, 8 buckets) was trained in three progressive stages, then tuned again with SPSA. Behind it sat about 20M games through OpenBench and over 1,250 branches of ideas.

### 5.2 3rd: Fix the bugs?, the hand-crafted baseline that led for weeks

Andrew Grant writes chess.com's Torch engine; Kim Kahre worked on Torch and Koivisto. Grant's first move was to submit a pruned version of his own engine, Ethereal, with its network removed and a hand-crafted evaluation, as a baseline. It "was able to quickly reach the top of the event, and stayed there for quite some time", until Stockfish forks took over, which he expected: "the winning solution(s) would all be CFish forks".

Their final engine, KaggleFish, made two different bets from linrock's. First, **search patches**: they backported post-2021 discoveries and measured each, for example pawn correction history (+11 Elo), non-pawn correction history (+11), counter-move bonus (+9) and deeper late-move reductions (+7). Second, a **larger, more structured net**: two feature transformers per side, one over all pieces and one over only the friendly king and all pawns, followed by three small layers (8, 16 and 1 outputs) with piece-count copies and a material "skip neuron". They then tuned the network's later-layer weights with SPSA, treating real games as a post-training loss. They tuned "every single search parameter and time management parameter" on about 816 threads (their own machines, donated hardware and, in the final days, Google Cloud), for about 38M games in total.

### 5.3 How close was it? Putting a number on the coin flip

After all three repos were public, Approvers played each rival 40,000 games under Kaggle-like conditions. Approvers came out ahead of both: linrock scored 3.95 Elo below them, Fix the bugs? 3.43 below.

![Left: both rivals sit about 4 Elo below Approvers with error bars that never reach zero; right: the number of games needed to resolve an Elo gap grows as one over the gap squared](/imgs/blogs/kaggle-efficient-chess-ai-solutions-6.webp)

So the 2nd-place engine was, if anything, slightly the strongest of the three. The right panel explains how that is possible. Elo is a log-odds transform of the score $s$, $\text{Elo} = -400 \log_{10}(1/s - 1)$, and the number of games needed to resolve a gap of $\Delta$ Elo grows as $1/\Delta^2$. The toy below recomputes the published numbers from the raw win, loss and draw counts.

```python
# Illustrative toy: how many games does it take to see a small Elo gap?
# Inputs are the published W/L/D counts from the 2nd-place writeup's post-competition test.
import math

def elo(score):
    return -400 * math.log10(1 / score - 1)

def summarize(name, w, l, d):
    n = w + l + d
    s = (w + 0.5 * d) / n
    var = (w + 0.25 * d) / n - s * s          # per-game variance of the score
    slope = 400 / (math.log(10) * s * (1 - s))  # Elo per unit of score near s
    half = 1.96 * math.sqrt(var / n) * slope    # 95% half-width, trinomial model
    print(f"{name:28s} n={n:6d} score={s:.4f} elo={elo(s):+7.2f} +-{half:.2f} draw={d/n:.0%}")
    return math.sqrt(var) * slope

sd_elo = summarize("linrock vs Approvers", 7577, 8032, 24391)
summarize("Fix the bugs? vs Approvers", 8195, 8590, 23217)
summarize("Approvers vs Stockfish dev", 136, 2012, 1622)

print("\ngames for a 95% interval narrower than the gap (per-game sd from row 1):")
for gap in (1, 2, 4, 10, 20, 50):
    games = (1.96 * sd_elo / gap) ** 2
    print(f"  gap {gap:3d} Elo -> {games:9,.0f} games")
```

```console
linrock vs Approvers         n= 40000 score=0.4943 elo=  -3.95 +-2.13 draw=61%
Fix the bugs? vs Approvers   n= 40002 score=0.4951 elo=  -3.43 +-2.21 draw=58%
Approvers vs Stockfish dev   n=  3770 score=0.2512 elo=-189.74 +-8.37 draw=43%

games for a 95% interval narrower than the gap (per-game sd from row 1):
  gap   1 Elo ->   180,944 games
  gap   2 Elo ->    45,236 games
  gap   4 Elo ->    11,309 games
  gap  10 Elo ->     1,809 games
  gap  20 Elo ->       452 games
  gap  50 Elo ->        72 games
```

The point estimates match the writeup. The intervals come out a little wider than the published ±1.90 and ±1.97 because the toy treats games as independent, while the writeup's pentanomial model scores colour-swapped pairs together. Either way, a 4 Elo gap needs on the order of 11,000 games to resolve, and a live ladder spreads its games across 1,120 teams. linrock's own verdict on the final days was that "due to high variance, luck favored me". Approvers' was blunter: "it came down to pure luck due to a highly unstable rating system". The third line shows how strong these 64 KiB engines are: about 190 Elo below a Stockfish development build at 10 seconds per game.

### 5.4 The best contrasting approach: there was none

Elsewhere in this series, this section covers the best agent from the losing family. Here the source bank lists no reinforcement-learning agent in the top 10. The closest thing to a contrast is the 3rd-place team's hand-crafted Ethereal, which led the early leaderboard and was then overtaken. RL's contribution was the training data: Leela's self-play games, filtered and distilled into the winner's 64-neuron layer.

## 6. What did not work

- **Training on Leela data, for the 3rd-place team.** The same data that carried the winner did not help Fix the bugs?: knowledge distillation from stronger data or networks, staged prune-and-retrain, and "using more widely used datasets like those made available by the Leela Chess Zero project" all failed to beat their first attempts on Grant's own Ethereal self-play data. Grant offers two explanations: "a bias towards the existing system" and how little "can be done with a mere ~48kb". Data quality is relative to your pipeline, not absolute.
- **Modern Stockfish as-is.** Recent improvements target strong networks at long time controls and, per linrock, "would perform worse" here.
- **Variable-length encoding.** linrock tried LEB128 for the network weights; "its compression still wasn't high enough". The lookup-table remap replaced it.
- **The better compressor that would not run.** The 3rd-place team could not get 7z decompression working in the Kaggle environment and shipped xz; linrock found the 7z binary inside the Docker image and used it.
- **Living near the RAM limit.** Fix the bugs? measured that doubling their 768 KB hash was worth 14 Elo and that they could have added 1,024 KB more, but stayed well under the limit in case the environment changed. It did, a week after the deadline.

## 7. Lessons that transfer

1. **Under a hard size cap, data beats architecture.** The winner's engine was the simplest of the three; his edge was data selection, a weak-to-strong curriculum and repeated training runs.
2. **Compressibility is a design objective.** Zeroed impossible weights, transposed layouts and lossless 16-to-8-bit remaps each bought bytes, and bytes bought network capacity. Measure the compressed artifact, not the parameter count.
3. **Optimize for the deployment regime, not the benchmark you know.** Approvers' four features "hurt the performance in long time controls" and won here. linrock tuned at 20 seconds because of how delay and pondering behaved in this environment.
4. **Use statistically sound A/B tests.** SPRT for keep-or-drop decisions, SPSA for constants. Single-digit Elo gains are invisible without thousands of games per test.
5. **When the leaderboard is noise, stop reading it.** linrock measured head-to-head win rates against the two rivals instead. Approvers' final test showed the ladder could not separate the top three.
6. **Reinforcement learning can win without entering.** Leela's self-play data was the winner's most valuable input. RL produced the teacher; supervised distillation produced the agent.

### If you enter a competition like this

- Build the measurement loop first: a local match runner with the real clock, memory and opening set, and an SPRT harness.
- Find the strongest existing system and measure what each of its parts is worth under your budget before writing anything new.
- Track the compressed size of every build, with every available compressor, and check which decompressors actually exist at runtime.
- Treat resource limits as gradients: measure forfeit rate against memory and time, pick a point deliberately, and leave margin for environment changes.
- Spend the model budget on data quality and curriculum before width or depth.

## 8. References

**Competition**

- [Competition overview (rules, constraints, prizes, timeline)](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/overview/description)
- [Final leaderboard](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/leaderboard)

**Writeups by rank**

- 1st, linrock: [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/linrock-my-solution-cfish-nnue-data-1st)
- 2nd, Approvers: [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/approvers-approvers-submission-2nd)
- 3rd, Fix the bugs?: [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/fix-the-bugs-fix-the-bugs-solution-write-up-3rd)

**Code**

- 1st, linrock: [minifish (GitHub)](https://github.com/linrock/minifish)
- 2nd, Approvers: [Approvers (GitHub)](https://github.com/peregrineshahin/Approvers)
- 3rd, Fix the bugs?: [KaggleFish (GitHub)](https://github.com/AndyGrant/KaggleFish)

**Papers and other sources**

- [FIDE launch announcement](https://www.fide.com/news/3312)
- Series context: [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work)
