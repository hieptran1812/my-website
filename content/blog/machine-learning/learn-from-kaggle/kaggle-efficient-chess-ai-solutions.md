---
title: "Efficient Chess AI Challenge: how alpha-beta and a 45 KB neural net won Kaggle's chess competition"
date: "2026-12-03"
publishDate: "2026-12-03"
description: "FIDE and Google's Kaggle chess competition capped every engine at 64 KiB compressed, 5 MiB of RAM and one CPU core. The top three were veteran engine authors running stripped Stockfish ports with tiny NNUE evaluators. This post opens the published repositories: the winner's weights and compression, the runners-up's ablation logs, and why the final order was decided inside the noise."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "chess", "nnue", "alpha-beta", "stockfish", "model-compression", "sprt"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 48
---

> **TL;DR.** The FIDE & Google Efficient Chess AI Challenge (Nov 2024 to Mar 2025, 1,120 teams, 50,000 US dollars in prizes) was ordinary chess with an extraordinary budget: the whole submission had to fit in **64 KiB compressed**, run in **5 MiB of RAM** on **one 2.20 GHz core**, and play a game in **10 seconds**. linrock won with "minifish", a stripped-down Cfish (the C port of Stockfish) driven by a single-hidden-layer NNUE trained on 22 billion positions, the last 12 billion of them drawn from Leela Chess Zero's reinforcement-learning runs. The 2nd and 3rd place teams built the same kind of engine, and in 40,000 games after the deadline the top three sat within about 4 Elo of each other. **Family: Search.** **The one lesson:** under a hard size cap, the scarce resource is bytes, and every decision (architecture, data, compiler, compressor) becomes a decision about what those bytes buy.

![Approach strip: the Search box is lit, the other four families are grey](/imgs/blogs/kaggle-efficient-chess-ai-solutions-1.webp)

The strip above is the series' running scoreboard: five families of agent, with the winner's lit. Here the light sits on Search, and it is worth one sentence on why it is not Hybrid: every top engine contains a small learned network, but that network only scores leaf positions, while the move itself is chosen by alpha-beta search, the same family that won [ConnectX](/blog/machine-learning/learn-from-kaggle/kaggle-connectx-solutions). The learned part is a better ruler, not a different decision procedure.

The question this competition answers: when the model must fit in a budget smaller than a favicon, do you still want a neural network? All three winners said yes, for reasons that are about data and compression more than architecture.

## 1. The game in 60 seconds

![The game card: a standard chessboard with the budget annotated: 10 s per game, 0.1 s delay, one core, 5 MiB RAM, 64 KiB submission](/imgs/blogs/kaggle-efficient-chess-ai-solutions-2.webp)

It is standard chess: your agent receives the position and returns one legal move. Openings come from a random set, each pairing plays twice with colours swapped, and threefold repetition or the 50-move rule is an automatic draw.

The unusual part is everything around the board. Each game gives you **10 seconds in total**, not per move, with a 0.1 second simple delay on each move that is not banked if you leave it unused. You get **one dedicated 2.20 GHz CPU core**, **5 MiB of RAM**, and a **64 KiB compressed submission**: engine binary, network weights and Python wrapper all together. Kaggle ranked agents with a Gaussian skill rating starting at μ = 600 and reset the leaderboard at the final submission deadline (Feb 11, 2025); the final games ran until Mar 6.

In RL terms the reward is +1, 0 or -1 at the end of a long game and zero everywhere else, exactly what [Monte Carlo credit assignment](/blog/machine-learning/reinforcement-learning/monte-carlo-methods-in-rl) struggles with; but nothing is hidden once the opening is set, so lookahead works.

## 2. What made it hard

Stockfish is, in the 3rd-place writeup's words, "the strongest chess engine available in both private or public by a significant margin". The difficulty: modern Stockfish is built for a different world.

![Log-scale size chart: a modern Stockfish network is about 70 MB compressed, the whole submission cap is 64 KiB, the 2nd and 3rd place nets were about 45 and 48 KB](/imgs/blogs/kaggle-efficient-chess-ai-solutions-3.webp)

**Size.** linrock describes modern Stockfish as "optimized for strong nnue (~70mb compressed weights) evaluations at long time controls". The cap was 65,536 bytes for everything. That is about 1,068 times smaller than the network alone. The 2nd-place network was "around 45 KB" and the 3rd-place team had "a mere ~48kb worth of neural network weights", so in both cases the network was the largest single item in the submission and the engine had to shrink to make room. Andrew Grant of the 3rd-place team puts the stakes plainly: "Reducing the size of the binary by another kb would allow for another one plus kb of weights", and if any of the top three "were to have been allowed 128kb, they would have won the competition by a mile".

**Memory.** 5 MiB of RAM must hold the engine, its tables and the transposition table (the hash of already-searched positions). Worse, linrock measured that the limit behaved like a gradient, not a wall: "error losses increase with higher RAM usage". Every extra kilobyte of hash bought Elo and also raised the chance of forfeiting a game.

**Time.** Ten seconds for a whole game is a very short time control. Many search improvements of recent years only pay off with long thinking times, and some actively hurt at short ones. The 2nd-place team called their four key search features ones that "hurt the performance in long time controls".

**Noise.** The leaderboard was a skill rating over a finite number of games among engines that were very close in strength. We will put a number on that in section 5.

Nobody won with a new algorithm; the winners knew which Stockfish features earned their bytes, and had the testing infrastructure to prove it.

## 3. The scorecard

| Rank | Team | Family | Key idea | Source |
|---|---|---|---|---|
| 1 | linrock | Search (alpha-beta + small NNUE) | Stripped Cfish, a basic engine; the strength "hidden in the network weights": Lc0 data, curriculum training, compression-aware weight layout | [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/linrock-my-solution-cfish-nnue-data-1st), [repo](https://github.com/linrock/minifish) |
| 2 | Approvers | Search (alpha-beta + NNUE) | Four short-time-control search features, clang size work, three-stage Lc0-trained net, about 20M test games | [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/approvers-approvers-submission-2nd), [repo](https://github.com/peregrineshahin/Approvers) |
| 3 | Fix the bugs? (Andrew Grant, Kim Kahre) | Search (alpha-beta + NNUE) | Ethereal baseline, then "KaggleFish": Cfish plus backported search patches and a dual-feature-transformer net, about 38M test games | [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/fix-the-bugs-fix-the-bugs-solution-write-up-3rd), [repo](https://github.com/AndyGrant/KaggleFish) |
| 4 | nagiss | Search (alpha-beta + HCE + tiny MLP) | Stockfish 16 hand-crafted eval plus a 2,489-parameter correction network, added at half weight | [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/nagiss-4th-place-solution), [repo](https://github.com/Lgeu/kaggle-stockfish) |
| 5 | A (Rafbill) | Search (alpha-beta + NNUE) | Obsidian engine; a 768 to 128 input layer stored at the cost of 768 to 64 by mirror weight sharing | [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/a-my-solution-5th-place), [repo](https://github.com/Rafbillpc/kaggle-chess) |
| 6 | SSE | Search (alpha-beta + NNUE) | C rewrite of the Alexandria engine, C standard library cut out, 80-neuron net with a divisor per piece-square row | no writeup, [repo](https://github.com/PGG106/SSE) |
| 7 | Noggenfogger | Search (alpha-beta + HCE) | Cfish with int8 history tables, correction histories and backported Stockfish commits | [forum post](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/discussion/566888), [repo](https://github.com/HappyPotatoman/Noggenfogger) |
| 8 | Ascalon | unknown | no writeup | no writeup |
| 9 | ymg_aq | Search (alpha-beta + HCE) | Cfish moved to Stockfish 16 search, then a home-made SPSA script | [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/ymg-aq-9th-place-solution-cfish-simple-spsa), [repo](https://github.com/ymgaq/Cfish_kaggle) |
| 10 | Niboshi | Search (alpha-beta + NNUE) | A 15x15 convolution in place of the feature transformer | [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/niboshi-niboshi-s-solution), [repo](https://github.com/chettub/Niboshi) |

**9 writeups found, all covered**: eight on the competition's writeups tab (1st, 2nd, 3rd, 4th, 5th, 9th, 10th and 49th) and one forum post (7th). 6th place published code only, and a community [index thread](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/discussion/562764) collects the top repositories.

Prizes were 15k, 10k, 10k, 10k and 5k US dollars for places 1 to 5. No reinforcement-learning agent finished in the top 10. RL entered the competition only one step removed: the networks of ranks 1 and 2 were trained on positions from Leela Chess Zero's self-play runs.

## 4. The winning solution, explained

linrock came from Stockfish development, with a fishtest server and NNUE training data from earlier work. He admits his "engine code ended up being more basic and less sophisticated than others in the top 3", and that "much of the strength was hidden in the network weights". The weights, the training config and the decoder are all in the [minifish repo](https://github.com/linrock/minifish), so this section opens the file and looks. Where the published code and the writeup disagree, the text says so.

### 4.1 The engine: Cfish with the knives out

He started from Cfish because he "assumed binary size would be easier to minimize in a C codebase instead of C++". The first pass was deletion: tablebases and anything else not needed to play a 10-second game on one thread. The original 2020 NNUE architecture in Cfish was "too complex to fit in the size constraints", so he removed it entirely and first made progress porting Stockfish search patches on top of a hand-crafted evaluation (HCE). The network came later, built from scratch.

The search is classic alpha-beta (the [ConnectX post](/blog/machine-learning/learn-from-kaggle/kaggle-connectx-solutions) walks through it; the [Atari to AlphaGo overview](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago) places it beside learned alternatives). What the repo adds is how the binary was paid for. The [Makefile](https://github.com/linrock/minifish/blob/main/src/Makefile) sets the optimisation level per file: `-O3` only for evaluation, move picking, the network and the transposition table, `-O1` for board updates, and `-Oz` (smallest code) for the search itself. Profile-guided optimisation runs first, so the compiler knows which paths are hot.

**Assessment.** Building the *search* for size is a sharp bet: Approvers took the opposite one and removed the size attribute from their search as part of a speed patch that gained about 2 Elo. linrock's version buys room for weights at the cost of nodes per second. Nobody published the two options against each other in one engine, so which was right is unknown; that both reached the same strength suggests the trade is close to flat.

### 4.2 The network: one hidden layer over piece-square features

![The NNUE input: 12 boards of 64 squares, with impossible pawn squares and the mirrored king half removed, feeding 64 hidden neurons and 8 output buckets](/imgs/blogs/kaggle-efficient-chess-ai-solutions-4.webp)

An NNUE (efficiently updatable neural network) is a value function approximator in the sense of the [RL series' function-approximation post](/blog/machine-learning/reinforcement-learning/neural-networks-as-value-approximators): it maps a position to a single score. The figure shows the input side that linrock and the 2nd-place team share. The eight output buckets belong to the 2nd-place net; linrock shipped a single output.

The input is 768 binary features: one for each (colour, piece type, square) triple, 2 × 6 × 64. A position with 20 pieces lights 20 of them. Two facts shrink the useful set. Pawns can never stand on the first or last rank, so 16 squares per pawn plane are dead, 32 in total. And with **horizontal king mirroring**, whenever your king crosses the d/e file boundary the board is flipped left to right, so your king always lives on one half and 32 king squares are never used. That leaves 704 live inputs. The network is "dual-perspective": one 64-number accumulator from the side to move's point of view and one from the opponent's.

The size works out neatly: 704 inputs × 64 neurons at one byte each is 45,056 bytes. linrock's file on disk is 49,474 bytes, because he kept the 64 dead inputs as zeros; section 4.4 shows why that was nearly free.

Why does a layer this small work? Because the search does most of the thinking: the evaluation only needs to beat the hand-written one slightly at each leaf, and alpha-beta compounds that edge over every node it visits. linrock's measured result: "With good data, a simple network can be much stronger (+100 elo) than HCE even without implementing the easily-updatable (UE) part of nnue."

The "efficiently updatable" trick he mentions is the reason NNUE exists: a quiet move changes only two input features, so instead of recomputing the hidden layer you subtract one weight row and add another. Here is a toy version so you can see the mechanism; it is illustrative, not any team's code.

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

The incremental path gives the identical accumulator while touching 2 rows instead of 10 (32 in a full opening position). The quote says the gain over HCE existed *before* this trick was in place. The shipped engine does have it: `do_move` in [position.c](https://github.com/linrock/minifish/blob/main/src/position.c) updates both accumulators on every move and does a full refresh only when a king crosses between the d and e files, the moment when mirroring flips the whole board.

The output layer is short enough to read in full. This is from [nnue_fast.c](https://github.com/linrock/minifish/blob/main/src/nnue_fast.c) (derived from Cfish and Stockfish, GPL-3):

```c
for (uint8_t i = 0; i < numSimdCalls; ++i) {
  // our perspective
  v0 = max_epi16(ourAcc[i], vZero);
  v0 = min_epi16(v0, vQA);
  v1 = mullo_epi16(v0, ourOutputWeights[i]);
  v1 = madd_epi16(v1, v0);
  sum = add_epi32(sum, v1);
  // their perspective
  v0 = max_epi16(theirAcc[i], vZero);
  v0 = min_epi16(v0, vQA);
  v1 = mullo_epi16(v0, theirOutputWeights[i]);
  v1 = madd_epi16(v1, v0);
  sum = add_epi32(sum, v1);
}
int unsquared = vector_hadd_epi32(sum) / NETWORK_QA + NNUE.outputBias;
return (Value)((unsquared * NETWORK_SCALE) / (NETWORK_QA * NETWORK_QB));
```

- The `max` and `min` lines clip each accumulator value to the range 0 to QA, where QA = 101 stands for 1.0.
- The activation is the *square* of that clipped value (SCReLU). Computing `v * v * w` directly could overflow 16 bits, so the code multiplies `v * w` first, which fits, and lets `madd` multiply by `v` again while widening to 32 bits.
- The last two lines undo the scales: one QA for the square, then QA × QB, then multiply by 340 to reach engine units.

The whole neural evaluation is therefore a handful of vector instructions per perspective. [evaluate.c](https://github.com/linrock/minifish/blob/main/src/evaluate.c) then blends the result with material and damps it as the 50-move counter climbs, a small hand-written prior kept on top of the net.

**Assessment.** The architecture carries little of the credit: it is the starter network of the engine community, and rank 3 shipped a richer one for the same result. Its virtue is that a plain matrix compresses predictably and needs almost no code. It transfers well: when your model lives inside a search or a cascade, a weak but fast scorer beats a strong slow one far longer than intuition suggests.

### 4.3 The data: where reinforcement learning sneaks back in

linrock is explicit that "the most important aspect of the network strength was in data selection and processing". Three decisions stand out.

**The source.** "The best source of raw training data is Leela Chess Zero (lc0) reinforcement learning training runs." Leela is an AlphaZero-style engine trained by self-play, the lineage covered in the [MuZero post](/blog/machine-learning/reinforcement-learning/muzero-mastering-games-without-rules). Its training games carry both a search-backed value estimate for each position and the final outcome. Surprisingly, data from the smaller ResNet runs T77 and T79 made better NNUE training data than data from larger networks.

**The curriculum.** "First, training on weaker data from scratch, then training with the strongest data later leads to stronger networks than directly training on the strongest data from scratch." The [published config](https://github.com/linrock/minifish/blob/main/training/HL64-q96-q144-hm--S2-T77novT79-lr125--S1-pdist-no-wm-lr15.rs) fills in the numbers:

| | Stage 1 | Stage 2 |
|---|---|---|
| Data | Stockfish search at 5k nodes, 10 files | Lc0 runs T77 and T79, 12 files |
| Positions seen | 100 superbatches, 10 billion | 120 superbatches, 12 billion |
| Learning rate (linear to 0) | 0.0015 | 0.000125 |
| Weight of the game result in the target | 0 | ramps from 0 to 0.1 |
| Shared | batch 16,384, AdamW, weight decay 0.01, clip ±1.98 | same |

Two details are easy to miss in the prose. Stage 2 uses a learning rate 12 times smaller, so it is a fine-tune rather than a second training. And the game result never exceeds a tenth of the target, so the network learns almost purely from Leela's *opinion* of a position, not from who won. The [bullet](https://github.com/jw1912/bullet) trainer did the work; the filtered data is [public](https://huggingface.co/datasets/linrock/bullet-training-data), 306 GB compressed. Because identical settings still gave networks of varying strength, he reran training from scratch several times and kept the best.

**The filters.** Leela positions pile up at 32 pieces (every game starts there) and at even counts (recaptures follow captures), so he ported Stockfish's stochastic skipping to flatten the distribution. He also skipped the first 28 plies of every game and dropped winning or even captures while keeping sacrifices, because a normal capture is resolved by search and teaches a static evaluator nothing. One filter deserves a warning. The writeup describes skipping positions where the result is "likely to match the position score"; the code in his [Primer fork](https://github.com/linrock/Primer) skips with probability `1 - score_result_prob()`, which drops positions whose result is *unlikely* given the score. If you copy this, copy the code: it removes noisy labels (a winning position that was later blundered), not easy ones.

**Why it worked here.** Read as an ML engineer, this is distillation: the teacher is an RL-trained network plus its search, the student is a 64-neuron layer, and the effort went into which examples the student sees. A model with about 45,000 useful weights underfits 22 billion positions hopelessly, so more data of the same kind cannot help. What matters is that no capacity is wasted on positions that search would resolve anyway or on labels that contradict the board. It is the [offline RL](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets) lesson in miniature.

**Assessment.** linrock credits data above everything else, but published no per-filter Elo, and the repo's nine commits all date from after the deadline. The rest of the podium complicates the claim: Approvers trained on Lc0 data too, with game results switched off entirely, while rank 3 found Lc0 data no better than their own. Good data was necessary; *this* data was not.

### 4.4 The bytes: compression as a design objective

![Three compression tricks: zero impossible weights, transpose the weight matrix so similar values sit together, and map 16-bit weights to 8-bit codes through a lookup table](/imgs/blogs/kaggle-efficient-chess-ai-solutions-5.webp)

Here linrock treated the compressor as part of the model. He tracked the archive size under gzip, zopfli, bz2, xz and 7z for every candidate, because "there were tradeoffs to make between size and strength". The figure shows the three tricks. The next one shows why they work, using the weights he actually shipped.

![One neuron of the shipped winner's network drawn as four chessboards of weights: values change slowly from square to square, dead pawn ranks and the dead king half are zero](/imgs/blogs/kaggle-efficient-chess-ai-solutions-15.webp)

This is hidden neuron 54, decoded from the network file. An enemy queen adds about +125 across most of the board, one of our knights about -48, and neighbouring squares barely differ. This neuron is mostly a material counter, with one sharp exception: a queen on our back rank or in the a1 corner flips the sign.

**Transpose.** Stored the way a trainer writes it, consecutive bytes jump between unrelated neurons. Transposed, they walk across one neuron's board. Over the whole network we measured the average jump between consecutive weights: 15.8 in the first order, 5.2 in the second. "Sequential data with high correlation compresses more."

**Zero what cannot happen.** Pawn weights for ranks 1 and 8, and the king weights for the mirrored half, are never used. He could have deleted those inputs, but "simply zeroing unused weights improved compressibility without an increase in code complexity". We checked: physically removing those 4,096 bytes would shrink the xz-compressed file by only 244 bytes, and the index arithmetic to skip them would eat some of that.

**Store 16-bit weights in 8 bits, losslessly.** His quantization constants (QA = 101, QB = 160) left most feature-transformer weights inside 8-bit range. Within each piece type, if there are at most 256 distinct values, each can be assigned an 8-bit code.

![The byte codes minus 128 to minus 125 never occur as real pawn weights, so the decoder reads them as minus 200, minus 196, minus 148 and minus 142; all other codes mean themselves](/imgs/blogs/kaggle-efficient-chess-ai-solutions-17.webp)

In the shipped file only 160 of 49,152 weights fall outside the signed 8-bit range, and 128 of those belong to "our queen". Each out-of-range value takes over a byte that no other weight in its group uses. The decoder in [nnue_init.c](https://github.com/linrock/minifish/blob/main/src/nnue_init.c) is a table plus a transposed read, condensed here (comments and most table rows cut):

```c
static int16_t map_unused_8bit_to_actual_16bit_weight(int piece_type, int pov, int8_t value) {
  int16_t m[6][2][256];
  memset(m, 0, sizeof(m));
  // our pawn
  m[0][0][0] = -200;
  m[0][0][1] = -196;
  /* ... 59 more entries ... */
  int index = (int)value + 128;
  if (index >= 0 && index < 256) {
    int16_t mapped_value = m[piece_type][pov][index];
    if (mapped_value != 0)
      return mapped_value;
  }
  return (int16_t)value;
}

/* loop order: perspective, piece, neuron i, square sq */
idx = COLOR_NB * pt * SQUARE_NB * HIDDEN_WIDTH
    + pov * SQUARE_NB * HIDDEN_WIDTH
    + i * SQUARE_NB
    + sq;
NNUE.featureTransformerWeights[pov][pt][sq][i] =
  map_unused_8bit_to_actual_16bit_weight(pt, pov, nnue_data_8bit[idx]);
```

The first block builds a mostly empty table; a zero entry means "this byte is an ordinary weight". So byte -128 in the pawn group decodes to -200, while byte -46 decodes to -46. In the second block, `sq` is the fastest-moving index on disk (one neuron's board, contiguous) while `[sq][i]` puts neurons together in memory, which is what the vector code wants. The disk layout serves the compressor, the memory layout serves the CPU, and one loop at start-up converts between them.

The writeup also describes merging rare nearby values when a group exceeds 256. The shipped net did not need it: the largest group ("their queen") has 226 distinct values, and decoding the 8-bit file reproduces the 16-bit one exactly.

How much did each trick buy? linrock published no table, so we compressed his files in each layout (Python's zlib, lzma and bz2, bytes for the whole network):

| Layout of the same network | Raw | deflate | xz | bz2 |
|---|---|---|---|---|
| 16-bit, trainer order | 98,752 | 44,828 | 36,440 | 37,562 |
| 16-bit, transposed | 98,752 | 40,349 | 32,584 | 31,405 |
| 8-bit codes, trainer order | 49,474 | 34,098 | 31,992 | 36,165 |
| **8-bit codes, transposed (shipped)** | 49,474 | 33,359 | **28,664** | 30,363 |

Read it as an ablation. From the naive 16-bit file to the shipped one, xz drops 7,776 bytes, about an eighth of the entire submission, without changing a single evaluation. And the tricks depend on the compressor: transposing the 8-bit file saves 3,328 bytes under xz and only 739 under deflate.

![Bytes saved by transposing three teams' networks: a few hundred bytes under deflate, between 3 and 5.4 KB under LZMA](/imgs/blogs/kaggle-efficient-chess-ai-solutions-16.webp)

The same asymmetry appears in the other two podium networks. That makes linrock's last packaging trick the one that unlocks the rest. Kaggle accepted only `tar.gz`, whose deflate cannot exploit the layout. He noticed that `7z` was installed inside the competition's Docker image, so `main.py` unpacks an inner 7z archive at runtime, and the outer archive is just a wrapper made with zopfli.

Here is a toy you can run to see all three effects on synthetic weights.

```python
# Illustrative toy, not linrock's code: why weight order and byte codes matter to a compressor.
import lzma, random, zlib

random.seed(7)
NEURONS, SQUARES = 64, 64

# One piece type. Each neuron is a smooth 8x8 "heat map" plus a little noise,
# and a few squares are strong enough to fall outside the signed 8-bit range.
W = []
for n in range(NEURONS):
    base = random.uniform(-60, 60) if n else -150          # neuron 0 plays "queen counter"
    dr, df = random.uniform(-6, 6), random.uniform(-6, 6)
    W.append([round(base + dr * (s // 8 - 3.5) + df * (s % 8 - 3.5) + random.gauss(0, 1))
              for s in range(SQUARES)])

by_neuron = [w for row in W for w in row]                          # one board after another
by_square = [W[n][s] for s in range(SQUARES) for n in range(NEURONS)]  # as a trainer stores it

def encode(weights):
    """Losslessly map the distinct 16-bit values of this piece onto 8-bit codes."""
    inside = {w for w in weights if -128 <= w <= 127}
    free = [c for c in range(-128, 128) if c not in inside]        # codes no weight uses
    outside = sorted(set(weights) - inside)
    assert len(outside) <= len(free), "more than 256 distinct values: merge some first"
    escape = {}
    for w in outside:                                              # low codes for low values
        code = free.pop(0) if w < 0 else free.pop()
        escape[w] = code
    return bytes((escape.get(w, w)) & 0xFF for w in weights), {c: w for w, c in escape.items()}

def decode(blob, table):
    signed = (b - 256 if b > 127 else b for b in blob)
    return [table.get(c, c) for c in signed]

codes, table = encode(by_neuron)
print("weights outside int8:", sum(not -128 <= w <= 127 for w in by_neuron),
      "| escape codes used:", len(table))
print("lossless round trip :", decode(codes, table) == by_neuron)

as16 = lambda ws: b"".join(w.to_bytes(2, "little", signed=True) for w in ws)
LZ = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME}]
print(f"{'layout':28s}{'raw':>7s}{'deflate':>9s}{'lzma':>7s}")
for name, blob in [("int16, by square", as16(by_square)), ("int16, by neuron", as16(by_neuron)),
                   ("8-bit codes, by square", encode(by_square)[0]),
                   ("8-bit codes, by neuron", codes)]:
    print(f"{name:28s}{len(blob):7d}{len(zlib.compress(blob, 9)):9d}"
          f"{len(lzma.compress(blob, lzma.FORMAT_RAW, filters=LZ)):7d}")
```

```console
weights outside int8: 63 | escape codes used: 31
lossless round trip : True
layout                          raw  deflate   lzma
int16, by square               8192     5299   3754
int16, by neuron               8192     4332   3189
8-bit codes, by square         4096     3788   3740
8-bit codes, by neuron         4096     3623   3075
```

The ordering matches the real network: 8-bit codes help, neuron order helps, and neuron order helps LZMA far more than deflate.

The bytes freed were spent on precision. linrock trained at QA = 96, then requantised the same checkpoint without retraining to QA = 101 and QB = 160, "the largest QA I could fit". His first sub-64 KiB NNUE build arrived only 1.5 weeks before the deadline, and he later found ideas worth "another 1kb+" that he had overlooked.

**Assessment.** This is the most transferable part of the solution: it is lossless, it takes an afternoon, and it applies to any small model shipped through a compressor. Its limits are equally clear. It depends on smooth structure along some axis (squares here), and it pays only with an LZMA-class compressor.

### 4.5 The last 1.5 weeks: playing the environment

With a working build, he measured win rates directly against Approvers and "Fix the bugs?", since the leaderboard was too noisy. Four choices:

- **Hash size as a bet.** A bigger transposition table gains Elo but raises error losses. He hard-coded 896 KB, accepting a "3-4% error loss rate" as borderline. After the deadline an environment change raised everyone's error losses; in the [forum post-mortem](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/discussion/566881) he reports his own going from 3% to over 8%. "Luck favored me in the end."
- **Time tuning.** He tuned sudden-death time management with SPSA at 20 seconds rather than 10, to account for delay and pondering.
- **Pondering time.** Thinking on the opponent's turn means the engine can afford longer thinks. He raised the standard bonus on the target time from +1/4 to +1/3 in one final submission and +2/5 in the other.
- **Leaving a loss alone.** Random delay caused time losses even on instant moves. He left them: he "couldn't effectively measure the elo impact of countermeasures".

**Assessment.** The hash bet is the one decision here that could have lost the competition. Rank 3 measured a doubled hash at +14 Elo and still declined to spend its spare memory. linrock took the risk, the environment moved against him, and he won anyway. Judge the decision, not the outcome: on a platform that had already changed once, the margin was the better choice.

### 4.6 What carried the win

Ranking his ingredients by the evidence available: replacing the hand-crafted evaluation with a network is the big one (+100 Elo by his own measurement). Compression made that possible inside the cap. Data quality decided how good the network was, though without a published ablation. The search was, by his own account, behind his rivals'. Against rank 2 none of this amounted to a measurable advantage, which is the subject of section 5.3.

## 5. Runners-up, the gold-medal tier and the best contrasting approach

### 5.1 2nd: Approvers, engineering for the exact time control

Approvers was two teams that merged: a Stockfish contributor (peregrineshahin) and a hobby engine author (rickonaut). They set out to optimize "the size limit, memory limit, tested time control (TC), and the opening book" together. Their [repo](https://github.com/peregrineshahin/Approvers) is the richest public record of the competition: 341 commits on `main`, over 1,250 branches, and test results in the commit messages.

**The four short-time-control features.** The writeup lists them in a sentence each; the code shows how blunt they are.

![Root depth ladder from 1 to 10: a standard engine visits every depth, Approvers' version greys out the odd ones so the clock reaches deeper even depths sooner](/imgs/blogs/kaggle-efficient-chess-ai-solutions-7.webp)

The first two live in one loop. This is [search.c](https://github.com/peregrineshahin/Approvers/blob/main/src/search.c) (GPL-3, comments trimmed):

```c
while ((pos->rootDepth += 2) < MAX_PLY && !Thread.stop
       && !(Limits.depth && pos->rootDepth > Limits.depth))
{
    totBestMoveChanges /= 2;
    if (pos->rootDepth >= 4)
    {
        Value previousScore = pv->score;
        delta               = d_v1;
        alpha               = max(previousScore - delta, -VALUE_INFINITE);
        beta                = min(previousScore + delta, VALUE_INFINITE);
    }
    while (true)
    {
        bestValue = search(pos, ss, alpha, beta, pos->rootDepth, false, true);
        if (Thread.stop)
            break;
        if (bestValue > alpha)
            break;
        beta  = (alpha + beta) / 2;
        alpha = max(bestValue - delta, -VALUE_INFINITE);
        delta += delta / 4 + asd_v1;
    }
}
```

- `rootDepth += 2` is the whole depth-skipping feature. Depths 2, 4, 6 are searched, with no condition on the clock.
- From depth 4 on, the search starts with a narrow window (`alpha`, `beta`) around the last score, which prunes more.
- `if (bestValue > alpha) break;` is the fail-high feature. A normal engine that scores *above* the window searches the same depth again to learn the exact value. Here the good news is accepted as is and the time goes to the next iteration. Only a score *below* the window is re-searched, because that means the planned move may be bad.

The third feature checks the clock inside quiescence search (the capture-only search at the leaves), so one long capture sequence cannot overrun. The fourth scales the planning horizon: under one second the engine stops assuming 50 more moves and plans for `0.05 × remaining milliseconds`, 25 moves at 500 ms. Without it, the formula's per-move overhead (10 ms × 52 in the stock Cfish code) exceeds the clock at about half a second, and the engine plays instantly.

**The ablation log.** Every accepted patch went through SPRT. We pulled the results from the commit messages; where only win/loss/draw counts were printed, the Elo is computed from them.

![Horizontal bars of Elo gains with 95 percent error bars from the Approvers commit log, from pondering at almost 20 down to the last parameter tune at 1.35](/imgs/blogs/kaggle-efficient-chess-ai-solutions-18.webp)

| Date | Change | Elo (95%) | Games |
|---|---|---|---|
| Dec 16 | Skip odd root depths | not reported | |
| Dec 20 | Pawn correction history | +14.9 ± 7.0 | 2,842 |
| Dec 23 | Size attribute on cold functions | +0.1 ± 2.1 | 25,534 |
| Dec 27 | Clang size flags | +0.4 ± 2.4 | 20,956 |
| Dec 29 | Remove razoring | -0.3 ± 1.1 | 121,084 |
| Jan 5 | Non-pawn correction history | +9.3 ± 4.2 | 7,306 |
| Jan 6 | Rest of the network to int8 | +0.7 ± 4.7 | 5,812 |
| Jan 9 | Sudden-death horizon | +7.4 ± 3.9 | 10,206 |
| Jan 10 | Ponder the opponent's position | +19.6 ± 7.9 | 2,024 |
| Jan 12 | Bring razoring back | +2.9 ± 2.1 | 29,662 |
| Jan 19 | Clock check in quiescence (with a pruning change) | +2.9 ± 2.1 | 29,390 |
| Jan 30 | 8 output buckets | +3.2 ± 2.3 | 28,210 |
| Feb 2 | Retrain the net from the old net | +7.3 ± 3.8 | 10,000 |
| Feb 7 | SPSA, 200k games | +6.0 ± 3.2 | 10,616 |
| Feb 10 | Three-stage network | +7.1 ± 3.6 | 9,362 |
| Feb 10 | Last SPSA, 200k games | +1.4 ± 1.3 | 61,320 |

Only accepted patches reach `main`, and SPRT stops when a result looks good, so the point estimates run high and must not be summed. With that caveat, four things stand out.

1. **The biggest late gain deleted code.** The first pondering version guessed the opponent's reply and searched the position after it. [Commit 0799e52](https://github.com/peregrineshahin/Approvers/commit/0799e52) replaced it with searching the opponent's position itself, 1 line added and 23 removed. A guess pays only when it is right; searching the opponent's position fills the hash table for every reply. linrock and rank 3 kept the guess.
2. **Training recipe beat architecture.** Restarting training from an existing net and the three-stage recipe each measured about twice the gain of adding output buckets.
3. **Most tests bought safety, not strength.** By our count 66 of the 116 logged tests ask "is this removal harmless?", which is how a team frees bytes without bleeding Elo.
4. **Two of the four headline features have no Elo in the log.** Depth skipping entered with a benchmark number only, and the fail-high change predates the repo.

**The network.** It has the same 704 live inputs and 64 neurons, plus 8 output buckets chosen by `(piece_count - 2) / 4`, so an endgame and a middlegame get separate output weights. The [training config](https://github.com/peregrineshahin/Approvers/blob/main/training/config.rs) runs three stages of about 39 billion positions each, 118 billion in total against linrock's 22, on one filtered [Lc0 file](https://www.kaggle.com/datasets/linrock/1ee1aba5ed-test60-2020-test77-nov2021-2tb7p?select=test77-nov2021-2tb7p.min.dd.binpack) that linrock himself had published for Stockfish work. The game result has weight zero in all three stages. Weights are clipped to the int8 range during training, so no escape codes are needed.

**Size work.** They switched from gcc to clang, disabled unrolling on individual loops, marked cold functions with `minsize`, `cold` and a separate text section, and replaced `libm` and `lpthread` with their own functions. One opportunity was missed. The network ships in trainer order inside a plain zopfli-compressed tar, about 39.9 KB of a 64 KiB budget. Transposed and LZMA-packed, the same file is 33.1 KB in our measurement. That is over 6 KB of unused room, in a contest where the 3rd-place team valued every single kilobyte.

**Assessment.** This is the best-engineered entry of the three and, on the evidence of section 5.3, marginally the strongest. Its gains come from breadth: no single patch explains it. What transfers is the discipline, one change at a time with a stopping rule. The individual search features do not: the authors themselves say they "hurt the performance in long time controls".

### 5.2 3rd: Fix the bugs?, the richest network of the podium

Grant's first move was to submit a pruned version of his own engine, Ethereal, with its network removed and a hand-crafted evaluation, as a baseline. It "was able to quickly reach the top of the event, and stayed there for quite some time", until Stockfish forks took over, which he expected: "the winning solution(s) would all be CFish forks". The final engine, [KaggleFish](https://github.com/AndyGrant/KaggleFish), made two different bets from linrock's.

**Bet one: search patches.** Cfish stopped around 2021, so they backported later discoveries and measured each.

![Bars of measured Elo gains: pawn correction history +11, non-pawn correction history +11, counter-move bonus +9, deeper late-move reductions +7, and a hatched +14 for doubling the hash, never shipped](/imgs/blogs/kaggle-efficient-chess-ai-solutions-8.webp)

The writeup adds smaller ones: minor/major-piece correction history (+6), counter correction history (+6), mixing fail-soft and fail-hard (+6), a depth-based pruning margin (+2) and fail-soft multicut (+1). Four of the nine patches are the same idea, **correction history**, so it deserves a look. From [movepick.h and movepick.c](https://github.com/AndyGrant/KaggleFish/blob/main/src/movepick.c) (GPL-3, condensed):

```c
int v = clamp_int(depth * (best - eval) / 8, -256, 256);
uint64_t key = pos->st->pawnKey & (PAWN_CORR_HIST_SIZE - 1);
(*pos->pawnCorrectionHistory)[key][pos->sideToMove] +=
    v - (*pos->pawnCorrectionHistory)[key][pos->sideToMove] * abs(v) / 1024;

/* when evaluating a leaf */
int v = (*pos->pawnCorrectionHistory)[pawn_key][pos->sideToMove]           * 94
      + (*pos->minorCorrectionHistory)[minor_key][pos->sideToMove]         * 70
      + (*pos->majorCorrectionHistory)[major_key][pos->sideToMove]         * 42
      + (*pos->nonPawnCorrectionHistory)[WHITE][stm()][non_pawn_key_white] * 78
      + (*pos->nonPawnCorrectionHistory)[BLACK][stm()][non_pawn_key_black] * 78;
return v / 1024;   /* a counter-move term with weight 53 is omitted here */
```

`best - eval` is the error the static evaluation made, revealed by searching deeper. The first statement turns it into a bounded update, larger for deeper searches. The next writes it to a small table indexed by the pawn structure, with a decay term so old errors fade. Later, any leaf with the same pawns gets the average error added back. The engine is doing online residual learning during the game, in 166 KB of tables. It suits this contest perfectly: a 64-neuron net makes *systematic* mistakes, and systematic mistakes are the ones a lookup table can learn. Approvers measured the same two ideas at +14.9 and +9.3, a rare independent replication.

**Bet two: a larger, more structured net.**

![KaggleFish's evaluator: a 640-input layer over all pieces and a separate 96-input pawn layer, each giving 64 numbers per side, multiplied pairwise to 128 and passed through 8, 16 and 1 units](/imgs/blogs/kaggle-efficient-chess-ai-solutions-19.webp)

Reading the [model definition](https://github.com/AndyGrant/KaggleFish/blob/main/ethereal.h) against the writeup sharpens the picture. The main input layer has 640 rows, not 704, because the enemy king is dropped as well. (The figure draws our king's live half on the left; the engine mirrors it to files E to H.) The second input layer sees **only pawns** (96 inputs), where the summary in the writeup says king and pawns; the king enters through the mirroring. Each accumulator is split in half and multiplied lane by lane, which gives the net products of features and halves the next layer's input. Raw material is added by a hard-coded "skip neuron", so the network learns only what material does not explain. Total: 49,552 parameters.

The [training repo's kaggle branch](https://github.com/AndyGrant/ClosedGrapheus/tree/kaggle) records how the shape evolved, with the final loss of the second training stage:

| Date | Change | Stage 2 loss |
|---|---|---|
| Jan 12 | 768 to 32x2 to 1 | not recorded |
| Jan 15 | 8 to 16 to 1 layer stack | not recorded |
| Jan 22 | 64-wide input layer, mirrored king | 0.075041 |
| Jan 28 | 8 piece-count buckets, int8 stack | 0.074732 |
| Feb 1 | separate pawn layer, 32 wide | 0.074409 |
| Feb 4 | pawn layer 64 wide, pairwise product | 0.073939 |

The only Elo attached to any row is a plot label for the buckets, "Gained ~7 elo". The loss falls 1.5% over two weeks of architecture work.

**Bytes.** Their packing goes one step beyond linrock's: transpose, subtract the average of every run of 16 weights, then recode small positive and negative residuals as small positive numbers. On the main input layer, under xz, we measured 34,456 bytes in trainer order, 29,812 after transposing, 29,032 after removing run averages and 28,948 as shipped. The transpose is nearly the whole gain.

**SPSA on the network itself.** They tuned the later-layer weights by playing games, treating real results as a post-training loss. Comparing the shipped weights with the training checkpoint confirms it and shows how gentle it was: both input layers are untouched, while 842 of the 1,024 first-layer weights moved, by 1.8 quantization steps on average. The Elo from this step was not reported. Behind everything sat about 816 threads (their own machines, donated hardware and, in the final days, Google Cloud) and about 38M games, a figure Approvers' writeup cites.

One loose end: the writeup gives the hash as 768 KB, but the published source hard-codes 1 MB. Two agents were submitted, so both may be true.

**Assessment.** The dual input layer is an elegant idea that did not visibly pay: a net with two input layers and three dense layers finished level with linrock's plain one. The correction histories did pay, repeatedly, in several teams' hands. If you take one thing from this entry, take the online residual table; it fits any system that evaluates cheaply first and expensively later.

### 5.3 How close was it? Putting a number on the coin flip

After all three repos were public, Approvers played each rival 40,000 games under Kaggle-like conditions, without pondering. Approvers came out ahead of both: linrock scored 3.95 Elo below them, Fix the bugs? 3.43 below.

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

The point estimates match the writeup; the intervals are a little wider than the published ±1.90 and ±1.97 because the toy ignores colour-swapped pairing. Either way, a 4 Elo gap needs on the order of 11,000 games to resolve, and a live ladder spreads its games across 1,120 teams.

A second, independent check comes from Gediminas Masaitis of SSE, who downloaded about the last 1,000 games of the top agents and ran them through BayesElo. He posted the table in the [final-hours thread](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/discussion/566881); this is each team's better agent:

| Final rank | Team | BayesElo | ± |
|---|---|---|---|
| 1 | linrock | 357 | 17 |
| 2 | Approvers | 377 | 26 |
| 3 | Fix the bugs? | 364 | 24 |
| 4 | nagiss | 262 | 17 |
| 5 | A | 262 | 23 |
| 6 | SSE | 268 | 17 |
| 7 | Noggenfogger | 248 | 17 |
| 8 | Ascalon | 239 | 17 |
| 9 | ymg_aq | 245 | 17 |
| 10 | Niboshi | 241 | 17 |

The table separates what was real from what was luck. The gap of roughly 90 Elo between the podium and everyone else is real. The order inside the podium, and the order from 4th to 10th, is not resolved, although prize money hung on the 5th place. Grant called it a "coin flip with a bias towards Approvers", linrock wrote that "due to high variance, luck favored me", and Approvers that "it came down to pure luck due to a highly unstable rating system". The third line of the toy's output shows how strong these 64 KiB engines are: about 190 Elo below a Stockfish development build at 10 seconds per game.

### 5.4 Memory surgery, the technique everyone shared

![Transposition-table sizes chosen by five top teams, all between 512 KiB and 1 MiB, against the 5 MiB cap; nagiss's full budget stacked beside them](/imgs/blogs/kaggle-efficient-chess-ai-solutions-10.webp)

Every transposition table landed between 512 KiB and 1 MiB, a fifth of the cap at most (the figure uses the 768 KB from rank 3's writeup). The real surgery was elsewhere: Cfish's continuation history, the table that remembers which move works after which, is 8 MiB on its own, over the cap before a single position is searched. Each team below solved that differently, and the comparison is instructive because all of them reached gold.

### 5.5 4th: nagiss, a correction network on top of hand-crafted evaluation

nagiss ([writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/nagiss-4th-place-solution)) picked Stockfish 16, "the last version that still supports HCE". The repo also holds [memo.md](https://github.com/Lgeu/kaggle-stockfish/blob/main/memo.md), a Japanese lab diary that starts on January 10 and ends on deadline day, and it is the most honest document of the competition.

**The memory detective work.** A C++ "hello world" already used over 3 MB, against 1,280 kB for the C version. He listed the memory maps of Kaggle's own process and found glibc already loaded there, but not libstdc++; hence his conclusion that the first is free and the second is not. He then rewrote nearly every standard-library dependency. One peak was not a table at all: initialising the king-and-pawn endgame bitbase briefly allocated 3.75 MB, fixed by switching from 32-bit to 8-bit entries. The continuation history became a 512 KiB hash table with no collision check.

**The network.**

![Left: 99 features feed 14 values per side computed alongside the HCE, then 32, 32 and 1 outputs, 2,489 parameters in total; right: adding the full output gave under 10 Elo, adding half gave 30](/imgs/blogs/kaggle-efficient-chess-ai-solutions-9.webp)

It is a three-layer MLP with 2,489 parameters, trained with MSE to predict the *difference* between NNUE and HCE evaluations on positions sampled at 1 in 8,192 from about 70,000 self-play games, all inside Kaggle Notebooks. The 99 inputs are quantities the hand-crafted evaluation computes anyway (mobility, king safety, threats), so extracting them is nearly free. Its weights take about 4.4 KB before compression.

![Forest plot of seven nagiss experiments: three intervals cross zero, while the halved network, more thinking time, pondering and a full NNUE stay clear of it](/imgs/blogs/kaggle-efficient-chess-ai-solutions-20.webp)

The intervals are ours, computed from the win/draw/loss counts in the diary:

| Experiment | Games | Elo (95%) |
|---|---|---|
| Hash reduced to 1 MB | 500 | -11 (-32 to +10) |
| Continuation history 8 MB to 512 KB | 200 | -16 (-49 to +18) |
| Pondering on | 400 | +56 (+34 to +78) |
| 200 ms instead of 100 ms per move | 600 | +39 (+21 to +57) |
| Full Stockfish NNUE, too big to submit | 500 | +295 (+265 to +328) |
| HCE plus half the network output | 500 | +32 (+15 to +49) |

The full-NNUE row was his upper bound: it told him how much evaluation quality was worth before he committed to a network of his own. The last row nearly did not happen. Two days before the deadline the diary records that the network could not beat plain HCE, and that computing its output and *ignoring* it did better than using it. The fix, on the final day, is one character pair in [evaluate.cpp](https://github.com/Lgeu/kaggle-stockfish/blob/main/src/evaluate.cpp) (GPL-3):

```cpp
v += (pos.side_to_move() == WHITE ? dv : -dv) / 2;
```

**Why halving works.** nagiss reports the result, not a reason; ours is the standard one. The correction is a noisy estimate. If the true correction has power $S$ and the network's error has power $N$, adding all of it leaves an error of $N$, while adding half leaves $(S+N)/4$. Half wins as soon as $N$ exceeds a third of $S$, a low bar for a network trained on data its author called far too small. Search makes the noise worse, since it actively steers toward positions where the evaluation is wrong in its favour. The shipped weights hint at the same data shortage: 10 of the 32 hidden neurons are entirely dead.

**Assessment.** +32 Elo from 4 KB is the best return per byte in the top ten. On the ladder the two final agents, with and without the network, scored 262 ± 17 and 249 ± 22: same direction, unresolved, and they also differ in compiler flags. The residual-on-a-strong-baseline pattern, with the output scaled down, transfers directly to any legacy scoring system you are not allowed to replace.

### 5.6 5th: A (Rafbill), symmetry as compression

Rafbill ([writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/a-my-solution-5th-place), [repo](https://github.com/Rafbillpc/kaggle-chess)) modified the Obsidian engine, fitted the compressed executable in about 25 KB excluding the net, and loaded it as a shared library so Python and engine share one stack.

![The 768 by 128 input matrix drawn as blocks A B over B A: only A and B are stored, the cost of 768 by 64, because a piece on c3 and its mirror on f3 share weights](/imgs/blogs/kaggle-efficient-chess-ai-solutions-11.webp)

His network is 768 to 128x2 to 16 to 32 to 1, with 8 output buckets in the code. The first layer follows the block pattern in the figure: a piece on a file from A to D and the same piece on the mirrored square share weights, swapped between halves. In [train.rs](https://github.com/Rafbillpc/kaggle-chess/blob/main/training/train.rs) (GPL-3) the sharing is a few lines:

```rust
pub fn shuffle_h(a: NetworkBuilderNode<'_>) -> NetworkBuilderNode<'_> {
  let a0 = a.slice_rows(0, HL/2);
  let a1 = a.slice_rows(HL/2, HL);
  a1.concat(a0)
}
// inside build_network()
let out0 =
  l0.forward(stm0) +
  shuffle_h(l0.forward(stm1)) +
  l0b;
```

`stm0` holds the pieces on the left half of the board and `stm1` those on the right half, already mirrored. The *same* layer `l0` processes both. For the right half, `shuffle_h` swaps the two halves of the output, so neuron 5 for a left-side piece plays the role of neuron 69 for its mirror image. Only 384 × 128 weights exist. At start-up the engine expands them to the full 768 × 128 table, so the sharing saves download bytes, not RAM or time: search still pays for a 128-wide net.

The repo contains a second trick the writeup never mentions. [quant.cpp](https://github.com/Rafbillpc/kaggle-chess/blob/main/util/quant.cpp) is a custom entropy coder with a simulated-annealing loop that merges quantization levels to push the file toward 40,000 bytes while keeping the output error under a set threshold. The published network file is 43,433 bytes and xz cannot shrink it further, which is what a good entropy coder looks like. (It appears to be the un-annealed version, so the submitted file was probably smaller.)

**Assessment.** In his words the shared layer is weaker than an ordinary 768 to 128 layer but stronger than an ordinary 768 to 64 at the same storage; no Elo was published. It is the cleanest idea in the field: the sharing follows a symmetry the game really has, broken only by castling. He "didn't implement pondering", which nagiss measured at +56 and which everyone else around him had. That omission alone may have cost him the gap to 4th.

### 5.7 6th: SSE, a quantiser that adapts to each square

SSE published no writeup, but the [repo](https://github.com/PGG106/SSE) (GPL-2) and its [changelog](https://github.com/PGG106/SSE/blob/main/CHANGELOG.md) tell the story, along with the authors' comments in the [index thread](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/discussion/562764). It is their engine Alexandria rewritten in C, with an 80-neuron NNUE and 8 output buckets.

**Block quantization.** Plain int8 quantization "lost around 70 elo compared to int16". Their fix gives each of the 768 piece-square rows its own small divisor: divide the 80 weights by the smallest integer that makes them fit in a byte, store the divisor, multiply back at start-up.

![SSE's 768 weight blocks drawn on twelve boards and coloured by divisor: the 64 all-zero blocks are exactly the pawn end ranks and the unused half of the king's board](/imgs/blogs/kaggle-efficient-chess-ai-solutions-21.webp)

Most rows need a divisor of 2; 64 rows round to zero and cost one byte each. Those 64 are precisely the impossible pawn squares and the mirrored-away king half, found by the tool without being told. The loss dropped from about 70 Elo to "only around 20", and 80 neurons this way played "roughly on par" with 64 neurons at 16 bits in less space.

**The trade table.** The changelog records bytes, peak RAM, speed and Elo side by side:

| Version | Bytes | Peak RAM | Nodes per second | Change |
|---|---|---|---|---|
| 0.3 | 65,377 | 2.9 MB | 2.28 M | 16-bit histories, +2.8 ± 15.2 Elo |
| 0.4 | 65,481 | 2.4 MB | 2.38 M | small continuation history, -1.8 ± 6.5 Elo |
| 0.6 | 64,545 | not reported | not reported | brute-force search over xz settings |
| 0.7 | 65,347 | 4.7 MB | 3.03 M | magic bitboards, +38.2 ± 2.5 Elo |

Version 0.7 spends about 800 bytes and 2.3 MB of RAM on precomputed attack tables and gets 38 Elo back, over 37,230 games. That is the lesson of the table: RAM left unused is strength left unused. They also removed the C standard library entirely (raw system calls, own `malloc`) to avoid about 1 MB of overhead, and a final parameter tune measured +9.1 ± 4.1.

**Assessment.** linrock and SSE met the same problem, weights that overflow a byte, and solved it in opposite ways. linrock's escape codes are lossless but rely on overflow being rare. SSE's divisors lose precision but survive any distribution. Per-block scaling is the same idea used today in block-wise quantization of large language models, and it is the one to reach for when you cannot control the weight range during training.

### 5.8 7th: Noggenfogger, the best purely hand-crafted engine

Noggenfogger's [forum post](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/discussion/566888) covers mainly one teammate's experiments, which he says yielded little; the method lives in the [repo](https://github.com/HappyPotatoman/Noggenfogger). It is Cfish with no network, onto which later Stockfish search commits were ported by hand: 62 of its 145 commit titles are just upstream hashes.

![The continuation history shrinking from 8 MiB to 1.125 MiB in three steps against the 5 MiB cap, beside the rounding that int8 storage causes](/imgs/blogs/kaggle-efficient-chess-ai-solutions-22.webp)

The figure is their answer to the 8 MiB table. Storing entries as int8 halves it, merging the "in check" and "capture" flags halves it again, and using 12 piece codes instead of 16 on both axes gives 1.125 MiB. The history shows a dozen layouts tried over two months; int8 arrived two days before the deadline and is what allowed the return from 8 piece codes to 12.

The price is in the update rule, where the bonus is divided by 120 before storage. A depth-1 bonus of 20 becomes 0. So this is more than coarser rounding: shallow evidence is thrown away entirely, which may act as a helpful noise filter or a harmful one. The repo reports no Elo for any change, so we cannot say. The README does note that 1,024 pawn-table entries were "performing much worse and 4096 was not much better" than the 2,048 it uses, and calls late Stockfish time-management commits the most important port, the same sudden-death horizon that gave Approvers +7.4.

**Assessment.** 7th place with zero learned parameters is a statement about how good the old evaluation was. Correction histories, built for neural evaluators, were added here to a hand-written one, and the port suggests they correct either. But it also marks the ceiling: about 100 Elo below the podium, the size of the gain linrock measured for a network.

### 5.9 8th: Ascalon

Ascalon published neither code nor a writeup, and we found no trace of either. Their only comment on the result, in the final-hours thread, is about the rating: "I was fortunate that my submissions performed well in the last hour or two."

### 5.10 9th: ymg_aq, Cfish plus a home-made SPSA script

ymg_aq ([writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/ymg-aq-9th-place-solution-cfish-simple-spsa), [repo](https://github.com/ymgaq/Cfish_kaggle)) dropped NNUE entirely, cut memory to about 4 MB, and stripped, gc-sectioned and `upx --lzma` packed the binary so it fit at `-O3`, which searched 8 to 9% faster than `-Os`. Porting Stockfish 16's HCE search into Cfish gave about +30 Elo; tuning gave another +30. All of it happened in about 16 days, by someone building their first chess engine.

![A two-parameter landscape: the current point, its plus-delta and minus-delta twins joined by a dashed line, a match between them, and a step toward the winner; earlier steps trail toward the optimum](/imgs/blogs/kaggle-efficient-chess-ai-solutions-12.webp)

The tuner is [SPSA](http://www.jhuapl.edu/spsa/PDF-SPSA/Spall_Implementation_of_the_Simultaneous.PDF), drawn above, and [spsa.py](https://github.com/ymgaq/Cfish_kaggle/blob/kaggle_update_params_o3/scripts/spsa.py) (GPL-3) is the most readable implementation in the competition. Condensed:

```python
c_vals[name] = self.c0[name] / (i**self.gamma)
a_vals[name] = self.a0[name] / ((self.A + i) ** self.alpha)
# for every tunable parameter
delta = 1 if random.randint(0, 1) else -1
v_plus = base_val + c_val * delta
v_minus = base_val - c_val * delta
eng1_params[name] = v_plus
eng2_params[name] = v_minus
# two games, colours swapped: score = wins - losses
score = self.run_cutechess(eng1_params, eng2_params)
# update every parameter from that single score
g = (score / d) / (2.0 * c_val)
self.theta[name] += a_vals[name] * g
```

`c` is how far to perturb and `a` how far to step; both shrink with iteration `i`. Each of the 90 search parameters flips its own coin `delta`, and one two-game match scores all 90 flips at once. For any single parameter that score is almost pure noise, but the noise from the other 89 averages out over many iterations while its own effect does not. This is why SPSA needs the same two evaluations per step whether you tune 2 parameters or 90. The script defaults to 100,000 iterations with the competition's 2,000-opening book and 10-second games; how many were run is not reported.

A look at the tuned values is reassuring: most moved less than 15%, and one bonus factor went from -19 to 0, the tuner's way of deleting a feature. Tuning the 30 time-control parameters the same way did not help on the ladder, and a small NNUE of his own never beat the HCE.

**Assessment.** +30 Elo from a one-machine script is the best effort-to-reward ratio here, and the technique transfers to any system with many constants and a noisy, non-differentiable score. The weak point is the missing error bar on both +30 claims. Compare Approvers, whose repeated SPSA rounds measured +6.0 and later only +1.4: the first tune after a big change is worth a lot, the fifth very little.

### 5.11 10th: Niboshi, a convolution instead of an input layer

Niboshi ([writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/niboshi-niboshi-s-solution), [repo](https://github.com/chettub/Niboshi)) went Stockfish 4, then Stockfish 16, then Cfish for RAM, and relied on NNUE alone.

![An 8 by 8 board with one square highlighted and a 15 by 15 kernel centred on it reaching past every edge, 12 piece planes in, 13 channels out per square, next to a 96-input weight-shared dense branch](/imgs/blogs/kaggle-efficient-chess-ai-solutions-13.webp)

The kernel is 15x15 with padding 7, so from any square it sees the whole board: 12 piece planes in, 13 channels out. A second branch is a dense layer with 64 outputs whose neighbouring squares share weights, 96 inputs instead of 768. The [code](https://github.com/chettub/Niboshi/blob/main/src/nnue.c) reveals a detail the writeup omits.

![Niboshi's 15 by 15 kernel with only 65 live cells, the row, column, two diagonals and the central 5 by 5, beside bars comparing the additions each team's network needs per piece change](/imgs/blogs/kaggle-efficient-chess-ai-solutions-23.webp)

Only 65 of the 225 kernel cells are used: the centre row and column, the two diagonals, and a 5x5 core that contains every knight jump. That is how chess pieces move, written into the mask. Each output square also has its own learned scale and bias, so the *pattern* is shared across the board but its importance is not. All told the network has 33,563 parameters and compresses to about 24 KB, the smallest NNUE among the teams we could measure.

It was also the slowest. The team reports an "equivalent L1 size" of 896, which checks out: 13 channels × 64 squares + 64. Adding one piece means 896 additions per perspective, against 64 for linrock, and the per-square scaling must be redone for every evaluation. They judged the compute "too large to compensate the accuracy loss caused by the shared weights".

**Assessment.** Niboshi solved the stated constraint (bytes) and ran into the unstated one (time). Rafbill shared weights too, but by a true symmetry and only doubled the width; the convolution multiplied it by 14. Weight sharing is compression of *storage*, never of compute, and in a 10-second game nodes per second are part of the model's quality.

### 5.12 The long tail

One more writeup exists below the top 10. **49th, i hate c** ([writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/i-hate-c-misis-49th-place-solution-or-how-to-get-s)) took the open-source [Ethereal](https://github.com/AndyGrant/Ethereal) 13.00, deleted NNUE and tablebases, shrank the hash, compiled with `-Os -s -flto`, and won a silver medal "in one evening" with a 33.1 KB hand-crafted engine. That is the floor the top ten built on.

### 5.13 The technique matrix

![Technique matrix rebuilt from writeups and source code: nine teams as columns, ten techniques as rows, with short labels where a team used a variant](/imgs/blogs/kaggle-efficient-chess-ai-solutions-24.webp)

Read the matrix by rows. Cfish was the base for six of the nine teams with a writeup or code. A neural evaluation appears in all of the top three and in 5th, 6th and 10th. Leela data is not the winner's secret: rank 2 used it as well. Pondering is nearly universal. Patch testing with SPRT shows up in the top three and at SSE; what separates the podium is its scale, with about 20M and 38M games reported by ranks 2 and 3.

The networks compare as follows. Sizes are our measurements of the published files, except nagiss, computed from the array sizes:

| Rank | Team | Input layer | How it was squeezed | Stored bytes | Best compressed |
|---|---|---|---|---|---|
| 1 | linrock | 768 to 64 | transpose, escape codes | 49,474 | 28,664 (xz) |
| 2 | Approvers | 704 to 64 | int8, dead inputs removed | 46,160 | 39,860 as shipped (deflate) |
| 3 | Fix the bugs? | 640 to 64 and 96 to 64 | transpose, run averages | 52,912 | 35,996 (xz) |
| 4 | nagiss | 99 features to 14 | tiny by design | about 4,400 | not measured |
| 5 | A | 768 to 128, half stored | mirror sharing, entropy coder | 43,433 | already coded |
| 6 | SSE | 768 to 80 | per-row divisor | 58,544 | 42,908 (xz) |
| 10 | Niboshi | convolution plus 96 to 64 | weight sharing | 35,770 | 24,164 (xz) |

There is no relation between bytes spent on the network and rank. linrock's compressed net is smaller than those of ranks 2, 3, 5 and 6.

### 5.14 The best contrasting approach: hand-crafted evaluation

Elsewhere in this series, this section covers the best agent from the losing family. No reinforcement-learning agent reached the top 10, so the real contrast is inside Search: hand-crafted evaluation against a learned one. The 3rd-place team's hand-crafted Ethereal led the early leaderboard and was then overtaken; Noggenfogger and ymg_aq took 7th and 9th with no network at all. The learned side has its own weak entries: Niboshi's full NNUE finished below both, and ymg_aq's never beat his HCE.

So "neural beats hand-crafted" is too simple. A network won when it came with good data, a cheap architecture and the testing to tune it. Without those three, decades of human chess knowledge in a few kilobytes of code was just as good. RL's contribution was the data: Leela's self-play games, filtered and distilled into two of the three podium networks.

## 6. What did not work

- **Training on Leela data, for the 3rd-place team.** The data that carried ranks 1 and 2 did not help Fix the bugs?: knowledge distillation from stronger data or networks, staged prune-and-retrain, and "using more widely used datasets like those made available by the Leela Chess Zero project" all failed to beat their first attempts on Grant's own Ethereal games. He offers two explanations: "a bias towards the existing system" and how little "can be done with a mere ~48kb". **Assessment:** the first is the more useful one. Their search constants had been tuned around the old network's score scale, so any new teacher starts at a disadvantage. Data quality is relative to your pipeline.
- **A small NNUE without the data pipeline.** ymg_aq trained a (768x2) to 10 to 1 network with bullet and "could not surpass the performance of HCE". Ten neurons is a sixth of linrock's width. **Assessment:** this is a capacity and data failure, not evidence against NNUE; the same trainer produced the top two networks.
- **Using a residual at full strength.** nagiss's correction gained under 10 Elo until he halved it. **Assessment:** always tune the output scale of a learned correction before judging the model. It is one number, and here it was worth over 20 Elo.
- **Cheap bytes, expensive nodes.** Niboshi's convolutional layer was compact on disk and costly to evaluate. **Assessment:** measure the constraint you were not given. A single speed test early on would have shown it.
- **Modern Stockfish as-is.** Recent improvements target strong networks at long time controls and, per linrock, "would perform worse" here. **Assessment:** correction histories are the exception that transferred, because they fix evaluation errors and small networks make more of them.
- **Living near the RAM limit.** Fix the bugs? measured that doubling their hash was worth 14 Elo and that they could have added 1,024 KB more, but stayed under the limit in case the environment changed. It did. **Assessment:** a sound decision with a visible cost. linrock's error rate more than doubled for ignoring the same risk.
- **Tuning time management on the live ladder.** ymg_aq's time-parameter SPSA "were not effective in LB testing", while Approvers' offline version measured +4 to +5 per round. **Assessment:** the ladder cannot see effects this small, so "did not work on the leaderboard" and "was not measurable there" are different statements.

## 7. Lessons that transfer

1. **Under a hard size cap, the plainest model can win.** The winner's network was the simplest on the podium; the effort went into data and packing.
2. **Compressibility is a design objective.** Measure the compressed artifact, not the parameter count, and pick the layout and the compressor together. Transposing weights is worth hundreds of bytes under deflate and thousands under LZMA.
3. **Storage, memory and compute are three budgets.** Rafbill saved storage only, SSE bought 38 Elo with spare RAM, Niboshi paid for storage with compute. Know which one binds.
4. **Learn the residual, then shrink it.** Correction histories, nagiss's halved MLP and KaggleFish's hard-coded material term are the same idea at three timescales.
5. **Optimize for the deployment regime, not the benchmark you know.** Approvers' four features "hurt the performance in long time controls" and won here.
6. **Use statistically sound A/B tests.** SPRT for keep-or-drop decisions, SPSA for constants. nagiss's diary shows the alternative: at 200 to 500 games per match, a change worth 10 Elo is invisible.
7. **When the leaderboard is noise, stop reading it.** Measure head-to-head against the rivals instead.
8. **Reinforcement learning can win without entering.** RL produced the teacher (Leela); supervised distillation produced the agent.

## References

Final ranks and scores come from the competition's private leaderboard; Elo figures come from the linked writeups, repositories and forum threads, and file sizes marked as ours were measured on the published network files.

**Competition**

- [Overview](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/overview/description)
- [Final leaderboard](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/leaderboard)
- [Index of top-solution repositories](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/discussion/562764)
- [The final hours, with recomputed ratings](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/discussion/566881)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | linrock | [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/linrock-my-solution-cfish-nnue-data-1st) | [minifish](https://github.com/linrock/minifish) | [training data](https://huggingface.co/datasets/linrock/bullet-training-data) |
| 2nd | Approvers | [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/approvers-approvers-submission-2nd) | [Approvers](https://github.com/peregrineshahin/Approvers) | none |
| 3rd | Fix the bugs? | [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/fix-the-bugs-fix-the-bugs-solution-write-up-3rd) | [KaggleFish](https://github.com/AndyGrant/KaggleFish) | [training repo](https://github.com/AndyGrant/ClosedGrapheus/tree/kaggle) |
| 4th | nagiss | [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/nagiss-4th-place-solution) | [kaggle-stockfish](https://github.com/Lgeu/kaggle-stockfish) | [lab diary](https://github.com/Lgeu/kaggle-stockfish/blob/main/memo.md) |
| 5th | A (Rafbill) | [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/a-my-solution-5th-place) | [kaggle-chess](https://github.com/Rafbillpc/kaggle-chess) | none |
| 6th | SSE | none | [SSE](https://github.com/PGG106/SSE) | [changelog](https://github.com/PGG106/SSE/blob/main/CHANGELOG.md) |
| 7th | Noggenfogger | [forum post](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/discussion/566888) | [Noggenfogger](https://github.com/HappyPotatoman/Noggenfogger) | none |
| 8th | Ascalon | none | none | none |
| 9th | ymg_aq | [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/ymg-aq-9th-place-solution-cfish-simple-spsa) | [Cfish_kaggle](https://github.com/ymgaq/Cfish_kaggle) | none |
| 10th | Niboshi | [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/niboshi-niboshi-s-solution) | [Niboshi](https://github.com/chettub/Niboshi) | none |
| 49th | i hate c | [writeup](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge/writeups/i-hate-c-misis-49th-place-solution-or-how-to-get-s) | none | none |

**Code and earlier work**

- [minifish Makefile](https://github.com/linrock/minifish/blob/main/src/Makefile)
- [minifish board updates](https://github.com/linrock/minifish/blob/main/src/position.c)
- [minifish evaluation code](https://github.com/linrock/minifish/blob/main/src/nnue_fast.c)
- [minifish score blending](https://github.com/linrock/minifish/blob/main/src/evaluate.c)
- [minifish training config](https://github.com/linrock/minifish/blob/main/training/HL64-q96-q144-hm--S2-T77novT79-lr125--S1-pdist-no-wm-lr15.rs)
- [bullet trainer](https://github.com/jw1912/bullet)
- [Primer data filter (linrock's fork)](https://github.com/linrock/Primer)
- [minifish weight decoder](https://github.com/linrock/minifish/blob/main/src/nnue_init.c)
- [Approvers search code](https://github.com/peregrineshahin/Approvers/blob/main/src/search.c)
- [Approvers pondering commit](https://github.com/peregrineshahin/Approvers/commit/0799e52)
- [Approvers training config](https://github.com/peregrineshahin/Approvers/blob/main/training/config.rs)
- [Lc0 T77 dataset on Kaggle](https://www.kaggle.com/datasets/linrock/1ee1aba5ed-test60-2020-test77-nov2021-2tb7p?select=test77-nov2021-2tb7p.min.dd.binpack)
- [KaggleFish correction histories](https://github.com/AndyGrant/KaggleFish/blob/main/src/movepick.c)
- [KaggleFish model definition](https://github.com/AndyGrant/KaggleFish/blob/main/ethereal.h)
- [nagiss evaluation code](https://github.com/Lgeu/kaggle-stockfish/blob/main/src/evaluate.cpp)
- [Rafbill training code](https://github.com/Rafbillpc/kaggle-chess/blob/main/training/train.rs)
- [Rafbill entropy coder](https://github.com/Rafbillpc/kaggle-chess/blob/main/util/quant.cpp)
- [ymg_aq SPSA script](https://github.com/ymgaq/Cfish_kaggle/blob/kaggle_update_params_o3/scripts/spsa.py)
- [Niboshi network code](https://github.com/chettub/Niboshi/blob/main/src/nnue.c)
- [Ethereal engine](https://github.com/AndyGrant/Ethereal)
- [Cfish engine](https://github.com/syzygy1/Cfish)

**Papers**

- [Implementation of the Simultaneous Perturbation Algorithm (Spall, 1998)](http://www.jhuapl.edu/spsa/PDF-SPSA/Spall_Implementation_of_the_Simultaneous.PDF)

**Related posts on this blog**

- [ConnectX solutions](/blog/machine-learning/learn-from-kaggle/kaggle-connectx-solutions)
- [Monte Carlo methods in RL](/blog/machine-learning/reinforcement-learning/monte-carlo-methods-in-rl)
- [RL for game playing, Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago)
- [Neural networks as value approximators](/blog/machine-learning/reinforcement-learning/neural-networks-as-value-approximators)
- [MuZero](/blog/machine-learning/reinforcement-learning/muzero-mastering-games-without-rules)
- [Offline RL](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets)
- [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work)
