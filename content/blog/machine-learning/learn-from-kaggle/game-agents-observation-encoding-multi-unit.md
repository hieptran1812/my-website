---
title: "One network for every unit: observation encoding in Kaggle game agents"
date: "2026-12-09"
publishDate: "2026-12-09"
description: "A cross-competition synthesis of how Kaggle game-agent teams turned a board into tensors and one network into orders for every unit: board planes, unit-centred crops and entity tokens; ResNet, U-Net, ConvLSTM and transformer backbones; per-cell action maps, per-unit windows and pointer heads; memory under fog of war; and when engineered features beat raw inputs, from Halite to Orbit Wars."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "multi-agent", "neural-architecture", "transformers", "partial-observability", "feature-engineering"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 22
---

> **TL;DR.** In most Kaggle simulation games you command a changing crowd of units, but a learned agent is one function. The teams that made one network command every unit at once won or placed: Toad Brigade's whole-board action map in Lux AI Season 1, Flat Neurons' per-ship windows on a memory trunk in Season 3, a 200M-parameter entity transformer in Orbit Wars, an option-token pointer in the Pokémon TCG. Grids went in as planes to convolutional trunks; continuous and card games went in as tokens to transformers. Outputs came in three shapes: per-cell action maps (cheap, blur stacked units), per-unit windows (handle stacking), pointers over targets (handle any number of choices). Under fog, winners deduced, remembered, then trained a head to predict the rest. Engineered features bought most of the rating on small budgets; the last 65 points cost 46 times the parameters.

![The same 6x6 board fed three ways: stacked planes, a crop centred on one worker, and a list of entity tokens](/imgs/blogs/game-agents-observation-encoding-multi-unit-1.webp)

One position, three encodings. Left: planes, one grid per kind of fact, stacked like image channels. Middle: the board re-centred on one unit. Right: no grid at all, one row of numbers per unit, resource and city. Each learned agent here picked one, and the pick decided the network, the head and the inference cost. New to the ladder? Start with [how Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work).

## 1. One reward, many units

Halite IV (2020) gave each player a fleet of ships on a 21x21 wrapping board. The winner, Tom Van de Wiele, tried deep RL and gave up after "a month trying to get the ships to do anything different from standing still": with any number of ships, 400-step games and one result at the end, he could not tell which ship earned the win ([writeup](https://www.kaggle.com/competitions/halite/discussion/183543)). Leukocyte (5th) hit the same wall and fell back to a per-ship classifier on a ship-centred 9x21x21 tensor ([writeup](https://www.kaggle.com/competitions/halite/discussion/183704)). That is the [credit-assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) with a unit count that changes every turn.

A year later Toad Brigade won Lux AI Season 1 with the answer the series keeps reusing: **a single network commands every unit on every square at once** ([writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc)). The board goes in as an image, an action distribution comes out for every square, and the turn's log-probability is the sum over squares that hold a unit. One reward, one gradient, one set of weights. Both RL teams at the top of that season used it, and the winner names it as what sidestepped the per-unit credit assignment that sank RL in Halite.

That leaves four questions: input, backbone, output, and memory once fog arrives. Background: [function approximation](/blog/machine-learning/reinforcement-learning/function-approximation-why-tables-dont-scale) and [multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals).

## 2. The evidence, competition by team

Every top entry in the two writeup banks and the committed competition posts whose writeup states its network:

| Competition | Team (rank) | Input | Backbone | Unit output |
|---|---|---|---|---|
| Halite IV (2020) | Leukocyte (5th) | Ship-centred 9x21x21 | Small conv + MLP | One ship per pass |
| Halite IV | KhaVo team (8th) | 20 to 30 planes | Depth-2 U-Net | 5x21x21 map |
| Football (2020) | WeKick (1st) | simple115 vector+ | Dense + LSTM | One player |
| Football | TamakEri (5th) | Player features | Attention + CNN + GRU | One player |
| Hungry Geese (2021) | Goosebumps (2nd) | 19 planes, torus | SE-ResNet 6x64 | Four geese |
| Hungry Geese | GeeseZero (5th) | 98 planes, head-centred | Not stated | Own goose |
| Lux S1 (2021) | Toad Brigade (1st) | Embedded planes, 32x32 | SE-ResNet 24x128, ~20M | Three maps |
| Lux S1 | RLIAYN (2nd) | Planes | ResNet 17x32, ~300k | One map |
| Lux S1 | Durrett (4th) | Planes | CNN + transformer | Head per teacher |
| Lux S1 | ironbar (5th) | 28 planes + FiLM | U-Net, ~24M | Map |
| Lux S2 (2023) | flg (4th) | 48x48x105 | DoubleCone | Seven heads |
| Lux S3 (2025) | Flat Neurons (1st) | ~1,100 per tile | ResNet + ConvLSTM + transformer | 15x15 window per ship |
| Lux S3 | Frog Parade (2nd) | Planes + inference | SE-ResNet 8x256, ~10M | Per ship + sap map |
| Lux S3 | aDg4b (3rd) | 28 maps + 17 globals | Two U-Nets | Map + per-unit sap |
| Lux S3 | OneUpKiwi (5th) | Map, unit, global tokens | ConvNeXt + transformer | Ships in sequence |
| Orbit Wars (2026) | Isaiah (1st) | Entity + 17 extra tokens | Transformer, ~200M | Target by attention |
| Orbit Wars | Hober Malloc (2nd) | 19-turn futures | 1D-CNN + ModernBERT, 4.3M | All-in or nothing |
| Orbit Wars | F. Neumann (3rd) | Tokens + reachability | Transformer, 6.2M | 177-way per source |
| PTCG (2026) | Luca (1st) | Card and option tokens | Transformer, ~2.24M | Pointer, autoregressive |
| PTCG | Unown Gradiant (S. 2nd) | Text-embedded cards | Pointer attention, 4.4M | Pointer |
| Kaggriculture (2026) | M&M&P&Q (1st) | Typed tokens | Transformer, ~10.2M | Unit + market heads |
| Kaggriculture | Farmcore (4th) | Decision tokens | Transformer + corrector | One-pass turn |

Read down the Backbone column: convolutions through 2023, hybrids in 2025, transformers in 2026.

## 3. Encoding the state

### 3.1 Planes: one grid per kind of fact

When the game lives on a grid, the input is an image whose channels are facts. Halite's 8th place used 20 to 30 channels of 21x21: ships, bases, cargo, distances to bases, a "dominance" map made by convolving ship positions, the last action, a count of lighter enemies within distance two, halite and step ([writeup](https://www.kaggle.com/competitions/halite/discussion/183312), [code](https://github.com/digitalspecialists/halite4)). Goosebumps fed Hungry Geese as 19 channels on the 7x11 board: each goose's head, tail, last head position and body, plus food and the step ([writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/goosebumps-goosebumps-solution-2nd-place)). flg's Lux Season 2 agent read 48x48x105: 54 feature planes plus three turns of history at 17 each, ${54 + 3 \times 17 = 105}$ ([writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/flg-flg-s-approach-deep-reinforcement-learning-wit)).

Quantities with no position (turn, research, score) were either **broadcast** to every cell as a constant plane or injected as a conditioning vector. ironbar's Lux S1 U-Net took the second route: 28 map channels plus 12 globals through FiLM, which scales and shifts each layer by a learned function of the globals ([writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293911), [code](https://github.com/ironbar/luxai)).

### 3.2 How numbers become planes

**Embed discrete facts.** Toad Brigade gave each discrete feature (allied, enemy or no worker here; cargo full; coal researched) its own learned 32-dimensional embedding, normalised the continuous ones, and merged both with 1x1 convolutions into a 128x32x32 tensor ([repo](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021)). Flat Neurons went further in Season 3: about 1,000 one-hot and 100 continuous features per tile, each quantity encoded twice, normalised and binned, so 3 energy and 30 energy can be different kinds of thing, not two points on a line ([writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/flat-neurons-1st-place-approach-by-flat-neurons)).

**Give the network a clock.** Toad Brigade embedded "turn mod 40" (the day and night cycle) and "game phase", turn // 40. Of the second: "once I added this, the network quickly developed dramatically different behaviors during the beginning, middle, and end game, and I think this feature was a crucial part of its success." Leukocyte reached the same idea by brute force: three separate models for steps 0 to 75, 75 to 325 and 325 to 400.

**Pad and mask.** Lux S1 maps came in sizes 12, 16, 24 and 32. Toad Brigade zero-padded all of them to 32x32 and masked the outputs after *every* convolution, so nothing leaks in from the fake edges. Scott Goodfriend's NeurIPS Season 2 entry instead trained one convolutional net on 16x16, then 32x32, then 64x64 maps ([writeup](https://www.kaggle.com/competitions/lux-ai-season-2-neurips-stage-2/writeups/scott-goodfriend-ppo-using-jux-lux-ai-season-2-neu)).

### 3.3 Unit-centred views

takedarts' GeeseZero (Geese 5th) shifted the board so the goose's head sat at the centre of an 11x11 crop and rotated it to face north, 98 channels: every decision seen from the same seat, so a pattern learned in one corner and heading applies to all ([writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/takedarts-5th-place-solution-geesezero)). ironbar's 12th-place Geese DQN did the same ([writeup](https://www.kaggle.com/competitions/hungry-geese/discussion/255440)). On a torus nothing is lost: there is no edge.

The cost is one forward pass per unit. With four geese that is cheap; with a Lux army it multiplies inference by the unit count. So the multi-unit winners kept one whole-board trunk and moved the unit's own view to the output side (section 5.2).

### 3.4 Tokens: drop the grid

Orbit Wars is continuous space with orbiting planets; the Pokémon TCG is cards and a variable list of legal options; Kaggriculture couples two farms through a market. Planes stop making sense.

Isaiah Pressman's Orbit Wars winner turned every planet, comet and fleet into one token (position, velocity, encoded ship count) projected into 768 dimensions, plus 17 tokens with no object behind them: player summaries, a global summary, "plan" and value tokens, and four **scratch tokens** with "no explicit purpose except to serve as a shared global workspace" ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin), [code](https://github.com/IsaiahPressman/kaggle-orbit-wars)). Luca's PTCG winner reads a global token, card summaries for both players, cards in play, effects, and the legal options themselves ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000), [code](https://github.com/yijieyuan/kaggle-pokemon-tcg)). M&M&P&Q's Kaggriculture winner uses typed tokens for global state, cells, units, products and market slots, with 2D rotary positions only between tiles of the same farm ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe)).

Tokens also handle rare identities. Unown Gradiant embedded each card's *text* with a text-embedding model and reduced it by PCA, so a rare card arrives near its relatives ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/team-unown-gradiant-solution-all-decks-on-hand)); PTCG's 7th place used a frozen sentence embedding plus LLM-parsed effect atoms ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/7th-place-solution-for-the-ptcg-ai-battle-challeng)).

Football is the odd case: one controlled player, and WeKick **dropped the image input and CNNs as too slow**, extending the simple115 vector with relative poses and offside, card and tiredness features instead ([writeup](https://www.kaggle.com/competitions/google-football/discussion/202232)).

## 4. Backbones: moving information across the board

### 4.1 Receptive field is the constraint

A convolution mixes a cell only with its neighbours. For a unit in one corner to react to the far corner, the signal hops across the board layer by layer.

![Bars of conv layers needed before a cell sees the far corner: 10, 23, 16, 47, 12 at a downsampled middle, and 1 for attention](/imgs/blogs/game-agents-observation-encoding-multi-unit-2.webp)

Compare the 47 bar with the 12 bar: same board, a quarter of the resolution in the middle of the network, a quarter of the layers. A stack of stride-1 kxk convolutions widens a cell's view by (k - 1) / 2 cells per layer; a torus halves the farthest distance:

```python
# Illustrative toy, not any team's code: how many stride-1 conv layers
# a cell needs before it can "see" the far corner of an N x N board.
import math

def layers_needed(n, kernel, scale=1, wrap=False):
    far = (n // 2) if wrap else (n - 1)   # cells to the farthest square
    far_coarse = math.ceil(far / scale)   # distance after downsampling
    return math.ceil(far_coarse / ((kernel - 1) // 2))

cases = [
    ("Halite 21x21 torus, 3x3", 21, 3, 1, True),
    ("Lux S3 24x24, 3x3",       24, 3, 1, False),
    ("Lux S1 32x32, 5x5",       32, 5, 1, False),
    ("Lux S2 48x48, 3x3",       48, 3, 1, False),
    ("Lux S2 48x48, 3x3 at 12x12", 48, 3, 4, False),
]
for name, n, k, s, wrap in cases:
    print(f"{name:28s} {layers_needed(n, k, s, wrap):3d} layers")
print(f"{'any board, one attention layer':28s} {1:3d} layer")
```

```console
Halite 21x21 torus, 3x3       10 layers
Lux S3 24x24, 3x3             23 layers
Lux S1 32x32, 5x5             16 layers
Lux S2 48x48, 3x3             47 layers
Lux S2 48x48, 3x3 at 12x12    12 layers
any board, one attention layer   1 layer
```

It ignores sampling layers, but it explains the three backbone families.

### 4.2 Deep residual stacks

On boards up to 32x32, teams went deep. Toad Brigade's fully convolutional ResNet uses squeeze-excitation (per-block channel reweighting from a global average): 24 blocks of 128-channel 5x5 convolutions, **no normalisation layers**, about 20M parameters, grown from 8 to 24 blocks by distillation. RLIAYN (2nd) chose the other end: 17 blocks of 32 channels, 3x3, about 300k parameters, because "deeper and wider always did better but became too slow for on-policy RL" ([writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/rl-is-all-you-need-rliayn-s-approach-online-deep-r)). They finished 2078.7 and 1932.5: 67 times the parameters for 146 rating points.

Goosebumps built the board's symmetry into the backbone. Hungry Geese wraps on both axes, so their SE-ResNet (6 blocks of 64 channels) used **circular padding**: a convolution at the right edge sees the left edge, which makes the net translation-equivariant on the torus and removes a class of augmentation. Kore's 13th place later borrowed torus-padded convolutions ([writeup](https://www.kaggle.com/competitions/kore-2022/discussion/337476)). In Lux S3, Frog Parade's SE-ResNet ran 8 blocks at width 256 (~10M) and EcoBangBang's ResNet 16 layers (13.3M) ([writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/ecobangbang-ecobangbang-s-approach-yet-another-rl-)).

### 4.3 U-Nets and downsampled middles

A U-Net downsamples, computes at low resolution and upsamples with skip connections: the whole board in view after a few layers, per-cell detail kept by the skips. Imitators liked it because a per-square action label *is* a segmentation mask.

Halite's 8th place framed the fleet as semantic segmentation: a 5x21x21 label, one action per square, from a depth-2 U-Net with an EfficientNet-B0 encoder. They put **five stride-1 convolutions before the encoder**, because one cell is one pixel and the usual early downsampling destroys it. In Lux S1, ironbar's U-Net (4 levels, 512 filters, ~24M) and nosound's placed 5th and 6th ([writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293776)). In Lux S3, four of the five imitation teams in the top ten used U-Nets: aDg4b, YumeNeko, Vadasz and Gregor Lied.

flg's DoubleCone in Lux S2 is the RL version. On 48x48 with about 3 CPU seconds per step, "a 24-block ResNet like Season 1's winner could barely predict one step in the budget". DoubleCone does most of its compute at 12x12 with a skip around it: the 12-layer bar, not the 47. flg picked it by using about 2,000 top-agent matches **only to rank candidate networks by per-unit action accuracy**, a cheap architecture search by imitation before any RL.

### 4.4 Attention on top, then attention only

Attention mixes every position with every other in one layer: the bottom bar. Teams adopted it in two steps.

First, on top of convolutions. Durrett (Lux S1, 4th) added transformer layers to a 384-channel CNN ([writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/team-durrett-4th-solution-team-durrett-il-from-mul), [code](https://github.com/takuwwwo/LuxAI)). Flat Neurons' trunk is the fullest version: 128 channels on 24x24, 24 residual blocks, a **ConvLSTM**, then **4 transformer blocks across all 576 tiles**: convolutions for cheap local geometry, attention for the whole map. OneUpKiwi (5th) mixed a ConvNeXt map encoder with map, unit and global tokens ([writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/oneupkiwi-kiwis-xlstm-agent-5th-place-solution), [code](https://github.com/Elias-Buerger/kaggle-lux-s3)).

Second, transformers alone, once inputs were tokens: every Orbit Wars backbone in this post, and the PTCG and Kaggriculture winners.

![Network sizes by competition on a log scale: convolution nets in Lux, transformers in Orbit Wars, PTCG and Kaggriculture, most between 2M and 20M with one 200M outlier](/imgs/blogs/game-agents-observation-encoding-multi-unit-5.webp)

The colour flips at Orbit Wars because the games changed. The size barely moves: almost every top net sits between 2M and 20M, because the step budget (1 second in Orbit Wars and Kaggriculture, 3 in Lux) runs on modest hardware. The 200M outlier needed 4-bit NormalFloat weights to fit the 100 MiB limit and a 5M fallback model for when the overage clock ran low.

## 5. One forward pass, an order for every unit

![One board, three heads: a per-cell map shares one distribution between stacked ships, per-unit windows give each ship its own, a pointer scores four targets 0.62, 0.21, 0.12, 0.05](/imgs/blogs/game-agents-observation-encoding-multi-unit-3.webp)

Watch the stacked tile: one distribution for two ships on the left, one each in the middle.

### 5.1 The per-cell action map

The cheapest head is a convolution that outputs a logit per action for every square. Toad Brigade had three maps (32x32x19 for workers, 32x32x17 for carts, 32x32x4 for city tiles) and read only the squares holding a unit of that type. Illegal actions got a logit of minus infinity, sparing the net from learning movement rules by trial and error. flg's Lux S2 agent had seven heads: bid, spawn cell, water and metal amounts, and three grid heads where each cell samples independently. nosound flipped symmetry onto the output: his U-Net output only "north", and the board was rotated four times in one batched pass to get all four directions, worth about 100 leaderboard points by his estimate ([rotation post](https://www.kaggle.com/competitions/lux-ai-2021/discussion/290284)).

The map has two weaknesses. Units decide independently, so two can pick the same square: Toad Brigade let units claim targets in order of model confidence, Halite's 8th place ran a linear sum assignment. And **stacked units share one distribution**. Lux S3 allowed stacking, and the imitators patched it three ways: aDg4b gave the tile's action to the higher-energy half of its ships, YumeNeko treated each tile as multi-label, and team-k (9th) assigned actions by minimum-cost flow with cost 1 - p(action) plus a penalty for entering an occupied cell ([writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/team-k-9th-place-solution)).

### 5.2 Per-unit windows on a shared trunk

Flat Neurons gave each of the 16 ships **a 15x15 window of the trunk, centred on the ship**, plus its own features. A movement head outputs 6 logits; a sap-target head one logit per window tile. Sap range is 3 to 7, and 2 x 7 + 1 = 15 covers the largest. Two ships on one tile read the same window but different energies, so they can act differently: stacking solved for free. EcoBangBang read the trunk at each ship's tile plus its energy, with 230 actions (5 moves, 225 sap targets). Frog Parade gave each ship 10 actions and picked sap targets from a shared 24x24 map ([writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/frog-parade-frog-parade-s-solution), [code](https://github.com/IsaiahPressman/kaggle-lux-2024)). This is section 3.3's unit-centred view moved to the output: one trunk pass, then a cheap gather per unit.

### 5.3 Pointer heads: choose a target, not a direction

When the action is "send ships from here to there", an angle is the wrong output. Isaiah's first Orbit Wars action space, a raw launch angle, was "a far cry from being competitive". The fix: per source planet, a Bernoulli logit decides whether to launch, and a launching source scores every target with an attention dot product, Q(source) · K(target) / sqrt(d); the chosen target then conditions a fleet-size head, and the engine computes the angle around the sun. All launches come from one forward pass.

Luca's PTCG agent does the same with cards: every legal option is a token the head scores, so one network handles 3 options or 40, and an illegal option is never a token. The PTCG post counts at least five of the top ten on this pointer-style output ([competition post](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions)).

Felix M Neumann (Orbit 3rd) added **semantic actions**: per source, one 177-way choice of no-op or 44 targets times 4 intents (send all, sortie, hold, kill at arrival). Each intent resolves to an exact ship count, so the net never does the arithmetic, which "increased learning speed by a lot" ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/3rd-place-ab-in-den-orbit)). Hober Malloc (2nd) cut it to do nothing or send everything to a target within 20 turns, because top players "launched at most one fleet per body" ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars), [code](https://github.com/SimJeg/orbit-wars)).

### 5.4 Independent or sequential?

The heads above sample units independently, so ship 2 cannot know what ship 1 chose. A few teams decoded in sequence. OneUpKiwi followed [JointPPO](https://arxiv.org/abs/2404.11831), each ship conditioned on those already chosen. Luca picks multi-card choices autoregressively until STOP. Victor Mercklé (Kaggriculture 2nd) wrote the turn's 26 actions one at a time with a 37M encoder-decoder ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/trading-clutch-no-b200), [code](https://github.com/vmerckle/kaggriculture)), as did 5th place's 54.6M model ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/its-sft-all-the-way-down)). Kore's 13th wrote each flight plan as a sentence, destination first.

The cost is passes. Farmcore (Kaggriculture 4th) measured autoregression at 15 to 25 passes, "486 to 811 ms" against a 1-second step, so they drafted the whole turn in one 32 ms pass and added a 6-layer **corrector** over 42 decision tokens that fixes the soft draft; without it, money fell from about 100k to about 14k ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/farmcore-a-one-pass-transformer-trained-on-what-t), [code](https://github.com/B3tMy3x/farmcore-kaggriculture)). M&M&P&Q also decode in one pass, from parallel unit and market heads. In Orbit Wars, 10th place found that re-running only the policy head with earlier sends applied beat full autoregression in 2-player ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/10th-place-solution)).

### 5.5 Extra heads cost little

Heads multiply cheaply on a shared trunk: one per unit type (Toad Brigade), one per *teacher* for imitators (Durrett cloned 7 agents and used only the best one's head; Gregor Lied conditioned on agent ID; Azat Akhtyamov's PTCG identity token was worth about 10% accuracy). Critics got privileged heads: Goosebumps pushed four geese's values through a joint softmax so they sum to zero, and Frog Parade, palsystem and Unown Gradiant trained critics that see hidden information, never used at play time.

## 6. Fog of war and memory

Before 2024 most of these games were fully observable, and memory meant non-Markov physics. WeKick's Football net carries an **LSTM over 32 steps with 256 hidden units** for sticky actions and momentum one frame does not show; TamakEri (5th) ran a GRU over the last 8 actions ([writeup](https://www.kaggle.com/competitions/google-football/writeups/tamakeri-tamakeri-5th-place-solution)); Raw Beast (3rd) used hand features "for Markovness" such as time since the last pass ([writeup](https://www.kaggle.com/competitions/google-football/discussion/200709)). On grids, history planes did the job: Goosebumps' last head position, Halite 8th's last action, flg's three turns.

Lux AI Season 3 changed the problem. Each team sees only tiles near its ships, and hidden parameters (move cost, sap effectiveness, nebula drift) are re-rolled every game ([competition post](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions)). The top two built the same three-layer answer.

![Four panels of one fogged corner: raw observation; plus a deduced mirror tile and energy field; plus an enemy remembered from four steps ago; plus a predicted heat patch of enemies now](/imgs/blogs/game-agents-observation-encoding-multi-unit-4.webp)

**Deduce.** Frog Parade inferred map symmetry, point tiles, the hidden rules and the energy field in Rust; their tests asserted an exact energy field in more than 99% of observations. Flat Neurons' hand-written tracker feeds every hidden parameter pinned down so far into the input.

**Remember.** Frog Parade fed 10 frames of history. Flat Neurons' ConvLSTM carries a 24x24x128 hidden state across steps, so "an enemy went into that nebula four steps ago" persists without hand-coding. OneUpKiwi used an [xLSTM](https://arxiv.org/abs/2405.04517).

**Predict.** Flat Neurons added a conv head that predicts where enemies will be next tick, what tiles they touch and what they can see, trained **supervised** on whatever of the future gets observed. Its output feeds the action heads and the next step's input: a belief about the fog, learned from a dense signal instead of RL's sparse one. Flat Neurons won at 2831.4, about 400 points clear.

Imitators met a trap: a replay holds the full state, but the copied agent saw only its fogged slice. aDg4b re-ran his tracker on what *that agent* saw and trained on the result, otherwise the clone learns to rely on information it will never have ([writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/adg4b-imitation-learning-3rd-place-solution), [code](https://github.com/w9PcJLyb/lux3-bot)). Vadasz fed inferred score tiles and enemy positions as features ([writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/vadasz-vadasz-agent-7th-solution)).

Card games split along the same layers. Luca inferred only "facts and bounds established from observable game history, rather than Bayesian estimates"; KawattaTaido went fully Bayesian on the hidden hand and also made the top eight. Unown Gradiant paired a **memoryless** network with an explicit information tracker. PTCG's 7th place used a GRU belief core and measured it: wiping the memory changed 5.9% of 10,109 decisions, about 596. In Kaggriculture, M&M&P&Q fed a 50-feature estimate of the opponent's hidden inventory built from board, market and bank changes, and 9th place used rolling history features over 6 to 719 turns ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/from-reinforcement-learning-to-a-final-bc-agent)).

## 7. Feature engineering versus raw inputs

Isaiah's Orbit Wars bet was explicit: keep inputs and actions raw, because "a sufficiently expressive large model would outperform a better-engineered small one". No arrival calendar, no reachability table. The teams below him bet the other way.

![Orbit Wars parameters against rating: the 200M raw-input winner at 1865.1, five engineered nets of 2.5M to 7.5M from 1681.5 to 1800.1, a bracket marking 46 times the parameters for 65 points](/imgs/blogs/game-agents-observation-encoding-multi-unit-6.webp)

Hober Malloc's core feature is a **no-launch future**: for every body, simulate 19 turns ahead assuming nobody launches again, 10 features per turn (owner, ships, ships needed to capture), read by a 1D-CNN and mixed across up to 44 bodies by a 7-layer ModernBERT. Neumann's **reachability tensor** gives ship count, angle and arrival time for every source, target and action, entering attention as graphormer-style biases so "a planet can 'attend' more strongly to the targets it can genuinely reach". flg (6th) used **no absolute positions or player ids**; geometry enters only through edge attention carrying travel times, "a massive gain" ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/6th-rl-league-search-with-a-custom-edge-atte)).

Raw inputs won: 200M over 4.3M is 46 times the parameters for 1865.1 against 1800.1, 65 points. But the winner spent about 2,400 B200-hours, Hober Malloc's RL ran three 24-hour stages on one 8xH100 node, and Neumann trained on two RTX 6000 Pro GPUs. Engineered features bought most of the rating on a budget one person can rent.

The trade recurs. palsystem (PTCG Strategy 3rd) simulated each legal option forward with a shallow breadth-first search and folded damage, prizes and card movement into the option's token; depth 3 reached 57.1% against 55.8% for depth 1 ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788449799640)). In Kore, where flight plans are public, 3rd place dropped RL because "many features can be computed analytically" ([writeup](https://www.kaggle.com/competitions/kore-2022/writeups/ex-team-durrett-3rd-place-solution-attack-the-oppo)). RLIAYN chose its Lux features with a fast behaviour-cloning pipeline, the input-side twin of flg's architecture search. Compute what the rules determine exactly; leave opinions about good play to the network.

## 8. The technique matrix

![Matrix of 18 teams against 13 encoding and output techniques, with row counts 11, 2, 6, 10, 8, 7, 10, 1, 6, 5, 9, 2, 6 of 18](/imgs/blogs/game-agents-observation-encoding-multi-unit-7.webp)

By rows: of 18 teams, **11 feed board planes**, **10 run a convolutional trunk**, **10 give each unit its own head** and **7 use a per-cell map**. **8 use attention**, including all six token-input teams. Symmetry is stated by **9**, recurrence or history by **6**, a hidden-state tracker by **5**, masking by **6**. The rare rows: unit-centred input in **2**, simulated futures in **2**, sequential decoding in **1** (Luca; OneUpKiwi, Victor and Kore's 13th sit outside the matrix). The question marks are honest: 12 teams never say whether they masked, 11 never say whether the net carries memory.

## 9. What did not work

- **Image input when steps are scarce.** WeKick dropped Football's spatial input as too slow.
- **A big ResNet on a CPU budget.** In Lux S2 a 24-block ResNet could barely predict one step; a larger DoubleCone was cancelled because its faster runtime could not be packaged on Kaggle.
- **Shared torsos.** Raw Beast lists a shared actor-critic torso and transformers among its failures; RLIAYN kept policy and value apart after every shared trunk failed.
- **Per-unit value factorisation.** Frog Parade's never worked; nosound blamed his RL failure on per-unit advantage drowned by a global value.
- **Raw angles** in Orbit Wars, until targets replaced them.
- **Early masks.** A mask on silly Orbit Wars launches "made the trained model worse"; Frog Parade's blind-sap mask removed the move Flat Neurons beat them with. The other side: KawattaTaido (Kaggriculture 10th) called masking provable money-losers "a prerequisite" ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/10th-place-bc-ppo-on-a-single-rtx-5090)). Mask only the certainly meaningless.
- **Bigger nets on small budgets.** Orbit Wars 13th's 4M model lost to its own 1.2M ([Orbit Wars post](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions)).

## 10. Other writeups that discussed encoding

- **Graph and sequence encoders.** Alexander Samarin (Kore 34th) ran a graph neural network on the torus ([writeup](https://www.kaggle.com/competitions/kore-2022/discussion/339774)); Kore's 13th used ConvNeXt blocks feeding a transformer encoder-decoder.
- **Fast evaluators for search.** nagiss and kkt89 (Geese 8th) replaced the CNN with an NNUE, an MLP whose first layer is an EmbeddingBag over about 2,400 binary features, in C++ ([writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/tcor3-8th-place-solution)). Goose luck (Geese 4th) invested in channels instead, such as a "will this segment vanish next step" board ([writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/goose-luck-4th-place-solution)).
- **Lux S2 grids.** Deimos (10th) broadcast a 32-value global vector beside a 48x48x30 map and an action-queue tensor into an 8-layer ResNet ([writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/deimos-10th-place-deimos-s-rl-approach)); Ern and Jack Min Ong (31st) cloned Deimos with a ResNet scoring 10 actions per cell ([writeup](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/404842)); Scott Goodfriend (295th) ran a masked U-Net of about 3.8M ([writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/scott-goodfriend-rl-ppo-self-play-solution-digs-an)).
- **Lux S3.** Boey (10th): end-to-end JAX PPO with backpropagation through time ([writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/boey-10th-place-solution-boey-end-to-end-jax-rl)).
- **Orbit Wars.** Jake Will (4th): 45 tokens, rotation-invariant features ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/723325)); Xiangyu Liu (10th): target-relative ship bins.
- **Kaggriculture.** DSM (3rd): 6-layer transformer of width 320 over 266 tokens, 10.4M parameters, 0.110 to 0.117 s per step ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-3rd-place-dsm-solution), [code](https://github.com/seven320/kaggriculture-3rd-place-solution)); 9th: an 18.4M transformer with a farm CNN.
- **PTCG.** Azat Akhtyamov's identity token over 67 cloned teams ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787057147099)).

With the 22 table rows and the teams named in sections 4 to 9, that covers the writeups we found in the banks and committed posts that describe their network.

## 11. Lessons

1. **Make the whole army one function:** shared trunk, one output per unit.
2. **Encode by game shape:** grids to planes and convolutions, everything else to tokens.
3. **Mind the receptive field;** downsample or attend on big boards.
4. **Give each unit its own view at the output.**
5. **Embed discrete facts and add a clock.**
6. **Under fog: deduce, remember, predict.**
7. **Compute what the rules determine; learn the rest.**
8. **Fit the net to the step budget.**

Training and testing these networks is the subject of this wave's sibling posts, [*Self-play, leagues and opponent pools*](/blog/machine-learning/learn-from-kaggle/game-agents-self-play-leagues-and-opponent-pools) and [*Reward design and credit assignment*](/blog/machine-learning/learn-from-kaggle/game-agents-reward-design-and-credit-assignment).

## References

**Writeups, by competition and rank**

- Halite IV: 1st Tom Van de Wiele [writeup](https://www.kaggle.com/competitions/halite/discussion/183543); 5th Leukocyte [writeup](https://www.kaggle.com/competitions/halite/discussion/183704); 8th KhaVo team [writeup](https://www.kaggle.com/competitions/halite/discussion/183312), [code](https://github.com/digitalspecialists/halite4)
- Football: 1st WeKick [writeup](https://www.kaggle.com/competitions/google-football/discussion/202232); 3rd Raw Beast [writeup](https://www.kaggle.com/competitions/google-football/discussion/200709); 5th TamakEri [writeup](https://www.kaggle.com/competitions/google-football/writeups/tamakeri-tamakeri-5th-place-solution)
- Hungry Geese: 2nd Goosebumps [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/goosebumps-goosebumps-solution-2nd-place) · 4th [Goose luck](https://www.kaggle.com/competitions/hungry-geese/writeups/goose-luck-4th-place-solution) · 5th [GeeseZero](https://www.kaggle.com/competitions/hungry-geese/writeups/takedarts-5th-place-solution-geesezero) · 8th [TCOR3](https://www.kaggle.com/competitions/hungry-geese/writeups/tcor3-8th-place-solution) · 12th [ironbar](https://www.kaggle.com/competitions/hungry-geese/discussion/255440)
- Lux AI S1: 1st [Toad Brigade](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc), [code](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021) · 2nd [RLIAYN](https://www.kaggle.com/competitions/lux-ai-2021/writeups/rl-is-all-you-need-rliayn-s-approach-online-deep-r) · 4th [Durrett](https://www.kaggle.com/competitions/lux-ai-2021/writeups/team-durrett-4th-solution-team-durrett-il-from-mul), [code](https://github.com/takuwwwo/LuxAI) · 5th [ironbar](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293911), [code](https://github.com/ironbar/luxai) · 6th [nosound](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293776), [rotation](https://www.kaggle.com/competitions/lux-ai-2021/discussion/290284)
- Lux AI S2: 4th [flg](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/flg-flg-s-approach-deep-reinforcement-learning-wit) · 10th [Deimos](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/deimos-10th-place-deimos-s-rl-approach) · 31st [Ern and Jack Min Ong](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/404842) · 295th [Goodfriend](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/scott-goodfriend-rl-ppo-self-play-solution-digs-an) · NeurIPS 31st [Goodfriend](https://www.kaggle.com/competitions/lux-ai-season-2-neurips-stage-2/writeups/scott-goodfriend-ppo-using-jux-lux-ai-season-2-neu)
- Lux AI S3: 1st [Flat Neurons](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/flat-neurons-1st-place-approach-by-flat-neurons) · 2nd [Frog Parade](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/frog-parade-frog-parade-s-solution), [code](https://github.com/IsaiahPressman/kaggle-lux-2024) · 3rd [aDg4b](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/adg4b-imitation-learning-3rd-place-solution), [code](https://github.com/w9PcJLyb/lux3-bot) · 5th [OneUpKiwi](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/oneupkiwi-kiwis-xlstm-agent-5th-place-solution), [code](https://github.com/Elias-Buerger/kaggle-lux-s3) · 6th [EcoBangBang](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/ecobangbang-ecobangbang-s-approach-yet-another-rl-) · 7th [Vadasz](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/vadasz-vadasz-agent-7th-solution) · 9th [team-k](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/team-k-9th-place-solution) · 10th [Boey](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/boey-10th-place-solution-boey-end-to-end-jax-rl)
- Kore 2022: 3rd [ex-Team Durrett](https://www.kaggle.com/competitions/kore-2022/writeups/ex-team-durrett-3rd-place-solution-attack-the-oppo) · 13th [Kaneko](https://www.kaggle.com/competitions/kore-2022/discussion/337476) · 34th [Samarin](https://www.kaggle.com/competitions/kore-2022/discussion/339774)
- Orbit Wars: 1st [Isaiah](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin), [code](https://github.com/IsaiahPressman/kaggle-orbit-wars) · 2nd [Hober Malloc](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars), [code](https://github.com/SimJeg/orbit-wars) · 3rd [Neumann](https://www.kaggle.com/competitions/orbit-wars/writeups/3rd-place-ab-in-den-orbit) · 4th [Jake Will](https://www.kaggle.com/competitions/orbit-wars/discussion/723325) · 6th [flg](https://www.kaggle.com/competitions/orbit-wars/writeups/6th-rl-league-search-with-a-custom-edge-atte) · 10th [Xiangyu Liu](https://www.kaggle.com/competitions/orbit-wars/writeups/10th-place-solution)
- PTCG: 1st [Luca](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000), [code](https://github.com/yijieyuan/kaggle-pokemon-tcg) · [Unown Gradiant](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/team-unown-gradiant-solution-all-decks-on-hand) · [palsystem](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788449799640) · [7th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/7th-place-solution-for-the-ptcg-ai-battle-challeng) · [Azat Akhtyamov](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787057147099)
- Kaggriculture: 1st [M&M&P&Q](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe) · 2nd [Victor](https://www.kaggle.com/competitions/kaggriculture/writeups/trading-clutch-no-b200), [code](https://github.com/vmerckle/kaggriculture) · 3rd [DSM](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-3rd-place-dsm-solution), [code](https://github.com/seven320/kaggriculture-3rd-place-solution) · 4th [Farmcore](https://www.kaggle.com/competitions/kaggriculture/writeups/farmcore-a-one-pass-transformer-trained-on-what-t), [code](https://github.com/B3tMy3x/farmcore-kaggriculture) · 5th [SFT](https://www.kaggle.com/competitions/kaggriculture/writeups/its-sft-all-the-way-down) · 9th [writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/from-reinforcement-learning-to-a-final-bc-agent) · 10th [KawattaTaido](https://www.kaggle.com/competitions/kaggriculture/writeups/10th-place-bc-ppo-on-a-single-rtx-5090)

**Papers.** [JointPPO](https://arxiv.org/abs/2404.11831) · [xLSTM](https://arxiv.org/abs/2405.04517)

**Series posts.** [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work) · [Lux AI Season 3](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions) · [Orbit Wars](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions) · [Pokémon TCG AI Battle](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions)

**RL background.** [Credit assignment](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) · [Function approximation](/blog/machine-learning/reinforcement-learning/function-approximation-why-tables-dont-scale) · [Multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals)

**Wave 4 posts.** [Self-play](/blog/machine-learning/learn-from-kaggle/game-agents-self-play-leagues-and-opponent-pools) · [Rewards](/blog/machine-learning/learn-from-kaggle/game-agents-reward-design-and-credit-assignment)
