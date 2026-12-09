---
title: "Orbit Wars on Kaggle: a 200M-parameter self-play agent won, and all ten prize places used RL"
date: "2026-12-09"
publishDate: "2026-12-09"
description: "Orbit Wars (2026) was a 2- and 4-player planet-conquest game in continuous space with a deadly sun, 4,729 teams and USD 50,000 in prizes. Isaiah Pressman won with one 200M-parameter transformer trained by pure self-play PPO for 15B steps and squeezed into 100 MiB with 4-bit weights. Every top-10 team used reinforcement learning. This is how the winner, the runners-up and the rest of the top ten built their agents, what failed, and what transfers."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "orbit-wars", "self-play", "ppo", "pfsp", "scaling", "quantization"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 23
---

> **TL;DR.** Orbit Wars (April 16 to June 23, 2026, ladder final about July 8; 4,729 teams; USD 5,000 to each of places 1 to 10) is a remake of the 2010 Planet Wars game: 2 or 4 players fling fleets between planets that orbit a sun, for 500 turns, with 1 second per turn on a slow CPU. Isaiah Pressman (Tufa Labs) won at 1865.1 with **one 200M-parameter transformer trained by pure self-play PPO for 15 billion steps**, no imitation, then quantised to 4 bits to fit a 100 MiB submission. The other nine prize teams all used reinforcement learning too, with models of 1M to 9M parameters where stated. I found 47 published writeups and cover all of them below. **The one lesson:** once a fast, parity-tested simulator exists, the bottleneck moves from what you know about the game to how much model and compute you can push through it.

![Approach strip for Orbit Wars: the RL self-play family is lit, Rules, Search, Imitation and Hybrid are not](/imgs/blogs/kaggle-orbit-wars-solutions-1.webp)

The strip lights **RL self-play**. Three years earlier the best RL agent in [Lux AI Season 2](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions) finished 4th behind hand-written bots. Here every prize place went to a learned policy. The winner had been here before: he led the deep learning for the 2nd-place team in [Hungry Geese](/blog/machine-learning/learn-from-kaggle/kaggle-hungry-geese-solutions) and won [Lux AI Season 1](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions), both on "the single RTX 3090 I'd relied on in past simulation competitions". This time he trained on 32 B200s. That is the scale moment of the title.

Ladder mechanics: [how Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work).

## 1. The game in 60 seconds

The board is a 100x100 continuous plane with a sun of radius 10 in the middle. There are 20 to 40 planets, placed in mirror-symmetric groups of four. An owned planet grows 1 to 5 ships per turn (its **production**). Inner planets orbit the sun; outer ones stay put. At turns 50, 150, 250, 350 and 450 four **comets** sweep through; they can be captured, but their ships vanish when they leave the board.

![Game card: the 100x100 board with the sun, mirrored planets of three sizes, an orbiting ring, two home planets, a fleet in flight, a fleet destroyed by the sun and a comet path, with the rules panel](/imgs/blogs/kaggle-orbit-wars-solutions-2.webp)

You start with one 10-ship planet and each turn return launches `[planet, angle, ships]`. Fleets fly straight; crossing the sun kills them, touching a planet means combat (largest arriving force fights the second largest, the survivor fights the garrison). After 500 turns the most ships wins. Matches are 2-player or 4-player, and **both count toward one rating**.

As an MDP: a fully observed state (planets, comets with their future paths, fleets), a variable-length set of launches with continuous angles, a win/loss reward at the end, and one or three simultaneous opponents. The budget is 1 second per turn plus a 60-second overage bank on a CPU the winner calls "relatively slow", and a 100 MiB submission.

## 2. What made it hard: timing in continuous space, on one slow core

Almost every decision reduces to **"how many ships arrive where, and when"**. Targets move, so aiming is an intercept problem; the sun and other planets block lines; and speed depends on fleet size.

![Fleet speed against fleet size on a log axis: 1 ship moves at 1.0, 10 ships at 1.96, 100 ships at 3.72, 1000 ships at the 6.0 maximum](/imgs/blogs/kaggle-orbit-wars-solutions-3.webp)

The official formula is `speed = 1 + 5 * (ln(ships) / ln(1000)) ^ 1.5`; recomputed, 10 ships move 1.96 units per turn and 100 ships 3.72. Arrival time depends on size, and the size you need depends on what the target holds when you arrive. Nine of the top ten precomputed this arithmetic for the network.

The public rules baseline, The Producer, sat "Around 1200" at "100-200ms per step" ([thread](https://www.kaggle.com/competitions/orbit-wars/discussion/704113)), and most of the long tail tuned it. The 2-player versus 4-player split mattered too: 4-player is not zero-sum, since "if you commit hard against one neighbour you mostly just hand the board to the other two" (7th). And matchmaking shifted: the winner trained 90% 2-player because top agents mostly played 2-player, then the ratio "completely inverted" toward 4-player after the deadline.

![Model sizes of the top ten on a log ladder: 1st place at 200M parameters, everyone else between 1M and about 9M, a 27x gap](/imgs/blogs/kaggle-orbit-wars-solutions-4.webp)

The other prize teams that state a size ran 1M to 9M parameters. The winner ran 200M, about 27 times the 4th-place model's 7.5M.

## 3. The scorecard

Ranking was a Gaussian skill rating over each team's latest two submissions (the leaderboard has 4,730 rows; the competition page says 4,729 teams).

| Rank | Team | Score | Family | Key idea | Source |
|---|---|---|---|---|---|
| 1 | Isaiah @ Tufa Labs | 1865.1 | RL self-play | 200M transformer, 15B steps, 4-bit | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin) |
| 2 | Hober Malloc (simjeg) | 1800.1 | RL self-play | 4.3M model, no-launch futures, all-in or no-op | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars) |
| 3 | Felix M Neumann | 1772.1 | RL self-play | Reachability tensor, semantic actions | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/3rd-place-ab-in-den-orbit) |
| 4 | Jake Will | 1758.2 | RL self-play | Intent sizes, 4p PFSP, surrender | [forum post](https://www.kaggle.com/competitions/orbit-wars/discussion/723325) |
| 5 | TonyK | 1754.6 | RL (cloned start) | IMPALA, delayed moving teacher | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-5th-place-solution) |
| 6 | flg | 1754.2 | RL self-play + search | Relative inputs, 2-step search | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/6th-rl-league-search-with-a-custom-edge-atte) |
| 7 | Audun L. Henriksen, Eirik Torp | 1717.3 | RL self-play | ~200 controlled experiments | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/7th-place-solution-how-structured-experiments-sa) |
| 8 | Ender (Billy Bradley) | 1701.0 | RL self-play + search | Micro-step launches, ~USD 170 | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/8th-place-how-i-made-ender) |
| 9 | Boey | 1687.1 | RL self-play | One-GPU JAX PPO, ETA calendar | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/9th-place-solution-end-to-end-jax-ppo) |
| 10 | Xiangyu Liu | 1681.5 | RL self-play | Target-relative ship bins | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/10th-place-solution) |
| 11 | moriiiiiiiiim | 1642.2 | Hybrid | Clone, then PPO league | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/11th-place-solution-standing-on-the-shoulders-of) |
| 12 | One Man Wrecking Machine (Fei Wang) | 1640.3 | RL self-play | IMPALA, teacher KL | [forum post](https://www.kaggle.com/competitions/orbit-wars/discussion/714276) |
| 13 | Luca | 1640.0 | RL self-play + search | 1.2M model, rollout merge | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/13th-place-solo-gold-solution) |

14th (M & J & M.ver2) and 15th (dragon warrior) posted no writeup. All ten prize places did; Jake Will posted in the forum and wrote that he is "not eligible to win prize money", so by his note the 11th team collects.

## 4. The winning solution, explained

Isaiah Pressman set himself three constraints ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin), [code](https://github.com/IsaiahPressman/kaggle-orbit-wars)). Write no code by hand: everything went through Codex. Keep the observation and action space as raw as possible. Use **pure self-play and no imitation**, betting that "given enough training, a sufficiently expressive large model would outperform a better-engineered small one". That last bet is Sutton's Bitter Lesson, and his conclusion is that it held: "spending time scaling training (and having the requisite compute) worked better than spending that time designing a domain-specific, smaller-scale solution."

### The observation: entities, not features

Every planet, comet and fleet becomes one token: position (radial and Euclidean), velocity, an encoded ship count, projected by a per-type MLP into 768 dimensions. To those he adds 17 learned or summary tokens: one summary per player slot, one global summary, four "plan" tokens, four value tokens and four **scratch tokens** with "no explicit purpose except to serve as a shared global workspace". The trunk is a 38-block transformer with 16 heads and 1,536-wide MLPs. My arithmetic: each block holds about 4 x 768 x 768 attention weights plus 2 x 768 x 1,536 MLP weights, about 4.7M, so 38 blocks give about 179M before embeddings and heads, consistent with the stated 200M.

No arrival calendar, no reachability table, no "what if nobody launches" projection: the winner let the network learn the physics.

### The action: pick a target, not an angle

His first action space asked for a raw angle: "a far cry from being competitive".

![Before and after: choosing a raw angle sends most shots into empty space or the sun, choosing a target planet by attention lets the engine solve the angle around the sun](/imgs/blogs/kaggle-orbit-wars-solutions-6.webp)

The fix was to make each owned planet choose a **target planet**. For each source, a Bernoulli logit decides whether to launch at all. A launching source scores every target with an attention dot product, `Q(source) · K(target) / sqrt(d)`. The chosen target's value vector is added back into the source stream, which feeds a truncated discretised logistic mixture with 8 components that picks the fleet size in `[3, num_ships]`. The Rust engine turns `(source, target)` into an angle, "avoiding the sun and other planets when possible". All players' launches come from one forward pass, saving "2-4x the compute". One surprise: a mask blocking silly launches, such as into the sun, "made the trained model worse"; he guesses the unmasked model had to learn more physics, and restored the mask only for late fine-tuning and test time.

### Training: PPO, pure self-play, a gate on the champion

He chose [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) over IMPALA because scaling it "was as easy as increasing the number of requested GPUs". 2-player and 4-player games ran together. The winner got +1 and every loser -1. A checkpoint that beat the previous best in over 70% of evaluation games replaced it, and **policy KL and value cross-entropy terms toward that best checkpoint** stabilised standard PPO with GAE and an entropy bonus.

The simulator was rewritten in Rust with "extensive parity tests against actual replays". Large runs used 2,048 parallel environments with 64-step rollouts on one 8xB200 machine; the final days ran 8,192 environments across four 8xB200 nodes. The 200M model trained at about 6.3M steps per GPU-hour, "~2400 B200-hours" in total. Recomputed: 6.3M x 2,400 = 15.1B steps, which matches the 15 billion in his summary.

### Fitting 200M parameters into 1 second and 100 MiB

Each step up in size "increased dramatically" the strength, so he kept scaling until two walls stopped him: the time limit and the 100 MiB file.

![Bars of file size for 200M weights: fp32 800 MB, fp16 400 MB, int8 200 MB, 4-bit with scales 103.1 MB, only the last under the 104.9 MB cap](/imgs/blogs/kaggle-orbit-wars-solutions-5.webp)

For the file, he used **4-bit NormalFloat (NF4) codebook quantisation**, group size 128, one fp16 scale per group. The quantised model won "~40% of the time" against the full-precision one. That is a real loss, but smaller than shrinking the model; 3-bit encodings lost more than a bigger model gained. The arithmetic shows why 200M is where it stops:

```python
# Illustrative toy of 4-bit NormalFloat-style codebook quantisation.
# Not Isaiah Pressman's code: random Gaussian "weights", group size 128.
import numpy as np
from statistics import NormalDist

rng = np.random.default_rng(0)
w = rng.normal(0, 0.02, size=128 * 4096).astype(np.float32)  # ~524k weights

# 16 levels placed at quantiles of a standard normal, rescaled to [-1, 1]
q = [NormalDist().inv_cdf(p) for p in np.linspace(0.02, 0.98, 16)]
nf4 = np.array(q) / max(abs(min(q)), max(q))
uni4 = np.linspace(-1, 1, 16)                     # plain uniform 4-bit grid

def quantise(w, codebook, group=128):
    g = w.reshape(-1, group)
    scale = np.abs(g).max(axis=1, keepdims=True)  # one fp16 scale per group
    idx = np.abs(g[..., None] / scale[..., None] - codebook).argmin(-1)
    return (codebook[idx] * scale).reshape(-1)

for name, cb in [("uniform 4-bit", uni4), ("normal-quantile 4-bit", nf4)]:
    err = np.sqrt(np.mean((quantise(w, cb) - w) ** 2)) / w.std()
    print(f"{name:22s} relative RMS error = {err:.3f}")

bits = 4 + 16 / 128                               # 4-bit code + fp16 scale per 128
print(f"bits per weight = {bits:.3f}; 200M weights = {200e6 * bits / 8 / 2**20:.1f} MiB")
```

```console
uniform 4-bit          relative RMS error = 0.110
normal-quantile 4-bit  relative RMS error = 0.099
bits per weight = 4.125; 200M weights = 98.3 MiB
```

Bell-shaped weights favour levels packed near zero. At 4.125 bits a weight, exactly 200M parameters would take 98.3 MiB of a 100 MiB cap. His 5M fallback model shipped too, so the real count or encoding must be a little leaner than this sketch; the writeup does not give the byte breakdown. For background on weight-only quantisation, see [GPTQ and AWQ](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq).

For time, linear layers ran in int8 and visible fleets were capped. That still failed on about 8% of 4-player games on slow machines, so with 1 second of overage left the agent **hands the game to a 5M-parameter model**. By the critic's estimate most games were decided by then, and the small model "was able to convert 100% of its winning positions".

### What he would change

With discount γ at 1.0 (to keep the 4-player win-probability head well defined), the model "would just acquire a ship lead and then stall", wasting compute on decided games; he would add surrender or truncation next time, as 2nd, 4th, 6th and 7th did. And after matchmaking flipped he wished for balanced modes plus a league "to help prevent strategic cycles and self-overfitting".

## 5. Runners-up and the best contrasting approach

With RL in every prize place, the best contrast is the opposite RL bet: **small models with heavy hand-built features**, as everyone from 2nd to 10th did.

### 2nd: Hober Malloc, a 4.3M model that sees the future of every planet

simjeg's path is the competition in miniature ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars), [code](https://github.com/SimJeg/orbit-wars)): hand-written heuristics reached the top 50, imitation the top 10, RL fine-tuning the top 5. Then, five days before the end, he trained from scratch, "and it quickly outperformed the models initialized with IL". His final agent uses no imitation at all.

![A 20-turn grid for one planet: my ships grow until turn t+7, then an enemy fleet already in flight lands and the planet flips](/imgs/blogs/kaggle-orbit-wars-solutions-7.webp)

The core feature is a **no-launch future**: for every body he runs the simulator 19 turns ahead *assuming nobody launches again*, recording 10 features per turn (owner, ships, ships needed to capture). A 1D-CNN (290K parameters) reads each series and a 7-layer ModernBERT (3.9M, Ettin "XXS" configuration) mixes up to 44 bodies. Fleets never appear as tokens, only as future flips.

Per body the action is **do nothing or send everything** to a target reachable in under 20 turns, because top players "launched at most one fleet per body" and mostly all-in. The imitation phase picked these choices (launch average precision 81.73, rising to 83.80 with fine-tuning and rotation/opponent test-time augmentation).

Training used [PufferLib](https://github.com/pufferai/pufferlib) on 8xH100 at about 40K steps per second: 10B steps in three 24-hour stages (3B + 3.5B + 3.5B, which sums correctly). Fixes for an agent that "never launched" and 4-player games where "the four agents neutralized each other": a 5x larger entropy coefficient on the launch head than on the target head, stopping rollouts after 40 turns with no actions, and a reward of +1 for winning before turn 500 but only +0.5 for winning at the limit.

### 3rd: Felix M Neumann, semantic actions on a reachability tensor

Felix M Neumann, on his first RL project, used pure self-play PPO ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/3rd-place-ab-in-den-orbit)). Everything reads a JAX-built **reachability tensor** of shape (B, P, P, S, 3): ship count, launch angle and arrival time for every source, target and action.

![Worked example: a 30-ship source and an 8-ship neutral target with two enemy fleets inbound; send all is 30, sortie 21, hold 14, kill at arrival 9](/imgs/blogs/kaggle-orbit-wars-solutions-8.webp)

For most of the competition the actions were fixed fractions: 25%, 50%, 75%, 100%. In the last week, after watching Jake Will's games, he switched to four **semantic actions**: send all; sortie (send as much as possible without losing the source to fleets already in flight); hold (enough to take the target and keep it for 8 rounds); kill at arrival (exactly enough to take it). Each intent resolves to an exact count, so the network never does the arithmetic, and this "increased learning speed by a lot". Per source the head is one 177-way categorical: no-op plus 44 targets times 4 intents.

Edges enter the 6.2M-parameter transformer as graphormer-style **attention biases**, so "a planet can 'attend' more strongly to the targets it can genuinely reach"; game-phase scalars drive FiLM in every block.

Separate 2p and 4p models trained on terminal rewards (+1 to the winner, -1/3 to each 4-player loser so the sum is zero), one PPO epoch per rollout, KL-targeted learning rate. He trained 8.4B steps for 2-player and 2.7B for 4-player on two RTX 6000 Pros at 15k to 19k steps per second. **Entropy was "by far the most important knob"**: annealing it alone stopped the agent spamming tiny fleets. For [PFSP](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals), sampling past checkpoints by how hard they are to beat, he read win rates off rollouts by fixing each opponent for two PPO updates (512 steps).

## 6. The rest of the top ten

### 4th: Jake Will, intents and a 4-player PFSP loop

Jake Will's 7.5M-parameter transformer reads 45 tokens (40 planets, 4 comets, a summary) ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/723325)). Per planet it picks a target, a launch flag and one of three sizes: 100%, **"Capture/Defend"** (enough to keep the target if nobody else launches) or **"Maintain ownership"** (the most you can send and keep the source): the intents 3rd place credited. Features are rotation invariant.

![PFSP weighting curve: weight (25% / win rate) squared, 1 at 25%, 4 at 12.5%, 16 at 6.25%, trios beaten more than 25% of the time dropped](/imgs/blogs/kaggle-orbit-wars-solutions-9.webp)

2-player improved "pretty much monotonically" against recent checkpoints; 4-player did not, so late on he built a PFSP loop. Sample ~200 trios of past checkpoints, play ~50 games against each, keep the trios he beat less than 25% of the time, and weight them quadratically: 25% gets weight 1, 12.5% gets 4. Train ~30M steps, then repeat. In ~300M steps he saw "dramatic improvement ... with no real sign of plateauing". Also: a KL term pulling planets toward a 10% launch rate, an auxiliary head predicting whether a launch flips its target, 4-player rewards of +1, 0, -0.5, -1, and a **surrender rule** (a 2p game ends when both value heads pass an adaptive threshold tuned for 99% correctness) that cut "60% to 70% of turns". He trained ~4B (2p) and ~2B (4p) steps, CPU-bound, so a 20M model trained just as fast. His regret: "Larger model".

### 5th: TonyK, behaviour cloning and a teacher that follows

TonyK is the one prize team whose final agent started from imitation ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-5th-place-solution), [code](https://github.com/tonykozlovsky/orbit-wars-2026-pub)). He cloned a top player's replays with masked cross-entropy, then fine-tuned with IMPALA-style asynchronous actors and V-trace off-policy correction ([actor-critic background](/blog/machine-learning/reinforcement-learning/actor-critic-a2c-a3c)), on one RTX 5090 for about a week.

![Three lanes over training steps: the learner advances, a moving teacher trails it by a fixed lag with a KL pull, a frozen teacher stays at the cloned start and falls further behind](/imgs/blogs/kaggle-orbit-wars-solutions-10.webp)

The distinctive piece is a **delayed moving teacher**: the KL anchor is an older checkpoint that trails the learner by "hundreds of thousands of environment steps". The anchor keeps updates near "a known playable strategy" without pinning the policy to the cloned start. Opponents mixed the live policy with frozen checkpoints, and the simulator was C++. GPT-5.6 drafted the writeup from his code; he reviewed it.

### 6th: flg, relative inputs and a two-step search

flg, the best RL agent in Lux AI Season 2, used a 2.5M-parameter transformer with **no absolute positions or player ids** ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/6th-rl-league-search-with-a-custom-edge-atte)). Geometry enters only through custom edge attention carrying travel times and C++-forecast launch outcomes, "a massive gain". A 51-bin Gaussian histogram value loss beat MSE for stability, a small dense-reward model was distilled into the big one by teacher KL, and a league stabilised 4-player.

![Three frames: a 9-ship capture of an 8-ship neutral, the opponent retaking it two turns later, and the search choosing another of five sampled moves that holds](/imgs/blogs/kaggle-orbit-wars-solutions-11.webp)

At inference in 2-player, he samples 5 candidate actions, plays each against the opponent's argmax, steps twice and keeps the best value. It works "mostly by avoiding short-sighted mistakes" like a capture won by one ship and lost the next turn, worth "+30-40 points". Ending won games early (95% of ships and every planet) shaved "~30 turns of matches lasting 170 turns", and his 2p model "still improves linearly at the end".

### 7th: Audun Ljone Henriksen and Eirik Torp, experiments as a discipline

This team's ~9M-parameter model (part of it training-only auxiliary heads) trained 2.2B steps for 2-player and 1.6B for 4-player in JAX on two GPUs ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/7th-place-solution-how-structured-experiments-sa)). The method is the story: nearly 200 changes, each in its own git worktree, trained 100M steps and played against the baseline in a ~512-game round-robin.

![Bars of win rate against baseline for seven rejected changes: continuous fraction head 50.2%, double batch 41.4%, network fixes 39.1%, reward shaping 34.6%, shorter rollouts 33.4%, live-copy opponent 20.7%, 8-model league 17.6%](/imgs/blogs/kaggle-orbit-wars-solutions-12.webp)

The rejected list is the most useful table in the competition. A bundle of "sensible-looking" network fixes won 39.1%. An 8-model league won 17.6%. [Reward shaping](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law) won 34.6%. Two tricks helped. **Auxiliary future losses** predict ownership, garrisons and production 2, 8, 32 and 64 turns ahead. **Early reset** ends a training episode when a player loses its last *planet* rather than last ship. An analytic planner solves angles (99% of its shots land against a 3,600-angle brute force); since 48 x 48 x 6 = 13,824 solves per step was too slow, only the model's top 4 targets plus 4 random ones are candidates. Their 2p model overfitted its own style; the 4p model, trained with a history-wide opponent pool and rewards of +1 and -1/3, carried the result.

### 8th: Ender, one launch at a time for about USD 170

Billy Bradley's first Kaggle competition cost around USD 170 plus electricity: a 3080 at home plus 11 days of a rented 4090 ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/8th-place-how-i-made-ender), [code](https://github.com/sinking-point/ender)). The final 2-player run took 3.4 days, about USD 51.

![Micro-steps: launch A to B at fraction 1.0, the fleet joins the board, launch C to D at 0.4, then halt; scoring all launches at once means 9,460 candidates, one origin at a time means 43](/imgs/blogs/kaggle-orbit-wars-solutions-13.webp)

Ender decides a turn in **micro-steps**: launch or halt, pick an origin and fraction, pick a target or abort, add the fleet to the board as if it already existed, repeat (up to 16 times). Scoring every launch at once would mean 44 x 43 x 5 = 9,460 candidates per step. One origin at a time means 43. Projected owners and garrisons for 24 turns let the policy abort a launch it dislikes. That fixed launching "slightly too early ... or slightly too late". For launch/halt and the fraction choice, the entropy bonus became a **KL penalty toward a prior** of 90% halt and 1:1:1:1:10 fraction weights, "a huge immediate improvement". Half the 4-player environments stopped at turn 50 to feed the early game, and a short test-time search helped "slightly".

### 9th: Boey, end-to-end JAX PPO

Boey built a parity-tested JAX engine first, then put env, features, masks, rollout and optimiser under JIT and `vmap` on one RTX 4090 or 5090 ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/9th-place-solution-end-to-end-jax-ppo), [code](https://github.com/CJBoey/kaggle-orbit-wars)).

![ETA ruler from 0 to 150 turns: one bucket per turn up to 5, wider buckets to 30, one bucket from 30 to 150; about 95% of launches send the whole garrison](/imgs/blogs/kaggle-orbit-wars-solutions-14.webp)

Incoming fleets go into an **ETA calendar** with 11 buckets (edges 0, 1, 2, 3, 4, 5, 7, 10, 14, 20, 30, 150), dense early because "any fleet still in flight past t around 30 is necessarily a tiny straggler". A 48-step "Planet Future" rollout sits beside it; keeping both "consistently beat keeping either alone". Actions are autoregressive, up to 8 launches per turn through a GRU. He measured "around 95% of launches" sending everything. The 2p net grew from 1M to 5M (warm-started, ~6.35B lineage steps); the 4p net stayed at 1M with an LSTM. Edge features "made training less stable" for him, which he blames on his implementation, not the idea.

### 10th: Xiangyu Liu, precomputed geometry and capture-sized bins

Xiangyu Liu precomputed geometry in a map cache so a "strategic" JAX environment simulates only ownership, garrisons, arrivals and combat; a C++ solver turns decisions into angles at submission ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/10th-place-solution), [code](https://github.com/xiangyu-liu-dev/orbit-wars)).

![Number line from 0 to 40 for a 40-ship source and an 8-ship target: source bins at 10, 20, 30, 40, target-relative bins at 5, 9, 13, 17, with 9 the smallest capturing fleet](/imgs/blogs/kaggle-orbit-wars-solutions-15.webp)

The ~4M-parameter entity transformer chooses source, then target, then a ship bin. The bins mix **source fractions** (25 to 100%) with **target-relative sizes** `ceil(target_ships x k) + 1` for k = 0.5, 1, 1.5, 2, which "helped with neutral capture". Several launches per turn come from re-running the policy with earlier sends applied (4 slots in 2p, 3 in 4p). A finding worth remembering: his 2p submission that re-ran only the policy head beat the fully autoregressive one. Full autoregression cost a lot of speed for "small or none" gain.

### The technique matrix

![Technique matrix: ten top teams as columns, fourteen techniques as rows, filled cells where a writeup reports the technique, with a count per row](/imgs/blogs/kaggle-orbit-wars-solutions-16.webp)

All ten top teams have writeups, so no cell is "?". Everyone rewrote the simulator and let the engine solve angles; only the winner skipped no-launch futures, leagues and separate 2p/4p models, and spent that effort on scale.

## 7. Every other writeup

I found 47 solution writeups: 29 linked from the leaderboard and 18 more in the forum, including the 4th-place post. All are covered here or above.

**RL near the top.** 11th, moriiiiiiiiim, cloned ~3,500 games of Jake Will and Isaiah ("roughly 25th" alone), then ran a PPO league with a ~0.05 KL to the clone on a ~15M model, ~1,150 GPU-hours ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/11th-place-solution-standing-on-the-shoulders-of)). 12th, Fei Wang: IMPALA, teacher KL, UPGO ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/714276)). 13th, Luca: a ~1.2M model for about USD 630 on two B200s; a 4M model "performed much worse" ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/13th-place-solo-gold-solution)). 18th, Slawek Biel, author of The Producer, ended with a clone fine-tuned on Jake Will replays ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/713187)). 19th, Golden Orbit Goblins: cloning then PPO on a GPU simulator at 300,000 to 700,000 transitions per second ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/19th-place-gold-writeup)).

**Small-budget self-play.** 72nd, Gerar Del Toro: ~750K parameters for "about USD 25" ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/gpu-poor-ppo-rich-a-top-2pct-72th-pure-self-play)). 100th, Mark Schatza: Rust plus JAX PPO ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/717226)). 138th, Baran Kucuk: ~3B steps with CUDA rollouts ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/713535)). 946th, Fanghhhh: an MLP baseline ([1](https://www.kaggle.com/competitions/orbit-wars/discussion/705475), [2](https://www.kaggle.com/competitions/orbit-wars/discussion/705478)).

**Clone, then RL.** 36th Nebraskinator ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/713126)), 42nd Mendrika ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/714314)), 48th CPMP, who moved to critic-free GRPO ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/implementing-a-critic-free-rl-in-adversarial-games)), 60th Abhyuday with AlphaStar-style exploiters for 4p ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/rank-55-solution-a-first-time-rl-practitioners)), 68th Shikhar ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/714684)), 80th linrock on a laptop, where cloning "was the majority of the model's strength" ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/bc-and-rl-training-on-a-laptop-80th-place)), 132nd Ayush Thakur ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/724535)) and 1060th Saheb, stuck at the "producer wall" ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/723596)).

**Pure imitation.** 39th Marko Rupnik ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/714467)), 49th XtraLearning, "+9pts per doubling of winner-states" ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/top-50-imitation-learning-solution)), 151st Yusa Aihara with a 7.2M persona model ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/151st-place-solution-imitation-learning), [code](https://github.com/yusa-bot/Kaggle_Orbit_Wars_public)) and 752nd souldrive, whose clone of the 1st-place bot beat The Producer only ~17% of the time ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/708209)).

**Search.** 39th WOOSUNG YOON, simulated annealing that "failed" ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/714020)); 163rd Dapp, a co-evolutionary planner ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/713435)); 186th Ruslan Baynazarov, MCTS over Producer rollouts ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/713494)); 2100th romazu, single-turn MCTS that "probably wasn't the right one" ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/rust-solution-the-good-bits-mcts-game-represent)).

**Rules, mostly tuned Producer variants.** 91st Vincent Schuler, ~1,300 with no learning ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/713354)); 183rd self-play ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/silver-write-up-improving-the-producer-v2-witho)); 220th Kirderf, Optuna over 34 parameters ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-silver-medal-solution-220-4730)); 223rd zongzishuang ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars)); 290th nk for work ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-parameter-tuning)); 349th Yaroslav kholmirzayev, whose identical resubmissions scored 1252.8, 1151.9 and 600.0 ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-replay-driven-tuning-of-a-producerli)); 355th perpetual motion machine ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/simple-wins)); 381st Hikari_30 ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/381th-place-solution)); 431st Seungjun Lee ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-bronze-medal-solution)); 461st Raviksh Singh Dikola ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/building-a-top-scoring-orbit-wars-agent-from-rand)); 991st IamDiganta.7 ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/713708)); 2549th VijaiKurianMathew, whose stated rank, time limit and speed examples conflict with the official rules ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-analytical-solver-844)).

## 8. What did not work

- **Reward shaping**: 34.6% against baseline (7th); dropped by 11th and 72nd too.
- **Live-copy opponents and naive leagues**: 20.7% and 17.6% (7th). History-wide pools and PFSP fixed 4-player for 3rd, 4th and 7th.
- **Fixed sub-100% fractions**: 6th's agent "only used 100%", Boey measured ~95% all-in. Capture-sized intents worked where fractions did not.
- **Hard entropy decay before deployment**: 7th's sharpened 2p model overfit its own style.
- **Early action masks**: 1st's mask made the trained model worse.
- **Bigger models on small budgets**: 13th's 4M lost to its 1.2M; 8th's larger models "learn slower".
- **Pure imitation as the endgame**: 49th, 151st and 752nd plateaued; 2nd's from-scratch run beat his own cloned start.
- **Coding agents as researchers**: strong at implementation, weak at ideas (2nd, 4th, 60th).

## 9. Lessons, and what to do in the next game like this

1. **Build a parity-tested simulator first.** All ten prize teams rewrote the engine; an engine that is "*almost* identical" is worthless (9th).
2. **Let the engine do geometry; let the network choose intent.** 1st found raw angles uncompetitive.
3. **Scale until the inference budget binds, then compress.** 1st went from 1 to 5M experiments to 200M, with NF4 for the file and a 5M fallback for the clock.
4. **Cut dead turns from training**: surrender (4th), early reset (7th), won-game termination (6th). 1st names stalling as his main regret.
5. **Spend opponent diversity where the game is not zero-sum.** Self-play sufficed for 2-player (1st, 4th, 9th); 4-player needed PFSP or history pools (3rd, 4th, 7th).
6. **Run controlled experiments.** RL is "brutally noisy" (3rd); 7th's protocol caught "sensible" changes that lost 61% of games.

**If you enter a competition like this:**

- Week 1: engine rewrite, parity tests, a local rated arena ([OpenSkill](https://crates.io/crates/openskill), as 2nd did).
- Targets plus resolved sizes as actions; a "no-launch future" per entity unless you can afford to let the model learn it.
- PPO from scratch on terminal rewards; imitation only as a speed-up.
- Balance 2p and 4p, with a league for 4p; matchmaking can shift after the deadline.
- Time inference on a slow CPU early and keep a fallback model.
- Anchor PPO with a KL term and anneal entropy on purpose.

Background: [Nash equilibria for MARL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl), [the credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem). Also in this wave: [*Lux AI Season 3*](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions), [*Pokémon TCG AI Battle*](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions), [*Kaggriculture*](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions), [*Maze Crawler*](/blog/machine-learning/learn-from-kaggle/kaggle-maze-crawler-solutions), [*Imitation learning from replays*](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays).

## References

**Competition**
- [Orbit Wars overview and rules](https://www.kaggle.com/competitions/orbit-wars/overview/description), [leaderboard](https://www.kaggle.com/competitions/orbit-wars/leaderboard), [The Producer public agent](https://www.kaggle.com/competitions/orbit-wars/discussion/704113), [episode dataset](https://www.kaggle.com/datasets/kaggle/orbit-wars-episodes-index)

**Top-ten writeups, by rank**
1. [Isaiah Pressman](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin), [code](https://github.com/IsaiahPressman/kaggle-orbit-wars)
2. [Hober Malloc](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars), [code](https://github.com/SimJeg/orbit-wars)
3. [Felix M Neumann](https://www.kaggle.com/competitions/orbit-wars/writeups/3rd-place-ab-in-den-orbit)
4. [Jake Will](https://www.kaggle.com/competitions/orbit-wars/discussion/723325)
5. [TonyK](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-5th-place-solution), [code](https://github.com/tonykozlovsky/orbit-wars-2026-pub)
6. [flg](https://www.kaggle.com/competitions/orbit-wars/writeups/6th-rl-league-search-with-a-custom-edge-atte)
7. [Audun Ljone Henriksen, Eirik Torp](https://www.kaggle.com/competitions/orbit-wars/writeups/7th-place-solution-how-structured-experiments-sa)
8. [Ender](https://www.kaggle.com/competitions/orbit-wars/writeups/8th-place-how-i-made-ender), [code](https://github.com/sinking-point/ender)
9. [Boey](https://www.kaggle.com/competitions/orbit-wars/writeups/9th-place-solution-end-to-end-jax-ppo), [code](https://github.com/CJBoey/kaggle-orbit-wars)
10. [Xiangyu Liu](https://www.kaggle.com/competitions/orbit-wars/writeups/10th-place-solution), [code](https://github.com/xiangyu-liu-dev/orbit-wars)

**Other writeups, by rank:** [11th](https://www.kaggle.com/competitions/orbit-wars/writeups/11th-place-solution-standing-on-the-shoulders-of), [12th](https://www.kaggle.com/competitions/orbit-wars/discussion/714276), [13th](https://www.kaggle.com/competitions/orbit-wars/writeups/13th-place-solo-gold-solution), [18th](https://www.kaggle.com/competitions/orbit-wars/discussion/713187), [19th](https://www.kaggle.com/competitions/orbit-wars/writeups/19th-place-gold-writeup), [36th](https://www.kaggle.com/competitions/orbit-wars/discussion/713126), [39th-a](https://www.kaggle.com/competitions/orbit-wars/discussion/714467), [39th-b](https://www.kaggle.com/competitions/orbit-wars/discussion/714020), [42nd](https://www.kaggle.com/competitions/orbit-wars/discussion/714314), [48th](https://www.kaggle.com/competitions/orbit-wars/writeups/implementing-a-critic-free-rl-in-adversarial-games), [49th](https://www.kaggle.com/competitions/orbit-wars/writeups/top-50-imitation-learning-solution), [60th](https://www.kaggle.com/competitions/orbit-wars/writeups/rank-55-solution-a-first-time-rl-practitioners), [68th](https://www.kaggle.com/competitions/orbit-wars/discussion/714684), [72nd](https://www.kaggle.com/competitions/orbit-wars/writeups/gpu-poor-ppo-rich-a-top-2pct-72th-pure-self-play), [80th](https://www.kaggle.com/competitions/orbit-wars/writeups/bc-and-rl-training-on-a-laptop-80th-place), [91st](https://www.kaggle.com/competitions/orbit-wars/discussion/713354), [100th](https://www.kaggle.com/competitions/orbit-wars/discussion/717226), [132nd](https://www.kaggle.com/competitions/orbit-wars/discussion/724535), [138th](https://www.kaggle.com/competitions/orbit-wars/discussion/713535), [151st](https://www.kaggle.com/competitions/orbit-wars/writeups/151st-place-solution-imitation-learning), [151st-code](https://github.com/yusa-bot/Kaggle_Orbit_Wars_public), [163rd](https://www.kaggle.com/competitions/orbit-wars/discussion/713435), [183rd](https://www.kaggle.com/competitions/orbit-wars/writeups/silver-write-up-improving-the-producer-v2-witho), [186th](https://www.kaggle.com/competitions/orbit-wars/discussion/713494), [220th](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-silver-medal-solution-220-4730), [223rd](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars), [290th](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-parameter-tuning), [349th](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-replay-driven-tuning-of-a-producerli), [355th](https://www.kaggle.com/competitions/orbit-wars/writeups/simple-wins), [381st](https://www.kaggle.com/competitions/orbit-wars/writeups/381th-place-solution), [431st](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-bronze-medal-solution), [461st](https://www.kaggle.com/competitions/orbit-wars/writeups/building-a-top-scoring-orbit-wars-agent-from-rand), [752nd](https://www.kaggle.com/competitions/orbit-wars/discussion/708209), [946th-1](https://www.kaggle.com/competitions/orbit-wars/discussion/705475), [946th-2](https://www.kaggle.com/competitions/orbit-wars/discussion/705478), [991st](https://www.kaggle.com/competitions/orbit-wars/discussion/713708), [1060th](https://www.kaggle.com/competitions/orbit-wars/discussion/723596), [2100th](https://www.kaggle.com/competitions/orbit-wars/writeups/rust-solution-the-good-bits-mcts-game-represent), [2549th](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-analytical-solver-844)

**Related posts:** [Simulation competitions](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work), [Hungry Geese](/blog/machine-learning/learn-from-kaggle/kaggle-hungry-geese-solutions), [Lux S1](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions), [Lux S2](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions), [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo), [Multi-agent RL](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals), [Actor-critic](/blog/machine-learning/reinforcement-learning/actor-critic-a2c-a3c), [Reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law), [Nash equilibria](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl), [Credit assignment](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem), [GPTQ and AWQ](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq)

**Libraries and papers**
- [PufferLib](https://github.com/pufferai/pufferlib) (2nd), [Ettin encoders](https://huggingface.co/blog/ettin) (2nd's ModernBERT config), [OpenSkill](https://crates.io/crates/openskill)
- Schulman et al., [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347); Espeholt et al., [IMPALA and V-trace](https://arxiv.org/abs/1802.01561); Vinyals et al., [AlphaStar and PFSP](https://www.nature.com/articles/s41586-019-1724-z); Dettmers et al., [QLoRA and NF4](https://arxiv.org/abs/2305.14314); Ying et al., [Graphormer attention biases](https://arxiv.org/abs/2106.05234); Sutton, [The Bitter Lesson](http://www.incompleteideas.net/IncIdeas/BitterLesson.html)

**Posts linked above.** [Lux S3](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions) · [PTCG](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions) · [Kaggriculture](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions) · [Maze Crawler](/blog/machine-learning/learn-from-kaggle/kaggle-maze-crawler-solutions) · [Imitation](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays)
