---
title: "Lux AI Season 3 on Kaggle: fog of war, hidden rules, and the season deep RL took the crown back"
date: "2026-12-09"
publishDate: "2026-12-09"
description: "Lux AI Season 3 (NeurIPS 2024) put 16 ships on a fogged 24x24 board with rules that change every game. Flat Neurons won with large-scale IMPALA self-play, a memory-equipped network and a leaderboard trick to hide it from imitators; Frog Parade took 2nd with a Rust engine and PPO; imitation of those two filled most of the rest of the top ten. All 16 published writeups, explained."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "lux-ai", "self-play", "imitation-learning", "partial-observability", "impala", "ppo", "jax"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 19
---

> **TL;DR.** Lux AI Season 3 (December 2024 to March 2025, 701 teams, $50,000) is a 1v1 game of 16 ships on a fogged 24x24 map, played as five 100-step matches on one map whose hidden rules are re-rolled every game. Flat Neurons won at 2831.4, about 400 points clear, with large-scale IMPALA self-play, a network with memory and an enemy-prediction head, and schedules that kept rewards and entropy on target. Frog Parade (2nd) rewrote the engine in Rust under tests and trained PPO on two home GPUs. Five of the top ten were imitation learners copying those two. All 16 published writeups are covered. **The one lesson:** when a game hides its state, first write code that recovers everything recoverable, then give the network memory for the rest.

![Approach strip with RL self-play lit](/imgs/blogs/kaggle-lux-ai-season-3-solutions-1.webp)

The strip moves back to **RL self-play**. [Season 1](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions) went to one network commanding every unit; [Season 2](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions) went to a hand-written bot. Season 3 handed the title back to deep RL. Season 2's winner ry_andy_ finished 17th here and its 3rd, SiestaGuru, 12th ([final leaderboard](https://www.kaggle.com/competitions/lux-ai-season-3/leaderboard)). Ladder mechanics are in [how Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work).

## 1. The game in 60 seconds

Two fleets start in opposite corners of a 24x24 map. Around each **relic node** is a 5x5 window, and a few hidden tiles in it score one point per step for each tile a ship stands on. You can see a relic; you never see which tiles score. The [official spec](https://github.com/Lux-AI-Challenge/Lux-Design-S3/blob/main/docs/specs.md) says they "can only be discovered by trial and error."

![Game card: fogged 24x24 board, mirrored relics with hidden point tiles, rules annotated](/imgs/blogs/kaggle-lux-ai-season-3-solutions-2.webp)

Ships start with 100 energy (max 400) and recharge from a drifting energy field. Moving costs 1 to 5 energy. **Sap** hits any tile within a square range of 3 to 7, costs 30 to 50 energy, drains that much from each enemy on the tile and a fraction (the dropoff factor: 0.25, 0.5 or 1) from enemies next to it. Asteroids block; nebulae blind and drain; both drift.

The twist is the **game**: five 100-step matches on the same map with the same hidden parameters. The ranges are public, the values are not. Each match goes to whoever banked more relic points; the game to whoever won more matches. Relics keep spawning during the first one to three matches.

The time limit was an open gap in our bank; it is settled now. The [Kaggle environment config](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/lux_ai_s3/lux_ai_s3.json) sets `actTimeout: 3` (3 seconds per step) and `remainingOverageTime: 60` (a 60-second bank), over 506 steps (5 x 101 frames, plus one). Flat Neurons confirm the bank in practice: past 30 seconds of overage they switched test-time augmentation off. The submission cap was 100 MB.

As an MDP: each team sees a fogged slice (own ships, tiles within sensor range 1 to 4, scores), issues up to 16 simultaneous unit actions, and gets a sparse reward against a learning opponent. A **partially observable**, multi-agent, zero-sum game with a **per-game hidden task**, closer to meta-RL than to Season 2. Background: [multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals).

## 2. What changed since Season 2, and what made it hard

![Season 2's 48x48 visible board beside Season 3's 24x24 fogged board, to scale](/imgs/blogs/kaggle-lux-ai-season-3-solutions-3.webp)

Season 2 was a fully visible 48x48 Mars over 1,000 turns at about 3 seconds per CPU step, where inference cost picked rules. Three changes decided Season 3.

**A small board.** 576 tiles fit in one convolutional or attention pass. The 5th-place author could "start training at home on a small GPU with only 8GB of memory."

**A fast environment.** The [official engine](https://github.com/Lux-AI-Challenge/Lux-Design-S3) is written in JAX and batches on GPU. The 5th and 10th places built fully jitted JAX training loops on it; the 2nd rewrote it in Rust for 110,000 steps per second. Simulation stopped being the bottleneck.

**Hidden state with structure.** The map is symmetric, hidden parameters come from short known lists, and the score counter tells you how many of your ships stand on point tiles. So most of what is hidden can be recovered exactly by bookkeeping, and all ten top-ten writeups wrote that bookkeeping by hand.

Point-tile deduction is the cleanest case: each step gives an equation, points gained = point tiles under your ships.

![Three frames: score arithmetic pins two point tiles, symmetry copies them, enemy score locates unseen enemies](/imgs/blogs/kaggle-lux-ai-season-3-solutions-4.webp)

```python
# Illustrative toy of point-tile deduction: not any team's code.
# Each step: which candidate tiles our ships stood on, and how many points we got.
from itertools import product

window = ["b2", "c3", "d4", "e5"]            # relic-window tiles we have visited
steps = [({"b2", "c3", "d4"}, 2),            # 3 tiles occupied, +2 points
         ({"b2", "e5"}, 0)]                  # 2 tiles occupied, +0 points

alive = []
for bits in product([0, 1], repeat=len(window)):
    pts = dict(zip(window, bits))
    if all(sum(pts[t] for t in occ) == got for occ, got in steps):
        alive.append(pts)

print(f"{len(alive)} of {2 ** len(window)} layouts survive")
for t in window:
    vals = {a[t] for a in alive}
    print(t, "point tile" if vals == {1} else "empty" if vals == {0} else "unknown")
```

```console
1 of 16 layouts survive
b2 empty
c3 point tile
d4 point tile
e5 empty
```

Two steps settle four tiles. EcoBangBang (6th) tried a Bayesian update (prior 0.25 per tile) and a linear-equation solver; the equations were faster but broke on one unregistered point, so they kept only recent equations. Vadasz (7th) inverted it for the enemy: if their score rises by K while unseen, put K enemy ships on the known point tiles nearest their base.

The energy field fell to the same trick. Frog Parade saw that two symmetric hidden nodes make the whole field, **precomputed every configuration**, and let a few observed tiles eliminate all but one.

![Candidate energy fields eliminated by three observed tiles; the survivor fills the map](/imgs/blogs/kaggle-lux-ai-season-3-solutions-5.webp)

Their tests asserted an exact energy field in more than 99% of observations and that inference "should never provide false information." What bookkeeping cannot recover (enemy movement in the fog, opponent intent) is where learned memory came in, and where the top two pulled away.

## 3. The scorecard

All ten top-ten teams published, and six more did too: **16 solution writeups found, all covered.** The organiser's [conclusion post](https://www.kaggle.com/competitions/lux-ai-season-3/discussion/569919) counts "704 teams and 800+ competitors" against 701 leaderboard rows; both are recorded. The top eight shared $10k, $8k, $7k, then $5k each.

| Rank | Team | Rating | Family | Key idea | Source |
| --- | --- | --- | --- | --- | --- |
| 1 | Flat Neurons | 2831.4 | RL self-play | IMPALA, ResNet + ConvLSTM + transformer, enemy-prediction head, 85/15 hiding | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/flat-neurons-1st-place-approach-by-flat-neurons), [code](https://github.com/tonykozlovsky/lux-ai3-pub) |
| 2 | Frog Parade | 2425.8 | RL self-play | Rust engine under tests, exact inference, PPO + teacher KL | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/frog-parade-frog-parade-s-solution), [code](https://github.com/IsaiahPressman/kaggle-lux-2024) |
| 3 | aDg4b | 2306.1 | Imitation | Two UNets cloning Frog Parade, fine-tuned on Flat Neurons | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/adg4b-imitation-learning-3rd-place-solution), [code](https://github.com/w9PcJLyb/lux3-bot) |
| 4 | YumeNeko | 2152.5 | Imitation | UNet on Frog Parade, model switch on sap dropoff | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/yumeneko-4th-place-solution-imitation-learning-app), [code](https://github.com/KASSII/Kaggle_LuxAI-s3) |
| 5 | OneUpKiwi | 2101.3 | RL self-play | xLSTM, JointPPO, all JAX | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/oneupkiwi-kiwis-xlstm-agent-5th-place-solution), [code](https://github.com/Elias-Buerger/kaggle-lux-s3) |
| 6 | EcoBangBang | 2093.6 | RL self-play | V-trace + teacher KL; climbed after dropping UPGO | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/ecobangbang-ecobangbang-s-approach-yet-another-rl-), [code](https://github.com/flynnwang/eco_bang_bang) |
| 7 | Vadasz | 2048.5 | Imitation | UNet run as ONNX in C#, two-model ensemble | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/vadasz-vadasz-agent-7th-solution), [code](https://github.com/zoli1984/LuxAIS3) |
| 8 | Gregor Lied | 2035.6 | Imitation | One model, 10 teachers, agent-ID conditioning | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/gregor-lied-8th-place-solution-imitation-learning), [code](https://github.com/gregorlied/lux-s3/tree/main) |
| 9 | team-k | 1975.9 | Imitation | Two-stage fine-tune, min-cost-flow assignment | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/team-k-9th-place-solution), [code](https://github.com/kuto5046/kaggle-luxai-s3) |
| 10 | Boey | 1884.5 | RL self-play | End-to-end JAX PPO, prioritised fictitious self-play | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/boey-10th-place-solution-boey-end-to-end-jax-rl) |

Five RL, five imitation, and every imitation team cloned the two RL teams above them. Supervised learning on replays lights Imitation, but here it is a dependent family: it existed because Frog Parade and Flat Neurons had done the RL.

## 4. The winning solution, explained

Flat Neurons (TonyK, Kat-ies, Sergei Zhgirovski, Andrew Volchek): "multi-agent reinforcement learning (RL), primarily employing the IMPALA algorithm with enhancements like dynamic reward scaling and adaptive entropy." Each piece answers a difficulty of this game.

### The network: one trunk with memory, one window per ship

![Flat Neurons' network as tensors: trunk with ConvLSTM and transformer, enemy, value and per-ship heads](/imgs/blogs/kaggle-lux-ai-season-3-solutions-6.webp)

**Input.** About 1,000 one-hot and 100 continuous features per tile. Each quantity is encoded twice, normalised and binned, so the net can treat 3 energy and 30 energy as different kinds of thing. A hand-written state tracker feeds in every hidden parameter pinned down so far.

**Trunk.** 128 channels on the 24x24 grid, 24 residual blocks, a **ConvLSTM**, then 4 transformer blocks across all 576 tiles. The ConvLSTM's hidden state is itself a 24x24x128 map carried across steps, so "an enemy went into that nebula four steps ago" persists without hand-coding.

**Enemy-prediction head.** A conv head predicts, for the next tick, where enemies are, which tiles are adjacent to them, and what they can see. It is trained **supervised** (weighted BCE) on whatever of the future gets observed, and its output feeds the action heads and the next step's input. The network is taught to carry a belief about the fog.

**Per-ship heads.** Each of the 16 ships gets a 15x15 window of the trunk centred on itself, plus its own features. A movement head outputs 6 logits (stay, four moves, sap); a sap-target head outputs one logit per window tile.

![A ship's 15x15 sap window with the brightest target in fog, where an enemy is predicted](/imgs/blogs/kaggle-lux-ai-season-3-solutions-7.webp)

Why 15x15? Sap range is 3 to 7, and 2x7+1 covers the largest. The sap head trains **without masking**, only on steps where the ship chose to sap. Per-ship windows also solve stacking for free: two ships on one tile have different energies and can act differently.

### Training: IMPALA, plus four stabilisers

The learner is [IMPALA](https://arxiv.org/abs/1802.01561) with V-trace, UPGO (from [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z)), TD losses and entropy. Actors play games on slightly stale weights and V-trace corrects for it (background: [actor-critic methods](/blog/machine-learning/reinforcement-learning/actor-critic-a2c-a3c)). When pure self-play plateaued, they added four things.

**Teacher KL.** A frozen best-so-far model; a KL term keeps the student's policy near it and a second loss aligns value heads, preventing "forgetting of previously learned skills."

**A frozen opponent pool.** Some games against older checkpoints, against "overfitting to a single self-play style." Fractions are not published.

**Dynamic reward scaling.** A sliding average of returns over about 5,000 batches sets a multiplier that keeps returns near [-5, +5], whether the agent scores rarely (early) or constantly (late).

**Dynamic entropy.** Each head gets a **target entropy** decaying linearly to 0 over 100M steps (0.9 for movement, 3.9 for sap target), and the coefficient adjusts itself to track it. Past 100M they restarted lower, at 0.45 and 2.0, accepting "short-term performance dips."

![Target entropy decaying from 3.9 and 0.9 to zero, then restarting lower](/imgs/blogs/kaggle-lux-ai-season-3-solutions-8.webp)

For scale: uniform over 6 moves is ln 6 = 1.79 nats, so 0.9 is half of maximal randomness; uniform over 225 tiles is ln 225 = 5.42, so 3.9 is about 72%. You specify the behaviour, not the knob:

```python
# Illustrative toy of "dynamic entropy": not Flat Neurons' code.
# Fake policy: the bigger the bonus coefficient, the higher the entropy it
# settles at. The controller only ever sees (target, entropy).
import math

def target(step, start, horizon=100):        # step in millions
    return max(0.0, start * (1 - step / horizon))

def settles_at(coef):                          # stand-in for "learning"
    return 1.79 * coef / (coef + 0.005)        # 1.79 = ln(6), uniform head

entropy, coef = 1.79, 0.01
for step in range(0, 101):
    t = target(step, start=0.9)
    coef *= math.exp(2.0 * (t - entropy))      # below target: raise the bonus
    entropy += 0.3 * (settles_at(coef) - entropy)
    if step % 20 == 0:
        print(f"step {step:3d}M  target {t:.2f}  entropy {entropy:.2f}  coef {coef:.5f}")
```

```console
step   0M  target 0.90  entropy 1.39  coef 0.00169
step  20M  target 0.72  entropy 0.72  coef 0.00351
step  40M  target 0.54  entropy 0.54  coef 0.00205
step  60M  target 0.36  entropy 0.37  coef 0.00120
step  80M  target 0.18  entropy 0.20  coef 0.00055
step 100M  target 0.00  entropy 0.05  coef 0.00012
```

The entropy locks onto the line and the coefficient does whatever keeps it there. Why the balance matters: [exploration vs exploitation](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension).

### Reward, scale and test time

They tried ten shaped rewards (relic points, damage, deaths, discovery, vision) and kept almost none: **±1 per match** plus **±2.5 over the whole game for points**. Their check: win all five matches with all points and the return is 5 x 1 + 2.5 = +7.5. The small point term prevents "do nothing" stagnation once a game looks decided (see [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law) for why shaped terms get gamed).

The final model took about 1.5B steps over 3 to 4 days, over 20B across all experiments, with bfloat16 and `torch.compile` (about 1.5x). On Kaggle it is mirrored to start at (0, 0), averages x/y flips, and acts **greedily**.

### Hiding from the imitators

The most original part is not learning. Other agents were cloning the leaders' replays, and Flat Neurons already had a model holding 3rd. So the submission carried **two models**: the proven one in 85% of games, the candidate in 15%, with a log line saying which played.

![20 game tiles, 17 weak and 3 strong, with the win-rate arithmetic](/imgs/blogs/kaggle-lux-ai-season-3-solutions-9.webp)

Top agents played "roughly 1,000 matches per day," so about 150 strong games a day, enough to pin a 50% win rate to about ±8 points at 95% (1.96 x √(0.25/150) ≈ 0.08; our arithmetic). An imitator gets a blend of two policies with different inputs. When two large models no longer fit, they injected **noise into the logits** at a fixed probability instead, playing strong only in some rounds. The final 405-point gap suggests the real strength stayed hidden until the end.

## 5. Runners-up and the best contrasting approach

### 2nd: Frog Parade, a Rust engine and exact inference

Frog Parade is IsaiahP (of Season 1 winners Toad Brigade) and Garrett M. Short on time and wary of writing bug-free features in JAX, they **rewrote the engine and all feature engineering in Rust**, test-first, keeping the model in Python ([repo](https://github.com/IsaiahPressman/kaggle-lux-2024): about 10,800 lines of Rust, 6,500 of Python). Integration tests checked parity with the official engine over many seeds, flagged every missed change in the mid-competition rules update, and "found... a few bugs in the competition rules engine itself."

The model: a squeeze-excitation ResNet, 8 blocks at width 256, about 10M parameters, with 10 frames of history. The value head sees both teams and outputs win probabilities, a deliberate "cheat" that stabilises training and is never used at test time. Each ship picks among 10 actions (no-op, 4 moves, 5 sap ranges); a shared 24x24 map picks the sap target. Training was [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) with masking, entropy and teacher KL, GAE with gamma 0.9999 to 1.0, and a sparse ±1 reward. A per-unit value factorisation never worked: the [credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) in miniature.

One desktop (Ryzen 9950X, RTX 3090, RTX 2070 Super): 110,000 simulator steps per second, so the GPU was the bottleneck; the 10M model trained at 430 steps per second for about 300M steps, about 8 days. Check: 300M / 430 ≈ 698k seconds ≈ 8.1 days. At test time they **sampled** actions, because "a mixed strategy helps the agent with blind sapping and dodging opposing blind saps," averaging over three symmetries.

Their diagnosis of the loss is the best line of the season:

![Frog Parade's sap mask near known point tiles versus Flat Neurons' blind sap into fog](/imgs/blogs/kaggle-lux-ai-season-3-solutions-10.webp)

They allowed blind saps only "on or next to a known point tile," and "this may have been a mistake, as team Flat Neurons made excellent use of such blind saps on tiles that would otherwise seem irrelevant." Next time: ban only what is "certain to be useless." A mask is a prior you cannot unlearn. They also left 62 MB of submission budget unused and said they should have scaled.

### 3rd: aDg4b, imitation that beat a month of rules

aDg4b (egrehbbt) also wrote [Relicbound](https://www.kaggle.com/code/egrehbbt/relicbound-bot-for-lux-ai-s3-competition), the public rules bot half the field built on. By mid-January he had "hit my limits" with rules; after days of preparing replays and "just a couple of hours of training," an imitation bot beat his best rules agent. That is the season in one sentence. (Background: [offline RL](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets).)

Two UNets: a Unit-UNet reading 28 feature maps plus 17 globals that outputs one 6-way action distribution **per tile**, and a unit-wise SAP-UNet for the target. Data selection differs from our bank's summary, so this follows the writeup: from lost games he kept only the won matches, from won games all matches, never matches after the game was decided. The hard part was preprocessing. A replay holds the full state, but the copied agent saw a fogged slice, so he re-ran his own tracker on what **that agent** saw and trained on the result; otherwise the clone learns to rely on information it will never have. Games were mirrored to start at (0, 0), with a weighted loss for the resulting move skew. The final model trained on Frog Parade and fine-tuned on Flat Neurons.

A per-tile policy raises a question every map-level imitator faced: what do stacked ships do?

![One tile with four ships and one distribution, split three ways by 3rd, 4th and 9th place](/imgs/blogs/kaggle-lux-ai-season-3-solutions-11.webp)

aDg4b gives the tile's action to the higher-energy half of its ships; the writeup does not say what the rest do.

## 6. The rest of the top ten

### 4th: YumeNeko, imitation with a model switch

YumeNeko cloned Frog Parade only, with a UNet from [Season 1's 6th place](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293776), treating each tile as 6-way **multi-label** since stacked ships may differ.

![Imitation training data per team: large Frog Parade bases, short fine-tunes on one best teacher](/imgs/blogs/kaggle-lux-ai-season-3-solutions-12.webp)

It trained on 19,787 Frog Parade episodes, then fine-tuned on 1,046 from the best final submission. Inference used 8-way augmentation, a cumulative-probability cutoff (0.7 for actions, 0.6 for sap targets) against rare bad picks, and sequential sampling for stacks: after a ship picks Up at 0.50, Up drops by 1/4 to 0.25 and renormalises to 0.33 for the next ship. The signature idea is a **model switch**: the sap dropoff factor matters but is only learned after a sap lands, so two models were trained, without and with it, and the agent switches once it is known.

### 5th: OneUpKiwi, xLSTM and JointPPO, all in JAX

OneUpKiwi built a fully jitted loop on [PureJaxRL](https://github.com/luchris429/purejaxrl). A [ConvNeXt](https://arxiv.org/abs/2201.03545) encodes the map, a transformer mixes map, unit and global tokens, and an [xLSTM](https://arxiv.org/abs/2405.04517) carries memory. Following [JointPPO](https://arxiv.org/abs/2404.11831), the actor predicts ship actions **one after another**, each conditioned on those already chosen, so ship 2 knows what ship 1 will do. A separate critic sees more; only the 2M-parameter actor ships.

![Opponent mixes: 75/25 latest versus past checkpoints for 5th and 10th, unpublished for 1st](/imgs/blogs/kaggle-lux-ai-season-3-solutions-13.webp)

A small model learned by curriculum (16x16 map shaped, full map shaped, full map sparse), then a larger one was distilled from it for 100M steps and trained about 800M more on shaped reward, which here beat sparse. Self-play used the latest checkpoint in 75% of games and one of the last 128 in 25%, all vmapped on the GPU. Loudest advice: **visualise** the model's inputs; most bugs surfaced that way.

### 6th: EcoBangBang, RL that worked at the last minute

![EcoBangBang's rating over time: RL failed, rules carried, RL climbed after two fixes](/imgs/blogs/kaggle-lux-ai-season-3-solutions-15.webp)

RL failed for 50+ days, never above 700. A rules bot reached about 1,500 and fixed feature bugs along the way. Back on RL, it finally worked 16 days out thanks to a **zero-sum value baseline** from IsaiahP's Season 1 code: "it's just not enough... to make the reward function zero-sum." It stalled near 1,400 until, ten days out, they dropped the **UPGO** loss, an order of magnitude larger than the rest, and climbed past 1,900. The model: a 16-layer ResNet (13.3M parameters), each ship reading the trunk at its tile plus its energy, 230 actions (5 moves, 225 sap targets), V-trace with teacher KL.

### 7th: Vadasz, imitation in C#

Vadasz parsed replays in C#, trained a UNet in PyTorch and ran it as ONNX inside a C# agent. Its features are inference made visible: confirmed, ruled-out and candidate score tiles, an exploration heatmap, and predicted enemy positions from enemy score gains (figure 4). About 20k Frog Parade samples, then a fine-tune on about 1.4k Flat Neurons samples; two models averaged. "Validation error served only as an indicator," so versions were compared head to head over 40 games.

### 8th: Gregor Lied, one model for ten teachers

Gregor Lied trained the two-UNet split on 11,681 won games from 10 Flat Neurons and Frog Parade agents. Different teachers act differently, so the model is **conditioned on agent ID** with a head per agent (from [Season 1's 4th place](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296938)) and told at inference to imitate Frog Parade's best. A [Diffusion Transformer](https://arxiv.org/abs/2212.09748)-style head was ensembled in. He also dropped decided matches, where Boey's and aDg4b's agents stopped playing.

### 9th: team-k, min-cost flow over a cloned policy

Team-k cloned Frog Parade in two stages (7,935 winning episodes, then 1,550 wins and losses of a newer submission) and found mixing policies did not help. Their sap map used a Focal Tversky loss masked to reachable tiles. The distinctive step is **action assignment by minimum cost flow**: cost 1 - p(action), plus a penalty for moving into an occupied cell, so stacked ships spread out. A change shipped only if it won significantly over about 100 local games.

### 10th: Boey, end-to-end JAX and prioritised fictitious self-play

Boey's jitted PureJaxRL pipeline ran at 80,000 steps per second on one RTX 4090, with PPO and backpropagation through time. Opponents: 75% self-play, 25% frozen past versions chosen by **prioritised fictitious self-play** from AlphaStar, playing more against those that still win. Switching to sparse reward for only the last 10% of training "still led to significant performance gains."

![Rating against environment steps: the 10th-place agent saw far more steps than the winner](/imgs/blogs/kaggle-lux-ai-season-3-solutions-14.webp)

Boey's two submissions are a clean experiment: a shared network trained about 58B steps (1771.5), a version with a **centralised critic** at half the speed trained about 23B (1884.5). Check: 80k x 8 days ≈ 55B, 40k x 7 days ≈ 24B. Their verdict: a "higher-capacity model (10M+ parameters) rather than maximizing training throughput would have yielded better results." The 10th-place agent saw 15 to 40 times more steps than the winner's final model.

### The technique matrix

![Technique matrix of the top ten teams against twelve techniques with counts per row](/imgs/blogs/kaggle-lux-ai-season-3-solutions-16.webp)

Hand-written hidden-state inference is 10 of 10, and a separate sap-target head 9 of 10. Everything else splits by camp: the RL teams own stability (teacher distillation, frozen opponents, privileged critics, recurrence), the imitation teams own data (winner filtering, fine-tunes on one best teacher, ensembles). Ten of ten top-ten teams have writeups, so every cell has a source.

## 7. Every other writeup

**RL.** 3Comets ([14th](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/3comets-multi-agent-rl-silver-solution-by-3comets-)) plateaued with per-unit RNN meta-RL, then jumped from 150th-plus to 11th to 15th in a day with hand-computed fragments, a 47x47 egocentric view and [MAPPO](https://arxiv.org/abs/2103.01955). Their point-difference reward meant agents never learned to sacrifice points for an ambush.

**Rules on Relicbound.** Hajime.T & Kazuhiro.O ([25th](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/hajime-t-kazuhiro-o-a-solution-that-i-hope-will-ea)) added an all-hands relic hunt, an end-of-match energy "avalanche," drift-aware routing and score-based blind saps. Akerun-run ([92nd](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/akerun-run-bronze-medal-border-solution-finally-in)) rallied units to discoveries and added sap within Manhattan distance 8; imitation failed when broken state tracking sent units "in only one direction." Pizzaboi and teammate ([around 65th](https://www.kaggle.com/competitions/lux-ai-season-3/discussion/567567)) added nebula estimation, shared-damage saps and defensive barriers.

**Rules from scratch.** tr ([21st](https://www.kaggle.com/competitions/lux-ai-season-3/discussion/568196)) scored every (unit, task) pair with one heuristic designed to be learnable later. Monkey ([81st](https://www.kaggle.com/competitions/lux-ai-season-3/discussion/568409), "77th" when posted) combined Bayesian exploration, safety-aware pathfinding, coordinated saps and roles.

The best published rules bot (tr, 1339.4) finished about 545 points below the 10th-place learner.

## 8. What did not work

- **Strict masks.** Frog Parade's blind-sap mask cost them the final; 3Comets found the reverse risk (missing energy masks wasted training). Mask only the certainly meaningless.
- **UPGO at full weight.** EcoBangBang climbed only after removing it; Flat Neurons kept it. Loss scale, not the method.
- **Long memory in imitation.** YumeNeko's LSTM and Conv3D "deteriorated significantly"; memory paid off only for RL teams.
- **Imitation then RL.** YumeNeko's 2 to 3 weeks of RL fine-tuning collapsed the clone or never improved it.
- **Naive teacher mixing.** No gain for YumeNeko or team-k; agent-ID conditioning made it work for 8th.
- **Shaped and point-difference rewards.** Flat Neurons dropped ten shaped terms; 3Comets' reward paid for leading in lost matches. OneUpKiwi is the exception.
- **Throughput over capacity.** Boey's 58B-step model lost to its 23B-step one; EcoBangBang's 26-layer net gained nothing, so bigger is not automatic either.

## 9. Lessons, and what to do in the next game like this

1. **Recover everything recoverable with tested code.** Ten of ten did; Frog Parade's assertions (never false, never less than observed, symmetric) are the standard.
2. **Make the simulator fast and faithful before training.** Rust at 110k steps per second, JAX at 80k; parity tests caught rule changes and official bugs.
3. **Stabilise self-play with a teacher and a past.** Teacher KL, frozen opponents, privileged critics, and a target entropy instead of a tuned coefficient.
4. **Give each unit its own view of a shared trunk.** Per-ship windows handle stacking for free; per-tile policies need extra machinery.
5. **Public replays make imitation the cheapest strong baseline, and a threat.** If you are being copied, test in hiding (85/15).
6. **Masks are priors you cannot unlearn.**

**If you enter a competition like this:**

- List every hidden quantity and its possible values; build tested eliminators.
- Measure environment steps per second before writing a model.
- Mirror to one start corner; add symmetry augmentation if the 3 s budget allows.
- Start sparse plus a small score term; keep a frozen teacher and past-self pool from week one.
- Download the leaders' replays early: a baseline, a teacher and a sparring partner.
- Visualise your model's inputs.

The next posts in this wave take the thread on: [*Orbit Wars*](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions), [*Pokémon TCG AI Battle*](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions), [*Kaggriculture*](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions), [*Maze Crawler*](/blog/machine-learning/learn-from-kaggle/kaggle-maze-crawler-solutions) and [*Imitation learning from replays*](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays).

## References

**Competition:** [overview](https://www.kaggle.com/competitions/lux-ai-season-3/overview), [leaderboard](https://www.kaggle.com/competitions/lux-ai-season-3/leaderboard), [organiser conclusion](https://www.kaggle.com/competitions/lux-ai-season-3/discussion/569919), [engine](https://github.com/Lux-AI-Challenge/Lux-Design-S3), [spec](https://github.com/Lux-AI-Challenge/Lux-Design-S3/blob/main/docs/specs.md), [Kaggle env config](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/lux_ai_s3/lux_ai_s3.json), [NeurIPS page](https://neurips.cc/virtual/2024/competition/84798), [Relicbound notebook](https://www.kaggle.com/code/egrehbbt/relicbound-bot-for-lux-ai-s3-competition).

**Writeups by rank (16):**

1. Flat Neurons: [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/flat-neurons-1st-place-approach-by-flat-neurons), [code](https://github.com/tonykozlovsky/lux-ai3-pub)
2. Frog Parade: [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/frog-parade-frog-parade-s-solution), [code](https://github.com/IsaiahPressman/kaggle-lux-2024)
3. aDg4b: [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/adg4b-imitation-learning-3rd-place-solution), [code](https://github.com/w9PcJLyb/lux3-bot)
4. YumeNeko: [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/yumeneko-4th-place-solution-imitation-learning-app), [code](https://github.com/KASSII/Kaggle_LuxAI-s3)
5. OneUpKiwi: [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/oneupkiwi-kiwis-xlstm-agent-5th-place-solution), [code](https://github.com/Elias-Buerger/kaggle-lux-s3)
6. EcoBangBang: [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/ecobangbang-ecobangbang-s-approach-yet-another-rl-), [code](https://github.com/flynnwang/eco_bang_bang)
7. Vadasz: [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/vadasz-vadasz-agent-7th-solution), [code](https://github.com/zoli1984/LuxAIS3)
8. Gregor Lied: [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/gregor-lied-8th-place-solution-imitation-learning), [code](https://github.com/gregorlied/lux-s3/tree/main)
9. team-k: [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/team-k-9th-place-solution), [code](https://github.com/kuto5046/kaggle-luxai-s3)
10. Boey: [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/boey-10th-place-solution-boey-end-to-end-jax-rl)
11. 3Comets (14th): [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/3comets-multi-agent-rl-silver-solution-by-3comets-)
12. tr (21st): [post](https://www.kaggle.com/competitions/lux-ai-season-3/discussion/568196), [code](https://github.com/toma78/luxais3)
13. Hajime.T & Kazuhiro.O (25th): [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/hajime-t-kazuhiro-o-a-solution-that-i-hope-will-ea)
14. Pizzaboi and teammate (around 65th): [post](https://www.kaggle.com/competitions/lux-ai-season-3/discussion/567567), [code](https://github.com/ArtemVeshkin/luxai-s3)
15. Monkey (81st): [post](https://www.kaggle.com/competitions/lux-ai-season-3/discussion/568409), [code](https://github.com/alex27594/Lux-Design-S3_bot)
16. Akerun-run (92nd): [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/akerun-run-bronze-medal-border-solution-finally-in)

**Reused earlier work:** [Season 1 6th place UNet](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293776), [Season 1 4th place per-agent heads](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296938), [IsaiahP's Season 1 code](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021), [PureJaxRL](https://github.com/luchris429/purejaxrl).

**Papers:** [IMPALA](https://arxiv.org/abs/1802.01561), [AlphaStar (UPGO, PFSP)](https://www.nature.com/articles/s41586-019-1724-z), [PPO](https://arxiv.org/abs/1707.06347), [GAE](https://arxiv.org/abs/1506.02438), [ConvLSTM](https://arxiv.org/abs/1506.04214), [Squeeze-and-Excitation](https://arxiv.org/abs/1709.01507), [U-Net](https://arxiv.org/abs/1505.04597), [xLSTM](https://arxiv.org/abs/2405.04517), [JointPPO](https://arxiv.org/abs/2404.11831), [ConvNeXt](https://arxiv.org/abs/2201.03545), [DiT](https://arxiv.org/abs/2212.09748), [MAPPO](https://arxiv.org/abs/2103.01955), [Focal Tversky loss](https://arxiv.org/abs/1810.07842).

**Posts linked above.** [Lux AI Season 1 on Kaggle](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions) · [Lux AI Season 2 on Kaggle](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions) · [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work) · [Multi-Agent RL](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) · [Actor-Critic, A2C, and A3C](/blog/machine-learning/reinforcement-learning/actor-critic-a2c-a3c) · [Exploration vs. Exploitation](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension) · [Reward Hacking and Goodhart's Law](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law) · [Proximal Policy Optimization](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) · [The Credit Assignment Problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) · [Offline RL](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets)

**Posts linked above.** [Orbit Wars](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions) · [PTCG](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions) · [Kaggriculture](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions) · [Maze Crawler](/blog/machine-learning/learn-from-kaggle/kaggle-maze-crawler-solutions) · [Imitation](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays)
