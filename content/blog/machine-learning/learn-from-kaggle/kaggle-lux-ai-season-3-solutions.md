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
readTime: 48
---

> **TL;DR.** Lux AI Season 3 (December 2024 to March 2025, 701 teams, $50,000) is a 1v1 game of 16 ships on a fogged 24x24 map, played as five 100-step matches on one map whose hidden rules are re-rolled every game. Flat Neurons won at 2831.4, about 400 points clear, with large-scale IMPALA self-play, a network with memory and an enemy-prediction head, and schedules that kept entropy on target. Frog Parade (2nd) rewrote the engine in Rust under tests and trained PPO on two home GPUs. Five of the top ten were imitation learners copying those two. All 16 published writeups are covered. **The one lesson:** when a game hides its state, first write code that recovers everything recoverable, then give the network memory for the rest.

![Approach strip with RL self-play lit](/imgs/blogs/kaggle-lux-ai-season-3-solutions-1.webp)

The strip moves back to **RL self-play**. [Season 1](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions) went to one network commanding every unit; [Season 2](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions) went to a hand-written bot. Season 3 handed the title back to deep RL. Season 2's winner ry_andy_ finished 17th here and its 3rd, SiestaGuru, 12th ([final leaderboard](https://www.kaggle.com/competitions/lux-ai-season-3/leaderboard)). Ladder mechanics are in [how Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work).

## 1. The game in 60 seconds

In [Lux AI Season 3](https://www.kaggle.com/competitions/lux-ai-season-3/overview), part of the [NeurIPS 2024 competition track](https://neurips.cc/virtual/2024/competition/84798), two fleets start in opposite corners of a 24x24 map. Around each **relic node** is a 5x5 window, and a few hidden tiles in it score one point per step for each tile a ship stands on. You can see a relic; you never see which tiles score. The [official spec](https://github.com/Lux-AI-Challenge/Lux-Design-S3/blob/main/docs/specs.md) says they "can only be discovered by trial and error."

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

**Trunk.** 128 channels on the 24x24 grid, 24 residual blocks, a **ConvLSTM** ([Shi et al.](https://arxiv.org/abs/1506.04214)), then 4 transformer blocks across all 576 tiles. The ConvLSTM's hidden state is itself a 24x24x128 map carried across steps, so "an enemy went into that nebula four steps ago" persists without hand-coding.

**Enemy-prediction head.** A conv head predicts, for the next tick, where enemies are, which tiles are adjacent to them, and what they can see. It is trained **supervised** (weighted BCE) on whatever of the future gets observed, and its output feeds the action heads and the next step's input. The network is taught to carry a belief about the fog.

**Per-ship heads.** Each of the 16 ships gets a 15x15 window of the trunk centred on itself, plus its own features. A movement head outputs 6 logits (stay, four moves, sap); a sap-target head outputs one logit per window tile.

![A ship's 15x15 sap window with the brightest target in fog, where an enemy is predicted](/imgs/blogs/kaggle-lux-ai-season-3-solutions-7.webp)

Why 15x15? Sap range is 3 to 7, and 2x7+1 covers the largest. The sap head trains **without the target mask** (the published code still blocks off-map, out-of-range and unaffordable targets; only the "must hit a known occupied tile" filter is [switched off](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/cpp/main.cpp#L162-L172)), only on steps where the ship chose to sap. Per-ship windows also solve stacking for free: two ships on one tile have different energies and can act differently.

### Training: IMPALA, plus four stabilisers

The learner is [IMPALA](https://arxiv.org/abs/1802.01561) with V-trace, UPGO (from [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z)), TD losses and entropy. Actors play games on slightly stale weights and V-trace corrects for it (background: [actor-critic methods](/blog/machine-learning/reinforcement-learning/actor-critic-a2c-a3c)). When pure self-play plateaued, they added four things.

**Teacher KL.** A frozen best-so-far model; a KL term keeps the student's policy near it and a second loss aligns value heads, preventing "forgetting of previously learned skills."

**A frozen opponent pool.** Some games against older checkpoints, against "overfitting to a single self-play style." The writeup gives no fractions; the code does (below).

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

### What the published code says

Flat Neurons released an [MIT-licensed repository](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/README.md) (copyright 2025 Tony Kozlovsky). Its README is the writeup, but the configs in the two final snapshots differ from it in ways that change how to read the win. The repo does not say which snapshot was submitted, so read these as "the code the team published", not as a certified submission.

| Item | Writeup | Published final config |
| --- | --- | --- |
| Dynamic reward scaling | one of the stabilisers | [off](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/conf/base.yaml#L27) (`enable_multiplier_scaling: False`) |
| Entropy targets, move / sap | 0.9 / 3.9, restart 0.45 / 2.0 | [0.2 / 0.6 to 0 at 300M steps](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/conf/x8.yaml#L62-L65); [0.15 / 0.4 to 0 at 200M](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/08_03_tune_against_mask_cont/conf/x8.yaml#L62-L65) |
| Opponent pool | older checkpoints | [one checkpoint](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/conf/x8.yaml#L104), playing greedily |
| Test-time views | x and y flips | [one transpose, two views](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/agent.py#L477-L484) |
| Input features | about 1,000 one-hot, 100 continuous | [875 one-hot, 74 continuous, 3 previous predictions](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/lux_ai/nns/in_blocks.py#L135-L167) |

The sizes behind the diagram: 128 channels, 24 residual blocks with 5x5 kernels and no normalisation, a 3x3 ConvLSTM, 4 transformer blocks with 4 heads and MLP width 256, and an enemy head that is a [single 3x3 convolution](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/lux_ai/nns/models.py#L440) with 3 output channels. The budget in the config: 300M steps (the continuation adds 200M), unroll 16, 20 sequences per learner batch, 4 actor and 4 learner devices, 100 actor processes of 20 environments each (2,000 games at once), Adam at 2.5e-5 decaying linearly to 0 (1e-5 in the continuation), discount 0.999, lambda 0.9, bfloat16 and `torch.compile`. The GPU model is not stated.

Batches come in three kinds in [fixed proportions](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/conf/x8.yaml#L104-L122): 33% against the frozen opponent, 33% frozen-teacher games, 34% pure self-play.

![One frozen-teacher game split by side: the student's side feeds RL losses, the teacher's side feeds KL and value matching, plus the 33/33/34 batch mix](/imgs/blogs/kaggle-lux-ai-season-3-solutions-22.webp)

The teacher term is narrower than "a KL term on the student" suggests. It applies only to the frozen-teacher batches, where the student plays side 0 and the teacher side 1. RL losses use side 0; KL and value matching use side 1, on the teacher's own observations and actions. The weights are small (KL 0.02, value 0.01 in the [final config](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/conf/x8.yaml#L81-L83); 0.01 and 0 in the continuation). Here is the slicing, from [losses_func_frozen_teacher.py](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/lux_ai/torchbeast/core/losses_func_frozen_teacher.py#L28-L49):

```python
            if not flags.frozen_teacher_both_sides:
                actions_taken_mask = actions_taken_mask[:, :, :, 1, ...].unsqueeze(3)

            learner_policy_logits = learner_outputs["policy_logits_GPU_CPU"][act_space]

            if not flags.frozen_teacher_both_sides:
                learner_policy_logits = learner_policy_logits[:, :, :, 1, ...].unsqueeze(3)

            teacher_policy_logits = teacher_output["policy_logits_GPU_CPU"][act_space]

            if not flags.frozen_teacher_both_sides:
                teacher_policy_logits = teacher_policy_logits[:, :, :, 1, ...].unsqueeze(3)

            # Only take entropy and KL loss for tiles where at least one action was taken

            any_actions_taken = actions_taken_mask.any(dim=-1)
            teacher_kl_loss_func = compute_teacher_kl_loss_GPT if flags.use_GPT_losses else compute_teacher_kl_loss
            teacher_kl_loss = teacher_kl_loss_func(
                learner_policy_logits,
                teacher_policy_logits,
                any_actions_taken
            )
```

Line by line: axis 3 is the player, so `1` picks the teacher's seat. The mask keeps units that acted there; the student's logits are taken from that same seat (what would you do in the teacher's place), then the teacher's. `any_actions_taken` drops units that took no action of this kind, for example no sap, before the per-unit KL is computed. One game therefore teaches two things: beat the teacher from one side, imitate it from the other.

The entropy controller is not a gradient step but a multiplicative nudge, from [stats.py](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/lux_ai/torchbeast/core/stats.py#L276-L288):

```python
                            delta_steps_worker = 0 if steps < warmup_end_step else (steps - prev_steps_worker)
                            prev_steps_worker = steps
                            multiplier_change_worker = disk_params['entropy_mult_change_speed_per_step'] * delta_steps_worker

                            if current_entropy > disk_params['target_entropy_worker']:
                                disk_params['entropy_multiplier_worker'] *= (1 - multiplier_change_worker)
                                if disk_params['entropy_multiplier_worker'] <= 1e-5:
                                    disk_params['entropy_multiplier_worker'] = 0.
                            else:
                                disk_params['entropy_multiplier_worker'] *= (1 + multiplier_change_worker)
                                if disk_params['entropy_multiplier_worker'] < 1e-5:
                                    disk_params['entropy_multiplier_worker'] = 1e-5
                            shared_entropy_multiplier_worker.value = disk_params['entropy_multiplier_worker']
```

Lines 1 to 3: nothing moves during warm-up, and afterwards the step size is proportional to the environment steps elapsed. Lines 5 to 8: too random, so shrink the bonus, and snap it to zero once negligible. Lines 9 to 12: too deterministic, so grow it, never below 1e-5 so it can recover. The last line publishes the value to the learners. My toy above has the same shape with an exponential update.

![Starting entropy targets in the writeup versus the published final configs, against the uniform maximum of each head](/imgs/blogs/kaggle-lux-ai-season-3-solutions-23.webp)

The final targets are far below the writeup's numbers, which presumably belong to earlier iterations. The reward, too, is concrete in [reward_spaces.py](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/lux_ai/lux_gym/reward_spaces.py#L50-L86): per step `0.0005 * s * (my_points - opp_points)`, where `s` normalises by the true number of point tiles (information only the trainer has), plus ±1 per match, all multiplied by 10 for the learner. The continuation sets the point coefficient to [zero](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/08_03_tune_against_mask_cont/lux_ai/lux_gym/reward_spaces.py#L345-L357) and keeps only match wins. The repo also holds a distillation config that the writeup does not mention, with [teacher losses only on both sides](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/conf/x2_teacher.yaml#L75-L80); its name suggests it moved skill into a larger network, which is my reading.

**Assessment.** The code points to a late phase that looks like fine-tuning: low entropy, no reward scaling, one fixed greedy opponent whose checkpoint name suggests a sap-masked model, then match wins only. That is a sharpening schedule, not the exploration recipe, and both are worth copying in that order. It does not tell us how much any piece is worth, because no ablation or log is published.

### Reward, scale and test time

They tried ten shaped rewards (relic points, damage, deaths, discovery, vision) and kept almost none (the writeup's totals; the code form is above): **±1 per match** plus **±2.5 over the whole game for points**. Their check: win all five matches with all points and the return is 5 x 1 + 2.5 = +7.5. The small point term prevents "do nothing" stagnation once a game looks decided (see [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law) for why shaped terms get gamed).

The final model took about 1.5B steps over 3 to 4 days, over 20B across all experiments, with bfloat16 and `torch.compile` (about 1.5x). On Kaggle it is mirrored to start at (0, 0), averages test-time views (x and y flips in the writeup, a single transpose in the published [agent.py](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/agent.py#L477-L484)), and acts **greedily**.

### Hiding from the imitators

The most original part is not learning. Other agents were cloning the leaders' replays, and Flat Neurons already had a model holding 3rd. So the submission carried **two models**: the proven one in 85% of games, the candidate in 15%, with a log line saying which played.

![20 game tiles, 17 weak and 3 strong, with the win-rate arithmetic](/imgs/blogs/kaggle-lux-ai-season-3-solutions-9.webp)

Top agents played "roughly 1,000 matches per day," so about 150 strong games a day, enough to pin a 50% win rate to about ±8 points at 95% (1.96 x √(0.25/150) ≈ 0.08; our arithmetic). An imitator gets a blend of two policies with different inputs. When two large models no longer fit, they injected **noise into the logits** at a fixed probability instead, playing strong only in some rounds. The final 405-point gap suggests the real strength stayed hidden until the end.

The [published agent](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/agent.py#L34-L40) has `weak_model_probability = 0.8` (not 0.85), `use_weak_model = False` and `strong_all_rounds = True`, which fits a final submission that stopped hiding. The "weak" player in that file is the same network with logits divided by [about 2.94 and then sampled](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/agent.py#L506-L508), and the alternative branch plays strong only in the third match of five.

### Why it beat Frog Parade

The two RL teams share a lot: self-play, a teacher-KL term, a sparse reward, a hand-written tracker, a mirrored start. Four differences are visible in the two writeups, and none of them was ablated against the other, so what follows is a reading of the evidence, not a measured split.

**Experience.** Flat Neurons' final model saw about 1.5B environment steps, trained in 200M-step iterations; Frog Parade's about 300M. That is 5 times more experience for the final policy, and over 20B steps across all of Flat Neurons' experiments. Frog Parade say their model "had mostly plateaued by around step 200,000,000," which reads as a capacity or recipe ceiling rather than a data ceiling: they also say they "probably should have scaled this up further."

**Memory and belief.** Frog Parade feed a fixed 10-frame window; Flat Neurons carry a ConvLSTM state of unbounded length and train a head to predict unseen enemies. In a fogged game where an enemy can vanish into a nebula for many steps, a 10-frame window forgets it and the ConvLSTM need not.

**Freedom to sap blind.** Frog Parade masked blind saps to a narrow set of tiles around known point tiles; Flat Neurons' sap head was trained without that filter, so it could learn to fire into fog where its own enemy head put a ship. Frog Parade's own diagnosis names this as where they lost (figure 10).

**Hidden strength.** Because 85% of Flat Neurons' ladder games used the older model, its rating understated the submission and its replays understated the policy that imitators could copy. The writeup implies, without stating it, that the final submissions played the strong model; the 405-point gap (2831.4 against 2425.8) is then the first clean reading of it.

### What they tried and did not keep

- **Ten shaped rewards**, listed in the writeup (relic points, opponent points, discovery, damage dealt and received, death, sensor range, seeing an opponent). All were replaced by ±1 per match plus ±2.5 for points. No numbers are given for any of them.
- **Behaviour cloning from Frog Parade's replays.** They built the machinery to mix BC batches into RL batches "since Frog Parade was dominating," then left it out because they "were already seeing significant improvements without it."
- **Two large models in one submission.** When the models grew, two no longer fitted, so the 85/15 split became logit noise at a fixed probability plus the strong model in some rounds of each match.

What neither the writeup nor the repo reports: per-stabiliser ablations, GPU type, wall-clock per run and the size of the leaderboard win from each change. The batch mix, actor count and learning rate come from the code only. The measured statements are the 1.5x from `torch.compile`, the step counts, and that augmentation was disabled past 30 seconds of overage.

**Assessment.** The bulk of the win is scale applied to a recipe that stays stable at scale: teacher KL, frozen opponents and the two dynamic schedules are what let 1.5B steps turn into skill instead of collapse or forgetting. Each stabiliser is cheap and transfers to any long self-play run; dynamic entropy in particular replaces the most fiddly hyperparameter of policy-gradient training with a schedule you can read. The network is heavy for a 24x24 board, and its value is hard to separate from the compute behind it. The enemy-prediction head is the most transferable architectural idea: an auxiliary supervised target on the future is free in any partially observed game. The 85/15 hiding scheme is pure competition craft with no use outside a public ladder with imitators, but on that ladder it was worth more than any single learning trick, because it protected the gap the learning had built. The weak point is reproducibility: without the team's budget, Frog Parade's one-desktop recipe is the one to copy first.

## 5. Runners-up and the best contrasting approach

### 2nd: Frog Parade, a Rust engine and exact inference

Frog Parade is IsaiahP (of Season 1 winners Toad Brigade) and Garrett M. Short on time and wary of writing bug-free features in JAX, they **rewrote the engine and all feature engineering in Rust**, test-first, keeping the model in Python ([repo](https://github.com/IsaiahPressman/kaggle-lux-2024): about 10,800 lines of Rust, 6,500 of Python). Integration tests checked parity with the official engine over many seeds, flagged every missed change in the mid-competition rules update, and "found... a few bugs in the competition rules engine itself."

The model: a [squeeze-excitation](https://arxiv.org/abs/1709.01507) ResNet, 8 blocks at width 256, about 10M parameters, with 10 frames of history. The value head sees both teams and outputs win probabilities, a deliberate "cheat" that stabilises training and is never used at test time. Each ship picks among 10 actions (no-op, 4 moves, 5 sap ranges); a shared 24x24 map picks the sap target. Training was [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) with masking, entropy and teacher KL, [GAE](https://arxiv.org/abs/1506.02438) with gamma 0.9999 to 1.0, and a sparse ±1 reward. A per-unit value factorisation never worked: the [credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) in miniature.

One desktop (Ryzen 9950X, RTX 3090, RTX 2070 Super): 110,000 simulator steps per second, so the GPU was the bottleneck; the 10M model trained at 430 steps per second for about 300M steps, about 8 days. Check: 300M / 430 ≈ 698k seconds ≈ 8.1 days. At test time they **sampled** actions, because "a mixed strategy helps the agent with blind sapping and dodging opposing blind saps," averaging over three symmetries.

Their diagnosis of the loss is the best line of the season:

![Frog Parade's sap mask near known point tiles versus Flat Neurons' blind sap into fog](/imgs/blogs/kaggle-lux-ai-season-3-solutions-10.webp)

They allowed blind saps only "on or next to a known point tile," and "this may have been a mistake, as team Flat Neurons made excellent use of such blind saps on tiles that would otherwise seem irrelevant." Next time: ban only what is "certain to be useless." A mask is a prior you cannot unlearn. They also left 62 MB of submission budget unused and said they should have scaled. The final month went into a vision transformer with rotary embeddings instead; it learned quickly when imitating a teacher and reached "a comparable performance with many fewer parameters", but they could not stabilise it at a larger size in time.

The [MIT-licensed repo](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/6f91e4eddddcbd0473b6948d23a384fda6b55768/write-up.md) shows the mask is narrower than that sentence. In [action_space.rs](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/6f91e4eddddcbd0473b6948d23a384fda6b55768/src/feature_engineering/action_space.rs#L153-L206), the 3x3 block around each visible enemy is always legal; a known point tile is legal only if it might hold an unseen target; and any other tile is legal only if at least two such point tiles sit in its 3x3 neighbourhood. A second "enemy frontier" mode was [added on 9 March](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/6f91e4eddddcbd0473b6948d23a384fda6b55768/src/env_config/sap_masking.rs#L7-L10); which mode the final submission used is not recorded.

![Frog Parade's sap mask as coded: enemy neighbourhoods, fogged point tiles, and tiles touching at least two of them](/imgs/blogs/kaggle-lux-ai-season-3-solutions-24.webp)

The exact inference of the energy field is equally concrete. The code precomputes 300 candidate fields (one node function, one node position per mirrored pair) and [filters them by observed tiles](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/6f91e4eddddcbd0473b6948d23a384fda6b55768/src/feature_engineering/memory/energy_field.rs#L99-L123) (MIT):

```rust
        let mut candidate_cached_field = None;
        for (_, cached_field) in
            CACHED_ENERGY_FIELDS.iter().filter(|(_, cached_field)| {
                Zip::from(&self.energy_field).and(cached_field).all(
                    |known, &cached| known.is_none_or(|known| cached == known),
                )
            })
        {
            if candidate_cached_field.is_some() {
                return Ok(());
            }
            candidate_cached_field = Some(cached_field);
        }
```

The filter keeps every cached field that agrees with each tile seen so far. A second survivor returns early and writes nothing, because the answer is still ambiguous. Exactly one survivor (handled just below) fills in the whole 24x24 field; zero survivors means the nodes moved, so the memory resets, which doubles as evidence about drift speed.

The committed YAML is a [default, not the final run](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/6f91e4eddddcbd0473b6948d23a384fda6b55768/python/rl/config/ppo_default.yaml#L1-L45) (width 64, 4 blocks, against the writeup's 256 and 8), so treat its values as indicative: learning rate 1e-4 decaying to a quarter, 64 environments of 32 steps, GAE lambda 0.85, clip 0.2, entropy 1e-4, teacher KL fading from 1.0 to 5e-4 over 10,000 updates. Loss coefficients are [divided by their sum](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/6f91e4eddddcbd0473b6948d23a384fda6b55768/python/rl/train_ppo.py#L208-L220), so fading the teacher also re-weights everything else. At test time the agent [drops symmetry views one by one](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/6f91e4eddddcbd0473b6948d23a384fda6b55768/python/rux_ai_s3/rl_agent/agent.py#L97-L128) as overage time runs low. No weights, logs or ablations are committed.

**Assessment.** Frog Parade's real contribution is engineering discipline, and it transfers better than anything else in the season. A 110,000 steps per second simulator with parity tests turned a home desktop into a credible RL lab, and exact inference meant the network never had to learn what arithmetic could prove. Their limits were model-side: a 10-frame window instead of recurrent memory, a mask that encoded their own beliefs about where saps are useful, and a model that plateaued around 200M steps with budget unused. Against the winner, the comparison is engineering against scale; given Frog Parade's hardware, the 405-point gap is smaller than the compute gap would suggest.

### 3rd: aDg4b, imitation that beat a month of rules

aDg4b (egrehbbt) also wrote [Relicbound](https://www.kaggle.com/code/egrehbbt/relicbound-bot-for-lux-ai-s3-competition), the public rules bot half the field built on. By mid-January he had "hit my limits" with rules; after days of preparing replays and "just a couple of hours of training," an imitation bot beat his best rules agent. That is the season in one sentence. (Background: [offline RL](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets).)

Two [U-Nets](https://arxiv.org/abs/1505.04597): a Unit-UNet reading 28 feature maps plus 17 globals that outputs one 6-way action distribution **per tile**, and a unit-wise SAP-UNet for the target. Data selection differs from our bank's summary, so this follows the writeup: from lost games he kept only the won matches, from won games all matches, never matches after the game was decided. The hard part was preprocessing. A replay holds the full state, but the copied agent saw a fogged slice, so he re-ran his own tracker on what **that agent** saw and trained on the result; otherwise the clone learns to rely on information it will never have. Games were mirrored to start at (0, 0), with a weighted loss for the resulting move skew. The final model trained on Frog Parade and fine-tuned on Flat Neurons.

A per-tile policy raises a question every map-level imitator faced: what do stacked ships do?

![One tile with four ships and one distribution, split three ways by 3rd, 4th and 9th place](/imgs/blogs/kaggle-lux-ai-season-3-solutions-11.webp)

aDg4b sorts the tile's ships by energy and gives the predicted action to the top half; the writeup does not say what the rest do, but the code shows they get no action and stay. His argument for why this is enough: top teams rarely bunch their units, so the training data has few stacks to imitate. Two smaller choices are worth copying: he dropped 95% of steps where every unit chose Center (the [released converter](https://github.com/w9PcJLyb/lux3-bot/blob/afcb40eb88781cedd9cc96e2f4e8a79eea509e66/imitation_learning/dataset/convert_episodes.py#L125-L129) drops about 90%), to stop the commonest label swamping the loss, and he stopped using matches after a game was decided, where play no longer reflects normal behaviour.

The [Apache-2.0 repo](https://github.com/w9PcJLyb/lux3-bot/blob/afcb40eb88781cedd9cc96e2f4e8a79eea509e66/README.md) has the stack rule in a dozen lines, [tasks.py](https://github.com/w9PcJLyb/lux3-bot/blob/afcb40eb88781cedd9cc96e2f4e8a79eea509e66/agent/tasks.py#L39-L50):

```python
    node_to_ships = defaultdict(list)
    for ship in sorted(state.fleet, key=lambda s: -s.energy):
        node_to_ships[ship.node].append(ship)

    sap_ships = []
    for node, ships in node_to_ships.items():
        if len(ships) > 1:
            ships = ships[: len(ships) // 2]

        for ship in ships:
            if set_action(state, ship, policy) == ActionType.sap:
                sap_ships.append(ship)
```

Ships are grouped by tile with the most charged first; a stack of n keeps n // 2 of them (three ships, one acts); each survivor takes the greedy argmax, and sappers are queued for the second network. That network has the last word only up to a point: a sap fires if its sigmoid exceeds 0.5 *and* the tile passes a hand-written [sap mask](https://github.com/w9PcJLyb/lux3-bot/blob/afcb40eb88781cedd9cc96e2f4e8a79eea509e66/agent/tasks.py#L93-L135), otherwise the ship takes its next-best action.

The configs: two U-Nets of widths 64 to 256 (about 5.3M parameters each, my count from the layer definitions), AdamW at 1e-3, batch 128, [50 epochs of 1,000 sampled episodes](https://github.com/w9PcJLyb/lux3-bot/blob/afcb40eb88781cedd9cc96e2f4e8a79eea509e66/imitation_learning/train.py#L295-L431). The "weighted loss for move skew" is [Center 0.3, Right and Down 0.5, the rest 1](https://github.com/w9PcJLyb/lux3-bot/blob/afcb40eb88781cedd9cc96e2f4e8a79eea509e66/imitation_learning/train.py#L418-L419). Episode counts, GPU, training time and the fine-tune step are not in the repo; [tagged releases with weights](https://github.com/w9PcJLyb/lux3-bot/blob/afcb40eb88781cedd9cc96e2f4e8a79eea509e66/README.md) exist, and no ablations.

**Assessment.** This is the cheapest strong agent of the season: no simulator, no self-play, a couple of hours of training on replays someone else paid to generate. The gain is carried almost entirely by data curation (whose replays, which matches, which point of view), not by the UNet. The cost is a ceiling: a clone of Frog Parade fine-tuned on Flat Neurons cannot be expected to exceed its teachers, and aDg4b finished below both. It transfers wherever expert logs exist, which in industry is most places; the point-of-view re-derivation is the step people forget.

## 6. The rest of the top ten

### 4th: YumeNeko, imitation with a model switch

YumeNeko, in a first simulation competition, cloned Frog Parade only, with a UNet from [Season 1's 6th place](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293776): 15 map channels in, 12 global features broadcast into the bottleneck, a 6x24x24 action map out. Because ships can stack, each tile is treated as 6-way **multi-label** (BCE with a mask on unit tiles), not 6-way softmax. A second model picks the sap target as a 576-way classification, trained only on steps where a ship sapped.

![Imitation training data per team: large Frog Parade bases, short fine-tunes on one best teacher](/imgs/blogs/kaggle-lux-ai-season-3-solutions-12.webp)

Data: 19,787 Frog Parade episodes from mid-February to the final weekend, filtered to wins, and to opponents above a rating threshold because of a temporary matchmaking bug, then a fine-tune on 1,046 episodes of Frog Parade's best final submission. Inference averages 8 views (4 rotations, flip on and off; for sap targets the [published code](https://github.com/KASSII/Kaggle_LuxAI-s3/blob/891fab8dfb7e4e8ba7fe820bd894e57dd514c52e/src/agent.py#L615-L626) ends up with five weighted views, apparently a bug), keeps only the actions inside a cumulative probability of 0.7 (0.6 for sap targets) so a rare bad pick cannot be sampled, and decodes stacks sequentially: after a ship picks Up at 0.50 with four ships on the tile, Up loses 1/4 (to 0.25) and renormalises to 0.25 / 0.75 = 0.33 for the next ship.

The signature idea is a **model switch** on a hidden parameter.

![Timeline of one game: model A until a landed sap reveals the dropoff factor, model B after](/imgs/blogs/kaggle-lux-ai-season-3-solutions-21.webp)

The sap dropoff factor (0.25, 0.5 or 1) decides how much a sap hurts ships next to the target, which changes where to sap and how close to stand to enemies. It is unknown until one of your saps lands next to an enemy and you can divide its energy loss by the sap cost. A network trained with the factor as an input sees garbage before then. So every model was trained twice, without and with the feature, and the agent switches once the estimate exists. YumeNeko calls the factor "a crucial factor for performance improvement" but gives no number.

The [MIT-licensed repo](https://github.com/KASSII/Kaggle_LuxAI-s3/blob/891fab8dfb7e4e8ba7fe820bd894e57dd514c52e/README.md) shows the switch itself, [agent.py](https://github.com/KASSII/Kaggle_LuxAI-s3/blob/891fab8dfb7e4e8ba7fe820bd894e57dd514c52e/src/agent.py#L445-L449):

```python
        if not self.confirmed_sap_dropoff and self.sap_dropoff > 0:
            # print(f"(step:{step}) sap_dropoff: {self.sap_dropoff}")
            self.confirmed_sap_dropoff = True
            self.model = torch.jit.load(self.sap_dropoff_action_model_path, map_location=self.device)
            self.sap_model = torch.jit.load(self.sap_dropoff_model_path, map_location=self.device)
```

The first line fires once, the first time an estimate exists; the last two replace both the action and the sap network, and the factor becomes a 12th global input. The estimate is an [exact integer match](https://github.com/KASSII/Kaggle_LuxAI-s3/blob/891fab8dfb7e4e8ba7fe820bd894e57dd514c52e/src/agent.py#L399-L443) of an adjacent enemy's energy loss against the sap cost times 1.0, 0.5 or 0.25, skipping enemies next to one of your ships. Four networks ship, about 4.9M parameters each by my count. The base action model ran [30 epochs at batch 512 and 1e-3](https://github.com/KASSII/Kaggle_LuxAI-s3/blob/891fab8dfb7e4e8ba7fe820bd894e57dd514c52e/src/IL/action_model/config/config.yaml#L17-L118), the fine-tune 15 epochs at 5e-4. The "rating threshold" turns out to be public-leaderboard [rank 50 or better](https://github.com/KASSII/Kaggle_LuxAI-s3/blob/891fab8dfb7e4e8ba7fe820bd894e57dd514c52e/src/data_prepare/add_ignore.py#L33-L41), applied to only the first two of seven source submissions. Stacks are decoded lowest energy first, and although training used per-action BCE, [inference applies a softmax](https://github.com/KASSII/Kaggle_LuxAI-s3/blob/891fab8dfb7e4e8ba7fe820bd894e57dd514c52e/src/agent.py#L505-L545).

**Assessment.** The switch is the cleanest answer anyone gave to "this input is sometimes missing": two specialists beat one network guessing a placeholder, and it costs only double training. It transfers to any feature that arrives mid-episode. The inference tricks (probability cutoff, sequential stack decoding) are small, cheap and probably carry more of the rating than the architecture; the cutoff in particular protects an imitator from the tails of a distribution it learned from noisy labels. The ceiling is the teacher: 4th is the best a pure Frog Parade clone did.

### 5th: OneUpKiwi, xLSTM and JointPPO, all in JAX

OneUpKiwi built a fully jitted loop on [PureJaxRL](https://github.com/luchris429/purejaxrl), learning JAX on the way. A [ConvNeXt](https://arxiv.org/abs/2201.03545) encodes the 24x24x11 map, and features at each unit's tile join that unit's token; a transformer of four layers mixes one map token, one recurrent token, 32 unit tokens (16 ours, 16 theirs) and one global token; an [xLSTM](https://arxiv.org/abs/2405.04517) (one mLSTM and one sLSTM layer, re-implemented in pure JAX) carries memory across steps. The critic is a separate network that sees more (opponent positions, relic fragments, nebula speed); only the 2M-parameter actor ships.

The distinctive piece is the decoder. Following [JointPPO](https://arxiv.org/abs/2404.11831), the actor is a transformer decoder that predicts ship actions **one after another**, feeding each chosen action back in, so ship 2 knows what ship 1 will do.

![Two ships one step from one point tile: simultaneous heads collide 36% of the time, sequential decoding sends ship 2 elsewhere](/imgs/blogs/kaggle-lux-ai-season-3-solutions-20.webp)

The same 75/25 split between latest and past weights shows up at 10th place. The winner's writeup gives no mix (the figure reflects that; the code's 33/33/34 is in section 4):

![Opponent mixes: 75/25 latest versus past checkpoints for 5th and 10th, unpublished for 1st](/imgs/blogs/kaggle-lux-ai-season-3-solutions-13.webp)

Training: a 500K-parameter model, predicting all units at once, ran a curriculum of 700K steps each on a 16x16 map with shaped reward, the full map shaped, then the full map sparse, and stopped improving. A larger model was distilled from it for 100M steps (cross-entropy to the small model's logits instead of the PPO loss), then trained about 800M more on shaped reward, because sparse reward made it improve more slowly here. Self-play: 768 of 1,024 environments against the latest weights and the rest against the last 128 checkpoints, all vmapped on one GPU; gamma 0.997, GAE lambda 0.9, clip 0.05, BPTT horizon 16, bfloat16. It was still improving at the deadline. Loudest advice: **visualise** the model's inputs; most bugs surfaced that way.

Elias Bürger also wrote a [master's thesis](https://epub.jku.at/download/pdf/12796831.pdf) on this agent (JKU Linz, September 2025), and it holds the only architecture ablation I found from any top-ten team. With about 650k-parameter actors on a 16x16 map and dense reward, a plain LSTM core beat an mLSTM core [62.5% to 37.5% over 512 matches](https://epub.jku.at/download/pdf/12796831.pdf#page=59). Without the hand-made features the gap [shrinks to 52.5 / 47.5](https://epub.jku.at/download/pdf/12796831.pdf#page=62), and the model with crude observations loses 94.1% to the full one. Asked what xLSTM added, the author writes that ["our findings suggest that it does not"](https://epub.jku.at/download/pdf/12796831.pdf#page=63). The test model was small and mLSTM-only, not the shipped 2M-parameter mLSTM plus sLSTM, so it does not prove the final core was useless.

![OneUpKiwi's thesis results: LSTM beats mLSTM head to head, and overall win rate climbs across curriculum stages](/imgs/blogs/kaggle-lux-ai-season-3-solutions-25.webp)

The same thesis measures the [curriculum](https://epub.jku.at/download/pdf/12796831.pdf#page=51): overall win rate in a tournament between stages was 1.5% after teacher phase 1, 44.4% after phase 2, 55.1% after phase 3, and 99.0% for the final distilled student. Hardware was [one A100 in MIG mode](https://github.com/Elias-Buerger/kaggle-lux-s3/blob/382c8c4943d1e2b08eca8f99409350b139722e19/README.md) (20 GB of VRAM) and 64 cores, the sap head was masked to 3x3 areas around visible units and estimated relic positions, and the [final stage](https://github.com/Elias-Buerger/kaggle-lux-s3/blob/382c8c4943d1e2b08eca8f99409350b139722e19/config/train_step_2.json#L7-L19) is configured for 1.07B steps, stopped while still improving. Two inconsistencies: the thesis says 25% of games were against the latest weights where the [config](https://github.com/Elias-Buerger/kaggle-lux-s3/blob/382c8c4943d1e2b08eca8f99409350b139722e19/config/train_step_2.json#L12) says 768 of 1,024 environments (75%), and its "700k steps" per teacher stage does not match stage configs that count to 134M, 268M and 402M in total, a likely difference of units.

The repo has no licence, so this is pseudocode for its [decoder](https://github.com/Elias-Buerger/kaggle-lux-s3/blob/382c8c4943d1e2b08eca8f99409350b139722e19/model.py#L491-L527):

```console
rollout:   kv = [start]; for i in 0..15: a_i = sample(decoder(unit_i, kv)); kv += embed(a_i)
training:  kv = [start] + embed(a_0 .. a_14); one parallel pass under a causal mask
```

At play, each ship's action is appended to the context the next ship reads; in training the logged actions are known, so all 16 are scored in one pass (teacher forcing).

**Assessment.** Sequential decoding is the right idea for a game where ships compete for the same few point tiles, and it is the only top-ten solution that models the joint action instead of patching it at inference (compare team-k's flow below). Neither the writeup nor the thesis ablates it, so how much of 5th place it carries is unknown. The curriculum plus distillation is a practical way to grow a model without restarting RL, and the shaped-beats-sparse result is the one real counter-example to the season's sparse-reward consensus. The cost is complexity: a custom xLSTM in JAX was slow and memory-hungry by the author's account. It is the most research-like entry in the top ten, and the only one whose own measurements argue against one of its headline parts: take the sequential decoder and the curriculum, and start with a plain LSTM.

### 6th: EcoBangBang, RL that worked at the last minute

![EcoBangBang's rating over time: RL failed, rules carried, RL climbed after two fixes](/imgs/blogs/kaggle-lux-ai-season-3-solutions-15.webp)

RL failed for 50+ days with shaped rewards and a move-only agent, never above 700 rating. A rules bot (score every unit-cell pair over exploration, fuel, relic visits and saps, then maximise the sum) reached about 1,500 and fixed feature bugs along the way. Back on RL, it finally worked 16 days out thanks to a **zero-sum value baseline** from [IsaiahP's Season 1 code](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021): the baseline's outputs for the two players are made zero-sum, as in the linked Season 1 model code. "It's just not enough... to make the reward function zero-sum." It stalled near 1,400 until, ten days out, they dropped the **UPGO** loss, about an order of magnitude larger than the other loss terms on their dashboard, and climbed past 1,900.

The model: a 16-layer ResNet (13,338,906 parameters, a 50 MB weights file) over all feature maps. Each ship reads the trunk's feature vector at its own tile, concatenated with its own energy, so two ships on one tile can act differently. The action space is 230 per ship (5 moves plus 225 sap targets in a 15x15 square), trained with V-trace and teacher KL; the teacher was first the warm-up model, later the latest snapshot of itself. Reward moved from match win-loss in warm-up to game win-loss. A 26-layer version "slowed down the training quite a bit with no improvement." The tracker solved point tiles two ways (Bayes with prior 0.25, and linear equations restricted to recent steps), found the energy field by matching against all node positions, and estimated nebula drift and energy reduction; the dropoff and void-factor estimates were "more noisy, not sure whether they helped."

The repo (no licence, so described, not quoted) fills in the recipe. The [final config](https://github.com/flynnwang/eco_bang_bang/blob/f3d4f45d64f79558fd423b3afd319061ca7383a5/agents/rl_0306_final_243M/ecobangbang/config.yaml#L18-L59) is 16 blocks of width 128 with 5x5 kernels, Adam at 5e-5, discount 0.999, lambda 0.9, unroll 16, batch 4, 20 actors of 4 environments, teacher KL cost 1e-3, UPGO disabled, and an entropy cost of 5e-5, a tenth of the [earlier stage's](https://github.com/flynnwang/eco_bang_bang/blob/f3d4f45d64f79558fd423b3afd319061ca7383a5/conf/luxs3_teacher_stage1.yaml#L89) 5e-4. The final reward is [the game result only](https://github.com/flynnwang/eco_bang_bang/blob/f3d4f45d64f79558fd423b3afd319061ca7383a5/ebb/env/luxenv.py#L1078-L1097). The zero-sum baseline is [a softmax over the two players' value logits](https://github.com/flynnwang/eco_bang_bang/blob/f3d4f45d64f79558fd423b3afd319061ca7383a5/ebb/model.py#L445-L483) rescaled to [-1, 1], so the two values always sum to zero. Unlike the winner, the final agent [samples](https://github.com/flynnwang/eco_bang_bang/blob/f3d4f45d64f79558fd423b3afd319061ca7383a5/agents/rl_0306_final_243M/ecobangbang/agent.py#L27) at test time. An experiment with a [bonus for sap kills](https://github.com/flynnwang/eco_bang_bang/blob/f3d4f45d64f79558fd423b3afd319061ca7383a5/ebb/env/luxenv.py#L1029-L1076) was abandoned, and no result logs are stored.

**Assessment.** The two fixes are the transferable content, and both are about scale of signals, not ideas. A zero-sum baseline removes a whole family of value errors in two-player games at no cost; a loss term ten times bigger than the rest silently becomes the objective. Flat Neurons kept UPGO and won, so the lesson is not "UPGO is bad" but "log every loss term's magnitude and rebalance". Reaching 6th from a 700-rated start in 16 days shows how much of RL failure is plumbing. The design is close to Season 1's winner; with more time the same recipe would likely have gone higher.

### 7th: Vadasz, imitation in C#

Vadasz parsed replays in C#, trained a UNet in PyTorch, exported it to ONNX and ran it inside a C# agent with some post-processing. All features are 24x24 channels, with energy values divided by 100 so ship energy and tile energy share a scale, and six scalars (sensor range, dropoff, void factor, turn, sap cost, move cost) broadcast as extra channels. The features are inference made visible.

![Vadasz's bookkeeping on one relic window: candidate group, not-score tiles, confirmed tile, predicted enemies from score gain](/imgs/blogs/kaggle-lux-ai-season-3-solutions-17.webp)

When the team gained more points than the known score tiles explain, every tile under a ship becomes a **candidate group**; when it gained exactly the expected amount, the unexplained occupied tiles become **not-score**; a group with all but one member ruled out confirms the last one. For the enemy: if their score rises by K while unseen, mark K enemies on the known score tiles nearest their base (the PredictedEnemyPosMap). Range masks dilate ships and score tiles by sap and sensor range, so the net sees where it can hit and be seen.

Training: about 20k Frog Parade samples for about 10 epochs, then about 1.4k Flat Neurons samples for about 20, Adam at 1e-3, batch 256, diagonal flips. The 24x24 input is padded to 32x32 for four poolings. The output packs both heads into 11 channels: 6 for actions, 5 counting how many ships target a tile (1 to 5 or more). Two models, one with more feature channels, were averaged. "Validation error served only as an indicator," so versions were compared head to head over 40 games each.

The [repo](https://github.com/zoli1984/LuxAIS3/blob/4bfd2707ccbb9b503537786845ab7c49ca8708af/README.md) shows the cheapest setup documented in the top ten: an i5-6500, 32 GB and an RTX 3060, about a day per model. The two networks use 128 and 192 channels; the loss is a sigmoid plus [weighted cross-entropy](https://github.com/zoli1984/LuxAIS3/blob/4bfd2707ccbb9b503537786845ab7c49ca8708af/Source/Train/train.py#L80-L110), weight 5 on every channel except stay and sap. Inference averages the two ONNX outputs and [halves a move's score](https://github.com/zoli1984/LuxAIS3/blob/4bfd2707ccbb9b503537786845ab7c49ca8708af/Source/LuxRunner/ProcessLogicNN.cs) when another ship has already claimed the destination. The sap-target search appears to [compare one channel and store another](https://github.com/zoli1984/LuxAIS3/blob/4bfd2707ccbb9b503537786845ab7c49ca8708af/Source/LuxRunner/ProcessLogicNN.cs#L97-L123) once a tile already has a shooter; its effect is unmeasured. (No licence, so no excerpt.)

**Assessment.** The candidate-group bookkeeping is the simplest correct point-tile solver in the writeups, and the enemy-from-score estimate is a neat use of the one signal the fog cannot hide; both are cheap and worth stealing. The C# and ONNX stack is a personal choice, not an advantage. The honest evaluation habit (head-to-head games over validation loss) is right, but 40 games is thin: at a 50% win rate the 95% interval is about ±15 points (1.96 x √(0.25/40) ≈ 0.155; our arithmetic), so only large differences were detectable.

### 8th: Gregor Lied, one model for ten teacher submissions

Gregor Lied used the same split as aDg4b and YumeNeko: a map-level action UNet (18x24x24 in, 6x24x24 out, cross-entropy, masked to unit tiles, 8 epochs) and a unit-level sap UNet (weighted Dice loss, masked to sap range, 4 epochs), both at learning rate 1e-3 and batch 128. The tracker used Relicbound's reward-node detection; 32 global features include drift speed one-hots, recent reward rates and the agent ID.

The data is the point: 11,681 won games from 10 Flat Neurons and Frog Parade submissions, keeping only the matches each agent won, and removing decided matches (in the [code](https://github.com/gregorlied/lux-s3/blob/61c361ec0a4d2c91a1cee93661999784dc1a816b/data/process_episodes.py#L96-L124), only in games against Boey and aDg4b), because Boey's and aDg4b's agents "stopped playing once a game reached a decided state" and such play would distort the labels.

![Three teachers acting differently in the same state; averaged policy versus the one conditioned on Frog Parade's best ID](/imgs/blogs/kaggle-lux-ai-season-3-solutions-18.webp)

Different teachers act differently in the same state, and a model trained on all of them averages incompatible policies. So the model is **conditioned on agent ID** at the bottleneck and the prediction head, with a separate head per ID (the code groups the ten submissions into [five IDs](https://github.com/gregorlied/lux-s3/blob/61c361ec0a4d2c91a1cee93661999784dc1a816b/data/process_episodes.py#L170-L200): four Flat Neurons, two more Flat Neurons, then three single or paired groups) (from [Season 1's 4th place](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296938)), and told at inference to imitate Frog Parade's best. Player-1 games are mirrored along the main diagonal so the model always plays from player 0's side. In the last week a [Diffusion Transformer](https://arxiv.org/abs/2212.09748)-style head, with ID conditioning in every block, was ensembled in. The two final submissions differ only in the sap ensemble and finished 2035.6 and 2030.3, a 5.3-point difference that is within ladder noise.

The [Apache-2.0 repo](https://github.com/gregorlied/lux-s3/blob/61c361ec0a4d2c91a1cee93661999784dc1a816b/model/model.py#L260-L320) gives the sizes (64-d ID embedding, one 1x1 convolution head per ID; DiT variant of 4 layers, width 64, 4 heads), ships [both final submissions](https://github.com/gregorlied/lux-s3/releases/tag/v73a) as release assets, averages two models for both policy and sap, and adds post-processing the writeup leaves out, [agent.py](https://github.com/gregorlied/lux-s3/blob/61c361ec0a4d2c91a1cee93661999784dc1a816b/agent/agent.py#L437-L449):

```python
            # Don't perform bad action
            if unit_policy[action] < 0.15:
                break

            # Can't move OOB
            if not ((0 <= x + dx < SPACE_SIZE) and (0 <= y + dy < SPACE_SIZE)):
                continue

            # Avoid stacking
            if (x + dx, y + dy) in other_positions:
                continue
```

Candidate actions are tried from most to least probable: below 0.15 the loop gives up, off-board moves and moves onto a friendly ship are skipped. It is one more stack decoder, greedy with a probability floor.

**Assessment.** Agent-ID conditioning is the likely reason many teacher submissions helped here when mixing teachers did not help YumeNeko or team-k: it turns conflicting labels into a multi-task problem and lets the data from weaker teachers train the shared trunk without polluting the head you deploy. That transfers to any logged data from many operators, though no ablation is published. The cost is small (one-hot input, extra heads). The DiT head added an ensemble member; with no reported delta, its value is unknown. The ceiling is still the best teacher, and 8th is below the pure clone of it at 4th, so the extra data did not buy strength beyond the source.

### 9th: team-k, min-cost flow over a cloned policy

Team-k (five members) cloned Frog Parade in two stages: 7,935 winning episodes of one submission, then 1,550 episodes, wins and losses, of a newer one. Mixing several submissions "did not significantly improve performance." Inputs: 14 map channels and 16 scalars over a 4-step stack, normalised to [-1, 1] on shared scales, mirrored to start at (0, 0). Their tracker is the most probabilistic in the top ten: Bayesian point probabilities (prior 0.5 near relics) with an ENTROPY channel saying how sure it is, exhaustive search for the energy nodes, and enemy counts tracked by propagating every possible move of previously seen enemies.

The UNet outputs a 6x24x24 policy (Dice loss) and a 1x24x24 sap map trained with a [Focal Tversky loss](https://arxiv.org/abs/1810.07842) at weight 0.1, masked to reachable tiles because targets are sparse. The distinctive step comes after the network.

![Three stacked ships, one shared policy: independent sampling stacks them again, min cost flow spreads them](/imgs/blogs/kaggle-lux-ai-season-3-solutions-19.webp)

Ships on one tile share one policy and tend to pick the same action. Team-k assign actions by **minimum cost flow** in two passes: first sap units, where a sap target costs 1 - sap_map x p(sap) and the next-best move is offered as an alternative so a weak sap map does not force a pointless sap; then move units, with cost 1 - p(action) plus a penalty for moving into a cell already taken. In the figure's illustrative numbers, sending all three ships Up costs 2.50 and the flow finds Up, Right, Stay at 2.10. The writeup gives no penalty value; the [code](https://github.com/kuto5046/kaggle-luxai-s3/blob/35ad73ece8ec70060d4440216acfe322777820bc/exp/best/agent.py#L38) sets it to 2.0, larger than any gap in 1 - p, so a free cell always beats a crowded one (the figure's numbers are illustrative). A change shipped only if it won significantly (they report win rate and p-value) over about 100 local games against the current best.

The [repo](https://github.com/kuto5046/kaggle-luxai-s3/blob/35ad73ece8ec70060d4440216acfe322777820bc/README.md) (no licence) and the team's Japanese [slides](https://speakerdeck.com/kuto5046/kaggle-lux-ai-season3-9th-place-solution) add detail. The U-Net has widths 64-128-256-256 with scalars joined at the bottleneck; training ran [30 epochs at batch 1024](https://github.com/kuto5046/kaggle-luxai-s3/blob/35ad73ece8ec70060d4440216acfe322777820bc/exp/best/train.py#L27-L60). The Focal Tversky settings are [alpha 0.3, beta 0.7, gamma 1](https://github.com/kuto5046/kaggle-luxai-s3/blob/35ad73ece8ec70060d4440216acfe322777820bc/exp/best/lux/models.py#L238-L240), and gamma 1 switches the focal part off. The published agent [samples](https://github.com/kuto5046/kaggle-luxai-s3/blob/35ad73ece8ec70060d4440216acfe322777820bc/exp/best/agent.py#L493) from the policy, and its test-time augmentation flag [defaults to off](https://github.com/kuto5046/kaggle-luxai-s3/blob/35ad73ece8ec70060d4440216acfe322777820bc/exp/best/agent.py#L40), which may not match the submission. The flow solver is C++ with a Python fallback. The team also tried [RL on top of the clone](https://github.com/kuto5046/kaggle-luxai-s3/blob/35ad73ece8ec70060d4440216acfe322777820bc/exp/rl_best/rl.py#L90-L135) (IMPALA in RLlib, about a day of training) and, by the author's note, it was not good.

**Assessment.** Min cost flow is the most principled stack decoder in the top ten: it optimises all ships at once instead of greedily, and runs in milliseconds at 16 units. Compare the alternatives: aDg4b's top-half rule is cruder, YumeNeko's sequential renormalisation is greedy, and OneUpKiwi solved it inside the model. Without an ablation, its rating value is unknown; it matters most when stacks are common, which top agents avoid. The statistical promotion gate is the most rigorous evaluation in the writeups and transfers directly to any A/B decision (see [ladder and local evaluation](/blog/machine-learning/learn-from-kaggle/game-agents-ladder-strategy-and-local-evaluation)).

### 10th: Boey, end-to-end JAX and prioritised fictitious self-play

Boey's first Kaggle competition. The pipeline extends [PureJaxRL](https://github.com/luchris429/purejaxrl) so that everything, observation preprocessing included, is jitted, reaching 80,000 steps per second on one RTX 4090 (Ryzen 7950X; 2 to 4 rented 4090s for about 10 days of tuning). PPO with backpropagation through time; a 1.8M-parameter network over per-unit features (last 5 energies, turns since seen, last known position), persistent spatial maps that drift with the nebula, and binary-encoded scalars. The sap head picks one of 225 targets, masked to tiles around visible enemies and known point tiles. Rewards are zero-sum: +0.002 per point and +1 per match, then +1 per match only for the last 10% of training, which "still led to significant performance gains." Boey has no public code, slides or paper that I could find, so the writeup is the only source.

Opponents: 75% self-play, 25% frozen past versions chosen by **prioritised fictitious self-play** from AlphaStar, playing more against those that still beat the current agent (background: [self-play, leagues and opponent pools](/blog/machine-learning/learn-from-kaggle/game-agents-self-play-leagues-and-opponent-pools)).

![Rating against environment steps: the 10th-place agent saw far more steps than the winner](/imgs/blogs/kaggle-lux-ai-season-3-solutions-14.webp)

Boey's two submissions are a clean experiment: a shared network trained about 58B steps in 8 days (1771.5), a version with a **centralised critic** (a separate 1.4M network seeing global state, about 3.2M total) at half the speed trained about 23B in 7 days (1884.5), 113 points higher. Check: 80k x 8 days ≈ 55B, 40k x 7 days ≈ 24B. The critic gave "approximately 2x better sample efficiency" at half the throughput, so its wall-time gain was neutral by Boey's own metric, yet the final rating favoured it. Their verdict: a "higher-capacity model (10M+ parameters) rather than maximizing training throughput would have yielded better results." The 10th-place agent saw 15 to 40 times more steps than the winner's final model (23B and 58B against 1.5B). A few crucial bugs, hidden in hard-to-read jitted code and found only two-thirds of the way in, had been "seriously hindering" the agent; "extensive unit tests from the start" is the stated regret.

**Assessment.** Boey is the season's controlled experiment on throughput. Raw speed bought tens of billions of steps and 10th place; capacity and a privileged critic bought more per step. PFSP is cheap to add and sensible, but with no ablation its share is unknown. The transferable lesson is the trade-off itself: measure rating per wall-clock hour, not steps per second, and test the pipeline before optimising it, which is exactly what Frog Parade did and Boey says he did not.

### The technique matrix

![Technique matrix of the top ten teams against twelve techniques with counts per row](/imgs/blogs/kaggle-lux-ai-season-3-solutions-16.webp)

Hand-written hidden-state inference is 10 of 10, and a separate sap-target head 9 of 10. Everything else splits by camp: the RL teams own stability (teacher distillation, frozen opponents, privileged critics, recurrence), the imitation teams own data (winner filtering, fine-tunes on one best teacher, ensembles). Ten of ten top-ten teams have writeups, so every cell has a source.

Reading the matrix as an assessment, three tiers emerge. **Table stakes:** hidden-state inference, a separate sap-target head and mirroring to one start corner. Every team had them, so they explain nobody's rank, but missing any one put a bot outside the top ten (Akerun-run's imitation failed on broken tracking alone). **Rank-deciding:** the RL stabilisers (teacher KL, frozen opponents, zero-sum or privileged critics) separate RL teams that climbed from those that stalled, as EcoBangBang's and Boey's histories show; for imitators, the equivalent is teacher choice and match filtering. **Second-order:** ensembles, test-time augmentation, stack decoders and recurrence. Each team that reports them says they helped, none reports a number, and their share of rank is likely tens of rating points against the hundreds that separate the camps.

## 7. Every other writeup

**RL.** 3Comets ([14th](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/3comets-multi-agent-rl-silver-solution-by-3comets-)) plateaued with per-unit RNN meta-RL, then jumped from 150th-plus to 11th to 15th in a day with hand-computed fragments, a 47x47 egocentric view and [MAPPO](https://arxiv.org/abs/2103.01955). Their point-difference reward meant agents never learned to sacrifice points for an ambush.

**Rules on Relicbound.** Hajime.T & Kazuhiro.O ([25th](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/hajime-t-kazuhiro-o-a-solution-that-i-hope-will-ea)) added an all-hands relic hunt, an end-of-match energy "avalanche," drift-aware routing and score-based blind saps. Akerun-run ([92nd](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/akerun-run-bronze-medal-border-solution-finally-in)) rallied units to discoveries and added sap within Manhattan distance 8; imitation failed when broken state tracking sent units "in only one direction." Pizzaboi and teammate ([around 65th](https://www.kaggle.com/competitions/lux-ai-season-3/discussion/567567)) added nebula estimation, shared-damage saps and defensive barriers.

**Rules from scratch.** tr ([21st](https://www.kaggle.com/competitions/lux-ai-season-3/discussion/568196)) scored every (unit, task) pair with one heuristic designed to be learnable later. Monkey ([81st](https://www.kaggle.com/competitions/lux-ai-season-3/discussion/568409), "77th" when posted) combined Bayesian exploration, safety-aware pathfinding, coordinated saps and roles.

The best published rules bot (tr, 1339.4) finished about 545 points below the 10th-place learner.

## 8. What did not work

**Strict action masks.** Frog Parade allowed blind saps only in a narrow band around enemies and known point tiles. That encodes a belief (enemies are only worth hitting where points are) that was false against Flat Neurons, whose unmasked sap head learned to fire into fog where its enemy-prediction head expected ships. 3Comets found the opposite failure: without energy masks, training wasted samples on moves the ship could not pay for. *Assessment:* both are right; mask only what is certainly meaningless (off-map, unaffordable, into an asteroid) and let the policy learn the rest. A mask is a prior the network can never unlearn, so the cost of a wrong one is permanent.

**UPGO at full weight.** UPGO updates only from returns better than the value estimate. EcoBangBang's UPGO term was about ten times the other losses and dominated the gradient; removing it took the agent from about 1,400 to past 1,900 in ten days. Flat Neurons kept UPGO and won. *Assessment:* the failure was loss scale, not the method. Log each loss term's magnitude from day one; the fix is a weight, not a deletion.

**Long memory in imitation.** YumeNeko's LSTM and Conv3D variants "deteriorated significantly," while stacking just the previous frame helped. RL teams with memory (Flat Neurons' ConvLSTM, OneUpKiwi's xLSTM) did well, although OneUpKiwi's own [ablation](https://epub.jku.at/download/pdf/12796831.pdf#page=59) had a plain LSTM ahead of mLSTM. *Assessment:* an imitator only needs to reproduce what the teacher did, and the teacher's state is mostly in the tracker's features; long memory adds variance with few labels. In RL, memory pays because the agent must discover what to remember.

**Imitation, then RL.** YumeNeko spent 2 to 3 weeks fine-tuning the clone with RL; it either collapsed the policy or never improved on it, and they concluded they could not train for enough steps. *Assessment:* fine-tuning a clone with RL is standard (AlphaStar did it) but needs a teacher-KL anchor and the throughput of a real RL pipeline. Without both, the cheap path stays cheap only if you stop at imitation.

**Naive teacher mixing.** YumeNeko and team-k both found that adding other teams or submissions did not help. Gregor Lied made ten teacher submissions work by conditioning on agent ID. *Assessment:* mixed demonstrations are conflicting labels; either pick the best single teacher (4th place) or tell the model whose action it is (8th).

**Shaped and point-difference rewards.** Flat Neurons dropped ten shaped terms for ±1 per match plus ±2.5 for points; Boey's switch to sparse for the last 10% of training "still led to significant performance gains"; 3Comets' point-difference reward paid for leading in lost matches, so agents never sacrificed points for an ambush. OneUpKiwi is the counter-example: their larger model improved faster on shaped reward. *Assessment:* start with sparse plus a small, bounded score term, as Flat Neurons did; shaped terms are a curriculum, useful early and harmful when they outlive their purpose.

**Throughput over capacity.** Boey's 58B-step model rated 113 points below its 23B-step, larger, centralised-critic version. But EcoBangBang's 26-layer net gained nothing over 16 layers, so bigger is not automatic either. *Assessment:* the budget to optimise is rating per wall-clock hour. Past a few billion steps on this board, the binding constraint was model capacity and critic quality, not experience.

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

Ranks, ratings and team names come from the final Kaggle leaderboard; technical claims come from each team's writeup, code, thesis or slides, linked where used.

**Competition**

- [Overview](https://www.kaggle.com/competitions/lux-ai-season-3/overview)
- [Final leaderboard](https://www.kaggle.com/competitions/lux-ai-season-3/leaderboard)
- [Organiser conclusion post](https://www.kaggle.com/competitions/lux-ai-season-3/discussion/569919)
- [NeurIPS 2024 competition page](https://neurips.cc/virtual/2024/competition/84798)
- [Organisers' pre-competition proposal](https://openreview.net/forum?id=7t8kWYbOcj)
- [Official game engine](https://github.com/Lux-AI-Challenge/Lux-Design-S3)
- [Game specification](https://github.com/Lux-AI-Challenge/Lux-Design-S3/blob/main/docs/specs.md)
- [Kaggle environment config](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/lux_ai_s3/lux_ai_s3.json)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Flat Neurons | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/flat-neurons-1st-place-approach-by-flat-neurons) | [code](https://github.com/tonykozlovsky/lux-ai3-pub) |  |
| 2nd | Frog Parade | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/frog-parade-frog-parade-s-solution) | [code](https://github.com/IsaiahPressman/kaggle-lux-2024) |  |
| 3rd | aDg4b | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/adg4b-imitation-learning-3rd-place-solution) | [code](https://github.com/w9PcJLyb/lux3-bot) |  |
| 4th | YumeNeko | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/yumeneko-4th-place-solution-imitation-learning-app) | [code](https://github.com/KASSII/Kaggle_LuxAI-s3) |  |
| 5th | OneUpKiwi | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/oneupkiwi-kiwis-xlstm-agent-5th-place-solution) | [code](https://github.com/Elias-Buerger/kaggle-lux-s3) | [thesis](https://epub.jku.at/download/pdf/12796831.pdf) |
| 6th | EcoBangBang | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/ecobangbang-ecobangbang-s-approach-yet-another-rl-) | [code](https://github.com/flynnwang/eco_bang_bang) |  |
| 7th | Vadasz | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/vadasz-vadasz-agent-7th-solution) | [code](https://github.com/zoli1984/LuxAIS3) |  |
| 8th | Gregor Lied | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/gregor-lied-8th-place-solution-imitation-learning) | [code](https://github.com/gregorlied/lux-s3/tree/main) |  |
| 9th | team-k | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/team-k-9th-place-solution) | [code](https://github.com/kuto5046/kaggle-luxai-s3) | [slides](https://speakerdeck.com/kuto5046/kaggle-lux-ai-season3-9th-place-solution) |
| 10th | Boey | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/boey-10th-place-solution-boey-end-to-end-jax-rl) | none found |  |
| 14th | 3Comets | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/3comets-multi-agent-rl-silver-solution-by-3comets-) |  |  |
| 21st | tr | [discussion](https://www.kaggle.com/competitions/lux-ai-season-3/discussion/568196) |  |  |
| 25th | Hajime.T & Kazuhiro.O | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/hajime-t-kazuhiro-o-a-solution-that-i-hope-will-ea) |  |  |
| ~65th | Pizzaboi and teammate | [discussion](https://www.kaggle.com/competitions/lux-ai-season-3/discussion/567567) |  |  |
| 81st | Monkey | [discussion](https://www.kaggle.com/competitions/lux-ai-season-3/discussion/568409) |  |  |
| 92nd | Akerun-run | [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/akerun-run-bronze-medal-border-solution-finally-in) |  |  |

**Code and earlier work**

- [Flat Neurons: main.cpp lines 162-172](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/cpp/main.cpp#L162-L172)
- [Flat Neurons: README.md](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/README.md)
- [Flat Neurons: base.yaml lines 27](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/conf/base.yaml#L27)
- [Flat Neurons: x8.yaml lines 62-65](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/conf/x8.yaml#L62-L65)
- [Flat Neurons: x8.yaml, continuation lines 62-65](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/08_03_tune_against_mask_cont/conf/x8.yaml#L62-L65)
- [Flat Neurons: x8.yaml lines 104](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/conf/x8.yaml#L104)
- [Flat Neurons: agent.py lines 477-484](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/agent.py#L477-L484)
- [Flat Neurons: in_blocks.py lines 135-167](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/lux_ai/nns/in_blocks.py#L135-L167)
- [Flat Neurons: models.py lines 440](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/lux_ai/nns/models.py#L440)
- [Flat Neurons: x8.yaml lines 104-122](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/conf/x8.yaml#L104-L122)
- [Flat Neurons: x8.yaml lines 81-83](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/conf/x8.yaml#L81-L83)
- [Flat Neurons: losses_func_frozen_teacher.py lines 28-49](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/lux_ai/torchbeast/core/losses_func_frozen_teacher.py#L28-L49)
- [Flat Neurons: stats.py lines 276-288](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/lux_ai/torchbeast/core/stats.py#L276-L288)
- [Flat Neurons: reward_spaces.py lines 50-86](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/lux_ai/lux_gym/reward_spaces.py#L50-L86)
- [Flat Neurons: reward_spaces.py, continuation lines 345-357](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/08_03_tune_against_mask_cont/lux_ai/lux_gym/reward_spaces.py#L345-L357)
- [Flat Neurons: x2_teacher.yaml lines 75-80](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/conf/x2_teacher.yaml#L75-L80)
- [Flat Neurons: agent.py lines 34-40](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/agent.py#L34-L40)
- [Flat Neurons: agent.py lines 506-508](https://github.com/tonykozlovsky/lux-ai3-pub/blob/8001d70d939c78725d198a70586e8ba77efa2a24/final_versions/07_03_tune_against_mask/agent.py#L506-L508)
- [Frog Parade: write-up.md](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/6f91e4eddddcbd0473b6948d23a384fda6b55768/write-up.md)
- [Frog Parade: action_space.rs lines 153-206](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/6f91e4eddddcbd0473b6948d23a384fda6b55768/src/feature_engineering/action_space.rs#L153-L206)
- [Frog Parade: sap_masking.rs lines 7-10](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/6f91e4eddddcbd0473b6948d23a384fda6b55768/src/env_config/sap_masking.rs#L7-L10)
- [Frog Parade: energy_field.rs lines 99-123](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/6f91e4eddddcbd0473b6948d23a384fda6b55768/src/feature_engineering/memory/energy_field.rs#L99-L123)
- [Frog Parade: ppo_default.yaml lines 1-45](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/6f91e4eddddcbd0473b6948d23a384fda6b55768/python/rl/config/ppo_default.yaml#L1-L45)
- [Frog Parade: train_ppo.py lines 208-220](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/6f91e4eddddcbd0473b6948d23a384fda6b55768/python/rl/train_ppo.py#L208-L220)
- [Frog Parade: agent.py lines 97-128](https://github.com/IsaiahPressman/kaggle-lux-2024/blob/6f91e4eddddcbd0473b6948d23a384fda6b55768/python/rux_ai_s3/rl_agent/agent.py#L97-L128)
- [aDg4b: convert_episodes.py lines 125-129](https://github.com/w9PcJLyb/lux3-bot/blob/afcb40eb88781cedd9cc96e2f4e8a79eea509e66/imitation_learning/dataset/convert_episodes.py#L125-L129)
- [aDg4b: README.md](https://github.com/w9PcJLyb/lux3-bot/blob/afcb40eb88781cedd9cc96e2f4e8a79eea509e66/README.md)
- [aDg4b: tasks.py lines 39-50](https://github.com/w9PcJLyb/lux3-bot/blob/afcb40eb88781cedd9cc96e2f4e8a79eea509e66/agent/tasks.py#L39-L50)
- [aDg4b: tasks.py lines 93-135](https://github.com/w9PcJLyb/lux3-bot/blob/afcb40eb88781cedd9cc96e2f4e8a79eea509e66/agent/tasks.py#L93-L135)
- [aDg4b: train.py lines 295-431](https://github.com/w9PcJLyb/lux3-bot/blob/afcb40eb88781cedd9cc96e2f4e8a79eea509e66/imitation_learning/train.py#L295-L431)
- [aDg4b: train.py lines 418-419](https://github.com/w9PcJLyb/lux3-bot/blob/afcb40eb88781cedd9cc96e2f4e8a79eea509e66/imitation_learning/train.py#L418-L419)
- [YumeNeko: agent.py lines 615-626](https://github.com/KASSII/Kaggle_LuxAI-s3/blob/891fab8dfb7e4e8ba7fe820bd894e57dd514c52e/src/agent.py#L615-L626)
- [YumeNeko: README.md](https://github.com/KASSII/Kaggle_LuxAI-s3/blob/891fab8dfb7e4e8ba7fe820bd894e57dd514c52e/README.md)
- [YumeNeko: agent.py lines 445-449](https://github.com/KASSII/Kaggle_LuxAI-s3/blob/891fab8dfb7e4e8ba7fe820bd894e57dd514c52e/src/agent.py#L445-L449)
- [YumeNeko: agent.py lines 399-443](https://github.com/KASSII/Kaggle_LuxAI-s3/blob/891fab8dfb7e4e8ba7fe820bd894e57dd514c52e/src/agent.py#L399-L443)
- [YumeNeko: config.yaml lines 17-118](https://github.com/KASSII/Kaggle_LuxAI-s3/blob/891fab8dfb7e4e8ba7fe820bd894e57dd514c52e/src/IL/action_model/config/config.yaml#L17-L118)
- [YumeNeko: add_ignore.py lines 33-41](https://github.com/KASSII/Kaggle_LuxAI-s3/blob/891fab8dfb7e4e8ba7fe820bd894e57dd514c52e/src/data_prepare/add_ignore.py#L33-L41)
- [YumeNeko: agent.py lines 505-545](https://github.com/KASSII/Kaggle_LuxAI-s3/blob/891fab8dfb7e4e8ba7fe820bd894e57dd514c52e/src/agent.py#L505-L545)
- [OneUpKiwi thesis, page 59](https://epub.jku.at/download/pdf/12796831.pdf#page=59)
- [OneUpKiwi thesis, page 62](https://epub.jku.at/download/pdf/12796831.pdf#page=62)
- [OneUpKiwi thesis, page 63](https://epub.jku.at/download/pdf/12796831.pdf#page=63)
- [OneUpKiwi thesis, page 51](https://epub.jku.at/download/pdf/12796831.pdf#page=51)
- [OneUpKiwi: README.md](https://github.com/Elias-Buerger/kaggle-lux-s3/blob/382c8c4943d1e2b08eca8f99409350b139722e19/README.md)
- [OneUpKiwi: train_step_2.json lines 7-19](https://github.com/Elias-Buerger/kaggle-lux-s3/blob/382c8c4943d1e2b08eca8f99409350b139722e19/config/train_step_2.json#L7-L19)
- [OneUpKiwi: train_step_2.json lines 12](https://github.com/Elias-Buerger/kaggle-lux-s3/blob/382c8c4943d1e2b08eca8f99409350b139722e19/config/train_step_2.json#L12)
- [OneUpKiwi: model.py lines 491-527](https://github.com/Elias-Buerger/kaggle-lux-s3/blob/382c8c4943d1e2b08eca8f99409350b139722e19/model.py#L491-L527)
- [EcoBangBang: config.yaml lines 18-59](https://github.com/flynnwang/eco_bang_bang/blob/f3d4f45d64f79558fd423b3afd319061ca7383a5/agents/rl_0306_final_243M/ecobangbang/config.yaml#L18-L59)
- [EcoBangBang: luxs3_teacher_stage1.yaml lines 89](https://github.com/flynnwang/eco_bang_bang/blob/f3d4f45d64f79558fd423b3afd319061ca7383a5/conf/luxs3_teacher_stage1.yaml#L89)
- [EcoBangBang: luxenv.py lines 1078-1097](https://github.com/flynnwang/eco_bang_bang/blob/f3d4f45d64f79558fd423b3afd319061ca7383a5/ebb/env/luxenv.py#L1078-L1097)
- [EcoBangBang: model.py lines 445-483](https://github.com/flynnwang/eco_bang_bang/blob/f3d4f45d64f79558fd423b3afd319061ca7383a5/ebb/model.py#L445-L483)
- [EcoBangBang: agent.py lines 27](https://github.com/flynnwang/eco_bang_bang/blob/f3d4f45d64f79558fd423b3afd319061ca7383a5/agents/rl_0306_final_243M/ecobangbang/agent.py#L27)
- [EcoBangBang: luxenv.py lines 1029-1076](https://github.com/flynnwang/eco_bang_bang/blob/f3d4f45d64f79558fd423b3afd319061ca7383a5/ebb/env/luxenv.py#L1029-L1076)
- [Vadasz: README.md](https://github.com/zoli1984/LuxAIS3/blob/4bfd2707ccbb9b503537786845ab7c49ca8708af/README.md)
- [Vadasz: train.py lines 80-110](https://github.com/zoli1984/LuxAIS3/blob/4bfd2707ccbb9b503537786845ab7c49ca8708af/Source/Train/train.py#L80-L110)
- [Vadasz: ProcessLogicNN.cs](https://github.com/zoli1984/LuxAIS3/blob/4bfd2707ccbb9b503537786845ab7c49ca8708af/Source/LuxRunner/ProcessLogicNN.cs)
- [Vadasz: ProcessLogicNN.cs lines 97-123](https://github.com/zoli1984/LuxAIS3/blob/4bfd2707ccbb9b503537786845ab7c49ca8708af/Source/LuxRunner/ProcessLogicNN.cs#L97-L123)
- [Gregor Lied: process_episodes.py lines 96-124](https://github.com/gregorlied/lux-s3/blob/61c361ec0a4d2c91a1cee93661999784dc1a816b/data/process_episodes.py#L96-L124)
- [Gregor Lied: process_episodes.py lines 170-200](https://github.com/gregorlied/lux-s3/blob/61c361ec0a4d2c91a1cee93661999784dc1a816b/data/process_episodes.py#L170-L200)
- [Gregor Lied: model.py lines 260-320](https://github.com/gregorlied/lux-s3/blob/61c361ec0a4d2c91a1cee93661999784dc1a816b/model/model.py#L260-L320)
- [Gregor Lied: release v73a](https://github.com/gregorlied/lux-s3/releases/tag/v73a)
- [Gregor Lied: agent.py lines 437-449](https://github.com/gregorlied/lux-s3/blob/61c361ec0a4d2c91a1cee93661999784dc1a816b/agent/agent.py#L437-L449)
- [team-k: agent.py lines 38](https://github.com/kuto5046/kaggle-luxai-s3/blob/35ad73ece8ec70060d4440216acfe322777820bc/exp/best/agent.py#L38)
- [team-k: README.md](https://github.com/kuto5046/kaggle-luxai-s3/blob/35ad73ece8ec70060d4440216acfe322777820bc/README.md)
- [team-k: train.py lines 27-60](https://github.com/kuto5046/kaggle-luxai-s3/blob/35ad73ece8ec70060d4440216acfe322777820bc/exp/best/train.py#L27-L60)
- [team-k: models.py lines 238-240](https://github.com/kuto5046/kaggle-luxai-s3/blob/35ad73ece8ec70060d4440216acfe322777820bc/exp/best/lux/models.py#L238-L240)
- [team-k: agent.py lines 493](https://github.com/kuto5046/kaggle-luxai-s3/blob/35ad73ece8ec70060d4440216acfe322777820bc/exp/best/agent.py#L493)
- [team-k: agent.py lines 40](https://github.com/kuto5046/kaggle-luxai-s3/blob/35ad73ece8ec70060d4440216acfe322777820bc/exp/best/agent.py#L40)
- [team-k: rl.py lines 90-135](https://github.com/kuto5046/kaggle-luxai-s3/blob/35ad73ece8ec70060d4440216acfe322777820bc/exp/rl_best/rl.py#L90-L135)
- [Relicbound rules bot](https://www.kaggle.com/code/egrehbbt/relicbound-bot-for-lux-ai-s3-competition)
- [PureJaxRL](https://github.com/luchris429/purejaxrl)
- [IsaiahP's Lux AI Season 1 code](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021)
- [Lux AI Season 1, 6th place UNet](https://www.kaggle.com/competitions/lux-ai-2021/discussion/293776)
- [Lux AI Season 1, 4th place per-agent heads](https://www.kaggle.com/competitions/lux-ai-2021/discussion/296938)

**Papers**

- [IMPALA (Espeholt et al., 2018)](https://arxiv.org/abs/1802.01561)
- [Grandmaster level in StarCraft II (Vinyals et al., 2019)](https://www.nature.com/articles/s41586-019-1724-z)
- [Convolutional LSTM network (Shi et al., 2015)](https://arxiv.org/abs/1506.04214)
- [Squeeze-and-Excitation networks (Hu et al., 2017)](https://arxiv.org/abs/1709.01507)
- [Generalized advantage estimation (Schulman et al., 2015)](https://arxiv.org/abs/1506.02438)
- [U-Net (Ronneberger et al., 2015)](https://arxiv.org/abs/1505.04597)
- [xLSTM (Beck et al., 2024)](https://arxiv.org/abs/2405.04517)
- [JointPPO (Liu and Liu, 2024)](https://arxiv.org/abs/2404.11831)
- [A ConvNet for the 2020s (Liu et al., 2022)](https://arxiv.org/abs/2201.03545)
- [Scalable diffusion models with transformers (Peebles and Xie, 2022)](https://arxiv.org/abs/2212.09748)
- [The surprising effectiveness of PPO in cooperative games (Yu et al., 2021)](https://arxiv.org/abs/2103.01955)
- [Focal Tversky loss (Abraham and Khan, 2018)](https://arxiv.org/abs/1810.07842)

**Related posts on this blog**

- [Lux AI Season 1 on Kaggle](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions)
- [Lux AI Season 2 on Kaggle](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions)
- [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work)
- [Self-play, leagues and opponent pools](/blog/machine-learning/learn-from-kaggle/game-agents-self-play-leagues-and-opponent-pools)
- [Reading the ladder and local evaluation](/blog/machine-learning/learn-from-kaggle/game-agents-ladder-strategy-and-local-evaluation)
- [Imitation learning from replays](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays)
- [Orbit Wars on Kaggle](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions)
- [Pokémon TCG AI Battle on Kaggle](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions)
- [Kaggriculture on Kaggle](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions)
- [Maze Crawler on Kaggle](/blog/machine-learning/learn-from-kaggle/kaggle-maze-crawler-solutions)
- [Multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals)
- [Actor-critic, A2C and A3C](/blog/machine-learning/reinforcement-learning/actor-critic-a2c-a3c)
- [Proximal Policy Optimization](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo)
- [Exploration vs. exploitation](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension)
- [Reward hacking and Goodhart's law](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law)
- [The credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem)
- [Offline RL](/blog/machine-learning/reinforcement-learning/offline-rl-learning-from-fixed-datasets)
