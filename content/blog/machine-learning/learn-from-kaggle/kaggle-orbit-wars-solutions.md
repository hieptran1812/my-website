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
readTime: 49
---

> **TL;DR.** Orbit Wars (April 16 to June 23, 2026, ladder final about July 8; 4,729 teams; USD 5,000 to each of places 1 to 10) is a remake of the 2010 Planet Wars game: 2 or 4 players fling fleets between planets that orbit a sun, for 500 turns, with 1 second per turn on a slow CPU. Isaiah Pressman (Tufa Labs) won at 1865.1 with **one 200M-parameter transformer trained by pure self-play PPO for 15 billion steps**, no imitation, then quantised to 4 bits to fit a 100 MiB submission. The other nine prize teams all used reinforcement learning too, with models of 1M to 9M parameters where stated. I found 47 published writeups and cover all of them below, together with what the teams released elsewhere: code, slides, experiment logs and a self-play scaling-law study in which each doubling of model and training was worth about 200 Elo. **The one lesson:** once a fast, parity-tested simulator exists, the bottleneck moves from what you know about the game to how much model and compute you can push through it.

![Approach strip for Orbit Wars: the RL self-play family is lit, Rules, Search, Imitation and Hybrid are not](/imgs/blogs/kaggle-orbit-wars-solutions-1.webp)

The strip lights **RL self-play**. Three years earlier the best RL agent in [Lux AI Season 2](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions) finished 4th behind hand-written bots. Here every prize place went to a learned policy. The winner had been here before: he led the deep learning for the 2nd-place team in [Hungry Geese](/blog/machine-learning/learn-from-kaggle/kaggle-hungry-geese-solutions) and won [Lux AI Season 1](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions), both on "the single RTX 3090 I'd relied on in past simulation competitions". This time he trained on 32 B200s. That is the scale moment of the title.

Ladder mechanics: [how Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work).

## 1. The game in 60 seconds

The [official rules](https://www.kaggle.com/competitions/orbit-wars/overview/description) describe a 100x100 continuous plane with a sun of radius 10 in the middle. There are 20 to 40 planets, placed in mirror-symmetric groups of four. An owned planet grows 1 to 5 ships per turn (its **production**). Inner planets orbit the sun; outer ones stay put. At turns 50, 150, 250, 350 and 450 four **comets** sweep through; they can be captured, but their ships vanish when they leave the board.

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

Ranking was a Gaussian skill rating over each team's latest two submissions (the [leaderboard](https://www.kaggle.com/competitions/orbit-wars/leaderboard) has 4,730 rows; the competition page says 4,729 teams).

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

### Two games on one ladder

The best independent data on these agents comes from the 13th-place author, whose [repository](https://github.com/yijieyuan/kaggle-orbitwar) tracks every top submission's live games after the deadline.

![Scatter of 2-player win rate against 4-player first-place rate: Isaiah near 88 and 28 percent, TonyK and Hober Malloc near 40 and 43, Ender near 73 and 12, the others in between](/imgs/blogs/kaggle-orbit-wars-solutions-21.webp)

| Team | 2-player wins | 4-player first places |
|---|---|---|
| Isaiah | 89% / 87% | 28% / 28% |
| Hober Malloc | 41% / 39% | 42% / 43% |
| Felix M Neumann | 62% / 69% | 22% / 19% |
| Jake Will | 71% / 68% | 19% / 22% |
| TonyK | 41% / 39% | 44% / 43% |
| flg | 58% / 59% | 24% / 25% |
| Henriksen, Torp | 42% / 54% | 34% / 29% |
| Ender | 74% / 71% | 11% / 13% |
| Boey | 57% / 59% | 22% / 22% |
| Xiangyu Liu | 47% / 45% | 31% / 34% |

(One value per submission; an even result is 50% and 25%.) The table changes how to read the rest of this post. **2nd and 5th place lost most of their duels.** They climbed on 4-player games, which were about two thirds of the games for everyone below the winner. Ender is the reverse. Only the winner beat par in both modes with both submissions. Matchmaking gives each team different opponents, so this is not a round robin and small gaps mean nothing; the large ones do.

## 4. The winning solution, explained

Isaiah Pressman set himself three constraints ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin), [code](https://github.com/IsaiahPressman/kaggle-orbit-wars)). Write no code by hand: everything went through Codex. Keep the observation and action space as raw as possible. Use **pure self-play and no imitation**, betting that "given enough training, a sufficiently expressive large model would outperform a better-engineered small one". That last bet is Sutton's [Bitter Lesson](http://www.incompleteideas.net/IncIdeas/BitterLesson.html), and his conclusion is that it held: "spending time scaling training (and having the requisite compute) worked better than spending that time designing a domain-specific, smaller-scale solution."

Three public sources go well beyond the Kaggle text, and this section leans on them: a post on his lab's site, [Scaling Reinforcement Learning to the Stars](https://tufalabs.ai/research/orbit-wars/), with a scaling-law study run after the deadline; a [29-page slide deck](https://github.com/IsaiahPressman/kaggle-orbit-wars/blob/main/docs/orbit-wars-slideshow.pdf) in the repo; and two running logs of every [compression](https://github.com/IsaiahPressman/kaggle-orbit-wars/blob/main/docs/quantization-optimizations.md) and [simulator](https://github.com/IsaiahPressman/kaggle-orbit-wars/blob/main/docs/simulation-optimizations.md) experiment, including the failed ones.

### The observation: entities, not features

Every planet, comet and fleet becomes one token: position (radial and Euclidean), velocity, an encoded ship count, projected by a per-type MLP into 768 dimensions. To those he adds 17 learned or summary tokens: one summary per player slot, one global summary, four "plan" tokens, four value tokens and four **scratch tokens** with "no explicit purpose except to serve as a shared global workspace". The trunk is a 38-block transformer with 16 heads and 1,536-wide MLPs. My arithmetic: each block holds about 4 x 768 x 768 attention weights plus 2 x 768 x 1,536 MLP weights, about 4.7M, so 38 blocks give about 179M before embeddings and heads, consistent with the stated 200M.

No arrival calendar, no reachability table, no "what if nobody launches" projection: the winner let the network learn the physics. He tried planet-fleet cross-attention and discrete fleet-size bins, and dropped both as unnecessary.

![Token count compared: 300 squares when each fleet is its own token, 44 squares when fleets are folded into a small arrival forecast on each planet, about five times less compute per frame](/imgs/blogs/kaggle-orbit-wars-solutions-20.webp)

This purity had a price that he only names in the lab post. Places 2 to 10 all fold fleets into the planet they will hit, because a launched fleet can never change course. That cuts the 200 to 300 entities of a busy board to at most 44, which he estimates as "a ~5x reduction in the average required compute per frame". It is the trick he wished he had seen.

**Assessment:** raw entities did not win because they are better inputs. They won because a big enough model could absorb the cost. If you copy one thing from this section, copy the scale and *not* the fleet tokens: folding fleets loses nothing in this game, and a fivefold compute saving would have bought about one more rung of his own scaling ladder below (a rung doubles both size and steps, so it costs four times the compute).

### The action: pick a target, not an angle

His first action space asked for a raw angle: "a far cry from being competitive".

![Before and after: choosing a raw angle sends most shots into empty space or the sun, choosing a target planet by attention lets the engine solve the angle around the sun](/imgs/blogs/kaggle-orbit-wars-solutions-6.webp)

The fix was to make each owned planet choose a **target planet**. For each source, a Bernoulli logit decides whether to launch at all. A launching source scores every target with an attention dot product, `Q(source) · K(target) / sqrt(d)`. The chosen target's value vector is added back into the source stream, which feeds a truncated discretised logistic mixture with 8 components that picks the fleet size in `[3, num_ships]`. This is the core of the head, abridged from [`discrete_targets.py`](https://github.com/IsaiahPressman/kaggle-orbit-wars/blob/main/python/owl/model/actor/discrete_targets.py) (MIT licence; `...` marks cuts):

```python
source_x = self.source_norm(source_input + source_role)
target_x = self.target_norm(target_input + target_role)
q = self.q(source_x)
k = self.k(target_x)
v = self.v(target_x)
target_logits = torch.einsum("bpsd,bptd->bpst", q, k)
target_logits = target_logits / math.sqrt(self.head_dim)
...
launch_hidden = self.continue_source_proj(source_input)
continue_logits = self.continue_head(launch_hidden).squeeze(-1)
target_logits = target_logits.masked_fill(
    ~can_act,
    torch.finfo(target_logits.dtype).min,
)
```

Line by line:

- `source_role` and `target_role` are learned vectors. The same planet token is used twice, once as "me, launching" and once as "a place to hit", and the role vector tells the layers which.
- `q`, `k`, `v` are ordinary attention projections. In the `einsum`, `b` is the game, `p` the player, `s` the source and `t` the target, so **one tensor holds every player's choices**. That is why one forward pass serves all seats, "saving me 2-4x the compute".
- `v` is kept for later: after a target is sampled, its `v` is added to the source stream, so the size head knows what it is shooting at.
- `continue_logits` is the launch-or-wait choice. It is separate from the target softmax, so waiting does not have to compete with 40-odd targets for probability.
- `masked_fill` removes impossible targets. How strict `can_act` is turned out to matter, as the next paragraph shows.

The Rust engine turns `(source, target)` into an angle, "avoiding the sun and other planets when possible". One surprise: a mask blocking silly launches, such as into the sun, "made the trained model worse"; he guesses the unmasked model had to learn more physics, and restored the mask only for late fine-tuning and test time. The configs show it as one switch: `targeting_mode: anything_goes` in the [main 200M run](https://github.com/IsaiahPressman/kaggle-orbit-wars/blob/main/configs/stateless_200m.yaml), `full_mask` in the fine-tune.

**Assessment:** target selection is the one piece of domain knowledge he conceded, and all ten prize teams made the same concession, so it is close to a requirement. The mask result is a single observation with a guessed cause. I would test it, not adopt it: most of the other prize teams mask illegal or unreachable shots, and did well.

### Training: PPO, pure self-play, a gate on the champion

He chose [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) over IMPALA because scaling it "was as easy as increasing the number of requested GPUs". 2-player and 4-player games ran together, evenly weighted at first and 90% 2-player in the second half. The winner got +1 and every loser -1. A checkpoint that beat the previous best in over 70% of evaluation games replaced it, and **policy KL and value cross-entropy terms toward that best checkpoint** stabilised standard PPO with GAE and an entropy bonus. The released config fills in what the writeup leaves out:

| Setting (200M config) | Value |
|---|---|
| Optimiser | Muon at 2e-3 for matrices, AdamW at 1e-4 for the rest |
| Schedule | 500 warm-up steps, cosine decay to 1% over 300,000 |
| Rollout, epochs | 64 steps, 1 PPO epoch |
| Discount, GAE lambda | 1.0, 0.9 |
| [PPO clip](https://arxiv.org/abs/1707.06347), value weight, entropy | 0.2, 2.0, 1e-6 |
| Pull toward the champion | policy KL 0.005, value 0.005 |

The entropy weight is almost zero. Where 3rd, 8th and 9th spent much of their effort on entropy, the winner nearly switched it off and let the champion KL do the steadying.

The simulator was rewritten in Rust with "extensive parity tests against actual replays". Large runs used 2,048 parallel environments with 64-step rollouts on one 8xB200 machine; the final days ran 8,192 environments across four 8xB200 nodes. The 200M model trained at about 6.3M steps per GPU-hour, "~2400 B200-hours" in total. Recomputed: 6.3M x 2,400 = 15.1B steps, which matches the 15 billion in his summary. On cost, he answered a commenter that renting it "would have been prohibitive": take the hourly rate of a B200 and multiply by 2,400.

The simulator log is worth reading as a method. It lists 38 attempted changes; 16 are marked kept. The rules engine alone went from 84,951 to 120,511 environment steps per second. One of the largest gains was a cheap bounding-box check before exact collision tests (90,680 to 103,393). Then came the expensive part: making the engine *aim*.

| Simulator state | Env steps per second |
|---|---|
| First baseline, random raw launches (256 envs) | 84,951 |
| After bounding-box check, flat arrays, one parallel dispatch per step (256 envs) | 120,511 |
| Target actions, simple aiming (1,024 envs) | 181,143 |
| Target actions, exact blocker-aware aiming (1,024 envs) | 24,564 |
| Exact aiming after four pruning passes (1,024 envs) | 28,165 |

The rows with different environment counts are not comparable with each other, but the last three are: **exact aiming cost about 85% of the simulator's speed**, and pruning won back only a little. That is the same wall 7th hit with its planner and 10th removed with a map cache.

### Scaling laws for self-play

This is the most valuable thing the team published, and it is not in the Kaggle writeup. After the deadline he trained six models from 1.5M to 50M parameters with fixed hyperparameters. Each time the model doubled, he **also doubled the batch size and the training steps**. Then all of them played each other, 4,096 games per pairing, and the results became Elo ratings with the smallest model at zero.

![Elo against model size for six self-play runs from 1.5M to 50M parameters: straight lines on a log axis in 2-player, 4-player and combined play, with the submitted 200M model slightly below each line](/imgs/blogs/kaggle-orbit-wars-solutions-17.webp)

| Parameters / steps | 2-player | 4-player | Combined |
|---|---|---|---|
| 1.5M / 250M | 0 | 0 | 0 |
| 3M / 500M | 370 | 236 | 310 |
| 6M / 1B | 677 | 356 | 532 |
| 12M / 2B | 897 | 421 | 689 |
| 25M / 4B | 1062 | 516 | 824 |
| 50M / 8B | 1415 | 680 | 1098 |
| **Gain per doubling (his fit)** | **+260** | **+119** | **+199** |
| Submitted 200M / 15B | 1704 | 758 | 1289 |

What the numbers say:

- **It is a straight line.** The fits have R² of 0.98, 0.96 and 0.98. I refitted the table and get the same R² values. Nothing bends over by 50M.
- **What a doubling is worth.** Elo converts to win odds: +100 is a 64% win rate, +200 is 76%, +400 is 91%. So one doubling wins about 82% of 2-player games against its smaller sibling, and 66% in 4-player terms.
- **4-player gains less than half as much.** That fits everything else in this competition: pure self-play teaches a duel well and a four-way standoff badly.
- **The submitted model sits below the line.** At 200M the recipe asks for 32B steps and he had time for 15B. On the combined line it is as strong as a 100M model trained for 16B. He had more model than training.

![Which model size is best at each training budget: 6M from 0.1 to 0.7 billion steps, 12M to 2 billion, 25M to 3 billion, 50M beyond](/imgs/blogs/kaggle-orbit-wars-solutions-18.webp)

The second result explains why most teams saw no gain from bigger models. "For any given compute budget, there exists some optimal model size." By the slide deck's reading, 6M is best for roughly 0.1 to 0.7B steps, 12M for 0.8 to 2B, 25M for 2 to 3B, and 50M only after that. He compares it to the [Chinchilla result](https://arxiv.org/abs/2203.15556) for language models. And even the smallest model never fully saturated: extra steps at the lowest learning rate kept adding 100 to 190 Elo per doubling.

Read the rest of the leaderboard through this chart. Luca (13th) and Ender (8th) found that larger models did worse or learned slower: with small budgets, that is what the chart predicts. Jake Will trained 7.5M parameters for about 4B 2-player steps, saw a plateau after 2B, and wished for a larger model: the chart agrees with him too.

**Assessment:** treat this as strong evidence with three limits. Size, steps and batch move *together*, so it does not say how much comes from parameters alone. There is one run per size and no error bars. And the x-axis is steps rather than compute, which flatters large models because each of their steps costs more; he notes this himself. The practical rule survives all three: **choose the model size from your step budget**, and expect the best size to move up as the budget grows. (The comments in the repo's scaling configs name half these step targets, for example 500M for the 6M model. I use the published figures.)

### Fitting 200M parameters into 1 second and 100 MiB

Each step up in size "increased dramatically" the strength, so he kept scaling until two walls stopped him: the time limit and the 100 MiB file.

![Bars of file size for 200M weights: fp32 800 MB, fp16 400 MB, int8 200 MB, 4-bit with scales 103.1 MB, only the last under the 104.9 MB cap](/imgs/blogs/kaggle-orbit-wars-solutions-5.webp)

For the file, he used **4-bit NormalFloat (NF4) codebook quantisation**, the format introduced by [QLoRA](https://arxiv.org/abs/2305.14314), group size 128, one fp16 scale per group. The quantised model won "~40% of the time" against the full-precision one. That is a real loss, about 70 Elo, but on the ladder above one rung down costs about 200. Compressing a bigger model beats shipping a smaller one.

The compression log shows how he got there. He did not judge a format by weight error. He replayed 1,000 board positions and measured how far the compressed policy drifted from the original.

![Checkpoint size against policy drift: NF3 and a 3.5-bit mix drift a lot, NF4 much less; for an older checkpoint, fitting the scale cuts drift 2.6 times at the same size, and NF5 is lower still near the 100 MiB cap](/imgs/blogs/kaggle-orbit-wars-solutions-19.webp)

| Format | Size (MiB) | Log-prob drift | Value error | Same target |
|---|---|---|---|---|
| **Older 152M checkpoint** | | | | |
| fp4, scale from the largest weight | 90.71 | 0.0849 | 0.0906 | 92.70% |
| fp4, scale fitted by least squares | 90.73 | 0.0325 | 0.0471 | 94.32% |
| INT5, groups of 128 | 93.51 | 0.0178 | 0.0355 | 95.95% |
| NF5, groups of 128 | 93.51 | 0.0122 | 0.0218 | 96.99% |
| NF5 plus fp8 for a few output layers | 95.95 | 0.0121 | 0.0210 | 97.25% |
| **June checkpoint** | | | | |
| NF3 | 57.58 | 0.0853 | 0.3284 | not listed |
| Mixed NF3 and NF4 | 66.70 | 0.0685 | 0.2279 | not listed |
| NF4 | 75.84 | 0.0186 | 0.0769 | not listed |

Two lessons. First, **how you choose the scale matters as much as how many bits you have**: fitting it cut the drift 2.6 times for free. Second, three bits are one too few: against NF4, both policy drift and value error more than quadruple. The fancier ideas all lost to plain NF5: activation-weighted scales, exact fp16 columns, low-rank corrections and a short distillation pass added bytes or work and did not improve the policy metrics.

This is the fitting loop, abridged from [`checkpoint_quantization.py`](https://github.com/IsaiahPressman/kaggle-orbit-wars/blob/main/python/owl/checkpoint_quantization.py) (MIT; validity masks for padded groups cut):

```python
scale = max_abs
for _ in range(2):
    safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    codes = torch.bucketize(groups / safe_scale, thresholds).to(torch.long)
    quantized = values[codes]
    ...
    raw_improved = (valid_group_values * valid_quantized).sum(
        dim=1, keepdim=True
    ) / denominator
```

It starts with the largest weight in the group as the scale. It rounds every weight to its nearest codebook level. Holding those codes fixed, it computes the scale that minimises squared error: the sum of weight times level, divided by the sum of level squared (`denominator`). Then it repeats once. Here is a toy of the same idea with my own code:

```python
import numpy as np
from statistics import NormalDist

rng = np.random.default_rng(0)
w = rng.normal(0, 0.02, size=128 * 4096).astype(np.float32)

def codebook(bits):                       # quantile midpoints, scaled to [-1, 1]
    n = 2 ** bits
    q = np.array([NormalDist().inv_cdf((i + 0.5) / n) for i in range(n)])
    return q / np.abs(q).max()

def quantise(w, cb, refits, group=128):
    g = w.reshape(-1, group)
    cap = np.abs(g).max(axis=1, keepdims=True)
    scale = cap
    edges = (cb[:-1] + cb[1:]) / 2
    for _ in range(refits):               # best scale for the codes just chosen
        v = cb[np.searchsorted(edges, g / scale)]
        scale = np.minimum((g * v).sum(1, keepdims=True) / (v * v).sum(1, keepdims=True), cap)
    return (cb[np.searchsorted(edges, g / scale)] * scale).reshape(-1)

def err(cb, refits):
    return np.sqrt(np.mean((quantise(w, cb, refits) - w) ** 2)) / w.std()

print("format        max scale  2 refits  MiB at 153M  MiB at 200M")
for name, cb, bits in [("uniform 4-bit", np.linspace(-1, 1, 16), 4), ("NF3", codebook(3), 3),
                       ("NF4", codebook(4), 4), ("NF5", codebook(5), 5)]:
    mib = lambda m: m * 1e6 * (bits + 16 / 128) / 8 / 2 ** 20
    print(f"{name:13s} {err(cb, 0):9.3f} {err(cb, 2):9.3f} {mib(153):12.1f} {mib(200):12.1f}")
```

```console
format        max scale  2 refits  MiB at 153M  MiB at 200M
uniform 4-bit     0.110     0.107         75.2         98.3
NF3               0.203     0.195         57.0         74.5
NF4               0.095     0.094         75.2         98.3
NF5               0.050     0.049         93.5        122.2
```

Bell-shaped weights favour levels packed near zero, so NF4 beats a uniform grid. The size formula, 4 bits plus a 16-bit scale per 128 weights, predicts 57.0, 75.2 and 93.5 MiB for a 153M model; his log reports 57.58, 75.84 and 93.51. At 200M, NF4 comes to 98.3 MiB and NF5 to 122.2: **200M at 4 bits is exactly where the cap binds.** The refit helps little on these clean random weights. It helped his fp4 format a lot, which has a poorer fit between levels and weights. A 5M fallback model shipped in the same archive, so the real budget was even tighter; he does not publish the byte breakdown. For background, see [GPTQ and AWQ](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq).

For time, linear layers ran in int8 and visible fleets were capped (96 entities in the released agent config). That still failed on about 8% of 4-player games on slow machines, so with 1 second of overage left the agent **hands the game to a 5M-parameter model**. By the critic's estimate most games were decided by then, and the small model "was able to convert 100% of its winning positions".

**Assessment:** the compression work is ordinary engineering that decided the competition, because it turned a file limit into a 200M ceiling instead of a 50M one (50M is about where fp16 lands). It transfers directly to any deployment with a size cap. The fallback model is the cheapest good idea here: a small second policy that is only used when the clock runs out.

### What he would change

With discount γ at 1.0 (to keep the 4-player win-probability head well defined), the model "would just acquire a ship lead and then stall", wasting compute on decided games; he would add surrender or truncation next time, as 4th, 6th and 7th did. And after matchmaking flipped he wished for balanced modes plus a league "to help prevent strategic cycles and self-overfitting".

**Why it beat 2nd place.** simjeg's agent is a better design per parameter, and it is stronger in 4-player games (42 to 43% first places against 28%). The gap is in duels: 87 to 89% against 39 to 41%. The winner had 47 times the parameters and 1.5 times the steps, and his own law says 2-player strength is what scale buys fastest. simjeg drew the same conclusion after reading the writeup: "I would obviously scale the transformer".

## 5. Runners-up and the best contrasting approach

With RL in every prize place, the best contrast is the opposite RL bet: **small models with heavy hand-built features**, as everyone from 2nd to 10th did.

### 2nd: Hober Malloc, a 4.3M model that sees the future of every planet

simjeg's path is the competition in miniature ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars), [code](https://github.com/SimJeg/orbit-wars)): hand-written heuristics reached the top 50, imitation the top 10, RL fine-tuning the top 5. Then, five days before the end, he trained from scratch, "and it quickly outperformed the models initialized with IL". His final agent uses no imitation at all.

![A 20-turn grid for one planet: my ships grow until turn t+7, then an enemy fleet already in flight lands and the planet flips](/imgs/blogs/kaggle-orbit-wars-solutions-7.webp)

The core feature is a **no-launch future**: for every body he runs the simulator 19 turns ahead *assuming nobody launches again*, recording 10 features per turn (owner, ships, ships needed to capture). A 1D-CNN (290K parameters) reads each series and a 7-layer ModernBERT (3.9M, [Ettin](https://huggingface.co/blog/ettin) "XXS" configuration) mixes up to 44 bodies. Fleets never appear as tokens, only as future flips.

Per body the action is **do nothing or send everything** to a target reachable in under 20 turns, because top players "launched at most one fleet per body" and mostly all-in. The target head in the released [`model.py`](https://github.com/SimJeg/orbit-wars/blob/main/ow_runtime/model.py) (Apache 2.0) is short enough to show nearly whole:

```python
scores = jnp.matmul(q, jnp.swapaxes(k, -1, -2)) * (head_dim**-0.5)
head_weights = jax.nn.softmax(params["target_head.head_weights"], axis=0).reshape(1, num_heads, 1, 1)
logits = jnp.sum(scores * head_weights, axis=1)
valid = body_mask.astype(bool)
pair_mask = valid[:, :, None] & valid[:, None, :]
logits = jnp.where(pair_mask, logits, jnp.finfo(logits.dtype).min)
```

`scores` is source-to-target attention, as in the winner's head. The difference is lines 2 and 3: he keeps several heads and blends them with one learned weight each, so the four heads can score "easy to take" and "worth having" separately. There is no size head to feed, because the size is always everything.

The imitation phase picked these choices, and he published its table (45K test samples from about 200 episodes):

| Fine-tuned | Rotation TTA | Opponent TTA | Launch AP | Target top-1 | Target top-2 |
|---|---|---|---|---|---|
| | | | 81.73 | 79.86 | 93.84 |
| yes | | | 83.00 | 80.90 | 94.57 |
| yes | yes | | 83.77 | 82.07 | 95.00 |
| yes | yes | yes | 83.80 | 82.12 | 94.99 |

TTA is test-time augmentation: average the prediction over rotated boards and, in 4-player, over reordered opponents. Fine-tuning on stronger players gives 1.27 points of launch precision, rotation 0.77 more, opponent reordering 0.03, which is noise. Fraction actions, horizons of 30 or 50 turns and bigger or smaller networks were tried in this phase and dropped. The bigger-network result came from *imitation*, where data is fixed; he no longer trusts it for RL.

Training used [PufferLib](https://github.com/pufferai/pufferlib) on 8xH100 at about 40K steps per second: 10B steps in three 24-hour stages (3B + 3.5B + 3.5B, which sums correctly), learning rates 1e-3, 3e-4 and 1e-4, and 40% of games 4-player. Fixes for an agent that "never launched" and 4-player games where "the four agents neutralized each other": a 5x larger entropy coefficient on the launch head than on the target head, stopping rollouts after 40 turns with no actions, and a reward of +1 for winning before turn 500 but only +0.5 for winning at the limit. He is candid that he "did a poor job of ablating" these.

**Assessment:** the no-launch future does most of the work. It replaces fleets, geometry and combat arithmetic with one readable table, and nine of ten prize teams have a version of it. The binary action space is the bolder bet, and it paid: it makes exploration trivial. My guess is that it also explains the lopsided results, strong in 4-player and below par in duels, where exact small sends matter more; he lists fraction buckets as something to try next. The late switch from cloned to random start is the most useful lesson: **imitation was good for choosing the design and bad as a starting point.**

### 3rd: Felix M Neumann, semantic actions on a reachability tensor

Felix M Neumann, on his first RL project, used pure self-play PPO ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/3rd-place-ab-in-den-orbit)); no code is public. Everything reads a JAX-built **reachability tensor** of shape (B, P, P, S, 3): ship count, launch angle and arrival time for every source, target and action.

![Worked example: a 30-ship source and an 8-ship neutral target with two enemy fleets inbound; send all is 30, sortie 21, hold 14, kill at arrival 9](/imgs/blogs/kaggle-orbit-wars-solutions-8.webp)

For most of the competition the actions were fixed fractions: 25%, 50%, 75%, 100%. In the last week, after watching Jake Will's games, he switched to four **semantic actions**: send all; sortie (send as much as possible without losing the source to fleets already in flight); hold (enough to take the target and keep it for 8 rounds); kill at arrival (exactly enough to take it). Each intent resolves to an exact count, so the network never does the arithmetic, and this "increased learning speed by a lot". Per source the head is one 177-way categorical: no-op plus 44 targets times 4 intents.

Edges enter the 6.2M-parameter transformer as [Graphormer](https://arxiv.org/abs/2106.05234)-style **attention biases**, so "a planet can 'attend' more strongly to the targets it can genuinely reach"; game-phase scalars drive FiLM in every block. The launch score adds a plain source-target dot product and a small MLP over the edge itself: arrival time, ship count, capture cost. The dot product cannot express those, since neither planet knows them alone. Only reachable edges go through the MLP, which made the backward pass much faster.

He measured the tensor's quality in a way worth copying. Over 24 seeds he simulated every proposed launch, required a 100% arrival rate when no comets were in play, and then maximised the *number of routes found*. That gives a coding agent one number to push up.

Separate 2p and 4p models trained on terminal rewards (+1 to the winner, -1/3 to each 4-player loser so the sum is zero), one PPO epoch per rollout, KL-targeted learning rate. He trained 8.4B steps for 2-player and 2.7B for 4-player on two RTX 6000 Pros at 15k to 19k steps per second. **Entropy was "by far the most important knob"**: annealing it alone stopped the agent spamming tiny fleets. For [PFSP](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals), the [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z) idea of sampling past checkpoints by how hard they are to beat, he read win rates off rollouts by fixing each opponent for two PPO updates (512 steps). In the comments Billy Bradley (8th) said he had the same attribution problem and hoped it would average out; Neumann doubted that, since all the win rates would drift toward the same average.

**Assessment:** intents are the best action space in this field. Fractions ask the network to learn a division; intents let it choose a *purpose*. Both 3rd and 4th use them and both are well above par in 2-player. The evidence is one author's impression of learning speed, and he warns that with this much noise you can "only test whether something _speeds up learning_, not whether it changes the final ceiling". The cost is compile time: some of his 4-player games timed out on JAX compilation, and he would use Rust or C++ next time.

## 6. The rest of the top ten

### 4th: Jake Will, intents and a 4-player PFSP loop

Jake Will's 7.5M-parameter transformer reads 45 tokens (40 planets, 4 comets, a summary) through 8 layers ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/723325)); no code is public. Per planet it picks a target, a launch flag and one of three sizes: 100%, **"Capture/Defend"** (enough to keep the target if nobody else launches) or **"Maintain ownership"** (the most you can send and keep the source): the intents 3rd place credited. The policy also sees a table of what each intent would cost for each target *before* choosing. Computing those sizes is "deceptively tricky", because flight time depends on the size you are solving for, and he hit serious bugs in it several times. Features are invariant to quarter turns of the board.

![PFSP weighting curve: weight (25% / win rate) squared, 1 at 25%, 4 at 12.5%, 16 at 6.25%, trios beaten more than 25% of the time dropped](/imgs/blogs/kaggle-orbit-wars-solutions-9.webp)

2-player improved "pretty much monotonically" against recent checkpoints; 4-player did not, so late on he built a PFSP loop. Sample ~200 trios of past checkpoints, play ~50 games against each, keep the trios he beat less than 25% of the time, and weight them quadratically: 25% gets weight 1, 12.5% gets 4. Train ~30M steps, then repeat. In ~300M steps he saw "dramatic improvement ... with no real sign of plateauing".

His other additions, each with his own verdict:

| Addition | What it does | His verdict |
|---|---|---|
| Surrender (2-player only) | Ends a game when both value heads pass a threshold tuned for 99% correctness on 5% of games played out in full | Cut "60% to 70% of turns" |
| Launch-rate KL | Pulls each planet toward launching 10% of the time *on average* | Faster early learning; "probably not" necessary |
| Launch-success head | Predicts whether a launch flips its target | Faster early; may not change the final strength |
| Placement rewards (4-player) | +1, 0, -0.5, -1 for places 1 to 4 | Reasoned, not ablated |

He trained ~4B (2p) and ~2B (4p) steps at 15k to 20k per second on up to 8x5090. The run was CPU-bound, so a 20M model trained just as fast in a quick test. His regret: "Larger model".

**Assessment:** surrender is the best cost-to-payoff trick in the top ten. If two thirds of turns are clean-up, removing them roughly triples useful data per hour, and the held-out 5% keeps it honest. It is also precisely what the winner missed. The PFSP loop is the most convincing 4-player fix because it targets *combinations* of opponents, which matters when three rivals interact. Still, his 4-player results stayed below par (19 to 22% first places), which fits his remark that he ran it for only a few days. He is a Waymo employee and so not eligible for the prize.

### 5th: TonyK, behaviour cloning and a teacher that follows

TonyK is the one prize team whose final agent started from imitation ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-5th-place-solution), [code](https://github.com/tonykozlovsky/orbit-wars-2026-pub)). He cloned a top player's replays with masked cross-entropy, then fine-tuned with [IMPALA](https://arxiv.org/abs/1802.01561)-style asynchronous actors and V-trace off-policy correction ([actor-critic background](/blog/machine-learning/reinforcement-learning/actor-critic-a2c-a3c)), on one RTX 5090 for about a week. The model is deep and narrow: 16 planet/edge cross-attention blocks of width 128 with 4 heads, plus separate attention over arrivals.

The distinctive piece is a **delayed moving teacher**. The writeup describes a KL pull toward an older checkpoint that follows "with a fixed delay" of "hundreds of thousands of environment steps". The [released code](https://github.com/tonykozlovsky/orbit-wars-2026-pub/blob/main/python/src/torchbeast/core/batch_and_learn.py) does something slightly different, and more interesting.

![Bars of KL strength against checkpoint age inside a 500 thousand step window: the oldest checkpoint pulls with weight 0.2, newer ones proportionally less, and one is drawn at random](/imgs/blogs/kaggle-orbit-wars-solutions-23.webp)

```python
if lag_steps <= int(teacher_moving_steps):
    candidates.append(checkpoint)
...
selected = random.choice(candidates)
...
moving_teacher_kl_cost_multiplier = (
    0.0
    if tail_lag_steps == 0
    else float(selected_lag_steps) / float(tail_lag_steps)
)
```

(Abridged, MIT licence.) Every checkpoint saved within the last `teacher_moving_steps` is a candidate; the [2-player config](https://github.com/tonykozlovsky/orbit-wars-2026-pub/blob/main/python/src/configs/impala_x1_rl.py) sets that to 500,000. One is picked **at random**. The KL cost, 0.2 in that config, is then multiplied by its age divided by the age of the oldest candidate. So a fresh copy of yourself barely restrains you, and the oldest one restrains you fully. That makes sense: a KL to a nearly identical policy carries little information, and drift only shows over distance. The same config also pulls the *value* toward the teacher (cost 2.5), plays frozen opponents in half the games, and uses a learning rate of 2e-6. I cannot confirm that this exact config produced the submitted weights, since the repo keeps several variants.

On top of that sits a simple league of the live policy, frozen checkpoints and mode specialists. The writeup names a target of "hundreds of millions" of steps, against the 6 to 15 billion that places 1 to 4 trained in total. GPT-5.6 drafted the text from his code and notes; he reviewed it. There are no ablations.

**Assessment:** this is the most sample-efficient route in the top ten, and the one to copy on a single GPU. Imitation skipped the billions of steps that go into discovering basic play, and the moving teacher let RL improve on it without forgetting it. The ladder data add a twist: he had the *best* 4-player record of the ten (43 to 44% first places) and a losing 2-player one. Whatever its limits were, a cloned start did not stop it from excelling in one mode. The 11th-place team, which also cloned first, drew the same conclusion from this result: both routes can reach the top five.

### 6th: flg, relative inputs and a two-step search

flg, the best RL agent in Lux AI Season 2, used a 2.5M-parameter transformer (4 layers, width 256) with **no absolute positions or player ids** ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/6th-rl-league-search-with-a-custom-edge-atte), [code](https://github.com/LeFiz/OrbitWars_PPO)). Opponents are "clockwise neighbour" and so on. Geometry enters only through custom edge attention carrying travel times and C++-forecast launch outcomes, "a massive gain" that also removed win-rate differences between starting corners.

The repo has no licence file, so here is the mechanism in my own pseudocode rather than a copy:

```python
# e[i, j]: features of the trip i -> j (travel turns, will it capture, ...)
score[i, j] = (query[i] @ key[j] + edge_query(query[i]) @ edge_key(e[i, j])) / sqrt(d)
weight = softmax(score)                      # over targets j
out[i] = sum_j weight[i, j] * (value[j] + edge_value(e[i, j]))
```

The first term is ordinary attention. The second lets planet *i* ask about the **trip** and not only the destination. The last line matters just as much: the trip's features are also *carried back*, so after attention a planet knows not only whom to look at but how many turns away they are. Graphormer-style biases, as 3rd and 7th use, only do the scoring half.

A 51-bin Gaussian histogram value loss beat MSE for stability: the target win rate is smeared over neighbouring bins and learned as a classification. A small 2-layer model was trained for a week on a dense capture reward, then distilled into the big one by teacher KL. The configs show the staging: capture reward with discount 0.98, then game result at 0.99, then 0.999 for 2-player and 1.0 for 4-player. A hand-updated league stabilised 4-player.

![Three frames: a 9-ship capture of an 8-ship neutral, the opponent retaking it two turns later, and the search choosing another of five sampled moves that holds](/imgs/blogs/kaggle-orbit-wars-solutions-11.webp)

At inference in 2-player, he samples 5 candidate actions, plays each against the opponent's argmax, steps twice and keeps the best value. It works "mostly by avoiding short-sighted mistakes" like a capture won by one ship and lost the next turn, worth "+30-40 points". A more principled version, solving the 5x5 matrix game with CFR, gave less because one step of lookahead was too noisy. Search in 4-player looked good locally and lost on the ladder. Ending won games early (95% of ships and every planet) shaved "~30 turns of matches lasting 170 turns", and his 2p model "still improves linearly at the end".

**Assessment:** edge attention is the gain that mattered; the search is a small top-up for one mode. The contradiction with 9th, whose edge features gave nothing, is informative: flg's edges carried *outcomes* ("will this capture?") and replaced absolute positions. Boey's carried reachability and distance on top of an already rich time signal. The staged reward is a tidy answer to a shaping problem: use a dense reward to teach a throwaway model, then train the real one on wins only.

### 7th: Audun Ljone Henriksen and Eirik Torp, experiments as a discipline

This team's ~9M-parameter model (part of it training-only auxiliary heads) trained 2.2B steps for 2-player and 1.6B for 4-player in JAX on two GPUs ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/7th-place-solution-how-structured-experiments-sa)); no code is public. The method is the story: nearly 200 changes, each in its own git worktree, trained 100M steps and played against the baseline in a round-robin of ~512 games per matchup.

![Bars of win rate against baseline for seven rejected changes: continuous fraction head 50.2%, double batch 41.4%, network fixes 39.1%, reward shaping 34.6%, shorter rollouts 33.4%, live-copy opponent 20.7%, 8-model league 17.6%](/imgs/blogs/kaggle-orbit-wars-solutions-12.webp)

The rejected list is the most useful table in the competition. A bundle of "sensible-looking" network fixes won 39.1%. An 8-model league won 17.6%. [Reward shaping](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law) won 34.6%. With 512 games the standard error is about 2.2 points, so everything from 41.4% down is real and only the 50.2% is a tie. On the positive side they rank observation work first "by some margin", then model size and planner improvements.

Their test has a built-in bias, and they say so: with a fixed 100M steps, doubling the batch halves the number of updates. **A fixed-budget test favours whatever learns fast.** The league result probably suffers the same way, since each of eight models gets the full test budget but a moving set of weak opponents.

The other idea worth stealing is letting the policy decide which shots to compute. An analytic planner solves angles (99% of its shots land against a 3,600-angle brute force, and it finds 93 to 95% of all possible shots), but 48 x 48 x 6 = 13,824 solves per step was too slow.

![A source planet and 48 candidate targets, of which the policy's top 4 plus 4 random ones are sent to the solver, cutting 13,824 solver calls to 2,304](/imgs/blogs/kaggle-orbit-wars-solutions-22.webp)

So only the model's top 4 targets plus 4 random ones are candidates. They came down in steps, from 16 + 8 to 8 + 8 to 4 + 4, and "performance never dropped beyond noise". Even with no random targets it scored 45.7% over 512 games, borderline at worst. It is safe because an untrained policy's top 4 are random anyway, and by the time the logits sharpen they point at plausible targets.

Two smaller tricks helped. **Auxiliary future losses** predict ownership, garrisons and production 2, 8, 32 and 64 turns ahead. **Early reset** ends a training episode when a player loses its last *planet* rather than last ship. For weeks their 4-player entry was the 2-player model with all three opponents merged into one imaginary enemy, which "worked surprisingly well". The real 4p model first collapsed into doing nothing; an opponent pool drawn from the run's *whole* history fixed it with no other change. Their 2p model overfitted its own style: it only met copies of itself at most 1M steps old, was sharpened with low entropy, and was judged only against its relatives.

**Assessment:** the protocol transfers to any noisy training problem, and the overfitting story shows its blind spot. Every test was relative to their own family of models, so nothing could reveal a style that strangers beat. The fix is cheap: keep a few foreign opponents in the evaluation pool. The candidate pruning is the best engineering idea outside the top three, and it generalises to any policy with an expensive action check.

### 8th: Ender, one launch at a time for about USD 170

Billy Bradley's first Kaggle competition cost around USD 170 plus electricity: a 3080 at home plus 11 days of a rented 4090 ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/8th-place-how-i-made-ender), [code](https://github.com/sinking-point/ender)). The final 2-player run took 3.4 days, about USD 51. The network is a 4-layer transformer of width 192.

![Micro-steps: launch A to B at fraction 1.0, the fleet joins the board, launch C to D at 0.4, then halt; scoring all launches at once means 9,460 candidates, one origin at a time means 43](/imgs/blogs/kaggle-orbit-wars-solutions-13.webp)

Ender decides a turn in **micro-steps**: launch or halt, pick an origin and fraction, pick a target or abort, add the fleet to the board as if it already existed, repeat (up to 16 times). Scoring every launch at once would mean 44 x 43 x 5 = 9,460 candidates per step. One origin at a time means 43. Projected owners and garrisons for 24 turns let the policy abort a launch it dislikes. That fixed launching "slightly too early ... or slightly too late".

The most transferable idea in the whole competition is what he did to the entropy bonus. An entropy bonus rewards a policy for being close to *uniform*. But with many planets, "launch with 50% chance" is not neutral; it is a flood of tiny fleets. "Who says the 'default' should be all options being equally likely?" So for launch/halt and the fraction choice he replaced it with a **KL penalty toward a prior**: 90% halt, and weights 1:1:1:1:10 favouring a full send. "A huge immediate improvement."

![Launch probability against the advantage of launching: with an entropy bonus a worthless launch still happens half the time, with a KL to a 10 percent prior it happens one time in ten, and clearly good launches happen either way](/imgs/blogs/kaggle-orbit-wars-solutions-24.webp)

From [`ppo_replay.py`](https://github.com/sinking-point/ender/blob/master/orbit_wars_pt/ppo_replay.py) (CC BY 4.0, William Jack Bradley; abridged):

```python
halt_reg = new_halt_entropy
if has_halt_prior:
    halt_reg = -halt_prior_kl

total_regularizer = (
    halt_reg
    + origin_frac_used.float() * origin_frac_reg
    + target_used.float() * new_target_entropy
)
```

The regulariser is something to *maximise*. By default it is entropy; with a prior it becomes minus the KL distance to that prior. The origin and target choices keep a normal entropy bonus, because there is no sensible default planet. Both cases have a closed-form best response, so a few lines show the size of the effect:

```python
import math
sigmoid = lambda x: 1 / (1 + math.exp(-x))
logit = lambda p: math.log(p / (1 - p))

def best_launch_prob(q, coef, prior):   # argmax of p*q - coef * KL(p || prior)
    return sigmoid(logit(prior) + q / coef)

coef, planets = 0.01, 12
print("launch advantage   entropy bonus   KL to a 10% prior")
for q in (-0.02, 0.0, 0.02, 0.05):
    e, k = best_launch_prob(q, coef, 0.5), best_launch_prob(q, coef, 0.1)
    print(f"{q:+.2f}  {e:6.1%} = {planets*e:4.1f} fleets/turn   {k:6.1%} = {planets*k:4.1f} fleets/turn")
```

```console
launch advantage   entropy bonus   KL to a 10% prior
-0.02   11.9% =  1.4 fleets/turn     1.5% =  0.2 fleets/turn
+0.00   50.0% =  6.0 fleets/turn    10.0% =  1.2 fleets/turn
+0.02   88.1% = 10.6 fleets/turn    45.1% =  5.4 fleets/turn
+0.05   99.3% = 11.9 fleets/turn    94.3% = 11.3 fleets/turn
```

(An entropy bonus is the same formula with a 50% prior.) When launching is worthless, the prior sends 1.2 fleets instead of 6; when it is clearly good, both launch.

Half the 4-player environments stopped at turn 50 to feed the early game, and a short test-time search helped the ladder result "slightly", mostly in 4-player games; he is "not entirely convinced" it does anything in 2-player. Training covered 1B environment steps for 2-player and 413M for 4-player. He also tried discount 1.0 and saw the winner's stalling, with a worse twist: the *losing* side gave up too.

**Assessment:** the best result per dollar by a wide margin, and evidence that representation can stand in for compute in duels: at 71 to 74% his 2-player win rate was second only to the winner's in this table. It ran out in 4-player (11 to 13% first places), the model he trained on the old 3080. The KL prior deserves wide use wherever one action is the natural default. Jake Will found the same 10% launch rate independently, and applied it as an average over turns, which is gentler.

### 9th: Boey, end-to-end JAX PPO

Boey built a parity-tested JAX engine first, then put env, features, masks, rollout and optimiser under JIT and `vmap` on one RTX 4090 or 5090 ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/9th-place-solution-end-to-end-jax-ppo), [code](https://github.com/CJBoey/kaggle-orbit-wars)).

![ETA ruler from 0 to 150 turns: one bucket per turn up to 5, wider buckets to 30, one bucket from 30 to 150; about 95% of launches send the whole garrison](/imgs/blogs/kaggle-orbit-wars-solutions-14.webp)

Incoming fleets go into an **ETA calendar** with 11 buckets (edges 0, 1, 2, 3, 4, 5, 7, 10, 14, 20, 30, 150), dense early because "any fleet still in flight past t around 30 is necessarily a tiny straggler". A 48-step "Planet Future" rollout sits beside it; keeping both "consistently beat keeping either alone". Turning a variable list of fleets into that fixed table takes three lines in [`rl_infra.py`](https://github.com/CJBoey/kaggle-orbit-wars/blob/main/jax_orbit_wars/rl_infra.py) (MIT, abridged):

```python
flat_idx = safe_to * B + bucket_idx
...
v = jnp.where(mask, values, 0.0).astype(jnp.float32)
out = jnp.zeros((P * B,), dtype=jnp.float32)
out = out.at[flat_idx].add(v)
return out.reshape(P, B)
```

`safe_to` is the planet a fleet will hit and `bucket_idx` its arrival bucket, so `flat_idx` is one cell address per fleet. `mask` keeps only one owner's fleets. `.at[...].add` drops every fleet's ships into its cell at once, and the reshape gives a planets-by-buckets table. There is no loop and no variable-length array, which is exactly what a JIT compiler wants. This is the fold-the-fleets trick in code.

Actions are autoregressive, up to 8 launches per turn through a GRU. He measured "around 95% of launches" sending everything. Instead of one entropy coefficient he set a **target entropy per head** and let the coefficient adjust itself; it made play more decisive but not much stronger.

| His comparison | Result |
|---|---|
| Calendar and Planet Future together | Beat either alone, in final strength and sample efficiency |
| Edge/reachability features | Neutral to negative, less stable, even with 50% more samples |
| 20% league share, 2-player | No meaningful edge over pure self-play |
| LSTM | No gain in 2-player, some in 4-player, much slower |
| 1M to 5M parameters | Clear gain in 2-player, none visible in 4-player |

The 5M 2-player net was warm-started from the 1M one, for a ~6.35B-step lineage; the 4-player net trained ~3.95B. He gives directions rather than numbers for these.

**Assessment:** the most reusable codebase of the ten if you like JAX, and the most careful negative results. "Keep both" is a useful finding: the histogram and the timeline hold overlapping facts, but each makes a different question easy. He blames his implementation, not the idea, for the edge failure, and I agree given how well edges worked for 3rd and 6th. His largest open problem was evaluation: 2v2 and four-way tests against the same frozen opponents "gave vastly different verdicts". That is also why his 4-player model stayed at 1M: he could not tell whether a bigger one helped.

### 10th: Xiangyu Liu, precomputed geometry and capture-sized bins

Xiangyu Liu precomputed geometry in a map cache so a "strategic" JAX environment simulates only ownership, garrisons, arrivals and combat; a C++ solver turns decisions into angles at submission ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/10th-place-solution), [code](https://github.com/xiangyu-liu-dev/orbit-wars)). The README gives the price: 1,000 training maps take about 13 GB per player count, and a small pool risks overfitting to those maps.

![Number line from 0 to 40 for a 40-ship source and an 8-ship target: source bins at 10, 20, 30, 40, target-relative bins at 5, 9, 13, 17, with 9 the smallest capturing fleet](/imgs/blogs/kaggle-orbit-wars-solutions-15.webp)

The ~4M-parameter entity transformer (width 384, only 2 attention blocks) chooses source, then target, then a ship bin. The bins mix **source fractions** (25 to 100%) with **target-relative sizes** `ceil(target_ships x k) + 1` for k = 0.5, 1, 1.5, 2, which "helped with neutral capture". From [`nn_v17.py`](https://github.com/xiangyu-liu-dev/orbit-wars/blob/main/rl/nn_v17.py) (MIT, abridged):

```python
source_desired = jnp.floor(ships_by_view[:, :, None].astype(jnp.float32) * bins[None, None, :]).astype(jnp.int32)
...
target_desired = jnp.ceil(
    ships_by_view[:, None, :, None].astype(jnp.float32) * target_multipliers[None, None, None, :]
).astype(jnp.int32) + 1
...
selected_ships = jnp.concatenate([source_selected, target_desired], axis=-1)
```

The first line indexes ships by *source* and the second by *target*; joining them gives every source-target pair eight concrete sizes. The code then looks up each size's arrival time in the map cache, so a feature like "can capture" is available for all eight before the network chooses. The `+ 1` is the single ship that turns a tie into a capture.

Several launches per turn come from re-running the policy with earlier sends applied (4 slots in 2p, 3 in 4p). A finding worth remembering: his 2p submission that re-ran only the policy head beat the fully autoregressive one. Full autoregression cost a lot of speed for "small or none" gain. He also tried an explicit "two planets capture one neutral together" action. It worked, improved the opening, and made the rest of the game worse, so he left it out.

**Assessment:** the bins are halfway to 3rd's intents. They hit the right size against a *still* target, but `target_ships` is the count now, not at arrival, so against a growing planet the network must still correct for time. That is the most likely reason he says full sends stayed the most common choice. The map cache is the cleanest answer to the geometry cost that slowed 1st and 7th, for a game whose maps can be generated in advance. His caution is sound too: many hand-made policy features may let the head bypass the transformer.

### The technique matrix

![Technique matrix: ten top teams as columns, fourteen techniques as rows, filled cells where a writeup reports the technique, with a count per row](/imgs/blogs/kaggle-orbit-wars-solutions-16.webp)

All ten top teams have writeups, so no cell is "?". Everyone rewrote the simulator and let the engine solve angles. The winner alone skipped no-launch futures. He and simjeg, the top two, are also the only ones with **one model for both modes and no opponent pool in the final run**, and they put the most training steps into a single model, 15B and 10B.

How I would rank the shared techniques by what the evidence supports:

| Technique | Evidence | Verdict |
|---|---|---|
| Fast, exact simulator | 10 of 10 | Required; everything else depends on it |
| Target actions | 10 of 10, plus the winner's failed raw angles | Required |
| Fleets folded into futures | 9 of 10; winner estimates ~5x compute | Copy it |
| Scale with step budget | Six-run ladder, R² 0.98 | Copy it, sized to your budget |
| Dropping decided turns | 60 to 70% of turns (4th); ~30 of 170 (6th) | Cheap, copy it |
| Opponent pool in 4-player | Fixed collapses for 4th and 7th | Copy it for 4-player, skip it for 2-player |
| KL to a prior or old self | Praised by 5th and 8th; mild for 4th | Good default, small risk |
| Edge features | Big for 6th, none for 9th | Depends on what the edges carry |
| Test-time search | +30 to 40 points in 2-player (6th); "slightly", mostly in 4-player (8th); 4-player search backfired for 6th | Last; test it per mode on the ladder |

### What the gold teams below tenth published

Three more teams released code. **11th** ([repository](https://github.com/msdsm/kaggle-orbit-wars-11th-solution)) cloned Isaiah and Jake Will, reached roughly 25th by imitation alone, and scaled the network from 3.7M to 15M for "a large jump in strength". Their final weights had no 4-player RL at all. Dedicated 4-player runs with a win/loss reward scored 0.219 to 0.258 first places against a random baseline of 0.25; a score-margin reward lifted that to 0.328 to 0.344, but none beat reusing the 2-player weights. They blame the gap to the top on shallow structure, 4-player training and volume, not on starting from imitation, and call the structure part a hypothesis. **12th** ([repository](https://github.com/flynnwang/orbit_wars)) ships code without results. **13th** ([repository](https://github.com/yijieyuan/kaggle-orbitwar)) has the best measurements outside the winner's: a 36-checkpoint cross-play pool of 630 pairs. It also holds a warning. Merging two checkpoints by rollout beat plain greedy play 71% to 29% over 100 local 2-player games, yet on the ladder greedy scored *higher*, 1640.0 against 1620.0.

## 7. Every other writeup

I found 47 solution writeups: 29 linked from the leaderboard and 18 more in the forum, including the 4th-place post. All are covered here or above.

**RL near the top.** 11th, moriiiiiiiiim, cloned ~3,500 games of Jake Will and Isaiah ("roughly 25th" alone), then ran a PPO league with a ~0.05 KL to the clone on a ~15M model, ~1,150 GPU-hours ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/11th-place-solution-standing-on-the-shoulders-of)). 12th, Fei Wang: IMPALA, teacher KL, UPGO ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/714276)). 13th, Luca (Yijie Yuan): a ~1.2M model for about USD 630 on two B200s; a 4M model "performed much worse" ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/13th-place-solo-gold-solution)). 18th, Slawek Biel, author of The Producer, ended with a clone fine-tuned on Jake Will replays ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/713187)). 19th, Golden Orbit Goblins: cloning then PPO on a GPU simulator at 300,000 to 700,000 transitions per second ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/19th-place-gold-writeup)).

**Small-budget self-play.** 72nd, Gerar Del Toro: ~750K parameters for "about USD 25" ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/gpu-poor-ppo-rich-a-top-2pct-72th-pure-self-play)). 100th, Mark Schatza: Rust plus JAX PPO ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/717226)). 138th, Baran Kucuk: ~3B steps with CUDA rollouts ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/713535)). 946th, Fanghhhh: an MLP baseline ([1](https://www.kaggle.com/competitions/orbit-wars/discussion/705475), [2](https://www.kaggle.com/competitions/orbit-wars/discussion/705478)).

**Clone, then RL.** 36th Nebraskinator ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/713126)), 42nd Mendrika ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/714314)), 48th CPMP, who moved to critic-free GRPO ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/implementing-a-critic-free-rl-in-adversarial-games)), 60th Abhyuday with AlphaStar-style exploiters for 4p ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/rank-55-solution-a-first-time-rl-practitioners)), 68th Shikhar ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/714684)), 80th linrock on a laptop, where cloning "was the majority of the model's strength" ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/bc-and-rl-training-on-a-laptop-80th-place)), 132nd Ayush Thakur ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/724535)) and 1060th Saheb, stuck at the "producer wall" ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/723596)).

**Pure imitation.** 39th Marko Rupnik ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/714467)), 49th XtraLearning, "+9pts per doubling of winner-states" ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/top-50-imitation-learning-solution)), 151st Yusa Aihara with a 7.2M persona model ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/151st-place-solution-imitation-learning), [code](https://github.com/yusa-bot/Kaggle_Orbit_Wars_public)) and 752nd souldrive, whose clone of the 1st-place bot beat The Producer only ~17% of the time ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/708209)).

**Search.** 39th WOOSUNG YOON, simulated annealing that "failed" ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/714020)); 163rd Dapp, a co-evolutionary planner ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/713435)); 186th Ruslan Baynazarov, MCTS over Producer rollouts ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/713494)); 2100th romazu, single-turn MCTS that "probably wasn't the right one" ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/rust-solution-the-good-bits-mcts-game-represent)).

**Rules, mostly tuned Producer variants.** 91st Vincent Schuler, ~1,300 with no learning ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/713354)); 183rd self-play ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/silver-write-up-improving-the-producer-v2-witho)); 220th Kirderf, Optuna over 34 parameters ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-silver-medal-solution-220-4730)); 223rd zongzishuang ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars)); 290th nk for work ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-parameter-tuning)); 349th Yaroslav kholmirzayev, whose identical resubmissions scored 1252.8, 1151.9 and 600.0 ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-replay-driven-tuning-of-a-producerli)); 355th perpetual motion machine ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/simple-wins)); 381st Hikari_30 ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/381th-place-solution)); 431st Seungjun Lee ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-bronze-medal-solution)); 461st Raviksh Singh Dikola ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/building-a-top-scoring-orbit-wars-agent-from-rand)); 991st IamDiganta.7 ([post](https://www.kaggle.com/competitions/orbit-wars/discussion/713708)); 2549th VijaiKurianMathew, whose stated rank, time limit and speed examples conflict with the official rules ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-analytical-solver-844)).

**Lower-ranked repositories with real measurements.** The 58th-place [repository](https://github.com/loxyz-tw/kaggle-orbit-wars) grew a cloned model from about 1.4M to 30M parameters: playing strength jumped while supervised accuracy barely moved, so accuracy was a poor guide to strength. It also reports that retraining the *same* configuration moves the win rate by about 10 points. A silver-medal [MCTS repository](https://github.com/hocop/orbit_wars_mcts) logs 20 parameter ideas against an 84.13% baseline; one helped, at p = 0.020, which after 20 tries is weak evidence. A [post-mortem](https://github.com/SaeedSabzeh/orbit-wars-ppo) from around 1,300th shows scores of 2.79, 6.67 and 11.98 that looked like progress but came from 8-game evaluations with a standard error near 5.7. All three say what 7th place says: without hundreds of games per comparison you are reading noise.

## 8. What did not work

- **Reward shaping**: 34.6% against baseline (7th); dropped by 11th and 72nd too.
- **Live-copy opponents and naive leagues**: 20.7% and 17.6% (7th). History-wide pools and PFSP fixed 4-player for 3rd, 4th and 7th.
- **Fixed sub-100% fractions**: 6th's agent "only used 100%", Boey measured ~95% all-in. Capture-sized intents worked where fractions did not.
- **Hard entropy decay before deployment**: 7th's sharpened 2p model overfit its own style.
- **Early action masks**: 1st's mask made the trained model worse.
- **Bigger models on small budgets**: 13th's 4M lost to its 1.2M; 8th's larger models "learn slower". The winner's ladder shows why: a large model is worse until its step budget arrives.
- **Pure imitation as the endgame**: 49th, 151st and 752nd plateaued; 2nd's from-scratch run beat his own cloned start.
- **Clever compression**: activation weighting, exact columns, low-rank fixes and quick distillation all failed to beat plain NF5 in 1st's log.
- **Judging only against your own models**: 7th's 2-player overfitting and 9th's contradictory 4-player tests.
- **Search in 4-player, for 6th**: large local gains, weaker on the ladder. 8th reports the opposite, a slight gain, so this depends on the implementation.
- **Coding agents as researchers**: strong at implementation, weak at ideas (2nd, 4th, 60th).

## 9. Lessons, and what to do in the next game like this

1. **Build a parity-tested simulator first.** All ten prize teams rewrote the engine; an engine that is "*almost* identical" is worthless (9th).
2. **Let the engine do geometry; let the network choose intent.** 1st found raw angles uncompetitive.
3. **Scale until the inference budget binds, then compress.** 1st went from 1 to 5M experiments to 200M, with NF4 for the file and a 5M fallback for the clock. Size the model to your step budget: 6M suits about 0.5B steps, 50M needs more than 3B.
4. **Cut dead turns from training**: surrender (4th), early reset (7th), won-game termination (6th). 1st names stalling as his main regret.
5. **Spend opponent diversity where the game is not zero-sum.** Self-play sufficed for 2-player (1st, 4th, 9th); 4-player needed PFSP or history pools (3rd, 4th, 7th).
6. **Run controlled experiments.** RL is "brutally noisy" (3rd); 7th's protocol caught "sensible" changes that lost 61% of games.

**If you enter a competition like this:**

- Week 1: engine rewrite, parity tests, a local rated arena ([OpenSkill](https://crates.io/crates/openskill), as 2nd did).
- Targets plus resolved sizes as actions; a "no-launch future" per entity unless you can afford to let the model learn it.
- PPO from scratch on terminal rewards; imitation only as a speed-up.
- Balance 2p and 4p, with a league for 4p; matchmaking can shift after the deadline.
- Time inference on a slow CPU early and keep a fallback model.
- Anchor PPO with a KL term and anneal entropy on purpose. If one action is the natural default, use a KL to that prior instead of an entropy bonus.
- Fold objects that can no longer act (here, fleets) into the entities they will affect.

Background: [Nash equilibria for MARL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl), [the credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem). Also in this wave: [*Lux AI Season 3*](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions), [*Pokémon TCG AI Battle*](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions), [*Kaggriculture*](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions), [*Maze Crawler*](/blog/machine-learning/learn-from-kaggle/kaggle-maze-crawler-solutions), [*Imitation learning from replays*](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays).

## References

Ranks and scores come from the final Kaggle leaderboard, checked against each team's own writeup.

**Competition**

- [Overview and rules](https://www.kaggle.com/competitions/orbit-wars/overview/description)
- [Leaderboard](https://www.kaggle.com/competitions/orbit-wars/leaderboard)
- [The Producer public agent](https://www.kaggle.com/competitions/orbit-wars/discussion/704113)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Isaiah @ Tufa Labs | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin) | [code](https://github.com/IsaiahPressman/kaggle-orbit-wars) | [lab post](https://tufalabs.ai/research/orbit-wars/) · [slides](https://github.com/IsaiahPressman/kaggle-orbit-wars/blob/main/docs/orbit-wars-slideshow.pdf) |
| 2nd | Hober Malloc (simjeg) | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars) | [code](https://github.com/SimJeg/orbit-wars) | none found |
| 3rd | Felix M Neumann | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/3rd-place-ab-in-den-orbit) | none public | none found |
| 4th | Jake Will | [writeup](https://www.kaggle.com/competitions/orbit-wars/discussion/723325) | none public | none found |
| 5th | TonyK | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-5th-place-solution) | [code](https://github.com/tonykozlovsky/orbit-wars-2026-pub) | none found |
| 6th | flg | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/6th-rl-league-search-with-a-custom-edge-atte) | [code](https://github.com/LeFiz/OrbitWars_PPO) | none found |
| 7th | Audun L. Henriksen, Eirik Torp | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/7th-place-solution-how-structured-experiments-sa) | none public | none found |
| 8th | Ender (Billy Bradley) | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/8th-place-how-i-made-ender) | [code](https://github.com/sinking-point/ender) | none found |
| 9th | Boey | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/9th-place-solution-end-to-end-jax-ppo) | [code](https://github.com/CJBoey/kaggle-orbit-wars) | none found |
| 10th | Xiangyu Liu | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/10th-place-solution) | [code](https://github.com/xiangyu-liu-dev/orbit-wars) | none found |
| 11th | moriiiiiiiiim | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/11th-place-solution-standing-on-the-shoulders-of) | [code](https://github.com/msdsm/kaggle-orbit-wars-11th-solution) | none found |
| 12th | Fei Wang | [writeup](https://www.kaggle.com/competitions/orbit-wars/discussion/714276) | [code](https://github.com/flynnwang/orbit_wars) | none found |
| 13th | Luca (Yijie Yuan) | [writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/13th-place-solo-gold-solution) | [code](https://github.com/yijieyuan/kaggle-orbitwar) | none found |

**Other writeups**

- [18th place](https://www.kaggle.com/competitions/orbit-wars/discussion/713187)
- [19th place](https://www.kaggle.com/competitions/orbit-wars/writeups/19th-place-gold-writeup)
- [72nd place](https://www.kaggle.com/competitions/orbit-wars/writeups/gpu-poor-ppo-rich-a-top-2pct-72th-pure-self-play)
- [100th place](https://www.kaggle.com/competitions/orbit-wars/discussion/717226)
- [138th place](https://www.kaggle.com/competitions/orbit-wars/discussion/713535)
- [946th, part 1](https://www.kaggle.com/competitions/orbit-wars/discussion/705475)
- [946th, part 2](https://www.kaggle.com/competitions/orbit-wars/discussion/705478)
- [36th place](https://www.kaggle.com/competitions/orbit-wars/discussion/713126)
- [42nd place](https://www.kaggle.com/competitions/orbit-wars/discussion/714314)
- [48th place](https://www.kaggle.com/competitions/orbit-wars/writeups/implementing-a-critic-free-rl-in-adversarial-games)
- [60th place](https://www.kaggle.com/competitions/orbit-wars/writeups/rank-55-solution-a-first-time-rl-practitioners)
- [68th place](https://www.kaggle.com/competitions/orbit-wars/discussion/714684)
- [80th place](https://www.kaggle.com/competitions/orbit-wars/writeups/bc-and-rl-training-on-a-laptop-80th-place)
- [132nd place](https://www.kaggle.com/competitions/orbit-wars/discussion/724535)
- [1060th place](https://www.kaggle.com/competitions/orbit-wars/discussion/723596)
- [39th (Marko Rupnik)](https://www.kaggle.com/competitions/orbit-wars/discussion/714467)
- [49th place](https://www.kaggle.com/competitions/orbit-wars/writeups/top-50-imitation-learning-solution)
- [151st place](https://www.kaggle.com/competitions/orbit-wars/writeups/151st-place-solution-imitation-learning)
- [752nd place](https://www.kaggle.com/competitions/orbit-wars/discussion/708209)
- [39th (WOOSUNG YOON)](https://www.kaggle.com/competitions/orbit-wars/discussion/714020)
- [163rd place](https://www.kaggle.com/competitions/orbit-wars/discussion/713435)
- [186th place](https://www.kaggle.com/competitions/orbit-wars/discussion/713494)
- [2100th place](https://www.kaggle.com/competitions/orbit-wars/writeups/rust-solution-the-good-bits-mcts-game-represent)
- [91st place](https://www.kaggle.com/competitions/orbit-wars/discussion/713354)
- [183rd place](https://www.kaggle.com/competitions/orbit-wars/writeups/silver-write-up-improving-the-producer-v2-witho)
- [220th place](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-silver-medal-solution-220-4730)
- [223rd place](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars)
- [290th place](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-parameter-tuning)
- [349th place](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-replay-driven-tuning-of-a-producerli)
- [355th place](https://www.kaggle.com/competitions/orbit-wars/writeups/simple-wins)
- [381st place](https://www.kaggle.com/competitions/orbit-wars/writeups/381th-place-solution)
- [431st place](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-bronze-medal-solution)
- [461st place](https://www.kaggle.com/competitions/orbit-wars/writeups/building-a-top-scoring-orbit-wars-agent-from-rand)
- [991st place](https://www.kaggle.com/competitions/orbit-wars/discussion/713708)
- [2549th place](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-analytical-solver-844)

**Code and earlier work**

- [1st: compression experiment log](https://github.com/IsaiahPressman/kaggle-orbit-wars/blob/main/docs/quantization-optimizations.md)
- [1st: simulator optimisation log](https://github.com/IsaiahPressman/kaggle-orbit-wars/blob/main/docs/simulation-optimizations.md)
- [1st: target-selection head](https://github.com/IsaiahPressman/kaggle-orbit-wars/blob/main/python/owl/model/actor/discrete_targets.py)
- [1st: 200M training config](https://github.com/IsaiahPressman/kaggle-orbit-wars/blob/main/configs/stateless_200m.yaml)
- [1st: NormalFloat quantiser](https://github.com/IsaiahPressman/kaggle-orbit-wars/blob/main/python/owl/checkpoint_quantization.py)
- [2nd: network definition](https://github.com/SimJeg/orbit-wars/blob/main/ow_runtime/model.py)
- [PufferLib](https://github.com/pufferai/pufferlib)
- [5th: moving teacher](https://github.com/tonykozlovsky/orbit-wars-2026-pub/blob/main/python/src/torchbeast/core/batch_and_learn.py)
- [5th: 2-player config](https://github.com/tonykozlovsky/orbit-wars-2026-pub/blob/main/python/src/configs/impala_x1_rl.py)
- [8th: PPO loss with priors](https://github.com/sinking-point/ender/blob/master/orbit_wars_pt/ppo_replay.py)
- [9th: ETA calendar](https://github.com/CJBoey/kaggle-orbit-wars/blob/main/jax_orbit_wars/rl_infra.py)
- [10th: ship bins](https://github.com/xiangyu-liu-dev/orbit-wars/blob/main/rl/nn_v17.py)
- [151st place code](https://github.com/yusa-bot/Kaggle_Orbit_Wars_public)
- [58th place repository](https://github.com/loxyz-tw/kaggle-orbit-wars)
- [MCTS parameter log (silver)](https://github.com/hocop/orbit_wars_mcts)
- [Evaluation-noise post-mortem](https://github.com/SaeedSabzeh/orbit-wars-ppo)
- [OpenSkill](https://crates.io/crates/openskill)

**Papers**

- [Training Compute-Optimal Large Language Models (Hoffmann et al., 2022)](https://arxiv.org/abs/2203.15556)
- [Proximal Policy Optimization (Schulman et al., 2017)](https://arxiv.org/abs/1707.06347)
- [IMPALA and V-trace (Espeholt et al., 2018)](https://arxiv.org/abs/1802.01561)
- [AlphaStar and PFSP (Vinyals et al., 2019)](https://www.nature.com/articles/s41586-019-1724-z)
- [QLoRA and NF4 (Dettmers et al., 2023)](https://arxiv.org/abs/2305.14314)
- [Graphormer (Ying et al., 2021)](https://arxiv.org/abs/2106.05234)
- [Ettin encoders (2025)](https://huggingface.co/blog/ettin)
- [The Bitter Lesson (Sutton, 2019)](http://www.incompleteideas.net/IncIdeas/BitterLesson.html)

**Related posts on this blog**

- [Lux AI Season 2](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions)
- [Hungry Geese](/blog/machine-learning/learn-from-kaggle/kaggle-hungry-geese-solutions)
- [Lux AI Season 1](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-1-solutions)
- [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work)
- [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo)
- [GPTQ and AWQ](/blog/machine-learning/edge-ai/llm-quantization-weight-only-gptq-awq)
- [Multi-agent RL](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals)
- [Actor-critic](/blog/machine-learning/reinforcement-learning/actor-critic-a2c-a3c)
- [Reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law)
- [Nash equilibria for MARL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl)
- [Credit assignment](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem)
- [Lux AI Season 3](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions)
- [Pokémon TCG AI Battle](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions)
- [Kaggriculture](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions)
- [Maze Crawler](/blog/machine-learning/learn-from-kaggle/kaggle-maze-crawler-solutions)
- [Imitation learning from replays](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays)
