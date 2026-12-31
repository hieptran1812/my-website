---
title: "Pokémon TCG AI Battle on Kaggle: hidden cards, a 60-card deck, and eight self-play winners"
date: "2026-12-09"
publishDate: "2026-12-09"
description: "The Pokémon Company's PTCG AI Battle Challenge (2026) drew 6,807 teams to a card game with hidden hands, hidden prizes and a deck you build yourself. All eight $30,000 Strategy prizes went to self-play RL. How Luca's 2.24M-parameter transformer won, what oracle critics, transition features, coverage decks, exploiter leagues and sampled-world search each bought, how the top teams chose decks, and what transfers."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "pokemon-tcg", "self-play", "ppo", "hidden-information", "deck-building"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 58
---

> **TL;DR.** The Pokémon Company's PTCG AI Battle Challenge (June to September 2026) asked agents to play the Pokémon Trading Card Game on an official C++ engine, with the opponent's hand, deck order and prize cards hidden and a 60-card deck chosen before the match. The Simulation ladder drew 6,807 teams; the $240,000 Strategy track paid $30,000 to each of eight finalists, and **all eight trained their agents with self-play RL**. Luca won both with a 2.24M-parameter transformer trained by PPO in four stages that narrowed from the whole metagame to one Dragapult ex deck. All ten Simulation top-10 teams published writeups and each gets a subsection; the 937 published reports are grouped by approach and deck. **The one lesson:** when the game hides cards and lets you pick your army, the deck is half the game, and the best way to pick it is to let your own trained policy play every candidate against the field you expect.

![Approach strip: RL self-play lit, the other four families unlit](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-1.webp)

The strip lights **RL self-play**. Several winners also used imitation or a little search, but in all eight the policy that played was shaped mainly by PPO-style self-play. The organisers had predicted it: "rule-based programming alone may not ensure a high ranking". It is the third prize-money competition in a row to go to self-play, after the [*Lux AI Season 3*](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions) and [*Orbit Wars*](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions) posts, and the first with hidden cards. Ladder mechanics are in the series opener, [how Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work).

## 1. The game in 60 seconds

Each player brings a 60-card deck from a designated card list based on the Standard format. Your **Active** Pokémon attacks; up to five wait on the **Bench**. You attach Energy, evolve, play Trainers and attack. Each knockout takes one of your six face-down **prize cards** (two for an "ex"). Take all six, leave the opponent with no Pokémon in play, or watch them fail to draw, and you win.

![Game card: a redrawn card table with the opponent's hand, deck and prizes hidden, and four numbered legal options](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-2.webp)

The engine is **cabt**, a C++ simulator wrapped for `kaggle-environments`. At each decision it hands the agent the game log, the visible board and a list of **legal options**, and the agent returns option indices; illegal moves are never offered. The clock is **10 minutes per player per game** with no per-move limit (`remainingOverageTime: 600`, `actTimeout: 0` in [cabt.json](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/cabt/cabt.json)).

As an MDP: the agent observes the table minus the opponent's hand, both deck orders, the prizes and future coin flips. The **action** is a pick from a variable-length list, sometimes several cards. The **reward** is the result only. The **opponent** is another submission on a Gaussian skill ladder (μ0 = 600, only win or loss counts) where your latest two submissions play ([evaluation](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/overview/evaluation)).

## 2. What made it hard: hidden cards and a deck you choose

**Hidden information.** A value estimate that cannot see the prizes is noisy, so learning from it is slow; a tree search that pretends to see them is wrong. Every top-10 writeup handles this explicitly, from "track only what was revealed" to a full Bayesian posterior.

**The deck is part of the action.** Archetype matchups are non-transitive, like [rock paper scissors](/blog/machine-learning/learn-from-kaggle/kaggle-rock-paper-scissors-solutions), so the best deck depends on what everyone else brings, and the field moved all summer. Petit Canard titled their report "The Deck Is Half the Game".

**Throughput.** Self-play needs billions of decisions. After participants asked, the hosts released the official engine source on July 1 ([announcement](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/717141)); Luca credits that early access, several teams drove the engine directly from C++, and one ported it to CUDA.

There were two competitions. The **Simulation** track ([overview](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/overview)) ran June 16 to August 17, 2026, with ladder games to about August 31: 6,807 teams, 8,085 participants, 12,967 submissions from 112 countries ([host recap](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/738791)), medals only. The **Strategy** track ([overview](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/overview)) closed September 13: a report of up to 2,000 words, judged 70% model, 20% deck, 10% report, for eight prizes of $30,000. Kaggle's API lists 935 Strategy teams; an earlier count said 938, and I use the API figure.

## 3. The scorecard

The Strategy top 8 are exactly the Simulation top 8, reordered by the judges from the [Simulation leaderboard](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/leaderboard) ([winners announcement](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/discussion/742692)). Writeup titles such as "7th place" use the Simulation rank.

| Sim. | Prize | Team | Rating | Family | Key idea | Source |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1st | Luca | 1398.2 | RL self-play | 2.24M transformer, 4-stage PPO, Dragapult ex | [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000), [code](https://github.com/yijieyuan/kaggle-pokemon-tcg) |
| 2 | 3rd | palsystem | 1297.8 | RL self-play | oracle critic, simulated option features, Crustle | [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788449799640) |
| 3 | 2nd | Unown Gradiant | 1280.5 | RL self-play | one policy for ~500 decks, $110 final run | [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/team-unown-gradiant-solution-all-decks-on-hand), [code](https://github.com/dipamc/kaggle-ptcg-ai-battle) |
| 4 | 4th | flg | 1266.1 | RL self-play | coverage decks, Slowking specialist | [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1782463123738) |
| 5 | 8th | Petit Canard | 1257.3 | RL self-play | cloning, league, Gumbel search over sampled worlds | [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787069823045) |
| 6 | 6th | KawattaTaido | 1229.5 | RL self-play | Bayesian hidden hand, ~20 matchup policies | [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787373273295) |
| 7 | 5th | LumenLiquidity | 1226.6 | RL self-play | deck-agnostic policy, 110 exploiters | [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/7th-place-solution-for-the-ptcg-ai-battle-challeng), [code](https://github.com/Z3rox-dev/pokemon-tcg-7th-place-transformer-agent) |
| 8 | 7th | やる気元気ミワハルキ | 1214.2 | RL self-play | engine on CUDA, 273M games | [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/8th-place-solution-yaruki-genki-miwa-haruki) |
| 9 | none | Rmy | 1200.0 | RL self-play | BC, then PPO with 8.39M-decision rollouts, Ogerpon / Hydrapple | [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788435877208), [code](https://github.com/YoInaOwO/pokemon-tcg-ai-battle-9th) |
| 10 | none | Azat Akhtyamov | 1195.3 | RL self-play | imitate 448 submissions, then 4-stage PPO, Dragapult | [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787057147099) |

Luca led by 100.4 points, the widest gap in the top ten, and six of the eight prize teams entered Dragapult ex in at least one slot.

## 4. The winning solution: Luca, "Aim to Be a Pokémon Master"

Luca ranked above every other team for 97.3% of tracked time from day 2 of the evaluation phase, and the second submission, on its own, did so for 54.0%. The [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000) and the [repository](https://github.com/yijieyuan/kaggle-pokemon-tcg) are unusually complete: the repository holds every table as a figure plus the feature and deck spreadsheets, and the training code is promised once the Playground and the Tokyo round close. Numbers below come from those two sources unless another link is given.

### Intuition: learn the game, then learn your deck

A human learns the game with many decks, then grinds one deck until they know every matchup. Luca's training does the same in four stages of [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) with [GAE](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda), and the stated reason is the whole thesis of the solution: "strong performance across all decks does not necessarily translate into the best play with a specific deck."

![Luca's four training stages narrowing from the whole metagame to one Dragapult ex deck](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-5.webp)

Watch the deck count shrink while opponents get harder. **Stage 1** is self-play on a top-50 pool refreshed daily plus hand-added decks, archetypes sampled uniformly, then families and decks inside each archetype weighted by win rate. **Stage 2** plays each archetype's arena champion, sampled uniformly. **Stage 3** narrows to a pool centred on Dragapult ex and Hydrapple ex, mainly to manufacture strong opponents. **Stage 4** trains one model per fixed deck against "a progressive ladder of frozen opponents" from Stages 1 to 3 and the arena; once the ladder is cleared, the opponents with the lowest win-rate EMA are sampled more often. A player who reaches 1,000 decisions loses, because the agent sometimes re-submitted a rejected damage-counter placement and froze the game.

### Mechanism: the board as tokens, options as outputs

The input is a set of tokens. One **global token** carries game-level counts. **Object tokens** come in types: a card-summary token per distinct card identity (up to 30 per player, summarising all copies across hand, deck and Bench, for example "3 in deck, 1 on Bench"), an in-play token per Pokémon or Stadium (damage, attached Energy and Tools, status), a context token for the card the current request names, an effect token for the card whose effect is resolving, and one **option token per legal choice**. Each token type switches on its own feature groups and zeroes the rest, and every token gets learnable 64-dimensional card and evolution embeddings.

![Board tokens feeding a transformer that scores each legal option](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-7.webp)

The network is small: 2,235,649 parameters. Three transformer layers hold 70.7% of them and 89% of the 567 million FLOPs in one forward pass (141 tokens, 58 options, batch 1). The action head and value head hold 131,584 and 131,585 parameters; at FP32 the whole model is 8.5 MiB, far under the 197.7 MiB submission cap.

The key is the output. The action head scores option tokens, so one network handles 3 options or 40, and equivalent options (two interchangeable copies of the same card) merge into one token that keeps its multiplicity. Multi-card choices are **autoregressive**: pick, rebuild the inputs, pick again, with STOP allowed once the minimum is met. Attaching Energy and evolving are split into two picks, card first, target second.

![Luca's attachment decision as two pointer picks: which Energy, then which Pokémon](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-19.webp)

At least five of the top ten converged on this pointer-style output. Why it works here: the engine already enumerates legal options, so a fixed action catalogue would waste capacity on illegal moves and would need a new output unit for every new card. Scoring the options themselves puts the network's capacity where the decision actually is.

On hidden information Luca avoided probabilities on purpose, feeding only "facts and bounds established from observable game history, rather than Bayesian estimates", because priors "could underestimate unseen cards or strategies". KawattaTaido, below, went fully Bayesian and also made the top eight, so this is a real fork in the road, not a settled question.

### Training: the hyperparameters and the bill

Training is distributed data parallel. The official C++ engine runs on CPU behind a custom batched interface that also computes features, and the model runs in JAX. Each sample is one policy decision, including each autoregressive pick. The published PPO settings:

| Setting | Value |
| --- | --- |
| Reward | +1 win, 0 draw, -1 loss, nothing else |
| Optimiser | AdamW, weight decay 1e-4, lr 1e-4 with 500-step warm-up |
| Clip, γ, GAE λ | 0.2, 0.999, 0.95 |
| Entropy coefficient, grad-norm clip | 1e-4, 1.0 |
| Rollout | 4,096 concurrent games x 32 steps = 131,072 samples |
| Update | 16 minibatches of 8,192 (one pass), FP32 |

On 4x RTX 5090 this ran at "approximately 40k to 60k SPS, corresponding to roughly 220 to 460 games/s". The training-history table gives the scale. The Stage 2 lineage alone ran 478,045 rollout updates over 330.4M games and 63.2B samples. The submitted `f38fb5` specialist started from Stage 2 update 312,700 and added 133,000 Stage 4 updates, for 364.2M games and 58.84B samples in total. That is 161.6 decisions per game, inside the 130 to 180 implied by the throughput quote. Wall-clock time is not reported. At the quoted rates 58.84B samples is 11 to 17 days of the 4-GPU box for that one lineage (my arithmetic, not the writeup's). Turn order barely mattered in training: 51.8% going first, 48.2% second.

**What the repository adds beyond the writeup.** As of its [November 16 README](https://github.com/yijieyuan/kaggle-pokemon-tcg/blob/3264e3fcca75ad00a99163f9b14616acb7ddb14f/README.md) the training code is still unreleased; it is gated on both the Second Round and the Playground (final submissions January 8, 2027) having finished, so there is no excerpt of Luca's code here. The repository has no licence file, and the [copy on Luca's own site](https://yijiey.com/projects/kaggle-pokemon-tcg/) repeats the writeup. What is new is in the [supplement spreadsheets](https://github.com/yijieyuan/kaggle-pokemon-tcg/tree/main/strategy-track/supplements) and the figure tables. The feature sheets document 190 global features in a 191-wide array and 366 features per card token, with up to 140 card tokens per decision, each tagged as coming from the engine, a static card table or a derivation. The [token-limit table](https://github.com/yijieyuan/kaggle-pokemon-tcg/blob/main/strategy-track/figs/tab05_token_limits.svg) splits the 141-token cap as 1 global, 1 context, 1 effect, 20 in play, 30 own card summaries, 30 opponent card summaries and 58 options.

The [training-history table](https://github.com/yijieyuan/kaggle-pokemon-tcg/blob/main/strategy-track/figs/tab15_training_history.svg) is the closest thing to a training log:

| Model | Started from | Total updates | Games (M) | Samples (B) |
| --- | --- | --- | --- | --- |
| Stage 1 | random | 498,045 | 360.2 | 65.83 |
| Stage 2 | random | 478,045 | 330.4 | 63.19 |
| `f38fb5` (Stage 4) | Stage 2 at update 312,700 | 445,700 | 364.2 | 58.84 |
| `f04db8` (Stage 4) | Stage 2 at update 317,000 | 387,000 | 319.3 | 51.11 |
| `917977` (Stage 4) | Stage 2 at update 312,700 | 449,700 | 365.8 | 59.37 |

A footnote matters: `917977`'s 137,000 Stage 4 updates include 87,200 inherited from `f38fb5`, so the two submissions are siblings, not independent runs. Read with the author's thread reply that "Stages 1-3 are multi-deck", the table says the winning lineage is mostly a generalist.

![The winning model's samples split into multi-deck training and Dragapult-only training](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-23.webp)

About 41B of its samples are inherited Stage 2 training across archetype champions; only the last 133,000 updates, about 17B, are Dragapult-only.

### Deck choice: an arena and small mutations

The official data held 3,593 distinct decks, badly skewed (346 contain Dragapult, 21 contain Zoroark), because players copy strong decks from public replays. Luca clustered them hierarchically, splitting branches when the cosine similarity of Pokémon or Energy cards fell below 0.5, then grouped families by assigning decks to the nearest seed within 3 replacements. Without this, uniform sampling would train mostly on Dragapult variants.

A continuously running **arena** keeps one champion per archetype. A candidate plays 256 games against every other champion and replaces the incumbent if its mean win rate is higher; within-archetype round robins and cross-archetype matches between the top 10 of each used 512 games per pair. Before Stages 3 and 4, Hydrapple (76.3% mean) and Dragapult (73.0%) led, each with one matchup below 45%, and Hydrapple both played evenly with Dragapult and countered Dragapult's main weakness, so both went forward. Weak matchups were then patched with **card mutations** of fewer than 4 cards. After mutation and Stage 4, `f38fb5` reached 95.7% against its former nemesis archetype.

![Win rates before and after Luca's Stage 4 specialisation](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-6.webp)

Specialisation paid most where the agent was weakest. Dragapult's arena mean went from 76.2% to 85.7 to 86.8%, with every cross-archetype matchup above 50%; Hydrapple's mean went from 78.3% to 83.5% and its worst matchup from 13.3% to 43.4%. Three specialists were ready on the last day. The plan was Dragapult `f38fb5` plus Hydrapple `f04db8`. Because "Alakazam appeared among top teams while a2 was rarely observed", the second slot became another Dragapult, `917977`. The two finished at 1398.2 and 1291.1.

Here is why the arena insists on hundreds of games. The toy below is illustrative and is not Luca's code: a challenger that is truly 52% plays an incumbent that is truly 50% across 12 archetypes, and we count how often the arena makes the wrong call.

```python
# Illustrative toy of a Luca-style arena slot (not Luca's code).
# A challenger replaces the incumbent champion if its measured mean win rate
# over 12 opponent archetypes is higher. True means: challenger 52%, incumbent 50%.
import math, random

random.seed(0)
K = 12                      # opponent archetypes in the arena
TRUE_NEW, TRUE_OLD = 0.52, 0.50

def measured_mean(p, n):
    wins = sum(sum(random.random() < p for _ in range(n)) for _ in range(K))
    return wins / (K * n)

print("games/opp  +-95% on one matchup  wrong arena call")
for n in (32, 100, 256, 500):
    half = 1.96 * math.sqrt(0.5 * 0.5 / n)
    trials = 2000
    wrong = sum(measured_mean(TRUE_NEW, n) <= measured_mean(TRUE_OLD, n)
                for _ in range(trials))
    print(f"{n:9d}  {100*half:17.1f} pp  {100*wrong/trials:15.1f} %")
```

```console
games/opp  +-95% on one matchup  wrong arena call
       32               17.3 pp             30.2 %
      100                9.8 pp             15.9 %
      256                6.1 pp              6.6 %
      500                4.4 pp              1.9 %
```

![Wrong arena calls falling as games per opponent rise, with Luca's 256 and 500 marked](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-20.webp)

At 100 games, the ladder's typical sample against one opponent, a single matchup is only known to about ±10 points and the arena picks the worse model one time in six. At 256 the arena is right about 93% of the time on a 2-point edge, and 500 games pin a single matchup to ±4.4 points. That is exactly Luca's reading of the ladder: "around 100 games per opponent are too few for a reliable win-rate estimate. At least 500 games per opponent are needed."

### Why it beat second place

The final ladder shows the gap directly. Against all 30 active submissions of the final top-15 teams, `f38fb5` won 65.6% and `917977` 59.1%. The next best submission in the whole top 15 won 54.2%, and second-placed palsystem's Crustle won 52.6%. An 11-point margin over the field's best is enormous on a non-transitive ladder.

No ablation separates the causes, so this is my reading. Three things stacked. First, **volume, then depth**: Luca's submitted lineage saw roughly 59B samples, about 41B of them multi-deck and 17B on Dragapult alone, while palsystem's generalist spent 12B environment steps on 3,341 decks before 4.2B steps of specialisation (the units differ, so treat this as order-of-magnitude). Second, **a deck with no hard counter in the final field**: Dragapult's worst arena matchup was above 50% after Stage 4, while Crustle conceded Alakazam by design. Third, **opponents worth beating**: Stage 3 existed to build strong Dragapult and Hydrapple sparring partners, which is the lesson Miwa and flg learned the hard way with Slowking. The one hole was the same one everyone had: both Luca submissions won only about 50% against top Slowking decks. The arena had shown 50.8% for this pairing with a Stage 2 player and 70.3% with a Stage 4 player, but "that advantage did not persist as opponents developed stronger models for playing a12 decks".

The repository's [head-to-head tables](https://github.com/yijieyuan/kaggle-pokemon-tcg/blob/main/strategy-track/figs/tab18_head_to_head.svg) (with a [second one](https://github.com/yijieyuan/kaggle-pokemon-tcg/blob/main/strategy-track/figs/tab19_head_to_head.svg) for the other submission) show where the two entries really differed:

| Opponent | `f38fb5` W-L | `917977` W-L |
| --- | --- | --- |
| palsystem, Crustle | 105-14 (88.2%) | 45-57 (44.1%) |
| Unown Gradiant, Hydrapple | 74-36 (67.3%) | 62-36 (63.3%) |
| flg, first submission | 67-43 (60.9%) | 54-39 (58.1%) |
| flg, second submission | 51-27 (65.4%) | 60-28 (68.2%) |
| KawattaTaido, Slowking | 42-37 (53.2%) | 47-48 (49.5%) |

![Head to head win rates of Luca's two submissions against named opponents](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-24.webp)

The two decks are close everywhere except Crustle. The [deck spreadsheet](https://github.com/yijieyuan/kaggle-pokemon-tcg/tree/main/strategy-track/supplements) shows `f38fb5` running one Chi-Yu and two Jamming Tower, while `917977` runs no Chi-Yu and a different Stadium. My inference is that this package is why one entry beat palsystem's wall and the other did not; flg measured the same direction, +18.4 points against Crustle from adding Chi-Yu (see flg below). Luca's Petit Canard record is split both ways (46.3% and 52.7% for `f38fb5`), so Slowking stayed a coin flip.

### What Luca tried that failed

- **Search during training and at inference.** "Neither sufficiently benefited the final approach." No numbers are given.
- **End-to-end deck building.** Learning deck and play jointly produced a deck with no Energy cards that won by hand disruption and Energy denial until the opponent decked out. It beat almost every early archetype except an Iono's Bellibolt ex list with 22 Energy, and the edge faded as opponents improved.
- **Completing Limitless-seeded decks** automatically still underperformed human-built decks; two such decks joined Stage 1 and 2 training only.
- **A simulator bug as a strategy.** A Chi-Yu and Jamming Tower combo benefited from a knockout-timing discrepancy between the engine and the official rules, confirmed by the host. It was not dropped: the winning deck `f38fb5` carries both cards.

**Assessment.** The architecture is not exotic: a 2.24M transformer, standard PPO, no imitation, no search. What carried the win is the evaluation machinery around it: archetype clustering so the training distribution was not 10% Dragapult clones, an arena with enough games per pairing to trust a verdict, and a schedule that narrowed to one deck only in its last stage, after measuring which deck deserved it. That transfers directly to any problem where you pick a configuration and then optimise inside it: measure the candidates with your own model at a sample size that resolves the differences you care about, then specialise. The fragile part is the last-day swap from Hydrapple to a second Dragapult, a metagame read that happened to be right. The expensive part is the 11 to 17 days of a 4x RTX 5090 box for the winning lineage (its shared Stage 2 included), more than Unown Gradiant's $110 run by a wide margin, and the 65.6% against the top 15 says it bought something.

## 5. Ranks 2 to 10: different bets on the same family

### palsystem (Sim 2nd, Strategy 3rd): an oracle critic and simulated options

[palsystem](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788449799640) trains from random weights with PPO for "about 12 billion environment steps" on 3,341 deduplicated decks scraped from public episodes, reward ±1, opponents the current policy 80% of the time and a historical snapshot 20%. Snapshots are added every 25M steps and kept for 500M. In 5% of games both players get the same deck, so the reward says something about play rather than about the matchup. Published settings: AdamW 1e-4, γ = 1.0, GAE λ = 0.925, clip 0.2, entropy 0.01, 262,144 transitions per update in one pass, minibatch 16,384. C++ with OpenMP runs the games and exports arrays straight to PyTorch, with no JSON serialisation; 12B steps take about 2.7 days on eight RTX 5090s. Imitation accuracy on leading teams' games was used to choose features and architecture, but the policy itself never imitated anyone.

![The same board seen by the actor, with hidden cards, and by the training-only critic, with them revealed](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-4.webp)

**Oracle critic.** "Inspired by PerfectDou" ([Yang et al., 2022](https://arxiv.org/abs/2203.16406)), the critic also sees the hidden cards and the opponent's starting deck; "the actor never received these additional inputs." It is [centralised training, decentralised execution](/blog/machine-learning/reinforcement-learning/maddpg-centralised-training-decentralised-execution) for cards. Why it works here: the advantage is the return minus the critic's baseline, and a baseline that knows whether the prizes hold your attackers removes most of the luck from that difference. Nothing illegal ships, because the critic is not submitted. palsystem gives no ablation for it, but three of the top ten use it.

![Each legal option simulated forward into damage, knockout and prize features](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-8.webp)

**Transition features.** For each legal option a modified engine plays the consequences forward with a limited breadth-first search that follows later selections and stops when the opponent must act, hidden information is needed, or a limit is hit. Damage, healing, prizes, card movement and board changes become part of that option's token, and a follow-up check flags newly enabled actions such as an attack unlocked by an Energy attachment. Depth counts selection steps, not turns: with Boss's Orders, depth 1 stops at "choose a Benched Pokémon", depth 3 records which Pokémon would become Active. Two same-seed runs differed only in depth. Over the first 8B steps depth 3 averaged about two points higher across 16 cross-deck matchups and peaked at 57.1% against 55.8%. palsystem notes the benefit "emerged only after RL training"; imitation accuracy did not predict it.

**Deck choice.** The generalist judged the decks: shortlist per theme by local Elo, play each against the leading teams' lists, pick **Crustle / Mega Kangaskhan ex**, and fine-tune "another 4.2 billion steps", lifting its mean win rate against 23 top lists plus the mirror from about 66% to 76 to 77%. palsystem also checked whether local results predict the ladder. Over about 14,500 public games across 898 deck pairings the rank correlation was only 0.30; for its own specialist against 20 lists it was 0.75, with local results generally too optimistic. On the ladder the Crustle agent went 376 to 352 against 30 high-ranked submissions (51.6%), and 39% of its wins came by deck-out: a wall deck that makes the opponent run out of cards. Its weakness was the one it chose to accept, non-ex attackers such as Alakazam that walk through Crustle's protection.

**Assessment.** Transition features are the transferable idea: when you have a simulator, compute the consequences of each action and hand them to the network rather than make it learn arithmetic. The 1.3-point peak gain is small, but it bought a second-place finish for a model trained from scratch, and Rmy and KawattaTaido reached the same idea independently. The deck choice is the fragile part: a wall deck that is excellent against ex attackers and poor against Alakazam, which palsystem itself calls partly luck because Alakazam did not grow in the final day. Their 0.30 correlation is the most useful honest number in the competition: your arena ranks matchups only roughly.

**From the team's slides.** Ebi's [Japanese talk deck](https://speakerdeck.com/ebinan92/2-kurai-kaihou-furikaeri) (November 5; my translation) adds what the writeup leaves out. Phase 2 was needed because the generalist alone did not reach full strength, "probably because tactics across decks interfere", and increasing the parameter count "had no large effect either". Eight RTX 5090s ran about 300 games per second. Win rate sometimes rose again after about 10B steps of plateau, which made stopping hard. The team judged a CUDA feature generator of limited value because their features are small, the opposite of Miwa's bet below. They also surveyed 34 published solutions among the top 50 on September 26 and found 30 using a PPO-family method, and they tabulate network sizes: Luca 2.24M, palsystem 2.4M, Miwa 3.23M, Unown Gradiant 4.4M, Petit Canard about 5.58M, Rmy 7.8M, LumenLiquidity 10.7M, flg 10.8M. No code repository turned up. **Assessment:** the slides strengthen the case that specialisation, not capacity, bought the last points; but the depth-3 comparison is still one seed per arm, so the transition-feature gain is a direction rather than a measured effect.

### Unown Gradiant (Sim 3rd, Strategy 2nd): one policy, every deck, $110

[Unown Gradiant](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/team-unown-gradiant-solution-all-decks-on-hand) is a single author who worked about 25 days and bet against specialisation: one memoryless pointer-attention model (4 layers, 8 heads, width 256, about 4.4M parameters) that plays about 500 decks. Each card on the board becomes one token, and its rules text is embedded with OpenAI's text-embedding-3-large and reduced with PCA, so a rare card still arrives with a meaningful vector. Memory lives outside the network in an explicit **information tracker** (for example, deducing the prizes after a full deck search). The author chose no recurrent memory because it "usually makes RL training easier and less hyperparameter sensitive". The critic is an oracle too. A week of PyTorch on one RTX 4080 already reached 1100+ on the ladder; the environment and model were then ported to [PufferLib](https://github.com/PufferAI/PufferLib)'s C/CUDA backend for multi-GPU throughput.

![GPUs and stated cost per prize-winning team](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-10.webp)

The cost line is the most quoted of the competition: an 8x RTX 3090 node rented at about $1.10 an hour, about 17K steps per second, a 6B-step final run of four days for about $110, about $350 in all. The numbers agree: 96 hours at $1.10 is $106, and 17K steps per second for 96 hours is 5.9B steps. All the code was written with Claude models on one $100 subscription. Training was 98% self-play, uniform over decks, and 2% against a random opponent to touch cards outside the pool; a league against old checkpoints "showed little benefit and slowed training", because self-play yields useful rollouts from both seats and a frozen opponent from only one. New decks could enter mid-run and were learned within about 100M steps. The incident is the next most quoted: PufferLib's native Muon optimizer gave 1-D parameters "unbounded momentum steps without weight decay", and a run "collapsed after roughly 1B steps". KL and value-loss guards came afterwards.

Progress was measured against a fixed battery of six decks (Grimmsnarl, Garchomp, Alakazam, Festival Grounds, Dragapult, Crustle) piloted by an older 1.5B-step checkpoint. With one policy for every deck, the author could simulate round robins of the deck-versus-deck matrix against plausible ladder mixtures. An LLM harness proposed card swaps to close weaknesses found in the matrix, verified them in RL games and passed them past an adversarial reviewer LLM; it added 50 decks in the last week. The picks were Hydrapple ex (confident) and Crustle (against the Dragapult-heavy field, with Mist Energy blocking Phantom Dive's counters). Here is that arithmetic as a toy.

![Deck choice as a matchup matrix times a field mix, with Unown Gradiant's real miss against Luca](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-9.webp)

```python
# Illustrative toy of "pick the deck with your own policy as the judge".
# Not any team's code: a made-up 4x4 matchup matrix and two field forecasts.
decks = ["Dragapult", "Hydrapple", "Crustle", "Slowking"]
# win[i][j] = estimated win rate of deck i against deck j (self-play arena)
win = [[50, 45, 40, 55],
       [55, 50, 60, 35],
       [60, 40, 50, 45],
       [45, 65, 55, 50]]

def expected(mix):
    return {d: sum(w * m for w, m in zip(row, mix)) for d, row in zip(decks, win)}

for name, mix in [("forecast", [0.40, 0.25, 0.20, 0.15]),
                  ("Dragapult-heavy", [0.70, 0.10, 0.10, 0.10])]:
    ev = expected(mix)
    best = max(ev, key=ev.get)
    print(name, {d: round(v, 1) for d, v in ev.items()}, "->", best)

# Robust choice: the deck whose worst case over both forecasts is highest.
worst = {d: min(expected(m)[d] for m in ([0.40, 0.25, 0.20, 0.15],
                                         [0.70, 0.10, 0.10, 0.10])) for d in decks}
print("worst case", {d: round(v, 1) for d, v in worst.items()},
      "->", max(worst, key=worst.get))
```

```console
forecast {'Dragapult': 47.5, 'Hydrapple': 51.8, 'Crustle': 50.8, 'Slowking': 52.8} -> Slowking
Dragapult-heavy {'Dragapult': 49.0, 'Hydrapple': 53.0, 'Crustle': 55.5, 'Slowking': 48.5} -> Crustle
worst case {'Dragapult': 47.5, 'Hydrapple': 51.8, 'Crustle': 50.8, 'Slowking': 48.5} -> Hydrapple
```

The best deck flips with the forecast, and the safest pick is never the best in either one. A forecast can still miss against one opponent: Unown Gradiant's Hydrapple expected 48.4% against Luca and won 32.7%, while it beat several lower-ranked Dragapult pilots 65 to 67% against an expected 48 to 50%. One self-inflicted miss: doubting the newest checkpoints, the author submitted Crustle on a 4.5B-step checkpoint instead of the 5.8B-step one, and post-freeze analysis showed the newer one was better.

**Assessment.** This is the best cost-to-result ratio in the top ten, and the reason is design restraint: terminal reward only (prize shaping was tried and abandoned), no memory in the network, no league, defaults for most hyperparameters, and throughput from PufferLib. The generalist bet bought something Luca's specialists cannot do: a full deck-by-deck matrix from one model, which made deck choice a cheap calculation. It cost peak strength on any single deck, visible in the 32.7% against Luca. The failures are just as instructive. MCTS gains "vanished beyond 1B training steps". The tracker's blind spot (it missed known top-of-deck cards) weakened play for and against Slowking. And the Muon bug is the clearest lesson in the field that RL bugs can stay silent for a billion steps.

**Inside the repository.** The [code](https://github.com/dipamc/kaggle-ptcg-ai-battle/blob/a176778d99da74a44b495bf19299b4795faf12f2/README.md) is MIT-licensed and ships final weights, the C environment, the CUDA policy and a deck lab. Its [model notes](https://github.com/dipamc/kaggle-ptcg-ai-battle/blob/a176778d99da74a44b495bf19299b4795faf12f2/docs/model.md) give 4,465,812 parameters, of which 0.53M is the critic head and 0.49M an auxiliary head that predicts the opponent's hand and prized cards, so the part that plays is about 3.4M. Inputs are up to 160 tokens in 10,944 floats, the action space is 64 slots with slot 63 as STOP, and identical options are masked to one representative. The [training notes](https://github.com/dipamc/kaggle-ptcg-ai-battle/blob/a176778d99da74a44b495bf19299b4795faf12f2/docs/training.md) list Muon at learning rate 0.001 with cosine decay, horizon 64, replay ratio 1.0, clip 0.2, grad norm 1.5, entropy 0.01 and value coefficient 2.0, with γ = 1.0 and λ = 0.95. They also record that value loss rises by orders of magnitude about 10 epochs before KL moves, hence two separate vetoes.

One discrepancy: the same notes give a "rough" throughput of about 11K steps per second on eight 3090s, against the writeup's 17K. At 11K, the 5.48B steps of the last recorded measurement would take about 138 hours, or about $152 at $1.10, not $110. The writeup is the claim about the actual run; treat the $110 as the lower figure.

The [arena battery](https://github.com/dipamc/kaggle-ptcg-ai-battle/blob/a176778d99da74a44b495bf19299b4795faf12f2/battery/README.md) for the submitted Hydrapple deck is the only training curve any top team committed as numbers (mean over six anchors, 100 greedy games on each of two seeds per cell):

| Epoch | Mean win rate |
| --- | --- |
| 9,350 | 67.5% |
| 10,065 | 70.8% |
| 10,450 (5.48B steps) | 72.7% |

At epoch 10,450 it ranged from 98% against Garchomp and 81% against Crustle down to 48% against the Fezandipiti list. The repo names the anchor checkpoint as epoch 4,235 at 2.22B steps, where the writeup says 1.5B; I read both as "an older checkpoint". The run was still climbing at about two to three points per few hundred epochs, so it was stopped by budget, not convergence. The [deck-lab notes](https://github.com/dipamc/kaggle-ptcg-ai-battle/blob/a176778d99da74a44b495bf19299b4795faf12f2/docs/decklab.md) also give the acceptance bar the writeup only sketches: a proposed swap needs at least +0.05 on its targeted matchups with z ≥ 2.0 (200 games per opponent per arm), then must not lose on a 30-deck field.

The Muon bug is visible in the [fixed kernel](https://github.com/dipamc/kaggle-ptcg-ai-battle/blob/a176778d99da74a44b495bf19299b4795faf12f2/native/src/muon.cu#L79-L89) (MIT, excerpt):

```cpp
__global__ void muon_nesterov_ema(float* __restrict__ mb, precision_t* __restrict__ gc,
        const float* __restrict__ gate, float mu, int n) {
    if (gate != nullptr && *gate == 0.0f) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = to_float(gc[idx]);
        float m = mu * mb[idx] + (1.0f - mu) * g;
        mb[idx] = m;
        gc[idx] = from_float(g + m);
    }
}
```

The `gate` line is the KL and value-loss veto, written as a branch because multiplying a NaN gradient by zero still gives NaN. The update of `m` is an exponential average, so momentum stays at the scale of the gradient; the broken version summed raw momentum, which grows towards $1/(1-\mu)$, about 20 times the mean gradient at the betas used, on every one-dimensional parameter. LayerNorm gains drifted from 1.46 to 9.22 and then NaN, against 1.02 in a PyTorch control. The last line is the Nesterov-style step. The second useful excerpt is how one rollout row per game serves both seats, in the [advantage kernel](https://github.com/dipamc/kaggle-ptcg-ai-battle/blob/a176778d99da74a44b495bf19299b4795faf12f2/native/model/ptcg_model2.cu#L298-L310):

```cpp
    for (int t = T - 2; t >= 0; t--) {
        float seat_t = ob[(long)t * PT_OBS + PT_SEAT_COL_M];
        float seat_n = ob[(long)(t + 1) * PT_OBS + PT_SEAT_COL_M];
        float sign = seat_t == seat_n ? 1.f : -1.f;
        float s = sign * (1.f - dones[o + t + 1]);
        float imp = importance[o + t];
        float rho = imp < rho_clip ? imp : rho_clip;
        float cc = imp < c_clip ? imp : c_clip;
        float delta = rho * (rewards[o + t + 1] + gamma * values[o + t + 1] * s
                             - values[o + t]);
        lastlam = delta + gamma * lambda * cc * s * lastlam;
        adv[o + t] = lastlam;
    }
```

It reads which seat acted at `t` and `t+1` and flips the sign only when the seat changes (a turn holds many decisions, so players do not alternate every step). A finished game zeroes `s`, which cuts the bootstrap, and both the next value and the λ trace are multiplied by it. `rho` and `cc` are V-trace clips. **Assessment:** this is the piece to copy for any two-player self-play with variable turn length; a fixed alternate-every-step sign would silently corrupt every advantage. The [shipped agent](https://github.com/dipamc/kaggle-ptcg-ai-battle/blob/a176778d99da74a44b495bf19299b4795faf12f2/submission/main.py) is plain greedy argmax with a random legal move on any exception, and it stops calling the model below 30 seconds of clock.

### flg (4th in both): coverage decks and a triggered specialist

flg, the best RL agent of [Lux AI Season 2](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions), wrote "[4th] A Simple Learning Loop for a Complex Card Game" ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1782463123738)). The learning loop is synchronous PPO with the policy playing both seats, undiscounted +1/0/-1 reward, and a critic that predicts a loss/draw/win distribution trained with cross-entropy on [TD(λ)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) targets; when the acting player changes, values and advantages flip sign. Weights are smoothed by an EMA, and the EMA model replaces a retained champion only when it beats it, with a small KL penalty against the champion. The model reads 90 to 150 tokens per decision, about 55 of them from a deterministic tracker of known deck, prize and top-card facts and the revealed part of the opponent's list. Local evaluations use 5,000 matches with matched seeds.

![flg's coverage decks lifting one matchup, and a revealed card switching to a specialist](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-11.webp)

The distinctive technique is **coverage decks**. The 2,200 tournament lists covered only 464 of the 1,267 most-used cards, so flg added 381 decks containing the rest. To test it they trained an opponent on Mega Dragonite ex, an archetype absent from training; about 100M samples without coverage decks reached 76% against it, 81M samples with them reached 88%, and the coverage run also stopped making pointless Boss's Orders switches. A second experiment asked whether experience elsewhere helps a matchup you already practise. Focused policies held up despite far less data (against N's Zoroark 52.1% focused versus 56.0% broad; Slowking and Alakazam near even), and longer pretraining before an Alakazam-mirror fine-tune gave only an early lead that converged away. In flg's words, "experience in the matchup itself matters much more than the total training budget".

Against Slowking the policy won "about 20%" when piloting it, because the deck's plan (put Kyurem on top with Academy at Night, then copy Trifrost with Seek Inspiration) is never found by random exploration, so Dragapult only ever met a weak Slowking. A two-epoch behaviour-cloning pass on about 1,000 replays demonstrated the sequence, and a Dragapult-versus-Slowking specialist trained from there takes over permanently once a Slowking-line card plus supporting evidence is revealed. Compute: "four weeks using mostly eight RTX5090s", 16B samples (12B Dragapult). Decks were chosen by successive halving over about 3,400 lists plus rule-generated flex-slot variants; both entries were the same Dragapult list with four Crushing Hammers.

**Assessment.** flg's experiments are the most controlled in the field, and their conclusion cuts against "more compute fixes everything": coverage of the opponent's cards beat raw sample count, and matchup practice beat general practice. The trade-off is visible in the result. flg was fourth by final rank but second by mean Bradley-Terry rating and mean hourly rank, and its stated weakness, Ogerpon/Meganium, was a common matchup that got little training. The Slowking fix is the general recipe for sparse combos in RL: a few demonstrations to show the path, then RL to refine it.

**More from the writeup's tables, and Tokyo.** I found no code, site or talk from flg. The writeup's own tables do show a 10.8M-parameter network (4 layers, width 384), and a deck-variant study that is the nearest thing to a card ablation in the field. Each column swaps a package into the submitted list; numbers are percentage-point changes in win rate.

| Matchup (submitted) | +Chi-Yu | +Shaymin | +Dudunsparce ex |
| --- | --- | --- | --- |
| Crustle (31%) | +18.4 | -4.0 | +16.6 |
| Slowking (68%) | -2.0 | +12.6 | -0.9 |
| Dragapult (58%) | -1.4 | -2.6 | -4.0 |
| Ogerpon / Meganium (57%) | -4.6 | -4.3 | -3.6 |
| Alakazam (63%) | -7.1 | -6.8 | -7.2 |
| Other (66%) | -2.5 | -2.0 | +0.9 |
| Whole mix (59.2%) | -0.6 | -0.9 | -1.2 |

![flg's three card packages, each fixing one matchup and costing the others](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-26.webp)

Each package buys one matchup and pays everywhere else, so all three lose slightly on the mix. **Assessment:** a tech card is a bet on the field, not an improvement; Luca carried the Chi-Yu version and met a field where it paid. In Tokyo flg changed deck completely, to a "basic box" toolbox around Teal Mask Ogerpon ex, and switched between eight models according to the [broadcast](https://www.youtube.com/watch?v=LDFkMyIntV8) subtitles. In flg's words there, the aim was to "make people play something that they are not prepared for". It beat Luca 2-1 and then lost the semifinal 0-2.

### Petit Canard (Sim 5th, Strategy 8th): search that respects hidden cards

[Petit Canard](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787069823045) is the strongest case for search in the top ten, and the clearest writer about why the game is hard: branching is small (about six options) and the horizon short, but "every evaluation scores a belief, not a position". The data are lopsided: Marnie's Grimmsnarl is 35% of all replay seats, and only 205 of 1,267 cards appear in at least 1% of decklists. Archetypes are defined as lists within one Pokémon-name change. Cards outside the pool share an `UNKNOWN` embedding, and 1% of known cards are masked to it in training, so the agent learns to act against cards it cannot identify.

Training: behaviour cloning for 100,000 gradient steps, then an [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z)-style league (main agent, main exploiter, and a league exploiter that was "probably unnecessary"). GAE λ = 0.95 was chosen because at about 10.8 decisions per turn it spans this turn and the opponent's reply; it beat λ = 1.0 in every matched comparison. A Slowking specialist forked from the generalist went from 47.6% to 72.1%; four other archetypes gained 4.6 to 7.0 points. Twelve opponent specialists forked from the Slowking expert added only 3.5 points on average. Every stage plateaued early (cloning at about 100k steps, league at 2M games, deck fine-tune at 500k, opponent fine-tune at 200k), and the whole pipeline cost "around $70".

![Gumbel search where each simulation samples a different opponent hand](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-15.webp)

At test time it runs **Gumbel MCTS** ([mctx](https://github.com/google-deepmind/mctx); [Danihelka et al., 2022](https://openreview.net/forum?id=bERaNdoegnO)), chosen over PUCT because PUCT uses visit counts both as an exploration bonus and as the improved policy. Three fixes make it work with hidden cards. Evaluate only at your own decisions, because V(us) is not -V(them) when both hands may be weak, and negation made search love "end turn". Restart every simulation at the root and stop at the start of your next turn, because one turn can be 1 ply or 30. And give each simulation a fresh world, filling the opponent's unseen deck from the nearest replay decklist by Jaccard similarity. It bought "+6.4 percentage points (0.71 → 0.77)", where the rounded endpoints differ by 6, so the 6.4 must come from unrounded values. An AlphaZero-style search training loop in the first half of the competition reached only "~20% against public 850-Elo bots".

**Assessment.** The 6.4 points from search is the largest inference-time gain anyone reported, and it came from treating hidden information honestly rather than from a bigger tree: many cheap worlds beat one deep guess. It is also cheap to adopt for anyone with a policy network and an engine. The weaker part was deck choice. Slowking had the best human record (82.7% over 75 games) and the best fine-tuned result, but conceded Alakazam at 19.2%, and the author's own regret is fine-tuning against a field piloted by the mediocre generalist. Petit Canard went on to reach the Second Round final (section 9) with a Dragapult list, so the recipe has held up.

### KawattaTaido (6th in both): a Bayesian guess and twenty policies

"Seek Inspiration, Not Imitation" ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787373273295)) has the smallest network in the top ten, 0.73M parameters, and the most explicit model of the hidden hand. Every card on the board is a token combining its id, an 87-dimensional effect tag extracted from the simulator and its state, and a pointer head scores each legal action by gathering the tokens it touches. Training is self-play PPO with no imitation, ±1 per game plus ±0.1 per prize, the winner credited with the loser's remaining prizes so shaping never contradicts the result.

**Hidden hand.** Layer 1 is a posterior over the opponent's archetype: prior from ladder game counts, evidence from the most copies of each card seen at once (a lower bound, so "absence is never evidence"), likelihood with Dirichlet shrinkage. Layer 2 spreads expected copies over hand, deck and prizes and takes negative evidence from actions ("could have used it, did not") via a small MLP fitted on 4.5M ladder rows. Top-1 archetype accuracy is "99% by the second turn", and feeding the estimate in gave +4.9 points (95% interval +2.7 to +7.1, 2,000 games).

![An archetype posterior sharpening over two turns, then loading a matchup policy](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-13.webp)

**Twenty policies.** Stage 1 trains one policy per archetype in self-play; Stage 2 fine-tunes each submitted deck against each opponent archetype's real lists, so 18 to 20 policies per deck cover 32 archetypes. Until the posterior is confident, two or three decisions in, the agent acts on the posterior-weighted average of all policies. Switching was worth "+12 to +14 pt", replicated twice. Adding an opponent was cheap: Sylveon appeared in five ladder decks on August 15, and a policy trained on deadline day won at least 80% of later games against it (n = 20 and 19).

![The same 60 cards following a different plan against each opponent archetype](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-21.webp)

The plan really does change: across 2,775 ladder games the Dragapult deck builds its Dusknoir line in 97% of games against Crustle and 15% against Slowking. Other tested ideas: an AND/OR mate search was kept (+0.40 pt, always takes a forced win); value-head lookahead (+0.9 to +1.4, neutral) and full own-turn search (+1.8 ±1.6, with a retrained value falling to 38.8%) were rejected.

**Assessment.** KawattaTaido is the opposite bet to Luca on hidden information and it works too, which says the information itself matters more than how you encode it. The biggest single number here is policy switching (+12 to +14), well above the belief input (+4.9), and it depends on the belief being right by turn two. The cost is operational: 40 policies to train and route. The team's piloting-gain analysis is worth copying. Comparing ladder win rates with an arena that controls the matchup showed the Slowking deck at +4.9 points from play and the Dragapult deck at +0.8, so they knew which of their two results came from skill and which from the meta.

### LumenLiquidity (Sim 7th, Strategy 5th): a league of exploiters

The [7th-place writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/7th-place-solution-for-the-ptcg-ai-battle-challeng) ([code](https://github.com/Z3rox-dev/pokemon-tcg-7th-place-transformer-agent)) builds a deck-agnostic ~10.7M-parameter encoder-decoder transformer with a GRU belief core. The encoder reads the board as 38 tokens through eight layers; the decoder encodes each legal action and cross-attends to the board through eight more. Cards enter only as text: a frozen sentence embedding of the rules text plus effect atoms parsed offline by an LLM over a 72-type vocabulary, checked against the engine (0 of 986 base damages altered). There are no card-identity parameters, so the same network can pilot any list. Wiping the GRU memory changes 5.9% of 10,109 decisions, a direct measure of how much the agent remembers.

Training is V-trace with UPGO inside a PPO clip of 0.2, AdamW at 6e-5, a 51-bin distributional value head, and an auxiliary head that predicts what the engine logged after the chosen action. Only the very first network was cloned, from rule-based Dragapult and Mega Lucario agents; ladder-replay cloning was measured and dropped. The team's rule for bad play was "inputs instead of rules": find the quantity the policy cannot see and expose it. The knockout-distance feature alone gained 4.3 points (1,500 games per arm, z = 2.5), and every hand-written rule they tested cost up to 36 points. A depth-first lethal finder overrides the policy when it proves a win this turn, and, despite that rule, hand-written masks on clearly dominated actions are on by default in the shipped agent (the writeup admits the tension).

![LumenLiquidity's opponent sampling weight falling with win rate, retired at 76%](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-12.webp)

"72 frozen opponents" take 87% of games and the main's past checkpoints 13%. Opponents are drawn by prioritized fictitious self-play with weight `w = 0.15 + (1 - winrate)^2`, so a matchup the agent always loses is sampled about 7.7 times as often as one it always wins (1.15 against 0.15), and an opponent beaten 76% of the time is retired. For each meta archetype an **exploiter** copied the main's weights onto that archetype's deck; `meganium_ogerpon` went from 4.0% to 75.0% in 8 hours. 110 exploiters were trained, and three of them, submitted on their own, peaked in the public top 50. All on one RTX 4090: about 3.6 billion decisions in 35 million games. See [multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) for leagues.

**Assessment.** The exploiter league is the right tool when you cannot find your own holes: each exploiter is a cheap, targeted search for a losing matchup, and a deck-agnostic network makes it cheap because a copy learns a new deck in hours. On the ladder it held 51.3% against the top 23 and 88.5% below them, a flat profile with no fragile counters. Its limits were written up honestly. Text features did not transfer the consequence of a card: the agent attacked into Sylveon's Safeguard (immune to ex damage) for zero until it decked out, although it handled Crustle, which has the same ability text, because it had learned Crustle as a whole. Their own proposed fix is palsystem's: simulate each attack and expose the result.

**What the released code shows.** The [repository](https://github.com/Z3rox-dev/pokemon-tcg-7th-place-transformer-agent/blob/1dde9eca485bb2088913c855bf0164afd47998c5/README.md) (MIT) holds the inference code, the uploaded bundle and two first-round exploiters with weights; there is no training or league code, so V-trace, the sampling weights and the 72-opponent league cannot be checked from it. Its README adds one ablation: without the LLM-derived atom features (which cannot be rebuilt from the repo) the agent picks a different action on 405 of 2,556 recorded decisions, 15.8%. That is a decision-change rate, not a win rate, but it says the offline parsing is not decoration. A rollout search on Energy decisions is in the bundle and switched off; the authors read it at about 5 points above greedy, within noise, and note that an earlier turn-line search cost 303 ladder points.

The override is short ([lethal pick](https://github.com/Z3rox-dev/pokemon-tcg-7th-place-transformer-agent/blob/1dde9eca485bb2088913c855bf0164afd47998c5/funcnet4_agent.py#L318-L324), MIT):

```python
        idx = int(sc.argmax())
        overridden = False
        _keep_set = None
        try:
            _forced = _lethal_pick(o, actions)
            if _forced is not None:
                idx, overridden = int(_forced), True
```

The network's argmax is taken first, then a proven win replaces it outright. Otherwise the [mask branch](https://github.com/Z3rox-dev/pokemon-tcg-7th-place-transformer-agent/blob/1dde9eca485bb2088913c855bf0164afd47998c5/funcnet4_agent.py#L346-L355) takes over:

```python
                    _tag = "counter"
                else:
                    _keep, _tag = mask_dominated_main(o, actions, pre_ko=_pre_ko,
                                                      energy_slack=_ENERGY_SLACK)
                if _keep is not None:
                    _before = idx
                    idx = int(max(_keep, key=lambda k: float(sc[k])))
                    _keep_set = set(int(k) for k in _keep)
                    _mask_log(o, _tag, _before, idx, len(actions), len(_keep), _pre_ko)
        except Exception:
```

A rule returns the set of actions that are not obviously bad, and the network's best score inside that set is played; the change is logged. **Assessment:** filtering is a much safer way to add rules than choosing, because the policy still ranks everything that survives. It is consistent with their finding that rules which pick moves hurt.

### やる気元気ミワハルキ (Sim 8th, Strategy 7th): the engine on the GPU

The [8th-place writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/8th-place-solution-yaruki-genki-miwa-haruki) attacked throughput directly by porting the simulator, feature computation and inference to CUDA, so observations never cross between CPU and GPU.

![Games per second for the engine on CPU versus on one GPU, log scale](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-14.webp)

On one RTX 5090 with 8,192 environments, random play ran at 6,573.8 games per second against 58.72 on one CPU thread (112 times), the trained policy at 140.98 against 0.535 (264 times). End to end on eight RTX 5090s, collecting 40,960 games per update, PPO ran at 296.0 games/s against the current policy and 408.8 against past checkpoints. That paid for "approximately 273 million games" of generalist PPO after a behaviour-cloning start.

The 3.23M-parameter network encodes cards into a memory, then initialises each legal candidate from its source and target cards and passes candidates through three blocks of cross-attention to cards and relation-aware self-attention (two candidates that share a source card know it). The output separates **how many** from **which**: a count head predicts k, then an unordered set of size k is scored as the sum of its candidates' scores, and dynamic programming computes its exact normalised probability, so PPO never enumerates selection orders. Architecture choices were made by cloning 8,192 games of the team's own gold-range rule-based Dragapult agent and watching validation loss, and a PPO teacher was later distilled into the revised network with about 160,000 games.

Six specialists (Crustle, Slowking, Alakazam, the Dragapult mirror, Grass decks, Raging Bolt) plus the default make seven deployed policies, routed by revealed opponent cards. Targets came from fixed-opponent tests and replay reviews by teammate Miwa Haruki, a 2024 Champions League Kyoto Masters champion. The Slowking story shows why specialists need sparring partners: the generalist piloting Slowking won 9% against a fixed Dragapult, so self-play never met a strong Slowking. The team trained a Slowking policy first (28.3% to 78.3% against 10 rule-based agents), then trained Dragapult against it with the strongest Slowking's share stepped from 15% to 90%.

**Assessment.** The CUDA port is the most engineering-heavy idea in the top ten and the least transferable to a two-month competition: a 264x speed-up on policy rollouts is decisive, but only if you can afford to reimplement a card-game rules engine on a GPU. The count-plus-DP set head is the cleanest answer to multi-card choice in the field; whether it beats autoregressive picks is not tested. The most portable lesson is human: an expert reviewer turning replay losses into training targets found the Slowking gap that aggregate win rates hid.

**Budget, published afterwards, and the title.** Kohei Ozaki (smly) [states on his site](https://ho.lc/profile) that training the generalist took about 2,000 GPU hours and the specialists about 9,500 GPU hours in total, across "at least 20 different deck matchups". That is more than the seven deployed Simulation policies, so it presumably includes final-round work, though the page does not say. The team went on to [win the Second Round](https://prtimes.jp/main/html/rd/p/000000140.000023649.html). No public repository for the CUDA port or the agent turned up. **Assessment:** specialists took nearly five times the generalist's compute, the clearest published measure of what routing costs.

### Rmy (Sim 9th): probes and giant rollouts

[Rmy](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788435877208) ([code](https://github.com/YoInaOwO/pokemon-tcg-ai-battle-9th)) entered both slots with the same Ogerpon / Hydrapple ex list and weights. The 7.8M-parameter policy (five layers, width 384, 64 state tokens) reads 207 static features for each of 1,267 cards plus **engine probes** in the palsystem style: up to 64 candidates are tested in temporary engine states, following forced continuations and branching on coin flips, giving 28 outcome features (damage, knockouts, prize and hand changes, probability-weighted across branches, newly legal attacks). An archetype belief over 14 decks plus "other" and an oracle critic that sees the opponent's hand complete the design; the deployed policy runs in NumPy with no online search.

Training went in three stages. First, behaviour cloning on August 3 to 12 replays, winners weighted 1.0 and losers 0.3, then per-archetype fine-tunes. Second, a value-only fine-tune of both critics with the policy frozen. Third, PPO (γ = 0.997, λ = 0.95, clip 0.2, lr 1e-4) against an arena-weighted pool built from 148 distinct lists: 75% the top 40 lists, 10% mutated lists, 10% the four starter scripts, 5% mirrors. Prize shaping and a penalty for drifting from the cloned policy annealed to zero over eight updates.

![Rmy's rollout sizes and the drop in advantage noise](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-16.webp)

The surprise is the batch size. Raising decisions per update from 131k to 524k lifted the plateau, so Rmy jumped to 8.39M, sixteen times more, and mean absolute advantage fell from 0.35 to 0.16: big batches average out lucky openings in rare matchups. On 8x RTX 4090 the run took 57 updates in 56.3 hours and reached 83.3% training win rate at update 48, after 403 million decisions. On the ladder it scored 57.3% over 2,000 games, 53.5% (95% interval 51.2 to 55.8%) once games with a rating gap above 200 are dropped, and 71.6% (53 of 74) in mirrors against the identical list, the cleanest pilot-skill measure in any writeup. Determinized MCTS and a larger network did not help.

**Assessment.** The rollout size is the transferable finding: in a game where the deck draw dominates single outcomes, fewer, larger updates beat many noisy ones, and the halved advantage magnitude is direct evidence. Probes plus cloning made a strong policy in under three days of PPO. The deck was the ceiling: Espeon–Sylveon beat it 87.5% of the time (12.5% over 32 games), and the author's own regret is spending the whole budget on one deck with no time to train a second.

**What the repository adds.** [Rmy's repo](https://github.com/YoInaOwO/pokemon-tcg-ai-battle-9th/blob/b4b037c81de7cc1a91a27d1d7d9226a2dbe5ea35/reports) has the weights, configs and reports but no licence file, so what follows is paraphrase and pseudocode, not code. The weights file records 384 width, 5 layers, 6 heads and 7,790,431 parameters, initialised from the cloned `bc_base_v6`, trained on 51,650 decisions with 19,975 held out. The [final run script](https://github.com/YoInaOwO/pokemon-tcg-ai-battle-9th/blob/b4b037c81de7cc1a91a27d1d7d9226a2dbe5ea35/tools/run_ppo_hydra_15038_r8m.sh) notes 45 to 50 minutes to collect about 120k games per update, 13 minutes to train, and 150 to 200 GB of host RAM; the earlier run at 524,288 decisions planned 800 updates with a much slower anneal. The [training report](https://github.com/YoInaOwO/pokemon-tcg-ai-battle-9th/blob/b4b037c81de7cc1a91a27d1d7d9226a2dbe5ea35/reports/training_archetypes.json) gives rolling win rate per opponent archetype, first update to last:

![Rmy's win rate against each opponent archetype at the first and last update](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-25.webp)

The smallest gains are where the start was already high (Garchomp 82.7% to 97.0%). The largest are the bad matchups: Kangaskhan with Crustle 25.0% to 79.2%, Grookey-Dipplin 41.7% to 87.1%, Alakazam 21.4% to 60.3%. These are training-pool numbers against frozen scripted and cloned opponents, not ladder results.

The [probe](https://github.com/YoInaOwO/pokemon-tcg-ai-battle-9th/blob/b4b037c81de7cc1a91a27d1d7d9226a2dbe5ea35/ptcg_rl/fwd_features.py#L234-L277), in my pseudocode:

```console
expand(state after one candidate option):
    frontier = [(prob 1, state)]; leaves = []
    while frontier and fewer than 8 leaves and fewer than 24 engine steps:
        p, s = pop(frontier)
        if game over:                  add (p, s) to leaves
        elif s is a coin flip:         push both children with p/2
        elif s has no real choice:     step it, keep p
        else:                          add (p, s) to leaves   # a real decision
    treat what is left in the frontier as leaves
features = probability-weighted change from the root (damage, KO, prizes, hand),
           min and max damage, P(turn ends), P(win), P(lose), newly legal attacks
```

The two caps bound the cost of each option, branching only on coins keeps the numbers as true expectations, and every player choice is left to the policy. One detail the writeup omits: the probe does not guess the opponent. Their deck, hand and unknown prizes are filled with a filler Energy card under a fixed seed, so it is cheap and repeatable but blind to anything hidden. **Assessment:** that is a sensible cut for damage arithmetic and a real limit for anything that depends on the opponent's hand.

### Azat Akhtyamov (Sim 10th): imitate everyone, then specialise

[Azat Akhtyamov](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787057147099) started with imitation at scale. Replays from submissions after July 1 with at least 40 games and a win rate above 45% trained one network, with an **identity token** built from team and submission IDs telling it whose style to copy (removing it cost about 10% accuracy). The cloned agents then played a TrueSkill round robin, each with its own identity and deck, weak submissions' replays were dropped, and the model was retrained, a few times over. The final set was 9.9M decisions from 448 submissions of 67 teams.

![Azat Akhtyamov's win rate by training stage, chosen deck versus all decks](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-17.webp)

PPO then ran four stages on 8x RTX 5090, 98,304 decisions per GPU per cycle, γ = 0.999, λ = 0.9, AdamW plus Muon. Decks were mutated with a geometric number of random legal swaps (continue with 95% probability), 90% of decks mutated in stage 1 (1,000 cycles), 10% after. Stage 2 (1,500 cycles) froze the embeddings. Stage 3 (600 cycles) cut the pool from 313 to 176 decks, and Dragapult was chosen because it ranked first in a round robin of the top 20 players' decks while only fourth overall. In stage 4 (1,500 cycles) one seat always played Dragapult, so the model learned to play it and against it: 79.7% (51 of 64) with Dragapult against a fixed battery, while the all-deck figure slipped from 57.7% to 56.0%. The 4,600 cycles come to about 3.6B decisions by my arithmetic.

**Assessment.** The identity token is the transferable trick: imitating a crowd of different players without it averages their styles into a policy that plays like nobody, and the 10% accuracy drop measures that. Filtering by a tournament of the clones is a clean way to rank demonstrators you cannot otherwise score. The stage table shows the cost of specialising honestly: Dragapult went from 60.9% to 79.7% while everything else slipped a little. The weak point is evaluation: 64 games for the chosen deck is ±12 points at 95%, so the 79.7% is a direction, not a measurement, which the author says himself.

## 6. The technique matrix

![Technique matrix of the Simulation top 10 against nine techniques](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-18.webp)

All ten of the top ten published, so the matrix has no blank columns, only "?" cells where a writeup is silent. PPO-style self-play is in all ten. Scoring each legal option and some form of deck or matchup specialist appear in eight; an explicit tracker or belief over hidden cards in seven. The real disagreements are three rows: imitation warm start (six yes, three explicit no, including second-prize Unown Gradiant), simulated option outcomes as features (palsystem, KawattaTaido, Rmy) and search at inference (only Petit Canard, KawattaTaido and LumenLiquidity, all narrow). Here is my assessment of each row.

- **Self-play PPO.** It works because the reward is a clean win or loss and the engine is cheap to batch. It carries most of the gain everywhere; the variation is in what surrounds it.
- **Pointer scoring of legal options.** The engine enumerates options, so scoring them avoids wasted capacity on illegal moves and handles new cards for free. It is cheap, universal and transfers to any environment with a variable action list.
- **Oracle critic.** It works by lowering advantage variance in a high-luck game. No team ablated it, but it costs one extra input to a network that is never shipped. Default yes.
- **Tracker or belief.** Facts-only (Luca, Unown Gradiant, flg) and Bayesian (KawattaTaido, Rmy) both reached the top ten. The measured value of the Bayesian version is +4.9 points as an input and much more as a router for matchup policies.
- **Specialists and routing.** It is the largest measured gain in the field (KawattaTaido's +12 to +14, Luca's worst matchup 13.3% to 43.4%, Petit Canard's +24.5 on Slowking). The cost is more models and a trigger that must be right early.
- **Imitation warm start.** It is useful where exploration cannot find a combo (flg's Slowking pass, Miwa's rule-based teacher), and unnecessary when throughput is high (Luca and palsystem trained from scratch). It is a shortcut, not a requirement.
- **Simulated option outcomes.** The network gets consequences instead of having to learn them. The gain is small but positive (palsystem +1.3 at peak, LumenLiquidity +4.3 for one feature), and the idea generalises well.
- **Search at inference.** Only a world-sampling search paid (+6.4). Single-world or value-based search was neutral or worse for five teams.

## 7. Every other writeup

Kaggle's API lists **937 published Strategy reports** (the hosts counted 942 submitted), too many for a sentence each, so I grouped them by title and subtitle keywords, which undercounts. **Decks** named in 220 titles: Lucario 44, Grimmsnarl 43, Alakazam 35, Dragapult 33, Crustle 13, Ogerpon 11, Archaludon 10, Lopunny 8, Kangaskhan 7, Froslass 6, Slowking 5, the rest 4 or fewer. **Approaches** named in 585: search 256 (MCTS or ISMCTS in 85), rules 223, RL 191 (PPO in 102), deck building 113, imitation about 80, LLM 34, evolutionary 20. The long tail liked Lucario and Grimmsnarl; the top eight played Dragapult, Slowking, Crustle and Hydrapple. All are on the [writeups tab](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups). The hosts also named unpaid Strategy places 9 to 20 in the [winners announcement](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/discussion/742692), in order: e-toppo + kurupical, Preferred 213tubo, James Cox & Henry Chao, @kdcyberdude, LiamK, Klein Houmani, nasuo445, Majkel1337, ntumlnoob, perrodawn, Oshbocker, goonew. Below: the Strategy reports I examined and all 20 solutions in the Simulation forum, by approach; every rank in parentheses is the Simulation rank.

![Approaches named across 937 reports beside the eight prize winners, all self-play RL](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-3.webp)

Search and rules were each named more often than RL across the field. The money went to one family anyway.

**Self-play RL, generalist to specialist.** [Majkel1337](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788197347997) (12th), [Klein Houmani](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1789104797937) (18th), [goonew](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1789312296888) (17th, complementary decks), [perrodawn](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788440804579) (26th, eight small policies), [Kh0a](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787045836681) (38th, "Perfect Memory PPO"), [motono0223](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/a-multi-deck-league-built-from-the-top-meta) (71st, multi-deck league). In the forum, the [15th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/15th-place-solution) (7.5M recurrent actor-critic, population self-play), the [20th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/20th-place-learning-to-play-pokmon-tcg) (25M transformer, contrastive pretraining, 32 deck-cluster specialists) and the [27th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/738158) (multi-deck to single-deck curriculum).

**Imitation, then RL.** Preferred 213tubo's [14th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/735867), the [24th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/24th-solution-a-population-based-rl-ecosystem) (a GBDT teacher distilled into a ~1M transformer, then population PPO), the [313th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/736121) (BC, RL, then MCTS), the [492nd](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/492nd-place-solution-2-steps-learning-bc-then-rl) and the [589th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/bronze-medal-solution-589th-place) (a Lopunny specialist tuned against Lucario).

**Imitation only.** [MTamago](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/MTamago) (56th) and the [63rd](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/63rd-place-solution) ("Gotta Clone 'Em All"); in the forum the [59th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/59th-place-solution-for-the-ptcg-ai-battle), the [66th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/whos-that-pokepilot) (1.92M net, 29M decisions, one A100), the [111th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/crustle-bc-solution) (1,377 matches, 83% top-1), the [125th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/125th-place-solution-imitation-learning) and the [191st](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/imitation-learning-for-deck-312).

**Search.** [matsurih](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1783466266858) (43rd, "Search Where the Policy Hesitates"), [No Free MIST Energy](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1781689900280) (45th, belief-aware ISMCTS), [James Cox & Henry Chao](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788899222020) (16th, playing "like a human" over grouped high-level actions), [stardom](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1789281756900) (44th).

**Rules, retrieval and hybrids.** [nasuo445](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788526636413) (28th, Slowking generate-and-command), [ShumpeiNomura](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1786077258706) (72nd, backward planning), the [70th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/a-rational-and-explainable-top-alakazam-agent) (explainable Alakazam), [Mew World Order](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788280148225) (84th). In the forum: the [92nd](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/92ndcompression-not-accumulation) (rules plus light search), the [183rd](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/catboost-rules-hybrid-agent) (CatBoost ranker, 20 minutes on 4 vCPU), the [229th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/team-magist-solution) (a Go-style pattern database), the [267th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/740841), the [369th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/369th-place-solution-conservative-ogerpon-with-co) (rules overridden only when two rankers agree), the [379th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/379thpublic-state-transaction-graph-for-pokemon) and the [1611th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/741120) (a 78-experiment ledger).

**Deck-first and other angles.** [e-toppo + kurupical](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787475504077) (11th, "Betting on Decks We Could Measure"), [@kdcyberdude](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/building-a-competitive-pokemon-tcg-agent) (19th, "Policy × Deck"), [Lunariz](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/improve-learning-deck-edits-and-play-policies-tog) (42nd, learned deck edits), [LiamK](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/liamk-ptcg-strategy-writeup) (13th), [ntumlnoob](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1786964926109) (15th), [Oshbocker](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/chaos-rising-tides) (23rd), the [24th's Strategy report](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/learn-adapt-explain-population-based-ai-system) and [bono](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1786002125496) (35th, transfer learning).

The 267th's rule bot scored anywhere from 687 to 855 with the same unchanged tarball: one rating is a noisy measurement, which is why Luca wanted 500 games per opponent.

### Public code below the top ten

Four repositories and one retrospective from lower ranks report measurements that no top team published.

- **Network versus search.** [marcmaldonadolorca](https://github.com/marcmaldonadolorca/pokemon-tcg-battle-agent) (MIT, 1,328th) ablated a rule-free agent against its previous version, 2,000 games per arm:

| Arm | Win rate |
| --- | --- |
| Network alone | 72.4% |
| Search alone | 70.9% |
| Network and search | 85.9% |

  Each arm is good to about ±2 points at 95%, so the 13.5 points from combining them is real, for a weak baseline. It does not contradict Luca: search adds most when the policy is weak.
- **A large generalist.** [Majkel1337](https://github.com/Michal1337/pkmn-kaggle) (12th; no licence, so paraphrased) trained about 20M parameters for about 11B steps at up to 16.5k steps per second on four H200s, then 3B more per submitted deck, with γ = 0.997, λ = 0.95 and the learning rate stepped from 1e-4 down to 2.5e-5. The teacher network in its KL term is replaced only when the learner beats it at a set win rate (0.53). Eight times Luca's parameters finished 212 points behind, which fits the post's reading that size was not the limit.
- **Ladder noise.** [MaliciousMusic](https://github.com/MaliciousMusic/pokemon-tcg-ai-battle) (MIT, 160th; 0.55M parameters, imitation only) submitted the same archive 13 times and scored 723.8 to 977.3, a standard deviation of 91.3. Seeding and pairing its local arena cut variance 3.28 times.
- **The same noise, again.** A [university lab team](https://github.com/pokemon-ai-challenge/pokemon-tcg-ai-battle) (365th) measured a median swing of 173 points between identical submissions.
- **Merging identical options.** A [retrospective from the 56th-placed team](https://zenn.dev/retrieva_tech/articles/8a1fa7ae2e28ee) (Japanese) reports that merging indistinguishable options, 18.2% of decisions, raised imitation accuracy from 62.2% to 74.9%, and that lethal search worth +6.3 points shrank to about 2 once better features were in.

## 8. What did not work

Each failure below was reported by at least one top-ten team; the assessment is mine.

- **Search at inference, mostly.** Luca: search "during training and inference. Neither sufficiently benefited." Unown Gradiant's MCTS gains "vanished beyond 1B training steps"; palsystem's critic re-ranking and beam search were slower and did not consistently help; Rmy's determinized MCTS found nothing; KawattaTaido's value lookahead was neutral (+0.9 to +1.4). Why: with hidden prizes and hands, a tree built on one sampled world plans as if the guess were true, and a strong policy already captures most of what a shallow search could add. **Assessment:** the three teams that kept search kept something narrow (a lethal finder, a mate search) or rebuilt it for hidden information (Petit Canard's many-world Gumbel search, +6.4). Search is not dead here; naive search is.
- **End-to-end deck building.** Luca's builder produced "a deck with no Energy cards" that won by deck-out until opponents adapted, textbook [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law). Unown Gradiant's value-iteration and genetic deck builders failed too, and "hypothetical draws" scored with the value function favoured illegal or useless combinations. Why: a deck optimised against the current, weak training opponents exploits their weaknesses rather than the game. **Assessment:** every top team chose decks by human-curated lists plus measured matchups; LLM proposals verified by self-play (Unown Gradiant) were the only automated builder that added decks.
- **Simulator bugs.** Luca's Chi-Yu and Jamming Tower combo benefited from a knockout-timing discrepancy that a member of the Miwa team had [reported](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/735766) and the host confirmed; the implemented behaviour stood for the competition, and the winning deck used it. **Assessment:** any RL agent will find engine bugs before you do; if a matchup jumps for no obvious reason, check the engine, and ask the host how it will be ruled.
- **Shaping and size.** Unown Gradiant's prize-card reward shaping did not help, and they think 1.8M parameters "may have been sufficient"; LumenLiquidity's 5.7x wider network lost on the same time budget, and hand-written rules on top cost "up to 36 points"; Rmy's larger network did not help either. Why: the winner's network was 2.24M parameters and the 0.73M KawattaTaido model made the top six, so capacity was not the bottleneck; experience per matchup was. **Assessment:** spend the budget on games, not parameters. Small shaping that never contradicts the result (KawattaTaido's ±0.1 per prize) is harmless, but nobody showed it helped.
- **Leagues are not free.** Unown Gradiant's league slowed training because a frozen opponent yields rollouts from one seat instead of two; Petit Canard's league exploiter was "probably unnecessary". **Assessment:** in this game the rock-paper-scissors lives in the decks, so a broad deck pool supplies the diversity a league would. LumenLiquidity's targeted exploiters, one per archetype, are the version that paid.
- **Local evaluation overestimates.** palsystem measured a rank correlation of only 0.30 between local and public results across 898 deck pairings and about 14,500 games, and Unown Gradiant's predicted 48.4% against Luca came out at 32.7%. Why: your arena pilots both decks with your own policy, and the ladder does not. **Assessment:** an arena ranks matchups roughly and is still the best tool available, as long as you treat its numbers as ordinal and re-check them against ladder replays.

## 9. The Tokyo final and the Playground

The Strategy top 8 qualified for an in-person **Second Round** in Tokyo: best of three with one deck and codebase, earlier games' logs available, and 30 minutes of thinking per game on an H100 80 GB ([format](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/732331), [card list](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/739417)). The [official site](https://ptcg-abc.pokemon.co.jp/?lang=en) lists $50,000 for the winner and $30,000 for the runner-up. It was broadcast on December 18, with humans moving real cards as the agents chose ([video](https://www.youtube.com/watch?v=LDFkMyIntV8), Japanese).

**Miwa Haruki won, 2-1 over Petit Canard.** The champion is confirmed by a team member's [employer press release](https://prtimes.jp/main/html/rd/p/000000140.000023649.html); the bracket and match details below come from a [fan blog's report of the broadcast](https://note.com/pokebros/n/n4df077ef4b15), and I found no text announcement from the organisers.

![Second Round bracket ending with Miwa Haruki beating Petit Canard two games to one](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-22.webp)

The Simulation winner went out first: flg beat Luca 2-1. The fan report lists K-Tribe as the eighth quarterfinalist where the hosts' Strategy top 8 has palsystem, and I could not establish how the two relate. The final was a Dragapult ex mirror, Miwa with Blaziken ex and Petit Canard without it but with Crushing Hammer. In game 3 Petit Canard's agent discarded two Judge to pay for an Ultra Ball, after which the broadcast's evaluator, which sees hidden cards, showed it at 1% to win. Luca brought Dragapult ex with Blaziken ex too, a different list from the Simulation entries.

**Assessment.** A best-of-three between strong agents is close to a coin toss, so read the bracket as an event, not a ranking. It does show two things the ladder could not: finalists changed decks for a smaller, known field, and a single resource decision by a strong agent could still lose a game.

The [Playground](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground) is **still open** until January 8, 2027, for merchandise. Every episode is best-of-three, the 10 minutes cover the whole match ([host](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground/discussion/744201)), the card set is updated, and a Bradley-Terry tournament decides the final order. On December 31 the live ratings were led by pengurei (1350.3), knshnb (1318.7) and Miwa's second version (1248.9), with Petit Canard tenth (1208.3); these move daily. Best-of-three with logs rewards what the tracker and Bayesian designs built: learning the opponent's deck in game 1.

## 10. Lessons, and what to do in the next game like this

1. **Let the critic see what the actor cannot.** A training-only oracle critic (palsystem, Unown Gradiant) cuts advantage noise at no cost to the submission.
2. **Train broad, specialise, then route.** Luca's stages, palsystem's specialist and the matchup policies of flg, KawattaTaido, Petit Canard and Miwa share one shape: a generalist, specialists for your deck and worst matchups, and a switch triggered by revealed cards.
3. **Pick the deck with your own policy as judge,** against a measured field, re-measured until the deadline, with hundreds of games per pairing.
4. **Throughput is the budget.** Batched C++, PufferLib and a CUDA engine bought the games that the ranking rewards.
5. **Cover the cards you rarely see,** with coverage decks or text-embedded cards.
6. **Guard long runs.** An optimizer bug surfaced after 1B steps; KL and value-loss alarms are cheap.

**If you enter a game like this:** write down the information sets before the network (seen, deducible, guessed), batch the simulator before training anything, build a local arena with a fixed opponent battery on day one, and refresh a matchup matrix of your candidate decks from ladder replays every week. For background, read [MuZero](/blog/machine-learning/reinforcement-learning/muzero-mastering-games-without-rules) on search and [Nash equilibria for multi-agent RL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl) on why non-transitive matchups make "the best deck" a moving target. The next posts in this wave cover [*Kaggriculture*](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions) and [*Imitation learning from replays*](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays).

## References

Ranks, ratings, team counts and dates come from Kaggle's API, the leaderboards and the host posts below; technique details come from each team's own writeup, repository or slides.

**Competition**

- [Simulation overview](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/overview)
- [Simulation evaluation](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/overview/evaluation)
- [Simulation leaderboard](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/leaderboard)
- [Host recap](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/738791)
- [Game engine source code](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/717141)
- [Second Round format](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/732331)
- [Second Round card list](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/739417)
- [Strategy overview](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/overview)
- [Strategy writeups tab](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups)
- [Strategy winners announcement](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/discussion/742692)
- [Playground](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground)
- [Playground match timing](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground/discussion/744201)
- [Official PTCG AI Battle Challenge site](https://ptcg-abc.pokemon.co.jp/?lang=en)
- [Engine timing bug report](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/735766)
- [Second Round broadcast](https://www.youtube.com/watch?v=LDFkMyIntV8)
- [Second Round report (fan blog)](https://note.com/pokebros/n/n4df077ef4b15)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st (Sim) | Luca | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000) | [code](https://github.com/yijieyuan/kaggle-pokemon-tcg) | [site](https://yijiey.com/projects/kaggle-pokemon-tcg/) |
| 2nd (Sim) | palsystem | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788449799640) |  | [slides](https://speakerdeck.com/ebinan92/2-kurai-kaihou-furikaeri) |
| 3rd (Sim) | Unown Gradiant | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/team-unown-gradiant-solution-all-decks-on-hand) | [code](https://github.com/dipamc/kaggle-ptcg-ai-battle) |  |
| 4th (Sim) | flg | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1782463123738) |  |  |
| 5th (Sim) | Petit Canard | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787069823045) |  |  |
| 6th (Sim) | KawattaTaido | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787373273295) |  |  |
| 7th (Sim) | LumenLiquidity | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/7th-place-solution-for-the-ptcg-ai-battle-challeng) | [code](https://github.com/Z3rox-dev/pokemon-tcg-7th-place-transformer-agent) |  |
| 8th (Sim) | やる気元気ミワハルキ | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/8th-place-solution-yaruki-genki-miwa-haruki) |  | [site](https://ho.lc/profile) · [press release](https://prtimes.jp/main/html/rd/p/000000140.000023649.html) |
| 9th (Sim) | Rmy | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788435877208) | [code](https://github.com/YoInaOwO/pokemon-tcg-ai-battle-9th) |  |
| 10th (Sim) | Azat Akhtyamov | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787057147099) |  |  |
| 11th (Sim) | e-toppo + kurupical | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787475504077) |  |  |
| 12th (Sim) | Majkel1337 | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788197347997) | [code](https://github.com/Michal1337/pkmn-kaggle) |  |
| 13th (Sim) | LiamK | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/liamk-ptcg-strategy-writeup) |  |  |
| 15th (Sim) | ntumlnoob | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1786964926109) |  |  |
| 16th (Sim) | James Cox & Henry Chao | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788899222020) |  |  |
| 17th (Sim) | goonew | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1789312296888) |  |  |
| 18th (Sim) | Klein Houmani | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1789104797937) |  |  |
| 19th (Sim) | @kdcyberdude | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/building-a-competitive-pokemon-tcg-agent) |  |  |
| 23rd (Sim) | Oshbocker | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/chaos-rising-tides) |  |  |
| 24th (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/learn-adapt-explain-population-based-ai-system) |  |  |
| 26th (Sim) | perrodawn | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788440804579) |  |  |
| 28th (Sim) | nasuo445 | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788526636413) |  |  |
| 35th (Sim) | bono | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1786002125496) |  |  |
| 38th (Sim) | Kh0a | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787045836681) |  |  |
| 42nd (Sim) | Lunariz | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/improve-learning-deck-edits-and-play-policies-tog) |  |  |
| 43rd (Sim) | matsurih | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1783466266858) |  |  |
| 44th (Sim) | stardom | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1789281756900) |  |  |
| 45th (Sim) | No Free MIST Energy | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1781689900280) |  |  |
| 56th (Sim) | MTamago | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/MTamago) |  |  |
| 63rd (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/63rd-place-solution) |  |  |
| 70th (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/a-rational-and-explainable-top-alakazam-agent) |  |  |
| 71st (Sim) | motono0223 | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/a-multi-deck-league-built-from-the-top-meta) |  |  |
| 72nd (Sim) | ShumpeiNomura | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1786077258706) |  |  |
| 84th (Sim) | Mew World Order | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788280148225) |  |  |
| 14th (Sim) | Preferred 213tubo | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/735867) |  |  |
| 15th (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/15th-place-solution) |  |  |
| 20th (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/20th-place-learning-to-play-pokmon-tcg) |  |  |
| 24th (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/24th-solution-a-population-based-rl-ecosystem) |  |  |
| 27th (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/738158) |  |  |
| 59th (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/59th-place-solution-for-the-ptcg-ai-battle) |  |  |
| 66th (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/whos-that-pokepilot) |  |  |
| 92nd (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/92ndcompression-not-accumulation) |  |  |
| 111th (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/crustle-bc-solution) |  |  |
| 125th (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/125th-place-solution-imitation-learning) |  |  |
| 183rd (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/catboost-rules-hybrid-agent) |  |  |
| 191st (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/imitation-learning-for-deck-312) |  |  |
| 229th (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/team-magist-solution) |  |  |
| 267th (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/740841) |  |  |
| 313th (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/736121) |  |  |
| 369th (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/369th-place-solution-conservative-ogerpon-with-co) |  |  |
| 379th (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/379thpublic-state-transaction-graph-for-pokemon) |  |  |
| 492nd (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/492nd-place-solution-2-steps-learning-bc-then-rl) |  |  |
| 589th (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/bronze-medal-solution-589th-place) |  |  |
| 1611th (Sim) | unnamed | [discussion](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/741120) |  |  |

**Code and earlier work**

- [Luca's README](https://github.com/yijieyuan/kaggle-pokemon-tcg/blob/3264e3fcca75ad00a99163f9b14616acb7ddb14f/README.md)
- [Luca's feature and deck spreadsheets](https://github.com/yijieyuan/kaggle-pokemon-tcg/tree/main/strategy-track/supplements)
- [Luca's token limits](https://github.com/yijieyuan/kaggle-pokemon-tcg/blob/main/strategy-track/figs/tab05_token_limits.svg)
- [Luca's training history](https://github.com/yijieyuan/kaggle-pokemon-tcg/blob/main/strategy-track/figs/tab15_training_history.svg)
- [Luca's head-to-head, first submission](https://github.com/yijieyuan/kaggle-pokemon-tcg/blob/main/strategy-track/figs/tab18_head_to_head.svg)
- [Luca's head-to-head, second submission](https://github.com/yijieyuan/kaggle-pokemon-tcg/blob/main/strategy-track/figs/tab19_head_to_head.svg)
- [Unown Gradiant README](https://github.com/dipamc/kaggle-ptcg-ai-battle/blob/a176778d99da74a44b495bf19299b4795faf12f2/README.md)
- [Unown Gradiant model notes](https://github.com/dipamc/kaggle-ptcg-ai-battle/blob/a176778d99da74a44b495bf19299b4795faf12f2/docs/model.md)
- [Unown Gradiant training notes](https://github.com/dipamc/kaggle-ptcg-ai-battle/blob/a176778d99da74a44b495bf19299b4795faf12f2/docs/training.md)
- [Unown Gradiant arena battery](https://github.com/dipamc/kaggle-ptcg-ai-battle/blob/a176778d99da74a44b495bf19299b4795faf12f2/battery/README.md)
- [Unown Gradiant deck lab](https://github.com/dipamc/kaggle-ptcg-ai-battle/blob/a176778d99da74a44b495bf19299b4795faf12f2/docs/decklab.md)
- [Unown Gradiant Muon kernel](https://github.com/dipamc/kaggle-ptcg-ai-battle/blob/a176778d99da74a44b495bf19299b4795faf12f2/native/src/muon.cu#L79-L89)
- [Unown Gradiant advantage kernel](https://github.com/dipamc/kaggle-ptcg-ai-battle/blob/a176778d99da74a44b495bf19299b4795faf12f2/native/model/ptcg_model2.cu#L298-L310)
- [Unown Gradiant submission agent](https://github.com/dipamc/kaggle-ptcg-ai-battle/blob/a176778d99da74a44b495bf19299b4795faf12f2/submission/main.py)
- [LumenLiquidity README](https://github.com/Z3rox-dev/pokemon-tcg-7th-place-transformer-agent/blob/1dde9eca485bb2088913c855bf0164afd47998c5/README.md)
- [LumenLiquidity lethal override](https://github.com/Z3rox-dev/pokemon-tcg-7th-place-transformer-agent/blob/1dde9eca485bb2088913c855bf0164afd47998c5/funcnet4_agent.py#L318-L324)
- [LumenLiquidity action masks](https://github.com/Z3rox-dev/pokemon-tcg-7th-place-transformer-agent/blob/1dde9eca485bb2088913c855bf0164afd47998c5/funcnet4_agent.py#L346-L355)
- [Rmy reports](https://github.com/YoInaOwO/pokemon-tcg-ai-battle-9th/blob/b4b037c81de7cc1a91a27d1d7d9226a2dbe5ea35/reports)
- [Rmy final run script](https://github.com/YoInaOwO/pokemon-tcg-ai-battle-9th/blob/b4b037c81de7cc1a91a27d1d7d9226a2dbe5ea35/tools/run_ppo_hydra_15038_r8m.sh)
- [Rmy training report](https://github.com/YoInaOwO/pokemon-tcg-ai-battle-9th/blob/b4b037c81de7cc1a91a27d1d7d9226a2dbe5ea35/reports/training_archetypes.json)
- [Rmy engine probe](https://github.com/YoInaOwO/pokemon-tcg-ai-battle-9th/blob/b4b037c81de7cc1a91a27d1d7d9226a2dbe5ea35/ptcg_rl/fwd_features.py#L234-L277)
- [marcmaldonadolorca agent](https://github.com/marcmaldonadolorca/pokemon-tcg-battle-agent)
- [MaliciousMusic agent](https://github.com/MaliciousMusic/pokemon-tcg-ai-battle)
- [University lab agent](https://github.com/pokemon-ai-challenge/pokemon-tcg-ai-battle)
- [56th-place retrospective](https://zenn.dev/retrieva_tech/articles/8a1fa7ae2e28ee)
- [cabt environment spec](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/cabt/cabt.json)
- [PufferLib](https://github.com/PufferAI/PufferLib)
- [mctx](https://github.com/google-deepmind/mctx)

**Papers**

- [PerfectDou (Yang et al., 2022)](https://arxiv.org/abs/2203.16406)
- [Policy improvement by planning with Gumbel (Danihelka et al., 2022)](https://openreview.net/forum?id=bERaNdoegnO)
- [Grandmaster level in StarCraft II (Vinyals et al., 2019)](https://www.nature.com/articles/s41586-019-1724-z)

**Related posts on this blog**

- [Lux AI Season 3 solutions](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions)
- [Orbit Wars solutions](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions)
- [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work)
- [Rock Paper Scissors solutions](/blog/machine-learning/learn-from-kaggle/kaggle-rock-paper-scissors-solutions)
- [Proximal Policy Optimization](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo)
- [N-step returns and TD(lambda)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda)
- [MADDPG and centralised training](/blog/machine-learning/reinforcement-learning/maddpg-centralised-training-decentralised-execution)
- [Lux AI Season 2 solutions](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions)
- [Multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals)
- [Reward hacking and Goodhart's law](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law)
- [MuZero](/blog/machine-learning/reinforcement-learning/muzero-mastering-games-without-rules)
- [Nash equilibria for multi-agent RL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl)
- [Kaggriculture solutions](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions)
- [Imitation learning from replays](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays)
