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
readTime: 22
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

The Strategy top 8 are exactly the Simulation top 8, reordered by the judges ([winners announcement](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/discussion/742692)). Writeup titles such as "7th place" use the Simulation rank.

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

Luca ranked above every other team for 97.3% of tracked time. The [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000) and [repository](https://github.com/yijieyuan/kaggle-pokemon-tcg) are unusually complete.

### Intuition: learn the game, then learn your deck

A human learns the game with many decks, then grinds one deck until they know every matchup. Luca's training does the same in four stages of [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) with [GAE](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda).

![Luca's four training stages narrowing from the whole metagame to one Dragapult ex deck](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-5.webp)

Watch the deck count shrink while opponents get harder. **Stage 1** is self-play on a top-50 pool refreshed daily, archetypes sampled uniformly so popular decks do not crowd out the rest. **Stage 2** plays each archetype's champion. **Stage 3** narrows to Dragapult ex and Hydrapple ex. **Stage 4** trains single-deck specialists against "a progressive ladder of frozen opponents", then samples the opponents it beats least. A player who reaches 1,000 decisions loses, which stops stuck loops eating compute.

### Mechanism: the board as tokens

About 2.24M parameters: MLP encoders, three transformer layers, an action head and a value head. The input is a set of tokens: one global token, card summaries for both players (up to 30 each), cards in play, effects, and the legal options themselves, with learnable 64-dimensional card and evolution embeddings.

![Board tokens feeding a transformer that scores each legal option](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-7.webp)

The key is the output. Every legal option is a token the action head scores, so one network handles 3 options or 40; equivalent options merge into one token with a count. Multi-card choices are **autoregressive**: pick, re-score, pick again, until STOP. At least five of the top ten converged on this pointer-style output.

On hidden information Luca avoided probabilities on purpose, inferring only "facts and bounds established from observable game history, rather than Bayesian estimates", because priors "could underestimate unseen cards or strategies". KawattaTaido, below, went fully Bayesian and also made the top eight.

The engine runs on CPU behind a batched interface, the model in JAX. On 4x RTX 5090 that gave "approximately 40k to 60k SPS, corresponding to roughly 220 to 460 games/s", a sample being one decision: about 130 to 180 decisions per game.

### Deck choice: an arena and small mutations

The pool was 3,593 scraped decks (346 with Dragapult), clustered into archetypes. A local **arena** keeps one champion per archetype; a challenger plays 256 games against each, round robins 512 per pair, and "at least 500 games per opponent are needed" before a win rate means anything. Bad matchups were patched with **card mutations** of fewer than 4 cards.

![Win rates before and after Luca's Stage 4 specialisation](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-6.webp)

Specialisation paid most where the agent was weakest: Hydrapple's worst matchup went from 13.3% to 43.4%. Of three specialists (two Dragapult, one Hydrapple), the plan was Dragapult `f38fb5` plus Hydrapple; on the final day the second slot became Dragapult `917977` because "Alakazam appeared among top teams". The two finished at 1398.2 and 1291.1. Both won only about 50% against top Slowking decks.

## 5. Runners-up: different bets on the same family

### palsystem (Sim 2nd, Strategy 3rd): an oracle critic and simulated options

[palsystem](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788449799640) trains from random weights with PPO for "about 12 billion environment steps" on 3,341 scraped decks, reward ±1, opponents the current policy 80% and a historical snapshot 20%. Hyperparameters are published: AdamW 1e-4, γ = 1.0, GAE λ = 0.925, clip 0.2, 262,144 transitions per update.

![The same board seen by the actor, with hidden cards, and by the training-only critic, with them revealed](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-4.webp)

First technique: the **oracle critic**, "inspired by PerfectDou" ([Yang et al., 2022](https://arxiv.org/abs/2203.16406)). The critic, used only to compute advantages, also sees the hidden cards and the opponent's deck; "the actor never received these additional inputs." It is [centralised training, decentralised execution](/blog/machine-learning/reinforcement-learning/maddpg-centralised-training-decentralised-execution) for cards: a value that sees the prizes has far less variance, and nothing illegal ships because the critic is not submitted.

![Each legal option simulated forward into damage, knockout and prize features](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-8.webp)

Second: **transition features**. For each legal option a modified engine plays the consequences forward with a limited breadth-first search that stops when the opponent must act or hidden information is needed. Damage, healing, prizes and card movement become part of that option's token, so the network need not learn the arithmetic of "this attack knocks that out". Depth 3 peaked at 57.1% against 55.8% for depth 1.

The generalist then judged decks: shortlist per theme, play the leading teams' lists, pick **Crustle / Mega Kangaskhan ex**, and fine-tune "another 4.2 billion steps", lifting its win rate against 23 top lists plus the mirror from about 66% to 76 to 77%. On the ladder it went 376 to 352 against 30 high-ranked submissions (51.6%), and 39% of its wins came by deck-out: a wall deck that makes the opponent run out of cards.

### Unown Gradiant (Sim 3rd, Strategy 2nd): one policy, every deck, $110

[Unown Gradiant](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/team-unown-gradiant-solution-all-decks-on-hand) bets against specialisation: one memoryless pointer-attention model (4 layers, 8 heads, width 256, about 4.4M parameters) that plays about 500 decks. Card text is embedded with OpenAI's text-embedding-3-large and reduced with PCA, so a rare card still arrives with a meaningful vector. Memory lives in an explicit **information tracker** (for example, deducing the prizes after a full deck search), and the critic is an oracle too. Training is PPO on [PufferLib](https://github.com/PufferAI/PufferLib)'s C/CUDA backend, 98% self-play and 2% random opponents; a league against old checkpoints "showed little benefit and slowed training".

![GPUs and stated cost per prize-winning team](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-10.webp)

The cost line is the most quoted of the competition: an 8x RTX 3090 node rented at about $1.10 an hour, about 17K steps per second, a 6B-step final run of four days for about $110, about $350 in all. The numbers agree: 96 hours at $1.10 is $106, and 17K steps per second for 96 hours is 5.9B steps. All the code was written with Claude models. The incident is the next most quoted: PufferLib's native Muon optimizer gave 1-D parameters "unbounded momentum steps without weight decay", and a run "collapsed after roughly 1B steps". KL and value-loss guards came afterwards.

With one policy for every deck, they could simulate round robins of the deck-versus-deck matrix against plausible ladder mixtures; an LLM proposer and adversarial reviewer added 50 candidate decks in the last week. They picked Hydrapple ex and Crustle. Here is that arithmetic as a toy.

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

The best deck flips with the forecast, and the safest pick is never the best in either one. A forecast can still miss against one opponent: Unown Gradiant's Hydrapple expected 48.4% against Luca and won 32.7%.

### flg (4th in both): coverage decks and a triggered specialist

flg, the best RL agent of [Lux AI Season 2](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions), wrote "[4th] A Simple Learning Loop for a Complex Card Game" ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1782463123738)): synchronous PPO with self-play on both sides, undiscounted ±1 reward, a critic predicting a loss/draw/win distribution on [TD(λ)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) targets, and a champion replaced only by a stronger candidate. Memory is a deterministic tracker of known deck, prize and top-card facts.

![flg's coverage decks lifting one matchup, and a revealed card switching to a specialist](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-11.webp)

The distinctive technique is **coverage decks**. The 2,200 tournament lists covered only 464 of the 1,267 most-used cards, so flg added 381 decks that include the rest. Against Mega Dragonite ex, about 100M samples without them reached 76%; 81M samples with them reached 88%. In flg's words, "experience in the matchup itself matters much more than the total training budget". Against Slowking the policy won "about 20%", so a two-epoch behaviour-cloning pass on about 1,000 replays seeded a Dragapult-versus-Slowking specialist that takes over permanently once a Slowking-line card is revealed. Compute: "four weeks using mostly eight RTX5090s", 16B samples.

### Petit Canard (Sim 5th, Strategy 8th): search that respects hidden cards

[Petit Canard](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787069823045) is the strongest case for search in the top ten. Behaviour cloning ("100,000 gradient steps") feeds an AlphaStar-style league, a Slowking specialist (47.6% to 72.1%) and twelve opponent specialists (+3.5 pp). An `UNKNOWN` card embedding, with 1% of known cards masked to it in training, teaches the network to act on partial knowledge. The pipeline cost "around $70". Slowking was chosen because its best pilot in the replay pool had won 82.7% over 75 games.

![Gumbel search where each simulation samples a different opponent hand](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-15.webp)

At test time it runs **Gumbel MCTS** ([mctx](https://github.com/google-deepmind/mctx); [Danihelka et al., 2022](https://openreview.net/forum?id=bERaNdoegnO)) rebuilt for hidden information: fill the opponent's unseen deck from the nearest replay decklist by Jaccard similarity, evaluate only your own decisions, stop each simulation at your next turn, and sample a fresh world per simulation. Searching one guessed world is overconfident; averaging over many guesses is a crude but honest form of information-set search. It bought "+6.4 percentage points (0.71 → 0.77)", where the rounded endpoints differ by 6, so the 6.4 must come from unrounded values. An AlphaZero-style search loop in training reached only "~20% against public 850-Elo bots".

### KawattaTaido (6th in both): a Bayesian guess and twenty policies

"Seek Inspiration, Not Imitation" ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787373273295)) has the smallest network in the top ten, 0.73M parameters, and the most explicit model of the hidden hand. Layer 1 is a posterior over the opponent's archetype: prior from ladder game counts, evidence from the most copies of each card seen at once (a lower bound, so "absence is never evidence"), likelihood with Dirichlet shrinkage. Layer 2 spreads expected copies over hand, deck and prizes and takes negative evidence from actions ("could have used it, did not") via a small MLP fitted on 4.5M ladder rows.

![An archetype posterior sharpening over two turns, then loading a matchup policy](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-13.webp)

Top-1 archetype accuracy is "99% by the second turn", and feeding the estimate in gave +4.9 points. That makes the next step cheap: 18 to 20 per-opponent fine-tunes per deck, switched in once the archetype is known, worth "+12 to +14 pt". Training is self-play PPO with no imitation, ±1 per game plus ±0.1 per prize. An AND/OR mate search was kept (+0.40 pt); value lookahead and full own-turn search were rejected as too costly or noisy.

### LumenLiquidity (Sim 7th, Strategy 5th): a league of exploiters

The [7th-place writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/7th-place-solution-for-the-ptcg-ai-battle-challeng) ([code](https://github.com/Z3rox-dev/pokemon-tcg-7th-place-transformer-agent)) builds a deck-agnostic ~10.7M-parameter encoder-decoder transformer with a GRU belief core. Cards enter only as text (a frozen sentence embedding plus LLM-parsed effect atoms). Wiping the GRU memory changes 5.9% of 10,109 decisions, a direct measure of how much the agent remembers.

![LumenLiquidity's opponent sampling weight falling with win rate, retired at 76%](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-12.webp)

Training is V-trace with UPGO inside a PPO clip, warm-started by cloning rule-based agents. "72 frozen opponents" take 87% of games and past checkpoints 13%. Opponents are drawn by prioritized fictitious self-play with weight `w = 0.15 + (1 - winrate)^2`, so a matchup the agent always loses is sampled about 7.7 times as often as one it always wins (1.15 against 0.15), and an opponent is retired once beaten 76% of the time. 110 exploiters hunted for holes; `meganium_ogerpon` went from 4.0% to 75.0% in 8 hours. All on one RTX 4090, about 3.6 billion decisions in 35 million games. See [multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) for leagues.

### やる気元気ミワハルキ (Sim 8th, Strategy 7th): the engine on the GPU

The [8th-place writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/8th-place-solution-yaruki-genki-miwa-haruki) attacked throughput directly by porting the simulator to CUDA.

![Games per second for the engine on CPU versus on one GPU, log scale](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-14.webp)

On one RTX 5090, random play ran at 6,573.8 games per second against 58.72 on CPU (112 times), the trained policy at 140.98 against 0.535 (264 times). That paid for "approximately 273 million games" of generalist PPO after a behaviour-cloning start. The 3.23M-parameter network selects multi-card sets with a count head plus exact set probabilities by dynamic programming. Six specialists made seven deployed policies, and the Slowking story shows why specialists need sparring partners: the generalist piloting Slowking won 9% against a fixed Dragapult, so self-play never met a strong Slowking. The team trained a Slowking policy first (28.3% to 78.3% against 10 rule-based agents), then Dragapult against it.

### Rmy (Sim 9th): probes and giant rollouts

[Rmy](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788435877208) entered both slots with the same Ogerpon / Hydrapple ex list and weights. The 7.8M-parameter policy (five layers, width 384) reads 207 static features for each of 1,267 cards plus **engine probes** in the palsystem style: up to 64 candidates tested in temporary engine states, branching on coin flips, giving 28 outcome features. An archetype belief over 14 decks and an oracle critic that sees the opponent's hand complete the design. Training went behaviour cloning, then a value-only fine-tune, then PPO against an arena-weighted pool: 75% top-40 lists, 10% mutated lists, 10% starter scripts, 5% mirrors.

![Rmy's rollout sizes and the drop in advantage noise](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-16.webp)

The surprise is the batch size. Raising decisions per update from 131k to 524k lifted the plateau, so Rmy jumped to 8.39M, sixteen times more, and mean absolute advantage fell from 0.35 to 0.16: big batches average out lucky openings in rare matchups. On 8x RTX 4090 the run took 57 updates in 56.3 hours and reached 83.3% training win rate. On the ladder it scored 57.3% over 2,000 games, and 71.6% (53 of 74) in mirrors against the identical list, the cleanest pilot-skill measure in any writeup. Determinized MCTS and a larger network did not help.

### Azat Akhtyamov (Sim 10th): imitate everyone, then specialise

[Azat Akhtyamov](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787057147099) started with imitation at scale: 9.9M decisions from 448 submissions of 67 teams, with an **identity token** telling the network whose style to copy (removing it cost about 10% accuracy). The cloned agents then played a TrueSkill round robin, weak submissions' replays were dropped, and the model was retrained, a few times over.

![Azat Akhtyamov's win rate by training stage, chosen deck versus all decks](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-17.webp)

PPO then ran four stages on 8x RTX 5090 with random deck mutation (90% of decks mutated in stage 1, 10% later), the pool cut from 313 to 176 decks, and Dragapult chosen because it ranked first in a round robin of the top 20 players' decks while only fourth overall. In stage 4 one seat always played Dragapult, so the model learned to play it and against it: 79.7% with Dragapult against a fixed battery, while the all-deck figure slipped from 57.7% to 56.0%.

## 6. The technique matrix

![Technique matrix of the Simulation top 10 against nine techniques](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-18.webp)

All ten of the top ten published, so the matrix has no blank columns, only "?" cells where a writeup is silent. PPO-style self-play is in all ten. Scoring each legal option and some form of deck or matchup specialist appear in eight; an explicit tracker or belief over hidden cards in seven. The real disagreements are three rows: imitation warm start (six yes, three explicit no, including second-prize Unown Gradiant), simulated option outcomes as features (palsystem, KawattaTaido, Rmy) and search at inference (only Petit Canard, KawattaTaido and LumenLiquidity, all narrow).

## 7. Every other writeup

Kaggle's API lists **937 published Strategy reports** (the hosts counted 942 submitted), too many for a sentence each, so I grouped them by title and subtitle keywords, which undercounts. **Decks** named in 220 titles: Lucario 44, Grimmsnarl 43, Alakazam 35, Dragapult 33, Crustle 13, Ogerpon 11, Archaludon 10, Lopunny 8, Kangaskhan 7, Froslass 6, Slowking 5, the rest 4 or fewer. **Approaches** named in 585: search 256 (MCTS or ISMCTS in 85), rules 223, RL 191 (PPO in 102), deck building 113, imitation about 80, LLM 34, evolutionary 20. The long tail liked Lucario and Grimmsnarl; the top eight played Dragapult, Slowking, Crustle and Hydrapple. All are on the [writeups tab](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups). The hosts also named unpaid Strategy places 9 to 20 ([announcement](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/discussion/742692)). Below: the top-100 Strategy reports I examined and all 20 solutions in the Simulation forum, by approach.

![Approaches named across 937 reports beside the eight prize winners, all self-play RL](/imgs/blogs/kaggle-pokemon-tcg-ai-battle-solutions-3.webp)

Search and rules were each named more often than RL across the field. The money went to one family anyway.

**Self-play RL, generalist to specialist.** Majkel1337 (12th), Klein Houmani (18th), goonew (17th, complementary decks), perrodawn (26th, eight small policies), Kh0a (38th, "Perfect Memory PPO"), motono0223 (71st, multi-deck league). In the forum, the [15th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/15th-place-solution) (7.5M recurrent actor-critic, population self-play), the [20th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/20th-place-learning-to-play-pokmon-tcg) (25M transformer, contrastive pretraining, 32 deck-cluster specialists) and the [27th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/738158) (multi-deck to single-deck curriculum).

**Imitation, then RL.** Preferred 213tubo's [14th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/735867), the [24th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/24th-solution-a-population-based-rl-ecosystem) (a GBDT teacher distilled into a ~1M transformer, then population PPO), the [313th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/736121) (BC, RL, then MCTS), the [492nd](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/492nd-place-solution-2-steps-learning-bc-then-rl) and the [589th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/bronze-medal-solution-589th-place) (a Lopunny specialist tuned against Lucario).

**Imitation only.** MTamago (56th) and the 63rd ("Gotta Clone 'Em All"); in the forum the [59th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/59th-place-solution-for-the-ptcg-ai-battle), the [66th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/whos-that-pokepilot) (1.92M net, 29M decisions, one A100), the [111th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/crustle-bc-solution) (1,377 matches, 83% top-1), the [125th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/125th-place-solution-imitation-learning) and the [191st](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/imitation-learning-for-deck-312).

**Search.** matsurih (43rd, "Search Where the Policy Hesitates"), No Free MIST Energy (45th, belief-aware ISMCTS), James Cox & Henry Chao (16th, playing "like a human" over grouped high-level actions), stardom (44th).

**Rules, retrieval and hybrids.** nasuo445 (28th, Slowking generate-and-command), ShumpeiNomura (72nd, backward planning), the 70th (explainable Alakazam), Mew World Order (84th). In the forum: the [92nd](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/92ndcompression-not-accumulation) (rules plus light search), the [183rd](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/catboost-rules-hybrid-agent) (CatBoost ranker, 20 minutes on 4 vCPU), the [229th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/team-magist-solution) (a Go-style pattern database), the [267th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/740841), the [369th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/369th-place-solution-conservative-ogerpon-with-co) (rules overridden only when two rankers agree), the [379th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/379thpublic-state-transaction-graph-for-pokemon) and the [1611th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/741120) (a 78-experiment ledger).

**Deck-first and other angles.** e-toppo + kurupical (11th, "Betting on Decks We Could Measure"), @kdcyberdude (19th, "Policy × Deck"), Lunariz (42nd, learned deck edits), LiamK (13th), ntumlnoob (15th), Oshbocker (23rd), the 24th's Strategy report and bono (35th, transfer learning).

The 267th's rule bot scored anywhere from 687 to 855 with the same unchanged tarball: one rating is a noisy measurement, which is why Luca wanted 500 games per opponent.

## 8. What did not work

- **Search at inference, mostly.** Luca: search "during training and inference. Neither sufficiently benefited." Unown Gradiant's MCTS gains "vanished beyond 1B training steps"; palsystem's critic re-ranking and beam search did not consistently help. The three teams that kept search kept something narrow.
- **End-to-end deck building.** Luca's builder produced "a deck with no Energy cards" that won by deck-out until opponents adapted, textbook [reward hacking](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law). Unown Gradiant's value-iteration and genetic deck builders failed too.
- **Simulator bugs.** Luca found a Chi-Yu and Jamming Tower combo that worked only through a knockout-timing bug, confirmed by the host.
- **Shaping and size.** Unown Gradiant's prize-card reward shaping did not help, and they think 1.8M parameters "may have been sufficient"; LumenLiquidity's 5.7x wider network lost, and hand-written rules on top cost "up to 36 points".
- **Leagues are not free.** Unown Gradiant's league slowed training; Petit Canard's league exploiter was "probably unnecessary".
- **Local evaluation overestimates.** palsystem measured a rank correlation of 0.30 between local and public results over about 14,500 games.

## 9. The Tokyo final and the Playground

The Strategy top 8 qualified for an in-person **Second Round** in Tokyo: best of three with one deck and codebase, earlier games' logs available, and 30 minutes of thinking per game on an H100 80 GB ([format](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/732331), [card list](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/739417)). The [official site](https://ptcg-abc.pokemon.co.jp/?lang=en) lists $50,000 for the winner and $30,000 for the runner-up. **As of December 9, 2026 no result is published**: the site still says "scheduled for later in 2026", and neither Kaggle nor news coverage names a champion.

The [Playground](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground) is **still open** until January 8, 2027, for merchandise. Every episode is best-of-three, the 10 minutes cover the whole match ([host](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground/discussion/744201)), the card set is updated, and a Bradley-Terry tournament decides the final order. On December 9 it had 996 teams, led by knshnb (1562.4), Petit Canard (1472.1) and fufufukakaka (1401.1). Best-of-three with logs rewards what the tracker and Bayesian designs built: learning the opponent's deck in game 1.

## 10. Lessons, and what to do in the next game like this

1. **Let the critic see what the actor cannot.** A training-only oracle critic (palsystem, Unown Gradiant) cuts advantage noise at no cost to the submission.
2. **Train broad, specialise, then route.** Luca's stages, palsystem's specialist and the matchup policies of flg, KawattaTaido, Petit Canard and Miwa share one shape: a generalist, specialists for your deck and worst matchups, and a switch triggered by revealed cards.
3. **Pick the deck with your own policy as judge,** against a measured field, re-measured until the deadline, with hundreds of games per pairing.
4. **Throughput is the budget.** Batched C++, PufferLib and a CUDA engine bought the games that the ranking rewards.
5. **Cover the cards you rarely see,** with coverage decks or text-embedded cards.
6. **Guard long runs.** An optimizer bug surfaced after 1B steps; KL and value-loss alarms are cheap.

**If you enter a game like this:** write down the information sets before the network (seen, deducible, guessed), batch the simulator before training anything, build a local arena with a fixed opponent battery on day one, and refresh a matchup matrix of your candidate decks from ladder replays every week. For background, read [MuZero](/blog/machine-learning/reinforcement-learning/muzero-mastering-games-without-rules) on search and [Nash equilibria for multi-agent RL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl) on why non-transitive matchups make "the best deck" a moving target. The next posts in this wave cover [*Kaggriculture*](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions) and [*Imitation learning from replays*](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays).

## References

Ratings, counts and dates come from Kaggle's API and the host posts below. Writeups: 937 published Strategy reports (grouped above; every top-100 report examined is named) and 20 solutions in the Simulation forum, all covered. Not found: any Tokyo Second Round result.

**Competition**

- [Simulation overview](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/overview), [evaluation](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/overview/evaluation), [leaderboard](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/leaderboard), [host recap](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/738791), [engine source release](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/717141)
- [Strategy overview](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/overview), [writeups tab](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups), [winners announcement](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/discussion/742692)
- [Second Round format](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/732331), [card list](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/739417), [official site](https://ptcg-abc.pokemon.co.jp/?lang=en)
- [Playground](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground), [Playground timing](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground/discussion/744201), [cabt spec](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/cabt/cabt.json)

**Top-10 writeups by Simulation rank**

- 1 Luca: [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000), [code](https://github.com/yijieyuan/kaggle-pokemon-tcg)
- 2 palsystem: [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788449799640)
- 3 Unown Gradiant: [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/team-unown-gradiant-solution-all-decks-on-hand), [code](https://github.com/dipamc/kaggle-ptcg-ai-battle)
- 4 flg: [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1782463123738)
- 5 Petit Canard: [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787069823045)
- 6 KawattaTaido: [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787373273295)
- 7 LumenLiquidity: [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/7th-place-solution-for-the-ptcg-ai-battle-challeng), [code](https://github.com/Z3rox-dev/pokemon-tcg-7th-place-transformer-agent)
- 8 やる気元気ミワハルキ: [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/8th-place-solution-yaruki-genki-miwa-haruki)
- 9 Rmy: [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788435877208), [code](https://github.com/YoInaOwO/pokemon-tcg-ai-battle-9th)
- 10 Azat Akhtyamov: [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787057147099)

**Other Strategy reports named above**

- [e-toppo + kurupical](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787475504077), [Majkel1337](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788197347997), [LiamK](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/liamk-ptcg-strategy-writeup), [ntumlnoob](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1786964926109), [James Cox & Henry Chao](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788899222020), [goonew](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1789312296888), [Klein Houmani](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1789104797937), [@kdcyberdude](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/building-a-competitive-pokemon-tcg-agent)
- [Oshbocker](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/chaos-rising-tides), [24th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/learn-adapt-explain-population-based-ai-system), [perrodawn](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788440804579), [nasuo445](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788526636413), [bono](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1786002125496), [Kh0a](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787045836681), [Lunariz](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/improve-learning-deck-edits-and-play-policies-tog), [matsurih](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1783466266858)
- [stardom](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1789281756900), [No Free MIST Energy](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1781689900280), [MTamago](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/MTamago), [63rd](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/63rd-place-solution), [70th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/a-rational-and-explainable-top-alakazam-agent), [motono0223](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/a-multi-deck-league-built-from-the-top-meta), [ShumpeiNomura](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1786077258706), [Mew World Order](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788280148225)

**Simulation forum writeups and solution posts**

- [15th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/15th-place-solution), [20th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/20th-place-learning-to-play-pokmon-tcg), [24th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/24th-solution-a-population-based-rl-ecosystem), [59th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/59th-place-solution-for-the-ptcg-ai-battle), [66th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/whos-that-pokepilot), [92nd](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/92ndcompression-not-accumulation), [111th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/crustle-bc-solution), [125th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/125th-place-solution-imitation-learning)
- [183rd](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/catboost-rules-hybrid-agent), [191st](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/imitation-learning-for-deck-312), [229th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/team-magist-solution), [369th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/369th-place-solution-conservative-ogerpon-with-co), [379th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/379thpublic-state-transaction-graph-for-pokemon), [492nd](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/492nd-place-solution-2-steps-learning-bc-then-rl), [589th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/bronze-medal-solution-589th-place)
- [14th Preferred 213tubo](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/735867), [27th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/738158), [267th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/740841), [313th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/736121), [1611th](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/discussion/741120)

**Papers and tools**

- [PerfectDou (Yang et al., 2022)](https://arxiv.org/abs/2203.16406), the oracle critic palsystem cites
- [Gumbel planning (Danihelka et al., 2022)](https://openreview.net/forum?id=bERaNdoegnO) and [mctx](https://github.com/google-deepmind/mctx), behind Petit Canard's search
- [PufferLib](https://github.com/PufferAI/PufferLib), Unown Gradiant's backend
- [PPO (Schulman et al., 2017)](https://arxiv.org/abs/1707.06347), [GAE (Schulman et al., 2015)](https://arxiv.org/abs/1506.02438), [AlphaStar league training (Vinyals et al., 2019)](https://www.nature.com/articles/s41586-019-1724-z)

**Posts linked above.** [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work) · [Kaggle Rock, Paper, Scissors](/blog/machine-learning/learn-from-kaggle/kaggle-rock-paper-scissors-solutions) · [Proximal Policy Optimization](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) · [N-step returns and TD(lambda)](/blog/machine-learning/reinforcement-learning/n-step-returns-and-td-lambda) · [MADDPG and CTDE](/blog/machine-learning/reinforcement-learning/maddpg-centralised-training-decentralised-execution) · [Lux AI Season 2 on Kaggle](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-2-solutions) · [Multi-Agent RL](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) · [Reward Hacking and Goodhart's Law](/blog/machine-learning/reinforcement-learning/reward-hacking-and-goodharts-law) · [MuZero](/blog/machine-learning/reinforcement-learning/muzero-mastering-games-without-rules) · [Nash Equilibria and Game Theory for Multi-Agent RL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl)

**Posts linked above.** [Lux S3](/blog/machine-learning/learn-from-kaggle/kaggle-lux-ai-season-3-solutions) · [Orbit Wars](/blog/machine-learning/learn-from-kaggle/kaggle-orbit-wars-solutions) · [Kaggriculture](/blog/machine-learning/learn-from-kaggle/kaggle-kaggriculture-solutions) · [Imitation](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays)
