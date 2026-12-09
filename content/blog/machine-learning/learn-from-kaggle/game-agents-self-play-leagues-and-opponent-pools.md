---
title: "Self-play, leagues and opponent pools: how Kaggle's game agents avoided strategy collapse"
date: "2026-12-09"
publishDate: "2026-12-09"
description: "A cross-competition synthesis of self-play in Kaggle simulation competitions: why an agent that only plays its latest self cycles, forgets and overfits, and how 30 documented teams from Football to Kaggriculture fixed it with frozen checkpoint pools, win-rate sampling, leagues of styles and exploiters, KL anchors to a past model, and champion gates."
tags: ["kaggle", "reinforcement-learning", "game-ai", "learn-from-kaggle", "competition", "self-play", "league-training", "opponent-pool", "pfsp", "multi-agent"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 22
---

> **TL;DR.** Self-play gives an RL agent an opponent exactly as strong as itself, and that is its trap: an agent that only meets its latest self cycles, forgets skills nobody punishes, and overfits to its own style. Across 30 documented self-play teams in eight Kaggle competitions, the fixes were five tools: a **frozen pool of past checkpoints** (20 of 30), **sampling opponents by how often they still win** (9), a **KL anchor** to a teacher or past model (11), a **league** with style, exploiter or specialist roles (6), and a **champion gate** that promotes only a clear winner (5). A pool or an anchor appears in every RL winner from Lux AI Season 1 onward. Full leagues helped less than their reputation: two teams measured one and dropped it.

![Two scoreboards for the same Kaggriculture agent: unanchored PPO beats its own behaviour-cloned parent 111 games to 17, then goes 1 to 37 against the live top 5](/imgs/blogs/game-agents-self-play-leagues-and-opponent-pools-1.webp)

The two scoreboards are the whole problem. Sayaka Miki's team (12th in Kaggriculture) trained PPO from a cloned agent with nothing holding it in place. Against its parent it won 111 to 17; against the five best agents on the live ladder it went 1 to 37 ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/12th-place-bc-with-ppo)). It had become very good at beating itself and very bad at the game. Everything below is a way of preventing that. If the ladder is new to you, start with [how Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work).

## 1. Why a mirror is a bad sparring partner

Self-play is the obvious way to train a game agent when nobody gives you an opponent: copy the current policy, let the copies play, update on the outcome, repeat. The opponent's strength rises with yours, so the signal never saturates the way it does against a fixed bot. That is how the [AlphaGo line of work](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago) learned Go, and every RL entry in this series used some form of it.

But "better than my last version" is not "better". The writeups name three failure modes.

**Cycling.** With non-transitive matchups (A beats B, B beats C, C beats A), a learner that only meets its latest self walks around the cycle forever. RL is all you need, 2nd in Lux AI Season 1, wrote that pure self-play "cycled like rock-paper-scissors" and that a fixed opponent "got overfit" ([writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/rl-is-all-you-need-rliayn-s-approach-online-deep-r)). In Santa 2020, team I&E (16th) saw each new self-play agent beat all its predecessors and the public notebooks by 55% or more, then do worse on the ladder: "some sort of strategic rock-paper-scissors effect" ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/217020)). The theory is in [Nash equilibria and game theory for MARL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl).

![Left: three Lux AI Season 2 agents in a beats-triangle, Harm Buisman beats ry_andy_, ry_andy_ beats Deimos, Deimos beats Harm Buisman; right: a self-play lineage v1 to v4 where each version beats its parent by 55% or more while its ladder rating falls](/imgs/blogs/game-agents-self-play-leagues-and-opponent-pools-2.webp)

The left panel is a real cycle among three agents in Lux AI Season 2, reported by Harm Buisman (5th): "My agent beat ryandy, ryandy beat deimos, deimos beat me" ([discussion](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/409394)). The right panel is the same structure inside one self-play run; its ratings are illustrative, the 55% is I&E's.

**Forgetting.** A skill the current opponent never tests decays, because nothing in the gradient defends it. Flat Neurons, who won Lux AI Season 3, added their teacher KL term against "forgetting of previously learned skills" ([writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/flat-neurons-1st-place-approach-by-flat-neurons)). In Kaggriculture, M&M&P&Q (1st) watched PPO stop buying the fourth plot and stop planting tomatoes, and restored both with short cloning phases ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe)).

**Self-overfitting.** The agent learns its own quirks as if they were the game. Flat Neurons added a frozen pool against "overfitting to a single self-play style". Isaiah, who won Orbit Wars with pure self-play, wished he had built a league "to help prevent strategic cycles and self-overfitting" ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin)), and the 7th-place team's 2-player model "overfitted its own style" ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/7th-place-solution-how-structured-experiments-sa)).

The ladder makes all three worse: your agent meets hundreds of strangers, not itself. [Multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) has the theory.

## 2. The evidence: competition by team

Top self-play entries whose writeups state an opponent scheme; "Effect" is as reported.

| Competition | Team (rank) | Opponent scheme | Effect |
|---|---|---|---|
| Football (2020) | WeKick (1st) | League of styles, GAIL rival clones frozen in | Won by 188.3 |
| Football | SaltyFish (2nd) | Bot curriculum, then self-play; WeKick clone in pool | Elo picking = "newest 70%" |
| Football | Raw Beast (3rd) | 50% self, 50% fixed pool of ~10; KL to clone | "Stopped cycling" |
| Football | TamakEri (5th) | Opponents tuned to 50% win; self 10% to 80% | ~90% vs hard AI |
| Football | liveinparis (6th) | Hourly checkpoints; half latest 10, half the rest | 92% vs unseen AI |
| Hungry Geese (2021) | HandyRL (1st) | Unknown, writeup deleted | Won by 1.3 |
| Geese | NejuMixWATORI (3rd) | Clone, HandyRL self-play, MCTS | 1239.1 |
| Geese | takedarts (5th) | AlphaZero loop, best net makes next 60k games | ~350k games |
| Lux AI S1 (2021) | Toad Brigade (1st) | KL to frozen teacher at each growth | 2078.7 |
| Lux AI S1 | RL is all you need (2nd) | PFSP over all checkpoints; KL to earlier best | Stalled ~1200 without |
| Lux AI S2 (2023) | flg (4th) | KL teacher ~30M steps behind | 2342.5, best RL |
| Lux AI S3 (2025) | Flat Neurons (1st) | Frozen pool + teacher KL at plateau | Won by ~405 |
| Lux AI S3 | Frog Parade (2nd) | Teacher KL | 2425.8 |
| Lux AI S3 | OneUpKiwi (5th) | 75% latest, 25% of last 128 | 2101.3 |
| Lux AI S3 | Boey (10th) | 75% self, 25% past by PFSP | 1884.5 |
| Orbit Wars (2026) | Isaiah (1st) | Self-play, 70% gate, KL to champion | 1865.1 |
| OW | F. M. Neumann (3rd) | PFSP from rollout win rates | 1772.1 |
| OW | Jake Will (4th) | 4-player PFSP over checkpoint trios | "Dramatic improvement" |
| OW | TonyK (5th) | Clone; live + frozen; lagging KL teacher | 1754.6 |
| OW | flg (6th) | League for 4-player, teacher KL | "Stabilised 4-player" |
| OW | Henriksen, Torp (7th) | History-wide 4p pool; league rejected | League 17.6% |
| PTCG (2026) | Luca (1st) | Archetype champions, frozen ladder, hardest-first | 1398.2 |
| PTCG | palsystem (2nd) | 80% current, 20% snapshot | 1297.8 |
| PTCG | Unown Gradiant (3rd) | 98% self, 2% random; league dropped | ~USD 110 run |
| PTCG | flg (4th) | Champion replaced only by stronger | 1266.1 |
| PTCG | Petit Canard (5th) | Clone, AlphaStar-style league, 12 specialists | +3.5 pp |
| PTCG | LumenLiquidity (7th) | PFSP over 72 frozen + past; 110 exploiters | One RTX 4090 |
| Kaggriculture (2026) | M&M&P&Q (1st) | Clone, PPO, KL reference swapped at 70/100 | 5890.3 |
| Kagg. | Victor (2nd) | Clone, PPO vs older checkpoints | 5823.4 |
| Kagg. | DSM (3rd) | League: 8 generations, past, rival clones; PFSP | 5580.3 |
| Kagg. | CDE (6th) | Frozen cloned opening; 90% self, 10% incumbent | Not measured |

PTCG ranks are simulation ranks (Strategy ranks differ, see the [PTCG post](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions)); every row's source is in References.

Two counts frame the rest. Every RL winner from Lux AI Season 1 onward (Toad Brigade, Flat Neurons, Isaiah, Luca, M&M&P&Q) used a frozen pool or a KL anchor, and four of the five used a KL anchor. And none of the 30 kept plain latest-vs-latest self-play as its final scheme without a guard: even Unown Gradiant, at 98% self-play, added KL and value-loss guards after a collapse.

## 3. Tool one: freeze the past

The cheapest fix for cycling is to keep the opponents the learner has already beaten. Save a checkpoint now and then, freeze it, and train against a mixture of the live self and the archive. If the learner drifts back toward a strategy an old checkpoint used to beat, the old checkpoint beats it again, and the gradient says so.

liveinparis (6th in Football) gave the clearest rule: a checkpoint every hour, half the games against one of the latest 10, half uniform over everything older, nothing ever dropped ([writeup](https://www.kaggle.com/competitions/google-football/discussion/201376), [code](https://github.com/seungeunrho/football-paris)). After 370 hours on 30 CPU cores and one RTX 2080 the pool held about 380 agents.

![Bar chart of the share of games each of 380 checkpoints receives under liveinparis's rule: ten tall bars of 5% each for the newest checkpoints and a long flat tail of about 0.14% each for the 370 older ones](/imgs/blogs/game-agents-self-play-leagues-and-opponent-pools-3.webp)

Compare the two heights. Each of the newest ten gets 5% of games, each of the 370 old ones about 0.14% (half divided by 370). The tail is thin per checkpoint but is half of all training: every old strategy keeps a small vote. Here is the rule as an illustrative toy, with the two win-rate weightings of Section 4 and the gate arithmetic of Section 6:

```python
# Illustrative toy, not any team's code: three opponent-sampling rules from the writeups.
import math, random
from collections import Counter

def recency_pool(n_ckpt, rng):
    """liveinparis (Football 6th): 50% from the latest 10, 50% uniform over the rest."""
    if n_ckpt <= 10 or rng.random() < 0.5:
        return rng.randrange(max(0, n_ckpt - 10), n_ckpt)
    return rng.randrange(0, n_ckpt - 10)

def pfsp_jake(wr):
    """Orbit Wars 4th: keep opponents we beat under 25% of the time, weight (0.25/wr)^2."""
    return 0.0 if wr >= 0.25 else (0.25 / max(wr, 1e-3)) ** 2

def pfsp_lumen(wr):
    """PTCG 7th: weight 0.15 + (1 - wr)^2, retire the opponent at a 76% win rate."""
    return 0.0 if wr >= 0.76 else 0.15 + (1 - wr) ** 2

rng = random.Random(0)
c = Counter(recency_pool(380, rng) for _ in range(100_000))
print(f"pool of 380: newest ckpt {c[379]/1000:.2f}% of games, oldest {c[0]/1000:.2f}%")
for wr in (0.0625, 0.125, 0.24, 0.5, 0.75):
    print(f"win rate {wr:6.4f}: Jake w={pfsp_jake(wr):6.2f}  Lumen w={pfsp_lumen(wr):.3f}")
print(f"Lumen always-lose / always-win (no retirement): {1.15/0.15:.2f}x")
for games, p in ((100, 0.70), (768, 0.52), (500, 0.55)):
    se = math.sqrt(0.25 / games)
    print(f"{games} games: noise (1 s.e. at 50%) = {se*100:.1f} pp; threshold {p:.2f} is {(p-0.5)/se:.1f} s.e. above a coin flip")
```

```console
pool of 380: newest ckpt 4.96% of games, oldest 0.15%
win rate 0.0625: Jake w= 16.00  Lumen w=1.029
win rate 0.1250: Jake w=  4.00  Lumen w=0.916
win rate 0.2400: Jake w=  1.09  Lumen w=0.728
win rate 0.5000: Jake w=  0.00  Lumen w=0.400
win rate 0.7500: Jake w=  0.00  Lumen w=0.212
Lumen always-lose / always-win (no retirement): 7.67x
100 games: noise (1 s.e. at 50%) = 5.0 pp; threshold 0.70 is 4.0 s.e. above a coin flip
768 games: noise (1 s.e. at 50%) = 1.8 pp; threshold 0.52 is 1.1 s.e. above a coin flip
500 games: noise (1 s.e. at 50%) = 2.2 pp; threshold 0.55 is 2.2 s.e. above a coin flip
```

The first line is a sampled estimate of the exact 5% and 0.14%; the rest is deterministic. Most later teams used a fixed latest/past split, and the splits cluster tightly.

![Horizontal stacked bars of the opponent mix for eight teams: Raw Beast 50% self-play and 50% fixed pool, OneUpKiwi and Boey 75% latest and 25% past, palsystem 80 and 20, CDE 90 self-play and 10 frozen incumbent, Unown Gradiant 98 self-play and 2 random, TamakEri self-play rising from 10% to 80%, LumenLiquidity 87% frozen opponents and 13% past checkpoints](/imgs/blogs/game-agents-self-play-leagues-and-opponent-pools-4.webp)

Read the green segments: most teams kept 75% to 98% of games on the live self. OneUpKiwi (5th in Lux AI Season 3) took one of the last 128 checkpoints 25% of the time ([writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/oneupkiwi-kiwis-xlstm-agent-5th-place-solution)); Boey (10th) chose the past version by PFSP ([writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/boey-10th-place-solution-boey-end-to-end-jax-rl)); palsystem (PTCG, 2nd) played a historical snapshot 20% of the time over about 12B steps ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788449799640)); CDE (6th in Kaggriculture) kept a frozen incumbent at 10% ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/6th-place-write-up)); Victor (2nd) ran PPO for 2 hours 10 minutes against older checkpoints after cloning ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/trading-clutch-no-b200)).

Raw Beast (3rd in Football) put half of all games on a fixed pool of about ten diverse opponents, which is what "stopped cycling" ([writeup](https://www.kaggle.com/competitions/google-football/discussion/200709)). TamakEri (5th) went from 10% self-play to 80%, because early on simple bots, public rule notebooks and the built-in AI taught more than a weak copy of itself ([writeup](https://www.kaggle.com/competitions/google-football/writeups/tamakeri-tamakeri-5th-place-solution), [code](https://github.com/YuriCat/TamakEriFever)). Unown Gradiant ran 98% self-play and 2% random and still placed 3rd in PTCG simulation on about USD 110 of final-run compute ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/team-unown-gradiant-solution-all-decks-on-hand), [code](https://github.com/dipamc/kaggle-ptcg-ai-battle)).

## 4. Tool two: sample by how often they still beat you

A uniform archive wastes games: once the learner beats a checkpoint 95% of the time, those games teach almost nothing. **Prioritized Fictitious Self-Play** (PFSP), the scheme DeepMind used for [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z), weights each frozen opponent by how hard it still is. RL is all you need brought it to Kaggle in Lux AI Season 1 without publishing the weighting. Two later teams did publish theirs, and they encode opposite philosophies.

![Two panels of sampling weight against win rate: Jake Will's (0.25/winrate)^2 rises steeply to 16 at 6.25% and drops to zero above 25%; LumenLiquidity's 0.15 + (1 - winrate)^2 falls gently from 1.15 at 0% to about 0.21 at 76% where the opponent is retired](/imgs/blogs/game-agents-self-play-leagues-and-opponent-pools-5.webp)

Compare the vertical axes. Jake Will (4th in Orbit Wars) trained only against opponents the learner beat less than 25% of the time, weighting them $(0.25/w)^2$: 4 at a 12.5% win rate, 16 at 6.25% ([discussion](https://www.kaggle.com/competitions/orbit-wars/discussion/723325)). A sniper: all training goes to the few matchups being lost. LumenLiquidity (7th in PTCG) used ${0.15 + (1 - w)^2}$ and retired an opponent once beaten 76% of the time ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/7th-place-solution-for-the-ptcg-ai-battle-challeng), [code](https://github.com/Z3rox-dev/pokemon-tcg-7th-place-transformer-agent)). Always-losing against always-winning is ${1.15/0.15}$, about 7.7x: a broad tilt whose 0.15 floor keeps rehearsing matchups already won.

Jake Will wrote down exactly how his 4-player pool was built.

![A loop of five steps for Jake Will's 4-player training: sample about 200 trios of past checkpoints, play about 50 games against each, keep trios beaten under 25% of the time, weight each kept trio by (0.25/winrate)^2, train about 30M steps, then repeat](/imgs/blogs/game-agents-self-play-leagues-and-opponent-pools-6.webp)

The unit is a *trio*: in 4-player Orbit Wars you face three opponents at once, and three past selves that complement each other are a harder test than any one. About 200 trios times about 50 games is about 10,000 evaluation games per round, followed by about 30M training steps on the survivors. His 2-player run had improved "pretty much monotonically" against recent checkpoints; his 4-player run had not, until this loop gave "dramatic improvement" with "no real sign of plateauing" within about 300M steps.

Measuring win rates costs games. Felix M Neumann (3rd in Orbit Wars) skipped separate evaluation: he fixed each sampled opponent for 2 PPO updates (512 steps) and read the win rate off the rollouts ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/3rd-place-ab-in-den-orbit)). DSM (3rd in Kaggriculture) sampled their league by PFSP over 1,883 generations and about 17,400 A100-hours ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-3rd-place-dsm-solution), [code](https://github.com/seven320/kaggriculture-3rd-place-solution)). Luca (1st in PTCG) finished by training specialists against "a progressive ladder of frozen opponents", sampling those it beat least ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000), [code](https://github.com/yijieyuan/kaggle-pokemon-tcg)).

SaltyFish (2nd in Football) is the counterweight: picking opponents by Elo worked "about as well as" playing the newest model 70% of the time ([writeup](https://www.kaggle.com/competitions/google-football/writeups/saltyfish-saltyfish-current-2nd-place-solution)). Win-rate sampling is a refinement, not a requirement.

## 5. Tool three: a league with roles

A pool of past selves only holds strategies the learner once played. A **league** adds opponents whose job is to be different. AlphaStar had main agents, main exploiters that hunt the current main agent, and league exploiters that hunt the whole league; Kaggle teams borrowed it in pieces.

**Styles.** WeKick (1st in Football) trained agents with distinct styles, counter-attack, short-pass and ball-holding, then a final model whose job was to beat them all ([writeup](https://www.kaggle.com/competitions/google-football/discussion/202232)). For a style RL would not produce, they ran [GAIL](https://arxiv.org/abs/1606.03476) on a rival's replays and froze the result as an opponent. Two league styles sat at 1705 and 1706 on the public ladder on 8 December; the final model was about +100 Elo over their previous best internally. Compute was never published.

**Rivals' clones.** SaltyFish put a WeKick clone in their pool; DSM's league held clones of rival teams. Replays make every strong rival a free sparring partner (see [imitation from replays](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays)).

**Specialists and exploiters.** In PTCG, where one policy pilots many decks, roles became matchup specialists. Petit Canard (5th) cloned into an AlphaStar-style league plus 12 opponent specialists worth +3.5 points, and called its league exploiter "probably unnecessary" ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787069823045)). LumenLiquidity trained 110 exploiters; KawattaTaido (6th) fine-tuned 18 to 20 matchup policies for +12 to +14 points ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787373273295)); flg (4th) built a Slowking specialist ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1782463123738)). The 8th-place team, やる気元気ミワハルキ, gave the reason: their generalist piloting Slowking won 9% against a fixed Dragapult, "so self-play never met a strong Slowking" ([writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/8th-place-solution-yaruki-genki-miwa-haruki)).

**Outside opponents.** Bots were the original league. SaltyFish's bot-trained model was "weak and easy to exploit" until self-play taught defence and passing; kutopon (59th in Football) wrote that the ladder "climbed only as the opponent mix widened" ([writeup](https://www.kaggle.com/competitions/google-football/discussion/200945)).

League roles appear in **6 of 30** teams, outside opponents in **5**. Of the five RL winners since 2021, only Luca used roles.

## 6. Tool four: a leash to the past, and a gate to move it

A frozen pool changes who the learner plays. A **KL anchor** changes how far it may move: an extra loss term penalises the KL divergence between the learner's action distribution and a reference model's. It is the trust region of [TRPO](/blog/machine-learning/reinforcement-learning/trust-region-policy-optimization-trpo) and the clip of [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) stretched over a longer horizon. A skill the reference has and the learner is losing shows up as KL, and the gradient pulls it back; a pool only punishes forgotten skills that some archived opponent happens to exploit. Eleven of the 30 teams used one. They differ in where the anchor sits and when it moves.

![Three timelines of training steps with the learner as a rising green line and the KL anchor as a purple line: a fixed anchor stays at the cloned starting point; a champion anchor steps up only when a candidate beats it in over 70% of games; a lagging anchor trails the learner by a fixed delay such as 30M steps](/imgs/blogs/game-agents-self-play-leagues-and-opponent-pools-7.webp)

Watch the purple anchor in each strip. **Fixed at the clone.** Raw Beast trained IMPALA with a KL penalty to its clone, resetting the anchor to the current policy when learning slowed. moriiiiiiiiim (11th in Orbit Wars) used a coefficient of about 0.05 to a clone that alone placed about 25th, the only published coefficient in the series ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/11th-place-solution-standing-on-the-shoulders-of)). The Kaggriculture 12th of the first figure switched to exactly this after its unanchored run fell apart.

**A champion.** Isaiah won Orbit Wars with pure self-play PPO, no imitation and no league: 15B steps, about 2,400 B200-hours, 200M parameters. A checkpoint beating the previous best in over 70% of games became the new best, and the learner carried a policy KL and value cross-entropy toward it. M&M&P&Q replaced their Kaggriculture reference when a candidate won at least 70 of 100 games. Toad Brigade (1st in Lux AI Season 1) anchored to a frozen teacher each time they grew the network from 8 to 16 to 24 blocks, and wrote that the KL "helped to stabilize behavior and prevent strategic cycles" ([writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc), [code](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021), [paper](https://arxiv.org/abs/2301.01609)).

**Lagging behind.** flg (4th in Lux AI Season 2) kept his KL teacher about 30M steps behind the learner ([writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/flg-flg-s-approach-deep-reinforcement-learning-wit)); TonyK (5th in Orbit Wars) trailed by hundreds of thousands of environment steps ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-5th-place-solution), [code](https://github.com/tonykozlovsky/orbit-wars-2026-pub)). It needs no promotion decision.

Flat Neurons combined anchor and pool when they needed it: self-play until a plateau, then teacher KL to a frozen best-so-far with a value-alignment loss, a frozen pool of older checkpoints, dynamic reward scaling and dynamic entropy ([code](https://github.com/tonykozlovsky/lux-ai3-pub)). Pool fractions are not published. Frog Parade (2nd, [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/frog-parade-frog-parade-s-solution), [code](https://github.com/IsaiahPressman/kaggle-lux-2024)) and EcoBangBang (6th, [writeup](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/ecobangbang-ecobangbang-s-approach-yet-another-rl-)) also used teacher KL.

The anchor cannot rescue a bad optimiser: whoami (443rd in Lux AI Season 2) lost progress to KL spikes, which flg traced to a learning rate of 1.6e-3 against his own 1e-5 to 1e-6 ([discussion](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/404809)).

### The gate is a statistics problem

A champion gate judges "is the candidate better?" from finite games. Near 50%, one standard error is $\sqrt{0.25/n}$, and the toy above prints it for the published thresholds:

- **M&M&P&Q, 70 of 100:** 5.0 points of noise, so 70% sits 4.0 standard errors above a coin flip. Isaiah's "over 70%" is as strict, game count unstated.
- **DSM, 768 games at 0.52:** 1.8 points of noise, only 1.1 standard errors. Permissive, fine when old generations stay in the pool.
- **Luca:** at least 500 games per opponent "before a win rate means anything", 2.2 points of noise.

flg (4th in PTCG) replaced his champion only with a stronger candidate. takedarts (5th in Hungry Geese) let the strongest evaluated net generate the next 60k games ([writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/takedarts-5th-place-solution-geesezero)). THE GOOSE IS LOOSE (9th) screened checkpoints in stages of 50, 1k, 10k and 50k games against the public bot ([writeup](https://www.kaggle.com/competitions/hungry-geese/discussion/255931)).

## 7. Two players are easy, four are not

Orbit Wars ran 2-player and 4-player matches, and its writeups show pool design mattering more as players are added. Jake Will's 2-player run improved monotonically; his 4-player run needed the trio loop. Isaiah trained about 90% 2-player, then watched matchmaking "completely invert" toward 4-player. flg (6th) wrote that "a league stabilised 4-player" while his 2-player model "still improves linearly at the end" ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/6th-rl-league-search-with-a-custom-edge-atte)). The 7th-place team's result came from a 4-player model trained against a history-wide pool with rewards of +1 and -1/3, the same zero-sum split Felix M Neumann used.

The reason is combinatorial. In 4-player the opponent is a *coalition* of three, and three copies of the learner make the same mistakes. Past checkpoints in the seats produce coalitions that look like a real lobby. The zero-sum reward matters for the same reason: copies that can both gain learn to farm each other, which is why WeKick made their Football shaping zero-sum.

## 8. Where leagues did not pay

The 7th-place Orbit Wars team tested nearly 200 changes, each trained 100M steps and played in about 512 games against the baseline. Two of the rejected changes were opponent schemes.

![Bars of win rate against the baseline for rejected Orbit Wars changes, with a dashed line at 50%: continuous fraction head 50.2%, double batch 41.4%, network fixes 39.1%, reward shaping 34.6%, shorter rollouts 33.4%, and in green the two opponent schemes, live-copy opponent 20.7% and 8-model league 17.6%](/imgs/blogs/game-agents-self-play-leagues-and-opponent-pools-8.webp)

The two green bars sit at the bottom: an 8-model league won 17.6% against the baseline, a live-copy opponent 20.7%. That does not prove leagues are bad, since a league spreads games over more opponents and 100M steps may be too short to pay back. It proves a league is a cost you must earn back.

The other measurements agree. Unown Gradiant's league against old checkpoints "showed little benefit and slowed training". Petit Canard called its exploiter "probably unnecessary". Isaiah won without one. Farmcore (4th in Kaggriculture) used **zero self-play**: their best PPO run added USD 1.3k of in-game value in 2.8 A100-hours against USD 9.2k in 1.2 hours from supervised fine-tuning ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/farmcore-a-one-pass-transformer-trained-on-what-t)). DSM's league win rate rose from 0.359 to 0.542, but they credit critic fixes, not the league.

Longer is not automatically better either. Boey's 58B-step model lost to his own 23B-step one; Scott Goodfriend (295th in Lux AI Season 2) retrained the same commit and "did much worse" ([writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/scott-goodfriend-rl-ppo-self-play-solution-digs-an)); Raw Beast saw identical agents end about 90 points apart. [Debugging RL agents](/blog/machine-learning/reinforcement-learning/debugging-rl-agents-common-failure-modes) covers why seed variance this large is normal.

## 9. The technique matrix

![Technique matrix of 30 self-play teams grouped by competition against 8 techniques, with filled, empty and question-mark cells; row counts 28, 20, 9, 5, 6, 11, 5, 9](/imgs/blogs/game-agents-self-play-leagues-and-opponent-pools-9.webp)

Read it by rows. Of 30 teams, **28** ran latest-vs-latest self-play in the mix (LumenLiquidity and Victor trained only against frozen opponents and older checkpoints); **20** kept frozen past checkpoints, plus 5 question marks; **11** used a KL anchor; **9** sampled by win rate; **9** imitated first. League roles (**6**), outside opponents (**5**) and champion gates (**5**) are rare.

Read it by columns: each 2025 and 2026 winner carries two or three guards (Flat Neurons a pool and an anchor, Isaiah an anchor and a gate, M&M&P&Q an anchor, a gate and imitation, Luca a pool, win-rate sampling and specialists). None relied on one guard; none used them all. Question marks are honest gaps: Raw Beast's "diverse" pool may not hold past checkpoints, and Toad Brigade, flg in Lux AI Season 2 and Frog Parade do not describe their opponent mix. HandyRL's deleted Hungry Geese writeup keeps the winner out of the matrix.

## 10. Before RL won: self-play in the rules era

- **Halite IV.** The winner, Tom Van de Wiele, abandoned deep RL after a month and listed "a dynamic opponent pool" among the reasons (see the [Halite IV post](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions)).
- **ConnectX.** Neil Slater trained a value function by self-play over about 50k to 100k games, with "tournaments" against all his previous submissions, and won 67% as second player among agents above 1300 ([discussion](https://www.kaggle.com/competitions/connectx/discussion/151280)). A public AlphaZero-style agent later fell to a hand-built anti-AlphaZero opening book ([discussion](https://www.kaggle.com/competitions/connectx/discussion/310075)).
- **Santa 2020.** Coffee Candy (3rd) ran SEED RL against public kernels, fitted models and recent self-play ([writeup](https://www.kaggle.com/competitions/santa-2020/discussion/220634)); their own checkpoints split 55.0% and 49.8% against each other. Kun Hao Yeh (10th) trained on self-play alone, 30 rounds of 50 games ([discussion](https://www.kaggle.com/competitions/santa-2020/discussion/220525)). I&E's NFSP never converged.
- **Rock Paper Scissors.** Self-play converges toward the uniform equilibrium, which cannot win by construction; the winner's "a good agent cannot easily beat itself" is hand-built level-k reasoning (see the [RPS post](/blog/machine-learning/learn-from-kaggle/kaggle-rock-paper-scissors-solutions)).
- **Hungry Geese.** HandyRL's self-play won ([library](https://github.com/DeNA/HandyRL)); about a quarter of ladder submissions were the public HandyRL bot. Goosebumps (2nd) found their self-play policies "too close to deterministic" to serve as search priors ([writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/goosebumps-goosebumps-solution-2nd-place)).

## 11. What did not work

- **Latest-vs-latest only:** cycling (Lux AI Season 1, Santa 2020), self-overfitting (Orbit Wars 2-player).
- **One fixed opponent:** "got overfit" (RL is all you need); a bot-trained model "easy to exploit" (SaltyFish).
- **Unanchored PPO from a clone:** 111 to 17 against the parent, 1 to 37 against the top 5 (Kaggriculture 12th).
- **Self-play on a cyclic subgame:** Victor kept wheat trading out of RL because self-play "gets stuck" on it.
- **Unstable optimisers:** Unown Gradiant's Muon bug collapsed training after about 1B steps; whoami's KL spikes.
- **Saturating rewards:** itwastony (8th in Kaggriculture) saw a capped margin bonus make the agent lazy, its bank against an idle opponent falling from 152.6k to 11.8k ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-8th-place-solution)).
- **Collapse to one action:** MarvinTMB (13th) always bought 3 of 4 plots ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/a-good-league-is-all-you-need)).

## 12. Every other writeup that used self-play

- **Football:** Felix Yu (25th) cloned, then PPO with KL against public bots, then a league ([writeup](https://www.kaggle.com/competitions/google-football/discussion/201161), [code](https://github.com/flyyufelix/google_research_football_kaggle)).
- **Hungry Geese:** Goose luck (4th, [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/goose-luck-4th-place-solution)) and Daewoo Myoung (6th, [writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/daewoo-myoung-6th-place-solution)) ran near-default HandyRL; TCOR3 (8th) AlphaZero with NNUE over about 200k games ([writeup](https://www.kaggle.com/competitions/hungry-geese/writeups/tcor3-8th-place-solution)); ironbar (12th) an Elo league of DQN agents ([writeup](https://www.kaggle.com/competitions/hungry-geese/discussion/255440)).
- **Lux AI:** A.Saito (S1 8th) generated MCTS self-play data in C++ ([writeup](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294603)); SiestaGuru (S2 3rd, rules) tuned about 1,500 rule parameters by self-play ([writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/siestaguru-final-notes-and-parameter-tweaking)); Deimos (S2 10th) found "pure self-play explored too little" and started episodes from replay states ([writeup](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/deimos-10th-place-deimos-s-rl-approach)).
- **Orbit Wars:** Fei Wang (12th) IMPALA with teacher KL ([discussion](https://www.kaggle.com/competitions/orbit-wars/discussion/714276)); Abhyuday (60th) AlphaStar-style 4-player exploiters ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/rank-55-solution-a-first-time-rl-practitioners)); simjeg (2nd) found from-scratch RL "quickly outperformed" IL-initialised models, opponent scheme unstated ([writeup](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars)).
- **PTCG:** Rmy (9th, [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788435877208)) and Azat Akhtyamov (10th, [writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787057147099)) cloned, then self-play PPO.
- **Kaggriculture:** itwastony (8th) re-cloned and ran a short APPO league; atsushi11o7 (22nd) used CDE's day-12 split with diverse opponents ([writeup](https://www.kaggle.com/competitions/kaggriculture/writeups/22nd-place-behavior-cloning-and-ppo-with-diverse)).

References lists all 63 writeups and threads cited, across ten competitions; every writeup in the banks or competition posts that states a self-play or opponent scheme is covered above.

## 13. Lessons

1. **Never train against your latest self alone.** Every team that did reported cycling, forgetting or self-overfitting; 20% to 25% past checkpoints is the commonest, cheapest fix.
2. **Anchor the policy, not just the opponents.** A KL term to a clone, a champion or a lagging teacher protects skills no archived opponent tests; four of the five RL winners since 2021 used one.
3. **Gate promotions with enough games.** 100 games carry about 5 points of noise, 768 about 1.8.
4. **Weight by difficulty when the archive is large:** a sniper like $(0.25/w)^2$ for few sharp weaknesses, a floor like ${0.15 + (1 - w)^2}$ when many matchups must stay rehearsed.
5. **Earn a league back before keeping it.** Both teams that measured one dropped it.
6. **More players, more pool.** 4-player needed past checkpoints in the other seats and a zero-sum reward.

**If you enter a competition like this:** start with a 75/25 latest/past split and a KL term to your starting policy; track win rate against a fixed panel of past checkpoints and public bots; add a champion gate of a few hundred games once something is worth protecting; reach for PFSP and specialists only when the panel shows specific losing matchups. The sibling posts [*Reward design and credit assignment*](/blog/machine-learning/learn-from-kaggle/game-agents-reward-design-and-credit-assignment) and [*Reading the ladder: local evaluation and submission strategy*](/blog/machine-learning/learn-from-kaggle/game-agents-ladder-strategy-and-local-evaluation) pick up the zero-sum and ladder threads.

## References

**Writeups, by competition and rank**

- Football: 1st WeKick [writeup](https://www.kaggle.com/competitions/google-football/discussion/202232) · 2nd SaltyFish [writeup](https://www.kaggle.com/competitions/google-football/writeups/saltyfish-saltyfish-current-2nd-place-solution) · 3rd Raw Beast [writeup](https://www.kaggle.com/competitions/google-football/discussion/200709) · 5th TamakEri [writeup](https://www.kaggle.com/competitions/google-football/writeups/tamakeri-tamakeri-5th-place-solution), [code](https://github.com/YuriCat/TamakEriFever) · 6th liveinparis [writeup](https://www.kaggle.com/competitions/google-football/discussion/201376), [code](https://github.com/seungeunrho/football-paris) · 25th Felix Yu [writeup](https://www.kaggle.com/competitions/google-football/discussion/201161), [code](https://github.com/flyyufelix/google_research_football_kaggle) · 59th kutopon [writeup](https://www.kaggle.com/competitions/google-football/discussion/200945)
- Hungry Geese: 1st HandyRL, writeup deleted, [library](https://github.com/DeNA/HandyRL) · 2nd [Goosebumps](https://www.kaggle.com/competitions/hungry-geese/writeups/goosebumps-goosebumps-solution-2nd-place) · 3rd [NejuMixWATORI](https://www.kaggle.com/competitions/hungry-geese/writeups/nejumixwatori-3rd-place-solution) · 4th [Goose luck](https://www.kaggle.com/competitions/hungry-geese/writeups/goose-luck-4th-place-solution) · 5th [takedarts](https://www.kaggle.com/competitions/hungry-geese/writeups/takedarts-5th-place-solution-geesezero) · 6th [Daewoo Myoung](https://www.kaggle.com/competitions/hungry-geese/writeups/daewoo-myoung-6th-place-solution) · 8th [TCOR3](https://www.kaggle.com/competitions/hungry-geese/writeups/tcor3-8th-place-solution) · 9th [THE GOOSE IS LOOSE](https://www.kaggle.com/competitions/hungry-geese/discussion/255931) · 12th [ironbar](https://www.kaggle.com/competitions/hungry-geese/discussion/255440)
- Lux AI S1: 1st Toad Brigade [writeup](https://www.kaggle.com/competitions/lux-ai-2021/writeups/toad-brigade-toad-brigade-s-approach-deep-reinforc), [code](https://github.com/IsaiahPressman/Kaggle_Lux_AI_2021), [paper](https://arxiv.org/abs/2301.01609) · 2nd [RL is all you need](https://www.kaggle.com/competitions/lux-ai-2021/writeups/rl-is-all-you-need-rliayn-s-approach-online-deep-r) · 8th [A.Saito](https://www.kaggle.com/competitions/lux-ai-2021/discussion/294603)
- Lux AI S2: 3rd [SiestaGuru](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/siestaguru-final-notes-and-parameter-tweaking) · 4th [flg](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/flg-flg-s-approach-deep-reinforcement-learning-wit) · 5th [Harm Buisman](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/409394) · 10th [Deimos](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/deimos-10th-place-deimos-s-rl-approach) · 295th [Scott Goodfriend](https://www.kaggle.com/competitions/lux-ai-season-2/writeups/scott-goodfriend-rl-ppo-self-play-solution-digs-an) · 443rd [whoami](https://www.kaggle.com/competitions/lux-ai-season-2/discussion/404809)
- Lux AI S3: 1st [Flat Neurons](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/flat-neurons-1st-place-approach-by-flat-neurons), [code](https://github.com/tonykozlovsky/lux-ai3-pub) · 2nd [Frog Parade](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/frog-parade-frog-parade-s-solution), [code](https://github.com/IsaiahPressman/kaggle-lux-2024) · 5th [OneUpKiwi](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/oneupkiwi-kiwis-xlstm-agent-5th-place-solution) · 6th [EcoBangBang](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/ecobangbang-ecobangbang-s-approach-yet-another-rl-) · 10th [Boey](https://www.kaggle.com/competitions/lux-ai-season-3/writeups/boey-10th-place-solution-boey-end-to-end-jax-rl)
- Orbit Wars: 1st [Isaiah](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin) · 2nd [simjeg](https://www.kaggle.com/competitions/orbit-wars/writeups/2nd-place-solution-for-orbit-wars) · 3rd [Felix M Neumann](https://www.kaggle.com/competitions/orbit-wars/writeups/3rd-place-ab-in-den-orbit) · 4th [Jake Will](https://www.kaggle.com/competitions/orbit-wars/discussion/723325) · 5th [TonyK](https://www.kaggle.com/competitions/orbit-wars/writeups/orbit-wars-5th-place-solution), [code](https://github.com/tonykozlovsky/orbit-wars-2026-pub) · 6th [flg](https://www.kaggle.com/competitions/orbit-wars/writeups/6th-rl-league-search-with-a-custom-edge-atte) · 7th [Henriksen and Torp](https://www.kaggle.com/competitions/orbit-wars/writeups/7th-place-solution-how-structured-experiments-sa) · 11th [moriiiiiiiiim](https://www.kaggle.com/competitions/orbit-wars/writeups/11th-place-solution-standing-on-the-shoulders-of) · 12th [Fei Wang](https://www.kaggle.com/competitions/orbit-wars/discussion/714276) · 60th [Abhyuday](https://www.kaggle.com/competitions/orbit-wars/writeups/rank-55-solution-a-first-time-rl-practitioners)
- PTCG (simulation rank): 1st [Luca](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000), [code](https://github.com/yijieyuan/kaggle-pokemon-tcg) · 2nd [palsystem](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788449799640) · 3rd [Unown Gradiant](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/team-unown-gradiant-solution-all-decks-on-hand), [code](https://github.com/dipamc/kaggle-ptcg-ai-battle) · 4th [flg](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1782463123738) · 5th [Petit Canard](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787069823045) · 6th [KawattaTaido](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787373273295) · 7th [LumenLiquidity](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/7th-place-solution-for-the-ptcg-ai-battle-challeng), [code](https://github.com/Z3rox-dev/pokemon-tcg-7th-place-transformer-agent) · 8th [やる気元気ミワハルキ](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/8th-place-solution-yaruki-genki-miwa-haruki) · 9th [Rmy](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788435877208) · 10th [Azat Akhtyamov](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787057147099)
- Kaggriculture: 1st [M&M&P&Q](https://www.kaggle.com/competitions/kaggriculture/writeups/1st-place-solution-our-journey-to-becoming-profe) · 2nd [Victor](https://www.kaggle.com/competitions/kaggriculture/writeups/trading-clutch-no-b200) · 3rd [DSM](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-3rd-place-dsm-solution), [code](https://github.com/seven320/kaggriculture-3rd-place-solution) · 4th [Farmcore](https://www.kaggle.com/competitions/kaggriculture/writeups/farmcore-a-one-pass-transformer-trained-on-what-t) · 6th [CDE](https://www.kaggle.com/competitions/kaggriculture/writeups/6th-place-write-up) · 8th [itwastony](https://www.kaggle.com/competitions/kaggriculture/writeups/kaggriculture-8th-place-solution) · 12th [Sayaka Miki](https://www.kaggle.com/competitions/kaggriculture/writeups/12th-place-bc-with-ppo) · 13th [MarvinTMB](https://www.kaggle.com/competitions/kaggriculture/writeups/a-good-league-is-all-you-need) · 22nd [atsushi11o7](https://www.kaggle.com/competitions/kaggriculture/writeups/22nd-place-behavior-cloning-and-ppo-with-diverse)
- Earlier games: Santa 2020 3rd [Coffee Candy](https://www.kaggle.com/competitions/santa-2020/discussion/220634) · 10th [Kun Hao Yeh](https://www.kaggle.com/competitions/santa-2020/discussion/220525) · 16th [I&E](https://www.kaggle.com/competitions/santa-2020/discussion/217020) · ConnectX [Neil Slater](https://www.kaggle.com/competitions/connectx/discussion/151280) · [anti-AlphaZero book](https://www.kaggle.com/competitions/connectx/discussion/310075)

**Papers.** [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z) · [GAIL](https://arxiv.org/abs/1606.03476) · [Lux AI S1 champion](https://arxiv.org/abs/2301.01609)

**Series posts.** [How simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work) · [Imitation from replays](/blog/machine-learning/learn-from-kaggle/game-agents-imitation-learning-from-replays) · [PTCG](/blog/machine-learning/learn-from-kaggle/kaggle-pokemon-tcg-ai-battle-solutions) · [Halite IV](/blog/machine-learning/learn-from-kaggle/kaggle-halite-iv-solutions) · [RPS](/blog/machine-learning/learn-from-kaggle/kaggle-rock-paper-scissors-solutions)

**RL series.** [Atari to AlphaGo](/blog/machine-learning/reinforcement-learning/rl-for-game-playing-atari-to-alphago) · [Nash equilibria for MARL](/blog/machine-learning/reinforcement-learning/nash-equilibria-and-game-theory-for-marl) · [Multi-agent RL fundamentals](/blog/machine-learning/reinforcement-learning/multi-agent-rl-fundamentals) · [TRPO](/blog/machine-learning/reinforcement-learning/trust-region-policy-optimization-trpo) · [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) · [Debugging RL agents](/blog/machine-learning/reinforcement-learning/debugging-rl-agents-common-failure-modes)

**Wave 4 posts.** [Rewards](/blog/machine-learning/learn-from-kaggle/game-agents-reward-design-and-credit-assignment) · [Ladder](/blog/machine-learning/learn-from-kaggle/game-agents-ladder-strategy-and-local-evaluation)
