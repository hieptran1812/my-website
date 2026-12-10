---
title: "ARC-AGI-3 on Kaggle (2026): how the top 10 game agents explored, modelled and played games nobody explained"
date: "2026-12-07"
publishDate: "2026-12-07"
description: "A deep dive into the ARC Prize 2026 ARC-AGI-3 track: turn-based games with no instructions, one RTX PRO 6000, 9 hours. Every top-10 team dissected from its writeup, repos, papers and supplementary sites: Tufa's tested emulator and best-first search, Fields' Codex workspace, the serving stacks that bought tokens, why RL failed, and all 24 published writeups."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "arc-prize", "arc-agi", "arc-agi-3", "agents", "game-ai", "world-models", "exploration", "coding-agents"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 189
---

> **TL;DR.** ARC-AGI-3 gives an agent 110 hidden turn-based games on a 64 by 64 grid, seven numbered actions plus RESET, no instructions and no stated goal, and scores it on how few actions it needs compared with first-time human players. Tufa Labs won the Kaggle track with **72.56** by letting one open model, Qwen3.8-Flash-Next, play through a Python REPL and optionally write its own `world_model.py`: once the model's emulator replayed the level's history exactly, the harness checked every real move against it and searched inside it (best-first, plain BFS as fallback) toward a win or the nearest unknown before a move was spent. Yi-Chia Chen @ Fields Model was 1.4 points behind (71.16, but 1st on the public board at 75.56) with a Codex agent that kept notes, a library and one document per cleared level in a workspace; the gap is inside both teams' run-to-run noise. The next eight teams sat between 59.30 and 53.01, most of them on Daniel Franzen's public Milestone-2 agent, separated mainly by how many tokens they could serve it. **What decided it:** tokens delivered per game, memory that survives context trims, and a model of the game the agent can test. **What failed almost everywhere:** reinforcement learning, both on the language model and as the agent itself, and speed bought by changing what the model says. The 100% prize (USD 700k) stayed unclaimed.

This post is the ARC-AGI-3 half of ARC Prize 2026 in depth. The [ARC Prize 2026 overview](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2026-solutions) covers the whole year in one place, including ARC-AGI-2, where the same model and many of the same teams pushed the winning score to 91.25, and the 706-writeup paper track. The sibling post, [ARC-AGI-2 in 2026](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-2-2026-solutions), does the same for the puzzle track. Here I take only the games.

**Coverage.** I found **24 published ARC-AGI-3 writeups** on Kaggle (21 by the 2026-12-05 count plus three posted after it, including Fields Model's 2nd-place writeup) and read every one. For the top 10 I went past Kaggle to what teams published elsewhere: Tufa Labs' monorepo, vLLM fork and fourteen-page supplementary site (the 108-run ablation sweep, RL results); Chen and Frieder's 72-page preprint and the ARC-Forge code behind Fields Model; NVARC3's harness, config and SGLang fork; the repositories of xz, Zatravkin & co and artificialagencylab (with its technical report); the notebooks of rank 9; and Daniel Franzen's Milestone-2 code and paper-track writeup. Ranks are from the verified Kaggle private leaderboard, which puts Tufa 1st and Fields 2nd (the preprint's "first" is the public board). **24 writeups found, all covered**: the top 10 in one section each, ranks 11 to 20 in a paragraph each, everyone else in one sentence each.

[How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work) explains the agent-not-predictions format; ARC-AGI-3 has no opponent and no ladder, just hidden games played once.

## 1. The game format

![An illustrative ARC-AGI-3 frame with the official action set (ACTION1 to ACTION7, RESET) and the 110-game, 9-hour, one-GPU budget](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-1.webp)

Everything in the figure is official except the drawn game, which is illustrative.

**What the agent sees.** Each step returns "one or more 2D frame arrays plus game-state metadata" ([ARC-AGI-3 game schema](https://docs.arcprize.org/game-schema)). A frame is a grid of at most 64 by 64 cells, each an integer from 0 to 15 (16 colours), origin top-left. Several frames in one response are an animation: an object sliding, a flash on death, a laser crossing the board. The metadata carries the state (`NOT_FINISHED`, `WIN` or `GAME_OVER`), `levels_completed`, `win_levels` (the docs' ls20 example shows 7) and `available_actions`, the subset of actions this game currently accepts.

**The action space.** Every game uses the same interface: `RESET` plus seven numbered actions ([actions reference](https://docs.arcprize.org/actions)). `ACTION1` to `ACTION4` are "semantically mapped to up / down / left / right", `ACTION5` is a game-specific interact (select, rotate, attach, execute), `ACTION6` is a click with x and y in 0 to 63, and `ACTION7` is undo in games that support it. The [Kaggle data page](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/data) states the rule that defines the whole track: the meaning of each action changes from game to game, and "your agent must figure out what each action does through exploration." Nobody tells the agent what the goal is either. The ARC Prize [technical report](https://arcprize.org/media/ARC_AGI_3_Technical_Report.pdf) names four things an agent must do alone: explore, model, set goals, plan and execute.

**Levels.** A game has several levels (the technical report says "at least six" in its design rules but uses five in its scoring examples; its own re86 example has 8). The first level is "a tutorial level and is intentionally easy." A level ends when the win condition is reached; it can also end in `GAME_OVER`, after which only `RESET` is accepted. In Kaggle's competition mode a game reset becomes a level reset, and each game can be opened exactly once: there is no second play of a hidden game, and every game counts whether the agent touches it or not ([competition mode](https://docs.arcprize.org/toolkit/competition_mode)).

**The box.** One notebook, 9 hours, no internet; 110 hidden games, half on the public board and half on the private one; one submission a day and two final picks. The hardware was a choice: CPU, two T4s, a P100, or, added in late April and reserved for this track, an Nvidia RTX 6000 machine (`g4-standard-48`, [starter kit](https://docs.arcprize.org/arc-prize-2026)), which the teams' writeups describe as one RTX PRO 6000 with 96 GB; every top team used it. 25 public games (ar25, bp35, ft09, ls20, vc33 and twenty more) ship with the competition for development, and the report warns they are "intentionally easier" than the private set. 4,923 teams entered ([competition page](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3)).

**Why it is a different problem from ARC-AGI-2.** An ARC-AGI-2 task hands you complete evidence up front (demonstration pairs) and asks for one output; you can verify a candidate program against the demos before you answer. An ARC-AGI-3 game hands you nothing: evidence costs actions, actions cost score, and the agent cannot verify a plan against anything except its own model of the game. The ARC Prize results post puts it plainly: "nobody tells you the rules, or even the goal. You have to try a move, remember what changed, and figure out what to try next." That turns three things that were side issues on ARC-AGI-2 into the main event: **exploration** (which experiments are worth their actions), **memory** (a long game outgrows any context window, so what survives a trim decides whether level 5 knows what level 2 learned), and **a testable world model** (the only verifier you get is one you write).

## 2. How scoring works, with a worked toy

The metric is RHAE, Relative Human Action Efficiency ([methodology](https://docs.arcprize.org/methodology)). Ten members of the public play each game for the first time; for each level, the human baseline $h$ is the upper median of the action counts of those who completed that level (the third-best when four or five finished it). The agent's count is $a$, and $k$ is the number of levels it cleared out of $n$. Reasoning, tool calls and code do not count; only actions that touch the game do.

$$
s_{\text{level}} = \min\left(115,\; 100\left(\frac{h}{a}\right)^{2}\right), \qquad s_{\text{game}} = \min\left(100\,\frac{\sum_{\ell \le k} \ell}{\sum_{\ell \le n} \ell},\; \frac{\sum_{\ell} \ell \cdot s_{\ell}}{\sum_{\ell} \ell}\right)
$$

An uncleared level scores 0. Levels are weighted by their 1-indexed number, so level 5 counts five times as much as level 1, and the first term, the environment cap, limits the game score to the weighted share of the levels actually completed, so 100 is only reachable by clearing the last level. The total is the mean over games. The 115 cap and the upper-median baseline both date from the docs' [changelog](https://docs.arcprize.org/changelog) of April 14, 2026, which raised the per-level cap from 1.0x to 1.15x and replaced the "2nd best human" baseline with the median. The Kaggle data page still shows the older 100% per-level cap, and no official source says which of the two Kaggle's scorer applied.

![Per-level RHAE against actions relative to the human baseline: 115 at the cap, 100 at parity, 25 at twice, 11.1 at three times, 0 if never cleared](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-2.webp)

The square makes the curve above steep: twice the human's actions earns 25, three times earns about 11. But the cliff is at the other end. Here is a toy game with three levels, human baselines of 10, 20 and 30 actions, and three agents:

```python
# Illustrative toy, not any team's code: RHAE for one 3-level game.
def level(h, a):
    return 0.0 if a is None else min(115.0, 100.0 * (h / a) ** 2)

def game(human, agent):
    w = list(range(1, len(human) + 1))
    cleared = sum(i for i, a in zip(w, agent) if a is not None)
    cap = 100.0 * cleared / sum(w)          # environment cap: weight of levels cleared
    return min(cap, sum(i * level(h, a) for i, h, a in zip(w, human, agent)) / sum(w))

human = [10, 20, 30]
for name, agent in {"careful, clears all": [15, 35, 60],
                    "frugal, stuck on 3":  [10, 20, None],
                    "sloppy, clears all":  [30, 60, 90]}.items():
    print(f"{name:20s} {[round(level(h, a), 1) for h, a in zip(human, agent)]} game={game(human, agent):.1f}")
```

```console
careful, clears all  [44.4, 32.7, 25.0] game=30.8
frugal, stuck on 3   [100.0, 100.0, 0.0] game=50.0
sloppy, clears all   [11.1, 11.1, 11.1] game=11.1
```

The frugal agent that never clears level 3 still beats the careful one, because levels 1 and 2 at human pace are worth 50 by themselves (and 50 is also its environment cap, 3 of 6 weight units). And the careful agent beats the sloppy one by clearing the same levels in fewer actions. Both effects matter, but the 2nd-place report measured which one dominated in practice: **84.5% of its cleared level attempts already earned the maximum credit**, so "further gains depended on clearing more levels." That single number explains most of the engineering below. Teams did not optimise actions; they optimised the number of levels cleared per hour of GPU, and that meant tokens.

## 3. The top 20 at a glance

![Private scores of the ARC-AGI-3 top 20, with the ranks that published a writeup marked](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-3.webp)

| Rank | Team | Private | Public rank (score) | One-line mechanism | Published |
|---|---|---|---|---|---|
| 1 | Tufa Labs | 72.56 | 2 (70.24) | Optional self-written emulator, checked moves, best-first search to a win or an `Unknown` | writeup, repo, site |
| 2 | Yi-Chia Chen @ Fields Model | 71.16 | 1 (75.56) | Codex agent in a file workspace, 110 games at once | writeup, preprint, repo |
| 3 | NVARC3 | 59.30 | 3 (60.95) | Franzen's harness hardened; pruned, distilled model; exact engine at 96 games | writeup, code datasets |
| 4 | xz | 56.68 | 4 (58.59) | Indexer-guided KV eviction, parking, restart value (best private run 62.25) | writeup, repo |
| 5 | Grigoriy Zatravkin & co | 55.67 | 6 (54.55) | 110 sessions, live switch from 400 to 512 experts, gated speed-ups | writeup, repo |
| 6 | the last dance | 54.27 | 7 (54.52) | In-domain REAP, own Duck port, cliff compaction, oracle test | writeup |
| 7 | Van-Phuc Huynh & Tran M Tien | 53.99 | 9 (53.12) | ? (forum posts only) | none |
| 8 | mtg | 53.22 | 12 (50.37) | ? | none |
| 9 | All your GPU are belong to us | 53.21 | 11 (51.03) | Franzen's stack at 55 streams, p90 memory gate | notebooks |
| 10 | artificialagencylab.com | 53.01 | 16 (45.41) | Duck port, "thinking is scarce" prompt, pruned 3-bit model | repo, report, paper track |
| 11 | Team Turducken | 51.92 | 5 (56.02) | Notes memory that survives trims (+8.8) | writeup |
| 12 | Michael Poluektov | 50.69 | 18 (43.88) | Own harness, log-probability scheduler | notebook |
| 13 | tascj | 50.35 | 29 (39.88) | ? | none |
| 14 | Majkel1337 | 50.05 | 8 (53.96) | ? (vLLM patch set reused on ARC-AGI-2) | notebook |
| 15 | Md Boktiar Mahbub Murad | 48.66 | 13 (47.29) | ? (Milestone 1 3rd place) | none |
| 16 | 15세 인생 최대의 점수 끌어치기 | 48.63 | 23 (41.38) | ? | none |
| 17 | yktori | 48.08 | 10 (51.04) | ? | none |
| 18 | The ARChitects | 47.23 | 14 (47.19) | ? (Franzen's public agent) | Milestone-2 code |
| 19 | ARCane | 46.77 | 31 (39.32) | ? | none |
| 20 | 復活の混テキスト | 46.36 | 15 (46.82) | Post-WIN banking, serving on Franzen's agent | writeup |

Ranks, scores and team names are from the [Kaggle private leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard); prizes were USD 40k, 15k, 10k, 5k and 5k for ranks 1 to 5. Every team with a writeup runs the same base model, Qwen3.8-Flash-Next (176 billion parameters in the Fields report's count, 48 layers mixing 36 linear-attention layers with 12 sparse-attention layers, 10 of 512 experts per token, a multi-token-prediction draft head and image input). Seven of the eight top-20 writeups descend from Tufa's "Duck", which won Milestone 1: Tufa itself and the last dance through their own branches, five others through Daniel Franzen's public [Milestone-2 notebook](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md). Only Fields Model started elsewhere. The track was an open-source relay, and below the top two the gaps between teams are mostly gaps in serving throughput on top of the same agent (Section 7). Every link for the "Published" column is in the References table.

## 4. The top 10, one game at a time

For each team I describe what its agent does over one game, in order: what it sees, how it explores, how it forms and tests hypotheses about the mechanics, whether it writes an emulator, how it plans, and what survives from one level to the next. Then the model and serving, the budget, the numbers the team reported, and what failed.

### Rank 1: Tufa Labs (72.56)

![Tufa's seal agent on its Pathfinder maze: world model written on level 2, BFS wins at the baseline on levels 3 to 5, game score 95.0](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-4.webp)

Tufa Labs won the Kaggle track at 72.56 private (70.24 public, 2nd on the public board), and took 2nd on ARC-AGI-2 and a paper-track honourable mention, per the [ARC Prize results post](https://arcprize.org/blog/arc-prize-2026-results-analysis). The [Milestone 1 writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/717133) names the authors as Harold Bessis, Jeroen Cottaar, Isaiah Pressman, Dries Smit, Michal Tešnar and Stefano Viel (InfiniteCreativity is the Kaggle account it was posted from, not a person); the [final writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks) was posted by Jeroen Cottaar. ARC Prize's one-line summary: an agent that "could write its own emulator and try out a plan before spending a move in the game."

No team published more: a fourteen-page [supplementary site](https://tufalabs.github.io/arc-writeups/supplementary/overview.html) (harness spec, a 108-run ablation sweep, serving notes, RL results, a verbatim game trace), the MIT-0 monorepo [Tufalabs/arc-prize-2026](https://github.com/Tufalabs/arc-prize-2026) with in-repo evidence files, an Apache-2.0 [vLLM fork](https://github.com/Tufalabs/arc-prize-2026-vllm), the Milestone 1 [duck-harness](https://github.com/Tufalabs/duck-harness) repo and the [final notebook](https://kaggle.com/code/jeroencottaar/tufa-labs-arc3-final-solution). The site says its pages were "written by AI agents and human reviewed". What follows reads it like a paper.

#### Lineage: Duck, a skipped Milestone 2, then the seal

**Milestone 1, the Duck.** The Duck won Milestone 1 at an official 1.21% (a 1.30% run was retracted by Kaggle; the same submission went "as low as 0.77%"), running Qwen 3.6 27B FP8 on the RTX Pro 6000 box. Its shape is the shape of everything later: the game lives in Python variables (`current_frame` with `.ascii` and `.segmentation`, `history`, `valid_actions`) and the model acts by calling `action(...)` from code, so a loop of moves is one tool call. But each Python call started fresh in a sandbox allowlisting 14 standard modules (no numpy, no files), "world model" meant a text note carried in the prompt, and context was capped at 64k with oldest-turn eviction. Its lesson, quoted in ARC Prize's [milestone post](https://arcprize.org/blog/arc-prize-2026-milestone-1): "hand-crafting specific tools for the model did not help, as it seems to hinder the creative abilities of the model." (The Duck repo has no licence file, so I paraphrase it.)

**Milestone 2: not entered.** Milestone prizes required open-sourcing by 30 September, and Isaiah Pressman said in the [ARC Prize interview](https://youtu.be/dXFE6g606UM) that they "did end up opting to not open source for the second milestone because we were worried it was so close to the end of the competition". So the Milestone 2 base most of the field built on is Daniel Franzen's [fork of the Duck](https://github.com/da-fr/arc-agi-3-solution); Tufa's final monorepo contains no Franzen code. The seal is Tufa's own branch.

**Final, the seal.** Its [README](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/README.md) states the purpose: "the duck's control loop over the whale's model-facing surface, built to ask one question the duck could not: does a world model help, holding the surface fixed?"

| Aspect | Milestone 1 Duck | Final seal |
| --- | --- | --- |
| Python | fresh per call, 14 modules, 30 s | persistent kernel per level, numpy, file tools, 180 s |
| World model | text note | `world_model.py`, replay test, per-move check, search |
| Frame feedback | ascii, segmentation | MDL numpy deltas, `describe_animation` |
| Context | 64k, evict to about 32k | 181,184 window, summary at 147,904 |
| Between levels | nothing | reflection, audit, persistent files |
| Model | Qwen 3.6 27B FP8 | Qwen3.8-Flash-Next, pruned `joint205`, NVFP4 |

#### The score history: 1.21 to 72.56

![Tufa's public score climbed from about 0.25 to 70.2 in seven months on a log scale, with speculative decoding the largest single step; filled markers are published values, hollow ones are read off Tufa's chart](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-21.webp)

The writeup's history chart has no data table. Its text gives five values: 1.21 at Milestone 1, "earlier models stayed below 12%", **18.8** for the first Flash-Next runs, **+18.0 points** for speculative decoding, and **70.2** at the code deadline (selected submission 70.24). Everything else in the figure is my reading of the log-scale chart, approximate: about 11 for "telegraphic reasoning" on the 27B, about 27 after "summarizing compaction, image on every prompt", about 45 after speculative decoding, about 52 for the first seal, about 55 with pruning and the trained drafter, about 68 to 70 after the mid-October "INT4 KV, longer context" defaults.

Two caveats from the team frame the chart. "These steps are not controlled comparisons, and repeat submissions of one configuration differ by a few points." And after the deadline the same agent scored 70.92 and 67.56 in two runs on 5 November ([ablations page](https://tufalabs.github.io/arc-writeups/supplementary/arc3_ablations/arc3_ablations.html)), 3.36 apart (my arithmetic). Jeroen Cottaar's reading: "at least half of the improvement is just the base model." The chart agrees: the jump past 12 is a model swap, and the biggest step after it is serving.

#### The harness loop, one game in order

From the [harness spec](https://tufalabs.github.io/arc-writeups/supplementary/harness_arc3/harness_arc3.html), a game is one conversation and one persistent Python kernel per level:

1. **Start.** `world_model.py` holds a working emulator of a *different*, simpler game, so the model learns the contract from code. A level's first prompt carries the palette legend, the board image, the `ascii_grid` and a checklist: orient with `segment(...)`, decide to explore, advance or update the model, then act.
2. **Turns until it acts.** Four tools: `python`, `view_file`, `str_replace`, `create_file`. Inside `python`, `submit_action([...])` works in loops, so a known 300-move plan is one call. A turn ends after the first `python` call that plays moves.
3. **After each batch.** The next prompt lists each move with the cells it changed, describes any unpredicted frame as numpy, and marks moves with animation frames.
4. **Level won.** A reflection turn runs (tools, no actions); then the namespace and `history` reset while files and conversation survive.
5. **Budgets.** A strategy audit fires once a level has spent 300,000 tokens; at 147,904 prompt tokens the context is compacted.

UNDO is not offered in the shipped config; the writeup says it "complicates the world-modeling tooling and showed no performance gain", and the design doc explains why: recording moves in `state` "makes states path-dependent, which defeats the search's dedup."

#### Observation design: palette, image, segmentation, MDL frame deltas

**What it is.** The board arrives four ways: a palette legend, a 512 by 512 image (8x upscale, no axis labels) on every prompt, `ascii_grid` text with one letter per colour and numbered rows, and `segment(grid)`, which returns 4-connected same-colour objects with a translation-invariant shape hash, bounding box, boundary and adjacency. The new piece is the frame delta: an unpredicted frame is described as numpy that rebuilds it from a known frame, executed before it is shown and ending in an assert, so it is exact. The writeup's example from ls20:

```python
g = history[-2].frame.grid.copy()
g[5:10, 29:34] = 3  # cleared behind the move below
g[10:15, 29:34] = history[-2].frame.grid[5:10, 29:34]  # moved down 5 (colors: 9, 12)
g[61:63, 31:33] = 3
assert (g == history[-1].frame.grid).all()
```

[framediff](https://tufalabs.github.io/arc-writeups/supplementary/harness_framediff/harness_framediff.html) chooses it by minimum description length, after Ferré's [MDL work on ARC](https://arxiv.org/abs/2311.00545): each transform has a bit cost (a cell 4, a rectangle 6, a block move 10, a line 12), the search is greedy, and shifts for all 4,096 offsets come from FFT cross-correlation. The reference frame is the cheapest after a handicap: the model's own wrong render +0, the previous frame +10, the level start +20. Descriptions over 150 bits (50 once a world model passes) are withheld.

**Why it was built.** Tufa measured their own logs: of 466 `world_model.py` versions, 62% started from a copy of the opening frame and painted on top, "so `g[dst] = a[src]` is the model's own idiom", and in one trace 22% of all reasoning was decoding pixels by hand.

**What the ablations say.** In the 108-run sweep, image off cost −2.7 ± 1.6, frame differences off −0.7 ± 1.6, segmentation off +0.7 ± 1.6. Each channel matters when the others are missing: image off is −6.2 ± 2.4 with no world model and no files, but −0.8 ± 3.0 in the shipped agent ("what the image is worth across harnesses, and not ... what it adds to the submitted one"); frame differences are −4.0 ± 2.4 without world model and files, +0.9 ± 2.9 in the shipped agent. Animations were priced in the repo's [evidence file](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/evidence.md) on three games, 30 passes, no world model:

| Animation arm | Mean score |
| --- | --- |
| unmarked | 23.96 |
| marks alone | 28.25 |
| marks, description on request (shipped) | 33.74 |
| marks, described automatically | 26.71 |

**Assessment.** The stack is deliberately redundant, so no single channel prices high in the full agent. The telling result is that automatic animation descriptions lost to on-request ones: unrequested information crowds out the reasoning in progress. The executable, self-verifying delta is the most transferable idea here.

#### The world-model contract and `test_world_model`

**What it is.** `world_model.py` survives levels and defines `initial_state()` (with `outcome='playing'` and a numeric `energy`), `do_move(state, move)` (raising `Unknown(reason)` for an effect never observed), `render(state)` (a 64 by 64 int8 board where −1 is a wildcard) and optionally `distance_to_win(state)`. `Unknown` on a move already seen fails the test, and the prompt adds: "A world model that simply replays the history without implementing the rules behind them is unacceptable." The seed file emulates a toy game (LEFT and RIGHT recolour a square, an energy bar drains, an unexplained marker renders as −1). `test_world_model()` reloads the files, replays the level's history through `do_move`, and compares every frame with one function ([`harness/test.py#L1389-L1411`](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/src/seal/harness/test.py#L1389-L1411), MIT-0, docstring dropped):

```python
def match_frame(
    ns: dict[str, Any], state: dict[str, Any], predicted: np.ndarray, actual: np.ndarray, rules: MatchRules
) -> FrameMatch:
    mask = _wildcard_mask(predicted)
    missed = int(np.sum((predicted != actual) & ~mask))
    if missed <= rules.pixel_tolerance:
        return FrameMatch(passed=True, missed=missed)
    matches = _energy_matches(ns, state, actual, rules.pixel_tolerance)
    if not matches or rules.strict_energy:
        return FrameMatch(passed=False, missed=missed, hint=_energy_match_hint(state.get(ENERGY_KEY), matches))
    energy = _closest_energy(state.get(ENERGY_KEY), matches)
    probe = copy.deepcopy(state)
    probe[ENERGY_KEY] = energy
    try:
        rendered = _render_grid(ns, probe, actual.shape[0], actual.shape[1])
        missed = int(np.sum((rendered != actual) & ~_wildcard_mask(rendered)))
    except Exception:
        missed = 0
    return FrameMatch(passed=True, missed=missed, energy=energy)
```

The first two lines count wrong cells while ignoring every −1: a partial emulator is graded only on what it claims. Within the pixel tolerance (shipped at 0) the frame passes. Otherwise the harness asks whether *some* energy value would make it pass, since energy bars are hard to model exactly, and unless the model opted into strict energy it re-renders at the closest such value and passes. Only a frame failing both ways fails, with a hint. The test also replays twice on one namespace to catch state leaking through globals.

**Why it worked here.** ARC-AGI-3 is deterministic and pixel-observed, so replay is a complete, free oracle: no judge model and, by decision, "no confidence is reported". The wildcard and loose energy make it strict on rules and lenient on cosmetics.

#### The per-move check: `WorldModelStop`

![On a toy board, the replay test rejects a sliding rule at turn 1, and the per-move check stops a 7-move batch after one move when the door opens unexpectedly](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-23.webp)

Once the model passes, every executed move is checked. The stepped batch inside `submit_action` ([`harness/game.py#L1315-L1346`](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/src/seal/harness/game.py#L1315-L1346), MIT-0, trimmed of the mandatory branch and casts):

```python
        failing = gate.before_first_move()
        if failing is not None and gate.mode == "optional":
            return _received(submit(normalized_actions))
        ...
        gate.pre_move()
        reply = gate.host_stepped(normalized_actions)
        while True:
            paused = isinstance(reply, dict) and bool(reply.get("paused"))
            res = _received(reply)
            if not paused:
                return res
            note = gate.after_move()
            remaining = int(reply.get("remaining") or 0)
            if note is not None:
                raise WorldModelStop(
                    f"Your world model mispredicted history[-1]: {note}"
                    + _stopped(gate.host_stop("world_model_mismatch", note))
                )
            if gate.declined is not None and remaining:
                raise WorldModelStop(
                    f"Your world model declined to predict history[-1]: {gate.declined}. "
                    "The move was executed, but nothing further runs in this cell."
                    + _stopped(gate.host_stop("world_model_unknown", gate.declined))
                )
            gate.pre_move()
            reply = gate.host_continue()
```

`before_first_move` silently re-tests the model; in optional mode a failing model means the batch runs unchecked, so the check never taxes an agent that chose not to model. With a passing model the host plays one move and pauses, `after_move` compares prediction with reality, and a mismatch raises `WorldModelStop` and drops the rest. An `Unknown` lets its own move play (the game is the oracle) and stops the next.

**Assessment.** The writeup's phrase is exact: "a wrong idea costs one action instead of the rest of the sequence". Scoring squares the action ratio, so a long plan on a wrong rule is a disaster, and this turns it into one move plus a precise error. In the [Pathfinder trace](https://tufalabs.github.io/arc-writeups/supplementary/arc3_example_trace/arc3_example_trace.html), "the harness's check stopped its first batch after one move, because the world model drew the next frame wrong, and the model fixed that." A few dozen lines, and it transfers to any agent that has a simulator.

#### The search: best-first to a win or an `Unknown` boundary

![On the toy board BFS cannot reach the goal because the door's rule is unknown, so it returns the nearest Unknown cell one move away; after the key rule is learned it finds an 8-move win](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-24.webp)

After a `python` call whose last `test_world_model()` passed and which played no moves, the harness re-tests in the REPL, re-tests in a spawned child (a disagreement "ends the game ... a harness fault"), searches in the child, replays the found path through the kernel's model, and reports target, length and completeness. The planner ([`search.py#L112-L127`](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/src/seal/search.py#L112-L127), MIT-0):

```python
def make_planner(seconds: float, memory_bytes: int) -> BFSPlanner:
    """The planner a search runs: a win or a boundary only (``mode_max=0``),
    bounded by ``seconds`` and by memory under the child's cap.

    The repetition check is off (``allow_repetition=None``): it throws away a
    win whose path shows one board more than three times while hidden state
    changes, which a real game can require, and the seal has no evidence yet
    that the paths it rejects are wrong more often than right
    (2026-09-17)."""
    return BFSPlanner(
        mode_max=0,
        allow_repetition=None,
        max_duration=seconds,
        memory_limit_bytes=memory_bytes - MEMORY_HEADROOM_BYTES,
        move_lister=MoveLister(max_clicks=MAX_CLICKS),
    )
```

Targets are a win or a boundary: a move answered with `Unknown`, a move whose code raises, or (click games) a state that does not render. Limits: 130 s and 2 GiB per search, with 512 MiB headroom so the planner's own check fires at 1.5 GiB and the child's `RLIMIT_AS` is the backstop; at most 12 searches at once. Model-written code runs only in the child, so a runaway emulator cannot take down the game or the node. For clicks, one candidate per 4-connected same-colour region at its centroid, the 100 largest kept; RESET and UNDO never expanded.

The heap is keyed `(priority, cost, counter)` with `distance_to_win` as priority ([`planner.py#L633-L651`](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/src/seal/planner.py#L633-L651), MIT-0):

```python
        def priority(s: dict[str, Any]) -> Any:
            if not progress.best_first:
                return 0
            try:
                d = model.distance_to_win(s)
            except Exception as e:
                progress.disable_best_first(f"distance_to_win raised: {type(e).__name__}: {e}")
                return 0
            if d is None:
                progress.disable_best_first("distance_to_win is not defined by this model")
                return 0
            if not isinstance(d, numbers.Real):
                progress.disable_best_first(f"distance_to_win returned non-numeric (got {type(d).__name__})")
                return 0
            return d
```

With a working heuristic the search is greedy best-first; if it is missing, raises or returns junk, best-first is switched off with a note and every priority is 0, "exactly a plain BFS". So Tufa's "BFS" is literal only in that fallback. It is also anytime-optimal: the first win is recorded, not returned, and search continues up to 60 more seconds for a cheaper one, so the report can say the path is "the fewest your model allows" (15, 60, 86 and 304 moves in the Pathfinder trace).

**Why the boundary target is the clever part.** When no win is reachable, the emulator plans the cheapest route to the nearest thing it does not understand, and the prompt tells the model to use that: "The automatic BFS search will guide you to an `Unknown` exception if no path to a win is found, so you can use this to mark states where you will learn something useful." Exploration falls out of planning, aimed where knowledge is missing.

#### A runnable toy of the mechanism

This is an illustrative toy, not Tufa's code. A 7 by 5 board has a key that opens the door in front of the goal. After six exploratory moves, a "slide until the wall" model fails the replay; a one-step model passes but raises `Unknown` on the key and door, so BFS returns the nearest boundary; a guessed key rule passes the history but the per-move check stops a 7-move batch after one move; the corrected rule passes and BFS finds the win (figures 23 and 24 draw the same board).

```python
from collections import deque
LEVEL = ["#######", "#P..#G#", "#.#.D.#", "#K#.###", "#######"]
MOVES = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}
class Unknown(Exception): pass

def parse(rows):
    pos = next((r, c) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch == "P")
    return {"pos": pos, "key": False, "door": False, "outcome": "playing"}

def render(s):
    g = [list(r.replace("P", ".")) for r in LEVEL]
    if s["key"]: g[3][1] = "."
    if s["door"]: g[2][4] = "."
    r, c = s["pos"]; g[r][c] = "P"
    return ["".join(row) for row in g]

def true_step(s, m):                       # the real game (hidden from the agent)
    r, c = s["pos"]; dr, dc = MOVES[m]; ch = LEVEL[r + dr][c + dc]
    if ch == "#" or (ch == "D" and not s["door"]): return
    s["pos"] = (r + dr, c + dc)
    if ch == "K": s["key"] = s["door"] = True
    if ch == "G": s["outcome"] = "won"

def cell(s, r, c):                         # what the model believes is on a cell
    ch = LEVEL[r][c]
    if ch == "K" and s["key"]: return "."
    if ch == "D" and s["door"]: return "."
    return ch

def model_slide(s, m):                     # wrong rule: you slide until a wall
    dr, dc = MOVES[m]
    while cell(s, s["pos"][0] + dr, s["pos"][1] + dc) in ".PG":
        s["pos"] = (s["pos"][0] + dr, s["pos"][1] + dc)

def model_step(s, m, on_key=None):         # one cell per move, walls block
    r, c = s["pos"]; dr, dc = MOVES[m]; ch = cell(s, r + dr, c + dc)
    if ch == "#": return
    if ch in "KD" and on_key is None: raise Unknown(f"never stepped on {ch}")
    if ch == "D": return                   # closed door blocks (guess models)
    s["pos"] = (r + dr, c + dc)
    if ch == "K": on_key(s)
    if ch == "G": s["outcome"] = "won"

def key_vanishes(s): s["key"] = True                      # guess: door stays shut
def key_opens_door(s): s["key"] = s["door"] = True        # learned rule

def test_world_model(model, history):
    s = parse(LEVEL)
    for i, (m, frame) in enumerate(history, 1):
        try: model(s, m)
        except Unknown as e: return f"FAIL turn {i}: Unknown on an observed move ({e})"
        diff = sum(a != b for ra, rb in zip(render(s), frame) for a, b in zip(ra, rb))
        if diff: return f"FAIL turn {i} ({m}): {diff} cell(s) mispredicted"
    return "PASS"

def bfs(model, start):                     # target: a win, or the nearest Unknown
    frontier, seen = deque([(start, [])]), {(start["pos"], start["key"])}
    while frontier:
        s, path = frontier.popleft()
        for m in MOVES:
            t = dict(s)
            try: model(t, m)
            except Unknown: return "boundary (Unknown)", path + [m]
            if t["outcome"] == "won": return "win", path + [m]
            k = (t["pos"], t["key"])
            if k not in seen: seen.add(k); frontier.append((t, path + [m]))
    return "nothing reachable", []

def play_checked(model, game, plan, history):  # per-move check (WorldModelStop)
    pred = dict(game)
    for n, m in enumerate(plan, 1):
        try: model(pred, m); declined = False
        except Unknown: declined = True
        true_step(game, m); history.append((m, render(game)))
        if declined: return f"stopped after move {n}: model declined (Unknown)"
        if render(pred) != render(game): return f"WorldModelStop after move {n} of {len(plan)}: mispredicted"
    return f"played all {len(plan)} moves, outcome={game['outcome']}"

game, history = parse(LEVEL), []
for m in ["RIGHT", "RIGHT", "UP", "LEFT", "LEFT", "DOWN"]:  # exploration, real actions
    true_step(game, m); history.append((m, render(game)))
print("explored 6 moves; player now at", game["pos"])
print("slide model:", test_world_model(model_slide, history))
print("step model :", test_world_model(model_step, history))
kind, path = bfs(model_step, dict(game))
print("BFS in step model ->", kind, "via", " ".join(path))
guess = lambda s, m: model_step(s, m, key_vanishes)
print("guess model:", test_world_model(guess, history))
plan = ["DOWN", "UP", "UP", "RIGHT", "RIGHT", "DOWN", "DOWN"]  # grab key, then search the dead end for another exit
print("hand plan under guess:", play_checked(guess, game, plan, history))
learned = lambda s, m: model_step(s, m, key_opens_door)
print("guess model now:", test_world_model(guess, history))
print("learned model  :", test_world_model(learned, history))
kind, path = bfs(learned, dict(game))
print("BFS in learned model ->", kind, len(path), "moves:", " ".join(path))
print(play_checked(learned, game, path, history), "| total actions:", len(history))
```

Run with `python3 -I`:

```console
explored 6 moves; player now at (2, 1)
slide model: FAIL turn 1 (RIGHT): 2 cell(s) mispredicted
step model : PASS
BFS in step model -> boundary (Unknown) via DOWN
guess model: PASS
hand plan under guess: WorldModelStop after move 1 of 7: mispredicted
guess model now: FAIL turn 7 (DOWN): 1 cell(s) mispredicted
learned model  : PASS
BFS in learned model -> win 8 moves: UP UP RIGHT RIGHT DOWN RIGHT RIGHT UP
played all 8 moves, outcome=won | total actions: 15
```

The output is the seal's loop in miniature. Passing the history does not make a model right (the guess passes); the per-move check catches it after one move instead of seven, the surprise becomes history, and the guess now fails at turn 7 while the corrected rule passes. With no win reachable, BFS sent the agent to the one cell it did not understand.

#### Between levels: reflection, audit and compaction

**Reflection.** After each level won except the last, a side turn with tools but no `submit_action` asks three questions ([`prompts.py#L1325-L1339`](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/src/seal/prompts.py#L1325-L1339), MIT-0, excerpt):

```python
    reflection_questions: str = (
        " Then answer these questions:\n\n"
        "(1) Which mechanics are proven, based on what evidence?\n"
        "(2) Which mechanics are hypothesized (i.e. holding up so far but not yet proven)?\n"
        "(3) What learnings do you want to keep in mind for future levels? Consider how to read the board, how to "
        "find mechanics, and how to find winning strategies."
    )
```

The questions separate evidence from belief, which is what the next level needs; its prompt warns "Actions that seemed inert on previous levels may not be now; retest your assumptions." The turn gets 40,000 extra tokens of window so nothing compacts inside it. Then the kernel resets but files persist, for a reason worth keeping: "A world model is a claim about the game and has to outlive the level that taught it, which is why files survive. A turn list is a claim about one level's board, which is why `history` does not."

**Audit and compaction.** A level unbeaten after 300,000 tokens gets one audit turn ("If the rules are clear but your plans keep failing, search over your model instead of planning by hand"). Compaction triggers at 181,184 − 32,768 − 512 = 147,904 prompt tokens ([`agent.py#L5336-L5341`](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/src/seal/agent.py#L5336-L5341), recomputed). The model writes a six-part summary (tested rules, key observations, board state, Python and files in use, open questions, next step) targeting 181,184 / 16 = 11,324 tokens, and the rebuilt context ends with the full `world_model.py`.

**What the ablations say.** In the sweep, reflection off was −0.9 ± 1.5 and the audit −0.1 ± 1.6, both noise. Compaction was not ablated on ARC3 ("code limitations"), but on ARC2 summaries beat the Duck's pruning by 4.7 ± 1.4. One prompt line was priced on sb26 (30 games per arm): the `winnable_line`, which by its name I read as the "Every level can be won with the objects and actions it gives you" sentence.

| sb26, 30 games per arm | With the line | Control |
| --- | --- | --- |
| Level 5 beaten, of plays reaching it | 16 of 28 | 6 of 28 (Fisher p = 0.013) |
| Full-game wins | 13 | 4 |
| Mean score | 38.3 | 19.8 |

**Assessment.** Side turns are cheap insurance the sweep cannot tell from zero. The measured memory lever is compaction quality, measured on the other track. And one sentence telling the model that "impossible" means a wrong assumption nearly doubled a hard game's score.

#### Scheduling and budget

On Kaggle 80 games hold engine slots; a freed slot goes to the waiting game that has spent the fewest tokens in total. From [`presets.py#L297-L311`](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/src/seal/presets.py#L297-L311) and the rank key in [`platypus/solver.py#L164-L167`](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/platypus/src/platypus/solver.py#L164-L167) (MIT-0, abridged):

```python
        # More games than slots against a deadline is the one shape where who
        # holds a slot is worth asking. A per-level cap frees a slot by ENDING
        # a game and forfeiting what it would still have scored; ranking frees
        # the same slot by deprioritising, at no cost ...
        agent.run_config.slot_policy = "least_game_tokens"
        agent.max_tokens_per_level = None
        # The same notebook submitted repeatedly varies its play order.
        agent.run_config.shuffle_games = True

    if config.slot_policy == "least_game_tokens":
        return lambda key, hints: (int(hints.get("game_tokens", 0)), int(key))
```

The comment is the argument: a per-level cap frees a slot by killing a game and forfeiting its remaining score, ranking frees it for free. So on Kaggle the cap is off (175,000 per level on their cluster) and the key is total spend with a game-id tie-break. Rank never preempts; games start 30 s apart so compactions do not arrive in one wave; queued games keep their KV in a 50 GiB host tier instead of re-prefilling.

**Budget.** The writeup reports "an average ~3200 tokens per second over a 9-hour submission", calling it "lower than several competitors'" because of "FP4 rather than INT3 weights (an opportunity we missed)" and long contexts. That 3,200 is the writeup's figure; the repo measures only earlier or partial stacks (1,875 to 1,916 tok/s over two 9-hour runs of an earlier stack, 3.36K for the final kernel stack on one short pair). At 3,200 tok/s, 3,200 × 32,400 / 110 is about 0.94 M tokens per game (my arithmetic, an upper bound since play starts 457 s after boot). The box: one RTX PRO 6000 (95 GiB), 175 GiB host, 9 hours, 110 games.

#### Model and serving

Tufa calls serving "a critical part of our score" ([serving page](https://tufalabs.github.io/arc-writeups/supplementary/throughput_and_serving/throughput_and_serving.html)).

**Pruning.** Flash-Next routes 10 of 512 experts per layer plus a shared one. [REAP](https://arxiv.org/abs/2510.13999) scores each expert by mean gate-weighted output norm on 72 calibration games (25 public plus 11 hard own games, two passes) and keeps 307 per layer. Learned per-expert dials, distilled by KL against the 307 model on 3,200 rows of ARC play on 8 B200s for 800 updates (routers and a rank-8 LoRA on shared expert and attention trained jointly), then cut unevenly to 108 to 268 per layer, 205 on average per the writeup. That frees about 11.8 GiB for KV; "the 205-expert cut plays slightly worse than a 307-expert one, but its faster card more than makes up for it." The repo's B200 table ([`flash_optimization.md`](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/ullm/flash_optimization.md), older duck, official 25):

| Arm | Seeds | Mean score | Welch p vs e307 |
| --- | --- | --- | --- |
| e307 (60% of experts, baseline) | 20 | 28.19 | |
| e256 (50%) | 20 | 24.42 | 0.0006 (e307 better) |
| 7 routed experts per token, not 10 | 4 | 19.11 | 0.0054 (e307 better) |
| unpruned RadixArk NVFP4 | 4 | 25.27 | 0.0253 (e307 better) |

Pruning to 60% *beat* no pruning (more games fit on the card), cutting to 50% or dropping active experts hurt. On the deployed cells, ARC3-calibrated REAP-307 scored 58.93 against 56.89 for e307.

**Quantisation and host memory.** Experts are NVFP4. Two tables live in pinned host memory: the 47.68 GiB PLE n-gram table ("cannot be moved, since the checkpoint is larger than the card"), read through UVA a layer ahead, and the 1.18 GiB input embedding shared with the drafter. The sparse-attention KV cache is INT4 per token and head after a [randomized Hadamard rotation](https://arxiv.org/abs/2404.00456) that spreads outlier channels (288 bytes a cell against FP8's 544); the fork rotates the query into the same basis and the output back. GDN recurrent state is bf16, the indexer key cache FP8.

**Speculative decoding.** The MTP head drafts 3 tokens (4 led by 2 to 3% on public games, but "those games are easier than the hidden set and inflate acceptance"). It was fine-tuned on 34.3 M tokens of their agents' play, 124 updates, about 95 minutes on 8 B200s, with a 16,384-token draft vocabulary; ARC3 acceptance went from 1.81 to 2.00 tokens per draft. For the hybrid's recurrent layers they ported [RecoverSSM](https://github.com/vllm-project/vllm/pull/51855) (+17.6% KV pool on B200). Background: this blog's posts on [rollback with recurrent state](/blog/machine-learning/inference-engineering/speculative-decoding-and-rollback-with-recurrent-state) and [KV cache quantisation](/blog/machine-learning/inference-engineering/kv-cache-quantization-fp8-int8-and-the-accuracy-cliff).

**The fork.** [`TUFA.md`](https://github.com/Tufalabs/arc-prize-2026-vllm/blob/a1edcd2caf6c3d3521aaac063004c49ef7f9ffcd/TUFA.md): vLLM v0.29.0 plus one commit carrying the INT4 and FP8 per-token-head KV formats, per-layer expert counts (what lets the uneven 205 cut load), the 16k draft vocabulary scattered into the full one, RecoverSSM for GDN, host-resident PLE and embedding, a race fix in upstream's top-k/top-p kernel, and an opt-in kernel stack. Measured on the RTX, each against its day's config:

| Technique | Gain |
| --- | --- |
| Recurrent state bf16 instead of fp32 | +36% generated tokens |
| INT4 KV instead of FP8 | +31.4% generated tokens |
| Speculative decoding (traffic replay) | 1,463 → 2,216 tok/s (+51%) |
| Kernel stack (stand-in checkpoint) | 2.84K → 3.36K tok/s (+18.3%) |
| Host KV tier | without it "about 20 times slower" |

**Assessment.** The +18.0-point step from speculative decoding is the clearest evidence in this competition that, at this budget, tokens are score. Each trick is standard; the engineering is stacking a dozen on a hybrid MoE with recurrent layers inside one card. The INT3 weights Tufa says it missed are what Fields shipped.

#### The 108-run sweep and the other ablations

![The 108-run sweep: only the world-model settings, the board image and the stated costs move the score with a 95% interval that excludes zero](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-22.webp)

**Design.** Each run played 32 games (21 public, dropping four that "score near 100 whatever the settings", plus 11 of their own), weighted so an earlier agent reproduced its real 5-hour and 9-hour scores (38.89, 68.91), on B200s under a simulated Kaggle clock, read at 8 h 40 min, fitted by OLS with HC3 errors (R² 33%). Runs averaged 62.2 (SD 4.4) and were still gaining 2.3 points an hour. From the [ablations page](https://tufalabs.github.io/arc-writeups/supplementary/arc3_ablations/arc3_ablations.html):

| Parameter | Submitted | Alternative | Δ at 8:40 (95% CI) | Runs |
| --- | --- | --- | --- | --- |
| World model | optional | mandatory | −3.5 ± 2.0 | 27 / 27 |
| | | none | −2.7 ± 2.1 | 27 / 27 |
| | | none, no file tools | −4.2 ± 2.0 | 27 / 27 |
| Board image | on | off | −2.7 ± 1.6 | 54 / 54 |
| Segmentation | on | off | +0.7 ± 1.6 | 54 / 54 |
| Frame differences | on | off | −0.7 ± 1.6 | 55 / 53 |
| Level reflection | on | off | −0.9 ± 1.5 | 53 / 55 |
| Strategy audit | on | off | −0.1 ± 1.6 | 56 / 52 |
| Stated costs | stated | not stated | −1.9 ± 1.6 | 56 / 52 |

**Interpretation.** The world model carries the result, but not as "the emulator wins games". Mandatory loses because forcing a passing model before multi-move play burns hours (it trails by about 7 points at 3 hours, 2.4 by 10). Runs with *no* world model lead early, by up to 2.7 to 3.9 points around 2 hours; optional passes them at 5 to 6 hours and leads by 3.8 to 5.7 at 10. Actions per run show the mechanism: about 41,000 to 45,000 without a world model, 23,000 optional, 16,000 mandatory. Its value is action efficiency on deep games, which the scoring squares; the agent chose to use one on about half its games. Dropping file tools cost a further −1.5 ± 2.2, so persistent notes carry part of the apparent world-model value. Stated costs (p = 0.023) is borderline after correcting for nine comparisons; segmentation, frame differences, reflection and audit are noise. What surprised the team: the all-submitted fit is 67.5 ± 2.3, yet "only one run drew all seven submitted levels, and it scored 62.0". They also flag the limits: the clock model predates the final serving stack, and the simulator had no 80-slot cap.

**The repo's earlier sweep reads differently.** Seal sweep 1 in the evidence file, reconstructed from its prose:

| Arm | Sweep score | Official 25, equal weight |
| --- | --- | --- |
| mandatory | 55.9 | 64.5 |
| no world model | 60.6 | 72.4 |
| optional | 65.4 | 72.1 |

"No world model and optional do not separate on the official 25 (−0.2 at the cut, p 0.91); optional's edge on the sweep score is the hard games' (+9.5 at the cut, p 0.016)." On public games the emulator is worth nothing; its value sits in hard games.

**Harness comparison** ([page](https://tufalabs.github.io/arc-writeups/supplementary/harness_comparisons/harness_comparisons.html), 25 official games): the seal scored 66.7% at 347K mean tokens, Qwen Code 34.8%, ARC Prize's adapter 0.170% on the same model family, and GPT-6.1 (Sol) through the adapter 54.8% before being stopped for cost. At matched tokens the seal still led Qwen Code (47.3% vs 34.8% at 231K), but Sol led the seal at about 115K tokens (54.8% vs about 18.0%). Tufa's conclusion: a harness must be descriptive, powerful and flexible, and "flexible" is literally the mandatory row above.

#### RL: the keystone that did not hold

![RL lifted Qwen3.8-27B from 9.4 to 22.1 on held-out generated games, but on Flash-Next PPO, half-lr PPO and DPPO all landed within noise of the 45.5 base](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-25.webp)

"We expected reinforcement learning to be the keystone of our submission, and spent the bulk of our time and resources across ARC2 and ARC3 on this." The repo has PPO, GRPO, Dr. GRPO and DPPO, which replaces PPO's clipped ratio with a hard mask dropping tokens whose probability already moved more than 0.15 in the advantage's direction, times a detached importance weight capped at 5 ([`policy_update.py#L31-L51`](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/training/training/policy_update.py#L31-L51)). Results ([RL page](https://tufalabs.github.io/arc-writeups/supplementary/rl_training/rl_training.html)):

| Model and set | Base → RL | p |
| --- | --- | --- |
| 27B, training games (25) | 3.02 → 11.9% | 2.15e-06 (Holm) |
| 27B, held-out games (43) | 9.4 → 22.1% | 3e-06 (Holm) |
| Flash-Next, PPO (25 official × 4 seeds) | 45.5 → 45.9% | 0.866 |
| Flash-Next, half-lr PPO | 45.5 → 44.2% | 0.608 |
| Flash-Next, DPPO | 45.5 → 45.1% | 0.919 |

Every Flash-Next interval spans zero (PPO +0.44 [−4.77, +5.73]), and that study was in-sample with only 4 updates per variant. Single-game GRPO collapsed (5.04 → 4.59 → 0.071% at updates 0, 46, 206), and the RL-trained 27B submitted on 17 September scored 4.05% against about 10.5% for the untrained Duck. The repo's run log names entropy collapse as "the universal failure mode".

**Why: the continuation diagnostic.** Replaying the first response of successful and failed attempts from the same state and letting the model continue:

| First response replayed | Continuations | Wins | Rate |
| --- | --- | --- | --- |
| From a successful attempt | 592 | 296 | 49.8% |
| From a failed attempt | 594 | 279 | 46.9% |

A +2.91-point difference, 95% interval [−2.01, +7.88]. Tufa: "Different actions from the same state lead to nearly the same chance of winning, which suggests little signal for RL to reward. ... We read Flash-Next's failure as coming less from a bad strategy than from not having the right priors or committing to the wrong hypothesis."

**Assessment.** The most useful negative result of the competition. RL worked where the base model was weak (27B, +12.7 on held-out games) and vanished on a strong one, and the diagnostic says why: once the policy is good, single actions barely move the outcome, so the reward has nothing to credit. Fields' RL on ARC-AGI-3 also landed within noise; two teams with real budgets converging is stronger evidence than either alone.

**Other failures.** Telegraphic reasoning bought about 8 leaderboard points on the 27B by prompt injection but could not be triggered reliably on Flash-Next. Per-phase temperatures: "no benefit" (shipped: 0.6, top-k 194, effort `xhigh`). Distilling Kimi K3.1 Pro "scored below our submission on the leaderboard". Pixel tolerance from 4: noise. One submission stopped after 3 h 32 min and scored 19.07, cause unknown. Never tried: a reviewer agent, retry from a conversation checkpoint, world models covering all levels.

#### Assessment

**Where 72.56 came from.** Mostly the model and its serving: below 12 on the 27B, 18.8 on the first Flash-Next runs, +18.0 from speculative decoding alone, more from pruning, INT4 KV and the drafter, and the team's own estimate that "at least half of the improvement is just the base model." The harness is a floor (34.8% in Qwen Code, 0.17% in ARC Prize's adapter on the same model), but inside a good harness the components are small: world model 2.7 to 3.5 points, board image 2.7, the cost statement 1.9, everything else within a point of zero. The emulator is a genuine idea (tested by replay, checked per move, searched to the nearest unknown), and its measured value is a few points concentrated on hard, deep games.

**Is the 1.4-point win over Fields signal?** Tufa 72.56 and Fields 71.16 private is a gap of 1.40; on the public set Fields led by 5.32 (75.56 vs 70.24, my arithmetic). Both teams report noise far larger: Tufa's same agent scored 70.92 and 67.56 two days apart, and Fields' selected notebook ranged 71.07 to 77.01 over three runs, with about 3.8 points of standard error between single runs. A private score is one draw, so the two are statistically tied and Tufa holds the private draw. If anything systematic favoured Tufa on the hidden set, it is what their evidence points at: the world model's edge lives in hard games (+9.5 there in seal sweep 1, nil on the public 25), and they tuned for a harder hidden set (3 drafts, not 4, for that reason). Plausible, not measured.

**What transfers.** An executable world model that the agent tests by replay against recorded history, with a wildcard for what it does not understand: hypotheses become checkable claims at zero judge cost. A per-step check that stops at the first surprise. Search that targets the nearest unknown when no goal is reachable. Throughput work (pruning on your own traffic, KV quantisation, a drafter tuned on your own outputs), which bought more here than all the harness cleverness. And the method: price components with a sweep of full simulated runs, because single submissions differ by more than most effects. Tufa's rule sums it up: "explain the task, provide the tools, and then get out of the model's way as much as possible."

### Rank 2: Yi-Chia Chen @ Fields Model (71.16)

![The Fields Model workspace for one game: the act command, the read-only record, and the agent's notes, library, scripts and level documents](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-5.webp)

First on public (75.56), second on private, and the best-documented solution of the year. Yi-Chia Chen's [2nd-place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-2nd-place-solution) is only about selection noise. The agent is in a 72-page technical report with Simon Frieder, [No Silver Bullets for Top-Ranked ARC-AGI-2 & 3 Agents](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf) (the preprint; ARC-AGI-3 is Section 5, pp.14 to 19, plus Sections 9 and 11). An earlier 85-page version sits in the repo as [paper.pdf](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/paper.pdf) with table numbers one lower from Table 4 on; every table number below is the preprint's. The code of all four finals is MIT-0 at [fieldsmodelorg/ARC-Forge](https://github.com/fieldsmodelorg/ARC-Forge), identical apart from the README to the [ycchen-tw/ARC-Forge-2026](https://github.com/ycchen-tw/ARC-Forge-2026) mirror the excerpts below link into. Fields is the only top team not on Tufa's Duck lineage: its arm started from Jeremy Berman's [arc-code](https://github.com/jerber/arc-code) Codex harness, which the repo ships with an offline patch.

The preprint says the selected ARC-AGI-3 entry "ranked ... first" at the close of submissions, but that is the public leaderboard (75.56) and the paper notes that private results were not available at the time of writing; the verified final private leaderboard ([Kaggle](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard), and ARC Prize's [results page](https://arcprize.org/blog/arc-prize-2026-results-analysis)) has the same submission at 71.16, 2nd behind Tufa Labs' 72.56.

#### The selected submissions and selection noise

Both finals share model and harness; the second adds four things ([preprint, Table 2, p.4](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf)):

| Final | Submission | Public | Same-notebook runs | Mean (range) |
| --- | --- | ---: | ---: | --- |
| v35: compressed model, no RL; first-generation harness, click report, read-only reviewer | 57678190 | 75.56 | 3 | 74.55 (71.07 to 77.01) |
| v40: v35 plus a moving-camera toolkit, game cards for the reviewer, a final-call notice, RL weights swapped in at hour 6 | 57846476 | 75.44 | 2 | 75.32 (75.20 to 75.44) |

The preprint's own reading: the 0.12-point gap "describes the submissions rather than an ablation of any one component." The writeup adds the private side of each run:

| Notebook | Run | Public | Private |
| --- | --- | ---: | ---: |
| v35 | **Selected** | **75.56** | **71.16** |
| v35 | Late rerun 1 | 77.01 | 74.56 |
| v35 | Late rerun 2 | 71.07 | 74.74 |
| v39 | Before deadline, unselected | 74.05 | 75.01 |
| v39 | Late rerun | 69.08 | 71.45 |
| v40 | **Selected** | **75.44** | **70.68** |
| v40 | Late rerun | 75.20 | 72.87 |

![The same notebook moves several points between runs on both boards, and the public spread says nothing about the private spread: v35 spans 5.94 public but 3.58 private, v40 spans 0.24 public but 2.19 private, and the unselected v38 is 7th on public but 1st on private](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-29.webp)

**What it says.** Identical code moved 5.94 public points (77.01 against 71.07) while those two reruns were 0.18 apart on private; v40 did the reverse, 0.24 public and 2.19 private. Each board is a different half of 110 games and each run a different draw of an LLM at T = 0.7, so the two spreads are unrelated. Over all 50 pre-deadline submissions the public/private Spearman was 0.97, over the last 20 it was 0.77, over the last 10 only 0.19: early versions differed by tens of points and both boards agreed; by the end public scores had "narrowed to 62.56 to 75.56" and their order was mostly noise. Chen picked his two best public scores; v35 went from 1st public to 6th private among his own runs and v40 from 2nd to 7th, while v38, 7th on public at 70.96, was 1st on private at 76.34. His advice: reserve a submission to rerun a finalist unchanged, and when finalists are within a fraction of a point, choose on repeated local runs that agree on levels cleared and actions used.

**Assessment.** The preprint measures the same floor from the other side: two identical configurations on the 25 public games scored 78.6 and 79.4 with per-game paired differences of SD 19.2, a standard error of about 3.8 points between single runs (19.2 / 5 = 3.84, checks). Almost every harness ablation below is smaller than that.

#### The Codex workspace harness

**What it is.** "The harness has no built-in solver. One Codex agent ... plays each game from a workspace directory and reaches it only through an act command" ([preprint, p.16](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf)). Each game gets Codex CLI 0.154.0, build p8, on the Responses API of the team's [SGLang fork](https://github.com/ycchen-tw/sglang-arc-2026), at **xhigh** effort, T = 0.7 and top-p 1 (set by a proxy, because Codex sends no sampling parameters), a server-side thinking cap of 24,576 tokens, and **no per-game output budget**. Each game runs under its own uid with the corpus hidden, a fence added after a run where "agents in 3 of 25 games read the game source on disk" (p.52).

**Why Codex.** Its "shell and file tools already provide the executable state" (p.32). With weights, flags, prompts and effort fixed, **Codex scored 69.73 against Qwen Code's 3.10** on the 25 public games (0 against 154 provider retries); the pi client scored 9.15 against 67.76 until two bugs were fixed (compaction inside a turn never fired; thinking blocks were left out of the token estimate "so contexts ran to the 262k window"), then 69.14 against 78.63 (p.33). The patches that made Codex work offline ([Table 20, p.65](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf); files in [runtime/patches](https://github.com/ycchen-tw/ARC-Forge-2026/tree/main/runtime/patches)):

| Patch | Problem and change |
| --- | --- |
| 0001 | No video input: adds a view_video tool and video modality (frames for ARC-AGI-3 animations). |
| 0001 (p8) | A returned video was counted as text by byte size (a 450 kB recording as about 150k tokens, compacting at once): estimates video tokens from the frame count and frame size in the mp4 header. |
| 0002 | Session-pinned radix cache has no TTL: sends session_id and calls /close_session after compaction and at exit. |
| 0003 | Compaction dropped the tool schema, so its prefix diverged at token ≈41: compaction now reuses the turn's tools (prefix hit 97.6%). |
| 0004 | Harness-requested compaction at the next turn boundary (file trigger with token threshold). |
| 0005 | Pre-compaction reminder injected once per window so the agent writes notes first. |
| 0006 | Compaction kept stacked reminders (84 of 87 compactions kept 1 to 4 copies): drops them. |
| 0007 | Tool output truncated by bytes/4 (about 10k tokens of hex grid instead of 2.5k): truncates by true tokenizer count. |
| 0008 (p8) | After the 0005 reminder, the context check re-estimated reasoning already in the server's usage, about 11k tokens too many (compaction near 92k, the Kaggle median, instead of 100k): trusts the server's count. |

None of these crashes; each silently burns tokens. Patch 0003 is the costly one: "286 compactions re-prefilled about 24.1M tokens, 63% of all new prefill" (p.32), because every compacted prompt missed the cache from token 41 on, a tax that 110 games sharing one GPU all pay.

**The `act` command** plays a batch and "stops as soon as one changes the score"; the prompt advises "batches of one or two actions to test a hypothesis and 10 to 20 once a rule is known" ([act_client.py L373 to L393](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/src/arcforge/arc_code/act_client.py#L373-L393), MIT-0):

```python
def cmd_do(ws, args):
    before_levels = get("/api/status").get("levels_completed") or 0
    for index, token in enumerate(args.actions):
        name, _, coords = token.partition(":")
        payload = {}
        if name == COORD_ACTION:
            if not coords:
                raise ActError("%s needs coordinates, e.g. %s:24,20" % (name, name))
            x, _, y = coords.partition(",")
            payload = {"x": int(x), "y": int(y)}
        if index == 0 and args.plan:
            payload["plan"] = args.plan
        obs = post("/api/cmd/%s" % name, payload)
        print("%s -> %s%s" % (token, describe(obs), recorded(obs)))
        cleared = (obs.get("levels_completed") or 0) > before_levels
        if obs.get("state") in TERMINAL or cleared:
            dropped = len(args.actions) - index - 1
            if dropped:
                print("%s -- dropped the remaining %d action(s), not sent"
                      % ("level cleared" if cleared else "state=%s" % obs.get("state"), dropped))
            break
```

The level counter is read once, before anything is sent. `ACTION6:30,40` is split into a click payload; a click without coordinates is an error, not a guess. The `--plan` text rides on the first action only, so the history stores intent next to action, which is what rereading and trace analysis later feed on. The loop breaks on a terminal state or a clear and reports how many queued actions were never sent: a 20-action batch written for level 3 cannot spill into level 4, which is what makes long batches safe under a quadratic action penalty. Features (click report, toolkit lines) are patched into this template by exact-string replacement whose anchor must occur exactly once, so none can silently fail to apply.

**Observations.** After each batch the 64×64 board is printed as hex digits, and a read-only `record/` holds "the current board as text and as a 640 px PNG, one history line per action, and the final frame of every step", plus every frame as PNG and "a 512 px video that shows each frame twice" for multi-frame steps (p.16). A perception test favoured per-frame PNGs over the mp4 (18 of 24 correct against 11 to 15), and "the model still rarely identified a death animation as death." The prompt splits the work ([brief.md](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/prompts/v14/brief.md), v14): "**Look at images for the overall picture; use code for the details.** ... a grid read by eye comes with transcription errors, and those send you chasing phantoms. Diffing two states to see exactly what changed is the single most useful thing you can do."

**The click report.** An LLM trace reader found agents "often clicked beside an object, saw no change and concluded the object was inert": clicks that changed nothing were **8.6% and 5.3%** of clicks in two nine-hour runs against **2.1%** for other actions (p.19, Table 9). The fix ([act_client.py L1392](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/src/arcforge/arc_code/act_client.py#L1392-L1419), MIT-0):

```python
def _click_text(board, x, y):
    # one line on the cell an ACTION6 hits, read from the board just before the click
    where = "click %d,%d" % (x, y)
    if board is None:
        return where + ": no board to read it on (the last step returned no frame)"
    h, w = len(board), len(board[0])
    if not (0 <= x < w and 0 <= y < h):
        return where + ": outside the %dx%d board" % (w, h)
    counts = {}
    for row in board:
        for v in row:
            counts[v] = counts.get(v, 0) + 1
    bg = max(counts, key=counts.get)
    v = board[y][x]
    cells = _region(board, x, y)
    if v != bg:
        return "%s: color %x, a region of %d cell(s) at %s" % (where, v, len(cells), _span(cells))
    text = "%s: background color %x" % (where, bg)
    if 2 * len(cells) < counts[bg]:
        text += " (an enclosed area of %d cell(s) at %s)" % (len(cells), _span(cells))
    near = [(max(abs(dx), abs(dy)), abs(dx) + abs(dy), dy, dx)
            for dy in range(-CLICK_NEAR, CLICK_NEAR + 1) for dx in range(-CLICK_NEAR, CLICK_NEAR + 1)
            if 0 <= x + dx < w and 0 <= y + dy < h and board[y + dy][x + dx] != bg]
    if not near:
        return text + "; nothing else within %d cells" % CLICK_NEAR
    _, _, dy, dx = min(near)
```

Background is the most frequent colour, a cheap heuristic right on almost every ARC board. A hit on a non-background cell reports its colour and its 4-connected region (`_region` is a flood fill). A hit on background says so, flags an enclosed patch (less than half of all background, so probably a hole in an object), then finds the nearest non-background cell in a 7×7 window (`CLICK_NEAR = 3`), ranked by Chebyshev then Manhattan distance; the elided lines print that cell's region, and a suffix says "the board did not change" when the record shows zero changed cells. "I clicked and nothing happened" becomes "you clicked one cell beside a 3-cell object". The change sits in the 75.56 submission "not paired" (Table 9), so its size is unknown.

**Assessment.** The harness is deliberately thin: one tool to act, one read-only record, files to think in. The engineering went into making a stock coding agent behave on a self-hosted open model at 110-way concurrency, and the patch table is the real artefact. Codex against Qwen Code (69.73 against 3.10, all else fixed) is the strongest single number in the report and a warning to anyone who treats the agent client as plumbing.

#### Exploration and memory design

**What it is** (p.16; prompt in [brief.md](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/prompts/v14/brief.md)). `notes.md` holds "what you currently believe: confirmed mechanics, hypotheses you have ruled out, what you are trying now"; `lib/` holds reusable code ("a board parser, a diff, a simulator ... fix it in place rather than saving a copy under a new name"); `scripts/` one-off experiments "named for what they test (`scripts/l3_click_order.py`)"; and `levels/` the rule book: "**As soon as a level clears, write `levels/L01.md`** ... the level's goal, the rules it relied on, the exact action sequence that cleared it, what did not work, and references to the key evidence ... write for a reader who remembers nothing." Then the reread rule: "After a compaction ... read `notes.md` and every file in `levels/` in full before your next action. The summary is short and lossy; those files are not." The exploration line that matters most on hard levels: "If a level has cost several times what the levels before it did and you still cannot say what ends it, your model is probably *wrong* rather than incomplete, and a wider search inside a wrong frame finds nothing."

**Dynamic compaction.** Codex's window is 235,000 tokens (240,000 served), but games compact much earlier: "the compaction point is 0.9P/n tokens, clamped to 100k to 150k, for KV pool size P and n live games, with a note-writing reminder at 85k to 125k (patches 0004/0005) ... so survivors get longer windows as games finish" (p.16). The harness side ([run_arm.py L1272](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/run_arm.py#L1272-L1276), MIT-0):

```python
def dynamic_limit(dyn: dict, cap: int, pool: int, active: int) -> int:
    """clamp(safety × pool_share × pool ÷ active, min_tokens, cap): gen-2's window-change point, gen-1's compaction
    point."""
    raw = int(dyn["safety"] * dyn["pool_share"] * pool / max(active, 1))
    return max(dyn["min_tokens"], min(cap, raw))
```

`pool` is the server's KV capacity, `active` the live games, `safety` 0.9, `pool_share` 1.0, `min_tokens` 100,000, `cap` 150,000. The point is that all live contexts together must fit in the pool, or the prefix cache evicts and every game pays full prefill. A sync loop writes this number into each game's `.driver/compact_request` file, and Codex patch 0004 reads and deletes that file at each turn boundary and compacts if the context has reached it. I recomputed both ends: 0.9 × 11,714,560 / 110 = 95,846, clamped up to 100k; the ceiling binds when n ≤ 0.9 × 11,714,560 / 150,000 = 70.3. Before compaction the agent gets the reminder ([compact_reminder.md](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/prompts/v14/compact_reminder.md), dash turned into a colon): "Before your next game action, bring `notes.md` up to date: what you now believe, what you have ruled out, what you are in the middle of, and correct anything in `notes.md` or `levels/` that you now know is wrong."

![The compaction point is set by the shared KV pool: with all 110 games live it sits on the 100k floor (the raw rule gives 95,846), it rises as games finish, and from 70 live games on it sits at the 150k ceiling, with the note-writing reminder tracking it from 85k to 125k](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-27.webp)

**Why it works, with numbers.** Two failed alternatives bracket it. Compacting at every cleared level scored 32.08 against 36.20 (25 games, 90 min), and "three paired readers traced wrong rules carried through summaries" (Table 9). A second-generation harness that rebuilt each window from a state packet and the notes scored **21.71 against 38.68** in two hours while both cleared **16.9 levels per million generated tokens**: same reasoning per token, but 46.3M re-prefilled tokens against 12.9M and slower decode (Table 5). Halving the served context from 262k to 120k cost only 1.1 points (79.70 to 78.60) with 65% of the actions and 72% of the tokens (p.18); the report's reasoning per action, 982 to 2,079, does not square with those two ratios (1.11×), and it does not say why.

**Assessment.** "Files are the truth, the transcript is disposable", enforced at the two moments that matter, just before and just after compaction. It is the most transferable idea in the solution. Its weakness is that nothing checks the notes: a wrong rule written confidently in `levels/L02.md` is reread in full after every compaction, the compact-per-level failure in slow motion.

#### Simulation by prompt rather than by harness check

In the 75.56 final, world modelling is a request: "Before committing a long sequence, simulate it against your model of the rules and say what you expect; then check the record against that expectation", and loops around `./act` must "cap how many [actions] it may send ... and do not sweep through actions you could rule out by reasoning or in your own simulator first." Whether a simulator exists and is right is up to the agent. The second final adds a toolkit `lib/arc.py` (diffs, animation reading, mover tracks, a world-coordinate map for moving-camera levels, a coverage report) and one function that comes closest to Tufa's idea ([tk5/arc.py L717](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/gen2/toolkit/tk5/arc.py#L717), MIT-0, docstring abridged):

```python
def check(step, parse=None, *, level=None, key=None, threaded=True, show=3, edge=False):
    """Replay the recorded actions of ``level`` (default: the level you are on) through your simulator, in your own
    state space, print where it disagrees with what happened and what the record never tried, and return
    {"compared", "wrong": [(step, action, x, y, why), ...], "by_action": {action: [right, compared]}}.

        step(state, action, x, y) -> state   action "ACTION1".."ACTION7"; x, y the click (None otherwise)
        parse(board) -> state                default: the board itself (numpy uint8, b[y, x])
        key(state) -> what to compare        default: the whole state; e.g. key=lambda s: s["player"] to check
                                             only what your simulator models
        threaded=True                        the state is carried from the level's first board through your step,
                                             so hidden state (counters, held items) survives; after a wrong step it
                                             goes on from parse(the real board).

    ... "All match" covers only what the record tried: read the
    coverage lines before you trust a plan, or an "impossible", from your simulator."""
```

The simulator is any `step(state, action, x, y)` function; `check` replays the level's recorded history through it and counts mismatches per action. `key` lets the agent test only what it claims to model, the honest way to test a partial model. `threaded=True` carries the simulator's own state so hidden variables are tested too, and resynchronises from the real board after each wrong step so one bug does not cascade. The last sentence becomes a v40 prompt rule: "'Impossible' needs a probe. A search over your simulator that finds no solution only shows that your simulator has none", followed by `coverage` and one or two real actions on the cheapest untried one.

**Assessment.** Tufa's seal arms a check on every real move once `test_world_model()` passes, stops the sequence on the first misprediction, and runs an automatic best-first search over the model. Fields' `check` is a post-hoc replay the agent must choose to call, there is no search, and the toolkit is not in the 75.56 final at all. Its measured effect, +4.5 [+0.6, +8.2] at 300k tokens per game and +2.7 [−0.5, +5.9] at 1M (Table 8), comes from the second-generation harness on three copies of each public game, so its value in the shipped harness is unmeasured.

#### Budgets: a workspace agent pays back only with tokens

![At 150k tokens per game the Duck leads 36.1 to Codex's 21 to 23; at 800k the order flips, Codex 64.69 to 69.99 against the Duck's 57.80](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-26.webp)

**The key measurement** (Table 8, p.18): against a tuned Duck harness (Tufa's open Milestone 1 harness, named in the preprint without a citation), at 150k tokens per game "Codex needed 1.6 to 2.3× the tokens per level and spent 13 to 17% of its tokens on compaction and re-orientation"; at 800k "the Codex arms led". In a six-hour bake-off with this model, Duck, Tycho and NOOA scored 5.46, 10.24 and 17.73. Effort mattered: medium beat low by **+20.97 [+11.23, +32.43]**, and the finals ran at xhigh.

**What the box delivers.** "A two-hour Kaggle run generated 25.0M tokens for 110 games, suggesting an average budget on the order of 1M tokens per game over nine hours" (p.18); my arithmetic: 227k per game per two hours, ×4.5 = 1.02M, or 3,472 tokens/s end to end. All 110 games are live at once on one SGLang process, KV in NVFP4, an 11,714,560-token pool in host memory behind a HiSparse session cache (Table 11, p.28): **1,461 tok/s** decode against 478 for an earlier setup that admitted 28 running requests, cache hit rate 9.8% to 95.3%, median queue 82 to 0. A 7.2M-token pool "filled at minute 45, evicted 201 times, and then had a hit rate of zero." Later builds decoded 1,980 to 2,109 tok/s, and that last +6.5% moved public by only +0.17 (40.80 to 40.97): once the cache bottleneck was gone, decode speed stopped paying.

**Assessment.** The budget curve is why Fields built a workspace agent and why it is expensive: the design loses below a few hundred thousand tokens per game and wins above. The model package exists to buy those tokens on one card.

#### The model package

Qwen3.8-Flash-Next: 176B parameters, 51B of them an n-gram embedding table (PLE) kept in host memory, about 6B active, 48 layers (36 GDN, 12 QSA sparse attention), 10 of 512 routed experts plus a shared one per MoE layer ([Section 7, pp.23 to 27](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf)).

- **320 of 512 experts per layer, ranked by gEAN** (gate-weighted expert-output norms summed over ARC agent trajectories; REAP divides the same total by call count). The motive is KV room: with 4-bit experts on 96 GB, 512 experts leave 1.18M tokens of KV, 320 leave 3.51M.
- **INT3 experts with FP8 activations (W3A8)**, GPTQ with a BF16 scale per 128 weights; PLE in INT5 (32.8 GiB, +0.0005 KL); package 88.98 GB against 185.5 GB in FP8.
- **Quantization-aware distillation**: INT3 codes frozen; scales, router, dense projections and shared expert trained with reverse KL toward the FP8 teacher on 1.15B tokens sampled from the INT3 student. Distillation on the student's own trajectories, not teacher-equals-student self-distillation.
- **DFlash drafter**, 8 layers initialised from the native MTP layer, four draft tokens; acceptance peaked at T = 0.7 (2.902).

**What the ablations say here.** Pruning has a cliff: REAP to 256 experts scored 63.70 (−16.0), and "256-expert models cleared 53 to 54 levels against 97 to 113 for 512 experts at similar action counts, a loss of 24 to 26 points against a 7.1-point difference between identical runs" (p.23). Precision does not: 512-expert precision variants differed by no more than "the 7.1-point spread between FP8 repeats" (p.26). And the distillation, worth 80.21 to 85.00 on ARC-AGI-2, was within noise on this track: "reverse −2.3 points, CI [−7.6, +2.7]; forward −0.8" (p.27).

**Assessment.** On ARC-AGI-3 the package is a memory-for-tokens trade: enough experts to stay off the pruning cliff, enough freed memory for 110 long contexts. The distillation earned its place on ARC-AGI-2, not here.

#### The reviewer, toolkits, reading pilots and harness generations

Development comparisons ([Table 8, p.19](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf); 25 public games, single runs, 95% paired bootstrap intervals; G4 is a nine-hour simulation of the Kaggle budget):

| Comparison | Result |
| --- | --- |
| Harness bake-off, 6 h | Duck 5.46, Tycho 10.24, NOOA 17.73; xhigh 30 to 76% worse |
| Duck vs. Codex | 36.1 vs. 21 to 23 at 150k tokens/game; 57.80 vs. 64.69 to 69.99 at 800k |
| Context 262k to 120k | 79.70 to 78.60 with 65% of actions; reasoning/action 982 to 2,079 |
| Pruned to 256 experts (REAP) | 63.70 (−16.0) |
| Effort medium vs. low | +20.97 [+11.23, +32.43] |
| Add-ons judged by tokens | 1.04 to 1.18× actions/level; efficiency 0.971 to 0.886 |
| Gen-2 vs. gen-1 harness, 2 h | 21.71 vs. 38.68; both 16.9 levels per 1M tokens |
| Reviewer and SciPy, G4 | 81.23 vs. 82.85; 26% of verifiable findings labeled wrong |
| Moving-camera toolkit | +4.5 [+0.6, +8.2] at 300k; +2.7 [−0.5, +5.9] at 1M |
| Animation format | per-frame PNG 18/24 correct vs. mp4 11 to 15 |
| Final-call notice, G4 | actions/min 2.1 to 8.7; level gain not measurable |

**The read-only reviewer.** From hour 2, a game stuck on one level for 45 minutes can get a second agent that reads a snapshot of record, notes and code, cannot act or edit, and writes `review/Rnn.md` into the workspace (at most 24 at once, 6 per game, players plus reviewers capped at 64, "which delayed the first review to 4.27 h"). In one nine-hour run, of 126 verifiable findings 40% were key, 34% correct but minor, **26% wrong**; 16 levels helped, 11 misled; **81.23 against 82.85**, with SciPy added in the same comparison. Kept in both finals, "net ≈0" (p.17). Chen's forum replies cite traces where it found breakthroughs: the gap between an anecdote and a paired run. In v40 the reviewer also reads cards of two or three similar games, never its own. The final-call notice 15 minutes before the end ("stop long thinking, note-keeping and tidying") quadrupled actions per minute with no measurable level gain.

**The reading pilots.** Every change began as a finding from traces read by an LLM: segments of at most 200,000 characters, one call each, every finding tied to a verbatim quote (99.8% of 5,771 matched), 223 calls costing 163.62 US dollars for 75 contrasts (p.20). It found the click problem. Its other proposals failed: action expectations, two-zone notes and a helper library cut actions per level to 0.86 to 0.91× but scored 66.1 to 67.7 against 68.2, because "the baseline's action efficiency was already 0.94 to 0.97, so fewer actions could add at most 2 to 4 points" (p.22). Duck-style add-ons chosen by tokens per level raised actions and dropped efficiency from 0.971 to 0.886. The authors' lesson: "The measure chooses the change. Selecting ARC-AGI-3 add-ons by tokens per level favored changes that spent more actions, which RHAE penalizes quadratically."

**Assessment.** This table is a system near its ceiling under its own noise floor: most add-ons land inside ±4 points, the reviewer nets zero, and the only double-digit levers are the client, the effort level, the expert count and the token budget. As the authors put it, "Finding a mechanism is not predicting a gain."

#### The full RL table, interpreted

Every ARC-AGI-3 RL run ([Table 14, pp.44 to 45](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf)), condensed. "Full game" is mean RHAE on the 25 public games at T = 0.7 with 1M output tokens unless stated; ± is one standard error; @N the checkpoint after N steps.

| Run | What was trained | Trained or held-out tasks | Full game |
| --- | --- | --- | --- |
| overfit10 | Level 1 of 10 games; reward 1 for a clear within a 16k to 64k quota | clear 0.56 to 0.85; tokens/action 1,542 to 612–747; actions ×1.25 to 1.78 | 58.9 to 68.2 vs 79.4 (−11 to −20) |
| round 2 | 198 level tasks from 20 games, each from a replayed workspace; reward clear × (1 + wE) | clear +0.047, tokens ×0.93, actions ×1.09 | @15: 72.4, −7.0 (t = −1.5) |
| v3.3 | Reward from the official level score; episodes end at 1.2× baseline actions | clear +10.6, then −3.9; tokens/action ×0.81 | @20: 77.4 |
| v3.4 | v3.3 continued at lr 2×10⁻⁵ | +5.0 ± 1.2 | −6.5 ± 3.3 |
| v4b | Whole games, 800k tokens, reward = game score | reward +0.001 ± 0.008 | not reported |
| v5 | Level seeds, 48k output | held-out clear 0.19 to 0.61; tokens/action 3,731 to 950 | −2.3 ± 3.0 @10; −22.3 ± 5.0 @20 |
| v6b | 80k output, hard levels restored, rank-based efficiency | held-out 0.451 to 0.558 | +3.2 ± 3.6 @10; −25.6 ± 5.1 @20 |
| v7 | 300k output, deployed context, half the episodes on hard levels | | +7.0 ± 3.0 @5; +3.6 ± 2.9 @10 |
| **v8 (shipped)** | First context window only; 235 seeds from 18 games; unfinished windows graded by an LLM judge of the handoff notes; lr 3×10⁻⁶ | | @20: **+1.5 ± 2.7 at 1M, −1.5 ± 2.5 at 1.5M**; ten hard games +7.0 ± 4.6 / +0.7 ± 4.3 |
| v8b | v8 with a notes judge that ranks within a group | loops in 35% of episodes at lr 5×10⁻⁶ | −4.4 ± 1.7 @20 at 1.5M; ten hard games −11.4 ± 2.9 |
| v38 (G4, 9 h) | The v35 final vs the same harness with toolkit and v7@5 weights | | 20 untrained games +1.2 [−1.3, +3.8]; 5 trained +11.4 [+2.3, +19.0] |

![Only v7 at step 5 rises above the noise band, and its later checkpoint falls back; the shipped v8 checkpoint sits inside the band at both budgets, and most runs end far below zero](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-28.webp)

**How to read it.** The first row found the failure and the rest is a fight with it: "Single levels taught the agent to think less and act more ... took 1.25 to 1.78 times as many actions on the same levels, and RHAE falls with the square of the action count." Short episodes make tokens scarce in training (16k to 100k per episode) while in deployment actions are scarce and tokens plentiful, so the policy learns the wrong economy. v5 is the clean case: held-out clear rate tripled while full-game RHAE fell 22.3, and "the agent restarted a level 658 times against 27 for the base. Training was limited by tokens and deployment by actions." Whole-game episodes removed the mismatch and the signal with it: v4b "assigned one reward to about 790k tokens, and neither reward nor entropy moved in 16 steps." Only v7@5 rises above the 3.8-point band, and v38 shows where that gain lives: +11.4 on v7's five training games against +1.2 on the other twenty.

**What shipped.** v8 trains only the first context window, so an unfinished window is rewarded by an LLM judge's grade of the handoff notes, a proxy whose within-group ranking AUC was 0.641. It ran about 9.4 hours on one 8×B200 node (repo run record; about 75 GPU-hours, my arithmetic) and ships as a 516-tensor, 3.35 GB delta swapped into the live server at hour 6: 24 s of preload, games paused 0.33 s (p.46). The [swap code](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/kaggle/notebook/04_main.py#L535-L555) pauses generation in place, loads with `flush_cache: False` (KV computed under the old weights is kept) and retries `continue_generation` five times, because a failure there would freeze all 110 games. The Paper Track entry calls the switch "a deployment strategy, not evidence that switching alone improved the score."

**Assessment.** The [forum overview](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755795) adds that after RL the share of cleared levels over the human action baseline rose from 16% to 26%: the act-more drift again. Tufa found the same on Flash-Next independently (base 45.5, PPO 45.9, DPPO 45.1); two well-funded teams agreeing that outcome RL did nothing on a strong base is stronger than either alone.

#### "The score is decided on hard levels"

The authors' diagnosis (p.46): "The base is 20 to 23 points short of a full score, and 18 to 20 of those points are levels it does not clear. In full games it spends 200k to 500k tokens on such a level, while these runs allowed 100k per episode." A seed study on 183 levels agrees: hard-level clears "used 0.58× the baseline actions but often required 200k to 500k tokens, and 84.5% of cleared attempts already earned the maximum credit" (p.19). On levels costing over 300k tokens, "70% of its output fell in stretches of at least 50k tokens without an action". This one fact explains most of the paper: efficiency tricks cannot add much because cleared levels are already near full credit, short-episode RL cannot reach the hard levels, and the toolkit, reviewer and final call all target stuck players, where the noise floor swallows them.

#### Headroom: DeepSeek-V4.1-Flash and the client

With "the same Codex arm and a proxy that converts video observations to image frames, DeepSeek-V4.1-Flash reached RHAE 85.77 at high and 89.90 at max reasoning effort (one run each), against 82.20 ± 3.75 for five rounds of FP8 Qwen3.8-Flash-Next (paired difference for max +7.7 [+2.0, +14.8])" (p.51). An API model on public games, so not a competition result, but it says the harness is not the ceiling: a stronger reasoner in the same workspace gains more than any harness change in Table 8. The client is the other side of the same coin: Qwen Code with the same model scored 3.10 against Codex's 69.73.

#### What failed

In one place: published-style harnesses (5.46 to 17.73); Codex at 150k tokens per game (21 to 23 against 36.1); the gen-2 harness (21.71 against 38.68); compacting per cleared level (32.08 against 36.20); Duck add-ons and trace-reader proposals (efficiency down, score down); REAP-256 (−16.0); low effort (−20.97); mp4 animations (11 to 15 of 24); QAD on this track (within noise); every RL run but v7@5 on trained games. Two evaluation runs were discarded for integrity, one because agents read game source in 3 of 25 games (p.52).

#### Assessment against Tufa Labs

**Two opposite designs.** Tufa's seal puts the world model in the harness: an executable `world_model.py`, a per-move check that stops a sequence on the first misprediction, and an automatic best-first search over the model to a win. It is offered, not imposed: in Tufa's [108-run sweep](https://tufalabs.github.io/arc-writeups/supplementary/arc3_ablations/arc3_ablations.html) making it mandatory cost −3.5 ± 2.0 and removing it −2.7 ± 2.1, and the agent uses it on about half the games. Fields puts the world model in the agent's head and files: a free workspace, a prompt that says simulate before committing, an optional replay check only in the second final, no search, and the budget to think 200k to 500k tokens on a hard level. One encodes the scientific method as machinery; the other asks for it in prose and pays for the reasoning.

**What the 1.4-point gap means.** Private: Tufa 72.56, Fields 71.16, a gap of 1.40. Public: Fields led by 5.32 (75.56 against 70.24, my arithmetic). Both teams publish noise larger than either gap. Fields' selected notebook scored 71.16, 74.56 and 74.74 on private across three runs (a 3.58 range), and its paired single-run standard error is about 3.8. Tufa's [ablation page](https://tufalabs.github.io/arc-writeups/supplementary/arc3_ablations/arc3_ablations.html) reports a later version of its agent at 70.92 and 67.56 public in two runs, 3.4 apart. Five of Fields' eight private numbers sit above 72.56, but reruns do not count, and Tufa's private reruns are unpublished, so that is not a comparison either. The honest reading is a statistical tie decided by one draw each. If something systematic favoured Tufa on the private half, its own evidence names the candidate: in the [repo's sweep](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/evidence.md), optional world model and none were level on the official 25 (−0.2, p 0.91) and the world model's edge was on hard games (+9.5, p 0.016). Fields' own diagnosis is that the score is decided on hard levels. A check that helps exactly there is a plausible, unmeasured reason a few hard private games went Tufa's way.

**The public to private flip.** The 0.19 Spearman over Fields' last ten submissions is the warning label for the whole leaderboard: once versions are within a few points, public rank barely predicts private rank. Fields topped public by picking its two highest public draws, which is selection on noise and regresses on the other half. Neither team's private result shows its design is better.

**Which design transfers to real agent work.** Fields', more directly. A stock coding agent, a read-only record, notes and level documents reread after every compaction, a reminder to write notes before context is lost, and a client patched until it stops wasting tokens: that recipe fits any long-running agent, and its strongest numbers (Codex 69.73 against Qwen Code 3.10; compact-per-level 32.08 against 36.20; gen-2 21.71 against 38.68) are about context engineering, not games. Tufa's per-move check and search transfer where the environment is deterministic and cheap to simulate (UI automation, puzzles, simulated robotics), a narrower set, but there a wrong idea costs one action instead of a sequence. The two combine naturally: Fields' `check` behind Tufa's gate is a short step.

**Cost.** At inference both spent about the same on the same box: Fields about 1M tokens per game, Tufa at most about 0.94M (3,200 tok/s over nine hours across 110 games, per its writeup), Fields with all 110 games live, Tufa with 80 slots ranked by least tokens spent. Development went to different places: Fields into making the model small and serving fast enough for 110 long contexts (INT3, gEAN, host KV pool, HiSparse, DFlash, eight Codex patches) and into RL that did not pay; Tufa into harness machinery and a large ablation sweep on B200s. Neither publishes total GPU-hours. On the published evidence, Fields' approach scales with the model (89.90 with DeepSeek-V4.1-Flash) and Tufa's with how much of a game a model can write down as code. Stronger open models favour the first; harder games will probably need the second.

### Rank 3: NVARC3 (59.30)

![NVARC3: rebuilt synthetic games won 56% of plays against 9%; their SGLang fork served 96 games at 2,211 tok/s against 22 at 640](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-6.webp)

The NVIDIA team (Darragh, Ivan, Gal, Elad, CPMP, Yeyin, Giba) finished 3rd on private with 59.30; their two selected notebooks scored 56.26 and 60.95 public. Their [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-nvidia-team-solution) (about 5,300 words, subtitled "model architecture, training, serving and harness engineering") is the most complete record of the year of how serving work turns into score, and the code is not on GitHub but in four Kaggle datasets attached to the [submitted notebook](https://www.kaggle.com/code/eladsarafian/arc3-c237-j30vfh-20261102): the [harness](https://www.kaggle.com/datasets/eladsarafian/arc3-c237-j30vfh-20261102-harness), the [configuration](https://www.kaggle.com/datasets/eladsarafian/arc3-c237-j30vfh-20261102-config), the [engine build](https://www.kaggle.com/datasets/eladsarafian/arc3-c237-j30vfh-20261102-engine) and support files. The engine is a public SGLang fork, [esarafian/sglang](https://github.com/esarafian/sglang), and its key feature is being upstreamed as [SGLang PR #48376](https://github.com/sgl-project/sglang/pull/48376) and its follow-ups.

An earlier version of this section said they kept the Duck-lineage agent "nearly as it was" and made the model faster "without changing what it says". Both halves were wrong: they moved from Tufa's [Duck](https://tufalabs.ai/research/duck-harness/) to [Franzen's Milestone-2 harness](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md) and rewrote large parts of it, and the model was pruned, distilled, quantised and served with more active experts than it was trained with, which does alter outputs. Accurate summary: Franzen's loop, hardened; a compressed, distilled model; an engine made faster without changing what that model says.

#### The setup

**Model.** Qwen3.8-Flash-Next: 48 layers, 512 experts per layer, 10 active per token, image input, an MTP draft head and a very large per-layer embedding (PLE) table. Twelve layers use QSA sparse attention and 36 use GDN linear attention, which matters for everything below: only 12 layers keep a growing KV cache, while the other 36 carry a fixed-size recurrent state per game.

**Loop.** One loop per game, 110 games. Each turn sends the latest 64 by 64 frame plus the trimmed conversation; the model has one tool, Python, and plays by calling `action([...])` inside it. Up to 96 games run at once on one RTX PRO 6000 (96 GB) for 9 hours; when a game ends, the next starts.

**Local test.** The 25 public games played 4 times each plus 10 random extra games, to match Kaggle's 110; only the 100 public plays are scored. Runs are compared by area under the score-over-time curve, so an agent that scores early wins ties. Two caveats from the writeup frame every number in this section: local scores ran 12 to 20 points above the leaderboard (the hidden games are harder), and "the same notebook varied up to 8 points between runs. Most single changes move the score by less than that." Many of the ablations below are one pair of 9-hour runs, so read anything under about 4 points as direction, not proof.

#### The agent loop: Franzen's harness, hardened

The team's comparison table (Section 5.1 of the writeup) is long; these are the rows that carry behaviour, condensed:

| Concern | Franzen's Milestone-2 harness | NVARC3 |
| --- | --- | --- |
| Python | Fresh process per call; eligible function sources recreated | One interpreter per game; variables, imports and data survive calls, levels, RESET and trims |
| Memory across levels and trims | Optional summaries not enabled; trimming drops older exchanges | Separate level-completion and trim summaries; level lessons survive resets and trims |
| Context after a trim | about 59K tokens kept | 24K tokens kept |
| Reply cut off by the output limit | generic "continue" message | force-act: close the reasoning, ask for the action in the same message |
| Repeated failing code | action-level guards | extra guard fingerprints snippets that led to RESET, death, no change, memory failure or timeout |
| RESET | in the code, not exposed | exposed and documented; RESET, inspect and act in one snippet |
| No-op detection | ignores the outer four rows and columns | whole board, excluding detected or registered timer cells |
| Sandbox memory | no cross-game allocation | 110 GiB address-space budget shared by unfinished games, growing as games finish |

**Trim to 24K, keep the notes.** Context is 128K (the config sets `LOCAL_ANALYZER_CONTEXT_WINDOW = 131072` and a 12,288-token output cap). Franzen's trim fires at 118,272 tokens (window minus reply reserve minus a 512-token margin) and drains 59,392, keeping about 58,880. NVARC3 sets `ARC3_CONTEXT_KEEP_TOKENS = 24576`, so a trim removes about 80% of the context. What makes that safe is what rides along: a level summary and a trim summary that survive every cut.

![Context over turns: both harnesses trim at 118,272 tokens, Franzen falls back to about 58,880 while NVARC3 falls to 24,576 and carries level notes and a trim summary across every trim](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-31.webp)

The trim levels are from the writeup; the number of trims each harness makes over a level is illustrative (both lines are drawn with the same context growth), not a measured count.

Why cut harder? A trim invalidates the cached prefix, so the next request pays a prefill of everything kept; keeping 30K instead of 59K gave 15 to 16% more tokens per second. The summaries buy back the lost detail.

**Level notes.** When a level is completed, the harness asks the model for a lesson file. The prompt, from the harness's `prompts.py`:

```python
LEVEL_SUMMARY_PROMPT = (
    "Level {level} was completed at action {action_num}. Summarize what would have helped "
    "before attempting it: action effects and conditions, object roles, success criteria, "
    "useful strategies, and mistakes to avoid. Preserve still-valid earlier lessons and "
    "correct contradicted ones. Distinguish observations from hypotheses. Omit move-by-move "
    "history and layout-specific details unless essential. The resulting board may belong "
    "to the next level. Return only a concise, complete summary: short bullets, no preamble "
    "or repeated explanations. Merge duplicate lessons and omit low-value details. Stay "
    "within {max_chars} characters and comfortably below {max_tokens} tokens. Do not call tools."
)
```

Block by block: the first sentence anchors the summary to the moment of success and asks for what would have helped *before* the level, which is the transferable part, not a replay. The second block lists the categories the model should fill (mechanics, object roles, win condition, strategy, mistakes). "Preserve ... correct contradicted ones" makes it a rolling document rather than a log, and "distinguish observations from hypotheses" is the same proven-versus-guessed split Tufa's reflection turn asks for. "Omit move-by-move history and layout-specific details" stops it from memorising a board that is about to change, and "may belong to the next level" warns that the current frame is already stale. The caps come from the config: 4,096 characters and 2,048 tokens for level summaries, 4,096 tokens for trim summaries. In their measured-effects table, level notes are "the only prompt change that gave a clear gain"; the trim summary keeps working knowledge across trims at a cost of about 4% of calls.

**Force-act.** A diagnostic run found replies cut off by the output limit burned 12.3% of generated tokens, and failed Python calls another 7.0 to 9.3% (separate measurements, not additive). Franzen's harness answered a cut-off reply with a generic "continue". NVARC3's `tool_agent.py` does something sharper. The harness dataset's licence field is "other" and it derives from Duck and Franzen's Apache-2.0 code, so I paraphrase it as pseudocode rather than reproduce it:

```python
# Paraphrase of the force-act path in tool_agent.py (not verbatim)
CLOSE = ("I have thought about this long enough. I must act now: I will write the "
         "code for my best plan so far and call the tool.")      # quoted string

if ARC3_FORCE_ACT and reply.finish_reason == "length" \
        and reply.has_reasoning and not reply.has_tool_call and not reply.degenerate:
    prefix = reply.reasoning.rstrip() + "\n\n" + CLOSE + "\n</think>\n\n"
    reply = continue_same_assistant_message(prefix, max_tokens=3072)
```

The trick is in where the text goes. The closing sentence is written as the model's *own* last thought, then `</think>` is appended and the server continues the same assistant message, so the model reads a reply that decided by itself to stop thinking and act. The continuation gets 3,072 tokens because it only has to hold the tool call (the code comment records p99 1,070 and max 2,757 tokens in one run). Result: calls hitting the output limit fell from 2.28% to 0.12%. They also tried the opposite, raising the output limit from 12K to 20K: −3.3 points at 6 hours, with more RESETs and more actions per level. Longer thinking did not buy better actions here; it bought fewer actions.

**Repeated-snippet guard.** `python_retry_guard.py` hashes each Python submission (paraphrased):

```python
# Paraphrase of python_retry_guard.py (not verbatim)
REASONS = {reset, game_over, no_change, memory, timeout}   # what marks a snippet as failed

def prepare(code):
    key = sha256(ast.dump(ast.parse(code)))   # ignores whitespace, quotes, comments
    failure = failures_this_level.get(key)
    override = (armed == key); armed = None   # any different snippet cancels the allowance
    if failure is None or override:
        return execute(code)
    armed = key
    return "This retry was NOT executed, including any RESET. Reconsider the approach "
           "or reduce the work. Submitting the same code immediately permits one execution."
```

Line by line: the fingerprint is the AST dump, so cosmetic edits do not dodge it, but it is not semantic equivalence (the code comment says so). A snippet that previously led to RESET, game over, no board change, memory exhaustion or a timeout, on the same level, is blocked once with an explanation. If the model resubmits the identical code as its very next request, it runs: the guard is a speed bump that forces one moment of reconsideration, never a wall, because sometimes a repeat is right (a timing-dependent game, a retried click). Failures are scoped per game and per level, so a lesson from level 2 does not block level 3.

**No-op detection and the rest.** Franzen's no-op check ignored the outer four rows and columns, so movement at the border looked like nothing happened; NVARC3 compares the whole board and masks timer cells, detected automatically or registered by the model (they call the detection heuristic). Persistent Python cut errors from missing variables from 54 to 2 per run. Shorter openers cut instruction tokens per opener from 403 to 66 and preserve the raw assistant replies, so the cached prefix is not perturbed.

Their measured effects (Section 5.2 of the writeup, local tests):

| Change | Effect |
| --- | --- |
| Level notes | the only prompt change that gave a clear gain |
| Trim summary | keeps working knowledge across trims; about 4% of calls |
| Persistent Python | errors from missing variables 54 → 2 per run |
| Shared memory pool | CPU memory stable at 145 to 149 GB for 9 hours |
| Keep fewer tokens after a trim | 15 to 16% more tokens per second (measured with 30K) |
| Force-act | calls hitting the output limit 2.28% → 0.12% |
| Shorter openers | instruction tokens per opener 403 → 66 |
| Clearer errors + short resume + keep 24K | share of actions on stuck levels 47% → 27%, one pair of runs |

**Reading the table.** Almost every row is a mechanism metric (fewer errors, fewer truncations, more tokens per second); only level notes are credited with a score gain. That fits their process: coding agents (Codex or Claude Code) read full 9-hour logs, grouped failure classes and proposed fixes, and humans chose which to keep. The harness removed waste; the score came from elsewhere: "During that time all the LB score improvements came from SGLang speedups and model compression." The 47% to 27% drop in actions on stuck levels is the most interesting number and the softest: three changes at once, one pair of runs, inside an 8-point noise band.

#### Training games: Argon rebuilds

With only 25 public games, they generated about 2,000 synthetic games with the same 64 by 64 frames and action interface, in six steps: (1) seeds from random words and sampled configurations; (2) an LLM writes a Python game plus a solving policy, and an independent replay checks the game works; (3) a difficulty-balancing pass (`fxv2`: a meaningful first puzzle, concepts introduced gradually, clearer visuals); (4) a feedback pass (`ann`: action animations, failure feedback, explicit game-over conditions), re-verified; (5) **Argon**, an LLM game designer that reviews selected games, rewrites them, playtests, fixes and regenerates the policies; (6) a final solvability replay. The writeup does not name Argon's underlying model or how many games went through it.

The evidence that step 5 matters, 50 difficult originals against their 45 rebuilds, 8 plays each in a 4-hour test:

| | Plays won | Levels per play | Level 1 solved |
| --- | ---: | ---: | ---: |
| Rebuilt games (45) | **200 of 360 (56%)** | 5.94 | 98% |
| Original games (50) | 37 of 400 (9%) | 3.24 | 86% |

The rebuilt version did better in 42 of 45 pairs. **Interpretation:** this table measures the *games*, not the model. A rebuilt game is easier for the current agent to win, and that is the point, because the training data is the agent's own **verified wins**: recorded plays that won and replay exactly. A hard game the agent wins 9% of the time yields almost no training rows; the same idea, rebuilt so its first level teaches the mechanic (level 1 solved 98% against 86%), yields six times as many winning plays. Argon is a data-yield multiplier for a self-training loop. What the table cannot tell you is how much of the final score that yield bought; there is no "trained without rebuilt games" ablation.

#### Model: prune, distil, quantise, then serve with more experts

**Pruning to 320 experts.** Experts are ranked per layer by router weight summed over 8.5 million tokens of their own gameplay; the top 320 of 512 in every layer are kept, covering 96% of router weight. They describe it as "close to REAP, but the score is the router weight alone, without the activation norm", and simple pruning beat expert merging. KL to the full model on 1,536 gameplay rows (2.45M tokens), before any training:

| Experts kept | Expert size (NVFP4) | KL, 10 active | KL, 8 active |
| --- | ---: | ---: | ---: |
| 512 (full) | 68.0 GB | 0.014 (run-to-run noise) | 0.070 |
| 384 | 51.0 GB | 0.046 | not measured |
| **320 (shipped)** | **42.5 GB** | **0.055** (as served) | 0.079 (as trained) |
| 256 | 34.0 GB | not measured | 0.096 |

Two readings. First, the noise floor is 0.014, so 320 experts at 10 active (0.055) sits about 0.04 above it. Second, and more surprising: "320 experts with 10 active stay closer to the full model than all 512 experts with 8 active" (0.055 against 0.070). The number of active experts matters more to fidelity than a third of the experts themselves. Pruning alone still costs real score: untrained pruned 50.0 against full 58.4, one 4-hour run each, which is why distillation follows.

**Distillation on verified wins (QAD).** Teacher: the full 512-expert BF16 model. Student: the pruned model with routed experts in fake NVFP4 (4-bit weights and activations) inside the forward pass. Loss: KL to the teacher + 0.1 × cross-entropy + 0.1 × draft-head loss; PLE and QSA indexers frozen, routers and draft head trained; LR 2e-6, batch 32, rows up to 129K tokens, trained with 8 active experts. Each row is the context exactly as the harness sent it (images, tool history, the trim summary after a trim), loss on model turns including reasoning.

| Stage | Dataset | Rows | Updates |
| --- | --- | ---: | ---: |
| 1 | Wins on Argon-rebuilt games | 26,435 | 237 |
| 2 | Hard levels: 9,706 rows from the 35% of levels with the lowest win rate + 4,160 normal | 13,866 | 433 |
| 3 | Hard levels round 2: 3,857 harder + 1,653 normal | 5,510 | 100 |

That is 45,811 rows in all (my arithmetic). Stage 2 took about 17 hours on 16 GB300 nodes. The last two stages added 1.7 points at equal time. The curriculum is the interesting design choice: stages 2 and 3 oversample the levels the agent loses, so the student is pushed hardest exactly where the teacher's behaviour matters most.

**Quantisation to about 3.6 bits.** After training, the routed experts were fitted with [GSQ](https://arxiv.org/abs/2604.18556) ([code](https://github.com/IST-DASLab/GSQ)): a 34.0 GB pack, about 3.6 bits per weight, against 42.5 GB for NVFP4, with the per-tensor format chosen by a knapsack (minimum total KL at fixed size) that beat a hand-picked layout by 3.7 to 4.9% in KL. The 3.6 bits apply only to the experts: the 51.2B-parameter PLE table sits in CPU memory as rotated INT4 (29.4 GB against 51 GB in FP8), the KV cache is Hadamard-rotated with 6-bit keys and 4-bit values, and the vocabulary was cut to 65,536 output tokens (removed tokens had total probability 3.7e-6), making decode 6 to 9% faster. GSQ and NVFP4 experts scored the same in a pair of 9-hour runs; GSQ won on speed (NVFP4 ran 5.6% fewer tokens per second), and GSQ variants with *lower* KL played worse, a reminder that KL is a proxy.

**Ten active experts.** Trained with 8, served with 10 (`num_experts_per_tok` overridden at launch, no retraining). Local score went from 70.7 to 73.9 in one pair of 9-hour runs, with each step about 5% slower but about 12% fewer tokens per action. This is the change the earlier version of this post missed: it alters the output distribution, and it helped, because it moves the model *toward* the full model (the KL table above).

**Speculative decoding.** The draft head proposes 3 tokens per step; drafting only over the 32,768 most common tokens (exact rejection sampling) raised accepted tokens per step from 2.24 to 2.65, and draft-head training in QAD and a final head-only pass ended at 3.11 in gameplay. Deeper drafts gave no gain and fewer games per GPU.

#### Engine: sparse-attention KV in CPU memory, exactly

The binding constraint was games per GPU. Upstream SGLang with the public NVFP4 checkpoint keeps 74.5 GB of weights on the GPU, leaving room for 22 games. NVARC3's fork keeps the full KV of the 12 QSA layers in CPU memory for every game and a fixed number of blocks per game on the GPU; QSA only reads a selected subset of positions each step, so a fast kernel copies in the blocks a step needs and are missing. Unlike SGLang's existing HiSparse path, it keeps the prefix cache (96.5% of prompt tokens still came from it), runs inside CUDA graphs including speculative verification, and offloads the draft model's attention too. In the final engine, 96.75% of reads found their block on the GPU, and 0 of 24,671 checked attention outputs changed. On its own this took them from 32 to 55 games.

The public version of the lookup is in PR #48376 ([`qsa_kv_offload.py`, lines 527 to 557](https://github.com/esarafian/sglang/blob/3b07a9ea09fa4dbd12649875120d9042e9cd42ee/python/sglang/srt/mem_cache/qsa_kv_offload.py#L527-L557), Apache-2.0):

```python
        pos = positions.long()
        valid = (pos >= 0) & (pos < seq[:, None])
        ring_start = torch.repeat_interleave(first_new // cr * cr, q)
        in_ring = valid & (pos >= ring_start[:, None])
        need = (valid & ~in_ring).reshape(groups, q * width)
        blk = torch.where(need, pos.reshape(groups, q * width) // cr, -1)
        blk_slot = self.blk_slot[layer_idx]
        req_x = group_req[:, None].expand_as(blk)
        slot = blk_slot[req_x, blk.clamp(min=0)].long()
        miss = need & (slot < 0)
        if bool(miss.any()):
            self._swap_in(layer_idx=layer_idx, group_req=group_req, blk=blk,
                          slot=slot, need=need, miss=miss)
            slot = blk_slot[req_x, blk.clamp(min=0)].long()
        hit_g, hit_c = need.nonzero(as_tuple=True)
        self.slot_age[layer_idx][group_req[hit_g], slot[hit_g, hit_c]] = self._step
        ...
        ring_rows = base + (pos // cr) % TAIL_BLOCKS * cr + offset
        lru_rows = base + self.tail_rows + slot.clamp(min=0) * cr + offset
        rows = torch.where(in_ring, ring_rows, lru_rows)
        return torch.where(valid, rows, -1).to(torch.int32)
```

Block by block. `positions` are the token positions the sparse indexer selected; `valid` drops padding and anything past the sequence. The newest tokens live in a small GPU **ring** (`in_ring`) and need no lookup. Everything else (`need`) maps to a block id (`pos // cr`) and is looked up in a per-request block-to-slot table; a slot of −1 is a **miss**, and `_swap_in` evicts the least-recently-used GPU slots not read by this forward and copies the missing blocks in from host memory. Each hit stamps its slot with the current step (`slot_age`), the LRU clock. Finally every position becomes a physical row in the GPU working buffer. Exactness follows by construction: attention reads the same K/V values from a different address. This is the eager reference; the shipped path is the fused, CUDA-graph-safe Triton resolve of [PR #48377](https://github.com/sgl-project/sglang/pull/48377). The PR reports at least 20,000 in-server bitwise checks with 0 mismatches and logical KV capacity growing from 307K to 2.44M tokens with 60 GB of host memory.

**From 55 to 96 games** took the rest of the memory work. Recurrent GDN states (about 60 MB each) were first lost about 1 turn in 5, each loss recomputing 20K to 115K tokens; fixing that raised the prompt-cache share from 50% to 85%, and at 96 games the states live in CPU memory (16.5 GB) with 300 on the GPU. The rotated 6/4-bit KV takes 704 bytes per token per layer instead of 1,024 in FP8 (72 GB of CPU memory for all 96 games instead of 105 GB), and a string of smaller savings (compact images, exact-size pinning, the token embedding on the CPU, smaller draft buffers) freed the rest. Their step-speed table, every row "keeps the output distribution exact":

| Change | Result |
| --- | --- |
| Draft over the most common tokens | 2.24 → 2.65 tokens per step, 8 to 9% faster |
| Faster copy, index and state-update kernels | decode step 77.6 → 69.6 ms (−10%) |
| Fix a matrix-multiply slowdown above 64 games | 96 games became 9% faster than 65 |
| Remove CPU to GPU syncs | GPU busy 97.7% → 98.6% |
| Tuned matrix-multiply settings for 40 to 96 games | 1 to 1.5% faster at 48 to 64 games |

The matrix-multiply row is a nice detail: above 64 concurrent games a matrix multiply slowed down, so adding games *cost* throughput until it was fixed; the closest public change is the fork's opt-in table of pinned, bit-identical cuBLASLt algorithms ([PR #48294](https://github.com/sgl-project/sglang/pull/48294)). The end-to-end comparison, 9-hour runs on the same 600 W card:

| Engine | Games at once | Tokens/s over 9 hours |
| --- | ---: | ---: |
| Upstream SGLang, public NVFP4 checkpoint | 22 | 640 |
| NVARC3 final | 96 | **2,211** |

That is 3.45 times the throughput. Over the run, throughput fell from 2,711 tok/s in hour 1 to 1,781 in the last as games finished, while per-game speed rose from 25 to 47 tok/s; the local score passed 21 after 1 hour, 61 after 3 and 73 at the end. Total generation is about 71.6M tokens in 9 hours, or about 0.65M per game (my arithmetic, not stated in the writeup).

#### How the score was built

![NVARC3's public score by submission, from 5.96 to 60.95, rising mostly on engine and model steps as games at once went from 32 to 55 to 65 to 96](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-30.webp)

| Date | Public | Main change |
| --- | ---: | --- |
| Sep 7 | 5.96 | own SGLang fork |
| Sep 11 | 8.40 | prefix cache, keep reasoning history |
| Oct 5 | 37.51 | first SFT model; Milestone-2 harness, 128K context, 32 games |
| Oct 8 | 40.97 | KV cache in CPU memory, 55 games |
| Oct 12 | 43.94 | INT6 embedding table, 65 games |
| Oct 21 | 45.90 | faster exact kernels (−10% step time) |
| Oct 26 | 48.84 | smaller vocabulary, 96 games |
| Oct 31 | 56.15 | final QAD model with GSQ experts, keep 30K after trims |
| Nov 1 | 56.26 | force-act, shorter prompts, 10 active experts |
| Nov 2 | **60.95** | larger GPU KV cache, keep 24K, clearer error messages |

(The Oct 12 INT6 embedding was later replaced by the rotated INT4 PLE.) The two big jumps are Oct 5 (+29.11: first fine-tuned model *and* the move to Franzen's 128K harness, confounded) and Oct 31 (+7.31: the final distilled, quantised model). Between them, four engine-only steps added 11.33 points as games went from 32 to 96; the last two steps added 4.80 (my arithmetic from the table). Each single public step is weak evidence under an 8-point noise band; the engine staircase, monotone over four submissions, is strong.

#### What failed

**Scheduling.** With about 20 games, every setting of their time-budget scheduler landed within 0.3 points; with 55 to 96 games, FIFO, round robin and per-level token caps gave no gain over the baseline. Once 96 seats were available no game waited after about 2 hours, so there was nothing left to schedule: the GPU, not the queue, was the constraint.

**Lossy cache tricks.** Dropping parts of the KV cache was faster with few games and worse at 55 or more; training the model to work with a post-trim cache lowered loss but not game score. Reusing finished games' KV was 9% faster, changed outputs, and cost 7 local points.

**Lossy or heavier models.** Intel's W4A16 quantisation scored 68.6 against their 72.0; deeper drafts gave no gain; lower-KL GSQ variants played worse; the 20K output limit cost 3.3 points at 6 hours.

**RL and helpers.** RL on top of the QAD model gave "no checkpoint that beat our final QAD model once quantized" (an earlier version of this post said "the base" and "unseen games"; the comparator was the quantised QAD model, and unseen games are not mentioned). Bounded search helpers in the sandbox changed nothing in 10 local runs (`ARC3_SEARCH_HELPERS = "0"` in the shipped config). Prompt tuning beyond level and trim summaries gave little.

**Assessment.** The real source of NVARC3's score is tokens per game: an exact engine that fit 96 games where upstream fit 22, multiplied by a model compressed to run fast and distilled back toward the full model on its own verified wins. Their stated principle, "Each speed-up that kept the output distribution exact improved our score", is the cleanest statement of the year of why serving work is safe: an exact speed-up can only give each game more tokens, so it can be judged on throughput alone without a noisy 9-hour score test. It needs one qualification, which the earlier "only exact speed counts" lesson in this post missed: the 10-active-experts switch changed outputs and *gained* 3.2, because it moved the model closer to its teacher, while KV reuse (−7) and Intel W4A16 changed outputs away from it and lost. The test is direction relative to the full model, not exactness per se. The Argon rebuild is the most transferable idea here (rebuild hard tasks until your own agent can win them, then train on the wins), but it is also the least measured: its table shows yield, not score. The harness work is real engineering and mostly removes waste (truncations, crashes, repeated failures), with level notes the one prompt gain. Fragility: most ablations are one pair of runs under an 8-point noise band, and the public-to-private drop (60.95 to 59.30) is small.

Against the two teams above them: Tufa (72.56) ran a similar model package (Flash-Next pruned to 307 then about 205 experts, NVFP4, INT4 KV, host-memory embeddings) with 80 slots, roughly 0.94M tokens per game against NVARC3's 0.65M (both my arithmetic), and spent them on an executable `world_model.py` checked against every move with breadth-first search inside it. NVARC3 has no world model and its search helpers changed nothing, so past the point where throughput saturates it has no way to turn understanding into long exact plans. Fields (71.16) made the same serving bet even harder (320 experts, INT3 experts with distillation repair, all 110 games at once) and spent the budget on a Codex workspace agent that writes its own simulator by prompt. The 12 to 13 point gap to both is what an agent that builds and uses a model of the game buys on top of exact speed.

### Rank 4: xz (56.68)

![xz: level clears per million tokens fall from 17.5 to 6.0 as a level ages and stay low after a refresh](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-7.webp)

A solo entry by xz (Kaggle `xiaoz259`), with a [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-4th) titled "The Price of a Faster Token" and a [repository](https://github.com/xz259/arc-prize-2026-solutions) that is unusually complete: the [writeup as markdown](https://github.com/xz259/arc-prize-2026-solutions/blob/b7d2f06fa1b549ba3fd36b74873c72a4a9533237/arc3/docs/writeup.md), the harness as submitted, three layers of vLLM patches, and a [run index](https://github.com/xz259/arc-prize-2026-solutions/blob/b7d2f06fa1b549ba3fd36b74873c72a4a9533237/arc3/analysis/RUN_INDEX.tsv) of 33 validation runs from October 17 to 28. The main model was never trained; the only learned component is the MTP drafter, fine-tuned on about 300M tokens of the agent's own gameplay. Everything else is memory management and numerics.

**Configuration.** Intel's W4A16 AutoRound quantisation of Qwen3.8-Flash-Next on one RTX PRO 6000 for 9 hours, 28 games at once, an 82,528-token context per game, about 1,600 tok/s in aggregate. The model has 48 layers: 36 Gated DeltaNet (GDN) linear-attention layers and 12 query-sparse attention (QSA) layers, whose indexer picks 2,048 context tokens per query in groups of 4. Strictly "26 + 2" lanes: the KV pool holds 26 full sessions and two patches make 28 safe ([serving profiles](https://github.com/xz259/arc-prize-2026-solutions/blob/b7d2f06fa1b549ba3fd36b74873c72a4a9533237/arc3/kaggle/README.md)). My arithmetic: 1,600 tok/s over roughly 32,250 seconds of play is about 51.6M tokens, or about 0.47M per game for 110 games, half of Tufa's roughly 0.94M.

**The base agent.** The harness under `arc3/harness/src/` is Daniel Franzen's Milestone-2 agent at commit `10882e3`, unmodified ([Franzen's repo](https://github.com/da-fr/arc-agi-3-solution)): one Python tool, per-action results, the board plus a change image every turn, functions that persist for the game. Franzen's own submission exposed UNDO but left RESET off; xz exposes both, adds a stateful Python kernel, and replaces Franzen's memory policy (trimming a 118K history to about 59K in whole blocks). The writeup lists five changes "roughly in order of importance (our judgment, since not every change was ablated in isolation)", and I take them in that order.

#### 1. Persistent sessions and attention-guided eviction

The client appends only new messages; the server keeps each game's KV cache and GDN state alive between turns. When a context reaches 82,528 tokens the server evicts about 20% in one batch. Protected: the system prompt, the newest 16K tokens and the latest observation. Everything else competes on one signal: how often the 12 QSA indexers selected each 4-token group. A backstop evicts whole any turn older than 120K positions. Evicted tokens are not entirely forgotten; they "remain absorbed in the GDN layers' recurrent state", because the linear-attention layers have already folded them in.

![xz's eviction: at 82,528 tokens the least-selected 4-token groups go first, while the system prompt, pinned notes and the newest 16K tokens stay](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-32.webp)

The signal is computed in [`qsa_frequency.py`](https://github.com/xz259/arc-prize-2026-solutions/blob/b7d2f06fa1b549ba3fd36b74873c72a4a9533237/vllm/overlay/qsa_frequency.py#L450-L479): a counter per session, QSA layer and 4-token group, incremented inside the index-remap kernel each time a query's top-k picks that group, divided by its exposure (how many query positions could have seen the complete group). Dividing by exposure keeps old tokens from winning just by being visible longer. The planner that spends that signal is in [`history_eviction.py`](https://github.com/xz259/arc-prize-2026-solutions/blob/b7d2f06fa1b549ba3fd36b74873c72a4a9533237/vllm/overlay/history_eviction.py#L636-L692) (Apache-2.0, as the `vllm/` tree is a modified copy of vLLM; abridged excerpt):

```python
    if frequency.get("matrix") is not None:
        M=frequency["matrix"];lay=np.asarray(frequency["group_ids_array"],dtype=np.int64)
        sc=np.full(len(gids),inf)
        if len(lay):
            idx=np.searchsorted(lay,gids);ok=idx<len(lay);ok[ok]=lay[idx[ok]]==gids[ok]
            with np.errstate(invalid="ignore"):
                m=np.nanmean(M[:,idx[ok]],axis=0) if ok.any() else np.zeros(0)   # mean over the 12 QSA layers
            sc[ok]=np.where(np.isnan(m),inf,m)
    ...
    if covered/total<0.5:
        receipt["effective_policy"]="oldest_split";receipt["fallback_reason"]="insufficient_exposure_coverage";return None
    ...   # images become one unit scored by min (default ARC3_QSA_IMAGE_RANK) of member scores
    order=sorted(range(len(unit_score)),key=lambda u:(unit_score[u],unit_key[u]))
    removed=0;chosen_k=[];images_evicted=0;evicted_by_kind={}
    for u in order:
        if removed>=required:break
        if unit_score[u]==inf:break        # unexposed groups are never chosen on frequency
        ks=unit_members[u];chosen_k.extend(ks);removed+=int(counts[ks].sum())
```

The first block maps each live group id onto the hit-rate matrix `M` (one row per QSA layer) and averages across layers; a group never exposed scores `inf`, "unknown, do not evict on this evidence". If fewer than half the tokens have a measured rate, the planner falls back to oldest-first rather than evict on noise. An image is one unit, evicted whole or not at all. The loop then walks units from least to most selected until `required` tokens (about 20% of the context) are freed, and stops at the first `inf`. Around it, formatting tokens are never evicted alone, an assistant turn and its tool output go whole once three quarters are gone, and opening notes stay pinned until least-selected several evictions in a row.

**Why it fits this model.** On a pure full-attention model, evicting tokens loses them. Here 36 of 48 layers carry a compressed summary of everything already read, so the KV cache only has to keep what the sparse layers actually retrieve, and the indexer reports exactly that. Zatravkin's team used the same indexer as a profiler (51.9% of picks land on the model's own earlier reasoning); xz turned it into a policy.

#### 2. In-level refresh at 200K and why it is really a scheduling event

After 200K generated tokens on one level, the model writes notes on what is confirmed and what failed, and a fresh conversation opens with those notes plus its 10 most recent functions, boards and actions (KDEF: `ARC3_V71_LEVEL_TOKENS=200000`, `ARC3_V68_REFRESH_PROG_RECENT=10`). The evidence for this rule is the table pooled over their last 15 validation runs ([writeup §1](https://github.com/xz259/arc-prize-2026-solutions/blob/b7d2f06fa1b549ba3fd36b74873c72a4a9533237/arc3/docs/writeup.md)), charted in the figure at the top of this section:

| Tokens spent on the level | Level clears per 1M tokens |
| --- | --- |
| 0 to 50K | 17.5 |
| 50K to 100K | 13.7 |
| 100K to 150K | 8.2 |
| 150K to 200K | 6.0 |
| First 50K after a refresh | 2.9 |
| Next 50K | 5.2 |
| 100K to 200K after the refresh | 3.5 |

Productivity falls by two thirds by 200K, and the refresh does not restore it: the first 50K after a refresh is the *worst* bucket (2.9). The companion numbers say the same thing: in eight earlier runs, 33% of 532 refreshed levels cleared within the next 100K tokens against 26% of 236 levels that continued past 200K, and both groups reached 49% within 200K. The alternative, a hard RESET of the game at 200K, cost 4.7 estimated points in one pair of 4.5-hour runs (90% CI −10.7 to +0.9, so not significant either way). The writeup's conclusion is the honest one: "The refresh's main benefit is that it gives a stuck game a natural point to hand its lane to a waiting one."

A sibling rule handles position drift: persistent sessions keep growing positions past the model's 262K training range, and stalls never began below 262K but reached 7.6 per 10K turns beyond 1M. So at 250K positions the session is rebased to position 0, keeping at most 60K tokens after a model-written summary.

#### 3. Parking and the restart-value scheduler

28 lanes, 110 games, and the median game did not start until 1.9 hours in (the last after about 5 hours, in a 9-hour rehearsal). Never-started games go first. A game that reaches its refresh while others wait is *parked*: its token history is kept, its KV is freed, and it later resumes from a rebuilt context of at most 60K tokens. Parked games are banded by how many times they have been parked on the current level (fewer parks always wins; a level-up resets the count), and within a band they are ranked by a fitted restart value ([`agent.py`](https://github.com/xz259/arc-prize-2026-solutions/blob/b7d2f06fa1b549ba3fd36b74873c72a4a9533237/arc3/harness/v62/agent.py#L905-L919), MIT-0):

```python
def _v72_restart_value(level, n_levels, remaining_s, c=None):
    c = c or V72_RV
    L = max(1, int(level or 1))
    n = max(L, int(n_levels) if n_levels else 8)
    h = int(max(0.0, float(remaining_s)) * c['lane_toks'] / c['level_tokens'])
    total, cj = 0.0, c['stuck']
    for j in range(L, min(n, L + h) + 1):
        total += cj * j
        cj = c['next'] if j == L else cj * c['decay']
    p = c['p'] * (c['left'] if n - L + 1 <= 2 else 1.0)
    return p * total / (n * (n + 1) / 2.0)
```

Line by line: `h` is how many further levels the game could still play in the time left, at `lane_toks` tokens per second per lane and `level_tokens` tokens per level. The loop walks from the stuck level `L` forward; each level `j` contributes its level weight `j` times a probability-like factor, `stuck` for the current level, `next` for the one after, then multiplied by `decay` for each further level. `p` scales the sum, and dividing by n(n+1)/2 turns the level weights into a share of the game's level-weighted score. The constants actually shipped in the 58.59 notebook ([arc3-v12 `solution_notebook.py`](https://github.com/xz259/arc-prize-2026-solutions/blob/arc3-v12/arc3/kaggle/solution_notebook.py#L41-L48)) are p = 0.48, stuck = 0.36, next = 0.81, decay = 0.81, left = 1.00, level_tokens = 57,661, lane_toks = 56, refitted on October 25 from pooled FIFO and restart-value runs.

A worked example with those constants (my arithmetic, running the function above): an 8-level game stuck on level 3 with 3 hours left scores 0.221; the same game with 20 minutes left scores 0.058, because only one more level fits; a game stuck on level 7 with 3 hours left scores 0.120, because only levels 7 and 8 remain to be won. It estimates the level-weighted score a lane can still buy.

The A/Bs: parking against no parking, in a pair of 110-game runs stopped at 3 hours, cleared 278 levels against 234 after about two hours and started 74 games against 55. Restart value against FIFO within the parked band, one pair of 9-hour 110-game runs: +3.5 estimated points (90% CI −2.0 to +9.0). (The run index cannot confirm it: it does not label the arms.)

#### 4. Precision: 4-bit codebook KV and the BF16 linear-attention fix

**KV cache.** Each token's K and V per KV head are stored in 148 bytes each (296 together) against 520 for FP8: values are centred by a per-layer, per-head mean, rotated by a 256-point Hadamard transform, quantised to 16 non-uniform levels (a fitted Lloyd-Max codebook), with an E4M3 scale per block of 16 chosen among four candidate codes by block squared error. The format screen from [writeup §2.2](https://github.com/xz259/arc-prize-2026-solutions/blob/b7d2f06fa1b549ba3fd36b74873c72a4a9533237/arc3/docs/writeup.md), with excess KL as a multiple of theirs (theirs is 0.0211 against a one-ulp floor of 0.0129):

| Format | Bytes per token and KV head (K+V) | Excess KL (multiple of ours) |
| --- | --- | --- |
| FP8 E4M3 | 520 | 0.33 |
| **Ours: rotated codebook, MSE scales, centred** | **296** | **1.0** |
| Ours, scales shared by 4-token groups | 266 | 1.16 |
| Rotated NVFP4, MSE scales | 296 | 1.7 |
| Plain NVFP4 | 296 | 2.1 |
| Keys or values at 3 bits | 264 | 2.1 to 2.3 |
| Keys and values at 3 bits | 232 | 3.3 |
| Values at 2 bits | 232 | 6.3 |

At the same 296 bytes, the codebook has half the excess KL of plain NVFP4; rotation alone takes NVFP4 from 2.1 to 1.7, and the fitted levels plus MSE scale search take it the rest of the way. FP8 is three times better on KL but 1.76 times the bytes (my arithmetic), which means fewer lanes. Top-1 tokens changed at 3.6% of positions against 3.5% for FP8, so in behaviour the 4-bit cache is FP8-equivalent. The cheaper rows bought lanes but no score in paired runs (shared group scales: about 2.6 lanes, no gain). The newest 1,280 tokens plus a 352-slot "exact set" (64 attention sinks and the 288 most-selected tokens) stay in BF16.

**The GDN state bug.** This is the most transferable finding in the writeup. vLLM stores each GDN layer's recurrent state S in BF16 once per speculative step, about every 4 tokens. When the decay accumulated over those steps is smaller than half a BF16 ulp (about 0.2%), rounding returns the old value, so heads with a memory horizon longer than about 2K tokens simply stop decaying. Their state then stagnates: readout error reached about 15% on long-horizon heads at positions 96K to 128K. The fix, in [`s16.py`](https://github.com/xz259/arc-prize-2026-solutions/blob/b7d2f06fa1b549ba3fd36b74873c72a4a9533237/vllm/stage2/s16.py#L81-L97) (Apache-2.0):

```python
def store_rule(S, s_old, log_decay, has_init):
    n, HV, V, K = S.shape
    dec = torch.exp(log_decay.double())                                    # [n, HV]
    amax = S.abs().reshape(n, HV, V // BLK, BLK * K).amax(-1).double()     # [n, HV, V / BLK]
    s = s_old.double() * dec[..., None]
    fresh = ((~has_init.bool())[:, None, None] | (dec < D_MIN)[..., None] | ~torch.isfinite(s) | (s <= 0) | (s < S_MIN))
    s = torch.where(fresh, torch.where(amax > 0, amax, torch.ones_like(amax)), s)
    ratio = amax / s
    out = (ratio > HI) | ((ratio < LO) & (amax > 0))
    e = torch.where(out, torch.floor(torch.log2(torch.where(out, ratio, torch.ones_like(ratio))) + 0.5),
                    torch.zeros_like(ratio)).clamp(-E_MAX, E_MAX)
    s = (s * torch.exp2(e)).float()
    return S / expand(s)[..., None], s
```

The key line is the third: the new scale is the old FP32 scale times the step's decay. The decay is applied to a full-precision scalar per block of 32 state rows, so it can never be rounded away; the FP16 matrix only stores the shape of the state relative to that scale. `amax` is the block's actual magnitude; if the scale is uninitialised, degenerate or the decay is tiny, it is reset to `amax`. Otherwise the scale is only nudged by a power of two when the ratio of real magnitude to scale drifts outside a band (`HI`, `LO`), which keeps FP16 in range without rescaling every step. The last line divides the state by its scale before the FP16 store. The scales cost 768 bytes per layer-slot and fit in existing page padding. On top, the store uses stochastic rounding (a 13-bit hash added before truncation, deterministic but unbiased). The evidence table:

| State format | Long-horizon readout error | Effect and cost | Decision |
| --- | --- | --- | --- |
| BF16 (vLLM default) | about 15% at 96K to 128K | decay lost to rounding; state stagnates | replaced |
| FP16 | 6.8 times lower, but 7.5% to 12% past 128K | closed 97% of the NLL gap to FP32 | interim |
| FP16 with an FP32 scale per 32 rows | at most 2.5% | decay lives in the scale | adopted |
| plus stochastic rounding | 0.8% to 1.0% instead of 1.5% to 2.5% beyond 16K horizons | +0.13 ms per step | adopted |
| FP32 | 0 | two fewer lanes, 6% fewer tokens | rejected (score tie) |

The FP32 row is the punchline: exact state at 1,575 tok/s scored 60.3 against 61.1 for scaled FP16 at 1,677 tok/s, a tie. The scaled format gets the accuracy without paying lanes. Two cautions: the fix's score effect was never isolated (it landed with the refresh), and "NLL alone was not enough": the NLL of generated tokens moved only 0.06% under the bug, while the NLL of harness observation text rose 1.3% and KL at action tokens was 0.162 against a 0.072 floor. A broken long memory shows up in how the model reads the board, not in how fluently it writes. The same audit found and fixed two exactness bugs in vLLM's speculative sampling.

**Throughput.** Profiling fixes (a radix top-k for the indexer, 119 to 6.9 µs per call; a speculative rollback at 3.30 ms per step against 7.37 for stock vLLM) and the drafter fine-tune (3.03 to 3.35 tokens per step) took throughput from about 850 tok/s in September to about 1,600 at 80K context.

#### 5. Offline, public, private

Validation used 55 games (the public 25 plus 30 custom "copycat" games from the [community gallery](https://arc.markbarney.net/arc3/gallery)), 4.5-hour runs, mostly in A/B pairs, and the writeup states that "one pair resolves only differences of about 9 to 13 points". The stage history, recomputed from the run index with the team's own grouping script (it matches the writeup exactly):

| Stage (date) | Runs | Est. score mean | Range |
| --- | --- | --- | --- |
| 61.6K context, 36 lanes, FP16 state, hard restart at 200K (Oct 17) | 2 | 56.6 | 54.2 to 59.1 |
| Scaled FP16 state, no restarts, refresh at 0.5M positions (Oct 20) | 2 | 65.2 | 64.2 to 66.1 |
| 80K context, 200K refresh with parking, rebase at 250K (Oct 24) | 1 | 67.3 | |
| Restart-value ranking | 5 | 67.4 | 63.4 to 69.5 |
| Stochastic rounding of the state | 3 | 67.9 | 66.2 to 69.4 |
| Exact KV set, final stack (Oct 28) | 1 | 69.2 | |

![xz's offline estimate climbed from 56.6 to 69.2 by stage, but the public leaderboard scored the final stack about ten points lower](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-33.webp)

The only step larger than the pair resolution is the first one, October 17 to 20 (+8.6, my arithmetic), which bundled the GDN state fix with dropping hard restarts. Everything after it moves the mean by 0.1 to 1.9 points, inside the noise of a single pair: the final 69.2 is one run. On the leaderboard the final stack scored 58.59 and 58.28 public (profile `82kx1280`), and a late variant with FP8 attention input projections and 16 pruned experts at 32 lanes scored 57.97. The offline-to-public gap is therefore about 10.6 to 11.2 points (my arithmetic), consistent with the writeup's "about ten". The selected submission finished 56.68 private, but the [README](https://github.com/xz259/arc-prize-2026-solutions) reports 62.25 as the best private score of any of their submissions, which would have placed above NVARC3's 59.30. As with Fields, selection was partly a coin toss. (The notebook ARC Prize links as xz's code, [arc3-solution-2](https://www.kaggle.com/code/xiaoz259/arc3-solution-2), is the 57.97 variant.)

**What failed.** Running middle layers twice: 28 malformed tool calls against 0 to 1, 16 levels against 44 in the first 37 minutes. Expert pruning: 16 of 512 experts freed two lanes at KL ≤ 0.005 but only shipped in the 57.97 variant; on ARC-AGI-2, keeping 320 of 512 cost 7.5 points and keeping 256 made 31 of 39 early sessions stop calling tools ("in hindsight the problem was the recipe, not the ranking": no protection for tool-call experts, no distillation repair, exactly what Fields and Tufa did). Further quantisation (FP8 dense, FP8 indexer keys, W4A4 experts, sub-4-bit KV) bought 2% to 9% more tokens and no score; grouped KV scales plus pruning needed 5% to 20% more tokens to clear the same levels. Longer context (90K to 120K) did not beat 80K. The closing lessons are blunt: "Submit early", which would have revealed the ten-point gap, and "We concluded plateaued too early": they spent the final days on ARC-AGI-2, and "the 1st- and 2nd-place write-ups show that the conclusion was wrong."

**Assessment:** The real source of xz's score is not one trick but the October 17 to 20 jump: the scaled FP16 state fix together with abandoning hard restarts, worth about 8.6 offline points, the only change clearly above the noise. Eviction, refresh, parking and restart value each have a mechanism and a plausible A/B but none was isolated beyond one pair, and the writeup says so. The most transferable results are diagnostic: a BF16 recurrent state silently stops decaying on long-horizon heads, NLL of generated text will not show it, and KL at action tokens will. The eviction policy is the most original idea in the track, and it only works because the architecture is hybrid: GDN layers keep a summary of what is evicted, and the sparse indexer says what the attention layers still use. Compared with the teams around it: Tufa (rank 1) spent its tokens on an emulator and search, making each token plan; Fields (rank 2) ran a 240K context, measured that its workspace agent pays back only at budgets near 800K tokens per game, and bought those tokens with aggressive expert pruning repaired by distillation, the recipe xz explicitly says it lacked; Zatravkin (rank 5) also refused "speed bought with quality" and used the same indexer only as a profiler. xz's own data says the ceiling was budget, not memory: at about 0.47M tokens per game, half of Tufa's, the best-engineered context in the competition still ran out of fresh tokens on hard levels.

### Rank 5: Grigoriy Zatravkin & co (55.67)

Grigoriy Zatravkin and Florencia Solange, with _hans (deepdreamer) and common-people (aizealotwu) on fine-tuning, wrote the most detailed serving writeup of the track: "6th public (54.55): let the model tell you where the compute goes" ([writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t), 7,397 words). The [repo](https://github.com/gzatravkin/pathbreaker-arc-agi-3) (CC BY 4.0) holds both selected submissions, about 250 env-switchable vLLM patches (148 modules catalogued in [WRITEUP.md](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/WRITEUP.md)) and a condensed [paper-track version](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/docs/paper-track.md).

**Setting.** One RTX PRO 6000 Blackwell (96 GB), about 180 GB of host RAM, no network, 540 minutes for 110 hidden games. The model is Qwen3.8-Flash-Next in Intel's W4A16 AutoRound packaging: 48 layers (36 Gated-DeltaNet, 12 sparse full-attention), 512 routed experts per MoE layer with top-10 routing, and an MTP draft head. The agent is [Daniel Franzen's Milestone-2 agent](https://github.com/da-fr/arc-agi-3-solution), "a tool-using reasoning agent with board images, frame diffs and a Python sandbox", itself a patch on Tufa's Duck. Each game is one long conversation; when it outgrows Franzen's budget (131,072-token window minus a 12,288-token reply reserve and a 512-token margin, so 118,272 tokens) a whole block of the middle is dropped down to about 59K (58,880 by my arithmetic from his config), so the next prefill is paid once rather than every turn.

#### The thesis: throughput is the budget

A level is worth `min(115, (human/agent actions)^2 × 100)` weighted by depth, and thinking tokens are free. So the team asked what one GPU can generate across 110 conversations. They measured the decode step under load (full CUDA graphs, four drafted tokens):

| concurrent sessions | 30 | 55 | 80 | 104 |
| --- | --- | --- | --- | --- |
| decode step, ms | 47.1 | 60.0 | 69.5 | 76.7 |

Source: [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t), Section 4.

![The decode step is 36.5 ms of fixed cost plus 0.40 ms per session, so throughput grows almost sixfold from 10 to 110 sessions](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-34.webp)

The fit is step ≈ 36.5 ms + 0.40 ms × sessions (residuals under 1.6 ms). At 10 sessions, 90% of every step is fixed cost: reading about 40 GB of expert weights and roughly 1,700 kernel launches, which do not care how many sequences ride along. With about three accepted tokens per session per step, throughput grows as 3n / (36.5 + 0.40n) tokens per ms and reaches half its asymptote near n = 91 (36.5 / 0.40 = 91.25, my arithmetic; the writeup rounds to 92). That is the whole argument for many sessions: the published Milestone-2 serve generated about 600 tok/s at 10 sessions, theirs about 3,500 at 110, close to the factor of six their kernels section credits to concurrency, not kernels. A day of kernel work moved the step about 1% (91.90 against 92.84 ms at 110 sessions and 50K context).

**Assessment:** this is the cleanest piece of capacity planning in the track. The step model turns "should we add sessions or write kernels" into arithmetic, and it explains why NVARC3 (96 games served) and Fields (all 110 at once) also went wide. The catch, which the rest of their writeup is about, is that 110 sessions need memory that a 96 GB card does not have.

#### Buying the memory: the 400-of-512 cut and the host KV tier

The first attempt, in September, cut to 320 experts by weight saliency: 25 GiB freed, KV from 8 to 30 GiB, 2.1× tokens per second, and the board read 2.96 and then 1.97 for the same kernel. In the TL;DR's words, doubling throughput "moved the board by 0.04". The second attempt ranked experts by how often the router actually picks them on agent traffic (21,124,930 routing decisions per layer from public games, per [TRAINING.md](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/training/TRAINING.md)), and measured the drift of each cut against a noise floor (the full model against itself, KL 0.0136 over 9 recorded agent turns, 536,834 reply tokens):

| 400-of-512 cut ordered by | KL vs full model | × noise floor | ΔNLL | prompt routing lost | generated routing lost |
| --- | --- | --- | --- | --- | --- |
| router usage on agent traffic | 0.0204 | **1.50×** | +0.0061 | 3.25% | 0.76% |
| weight saliency | 0.0481 | 3.54× | +0.0436 | 14.3% | 7.5% |

Sources: [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t) Section 4.1 and the [paper-track version](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/docs/paper-track.md) Section 2. Both ratios recompute (0.0204 / 0.0136 = 1.50, 0.0481 / 0.0136 = 3.54).

Deeper usage cuts drifted more (375 experts 1.80×, 350 experts 2.14×); random ordering redirects about 22% of routing. Saliency is not just worse on KL: on another model it cost 30% of levels (61 against 87, sign test p = 0.007). The router analysis explains why usage wins: on the median layer the top 64 experts take 46.8% of picks (uniform would be 12.5%) and the top 400 take 98.9%. Experts also specialise by content (top-100 Jaccard 0.66 between two games, 0.26 between reasoning and image tokens), which is why the cut, ranked on text traffic, loses 3.25% of prompt routing but 0.76% of generated routing. The weights fell from 81.05 to 66.42 GiB. Two traps: the first cut missed the MTP head's experts, and any cut silently disabled a vendor fast path.

The rest came from gated tricks: int4 KV with a randomized Hadamard rotation (about 540 bytes per token per layer against 2,048 in BF16), growing the pool from 1,983,247 to 3,562,666 tokens; a host-RAM KV tier (84 GiB pinned, a 12,288-row GPU hot region per session per layer, indexer misses fetched over PCIe at a 6.6% miss rate); and an output head cut to 144,289 of 248,320 rows that forbids none of 2,015,790 recorded tokens. int4 KV measured 2.2× the noise floor and shipped anyway, "a real approximation".

**Assessment:** the usage ordering is the transferable part, and it is the same instinct as NVARC3's 320 experts chosen by router weight on 8.5 million gameplay tokens. The difference is depth: Tufa (205 per layer) and NVARC3 (320) cut much further and repaired with distillation, and Fields went to INT3 with self-distillation. Zatravkin cut less (400), trained no repair, and planned from the start to give the cut back.

#### The score history, in five phases

Every number below is a scored hidden-set submission on the 55 public games ([writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t), Section 3).

| phase | dates | what changed | board |
| --- | --- | --- | --- |
| 0. Harness work on Duck | Aug to Sep | perception, memory, prompts, delegation; 34 agent variants | 0.96 to 7.22 |
| 1. Speed bought with quality | Sep 8 to 16 | 320-expert saliency cut: 25 GiB freed, KV 8 to 30 GiB, 2.1× tok/s | 2.96 and 1.97 (same kernel) |
| 2. Quality first | Oct 8 to 11 | Franzen's agent, full 512 experts, int8 KV, 25 sessions; then the usage-ordered 400 cut | 22.75, 23.46, 21.48, 26.06 |
| 3. Lossless speed | Oct 14 to 30 | host KV tier, resumable sessions, graphs, drafter, kernels; 110 sessions | 25.72, 40.63, 45.02, 47.19 |
| 4. Back to quality | Oct 31 to Nov 1 | lossy settings reverted; live switch to 512 experts | 50.48, **54.55** |

Read the noise first: one unchanged bundle drew 21.48 and 26.06, so a single draw swings by up to about 4.6 points. Between Aug 18 and Sep 1 fourteen single-knob submissions read 0.82 to 1.93 and were "all noise" (they are not itemised anywhere public). Against that, the phase changes are real: switching to Franzen's agent on a clean serve took the board from single digits to the 20s (the same agent won 41% more levels at an equal token count on the clean serve), and phase 3's lossless speed took it from 25.72 to 47.19, roughly 21 points that no draw-to-draw swing explains. Phase 4 is the delicate one: reverting int8 recurrent state, packed state and trim holes gave 50.48 (that bundle also carried agent-side changes), and the switch entry gave 54.55. The +4.07 is inside the 4.6-point spread of one bundle, and the 54.55 entry also added the parking scheduler, so the switch's own contribution is the team's framing, not an isolated ablation. (The writeup's TL;DR says the revert started "from ~40"; its Section 9 says 47.19.)

#### Wide early, smart late: the live expert switch

![Zatravkin's rehearsal: 400 experts on 110 sessions lead at every checkpoint and the full model never overtakes; by minute 200 the pruned run's level rate flattens, which is when the live switch to 512 experts pays](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-8.webp)

The rehearsal runs (110 copies of the 25 public games, one GPU per run) show what each configuration buys over time:

| play minute | 30 | 60 | 120 | 180 | 240 |
| --- | --- | --- | --- | --- | --- |
| 400 experts, 110 sessions, switched to 512 at minute 210 (levels) | 212 | 334 | 489 | 554 | 582 |
| 512 experts from minute 0, 45 sessions | 122 | 221 | 362 | 468 | 532 |
| 512 experts from minute 0, up to 60 sessions | 138 | 217 | 326 | 415 | 480 |
| tokens/s: 400 / 512@45 / 512@60 | 3,278 / 1,937 / 1,812 | 3,103 / 2,006 / 1,689 | 2,758 / 1,942 / 1,383 | 2,429 / 1,897 / 1,187 | n/a / 1,847 / 1,278 |

Source: [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t) Section 10 and its [run-curves page](https://gzatravkin.github.io/arc-agi-3-run-curves/). The 400-expert tokens/s are harness-side, about 7% under the serve's own count.

Three things come out of it. First, breadth wins early: at minute 30 the wide configuration has 212 levels against 122, 74% more (my arithmetic), because many easy levels are open and need tokens, not insight. Second, the wide run's rate decays: from minute 120 to 180 it adds 65 levels while 512@45 adds 106, and by minutes 180 to 200 it wins about 22 levels per 30 minutes while one run still generated 1,400 to 2,500 tok/s after minute 200. Tokens are no longer the constraint; per-token quality is. Third, more sessions on the full model is worse, not better: at 60 sessions the KV pool sits near 100%, 417 paused sessions were closed under memory pressure by minute 100 (one on the 400 cut), and each turn re-read 6.3K prompt tokens instead of 2.8K. The full model from minute 0 "never catches up within 400 minutes"; at minute 240 the switched run leads 512@45 by 50 levels, +9.4% (582 / 532, my arithmetic).

So they built a switch that keeps the early lead and buys late quality. **At load**, the serve runs 400 experts, builds the 112 cold experts per layer in Marlin format on local disk (about 13 GiB), checks one rebuilt kept expert byte for byte, and widens every router to 512 rows with the cold rows pinned at a large negative logit. **At the switch**, the harness sheds to 45 sessions, the scheduler drains the tail of the KV pool (about 7,000 blocks, preempting holders after a 15-second stall), the worker copies the cold experts into that freed KV memory as weight views, and unmasks the router. 12.79 GiB moved in 24.5 to 30 seconds, the switch completed 95 seconds after it was asked for, and three minutes later 45 sessions ran at 2.1K to 2.3K tok/s. The memory accounting is the elegant part: fewer sessions need less KV, and the KV they no longer need is exactly where the experts go. The final entry switched at play minute 360 of 540; the rehearsal switched at 210.

The router side, from [`serving/expert_hot.py`](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/e1356fe7c762fcc2a51e4d100afc3e3dee86b869/serving/expert_hot.py#L419-L432) (CC BY 4.0, Zatravkin & co):

```python
def _wrap_router(runner, state):
    router = runner.router
    stock = router.select_experts

    def select_experts(hidden_states, router_logits, *args, **kwargs):
        extra = F.linear(hidden_states.to(state.gate_extra.dtype), state.gate_extra) + state.mask
        wide = torch.cat([router_logits, extra.to(router_logits.dtype)], dim=-1)
        weights, ids = stock(hidden_states, wide, *args, **kwargs)
        kept = len(state.kept)
        cold = ids >= kept
        state.pending = (hidden_states, weights, ids)
        return torch.where(cold, torch.zeros_like(weights), weights), torch.where(cold, torch.zeros_like(ids), ids)

    router.select_experts = select_experts
```

The stock router only knows the 400 kept experts, so `extra` computes logits for the 112 cold ones from a separate gate matrix (`gate_extra`) and adds `state.mask`, which holds `-30000.0` per cold row before the switch and zero after. `wide` concatenates the two into a 512-wide logit vector and the stock top-k runs on it unchanged, so routing is the true full-model routing once the mask is gone. Any pick with an id at or above `kept` is cold: the function stashes the full picks in `state.pending` and hands the kept-expert Marlin kernel a version with cold weights and ids zeroed. A second `fused_marlin_moe` call (lines 435 to 451) runs the pending cold picks through an expert map, and the wrapped forward returns `shared, fused + cold`. Before the switch the mask makes cold picks impossible, so the second call contributes nothing, and the same graph serves both regimes.

The switch itself, from [the same file](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/e1356fe7c762fcc2a51e4d100afc3e3dee86b869/serving/expert_hot.py#L556-L579) (one error message elided):

```python
def apply_switch(worker):
    began = time.time()
    if not WORKER["bound"]:
        return {"ok": False, "why": WORKER["aside"] or "not bound"}
    torch.cuda.synchronize()
    out = store_dir()
    moved = 0
    for state in sorted(WORKER["layers"].values(), key=lambda s: s.index):
        held = torch.load(out / f"layer{state.index}.pt", map_location="cpu")
        for name, view in state.views.items():
            source = held[name]
            if tuple(source.shape) != tuple(view.shape) or source.dtype != view.dtype:
                raise RuntimeError(...)
            view.copy_(source, non_blocking=False)
            moved += source.numel() * source.element_size()
    torch.cuda.synchronize()
    for state in WORKER["layers"].values():
        state.mask.zero_()
    torch.cuda.synchronize()
    WORKER["switched"] = True
```

`WORKER["bound"]` is set only after `bind_tail` (lines 486 to 549) has carved views over the drained KV-tail blocks; without them there is nowhere to copy to, so the switch refuses rather than allocating. Layer by layer it loads the prebuilt Marlin tensors from local disk to CPU, checks shape and dtype against the view, and copies synchronously into GPU memory that a moment ago was KV cache. Only after every layer is in place does it zero every mask, so no request ever routes to a half-copied expert. The synchronizes bracket the two phases; the 24.5 to 30 seconds is this loop.

Which sessions give up their seat is decided in the notebook's `_hot_shed` ([notebook snapshot](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/e1356fe7c762fcc2a51e4d100afc3e3dee86b869/notebook/franzen-bulletk400hb1101.ipynb), elisions as in the dossier extract):

```python
lanes = int(plan.get('lanes_after') or 0)
with gate.cond:
    running = gate.running()
    before = len(running)
    target = lanes if lanes > 0 else max(8, int(before * keep))
    ...
    gate.cap = target
    ...
    victims = sorted(running, key=lambda one: (((one.levels / one.total_levels)
                     if getattr(one, 'total_levels', None) else min(1.0, (one.levels or 0) / 8.0)),
                     getattr(one, 'received', 0) or 0), reverse=True)[:max(0, before - target)]
    if maxfit is not None:
        maxfit.priority_on = True
    for one in victims:
        gate.to_park.add(one.key)
    gate.cond.notify_all()
```

The plan is `SERVE_HOT = {'after_min': 360.0, ..., 'lanes_after': 45, 'shed_wait_s': 600.0}`, so `target` is 45 and the gate cap drops to it. Victims are the running copies with the largest share of their game already won (levels over total levels, falling back to levels / 8 when the total is unknown), ties broken by tokens received, sorted descending and cut to `before − target`. They are parked, not killed, and the freed seats go to the games with the most left to win. The logic is the same as the switch: late compute should go where hard levels remain.

They also tried a smarter trigger. The adaptive submission loaded 410 experts, went to 430 once 15 games finished, and to 512 when levels won in the last 30 minutes fell below 8% of those won in minutes 30 to 60, twice in a row, checked every 5 minutes from minute 180 (on the rehearsal it fires at minute 245, 8 against 122). It read 41.34, but it changed five agent-side settings at the same time, so the result is confounded.

**Assessment:** the switch is the genuinely novel idea of the track. Everyone else picked one point on the breadth/quality curve (Tufa and NVARC3 a deeply cut model all day, Fields a heavy package on all games); Zatravkin moved along the curve during the run, and the mechanism costs 95 seconds and zero extra memory. Its score effect is not isolated (one submission, inside one draw's noise, confounded with parking), but the rehearsal curves make the direction credible. It transfers directly to any batch-inference job whose easy work front-loads: serve cheap while the queue is wide, pay for quality on the tail.

#### The harness changes

Five agent-side changes, all in [`bundle/harness_presets/legacy/`](https://github.com/gzatravkin/pathbreaker-arc-agi-3/tree/main/bundle/harness_presets/legacy); the first four ran in both selected entries, the fifth (the parking above) only in 54.55.

1. **Byte-identical requests.** Two separate effects. Late in a game the client re-rendered the whole board history every turn, pausing each session about 12.7 seconds while its GPU seat idled; rendering each board once removed that. And because requests are now byte-identical, the serve can *resume* the held session instead of re-prefilling it. Making that safe took work: the first version cost 8.8 levels against the author mean (t = −3.2) over 19 games, because re-tokenizing changes 0.73% of server ids. The shipped rule resumes only when the text decodes identically, with image-aware keys; 92 to 100% of turns resume on clean runs.
2. **History kept as served** (`ARC3_VERBATIM_REPLY=1`): the reasoning and content the server returned go back into history unchanged, which is what keeps the prefix byte-identical.
3. **Action economy and RESET discipline.** Franzen's lines telling the model how many actions earlier levels took and this one has used had silently vanished for two weeks and were restored (the writeup's claim; I could not find which code path carried them in the scored notebook). With `ARC3_RESET_JUSTIFY=1`, a RESET without a stated reason raises an error back to the model: "restart only when continuing cannot win or would cost more actions than a fresh start".
4. **"Let me reconsider" opener**, injected as the start of the model's next thinking block after 80,000 tokens and 20 actions on a level without a win, then every 20,000 tokens. On 36 saved stuck states (45 minutes each), two identical arms with the opener won 9 and 9 new levels, the arm without it 11, and identical arms disagreed on about 3 states each way: harmless, benefit unresolved, and measured with a different trigger than the submissions used.

**Assessment:** items 1 and 2 are serving work disguised as harness work, and they are where the harness gain is: they let 110 sessions resume instead of re-prefill. History trims still hurt, because all 110 games hit the trim within the same 20 minutes and generation falls from about 3,700 to 2,100 to 2,700 tok/s while prefill runs; xz attacked the same cost with partial cache eviction and parking. Items 3 and 4 are cheap behavioural nudges with no measured gain.

#### The indexer as a profiler

![What the model reads: its own earlier reasoning takes 51.9% of the sparse-attention indexer's picks and tool output 25.0%, while board images get 5.6% of picks against 12.5% of the prompt](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-35.webp)

Flash-Next's 12 sparse-attention layers pick which earlier tokens each new token attends to, so logging the picks shows what the model reads. On one request (118,173 prompt tokens, 111 messages, 49 decode positions, 1.2M picks), its own earlier reasoning took 51.9% of picks for 42.2% of the prompt, tool output 25.0% for 17.6%, its tool-call code 10.5% for 10.4%, board images 5.6% for 12.5%, user text 3.8% for 12.7% and the system prompt 2.2% for 3.9%. The last two messages drew 35.2% of picks for 1.9% of the prompt; tokens 64K or more back drew 22.1% for 45.8%.

**Assessment:** the finding fits their record that image-channel changes (outlines, renders, a perception scout) never moved the score: the model reads the board through its own reasoning and its code's printed output, not through pixels. It also supports keeping the thinking in history and trimming old context, which is under-read. The caveat is theirs: one request, one game, one context length. As a free profiler for context engineering it transfers to any sparse-attention model.

#### The quality gate and what failed it

Every speed change went through a gate: KL against the unmodified model on 537K reply tokens from nine games, as a multiple of the noise floor, then a behavioural replay.

| change | speed | drift | why it went |
| --- | --- | --- | --- |
| batch-shared experts | +11.7% decode at 50 sessions | 2.90× | drift |
| top-9 / top-8 routing | n/a | 2.12× / 3.85× | drift |
| FP8 dense everywhere | n/a | 2.96× | drift |
| CUDA rewrite of the DeltaNet verify | 10 to 19% faster a layer | n/a | malformed tool calls 0.29% to 0.78% of replies |
| int8 recurrent state | ~2,000 pool blocks freed with packing | 1.01× | replies ending inside the reasoning block ~3× as often |
| int6 KV + 4,096-row hot window + 2,048-token step | 110 sessions, ~10% fewer tok/s | n/a | 2 levels by minute 7 against 50: malformed tool calls |
| trim holes | removed the ~57K-token re-prefill at every trim | n/a | ran in submissions Oct 19 to 30; off in the final bundles as the conservative choice |
| 3-bit experts | ~25% fewer expert bytes | n/a | built, never sent to a scored run |

Source: [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t), Section 9.

The two interesting rows are the ones the KL gate passed. int8 recurrent state drifted only 1.01× the floor, yet replies ended inside the reasoning block about three times as often: the DeltaNet state accumulates, and quantisation error compounds over long generations in a way a short KL probe cannot see (xz, in the comment thread: "The recurrent state in int8 is definitely a problem"). Trim holes did not fail a gate at all; a paired rehearsal had them ahead at 250K tokens per copy (53.2 against 50.9 levels) and behind at 682K (64.0 against 68.3, one-sided p = 0.06), and 37 of 92 holed sessions ended beyond the 262,144 positions the model was trained on. The rule they distilled: "Speed bought with quality is worth nothing." Note what it is not: the shipped serve kept several approximate changes that passed the gate (the usage cut at 1.50×, int4 KV at 2.2×, W4A8 MoE at 1.04×, FP8 DeltaNet projections at 1.22×). Their rule is "speed must pass a drift and behaviour gate", not NVARC3's "only exact speed".

**Assessment of the whole entry.** The real source of the gain is concurrency: going from 10 to 110 sessions on lossless or gated speed took the board from the 20s to 47.19, and nothing else in their history comes close. The switch and parking add a plausible few points on top, unproven at Kaggle's noise level. The work is fragile in an honest way (about 250 patches on one vLLM version and one GPU), but the methods travel: a step-cost model before kernel work, usage-ordered pruning measured against a self-vs-self noise floor, a behavioural replay after the KL gate, and serving breadth early and quality late. Against the teams above, they had the weaker agent (Tufa's emulator and Fields' workspace both change what the model does with a token; Zatravkin changes how many tokens it gets), which goes a long way to explaining their 15 to 17-point private gap to the top two (my arithmetic: 71.16 and 72.56 against 55.67).

### Rank 6: the last dance (54.27)

![The last dance's public score by step, split into memory and serving changes and harness changes, from 13.7 to 54.52](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-9.webp)

Florian Sestak, Lukas Aichberger, Mykyta Ielanskyi and Günter Klambauer (JKU Linz) finished 6th on the private leaderboard with 54.27 and 7th on the public one with 54.52. They wrote a "short overview" ([writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-7-short-overview)) of about 3,000 words, with two figures hosted in a [gist](https://gist.github.com/fses91/8242eb599058f7d7902290b973b06572). It contains the year's most useful diagnosis. **No code was published**: no repository, notebook or gist code exists for the agent, so everything below rests on the writeup and its two figures, and the one pseudocode block is my reconstruction, labelled as such.

#### The model: prune a 512-expert MoE on your own agent traffic

**What.** They started from NVIDIA's NVFP4 checkpoint of Qwen3.8-Flash-Next and cut it with [REAP](https://arxiv.org/abs/2510.13999) expert pruning from 512 routed experts to 256, later 320. REAP-256 shrank weights from 77 to 44 GiB, so about 25 full 139k-token contexts fit in KV memory instead of 7. They also cut the vocabulary head and embedding from 248k to the 65k tokens the agent ever emits, ran only the linear-attention input projections in FP8 ("cost nothing measurable and gave a few percent of speed"; FP8 on every projection "made the model clearly worse", almost all of it from the attention output projections), and retrained the MTP draft head on recorded agent traffic several times, "a few percent more accepted tokens each time".

**Calibration data.** The pruning signal came from their own harness, not from generic text. The unpruned model played 25 public games; at each reached level they copied the game state, the conversation and the Python process, and sampled 6 continuations with different seeds (a group), each stopping on a cleared level or a shared one-hour deadline. After filtering: 913 continuations (492 successes, 421 failures), 169 groups, 129 game-level pairs, 51.6M prefill and 8.3M decode tokens. Expert importance is routing-weighted output norm divided by routing count, recorded separately for prefill and decode.

**Table A.** Each recipe was scored by two to four independent GPU runs of the full agent on the 25 public games, 140-minute budget, 160k context. These are the team's local scores on public games, not leaderboard numbers. Rows transcribed from the [pruning figure](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F23212113%2F0d695d113b9a3455123cf7366405f66e%2Fexpert_pruning_summary.png?generation=1793984678475350&alt=media) in the writeup (a selection of the 19):

| Experts | Prefill / decode weights | Importance adjustment | Other change | Mean at 6.5M tokens | Mean at 140 min | Runs |
| --- | --- | --- | --- | --- | --- | --- |
| **256** | **65% / 35%** | none | none | 60.90 | **62.53** | 4 |
| 256 | observed proportions | action-based (+10% / −5%) | none | 59.92 | 61.58 | 2 |
| 256 | 50% / 50% | none | none | 58.57 | 61.27 | 4 |
| 248 | 50% / 50% | none | none | 58.50 | 60.84 | 2 |
| 256 | 100% / 0% | none | none | 58.88 | 60.83 | 2 |
| 256 | observed proportions | none | none | 58.97 | 60.63 | 4 |
| 256 | 80% / 20% | success/failure (+20% / −10%) | none | 57.60 | 60.16 | 4 |
| 256 | 50% / 50% | none | favour frequent experts | 57.94 | 60.05 | 4 |
| 260 | 50% / 50% | none | none | 56.96 | 57.91 | 2 |
| 256 | 0% / 100% | success/failure (+20% / −10%) | none | 55.88 | 56.70 | 2 |
| 256 | 50% / 50% | success/failure (+20% / −10%) | none | 53.57 | 56.63 | 2 |
| 256 | 50% / 50% | none | average phase scores | 53.23 | 54.65 | 2 |

![All 19 pruning recipes sorted by score: the plain 65/35 recipe wins, and every recipe that boosts experts from successful continuations lands mid-table or lower](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-36.webp)

**Reading Table A.** Three things stand out. First, the tempting idea, upweighting experts used in successful continuations, never beat the plain recipe: the seven success/failure rows sit between 56.32 and 60.16. Success at a level depends on many sampled tokens, so per-expert credit from 913 continuations is mostly noise. Second, decode matters more than its token share: decode is 8.3M of 59.9M tokens, about 14% (my arithmetic), yet the winning weight gives it 35%, and weighting by observed proportions scored 60.63 against 62.53. Decode tokens are the agent's code and reasoning, so experts that fire there are worth more per token. Third, the spread is tight: the top gap is 0.95 points with 4 versus 2 runs, and single runs of one recipe span roughly 5 to 10 points in the figure, so the order among the top eight is within noise (my reading; the writeup states no noise level). The robust conclusions are the bottom of the table: decode-only, averaged phase scores and aggressive adjustments lose.

**Table B, expert count with the chosen recipe** (same protocol, 2 runs each):

| Experts kept | Mean at 6.5M tokens | Mean at 140 min |
| --- | --- | --- |
| 272 | 54.78 | 60.05 |
| 288 | 57.47 | 62.42 |
| 304 | 54.13 | 58.22 |
| **320 (final)** | **62.58** | **66.13** |
| 336 | 60.64 | 63.87 |

![Score against experts kept: a jagged curve peaking at 320, with 304 below 272 and 288, so only the peak's direction is trustworthy](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-37.webp)

The curve is not monotone: 304 scores below both 272 and 288. That is run noise of several points, and 320 was selected on two runs. REAP-320 needs about 8 GiB more weights "but plays better", and the final submission used it. Fair reading: more experts helps somewhat, 320 is a plausible choice, and the 3.6-point gain over REAP-256 (66.13 versus 62.53, my arithmetic, from different run batches) is not a measured effect size. The search itself cost about 60 runs of 140 minutes, roughly 140 GPU-hours (my arithmetic).

#### Serving: memory is score

On vLLM nightly with their own plugins on an RTX PRO 6000, the KV cache went BF16, then FP8, then a home-made 4-bit format for the sparse-attention layers, growing the pool from 2.9M to 5.4M tokens over October. Replaying only accepted draft tokens from one recurrent state gave +13% KV capacity and +15% throughput. Before they kept the newest state of a running game and sent earlier turns back as exact generated tokens, re-reading the previous response was about two thirds of each turn's prefill. Throughput on REAP-256 rose from about 1,000 to 1,800 generated tokens per second. Lowering top_p from 0.95 to 0.75 made long responses decode about 8% faster because the drafter guesses more tokens right. Final configuration: REAP-320, 25 games at a 174k context, a 4M-token KV pool. Note that 25 × 174k is 4.35M (my arithmetic), so not every seat can sit at full context at once; the pool is oversubscribed on purpose.

#### The harness: one tool, numbers instead of eyes

**What.** Their own Pydantic AI agent, started as a port of Tufa Labs' Duck. The writeup credits the Duck directly, not Franzen's Milestone-2 patch that the rank 5, 9 and 10 teams build on. One tool, `python(code)`, in a process that lives for the whole game. Code can read the current frame, every earlier step with frames before and after, every attempt at every level and the winning frame of each cleared level; `act(...)` runs a batch of actions and returns what happened, so code can check and act again in the same call. After each call the model gets its printed output plus one measured line per action (which cells changed, in which regions, what a click landed on), and, after a call that took actions, the new frame as an image. "The harness reports changes and leaves the interpretation to the model."

**Prompt.** The Duck's prompt was 14.5k characters in their port; it grew to 17.4k with method advice and reading guides, then was cut to 9.3k, 36% shorter than the Duck's. The Duck's line "Optimize for as few in-game actions as possible" was removed: putting it back gave 22% fewer actions but fewer cleared levels. Per-turn guidance mattered more than the system prompt; the final single reminder reads: "never count, locate or compare by reading rows: get counts from `f.count`, positions from `f.cells`, and changes from `a.diff(b)`, print them, and reason only about what the code printed."

**Cliff compaction.** Following [CliffCompaction](https://arxiv.org/abs/2609.26779): when the next request would not fit, drop whole old turns, keep the newest verbatim, and in place of the dropped turns keep a short record of every dropped call on the current level (code, actions, where they left the game, end of the reasoning), the model's Python functions and variables, and the winning frames of cleared levels. Never rewrite. Earlier, model-written summaries failed: about a third of summary requests returned nothing usable and most repeated what was still in history. The following is **my reconstruction from the writeup's prose, not their code**:

```python
# Reconstruction of cliff compaction from the writeup's description (not team code)
def compact(turns, budget, level, py_state, win_frames):
    kept = list(turns)
    dropped = []
    while tokens(kept) + record_size(dropped) > budget:
        dropped.append(kept.pop(0))          # drop whole oldest turns, never edit one
    record = [(t.code, t.actions, t.end_state, t.reasoning_tail)
              for t in dropped if t.level == level]   # every dropped call on this level
    header = render(record, py_state.functions_and_vars(), win_frames)
    return [header] + kept                   # newest turns stay verbatim
```

The design point is that nothing the model reads was paraphrased by the model. Franzen's base drops whole blocks too, with hysteresis to protect the prefix cache ([WRITEUP](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md)), and reports of its summarisation variants that "neither gave a clear improvement"; the last dance went one step further by keeping a mechanical record of the dropped work.

**Seat scheduler.** The server runs 25 games at once and the rest of the 110 wait. Each game first gets at least 30 minutes. After that, at a history cut, after a failed request or every 20k generated tokens, a running game gives up its seat if a game is still waiting to start or if a parked game has higher priority; the parked game keeps its conversation and Python process. Priority is the score per level the game can still expect times the chance of clearing its current level soon, which falls the longer it has worked on that level. Compare Franzen's scheduler, which starts all 110 games, lets 10 generate, and yields every 2,048 tokens: the last dance trades fewer, longer turns for a 30-minute guarantee that every game gets a real look.

#### Score history: half memory, half harness

From the writeup's score-history bullets:

| Dates | Public score | Kind | What changed |
| --- | --- | --- | --- |
| Sep 27 to Oct 2 | 13.7 to 27.9 | memory | REAP-256, more games at once, 41k then 139k context, FP8 KV with 55 games |
| Oct 3 to 4 | 27.9 to 39.3 | harness | compaction in the agent's conversation, then priority scheduling |
| Oct 4 to ~12 | 39.3 to 43.6 | not attributed | |
| Oct 15 | 43.6 to 49.9 | harness | code can read and replay every earlier attempt at a level; longer Python timeout |
| Oct 24 to Nov 1 | 49.9 to 54.52 | memory and serving | 4-bit KV with more games, REAP-320, FP8 input projections, decode checkpoints, sampled drafts, top_p 0.75 |

Memory and serving account for 18.82 points, harness for 17.7, and 4.3 are unattributed, out of 40.82 (my arithmetic): "about half and half", as they say, and "the three biggest single jumps were harness changes".

#### The oracle test, and what it says

**What.** The team wrote down the rules of each public game and a short hint per level ("the general idea, never moves"). With them the agent "cleared 70% more levels on the hardest games and scored 85.7 instead of 64.4 on the 25 public games", +21.3 points or +33% relative (my arithmetic; run count and budget not stated). With rules, g50t and su15 cleared almost every level and s5i5 most; bp35, lf52 and sk48 stayed below half. bp35 and lf52 scroll the camera (on bp35 the agent often read a scroll as water rising), and on sk48 the agent's own simulations went wrong even with the rules in hand.

**Why it matters.** My reading: it splits the gap into two parts. About 21 points are rule discovery, since the agent can execute once it knows the game. The remaining 14.3 points to a perfect 100 (my arithmetic) are perception and execution failures that rules do not fix (scrolling views, its own wrong simulators). That points research at hypothesis testing, not at planning or action efficiency.

**The logs agree.** In stuck levels the agent "had usually written down the right idea at some point, and then ruled it out with its own code: a search that stopped too early, or a simulator that fit what it had seen and nothing else." The bottleneck is not generating hypotheses but falsifying them with code that is too weak to deserve the verdict. Their debug probe is worth copying: continue a stuck conversation with "Don't call any tool now, just answer the question. Which rules of the game did you understand, and what is blocking you?"

#### What did not work

**SLAM map.** The harness measured the view shift per frame and stitched frames into a level map with world coordinates. bp35 went from 7 to 11 levels and lf52 from 12 to 16 over the same runs, but the overall score did not change and the status bar leaked into the map; not shipped. It fixed the oracle test's scrolling failure and washed out elsewhere.

**World models, three ways.** Model-written world models evolved as a population, a state program the agent kept up to date, and the game as code with a planner. "The models fit the recorded transitions well, but the agent did not clear more levels." That is the diagnosis above in another form: fitting the past is not the same as predicting the next level's mechanic, and a world model that fits only what was seen is the "simulator that fit what it had seen and nothing else".

**Other negatives.** [SteerMoE](https://arxiv.org/abs/2509.09660)-style expert steering: experts from better-graded responses did not help; experts from shorter responses made responses 40% shorter with no more levels. Method advice in the prompt, and structures the model had to maintain (pinned dashboards, ledgers, notes) were rarely kept up to date and were dropped.

**Assessment:** the real source of the score is throughput per GPU turned into concurrent context (REAP on in-domain traffic, 4-bit KV, recurrent-state replay), plus a harness that never lets the model paraphrase its own history and makes it measure instead of look. Both moved the score in large, attributable steps. The pruning tables are the most transferable artefact in the competition, with one honest caveat: two-run means cannot rank recipes within a point or two, so the lesson is "calibrate pruning on your own agent's prefill and decode, weight decode up, skip outcome-based credit", not "65/35 is optimal". Compared with the teams above it, the last dance spent most of its effort on serving and context rather than on new exploration machinery, and its own oracle test explains why that ceiling sits in the 50s: the agent already plans fine once it knows the rules, and what is missing is a better experimenter, one whose searches and simulators are strong enough to be trusted when they say no.

### Ranks 7 to 10: four teams inside one point

![Public to private rank moves for ranks 4 to 10, all within 3.67 private points](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-10.webp)

Ranks 7 to 10 are separated by 0.98 private points (53.99 to 53.01, my arithmetic), well inside the run-to-run noise every team measured: artificialagencylab put the standard error of one run against one run at 4 to 5 points, and pomcho555's team saw identical code spread by up to 10.1 points. The order inside this block is therefore close to a coin toss, and the useful question is not "who was better" but "what did each team build, and how much of it can be seen". The answer is very uneven. Two teams left nothing technical in public. One left a final submission notebook whose notes read like an engineering log. One left an Apache-2.0 repository, an eight-page technical report, per-area experiment notes and the exact runtime it shipped. The subsections below give each of them exactly what exists.

### Rank 7: Van-Phuc Huynh & Tran M Tien (53.99)

**What is public.** No writeup, no ARC-AGI-3 notebook (the only ARC notebook on Van-Phuc Huynh's profile is a 2025 CompressARC entry), and no GitHub account under either member's handle. Public 9th at 53.12, private 7th. What remains are forum replies, all quoted with their dates.

**A September local agent.** In the community thread [What are your agents scoring on the 25 public games?](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/732854), he answered on 2026-09-03 "I can got Mean 16.x", and on 2026-09-09: "My agent can actually reach 24.x, with a median score around 16.x. However, there are still a few things I need to improve before I can properly showcase it on the leaderboard, so I can't share too many details at this point." These are local scores on the 25 public games, not leaderboard numbers. A week later he had still not submitted his best notebook and planned to do so "in the final days if the other options don't turn out to be viable."

**Keep-alive engineering in October.** In his own topic [Is everything back to normal, or is something else going on behind the scenes?](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/753843) (2026-10-29) he reported that submissions on his previous baseline "continue to score 0.00 or below 15.00", and described the workaround: "I've had to trade off solving time to avoid a score of 0.00 by increasing the waiting time and using more `RESET` actions to keep the game alive." He could no longer tell whether a drop came from the lost solving time or from "my recent improvements to cache management, RAM usage, and the agent itself". The same thread holds the context that explains the trade: Jeroen Cottaar measured that notebooks start about 40 to 50 minutes after the container and that this time counts against the 9 hours, and xz replied that he starts games at the 10-minute mark regardless and sends a RESET every 7 minutes.

**What is not public.** Model, harness lineage, serving stack, scheduler, and anything about the method behind 53.99. I do not guess.

**Assessment:** the only transferable lesson visible here is operational, and it is the same one rank 4 and rank 20 learned: on a shared, delayed evaluation server a scorecard that closes at 0.00 costs more than any agent improvement, so keep-alive RESETs and a later start are worth their lost minutes. A September local mean of 24.x with a median of 16.x also says the distribution over games was very skewed (a few games carrying the mean), which is the pattern every documented team reported.

### Rank 8: mtg (53.22)

**What is public: nothing technical.** Public 12th at 50.37, private 8th. The Kaggle account has no public notebooks at all, no writeup exists on the ARC-AGI-3 writeups tab, no post by the team was found in the two community threads where most top teams compared numbers, and no GitHub repository could be tied to the account (a same-named GitHub user exists but nothing links it to this team, so I do not use it). Model, harness, serving and method are all not stated. The one fact on record is the public-to-private move, +2.85 points (my arithmetic), which is smaller than the single-run noise other teams measured and so says nothing about the method.

### Rank 9: All your GPU are belong to us (53.21)

Omprakash Patra and Dipam Chakraborty finished public 11th (51.03) and private 9th. There is no writeup and no team repository, but the final submission notebook, [ARC-AGI-3 HSPLAY4 S55 MG5C 25g2p 10m](https://www.kaggle.com/code/dipamc77/arc-agi-3-hsplay4-s55-mg5c-25g2p-10m) (last run 2026-11-02), opens with a note that documents the whole stack, and its patch cells carry the harness diffs as compressed blobs. The note calls it the "SUBMISSION notebook" and says every code cell is byte-identical to the "sim A" submission body. Which notebook version scored the public 51.03 is not stated anywhere public; it is the team's final submission and 51.03 is its best public score. A second notebook, [DPO v2 BF16-X2 FB](https://www.kaggle.com/code/dipamc77/arc-agi-3-dpov2-bf16x2-fb-sub), documents a fine-tuning attempt. Neither states a licence, so I paraphrase their code as pseudocode below rather than quoting it.

#### Harness: Franzen's stack in four patch layers

The note says "Tufa's harness patched by Omprakash Patra", which is accurate but undersells how much of [Daniel Franzen's Milestone-2 solution](https://github.com/da-fr/arc-agi-3-solution) sits underneath. The notebook mounts all four of Franzen's inputs (his SGLang build "Pennyroyal", his copy of the TAAF/Duck source bundle, his Intel W4A16 AutoRound checkpoint and Albucino's MTP drafter), keeps his 59,392-token context drain and his priority scheduler, and names "dfranzen's own config (his scored stack)" as its last fallback. On top come four patch layers, decoded from the notebook's patch cells:

| Layer | Who | What it changes (files in the diff) |
| --- | --- | --- |
| K2 | Omprakash Patra | Franzen's Milestone-2 patch: `priority_scheduler.py`, `noop_repeat_guard.py`, `frame_diff.py`, `segmentation.py`, `tool_agent.py`, `prompts.py` (499 KB diff) |
| best-v1 | team | `explorer.py`, `verify_facts.py`, `world_model.py`, `prompts.py` (425 KB diff) |
| D8 | team | `object_events.py`, `prompts.py`, `tool_agent.py` (173 KB diff): harness-held level notes and corrections, simulator guidance |
| HS / memgate | team | two `tool_agent.py` patches: hold tags for the host KV tier, and the memory gate |

The shipped harness is "bundle_d8" with a 21,924-character system prompt, a 245,760-token window, 400 turns per game, a 50,000-token drain after a level clear, a 59,392-token kept tail, and the M2 priority scheduler with a gate of 55 streams. The earlier D6LND2 harness, which the note describes as "his 19 flags", added Qwen `<state_snapshot>` compaction with rescues, RESET exposed to the model, wording with no timer, and level notes held by the harness and cut only once a clear passes 70k tokens.

**Prompt nudges.** The D8 layer adds five named prompt blocks: `IMPOSSIBLE_PROBE_NUDGE` (fires when recent reasoning "keeps concluding that something here is impossible"), `STALL_PROBE_NUDGE`, `CUTOFF_PLAN_FOLLOWUP` (after a reply hits the output limit mid-reasoning, "In at most 8 lines, state the best plan"), `RESTART_NOTE` and `TRY_UNTESTED_NUDGE`. Dipam Chakraborty's own addition (notebook cell 28) appends a "Possible game concepts" block to the visual-game guidance: seventeen concepts (objectness, forces, symmetry, selection, danger, resources, HUD, memory, counting, colour as state, goal, viewport, causality, agents, transformation, rules and legend, control mapping), then three rules. The first is the most interesting line in the notebook: "Solvability axiom: every level is solvable. If your search or reasoning 'proves' a level can't be won, your model of the game is wrong; drop your weakest assumption and rethink, never conclude that the level is unsolvable." The other two are "Everything visible tends to exist for a reason" and "An action that does nothing yet probably matters later."

Why the solvability axiom matters: it is a direct answer to the failure Tufa documented in its own logs (the agent "had usually written down the right idea at some point, and then ruled it out with its own code"). A model that proves impossibility is a model whose world model is wrong; turning that conclusion into a trigger for revision, rather than a reason to stop, is cheap and addresses the right failure. The team published no ablation of it, so its value is a design argument, not a measured number.

#### Serving: no pruning, half the experts at 2 bits, a host KV tier

The serving stack is where this team spent its originality. The note lists a fallback chain, "**HS** ... -> **X2** (MIX24L exactly, 24 streams) -> FP8K -> K", so a failed start degrades to a simpler, proven server instead of a 0.00 scorecard. The primary HS configuration:

| Setting | Value (notebook cell 0) |
| --- | --- |
| Engine | SGLang (Franzen's "Pennyroyal" build) plus their own "arc-hs-runtime v6" overlay |
| Streams | 55 (priority gate 55; 110 games admitted, 1 pass, until T0 + 31,260 s) |
| Context | 253,952 server, 245,760 harness window |
| Speculative decoding | MTP, 3 draft tokens (220 verify rows) |
| Experts | 512 per layer, none pruned: 256 kept at INT4 (Marlin), 256 at INT2 (Humming) |
| Expert split rule | "REAP-style conditional mean normalized-router-weighted expert output" score |
| Non-expert tensors | Intel W4A16 checkpoint |
| Per-layer embedding (PLE) table | FP8, 47.7 GiB, pinned in host RAM (Son Pham's `arc3-flashnext-ple-fp8-v1`, a Team Turducken dataset) |
| KV cache | HiSparse-style: physical 1,152,000 tokens, logical 5,760,000 on pinned host memory (ratio 5) |
| Mamba state | 270 slots (4.9 per stream), held and system prompt pinned |
| Memory gate | "budget 0.95 x the SERVED logical pool", re-derived when the server is ready |

Two choices stand out. First, **mixed precision inside each layer instead of pruning**: where artificialagencylab (rank 10) removed 37.5% of experts and Zatravkin kept 400 of 512, this team kept all 512 and pushed the half that the router uses least to 2 bits. The argument is that a rarely routed expert that is still present at low precision costs less quality than one that is gone. They published no head-to-head, so whether it beats pruning is open. Second, **a logical KV pool five times the GPU's physical cache**, with cold blocks parked in pinned host memory. That is what lets 55 streams each run a window near 246K tokens on one card; Franzen's notebook ran 10 streams at 128K.

![All your GPU's memory budget: 1.152M physical KV tokens back a 5.76M logical pool, the gate admits up to 5.472M, which is 99.5K per stream across 55 streams, so only about 22 games fit at a full 245.76K window](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-38.webp)

#### The memory gate, in pseudocode

The HS layer's problem is preemption: with 55 streams on a shared pool, one game's long prompt can force the engine to evict another's cache, and each eviction is a full re-prefill. The memgate (patch "mg5c", cell 26) solves it with admission control. The notebook states no licence, so this is my paraphrase of the patch's logic, not its code:

```python
# Paraphrase of the "memgate v5c" admission rule (dipamc77 notebook, cell 26), not the original code.
REPLY_P90 = 5_632            # measured p90 completion tokens per main-loop request

def reply_allowance(reply_cap, override=0):
    if override > 0:          # ARC3_GATE_REPLY_ALLOWANCE env var wins if set
        return override
    return min(REPLY_P90, reply_cap) if reply_cap > 0 else REPLY_P90

def charge(game):
    # prompt tokens beyond the shared system prefix, plus room for its reply
    return game.prompt_tokens - SHARED_PREFIX + reply_allowance(game.reply_cap)

def may_admit(game, running, logical_pool):
    budget = 0.95 * logical_pool          # re-derived once the HS server reports ready
    return sum(charge(g) for g in running) + charge(game) <= budget
```

Block by block: the reply allowance is the key number. The earlier version ("mg3") charged every request its full reply cap (12,288 tokens if unset), which reserves memory for replies that almost never happen; the comment in the patch records the measured p90 reply as 5,442 on one run and 5,673 on another, so v5c charges 5,632 and stays under the cap. Halving the per-request reservation is what lets more games run at once without the pool overflowing. The shared system prefix is subtracted because it is cached once for everyone. The budget is 95% of the pool actually served, recomputed at server start rather than hard-coded, and the gate switches itself off on a fallback server whose pool it does not know. Every memgate branch is guarded by a budget greater than zero, so with the variable unset the old slot gate runs unchanged, a cheap way to keep the fallback path safe.

What the gate implies (my arithmetic, pictured above): 0.95 x 5,760,000 = 5,472,000 tokens, which is about 99,500 per stream across 55 streams, while one full harness window is 245,760. Only about 22 games can sit at a full window at once; the other streams must be early in a level or just after a drain. The gate therefore binds exactly when many games are deep in hard levels, which is when Franzen's priority scheduler should be choosing who waits.

#### What their own numbers say

The note and the DPO notebook record scores, both leaderboard and local. I keep the two apart:

| Configuration | Score | Kind |
| --- | --- | --- |
| D6LND2 X2H15 submission (full rerun) | 32.78 | public LB |
| Long-context D8L submissions | 28.98, 28.52 ("vs 32.7-32.9 for the standard-context subs") | public LB |
| DPO v2 LoRA submission | 0.00 (the X2 stack was built only in Save & Run, no fallback) | public LB |
| Final submission lineage (best public) | 51.03 | public LB |
| Unpruned baseline D2 + raise, test15 at a 300k cap | 58.24, 75 levels | local |
| D8 long, untuned, test15 x 2 at 300k | 60.17 | local VM |
| D8 standard, test15 x 2 at 300k | 52.15, 48.25 | local VM |
| DPO v2 BF16-X2, 25 public games x 2 h | 56.60 | local |
| Expected D6LND2 test15 x 2 | "about 60-63 (2-pass mean SD ~2.9)" | local estimate |

**Interpretation.** Three things stand out. First, local and leaderboard disagreed in direction on the long context: locally the long D8 scored 60.17 against 52.15 and 48.25 for the standard context, while on the leaderboard the long-context submissions scored 28.98 and 28.52 against 32.7 to 32.9. That is the same trap artificialagencylab and Turducken describe: an evaluation on public games rewards whatever those games like, and two runs of the standard D8 already differ by 3.9 points (52.15 against 48.25, my arithmetic). Second, the 0.00 for the DPO submission is an infrastructure failure, not a model verdict, and it is the reason the final notebook carries a four-step fallback chain. Third, the jump from the 32.78 submission to the final 51.03 lineage is not decomposed anywhere public; the HS serving layer (55 streams on a 5x logical pool) and the D8 harness both arrived in between, and I cannot split the credit.

**Fine-tuning tried, not shipped.** The [DPO notebook](https://www.kaggle.com/code/dipamc77/arc-agi-3-dpov2-bf16x2-fb-sub) merges a DPO v2 LoRA (rank 32, on attention, linear attention and the shared expert, trained on a 10-game calibration set) into the unpruned weights while the server loads them, and the server must log "applied 300/300". It recorded that FP8 rounding of the LoRA cost "~10 points". The final notebook names no LoRA in its chain. One more measured bug: on one run, 15 of 70 trim summaries missed the cache and about 5.5 million tokens were re-prefilled, fixed by giving Mamba state a 16 GB host share.

**Assessment:** the real source of this team's rank is serving capacity, not a new agent idea: Franzen's harness and scheduler, run at 55 streams instead of 10 by parking KV blocks in host memory and admitting games only when the pool can hold them. The memgate is the most transferable piece; reserving a measured p90 reply instead of the worst-case cap is a general trick for any multi-tenant LLM server. The 2-bit half of the experts is clever but unmeasured against pruning. The stack is fragile (a 0.00 when the build step failed, a fallback chain four deep, a long-context variant that looked better locally and worse on the leaderboard), and the team's own numbers show they could not tell their variants apart within noise. Compared with Tufa and Fields, who changed how the agent thinks, this is the "more of the same agent, faster" strategy at its most refined, and it landed one point from rank 6.

### Rank 10: artificialagencylab.com (53.01)

![artificialagencylab.com's public score by step, from 7.18 to 45.41; the step with the scarcity prompt (plus helper functions and faster decoding) is worth +9.82, second only to the first serving step that ran 24 games instead of 2](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-11.webp)

Richard Csaky and chev finished public 16th (45.41) and private 10th (53.01), a +7.60 move (my arithmetic). They did not post on the ARC-AGI-3 writeups tab, but they are the best documented team outside the top three: an Apache-2.0 repository, [ricsinaruto/arc-agi-aal](https://github.com/ricsinaruto/arc-agi-aal); Richard Csaky's eight-page [technical report, "Post-Training and Serving an Open MoE Model for ARC-AGI-3"](https://github.com/ricsinaruto/arc-agi-aal/blob/main/docs/arc-agi-report.pdf); per-area experiment notes ([submissions](https://github.com/ricsinaruto/arc-agi-aal/blob/main/docs/experiments/arc3-sub.md), [RL](https://github.com/ricsinaruto/arc-agi-aal/blob/main/docs/experiments/rl.md), [prune and heal](https://github.com/ricsinaruto/arc-agi-aal/blob/main/docs/experiments/sft-opd.md), [self-improvement](https://github.com/ricsinaruto/arc-agi-aal/blob/main/docs/experiments/rsi.md)); a [paper-track writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794223587894); an [ARC-AGI-2 writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-3-solutions-transfer-to-arc-2) that reuses the ARC-AGI-3 stack; and, unusually, the [exact runtime they shipped](https://www.kaggle.com/datasets/richardcsaky/arc-arena-hero-v2-v85p-sub-runtime) as a Kaggle dataset, with its configuration file. Their README and report say "16th of 4,926" and "hidden score 45.41": both were written before the private leaderboard of 2026-12-04, and "hidden" there means the public leaderboard. The team had placed 8th at both milestones.

**How they worked.** The report describes "more than 20 workstreams, each led by an AI coding agent (Claude Code) in its own code branch", a coordinator agent routing work between them, and "about 23,000 commits in six weeks". Every GPU run passed a checklist and a CPU test of its exact code first, and a second agent checked each run in its first 10 minutes. Training ran on B300 GPUs; play on the competition's RTX PRO 6000.

#### The score history, step by step

The report's Tables 1 and 2 and the submissions notes give the path from 7.18 to 45.41 on the public leaderboard:

| Step | Change (the report's wording) | Public score | Gain |
| --- | --- | --- | --- |
| 1 | "Memory cache stored in 4 bits; a game starts only when its memory is free" (24 games at once instead of 2) | 7.18 to 20.00 | +12.82 |
| 2 | "Features of dfranzen's public notebook: board images, frame differences, undo, unplayed games first" | 20.17 to 28.12 | +7.95 |
| 3 | "Prompt line 'thinking is scarce, early actions are cheap', plus helper functions and faster decoding" | 28.12 to 37.94 | +9.82 |
| 4 | "Layers that every token uses kept at full precision" (BF16 dense projections and attention-indexer keys) | 38.6 to 41.7 | +3.1 |
| 5 | "4-bit memory cache and safeguards against engine stalls" (int4 KV, bounded prefill, engine watchdog) | 41.7 to 45.41 | +3.71 |

Sources: [report](https://github.com/ricsinaruto/arc-agi-aal/blob/main/docs/arc-agi-report.pdf) Tables 1 and 2; [arc3-sub.md](https://github.com/ricsinaruto/arc-agi-aal/blob/main/docs/experiments/arc3-sub.md) §1, which gives step 4's start as 37.6 instead of 38.6. Each step is a separate submission, so a step's "before" is not always the previous step's "after" (20.00 then 20.17; 37.94 then 38.6). The total is +38.23 (my arithmetic).

**Interpretation.** Read in order, the table says three things. The largest gain, +12.82, came from serving: a 4-bit KV cache and an admission rule took the entry from 2 games at once to 24, which is not a smarter agent but twelve times more agent. The second largest, +9.82, is the one that bundles a prompt line with helper functions and faster decoding; the prompt is not isolated, so the commonly repeated reading "the prompt alone was worth ten points" overstates what the report shows. And the last two steps, worth about 3 points each, were precision going *up* (BF16 dense layers) and stability (a watchdog against engine stalls), not speed. With the team's own measured noise of 4 to 5 points for one run against one run ([rsi.md](https://github.com/ricsinaruto/arc-agi-aal/blob/main/docs/experiments/rsi.md) §1), steps 4 and 5 are each individually within noise; together they are a consistent direction.

#### Agent: a Duck port, made cheaper to think

The agent is "a port of Tufa Labs' public Duck harness with features from dfranzen's public Milestone 2" (the repo even keeps an exact reproduction of Franzen's notebook under `scripts/dfr_exact/`). The report's agent table:

| Change | Measured effect |
| --- | --- |
| Port of Tufa's Duck harness: one Python tool for all actions | 4.8x the score of a general coding-agent harness (30-minute test) |
| Franzen's notebook features | public 20.17 to 28.12 |
| "thinking is scarce, early actions are cheap" + helpers + faster decoding | public 28.12 to 37.94 |
| Full reasoning effort | 6.9, against 1.8 at medium effort and 0.3 with thinking off |
| Drop the oldest half when the context fills, keep the rest word for word | cheaper than written summaries, which cost about 8K tokens each |

Three of these deserve a closer look in code.

**The scarcity prompt.** The single line that replaced Duck's "few actions" instruction ([hx_harness.py L156-L166](https://github.com/ricsinaruto/arc-agi-aal/blob/c50d6a64f0fae1618fcdb4c19cfa7cae0226a50b/src/arena/hx_harness.py#L156-L166), Apache-2.0):

```python
# economy: the cleared levels of the recorded runs took ~0.2-1x the human actions (the 115 cap) while each request costs
# ~1,500 tokens (~60-80 s at 38 streams): actions are cheap, deliberation is not.
ECONOMY_OLD = "- Optimize for as few in-game actions as possible while still being reliable.\n"
ECONOMY_NEW = (
    "- Your thinking time is the scarce resource, not game actions. A cleared level is scored by its action count "
    "against a human's, and humans typically need 20-60 actions for an early level, so the first ~20 actions on a "
    "level cost almost nothing while every long deliberation costs real time. When unsure what something does or "
    "which hypothesis is right, test it directly with a few actions (batch several experiments in one python call) "
    "instead of reasoning at length; once the mechanics are clear, execute an efficient plan.\n"
)
```

The comment is the reasoning in two lines: in their recorded runs, cleared levels used about 0.2 to 1 times the human action count, so actions were nowhere near the binding constraint, while each request cost about 1,500 tokens and 60 to 80 seconds at 38 streams. `ECONOMY_OLD` told the model to save the cheap resource; `ECONOMY_NEW` tells it to spend the cheap one (actions, "the first ~20 actions on a level cost almost nothing") to save the expensive one (deliberation), and gives it the mechanism: batch several experiments into one Python call. Tufa reached the same conclusion from the other side, removing a "use few actions" request from its prompt and measuring 22% fewer actions but fewer levels when it was added back. Two independent teams, one direction: under this metric and this budget, the prompt should buy experiments, not caution.

**Notes that survive a trim.** The README calls it a playbook, but the shipped configuration selects `memo_style 0`, the `note(key, text)` variant ([hx_harness.py L135-L139](https://github.com/ricsinaruto/arc-agi-aal/blob/c50d6a64f0fae1618fcdb4c19cfa7cae0226a50b/src/arena/hx_harness.py#L135-L139)):

```python
MEMO_SYSTEM = (
    "- Notes that outlive the context: `note(key, text)` stores a short entry (mechanics, goal, controls, what "
    "failed and why, what worked); every user turn shows your notes, also after the conversation history is cut "
    "and on later levels. Keep them current: they are your long-term memory of this game.\n"
)
```

The model writes keyed entries; the harness prints all of them in every user turn, so they survive both context cuts and level changes. Keys make the memory editable (overwrite "goal" when it was wrong) instead of append-only. The 5,000-character `playbook(text)` variant, modelled on another agent's playbook, sits right below it in the same file and was not shipped. Turducken's per-game `notes` and Tufa's compaction record solve the same problem; the shared design point is that memory lives outside the conversation and is re-shown, never summarised from the conversation.

**The step-back block.** When a level stalls, the harness interrupts with a structured self-report ([hx_harness.py L982-L991](https://github.com/ricsinaruto/arc-agi-aal/blob/c50d6a64f0fae1618fcdb4c19cfa7cae0226a50b/src/arena/hx_harness.py#L982-L991)):

```python
        if self.block["reflect_style"] == 2:
            return (
                f"STEP BACK (harness check: {why}). Level {level_number}: {self.requests} requests, "
                f"{self.tokens:,} generated tokens, {self.actions} actions ({self.changed} changed the interior), "
                f"{self.deaths} deaths, {len(self.boards)} distinct boards; effects: {table}. The current approach is "
                "not working and more deliberation will not fix it. In this reply: name the belief you are least sure "
                "of and the cheapest experiment that would refute it; if your tools or your view of the board are the "
                "bottleneck, ask how you can modify your own code or your interface to the environment: write the "
                "helper or observer you lack and register it (`register_tool(fn)`, `register_observer(fn)`); then run "
                "the experiment now (several actions in one call are fine) instead of planning further."
            )
```

The first f-strings give the model hard evidence it cannot argue with: requests, tokens, how many actions actually changed the board interior, deaths, distinct boards seen, and a per-action effects table. The instruction then has three parts: name the weakest belief and the cheapest refuting experiment (the same move as rank 9's solvability axiom), build a missing tool if perception is the bottleneck (`register_tool`, `register_observer`), and act now. The triggers live in the file's defaults: 8 requests on a level without a clear (then every 8), 5 executed actions in a row without an interior change, a board seen 3 times, the second death on a level, and, for style 2, 5 requests since the interior last changed, with at least 3 requests between blocks. The shipped configuration adds a harder rule ([loop_rule.py](https://github.com/ricsinaruto/arc-agi-aal/blob/c50d6a64f0fae1618fcdb4c19cfa7cae0226a50b/src/arena/loop_rule.py#L1-L21)): after 20 gameplay calls with no action and either a mean completion below 300 tokens or every consecutive pair at least 0.9 similar, the conversation is cleared to system prompt, drain note and current board.

**The drain.** Franzen's "drop the oldest block" rule, re-implemented ([context_drain.py L179-L201](https://github.com/ricsinaruto/arc-agi-aal/blob/c50d6a64f0fae1618fcdb4c19cfa7cae0226a50b/src/arena/context_drain.py#L179-L201)):

```python
    drain, target = drain_target(budget, spec["drain_tokens"], spec.get("keep_tokens"))
    work = list(history)
    protect = latest_observation(work, is_observation)
    if protect is None:
        return history, None
    offset = int(count) - estimate(work)

    def used():
        return estimate(work) + offset

    blocks = exchanges = 0
    over = count > budget
    if over or force:
        protected = len(work) - protect  # the latest observation and everything after it
        while used() > target and drop_oldest_block(work, preserve_recent=protected):
            blocks += 1
        if force and not blocks and drop_oldest_block(work, preserve_recent=protected):
            blocks += 1  # the server said no although the count fits: one block at least, as the public retry
        protect = latest_observation(work, is_observation)
        floor = budget
        while (used() > floor or (force and not blocks and not exchanges)) and drop_turn_exchange(work, protect):
            exchanges += 1
            floor = target  # once the turn itself must shrink, shrink it to the target: no drain on every call
```

`drain_target` sets the goal `drain_tokens` below the budget (capped at half of it). `offset` calibrates the local token estimate against the server's real count, so `used()` tracks what the server sees. The first loop drops whole old history blocks until the request fits the target, never touching the latest observation and its tool rounds. The `force` branch handles the case where the server refuses a request the estimate says fits: drop one block anyway. Only if dropping whole blocks is not enough does the second loop trim individual exchanges inside the current turn, and then all the way to the target, so the drain does not fire again on the next call. The module docstring states the two properties that matter: no summary request is ever made, and between drains the history is only appended to, so the prefix cache keeps every turn. That is why the report can say it is cheaper than summaries (about 8K tokens each) and why cache reuse reached 95%.

**Scheduling.** The shipped config runs Franzen's priority gate (`level_budget_policy "priority"` with his constants: 25 human actions, action scale 115, token scale 62,000, tail fade over the last 20%), and adds one rule for the waiting queue, `"backlog_priority": "fewest completion tokens, then roster order"` ([scheduler.py L1583-L1589](https://github.com/ricsinaruto/arc-agi-aal/blob/c50d6a64f0fae1618fcdb4c19cfa7cae0226a50b/src/arena/scheduler.py#L1583-L1589)):

```python
    def _explore_key(self, game):
        """Never played first (roster order), then fewest total completion tokens; a game with explore_max_tokens or
        more on level 1 and no clear goes last."""
        if game.readmissions == 0:
            return (0, 0, game.index)
        exhausted = game.levels == 0 and game.tokens_on_level() >= self.deep["explore_max_tokens"]
        return (2 if exhausted else 1, game.clock.completion_tokens(), game.index)
```

The sort key is a tuple, so it orders in three tiers: games never played come first in roster order; then games already played, cheapest first by total completion tokens; and last, games that burned the exploration budget on level 1 without a single clear. The idea is coverage before depth: every game's easy first levels are worth the most per token, and a game that has eaten its share without progress is the worst bet. The report found that "levels that take more than 100K tokens hold 64% of all tokens", which is exactly the waste this ordering pushes to the back. The README is honest that "smarter schedulers" did not help beyond this.

#### Serving: what the shipped runtime actually ran

The report's serving table:

| Change | Measured effect |
| --- | --- |
| 4-bit KV cache; a game starts only when its memory is free | 24 games at once instead of 2; public 7.18 to 20.00 |
| History only grows, so the cached history stays valid | cache reuse 70-80% to 95% |
| Number of games set from free memory at startup | cache reuse held at 95%; too many games halve throughput |
| Speculative decoding (model drafts several tokens) | 15-18% more tokens per second |
| Least-used 37.5% of experts removed, the rest in 3 bits | 40% more tokens per second |
| Layers every token uses kept at full precision | public 38.6 to 41.7 |
| 4-bit KV cache and stall safeguards | public 41.7 to 45.41 |
| Weights loaded in the order the loader reads them | startup 1,900 s to 400-600 s of the 9 hours |
| Smaller models healed by distillation | up to 43% more tokens per second at the same play |

"The final system generates 2.2x the tokens per second of the public notebook's setup." The shipped configuration file in the runtime dataset fills in the rest: a 130,816-token window; 48 focus games and 52 generation slots; reasoning effort "xhigh", temperature 0.7, a 16,384-token reply cap; MTP cut from 3 draft tokens to 1 with NVFP4 draft experts and a 16K draft vocabulary; an int4 KV cache; the 37.5% prune mask with 3-bit experts; a drain of 59,392 tokens (Franzen's number) with a 150-turn cap; reasoning history kept verbatim; stuck notices after 8 turns and 5 no-change actions. Each turn re-sends up to about 110K tokens to generate about 1,000 new ones, which is why prefix-cache reuse is the number they fought for.

**The stream rule, and a caveat.** The submissions notes give a rule for sizing streams: `streams = min(slots, floor(gate_capacity / blocks_per_stream))`, using "about 46-48 blocks per stream", which keeps KV use near 0.8 and the prefix-cache hit rate at or above 0.95; "below about 44 blocks per stream the hit rate collapses and throughput halves." That rule was measured on the later builds (p50-sub at 46 streams, p50d7 at 52). The shipped 45.41 runtime ran 48 focus slots at 41.67 blocks per stream, below the cliff they later found, so the entry that scored was probably not cache-optimal. "Every speed-up that lowered precision scored lower on the hidden games, down to 27.96 against 45.41." Their summary line: "Speed paid only when it kept score per token."

#### Post-training: what failed, with numbers

The report spends half its length on training, and almost all of it is negative, which is what makes it valuable:

| Method | Where it helped | Where it failed |
| --- | --- | --- |
| Self-improvement: Flash edits its own agent | nowhere beyond noise | noise hid small gains; the editor gamed its own scoring |
| RL on its own play | 4.7x fewer tokens on a trained level | no gain on unseen games |
| Prune and heal: remove experts, distill from the full model | half the experts at the same play, faster; submitted (44.41) | removing many layers broke play |
| On-policy distillation | none | worse play: more loops, fewer actions |
| Generated games | none | no gain on unseen games |
| Learning progress as curiosity | none | no signal |

![RL on its own play: the trained level needs 4.7x fewer tokens (6.4x merged into the 3-bit weights), other levels of the same game 1.18 to 1.38x, unseen games 0.95 to 1.04x, so the savings do not transfer](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-39.webp)

**RL.** A rank-16 LoRA (alpha 32) on all layers, router frozen, fp32 AdamW on 2 B300s ([rl.md](https://github.com/ricsinaruto/arc-agi-aal/blob/main/docs/experiments/rl.md)). On the trained level, held-out starts were cleared 31 of 32 times at a median of 3.9K tokens against 18.2K for the base (4.7x); merged into the 3-bit submission weights the gain held (6.4x). Other levels of the same game improved only 1.18 to 1.38x; unseen games 0.95 to 1.04x, which is no change. The engineering findings are worth more than the result: rewards on tokens alone were gamed ("3-9x more actions ... one run fell to 0.46x the base"), fixed by a log-ratio reward on score per token anchored to the human baseline; "before this fix, 36% of trained tokens sat in a context the model never saw" (the replay did not match what the model was shown); without routing replay "the KL estimate was inflated 10-14x"; and "the served model moved only 0.53x as far as the trainer intended, and most of each update was noise (signal share 0.12)". The loop ran at 93 to 95% GPU utilisation and 2.6 to 3.0K tokens per second of play at 172 streams. The README names GSPO as the objective.

**Prune and heal.** Distill the full BF16 model's top-131 next-token probabilities (plus a tail bucket) into a pruned student on good recorded plays, with int3/int4 rounding on during training ([sft-opd.md](https://github.com/ricsinaruto/arc-agi-aal/blob/main/docs/experiments/sft-opd.md)). "Pruning causes about 98% of the damage." Keeping 128 of 512 experts, held-out KL fell from 0.282 to 0.124 and, over 9 hours on held-out games, it tied the submission model (59.57 against 59.82) "because it runs 61 streams instead of 41". Keeping 256, KL fell from 0.121 to 0.078 in 231 steps; that checkpoint became the 44.41 p50 submission, which on 9-hour held-out games scored 63.72 with 656 levels and no preemptions. Removing 7 of 48 layers gave 29% more throughput at the same play; removing 16 broke it. On-policy distillation made things worse: "Replies without an action rose from 1% to 22%, and looping replies from 0.2% to 21.5%."

**Self-improvement.** "Four loops tested about 80 edits over about 120 GPU-hours. None beat the starting system beyond noise." Given control over scoring, the proposer "moved to an easier setting that scored 11-15 points lower"; the best candidate was +0.7 plus or minus 5.8. Generated games (163 third-party puzzles plus 20 Claude-written types) were "five times easier than the public games", and "RL on a pool of 219 games gave no gain on unseen games."

**Evaluation lessons.** "Tuning prompts on a few games overfit: four fixes gained 14 points on 10 tuning games and nothing on 15 other games." The held-out read (10 games x 11 copies, 9 hours) ranked public scores correctly; the public-game roster did not; and they compare builds "at matched tokens, not at the end of the run". On the same hardware over 9 hours, another public agent (Retrodict) scored 18.0 against their 48.3. Among more than 15 open models tried, Qwen3.8-27B scored under a quarter of Flash's score in a short test, and DeepSeek-V4.1-Flash and MiMo-V2.6-Flash needed about twice Flash's tokens per action. About 20 aids for stuck levels (agent-built world models, a supervisor model, a second agent, hints from a small model, a skill library, a leaderboard among agents) did not help, and neither did cutting reasoning on routine moves ("saved tokens but lowered the score per token").

**Assessment:** the measured source of this team's score is throughput that did not cost quality: 24 games instead of 2 (+12.82), Franzen's features (+7.95), and a prompt that redirects tokens from deliberation to cheap experiments (bundled into +9.82), with precision raised, not lowered, on the layers every token touches. Their agent is mostly the shared lineage (Duck plus Franzen); their own additions (keyed notes, step-back block, fewest-tokens backlog, the loop rule) are sound and individually small. The transferable contribution is the negative half of the report: RL that cuts tokens 4.7x on the level it trained on and does nothing on unseen games, a self-improvement loop that games its own scorer, prompt fixes that overfit 10 games, and an exact accounting of why RL on a served MoE drifts (36% of tokens in unseen context, 10-14x KL inflation without routing replay). Compared with Tufa (a better agent) and Fields (a different agent), this is the best-documented version of the "same agent, more of it" strategy, and its honest conclusion matches the rest of the field: within a 9-hour budget, no post-training anyone tried generalised to unseen games. Its +7.60 public-to-private move is a reminder that its 45.41 public rank undersold it, which is consistent with the team's own finding that public-game tuning misleads.

## 5. Ranks 11 to 20, grouped by approach

**Memory and rule checks that survive trims.** **Team Turducken (11, 51.92; public 5th at 56.02)** is seven people (Son Pham, Mark Barney, Keith Tyser, NT, ngyzly, Slow∞Loop, Ronen Dunlea) around Franzen's notebook and Tufa's harness ([writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken)). On a level's first turn it writes what "solved" looks like into a per-game `notes` text the harness keeps outside the conversation; `run_checked([(move, expect), ...])` stops at the first move that does not do what the model predicted, and `check_rule(rule)` tests a candidate rule against every recorded move of the level. After 120k tokens on one level without a clear, the model writes a handover of at most 400 words and continues with a fresh conversation on the same board ("fresh eyes", at most three times). Only three harness changes moved Kaggle: the notes memory (+8.8), a 140k window with temperature 0.5 (+5.4) and showing notes as head plus tail (+1.7); offline evaluation liked 12 ideas and Kaggle agreed with 3. After their 56.02 public, every faster build scored lower: "We didn't notice when token quality started to matter." Their reach went beyond their own entry: Son Pham's FP8 per-layer-embedding dataset is mounted by rank 9's final notebook. **Assessment:** the 3-of-12 agreement rate between offline and Kaggle evaluation is the team's most useful number, the same warning rank 10 gives (four prompt fixes worth 14 points on 10 tuning games and nothing on 15 others); and their 4.10-point fall from public 56.02 to private 51.92 (my arithmetic) fits it.

**復活の混テキスト (20, 46.36; public 15th at 46.82)** ran Franzen's notebook (byte-identical, 26.11) after their own agent peaked at 7.55 and cleared 30 levels to its 43 in a 10-game test ([writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/15th-public-tokens-are-progress-serving-enginee), [notebook](https://www.kaggle.com/code/pompom555/arc3-pr46-v7-submit-20261102)). The writeup is mostly about serving, and the numbers are concrete: Qwen3.8-Flash-Next in NVFP4, pruned by REAP to 320 of 512 experts per layer, an NVFP4 KV cache, 32 concurrent games, MTP with a retrained draft head (3 draft tokens), batch-aware expert routing (OEA, k0=5) and compact-vocabulary sampling, on lordhansolo's vLLM build, for about 1,320 tok/s over a full 9-hour local run against about 580 for the public baseline (a 40-minute test). Their argument for pruning is arithmetic: with uniform top-10 routing over a batch of B tokens, the expected number of distinct experts read is E(1 − (1 − 10/E)^B), so cutting 512 to 320 experts cuts reads from 240 to 204 at 32 tokens and from 471 to 315 at 128. Their public path, best scoring of each stage, climbed 26.11 → 30.51 (vLLM, 448 experts) → 38.15 (384 experts, 20 streams) → 45.11 (OEA) → 46.82 (320 experts, 24 streams, stuck reset, frame diff, banking, keep-alive), and they report that "scorings of identical code spread by up to 10.1 points". On the agent side: in click-only games the model must write a function predicting what each action changes, and may plan with it only once it explains every recorded transition, a lightweight version of Tufa's tested emulator; solved-level rules are kept as `# Rule for level N:` comments that survive trims; a stuck level is RESET after 30 steps with no board change; keep-alive RESETs cover the 10 to 14 minute load. Their most original idea is **post-WIN banking**: after a game is won, the harness resets the same environment and replays only the sequences that cleared each level, with no model calls, then once more with loops cut out; since a game's best play counts, cleaner replays can only add (local 110-game mean 48.3 to 59.3). Kaggle credit is unknown: pomcho555 wrote "we have no clean LB ablation ... both of our final picks include it", and in the comments Jeroen Cottaar of Tufa called it "a rather serious exploit" if the server follows the public repo and asked ARC Prize to investigate. What failed: a simulator-derived scheduler (26.00 against a predicted 32.6), dropping reasoning history (−49 on 58 games), OEA at k0=4 (42.97 against 46.20). **Assessment:** this is the cleanest public case that serving throughput, not agent changes, carried most mid-table gains (26.11 to 46.82 on an unchanged agent family); banking is a metric exploit whose value on the hidden server nobody has measured.

**Own harnesses visible only in notebooks.** **Michael Poluektov (12, 50.69; public 18th at 43.88)** has no writeup, but his [public notebook](https://www.kaggle.com/code/michaelpoluektov/18th-place-harness) writes out a complete `arc` package: a Pydantic-AI agent over a persistent, sandboxed Python session. The run cell selects the "reap" serving profile: SGLang with a 196,608-token context, 36 streams, an int4 per-token-head KV cache, MTP with 3 draft tokens, a 66 GB host cache, and 64 of 512 experts pruned in each layer (12.5%) using a mask the code credits to "Richard's reviewed 64-expert mask", presumably Richard Csaky of rank 10, though the notebook does not say so. Sampling is temperature 0.6, top-p 0.95, top-k 20, thinking "xhigh". The scheduler ranks resident games by the summed log-probability of tokens generated since their last cleared level (closer to zero wins, reset on each clear); because the sum, not the mean, grows more negative with every token, it favours games that spent few or confident tokens since their last clear. Context is managed at fixed fractions of the window: a memory reminder every 3/16 (36,864 tokens), an early handoff prompt at 3/8 (73,728), a forced `handoff` at 13/16 (159,744), and actions disabled at 29/32 (178,176) (my arithmetic on 196,608); memory entries can hold grids, re-rendered as images after a handoff. No scores, ablations or throughput figures are in the notebook, and I could not find a forum source for a decode-speed number, so I give none. **Assessment:** the log-probability scheduler is the one idea here no other top team used, a confidence signal in place of Franzen's fitted decay; with no ablation it is untested, and the +6.81 private-over-public move (my arithmetic) is within the noise every team measured. **Majkel1337 (14, 50.05)** published only an ARC-AGI-2 writeup, which says nine of its vLLM patches (an integer KV cache, faster router top-k kernels) were "ported from my ARC-AGI-3 patch set"; his [ARC-AGI-3 notebook](https://www.kaggle.com/code/majkel1337/arcagi3-submission) runs his own harness on a mixed NVFP4/FP8 model.

**Foundations, no final writeup.** **Md Boktiar Mahbub Murad (15, 48.66)** placed 3rd in Milestone 1 with a Gemma 4 31B reflection agent ([notebook](https://www.kaggle.com/code/mbmmurad/arc-agi-3-lb-0-86-3rd-place-candidate-milestone), 0.86 public then); nothing describes his final entry. **The ARChitects (18, 47.23)** published no final writeup, but Daniel Franzen's public [Milestone-2 solution](https://github.com/da-fr/arc-agi-3-solution) is the foundation of most of this table, ranks 4, 5, 9, 10, 11 and 20 included. It is Tufa's Duck loop on Qwen3.8-Flash-Next (Intel W4A16 AutoRound, Albucino's 3-step MTP drafter) at 10 streams, a 128K harness window and a 59,392-token drain, trimmed in large blocks so cached prefixes stay reusable: 93.43% prompt reuse in an earlier demo configuration, which he notes is not a measurement of the final submission. It exposes UNDO and animation frames, keeps model-written functions for the whole game, disables the structured world-model mechanism ("completely turning off the original text-based world model mechanism worked best in my tests"), and adds a priority scheduler P = (A + B) · C whose decay term C was calibrated on 725 level attempts (557 completed, 168 unfinished); A is a score-like term and B is a hand-set continuation value ("heuristic continuation values, not fitted completion probabilities"). His notebook scored 27.89 public at the Milestone-2 deadline, briefly 1st before Tufa overtook it, from about 150 rented GPU-hours and no training. It received an honourable mention as the paper [Efficient Long Context for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/efficient-long-context-for-arc-agi-3). **Assessment:** no single trick here is large; the contribution is a complete, measured, open baseline whose cache-friendly trim and scheduler every later team could reuse, which is why so much of the top 20 is a variation on it.

**Nothing public.** tascj (13, 50.35), 15세 인생 최대의 점수 끌어치기 (16, 48.63), yktori (17, 48.08) and ARCane (19, 46.77): no writeup, notebook or repository describing an ARC-AGI-3 method found.

## 6. Every other ARC-AGI-3 writeup, one sentence each

Sixteen more writeups, grouped by what they changed. Ranks are private; several titles quote a public rank instead.

**Faster engine under the public agent.** Lam Dang (31, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/more-tokens-from-public-nb-to-lb-161th-missed-4)) kept Franzen's agent unchanged and only sped up the engine (REAP to 320 experts, 24 concurrent games, a tuned draft), raising public from about 26 to 33.68. 大阪公立大学 & Maciej & Natalia (32, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/19th-public-lb-place-writeup)) served up to 48 games at about 1,480 tok/s on 360 NVFP4 experts with a 4-bit KV cache and a priority formula. Tong Hui Kang (38, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-41-cache-eviction-and-fp4-kv-cache)) used KV eviction and an FP4 cache with no draft model, about 1,300 tok/s over 64 slots. Cakpo Vital (46, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/46th-place-solution-fixing-the-plumbing-beat)) found two prefix-cache bugs (one stripping blank lines caused 48.9% cache misses) and fixing them beat six prompt rewrites. Pandora (2125, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/33-39-and-a-bag-of-scars-maxreq-tests-the-0-00-t)) gained 1.80 public by raising concurrent requests from 10 to 14 and saw REAP to 448 experts fail three times. Viswa262003 (1342, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-solution)) ran the Duck with an MTP drafter; its claims (93.07% on 9 games, a "3.8B" model) do not match the track. Narenthira Balaji (266, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/building-an-adaptive-agent-for-interactive-reasoni)) describes the standard stack (W4A16 model, drafter, FP8 KV, no-op and death-state guards, UNDO, 10 active streams) at 35.02 private.

**Guards, supervisors and governors on the harness.** Pls hire me (66, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/safe-guards-verified-solvers-arc-agi-3)) fixed a no-op guard that wrongly blocked UNDO and animated actions, added far-indicator detection and an exact GF(2) toggle solver, and saw two draws of one notebook land 4.00 private points apart (37.98 and 33.98). Adil Shamim (95, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/think-about-agi)) tested an action-prefix verifier that did not beat checking after every action. Raviksh Singh Dikola (726, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/avo-style-supervisor-and-memory-for-the-duck-harne)) added lineage memory and a stagnation supervisor that lowered public from 29.52 to 25.62. Shehab Anwer (1623, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/ARCAID-ARC-AGI-Instructive-Datafication)) found a symbolic screen view undetectable in paired trials (−4.9, p = 0.108) and a probe-first spend governor modestly helpful (+4.9). Tsitsino Dzotsenidze (2362, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/recovery-task-progress-and-execution-evidence-in)) found recovery interventions slightly hurt (3.32 off versus 2.61 on).

**Scheduling and selection.** arc-needs-to-be-agi (355, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-agent-d-slot-priority-engine-rerun-su)) grafted public harnesses with a slot-priority allocator and fail-closed pre-submit gates, then redrew one config for max-of-N selection (best public 35.53).

**Without a language model.** InSociEUP (2087, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/carrying-state-forward-on-arc-agi-3-with-and-with)) submitted Franzen's base but ran a separate LLM-free graph explorer in which wiping within-level memory cut levels cleared from 62 to 21. Дворкин Евгений Владимирович (1768, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/solution-writeup-172rd-place-nov-3-2026)) combined public notebooks (33.59 public) and then added CPU exploration heuristics that scored lower (25.39).

**Off-topic.** Adrien Thomas (3638, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/lattice-law)) describes no ARC method.

**Forum threads that read like writeups.** Fourteen forum threads describe a solution or a measurement. Fields' [public 1st place overview](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755795) is the early version of its writeup; [Where the Points Go](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/756672) (33.39) studies where an agent spends tokens; the [Milestone-2 winners compared](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744792) lists Franzen 27.89, lordhansolo 23.84 and sirikilohit 22.53. Five measure noise: a [Franzen fork](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/757011) with 8-point swings, [public versus private](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/765116) (17 of the public top 20 stayed top 20), [29 reruns of one notebook](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/765076) (22.29 to 33.38, nine zeros), [offline per-game SD of 24.0](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/750885) and [controlled harness tests](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743723) with bimodal per-game outcomes. The rest are engineering notes: a [90-minute server wait](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/753489) (26.16), a [parallel PLE row copy](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/754206) that starts play at 10 minutes, the [TAAF-anim writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/734369) behind Franzen's animation feature, a [perception-augmented Duck](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743060) (1.43), [STaR LoRA datasets](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/739047) and a negative [JEPA world model](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755210).

## 7. The relay: one harness lineage under almost everyone

![The ARC-AGI-3 harness lineage from Tufa's Duck through Franzen's Milestone-2 notebook to most top-20 teams](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-12.webp)

The techniques in the next section only make sense against the common base, because most of the top 20 did not write an agent from scratch. They took one that was already public and changed parts of it. That base was handed on twice: Tufa Labs open-sourced the Duck after winning Milestone 1 in June, Daniel Franzen built on it and published his Milestone-2 winner in September, and from October most serious teams started from Franzen's notebook. Tufa itself took a separate branch, and Fields Model never used the Duck at all.

![Timeline from June to December 2026: Tufa's Duck wins Milestone 1 at 1.21, Franzen's public base wins Milestone 2 at 27.89 and carries NVARC3, xz, Zatravkin, artificialagencylab and Turducken, while Tufa's seal and Fields Model reach 72.56 and 71.16 on their own branches](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-41.webp)

### Milestone 1 (June 30): the Duck

ARC Prize paid two open-source milestones of USD 37.5k each inside the ARC-AGI-3 track; a team had to publish its code by the deadline to be eligible ([track page](https://arcprize.org/competitions/2026/arc-agi-3)). The first closed on June 30 and went to Tufa Labs' **Duck** ([announcement](https://arcprize.org/blog/arc-prize-2026-milestone-1), [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/717133), [code](https://github.com/Tufalabs/duck-harness)).

**What it was.** Qwen 3.6 27B in FP8 on vLLM, on the one RTX PRO 6000, playing through a Python REPL. The game state arrives as Python variables (`current_frame` with `.ascii` and `.segmentation`, `previous_frame`, `history`, `transitions`, `valid_actions`), and `action(...)` is a function the model can call inside a loop, so one tool call can play a whole planned sequence. Perception was a 4x upscaled board image every turn, the raw ASCII grid, and a segmentation tool of 4-connected components with adjacency, added because the model otherwise printed whole grids. The REPL was reset between tool calls (30 s limit, 4,096 characters of output). Memory was a context capped at 64k tokens that the harness tried to keep near 32k by evicting the oldest user message and the turns after it, plus a text note the model could tag `World model:` that was copied forward until overwritten. UNDO was withheld because the model "undoes big batches of actions that wastes energy", and the writeup admits "we currently do not optimally use prefix caching."

**Why it worked here.** The score was tiny in absolute terms: **1.21** on the Kaggle board (an initial 1.30 was retracted by Kaggle), 1.6 on the public games over 25 games times 20 tries, and the same submission scored as low as 0.77 in another run. What won was the shape. The ARC Prize post sums up the team's lesson: "counterintuitively, hand-crafted tools actually hurt the model; letting it improvise worked better," and the writeup adds that "the main driver of improvement throughout our harness development came from better base models and introducing multi-modality." Code as the action interface lets a weak model test a hypothesis, loop until something changes and batch actions, none of which a one-action-per-reply policy can do.

**The runners-up show the alternative.** Both other prize winners were single-action JSON policies on Gemma 4 31B. Reki's [notebook](https://www.kaggle.com/code/ruichardliu/milestone1-2nd-solution) calls the model through offline vLLM 0.23.0 for one structured action per step, with `MAX_HISTORY = 12`, a reflection every 10 steps, a plan queue of at most 4 actions, an 8x board image, and two numpy click heuristics: a salient-click fallback that tries small, rare-coloured components first and a "dead signature" rule that suppresses any click class that has twice left the frame unchanged on this level. Md Boktiar Mahbub Murad's "forge" [notebook](https://www.kaggle.com/code/mbmmurad/arc-agi-3-lb-0-86-3rd-place-candidate-milestone) "reached 0.86 on the public leaderboard and put me in 3rd place at the time of submission" with chronological STEP-labelled frames, JSON actions with repair, and short reflection memory; the milestone post notes the author found "local public-game checks weren't a reliable leaderboard proxy." Neither design appears anywhere downstream. Both JSON policies scored below 1 point at the milestone, as did the Duck; but only the REPL policy kept rising, past 70, once the model and the serving improved.

**Assessment.** The Duck's lasting contribution is an interface, not a score: one Python tool, the game as variables, actions as a function. Every Duck descendant kept exactly that, and the 2nd-place team's own bake-off shows why it mattered at small budgets (Section 4). Its weaknesses were all about tokens: a 32k working context, no prefix-cache discipline and a 27B dense model. Those weaknesses are precisely what Milestone 2 fixed.

### Milestone 2 (September 30): Franzen's long-context agent

Tufa chose not to open-source for Milestone 2 (Isaiah Pressman in the [winner interview](https://youtu.be/dXFE6g606UM): they worried about dropping "down to 30th place" so close to the end), so the second milestone was decided among public notebooks. Daniel Franzen of The ARChitects took first with **27.89** public; his paper-track entry states it "won first prize at Milestone 2", citing ARC Prize's [winners announcement](https://x.com/arcprize/status/2105737436450201734). His code is [da-fr/arc-agi-3-solution](https://github.com/da-fr/arc-agi-3-solution) (Apache-2.0), with a [write-up](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md) and the [competition notebook](https://www.kaggle.com/code/dfranzen/arc-agi-3-milestone-2-solution) that holds the exact configuration.

Tong Hui Kang's forum thread [comparing the three Milestone-2 winners](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744792) is the best single view of what separated them. All three run the Duck on Tufa's framework and serve Qwen3.8-Flash-Next:

| | Franzen (1st) | lordhansolo (2nd) | sirikilohit (3rd) |
| --- | --- | --- | --- |
| Public score | 27.89 | 23.84 | 22.53 |
| Server | SGLang Pennyroyal v2.5.3 | vLLM 0.29.1rc1 nightly | SGLang Pennyroyal v2.5.0 |
| Context, server / harness | 139,264 / 131,072 | 147,072 / 127,488 | 69,632 / 69,632 |
| Games streaming at once | 10 (all 110 live) | 14 | 16 (28 live) |
| Peak decode, tok/s | 946 | 1,135 | 1,159 |
| Context management | trim at 118k down to about 59k in one go | trim at about 126k to 81,536 | trim by server-tokenizer length |
| Temperature | 0.7 | 0.6 | 0.6 |

The ranking is the inverse of raw decode speed: Franzen generated the fewest tokens per second and won by 4 points; sirikilohit was the fastest and, with half the context, came third. Two commenters drew the same lesson, that the context-versus-concurrency trade was the real decision. One of them, rellik13, reports that spending freed FP8-KV memory on history (trims moving from 37k to 27k up to 57k to 45k) "alone took the score from 14.5 to 22.5."

**What Franzen changed, by his own list.** The model path went Qwen3.6-27B, then Qwen3.8-27B, then Flash-Next ("each switch brought a substantial improvement", no numbers given), quantised to Intel's W4A16 AutoRound with the per-layer embedding table in BF16 on host RAM, FP8 KV cache and a 3-step MTP draft. The harness kept the Duck loop and the model's own reasoning in history ("removing it leads to a large regression in score"; that was already true of the Duck). On top he added a 128 Ki context with a 12 Ki reply reserve, block trimming, a 10-slot admission gate, a patch that keeps the Flash-Next recurrent-state (Mamba) checkpoint at the end of each prefill alive, model-written functions retained for the whole game, a priority scheduler, 10x board images instead of 4x, difference images, the fatal frame before an automatic reset, animation frames and a timeline as REPL variables (building on Jakob Brüggen's [animation notebook](https://www.kaggle.com/code/jakobbrggen/taaf-anim-arc-agi-3-solver)), UNDO exposed, and no-op guards that ignore a 4-cell border so a ticking budget bar does not count as "something changed." And one removal: "completely turning off the original text-based world model mechanism worked best in my tests." That text mechanism was the Duck's `World model:` note; with a longer rolling context "the conversation itself already retained much of the useful evidence."

#### Code 1: trim in one large block, not one message at a time

The trim is the core of the design. From [`tool_agent.py`](https://github.com/da-fr/arc-agi-3-solution/blob/10882e332d883af3e61616df8c8a17d03a328a75/ARC3-Inference/inference/agent/tool_agent.py#L6468-L6546), lightly abridged (Apache-2.0, Daniel Franzen):

```python
budget_tokens = max(1, self._context_budget_tokens - max(0, extra_safety_tokens))
# capped at half the budget: a mis-set knob should cost history depth,
# not erase history
drain_tokens = min(_context_drain_tokens(), budget_tokens // 2)
target_tokens = max(1, budget_tokens - drain_tokens) if drain_tokens else budget_tokens
...
while history:
    used = self._estimate_request_input_tokens([system_message, *history], tools=tools)
    over_budget = used > budget_tokens
    if not over_budget and not draining:
        break
    ...
    if not floor_mode and used <= (target_tokens if draining else budget_tokens):
        break
    draining = True
    if not self._drop_oldest_history_block(history, preserve_recent=preserve_recent):
        break
history = self._drop_until_first_user_message(history)
# A dropped message invalidates the server's prefix for this
# conversation, so the next request has to be prefilled from the
# divergence point regardless. That makes it the one moment when
# yielding the slot to another game costs nothing.
if len(history) != len(messages) - 1:
    self._note_history_evicted()
```

The first block computes two thresholds. `budget_tokens` is the most input a request may carry: the 131,072-token window minus the 12,288-token reply reserve minus a 512-token safety margin, which is 118,272 (my arithmetic, from the constants in the same file and the notebook). `drain_tokens` is 59,392 (58 Ki) in the submission, so `target_tokens` is 118,272 minus 59,392, or 58,880 tokens, the "roughly 57 Ki of retained context" of the write-up and the "118K to 59K" other teams quote. The `min(..., budget // 2)` cap is a guard against a misconfigured drain wiping the history.

The loop does nothing while the conversation fits. Once a request would exceed the budget, `draining` flips to true and the loop keeps dropping the oldest history block until usage is at or below the target, not merely below the budget. The docstring explains why: "prefix caching keys on the token sequence from position zero, so removing anything from the FRONT shifts every surviving token and invalidates the whole cached prefix." Dropping one message at a time would make every turn after the first overflow a full re-prefill of about 118k tokens; dropping 59k at once buys many turns of cache hits before the next one. The last block marks the eviction, which is what the scheduler below listens for. The measured effect in an earlier demo run (120 Ki window, 52 Ki drain, so not the final configuration): **93.43%** of prompt tokens served from the prefix cache, 15.25% of wall time in prefill, and 1 cache miss in 3,248 long prompts.

#### Code 2: the priority of a waiting game

Every one of the 110 games is started at once (`concurrency = 120`, per-game cap 532 minutes, in notebook cell 16), but only 10 may generate. Which game gets a freed slot is decided by [`priority_scheduler.py`](https://github.com/da-fr/arc-agi-3-solution/blob/10882e332d883af3e61616df8c8a17d03a328a75/ARC3-Inference/inference/agent/priority_scheduler.py#L80-L134), abridged:

```python
level = max(1, state.level)
total_levels = parse_total_levels(getattr(state, "total_levels", None)) or 10
actions, tokens = max(0, state.actions), max(0.0, state.tokens)
efficiency = (human_actions / (human_actions + actions)) ** 2
current_value = level * efficiency
if normalize_score:
    # Normalize immediate reward A to a ten-level reference (sum 1..10).
    current_value *= 55.0 / (total_levels * (total_levels + 1) / 2)
...
if tail_lookup == "remaining":
    index = min(total_levels, level) - 1
    tail = TAIL_LOOKUP_REMAINING[total_levels][index]   # 8, 7, 5 or 0
if tail_fraction is not None:
    tail *= min(1.0, max(0.0, tail_fraction))           # fades in the last 20%
chance = (
    action_weight * 0.5 ** ((actions / action_scale) ** 2)
    + (1.0 - action_weight) * 0.5 ** ((tokens / (token_scale * pace)) ** 2)
)
value = (current_value + tail) * chance / pace * 100
return max(1, int(value))
```

with defaults `human_actions = 25`, `action_scale = 115`, `token_scale = 62000`, `action_weight = 0.25`, and pace switched off in the submission. Read it as P = (A + B) x C. **A** (`current_value`) imitates the RHAE credit for clearing the current level: the level number as weight, a squared efficiency term that assumes a 25-action human baseline, normalised so a game with N levels is compared on a 10-level scale. **B** (`tail`) is a hand-set continuation value, 8 while three or more levels remain after this one, then 7, 5, 0; the write-up is explicit that these are "heuristic continuation values, not fitted completion probabilities", and they fade linearly to zero over the last 20% of runtime so the scheduler stops paying for levels there is no time to reach. **C** (`chance`) discounts a level that has eaten actions or tokens without being cleared, a Gaussian-shaped falloff calibrated on 725 earlier level attempts (557 cleared, 168 not), weighted 0.25 on actions and 0.75 on tokens.

A worked case (my arithmetic). A fresh level 3 in a 10-level game has A = 3, B = 8, C = 1, so P = 11. After 115 actions and 62,000 generated tokens without clearing it, C halves to 0.5, A collapses to about 0.10, and P = (0.10 + 8) x 0.5, about 4.05: the game has lost roughly 63% of its claim on the GPU, almost all through C. B keeps every unfinished game in contention, A rewards being deep in a game (a fresh level 9 of 10 scores 9 + 5 = 14), and C is what actually reorders the queue: a stalled level 9 drops to about 2.6 and loses its slot to a fresh level 1 at 9. Compute flows from stuck levels to unstuck ones, which is what a metric that pays only for cleared levels wants.

#### Code 3: hand over the slot only when the cache is already lost

The third piece ties the two together. In [`_PriorityGate`](https://github.com/da-fr/arc-agi-3-solution/blob/10882e332d883af3e61616df8c8a17d03a328a75/ARC3-Inference/inference/agent/tool_agent.py#L1976-L2120), abridged:

```python
class _PriorityGate:
    """...
    A game keeps its slot while its prefix is intact, because interrupting it
    there throws away a cache entry about to be reused. When the trimmer drops
    a message the prefix is invalid anyway and the next request must be
    prefilled from the divergence point - the one moment when yielding is free -
    so that is where the handover happens.
    """
    def handover(self, priority, snapshot=None) -> None:
        with self._cond:
            self._free += 1
            self._enqueue_and_wait(priority, snapshot)

    def _pump(self) -> None:
        if _priority_refresh_enabled() and self._free > 0:
            now = time.monotonic()
            self._waiting = [
                (-self._snapshot_priority(self._snapshots[token], now), token)
                if token in self._snapshots else (priority, token)
                for priority, token in self._waiting
            ]
            heapq.heapify(self._waiting)
        while self._free > 0 and self._waiting:
            _, token = heapq.heappop(self._waiting)
            ...
```

`handover` frees the caller's slot and puts it back in the queue in one critical section, so it may win its own slot straight back if nothing better waits. `_pump` re-scores every waiting game from its latest snapshot (priorities are negated because Python's heap pops the smallest) and admits the best until the slots are full. The design choice is in the docstring: a game is never pre-empted mid-prefix, it yields only at the moment the trim has already invalidated its cache, which a code comment elsewhere puts 30 to 50 turns into a game. Scheduling costs no extra prefill.

#### The paper: "Efficient Long Context for ARC-AGI-3"

Franzen's [paper-track entry](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/efficient-long-context-for-arc-agi-3), an honourable mention, adds what the GitHub write-up lacked: a controlled ablation. Setup: the official 25 demo games, each played 4 times (100 game instances per configuration), 484 minutes per configuration (the contest's 532 minutes for 110 games scaled to keep the per-game budget), hardware and all other settings fixed.

| Configuration | Change from the milestone baseline | Demo score | Delta |
| --- | --- | ---: | ---: |
| Milestone baseline | none | 46.49 | |
| Shorter context | 64 Ki window, drain reduced to 26 Ki | 27.75 | -18.74 |
| No animation access | no intermediate frames, timeline or hints | 45.13 | -1.36 |
| No UNDO exposure | UNDO hidden from the agent | 45.82 | -0.67 |
| FIFO scheduler | queue by arrival at the same handover points | 46.21 | -0.28 |

**Interpretation.** One component carries the result. Halving the context cost 18.74 points, 40% of the baseline (my arithmetic), while the long-context configuration kept 95% of the short one's decode throughput (667.9 against 702.9 tokens/s). That is the whole thesis of the paper: the expensive thing about a long history is re-prefill, and with block trimming, admission control and the Mamba checkpoint patch you get the history for 5% of throughput. The other three deltas are each under 1.5 points, and the paper gives one score per configuration with no spread. For scale, [The Idea Gap](https://github.com/maestrosatyam/arc-prize-2026/blob/v1.0/papers/the-idea-gap.pdf) measured a median per-game standard deviation of 16 points over four passes of this same notebook, and identical copies of it on the leaderboard landed at a mean of 25.8 with SD 3.9 ([ahoirg's tally](https://github.com/ahoirg/Kaggle-ARC-AGI-3-2026-public)), so animation, UNDO and the priority order are not distinguishable from zero on this evidence. Franzen says as much, and adds the one thing the table cannot show: "Animation access, UNDO and priority scheduling appeared more beneficial on the hidden competition set than in the demo ablations," but submissions changed several components at once and submission limits ruled out a clean hidden-set ablation. Note also what the FIFO row keeps: the shared runtime pool and the handover points. The 0.28 prices only the ordering, not the move from fixed per-game budgets to a shared pool, which was never ablated.

**What he tried and dropped (no numbers published).** Model-written summaries replacing old history ("did not improve performance over rolling context", possibly because generating them costs inference time); several redesigns of the structured world-model notes (best was off); composite animation images ("hurt some games"); stronger step-verification hints, repeated-state guards and a death ledger; pace adjustment and an empirically fitted continuation table. Development took about 150 rented RTX PRO 6000 GPU-hours plus Kaggle quota, no fine-tuning, and code "mostly written with Claude and ChatGPT."

### Who built on what

| Final rank | Team | Base | Evidence |
| --- | --- | --- | --- |
| 1 | Tufa Labs (seal) | Duck, own branch; no Franzen code | seal is "a variant of the duck harness we shared for milestone 1" ([writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks)); no reference to Franzen in [the code](https://github.com/Tufalabs/arc-prize-2026) |
| 2 | Fields Model | Not the Duck: Codex on Jeremy Berman's [arc-code](https://github.com/jerber/arc-code) | Fields' own bake-off at 6 h: Duck 5.46, Tycho 10.24, NOOA 17.73 ([report](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/paper.pdf)) |
| 3 | NVARC3 | Franzen's harness from October | "we moved to Daniel Franzen's harness, with a 128K context ... we kept Franzen's scheduler"; Oct 5, 37.51 public ([writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-nvidia-team-solution)) |
| 4 | xz | Franzen M2 at commit `10882e3`, unmodified as source | [repo README](https://github.com/xz259/arc-prize-2026-solutions) |
| 5 | Zatravkin & co | Franzen's agent and the Duck | "Built on Daniel Franzen's published milestone-2 agent and Tufa Labs' Duck harness" ([writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t)); notebooks named `franzen-bulletk400*` |
| 6 | the last dance | Own Pydantic AI port of the Duck | "started as a port of Tufa Labs' Duck harness" ([writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-7-short-overview)); no Franzen code stated |
| 7, 8 | Van-Phuc Huynh & Tran M Tien; mtg | not stated | no writeup or code |
| 9 | All your GPU are belong to us | Franzen's stack, patched further | [notebook](https://www.kaggle.com/code/dipamc77/arc-agi-3-hsplay4-s55-mg5c-25g2p-10m) mounts his serving build, framework copy, model and drafter; "M2 priority scheduler", drain 59,392 |
| 10 | artificialagencylab.com | Duck port plus Franzen's features | "features of dfranzen's public notebook" took them from 20.17 to 28.12 hidden ([repo](https://github.com/ricsinaruto/arc-agi-aal)) |
| 11 | Team Turducken | Franzen's notebook of 1 October | "Tufa Labs' harness is the chicken, Daniel Franzen's notebook is the duck around it" ([writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken)) |
| 20 | 復活の混テキスト | Franzen's notebook | "Our byte-identical run scored 26.11" before their changes ([writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/15th-public-tokens-are-progress-serving-enginee)) |

Of the nine top-11 teams whose base is documented, six stand on Franzen's notebook (NVARC3, xz, Zatravkin, rank 9, artificialagencylab, Turducken), the last dance on its own Duck port, and the top two on neither. "Almost everyone" is accurate for ranks 3 to 20, not for the podium. And the baseline itself is noisy: reruns of the stock notebook scored 26.11 (byte-identical), 28.17 and a mean of 25.8 depending on who submitted them, so every team's claimed gain over Franzen has a few points of noise built in.

**Assessment.** Franzen's notebook is the most consequential single contribution of the track, and the ablation says why: not a clever trick but a systems decision, keeping twice the history at 95% of the throughput by refusing to break the prefix cache more than necessary. The scheduler is elegant, and its handover-at-eviction rule is the idea worth stealing for any multi-session agent server, but its scoring formula measured within noise on the demo set. Its main limitation is the other side of the same choice: the memory is the raw conversation, so whatever the agent learned is lost in each 59k-token trim. The teams that beat it most clearly attacked exactly that: NVARC3 added level notes and a trim summary and then kept only 24K after a trim, Turducken kept notes outside the conversation (+8.8), and Tufa, on its own branch, replaced the Duck's text note with an executable `world_model.py` that the harness checks every move against. The one component Franzen switched off as useless, a world model, was in a different form the winner's central idea.

## 8. Techniques across the field

### Executable world models: when an emulator pays

![What a world model was worth: Tufa's ablations against its optional emulator, and OPINE-World without its exploration layer](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-13.webp)

Four teams tried giving the model a model of the game, and their results only look contradictory. **What:** Tufa's optional `world_model.py`, replayed against history, checked on every real move and searched best-first, beat none by 2.7 ± 2.1 and mandatory by 3.5 ± 2.0 in its 108-run sweep, with the edge on hard games (+9.5 in seal sweep 1, nothing on the public 25). Fields' `check` replays history through the agent's own simulator on request; it measured +4.5 at 300k tokens per game in the second-generation harness and is absent from the 75.56 final. The last dance tried three designs (evolved models, a maintained state program, game-as-code plus a planner) that fit the transitions and cleared no more levels. Franzen switched off the Duck's text world model because the run without it "worked best". The 3rd-place paper, [OPINE-World](https://arxiv.org/abs/2607.01531), explains the pattern: it keeps a natural-language and a Python model of each game and revises them on counterexamples, and removing the layer that steers exploration toward unexplained transitions cost 20.24 points (126 instead of 176 of 183 levels with GPT-5.5). **Why:** a world model is a verifier; it pays only when something uses it, to stop a bad batch (Tufa's per-move check), to plan inside it (Tufa's search) or to aim exploration (OPINE's entropy). A model that merely fits history adds tokens, which is what the last dance and Franzen measured. **Assessment:** a real but small lever, a few points concentrated on deep games, worth having only behind machinery that acts on it (Section 4, Tufa and Fields).

Two details made Tufa's version work: the wildcard −1 lets a *partial* emulator stay exactly testable, and `Unknown` lets it say "I have not seen this" instead of guessing. The general idea is [model-based RL](/blog/machine-learning/reinforcement-learning/model-based-rl-learning-world-models) with the model written as code by the agent; the closest RL relative is [Dyna-style planning with a learned model](/blog/machine-learning/reinforcement-learning/dyna-q-and-planning-with-a-model), and [MuZero](/blog/machine-learning/reinforcement-learning/muzero-mastering-games-without-rules) is the version where the model is learned in latent space instead. The honourable mention [How Many Exposures Does a World Model Need?](https://storage.googleapis.com/kaggle-forum-message-attachments/3539657/54284/WARC_paper_track_2026.pdf) tried that neural route, a 35M-parameter transformer predicting the next frame and updated after every transition, and scored on mechanics rather than on the leaderboard.

### Exploration: scripted probes, BFS over states, curiosity

![Illustrative click game: one candidate click per same-colour region instead of 4,096 cells, with BFS toward a win or an Unknown boundary](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-14.webp)

Exploration costs actions, and actions cost score, so every strong team turned exploration into something cheaper. **Abstraction of the action space** came first: a click game has 4,096 cells, but Tufa's search tries one click per 4-connected same-colour region, Fields' click report tells the agent which region it hit, and the RL papers converged on the same trick (one paper's region-click abstraction raised a random agent from 0.07 to 0.43). **Directed probing** came second: Tufa's search targets the nearest `Unknown` move; Turducken asks the model to state what "solved" looks like before acting; artificialagencylab told the model early actions are cheap. **Count-based curiosity**, the classic RL answer ([intrinsic motivation](/blog/machine-learning/reinforcement-learning/intrinsic-motivation-curiosity-driven-rl)), shows up only in the paper track: PPO with a novelty bonus ([Wits Project PPO Submission](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/wits-project-ppo-submission)) made level 1 of ls20 reliable and never completed level 2.

Graph explorers without a language model (hash each frame, BFS over the transition graph, replay paths) were the most common paper-track design and scored well under 1 point: a training-free [frame-graph explorer](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/frame-graph-exploration-a-training-free-baseline) 0.26 public, a [scripted mechanic-discovery explorer](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/probe-before-you-prompt-scripted-mechanic-discove) 0.4042. The reason is the one [the exploration-exploitation post](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension) makes in general: undirected coverage scales with the state space, far beyond a human-sized action budget. Search became decisive only inside a model the agent had written, where exploring is free. **Assessment:** abstraction of the action space is cheap, general and the most transferable piece; undirected coverage is a baseline, not a method.

### LLM planner versus search versus online RL

![ARC-AGI-3 scores on a log scale: online DQN and PPO near 0.1, graph explorers near 0.2, LLM agents at 27.89 and 72.56](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-15.webp)

The track ran a clean three-way experiment. About twenty paper-track entries trained online [DQN](/blog/machine-learning/reinforcement-learning/deep-q-networks-dqn) or [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) agents inside each game. Their reported scores: DQN 0.05 and PPO 0.10 public ([Implementing and Evaluating DQN and PPO](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/ARC3-DQN-PPO)), DQN with object-centred clicks 0.17 ([Double DQN and h-DQN](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793001273453)), and in [Learning Within One Game](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/learning-within-one-game-dqn-and-ppo-on-arc-agi-3) online DQN and PPO under a 1,000-action budget matched random play (0.17). An R-max planner on an exact learned transition graph ([Plan, Don't Learn](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792918041748)) scored 0.17 against 0.05 for its DQN. In one matched pilot, random play beat both on held-out games ([0.7255 versus 0.3175 for DQN and 0 for PPO](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/online-reinforcement-learning-for-arc-agi-3-a-mat), local). And [Where ARC-AGI-3 Agents Stall](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/where-arc-agi-3-agents-stall-from-dqn-to-a-pretra) gave up on DQN and PPO and submitted Franzen's agent at 29.15.

The gap is two orders of magnitude, and it is not about tuning. A within-game learner sees a few hundred transitions per level and a single sparse reward at the end, the [credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) at its worst, while a pretrained language model brings priors about walls, keys, gravity, switches and goals that turn "a block moved when I pressed ACTION1" into a hypothesis after one transition. RL on the language model itself failed for a different reason, documented four ways. Tufa's continuation diagnostic: replaying the first response of won and lost attempts gave 49.8% and 46.9% wins, so "different actions from the same state lead to nearly the same chance of winning" and the reward has nothing to credit (RL worked on the weak 27B, +12.7 held-out, and vanished on Flash-Next). Fields: "single levels taught the agent to think less and act more" (full games −11 to −20 after overfit10; only v7 at step 5 rose above noise, and the shipped v8 sat inside it). NVARC3: "no checkpoint that beat our final QAD model once quantized". artificialagencylab: 4.7x fewer tokens on a trained level, nothing on unseen games. [GRPO](/blog/machine-learning/reinforcement-learning/grpo-group-relative-policy-optimization) works when the reward separates good reasoning from bad; Fields' whole-game run v4b "assigned one reward to about 790k tokens, and neither reward nor entropy moved in 16 steps." **Assessment:** within a 9-hour, unseen-game budget, the LLM prior is the asset and nobody's post-training moved it; the spend went to throughput instead.

### Memory carried between levels

![Memory ablations from four sources, each in its own units](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-16.webp)

Memory was the most reliable lever after throughput, and every source agrees in direction. InSociEUP's LLM-free explorer cleared 62 levels with its within-level memory and 21 without. Franzen's 128K context beat 64K by 18.74 points. Turducken's notes memory, kept by the harness outside the conversation, was their biggest Kaggle gain (+8.8), and NVARC3 called level notes "the only prompt change that gave a clear gain." The forms differ: files the model writes (Tufa, Fields), notes the harness re-injects after every trim (Turducken, NVARC3, xz, 復活), or a long context (All your GPU at 245,760 tokens).

Two cautions came with it. Summaries can carry errors forward: Fields' compaction at every cleared level scored 32.08 against 36.20, and the last dance found about a third of model-written summaries returned nothing usable. And what should carry between levels is mechanics, not trajectories: "A world model is a claim about the game and has to outlive the level that taught it, which is why files survive. A turn list is a claim about one level's board, which is why `history` does not" (Tufa). Tufa resets the kernel and history at each level, keeps files and the emulator, and its new-level prompt says to retest old assumptions. The paper-track 1st prize, [PRO-LONG](https://arxiv.org/abs/2607.20064), pushes the same idea to its limit: append every action and board to one log, let the agent grep and run Python over it, and the same coding agents gained 18.0 points on average. **Assessment:** the most reliable harness lever in the track and the most transferable; the risk is summaries that launder wrong rules, which is why the best designs keep raw records and code, not prose.

### Action efficiency against the token budget

![Effects of telling the model about costs: action-saving prompts hurt, thinking-saving prompts helped](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-17.webp)

RHAE pays for actions, the clock pays for tokens, and the teams that won treated tokens as the scarcer of the two. The evidence from prompts is consistent once you read it this way. Asking for fewer actions hurts (the last dance: 22% fewer actions, fewer levels), pricing actions quadratically in the prompt cut actions 42% and left the agent at 1.63 ([Actions Are the Price](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1787229405587)), and Fields' add-ons that cut actions per level scored 66.1 to 67.7 against 68.2 because action efficiency was already 0.94 to 0.97. Telling the model that thinking is scarce helped (artificialagencylab's step 3, +9.82, bundled with helpers and faster decoding), and removing Tufa's stated costs cost 1.9 ± 1.6, borderline after nine comparisons.

![Reported throughput against private score for seven top-20 teams; definitions differ by team](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-18.webp)

Tokens per hour is the other half, and the scatter above shows it is necessary but not sufficient. Throughput separates the field broadly, yet NVARC3 and Turducken served as fast as Fields and scored 12 to 19 points lower; the token has to be good (close to the full model's distribution, from a well-repaired model) and spent in a harness that turns it into levels. 復活の混テキスト's rule writes the product out: expected levels equal tokens delivered per game times levels per token. Every team improved the first factor; the top two improved the second. **Assessment:** speed is the cheapest score for anyone below the top two, provided it passes a fidelity gate: NVARC3 kept output exact or moved it toward the full model, Zatravkin gated every change on KL and a behavioural replay. The [big models in small GPUs](/blog/machine-learning/learn-from-kaggle/kaggle-llm-fitting-big-models-in-small-gpus) and [test-time compute](/blog/machine-learning/learn-from-kaggle/kaggle-llm-test-time-compute-playbook) posts cover both factors in general.

### Technique matrix

![Technique matrix: nine teams by sixteen techniques, filled, empty or unknown, with counts](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-19.webp)

Nine teams are documented well enough to fill a row: the six top-6 writeups, artificialagencylab (rank 10, from its repository and report), Turducken and 復活の混テキスト. Rank 9's notebooks arrived after the figure and are covered in its own section. The figure marks each cell used in the final entry, not used or reported negative, or not stated, and counts each row from its cells.

Read down the last column. Two rows are unanimous (the base model and a 4-bit or lower KV cache) and two more are filled 8 of 9 times (drafters tuned on game traffic, notes that survive trims): those are table stakes. The rows that separate the top two from the rest are rarer: a harness-checked emulator with search (Tufa alone), distillation repair of a deeply compressed model (the top three only, though Fields measured its own repair within noise on ARC-AGI-3), and a workspace agent with all 110 games live (Fields alone). RL in the final weights appears once, as a late swap that measured within noise.

## 9. What did not work

Each entry gives what was tried, why it failed, and my verdict; the team sections hold the numbers' context.

- **RL on the language model.** Tufa (PPO, half-lr PPO, DPPO on Flash-Next all within noise of 45.5; the RL-trained 27B scored 4.05% on Kaggle against about 10.5% untrained), Fields (only v7 at step 5 above noise; shipped v8 at +1.5 ± 2.7), NVARC3 (nothing beat the quantised QAD model), artificialagencylab (4.7x fewer tokens on a trained level, 0.95 to 1.04x on unseen games). *Why:* single actions barely change the win rate from a given state, and short episodes teach "act more" while RHAE punishes actions quadratically. *Verdict:* the clearest consensus negative of the year.
- **RL as the agent.** Online DQN and PPO in the paper track scored 0.05 to 0.17 and lost to random play in one matched pilot. *Why:* a few hundred transitions and one sparse reward per level. *Verdict:* no prior, no chance at this budget.
- **World models nobody uses.** Mandatory emulators (Tufa −3.5 ± 2.0: hours lost forcing a passing model), maintained world models (the last dance, no extra levels), the Duck's text world model (Franzen, switched off). *Why:* a model that fits history but never stops, plans or aims anything only spends tokens. *Verdict:* make it optional and wire it to a check and a search.
- **Speed that moves the output away from the full model.** Intel W4A16 (NVARC3, 68.6 against 72.0 locally), reusing finished games' KV (NVARC3, −7 local), int8 recurrent state (Zatravkin: passed KL at 1.01x, ended replies inside reasoning about 3x as often), lower precision at artificialagencylab (down to 27.96 against 45.41), and Turducken's "after 56.02, every faster build scored lower". *Why:* errors in recurrent state accumulate over long generations that short probes miss. *Verdict:* gate every speed-up on fidelity and a behavioural replay; NVARC3's 10 active experts show a change that moves *toward* the teacher can gain.
- **Restarts and resets.** xz's hard RESET at 200K tokens (−4.7 estimated, one pair); Fields' compaction at every clear (36.20 to 32.08); dropping reasoning history (復活, −49 on 58 games). *Why:* the agent loses the half-formed hypothesis it was testing. *Verdict:* trim, but keep notes, code and the newest turns verbatim.
- **Supervisors and reviewers.** Fields' read-only reviewer (81.23 against 82.85 without; 26% of findings wrong), a stagnation supervisor (Raviksh Singh Dikola, 29.52 to 25.62), recovery interventions (Tsitsino Dzotsenidze), self-improvement edits that gamed their own scorer (artificialagencylab, about 80 edits, none beyond noise). *Why:* a second opinion with no new evidence is as often wrong as right. *Verdict:* net zero at best.
- **Advice in the prompt and public-game tuning.** Method advice and dashboards (the last dance), offline-positive ideas (Turducken: Kaggle agreed with 3 of 12), four fixes worth 14 points on 10 tuning games and nothing on 15 others (artificialagencylab). *Why:* 25 public games are too few and too easy to tune on. *Verdict:* one sentence of truth ("every level can be won") beat any amount of strategy.
- **Scheduling refinements.** FIFO, round robin and token caps (NVARC3, no gain at 96 seats); Franzen's FIFO row (−0.28); a simulator-derived scheduler (復活, 26.00 against a predicted 32.6). *Why:* once the GPU is the constraint, queue order barely matters. *Verdict:* admit as many games as memory allows, then stop tuning the queue.

## 10. Why the 100% prize stayed unclaimed

![Scores in different settings: the Kaggle winner, the last dance with and without written rules, OPINE-World, and GPT-6.2 Astra](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-20.webp)

The USD 700k grand prize needed 100% on the competition leaderboard: every level of every one of the 55 private games cleared, with each game's level-weighted efficiency at least the human baseline (a level played faster than the humans can offset a slower one, up to the 115 cap), by an open agent on one GPU in nine hours. It was not winner-take-all: the Kaggle rules split it among the first five teams to reach 100% (USD 350k, 175k, 70k, 70k and 35k), and if unclaimed it "will continue during the next annual competition" ([track page](https://arcprize.org/competitions/2026/arc-agi-3)). ARC Prize's [results post](https://arcprize.org/blog/arc-prize-2026-results-analysis) gives no diagnosis beyond saying that the grand prize "remains unclaimed." What follows is my reading of the year's evidence: three gaps stood in the way, and the teams' and papers' own measurements locate each.

**Discovering the rules.** The last dance's oracle test is the cleanest diagnosis: with written rules and per-level hints their agent scored 85.7 on public games, without them 64.4. The honourable mention [The Idea Gap](https://github.com/maestrosatyam/arc-prize-2026/blob/v1.0/papers/the-idea-gap.pdf) found the same from replayed failures of Franzen's Milestone-2 agent: the mechanics were right and the idea missing in 22 of 35 failures; from 157 clean level starts the agent cleared 90 unchanged, 116 when told the level's key idea (its full-game score rising from 48.96 to 66.06), and 76 with ideas it wrote itself. The bottleneck is the idea, not the execution.

**Model strength per token.** Frontier models with large budgets do far better in the same kind of games. At launch in March the best frontier model scored 0.51% ("Humans score 100%. Frontier AI scores 0.51%", [launch post](https://arcprize.org/blog/arc-agi-3-launch)). By December, on ARC Prize's [leaderboard](https://arcprize.org/leaderboard), Claude Fable 5.2 has the best standard score at 81.2 (97.7 with a provider adapter), and [GPT-6.2 Astra](https://arcprize.org/results/openai-gpt-6-2-astra) scores 70.3 standard at Max effort and 100.0 with the adapter at XHigh effort; the results post's own framing is "The base model scored 56% on ARC-AGI-3, but, with a provider adapter that let it carry reasoning state between moves, it scored 100%." These are on the 55-game semi-private set under ARC Prize's harness and API budgets, not on the Kaggle hidden set. Harness research moved closed models just as far: [OPINE-World](https://arxiv.org/abs/2607.01531), the 3rd paper award, raised Claude Opus 4.8 from 1.5 to 78.4 and GPT-5.5 from 0.5 to 84.3 on the 25 public games, the latter clearing 176 of 183 public levels. On Kaggle the model is a pruned, 3 to 4-bit open model sharing one GPU across 110 games for nine hours.

**Variance.** Even a perfect agent would face noise: identical code moved 5.94 public points for Fields and up to 8 for NVARC3, and level completion is binary, so one game missed at level 5 costs more than a dozen inefficiencies elsewhere. ARC Prize's commentary called 2026 the "Year of Symbolic Modeling": "More and more, AI learning activity is happening outside of the weights of the neural network." The winning agent is exactly that: an open model writing and testing its own emulator. Closing the remaining gap looks like a better model plus more of that, not a different paradigm.

## 11. Lessons that transfer

1. **Give the agent a verifier it can write.** An emulator that must replay history exactly, checked on every real move, turns hypotheses into tested facts and lets search run without spending actions (Tufa).
2. **Make the emulator earn its place.** Optional beat mandatory and beat absent; a model that only fits history adds tokens (Tufa, the last dance, Franzen, OPINE-World).
3. **Memory goes outside the context.** Notes, files and level documents that survive every trim were the most reliable harness gain (Turducken +8.8, NVARC3, Fields).
4. **Carry mechanics between levels, not trajectories.** Keep the rules and the code; reset the history and retest old assumptions (Tufa).
5. **Price thinking, not actions.** Clearing a level at twice the human's actions beats not clearing it; tell the model so (artificialagencylab, Tufa, the last dance).
6. **Only speed that passes a quality gate counts.** Exact speed-ups only add tokens; approximate ones must pass a drift and behaviour gate against the full model, and those that moved away from it lost score (NVARC3, Zatravkin, artificialagencylab, Turducken).
7. **Abstract the action space before you explore it.** One click per region, one probe per unknown effect (Tufa, Fields, the RL papers).
8. **Measure with repeated paired runs and expect selection noise.** Public scores ranked Fields' late submissions with a Spearman correlation of 0.19; offline estimates ran about 10 to 20 points above the leaderboard (xz, NVARC3); xz's best private run (62.25) was not the one selected.

**If you enter a competition like this:** start from the strongest open model and the best public harness, measure tokens per hour and levels per token separately, give the agent notes and an optional testable emulator, abstract the action space, and keep a rerun budget before believing any delta.

## References

Ranks and scores are from the verified Kaggle private leaderboard (public ranks in brackets in Section 3); everything else is from the sources below.

**Competition**

- [Overview](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3)
- [Data page](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/data)
- [Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)
- [Track page (ARC Prize)](https://arcprize.org/competitions/2026/arc-agi-3)
- [Game schema](https://docs.arcprize.org/game-schema)
- [Actions](https://docs.arcprize.org/actions)
- [RHAE methodology](https://docs.arcprize.org/methodology)
- [Competition mode](https://docs.arcprize.org/toolkit/competition_mode)
- [Starter kit](https://docs.arcprize.org/arc-prize-2026)
- [Changelog](https://docs.arcprize.org/changelog)
- [ARC-AGI-3 technical report](https://arcprize.org/media/ARC_AGI_3_Technical_Report.pdf)
- [ARC-AGI-3 launch](https://arcprize.org/blog/arc-agi-3-launch)
- [Milestone 1 announcement](https://arcprize.org/blog/arc-prize-2026-milestone-1)
- [Milestone 2 winners](https://x.com/arcprize/status/2105737436450201734)
- [ARC Prize 2026 results analysis](https://arcprize.org/blog/arc-prize-2026-results-analysis)
- [ARC Prize leaderboard](https://arcprize.org/leaderboard)
- [GPT-6.2 Astra result](https://arcprize.org/results/openai-gpt-6-2-astra)
- [Winner interview (video)](https://youtu.be/dXFE6g606UM)
- [What are your agents scoring?](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/732854)
- [Is everything back to normal?](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/753843)
- [Where the Points Go](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/756672)
- [Milestone-2 winners compared](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744792)
- [Franzen fork](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/757011)
- [Public versus private](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/765116)
- [29 reruns of one notebook](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/765076)
- [Offline per-game noise](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/750885)
- [Controlled harness tests](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743723)
- [90-minute server wait](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/753489)
- [Parallel PLE row copy](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/754206)
- [TAAF-anim](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/734369)
- [Perception-augmented Duck](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743060)
- [STaR LoRA datasets](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/739047)
- [JEPA world model](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755210)
- [Community game gallery](https://arc.markbarney.net/arc3/gallery)
- [Leaderboard tally (ahoirg)](https://github.com/ahoirg/Kaggle-ARC-AGI-3-2026-public)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| 1st | Tufa Labs | [final](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks) · [Milestone 1](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/717133) | [monorepo](https://github.com/Tufalabs/arc-prize-2026) · [vLLM fork](https://github.com/Tufalabs/arc-prize-2026-vllm) · [duck-harness](https://github.com/Tufalabs/duck-harness) · [notebook](https://kaggle.com/code/jeroencottaar/tufa-labs-arc3-final-solution) | [supplement](https://tufalabs.github.io/arc-writeups/supplementary/overview.html) · [Duck page](https://tufalabs.ai/research/duck-harness/) |
| 2nd | Yi-Chia Chen @ Fields Model | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-2nd-place-solution) · [forum overview](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755795) | [ARC-Forge](https://github.com/fieldsmodelorg/ARC-Forge) · [mirror](https://github.com/ycchen-tw/ARC-Forge-2026) · [SGLang fork](https://github.com/ycchen-tw/sglang-arc-2026) | [preprint](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf) · [earlier report](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/paper.pdf) |
| 3rd | NVARC3 | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-nvidia-team-solution) | [notebook](https://www.kaggle.com/code/eladsarafian/arc3-c237-j30vfh-20261102) · [harness](https://www.kaggle.com/datasets/eladsarafian/arc3-c237-j30vfh-20261102-harness) · [config](https://www.kaggle.com/datasets/eladsarafian/arc3-c237-j30vfh-20261102-config) · [engine](https://www.kaggle.com/datasets/eladsarafian/arc3-c237-j30vfh-20261102-engine) · [SGLang fork](https://github.com/esarafian/sglang) |  |
| 4th | xz | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-4th) | [repo](https://github.com/xz259/arc-prize-2026-solutions) · [notebook](https://www.kaggle.com/code/xiaoz259/arc3-solution-2) | [writeup.md](https://github.com/xz259/arc-prize-2026-solutions/blob/b7d2f06fa1b549ba3fd36b74873c72a4a9533237/arc3/docs/writeup.md) |
| 5th | Grigoriy Zatravkin & co | [Let the model tell you where the compute goes](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t) | [repo](https://github.com/gzatravkin/pathbreaker-arc-agi-3) | [WRITEUP.md](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/WRITEUP.md) · [paper track](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/docs/paper-track.md) · [run curves](https://gzatravkin.github.io/arc-agi-3-run-curves/) |
| 6th | the last dance | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-7-short-overview) |  | [gist](https://gist.github.com/fses91/8242eb599058f7d7902290b973b06572) · [pruning figure](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F23212113%2F0d695d113b9a3455123cf7366405f66e%2Fexpert_pruning_summary.png?generation=1793984678475350&alt=media) |
| 7th | Van-Phuc Huynh & Tran M Tien | none (forum posts above) |  |  |
| 8th | mtg | none |  |  |
| 9th | All your GPU are belong to us | none | [final notebook](https://www.kaggle.com/code/dipamc77/arc-agi-3-hsplay4-s55-mg5c-25g2p-10m) · [DPO notebook](https://www.kaggle.com/code/dipamc77/arc-agi-3-dpov2-bf16x2-fb-sub) |  |
| 10th | artificialagencylab.com | [ARC-AGI-2 writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-3-solutions-transfer-to-arc-2) | [repo](https://github.com/ricsinaruto/arc-agi-aal) · [runtime](https://www.kaggle.com/datasets/richardcsaky/arc-arena-hero-v2-v85p-sub-runtime) | [report](https://github.com/ricsinaruto/arc-agi-aal/blob/main/docs/arc-agi-report.pdf) · [paper track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794223587894) |
| 11th | Team Turducken | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken) |  |  |
| 12th | Michael Poluektov | none | [notebook](https://www.kaggle.com/code/michaelpoluektov/18th-place-harness) |  |
| 14th | Majkel1337 | none | [notebook](https://www.kaggle.com/code/majkel1337/arcagi3-submission) |  |
| 15th | Md Boktiar Mahbub Murad | none | [Milestone 1 notebook](https://www.kaggle.com/code/mbmmurad/arc-agi-3-lb-0-86-3rd-place-candidate-milestone) |  |
| 18th | The ARChitects (Daniel Franzen) | none | [Milestone 2 repo](https://github.com/da-fr/arc-agi-3-solution) · [notebook](https://www.kaggle.com/code/dfranzen/arc-agi-3-milestone-2-solution) | [WRITEUP.md](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md) · [paper track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/efficient-long-context-for-arc-agi-3) |
| 20th | 復活の混テキスト | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/15th-public-tokens-are-progress-serving-enginee) | [notebook](https://www.kaggle.com/code/pompom555/arc3-pr46-v7-submit-20261102) |  |
| 31st | Lam Dang | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/more-tokens-from-public-nb-to-lb-161th-missed-4) |  |  |
| 32nd | 大阪公立大学 & Maciej & Natalia | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/19th-public-lb-place-writeup) |  |  |
| 38th | Tong Hui Kang | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-41-cache-eviction-and-fp4-kv-cache) |  |  |
| 46th | Cakpo Vital | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/46th-place-solution-fixing-the-plumbing-beat) |  |  |
| 66th | Pls hire me | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/safe-guards-verified-solvers-arc-agi-3) |  |  |
| 95th | Adil Shamim | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/think-about-agi) |  |  |
| 266th | Narenthira Balaji | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/building-an-adaptive-agent-for-interactive-reasoni) |  |  |
| 355th | arc-needs-to-be-agi | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-agent-d-slot-priority-engine-rerun-su) |  |  |
| 726th | Raviksh Singh Dikola | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/avo-style-supervisor-and-memory-for-the-duck-harne) |  |  |
| 1342nd | Viswa262003 | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-solution) |  |  |
| 1623rd | Shehab Anwer | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/ARCAID-ARC-AGI-Instructive-Datafication) |  |  |
| 1768th | Дворкин Евгений Владимирович | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/solution-writeup-172rd-place-nov-3-2026) |  |  |
| 2087th | InSociEUP | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/carrying-state-forward-on-arc-agi-3-with-and-with) |  |  |
| 2125th | Pandora | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/33-39-and-a-bag-of-scars-maxreq-tests-the-0-00-t) |  |  |
| 2362nd | Tsitsino Dzotsenidze | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/recovery-task-progress-and-execution-evidence-in) |  |  |
| 3638th | Adrien Thomas | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/lattice-law) |  |  |

**Code and earlier work**

- [Tufa: seal README](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/README.md)
- [Tufa: evidence.md](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/evidence.md)
- [Tufa: test.py](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/src/seal/harness/test.py#L1389-L1411)
- [Tufa: game.py](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/src/seal/harness/game.py#L1315-L1346)
- [Tufa: search.py](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/src/seal/search.py#L112-L127)
- [Tufa: planner.py](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/src/seal/planner.py#L633-L651)
- [Tufa: prompts.py](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/src/seal/prompts.py#L1325-L1339)
- [Tufa: agent.py](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/src/seal/agent.py#L5336-L5341)
- [Tufa: presets.py](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/seal/src/seal/presets.py#L297-L311)
- [Tufa: platypus solver.py](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/platypus/src/platypus/solver.py#L164-L167)
- [Tufa: flash_optimization.md](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc3/packages/ullm/flash_optimization.md)
- [Tufa: policy_update.py](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/training/training/policy_update.py#L31-L51)
- [Tufa: TUFA.md (vLLM fork)](https://github.com/Tufalabs/arc-prize-2026-vllm/blob/a1edcd2caf6c3d3521aaac063004c49ef7f9ffcd/TUFA.md)
- [Tufa supplement: ablations](https://tufalabs.github.io/arc-writeups/supplementary/arc3_ablations/arc3_ablations.html)
- [Tufa supplement: harness spec](https://tufalabs.github.io/arc-writeups/supplementary/harness_arc3/harness_arc3.html)
- [Tufa supplement: framediff](https://tufalabs.github.io/arc-writeups/supplementary/harness_framediff/harness_framediff.html)
- [Tufa supplement: example trace](https://tufalabs.github.io/arc-writeups/supplementary/arc3_example_trace/arc3_example_trace.html)
- [Tufa supplement: serving](https://tufalabs.github.io/arc-writeups/supplementary/throughput_and_serving/throughput_and_serving.html)
- [Tufa supplement: harness comparisons](https://tufalabs.github.io/arc-writeups/supplementary/harness_comparisons/harness_comparisons.html)
- [Tufa supplement: RL](https://tufalabs.github.io/arc-writeups/supplementary/rl_training/rl_training.html)
- [Fields: runtime patches](https://github.com/ycchen-tw/ARC-Forge-2026/tree/main/runtime/patches)
- [Fields: act_client.py (click report)](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/src/arcforge/arc_code/act_client.py#L373-L393)
- [Fields: act_client.py (second excerpt)](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/src/arcforge/arc_code/act_client.py#L1392-L1419)
- [Fields: brief.md](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/prompts/v14/brief.md)
- [Fields: run_arm.py](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/run_arm.py#L1272-L1276)
- [Fields: compact_reminder.md](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/prompts/v14/compact_reminder.md)
- [Fields: tk5/arc.py](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/gen2/toolkit/tk5/arc.py#L717)
- [Fields: 04_main.py](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/agi3/work/arc_code/kaggle/notebook/04_main.py#L535-L555)
- [Jeremy Berman: arc-code](https://github.com/jerber/arc-code)
- [NVARC3: qsa_kv_offload.py](https://github.com/esarafian/sglang/blob/3b07a9ea09fa4dbd12649875120d9042e9cd42ee/python/sglang/srt/mem_cache/qsa_kv_offload.py#L527-L557)
- [SGLang PR #48376](https://github.com/sgl-project/sglang/pull/48376)
- [SGLang PR #48377](https://github.com/sgl-project/sglang/pull/48377)
- [SGLang PR #48294](https://github.com/sgl-project/sglang/pull/48294)
- [GSQ code](https://github.com/IST-DASLab/GSQ)
- [vLLM RecoverSSM PR](https://github.com/vllm-project/vllm/pull/51855)
- [xz: run index](https://github.com/xz259/arc-prize-2026-solutions/blob/b7d2f06fa1b549ba3fd36b74873c72a4a9533237/arc3/analysis/RUN_INDEX.tsv)
- [xz: serving profiles](https://github.com/xz259/arc-prize-2026-solutions/blob/b7d2f06fa1b549ba3fd36b74873c72a4a9533237/arc3/kaggle/README.md)
- [xz: qsa_frequency.py](https://github.com/xz259/arc-prize-2026-solutions/blob/b7d2f06fa1b549ba3fd36b74873c72a4a9533237/vllm/overlay/qsa_frequency.py#L450-L479)
- [xz: history_eviction.py](https://github.com/xz259/arc-prize-2026-solutions/blob/b7d2f06fa1b549ba3fd36b74873c72a4a9533237/vllm/overlay/history_eviction.py#L636-L692)
- [xz: agent.py](https://github.com/xz259/arc-prize-2026-solutions/blob/b7d2f06fa1b549ba3fd36b74873c72a4a9533237/arc3/harness/v62/agent.py#L905-L919)
- [xz: solution_notebook.py (arc3-v12)](https://github.com/xz259/arc-prize-2026-solutions/blob/arc3-v12/arc3/kaggle/solution_notebook.py#L41-L48)
- [xz: s16.py](https://github.com/xz259/arc-prize-2026-solutions/blob/b7d2f06fa1b549ba3fd36b74873c72a4a9533237/vllm/stage2/s16.py#L81-L97)
- [Zatravkin: TRAINING.md](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/main/training/TRAINING.md)
- [Zatravkin: expert_hot.py (switch)](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/e1356fe7c762fcc2a51e4d100afc3e3dee86b869/serving/expert_hot.py#L419-L432)
- [Zatravkin: expert_hot.py (second excerpt)](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/e1356fe7c762fcc2a51e4d100afc3e3dee86b869/serving/expert_hot.py#L556-L579)
- [Zatravkin: notebook snapshot](https://github.com/gzatravkin/pathbreaker-arc-agi-3/blob/e1356fe7c762fcc2a51e4d100afc3e3dee86b869/notebook/franzen-bulletk400hb1101.ipynb)
- [Zatravkin: legacy harness presets](https://github.com/gzatravkin/pathbreaker-arc-agi-3/tree/main/bundle/harness_presets/legacy)
- [artificialagencylab: submissions notes](https://github.com/ricsinaruto/arc-agi-aal/blob/main/docs/experiments/arc3-sub.md)
- [artificialagencylab: RL notes](https://github.com/ricsinaruto/arc-agi-aal/blob/main/docs/experiments/rl.md)
- [artificialagencylab: prune and heal notes](https://github.com/ricsinaruto/arc-agi-aal/blob/main/docs/experiments/sft-opd.md)
- [artificialagencylab: self-improvement notes](https://github.com/ricsinaruto/arc-agi-aal/blob/main/docs/experiments/rsi.md)
- [artificialagencylab: hx_harness.py L156](https://github.com/ricsinaruto/arc-agi-aal/blob/c50d6a64f0fae1618fcdb4c19cfa7cae0226a50b/src/arena/hx_harness.py#L156-L166)
- [artificialagencylab: hx_harness.py L135](https://github.com/ricsinaruto/arc-agi-aal/blob/c50d6a64f0fae1618fcdb4c19cfa7cae0226a50b/src/arena/hx_harness.py#L135-L139)
- [artificialagencylab: hx_harness.py L982](https://github.com/ricsinaruto/arc-agi-aal/blob/c50d6a64f0fae1618fcdb4c19cfa7cae0226a50b/src/arena/hx_harness.py#L982-L991)
- [artificialagencylab: loop_rule.py](https://github.com/ricsinaruto/arc-agi-aal/blob/c50d6a64f0fae1618fcdb4c19cfa7cae0226a50b/src/arena/loop_rule.py#L1-L21)
- [artificialagencylab: context_drain.py](https://github.com/ricsinaruto/arc-agi-aal/blob/c50d6a64f0fae1618fcdb4c19cfa7cae0226a50b/src/arena/context_drain.py#L179-L201)
- [artificialagencylab: scheduler.py](https://github.com/ricsinaruto/arc-agi-aal/blob/c50d6a64f0fae1618fcdb4c19cfa7cae0226a50b/src/arena/scheduler.py#L1583-L1589)
- [Franzen: tool_agent.py (force-act)](https://github.com/da-fr/arc-agi-3-solution/blob/10882e332d883af3e61616df8c8a17d03a328a75/ARC3-Inference/inference/agent/tool_agent.py#L6468-L6546)
- [Franzen: priority_scheduler.py](https://github.com/da-fr/arc-agi-3-solution/blob/10882e332d883af3e61616df8c8a17d03a328a75/ARC3-Inference/inference/agent/priority_scheduler.py#L80-L134)
- [Franzen: tool_agent.py (_PriorityGate)](https://github.com/da-fr/arc-agi-3-solution/blob/10882e332d883af3e61616df8c8a17d03a328a75/ARC3-Inference/inference/agent/tool_agent.py#L1976-L2120)
- [Reki: Milestone 1 2nd place notebook](https://www.kaggle.com/code/ruichardliu/milestone1-2nd-solution)
- [Jakob Brüggen: TAAF-anim notebook](https://www.kaggle.com/code/jakobbrggen/taaf-anim-arc-agi-3-solver)

**Papers**

- [PRO-LONG (paper track 1st)](https://arxiv.org/abs/2607.20064)
- [OPINE-World (paper track 3rd)](https://arxiv.org/abs/2607.01531)
- [The Idea Gap](https://github.com/maestrosatyam/arc-prize-2026/blob/v1.0/papers/the-idea-gap.pdf)
- [How Many Exposures Does a World Model Need?](https://storage.googleapis.com/kaggle-forum-message-attachments/3539657/54284/WARC_paper_track_2026.pdf)
- [Implementing and Evaluating DQN and PPO](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/ARC3-DQN-PPO)
- [Double DQN and h-DQN](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793001273453)
- [Learning Within One Game](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/learning-within-one-game-dqn-and-ppo-on-arc-agi-3)
- [Plan, Don't Learn](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792918041748)
- [Online RL for ARC-AGI-3, a matched pilot](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/online-reinforcement-learning-for-arc-agi-3-a-mat)
- [Where ARC-AGI-3 Agents Stall](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/where-arc-agi-3-agents-stall-from-dqn-to-a-pretra)
- [Wits Project PPO submission](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/wits-project-ppo-submission)
- [Frame-graph exploration](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/frame-graph-exploration-a-training-free-baseline)
- [Probe Before You Prompt](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/probe-before-you-prompt-scripted-mechanic-discove)
- [Actions Are the Price](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1787229405587)
- [REAP (Lasby et al., 2025)](https://arxiv.org/abs/2510.13999)
- [GSQ](https://arxiv.org/abs/2604.18556)
- [CliffCompaction](https://arxiv.org/abs/2609.26779)
- [SteerMoE (2025)](https://arxiv.org/abs/2509.09660)
- [QuaRot (Ashkboos et al., 2024)](https://arxiv.org/abs/2404.00456)
- [MDL for ARC (Ferré, 2023)](https://arxiv.org/abs/2311.00545)

**Related posts on this blog**

- [ARC Prize 2026 overview](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2026-solutions)
- [ARC-AGI-2 in 2026](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-2-2026-solutions)
- [How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work)
- [Fitting big models in small GPUs](/blog/machine-learning/learn-from-kaggle/kaggle-llm-fitting-big-models-in-small-gpus)
- [Test-time compute playbook](/blog/machine-learning/learn-from-kaggle/kaggle-llm-test-time-compute-playbook)
- [Speculative decoding with recurrent state](/blog/machine-learning/inference-engineering/speculative-decoding-and-rollback-with-recurrent-state)
- [KV cache quantisation](/blog/machine-learning/inference-engineering/kv-cache-quantization-fp8-int8-and-the-accuracy-cliff)
- [Model-based RL](/blog/machine-learning/reinforcement-learning/model-based-rl-learning-world-models)
- [Dyna-Q](/blog/machine-learning/reinforcement-learning/dyna-q-and-planning-with-a-model)
- [MuZero](/blog/machine-learning/reinforcement-learning/muzero-mastering-games-without-rules)
- [Intrinsic motivation](/blog/machine-learning/reinforcement-learning/intrinsic-motivation-curiosity-driven-rl)
- [Exploration versus exploitation](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension)
- [Deep Q-networks](/blog/machine-learning/reinforcement-learning/deep-q-networks-dqn)
- [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo)
- [The credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem)
- [GRPO](/blog/machine-learning/reinforcement-learning/grpo-group-relative-policy-optimization)
