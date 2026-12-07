---
title: "ARC-AGI-3 on Kaggle (2026): how the top 10 game agents explored, modelled and played games nobody explained"
date: "2026-12-07"
publishDate: "2026-12-07"
description: "A deep dive into the ARC Prize 2026 ARC-AGI-3 track: turn-based games with no instructions, one RTX PRO 6000, 9 hours. Every top-10 team taken apart as what its agent does over one game, the self-written emulators and BFS, the memory that survives context trims, why online RL failed, and every one of the 24 published writeups."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "arc-prize", "arc-agi", "arc-agi-3", "agents", "game-ai", "world-models", "exploration", "coding-agents"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 43
---

> **TL;DR.** ARC-AGI-3 gives an agent 110 hidden turn-based games on a 64 by 64 grid, seven numbered actions plus RESET, no instructions and no stated goal, and scores it on how few actions it needs compared with first-time human players. Tufa Labs won the Kaggle track with **72.56** by letting one open model, Qwen3.8-Flash-Next, play through a Python REPL and optionally write its own `world_model.py`: once the model's emulator replayed the level's history exactly, the harness checked every real move against it and ran a breadth-first search inside it before a move was spent. Yi-Chia Chen @ Fields Model was a point behind (71.16) with a Codex agent that kept notes, a library and one document per cleared level in a workspace. The next eight teams sat between 59.30 and 53.01. **What decided it:** tokens delivered per game, memory that survives context trims, and a model of the game the agent can test. **What failed almost everywhere:** reinforcement learning, both on the language model and as the agent itself. The 100% prize (USD 700k) stayed unclaimed.

This post is the ARC-AGI-3 half of ARC Prize 2026 in depth. The [ARC Prize 2026 overview](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2026-solutions) covers the whole year in one place, including ARC-AGI-2, where the same model and many of the same teams pushed the winning score to 91.25, and the 706-writeup paper track. The sibling post, [ARC-AGI-2 in 2026](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-2-2026-solutions), does the same for the puzzle track. Here I take only the games.

**Coverage.** I found **24 published ARC-AGI-3 writeups** on Kaggle (21 by the 2026-12-05 count plus three posted after it, including Fields Model's 2nd-place writeup) and read every one; the Fields technical report and Daniel Franzen's public Milestone-2 writeup were read in full as well. **24 writeups found, all covered**: the top 10 in one section each, ranks 11 to 20 in a paragraph each, everyone else in one sentence each.

[How Kaggle simulation competitions work](/blog/machine-learning/learn-from-kaggle/kaggle-simulation-competitions-how-they-work) explains the agent-not-predictions format; ARC-AGI-3 has no opponent and no ladder, just hidden games played once.

## 1. The game format

![An illustrative ARC-AGI-3 frame with the official action set (ACTION1 to ACTION7, RESET) and the 110-game, 9-hour, one-GPU budget](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-1.webp)

Everything in the figure is official except the drawn game, which is illustrative.

**What the agent sees.** Each step returns "one or more 2D frame arrays plus game-state metadata" ([ARC-AGI-3 game schema](https://docs.arcprize.org/game-schema)). A frame is a grid of at most 64 by 64 cells, each an integer from 0 to 15, origin top-left. Several frames in one response are an animation: an object sliding, a flash on death, a laser crossing the board. The metadata carries the state (`NOT_FINISHED`, `WIN` or `GAME_OVER`), `levels_completed`, `win_levels` (the docs' ls20 example shows 7) and `available_actions`, the subset of actions this game currently accepts.

**The action space.** Every game uses the same interface: `RESET` plus seven numbered actions ([actions reference](https://docs.arcprize.org/actions)). `ACTION1` to `ACTION4` are "semantically mapped to up / down / left / right", `ACTION5` is a game-specific interact (select, rotate, attach, execute), `ACTION6` is a click with x and y in 0 to 63, and `ACTION7` is undo in games that support it. The [Kaggle data page](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/data) adds the sentence that defines the whole track: "The meaning of actions varies per game; your agent must figure out what each action does through exploration." Nobody tells the agent what the goal is either. The ARC Prize [technical report](https://arcprize.org/media/ARC_AGI_3_Technical_Report.pdf) names four things an agent must do alone: explore, model, set goals, plan and execute.

**Levels.** A game has several levels (the technical report says "at least six" in one place and five in another; real games range wider, re86 shows 11). The first level is "a tutorial level and is intentionally easy." A level ends when the win condition is reached; it can also end in `GAME_OVER`, after which only `RESET` is accepted. In Kaggle's competition mode a game reset becomes a level reset, and each game can be opened exactly once: there is no second play of a hidden game, and every game counts whether the agent touches it or not ([competition mode](https://docs.arcprize.org/toolkit/competition_mode)).

**The box.** One notebook, 9 hours, no internet, on an RTX PRO 6000 (96 GB) reserved for this track; 110 hidden games, half on the public board and half on the private one; one submission a day and two final picks. 25 public games (ar25, bp35, ft09, ls20, vc33 and twenty more) ship with the competition for development, and the report warns they are "intentionally easier" than the private set. 4,923 teams entered ([competition page](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3)).

**Why it is a different problem from ARC-AGI-2.** An ARC-AGI-2 task hands you complete evidence up front (demonstration pairs) and asks for one output; you can verify a candidate program against the demos before you answer. An ARC-AGI-3 game hands you nothing: evidence costs actions, actions cost score, and the agent cannot verify a plan against anything except its own model of the game. The ARC Prize results post puts it plainly: "nobody tells you the rules, or even the goal. You have to try a move, remember what changed, and figure out what to try next." That turns three things that were side issues on ARC-AGI-2 into the main event: **exploration** (which experiments are worth their actions), **memory** (a long game outgrows any context window, so what survives a trim decides whether level 5 knows what level 2 learned), and **a testable world model** (the only verifier you get is one you write).

## 2. How scoring works, with a worked toy

The metric is RHAE, Relative Human Action Efficiency ([methodology](https://docs.arcprize.org/methodology)). For each level, take the human baseline $h$, the upper-median action count of ten first-time human players, and the agent's action count $a$. Reasoning, tool calls and code do not count; only actions that touch the game do.

$$
s_{\text{level}} = \min\left(115,\; 100\left(\frac{h}{a}\right)^{2}\right), \qquad s_{\text{game}} = \frac{\sum_{\ell} \ell \cdot s_{\ell}}{\sum_{\ell} \ell}
$$

An uncleared level scores 0. Levels are weighted by their 1-indexed number, so level 5 counts five times as much as level 1, and the game score is capped by the weighted maximum of the levels actually completed, so 100 is only reachable by clearing the last level. The total is the mean over games. (The Kaggle data page still shows the older 100% per-level cap; the docs' changelog raised it to 115% in April 2026, which matches the formula above.)

![Per-level RHAE against actions relative to the human baseline: 115 at the cap, 100 at parity, 25 at twice, 11.1 at three times, 0 if never cleared](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-2.webp)

The square makes the curve above steep: twice the human's actions earns 25, three times earns about 11. But the cliff is at the other end. Here is a toy game with three levels, human baselines of 10, 20 and 30 actions, and three agents:

```python
# Illustrative toy, not any team's code: RHAE for one 3-level game.
def level(h, a):
    return 0.0 if a is None else min(115.0, 100.0 * (h / a) ** 2)

def game(human, agent):
    w = range(1, len(human) + 1)
    return min(100.0, sum(i * level(h, a) for i, h, a in zip(w, human, agent)) / sum(w))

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

The frugal agent that never clears level 3 still beats the careful one, because levels 1 and 2 at human pace are worth 50 by themselves. And the careful agent beats the sloppy one by clearing the same levels in fewer actions. Both effects matter, but the 2nd-place report measured which one dominated in practice: **84.5% of its cleared level attempts already earned the maximum credit**, so "further gains depended on clearing more levels." That single number explains most of the engineering below. Teams did not optimise actions; they optimised the number of levels cleared per hour of GPU, and that meant tokens.

## 3. The top 20 at a glance

![Private scores of the ARC-AGI-3 top 20, with the ranks that published a writeup marked](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-3.webp)

| Rank | Team | Private | Public rank (score) | One-line mechanism | Source |
|---|---|---|---|---|---|
| 1 | Tufa Labs | 72.56 | 2 (70.24) | Optional self-written emulator, checked moves, auto-BFS | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks) |
| 2 | Yi-Chia Chen @ Fields Model | 71.16 | 1 (75.56) | Codex agent in a file workspace, 110 games at once | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-2nd-place-solution), [report](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/paper.pdf) |
| 3 | NVARC3 | 59.30 | 3 (60.95) | Exact speedups, distilled model, rebuilt synthetic games | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-nvidia-team-solution) |
| 4 | xz | 56.68 | 4 (58.59) | Indexer-guided KV eviction, parking, restart value | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-4th) |
| 5 | Grigoriy Zatravkin & co | 55.67 | 6 (54.55) | Live switch from 400 to 512 experts at minute 360 | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t) |
| 6 | the last dance | 54.27 | 7 (54.52) | Priority seats, cliff compaction, oracle test | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-7-short-overview) |
| 7 | Van-Phuc Huynh & Tran M Tien | 53.99 | 9 (53.12) | ? | no writeup |
| 8 | mtg | 53.22 | 12 (50.37) | ? | no writeup |
| 9 | All your GPU are belong to us | 53.21 | 11 (51.03) | ? | no writeup |
| 10 | artificialagencylab.com | 53.01 | 16 (45.41) | Scheduler on a 3-bit pruned model (from their ARC-AGI-2 writeup) | no ARC-AGI-3 writeup |
| 11 | Team Turducken | 51.92 | 5 (56.02) | Notes memory that survives trims (+8.8) | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken) |
| 12 | Michael Poluektov | 50.69 | 18 (43.88) | ? | no writeup |
| 13 | tascj | 50.35 | 29 (39.88) | ? | no writeup |
| 14 | Majkel1337 | 50.05 | 8 (53.96) | ? (vLLM patch set reused on ARC-AGI-2) | no ARC-AGI-3 writeup |
| 15 | Md Boktiar Mahbub Murad | 48.66 | 13 (47.29) | ? (Milestone 1 3rd place) | no writeup |
| 16 | 15세 인생 최대의 점수 끌어치기 | 48.63 | 23 (41.38) | ? | no writeup |
| 17 | yktori | 48.08 | 10 (51.04) | ? | no writeup |
| 18 | The ARChitects | 47.23 | 14 (47.19) | ? (Franzen's public agent) | no writeup |
| 19 | ARCane | 46.77 | 31 (39.32) | ? | no writeup |
| 20 | 復活の混テキスト | 46.36 | 15 (46.82) | Post-WIN banking, hypothesis-check prompt | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/15th-public-tokens-are-progress-serving-enginee) |

Ranks, scores and team names are from the [Kaggle private leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard); prizes were USD 40k, 15k, 10k, 5k and 5k for ranks 1 to 5. Every team with a writeup runs the same base model, Qwen3.8-Flash-Next (176 billion parameters in the Fields report's count, 48 layers mixing 36 linear-attention layers with 12 sparse-attention layers, 10 of 512 experts per token, a multi-token-prediction draft head and image input). Seven of the eight top-20 writeups inherit one harness lineage: Tufa's "Duck", which won Milestone 1, passed on through Daniel Franzen's public [Milestone-2 notebook](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md). The track was an open-source relay, and the gaps between teams are gaps in what they built on top of the same two pieces.

## 4. The top 10, one game at a time

For each team I describe what its agent does over one game, in order: what it sees, how it explores, how it forms and tests hypotheses about the mechanics, whether it writes an emulator, how it plans, and what survives from one level to the next. Then the model and serving, the budget, the numbers the team reported, and what failed.

### Rank 1: Tufa Labs (72.56)

![Tufa's seal agent on its Pathfinder maze: world model written on level 2, BFS wins at the baseline on levels 3 to 5, game score 95.0](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-4.webp)

Tufa Labs (Jeroen Cottaar, Dries Smit, Isaiah Pressman, Stefano Viel, dlorah, InfiniteCreativity) also placed 2nd on ARC-AGI-2 and won ARC-AGI-3 Milestone 1 with the original Duck. Their final harness is called **seal**, and their [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks) plus a long [supplement](https://tufalabs.github.io/arc-writeups/supplementary/overview.html) document it down to the prompt. The [ARC Prize results post](https://arcprize.org/blog/arc-prize-2026-results-analysis) summarised the winning idea in one line: an agent that "could write its own emulator and try out a plan before spending a move."

**One game, in order.** A game is one conversation (181,184-token window) and one persistent Python kernel per level. The working directory starts with a `world_model.py` for a *different*, simpler game, so the model learns the contract from working code. Each level opens with a palette legend, the board as a 512 by 512 image, and a checklist: orient with `segment(...)`, decide whether to explore, advance or update `world_model.py`, then act with `submit_action([...])`. Python comes preloaded with `history` (every turn's action, outcome, frame and animation), `segment`, `describe_animation` and `test_world_model`; `submit_action` works inside loops, so a known 300-move plan is one call. UNDO is never offered.

After each batch the prompt lists every move with the pixels it changed. A frame the model did not predict is described as a short numpy program built from the cheapest reference frame (its own mispredicted render, the previous frame or the level's opening frame), executed by the harness before it is shown, so the description is exact. This is minimum-description-length coding of frame deltas, after Ferré's [MDL work on ARC](https://arxiv.org/abs/2311.00545).

**The world model.** `world_model.py` must define `initial_state()`, `do_move(state, move)` and `render(state)`, which returns the 64 by 64 board with −1 as a wildcard cell that matches anything. `do_move` raises `Unknown(reason)` for an effect the model has never observed. `test_world_model()` reloads the file, replays the whole level history and checks every outcome and every frame. Two things happen once the test passes:

- **Every real move is checked.** Each executed move is stepped through the model first; at the first mismatch the batch stops with `WorldModelStop`, so a wrong rule costs one action, not thirty.
- **Search runs inside the emulator.** After a Python call that passed the test and played no moves, the harness re-tests the model in a separate process, then runs breadth-first search from the current state over the model's actions, ordered by an optional `distance_to_win`. For click games it tries one click per connected same-colour region (the largest 100 per state). The search targets either a win or a *boundary*: a move the model answers with `Unknown`. It binds `suggested_actions` with the path and reports the target, the length and whether the space was searched completely. Limits: 130 seconds and 2 GiB per search.

That second target is the clever part. The emulator does not only plan wins; it plans the cheapest route to the nearest thing the model does not understand, which is exploration aimed exactly where knowledge is missing. In Tufa's worked Pathfinder trace (figure above), level 5's search returned "a win in 304 moves, the fewest your model allows", submitted as one batch, matching the baseline exactly; levels 1 to 5 took 4, 16, 60, 86 and 304 actions against baselines of 2, 16, 60, 86 and 304, a game score of 95.0.

**Between levels.** A level clear triggers a reflection turn (tools, no actions) asking which mechanics are proven, which are hypothesised and what to keep. Then the kernel and `history` reset, but files persist, including `world_model.py` and the model's own notes, and the prompt warns: "Actions that seemed inert on previous levels may not be now; retest your assumptions." Compaction fires at 147,904 tokens; the model writes a summary and the context is rebuilt around it with `world_model.py` shown in full.

**Budget.** The prompt asks for both token and action efficiency and advises to "prefer doing search and analysis by running code, instead of reasoning in prose or searching by doing real actions." 80 engine slots went to the games with the fewest tokens spent; at about 3,200 tok/s for 9 hours that is roughly 0.94 million tokens per game (my arithmetic).

**Model and serving.** Flash-Next pruned to 307 experts with [REAP](https://arxiv.org/abs/2510.13999), then to 205 per layer on average with distillation; NVFP4 experts, the embedding table in host memory, INT4 KV after a Hadamard rotation, and an MTP draft head tuned on game traces. Speculative decoding was the largest single step in their history (+18.0, on a road from 18.8 to 70.2 public).

**What it bought.** A 108-run sweep (32 games, fitted baseline 67.5) prices each piece: a *mandatory* world model −3.5, *no* world model −2.7, no world model and no file tools −4.2, no efficiency statement −1.9. Runs without a world model lead for the first five hours; the optional emulator overtakes once games get deep.

**What failed.** RL took most of their time: PPO 45.9 and DPPO 45.1 against a 45.5 base, single-game GRPO collapsing from 5.04 to 0.071. Their diagnosis: "Different actions from the same state lead to nearly the same chance of winning, which suggests little signal for RL to reward." UNDO and distilling Kimi K3.1 Pro also failed. Their rule: "explain the task, provide the tools, and then get out of the model's way."

### Rank 2: Yi-Chia Chen @ Fields Model (71.16)

![The Fields Model workspace for one game: the act command, the read-only record, and the agent's notes, library, scripts and level documents](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-5.webp)

First on public (75.56), second on private, the ARC-AGI-2 Grand Prize winner, and the only top team not on the Duck lineage. Yi-Chia Chen's short [2nd-place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-2nd-place-solution) is about selection noise; the agent itself is in Section 5 of the [technical report](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/paper.pdf) with Simon Frieder, and the code in [ARC-Forge-2026](https://github.com/ycchen-tw/ARC-Forge-2026).

**One game, in order.** Each game gets one OpenAI Codex CLI agent (0.154.0, eight patches) in its own directory; "the harness has no built-in solver." The agent acts with `./act do ACTION1 ACTION6:30,40 ... --plan "..."`, which plays a batch and stops as soon as an action changes the score. After each batch it sees the board as hex digits plus a read-only `record/` with a 640 px image, a history file and per-step frames (an mp4 for animations). Under each click, `act` prints the clicked cell's colour and the extent of its region, because clicks that changed nothing were 5 to 9% of clicks against 2% for other actions. The prompt: "Diffing two states to see exactly what changed is the single most useful thing you can do."

**Workspace as memory.** The agent keeps `notes.md` (beliefs, ruled-out hypotheses), `lib/` ("a board parser, a diff, a simulator"), `scripts/` and one `levels/L0N.md` per cleared level with the exact clearing sequence, and must reread them all after every compaction. The prompt pushes it to "simulate it against your model of the rules" before a long sequence, and to treat an expensive level as a sign that "your model is probably *wrong* rather than incomplete." Fields reached Tufa's idea by prompt rather than by harness check.

**Budget.** All 110 games run at once with a 240,000-token context. The report's key measurement: at 150k tokens per game the Duck scored 36.1 and Codex 21 to 23; at 800k Codex reached 64.69 to 69.99 against the Duck's 57.80. A workspace agent pays back only with a large budget, which is why Fields built the most aggressive model package of the year: 320 of 512 experts, INT3 experts with FP8 activations repaired by self-distillation, an 11.7-million-token host KV pool and a DFlash drafter.

**Numbers and failures.** Medium reasoning effort beat low by 20.97 points; a moving-camera toolkit added 4.5 at 300k tokens. A read-only reviewer for stuck games did not help (81.23 versus 82.85), and 26% of its verifiable findings were wrong. RL on single levels "taught the agent to think less and act more": tokens per action fell from 1,542 to 612 to 747 and full games lost 11 to 20 points; the shipped checkpoint, hot-swapped at hour 6, measured +1.5 ± 2.7, within noise.

The writeup's lesson is about selection: two unchanged reruns of the selected notebook scored 77.01 and 71.07 public, and an unselected run that was 7th of theirs on public was 1st on private (76.34). Public and private correlated at 0.97 over all 50 submissions but 0.19 over the last 10.

### Rank 3: NVARC3 (59.30)

![NVARC3: rebuilt synthetic games won 56% of plays against 9%; their SGLang fork served 96 games at 2,211 tok/s against 22 at 640](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-6.webp)

The NVIDIA team (Darragh, Ivan, Gal, Elad, CPMP, Yeyin, Giba) took the opposite bet from Fields: keep the Duck-lineage agent nearly as it was and make the model faster without changing what it says. Their [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-nvidia-team-solution) is the clearest record of how serving turned into score.

**One game, in order.** Each turn the model gets the latest frame and a trimmed conversation, and one tool, Python, which persists across turns, levels, RESETs and trims. RESET is exposed; no-op detection ignores timer cells. A trim keeps 24K tokens (Franzen kept about 59K) plus level notes and a trim summary. **Force-act** closes the reasoning and demands an action when a reply hits the 12K output limit (cut-off replies fell from 2.28% to 0.12%), and a **repeated-snippet guard** blocks once any snippet that previously led to RESET, death or no change. No world model; bounded search helpers changed nothing.

**Memory.** Level summaries survive every reset: "Level notes: the only prompt change that gave a clear gain." The final changes cut the share of actions spent on stuck levels from 47% to 27%.

**Model, data and serving.** 320 experts by router weight on 8.5 million gameplay tokens, distilled from the full model on verified wins, quantised to about 3.6 bits per weight. Training games came from about 2,000 synthetic games with an LLM rebuild pass ("Argon"): rebuilt hard games were won in 200 of 360 plays (56%) against 37 of 400 (9%) for the originals. Their SGLang fork kept sparse-attention KV in CPU memory with GPU hot blocks, exactly, and served 96 games at 2,211 tok/s against 22 games at 640 upstream.

**What it bought, what failed.** Local runs sat 12 to 20 points above the leaderboard and varied by up to 8. Scheduler variants, reusing finished games' KV (9% faster, 7 points worse), a 20K output limit (−3.3) and RL on the distilled model all failed. Their principle: "Each speed-up that kept the output distribution exact improved our score."

### Rank 4: xz (56.68)

![xz: level clears per million tokens fall from 17.5 to 6.0 as a level ages and stay low after a refresh](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-7.webp)

A solo entry ([writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-4th), [code](https://github.com/xz259/arc-prize-2026-solutions)) titled "The Price of a Faster Token", which trained nothing in the main model and spent the season on memory and context.

**One game, in order.** Franzen's agent with UNDO and RESET exposed, a stateful kernel and helpers to reread old code and level summaries. Sessions persist on the server, so the client sends only new messages. At 82,528 tokens about 20% of the cache is evicted, protecting the system prompt and the newest 16K tokens and dropping the token groups the sparse-attention indexer selected least. After 200K tokens on one level the model writes notes and restarts with them plus its 10 most recent functions and boards; each cleared level leaves a rule summary for the next.

**Budget and scheduling.** 28 lanes for 110 games. A game that hits its refresh while others wait is *parked* and later resumed, ranked by a fitted **restart value** (a restart clears its level with probability 0.41 in their logs, times the level-weighted score still reachable). The chart shows why: clears per million tokens fall from 17.5 in a level's first 50K tokens to 6.0 at 150K to 200K, and a refresh barely revives it. "The refresh's main benefit is that it gives a stuck game a natural point to hand its lane to a waiting one." Parking cleared 278 levels against 234 in the first two hours.

**Numbers and failures.** A 4-bit codebook KV cache (296 bytes per token per head versus 520 for FP8) with an exact BF16 window, and a fix for a BF16 rounding defect in the linear-attention state. Offline 69.2, public 58.59. Hard restart at 200K cost 4.7; cheaper quantisation bought tokens, not score. Their section title: "We concluded plateaued too early."

### Rank 5: Grigoriy Zatravkin & co (55.67)

![Zatravkin's rehearsal: 400 experts on 110 sessions clear more levels early, the full model wins late; the switch at minute 360 took public from 50.48 to 54.55](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-8.webp)

Grigoriy Zatravkin and Florencia Solange, with _hans (deepdreamer) and common-people (aizealotwu) on fine-tuning, wrote the most detailed serving writeup of the track ([writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t), [repo](https://github.com/gzatravkin/pathbreaker-arc-agi-3)). The agent is Franzen's Milestone-2 agent, "a tool-using reasoning agent with board images, frame diffs and a Python sandbox", with four changes.

**One game, in order.** Each turn the agent reads the board and its history, thinks, calls tools and acts; past about 118K tokens the middle of the history is cut to about 59K. Their changes: board images cached so requests are byte-identical and the prefix cache hits (removing a 12.7-second pause per turn late in a game); reasoning returned verbatim; restored **action-economy lines** telling the model how many actions earlier levels took and this one has used (they had silently vanished for two weeks); and a stated reason for every RESET. A "Let me reconsider" opener after 80,000 tokens on a level neither helped nor hurt measurably.

**Budget: wide early, smart late.** Throughput climbs from about 600 tok/s at 10 sessions to about 3,500 at 110. Early, many easy levels are open and breadth wins; late, the remaining levels are hard and per-token quality wins. So they served 400 of 512 experts (ordered by router usage on their own traffic) on 110 sessions, and at minute 360 shed to 45 sessions, copied the 112 cold experts per layer into memory (12.79 GiB in 24.5 to 30 seconds), unmasked the router and finished on the full model: public 50.48 before, 54.55 with the switch.

**A profiler for free.** The sparse-attention indexer's picks show what the model reads: 51.9% its own earlier reasoning, 25.0% tool output, 10.5% its code, 5.6% board images (12.5% of the prompt). That fits their finding that changes to the image channel never moved the score.

**What failed.** Fourteen single-knob submissions in August read 0.82 to 1.93, all noise, and doubling throughput moved the board by 0.04. Batch-shared experts, top-9 routing, FP8 dense layers, int8 recurrent state (about three times more replies ending inside reasoning) and trim holes all failed a quality gate. "Speed bought with quality is worth nothing."

### Rank 6: the last dance (54.27)

![The last dance's public score by step, split into memory and serving changes and harness changes, from 13.7 to 54.52](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-9.webp)

Florian Sestak, Lukas Aichberger, Mykyta Ielanskyi and Günter Klambauer (JKU Linz) wrote a short overview ([writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-7-short-overview)) that contains the year's most useful diagnosis.

**One game, in order.** Their own Pydantic AI port of the Duck with one tool, `python(code)`, in a process that lives for the game. Code can read every earlier step, every attempt at every level and each level's winning frame; `act(...)` runs a batch and returns, so code can check and act again in one call. Each call returns one measured line per action and the new frame. A reminder every turn: "never count, locate or compare by reading rows ... reason only about what the code printed."

**Memory.** Cliff compaction drops whole old turns, keeps the newest verbatim, and leaves in their place a record of every dropped call on the level, the model's Python state and the winning frames. Never rewrite: model-written summaries were unusable about a third of the time.

**Budget.** 25 seats for 110 games, ranked by expected score per level still available times the chance of clearing soon. The system prompt shrank from 14.5k to 9.3k characters and stopped asking for few actions: re-adding that request gave 22% fewer actions and fewer levels.

**Numbers.** Serving and context took 13.7 to 27.9, compaction and priority scheduling 27.9 to 39.3, replaying earlier attempts 43.6 to 49.9. The **oracle test**: with each public game's rules and a one-line idea per level written by the team, the score went from 64.4 to 85.7. A SLAM-style map for scrolling games helped bp35 and lf52 but not the total, and three kinds of world model "fit the recorded transitions well, but the agent did not clear more levels." The logs explain it: the agent "had usually written down the right idea at some point, and then ruled it out with its own code."

### Ranks 7 to 10: four teams inside one point

![Public to private rank moves for ranks 4 to 10, all within 3.67 private points](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-10.webp)

Ranks 7 to 10 are separated by 0.98 points, well inside the run-to-run noise every team measured. None of the four published an ARC-AGI-3 writeup; I searched all 339 forum topics, the teams' notebooks and GitHub, and here is everything public.

**Rank 7: Van-Phuc Huynh & Tran M Tien (53.99, public 9th).** No writeup. Forum posts give two glimpses: in August an agent at "24.x, with a median score around 16.x" ([discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/732854)), and a later trade of solve time for a longer startup wait and "more `RESET` actions to keep the game alive" to avoid scorecards closing at 0.00 ([discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/753843)). The method behind the final 53.99 is not public.

**Rank 8: mtg (53.22, public 12th).** No writeup, no forum posts, no public notebook and no repository found.

**Rank 9: All your GPU are belong to us (53.21, public 11th).** No writeup, but the final [public notebook](https://www.kaggle.com/code/dipamc77/arc-agi-3-hsplay4-s55-mg5c-25g2p-10m) (51.03 public, their public score) documents its configuration in its notes: Tufa's harness patched by Omprakash Patra, an SGLang build with a HiSparse-style host KV tier (1.15 million physical, 5.76 million logical tokens on pinned host memory), 55 streams, a 3-token MTP draft, a 253,952-token context, Franzen's Milestone-2 priority scheduler, a "memgate" budget gate and an extra "Possible game concepts" prompt block.

![artificialagencylab.com's public score by step, from 7.18 to 45.41, with the scarcity prompt worth +9.82, second only to the 4-bit KV step](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-11.webp)

**Rank 10: artificialagencylab.com (53.01, public 16th).** The best documented of the four, though not on the ARC-AGI-3 writeups tab: Richard Csaky and chev published a [repository](https://github.com/ricsinaruto/arc-agi-aal) with a technical report and a [paper-track writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794223587894), and an [ARC-AGI-2 writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-3-solutions-transfer-to-arc-2) that reuses the ARC-AGI-3 scheduler. Their agent is a Duck port with Franzen's features, a model-written playbook re-shown after each context cut, a step-back prompt for stuck levels, and trimming that drops the oldest half while keeping the rest word for word; the scheduler gives a free slot to the game with the fewest tokens so far. Serving: 37.5% of experts pruned by router usage, 3-bit experts, BF16 dense layers, an int4 KV cache, and streams sized to the cache so each keeps about 46 to 48 blocks (below about 44, cache hits collapse and throughput halves).

Their score history is instructive because one step is a prompt: telling the model that "thinking is scarce, early actions are cheap" took public from 28.12 to 37.94, the largest single step after concurrency. They also found that levels over 100K tokens held 64% of all tokens, that a GSPO RL run cut tokens 4.7 times on trained levels but did nothing on unseen games, and that about 20 aids for stuck levels failed. Their line: "Speed paid only when it kept score per token." Their README cites the public row (16th, 45.41); privately they finished 10th.

## 5. Ranks 11 to 20, grouped by approach

**Memory and rule checks that survive trims.** **Team Turducken (11, 51.92; public 5th)** is seven people (Son Pham, Mark Barney, Keith Tyser, NT, ngyzly, Slow∞Loop, Ronen Dunlea) around Franzen's notebook and Tufa's harness ([writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken)).  On a level's first turn it writes what "solved" looks like into a per-game `notes` text the harness keeps outside the conversation; `run_checked([(move, expect), ...])` stops at the first move that does not do what the model predicted, and `check_rule(rule)` tests a candidate rule against every recorded move of the level. After 120k tokens on one level without a clear, the model writes a handover of at most 400 words and continues with a fresh conversation on the same board ("fresh eyes", at most three times). Only three harness changes moved Kaggle: the notes memory (+8.8), a 140k window with temperature 0.5 (+5.4) and showing notes as head plus tail (+1.7); offline evaluation liked 12 ideas and Kaggle agreed with 3. After their 56.02 public, every faster build scored lower: "We didn't notice when token quality started to matter." **復活の混テキスト (20, 46.36)** ran Franzen's notebook (byte-identical 26.11) after their own agent peaked at 7.55 ([writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/15th-public-tokens-are-progress-serving-enginee)). In click-only games the model must write a function predicting what each action changes, and may plan with it only once it explains every recorded transition, a lightweight version of Tufa's tested emulator. A stuck level is RESET after 30 steps with no board change. Their most original idea is **post-WIN banking**: after a game is won, the harness resets the same environment and replays only the sequences that cleared each level, with no model calls, then once more with loops cut out; since a game's best play counts, cleaner replays can only add (local 48.3 to 59.3; Kaggle credit unknown).

**Own harnesses visible only in notebooks.** **Michael Poluektov (12, 50.69)** has no writeup, but his [public notebook](https://www.kaggle.com/code/michaelpoluektov/18th-place-harness) is a Pydantic-AI harness whose scheduler ranks games by the summed log-probability of tokens generated since the last cleared level, with notes that can hold images and a `handoff(prompt)` at fixed fractions of the window; forum comments add about 1,400 tok/s decode on an int4 KV cache. **Majkel1337 (14, 50.05)** published only an ARC-AGI-2 writeup, which says nine of its vLLM patches (an integer KV cache, faster router top-k kernels) were "ported from my ARC-AGI-3 patch set"; his [ARC-AGI-3 notebook](https://www.kaggle.com/code/majkel1337/arcagi3-submission) runs his own harness on a mixed NVFP4/FP8 model.

**Foundations, no final writeup.** **Md Boktiar Mahbub Murad (15, 48.66)** placed 3rd in Milestone 1 with a Gemma 4 31B reflection agent ([notebook](https://www.kaggle.com/code/mbmmurad/arc-agi-3-lb-0-86-3rd-place-candidate-milestone), 0.86 public then); nothing describes his final entry. **The ARChitects (18, 47.23)** published no final writeup, but Daniel Franzen's public Milestone-2 solution is the foundation of most of this table: Tufa's Duck loop on Flash-Next with a 128K context trimmed in large blocks so cached prefixes stay reusable (93.43% prompt reuse), UNDO and animation frames exposed, model-written functions that persist, and a priority scheduler fitted on 725 level attempts. It won Milestone 2 at 27.89 and an honourable mention as the paper [Efficient Long Context for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/efficient-long-context-for-arc-agi-3).

**Nothing public.** tascj (13, 50.35), 15세 인생 최대의 점수 끌어치기 (16, 48.63), yktori (17, 48.08) and ARCane (19, 46.77): no writeup, notebook or repository describing an ARC-AGI-3 method found.

## 6. Every other ARC-AGI-3 writeup, one sentence each

Sixteen more writeups, grouped by what they changed. Ranks are private; several titles quote a public rank instead.

**Faster engine under the public agent.** Lam Dang (31, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/more-tokens-from-public-nb-to-lb-161th-missed-4)) kept Franzen's agent unchanged and only sped up the engine (REAP to 320 experts, 24 concurrent games, a tuned draft), raising public from about 26 to 33.68. 大阪公立大学 & Maciej & Natalia (32, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/19th-public-lb-place-writeup)) served up to 48 games at about 1,480 tok/s on 360 NVFP4 experts with a 4-bit KV cache and a priority formula. Tong Hui Kang (38, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-41-cache-eviction-and-fp4-kv-cache)) used KV eviction and an FP4 cache with no draft model, about 1,300 tok/s over 64 slots. Cakpo Vital (46, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/46th-place-solution-fixing-the-plumbing-beat)) found two prefix-cache bugs (one stripping blank lines caused 48.9% cache misses) and fixing them beat six prompt rewrites. Pandora (2125, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/33-39-and-a-bag-of-scars-maxreq-tests-the-0-00-t)) gained 1.80 public by raising concurrent requests from 10 to 14 and saw REAP to 448 experts fail three times. Viswa262003 (1342, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-solution)) ran the Duck with an MTP drafter; its claims (93.07% on 9 games, a "3.8B" model) do not match the track. Narenthira Balaji (266, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/building-an-adaptive-agent-for-interactive-reasoni)) describes the standard stack (W4A16 model, drafter, FP8 KV, no-op and death-state guards, UNDO, 10 active streams) at 35.02 private.

**Guards, supervisors and governors on the harness.** Pls hire me (66, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/safe-guards-verified-solvers-arc-agi-3)) fixed a no-op guard that wrongly blocked UNDO and animated actions, added far-indicator detection and an exact GF(2) toggle solver, and saw two draws of one notebook land 4.00 private points apart (37.98 and 33.98). Adil Shamim (95, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/think-about-agi)) tested an action-prefix verifier that did not beat checking after every action. Raviksh Singh Dikola (726, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/avo-style-supervisor-and-memory-for-the-duck-harne)) added lineage memory and a stagnation supervisor that lowered public from 29.52 to 25.62. Shehab Anwer (1623, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/ARCAID-ARC-AGI-Instructive-Datafication)) found a symbolic screen view undetectable in paired trials (−4.9, p = 0.108) and a probe-first spend governor modestly helpful (+4.9). Tsitsino Dzotsenidze (2362, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/recovery-task-progress-and-execution-evidence-in)) found recovery interventions slightly hurt (3.32 off versus 2.61 on).

**Scheduling and selection.** arc-needs-to-be-agi (355, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-agent-d-slot-priority-engine-rerun-su)) grafted public harnesses with a slot-priority allocator and fail-closed pre-submit gates, then redrew one config for max-of-N selection (best public 35.53).

**Without a language model.** InSociEUP (2087, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/carrying-state-forward-on-arc-agi-3-with-and-with)) submitted Franzen's base but ran a separate LLM-free graph explorer in which wiping within-level memory cut levels cleared from 62 to 21. Дворкин Евгений Владимирович (1768, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/solution-writeup-172rd-place-nov-3-2026)) combined public notebooks (33.59 public) and then added CPU exploration heuristics that scored lower (25.39).

**Off-topic.** Adrien Thomas (3638, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/lattice-law)) describes no ARC method.

**Forum threads that read like writeups.** Thirteen forum threads describe a solution or a measurement. Fields' [public 1st place overview](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755795) is the early version of its writeup; [Where the Points Go](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/756672) (33.39) studies where an agent spends tokens; the [Milestone-2 winners compared](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744792) lists Franzen 27.89, lordhansolo 23.84 and sirikilohit 22.53. Five measure noise: a [Franzen fork](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/757011) with 8-point swings, [public versus private](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/765116) (17 of the public top 20 stayed top 20), [29 reruns of one notebook](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/765076) (22.29 to 33.38, nine zeros), [offline per-game SD of 24.0](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/750885) and [controlled harness tests](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743723) with bimodal per-game outcomes. The rest are engineering notes: a [90-minute server wait](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/753489) (26.16), a [parallel PLE row copy](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/754206) that starts play at 10 minutes, the [TAAF-anim writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/734369) behind Franzen's animation feature, a [perception-augmented Duck](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743060) (1.43), [STaR LoRA datasets](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/739047) and a negative [JEPA world model](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755210).

## 7. The relay: one harness lineage under almost everyone

![The ARC-AGI-3 harness lineage from Tufa's Duck through Franzen's Milestone-2 notebook to most top-20 teams](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-12.webp)

The techniques below only make sense against the common base. Tufa's Duck (the model plays by writing Python, actions are a function call, the board arrives as an image) won Milestone 1 and was open-sourced. Franzen's Milestone-2 notebook then solved the problem everyone had next, long games on one GPU: trim the context in one large block (keeping about 57K tokens) so the next many requests reuse one cached prefix, keep the model's own reasoning in history ("a large regression" without it), admit only 10 games at a time, and rank waiting games by a fitted mix of expected score and solve probability. His ablation on the 25 public games shows what mattered: cutting the context from 128K to 64K dropped the score from 46.49 to 27.75, while removing animation (45.13), UNDO (45.82) or the scheduler (46.21) each cost little. One line in it is worth quoting next to Tufa's result: "turning off the original text-based world model mechanism worked best." The winner's main idea was something the base had removed.

## 8. Techniques across the field

### Executable world models: when an emulator pays

![What a world model was worth: Tufa's ablations against its optional emulator, and OPINE-World without its exploration layer](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-13.webp)

Three teams gave the model explicit support for writing a model of the game, and their results only look contradictory. Tufa's optional `world_model.py` with checked moves and auto-BFS is worth 2.7 points over none and 3.5 over making it mandatory. The last dance tried three designs (a population of evolved models, a maintained state program, a code model with a planner) and found that they fit the transitions and cleared no more levels. Franzen switched off a text world model because it hurt. The 3rd-place paper, [OPINE-World](https://arxiv.org/abs/2607.01531), explains the pattern: it keeps a natural-language and a Python model of each game and revises them on counterexamples, and removing the layer that steers exploration toward unexplained transitions cost 20.24 points (126 instead of 176 of 183 levels with GPT-5.5). A world model is a verifier; it pays only when something uses it, either to stop a bad batch (Tufa's per-move check), to plan inside it (Tufa's BFS) or to aim exploration (OPINE's entropy). A model that merely fits history adds tokens and nothing else, which is what the last dance and Franzen measured.

Two details made Tufa's version work: the wildcard −1 lets a *partial* emulator stay exactly testable, and `Unknown` lets it say "I have not seen this" instead of guessing. The general idea is [model-based RL](/blog/machine-learning/reinforcement-learning/model-based-rl-learning-world-models) with the model written as code by the agent; the closest RL relative is [Dyna-style planning with a learned model](/blog/machine-learning/reinforcement-learning/dyna-q-and-planning-with-a-model), and [MuZero](/blog/machine-learning/reinforcement-learning/muzero-mastering-games-without-rules) is the version where the model is learned in latent space instead. The honourable mention [How Many Exposures Does a World Model Need?](https://storage.googleapis.com/kaggle-forum-message-attachments/3539657/54284/WARC_paper_track_2026.pdf) tried that neural route, a 35M-parameter transformer predicting the next frame and updated after every transition, and scored on mechanics rather than on the leaderboard.

### Exploration: scripted probes, BFS over states, curiosity

![Illustrative click game: one candidate click per same-colour region instead of 4,096 cells, with BFS toward a win or an Unknown boundary](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-14.webp)

Exploration costs actions, and actions cost score, so every strong team turned exploration into something cheaper. **Abstraction of the action space** came first: a click game has 4,096 cells, but Tufa's BFS tries one click per connected same-colour region, Fields' click report tells the agent which region it hit, and the RL papers converged on the same trick (one paper's region-click abstraction raised a random agent from 0.07 to 0.43). **Directed probing** came second: Tufa's BFS targets the nearest `Unknown` move; Turducken asks the model to state what "solved" looks like before acting; artificialagencylab told the model early actions are cheap. **Count-based curiosity**, the classic RL answer ([intrinsic motivation](/blog/machine-learning/reinforcement-learning/intrinsic-motivation-curiosity-driven-rl)), shows up only in the paper track: PPO with a novelty bonus ([Wits Project PPO Submission](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/wits-project-ppo-submission)) made level 1 of ls20 reliable and never completed level 2.

Graph explorers without a language model (hash each frame, BFS over the transition graph, replay paths) were the most common paper-track design and scored well under 1 point: a training-free [frame-graph explorer](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/frame-graph-exploration-a-training-free-baseline) 0.26 public, a [scripted mechanic-discovery explorer](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/probe-before-you-prompt-scripted-mechanic-discove) 0.4042. The reason is the one [the exploration-exploitation post](/blog/machine-learning/reinforcement-learning/exploration-vs-exploitation-the-core-tension) makes in general: undirected coverage scales with the state space, far beyond a human-sized action budget. BFS became decisive only inside a model the agent had written, where exploring is free.

### LLM planner versus search versus online RL

![ARC-AGI-3 scores on a log scale: online DQN and PPO near 0.1, graph explorers near 0.2, LLM agents at 27.89 and 72.56](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-15.webp)

The track ran a clean three-way experiment. About twenty paper-track entries trained online [DQN](/blog/machine-learning/reinforcement-learning/deep-q-networks-dqn) or [PPO](/blog/machine-learning/reinforcement-learning/proximal-policy-optimization-ppo) agents inside each game. Their reported scores: DQN 0.05 and PPO 0.10 public ([Implementing and Evaluating DQN and PPO](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/ARC3-DQN-PPO)), DQN with object-centred clicks 0.17 ([Double DQN and h-DQN](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793001273453)), and in [Learning Within One Game](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/learning-within-one-game-dqn-and-ppo-on-arc-agi-3) online DQN and PPO under a 1,000-action budget matched random play (0.17). An R-max planner on an exact learned transition graph ([Plan, Don't Learn](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792918041748)) scored 0.17 against 0.05 for its DQN. In one matched pilot, random play beat both on held-out games ([0.7255 versus 0.3175 for DQN and 0 for PPO](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/online-reinforcement-learning-for-arc-agi-3-a-mat), local). And [Where ARC-AGI-3 Agents Stall](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/where-arc-agi-3-agents-stall-from-dqn-to-a-pretra) gave up on DQN and PPO and submitted Franzen's agent at 29.15.

The gap is two orders of magnitude, and it is not about tuning. A within-game learner sees a few hundred transitions per level and a single sparse reward at the end, the [credit assignment problem](/blog/machine-learning/reinforcement-learning/the-credit-assignment-problem) at its worst, while a pretrained language model brings priors about walls, keys, gravity, switches and goals that turn "a block moved when I pressed ACTION1" into a hypothesis after one transition. RL on the language model itself failed for a different reason, documented three ways: Tufa found "little signal for RL to reward" because actions from one state have nearly the same chance of winning; Fields found RL on single levels taught the agent to think less and act more (tokens per action 1,542 to 612 to 747, full games −11 to −20); NVARC3, Turducken and artificialagencylab found no checkpoint that beat the base on unseen games. [GRPO](/blog/machine-learning/reinforcement-learning/grpo-group-relative-policy-optimization) works when the reward distinguishes good reasoning from bad; on ARC-AGI-3 a rollout "can generate hundreds of thousands of tokens before receiving a single scalar reward" (Fields).

### Memory carried between levels

![Memory ablations from four sources, each in its own units](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-16.webp)

Memory was the most reliable lever after throughput, and every source agrees in direction. InSociEUP's LLM-free explorer cleared 62 levels with its within-level memory and 21 without. Franzen's 128K context beat 64K by 18.74 points. Turducken's notes memory, kept by the harness outside the conversation, was their biggest Kaggle gain (+8.8), and NVARC3 called level notes "the only prompt change that gave a clear gain." The forms differ: files the model writes (Tufa, Fields), notes the harness re-injects after every trim (Turducken, NVARC3, xz, 復活), or a long context (All your GPU at 253,952 tokens).

Two cautions came with it. Summaries can carry errors forward: Fields' compaction at every cleared level scored 32.08 against 36.20 because "wrong rules were carried forward through the summaries," and the last dance found about a third of model-written summaries unusable. And what should carry between levels is mechanics, not trajectories: "Levels of one game share their mechanics, not their trajectory" (Tufa). That is why Tufa kept files and the emulator across levels but reset the Python namespace and history, and why its new-level prompt says to retest old assumptions. The paper-track 1st prize, [PRO-LONG](https://arxiv.org/abs/2607.20064), pushes the same idea to its limit: append every action and board to one log, let the agent grep and run Python over it, and the same coding agents gained 18.0 points on average.

### Action efficiency against the token budget

![Effects of telling the model about costs: action-saving prompts hurt, thinking-saving prompts helped](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-17.webp)

RHAE pays for actions, the clock pays for tokens, and the teams that won treated tokens as the scarcer of the two. The evidence from prompts is consistent once you read it this way. Asking for fewer actions hurts (the last dance: 22% fewer actions, fewer levels), pricing actions quadratically in the prompt cut actions 42% and left the agent at 1.63 ([Actions Are the Price](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1787229405587)), while telling the model that thinking is the scarce resource helped (artificialagencylab +9.82). Tufa's statement names both costs and adds "winning with many actions is better than not winning at all"; removing it cost 1.9.

![Reported throughput against private score for seven top-20 teams; definitions differ by team](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-18.webp)

Tokens per hour is the other half, and the scatter above shows it is necessary but not sufficient. Throughput separates the field broadly, yet NVARC3 and Turducken served as fast as Fields and scored 12 to 19 points lower; the token has to be good (exact, from a well-repaired model) and spent in a harness that turns it into levels. 復活の混テキスト's rule writes the product out: expected levels equal tokens delivered per game times levels per token. Every team improved the first factor; the top two improved the second. The [big models in small GPUs](/blog/machine-learning/learn-from-kaggle/kaggle-llm-fitting-big-models-in-small-gpus) and [test-time compute](/blog/machine-learning/learn-from-kaggle/kaggle-llm-test-time-compute-playbook) posts cover both factors in general.

### Technique matrix

![Technique matrix: nine teams by sixteen techniques, filled, empty or unknown, with counts](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-19.webp)

Nine teams are documented well enough to fill a row: the six top-6 writeups, artificialagencylab (rank 10, from its repository and paper), Turducken and 復活の混テキスト. The figure marks each cell used in the final entry, not used or reported negative, or not stated, and counts each row from its cells.

Read down the last column. Two rows are unanimous (the base model and a 4-bit or lower KV cache) and two more are filled 8 of 9 times (drafters tuned on game traffic, notes that survive trims): those are table stakes. The rows that separate the top two from the rest are rarer: a harness-checked emulator with search (Tufa alone), distillation repair of a deeply compressed model (the top three only), and a workspace agent with all 110 games live (Fields alone). RL in the final weights appears once, as a late swap that measured within noise.

## 9. What did not work

- **Reinforcement learning on the language model.** Tufa (PPO, DPPO and GRPO all within noise; an RL-trained 27B scored 4.05 on Kaggle against about 10.5 untrained), Fields (single levels taught the agent to think less and act more; the shipped checkpoint within noise), NVARC3 (no checkpoint beat the distilled model), Turducken (burst, branching and tree rollouts, evolution strategies, GRPO adapters), artificialagencylab (GSPO cut tokens 4.7 times on trained levels, nothing on unseen games).
- **Reinforcement learning as the agent.** Online DQN and PPO in the paper track scored 0.05 to 0.17 and lost to random play in one matched pilot.
- **World models nobody uses.** Mandatory emulators (Tufa −3.5), maintained world models (the last dance, no extra levels), a text world model (Franzen, switched off).
- **Lossy speed.** Relaxed draft acceptance (Turducken 41.97 to 38.45 public), 3-bit experts without repair (66.2 to 58.7 offline), int8 recurrent state (Zatravkin, about three times more replies ending inside reasoning), reusing finished games' KV (NVARC3, −7). "After 56.02, every faster build scored lower" (Turducken).
- **Restarts and resets.** xz's hard restart at 200K tokens (−4.7); Fields' compaction at every clear (36.20 to 32.08); dropping reasoning history (復活, about three times the tokens per action).
- **Supervisors and reviewers.** Fields' reviewer (81.23 versus 82.85 without), a stagnation supervisor (Raviksh Singh Dikola, 29.52 to 25.62), recovery interventions (Tsitsino Dzotsenidze), about 20 stuck-level aids (artificialagencylab).
- **Advice in the prompt.** Method advice and dashboards (the last dance), prompt tuning beyond notes (NVARC3), offline-positive ideas (Turducken: Kaggle agreed with 3 of 12).
- **UNDO as a cure.** Offering it gave Tufa nothing; Franzen kept it because it was cheap and used on some games (su15), and his ablation priced it at 0.67 points.

## 10. Why the 100% prize stayed unclaimed

![Scores in different settings: the Kaggle winner, the last dance with and without written rules, OPINE-World, and GPT-6.2 Astra](/imgs/blogs/kaggle-arc-agi-3-2026-solutions-20.webp)

The USD 700k grand prize needed 100%: every level of every one of the 55 private games cleared at no worse than human efficiency, by an open agent on one GPU in nine hours. Three gaps stood in the way, and the year's evidence locates each.

**Discovering the rules.** The last dance's oracle test is the cleanest diagnosis: with written rules and per-level hints their agent scored 85.7 on public games, without them 64.4. The honourable mention [The Idea Gap](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-idea-gap-why-open-llm-agents-fail-new-env) found the same from replayed failures: from 157 clean level starts, Franzen's agent cleared 90 unchanged, 116 when told the level's key idea, and 76 with ideas it wrote itself. The bottleneck is the idea, not the execution.

**Model strength per token.** Frontier models with large budgets do far better in the same games. On ARC Prize's [leaderboard](https://arcprize.org/leaderboard), GPT-6.2 Astra scores 70.3 in the standard setting and 100.0 with a provider adapter that carries reasoning state between moves; OPINE-World with GPT-5.5 cleared 176 of 183 public levels. On Kaggle the model is a pruned, 3 to 4-bit open model sharing one GPU across 110 games, roughly a million tokens each, and OPINE-World's own Kaggle port never finished a run.

**Variance.** Even a perfect agent would face noise: identical code moved 5.94 public points for Fields and up to 8 for NVARC3, and level completion is binary, so one game missed at level 5 costs more than a dozen inefficiencies elsewhere. ARC Prize's commentary called 2026 the year of symbolic modelling, "more and more, AI learning activity is happening outside of the weights," and the winning agent is exactly that: an open model writing and testing its own emulator. Closing the remaining gap looks like a better model plus more of that, not a different paradigm.

## 11. Lessons that transfer

1. **Give the agent a verifier it can write.** An emulator that must replay history exactly, checked on every real move, turns hypotheses into tested facts and lets search run without spending actions (Tufa).
2. **Make the emulator earn its place.** Optional beat mandatory and beat absent; a model that only fits history adds tokens (Tufa, the last dance, Franzen, OPINE-World).
3. **Memory goes outside the context.** Notes, files and level documents that survive every trim were the most reliable harness gain (Turducken +8.8, NVARC3, Fields).
4. **Carry mechanics between levels, not trajectories.** Keep the rules and the code; reset the history and retest old assumptions (Tufa).
5. **Price thinking, not actions.** Clearing a level at twice the human's actions beats not clearing it; tell the model so (artificialagencylab, Tufa, the last dance).
6. **Only exact speed counts.** Every speed-up that changed the output distribution eventually lost score (NVARC3, Zatravkin, Turducken).
7. **Abstract the action space before you explore it.** One click per region, one probe per unknown effect (Tufa, Fields, the RL papers).
8. **Measure with repeated paired local runs.** Public scores ranked late submissions with a Spearman correlation of 0.19 (Fields); offline estimates ran 10 to 20 points above the leaderboard (xz, NVARC3).

**If you enter a competition like this:** start from the strongest open model and the best public harness, measure tokens per hour and levels per token separately, give the agent notes and an optional testable emulator, abstract the action space, and keep a rerun budget before believing any delta.

## References

### Competition

- [ARC Prize 2026: ARC-AGI-3 competition (Kaggle)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3)
- [Kaggle data page (actions, scoring text, 110 hidden games)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/data)
- [Kaggle leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)
- [ARC-AGI-3 game schema](https://docs.arcprize.org/game-schema)
- [ARC-AGI-3 actions reference](https://docs.arcprize.org/actions)
- [RHAE scoring methodology](https://docs.arcprize.org/methodology)
- [Competition mode](https://docs.arcprize.org/toolkit/competition_mode)
- [ARC-AGI-3 technical report (ARC Prize)](https://arcprize.org/media/ARC_AGI_3_Technical_Report.pdf)
- [ARC Prize 2026 results analysis](https://arcprize.org/blog/arc-prize-2026-results-analysis)
- [ARC Prize leaderboard](https://arcprize.org/leaderboard)

### Writeups by rank

- [1 Tufa Labs: General approaches now beat domain-specific tricks](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks)
- [2 Yi-Chia Chen @ Fields Model: ARC-AGI-3 2nd place solution](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-2nd-place-solution)
- [2 Fields Model: public 1st place quick overview (forum)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755795)
- [3 NVARC3: ARC-AGI-3 NVIDIA team solution](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-nvidia-team-solution)
- [4 xz: The Price of a Faster Token](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-4th)
- [5 Grigoriy Zatravkin & co: Let the model tell you where to look](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t)
- [6 the last dance: short overview](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-7-short-overview)
- [10 artificialagencylab.com: ARC-3 solutions transfer to ARC-2 (ARC-AGI-2 writeup)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-3-solutions-transfer-to-arc-2)
- [10 artificialagencylab.com: paper-track writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794223587894)
- [11 Team Turducken: Stuffing the Turducken](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken)
- [20 復活の混テキスト: Tokens are progress](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/15th-public-tokens-are-progress-serving-enginee)
- [31 Lam Dang: More tokens!](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/more-tokens-from-public-nb-to-lb-161th-missed-4)
- [32 大阪公立大学 & Maciej & Natalia: 19th public LB place](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/19th-public-lb-place-writeup)
- [38 Tong Hui Kang: Cache eviction and fp4 KV cache](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-41-cache-eviction-and-fp4-kv-cache)
- [46 Cakpo Vital: Fixing the plumbing beat every prompt idea](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/46th-place-solution-fixing-the-plumbing-beat)
- [66 Pls hire me: Safe guards, verified solvers and deadline runtime](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/safe-guards-verified-solvers-arc-agi-3)
- [95 Adil Shamim: Think About AGI](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/think-about-agi)
- [266 Narenthira Balaji: Building an adaptive agent for interactive reasoning](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/building-an-adaptive-agent-for-interactive-reasoni)
- [355 arc-needs-to-be-agi: slot-priority engine](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-agent-d-slot-priority-engine-rerun-su)
- [726 Raviksh Singh Dikola: AVO-style supervisor and memory](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/avo-style-supervisor-and-memory-for-the-duck-harne)
- [1342 Viswa262003: Flash-Next + speculative decoding](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-solution)
- [1623 Shehab Anwer: ARCAID 2026](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/ARCAID-ARC-AGI-Instructive-Datafication)
- [1768 Дворкин Евгений Владимирович: solution writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/solution-writeup-172rd-place-nov-3-2026)
- [2087 InSociEUP: Carrying state forward](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/carrying-state-forward-on-arc-agi-3-with-and-with)
- [2125 Pandora: 33.39 and a bag of scars](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/33-39-and-a-bag-of-scars-maxreq-tests-the-0-00-t)
- [2362 Tsitsino Dzotsenidze: Recovery, task progress and execution evidence](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/recovery-task-progress-and-execution-evidence-in)
- [3638 Adrien Thomas: Lattice law](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/lattice-law)

### Forum threads

- [Rank 7 team: progress post (August)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/732854)
- [Rank 7 team: keeping games alive with RESET](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/753843)
- [Where the Points Go](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/756672)
- [Franzen fork at about 280th](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/757011)
- [Public versus private comparison](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/765116)
- [29 reruns of one notebook](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/765076)
- [Offline noise of the Franzen agent](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/750885)
- [Stock Franzen notebook with a 90-minute wait](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/753489)
- [Milestone-2 winners compared](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/744792)
- [Controlled harness tests](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743723)
- [Parallel PLE row copy](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/754206)
- [TAAF-anim writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/734369)
- [Perception-augmented Duck](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/743060)
- [STaR LoRA trajectory datasets](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/739047)
- [JEPA world model (negative)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/755210)

### Code

- [Tufa Labs supplement (seal harness, ablations, RL)](https://tufalabs.github.io/arc-writeups/supplementary/overview.html)
- [Tufa Labs code](https://github.com/Tufalabs/arc-prize-2026)
- [Fields Model technical report (Chen and Frieder)](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/paper.pdf)
- [Fields Model code: ARC-Forge-2026](https://github.com/ycchen-tw/ARC-Forge-2026)
- [xz code](https://github.com/xz259/arc-prize-2026-solutions)
- [Zatravkin & co: pathbreaker-arc-agi-3](https://github.com/gzatravkin/pathbreaker-arc-agi-3)
- [artificialagencylab: arc-agi-aal](https://github.com/ricsinaruto/arc-agi-aal)
- [Daniel Franzen: Milestone-2 solution writeup](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md)
- [All your GPU are belong to us: final notebook](https://www.kaggle.com/code/dipamc77/arc-agi-3-hsplay4-s55-mg5c-25g2p-10m)
- [Michael Poluektov: harness notebook](https://www.kaggle.com/code/michaelpoluektov/18th-place-harness)
- [Majkel1337: ARC-AGI-3 submission notebook](https://www.kaggle.com/code/majkel1337/arcagi3-submission)
- [Md Boktiar Mahbub Murad: Milestone-1 notebook](https://www.kaggle.com/code/mbmmurad/arc-agi-3-lb-0-86-3rd-place-candidate-milestone)

### Papers and other sources

- [PRO-LONG: Programmatic Memory Enables Long-Horizon Reasoning (paper track 1st)](https://arxiv.org/abs/2607.20064)
- [OPINE-World (paper track 3rd)](https://arxiv.org/abs/2607.01531)
- [Franzen: Efficient Long Context for ARC-AGI-3 (honourable mention)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/efficient-long-context-for-arc-agi-3)
- [How Many Exposures Does a World Model Need? (honourable mention)](https://storage.googleapis.com/kaggle-forum-message-attachments/3539657/54284/WARC_paper_track_2026.pdf)
- [The Idea Gap (honourable mention)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-idea-gap-why-open-llm-agents-fail-new-env)
- [Implementing and Evaluating DQN and PPO for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/ARC3-DQN-PPO)
- [Double DQN and h-DQN with object clicks](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793001273453)
- [Learning Within One Game: DQN and PPO under a fixed action budget](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/learning-within-one-game-dqn-and-ppo-on-arc-agi-3)
- [Plan, Don't Learn: exact-graph exploration](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792918041748)
- [Online RL for ARC-AGI-3: a matched pilot study](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/online-reinforcement-learning-for-arc-agi-3-a-mat)
- [Where ARC-AGI-3 Agents Stall](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/where-arc-agi-3-agents-stall-from-dqn-to-a-pretra)
- [Wits Project PPO submission](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/wits-project-ppo-submission)
- [Frame-graph exploration baseline](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/frame-graph-exploration-a-training-free-baseline)
- [Probe Before You Prompt](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/probe-before-you-prompt-scripted-mechanic-discove)
- [Actions Are the Price](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1787229405587)
- [REAP expert pruning](https://arxiv.org/abs/2510.13999)
- [MDL for ARC (Ferré)](https://arxiv.org/abs/2311.00545)

