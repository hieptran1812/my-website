---
title: "ARC Prize 2026: how ARC-AGI-2 went from 24% to 91% in a year, and what won ARC-AGI-3"
date: "2026-12-05"
publishDate: "2026-12-05"
description: "Three Kaggle competitions, one open model. Every top-10 writeup of ARC Prize 2026 taken apart: the coding agents, the 2-bit to 4-bit model surgery that fit a frontier MoE on four L4s, the game agents that write their own emulators, plus every other scored-track writeup, an in-depth read of all 11 paper awards, and a linked index of all 706 paper-track writeups."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "arc-prize", "arc-agi", "coding-agents", "quantization", "expert-pruning", "speculative-decoding", "agents", "abstract-reasoning"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 241
---

> **TL;DR.** ARC Prize 2026 ran three Kaggle competitions: ARC-AGI-2 (the 2025 grid puzzles again, four L4 GPUs, 12 hours), ARC-AGI-3 (turn-based games with no instructions, one RTX PRO 6000, 9 hours) and a paper track. The winning ARC-AGI-2 score went from 24.03% in 2025 to **91.25%** (Yi-Chia Chen @ Fields Model), and four teams crossed the 85% Grand Prize line. Tufa Labs won ARC-AGI-3 with **72.56%**; the 100% prize stayed unclaimed. Nearly every top team ran one open model, Qwen3.8-Flash-Next, as a Python coding agent. **Decisive lever: model fit plus test-time compute.** Winners cut a huge mixture-of-experts model until it fit, then served it fast enough to spend more tokens per task. **The one lesson:** once a strong general model exists, the contest becomes tokens per hour, and the harness should get out of its way.

![Winning private scores across three ARC Prize years: ARC-AGI-2 went from 24.03 in 2025 to 91.25 in 2026, with the 3rd and 10th places following](/imgs/blogs/kaggle-arc-prize-2026-solutions-3.webp)

The chart above is the mental model for this post. In [ARC Prize 2024](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2024-solutions) the ARChitects won ARC-AGI-1 with 53.5% by fine-tuning a small model on each puzzle at test time. In [ARC Prize 2025](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions) the harder ARC-AGI-2 cut the winning score to 24.03%, and the podium was the three teams that pretrained their own model on synthetic puzzles. In 2026 the same benchmark on the same compute was won at 91.25%, and 10th place scored 82.36%, more than three times last year's winner. Test-time training appears in one of 16 top-20 ARC-AGI-2 writeups. The [series playbook](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-playbook) predicted last year's recipe would be the floor; it was not even on the board.

**Coverage.** I found 68 solution writeups on the two scored tracks (44 on ARC-AGI-2, 24 on ARC-AGI-3) and 705 paper-track writeups. All 68 are covered: the top 10 of each track in depth, everyone else in one sentence. Section 10 covers the paper track: its rubric, each of the 11 papers ARC Prize recognised in depth, and the other 695 by approach family; the appendix links all 706.

## 1. The task in 60 seconds

![An illustrative toy ARC-AGI-2 task: two demonstration pairs, a test input, and two attempts where only an exact grid scores, with the 4x L4, 12-hour budget card](/imgs/blogs/kaggle-arc-prize-2026-solutions-1.webp)

**ARC-AGI-2** is unchanged from 2025: a few input and output grids (up to 30 by 30, 10 colours), one or more test inputs, and you produce each test output exactly in at most two attempts. Four L4 GPUs (96 GB), 12 hours, no internet, one submission a day; about 240 hidden tasks, 120 on the private board. The figure's rule is an illustrative toy.

![An illustrative toy ARC-AGI-3 game: three frames of a grid world, the actions taken, and the per-level efficiency score worked for three agents against a 20-action human](/imgs/blogs/kaggle-arc-prize-2026-solutions-2.webp)

**ARC-AGI-3** is new on Kaggle. The agent receives frames of a hand-made game (a grid up to 64 by 64, 16 colours) and sends one of seven numbered actions (including a click at coordinates) or RESET. Nobody says what the actions do or what winning means. 110 hidden games with several levels each run within 9 hours on one RTX PRO 6000 (96 GB). Reasoning tokens are free for the score but burn the clock.

The **paper track** asked for a 1,500-word writeup documenting an entry to either track. ARC Prize counted 708 submissions, up from 90.

Money: ARC-AGI-2 paid USD 75k down to 15k for places 1 to 8, a USD 275k Grand Prize for the best open-sourced entry above 85%, and a USD 150k pool shared by every team above 85%. ARC-AGI-3 paid USD 40k, 15k, 10k, 5k and 5k plus USD 75k across two open-source milestones; its USD 700k prize for 100% went unclaimed. Subtracting score prizes from the listed totals, the 85% pool split USD 77.5k, 27.5k, 22.5k and 22.5k, which sums to 150k. Fields Model's listed prizes (USD 427,500 + 15,000 + 2,500) total USD 445,000; ARC Prize says "roughly $450,000."

## 2. The metrics, with worked toy scores

ARC-AGI-2 keeps the 2025 rule: a test output counts only on an exact match by either attempt, and the score is the share of all test outputs solved:

$$
\text{score} = \frac{100}{N}\sum_{j=1}^{N}\mathbb{1}\left[\hat{y}^{(1)}_{j} = y_{j} \;\lor\; \hat{y}^{(2)}_{j} = y_{j}\right]
$$

$N$ is the number of test outputs across all tasks. One private task is about 0.83 points, so ranks 5 to 10 (83.61 down to 82.36) sit within two tasks.

ARC-AGI-3 scores efficiency. With $h$ the human baseline actions for a level and $a$ the agent's:

$$
s_{\text{level}} = \min\left(115,\; 100\left(\frac{h}{a}\right)^{2}\right)
$$

An uncleared level scores 0, levels are weighted by index, and a game is capped at the weighted share of levels actually cleared (so 100 needs the last level). Twice a human's actions earns a quarter of the credit:

```python
# Illustrative toy, not any team's code: ARC-AGI-3 style efficiency scoring.
# Per level: min(115, 100 * (human_actions / agent_actions)^2); an unsolved level scores 0.
# Game: levels weighted by their index, capped at the weighted share of levels cleared.

def level_score(human_actions, agent_actions):
    if agent_actions is None:          # level never cleared
        return 0.0
    return min(115.0, 100.0 * (human_actions / agent_actions) ** 2)

def game_score(human, agent):
    weights = range(1, len(human) + 1)
    total = sum(w * level_score(h, a) for w, h, a in zip(weights, human, agent))
    cap = 100.0 * sum(w for w, a in zip(weights, agent) if a is not None) / sum(weights)
    return min(cap, total / sum(weights))

human = [10, 20, 30]                   # human baseline actions per level
runs = {
    "human pace":         [10, 20, 30],
    "slow on level 2":    [10, 40, 25],
    "stuck on level 3":   [10, 20, None],
    "twice as many acts": [20, 40, 60],
}
for name, agent in runs.items():
    per_level = [round(level_score(h, a), 1) for h, a in zip(human, agent)]
    print(f"{name:20s} levels={per_level} game={game_score(human, agent):.1f}")
```

```console
human pace           levels=[100.0, 100.0, 100.0] game=100.0
slow on level 2      levels=[100.0, 25.0, 115.0] game=82.5
stuck on level 3     levels=[100.0, 100.0, 0.0] game=50.0
twice as many acts   levels=[25.0, 25.0, 25.0] game=25.0
```

Getting stuck on the last level costs half the game, because later levels weigh more. That is why ARC-AGI-3 teams obsessed over memory: levels are often lost to an agent that forgot what it learned two levels ago.

## 3. What changed: a general model arrived

The 2025 podium pretrained small specialists because reasoning models and code generation were "too slow" for the Kaggle box (CPMP of NVARC). In 2026 open mixture-of-experts models got good enough at writing and checking Python that, compressed hard, they fit. In mid-October Anil Thomas noticed a flood of 55+ public scores and suspected a Python-REPL harness around a new Qwen model. By the deadline, 13 of 16 top-20 ARC-AGI-2 writeups and all 8 top-20 ARC-AGI-3 writeups shipped Qwen3.8-Flash-Next, a hybrid MoE with 512 routed experts per layer, linear-attention layers and a very large n-gram embedding table.

The binding constraint became memory, not ideas: the model does not fit 96 GB of L4s at 8 bits, and every reasoning token is decoded on PCIe-connected GPUs. okiek's line sums up the year: "accuracy is a function of tokens." The [big-models-in-small-GPUs](/blog/machine-learning/learn-from-kaggle/kaggle-llm-fitting-big-models-in-small-gpus) and [test-time compute](/blog/machine-learning/learn-from-kaggle/kaggle-llm-test-time-compute-playbook) posts cover both levers in general.

## 4. The top-20 scorecards

ARC-AGI-2 (3,543 teams). Ranks 6 and 7 tie at 83.47; the API lists nvbanana first, the ARC Prize table pays _hans as 6th.

| Rank | Team | Private | Public rank (score) | Key idea | Source |
|---|---|---|---|---|---|
| 1 | Yi-Chia Chen @ Fields Model | 91.25 | 2 (87.22) | Two solvers + refiner; INT3, distilled | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-2nd-place-engineering-reasonin) |
| 2 | Tufa Labs | 90.00 | 1 (88.06) | Minimal harness, up to 10 passes | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/general-approaches-now-beat-domain-specific-tricks) |
| 3 | I have an overfitting problem | 87.22 | 10 (77.22) | Training-free, verified-first slots | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/qwen3-8-flash-next-agent-w-bad-luck) |
| 4 | okiek | 85.56 | 15 (75.69) | 1,100 tok/s; RL on quant scales | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solution-scaling-qwen-3-8-flash-next-and-dots-3) |
| 5 | Majkel1337 | 83.61 | 8 (78.89) | Serving patches, notes turn | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/8th-public-place-solution-writeup) |
| 6 | nvbanana | 83.47 | 3 (83.89) | 27B with TTT + Flash-Next blend | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-3rd-place-solution) |
| 7 | _hans | 83.47 | 23 (73.89) | Tokens where verification fails | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/spend-the-next-token-where-verification-cannot-rea) |
| 8 | Ravi Teja Chilakala | 83.19 | 7 (80.56) | 4 attempts, distrust late answers | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/public-7th-make-the-model-fit-multiply-the-attem) |
| 9 | S & M & N & S & Y | 82.50 | 9 (77.36) | Two independent harnesses | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/9th-public-lb-place-writeup) |
| 10 | guoqin gu | 82.36 | 12 (76.39) | Self-distilled INT4, judged traces | [paper-track writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794191757972) |
| 11 | Domdolus Tolus | 81.94 | 4 (83.47) | 2-bit experts, images only | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/Domdolus-Tolus-Solution) |
| 12 | rabbithole | 81.81 | 6 (81.39) | Distilled 27B + RLAIF | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-6th-place-solution) |
| 13 | Datatech Club | 81.39 | 5 (81.81) | DeepSeek at 2.54 bits | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/fit-the-whale-in-running-deepseek-v4-1-flash-on-4) |
| 14 | tascj | 81.11 | 11 (76.81) | Untrained, 110 sessions | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/14th-place-solution) |
| 15 | ArcVN | 80.69 | 20 (74.31) | Codex prompt, no post-training | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/no-post-training-pure-harness-inference-optimis) |
| 16 | この遥かなる旅路に祝福を | 80.00 | 32 (70.14) | ? | none |
| 17 | Youssef Nader | 78.33 | 27 (72.64) | ? | none |
| 18 | 復活の混テキスト | 78.06 | 25 (73.47) | Self-audit risk score | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/test-judge-retry-a-self-auditing-python-agent-f) |
| 19 | Daniel Franzen | 77.64 | 19 (74.72) | ? | none |
| 20 | V \| A \| M | 76.67 | 13 (76.25) | DeepSeek, 128 experts, 2 bits | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/deepseek-v4-1-flash) |

ARC-AGI-3 (4,923 teams):

| Rank | Team | Private | Public rank (score) | Key idea | Source |
|---|---|---|---|---|---|
| 1 | Tufa Labs | 72.56 | 2 (70.24) | Agent writes its own emulator | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks) |
| 2 | Yi-Chia Chen @ Fields Model | 71.16 | 1 (75.56) | Codex workspace agent | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-2nd-place-solution), [report](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf) |
| 3 | NVARC3 | 59.30 | 3 (60.95) | Exact speedups, distilled model | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-nvidia-team-solution) |
| 4 | xz | 56.68 | 4 (58.59) | 4-bit codebook KV, eviction | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-4th) |
| 5 | Grigoriy Zatravkin & co | 55.67 | 6 (54.55) | Live 400 to 512 expert switch | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t) |
| 6 | the last dance | 54.27 | 7 (54.52) | Priority seats, oracle test | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-7-short-overview) |
| 7 | Van-Phuc Huynh & Tran M Tien | 53.99 | 9 (53.12) | ? | none |
| 8 | mtg | 53.22 | 12 (50.37) | ? | none |
| 9 | All your GPU are belong to us | 53.21 | 11 (51.03) | Franzen's stack, p90 memory gate | [notebook](https://www.kaggle.com/code/dipamc77/arc-agi-3-hsplay4-s55-mg5c-25g2p-10m) |
| 10 | artificialagencylab.com | 53.01 | 16 (45.41) | Duck port, pruned 3-bit model | [repo, report](https://github.com/ricsinaruto/arc-agi-aal) |
| 11 | Team Turducken | 51.92 | 5 (56.02) | Notes memory +8.8 | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken) |
| 12 | Michael Poluektov | 50.69 | 18 (43.88) | Own harness, log-probability scheduler | [notebook](https://www.kaggle.com/code/michaelpoluektov/18th-place-harness) |
| 13 | tascj | 50.35 | 29 (39.88) | ? | none |
| 14 | Majkel1337 | 50.05 | 8 (53.96) | Own harness, reused vLLM patches | [notebook](https://www.kaggle.com/code/majkel1337/arcagi3-submission) |
| 15 | Md Boktiar Mahbub Murad | 48.66 | 13 (47.29) | ? (Milestone 1 3rd) | none |
| 16 | 15세 인생 최대의 점수 끌어치기 | 48.63 | 23 (41.38) | ? | none |
| 17 | yktori | 48.08 | 10 (51.04) | ? | none |
| 18 | The ARChitects | 47.23 | 14 (47.19) | ? (Franzen's public agent) | [Milestone-2 code](https://github.com/da-fr/arc-agi-3-solution) |
| 19 | ARCane | 46.77 | 31 (39.32) | ? | none |
| 20 | 復活の混テキスト | 46.36 | 15 (46.82) | Post-WIN banking | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/15th-public-tokens-are-progress-serving-enginee) |

## 5. The top-20 landscape

![Technique matrix drawn from the first 15 ARC-AGI-2 top-20 writeups (before tascj's was added): all 15 used a Python coding agent checked on train pairs, 12 used Qwen3.8-Flash-Next, 14 ran weights at 4 bits or lower, 1 used test-time training](/imgs/blogs/kaggle-arc-prize-2026-solutions-4.webp)

*The matrix covers the 15 writeups available when it was drawn; tascj's, the sixteenth, is counted only in the text below.*

**Table stakes.** Of 16 top-20 ARC-AGI-2 writeups, 15 state a Python coding agent whose program must reproduce every training pair before its answer is trusted (tascj's does not say). Thirteen ship Flash-Next, two cut DeepSeek-V4.1-Flash to 2 to 3 bits, one keeps a Qwen3.8-27B as its only solver. Fifteen run weights at 4 bits or lower, 13 prune experts, 11 use [speculative decoding](/blog/machine-learning/speculative-decoding/speculative-decoding-core-idea-draft-and-verify), and almost all park KV cache in host RAM. Five shipped trained solver weights; one used test-time training.

**What separated the top 4.** Not a secret technique. Fields spent tokens on two independent interpretations plus a refiner, Tufa on up to ten bare passes, rank 3 on a lean training-free agent, okiek on raw speed. They share throughput and independent attempts. Below them, run-to-run noise of 2 to 3 points dominates: rank 11 resubmitted its final notebook five times and read 83.47, 72.36, 74.58, 79.19 and 78.06 public.

**Contradictions.** Distilling the compressed model toward its full-precision self helped ranks 1, 10 and 13 but cost okiek (rank 4) 3.9 to 4.5 points; distilling a different model hurt ranks 2 and 18. Speculative decoding was Tufa's largest single ARC-AGI-3 step, yet on ARC-AGI-2 ranks 9, 11, 18 and 20 ran without it (9 and 18 to save memory).

## 6. ARC-AGI-2: the top 10, solution by solution

**Full analysis:** [ARC Prize 2026 ARC-AGI-2 deep-dive](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-2-2026-solutions) takes every top-20 team apart (16 writeups, 44 on the track) with a figure per team. This section is the summary.

### Rank 1: Yi-Chia Chen @ Fields Model (91.25)

![Fields Model's pipeline for one task: two independent solvers write and test programs in separate workspaces, a refiner inspects both and writes the two attempts](/imgs/blogs/kaggle-arc-prize-2026-solutions-5.webp)

**What.** Per task, two Codex-based solvers in separate workspaces see the grids as numbers and images and write and test Python programs (200k generated tokens each). A refiner then opens both workspaces, can run and edit either program, and may write grids directly. Their summary: "spend computation on different initial interpretations and then let another agent inspect concrete work."

**Why it works on ARC.** Failures are usually a wrong reading of the rule, not a bug. Two independent readings double the chance one is right, and a refiner holding two concrete programs can tell which generalises. Paired local ablations: the second solver added 6.11 points, the refiner 2.92 (4.58 in a confirmation run), a third candidate nothing at 37% more tokens. The team released a 72-page [report](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf), [MIT-0 code](https://github.com/ycchen-tw/ARC-Forge-2026) and the distillation data; the [deep-dive](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-2-2026-solutions) goes through the ablations, including seven conclusions the authors retracted.

**How it fit.** Flash-Next pruned from 512 to 320 experts per layer with a saliency score computed on ARC agent trajectories, INT3 experts with FP8 activations, then distilled back toward the FP8 original on its own trajectories (local pass@1 81.63 to 85.00). A forked SGLang ran 128 sessions at about 1,240 tok/s with an 8-layer drafter accepting about 3.1 tokens per step. RL lowered pass@1 by up to 3.8 points on 513 held-out tasks; the best public submission did not use it, and which of the two picks scored the private 91.25 is not stated.

### Rank 2: Tufa Labs (90.00)

![Tufa Labs' ARC-AGI-2 ablations: text-only input cost 6.2 points and pruning old reasoning rounds from the context cost 4.7, while file tools, the check function and the audit turn were within noise](/imgs/blogs/kaggle-arc-prize-2026-solutions-6.webp)

Tufa's title is the thesis of the year: "General approaches now beat domain-specific tricks." Their duck harness is a Python REPL holding `train_in`, `train_out` and `test_in`, grids shown as images only, file tools, an optional `check(fn)` and an audit turn. Each pass returns up to two grids; up to ten fresh passes run per task as time allows, and grids are ranked by how many passes returned them. The model is untrained Flash-Next (NVFP4, 307 experts) at about 900 tok/s.

The method is the lesson: randomized sweeps that simulated full 12-hour runs on B200s, analysed with regression. Most features turned out to be noise; what mattered was what the model sees (text only: -6.2) and keeping its reasoning (pruning old reasoning rounds from the context: -4.7). RL, the bulk of their effort, gave nothing on Flash-Next, and passes 3 to 10 measured -0.2 ± 1.3. The [code is public](https://github.com/Tufalabs/arc-prize-2026) (MIT-0); the [deep-dive](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-2-2026-solutions) explains why structured diversity or raw token budget probably separated them from Fields.

### Rank 3: I have an overfitting problem (87.22)

![Public rank versus private rank for the ARC-AGI-2 top 20: rank 3 came from 10th public and rank 7 from 23rd, while 4th public fell to 11th](/imgs/blogs/kaggle-arc-prize-2026-solutions-7.webp)

A solo, training-free entry that climbed from 10th public. One trajectory per task with a stateful Python tool, helpers like `objects()` and `diff()`, and automatic backtesting: a submission that fails the train pairs or repeats attempt 1 is refused once. Answers passing three induced-rule checks (same colours, background kept, non-background count) fill slots first, then votes. The model is 4-bit Flash-Next pruned to 448 experts (73.61 versus 64.86 for all 512), at 677 tok/s average. Halving context to 65k cost 31 to 36 points. Four submissions of the same notebook read 83.89 to 88.06 private: "after 3rd and above 75 is a luck-required fierce battleground." Total spend: about USD 450.

### Rank 4: okiek (85.56)

![Left, how the model was cut to fit four L4s; right, okiek's pass@2 rising from 80.6 at 80k tokens per test input to 89.9 at 320k](/imgs/blogs/kaggle-arc-prize-2026-solutions-8.webp)

The clearest case that tokens are accuracy: local pass@2 rose from 80.6 to 89.9 as the budget per test input went from 80k to 320k tokens, while perfect selection would have added only 0.8. So they built speed: 320 experts chosen by a saliency score that also counts tool-call routing, the 160 most-used at 4 bits and the rest at 3, the n-gram table in shared host memory, int8 collectives through host memory, server-side sessions. Result: 1,087 to 1,120 tok/s on Kaggle versus 140 to 310 for stock vLLM. Then they trained only the quantisation scales and router rows with on-policy REINFORCE: +7.0 pass@2. Ten later RL variants failed; one reward taught the agent to give up.

### Rank 5: Majkel1337 (83.61)

![Majkel1337's public leaderboard climbing from 42.92 to 78.89 through MTP, prompt rewrites, a notes turn, integer KV cache, pruning and pooled fresh sessions](/imgs/blogs/kaggle-arc-prize-2026-solutions-9.webp)

A solo entry with no training; the staircase is the whole story. The harness gives a sandbox with `notes.md`, a per-pair diff tool and a `submit` that refuses hard-coded grids. At 64k context the model rewrites its notes and the harness keeps the newest 38k tokens; "the notes turn's reasoning was even more important to the model than the actual rewritten notes." Two pooled fresh runs scored 110.5 of 120 locally versus 100.4 for one. Serving: vLLM with 32 patches, 352 NVFP4 experts, integer K5/V6 KV cache, 28 sessions at about 700 tok/s. An NVARC-style path stalled near 30.

### Rank 6: nvbanana (83.47)

![nvbanana's direct-grid model: one puzzle seen in 16 augmented views, 48 sampled grids mapped back and voted, with Flash-Next rechecking the least confident 20%](/imgs/blogs/kaggle-arc-prize-2026-solutions-10.webp)

The only top-10 team that kept last year's recipe, from CPMP of NVARC with Darragh. A Qwen3.8-27B is fine-tuned to output grids directly from about 6M verified synthetic puzzles: Gemini turns pages of puzzle books from 1588 to 1949 into specs, and an agentic GPT-OSS-120B writes input generators plus three independent output programs that must agree. At test time each puzzle gets its own LoRA fine-tune on its demos, worth roughly 20 to 25 points, then 16 augmented views times 3 samples give 48 grids, mapped back and voted: 81.39 public. Flash-Next then reruns the 20% of outputs with the fewest votes and ranks verified answers the 27B also proposed, then verified answers seen twice, ahead of the 27B's own top vote: 83.89. "Direct grid prediction and program search solve partly different tasks."

### Ranks 7 and 8: _hans (83.47) and Ravi Teja Chilakala (83.19)

![Two teams, one finding: a program accepted early is usually right, one accepted after 80k to 96k tokens usually is not](/imgs/blogs/kaggle-arc-prize-2026-solutions-11.webp)

**_hans** (23rd public) found 60 of 71 lost test inputs were "train-consistent wrong": the program fit every demo and failed the test. A first train-passing program found within 10k tokens was right about 94% of the time; after 80k, 29% (95% interval 17 to 44). So the budget goes where verification cannot reach: 86k tokens per task, doubted tasks raised to 160k to 192k, and a fresh second chain whose first train-passing program becomes attempt 2. Two independent runs scored 93.2 offline versus 80.6 for one. Same-conversation critics "never helped."

**Ravi Teja** saw 26 of 28 programs accepted before 32k tokens were right, against 1 of 8 after 96k: "How late a program is accepted says how far to trust it." Up to four attempts per task, extra attempts aimed first at tasks with no program, then at late acceptances; concurrency climbed from 1 to 64 conversations over the season, helped by an 8-bit all-reduce summed by CPU threads, and experts were pruned by output error rather than usage counts.

### Rank 9: S & M & N & S & Y (82.50)

![Evidence from four teams that a fresh, independent second attempt beats a same-session review or a second attempt that sees the first](/imgs/blogs/kaggle-arc-prize-2026-solutions-12.webp)

Two independently developed harnesses, one per pass, so attempt 2 does not share attempt 1's blind spots. Pass 1 shows grids as PNGs with a train check at xhigh effort; pass 2 shows text at medium effort without one. Grids both agree on rank first. The model keeps half its experts at 3 bits with an INT4 KV cache, about 700 tok/s, speculative decoding off. The figure collects the same finding from four other teams.

### Rank 10: guoqin gu (82.36)

The writeup sits in the paper track ([Rollout at scale, then judge](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794191757972)). A REPL agent on Flash-Next pruned to 384 experts at INT4, then distilled from the full BF16 model on 275 traces that passed hard gates and a twice-run Claude rubric judge. Public eval pass@2 recovered from 0.749 to 0.807, about the uncompressed model's level (0.799), and the public score climbed 72.64 to 76.39. See the [deep-dive section](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-2-2026-solutions).

## 7. ARC-AGI-3: the top 10, solution by solution

**Full analysis:** [ARC Prize 2026 ARC-AGI-3 deep-dive](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-3-2026-solutions) gives each of ranks 1 to 10 its own section and figure and covers all 24 writeups on the track. This section is the summary.

![Technique matrix for the 8 ARC-AGI-3 writeups: all 8 used Qwen3.8-Flash-Next with images and drafters tuned on their own games, 7 used the Tufa duck lineage, 4 gave the agent world-model support](/imgs/blogs/kaggle-arc-prize-2026-solutions-13.webp)

All eight top-20 writeups use one model, and seven inherit one harness, Tufa's Duck, which won Milestone 1 at about 1.2%: Tufa and the last dance through their own branches, five others through Daniel Franzen's public Milestone-2 notebook. The track was an open-source relay.

### Rank 1: Tufa Labs (72.56)

![Tufa Labs' seal agent on one game: it writes world_model.py, tests predictions against real frames, searches with BFS, then spends actions](/imgs/blogs/kaggle-arc-prize-2026-solutions-14.webp)

The "seal" harness gives the agent a Python REPL, the board as an image, a frame `history`, and frame differences as exact Python code. The new piece is an optional `world_model.py` (`initial_state`, `do_move`, `render`): once it replays the level's history exactly (`test_world_model()`), every real move is checked against it and a batch halts at the first misprediction, while a best-first search (BFS as fallback) hunts for winning or unknown states before an action is spent. ARC Prize's summary: an agent that "could write its own emulator and try out a plan before spending a move." Used on about half the games; mandatory cost 3.5 points, absent cost 2.7. Serving: 205 experts per layer on average with distillation repair, INT4 KV after a Hadamard rotation, speculative decoding with a drafter tuned on game traces (speculation was the largest single step, +18.0), up to 80 games at about 3,200 tok/s. The [code is public](https://github.com/Tufalabs/arc-prize-2026); Tufa's own estimate is that at least half the improvement is the base model ([deep-dive](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-3-2026-solutions)).

### Rank 2: Yi-Chia Chen @ Fields Model (71.16)

![Fields Model on ARC-AGI-3: the duck harness leads at 150k tokens per game, the Codex workspace agent leads at 800k](/imgs/blogs/kaggle-arc-prize-2026-solutions-15.webp)

First on public, second on private, and the one top team without the duck. A patched Codex CLI works in a directory: the board as hex digits plus a 640 px image, a click report, and files it maintains (`notes.md`, `lib/`, one document per cleared level). Their measurement explains the bet: at 150k tokens per game the duck scored 36.1 and Codex about 21 to 23; at 800k Codex reached 64.69 to 69.99 against the duck's 57.80. All 110 games ran at once on their INT3, 320-expert model. RL "taught the agent to think less and act more," and a reviewer for stuck games did not help. The selected notebook scored 71.16 while two late reruns read 74.56 and 74.74 private, so the 1.4-point gap is noise. [Code is MIT-0](https://github.com/fieldsmodelorg/ARC-Forge) ([deep-dive](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-3-2026-solutions)).

### Rank 3: NVARC3 (59.30)

![NVARC3: their SGLang fork served 96 games at 2,211 tok/s against 640 tok/s at 22 games upstream; LLM-rebuilt synthetic games were won 56% of the time versus 9%](/imgs/blogs/kaggle-arc-prize-2026-solutions-16.webp)

The NVIDIA team (Giba, CPMP, Darragh, Ivan, Elad, Gal, Yeyin) moved from the Duck to Franzen's Milestone-2 harness, hardened it, and built a compressed model plus a much faster engine. Flash-Next pruned to 320 experts on 8.5M gameplay tokens, distilled from the full model on verified wins from about 2,000 generated games (an LLM rebuild pass made them winnable 56% of the time instead of 9%), then quantised the experts to about 3.6 bits per weight. It was trained with 8 active experts and served with 10, which changes the output but moves it closer to the full model (local 70.7 to 73.9). Their SGLang fork kept sparse-attention KV in CPU memory with GPU hot blocks: 2,211 tok/s over 9 hours. "Each speed-up that kept the output distribution exact improved our score."

### Ranks 4 and 5: xz (56.68) and Grigoriy Zatravkin & co (55.67)

![Left, xz's 4-bit codebook KV cache at 296 bytes per token per head against 520 for FP8, and level clears per million tokens falling with context; right, Zatravkin's switch from 400 to 512 experts at minute 360](/imgs/blogs/kaggle-arc-prize-2026-solutions-17.webp)

**xz** trained nothing in the main model and attacked memory: a 4-bit codebook KV cache with an exact BF16 window, a fix for a BF16 rounding defect in the linear-attention state, and eviction of the token groups the sparse-attention indexer selects least. They showed why context hygiene matters: level clears per 1M tokens fell from 17.5 in the first 50k tokens of context to 6.0 at 150k to 200k.

**Zatravkin & co** ran 400 experts (ordered by router usage on agent traffic) on 110 sessions, then at minute 360 copied 112 cold experts per layer into memory (12.79 GiB in about 25 to 30 seconds) and finished with all 512 on 45 sessions: wide early, smart late. Public 50.48 before the switch, 54.55 with it, though that is one submission confounded with a second change, so the gain is not isolated. Reverting lossy speedups took them from 47.19 to 50.48: "Speed bought with quality is worth nothing."

### Rank 6: the last dance (54.27)

![The last dance: with written rules and per-level hints the agent scores 85.7, on its own 64.4; compaction with priority scheduling and replaying earlier attempts gave the biggest jumps](/imgs/blogs/kaggle-arc-prize-2026-solutions-18.webp)

A JKU Linz team with its own port of the duck: one `python(code)` tool, per-action change lines, and 25 seats for 110 games allocated by expected score times the chance of clearing soon. Their oracle test is the year's clearest diagnosis: with written rules and per-level hints the agent scored 85.7 on public games, 64.4 without. "The remaining gap is in working the rules out." Three kinds of world model fit the transitions and cleared no more levels, the opposite of Tufa's result.

### Ranks 7 to 10

None of the four posted an ARC-AGI-3 writeup, but two left a lot behind. All your GPU are belong to us published their final [notebook](https://www.kaggle.com/code/dipamc77/arc-agi-3-hsplay4-s55-mg5c-25g2p-10m) (Franzen's stack at 55 streams with a p90 memory gate). artificialagencylab.com published an Apache-2.0 [repo and technical report](https://github.com/ricsinaruto/arc-agi-aal): its largest gain (+12.82) came from a 4-bit KV cache that ran 24 games at once instead of 2. Van-Phuc Huynh & Tran M Tien left only forum posts, mtg nothing. Four teams within one point is inside run noise. The [deep-dive](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-3-2026-solutions) gives each what exists.

## 8. Ranks 11 to 20, grouped by approach

**DeepSeek instead of Qwen.** Datatech Club (ARC-AGI-2 13) ran DeepSeek-V4.1-Flash on four L4s at 2.54 bits, protecting the experts that emit tool-call tags: unprotected, pass@1 at about 192 experts was 24.2 instead of 75.4. V | A | M (20) kept 128 of 384 experts at 2 bits and climbed from 50.14 to 76.25 public in ten days; its [repo](https://github.com/hav4ik/arcprize2026-arcagi2) has 81 experiments.

**A dense 27B, post-trained.** rabbithole (12) distilled a larger teacher's trajectories into Qwen3.8-27B, then trained with RLAIF and a length penalty for about 15% lower inference cost.

**Training-free Flash-Next variants.** tascj (14) used off-the-shelf NVFP4 and let Claude Opus 5.5 optimise throughput to 110 sessions at over 1,000 tok/s. Domdolus Tolus (11) kept all 512 experts at about 2 bits and showed puzzles as images only (66.81 versus 58.75 as text), on about USD 350 with code "almost entirely written by Claude Opus 5.5." ArcVN (15) found private score tracked the share of work finished in 12 hours while public-board decisions flipped sign. 復活の混テキスト (18) had the model estimate the probability its answer was wrong and searched for a second rule at 0.3 or more, fixing 16 of 137 wrong tasks. Daniel Franzen (19) wrote nothing for this track, but his resharded checkpoints and drafter sit under several entries above. More in the [deep-dive](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-2-2026-solutions).

**ARC-AGI-3.** Team Turducken (11) shipped 69 of 191 speed changes; only three harness changes moved Kaggle, led by notes that survive trims (+8.8). 復活の混テキスト (20) added "post-WIN banking," replaying winning action sequences (local 48.3 to 59.3; its leaderboard value was never measured, and Tufa's Jeroen Cottaar flagged it as a possible exploit). Michael Poluektov (12) published a [notebook](https://www.kaggle.com/code/michaelpoluektov/18th-place-harness) with a log-probability scheduler. More in the [deep-dive](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-3-2026-solutions).

## 9. Every other writeup, one sentence each

**ARC-AGI-2, Flash-Next coding agents.** Enes Kulak (22, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/twenty-days-no-training)) built an untrained agent in twenty days, growing KV cache 24 times. artificialagencylab.com (28, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-3-solutions-transfer-to-arc-2)) moved its ARC-AGI-3 scheduler over and found independent tries beat verification. ANKIT VIKAL (40, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/49th-place-writeup-engineering-qwen-fn-for-max-t)) reached 760 tok/s with 320 experts and a no-preemption scheduler. Laureano Arcanio (46, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/61-25-without-training-a-model-48-repl-agents-on)) used 3-bit quantisation to grow KV from 300k to 2.3M tokens for 48 agents. Flying Pandas (49, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/independent-sessions-arc-agi-2-4xl4)) found in-session refinement never helped but independent sessions did. KaggleARC (63, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/60th-place-public-lb-solution)) forced a submit at 22.5k tokens. ARC Mutants (70, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-mutants-programs-explicit-and-implicit-a-pr)) kept 192 experts and repaired pruning damage with RL. Nikita Makarov (86, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/lb-86th-speed-for-tokens-qwen3-8-flash-next-on)) scored 2.50 at 47 tok/s and 47.08 at 279 tok/s with the same agent.

**ARC-AGI-2, trained models.** Lashen Learning (25, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-is-an-experience-problem-where-do-you-get)) fine-tuned Qwen3.5 4B and 9B on 17,470 generated tasks, no tools, 74.58 private (76.1 public). Ichnia (30, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/80-97-with-a-27b-model-sft-rl-rsft-and-state-p)) post-trained a 27B with SFT, RL and RSFT: 80.97 public, 72.22 private. Mithil Vakde (104, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/looped-mdlarc-autoregressive-transformer-trained)) trained a looped transformer from scratch, no LLM. Richard Freinschlag (168, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/best-solution-trained-from-scratch)) trained an 80M masked recurrent reasoning model, 39.17 semi-private.

**ARC-AGI-2, NVARC lineage.** Null Hypothesis Enthusiasts (135, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/missing-or-misranked)) found nine in ten missed outputs were never generated, not misranked. yu_kuo14 (144, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/half-cost-nvarc-ttt-qwen3-8-27b-verified-program)) capped TTT at 6.5 hours and gave the rest to verified 27B programs (30.21 versus 22.88). Chih-Kai Wang (152, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/152-silver-medal-solution-v13-progsynth-hybrid)) sent unsure tasks to 27B program synthesis. Дворкин Евгений (476, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/275th-place-public-lb-solution)) replaced attempt 2 with hand-written symbolic experts. loxigicck (892, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/when-more-is-less-in-neuro-symbolic-test-time-reas)) fused TTT with program induction and sped TTT 2.49 times. Viswa262003 (935, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-ttt-rslora-solution)) ran per-puzzle RSLoRA at rank 256. InSociEUP (1327, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/what-one-submission-a-day-can-learn-ablating-an-n)) ablated NVARC over 25 public reads. Adil Shamim (1788, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-refinement-engine-for-arc-agi-2)) added a symbolic gap-filler to per-task LoRA. GoalsAchieved (2076, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc2-candidate-coverage-two-pool-ttt-and-negativ)) found two-pool TTT won locally and lost publicly.

**ARC-AGI-2, program search and analyses.** AlexNot (2034, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/alexnot-a-pure-symbolic-arc-agi-2-program-inducto)) is a pure-symbolic inductor at 30 CPU-seconds per task. CORA (2309, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/cora-learning-what-to-change-through-executable-r)) built verified operators, useful only as NVARC's checked second attempt. NVARC-Plus (2536, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/nvarc-plus-a-verified-first-hybrid-solver-for-arc)) ranked DSL programs with a small neural proposer. Vignesh A (394, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-baseline-you-cannot-measure-locally-contamina)) showed the 2025 NVARC model saw all 120 public-eval test pairs in training. Liew Keong Han (604, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-30-point-plateau-what-3627-arc-agi-2-scores)) showed 120 tasks resolve only about 5.4-point differences. Mark_RowSet (2351, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/out-of-reach-answer-coverage-in-test-time-trainin)) found TTT puts the right answer in the pool for 8% of ARC-AGI-2 tasks versus 77% on ARC-AGI-1. Mason Gilhool (3524, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solving-for-the-rerun)) fit 196 of 240 tasks' demos and solved 0 of 40 test pairs.

**ARC-AGI-3.** Lam Dang (31, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/more-tokens-from-public-nb-to-lb-161th-missed-4)) kept Franzen's agent and only sped up the engine. 大阪公立大学 & Maciej & Natalia (32, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/19th-public-lb-place-writeup)) served 48 games at about 1,480 tok/s. Tong Hui Kang (38, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-41-cache-eviction-and-fp4-kv-cache)) used cache eviction and FP4 KV without a drafter. Cakpo Vital (46, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/46th-place-solution-fixing-the-plumbing-beat)) fixed two prefix-cache bugs, which beat six prompt rewrites. Adil Shamim (95, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/think-about-agi)) tested an action-prefix verifier that did not beat per-action checks. arc-needs-to-be-agi (355, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-agent-d-slot-priority-engine-rerun-su)) built a slot-priority allocator and redrew configs. Raviksh Singh Dikola (726, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/avo-style-supervisor-and-memory-for-the-duck-harne)) added a stagnation supervisor that lowered the score. Viswa262003 (1342, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-solution)) ran the duck with MTP decoding. Narenthira Balaji (266, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/building-an-adaptive-agent-for-interactive-reasoni)) described the standard stack at 35.02 private. Pls hire me (66, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/safe-guards-verified-solvers-arc-agi-3)) fixed a no-op guard and saw two runs of one notebook land 4.00 private points apart. Shehab Anwer (1623, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/ARCAID-ARC-AGI-Instructive-Datafication)) found a probe-first spend governor modestly helpful. Дворкин Евгений (1768, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/solution-writeup-172rd-place-nov-3-2026)) combined public notebooks with CPU exploration heuristics. InSociEUP (2087, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/carrying-state-forward-on-arc-agi-3-with-and-with)) showed wiping within-level memory cut levels from 62 to 21. Pandora (2125, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/33-39-and-a-bag-of-scars-maxreq-tests-the-0-00-t)) gained 1.80 from more concurrent requests. Tsitsino Dzotsenidze (2362, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/recovery-task-progress-and-execution-evidence-in)) found recovery interventions slightly hurt. Adrien Thomas (3638, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/lattice-law)) describes no ARC method.

## 10. The paper track: 706 writeups, 11 awards

The scored tracks reward a number. The paper track rewards an explanation, and in 2026 it drew 708 submissions by ARC Prize's count, up from 90 a year earlier. For each of the eleven papers ARC Prize recognised I read the full paper, its Kaggle writeup and, where public, its code, and I read the opening of every other entry. This section starts with how ARC Prize announced the awards, then covers the rules, each awarded paper in depth (the problem, the method, the results and ablation tables, the code, the budget and an assessment for next year), the rest of the field grouped by approach, and a closing synthesis of where the track says ARC research is heading.

### How ARC Prize announced it: the 4 December thread

ARC Prize announced every 2026 winner in one 15-post [thread on X](https://x.com/arcprize/status/2128934871607214359) on 4 December 2026, which links out to the full [results and analysis post](https://arcprize.org/blog/arc-prize-2026-results-analysis) by Mike Knoop. The thread is short, but how it is put together says a lot about how the Foundation reads the paper track, so here it is post by post.

| Post | What it says | What it links |
|---|---|---|
| 1 | "Announcing the ARC Prize 2026 Top Score & Paper Award winners"; the ARC-AGI-2 Grand Prize goes to Yi-Chia Chen @ Fields Model; "2026 the year of ... symbolic modeling" | a winners card: Chen USD 427,500, Tufa Labs USD 40,000, "Alexis Fox et al." USD 50,000 |
| 2 to 5 | ARC-AGI-2 podium: Fields Model 91.25% (USD 427,500), Tufa Labs 90.00% (USD 77,500), I have an overfitting problem 87.22% (USD 62,500) | each team's Kaggle notebook and writeup |
| 6 to 9 | ARC-AGI-3 podium: Tufa Labs 72.56% (USD 40,000), Fields Model 71.16% (USD 15,000), NVARC3 59.30% (USD 10,000) | notebooks and writeups |
| 10 | Paper Awards card: PRO-LONG USD 50,000, Looped mdlARC USD 20,000, OPINE-World USD 5,000 | image only |
| 11 | PRO-LONG, by Alexis Fox, Junlin Wang, Paul Rosu and Bhuwan Dhingra | [arXiv PDF](https://arxiv.org/pdf/2607.20064), no description |
| 12 | Looped mdlARC: "Mithil trained a 76M-parameter model from scratch. It reuses its layers before predicting the next cell and scored 35.69% on the ARC-AGI-2 public leaderboard." | [his blog](https://mvakde.github.io/blog/looped-mdlarc/) |
| 13 | OPINE-World: "Their agent builds a Python model of each game. When a move breaks its prediction, the agent revises the rules." | [arXiv PDF](https://arxiv.org/pdf/2607.01531) |
| 14 | Honourable mentions, USD 2,500 each: Tufa Labs, Null Hypothesis Enthusiasts, Hazem Lashen, Yi-Chia Chen, Third Intelligence, kittyhawkarc and irideon, Daniel Franzen, Jack Cole | one paper link each, no description |
| 15 | "Read the full ARC Prize 2026 results and analysis" | the results post |

One name in post 14 needs decoding. "kittyhawkarc and irideon" are Kaggle accounts: the [results post](https://arcprize.org/blog/arc-prize-2026-results-analysis#paper-awards) credits that paper to Nicky Case and Nora Danger (whose link there is the irideon profile), and Case's [ensemble notebook](https://www.kaggle.com/code/kittyhawkarc/alexnot-plus-nvarc) sits under kittyhawkarc. It is the pure-symbolic solver AlexNot, covered in the honourable-mention subsection "Nicky Case and Nora Danger: AlexNot" below.

Four things stand out.

**The paper track is the smallest prize and the largest field.** The papers paid USD 95,000 in total (50k + 20k + 5k + 8 × 2.5k), against USD 427,500 to one ARC-AGI-2 team, and the thread gives them four of its fifteen posts. Yet the results post counts 708 paper submissions, "up from 90 last year", nearly eight times the 2025 field. The USD 375k Outstanding Papers pool for a rubric score above 4.5 of 5 appears nowhere in the thread or the results post, so nobody cleared that bar. The judges paid for explanations, but no paper explained enough to unlock the big money.

**Only the podium gets a sentence, and the sentences pick the frame.** PRO-LONG gets a name and a PDF in the thread; the results post supplies its line: "Give the model a record of what it saw and did, then let it search that history with code. This is a form of symbolic modeling where learning activity happens outside the weights and symbolic tools are used for retrieval." OPINE-World is described as a Python model revised when a move breaks it. Both are filed under the post's headline thesis, "symbolic modeling": learning that lives in artefacts the model writes and rereads (logs, code, small invented notations) rather than in its weights. Looped mdlARC, the second-prize paper, is the exception. The results post files it under a separate heading, "Looped transformers are worth watching, too", next to its guess that GPT-6.2 Astra "does more of its reasoning in latent space". So the podium covers both of the directions ARC Prize named this year, and the second prize went to the one that is not symbolic.

**The eight honourable mentions get a link and nothing else**, here and in the results post. Five of the eight come from strong scored-track competitors: two podium teams (Tufa Labs, Yi-Chia Chen), a milestone winner (Franzen), and two ranked ARC-AGI-2 entries (Lashen at private rank 25, Cole at 70). The other three are measurement papers: the Idea Gap, WARC's MechEval and AlexNot's cost floor. Reading them is the only way to learn why they were chosen, which is what the subsections below are for.

**The same names keep coming back.** Tufa Labs and Yi-Chia Chen appear on all three tracks. The results post says Fields Model takes roughly USD 450,000 across the top-score and paper tracks (427,500 + 15,000 + 2,500 = USD 445,000). Tufa's paper shares its title with the writeups it filed on both scored tracks, and distils them into about 1,300 words. On the scored side, the year's best engineering and the year's best explanation largely came from the same people. The three prize papers are the exception: PRO-LONG never ran on Kaggle, and Vakde's ranked entry finished 104th. Accuracy is one sixth of the rubric, and the podium shows it.

### What the track asked for and how it was judged

The [paper track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track) ran from 25 March to 9 November 2026. An entry was a Kaggle Writeup of at most 1,500 words ("submissions over this limit may be subject to penalty") that documents a submission to ARC-AGI-2 or ARC-AGI-3, with a cover image and a public notebook attached; a PDF could replace the writeup through a project link. One entry per team, CC BY 4.0 licence for winners.

Judging used six criteria, each scored 0 to 5 and averaged with equal weight:

| Criterion | The question the rubric asks |
|---|---|
| Accuracy | How well did the documented submission score on the leaderboard? |
| Universality | Does the approach generalise beyond ARC? |
| Progress | How much does the paper raise anyone's chance of a top score? |
| Theory | Does it explain *why* it works, not just how? |
| Completeness | Does it fully cover the submission? |
| Novelty | How new is it relative to public research? |

Prizes were USD 50k, 20k and 5k for the top three, ties going to the earlier entry, and rubric scores are not shared with entrants. A bonus pool of up to USD 375k was reserved for papers scoring above 4.5 of 5; neither the Kaggle page nor ARC Prize's results post names a recipient, so the bar was apparently not met. ARC Prize added eight honourable mentions at USD 2.5k each, and framed the whole year, frontier models, Kaggle entries and papers alike, as the "Year of Symbolic Modeling": learning that happens outside the weights, in code, logs or small languages.

The rubric explains the result. Accuracy is one sixth of the score, so a paper with a weak or even failed Kaggle run could still win on Theory, Universality and Novelty. None of the three prize papers came from a scored-track top-10 team, and two of them did their main experiments on frontier models outside Kaggle.

### 1st prize (USD 50k): PRO-LONG, programmatic memory

![PRO-LONG's tool ladder: GPT-5.5 pass@1 on 25 public ARC-AGI-3 games rises from 23.1 with read-only log access to 27.2 with grep, 38.3 with Python and 41.2 with write and edit, against 24.0 for no log](/imgs/blogs/kaggle-arc-prize-2026-solutions-19.webp)

**Problem.** Alexis Fox, Junlin Wang, Paul Rosu and Bhuwan Dhingra (Duke) start from the gap between what an agent has seen and what fits in its context window. An ARC-AGI-3 game runs hundreds of actions over 64 by 64 boards; NetHack runs tens of thousands. Every memory harness commits to a write rule (what gets saved) and a read rule (how it gets loaded back). The authors call the resulting tension a fidelity-tractability trade-off: "Reducing what is saved at write time makes read easier, but can discard details whose relevance is evident only in hindsight." Their claim is that coding agents make a third option cheap: save everything losslessly, and make retrieval tractable by searching the record with code.

**Method.** [PRO-LONG](https://arxiv.org/abs/2607.20064) has exactly two rules. Write: the harness, not the model, appends every observation, action and outcome to one file, `logs.txt`. Read: whatever grep, regex or Python the agent chooses to run over that file. The authors name three principles (simplicity, losslessness, compatibility with coding agents), and each design choice follows from one of them.

![Anatomy of an illustrative PRO-LONG log block: a header line Action 37, Level 3, Attempt 1, Score 2, the agent's plan, the tool call ACTION6 with x and y, and the 64 by 64 post-action board as ASCII characters, followed by the grep and Python calls the agent runs over the 500-action log](/imgs/blogs/kaggle-arc-prize-2026-solutions-31.webp)

*The log.* Each action appends a block: an 80-character separator, a header `Action <n> | Level <l> | Attempt <a> [| Plan Step i/N] | Score: <s>`, the agent's short summarised plan, the tool call (for example `ACTION6({"x": .., "y": ..})` for a click), and a `[POST-ACTION BOARD STATE]` holding the full 64 by 64 grid. The 16 colours are mapped to one ASCII character per pixel. Block 0 holds the initial board; animations appear frame by frame. Nothing is summarised, so nothing can be summarised wrongly; the attempt counter and plan step make the file greppable by episode and by intent.

*The agent.* A stock coding agent in a Docker sandbox with the Python standard library only: Codex for GPT models, Claude Code for Claude models, Mini-SWE-agent for Kimi K3. The agent writes `./actions.json` with 1 to 20 actions; the host executes them, appends the blocks, and re-invokes the agent. The system prompt is about 30 lines (printed in full in App. C.2), there are no subagents, and it tells the agent to parse the log "programmatically, as reading full 64x64 board states from prompt can introduce precision errors", and to prefer batches of one or two actions while testing a hypothesis. Why so bare: the authors' March precursor ([RGB-Agent blog](https://blog.alexisfox.dev/arcagi3)) reported "diminishing (even negative) returns with additional hand-engineering, e.g., pre-built functions or memory abstraction modules".

*Conditions.* PRO-LONG reads the full log. Truncated PRO-LONG sees only the last 25 action sections. The no-log baseline keeps the same coding tools and a persistent workspace, gets the current board in its prompt, and has no harness log (a variant serves the board through a read-only MCP `observe` tool).

*Protocol.* 25 public ARC-AGI-3 games, 6 to 10 levels each, at most 500 actions per game and 20 per turn, high reasoning effort, scored with RHAE (per-level $S=\min((h/a)^2, 1.15)$, level-weighted), scorer v0.97 with game versions pinned. Prior harnesses' public runs were rescored under the same scorer: Arcgentica's reported 36.1 becomes 39.0. Models: GPT-5.5, Opus 4.6 and Fable 5; sizes are not stated (closed API models). NetHack runs through the BALROG harness, up to 20,000 actions per episode in batches of at most 30, and a "lifetime" is five episodes on a fixed seed with the log kept across episodes (over 24,000 cumulative actions of accessible history).

**Results and ablations.** The headline is Figure 3 of the paper (left panel, bar labels as printed):

| Model (agent) | Best prior harness | PRO-LONG pass@1 | PRO-LONG best@2 | No-log pass@1 |
|---|---|---|---|---|
| GPT-5.5 (Codex) | WorldModeler 45.1 | 41.2 | 49.8 | 24.0 |
| Opus 4.6 (Claude Code) | Arcgentica 39.0 | 42.4 | 52.0 | 21.4 |
| Fable 5 (Claude Code) | Schema 84.4 (best@2) | 76.1 | 82.1 | 60.4 |
| Fable 5, 2,000 actions | Schema 99.0 (best@2, up to 3,000 actions) | 94.6 | 97.4 | n/a |

Source: [paper Fig. 3 and p.7](https://arxiv.org/pdf/2607.20064). Five runs for Codex, two for Claude Code.

![PRO-LONG main results on 25 public ARC-AGI-3 games at 500 actions: no-log, PRO-LONG pass@1, PRO-LONG best@2 and best prior harness for GPT-5.5 (24.0, 41.2, 49.8, 45.1), Opus 4.6 (21.4, 42.4, 52.0, 39.0) and Fable 5 (60.4, 76.1, 82.1, 84.4), with GPT-5.5 billed tokens per game of about 7M for PRO-LONG against about 41M for WorldModeler](/imgs/blogs/kaggle-arc-prize-2026-solutions-42.webp)

Adding the log lifts the same coding agent by 17.2 (GPT-5.5), 21.0 (Opus 4.6) and 15.7 (Fable 5) points, 18.0 on average: the number ARC Prize quoted. Against the best public harnesses it is close rather than dominant: 3.9 points behind WorldModeler on GPT-5.5, 2.3 behind Schema on Fable 5, 3.4 ahead of Arcgentica on Opus 4.6. Note that WorldModeler's 45.1 is the rescored run at this matched 500-action budget, not the 58.12 Sergey Rodionov reports in his own writeup. The decisive axis is cost: at about 7M billed tokens per game against about 41M, PRO-LONG is 5.8 times cheaper than WorldModeler on Codex, and 4.2 times cheaper than Schema on Claude Code. The 4.2 counts only PRO-LONG's retained run, to match Schema's released retained-run costs; counting both best@2 runs, the paper's footnote 4 makes it 2.0 times. With Fable 5 at 2,000 actions it reached 94.6 pass@1 for USD 1,500 and 97.4% best@2 for USD 1,750 in total, a lower bound because several games were not rerun; Schema's retained runs cost USD 6,447 for 99.0.

The tool ladder (above, [Table 2](https://arxiv.org/pdf/2607.20064), GPT-5.5 pass@1) is the paper's cleanest ablation:

| Tools enabled on the log | Score (%) | Step |
|---|---|---|
| Read only | 23.1 | |
| + grep / regex search | 27.2 | +4.1 |
| + Python | 38.3 | +11.1 |
| + write, edit | 41.2 | +2.9 |
| No-log baseline (all tools) | 24.0 | |

Read the first row carefully. Read-only PRO-LONG (23.1) roughly matches the no-log agent (24.0), but the comparison is not like for like: the read-only agent has only the read tool, while the no-log baseline keeps read, write, edit, bash and grep. So the honest claim is that log access alone matches a fully tooled agent without the log, and the gain arrives when computation is pointed at the log. Python is the single largest component, 11.1 of the 17.2 points.

Workspace persistence ([Table 3](https://arxiv.org/pdf/2607.20064), pass@1 with bootstrap CI, n=5 persistent, n=2 cleared):

| Workspace | PRO-LONG | No-log |
|---|---|---|
| Persistent | 41.2 ±3.5 | 24.0 ±2.0 |
| Cleared every call | 40.7 ±3.6 | 19.9 ±2.1 |

Clearing the workspace costs PRO-LONG 0.5 points, inside its interval, and the no-log agent 4.1. The log replaces the agent's own notes; notes are what a model without the log falls back on.

Where the tool calls go ([Table 4](https://arxiv.org/pdf/2607.20064), GPT-5.5, share of calls):

| Category | PRO-LONG | No-log |
|---|---|---|
| Programmatic analysis (python3) | 60.6% | 40.8% |
| Log parsing (on logs.txt) | 20.3% | 0.0% |
| Workspace management | 19.1% | 59.2% |
| of which navigation (find, ls, pwd) | 14.6% | 29.0% |
| of which writing (apply_patch) | 4.6% | 30.3% |

Without the log the agent spends 59.2% of its calls maintaining its own workspace; with it, that falls to 19.1% and the freed calls go to analysis. The gain is also concentrated by game type. On m0r0, PRO-LONG scored 100% on all five runs against 34.2% without the log; the agent wrote transition functions and a BFS over joint block positions to find routes of 50 or more actions. On sb26 and cd82, where the current board specifies the puzzle, the gain vanishes and only the action count drops (median 157 and 213 actions for successful runs, against 174 and 271). In the authors' Fable 5 example on s5i5 level 7, the agent wrote a `regress.py` that replays the logged actions through its own coded simulator, checks the simulator's predicted boards against the logged ones, and revises an inferred rule; that run is not among the released logs, but the released transcripts show the same habit (`sim.py`, `planner3.py` to `planner6.py`, `replay6.py`, `search6.py`).

Context and k. Shrinking the Codex compaction threshold from 244K to 64K did not hurt PRO-LONG at all: 44.3 at 64K against 41.2 at default, inside the interval (n=1 at 64K), while the no-log agent fell monotonically. Kimi K3 from 1M to 100K stayed within 0.3 points, while no-log dropped more than five. A side ablation in [Appendix B and Figure 8](https://arxiv.org/pdf/2607.20064) checks whether the no-log baseline was handicapped by how it receives the board. Serving the current board through the read-only `observe` MCP tool instead of the prompt scores 3.0 points higher at the default threshold but degrades faster as the threshold shrinks, falling below the in-prompt variant at 128K and 64K, so the delivery channel does not explain the size of the gap to PRO-LONG. Smaller context does not save money either: GPT-5.5 billed 6.9M tokens per game at 64K, 6.0M at 128K and 7.1M at the default, because the cache-hit rate falls from 97.3% to 90.7% ([Table 6](https://arxiv.org/pdf/2607.20064)). And the gap widens with attempts: GPT-5.5 goes from 41.2 pass@1 to 60.1 best@5 (the figure label prints 60.6), so a full log expands the set of games solvable at all, not just the average.

NetHack ([Fig. 6](https://arxiv.org/pdf/2607.20064), BALROG progression, mean best@5 over a five-episode lifetime):

| Setting | PRO-LONG | No-log | Ratio |
|---|---|---|---|
| GPT-5.6 + Codex (n=10 lifetimes) | 24.5% | 13.5% | 1.8x |
| Kimi K3 + Mini-SWE (n=15) | 11.3% | 5.1% | 2.2x |

The best GPT-5.6 lifetime reached 40.8%, against 20.61% for the best BALROG leaderboard episode. At k=1 the paper concedes "only a modest improvement over no-log": the multiple comes from memory carried across episodes on the same seed.

**Code.** [github.com/alexisfox7/PRO-LONG](https://github.com/alexisfox7/PRO-LONG), MIT licence. It holds the Python research harness (`research/arc-agi-3/prolong_agent/`), released Fable 5 2,000-action trajectories for all 25 games, and an npm tool (`prolong init`) that adds the same log to Codex, Claude Code, OpenCode and pi. The NetHack code is not in the repo. This is the entire write side, from [`runner.py`](https://github.com/alexisfox7/PRO-LONG/blob/d87233c9128d7b9dc5d780e83b4aeb8377dd8805/research/arc-agi-3/prolong_agent/environment/runner.py#L503-L520):

```python
    def _log_action(self, action_num: int, level: int, attempt: int,
                    arc_score: int, arc_state: ArcGameState) -> None:
        if not self.prompts_log_path:
            return
        action_dict = self._last_logged_action or {}
        with open(self.prompts_log_path, 'a', encoding='utf-8') as f:
            f.write(f"\n{'='*80}\n")
            plan_info = f" | Plan Step {self._queue.plan_index}/{self._queue.plan_total}" if self._queue.plan_total > 0 else ""
            f.write(f"Action {action_num} | Level {level} | Attempt {attempt}{plan_info} | Score: {arc_score}\n\n")
            hint = self._state.consume_hint_block()
            if hint:
                f.write(f"{hint}\n")
            name = action_dict.get("name", "?")
            data = action_dict.get("data", {})
            if name == "ACTION6":
                f.write(f"Tool Call: {name}({json.dumps(data)})\n")
            else:
                f.write(f"Tool Call: {name}({{}})\n")
```

Block by block: the guard and the `'a'` open mode make the log append-only, so nothing is ever rewritten or dropped. The separator and the fixed header format are what make later `grep "Level 3 | Attempt 2"` or a Python split on the separator trivial, which is the "tractability" half of the trade-off bought with formatting rather than summarisation. `consume_hint_block()` writes the agent's own plan once, next to the action it explains, so the log records intent as well as outcome. Only `ACTION6` (the click) carries coordinates; the other actions have none. A sibling, `_append_post_action_board`, then appends `[POST-ACTION BOARD STATE]` and the grid. There is no read-side code to show: the read is whatever the agent writes.

**Budget.** GPT-5.5 PRO-LONG at the default threshold: 46.4M input tokens per game, 45.1M of them cached, 0.2M output, 7.1M billed (billed weights cached input at 0.1 and output at 6 times an uncached input token; GPT-5.5's reference price is USD 5 per million). Fable 5 at 2,000 actions: USD 1,500 (150M billed tokens) for pass@1 and USD 1,750 for best@2, with bp35 alone at USD 298. The paper estimates savings of about 400M tokens over Schema across the game set. Wall-clock per game is not reported. Everything ran on API models with compute credits from the ARC Prize Foundation; nothing ran on Kaggle hardware, and no scored-track entry from this team was found.

**What it admits, what failed.** Run-to-run variance is large on both benchmarks (pass@1 CI about ±3.5, best@5 18.9 points above pass@1), which is why best@k is reported; closing that gap is left to RL. Two evaluated models were released after ARC-AGI-3, which may advantage them. The prior-harness comparisons rely on rescored public runs whose selection procedures are not always public. Lower compaction does not cut cost. Cost concentrates in a few hard games. Note-taking and write/edit tools, an abstraction they tried, added little. The precursor blog names the failure that remains: hypothesis lock-in, where an early wrong hypothesis is rarely recovered.

**How ARC Prize framed it.** "Give the model a record of what it saw and did, then let it search that history with code. This is a form of symbolic modeling where learning activity happens outside the weights and symbolic tools are used for retrieval."

**Assessment.** The real source of the gain is not memory but computation over memory: the log is the substrate, and 11.1 of the 17.2 GPT-5.5 points arrive only when the agent can write Python against it, usually to build its own simulator and search it. That is the same mechanism as Tufa Labs' winning `world_model.py` on the scored track, reached here by a 30-line prompt instead of a hand-built emulator API, and it is the opposite verdict from InSociEUP's ablation, where wiping within-level memory cut levels from 62 to 21. The idea is model-agnostic and transfers (NetHack, an npm tool for everyday coding agents). What is fragile is the margin: pass@1 sits 2 to 4 points behind the best harnesses, the Claude numbers rest on two runs, and the robust advantage is cost and simplicity, not score. For ARC Prize 2027 under Kaggle limits, adopt it on day one: an append-only log costs nothing to write and gives any open-model agent a ground truth to grep. But do not expect the frontier-model multiple to carry over. The gain is mediated by Python skill, and the weakest model in the paper, Kimi K3, managed 11.3% mean best@5 on NetHack with the log (5.1 without); every grep or Python round trip also costs wall-clock that a 9-hour, one-GPU budget rations, which is why the scored-track winners spent their effort on serving speed. The 2027 differentiator will be how well a quantised open model exploits the log, not the log design itself.

### 2nd prize (USD 20k): Looped mdlARC

![Looped mdlARC: eight blocks where blocks 3 to 6 run six times give 28 block passes; at a fixed 8.4M parameters the looped model scores 66.25 and 62.00 against 47.44 unlooped and 58.63 for a 4x larger unlooped stack](/imgs/blogs/kaggle-arc-prize-2026-solutions-20.webp)

**Problem.** Mithil Vakde, working solo, asks how far an autoregressive transformer can get on ARC when it is trained only on ARC grids: no text, no code, no pretrained LLM. In his words, "more than any technique, I think my most important contribution is to show that this is possible so that the field doesn't stay stuck working on LLMs" ([paper, in blog form](https://mvakde.github.io/blog/looped-mdlarc/); there is no PDF, the blog post is the paper). His earlier mdlARC versions reached 27.5% (Dec 2025) and 44% (Mar 2026) on ARC-AGI-1, but scaling the unlooped model to 1B parameters plateaued at 30 to 32% on the Kaggle ARC-AGI-2 board (best seed 33.89). Looping was added in the last three days of the competition. A second gap: when pretraining data is unlimited, sample efficiency cannot be measured, so he also launches a fixed-data benchmark. He also argues that HRM's and TRM's "27M" and "7M" parameter counts hide roughly 565M and 440M of per-puzzle embeddings.

**Method.** One training sequence per test pair: a start token, the demo pairs (input rows, separator, output rows, end), then the test input; the model writes the test output cell by cell and ends it with an end token, so it chooses the output size itself. The vocabulary is 14 tokens (10 colours plus start, newline, separator, end), and the loss covers only the output grid being predicted. Any solved pair can serve as the test pair, with a random subset of the task's other pairs as context. Each design choice answers a specific problem:

- **3D RoPE over (row, column, grid).** The grid axis takes four values: demo input, demo output, test input, test output. All demos share the two demo planes, so position never encodes which demo it is, and demo order becomes an unordered set. Why: an output cell has to find its input cell. The evidence is from v2: 1D positions dropped the score from 44% to about 25%. 4D RoPE was worse "in all my tests".
- **Hub-and-spoke attention.** Each demo pair is its own bidirectional group that sees only itself and the test input (the hub); no cross-demo attention is computed. Test-pair tokens run two attentions with separate softmaxes, one over the test pair (input bidirectional, output causal) and one over all demos, mixed by a per-head sigmoid gate initialised to an even mix. Why: cost grows linearly with the number of demos, and sequences reach about 24K tokens, so fine-tuning fits on Kaggle's four L4s. The author calls it a Kaggle compromise and says there is no ablation against full attention.

![Hub-and-spoke attention in Looped mdlARC: each demo pair attends only to itself and the test input, so attention cost grows linearly with the number of demos and a 7,444-token worst-case sequence fits in 20.68 GiB on one L4; test tokens mix a test-pair softmax and an all-demos softmax through a per-head gate](/imgs/blogs/kaggle-arc-prize-2026-solutions-33.webp)

- **The loop.** Eight blocks: blocks 1 and 2 (prelude) run once, blocks 3 to 6 run six times, blocks 7 and 8 (coda) run once, so 2 + 4×6 + 2 = 28 block passes from 8 blocks of weights. Why: depth without parameters. It is per-token extra depth inside a decoder; unlike HRM or TRM it never revisits cells already written. He tried looping all eight blocks, early only, late only, and combinations; the middle was best (no numbers given).
- **Deep supervision.** During training, the states after passes 1 to 5 also exit through the coda and head; the mean of those five losses is added with weight 0.3. Only pass 6 is used at test time.
- **Prelude injection.** The prelude output, RMS-normalised and scaled by one learned scalar initialised at 0, is re-added at the start of passes 2 to 6. The scalar grows to 0.2 to 2.6 "in almost every run".
- **No per-task embeddings.** Every rule must be read from the demos in context; the ablations below show this choice doubles the loop's gain.
- **Multi-token prediction.** Three extra heads predict tokens 2 to 4 ahead (loss weight 0.3) and drive exact greedy speculative decoding. Speed only, same answers.

Blocks are pre-norm RMSNorm, multi-head attention with 3D RoPE, SwiGLU feed-forward, untied output head, dropout 0.1. Model sizes:

| Model | Width | Heads | FFN | Blocks / passes | Parameters |
| --- | --- | --- | --- | --- | --- |
| Kaggle final submission | 1024 | 16 | 2688 | 8 / 28 | 99.8M |
| Earlier looped Kaggle model (ranked) | 768 | 12 | 3072 | 8 / 28 | 75.6M |
| ARC Data Squeeze models | 80 to 384 | 4 to 6 | 256 to 1536 | 8 / 28 | 0.71M to 18.9M |

Source: [paper App. C.1](https://mvakde.github.io/blog/looped-mdlarc/).

Kaggle pretraining data (App. A.2): the 1,120 public ARC-AGI-2 tasks (1,000 training plus 120 evaluation, with answers), each with LLM-written variations (48,160 instances), plus 2,706 composition families that merge two ARC-AGI-2 tasks (113,638 instances), for 3,826 families and 161,798 puzzles in all. The variations and compositions come from 4,013 LLM-written generators, mostly by GPT Sol-class models in Codex CLI, with automated checks and no human review. No text or code is ever shown to the model. Pretraining ran 440 epochs, one instance per family per epoch, each sequence under one of 80 augmentations (8 dihedral transforms times a colour permutation), visited in a balanced order (each dihedral transform once per 8 visits, colour permutations on a Latin square). The optimiser is NorMuon on the block matrices (peak LR 0.00693, momentum 0.95) and AdamW on everything else (0.00125), batch 160, a warmup-stable-decay schedule, in two phases: epochs 0 to 270 (8.7 h), then 270 to 440 at 0.8× the LR (5.4 h).

On Kaggle, the final model fine-tunes all weights for 180 epochs on every demo pair of the hidden tasks (each pair a target, up to 3 other demos as context, because the worst-case 7,444-token sequence needs 20.68 GiB per L4), then decodes each test input under 40 augmented views with leave-one-out context, undoes the augmentation, counts identical grids, drops copies of the test input and submits the top 2. The ranked entry used a different recipe: the 76M d768 model with 180 pretraining epochs and four independent single-GPU fine-tunes of 90 epochs ([Kaggle submissions README](https://github.com/mvakde/mdlARC/blob/28ab7ed20135e9f095e597457d116531c1177593/kaggle_submissions/README.md)).

**Results and ablations.** The Kaggle entries ([writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/looped-mdlarc-autoregressive-transformer-trained) table, plus the [repo README](https://github.com/mvakde/mdlARC/blob/28ab7ed20135e9f095e597457d116531c1177593/README.md)):

| Entry | Parameters | Looped | Public | Private |
| --- | --- | --- | --- | --- |
| Final model, submission 57908007 (after the freeze, not ranked) | 99.8M | yes | 37.08 | 38.61 |
| Earlier looped model, submission 57850224 (ranked) | 75.6M | yes | 35.69 (rank 141) | 36.67 (rank 104 of 3,544) |
| Unlooped | 1B | no | about 30 to 32 (best 33.89) | lower than public |

Both looped models scored higher on private than public, while every unlooped one scored lower. The author flags that these entries also differ in data, fine-tuning and decoding, so this is not a clean loop ablation; on a 40-task validation split, 14 fine-tunes of one checkpoint varied with mean 23.4 and SD 3.7 top-2.

The controlled evidence is on ARC-AGI-1, scored as top-2 / oracle (%). Looping versus depth, with an 8.4M (d256) looped model against unlooped stacks ([paper App. B.3](https://mvakde.github.io/blog/looped-mdlarc/); seeds from the writeup App. B.1):

| Block passes | Looped, 8.4M | Unlooped, same depth | Unlooped size |
| --- | --- | --- | --- |
| 8 | no loop | 47.44 (seeds 47.25, 47.63) | 1× |
| 12 | ×2: 55.88 | 53.56 | 1.5× |
| 16 | ×3: 60.13 | 55.75 | 2× |
| 20 looped vs 24 unlooped | ×4: 61.88 / 72.88 | 56.25 | 3× |
| 28 looped vs 32 unlooped | ×6 + deep supervision: 66.25 / 77.25 (seed 42), 62.00 / 76.12 (seed 43) | 58.63 | 4× |

The unlooped 12- and 16-block cells are two-seed means; the looped ×2 to ×4 rows are single runs without deep supervision. In the last two rows the unlooped stack is deeper (24 and 32 passes) and has 3× and 4× the parameters, and the looped model still wins with 83% and 88% of the FLOPs per answer.

What the loop needs, d256 ×6 ([writeup App. B.2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/looped-mdlarc-autoregressive-transformer-trained)):

| Variant | Top-2 / oracle |
| --- | --- |
| Full recipe (deep supervision 0.3 + injection), seed 42 | 66.25 / 77.25 |
| Full recipe, seed 43 | 62.00 / 76.12 |
| No deep supervision | 61.75 / 75.13 |
| No prelude injection | 64.13 / 76.13 |
| Plain loop (neither) | 62.00 / 75.38 |
| No injection, no token-embedding skip | 61.50 / 73.13 |
| Deep-supervision weight 1.0 | 64.62 / 75.88 |
| Dropout 0.2 | 68.50 / 76.13 |

![What looping needs at 8.4M parameters on ARC-AGI-1: every variant from 61.50 to 68.50 top-2 sits inside or just above the 62.00 to 66.25 band of two seeds of the full recipe, while the unlooped model sits at 47.44](/imgs/blogs/kaggle-arc-prize-2026-solutions-44.webp)

The author's own line: "The two seeds of the full recipe differ by 4.25 top-2 points, so every other gap in this table is within noise." Changing the loop count at decode time on a model trained at ×6 ([specs](https://github.com/mvakde/mdlARC/blob/28ab7ed20135e9f095e597457d116531c1177593/specs/README.md) rows 3.23 and 3.24):

| Model | K′ = 3 | 4 | 5 | 6 (trained) | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- |
| d256 (8.4M), top-2 | 57.63 | 63.50 | 66.00 | 66.25 | 66.00 | 65.25 |
| d384 (18.9M), top-2 | n/a | 67.38 | 68.75 | 68.38 | 67.00 | 67.50 |

Per-task embeddings (paper App. B.4): without them, ×4 + deep supervision lifts 47.44 to 64.25 (+16.8); with them, 48.13 to 56.63 (+8.5). Teacher-forced accuracy barely moves (42.18 vs 43.25), so the loss shows up in how consistently the model votes across augmented views.

The small-model and benchmark results, all trained from scratch on the 1,307 public tasks only with no test-time fine-tuning ("ARC Data Squeeze", paper App. B.5, B.6, B.8):

| Model | Parameters | ARC-AGI-1 | ARC-AGI-2 |
| --- | --- | --- | --- |
| Looped ×6, d96, FFN 320 | 1.05M | 49.00 / 60.62 | n/a |
| Looped ×6, d256 | 8.4M | 66.25 / 77.25 | 12.64 / 18.89 (×8) |
| Looped ×6, d384, plain votes | 18.9M | 68.38 / 79.62 | 13.89 / 20.56 |
| Same + likelihood re-ranking (the Data Squeeze record) | 18.9M | 70.25 / 79.88 | 15.14 / 20.56 |
| Same + scale views + rule-based filters (Open table, not rule-compliant) | 18.9M | 71.88 / 81.50 | n/a |
| Same + RE-ARC data (Open table) | 18.9M | 81.38 / 88.00 | 20.14 / 32.08 |
| TRM (reported) | 7M + about 430M per-puzzle embeddings | 44.6 | 7.8 |
| HRM (as reported by TRM) | 27M + embeddings | 40.3 | 5.0 |

Reading the tables together: the loop is the only component resolved above noise. Its worst seed at ×6 (62.00) is still 14.4 points above the best unlooped 8-block seed (47.63), and the gain is monotone from ×2 to ×4 (55.9, 60.1, 61.9) then saturates (×8 gives 66.50, a 1M model at ×11 gives 48.88 vs 49.00 at ×6). Deep supervision, injection and dropout all sit inside the 4.25-point seed spread; the paper's own Fig. 12 says at full training length "neither changes the score beyond seed noise", and deep supervision only clearly helps undertrained models (34.13 to 39.25 at 60 epochs), which is why the undertrained Kaggle model kept it. The "beats 4× parameters" claim rests on single runs and untuned baselines; the 32-block margin over the weaker looped seed is 3.4 points. What makes it convincing is that the direction holds at every depth. The decode-time sweep surprised the author: a model trained at ×6 degrades gracefully from K′ = 3 to 8, which suggests the loop learned a reusable step rather than a fixed six-stage pipeline. Width beyond 8.4M buys little (+2.1 to 18.9M, one seed); extra data buys a lot (RE-ARC adds 9.5 points). Finally, oracle minus top-2 is 5 to 15 points across the paper's runs (9 to 14 in the writeup): picking the two answers, not generating them, is the bottleneck.

**Code.** [github.com/mvakde/mdlARC](https://github.com/mvakde/mdlARC), licence MIT-0, tag `v3.1-nov2026`; the release ships the 161,798-puzzle training set, the 4,013 generators and the 37.08 weights. The layer schedule that implements the loop ([`src/tinytransformer.py` L1367 to L1376](https://github.com/mvakde/mdlARC/blob/28ab7ed20135e9f095e597457d116531c1177593/src/tinytransformer.py#L1367-L1376)):

```python
        if config.loop_iterations > 1 and config.loop_input_injection:
            self.loop_input_scale = nn.Parameter(torch.tensor(0.0))
        start, end = config.loop_start_layer, config.loop_end_layer
        self.layer_schedule = tuple(range(config.n_layers)) if config.loop_iterations == 1 else (
            tuple(range(start)) + tuple(range(start, end)) * config.loop_iterations
            + tuple(range(end, config.n_layers))
        )
        self._loop_restart_steps = () if config.loop_iterations == 1 else tuple(
            start + (end - start) * iteration for iteration in range(1, config.loop_iterations)
        )
```

- Lines 1 and 2: the injection scale is a single scalar starting at 0, so at initialisation the looped model behaves like a plain deep stack and learns how much prelude signal to re-add.
- Lines 3 to 7: the whole loop is one tuple of block indices. With `loop_start_layer: 2`, `loop_end_layer: 6`, `loop_iterations: 6` and 8 layers, it is `(0, 1) + (2, 3, 4, 5) × 6 + (6, 7)`: 28 entries, 8 distinct weight sets. The forward pass just walks this tuple, which is why looping costs no parameters and no new module.
- Lines 8 to 10: the positions in the schedule where a new pass starts (steps 6, 10, 14, 18, 22). At each, the same file adds `self.loop_input_scale * F.rms_norm(state["prelude"], width)` to the hidden state (L1478 to L1488); deep-supervision exits are taken at those boundaries too and added to the loss with `loop_exit_weight` 0.3 (L2454).

**Budget.** Kaggle pretraining: 14.1 h on 8×B300 with FlashAttention 4, about 113 B300-hours, about USD 600; the author says unoptimised kernels wasted about USD 300. On Kaggle, the fine-tune plus decode fits the 12 h, 4×L4, offline limit with a time guard (fine-tuning must end by hour 10; the full 40-view pass runs only if it fits before hour 11.3); the whole run was projected at about 4.3 h on the public file. ARC Data Squeeze record run: 3.7 H200-hours, about USD 13, training plus evaluation (the earlier writeup said about 2 H200-hours); the 1.05M model needs 3.8 A100-hours including a 57-minute evaluation. TRM reports about 3 days on 4 H100s for 44.6.

**What it admits / what failed.** The final Kaggle model was "severely undertrained and unoptimised" and still improving at the deadline; its 37.08 was scored after the freeze. Decoding used up to 6 demos while pretraining capped context at 4 and fine-tuning at 3, "a mistake and likely reduced the score". One multi-GPU submission scored 0.00 because the fine-tune hung on every GPU. Nobody tested whether the roughly 42 LLM-written variations per task help, and the generators were never human-reviewed. Baselines were not tuned, most rows are one seed, and "a tuned unlooped model may close some of the gap". No ablation of hub-and-spoke against full attention. Things that did not help: iteration embeddings, per-pass norms and gates, dense mixing, parallel streams (62.75 to 65.63 vs 66.25), pointer-style variants (63.0 to 65.6), H-Net chunking (58.5), 4D RoPE, LoRA (20.83 to 22.50 on the validation split) and frozen fine-tuning (12.50) against full fine-tuning (32.50), per-task embeddings, and looping other layer ranges. Why looping works at all is left open: an MDL intuition, and "divine benevolence" as the honest answer.

**How ARC Prize framed it.** Not as symbolic modeling but as latent reasoning, next to GPT-6 Astra's: "Looped mdlARC reuses the same transformer layers before predicting the next cell. Vakde's 76M-parameter model, trained from scratch, scored 35.69% on the ARC-AGI-2 public leaderboard. You can run the code yourself." ([results post](https://arcprize.org/blog/arc-prize-2026-results-analysis#paper-awards))

**Assessment.** The real source of the gain is weight-shared depth, and the paper earns the claim with a controlled variable (loop versus no loop at fixed size, loop versus unique layers at greater depth) and an honest noise floor; every other component it proposes is inside seed noise. The fragile parts are the Kaggle number, which confounds the loop with data, fine-tuning and decoding changes and sits inside a recipe whose own SD is 3.7 points, and the per-task-embedding interaction, which is one seed each. Transfer beyond ARC is untested, but the mechanism is generic: a schedule tuple and a scalar, applicable to any decoder. For ARC Prize 2027 under Kaggle limits, the from-scratch line is not where the points are: the ranked entry finished private 36.67, rank 104, while Fields Model's coding agent took 91.25 and Lashen's distilled open 9B took 74.58. What should carry over is the loop as a component (looping the middle blocks of a small open model a team already fine-tunes, a cheap test with a clean ablation), the voting-consistency finding, and ARC Data Squeeze as the place to measure sample efficiency. If ARC-AGI-3 and later tracks stay interactive, a grid-to-grid predictor with no actions or memory across levels needs a harness around it, so expect this paper to shape architectures and papers more than 2027 leaderboard ranks.

### 3rd prize (USD 5k): OPINE-World

![OPINE-World's RHAE on 25 public ARC-AGI-3 games: 84.3 with GPT-5.5 and 78.4 with Opus 4.8, 58.2 without the Bayesian exploration layer, against 63.7, 50.2, 38.1 and 22.2 for other systems](/imgs/blogs/kaggle-arc-prize-2026-solutions-21.webp)

**Problem.** David Courtis, Wenhao Li and Scott Sanner (University of Toronto and Vector Institute) extend [WorldCoder](https://arxiv.org/abs/2402.12275), which synthesises a Python world model (transition plus reward) from interaction and plans in it. WorldCoder and its relatives learn fast, but only over a symbolic state someone hands them. On ARC-AGI-3 the ontology, the action semantics, the transitions, the reward and the goal are all withheld: the agent sees 64 by 64 frames, a level-advance reward and its own actions, and later levels add new objects. The paper's framing: programmatic approaches "are insufficient when the symbolic representation and goal are unknown and continually changing, and are intractable under large action spaces due to rigid planning heuristics." A second gap is exploration: existing ARC-AGI-3 harnesses "lack formal approaches to efficient, information-informed exploration." The Kaggle writeup puts the motivation more bluntly: "Unfortunately, LLMs fail badly when distinguishing correlation from causation in unfamiliar environments."

**Method.** [OPINE-World](https://arxiv.org/abs/2607.01531) keeps three linked models of each game.

*A natural-language model,* written by the agent as files: an ontology of object instances, types, properties and relations; qualitative, possibly competing mechanics; candidate goals and open hypotheses. It can hold a half-formed claim such as "colour x may be an important confounding variable for object y", which Python cannot.

*A programmatic model* in Python: a parser from frame to object records, a deterministic transition function, a reward written as a Boolean goal predicate, and a planner.

*A Bayesian belief state* $S_B$, the paper's novel part: empirical effect distributions per group of object transitions.

The loop has four steps. Observe: append each transition to a replay buffer, parse frames into objects, match objects across frames. Hypothesise: update $S_B$ and revise the language model. Synthesise and verify by counterexample-guided synthesis (CEGIS): the program must reproduce every past transition and reward, and every mismatch is a counterexample handed back to the synthesiser. An independent critic reviews replay-consistent code every 3 rounds for layout-specific constants and unsupported generalisation, and a static check rejects code that reads the replay file (so the model cannot pass by lookup). Act: once the program is consistent and the first level is cleared, plan toward reward; a plan either reaches reward or produces a counterexample ("goal-directed falsification"), and a live misprediction aborts it. Otherwise the agent runs an epistemic experiment chosen from the language model and $S_B$.

![Worked example of OPINE-World's Bayesian layer with illustrative counts and the paper's formulas (alpha 1, three effect types): a block-push group seen 8 times, 4 moved and 4 no change, has normalised entropy 0.851 and priority 6.81, ahead of a key group (8 times, all moved, 0.546, 4.37) and a wall group (3 times, 0.790, 2.37); splitting the block group on whether its left neighbour is a wall gives two pure subgroups of 4 at 0.725 each, an entropy drop of 0.126 above the 0.05 threshold, so the split is accepted](/imgs/blogs/kaggle-arc-prize-2026-solutions-32.webp)

*How $S_B$ works* (§3.2.2 and App. B.3 to B.5). Each object transition is grouped by key $j=(\tau, a, c)$: inferred object type, action, and context, where context is the sorted list of visible neighbour types within Chebyshev radius 1. The effect is the set of changed fields (plus `no_change`, `born`, `gone`). Each group gets a Laplace-smoothed Dirichlet posterior over effects (α = 1) and a normalised entropy η between 0 and 1. The logic: the games are deterministic, so a group whose outcome varies is evidence that the model is missing a variable. Groups are ranked by n times η, "largest total unexplained entropy", so a mixed group seen often outranks a mixed group seen twice. The top 3 go to synthesis, which may propose a split feature (a neighbour type at an offset, a pixel hash, a click offset) and keeps it if it cuts entropy by at least 0.05 and leaves a subgroup of 3 or more samples that is at least 95% one outcome. The figure above works one split with invented counts through the real formulas. Note that the actor's exploration order is a separate signal: per (type, action) it draws a Thompson sample from a Beta posterior on "the most common effect happens", and for model-declared fluents it uses an uncertainty of 1 minus the modal count over (n + 1). The n·η ranking steers what gets modelled; the Thompson order steers what gets poked.

*Settings.* Claude Opus 4.8 at high effort with a 1M-token context, and GPT-5.5 at high effort, in Docker with filesystem and network isolation from game source. Up to 2,000 actions per game, stopping early after a stall of more than 500 actions in a level. The official runs learn from raw colour-index frames; the repo notes that object records taken from engine source were used for ablations but "not enabled in the official ARC-3 leaderboard submission". No training, no demonstrations. Prompt length is not stated.

**Results and ablations.** Main table ([paper Table 1 and Table 7](https://arxiv.org/pdf/2607.01531), RHAE on the 25 public games; comparators all on GPT-5.5 high):

| System | Mean ± SE | Levels | Games completed |
|---|---|---|---|
| OPINE-World, GPT-5.5 | 84.3 ± 3.5 | 176/183 | 21/25 |
| OPINE-World, Opus 4.8 | 78.4 ± 6.3 | 160/183 | 20/25 |
| No $S_B$, Opus 4.8 | 58.2 ± 8.3 | 126/183 | 12/25 |
| baseline1 (Rodionov, executable world models) | 63.7 ± 7.4 | 146/183 | 14/25 |
| NOOA (self-reported aggregate) | 50.2 | 118/183 | n/a |
| DreamTeam | 38.1 ± 7.6 | 98/183 | 6/25 |
| Continual | 22.2 ± 5.9 | 86/183 | 5/25 |

The base models alone score 1.5% (Opus 4.8) and 0.5% (GPT-5.5). The README adds that rate limits closed 5 games' scorecards early on the Opus sweep, and the authors put their "true score" between 78.4 and 92.1; that range is their extrapolation, not a measurement.

The $S_B$ ablation ([Table 9](https://arxiv.org/pdf/2607.01531), one paired run per game, Opus 4.8 high):

| Measurement | Value |
|---|---|
| Full vs ablated mean RHAE | 78.40 vs 58.16 |
| Mean paired difference | 20.24 (SD 29.45, d_z 0.69, Wilcoxon p = 0.000427) |
| Levels completed | 160 vs 126 (34 more, 0 levels only the ablation cleared) |
| Completion-rate difference | 18.6 points, bootstrap 95% CI 8.0 to 31.0 |

![Per-game levels cleared by OPINE-World with and without the Bayesian layer on the 9 games where they differ: g50t 7 vs 0, tn36 7 vs 1, dc22 6 vs 2, wa30 9 vs 3, sc25 6 vs 3, cn04 6 vs 4, sp80 6 vs 5, s5i5 4 vs 2, su15 9 vs 7; across them the full system observed 920 unique effects against 449 and repeated action sequences 6.0% of the time against 14.4%](/imgs/blogs/kaggle-arc-prize-2026-solutions-43.webp)

Why the ablation loses ([Table 3](https://arxiv.org/pdf/2607.01531), the 9 games where level counts differ):

| | Full | No $S_B$ |
|---|---|---|
| Levels cleared | 60 | 27 |
| Unique effects observed | 920 | 449 |
| Share of observed effects modelled | 99.9% | 96.4% |
| Repeated action sequences | 6.0% | 14.4% |

This is the paper's key diagnostic. Without $S_B$ the agent models almost everything it sees (96.4%); it just sees half as much and repeats itself more than twice as often. The loss comes "from weaker acquisition of evidence rather than modeling failure". Hand-checked ablation runs show the patterns: repeated narrow search (su15, g50t, dc22, sk48), attention stuck on familiar objects (wa30, ar25, m0r0), essential frame information overlooked (cn04, sc25, tn36).

Volume is not the point ([Table 8](https://arxiv.org/pdf/2607.01531), all at a 400-action cutoff):

| Condition | RHAE | Levels | Games |
|---|---|---|---|
| Full system | 65.97 | 141/183 | 13/25 |
| $S_B$ ablated | 52.96 | 115/183 | 8/25 |
| ε-greedy (ε = 0.1, random objects) | 39.49 | 106/183 | 7/25 |

Random extra exploration is worse than none. The value of $S_B$ is in targeting.

Program structure and the language model (RQ2 and RQ3, Opus 4.8 low effort, mostly one game, g50t, with engine-supplied object records):

| Condition | Held-out exact match, 100k g50t trajectories (Table 13) | Lines changed for a local rule edit, M1 (Table 15) |
|---|---|---|
| Full system | 83.9 ± 9.3% | 4.8 |
| Monolithic program | 73.2 ± 16.5% | 314.4 |
| Type-restricted (object-oriented) | 64.4 ± 23.6% | 229.6 |
| No $S_B$ | 71.6 ± 11.9% | n/a |
| No persistent language model | 66.9 ± 18.5% | n/a |

| Five-game NL ablation (Table 17) | Full | No NL, comments kept | No NL |
|---|---|---|---|
| RHAE | 55.8 | 37.7 | 17.2 |
| Levels | 4.4 | 3.4 | 2.4 |
| Synthesis tokens per level | 5.7M | 9.2M | 12.3M |

Organising transition rules by $S_B$ groups makes a local change (rotate a sliding door's mapping by 90 degrees) a 4.8-line edit in 2 rounds instead of 230 to 314 lines in 5. The surprise the authors flag: the most object-oriented structure is the least accurate, because coupled effects resist being assigned to one object. The advantage mostly disappears for M2, new mechanics at a level transition, which is the case ARC-AGI-3 actually stresses. Removing the persistent language model cuts RHAE from 55.8 to 17.2 while doubling synthesis tokens.

Against WorldCoder on its own MiniGrid and Sokoban tasks (Table 2, GPT-6 Luna low for both, 6 runs, actions relative to optimal), OPINE-World is far more efficient in the first episode (DoorKey 1.06 vs 2.45, 2-box Sokoban 3.11 vs 7.83) and solves UnlockPickup and BlockedUnlockPickup, where WorldCoder's planner timed out at 24 hours. WorldCoder still masters 2-box Sokoban (12.0 vs 16.7 episodes) and DoorKey (11.0 vs 13.3) in fewer episodes.

Reading the numbers soberly. The 20.24-point effect is one run per game with a paired SD of 29.45, and the writeup itself warns that "Inter-run variance can shift results by up to 15 points in either direction": the sign is credible, the size is loose. The gain is concentrated in nine games (g50t 61.7 vs 0.0, wa30 100 vs 5.0, tn36 68.4 vs 3.6, dc22 82.4 vs 14.3); most others tie, and on sb26 the ablation wins (100 vs 89.8). The model matters as much as the method: GPT-5.5 adds 5.9 points over Opus 4.8 on the same harness, and over baseline1 on the same GPT-5.5 OPINE gains 20.6, but baseline1 still wins g50t (100 vs 70.8) and ls20 (98.3 vs 86.0). "On games completed by both OPINE-World and the strongest comparator, the main advantage is level completion rather than efficiency."

**Code.** [github.com/david-courtis/opine-world](https://github.com/david-courtis/opine-world), about 19k lines of Python, with **no licence file** (GitHub reports none), so I paraphrase rather than quote. The $S_B$ core is `src/opine_world/synth_loop/epistemic.py` (lines 474 to 503 at commit `04d8acd`); the loop, CEGIS and repair gate are in `engine.py` (6.6k lines). Pseudocode of the entropy ranking:

```python
# paraphrase of epistemic.py L465-503 (no licence; not a quote)
E = max(2, number_of_distinct_effects_seen)      # alphabet size, m_min = 2
for (obj_type, action, context), counts in groups.items():
    n = sum(counts)
    q = [(1 + c) / (E * 1 + n) for c in counts]   # Dirichlet, alpha_0 = 1
    q += [1 / (E + n)] * (E - len(counts))        # unseen effects keep mass
    eta = clip(entropy(q) / log(E), 0, 1)         # normalised entropy
    rows.append((obj_type, action, context, n, eta, modal_count / n))
eta_total = sum(n * eta) / sum(n)                 # archived as "ontology error"
rows.sort(by = -(n * eta))                        # most unexplained entropy first
```

The first line keeps the alphabet at least 2 so a group seen once still has a defined entropy. The smoothing loop is the posterior predictive of Eq. 23; the unseen-effect term matters, because a group that has only ever done one thing still carries some uncertainty about effects seen elsewhere (that is why a pure group of 4 in the figure sits at 0.725, not 0). The aggregate η is what the agent logs as its ontology error. The final sort by n times η is the synthesis priority. The code also computes a heuristic score and a UCB score next to the Thompson score, which the paper does not describe. The Kaggle-specific code (`src/opine_world/kaggle/`) is not on GitHub; it exists only inside the [notebook's](https://www.kaggle.com/code/davidcourtis/opine-full-world-128k-validation) embedded zip.

**Budget.** Up to 2 billion cumulative tokens for a single environment. The GPT-5.5 run used 17.6B input and 19.9M output tokens: USD 17,334 for 25 games, USD 693.36 per game, against USD 744 for baseline1 and USD 17.85 self-reported by NOOA. Synthesis took 174 hours across the full-system runs. The Opus sweep ran on four Claude Max accounts, about USD 800 in subscriptions. Score under a wall clock ([Table 18](https://arxiv.org/pdf/2607.01531), GPT-5.5): 38.9 at 2 hours, 50.0 at 3, 58.7 at 4, 82.9 at 8, against NOOA's 50.2 at 2 hours. The Kaggle port ran Qwen3.8-Flash-Next at 4 bits (Intel AutoRound w4a16) with a speculative-decoding drafter on SGLang through Daniel Franzen's launcher, 128K context including 16K output, 10 concurrent requests, on one RTX PRO 6000.

**What it admits, what failed.** Deterministic, discrete environments only: mixed outcomes are read as missing variables, which breaks under real stochasticity. Replay consistency says nothing about unvisited states. Entropy cannot tell a missing variable from an object-pairing error or hidden state. $S_B$ can misfire: on tr87 the agent chased uncertainty unrelated to the goal, and "A decrease in ontology error does not necessarily mean that the agent is closer to solving the level." "We do not claim that OPINE-World is superior under highly limited compute and time constraints." The Kaggle run confirms it: "Our competition run ended after 35 minutes, for an unknown reason ... Despite daily retries, no submission completed the full 9 hours. However, we acknowledge that our system does poorly under these stricter time constraints." The team's best scored-track result was 7.54 private (rank 2,265 of 4,926), 4.63 public.

**How ARC Prize framed it.** "Our third-place paper winner, OPINE-World, built a Python model of each game. When the next move broke a prediction, the agent revised its rules."

**Assessment.** The real source of the gain is not the Python world model, which both the ablation and baseline1 also have, but the count table that tells the agent where its model is blind. The ablation proves it cleanly: same modelling quality (96.4% vs 99.9% of observed effects), half the evidence, twice the repetition, 34 fewer levels; and undirected ε-greedy exploration does worse still. That makes it the formal version of what Tufa Labs' scored-track winner did informally with `world_model.py`, and it explains the last dance's puzzle, where three world models cleared no extra levels: a world model pays only when something steers exploration toward what it cannot yet explain. It is fragile in two ways. The evidence is one run per game with variance the authors put at 15 points, and the structural results come from one game with engine-supplied objects. And the method's cost profile (USD 693 and up to 2B tokens per game, 38.9 at 2 hours on a frontier model) is the opposite of what Kaggle allows, which is why the port never finished. For ARC Prize 2027 the split is clear. The $S_B$ table is nearly free at inference (a dictionary keyed by type, action and neighbours, plus an entropy) and could be dropped into any duck-lineage Flash-Next harness as an exploration priority in the prompt; I would expect something like it in next year's winners. The full loop of CEGIS re-synthesis over a 1,000-line engine with 30-plus synthesis rounds will not fit 9 hours on one GPU unless synthesis frequency is cut hard, and the scored-track winners this year spent that budget on throughput instead.

### Honourable mentions (USD 2.5k each)

Eight papers received USD 2,500 each. Neither the thread nor the results post says a word about any of them beyond a link, so the case for each has to be read out of the paper itself. The first three are about ARC-AGI-3 agents (memory, diagnosis, world models), the next three about models and data for ARC-AGI-2, and the last two are the papers of the two teams that won the scored tracks.

#### Daniel Franzen: Efficient Long Context for ARC-AGI-3

Daniel Franzen's [Efficient Long Context for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/efficient-long-context-for-arc-agi-3) (subtitle "Cache reuse, compute allocation, and perception in the Duck harness", CC BY 4.0, sole author) is the paper behind the notebook most ARC-AGI-3 teams started from. It condenses his longer [Milestone 2 writeup](https://www.kaggle.com/writeups/dfranzen/arc-agi-3-milestone-2), which holds the full serving table and the list of things that did not work; the numbers below cite whichever of the two states them.

**Problem.** Tufa Labs' [Duck harness](https://github.com/Tufalabs/duck-harness) lets one model play a game through a Python tool and appends every prompt, thought, tool call and output to one growing history. When that history hits the context limit, Duck trims it right after the system prompt. That changes the prefix, so the cached prefix is lost and the whole history is prefilled again. On a fixed Kaggle budget this makes long context expensive, and fixed per-game budgets cannot move time from finished games to stuck ones. Franzen's abstract states the result up front: "Long-context retention substantially improved ARC-AGI-3 performance in an extended Duck harness and had the largest effect among the ablated components." A second gap is perception: "Long context cannot preserve evidence the agent never receives", meaning the animation frames between actions.

**Method.** The agent loop is Duck's, unchanged: the model inspects grids, computes and acts through Python. The model is Qwen3.8-Flash-Next with no training or fine-tuning ("I did not train or fine-tune the models"), served as Intel's W4A16 AutoRound weights with a quantised MTP draft (3 speculative steps) on a patched SGLang fork, one RTX PRO 6000. He reached it through Qwen3.6-27B and Qwen3.8-27B; "each switch brought a substantial improvement", with no numbers given. The serving settings that matter:

| Setting | Value |
| --- | --- |
| Parallel game streams | 10 |
| Harness context window | 131,072 tokens (128 Ki) |
| Configured drain per trim | 59,392 tokens (58 Ki) |
| Max output per request | 12,288 tokens |
| KV cache | FP8 E4M3; 60 Mamba-state slots |
| Sampling | temperature 0.7, top-p 0.95, top-k 20 |
| Tool output budget | about 3,072 tokens, middle-truncated |

Source: [Milestone 2 writeup](https://www.kaggle.com/writeups/dfranzen/arc-agi-3-milestone-2), section 1 and 4.

Five mechanisms make that context affordable, each answering one way the cache gets lost:

- *Blockwise trimming.* Once history exceeds the window, drop a 58 Ki block instead of just enough to fit. A trim always invalidates the prefix; dropping a big block means the next dozens of requests share one prefix instead of each forcing a re-prefill. He also fixed the size estimate, which had counted base64 PNGs as text; image tokens now come from dimensions and patch layout.
- *Active-game admission.* Only 10 games are active, matching the server's request limit, and a game keeps its slot across tool calls (usually under a second). A game waiting in the server queue is a game whose prefix may be evicted.
- *Recurrent-state retention.* Flash-Next is hybrid attention plus Mamba layers, so a prefix hit needs both the attention KV and a recurrent-state checkpoint at that position. The serving patch keeps only the final prefill checkpoint (context is never cut from the end, so intermediate ones are dead weight), one cold-start checkpoint at the end of the system prompt, and refreshes the end-of-prefill checkpoint to most-recently-used when its decode finishes so Python execution time does not get it evicted. The prefill checkpoint is kept even though a decode-end one exists because re-tokenisation may not reproduce the generated tokens exactly.
- *Function retention.* Functions the model defines are restored across calls and levels for the whole game; ordinary variables are discarded.
- *A shared scheduler.* All games start at once and a priority queue admits up to 10; games re-enter the queue at trims, the natural handover point because the prefix is already invalid. Priority is P = (S_current + f · S_future) · p_solve, where S_current is level times an action-efficiency term, S_future is 8, 7, 5 or 0 for three-plus, two, one or zero levels left (his words: "heuristic continuation values, not fitted completion probabilities"), f fades from 1 to 0 over the final 20% of runtime, and p_solve = 0.25 · 2^-(a/115)² + 0.75 · 2^-(t/62000)² decays with actions a and generated tokens t on the level. The shape came from 725 earlier level attempts (557 completed, 168 not), where "a Gaussian-shaped falloff fit those curves better than an exponential".

Perception changes sit on top: deduplicated animation frames and a textual timeline as REPL variables, boards upscaled 4x to 10x, difference images, the fatal frame kept, a `frame_diff()` helper, UNDO exposed, and guards against no-op batches. Structured world-model notes were switched off; the model's reasoning is retained "as in the original Duck harness".

![Blockwise trimming on a single game stream: Duck's trim-to-fit re-prefills almost every request once history passes 131,072 tokens, while dropping a 59,392-token block lets the following requests reuse one cached prefix; 93.43% of prompt tokens were served from cache in an earlier run](/imgs/blogs/kaggle-arc-prize-2026-solutions-35.webp)

**Results and ablations.** Every row below is the 25-game demo set, each game played four times (100 game instances), 484 minutes per configuration, same hardware ([paper, "Results and ablations" table](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/efficient-long-context-for-arc-agi-3)):

| Configuration | Change from milestone baseline | Demo score |
| --- | --- | ---: |
| Milestone baseline | none | 46.49 |
| Shorter context | 64 Ki window, proportionally reduced 26 Ki drain | 27.75 |
| No animation access | remove frame and timeline access and hints | 45.13 |
| No UNDO exposure | UNDO not offered | 45.82 |
| FIFO scheduler | queue by arrival at the same handover points | 46.21 |

![Franzen's ablation on the 25 public games: cutting context from 128K to 64K drops the demo score from 46.49 to 27.75, while removing animation, UNDO or the priority scheduler costs at most 1.36 points](/imgs/blogs/kaggle-arc-prize-2026-solutions-22.webp)

The cache work is argued by serving telemetry, not by an ablation of its own ([Milestone 2 writeup, section 2](https://www.kaggle.com/writeups/dfranzen/arc-agi-3-milestone-2); earlier demo run at 120 Ki window, 52 Ki drain):

| Metric | Earlier demo run |
| --- | ---: |
| Prefix cache fraction, token-weighted | 93.43% |
| P90 effective prefill throughput | 10,552.6 tok/s |
| P90 aggregate decode throughput | 836.6 tok/s |
| Prefill share of time | 15.25% |
| Long-prompt cache misses (over 62k tokens, under 10k cached) | 1 of 3,248 |

Read the ablation narrowly. Halving context cost 18.74 points, far outside any plausible run-to-run noise, and the milestone config still kept 95% of the 64 Ki config's decode speed (667.9 against 702.9 tok/s). That is the paper's one firm claim: long retained context matters, and the cache machinery is what makes it cost only 5% of throughput. The 64 Ki arm also shrinks the drain to 26 Ki, so it is "half context with a matching trim policy", not context alone. Everything else is small: -1.36 for animation, -0.67 for UNDO, -0.28 for FIFO. Each row is a single 100-instance run with no seeds or intervals, and the other ARC-AGI-3 writeups report several points of rerun noise, so the UNDO and FIFO deltas are inside the noise and animation probably is too. Franzen says as much: these pieces "appeared more beneficial on the hidden competition set than in the demo ablations. However, submissions often changed several components at once." The FIFO arm removes only the priority ordering; the shared budget and handover points stay.

**Code.** [da-fr/arc-agi-3-solution](https://github.com/da-fr/arc-agi-3-solution), Apache-2.0: the modified Duck harness, the SGLang build script and the patches. The exact scored config lives in the [public notebook](https://www.kaggle.com/code/dfranzen/arc-agi-3-milestone-2-solution?scriptVersionId=354090904); "repository defaults alone do not reproduce it". The core of the scheduler, from [`priority_scheduler.py` L97 to L126](https://github.com/da-fr/arc-agi-3-solution/blob/10882e332d883af3e61616df8c8a17d03a328a75/ARC3-Inference/inference/agent/priority_scheduler.py#L97-L126):

```python
    level = max(1, state.level)
    total_levels = parse_total_levels(getattr(state, "total_levels", None)) or 10
    actions, tokens = max(0, state.actions), max(0.0, state.tokens)
    pace = min(2.0, max(0.5, state.cost_multiplier))
    efficiency = (human_actions / (human_actions + actions)) ** 2
    current_value = level * efficiency
    if normalize_score:
        # Normalize immediate reward A to a ten-level reference (sum 1..10).
        # B is a separately chosen continuation value, not normalized reward.
        current_value *= 55.0 / (total_levels * (total_levels + 1) / 2)
    if endgame and tail_fraction is None:
        # Preserve the original arithmetic when normalization is disabled.
        value = (
            level * 0.25 + current_value if normalize_score
            else level * (0.25 + efficiency)
        ) / pace * 100
    else:
        if tail_lookup == "remaining":
            index = min(total_levels, level) - 1
            tail = TAIL_LOOKUP_REMAINING[total_levels][index]
```

The first four lines read the game's state: current level, the public level count (fallback 10), actions and tokens spent on this level. `efficiency` is the ARC-AGI-3 scoring shape, (human/(human+agent))², with 25 as the human-action reference in the paper's formula, so the value of finishing a level falls as the agent wastes moves. `current_value` multiplies by the level number because later levels weigh more, then normalises to a ten-level game (55 is 1 + 2 + ... + 10) so short and long games compete fairly. The `endgame` branch keeps an older formula for backward compatibility. The `"remaining"` lookup is the 8/7/5/0 continuation table the submission used; the code then multiplies by the solve-chance term described above. The docstring is candid: "The likelihood proxy is heuristic, not a calibrated completion probability."

**Budget.** The contest run took 532 minutes for 110 games on one RTX PRO 6000. Development used Kaggle plus about 150 rented GPU-hours on the same card, inference only. No dollar figure and no token totals for the final run are published.

**What it admits.** Model-written summaries in place of rolling context did not beat plain rolling context, and generating them costs inference time; this was not studied systematically. Structured world-model updates were often parsed wrong and reinserted stale facts, so the best fix was switching them off. Composite animation images hurt some games; resume-prompt variants, automatic timeline insertion, stronger verification hints and several repeated-state guards gave no clear gain. The no-op test excludes a 4-cell border and can miss edge interactions. No controlled competition-set ablation was possible under submission limits. The Mamba patch header says "Validated on source/control-flow tests only; GPU integration testing is pending", even though it ran in the scored notebook. Transfer beyond ARC-AGI-3 is untested.

**Results on Kaggle.** The released notebook scored 27.89 on the ARC-AGI-3 public leaderboard and won first prize at Milestone 2. In the final scored track his team, The ARChitects, finished private rank 18 (47.23); solo on ARC-AGI-2 he finished private rank 19 (77.64).

**How ARC Prize framed it.** The results post lists the paper among the eight honourable mentions with no description or numbers.

**Assessment.** The real source of the gain is long retained context, and the real contribution is making it cheap on one GPU: a trim policy with hysteresis, admission control matched to the server, and the observation that a hybrid attention plus SSM model needs its recurrent-state checkpoint kept alive for prefix caching to work at all. None of that is ARC-specific. Any long-running agent on a fixed GPU (coding agents, browser agents) pays the same re-prefill tax, and any 2027 open model with linear-attention or SSM layers will hit the same checkpoint-eviction trap. The scheduler and perception pieces are within noise on the demo set and should be re-tested before anyone copies them as gains. The evidence that it mattered is downstream: the notebook became the public baseline many teams forked, and the Idea Gap paper below uses it unmodified as the agent under study. For ARC Prize 2027 under Kaggle limits this is table stakes rather than an edge. The open problem it leaves is what to retain when context runs out, which Franzen's summary experiments did not crack.

#### Null Hypothesis Enthusiasts: The Idea Gap

[The Idea Gap: Why Open LLM Agents Fail New Environments](https://github.com/maestrosatyam/arc-prize-2026/blob/v1.0/papers/the-idea-gap.pdf), by Satyam Dwivedi and seven co-authors (team Null Hypothesis Enthusiasts; condensed as a [paper-track writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-idea-gap-why-open-llm-agents-fail-new-env)), is the best-designed experiment of the track. It builds no new solver. It takes Franzen's public Milestone 2 agent unmodified and asks, level by level, what it was missing.

**Problem.** The abstract: "When a language-model agent fails an unseen task, the score does not say what was missing: context, tools, time, a world model, a larger model, or the idea." Single runs cannot answer it. One public ARC-AGI-3 game's score has a median standard deviation of 16.4 points over four passes, and two byte-identical ARC-AGI-2 submissions of theirs read 34.31 and 29.31.

**Method.** The agent (P0) is Franzen's notebook: Flash-Next W4A16 with an MTP draft, 10 streams, 131,072-token context, retained functions, one RTX PRO 6000. On the 25 public games it scores 48.96 over 4 passes (pass means 51.4, 52.1, 45.2, 47.1); the 4-pass mean has a standard deviation of about 2.2 points.

The fixture is the contribution. From one seeded P0 run they took 35 failed level attempts: 10 in the five games that score below 20 in every run, plus every failure at level 6 or later. Each is cut half-way through the actions P0 spent on that level, snapped back to the last turn boundary (median 26 replayed actions). The prefix is replayed through the harness's own action path with zero generated tokens, and the board matched exactly in 35 of 35 cases locally and on the competition wheels. The conversation at the cut is restored from P0's request log (median 59 messages), and the latest definition of every function the model wrote is re-executed (median 21 functions). Each continuation gets 80 actions or 15 minutes (doubled: 160 and 30; quadrupled: 320 and 60), and the outcome is binary: was the level cleared.

Three reference arms make the readings interpretable. The *floor* is the unchanged agent sampled repeatedly (5 samples at 15 minutes, 4 at 30). The *ceiling* tells the agent the level's key idea in one message at the restore point. The *placebo* is a block of true core rules of the same game that shares no content word with the idea, length-matched within 20%, in the same message position. Ground truth came from the game source: 794 rule statements for all 25 games, 629 checked on the engine (547 pass, 82 marked inspect, 0 failures), written before the failure dossiers were read. Every run after the first had its arms and decision rule written down beforehand, from the fifth run on as a committed [frozen rule file](https://github.com/maestrosatyam/arc-prize-2026/blob/v1.0/DECISION_RULES_ARC3.md). Statistics are exact McNemar on paired discordant counts, Fisher's exact, permutation tests and game-level bootstrap. Their power analysis is honest: a single 35-case arm detects a gain only around +22 points at 80% power.

**Results and ablations.** First, the diagnosis (paper Table 2): each failure was labelled by whether P0 had stated the key insight.

| Label | Failures | Cleared unchanged, 30 min | Cleared by any of 8 early arms |
| --- | ---: | ---: | ---: |
| Stated the key idea | 11 | 11 | 11 |
| Mechanics right, idea missing | 22 | 3 | 8 |
| Mechanics wrong | 2 | 0 | 0 |

In 22 of 35 failures the agent had the mechanics right and missed the level's key idea. Those 22 "mechanics-only" levels are the test set for everything else. The main arm table, cut to the rows that matter (paper Table 1; clears of 35 stuck states, and of the 22 mechanics-only):

| Arm | Budget | Cleared of 35 | Of 22 | Reading |
| --- | --- | ---: | ---: | --- |
| Unchanged, five samples | 15 min | 9, 11, 6, 5, 7 | 3 each | floor |
| Unchanged, four samples | 30 min | 14, 14, 18, 17 | 3, 7, 8, 8 | floor |
| Unchanged | 60 min | 21 | 10 | time compounds |
| Fresh start, no conversation or functions | 15 min | 1 | | below floor, p 0.008 |
| Probe-first prompt / timeout repair / rule card | 15 to 30 min | 5 / 6 / 14 | | inside floor |
| Reasoning effort low | 15 min | 7 | 2 | inside |
| Told the key idea, two runs | 30 min | 20, 23 | 12, 12 | above, pre-set replication rule met |
| Told the key idea | 60 min | 29 | 17 | above time alone, p 0.039 |
| Placebo | 15 / 30 min | 10 / 18 | 4 / 9 | top of floor range |
| Self-proposed ideas (same model) | 30 min | 17 | 6 | inside; full key use 0 of 24 |
| 27B of the same family | 30 min | 0, 0 | 0, 0 | below; rarely commits to a move |
| World-model tools, verification enforced | 30 min | 16 | 8 | inside; 10 of 90 verify calls ok |

![Time and the idea add on the 35 stuck states at the same restore points: the unchanged agent clears 15.75 on average at 30 minutes and 21 at 60, told the key idea it clears 21.5 and 29, and a length-matched placebo clears 18 at 30 minutes](/imgs/blogs/kaggle-arc-prize-2026-solutions-37.webp)

Then the generalisation test on clean level starts (paper Table A3, 157 public levels with an engine-verified idea, 30 minutes, 160 actions):

| Levels | Unchanged | Self-written idea | Placebo | Told the idea |
| --- | ---: | ---: | ---: | ---: |
| All 157 | 90 | 76 | | 116 |
| The 146 with a placebo text | 81 | 69 | 91 | 107 |
| Tokens per action (146) | 2,078 | | 1,996 | 1,615 |
| Actions per minute (146) | 1.99 | | 2.06 | 2.84 |

![The Idea Gap: from 157 clean level starts the agent clears 90 unchanged, 116 when told the level's key idea and 76 with ideas it wrote itself; with a placebo arm, 107 versus 91 versus 81](/imgs/blogs/kaggle-arc-prize-2026-solutions-27.webp)

Full games (paper Table B3, 25 games by 4 passes): showing each level's key idea once raised the score from 48.96 to 66.06 (+17.11, 22 of 25 games higher, bootstrap interval +10.6 to +24.1). Every deployable variant scored below P0: a computed mechanics summary 46.83, other teams' solved-level memory 45.69, scheduler changes 46.87, 12 streams instead of 10 42.87, world-model tools 45.42.

Interpretation. Two levers move clears everywhere, and they add: time and the idea. The told idea also changes behaviour: fewer tokens per action, more actions per minute, fewer runs that hit the wall (38 against 65 of 146). In their words, "What the idea buys is not fewer tokens; it is a shorter route." Everything else, including context handling, repair prompts, effort, cross-game libraries and offered world models, stays inside the floor range, which with 35 cases is a bound, not a proof of zero. The content claim is weaker than the headline. On the stuck states the told idea beat the placebo 7 to 5 discordant (p 0.77) at 15 minutes. On level starts the margin over placebo is 16 levels with p 0.011, missing its own pre-set threshold of 0.01, so the authors report it rather than claim it. A same-length rule text recovers about 38% of the level-start gain; the authors say "rule-shaped text recovers part of the gain" without naming why. The full-game +17.11 has no placebo arm and uses ideas written from game source, which hidden games do not have. Surprises they report: self-written ideas hurt (76 against 90, p 0.034); a larger same-family 27B cleared nothing; and a perfect engine simulator was worth more after the idea (+4 levels) than before it (+2.5).

**Code.** [maestrosatyam/arc-prize-2026](https://github.com/maestrosatyam/arc-prize-2026), code MIT-0, data CC BY 4.0, with the 35 case bundles and the engine-checked rules. The cut and restore rules, from [`arc3_recovery_prepare.py` L96 to L212](https://github.com/maestrosatyam/arc-prize-2026/blob/v1.0/scripts/arc3_recovery_prepare.py#L96-L212):

```python
def cut_point(actions: list[dict], level: int) -> dict:
    """A_start, n_spent and cut_nominal for the failed level from the action events."""
    before = [a for a in actions if a["level_before"] < level]
    on_level = [a for a in actions if a["level_before"] == level]
    a_start = len(before)
    n_spent = len(on_level)
    if n_spent < MIN_SPENT_FOR_HALF:
        cut = a_start
    else:
        cut = a_start + n_spent // 2
    return {"a_start": a_start, "n_spent": n_spent, "cut_nominal": cut}

def find_restore(records: list[dict], cut_nominal: int) -> dict | None:
    """Last opener request whose action count (record action - 1) is <= cut_nominal."""
    best = None
    for r in records:
        if r.get("event") != "request":
            continue
        if int(r.get("request_index_within_turn") or 0) != 1:
            continue
        count = int(r.get("action") or 1) - 1
        if count <= cut_nominal:
            best = r
    return best
```

`cut_point` splits P0's action log into actions before the failed level and actions on it, then cuts half-way through the latter, or at the level start if fewer than 4 actions were spent (`MIN_SPENT_FOR_HALF = 4`). `find_restore` walks the request log and keeps the last request that opened a turn (`request_index_within_turn == 1`) at or before the cut, which is the snap-back to a turn boundary. The replay prefix then ends at that request's action count, so, as the module docstring says, "the restored conversation and the restored board agree". The replay itself calls `game.execute_action(action, generated_tokens=0, uncached_input_tokens=0)`, so it costs no model tokens.

**Budget.** A public-game run takes about 8.2 GPU-hours on one RTX PRO 6000; the first four 35-case continuation runs took 108 to 190 minutes each and later ones 2 to 4 hours. No proprietary model was called and no dollar figure is given. P0 spends about 175k tokens per game-pass at 10 streams.

**What it admits.** One model family, one harness, one benchmark whose public games ship with source. Most arms are single 35-case runs. Rule-discovery labels come from one labeller who was not blind to outcomes. The self-written arm rejects one writer, not self-written ideas in general. One of their own leaderboard entries scored 0.00 because model load took 25 to 30 minutes and no action was sent within 15. Their best scored entry, the FP8 build, read 30.26 public; on the final ARC-AGI-3 leaderboard the team placed private rank 359 (34.45).

**How ARC Prize framed it.** The results post lists it among the honourable mentions without description; the year's theme is "Year of Symbolic Modeling", and this paper is the clearest measurement of the missing piece the post points at for ARC-AGI-4, ideas "around creation, curation, and invention".

**Assessment.** The real contribution is the method: replay to an exact state, restore the agent, branch into floor, placebo and ceiling arms. It turns 16-point game-level noise into paired level readings, which is exactly what a team with one Kaggle submission a day lacks, and it works on any deterministic engine. The central finding (open agents get the mechanics but not the idea; time and the idea add) is consistent with the last dance's oracle test elsewhere in this post (85.7 with rules and hints, 64.4 without). The fragility is the ceiling: the ideas come from source code that hidden games do not expose, and their margin over a placebo is marginal, so part of the gap may be prompt shape rather than content. For ARC Prize 2027 under Kaggle limits the deployable advice is the paper's build order: "Per-game token budget first," then a way to find the idea, then a world model verified before planning. The scored track already competes hard on step one; no entry has shown step two, and this fixture (35 states, 22-level test set, 157 starts) is a cheap offline benchmark for whoever tries.

#### Third Intelligence: How Many Exposures Does a World Model Need?

Ku Onoda, Haruto Kawano, Shota Takashiro and Kohei Hayashi (Third Intelligence and the University of Tokyo) submitted [How Many Exposures Does a World Model Need?](https://storage.googleapis.com/kaggle-forum-message-attachments/3539657/54284/WARC_paper_track_2026.pdf), the awarded paper that stores what it learns about a new ARC-AGI-3 game in network weights, updated during play. Numbers below are from the paper-track PDF; the later [arXiv v2](https://arxiv.org/abs/2611.12324) reframes the headline metric and is not mixed in. The revision that followed the competition has its own paragraph after the closed-loop results.

**Problem.** World models are normally fitted on ten thousand to a hundred million interactions with the environment they model; ARC-AGI-3 asks for the rules of an unseen game from one play. The authors name two gaps. In-context and gradient-based adaptation have never been compared under one protocol, and nobody measures the adaptation itself, because "an agent's return confounds model learning with exploration and planning." Whole-frame accuracy is no help either: copying the last frame already gets 98.8% of cells right. Their question is the title: how many exposures to a new mechanic does a model need before it predicts that mechanic's effects?

**Method.** Two contributions, a benchmark and a model.

*MechEval* covers 20 of the 25 public games (five are excluded because their changes cannot be pinned to single objects). A codebook of 107 natural-language entries, written from game code and screen transitions and checked by two raters, is cut to 69 scored mechanics: 15 direct key, 16 direct click, 10 linked, 6 contact, 21 counters, 1 autonomous. The game programs are instrumented to log which mechanic fires on which objects, so occurrences come from the code, not from guessing at frames. The data is 279 human recordings truncated at the first completion of level 2: 29,893 transitions and 49,596 scored occurrences. The model replays the human actions and must predict each next frame *before* it trains on that transition. Accuracy is scored only on the cells inside the mechanic's object boxes that actually change. The headline metric, exposures to criterion (EtC), is borrowed from "trials to criterion" in animal learning: the first exposure count from which accuracy stays at or above 80% for every later exposure.

*WARC* reuses the [VARC](https://arxiv.org/abs/2511.14761) vision transformer (width 512, 10 blocks, 8 heads, 2 by 2 patches, rotary positions). Input is the last three 64 by 64 frames, patchified by a 3D convolution into 32 by 32 tokens; output is a 16-way colour distribution per cell. The current action conditions every block through adaptive layer norm initialised at zero, a click adds a learned vector to the clicked patch, and there is no game-ID token, so the model cannot memorise games by name. Total 35.3M parameters, 15.8M of them action modulation. Pretraining uses human recordings of 16 or 17 other games per fold (90k to 123k transitions, 51 rotated, flipped and recoloured copies each), Muon plus AdamW at 3e-4, batch 516, 30 epochs.

The test-time recipe is the core: after every valid transition, **20 gradient steps** of minibatch 8, drawn from the 10 newest transitions plus 20 older ones sampled at random, each as the original and its three rotations; Muon plus AdamW, constant lr 3e-4, weight decay 0.01, all parameters updated, optimizer state kept. The recent window teaches the mechanic just seen; the older sample keeps earlier mechanics from being overwritten. The recipe was picked on the five public games outside MechEval by a rule fixed in advance, so the evaluation games were not used for tuning. Inference is one forward pass per step (VARC voted over 510 views).

**Results and ablations.** Main result over 69 mechanics, mean of three test-time seeds ([PDF Table 1](https://storage.googleapis.com/kaggle-forum-message-attachments/3539657/54284/WARC_paper_track_2026.pdf)):

| Method | Acc. at k=0 (%) | Acc. all exposures (%) | EtC (exposures) | Never reach (%) | False edits (%) |
|---|---|---|---|---|---|
| Episodic retrieval | 0.1 | 32.9 | 109.0 | 76.8 | 0.08 |
| WARC (frozen) | 1.8 | 18.4 | 114.0 | 85.5 | 0.11 |
| WARC (scratch) | 3.9 | 35.0 | 105.0 | 51.2 | 1.15 |
| WARC (GRU) | 0.8 | 24.0 | 87.0 | 84.1 | 0.24 |
| DreamerV3 | 14.2 | 25.9 | 114.0 | 90.8 | 3.07 |
| **WARC** | 3.7 | **69.1** | **74.0** | **18.8** | 0.11 |

Four in five mechanics reach criterion, half within about 80 exposures; the frozen model reaches 10 of 69. The other two seeds sit within 0.3 points, and the gain holds in every fold.

![WARC with per-move weight updates predicts 69% of the cells a mechanic changes against 18% frozen, and lifts a graph explorer's RHAE from 0.15 to 0.46 where the frozen model reaches 0.18](/imgs/blogs/kaggle-arc-prize-2026-solutions-25.webp)

Ablations, change in points from WARC with paired 95% bootstrap intervals ([PDF Tables 2 and 11](https://storage.googleapis.com/kaggle-forum-message-attachments/3539657/54284/WARC_paper_track_2026.pdf)):

| Change | All exposures | Exposures 1 to 4 |
|---|---|---|
| No pretraining | -34.1 [-37.4, -31.3] | -28.2 [-32.2, -24.2] |
| Update every 5 transitions (same step count) | -1.7 [-2.6, -0.9] | -10.5 [-14.2, -7.0] |
| LoRA rank 64 instead of full update | -1.4 [-2.6, +0.2] | +3.8 [+2.1, +5.6] |
| Update last two blocks only | -4.6 [-5.6, -3.7] | -6.7 [-9.3, -4.1] |
| Update modulation layers only | -9.4 [-11.6, -7.4] | -7.2 [-10.0, -4.5] |
| No test-time augmentation | -1.1 [-1.9, -0.2] | -1.8 [-3.6, +0.1] |
| Add flips and colours | +0.3 [-0.9, +1.3] | +1.4 [-0.3, +3.1] |

![Change in mechanic accuracy when one part of WARC is removed: no pretraining costs 34.1 points overall and 28.2 in the first four exposures, updating every 5 transitions costs 1.7 overall but 10.5 early, updating only the modulation layers costs 9.4, LoRA rank 64 costs 1.4 overall but gains 3.8 early, augmentation changes stay within about 1.5 points](/imgs/blogs/kaggle-arc-prize-2026-solutions-39.webp)

The 51-point gap over frozen splits cleanly. Pretraining on other games carries about 34 points (scratch is 35.0). Updating every transition matters mostly early: batching five transitions into one 100-step update costs only 1.7 overall but 10.5 in the first four exposures. LoRA matches the full update (the interval touches zero), so the update does not need every weight, but it does need more than the last blocks or the action layers. Augmentation and step count are second order: doubling steps gives nothing, halving costs 1.5. Two controls make the result specific. Withholding a mechanic's own transitions from the replay drops it to 1.2 points below frozen while other mechanics lose only 3.4, so WARC learns mechanics, not "the game". A GRU state reading the same transitions reaches only 24.0 without updates, but 70.0 once updated, statistically tied with WARC. DreamerV3, which also updates, brings 9% of mechanics to criterion with a 3.07% false-edit rate. A surprise: learned moves make WARC predict walking through walls at the first blocked move (58% of unchanged cells kept, against 89% frozen) until about five exposures in.

Closed loop on the 25 public games, 10 seeds, first 1,000 actions, RHAE on the 0 to 100 scale ([PDF Table 3](https://storage.googleapis.com/kaggle-forum-message-attachments/3539657/54284/WARC_paper_track_2026.pdf)):

| Agent | Level 1 cleared (%) | Level 2 cleared (%) | RHAE |
|---|---|---|---|
| Random | 10.4 | 0.0 | 0.045 |
| StochasticGoose CNN | 18.4 | 0.0 | 0.099 |
| Graph explorer | 31.6 | 5.6 | 0.149 |
| Graph + WARC (frozen) | 34.4 | 4.4 | 0.181 |
| **WARC-Agent** | **46.0** | **8.4** | **0.455** |
| Graph + oracle world model | 61.6 | 26.8 | 1.392 |

The explorer is a simplified Rudakov state graph that ranks untried actions by how novel WARC's predicted frame is, with 20% random actions. RHAE over frozen is +0.27 [0.10, 0.48], but the level-1 gain, +12 points [-3, 27], includes zero, and WARC hurts in four games (cn04, ls20, sk48, sp80). The explorer ablations (Table 12) are too underpowered to rule out anything but large effects, and two ablated variants score higher; the authors refused to pick by score.

*What the post-deadline revision changes.* [arXiv v3](https://arxiv.org/abs/2611.12324v3) (21 December, after the awards) keeps the model and the test-time recipe but re-scores MechEval. Accuracy is now averaged over all exposures so far (a learning-curve area, LCA@k), and a mechanic counts as learned once that average stays at or above 70%, within 100 exposures. Under it WARC reaches criterion on half of the mechanics within 36 exposures and 62% within 100, more than twice any baseline. These figures are not comparable with the 80%-and-stay numbers in the table above. It also adds two baselines that the awarded PDF lacks, both tougher tests of the "weights beat context" claim ([v3 Table 8](https://arxiv.org/pdf/2611.12324v3)):

| Method (v3 metric, %) | LCA@10 | LCA@100 | Never reach criterion | False edits |
|---|---|---|---|---|
| AdaJEPA (latent world model, updated every move) | 12.5 | 22.2 | 91.3 | 1.41 |
| DreamerV3 | 22.2 | 27.1 | 98.6 | 3.07 |
| Qwen3.8-Flash, in context, no updates | 31.1 | 46.7 | 73.9 | 0.31 |
| WARC | 53.1 | 73.8 | 31.4 | 0.11 |

The LLM is the strongest baseline and keeps improving as its context grows, but stays 27 points short at exposure 100. It was run once, the others average three seeds. v3 also tests reuse: adapted on level 1 of one recording and then frozen, WARC predicts unseen moves and clicks better with more exposures, though new directions and new objects lag known changes at new places, and level 2 is harder still, clicks most of all. The closed-loop table is restricted to the 20 MechEval games (dropping the five used to choose the recipe): RHAE goes from 0.17 for the explorer to 0.21 with frozen WARC, 0.52 with WARC-Agent and 1.44 with an oracle. The reading is stronger than in the paper-track version, since a general LLM and another online-updated world model both fail to match it, but the closed-loop scores are still tiny in absolute terms.

**Code.** [github.com/third-intelligence/WARC](https://github.com/third-intelligence/WARC), CC0-1.0 (vendored VARC and the Rudakov explorer are MIT); weights on [Hugging Face](https://huggingface.co/third-intelligence/WARC), MechEval released as a [CC0 dataset](https://huggingface.co/datasets/third-intelligence/MechEval). The per-transition update, from [final_ttt.py](https://github.com/third-intelligence/WARC/blob/075424f7ce6a38385e8d98c94764193c7b62982b/agent/warc_model/final_ttt.py#L77-L106):

```python
def bank_update(p, *, newest=NEWEST, older=OLDER):
    """One update on the replay: the newest 10 transitions plus 20 older ones, each in its rotation views."""
    replay, rng = p.replay, p.rng
    chunk = min(newest, len(replay))
    raw = replay.tail(chunk) + replay.sample(int(older / newest * chunk), exclude_tail=chunk, rng=rng)
    data = base.expand_window_items(raw, num_color_permute=NUM_COLOR_PERMUTE, rng=rng,
                                    geometric_transforms=base.GEOMETRIC_TRANSFORMS_NO_FLIP)
    data = [data[(k // VIEW_COUNT) * VIEW_COUNT + rotation_slot(k % VIEW_COUNT)] for k in range(len(data))]
    p.model.train()
    total, steps, passes, skipped = 0., 0, 0, 0
    while steps < p.update_steps:
        rng.shuffle(data)
        for i in range(0, len(data), MINIBATCH):
            if steps >= p.update_steps:
                break
            mb = data[i:i + MINIBATCH]
            p.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(p.device.type, dtype=torch.bfloat16):
                logits, target = base._forward_dynamics(p.model, 3, mb, p.task_id, p.device)
            loss = base.ffp_loss(logits.float(), target)
            value = float(loss.detach())
            if not math.isfinite(value):
                p.optimizer.zero_grad(set_to_none=True)
                skipped += 1
                steps += 1
                continue
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(p.trainable, 1.)
            if not math.isfinite(float(norm)):
                p.optimizer.zero_grad(set_to_none=True)
                skipped += 1
```

Lines 3 to 5 build the replay draw: the newest `chunk` transitions plus a random older sample scaled to the replay size, so with fewer than 10 transitions seen the draw is proportionally smaller than 10 plus 20. Lines 6 to 8 expand each transition into its views and keep only the rotation slots (the constants at line 36 of the file are `10, 20, 20, 8, 3e-4, 0.01`). The loop runs exactly `update_steps` (20) minibatches of 8, reshuffling when the data runs out, with bfloat16 autocast and the same per-cell cross-entropy as pretraining. The two `isfinite` guards skip a step on a non-finite loss or gradient norm instead of corrupting the weights mid-game; elsewhere the file disables test-time training for the rest of a game if weights go non-finite.

**Budget.** Pretraining takes 13 to 20 hours per fold on six RTX PRO 6000 GPUs; no dollar or token figures are given. At test time WARC costs 0.74 s per action in key-only games on one RTX PRO 6000, mostly the 20 gradient steps. The Kaggle notebook gave 8.6 of the 9 hours to games, about 280 s and 380 actions per hidden game, fewer in click games where more candidate actions must be predicted. Within 380 actions on the public games WARC-Agent already reaches 0.451 RHAE and 40% level-1 clears, so the truncation costs little.

**What it admits.** It scored 0.20 on the public leaderboard (submission 57645473), and the authors warn that hidden games "may differ widely" from the public ones. The team's leaderboard best (32.56 public, 36.55 private) came from other submissions the paper does not describe, so it should not be credited to WARC. MechEval covers only levels 1 and 2 of 20 games and only situations human recordings reach, so criterion is weaker than learning the rule in general. The goal is not modelled. Even with an oracle world model the explorer clears no level in five games and, in 20% of decisions where some action would finish the level, picks another. Counters with irregular schedules that three frames cannot resolve are missed. The pretraining-scale study uses one seed and five held-out games, and GPU test-time training is not deterministic.

**How ARC Prize framed it.** The results post lists the paper among the honourable mentions without comment. Its year-level thesis cuts the other way: "More and more, AI learning activity is happening outside of the weights of the neural network." WARC is the counterexample, learning that lives inside the weights, at 20 steps a move.

**Assessment.** The real gain is pretraining across games plus an update after every move; the replay mix, augmentation and optimizer choices are tuning inside 1.5 points. The weak link is not the world model: with the same explorer an oracle reaches 1.392 RHAE against WARC's 0.455, and the Kaggle score of 0.20 sits far below a leaderboard top of 75.56 public. The bottleneck is goal inference and action choice, which a next-frame predictor does not provide. For ARC Prize 2027 under Kaggle limits WARC fits comfortably (35M parameters, open CC0 weights, under a second per action on one GPU), but as a standalone agent it will not compete with the program-writing and LLM agents that won the scored track. Its durable contributions are two. MechEval is the first per-mechanic, exposure-indexed yardstick for interactive ARC games, released with a scorer, and it can grade any next-frame predictor, including the executable world models those winners write. And "weights as memory" at 0.74 s per action is cheap enough to bolt into a hybrid, as a fast simulator that filters candidate actions or checks a symbolic agent's rule hypotheses. The risks are transfer, since pretraining saw only 25 public games and the authors' own scale study keeps improving with more, and any larger or stochastic environment in ARC-AGI-4, where per-transition updates are untested.

#### Jack Cole: Programs, Explicit and Implicit

Jack Cole's [Programs, Explicit and Implicit: A Pruned Flash-Next for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/programs-explicit-and-implicit-a-pruned-flash-ne) (CC BY 4.0) is a paper about how serving changes which methods look good. The paper-track byline says sole author; the same text appears as the [ARC Mutants team writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-mutants-programs-explicit-and-implicit-a-pr) with Mark Barney, Son Pham and Ronen Dunlea, and credits the serving stack to Son Pham and Cole.

**Problem.** Fit a 512-expert MoE, Qwen3.8-Flash-Next, onto Kaggle's four-L4 ARC-AGI-2 runtime, then ask what the compression and serving choices do to the reasoning built on top. The thesis sentence: "The central finding is that serving changes which reasoning methods appear effective." Pruning can break answer completion, and multi-turn program synthesis only works if the stack reuses context and recovers from failures.

**Method.** Compression first. Experts are ranked with [REAP](https://arxiv.org/abs/2510.13999) on ARC reasoning traces and the linked entry keeps 192 of 512 experts per layer on average (37.5%), allocated unevenly: "Early layers retain more experts, with dips near layers 15 and 31." Dense layers are INT8, experts 4-bit, KV cache INT4. The repo notes that INT4 dense layers "breaks ARC reasoning" (0 of 30 on their panel), which is why dense stays at 8 bits.

Serving is vLLM with two engine copies, each across two GPUs (data parallel 2 by tensor parallel 2), one-token MTP speculation, and a gated GPU-to-GPU all-reduce that removed interference between the engines bit-identically for +16.5% decode speed in its benchmark. The optimised stack generates about 1,380 tok/s; the linked 192-expert entry measured 1,327 tok/s with 70 lanes. Fewer experts means more memory for lanes: 256 experts ran 64, 384 ran 48. Cole's caution: "Decode speed alone does not measure completed answers per hour."

The submitted harness is direct-answer, not a tool agent: temperature 0.6, top-p 1.0, an end-token logit bias of -3, direct grids, one same-conversation second guess, a third attempt where the first two agree, then fresh passes until the deadline, and the two most-voted grids submitted. Second guesses cost about 10% of local tokens and added 2 to 3 correct outputs per 47.

RL is attention-only LoRA at rank 32 with group policy gradients, rewards for correctness and for stopping with a grid, mixed-success groups, online difficulty re-rating, and separate generation and training processes. Data: public evaluation minus a 47-output holdout, tiered synthetic families (hole counting, jigsaws, mazes) and later NVARC-style data. The submitted checkpoint is RL step 47.

**Results and ablations.** Kaggle public scores by experts kept ([paper, section 4 table](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/programs-explicit-and-implicit-a-pruned-flash-ne)):

| Experts retained | No RL | With RL |
| --- | ---: | ---: |
| 192 (37.5%) | 47.78 | 50.83 (scored entry) |
| 256 (50%) | 56.39 | 50.83, or 53.61 with a changed all-reduce gate and context |
| 384 (75%) | 47.92 | not run |

47.78, 56.39, 53.61 and 47.92 are late or after-deadline entries; lanes differ by row, so "comparisons across expert counts are not pruning-only ablations". The team's official result is public 50.83, private 52.50, rank 70.

The local measurements explain the table (paper section 4, matched panels):

| Measurement | Before | After |
| --- | ---: | ---: |
| Pruning 256 to 192: mean generation (60 outputs) | 55.1k tokens | 39.0k tokens |
| Pruning 256 to 192: no-grid stops | 1 of 60 | 16 of 60 |
| Pruning 256 to 192: solves | 17 | 15 |
| RL step 18: first-pass solves per seed (47-output holdout, 4 seeds, temp 1.0) | 4.50 (9.6%) | 7.75 (16.5%) |
| RL step 18: mean output | 36.0k tokens | 40.8k tokens |
| End-token bias -3: no-grid stops (step 18, temp 0.6, 2 seeds) | 18.1% | 4.3% |
| End-token bias -3: solves per seed | 8 | 9 |

![Pruning from 256 to 192 experts cut mean output from 55.1k to 39.0k tokens, but outputs with no grid rose from 1 in 60 to 16 in 60 and solves fell from 17 to 15; RL repaired first-pass solves from 4.50 to 7.75 per seed](/imgs/blogs/kaggle-arc-prize-2026-solutions-24.webp)

The sharp finding is the first block: "Shorter output was partly a defect." Pruning saved 29% of tokens by stopping before a grid was written, not by thinking more efficiently. RL then made a large local difference, a 72% relative gain in first-pass solves, and output length grew back as completion recovered. The bias row separates the two effects: it cut no-grid stops by three quarters but added one solve per seed, because "Completion and correctness must be measured separately." On Kaggle the RL story weakens. At 192 experts RL added 3.05 points over its zero-adapter twin; at 256 the twin won by 5.56. Cole's reading is that "stronger individual attempts need not improve diversity or final voting". Both are single reruns, and ARC-AGI-2 rerun noise is a few points (one team elsewhere in this post read 83.47 and 72.36 from the same notebook), so neither sign is firmly established. A related signal from the scored track: okiek's expert saliency also counted tool-call routing, another sign that compression damage hides in the tokens that end or structure an answer.

The second lesson is program synthesis. Early results looked negative: a 27B sandbox agent reached 11 of 50 holdout outputs (test-time training 6, combined 14), Flash-Next's verified programs matched direct grids in 13 of 14 cases, and one early-stopping verify-and-repair config scored 16 of 47 against 22 of 47 direct. The cause was plumbing: repeated prefill, a port that discarded retained thinking and capped history at 16k tokens, and forced-tool turns that changed the tool-list prefix and invalidated every cached conversation. After fixing those, a post-deadline local run on SGLang (384 experts, 16 lanes, 370 searches) solved 67 of 120 public-evaluation tasks (55.83%), 97 of 172 outputs, and 20 of 47 holdout outputs, using 10.87M generated tokens over 37,081 seconds. His verdict: "The earlier negative conclusion confounded reasoning with its implementation." State reload, which restores saved conversation state instead of re-prefilling, shows the same pattern on a separate 60-task timed run: 45.83 off, 51.67 at 98k context, 60.00 at 120k. Kaggle's memory limit kept it out of the scored entries.

![Same methods, different plumbing: on the 47-output holdout, early program synthesis scored 16 against 22 for direct grids, and the fixed pipeline reached 20 (67 of 120 tasks overall); state reload lifted a 60-task timed run from 45.83 to 51.67 at 98k context and 60.00 at 120k](/imgs/blogs/kaggle-arc-prize-2026-solutions-36.webp)

The paper also reports three dead ends on Kaggle: an embedding-free DRM (40M parameters, width 1,280, 128 augmented views) at 15.69 twice, two months apart; a Giotto replication at 18.47; T5Gemma2 with test-time training at 10.42. The data work is large (an NVARC v2 rebuild of 3,989,387 episodes, a "Concept Forge" of 708,096 tasks across 1,383 executable families), but "no controlled ablation" attributes a leaderboard gain to it.

**Code.** The paper links no repo, but Cole's research repo [jcole75/arc2026](https://github.com/jcole75/arc2026) (MIT) holds the pruning, REAP scoring, vLLM plugins and RL jobs. The ranking core, from [`make_reap_masks.py` L44 to L59](https://github.com/jcole75/arc2026/blob/83ceb03eb7182d6e006b0d68769d2321eb23d988/flashnext_vllm/arc2vllm/make_reap_masks.py#L44-L59):

```python
    st = json.loads(a.stats.read_text())
    E = st["num_experts"]
    layers = sorted(int(l) for l in st["layers"])
    S, mass, reap, protect = {}, {}, {}, {}
    for l in layers:
        d = st["layers"][str(l)]
        S[l] = [r / (c + a.shrink) for r, c in zip(d["reap"], d["count"])]
        mass[l], reap[l] = d["mass"], d["reap"]
        peaks = d["maxabs"]
        med = sorted(peaks)[len(peaks) // 2] or 1e-12
        sup = sorted((e for e in range(E) if peaks[e] > a.super_factor * med), key=lambda e: -peaks[e])[:a.super_max]
        protect[l] = sup
    keyf = {"reap": lambda l, e: S[l][e], "mass": lambda l, e: mass[l][e], "reapsum": lambda l, e: reap[l][e]}
    crits = [c for c in a.criteria.split(",") if c]
    ranked_by = {c: {l: sorted(range(E), key=lambda e: (e not in protect[l], -keyf[c](l, e), -mass[l][e], e)) for l in layers}
                 for c in crits}
```

The stats file comes from a capture pass on the unpruned model (every 16th token's MoE input and output, up to 60k rows per layer, 200 ARC-AGI-2 training tasks). For each layer, `S` is the summed REAP score (router weight times expert output norm) divided by how often the expert fired plus a shrink constant (5 in the repo), so a rarely routed expert cannot win on one lucky activation. `peaks` and `med` find "super-experts" whose peak activation exceeds a multiple (10) of the layer median; up to 8 per layer go into `protect`. The sort key puts protected experts first, then ranks by the chosen criterion (REAP, gate mass, or raw REAP sum), breaking ties by gate mass. A later step allocates the uneven per-layer counts and keeps them multiples of 4 for 4-way expert parallelism. One caution from the repo's own notes: a teammate's KL test found plain gate-mass ranking better than REAP on Flash-Next (held KL 0.0525 against 0.0771), while the paper still states REAP.

**Budget.** Scored inference fits Kaggle's four L4s. Training was off-Kaggle: 192-expert RL on a Lambda GH200, 256-expert RL for four hours on a rented 8x B300, with USD 11,500 of donated Lambda credits. The synthesis run used 37,081 seconds and 10.87M generated tokens locally.

**What it admits.** Pruning causes premature termination; RL at 256 experts lost to its no-RL twin; the bias recovers many wrong answers; state reload could not be shipped; the early synthesis integration was broken. "Small holdouts, checkpoint selection and unmatched serving configurations limit causal claims," and transfer beyond ARC is untested.

**How ARC Prize framed it.** The results post lists it as an honourable mention without description or numbers.

**Assessment.** The real gains here are mechanistic and local, not leaderboard deltas. The robust finding is the no-grid stop: pruning a large MoE breaks termination before it breaks reasoning, so token savings from compression must be checked against completed answers. That check transfers to any team that will have to prune 2027's open MoEs to fit Kaggle hardware. The Kaggle RL numbers are single reruns and should not guide anyone. The program-synthesis result is the more important one for 2027: the method only looked bad because the cache was being invalidated, which is the same re-prefill tax Franzen attacked on ARC-AGI-3, and 67 of 120 with verified programs is competitive once the plumbing works. It is unscored, though, on 384 experts and 16 lanes over about ten hours, so whether it fits a 12-hour four-L4 budget is open. Against the ARC-AGI-2 winners, which won on throughput and independent attempts, this is a reminder to rerun any negative agent or synthesis result on a cache-correct stack before discarding it.

#### Hazem Lashen: ARC-AGI Is an Experience Problem

**Problem.** Hazem Lashen's [paper](https://storage.googleapis.com/kaggle-forum-message-attachments/3552571/54492/arc-experience-HazemLashen.pdf) (44 pages, single author, with a condensed [Kaggle writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-agi-is-an-experience-problem-where-do-you-get)) argues that "ARC-AGI is, to a large extent, an experience problem: given broad enough experience of solving new problems, a small model can approach frontier performance." The public ARC-AGI-2 training set is far easier than evaluation. Existing generators either re-instance known tasks (Re-ARC, ARC-GEN, ARC-TGI) or have an LLM derive new rules from old ones (BARC, GIFARC, NVARC), and none checks that a blind solver can infer the rule from the examples alone, which is exactly where ambiguity shows up (paper Table 1).

![Difficulty of three ARC-AGI-2 task sets for the teacher DeepSeek V4.1 Flash 1017 at two attempts: the 1,000 training tasks are 98.1% pass@2 with 1.8% never solved, the 120 public-eval tasks 82.8% with 12.5% never solved, and 7,699 generated bank tasks 66.1% with 32.2% never solved](/imgs/blogs/kaggle-arc-prize-2026-solutions-34.webp)

**Method.** Two halves: a task generator that runs on closed frontier models, and open students distilled from an open teacher.

The generator (Sec. 3.2) produced 17,470 tasks from late July to late October 2026, most stages on GPT-6.1 Sol in the Codex harness and the judge on GPT-6 Astra.
- **Arms.** Each idea call gets one primary arm (the kind of task, for example GEO or WORLD), up to three property arms ("something repeats", "only one demonstration pair"), and at most one content, structure and skill arm drawn from studies of where models fail. An arm fixes a property, never a rule. Why: steering by property gets diversity without handing the model a rule to copy.
- **Novelty.** The idea call drafts candidate rules, retrieves the nearest bank tasks by embedding similarity, and commits only ideas that differ from them; a selector then keeps about 2/3 of what it reviews.
- **Planner.** Writes the rule, the invariants, and "the shortcuts to defeat": simpler rival rules the demonstrations must rule out. Why: a task whose examples also fit a simpler rule is ambiguous, and ambiguous tasks teach guessing.
- **Build.** A "grid compiler, not a second task designer" writes the grids; a second call re-derives the test answers independently and code compares the two.
- **Gate.** A blind solver sees only the demonstrations and test input and returns the rule, the answers, and its strongest rival readings. A clean match with no comparable rival is accepted (84% of tasks pass first time). Otherwise a judge on a different model, given the intended rule, clears it, repairs it (adds or replaces one demonstration, then re-solves blind, at most 3 times; 82% of repairs succeed) or rejects it. A failed blind solve never rejects by itself: 568 such tasks were judged correct and kept.
- **Review loop.** Between batches, the author and an AI agent set the next allocation; new arms are screened against matched controls (adopted arms scored 39 to 94% against 0 to 29% for their controls; "every pair rules out a rival" failed at 0% against 6%, paper Table 2).

Cost: "about six calls and 220k input and output tokens per accepted task, counting every call, including those spent on rejected ideas" (p.7).

Training (Sec. 4, App. E): the students are Qwen3.5 4B and 9B (vocabulary pruned to 128,768 tokens). The teachers, DeepSeek V4.1 Flash (later its 1017 snapshot) and Qwen3.8 Flash, solve blind at maximum effort; a trace is kept only if its final grid exactly matches the answer. That yielded 94,580 correct traces, 4.8B tokens, covering 994 of the 1,000 training tasks and 80% of the bank. Grids are shown with a size header, numbered digit rows and a run listing (each row restated as runs of one colour with column ranges), which the author flags as his main protocol difference from ARC Prize's. The 4B had two floored-MaxRL stages (230 and 30 steps, rollouts up to 147,000 tokens); the 9B had one 5,390-step SFT run, a uniform average of 21 snapshots, then GRPO (272 tasks × 6 rollouts per step, KL 0.001).

Inference on Kaggle's 4×L4: one model copy per GPU, FP8 weights, about 75k tokens per sample, a distilled draft head for speculative decoding. The 9B needs a K8V4 KV cache (FP8 keys, 4-bit values): in 96 simulated runs an FP8 cache never finished in time and K8V4 always did. No tools, no code execution, no test-time training. The 4B submits exactly 2 samples; the 9B draws 2 to 4 and votes.

**Results and ablations.** Teacher difficulty (paper Table 4) is the thesis in one table, drawn above: the bank is harder for the teacher than the evaluation set it is meant to prepare for.

| Set | Tasks | Never right | Always right | Teacher pass@2 |
| --- | --- | --- | --- | --- |
| ARC-AGI-2 training | 1,000 | 1.8% | 91.2% | 98.1% |
| ARC-AGI-2 public eval | 120 | 12.5% | 54.6% | 82.8% |
| Generated bank | 7,699 | 32.2% | 40.4% | 66.1% |

The training lineages ([paper Table 7 and 8](https://storage.googleapis.com/kaggle-forum-message-attachments/3552571/54492/arc-experience-HazemLashen.pdf), public-eval pass@2; Kaggle = public-leaderboard score on the semi-private set):

| Stage | Data and method | Public pass@2 | Kaggle |
| --- | --- | --- | --- |
| 4B SFT 1 | about 33k traces on 5.8k tasks incl. 950 official | 46.3 | |
| 4B SFT 2 | 18.6k traces on 8.8k bank tasks | 62.0 | |
| 4B SFT 3 (after two RL stages) | 24.2k traces on 11.7k bank tasks | 71.5 | 69.4 (exactly 2 samples) |
| 9B SFT | 32k then 53k traces on up to about 13,600 bank tasks | 78.1 | 72.9 (2 to 4 samples, vote) |
| 9B GRPO step 10 | from the 21-snapshot average | 79.2 | 76.1 (vote) |
| 9B GRPO step 34 | continued, rotated K8V4 cache | 80.0 | 74.0 (vote) |
| Teacher, DeepSeek V4.1 Flash 1017 | | 82.8 | 78.1 (ARC Prize, max effort) |

The data ablation, 4B, one run each, "differences under about 4 pp of pass@1 are noise" (paper Table 9, cut to the rows that matter):

| Training data | Tasks | Epochs | Public pass@2 | Hard bank pass@2 |
| --- | --- | --- | --- | --- |
| none | n/a | n/a | 0.8 | |
| bank, 1 trace each | 375 | 8 | 30.5 | |
| bank | 6,093 | 2 | 47.8 | 4.2 |
| bank | 12,191 | 1 | 38.8 | |
| bank | 12,191 | 2 | 57.1 | 6.6 |
| bank | 12,191 | 4 | 64.4 | 9.8 |
| official, about 7 traces each | 994 | 2 | 41.3 | 2.6 |
| official, about 7 traces each | 994 | 4 | 51.1 | 3.0 |
| official, about 7 traces each | 994 | 8 | 40.5 | 3.4 |

![Lashen's data result: the 4B goes from 0.8 to 30.5 public-eval pass@2 after 375 generated tasks; 1,000 official tasks peak at 51.1 and overfit, while 12,000 generated tasks reach 64.4 and are still rising](/imgs/blogs/kaggle-arc-prize-2026-solutions-23.webp)

Interpretation. Breadth pays about +9 pp of pass@1 per doubling of generated tasks from 1.5k to 12k, "with no sign of saturating"; repetition pays first (6k tasks × 2 beats 12k × 1), and breadth sets the ceiling: official data peaks at 4 passes and collapses at 8, while the bank is still climbing. Token for token, official tasks are at least as useful at small scale (51.1 on 0.7B tokens vs 47.8 on 0.8B); the generator's value appears past roughly 1k tasks and on hard tasks (500 held-out hard bank tasks: 49 solved by 12k × 4 against 15 for the best official run, McNemar p = 0.0009, partly familiarity with the generator's style, as he admits). The sober reading: almost all of the lift is distillation from DeepSeek V4.1 Flash 1017, and the 9B ends 2.8 pp below its teacher (80.0 vs 82.8). RL adds 1 to 2 pp on public eval, inside noise; the 76.1 vs 72.9 Kaggle gap is below the paper's own 10 pp single-run threshold, and step 34, better on public eval, scored lower on Kaggle. The 9B Kaggle numbers include an estimated 2 to 4 pp from voting, so the clean-protocol number is the 4B's 69.4. On ambiguity: the judge-with-repair gate lets through about 7 ambiguous tasks per 100 cleared; the comparison figure of about 45 per 100 is not a no-judge baseline but a cheaper rule (accept when two blind solves agree) that ran for 4 days and was withdrawn. The judge machinery itself is not ablated against cheaper generation at equal compute, which the author says.

Two more results bound the thesis. On generated problems the teacher itself rarely or never solves, the gap between student and teacher is larger than on public eval ([paper Table 10](https://storage.googleapis.com/kaggle-forum-message-attachments/3552571/54492/arc-experience-HazemLashen.pdf), pass@2):

| Model | Never solved by teacher (1,000 problems) | Rarely solved (500) |
|---|---|---|
| 9B, fine-tuned | 6.3 | 28.6 |
| 9B, after RL (step 34) | 7.5 | 34.2 |
| DeepSeek V4.1 Flash 1017 | 12.1 | 37.6 |

RL gains 5.6 points where the teacher sometimes succeeds and 1.2 where it never did, but every problem was in the pool RL drew from, so this is not a held-out test. Second, the paper applies the generator method to two other domains, discovery worlds (probe a hidden device, predict withheld readouts) and construction problems, built in about three days. Opus 5.5 accepted nine of ten discovery worlds; the construction problems were valid but not hard. The author calls these pilots: no model was trained on them and the reviewers were models. Adding a third and fourth sample with voting was worth 2.4 and 3.3 points of pass@2 offline.

**Code.** [github.com/hl3372/arc-agi-experience](https://github.com/hl3372/arc-agi-experience), licence MIT-0; the [17,470-task bank](https://huggingface.co/datasets/hl3372/arc-agi-task-bank) and [87,132 released traces](https://huggingface.co/datasets/hl3372/arc-agi-bank-solver-traces) (4.7B tokens, official-task traces excluded) are CC0-1.0. The repository also carries the SFT and GRPO training code and the auxiliary grid-skill generators. Its inference module is marked "coming", though the paper says the inference code is public on Kaggle with the submissions. The judge step of the gate ([`generator/arcgen/batch/gate.py` L427 to L452](https://github.com/hl3372/arc-agi-experience/blob/a626596830d263fa4e3db2bdee16ed017598ad6b/generator/arcgen/batch/gate.py)):

```python
    if not progress.get('adjudication') and right_twice(tid, _record(runtime, tid), _calls(runtime)):
        _finish(runtime, tid, 'clear', 'right_twice', resolution='right_twice_clear'); return
    values = _adjudication_values(runtime, tid)
    if not progress.get('adjudication'):
        try:
            adj = runtime.call(prompt_name='ambiguity_adjudicator',
                call_id=f'{tid}-v{version[:12]}-ambiguity-adjudication', values=values,
                parent_ids=[tid], role='ambiguity_adjudicator', arm_id='private-single',
                expected={'task_id': tid, 'episode_hash': version})
        except Exception as exc:
            _finish(runtime, tid, _error_kind(exc), 'adjudication_unavailable'); return
        _save_version(runtime, tid, version, adjudication=adj)
    else:
        adj = progress['adjudication']
    adjudication.validate_response(adj, values)
    with runtime.lock:
        current = runtime.state['semantic_records'][tid]
        current['ambiguity_adjudication'] = deepcopy(adj)
        runtime.save()
    if adj['decision'] == 'clear':
        _finish(runtime, tid, 'clear', 'concerns_concretely_resolved', resolution='adjudicated_clear')
    elif adj['decision'] == 'repairable':
        if lines.is_decoy(_record(runtime, tid)):  # a JUDGE decoy stays the negative it was planted as (review S3)
            _finish(runtime, tid, 'unresolved', 'decoy_not_repaired'); return
        _repair(runtime, tid, budget, version, adj)
    else:
        _finish(runtime, tid, 'defect' if adj['decision'] == 'defect' else 'unresolved', adj['decision'])
```

- Lines 1 and 2: the withdrawn "right twice" shortcut is still in the released code, but it fires only for ideas explicitly drawn into that gate; the paper says it admitted 128 tasks before removal.
- Lines 3 to 14: the judge call is cached per task version (`episode_hash`), so a crashed batch resumes without paying for the judge twice; an unavailable judge ends the task rather than accepting it.
- Lines 15 to 19: the verdict is schema-checked and saved into the task's design record, which the released bank carries.
- Lines 20 to 26: three outcomes. Clear goes to the bank; repairable goes to `_repair` (one demonstration added or replaced, then a fresh blind solve) unless the task is a planted decoy used to test the judge, which must stay rejected; anything else is a defect.

**Budget.** Generation: about 220k tokens per accepted task on GPT-6.1 Sol and GPT-6 Astra through a ChatGPT Pro subscription; no dollar figure. Training: "personally rented compute", H200 nodes plus one B300 run, with USD 1,000 of credits acknowledged from Lium; no total GPU-hours given. The 9B GRPO step is about 35 minutes on 2 nodes of 8 GPUs. Kaggle: fits 4×L4, 12 h, offline, at about 12.5M generated tokens per run.

**What it admits / what failed.** RL on the 4B gave about 2.5 pp per run, "within noise", put down to small batches and settings changed mid-run. Early batches collapsed toward black backgrounds (78.5% vs 27.5% in public eval). About 47% of bank tasks had public-eval content in at least one generation prompt before 15 Oct, and 30 of the 120 public-eval tasks have a close relative in the bank, while checkpoints were selected on public eval, so public numbers are optimistic. The blind solver is the same model that designed the task, the bank was never human-validated, raters scored its quality 2.84 to 3.12 against 3.41 for eval, and the generator was never tried with open models.

**How ARC Prize framed it.** It is listed among the eight honourable mentions with no description; ARC Prize's results post gives prose only to the top three papers.

**Assessment.** The real source of the gain is distillation from an open teacher, scaled by a generator that can keep supplying novel, verified tasks after official data overfits; RL and voting add only a few points on top, inside noise. The fragile parts are the closed-model generator, the same-model blind solve, and public-eval selection under partial contamination; the final private score (74.58, rank 25 of 3,544, step-34 checkpoint) carries the claim. For ARC Prize 2027 under Kaggle limits this is the most directly reusable paper in the track: it shows an open 9B with plain chain of thought reaching about 75 private on 4×L4, about 17 points below the coding agent that won the private board (91.25) but far above every from-scratch model, and the CC0 bank and traces lower the entry cost for everyone. The ceiling is the open teacher, since Kaggle bans closed weights and the student trails the teacher by about 3 pp. The idea most likely to transfer beyond static grids is the generator pattern itself, property arms, nearest-neighbour novelty, named shortcuts to defeat, a blind solve plus a separate judge, applied to interactive environments; RL from generated tasks alone, without a teacher, is the test that remains open.

#### Nicky Case and Nora Danger: AlexNot

Nicky Case and Nora Danger (team kittyhawkarc, irideon) wrote [AlexNot](https://storage.googleapis.com/kaggle-forum-message-attachments/3548458/54461/AlexNot2026.pdf), a 70-page illustrated paper titled "Understanding is Compression, Problem-Solving is Search, Intuition is Pattern-Matching", with a short [paper-track writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/13-on-arc-agi-2-public-eval-at-0-00001-per-task). It took an honourable mention (USD 2,500). Code, figures and text are all CC0.

**Problem.** "To discover what deep learning is missing, let's see how far we can go with deep learning *missing*." The question is whether a solver with no neural network anywhere, not even inside its heuristics, can post a non-trivial ARC-AGI-2 score, and at what cost. The authors claim the first double-digit pure-symbolic score on ARC-AGI-2 and say plainly that this is a proof of concept, not a call to go back to symbolic AI.

**Method.** Four stages, all CPU:

1. **Parse.** Brute-force a few hundred parser configurations (background colour, 4- or 8-connectivity, shape reuse, denoising, pattern backgrounds) and keep the one whose input-to-output *difference* is cheapest to describe, a stand-in for lowest conditional Kolmogorov complexity. Moves, recolours and deletes cost 1, an added shape costs 3 plus its pixel area. At most 100 shapes per grid.
2. **Annotate** each shape: colour, area rank, holes, touching, how many shapes share its silhouette up to rotation and flip.
3. **Search** for a transform program in a Python-valid DSL of core-knowledge actions (`move`, `fall`, `paint`, `fit`, `attract`, `outline`, camera focus). A line looks like `for shape in all(color="c5"): shape.paint(color="c2")`. There is no if-then and the DSL is not Turing-complete.
4. **Apply.** Attempt 1 is the best program; attempt 2 is the next-best program whose output differs by at least one pixel.

The search is execution-guided island-model evolution. It starts from the empty program. Each round, 33 hand-written "monkeys", one per core-knowledge prior (movement, gravity, symmetry, counting, fill, copy, crop, causality), propose complete programs: appenders add a block, editors delete, reorder or rewrite for compression, generalizers swap a literal for a property such as `shape.height`. Each monkey gets 0.3 s per round (0.4 s for three batchers) and at most 1,000 proposals. A "Bongard" helper brute-forces every 1- and 2-property selector (under 1,000) that separates shapes that changed from shapes that did not; it runs hundreds of times per task and is, by the authors' account, the most surprisingly important part. Parents are one island per criterion: best total score, best shape-diff score, and best on each demo pair, with all-to-all migration. Search stops after 10 rounds or when the best score is flat for 2 rounds; a program is capped at 5 s and an attempt at 30 s.

Selection is a hand-weighted description-length score, lower is better: 25 per wrong pixel, plus token cost, plus 1.5 per unique concept, 1.5 per unique line, and 2 per edit. Token prices encode priors: rotation-invariant words are cheap (`rank` costs -0.2), absolute directions cost 2, the literals 0, 1 and -1 are free, 2 to 4 cost 1 ("subitizing"), and any other magic number costs 5. Why each term: wrong pixels enforce fit, length is Occam, unique concepts and lines reward reuse, edits are a speed prior. A softmax over the top 100 programs (T 15.5, plus an out-of-model dummy at score 18.0, both grid-searched for Brier score on half of ARC-AGI-1 Eval) gives a posterior, but in the released code it feeds only the web app, never the two attempts.

![AlexNot scores 13.33% on ARC-AGI-2 public eval at 30 CPU-seconds and USD 0.000035 per task, over 5,000 times cheaper than 2025's winners at USD 0.20, and 31.53% on Kaggle when ensembled with NVARC-2025](/imgs/blogs/kaggle-arc-prize-2026-solutions-26.webp)

**Results and ablations.** Headline scores, single runs, "re-runs may vary by ±3%" ([paper](https://storage.googleapis.com/kaggle-forum-message-attachments/3548458/54461/AlexNot2026.pdf) p8, p34):

| Dataset | AlexNot alone |
|---|---|
| Concept-ARC | 40.40% |
| Mini-ARC | 32.20% |
| ARC-AGI-1 Public Eval | 17.63% |
| ARC-AGI-2 Public Eval | 13.33% (16 of 120 tasks) |

On Kaggle it ran only as an ensemble with the 2025 NVARC model (paper p36, Venn figure; leaderboard API):

| Item | Value |
|---|---|
| Public LB (semi-private set) | 31.53%, rank 599 of 3,544 |
| Private LB (final) | 21.39%, rank 2,034 of 3,544 |
| NVARC's 2025 public LB | 27.64% |
| Public Eval tasks solved: AlexNot / NVARC / either | 16 / 35 / 44 (9 AlexNot-only, 7 both) |
| Authors' estimate of AlexNot alone on semi-private | 6.92% |

The 31.53% in the figure is the public number; the private score came out after the paper and fell to 21.39%, below NVARC's own 27.64% public score from 2025. The +3.89-point ensemble gain is a cross-year comparison the authors call "a very noisy estimate", and their 6.92% semi-private estimate (3.89 x 16/9) is roughly half the Public Eval figure. They tested whether 16 of 120 versus 8 of 120 could be chance: Fisher p 0.13 two-sided. No AlexNot-only submission was ever made.

The ablations run on ARC-AGI-1 Public Eval, 400 tasks, pass@2, at 60 s per attempt. The control was run 10 times; every variant once (paper p39, figure data in the repo):

| Variant | Tasks solved | Δ vs control mean (70.5) |
|---|---|---|
| Control, 10 runs | 67.5 to 73.5 | 0 |
| Random scores everywhere | 19 | -51.5 |
| 1 round (no evolution) | 40.5 | -30.0 |
| Max 3 rounds | 60 | -10.5 |
| One parent, no islands | 61 | -9.5 |
| Wrong pixels only | 64.5 | -6.0 |
| No per-demo islands | 65.5 | -5.0 |
| Top-5 parents, no islands | 66.5 | -4.0 |
| Flat token prices | 67.5 | -3.0 |
| Pixels plus flat length | 68.5 | -2.0 |
| No shape-diff island | 69 | -1.5 |
| No unique-concept/line cost | 71.5 | +1.0 |
| No edit cost | 72 | +1.5 |
| Double all time budgets | 74 | +3.5 |

Rounds 5, 15 and 20 scored 68, 70 and 69. The control spans 6 tasks, so read every single-run variant within about 3 tasks of 70.5 as noise. That kills most of the compression story: flat token prices, the uniqueness terms, the edit cost and the shape-diff island are all indistinguishable from the control. What survives is coarser. Scoring at all versus picking at random is worth about 13 points. Evolution from 1 to 10 rounds is worth 7.5 points (30 tasks). Preferring short programs over pixel fit alone is worth about 1.5 points, and per-demo islands about 1.25. And one round of monkey proposals from an empty parent already reaches 10.1% of the 17.6%, so more than half the score is the hand-written priors plus parse search before any evolution. The authors reach the same verdict: "the power is in the starter pack, the priors & heuristics." Doubling time helped "but barely", and nothing gained past 10 rounds.

![Ablations of AlexNot on ARC-AGI-1 Public Eval, 400 tasks: control 70.5 tasks (range 67.5 to 73.5 over 10 runs); random scoring 19, one round of evolution 40.5, three rounds 60, one parent 61, pixels only 64.5, no per-demo islands 65.5; flat token prices 67.5, no edit cost 72 and double time 74 fall inside or just above the top of the control's noise band](/imgs/blogs/kaggle-arc-prize-2026-solutions-38.webp)

The posterior is well calibrated but bimodal: on ARC-AGI-2 Eval, 144 bets above 80% confidence were right 142 times, while 92.2% of bets sat below 20%. Where it fits every demo, it still fails the test about half the time.

**Code.** [github.com/ncase/alexnot](https://github.com/ncase/alexnot), CC0-1.0 (commit `1dbeaf4`, a week after submission, so hyperparameters may differ slightly from the scored run). The core of the selection rule, from [score_transform.py](https://github.com/ncase/alexnot/blob/1dbeaf46a882b031f54f1c93ab7e24e07d47ba98/arc/alexnot/transform/score_transform.py#L203-L224):

```python
    # Token cost + unique concepts + unique lines: from the program string alone (see get_program_simplicity)
    token_cost, unique_token_count, unique_line_count = get_program_simplicity(program)

    # Weighted sum of Accuracy & Simplicity (lower is better)
    total_score = 0
    total_score += SCORE_COEFF_WRONG_PIXELS * total_wrong_pixels
    total_score += SCORE_COEFF_TOKEN_COST * token_cost
    total_score += SCORE_COEFF_UNIQUE_TOKEN_COST * unique_token_count
    total_score += SCORE_COEFF_UNIQUE_LINE_COST * unique_line_count
    total_score += SCORE_COEFF_EDIT_COST * total_edits_cost

    # Shape-diff score: the same simplicity terms, but shape differences instead of wrong pixels.
    # Only used to pick some extra parents in search_transform (the winner is still picked by total_score)
    shape_diff_score:float = SCORE_COEFF_SHAPE_DIFF * total_shape_diff
    shape_diff_score += SCORE_COEFF_TOKEN_COST * token_cost
    shape_diff_score += SCORE_COEFF_UNIQUE_TOKEN_COST * unique_token_count
    shape_diff_score += SCORE_COEFF_UNIQUE_LINE_COST * unique_line_count
    shape_diff_score += SCORE_COEFF_EDIT_COST * total_edits_cost
```

The first call prices the program text alone: per-token biases summed, distinct concepts counted, distinct lines counted with literals masked. The `total_score` block is the description length used to pick the winner and attempt 2; with coefficients 25, 1, 1.5, 1.5 and 2, a single wrong pixel outweighs most extra tokens, so fit dominates and simplicity breaks ties among demo-perfect programs, which matches the ablation (pixels only, with demo-perfect ties broken at random, loses 6 tasks). The `shape_diff_score` block swaps pixels for shape mismatches at weight 50 and is used only to choose one extra parent, giving the search a gradient when a program moves the right shape to the wrong place. The excerpt omits a comment banner from the original.

**Budget.** 30 CPU-seconds per task, no GPU, no training data, no weights. The authors price it at USD 0.000035 per task on an AWS t4g.nano, about 5,700 times below the USD 0.20 of 2025's winners. On Kaggle's 4xL4 box (46 CPUs) their arithmetic gives 2.61 minutes for 240 tasks, rounded to 5 for slower CPUs, out of a 720-minute budget; the Kaggle config doubles every time limit. The whole ablation sweep, 10,400 task-runs, cost about USD 2 on RunPod. A control run took 268 s wall for 400 tasks on 32 workers, median 8.8 s per task.

**What it admits.** "Holy SHIT that was tedious." Every limitation traces back to hand-building: all weights hand-set, about 50 of an estimated 100 to 200 core-prior sub-categories implemented, no scaling, fractals or arithmetic, no if-then. It fails whenever a needed prior is missing. The authors played every public task by hand and suspect they implemented prior combinations that happen to appear in Public Eval, which is what the 6.92% estimate quantifies. Parse, annotate and search are a fixed pipeline where humans move back and forth. Tweaks to NVARC did nothing beyond seed noise; the main fix was that NVARC "forgot to change its random seed per task". The planned ARC-AGI-3 harness was never built.

**How ARC Prize framed it.** The [results post](https://arcprize.org/blog/arc-prize-2026-results-analysis) lists AlexNot among the paper awards without comment and gives no rubric reasons. It sits beside the year's thesis, "More and more, AI learning activity is happening outside of the weights of the neural network", as the limiting case with no network at all.

**Assessment.** The ablations say the gain is the prior library, not the compression objective: one round of monkeys from an empty program gets 10.1 of 17.6 points, evolution adds 7.5, and the refined description-length terms sit inside seed noise. That makes it fragile in exactly the way the authors fear, since score tracks which priors two people wrote, and the 21.39% private ensemble against NVARC's 27.64% gives no evidence the symbolic half helped on hidden tasks. As a 2027 entry under Kaggle limits it will not matter: ARC-AGI-3 is interactive and AlexNot has no action loop, while the scored-track winners spent the GPUs on open neural models. As a component it is attractive: a readable, calibrated, CPU-only program inductor costs nothing beside an open model on the same box, and the AlexNot-ODE variant (562 of 640 runs recovering 8 textbook ODEs from noisy samples) shows the search transfers off grids. The natural follow-up is the one the authors propose: let a model write and extend the monkeys, keep the cheap symbolic search as verifier and fallback.

#### Tufa Labs: General approaches now beat domain-specific tricks

Jeroen Cottaar, Isaiah Pressman, Stefano Viel and Dries Smit wrote [General approaches now beat domain-specific tricks](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/general-approaches-now-beat-domain-specific-tricks), the paper behind the ARC-AGI-2 runner-up (private 90.00) and ARC-AGI-3 winner (private 72.56). The body is about 1,300 words. The evidence sits in a 13-page [supplementary site](https://tufalabs.github.io/arc-writeups/supplementary/overview.html), and the pipelines are in sections 6 and 7 above.

![Tufa Labs: what they expected to drive success (domain-specific RL and distillation, ARC-specific harness features, throughput) against what did (general base-model capability, a flexible harness that gets out of the way, throughput as a multiplier)](/imgs/blogs/kaggle-arc-prize-2026-solutions-28.webp)

**Problem.** This is a retrospective, not a new method. For most of the year the team "invested our time and resources" in ARC-specific post-training (RL, distillation), ARC-specific harness features (scene decomposition, forced world modelling) and throughput, "a multiplier for any solution". What actually drove the score was general base-model capability, a harness that is "descriptive, powerful and flexible", and throughput, still "a critical knob under compute constraints". The expected list "could have been correct" had Qwen3.6-27B stayed the best open model. Instead capability jumped through Qwen3.8-27B to Qwen3.8-Flash-Next. The conclusion: "provide the model the right environment and get out of its way."

**Method.** The claims rest on randomised factorial sweeps of simulated Kaggle runs. Each run plays the real agent on a B200. A machine model of the Kaggle box, fitted on real Kaggle runs, charges every request the decode and prefill time the Kaggle GPUs would take, so each feature pays its true throughput cost. Every run draws all seven factors independently from its seed. One OLS regression with HC3 standard errors then reads each level against the submitted one. Why not one-at-a-time ablations? Each would "take a 12-hour run on Kaggle's four-L4 machine per setting and per repeat, far more compute than we had." The ARC-AGI-2 sweep simulates 12 hours on 240 games: 45 runs, R² 0.86. The ARC-AGI-3 sweep simulates the 9-hour run, read at 8:40, on 32 games weighted to mimic 110: 108 runs, R² 0.33. A placebo factor there gives p = 0.74, and batch effects move no estimate by more than 0.1.

**Results and ablations.** ARC-AGI-2, change at 12 h against the submitted level, 95% CI, mean of runs 81.2 ([supplement](https://tufalabs.github.io/arc-writeups/supplementary/arc2_ablations/arc2_ablations.html)):

| Factor: submitted → alternative | Δ (points) |
|---|---|
| Grids as images → text only | −6.2 ± 1.6 |
| Summarise at context limit → prune to half | −4.7 ± 1.4 |
| Two grids per pass → one | −3.2 ± 1.4 |
| Optional check function → mandatory | −2.6 ± 1.4 |
| Images → images and text | −2.6 ± 1.5 |
| File tools on → off | +1.6 ± 1.2 |
| Optional check function → off | +1.2 ± 1.8 |
| Audit turn on → off | +0.7 ± 1.4 |
| Up to 10 passes → up to 2 | −0.2 ± 1.3 |

ARC-AGI-3, change at 8:40, mean of runs 62.2 ([supplement](https://tufalabs.github.io/arc-writeups/supplementary/arc3_ablations/arc3_ablations.html)):

| Factor: submitted → alternative | Δ (points) |
|---|---|
| Optional world model → none, no file tools | −4.2 ± 2.0 |
| Optional world model → mandatory | −3.5 ± 2.0 |
| Optional world model → none | −2.7 ± 2.1 |
| Board image on → off | −2.7 ± 1.6 |
| Action and token costs stated → not stated | −1.9 ± 1.6 |
| Level reflection, segmentation, frame differences, strategy audit off | −0.9 to +0.7, each ± 1.5 to 1.6 |

The base-model claim gets two more tables ([harness comparisons](https://tufalabs.github.io/arc-writeups/supplementary/harness_comparisons/harness_comparisons.html), [RL](https://tufalabs.github.io/arc-writeups/supplementary/rl_training/rl_training.html)). With the model held fixed, the harness matters a great deal. The Duck scores 90.2% on ARC-AGI-2 against 76.6% for Qwen Code and 12.0% for an adapted ARC Prize loop. The Seal scores 66.7% on ARC-AGI-3 against 34.8% and 0.17%. With the harness held fixed, RL matters little once the model is strong:

| ARC-AGI-2 submission | Public LB |
|---|---|
| Base Qwen3.8-27B, three same-code runs | 43.8, 45.0, 48.6 |
| 27B + GRPO LoRA; further-trained, with inference fixes | 49.9; 58.3 |
| First untrained Flash-Next | 71.1 |
| Flash-Next + GRPO LoRA, two checkpoints | 85.3, 84.3 |
| Untrained Flash-Next, 7 to 18 Oct | 81.8 to 88.1 |

![Tufa Labs' RL evidence: on the ARC-AGI-2 public leaderboard RL lifted Qwen3.8-27B from 43.8 to 48.6 base to 49.9 and 58.3, a newer untrained base model jumped to 71.1, and RL-trained Flash-Next at 85.3 and 84.3 sat inside the untrained 81.8 to 88.1 range; in controlled ARC-AGI-3 tests RL lifted the 27B from 9.4% to 22.1% held-out but moved Flash-Next only from 45.5% to 45.9%](/imgs/blogs/kaggle-arc-prize-2026-solutions-40.webp)

Controlled ARC-AGI-3 tests agree: the 27B gained 12.7 points held-out (Holm p 3e-6), while Flash-Next under PPO went from 45.5% to 45.9% (p 0.866). A continuation diagnostic shows why. Across 76 replayed states, continuations from successful first responses won 49.8% of the time and those from failed ones 46.9% (+2.91, 95% interval [−2.01, +7.88]), so there is little credit for RL to assign. RL fixes a small model's visible bad habits. Flash-Next "already has a strong, consistent base policy."

The effects that clear zero concern what the model sees and how much reasoning it keeps, plus not forcing it: mandatory checks or world models cost 2.6 and 3.5. ARC-specific tricks sit within ±1. The harness comparison is weaker evidence than the sweep, and the supplement says so: these are "complete system comparisons" with different checkpoints, budgets and serving settings. At matched generated tokens Qwen Code still trails by 17.8 points on ARC-AGI-2 (72.5% against 90.2%) and 12.5 on ARC-AGI-3 (34.8% against 47.3% at 231K tokens), and most of the adapted ARC Prize loop's 0.17% reflects one action per model call at medium effort. A GPT-6.1 Sol control reached 54.8% in that same bare loop, which is the supplement's hint that stronger models need less scaffolding. On the RL side, the 27B's gain also replicates on static grids, 46.3% to 51.9% on 47 held-out hard ARC-AGI-2 puzzles over 50 passes (p = 0.003), while a selected Flash-Next GSPO adapter moved only 75.8% to 78.3% on 89 held-out puzzles (p about 0.1) and showed no improvement in simulated Kaggle runs ([RL supplement](https://tufalabs.github.io/arc-writeups/supplementary/rl_training/rl_training.html)). Features the team had adopted earlier bought nothing measurable: the audit turn, the check function, ten passes. Three caveats from the supplement bound the strongest claims. Only 6 runs kept two grids per pass ("Read this row with more caution than its interval suggests"). At the submitted world-model level, removing the image costs 0.8 ± 3.0. And the world-model effect flips with time: runs without one lead by up to 3.9 points at 2 h, and the optional model overtakes only at 5 to 6 h.

**Code.** [Tufalabs/arc-prize-2026](https://github.com/Tufalabs/arc-prize-2026) (MIT-0) has both harnesses, the sweep tooling, RL, pruning and drafter training. The regression notebooks are not released. Each sweep run draws its factors in [`sweeper/knobs.py`](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc2/packages/sweeper/src/sweeper/knobs.py#L215-L228):

```python
def knob_rng(seed: int, name: str) -> random.Random:
    """This knob's own stream.

    Per knob, not per batch: a shared stream would make every knob's value
    depend on which other knobs were declared, so adding one to a running
    experiment would silently redraw the rest and split the pool.
    """
    return random.Random(f"{seed}:{name}")


def draw_values(knobs: Mapping[str, Knob], seed: int) -> dict[str, Any]:
    """Draw every knob for one seed. Deterministic, and independent of the
    order the knobs were declared in."""
    return {name: knobs[name].draw(knob_rng(seed, name)) for name in sorted(knobs)}
```

`knob_rng` gives each factor its own random stream, seeded by the string `"{seed}:{name}"`, so a factor's level depends only on the run seed and its own name. `draw_values` draws every factor in sorted order; a `Choice` knob is a uniform pick over its levels. The design is fully crossed, and it can grow mid-experiment: adding a factor never redraws the old ones, so finished runs stay in the pool.

**Budget.** The scored entries ran at about 900 tok/s for 12 h on 4x L4 (ARC-AGI-2) and about 3,200 tok/s for 9 h on one RTX PRO 6000 (ARC-AGI-3). The sweeps packed three ARC-AGI-2 or six ARC-AGI-3 runs per B200. The Flash-Next RL study used 400 episodes and about 129 million training targets. No GPU-hour or dollar totals are published.

**What it admits.** No RL variant (PPO, DPPO, GRPO, Dr. GRPO, GSPO) reliably helped Flash-Next. Distilling Kimi K3.1 Pro cut tokens but left the model getting "significantly more tasks wrong". The simulator clock was never refitted after the final serving stack, and the game sets lean towards hard tasks. "Our results do not categorically rule out ARC-specific fine-tuning of larger models, but show that it is much harder."

**How ARC Prize framed it.** Only through the scored entry: "Tufa Labs won the ARC-AGI-3 top score prize with an agent that could write its own emulator and try out a plan before spending a move in the game."

**Assessment.** The thesis describes where the frontier sat in 2026, and the leaderboard ladder supports it better than any ablation. The first untrained Flash-Next beat the best RL-trained 27B by 12.8 points, while RL on Flash-Next stayed inside its own run-to-run spread. Chen and Frieder reached the same RL verdict independently (next subsection). The durable contribution is the method: a randomised factorial under a simulated Kaggle clock, ranking features net of their throughput cost for far less than one real run per setting. Its limits are real. The ARC-AGI-3 fit explains a third of the variance, the image effect runs opposite to Chen and Frieder's harness, and the world-model result depends on the clock. For ARC Prize 2027 under the same limits I expect the direction to hold: the newest open model that fits sets the ceiling, and the harness should explain, equip and step back. Re-sweep the specific settings for the new model with more than 45 runs, though. Also note what this sweep never varied: the structure that beat it on ARC-AGI-2 by 1.25 private points, two independent solvers and a refiner.

#### Yi-Chia Chen and Simon Frieder: Engineering Reasoning Agents

Yi-Chia Chen and Simon Frieder (Fields Model) wrote [Engineering Reasoning Agents for ARC-AGI-2 and ARC-AGI-3](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/paper.pdf), an 85-page report on the ARC-AGI-2 winner (private 91.25) and ARC-AGI-3 runner-up (private 71.16). It predates the private results, so it reports public scores (87.22 and 75.56). A later revision of the same awarded work, retitled [No Silver Bullets for Top-Ranked ARC-AGI-2 & 3 Agents](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf), keeps the numbers but shifts tables from Table 4 on by one; table numbers here are the awarded PDF's. The pipelines are in sections 6 and 7 above.

**Problem.** The goal was to run a frontier-style coding agent offline on an open 176B mixture-of-experts model, with 128 sessions on four L4s and 110 games on one RTX PRO 6000. The report treats this as a systems problem and an evidence problem. The motivating observation (§4.5): "Passing every demonstration still did not guarantee a correct test prediction". In one run, 114 of 120 first solvers passed every demonstration, yet pass@1 was 82.50. The [Kaggle writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793907209013) says it more sharply: "Independence matters because fitting every demonstration does not establish the intended rule."

**Method.** The pipeline matters less to the claims than the measurement discipline. Comparisons are paired, with both arms sharing first-solver sessions where possible, and come with bootstrap 95% intervals. Section 3.6 measures the noise floor first: 18 baseline rounds averaged pass@1 82.66 with a between-round SD of 2.90. That puts the minimum detectable effect at 8.4, 5.1 and 4.1 points for 1, 3 and 5 treatment rounds. On ARC-AGI-3 the paired per-game SD was 19.2. Changes were proposed by LLM trace readers (223 calls, USD 163.62) and kept or reverted on a paired score.

**Results and ablations.** The model dwarfs everything else. On one ARC-AGI-2 protocol, Qwen3.8-27B scored about 59%, GLM-5.3-Flash 71.25% and Qwen3.8-Flash-Next 88.61%; their best fine-tuned 35B student reached 42.78%. Three §3.2 observations fixed the design. Running the model's own `transform()` beat its stated answer by 5.4 points (27 wins to 9, p = 0.0039). Handing work on as sandbox files beat a written summary, 72.78% to 81.11% at equal tokens. And image-only grids scored 51.94 pass@1 against 85.28 with readable values, the opposite direction from Tufa's sweep, where images beat text by 6.2. Both are single-harness findings.

The design rule, independence before inspection, rests on Table 5:

![Chen and Frieder's paired local tests: a second independent solver adds 6.11 points, replacing it with a verifier of the first solution scores 5.97 lower, and a refiner adds 2.92, then 4.58 in a fresh run](/imgs/blogs/kaggle-arc-prize-2026-solutions-29.webp)

| Comparison (pass@2, 120 public tasks) | Δ points [95% CI] | Output tokens |
|---|---|---|
| Independent second solver vs first only | +6.11 [+2.5, +10.4] | 16.1M vs 8.1M |
| Sequential (sees first) vs independent | +0.83 [−2.9, +4.6] | 17.6M vs 16.1M |
| Verifier session vs independent | −5.97 [−10.6, −2.1] | 3.8M fewer |
| Refiner over two independent, round 1 | +2.92 [+0.4, +6.3] | 21.5M total |
| Refiner over two independent, round 2 | +4.58 [+1.7, +8.3] | n/a |
| Three-candidate vs two-candidate refiner | 0.0 [−3.3, +2.9] | 29.6M vs 21.5M |

Source: [paper Table 5](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/paper.pdf), p. 15. A verifier with no hypothesis of its own does worse than a second hypothesis. A third candidate buys nothing at 37% more tokens. In full-schedule replays (Table 6) the second solver adds 5.0 to 8.5 points in every row, while later stages add up to 4.23 in simulation and lost 0.42 in the one Kaggle rehearsal.

Most other changes were nulls (Tables 8 and 14). A mined toolkit scored +0.57 [−2.04, +3.11] and was kept only for its 3.1% token saving. An alternative-reading second answer scored +1.81 [−0.12, +3.78]. Test-time augmentation scored 82.64 against 83.98 ± 1.91. Reasoning in Chinese made 66 tasks worse and 25 better (p = 2.0 × 10⁻⁵), and grid-perception fine-tuning cost 3.2 and 4.6. RL reached Tufa's verdict independently (Tables 12 and 13). The shipped ARC-AGI-2 patch r4@30 gained +4.2 ± 1.7 at its 40k training budget but scored −2.5 ± 2.6 at the deployed 200k. On 513 held-out tasks pass@1 fell 3.8 and pass@2 moved −0.9 ± 1.3, with 9 to 13% fewer tokens. It shipped because shorter episodes let the late stages start: base and RL variants all simulated at 93.3 to 95.0. Single levels "taught the agent to think less and act more", which RHAE penalises.

The ARC-AGI-3 side has its own comparison table ([Table 7](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/paper.pdf), public 25 games, mostly single runs, intervals are paired per-game bootstraps):

| ARC-AGI-3 comparison | Result |
|---|---|
| Harness bake-off, 6 h | Duck 5.46, Tycho 10.24, NOOA 17.73; xhigh effort 30 to 76% worse |
| Duck vs Codex, by budget per game | 36.1 vs 21 to 23 at 150k tokens; 57.80 vs 64.69 to 69.99 at 800k |
| Context 262k to 120k | 79.70 to 78.60, with 65% of the actions |
| Pruned to 256 experts (REAP) | 63.70 (−16.0) |
| Reasoning effort medium over low | +20.97 [+11.23, +32.43] |
| Moving-camera toolkit | +4.5 [+0.6, +8.2] at 300k tokens; +2.7 [−0.5, +5.9] at 1M |
| Stuck-level reviewer and SciPy | 81.23 against 82.85; 26% of verifiable reviewer findings were wrong |

Two readings follow. The harness choice flips with the token budget, so a comparison run at a small budget would have picked the wrong agent for a nine-hour deployment that averages about 1M tokens per game. And effort is not monotone: xhigh lost to lower settings in the six-hour bake-off, while medium beat low by 21 points, which says only that the right setting has to be measured for the harness and clock in use.

What makes this a paper and not a writeup is Table 15: seven retracted conclusions, each traced to a measurement fault.

![Chen and Frieder's retracted conclusions: 4-bit weights seemed to cost 10 to 15 points until a speculative-decoding state flag proved the cause (finish rate 12.6% to 41.9%); dense attention seemed to cost 27 points (75.0 to 47.9) until equal 64k context gave 55.9 against 52.0; MoE seemed to be 4% of decode time but was about 50%; local noise floor SD 2.90, minimum detectable effect 8.4 points from one round](/imgs/blogs/kaggle-arc-prize-2026-solutions-41.webp)

| Original claim | Actual cause |
|---|---|
| 4-bit weights cost 10 to 15 points | A speculative-decoding state flag stopped long chains: finish rate 12.6% to 41.9% without it, same FP8 weights |
| PLE row pruning costs 12 points | An identity-rewrite null control cut MTP acceptance 2.71 to 1.10; scores withdrawn |
| Dense attention costs 27 points (75.0 to 47.9) | A filter counted `len(BatchEncoding)` = 2 as tokens; at equal 64k, 55.9 vs 52.0 |
| MoE is 4% of decode time | Grouped-expert kernels filed under "other"; true share about 50% |

Source: [paper Table 15](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/paper.pdf), p. 56, four of seven rows. The fix, per §12.2, was always "a control that should have shown nothing."

**Code.** [ycchen-tw/ARC-Forge-2026](https://github.com/ycchen-tw/ARC-Forge-2026) (MIT-0) holds harnesses, serving patches, training code and the notebooks as run. The [SGLang fork](https://github.com/ycchen-tw/sglang-arc-2026) is Apache-2.0, and the [training data](https://huggingface.co/datasets/fieldsmodelorg/arc-2026-training-data) is on Hugging Face. Two refiners become two attempts in [`run_arc2_seq.py`](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/agi2/work/arc_code/arc2/run_arc2_seq.py#L862-L886) (docstrings omitted):

```python
def fill(primary: list, backup: list) -> list:
    a1, a2 = primary
    if a1 is None:
        a1 = next((g for g in backup if g is not None), None)
    if a2 is None:
        a2 = next((g for g in backup if g is not None and g != a1), None)
    return [a1, a2]


def vote2(first: list, second: list) -> list:
    score: dict[str, int] = {}
    order: dict[str, tuple] = {}
    for o, pair in enumerate((first, second)):
        for k, w in ((0, 2), (1, 1)):
            if pair[k] is None:
                continue
            key = json.dumps(pair[k])
            score[key] = score.get(key, 0) + w
            order.setdefault(key, (o, k))
    top = sorted(score, key=lambda key: (-score[key], order[key]))[:2]
    return ([json.loads(key) for key in top] + [None, None])[:2]
```

`fill` repairs a refiner that returned fewer than two grids from a backup pool, which `rank_all` sorts by all demonstrations passed, then pairs passed, then votes. `vote2` gives each refiner's first attempt two votes and its second one, merges identical grids by their JSON key, and breaks ties in the order first refiner's a1 and a2, then second refiner's. When the two first attempts agree, the first refiner's second attempt survives. When they differ, both first attempts are submitted.

**Budget.** ARC-AGI-2 ran on 4x L4 for 12 h with 128 sessions. The 8-layer DFlash drafter lifted throughput from 1,330 to 2,343 tok/s at 128 sessions on short contexts (Table 10), about 12 tok/s per session. ARC-AGI-3 ran at about 2,000 tok/s on one RTX PRO 6000 for 9 h. Solvers had 200k output tokens each and the refiner 100k. No GPU-hour or dollar total is given.

**What it admits.** Leaderboard numbers are single runs. The identical base notebook ranged 84.31 to 87.22 over five runs, and an unselected variant once scored an unexplained 69.58. The finals differ in several components, so no score isolates RL. Extra stages helped in simulation and hurt on Kaggle. Section 12.3 lists silent failures, including MoE gradients 55 to 65% wrong. 20.6% of distillation tokens came from pools built from evaluation-task families. "We have not evaluated the stack on ARC-AGI-1 or on non-ARC tasks."

**How ARC Prize framed it.** Through the scored entry: "Yi-Chia used the same model on both tracks. On ARC-AGI-2, two agents wrote and tested solutions independently, then a third compared their answers."

**Assessment.** The gain comes first from the base model (88.61 against 71.25 for the next open model) and then from independence. The second solver's +6.11 is the one pipeline effect that clears zero comfortably. The verifier row shows why it works: an inspector with no hypothesis of its own cannot tell a coincidental fit from the rule. Toolkits, prompts, third candidates and RL all sit inside a noise floor the authors measured at 8.4 points for one round. The rule transfers wherever passing the visible checks does not pin down the intended function, as in code generation against sparse tests or program synthesis. For ARC Prize 2027 under Kaggle limits, two things should matter. The first is the rule itself: spend tokens on independent hypotheses, then arbitrate by execution. The second is the systems stack that made it affordable. gEAN pruning and INT3 experts, repaired by distillation on the model's own trajectories (pass@1 80.21 before repair, 85.00 shipped, against a same-day base of 81.63), plus sparse KV in host memory, put 128 agents on four L4s. RL through the deployed runtime is fine infrastructure that bought nothing at deployment budgets. The retraction table and the noise floor are what other teams should copy first.

### The other 695: what everyone else tried

![Paper-track writeups by approach family: program synthesis 133, Flash-Next agents 108, analyses 94, small models with TTT 80, off-topic 76, ARC-AGI-3 world models 73, other agents 61, hand-coded solvers 36, trained from scratch 22, RL agents 21, DeepSeek agents 2](/imgs/blogs/kaggle-arc-prize-2026-solutions-30.webp)

Counts come from classifying each writeup's opening (the full text for the eleven awarded papers) and include the awards and the host's sample writeup. Every writeup is linked from the appendix table at the end. Per family: the shared idea, what limits it, and the papers worth opening.

**Program synthesis and DSL search (133).** The biggest family enumerates compositions of hand-written grid primitives and keeps only programs that reproduce every demonstration. Many reach a few percent on training tasks and 0 of 120 on ARC-AGI-2 evaluation, because the right program is not in the language; no ranking fixes missing coverage. [The Learner Is Solved; The Language Is Not](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1789220609481) (Messay Tigistu) proves it neatly: a classifier names the applied program 52.7% of the time (chance 3.2%) and still solves 0 of 120, since none of its 12,962 programs fits an evaluation task. [Fitting Is Not Solving](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/fitting-is-not-solving-where-verified-program-sea) (Rui Codex) gets 0.0% on ARC-AGI-2 and 7.3% on held-out ARC-AGI-1, with fits that behave like lookups. [Teaching a 7B Coder](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/teaching-a-7b-coder-to-write-arc-agi-2-programs) (Andrey Vinajera-Zamora) found 1 of 7,360 sampled programs fit all training pairs. [Precision Is the Proof](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/precision-is-the-proof-a-verifier-first-symbolic) (davidfox998) gets 671 right, 0 wrong and 405 abstentions on training through a 99-view check, and [Deduce, Don't Induce](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794040984471) (johndobby) builds a Lean 4 library of 531 primitives for 7 of 112 public tasks. AlexNot is the family's awarded ceiling.

**Flash-Next and Qwen coding agents (108).** The scored-track recipe written up: Qwen3.8-Flash-Next writes and runs Python, usually inside the Duck or Franzen harness, and the gains come from pruning, quantisation and throughput rather than prompts. Rerun noise of several points hides most harness edits. [amn's 4-L4 agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793715616321) is rank 3's paper (77.22 public, other runs 78.06 to 83.06). [_hans's paper](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/spend-the-next-token-where-verification-cannot-rea) traces 22.92 to 73.89 public through verification-aware budgets. [Zatravkin's](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/let-the-model-tell-you-where-the-compute-goes) serving went from about 600 to 3,500 tok/s on one GPU. [Thinking Is the Scarce Resource](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/thinking-is-the-scarce-resource) (johnjohnant123) shows, over 100 public runs, unsolved levels cost 50.9 points against 2.6 for inefficiency, and [Rule discovery, not search](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/rule-discovery-small-model-arc-agi-3) (bil022) has the same model pass 21 levels instead of 6 when given the rules in words, a small-scale Idea Gap.

**Analyses and position papers (94).** These measure the benchmark rather than solve it, and their common finding is that most claimed gains sit inside noise and "verified" is not "correct". [Recovering the public-private correlation](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/recovering-the-publicprivate-correlation-without) (earthmaker) estimates it at -0.04 from 2,272 first attempts. [Verified Is Not Correct](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/verified-is-not-correct) (MIGAN Néomie) finds 33 of 111 demo-passing answers wrong on test. [What should an agent carry from one level to the next?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-should-an-agent-carry-from-one-level-to-the-n) (Carson Rodrigues) shows a winning action sequence re-solves the next level in 0 of 1,186 pairs: carry mechanics, not plans. [Keeping the Trainer, Removing the Update](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793987217832) (Tsitsino Dzotsenidze) zeroes the TTT learning rate and watches 30.97 fall to 9.58, and [How Do We Know an ARC Solution Is Right?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/how-do-we-know-an-arc-solution-is-right) (Robert Morong) shows a program fit on one demo reproduces a held-out demo only 32.8% of the time.

**Small models with test-time training (80).** Mostly forks of NVARC, 2025's winner: per-task LoRA on Qwen3-4B, augmentation and voting, plateauing near 30 to 33. The ceiling is generation, not ranking. [Rehearse what you ship](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/rehearse-what-you-ship-where-the-points-go-in-a-t) (JLShen025) adds a Qwen3.8-27B reasoner after TTT for a 40.94 average against about 28. [Split the Budget, Not the Votes](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/split-the-budget-not-the-votes) (Sabinx87) pools two half-budget adapters to go from about 36 to 40.0. [When Test-Time Training Silently Stops Learning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/when-test-time-training-silently-stops-learning) (Imran Ahamed) found a tokenizer bug had disabled TTT (5.0% to 27.1% once fixed), and [Variance Before Method](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/variance-before-method) (Nikolce) shows 108 of 172 outputs never had the right grid in the pool.

**ARC-AGI-3 world-model and exploration agents (73).** Mostly LLM-free agents that hash frames into a state graph, try untried actions and replay what worked. They run on CPU and score around 0.1 to 0.5, capped by squared efficiency and by not knowing the goal. [Probe Before You Prompt](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/probe-before-you-prompt-scripted-mechanic-discove) (NITISH5236GOEL) lifts 0.2477 to 0.4042 with the same 8 levels cleared, pure efficiency. [What does it cost to learn an unknown game?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-does-it-cost-to-learn-an-unknown-game) (Cristian Alexandru) learns click order to go from 189 to 260 levels over 60 seeds. [Simplicity Wins](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1791446759545) (Manuel Lasarte León) solves 6 of 25 public games with a minimal graph agent, and [Reasoning Mind without Gradients](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793775317081) (Charlie Zha) distils a logic-rule agent with a Lean world model into 25 winning routes. WARC and OPINE-World are the awarded members.

**Other LLM agents and harnesses (61).** Frontier or other open models in custom harnesses, holding the field's highest headline numbers mostly outside Kaggle's limits. [Affordance Is All You Need](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/affordance-is-all-you-need) (dennis palatov) reports 94.85% on the 25 public games with Opus 4.6 and tools. [Executable World Models in the Era of Coding Agents](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/executable-world-models-for-arc-agi-3-in-the-era-o) (Sergey Rodionov) is the WorldModeler baseline that PRO-LONG compares against (58.12% mean RHAE with GPT-5.5). [Modality-Driven Search](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/modality-driven-search-with-holistic-trace-judging) (Johan Land) reaches 72.9% on ARC-AGI-2 semi-private at USD 38.99 per task by recovering minority hypotheses voting misses. [Tokens Are Progress](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793937077113) (pomcho555) is 復活の混テキスト's paper, and Rodionov's [warped-image test](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/can-environment-agnostic-agents-solve-arc-agi-3-fr) finds GPT-6 Astra keeps 95.44% RHAE under warps and noise while GPT-5.6 Sol drops to about 15%.

**Hand-coded heuristic solvers (36).** Per-game or per-pattern rules. They look strong on public games and collapse on hidden ones, which is the family's whole lesson. [Search is not the bottleneck](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/search-is-not-the-bottleneck-what-a-frames-only-a) (Ahmed Abdalateef) scores 80.01 on public games with eighteen hand-built solvers and 0.45 without them. [I Wired a Whole Fly Brain into ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/flygi-connectome-attribution-audit) (Megus Alexandrus) cleared 73 public levels while every variant scored 0.15 on Kaggle. [The Equipped Scientist](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-equipped-scientist) (Tushar Sharma) solves 22 of 25 first levels with no game-specific constants, and [BFS-First](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/bfs-first-genuine-live-search-for-arc-agi-3) (Shreyas) gets 0.22 from white-box search against about 0.01 for a frame-only neural agent.

**Trained from scratch (22).** Small recursive or looped transformers trained only on ARC, mostly following TRM; cheap and honest, mostly low single digits on ARC-AGI-2, with Looped mdlARC the awarded exception. [Weight Averaging for Generalisation](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793986007418) (jayachdee) gets a 50M looped model to 12.08 public. [TDP-Reasoner](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793359216560) (jrjinwoo) matches TRM on small ARC-AGI-1 grids with 0.7% of its training FLOPs and scores 0% on ARC-AGI-2, and [Change-Aware Losses](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793628867286) (ArcGuy) reaches 1.25% for USD 8 of compute.

**RL-trained agents (21).** Mostly online DQN or PPO inside the ARC-AGI-3 action budget, which rarely beat random play; how actions are abstracted matters more than the learner. [Learning Within One Game](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/learning-within-one-game-dqn-and-ppo-on-arc-agi-3) (Prince Molakeng) lifts random play from 0.07 to 0.43 by clicking regions instead of cells, with learning adding nothing measurable. [A Matched Pilot Study](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/online-reinforcement-learning-for-arc-agi-3-a-mat) (Bonolo Lebepe) has random play at 0.7255 beating DQN (0.3175) and PPO (0.0000), while [PPO vs DQN](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/ppo-vs-dqn-for-online-arc-agi-3-learning) (Jan Moloto) finds the reverse ordering. The exception is LLM post-training: [Post-Training a 27B Model to 80.97](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/post-training-a-27b-model-to-80-97-on-arc-agi-2) (renxiaohan) is Ichnia's SFT, RL and RSFT run.

**DeepSeek agents (2) and off-topic entries (76).** The two DeepSeek papers are scored-track entries above: [From DSL Search to Agents](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc2-dsl-to-agents) (V | A | M, 76.25 public) and [Fit the Whale In](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794102342077) (Datatech Club, 81.81 public). The 76 off-topic entries are empty templates, copies of the TRM abstract or the overview page, pseudo-science and unrelated projects; about one paper in nine.

### Synthesis: where the paper track says ARC research is heading

ARC Prize's own reading of 2026 is a phase transition. "ARC-AGI-1 took off when models learned to reason at test time. On ARC-AGI-2, reinforcement learning with verifiable rewards made models much better at writing and checking code. On ARC-AGI-3, models began building symbolic models of unfamiliar environments to solve them." The thread calls 2026 "the year of symbolic modeling". Read side by side, the eleven papers mostly agree with that thesis and push back in three places. One way to see it is to sort them by where each one keeps what it learns about a new task.

![The eleven awarded papers placed by where the learning lives (context and logs, code and programs, or model weights) and by track: PRO-LONG, Franzen and the Idea Gap in context on ARC-AGI-3; OPINE-World in code on ARC-AGI-3; Tufa Labs, Chen and Frieder, AlexNot and Cole in code on ARC-AGI-2; Looped mdlARC and Lashen in weights on ARC-AGI-2 and WARC in weights on ARC-AGI-3; eight of eleven sit outside the weights, but the second prize sits inside them](/imgs/blogs/kaggle-arc-prize-2026-solutions-45.webp)

**1. Learning is moving out of the weights, and code is how it gets read back.** Eight of the eleven keep what they learn in context or in code. Taken together, the ablations make a sharper point than the thesis does. Keeping history only pays off once the agent can compute over it. In PRO-LONG, 11.1 of GPT-5.5's 17.2-point gain arrives only when the agent can run Python on its log. In Franzen's agent, halving context costs 18.74 points. In OPINE-World, the world model pays only when an entropy table steers exploration toward what it cannot yet explain: without that layer, Opus 4.8 falls from 78.4 to 58.2. Chen and Frieder and Tufa Labs reached the same place from the engineering side: programs checked against the demonstrations, emulators tested before a move is spent. The direction is symbolic, but "symbolic" here means executable. A summary in prose did not help Franzen, and plans copied from one level re-solved the next in 0 of 1,186 pairs in a non-awarded analysis. What carries over is a rule you can run.

**2. The weights are not finished, and the podium says so.** The second prize went to a 76M model trained only on grids, whose single clean result (looping middle blocks beats both no loop and four times the parameters at fixed size) is about latent computation, not symbols. ARC Prize itself puts it under a different heading, "Looped transformers are worth watching, too". WARC shows that a 35M predictor updated after every move learns 69% of the cells a mechanic changes, against 18% frozen. Lashen distils 17,470 generated tasks into an open 9B that answers in plain chain of thought at 74.58 private, the best no-tools result of the year. None of the three threatened the coding agents on the leaderboard, but all three are cheap enough to become components: a fast simulator, a looped block in a model you already fine-tune, a supply of verified training tasks. ARC Prize's "symbolic modeling" thesis covers the podium's first and third prizes. It does not cover the second.

**3. The bottleneck has moved from mechanics to ideas.** This is the paper track's sharpest finding, and the one that lines up with ARC-AGI-4. The Idea Gap replayed 35 failures of Franzen's public agent to the exact board and found that in 22 of them the agent had the mechanics right and missed the level's key idea. Supplying the idea lifted the full-game score from 48.96 to 66.06, though a same-length placebo of true but irrelevant rules recovered about 38% of that gain. OPINE-World's ablation is the same finding from the other side: the system loses most when exploration never uncovers a mechanic a level needs. WARC's oracle test makes the same point for world models: with the same explorer, a perfect world model reaches 1.392 RHAE against WARC's 0.455, so prediction quality is not the limit and goal inference is. ARC Prize names "open-ended invention" and "Human + AI > AI" as the two gaps ARC-AGI-4 will target, with a launch aimed at Q1 2027. Every 2026 paper that measured the problem located it in the same place: generating the hypothesis that makes the level make sense.

**4. The field learned to measure itself.** The papers that won mentions over louder numbers are the ones with controls: Vakde's fixed-size loop comparison with a stated noise floor, Tufa's randomised 12-hour sweeps read by regression, the Idea Gap's replay-and-branch design with a placebo arm, WARC's per-mechanic MechEval, Cole's discovery that a "shorter output" gain was really 16 of 60 answers stopping before a grid. Against them, 94 of the other writeups are analyses, and their recurring result is that most claimed gains sit inside run-to-run noise. A rubric that rewards Theory and Completeness pushed people to run controlled experiments, and that may be the track's most lasting effect.

**What this means for next year's competition.** ARC Prize says 2026 was the last year of the ARC-AGI-1 and -2 format on Kaggle, so the static-grid papers lose their home leaderboard. Below is my read of what will still matter under Kaggle-style limits (open weights, a fixed GPU, hours rather than dollars):

| Idea | 2027 relevance | Why |
|---|---|---|
| Append-only log plus code over it (PRO-LONG) | High, day one | Costs nothing to write and is model-agnostic; the gain depends on the open model's Python skill and on wall-clock for tool round trips |
| Cheap long context on one GPU (Franzen) | High, table stakes | Every hybrid attention-plus-SSM open model hits the same prefix-cache trap |
| Entropy-steered exploration (OPINE-World) | High as a component | The count table is cheap; the full CEGIS loop (USD 693 per game) is not |
| Replay-and-branch evaluation (Idea Gap) | High for development | It turns noisy game scores into paired level readings offline, the one thing a single daily submission cannot give you |
| Pruning sanity checks (Cole) | Medium | Any team squeezing a large MoE onto Kaggle GPUs must count completed answers, not tokens |
| Weights as memory (WARC), looping (mdlARC) | Medium, as parts | Fits the hardware easily; needs a goal-seeking harness around it |
| Generated-task distillation (Lashen) | Medium | The generator pattern transfers to interactive tasks if someone builds the verifier |
| Pure symbolic induction (AlexNot) | Low as an entry | No action loop; valuable as a CPU-side verifier and a cost floor |

The paper track's sharpest result points at what ARC-AGI-4 says it will test. Agents already learn mechanics well enough, and they can remember everything if they are given the right tools. What none of the 708 submissions demonstrated is an agent that comes up with the key idea of a level on its own. The 22 of 35 is the number to beat.

## 11. What the forum taught everyone

**The open-source relay.** After Tufa released the Duck, "all high-scoring public notebooks" built on it, so they declined to open-source for Milestone 2; Franzen's public notebook then carried most of ARC-AGI-3 ranks 3 to 20. The [ARC-AGI-3 deep-dive](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-3-2026-solutions) traces it: Franzen's contribution was a systems decision (trim history in large blocks so cached prefixes survive), and the teams that beat it most clearly added memory outside the conversation. On ARC-AGI-2 his resharded checkpoints and drafter sit under several top-10 entries. The assessment: public code raised the floor fast, so by December the private differences below the top two were mostly serving throughput on a shared agent.

**Contamination.** ARC-AGI-1 evaluation tasks sit inside ARC-AGI-2 training data, so modern ARC-AGI-1 scores prove little. The same trap reaches local evaluation: Vignesh A found the public 2025 NVARC checkpoint had trained on all 120 public-eval test pairs, and nvbanana's repo notes that ARC evaluation tasks seeded some of its synthetic data, so its CV gains on those tasks overstate generalisation (its private score is not affected).

**Noise.** Turducken's 8 identical runs had an SD of 1.9, and identical ARC-AGI-3 code spread 10.1 public points for 復活の混テキスト. Domdolus Tolus's final notebook spread 11.1 public points over five runs, and Fields Model's selected ARC-AGI-3 notebook read 71.16 private where two late reruns read 74.56 and 74.74, so the 1.4-point gap to Tufa is a statistical tie. The practical answer on both tracks was to measure in a local simulation of the full run (Tufa's randomized sweeps) instead of by single submissions. The [shake-ups post](/blog/machine-learning/learn-from-kaggle/kaggle-llm-metric-exploits-and-shake-ups) has the general lesson.

**Symbolic modelling.** ARC Prize called 2026 the year of symbolic modelling: "More and more, AI learning activity is happening outside of the weights."

## 12. What did not work

- **RL for accuracy:** Fields (pass@1 -3.8), Tufa (both tracks), okiek (ten later variants), _hans (63.5 to 71.4 versus a 69.2 base mean), Datatech, NVARC3, artificialagencylab. *Why:* on a strong base, one action barely changes the win rate (Tufa: replayed first responses from won and lost attempts won 49.8% and 46.9%), and short training episodes teach the agent to think less. The exceptions repaired compression damage (okiek's first round, +7.0 pass@2) or cut length.
- **Distillation that does not repair:** a different model (Tufa with Kimi K3.1 Pro, 復活の混テキスト 37.2% to 28.3%) and, for okiek, even its own FP8 teacher (-3.9 to -4.5), although the same idea helped Fields, guoqin gu and Datatech. *Why:* lower KL is not more solved tasks unless the training states are the agent's own.
- **Same-session review:** critics, audits and second attempts that see the first (okiek, _hans, Ravi Teja, Datatech, ArcVN). Fields measured a verifier session 5.97 points below simply solving again. *Why:* a reviewer with no new evidence mostly agrees with a plausible program.
- **Dropping reasoning to save context:** Tufa (-4.7), ArcVN (-14), rank 3 (31 to 36 points).
- **Lossy speedups:** Turducken (relaxed drafts 41.97 to 38.45), 3-bit experts without repair (66.2 to 58.7).
- **The 2025 specialist route:** Majkel1337, Domdolus Tolus and 復活の混テキスト all stalled near 30 to 35.
- **World models nobody acts on (ARC-AGI-3):** forcing a passing emulator (Tufa -3.5), or keeping one that nothing checks or searches (the last dance, Franzen's switched-off text model).

The per-track lists with every number are in the [ARC-AGI-2](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-2-2026-solutions) and [ARC-AGI-3](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-3-2026-solutions) deep-dives.

## 13. Lessons that transfer

1. **When a strong general model lands, your specialist pipeline becomes a baseline.** All ten top-10 ARC-AGI-2 solutions with a writeup run Flash-Next as a coding agent, nine as the main solver. On ARC-AGI-3 the same holds for every documented team.
2. **Buy tokens, then allocate them.** okiek's curve and Majkel's staircase follow throughput, while perfect selection would add only 0.8 (okiek) or 1.5 to 3.3 points (復活の混テキスト). Once throughput saturates, _hans's gain came from moving tokens to doubted tasks.
3. **Compress for accuracy per token.** Calibrate pruning on your agent's traces and protect tool-call tokens (ranks 4, 8, 13, 20), and gate every speed-up on fidelity to the full model (NVARC3, Zatravkin).
4. **Spend the second attempt independently** (ranks 1, 5, 7, 8, 9, 13): a fresh session cannot inherit the first reading's mistake.
5. **Trust answers by how early they verified** (_hans, Ravi Teja); the signal costs nothing to log, though it also tracks task difficulty.
6. **Measure with paired local runs, not the leaderboard** (Tufa's sweeps, ArcVN's sign flips); single submissions differ by more than most effects.
7. **Give the agent memory and a verifier it can write (ARC-AGI-3).** Notes that survive trims (Turducken, +8.8) and a tested, optional emulator (Tufa) were the harness changes with measured value.

**If you enter a competition like this:** start from the strongest open model and cut it with your own traces; measure tokens per hour before any harness idea; make answers verifiable; run attempts independently; keep notes that survive trims; budget repeat runs before believing a delta.

## Appendix: All paper-track writeups

All 706 published paper-track writeups (705 entries plus the host's sample), in order of creation. Family and key idea are classified from each writeup's opening, so treat them as a guide, not a review. Awards are marked (HM is an honourable mention) and each awarded paper is dissected in section 10.

| # | Writeup | Family | Key idea |
|---|---|---|---|
| 1 | [Less is More: Recursive Reasoning with Tiny Networks](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-prize-2026-sample-writeup) (host sample), Greg Kamradt | off-topic | organizer sample reproducing TRM abstract, no new method |
| 2 | [Memory-Augmented Exploration with Statistics-Driven Planning for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1774464661086), Suneet Kumar Saini | AGI-3 world model | action statistics memory plus UCB1 planner, no LLM, CPU only |
| 3 | [Sovereign Alpha: The Babel Resonance Engine](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/sovereign-alpha-the-babel-resonance-engine), Franck Coppi | off-topic | off-topic "topological resonance" text, no ARC method |
| 4 | [Compositional Intelligence for ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1774489597554), Ra'uf Fauzan Rambe | off-topic | vague compositional reasoning abstract, no method or results |
| 5 | [From Patterns to Reasoning: Enhancing Generalization in ARC Tasks](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1774490022174), Ra'uf Fauzan Rambe | off-topic | vague hybrid pattern plus reasoning abstract, no results |
| 6 | [New Writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1774499788679), Bosco Channel | off-topic | copy of TRM paper abstract, no new method |
| 7 | [Human-Like Reasoning Model](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1774506967442), RimonBarua | program synthesis | rule engine ranks candidate object programs with beam search |
| 8 | [Learning When to Doubt: Metacognitive Control for Adaptive Reasoning in ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1774515192788), Jeki Wan Taufik | analysis | compares four reasoning strategies on accuracy versus calibration |
| 9 | [New WriteupARC Prize 2026: Paper Track Submission](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1774515733099), Hitha Mohan. A | off-topic | generic placeholder outline, no concrete method |
| 10 | [ARC Prize 2026 - Paper Track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1774517003822), p.chaitanya sree haryaksha | off-topic | copy of competition overview text, no method |
| 11 | [CTE: Cognitive Traversal Engine for AI Self-Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/cte-cognitive-traversal-engine-for-ai-self-reason), Zontonnia | off-topic | off-topic K-8 education concept graph, no ARC method |
| 12 | [ARC-3: DoanThanh ARC3 Solver for Solving ARC Tasks](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1774572689049), Thanh Doan 123 | program synthesis | object extraction and transformation hypotheses, no results reported |
| 13 | [Nexus AI: Systemic Reasoning with the Income Method](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1774613690100), Peter Johansson | off-topic | three-sentence Swedish blurb, no method |
| 14 | [True Intelligence](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1774638330270), SIVA S | from scratch | recursive transformer plus symbolic search with verifier, score 0.28 |
| 15 | [Program Induction with Simplicity Bias for Generalization in ARC Tasks](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/program-induction-with-simplicity-bias-for-arc-gen), Harishkumar Nagarajan | program synthesis | composed primitive transforms ranked by MDL simplicity penalty |
| 16 | [JARVIS V10: Solving ARC-AGI via Absolute State Symbolic Synthesis](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/jarvis-v10-solving-arc-agi-via-absolute-state-sym), ibrahimraza Cia7 | off-topic | off-topic hype about symbolic synthesis, no concrete method |
| 17 | [The 16GB Ceiling](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1774780682397), Ryan Chen | small model + TTT | reproduces 4B per-task LoRA TTT pipeline, best 32.64 |
| 18 | [OGTR ARC Paper](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/ogtr-arc-paper), Lâm Thanh | program synthesis | Vietnamese outline of object-graph rule induction with MDL, no results |
| 19 | [Recursive Agent Policies: Solving Interactive ARC-AGI-3 Tasks via Neuro-Symbolic](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1774877935962), Vijay Ram | other agent | LLM agent with symbolic actions and lookahead, claims 78.4% on 25 games |
| 20 | [ARC Prize 2026 - Paper Track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-prize-2026-paper-track), Fernando Liazar Luemba Salvador | off-topic | off-topic cell-tracking notebook, no ARC method |
| 21 | [DRF-MWU + A.I.D.A : Dynamic Recursive Field Model With Modulated Weights Update](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1775244786940), Sonia Adeka | from scratch | sub-1M recursive two-track field model, no score |
| 22 | [AI Smart Village Security System (Offline Adaptive Intelligence)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/ai-smart-village-security-system-offline-adaptive), VISHAL V | off-topic | off-topic security anomaly detector, no ARC method |
| 23 | [nAit or Right](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/nait-or-right), T.-C. Chang | off-topic | two-sentence claim for geometric priors, no method |
| 24 | [Brain version one](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1775289011519), Adrien Thomas | off-topic | off-topic "Lattice Brain" pseudo-science, no ARC method |
| 25 | [Neural-Guided Program Synthesis with Meta-Learned Abstractions for ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neural-guided-program-synthesis-with-meta-learned), Ashish Nautiyal | program synthesis | neural-guided DSL beam search outline, no results |
| 26 | [ARC-Trace: FSM reasoner using chess-style backtracking for grid By Engycation](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-prize-2026-paper-track-by-engycation), اسامه غندور جريس Osama Ghandour Geris | program synthesis | planned finite-state reasoner with chess-style backtracking, no results |
| 27 | [Lock-and-Key Stochastic Connectivity](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1775847146418), Arsenii Shabrov Nikolaevich | off-topic | off-topic neural connectivity idea, no ARC method |
| 28 | [VeilSight Omega: Deterministic Action Suppression in General Intelligence Regime](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/veilsight-omega-deterministic-action-suppression), Damon Rice | off-topic | off-topic "Structural Resilience Index" text, no solver |
| 29 | [Latent Program Induction via Recursive Symbolic Reasoning for ARC Generalization](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1776259704865), belkhir bouhzem | program synthesis | latent program induction with MDL pruning, no results |
| 30 | [ARC-Paper track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-paper-track), Chaitanya Jamble | program synthesis | baseline representation, rule induction, prediction pipeline, no scores |
| 31 | [Cascaded Neuro-Symbolic Program Synthesis for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1776374189060), Sébastien henry | program synthesis | cascade of DSL search, LLM code and neural predictor |
| 32 | [AnnotateX: Annotation-Guided Reasoning for Abstract Visual Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/annotatex-annotation-guided-reasoning-for-abstrac), Shyam Desigan | hand-coded | four strategy families with self-consistency voting, no score |
| 33 | [Evidence-Bounded Scheduling and Memory Policies for Interactive ARC Agents](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1776519847015), saurb | other agent | LLM tool agent with scheduling and memory policies, score 20.61 |
| 34 | [AI-Based Multi-Hazard Prediction for Industrial and Underground Mine Safety](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1776739057640), Harsh Tiwari AJ | off-topic | off-topic mine-safety IoT system, no ARC method |
| 35 | [Volcan: Morphogenetic Cellular Automata for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/volcan-morphogenetic-cellular-automata-for-arc-ag), Junwoo Park | from scratch | 111K-parameter neural cellular automaton with LoRA TTT, 9.7% held-out |
| 36 | [MDL Program Synthesis for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/mdl-program-synthesis-for-arc-agi-2), Francis Banda | program synthesis | shortest program over 30 spatial primitives, no training |
| 37 | [Procedural Refinement by LLM-driven Algorithmic Debugging for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1777115216839), ZoeLeaf | other agent | LLM plus Prolog debugger, 56.67% Pass@2 with Gemini-3-Flash |
| 38 | [Hybrid Theory-Based Agents for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1777181869537), Nay Linn Aung | AGI-3 world model | Bayesian symbolic world model with info-gain actions, RHAE 0.0 |
| 39 | [Hybrid Symbolic/Neural Solver for ARC-AGI: Verified Program Search + Test-Time T](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1777280392875), anagha kv | program synthesis | depth-2 typed DSL search plus small-LLM TTT, cross-solver selection |
| 40 | [M.Tech Logic: Hierarchical Segmentation and Directional Gravity for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/m-tech-logic-hierarchical-segmentation-and-direct), Jeevani | hand-coded | color masks, components and four-direction gravity primitive |
| 41 | [Hierarchical Color-Connectivity Segmentation for ARC).](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1777598267111), Jeevani | hand-coded | hierarchical color segmentation with gravity direction search |
| 42 | [CD-NPS: Cognitive-Developmental Neuro-Program Synt](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/cd-nps-cognitive-developmental-neuro-program-synt), ShenLingWei | program synthesis | education-inspired scaffolding for program synthesis, no results |
| 43 | [Project Nitron: An Autogenous Meta-Reasoning Framework](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/project-nitron-an-autogenous-meta-reasoning-frame), Janak jain | off-topic | one-sentence self-evolving agent blurb, no method |
| 44 | [Adaptive Neuro-Symbolic Reasoning for ARC-AGI Generalization](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1777652999992), Adarsh K S | program synthesis | object-centric transforms with beam search and refinement, no results |
| 45 | [Matrix-Logic Synthesis:A Symbolic Transformation Engine for ARC-AGI using MATLAB](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1777690268856), Tusar Ranjan Panda | hand-coded | MATLAB connected-component object analysis and rule matching |
| 46 | [Future of ai](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/future-of-ai), Sathinarayana Reddy | off-topic | incoherent text about AI future, no ARC method |
| 47 | [Maxwell-ARC v2: A Five-Field Physics Solver for Abstract Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/maxwell-arc-v2-a-five-field-physics-solver-for-ab), Farly Setiawan | hand-coded | five Maxwell-inspired grid rules, unverified 50% claim |
| 48 | [Task-Aware Heuristic ARC Solver with Lightweight Memory Adaptation](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1777798132450), Kazi Aishikuzzaman | hand-coded | retrieval memory with heuristic action planning, no numbers |
| 49 | [Cognitive Logic Synthesis: Advanced Visual Reasoning Engine](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1777993086687), Pro Analyst | program synthesis | thin object-centric rule synthesis description, no results |
| 50 | [SOLVER BASE (Python)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1778031123166), willian oliveira | program synthesis | bounded primitive transform sequence search with similarity scoring |
| 51 | [TranscendPlexity: LLM-Guided Program Synthesis for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1778041699730), Evan Pieser | other agent | Claude-written offline solvers plus training-solution lookup, 102 of 240 |
| 52 | [NIKA Substrate Observer](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/nika-substrate-observer), sushain devi | off-topic | off-topic DeepSeek truth-circuit interpretability study, not ARC |
| 53 | [Simple Solution for ARC Challenge](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/simple-solution-for-arc-challenge), Mohamed Raji | small model + TTT | Gemma with text grids and chain of thought, no results |
| 54 | [New Writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1778495043641), Camille Campbell | program synthesis | LLM proposes strategies compiled to object-graph DSL programs |
| 55 | [. J ish unl dm ka go](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/j-ish-unl-dm-ka-go), Naitik Jain | off-topic | gibberish text, no ARC method |
| 56 | [Verifier-Guided Program Induction for ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/verifier-guided-program-induction-for-arc), Jason Sullivan | program synthesis | verifier-gated program induction with repair, 14/14 documented tasks |
| 57 | [New Writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1779027108691), Christian Berndt 01 | off-topic | off-topic German scoring-threshold text, no method |
| 58 | [Cross-Track Baseline for ARC Prize 2026](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/cross-track-baseline-for-arc-prize-2026), Roxd Km | hand-coded | heuristic transforms and color maps, admittedly not state of the art |
| 59 | [Motor de Razonamiento por Induccion de Reglas con Verificacion Simbolica para Ta](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1779063051733), LUIS JEFERSON LUDENA PARDO | program synthesis | Spanish paper: minimal DSL rules verified on all pairs |
| 60 | [Phase-Stabilized Inference: Real-Time Reasoning Instability Detection for ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/phase-stabilized-inference-real-time-reasoning-in), Stephen Bonney | other agent | stability wrapper drops unstable hypotheses, 95% on simulated benchmark |
| 61 | [Latent Accounting Program Induction for Adaptive Financial Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/latent-accounting-program-induction), Leneen | off-topic | off-topic accounting ontology induction, not ARC |
| 62 | [Levels, not actions: where a 1.2% ARC-AGI-3 agent loses its score, and why the mean...](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1779441803879), Liew Keong Han | other agent | plan-then-act LLM harness, best 0.80 on hidden games |
| 63 | [Failure-Driven Substrate Discovery for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1779504909511), Tim Haserjian | AGI-3 world model | human-in-loop ontology discovery from failed runs, score 0.0 |
| 64 | [New Writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1779721384143), Revan Alaskarov | off-topic | off-topic voice assistant idea, no ARC method |
| 65 | [Neural-Symbolic Hybrids for Abstraction and Reasoning: Advancing Generalization](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neural-symbolic-hybrids-for-abstraction-and-reason), Paul Joseph | program synthesis | LLM hypotheses, neural cellular automata and DSL checks, cherry-picked tasks |
| 66 | [Neuro-Symbolic State Graphs for Interactive Reasoning: ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1780091511464), mohamed mamdouh | AGI-3 world model | state-transition graph with action tracking, 0% on ls20 |
| 67 | [Shape-Safe Heuristic Ensemble for ARC Benchmark](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/shape-safe-heuristic-ensemble-for-arc-benchmark), Bahniman Bharadwaj | program synthesis | NumPy ensemble of seven heuristics, 9.8% on ARC-AGI-2 eval |
| 68 | [Offline Compositional Agents for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/offline-compositional-agents-for-arc-agi-3), Dr Chandrasen Pandey | AGI-3 world model | frame graph, object forward model and gated LLM, 29/183 levels |
| 69 | [When Does Masking Help? A Controlled Ablation of Graph Exploration on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/when-does-masking-help-a-controlled-ablation-of-g), Thanh Nguyen | AGI-3 world model | frontier graph explorer with counter mask, 15/25 games reach a level |
| 70 | [Regressive Plasticity Schedule](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/RPS), Jason Feng | off-topic | link-only body to external PDF, no method in writeup |
| 71 | [MC AI - SOVEREIGN](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1780691153613), Mark Coffey | off-topic | off-topic "physics-informed" agent text, no ARC method |
| 72 | [Modality-Indexed Program Search for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/modality-indexed-program-search-arc-agi-2), Wilson Mugabo | program synthesis | copies training solutions for overlapping IDs, symbolic search as future work |
| 73 | [Multi-Strategy Pattern Detection for Abstract Reasoning Tasks](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1780869504707), Laurien Michel Muhire | hand-coded | geometric, color remap and scaling rules, about 1.2% training |
| 74 | [Failure as Signal: Knowledge-Free Compositional Reasoning for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1780992746265), yuanyezhiyin2 | program synthesis | typed compositional MDL search that diagnoses missing representations |
| 75 | [COSMOS: Compositional Object-Centric Synthesis with Memory-Guided Online Search](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1781175785997), D0CT0R | program synthesis | object-centric MDL search with episodic memory, 38.2% pixel accuracy |
| 76 | [ARC-AGI-2 or ARC-AGI-3 prediction](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-agi-2-or-arc-agi-3-prediction), Shreyas Rastogi | other agent | code dump of four LLM agent roles, no results |
| 77 | [AUCPID Omniscient Solver (AOS) v5.0: A Formally Verified Program Synthesis Engin](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/aucpid-omniscient-solver-aos-v5-0-a-formally-ve), Paul AGYEMANG | program synthesis | deterministic 244-primitive DSL with confidence checks, no score |
| 78 | [Cracking the ARC: A Neuro-Symbolic Path to General Intelligence](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/cracking-the-arc-a-neuro-symbolic-path-to-general), Tanmoy Pramanik | off-topic | two-sentence neuro-symbolic claim, no method |
| 79 | [NeuroSymbolic ARC Engine](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neurosymbolic-arc-engine), samuel pangaribuan | program synthesis | notebook prototype of object detection and rule search, no results |
| 80 | [Interactive Agentic Architecture for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1781437908093), Singh Priyanshu | AGI-3 world model | thin explore, hypothesize, verify loop description, no numbers |
| 81 | [AMALE: Adversarial Multi-Agent Logic Engine for ARC Puzzles](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/amale-adversarial-multi-agent-logic-engine-for-ar), Ahmed Abdelhmed | hand-coded | detector chaining flips and inversions, self-reported 100% own tests |
| 82 | [Field-Theoretic Generalization: Solving the Abstraction and Reasoning Corpus](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/field-theoretic-generalization-solving-the-abstra), Connor Murphy | off-topic | off-topic quantum-field metaphor text, no method |
| 83 | [Neuro-Symbolic Program Synthesis: A Self-Correcting Path to AGI in ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neuro-symbolic-program-synthesis-a-self-correctin), Anoop Singh | program synthesis | LLM proposes concept, deterministic symbolic code executes it |
| 84 | [Reaching Is Not Solving: A Falsification Map of ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1782239980422), pscamillo | AGI-3 world model | rule-based Go-Explore graph explorer, public score 0.48 |
| 85 | [qerq rqew rqwe](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/qerq-rqew-rqwe-r), Hanwen Zhang | off-topic | gibberish placeholder text, no method |
| 86 | [ARC learning as child](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-learning-as-child), kaushlendra | hand-coded | verified symbolic rules with object-role validators for recoloring |
| 87 | [Confidently Wrong: Test-Time Training Spends the Refinement Signal](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1782441565785), Anvith Pothula | analysis | reproduces 4B TTT at 31.4%, refinement recovers 0 to 3 |
| 88 | [ARC Prize 2026: Logic Transformation Mode](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/ARC-PRIZE-MODEL), Kholoud BARKAT MOHMED ELSAFY | hand-coded | NumPy flip and Kronecker rule checks with fallback, no score |
| 89 | [Runtime-Validated GPT-OSS Reasoning for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/runtime-validated-gpt-oss-reasoning-for-arc-agi-2), 暗黑AGI | other agent | GPT-OSS-120B writes convert functions verified on training pairs |
| 90 | [Adaptive Program Synthesis via Test-Time Training for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/adaptive-program-synthesis-via-test-time-training), LE Danger444 | small model + TTT | fine-tuned code LLM refines programs in TTT search loop |
| 91 | [Evidence-Gated Agentic Play](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/evidence-gated-agentic-play), Juan Lavieri Goiri | other agent | plan, execute, reflect agent with librarian world model, thin |
| 92 | [BFS-First: Genuine Live Search for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/bfs-first-genuine-live-search-for-arc-agi-3), Shreyas | hand-coded | white-box BFS on shipped simulator, 0.22 versus 0.01 frame-only |
| 93 | [Knowing the Dynamics Is Not Knowing the Goal: a FOPG World Model for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/ierm2-fopg-world-model-for-arc-agi-3), Imed Magroune | AGI-3 world model | hierarchical forms, objects, programs, goals world model, 3.05% |
| 94 | [ARC PAPER](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1783019912931), Persévérance | off-topic | off-topic emotional-decoding pseudo-science, no method |
| 95 | [Libraries Versus Composers](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/libraries-versus-composers), Isaiah Nwukor | analysis | argues for on-the-fly primitive composer over frozen library |
| 96 | [The Zero Percent Barrier: Why Scaling Fails on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1783073531688), Editor Jugnu AI | analysis | empty-grid zero baseline plus argument scaling cannot solve ARC-AGI-2 |
| 97 | [Stochastic Exploration Baseline for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/stochastic-exploration-baseline-for-arc-agi-3), rumbling b | AGI-3 world model | reproduces Stochastic Goose online CNN action model as baseline |
| 98 | [What the Frame Doesn't Show, and What's Missing: Interaction-Aware Perception](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-the-frame-doesnt-show-why-arc-agi-3-resists), khj1222 | analysis | frame-only agents fail, 0.12 versus 1.04 engine exploit |
| 99 | [ARC-Prize-2026 Paper Track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1783137766296), Yash Raj | program synthesis | twenty verified primitives, 3.3% training, 0% evaluation |
| 100 | [ARC Paper 2026 Track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-paper-2026-track), Yash Raj | program synthesis | up to three composed primitives, 4.1% training, 0% evaluation |
| 101 | [Minimal Networks, Maximum Generalization: TRM++ for ARC‑AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/minimal-networks-maximum-generalization-trm-fo), Mantsha Nawaz | from scratch | TRM++ 9M recursive model claims 10% on ARC-AGI-2 |
| 102 | [A Simple Rule-First Baseline for ARC-AGI Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1783235442893), IBRAHIM RIFAT | hand-coded | rule-first deterministic transform baseline, no score |
| 103 | [DEQGT: Integer Geometry Detective](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/dormant-geometric-first-principles-consvervation), Hans Simmons | off-topic | off-topic integer-geometry manifesto, no ARC method |
| 104 | [World Model Idea Paper](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1783399928074), YellwoJune083 | AGI-3 world model | proposed growing VQ-codebook object world model, idea only |
| 105 | [ResNet Behind the Gates: Crafting an Autonomous Action Agent for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/resnet-crafting-arc-agi-3-26), unknown | RL agent | off-policy ResNet RL agent with shaped rewards, no score |
| 106 | [Learning Latent Program Spaces through Neural DSL Navigation](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/learning-latent-program-spaces-through-neural-dsl), Julien LIVET | program synthesis | GNN, CNN and Transformer embed DSL programs for guided search |
| 107 | [Constraint at the Boundary: Why the Symbolic Layer Emerges at the Interface](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/constraint-before-control), Vladimir Yakunin | analysis | argues verification belongs at agent-environment interface |
| 108 | [Stochastic goose writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/abshafinewupgraded), unknown | AGI-3 world model | describes StochasticGoose online CNN preferring frame-changing actions |
| 109 | [The Genesis of Fluidity: Recursive Program Synthesis and Test-Time Adaptation](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-genesis-of-fluidity-recursive-program-synthes), QweekOS | program synthesis | depth-2 geometric DSL graph search with 5 second timeout |
| 110 | [Auditing ARC-AGI-2's Shortcut Resistance: Verified Coverage Bounds](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/auditing-arc-agi-2s-shortcut-resistance-verified), ianwulalala | analysis | exhaustive hypothesis audit, 30/1000 training but 0 of 120 eval |
| 111 | [Active Falsification: Efficient Exploration & Goal Inference for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/active-falsification-arc-agi-3), hydrogenbonds | AGI-3 world model | information-gain falsification then shortest-path exploitation, CPU only |
| 112 | [Understand, Post-Train, Deploy: A Deep-Thinking Hybrid MoE for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1783851881869), Yanming (Owen) Dong | Flash-Next agent | Qwen3.8-Flash-Next coder with expert pruning, 27.92 to 69.72 |
| 113 | [Refinement as Amortized Bayesian Inference](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1783923429852), Aymen Mejri | analysis | refinement loop framed as Bayesian inference with MDL prior |
| 114 | [ARC-AGI-2(Static Grid Resoning)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-agi-2static-grid-resoning), Md Hannan Danish | other agent | frontier LLM sample, verify, re-prompt and judge harness, no score |
| 115 | [CHAINSTATE AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/chainstate-agi), Ciprian Pater | off-topic | off-topic blockchain cognition substrate, no ARC method |
| 116 | [Dr. T’s Conceptual Approach for ARC (Abstraction & Reasoning Corpus)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1784685974132), Zenieverse | program synthesis | offline DSL beam search with Hamming fitness, no score |
| 117 | [Adaptive Neuro-Symbolic Agent for Solving ARC-AGI-3 Tasks](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/adaptive-neuro-symbolic-agent-for-solving-arc-agi), MOHDSHARIK | off-topic | generic neuro-symbolic agent component list, no method |
| 118 | [The Tether Architecture - RSI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/tether-architecture), Isaiah Nwukor | analysis | conceptual recursive metatheory self-improvement architecture, no score |
| 119 | [How Do We Know an ARC Solution Is Right?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/how-do-we-know-an-arc-solution-is-right), Robert Morong | analysis | demo consistency weak: fitting program reproduces held-out demo 32.8% |
| 120 | [Faster Isn't Smarter: Controlled Experiments on an ARC-AGI-3 Agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/a-controlled-study-of-typed-evolutionary-program-s), Vengeful | Flash-Next agent | Duck-harness ablations, faster stacks no gain, best 29.47 |
| 121 | [The Symbolic Ceiling on ARC-AGI-2: An Empirical Upper-Bound Study with an Active](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-symbolic-ceiling-on-arc-agi-2-an-empirical-up), Abdalrahman mohamed | analysis | argues DSL ensembles capped below 5% via Shapley attribution |
| 122 | [Active Neuro-Symbolic Search Engine via Minimum Description Length for Interacti](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/active-neuro-symbolic-search-engine-via-minimum-de), Hayford Kofi Quaye | program synthesis | object parser plus MDL search over 7 actions, no score |
| 123 | [Hierarchical Abstraction & Dynamic Program Synthesis for Generalization in ARC-A](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/hierarchical-program-synthesis-for-ARC-AGI), febriansyah14 | program synthesis | four-tier fallback from D4 transforms to DSL BFS, no score |
| 124 | [Answers per Hour: The Public ARC-AGI-2 Frontier Is a Scheduling Problem](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1785284453341), Sebastian Mateus | small model + TTT | reproduces NVARC Qwen3-4B LoRA TTT, best public 32.64 |
| 125 | [Hypothesis Machines: A Self-Contained Model-Based Agent (ARC-AGI-3)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1785503001670), Hsin-Yu Chang | AGI-3 world model | learns per-game movement models, 17 systems but 3 levels |
| 126 | [Omnidimensional Operators: An Exact, Auditable Utility Layer for ARC Solvers](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/agi-omnidimensional-arc-solvers), Kumaran K | off-topic | arithmetic-progression operators proposed, no solver or score |
| 127 | [Where Fixed-Primitive Search Hits Its Ceiling - And What Breaks It](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/where-fixed-primitive-search-hits-its-ceiling-an), Karen Letir | program synthesis | 26 primitives plus 6 learned finders, 47/1000 training, 0/120 eval |
| 128 | [Reading the Ruler: Noise Metrology for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1785631255064), borro1980 | analysis | score noise study: 84.7% variance from binary level completion |
| 129 | [Axon-ARC (v10.1): Exact Digital Jordan Curve Topology, Disjoint Homology Annuli,](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1785680036317), Haruna Alasan | program synthesis | zero-weight CPU perception compiler feeding MDL synthesis, no score |
| 130 | [A Local Program-Synthesis and Verification Engine for the Abstraction and Reason](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/a-local-program-synthesis-and-verification-engine), Aryuemaan Chowdhury | program synthesis | geometric DSL beam search, local LLM only proposes primitives |
| 131 | [Bounded Test-Time Adaptive Cognitive Architecture for ARC-AGI Task](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1785782923184), SHUJAT | off-topic | vague dual-process architecture with adaptation memory, no results |
| 132 | [Explore Before You Solve: A Structured Epistemic Framework for Interactive Reaso](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/explore-before-you-solve-a-structured-epistemic-f), Dr.Eldirdiri Fadol | AGI-3 world model | separate explore, rule discovery and solve modules, no score |
| 133 | [Levels, Not Speed: A Measurement Study of an LLM Agent on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1785934130713), Kerem Celik | Flash-Next agent | forked Duck-harness agent 31.07, all five interventions rejected |
| 134 | [Beyond Memorization: Engineering Sample-Efficient Generalization for Novel Tasks](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/beyond-memorization-engineering-sample-efficient), HARSHINI M | analysis | general framework recommendations, no implementation or score |
| 135 | [MAKA: A Systems Engineering Approach to Abstract Reasoning for ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/maka-a-systems-engineering-approach-to-abstract-r), Juan Pablo G. Camera | analysis | OS-inspired three-layer hypothesis architecture, conceptual only |
| 136 | [LifePilot: A Goal-Driven Cognitive Architecture for General Abstract Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1786103979941), Anshika Moundekar | analysis | seven-step perceive, hypothesize, verify loop, conceptual |
| 137 | [NEMO: An Auditable, Falsifiable Model of Interactive Exploration](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1786143803352), Macx Vasquez | AGI-3 world model | online action effects with episodic memory, low official score |
| 138 | [CIPS ARC Reference Engine: Counterfactual Program Search for Abstract Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/cips-arc), Shashank dev | program synthesis | object programs rejected by counterfactual interventions, no score |
| 139 | [When Test-Time Training Silently Stops Learning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/when-test-time-training-silently-stops-learning), Imran Ahamed | small model + TTT | tokenizer bug disabled LoRA TTT; fix lifts 5.0% to 27.1% |
| 140 | [Where the Score Goes: A Measured 5.5x Public-Eval to Leaderboard Collapse](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/measuring-the-measurement-a-null-result-on-grid-s), Justin Kimlim | small model + TTT | 4B TTT gets 16.11% public eval but 2.92 leaderboard |
| 141 | [DSL Extension with Gravity Primitives and Composite Matching for ARC SYNTHESIS](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1786262901400), Deepak R L | program synthesis | DSL grows 38 to 46 primitives with bidirectional search |
| 142 | [Diverse Imperfect Programs: A Two-Guess ARC-AGI-2 Baseline](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/diverse-imperfect-programs-a-two-guess-arc-agi-2), dv29 pro | program synthesis | MDL program ranker 7.2% top-2 training, 0 of 167 eval |
| 143 | [The Price of Curiosity: Action-Efficient Exploration in ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-price-of-curiosity-action-efficient-explorati), Debmalya | Flash-Next agent | Duck harness redesign for action efficiency, baseline 1.60 |
| 144 | [SymbExec-ARC: NeuroSymbolic Dynamic Program Synthesis with Object-Graph Primitiv](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/symbexec-arc-neurosymbolic-dynamic-program-synthe), Bethanasamy Rajamani | program synthesis | object graphs, DSL, TTT and MCTS, unverified 100% claim |
| 145 | [Neuro-Symbolic Latent Active Inference (NS-LAI) for ARC Tasks](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1786367698548), Ahmet Kiraz | AGI-3 world model | object graphs with active-inference hypothesis testing, no score |
| 146 | [Neuro-Symbolic Latent Active Inference (NS-LAI)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1786367721755), Ahmet Kiraz | AGI-3 world model | duplicate active-inference object-graph writeup, no score |
| 147 | [AETHER-ARC: Active Hypothesis-Driven World Modeling](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1786383458183), Ayush Chaudhary | AGI-3 world model | evolving world model with information-gain actions, no score |
| 148 | [Diagnosing Invisible Failure Modes in ARC-AGI-3 Submission](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1786417770826), Antoine Matemane Mahirwe | hand-coded | rule-based pathfinder agent plus hidden-rerun debugging method |
| 149 | [Verified Induction for ARC-AGI-3: Exact Multi-Instance Replay](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1786512155376), Yunusa Hussein Adeiza | AGI-3 world model | accepts dynamics rules only if exact replay, score near zero |
| 150 | [From DSL Search to Agents: Top-Down Specialization of a 748B Model for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc2-dsl-to-agents), Nguyen | DeepSeek agent | DeepSeek-V4.1-Flash compressed to 131 GB on 4x L4, 76.25 |
| 151 | [ARC-AGI-3 Verified Induction: Hypothesis-Testing Agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-agi-3-verified-induction-hypothesis-testing-a), Yunusa Hussein Adeiza | other agent | falsifiable JSON rules promoted into skill library, no score |
| 152 | [MOSAIC: A Neuro-Symbolic Active World Model for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/mosaic-a-neuro-symbolic-active-world-model-for-ar), MatheusPSorancoDeCarvalho | other agent | local LLM proposer plus symbolic transition layer, scored 1.19 |
| 153 | [Verified Operator Intelligence for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/verified-operator-intelligence-for-arc-agi), Mina Gayid | program synthesis | typed operator search certified on pairs plus Qwen controller |
| 154 | [Verifying Plan Replay vs. Test-Time Training on ARC-AGI-3 & ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1786853982956), Ezra Kho | hand-coded | offline plan replay 63/78 local levels but 0.03 to 0.14 |
| 155 | [StochasticGoose-MoE: Mixture-of-Experts for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/stochasticgoose-moe-mixture-of-experts-for-arc-ag), valentino ray isabell | AGI-3 world model | StochasticGoose with four expert towers, baseline 0.11 |
| 156 | [Dual-System Neuro-Symbolic Program Synthesis with Test-Time Verificat](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/dual-system-neuro-symbolic-solver), Abdurrahman Assegaf | other agent | DSL search with LLM Python fallback and Reflexion, no score |
| 157 | [Hybrid Stochastic Search and LLM Reasoning for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/hybrid-stochastic-search-and-llm-reasoning-for-arc), Yogesh Jadhav | Flash-Next agent | vague Stochastic Goose plus 27B Qwen hybrid, no score |
| 158 | [The Fitting-Generalization Gap in ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-fittinggeneralization-gap-in-arc-agi-2), daguniang | program synthesis | neighborhood rules fit 25.3% but generalize 3.0% |
| 159 | [Less is More: Recursive Reasoning with Tiny Networks](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/less-is-more-recursive-reasoning-with-tiny-networ), Ganesh Shimple | off-topic | reuses TRM title for generic concept learner, no results |
| 160 | [Neuro-Symbolic Abstraction: Bridging Neural Perception and Symbolic Logic for AR](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neuro-symbolic-abstraction-bridging-neural-percep), Ganesh Shimple | program synthesis | thin generic neuro-symbolic rule synthesis description, no score |
| 161 | [From Perception to Program Induction: A Structured Framework for Abstract Reason](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/from-perception-to-program-induction-a-structured), VuQuocKhanh | program synthesis | thin object perception plus program induction proposal, no score |
| 162 | [The Tesseract Lens: High-Dimensional Logic for Spatial AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1787036980549), Saúl Delgado | off-topic | off-topic higher-dimension "Tesseract Lens" pseudo-science |
| 163 | [Cellular Automata Grid Predictor for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/cellular-automata-grid-predictor-for-arc-agi), Ganesh Shimple | hand-coded | thin cellular automata neighborhood rule predictor, no score |
| 164 | [Adapting AI dynamically at test time for ARC-AGI.](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1787062231898), Sourab Ghosh | small model + TTT | rank-stabilized TTT with grafts, 30.14% ARC-AGI-2, 1.69 AGI-3 |
| 165 | [Data Profiling for AI Cost Optimization](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/data-profiling-for-ai-cost-optimization), Ajay Encarnacion | off-topic | off-topic Tableau dashboard of grid sizes, no solver |
| 166 | [Actions Are the Price](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1787229405587), The light that shines | other agent | quadratic action pricing in prompt cuts actions 42%, 1.63 |
| 167 | [When Scalar Prediction Collapses: A Measured Failure Mode in ARC-AGI-3 Harnesses](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1787239580214), Thierry Tuz | Flash-Next agent | thirteen duck-harness scaffolding changes, no reliable gain, 1.85 |
| 168 | [Learning to Reason by Discovering Abstractions in ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/learning-to-reason-by-discovering-abstractions-in), Hoang Vo Ho Khanh | program synthesis | thin representation discovery proposal via decomposition, no score |
| 169 | [Hierarchical Spatial Reasoning for ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1787290125904), Prabhas Banavath | program synthesis | topology primitives and sub-goal planning, baseline 0.50% |
| 170 | [Adaptive Neural Search Agent for ARC Grid Transformation](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/adaptive-neural-search-agent-for-arc-grid-transfor), Shoaib Ahmad | program synthesis | thin heuristic-pruned transform sequence search, no score |
| 171 | [AI-TRIZ: First-Principles Su-Field Geometric Solver for ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/ai-triz-first-principles-su-field-geometric-solve), ClemsonTigerTW | program synthesis | TRIZ Substance-Field framing for bounded operator search, no score |
| 172 | [Observation Before Action](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/observation-before-action), PARK HYUNSIK | other agent | local LLM agent inspects animation frames in sandbox, 0.84 |
| 173 | [Audit-First Engineering of an ARC-AGI-3 Agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-paper-writeup), vaultguard | Flash-Next agent | hardened duck harness with 12-class failure taxonomy, best 3.99 |
| 174 | [Search Breadth Consumes Depth](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1787642709887), Ghazaros Barseghyan | small model + TTT | NVARC-style TTT 29.72, coder induction pass drops to 27.64 |
| 175 | [Commercial Market Opportunity & Business Site Finder](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/commercial-market-opportunity-and-business-site), Hole Neckles | off-topic | off-topic geospatial site finder app, no ARC method |
| 176 | [Audit Before You Credit: What One ARC-AGI-2 Score Can and Cannot Tell You](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1787683471378), Mike Anderson | small model + TTT | Qwen3-4B LoRA TTT with invariant reranker 31.81, variance audit |
| 177 | [SAVR-ARC v2: Binding-Preserving Symbolic and Recursive Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1787732621484), SunSeeker染汐 | program synthesis | neural model added nothing, typed DSL search kept alone |
| 178 | [TAAF-Omni: Neuro-Symbolic Dual-Process Reasoning for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/taaf-omni-neuro-symbolic-arc3), kaptaan45 | Flash-Next agent | Qwen 27B hypotheses with symbolic graph sandbox, no score |
| 179 | [The Boundary of Large-Model Generalization: Three Gaps Measured on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1787785975188), Lawrence | Flash-Next agent | one-variable Qwen 27B harness tests, noise band 0.08 |
| 180 | [Learning to Solve What a Benchmark Can't Memorize](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/learning-to-solve-what-a-benchmark-cant-memorize), SudoShellz | AGI-3 world model | step-verifying agent with reward budget, plan replay near zero |
| 181 | [Hermes ARC Solver , Test-Time Program Synthesis for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/hermes-arc-solver-test-time-program-synthesis-fo), St Mugiwara | program synthesis | 35-primitive DSL beam search with LLM prior, pilot 8% |
| 182 | [One Play, No Retries](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/one-play-no-retries), Boopathi Raja | analysis | explore-then-replay scores 0.00 under one scored play |
| 183 | [One Draw Is Not a Result: A Variance Budget for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1787990960546), Abu Kayyisah Basyid | Flash-Next agent | 14 draws average 26.66, sd 2.70, one draw cannot rank |
| 184 | [Iterative Neuro-Symbolic Reasoning for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1788042900465), Mahmoud Al-Alwani | program synthesis | object perception plus library hypotheses verified on pairs, no score |
| 185 | [Reach, Not Selection: Measuring What Is Missing on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1788076167154), Wale Bashir | program synthesis | no program up to 4 ops fits any eval task, 0.00 |
| 186 | [Project submited](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1788098154169), Anna Currie | off-topic | empty writeup, no description or method |
| 187 | [Test-Time Training Under Platform Decay: NVARC Rebuilt on Kaggle's 2026 Stack](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/test-time-training-under-platform-decay-nvarc-reb), woldy | small model + TTT | NVARC Qwen3-4B TTT rebuilt, 29.44 versus 33.89 platform decay |
| 188 | [An Exhaustive Characterization of Simple-Solution Failure Modes on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1788196805056), alex bill tai | program synthesis | French solo study of six families, 24-primitive DSL enumeration |
| 189 | [Structure First](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1788232368948), Patricia Purtill | AGI-3 world model | 64x64 clicks compressed to 24 candidates, 1/31 levels |
| 190 | [Dual-Tier Neurosymbolic Program Synthesis & Sandboxed Verification for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/dual-tier-neurosymbolic-program-synthesis-and-sand), Vaishnavi | program synthesis | object DSL plus sandboxed test-time code synthesis, no score |
| 191 | [Compositional Neuro-Symbolic Program Synthesis with Spatial & Physical DSL](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/compositional-neuro-symbolic-program-synthesis-wit), dhanushofc | program synthesis | 30+ primitive spatial and physical DSL synthesis, no score |
| 192 | [New Writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1788265755839), ola sadek | AGI-3 world model | TRM-style action-effect predictor in LLM agent hurts private set |
| 193 | [Where ARC-AGI-2 Performance Actually Comes From](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1788314957314), Bin Yong Bong | small model + TTT | per-task LoRA 64 steps lifts correct outputs 1 to 12 |
| 194 | [ARC-2026 Towards Human Learning Paradigm with TBTRL](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-2026-towards-human-learning-paradigm-with-tbtr), JunnnTan | RL agent | transfer RL with factorised critics, no ARC score |
| 195 | [Less Iteration, More Thought](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1788514744725), zhanggan666 | from scratch | 5.2M single-layer recursive model, no reported numbers |
| 196 | [White-box interactive planning for ARC-AGI-3 (ls20 case study)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1788598201051), Luis Garza Gonzalez | off-topic | empty body, title claims white-box planning on ls20 |
| 197 | [Dynamic Concept Synthesis via Guided Test-Time Program Search](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/dynamic-concept-synthesis-via-guided-test-time-pro), Saurav Chaudhari | program synthesis | 12M ViT guides DSL search, claims 94% pruning |
| 198 | [MAML-Based Meta-Learning Framework for Few-Shot ARC Grid Synthesis](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1788731536087), Sega Mega | from scratch | MAML convolutional model adapts per task, no score |
| 199 | [Rule based reasoning over memory cells](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/rule-based-reasoning-over-memory-cells), Joep van Opdorp | from scratch | thin differentiable memory controller seq2seq, no ARC result |
| 200 | [Hypothesis-Discriminating World Models for Interactive Abstraction](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/hypothesis-discriminating-world-models-for-interac), Rathod Bhargav | AGI-3 world model | first actions as experiments over causal schema bank, then plan |
| 201 | [Structure Is Not Enough: Why Functors Preserve Form but Not Transferable Abstrac](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/structure-is-not-enough-why-functors-preserve-for), mahuagui | analysis | category theory argument on transferable representation, three AGI-3 measurements |
| 202 | [Neuro-Symbolic Program Synthesis with Refinement Loops for ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neuro-symbolic-program-synthesis-with-refinement-l), Abduraxmon Abduxalilov | program synthesis | LLM Python programs refined by tracebacks and pixel diffs |
| 203 | [Puzzle-Specific Qwen Adaptation and Candidate Ranking for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1788884601120), AILEFEIRE MUHATI | small model + TTT | Qwen3-4B per-puzzle LoRA with likelihood ranking, best 31.81 |
| 204 | [Belief-Space Program Search: Bayesian IS-MCTS for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/belief-space-program-search-bayesian-is-mcts-for), Bina Salama | program synthesis | built DSL plus LLM rescue only, 2.2% training, 0.00 |
| 205 | [New Writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1789096274999), Ayodeji Aderibigbe | off-topic | off-topic novel-writing LLM code, not ARC |
| 206 | [Digital Twin Model Orientation and Cognitive Profles for Adaptive Inference in D](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/digital-twin-model-orientation-and-cognitive-profl), Trịnh Quang Minh | off-topic | vague digital-twin KPI framework, latency only, no accuracy |
| 207 | [Fork Variance Is a Free Sample: Auditing a Hybrid ARC-AGI-2 Submission](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1789171832107), DefiAudit | small model + TTT | 44 hidden-set draws span 26.39 to 31.39, 5-point spread |
| 208 | [The Learner Is Solved; The Language Is Not](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1789220609481), Messay Tigistu | program synthesis | program classifier 52.7% top-1 but 0/120 eval solved |
| 209 | [Measuring What Moves an LLM Agent on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/measure-before-you-scale-a-pre-registered-distill), Cihan Atak | Flash-Next agent | Flash-Next M2 harness plus autoprobe 29.73, reruns differ 6.4 |
| 210 | [From Memorization to Adaptation: Symmetric Consistency-Guided Test-Time Training](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1789265878101), AxiomAI | small model + TTT | TTT gated by symmetric consistency filter, no score |
| 211 | [A Compositional DSL Baseline for ARC-AGI-2: What a Simple Transform Library Can](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/a-compositional-dsl-baseline-for-arc-agi-2-what-a), Abiram Bharathi S.A | program synthesis | small compositional DSL baseline, 2.3% training, 0% eval |
| 212 | [Probe Before You Prompt: Scripted Mechanic Discovery for Interactive ARC-AGI-3 A](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/probe-before-you-prompt-scripted-mechanic-discove), NITISH5236GOEL | AGI-3 world model | transition-graph explorer lifts 0.2477 to 0.4042, LLM handoff fails |
| 213 | [Compositional Program Synthesis & World-State Planning for ARC-AGI-2 & 3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1789429290262), OMN1V3R53 | program synthesis | 28-primitive depth-3 beam search plus AGI-3 world-state planning |
| 214 | [Interactive World Models for Fluid Intelligence in ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/interactive-world-models-for-fluid-intelligence-in), Manuel Gago Fernandez | AGI-3 world model | proposed modular world-model agent with intrinsic motivation, no results |
| 215 | [Anchor-Composition Reasoning for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/anchor-composition-reasoning-for-arc-agi-2), Blake Gaucher | program synthesis | relational program search with anchor prior, no accuracy yet |
| 216 | [Learning Through Cognitive Dissonance: ERVA and Failure-Driven](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/learning-through-cognitive-dissonance-erva-and-fa), AILEFEIRE MUHATI | program synthesis | four-level escalating rule verification pipeline, no score |
| 217 | [Text Processing and LLM Tensor Modulation via Simulated Quantum Circuits](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/text-processing-and-llm-tensor-modulation-via-simu), Jacobo Tlacaelel Mina Rodriguez (jako) | off-topic | off-topic quantum-inspired text, no ARC method |
| 218 | [Measuring the Removal: An Exhaustive Census of the Handles ARC-AGI-2 Takes Away](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/measuring-the-removal-an-exhaustive-census-of-the), backyard-tools | program synthesis | exhaustive composition search 0.00, found rules 83 to 87% correct |
| 219 | [Two games carry the noise: a pre-registered test protocol for ARC-AGI-3 agents](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1789802318095), Rengarajan G | Flash-Next agent | identical code scores 7.02 to 9.19, two games carry variance |
| 220 | [What Counts as an Improvement on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-counts-as-an-improvement-on-arc-agi-3), Tailee Kim 7 | other agent | byte-identical resubmissions 3.92 versus 2.64, 32.7% swing |
| 221 | [The Demonstrations Are a Verifier: Train-Pair Invariants for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-demonstrations-are-a-verifier-train-pair-inva), ChrisVas123 | small model + TTT | train-pair invariants verifier holds 98.2%, submission 29.72 |
| 222 | [One Game Is the Gain: Measuring Agent Changes Under Level-Weighted Scoring](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1789925824738), Galaxy A55 | Flash-Next agent | Flash-Next harness variants 30.43, gains from one deep game |
| 223 | [Selective Prediction and Capability Measurement in ARC-Style Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/selective-prediction-and-capability-measurement-in), Piyush kumar | analysis | abstention cuts confident-wrong answers, no capability gain |
| 224 | [Per-Puzzle Test-Time Learning for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1790024820210), Joseph Kosednar | small model + TTT | Qwen3-4B per-puzzle LoRA with voting, symbolic prototype 7.5% |
| 225 | [Throughput Is Measurable, and May No Longer Be the Bottleneck](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/throughput-is-measurable-and-nearly-exhausted), yesterdays rebel | other agent | vLLM serving fixes cut oversubscription 8.7x to 1.6x, 3.26 |
| 226 | [Learning to Learn in ARC-AGI-3: A Probe-and-Hold Agent Discovering Unseen Rules](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1790069155068), роман путник | hand-coded | stateless probe-and-hold click agent, 1.778 on two games |
| 227 | [Dual-Process Heuristic Gating for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/dual-process-heuristic-gating-for-arc-agi), Sergio D | program synthesis | System 1 model gates DSL search, claims 75% pruning |
| 228 | [A Design for ARC-AGI-3 Solving](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/a-design-for-arc-agi-3-solving), EntropyFighter001 | analysis | five-artifact design specification for AGI-3 solver, no score |
| 229 | [Mirages and Measurements: A Dual-Process Audit of ARC-AGI-2 (Negative Results)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/mirages-and-measurements-a-dual-process-audit-of), Dajai Stewart | small model + TTT | TTT lineage 31.53, symbolic solver 24.17% local but 0.00 hidden |
| 230 | [Bounded Test-Time Adaptive Cognitive Architecture for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/bounded-test-time-adaptive-cognitive-architecture), SHUJAT | program synthesis | symbolic engine with exact validation and bounded memory, no score |
| 231 | [start working](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/start-working), jane96ss | off-topic | one-line note wanting to join, no method |
| 232 | [Topological Graph Mapping and Informed Search for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/bayesian-active-exploration-for-abstract-reasoning), Muhammad Umar Bilal | AGI-3 world model | state-hashing BFS explorer with dead-end elimination, no score |
| 233 | [Frame-Graph Exploration: A Training-Free Baseline for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/frame-graph-exploration-a-training-free-baseline), Haoyuan Luo | AGI-3 world model | training-free masked frame-graph BFS explorer, 0.26 public |
| 234 | [Beyond Pre-Training: Test-Time Neurosymbolic Refinement Loops (TT-NSRL)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1790278415172), Ruhul Amin | program synthesis | proposed D4, TTT, DSL and MDL verification loop, no score |
| 235 | [The Triadic Data Architecture: Resolving Grid Reasoning via an Intermediate Obje](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-triadic-data-architecture-resolving-grid-reas), Gabriel | program synthesis | thin object-graph intermediate representation proposal, no results |
| 236 | [Autonomous SWE Agent: Gemma-4 31B Sub-Agent Mining & LoRA](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1790435854402), Gangasagar Aenugula | off-topic | off-topic Gemma software agent pipeline, not ARC |
| 237 | [SOVEREIGN SUPERINTELLIGENCE AND OMNI INTELLIGENCE AT THE EDGE](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/sovereign-superintelligence-and-omni-intelligence), Oumuamua Technology | off-topic | off-topic grandiose superintelligence architecture, no ARC method |
| 238 | [Dead Time, Difficulty, Decay: Survival Analysis of LLM Test-Time Compute on ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1790494629832), ANKIT GAUTAM1947 | analysis | survival analysis of 10,832 AGI-3 level attempts, AGI-2 34.86 |
| 239 | [arc solver.py](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-solver-py), Dj Wardlaw | other agent | thin local Ollama transform writer with self-debugging, no score |
| 240 | [ZEUS Polyhedral Tensor Flow: Low-Memory Geometric Invariant Engine for J-Couplin](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/zeus-polyhedral-tensor-flow-low-memory-geometric), Bbox system | off-topic | off-topic molecular J-coupling preprocessing, not ARC |
| 241 | [ARC-X Recursive](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1790650312070), jr7ammad | AGI-3 world model | thin observe, simulate, verify, repair diagram, no results |
| 242 | [​ARC-AGI Hybrid Framework Architecture](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1790674699897), omar yahiya | program synthesis | template mixing small DSL, geometry checks and VLM prompts |
| 243 | [ARC-MIND: Active World Modeling for Interactive Abstract Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-mind-active-world-modeling-for-interactive-ab), Jitendra Kumar Singh | AGI-3 world model | thin one-paragraph symbolic world modeling description, no results |
| 244 | [Active Affordance Induction: Efficient Spatial Reasoning in ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/active-affordance-induction-efficient-spatial-rea), Muhammad Shahzad | Flash-Next agent | gated Qwen plan bridge no benefit, M2 notebook 25.47 |
| 245 | [Nothing to Verify: Why a Verified DSL Search Scores Zero on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/nothing-to-verify-why-a-verified-dsl-search-score), Aghasalim Mustafazada | program synthesis | verified object DSL 39/1000 training, 0/120 eval, 0.00 |
| 246 | [Dynamic ✓ Grounded ✓ Contextual ✓ Thinking ✗](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/draft-regent), BJBA99 | Flash-Next agent | evidence layer on M2 agent changed only 0.04 levels per game |
| 247 | [ARC Paper Track: Metamorphic Core Reasoning via Dynamic Graph Restructuring Agen](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1790862987570), Angel Sonawane | analysis | theoretical graph-transformation rule framework, no results |
| 248 | [One Rung at a Time: Attributing an ARC-AGI-3 Submission When the Offline Ruler Cannot...](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/one-rung-at-a-time-attributing-an-arc-agi-3-submi), liuzewen123 | analysis | four scores show source identity does not prove causal gains |
| 249 | [Variance Before Method](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/variance-before-method), Nikolce | small model + TTT | 4B TTT: correct grid never in pool for 108 of 172 |
| 250 | [Where the Open ARC-AGI-2 Pipeline Loses Its Points](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/where-the-open-arc-agi-2-pipeline-loses-its-points), Ankiy | small model + TTT | NVARC generates right answer on 42 but submits 32.8 |
| 251 | [I Wired a Whole Fly Brain into ARC-AGI-3. It Lost All Season, Then Won One Back.](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/flygi-connectome-attribution-audit), Megus Alexandrus | hand-coded | fly-connectome perception plus 13 hand strategies, 73 levels, 0.15 Kaggle |
| 252 | [Executable World Models for ARC-AGI-3 in the Era of Coding Agents](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/executable-world-models-for-arc-agi-3-in-the-era-o), Sergey Rodionov | other agent | Codex agent keeps verified Python world model, RHAE 58.12% |
| 253 | [Do Coding Agents Need Executable World Models, Simplification, and Verification?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/do-coding-agents-need-executable-world-models-sim), Sergey Rodionov | other agent | world model, simplification, replay ablation, verification ranks first |
| 254 | [What Moved the Score on ARC-AGI-3: A Measured Account](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1791007852143), Sergei Makarov | Flash-Next agent | 17 hidden battles 21.58 to 30.97, about 6-point resolution |
| 255 | [Exact-Fit Admission and Explicit Abstention in ARC Program Search](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1791024841102), Coach Vitor Calvi | program synthesis | abstaining exact-fit search solves 1 of 172 (0.58%) |
| 256 | [ARC 2026 G](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-2026-g), Gaurao Tonge | off-topic | unfilled submission template, no method |
| 257 | [Fixing the Harness, Not the Model](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/fixing-the-harness-not-the-model), Oana Unciuleanu | Flash-Next agent | Duck harness fixes 6.27 to 8.85; identical M2 rerun 0.00 |
| 258 | [The Misery Ive been Through](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-misery-ive-been-through), Ronav Kandula | off-topic | off-topic repeated hackathon text, no ARC method |
| 259 | [The USD 0.00 Frontier: Heterogeneous Deliberation for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1791116611905), Dec2336 | other agent | free-tier multi-model deliberation with difficulty router, no score |
| 260 | [ARC-AGI-3 Interactive Agent Experiment](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1791194259453), Jie Hush | off-topic | random-action scaffold, rule agent left for future |
| 261 | [Adapt, generate, select: a transductive solver for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1791195748659), Sarmad Sohail | small model + TTT | per-task LoRA with product-of-experts selection, DSL only 3.00% |
| 262 | [Outcome-Calibrated Program Search: Mitigating Negative Transfer in ARC Solvers](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/outcome-calibrated-program-search-for-arc), Sumitdevai | program synthesis | Beta-Bernoulli bounds prune DSL primitives against negative transfer |
| 263 | [Pragmatic Attention, Dynamic Intent, and Emergent Strategy: A Human-Centric Cogn](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/pragmatic-attention-dynamic-intent-and-emergent), Emerson L | analysis | conceptual selective-attention cognition architecture, no results |
| 264 | [Procedural Memory for Program Synthesis: Case-Based Reasoning on ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/procedural-memory-for-program-synthesis-case-base), Dennis Rotherham | program synthesis | case-based procedural memory replays validated transformations, no score |
| 265 | [Dual-Process Neuro-Symbolic Planning for ARC-AGI-3: Integrating LLM Latent Fiber](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1791301459593), ธนากร หาญวงค์ | other agent | multimodal LLM plus DSL solvers and test-time optimization |
| 266 | [Context Economics for ARC Test-Time Search](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1791307855335), Roni9999 | analysis | pinned-prefix context policy, 76% cache reuse, zero solves |
| 267 | [Coverage Before Complexity: Audited Candidate Pools for Offline ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/coverage-before-complexity-an-offline-arc-measure), sufi | analysis | audits small ViT candidate pools for coverage versus selection |
| 268 | [Factor Out the Clock](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/factor-out-the-clock), Anh-Vu Mai-Nguyen | other agent | exogeneity statistic separates moving objects from readouts, no gain |
| 269 | [CPRS: Cognitive Primitives and Recursive Program Synthesis for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/cprs-cognitive-primitives-and-recursive-program-s), Raja Rajak | program synthesis | proposed cognitive primitives with recursive program synthesis, no score |
| 270 | [Simplicity Wins: A Graph-Based Agent with Verified Replay](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1791446759545), Manuel lasarte León | AGI-3 world model | 80-line MD5 state-hash graph agent solves 6 of 25 games |
| 271 | [When simpler exploration is enough in ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/when-simpler-exploration-is-enough-in-arc-agi-3), Bart-Core | AGI-3 world model | component-keyed transition explorer, no benefit over pixel keys |
| 272 | [ARC Prize 2026](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-prize-2026), Sunkesula Abdul | program synthesis | short object hypothesis search proposal, no results |
| 273 | [Modularity Is the Capability](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/modularity-is-the-capability), novatron513 | off-topic | off-topic FLAN-T5 nonce grammar parsing, not ARC |
| 274 | [Neurosymbolic Program Synthesis with Abstract Schemas for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neurosymbolic-program-synthesis-with-abstract-sche), Prakash2006 | program synthesis | geometric baseline plus schema-hinted 3B coder, 11 of 100 |
| 275 | [Arc agi dataset](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1791512964075), Rushikesh Pundkar | off-topic | placeholder, body only says dataset created |
| 276 | [ARC Prize 2026: Test-Time Transformation Search & Spatial Priors](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-prize-2026-solution), Ajeet Kumar | program synthesis | exact rotation and reflection search verified on demos, no score |
| 277 | [The Embodied Agent: Vision, Episodic Memory & VLM for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-embodied-agent-vision-episodic-memory-and-vlm), Adam -(DevOps)- | other agent | episodic action memory agent querying VLM selectively, no score |
| 278 | [Executable baselines are not evidence of general reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/executable-baselines-are-not-evidence-of-general-r), Yansong LI | analysis | 127-primitive DSL solves 0 of 120, novelty explorer no progress |
| 279 | [Grammar-constrained search over a test-time-adapted 4B model: 29.72 on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1791588637841), argszeroreg | small model + TTT | 4B per-task LoRA with grammar-constrained decoding, scores 29.72 |
| 280 | [Controlled Diagnostics for ARC Agents](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-agi-2-deterministic-baseline), Morten Middelfart | Flash-Next agent | guarded Franzen M2 adaptation 32.49, reasoning-budget gain unconfirmed |
| 281 | [Why Small LoRA Models Never Stop: Diagnosing ARC-AGI-2 Output Failures](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1791693045930), Umar Tabbsum | small model + TTT | DSL search plus LoRA Qwen3 1.7B, stop-token bug, 0.83 |
| 282 | [Refuting Our Own Wins](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1791715732431), James Mills | analysis | preregistered protocol refuted own gains, agents never above 0.15 |
| 283 | [Theory first: a verified conjecture-and-revision loop for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/theory-first-a-verified-conjecture-and-revision-l), Till Wegmueller | program synthesis | 2.3 MB symbolic conjecture-revision theory engine, zero eval solves |
| 284 | [HyperSearch: Memory-Guided Heuristic Action Selection for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1791805691642), Rudra Pathak | hand-coded | change-to-attempt ratio action scoring over frame hashes, no score |
| 285 | [The Geometry of Reason: Neuro-Symbolic Abstraction for ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1791818465744), EmerSantson | program synthesis | OpenCV object perception plus DSL hypothesis search, no results |
| 286 | [Lucky Hypotheses: ARC-AGI-3 Agents as Las Vegas Learners](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/lucky-hypotheses-arc-agi-3-agents-as-las-vegas-le), Carlos Ponce | Flash-Next agent | M2 agent as Las Vegas algorithm, 23.96 versus 24.31, noise |
| 287 | [Sovereign Colossus: 7-GB Spatial Model & Tufa DFS for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/sovereign-colossus-7-gb-spatial-model-and-tufa-dfs), OjolRadar AI Labs 🇮🇩🇮🇩🇮🇩🇲🇨🇲🇨🇲🇨🇲🇨🇲🇨 | off-topic | off-topic list of self-titled papers, no method or results |
| 288 | [CompassGoose: Motion-Delta Perception & State Graphs on ARC-AGI-3 (0.26)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/compassgoose-motion-delta-arc-agi-3), ARUL PRAVIN R | AGI-3 world model | motion-delta perception, state graphs and 5 solvers, best 0.26 |
| 289 | [Abstração Dinamica no ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792035047808), Erick D.Barboza | off-topic | Portuguese topological primitive text, no concrete method |
| 290 | [Let the Solver Choose Its Data](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/harthikrm-arc-agi-2-writeup), Harthik Mallichetty | small model + TTT | solver-in-loop curation of 6,000 tasks lifts NVARC 28.5 to 31.2 |
| 291 | [Graph-First Agency: Environment-Carried Search for Small-Model Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792089513558), Masum Huq | other agent | state-transition graph searches, small Gemma model only as fallback |
| 292 | [AxonPerceptionMap v6.0: Topological Scene-Graph and Dynamic Transformation Extra](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792095655407), Ali Al-Raimi | hand-coded | topological scene-graph extractor for grids, no solver results |
| 293 | [THE PROJECT MUST CARRY ITSELF](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792119702824), Jamaal Belt | analysis | governed context for AI-assisted building, homebuilt line 1.67 to 10.00 |
| 294 | [ARCTesseract: A Hybrid Spectral-Spatial Baseline Agent for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792138060885), FlyingRooster | AGI-3 world model | 3D conv encoder, FFT entropy features and graph explorer, no score |
| 295 | [How Many Exposures Does a World Model Need?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792140364001) (HM), seele | AGI-3 world model | 35M online ViT world model predicts 69% of changed cells |
| 296 | [When to Commit: Completion-Efficiency Trade-offs in a Real ARC-AGI-3 Agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792151141588), adilb-labs | other agent | commitment prompting on 30.96 agent raises completion, more actions |
| 297 | [PROJETO GÊNESE](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/projeto-gnese), THE ATOMIC | off-topic | Portuguese one-line module description, no method |
| 298 | [S-MAM: Test-Time Cognitive Grounding & Zobrist Counterfactual Search for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/sovereign-molmo-aime-smam-engine), ธนากร หาญวงค์ | other agent | Molmo grounding with Zobrist-hash counterfactual search, no score |
| 299 | [Uncertainty-Aware Symbolic Program Search for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/uncertainty-aware-symbolic-program-search-for-arc), Vijay Jangid | program synthesis | spatial transforms and colour maps verified on pairs, no score |
| 300 | [What one submission a day taught us about measuring our own ARC-AGI-3 agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-one-submission-a-day-taught-us-about-measurin), zgyyyl | Flash-Next agent | four identical M2 submissions spread 5.22 points |
| 301 | [ARC-AGI-Project](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792253411137), Mmakwena Moichela | RL agent | one-hot frame network with 4101 actions and replay buffer |
| 302 | [Sovereign Program Synthesis: Minimum Description Length Induction via CosmoLang](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/sovereign-program-synthesis), Janio Gomes Ribeiro | program synthesis | MDL induction in custom DSL with neuro-symbolic verification, no score |
| 303 | [ARIA: Adaptive Recursive Intelligence for Abstraction](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792311167268), Pratik Kumar Yadav | program synthesis | rules, MDL beam DSL and TTT cascade, about 0.15 USD per task |
| 304 | [Why Test-Time Training Plateaus on ARC-AGI-2: Support Failure, Not Selection](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/why-test-time-training-plateaus-on-arc-agi-2-supp), Văn Đức Tân | small model + TTT | 4B LoRA TTT 30.97, plateau from correct grid missing |
| 305 | [Active Causal JEPA: Do-Calculus World Models in ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/active-causal-jepa-do-calculus-world-models-in-ar), Nguyễn Như Ý | AGI-3 world model | proposed JEPA world model with causal discovery, no score |
| 306 | [What the ARC-AGI-2 numbers actually measure](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-the-arc-agi-2-numbers-actually-measure), Abdulrahman Faqe | analysis | DSL scores 0.00 plus audit of 70 frontier model predictions |
| 307 | [Breadth, Not Greed: What Makes Frame-Graph Exploration Work in ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792330378373), Soham Milind Petkar | AGI-3 world model | round-robin ordering beats learned change-bias, 2.8 more level points |
| 308 | [ARC-AGI Solution Writeup: Local Qwen-1.5B with Smart Geometric Fallback](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-agi-solution-writeup-local-qwen-1-5b-with-sma), Bayu Anggara | other agent | offline Qwen2.5-1.5B on T4 with flip fallback, no score |
| 309 | [Active Epistemic Reinforcement Learning for Interactive Abstract Reasoning in AR](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792373023364), Iddris Abdul nasir | RL agent | thin Gymnasium PPO baseline, no results |
| 310 | [Verify, Don't Trust](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/verify-dont-trust), Mohit Shirke | small model + TTT | TTT model plus leave-one-out gated symbolic solver, scores 30.56 |
| 311 | [Composite Program Synthesis via Rule-Chain Search for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/composite-program-synthesis-via-rule-chain-search), Hopefrey Mosingi | program synthesis | verified primitive rule-chain search, no score |
| 312 | [Vivy v6.7: Endogenous Autopoietic Harness Distillation, D4 Counterfactual Sandbox, and...](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/vivy-v6-7-autopoietic-arc-agi-3-mastery), Vi Nguyễn Văn | other agent | 3B vision harness claims 100 public scorecard, 0.22 leaderboard |
| 313 | [Why our agent did not get faster, and what it cost us](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792459574229), Yongjiehi Shi | Flash-Next agent | client admission control moved public mean 2.3x, best 33.78 |
| 314 | [Probe, infer, plan: sample-efficient mechanics inference for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/probe-infer-plan-sample-efficient-mechanics-inf), Galiveeti Poornima | AGI-3 world model | LLM-free probe, infer, plan agent, 0.32 public leaderboard |
| 315 | [Stuck, Not Slow: Why an Open-Weights Agent Loses Points on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792513089036), Youssef Yacoup | Flash-Next agent | M2 agent 26.87 loses points from unfinished levels, not inefficiency |
| 316 | [Best of k: what an ARC-AGI-3 leaderboard number is worth](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792536068575), rekhasri | analysis | best-of-k noise model, run SD 2.4 AGI-3, 1.5 AGI-2 |
| 317 | [ArcGate v2: demonstration consistency is a filter, not a guarantee](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arcgate-v2-demonstration-consistency-is-a-filter), IchBinRyan 瑞安 | program synthesis | DSL versus Gemma proposer under exact validation, 0.00 |
| 318 | [Luck, Tokens and Memory: What Moves a Single-GPU LLM Agent on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/luck-tokens-and-memory-what-moves-a-single-gpu-l), lalalia | Flash-Next agent | M2 Duck harness plus solved-level memory, public 31.46 |
| 319 | [Neuro-Symbolic Grid Abstraction for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neuro-symbolic-grid-abstraction-for-arc-agi-2), Ramón Cortez | program synthesis | thin object extraction and colour-invariant matching outline, no results |
| 320 | [Fit Is Rare, Not Ambiguous](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/fit-is-rare-not-ambiguous), Kanemochi | program synthesis | 51-primitive search and 7B coder both fit nothing, 0.00 |
| 321 | [Neural Test-Time Adaptation with Conservative Symbolic Search for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neural-test-time-adaptation-with-conservative-symb), Pjchauhan | small model + TTT | Qwen3-4B per-task tuning with 8 dihedral views, 31.39 |
| 322 | [Offline ARC-AGI 2026: What Moves the Score, Why the Leaderboard Reads Backwards](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792656352454), Pawan Rama Mali | analysis | five of six changes did nothing at 30.97, throughput fix helped |
| 323 | [ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-agi-22), Annpurna verma | hand-coded | trivial copy-first-output and identity baseline, no ML |
| 324 | [ARC-AGI-2: Task-Time Adaptation and Candidate Selection](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792667969003), Mohammed Al Nasser | small model + TTT | audit of unmodified NVARC Improved copy scoring 5.42 |
| 325 | [Improving Environment-Agnostic Agents: The Role of Scaffolding](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/improving-environment-agnostic-agents-the-role-of), Sergey Rodionov | other agent | Codex agent prompted to report difficulty, scripted reset controller |
| 326 | [What does it cost to learn an unknown game?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-does-it-cost-to-learn-an-unknown-game), Cristian Alexandru | AGI-3 world model | response-learned click ordering lifts explorer 189 to 260 levels |
| 327 | [Three Abstraction Gaps of a Graph Explorer on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792708163704), Elias T.-H. Shieh | AGI-3 world model | graph explorer audit finds three representation gaps, no gain |
| 328 | [The Dummy That Scored: Contract Drift in the ARC-AGI-3 Rerun, a Semantic Gateway...](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792759358195), Shah Shazid Askary | analysis | fork scored 31.84 with zero actions via contract drift |
| 329 | [When the Gateway Kills the Agent: Root-Causing and Engineering Around Silent-Age](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/when-the-gateway-kills-the-agent-root-causing-and), Masum Huq | analysis | 200-action cap killed gateway at 12 minutes, silent failure |
| 330 | [NEUROSIN: Neuro-Symbolic Program Synthesis with Topological Invariants and Test-](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neurosin-neuro-symbolic-program-synthesis-with-to), Arnab Nandy | program synthesis | topological invariants with TTT program synthesis, no score |
| 331 | [Orthogonal Portfolio Reasoning on ARC-AGI-2: TRM, NVARC+ & Symbolic DSL](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/orthogonal-portfolio-reasoning-trm-nvarc-arc-agi-2), Robina Mirbahar | small model + TTT | portfolio of TRM, Qwen3-4B TTT and symbolic synthesis, no score |
| 332 | [NeBeyond Pixels: A Gestalt Topological Field Theory for Abstraction andw Writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792815989898), Meenakshi. .8688 | off-topic | off-topic Gestalt field theory framework, no method |
| 333 | [Think About AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/Think-About-AGI), Adil Shamim | AGI-3 world model | adaptive prefix verification equals one-action execution over 50 runs |
| 334 | [A Correct Answer Is Not a Better Demonstration](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/a-correct-answer-is-not-a-better-demonstration), Candice Eva Williams | small model + TTT | demo-consistency reranking on NVARC 28.06 won 3, lost 12 |
| 335 | [Oracle-Guided Action Pruning for Interactive Reasoning Agents: A Study on ARC-AG](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792839525153), Sadman Sakib | hand-coded | prunes actions via game valid-action query, scores 0.26 |
| 336 | [New Writeup Trillonset: Object-Aware Rule Induction for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792847708852), You know who i am | program synthesis | offline object-aware rule induction as scientific investigation, no score |
| 337 | [Teaching a 7B Coder to Write ARC-AGI-2 Programs](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/teaching-a-7b-coder-to-write-arc-agi-2-programs), Andrey Vinajera-Zamora | program synthesis | 7B coder on 2,000 generator programs, 1 of 7,360 fit |
| 338 | [Learning Within One Game: DQN and PPO on ARC-AGI-3 Under a Fixed Action Budget](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/learning-within-one-game-dqn-and-ppo-on-arc-agi-3), Prince Molakeng | RL agent | DQN and PPO match random 0.17, region clicks lift to 0.43 |
| 339 | [GeoFormer: Solving ARC-AGI via Endogenous Propagation Geometry and Two-Timescale](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792900209877), Shrikant Bhosale (Doctor) | off-topic | off-topic propagation geometry pseudo-science, no ARC method |
| 340 | [100% ON ARC puzzles using fluid dsl](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792913363857), Nkwoala Chinelo | off-topic | claims near 100% with no method or evidence |
| 341 | [Auditing Prediction-Guided Action Batching in ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/auditing-prediction-guided-action-batching-in-arc), hylin16 | hand-coded | adaptive action-horizon controller scored 0.08, no model-based benefit |
| 342 | [Plan, Don't Learn: Exact-Graph Exploration for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792918041748), Sachin Mohan2911 | AGI-3 world model | R-max on learned transition graph 0.17 versus 0.05 DQN |
| 343 | [Fitting Is Not Solving: Where Verified Program Search Breaks on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/fitting-is-not-solving-where-verified-program-sea), Rui Codex | program synthesis | 98-transform search 0.0 AGI-2, 7.3% AGI-1 via memorising |
| 344 | [Exposing RESET in an ARC-AGI-3 Agent: A Submission Report](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/exposing-reset-in-an-arc-agi-3-agent-a-submission), Meteor | other agent | RESET-exposure tweak to LLM coding agent, 26.22, no progress |
| 345 | [The Ranking Lever Is Closed](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792918624859), Tejash Prakash | small model + TTT | Qwen3-4B LoRA TTT 29.72, 1,197-grid analysis closes ranking lever |
| 346 | [AdProof: Evidence-First AI for Shopping Advertisements](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/adproof-evidence-first-ai-for-shopping-advertisem), HEMANT RAI | off-topic | off-topic shopping ad verification platform, not ARC |
| 347 | [Liquid Meta-Routing: Continual Learning for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/liquidmetarouting), sayyid21 | off-topic | off-topic liquid time-constant router pseudo-science, no method |
| 348 | [Bounded State Packets for ARC-AGI-3:A Cost Study and Offline Explorer Baseline](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/bounded-state-packets-for-arc-agi-3a-cost-study-a), rikirinjani | AGI-3 world model | frame-hash explorer 0.14, LLM state packet 24.5k to 2.3k tokens |
| 349 | [Priced Curiosity: Spending Actions Where They Are Cheap on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792938702701), Satyam | hand-coded | explores only under low RHAE cost bound, inconclusive 15 games |
| 350 | [The Noise Floor of Interactive Game Agents: A Variance Measurement Study on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-noise-floor-of-interactive-game-agents-a-vari), baolong lin1 | analysis | byte-identical agent scored 0.09 to 0.22 over ten days |
| 351 | [Dual-System Neuro-Symbolic Synthesis & Verification for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/dual-system-neuro-symbolic-synthesis), Mohan Raj Velu | program synthesis | perceptual graphs plus typed DSL program induction, no score |
| 352 | [Online Reinforcement Learning for ARC-AGI-3: A Matched Pilot Study](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792958523688), Velaphi Nkosi | RL agent | DQN and PPO with 80-action cap, public 0.00 |
| 353 | [Behavior, Not Budget: Where a Strong Open ARC-AGI-3 Agent Stalls](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792967127454), Leander Antony | Flash-Next agent | M2 variant 26.93, stalls from failing to revise wrong rules |
| 354 | [Memory and Count-Based Exploration for ARC-AGI-3: DQN versus Maskable PPO](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/memory-and-count-based-exploration-for-arc-agi-3), Banele Mkhize | RL agent | DQN versus Maskable PPO with count exploration, no score |
| 355 | [Implementing and Evaluating DQN and PPO for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/ARC3-DQN-PPO), Duran Reddy | RL agent | DQN 0.05 and PPO 0.10 with trajectory fitting |
| 356 | [New Writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793001273453), Cassia Rieckhoff | RL agent | DQN with object-centred click targets scores 0.17 |
| 357 | [Replay-Checked Object Programs for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/replay-checked-object-programs-for-arc-agi-2), Tony Newtonx | program synthesis | colour map, symmetry, crop and tiling search, submission 0.00 |
| 358 | [Does the Agent Learn Within the Game? Measuring Reuse on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793005688929), 열혈교육 | analysis | LLMs pay 12% extra actions per repeated mechanic, humans none |
| 359 | [System os](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/system-os), Andrew Corkum | off-topic | off-topic proprietary control OS jargon, no method |
| 360 | [Bit more about the system](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793009430945), Andrew Corkum | off-topic | off-topic duplicate control OS jargon, no method |
| 361 | [Reusing and Auditing an Open ARC-AGI-3 Solver](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/reusing-and-auditing-an-open-arc-agi-3-solver), Dionysus Camus | Flash-Next agent | reused M2 notebook 31.48 versus source 34.30, evidence protocol |
| 362 | [Factored Program Synthesis for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/factored-program-synthesis-for-arc-agi-2), Vignesh | program synthesis | 45 spatial operators decoupled from colour permutation induction |
| 363 | [Split the Budget, Not the Votes](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/split-the-budget-not-the-votes), Sabinx87 | small model + TTT | two 4B adapters with pooled votes lift eval 36 to 40.0 |
| 364 | [Where ARC-AGI-3 Agents Stall: From DQN to a Pretrained LLM Agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/where-arc-agi-3-agents-stall-from-dqn-to-a-pretra), Thendo Nelufule | Flash-Next agent | RL and explorers stall, ships Franzen Flash-Next agent, 29.15 |
| 365 | [My Approach to ARC Generalization](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/my-approach-to-arc-generalization), Abhishek Singh | hand-coded | thin per-task rule search plus explorer baseline, no score |
| 366 | [Learning Through Exploration: DQN and PPO in ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793038661810), Asif Hamza | RL agent | factored-action PPO with test-time learning, 0.13 versus 0.12 |
| 367 | [What Counts as Progress?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/What-Counts-as-Progress), Arno Strauss | AGI-3 world model | controller ranks actions by predicted visual effects, 0.33 public |
| 368 | [Learning Inside the Game: Online DQN and PPO Agents for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793052041811), Mzuvelile Mboxo | RL agent | effect-aware representation more than doubles DQN solved levels |
| 369 | [Wits Project PPO Submission](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/wits-project-ppo-submission), Joshua Weppelman | RL agent | PPO with RND and GRU memory, never clears level 2 |
| 370 | [When Exploration Is Not Enough: DQN and PPO on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793058080502), Bheki-Muzi | RL agent | PPO with novelty and self-imitation, LS20 level 1, hidden 0.07 |
| 371 | [Beyond Brute Force: Photo-Album Memory + LLM World-Model Induction for 71.48% RH](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793069044046), Saeed Hasen | other agent | claims 71.48% RHAE via LLM Python world models, unverified |
| 372 | [Beyond Brute Force: Photo-Album Memory + LLM World-Model Induction for 71.48% RH](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/beyond-brute-force-photo-album-memory-llm-world), Saeed Hasen | other agent | shorter duplicate of 71.48% RHAE world-model writeup |
| 373 | [Out of Reach: Answer Coverage in Test-Time Training on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/out-of-reach-answer-coverage-in-test-time-trainin), Mark RowSet | small model + TTT | NVARC rebuild 25.42, answer in pool 77% AGI-1, 8% AGI-2 |
| 374 | [What Is Luck?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/measuring-and-reducing-dependence-on-luck-in-arc-a), Shivam Sharma | analysis | philosophical essay on learning versus luck, no method |
| 375 | [Measurement Discipline on ARC AGI 3: Probe Design and Host Effects](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793085012559), Kriztian Rubin | other agent | mobile-only campaign best 35.32, one-action goal-revealing probe |
| 376 | [Why Most ARC-AGI-3 Agent Ablations Are Unmeasurable](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/why-most-arc-agi-3-agent-ablations-are-unmeasurabl), saurb | Flash-Next agent | Franzen reproduction 20.61, memory ablation lost in noise |
| 377 | [Solving ARC-AGI with the InfoCell symbolic AI programming language](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/solving-arc-agi-with-the-infocell-symbolic-ai-prog), Péter Németh | program synthesis | C++ symbolic language with truth-table descriptions, no score |
| 378 | [Free Rules, Thin Gains: Where Verification Helps an ARC-AGI-2 Solver](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/free-rules-thin-gains-where-verification-helps-a), Tersoo Uganden | small model + TTT | 12 invariants veto NVARC candidates, gain 0.43 to 0.86 points |
| 379 | [Exploration and Perception for Learning Agents on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/exploration-and-perception-for-learning-agents-on), Kwanele Mazibuko | RL agent | PPO with count novelty clears ls20 level 1, local 3.27 |
| 380 | [Prefill Stalls, Not Prompts: Telemetry-Driven Serving Fixes for 14-Stream Agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/prefill-stalls-not-prompts-telemetry-driven-serv), Rajveer Kapoor | Flash-Next agent | larger trim drain cuts prefill stalls, 31.54, likely noise |
| 381 | [Test-Time Concept Learning for ARC via Program Induction](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/test-time-concept-learning-for-arc-via-program-ind), Priya Chauhan | other agent | LLM states rule in words before writing program, no score |
| 382 | [What Actually Moves an Offline ARC-AGI-2 Score , A Measured Study](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-actually-moves-an-offline-arc-agi-2-score-a), Yaro Perventsev | small model + TTT | NVARC on one RTX 5090 scores 33.06, coverage-bound |
| 383 | [Team Trial & Tensor's Report](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793117930814), Alton Maseko | RL agent | DQN with object clicks and effect novelty, 0.21 versus 0.19 |
| 384 | [PPO vs DQN for Online ARC-AGI-3 Learning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/ppo-vs-dqn-for-online-arc-agi-3-learning), Jan Moloto | RL agent | online PPO beats DQN 6 to 7x on RHAE |
| 385 | [Online Reinforcement Learning for ARC-AGI-3: A Matched Pilot Study](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/online-reinforcement-learning-for-arc-agi-3-a-mat), Bonolo Lebepe | RL agent | random 0.7255 beats DQN 0.3175 and PPO 0.0000 |
| 386 | [Finding the First Reward: An Online Novelty Explorer for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/finding-the-first-reward-an-online-novelty-explor), U A DIVHA Mpofu | AGI-3 world model | non-neural explorer masking clocks and clicking objects after RL fails |
| 387 | [Learning Under Sparse Feedback in ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793132161691), Nhlamulo Khosa | RL agent | masked DQN and PPO with novelty, frozen PPO 0.08 |
| 388 | [What failed and what succeeded in arc-agi-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-failed-and-what-succeeded-in-arc-agi-3), Adivhaho Nevondo | RL agent | 24 DQN and PPO models with novelty, failure analysis |
| 389 | [Cognitive Architectures & Agentic Reasoning: An Advanced Approach to the ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793166128323), RUDRAKSH AGRAWAL | hand-coded | thin NumPy object-extraction baseline, no results |
| 390 | [Verified Is Not Correct](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/verified-is-not-correct), MIGAN Néomie | analysis | 30% of SOAR-7B verified programs wrong, routing 78 to 89 |
| 391 | [From Synesthesia to Lobotomy: What a Benchmark on a Clock Can and Cannot See](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793176012656), Cody Whatley, MD, MPH, CPH | Flash-Next agent | boards as images to Flash-Next scored 25.76 |
| 392 | [What should an agent carry from one level to the next?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-should-an-agent-carry-from-one-level-to-the-n), Carson Rodrigues | analysis | winning sequence re-solves next level in 0 of 1,186 |
| 393 | [The Resolution Problem: ARC-AGI-3 agent ablations are unmeasurable at competitio](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-resolution-problem-arc-agi-3-agent-ablations), saurb | analysis | resolution floor about 0.9 points, small effects need 40 to 111 runs |
| 394 | [Where likelihood repair loses: selection and cell support in ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793192477511), Giuseppe Castelluccio | small model + TTT | near-miss rescoring 20.72 versus 33.19, oracle ceiling 50.43 |
| 395 | [Three-Tier Agent Architecture with MDL Pruning for Abstract Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/three-tier-agent-architecture-with-mdl-pruning-for), isiste | other agent | three-tier agent with ASCII scaffolding and MDL pruning, no score |
| 396 | [ARCAID-2026: Know Your Noise Floor Before You Trust A Gain](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arcaid-2026), Shehab Anwer | Flash-Next agent | screen view and spend ledger add 4.9 pp, within noise |
| 397 | [Symbolic hints for CompressARC: useful only where the prior is missing](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/symbolic-hints-for-compressarc-useful-only-where), CHENGJUN CAI | from scratch | DSL hints fail CompressARC, CUDA graphs 3.7x faster, 1.67% |
| 398 | [From grid to text: efficient adaptation of a compact LLM to ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793247024226), RICARDO PEREZ MOTA | small model + TTT | fine-tuned Gemma-4-E4B as text generation, hidden 0.00 |
| 399 | [One Brain, One Body, One Noise Floor: Lessons from ARC-AGI-2 and ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/one-brain-one-body-one-noise-floor-lessons-from), Arn2011 | analysis | identical AGI-3 notebook scored 29.62 then 22.41 |
| 400 | [Remember What Your Moves Did: A Zero-Move World-Model Observer for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/remember-what-your-moves-did-a-zero-move-world-mo), DrVijay Katariya | Flash-Next agent | zero-move world-model observer, 24 points worse on click games |
| 401 | [State-Action Exploration for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793267564504), Olugbenga Toheeb Ojo | AGI-3 world model | count-based explorer with region click proposals, no leaderboard score |
| 402 | [Does an LLM agent help a TTT ARC solver in 12 h on 4xL4? Negative results](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/does-an-llm-agent-help-a-ttt-arc-solver-in-12-h-on), Amer Alkhalili | small model + TTT | NVARC TTT 31.81, adding 27B ensembles lowers to 25.28 |
| 403 | [Bounded observation memory for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/bounded-observation-memory-for-arc-agi-3), Jordan Skinner | AGI-3 world model | observation-memory policy ordering experiments, public 0.21 |
| 404 | [The agent starts like an agent and stops like a coin flip](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-agent-starts-like-an-agent-and-stops-like-a-co), red-down | Flash-Next agent | Franzen agent 33.55, gap is inferring level objectives |
| 405 | [Beyond Zero: Auditing Provenance and Generalization in ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793310170667), SWARNA SEKHAR DHAR | program synthesis | two symbolic solvers accept zero of 120 eval tasks |
| 406 | [Learnable Symmetry-Preserving Operators for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793313461168), Tedd Lo | from scratch | learnable D4-equivariant operators replace CompressARC shift and max |
| 407 | [Why Small Agents Keep Walking Into Walls: Notes on ARC-AGI-2 & 3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793333467894), Arun P Idiculla | AGI-3 world model | retrodictive world model remembering falsified rules, thin results |
| 408 | [TDP-Reasoner: Timing-Dependent Plasticity Along the Recursion](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793359216560), jrjinwoo | from scratch | spiking fast-weight TRM reasoner, 38 of 88 AGI-1, 0% AGI-2 |
| 409 | [Retro-MDL: Unified Retrodictive Synthesis & Auditing on ARC-AGI-2 & 3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/retro-mdl-unified-arc-agi-2-and-3), JOMIN | program synthesis | MDL Moore machine induction with retrodictive falsification, baseline only |
| 410 | [The Experiment Not Taken](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-experiment-not-taken), Андрей Рябов | Flash-Next agent | cheapest discriminating test plus memory on Franzen, best 32.16 |
| 411 | [Program Synthesis and Abstract Pattern Recognition for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793391901006), رياض الوصابي | program synthesis | two-sentence DSL search abstract, no results |
| 412 | [Graph-Based Exploration for ARC-AGI-3: What Helped and What Did Not](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793422958825), Ell | AGI-3 world model | backtracking graph explorer clicking objects, 0.20 versus 0.12 random |
| 413 | [The Window Is the Converter: Test-Time Rebudgeting on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793425670216), doishy-doish | small model + TTT | pacer and NLL routing over NVARC TTT, 28.89 |
| 414 | [ESC-ARC: Epistemic Symbolic-Combinatorial World Models for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/esc-arc-epistemic-symbolic-combinatorial-world-mo), MMV | AGI-3 world model | D4 object correspondence world model, 23.6% transitions fragment perception |
| 415 | [PHANToM GRID :: ARC Prize 2026](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/phantom-grid-arc-prize-2026), PhantomGridAi | AGI-3 world model | jargon JEPA-style latent energy world model, no score |
| 416 | [Hypothesis Construction in Symbolic Program Synthesis for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/symbolic-arc-agi-2-hypothesis-construction), Joy Bose | program synthesis | chain search grown 44 to 201 ops, hidden 1.67 |
| 417 | [Abstract Visual Reasoning via Dihedral TTA and Leave-One-Out Object Segmentation](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793457754517), Deepa | program synthesis | object segmentation with dihedral TTA and leave-one-out checks |
| 418 | [One score per day: rerun noise and contaminated dev checks on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/one-score-per-day-rerun-noise-arc-agi-2), D A M | small model + TTT | unchanged NVARC reruns 27.64 to 31.39, 42 runs needed |
| 419 | [Test-Time Training with RSLoRA for ARC-AGI-2 + Speculative Decoding for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793464321589), Viswa262003 | Flash-Next agent | Flash-Next Duck harness 25.61, RSLoRA TTT for AGI-2 |
| 420 | [GEC: A Conflict-Driven Metacognitive Layer for LLM Agents on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793466233692), 天的主人 | other agent | evidence ledger and reflection layer, RHAE 36.56 to 50.37 |
| 421 | [Can Environment-Agnostic Agents Solve ARC-AGI-3 from Warped and Noisy Images?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/can-environment-agnostic-agents-solve-arc-agi-3-fr), Sergey Rodionov | other agent | image-only agent under noise, 95.44% versus about 15% RHAE |
| 422 | [CGR Architecture](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793476217493), Abhishek0pant | off-topic | off-topic LLM error repair on arithmetic and cybersecurity |
| 423 | [From Tokens to Solutions: Optimizing an ARC Agent Under a Deadline](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793485623478), Gladstone | Flash-Next agent | Flash-Next NVFP4 visual program synthesis, 43.33% public |
| 424 | [Modality-Driven Search with Holistic Trace Judging for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/modality-driven-search-with-holistic-trace-judging), Johan Land | other agent | frontier multimodal search with trace judging, 72.9% semi-private |
| 425 | [Living Objects Beside an LLM Agent in ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/living-objects-beside-an-llm-agent-in-arc-agi-3), DEMOLIYER22 | Flash-Next agent | CPU-learned "living object" rules in Franzen agent, 24.08 noise |
| 426 | [Independent Sessions, Not Cleverer Prompts: An Offline ARC-AGI-2 Agent on 4x L4](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/independent-sessions-arc-agi-2-4xl4), Harp404 | Flash-Next agent | pruned Flash-Next with program carry-over reaches 69.72 public |
| 427 | [The Post-hoc Position of Criterion](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793514275401), MOBAI1 | analysis | argues exact match cannot separate reasoning from priors |
| 428 | [Code Over Pixels: Solving ARC-AGI-2 with Verifiable Program Search](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neursymprogsearch), TaiHoag | other agent | LLM synthesis over spatial DSL with 800-program case bank |
| 429 | [Program Synthesis via Topological Pruning and Domain-Specific Primitive Abstract](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/program-synthesis-via-topological-pruning-and-doma), Gregory Cornell Johnson Jr | program synthesis | topological graph pruning claims 12.38x speedup over BFS |
| 430 | [When Training Fit Is Not Reasoning: An Executable ARC-AGI-2 Audit](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neuro-symbolic-dsl-synthesis-for-arc-agi-2), krishnak | analysis | "solved" flags meant candidate found, own entry 0.00 |
| 431 | [Compute Cannot Buy Identifiability: Two-Attempt Selection in ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793534384094), wenbin Chen | small model + TTT | lean 4B TTT peaks 16.25%, coverage not reranking |
| 432 | [Inductive Program Synthesis via Topological Decomposition and Verification-Guide](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/inductive-program-synthesis-via-topological-decomp), Vedansh Mahore | program synthesis | typed DSL search with D4 invariances and MDL, no results |
| 433 | [Verify Before You Guess: What a Passing Check Is Worth on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793541018940), supercoolshrestha | other agent | demo checks validate 90% enumerated versus 33% LLM programs |
| 434 | [The 30-point plateau: what 3,627 ARC-AGI-2 scores can resolve, and where the score is...](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793544484508), Liew Keong Han | small model + TTT | Qwen3-4B TTT 30.42, smallest detectable difference 5.4 pp |
| 435 | [Neurosymbolic Program Synthesis using Vector Symbolic Algebras](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neurosymbolic-program-synthesis-vsa), Isaac Joffe | program synthesis | VSA-encoded DSL synthesis, 13.5% AGI-1 train, 3.5% eval |
| 436 | [Eating Entropy: A Measured Zero for MDL Solvers on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/eating-entropy-minimum-description-length-as-a-te), Corey Tasz | program synthesis | MDL search over 42 geometric compositions scores zero |
| 437 | [LUCA-RULER: Exact Laws Meet Test-Time Learning on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/lucaruler-exact-laws-meet-test-time-learning-on), Henri Tonnang | program synthesis | 102-op symbolic reasoner plus test-time TRM, hidden 5.83% |
| 438 | [Where Extra Samples Go: Coverage, Selection and Compute in an ARC-AGI-2 Cascade](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793574142257), Eshaan Mistry | other agent | NVARC then Qwen 27B synthesis cascade, 32.36 to 36.39 |
| 439 | [Search is not the bottleneck: what a frames-only ARC-AGI-3 agent pays for](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/search-is-not-the-bottleneck-what-a-frames-only-a), AHMED ABDALATEF | hand-coded | explorer plus 18 hand solvers, 80.01 public, 0.46 hidden |
| 440 | [Thinking Is the Scarce Resource](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/thinking-is-the-scarce-resource), johnjohnant123 | Flash-Next agent | unsolved levels cost 50.9 points versus 2.6 inefficiency |
| 441 | [H3: Task-Adaptive Grid Prediction](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/q-repair-executable-support-binding), PickleY28 | small model + TTT | adapted Qwen3-4B predictor 26.53, executable repair added nothing |
| 442 | [Beyond a Single View: Test-Time Adaptation and Candidate Consensus for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793602971220), Narenthira Balaji | small model + TTT | Qwen3-4B per-puzzle LoRA with cross-view rescoring, 17.36% |
| 443 | [Execution-Bounded Generalization: State Graphs to Guarded REPL on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/execution-bounded-generalization-arc-agi-3), Mohamed Malik Turay | Flash-Next agent | guarded-REPL Duck agent 25.83 with cycle latches |
| 444 | [AlexNot: a pure-symbolic ARC-AGI-2 program inductor, at 30 CPU-seconds per task](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/13-on-arc-agi-2-public-eval-at-0-00001-per-task) (HM), nicky | program synthesis | AlexNot evolutionary program inductor, 13.33% at 30 CPU seconds |
| 445 | [Pattern Metadata Matching](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/pattern-metadata-matching), Gurpal Ghuman | off-topic | speculative metadata matching idea, no method or results |
| 446 | [Exploration Alone Scores Near Zero: A State-Graph Baseline for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/exploration-alone-scores-near-zero-a-state-graph), Fatayo Michael | AGI-3 world model | unguided state-graph explorer scores 0.04 under squared efficiency |
| 447 | [Where adaptation lives, and what a score measures (ARC-AGI-2 + ARC-AGI-3)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-one-kaggle-score-says-about-generalization-on), Tatu Helander | analysis | 50 hidden-set runs, Qwen-NVARC hybrid 41.25, Franzen fork 31.64 |
| 448 | [Same code, different scores: what moves levels in a local-LLM ARC-AGI-3 agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793618180191), AjitDaGeniusGuy | Flash-Next agent | Duck harness patches, identical code 0.20 versus 0.38 |
| 449 | [SARA: Evidence-Gated Reasoning and Reproducible Qwen Inference](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/sara-evidence-gated-reasoning-and-reproducible-qw), ASDM HUB | small model + TTT | evidence-gated wrapper on ARC-tuned Qwen3 weights, score pending |
| 450 | [Reasoning Retention and Action Conversion under Wall Clock Budgets in ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/reasoning-retention-and-action-conversion-under-wa), KRATS LU | Flash-Next agent | doubling analyzer timeout gives 37 versus 33 levels, not significant |
| 451 | [Mitigating Shortcut Learning through Change-Aware Losses for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793628867286), ArcGuy | from scratch | change-aware loss, 23M in-context learner 1.25% AGI-2 eval |
| 452 | [Engineered Rerun Survival on ARC-AGI-3: Armor, Gates, and the Max-of-N Farm](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/engineered-rerun-survival-arc-agi-3), Nabidnur abrar | other agent | slot allocator plus resubmission farming lifts best 33.50 to 35.53 |
| 453 | [Reproducing an ARC-AGI-3 Entry Under a One-Submission-Per-Day Budget](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/reproducing-an-arc-agi-3-entry-under-a-one-submiss), shilehaoduomingzile | analysis | post-mortem of last-day forked random agent, 0.18 public |
| 454 | [Time-Invariant Holographic Transformations: Resolving P vs NP and AGI Benchmarks](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/time-invariant-holographic-transformations-resolv), Martin Vizdàk | off-topic | off-topic holographic P equals NP claim, no method |
| 455 | [Where ARC-AGI-3 Agents Lose Their Points](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/where-arc-agi-3-agents-lose-their-points), Dylan Kundert | Flash-Next agent | unfinished levels cost 54 of 55 points, probe tools 24.55 |
| 456 | [A Weight-Free Phase-Domain Architecture for ARC Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793638819439), Americo Simoes | from scratch | weight-free phase-domain convolution trained per task, no score |
| 457 | [Bounded Rule Memory Under Context Eviction in ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/bounded-rule-memory-under-context-eviction-in-arc), 刘浩宇 | Flash-Next agent | bounded rule memory on M2 scored 25.18 versus 30.74 baseline |
| 458 | [NEO Genesis ALU 3B: Dual-Tier Neuro-Symbolic Program Synthesis](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neo-genesis-alu-3b-dual-tier-neuro-symbolic-progr), Tekla Balfour-Browne | program synthesis | 3B model writes verified Python with pixel consensus, 84.8% pixels |
| 459 | [What replay tests miss: verifying a clean-room rewrite of an LLM agent harness](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-replay-tests-miss-verifying-a-clean-room-rew), Russ | other agent | clean-room Duck rewrite with 75% transition-prediction gate |
| 460 | [TTT + Verified Program Synthesis for ARC-AGI-2: A Practical Study](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/ttt-verified-synthesis-arc-agi2), Hamachi | small model + TTT | Qwen3-4B LoRA TTT 31.39, program induction added nothing |
| 461 | [Decisions or Tokens? What Moves an Offline ARC-AGI-3 Agent, and How to Tell](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/decisions-or-tokens-what-moves-an-offline-arc-agi), Vineeth Sai Varikuntla | Flash-Next agent | Franzen fork best of 28 draws 40.98, 123 versus 101 levels |
| 462 | [Persistent Evidence and Contradiction-Driven Goal Discovery for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/persistent-evidence-and-contradiction-driven-goal), VAIBHAV RASTOGI 90 | analysis | proposed contradiction-triggered belief revision loop, no improvement shown |
| 463 | [Homeostasis and Motivation](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/homeostasis-and-motivation-in-learning), amilafernando | program synthesis | homeostat-inspired controller edits grid operation script, thin |
| 464 | [You’re everything you’ve been so far](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/you-know-everything-that-you-no), Taylor Heller | analysis | falsifiability admission gate for programs and actions, not a solver |
| 465 | [QBrain: Qwen Proposes, QBrain Verifies, the Environment Judges](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/qbrain-qwen-proposes-qbrain-verifies-the-enviro), Omar Qattan | other agent | Qwen 27B proposes DSL rules verified by replay, hidden 0.12 |
| 466 | [Expect, Collide, Revise: Learning From Mismatch, Every Step on the Record](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793668233532), Plone Mraz | AGI-3 world model | expectation-mismatch learning from hash-chained log, 0.25 versus 0.02 |
| 467 | [Title: From Local World Models to Decentralized Collective Intelligence: A 3-Ste](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793668533357), Le The Tri | analysis | conceptual self-correcting world model framework, no results |
| 468 | [Monotonic Test-Time Hypothesis-Space Contraction for ARC-AGI-2 and ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/monotonic-test-time-hypothesis-space-contraction-f), Phan Hoang Vinh Hien | analysis | hypothesis-space contraction theory after auditing 188 public kernels |
| 469 | [A Day Is a Draw: The Resampling Noise Floor of the ARC-AGI-3 Public Leaderboard](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/a-day-is-a-draw), pwdh2026 | Flash-Next agent | ported Duck plus M2 scored 30.86, measures resampling noise |
| 470 | [Does Faster Token Generation Mean More Finished Answers?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793672398081), Sophie555 | other agent | NVARC plus 27B: faster decoding finished zero requests |
| 471 | [Where a strong ARC-AGI-3 agent loses points: replaying traces before intervening](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/where-a-strong-arc-agi-3-agent-loses-points-repla), Hivemind Admin | Flash-Next agent | fine-tuning on own wins cut levels 21% |
| 472 | [Troxler’s Fading and Growth-Grammar Synthesis](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/troxlers-fading-and-growth-grammar-synthesis), Young | small model + TTT | perceptual fading prior in dual-process solver, 26.83 |
| 473 | [One Face, Many Minds: A Probe-Floor Architecture for Budget-Capped Game Agents](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793677214039), Nick Templeman | other agent | small Qwen models rotate five persona prompts per level |
| 474 | [Unblock, Don't Instruct: What Raised the Score of a Time-Bound ARC-AGI-3 Agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/unblock-dont-instruct), GYUYOUNG PARK09 | Flash-Next agent | only sandbox and state fixes raised M2, scored 36.89 |
| 475 | [Rehearse what you ship: where the points go in a two-solver ARC-AGI-2 entry](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/rehearse-what-you-ship-where-the-points-go-in-a-t), JLShen025 | small model + TTT | Qwen3-4B TTT then 27B reasoning, average 40.94, best 42.08 |
| 476 | [Mortal Embodied Active Inference: 20W Physical Grounding for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/mortal-embodied-active-inference-20w-physical-gro), sukuyoshi | from scratch | 460K-parameter active inference engine scored 0.00 (0/240) |
| 477 | [Coverage, Not Selection: Where a Qwen3-4B TTT ARC-AGI-2 Pipeline Loses Tasks](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/coverage-not-selection-where-a-qwen3-4b-ttt-arc), Vinay Kumar | small model + TTT | Qwen3-4B TTT loses to coverage not selection, 27.64 |
| 478 | [Spend the Big Model Where the Small One Doubts: An ARC-AGI-2 Cascade on 4×L4](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-agi-2-cascade-nvarc-qwen), Emre Cirak | small model + TTT | NVARC plus 27B reasoning on doubted outputs, 36.67 to 37.78 |
| 479 | [When Successful Actions Look Like Failures: Evidence Tracking in ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/when-successful-actions-look-like-failures-eviden), Kolenkovskin | other agent | self-written mechanics notes 22.26, correct rules discarded |
| 480 | [The Fork Plateau of ARC-AGI-2: A Generation Ceiling, Diagnosed From Inside](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-fork-plateau-of-arc-agi-2-a-generation-ceilin), MAYUR PAWAR | small model + TTT | NVARC reproduction 30.97, 75 of 91 misses lack candidates |
| 481 | [Consensus over Orbits: Candidate Selection as a First-Class Variable for Test-Ti](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/consensus-over-orbits-candidate-selection-as-a-fi), zjukop1 | small model + TTT | varies only selection rule on Qwen3-4B TTT, base 33.89 |
| 482 | [Compute Allocation, Startup Reliability, and Rerun Spread in an ARC-AGI-3 Agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/compute-allocation-startup-reliability-and-rerun), oscar morke | analysis | four repeat AGI-3 submissions spanned 8.96 points |
| 483 | [Stop Wasting Tokens and Start Solving Puzzles](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/stop-wasting-tokens-and-start-solving-puzzles), Ramesh Arvind | Flash-Next agent | Flash-Next writes verified Python, memory changes 34.44 to 65.14 |
| 484 | [Recovering the public-private correlation without private labels](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/recovering-the-publicprivate-correlation-without), earthmaker | analysis | public-private correlation near -0.04, public rank near lottery |
| 485 | [Disempowering the LLM: From Reactive Harnesses to Lean Verifiable step f](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/disempowering-the-llm-from-bloated-reactive-harne), nika hrlyn | Flash-Next agent | adding 30 DSL functions to 30B harness regressed 23.58 to 12.07 |
| 486 | [Test-Time Training Is Necessary but Not Sufficient on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/test-time-training-is-necessary-but-not-sufficient), being rookie | small model + TTT | LoRA Qwen2.5-7B TTT plus 24 classical solvers, 0.83% |
| 487 | [FGNS-TRM: Finsler-Lie & Sheaf Priors for ARC-AGI-2 (No LLMs or DSLs)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/fgns-trm-finsler-lie-and-sheaf-priors-arc-agi-2), Vyacheslav Zimovsky | from scratch | 6.57M geometric sheaf network trained from scratch, no LLM |
| 488 | [Commit Early or Think Longer? A Token Clock Trades First Checks for Repair](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/commit-early-or-think-longer-a-token-clock-trades), t-enstar | Flash-Next agent | token clock forces early transform check, Flash-Next 43.19 |
| 489 | [ARC Prize 2026 ARC-AGI-2: Qwen3.8-Flash-Next agent on 4 L4 GPUs](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793715616321), amn | Flash-Next agent | pruned Flash-Next agent with Python tool on 4 L4s, 77.22 |
| 490 | [Core Knowledge Priors in ARC-AGI-2: Annotating 1,000 Training Tasks](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/core-knowledge-priors-in-arc-agi-2-annotating-10), Cameronstruck | program synthesis | two-step composition search finds zero programs on 982 tasks |
| 491 | [Janan (M3): Experience-Conditioned Action Selection for Interactive ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/janan-m3-experience-conditioned-action-selectio), Jahangir Khan | AGI-3 world model | experience-conditioned transition memory, 0.29 versus 0.09 baseline |
| 492 | [Design Archaeology: Reverse-Engineering Designer Intent in ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/design-archaeology-solving-interactive-reasoning), George | analysis | conceptual design-archaeology agent inferring designer intent, no results |
| 493 | [When Five Views Agree: Early Exit and the ARC-AGI-2 Generalization Gap](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/reproducibility-is-not-generalization-an-arc-agi), Vini Buri Lux | analysis | Giotto reproduction 169/172 public eval but 1.67% Kaggle |
| 494 | [Time-Invariant Holographic Transformations and Quantum-Observer Dynamics in ARC-](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/time-invariant-holographic-transformations-and-qua), Martin Vizdàk | off-topic | off-topic duplicate holographic P equals NP text |
| 495 | [Most of the Budget Buys Nothing, and the Rest Is Partly Thrown Away](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/most-of-the-budget-buys-nothing-and-the-rest-is-p), Manu Nicholas Jacob | small model + TTT | NVARC reproduction 29.72, 62.6% wall clock on unsolved tasks |
| 496 | [Anatomy of a Scored Run: A 20,751-Action Census of a Competitive ARC-AGI-3 Agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/anatomy-of-a-scored-run-a-20751-action-census-of), Ratnesh Saxena | analysis | census of 20,751 actions, bottleneck is mid-game state tracking |
| 497 | [Engineering ARC Agents: Reliability, Reproducibility, and Guarded Builds](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793743694057), Masum Huq | other agent | reliability study, AGI-2 fork 28.89, ls20 level 1 in 28 actions |
| 498 | [Exploration Without a Falsifiable Model: A Five-Family Record on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/exploration-without-a-falsifiable-model-a-five-fa), APS Team | analysis | five agent families complete zero levels, control 0.08 |
| 499 | [How We Went from a World Model to a Duck](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793755292795), Izukia | Flash-Next agent | Dyna world model abandoned for Duck harness, best 29.69 |
| 500 | [When the Grader Is Wrong: Measuring Generalization from a 36-Task Benchmark](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/when-the-grader-is-wrong-lessons-on-measuring-gen), Brandon Favor | off-topic | off-topic real estate desk-work benchmark, not ARC |
| 501 | [Keeping a small reasoning model playing](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/keeping-a-small-reasoning-model-playing), Prashant Rawat | Flash-Next agent | eight M2 harness patches average 28.44 versus 25.8 |
| 502 | [Strong judge, weak proposer: ARC-AGI-2 bottlenecks under a 12-hour budget](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/strong-judge-weak-proposer-arc-agi-2-bottlenecks), JacopoLiberati1990 | other agent | symbolic, NVARC and 27B compared, coverage bottleneck, 25.28 |
| 503 | [Reasoning Mind without Gradients that Continually Learns and Adapts](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793775317081), Charlie Zha | AGI-3 world model | logic-rule agent with Lean world model, 25 distilled routes won |
| 504 | [Luck, not efficiency: where LLM agents lose points on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/luck-not-efficiency-arc-agi-3), Deepak Ezhumalai | Flash-Next agent | design-principles prompt gives 2.5 points, not significant, SD 4.7 |
| 505 | [Where Program Search Fails on ARC-AGI-2: A Measured Expressiveness Bound](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/where-program-search-fails-on-arc-agi-2-a-measure), Hariom Prajapati | program synthesis | four solver generations score 0/120, coverage the bound |
| 506 | [Stop at the First Surprise: Prediction-Gated Action Batches for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/stop-at-the-first-surprise-prediction-gated-actio), OlsOls4 | Flash-Next agent | prediction-gated action batches abort on surprise, 28.40 |
| 507 | [The Goal Hypothesis: What Limits an Offline LLM Agent on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-goal-hypothesis), Vitalii Berezniak | Flash-Next agent | offline Python-writing agent 41.06 public games, 7.57 hidden |
| 508 | [Let the model tell you where the compute goes](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/let-the-model-tell-you-where-the-compute-goes), Grigoriy Zatravkin | Flash-Next agent | serving 600 to 3,500 tok/s with pruning, 54.55, rank 6 |
| 509 | [Spending Compute Where It Still Pays Off](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/spending-compute-where-it-still-pays-off), Shutong Hou | Flash-Next agent | compute value varies seventeenfold, offline 27.4 to 64.0 |
| 510 | [Same Brain, More Tokens: Measuring What Actually Moves an ARC-AGI-3 Agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/same-brain-more-tokens-measuring-what-actually-m), Ramdan Ibrahim | Flash-Next agent | 0 of 29 intelligence switches survive, throughput predicts score |
| 511 | [Consensus Is Not Verification](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/consensus-is-not-verification), abobakrosman87 | program synthesis | verified program library 12/41 holdout, 0/120 eval |
| 512 | [General approaches now beat domain-specific tricks](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/general-approaches-now-beat-domain-specific-tricks) (HM), Jeroen Cottaar | Flash-Next agent | Tufa Duck harness on Flash-Next, 87.36% AGI-2, RL gains vanished |
| 513 | [Human Intuition as a Prior for an ARC-AGI-3 Agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793812085718), Wangyoul Lee | other agent | human first-glance priors from 340 sessions did not beat noise |
| 514 | [Representation Can Generate; Evidence Must Promote](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/representation-can-generate-evidence-must-promote), Alariun | analysis | failure analysis of inherited 27.92 language agent, observation spec |
| 515 | [The clock is not the context window: a measured account of an ARC-AGI-3 agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-clock-is-not-the-context-window-a-measured-ac), Mehmet Sait OĞUZ | Flash-Next agent | sandbox variable carry-over 31.58, score tracks levels (0.978) |
| 516 | [One Notebook, Twelve Hours, No Shortcuts: TRM's Measured Floor on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/one-notebook-twelve-hours-no-shortcuts-trms-me), Sameh Ben Houria | from scratch | TRM from scratch in one notebook scored 0.00% |
| 517 | [Verified Hypothesis Search over a Grid DSL](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793841224642), Saud Masaud | program synthesis | verified small DSL search, about 4% training, 0% eval |
| 518 | [Typed DSL Program Synthesis with Bidirectional Counterexample Pruning on Abstrac](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793844039899), Aariv Patel | program synthesis | MLP-ranked typed DSL with Z3 checks, 20 of 400 training |
| 519 | [ARC-Fusion: Neural-Symbolic Candidate Generation for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793845741012), ihonglian | program synthesis | Qwen3 grid proposals plus bounded DSL search, no score |
| 520 | [Solvency-Gated Simultaneous Reflections](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/solvency-gated-reflections-grant-fix), Taylor Heller | off-topic | off-topic pseudo-technical jargon, no ARC method |
| 521 | [A Foundation for Symbolic AI Research on ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793850874134), conundrumer | program synthesis | core-prior primitive distillation, learned search finds only shallow parts |
| 522 | [Pay for Information Early](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/pay-for-information-early), DragonDu | AGI-3 world model | probe-cost rule explorer 0.19% versus 0.31% always-probing |
| 523 | [Out of Time: Where Test-Time-Trained ARC-AGI-2 Solvers Lose Their Answers](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/out-of-time-where-test-time-trained-arc-agi-2-sol), huangjt66 | small model + TTT | length-aware DFS decoding lifts pass@2 from 5 to 13 of 48 |
| 524 | [Local Gains That Do Not Transfer: Firing Domains and Draw Noise in ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793856316273), Seong-Min Park | analysis | 37 hand rules gained 38.9 locally, Kaggle 26.94 |
| 525 | [ARC-AR: Adaptive Recursive Reasoning for Abstract Visual Intelligence](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-ar-adaptive-recursive-reasoning-for-abstract), Manaswi Khuman | from scratch | proposed adaptive recursive network with uncertainty-guided compute, no results |
| 526 | [Topological Invariants & Discrete Group Program Synthesis for ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-topological-synthesis), usman bamidele | program synthesis | invariant-guided DSL synthesis with D4 symmetry, no score |
| 527 | [NEXUS - A Never-Ending EXperiental Universal Self-Learner](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/nexus-a-never-ending-experiental-universal-self), Isaiah Stutsman | RL agent | streaming Sarsa(lambda) agent with foveated eye, scored 0.25 |
| 528 | [Spend the Budget Where It Pays: Compute Allocation on ARC-AGI-2 and ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/spend-the-budget-where-it-pays-compute-allocation), yu kuo14 | Flash-Next agent | D' scheduler frees TTT hours for LLM, AGI-2 36.11 |
| 529 | [The Golden Grid Sets: Sorting ARC-AGI-2 Tasks by What a Human Sees First](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-golden-grid-sets), Njabulo Hope Makana | hand-coded | six human-perception rule layers score 0/120 eval |
| 530 | [Spending the Budget Where the Model Learns](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/spending-the-budget-where-the-model-learns), Laela Zorana | small model + TTT | NVARC-style LoRA, budget and precision changes move 0.00 to 25.00 |
| 531 | [Short Tests Pick the Wrong Agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/short-tests-pick-the-wrong-agent), Rusheel Sharma | other agent | short tests favour less thinking, small agent 28.74 |
| 532 | [Guessing Without Momentum](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/guessing-is-not-the-problem), Andrei Aioanei | Flash-Next agent | M2 agent versus 18 human LS20 plays, missing inquiry momentum |
| 533 | [From INTEL to THE INTEL: Empirical Limits of Interactive Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793869953697), Berry Girl Studio | other agent | action receipts and hypothesis tools for agent, scored 27.13 |
| 534 | [Saved-Candidate Coverage, Ranking and Consensus in ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc2-saved-candidate-coverage-ranking-consensus), Massimiliano Pianges | small model + TTT | NVARC-derived 30.42, 22/35 outputs lack any correct candidate |
| 535 | [Transforming Integer Grids to Spatial Intuition](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/transforming-integer-grids-to-spatial-intuition), Harisdak Singh Banwait | other agent | CPU geometric invariants with affordances tested by falsification probes |
| 536 | [Failure-Directed Stencil Program Admission for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/failure-directed-stencil-program-admission-for-arc), Yurii Muktarov | program synthesis | typed stencil operator with consistency gate on NVARC, 27.78% |
| 537 | [Cache-Safe Memory & LOO-Certified TTT: ARC-AGI-2 (32.22%) & ARC-AGI-3 (36.96%)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/cache-safe-memory-and-loo-certified-ttt-arc-2026), Yukai Liu | small model + TTT | episodic memory plus certified TTT, 32.22% AGI-2, 36.96% AGI-3 |
| 538 | [How many reruns must an ARC gain survive?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/how-many-reruns-must-an-arc-gain-survive), Mathurin Ache | analysis | rerun noise of NVARC fork and Franzen harness, gain rules |
| 539 | [Charging for Second Opinions](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793897858049), Giovanny Rodríguez | analysis | at 43k tokens, first attempts buy 3 to 8x more than second |
| 540 | [Engineering Reasoning Agents for ARC-AGI-2 and ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793907209013) (HM), Yi-Chia Chen | Flash-Next agent | Flash-Next via Codex runtime with solvers and refiner, 87.22 AGI-2 |
| 541 | [Auditing an ARC-AGI-2 Solver: Coverage and Representation Controls](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793915826462), Abdullah AlMohammedi | analysis | 25 fixed-version submissions ranged 26.39% to 31.39% |
| 542 | [The Forcing Gate: Commit Only When a Task-Intrinsic Invariant Forces the Answer](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-forcing-gate-commit-only-when-a-task-intrinsi), Jeffery Jerome Harris | hand-coded | forcing gate commits only when invariant forces answer, 0.00 |
| 543 | [Knowing How, Not Doing](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/knowing-how-not-doing), Stansland | analysis | M2 fork 31.61, levels fail from not knowing goals |
| 544 | [Affordance Is All You Need](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/affordance-is-all-you-need), dennis palatov | other agent | Claude Opus 4.6 reverse-engineers engine source, 94.85% public games |
| 545 | [Where Twelve Hours Go: NVARC and Qwen3.8-27B](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/spending-a-12-hour-arc-agi-2-budget), 田中太郎 | analysis | controller around NVARC plus 27B, 29.31, no new method |
| 546 | [M2D: Domain-Adaptive Draft Distillation for Budgeted ARC-AGI-3 Agents](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/m2d-domain-adaptive-draft-distillation-for-budget), NoneBefore | Flash-Next agent | self-distilled draft model raises throughput 6.8%, scored 32.00 |
| 547 | [Spending a Fixed Test-Time Budget on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/spending-a-fixed-test-time-budget-on-arc-agi-2), Andrew Leonard | small model + TTT | fair-share scheduler for 4B TTT, 26% more GPU-hours, 5 tasks |
| 548 | [Same Code, 1,890 Ranks Apart](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/same-code-1890-ranks-apart), havid aqoma | analysis | fifteen unchanged runs 26.39 to 31.94, 1,890 ranks apart |
| 549 | [Tokens Are Progress: Serving LLM Coding Agents on ARC-AGI-2 and ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793937077113), pomcho555 | other agent | MoE LLM in persistent Python sandbox, 73.47 AGI-2, 46.20 AGI-3 |
| 550 | [What Actually Moves the Score on ARC-AGI-2 (32.22%) and ARC-AGI-3 (32.46%)](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793937717275), IONode Online | analysis | twenty live runs show SVD LoRA soups hurt, peak 32.46% |
| 551 | [Variance, Not Capability, Decides the ARC-AGI-3 Leaderboard: A Measurement Study](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793940925871), dbvz sbsbs | analysis | 8B W4A16 Duck agent, per-game score concentration, 27.78 |
| 552 | [ARC-AGI-Guru: AI-Powered ARC-AGI-2 & ARC-AGI-3 Development Platform](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793946102500), C R Suthikshn Kumar | off-topic | describes AI-assisted dev platform, no solving method or score |
| 553 | [HINAGI V6: An Auditable Agents](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793955347418), Heisnotanimposter | Flash-Next agent | serving stack plus five sandbox tools and guards, 33.38 |
| 554 | [Solving AGI via Dynamic Test-Time Training and Constrained Depth-First Search](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/FailedinAIMOwriteup83), Koushik Rudra | small model + TTT | dihedral TTT with constrained turbo DFS candidate search, no score |
| 555 | [Keep Your Place: A Small External Memory for Interactive Agents](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793959774083), Franciluo Hu | hand-coded | plain-Python agent with layered state memory, won chamber in 19 actions |
| 556 | [New Writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793968616860), Anas Gharaibah | Flash-Next agent | falsification-gated rule memory added to Franzen Duck agent, no score |
| 557 | [Certifying No Effect and Identifying the Win Condition Under Per-Action Scoring](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/certifying-no-effect-identifying-win-condition), Julio Souza | AGI-3 world model | explorer won 50 of 66 wins without goal identifier |
| 558 | [Neuro-Symbolic Ensemble & World Simulation for Abstract Grid Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neuro-symbolic-world-simulator-arc-agi-2), Guru Prasaath S | small model + TTT | symbolic oracle, simulator and Qwen3-4B cascade, claims 79.1% local |
| 559 | [Three Laws for a Picture-Making Machine](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/three-laws-for-a-picture-making-machine), Chris A Lomas | hand-coded | CPU rule engine reproduce, abstain or guess, public 0.83 |
| 560 | [Zero-Budget ARC-AGI-3: A Pre-Registered Decomposition of a 30.26 Submission](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793978061621), flagg111 | analysis | pre-registered M2 fork decomposition 30.26, rerun noise 1.5 to 2.4 |
| 561 | [Causal Skill Induction for Autonomous Abstraction and Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793979470856), shashwat | off-topic | causal skill induction with unverified claims, no submission evidence |
| 562 | [Scored for Knowledge, Not Learning: Mika on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793984087188), Shovelcat | AGI-3 world model | per-game next-frame predictor trained from scratch, hidden 0.18 |
| 563 | [Check the Score Before You Learn From It](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793984202625), BSCode | analysis | three ways score misled solver loop, Qwen REPL fork 3.61 |
| 564 | [A Silent Zero: Auditing an ARC-AGI-2 Notebook Submission](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793984856009), H.Bin | analysis | NVARC fork 32.64%, dual-pass failure hidden by fallback output |
| 565 | [Quantum program Synthesis for ARC AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/quantum-program-synthesis-for-arc-agi), SLBL | off-topic | off-topic quantum qubit program synthesis claim, no method |
| 566 | [ARC 2: Weight Averaging for Generalisation](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793986007418), jayachdee | from scratch | 50M looped transformer from scratch plus TTT, public 12.08 |
| 567 | [Undo-first exploration: reversibility-aware frontier search for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793986034595), Sundar Shahi Thakuri | AGI-3 world model | undo-first reversibility-aware frontier search, paper only |
| 568 | [Keeping the Trainer, Removing the Update: An ARC-AGI-2 Sensitivity Study](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793987217832), Tsitsino Dzotsenidze | analysis | zero learning rate drops NVARC port 30.97 to 9.58 |
| 569 | [Delivered, not used: a cross-game memory for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/delivered-not-used-a-cross-game-memory-for-arc-a), Nicholas Salzman | Flash-Next agent | cross-game hypothesis ledger changed hypotheses not actions, 28.47 |
| 570 | [One Hidden Score Is Not a Measurement: ARC Prize Agents Under Rerun Noise](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/one-hidden-score-is-not-a-measurement-arc-prize-a), rkd | analysis | eleven same-source runs 27.22 to 32.22, SD 1.59 |
| 571 | [Rule discovery, not search, limits a small model on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/rule-discovery-small-model-arc-agi-3), bil022 | Flash-Next agent | given rules small model passes 21 levels not 6 |
| 572 | [Check, Don’t Search: A Fast Solver’s Guess for a Slow Thinker](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794011590167), Karan Bhatti | small model + TTT | NVARC guess as hint to 27B reasoner, 33.47 |
| 573 | [Measuring Before Improving](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/measuring-before-improving), kazuhiro3381 | analysis | fifteen identical runs 21.8 to 29.9, replay simulator within 0.03 |
| 574 | [Don't Interrupt the Thinker](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794028105895), shineef | analysis | six reasoning-budget changes, less thinking did not win more |
| 575 | [Solved-Level Memory Augmentation for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/solved-level-memory-augmentation-for-arc-agi-3), KIRAN KUMAR S | Flash-Next agent | solved-level memory on M2 Flash-Next baseline, best 30.17 |
| 576 | [Where Model-Based Agents Fail on ARC-AGI-3: A Stage-wise Diagnostic Audit](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/where-model-based-agents-fail-on-arc-agi-3-a-stag), Thomas Serval | AGI-3 world model | stage-wise oracle audit of symbolic model-based agent failures |
| 577 | [Interpretable Program-Search Baselines for ARC-AGI-2: Deterministic Primitive Fitting...](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794035125940), James Miller | program synthesis | empty body, title names primitive-fitting program search |
| 578 | [Deterministic Discrete Decision Path Solvers for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794035645968), kp | off-topic | grandiose path solver claims 400/400, no credible evidence |
| 579 | [Active Inference in Discrete POMDPs: A Neuro-Symbolic Architecture for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/active-inference-in-discrete-pomdps-a-neuro-symbo), zoro-in-action | AGI-3 world model | zero-dependency active inference agent over discrete POMDPs, no score |
| 580 | [Deduce, Don't Induce: A Lean-Verified Concept Library for ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794040984471), johndobby | program synthesis | Lean 4 verified 531-primitive library, 7/112 public eval |
| 581 | [Listening to the Game: a Hearing JEPA World Model for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/listening-to-the-game-a-hearing-jepa-world-model), Francois Patry | AGI-3 world model | from-scratch JEPA world model with gradient planner, public 0.16 |
| 582 | [Cheap Checks for ARC-AGI-2 Solvers](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794050927366), michael2026 | small model + TTT | revived TTT notebook 29.44, reranker penalises correct answers 13.8% |
| 583 | [Interaction-Only Learning of Action Semantics for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/interaction-only-learning-of-action-semantics-for), Nayananshu Garai | AGI-3 world model | interaction-only action semantics via blob segmentation, 0.00 to 0.06 |
| 584 | [Toward a Symbolic Solver for ARC Using Evolutionary Computation](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794056051373), Luca Favole | program synthesis | evolves parser, program and projector over graph representations |
| 585 | [Learning Rules, Not Answers: A Test-Time Adaptation Approach for AR](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794056984959), Neol sulaiman Kemoh Fofanah | off-topic | thin reflective essay on test-time adaptation, best 0.067 |
| 586 | [Budget, Rendering and Noise](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/budget-rendering-and-noise), Varstern 6037 | small model + TTT | TTT plus 27B program synthesis, separated cells, mean 40.5 |
| 587 | [Breaking Frontier Lock: Score Dilution, Certificate Gating & Operator Induction](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/breaking-frontier-lock-arc-agi-3), Yan Su | AGI-3 world model | certificate-gated world-model synthesis claims 183/183 public, hidden 24.62 |
| 588 | [Selection Is Solved, Generation Is Not, and the Leaderboard Can't Tell](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/selection-is-solved-generation-is-not-and-the-le), Abu Bakar | analysis | NVARC pipelines: selection solved, generation not, best 30.14 |
| 589 | [The ARC-AGI-3 Lottery: a testable model of LLM-agent scores under Kaggle compute](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-agi-3-lottery), Shreekumar Shah | analysis | five identical M2 submissions 26.21 to 33.37, SD 2.87 |
| 590 | [AARE: Adaptive Reasoning for Abstract Visual Transformation Discovery](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/aare-adaptive-reasoning-for-abstract-visual-trans), Shaik Jouzia Afreen H | program synthesis | modular candidate generation and verification framework, no score |
| 591 | [Hybrid Neuro-Symbolic Architecture for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794067470958), Aayush Bansal | small model + TTT | symbolic solver plus fine-tuned LM with TTT, initial 3.5% |
| 592 | [S-TRM: Event-Driven Sparse Recursive Reasoning with Leaky Delta Gating for ARC-A](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/s-trm-event-driven-sparse-recursive-reasoning-wit), umjunsick123 | from scratch | sparse event-driven TRM extension with leaky delta gating |
| 593 | [What Does a Harness Change Buy?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-does-a-harness-change-buy), skyman-wftw@hotmail.com | Flash-Next agent | predict, act, verify harness edits on M2, 27.67 |
| 594 | [(ARC-AGI-3) 8th Public Place Solution Writeup - Stuck? Restart!](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794070358037), Majkel | other agent | 8th public: value-based scheduling, restart levels after 135k tokens |
| 595 | [The Equipped Scientist](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-equipped-scientist), Tushar Sharma | hand-coded | model-free scientist agent solves 22 of 25 first levels, hidden 0.39 |
| 596 | [Neuro-Symbolic ARC: Core Knowledge DSL Synthesis via Test-Time Active Search](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neuro-symbolic-arc-core-knowledge-dsl-synthesis-v), Lokesh Agarwal | program synthesis | object-centric core-knowledge DSL with test-time active search, no score |
| 597 | [A Token-Matched Analysis of Offline LLM Agents on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/levels-solved-track-generated-tokens-in-offline-ll), Petro Zverkov | analysis | token-matched agents 27.65 versus 1.29, gap from throughput |
| 598 | [CORA: Learning What to Change Through Executable Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794074835876), Chimdi Walter | program synthesis | builds missing operators from failures, with NVARC 24.03% |
| 599 | [More completed levels and a lower ARC-AGI-3 score](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/more-completed-levels-and-a-lower-arc-agi-3-score), kimchikingdom | analysis | solved-level memory 29 versus 27 levels, lower mean score |
| 600 | [Graded Economy for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/graded-economy-for-arc-agi-2), Valeri Rhein | program synthesis | program search decides whether neural TTT runs, 27.64% |
| 601 | [Accuracy saturation and high-entropy churn in Tiny Recursive Models on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/accuracy-saturation-and-high-entropy-churn-in-trm), Dung Claire Tran | analysis | wrong TRM answers fixed by later steps only 0.34% |
| 602 | [Measuring the Noise Floor: Leaderboard Variance of LLM Agents on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/thing-thing), Ronit Agarwal | analysis | 48 submissions: SD 2.9 on AGI-3 versus 0.7 AGI-2 |
| 603 | [Where an LLM Agent Loses Its Points on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/where-an-llm-agent-loses-its-points-on-arc-agi-3), Ananta Verma | analysis | seventeen M2 harness variants within noise, 54 points lost unreached |
| 604 | [What You Cannot Measure](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-you-cannot-measure), Mehdi El Mouttaki | analysis | unmodified M2 copy 33.68 then 22.78 to 27.84 reruns |
| 605 | [Fit the Whale In: Compressing a 750B-Parameter Agent onto 4xL4 for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794102342077), Bushi Liu | DeepSeek agent | expert-pruned DeepSeek V4.1 Flash on 4xL4, public 81.81 |
| 606 | [Coverage Before Optimization](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/coverage-before-optimization), xiangqi zhang | analysis | coverage beats efficiency under RHAE, draws 27.04 to 32.50 |
| 607 | [Trillonset: Object-Aware Rule Induction for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794108691087), You know who i am | hand-coded | connected-component rule induction with primitive library, no score |
| 608 | [Trillonset: Object-Aware Rule Induction for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794111157719), You know who i am | hand-coded | duplicate object-aware rule induction writeup, no score |
| 609 | [Reusing Test-Time Training on ARC-AGI-2 Under a T4 Budget](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794111894771), LofiSu | small model + TTT | NVARC-lineage TTT on two T4 GPUs, public 8.75 |
| 610 | [Best-of-n Is Not Progress: Measurement and the Capability Wall in ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/best-of-n-is-not-progress-measurement-and-the-cap), Samuel Sundararaman | analysis | M2 patches best 30.62, what leaderboard can resolve |
| 611 | [PRO-LONG: Programmatic Memory Enables Long-Horizon Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/pro-long-programmatic-memory-enables-long-horizon) (1st prize), Alexis Fox | other agent | PRO-LONG: programmatic access to lossless interaction logs as memory |
| 612 | [Same Notebook, Rank 290 or 2,100: Run Noise and Identity Baselines on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794114425844), Ishan Karnick | analysis | 27B cascade after NVARC not separable, identical code SD 1.70 |
| 613 | [Reliable Execution of an Open ARC-AGI-3 Solver](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/reliable-execution-of-an-open-arc-agi-3-solver), RanJeet Gupta | Flash-Next agent | reliability safeguards on M2 Duck harness, 23.27 to 31.62 |
| 614 | [Neuro-Symbolic DSL Synthesis and Search Space Pruning for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neuro-symbolic-dsl-synthesis-and-search-space-prun), Sandhya | program synthesis | modular DSL with grid-invariant pruning, no score |
| 615 | [Trying to Lift a TTT ARC-AGI-2 Transducer: Where the ~30 Plateau Comes From](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794130744502), Lyubomir Klyambarski | analysis | NVARC 30 plateau from generation and recognition limits, 30.69 |
| 616 | [CHIMERA: Online Holographic Outcome Memory for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/chimera-online-holographic-outcome-memory-for-arc), Francisco Angulo de Lafuente | AGI-3 world model | training-free holographic outcome memory reranks explorer, 0.26 |
| 617 | [Being Told the Goal Is Not Enough: Where an LLM Agent Loses Points on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/being-told-the-goal-is-not-enough), Osama Abdelaal | analysis | 81.5% lost points unreached levels, true goal adds 6.9 |
| 618 | [Compute Buys Speed, Not Reach](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/compute-buys-speed-not-reach), Maher el Ouahabi | analysis | compute-to-score mechanism from logs, 33.61 at 620 tok/s |
| 619 | [Measure first: what moves an ARC-AGI-3 agent, and what only looks like it does](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/measure-first-what-moves-an-arc-agi-3-agent-and), Vignesh A | Flash-Next agent | M2 reliability guards plus 2.3 GPU-hour judge for changes |
| 620 | [When Can an Agent Act Without Thinking?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794142375064), YUTO KOJIMA | Flash-Next agent | replays executable traces of solved tasks without reasoning, 36.14 |
| 621 | [What we built for ARC-AGI-2, what it measured and what failed](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-we-built-for-arc-agi-2-what-it-measured-and), thwaitsusa2 | small model + TTT | public notebook variant 38.33, adding per-task TTT did not help |
| 622 | [Luck, Budget and Search: What an ARC-AGI-3 Leaderboard Score Measures](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/luck-budget-and-search-what-an-arc-agi-3-leaderb), Yi Yu | analysis | AGI-3 rerun SD 2.15 versus 10 Kaggle competitions, 32.11 |
| 623 | [Cartograph: Verified Executable World Models for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/cartograph-verified-world-models), Isien Eben | Flash-Next agent | Duck coding agent with replay-verified agent-written world model |
| 624 | [Less Repeated Work, Same Time Budget: Cache Test in a Reproduced ARC-AGI-3 Agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/less-repeated-work-same-time-budget-cache-test-i), Marco Paolo Perpetua | Flash-Next agent | M2 reproduction 28.72, state cache faster but 26.58 |
| 625 | [TARK: Five-Step Proof Calculus as Zero-Hallucination Judge for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794164691210), ismail minz | analysis | proposed five-step Indian-logic proof calculus as rule verifier |
| 626 | [Abundant Tokens, General Tools: Unlocking Small-Model Reasoning on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794166748883), Mark Barney | Flash-Next agent | quantized model with faster inference, 605 to 2,150 tok/s, 56.02 |
| 627 | [MatterWaveAI GRT-ARC-v2: Abstract Visual Reasoning from 114 KB to 1.5 MB](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/matterwaveai-grt-arc-v2-a-114-kb-pure-rotational), David Householter | from scratch | tiny rotational geometric transformers with test-time adaptation |
| 628 | [Programs, Explicit and Implicit: A Pruned Flash-Next for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/programs-explicit-and-implicit-a-pruned-flash-ne) (HM), Jack Cole | Flash-Next agent | Flash-Next pruned to 192 of 512 experts, RL-tuned, 50.83 |
| 629 | [A General AI Built Like a Brain](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/a-general-ai-built-like-a-brain), Ricardo Pulido R. | other agent | brain-inspired perception, planning and concept engine, scored 0.00 |
| 630 | [What Our ARC-AGI-3 Harness Changed, and What It Did Not](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794177332095), amosokello | Flash-Next agent | D' priority, solved-level memory and hard prompts, 33.95 |
| 631 | [Informed Active Inference: Code, Physics, and Math](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/informed-active-inference-code-physics-and-math), Akagha Chimgozirim | AGI-3 world model | LLM priors feed numerical active-inference controller, 31 level-ups |
| 632 | [Can We Reach AGI from LLMs?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/llm-to-agi), thành vũ65d@ | Flash-Next agent | GraphRuleRAG and stall governor on Duck harness, 25.17% RHAE |
| 633 | [State Retention and Evidence Audits for an ARC-AGI-3 Agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/auditing-harness-interventions-for-arc-agi-3), zhen931 | Flash-Next agent | state-retention repair keeps helpers after tool timeouts |
| 634 | [NeuroForge: Interactive Symbolic Learning and Generalization](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neuroforge-interactive-symbolic-learning-and-gene), AshishJD | analysis | synthetic interactive rule learning, not evaluated on ARC |
| 635 | [Exploring the Kaleidoscope Hypothesis](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/exploring-the-kaleidoscope-hypothesis), Len Yabloko | program synthesis | ARGA object graphs plus LLM extract reusable representations, no score |
| 636 | [Audit the Interface before the Solver in Interactive ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/audit-the-interface-before-the-solver-in-interacti), islet | Flash-Next agent | audit of Python-to-tool interface, two failures fixed, no gain |
| 637 | [Rules, Traces and Routing Statistics: Training and Calibration Data for Open Mod](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/rules-traces-and-routing-statistics-training-and), Hiểu Vy | small model + TTT | real-task fine-tuning lifts NVARC semi-private 28.96 to 33.06 |
| 638 | [Built Once, Used Where? Self-Written Tools Across ARC-AGI-3 Levels](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794190553623), Kefei Yan | Flash-Next agent | only 0.256 of self-written tools reused, public 32.81 |
| 639 | [Rollout at scale, then judge: turning 1B tokens of agent traces into a 4-bit ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794191757972), guoqin gu | Flash-Next agent | Flash-Next distilled to 384-expert INT4 on 1B self tokens |
| 640 | [Idle Compute in a Test-Time-Training ARC-AGI-2 Solver](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794192873942), AjPrem | small model + TTT | idle compute profiling, only pooled second run helps, 31.81 |
| 641 | [Tokens per Cleared Level](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/tokens-per-cleared-level), Saket Poswal | Flash-Next agent | tokens per cleared level bind Franzen agent, 29.72 |
| 642 | [Precision Is the Proof: A Verifier-First Symbolic Solver for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/precision-is-the-proof-a-verifier-first-symbolic), davidfox998 | program synthesis | mined rule catalog, 671 correct, 0 wrong on training |
| 643 | [Scaling Qwen 3.8 Flash-Next and Dots-3 Note to 1,100 tok/s on 4xL4](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/scaling-qwen-3-8-flash-next-and-dots-3-note-to-1), mp | Flash-Next agent | compressed Flash-Next with RL-tuned router, 75.69, 15th |
| 644 | [What Did This Interaction Teach? Experience vs. Optimizer Carryover in ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-did-this-interaction-teach-experience-vs-op), CruiseQY | AGI-3 world model | 2M next-frame model, one AdamW step per action, 0.25 |
| 645 | [Everything We Tried Stayed Between 22 and 30](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794200437525), longmao404 | small model + TTT | only two pooled half-cost TTT passes helped, 29.72 |
| 646 | [A Governed Band of Agents for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/a-governed-band-of-agents-for-arc-agi-2), Adeniji Elijah | small model + TTT | governed four-agent engineering team adopts two-pass NVARC, 30.97 |
| 647 | [OpenMorph, an Open-Source Library of Digital Organisms](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794209552226), Sébastien MATHIEU | AGI-3 world model | CPU digital-organism learners with hand rules, hidden 0.29 |
| 648 | [Room Is Speed: Running Flash-Next for ARC-AGI-2 on Four L4s](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794210111715), Miles | Flash-Next agent | Flash-Next on four L4s, KV cache limits throughput, 38.61 |
| 649 | [Task-Local Adaptation on Consumer Hardware: A Dual-Track Approach to ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/task-local-adaptation-on-consumer-hardware-a-dual), Moonlight | small model + TTT | SOAR-Qwen-7B synthesis plus QLoRA TTT on 2xT4, no score |
| 650 | [Neuro-Symbolic Program Synthesis with Test-Time Adaptation](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794210622419), MikaDo Nguyen | program synthesis | object perception plus typed DSL beam, unverified 74.2% claim |
| 651 | [arc-prize-2026-paper-track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794211479548), zhenyu | program synthesis | thin hybrid DSL, evolutionary search and CNN TTT, no results |
| 652 | [Pentimento: an ARC-AGI-3 agent reads what we tell it and plays much the same](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/pentimento-an-arc-agi-3-agent-reads-what-we-tell), Ryan Lu | Flash-Next agent | win-pin note and RESET fact on Flash-Next harness, 30.19 |
| 653 | [Test-Time Neuro-Symbolic Induction for Zero-Shot Visual Reasoning in ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/neuro-symbolic-arc-2026-paper-track), AlienUfoVn | program synthesis | Gemini 1.5 Pro writes graph DSL programs verified on pairs |
| 654 | [DAIGR: Disposal Authority Inference for Grid Reasoning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/daigr-disposal-authority-inference-for-grid-reason), Sue B | analysis | proposed records-management-inspired reasoning framework, no implementation |
| 655 | [The Next Useful Move: An 18-Stream ARC-AGI-3 Agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794216080164), OverfitOracle | Flash-Next agent | int3 expert-pruned Qwen agent, 18 streams per GPU, 38.95 |
| 656 | [Programmatic World Models with OPINE-World](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794216627897) (3rd prize), David Courtis | AGI-3 world model | OPINE-World: NL plus Python world models with CEGIS synthesis |
| 657 | [FractalAgent: Interpretable Program Composition for ARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/fractalagent-interpretable-program-composition-fo), prudhon sophie | program synthesis | deterministic structured-perception solver with typed synthesis, 0.00 |
| 658 | [ARC Prize 2026 - ARC-AGI-2 Algorithmic Logic](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-prize-2026-arc-agi-2-algorithmic-logic), Handsonlabs Software Academy | program synthesis | about 400 verified transformations plus learners and reranking |
| 659 | [Spend the Next Token Where Verification Cannot Reach](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/spend-the-next-token-where-verification-cannot-rea), hans | Flash-Next agent | verification-aware token budget lifts Flash-Next 22.92 to 73.89 |
| 660 | [Post-training and throughput optimization of Qwen3.8-Flash-Next for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794223587894), Richard Csaky | Flash-Next agent | 3-bit pruned Flash-Next with prune-and-heal distillation, 45.41 |
| 661 | [Auditing Token Accounting and Tool Dispatch in an ARC-AGI-3 Agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/auditing-token-accounting-and-tool-dispatch-in-an), Laurence Zhang | Flash-Next agent | token accounting and capped tool calls audit, 20.02 |
| 662 | [A Zero-Training Symbolic Baseline for ARC-AGI-2 and a Free Diagnostic](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/a-zero-training-symbolic-baseline-for-arc-agi-2-an), MostatabiZahra | program synthesis | 24 hand hypotheses with depth-2 composition, coder fallback zero |
| 663 | [ARC-AGI-3: Mitigating Exploration Collapse via Epistemic Graphs](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-agi-3-mitigating-exploration-collapse-via-epi), SWATI DUBEY | AGI-3 world model | transition-graph BFS to unexplored frontier, 25.9% more states |
| 664 | [Measure What Ran](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/measure-what-ran), José Luiz Luna-Xavier | small model + TTT | per-stage time budgets on NVARC TTT, public 29.31 |
| 665 | [fluid mosaic intelligence](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/fluid-mosaic-intelligence), Themba Ike | off-topic | off-topic membrane analogy for reasoning, no method |
| 666 | [Gemma 4 E4B SWE agent: no-LoRA baseline, then a 20-step LoRA smoke test](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/gemma-4-e4b-swe-agent-no-lora-baseline-then-a-20), huangjiawei | off-topic | off-topic Gemma software agent smoke test, not ARC |
| 667 | [Reproducible Coding-Agent Pipeline for ARC-AGI-3 on a Local Quantised LLM](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/reproducible-coding-agent-pipeline-for-arc-agi-3-o), Gaurav Kumar | Flash-Next agent | hardened 4-bit Duck harness with repeat-action guard, 28.33 |
| 668 | [Budget-Aware Test-Time Training for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/budget-aware-test-time-training-for-arc-agi-2), Gaurav Kumar | small model + TTT | NVARC TTT with cross-view early stopping, 29.44 |
| 669 | [Decorrelated Second Attempts under a Fixed Token Budget](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/decorrelated-second-attempts-under-a-fixed-token-b), mikelou1 | Flash-Next agent | unfine-tuned pruned Flash-Next sandbox agent, fresh second attempts, 70.28 |
| 670 | [Evaluating Claims, Not Just Systems](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/evaluating-claims-not-just-systems), Bhuwan2314 | analysis | claim-to-evidence audit of one research cycle, no solver |
| 671 | [What an ARC-AGI-3 score can and cannot tell you](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-an-arc-agi-3-score-can-and-cannot-tell-you), NapolianAdmin | Flash-Next agent | Franzen agent variance and minimum detectable effect, 27.67 |
| 672 | [Verify First, Then Learn: Why Rule Search Breaks on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/verify-first-then-learn-why-rule-search-breaks-o), Aahil nizar Momin | small model + TTT | 1,000 hand transforms plus 0.5B LoRA, rule search 0 of 167 |
| 673 | [From Correspondence to Causality: An Abstention-First Relational Architecture](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/from-correspondence-to-causality-an-abstention-fi), Aamir Kamal | analysis | proposed abstention-first relational architecture, prototype only |
| 674 | [From Difference to Knowledge](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/from-difference-to-knowledge), Japhet Honvo | small model + TTT | contrast-demo symbolic engine 110 of 1,000 training, zero eval |
| 675 | [Spend Tokens Where They Pay: Scheduling and Throughput for ARC-AGI-3 Agents](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/spend-tokens-where-they-pay-scheduling-and-throug), Thanh Nguyen | Flash-Next agent | Gittins-index game scheduler and pruning, mean 25.5 to 28.5 |
| 676 | [When Skills Go Unused in ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/when-skills-go-unused-in-arc-agi-3), Yodes94 | analysis | delayed-feedback fix solves twelve authored reflection puzzles |
| 677 | [What Carries Across Games?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-carries-across-games), Sum YEUNG | Flash-Next agent | lessons, helpers and LoRA failed, doubling time 27 to 46 |
| 678 | [Think less, act more: replaying the shortest verified solutions on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/think-less-act-more-replaying-the-shortest-verif), Cristiano Capone | small model + TTT | 27B tuned on shortest solutions, 19.6 of 72 held-out |
| 679 | [A Fragment of Kiafura on ARC-AGI-2: Why Static Memory Needs a Reasoner](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794248403534), Carmelo Fiorilla | hand-coded | frozen CPU memory of 100 training solutions, leaderboard 0.00 |
| 680 | [Verified-Answer Precision as the Acceptance Test for Speed and Quantization](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794249966890), FOYSAL | Flash-Next agent | Flash-Next tool agent 54.17, verified-answer precision acceptance test |
| 681 | [Better Eyes for an ARC-AGI-3 Agent: First Steps on the Perception Path](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/perception-path-arc-agi-3-better-eyes), Filip Strzałka | other agent | vision bridge lifts object boxes 29% to 82%, play 9.26 |
| 682 | [Did the agent get to play? A shared-GPU stress test on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/did-the-agent-get-to-play-a-shared-gpu-stress-tes), Sai Chaitanya Kilambi | Flash-Next agent | shared-GPU stress test of stream schedulers, 26.11 |
| 683 | [Probabilistic Compatibility](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794250928866), nafty | analysis | one-sentence Hammersley-Clifford pointer, no method |
| 684 | [The agent was never the gap](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794251998191), BeaconTwins | Flash-Next agent | unmodified M2 notebook 31.90, 28 harness edits never beat it |
| 685 | [What moves an ARC-AGI-3 agent](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-moves-an-arc-agi-3-agent), Julian Camilo Villa | Flash-Next agent | 25 tweaks lost in noise, 55% lost on unsolved levels |
| 686 | [Plan, simulate, check: learning an ARC-AGI-3 game's rules while playing it](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/plan-simulate-check-learning-an-arc-agi-3-game), Kameron Green | AGI-3 world model | Beta-probability rule facts with simulator planning, public 0.33 |
| 687 | [Atlantis Glass Sponge v2: Causal Affordances & Pearl Memory in ARC-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/atlantis-glass-sponge-v2), Roland Poulin | AGI-3 world model | causal affordance induction with negative-constraint memory, no score |
| 688 | [Efficient Long Context for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/efficient-long-context-for-arc-agi-3) (HM), Daniel Franzen | Flash-Next agent | 128K long context, Mamba retention and scheduler, 27.89 M2 winner |
| 689 | [Post-Training a 27B Model to 80.97 on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/post-training-a-27b-model-to-80-97-on-arc-agi-2), renxiaohan | RL agent | 27B with SFT, RL and rejection sampling, scored 80.97 |
| 690 | [Self-Assembling Text-Neuron Networks for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/self-assembling-text-neuron-networks-for-arc-agi-3), Savas Turkoglu | other agent | per-game DAG of text-neuron LLM calls, scored 0.00 |
| 691 | [Machinery for Automated In-Context Continual Learning Through Notes](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/improving-a-frozen-models-in-context-learning), cultured | Flash-Next agent | self-written notes continual learning, 179 experiments, twelve thousand notes |
| 692 | [Measuring Before Moving](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/measuring-before-moving), Julian Camilo Villa | small model + TTT | two NVARC bug fixes give 1.66 points, 3x less variance |
| 693 | [A Multi-Genius Neuro-Symbolic Approach to ARC via Positional Pruning and Self-Co](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/a-multi-genius-neuro-symbolic-approach-to-arc-via), Armin Catic | program synthesis | physical-axiom DSL with positional pruning and residual reflection |
| 694 | [What Interactive Learners Pay For](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-interactive-learners-pay-for), Tuhan Umeyir Agay | Flash-Next agent | saved functions preserved after timeouts, 30.35 versus 23.95 |
| 695 | [The Idea Gap: Why Open LLM Agents Fail New Environments](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-idea-gap-why-open-llm-agents-fail-new-env) (HM), Satyam Dwivedi | Flash-Next agent | telling the key idea lifts 48.96 to 66.06 |
| 696 | [The Draw Is Not the Measurement](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-draw-is-not-the-measurement), Madhvansh Atul Choksi | small model + TTT | NVARC plus support-gated reasoning LLM adds 7.8 tasks, 37.22 |
| 697 | [ARC AGI 3 - 11th Public LB Solution - Repeat less, Generate tokens](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-agi-3-11th-public-lb-solution-repeat-less), Dipam Chakraborty | Flash-Next agent | per-level notes and 1,450 to 1,650 tok/s, 11th public |
| 698 | [The Price Of Clarity](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-price-of-clarity), Mohamed Elsharkawy | hand-coded | human-style C++ symbolic solver, 302/1000 training, 7/120 eval |
| 699 | [GESTALT: Entropy-Gated Plasticity & Value Locking on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/gestalt-entropy-gated-plasticity), jero | from scratch | entropy-gated plasticity for TRM TTT, 1.67% pass@2 |
| 700 | [ARC-AGI Is an Experience Problem: Where Do You Get the Experience From?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-agi-is-an-experience-problem-where-do-you-get) (HM), Hazem Lashen | small model + TTT | 17,470 generated verified tasks distilled into Qwen3.5 9B, no TTT, 76.1 public and 74.58 private |
| 701 | [Safe, Narrow, and Below the Noise Floor](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/safe-narrow-and-below-the-noise-floor), netphantom17 | small model + TTT | invariant-based selection gains one of 157 outputs, 28.06 |
| 702 | [Tokens and Working Memory: What Limits an ARC-AGI-3 Agent on One GPU](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/tokens-and-working-memory-what-limits-an-arc-agi), dastin0359 | Flash-Next agent | 125B MoE agent 28 games per GPU, 31.98 |
| 703 | [Looped mdlARC: Autoregressive transformer trained from scratch w/o LLMs](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/looped-mdlarc-autoregressive-transformer-trained) (2nd prize), Mithil A Vakde | from scratch | Looped mdlARC 100M transformer trained only on ARC, 37.08 |
| 704 | [Candeleroj-ArcAGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/candeleroj-arcagi), CandeleroJ | analysis | excerpt frames agentic intelligence, method and score missing |
| 705 | [Cheap Tokens, Deep Episodes](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/cheap-tokens-deep-episodes), by | Flash-Next agent | INT4 Flash-Next REPL agent with KV-owner engine, 75.14 |
| 706 | [Object-Centric Perception for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/object-centric-perception-for-arc-agi-3), Luca Beridze | from scratch | 16M object-program frame describer, 86.5% objects tracked |

## References

Ranks and private scores come from the Kaggle leaderboards of the two scored tracks and from ARC Prize's results post; paper awards come from the same post and the winners thread.

**Competition**

- [ARC-AGI-2 competition](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2)
- [ARC-AGI-3 competition](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3)
- [Paper track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track)
- [Paper track overview](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/overview)
- [Paper track rules](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/rules)
- [ARC Prize 2026 results](https://arcprize.org/blog/arc-prize-2026-results-analysis)
- [Paper awards in the results post](https://arcprize.org/blog/arc-prize-2026-results-analysis#paper-awards)
- [Winners thread on X](https://x.com/arcprize/status/2128934871607214359)
- [ARC Prize competition page](https://arcprize.org/competitions/2026)
- [ARC Prize leaderboard](https://arcprize.org/leaderboard)
- [Milestone 1 announcement](https://arcprize.org/blog/arc-prize-2026-milestone-1)
- [Scoring methodology](https://docs.arcprize.org/methodology)

**Top-team writeups**

| Rank | Team | Writeup | Code | Paper / site |
| --- | --- | --- | --- | --- |
| AGI-2 1st | Fields Model | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-2nd-place-engineering-reasonin) | [code](https://github.com/ycchen-tw/ARC-Forge-2026) · [release repo](https://github.com/fieldsmodelorg/ARC-Forge) · [SGLang fork](https://github.com/ycchen-tw/sglang-arc-2026) | [paper](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/paper.pdf) · [training data](https://huggingface.co/datasets/fieldsmodelorg/arc-2026-training-data) |
| AGI-2 2nd | Tufa Labs | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/general-approaches-now-beat-domain-specific-tricks) | [code](https://github.com/Tufalabs/arc-prize-2026) | [supplement](https://tufalabs.github.io/arc-writeups/supplementary/overview.html) · [ARC-AGI-2 ablations](https://tufalabs.github.io/arc-writeups/supplementary/arc2_ablations/arc2_ablations.html) |
| AGI-2 3rd | I have an overfitting problem | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/qwen3-8-flash-next-agent-w-bad-luck) | [code](https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2) | none |
| AGI-2 4th | okiek | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solution-scaling-qwen-3-8-flash-next-and-dots-3) | [code](https://github.com/notnitsuj/arcagi2_flashnext_dots3) | none |
| AGI-2 5th | Majkel1337 | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/8th-public-place-solution-writeup) | none | none |
| AGI-2 6th | nvbanana | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-3rd-place-solution) | [code](https://github.com/darraghdog/nvbanana) | none |
| AGI-2 7th | _hans | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/spend-the-next-token-where-verification-cannot-rea) | none | [paper](https://github.com/sdmhans/arc-agi-2-flash-next-agent/blob/main/paper/paper.pdf) |
| AGI-2 8th | Ravi Teja Chilakala | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/public-7th-make-the-model-fit-multiply-the-attem) | [code](https://github.com/raviteja1c/arc-agi-2-2026-solution) | none |
| AGI-2 9th | S & M & N & S & Y | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/9th-public-lb-place-writeup) | none | none |
| AGI-2 10th | guoqin gu | [paper-track writeup](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794191757972) | none | none |
| AGI-3 1st | Tufa Labs | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks) | [Duck harness](https://github.com/Tufalabs/duck-harness) | [ARC-AGI-3 ablations](https://tufalabs.github.io/arc-writeups/supplementary/arc3_ablations/arc3_ablations.html) |
| AGI-3 2nd | Fields Model | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-2nd-place-solution) | none | [report](https://preprints.friederrrr.org/ARC_Prize_2026_Chen_Frieder.pdf) |
| AGI-3 3rd | NVARC3 | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-nvidia-team-solution) | none | none |
| AGI-3 4th | xz | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-4th) | [code](https://github.com/xz259/arc-prize-2026-solutions) | none |
| AGI-3 5th | Grigoriy Zatravkin & co | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t) | [code](https://github.com/gzatravkin/pathbreaker-arc-agi-3) | none |
| AGI-3 6th | the last dance | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-7-short-overview) | none | none |
| AGI-3 7th | Van-Phuc Huynh & Tran M Tien | none | none | none |
| AGI-3 8th | mtg | none | none | none |
| AGI-3 9th | All your GPU are belong to us | none | [notebook](https://www.kaggle.com/code/dipamc77/arc-agi-3-hsplay4-s55-mg5c-25g2p-10m) | none |
| AGI-3 10th | artificialagencylab.com | none | [repo and report](https://github.com/ricsinaruto/arc-agi-aal) | none |

**Other ARC-AGI-2 writeups**

- [ARC-AGI-2 11th: Domdolus Tolus](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/Domdolus-Tolus-Solution)
- [ARC-AGI-2 12th: rabbithole](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-6th-place-solution)
- [ARC-AGI-2 13th: Datatech Club](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/fit-the-whale-in-running-deepseek-v4-1-flash-on-4)
- [ARC-AGI-2 14th: tascj](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/14th-place-solution)
- [ARC-AGI-2 15th: ArcVN](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/no-post-training-pure-harness-inference-optimis)
- [ARC-AGI-2 18th: 復活の混テキスト](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/test-judge-retry-a-self-auditing-python-agent-f)
- [ARC-AGI-2 20th: V \| A \| M](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/deepseek-v4-1-flash)
- [ARC-AGI-2 22nd place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/twenty-days-no-training)
- [ARC-AGI-2 28th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-3-solutions-transfer-to-arc-2)
- [ARC-AGI-2 40th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/49th-place-writeup-engineering-qwen-fn-for-max-t)
- [ARC-AGI-2 46th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/61-25-without-training-a-model-48-repl-agents-on)
- [ARC-AGI-2 49th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/independent-sessions-arc-agi-2-4xl4)
- [ARC-AGI-2 63rd place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/60th-place-public-lb-solution)
- [ARC-AGI-2 70th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-mutants-programs-explicit-and-implicit-a-pr)
- [ARC-AGI-2 86th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/lb-86th-speed-for-tokens-qwen3-8-flash-next-on)
- [ARC-AGI-2 25th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-is-an-experience-problem-where-do-you-get)
- [ARC-AGI-2 30th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/80-97-with-a-27b-model-sft-rl-rsft-and-state-p)
- [ARC-AGI-2 104th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/looped-mdlarc-autoregressive-transformer-trained)
- [ARC-AGI-2 168th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/best-solution-trained-from-scratch)
- [ARC-AGI-2 135th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/missing-or-misranked)
- [ARC-AGI-2 144th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/half-cost-nvarc-ttt-qwen3-8-27b-verified-program)
- [ARC-AGI-2 152nd place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/152-silver-medal-solution-v13-progsynth-hybrid)
- [ARC-AGI-2 476th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/275th-place-public-lb-solution)
- [ARC-AGI-2 892nd place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/when-more-is-less-in-neuro-symbolic-test-time-reas)
- [ARC-AGI-2 935th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-ttt-rslora-solution)
- [ARC-AGI-2 1327th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/what-one-submission-a-day-can-learn-ablating-an-n)
- [ARC-AGI-2 1788th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-refinement-engine-for-arc-agi-2)
- [ARC-AGI-2 2076th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc2-candidate-coverage-two-pool-ttt-and-negativ)
- [ARC-AGI-2 2034th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/alexnot-a-pure-symbolic-arc-agi-2-program-inducto)
- [ARC-AGI-2 2309th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/cora-learning-what-to-change-through-executable-r)
- [ARC-AGI-2 2536th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/nvarc-plus-a-verified-first-hybrid-solver-for-arc)
- [ARC-AGI-2 394th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-baseline-you-cannot-measure-locally-contamina)
- [ARC-AGI-2 604th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-30-point-plateau-what-3627-arc-agi-2-scores)
- [ARC-AGI-2 2351st place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/out-of-reach-answer-coverage-in-test-time-trainin)
- [ARC-AGI-2 3524th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solving-for-the-rerun)
- [ARC-AGI-2 1799th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/where-test-time-training-stops-time-aware-nvarc-o)

**Other ARC-AGI-3 writeups**

- [ARC-AGI-3 11th: Team Turducken](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken)
- [ARC-AGI-3 20th: 復活の混テキスト](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/15th-public-tokens-are-progress-serving-enginee)
- [ARC-AGI-3 31st place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/more-tokens-from-public-nb-to-lb-161th-missed-4)
- [ARC-AGI-3 32nd place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/19th-public-lb-place-writeup)
- [ARC-AGI-3 38th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-41-cache-eviction-and-fp4-kv-cache)
- [ARC-AGI-3 46th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/46th-place-solution-fixing-the-plumbing-beat)
- [ARC-AGI-3 95th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/think-about-agi)
- [ARC-AGI-3 355th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-agent-d-slot-priority-engine-rerun-su)
- [ARC-AGI-3 726th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/avo-style-supervisor-and-memory-for-the-duck-harne)
- [ARC-AGI-3 1342nd place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-solution)
- [ARC-AGI-3 writeup: building an adaptive agent](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/building-an-adaptive-agent-for-interactive-reasoni)
- [ARC-AGI-3 writeup: safe guards, verified solvers](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/safe-guards-verified-solvers-arc-agi-3)
- [ARC-AGI-3 1623rd place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/ARCAID-ARC-AGI-Instructive-Datafication)
- [ARC-AGI-3 1768th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/solution-writeup-172rd-place-nov-3-2026)
- [ARC-AGI-3 2087th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/carrying-state-forward-on-arc-agi-3-with-and-with)
- [ARC-AGI-3 2125th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/33-39-and-a-bag-of-scars-maxreq-tests-the-0-00-t)
- [ARC-AGI-3 2362nd place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/recovery-task-progress-and-execution-evidence-in)
- [ARC-AGI-3 3638th place writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/lattice-law)

**Code and earlier work**

- [Michael Poluektov harness notebook](https://www.kaggle.com/code/michaelpoluektov/18th-place-harness)
- [Majkel1337 ARC-AGI-3 notebook](https://www.kaggle.com/code/majkel1337/arcagi3-submission)
- [Franzen Milestone 2 code](https://github.com/da-fr/arc-agi-3-solution)
- [V | A | M code](https://github.com/hav4ik/arcprize2026-arcagi2)
- [AlexNot plus NVARC notebook](https://www.kaggle.com/code/kittyhawkarc/alexnot-plus-nvarc)
- [Alexis Fox on ARC-AGI-3](https://blog.alexisfox.dev/arcagi3)
- [PRO-LONG repository](https://github.com/alexisfox7/PRO-LONG)
- [PRO-LONG runner.py](https://github.com/alexisfox7/PRO-LONG/blob/d87233c9128d7b9dc5d780e83b4aeb8377dd8805/research/arc-agi-3/prolong_agent/environment/runner.py#L503-L520)
- [mdlARC Kaggle submissions notes](https://github.com/mvakde/mdlARC/blob/28ab7ed20135e9f095e597457d116531c1177593/kaggle_submissions/README.md)
- [mdlARC README](https://github.com/mvakde/mdlARC/blob/28ab7ed20135e9f095e597457d116531c1177593/README.md)
- [mdlARC specs](https://github.com/mvakde/mdlARC/blob/28ab7ed20135e9f095e597457d116531c1177593/specs/README.md)
- [mdlARC repository](https://github.com/mvakde/mdlARC)
- [mdlARC tinytransformer.py](https://github.com/mvakde/mdlARC/blob/28ab7ed20135e9f095e597457d116531c1177593/src/tinytransformer.py#L1367-L1376)
- [opine-world repository](https://github.com/david-courtis/opine-world)
- [OPINE-World validation notebook](https://www.kaggle.com/code/davidcourtis/opine-full-world-128k-validation)
- [Franzen Milestone 2 writeup](https://www.kaggle.com/writeups/dfranzen/arc-agi-3-milestone-2)
- [Franzen Milestone 2 notebook](https://www.kaggle.com/code/dfranzen/arc-agi-3-milestone-2-solution?scriptVersionId=354090904)
- [arc-agi-3-solution priority_scheduler.py](https://github.com/da-fr/arc-agi-3-solution/blob/10882e332d883af3e61616df8c8a17d03a328a75/ARC3-Inference/inference/agent/priority_scheduler.py#L97-L126)
- [arc-prize-2026 DECISION_RULES_ARC3.md](https://github.com/maestrosatyam/arc-prize-2026/blob/v1.0/DECISION_RULES_ARC3.md)
- [arc-prize-2026 repository](https://github.com/maestrosatyam/arc-prize-2026)
- [arc-prize-2026 arc3_recovery_prepare.py](https://github.com/maestrosatyam/arc-prize-2026/blob/v1.0/scripts/arc3_recovery_prepare.py#L96-L212)
- [WARC repository](https://github.com/third-intelligence/WARC)
- [WARC weights](https://huggingface.co/third-intelligence/WARC)
- [MechEval dataset](https://huggingface.co/datasets/third-intelligence/MechEval)
- [WARC final_ttt.py](https://github.com/third-intelligence/WARC/blob/075424f7ce6a38385e8d98c94764193c7b62982b/agent/warc_model/final_ttt.py#L77-L106)
- [arc2026 repository](https://github.com/jcole75/arc2026)
- [arc2026 make_reap_masks.py](https://github.com/jcole75/arc2026/blob/83ceb03eb7182d6e006b0d68769d2321eb23d988/flashnext_vllm/arc2vllm/make_reap_masks.py#L44-L59)
- [arc-agi-experience repository](https://github.com/hl3372/arc-agi-experience)
- [Lashen task bank](https://huggingface.co/datasets/hl3372/arc-agi-task-bank)
- [Lashen solver traces](https://huggingface.co/datasets/hl3372/arc-agi-bank-solver-traces)
- [arc-agi-experience gate.py](https://github.com/hl3372/arc-agi-experience/blob/a626596830d263fa4e3db2bdee16ed017598ad6b/generator/arcgen/batch/gate.py)
- [alexnot repository](https://github.com/ncase/alexnot)
- [alexnot score_transform.py](https://github.com/ncase/alexnot/blob/1dbeaf46a882b031f54f1c93ab7e24e07d47ba98/arc/alexnot/transform/score_transform.py#L203-L224)
- [arc-prize-2026 knobs.py](https://github.com/Tufalabs/arc-prize-2026/blob/19a186b0b2cb285e653ab7c8167aa7ec2a993644/arc2/packages/sweeper/src/sweeper/knobs.py#L215-L228)
- [ARC-Forge-2026 run_arc2_seq.py](https://github.com/ycchen-tw/ARC-Forge-2026/blob/307a50ac9112dbdac0c7ac1e27d3d26df4f4f388/agi2/work/arc_code/arc2/run_arc2_seq.py#L862-L886)
- [Duck Milestone 1 thread](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/717133)
- [Franzen repo writeup](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md)

**Papers**

- [PRO-LONG PDF (Fox et al., 2026)](https://arxiv.org/pdf/2607.20064)
- [Looped mdlARC (Vakde, 2026)](https://mvakde.github.io/blog/looped-mdlarc/)
- [OPINE-World PDF (Courtis et al., 2026)](https://arxiv.org/pdf/2607.01531)
- [PRO-LONG (Fox et al., 2026)](https://arxiv.org/abs/2607.20064)
- [WorldCoder (Tang et al., 2024)](https://arxiv.org/abs/2402.12275)
- [OPINE-World (Courtis et al., 2026)](https://arxiv.org/abs/2607.01531)
- [The Idea Gap (2026)](https://github.com/maestrosatyam/arc-prize-2026/blob/v1.0/papers/the-idea-gap.pdf)
- [WARC paper (Onoda et al., 2026)](https://storage.googleapis.com/kaggle-forum-message-attachments/3539657/54284/WARC_paper_track_2026.pdf)
- [WARC preprint (Onoda et al., 2026)](https://arxiv.org/abs/2611.12324)
- [VARC (2025)](https://arxiv.org/abs/2511.14761)
- [WARC preprint, version 3](https://arxiv.org/abs/2611.12324v3)
- [WARC preprint PDF, version 3](https://arxiv.org/pdf/2611.12324v3)
- [REAP expert pruning (2025)](https://arxiv.org/abs/2510.13999)
- [ARC-AGI Is an Experience Problem (Lashen, 2026)](https://storage.googleapis.com/kaggle-forum-message-attachments/3552571/54492/arc-experience-HazemLashen.pdf)
- [AlexNot (Case and Danger, 2026)](https://storage.googleapis.com/kaggle-forum-message-attachments/3548458/54461/AlexNot2026.pdf)
- [Tufa harness comparisons](https://tufalabs.github.io/arc-writeups/supplementary/harness_comparisons/harness_comparisons.html)
- [Tufa RL training supplement](https://tufalabs.github.io/arc-writeups/supplementary/rl_training/rl_training.html)

**Paper-track writeups cited above**

- [Looped mdlARC](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/looped-mdlarc-autoregressive-transformer-trained)
- [Efficient Long Context for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/efficient-long-context-for-arc-agi-3)
- [The Idea Gap](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-idea-gap-why-open-llm-agents-fail-new-env)
- [Programs, Explicit and Implicit](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/programs-explicit-and-implicit-a-pruned-flash-ne)
- [ARC-AGI Is an Experience Problem](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc-agi-is-an-experience-problem-where-do-you-get)
- [AlexNot](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/13-on-arc-agi-2-public-eval-at-0-00001-per-task)
- [General approaches now beat domain-specific tricks](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/general-approaches-now-beat-domain-specific-tricks)
- [Engineering Reasoning Agents for ARC-AGI-2 and ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793907209013)
- [The Learner Is Solved; The Language Is Not](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1789220609481)
- [Fitting Is Not Solving](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/fitting-is-not-solving-where-verified-program-sea)
- [Teaching a 7B Coder to Write ARC-AGI-2 Programs](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/teaching-a-7b-coder-to-write-arc-agi-2-programs)
- [Precision Is the Proof](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/precision-is-the-proof-a-verifier-first-symbolic)
- [Deduce, Don't Induce](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794040984471)
- [ARC Prize 2026 ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793715616321)
- [Spend the Next Token Where Verification Cannot Reach](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/spend-the-next-token-where-verification-cannot-rea)
- [Let the model tell you where the compute goes](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/let-the-model-tell-you-where-the-compute-goes)
- [Thinking Is the Scarce Resource](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/thinking-is-the-scarce-resource)
- [Rule discovery, not search, limits a small model on ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/rule-discovery-small-model-arc-agi-3)
- [Recovering the public-private correlation without private labels](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/recovering-the-publicprivate-correlation-without)
- [Verified Is Not Correct](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/verified-is-not-correct)
- [What should an agent carry from one level to the next?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-should-an-agent-carry-from-one-level-to-the-n)
- [Keeping the Trainer, Removing the Update](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793987217832)
- [How Do We Know an ARC Solution Is Right?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/how-do-we-know-an-arc-solution-is-right)
- [Rehearse what you ship](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/rehearse-what-you-ship-where-the-points-go-in-a-t)
- [Split the Budget, Not the Votes](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/split-the-budget-not-the-votes)
- [When Test-Time Training Silently Stops Learning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/when-test-time-training-silently-stops-learning)
- [Variance Before Method](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/variance-before-method)
- [Probe Before You Prompt](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/probe-before-you-prompt-scripted-mechanic-discove)
- [What does it cost to learn an unknown game?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/what-does-it-cost-to-learn-an-unknown-game)
- [Simplicity Wins](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1791446759545)
- [Reasoning Mind without Gradients that Continually Learns and Adapts](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793775317081)
- [Affordance Is All You Need](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/affordance-is-all-you-need)
- [Executable World Models for ARC-AGI-3 in the Era of Coding Agents](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/executable-world-models-for-arc-agi-3-in-the-era-o)
- [Modality-Driven Search with Holistic Trace Judging for ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/modality-driven-search-with-holistic-trace-judging)
- [Tokens Are Progress](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793937077113)
- [Can Environment-Agnostic Agents Solve ARC-AGI-3 from Warped and Noisy Images?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/can-environment-agnostic-agents-solve-arc-agi-3-fr)
- [Search is not the bottleneck](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/search-is-not-the-bottleneck-what-a-frames-only-a)
- [I Wired a Whole Fly Brain into ARC-AGI-3. It Lost All Season, Then Won One Back.](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/flygi-connectome-attribution-audit)
- [The Equipped Scientist](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/the-equipped-scientist)
- [BFS-First](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/bfs-first-genuine-live-search-for-arc-agi-3)
- [ARC 2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793986007418)
- [TDP-Reasoner](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793359216560)
- [Mitigating Shortcut Learning through Change-Aware Losses for ARC-AGI](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1793628867286)
- [Learning Within One Game](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/learning-within-one-game-dqn-and-ppo-on-arc-agi-3)
- [Online Reinforcement Learning for ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/online-reinforcement-learning-for-arc-agi-3-a-mat)
- [PPO vs DQN for Online ARC-AGI-3 Learning](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/ppo-vs-dqn-for-online-arc-agi-3-learning)
- [Post-Training a 27B Model to 80.97 on ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/post-training-a-27b-model-to-80-97-on-arc-agi-2)
- [From DSL Search to Agents](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/arc2-dsl-to-agents)
- [Fit the Whale In](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794102342077)
- [PRO-LONG](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/pro-long-programmatic-memory-enables-long-horizon)
- [Programmatic World Models with OPINE-World](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1794216627897)
- [How Many Exposures Does a World Model Need?](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/new-writeup-1792140364001)

Every other paper-track writeup is linked from the appendix table.

**Related posts on this blog**

- [ARC Prize 2024](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2024-solutions)
- [ARC Prize 2025](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions)
- [Kaggle LLM competitions playbook](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-playbook)
- [Fitting big models in small GPUs](/blog/machine-learning/learn-from-kaggle/kaggle-llm-fitting-big-models-in-small-gpus)
- [Test-time compute playbook](/blog/machine-learning/learn-from-kaggle/kaggle-llm-test-time-compute-playbook)
- [Speculative decoding](/blog/machine-learning/speculative-decoding/speculative-decoding-core-idea-draft-and-verify)
- [ARC Prize 2026 ARC-AGI-2 deep-dive](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-2-2026-solutions)
- [ARC Prize 2026 ARC-AGI-3 deep-dive](/blog/machine-learning/learn-from-kaggle/kaggle-arc-agi-3-2026-solutions)
- [Metric exploits and shake-ups](/blog/machine-learning/learn-from-kaggle/kaggle-llm-metric-exploits-and-shake-ups)
