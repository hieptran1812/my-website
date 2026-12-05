---
title: "ARC Prize 2026: how ARC-AGI-2 went from 24% to 91% in a year, and what won ARC-AGI-3"
date: "2026-12-05"
publishDate: "2026-12-05"
description: "Three Kaggle competitions, one open model. Every top-10 writeup of ARC Prize 2026 taken apart: the coding agents, the 2-bit to 4-bit model surgery that fit a frontier MoE on four L4s, the game agents that write their own emulators, plus every other scored-track writeup and every paper award in a sentence each."
tags: ["kaggle", "llm", "learn-from-kaggle", "competition", "arc-prize", "arc-agi", "coding-agents", "quantization", "expert-pruning", "speculative-decoding", "agents", "abstract-reasoning"]
category: "machine-learning"
subcategory: "Learn from Kaggle"
author: "Hiep Tran"
featured: true
readTime: 25
---

> **TL;DR.** ARC Prize 2026 ran three Kaggle competitions: ARC-AGI-2 (the 2025 grid puzzles again, four L4 GPUs, 12 hours), ARC-AGI-3 (turn-based games with no instructions, one RTX PRO 6000, 9 hours) and a paper track. The winning ARC-AGI-2 score went from 24.03% in 2025 to **91.25%** (Yi-Chia Chen @ Fields Model), and four teams crossed the 85% Grand Prize line. Tufa Labs won ARC-AGI-3 with **72.56%**; the 100% prize stayed unclaimed. Nearly every top team ran one open model, Qwen3.8-Flash-Next, as a Python coding agent. **Decisive lever: model fit plus test-time compute.** Winners cut a huge mixture-of-experts model until it fit, then served it fast enough to spend more tokens per task. **The one lesson:** once a strong general model exists, the contest becomes tokens per hour, and the harness should get out of its way.

![Winning private scores across three ARC Prize years: ARC-AGI-2 went from 24.03 in 2025 to 91.25 in 2026, with the 3rd and 10th places following](/imgs/blogs/kaggle-arc-prize-2026-solutions-3.webp)

The chart above is the mental model for this post. In [ARC Prize 2024](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2024-solutions) the ARChitects won ARC-AGI-1 with 53.5% by fine-tuning a small model on each puzzle at test time. In [ARC Prize 2025](/blog/machine-learning/learn-from-kaggle/kaggle-arc-prize-2025-solutions) the harder ARC-AGI-2 cut the winning score to 24.03%, and the podium was the three teams that pretrained their own model on synthetic puzzles. In 2026 the same benchmark on the same compute was won at 91.25%, and 10th place scored 82.36%, more than three times last year's winner. Test-time training appears in one of fifteen top-20 ARC-AGI-2 writeups. The [series playbook](/blog/machine-learning/learn-from-kaggle/kaggle-llm-competitions-playbook) predicted last year's recipe would be the floor; it was not even on the board.

**Coverage.** I found 64 solution writeups on the two scored tracks and 705 paper-track writeups. All 64 are covered: the top 10 of each track in depth, everyone else in one sentence. The 11 papers ARC Prize recognised get a sentence each; the other 694 papers are summarised by approach family in section 9.

## 1. The task in 60 seconds

![An illustrative toy ARC-AGI-2 task: two demonstration pairs, a test input, and two attempts where only an exact grid scores, with the 4x L4, 12-hour budget card](/imgs/blogs/kaggle-arc-prize-2026-solutions-1.webp)

**ARC-AGI-2** is unchanged from 2025: a few input and output grids (up to 30 by 30, 10 colours), one or more test inputs, and you produce each test output exactly in at most two attempts. Four L4 GPUs (96 GB), 12 hours, no internet, one submission a day; about 240 hidden tasks, 120 on the private board. The figure's rule is an illustrative toy.

![An illustrative toy ARC-AGI-3 game: three frames of a grid world, the actions taken, and the per-level efficiency score worked for three agents against a 20-action human](/imgs/blogs/kaggle-arc-prize-2026-solutions-2.webp)

**ARC-AGI-3** is new on Kaggle. The agent receives frames of a hand-made game (a grid up to 64 by 64, 16 colours) and sends one of seven actions, including a click at coordinates. Nobody says what the actions do or what winning means. 110 hidden games with several levels each run within 9 hours on one RTX PRO 6000 (96 GB). Reasoning tokens are free for the score but burn the clock.

The **paper track** asked for a 1,500-word writeup documenting an entry to either track. ARC Prize counted 708 submissions, up from 90.

Money: ARC-AGI-2 paid USD 75k down to 15k for places 1 to 8, a USD 275k Grand Prize for the best open-sourced entry above 85%, and a USD 150k pool shared by every team above 85%. ARC-AGI-3 paid USD 40k, 15k, 10k, 5k and 5k plus USD 75k across two open-source milestones; its USD 700k prize for 100% went unclaimed. Subtracting score prizes from the listed totals, the 85% pool split USD 77.5k, 27.5k, 22.5k and 22.5k, which sums to 150k. Fields Model's listed prizes (USD 427,500 + 15,000 + 2,500) total USD 445,000; ARC Prize says "roughly $450,000."

## 2. The metrics, with worked toy scores

ARC-AGI-2 keeps the 2025 rule: a test output counts only on an exact match by either attempt, and a task scores the fraction of its test outputs solved:

$$
\text{score} = \frac{100}{T}\sum_{t=1}^{T}\frac{1}{K_t}\sum_{k=1}^{K_t}\mathbb{1}\left[\hat{y}^{(1)}_{t,k} = y_{t,k} \;\lor\; \hat{y}^{(2)}_{t,k} = y_{t,k}\right]
$$

$T$ is the number of tasks, $K_t$ the test outputs in task $t$. One private task is about 0.83 points, so ranks 5 to 10 (83.61 down to 82.36) sit within two tasks.

ARC-AGI-3 scores efficiency. With $h$ the human baseline actions for a level and $a$ the agent's:

$$
s_{\text{level}} = \min\left(115,\; 100\left(\frac{h}{a}\right)^{2}\right)
$$

An uncleared level scores 0, levels are weighted by index, and a game caps at 100. Twice a human's actions earns a quarter of the credit:

```python
# Illustrative toy, not any team's code: ARC-AGI-3 style efficiency scoring.
# Per level: min(115, 100 * (human_actions / agent_actions)^2); an unsolved level scores 0.
# Game: levels weighted by their index (later levels count more), capped at 100.

def level_score(human_actions, agent_actions):
    if agent_actions is None:          # level never cleared
        return 0.0
    return min(115.0, 100.0 * (human_actions / agent_actions) ** 2)

def game_score(human, agent):
    weights = range(1, len(human) + 1)
    total = sum(w * level_score(h, a) for w, h, a in zip(weights, human, agent))
    return min(100.0, total / sum(weights))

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

The 2025 podium pretrained small specialists because reasoning models and code generation were "too slow" for the Kaggle box (CPMP of NVARC). In 2026 open mixture-of-experts models got good enough at writing and checking Python that, compressed hard, they fit. In mid-October Anil Thomas noticed a flood of 55+ public scores and suspected a Python-REPL harness around a new Qwen model. By the deadline, 12 of 15 top-20 ARC-AGI-2 writeups and all 8 ARC-AGI-3 writeups shipped Qwen3.8-Flash-Next, a hybrid MoE with 512 routed experts per layer, linear-attention layers and a very large n-gram embedding table.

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
| 10 | guoqin gu | 82.36 | 12 (76.39) | ? | none |
| 11 | Domdolus Tolus | 81.94 | 4 (83.47) | 2-bit experts, images only | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/Domdolus-Tolus-Solution) |
| 12 | rabbithole | 81.81 | 6 (81.39) | Distilled 27B + RLAIF | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-6th-place-solution) |
| 13 | Datatech Club | 81.39 | 5 (81.81) | DeepSeek at 2.54 bits | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/fit-the-whale-in-running-deepseek-v4-1-flash-on-4) |
| 14 | tascj | 81.11 | 11 (76.81) | ? | none |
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
| 2 | Yi-Chia Chen @ Fields Model | 71.16 | 1 (75.56) | Codex workspace agent | [report](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/paper.pdf) |
| 3 | NVARC3 | 59.30 | 3 (60.95) | Exact speedups, distilled model | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-nvidia-team-solution) |
| 4 | xz | 56.68 | 4 (58.59) | 4-bit codebook KV, eviction | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-4th) |
| 5 | Grigoriy Zatravkin & co | 55.67 | 6 (54.55) | Live 400 to 512 expert switch | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t) |
| 6 | the last dance | 54.27 | 7 (54.52) | Priority seats, oracle test | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-7-short-overview) |
| 7 | Van-Phuc Huynh & Tran M Tien | 53.99 | 9 (53.12) | ? | none |
| 8 | mtg | 53.22 | 12 (50.37) | ? | none |
| 9 | All your GPU are belong to us | 53.21 | 11 (51.03) | ? | none |
| 10 | artificialagencylab.com | 53.01 | 16 (45.41) | ? | none (ARC-AGI-2 one below) |
| 11 | Team Turducken | 51.92 | 5 (56.02) | Notes memory +8.8 | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken) |
| 12 | Michael Poluektov | 50.69 | 18 (43.88) | ? | none |
| 13 | tascj | 50.35 | 29 (39.88) | ? | none |
| 14 | Majkel1337 | 50.05 | 8 (53.96) | ? | none |
| 15 | Md Boktiar Mahbub Murad | 48.66 | 13 (47.29) | ? (Milestone 1 3rd) | none |
| 16 | 15세 인생 최대의 점수 끌어치기 | 48.63 | 23 (41.38) | ? | none |
| 17 | yktori | 48.08 | 10 (51.04) | ? | none |
| 18 | The ARChitects | 47.23 | 14 (47.19) | ? (Franzen's public agent) | none |
| 19 | ARCane | 46.77 | 31 (39.32) | ? | none |
| 20 | 復活の混テキスト | 46.36 | 15 (46.82) | Post-WIN banking | [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/15th-public-tokens-are-progress-serving-enginee) |

## 5. The top-20 landscape

![Technique matrix for the 15 ARC-AGI-2 top-20 writeups: all 15 used a Python coding agent checked on train pairs, 12 used Qwen3.8-Flash-Next, 14 ran weights at 4 bits or lower, 1 used test-time training](/imgs/blogs/kaggle-arc-prize-2026-solutions-4.webp)

**Table stakes.** All 15 ARC-AGI-2 writeups run a Python coding agent whose program must reproduce every training pair before its answer is trusted. Twelve ship Flash-Next, two cut DeepSeek-V4.1-Flash to 2 to 3 bits, two keep Qwen3.8-27B. Fourteen run weights at 4 bits or lower, 13 prune experts, 10 use [speculative decoding](/blog/machine-learning/speculative-decoding/speculative-decoding-core-idea-draft-and-verify), and almost all park KV cache in host RAM. Five shipped trained solver weights; one used test-time training.

**What separated the top 4.** Not a secret technique. Fields spent tokens on two independent interpretations plus a refiner, Tufa on up to ten bare passes, rank 3 on a lean training-free agent, okiek on raw speed. They share throughput and independent attempts. Below them, run-to-run noise of 2 to 3 points dominates: rank 11 resubmitted its final notebook five times and read 83.47, 72.36, 74.58, 79.19 and 78.06 public.

**Contradictions.** Distilling the compressed model toward its full-precision self helped ranks 1 and 13; distilling other models hurt ranks 2, 4 and 18. Speculative decoding was Tufa's biggest ARC-AGI-3 speedup and was dropped by ranks 9, 18 and 20 for its KV cost.

## 6. ARC-AGI-2: the top 10, solution by solution

### Rank 1: Yi-Chia Chen @ Fields Model (91.25)

![Fields Model's pipeline for one task: two independent solvers write and test programs in separate workspaces, a refiner inspects both and writes the two attempts](/imgs/blogs/kaggle-arc-prize-2026-solutions-5.webp)

**What.** Per task, two Codex-based solvers in separate workspaces see the grids as numbers and images and write and test Python programs (200k generated tokens each). A refiner then opens both workspaces, can run and edit either program, and may write grids directly. Their summary: "spend computation on different initial interpretations and then let another agent inspect concrete work."

**Why it works on ARC.** Failures are usually a wrong reading of the rule, not a bug. Two independent readings double the chance one is right, and a refiner holding two concrete programs can tell which generalises. Paired local ablations: the second solver added 6.11 points, the refiner 4.58, a third candidate nothing at 37% more tokens.

**How it fit.** Flash-Next pruned from 512 to 320 experts per layer with a saliency score computed on ARC agent trajectories, INT3 experts with FP8 activations, then distilled back toward the FP8 original on its own trajectories (local pass@1 81.63 to 85.00). A forked SGLang ran 128 sessions at about 1,240 tok/s with an 8-layer drafter accepting about 3.1 tokens per step. RL lowered pass@1 by 3.8 points on 513 held-out tasks; the best submission did not use it.

### Rank 2: Tufa Labs (90.00)

![Tufa Labs' ARC-AGI-2 ablations: text-only input cost 6.2 points and halving context cost 4.7, while file tools, the check function and the audit turn were within noise](/imgs/blogs/kaggle-arc-prize-2026-solutions-6.webp)

Tufa's title is the thesis of the year: "General approaches now beat domain-specific tricks." Their duck harness is a Python REPL holding `train_in`, `train_out` and `test_in`, grids also as images, file tools, an optional `check(fn)` and an audit turn. Each pass returns up to two grids; up to ten fresh passes run per task as time allows, and grids are ranked by how many passes returned them. The model is untrained Flash-Next (NVFP4, 307 experts) at about 900 tok/s.

The method is the lesson: randomized sweeps that simulated full 12-hour runs on B200s, analysed with regression. Most features turned out to be noise; what mattered was what the model sees (text only: -6.2) and keeping its reasoning (halving context: -4.7). RL, the bulk of their effort, gave nothing on Flash-Next.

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

The only top-10 team that kept last year's recipe, from CPMP of NVARC with Darragh. A Qwen3.8-27B is fine-tuned to output grids directly from about 6M verified synthetic puzzles: Gemini turns pages of puzzle books from 1588 to 1949 into specs, and an agentic GPT-OSS-120B writes input generators plus three independent output programs that must agree. At test time each puzzle gets its own LoRA fine-tune on its demos, worth roughly 20 to 25 points, then 16 augmented views times 3 samples give 48 grids, mapped back and voted: 81.39 public. Flash-Next then reruns the 20% of outputs with the fewest votes and may only overwrite with a verified answer the 27B also proposed: 83.89. "Direct grid prediction and program search solve partly different tasks."

### Ranks 7 and 8: _hans (83.47) and Ravi Teja Chilakala (83.19)

![Two teams, one finding: a program accepted early is usually right, one accepted after 80k to 96k tokens usually is not](/imgs/blogs/kaggle-arc-prize-2026-solutions-11.webp)

**_hans** (23rd public) found 60 of 71 lost test inputs were "train-consistent wrong": the program fit every demo and failed the test. A first train-passing program found within 10k tokens was right about 90% of the time; after 80k, 17 to 29%. So the budget goes where verification cannot reach: 86k tokens per task, doubted tasks raised to 160k to 192k, and a fresh second chain whose first train-passing program becomes attempt 2. Two independent runs scored 93.2 offline versus 80.6 for one. Same-conversation critics "never helped."

**Ravi Teja** saw 26 of 28 programs accepted before 32k tokens were right, against 1 of 8 after 96k: "How late a program is accepted says how far to trust it." Up to four attempts per task, extra attempts aimed first at tasks with no program, then at late acceptances; an 8-bit all-reduce summed by CPU threads raised concurrency from 12 to 64.

### Rank 9: S & M & N & S & Y (82.50)

![Evidence from four teams that a fresh, independent second attempt beats a same-session review or a second attempt that sees the first](/imgs/blogs/kaggle-arc-prize-2026-solutions-12.webp)

Two independently developed harnesses, one per pass, so attempt 2 does not share attempt 1's blind spots. Pass 1 shows grids as PNGs with a train check at high effort; pass 2 shows text at medium effort without one. Grids both agree on rank first. The model keeps half its experts at 3 bits with an INT4 KV cache, about 700 tok/s, speculative decoding off. The figure collects the same finding from four other teams.

### Rank 10: guoqin gu (82.36)

No writeup found; method unknown.

## 7. ARC-AGI-3: the top 10, solution by solution

![Technique matrix for the 8 ARC-AGI-3 writeups: all 8 used Qwen3.8-Flash-Next with images and drafters tuned on their own games, 7 used the Tufa duck lineage, 4 gave the agent world-model support](/imgs/blogs/kaggle-arc-prize-2026-solutions-13.webp)

All eight writeups use one model, and seven inherit one harness: Tufa's Duck, which won Milestone 1 at about 1.2%, passed on through Daniel Franzen's public Milestone-2 notebook. The track was an open-source relay.

### Rank 1: Tufa Labs (72.56)

![Tufa Labs' seal agent on one game: it writes world_model.py, tests predictions against real frames, searches with BFS, then spends actions](/imgs/blogs/kaggle-arc-prize-2026-solutions-14.webp)

The "seal" harness gives the agent a Python REPL, the board as an image, a frame `history`, and frame differences as exact Python code. The new piece is an optional `world_model.py` (`initial_state`, `do_move`, `render`): once written, `test_world_model()` halts a move batch at the first misprediction, and an automatic BFS hunts for winning or unknown states before a real action is spent. ARC Prize's summary: an agent that "could write its own emulator and try out a plan before spending a move." Used on about half the games; mandatory cost 3.5 points, absent cost 2.7. Serving: 205 experts per layer on average with distillation repair, INT4 KV after a Hadamard rotation, a drafter tuned on game traces (the largest single step, +18.0), up to 80 games at about 3,200 tok/s.

### Rank 2: Yi-Chia Chen @ Fields Model (71.16)

![Fields Model on ARC-AGI-3: the duck harness leads at 150k tokens per game, the Codex workspace agent leads at 800k](/imgs/blogs/kaggle-arc-prize-2026-solutions-15.webp)

First on public, second on private, and the one top team without the duck. A patched Codex CLI works in a directory: the board as hex digits plus a 640 px image, a click report, and files it maintains (`notes.md`, `lib/`, one document per cleared level). Their measurement explains the bet: at 150k tokens per game the duck scored 36.1 and Codex about 21 to 23; at 800k Codex reached 64.69 to 69.99 against the duck's 57.80. All 110 games ran at once on their INT3, 320-expert model. RL "taught the agent to think less and act more," and a reviewer for stuck games did not help.

### Rank 3: NVARC3 (59.30)

![NVARC3: their SGLang fork served 96 games at 2,211 tok/s against 640 tok/s at 22 games upstream; LLM-rebuilt synthetic games were won 56% of the time versus 9%](/imgs/blogs/kaggle-arc-prize-2026-solutions-16.webp)

The NVIDIA team (Giba, CPMP, Darragh, Ivan, Elad, Gal, Yeyin) ran the duck lineage and made the model faster without changing what it says. Flash-Next pruned to 320 experts on 8.5M gameplay tokens, distilled from the full model on verified wins from about 2,000 generated games (an LLM rebuild pass made them winnable 56% of the time instead of 9%), then quantised to about 3.6 bits per weight. Their SGLang fork kept sparse-attention KV in CPU memory with GPU hot blocks: 2,211 tok/s over 9 hours. "Each speed-up that kept the output distribution exact improved our score."

### Ranks 4 and 5: xz (56.68) and Grigoriy Zatravkin & co (55.67)

![Left, xz's 4-bit codebook KV cache at 296 bytes per token per head against 520 for FP8, and level clears per million tokens falling with context; right, Zatravkin's switch from 400 to 512 experts at minute 360](/imgs/blogs/kaggle-arc-prize-2026-solutions-17.webp)

**xz** trained nothing in the main model and attacked memory: a 4-bit codebook KV cache with an exact BF16 window, a fix for a BF16 rounding defect in the linear-attention state, and eviction of the token groups the sparse-attention indexer selects least. They showed why context hygiene matters: level clears per 1M tokens fell from 17.5 in the first 50k tokens of context to 6.0 at 150k to 200k.

**Zatravkin & co** ran 400 experts (ordered by router usage on agent traffic) on 110 sessions, then at minute 360 copied 112 cold experts per layer into memory (12.79 GiB in about 25 to 30 seconds) and finished with all 512 on 45 sessions: wide early, smart late. Public 50.48 before the switch, 54.55 with it. Reverting lossy speedups took them from 47.19 to 50.48: "Speed bought with quality is worth nothing."

### Rank 6: the last dance (54.27)

![The last dance: with written rules and per-level hints the agent scores 85.7, on its own 64.4; compaction with priority scheduling and replaying earlier attempts gave the biggest jumps](/imgs/blogs/kaggle-arc-prize-2026-solutions-18.webp)

A JKU Linz team with its own port of the duck: one `python(code)` tool, per-action change lines, and 25 seats for 110 games allocated by expected score times the chance of clearing soon. Their oracle test is the year's clearest diagnosis: with written rules and per-level hints the agent scored 85.7 on public games, 64.4 without. "The remaining gap is in working the rules out." Three kinds of world model fit the transitions and cleared no more levels, the opposite of Tufa's result.

### Ranks 7 to 10

Van-Phuc Huynh & Tran M Tien, mtg, All your GPU are belong to us and artificialagencylab.com published no ARC-AGI-3 writeup I could find. Four teams within one point is about one game of noise.

## 8. Ranks 11 to 20, grouped by approach

**DeepSeek instead of Qwen.** Datatech Club (ARC-AGI-2 13) ran DeepSeek-V4.1-Flash on four L4s at 2.54 bits, protecting the experts that emit tool-call tags: unprotected, pass@1 at about 192 experts was 24.2 instead of 75.4. V | A | M (20) kept 128 of 384 experts at 2 bits and climbed from 50.97 to 76.25 public in ten days.

**A dense 27B, post-trained.** rabbithole (12) distilled a larger teacher's trajectories into Qwen3.8-27B, then trained with RLAIF and a length penalty for about 15% lower inference cost.

**Training-free Flash-Next variants.** Domdolus Tolus (11) ran 2-bit experts and showed puzzles as images only (66.81 versus 58.75 as text), on about USD 350 with code "almost entirely written by Claude Opus 5.5." ArcVN (15) found private score tracked the share of work finished in 12 hours while public-board decisions flipped sign. 復活の混テキスト (18) had the model estimate the probability its answer was wrong and searched for a second rule at 0.3 or more, fixing 16 of 137 wrong tasks.

**ARC-AGI-3.** Team Turducken (11) shipped 69 of 191 speed changes; only three harness changes moved Kaggle, led by notes that survive trims (+8.8). 復活の混テキスト (20) added "post-WIN banking," replaying winning action sequences (local 48.3 to 59.3).

## 9. Every other writeup, one sentence each

**ARC-AGI-2, Flash-Next coding agents.** Enes Kulak (22, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/twenty-days-no-training)) built an untrained agent in twenty days, growing KV cache 24 times. artificialagencylab.com (28, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-3-solutions-transfer-to-arc-2)) moved its ARC-AGI-3 scheduler over and found independent tries beat verification. ANKIT VIKAL (40, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/49th-place-writeup-engineering-qwen-fn-for-max-t)) reached 760 tok/s with 320 experts and a no-preemption scheduler. Laureano Arcanio (46, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/61-25-without-training-a-model-48-repl-agents-on)) used 3-bit quantisation to grow KV from 300k to 2.3M tokens for 48 agents. Flying Pandas (49, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/independent-sessions-arc-agi-2-4xl4)) found in-session refinement never helped but independent sessions did. KaggleARC (63, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/60th-place-public-lb-solution)) forced a submit at 22.5k tokens. ARC Mutants (70, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-mutants-programs-explicit-and-implicit-a-pr)) kept 192 experts and repaired pruning damage with RL.

**ARC-AGI-2, trained models.** Lashen Learning (25, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-is-an-experience-problem-where-do-you-get)) fine-tuned Qwen3.5 4B and 9B on 17,470 generated tasks, no tools, 76.1 semi-private. Ichnia (30, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/80-97-with-a-27b-model-sft-rl-rsft-and-state-p)) post-trained a 27B with SFT, RL and RSFT: 80.97 public, 72.22 private. Mithil Vakde (104, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/looped-mdlarc-autoregressive-transformer-trained)) trained a looped transformer from scratch, no LLM. Richard Freinschlag (168, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/best-solution-trained-from-scratch)) trained an 80M masked recurrent reasoning model, 39.17 semi-private.

**ARC-AGI-2, NVARC lineage.** Null Hypothesis Enthusiasts (135, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/missing-or-misranked)) found nine in ten missed outputs were never generated, not misranked. yu_kuo14 (144, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/half-cost-nvarc-ttt-qwen3-8-27b-verified-program)) capped TTT at 6.5 hours and gave the rest to verified 27B programs (30.21 versus 22.88). Chih-Kai Wang (152, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/152-silver-medal-solution-v13-progsynth-hybrid)) sent unsure tasks to 27B program synthesis. Дворкин Евгений (476, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/275th-place-public-lb-solution)) replaced attempt 2 with hand-written symbolic experts. loxigicck (892, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/when-more-is-less-in-neuro-symbolic-test-time-reas)) fused TTT with program induction and sped TTT 2.49 times. Viswa262003 (935, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-ttt-rslora-solution)) ran per-puzzle RSLoRA at rank 256. InSociEUP (1327, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/what-one-submission-a-day-can-learn-ablating-an-n)) ablated NVARC over 25 public reads. Adil Shamim (1788, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-refinement-engine-for-arc-agi-2)) added a symbolic gap-filler to per-task LoRA. Oscar Ariza (1799, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/where-test-time-training-stops-time-aware-nvarc-o)) saw the right answer generated for only 13 of 24 tasks. GoalsAchieved (2076, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc2-candidate-coverage-two-pool-ttt-and-negativ)) found two-pool TTT won locally and lost publicly.

**ARC-AGI-2, program search and analyses.** AlexNot (2034, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/alexnot-a-pure-symbolic-arc-agi-2-program-inducto)) is a pure-symbolic inductor at 30 CPU-seconds per task. CORA (2309, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/cora-learning-what-to-change-through-executable-r)) built verified operators, useful only as NVARC's checked second attempt. NVARC-Plus (2536, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/nvarc-plus-a-verified-first-hybrid-solver-for-arc)) ranked DSL programs with a small neural proposer. Vignesh A (394, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-baseline-you-cannot-measure-locally-contamina)) showed the 2025 NVARC model saw all 120 public-eval test pairs in training. Liew Keong Han (604, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-30-point-plateau-what-3627-arc-agi-2-scores)) showed 120 tasks resolve only about 5.4-point differences. Mark_RowSet (2351, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/out-of-reach-answer-coverage-in-test-time-trainin)) found TTT puts the right answer in the pool for 8% of ARC-AGI-2 tasks versus 77% on ARC-AGI-1. Mason Gilhool (3524, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solving-for-the-rerun)) fit 196 of 240 tasks' demos and solved 0 of 40 test pairs.

**ARC-AGI-3.** Lam Dang (31, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/more-tokens-from-public-nb-to-lb-161th-missed-4)) kept Franzen's agent and only sped up the engine. 大阪公立大学 & Maciej & Natalia (32, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/19th-public-lb-place-writeup)) served 48 games at about 1,480 tok/s. Tong Hui Kang (38, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-41-cache-eviction-and-fp4-kv-cache)) used cache eviction and FP4 KV without a drafter. Cakpo Vital (46, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/46th-place-solution-fixing-the-plumbing-beat)) fixed two prefix-cache bugs, which beat six prompt rewrites. Adil Shamim (95, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/think-about-agi)) tested an action-prefix verifier that did not beat per-action checks. arc-needs-to-be-agi (355, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-agent-d-slot-priority-engine-rerun-su)) built a slot-priority allocator and redrew configs. Raviksh Singh Dikola (726, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/avo-style-supervisor-and-memory-for-the-duck-harne)) added a stagnation supervisor that lowered the score. Viswa262003 (1342, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-solution)) ran the duck with MTP decoding. Shehab Anwer (1623, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/ARCAID-ARC-AGI-Instructive-Datafication)) found a probe-first spend governor modestly helpful. Дворкин Евгений (1768, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/solution-writeup-172rd-place-nov-3-2026)) combined public notebooks with CPU exploration heuristics. InSociEUP (2087, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/carrying-state-forward-on-arc-agi-3-with-and-with)) showed wiping within-level memory cut levels from 62 to 21. Pandora (2125, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/33-39-and-a-bag-of-scars-maxreq-tests-the-0-00-t)) gained 1.80 from more concurrent requests. Tsitsino Dzotsenidze (2362, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/recovery-task-progress-and-execution-evidence-in)) found recovery interventions slightly hurt. Adrien Thomas (3638, [writeup](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/lattice-law)) describes no ARC method.

**Paper awards.** 1st (USD 50k): PRO-LONG gives an agent programmatic access to its own near-lossless interaction logs as memory, worth 18 points on average over the public games. 2nd (USD 20k): Looped mdlARC, a small transformer with looped middle layers trained from scratch, 35.69% public. 3rd (USD 5k): OPINE-World synthesises Python world models and explores the mechanics it understands least. Honorable mentions (USD 2.5k each): Franzen's efficient long context for ARC-AGI-3; Lashen's experience-generator paper; Jack Cole's pruned Flash-Next; WARC, a 35M-parameter world model updated online; AlexNot; "The Idea Gap," where telling Franzen's agent each level's key idea lifted 48.96 to 66.06; and the Tufa and Fields papers.

**The other 694 papers**, by family as classified from each writeup's opening: program synthesis or DSL search 133, Flash-Next agents 108, analyses and position papers 94, TTT on small models 80, ARC-AGI-3 world-model or exploration agents 73, other agents 61, hand-coded solvers 36, models trained from scratch 22, RL-trained agents 21, DeepSeek agents 2, and 76 off-topic or placeholder entries (these counts include the 11 awards and the host's sample).

## 10. What the forum taught everyone

The open-source relay: after Tufa released the Duck, "all high-scoring public notebooks" built on it, so they declined to open-source for Milestone 2; Franzen's public notebook then carried most of ARC-AGI-3. Contamination: ARC-AGI-1 evaluation tasks sit inside ARC-AGI-2 training data, so modern ARC-AGI-1 scores prove little. Noise: Turducken's 8 identical runs had an SD of 1.9, and identical ARC-AGI-3 code spread 10.1 public points for 復活の混テキスト. The [shake-ups post](/blog/machine-learning/learn-from-kaggle/kaggle-llm-metric-exploits-and-shake-ups) has the general lesson. ARC Prize called 2026 the year of symbolic modelling: "More and more, AI learning activity is happening outside of the weights."

## 11. What did not work

- **RL on the solver:** Fields (pass@1 -3.8), Tufa, okiek (ten variants), _hans (63.5 to 71.4 versus a 69.2 base mean), Datatech, NVARC3, Turducken. RL kept teaching agents to think less.
- **Distilling a different, stronger model:** Tufa (Kimi K3.1 Pro), okiek (-3.9 to -4.5), 復活の混テキスト (37.2% to 28.3%).
- **Same-session review:** critics, audits and second attempts that see the first (okiek, _hans, Ravi Teja, Datatech, ArcVN).
- **Dropping reasoning to save context:** Tufa (-4.7), ArcVN (-14), rank 3 (31 to 36 points).
- **Lossy speedups:** Turducken (relaxed drafts 41.97 to 38.45), 3-bit experts without repair (66.2 to 58.7).
- **The 2025 specialist route:** Majkel1337, Domdolus Tolus and 復活の混テキスト all stalled near 30 to 35.

## 12. Lessons that transfer

1. **When a strong general model lands, your specialist pipeline becomes a baseline.** All nine top-10 ARC-AGI-2 writeups run Flash-Next as a coding agent, eight as the main solver.
2. **Buy tokens, not cleverness.** okiek's curve and Majkel's staircase follow throughput; perfect selection would add 0.8 (okiek) to 3.3 points (復活の混テキスト).
3. **Compress for accuracy per token.** Calibrate pruning on your agent's traces and protect tool-call tokens (ranks 4, 8, 13, 20).
4. **Spend the second attempt independently** (ranks 1, 5, 7, 8, 13, 15).
5. **Trust answers by how early they verified** (_hans, Ravi Teja).
6. **Measure with paired local runs, not the leaderboard** (Tufa's sweeps, ArcVN's sign flips).

**If you enter a competition like this:** start from the strongest open model and cut it with your own traces; measure tokens per hour before any harness idea; make answers verifiable; run attempts independently; keep notes that survive trims; budget repeat runs before believing a delta.

## References

**Competition and official results**

- Kaggle: [ARC-AGI-2](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2), [ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3), [paper-track](https://www.kaggle.com/competitions/arc-prize-2026-paper-track)
- ARC Prize: [results](https://arcprize.org/blog/arc-prize-2026-results-analysis), [competition](https://arcprize.org/competitions/2026), [leaderboard](https://arcprize.org/leaderboard), [milestone-1](https://arcprize.org/blog/arc-prize-2026-milestone-1), [methodology](https://docs.arcprize.org/methodology)

**ARC-AGI-2 writeups by rank**

[1-Fields](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-2nd-place-engineering-reasonin), [2-Tufa](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/general-approaches-now-beat-domain-specific-tricks), [2-supplement](https://tufalabs.github.io/arc-writeups/supplementary/overview.html), [3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/qwen3-8-flash-next-agent-w-bad-luck), [4-okiek](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solution-scaling-qwen-3-8-flash-next-and-dots-3), [5-Majkel1337](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/8th-public-place-solution-writeup), [6-nvbanana](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-3rd-place-solution), [7-_hans](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/spend-the-next-token-where-verification-cannot-rea), [8-Ravi](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/public-7th-make-the-model-fit-multiply-the-attem), [9](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/9th-public-lb-place-writeup), [11](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/Domdolus-Tolus-Solution), [12](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-public-6th-place-solution), [13](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/fit-the-whale-in-running-deepseek-v4-1-flash-on-4), [15](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/no-post-training-pure-harness-inference-optimis), [18](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/test-judge-retry-a-self-auditing-python-agent-f), [20](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/deepseek-v4-1-flash), [22](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/twenty-days-no-training), [25](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-is-an-experience-problem-where-do-you-get), [28](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-3-solutions-transfer-to-arc-2), [30](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/80-97-with-a-27b-model-sft-rl-rsft-and-state-p), [40](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/49th-place-writeup-engineering-qwen-fn-for-max-t), [46](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/61-25-without-training-a-model-48-repl-agents-on), [49](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/independent-sessions-arc-agi-2-4xl4), [63](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/60th-place-public-lb-solution), [70](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-mutants-programs-explicit-and-implicit-a-pr), [104](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/looped-mdlarc-autoregressive-transformer-trained), [135](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/missing-or-misranked), [144](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/half-cost-nvarc-ttt-qwen3-8-27b-verified-program), [152](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/152-silver-medal-solution-v13-progsynth-hybrid), [168](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/best-solution-trained-from-scratch), [394](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-baseline-you-cannot-measure-locally-contamina), [476](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/275th-place-public-lb-solution), [604](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-30-point-plateau-what-3627-arc-agi-2-scores), [892](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/when-more-is-less-in-neuro-symbolic-test-time-reas), [935](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc-agi-2-ttt-rslora-solution), [1327](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/what-one-submission-a-day-can-learn-ablating-an-n), [1788](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/the-refinement-engine-for-arc-agi-2), [1799](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/where-test-time-training-stops-time-aware-nvarc-o), [2034](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/alexnot-a-pure-symbolic-arc-agi-2-program-inducto), [2076](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/arc2-candidate-coverage-two-pool-ttt-and-negativ), [2309](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/cora-learning-what-to-change-through-executable-r), [2351](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/out-of-reach-answer-coverage-in-test-time-trainin), [2536](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/nvarc-plus-a-verified-first-hybrid-solver-for-arc), [3524](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2/writeups/solving-for-the-rerun)

**ARC-AGI-3 writeups by rank**

[1-Tufa](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/general-approaches-now-beat-domain-specific-tricks), [2-Fields](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/paper.pdf), [3-NVARC3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-nvidia-team-solution), [4-xz](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-4th), [5-Zatravkin](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/6th-public-54-55-let-the-model-tell-you-where-t), [6-lastdance](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-7-short-overview), [11-Turducken](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-5th-stuffing-the-turducken), [20](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/15th-public-tokens-are-progress-serving-enginee), [31](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/more-tokens-from-public-nb-to-lb-161th-missed-4), [32](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/19th-public-lb-place-writeup), [38](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/public-lb-41-cache-eviction-and-fp4-kv-cache), [46](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/46th-place-solution-fixing-the-plumbing-beat), [95](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/think-about-agi), [355](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-agent-d-slot-priority-engine-rerun-su), [726](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/avo-style-supervisor-and-memory-for-the-duck-harne), [1342](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/arc-agi-3-solution), [1623](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/ARCAID-ARC-AGI-Instructive-Datafication), [1768](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/solution-writeup-172rd-place-nov-3-2026), [2087](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/carrying-state-forward-on-arc-agi-3-with-and-with), [2125](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/33-39-and-a-bag-of-scars-maxreq-tests-the-0-00-t), [2362](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/recovery-task-progress-and-execution-evidence-in), [3638](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/lattice-law); milestones: [Duck](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/717133), [Franzen-M2](https://github.com/da-fr/arc-agi-3-solution/blob/main/WRITEUP.md)

**Code**

[Fields](https://github.com/ycchen-tw/ARC-Forge-2026), [Fields-SGLang](https://github.com/ycchen-tw/sglang-arc-2026), [Tufa](https://github.com/Tufalabs/arc-prize-2026), [duck-harness](https://github.com/Tufalabs/duck-harness), [rank3](https://github.com/itsuitsuki/arc-prize-2026-arc-agi-2), [okiek](https://github.com/notnitsuj/arcagi2_flashnext_dots3), [nvbanana](https://github.com/darraghdog/nvbanana), [Ravi](https://github.com/raviteja1c/arc-agi-2-2026-solution), [VAM](https://github.com/hav4ik/arcprize2026-arcagi2), [xz](https://github.com/xz259/arc-prize-2026-solutions), [Zatravkin](https://github.com/gzatravkin/pathbreaker-arc-agi-3), [Franzen](https://github.com/da-fr/arc-agi-3-solution), [mdlARC](https://github.com/mvakde/mdlARC)

**Papers**

[PRO-LONG](https://arxiv.org/abs/2607.20064), [Looped-mdlARC](https://mvakde.github.io/blog/looped-mdlarc/), [OPINE-World](https://arxiv.org/abs/2607.01531), [Franzen-long-context](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/efficient-long-context-for-arc-agi-3), [Lashen](https://storage.googleapis.com/kaggle-forum-message-attachments/3552571/54492/arc-experience-HazemLashen.pdf), [Cole](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/programs-explicit-and-implicit-a-pruned-flash-ne), [WARC](https://storage.googleapis.com/kaggle-forum-message-attachments/3539657/54284/WARC_paper_track_2026.pdf), [AlexNot](https://storage.googleapis.com/kaggle-forum-message-attachments/3548458/54461/AlexNot2026.pdf), [Idea-Gap](https://github.com/maestrosatyam/arc-prize-2026/blob/v1.0/papers/the-idea-gap.pdf), [Tufa](https://www.kaggle.com/competitions/arc-prize-2026-paper-track/writeups/general-approaches-now-beat-domain-specific-tricks), [Chen-Frieder](https://github.com/ycchen-tw/ARC-Forge-2026/blob/main/paper.pdf), [_hans](https://github.com/sdmhans/arc-agi-2-flash-next-agent/blob/main/paper/paper.pdf)
